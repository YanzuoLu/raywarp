r"""The `.rayw` scene cache: one file of raw arrays, loaded with a single memory map.

Layout (little endian)::

  [0, 16)        magic b"RAYW" + format version (uint32) + 8 reserved bytes
  [256, ...)     every array of the scene, raw C-order bytes, each 256-byte aligned
  ...            JSON header: {"version", "arrays": {name: [dtype, shape, offset]}, "report",
  "meta"}
  last 24 bytes  header offset (uint64), header length (uint64), b"RAYWEND\0"

The header is written last, so arrays (in particular the texel blob) can be written in place
while images decode, and a crash leaves no valid file: each writer writes its own temporary file
`<name>.tmp-<host>-<pid>-<token>` next to the destination and renames it into place on success;
`cache.paths.remove_stale` deletes the ones of crashed writers. A load reads the trailer and
header, maps the file once and takes a zero-copy view per array: its cost does not depend on the
object count.

Freshness (any adapter): a cached scene records what it was built from in its metadata, a
`CacheKey` (adapter, source file name, options, the converter's version string, the versions
of the libraries it reads with) and its `Dependency` list (every file read, missing
ones included, with mtime and size, relative to the source's directory). `fresh` compares both on
load, the files through one listing per directory (`list_files`: a network mount serves a listing
in one round trip, a stat each in one of their own). Read on another machine, a cached scene
stays fresh where its sources sit at another path but keep their names, sizes and mtimes.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import dataclasses
import functools
import hashlib
import importlib
import json
import math
import os
import stat
import struct
import sys
import threading
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import BinaryIO, Final, Literal, final

import numpy as np

from raywarp.cache.paths import DEFAULT_DIR, cache_dir, remove_stale, tmp_name
from raywarp.scene.model.types import ALIGN, Array, Json, itemsize

MAGIC: Final = b"RAYW"
END: Final = b"RAYWEND\0"
# Format version of `.rayw` files; bumped whenever the on-disk layout or schema changes (2: the
# lights' `radius_y`, a disk's second semi-axis: a file of 1 lost it, so it is rebuilt, never read
# as circles).
VERSION: Final = 2
# The file name suffix.
SUFFIX: Final = ".rayw"
_TRAILER: Final = struct.Struct("<QQ8s")
# Bytes per read of an in-file move (`Writer.move`).
_MOVE_CHUNK: Final = 64 << 20
# Parallel stats of a freshness check (network file systems serve several at a time).
STAT_THREADS: Final = 32
# Independent block size for optional compressed `.rayw` arrays (32 MiB, matching ClaudeView).
BLOCK_SIZE: Final = 32 << 20
# Arrays smaller than this stay uncompressed zero-copy views even when `compress=True`.
MIN_COMPRESS_BYTES: Final = 4096
# Safety caps on compressed `.rayw` allocations (guards against corrupt/malicious headers).
_MAX_DECOMPRESS_BLOCK_BYTES: Final = 256 << 20
_MAX_DECOMPRESS_RATIO: Final = 2048
_MAX_DECOMPRESS_TOTAL_BYTES: Final = 16 << 30
# Header codec identifiers stored in `header["compressed"][name]["codec"]`.
CODEC_LZ4: Final = "lz4-32m"
CODEC_ZLIB: Final = "zlib-32m"
_MAX_CODEC_THREADS: Final = 32

# What a freshness check compares with the files now: every dependency or the source (`fresh`).
type Verify = Literal["files", "source"]
# Opt-in block compression mode for `save` ("auto" / True always uses portable stdlib zlib).
type Compression = Literal["none", "auto", "lz4", "zlib"]
# Array layout of a file: name -> [dtype string, shape, byte offset].
type Layout = dict[str, tuple[str, list[int], int]]
# Block descriptor of a compressed array: (file_offset, stored_bytes, raw_bytes, compressed_flag).
type _BlockDesc = tuple[int, int, int, int]
# Parsed entry of `header["compressed"]`: (dtype, shape, nbytes, codec, blocks).
type _CompressedEntry = tuple[np.dtype, list[int], int, str, list[_BlockDesc]]


def align(n: int) -> int:
  """`n` rounded up to a multiple of ALIGN."""
  return (n + ALIGN - 1) // ALIGN * ALIGN


@final
class Writer:
  """Writes a `.rayw` file whose arrays have known dtypes and shapes, possibly from threads.

  Arrays are written with `os.pwrite` (thread-safe, releases the GIL). Writing through a
  writable memory map would be slower on macOS: first-touch page faults, then ~0.75 s per GB
  to unmap the dirty pages.
  """

  def __init__(self, path: str | os.PathLike[str], arrays: Mapping[str, Array], last: str | None = None) -> None:
    """Creates the temporary file of `path`, sized for `arrays` (only their dtypes and shapes are
    read); array `last` is laid out after the others (it may then `shrink`)."""
    self.path = Path(path)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    remove_stale(self.path)
    self.tmp = self.path.with_name(tmp_name(self.path))  # same file system: an atomic rename
    self.layout: Layout = {}
    self.last = last
    offset = ALIGN
    for name in sorted(arrays, key=lambda n: n == last):  # stable: `last` moves to the end
      a = arrays[name]
      self.layout[name] = (a.dtype.str, list(a.shape), offset)
      offset = align(offset + a.nbytes)
    self.end = offset
    self._io_lock = threading.Lock()
    flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
    self.fd = os.open(self.tmp, flags, 0o644)
    try:
      self.pwrite(MAGIC + struct.pack("<I", VERSION) + bytes(8), 0)
      os.ftruncate(self.fd, self.end)
    except BaseException:
      self.abort()
      raise

  def offset(self, name: str) -> int:
    """Absolute file offset of array `name`."""
    return self.layout[name][2]

  def write(self, name: str, array: Array, byte_offset: int = 0) -> None:
    """Writes `array`'s bytes at `byte_offset` inside array `name`."""
    self.pwrite(np.ascontiguousarray(array), self.offset(name) + byte_offset)

  def move(self, name: str, source: int, destination: int, nbytes: int) -> None:
    """Copies `nbytes` bytes of array `name` from byte `source` down to byte `destination` (below
    it: copied forward in chunks, overlaps included)."""
    if destination > source:
      raise ValueError(f"{name}: a move up ({source} -> {destination}) would overwrite its own source")
    base = self.offset(name)
    done = 0
    while done < nbytes:
      chunk = self._pread(min(_MOVE_CHUNK, nbytes - done), base + source + done)
      if not chunk:
        raise OSError(f"{self.tmp}: read past the end at byte {base + source + done}")
      self.pwrite(chunk, base + destination + done)
      done += len(chunk)

  def _pread(self, size: int, offset: int) -> bytes:
    """Reads up to `size` bytes at file `offset`."""
    if hasattr(os, "pread"):
      return os.pread(self.fd, size, offset)
    with self._io_lock:
      os.lseek(self.fd, offset, os.SEEK_SET)
      return os.read(self.fd, size)

  def shrink(self, name: str, nbytes: int) -> None:
    """Cuts the last array `name` (one dimension) to its first `nbytes` bytes."""
    dtype, shape, offset = self.layout[name]
    if name != self.last or len(shape) != 1:
      raise ValueError(f"{name}: only the last, one-dimensional array of a file shrinks")
    size = itemsize(np.dtype(dtype))
    count = nbytes // size
    self.layout[name] = (dtype, [count], offset)
    self.end = align(offset + count * size)
    os.ftruncate(self.fd, self.end)

  def pwrite(self, data: Array | bytes, offset: int) -> None:
    """Writes all of `data` at file `offset`."""
    view = memoryview(data).cast("B")
    if hasattr(os, "pwrite"):
      while len(view):
        n = os.pwrite(self.fd, view, offset)
        if n == 0:
          raise OSError(f"{self.tmp}: write made no progress at byte {offset}")
        view, offset = view[n:], offset + n
      return
    with self._io_lock:
      while len(view):
        os.lseek(self.fd, offset, os.SEEK_SET)
        n = os.write(self.fd, view)
        if n == 0:
          raise OSError(f"{self.tmp}: write made no progress at byte {offset}")
        view, offset = view[n:], offset + n

  def close(self, header: Mapping[str, Json]) -> None:
    """Appends the JSON header (plus the version and the array layout) and moves the file into
    place (no fsync: it is a cache)."""
    data = json.dumps({**header, "version": VERSION, "arrays": self.layout}, separators=(",", ":")).encode()
    self.pwrite(data + _TRAILER.pack(self.end, len(data), END), self.end)
    os.close(self.fd)
    self.fd = -1  # closed: `abort` must not close the number again (another file may reuse it)
    try:
      self.tmp.replace(self.path)
    finally:
      self.tmp.unlink(missing_ok=True)

  def abort(self) -> None:
    """Deletes the partial file."""
    if self.fd >= 0:
      with contextlib.suppress(OSError):
        os.close(self.fd)
      self.fd = -1
    self.tmp.unlink(missing_ok=True)


def _pwrite_fd(fd: int, path: Path, data: Array | bytes | memoryview, offset: int, lock: threading.Lock | None = None) -> None:
  """Writes all of `data` at file `offset` on descriptor `fd`."""
  view = memoryview(data).cast("B")
  if hasattr(os, "pwrite"):
    while len(view):
      n = os.pwrite(fd, view, offset)
      if n == 0:
        raise OSError(f"{path}: write made no progress at byte {offset}")
      view, offset = view[n:], offset + n
    return
  ctx = lock if lock is not None else contextlib.nullcontext()
  with ctx:
    while len(view):
      os.lseek(fd, offset, os.SEEK_SET)
      n = os.write(fd, view)
      if n == 0:
        raise OSError(f"{path}: write made no progress at byte {offset}")
      view, offset = view[n:], offset + n


@functools.cache
def _lz4_block_fns() -> tuple[Callable[..., bytes], Callable[..., bytes]] | None:
  """Returns `(compress, decompress)` from `lz4.block` when installed, else None."""
  try:
    mod = importlib.import_module("lz4.block")
  except ModuleNotFoundError:
    return None
  comp = getattr(mod, "compress", None)
  decomp = getattr(mod, "decompress", None)
  if callable(comp) and callable(decomp):
    return comp, decomp
  return None


def _resolve_codec(compress: bool | Compression) -> str | None:
  """Resolves `compress` to a header codec tag (`CODEC_LZ4` / `CODEC_ZLIB`) or None."""
  if compress is False or compress == "none":
    return None
  if compress is True or compress in ("auto", "zlib"):
    return CODEC_ZLIB
  if compress == "lz4":
    if _lz4_block_fns() is None:
      raise ImportError(
        "lz4 is required for compress='lz4': install with `pip install lz4` or `uv add lz4` "
        "(or pass compress=True / compress='zlib' for stdlib zlib chunked compression)"
      )
    return CODEC_LZ4
  raise ValueError(f"rayw.save: invalid compress mode {compress!r} (expected bool or 'none'/'auto'/'lz4'/'zlib')")


def _codec_workers(threads: int | None, ntasks: int) -> int:
  """Worker thread count for parallel block compression / decompression."""
  if threads is not None:
    if threads < 1:
      raise ValueError(f"rayw: threads must be >= 1, got {threads}")
    return min(threads, ntasks)
  return min(_MAX_CODEC_THREADS, os.cpu_count() or 1, ntasks)


def _compress_chunk(raw: memoryview, codec: str) -> tuple[bytes | memoryview, int, int]:
  """Compresses one block; falls back to raw bytes when compression does not shrink it."""
  raw_size = len(raw)
  if codec == CODEC_LZ4:
    fns = _lz4_block_fns()
    if fns is None:
      raise ImportError("lz4 is required for lz4-32m compression: install with `pip install lz4`")
    comp = fns[0](raw, store_size=False)
  else:
    import zlib  # noqa: PLC0415  # lazy so uncompressed path avoids importing zlib

    comp = zlib.compress(raw, level=1)
  if len(comp) < raw_size:
    return comp, raw_size, 1
  return raw, raw_size, 0


def _decompress_chunk(src: memoryview, raw_size: int, flag: int, codec: str) -> bytes | memoryview:
  """Decompresses one block (`flag=0` returns raw slice directly) and validates its raw length."""
  if flag == 0:
    if len(src) != raw_size:
      raise ValueError(f"raw block size mismatch: stored {len(src)} != expected {raw_size}")
    return src
  if codec == CODEC_LZ4:
    fns = _lz4_block_fns()
    if fns is None:
      raise ImportError(
        "Cannot load lz4-32m compressed .rayw without `lz4`: install with `pip install lz4` or `uv add lz4`"
      )
    try:
      out = fns[1](src, uncompressed_size=raw_size)
    except Exception as exc:  # lz4.block.LZ4BlockError -> ValueError for load_fresh
      raise ValueError(f"corrupt lz4 block: {exc}") from exc
  elif codec == CODEC_ZLIB:
    import zlib  # noqa: PLC0415

    try:
      out = zlib.decompress(src)
    except zlib.error as exc:
      raise ValueError(f"corrupt zlib block: {exc}") from exc
  else:
    raise ValueError(f"unsupported .rayw block codec {codec!r}")
  if len(out) != raw_size:
    raise ValueError(f"decompressed block size {len(out)} != expected {raw_size}")
  return out


def _encode_compressed_arrays(
  arrays: Mapping[str, Array],
  *,
  codec: str,
  block_size: int,
  threads: int | None,
) -> tuple[Layout, dict[str, Json], list[tuple[int, Array | bytes | memoryview]], int]:
  """Compresses eligible arrays into `block_size`-byte blocks and lays out the file payloads."""
  contig: dict[str, Array] = {}
  block_jobs: list[tuple[str, memoryview]] = []
  for name in sorted(arrays):
    arr = np.ascontiguousarray(arrays[name])
    contig[name] = arr
    if arr.nbytes >= MIN_COMPRESS_BYTES:
      mv = memoryview(arr).cast("B")
      for start in range(0, arr.nbytes, block_size):
        block_jobs.append((name, mv[start : start + block_size]))
  compressed_results: dict[str, list[tuple[bytes | memoryview, int, int]]] = {}
  if block_jobs:
    workers = _codec_workers(threads, len(block_jobs))
    if workers > 1:
      with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        encoded = list(pool.map(lambda job: _compress_chunk(job[1], codec), block_jobs))
    else:
      encoded = [_compress_chunk(job[1], codec) for job in block_jobs]
    for (name, _mv), res in zip(block_jobs, encoded, strict=True):
      compressed_results.setdefault(name, []).append(res)
  layout: Layout = {}
  compressed_meta: dict[str, Json] = {}
  payloads: list[tuple[int, Array | bytes | memoryview]] = []
  offset = ALIGN
  for name in sorted(contig):
    arr = contig[name]
    blocks = compressed_results.get(name)
    if blocks is not None and any(flag == 1 for _, _, flag in blocks):
      entries: list[Json] = []
      for data, raw_size, flag in blocks:
        payloads.append((offset, data))
        stored = len(data)
        entries.append([offset, stored, raw_size, flag])
        offset += stored
      offset = align(offset)
      compressed_meta[name] = {
        "dtype": arr.dtype.str,
        "shape": list(arr.shape),
        "codec": codec,
        "block_size": block_size,
        "blocks": entries,
      }
    else:
      layout[name] = (arr.dtype.str, list(arr.shape), offset)
      if arr.nbytes:
        payloads.append((offset, arr))
      offset = align(offset + arr.nbytes)
  return layout, compressed_meta, payloads, offset


def _save_compressed(
  path: str | os.PathLike[str],
  arrays: Mapping[str, Array],
  header: Callable[[], Mapping[str, Json]],
  *,
  codec: str,
  block_size: int,
  threads: int | None,
) -> None:
  """Atomically saves `arrays` with independent `block_size`-byte compressed blocks."""
  if block_size < 1:
    raise ValueError(f"rayw.save: block_size must be >= 1, got {block_size}")
  dst = Path(path)
  dst.parent.mkdir(parents=True, exist_ok=True)
  remove_stale(dst)
  tmp = dst.with_name(tmp_name(dst))
  layout, compressed_meta, payloads, end = _encode_compressed_arrays(
    arrays, codec=codec, block_size=block_size, threads=threads
  )
  flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0)
  fd = os.open(tmp, flags, 0o644)
  try:
    _pwrite_fd(fd, tmp, MAGIC + struct.pack("<I", VERSION) + bytes(8), 0)
    os.ftruncate(fd, end)
    for blk_off, data in payloads:
      _pwrite_fd(fd, tmp, data, blk_off)
    hdr_dict: dict[str, object] = {**header(), "version": VERSION, "arrays": layout}
    if compressed_meta:
      hdr_dict["compressed"] = compressed_meta
    hdr_bytes = json.dumps(hdr_dict, separators=(",", ":")).encode()
    _pwrite_fd(fd, tmp, hdr_bytes + _TRAILER.pack(end, len(hdr_bytes), END), end)
    os.close(fd)
    fd = -1
    tmp.replace(dst)
  except BaseException:
    if fd >= 0:
      with contextlib.suppress(OSError):
        os.close(fd)
    tmp.unlink(missing_ok=True)
    raise
  finally:
    tmp.unlink(missing_ok=True)


def save(
  path: str | os.PathLike[str],
  arrays: Mapping[str, Array],
  header: Callable[[], Mapping[str, Json]],
  *,
  write: Mapping[str, Callable[[Writer], None]] | None = None,
  compress: bool | Compression = False,
  block_size: int = BLOCK_SIZE,
  threads: int | None = None,
) -> None:
  """Writes `arrays` and the JSON `header()` (called once the arrays are written) to `path`.

  `write`: arrays the caller writes itself, name -> `fn(writer)` (e.g. the texel blob, decoded
  straight into the file); `arrays` holds them as placeholders of their final dtype and shape
  (the first one's at most: it is laid out last and may `Writer.shrink`). `compress`: False /
  "none" writes uncompressed 256-byte aligned zero-copy mmap arrays (default); True / "auto" /
  "zlib" writes independent `block_size`-byte blocks with portable stdlib `zlib` level 1; "lz4"
  forces `lz4.block` (requires `lz4`). The partial file is deleted on error.
  """
  codec = _resolve_codec(compress)
  if codec is not None:
    if write is not None:
      raise ValueError("rayw.save: compress cannot be combined with streaming write callbacks")
    _save_compressed(path, arrays, header, codec=codec, block_size=block_size, threads=threads)
    return
  callers = {} if write is None else write
  writer = Writer(path, arrays, last=next(iter(callers), None))
  try:
    for fn in callers.values():
      fn(writer)
    for name, array in arrays.items():
      if array.size and name not in callers:
        writer.write(name, array)
    writer.close(header())
  except BaseException:
    writer.abort()
    raise


def read_header(path: str | os.PathLike[str]) -> dict[str, Json]:
  """The JSON header of a `.rayw` file (raises ValueError if it is not a complete one of this
  format version)."""
  with Path(path).open("rb") as file:
    header, _, bin_version = _any_header(file)
  if bin_version != VERSION or header.get("version") != VERSION:
    raise ValueError(_version_error(path, bin_version, header.get("version")))
  return header


def _version_error(path: str | os.PathLike[str], bin_version: int, version: Json) -> str:
  """The error of a `.rayw` file of another format version."""
  return f"{path}: .rayw version ({bin_version}, {version}) (expected {VERSION}): convert its source again to rebuild it"


def _any_header(file: BinaryIO) -> tuple[dict[str, Json], int, int]:
  """(JSON header, array-region end, binary header version) of an open `.rayw`, any format version
  (else ValueError).

  Read and map the same descriptor: an atomic replacement of its path must not mix generations.
  """
  head = file.read(8)
  if len(head) < 8 or head[:4] != MAGIC:
    raise ValueError(f"{file.name}: not a .rayw file")
  (bin_version,) = struct.unpack("<I", head[4:8])
  size = file.seek(0, os.SEEK_END)
  if size < ALIGN + _TRAILER.size:
    raise ValueError(f"{file.name}: truncated .rayw file")
  file.seek(-_TRAILER.size, os.SEEK_END)
  offset, length, end = _TRAILER.unpack(file.read(_TRAILER.size))
  if end != END or offset < ALIGN or offset + length != size - _TRAILER.size:
    raise ValueError(f"{file.name}: invalid .rayw header bounds")
  file.seek(offset)
  header = json.loads(file.read(length))
  if not isinstance(header, dict):
    raise ValueError(f"{file.name}: malformed .rayw header")
  return header, offset, bin_version


def _layout(header: Mapping[str, Json]) -> Layout:
  """The array layout of a header (ValueError when malformed)."""
  found = header.get("arrays")
  if not isinstance(found, dict):
    raise ValueError("a .rayw header without arrays")
  arrays: dict[str, Json] = found  # annotated: pyrefly loses the element type of a narrowed Json
  layout: Layout = {}
  for name, entry in arrays.items():
    match entry:
      case [str(dtype), list(shape), int(offset)] if type(offset) is int and all(type(n) is int and n >= 0 for n in shape):
        layout[name] = (dtype, [n for n in shape if isinstance(n, int)], offset)
      case _:
        raise ValueError(f"a .rayw header with a malformed array entry {name}")
  return layout


def load(path: str | os.PathLike[str], *, threads: int | None = None) -> tuple[dict[str, Array], dict[str, Json]]:
  """(arrays, header) of a `.rayw` file: one memory map, one zero-copy view per uncompressed
  array, and parallel block decompression for any compressed arrays."""
  with Path(path).open("rb") as file:
    header, data_end, bin_version = _any_header(file)
    if bin_version != VERSION or header.get("version") != VERSION:
      raise ValueError(_version_error(path, bin_version, header.get("version")))
    mm = np.memmap(file, dtype=np.uint8, mode="r")
  return _load_arrays(path, header, data_end, mm, threads=threads), header


def load_fresh(
  path: str | os.PathLike[str], key: CacheKey, *, verify: Verify = "files", threads: int | None = None
) -> tuple[dict[str, Array], dict[str, Json]] | None:
  """`load` of `.rayw` file `path` when it is `fresh` for `key` (`verify`: see `fresh`), else
  None: the header is read and parsed once, the file mapped through the descriptor read from."""
  try:
    with Path(path).open("rb") as file:
      header, data_end, bin_version = _any_header(file)
      if bin_version != VERSION or header.get("version") != VERSION or not _fresh_meta(header.get("meta"), key, verify):
        return None
      mm = np.memmap(file, dtype=np.uint8, mode="r")
    return _load_arrays(path, header, data_end, mm, threads=threads), header
  except (OSError, ValueError, KeyError, struct.error):
    return None


# Upper bound on the product of non-zero dimensions of a zero-element array (rejects absurd
# shapes like (0, 1 << 60) that pass nbytes == 0 <= data_end).
_MAX_EMPTY_STRIDE: Final = 1 << 30


def _validate_dtype_shape(path: str | os.PathLike[str], name: str, dtype_str: str, shape: list[int]) -> tuple[np.dtype, int]:
  """Validates an array's dtype string and shape; returns `(dtype, nbytes)`."""
  try:
    dtype = np.dtype(dtype_str)
  except TypeError as exc:
    raise ValueError(f"{path}: invalid dtype {dtype_str!r} of array {name}") from exc
  size = itemsize(dtype)
  if any(n > sys.maxsize for n in shape):
    raise ValueError(f"{path}: invalid shape {shape} of array {name}")
  nbytes = math.prod(shape) * size
  if nbytes == 0 and math.prod((n for n in shape if n > 0), start=1) > _MAX_EMPTY_STRIDE:
    raise ValueError(f"{path}: invalid empty shape {shape} of array {name}")
  hasobject = dtype.hasobject  # pyrefly: ignore[missing-attribute]  # numpy stubs omit this dtype flag
  if hasobject or size == 0:
    raise ValueError(f"{path}: invalid dtype of array {name}")
  return dtype, nbytes


def _views(path: str | os.PathLike[str], header: Mapping[str, Json], data_end: int, mm: Array) -> dict[str, Array]:
  """One zero-copy view per array of a header's layout into the file's memory map `mm`."""
  arrays: dict[str, Array] = {}
  for name, (dtype_str, shape, offset) in _layout(header).items():
    dtype, nbytes = _validate_dtype_shape(path, name, dtype_str, shape)
    if offset < ALIGN or offset % ALIGN or offset + nbytes > data_end:
      raise ValueError(f"{path}: invalid byte range of array {name}")
    arrays[name] = mm[offset : offset + nbytes].view(dtype).reshape(shape)
  return arrays


def _parse_compressed(
  path: str | os.PathLike[str], header: Mapping[str, Json], data_end: int, existing: Mapping[str, Array]
) -> dict[str, _CompressedEntry]:
  """Validates `header['compressed']` entries and block bounds against `[ALIGN, data_end]`."""
  raw_map = header.get("compressed")
  if raw_map is None:
    return {}
  if not isinstance(raw_map, dict):
    raise ValueError(f"{path}: malformed compressed table in .rayw header")
  entries: dict[str, _CompressedEntry] = {}
  max_file_raw = min(_MAX_DECOMPRESS_TOTAL_BYTES, max(data_end * _MAX_DECOMPRESS_RATIO, 64 << 20))
  grand_total_raw = 0
  for name, spec in raw_map.items():
    if name in existing:
      raise ValueError(f"{path}: duplicate array {name!r} in arrays and compressed tables")
    if not isinstance(spec, dict):
      raise ValueError(f"{path}: malformed compressed entry {name!r}")
    dtype_str, shape_raw, codec, blocks_raw = spec.get("dtype"), spec.get("shape"), spec.get("codec"), spec.get("blocks")
    if (
      not isinstance(dtype_str, str)
      or not isinstance(shape_raw, list)
      or not all(type(n) is int and n >= 0 for n in shape_raw)
      or codec not in (CODEC_LZ4, CODEC_ZLIB)
      or not isinstance(blocks_raw, list)
    ):
      raise ValueError(f"{path}: malformed compressed metadata for array {name!r}")
    shape = [n for n in shape_raw if isinstance(n, int)]
    dtype, nbytes = _validate_dtype_shape(path, name, dtype_str, shape)
    if nbytes > max_file_raw or grand_total_raw + nbytes > max_file_raw:
      raise ValueError(f"{path}: compressed array {name!r} size {nbytes} exceeds safety limit {max_file_raw}")
    blocks: list[_BlockDesc] = []
    total_raw = 0
    for blk in blocks_raw:
      match blk:
        case [int(off), int(stored), int(raw), int(flag)] if (
          type(off) is int
          and type(stored) is int
          and type(raw) is int
          and type(flag) is int
          and flag in (0, 1)
          and off >= ALIGN
          and stored >= 0
          and raw >= 0
          and off + stored <= data_end
          and (flag == 0 or raw <= _MAX_DECOMPRESS_BLOCK_BYTES)
          and (flag == 1 or stored == raw)
        ):
          blocks.append((off, stored, raw, flag))
          total_raw += raw
        case _:
          raise ValueError(f"{path}: malformed compressed block entry for array {name!r}")
    if total_raw != nbytes:
      raise ValueError(f"{path}: compressed block total {total_raw} != array size {nbytes} for {name!r}")
    grand_total_raw += total_raw
    entries[name] = (dtype, shape, nbytes, codec, blocks)
  return entries


def _load_arrays(
  path: str | os.PathLike[str],
  header: Mapping[str, Json],
  data_end: int,
  mm: Array,
  *,
  threads: int | None = None,
) -> dict[str, Array]:
  """Zero-copy views for uncompressed arrays plus parallel block decode for compressed arrays."""
  arrays = _views(path, header, data_end, mm)
  if "compressed" not in header:
    return arrays
  entries = _parse_compressed(path, header, data_end, arrays)
  if not entries:
    return arrays
  mm_view = memoryview(mm).cast("B")
  buffers: dict[str, tuple[np.ndarray[[int], np.dtype[np.uint8]], np.dtype, list[int]]] = {}
  tasks: list[tuple[memoryview, int, int, int, int, int, str]] = []
  for name, (dtype, shape, nbytes, codec, blocks) in entries.items():
    buf = np.empty(nbytes, dtype=np.uint8)
    dst_mv = memoryview(buf).cast("B")
    buffers[name] = (buf, dtype, shape)
    dst_off = 0
    for blk_off, stored, raw, flag in blocks:
      tasks.append((dst_mv, dst_off, blk_off, stored, raw, flag, codec))
      dst_off += raw

  def _decode_one(task: tuple[memoryview, int, int, int, int, int, str]) -> None:
    dst_mv, dst_off, blk_off, stored, raw, flag, codec = task
    decoded = _decompress_chunk(mm_view[blk_off : blk_off + stored], raw, flag, codec)
    dst_mv[dst_off : dst_off + raw] = decoded

  if tasks:
    workers = _codec_workers(threads, len(tasks))
    if workers > 1:
      with concurrent.futures.ThreadPoolExecutor(workers) as pool:
        list(pool.map(_decode_one, tasks))
    else:
      for task in tasks:
        _decode_one(task)
  for name, (buf, dtype, shape) in buffers.items():
    view = buf.view(dtype).reshape(shape)
    view.setflags(write=False)
    arrays[name] = view
  return arrays


# Freshness ------------------------------------------------------------------------------------


@functools.cache
def installed_versions(*distributions: str) -> dict[str, str]:
  """Distribution name -> installed version ("none" when absent), from the `*.dist-info` (or
  `*.egg-info`) directories of `sys.path` (the first found, as the import system;
  `importlib.metadata` costs ~50 ms to import)."""
  want = {_normalized(d): d for d in distributions}
  found: dict[str, str] = {}
  for entry in sys.path:
    try:
      names = os.listdir(entry or ".")
    except OSError:
      continue
    for name in names:
      if name.endswith((".dist-info", ".egg-info")):
        project, _, version = name.removesuffix(".dist-info").removesuffix(".egg-info").partition("-")
        version = version.split("-py")[0]  # an .egg-info name may end in -py3.12
        key = _normalized(project)
        if key in want and want[key] not in found:
          found[want[key]] = version
  return {d: found.get(d, "none") for d in distributions}


def _normalized(name: str) -> str:
  """A distribution name normalized as in its `.dist-info` directory name (PEP 503 / 427)."""
  return "_".join(part for part in name.lower().replace("-", "_").replace(".", "_").split("_") if part)


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class CacheKey:
  """What a cached scene is built from, besides its files: compared on every load.

  Attributes:
    adapter: the adapter that read the source ("usd").
    source: absolute path of the source. Its directory is the root the dependencies are recorded
      relative to; only its file name is compared (a cached scene moved with its sources, or read
      on another machine mounting them elsewhere, stays fresh).
    options: the adapter and build options that change the scene (JSON values).
    code: the version string of the converter that builds the scene (bumped by hand when its
      output changes, e.g. `formats.usd.version.CONVERTER`).
    libraries: distribution -> version of the third-party libraries the build reads with.
  """

  adapter: str
  source: str
  options: dict[str, Json]
  code: str
  libraries: dict[str, str] = dataclasses.field(default_factory=dict)

  @property
  def root(self) -> Path:
    """The directory the dependencies are recorded relative to (the source's)."""
    return Path(self.source).parent

  def to_json(self) -> dict[str, Json]:
    """The compared JSON form (stored in the scene metadata, `meta["cache"]["key"]`)."""
    libraries: dict[str, Json] = dict(self.libraries)
    return {
      "adapter": self.adapter,
      "source": Path(self.source).name,
      "options": self.options,
      "code": self.code,
      "libraries": libraries,
    }

  def file_name(self) -> str:
    """`<source stem>-<digest of the adapter, source path and options>.rayw`: a code or library
    change rebuilds the same file (`fresh` compares the whole key) instead of leaving a stale copy
    behind."""
    named = {"adapter": self.adapter, "source": self.source, "options": self.options}
    digest = hashlib.sha1(json.dumps(named, sort_keys=True).encode()).hexdigest()[:16]
    return f"{Path(self.source).stem}-{digest}{SUFFIX}"


def cache_file(
  key: CacheKey,
  cache: str | os.PathLike[str] | bool,  # noqa: FBT001 (a path or True: the adapters' `cache` option)
) -> Path:
  """The `.rayw` file of `key`: `cache` itself when it names one, else a file in directory `cache`.

  `cache` True means `cache_dir()` (DEFAULT_DIR when caching is off).
  """
  if isinstance(cache, bool):
    if not cache:
      raise ValueError("cache=False names no file")
    return (cache_dir() or Path(DEFAULT_DIR).expanduser()) / key.file_name()
  if os.fspath(cache).endswith(SUFFIX):
    return Path(cache).expanduser()
  return Path(cache).expanduser() / key.file_name()


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class Dependency:
  """A file a scene was read from: absolute path, mtime and size (-1, -1: missing when read)."""

  path: str
  mtime_ns: int
  size: int

  def to_json(self, root: Path) -> list[Json]:
    """[path, mtime_ns, size]: the path relative to `root` for a file under it, else absolute (a
    file outside the source's tree is the same file wherever the tree is mounted)."""
    try:
      relative = os.path.relpath(self.path, root)
    except ValueError:
      return [self.path, self.mtime_ns, self.size]
    inside = relative != os.pardir and not relative.startswith(os.pardir + os.sep)
    return [relative if inside else self.path, self.mtime_ns, self.size]


def _stat(path: str) -> Dependency:
  """The `Dependency` of `path` now (a missing or non-regular file is -1, -1)."""
  try:
    st = Path(path).stat()
  except OSError:
    return Dependency(path=path, mtime_ns=-1, size=-1)
  if not stat.S_ISREG(st.st_mode):
    return Dependency(path=path, mtime_ns=-1, size=-1)
  return Dependency(path=path, mtime_ns=st.st_mtime_ns, size=st.st_size)


def stat_files(paths: Iterable[str]) -> list[Dependency]:
  """`Dependency` of every path (sorted, unique), stat-ed in parallel (one synchronous pass)."""
  unique = sorted(set(paths))
  if len(unique) <= 1:
    return [_stat(p) for p in unique]
  with concurrent.futures.ThreadPoolExecutor(min(STAT_THREADS, len(unique))) as pool:
    return list(pool.map(_stat, unique))


def record(
  meta: dict[str, Json],
  key: CacheKey,
  dependencies: Iterable[str],
  *,
  known: Mapping[str, Dependency] | None = None,
  since_ns: int | None = None,
) -> None:
  """Stores `key` and the current state of `dependencies` (absolute paths) in scene metadata
  `meta`, the paths of files under `key.root` relative to it (`Dependency.to_json`).

  `known`: states already taken during this build (`prefetch.Prefetch.done`), not stat-ed again.
  `since_ns`: when the build started reading (`time.time_ns()`); a file modified since may have
  been read before its edit, so it is recorded as unknown (the next load rebuilds): a state taken
  here, or a known one (a prefetch's read is not the stage's: it may follow the edit the stage's
  own read preceded). File systems stamp times at their tick, never later: an edit made before the
  start is never flagged; one within a tick after it can be missed.
  """
  known = {} if known is None else known
  paths = sorted(set(dependencies))
  stats = {d.path: d for d in stat_files(p for p in paths if p not in known)}
  states = {p: known[p] if p in known else stats[p] for p in paths}
  if since_ns is not None:
    states = {p: Dependency(path=p, mtime_ns=-1, size=-1) if d.mtime_ns >= since_ns else d for p, d in states.items()}
  rows: list[Json] = [states[p].to_json(key.root) for p in paths]
  meta["cache"] = {"key": key.to_json(), "dependencies": rows}


def recorded_dependencies(meta: Mapping[str, Json], root: Path) -> list[Dependency]:
  """The dependencies `record` stored in `meta`, as absolute paths (relative ones under `root`;
  none when it holds no cache record)."""
  entry = meta.get("cache")
  found = entry.get("dependencies") if isinstance(entry, dict) else None
  rows: list[Json] = found if isinstance(found, list) else []  # annotated as in `_layout`
  out: list[Dependency] = []
  for row in rows:
    match row:
      case [str(path), int(mtime), int(size)] if type(mtime) is int and type(size) is int:
        out.append(Dependency(path=os.path.normpath(os.path.join(root, path)), mtime_ns=mtime, size=size))
  return out


def stale_dependencies(path: str | os.PathLike[str], root: Path) -> list[Dependency]:
  """The dependencies recorded in `.rayw` file `path` (absolute under `root`), of any format
  version (none when it is missing or holds no record): what a rebuild of it will read again."""
  try:
    with Path(path).open("rb") as file:
      header, _, _ = _any_header(file)
    meta = header.get("meta")
  except (OSError, ValueError, struct.error):
    return []
  return recorded_dependencies(meta, root) if isinstance(meta, dict) else []


def fresh(path: str | os.PathLike[str], key: CacheKey, *, verify: Verify = "files") -> bool:
  """Whether `.rayw` file `path` exists, was built for `key` and none of its files changed.

  `verify`: "files" compares every recorded dependency with the files now; "source" only the source
  itself (one stat), for caches whose other inputs the caller has checked or knows immutable (e.g.
  prepared scenes checked against a read-only bucket listing): on a network mount a stat costs a
  round trip each (904 files: 0.25 to 14 s on a FUSE bucket mount).
  """
  try:
    meta = read_header(path).get("meta")
  except (OSError, ValueError):
    return False
  return _fresh_meta(meta, key, verify)


def _fresh_meta(meta: Json, key: CacheKey, verify: Verify) -> bool:
  """Whether a header's `meta` records `key` and dependencies that are unchanged now (all of them,
  or the source's only: `fresh`)."""
  entry = meta.get("cache") if isinstance(meta, dict) else None
  if not isinstance(meta, dict) or not isinstance(entry, dict) or entry.get("key") != key.to_json():
    return False
  recorded = recorded_dependencies(meta, key.root)
  rows = entry.get("dependencies")
  if not isinstance(rows, list) or len(recorded) != len(rows):
    return False
  if verify == "source":
    source = os.path.normpath(key.source)
    recorded = [d for d in recorded if d.path == source]
    if len(recorded) != 1:
      return False
  return all(state == d for d, state in zip(recorded, list_files(d.path for d in recorded), strict=True))


def list_files(paths: Iterable[str]) -> list[Dependency]:
  """`Dependency` of every path (in order), read from one listing per directory, the directories
  listed in parallel.

  A network file system (FUSE bucket mounts) serves a listing with its entries' attributes in one
  round trip but each first stat of a file in a round trip of its own, which it does not overlap:
  904 files in 6 directories take 0.25 s listed and ~16 s stat-ed on a bucket mount.
  """
  wanted = list(paths)
  by_dir: dict[str, set[str]] = {}
  for p in wanted:
    by_dir.setdefault(os.path.dirname(p), set()).add(os.path.basename(p))
  if not by_dir:
    return []
  workers = min(STAT_THREADS, len(by_dir))
  with concurrent.futures.ThreadPoolExecutor(workers) as pool:
    listed = dict(zip(by_dir, pool.map(_listing, by_dir.items()), strict=True))
  missing = (-1, -1)
  out: list[Dependency] = []
  for p in wanted:
    mtime, size = listed[os.path.dirname(p)].get(os.path.basename(p), missing)
    out.append(Dependency(path=p, mtime_ns=mtime, size=size))
  return out


def _listing(item: tuple[str, set[str]]) -> dict[str, tuple[int, int]]:
  """The (mtime_ns, size) by name of the regular files among `names` in `directory` (symbolic
  links followed, as `_stat`); a directory that cannot be listed holds none."""
  directory, names = item
  out: dict[str, tuple[int, int]] = {}
  try:
    with os.scandir(directory) as entries:
      for entry in entries:
        if entry.name in names:
          with contextlib.suppress(OSError):
            st = entry.stat()
            if stat.S_ISREG(st.st_mode):
              out[entry.name] = (st.st_mtime_ns, st.st_size)
  except OSError:
    pass
  return out
