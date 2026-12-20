"""Compiled OptiX PTX cache, compile options, and SBT/program-group helpers for `OptixThinPipeline`.

The fixed OptiX modules compile once to PTX for `context.ptx_arch` (`PtxCompile`, cached locally
in `~/.cache/raywarp/ptx/`), then OptiX creates the module via `trace/optix/modules.py` and links
the raygen, miss, and hit-group program groups using the helpers here.
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import dataclasses
import json
import os
import re
import threading
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.cache.paths import cache_dir
from raywarp.core.build.kernel_cache import kernel_code, local_cache, remote
from raywarp.core.trace.optix import api
from raywarp.core.trace.optix.device import intrinsics as device
from raywarp.core.trace.optix.gas import curve_build_flags

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.trace.optix.context import DeviceContext, OptixObject
  from raywarp.core.trace.optix.device import params as params_lib

# Launch indices of one optixLaunch (OptiX's limit: width * height * depth <= 2^30).
MAX_LAUNCH: Final = 1 << 30
# Warp suffixes PTX entry names with a content hash.
_ENTRY_HASH: Final = re.compile(r"_[0-9a-f]{8}$")


@final
@dataclasses.dataclass(frozen=True, slots=True)
class CompileOptions:
  """A build's module and pipeline compile options, with the host arrays they point to.

  Attributes:
    module: OptixModuleCompileOptions (payload types, bound values, register cap).
    pipeline: OptixPipelineCompileOptions.
  """

  module: api.ModuleCompileOptions
  pipeline: api.PipelineCompileOptions


def compile_options(
  *,
  has_curves: bool,
  has_custom: bool,
  max_registers: int,
  opacity_micromaps: bool,
  bound: params_lib.BoundWords = (),
) -> CompileOptions:
  """The compile options of an OptiX module (`max_registers` 0: OptiX's default;
  `opacity_micromaps`: some GAS has them, `omm/micromaps.py`)."""
  flags = api.PRIMITIVE_TYPE_FLAGS_TRIANGLE
  flags |= api.PRIMITIVE_TYPE_FLAGS_CUSTOM if has_custom else 0
  flags |= api.PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR if has_curves else 0
  pco = api.PipelineCompileOptions(
    usesMotionBlur=0,
    traversableGraphFlags=api.TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING,
    numPayloadValues=0,  # typed payloads: the module's `payloadTypes`
    numAttributeValues=device.NUM_ATTRIBUTE,
    exceptionFlags=api.EXCEPTION_FLAG_NONE,
    pipelineLaunchParamsVariableName=b"params",
    usesPrimitiveTypeFlags=flags,
    allowOpacityMicromaps=int(opacity_micromaps),
  )
  # Payload type 0: camera / closest / occlusion traces; 1: translucent shadow traces.
  types = (device.payload_semantics(), device.shadow_payload_semantics())
  payload = (api.PayloadType * len(types))(*[api.PayloadType(len(sem), (ctypes.c_uint * len(sem))(*sem)) for sem in types])
  values = [ctypes.create_string_buffer(value, len(value)) for _, value in bound]
  entries = (api.ModuleCompileBoundValueEntry * max(len(bound), 1))()
  for entry, (offset, value), buf in zip(entries, bound, values, strict=False):
    entry.pipelineParamOffsetInBytes, entry.sizeInBytes = offset, len(value)
    entry.boundValuePtr = ctypes.cast(buf, ctypes.c_void_p)
    entry.annotation = f"params+{offset}".encode()
  mco = api.ModuleCompileOptions(
    maxRegisterCount=max_registers or api.COMPILE_DEFAULT_MAX_REGISTER_COUNT,
    optLevel=api.COMPILE_OPTIMIZATION_DEFAULT,
    debugLevel=api.COMPILE_DEBUG_LEVEL_NONE,
    numBoundValues=len(bound),
    numPayloadTypes=len(types),
    payloadTypes=payload,
  )
  mco.boundValues = entries
  # The bound values' bytes: `boundValuePtr` is a plain address, so `entries` does not hold them.
  entries._values = values  # pyrefly: ignore[missing-attribute]  # ctypes arrays take attributes
  return CompileOptions(module=mco, pipeline=pco)


def curves_module(ctx: DeviceContext, options: CompileOptions) -> int:
  """OptiX's built-in intersection module of linear curves (sphere and capsule instances) beside
  a module of `options` (owned by OptiX, kept in its disk cache)."""
  curve_options = api.BuiltinISOptions(
    builtinISModuleType=api.PRIMITIVE_TYPE_ROUND_LINEAR,
    usesMotionBlur=0,
    buildFlags=curve_build_flags(),
    curveEndcapFlags=0,  # round end caps (the default for linear curves)
  )
  return ctx.builtin_is_module(options.module, options.pipeline, curve_options)


def record_options(record: local_cache.ModuleRecord, *, calls: tuple[str, ...] = ()) -> CompileOptions:  # noqa: ARG001
  """The compile options of a `local_cache.ModuleRecord`."""
  return compile_options(
    has_curves=record.has_curves,
    has_custom=record.has_custom,
    max_registers=record.max_registers,
    opacity_micromaps=record.opacity_micromaps,
    bound=tuple((offset, bytes.fromhex(value)) for offset, value in record.bound),
  )


# Held while a compile defines its programs' Warp module (`build`): two definitions at once race on
# the `wp.func`s they share and emit different code under one cache key (a build on 32 threads gave
# 3 of 3 sampled modules other hashes than one built alone). NVRTC still runs in parallel.
_BUILD_LOCK: Final = threading.Lock()


@final
class PtxCompile:
  """The programs' PTX for `arch`: read from raywarp's local PTX cache, else downloaded from the
  kernel store (`kernel_cache/remote.py`) or compiled, on a daemon background thread, and stored in
  the cache (`compile_once`).

  Attributes:
    module: the programs' Warp module (None: the PTX came from the cache).
  """

  def __init__(
    self,
    build: Callable[[], wp.Module],
    arch: int,
    key: str,
    *,
    code_version: str | None = None,
  ) -> None:
    """Reads the cached PTX of `key` (`read_ptx`), else defines the programs (`build`) and starts
    compiling."""
    self._code = kernel_code.version() if code_version is None else code_version
    self._path = _ptx_path(key)
    self._bytes = read_ptx(key, code_version=self._code)
    self.module: wp.Module | None = None
    self._thread: threading.Thread | None = None
    self._future: concurrent.futures.Future[bytes] | None = None
    self._raised = False  # `result` raised the compile's failure
    if self._bytes is None:
      fut: concurrent.futures.Future[bytes] = concurrent.futures.Future()
      self._future = fut
      path = self._path
      code = self._code

      def _worker() -> None:
        if not fut.set_running_or_notify_cancel():
          return
        try:
          fetched = fetch_ptx(path, code)
          if fetched is not None:
            fut.set_result(fetched)
            return
          with _BUILD_LOCK:
            mod = build()
          self.module = mod
          fut.set_result(self._compile(mod, arch, path, code))
        except BaseException as exc:  # noqa: BLE001
          fut.set_exception(exc)
        finally:
          # Release the Warp Module AST graph once NVRTC finishes so background caches never pin it.
          self.module = None

      self._thread = threading.Thread(target=_worker, name="rw_optix_ptx", daemon=True)
      self._thread.start()

  @staticmethod
  def _compile(module: wp.Module, arch: int, path: Path | None, code: str) -> bytes:
    """NVRTC compile of the PTX for `arch` (releases the GIL), stored at `path` (atomically)."""
    return compile_once(
      path,
      lambda: wp.compile_aot_module(module, arch=arch, use_ptx=True)[0].read_bytes(),
      code_version=code,
    )

  @property
  def ready(self) -> bytes | None:
    """The PTX when it was read (cache or bundle), None while it compiles."""
    return self._bytes if self._thread is None else None

  @property
  def done(self) -> bool:
    """Whether the PTX is at hand: read, or its background compile finished (or failed)."""
    return self._future is None or self._future.done()

  @property
  def failed(self) -> bool:
    """Whether the background compile finished with an exception."""
    return self._future is not None and self._future.done() and self._future.exception() is not None

  def result(self) -> bytes:
    """The PTX (waits; re-raises a compile error)."""
    if self._bytes is not None:
      return self._bytes
    if self._future is None:
      raise RuntimeError("PtxCompile without a compile")
    try:
      self._bytes = self._future.result()
      return self._bytes
    except BaseException:
      self._raised = True
      raise
    finally:
      if self._thread is not None:
        self._thread.join(timeout=5.0)
        self._thread = None

  def join(self) -> None:
    """Waits for the compile to end (a release). Raises its failure only when `result` never did."""
    if self._future is None:
      return
    concurrent.futures.wait([self._future])
    if self._thread is not None:
      self._thread.join(timeout=5.0)
      self._thread = None
    error = self._future.exception()
    if error is not None and not self._raised:
      self._raised = True
      raise error


# PTX files the cache keeps (the most recently used; every code edit makes a new key).
MAX_CACHED_PTX: Final = 256


def read_ptx(key: str, *, code_version: str | None = None) -> bytes | None:
  """The cached PTX of `key` from raywarp's local PTX cache (`None` on cache miss). No compile."""
  return _read(_ptx_path(key), code_version=code_version)


def _ptx_path(key: str) -> Path | None:
  """Where the PTX of `key` is cached (raywarp's cache directory's `ptx/`; None: caching off)."""
  root = cache_dir()
  return None if root is None else root / "ptx" / f"{key}.ptx"


def fetch_ptx(path: Path | None, code_version: str) -> bytes | None:
  """The PTX of cache file `path` downloaded from the kernel store and stored in the cache (None:
  caching off, or the store does not have it). One process downloads it at a time (`compile_once`'s
  lock), a process waiting on that lock reads it."""
  if path is None:
    return None
  with local_cache.locked(path.with_suffix(".lock")):
    ptx = _read(path, code_version=code_version)
    if ptx is not None:
      return ptx
    staged = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.download")
    try:
      ptx = remote.ptx(path.stem, code_version, staged)
      if ptx is None:
        return None
      if not ptx.rstrip(b"\0 \t\r\n").endswith(b"}"):
        raise RuntimeError(f"the kernel store's PTX {path.stem} is truncated")
      _store(path, ptx, code_version=code_version)
      return ptx
    finally:
      staged.unlink(missing_ok=True)


def compile_once(
  path: Path | None,
  compile_ptx: Callable[[], bytes],
  *,
  code_version: str | None = None,
) -> bytes:
  """The PTX of cache file `path`: compiled (`compile_ptx`) and stored by one process at a time
  (a lock beside it), so that a process starting the same build meanwhile waits and reads it
  (None: no cache, compiled)."""
  if path is None:
    return compile_ptx()
  code = kernel_code.version() if code_version is None else code_version
  with local_cache.locked(path.with_suffix(".lock")):
    ptx = _read(path, code_version=code)
    if ptx is None:
      ptx = compile_ptx()
      _store(path, ptx, code_version=code)
    return ptx


def _read(path: Path | None, *, code_version: str | None = None) -> bytes | None:
  """The cached PTX at `path` (its use time refreshed), None when absent, unreadable or stale."""
  if path is None:
    return None
  expected = kernel_code.version() if code_version is None else code_version
  try:
    meta = json.loads(path.with_suffix(".json").read_text())
    code = meta.get("code") if isinstance(meta, dict) else None
    data = path.read_bytes() if code == expected else None
    if data is None:
      return None
    os.utime(path)
  except (OSError, ValueError, KeyError, TypeError):
    return None
  if not data.rstrip(b"\0 \t\r\n").endswith(b"}"):
    warnings.warn(f"raywarp: the cached PTX {path} is truncated: compiling it again", RuntimeWarning, stacklevel=3)
    path.unlink(missing_ok=True)
    return None
  return data


def _store(path: Path, ptx: bytes, *, code_version: str | None = None) -> None:
  """Stores `ptx` at `path` with its `<key>.json` code-version metadata, pruning old entries
  beyond `MAX_CACHED_PTX` without ever unlinking POSIX `.lock` files."""
  partial = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.partial")
  meta = {"code": kernel_code.version() if code_version is None else code_version}
  try:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial.write_bytes(ptx)
    partial.replace(path)
    partial.write_text(json.dumps(meta))
    partial.replace(path.with_suffix(".json"))
    entries: list[tuple[float, Path]] = []
    for p in path.parent.glob("*.ptx"):
      try:
        entries.append((p.stat().st_mtime, p))
      except FileNotFoundError:
        continue
    entries.sort(key=lambda item: item[0])
    for _, old in entries[: max(0, len(entries) - MAX_CACHED_PTX)]:
      if old == path:
        continue
      # Never unlink `.lock`: unlinking a POSIX flock file breaks mutual exclusion across processes.
      for suffix in (".ptx", ".json"):
        old.with_suffix(suffix).unlink(missing_ok=True)
  except OSError as e:
    partial.unlink(missing_ok=True)
    warnings.warn(
      f"the OptiX PTX cache {path.parent} cannot be written ({e}): the programs compile again next start", stacklevel=2
    )


def forget(key: str) -> None:
  """Deletes the cached PTX of `key` (OptiX rejected it: the next build compiles it again)."""
  path = _ptx_path(key)
  if path is not None:
    path.unlink(missing_ok=True)
    path.with_suffix(".json").unlink(missing_ok=True)


def entry_names(ptx: bytes, required: list[str]) -> dict[str, str]:
  """OptiX program semantic name (e.g. '__raygen__primary') -> PTX entry, for every `required` one.

  Raises:
    RuntimeError: when a program is not found (Warp mangles kernel names with a hash suffix).
  """
  names = {}
  for entry in re.findall(rb"\.entry\s+([A-Za-z_][A-Za-z0-9_]*)", ptx):
    entry = entry.decode()
    names[_ENTRY_HASH.sub("", entry)] = entry
  missing = [name for name in required if name not in names]
  if missing:
    raise RuntimeError(
      f"OptiX programs {missing} not found among the PTX entries {sorted(names.values())}: "
      "Warp's kernel name mangling may have changed (expected <name>_<8 hex digits>)"
    )
  return names


def _records(groups: list[OptixObject], device: wp.Device) -> wp.array[wp.uint8, [int]]:
  """The SBT records (headers only) of `groups`, on `device`."""
  header = api.SBT_RECORD_HEADER_SIZE
  out = np.zeros((len(groups), header), np.uint8)
  t = api.table()
  for g, row in zip(groups, out, strict=True):
    api.check(t.optixSbtRecordPackHeader(g.handle, row.ctypes.data), "optixSbtRecordPackHeader")
  return wp.array(out.reshape(-1), dtype=wp.uint8, device=device)


def _single(kind: int, module: OptixObject, entry: str) -> api.ProgramGroupDesc:
  """A raygen or miss program group description (`kind`) of `entry` in `module`."""
  desc = api.ProgramGroupDesc(kind=kind)
  one = desc.raygen if kind == api.PROGRAM_GROUP_KIND_RAYGEN else desc.miss
  one.module, one.entryFunctionName = module.handle, entry.encode()
  return desc


# (module handle, entry name) of a hit group's program (entry None: a built-in intersector).
type Program = tuple[int, str | None]


def _hitgroup(ch: Program | None, *, ah: Program | None = None, is_: Program | None = None) -> api.ProgramGroupDesc:
  """A hit group description: optional closest hit `ch`, any hit `ah` and intersection `is_`."""
  desc = api.ProgramGroupDesc(kind=api.PROGRAM_GROUP_KIND_HITGROUP)
  h = desc.hitgroup
  if ch is not None:
    h.moduleCH, h.entryFunctionNameCH = ch[0], (ch[1] or "").encode()
  if ah is not None:
    h.moduleAH, h.entryFunctionNameAH = ah[0], (ah[1] or "").encode()
  if is_ is not None:
    h.moduleIS = is_[0]
    h.entryFunctionNameIS = is_[1].encode() if is_[1] is not None else None
  return desc
