"""A kernel image: the Warp kernel cache of a renderer build, made ahead of time
(`tools/release/software_kernels.py`) and read-only where it runs.

Layout of an image directory:

  manifest.json                    the build key and one entry per module variant
  warp/<warp version>/files.json   sha256 and size of every other file there (`store.Listing`, as
                                   `tools/release/kernel_store.py pack` lists them)
  warp/<warp version>/wp_<module>_<hash>/<module id>.sm<arch>.cubin, <module id>.meta

`warp/` is Warp's own kernel cache layout (`wp.config.kernel_cache_dir` is `<image>/warp`), so a
module loads from it as from any warm cache, when its first launch needs it.

The key (`process_key`) names everything a binary depends on besides its module hash: the raywarp
sources, the caller's adapter files and kernel modules (digests; the modules by import name),
Python, the Warp wheel (version and the digest
of its installed RECORD) and the CUDA toolkit Warp compiles with, the driver, the GPU architecture
and Warp's compile settings. The builder writes its own process's key; a process running on the
image computes its own and compares them field by field. Each entry adds the module's full hash
and block size: two variants of one module (block sizes, or kernels added by factories) are two
directories.

`check_files` verifies an image against its listing, `mismatches` a key against a process's:
what a process running on the image checks before it loads anything.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final, final

from raywarp.core.build.kernel_cache import store

FORMAT: Final = 1
MANIFEST: Final = "manifest.json"
WARP_DIR: Final = "warp"
# Warp settings that change a module's code or binary (`warp.config`).
CONFIG_FIELDS: Final = (
  "mode",
  "optimization_level",
  "verify_fp",
  "verify_cuda",
  "max_unroll",
  "enable_backward",
  "lineinfo",
  "line_directives",
  "compile_time_trace",
  "cuda_output",
  "ptx_target_arch",
  "llvm_cuda",
  "use_precompiled_headers",
  "enable_vector_component_overwrites",
  "enable_wide_array_access",
  "default_grid_stride",
  "enable_mathdx_gemm",
  "enable_mathdx_solver",
  "enable_mathdx_fft",
  "deterministic",
  "cache_kernels",
)
# Key fields a build records but a process cannot measure: the commits the sources came from
# (their content is the `sources` digest).
RECORDED_ONLY: Final = frozenset({"commits"})


class ImageError(RuntimeError):
  """The kernel image cannot serve this process: damaged, or built for another key."""


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Entry:
  """One module variant of an image.

  Attributes:
    dir: its directory under the image's Warp cache (`Module.get_module_identifier`).
    name: the Warp module's name.
    hash: its full module hash at `block_dim` (hex).
    block_dim: the block size it is built (and launched) with.
    files: its binary and metadata file names.
    origin: what defines it (a Python module or a factory call).
    source: the Python module its kernels come from.
  """

  dir: str
  name: str
  hash: str
  block_dim: int
  files: tuple[str, ...]
  origin: str
  source: str


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Manifest:
  """An image's key and entries (`manifest.json`)."""

  key: Mapping[str, object]
  entries: Mapping[str, Entry]

  def encode(self) -> bytes:
    """Its canonical JSON bytes."""
    entries = [dataclasses.asdict(e) for _, e in sorted(self.entries.items())]
    return json.dumps({"format": FORMAT, "key": self.key, "entries": entries}, indent=1, sort_keys=True).encode()

  @staticmethod
  def parse(data: bytes) -> Manifest:
    """The manifest of `manifest.json`'s bytes.

    Raises:
      ImageError: another format, or damaged.
    """
    try:
      raw = json.loads(data)
      if raw["format"] != FORMAT:
        raise ImageError(f"kernel image format {raw['format']}, this raywarp reads {FORMAT}")
      entries = {e["dir"]: Entry(**{**e, "files": tuple(e["files"])}) for e in raw["entries"]}
      return Manifest(raw["key"], entries)
    except (ValueError, KeyError, TypeError) as e:
      raise ImageError(f"damaged kernel image manifest ({e})") from e

  @property
  def modules(self) -> tuple[str, ...]:
    """The caller kernel modules it was built with (import names, sorted)."""
    declared = self.key.get("modules") or {}
    return tuple(sorted(declared))  # pyrefly: ignore[bad-argument-type]

  @property
  def digest(self) -> str:
    """A short digest of its key and entries (the image's name in errors)."""
    return hashlib.sha256(self.encode()).hexdigest()[:16]


def _sha256(data: bytes) -> str:
  return hashlib.sha256(data).hexdigest()


def tree_digest(files: Iterable[tuple[str, Path]]) -> str:
  """Digest of files given as (name, path): names and contents, in name order."""
  h = hashlib.sha256()
  for name, path in sorted(files):
    h.update(name.encode() + b"\0" + hashlib.sha256(path.read_bytes()).digest())
  return h.hexdigest()


def sources_digest() -> str:
  """Digest of every file of the installed raywarp package (compiled bytecode aside)."""
  import raywarp  # noqa: PLC0415

  root = Path(raywarp.__file__).parent
  files = (
    (p.relative_to(root).as_posix(), p)
    for p in root.rglob("*")
    if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
  )
  return tree_digest(files)


def adapter_digest(files: Sequence[Path]) -> str:
  """Digest of a caller's adapter files (by base name and content)."""
  return tree_digest((p.name, p) for p in files)


def module_digests(modules: Sequence[str]) -> dict[str, str]:
  """sha256 of the source file of each caller kernel module of `modules`, by import name (found
  with `importlib.util.find_spec`: a package of a dotted name is imported, the module is not).

  Raises:
    ImageError: a module without a source file.
  """
  out = {}
  for name in sorted(set(modules)):
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None or not Path(spec.origin).is_file():
      raise ImageError(f"kernel module {name!r} has no source file")
    out[name] = _sha256(Path(spec.origin).read_bytes())
  return out


# Files an installer writes beside a wheel's own (where it was installed from, by what), and the
# bytecode it compiles: not the wheel's content.
_INSTALLER_FILES: Final = ("/INSTALLER", "/REQUESTED", "/direct_url.json")


def _warp_wheel() -> dict[str, str]:
  """The installed Warp distribution: version (with its local label, e.g. `+cu12`) and a digest of
  its RECORD's entries for the wheel's own files (path and hash; the installer's files and bytecode
  aside, so that one wheel installed from anywhere has one digest).

  Raises:
    ImageError: when Warp is not an installed distribution with a RECORD.
  """
  dist = importlib.metadata.distribution("warp-lang")
  record = dist.read_text("RECORD")
  if record is None:
    raise ImageError("the installed warp-lang has no RECORD: its wheel cannot be identified")
  own = sorted(
    line.rsplit(",", 1)[0]
    for line in record.splitlines()
    if line.count(",") >= 2
    and line.split(",")[1]
    and "__pycache__/" not in line
    and not line.split(",")[0].endswith(_INSTALLER_FILES)
  )
  return {"version": dist.version, "record": _sha256("\n".join(own).encode())}


def warp_settings() -> dict[str, object]:
  """`CONFIG_FIELDS` of `warp.config`, as JSON values."""
  import warp as wp  # noqa: PLC0415

  return {name: _plain(getattr(wp.config, name, None)) for name in CONFIG_FIELDS}


def _plain(value: object) -> object:
  return value if value is None or isinstance(value, (bool, int, float, str)) else str(value)


def process_key(
  *, adapter: Sequence[Path] = (), commits: Mapping[str, str] | None = None, modules: Sequence[str] = ()
) -> dict[str, object]:
  """This process's key (see the module doc), Warp initialized: the architecture of its CUDA
  devices (`cpu` without one); `modules`: caller kernel modules (`module_digests`).

  Raises:
    ImageError: visible CUDA devices of several architectures.
  """
  import warp as wp  # noqa: PLC0415
  from warp._src import context as warp_context  # noqa: PLC0415

  wp.init()
  runtime = warp_context.runtime
  archs = sorted({d.arch for d in wp.get_cuda_devices()})
  if len(archs) > 1:
    raise ImageError(f"a kernel image serves one GPU architecture; visible CUDA devices: {archs}")
  return {
    "sources": sources_digest(),
    "adapter": adapter_digest(adapter),
    "modules": module_digests(modules),
    "commits": dict(commits or {}),
    "python": f"{platform.python_implementation()} {platform.python_version()}",
    "warp": _warp_wheel(),
    "toolkit": ".".join(map(str, runtime.toolkit_version or ())),
    "driver": ".".join(map(str, runtime.driver_version or ())),
    "arch": f"sm{archs[0]}" if archs else "cpu",
    "settings": warp_settings(),
  }


def mismatches(built: Mapping[str, object], running: Mapping[str, object]) -> list[str]:
  """The key fields where `running` differs from `built` (`RECORDED_ONLY` aside)."""
  return [
    f"{name}: image {built.get(name)!r}, process {running.get(name)!r}"
    for name in sorted(set(built) | set(running))
    if name not in RECORDED_ONLY and built.get(name) != running.get(name)
  ]


def warp_root(image: Path) -> Path:
  """The Warp kernel cache of image `image` (`<image>/warp/<warp version>`).

  Raises:
    ImageError: when the image holds no cache, or caches of several Warp versions.
  """
  roots = sorted(p for p in (image / WARP_DIR).glob("*") if p.is_dir())
  if len(roots) != 1:
    raise ImageError(f"kernel image {image}: expected one Warp cache under {WARP_DIR}/, found {[p.name for p in roots]}")
  return roots[0]


def check_files(image: Path, manifest: Manifest) -> None:
  """Checks every file of `image`'s Warp cache against its `files.json`, and every entry's files
  against the listing.

  Raises:
    ImageError: a file missing, extra, of another size or content, or an entry's file unlisted.
  """
  root = warp_root(image)
  try:
    listing = store.Listing.parse((root / store.FILES).read_bytes()).files
  except (OSError, ValueError, KeyError, TypeError) as e:
    raise ImageError(f"kernel image {image}: unreadable {store.FILES} ({e})") from e
  present = store.Listing.under(root)
  problems = [f"missing {p}" for p in sorted(set(listing) - set(present))]
  problems += [f"unlisted {p}" for p in sorted(set(present) - set(listing))]
  problems += [
    f"entry file {entry.dir}/{name} not listed"
    for entry in manifest.entries.values()
    for name in entry.files
    if f"{entry.dir}/{name}" not in listing
  ]

  def check(rel: str) -> str | None:
    sha, size = listing[rel]
    path = present[rel]
    if path.stat().st_size != size:
      return f"size of {rel}"
    return None if store.sha256_of(path) == sha else f"content of {rel}"

  common = sorted(set(listing) & set(present))
  with concurrent.futures.ThreadPoolExecutor(min(16, os.cpu_count() or 1)) as pool:
    problems += [p for p in pool.map(check, common) if p is not None]
  if problems:
    shown = "; ".join(problems[:8]) + (f"; and {len(problems) - 8} more" if len(problems) > 8 else "")
    raise ImageError(f"kernel image {image} is damaged: {shown}")


def read(image: Path) -> Manifest:
  """The manifest of image directory `image`.

  Raises:
    ImageError: absent or damaged.
  """
  try:
    data = (image / MANIFEST).read_bytes()
  except OSError as e:
    raise ImageError(f"no kernel image at {image} ({e})") from e
  return Manifest.parse(data)
