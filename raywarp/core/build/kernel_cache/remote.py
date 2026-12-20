"""Prebuilt kernels from the remote kernel store: OptiX PTX and Warp module binaries a release
compiled once, downloaded instead of compiled on a cold start.

A cold first frame otherwise compiles every kernel locally: the lazy rich OptiX PTXs alone take
NVRTC 50-265 s each (one single-threaded NVVM optimisation of a huge raygen), and the first frame's
Warp modules 25-40 s. Both are content-addressed already: a PTX by its cache key
(`thin_optix.*_ptx_key`: kind, gates, arch, kernel-code digest, Warp version, OptiX headers), a Warp
module by its directory name in Warp's kernel cache (`wp_<module>_<hash>`, a hash of its generated
code and options) and its binary's name (arch). So a download either is the exact build this
process would compile, or is absent from the store and compiled locally as before. Hooks: the OptiX
PTX compile (`trace/optix/pipeline.PtxCompile`) and Warp's `Module._compile` (`install`, through
`module_lock.install`), which Warp calls only when a load misses its loaded executables.

The store (`url`): `$RAYWARP_KERNEL_STORE`, else `DEFAULT_STORE` / `kernel_pins.RELEASE`; an empty
`RAYWARP_KERNEL_STORE` turns it off. Its layout:

  <url>/ptx/files.json, <url>/ptx/<key>.<kernel code digest>.ptx.xz
  <url>/warp/<warp version>/files.json, <url>/warp/<warp version>/<module dir>/<file>.xz

every `files.json` listing each file's sha256 (`store.Listing`), checked on download. The default
store's listings are pinned (`kernel_pins.PINS`, the sha256 of each `files.json`): one that is not
the pinned file raises `store.PinMismatch`, and a directory without a pin is never read. A store
named by `RAYWARP_KERNEL_STORE` is unpinned. A process reads each listing once (kept in raywarp's
cache directory; an unpinned one is refreshed once when a wanted file is not in the copy it has). An
unreachable store prints one notice and every kernel compiles locally.
"""

from __future__ import annotations

import functools
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Final

import warp as wp
from warp._src import context as warp_context

from raywarp.cache.paths import cache_dir
from raywarp.core.build.kernel_cache import kernel_pins, store

# The variable naming the store's base URL (empty: no store).
STORE_ENV: Final = "RAYWARP_KERNEL_STORE"
# The default store: the release's folder of raywarp's asset bucket.
DEFAULT_STORE: Final = f"{store.bucket_url('blanchon/raywarp-assets')}/kernels"

_LOCK: Final = threading.Lock()
# Per remote directory URL: its listing, None once it proved unreachable in this process.
_LISTINGS: dict[str, store.Listing | None] = {}
_REFRESHED: set[str] = set()
_WARNED: list[bool] = [False]


def url() -> str | None:
  """The store's base URL (None: off)."""
  value = os.environ.get(STORE_ENV)
  if value is not None:
    return value.rstrip("/") or None
  return f"{DEFAULT_STORE}/{kernel_pins.RELEASE}"


def _pin(base: str, sub: str) -> str | None:
  """The sha256 `files.json` of store directory `sub` must have ("": none may be read; None:
  unpinned, a store named by `RAYWARP_KERNEL_STORE`)."""
  if base != f"{DEFAULT_STORE}/{kernel_pins.RELEASE}":
    return None
  return kernel_pins.PINS.get(sub, "")


def _local(sub: str) -> Path | None:
  """Where the listing of store directory `sub` is kept (None: caching off)."""
  root = cache_dir()
  return None if root is None else root / "kernel-store" / sub


def _listing(base: str, sub: str, want: str) -> store.Listing | None:
  """The listing of store directory `sub` holding `want` when the store lists it (refreshed once
  per process when the kept copy lacks it); None when the store is off or unreachable."""
  local = _local(sub)
  pin = _pin(base, sub)
  if local is None or pin == "":
    return None
  key = f"{base}/{sub}"
  with _LOCK:
    if key in _LISTINGS:
      kept = _LISTINGS[key]
      if kept is None or want in kept.files or key in _REFRESHED or pin is not None:
        return kept
      _REFRESHED.add(key)  # a kept listing without `want`: refreshed once per process
      (local / store.FILES).unlink(missing_ok=True)
    found = _read_listing(local, key, pin)
    if found is not None and want not in found.files and key not in _REFRESHED and pin is None:
      _REFRESHED.add(key)  # the copy kept on disk by an earlier process may predate `want`
      (local / store.FILES).unlink(missing_ok=True)
      found = _read_listing(local, key, pin)
    _LISTINGS[key] = found
    return found


def _read_listing(local: Path, key: str, pin: str | None) -> store.Listing | None:
  """The listing at URL `key` (kept in `local`), the file of sha256 `pin` when pinned; None, with
  one notice per process, when the store cannot be reached."""
  try:
    return store.listing(local, key, pin)
  except store.FetchError as e:
    if not _WARNED[0]:
      _WARNED[0] = True
      print(f"raywarp: the kernel store is unreachable ({e}): compiling kernels locally", file=sys.stderr, flush=True)
    return None


def _get(sub: str, rel: str, dest: Path) -> bool:
  """Downloads store file `sub/rel` into `dest` when the store lists it: whether `dest` exists."""
  if dest.is_file():
    return True
  base = url()
  if base is None:
    return False
  files = _listing(base, sub, rel)
  if files is None or rel not in files.files:
    return False
  folder = "/".join([base, sub, *Path(rel).parts[:-1]])
  name = Path(rel).name
  stage = dest.with_name(f".{dest.name}.{os.getpid()}.{threading.get_ident()}")
  try:
    failed = store.fetch(stage, folder, store.Listing({name: files.files[rel]}), [name])
    if failed:
      print(f"raywarp: kernel store download failed ({failed[name]}): compiling locally", file=sys.stderr, flush=True)
      return False
    os.replace(stage / name, dest)
  finally:
    shutil.rmtree(stage, ignore_errors=True)
  return True


def ptx(key: str, code: str, dest: Path) -> bytes | None:
  """The prebuilt PTX of cache key `key` compiled from kernel code `code` (`kernel_code` digest:
  not every key names it), downloaded to `dest` (None: not in the store)."""
  if not _get("ptx", f"{key}.{code}.ptx", dest):
    return None
  return dest.read_bytes()


def _fetch_warp(
  module: warp_context.Module, device: wp.Device | None, output_dir: object, output_name: object, options: object
) -> None:
  """Downloads module `module`'s binary `output_name` and its metadata into Warp's cache directory
  `output_dir` when the store has both (a compile of the default cache layout for a CUDA device)."""
  root = wp.config.kernel_cache_dir
  if device is None or not device.is_cuda or not root or not isinstance(output_dir, str | os.PathLike):
    return
  if not isinstance(output_name, str) or not isinstance(options, dict):
    return
  out = Path(output_dir)
  if out.parent != Path(root):
    return
  meta = module._get_meta_name(block_dim=options["block_dim"])  # noqa: SLF001  # Warp's cache naming
  sub = f"warp/{wp.config.version}"
  for name in (output_name, meta):  # the metadata last: Warp reads the pair as cached
    if not _get(sub, f"{out.name}/{name}", out / name):
      return


_WARP_COMPILE: Final = warp_context.Module._compile  # noqa: SLF001


# `Module._compile` with its binary first downloaded from the store when Warp's cache lacks it
# (Warp then finds it cached and compiles nothing). Warp calls it only when a load misses its
# loaded executables, so launches pay nothing. Warp's own docstring and signature are kept
# (`tests/contracts/test_warp_private.py` reads them).
@functools.wraps(_WARP_COMPILE)
def _compile(  # noqa: PLR0913  # Warp's `Module._compile`
  self: warp_context.Module,
  device: wp.Device | None = None,
  output_dir: str | os.PathLike[str] | None = None,
  output_name: str | None = None,
  output_arch: int | None = None,
  use_ptx: bool | None = None,
  options: dict[str, object] | None = None,
) -> bool:
  _fetch_warp(self, device, output_dir, output_name, options)
  return _WARP_COMPILE(self, device, output_dir, output_name, output_arch, use_ptx, options)


def install() -> None:
  """Makes Warp's module compiles download from the store first (idempotent)."""
  warp_context.Module._compile = _compile  # noqa: SLF001
