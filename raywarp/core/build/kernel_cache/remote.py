"""Prebuilt kernels from the remote kernel store: OptiX PTX and Warp module binaries a release
compiled once, downloaded instead of compiled on a cold start.

A cold first frame otherwise compiles every kernel locally: the lazy rich OptiX PTXs alone take
NVRTC 50-265 s each (one single-threaded NVVM optimisation of a huge raygen), and the first frame's
Warp modules 25-40 s. Both are content-addressed already: a PTX by its cache key
(`thin_optix.*_ptx_key`: kind, gates, arch, kernel-code digest, Warp version, OptiX headers), a Warp
module by its directory name in Warp's kernel cache (`wp_<module>_<hash>`, a hash of its generated
code and options) and its binary's name (arch). So a download either is the exact build this
process would compile, or is absent from the store and compiled locally as before.

The store (`url`): `$RAYWARP_KERNEL_STORE`, else `DEFAULT_STORE` / the raywarp version; an empty
`RAYWARP_KERNEL_STORE` turns it off. Its layout:

  <url>/ptx/files.json, <url>/ptx/<key>.<kernel code digest>.ptx.xz
  <url>/warp/<warp version>/files.json, <url>/warp/<warp version>/<module dir>/<file>.xz

every `files.json` listing each file's sha256 (`store.Listing`), checked on download. A process
reads each listing once (kept in raywarp's cache directory, refreshed once when a wanted file is not
in the copy it has). An unreachable store prints one notice and every kernel compiles locally.
"""

from __future__ import annotations

import importlib.metadata
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Final

from raywarp.cache.paths import cache_dir
from raywarp.core.build.kernel_cache import store

if TYPE_CHECKING:
  import warp as wp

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
  return f"{DEFAULT_STORE}/{importlib.metadata.version('raywarp')}"


def _local(sub: str) -> Path | None:
  """Where the listing of store directory `sub` is kept (None: caching off)."""
  root = cache_dir()
  return None if root is None else root / "kernel-store" / sub


def _listing(base: str, sub: str, want: str) -> store.Listing | None:
  """The listing of store directory `sub` holding `want` when the store lists it (refreshed once
  per process when the kept copy lacks it); None when the store is off or unreachable."""
  local = _local(sub)
  if local is None:
    return None
  key = f"{base}/{sub}"
  with _LOCK:
    if key in _LISTINGS:
      kept = _LISTINGS[key]
      if kept is None or want in kept.files or key in _REFRESHED:
        return kept
      _REFRESHED.add(key)  # a kept listing without `want`: refreshed once per process
      (local / store.FILES).unlink(missing_ok=True)
    found = _read_listing(local, key)
    if found is not None and want not in found.files and key not in _REFRESHED:
      _REFRESHED.add(key)  # the copy kept on disk by an earlier process may predate `want`
      (local / store.FILES).unlink(missing_ok=True)
      found = _read_listing(local, key)
    _LISTINGS[key] = found
    return found


def _read_listing(local: Path, key: str) -> store.Listing | None:
  """The listing at URL `key` (kept in `local`); None, with one notice per process, when the store
  cannot be reached."""
  try:
    return store.listing(local, key, None)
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


def warp_module(device: wp.Device, module: wp.Module, block_dim: int | None) -> bool:
  """Downloads the prebuilt binary and metadata of Warp module `module` for `device` at
  `block_dim` into Warp's kernel cache when the store has them: whether Warp finds them cached."""
  import warp as wp  # noqa: PLC0415

  root = wp.config.kernel_cache_dir
  if not root or not device.is_cuda:
    return False
  active = block_dim if block_dim is not None else module.options["block_dim"]
  name = module.get_module_identifier(block_dim=active)
  binary = module._get_compile_output_name(device, block_dim=active)  # noqa: SLF001  # Warp's cache naming
  meta = module._get_meta_name(block_dim=active)  # noqa: SLF001
  sub = f"warp/{wp.config.version}"
  out = Path(root) / name
  return all(_get(sub, f"{name}/{f}", out / f) for f in (binary, meta))
