"""OptiX modules: one per `(PTX, ModuleRecord)`, created once per machine and driver.

A module (`create`) is OptiX's compile of a PTX (`optixModuleCreateWithTasks`, every core:
`context.DeviceContext.module`), with OptiX's built-in curve intersection module beside it when
its record traverses curves (`pipeline.curves_module`), never NVRTC: the PTX comes from raywarp's
local PTX cache. OptiX keeps each compiled module in its local disk cache (`~/.cache/raywarp/optix`)
and a per-module lock (in-process and across processes) ensures concurrent callers compile once and
reuse the cached module.
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
import threading
import time
import weakref
from collections.abc import Generator
from typing import TYPE_CHECKING, Final

from raywarp.cache.paths import cache_dir
from raywarp.core.build.kernel_cache import local_cache
from raywarp.core.trace.optix.pipeline import curves_module, record_options

if TYPE_CHECKING:
  from raywarp.core.trace.optix.context import DeviceContext, OptixObject

_LOCK: Final = threading.Lock()
# The in-process lock of each module currently being created (by `digest`); weak so unused locks
# are collected automatically instead of growing unboundedly over long processes.
_CREATING: Final[weakref.WeakValueDictionary[str, threading.Lock]] = weakref.WeakValueDictionary()
# Seconds between two tries of a held module lock while a creation can be cancelled.
_POLL_S: Final = 0.05
_PROGRESS_FIRST_S: Final = 3.0
_PROGRESS_EVERY_S: Final = 30.0


@contextlib.contextmanager
def _compile_progress(name: str, db: object) -> Generator[None]:
  """Emits a notice + periodic heartbeat on stderr only if a local OptiX compile runs longer than
  `_PROGRESS_FIRST_S` (silent on cache hits and fast compiles)."""
  done = threading.Event()
  t0 = time.monotonic()
  announced = False

  def watch() -> None:
    nonlocal announced
    if done.wait(_PROGRESS_FIRST_S):
      return
    driver = local_cache.driver_version() or "unknown"
    loc = f", cached in {db}" if db is not None else ""
    print(
      f"raywarp: compiling OptiX module {name[:8]} for NVIDIA driver {driver} (one-time compile{loc})...",
      file=sys.stderr,
      flush=True,
    )
    announced = True
    while not done.wait(_PROGRESS_EVERY_S):
      print(
        f"raywarp: still compiling OptiX module {name[:8]} ({time.monotonic() - t0:.0f}s elapsed)...",
        file=sys.stderr,
        flush=True,
      )

  thread = threading.Thread(target=watch, name="rw_optix_progress", daemon=True)
  thread.start()
  try:
    yield
  finally:
    done.set()
    thread.join(timeout=1.0)
    if announced:
      print(
        f"raywarp: compiled OptiX module {name[:8]} in {time.monotonic() - t0:.1f}s.",
        file=sys.stderr,
        flush=True,
      )


def digest(ptx: bytes, record: local_cache.ModuleRecord) -> str:
  """The name of the module of `ptx` with options `record` (its lock file)."""
  return hashlib.blake2b(ptx + repr(record).encode(), digest_size=12).hexdigest()


@contextlib.contextmanager
def _exclusive(name: str, stop: threading.Event | None) -> Generator[None]:
  """Holds module `name`'s lock: in this process, and across processes (a lock file in raywarp's
  cache directory; none with caching off). A set `stop` ends the wait for another holder
  (RuntimeError): a cancelled creation does not wait out another process's."""
  with _LOCK:
    lock = _CREATING.get(name)
    if lock is None:
      lock = threading.Lock()
      _CREATING[name] = lock
  while not lock.acquire(timeout=_POLL_S):
    _check(stop)
  try:
    user = cache_dir()
    if user is None:
      yield
      return
    path = user / "optix" / "locks" / f"{name}.lock"
    while True:
      with local_cache.locked(path, wait=stop is None) as held:
        if held:
          yield
          return
      _check(stop)
      time.sleep(_POLL_S)
  finally:
    lock.release()


def _check(stop: threading.Event | None) -> None:
  """Raises when `stop` is set (a cancelled creation)."""
  if stop is not None and stop.is_set():
    raise RuntimeError("the OptiX module creation was cancelled")


def create(
  ctx: DeviceContext, ptx: bytes, record: local_cache.ModuleRecord, stop: threading.Event | None = None
) -> OptixObject:
  """The OptiX module of `ptx` compiled with `record`, created once across threads and processes
  (`_exclusive`) and cached in OptiX's local disk cache."""
  name = digest(ptx, record)
  with _exclusive(name, stop):
    with _compile_progress(name, ctx.cache_db):
      return make(ctx, ptx, record, stop)


def make(ctx: DeviceContext, ptx: bytes, record: local_cache.ModuleRecord, stop: threading.Event | None = None) -> OptixObject:
  """`create`'s module made by OptiX (from its disk cache, or compiled), with the curve module
  created first when `record.has_curves` is set."""
  options = record_options(record, calls=())
  try:
    if record.has_curves:
      curves_module(ctx, options)
    return ctx.module(options.module, options.pipeline, ptx, stop)
  except Exception as e:
    raise RuntimeError(f"OptiX could not create the program module: {e}") from e
