"""Local disk-cache primitives for OptiX modules and compiled PTX: `ModuleRecord`, cross-process
advisory file locks (`locked`), OptiX cache directory resolution, and NVIDIA driver detection.

Standard library only (no Warp import).
"""

from __future__ import annotations

import contextlib
import dataclasses
import errno
import os
import sys
from collections.abc import Generator
from pathlib import Path
from typing import Final, final

if sys.platform == "win32":
  import msvcrt
else:
  import fcntl

# OptiX's disk cache file inside its cache directory (`optix_cache_dir`).
OPTIX_DB: Final = "optix7cache.db"
# OptiX's own variable naming its module cache directory (it overrides the API's location).
OPTIX_CACHE_ENV: Final = "OPTIX_CACHE_PATH"
# The NVIDIA kernel module's version line (Linux).
_DRIVER_FILE: Final = Path("/proc/driver/nvidia/version")


@final
@dataclasses.dataclass(frozen=True, slots=True)
class ModuleRecord:
  """Compile options for one OptiX module of a PTX (`trace/optix/pipeline.record_options`).

  Attributes:
    has_curves, has_custom, opacity_micromaps, max_registers: as `pipeline.compile_options`.
    bound: bound launch-parameter words, `(offset in bytes, hex bytes)`.
  """

  has_curves: bool
  has_custom: bool
  opacity_micromaps: bool
  max_registers: int
  bound: tuple[tuple[int, str], ...]


def optix_cache_dir(user: Path) -> Path:
  """OptiX's module cache directory under raywarp's cache directory `user`: `OPTIX_CACHE_PATH`,
  else `user / "optix"`."""
  return Path(os.environ.get(OPTIX_CACHE_ENV) or user / "optix").expanduser()


def driver_version() -> str:
  """The running NVIDIA driver's version (e.g. `"580.95.05"`; `""` when unknown)."""
  try:
    text = _DRIVER_FILE.read_text()
  except OSError:
    return ""
  for word in text.split():
    parts = word.split(".")
    if len(parts) >= 2 and all(p.isdigit() for p in parts):
      return word
  return ""


def _lock_file(fd: int, *, wait: bool) -> bool:
  """Acquires an exclusive advisory lock on `fd` (False when `wait` is False and already held)."""
  if sys.platform == "win32":
    if not wait:
      os.lseek(fd, 0, os.SEEK_SET)
      try:
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
      except OSError as e:
        if e.errno in (errno.EACCES, errno.EDEADLK):
          return False
        raise
      return True
    while True:
      os.lseek(fd, 0, os.SEEK_SET)
      try:
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
        return True
      except OSError as e:
        if e.errno != errno.EDEADLK:
          raise
  try:
    fcntl.flock(fd, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
  except BlockingIOError:
    return False
  return True


def _unlock_file(fd: int) -> None:
  """Releases an exclusive lock acquired by `_lock_file` on `fd`."""
  if sys.platform == "win32":
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
  else:
    fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def locked(path: Path, *, wait: bool = True) -> Generator[bool]:
  """Holds an exclusive lock on file `path` (created) for the block, across processes: True; with
  `wait` False, False at once when another holder has it."""
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a+b") as f:
    fd = f.fileno()
    if not _lock_file(fd, wait=wait):
      yield False
      return
    try:
      yield True
    finally:
      _unlock_file(fd)
