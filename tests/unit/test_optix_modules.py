"""The OptiX module service (`core/trace/optix/modules.py`) on the CPU, OptiX faked: one creation
per module across threads, cross-process lock files in the local cache, curve intersection modules,
compile failure propagation, and task cancellation."""

from __future__ import annotations

import dataclasses
import threading
import time
import types
from pathlib import Path

import pytest

from raywarp.core.build.kernel_cache import local_cache
from raywarp.core.trace.optix import api, context, modules

_PTX = b"// ptx\n.entry e()\n{\n}\n"


def _record(registers: int, bits: int = 0, *, curves: bool = False) -> local_cache.ModuleRecord:
  """A module record of register cap `registers` binding class bits `bits` (at offset 8)."""
  return local_cache.ModuleRecord(
    has_curves=curves, has_custom=False, opacity_micromaps=False, max_registers=registers, bound=((8, f"{bits:08x}"),)
  )


@dataclasses.dataclass
class FakeContext:
  """An OptiX context whose module compiles take `seconds`, recording each `(PTX, registers)` and
  the most compiles at once."""

  seconds: float = 0.0
  made: list[tuple[bytes, int]] = dataclasses.field(default_factory=list)
  curves: list[int] = dataclasses.field(default_factory=list)
  running: int = 0
  most: int = 0
  lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)
  arch: int = 120
  cache_db: Path | None = None

  def module(self, mco: object, _pco: object, ptx: bytes, stop: threading.Event | None = None) -> types.SimpleNamespace:
    with self.lock:
      self.running += 1
      self.most = max(self.most, self.running)
    time.sleep(self.seconds)
    with self.lock:
      self.running -= 1
      self.made.append((ptx, mco.maxRegisterCount))  # pyrefly: ignore[missing-attribute]
    if stop is not None and stop.is_set():
      raise RuntimeError("stopped")
    return types.SimpleNamespace(destroy=lambda: None)

  def builtin_is_module(self, mco: object, _pco: object, options: object) -> int:
    assert options.builtinISModuleType == api.PRIMITIVE_TYPE_ROUND_LINEAR  # pyrefly: ignore[missing-attribute]
    with self.lock:
      self.curves.append(mco.maxRegisterCount)  # pyrefly: ignore[missing-attribute]
    return 1


@pytest.fixture
def user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """Isolated local raywarp cache directory."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "user"))
  monkeypatch.setattr(local_cache, "driver_version", lambda: "575.1")
  return tmp_path / "user"


def test_a_module_is_created_once_at_a_time_across_threads(user: Path) -> None:
  """Threads needing the same module wait for one creation (OptiX's disk cache then serves the
  others), a lock file per module in raywarp's cache; other modules create in parallel."""
  ctx = FakeContext(seconds=0.2)
  same = [threading.Thread(target=modules.create, args=(ctx, _PTX, _record(96))) for _ in range(3)]
  for t in same:
    t.start()
  for t in same:
    t.join()
  assert ctx.most == 1 and ctx.made == [(_PTX, 96)] * 3
  assert len(list((user / "optix" / "locks").glob("*.lock"))) == 1
  ctx = FakeContext(seconds=0.2)
  other = [threading.Thread(target=modules.create, args=(ctx, _PTX, _record(r))) for r in (96, 128)]
  for t in other:
    t.start()
  for t in other:
    t.join()
  assert ctx.most == 2


def test_a_module_with_curves_creates_the_built_in_curve_module_too(user: Path) -> None:
  """A module whose record traverses curves creates OptiX's built-in curve intersection module
  with its options; one without curves creates none."""
  del user
  ctx = FakeContext()
  modules.create(ctx, _PTX, _record(96))  # pyrefly: ignore[bad-argument-type]
  assert ctx.curves == []
  modules.create(ctx, _PTX, _record(80, curves=True))  # pyrefly: ignore[bad-argument-type]
  assert ctx.curves == [80]


def test_a_failed_creation_says_so() -> None:
  """OptiX rejecting a module raises with its cause."""

  class Rejecting:
    cache_db: Path | None = None
    arch: int = 120

    def module(self, *_args: object) -> object:
      raise ValueError("bad PTX")

  with pytest.raises(RuntimeError, match="could not create the program module: bad PTX"):
    modules.create(Rejecting(), _PTX, _record(96))  # pyrefly: ignore[bad-argument-type]


def test_stopping_an_optix_compile_runs_no_new_task(monkeypatch: pytest.MonkeyPatch) -> None:
  """`context._run_tasks`: OptiX's compile tasks run until none is left; once `stop` is set the
  running ones end and the tasks they spawned are not run (the module stays incomplete)."""
  ran: list[int] = []
  stop, armed = threading.Event(), threading.Event()

  def execute(task: int, _room: int) -> list[int]:
    ran.append(task)
    if task == 3 and armed.is_set():
      stop.set()
    return [task * 2, task * 2 + 1] if task < 8 else []

  monkeypatch.setattr(context, "_execute", execute)
  assert context._run_tasks(1, None) == 15  # the tasks executed (a disk-cache hit: 1)
  assert sorted(ran) == list(range(1, 16))
  ran.clear()
  armed.set()
  context._run_tasks(1, stop)
  assert 3 in ran and len(ran) < 15 and not {6, 7} & set(ran)
