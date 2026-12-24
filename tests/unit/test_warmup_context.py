"""The software warm-up command (`cli.warmup._warm_software`) and the nearby module loads
(`pipeline.warmup.load`) acquire a CUDA device's context on the calling thread before their
loading threads start (Warp makes it and its streams on the first read, without a lock), keep
their concurrency and their device, and read no context of a CPU device. Stand-ins replace the
device and Warp's module load, which reads the context as Warp's does."""

from __future__ import annotations

import concurrent.futures
import threading
from types import SimpleNamespace

import pytest
import warp as wp

from raywarp.cli import warmup as cli_warmup
from raywarp.core.pipeline import warmup


class _Device:
  """A device stand-in recording the thread of each read of its context, in order."""

  def __init__(self, *, is_cuda: bool, fail: Exception | None = None) -> None:
    self.is_cuda = is_cuda
    self.fail = fail
    self.reads: list[int] = []
    self.alias = "cuda:0" if is_cuda else "cpu"

  @property
  def context(self) -> int:
    if self.fail is not None:
      raise self.fail
    self.reads.append(threading.get_ident())
    return 1


def _record_loads(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, object, object]]:
  """Stands in for `wp.force_load`: records (thread, device, module), reading a CUDA device's
  context as Warp's module load does."""
  loads: list[tuple[int, object, object]] = []

  def force_load(device: _Device, modules: list[object], block_dim: int | None = None, max_workers: int = 0) -> None:
    if device.is_cuda:
      _ = device.context
    loads.append((threading.get_ident(), device, modules[0]))

  monkeypatch.setattr(wp, "force_load", force_load)
  return loads


def _record_pools(monkeypatch: pytest.MonkeyPatch) -> list[int]:
  """Records each loading pool's size."""
  pools: list[int] = []
  pool = concurrent.futures.ThreadPoolExecutor

  class Recorded(pool):
    def __init__(self, max_workers: int | None = None, *args: object, **kwargs: object) -> None:
      pools.append(max_workers or 0)
      super().__init__(max_workers, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(concurrent.futures, "ThreadPoolExecutor", Recorded)
  monkeypatch.setattr(warmup, "ThreadPoolExecutor", Recorded)
  return pools


@pytest.fixture
def software(monkeypatch: pytest.MonkeyPatch) -> list[object]:
  """Stand-in kernel factories of the software warm-up: each kernel its own module."""
  from raywarp.core.pipeline.platform import device as platform_device
  from raywarp.core.trace.optix import thin_fast_software as tfs
  from raywarp.core.trace.optix import thin_fast_software_rich as tfs_rich

  made: list[object] = []

  def kernel(*_: object, **__: object) -> SimpleNamespace:
    k = SimpleNamespace(module=object())
    made.append(k.module)
    return k

  monkeypatch.setattr(tfs, "make_sw_fast_pbr", kernel)
  for name in ("make_sw_fast_pbr_refl", "make_sw_fast_pbr_glass", "make_sw_fast_pbr_aov"):
    monkeypatch.setattr(tfs_rich, name, kernel)
  monkeypatch.setattr(platform_device, "process_cores", lambda: 32)
  return made


@pytest.mark.parametrize(("rich", "count"), [(False, 3), (True, 6)])
def test_software_warmup_acquires_the_context_before_its_threads(
  monkeypatch: pytest.MonkeyPatch, software: list[object], rich: bool, count: int
) -> None:
  """The calling thread reads the context first; the pool keeps its 3 or 6 threads and every
  load gets the same device."""
  loads, pools = _record_loads(monkeypatch), _record_pools(monkeypatch)
  dev = _Device(is_cuda=True)
  timings = cli_warmup._warm_software(dev, rich=rich)  # noqa: SLF001  # pyrefly: ignore[bad-argument-type]
  assert dev.reads[0] == threading.get_ident()
  assert pools == [count] and len(loads) == len(timings) == count
  assert {d for _, d, _ in loads} == {dev} and {m for _, _, m in loads} == set(software)


def test_software_warmup_reads_no_context_of_a_cpu_device(monkeypatch: pytest.MonkeyPatch, software: list[object]) -> None:
  loads, _ = _record_loads(monkeypatch), _record_pools(monkeypatch)
  dev = _Device(is_cuda=False)
  cli_warmup._warm_software(dev, rich=False)  # noqa: SLF001  # pyrefly: ignore[bad-argument-type]
  assert dev.reads == [] and len(loads) == 3


def test_software_warmup_that_cannot_acquire_the_context_starts_no_thread(
  monkeypatch: pytest.MonkeyPatch, software: list[object]
) -> None:
  loads, pools = _record_loads(monkeypatch), _record_pools(monkeypatch)
  dev = _Device(is_cuda=True, fail=RuntimeError("Failed to acquire primary context"))
  with pytest.raises(RuntimeError, match="primary context"):
    cli_warmup._warm_software(dev, rich=True)  # noqa: SLF001  # pyrefly: ignore[bad-argument-type]
  assert pools == [] and loads == []


def _units(count: int) -> list[warmup.WarpModule]:
  return [warmup.WarpModule(object(), 256) for _ in range(count)]  # pyrefly: ignore[bad-argument-type]


def test_module_loads_acquire_the_context_before_their_threads(monkeypatch: pytest.MonkeyPatch) -> None:
  """The device is resolved once on the calling thread, which reads its context first; each loading
  thread gets that same device object."""
  loads, pools = _record_loads(monkeypatch), _record_pools(monkeypatch)
  dev = _Device(is_cuda=True)
  monkeypatch.setattr(wp, "get_device", lambda ident=None: dev if ident == "cuda:0" else pytest.fail(ident))
  units = _units(5)
  loaded, failed, _ = warmup.load("cuda:0", units, 4)
  assert (loaded, failed) == (5, 0)
  assert dev.reads[0] == threading.get_ident() and pools == [4]
  assert [d for _, d, _ in loads] == [dev] * 5 and {m for _, _, m in loads} == {u.module for u in units}


def test_module_loads_of_nothing_touch_no_device(monkeypatch: pytest.MonkeyPatch) -> None:
  loads, pools = _record_loads(monkeypatch), _record_pools(monkeypatch)
  monkeypatch.setattr(wp, "get_device", lambda ident=None: pytest.fail("resolved a device for no load"))
  loaded, failed, seconds = warmup.load("cuda:0", [], 4)
  assert (loaded, failed) == (0, 0) and seconds >= 0 and pools == [] and loads == []


def test_module_loads_read_no_context_of_a_cpu_device(monkeypatch: pytest.MonkeyPatch) -> None:
  loads, _ = _record_loads(monkeypatch), _record_pools(monkeypatch)
  dev = _Device(is_cuda=False)
  monkeypatch.setattr(wp, "get_device", lambda ident=None: dev)
  assert warmup.load("cpu", _units(2), 2)[:2] == (2, 0)
  assert dev.reads == [] and len(loads) == 2


def test_module_loads_that_cannot_acquire_the_context_start_no_thread(monkeypatch: pytest.MonkeyPatch) -> None:
  loads, pools = _record_loads(monkeypatch), _record_pools(monkeypatch)
  dev = _Device(is_cuda=True, fail=RuntimeError("Failed to acquire primary context"))
  monkeypatch.setattr(wp, "get_device", lambda ident=None: dev)
  with pytest.raises(RuntimeError, match="primary context"):
    warmup.load("cuda:0", _units(3), 3)
  assert pools == [] and loads == []
