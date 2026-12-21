"""CPU unit tests for the built-in GPU/CPU profiler and VRAM hierarchy (`Renderer.profile`)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline import profiler
from raywarp.core.pipeline.profiler import STAGES, MemoryBreakdown, PassTiming, RenderProfile


def _profile_scene() -> rw.Scene:
  """Small CPU scene with a textured box, a mesh quad, a point light, and a camera."""
  b = rw.SceneBuilder()
  img = np.full((16, 16, 4), 180, dtype=np.uint8)
  tex = b.add_texture(img, colorspace="srgb")
  mat = b.add_material(rw.Material(base_color=(0.8, 0.4, 0.2), textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),)))
  verts = np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]], dtype=np.float32)
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  mesh = b.add_mesh(verts, faces)
  b.add_instance("mesh", material=mat, mesh=mesh, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=mat, size=(0.4, 0.4, 0.4), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]])
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      treat_as_point=True,
      intensity=10.0,
      xform=np.c_[np.eye(3), [1.5, -1.5, 3.0]],
    )
  )
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.5]]))
  return b.build()


@pytest.fixture(scope="module")
def gpu_scene() -> rw.GpuScene[None]:
  with wp.ScopedDevice("cpu"):
    return rw.upload(_profile_scene())


def test_renderer_profile_returns_timings_launches_vram_and_summary(gpu_scene: rw.GpuScene[None]) -> None:
  """`Renderer.profile()` returns all 13 canonical stages, populated launch counts, categorised
  VRAM hierarchy, JSON-serialisable `.to_dict()`, and a formatted `.summary()` table."""
  settings = rw.RenderSettings().replace(rw.FAST).replace(**{"performance.traversal": "software"})
  orig_launch = wp.launch
  with rw.Renderer(gpu_scene, nworld=2, resolution=(16, 16), settings=settings) as r:
    prof = r.profile(warmup=1, repeats=2)

    assert isinstance(prof, RenderProfile)
    assert prof.device == "cpu"
    assert prof.backend == "software"
    assert prof.nworld == 2
    assert prof.ncam == 1
    assert prof.resolution == (16, 16)
    assert prof.warmup == 1
    assert prof.repeats == 2
    assert r._renders == 3  # 1 warmup + 2 measured repeats

    # All 13 canonical stages present in exact order.
    assert tuple(p.name for p in prof.passes) == STAGES
    assert len(prof.passes) == 13
    for p in prof.passes:
      assert isinstance(p, PassTiming)
      assert math.isfinite(p.ms) and p.ms >= 0.0
      assert 0.0 <= p.share <= 1.0001
      assert p.launches >= 0

    assert prof.total_ms > 0.0
    assert prof.fps > 0.0
    assert prof.total_launches > 0
    assert prof.stage("primary_trace").launches > 0
    assert prof.stage("camera_rig").launches > 0
    assert prof.pass_map()["primary_trace"] == prof.stage("primary_trace")

    # Categorised VRAM breakdown populated and consistent.
    mem = prof.memory
    assert isinstance(mem, MemoryBreakdown)
    assert mem.geometry_bvh_bytes > 0
    assert mem.textures_bytes > 0
    assert mem.outputs_bytes > 0
    assert mem.per_world_tables_bytes > 0
    assert mem.scratch_other_bytes > 0
    assert mem.total_bytes == sum(mem.categories().values())
    assert math.isclose(mem.total_mb, mem.total_bytes / (1024.0 * 1024.0))
    assert mem.mempool_used_bytes is None
    assert mem.mempool_reserved_bytes is None
    assert mem.mempool_used_mb is None
    assert mem.mempool_reserved_mb is None

    # JSON serialisation & pretty summary.
    as_dict = prof.to_dict()
    encoded = json.dumps(as_dict)
    decoded = json.loads(encoded)
    assert decoded["total_ms"] == pytest.approx(prof.total_ms)
    assert len(decoded["passes"]) == 13
    assert decoded["memory"]["total_bytes"] == mem.total_bytes

    table = prof.summary()
    for name in STAGES:
      assert name in table
    for cat in ("geometry_bvh", "textures", "gi_bakes", "outputs", "per_world_tables", "scratch_other"):
      assert cat in table
    assert "TOTAL" in table and "FPS" in table

    # Zero overhead on normal render(): wp.launch is completely unwrapped after profile().
    assert wp.launch is orig_launch
    out = r.render()
    assert out.rgb is not None


def test_renderer_profile_tracks_active_worlds_and_optional_passes(gpu_scene: rw.GpuScene[None]) -> None:
  """Profiling with `active` worlds, motion history, and sensor/imaging passes attributes launches
  to those stages."""
  settings = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "outputs": rw.Outputs.of("rgb", "depth", "motion"),
        "sensor.noise": True,
      }
    )
  )
  with rw.Renderer(gpu_scene, nworld=3, resolution=(16, 16), settings=settings) as r:
    active = wp.array([0, 2], dtype=wp.int32, device=r.device)
    prof = r.profile(active=active, warmup=1, repeats=1)
    assert prof.stage("active_worlds").launches > 0
    assert prof.stage("temporal_history").launches > 0
    assert prof.stage("sensor_post").launches > 0
    assert prof.memory.outputs_bytes > 0


def test_renderer_profile_validates_arguments_and_state(gpu_scene: rw.GpuScene[None]) -> None:
  """Invalid warmup/repeats, unknown stage names, and closed renderers fail loudly."""
  settings = rw.RenderSettings().replace(rw.FAST).replace(**{"performance.traversal": "software"})
  r = rw.Renderer(gpu_scene, nworld=1, resolution=(8, 8), settings=settings)
  with pytest.raises(ValueError, match="warmup"):
    r.profile(warmup=-1)
  with pytest.raises(ValueError, match="repeats"):
    r.profile(repeats=0)
  prof = r.profile(warmup=0, repeats=1)
  with pytest.raises(KeyError, match="unknown profile stage"):
    prof.stage("nonexistent_stage")
  r.close()
  with pytest.raises(RuntimeError):
    r.profile()


def test_cuda_timer_and_mempool_path_with_mocked_events(monkeypatch: pytest.MonkeyPatch) -> None:
  """Exercises `_FrameTimer`'s CUDA event path (`wp.Event(enable_timing=True)` +
  `wp.get_event_elapsed_time`) and `MemoryBreakdown` CUDA mempool formatting on CPU machines."""
  recorded: list[object] = []
  synced: list[object] = []

  class _FakeEvent:
    def __init__(self, device: object, *, enable_timing: bool = False) -> None:
      self.device = device
      self.enable_timing = enable_timing
      self.seq = len(recorded)

  def fake_get_stream(dev: object) -> object:
    assert dev is fake_device
    return SimpleNamespace(record_event=recorded.append)

  def fake_sync(dev: object) -> None:
    synced.append(dev)

  def fake_elapsed(start: _FakeEvent, end: _FakeEvent, *, synchronize: bool = True) -> float:
    assert start.enable_timing and end.enable_timing and not synchronize
    return 1.25

  monkeypatch.setattr(wp, "Event", _FakeEvent)
  monkeypatch.setattr(wp, "get_stream", fake_get_stream)
  monkeypatch.setattr(wp, "synchronize_device", fake_sync)
  monkeypatch.setattr(wp, "get_event_elapsed_time", fake_elapsed)

  fake_device = cast(wp.Device, SimpleNamespace(is_cuda=True))
  counter = profiler._LaunchCounter()
  timer = profiler._FrameTimer(fake_device, counter)
  with timer.frame():
    with timer.stage("primary_trace"):
      counter.count += 2
    with timer.stage("camera_rig"):
      counter.count += 1
  total_ms, passes = timer.resolve(repeats=1)
  assert len(synced) == 1
  assert len(recorded) == 6  # frame start/end + 2 stage start/ends
  by_name = {p.name: p for p in passes}
  assert by_name["primary_trace"].ms == pytest.approx(1.25)
  assert by_name["primary_trace"].launches == 2
  assert by_name["camera_rig"].ms == pytest.approx(1.25)
  assert by_name["camera_rig"].launches == 1
  assert total_ms >= 2.5

  mem = MemoryBreakdown(
    geometry_bvh_bytes=1024 * 1024,
    textures_bytes=2 * 1024 * 1024,
    gi_bakes_bytes=0,
    outputs_bytes=512 * 1024,
    per_world_tables_bytes=256 * 1024,
    scratch_other_bytes=128 * 1024,
    mempool_used_bytes=4 * 1024 * 1024,
    mempool_reserved_bytes=8 * 1024 * 1024,
  )
  assert mem.mempool_used_mb == pytest.approx(4.0)
  assert mem.mempool_reserved_mb == pytest.approx(8.0)
  prof = RenderProfile(
    device="cuda:0",
    backend="optix",
    nworld=4,
    ncam=1,
    resolution=(64, 64),
    warmup=1,
    repeats=1,
    total_ms=total_ms,
    passes=passes,
    memory=mem,
  )
  assert "Warp CUDA mempool: used=4.000 MiB, reserved=8.000 MiB" in prof.summary()


def test_mempool_reserved_is_the_pool_reservation_not_the_used_peak(monkeypatch: pytest.MonkeyPatch) -> None:
  """`MemoryBreakdown.mempool_reserved_bytes` is what the pool holds from the driver: never the
  high-water mark of its live allocations, which also outlives a release of the pool's memory."""
  fake_device = cast(wp.Device, SimpleNamespace(is_cuda=True, alias="cuda:0", ordinal=0))
  monkeypatch.setattr(wp, "is_mempool_enabled", lambda device: device is fake_device)
  monkeypatch.setattr(wp, "get_mempool_used_mem_current", lambda device: 3 << 20)
  monkeypatch.setattr(wp, "get_mempool_used_mem_high", lambda device: 64 << 20)
  monkeypatch.setattr(profiler, "_mempool_reserved_bytes", lambda device: 6 << 20)
  assert profiler._mempool_bytes(fake_device) == (3 << 20, 6 << 20)
  assert profiler._mempool_bytes(cast(wp.Device, SimpleNamespace(is_cuda=False))) == (None, None)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs CUDA")
def test_mempool_reserved_follows_the_driver_after_a_release() -> None:
  """On a CUDA device, a freed 64 MiB block released at synchronisation (release threshold 0)
  takes the pool's reservation down by its size while the pool's used peak keeps it."""
  device = wp.get_device("cuda:0")
  if not wp.is_mempool_enabled(device):
    pytest.skip("Warp's CUDA mempool is disabled")
  size = 64 << 20
  threshold = wp.get_mempool_release_threshold(device)
  wp.set_mempool_release_threshold(device, 0)
  try:
    wp.synchronize_device(device)
    before, _ = profiler._mempool_bytes(device)
    block = wp.empty(size, dtype=wp.uint8, device=device)
    wp.synchronize_device(device)
    held, reserved_held = profiler._mempool_bytes(device)
    assert before is not None and held is not None and reserved_held is not None
    assert reserved_held >= held >= before + size
    del block
    wp.synchronize_device(device)
    _, reserved_freed = profiler._mempool_bytes(device)
    assert reserved_freed is not None
    assert reserved_freed <= reserved_held - size
    assert wp.get_mempool_used_mem_high(device) >= held
  finally:
    wp.set_mempool_release_threshold(device, threshold)
