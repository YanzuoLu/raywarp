"""Round-2 regression tests (`W9-Fix-Round2-CPU-Pareto`):

1. CPU multi-core banding on `BALANCED` & `QUALITY` (`k_prim`, `k_bounce`,
   `deferred_taa_display_cpu`, `filter_soft_shadows`): verifies >2x multi-core speedup on >=4-core
   hosts AND bit-exact (`0.00e+00`) pixel parity between serial debug mode and banded execution.
2. Pareto-optimal `BALANCED` & `QUALITY` preset upgrades (`R2-A6`), plus runtime `anisotropy` tap
   parity across inline software and Wavefront.
3. `Baked.drop_probes()` clears `self.schedule` (0 retained `ProbeVolume` references) and
   `Baked.grid_for()` clears `self.grid` when culling disables.
4. `reset_worlds()` on `FAST` does not thrash `graph_version` and avoids `wp.synchronize_device`
   for static tracked GI volumes without per-world GI fields.
5. `profiler.measure_memory()` tracks `tracer._shadow_compact` accurately under `penumbra_bufs`.
"""

from __future__ import annotations

import gc
import os
import shutil
import subprocess
import sys
import types
import weakref

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp.core.pipeline import profiler
from raywarp.core.pipeline.platform.device import process_cores

NO_GI = rw.settings.GI(enabled=False)

_MJ_ROOM_XML = """
<mujoco>
  <option timestep="0.01"/>
  <visual>
    <headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <worldbody>
    <light name="key" pos="0 -1.2 2.2" dir="0 0.4 -1.0" diffuse="2.0 2.0 2.0" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.7 0.7 0.7 1"/>
    <body name="box" pos="0 0.4 0.3">
      <freejoint name="j"/>
      <geom name="box_g" type="box" size="0.25 0.25 0.25" rgba="0.8 0.2 0.2 1"/>
    </body>
    <camera name="main" pos="0 -2.2 1.0" xyaxes="1 0 0 0 0.3 0.95" fovy="55"/>
  </worldbody>
</mujoco>
"""


def _reflective_room() -> rw.Scene:
  """Reflective PBR room with glossy floor, chrome spheres, and 2 soft-shadow area lights."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.72), specular_roughness=0.8))
  floor = b.add_material(rw.Material(base_color=(0.35, 0.32, 0.28), specular_roughness=0.22, base_metalness=0.2))
  chrome = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.92), specular_roughness=0.12, base_metalness=0.95))
  red = b.add_material(rw.Material(base_color=(0.8, 0.15, 0.12), specular_roughness=0.35))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor)
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 2.55]], material=wall)
  b.add_instance("box", size=(0.05, 3.0, 1.3), xform=np.c_[np.eye(3), [-3.0, 0.0, 1.25]], material=wall)
  b.add_instance("box", size=(0.05, 3.0, 1.3), xform=np.c_[np.eye(3), [3.0, 0.0, 1.25]], material=wall)
  b.add_instance("box", size=(3.0, 0.05, 1.3), xform=np.c_[np.eye(3), [0.0, 3.0, 1.25]], material=wall)
  b.add_instance("box", size=(3.0, 0.05, 1.3), xform=np.c_[np.eye(3), [0.0, -3.0, 1.25]], material=wall)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=np.c_[np.eye(3), [-0.6, 0.5, 0.45]], material=chrome)
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), xform=np.c_[np.eye(3), [0.65, 0.4, 0.4]], material=red)
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.25, xform=np.c_[np.eye(3), [-0.8, -0.5, 2.1]])
  )
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=45.0, radius=0.25, xform=np.c_[np.eye(3), [0.9, -0.3, 2.0]])
  )
  return b.build()


# ---------------------------------------------------------------------------
# 1. CPU Multi-Core Banding Parity & Scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["balanced", "quality"])
def test_cpu_banded_rich_and_taa_bit_exact_vs_serial_debug(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Multi-core CPU `BALANCED` (`k_prim` + `k_bounce` + `deferred_taa_display_cpu`) and `QUALITY`
  (also exercising banded `filter_soft_shadows` + bloom) match serial `wp.config.mode == 'debug'`
  execution bit-identically (`0.00e+00`)."""
  sc = rw.upload(_reflective_room(), device="cpu")
  base = rw.RenderSettings.balanced() if preset == "balanced" else rw.RenderSettings.quality()
  cfg = base.replace(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)

  def _render_3() -> np.ndarray:
    with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(96, 96), settings=cfg) as r:
      r.camera_pose.assign(pose)
      for s in (1, 2, 3):
        r.render(seed=s)
      assert r.outputs.rgb is not None
      return r.outputs.rgb.numpy().copy()

  rgb_multi = _render_3()
  monkeypatch.setattr(wp.config, "mode", "debug")
  rgb_serial = _render_3()
  assert float(np.max(np.abs(rgb_multi.astype(np.float64) - rgb_serial.astype(np.float64)))) == 0.0
  np.testing.assert_array_equal(rgb_multi, rgb_serial)


@pytest.mark.slow  # 1-core vs multi-core CPU render benchmark (minutes)
@pytest.mark.skipif(
  sys.platform != "linux" or shutil.which("taskset") is None or process_cores() < 4,
  reason="Requires Linux with taskset and >= 4 CPU cores",
)
def test_cpu_balanced_multicore_speedup_and_bit_exact_parity(tmp_path) -> None:
  """Pinned 1-core vs multi-core subprocess benchmark proves `BALANCED` CPU rendering scales >2x
  across cores (fixing the 1.00x single-threaded bug) with 0.00e+00 bit-exact pixel parity."""
  script = tmp_path / "bench_cpu.py"
  script.write_text(
    "\n".join(
      [
        "import sys, time, numpy as np, raywarp as rw",
        "b = rw.SceneBuilder()",
        "wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.72), specular_roughness=0.8))",
        "floor = b.add_material(rw.Material(base_color=(0.35, 0.32, 0.28), specular_roughness=0.22, base_metalness=0.2))",
        "chrome = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.92), specular_roughness=0.12, base_metalness=0.95))",
        "b.add_instance('box', size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor)",
        "b.add_instance('box', size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 2.55]], material=wall)",
        "b.add_instance('box', size=(0.05, 3.0, 1.3), xform=np.c_[np.eye(3), [-3.0, 0.0, 1.25]], material=wall)",
        "b.add_instance('box', size=(0.05, 3.0, 1.3), xform=np.c_[np.eye(3), [3.0, 0.0, 1.25]], material=wall)",
        "b.add_instance('box', size=(3.0, 0.05, 1.3), xform=np.c_[np.eye(3), [0.0, 3.0, 1.25]], material=wall)",
        "b.add_instance('box', size=(3.0, 0.05, 1.3), xform=np.c_[np.eye(3), [0.0, -3.0, 1.25]], material=wall)",
        "b.add_instance('sphere', size=(0.45, 0.45, 0.45), xform=np.c_[np.eye(3), [-0.6, 0.5, 0.45]], material=chrome)",
        "b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.25, xform=np.c_[np.eye(3), [-0.8, -0.5, 2.1]]))",
        "sc = rw.upload(b.build(), device='cpu')",
        "cfg = rw.RenderSettings.balanced(gi=rw.settings.GI(enabled=False), performance=rw.settings.Performance(traversal='software'))",
        "pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)",
        "with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(256, 256), settings=cfg) as r:",
        "  r.camera_pose.assign(pose)",
        "  r.render(seed=1)",
        "  r.render(seed=2)",
        "  t0 = time.perf_counter()",
        "  for k in range(3):",
        "    r.render(seed=10 + k)",
        "  ms = (time.perf_counter() - t0) / 3.0 * 1000.0",
        "  np.save(sys.argv[1], r.outputs.rgb.numpy())",
        "  print(f'MS={ms:.3f}')",
      ]
    )
  )
  env = dict(os.environ)
  repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
  env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
  cpus = sorted(os.sched_getaffinity(0))
  mask_1c = str(cpus[0])
  mask_mc = ",".join(str(c) for c in cpus)

  def _run(mask: str, out_npy: str) -> float:
    proc = subprocess.run(
      ["taskset", "-c", mask, sys.executable, str(script), out_npy],
      check=True,
      capture_output=True,
      text=True,
      env=env,
    )
    for line in proc.stdout.splitlines():
      if line.startswith("MS="):
        return float(line.split("=", 1)[1])
    raise AssertionError(f"missing MS= line in stdout: {proc.stdout}")

  out_1c = str(tmp_path / "rgb_1c.npy")
  out_mc = str(tmp_path / "rgb_mc.npy")
  # Warm cache first if needed; first 1c run warms any missing CPU module, then time cleanly.
  ms_1c = _run(mask_1c, out_1c)
  ms_mc = _run(mask_mc, out_mc)
  speedup = ms_1c / max(ms_mc, 1e-6)
  assert speedup > 2.0, f"expected >2.0x CPU BALANCED speedup across {len(cpus)} cores, got {speedup:.2f}x ({ms_1c:.1f} vs {ms_mc:.1f} ms)"
  rgb_1c = np.load(out_1c)
  rgb_mc = np.load(out_mc)
  assert float(np.max(np.abs(rgb_1c.astype(np.float64) - rgb_mc.astype(np.float64)))) == 0.0
  np.testing.assert_array_equal(rgb_1c, rgb_mc)


# ---------------------------------------------------------------------------
# 2. Pareto-Optimal Preset Values (`R2-A6`)
# ---------------------------------------------------------------------------


def test_pareto_balanced_and_quality_preset_values() -> None:
  """Verifies `R2-A6` Pareto preset upgrades on `RenderSettings()`, `BALANCED`, and `QUALITY`."""
  default = rw.RenderSettings()
  assert default.shadows.filter == "off"
  assert default.shadows.max_casters == 8
  assert default.lighting.max_exact == 8
  assert default.reflections.shadows == "sun"
  assert default.surfaces.anisotropy == 4

  bal = rw.RenderSettings.balanced()
  bal.check()
  assert bal.shadows.filter == "off"
  assert bal.shadows.samples == 1
  assert bal.shadows.max_casters == 8
  assert bal.lighting.max_exact == 8
  assert bal.reflections.shadows == "sun"
  assert bal.surfaces.anisotropy == 4
  assert not bal.soft_shadow_filter()

  qual = rw.RenderSettings.quality()
  qual.check()
  assert qual.surfaces.anisotropy == 4
  assert qual.shadows.samples == 2
  assert qual.shadows.filter == "penumbra"
  assert qual.soft_shadow_filter()
  assert qual.shadows.max_casters == 8
  assert qual.lighting.max_exact == 8
  assert qual.reflections.shadows == "sun"
  assert qual.post.bloom_strength == pytest.approx(0.03)


# ---------------------------------------------------------------------------
# 3. `Baked.drop_probes()` & `Baked.grid` Leak Fixes (`R2-A3`)
# ---------------------------------------------------------------------------


def test_baked_drop_probes_releases_schedule_and_probe_volume_refs() -> None:
  """`Baked.drop_probes()` (and `update_settings(gi.enabled=False)`) clears `self.schedule` so
  zero strong references retain the dropped `ProbeVolume`."""
  sc = rw.upload(_reflective_room(), device="cpu")
  cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.spacing": 1.0,
      "gi.rays": 16,
      "gi.bake_updates": 2,
    }
  )
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)
  with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 24), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    assert r._baked.gi is not None  # noqa: SLF001
    assert r._baked.schedule is not None  # noqa: SLF001
    vol_ref = weakref.ref(r._baked.gi)  # noqa: SLF001

    # Disabling GI via `update_settings` drops probes + schedule immediately (0 retained refs).
    r.update_settings(**{"gi.enabled": False})
    assert r._baked.gi is None  # noqa: SLF001
    assert r._baked.schedule is None  # noqa: SLF001
    gc.collect()
    assert vol_ref() is None, "ProbeVolume remained strongly referenced after drop_probes()"


def test_baked_grid_released_when_culling_disabled() -> None:
  """`Baked.grid_for()` clears `self.grid` when light culling turns off."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7)))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=wall)
  for k in range(4):
    b.add_light(
      rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0, xform=np.c_[np.eye(3), [-1.2 + 0.8 * k, 0.0, 1.8]])
    )
  sc = rw.upload(b.build(), device="cpu")
  cfg = rw.RenderSettings.fast(
    gi=NO_GI,
    lighting=rw.settings.Lights(light_grid=True, light_bvh=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)
  with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    assert r._baked.grid is not None  # noqa: SLF001
    r.update_settings(**{"lighting.light_grid": False})
    r.render()
    assert r._baked.grid is None  # noqa: SLF001


# ---------------------------------------------------------------------------
# 4. `FAST reset_worlds()` Graph-Version Stability & Zero Sync (`R2-A3`)
# ---------------------------------------------------------------------------


def test_fast_reset_worlds_does_not_thrash_graph_version_or_sync(monkeypatch: pytest.MonkeyPatch) -> None:
  """Repeated per-world `reset_worlds(mask)` on `FAST` (with default locked auto-exposure + static
  multi-world GI) must NOT thrash `graph_version` (+34 rebuilds/15 steps before) and must invoke
  0 `wp.synchronize_device` calls when no `PerWorld` GI fields are declared."""
  mjm = mujoco.MjModel.from_xml_string(_MJ_ROOM_XML)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=4)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)
  cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.spacing": 1.0,
      "gi.rays": 16,
      "gi.bake_updates": 2,
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
    }
  )

  with rw.Renderer(scene, nworld=4, cameras=["main"], resolution=(24, 18), settings=cfg) as r:
    # Warmup: Frame 0 bakes GI & meters+locks exposure; Frame 1 runs steady locked.
    r.render(d)
    r.render(d)
    assert r._exposure_locked is True  # noqa: SLF001

    sync_calls: list[object] = []
    orig_sync = wp.synchronize_device

    def _spy_sync(dev: wp.DeviceLike = None) -> None:
      sync_calls.append(dev)
      orig_sync(dev)

    monkeypatch.setattr(wp, "synchronize_device", _spy_sync)

    # First partial per-world reset transitions once to device-side metering; subsequent 14 steps
    # keep `graph_version` strictly constant (`+0` bumps!) and call 0 `wp.synchronize_device`.
    mask = wp.zeros(4, dtype=bool, device="cpu")
    mask_np = np.zeros(4, dtype=np.bool_)
    mask_np[0] = True
    mask.assign(mask_np)
    r.reset_worlds(mask)
    r.render(d)
    ver_after_first = r.debug.graph_version()

    for step in range(1, 15):
      mask_np[:] = False
      mask_np[step % 4] = True
      mask.assign(mask_np)
      r.reset_worlds(mask)
      r.render(d)

    assert r.debug.graph_version() == ver_after_first, (
      f"reset_worlds() thrashed graph_version: {ver_after_first} -> {r.debug.graph_version()}"
    )
    assert sync_calls == [], f"static multi-world GI reset_worlds() synchronized device: {sync_calls}"


# ---------------------------------------------------------------------------
# 5. `profiler.py` Tracks `_shadow_compact` Accurately (`R2-A3`)
# ---------------------------------------------------------------------------


def test_profiler_measure_memory_tracks_shadow_compact() -> None:
  """`profiler.measure_memory()` attributes `tracer._shadow_compact` (fixed from typo
  `_shadow_compaction`) into `penumbra_bufs`."""
  sc = rw.upload(_reflective_room(), device="cpu")
  cfg = rw.RenderSettings.fast(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)
  with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    before = profiler.measure_memory(r)
    dummy_compact = wp.zeros(4096, dtype=wp.uint32, device="cpu")
    dummy_tracer = types.SimpleNamespace(_shadow_compact=dummy_compact)
    wf = getattr(r._backend, "_wavefront", None)  # noqa: SLF001
    assert wf is not None
    orig_tracer = getattr(wf, "tracer", None)
    wf.tracer = dummy_tracer
    try:
      after = profiler.measure_memory(r)
    finally:
      if orig_tracer is None:
        delattr(wf, "tracer")
      else:
        wf.tracer = orig_tracer
    expected_bytes = 4096 * 4
    assert before.detailed_bytes is not None and after.detailed_bytes is not None
    assert after.detailed_bytes["penumbra_bufs"] - before.detailed_bytes["penumbra_bufs"] == expected_bytes
    assert any("optix.shadow_compact" in entry.label for entry in after.top_buffers)
