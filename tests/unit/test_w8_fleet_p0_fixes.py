"""W8 Fleet-Sweep P0 Bug & Scaling-Cliff Regression Tests.

Covers all 6 fixes from the RTX PRO 6000 W8 Fleet-Wide & 9-Axis Scaling-Law sweep:
1. `bounding_boxes()` multi-world (`nworld=16/64`, multi-cam, `projected_box` + `exact`) with
   and without explicit `sim`, plus fail-loud guard when `instance_pos` is missing.
2. Multi-world GI tracking-light quantization & post-`mjw.step()` static-frame stability (zero
   redundant re-bakes / `Relight` runaway in `FAST` and `BALANCED`).
3. Contact AO bounded `MAX_PROXIES` top-K selection, behind-camera culling, and zero `-1` tile
   overflow at `10,000` dynamic instances while preserving accurate foreground contact shadows.
4. `FAST` `lighting.max_exact` cap (`<= BALANCED`) keeping 1-4 light scenes on `inline_fast`
   while bounding 256-4,096+ light scenes.
5. Built-in profiler dogfood fixes: `profile_scaling(..., graph=True)` fitting `alpha_time` &
   cliff ratios against `graph_ms`, and `_run_ablation_attribution` using CUDA-graph timing when
   `graph=True`.
"""

from __future__ import annotations

import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp.core.pipeline import profiler
from raywarp.core.pipeline.profiler_analysis import ScalingPoint, analyze_scaling, profile_scaling
from raywarp.core.shade.ao import contact as contact_lib
from raywarp.core.trace.optix.dispatch import explain_dispatch
from raywarp.scene import Camera
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import Light, LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import InstanceKind


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / float(np.sqrt(np.sum(fwd * fwd)))
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
  right = np.cross(fwd, up_ref)
  right = right / float(np.sqrt(np.sum(right * right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:3, 0] = right
  xf[:3, 1] = up
  xf[:3, 2] = -fwd
  xf[:3, 3] = e
  return xf


# -------------------------------------------------------------------------------------------------
# 1. P0 CRASH: bounding_boxes() multi-world (nworld=64 / multi-cam) zero OOB / NULL deref
# -------------------------------------------------------------------------------------------------


_MJCF_MULTIWORLD_BBOX = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera name="cam0" pos="0 -2.2 0.9" xyaxes="1 0 0 0 0.4 0.9165"/>
    <camera name="cam1" pos="1.8 -1.8 1.0" xyaxes="0.707 0.707 0 -0.28 0.28 0.916"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.6 0.6 0.6 1"/>
    <body name="mover" pos="0 0 0.35">
      <freejoint/>
      <geom name="target_box" type="box" size="0.18 0.18 0.18" rgba="0.8 0.2 0.2 1"/>
      <geom name="target_sphere" type="sphere" pos="0.35 0 0" size="0.14" rgba="0.2 0.8 0.2 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def test_p0_bounding_boxes_multiworld_64w_and_multicam_no_oob() -> None:
  """`bounding_boxes(source='seg', occlusion='projected_box'|'exact')` works cleanly across
  `nworld=64` (and multi-cam `nworld=8, ncam=2`) both WITH and WITHOUT passing `sim`, and fails
  loudly with `ValueError` (never segfault / CUDA 700) if called before `render(sim)`."""
  mjm = mujoco.MjModel.from_xml_string(_MJCF_MULTIWORLD_BBOX)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d64 = mjw.make_data(mjm, nworld=64)
    # Give every world a distinct pose so per-world OBBs genuinely differ across worlds.
    qpos = d64.qpos.numpy().copy()
    for w in range(64):
      qpos[w, 0] = -0.4 + 0.8 * (w / 63.0)
      qpos[w, 2] = 0.35 + 0.005 * (w % 8)
    d64.qpos.assign(qpos)
    mjw.forward(m, d64)
    gpu = rw_mj.scene(mjm, m, d64)

  cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "outputs": rw.Outputs.of("seg"),
    }
  )

  # 1a. Before any `render(sim)`, calling `bounding_boxes()` without `sim` must raise ValueError,
  #     never pass a NULL device pointer into `_world_obbs`.
  with rw.Renderer(gpu, nworld=64, cameras=["cam0"], resolution=(32, 24), settings=cfg) as r:
    with pytest.raises(ValueError, match=r"mujoco_warp\.Data|instance poses"):
      r.bounding_boxes(source="seg", occlusion="projected_box")

    # 1b. After `render(d64)`, calling `bounding_boxes()` WITHOUT `sim` reuses `_last_sim` cleanly
    #     and matches passing `sim=d64` bit-for-bit across all 64 worlds.
    r.render(d64)
    bb_implicit = r.bounding_boxes(source="seg", occlusion="projected_box")
    bb_explicit = r.bounding_boxes(d64, source="seg", occlusion="projected_box")
    assert bb_implicit.bbox_2d_tight.shape == (64, 1, 3)
    assert bb_implicit.obb_center_world.shape == (64, 3)
    np.testing.assert_allclose(bb_implicit.bbox_2d_tight.numpy(), bb_explicit.bbox_2d_tight.numpy(), atol=0.0)
    np.testing.assert_allclose(bb_implicit.obb_center_world.numpy(), bb_explicit.obb_center_world.numpy(), atol=0.0)
    # World 0 and World 63 have distinct X positions for `target_box` (instance 1).
    cw = bb_implicit.obb_center_world.numpy()
    assert abs(float(cw[63, 1, 0] - cw[0, 1, 0])) > 0.7
    assert int(bb_implicit.visible_pixels.numpy()[:, 0, 1].min()) > 0

  # 1c. Multi-camera (`nworld=8, ncam=2`) with both `projected_box` and `exact` occlusion.
  with wp.ScopedDevice("cpu"):
    d8 = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d8)
  with rw.Renderer(gpu, nworld=8, cameras=["cam0", "cam1"], resolution=(48, 36), settings=cfg) as r8:
    r8.render(d8)
    bb_proj = r8.bounding_boxes(source="seg", occlusion="projected_box")
    bb_exact = r8.bounding_boxes(source="seg", occlusion="exact")
    assert bb_proj.bbox_2d_tight.shape == (8, 2, 3)
    assert bb_exact.unoccluded_pixels.shape == (8, 2, 3)
    vis = bb_exact.visible_pixels.numpy()
    unocc = bb_exact.unoccluded_pixels.numpy()
    # Both cameras see the target box across all 8 worlds and exact unocc >= visible.
    assert np.all(vis[:, :, 1] > 0)
    assert np.all(unocc[:, :, 1] >= vis[:, :, 1])
    assert np.all(np.isfinite(bb_exact.occlusion.numpy()))


# -------------------------------------------------------------------------------------------------
# 2. P0 GI-REBAKE BUG: Multi-world tracking-light step & post-step static frames zero runaway
# -------------------------------------------------------------------------------------------------


_MJCF_TRACKING_LIGHT_ROBOT = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.55 0.55 0.55 1"/>
    <geom name="wall" type="box" pos="0 2.0 1.0" size="2.5 0.1 1.0" rgba="0.7 0.7 0.7 1"/>
    <body name="robot" pos="0 0 0.4">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <geom name="arm" type="box" size="0.15 0.15 0.15" rgba="0.8 0.3 0.2 1"/>
      <geom name="marker" type="sphere" pos="0 0 0.25" size="0.06" rgba="0.2 0.9 0.2 0.35"/>
      <light name="track_light" mode="trackcom" pos="0 -0.5 1.8" dir="0 0.2 -1"/>
    </body>
    <camera name="main" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.4 0.9165"/>
  </worldbody>
</mujoco>
"""


def test_p0_gi_tracking_light_step_and_post_step_static_zero_rebake_runaway() -> None:
  """Sub-probe-spacing tracking-light motion during `mjw.step()` does NOT overflow `Groups` or
  create a `Relight` volume, and a fresh `FAST` renderer on already-stepped worlds collapses into
  a single tracked group (`vol.relight is None`, 1 bake total, 0 re-bakes on static repeats)."""
  mjm = mujoco.MjModel.from_xml_string(_MJCF_TRACKING_LIGHT_ROBOT)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d)
    gpu = rw_mj.scene(mjm, m, d)

  gi_cfg = rw.settings.GI(enabled=True, spacing=0.8, max_probes=32, rays=32, bake_updates=2, update_every=0)
  bal_cfg = rw.RenderSettings.balanced(
    gi=gi_cfg,
    performance=rw.settings.Performance(traversal="software"),
  )
  fast_cfg = rw.RenderSettings.fast(
    gi=gi_cfg,
    performance=rw.settings.Performance(traversal="software"),
  )

  # 2a. BALANCED: initial bake (K=1), then slight per-world physics divergence (`mjw.step`) within
  #     one probe spacing must NOT drop/re-bake GI or spin up `Relight`.
  with rw.Renderer(gpu, nworld=8, cameras=["main"], resolution=(24, 18), settings=bal_cfg) as r_bal:
    r_bal.render(d)
    vol0 = r_bal.debug.gi_volume
    assert vol0 is not None and vol0.relight is None and vol0.ngroup == 1
    assert len(r_bal.debug.gi_rebakes().bakes) == 1

    # Perturb worlds slightly (< POSITION_QUANTUM * spacing = 0.4 m) and step physics.
    qpos = d.qpos.numpy().copy()
    for w in range(8):
      qpos[w, 0] = 0.01 * w  # 0..7 cm spread across worlds
    d.qpos.assign(qpos)
    mjw.step(m, d)
    r_bal.render(d)
    r_bal.render(d)
    assert r_bal.debug.gi_volume is vol0, "sub-quantum tracking-light step must not drop/rebake GI!"
    assert vol0.relight is None
    assert len(r_bal.debug.gi_rebakes().bakes) == 1

  # 2b. FAST on ALREADY-STEPPED diverged `d` (reproducing the exact W8 sweep sequence!):
  #     must collapse to K=1 (`vol.relight is None`) and execute 0 re-bakes on static repeats.
  with rw.Renderer(gpu, nworld=8, cameras=["main"], resolution=(24, 18), settings=fast_cfg) as r_fast:
    r_fast.render(d)
    vol_f = r_fast.debug.gi_volume
    assert vol_f is not None
    assert vol_f.relight is None, "diverged sub-quantum worlds must not trigger Relight runaway in FAST"
    assert vol_f.ngroup == 1
    for _ in range(4):
      r_fast.render(d)
    assert r_fast.debug.gi_volume is vol_f
    assert len(r_fast.debug.gi_rebakes().bakes) == 1


# -------------------------------------------------------------------------------------------------
# 3. P0 SCALING BUG: Contact AO bounded proxy cap, behind-camera cull & zero `-1` tile overflow
# -------------------------------------------------------------------------------------------------


def test_p0_contact_ao_10k_dynamic_instances_bounded_and_preserves_foreground_ao() -> None:
  """At `10,000` dynamic instances, Contact AO caps active proxies at `MAX_PROXIES` (`1024`),
  culls behind-camera groups, never writes `-1` tile overflow sentinels, and still darkens the
  floor beneath a foreground dynamic cube."""
  n_bg = 9_999
  b = SceneBuilder()
  mat_floor = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  mat_obj = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.7))

  # Static floor plane at z = 0.
  b.add_instance(InstanceKind.PLANE, material=mat_floor, size=(100.0, 100.0, 0.1), xform=np.eye(4, dtype=np.float32)[:3], path="/World/floor")

  # Instance 1: Foreground dynamic cube resting right on the floor directly in front of camera.
  xf_fg = np.eye(4, dtype=np.float32)[:3]
  xf_fg[:, 3] = [0.0, 0.0, 0.30]
  b.add_instance(InstanceKind.BOX, material=mat_obj, size=(0.30, 0.30, 0.30), xform=xf_fg, path="/World/dyn_fg")

  # 9,999 tiny distant / behind-camera dynamic distractors.
  rng = np.random.default_rng(42)
  xs = rng.uniform(-25.0, 25.0, size=n_bg).astype(np.float32)
  ys = rng.uniform(18.0, 45.0, size=n_bg).astype(np.float32)
  # Put half behind the camera (y < -5.0) to verify behind-camera culling too!
  ys[: n_bg // 2] = rng.uniform(-30.0, -6.0, size=n_bg // 2).astype(np.float32)
  zs = rng.uniform(0.5, 8.0, size=n_bg).astype(np.float32)
  eye3 = np.eye(3, dtype=np.float32)
  for i in range(n_bg):
    xf = np.empty((3, 4), dtype=np.float32)
    xf[:, :3] = eye3
    xf[:, 3] = [xs[i], ys[i], zs[i]]
    b.add_instance(InstanceKind.BOX, material=mat_obj, size=(0.04, 0.04, 0.04), xform=xf, path=f"/World/dyn_{i}")

  b.add_light(Light(kind=LightKind.SPHERE, treat_as_point=True, intensity=8.0, xform=np.c_[eye3, [2.0, -3.0, 4.0]]))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.5, 1.3), (0.0, 0.0, 0.2))))

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  pw = rw.PerWorld(pose=["/World/dyn_*"])
  base_cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "lighting.fill": 0.08,
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "outputs": rw.Outputs.of("rgb", "depth"),
    }
  )
  cfg_ao = base_cfg.replace(**{"lighting.contact_ao": 0.9})
  cfg_no_ao = base_cfg.replace(**{"lighting.contact_ao": 0.0})

  with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_ao, per_world=pw) as r_ao:
    assert r_ao._proxies is not None  # noqa: SLF001
    assert r_ao._proxies.raw_count == 10_000  # noqa: SLF001
    assert r_ao._proxies.count == contact_lib.MAX_PROXIES  # noqa: SLF001
    assert r_ao._proxies.proxies.ngroup == math.ceil(contact_lib.MAX_PROXIES / contact_lib.GROUP)  # noqa: SLF001

    out_ao = r_ao.render()
    assert out_ao.rgb is not None
    rgb_ao = out_ao.rgb.numpy()[0, 0].astype(np.float32)

    # Verify ZERO `-1` tile overflow sentinels anywhere in `bins`.
    bins = r_ao._proxies.proxies.bins.numpy()[0]  # noqa: SLF001
    counts = bins[:: contact_lib.BIN]
    assert int(counts.min()) >= 0, f"Contact AO tile bin overflowed to -1! min={counts.min()}"
    assert int(counts.max()) <= contact_lib.BIN - 1

  with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_no_ao, per_world=pw) as r_no:
    out_no = r_no.render()
    assert out_no.rgb is not None
    rgb_no = out_no.rgb.numpy()[0, 0].astype(np.float32)

  # The foreground cube must still darken the floor pixels around it compared to contact_ao=0!
  diff = rgb_no[..., :3].mean(axis=-1) - rgb_ao[..., :3].mean(axis=-1)
  assert float(diff.max()) > 3.0, f"foreground contact AO lost under 10k distractors: max diff={diff.max()}"


# -------------------------------------------------------------------------------------------------
# 4. P0 LIGHT CLIFF: FAST lighting.max_exact <= BALANCED & keeps 1-4 light scenes on inline_fast
# -------------------------------------------------------------------------------------------------


def test_p0_fast_preset_max_exact_bounded_and_preserves_inline_fast_for_4_lights() -> None:
  """`FAST` sets `lighting.max_exact=4 <= BALANCED` so 1-4 light robot scenes stay `inline_fast`
  while 256-4,096 light scenes never make `FAST` slower than `BALANCED`."""
  fast = rw.RenderSettings.fast()
  bal = rw.RenderSettings.balanced()
  assert fast.lighting.max_exact is not None
  assert bal.lighting.max_exact is not None
  assert fast.lighting.max_exact <= bal.lighting.max_exact
  assert fast.lighting.max_exact == 4

  def _make_nlight_scene(nlights: int) -> rw.GpuScene[None]:
    b = SceneBuilder()
    mat = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.7))
    eye3 = np.eye(3, dtype=np.float32)
    b.add_instance(InstanceKind.PLANE, material=mat, size=(10.0, 10.0, 0.1), xform=np.c_[eye3, [0.0, 0.0, 0.0]])
    for i in range(nlights):
      b.add_light(
        Light(kind=LightKind.SPHERE, treat_as_point=True, intensity=5.0, xform=np.c_[eye3, [0.2 * i, 0.0, 3.0]])
      )
    b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.5), (0.0, 0.0, 0.0))))
    with wp.ScopedDevice("cpu"):
      return rw.upload(b.build())

  # 4-light scene (like Franka): `light_cap` resolves to 0 -> stays `inline_fast`!
  gpu4 = _make_nlight_scene(4)
  s_fast = fast.replace(**{"performance.traversal": "software", "gi.enabled": False, "shadows.max_casters": None})
  with rw.Renderer(gpu4, nworld=1, cameras=["cam"], resolution=(16, 16), settings=s_fast) as r4:
    ctx4 = r4.context()
    assert ctx4.effective.light_cap == 0
    disp4 = explain_dispatch(ctx4, backend="optix", has_reflective=False, max_rays_per_caster=1)
    assert disp4.tier == "inline_fast"

  # 32-light scene: `FAST` caps exact lights to 4 (matching `BALANCED`), not uncapped!
  gpu32 = _make_nlight_scene(32)
  with rw.Renderer(gpu32, nworld=1, cameras=["cam"], resolution=(16, 16), settings=s_fast) as r32:
    assert r32.context().effective.light_cap == 4


# -------------------------------------------------------------------------------------------------
# 5. Built-In Profiler Dogfood Fixes: profile_scaling(graph=True) & ablation graph timing
# -------------------------------------------------------------------------------------------------


def test_profiler_scaling_fits_graph_ms_when_available_and_falls_back_to_total_ms(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """`analyze_scaling` and `profile_scaling(..., graph=True)` fit `time_exponent`, `time_r2`, and
  step-cliff ratios against `graph_ms` when present (ignoring eager Python host floors), and fall
  back to `total_ms` when `graph_ms is None`."""
  # Eager `total_ms` has a 1.5 ms constant Python host floor -> masks true linear GPU scaling!
  # True GPU `graph_ms` scales linearly `0.1 * N` (`alpha = 1.0`) with a 6x cliff at N=8->16.
  pts = [
    ScalingPoint(n=1, total_ms=1.6, graph_ms=0.1, vram_mb=100.0, tier="inline_rich"),
    ScalingPoint(n=2, total_ms=1.7, graph_ms=0.2, vram_mb=100.0, tier="inline_rich"),
    ScalingPoint(n=4, total_ms=1.9, graph_ms=0.4, vram_mb=100.0, tier="inline_rich"),
    ScalingPoint(n=8, total_ms=2.3, graph_ms=0.8, vram_mb=100.0, tier="inline_rich"),
  ]
  rep_graph = analyze_scaling("gpu_linear", pts)
  assert rep_graph.time_exponent is not None and rep_graph.time_r2 is not None
  assert rep_graph.time_exponent == pytest.approx(1.0, abs=1e-4)
  assert rep_graph.time_r2 == pytest.approx(1.0, abs=1e-4)
  assert "Graph (ms)" in rep_graph.summary()
  assert "| Graph (ms) |" in rep_graph.to_markdown()

  # Superlinear GPU cliff (0.8 -> 6.4 ms = 8x for 2x N) is detected on `graph_ms` even if masked
  # on eager `total_ms` (e.g., 5.0 -> 10.6 ms = 2.12x < 1.5 * 2 = 3.0x).
  pts_cliff = [
    ScalingPoint(n=8, total_ms=5.0, graph_ms=0.8, vram_mb=100.0, tier="inline_rich"),
    ScalingPoint(n=16, total_ms=10.6, graph_ms=6.4, vram_mb=100.0, tier="inline_rich"),
  ]
  rep_cliff = analyze_scaling("gpu_cliff", pts_cliff, cliff_factor=1.5)
  time_cliffs = [c for c in rep_cliff.cliffs if c.metric == "time"]
  assert len(time_cliffs) == 1
  assert time_cliffs[0].value_ratio == pytest.approx(8.0, abs=1e-4)
  assert time_cliffs[0].from_val == pytest.approx(0.8)
  assert time_cliffs[0].to_val == pytest.approx(6.4)

  # Fallback when `graph_ms is None` (CPU / `graph=False`): fits `total_ms`.
  pts_cpu = [
    ScalingPoint(n=1, total_ms=1.0, vram_mb=50.0, tier="software_fast"),
    ScalingPoint(n=4, total_ms=4.0, vram_mb=100.0, tier="software_fast"),
  ]
  rep_cpu = analyze_scaling("cpu_linear", pts_cpu)
  assert rep_cpu.time_exponent == pytest.approx(1.0, abs=1e-4)
  assert "Graph (ms)" not in rep_cpu.summary()

  # Verify `profile_scaling(..., graph=True)` forwards `prof.graph_ms` into `ScalingPoint`.
  class _FakeRenderer:
    def __init__(self, n: int) -> None:
      self._n = n
      self.closed = False

    def profile(self, *_a: object, **_kw: object) -> object:
      return type(
        "_Prof",
        (),
        {
          "total_ms": 2.0 + 0.1 * self._n,
          "graph_ms": 0.1 * self._n,
          "memory": type("_Mem", (), {"total_mb": 64.0})(),
          "dispatch": None,
          "backend": "optix",
          "total_launches": 10,
        },
      )()

    def close(self) -> None:
      self.closed = True

  rep_sweep = profile_scaling("fake_gpu", [1, 2, 4, 8], lambda n: _FakeRenderer(n), graph=True)  # type: ignore[arg-type, return-value]
  assert all(p.graph_ms is not None for p in rep_sweep.points)
  assert rep_sweep.time_exponent == pytest.approx(1.0, abs=1e-4)


def test_profiler_ablation_uses_cuda_graph_timing_when_graph_true(monkeypatch: pytest.MonkeyPatch) -> None:
  """`profile_renderer(..., attribute=True, graph=True)` times ablation steps with
  `_measure_cuda_graph_ms` and computes shares against `graph_ms` (avoiding >100% eager jitter)."""
  b = SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.4, 0.2), specular_roughness=0.25))
  eye3 = np.eye(3, dtype=np.float32)
  b.add_instance(InstanceKind.BOX, material=mat, size=(0.5, 0.5, 0.5), xform=np.c_[eye3, [0.0, 0.0, 0.0]])
  b.add_light(Light(kind=LightKind.SPHERE, treat_as_point=True, intensity=10.0, xform=np.c_[eye3, [1.5, -1.5, 3.0]]))
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "shadows.enabled": True,
      "shadows.max_casters": None,
      "reflections.enabled": True,
    }
  )

  graph_calls: list[str] = []

  def _fake_graph_ms(renderer: rw.Renderer[None], *_a: object, **_kw: object) -> float:
    s = renderer.settings
    # Deterministic monotonic synthetic GPU graph times cleanly below eager host jitter.
    ms = 0.20  # geometry traversal
    if s.outputs.shaded:
      ms += 0.25
    if s.shadows.enabled:
      ms += 0.20
    if s.reflections.enabled:
      ms += 0.35
    graph_calls.append(f"shaded={s.outputs.shaded},sh={s.shadows.enabled},refl={s.reflections.enabled}")
    return ms

  def _forbid_eager(*_a: object, **_kw: object) -> float:
    raise AssertionError("_time_renderer_ms should not be used when graph=True and _measure_cuda_graph_ms succeeds")

  monkeypatch.setattr(profiler, "_measure_cuda_graph_ms", _fake_graph_ms)
  monkeypatch.setattr(profiler, "_time_renderer_ms", _forbid_eager)

  with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(16, 16), settings=cfg) as r:
    prof = r.profile(warmup=0, repeats=1, attribute=True, graph=True)

  # Baseline + ablation steps all went through `_measure_cuda_graph_ms`.
  assert len(graph_calls) >= 4
  assert prof.graph_ms == pytest.approx(1.00, abs=1e-6)
  amap = prof.attribution_map()
  assert amap["materials_and_direct"].ms == pytest.approx(0.25, abs=1e-6)
  assert amap["hard_shadows"].ms == pytest.approx(0.20, abs=1e-6)
  assert amap["reflections"].ms == pytest.approx(0.35, abs=1e-6)
  # Every share is bounded in [0, 1] against `graph_ms = 1.00 ms`!
  assert all(0.0 <= a.share <= 1.0 + 1e-6 for a in prof.attribution)
