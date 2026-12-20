"""Wave-7 Fix-C regression tests: automatic camera cuts in large scenes (W7-3 P0-1),
`nworld=1` dynamic shared GI reset & `m.light_active` rebake (W7-3 P1-1 / W7-4 P1-1),
adaptive dynamic shared GI hysteresis (W7-3 P1-2), deformable `FLEX_HIT` camera motion vectors
(W7-3 P1-3), `torch.Tensor` support in `graph.fingerprint` (W7-2 BUG-P1-5), and captured
`RenderGraph` stability & zero-sync (W7-2 BUG-P1-3, BUG-P1-4, BUG-P1-6)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Literal, final

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp._base.records import record_field
from raywarp._base.warp_structs import warp_struct
from raywarp.core.kernels.abi.output_layout import FlowStatus
from raywarp.core.pipeline import graph
from raywarp.core.pipeline.gpu_scene.binding import StaleBinding
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.shade.lights.punctual import Light as PackedLight
from raywarp.scene.build.builder import MaterialId
from raywarp.scene.model.lights import EnvironmentLight, Light
from raywarp.scene.model.xform import quat_from_matrix

NO_GI = rw.settings.GI(enabled=False)


def _unit3(v: np.ndarray) -> np.ndarray:
  return v / math.sqrt(float(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]))


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, np.float64)
  t = np.asarray(target, np.float64)
  fwd = _unit3(t - e)
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
  right = _unit3(np.cross(fwd, up_ref))
  up = np.cross(right, fwd)
  q = quat_from_matrix(np.column_stack([right, up, -fwd]))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _add_box(b: rw.SceneBuilder, lo: tuple[float, float, float], hi: tuple[float, float, float], mat: MaterialId) -> None:
  lo_a, hi_a = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:3, :3] = np.eye(3, dtype=np.float32)
  xf[:, 3] = (lo_a + hi_a) * 0.5
  b.add_instance("box", size=tuple(((hi_a - lo_a) * 0.5).tolist()), xform=xf, material=mat)


def _rgb_u8(arr: wp.array | None, h: int, w: int) -> np.ndarray:
  assert arr is not None
  raw = arr.numpy()
  if raw.dtype == np.uint32:
    return raw.view(np.uint8).reshape(1, 1, h, w, 4)[0, 0, ..., :3].astype(np.float32)
  return raw.reshape(1, 1, h, w, -1)[0, 0, ..., :3].astype(np.float32)


# ---------------------------------------------------------------------------
# 1. W7-3 P0-1: Auto camera-cut detection in large scenes & 45-deg orientation cuts
# ---------------------------------------------------------------------------


def test_p0_1_compute_cut_dist_capped_for_large_scenes() -> None:
  """`Renderer._compute_cut_dist` caps large architectural/outdoor scenes at 6.0 m while keeping
  small tabletop scenes at 2.5 m so normal 2 m dollies never false-trigger."""
  b_small = rw.SceneBuilder()
  mat_s = b_small.add_material(rw.Material(base_color=(0.7, 0.7, 0.7)))
  _add_box(b_small, (-1.0, -1.0, 0.0), (1.0, 1.0, 1.0), mat_s)
  sc_small = rw.upload(b_small.build(), device="cpu")
  assert rw.Renderer._compute_cut_dist(sc_small) == pytest.approx(2.5)  # noqa: SLF001

  b_large = rw.SceneBuilder()
  mat_l = b_large.add_material(rw.Material(base_color=(0.7, 0.7, 0.7)))
  _add_box(b_large, (-30.0, -20.0, 0.0), (30.0, 20.0, 15.0), mat_l)
  sc_large = rw.upload(b_large.build(), device="cpu")
  assert rw.Renderer._compute_cut_dist(sc_large) == pytest.approx(6.0)  # noqa: SLF001


@pytest.mark.parametrize("adaptation", ["locked", "continuous"])
def test_p0_1_large_scene_teleport_and_angle_cut_reset_taa_and_exposure(
  adaptation: Literal["locked", "continuous"],
) -> None:
  """A 15 m interior teleport in a 60 m scene (same view direction) and a 60-deg rotation cut
  both trigger auto-cut detection, resetting TAA count and auto-exposure on Frame 0 (no blackout
  or whiteout); normal 15-deg pans with 0.5 m step never false-trigger."""
  b = rw.SceneBuilder()
  bright = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), emission_luminance=400.0))
  dim = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), emission_luminance=0.5))
  shell = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  # 60 m architectural extent (like Sponza)
  _add_box(b, (-30.0, -15.0, -0.2), (30.0, 15.0, 0.0), shell)
  # Bright courtyard wall at x = -8, y = +2
  _add_box(b, (-12.0, 2.0, 0.0), (-4.0, 2.3, 6.0), bright)
  # Dark alcove wall 17 m away at x = +9, y = +2 (identical facing direction +Y!)
  _add_box(b, (5.0, 2.0, 0.0), (13.0, 2.3, 6.0), dim)
  # Side wall at x = -12 for 60-deg rotation cut test
  _add_box(b, (-12.3, -4.0, 0.0), (-12.0, 2.0, 6.0), dim)
  scene = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "motion"),
    gi=NO_GI,
    aa=rw.settings.AntiAliasing(spp=1, mode="taa"),
    environment=rw.settings.Environment(enabled=False, background=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation=adaptation),
    performance=rw.settings.Performance(traversal="software"),
  ).replace({"lighting.camera_light": False, "lighting.fill": 0.0, "lighting.emissive_lights": False})

  p_bright = _look_at((-8.0, -1.0, 2.5), (-8.0, 2.0, 2.5)).reshape(1, 1, 7)
  p_pan = _look_at((-7.6, -1.0, 2.5), (-7.0, 2.0, 2.5)).reshape(1, 1, 7)  # ~11 deg, 0.4 m: normal pan
  p_dim = _look_at((9.0, -1.0, 2.5), (9.0, 2.0, 2.5)).reshape(1, 1, 7)  # 17 m teleport, 0 deg rotation!
  p_rot60 = _look_at((-8.0, -1.0, 2.5), (-11.0, 0.7, 2.5)).reshape(1, 1, 7)  # ~60 deg cut, 0 m translation

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(24, 24), settings=cfg) as r:
    assert r._cut_dist == pytest.approx(6.0)  # noqa: SLF001
    r.camera_pose.assign(p_bright)
    for _ in range(3):
      r.render()
    wp.synchronize()
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    assert r._history is not None  # noqa: SLF001
    ev_bright = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    count_before_pan = int(r._history.struct.count.numpy()[0, 0])  # noqa: SLF001

    # Normal camera pan (~11 deg, 0.4 m) must NOT false-trigger a cut.
    r.camera_pose.assign(p_pan)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == count_before_pan + 1  # noqa: SLF001

    # 17 m teleport from sunlit courtyard into dark alcove WITHOUT reset_worlds().
    r.camera_pose.assign(p_dim)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == 1  # noqa: SLF001
    ev_dim = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    rgb_dim = _rgb_u8(r.outputs.rgb, 24, 24)
    assert ev_dim < ev_bright - 4.0, f"expected immediate EV re-meter: bright={ev_bright:.2f}, dim={ev_dim:.2f}"
    assert float(rgb_dim.mean()) > 35.0, f"dark alcove blacked out after cut: mean={rgb_dim.mean():.2f}"

    # Teleport back from dark alcove to sunlit courtyard -> must NOT blow out white.
    r.camera_pose.assign(p_bright)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == 1  # noqa: SLF001
    ev_back = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    assert abs(ev_back - ev_bright) < 0.25, f"return cut did not snap EV: back={ev_back:.2f} vs {ev_bright:.2f}"

    # Advance 2 frames, then do a 60-deg pure rotation cut (0 m translation) -> must trigger cut!
    r.render()
    r.render()
    assert int(r._history.struct.count.numpy()[0, 0]) >= 3  # noqa: SLF001
    r.camera_pose.assign(p_rot60)
    r.render()
    wp.synchronize()
    assert int(r._history.struct.count.numpy()[0, 0]) == 1  # noqa: SLF001


# ---------------------------------------------------------------------------
# 2. W7-3 P1-1: `nworld=1` dynamic shared GI reset matches fresh cold bake
# ---------------------------------------------------------------------------


def test_p1_1_nworld1_dynamic_shared_reset_worlds_matches_fresh_cold_bake() -> None:
  """After a dynamic sun sweep on `nworld=1`, restoring the original sun direction and calling
  `reset_worlds()` produces bit-identical GI irradiance to a fresh cold renderer (zero stale
  probe blotches), even when `reset_worlds()` is called on a still sun frame."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.8, 0.75, 0.7), specular_roughness=0.9))
  red = b.add_material(rw.Material(base_color=(0.85, 0.15, 0.10), specular_roughness=0.9))
  _add_box(b, (-1.5, -1.5, -0.1), (1.5, 1.5, 0.0), wall)
  _add_box(b, (-1.5, -1.5, 2.0), (1.5, 1.5, 2.1), wall)
  _add_box(b, (-1.5, 1.4, 0.0), (1.5, 1.5, 2.0), red)
  _add_box(b, (-1.5, -1.5, 0.0), (-1.4, 1.5, 2.0), wall)
  b.add_light(Light.sun((-0.6, 0.4, -0.7), illuminance=50000.0, color=(1.0, 0.95, 0.85)))
  b.add_environment(EnvironmentLight(intensity=500.0, color=(0.5, 0.65, 1.0)))
  scene = rw.upload(b.build(), device="cpu")

  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "indirect"),
    gi=rw.settings.GI(enabled=True, spacing=0.75, max_probes=64, rays=64, bake_updates=3),
    exposure=rw.settings.Exposure(mode="manual", ev100=11.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="none"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(light=["dir"])
  pose = _look_at((0.8, -1.2, 1.0), (-0.2, 0.8, 0.8)).reshape(1, 1, 7)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=cfg, per_world=pw) as r:
    r.camera_pose.assign(pose)
    base_dir = r.per_world["light.dir"].numpy().copy()
    r.render(seed=1)
    # Sweep sun direction across 6 frames to enter `_dynamic_shared` and advance `vol.updates`.
    for k in range(1, 7):
      az = math.radians(15.0 * k)
      d = _unit3(np.array([-0.6 * math.cos(az), 0.6 * math.sin(az), -0.55], dtype=np.float32)).astype(np.float32)
      r.per_world["light.dir"].assign(d.reshape(1, 1, 3))
      r.render(seed=1)
    assert r._baked._dynamic_shared  # noqa: SLF001

    # Restore original sun direction and call `reset_worlds()` -> cold in-place re-bake!
    r.per_world["light.dir"].assign(base_dir)
    r.reset_worlds()
    r.render(seed=1)
    wp.synchronize()
    assert r.outputs.indirect is not None
    after_reset_ind = r.outputs.indirect.numpy().copy()
    after_reset_rgb = _rgb_u8(r.outputs.rgb, 18, 24)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(24, 18), settings=cfg, per_world=pw) as fresh:
    fresh.camera_pose.assign(pose)
    fresh.render(seed=1)
    wp.synchronize()
    assert fresh.outputs.indirect is not None
    fresh_ind = fresh.outputs.indirect.numpy().copy()
    fresh_rgb = _rgb_u8(fresh.outputs.rgb, 18, 24)

  np.testing.assert_allclose(after_reset_ind, fresh_ind, rtol=1e-5, atol=1e-6)
  np.testing.assert_array_equal(after_reset_rgb, fresh_rgb)


# ---------------------------------------------------------------------------
# 3. W7-3 P1-2: Device-side adaptive hysteresis eliminates 14-frame color lag
# ---------------------------------------------------------------------------


def test_p1_2_adaptive_dynamic_hysteresis_tracks_sweeps_without_boiling_slow_sun() -> None:
  """`Groups.step_dynamic_hysteresis` keeps `h == 0.90` on static/tiny yaw jitter, stays smooth
  (`>= 0.80`) on slow sun sweeps, drops to `<= 0.60` on rapid warm->cool color sweeps, and drops
  immediately to `0.25` on sudden light on/off toggles."""
  dev = wp.get_device("cpu")
  g = gi_groups.Groups(1, digests=None, device=dev)
  light_dtype = np.dtype(warp_struct(PackedLight).ctype)
  skip = wp.zeros(1, dtype=wp.int32, device=dev)
  env_int = wp.array([1.0], dtype=float, device=dev)
  env_yaw = wp.array([0.0], dtype=float, device=dev)

  def _make_light(ci: tuple[float, float, float], direction: tuple[float, float, float], active: bool = True) -> wp.array:
    arr = np.zeros((1, 1), dtype=light_dtype)
    record_field(arr, "active")[0, 0] = active
    record_field(arr, "color_intensity")[0, 0] = ci
    record_field(arr, "dir")[0, 0] = direction
    record_field(arr, "pos")[0, 0] = (0.0, 0.0, 2.0)
    return wp.array(arr, dtype=PackedLight, device=dev)

  # 1. Tiny env.yaw sweep (0.01 rad/frame): stays at DYNAMIC_HYST_MAX (0.90).
  lit0 = _make_light((10.0, 10.0, 10.0), (0.0, 0.0, -1.0))
  g.snapshot_dynamic(lit0, 1, env_int, env_yaw)
  h = 0.0
  for k in range(1, 8):
    env_yaw.fill_(0.01 * k)
    h = float(g.step_dynamic_hysteresis(lit0, 1, skip, env_int, env_yaw, 0.5).numpy()[0])
  assert h == pytest.approx(gi_groups.DYNAMIC_HYST_MAX, abs=1e-4)

  # 2. Slow sun sweep (1.5 deg/frame): stays high (>= 0.80) so moving-sun wall flicker stays tiny.
  env_yaw.fill_(0.0)
  g.snapshot_dynamic(lit0, 1, env_int, env_yaw)
  h_sun = 1.0
  for k in range(1, 15):
    ang = math.radians(1.5 * k)
    lit_k = _make_light((10.0, 10.0, 10.0), (math.sin(ang), 0.0, -math.cos(ang)))
    h_sun = float(g.step_dynamic_hysteresis(lit_k, 1, skip, env_int, env_yaw, 0.5).numpy()[0])
  assert h_sun >= 0.80, f"slow sun sweep hysteresis dropped too low: {h_sun:.3f}"

  # 3. Rapid 18-frame warm orange -> cool cyan color sweep: drops <= 0.60 for fast tracking!
  c_warm = np.array([10.0, 5.5, 2.0], np.float32)
  c_cool = np.array([2.0, 7.5, 10.0], np.float32)
  g.snapshot_dynamic(_make_light(tuple(c_warm.tolist()), (0.0, 0.0, -1.0)), 1, env_int, env_yaw)
  h_sweep = []
  for k in range(1, 19):
    u = k / 18.0
    ci = (1.0 - u) * c_warm + u * c_cool
    lit_k = _make_light(tuple(ci.tolist()), (0.0, 0.0, -1.0))
    h_sweep.append(float(g.step_dynamic_hysteresis(lit_k, 1, skip, env_int, env_yaw, 0.5).numpy()[0]))
  assert min(h_sweep) <= 0.60, f"color sweep hysteresis stayed too high: {h_sweep}"

  # 4. Sudden OFF -> ON switch: drops immediately to DYNAMIC_HYST_MIN (0.25).
  g.snapshot_dynamic(_make_light((10.0, 10.0, 10.0), (0.0, 0.0, -1.0), active=False), 1, env_int, env_yaw)
  h_toggle = float(
    g.step_dynamic_hysteresis(_make_light((10.0, 10.0, 10.0), (0.0, 0.0, -1.0), active=True), 1, skip, env_int, env_yaw, 0.5)
    .numpy()[0]
  )
  assert h_toggle == pytest.approx(gi_groups.DYNAMIC_HYST_MIN, abs=1e-4)


def test_p1_2_end_to_end_cornell_color_sweep_tracks_cool_cyan_without_orange_lag() -> None:
  """On an 18-frame warm->cool light color sweep with `gi.basis=False`, adaptive hysteresis
  converges the bounced wall irradiance to cool cyan (B > R) instead of lagging warm orange."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  _add_box(b, (-1.2, -1.2, -0.05), (1.2, 1.2, 0.0), white)
  _add_box(b, (-1.2, -1.2, 2.0), (1.2, 1.2, 2.05), white)
  _add_box(b, (-1.2, 1.15, 0.0), (1.2, 1.2, 2.0), white)
  _add_box(b, (-1.2, -1.2, 0.0), (-1.15, 1.2, 2.0), white)
  _add_box(b, (1.15, -1.2, 0.0), (1.2, 1.2, 2.0), white)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=4000.0,
      color=(1.0, 0.5, 0.15),
      radius=0.1,
      xform=np.c_[np.eye(3), [0.0, 0.0, 1.75]],
    )
  )
  scene = rw.upload(b.build(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("indirect"),
    gi=rw.settings.GI(enabled=True, basis=False, spacing=0.6, max_probes=64, rays=48, bake_updates=3),
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=6.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="none"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(light=["color"])
  pose = _look_at((0.0, -0.95, 1.0), (0.0, 1.0, 1.0)).reshape(1, 1, 7)
  c0 = np.array([1.0, 0.5, 0.15], np.float32)
  c1 = np.array([0.15, 0.75, 1.0], np.float32)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg, per_world=pw) as r:
    r.camera_pose.assign(pose)
    r.render(seed=1)
    for k in range(1, 19):
      u = k / 18.0
      col = (1.0 - u) * c0 + u * c1
      r.per_world["light.color"].assign(col.reshape(1, 1, 3))
      r.render(seed=1)
    wp.synchronize()
    assert r.outputs.indirect is not None
    swept = r.outputs.indirect.numpy()[0, 0].copy()

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg, per_world=pw) as ref:
    ref.camera_pose.assign(pose)
    ref.per_world["light.color"].assign(c1.reshape(1, 1, 3))
    ref.render(seed=1)
    wp.synchronize()
    assert ref.outputs.indirect is not None
    settled = ref.outputs.indirect.numpy()[0, 0].copy()

  # At frame 18, indirect wall bounce must already be cool cyan (B >> R) and close to settled ref!
  assert float(swept[..., 2].mean()) > 1.8 * float(swept[..., 0].mean()), (
    f"indirect GI lagged warm orange: mean RGB={swept.mean(axis=(0, 1))}"
  )
  rel_err = float(np.mean(np.abs(swept - settled))) / max(float(np.mean(settled)), 1e-6)
  assert rel_err < 0.20, f"swept indirect GI lagged settled cyan ref too much: rel_err={rel_err:.3f}"


# ---------------------------------------------------------------------------
# 4. W7-3 P1-3: Deformable FLEX_HIT emits camera-reprojected motion vectors
# ---------------------------------------------------------------------------


_FLEX_CLOTH_XML = """
<mujoco>
  <option timestep="0.005"/>
  <worldbody>
    <light pos="0 -2 3" dir="0 0.4 -1" diffuse="1 1 1"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.5 0.5 0.5 1"/>
    <geom name="ball" type="sphere" pos="0 0.6 0.35" size="0.32" rgba="0.8 0.3 0.2 1"/>
    <flexcomp name="cloth" type="grid" count="5 5 1" spacing="0.14 0.14 0.14" pos="0 0.0 0.55" radius="0.02" dim="2"
      rgba="0.2 0.6 0.9 1">
      <edge equality="true"/>
      <contact contype="0" conaffinity="0"/>
    </flexcomp>
  </worldbody>
</mujoco>
"""


def test_p1_3_deformable_flex_hit_emits_accurate_camera_motion_vectors() -> None:
  """Deformable `FLEX_HIT` pixels reproject through the previous camera so camera pan produces
  accurate motion vectors matching neighboring rigid geometry instead of hardcoded `(0, 0)`."""
  mjm = mujoco.MjModel.from_xml_string(_FLEX_CLOTH_XML)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=1)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)

  cfg = rw.RenderSettings(
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      seg=rw.settings.IdOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  p0 = _look_at((0.0, -1.6, 0.95), (0.0, 0.2, 0.45)).reshape(1, 1, 7)
  p1 = _look_at((0.25, -1.6, 0.95), (0.25, 0.2, 0.45)).reshape(1, 1, 7)

  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(48, 36), settings=cfg) as r:
    r.camera_pose.assign(p0)
    r.render(d)
    r.render(d)
    wp.synchronize()
    assert r.outputs.seg is not None and r.outputs.motion is not None and r.outputs.flow_status is not None
    flex_seg_id = mjm.ngeom  # MuJoCo seg assigns ngeom + flex_id to deformable flex hits
    seg0 = r.outputs.seg.numpy()[0, 0]
    flex_mask0 = seg0 == flex_seg_id
    assert int(flex_mask0.sum()) > 20, f"cloth did not cover enough pixels (seg unique={np.unique(seg0)})"
    # Static camera: zero motion, VALID flow status.
    np.testing.assert_array_equal(r.outputs.motion.numpy()[0, 0][flex_mask0], 0.0)
    assert (r.outputs.flow_status.numpy()[0, 0][flex_mask0] == int(FlowStatus.VALID)).all()

    # Horizontal camera pan: cloth must emit non-zero horizontal motion matching rigid geometry!
    r.camera_pose.assign(p1)
    r.render(d)
    wp.synchronize()
    seg1 = r.outputs.seg.numpy()[0, 0]
    mv1 = r.outputs.motion.numpy()[0, 0]
    fs1 = r.outputs.flow_status.numpy()[0, 0]
    flex_mask1 = seg1 == flex_seg_id
    rigid_mask1 = (seg1 >= 0) & (seg1 < flex_seg_id) & (fs1 == int(FlowStatus.VALID))
    assert int(flex_mask1.sum()) > 20 and int(rigid_mask1.sum()) > 20
    flex_mx = float(mv1[flex_mask1][:, 0].mean())
    rigid_mx = float(mv1[rigid_mask1][:, 0].mean())
    assert abs(flex_mx) > 2.0, f"FLEX_HIT emitted near-zero camera motion: {flex_mx:.3f} px"
    assert np.sign(flex_mx) == np.sign(rigid_mx), f"FLEX_HIT motion sign mismatch: flex={flex_mx}, rigid={rigid_mx}"


# ---------------------------------------------------------------------------
# 5. W7-2 BUG-P1-5: `graph.fingerprint` supports raw `torch.Tensor` directly
# ---------------------------------------------------------------------------


@final
class _TensorLike:
  """Minimal `torch.Tensor`-compatible buffer exposing `.data_ptr()`, `.stride()`,
  `.element_size()`, `.shape`, `.dtype`, and `.device` (no `ptr` attribute)."""

  def __init__(
    self,
    buf: np.ndarray,
    *,
    shape: tuple[int, ...] | None = None,
    strides_elems: tuple[int, ...] | None = None,
    dtype: str | None = None,
    device: str = "cpu",
  ) -> None:
    self._buf = buf
    self.shape = tuple(buf.shape) if shape is None else shape
    self._strides = tuple(s // buf.itemsize for s in buf.strides) if strides_elems is None else strides_elems
    self._elem_size = buf.itemsize
    self.dtype = f"torch.{buf.dtype}" if dtype is None else dtype
    self.device = device

  def data_ptr(self) -> int:
    return self._buf.ctypes.data

  def stride(self) -> tuple[int, ...]:
    return self._strides

  def element_size(self) -> int:
    return self._elem_size


@pytest.mark.parametrize("mutation", ["pointer", "shape", "strides", "dtype", "device", "removed", "added"])
def test_bug_p1_5_graph_fingerprint_supports_data_ptr_tensors(mutation: str) -> None:
  """`graph.fingerprint` and `RenderGraph(arrays=...)` accept `.data_ptr()` / `.stride()` tensors
  directly (like `torch.Tensor` in `docs/robotics.md`), allow in-place writes, and raise
  `StaleBinding` on pointer, shape, stride, dtype, device, or key changes."""

  @final
  class _StubRenderer:
    def __init__(self) -> None:
      self.device = wp.get_device("cpu")

    def _graph_version(self) -> int:
      return 0

    def _graph_arrays(self, sim: object) -> dict[str, wp.array]:
      return {}

    def _before_replay(self, sim: object) -> None:
      pass

    def _replayed(self) -> None:
      pass

  @final
  class _StubSegments:
    def __init__(self) -> None:
      self.launches = 0

    def launch(self) -> None:
      self.launches += 1

  raw = np.zeros((4, 3), dtype=np.float32)
  actions = _TensorLike(raw, device="cuda:0")
  wp_buf = wp.zeros(4, dtype=wp.float32, device="cpu")
  fp_t = graph.fingerprint(actions)
  assert fp_t[0] == actions.data_ptr()
  assert fp_t[1] == (4, 3)
  assert fp_t[2] == (12, 4)  # byte strides
  assert fp_t[3] == "torch.float32"
  assert fp_t[4] == "cuda:0"

  # Also verify `__array_interface__` (NumPy ndarray) works cleanly.
  fp_np = graph.fingerprint(raw)
  assert fp_np[0] == raw.ctypes.data
  assert fp_np[1] == (4, 3)

  holder: dict[str, object] = {"actions": actions, "wp_buf": wp_buf}
  seg = _StubSegments()
  rg = graph.RenderGraph(_StubRenderer(), seg, None, arrays=lambda: holder)  # pyrefly: ignore[bad-argument-type]

  # In-place buffer write keeps graph valid.
  raw.fill(2.5)
  rg.launch()
  assert seg.launches == 1

  if mutation == "pointer":
    holder["actions"] = _TensorLike(np.zeros((4, 3), dtype=np.float32), device="cuda:0")
  elif mutation == "shape":
    holder["actions"] = _TensorLike(raw, shape=(2, 6), strides_elems=(6, 1), device="cuda:0")
  elif mutation == "strides":
    holder["actions"] = _TensorLike(raw, shape=(4, 3), strides_elems=(1, 4), device="cuda:0")
  elif mutation == "dtype":
    holder["actions"] = _TensorLike(raw, dtype="torch.int32", device="cuda:0")
  elif mutation == "device":
    holder["actions"] = _TensorLike(raw, device="cpu")
  elif mutation == "removed":
    holder.pop("actions")
  else:
    holder["extra"] = _TensorLike(np.zeros(2, dtype=np.float32), device="cuda:0")

  with pytest.raises(StaleBinding, match="caller"):
    rg.launch()
  assert seg.launches == 1


def test_bug_p1_5_graph_fingerprint_real_torch_tensor() -> None:
  """Real `torch.Tensor` (when PyTorch is installed) fingerprints cleanly and detects swaps."""
  torch = pytest.importorskip("torch")
  t = torch.zeros((4, 3), dtype=torch.float32)
  fp = graph.fingerprint(t)
  assert fp[0] == t.data_ptr()
  assert fp[1] == (4, 3)
  assert fp[2] == (12, 4)
  assert graph.fingerprint(t.t()) != fp
  assert graph.fingerprint(t.reshape(2, 6)) != fp
  assert graph.fingerprint(t.view(torch.int32)) != fp


# ---------------------------------------------------------------------------
# 6. W7-2 BUG-P1-3, BUG-P1-4, BUG-P1-6: Capture stability + PerWorld GI + zero sync
# ---------------------------------------------------------------------------


_GRAPH_MJCF = """
<mujoco>
  <option timestep="0.01"/>
  <visual><headlight active="0"/></visual>
  <worldbody>
    <light name="key" type="point" pos="-1.0 -1.5 2.5" diffuse="2.0 2.0 2.0" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.6 0.6 0.6 1"/>
    <body name="box" pos="0 0 0.4">
      <freejoint/>
      <geom name="box_g" type="box" size="0.25 0.25 0.25" rgba="0.8 0.3 0.2 1"/>
    </body>
    <camera name="main" pos="0 -2.6 1.2" xyaxes="1 0 0 0 0.35 0.94" fovy="55"/>
  </worldbody>
</mujoco>
"""


def _mock_cpu_capture(monkeypatch: pytest.MonkeyPatch, *, replay_work: bool = False) -> None:
  """Replaces `graph.capture` with a host-only stand-in executing warmup -> before_record -> record.
  On CUDA, `Segments.launch()` replays recorded GPU work without re-entering `Renderer.render`
  (`replay_work=False`); pass `replay_work=True` to also re-execute Python work on CPU."""

  @final
  class _ReplaySegments:
    def __init__(self, work: Callable[[], None]) -> None:
      self._work = work
      self.launches = 0

    def launch(self) -> None:
      self.launches += 1
      if replay_work:
        self._work()

  def _fake_capture(
    device: wp.DeviceLike,
    work: Callable[[], None],
    *,
    before_record: Callable[[], None] | None = None,
  ) -> _ReplaySegments:
    work()
    if before_record is not None:
      before_record()
    work()
    return _ReplaySegments(work)

  monkeypatch.setattr(graph, "capture", _fake_capture)


def test_bug_p1_3_and_p1_6_capture_fast_locked_auto_reset_history_zero_sync(monkeypatch: pytest.MonkeyPatch) -> None:
  """`Renderer.capture()` + `FAST` + `exposure.adaptation="locked"` survives `reset_history()`
  and eager `render()` without raising `StaleBinding`, AND `graph.launch()` triggers strictly 0
  `wp.synchronize_device` calls even immediately after `reset_history()`."""
  _mock_cpu_capture(monkeypatch)
  mjm = mujoco.MjModel.from_xml_string(_GRAPH_MJCF)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=2)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)
  cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.rays": 32,
      "gi.bake_updates": 2,
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
    }
  )

  with rw.Renderer(scene, nworld=2, cameras=["main"], resolution=(24, 18), settings=cfg) as r:
    # Eager render before capture still uses the inline locked-exposure fast path.
    r.render(d)
    assert r._exposure_locked is True  # noqa: SLF001

    actions = _TensorLike(np.zeros((2, 1), dtype=np.float32))
    g = r.capture(lambda: mjw.step(m, d), sim=d, arrays=lambda: {"actions": actions})
    assert not r._exposure_locked  # noqa: SLF001

    # Simulate W7-2 Block 3 sequence: reset_history -> eager render -> reset_history -> launch!
    r.reset_history()
    r.render(d)
    r.reset_history()

    sync_calls: list[wp.DeviceLike] = []
    orig_sync = wp.synchronize_device

    def _spy_sync(dev: wp.DeviceLike = None) -> None:
      sync_calls.append(dev)
      orig_sync(dev)

    monkeypatch.setattr(wp, "synchronize_device", _spy_sync)
    g.launch(d)
    g.launch(d)
    assert sync_calls == [], f"RenderGraph.launch synchronized device: {sync_calls}"


@pytest.mark.parametrize("nworld", [1, 4])
def test_bug_p1_4_capture_inplace_per_world_material_light_gi_on_no_stale_binding(
  monkeypatch: pytest.MonkeyPatch, nworld: int
) -> None:
  """In-place `PerWorld` material/light writes after `r.capture()` with `gi.enabled=True` do NOT
  raise `StaleBinding` (uses `Relight` for `nworld > 1` and dynamic shared GI for `nworld == 1`)
  and keep 0 `wp.synchronize_device` calls during `graph.launch()`."""
  _mock_cpu_capture(monkeypatch, replay_work=True)
  mjm = mujoco.MjModel.from_xml_string(_GRAPH_MJCF)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)
  pw = rw.PerWorld(material=["base_color"], light=["strength", "color"], camera=["fovy"])
  cfg = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.rays": 32,
      "gi.bake_updates": 2,
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
    }
  )

  with rw.Renderer(scene, nworld=nworld, cameras=["main"], resolution=(24, 18), settings=cfg, per_world=pw) as r:
    g = r.capture(lambda: mjw.step(m, d), sim=d)
    vol = r.debug.gi_volume
    assert vol is not None
    if nworld > 1:
      assert vol.relight is not None
    else:
      assert r._baked._dynamic_shared is True  # noqa: SLF001

    sync_calls: list[object] = []
    orig_sync = wp.synchronize_device
    monkeypatch.setattr(wp, "synchronize_device", lambda dev=None: (sync_calls.append(dev), orig_sync(dev)))

    # In-place PerWorld material mutation + launch
    bc = r.per_world["material.base_color"].numpy().copy()
    bc[..., :3] = (0.1, 0.9, 0.2)
    r.per_world["material.base_color"].assign(bc)
    g.launch(d)

    # In-place PerWorld light strength + color + camera.fovy mutation + launch
    ls = r.per_world["light.strength"].numpy().copy()
    ls[:] *= 2.5
    r.per_world["light.strength"].assign(ls)
    lc = r.per_world["light.color"].numpy().copy()
    lc[:] = (0.3, 0.8, 1.0)
    r.per_world["light.color"].assign(lc)
    fv = r.per_world["camera.fovy"].numpy().copy()
    fv[:] = 45.0
    r.per_world["camera.fovy"].assign(fv)
    g.launch(d)
    g.launch(d)

    assert sync_calls == [], f"RenderGraph.launch synchronized device: {sync_calls}"
    # Genuine setting change still invalidates the captured graph cleanly.
    r.update_settings(**{"post.tone_mapper": "agx"})
    with pytest.raises(StaleBinding):
      g.launch(d)
