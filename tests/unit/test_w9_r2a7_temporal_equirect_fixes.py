"""W9 R2-A7 regression tests:
1. Analytic TSR 0.5x (`aa.tsr="analytic"`) static boiling elimination & fast-motion responsiveness.
2. `equirect_360` (`CameraSpec(rays=...)` / `BUNDLE`) Contact AO projection & 360-degree parity.
3. `reflections.mode="vndf"` post-fade early weight-cutoff gate at `r=0.49` aligned with `dominant`.
"""

from __future__ import annotations

import math

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.scene.model.xform import quat_from_matrix

NO_GI = rw.settings.GI(enabled=False)


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, np.float64)
  t = np.asarray(target, np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  q = quat_from_matrix(np.column_stack([right, up, -fwd]))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _make_equirect_rays(width: int, height: int) -> np.ndarray:
  """360x180 equirectangular camera-frame rays (`u=0.5 -> -z`, `u=0.75 -> +x`, `u=0/1 -> +z`)."""
  u = (np.arange(width).astype(np.float32) + 0.5) / float(width)
  v = (np.arange(height).astype(np.float32) + 0.5) / float(height)
  uu, vv = np.meshgrid(u, v)
  yaw = (uu - 0.5) * (2.0 * np.pi)
  pitch = (0.5 - vv) * np.pi
  cp = np.cos(pitch)
  rays = np.zeros((height, width, 2, 3), dtype=np.float32)
  rays[..., 1, 0] = np.sin(yaw) * cp
  rays[..., 1, 1] = np.sin(pitch)
  rays[..., 1, 2] = -np.cos(yaw) * cp
  return rays


# ---------------------------------------------------------------------------
# 1. Analytic TSR 0.5x static stability + motion responsiveness
# ---------------------------------------------------------------------------


def test_analytic_tsr_half_scale_static_stability_and_motion_responsiveness() -> None:
  """Analytic TSR 0.5x converges smoothly on high-contrast static edges (eliminating the ~38 RMSE
  2-band Wiener boiling bug) while responding immediately without ghosting on fast camera orbit."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.92, 0.92, 0.92), specular_roughness=0.8))
  dark = b.add_material(rw.Material(base_color=(0.04, 0.04, 0.05), specular_roughness=0.8))
  red = b.add_material(rw.Material(base_color=(0.88, 0.12, 0.10), specular_roughness=0.4))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=white)
  b.add_instance("box", size=(3.0, 0.05, 2.0), xform=np.c_[np.eye(3), [0.0, 1.5, 1.0]], material=white)
  for k in range(-8, 9):
    xf = np.c_[np.eye(3, dtype=np.float32), np.array([k * 0.14, 1.42, 0.8], dtype=np.float32)]
    b.add_instance("box", size=(0.03, 0.02, 0.65), xform=xf, material=dark if k % 2 == 0 else red)
  for k in range(6):
    xf = np.c_[np.eye(3, dtype=np.float32), np.array([0.0, 1.40, 0.25 + k * 0.18], dtype=np.float32)]
    b.add_instance("box", size=(1.1, 0.02, 0.025), xform=xf, material=dark)
  b.add_light(rw.scene.Light.sun((-0.3, 0.5, -0.8), illuminance=35000.0, color=(1.0, 0.97, 0.92)))
  b.add_environment(rw.scene.EnvironmentLight(intensity=1500.0))
  scene = rw.upload(b.build(), device="cpu")
  static_pose = _look_at((0.0, -1.6, 0.8), (0.0, 1.4, 0.7)).reshape(1, 1, 7)

  cfg_tsr = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    exposure=rw.settings.Exposure(mode="manual", ev100=12.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="taa", scale=0.5, tsr="analytic"),
    performance=rw.settings.Performance(traversal="software"),
  )
  cfg_noaa = cfg_tsr.replace(aa=rw.settings.AntiAliasing(spp=1, mode="none"))

  # Part A: 20-frame static stability (previously ~38.5 steady ΔLuma RMSE, now ~5.0 -> >7x drop).
  frames: list[np.ndarray] = []
  with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(96, 64), settings=cfg_tsr) as r:
    r.camera_pose.assign(static_pose)
    for _ in range(20):
      r.render()
      wp.synchronize()
      assert r.outputs.rgb is not None
      frames.append(r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float32).copy())
  lumas = [0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2] for f in frames]
  step_rmses = [float(np.sqrt(np.mean((lumas[i] - lumas[i - 1]) ** 2))) for i in range(12, 20)]
  steady_rmse = sum(step_rmses) / len(step_rmses)
  last_rmse = step_rmses[-1]
  px_std_mean = float(np.std(np.stack(lumas[12:20], axis=0), axis=0).mean())
  assert steady_rmse < 8.5, f"Analytic TSR 0.5x still boiling: steady ΔLuma RMSE={steady_rmse:.3f}"
  assert last_rmse < 6.0, f"Analytic TSR 0.5x frame-19 ΔLuma RMSE too high: {last_rmse:.3f}"
  assert px_std_mean < 3.5, f"Analytic TSR 0.5x px_std mean too high: {px_std_mean:.3f}"

  # Part B: Fast camera orbit after 16 static frames tracks No-AA cleanly (no ghosting).
  bm = rw.SceneBuilder()
  bm_floor = bm.add_material(rw.Material(base_color=(0.85, 0.85, 0.85), specular_roughness=0.8))
  bm_box = bm.add_material(rw.Material(base_color=(0.90, 0.12, 0.10), specular_roughness=0.4))
  bm.add_instance("box", size=(4.0, 4.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=bm_floor)
  bm.add_instance("box", size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.0, 0.0, 0.3]], material=bm_box)
  bm.add_light(rw.scene.Light.sun((-0.3, 0.5, -0.8), illuminance=35000.0))
  bm.add_environment(rw.scene.EnvironmentLight(intensity=1500.0))
  motion_scene = rw.upload(bm.build(), device="cpu")

  with (
    rw.Renderer(motion_scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(64, 48), settings=cfg_tsr) as r_tsr,
    rw.Renderer(motion_scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(64, 48), settings=cfg_noaa) as r_ref,
  ):
    for f in range(22):
      angle = 0.0 if f < 16 else 0.15 * (f - 15)
      eye = (1.8 * float(np.sin(angle)), -1.8 * float(np.cos(angle)), 0.9)
      p = _look_at(eye, (0.0, 0.0, 0.3)).reshape(1, 1, 7)
      r_tsr.camera_pose.assign(p)
      r_ref.camera_pose.assign(p)
      r_tsr.render()
      r_ref.render()
      wp.synchronize()
    assert r_tsr.outputs.rgb is not None and r_ref.outputs.rgb is not None
    got = r_tsr.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float32)
    ref = r_ref.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float32)
    motion_mae = float(np.mean(np.abs(got - ref)))
    assert motion_mae < 8.0, f"Analytic TSR 0.5x ghosting under fast camera orbit: MAE={motion_mae:.2f}"


# ---------------------------------------------------------------------------
# 2. equirect_360 (`CameraSpec(rays=...)` / BUNDLE) Contact AO parity
# ---------------------------------------------------------------------------


def test_equirect_360_bundle_camera_contact_ao_accurate_all_around() -> None:
  """`CameraSpec(rays=...)` sets `proxies.is_bundle == 1` (bypassing `fast_pinhole`), leaves
  dynamic box faces unoccluded (no phantom pinhole shadow), and produces accurate Contact AO at
  0 deg, +/-95 deg off-axis, and 180 deg rear in both full-res and half-res TAA modes."""
  r_cam = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
  q = quat_from_matrix(r_cam)
  pose = np.array([[[0.0, 0.0, 0.5, q[0], q[1], q[2], q[3]]]], dtype=np.float32)

  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.65, 0.65, 0.65), specular_weight=0.0, specular_roughness=1.0))
  box_m = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(6.0, 6.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_m)
  ang = float(np.radians(95.0))
  b.add_instance("box", size=(0.18, 0.18, 0.18), xform=np.c_[np.eye(3), [0.0, 1.2, 0.18]], material=box_m, path="box_front")
  b.add_instance(
    "box",
    size=(0.18, 0.18, 0.18),
    xform=np.c_[np.eye(3), [1.2 * np.sin(ang), 1.2 * np.cos(ang), 0.18]],
    material=box_m,
    path="box_right95",
  )
  b.add_instance(
    "box",
    size=(0.18, 0.18, 0.18),
    xform=np.c_[np.eye(3), [-1.2 * np.sin(ang), 1.2 * np.cos(ang), 0.18]],
    material=box_m,
    path="box_left95",
  )
  b.add_instance("box", size=(0.18, 0.18, 0.18), xform=np.c_[np.eye(3), [0.0, -1.2, 0.18]], material=box_m, path="box_rear")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  scene = rw.upload(b.build(), device="cpu")

  width, height = 128, 64
  cam = rw.CameraSpec(rays=_make_equirect_rays(width, height))
  dyn_names = ["box_front", "box_right95", "box_left95", "box_rear"]

  def _run(ao: float, taa: bool) -> tuple[np.ndarray, np.ndarray, int]:
    cfg = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "seg"),
      gi=NO_GI,
      aa=rw.settings.AntiAliasing(spp=1, mode="taa" if taa else "none"),
      lighting=rw.settings.Lights(camera_light=False, contact_ao=ao),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(
      scene,
      nworld=1,
      cameras=[cam],
      resolution=(width, height),
      settings=cfg,
      per_world=rw.PerWorld(pose=dyn_names),
    ) as r:
      r.camera_pose.assign(pose)
      r.render()
      wp.synchronize()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      is_bundle = r._proxies.proxies.is_bundle if r._proxies is not None else 0  # noqa: SLF001
      return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float32), r.outputs.seg.numpy()[0, 0].copy(), is_bundle

  u = (np.arange(width) + 0.5) / float(width)
  yaw_deg = (u - 0.5) * 360.0
  front_cols = np.abs(yaw_deg) < 30.0
  side_cols = (np.abs(yaw_deg) > 75.0) & (np.abs(yaw_deg) < 115.0)
  rear_cols = np.abs(yaw_deg) > 155.0

  for taa in (False, True):
    off, seg, _ = _run(0.0, taa)
    on, _, is_bundle = _run(1.0, taa)
    assert is_bundle == 1, f"Bundle camera must set proxies.is_bundle=1 (taa={taa})"
    diff = off - on
    box_mask = seg >= 1
    floor_mask = seg == 0
    if not taa:
      # Full-res Contact AO must never paint phantom pinhole shadow onto dynamic box faces.
      np.testing.assert_array_equal(on[box_mask], off[box_mask])
    front_dark = float(diff[:, front_cols][floor_mask[:, front_cols]].max())
    side_dark = float(diff[:, side_cols][floor_mask[:, side_cols]].max())
    rear_dark = float(diff[:, rear_cols][floor_mask[:, rear_cols]].max())
    assert front_dark >= 10.0, f"Front Contact AO missing (taa={taa}): {front_dark}"
    assert side_dark >= 10.0, f"+/-95 deg Contact AO missing (taa={taa}): {side_dark}"
    assert rear_dark >= 10.0, f"Rear 180 deg Contact AO missing (taa={taa}): {rear_dark}"

  # Sanity check: regular pinhole camera keeps `is_bundle == 0`.
  cfg_pin = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=NO_GI,
    lighting=rw.settings.Lights(camera_light=False, contact_ao=1.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(32, 32),
    settings=cfg_pin,
    per_world=rw.PerWorld(pose=["box_front"]),
  ) as r_pin:
    r_pin.camera_pose.assign(pose)
    r_pin.render()
    wp.synchronize()
    assert r_pin._proxies is not None and r_pin._proxies.proxies.is_bundle == 0  # noqa: SLF001


# ---------------------------------------------------------------------------
# 3. `reflections.mode="vndf"` post-fade early weight-cutoff gate at r=0.49
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_post_fade_cull(
  roughs: wp.array[float],
  spec_lums: wp.array[float],
  max_r: float,
  fade_r: float,
  min_w: float,
  raw_out: wp.array[float],
  culled_out: wp.array[float],
) -> None:
  i = wp.tid()
  r = roughs[i]
  span = max_r - fade_r
  lin = wp.clamp((max_r - r) / span, 0.0, 1.0)
  w = refl_fade.smooth_reflection_weight(lin, r, max_r, fade_r, 1.0)
  raw_out[i] = w
  culled_out[i] = refl_fade.cull_low_weight(w, spec_lums[i], min_w)


def test_vndf_reflection_cull_low_weight_at_r049_and_smooth_falloff() -> None:
  """`cull_low_weight` smoothly ramps near-zero post-fade reflection weights to exact `0.0` at
  `r = 0.49` (`smoothstep(0.04) = 0.00467 < MIN_TRACE_WEIGHT = 0.005`) while staying C1-smooth
  across the `[0.45, 0.50]` tail and matching `reflections=False` bit-exact in end-to-end VNDF."""
  dev = wp.get_device("cpu")
  roughs = np.linspace(0.45, 0.50, 501, dtype=np.float32)
  # Include energy-compensated metal (`spec_lum = 1.15 > 1.0`) to confirm `w <= cutoff` still culls.
  spec_lums = np.full(len(roughs), 1.15, dtype=np.float32)
  raw_w = wp.zeros(len(roughs), dtype=float, device=dev)
  culled_w = wp.zeros(len(roughs), dtype=float, device=dev)
  wp.launch(
    _eval_post_fade_cull,
    dim=len(roughs),
    inputs=[
      wp.array(roughs, dtype=float, device=dev),
      wp.array(spec_lums, dtype=float, device=dev),
      0.5,
      0.25,
      refl_fade.MIN_TRACE_WEIGHT,
    ],
    outputs=[raw_w, culled_w],
    device=dev,
  )
  rv = raw_w.numpy()
  cv = culled_w.numpy()
  idx_49 = int(np.argmin(np.abs(roughs - 0.49)))
  idx_45 = int(np.argmin(np.abs(roughs - 0.45)))
  # Raw smoothstep at r=0.49 is ~0.00467 (< 0.005), which previously escaped culling in VNDF.
  assert 0.004 < rv[idx_49] < 0.005
  assert cv[idx_49] == 0.0, f"Expected exact cull at r=0.49, got {cv[idx_49]}"
  # Lower roughness (r=0.45) is completely unchanged.
  np.testing.assert_allclose(cv[idx_45], rv[idx_45], atol=1e-6)
  # Monotonic non-increasing & smooth (tiny step-to-step delta across 1e-4 roughness steps).
  assert np.all(np.diff(cv) <= 1e-6)
  assert float(np.max(np.abs(np.diff(cv)))) < 0.002

  # End-to-end VNDF render on a metallic floor under a bright green emissive panel:
  # r=0.45 reflects the panel, r=0.49 culls identically to reflections=False (zero traced ray).
  def _render_vndf(roughness: float, *, enabled: bool) -> np.ndarray:
    b = rw.SceneBuilder()
    floor = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), base_metalness=1.0, specular_roughness=roughness))
    glow = b.add_material(
      rw.Material(base_color=(0.0, 1.0, 0.0), specular_roughness=1.0, emission_luminance=100.0, emission_color=(0, 1, 0))
    )
    b.add_instance("plane", size=(10.0, 10.0, 0.0), material=floor)
    b.add_instance("box", size=(2.0, 2.0, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]], material=glow)
    cfg = rw.RenderSettings(
      gi=NO_GI,
      outputs=rw.Outputs.of("hdr"),
      reflections=rw.settings.Reflections(enabled=enabled, mode="vndf", max_roughness=0.5),
      lighting=rw.settings.Lights(emissive_lights=False),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(rw.upload(b.build(), "cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=20.0)], resolution=(8, 8), settings=cfg) as r:
      r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render()
      wp.synchronize()
      assert r.outputs.hdr is not None
      return r.outputs.hdr.numpy()[0, 0, 4, 4].copy()

  hdr_45_on = _render_vndf(0.45, enabled=True)
  hdr_45_off = _render_vndf(0.45, enabled=False)
  assert float(hdr_45_on[1]) > float(hdr_45_off[1]) + 0.5, f"r=0.45 VNDF should still reflect panel: {hdr_45_on} vs {hdr_45_off}"

  hdr_49_on = _render_vndf(0.49, enabled=True)
  hdr_49_off = _render_vndf(0.49, enabled=False)
  np.testing.assert_array_equal(hdr_49_on, hdr_49_off)
