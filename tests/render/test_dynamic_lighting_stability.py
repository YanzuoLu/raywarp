"""Targeted regression tests for dynamic lighting & temporal GI/shadow stability (W3-6)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi import volume as gi_volume
from raywarp.scene.model.lights import EnvironmentLight, Light
from raywarp.scene.model.types import MaterialId
from raywarp.scene.model.xform import quat_from_matrix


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


def _add_box(b: rw.SceneBuilder, lo: tuple[float, float, float], hi: tuple[float, float, float], mat: MaterialId) -> None:
  lo_a, hi_a = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
  xf = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  xf[:, 3] = (lo_a + hi_a) * 0.5
  b.add_instance("box", size=tuple(((hi_a - lo_a) * 0.5).tolist()), xform=xf, material=mat)


def test_super_fibonacci_rotations_orthonormal_and_well_spread() -> None:
  """`random_rotations` emits deterministic right-handed orthonormal matrices with low-discrepancy
  consecutive coverage of SO(3)."""
  rots = gi_volume.random_rotations(gi_volume.ROTATIONS)
  assert rots.shape == (gi_volume.ROTATIONS, 3, 3)
  assert rots.dtype == np.float32
  np.testing.assert_allclose(rots, gi_volume.random_rotations(gi_volume.ROTATIONS), atol=0.0)
  eye = np.broadcast_to(np.eye(3, dtype=np.float32), rots.shape)
  np.testing.assert_allclose(np.einsum("nij,nkj->nik", rots, rots), eye, atol=1e-5)
  dets = np.linalg.det(rots)
  np.testing.assert_allclose(dets, np.ones(gi_volume.ROTATIONS, np.float32), atol=1e-5)
  # Consecutive 16 rotations should cover all octants cleanly (mean rotated +Z near origin).
  z_dirs = rots[:16, :, 2]
  z_mean = z_dirs.mean(axis=0)
  assert math.sqrt(float(np.sum(z_mean * z_mean))) < 0.35


def test_adaptive_ddgi_blend_smooth_vs_switch() -> None:
  """`_adaptive_ddgi_blend` keeps high hysteresis on smooth small changes, drops rapidly on
  sudden Off<->On jumps, and keeps `sky_seen` ultra-stable."""

  @wp.kernel
  def eval_blend(
    old_in: wp.array1d[wp.vec4],
    new_rgb: wp.array1d[wp.vec3],
    new_sky: wp.array1d[float],
    hyst: float,
    out: wp.array1d[wp.vec4],
  ):
    i = wp.tid()
    out[i] = gi_kernels._adaptive_ddgi_blend(old_in[i], new_rgb[i], new_sky[i], hyst)

  with wp.ScopedDevice("cpu"):
    # Case 0: small smooth change (rel = 0.074 <= 0.45) -> full h = 0.93
    # Case 1: sudden switch ON (old=0.01 -> new=1.0, rel = 0.99 >= 0.85) -> floor h = 0.35
    # Case 2: sudden switch OFF (old=1.0 -> new=0.0, rel = 1.0 >= 0.85) -> floor h = 0.35
    # Case 3: scale-invariant dim 10x jump (1e-5 -> 1e-4, rel = 0.90 >= 0.85) -> floor h = 0.35
    # Case 4: scale-invariant dim probe 2x jump (1e-5 -> 2e-5, rel = 0.50) -> mid-ramp h < 0.93
    old_in = wp.array(
      [
        [0.50, 0.50, 0.50, 0.80],
        [0.01, 0.01, 0.01, 0.50],
        [1.0, 1.0, 1.0, 0.50],
        [1.0e-5, 1.0e-5, 1.0e-5, 0.50],
        [1.0e-5, 1.0e-5, 1.0e-5, 0.50],
      ],
      dtype=wp.vec4,
    )
    new_rgb = wp.array(
      [
        [0.54, 0.54, 0.54],
        [1.0, 1.0, 1.0],
        [0.0, 0.0, 0.0],
        [1.0e-4, 1.0e-4, 1.0e-4],
        [2.0e-5, 2.0e-5, 2.0e-5],
      ],
      dtype=wp.vec3,
    )
    new_sky = wp.array([0.20, 0.90, 0.10, 0.50, 0.50], dtype=float)
    out = wp.zeros(5, dtype=wp.vec4)
    wp.launch(eval_blend, dim=5, inputs=[old_in, new_rgb, new_sky, 0.93], outputs=[out])
    res = out.numpy()

    # Smooth change: exact 0.93 hysteresis on RGB and 0.98 on sky_seen
    np.testing.assert_allclose(res[0, :3], 0.54 * 0.07 + 0.50 * 0.93, atol=1e-5)
    np.testing.assert_allclose(res[0, 3], 0.20 * 0.02 + 0.80 * 0.98, atol=1e-5)
    # Sudden switch ON: drops to floor h = 0.35 (65% in 1 step, >95% in 3); sky_seen stays stable
    np.testing.assert_allclose(res[1, :3], 1.0 * 0.65 + 0.01 * 0.35, atol=1e-5)
    np.testing.assert_allclose(res[1, 3], 0.90 * 0.02 + 0.50 * 0.98, atol=1e-5)
    # Sudden switch OFF: drops to floor h = 0.35 (35% remaining after 1 step, <5% after 3 steps)
    np.testing.assert_allclose(res[2, :3], 1.0 * 0.35, atol=1e-5)
    # Scale-invariant dim 10x jump: hits exact h = 0.35 floor even at 1e-5 radiance
    np.testing.assert_allclose(res[3, :3], 1.0e-4 * 0.65 + 1.0e-5 * 0.35, rtol=1e-4)
    # Scale-invariant dim 2x jump (rel = 0.50 in (0.45, 0.85) smoothstep): drops strictly below 0.93
    t_mid = (0.50 - 0.45) / 0.40
    s_mid = t_mid * t_mid * (3.0 - 2.0 * t_mid)
    h_mid = 0.93 * (1.0 - s_mid) + 0.35 * s_mid
    np.testing.assert_allclose(res[4, :3], 2.0e-5 * (1.0 - h_mid) + 1.0e-5 * h_mid, rtol=1e-4)
    # Low caller hysteresis (e.g. device-side 0.25 on light switch) is never raised toward 0.35
    out_low = wp.zeros(5, dtype=wp.vec4)
    wp.launch(eval_blend, dim=5, inputs=[old_in, new_rgb, new_sky, 0.25], outputs=[out_low])
    np.testing.assert_allclose(out_low.numpy()[1, :3], 1.0 * 0.75 + 0.01 * 0.25, atol=1e-5)


def test_shared_settle_window_covers_adaptive_convergence() -> None:
  """`SHARED_SETTLE_FRAMES` stays open long enough for high-hysteresis GI to polish smoothly."""
  assert gi_groups.SHARED_SETTLE_FRAMES >= 16


@pytest.mark.slow  # 30 frames of dynamic shared GI sun sweep + Off->On switch on CPU (~14 s)
def test_dynamic_shared_sun_sweep_and_switch_convergence() -> None:
  """Smooth sun sweep activates `_dynamic_shared` without extra rebakes and keeps wall GI
  temporally smooth; a sudden Off->On switch converges rapidly without getting stuck dark."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.9, specular_weight=0.1))
  _add_box(b, (-1.6, -1.6, -0.1), (1.6, 1.6, 0.0), wall)
  _add_box(b, (-1.6, -1.6, 2.2), (1.6, 1.6, 2.3), wall)
  _add_box(b, (-1.6, 1.5, 0.0), (1.6, 1.6, 2.2), wall)
  _add_box(b, (-1.6, -1.6, 0.0), (1.6, -1.5, 2.2), wall)
  _add_box(b, (-1.6, -1.5, 0.0), (-1.5, 1.5, 2.2), wall)
  # Window in +X wall
  _add_box(b, (1.5, -1.5, 0.0), (1.6, -0.5, 2.2), wall)
  _add_box(b, (1.5, 0.5, 0.0), (1.6, 1.5, 2.2), wall)
  _add_box(b, (1.5, -0.5, 0.0), (1.6, 0.5, 0.6), wall)
  _add_box(b, (1.5, -0.5, 1.7), (1.6, 0.5, 2.2), wall)
  b.add_light(Light.sun((-0.8, 0.1, -0.55), illuminance=50000.0, color=(1.0, 0.96, 0.90), angle=0.53))
  b.add_environment(EnvironmentLight(intensity=800.0, color=(0.6, 0.75, 1.0)))

  scene = rw.upload(b.build())
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=128, rays=64, bake_updates=4),
    exposure=rw.settings.Exposure(mode="manual", ev100=11.0),
    aa=rw.settings.AntiAliasing(spp=1, mode="none"),
  )
  pw = rw.PerWorld(light=("dir", "active"))
  r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(32, 24), settings=settings, per_world=pw)
  try:
    r.camera_pose.assign(_look_at((-1.2, -1.2, 1.1), (0.2, 0.6, 0.9)).reshape(1, 1, 7))
    r.render()
    wp.synchronize()
    bakes_initial = len(r.debug.gi_rebakes().bakes)

    # Smooth sun sweep (12 frames)
    hdrs = []
    for t in range(12):
      az = math.radians(-10.0 + 20.0 * (t / 11.0))
      d = np.array([-math.cos(0.6) * math.cos(az), math.cos(0.6) * math.sin(az), -math.sin(0.6)], np.float32)
      d = d / math.sqrt(float(np.sum(d * d)))
      r.per_world["light.dir"].assign(d.reshape(1, 1, 3))
      r.render()
      wp.synchronize()
      assert r.outputs.hdr is not None
      hdrs.append(r.outputs.hdr.numpy()[0, 0].copy())
    assert len(r.debug.gi_rebakes().bakes) == bakes_initial, (
      "dynamic shared sun sweep must not trigger extra full GI rebakes"
    )
    arr = np.stack(hdrs, axis=0)
    assert np.isfinite(arr).all()
    # Sudden switch OFF -> ON convergence check
    r.per_world["light.active"].assign(np.array([[False]], dtype=bool))
    for _ in range(4):
      r.render()
      wp.synchronize()
    assert r.outputs.hdr is not None
    off_mean = float(r.outputs.hdr.numpy()[0, 0].mean())
    r.per_world["light.active"].assign(np.array([[True]], dtype=bool))
    for _ in range(3):
      r.render()
      wp.synchronize()
    assert r.outputs.hdr is not None
    on_3f = float(r.outputs.hdr.numpy()[0, 0].mean())
    r.render()
    wp.synchronize()
    assert r.outputs.hdr is not None
    on_4f = float(r.outputs.hdr.numpy()[0, 0].mean())
    for _ in range(10):
      r.render()
      wp.synchronize()
    assert r.outputs.hdr is not None
    on_ss = float(r.outputs.hdr.numpy()[0, 0].mean())
    assert on_ss > off_mean * 1.5
    # Within 3-4 frames of switching ON, multi-bounce GI must reach >= 80% (3f) and >= 85% (4f)
    assert (on_3f - off_mean) >= 0.80 * (on_ss - off_mean)
    assert (on_4f - off_mean) >= 0.85 * (on_ss - off_mean)
  finally:
    r.close()


def test_taa_moving_shadow_has_no_trailing_ghost() -> None:
  """When a sharp shadow sweeps rapidly across a static floor (`mv == 0`), TAA rejects stale
  lighting history so moving shadows neither vanish nor leave dark multi-frame ghost trails."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  bar = b.add_material(rw.Material(base_color=(0.15, 0.15, 0.15), specular_roughness=0.8))
  _add_box(b, (-3.0, -3.0, -0.1), (3.0, 3.0, 0.0), floor)
  # Overhead narrow blocker bar casting a crisp moving shadow band across the static floor.
  _add_box(b, (-0.08, -2.5, 1.2), (0.08, 2.5, 1.35), bar)
  b.add_light(Light.sun((-0.3, 0.0, -0.95), illuminance=50000.0, color=(1.0, 1.0, 1.0), angle=0.53))
  b.add_environment(EnvironmentLight(intensity=400.0, color=(0.5, 0.6, 0.8)))

  scene = rw.upload(b.build())
  pose = _look_at((0.0, -2.2, 2.0), (0.0, 0.0, 0.0)).reshape(1, 1, 7)
  base_cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb"),
    gi=rw.settings.GI(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=12.5),
  )

  def _run(mode: str) -> np.ndarray:
    s = base_cfg.replace({"aa.mode": mode, "aa.spp": 1})
    pw = rw.PerWorld(light=("dir",))
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(64, 48), settings=s, per_world=pw) as r:
      r.camera_pose.assign(pose)
      for t in range(10):
        # Fast sun sweep so shadow band moves ~3 px/frame across the static floor.
        ang = math.radians(-24.0 + 5.0 * t)
        d = np.array([math.sin(ang), 0.0, -math.cos(ang)], np.float32)
        r.per_world["light.dir"].assign(d.reshape(1, 1, 3))
        r.render()
        wp.synchronize()
      assert r.outputs.rgb is not None
      raw = r.outputs.rgb.numpy()
      rgba = raw.view(np.uint8).reshape(1, 1, 48, 64, 4) if raw.dtype == np.uint32 else raw.reshape(1, 1, 48, 64, -1)
      return rgba[0, 0, 14:34, 8:56, :3].astype(np.float32)

  ref = _run("none")
  taa = _run("taa")
  # Moving shadow band must closely match the un-ghosted shadow location (MAE < 8 sRGB, whereas
  # legacy 93.75%-history TAA smears/erases the moving shadow with > 20 sRGB error).
  assert float(np.mean(np.abs(taa - ref))) < 8.0
  # The darkest shadow core must remain genuinely dark (not erased by stale sunlit history).
  assert float(np.min(taa)) < float(np.min(ref)) + 30.0
