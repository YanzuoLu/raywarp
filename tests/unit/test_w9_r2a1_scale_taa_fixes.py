"""Regression tests for W9 R2-A1 scale-invariance (1e-4 m -> 1e4 m) & static slanted-wall TAA fixes.

Covers all 5 root-caused defects from the R2-A1 Scale & Optics Torture Report:
1. Static slanted-wall false `FlowStatus.OCCLUDED` under TAA Halton jitter (`temporal/state.py`).
2. `S = 1e4 m` dynamic object culling (`accel/reach.py`) + ghost Contact AO (`ao/contact.py`).
3. `S = 1e4 m` GI probe volume collapse from hardcoded `UNBOUNDED_EXTENT_M` (`gi/volume.py`).
4. `S = 1e-4 m` LTC area-light radius clamp (`lights/pack.py`, `area.py`, `gi/basis.py`).
5. `S <= 0.01 m` punctual light `falloff_floor` inflation (`abi/rays.py`, `lights/punctual.py`).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import rays as abi_rays
from raywarp.core.kernels.abi.output_layout import FlowStatus
from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.shade.gi import basis as gi_basis
from raywarp.core.shade.gi import volume as gi_volume
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import pack as light_pack
from raywarp.core.shade.lights import punctual
from raywarp.core.trace.accel import reach
from raywarp.core.trace.rays import camera as cam_rays


def _xform(pos: tuple[float, float, float], rot: np.ndarray | None = None) -> np.ndarray:
  """3x4 rigid transform matrix `[R | t]`."""
  r = np.eye(3, dtype=np.float32) if rot is None else np.asarray(rot, dtype=np.float32)
  t = np.asarray(pos, dtype=np.float32).reshape(3, 1)
  return np.hstack([r, t])


def _look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """3x4 OpenGL camera transform looking from `eye` toward `target` (+Z up)."""
  e = np.asarray(eye, dtype=np.float64)
  fwd = np.asarray(target, dtype=np.float64) - e
  fwd = fwd / math.sqrt(float(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]))
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd]).astype(np.float32)
  return np.hstack([rot, e.astype(np.float32).reshape(3, 1)])


# -------------------------------------------------------------------------------------------------
# 1. Static slanted-wall TAA FlowStatus.OCCLUDED + genuine moving disocclusion
# -------------------------------------------------------------------------------------------------


@wp.kernel
def _eval_taa_occluded_grid(
  tmp: temporal_state.Temporal,
  lens: Lens,
  width: int,
  height: int,
  cur_z: wp.array2d[float],
  out_occ: wp.array2d[int],
):
  """Evaluates `temporal_state.occluded` for each pixel with `mv=(0, 0)` under TAA jitter."""
  y, x = wp.tid()
  pix = cam_rays.Pixel()
  pix.camid = 0
  pix.width = width
  pix.height = height
  pix.px = x
  pix.py = y
  pix.lens = lens
  pix.jitter = tmp.jitter[0]
  out_occ[y, x] = int(temporal_state.occluded(tmp, pix, 0, 0, wp.vec2(0.0, 0.0), cur_z[y, x]))


def test_taa_slanted_plane_has_zero_false_occluded_across_all_halton_frames() -> None:
  """A steeply slanted static plane (`1/z = a*u + b*v + c`) under 16-tap Halton TAA jitter must
  yield 0% false `OCCLUDED` across all 16 frame transitions (including image borders), while a
  real nearer occluder covering the previous neighborhood still flags `OCCLUDED`."""
  dev = wp.get_device("cpu")
  w, h = 32, 32
  lens = Lens()
  lens.adr = 0
  # Steeply slanted plane in screen space: depth spans ~1.2 m to ~12 m across 32 px (~80 deg slant).
  a, b, c = 0.015, 0.010, 0.08
  xs = np.arange(w).astype(np.float64)[None, :] + 0.5
  ys = np.arange(h).astype(np.float64)[:, None] + 0.5

  # Read Halton offsets matching state.py.
  hx = np.array(
    [
      0.0, -0.25, 0.25, -0.375, 0.125, -0.125, 0.375, -0.4375,
      0.0625, -0.1875, 0.3125, -0.3125, 0.1875, -0.0625, 0.4375, -0.46875,
    ],
    dtype=np.float32,
  )
  hy = np.array(
    [
      1 / 3 - 0.5, 2 / 3 - 0.5, 1 / 9 - 0.5, 4 / 9 - 0.5,
      7 / 9 - 0.5, 2 / 9 - 0.5, 5 / 9 - 0.5, 8 / 9 - 0.5,
      1 / 27 - 0.5, 10 / 27 - 0.5, 19 / 27 - 0.5, 4 / 27 - 0.5,
      13 / 27 - 0.5, 22 / 27 - 0.5, 7 / 27 - 0.5, 16 / 27 - 0.5,
    ],
    dtype=np.float32,
  )

  out_occ = wp.zeros((h, w), dtype=int, device=dev)
  for f in range(1, 17):
    jprev = (float(hx[(f - 1) & 15]), float(hy[(f - 1) & 15]))
    jcur = (float(hx[f & 15]), float(hy[f & 15]))
    z_prev = (1.0 / (a * (xs + jprev[0]) + b * (ys + jprev[1]) + c)).astype(np.float16)
    z_cur = (1.0 / (a * (xs + jcur[0]) + b * (ys + jcur[1]) + c)).astype(np.float32)

    gz = np.zeros((1, 2, w * h), dtype=np.float16)
    gz[0, 0] = z_prev.ravel()
    tmp = temporal_state.Temporal()
    tmp.gz = wp.array(gz, dtype=wp.float16, device=dev)
    tmp.frame = wp.array([f], dtype=int, device=dev)
    tmp.jitter = wp.array([wp.vec2(jcur[0], jcur[1])], dtype=wp.vec2, device=dev)
    tmp.flags = temporal_state.TEMPORAL_TAA

    wp.launch(
      _eval_taa_occluded_grid,
      dim=(h, w),
      inputs=[tmp, lens, w, h, wp.array(z_cur, dtype=float, device=dev)],
      outputs=[out_occ],
      device=dev,
    )
    assert int(out_occ.numpy().sum()) == 0, f"frame {f}: false OCCLUDED count = {int(out_occ.numpy().sum())}"

  # Now place a real foreground occluder at z=0.5 m in the previous frame over [8:24, 8:24]:
  # interior pixels [10:22, 10:22] must be flagged OCCLUDED (100% real disocclusion preserved).
  gz_occ = np.full((1, 2, w * h), 0.5, dtype=np.float16)
  tmp = temporal_state.Temporal()
  tmp.gz = wp.array(gz_occ, dtype=wp.float16, device=dev)
  tmp.frame = wp.array([2], dtype=int, device=dev)
  tmp.jitter = wp.array([wp.vec2(float(hx[2]), float(hy[2]))], dtype=wp.vec2, device=dev)
  tmp.flags = temporal_state.TEMPORAL_TAA
  z_far = np.full((h, w), 5.0, dtype=np.float32)
  wp.launch(
    _eval_taa_occluded_grid,
    dim=(h, w),
    inputs=[tmp, lens, w, h, wp.array(z_far, dtype=float, device=dev)],
    outputs=[out_occ],
    device=dev,
  )
  assert (out_occ.numpy() == 1).all()


def test_taa_slanted_cornell_room_static_zero_false_occluded_and_moving_disocclusion() -> None:
  """End-to-end render of a room with slanted side walls, floor, ceiling, and a moving foreground
  box under `aa.mode="taa"`: static frames produce < 1% false `FlowStatus.OCCLUDED`, while sliding
  the foreground box triggers `FlowStatus.OCCLUDED` on the newly uncovered wall/floor pixels."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.9))
  box_m = b.add_material(rw.Material(base_color=(0.2, 0.4, 0.9), specular_roughness=0.6))
  # Enclosed Cornell box (slanted perspective side walls, floor, ceiling).
  b.add_instance("box", size=(1.2, 2.5, 0.05), material=wall, xform=_xform((0.0, 0.0, -0.05)), path="floor")
  b.add_instance("box", size=(1.2, 2.5, 0.05), material=wall, xform=_xform((0.0, 0.0, 2.05)), path="ceil")
  b.add_instance("box", size=(0.05, 2.5, 1.0), material=wall, xform=_xform((-1.25, 0.0, 1.0)), path="left")
  b.add_instance("box", size=(0.05, 2.5, 1.0), material=wall, xform=_xform((1.25, 0.0, 1.0)), path="right")
  b.add_instance("box", size=(1.2, 0.05, 1.0), material=wall, xform=_xform((0.0, 2.55, 1.0)), path="back")
  mover = b.add_instance("box", size=(0.35, 0.2, 0.35), material=box_m, xform=_xform((-0.4, 0.2, 0.4)), path="mover")
  b.add_light(rw.Light.point((0.0, 0.0, 1.8), intensity=5.0))
  b.add_camera("cam", rw.scene.Camera(xform=_look_at((0.0, -2.0, 1.0), (0.0, 1.0, 1.0)), focal_length=16.0))

  scene = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    aa=rw.settings.AntiAliasing(mode="taa"),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      seg=rw.settings.IdOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    scene, nworld=1, cameras=["cam"], resolution=(64, 64), settings=settings, per_world=rw.PerWorld(pose=["mover"])
  ) as r:
    # Frame 0: cold history -> all UNKNOWN.
    r.render()
    st0 = r.outputs.flow_status
    assert st0 is not None
    assert (st0.numpy() == int(FlowStatus.UNKNOWN)).all()

    # Frames 1-3: completely static -> false OCCLUDED must stay < 1% (was ~30% before fix).
    for frame_idx in range(1, 4):
      r.render()
      st = st0.numpy()[0, 0]
      occ_frac = float((st == int(FlowStatus.OCCLUDED)).mean())
      assert occ_frac < 0.01, f"static TAA frame {frame_idx} false OCCLUDED = {occ_frac:.3%}"

    seg_before = r.outputs.seg.numpy()[0, 0].copy() if r.outputs.seg is not None else np.zeros((64, 64), np.int32)
    # Frame 4: slide the dynamic box +0.8 m along +X to uncover the back wall / floor behind it.
    mover_pos = r.per_world.columns("instance.pos", "mover")
    pos = mover_pos.numpy()
    pos[0, 0, 0] += 0.8
    mover_pos.assign(pos)
    r.render()
    seg_after = r.outputs.seg.numpy()[0, 0] if r.outputs.seg is not None else np.zeros((64, 64), np.int32)
    st_moved = st0.numpy()[0, 0]
    uncovered = (seg_before == int(mover)) & (seg_after != int(mover))
    assert int(uncovered.sum()) > 20
    # Interior of newly uncovered static background must report FlowStatus.OCCLUDED.
    uncovered_occ_ratio = float((st_moved[uncovered] == int(FlowStatus.OCCLUDED)).mean())
    assert uncovered_occ_ratio > 0.7, f"expected disocclusion on uncovered pixels, got {uncovered_occ_ratio:.2%}"


# -------------------------------------------------------------------------------------------------
# 2. S = 1e4 m dynamic object visibility + Contact AO respects reach.drawn()
# -------------------------------------------------------------------------------------------------


def test_reach_scene_limits_preserves_metre_defaults_and_scales_km_scenes() -> None:
  """Metre-scale scenes keep exact `(NEAR_RADIUS, CELL_LIMIT, MEDIAN_RESOLUTION)`, while `S = 1e4 m`
  scenes widen reach & cell limits proportionally so km-separated actors stay visible."""
  # Normal 1 m scene: exact defaults.
  lim_1m = reach.scene_limits(
    np.array([0.5, 0.5], np.float32),
    np.array([[-0.4, 0.0, 0.3], [0.4, 0.0, 0.3]], np.float32),
    np.array([int(ShapeType.BOX), int(ShapeType.BOX)], np.int32),
  )
  assert float(lim_1m[0]) == pytest.approx(reach.NEAR_RADIUS)
  assert float(lim_1m[1]) == pytest.approx(reach.CELL_LIMIT)
  assert float(lim_1m[2]) == pytest.approx(reach.MEDIAN_RESOLUTION)

  # S = 1e4 m Cornell box (50 km span): near_radius >= 200 km, cell_limit >= 20,000 km.
  lim_km = reach.scene_limits(
    np.array([2.5e4, 1.5e3, 1.5e3], np.float32),
    np.array([[0.0, 0.0, 0.0], [-3800.0, 0.0, 1500.0], [4000.0, 0.0, 1500.0]], np.float32),
    np.array([int(ShapeType.BOX), int(ShapeType.BOX), int(ShapeType.SPHERE)], np.int32),
  )
  assert float(lim_km[0]) > 5.0e4
  assert float(lim_km[1]) >= 100.0 * float(lim_km[0])
  assert float(lim_km[2]) >= reach.MEDIAN_RESOLUTION


def test_scale_1e4_keeps_both_dynamic_objects_visible() -> None:
  """At `S = 1e4 m`, two dynamic `PerWorld.pose` actors separated by `7800 m` (> old 1000 m
  `NEAR_RADIUS`) both remain visible in the render instead of the farther one vanishing."""
  s = 1.0e4
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.9))
  cube_m = b.add_material(rw.Material(base_color=(0.2, 0.3, 0.9), specular_roughness=0.5))
  sph_m = b.add_material(rw.Material(base_color=(0.95, 0.45, 0.1), specular_roughness=0.5))
  b.add_instance("box", size=(1.2 * s, 2.5 * s, 0.05 * s), material=floor_m, xform=_xform((0.0, 0.0, -0.05 * s)), path="floor")
  cube = b.add_instance("box", size=(0.18 * s, 0.18 * s, 0.18 * s), material=cube_m, xform=_xform((-0.38 * s, 0.2 * s, 0.18 * s)), path="dyn_cube")
  sph = b.add_instance("sphere", size=(0.20 * s, 0.0, 0.0), material=sph_m, xform=_xform((0.40 * s, 0.2 * s, 0.20 * s)), path="dyn_sphere")
  b.add_light(rw.Light.sun((0.2, 0.3, -0.9), illuminance=3.0))
  b.add_camera("cam", rw.scene.Camera(xform=_look_at((0.0, -2.0 * s, 1.0 * s), (0.0, 0.2 * s, 0.2 * s)), focal_length=16.0, near=0.05 * s, far=20.0 * s))

  gpu = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.5),
    outputs=rw.Outputs.of("rgb", "seg", "depth"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(
    gpu,
    nworld=1,
    cameras=["cam"],
    resolution=(64, 64),
    settings=settings,
    per_world=rw.PerWorld(pose=["dyn_cube", "dyn_sphere"]),
  ) as r:
    r.render()
    assert r.outputs.seg is not None
    seg = r.outputs.seg.numpy()[0, 0]
    assert int((seg == int(cube)).sum()) > 10, "dyn_cube vanished at S=1e4 m"
    assert int((seg == int(sph)).sum()) > 10, "dyn_sphere vanished at S=1e4 m"


def test_contact_ao_skips_reach_culled_instance_no_ghost_shadow() -> None:
  """When a dynamic instance is parked beyond `reach.NEAR_RADIUS` and culled by traversal,
  Contact AO must also skip it (`reach.drawn_in == False`) so it NEVER casts a ghost shadow."""
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=1.0))
  obj_m = b.add_material(rw.Material(base_color=(0.9, 0.3, 0.1), specular_roughness=0.5))
  # Infinite analytic ground plane covers even x = 1500 m.
  b.add_instance("plane", size=(1.0, 1.0, 0.1), material=floor_m, xform=_xform((0.0, 0.0, 0.0)), path="ground")
  # Two dynamic anchor boxes near origin so world reference stays near 0 and near_radius = 1000 m.
  b.add_instance("box", size=(0.2, 0.2, 0.2), material=obj_m, xform=_xform((-0.5, 0.0, 0.2)), path="anchor_a")
  b.add_instance("box", size=(0.2, 0.2, 0.2), material=obj_m, xform=_xform((0.5, 0.0, 0.2)), path="anchor_b")
  # Third dynamic box that will be teleported to x = 1500 m (> 1000 m NEAR_RADIUS).
  parked = b.add_instance("box", size=(0.4, 0.4, 0.4), material=obj_m, xform=_xform((0.0, 0.5, 0.4)), path="parked")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  # Camera aimed straight down at the floor around x = 1500 m (where `parked` gets teleported).
  b.add_camera("far_cam", rw.scene.Camera(xform=_look_at((1500.0, -2.5, 1.5), (1500.0, 0.0, 0.0)), focal_length=18.0))

  gpu = rw.upload(b.build(), device="cpu")
  base_settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False, contact_ao=0.0),
    outputs=rw.Outputs.of("rgb", "seg", "depth"),
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(pose=["anchor_a", "anchor_b", "parked"])

  def _render(ao_strength: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with rw.Renderer(
      gpu,
      nworld=1,
      cameras=["far_cam"],
      resolution=(32, 32),
      settings=base_settings.replace(**{"lighting.contact_ao": ao_strength}),
      per_world=pw,
    ) as r:
      parked_pos = r.per_world.columns("instance.pos", "parked")
      # Park the 3rd dynamic box at (1500, 0, 0.4): > NEAR_RADIUS (1000 m) from origin anchors.
      parked_pos.assign(np.array([[[1500.0, 0.0, 0.4]]], dtype=np.float32))
      r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      half = r._proxies.proxies.half.numpy().copy() if r._proxies is not None else np.zeros((1, 1, 3), np.float32)
      return r.outputs.rgb.numpy()[0, 0].copy(), r.outputs.seg.numpy()[0, 0].copy(), half

  rgb_no_ao, seg_no_ao, _ = _render(0.0)
  rgb_ao, seg_ao, proxy_half = _render(0.95)
  # Culled object must not appear in seg.
  assert not np.any(seg_no_ao == int(parked))
  assert not np.any(seg_ao == int(parked))
  # The culled proxy's gathered half-extent must be zeroed out.
  assert np.all(proxy_half[0, 2] == 0.0), f"expected culled proxy half=0, got {proxy_half[0, 2]}"
  # Zero ghost Contact AO darkening on the floor!
  np.testing.assert_array_equal(rgb_ao, rgb_no_ao)


# -------------------------------------------------------------------------------------------------
# 3. S = 1e4 m GI probe volume scale invariance
# -------------------------------------------------------------------------------------------------


def test_gi_bounded_preserves_1e4_room_walls_while_stripping_outliers_and_ground() -> None:
  """`_bounded()` and `scene_bounds()` keep all 6 room walls at `S = 1e4 m` (24-50 km), matching
  `S = 1.0 m` scaled by `1e4`, while still stripping true skybox outliers (`1e7 m` at `S=1e4`,
  `2e4 m` at `S=1.0`) and infinite flat ground quads."""
  # Cornell box at S = 1.0 m: 6 walls (2.4 x 5.0 x 2.0 m) + 5 interior props (0.3-1.1 m).
  base_lo = np.array(
    [
      [-1.2, -2.5, 0.0],  # floor
      [-1.2, -2.5, 2.0],  # ceiling
      [-1.2, -2.5, 0.0],  # left wall
      [1.2, -2.5, 0.0],   # right wall
      [-1.2, 2.5, 0.0],   # back wall
      [-1.2, -2.5, 0.0],  # front wall
      [-0.7, 0.4, 0.0],   # tall block
      [0.3, 0.6, 0.0],    # pedestal
      [0.3, 0.6, 0.5],    # glass sphere
      [-0.4, -0.2, 0.0],  # metal sphere
      [0.1, -0.3, 0.0],   # small prop
    ],
    dtype=np.float32,
  )
  base_hi = np.array(
    [
      [1.2, 2.5, 0.0],
      [1.2, 2.5, 2.0],
      [-1.2, 2.5, 2.0],
      [1.2, 2.5, 2.0],
      [1.2, 2.5, 2.0],
      [1.2, -2.5, 2.0],
      [-0.1, 1.0, 1.1],
      [0.7, 1.0, 0.5],
      [0.7, 1.0, 0.9],
      [0.0, 0.2, 0.4],
      [0.4, 0.0, 0.3],
    ],
    dtype=np.float32,
  )
  types = np.full(len(base_lo), int(ShapeType.MESH), dtype=np.int32)

  s = 1.0e4
  lo_1, hi_1 = gi_volume.scene_bounds(base_lo, base_hi, types, spacing=0.4, max_probes=1024)
  lo_km, hi_km = gi_volume.scene_bounds(base_lo * s, base_hi * s, types, spacing=0.4 * s, max_probes=1024)
  np.testing.assert_allclose(lo_km, lo_1 * s, rtol=1e-5)
  np.testing.assert_allclose(hi_km, hi_1 * s, rtol=1e-5)

  # Adding a 1e7 m skybox to the S = 1e4 m room must strip ONLY the skybox.
  sky_lo = np.vstack([base_lo * s, np.array([[-5.0e6, -5.0e6, -5.0e6]], np.float32)])
  sky_hi = np.vstack([base_hi * s, np.array([[5.0e6, 5.0e6, 5.0e6]], np.float32)])
  sky_types = np.append(types, int(ShapeType.MESH))
  lo_sky, hi_sky = gi_volume.scene_bounds(sky_lo, sky_hi, sky_types, spacing=0.4 * s, max_probes=1024)
  np.testing.assert_allclose(lo_sky, lo_km, rtol=1e-5)
  np.testing.assert_allclose(hi_sky, hi_km, rtol=1e-5)

  # Normal 1 m scene with a 20 km skybox still strips the skybox cleanly.
  sky_1m_lo = np.vstack([base_lo, np.array([[-1.0e4, -1.0e4, -1.0e4]], np.float32)])
  sky_1m_hi = np.vstack([base_hi, np.array([[1.0e4, 1.0e4, 1.0e4]], np.float32)])
  lo_1_sky, hi_1_sky = gi_volume.scene_bounds(sky_1m_lo, sky_1m_hi, sky_types, spacing=0.4, max_probes=1024)
  np.testing.assert_allclose(lo_1_sky, lo_1, rtol=1e-5)
  np.testing.assert_allclose(hi_1_sky, hi_1, rtol=1e-5)


# -------------------------------------------------------------------------------------------------
# 4. S = 1e-4 m LTC area-light radius preservation
# -------------------------------------------------------------------------------------------------


@wp.kernel
def _eval_pack_and_area(
  radius: float,
  intensity: float,
  out_rad: wp.array1d[wp.vec3],
  out_area_r: wp.array1d[float],
):
  """Evaluates `light_pack.area_radiance` and `area_lights.area_of` for a sphere light."""
  out_rad[0] = light_pack.area_radiance(
    wp.static(area_lights.SHAPE_SPHERE), radius, wp.vec2(0.0, 0.0), wp.vec3(1.0, 1.0, 1.0), intensity
  )
  lit = punctual.Light()
  lit.shape = wp.static(area_lights.SHAPE_SPHERE)
  lit.radius = radius
  lit.radiance = out_rad[0]
  a = area_lights.area_of(lit)
  out_area_r[0] = a.radius


def test_micro_scale_ltc_sphere_light_radius_and_radiance_preserved() -> None:
  """A `1.4e-5 m` micro-scale sphere light preserves its exact radius and surface radiance
  `I / (pi * r^2)` in `pack.area_radiance`, `area.area_of`, and `gi.basis._unit_area_radiance_host`,
  while a degenerate `radius = 0.0` stays finite."""
  dev = wp.get_device("cpu")
  r_micro = 1.4e-5
  intensity = 1.0e-7
  out_rad = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_r = wp.zeros(1, dtype=float, device=dev)
  wp.launch(_eval_pack_and_area, dim=1, inputs=[r_micro, intensity], outputs=[out_rad, out_r], device=dev)

  expected_rad = intensity / (math.pi * r_micro * r_micro)
  assert float(out_r.numpy()[0]) == pytest.approx(r_micro, rel=1e-5)
  assert float(out_rad.numpy()[0, 0]) == pytest.approx(expected_rad, rel=1e-4)

  # Host GI basis helper must stay in exact lockstep with device `pack.area_radiance`.
  host_unit = gi_basis._unit_area_radiance_host(area_lights.SHAPE_SPHERE, r_micro, (0.0, 0.0))  # noqa: SLF001
  assert host_unit[0] == pytest.approx(1.0 / (math.pi * r_micro * r_micro), rel=1e-5)

  # Degenerate zero-radius light stays finite (no div-by-zero / NaN).
  wp.launch(_eval_pack_and_area, dim=1, inputs=[0.0, 1.0], outputs=[out_rad, out_r], device=dev)
  assert np.all(np.isfinite(out_rad.numpy()))
  assert float(out_r.numpy()[0]) == pytest.approx(area_lights.MIN_AREA_RADIUS)


def _micro_ceiling_room(scale: float, *, radius: float) -> rw.Scene:
  """Box room scaled by `scale` with a sphere light `0.18 * scale` below the ceiling."""
  s = scale
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_weight=0.0, specular_roughness=1.0))
  # Ceiling at z = 2.0 * s, floor at z = 0, back wall at y = 2.5 * s.
  b.add_instance("box", size=(1.2 * s, 2.5 * s, 0.05 * s), material=m, xform=_xform((0.0, 0.0, -0.05 * s)), path="floor")
  b.add_instance("box", size=(1.2 * s, 2.5 * s, 0.05 * s), material=m, xform=_xform((0.0, 0.0, 2.05 * s)), path="ceil")
  b.add_instance("box", size=(1.2 * s, 0.05 * s, 1.0 * s), material=m, xform=_xform((0.0, 2.55 * s, 1.0 * s)), path="back")
  b.add_instance("box", size=(0.05 * s, 2.5 * s, 1.0 * s), material=m, xform=_xform((-1.25 * s, 0.0, 1.0 * s)), path="left")
  b.add_instance("box", size=(0.05 * s, 2.5 * s, 1.0 * s), material=m, xform=_xform((1.25 * s, 0.0, 1.0 * s)), path="right")
  # Sphere light 0.18 * s below ceiling (UsdLux sphere `intensity` is surface radiance when
  # radius > 0, and candela when treat_as_point / radius == 0).
  if radius > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=10.0,
        radius=radius * s,
        xform=_xform((0.0, 0.5 * s, 1.82 * s)),
      )
    )
  else:
    b.add_light(rw.Light.point((0.0, 0.5 * s, 1.82 * s), intensity=10.0 * s * s))
  # Camera looking upward toward the ceiling & back wall near the light.
  b.add_camera(
    "cam",
    rw.scene.Camera(
      xform=_look_at((0.0, -1.8 * s, 1.0 * s), (0.0, 0.8 * s, 1.6 * s)),
      focal_length=14.0,
      near=0.05 * s,
      far=20.0 * s,
    ),
  )
  return b.build()


def test_scale_1e4_micro_ltc_ceiling_radiance_matches_1m_reference() -> None:
  """At `S = 1e-4 m`, a `1.4e-5 m` LTC sphere light `1.8e-5 m` below the ceiling must match the
  `S = 1.0 m` reference HDR radiance (mean and peak within 2%) instead of piercing the ceiling."""
  hdrs: dict[float, np.ndarray] = {}
  for s in (1.0, 1.0e-4):
    gpu = rw.upload(_micro_ceiling_room(s, radius=0.14), device="cpu")
    settings = rw.RenderSettings(
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False, area_lights="ltc", contact_ao=0.0),
      outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(32, 32), settings=settings) as r:
      r.render()
      assert r.outputs.hdr is not None
      hdrs[s] = r.outputs.hdr.numpy()[0, 0, ..., :3].copy()

  ref, micro = hdrs[1.0], hdrs[1.0e-4]
  assert np.all(np.isfinite(micro))
  assert abs(float(micro.mean()) - float(ref.mean())) / float(ref.mean()) < 0.02
  assert abs(float(micro.max()) - float(ref.max())) / float(ref.max()) < 0.02


# -------------------------------------------------------------------------------------------------
# 5. S <= 0.01 m punctual light falloff_floor scale invariance
# -------------------------------------------------------------------------------------------------


def test_falloff_floor_for_extent_scales_smoothly_to_micro_and_keeps_1m_exact() -> None:
  """`falloff_floor_for_extent` keeps `1e-4 m^2` exact for `>= 5 m` rooms and scales smoothly as
  `(0.002 * extent)^2` down to `S = 1e-4 m` without jumping to `10%` of extent below `0.1 m`."""
  for s in (1.0, 10.0, 1.0e4):
    assert punctual.falloff_floor_for_extent(5.0 * s) == pytest.approx(punctual.MIN_FALLOFF_DISTANCE**2)
  for s in (0.1, 1.0e-2, 1.0e-3, 1.0e-4):
    d = math.sqrt(punctual.falloff_floor_for_extent(5.0 * s))
    assert d == pytest.approx(0.01 * s, rel=1e-6)
  # Empty / plane-only scene (extent == 0) keeps default.
  assert punctual.falloff_floor_for_extent(0.0) == pytest.approx(punctual.MIN_FALLOFF_DISTANCE**2)

  # `abi_rays.scene_extent` returns exact box span of sized instances.
  ext = abi_rays.scene_extent(
    np.array([1.0e-4, 1.0e-4], np.float32),
    np.array([[-2.0e-4, 0.0, 0.0], [2.0e-4, 0.0, 0.0]], np.float32),
    np.array([int(ShapeType.BOX), int(ShapeType.BOX)], np.int32),
  )
  assert ext == pytest.approx(6.0e-4, rel=1e-5)


@pytest.mark.parametrize("scale", [1.0e-2, 1.0e-3, 1.0e-4])
def test_punctual_micro_scene_direct_radiance_matches_1m_reference(scale: float) -> None:
  """In `FAST` / punctual-light mode (`area_lights="point"`), direct ceiling radiance at
  `S = 1e-2, 1e-3, 1e-4 m` matches `S = 1.0 m` within 1% instead of dropping 7.7x."""
  hdrs: dict[float, np.ndarray] = {}
  for s in (1.0, scale):
    gpu = rw.upload(_micro_ceiling_room(s, radius=0.0), device="cpu")
    settings = rw.RenderSettings(
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False, area_lights="point", contact_ao=0.0),
      outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
      performance=rw.settings.Performance(traversal="software"),
    )
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(32, 32), settings=settings) as r:
      r.render()
      assert r.outputs.hdr is not None
      hdrs[s] = r.outputs.hdr.numpy()[0, 0, ..., :3].copy()

  ref, micro = hdrs[1.0], hdrs[scale]
  assert np.all(np.isfinite(micro))
  rel_mean = abs(float(micro.mean()) - float(ref.mean())) / float(ref.mean())
  rel_max = abs(float(micro.max()) - float(ref.max())) / float(ref.max())
  assert rel_mean < 0.01, f"scale={scale}: rel_mean={rel_mean:.4f}"
  assert rel_max < 0.01, f"scale={scale}: rel_max={rel_max:.4f}"
