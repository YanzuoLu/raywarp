"""Sprint-6D unit tests for Auditor-1 trace/accel/rays/OptiX/wavefront fixes, Sprint-6B hooks,
and Auditor-4 glTF hardening."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from PIL import Image

import raywarp as rw
from raywarp._base.types import ProjectionType
from raywarp.core.kernels import display as display_lib
from raywarp.core.kernels import layer as layer_lib
from raywarp.core.kernels import wf_common
from raywarp.core.kernels.abi import output_layout, structs
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, no_hit
from raywarp.core.trace.accel import instances, nearest, primitives
from raywarp.core.trace.optix import dispatch as wf_dispatch
from raywarp.core.trace.rays import bundle as bundle_lib
from raywarp.core.trace.rays import camera as cam_lib
from raywarp.core.trace.rays import primary as primary_lib
from raywarp.formats.gltf import load as load_gltf
from raywarp.formats.gltf.reader import Gltf

wp.set_module_options({"enable_backward": False})


# ---------------------------------------------------------------------------
# P0-1: Hearn-Baker shifted discriminant on thin capsules/cylinders/ellipsoids at 10-100m
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _k_far_primitives(out: wp.array1d[float]):
  pos = wp.vec3(0.0, 0.0, 0.0)
  mat = wp.identity(n=3, dtype=float)
  size = wp.vec3(0.002, 0.5, 0.002)  # 2mm radius cable/rod
  pnt = wp.vec3(80.0, 0.0, 0.0)
  vec = wp.vec3(-1.0, 0.0, 0.0)
  d_cap, _ = primitives.ray_capsule(pos, mat, size, pnt, vec)
  d_cyl, _ = primitives.ray_cylinder(pos, mat, size, pnt, vec)
  d_ell, _ = primitives.ray_ellipsoid(pos, mat, wp.vec3(0.002, 0.002, 0.5), pnt, vec)
  out[0] = d_cap
  out[1] = d_cyl
  out[2] = d_ell


def test_p0_1_far_thin_primitives_no_float32_cancellation() -> None:
  """Thin 2mm-radius capsule, cylinder, and ellipsoid at 80m must hit accurately without float32
  `b^2 - a*c` catastrophic cancellation."""
  out = wp.zeros(3, dtype=float, device="cpu")
  wp.launch(_k_far_primitives, dim=1, inputs=[], outputs=[out], device="cpu")
  d_cap, d_cyl, d_ell = out.numpy().tolist()
  for name, d in (("capsule", d_cap), ("cylinder", d_cyl), ("ellipsoid", d_ell)):
    assert d > 0.0, f"{name} vanished at 80m (d={d})"
    assert abs(d - (80.0 - 0.002)) < 1.0e-3, f"{name} bad distance: {d}"


# ---------------------------------------------------------------------------
# P0-2 & P0-20: closer() strict max_dist when miss + consistent FLEX_HIT tie-break
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _k_closer_and_plane_tie(out: wp.array1d[int]):
  # 1. max_dist=0 (invalid fisheye/bundle pixel) must reject hit at dist=1e-7.
  best0 = no_hit(0.0)
  cand0 = Hit()
  cand0.instance_id = 3
  cand0.dist = 1.0e-7
  instances.closer(best0, cand0)
  out[0] = best0.instance_id

  # 2. Hit slightly past max_dist=10.0 must be rejected when best is still a miss.
  best1 = no_hit(10.0)
  cand1 = Hit()
  cand1.instance_id = 5
  cand1.dist = 10.0 + 5.0e-6
  instances.closer(best1, cand1)
  out[1] = best1.instance_id

  # 3. FLEX_HIT (-2) ties with plane (instance 0): the plane wins in both selections.
  flex = Hit()
  flex.instance_id = wp.static(FLEX_HIT)
  flex.dist = 5.0
  plane = Hit()
  plane.instance_id = 0
  plane.dist = 5.0
  best2 = flex
  instances.closer(best2, plane)
  out[2] = best2.instance_id
  state = nearest.start_nearest(10.0)
  software = no_hit(10.0)
  nearest.consider_hit(state, software, flex, 10.0)
  nearest.consider_hit(state, software, plane, 10.0)
  out[3] = software.instance_id


def test_p0_2_and_p0_20_closer_strict_max_dist_and_flex_tie_break() -> None:
  """Reject initial hits outside the limit and preserve plane priority over flex in software."""
  out = wp.zeros(4, dtype=int, device="cpu")
  wp.launch(_k_closer_and_plane_tie, dim=1, inputs=[], outputs=[out], device="cpu")
  r = out.numpy().tolist()
  assert r[0] == -1, f"max_dist=0 accepted hit {r[0]}"
  assert r[1] == -1, f"hit past max_dist accepted {r[1]}"
  assert r[2] == 0 and r[3] == 0, f"FLEX_HIT tie mismatch: closer={r[2]}, plane_or_hit={r[3]}"


# ---------------------------------------------------------------------------
# P0-3: Double Sphere 1+xi<=0, F-Theta r_d==0 unit dir, pinhole_project fold check
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _k_camera_guards(out_ok: wp.array1d[int], out_len: wp.array1d[float]):
  pix = cam_lib.Pixel()
  pix.width = 16
  pix.height = 16
  pix.px = 8
  pix.py = 8
  pix.fovy = 90.0
  pix.lens.projection = wp.static(int(ProjectionType.DOUBLE_SPHERE))
  pix.distortion = cam_lib.lens_coefficients(-1.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  _d_ds, ok_ds = cam_lib.double_sphere_frame_ray(pix, 1, 0, 0)
  out_ok[0] = 1 if ok_ds else 0

  # F-theta at exact optical center (r_d == 0) with k[0] = -0.25, k[1] = 1.0 -> theta = 0.25 > 0,
  # yet ftheta_frame_ray must still return a unit vector (length == 1.0).
  pix_ft = cam_lib.Pixel()
  pix_ft.width = 1
  pix_ft.height = 1
  pix_ft.px = 0
  pix_ft.py = 0
  pix_ft.fovy = 90.0
  pix_ft.lens.projection = wp.static(int(ProjectionType.FTHETA))
  pix_ft.distortion = cam_lib.lens_coefficients(-0.25, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  d_ft, ok_ft = cam_lib.ftheta_frame_ray(pix_ft, 1, 0, 0)
  out_ok[1] = 1 if ok_ft else 0
  out_len[0] = wp.length(d_ft)

  # OpenCV rational pinhole_project with negative denominator / fold must set ok=False.
  pix_cv = cam_lib.Pixel()
  pix_cv.width = 16
  pix_cv.height = 16
  pix_cv.fovy = 60.0
  pix_cv.lens.projection = wp.static(int(ProjectionType.PERSPECTIVE))
  pix_cv.lens.znear = 0.01
  # k1 = -2.0 causes radial fold at r = 1.0 (1 + k1*r^2 = -1 < 0).
  pix_cv.distortion = cam_lib.lens_coefficients(-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  win = wp.vec4(-1.0, 1.0, 1.0, -1.0)
  _uv, ok_cv = cam_lib.pinhole_project(pix_cv, win, wp.vec3(1.0, 0.0, -1.0))
  out_ok[2] = 1 if ok_cv else 0


def test_p0_3_camera_model_validity_guards() -> None:
  """Double Sphere rejects `1 + xi <= 0`, F-Theta returns unit length at `r_d == 0`, and
  `pinhole_project` rejects OpenCV rational fold points."""
  out_ok = wp.zeros(3, dtype=int, device="cpu")
  out_len = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(_k_camera_guards, dim=1, inputs=[], outputs=[out_ok, out_len], device="cpu")
  ok = out_ok.numpy().tolist()
  assert ok[0] == 0, "Double Sphere accepted 1 + xi <= 0"
  assert ok[1] == 1 and abs(float(out_len.numpy()[0]) - 1.0) < 1.0e-5, f"F-Theta r_d==0 len={out_len.numpy()[0]}"
  assert ok[2] == 0, "pinhole_project accepted point past OpenCV radial fold"


# ---------------------------------------------------------------------------
# P0-4: Ray bundle jitter, grazing d[2] guard, spherical-lerp normalization, swapped (W, H) ray_res
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _k_bundle_core_test(
  ray_res: wp.array1d[wp.vec2i],
  ray_adr: wp.array1d[wp.int32],
  ray_dir: wp.array1d[wp.vec3],
  ray_org: wp.array1d[wp.vec3],
  out_dirs: wp.array1d[wp.vec3],
):
  # 1. With non-zero jitter at 1:1 resolution, direction must interpolate (differ from unjittered).
  d0, _ = primary_lib._bundle_ray_core(ray_res, ray_adr, ray_dir, ray_org, 0, 0, 0, 2, 2, 0, 0, 1, 0, 0, wp.vec2(0.0, 0.0))
  d1, _ = primary_lib._bundle_ray_core(ray_res, ray_adr, ray_dir, ray_org, 0, 0, 0, 2, 2, 0, 0, 1, 0, 0, wp.vec2(0.4, 0.0))
  out_dirs[0] = d0
  out_dirs[1] = d1


def test_p0_4_ray_bundle_jitter_grazing_and_swapped_res() -> None:
  """Bundle rays apply TAA `jitter`, avoid NaN on grazing `d[2] ~ 0`, normalize unequal-length
  directions in spherical lerp, and update `ray_res` when `(W, H)` are swapped on buffer reuse."""
  # Grazing directions with unequal magnitudes (e.g. length 1 vs 100, d[2] = -1e-7).
  raw_dirs = np.array(
    [
      [1.0, 0.0, -1.0e-7],
      [0.0, 100.0, -1.0e-7],
      [1.0, 0.0, -1.0e-7],
      [0.0, 100.0, -1.0e-7],
    ],
    dtype=np.float32,
  )
  ray_res = wp.array([[2, 2]], dtype=wp.vec2i, device="cpu")
  ray_adr = wp.array([0], dtype=wp.int32, device="cpu")
  ray_dir = wp.array(raw_dirs, dtype=wp.vec3, device="cpu")
  ray_org = wp.zeros(4, dtype=wp.vec3, device="cpu")
  out_dirs = wp.zeros(2, dtype=wp.vec3, device="cpu")
  wp.launch(_k_bundle_core_test, dim=1, inputs=[ray_res, ray_adr, ray_dir, ray_org], outputs=[out_dirs], device="cpu")
  d0, d1 = out_dirs.numpy()
  assert np.all(np.isfinite(d0)) and np.all(np.isfinite(d1))
  assert not np.allclose(d0, d1, atol=1.0e-3), "jitter was ignored by _bundle_ray_core"
  # Spherical normalization at tx=0.4 between (1,0,0) and (0,1,0): y/x ~= 0.4/0.6 = 0.667,
  # NOT ~40x skewed by the raw magnitude 100.
  assert abs((d1[1] / d1[0]) - (0.4 / 0.6)) < 0.05, f"unnormalized spherical lerp: d1={d1}"

  # Swapped (W, H) reuse must update ray_res.
  inv = wp.zeros(1, dtype=wp.int32, device="cpu")
  img_4x2 = np.zeros((2, 4, 2, 3), dtype=np.float32)
  img_4x2[..., 1, 2] = -1.0
  bufs = bundle_lib.load_camera_rays([img_4x2], width=4, height=2, device=wp.get_device("cpu"), invalid=inv)
  assert tuple(bufs[3].numpy()[0].tolist()) == (4, 2)
  img_2x4 = np.zeros((4, 2, 2, 3), dtype=np.float32)
  img_2x4[..., 1, 2] = -1.0
  bufs2 = bundle_lib.load_camera_rays([img_2x4], width=2, height=4, device=wp.get_device("cpu"), invalid=inv, buffers=bufs)
  assert tuple(bufs2[3].numpy()[0].tolist()) == (2, 4), "ray_res stayed stale after swapped (W, H) reuse"


# ---------------------------------------------------------------------------
# P0-5: Float16 finite clamp prevents +inf on bright HDR > 65504
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _k_half_clamp(out: structs.OutputArrays):
  display_lib.store_hdr(out, 0, 0, wp.vec3(1.0e6, -1.0e6, 42.0))
  output_layout.put3(out, True, wp.uint64(0), out.table.albedo16, 0, 0, wp.vec3(2.0e5, -2.0e5, 1.5))
  output_layout.put2(out, True, wp.uint64(0), out.table.uv16, 0, 0, wp.vec2(9.0e4, -9.0e4))


def test_p0_5_half_float_stores_clamp_finite_values() -> None:
  """`store_hdr` and `put2`/`put3` clamp finite values to `[-65504, 65504]` before float16 cast."""
  hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device="cpu")
  alb16 = wp.zeros((1, 1), dtype=wp.vec3h, device="cpu")
  uv16 = wp.zeros((1, 1), dtype=wp.vec2h, device="cpu")
  out = structs.OutputArrays()
  out.bits = output_layout.OUT_HDR
  out.half = output_layout.OUT_HDR
  out.rows = 1
  out.row = 1
  out.table.hdr16 = wp.uint64(hdr16.ptr or 0)
  out.table.albedo16 = wp.uint64(alb16.ptr or 0)
  out.table.uv16 = wp.uint64(uv16.ptr or 0)
  wp.launch(_k_half_clamp, dim=1, inputs=[], outputs=[out], device="cpu")
  h = hdr16.numpy()[0, 0].astype(np.float32)
  a = alb16.numpy()[0, 0].astype(np.float32)
  u = uv16.numpy()[0, 0].astype(np.float32)
  assert np.all(np.isfinite(h)) and h[0] == 65504.0 and h[1] == -65504.0
  assert np.all(np.isfinite(a)) and a[0] == 65504.0 and a[1] == -65504.0
  assert np.all(np.isfinite(u)) and u[0] == 65504.0 and u[1] == -65504.0


# ---------------------------------------------------------------------------
# Part A: Solid glass TIR preservation + no double-tint on exit into air
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _k_glass_tir_and_exit(
  optics: wp.array2d[wp.vec4],
  out_t: wp.array1d[float],
  out_tint: wp.array1d[wp.vec3],
):
  # Glass IOR=1.5, medium slot 0 = instance 0.
  med = layer_lib.MediumStack()
  med.inst0 = 0
  med.ior0 = 1.5
  med.prio0 = 0
  med.inst1 = -1

  # Case 1: TIR exiting glass into air at grazing angle (dot(n, dir) = 0.2 < cos(asin(1/1.5))).
  hit = Hit()
  hit.instance_id = 0
  hit.dist = 1.0
  hit.normal = wp.vec3(0.0, 0.0, 1.0)
  cov = layer_lib.Coverage()
  cov.opacity = 0.0
  cov.reflected = 1.0  # cos_t Fresnel = 1.0 at TIR
  cov.color = wp.vec3(0.5, 0.8, 0.9)
  cov.roughness = 0.0
  d_tir = wp.normalize(wp.vec3(0.98, 0.0, 0.2))
  _sc, nt, ntint, _nd, _ns, _cnt, _nm = wf_common._wf_blend_glass(
    optics, 1.0, wp.vec3(0.5, 0.8, 0.9), cov, d_tir, hit, 0.0, med, 0, -hit.normal
  )
  out_t[0] = nt
  out_tint[0] = ntint

  # Case 2: Normal exit into air (non-TIR): tint must NOT double-multiply by cover.color.
  cov2 = layer_lib.Coverage()
  cov2.opacity = 0.0
  cov2.reflected = 0.04
  cov2.color = wp.vec3(0.5, 0.8, 0.9)
  cov2.roughness = 0.0
  d_exit = wp.vec3(0.0, 0.0, 1.0)
  _sc2, nt2, ntint2, _nd2, _ns2, _cnt2, _nm2 = wf_common._wf_blend_glass(
    optics, 1.0, wp.vec3(0.5, 0.8, 0.9), cov2, d_exit, hit, 0.0, med, 0, -hit.normal
  )
  out_t[1] = nt2
  out_tint[1] = ntint2


def test_part_a_glass_tir_preserves_energy_and_exit_no_double_tint() -> None:
  """`_wf_blend_glass` preserves `(throughput, tint)` on TIR and does not double-multiply `tint`
  by `cover.color` when exiting solid glass into air."""
  # Row 0 (ROW_MEDIUM): (sigma_r, sigma_g, sigma_b, MEDIUM_IOR=1.5).
  opt = np.zeros((1, 2, 4), dtype=np.float32)
  opt[0, 0, 3] = 1.5
  optics = wp.array(opt, dtype=wp.vec4, device="cpu")
  out_t = wp.zeros(2, dtype=float, device="cpu")
  out_tint = wp.zeros(2, dtype=wp.vec3, device="cpu")
  wp.launch(_k_glass_tir_and_exit, dim=1, inputs=[optics], outputs=[out_t, out_tint], device="cpu")
  t_vals = out_t.numpy()
  tints = out_tint.numpy()
  assert abs(float(t_vals[0]) - 1.0) < 1.0e-5, f"TIR destroyed throughput: {t_vals[0]}"
  np.testing.assert_allclose(tints[0], [0.5, 0.8, 0.9], atol=1.0e-5)
  # OpenPBR 1.1 lossless solid exit (`a_avg = 1.0`): multi-bounce internal refl conserves energy.
  assert abs(float(t_vals[1]) - 1.0) < 1.0e-5
  np.testing.assert_allclose(tints[1], [0.5, 0.8, 0.9], atol=1.0e-5)


# ---------------------------------------------------------------------------
# P0-8: tinted_shadows=False produces grayscale shadows in both Wavefront and SW inline fast
# ---------------------------------------------------------------------------


def test_p0_8_tinted_shadows_false_produces_grayscale_shadow() -> None:
  """With `shadows.translucent="clear"` (`tinted_shadows=False`), red-tinted glass casts an
  achromatic (grayscale) shadow on a white floor in both SW inline fast and Wavefront, while
  `shadows.translucent="transmittance"` casts a red-tinted shadow."""
  b2 = rw.SceneBuilder()
  white2 = b2.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), specular_roughness=0.9))
  red_glass2 = b2.add_material(
    rw.Material(
      base_color=(1.0, 0.05, 0.05),
      specular_roughness=0.05,
      geometry_opacity=0.2,
      geometry_thin_walled=True,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b2.add_instance("plane", material=white2, size=(10.0, 10.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  # Place red glass at z=2.0 above origin, camera at z=1.0 looking straight down at shadowed floor.
  b2.add_instance("box", material=red_glass2, size=(2.0, 2.0, 0.02), xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]])
  b2.add_light(
    rw.Light(
      kind=rw.scene.LightKind.DISTANT,
      intensity=5.0,
      color=(1.0, 1.0, 1.0),
      xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]],
    )
  )
  gpu2 = rw.upload(b2.build(), device="cpu")
  for force_wf in (False, True):
    outs: dict[str, np.ndarray] = {}
    for mode in ("clear", "transmittance"):
      cfg = rw.RenderSettings(
        gi=NO_GI,
        environment=rw.settings.Environment(enabled=False),
        shadows=rw.settings.Shadows(enabled=True, translucent=mode),
        reflections=rw.settings.Reflections(enabled=False),
        performance=rw.settings.Performance(traversal="software"),
        outputs=rw.Outputs(
          hdr=rw.settings.FloatOutput(),
          direct=rw.settings.FloatOutput() if force_wf else None,
        ),
      )
      with rw.Renderer(gpu2, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=cfg) as r:
        assert r.context().effective.tinted_shadows is (mode == "transmittance")
        r.camera_pose.assign(np.array([[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32))
        r.render()
        assert r.outputs.hdr is not None
        outs[mode] = r.outputs.hdr.numpy()[0, 0].reshape(8, 8, 3)[4, 4].copy()
    gray = outs["clear"]
    red = outs["transmittance"]
    # Grayscale shadow: R == G == B on white floor; tinted shadow: R >> G, B.
    assert abs(float(gray[0] - gray[1])) < 1.0e-4 and abs(float(gray[0] - gray[2])) < 1.0e-4, (
      f"force_wf={force_wf}: translucent='clear' still tinted shadow: {gray}"
    )
    assert float(red[0]) > 2.0 * float(red[1]), f"force_wf={force_wf}: translucent='transmittance' lost tint: {red}"


# ---------------------------------------------------------------------------
# P0-21 & P1-1: can_use_sw_inline_fast gates + FAST shiny materials perf win
# ---------------------------------------------------------------------------


def test_p0_21_p1_1_sw_inline_fast_dispatch_gates() -> None:
  """`FAST`-preset scenes with shiny/mirror materials qualify for SW inline fast (inverted
  `not r.enabled` fixed), while ray DoF, ray rolling shutter, `shadow_samples > 8`, and
  `light_cap > 8` with `nlight > 8` fall through cleanly."""
  b = rw.SceneBuilder()
  mirror = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), specular_roughness=0.05, base_metalness=1.0))
  b.add_instance("plane", material=mirror, size=(5.0, 5.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  for k in range(14):
    b.add_light(
      rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=5.0, radius=0.05, xform=np.c_[np.eye(3), [0.2 * k, 0.0, 2.0]])
    )
  gpu = rw.upload(b.build(), device="cpu")

  fast_cfg = rw.RenderSettings.fast(gi=NO_GI).replace(
    performance=rw.settings.Performance(traversal="software"),
    shadows=rw.settings.Shadows(max_casters=None),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=fast_cfg) as r:
    assert wf_dispatch.can_use_sw_inline_fast(r.context()) is True

  # Ray DoF must disable SW inline fast.
  dof_cfg = fast_cfg.replace(post=rw.settings.Post(dof_mode="ray", dof_aperture=0.05))
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=dof_cfg) as r:
    assert wf_dispatch.can_use_sw_inline_fast(r.context()) is False

  # Ray rolling shutter must disable SW inline fast.
  rs_cfg = fast_cfg.replace(
    sensor=rw.settings.Sensor(rolling_shutter=0.5, ray_rolling_shutter=True),
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput(), motion=rw.settings.MotionOutput()),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=rs_cfg) as r:
    assert wf_dispatch.can_use_sw_inline_fast(r.context()) is False

  # shadow_samples > 8 must disable SW inline fast.
  sh_cfg = fast_cfg.replace(shadows=rw.settings.Shadows(enabled=True, samples=16))
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=sh_cfg) as r:
    assert wf_dispatch.can_use_sw_inline_fast(r.context()) is False

  # light_cap > 8 with nlight == 10 (> 8) must disable SW inline fast.
  cap_cfg = fast_cfg.replace(lighting=rw.settings.Lights(max_exact=12))
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=cap_cfg) as r:
    assert wf_dispatch.can_use_sw_inline_fast(r.context()) is False


# ---------------------------------------------------------------------------
# Auditor-4 glTF P0-5..P0-8 hardening (preserving niagara_bistro DDS fallback)
# ---------------------------------------------------------------------------


def _png_bytes(rgba: tuple[int, int, int, int], size: tuple[int, int] = (2, 2)) -> bytes:
  buf = io.BytesIO()
  Image.new("RGBA", size, rgba).save(buf, format="PNG")
  return buf.getvalue()


def _minimal_gltf(tmp_path: Path, *, extra: dict[str, object] | None = None) -> Path:
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
  idx = np.array([0, 1, 2], dtype=np.uint16)
  raw = verts.tobytes() + uvs.tobytes() + idx.tobytes()
  b64 = base64.b64encode(raw).decode("ascii")
  doc: dict[str, object] = {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": f"data:application/octet-stream;base64,{b64}", "byteLength": len(raw)}],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
      {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": uvs.nbytes},
      {"buffer": 0, "byteOffset": verts.nbytes + uvs.nbytes, "byteLength": idx.nbytes},
    ],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
      {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
    "nodes": [{"mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }
  if extra:
    doc.update(extra)
  path = tmp_path / "test.gltf"
  path.write_text(json.dumps(doc))
  return path


def test_gltf_p0_6_texture_source_priority_and_bistro_dds_fallback(tmp_path: Path) -> None:
  """`texture_source` picks `EXT_texture_webp` first, then an existing `texture.source`, and falls
  back to `MSFT_texture_dds` when `texture.source` is missing on disk (Niagara Bistro)."""
  (tmp_path / "real.png").write_bytes(_png_bytes((200, 100, 50, 255)))
  (tmp_path / "alt.dds").write_bytes(b"DDS ")
  (tmp_path / "hi.webp").write_bytes(_png_bytes((50, 100, 200, 255)))
  doc_path = _minimal_gltf(
    tmp_path,
    extra={
      "images": [{"uri": "real.png"}, {"uri": "missing.png"}, {"uri": "alt.dds"}, {"uri": "hi.webp"}],
      "textures": [
        # Existing PNG + DDS extension -> valid source (0) wins over DDS (2).
        {"source": 0, "extensions": {"MSFT_texture_dds": {"source": 2}}},
        # Missing PNG + DDS extension (Niagara Bistro pattern) -> DDS fallback (2) wins.
        {"source": 1, "extensions": {"MSFT_texture_dds": {"source": 2}}},
        # WebP extension + existing PNG -> WebP (3) wins.
        {"source": 0, "extensions": {"EXT_texture_webp": {"source": 3}}},
      ],
      "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    },
  )
  g = Gltf(doc_path)
  assert g.texture_source(0) == 0
  assert g.texture_source(1) == 2
  assert g.texture_source(2) == 3


def test_gltf_p0_5_sheen_roughness_texture_is_squared(tmp_path: Path) -> None:
  """`KHR_materials_sheen.sheenRoughnessTexture` alpha is squared to Charlie roughness `alpha`."""
  # Alpha = 128 (~0.502) -> squared ~ 0.252 -> ~64 uint8.
  png_b64 = base64.b64encode(_png_bytes((0, 0, 0, 128))).decode("ascii")
  doc_path = _minimal_gltf(
    tmp_path,
    extra={
      "images": [{"uri": f"data:image/png;base64,{png_b64}"}],
      "textures": [{"source": 0}],
      "materials": [
        {
          "extensions": {
            "KHR_materials_sheen": {
              "sheenColorFactor": [0.8, 0.8, 0.8],
              "sheenRoughnessFactor": 1.0,
              "sheenRoughnessTexture": {"index": 0},
            }
          }
        }
      ],
    },
  )
  scene = load_gltf(doc_path)
  assert len(scene.textures) == 1
  img0 = scene.images.level(int(scene.textures.image[0]), 0)
  val = int(img0[0, 0, 0])
  assert 60 <= val <= 68, f"expected squared sheen roughness ~64, got {val}"


def test_gltf_p0_6_corrupt_image_reports_decode_failed(tmp_path: Path) -> None:
  """Corrupt embedded image bytes report `gltf.image.decode_failed` instead of raising."""
  bad_b64 = base64.b64encode(b"not-a-valid-image").decode("ascii")
  doc_path = _minimal_gltf(
    tmp_path,
    extra={
      "images": [{"uri": f"data:image/png;base64,{bad_b64}"}],
      "textures": [{"source": 0}],
      "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    },
  )
  scene = load_gltf(doc_path)
  assert "gltf.image.decode_failed" in scene.report.dropped


def test_gltf_p0_8_mesh_validates_indices_and_attribute_lengths(tmp_path: Path) -> None:
  """`_build_mesh` rejects out-of-range vertex indices and mismatched attribute lengths."""
  # Out-of-range index 99 for 3-vertex mesh.
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  bad_idx = np.array([0, 1, 99], dtype=np.uint16)
  raw = verts.tobytes() + bad_idx.tobytes()
  b64 = base64.b64encode(raw).decode("ascii")
  p_oob = tmp_path / "oob.gltf"
  p_oob.write_text(
    json.dumps(
      {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": f"data:application/octet-stream;base64,{b64}", "byteLength": len(raw)}],
        "bufferViews": [
          {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
          {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": bad_idx.nbytes},
        ],
        "accessors": [
          {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
          {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
      }
    )
  )
  with pytest.raises(ValueError, match="out of range"):
    load_gltf(p_oob)

  # Mismatched NORMAL count (2 != 3).
  bad_nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
  ok_idx = np.array([0, 1, 2], dtype=np.uint16)
  raw2 = verts.tobytes() + bad_nrm.tobytes() + ok_idx.tobytes()
  b64_2 = base64.b64encode(raw2).decode("ascii")
  p_len = tmp_path / "bad_nrm.gltf"
  p_len.write_text(
    json.dumps(
      {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": f"data:application/octet-stream;base64,{b64_2}", "byteLength": len(raw2)}],
        "bufferViews": [
          {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
          {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": bad_nrm.nbytes},
          {"buffer": 0, "byteOffset": verts.nbytes + bad_nrm.nbytes, "byteLength": ok_idx.nbytes},
        ],
        "accessors": [
          {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
          {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"},
          {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
      }
    )
  )
  with pytest.raises(ValueError, match="NORMAL count"):
    load_gltf(p_len)
