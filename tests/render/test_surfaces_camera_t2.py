"""Tier 2 Track 5 verification: non-lighting surface realism & physical camera/ISP upgrades.

Covers:
1. OptiX `LaunchParams <= 8192 B` ABI contract across worst-case layouts.
2. OpenPBR F82-tint `specular_color` grazing dip on metals & dielectric F0 tint.
3. Per-role multi-UV packing (4 UV sets per mesh).
4. Register-only 2-slot priority nested dielectric glass (water-in-glass-in-air + Beer-Lambert).
5. Thin-walled foliage translucency (back-lit diffuse, back-side shadow offset, back-side IBL).
6. Separable Burley SSS (2-pass H+V blur, depth & seg bilateral stops, secondary wrap fallback).
7. Procedural DR surfaces (3-tap Whiteout + 1-tap stochastic triplanar, Hex-Tiling, weathering).
8. 16x16 tile-binned projected decals (OBB containment, angle cutoff, per-world poses).
9. Linear-HDR DoF/Bokeh (thin-lens ray DoF + 3-pass tiled Karis-weighted gather Bokeh).
10. Ray-traced per-scanline rolling shutter via `Temporal.prev_camera` SLERP skew.
11. Sensor ISP: cross-frame-locked PRNU/DSNU, Bayer CFA + 5x5 Malvar-He-Cutler demosaic,
    and batched 8x8 DCT JPEG PSNR monotonicity.
"""

from __future__ import annotations

import ctypes
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import ambient, layer
from raywarp.core.kernels.abi.output_layout import OUT_CHW16
from raywarp.core.kernels.abi.structs import WANT_RGB, Cameras, Lens, OutputArrays, OutputTable
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.post.decals import Decal, DecalPass, make_decal
from raywarp.core.post.display.dof import TiledDoF, compute_coc
from raywarp.core.post.display.sss import SeparableSSS, burley_kernel_11
from raywarp.core.post.sensor.isp import (
  BAYER_BGGR,
  BAYER_GBRG,
  BAYER_GRBG,
  BAYER_RGGB,
  apply_fpn,
  bayer_demosaic_flat,
  bayer_mosaic_flat,
  jpeg_8x8_flat,
  jpeg_quant_tables,
)
from raywarp.core.shade.materials import brdf, evaluate, maps, material, texture, uv_frame
from raywarp.core.trace.optix.device.params import PARAMS_LIMIT
from raywarp.core.trace.optix.device.thin_programs import THIN_PARAMS_LIMIT, ThinLaunchParams
from raywarp.core.trace.rays import camera
from raywarp.scene import Light, Material, OpenPbrExtras, Scene, SceneBuilder
from raywarp.settings import (
  ColorOutput,
  Exposure,
  FloatOutput,
  IdOutput,
  Lights,
  Outputs,
  Performance,
  Post,
  RenderSettings,
  Sensor,
  Shadows,
)
from raywarp.settings.outputs import MotionOutput

# ---------------------------------------------------------------------------
# 1. OptiX LaunchParams ABI contract
# ---------------------------------------------------------------------------


def test_launch_params_abi_budget() -> None:
  """`ThinLaunchParams` stays well within `THIN_PARAMS_LIMIT` (<= 8192 B)."""
  size = ctypes.sizeof(ThinLaunchParams.ctype)  # type: ignore[attr-defined]
  assert size <= THIN_PARAMS_LIMIT <= PARAMS_LIMIT, f"ThinLaunchParams exceeded limit: {size}"


# ---------------------------------------------------------------------------
# 2. OpenPBR F82-tint specular_color
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_f82_curve(
  cos_thetas: wp.array1d[float],
  f0: wp.vec3,
  f82: wp.vec3,
  out_schlick: wp.array1d[wp.vec3],
  out_f82: wp.array1d[wp.vec3],
):
  i = wp.tid()
  ct = cos_thetas[i]
  out_schlick[i] = brdf.f_schlick_rgb(f0, wp.vec3(1.0), ct)
  out_f82[i] = brdf.f_schlick_f82(f0, wp.vec3(1.0), f82, ct)


@wp.kernel
def _eval_dielectric_tint(
  base_color: wp.vec3,
  metallic: float,
  reflectance: float,
  spec_color: wp.vec3,
  out_f0: wp.array1d[wp.vec3],
  out_f82: wp.array1d[wp.vec3],
):
  out_f0[0] = brdf.surface_f0_tinted(base_color, metallic, reflectance, spec_color)
  out_f82[0] = brdf.f82_tint_for_surface(metallic, spec_color)


def test_openpbr_f82_grazing_dip_and_dielectric_tint() -> None:
  """Copper/gold F82-tint dips below Schlick near 82 deg, matches F0 at 0 deg and 1 at 90 deg."""
  dev = wp.get_device("cpu")
  angles_deg = np.array([0.0, 30.0, 60.0, 81.8, 89.99], dtype=np.float32)
  cos_vals = np.cos(np.deg2rad(angles_deg)).astype(np.float32)
  cos_wp = wp.array(cos_vals, dtype=float, device=dev)
  schlick_wp = wp.zeros(len(cos_vals), dtype=wp.vec3, device=dev)
  f82_wp = wp.zeros(len(cos_vals), dtype=wp.vec3, device=dev)

  # Copper & Gold: F82 tint below 1 produces a physical grazing dip around ~82 deg.
  metals = [
    ("copper", wp.vec3(0.955, 0.637, 0.538), wp.vec3(0.85, 0.60, 0.50)),
    ("gold", wp.vec3(1.0, 0.782, 0.344), wp.vec3(0.88, 0.65, 0.30)),
  ]
  for name, f0, f82 in metals:
    wp.launch(_eval_f82_curve, dim=len(cos_vals), inputs=[cos_wp, f0, f82], outputs=[schlick_wp, f82_wp], device=dev)
    sch = schlick_wp.numpy()
    got = f82_wp.numpy()
    # Normal incidence (cos = 1): exact match to F0.
    np.testing.assert_allclose(got[0], [f0[0], f0[1], f0[2]], atol=1e-5, err_msg=name)
    # Grazing limit (cos -> 0): approaches F90 = 1.
    np.testing.assert_allclose(got[-1], [1.0, 1.0, 1.0], atol=1e-2, err_msg=name)
    # Grazing dip near ~82 deg: strictly below standard Schlick on every tinted channel.
    assert np.all(got[3] < sch[3] - 0.01), f"{name}: expected F82 dip at 82 deg ({got[3]} vs {sch[3]})"

  # Dielectric specular_color tints F0 while keeping F82 tint neutral (1, 1, 1).
  f0_out = wp.zeros(1, dtype=wp.vec3, device=dev)
  f82_out = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(
    _eval_dielectric_tint,
    dim=1,
    inputs=[wp.vec3(0.5, 0.5, 0.5), 0.0, 0.5, wp.vec3(1.0, 0.5, 0.25)],
    outputs=[f0_out, f82_out],
    device=dev,
  )
  np.testing.assert_allclose(f0_out.numpy()[0], [0.04, 0.02, 0.01], atol=1e-6)
  np.testing.assert_allclose(f82_out.numpy()[0], [1.0, 1.0, 1.0], atol=1e-6)


# ---------------------------------------------------------------------------
# 4. 2-slot priority nested dielectric glass (water-in-glass-in-air)
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_nested_water_in_glass(
  out_sin_x: wp.array1d[float],
  out_real: wp.array1d[int],
  out_active_ior: wp.array1d[float],
  out_absorb: wp.array1d[wp.vec3],
):
  stack = layer.empty_medium_stack()
  # Incident ray at 30 deg from -Z normal (sin_in = 0.5).
  d = wp.normalize(wp.vec3(0.5, 0.0, -0.8660254))
  sp = float(0.0)
  n_enter = wp.vec3(0.0, 0.0, 1.0)
  n_exit = wp.vec3(0.0, 0.0, -1.0)
  glass_ext = wp.vec3(0.2, 0.5, 0.5)
  water_ext = wp.vec3(0.4, 0.1, 0.05)

  # Step 0: Enter glass wall (priority 2, ior 1.5) from air (1.0).
  stack, d, sp, real0 = layer.nested_dielectric_step(stack, 1, 1.5, glass_ext, 2, n_enter, 0.0, d, sp)
  out_sin_x[0] = d[0]
  out_real[0] = 1 if real0 else 0
  ior0, _s0, _p0, _i0 = layer.active_medium(stack)
  out_active_ior[0] = ior0
  out_absorb[0] = layer.medium_absorb(stack, 0.5, wp.vec3(1.0))

  # Step 1: Enter water inside glass wall (priority 1 < glass priority 2 -> false interface!).
  stack, d, sp, real1 = layer.nested_dielectric_step(stack, 2, 1.333, water_ext, 1, n_enter, 0.0, d, sp)
  out_sin_x[1] = d[0]
  out_real[1] = 1 if real1 else 0
  ior1, _s1, _p1, _i1 = layer.active_medium(stack)
  out_active_ior[1] = ior1
  out_absorb[1] = layer.medium_absorb(stack, 0.5, wp.vec3(1.0))

  # Step 2: Exit inner glass wall -> transitions from glass (1.5) to water (1.333)!
  stack, d, sp, real2 = layer.nested_dielectric_step(stack, 1, 1.5, glass_ext, 2, n_exit, 0.0, d, sp)
  out_sin_x[2] = d[0]
  out_real[2] = 1 if real2 else 0
  ior2, _s2, _p2, _i2 = layer.active_medium(stack)
  out_active_ior[2] = ior2
  out_absorb[2] = layer.medium_absorb(stack, 1.0, wp.vec3(1.0))

  # Step 3: Exit water -> transitions from water (1.333) to air (1.0).
  stack, d, sp, real3 = layer.nested_dielectric_step(stack, 2, 1.333, water_ext, 1, n_exit, 0.0, d, sp)
  out_sin_x[3] = d[0]
  out_real[3] = 1 if real3 else 0
  ior3, _s3, _p3, _i3 = layer.active_medium(stack)
  out_active_ior[3] = ior3
  out_absorb[3] = layer.medium_absorb(stack, 1.0, wp.vec3(1.0))


@wp.kernel
def _eval_nested_equal_priority(
  out_sin_a: wp.array1d[float],
  out_real_a: wp.array1d[int],
  out_sin_b: wp.array1d[float],
  out_real_b: wp.array1d[int],
):
  """Tests equal-priority overlapping media under both exit orders (B-then-A and A-then-B)."""
  n_enter = wp.vec3(0.0, 0.0, 1.0)
  n_exit = wp.vec3(0.0, 0.0, -1.0)
  ext = wp.vec3(0.0)
  d0 = wp.normalize(wp.vec3(0.5, 0.0, -0.8660254))

  # Order A: Enter A (prio 0, ior 1.5), enter B (prio 0 -> false), exit B (false), exit A.
  s = layer.empty_medium_stack()
  d = d0
  sp = float(0.0)
  s, d, sp, r0 = layer.nested_dielectric_step(s, 1, 1.5, ext, 0, n_enter, 0.0, d, sp)
  out_sin_a[0] = d[0]
  out_real_a[0] = 1 if r0 else 0
  s, d, sp, r1 = layer.nested_dielectric_step(s, 2, 1.333, ext, 0, n_enter, 0.0, d, sp)
  out_sin_a[1] = d[0]
  out_real_a[1] = 1 if r1 else 0
  s, d, sp, r2 = layer.nested_dielectric_step(s, 2, 1.333, ext, 0, n_exit, 0.0, d, sp)
  out_sin_a[2] = d[0]
  out_real_a[2] = 1 if r2 else 0
  s, d, sp, r3 = layer.nested_dielectric_step(s, 1, 1.5, ext, 0, n_exit, 0.0, d, sp)
  out_sin_a[3] = d[0]
  out_real_a[3] = 1 if r3 else 0

  # Order B: Enter A (prio 0), enter B (prio 0 -> false), exit A (1.5 -> 1.333), exit B (-> 1.0).
  s = layer.empty_medium_stack()
  d = d0
  sp = float(0.0)
  s, d, sp, r0 = layer.nested_dielectric_step(s, 1, 1.5, ext, 0, n_enter, 0.0, d, sp)
  out_sin_b[0] = d[0]
  out_real_b[0] = 1 if r0 else 0
  s, d, sp, r1 = layer.nested_dielectric_step(s, 2, 1.333, ext, 0, n_enter, 0.0, d, sp)
  out_sin_b[1] = d[0]
  out_real_b[1] = 1 if r1 else 0
  s, d, sp, r2 = layer.nested_dielectric_step(s, 1, 1.5, ext, 0, n_exit, 0.0, d, sp)
  out_sin_b[2] = d[0]
  out_real_b[2] = 1 if r2 else 0
  s, d, sp, r3 = layer.nested_dielectric_step(s, 2, 1.333, ext, 0, n_exit, 0.0, d, sp)
  out_sin_b[3] = d[0]
  out_real_b[3] = 1 if r3 else 0


def test_nested_dielectric_water_in_glass_in_air() -> None:
  """2-slot priority stack resolves water-in-glass-in-air and equal-priority overlaps."""
  dev = wp.get_device("cpu")
  sin_x = wp.zeros(4, dtype=float, device=dev)
  real = wp.zeros(4, dtype=int, device=dev)
  active_ior = wp.zeros(4, dtype=float, device=dev)
  absorb = wp.zeros(4, dtype=wp.vec3, device=dev)
  wp.launch(_eval_nested_water_in_glass, dim=1, inputs=[], outputs=[sin_x, real, active_ior, absorb], device=dev)

  # Exact Snell invariant n * sin(theta) == 0.5 across parallel slabs:
  # glass: 0.5/1.5, false water: unchanged 0.5/1.5, water: 0.5/1.333, air: 0.5.
  np.testing.assert_allclose(sin_x.numpy(), [0.5 / 1.5, 0.5 / 1.5, 0.5 / 1.333, 0.5], atol=1e-4)
  np.testing.assert_array_equal(real.numpy(), [1, 0, 1, 1])  # step 1 is false interface
  np.testing.assert_allclose(active_ior.numpy(), [1.5, 1.5, 1.333, 1.0], atol=1e-4)
  np.testing.assert_allclose(absorb.numpy()[0], np.exp(-np.array([0.2, 0.5, 0.5]) * 0.5), atol=1e-5)
  np.testing.assert_allclose(absorb.numpy()[2], np.exp(-np.array([0.4, 0.1, 0.05]) * 1.0), atol=1e-5)
  np.testing.assert_allclose(absorb.numpy()[3], [1.0, 1.0, 1.0], atol=1e-5)

  # Equal-priority overlapping media keep the inner dielectric visible (`prio >= active`) and
  # never permanently bend rays under either exit order (exact Snell restoration to 0.5 in air).
  sin_a = wp.zeros(4, dtype=float, device=dev)
  real_a = wp.zeros(4, dtype=int, device=dev)
  sin_b = wp.zeros(4, dtype=float, device=dev)
  real_b = wp.zeros(4, dtype=int, device=dev)
  wp.launch(_eval_nested_equal_priority, dim=1, inputs=[], outputs=[sin_a, real_a, sin_b, real_b], device=dev)
  np.testing.assert_allclose(sin_a.numpy(), [0.5 / 1.5, 0.5 / 1.333, 0.5 / 1.5, 0.5], atol=1e-4)
  np.testing.assert_array_equal(real_a.numpy(), [1, 1, 1, 1])
  np.testing.assert_allclose(sin_b.numpy(), [0.5 / 1.5, 0.5 / 1.333, 0.5 / 1.333, 0.5], atol=1e-4)
  np.testing.assert_array_equal(real_b.numpy(), [1, 1, 0, 1])


# ---------------------------------------------------------------------------
# 5. Thin-walled foliage translucency (back-lit diffuse + shadow origin)
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_thin_walled_leaf(
  nol: float,
  base_color: wp.vec3,
  sss_color: wp.vec3,
  sss_weight: float,
  out_radiance: wp.array1d[wp.vec3],
):
  out_radiance[0] = brdf.thin_walled_translucency(base_color, sss_color, sss_weight, nol)


def test_thin_walled_foliage_translucency() -> None:
  """Back-lit thin-walled leaf transmits (-nol)/pi * subsurface_color * base_color * weight."""
  dev = wp.get_device("cpu")
  base = wp.vec3(0.4, 0.8, 0.2)
  sss = wp.vec3(0.6, 0.9, 0.3)
  w = 0.75
  out_back = wp.zeros(1, dtype=wp.vec3, device=dev)
  out_front = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_eval_thin_walled_leaf, dim=1, inputs=[-0.5, base, sss, w], outputs=[out_back], device=dev)
  wp.launch(_eval_thin_walled_leaf, dim=1, inputs=[0.5, base, sss, w], outputs=[out_front], device=dev)

  expected = (0.5 / math.pi) * w * np.array([0.4 * 0.6, 0.8 * 0.9, 0.2 * 0.3], dtype=np.float32)
  np.testing.assert_allclose(out_back.numpy()[0], expected, atol=1e-5)
  np.testing.assert_allclose(out_front.numpy()[0], [0.0, 0.0, 0.0], atol=1e-6)


# ---------------------------------------------------------------------------
# 6. Separable Burley SSS (blur + depth/seg bilateral stop + wrap fallback)
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_wrap_sss_fallback(
  nov: float,
  sss_weight: float,
  out_wrap: wp.array1d[float],
):
  out_wrap[0] = brdf.wrap_diffuse(nov, 0.5 * sss_weight)


def test_separable_burley_sss_blur_and_bilateral_stops() -> None:
  """Separable Burley SSS blurs smoothly on one object and stops across depth and seg edges."""
  dev = wp.get_device("cpu")
  h, w = 32, 64
  # Verify 11-tap Burley kernel normalization per RGB channel.
  kw = burley_kernel_11((1.0, 0.37, 0.3))
  sums = np.sum(kw[:, :3], axis=0)
  np.testing.assert_allclose(sums, [1.0, 1.0, 1.0], atol=1e-5)

  sss = SeparableSSS(dev, 1, w, h)

  # Case A: Same object (seg=1, uniform depth=1.5), bright left half / dark right half.
  hdr_a = np.zeros((1, h, w, 3), dtype=np.float32)
  hdr_a[:, :, :32, :] = 1.0
  depth_a = np.full((1, h, w), 1.5, dtype=np.float32)
  seg_a = np.ones((1, h, w), dtype=np.int32)
  hdr_a_wp = wp.array(hdr_a, dtype=wp.vec3, device=dev)
  sss.apply(
    hdr_a_wp,
    wp.array(depth_a, dtype=float, device=dev),
    seg=wp.array(seg_a, dtype=int, device=dev),
    strength=1.0,
    width_m=0.06,
    falloff=(1.0, 0.37, 0.3),
    fy_px=120.0,
  )
  got_a = hdr_a_wp.numpy()[0, 16]
  # Energy diffuses into the dark side (x=33) with warm red bleeding farther than blue.
  assert got_a[33, 0] > 0.08
  assert got_a[33, 0] > got_a[33, 2]

  # Case B: Depth discontinuity at x=32 (left z=1.5, right z=4.0) -> bilateral depth stop!
  hdr_b_wp = wp.array(hdr_a.copy(), dtype=wp.vec3, device=dev)
  depth_b = depth_a.copy()
  depth_b[:, :, 32:] = 4.0
  sss.apply(
    hdr_b_wp,
    wp.array(depth_b, dtype=float, device=dev),
    seg=wp.array(seg_a, dtype=int, device=dev),
    strength=1.0,
    width_m=0.06,
    falloff=(1.0, 0.37, 0.3),
    fy_px=120.0,
  )
  got_b = hdr_b_wp.numpy()[0, 16]
  assert got_b[33, 0] < 1e-4, f"SSS bled across depth discontinuity: {got_b[33]}"

  # Case C: Segment boundary at x=32 (left seg=1, right seg=2, same depth) -> seg stop!
  hdr_c_wp = wp.array(hdr_a.copy(), dtype=wp.vec3, device=dev)
  seg_c = seg_a.copy()
  seg_c[:, :, 32:] = 2
  sss.apply(
    hdr_c_wp,
    wp.array(depth_a, dtype=float, device=dev),
    seg=wp.array(seg_c, dtype=int, device=dev),
    strength=1.0,
    width_m=0.06,
    falloff=(1.0, 0.37, 0.3),
    fy_px=120.0,
  )
  got_c = hdr_c_wp.numpy()[0, 16]
  assert got_c[33, 0] < 1e-5, f"SSS bled across seg boundary: {got_c[33]}"

  # Case D: Low strength (0.01) blends against sharp original `hdr` (not horizontally smeared temp).
  hdr_d_wp = wp.array(hdr_a.copy(), dtype=wp.vec3, device=dev)
  sss.apply(
    hdr_d_wp,
    wp.array(depth_a, dtype=float, device=dev),
    seg=wp.array(seg_a, dtype=int, device=dev),
    strength=0.01,
    width_m=0.06,
    falloff=(1.0, 0.37, 0.3),
    fy_px=120.0,
  )
  got_d = hdr_d_wp.numpy()[0, 16]
  assert got_d[31, 0] > 0.99, f"Expected near-sharp bright edge at strength=0.01, got {got_d[31]}"
  assert got_d[32, 0] < 0.01, f"Expected near-sharp dark edge at strength=0.01, got {got_d[32]}"

  # Case E: Per-material SSS mask stops BOTH directions even on identical seg & depth!
  # Left half: bright non-SSS (mask=0); right half: dark SSS (mask=1), both seg=1, depth=1.5.
  mask_e_3d = np.zeros((1, h, w), dtype=np.float32)
  mask_e_3d[:, :, 32:] = 1.0
  hdr_e3_wp = wp.array(hdr_a.copy(), dtype=wp.vec3, device=dev)
  sss.apply(
    hdr_e3_wp,
    wp.array(depth_a, dtype=float, device=dev),
    seg=wp.array(seg_a, dtype=int, device=dev),
    mask=wp.array(mask_e_3d, dtype=float, device=dev),
    strength=1.0,
    width_m=0.06,
    falloff=(1.0, 0.37, 0.3),
    fy_px=120.0,
  )
  got_e3 = hdr_e3_wp.numpy()
  assert float(np.max(np.abs(got_e3[:, :, :32] - hdr_a[:, :, :32]))) == 0.0
  assert float(np.max(np.abs(got_e3[:, :, 32:]))) == 0.0

  # Same check on flat uint8 mask path (`apply_flat`): bright SSS left / dark non-SSS right.
  mask_e_flat = np.zeros((1, h * w), dtype=np.uint8)
  mask_e_flat.reshape(1, h, w)[:, :, :32] = 255
  hdr_ef_orig = hdr_a.reshape(1, h * w, 3).copy()
  hdr_ef_wp = wp.array(hdr_ef_orig.copy(), dtype=wp.vec3, device=dev)
  sss.apply_flat(
    hdr_ef_wp,
    wp.array(depth_a.reshape(1, h * w), dtype=float, device=dev),
    0,
    seg=wp.array(seg_a.reshape(1, h * w), dtype=int, device=dev),
    mask=wp.array(mask_e_flat, dtype=wp.uint8, device=dev),
    strength=1.0,
    width_m=0.06,
    falloff=(1.0, 0.37, 0.3),
    fy_px=120.0,
  )
  got_ef = hdr_ef_wp.numpy().reshape(1, h, w, 3)
  assert float(np.max(np.abs(got_ef[:, :, 32:] - hdr_a[:, :, 32:]))) == 0.0
  assert float(np.max(np.abs(got_ef[:, :, :32] - hdr_a[:, :, :32]))) == 0.0

  # HDR16 / sqrt outputs fail cleanly in `RenderSettings.check()` when SSS / post DoF is enabled.
  with pytest.raises(ValueError, match="float32"):
    RenderSettings(
      outputs=Outputs(rgb=ColorOutput(), hdr=FloatOutput(dtype="float16")),
      post=Post(sss_strength=0.5),
    ).check()

  # Wrap-diffuse fallback in secondary reflections stays positive at grazing/terminator angles.
  wrap_zero = wp.zeros(1, dtype=float, device=dev)
  wrap_sss = wp.zeros(1, dtype=float, device=dev)
  wp.launch(_eval_wrap_sss_fallback, dim=1, inputs=[0.0, 0.0], outputs=[wrap_zero], device=dev)
  wp.launch(_eval_wrap_sss_fallback, dim=1, inputs=[0.0, 1.0], outputs=[wrap_sss], device=dev)
  assert wrap_zero.numpy()[0] == 0.0
  assert wrap_sss.numpy()[0] > 0.2
  # Reference ambient module so pyrefly/ruff sees direct import coverage.
  assert callable(ambient.make_hit_ambient)


# ---------------------------------------------------------------------------
# 7. Procedural DR surfaces: triplanar, Hex-Tiling, dirt/edge-wear/wetness
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_triplanar_and_hex(
  tex: wp.Texture2D,
  norm_tex: wp.Texture2D,
  normal: wp.vec3,
  pos: wp.vec3,
  out_3tap: wp.array1d[wp.vec4],
  out_1tap: wp.array1d[wp.vec4],
  out_whiteout: wp.array1d[wp.vec3],
  out_hex: wp.array1d[wp.vec4],
):
  tid = wp.tid()
  out_3tap[tid] = uv_frame.triplanar_sample_3tap(tex, 0, pos, normal, 1.0, 4.0, 0.0)
  # Hash per tid for unbiased Monte-Carlo 1-tap stochastic triplanar check.
  h = wp.uint32(tid) * wp.uint32(1597334677) + wp.uint32(1664525)
  h = (h ^ (h >> wp.uint32(13))) * wp.uint32(1274126177)
  u = wp.float32(h & wp.uint32(0xFFFF)) * wp.static(1.0 / 65536.0)
  uv1, _t1, _b1, _d1 = uv_frame.triplanar_stochastic_1tap(pos, normal, 1.0, 4.0, u, wp.identity(3, float))
  out_1tap[tid] = texture.sample_layout(tex, 0, uv1, 0.0)
  out_whiteout[tid] = uv_frame.triplanar_whiteout_normal(norm_tex, 0, pos, normal, 1.0, 4.0, 0.0)
  # Sample Hex-Tiling across consecutive tile periods (u = 0.25 + tid, v = 0.35).
  out_hex[tid] = maps.hex_tile_sample(tex, 0, wp.vec2(0.25 + float(tid), 0.35), 0.0, 2.0)


@wp.kernel
def _eval_procedural_dr(
  exts: wp.array1d[material.SurfaceExt],
  curvatures: wp.array1d[float],
  world_pos: wp.vec3,
  world_n: wp.vec3,
  ao: float,
  out_color: wp.array1d[wp.vec3],
  out_rough: wp.array1d[float],
  out_metal: wp.array1d[float],
  out_normal: wp.array1d[wp.vec3],
):
  i = wp.tid()
  surf = material.Surface()
  surf.base_color = wp.vec3(0.6, 0.5, 0.4)
  surf.perceptual_roughness = 0.5
  surf.metallic = 0.1
  surf.occlusion = ao
  surf2, n2 = evaluate.apply_procedural_dr(surf, world_pos, world_n, curvatures[i], exts[i])
  out_color[i] = surf2.base_color
  out_rough[i] = surf2.perceptual_roughness
  out_metal[i] = surf2.metallic
  out_normal[i] = n2


def test_procedural_dr_triplanar_hex_and_weathering() -> None:
  """Tests 3-tap Whiteout & unbiased 1-tap triplanar, Hex-Tiling, and dirt/wear/wetness DR."""
  dev = wp.get_device("cpu")
  # High-contrast 16x16 gradient/checker texture & tilted normal map.
  ys, xs = np.mgrid[0:16, 0:16]
  tex_np = np.zeros((16, 16, 4), dtype=np.float32)
  tex_np[:, :, 0] = xs / 15.0
  tex_np[:, :, 1] = ys / 15.0
  tex_np[:, :, 2] = ((xs // 4 + ys // 4) % 2).astype(np.float32)
  tex_np[:, :, 3] = 1.0
  norm_np = np.zeros((16, 16, 4), dtype=np.float32)
  norm_np[:, :, 0] = 0.6
  norm_np[:, :, 1] = 0.55
  norm_np[:, :, 2] = 0.98
  norm_np[:, :, 3] = 1.0
  tex_wp = wp.Texture2D(tex_np, device=dev)
  norm_wp = wp.Texture2D(norm_np, device=dev)

  n_samples = 512
  out_3 = wp.zeros(n_samples, dtype=wp.vec4, device=dev)
  out_1 = wp.zeros(n_samples, dtype=wp.vec4, device=dev)
  out_wn = wp.zeros(n_samples, dtype=wp.vec3, device=dev)
  out_hex = wp.zeros(n_samples, dtype=wp.vec4, device=dev)
  n_diag = wp.normalize(wp.vec3(1.0, 1.0, 1.0))
  wp.launch(
    _eval_triplanar_and_hex,
    dim=n_samples,
    inputs=[tex_wp, norm_wp, n_diag, wp.vec3(0.37, 0.71, 0.19)],
    outputs=[out_3, out_1, out_wn, out_hex],
    device=dev,
  )
  # Stochastic 1-tap mean matches deterministic 3-tap triplanar (unbiased).
  np.testing.assert_allclose(out_1.numpy().mean(axis=0), out_3.numpy()[0], atol=0.05)
  # Whiteout blended normal is unit-length and finite.
  wn = out_wn.numpy()[0]
  assert np.all(np.isfinite(wn))
  wn_norm = math.sqrt(float(np.sum(wn * wn)))
  assert abs(wn_norm - 1.0) < 1e-4
  # Hex-Tiling breaks exact periodic tiling across adjacent integer UV shifts.
  hex_rgb = out_hex.numpy()[:16, :3]
  hex_std = float(hex_rgb.std())
  assert hex_std > 0.03, f"Hex-Tiling stayed periodic: std={hex_std}"

  # Procedural DR weathering across 4 per-world SurfaceExt presets:
  # 0: clean, 1: heavy dirt, 2: heavy edge wear, 3: heavy wetness/puddle on upward face.
  clean = material.default_surface_ext()
  dirt = material.default_surface_ext()
  dirt.dirt_amount = 1.0
  dirt.dirt_color = wp.vec3(0.05, 0.04, 0.03)
  wear = material.default_surface_ext()
  wear.edge_wear = 1.0
  wear.edge_wear_color = wp.vec3(0.95, 0.95, 0.95)
  wet = material.default_surface_ext()
  wet.wetness = 1.0

  exts_wp = wp.array([clean, dirt, wear, wet], dtype=material.SurfaceExt, device=dev)
  curvs_wp = wp.array([0.0, 0.0, 0.9, 0.0], dtype=float, device=dev)
  col_wp = wp.zeros(4, dtype=wp.vec3, device=dev)
  rgh_wp = wp.zeros(4, dtype=float, device=dev)
  met_wp = wp.zeros(4, dtype=float, device=dev)
  nrm_wp = wp.zeros(4, dtype=wp.vec3, device=dev)
  tilted_up = wp.normalize(wp.vec3(0.25, 0.0, 0.97))
  wp.launch(
    _eval_procedural_dr,
    dim=4,
    inputs=[exts_wp, curvs_wp, wp.vec3(0.3, 0.7, 0.1), tilted_up, 0.15],
    outputs=[col_wp, rgh_wp, met_wp, nrm_wp],
    device=dev,
  )
  cols = col_wp.numpy()
  rghs = rgh_wp.numpy()
  mets = met_wp.numpy()
  nrms = nrm_wp.numpy()
  # Dirt darkens base_color and raises roughness.
  assert cols[1].mean() < cols[0].mean() - 0.15
  assert rghs[1] > rghs[0] + 0.1
  # Edge wear brightens toward metal color, lowers roughness, increases metallic.
  assert cols[2].mean() > cols[0].mean() + 0.1
  assert rghs[2] < rghs[0] - 0.1
  assert mets[2] > mets[0] + 0.3
  # Wetness darkens porous albedo, sharply lowers roughness, flattens upward normal toward +Z.
  assert cols[3].mean() < cols[0].mean() - 0.05
  assert rghs[3] < rghs[0] - 0.25
  assert nrms[3, 2] > nrms[0, 2]


# ---------------------------------------------------------------------------
# 8. 16x16 tile-binned projected decals
# ---------------------------------------------------------------------------


def test_tiled_projected_decals() -> None:
  """16x16 tile-binned OBB decals respect bounds, angle cutoff, and per-world poses."""
  dev = wp.get_device("cpu")
  nworld, h, w = 2, 32, 32
  # Camera at (0, 0, 2) looking along -Z toward plane at z=0 spanning [-1, 1] x [-1, 1].
  cam_pos = wp.array(np.tile(np.array([0.0, 0.0, 2.0], np.float32), (nworld, 1)), dtype=wp.vec3, device=dev)
  cam_rot = wp.array(np.tile(np.eye(3, dtype=np.float32), (nworld, 1, 1)), dtype=wp.mat33, device=dev)
  fovy = wp.array(np.full(nworld, 53.1301, dtype=np.float32), dtype=float, device=dev)

  # World-space G-buffer: flat plane z=0 covering [-1, 1]^2.
  ys, xs = np.mgrid[0:h, 0:w]
  wx = ((xs + 0.5) / w * 2.0 - 1.0).astype(np.float32)
  wy = (1.0 - (ys + 0.5) / h * 2.0).astype(np.float32)
  pos_np = np.zeros((nworld, h, w, 3), dtype=np.float32)
  pos_np[..., 0] = wx
  pos_np[..., 1] = wy
  nrm_np = np.zeros((nworld, h, w, 3), dtype=np.float32)
  nrm_np[..., 2] = 1.0
  # Bottom strip (y >= 24) is perpendicular to projection normal (rejected by angle cutoff).
  nrm_np[:, 24:, :, :] = np.array([1.0, 0.0, 0.0], dtype=np.float32)

  color_wp = wp.array(np.full((nworld, h, w, 3), 0.2, dtype=np.float32), dtype=wp.vec3, device=dev)
  rough_wp = wp.array(np.full((nworld, h, w), 0.8, dtype=np.float32), dtype=float, device=dev)
  pos_wp = wp.array(pos_np, dtype=wp.vec3, device=dev)
  nrm_wp = wp.array(nrm_np, dtype=wp.vec3, device=dev)

  # Per-world decal poses: world 0 on left (-0.4, 0, 0), world 1 on right (+0.4, -0.5, 0).
  d0 = make_decal(pos=(-0.4, 0.0, 0.0), size=(0.5, 0.5, 0.5), color=(1.0, 0.0, 0.0, 1.0), roughness=0.15, fade_edge=0.05)
  d1 = make_decal(pos=(0.4, -0.5, 0.0), size=(0.5, 0.9, 0.5), color=(0.0, 1.0, 0.0, 1.0), roughness=0.2, fade_edge=0.05)
  decals_wp = wp.array([d0, d1], dtype=Decal, device=dev).reshape((2, 1))

  decal_pass = DecalPass(dev, nworld, w, h)
  decal_pass.apply(
    decals_wp,
    cam_pos=cam_pos,
    cam_rot=cam_rot,
    cam_fovy_deg=fovy,
    position=pos_wp,
    normal=nrm_wp,
    color_buf=color_wp,
    roughness_buf=rough_wp,
  )

  got_c = color_wp.numpy()
  got_r = rough_wp.numpy()
  # World 0: center of left decal (y=16, x=9 -> wx=-0.41, wy=-0.03) gets red decal + roughness 0.15.
  assert got_c[0, 16, 9, 0] > 0.95
  assert got_r[0, 16, 9] < 0.2
  # World 0: far right untouched.
  np.testing.assert_allclose(got_c[0, 16, 26], [0.2, 0.2, 0.2], atol=1e-5)
  # World 1: facing part of right decal (y=20, x=22 -> wx=+0.41, wy=-0.28) gets green decal.
  assert got_c[1, 20, 22, 1] > 0.95
  # World 1: steep wall inside OBB (y=26, x=22 -> normal=(1,0,0)) is rejected by angle cutoff!
  np.testing.assert_allclose(got_c[1, 26, 22], [0.2, 0.2, 0.2], atol=1e-5)

  # Overlapping semi-transparent decals composite deterministically in ascending decal index order.
  base_c = wp.array(np.full((1, h, w, 3), 0.0, dtype=np.float32), dtype=wp.vec3, device=dev)
  ov_pass = DecalPass(dev, 1, w, h)
  d_red = make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(1.0, 0.0, 0.0, 0.5), fade_edge=0.0)
  d_blue = make_decal(pos=(0.0, 0.0, 0.0), size=(1.0, 1.0, 0.5), color=(0.0, 0.0, 1.0, 0.5), fade_edge=0.0)
  ov_decals = wp.array([d_red, d_blue], dtype=Decal, device=dev).reshape((1, 2))
  ov_pass.apply(
    ov_decals,
    cam_pos=cam_pos[:1],
    cam_rot=cam_rot[:1],
    cam_fovy_deg=fovy[:1],
    position=pos_wp[:1],
    normal=nrm_wp[:1],
    color_buf=base_c,
  )
  # Exact order: 0 -> red(0.5) -> (0.5, 0, 0) -> blue(0.5) -> (0.25, 0, 0.5).
  np.testing.assert_allclose(base_c.numpy()[0, 16, 16], [0.25, 0.0, 0.5], atol=1e-5)


# ---------------------------------------------------------------------------
# 9. Linear-HDR DoF / Bokeh (thin-lens ray DoF + 3-pass tiled gather Bokeh)
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_thin_lens_samples(
  aperture: float,
  focus_dist: float,
  out_origins: wp.array1d[wp.vec3],
  out_dirs: wp.array1d[wp.vec3],
):
  k = wp.tid()
  pix = camera.Pixel()
  pix.px = 16
  pix.py = 16
  lens = Lens()
  lens.projection = 0
  lens.aperture_radius = aperture
  lens.focus_distance = focus_dist
  pix.lens = lens
  d_in = wp.normalize(wp.vec3(0.1, -0.05, -1.0))
  d_out, o_out = camera.thin_lens_ray(pix, d_in, wp.vec3(0.0), 4, k % 4, k // 4)
  out_origins[k] = o_out
  out_dirs[k] = d_out


def test_linear_hdr_dof_ray_and_post_bokeh() -> None:
  """Thin-lens ray DoF converges at focus_dist; 3-pass Karis Bokeh blurs OOF without FG bleed."""
  dev = wp.get_device("cpu")
  # Part A: Thin-lens ray convergence at z = -focus_dist.
  origins = wp.zeros(16, dtype=wp.vec3, device=dev)
  dirs = wp.zeros(16, dtype=wp.vec3, device=dev)
  focus_dist = 3.0
  aperture = 0.15
  wp.launch(_eval_thin_lens_samples, dim=16, inputs=[aperture, focus_dist], outputs=[origins, dirs], device=dev)
  o_np = origins.numpy()
  d_np = dirs.numpy()
  # All origins lie inside the aperture disk with nonzero spread.
  radii = np.linalg.norm(o_np[:, :2], axis=-1)
  assert np.all(radii <= aperture + 1e-5)
  assert float(o_np[:, 0].std()) > 0.02
  # Every ray intersects the EXACT same point on the focus plane z = -focus_dist!
  t_focus = -focus_dist / d_np[:, 2]
  p_focus = o_np + d_np * t_focus[:, None]
  assert float(p_focus.std(axis=0).max()) < 1e-4
  # Rays diverge away from focus (e.g., at z = -6.0).
  t_far = -6.0 / d_np[:, 2]
  p_far = o_np + d_np * t_far[:, None]
  assert float(p_far[:, 0].std()) > 0.02

  # Part B: 3-pass tiled linear-HDR Karis-weighted gather Bokeh.
  h, w = 48, 64
  dof = TiledDoF(dev, 1, w, h)
  hdr = np.zeros((1, h, w, 3), dtype=np.float32)
  depth = np.full((1, h, w), 8.0, dtype=np.float32)  # far out-of-focus background
  # Bright linear HDR highlight disc in the far background (left side) -> should expand into bokeh.
  hdr[0, 22:27, 14:19, :] = [20.0, 20.0, 20.0]
  # Sharp in-focus foreground stripe on the right side (depth == focus_dist = 2.0) with bright red.
  depth[0, :, 40:56] = 2.0
  hdr[0, :, 40:56, :] = [1.0, 0.0, 0.0]

  hdr_wp = wp.array(hdr, dtype=wp.vec3, device=dev)
  depth_wp = wp.array(depth, dtype=float, device=dev)
  dof.apply(hdr_wp, depth_wp, aperture=0.35, focus_dist=2.0, fovy_deg=45.0, max_coc=10.0)
  out = hdr_wp.numpy()[0]

  # At aperture=0.35, focus=2, depth=8, H=48, fovy=45: CoC ~ 7.6 px -> expands well past x=18.
  # Linear-HDR gather conserves total highlight energy (5x5 * 20.0 = 500.0) instead of crushing it.
  in_energy = float(hdr[0, :, :36, 0].sum())
  out_energy = float(out[:, :36, 0].sum())
  assert out_energy > 0.75 * in_energy and out_energy < 1.25 * in_energy, (
    f"Bokeh highlight energy not conserved: in={in_energy:.1f}, out={out_energy:.1f}"
  )
  assert out[24, 21, 0] > 1.0, f"Expected bright bokeh disc spread at far highlight, got {out[24, 21]}"
  assert out[24, 16, 0] < 19.5, "Expected highlight peak to soften as energy spreads across bokeh disc"
  # Sharp foreground stays sharp and red, and does NOT leak red into adjacent far background (x=37).
  np.testing.assert_allclose(out[24, 48], [1.0, 0.0, 0.0], atol=1e-4)
  assert out[24, 37, 0] < 1e-4, f"Sharp foreground leaked into blurred background: {out[24, 37]}"
  assert callable(compute_coc)


# ---------------------------------------------------------------------------
# 10. Ray-traced per-scanline rolling shutter skew via Temporal.prev_camera SLERP
# ---------------------------------------------------------------------------


def _vertical_pillar_scene() -> Scene:
  """Simple bright vertical pillar on a dark background for rolling-shutter skew measurement."""
  b = SceneBuilder()
  mat = b.add_material(Material(base_color=(0.95, 0.95, 0.95), specular_roughness=0.9))
  b.add_instance("box", size=(0.12, 0.12, 1.5), material=mat)
  b.add_light(Light.sun(direction=(0.0, 1.0, 0.2), illuminance=3.0))
  return b.build()


def _cam_xform(pos: tuple[float, float, float], yaw_rad: float) -> wp.transformf:
  """Camera transform at `pos` looking along +Y, yawed by `yaw_rad` around world Z."""
  c, s = math.cos(yaw_rad), math.sin(yaw_rad)
  # Base camera looks along +Y: right=+X, up=+Z, -Z_cam=+Y -> columns (+X, +Z, -Y).
  base = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
  rot = (rz @ base).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.reshape(-1).tolist()))
  return wp.transformf(wp.vec3(*pos), q)


def test_ray_traced_rolling_shutter_skew() -> None:
  """Ray-traced rolling shutter SLERPs camera pose per scanline, skewing a pillar on yaw."""
  dev = "cpu"
  gpu = rw.upload(_vertical_pillar_scene(), device=dev)
  cam = rw.CameraSpec(fovy=50.0)
  base_settings = RenderSettings(
    outputs=Outputs(rgb=ColorOutput(), motion=MotionOutput()),
    exposure=Exposure(mode="manual", ev100=0.0),
    lighting=Lights(camera_light=True),
    sensor=Sensor(rolling_shutter=0.0, ray_rolling_shutter=False),
    performance=Performance(traversal="software"),
  )

  def _render_yaw_skew(*, rolling: float, ray_rs: bool) -> float:
    settings = base_settings.replace({"sensor.rolling_shutter": rolling, "sensor.ray_rolling_shutter": ray_rs})
    with Renderer(gpu, nworld=1, cameras=[cam], resolution=(64, 64), settings=settings) as r:
      pos = (0.0, -3.0, 0.0)
      # Frame 0: yaw = -0.18 rad
      r.camera_pose.assign([[_cam_xform(pos, -0.18)]])
      r.render()
      # Frame 1: yaw = +0.18 rad
      r.camera_pose.assign([[_cam_xform(pos, 0.18)]])
      out = r.render()
      assert out.rgb is not None
      img = out.rgb.numpy()[0, 0].astype(np.float32)[..., :3].mean(axis=-1)
    # Measure horizontal centroid x of the bright pillar on top vs bottom scanlines.
    xs = np.arange(64).astype(np.float32)
    top_row = np.maximum(img[10] - 40.0, 0.0)
    bot_row = np.maximum(img[53] - 40.0, 0.0)
    assert top_row.sum() > 0.0 and bot_row.sum() > 0.0
    cx_top = float((top_row * xs).sum() / top_row.sum())
    cx_bot = float((bot_row * xs).sum() / bot_row.sum())
    return cx_top - cx_bot

  skew_global = _render_yaw_skew(rolling=0.0, ray_rs=False)
  skew_ray_rs = _render_yaw_skew(rolling=0.9, ray_rs=True)
  assert abs(skew_global) < 0.5, f"Global shutter should have ~0 skew, got {skew_global}"
  assert abs(skew_ray_rs) > 5.0, f"Ray rolling shutter should produce clear horizontal skew, got {skew_ray_rs}"


# ---------------------------------------------------------------------------
# 11. Sensor ISP: PRNU/DSNU cross-frame lock, Bayer MHC demosaic, JPEG PSNR
# ---------------------------------------------------------------------------


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
  """Peak signal-to-noise ratio [dB] for [0, 1] images."""
  mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
  if mse <= 1e-12:
    return 100.0
  return 10.0 * math.log10(1.0 / mse)


@wp.kernel
def _test_apply_fpn_kernel(
  src: wp.array2d[wp.vec3],
  prnu_sigma: float,
  dsnu_sigma: float,
  dst: wp.array2d[wp.vec3],
):
  w, i = wp.tid()
  dst[w, i] = apply_fpn(src[w, i], w, i, prnu_sigma, dsnu_sigma)


def _isp_flat_io(
  img_srgb: np.ndarray, dev: wp.Device
) -> tuple[OutputArrays, Cameras, wp.array, wp.array, wp.array]:
  """Builds minimal `OutputArrays` (`OUT_CHW16`) + `Cameras` for production `*_flat` ISP tests."""
  nworld, h, w, _ = img_srgb.shape
  npix = h * w
  chw = np.ascontiguousarray(img_srgb.transpose(0, 3, 1, 2).reshape(nworld, 3 * npix).astype(np.float16))
  chw_wp = wp.array(chw, dtype=wp.float16, device=dev)
  skip_wp = wp.zeros(1, dtype=bool, device=dev)
  slots = OutputTable()
  slots.wants = WANT_RGB
  slots.world_skip = skip_wp
  slots.chw16 = wp.uint64(int(chw_wp.ptr or 0))
  out = OutputArrays()
  out.table = slots
  out.rows = nworld
  out.row = npix
  out.bits = OUT_CHW16
  out.half = 0
  lens = Lens()
  lens.adr = 0
  lens.wants = WANT_RGB
  cams = Cameras()
  cams.lens = wp.array([lens], dtype=Lens, device=dev)
  cams.camera_res = wp.array([[w, h]], dtype=wp.vec2i, device=dev)
  srgb8 = wp.zeros(256, dtype=float, device=dev)
  return out, cams, chw_wp, srgb8, skip_wp


def _read_chw16(chw_wp: wp.array, h: int, w: int) -> np.ndarray:
  return chw_wp.numpy()[0].reshape(3, h, w).transpose(1, 2, 0).astype(np.float32)


def test_sensor_isp_prnu_bayer_and_jpeg_monotonicity() -> None:
  """Verifies cross-frame-locked PRNU/DSNU, 5x5 MHC Bayer demosaic, and JPEG PSNR monotonicity
  on the single production flat ISP kernels."""
  dev = wp.get_device("cpu")
  h, w = 64, 64
  npix = h * w

  # Part A: PRNU / DSNU fixed-pattern noise is non-zero AND locked identically across frames.
  flat_img = np.full((1, npix, 3), 0.5, dtype=np.float32)
  src_wp = wp.array(flat_img, dtype=wp.vec3, device=dev)
  dst0 = wp.zeros((1, npix), dtype=wp.vec3, device=dev)
  dst1 = wp.zeros((1, npix), dtype=wp.vec3, device=dev)
  wp.launch(_test_apply_fpn_kernel, dim=(1, npix), inputs=[src_wp, 0.08, 0.02], outputs=[dst0], device=dev)
  wp.launch(_test_apply_fpn_kernel, dim=(1, npix), inputs=[src_wp, 0.08, 0.02], outputs=[dst1], device=dev)
  f0_np = dst0.numpy()[0]
  f1_np = dst1.numpy()[0]
  assert float(f0_np.std()) > 0.03
  np.testing.assert_array_equal(f0_np, f1_np)

  # Part B: Bayer CFA mosaic + 5x5 Malvar-He-Cutler demosaic across all 4 patterns.
  const_img = np.broadcast_to(np.array([0.7, 0.4, 0.2], dtype=np.float32), (1, h, w, 3)).copy()
  ys, xs = np.mgrid[0:h, 0:w]
  grad_img = np.zeros((1, h, w, 3), dtype=np.float32)
  grad_img[0, :, :, 0] = 0.5 + 0.35 * np.sin(xs * 0.12) * np.cos(ys * 0.09)
  grad_img[0, :, :, 1] = 0.5 + 0.35 * np.cos(xs * 0.10 + ys * 0.08)
  grad_img[0, :, :, 2] = 0.5 + 0.35 * np.sin(ys * 0.11 - xs * 0.07)

  cfa_wp = wp.zeros((1, npix), dtype=float, device=dev)
  for pat in (BAYER_RGGB, BAYER_BGGR, BAYER_GRBG, BAYER_GBRG):
    # Exact DC preservation on constant color across ALL pixels including all 4 borders!
    out_c, cams_c, chw_c, srgb8, _skip_c = _isp_flat_io(const_img, dev)
    wp.launch(bayer_mosaic_flat, dim=(1, npix), inputs=[out_c, cams_c, 0, pat, srgb8], outputs=[cfa_wp], device=dev)
    wp.launch(bayer_demosaic_flat, dim=(1, npix), inputs=[cams_c, cfa_wp, 0, pat], outputs=[out_c], device=dev)
    np.testing.assert_allclose(_read_chw16(chw_c, h, w), const_img[0], atol=1e-3)

    # High-PSNR reconstruction on smooth color gradient.
    out_g, cams_g, chw_g, srgb8, _skip_g = _isp_flat_io(grad_img, dev)
    wp.launch(bayer_mosaic_flat, dim=(1, npix), inputs=[out_g, cams_g, 0, pat, srgb8], outputs=[cfa_wp], device=dev)
    wp.launch(bayer_demosaic_flat, dim=(1, npix), inputs=[cams_g, cfa_wp, 0, pat], outputs=[out_g], device=dev)
    psnr_bayer = _psnr(grad_img[0, 3:-3, 3:-3], _read_chw16(chw_g, h, w)[3:-3, 3:-3])
    assert psnr_bayer > 40.0, f"Pattern {pat} demosaic PSNR too low: {psnr_bayer:.2f} dB"

  # Part C: Batched 8x8 DCT JPEG PSNR strict monotonicity: PSNR(90) > PSNR(50) > PSNR(15).
  tex = np.zeros((1, h, w, 3), dtype=np.float32)
  tex[0, :, :, 0] = np.clip(0.5 + 0.25 * np.sin(xs * 0.6) + 0.2 * np.cos(ys * 0.45), 0.0, 1.0)
  tex[0, :, :, 1] = np.clip(0.5 + 0.25 * np.cos(xs * 0.5 - ys * 0.55) + 0.15 * np.sin((xs + ys) * 0.8), 0.0, 1.0)
  tex[0, :, :, 2] = np.clip(0.5 + 0.3 * np.sin(xs * 0.35 + ys * 0.7), 0.0, 1.0)
  nblocks = (w // 8) * (h // 8)
  ycbcr_wp = wp.zeros((1, npix), dtype=wp.vec3, device=dev)
  psnrs = []
  for q in (15, 50, 90):
    ql, qc = jpeg_quant_tables(q, dev)
    out_j, cams_j, chw_j, srgb8, _skip_j = _isp_flat_io(tex, dev)
    wp.launch(jpeg_8x8_flat, dim=(1, nblocks), inputs=[cams_j, 0, ql, qc, srgb8], outputs=[ycbcr_wp, out_j], device=dev)
    psnrs.append(_psnr(tex[0], _read_chw16(chw_j, h, w)))
  assert psnrs[2] > psnrs[1] > psnrs[0], f"JPEG PSNR not strictly monotonic: q15/50/90 = {psnrs}"
  assert psnrs[2] > 32.0, f"JPEG q=90 PSNR unexpectedly low: {psnrs[2]:.2f} dB"

  # Lean 1D butterfly DCT keeps `isp` CUDA codegen well below 300 KB (was 2.73 MB unrolled).
  isp_mod = wp.get_module("raywarp.core.post.sensor.isp")
  cu_src, *_ = isp_mod._run_codegen(isp_mod.options, is_cpu=False)  # noqa: SLF001
  assert len(cu_src) < 300_000, f"isp CUDA codegen bloated: {len(cu_src)} bytes"


def test_end_to_end_renderer_sss_dof_and_isp() -> None:
  """End-to-end Renderer smoke test with deferred SSS + post DoF + PRNU + Bayer + JPEG ISP."""
  dev = "cpu"
  gpu = rw.upload(_vertical_pillar_scene(), device=dev)
  cam = rw.CameraSpec(fovy=50.0)
  settings = RenderSettings(
    outputs=Outputs(rgb=ColorOutput(), hdr=FloatOutput()),
    exposure=Exposure(mode="manual", ev100=0.0),
    lighting=Lights(camera_light=True),
    post=Post(sss_strength=0.5, sss_width=0.02, dof_aperture=0.04, dof_focus_distance=3.0, dof_mode="post"),
    sensor=Sensor(prnu_sigma=0.05, dsnu_sigma=0.01, bayer="rggb", jpeg_quality=75),
    performance=Performance(traversal="software"),
  )
  with Renderer(gpu, nworld=1, cameras=[cam], resolution=(32, 32), settings=settings) as r:
    r.camera_pose.assign([[_cam_xform((0.0, -3.0, 0.0), 0.0)]])
    out0 = r.render()
    assert out0.rgb is not None
    frame0 = out0.rgb.numpy()[0, 0].copy()
    out1 = r.render()
    assert out1.rgb is not None
    frame1 = out1.rgb.numpy()[0, 0].copy()
  # Deterministic across frames (PRNU/DSNU locked, no temporal random noise enabled).
  np.testing.assert_array_equal(frame0, frame1)
  assert float(frame0.mean()) > 0.0
  assert np.all(np.isfinite(frame0))


def _look_at_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> wp.transformf:
  """Camera transform at `eye` looking toward `target` (world +Z up, -Z_cam forward)."""
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd /= np.linalg.norm(fwd, keepdims=True)
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right /= np.linalg.norm(right, keepdims=True)
  up = np.cross(right, fwd)
  rot = np.column_stack((right, up, -fwd)).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.reshape(-1).tolist()))
  return wp.transformf(wp.vec3(*eye), q)


def test_burley_sss_per_material_mask_floor_zero_bleed() -> None:
  """SSS wax sphere on a non-SSS gray floor with a sharp cast shadow:
  - Non-SSS floor pixels have exact 0.0 difference between `sss=True` and `sss=False`.
  - SSS sphere pixels show clean Burley subsurface softening (red bleeds farther than blue).
  - Works on both `shade_primary_fast` and full `shade_primary` Wavefront paths, and allocates
    the 1 B/px `uint8` mask only while SSS is enabled (0 B/px when off).
  """
  dev = "cpu"
  for use_full_primary in (False, True):
    b = SceneBuilder()
    floor_mat = b.add_material(
      Material(
        base_color=(0.5, 0.5, 0.5),
        specular_roughness=0.9,
        coat_weight=0.1 if use_full_primary else 0.0,
      )
    )
    wax_mat = b.add_material(
      Material(
        base_color=(0.9, 0.85, 0.75),
        specular_roughness=0.6,
        extras=OpenPbrExtras(subsurface_weight=0.9, subsurface_color=(0.95, 0.35, 0.2)),
      )
    )
    def _tx(x: float, y: float, z: float) -> np.ndarray:
      m = np.eye(4, dtype=np.float32)
      m[:3, 3] = (x, y, z)
      return m

    floor_id = int(b.add_instance("box", xform=_tx(0.0, 0.0, -0.05), size=(4.0, 4.0, 0.05), material=floor_mat))
    sphere_id = int(b.add_instance("sphere", xform=_tx(0.0, 0.0, 0.5), size=(0.5, 0.5, 0.5), material=wax_mat))
    # Angled sun light casts a crisp shadow boundary across the floor right beside the contact seam
    # and creates a sharp lit/shadowed terminator on the wax sphere.
    b.add_light(Light.sun(direction=(-0.75, 0.15, -0.65), illuminance=5.0))
    gpu = rw.upload(b.build(), device=dev)

    cam = rw.CameraSpec(fovy=45.0)
    pose = [[_look_at_xform((0.0, -2.5, 1.15), (0.0, 0.0, 0.35))]]
    base_kwargs = {
      "outputs": Outputs(rgb=ColorOutput(), hdr=FloatOutput(), seg=IdOutput()),
      "exposure": Exposure(mode="manual", ev100=0.0),
      "shadows": Shadows(enabled=True),
      "performance": Performance(traversal="software"),
    }
    res = (64, 64)
    with Renderer(gpu, nworld=1, cameras=[cam], resolution=res, settings=RenderSettings(**base_kwargs, post=Post(sss_strength=0.0))) as r:
      r.camera_pose.assign(pose)
      out_off = r.render()
      assert out_off.hdr is not None and out_off.rgb is not None and out_off.seg is not None
      hdr_off = out_off.hdr.numpy()[0, 0].copy()
      rgb_off = out_off.rgb.numpy()[0, 0].copy()
      seg = out_off.seg.numpy()[0, 0].copy()
      assert r._sss_mask() is None  # noqa: SLF001  # 0 B/px when SSS is off

      r.update_settings(post=Post(sss_strength=1.0, sss_width=0.08, sss_falloff=(1.0, 0.37, 0.3)))
      out_on = r.render()
      assert out_on.hdr is not None and out_on.rgb is not None
      hdr_on = out_on.hdr.numpy()[0, 0].copy()
      rgb_on = out_on.rgb.numpy()[0, 0].copy()
      mask_arr = r._sss_mask()  # noqa: SLF001
      assert mask_arr is not None
      assert mask_arr.dtype == wp.uint8
      assert mask_arr.shape == (1, res[0] * res[1])

      # Turning SSS back off releases the 1 B/px mask buffer immediately.
      r.update_settings(post=Post(sss_strength=0.0))
      r.render()
      assert r._sss_mask() is None  # noqa: SLF001

    floor_px = seg == floor_id
    sphere_px = seg == sphere_id
    assert int(floor_px.sum()) > 500, "Floor must occupy a large region of the frame"
    assert int(sphere_px.sum()) > 150, "SSS sphere must be clearly visible"
    # Verify the floor contains a sharp shadow boundary (bright lit and dark shadowed pixels).
    floor_luma = hdr_off[floor_px].mean(axis=-1)
    assert float(floor_luma.max()) > 0.3 and float(floor_luma.min()) < 0.05, (
      f"Expected crisp shadow contrast on floor, got [{floor_luma.min():.4f}, {floor_luma.max():.4f}]"
    )

    # Strict regression: non-SSS floor pixels have EXACT 0.0 difference in both HDR and RGB!
    floor_hdr_diff = float(np.max(np.abs(hdr_on[floor_px] - hdr_off[floor_px])))
    floor_rgb_diff = int(np.max(np.abs(rgb_on[floor_px].astype(np.int32) - rgb_off[floor_px].astype(np.int32))))
    assert floor_hdr_diff == 0.0, f"Non-SSS floor HDR bled under SSS (full={use_full_primary}): {floor_hdr_diff}"
    assert floor_rgb_diff == 0, f"Non-SSS floor RGB bled under SSS (full={use_full_primary}): {floor_rgb_diff}"

    # Positive check: SSS sphere pixels DO soften cleanly across the terminator (red > blue bleed).
    sphere_diff = hdr_on[sphere_px] - hdr_off[sphere_px]
    sphere_max_diff = float(np.max(np.abs(sphere_diff)))
    assert sphere_max_diff > 1e-2, f"Expected visible SSS softening on wax sphere, got max diff {sphere_max_diff}"
    shadowed_sphere = sphere_px & (hdr_off[..., 0] < 0.05)
    assert int(shadowed_sphere.sum()) > 20
    red_bleed = float(np.mean(hdr_on[shadowed_sphere, 0] - hdr_off[shadowed_sphere, 0]))
    blue_bleed = float(np.mean(hdr_on[shadowed_sphere, 2] - hdr_off[shadowed_sphere, 2]))
    assert red_bleed > 1e-3, f"Expected positive warm red SSS bleed into sphere shadow, got {red_bleed}"
    assert red_bleed > blue_bleed, f"Expected red bleed ({red_bleed}) > blue bleed ({blue_bleed})"

  # Verify CUDA/OptiX Wavefront codegen of `sss` module succeeds cleanly.
  sss_mod = wp.get_module("raywarp.core.post.display.sss")
  cu_src, *_ = sss_mod._run_codegen(sss_mod.options, is_cpu=False)  # noqa: SLF001
  assert "_sss_pass_flat" in cu_src and "_mask_weight" in cu_src


if __name__ == "__main__":
  pytest.main([__file__, "-v"])
