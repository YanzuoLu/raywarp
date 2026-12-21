"""Shared blocker-distance contact-hardening penumbra helpers (`shadows.filter="penumbra"`).

Provides the single source of truth for:
- IGN spatial blue-noise + temporal R2 sample coordinates (`ign_blue_noise_uv`),
- Solid-angle weighted area / sun-disc / finite-bulb shadow ray generation (`soft_sample_ray`),
- Blocker-distance screen-space penumbra radius calculation (`penumbra_px`),
- Compact 12 B/px buffer bit-packing (`pack_vis_rgb8`, `unpack_vis_rgb8`, `pack_rgb9e5`,
  `unpack_rgb9e5`, `pack_geom_meta`, `pack_soft_meta`) matching `rich_post`.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels.abi.rays import UNBOUNDED_SHADOW_DIST
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.materials import texture
from raywarp.core.shade.materials.octahedral import oct_encode

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Bit flags for Wavefront per-pixel penumbra state accumulation (`ShadowBatch.soft_state_bits`).
SOFT_BIT_ANY: Final = 1 << 0
SOFT_BIT_LIT: Final = 1 << 1
SOFT_BIT_DARK: Final = 1 << 2


@wp.func(inline=True)
def pack_vis_rgb8(v: wp.vec3) -> wp.uint32:
  """Packs RGB visibility in `[0, 1]^3` into 24 bits of a `uint32`."""
  r = wp.uint32(wp.clamp(int(v[0] * 255.0 + 0.5), 0, 255))
  g = wp.uint32(wp.clamp(int(v[1] * 255.0 + 0.5), 0, 255))
  b = wp.uint32(wp.clamp(int(v[2] * 255.0 + 0.5), 0, 255))
  return r | (g << wp.uint32(8)) | (b << wp.uint32(16))


@wp.func(inline=True)
def unpack_vis_rgb8(u: wp.uint32) -> wp.vec3:
  """Unpacks 24-bit RGB8 visibility to `[0, 1]^3`."""
  return wp.vec3(
    float(u & wp.uint32(255)) * wp.static(1.0 / 255.0),
    float((u >> wp.uint32(8)) & wp.uint32(255)) * wp.static(1.0 / 255.0),
    float((u >> wp.uint32(16)) & wp.uint32(255)) * wp.static(1.0 / 255.0),
  )


@wp.func(inline=True)
def pack_rgb9e5(v: wp.vec3) -> wp.uint32:
  """Packs non-negative HDR RGB into OpenGL `RGB9_E5` (`uint32`, range `[0, 65408]`)."""
  r = wp.clamp(v[0], 0.0, 65408.0)
  g = wp.clamp(v[1], 0.0, 65408.0)
  b = wp.clamp(v[2], 0.0, 65408.0)
  mx = wp.max(r, wp.max(g, b))
  if mx <= 1.0e-12:
    return wp.uint32(0)
  e = wp.clamp(int(wp.floor(wp.log2(mx))) + 16, 0, 31)
  inv = wp.exp(float(24 - e) * wp.static(0.6931471805599453))
  if int(mx * inv + 0.5) >= 512 and e < 31:
    e = e + 1
    inv = inv * 0.5
  mr = wp.uint32(wp.clamp(int(r * inv + 0.5), 0, 511))
  mg = wp.uint32(wp.clamp(int(g * inv + 0.5), 0, 511))
  mb = wp.uint32(wp.clamp(int(b * inv + 0.5), 0, 511))
  return mr | (mg << wp.uint32(9)) | (mb << wp.uint32(18)) | (wp.uint32(e) << wp.uint32(27))


@wp.func(inline=True)
def unpack_rgb9e5(u: wp.uint32) -> wp.vec3:
  """Unpacks shared-exponent RGB9E5 (`uint32`) to linear HDR `vec3`."""
  if u == wp.uint32(0):
    return wp.vec3(0.0)
  e = int((u >> wp.uint32(27)) & wp.uint32(31))
  scale = wp.exp(float(e - 24) * wp.static(0.6931471805599453))
  mr = float(u & wp.uint32(511))
  mg = float((u >> wp.uint32(9)) & wp.uint32(511))
  mb = float((u >> wp.uint32(18)) & wp.uint32(511))
  return wp.vec3(mr * scale, mg * scale, mb * scale)


@wp.func(inline=True)
def pack_geom_meta(normal: wp.vec3, hit_dist: float) -> wp.uint32:
  """Packs `oct12_n[0..11] | logz10[12..21]` into the lower 22 bits of `soft_meta`."""
  uv = oct_encode(normal)
  qx = wp.uint32(wp.clamp(int((uv[0] * 0.5 + 0.5) * 63.0 + 0.5), 0, 63))
  qy = wp.uint32(wp.clamp(int((uv[1] * 0.5 + 0.5) * 63.0 + 0.5), 0, 63))
  lz = wp.clamp(wp.log2(wp.max(hit_dist, 1.0e-4)), -10.0, 14.0)
  qz = wp.uint32(wp.clamp(int((lz + 10.0) * wp.static(1023.0 / 24.0) + 0.5), 0, 1023))
  return (qz << wp.uint32(12)) | (qy << wp.uint32(6)) | qx


@wp.func(inline=True)
def pack_soft_meta(geom_meta: wp.uint32, pen_px: float, soft_state: int) -> wp.uint32:
  """Combines 22-bit `geom_meta`, 8-bit `pen_px` in `[0, 4]`, and 2-bit `soft_state`."""
  qpen = wp.uint32(wp.clamp(int(pen_px * wp.static(255.0 / 4.0) + 0.5), 0, 255))
  return (wp.uint32(soft_state) << wp.uint32(30)) | (qpen << wp.uint32(22)) | (geom_meta & wp.uint32(0x3FFFFF))


@wp.func(inline=True)
def ign_blue_noise_uv(px: int, py: int, light_idx: int, tframe: int) -> tuple[float, float]:
  """Spatial Interleaved Gradient Noise + pure temporal R2 Cranley-Patterson rotation."""
  tf_f = float(tframe & 1023)
  fx = float(px) + 5.588238 * float(light_idx)
  fy = float(py) + 7.123456 * float(light_idx)
  p0 = 0.06711056 * fx + 0.00583715 * fy
  g0 = 52.9829189 * (p0 - wp.floor(p0))
  u0_r = (g0 - wp.floor(g0)) + 0.7548776662 * tf_f
  u0 = u0_r - wp.floor(u0_r)
  p1 = 0.06711056 * (fx + 11.3) + 0.00583715 * (fy + 19.7)
  g1 = 52.9829189 * (p1 - wp.floor(p1))
  u1_r = (g1 - wp.floor(g1)) + 0.5698402910 * tf_f
  u1 = u1_r - wp.floor(u1_r)
  return u0, u1


@wp.func(inline=True)
def soft_sample_ray(
  area_on: bool,
  is_area: bool,
  is_dir: bool,
  light: punctual.Light,
  al: area_lights.AreaLight,
  sh_origin: wp.vec3,
  normal: wp.vec3,
  l_dir: wp.vec3,
  u0: float,
  u1: float,
) -> tuple[bool, wp.vec3, float, float, float, float]:
  """Builds one blue-noise shadow ray for an area, sun-disc, or finite-radius punctual light.

  Returns `(do_trace, r_dir, r_max_d, d_lit, r_l, ray_w)`:
  - `ray_w == 0.0`: area sample below receiver horizon (skipped in weighted average).
  - `ray_w > 0.0` and `not do_trace`: unoccluded trivial sample (`vis = vec3(1.0)`).
  - `ray_w > 0.0` and `do_trace`: trace `(sh_origin, r_dir, r_max_d)` for `(vis_k, t_blk)`.
  """
  r_dir = l_dir
  r_max_d = wp.static(UNBOUNDED_SHADOW_DIST)
  d_lit = float(1.0)
  r_l = float(0.0)
  ray_w = float(1.0)
  do_r = bool(True)
  if area_on and is_area:
    if al.shape == wp.static(area_lights.SHAPE_RECT):
      base_v = al.center - sh_origin
      d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
      to_t = (
        base_v
        + al.axis_x * ((2.0 * u0 - 1.0) * al.half[0])
        + al.axis_y * ((2.0 * u1 - 1.0) * al.half[1])
      )
      r_l = 0.5 * (al.half[0] + al.half[1])
    else:
      base_v = al.center - sh_origin
      d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
      to_t = area_lights.sample_curved(al, sh_origin, wp.vec2(u0, u1)) - sh_origin
      r_l = wp.where(al.shape == wp.static(area_lights.SHAPE_DISK), 0.5 * (al.half[0] + al.half[1]), wp.max(al.radius, al.half[0]))
    d2 = wp.dot(to_t, to_t)
    if d2 <= 1.0e-12:
      return False, l_dir, 0.0, 0.0, r_l, 1.0
    d_lit = wp.sqrt(d2)
    r_dir = to_t / d_lit
    cos_r = wp.dot(r_dir, normal)
    if cos_r <= 0.0:
      return False, r_dir, 0.0, d_lit, r_l, 0.0
    r_max_d = d_lit * wp.static(area_lights.SHADOW_END)
    if al.shape == wp.static(area_lights.SHAPE_RECT):
      s_d = d2_ref / wp.max(d2, 1.0e-12)
      ray_w = cos_r * s_d * wp.sqrt(s_d)
    else:
      ray_w = area_lights.curved_weight(al, cos_r, r_dir, d2, d2_ref)
  elif is_dir:
    r_l = light.radius
    one_m_c = 1.0 - wp.cos(light.radius)
    t1, t2 = texture.orthonormal_basis(l_dir)
    phi = wp.static(2.0 * wp.pi) * u1
    cos_t = 1.0 - u0 * one_m_c
    sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
    r_dir = l_dir * cos_t + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * sin_t
    do_r = wp.dot(r_dir, normal) > 0.0
  else:
    r_l = light.radius
    axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l_dir)
    t1, t2 = texture.orthonormal_basis(axis)
    phi = wp.static(2.0 * wp.pi) * u1
    rad_s = light.radius * wp.sqrt(u0)
    to_t = (light.pos - sh_origin) + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * rad_s
    d_lit = wp.length(to_t)
    if d_lit <= 1.0e-6:
      do_r = False
    else:
      r_dir = to_t / d_lit
      r_max_d = d_lit * wp.static(area_lights.SHADOW_END)
  return do_r, r_dir, r_max_d, d_lit, r_l, ray_w


@wp.func(inline=True)
def penumbra_px(
  vis_k: wp.vec3,
  t_blk: float,
  is_dir: bool,
  d_lit: float,
  r_l: float,
  hit_cone: float,
) -> tuple[float, float]:
  """Returns `(pen_px, occ_w)` from visibility `vis_k` and world blocker distance `t_blk`."""
  vk_hi = wp.max(vis_k[0], wp.max(vis_k[1], vis_k[2]))
  if vk_hi >= 0.999:
    return 0.0, 0.0
  occ_w = 1.0 - vk_hi
  pen = float(1.5)
  if t_blk >= 0.0:
    w_pen = wp.where(is_dir, t_blk * r_l, r_l * t_blk / wp.max(d_lit - t_blk, 0.08 * d_lit))
    pen = wp.clamp(w_pen / wp.max(hit_cone, 1.0e-5), 0.0, 4.0)
  return pen, occ_w
