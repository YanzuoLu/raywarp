"""Batched Warp SVGF temporal-spatial denoiser (`post.denoiser="svgf"`): Schied et al. (2017)
with demodulated diffuse irradiance (`E_diff`), separate specular radiance (`E_spec`) with
virtual-point parallax reprojection (`t_refl`), and joint RTAO scalar filtering.

Pipeline per frame and camera (100 % CUDA-graph capturable, zero host sync):
1. `svgf_reproject`: temporal reprojection using `motion`, `flow_status`, `prev_seg`, `prev_depth`,
   `prev_normal_oct`, and 2x2 bilinear tap consistency; specular uses virtual-point reprojection
   via `t_refl` when valid and falls back to surface motion; respects per-world
   `Temporal.reset_history[w]` for zero-ghosting RL episode resets.
2. `svgf_atrous`: `post.svgf_passes` (1..5, steps 1, 2, 4, 8, 16) variance-guided 5x5 cubic
   B-spline a-trous passes with fused pass-0 spatial variance bootstrap (executed only when
   `hist_len < 4` or `spec_len < 4` on rough surfaces, skipping smooth mirrors `roughness <= 0.08`
   and avoiding any steady-state full-screen copy), pass-1 history feedback, and fused final-pass
   remodulation + RTAO modulation + signed residual preservation directly into `out.hdr`.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import warp as wp

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

from raywarp._base.types import ProjectionType
from raywarp.core.kernels import ambient
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_DEPTH,
  OUT_DIRECT,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_ROUGHNESS,
  FlowStatus,
)
from raywarp.core.kernels.abi.structs import (
  WANT_RGB,
  Cameras,
  EnvironmentArrays,
  OutputArrays,
  i32s,
  skipped,
  u8s,
  u32s,
)
from raywarp.core.kernels.abi.tables import batched1d, exposure_at
from raywarp.core.kernels.display import out_on, store_hdr, write_display
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.display.helpers import read_scalar as _read_scalar
from raywarp.core.post.display.helpers import read_vec3 as _read_vec3
from raywarp.core.post.grading import color, transform
from raywarp.core.post.temporal.state import Temporal, previous_pixel, read_motion
from raywarp.core.shade.materials import brdf, octahedral
from raywarp.core.trace.rays import camera

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4})

# Temporal & spatial filter constants (Schied et al. 2017).
_MAX_HIST_LEN: Final = 64
_MOMENT_ALPHA_FLOOR: Final = 0.2
_DEPTH_REL_TOL: Final = 0.1
_NORMAL_COS_TOL: Final = 0.9
_BOOTSTRAP_LEN: Final = 4
_MIRROR_ROUGHNESS: Final = 0.08
_SIGMA_N_DIFF: Final = 128.0
_SIGMA_L_DIFF: Final = 4.0
_SIGMA_L_SPEC: Final = 4.0
_SIGMA_Z: Final = 2.0
@wp.func(inline=True)
def _atrous_w(k: int) -> float:
  """5-tap cubic B-spline weight `[1/16, 1/4, 3/8, 1/4, 1/16]` for offset `k` in `-2..2`."""
  ak = wp.abs(k)
  return wp.where(ak == 0, 0.375, wp.where(ak == 1, 0.25, 0.0625))


@wp.func(inline=True)
def _gauss_w(k: int) -> float:
  """3-tap Gaussian weight `[1/4, 1/2, 1/4]` for offset `k` in `-1..1`."""
  return wp.where(k == 0, 0.5, 0.25)


@wp.func(inline=True)
def _pow32(x: float) -> float:
  """Computes `x**32` via 5 squarings (avoids `powf` overhead)."""
  x2 = x * x
  x4 = x2 * x2
  x8 = x4 * x4
  x16 = x8 * x8
  return x16 * x16


@wp.func(inline=True)
def _pow128(x: float) -> float:
  """Computes `x**128` via 7 squarings (matches `_SIGMA_N_DIFF = 128`)."""
  x32 = _pow32(x)
  x64 = x32 * x32
  return x64 * x64


@wp.struct
class _ReprojSample:
  """2x2 bilinear reprojection accumulators for diffuse, specular, RTAO and moments."""

  diff: wp.vec3
  spec: wp.vec3
  ao: float
  m_diff: wp.vec2
  m_spec: wp.vec2
  hlen: float
  slen: float
  w_sum: float


@wp.struct
class _SpecReproj:
  """2x2 bilinear virtual-point specular reprojection accumulators."""

  spec: wp.vec3
  m_spec: wp.vec2
  slen: float
  w_sum: float


@wp.struct
class _AtrousResult:
  """Filtered diffuse, specular, RTAO and propagated variances from one a-trous pass."""

  diff: wp.vec3
  spec: wp.vec3
  ao: float
  var_diff: float
  var_spec: float


@wp.func
def _unit_normal(
  # In:
  out: OutputArrays,
  w: int,
  adr: int,
) -> wp.vec3:
  """Reads pixel `adr`'s shading normal normalized to unit length."""
  raw = _read_vec3(out, wp.static(OUT_NORMAL), out.table.normal, out.table.normal16, w, adr)
  n2 = wp.length_sq(raw)
  return wp.where(n2 > 1.0e-12, raw * (1.0 / wp.sqrt(wp.max(n2, 1.0e-12))), wp.vec3(0.0, 0.0, 1.0))


@wp.func(inline=True)
def _pack_mat(
  # In:
  albedo: wp.vec3,
  roughness: float,
) -> wp.uint32:
  """Packs `(diffuse_albedo, roughness)` into 4 uint8 channels for DR material-swap rejection."""
  r = wp.uint32(wp.clamp(albedo[0], 0.0, 1.0) * 255.0 + 0.5)
  g = wp.uint32(wp.clamp(albedo[1], 0.0, 1.0) * 255.0 + 0.5)
  b = wp.uint32(wp.clamp(albedo[2], 0.0, 1.0) * 255.0 + 0.5)
  k = wp.uint32(wp.clamp(roughness, 0.0, 1.0) * 255.0 + 0.5)
  return r | (g << wp.uint32(8)) | (b << wp.uint32(16)) | (k << wp.uint32(24))


@wp.func(inline=True)
def _mat_consistent(
  # In:
  cur: wp.uint32,
  prev: wp.uint32,
) -> bool:
  """Whether packed `(albedo, roughness)` matches (rejects material/texture/roughness DR)."""
  m = wp.uint32(0xFF)
  dr = wp.abs(int(cur & m) - int(prev & m))
  dg = wp.abs(int((cur >> wp.uint32(8)) & m) - int((prev >> wp.uint32(8)) & m))
  db = wp.abs(int((cur >> wp.uint32(16)) & m) - int((prev >> wp.uint32(16)) & m))
  dk = wp.abs(int((cur >> wp.uint32(24)) & m) - int((prev >> wp.uint32(24)) & m))
  return dr <= 20 and dg <= 20 and db <= 20 and dk <= 26


@wp.func
def _tap_consistent(
  # In:
  seg: int,
  depth: float,
  normal: wp.vec3,
  cur_mat: wp.uint32,
  tap_seg: int,
  tap_depth: float,
  tap_normal_oct: wp.uint32,
  tap_mat: wp.uint32,
  tap_len: int,
) -> bool:
  """Whether a previous-frame tap matches segment, depth, normal and packed material."""
  if tap_len <= 0 or tap_seg != seg or tap_depth <= 0.0:
    return False
  if not _mat_consistent(cur_mat, tap_mat):
    return False
  if wp.abs(depth - tap_depth) > wp.static(_DEPTH_REL_TOL) * wp.max(depth, tap_depth) + 1.0e-3:
    return False
  tn = octahedral.unpack_unit(tap_normal_oct)
  return wp.dot(normal, tn) >= wp.static(_NORMAL_COS_TOL)


@wp.func(inline=True)
def _pack_v4(c: wp.vec3, w_val: float) -> wp.vec4:
  """Packs `(rgb, w_val)` into a single 128-bit coalesced `vec4`."""
  return wp.vec4(c[0], c[1], c[2], w_val)


@wp.func(inline=True)
def _v4_rgb(v: wp.vec4) -> wp.vec3:
  """Extracts `.xyz` from a packed `vec4`."""
  return wp.vec3(v[0], v[1], v[2])


@wp.func
def _sample_surface_history(
  # In:
  w: int,
  cam_adr: int,
  width: int,
  height: int,
  p_prev: wp.vec2,
  seg: int,
  depth: float,
  n: wp.vec3,
  cur_mat: wp.uint32,
  prev_diff: wp.array2d[wp.vec4],
  prev_spec: wp.array2d[wp.vec3],
  prev_ao: wp.array2d[wp.float16],
  prev_m_diff: wp.array2d[wp.vec2],
  prev_m_spec: wp.array2d[wp.vec2],
  prev_hist_len: wp.array2d[wp.uint8],
  prev_geom: wp.array2d[wp.vec4ui],
  rtao_on: int,
) -> _ReprojSample:
  """2x2 bilinear tap-consistent fetch of surface-point history (128-bit coalesced)."""
  r = _ReprojSample()
  if p_prev[0] < 0.0 or p_prev[1] < 0.0 or p_prev[0] >= float(width) or p_prev[1] >= float(height):
    return r
  q = p_prev - wp.vec2(0.5, 0.5)
  x0 = int(wp.floor(q[0]))
  y0 = int(wp.floor(q[1]))
  fx = q[0] - float(x0)
  fy = q[1] - float(y0)
  for dy in range(2):
    ty = y0 + dy
    wy = wp.where(dy == 0, 1.0 - fy, fy)
    for dx in range(2):
      tx = x0 + dx
      wx = wp.where(dx == 0, 1.0 - fx, fx)
      if tx >= 0 and tx < width and ty >= 0 and ty < height:
        tadr = cam_adr + ty * width + tx
        tlen = int(prev_hist_len[w, tadr])
        if tlen > 0:
          g = prev_geom[w, tadr]
          pd4 = prev_diff[w, tadr]
          if _tap_consistent(seg, depth, n, cur_mat, int(g[0]) - 1, pd4[3], g[1], g[2], tlen):
            bw = wx * wy
            r.diff += _v4_rgb(pd4) * bw
            r.spec += prev_spec[w, tadr] * bw
            if rtao_on != 0:
              r.ao += float(prev_ao[w, tadr]) * bw
            r.m_diff += prev_m_diff[w, tadr] * bw
            r.m_spec += prev_m_spec[w, tadr] * bw
            r.hlen += float(tlen) * bw
            r.slen += float(int(g[3])) * bw
            r.w_sum += bw
  return r


@wp.func
def _sample_virtual_spec_history(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  cams: Cameras,
  w: int,
  cam: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  seg: int,
  depth: float,
  n: wp.vec3,
  cur_mat: wp.uint32,
  t_refl: float,
  prev_diff: wp.array2d[wp.vec4],
  prev_spec: wp.array2d[wp.vec3],
  prev_m_spec: wp.array2d[wp.vec2],
  prev_geom: wp.array2d[wp.vec4ui],
) -> _SpecReproj:
  """Virtual-point parallax reprojection for specular reflections using hit distance `t_refl`."""
  r = _SpecReproj()
  if not (t_refl > 0.0) or not wp.isfinite(t_refl):
    return r
  if cams.ray_origin.shape[0] > 0:
    return r
  adr = cam_adr + y * width + x
  pos = _read_vec3(out, wp.static(OUT_POSITION), out.table.position, out.table.position16, w, adr)
  pix = camera.pixel_at(cams, out, True, w, cam, x, y)
  if pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    ray_dir = camera.headlight_dir(pix)
  else:
    to_p = pos - pix.pos
    to_p_len = wp.length(to_p)
    if to_p_len <= 1.0e-5:
      return r
    ray_dir = to_p * (1.0 / to_p_len)
  p_virt = pos + ray_dir * t_refl
  prev_pix = previous_pixel(tmp, pix, w)
  p_cam = wp.transpose(prev_pix.rot) @ (p_virt - prev_pix.pos)
  if camera.view_depth(prev_pix.lens, p_cam) <= wp.max(prev_pix.lens.znear, 0.0):
    return r
  uv_virt, ok_virt = camera.project(prev_pix, camera.frustum(prev_pix), p_cam)
  if not ok_virt or uv_virt[0] < 0.0 or uv_virt[1] < 0.0 or uv_virt[0] >= float(width) or uv_virt[1] >= float(height):
    return r
  qv = uv_virt - wp.vec2(0.5, 0.5)
  vx0 = int(wp.floor(qv[0]))
  vy0 = int(wp.floor(qv[1]))
  vfx = qv[0] - float(vx0)
  vfy = qv[1] - float(vy0)
  for dy in range(2):
    ty = vy0 + dy
    wy = wp.where(dy == 0, 1.0 - vfy, vfy)
    for dx in range(2):
      tx = vx0 + dx
      wx = wp.where(dx == 0, 1.0 - vfx, vfx)
      if tx >= 0 and tx < width and ty >= 0 and ty < height:
        tadr = cam_adr + ty * width + tx
        g = prev_geom[w, tadr]
        tslen = int(g[3])
        if tslen > 0:
          p_depth = prev_diff[w, tadr][3]
          if _tap_consistent(seg, depth, n, cur_mat, int(g[0]) - 1, p_depth, g[1], g[2], tslen):
            bw = wx * wy
            r.spec += prev_spec[w, tadr] * bw
            r.m_spec += prev_m_spec[w, tadr] * bw
            r.slen += float(tslen) * bw
            r.w_sum += bw
  return r


@wp.func
def _spatial_3x3_means(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  rtao_raw: wp.array2d[wp.float16],
  rtao_on: int,
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  seg: int,
) -> tuple[wp.vec3, wp.vec3, float, float]:
  """3x3 same-segment current-frame averages `(diff_mean, spec_mean, ao_mean, count)` for coherent
  lighting/DR/shadow-disocclusion history rejection (immune to single-pixel 1-spp MC noise)."""
  sd = wp.vec3(0.0)
  ss = wp.vec3(0.0)
  sao = float(0.0)
  cnt = float(0.0)
  for ky in range(-1, 2):
    ny = wp.clamp(y + ky, 0, height - 1)
    for kx in range(-1, 2):
      nx = wp.clamp(x + kx, 0, width - 1)
      nadr = cam_adr + ny * width + nx
      if i32s(out, out.table.seg)[w, nadr] == seg:
        sd += color.sanitize_hdr(tmp.diffuse_irrad[w, nadr])
        ss += color.sanitize_hdr(tmp.specular_rad[w, nadr])
        if rtao_on != 0:
          sao += float(rtao_raw[w, nadr])
        cnt += 1.0
  inv = 1.0 / wp.max(cnt, 1.0)
  return sd * inv, ss * inv, sao * inv, cnt


@wp.func(inline=True)
def _radiance_shifted(
  # In:
  cur: wp.vec3,
  sp: wp.vec3,
  prev: wp.vec3,
  prev_m: wp.vec2,
  rel_thresh: float,
  sigma_k: float,
) -> bool:
  """Whether both the current pixel and its 3x3 same-segment neighborhood shifted coherently from
  temporal history (immune to sharp static highlights/edges and single-pixel 1-spp MC noise)."""
  rgb_diff = wp.min(wp.length(cur - prev), wp.length(sp - prev))
  rgb_scale = wp.max(wp.max(wp.length(sp), wp.length(prev)), 0.05)
  if rgb_diff <= rel_thresh * rgb_scale:
    return False
  l_cur = wp.clamp(color.luminance(cur), 0.0, 1.0e9)
  l_sp = wp.clamp(color.luminance(sp), 0.0, 1.0e9)
  l_prev = wp.clamp(color.luminance(prev), 0.0, 1.0e9)
  prev_sigma = wp.sqrt(wp.max(prev_m[1] - prev_m[0] * prev_m[0], 0.0))
  lum_delta = wp.min(wp.abs(l_cur - l_prev), wp.abs(l_sp - l_prev)) + 0.5 * rgb_diff
  return lum_delta > wp.max(sigma_k * prev_sigma, (rel_thresh - 0.1) * wp.max(l_sp, l_prev) + 0.04)


@wp.func
def _blend_diffuse(
  # In:
  diff_cur: wp.vec3,
  ao_cur: float,
  surf: _ReprojSample,
  svgf_alpha: float,
) -> tuple[wp.vec3, float, wp.vec2, float, int]:
  """Temporally blends current diffuse irradiance, RTAO and luminance moments with history."""
  l_d = wp.clamp(color.luminance(diff_cur), 0.0, 1.0e9)
  m_d_cur = wp.vec2(l_d, l_d * l_d)
  if surf.w_sum <= 1.0e-4:
    return diff_cur, ao_cur, m_d_cur, 0.0, 1
  inv_w = 1.0 / surf.w_sum
  hlen = wp.min(int(wp.floor(surf.hlen * inv_w + 0.5)) + 1, wp.static(_MAX_HIST_LEN))
  a_c = wp.max(svgf_alpha, 1.0 / float(hlen))
  a_m = wp.max(wp.static(_MOMENT_ALPHA_FLOOR), 1.0 / float(hlen))
  d_val = (surf.diff * inv_w) * (1.0 - a_c) + diff_cur * a_c
  ao_val = (surf.ao * inv_w) * (1.0 - a_c) + ao_cur * a_c
  m_d = (surf.m_diff * inv_w) * (1.0 - a_m) + m_d_cur * a_m
  return d_val, ao_val, m_d, wp.max(m_d[1] - m_d[0] * m_d[0], 0.0), hlen


@wp.func
def _blend_spec(
  # In:
  spec_cur: wp.vec3,
  s_prev: wp.vec3,
  ms_prev: wp.vec2,
  prev_len: float,
  svgf_alpha: float,
) -> tuple[wp.vec3, wp.vec2, float, int]:
  """Temporally blends current specular sample with reprojected history and luminance moments."""
  l_s = wp.clamp(color.luminance(spec_cur), 0.0, 1.0e9)
  m_s_cur = wp.vec2(l_s, l_s * l_s)
  slen = wp.min(int(wp.floor(prev_len + 0.5)) + 1, wp.static(_MAX_HIST_LEN))
  a_c = wp.max(svgf_alpha, 1.0 / float(slen))
  a_m = wp.max(wp.static(_MOMENT_ALPHA_FLOOR), 1.0 / float(slen))
  spec = s_prev * (1.0 - a_c) + spec_cur * a_c
  m_s = ms_prev * (1.0 - a_m) + m_s_cur * a_m
  var_s = wp.max(m_s[1] - m_s[0] * m_s[0], 0.0)
  return spec, m_s, var_s, slen


@wp.func
def _resolve_spec_temporal(
  # In:
  spec_cur: wp.vec3,
  sp_spec: wp.vec3,
  sp_cnt: float,
  virt: _SpecReproj,
  surf: _ReprojSample,
  svgf_alpha: float,
) -> tuple[wp.vec3, wp.vec2, float, int]:
  """Selects virtual or surface specular history and rejects coherently shifted DR/shadow taps."""
  if virt.w_sum > 1.0e-4:
    inv_vw = 1.0 / virt.w_sum
    vs_prev = virt.spec * inv_vw
    vms_prev = virt.m_spec * inv_vw
    vlen = virt.slen * inv_vw
    if not (
      vlen >= float(wp.static(_BOOTSTRAP_LEN))
      and sp_cnt >= 3.0
      and _radiance_shifted(spec_cur, sp_spec, vs_prev, vms_prev, 0.55, 4.0)
    ):
      return _blend_spec(spec_cur, vs_prev, vms_prev, vlen, svgf_alpha)
  elif surf.w_sum > 1.0e-4:
    inv_w = 1.0 / surf.w_sum
    ss_prev = surf.spec * inv_w
    sms_prev = surf.m_spec * inv_w
    slen_p = surf.slen * inv_w
    if not (
      slen_p >= float(wp.static(_BOOTSTRAP_LEN))
      and sp_cnt >= 3.0
      and _radiance_shifted(spec_cur, sp_spec, ss_prev, sms_prev, 0.55, 4.0)
    ):
      return _blend_spec(spec_cur, ss_prev, sms_prev, slen_p, svgf_alpha)
  l_s = wp.clamp(color.luminance(spec_cur), 0.0, 1.0e9)
  return spec_cur, wp.vec2(l_s, l_s * l_s), 0.0, 1


@wp.kernel
def _svgf_reset(
  # In:
  mask: wp.array1d[bool],
  rtao_on: int,
  # Out:
  prev_diff: wp.array2d[wp.vec4],
  prev_spec: wp.array2d[wp.vec3],
  prev_ao: wp.array2d[wp.float16],
  prev_m_diff: wp.array2d[wp.vec2],
  prev_m_spec: wp.array2d[wp.vec2],
  prev_hist_len: wp.array2d[wp.uint8],
  prev_geom: wp.array2d[wp.vec4ui],
):
  """Zeroes SVGF temporal history and moments only for masked worlds (empty mask: all)."""
  w, i = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    prev_diff[w, i] = wp.vec4(0.0)
    prev_spec[w, i] = wp.vec3(0.0)
    if rtao_on != 0:
      prev_ao[w, i] = wp.float16(1.0)
    prev_m_diff[w, i] = wp.vec2(0.0)
    prev_m_spec[w, i] = wp.vec2(0.0)
    prev_hist_len[w, i] = wp.uint8(0)
    prev_geom[w, i] = wp.vec4ui(wp.uint32(0), wp.uint32(0), wp.uint32(0), wp.uint32(0))


@wp.func
def _clear_miss_reproj(
  # In:
  w: int,
  adr: int,
  hdr_cur: wp.vec3,
  rtao_on: int,
  # Out:
  diff_out: wp.array2d[wp.vec4],
  spec_out: wp.array2d[wp.vec4],
  ao_out: wp.array2d[wp.float32],
  moments_out: wp.array2d[wp.vec4],
  hist_len_out: wp.array2d[wp.uint8],
  spec_len_out: wp.array2d[wp.uint8],
  residual_out: wp.array2d[wp.vec3],
):
  """Zeroes temporal outputs and preserves background radiance in `residual_out` on sky misses."""
  diff_out[w, adr] = wp.vec4(0.0)
  spec_out[w, adr] = wp.vec4(0.0)
  if rtao_on != 0:
    ao_out[w, adr] = 1.0
  moments_out[w, adr] = wp.vec4(0.0)
  hist_len_out[w, adr] = wp.uint8(0)
  spec_len_out[w, adr] = wp.uint8(0)
  residual_out[w, adr] = hdr_cur


@wp.kernel
def svgf_reproject(  # noqa: PLR0915 (batched temporal reprojection kernel)
  # In:
  out: OutputArrays,
  tmp: Temporal,
  cams: Cameras,
  rtao_raw: wp.array2d[wp.float16],
  rtao_on: int,
  prev_diff: wp.array2d[wp.vec4],
  prev_spec: wp.array2d[wp.vec3],
  prev_ao: wp.array2d[wp.float16],
  prev_m_diff: wp.array2d[wp.vec2],
  prev_m_spec: wp.array2d[wp.vec2],
  prev_hist_len: wp.array2d[wp.uint8],
  prev_geom: wp.array2d[wp.vec4ui],
  svgf_alpha: float,
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  # Out:
  diff_out: wp.array2d[wp.vec4],
  spec_out: wp.array2d[wp.vec4],
  ao_out: wp.array2d[wp.float32],
  moments_out: wp.array2d[wp.vec4],
  hist_len_out: wp.array2d[wp.uint8],
  spec_len_out: wp.array2d[wp.uint8],
  residual_out: wp.array2d[wp.vec3],
):
  """SVGF stage 1: temporal reprojection of demodulated diffuse irradiance, separate specular
  radiance (with virtual-point parallax reprojection via `t_refl`), RTAO scalar, and luminance
  moments with 2x2 tap consistency and per-world RL reset (`cam < 0`: `-cam` uniform cams)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = cams.lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = cam_adr
  w = camera.launch_world(cams, unit)
  if w < 0 or skipped(out, w) or (cams.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = c_adr + i
  hdr_cur = color.sanitize_hdr(_read_hdr(out, w, adr))
  seg = i32s(out, out.table.seg)[w, adr]
  depth = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, adr)
  if seg == -1 or not (depth > 0.0) or not wp.isfinite(depth):
    _clear_miss_reproj(
      w,
      adr,
      hdr_cur,
      rtao_on,
      diff_out,
      spec_out,
      ao_out,
      moments_out,
      hist_len_out,
      spec_len_out,
      residual_out,
    )
    return

  n = _unit_normal(out, w, adr)
  diff_cur = color.sanitize_hdr(tmp.diffuse_irrad[w, adr])
  spec_cur = color.sanitize_hdr(tmp.specular_rad[w, adr])
  albedo_d = wp.vec3(tmp.diffuse_albedo[w, adr])
  rough_cur = _read_scalar(out, wp.static(OUT_ROUGHNESS), out.table.roughness, out.table.roughness16, w, adr)
  cur_mat = _pack_mat(albedo_d, rough_cur)
  ao_cur = float(1.0)
  if rtao_on != 0:
    ao_cur = float(rtao_raw[w, adr])
  # Signed residual keeps emission, alpha-blended translucency (opacity < 1), and fog attenuation.
  residual_out[w, adr] = hdr_cur - (wp.cw_mul(diff_cur, albedo_d) + spec_cur)

  is_reset = tmp.reset_history[w] != wp.uint8(0) or tmp.count[w, c_id] == 0
  status = int(u8s(out, out.table.flow_status, 1)[w, adr])
  y = i // width
  x = i - y * width
  surf = _ReprojSample()
  if not is_reset and status == wp.static(int(FlowStatus.VALID)):
    p_prev = wp.vec2(float(x) + 0.5, float(y) + 0.5) + read_motion(tmp, w, adr)
    surf = _sample_surface_history(
      w,
      c_adr,
      width,
      height,
      p_prev,
      seg,
      depth,
      n,
      cur_mat,
      prev_diff,
      prev_spec,
      prev_ao,
      prev_m_diff,
      prev_m_spec,
      prev_hist_len,
      prev_geom,
      rtao_on,
    )

  sp_diff, sp_spec, sp_ao, sp_cnt = diff_cur, spec_cur, ao_cur, float(0.0)
  if surf.w_sum > 1.0e-4:
    sp_diff, sp_spec, sp_ao, sp_cnt = _spatial_3x3_means(out, tmp, rtao_raw, rtao_on, w, c_adr, x, y, width, height, seg)
    inv_w0 = 1.0 / surf.w_sum
    if (
      surf.hlen * inv_w0 >= float(wp.static(_BOOTSTRAP_LEN))
      and sp_cnt >= 3.0
      and _radiance_shifted(diff_cur, sp_diff, surf.diff * inv_w0, surf.m_diff * inv_w0, 0.45, 3.5)
    ):
      surf.w_sum = 0.0
  d_val, ao_val, m_d, v_d, hlen = _blend_diffuse(diff_cur, ao_cur, surf, svgf_alpha)
  if rtao_on != 0 and surf.w_sum > 1.0e-4 and sp_cnt >= 3.0:
    prev_ao_v = surf.ao / surf.w_sum
    if wp.min(wp.abs(ao_cur - prev_ao_v), wp.abs(sp_ao - prev_ao_v)) > 0.35:
      ao_val = ao_cur
  diff_out[w, adr] = _pack_v4(d_val, v_d)
  if rtao_on != 0:
    ao_out[w, adr] = ao_val
  hist_len_out[w, adr] = wp.uint8(hlen)

  virt = _SpecReproj()
  if not is_reset and status == wp.static(int(FlowStatus.VALID)):
    virt = _sample_virtual_spec_history(
      out,
      tmp,
      cams,
      w,
      c_id,
      c_adr,
      x,
      y,
      width,
      height,
      seg,
      depth,
      n,
      cur_mat,
      float(tmp.refl_dist[w, adr]),
      prev_diff,
      prev_spec,
      prev_m_spec,
      prev_geom,
    )
  if virt.w_sum > 1.0e-4 and sp_cnt < 3.0:
    sp_diff, sp_spec, sp_ao, sp_cnt = _spatial_3x3_means(out, tmp, rtao_raw, rtao_on, w, c_adr, x, y, width, height, seg)
  s_val, m_s, v_s, slen = _resolve_spec_temporal(spec_cur, sp_spec, sp_cnt, virt, surf, svgf_alpha)
  spec_out[w, adr] = _pack_v4(s_val, v_s)
  moments_out[w, adr] = wp.vec4(m_d[0], m_d[1], m_s[0], m_s[1])
  spec_len_out[w, adr] = wp.uint8(slen)


@wp.func
def _bootstrap_window(
  # In:
  out: OutputArrays,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  ao_in: wp.array2d[wp.float32],
  moments_in: wp.array2d[wp.vec4],
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  seg: int,
  depth: float,
  n: wp.vec3,
  rtao_on: int,
) -> _ReprojSample:
  """5x5 bilateral spatial moment and color sums for cold/disoccluded pixels (fused into a-trous
  pass 0)."""
  r = _ReprojSample()
  for ky in range(-2, 3):
    ny = y + ky
    if ny < 0 or ny >= height:
      continue
    for kx in range(-2, 3):
      nx = x + kx
      if nx < 0 or nx >= width:
        continue
      nadr = cam_adr + ny * width + nx
      if i32s(out, out.table.seg)[w, nadr] != seg:
        continue
      nz = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, nadr)
      if nz <= 0.0:
        continue
      nn = _unit_normal(out, w, nadr)
      w_z = wp.exp(-wp.abs(depth - nz) / (0.05 * depth + 1.0e-3))
      w_n = _pow128(wp.max(0.0, wp.dot(n, nn)))
      wt = w_z * w_n
      r.diff += _v4_rgb(diff_in[w, nadr]) * wt
      r.spec += _v4_rgb(spec_in[w, nadr]) * wt
      if rtao_on != 0:
        r.ao += float(ao_in[w, nadr]) * wt
      mm = moments_in[w, nadr]
      r.m_diff += wp.vec2(mm[0], mm[1]) * wt
      r.m_spec += wp.vec2(mm[2], mm[3]) * wt
      r.w_sum += wt
  return r


@wp.func
def _filtered_variance(
  # In:
  buf: wp.array2d[wp.vec4],
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
) -> float:
  """3x3 Gaussian pre-filter of packed `.w` variance around `(x, y)`."""
  acc = float(0.0)
  for ky in range(-1, 2):
    ny = wp.clamp(y + ky, 0, height - 1)
    wy = _gauss_w(ky)
    for kx in range(-1, 2):
      nx = wp.clamp(x + kx, 0, width - 1)
      acc += wy * _gauss_w(kx) * buf[w, cam_adr + ny * width + nx][3]
  return wp.max(acc, 0.0)


@wp.func
def _depth_grad(
  # In:
  out: OutputArrays,
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  depth: float,
) -> float:
  """Screen-space planar depth gradient floor for slanted-surface a-trous tolerance."""
  z_l = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + y * width + wp.max(x - 1, 0))
  z_r = _read_scalar(
    out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + y * width + wp.min(x + 1, width - 1)
  )
  z_u = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + wp.max(y - 1, 0) * width + x)
  z_d = _read_scalar(
    out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + wp.min(y + 1, height - 1) * width + x
  )
  dz_x = wp.min(wp.abs(depth - z_l), wp.abs(z_r - depth))
  dz_y = wp.min(wp.abs(depth - z_u), wp.abs(z_d - depth))
  return wp.max(wp.max(dz_x, dz_y), 1.0e-3 * depth)


@wp.func
def _spec_tap_weight(
  # In:
  out: OutputArrays,
  w: int,
  nadr: int,
  kw_z: float,
  ndot: float,
  spec_rough: float,
  spec_normal_pow: float,
  spec_scale: float,
  l_s: float,
  inv_phi_l_s: float,
  ns: wp.vec3,
) -> float:
  """Roughness- and variance-guided specular tap weight."""
  if spec_scale <= 0.0:
    return 0.0
  nr = _read_scalar(out, wp.static(OUT_ROUGHNESS), out.table.roughness, out.table.roughness16, w, nadr)
  w_r = wp.exp(-wp.abs(spec_rough - nr) * 16.0)
  w_l_s = wp.exp(-wp.abs(l_s - wp.max(color.luminance(ns), 0.0)) * inv_phi_l_s)
  return kw_z * wp.pow(ndot, spec_normal_pow) * w_r * w_l_s * spec_scale


@wp.func
def _atrous_tap_filter(  # noqa: PLR0915 (5x5 variance-guided a-trous filter)
  # In:
  out: OutputArrays,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  ao_in: wp.array2d[wp.float32],
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  step: int,
  seg: int,
  depth: float,
  n: wp.vec3,
  roughness: float,
  rtao_on: int,
) -> _AtrousResult:
  """5x5 variance-guided a-trous tap accumulation using 128-bit coalesced `(rgb, var)` buffers."""
  adr = cam_adr + y * width + x
  inv_phi_z = 1.0 / (wp.static(_SIGMA_Z) * _depth_grad(out, w, cam_adr, x, y, width, height, depth) * float(step) + 1.0e-4)
  cd4 = diff_in[w, adr]
  cs4 = spec_in[w, adr]
  c_d = _v4_rgb(cd4)
  c_s = _v4_rgb(cs4)
  l_d = wp.max(color.luminance(c_d), 0.0)
  l_s = wp.max(color.luminance(c_s), 0.0)
  inv_phi_l_d = 1.0 / (
    wp.static(_SIGMA_L_DIFF) * wp.sqrt(_filtered_variance(diff_in, w, cam_adr, x, y, width, height))
    + 1.0e-4 * wp.max(l_d, 1.0)
  )
  spec_rough = wp.clamp(roughness, 0.045, 1.0)
  spec_normal_pow = wp.clamp(16.0 / (spec_rough * spec_rough), 16.0, 256.0)
  spec_scale = wp.clamp((spec_rough - wp.static(_MIRROR_ROUGHNESS)) / 0.15, 0.0, 1.0)
  inv_phi_l_s = float(0.0)
  if spec_scale > 0.0:
    inv_phi_l_s = 1.0 / (
      wp.static(_SIGMA_L_SPEC) * wp.sqrt(_filtered_variance(spec_in, w, cam_adr, x, y, width, height))
      + 1.0e-4 * wp.max(l_s, 1.0)
    )

  w0 = wp.static(0.375 * 0.375)
  sum_d = c_d * w0
  sum_vd = cd4[3] * (w0 * w0)
  sum_wd = w0
  sum_s = c_s * w0
  sum_vs = cs4[3] * (w0 * w0)
  sum_ws = w0
  sum_ao = float(ao_in[w, adr]) * w0 if rtao_on != 0 else w0
  sum_wao = w0

  for ky in range(-2, 3):
    ny = y + ky * step
    if ny < 0 or ny >= height:
      continue
    wy = _atrous_w(ky)
    for kx in range(-2, 3):
      if kx == 0 and ky == 0:
        continue
      nx = x + kx * step
      if nx < 0 or nx >= width:
        continue
      nadr = cam_adr + ny * width + nx
      if i32s(out, out.table.seg)[w, nadr] != seg:
        continue
      nz = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, nadr)
      if nz <= 0.0:
        continue
      nn = _unit_normal(out, w, nadr)
      kw_z = wy * _atrous_w(kx) * wp.exp(-wp.abs(depth - nz) * inv_phi_z)
      ndot = wp.max(0.0, wp.dot(n, nn))
      w_g_d = kw_z * _pow128(ndot)

      nd4 = diff_in[w, nadr]
      nd = _v4_rgb(nd4)
      wd = w_g_d * wp.exp(-wp.abs(l_d - wp.max(color.luminance(nd), 0.0)) * inv_phi_l_d)
      sum_d += nd * wd
      sum_vd += nd4[3] * (wd * wd)
      sum_wd += wd

      if rtao_on != 0:
        sum_ao += float(ao_in[w, nadr]) * w_g_d
        sum_wao += w_g_d

      if spec_scale > 0.0:
        ns4 = spec_in[w, nadr]
        ns = _v4_rgb(ns4)
        ws = _spec_tap_weight(out, w, nadr, kw_z, ndot, spec_rough, spec_normal_pow, spec_scale, l_s, inv_phi_l_s, ns)
        if ws > 0.0:
          sum_s += ns * ws
          sum_vs += ns4[3] * (ws * ws)
          sum_ws += ws

  res = _AtrousResult()
  res.diff = sum_d / wp.max(sum_wd, 1.0e-6)
  res.var_diff = sum_vd / wp.max(sum_wd * sum_wd, 1.0e-12)
  res.spec = sum_s / wp.max(sum_ws, 1.0e-6)
  res.var_spec = sum_vs / wp.max(sum_ws * sum_ws, 1.0e-12)
  res.ao = sum_ao / wp.max(sum_wao, 1.0e-6) if rtao_on != 0 else 1.0
  return res


@wp.func
def _denoised_direct_luma(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  seg: int,
  depth: float,
  n: wp.vec3,
  den_l: float,
) -> float:
  """Geometry- and denoised-luminance-guided 3x3 direct luminance estimate for RTAO `ind_frac`."""
  d_sum = float(0.0)
  w_sum = float(0.0)
  phi = 0.25 * den_l + 1.0e-4
  for ky in range(-1, 2):
    ny = y + ky
    if ny < 0 or ny >= height:
      continue
    for kx in range(-1, 2):
      nx = x + kx
      if nx < 0 or nx >= width:
        continue
      nadr = cam_adr + ny * width + nx
      if i32s(out, out.table.seg)[w, nadr] != seg:
        continue
      nz = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, nadr)
      if nz <= 0.0:
        continue
      nn = _unit_normal(out, w, nadr)
      w_z = wp.exp(-wp.abs(depth - nz) / (0.05 * depth + 1.0e-3))
      w_n = _pow32(wp.max(0.0, wp.dot(n, nn)))
      n_den = wp.cw_mul(_v4_rgb(diff_in[w, nadr]), wp.vec3(tmp.diffuse_albedo[w, nadr])) + _v4_rgb(spec_in[w, nadr])
      n_den_l = wp.max(color.luminance(n_den), 0.0)
      w_l = wp.exp(-wp.abs(den_l - n_den_l) / phi)
      wt = w_z * w_n * w_l
      dir_l = wp.max(
        color.luminance(_read_vec3(out, wp.static(OUT_DIRECT), out.table.direct, out.table.direct16, w, nadr)), 0.0
      )
      d_sum += dir_l * wt
      w_sum += wt
  return d_sum / wp.max(w_sum, 1.0e-6)


@wp.func
def _remodulate_hdr(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  cams: Cameras,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  w: int,
  cam: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  adr: int,
  seg: int,
  depth: float,
  n: wp.vec3,
  roughness: float,
  f_d: wp.vec3,
  f_s: wp.vec3,
  f_ao: float,
  residual: wp.vec3,
  rtao_strength: float,
) -> wp.vec3:
  """Fused final-pass remodulation with optional RTAO diffuse + specular occlusion (using denoised
  total/indirect luminance fraction) and signed emission/translucency/fog residual."""
  d_mod = wp.cw_mul(f_d, wp.vec3(tmp.diffuse_albedo[w, adr]))
  s_mod = f_s
  if rtao_strength > 0.0:
    ao_d = wp.clamp(1.0 - rtao_strength * (1.0 - wp.clamp(f_ao, 0.0, 1.0)), 0.0, 1.0)
    if cams.lens[cam].projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
      rot = cams.camera_rot[w, cam]
      view_dir = wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
    else:
      pos = _read_vec3(out, wp.static(OUT_POSITION), out.table.position, out.table.position16, w, adr)
      view_dir = wp.normalize(cams.camera_pos[w, cam] - pos)
    nov = wp.max(wp.dot(n, view_dir), 1.0e-4)
    _pr, alpha = brdf.roughness_to_alpha(roughness)
    ao_s = ambient.specular_occlusion(nov, ao_d, alpha)
    den_l = wp.max(color.luminance(d_mod + s_mod), 0.0)
    dir_l = _denoised_direct_luma(out, tmp, diff_in, spec_in, w, cam_adr, x, y, width, height, seg, depth, n, den_l)
    ind_l = wp.max(den_l - dir_l, 0.0)
    ind_frac = wp.clamp(ind_l / wp.max(den_l, 1.0e-6), 0.0, 1.0)
    d_mod = d_mod * (1.0 - ind_frac + ind_frac * ao_d)
    s_mod = s_mod * (1.0 - ind_frac + ind_frac * ao_s)
  return wp.max(d_mod + s_mod + residual, wp.vec3(0.0))


@wp.func
def _atrous_step(
  # In:
  out: OutputArrays,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  ao_in: wp.array2d[wp.float32],
  moments_in: wp.array2d[wp.vec4],
  hlen: int,
  slen: int,
  bootstrap: int,
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  step: int,
  seg: int,
  depth: float,
  n: wp.vec3,
  roughness: float,
  rtao_on: int,
) -> _AtrousResult:
  """One a-trous pass with fused pass-0 variance bootstrap for cold/disoccluded pixels (skipping
  specular spatial blur on smooth mirrors `roughness <= _MIRROR_ROUGHNESS`)."""
  adr = cam_adr + y * width + x
  mirror = roughness <= wp.static(_MIRROR_ROUGHNESS)
  need_d = bootstrap != 0 and hlen < wp.static(_BOOTSTRAP_LEN)
  need_s = bootstrap != 0 and slen < wp.static(_BOOTSTRAP_LEN) and not mirror
  skip_filter = need_d and (need_s or mirror)
  res = _AtrousResult()
  if not skip_filter:
    res = _atrous_tap_filter(
      out,
      diff_in,
      spec_in,
      ao_in,
      w,
      cam_adr,
      x,
      y,
      width,
      height,
      step,
      seg,
      depth,
      n,
      roughness,
      rtao_on,
    )
  if need_d or need_s:
    s = _bootstrap_window(
      out, diff_in, spec_in, ao_in, moments_in, w, cam_adr, x, y, width, height, seg, depth, n, rtao_on
    )
    inv_w = 1.0 / wp.max(s.w_sum, 1.0e-6)
    if need_d:
      md = s.m_diff * inv_w
      res.diff = s.diff * inv_w
      res.ao = s.ao * inv_w if rtao_on != 0 else 1.0
      res.var_diff = wp.max(md[1] - md[0] * md[0], 0.0) * (float(wp.static(_BOOTSTRAP_LEN)) / float(wp.max(hlen, 1)))
    if need_s:
      ms = s.m_spec * inv_w
      res.spec = s.spec * inv_w
      res.var_spec = wp.max(ms[1] - ms[0] * ms[0], 0.0) * (float(wp.static(_BOOTSTRAP_LEN)) / float(wp.max(slen, 1)))
    elif skip_filter and mirror:
      cs4 = spec_in[w, adr]
      res.spec = _v4_rgb(cs4)
      res.var_spec = cs4[3]
  return res


@wp.kernel
def svgf_atrous_pass0(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  cams: Cameras,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  ao_in: wp.array2d[wp.float32],
  moments_in: wp.array2d[wp.vec4],
  hist_len_in: wp.array2d[wp.uint8],
  spec_len_in: wp.array2d[wp.uint8],
  residual: wp.array2d[wp.vec3],
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  final_pass: int,
  rtao_on: int,
  rtao_strength: float,
  # Out:
  diff_out: wp.array2d[wp.vec4],
  spec_out: wp.array2d[wp.vec4],
  ao_out: wp.array2d[wp.float32],
  prev_diff: wp.array2d[wp.vec4],
  prev_spec: wp.array2d[wp.vec3],
  prev_ao: wp.array2d[wp.float16],
  prev_m_diff: wp.array2d[wp.vec2],
  prev_m_spec: wp.array2d[wp.vec2],
  prev_hist_len: wp.array2d[wp.uint8],
  prev_geom: wp.array2d[wp.vec4ui],
):
  """SVGF stage 3 (pass 0, step=1): fused variance bootstrap, 5x5 a-trous pass, history feedback,
  and optional remodulation when `passes == 1` (`cam < 0` batches `-cam` uniform cameras)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = cams.lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = cam_adr
  w = camera.launch_world(cams, unit)
  if w < 0 or skipped(out, w) or (cams.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = c_adr + i
  seg = i32s(out, out.table.seg)[w, adr]
  depth = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, adr)
  if seg == -1 or not (depth > 0.0) or not wp.isfinite(depth):
    diff_out[w, adr] = wp.vec4(0.0)
    spec_out[w, adr] = wp.vec4(0.0)
    if rtao_on != 0:
      ao_out[w, adr] = 1.0
    prev_diff[w, adr] = wp.vec4(0.0)
    prev_spec[w, adr] = wp.vec3(0.0)
    if rtao_on != 0:
      prev_ao[w, adr] = wp.float16(1.0)
    prev_m_diff[w, adr] = wp.vec2(0.0)
    prev_m_spec[w, adr] = wp.vec2(0.0)
    prev_hist_len[w, adr] = wp.uint8(0)
    prev_geom[w, adr] = wp.vec4ui(wp.uint32(0), wp.uint32(0), wp.uint32(0), wp.uint32(0))
    return

  n = _unit_normal(out, w, adr)
  roughness = _read_scalar(out, wp.static(OUT_ROUGHNESS), out.table.roughness, out.table.roughness16, w, adr)
  y = i // width
  x = i - y * width
  res = _atrous_step(
    out,
    diff_in,
    spec_in,
    ao_in,
    moments_in,
    int(hist_len_in[w, adr]),
    int(spec_len_in[w, adr]),
    1,
    w,
    c_adr,
    x,
    y,
    width,
    height,
    1,
    seg,
    depth,
    n,
    roughness,
    rtao_on,
  )
  if final_pass == 0:
    diff_out[w, adr] = _pack_v4(res.diff, res.var_diff)
    spec_out[w, adr] = _pack_v4(res.spec, res.var_spec)
    if rtao_on != 0:
      ao_out[w, adr] = res.ao

  prev_diff[w, adr] = _pack_v4(res.diff, depth)
  prev_spec[w, adr] = res.spec
  if rtao_on != 0:
    prev_ao[w, adr] = wp.float16(wp.clamp(res.ao, 0.0, 1.0))
  mm = moments_in[w, adr]
  prev_m_diff[w, adr] = wp.vec2(mm[0], mm[1])
  prev_m_spec[w, adr] = wp.vec2(mm[2], mm[3])
  prev_hist_len[w, adr] = hist_len_in[w, adr]
  prev_geom[w, adr] = wp.vec4ui(
    wp.uint32(seg + 1),
    octahedral.pack_unit(n),
    _pack_mat(wp.vec3(tmp.diffuse_albedo[w, adr]), roughness),
    wp.uint32(int(spec_len_in[w, adr])),
  )

  if final_pass != 0:
    hdr_final = _remodulate_hdr(
      out,
      tmp,
      cams,
      diff_in,
      spec_in,
      w,
      c_id,
      c_adr,
      x,
      y,
      width,
      height,
      adr,
      seg,
      depth,
      n,
      roughness,
      res.diff,
      res.spec,
      res.ao,
      residual[w, adr],
      rtao_strength,
    )
    store_hdr(out, w, adr, hdr_final)


@wp.kernel
def svgf_atrous(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  cams: Cameras,
  diff_in: wp.array2d[wp.vec4],
  spec_in: wp.array2d[wp.vec4],
  ao_in: wp.array2d[wp.float32],
  residual: wp.array2d[wp.vec3],
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  step: int,
  final_pass: int,
  rtao_on: int,
  rtao_strength: float,
  # Out:
  diff_out: wp.array2d[wp.vec4],
  spec_out: wp.array2d[wp.vec4],
  ao_out: wp.array2d[wp.float32],
):
  """SVGF stage 3 (passes 1..N-1): 5x5 variance-guided a-trous wavelet pass on 128-bit packed
  diffuse `(rgb, var)`, specular `(rgb, var)`, and RTAO (`cam < 0`: `-cam` uniform cams)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = cams.lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = cam_adr
  w = camera.launch_world(cams, unit)
  if w < 0 or skipped(out, w) or (cams.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = c_adr + i
  seg = i32s(out, out.table.seg)[w, adr]
  depth = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, adr)
  if seg == -1 or not (depth > 0.0) or not wp.isfinite(depth):
    if final_pass == 0:
      diff_out[w, adr] = wp.vec4(0.0)
      spec_out[w, adr] = wp.vec4(0.0)
      if rtao_on != 0:
        ao_out[w, adr] = 1.0
    return

  n = _unit_normal(out, w, adr)
  roughness = _read_scalar(out, wp.static(OUT_ROUGHNESS), out.table.roughness, out.table.roughness16, w, adr)
  y = i // width
  x = i - y * width
  res = _atrous_tap_filter(
    out,
    diff_in,
    spec_in,
    ao_in,
    w,
    c_adr,
    x,
    y,
    width,
    height,
    step,
    seg,
    depth,
    n,
    roughness,
    rtao_on,
  )
  if final_pass == 0:
    diff_out[w, adr] = _pack_v4(res.diff, res.var_diff)
    spec_out[w, adr] = _pack_v4(res.spec, res.var_spec)
    if rtao_on != 0:
      ao_out[w, adr] = res.ao
  else:
    hdr_final = _remodulate_hdr(
      out,
      tmp,
      cams,
      diff_in,
      spec_in,
      w,
      c_id,
      c_adr,
      x,
      y,
      width,
      height,
      adr,
      seg,
      depth,
      n,
      roughness,
      res.diff,
      res.spec,
      res.ao,
      residual[w, adr],
      rtao_strength,
    )
    store_hdr(out, w, adr, hdr_final)


@functools.cache
def make_atrous_display() -> wp.Kernel:
  """K004: Final SVGF a-trous pass with fused exposure, grading, tone-map, and `write_display`
  (eliminates `out.hdr` write+read and the separate `deferred_display` launch)."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4},
  )
  def svgf_atrous_display(
    # In:
    out: OutputArrays,
    tmp: Temporal,
    cams: Cameras,
    env: EnvironmentArrays,
    exposure: wp.array1d[float],
    auto_scale: wp.array2d[float],
    graded: int,
    diff_in: wp.array2d[wp.vec4],
    spec_in: wp.array2d[wp.vec4],
    ao_in: wp.array2d[wp.float32],
    residual: wp.array2d[wp.vec3],
    cam: int,
    cam_adr: int,
    width: int,
    height: int,
    step: int,
    rtao_on: int,
    rtao_strength: float,
  ):
    """Fused final SVGF a-trous + remodulation + display transform into `out.rgb`."""
    uc, i = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
      c_adr = cams.lens[c_id].adr
    else:
      unit = uc
      c_id = cam
      c_adr = cam_adr
    w = camera.launch_world(cams, unit)
    if w < 0 or skipped(out, w) or (cams.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
      return
    adr = c_adr + i
    seg = i32s(out, out.table.seg)[w, adr]
    depth = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, adr)
    if seg == -1 or not (depth > 0.0) or not wp.isfinite(depth):
      hdr_final = residual[w, adr]
    else:
      n = _unit_normal(out, w, adr)
      roughness = _read_scalar(out, wp.static(OUT_ROUGHNESS), out.table.roughness, out.table.roughness16, w, adr)
      y = i // width
      x = i - y * width
      res = _atrous_tap_filter(
        out,
        diff_in,
        spec_in,
        ao_in,
        w,
        c_adr,
        x,
        y,
        width,
        height,
        step,
        seg,
        depth,
        n,
        roughness,
        rtao_on,
      )
      hdr_final = _remodulate_hdr(
        out,
        tmp,
        cams,
        diff_in,
        spec_in,
        w,
        c_id,
        c_adr,
        x,
        y,
        width,
        height,
        adr,
        seg,
        depth,
        n,
        roughness,
        res.diff,
        res.spec,
        res.ao,
        residual[w, adr],
        rtao_strength,
      )
    a_scale = auto_scale[w % auto_scale.shape[0], c_id % auto_scale.shape[1]]
    exp_s = exposure_at(exposure, w) * cams.lens[c_id].exposure * a_scale
    exposed = hdr_final * exp_s
    if graded != 0:
      graded_c = transform.grade(batched1d(env.look, w), color.sanitize_hdr(exposed))
      shown = color.display_transform(graded_c, env.params.tone_mapper)
    else:
      shown = color.display_transform(exposed, env.params.tone_mapper)
    a = float(1.0)
    if out_on(out.bits, wp.static(OUT_ALPHA)):
      a = color.unpack_rgba(u32s(out, out.table.rgb)[w, adr])[3]
    write_display(out, w, adr, c_adr, width * height, shown, a)

  return svgf_atrous_display


@final
class SvgfDenoiser[NWorld: IntVar]:
  """Pre-allocated batched Warp SVGF temporal-spatial denoiser (`post.denoiser="svgf"`),
  using 128-bit coalesced `vec4`/`vec4ui` packed buffers and FP16 RTAO ping-pong."""

  prev_diff: wp.array[wp.vec4, [NWorld, int]]
  prev_spec: wp.array[wp.vec3, [NWorld, int]]
  prev_ao: wp.array[wp.float16, [NWorld, int]]
  prev_m_diff: wp.array[wp.vec2, [NWorld, int]]
  prev_m_spec: wp.array[wp.vec2, [NWorld, int]]
  prev_hist_len: wp.array[wp.uint8, [NWorld, int]]
  prev_geom: wp.array[wp.vec4ui, [NWorld, int]]
  diff_a: wp.array[wp.vec4, [NWorld, int]]
  diff_b: wp.array[wp.vec4, [NWorld, int]]
  spec_a: wp.array[wp.vec4, [NWorld, int]]
  spec_b: wp.array[wp.vec4, [NWorld, int]]
  ao_a: wp.array[wp.float32, [NWorld, int]]
  ao_b: wp.array[wp.float32, [NWorld, int]]
  moments: wp.array[wp.vec4, [NWorld, int]]
  hist_len: wp.array[wp.uint8, [NWorld, int]]
  spec_len: wp.array[wp.uint8, [NWorld, int]]
  residual: wp.array[wp.vec3, [NWorld, int]]

  def __init__(
    self,
    device: wp.Device,
    nworld: Int[NWorld],
    sizes: Sequence[tuple[int, int]],
    adr: Sequence[int],
    *,
    rtao: bool = False,
  ) -> None:
    """Allocates SVGF packed history and a-trous ping-pong buffers on `device` (AO buffers only
    when `rtao=True`)."""
    self.device, self.nworld = device, nworld
    self.cameras = list(zip(adr, sizes, strict=True))
    npix = sum(w * h for w, h in sizes)
    self.npix = npix
    self._no_ao_f16: wp.array[wp.float16, [int, int]] = wp.ones((1, 1), dtype=wp.float16, device=device)
    self._no_ao_f32: wp.array[wp.float32, [int, int]] = wp.ones((1, 1), dtype=wp.float32, device=device)
    self._rtao_allocated: bool = rtao
    # Temporal history buffers (updated on pass 0 of a-trous; 128-bit coalesced).
    self.prev_diff = wp.zeros((nworld, npix), dtype=wp.vec4, device=device)
    self.prev_spec = wp.zeros((nworld, npix), dtype=wp.vec3, device=device)
    self.prev_ao = wp.ones((nworld, npix), dtype=wp.float16, device=device) if rtao else self._no_ao_f16
    self.prev_m_diff = wp.zeros((nworld, npix), dtype=wp.vec2, device=device)
    self.prev_m_spec = wp.zeros((nworld, npix), dtype=wp.vec2, device=device)
    self.prev_hist_len = wp.zeros((nworld, npix), dtype=wp.uint8, device=device)
    self.prev_geom = wp.zeros((nworld, npix), dtype=wp.vec4ui, device=device)
    # Current-frame 128-bit coalesced ping-pong buffers (`(rgb, var)`).
    self.diff_a = wp.zeros((nworld, npix), dtype=wp.vec4, device=device)
    self.diff_b = wp.zeros((nworld, npix), dtype=wp.vec4, device=device)
    self.spec_a = wp.zeros((nworld, npix), dtype=wp.vec4, device=device)
    self.spec_b = wp.zeros((nworld, npix), dtype=wp.vec4, device=device)
    self.ao_a = wp.ones((nworld, npix), dtype=wp.float32, device=device) if rtao else self._no_ao_f32
    self.ao_b = wp.ones((nworld, npix), dtype=wp.float32, device=device) if rtao else self._no_ao_f32
    self.moments = wp.zeros((nworld, npix), dtype=wp.vec4, device=device)
    self.hist_len = wp.zeros((nworld, npix), dtype=wp.uint8, device=device)
    self.spec_len = wp.zeros((nworld, npix), dtype=wp.uint8, device=device)
    self.residual = wp.zeros((nworld, npix), dtype=wp.vec3, device=device)
    self._dummy_ao = wp.ones((1, 1), dtype=wp.float16, device=device)
    self._no_mask = wp.zeros(0, dtype=bool, device=device)

  def ensure_ao(self, rtao: bool) -> None:
    """Allocates AO buffers when `rtao=True` and releases them back to `(1, 1)` when `False`."""
    shape = (self.nworld, self.npix)
    if rtao:
      if not self._rtao_allocated or self.prev_ao.shape != shape:
        self.prev_ao = wp.ones(shape, dtype=wp.float16, device=self.device)
        self.ao_a = wp.ones(shape, dtype=wp.float32, device=self.device)
        self.ao_b = wp.ones(shape, dtype=wp.float32, device=self.device)
        self._rtao_allocated = True
    else:
      self.prev_ao = self._no_ao_f16
      self.ao_a = self._no_ao_f32
      self.ao_b = self._no_ao_f32
      self._rtao_allocated = False

  def reset(self, worlds: wp.array[bool, [NWorld]] | wp.array[bool, [int]] | None) -> None:
    """Zeroes SVGF moments, history length and temporal buffers only for masked worlds
    (None: all)."""
    mask = self._no_mask if worlds is None else worlds
    rtao_on = 1 if self._rtao_allocated else 0
    wp.launch(
      _svgf_reset,
      dim=(self.nworld, self.npix),
      inputs=[mask, rtao_on],
      outputs=[
        self.prev_diff,
        self.prev_spec,
        self.prev_ao,
        self.prev_m_diff,
        self.prev_m_spec,
        self.prev_hist_len,
        self.prev_geom,
      ],
      device=self.device,
    )

  def run(
    self,
    out: OutputArrays,
    tmp: Temporal,
    cams: Cameras,
    *,
    passes: int,
    alpha: float,
    rtao_raw: wp.array[wp.float16, [NWorld, int]] | wp.array[wp.float16, [int, int]] | None = None,
    rtao_strength: float = 0.0,
    display: tuple[EnvironmentArrays, wp.array[float, [int]], wp.array[float, [int, int]], int] | None = None,
  ) -> None:
    """Runs SVGF reprojection, variance bootstrap, and `passes` a-trous iterations with fused
    remodulation into `out.hdr` (or directly into `out.rgb` when `display` is given and
    `passes >= 2`, skipping `out.hdr` write+read and `deferred_display`)."""
    if passes < 1:
      raise ValueError(f"SVGF passes must be >= 1, got {passes}")
    if rtao_raw is not None:
      self.ensure_ao(True)
    ao_raw = self._dummy_ao if rtao_raw is None else rtao_raw
    ao_on = 1 if rtao_raw is not None else 0
    ao_str = float(rtao_strength) if rtao_raw is not None else 0.0
    nunit = (cams.worlds.shape[0] if cams.worlds is not None else 0) or self.nworld
    ncam = len(self.cameras)
    uniform = ncam >= 2 and all(sz == self.cameras[0][1] for _, sz in self.cameras)
    cam_jobs = (
      [(-ncam, 0, self.cameras[0][1][0], self.cameras[0][1][1], nunit * ncam)]
      if uniform
      else [(cam, cam_adr, width, height, nunit) for cam, (cam_adr, (width, height)) in enumerate(self.cameras)]
    )
    for cam, cam_adr, width, height, n_rows in cam_jobs:
      npix = width * height
      wp.launch(
        svgf_reproject,
        dim=(n_rows, npix),
        inputs=[
          out,
          tmp,
          cams,
          ao_raw,
          ao_on,
          self.prev_diff,
          self.prev_spec,
          self.prev_ao,
          self.prev_m_diff,
          self.prev_m_spec,
          self.prev_hist_len,
          self.prev_geom,
          float(alpha),
          cam,
          cam_adr,
          width,
          height,
        ],
        outputs=[
          self.diff_a,
          self.spec_a,
          self.ao_a,
          self.moments,
          self.hist_len,
          self.spec_len,
          self.residual,
        ],
        device=self.device,
      )
      src_d, dst_d = self.diff_a, self.diff_b
      src_s, dst_s = self.spec_a, self.spec_b
      src_ao, dst_ao = self.ao_a, self.ao_b
      for p in range(passes):
        step = 1 << p
        if p == 0:
          wp.launch(
            svgf_atrous_pass0,
            dim=(n_rows, npix),
            inputs=[
              out,
              tmp,
              cams,
              src_d,
              src_s,
              src_ao,
              self.moments,
              self.hist_len,
              self.spec_len,
              self.residual,
              cam,
              cam_adr,
              width,
              height,
              int(p == passes - 1),
              ao_on,
              ao_str,
            ],
            outputs=[
              dst_d,
              dst_s,
              dst_ao,
              self.prev_diff,
              self.prev_spec,
              self.prev_ao,
              self.prev_m_diff,
              self.prev_m_spec,
              self.prev_hist_len,
              self.prev_geom,
            ],
            device=self.device,
          )
        elif display is not None and p == passes - 1:
          env_d, exp_d, auto_d, graded_d = display
          wp.launch(
            make_atrous_display(),
            dim=(n_rows, npix),
            inputs=[
              out,
              tmp,
              cams,
              env_d,
              exp_d,
              auto_d,
              graded_d,
              src_d,
              src_s,
              src_ao,
              self.residual,
              cam,
              cam_adr,
              width,
              height,
              step,
              ao_on,
              ao_str,
            ],
            device=self.device,
          )
        else:
          wp.launch(
            svgf_atrous,
            dim=(n_rows, npix),
            inputs=[
              out,
              tmp,
              cams,
              src_d,
              src_s,
              src_ao,
              self.residual,
              cam,
              cam_adr,
              width,
              height,
              step,
              int(p == passes - 1),
              ao_on,
              ao_str,
            ],
            outputs=[
              dst_d,
              dst_s,
              dst_ao,
            ],
            device=self.device,
          )
        src_d, dst_d = dst_d, src_d
        src_s, dst_s = dst_s, src_s
        src_ao, dst_ao = dst_ao, src_ao
