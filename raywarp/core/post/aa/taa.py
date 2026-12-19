"""Lightweight 1-spp temporal anti-aliasing (`aa.mode="taa"`): per-world 16-tap Halton(2, 3)
sub-pixel jitter stored on `Temporal` (0 bytes in OptiX `LaunchParams`), unjittered motion
vectors, 5-tap Catmull-Rom bicubic history sampling, and log-luminance exposure-normalized
YCoCg 3x3 variance clipping on linear HDR.

Mutually exclusive with FXAA (`aa.post` / `aa.mode="fxaa"`). Every buffer is pre-allocated and
indexed by `Temporal.frame[w] % 2`, so every launch has fixed addresses (100 % CUDA-graph
capturable, zero host sync) and per-world RL episode resets (`Temporal.reset_history[w]`) clear
only reset worlds without disturbing other worlds.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import warp as wp

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_HDR,
  OUT_HDR_SQRT,
  OUT_MISS_FAR,
  FlowStatus,
)
from raywarp.core.kernels.abi.structs import (
  WANT_RGB,
  Lens,
  OutputArrays,
  f16s,
  f32s,
  skipped,
  u8s,
  vec3hs,
  vec3s,
)
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.state import HALF_MAX, Temporal, read_motion
from raywarp.core.shade.ao import contact
from raywarp.core.trace.rays import camera

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Maximum accumulated Halton cycle length (matches 16-tap Halton(2, 3) jitter).
_TAA_MAX_HIST: Final = 16
# Steady-state blend weight floor (1 / 16).
_TAA_MIN_ALPHA: Final = 0.0625
# Variance clipping half-extent gamma (wider when static, tighter under motion).
_TAA_GAMMA_STATIC: Final = 1.25
_TAA_GAMMA_MOVING: Final = 1.0


@wp.func
def _read_depth(
  # In:
  out: OutputArrays,
  w: int,
  adr: int,
) -> float:
  """Reads pixel depth (float32 or float16)."""
  if out_half(out.half, wp.static(OUT_DEPTH)):
    return float(f16s(out, out.table.depth16, 1)[w, adr])
  return f32s(out, out.table.depth)[w, adr]


@wp.func(inline=True)
def _log1p_over_x(l: float) -> float:
  """Exact `log(1 + l) / l`: zero-transcendental minimax [2/2] rational (`< 1.3e-6` rel error)
  for exposed scene pixels `l <= 1.0`, exact `wp.log(1 + l) / l` for bright HDR `l > 1.0`."""
  if l <= 1.0:
    return (1.0 + l * (0.60025814 + l * 0.01961522)) / (1.0 + l * (1.10023141 + l * 0.23674889))
  return wp.log(1.0 + l) / l


@wp.func(inline=True)
def _hdr_compress_clean(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Log-luminance HDR compression on already-sanitized non-negative linear HDR `c`."""
  l = wp.max(color.luminance(c), 0.0)
  return c * _log1p_over_x(l)


@wp.func
def _hdr_compress(
  # In:
  c_exp: wp.vec3,
) -> wp.vec3:
  """Log-luminance HDR compression `c * log(1 + Y) / Y`: suppresses fireflies while preserving
  full float32 dynamic range across physical outdoor HDR (>= 1e5 nits) without hard-clipping."""
  return _hdr_compress_clean(color.sanitize_hdr(c_exp))


@wp.func
def _hdr_uncompress(
  # In:
  c_tm: wp.vec3,
) -> wp.vec3:
  """Exact inverse of `_hdr_compress`: `c_tm * (exp(Y_tm) - 1) / Y_tm`."""
  c = wp.max(c_tm, wp.vec3(0.0))
  l_tm = wp.min(wp.max(color.luminance(c), 0.0), 40.0)
  if l_tm <= 0.69314718:
    inv_scale = (1.0 + l_tm * (0.11694051 + l_tm * 0.01979384)) / (
      1.0 + l_tm * (-0.38305666 + l_tm * 0.04462073)
    )
  else:
    inv_scale = (wp.exp(l_tm) - 1.0) / l_tm
  return c * inv_scale


@wp.func
def rgb_to_ycocg(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Linear RGB -> YCoCg color space."""
  y = 0.25 * c[0] + 0.5 * c[1] + 0.25 * c[2]
  co = 0.5 * c[0] - 0.5 * c[2]
  cg = -0.25 * c[0] + 0.5 * c[1] - 0.25 * c[2]
  return wp.vec3(y, co, cg)


@wp.func
def ycocg_to_rgb(
  # In:
  ycc: wp.vec3,
) -> wp.vec3:
  """YCoCg -> linear RGB color space."""
  t = ycc[0] - ycc[2]
  return wp.vec3(t + ycc[1], ycc[0] + ycc[2], t - ycc[1])


@wp.func
def _clip_aabb(
  # In:
  aabb_min: wp.vec3,
  aabb_max: wp.vec3,
  sample: wp.vec3,
) -> tuple[wp.vec3, float]:
  """Clips `sample` toward the box center onto `[aabb_min, aabb_max]`, returning `(clipped,
  max_unit)` where `max_unit > 1` measures how far outside the variance box the history lay."""
  box_c = 0.5 * (aabb_max + aabb_min)
  box_e = 0.5 * (aabb_max - aabb_min) + wp.vec3(1.0e-6)
  v_clip = sample - box_c
  v_unit = wp.vec3(v_clip[0] / box_e[0], v_clip[1] / box_e[1], v_clip[2] / box_e[2])
  max_unit = wp.max(wp.abs(v_unit[0]), wp.max(wp.abs(v_unit[1]), wp.abs(v_unit[2])))
  if max_unit > 1.0:
    return box_c + v_clip / max_unit, max_unit
  return sample, max_unit


@wp.func
def _prev_depth_consistent(
  # In:
  tmp: Temporal,
  w: int,
  cur_slot: int,
  prev_slot: int,
  c_adr: int,
  width: int,
  height: int,
  adr: int,
  px_prev: int,
  py_prev: int,
) -> bool:
  """Rejects history on visibility/scale pop-ins and sky<->foreground transitions while tolerating
  sub-pixel Halton jitter across silhouettes via a 3x3 previous-depth fallback."""
  if tmp.gz.shape[1] != 2:
    return True
  cur_z = float(tmp.gz[w, cur_slot, adr])
  prev_z = float(tmp.gz[w, prev_slot, c_adr + py_prev * width + px_prev])
  if cur_z == 0.0 and prev_z == 0.0:
    return True
  if cur_z > 0.0 and prev_z > 0.0 and wp.abs(cur_z - prev_z) <= 0.15 * wp.max(cur_z, prev_z) + 0.02:
    return True
  for ky in range(-1, 2):
    ny = wp.clamp(py_prev + ky, 0, height - 1)
    for kx in range(-1, 2):
      nx = wp.clamp(px_prev + kx, 0, width - 1)
      nz = float(tmp.gz[w, prev_slot, c_adr + ny * width + nx])
      if cur_z == 0.0:
        if nz == 0.0:
          return True
      elif nz > 0.0 and wp.abs(cur_z - nz) <= 0.15 * wp.max(cur_z, nz) + 0.02:
        return True
  return False


@wp.func
def _neighborhood_stats(
  # In:
  out: OutputArrays,
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  exp_s: float,
  lens: Lens,
  cur_tm: wp.vec3,
  ao_att: wp.vec3,
) -> tuple[int, wp.vec3, wp.vec3, bool]:
  """Returns `(closest_depth_adr, ycocg_mean, ycocg_stddev, is_depth_edge)` over the 3x3 window in
  compressed YCoCg space (unweighted moments over tone-compressed samples, reusing `cur_tm` and
  applying pre-TAA contact AO attenuation `ao_att`)."""
  best_z = float(1.0e30)
  max_z = float(0.0)
  any_hit = bool(False)
  any_miss = bool(False)
  best_adr = cam_adr + y * width + x
  m1 = wp.vec3(0.0)
  m2 = wp.vec3(0.0)
  radial = out_on(out.bits, wp.static(OUT_DEPTH_RADIAL))
  miss_far = out_on(out.bits, wp.static(OUT_MISS_FAR))
  half = out_half(out.half, wp.static(OUT_DEPTH))
  hdr_sqrt = out_on(out.bits, wp.static(OUT_HDR_SQRT))
  hdr_half = out_half(out.half, wp.static(OUT_HDR))
  for ky in range(-1, 2):
    ny = wp.clamp(y + ky, 0, height - 1)
    row_off = cam_adr + ny * width
    for kx in range(-1, 2):
      nx = wp.clamp(x + kx, 0, width - 1)
      nadr = row_off + nx
      if half:
        nz = float(f16s(out, out.table.depth16, 1)[w, nadr])
      else:
        nz = f32s(out, out.table.depth)[w, nadr]
      is_hit = not camera.is_depth_miss(nz, lens, radial, miss_far, half)
      if is_hit:
        any_hit = True
        if nz < best_z:
          best_z = nz
          best_adr = nadr
        if nz > max_z:
          max_z = nz
      else:
        any_miss = True
      if kx == 0 and ky == 0:
        nycc = rgb_to_ycocg(cur_tm)
      elif hdr_sqrt:
        s = wp.vec3(vec3hs(out, out.table.hdr16)[w, nadr])
        nycc = rgb_to_ycocg(_hdr_compress_clean(wp.cw_mul(wp.cw_mul(s, s), ao_att) * exp_s))
      elif hdr_half:
        nc = wp.cw_mul(wp.vec3(vec3hs(out, out.table.hdr16)[w, nadr]), ao_att) * exp_s
        nycc = rgb_to_ycocg(_hdr_compress(nc))
      else:
        nc = wp.cw_mul(vec3s(out, out.table.hdr)[w, nadr], ao_att) * exp_s
        nycc = rgb_to_ycocg(_hdr_compress(nc))
      m1 += nycc
      m2 += wp.cw_mul(nycc, nycc)
  inv_n = wp.static(1.0 / 9.0)
  mu = m1 * inv_n
  sigma = wp.vec3(
    wp.sqrt(wp.max(m2[0] * inv_n - mu[0] * mu[0], 0.0)),
    wp.sqrt(wp.max(m2[1] * inv_n - mu[1] * mu[1], 0.0)),
    wp.sqrt(wp.max(m2[2] * inv_n - mu[2] * mu[2], 0.0)),
  )
  is_depth_edge = (any_hit and any_miss) or (any_hit and (max_z - best_z) > 0.10 * wp.max(best_z, 1.0e-3))
  return best_adr, mu, sigma, is_depth_edge


@wp.func(inline=True)
def _pack_hdr(
  # In:
  c: wp.vec3,
) -> wp.vec4h:
  """Sanitizes and packs linear HDR as `sqrt(c)` in 64-bit aligned float16 `vec4h` (8 B/px; covers
  `[3.6e-15, 4.29e9]` without clipping >65,504 nits or underflowing dark interiors, enabling
  single `LDG.E.64` / `STG.E.64` transactions across 5-tap Catmull-Rom fetches)."""
  s = color.sanitize_hdr(c)
  return wp.vec4h(
    wp.float16(wp.min(wp.sqrt(s[0]), wp.static(HALF_MAX))),
    wp.float16(wp.min(wp.sqrt(s[1]), wp.static(HALF_MAX))),
    wp.float16(wp.min(wp.sqrt(s[2]), wp.static(HALF_MAX))),
    wp.float16(0.0),
  )


@wp.func(inline=True)
def _unpack_hdr(
  # In:
  h: wp.vec4h,
) -> wp.vec3:
  """Decodes sqrt-encoded 64-bit FP16 `vec4h` TAA history back to linear HDR."""
  v = wp.vec3(float(h[0]), float(h[1]), float(h[2]))
  return wp.cw_mul(v, v)


@wp.func(inline=True)
def _fetch_compressed(
  # In:
  history: wp.array3d[wp.vec4h],
  w: int,
  slot: int,
  idx: int,
  exp_s: float,
) -> wp.vec3:
  """Fetches one sqrt-FP16 history texel into exposure-normalized log-luminance compressed space
  (history was sanitized when packed, skipping redundant per-tap NaN/Inf sanitization)."""
  return _hdr_compress_clean(_unpack_hdr(history[w, slot, idx]) * exp_s)


@wp.func
def _sample_catmull_rom_5tap(
  # In:
  history: wp.array3d[wp.vec4h],
  w: int,
  slot: int,
  cam_adr: int,
  width: int,
  height: int,
  p: wp.vec2,
  exp_s: float,
) -> wp.vec3:
  """5-tap Catmull-Rom bicubic history fetch at pixel position `p` (pixel centres at i + 0.5)
  evaluated in exposure-normalized compressed space (`_hdr_compress`) so negative filter lobes
  never ring around bright HDR highlights."""
  sp = p - wp.vec2(0.5, 0.5)
  base_x = wp.floor(sp[0])
  base_y = wp.floor(sp[1])
  fx = sp[0] - base_x
  fy = sp[1] - base_y
  bx = int(base_x)
  by = int(base_y)
  # Exact 1-tap fast path for static / integer-aligned motion (wx1=wy1=1, all other weights=0).
  if wp.abs(fx) < 1.0e-5 and wp.abs(fy) < 1.0e-5:
    ix = wp.clamp(bx, 0, width - 1)
    iy = wp.clamp(by, 0, height - 1)
    return _fetch_compressed(history, w, slot, cam_adr + iy * width + ix, exp_s)
  # 1D Catmull-Rom weights for taps -1, 0, +1, +2.
  wx0 = fx * (-0.5 + fx * (1.0 - 0.5 * fx))
  wx1 = 1.0 + fx * fx * (-2.5 + 1.5 * fx)
  wx2 = fx * (0.5 + fx * (2.0 - 1.5 * fx))
  wx3 = fx * fx * (-0.5 + 0.5 * fx)
  wy0 = fy * (-0.5 + fy * (1.0 - 0.5 * fy))
  wy1 = 1.0 + fy * fy * (-2.5 + 1.5 * fy)
  wy2 = fy * (0.5 + fy * (2.0 - 1.5 * fy))
  wy3 = fy * fy * (-0.5 + 0.5 * fy)
  ix0 = wp.clamp(bx - 1, 0, width - 1)
  ix1 = wp.clamp(bx, 0, width - 1)
  ix2 = wp.clamp(bx + 1, 0, width - 1)
  ix3 = wp.clamp(bx + 2, 0, width - 1)
  row0 = cam_adr + wp.clamp(by - 1, 0, height - 1) * width
  row1 = cam_adr + wp.clamp(by, 0, height - 1) * width
  row2 = cam_adr + wp.clamp(by + 1, 0, height - 1) * width
  row3 = cam_adr + wp.clamp(by + 2, 0, height - 1) * width
  t11 = _fetch_compressed(history, w, slot, row1 + ix1, exp_s)
  t12 = _fetch_compressed(history, w, slot, row1 + ix2, exp_s)
  t21 = _fetch_compressed(history, w, slot, row2 + ix1, exp_s)
  t22 = _fetch_compressed(history, w, slot, row2 + ix2, exp_s)
  s0 = (
    _fetch_compressed(history, w, slot, row0 + ix1, exp_s) * wx1
    + _fetch_compressed(history, w, slot, row0 + ix2, exp_s) * wx2
  )
  s1 = (
    _fetch_compressed(history, w, slot, row1 + ix0, exp_s) * wx0
    + t11 * wx1
    + t12 * wx2
    + _fetch_compressed(history, w, slot, row1 + ix3, exp_s) * wx3
  )
  s2 = (
    _fetch_compressed(history, w, slot, row2 + ix0, exp_s) * wx0
    + t21 * wx1
    + t22 * wx2
    + _fetch_compressed(history, w, slot, row2 + ix3, exp_s) * wx3
  )
  s3 = (
    _fetch_compressed(history, w, slot, row3 + ix1, exp_s) * wx1
    + _fetch_compressed(history, w, slot, row3 + ix2, exp_s) * wx2
  )
  acc = s0 * wy0 + s1 * wy1 + s2 * wy2 + s3 * wy3
  w_sum = (wx1 + wx2) * (wy0 + wy3) + (wx0 + wx1 + wx2 + wx3) * (wy1 + wy2)
  lo = wp.min(wp.min(t11, t12), wp.min(t21, t22))
  hi = wp.max(wp.max(t11, t12), wp.max(t21, t22))
  return wp.min(wp.max(acc / wp.max(w_sum, 1.0e-6), lo), hi)


@wp.kernel
def _taa_reset(
  # In:
  mask: wp.array1d[bool],
  # Out:
  history: wp.array3d[wp.vec4h],
  hist_len: wp.array3d[wp.uint8],
):
  """Zeroes TAA history buffers and lengths only for masked worlds (empty mask: all)."""
  w, i = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    zero = wp.vec4h(wp.float16(0.0), wp.float16(0.0), wp.float16(0.0), wp.float16(0.0))
    history[w, 0, i] = zero
    history[w, 1, i] = zero
    hist_len[w, 0, i] = wp.uint8(0)
    hist_len[w, 1, i] = wp.uint8(0)


@wp.func(inline=True)
def resolve_pixel(  # noqa: PLR0915 (TAA resolve with variance clipping & coherent shadow rejection)
  # In:
  out: OutputArrays,
  tmp: Temporal,
  lens: Lens,
  w: int,
  c: int,
  c_adr: int,
  i: int,
  width: int,
  height: int,
  exp_s: float,
  disp_exp: float,
  ao_att: wp.vec3,
  # In / Out:
  history: wp.array3d[wp.vec4h],
  hist_len: wp.array3d[wp.uint8],
) -> wp.vec3:
  """Resolves pixel `i` of camera `c` in world `w` with 5-tap Catmull-Rom history +
  exposure-normalized log-luminance YCoCg 3x3 variance clipping (with optional pre-TAA contact AO
  attenuation `ao_att`), writes ping-pong FP16 `history[w, cur_slot, adr]` and
  `hist_len[w, cur_slot, adr]`, and returns the resolved exposed linear HDR (`resolved_hdr *
  disp_exp`) for immediate display/grading without a write-back pass."""
  adr = c_adr + i
  cur_slot = tmp.frame[w] % 2
  prev_slot = 1 - cur_slot
  cur_hdr = wp.cw_mul(color.sanitize_hdr(_read_hdr(out, w, adr)), ao_att)
  cur_tm = _hdr_compress_clean(cur_hdr * exp_s)

  is_reset = tmp.reset_history[w] != wp.uint8(0) or tmp.count[w, c] == 0
  if is_reset:
    history[w, cur_slot, adr] = _pack_hdr(cur_hdr)
    hist_len[w, cur_slot, adr] = wp.uint8(1)
    return cur_hdr * disp_exp

  y = i // width
  x = i - y * width
  best_adr, mu, sigma, is_depth_edge = _neighborhood_stats(
    out, w, c_adr, x, y, width, height, exp_s, lens, cur_tm, ao_att
  )
  mv = read_motion(tmp, w, best_adr)
  status = int(u8s(out, out.table.flow_status, 1)[w, best_adr])
  p_prev = wp.vec2(float(x) + 0.5, float(y) + 0.5) + mv
  in_bounds = p_prev[0] >= 0.0 and p_prev[1] >= 0.0 and p_prev[0] < float(width) and p_prev[1] < float(height)
  # Sub-pixel Halton jitter across silhouettes marks edge pixels as `OCCLUDED` even when static;
  # let YCoCg 3x3 variance AABB clipping handle disocclusions instead of resetting history on edges.
  valid_status = (
    status != wp.static(int(FlowStatus.UNKNOWN))
    and status != wp.static(int(FlowStatus.OUT_OF_FRAME))
    and status != wp.static(int(FlowStatus.BEHIND))
  )
  px_prev = wp.clamp(int(wp.floor(p_prev[0])), 0, width - 1)
  py_prev = wp.clamp(int(wp.floor(p_prev[1])), 0, height - 1)
  prev_n = int(hist_len[w, prev_slot, c_adr + py_prev * width + px_prev])
  depth_ok = _prev_depth_consistent(tmp, w, cur_slot, prev_slot, c_adr, width, height, adr, px_prev, py_prev)
  if not in_bounds or not valid_status or prev_n <= 0 or not depth_ok:
    history[w, cur_slot, adr] = _pack_hdr(cur_hdr)
    hist_len[w, cur_slot, adr] = wp.uint8(1)
    return cur_hdr * disp_exp
  is_static = wp.length(mv) < 0.25
  gamma = wp.where(is_static, wp.static(_TAA_GAMMA_STATIC), wp.static(_TAA_GAMMA_MOVING))
  hist_tm = _sample_catmull_rom_5tap(history, w, prev_slot, c_adr, width, height, p_prev, exp_s)
  hist_ycc = rgb_to_ycocg(hist_tm)
  # Coherent lighting/shadow disocclusion on continuous surfaces (`mv == 0` moving shadows):
  # On static glass/specular rims, converged `hist_ycc` tracks the local mean `mu` (`d_mu` stays
  # within `~1.3 * sigma_y` and `cur_ycc` bounces around `mu`), whereas a sweeping shadow shifts
  # the entire 3x3 neighborhood coherently so `hist_ycc` is stranded far outside `mu` on the
  # opposite side from `cur_ycc` (`d_mu > max(0.14, 1.3 * sigma_y)` AND `d_mu > 1.5 * d_cur_mu`).
  # Gate strictly on this stranded-history condition so glass & glossy rims get `react == 0` and
  # converge cleanly, while moving shadows across flat floors stay ghost-free.
  react = float(0.0)
  if not is_depth_edge:
    cur_ycc = rgb_to_ycocg(cur_tm)
    d_cur = (
      wp.abs(hist_ycc[0] - cur_ycc[0])
      + 0.5 * (wp.abs(hist_ycc[1] - cur_ycc[1]) + wp.abs(hist_ycc[2] - cur_ycc[2]))
    )
    d_mu = wp.abs(hist_ycc[0] - mu[0]) + 0.5 * (wp.abs(hist_ycc[1] - mu[1]) + wp.abs(hist_ycc[2] - mu[2]))
    d_cur_mu = wp.abs(cur_ycc[0] - mu[0]) + 0.5 * (wp.abs(cur_ycc[1] - mu[1]) + wp.abs(cur_ycc[2] - mu[2]))
    d_change = wp.min(d_cur, d_mu)
    same_dir = (hist_ycc[0] - cur_ycc[0]) * (hist_ycc[0] - mu[0]) > 0.0
    thresh = wp.max(0.14, 1.3 * sigma[0])
    if same_dir and d_mu > thresh and d_mu > 1.5 * d_cur_mu:
      t_react = wp.clamp((d_change - thresh) / 0.16, 0.0, 1.0)
      react = t_react * t_react * (3.0 - 2.0 * t_react)
  gamma = gamma * (1.0 - react) + 0.50 * react
  clipped_ycc, max_unit = _clip_aabb(mu - sigma * gamma, mu + sigma * gamma, hist_ycc)
  clipped_tm = wp.max(ycocg_to_rgb(clipped_ycc), wp.vec3(0.0))
  # Decay history length when the reprojected sample lies far outside the current neighborhood's
  # variance box (static DR color/lighting swaps or disoccluded shadows), while softening static
  # pixel resets to `min(prev_n, 4)` so stochastic Fresnel / glass rims never stipple.
  clip_err = wp.length(hist_ycc - clipped_ycc)
  if max_unit > 4.0 and clip_err > 0.08:
    new_n = wp.where(is_static, wp.min(prev_n, 4), 1)
  elif max_unit > 2.5 and clip_err > 0.04:
    new_n = wp.min(prev_n, wp.where(is_static, 6, 2))
  else:
    new_n = wp.min(prev_n + 1, wp.static(_TAA_MAX_HIST))
  alpha = wp.max(wp.static(_TAA_MIN_ALPHA), 1.0 / float(new_n))
  if react > 0.0:
    alpha = wp.max(alpha, wp.static(_TAA_MIN_ALPHA) * (1.0 - react) + 0.70 * react)
    eff_n = int(wp.round(1.0 / wp.max(alpha, wp.static(_TAA_MIN_ALPHA))))
    new_n = wp.min(new_n, wp.max(eff_n, 1))
  resolved_tm = clipped_tm * (1.0 - alpha) + cur_tm * alpha
  resolved_exp = _hdr_uncompress(resolved_tm)
  resolved_hdr = resolved_exp / exp_s
  history[w, cur_slot, adr] = _pack_hdr(resolved_hdr)
  hist_len[w, cur_slot, adr] = wp.uint8(new_n)
  if disp_exp >= 1.0e-12:
    return resolved_exp
  return resolved_hdr * disp_exp


@wp.kernel
def taa_resolve(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lens: wp.array1d[Lens],
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  worlds: wp.array1d[int],
  # In / Out:
  history: wp.array3d[wp.vec4h],
  hist_len: wp.array3d[wp.uint8],
):
  """Resolves linear HDR with 5-tap Catmull-Rom history + exposure-normalized log-luminance
  YCoCg 3x3 variance clipping into FP16 `history[w, cur_slot, adr]` (race-free read from `out.hdr`
  and `1 - cur_slot`). When `cam < 0`, batches all `-cam` uniform-resolution cameras in 1 launch."""
  uc, i = wp.tid()
  unit = uc
  c = cam
  c_adr = cam_adr
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    c_adr = lens[c].adr
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c].wants & wp.static(WANT_RGB)) == 0:
    return
  a_scale = auto_scale[w % auto_scale.shape[0], c % auto_scale.shape[1]]
  manual_exp = exposure_at(exposure, w) * lens[c].exposure
  disp_exp = manual_exp * a_scale
  exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  resolve_pixel(out, tmp, lens[c], w, c, c_adr, i, width, height, exp_s, disp_exp, wp.vec3(1.0), history, hist_len)


@functools.cache
def make_resolve_ao() -> wp.Kernel:
  """Standalone TAA resolve with pre-TAA contact AO in its own module so AO-off builds never
  compile `contact`."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4},
  )
  def taa_resolve_ao(
    # In:
    out: OutputArrays,
    tmp: Temporal,
    exposure: wp.array1d[float],
    auto_scale: wp.array2d[float],
    lens: wp.array1d[Lens],
    proxies: contact.Proxies,
    strength: float,
    cam: int,
    cam_adr: int,
    width: int,
    height: int,
    worlds: wp.array1d[int],
    # In / Out:
    history: wp.array3d[wp.vec4h],
    hist_len: wp.array3d[wp.uint8],
  ):
    """Pre-TAA contact AO + 5-tap Catmull-Rom TAA resolve (`cam < 0`: batch `-cam` cameras)."""
    uc, i = wp.tid()
    unit = uc
    c = cam
    c_adr = cam_adr
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c = uc - unit * ncam
      c_adr = lens[c].adr
    w = _unit_world(worlds, unit)
    if w < 0 or skipped(out, w) or (lens[c].wants & wp.static(WANT_RGB)) == 0:
      return
    a_scale = auto_scale[w % auto_scale.shape[0], c % auto_scale.shape[1]]
    manual_exp = exposure_at(exposure, w) * lens[c].exposure
    disp_exp = manual_exp * a_scale
    exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
    y = i // width
    x = i - y * width
    cur_exp = color.sanitize_hdr(_read_hdr(out, w, c_adr + i)) * exp_s
    att = contact.factor(
      cur_exp, out, proxies, lens[c], w, c, c_adr, x, y, width, height, strength, tmp.jitter[w]
    )
    resolve_pixel(out, tmp, lens[c], w, c, c_adr, i, width, height, exp_s, disp_exp, att, history, hist_len)

  return taa_resolve_ao


@wp.kernel
def taa_write_back(
  # In:
  tmp: Temporal,
  history: wp.array3d[wp.vec4h],
  lens: wp.array1d[Lens],
  cam: int,
  cam_adr: int,
  worlds: wp.array1d[int],
  # Out:
  out: OutputArrays,
):
  """Copies the resolved linear HDR from FP16 `history[w, cur_slot, adr]` into `out.hdr` (batches
  all `-cam` uniform-resolution cameras into 1 launch when `cam < 0`)."""
  uc, i = wp.tid()
  unit = uc
  c = cam
  c_adr = cam_adr
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    c_adr = lens[c].adr
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = c_adr + i
  cur_slot = tmp.frame[w] % 2
  store_hdr(out, w, adr, _unpack_hdr(history[w, cur_slot, adr]))


@final
class Taa[NWorld: IntVar]:
  """Pre-allocated 1-spp TAA pass (`aa.mode="taa"`), double-buffered in aligned FP16 (`vec4h`)."""

  history: wp.array[wp.vec4h, [NWorld, 2, int]]
  hist_len: wp.array[wp.uint8, [NWorld, 2, int]]

  def __init__(self, device: wp.Device, nworld: Int[NWorld], sizes: Sequence[tuple[int, int]], adr: Sequence[int]) -> None:
    """Allocates double-buffered FP16 linear HDR history and history-length buffers on `device`."""
    self.device, self.nworld = device, nworld
    self.cameras = list(zip(adr, sizes, strict=True))
    npix = sum(w * h for w, h in sizes)
    self.npix = npix
    self.history = wp.zeros((nworld, 2, npix), dtype=wp.vec4h, device=device)
    self.hist_len = wp.zeros((nworld, 2, npix), dtype=wp.uint8, device=device)
    self._no_mask = wp.zeros(0, dtype=bool, device=device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=device)
    self._ones = wp.ones((1, 1), dtype=float, device=device)

  def reset(self, worlds: wp.array[bool, [NWorld]] | wp.array[bool, [int]] | None) -> None:
    """Zeroes TAA history only for masked worlds (None: all)."""
    mask = self._no_mask if worlds is None else worlds
    wp.launch(
      _taa_reset,
      dim=(self.nworld, self.npix),
      inputs=[mask],
      outputs=[self.history, self.hist_len],
      device=self.device,
    )

  def run(
    self,
    out: OutputArrays,
    tmp: Temporal,
    exposure: wp.array[float, [int]],
    lens: wp.array[Lens, [int]],
    auto_scale: wp.array[float, [int, int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
    *,
    write_back: bool = True,
    ao: tuple[float, contact.Proxies] | None = None,
  ) -> None:
    """Runs 5-tap Catmull-Rom + exposure-normalized log-luminance YCoCg variance-clipped TAA on
    linear `out.hdr` (with optional pre-TAA contact AO `ao = (strength, proxies)`). Uniform-
    resolution multi-camera rigs batch into 1 launch per pass. Set `write_back=False` when
    downstream display reads `self.history` directly via `exposure_source.HDR_TAA_SQRT16`."""
    scale = self._ones if auto_scale is None else auto_scale
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or self.nworld
    ncam = len(self.cameras)
    resolve_k = make_resolve_ao() if ao is not None else taa_resolve
    ao_args: list[object] = [ao[1], float(ao[0])] if ao is not None else []
    if ncam >= 2 and all(sz == self.cameras[0][1] for _, sz in self.cameras):
      width, height = self.cameras[0][1]
      npix = width * height
      wp.launch(
        resolve_k,
        dim=(nunit * ncam, npix),
        inputs=[out, tmp, exposure, scale, lens, *ao_args, -ncam, 0, width, height, w_arr],
        outputs=[self.history, self.hist_len],
        device=self.device,
      )
      if write_back:
        wp.launch(
          taa_write_back,
          dim=(nunit * ncam, npix),
          inputs=[tmp, self.history, lens, -ncam, 0, w_arr],
          outputs=[out],
          device=self.device,
        )
      return
    for cam, (cam_adr, (width, height)) in enumerate(self.cameras):
      npix = width * height
      wp.launch(
        resolve_k,
        dim=(nunit, npix),
        inputs=[out, tmp, exposure, scale, lens, *ao_args, cam, cam_adr, width, height, w_arr],
        outputs=[self.history, self.hist_len],
        device=self.device,
      )
      if write_back:
        wp.launch(
          taa_write_back,
          dim=(nunit, npix),
          inputs=[tmp, self.history, lens, cam, cam_adr, w_arr],
          outputs=[out],
          device=self.device,
        )
