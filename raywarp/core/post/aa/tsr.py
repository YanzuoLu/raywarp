"""Pure-NVIDIA-Warp Temporal Super-Resolution (`v0` analytic + `v2` 2,384 B FP16 half-LR recurrent).

Supports arbitrary render-scale upsampling (`0.5x`, `0.67x`, `1.0x`) with zero host syncs,
pre-allocated double-buffered FP16 state (100% CUDA-graph capturable), zero PTX `.local` spills
(`0 B .local / 0 call.uni`), and per-world RL episode reset isolation (`reset_history[w]`).

Modes:
  - `v0` (`0 B` FP16): Analytic TSR — closest-depth 3x3 foreground MV dilation, Karis-weighted
    YCoCg variance clipping, asymmetric chroma clamp (1.25x), 5-tap Catmull-Rom history, FSR2
    `Lanczos2ApproxSq` steered by Wronski 2x2 structure tensor, Lorentzian anisotropic sub-pixel
    hit weight, FSR2 thin-feature ridge lock, Arm-NSS hysteretic instability, and Hasinoff 2-band
    Wiener merge.
  - `v2` (`2,384 B` FP16, 1,192 params): `28 -> 32 -> 8` Arm-NSS-Lite recurrent predictor running
    at half-LR by default (`4.1x` fewer FLOPs) with 4-channel warped recurrent state
    `(theta, alpha, gamma, h_rec)`, `not instance_static` dynamic flag, and Halton `(jx, jy)`
    conditioning. Weights are Apache-2.0 clean, trained strictly from scratch.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, Literal, cast, final

import numpy as np
import warp as wp

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_FLOW_STATUS,
  OUT_HDR,
  OUT_MISS_FAR,
  FlowStatus,
)
from raywarp.core.kernels.abi.structs import (
  WANT_RGB,
  EnvironmentArrays,
  Lens,
  OutputArrays,
  OutputTable,
  f16s,
  f32s,
  skipped,
  u8s,
  u32s,
)
from raywarp.core.kernels.abi.tables import batched1d, exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr, write_display
from raywarp.core.post.aa.taa import (
  _hdr_compress,
  _hdr_uncompress,
  _pack_hdr,
  _sample_catmull_rom_5tap,
  rgb_to_ycocg,
  ycocg_to_rgb,
)
from raywarp.core.post.aa.tsr_weights import load_v2_half_lr_weights
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.grading import color, transform
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.temporal.state import HALF_MAX, TEMPORAL_MOTION16, Temporal, read_motion
from raywarp.core.trace.rays import camera

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

type TsrVariant = Literal["v0", "v2"]

_TSR_MAX_HIST: Final = 64
_TSR_MIN_ALPHA: Final = 0.05
_TSR_STATIC_MIN_ALPHA: Final = 0.02
_TSR_GAMMA_STATIC: Final = 1.45
_TSR_GAMMA_MOVING: Final = 0.95
_TSR_CHROMA_RATIO: Final = 1.25
_TSR_BASE_WIENER_K: Final = 0.70

V2_IN: Final = 28
V2_HID: Final = 32
V2_OUT: Final = 8
# L2-resident world chunk size for ephemeral 1-frame LR/predictor scratch (32w @ 256^2 = 72 MiB,
# fits 100% inside Blackwell's 128 MiB L2 and cuts scratch VRAM from 1,152 -> 72 MiB at 512w).
TSR_SCRATCH_CHUNK: Final = 32


@wp.func(inline=True)
def _silu_clamped(z: float) -> float:
  """Clamped SiLU activation matching the differentiable PyTorch mirror."""
  zc = wp.clamp(z, -8.0, 8.0)
  return z / (1.0 + wp.exp(-zc))


@wp.func(inline=True)
def _sigmoid_clamped(z: float) -> float:
  """Clamped sigmoid activation preventing FP32/FP16 overflow."""
  zc = wp.clamp(z, -12.0, 12.0)
  return 1.0 / (1.0 + wp.exp(-zc))


@wp.func(inline=True)
def _sharpen_theta(p: float) -> float:
  """Arm-NSS rectification trust S-curve: `p^2 / (p^2 + (1 - p)^2)`."""
  pc = wp.clamp(p, 0.0, 1.0)
  p2 = pc * pc
  q = 1.0 - pc
  return p2 / wp.max(p2 + q * q, 1.0e-6)


@wp.func(inline=True)
def _lanczos2_approx_sq(x2: float) -> float:
  """FSR2 zero-trig radial Lanczos-2 approximation on squared distance `x2 in [0, 4]`."""
  d2 = wp.min(wp.max(x2, 0.0), 4.0)
  a = 0.4 * d2 - 1.0
  b = 0.25 * d2 - 1.0
  return (1.5625 * a * a - 0.5625) * (b * b)


@wp.func(inline=True)
def _karis_weight(y_tm: float) -> float:
  """Karis tone-compression weight suppressing 1-pixel HDR fireflies in moments and upsampling."""
  return 1.0 / (1.0 + wp.max(y_tm, 0.0))


@wp.func(inline=True)
def _clip_aabb_asym(mu: wp.vec3, ext: wp.vec3, sample: wp.vec3) -> wp.vec3:
  """Clips `sample` along the ray toward `mu` onto `[mu - ext, mu + ext]`."""
  box_e = ext + wp.vec3(1.0e-6)
  v = sample - mu
  m = wp.max(wp.abs(v[0]) / box_e[0], wp.max(wp.abs(v[1]) / box_e[1], wp.abs(v[2]) / box_e[2]))
  if m > 1.0:
    return mu + v / m
  return sample


@wp.func(inline=True)
def _dot4h(w: wp.vec4h, x: wp.vec4) -> float:
  """Dot product of one packed FP16 `vec4h` weight row with a `vec4` input."""
  return float(w[0]) * x[0] + float(w[1]) * x[1] + float(w[2]) * x[2] + float(w[3]) * x[3]


@wp.func(inline=True)
def _sample_vec4h_bilinear(
  buf: wp.array3d[wp.vec4h],
  w: int,
  slot: int,
  cam_adr: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec4:
  """Bilinear fetch from a double-buffered `wp.vec4h` map at pixel-center coords `p`."""
  q = p - wp.vec2(0.5, 0.5)
  bx = int(wp.floor(q[0]))
  by = int(wp.floor(q[1]))
  fx = q[0] - float(bx)
  fy = q[1] - float(by)
  x0 = wp.clamp(bx, 0, width - 1)
  x1 = wp.clamp(bx + 1, 0, width - 1)
  y0 = wp.clamp(by, 0, height - 1)
  y1 = wp.clamp(by + 1, 0, height - 1)
  v00 = wp.vec4(buf[w, slot, cam_adr + y0 * width + x0])
  v10 = wp.vec4(buf[w, slot, cam_adr + y0 * width + x1])
  v01 = wp.vec4(buf[w, slot, cam_adr + y1 * width + x0])
  v11 = wp.vec4(buf[w, slot, cam_adr + y1 * width + x1])
  top = v00 * (1.0 - fx) + v10 * fx
  bot = v01 * (1.0 - fx) + v11 * fx
  return top * (1.0 - fy) + bot * fy


@wp.func(inline=True)
def _sample_vec4h_2d_bilinear(
  buf: wp.array2d[wp.vec4h],
  w: int,
  cam_adr: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec4:
  """Bilinear fetch from a single-buffered `wp.vec4h` predictor map at pixel-center coords `p`."""
  q = p - wp.vec2(0.5, 0.5)
  bx = int(wp.floor(q[0]))
  by = int(wp.floor(q[1]))
  fx = q[0] - float(bx)
  fy = q[1] - float(by)
  x0 = wp.clamp(bx, 0, width - 1)
  x1 = wp.clamp(bx + 1, 0, width - 1)
  y0 = wp.clamp(by, 0, height - 1)
  y1 = wp.clamp(by + 1, 0, height - 1)
  v00 = wp.vec4(buf[w, cam_adr + y0 * width + x0])
  v10 = wp.vec4(buf[w, cam_adr + y0 * width + x1])
  v01 = wp.vec4(buf[w, cam_adr + y1 * width + x0])
  v11 = wp.vec4(buf[w, cam_adr + y1 * width + x1])
  top = v00 * (1.0 - fx) + v10 * fx
  bot = v01 * (1.0 - fx) + v11 * fx
  return top * (1.0 - fy) + bot * fy


@wp.func(inline=True)
def _prev_depth_range_lr(
  prev_gz: wp.array3d[wp.float16],
  w: int,
  prev_slot: int,
  cam_adr: int,
  rw: int,
  rh: int,
  p: wp.vec2,
) -> wp.vec2:
  """(min, max) planar depth over the 2x2 previous-frame LR cells around `p`."""
  q = p - wp.vec2(0.5, 0.5)
  x0 = wp.clamp(int(wp.floor(q[0])), 0, rw - 1)
  x1 = wp.clamp(int(wp.ceil(q[0])), 0, rw - 1)
  y0 = wp.clamp(int(wp.floor(q[1])), 0, rh - 1)
  y1 = wp.clamp(int(wp.ceil(q[1])), 0, rh - 1)
  z00 = float(prev_gz[w, prev_slot, cam_adr + y0 * rw + x0])
  z10 = float(prev_gz[w, prev_slot, cam_adr + y0 * rw + x1])
  z01 = float(prev_gz[w, prev_slot, cam_adr + y1 * rw + x0])
  z11 = float(prev_gz[w, prev_slot, cam_adr + y1 * rw + x1])
  lo = wp.min(wp.min(z00, z10), wp.min(z01, z11))
  hi = wp.max(wp.max(z00, z10), wp.max(z01, z11))
  if z00 <= 0.0 or z10 <= 0.0 or z01 <= 0.0 or z11 <= 0.0:
    hi = 1.0e20
  return wp.vec2(lo, hi)


@wp.func(inline=True)
def _ridge_score(
  yc: float,
  y00: float,
  y01: float,
  y02: float,
  y10: float,
  y12: float,
  y20: float,
  y21: float,
  y22: float,
) -> float:
  """Smooth FSR2-style thin-feature ridge detector (wires, blinds, micro-bars)."""
  # Opposing pair contrasts: positive when center exceeds or falls below both opposite neighbors.
  h_hi = yc - wp.max(y10, y12)
  h_lo = wp.min(y10, y12) - yc
  v_hi = yc - wp.max(y01, y21)
  v_lo = wp.min(y01, y21) - yc
  d1_hi = yc - wp.max(y00, y22)
  d1_lo = wp.min(y00, y22) - yc
  d2_hi = yc - wp.max(y02, y20)
  d2_lo = wp.min(y02, y20) - yc
  c_max = wp.max(
    wp.max(wp.max(h_hi, h_lo), wp.max(v_hi, v_lo)),
    wp.max(wp.max(d1_hi, d1_lo), wp.max(d2_hi, d2_lo)),
  )
  return wp.clamp((c_max - 0.03) / 0.12, 0.0, 1.0)


@wp.func(inline=True)
def _structure_tensor_2x2(
  y00: float,
  y01: float,
  y02: float,
  y10: float,
  y11: float,
  y12: float,
  y20: float,
  y21: float,
  y22: float,
) -> wp.vec4:
  """Wronski 2x2 luminance structure tensor over 3x3 -> `(aniso_A, e2_x, e2_y, lam1)`."""
  ix0 = 0.5 * ((y01 - y00) + (y11 - y10))
  iy0 = 0.5 * ((y10 - y00) + (y11 - y01))
  ix1 = 0.5 * ((y02 - y01) + (y12 - y11))
  iy1 = 0.5 * ((y11 - y01) + (y12 - y02))
  ix2 = 0.5 * ((y11 - y10) + (y21 - y20))
  iy2 = 0.5 * ((y20 - y10) + (y21 - y11))
  ix3 = 0.5 * ((y12 - y11) + (y22 - y21))
  iy3 = 0.5 * ((y21 - y11) + (y22 - y12))
  jxx = ix0 * ix0 + ix1 * ix1 + ix2 * ix2 + ix3 * ix3
  jxy = ix0 * iy0 + ix1 * iy1 + ix2 * iy2 + ix3 * iy3
  jyy = iy0 * iy0 + iy1 * iy1 + iy2 * iy2 + iy3 * iy3
  tr = 0.5 * (jxx + jyy)
  df = 0.5 * (jxx - jyy)
  rad = wp.sqrt(wp.max(df * df + jxy * jxy, 0.0))
  lam1 = tr + rad
  lam2 = wp.max(tr - rad, 0.0)
  aniso = (lam1 - lam2) / (lam1 + lam2 + 1.0e-5)
  e1x = 1.0
  e1y = 0.0
  if rad > 1.0e-6:
    if jxx >= jyy:
      e1x = lam1 - jyy
      e1y = jxy
    else:
      e1x = jxy
      e1y = lam1 - jxx
    inv_len = 1.0 / wp.max(wp.sqrt(e1x * e1x + e1y * e1y), 1.0e-6)
    e1x *= inv_len
    e1y *= inv_len
  return wp.vec4(aniso, -e1y, e1x, lam1)


@wp.func(inline=True)
def _eval_hidden_28(
  w1: wp.array1d[wp.vec4h],
  b1: wp.array1d[wp.vec4h],
  j: int,
  x0: wp.vec4,
  x1: wp.vec4,
  x2: wp.vec4,
  x3: wp.vec4,
  x4: wp.vec4,
  x5: wp.vec4,
  x6: wp.vec4,
) -> float:
  """Evaluates one hidden unit of the 28-input FP16 MLP in registers."""
  base = j * 7
  bv = b1[j >> 2]
  z = (
    _dot4h(w1[base + 0], x0)
    + _dot4h(w1[base + 1], x1)
    + _dot4h(w1[base + 2], x2)
    + _dot4h(w1[base + 3], x3)
    + _dot4h(w1[base + 4], x4)
    + _dot4h(w1[base + 5], x5)
    + _dot4h(w1[base + 6], x6)
    + float(bv[j & 3])
  )
  return _silu_clamped(z)


@wp.func(inline=True)
def _aniso_lanczos_weight(dx: float, dy: float, aniso: float, e2x: float, e2y: float, bias: float) -> float:
  """FSR2 `Lanczos2ApproxSq` evaluated on Wronski 2x2 structure-tensor anisotropic distance."""
  d_par = dx * e2x + dy * e2y
  d_perp = dx * e2y - dy * e2x
  s_perp = 1.0 + 1.2 * aniso
  s_par = 1.0 / s_perp
  d2 = (d_perp * d_perp * s_perp + d_par * d_par * s_par) * (bias * bias)
  return _lanczos2_approx_sq(d2)


@wp.func(inline=True)
def _read_depth_lr(out: OutputArrays, w: int, adr: int) -> float:
  """Reads LR pixel depth (float32 or float16)."""
  if out_half(out.half, wp.static(OUT_DEPTH)):
    return float(f16s(out, out.table.depth16, 1)[w, adr])
  return f32s(out, out.table.depth)[w, adr]


@wp.func(inline=True)
def _view_exp(exposure: wp.array1d[float], auto_scale: wp.array2d[float], lens: Lens, w: int, c: int) -> float:
  """Per-view exposure scale (`world_exp * lens.exposure * auto_scale[w, c]`, floored at 1e-12)."""
  a_scale = auto_scale[w % auto_scale.shape[0], c % auto_scale.shape[1]]
  manual_exp = exposure_at(exposure, w) * lens.exposure
  return wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)


@wp.kernel
def tsr_analysis_lr(  # noqa: PLR0915
  # In:
  lr_out: OutputArrays,
  tmp: Temporal,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lr_lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  unit_offset: int,
  cam: int,
  cam_adr_lr: int,
  rw: int,
  rh: int,
  # In / Out:
  lr_instab: wp.array3d[wp.vec4h],
  # Out:
  lr_mu: wp.array2d[wp.vec3h],
  lr_sigma: wp.array2d[wp.vec3h],
  lr_mv_dil: wp.array2d[wp.vec2h],
  lr_struct: wp.array2d[wp.vec4h],
  lr_flags: wp.array2d[wp.vec4h],
):
  """LR analysis: foreground MV dilation, Karis YCoCg moments, structure tensor, ridge & instab.
  Supports `HDR`/`HDR16`/`HDR_SQRT16`, `depth16`/`OUT_DEPTH_RADIAL`/`OUT_MISS_FAR`, active `worlds`,
  `skipped`, `WANT_RGB`, L2-chunked scratch (`unit_offset`), and batched multi-cam (`cam < 0`)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    local_unit = uc // ncam
    c_id = uc - local_unit * ncam
    c_adr = lr_lens[c_id].adr
  else:
    local_unit = uc
    c_id = cam
    c_adr = cam_adr_lr
  w = _unit_world(worlds, unit_offset + local_unit)
  if w < 0 or skipped(lr_out, w) or (lr_lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  y = i // rw
  x = i - y * rw
  adr = c_adr + i
  cur_slot = tmp.frame[w] % 2
  prev_slot = 1 - cur_slot
  lens = lr_lens[c_id]
  exp_s = _view_exp(exposure, auto_scale, lens, w, c_id)
  is_reset = tmp.reset_history[w] != wp.uint8(0) or tmp.count[w, c_id] == 0

  xm = wp.max(x - 1, 0)
  xp = wp.min(x + 1, rw - 1)
  ym = wp.max(y - 1, 0)
  yp = wp.min(y + 1, rh - 1)

  a00 = c_adr + ym * rw + xm
  a01 = c_adr + ym * rw + x
  a02 = c_adr + ym * rw + xp
  a10 = c_adr + y * rw + xm
  a11 = adr
  a12 = c_adr + y * rw + xp
  a20 = c_adr + yp * rw + xm
  a21 = c_adr + yp * rw + x
  a22 = c_adr + yp * rw + xp

  c00 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a00)) * exp_s))
  c01 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a01)) * exp_s))
  c02 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a02)) * exp_s))
  c10 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a10)) * exp_s))
  c11 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a11)) * exp_s))
  c12 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a12)) * exp_s))
  c20 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a20)) * exp_s))
  c21 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a21)) * exp_s))
  c22 = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, a22)) * exp_s))

  w00 = _karis_weight(c00[0])
  w01 = _karis_weight(c01[0])
  w02 = _karis_weight(c02[0])
  w10 = _karis_weight(c10[0])
  w11 = _karis_weight(c11[0])
  w12 = _karis_weight(c12[0])
  w20 = _karis_weight(c20[0])
  w21 = _karis_weight(c21[0])
  w22 = _karis_weight(c22[0])

  wsum = w00 + w01 + w02 + w10 + w11 + w12 + w20 + w21 + w22
  inv_w = 1.0 / wp.max(wsum, 1.0e-6)
  m1 = (
    c00 * w00 + c01 * w01 + c02 * w02 + c10 * w10 + c11 * w11 + c12 * w12 + c20 * w20 + c21 * w21 + c22 * w22
  ) * inv_w
  m2 = (
    wp.cw_mul(c00, c00) * w00
    + wp.cw_mul(c01, c01) * w01
    + wp.cw_mul(c02, c02) * w02
    + wp.cw_mul(c10, c10) * w10
    + wp.cw_mul(c11, c11) * w11
    + wp.cw_mul(c12, c12) * w12
    + wp.cw_mul(c20, c20) * w20
    + wp.cw_mul(c21, c21) * w21
    + wp.cw_mul(c22, c22) * w22
  ) * inv_w
  sigma = wp.vec3(
    wp.sqrt(wp.max(m2[0] - m1[0] * m1[0], 0.0)),
    wp.sqrt(wp.max(m2[1] - m1[1] * m1[1], 0.0)),
    wp.sqrt(wp.max(m2[2] - m1[2] * m1[2], 0.0)),
  )

  best_z = float(1.0e30)
  best_adr = a11
  radial = out_on(lr_out.bits, wp.static(OUT_DEPTH_RADIAL))
  miss_far = out_on(lr_out.bits, wp.static(OUT_MISS_FAR))
  half_z = out_half(lr_out.half, wp.static(OUT_DEPTH))
  for ky in range(-1, 2):
    ny = wp.clamp(y + ky, 0, rh - 1)
    for kx in range(-1, 2):
      nx = wp.clamp(x + kx, 0, rw - 1)
      nadr = c_adr + ny * rw + nx
      nz = _read_depth_lr(lr_out, w, nadr)
      if not camera.is_depth_miss(nz, lens, radial, miss_far, half_z) and nz < best_z:
        best_z = nz
        best_adr = nadr

  mv_dil = read_motion(tmp, w, best_adr)
  status_dil = int(u8s(lr_out, lr_out.table.flow_status, 1)[w, best_adr])
  dyn_dil = float(0.0)
  if (
    tmp.dynamic_mask.shape[0] > 0
    and tmp.dynamic_mask.shape[1] > best_adr
    and int(tmp.dynamic_mask[w % tmp.dynamic_mask.shape[0], best_adr]) > 0
  ):
    dyn_dil = 1.0

  dv0 = wp.length(read_motion(tmp, w, a01) - mv_dil)
  dv1 = wp.length(read_motion(tmp, w, a21) - mv_dil)
  dv2 = wp.length(read_motion(tmp, w, a10) - mv_dil)
  dv3 = wp.length(read_motion(tmp, w, a12) - mv_dil)
  mv_div = wp.clamp(wp.max(wp.max(dv0, dv1), wp.max(dv2, dv3)) / (wp.length(mv_dil) + 1.0), 0.0, 1.0)

  st = _structure_tensor_2x2(c00[0], c01[0], c02[0], c10[0], c11[0], c12[0], c20[0], c21[0], c22[0])
  ridge = _ridge_score(c11[0], c00[0], c01[0], c02[0], c10[0], c12[0], c20[0], c21[0], c22[0])

  p_prev = wp.vec2(float(x) + 0.5, float(y) + 0.5) + mv_dil
  in_bounds = p_prev[0] >= 0.0 and p_prev[1] >= 0.0 and p_prev[0] < float(rw) and p_prev[1] < float(rh)
  valid_status = (
    status_dil != wp.static(int(FlowStatus.UNKNOWN))
    and status_dil != wp.static(int(FlowStatus.OUT_OF_FRAME))
    and status_dil != wp.static(int(FlowStatus.BEHIND))
  )
  invalid_flag = wp.where(is_reset or not in_bounds or not valid_status, 1.0, 0.0)

  depth_disocc = float(0.0)
  if invalid_flag > 0.5:
    depth_disocc = 1.0
  else:
    if best_z < 1.0e20 and tmp.gz.shape[1] == 2:
      zr = _prev_depth_range_lr(tmp.gz, w, prev_slot, c_adr, rw, rh, p_prev)
      if zr[1] > 0.0 and zr[1] < 1.0e19:
        zc = wp.min(best_z, wp.static(HALF_MAX))
        excess = zc - zr[1] - (zr[1] - zr[0])
        depth_disocc = wp.clamp(excess / wp.max(0.05 * zc, 1.0e-3), 0.0, 1.0)
    if status_dil == wp.static(int(FlowStatus.OCCLUDED)):
      depth_disocc = wp.max(depth_disocc, 0.55)

  instab_ema = float(0.0)
  if invalid_flag < 0.5:
    prev_st = _sample_vec4h_bilinear(lr_instab, w, prev_slot, c_adr, rw, rh, p_prev)
    dt = wp.abs(c11[0] - prev_st[0]) + 1.25 * (wp.abs(c11[1] - prev_st[1]) + wp.abs(c11[2] - prev_st[2]))
    da0 = wp.abs(c01[0] - c11[0])
    da1 = wp.abs(c21[0] - c11[0])
    da2 = wp.abs(c10[0] - c11[0])
    da3 = wp.abs(c12[0] - c11[0])
    ds = (da0 + da1 + da2 + da3 - wp.max(wp.max(da0, da1), wp.max(da2, da3))) * (1.0 / 3.0)
    inst_now = wp.clamp((dt - 0.5 * ds) / wp.max(sigma[0] + 0.03, 0.03), 0.0, 1.0)
    if sigma[0] < 0.02 and dt < 0.025:
      inst_now *= 0.25
    prev_ema = prev_st[3]
    alpha_ema = wp.where(inst_now > prev_ema, 0.5, 0.15)
    instab_ema = prev_ema * (1.0 - alpha_ema) + inst_now * alpha_ema
    if depth_disocc > 0.5:
      instab_ema = 0.0

  lr_instab[w, cur_slot, adr] = wp.vec4h(
    wp.float16(c11[0]), wp.float16(c11[1]), wp.float16(c11[2]), wp.float16(instab_ema)
  )
  lr_mu[local_unit, adr] = wp.vec3h(wp.float16(m1[0]), wp.float16(m1[1]), wp.float16(m1[2]))
  lr_sigma[local_unit, adr] = wp.vec3h(wp.float16(sigma[0]), wp.float16(sigma[1]), wp.float16(sigma[2]))
  lr_mv_dil[local_unit, adr] = wp.vec2h(wp.float16(mv_dil[0]), wp.float16(mv_dil[1]))
  lr_struct[local_unit, adr] = wp.vec4h(wp.float16(st[0]), wp.float16(st[1]), wp.float16(st[2]), wp.float16(depth_disocc))
  lr_flags[local_unit, adr] = wp.vec4h(
    wp.float16(ridge), wp.float16(instab_ema), wp.float16(mv_div), wp.float16(invalid_flag * 2.0 + dyn_dil)
  )


@wp.kernel
def tsr_predict_v2(  # noqa: PLR0915
  # In:
  lr_out: OutputArrays,
  lr_sigma: wp.array2d[wp.vec3h],
  lr_mv_dil: wp.array2d[wp.vec2h],
  lr_struct: wp.array2d[wp.vec4h],
  lr_flags: wp.array2d[wp.vec4h],
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
  tmp: Temporal,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lr_lens: wp.array1d[Lens],
  hr_lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  unit_offset: int,
  cam: int,
  cam_adr_lr: int,
  cam_adr_pred: int,
  cam_adr_hr: int,
  rw: int,
  rh: int,
  pw: int,
  ph: int,
  ow: int,
  oh: int,
  # Weights (packed FP16 vec4h = 2,384 B total):
  w1: wp.array1d[wp.vec4h],
  b1: wp.array1d[wp.vec4h],
  w2: wp.array1d[wp.vec4h],
  b2: wp.array1d[wp.vec4h],
  # In / Out:
  lr_feedback: wp.array3d[wp.vec4h],
  # Out:
  pred1: wp.array2d[wp.vec4h],
  pred2: wp.array2d[wp.vec4h],
):
  """2,384 B FP16 `28 -> 32 -> 8` Arm-NSS-Lite recurrent predictor (half-LR or full-LR)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    local_unit = uc // ncam
    c_id = uc - local_unit * ncam
    c_adr_lr = lr_lens[c_id].adr
    c_adr_pred = c_id * (pw * ph)
    c_adr_hr = hr_lens[c_id].adr
  else:
    local_unit = uc
    c_id = cam
    c_adr_lr = cam_adr_lr
    c_adr_pred = cam_adr_pred
    c_adr_hr = cam_adr_hr
  w = _unit_world(worlds, unit_offset + local_unit)
  if w < 0 or skipped(lr_out, w) or (lr_lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  py = i // pw
  px = i - py * pw
  p_adr = c_adr_pred + i
  cur_slot = tmp.frame[w] % 2
  prev_slot = 1 - cur_slot
  exp_s = _view_exp(exposure, auto_scale, lr_lens[c_id], w, c_id)

  fx_lr = (float(px) + 0.5) * (float(rw) / float(pw))
  fy_lr = (float(py) + 0.5) * (float(rh) / float(ph))
  lx = wp.clamp(int(wp.floor(fx_lr)), 0, rw - 1)
  ly = wp.clamp(int(wp.floor(fy_lr)), 0, rh - 1)
  l_adr = c_adr_lr + ly * rw + lx

  c_ycc = rgb_to_ycocg(_hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, l_adr)) * exp_s))
  sig = wp.vec3(lr_sigma[local_unit, l_adr])
  mv = wp.vec2(lr_mv_dil[local_unit, l_adr])
  st = wp.vec4(lr_struct[local_unit, l_adr])
  fl = wp.vec4(lr_flags[local_unit, l_adr])
  invalid_flag = wp.where(fl[3] >= 1.5, 1.0, 0.0)
  is_dyn = wp.where(fl[3] - invalid_flag * 2.0 >= 0.5, 1.0, 0.0)
  depth_disocc = st[3]

  inv_sx = float(ow) / float(rw)
  inv_sy = float(oh) / float(rh)
  p_prev_hr = wp.vec2((float(lx) + 0.5 + mv[0]) * inv_sx, (float(ly) + 0.5 + mv[1]) * inv_sy)
  h_ycc = c_ycc
  hn = float(0.0)
  in_hr_prev = (
    invalid_flag < 0.5
    and p_prev_hr[0] >= 0.0
    and p_prev_hr[1] >= 0.0
    and p_prev_hr[0] < float(ow)
    and p_prev_hr[1] < float(oh)
  )
  if in_hr_prev:
    hx = wp.clamp(int(wp.floor(p_prev_hr[0])), 0, ow - 1)
    hy = wp.clamp(int(wp.floor(p_prev_hr[1])), 0, oh - 1)
    hn = float(hist_len[w, prev_slot, c_adr_hr + hy * ow + hx])
    if hn > 0.0:
      h_tm = _sample_catmull_rom_5tap(history, w, prev_slot, c_adr_hr, ow, oh, p_prev_hr, exp_s)
      h_ycc = rgb_to_ycocg(h_tm)

  fb_tm1 = wp.vec4(0.0, 0.0, 0.0, 0.0)
  if invalid_flag < 0.5 and depth_disocc <= 0.25 and hn > 0.0:
    p_prev_pred = wp.vec2(
      (float(lx) + 0.5 + mv[0]) * (float(pw) / float(rw)),
      (float(ly) + 0.5 + mv[1]) * (float(ph) / float(rh)),
    )
    in_pred_prev = (
      p_prev_pred[0] >= 0.0 and p_prev_pred[1] >= 0.0 and p_prev_pred[0] < float(pw) and p_prev_pred[1] < float(ph)
    )
    if in_pred_prev:
      fb_tm1 = _sample_vec4h_bilinear(lr_feedback, w, prev_slot, c_adr_pred, pw, ph, p_prev_pred)

  jit = tmp.jitter[w]
  sig_c = wp.sqrt(sig[1] * sig[1] + sig[2] * sig[2])

  x0 = wp.vec4(
    float(wp.float16(c_ycc[0])),
    float(wp.float16(c_ycc[1])),
    float(wp.float16(c_ycc[2])),
    float(wp.float16(c_ycc[0] - h_ycc[0])),
  )
  x1 = wp.vec4(
    float(wp.float16(c_ycc[1] - h_ycc[1])),
    float(wp.float16(c_ycc[2] - h_ycc[2])),
    float(wp.float16(sig[0])),
    float(wp.float16(sig_c)),
  )
  x2 = wp.vec4(
    float(wp.float16(st[0])),
    float(wp.float16(st[1])),
    float(wp.float16(st[2])),
    float(wp.float16(fl[0])),
  )
  x3 = wp.vec4(
    float(wp.float16(depth_disocc)),
    float(wp.float16(is_dyn)),
    float(wp.float16(fl[2])),
    float(wp.float16(invalid_flag)),
  )
  x4 = wp.vec4(
    float(wp.float16(wp.clamp(mv[0] * 0.125, -4.0, 4.0))),
    float(wp.float16(wp.clamp(mv[1] * 0.125, -4.0, 4.0))),
    float(wp.float16(fl[1])),
    float(wp.float16(wp.min(hn / 16.0, 1.0))),
  )
  x5 = wp.vec4(
    float(wp.float16(fb_tm1[0])),
    float(wp.float16(fb_tm1[1])),
    float(wp.float16(fb_tm1[2])),
    float(wp.float16(fb_tm1[3])),
  )
  x6 = wp.vec4(
    float(wp.float16(jit[0])),
    float(wp.float16(jit[1])),
    float(wp.float16(wp.clamp(wp.length(mv) * 0.125, 0.0, 4.0))),
    float(wp.float16(wp.clamp(wp.log(1.0 + wp.max(c_ycc[0], 0.0)), 0.0, 4.0))),
  )

  b2_0 = b2[0]
  b2_1 = b2[1]
  o0 = float(b2_0[0])
  o1 = float(b2_0[1])
  o2 = float(b2_0[2])
  o3 = float(b2_0[3])
  o4 = float(b2_1[0])
  o5 = float(b2_1[1])
  o6 = float(b2_1[2])
  o7 = float(b2_1[3])

  for blk in range(8):
    j0 = blk * 4
    hv = wp.vec4(
      _eval_hidden_28(w1, b1, j0 + 0, x0, x1, x2, x3, x4, x5, x6),
      _eval_hidden_28(w1, b1, j0 + 1, x0, x1, x2, x3, x4, x5, x6),
      _eval_hidden_28(w1, b1, j0 + 2, x0, x1, x2, x3, x4, x5, x6),
      _eval_hidden_28(w1, b1, j0 + 3, x0, x1, x2, x3, x4, x5, x6),
    )
    o0 += _dot4h(w2[0 * 8 + blk], hv)
    o1 += _dot4h(w2[1 * 8 + blk], hv)
    o2 += _dot4h(w2[2 * 8 + blk], hv)
    o3 += _dot4h(w2[3 * 8 + blk], hv)
    o4 += _dot4h(w2[4 * 8 + blk], hv)
    o5 += _dot4h(w2[5 * 8 + blk], hv)
    o6 += _dot4h(w2[6 * 8 + blk], hv)
    o7 += _dot4h(w2[7 * 8 + blk], hv)

  d_theta = 0.5 * wp.tanh(o0)
  alpha_scale = wp.exp(wp.clamp(o1, -1.0, 1.0))
  alpha_hf_bias = 0.5 * wp.tanh(o2)
  gamma_y_scale = wp.exp(wp.clamp(o3, -0.7, 0.7))
  gamma_c_scale = wp.exp(wp.clamp(o4, -0.5, 0.5))
  wiener_scale = wp.exp(wp.clamp(o5, -1.0, 1.0))
  sharp_delta = 0.35 * wp.tanh(o6)
  h_rec = _sigmoid_clamped(o7)

  p0_v0 = 0.45 * fl[0] * (1.0 - depth_disocc) * (1.0 - is_dyn) * (1.0 - fl[1])
  theta_eff = _sharpen_theta(wp.clamp(p0_v0 + d_theta, 0.0, 1.0))

  pred1[local_unit, p_adr] = wp.vec4h(
    wp.float16(alpha_scale),
    wp.float16(gamma_y_scale),
    wp.float16(wiener_scale),
    wp.float16(d_theta),
  )
  pred2[local_unit, p_adr] = wp.vec4h(
    wp.float16(gamma_c_scale),
    wp.float16(alpha_hf_bias),
    wp.float16(sharp_delta),
    wp.float16(h_rec),
  )
  lr_feedback[w, cur_slot, p_adr] = wp.vec4h(
    wp.float16(theta_eff),
    wp.float16(wp.clamp(alpha_scale * 0.5, 0.0, 2.0)),
    wp.float16(wp.clamp(gamma_y_scale * 0.5, 0.0, 2.0)),
    wp.float16(h_rec),
  )


@wp.func(inline=True)
def _resolve_hr_pixel(  # noqa: PLR0915
  # In:
  lr_out: OutputArrays,
  lr_mu: wp.array2d[wp.vec3h],
  lr_sigma: wp.array2d[wp.vec3h],
  lr_mv_dil: wp.array2d[wp.vec2h],
  lr_struct: wp.array2d[wp.vec4h],
  lr_flags: wp.array2d[wp.vec4h],
  pred1: wp.array2d[wp.vec4h],
  pred2: wp.array2d[wp.vec4h],
  tmp: Temporal,
  w: int,
  local_unit: int,
  c_id: int,
  i: int,
  c_adr_lr: int,
  c_adr_pred: int,
  c_adr_hr: int,
  rw: int,
  rh: int,
  pw: int,
  ph: int,
  ow: int,
  oh: int,
  exp_s: float,
  neural_on: int,
  write_hr_hdr: int,
  # In / Out:
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
  # Out:
  hr_out: OutputArrays,
) -> wp.vec3:
  """Resolves one HR pixel `i` for world `w` (scratch row `local_unit`), updating `history` &
  `hist_len` (and optionally `hr_out` when `write_hr_hdr != 0`), returning unexposed linear HDR."""
  hy = i // ow
  hx = i - hy * ow
  hr_adr = c_adr_hr + i
  cur_slot = tmp.frame[w] % 2
  prev_slot = 1 - cur_slot
  is_reset = tmp.reset_history[w] != wp.uint8(0) or tmp.count[w, c_id] == 0

  sx = float(rw) / float(ow)
  sy = float(rh) / float(oh)
  p_lr = wp.vec2((float(hx) + 0.5) * sx, (float(hy) + 0.5) * sy)
  lx = wp.clamp(int(wp.floor(p_lr[0])), 0, rw - 1)
  ly = wp.clamp(int(wp.floor(p_lr[1])), 0, rh - 1)
  l_adr = c_adr_lr + ly * rw + lx

  mu = wp.vec3(lr_mu[local_unit, l_adr])
  sigma = wp.vec3(lr_sigma[local_unit, l_adr])
  mv_dil = wp.vec2(lr_mv_dil[local_unit, l_adr])
  st = wp.vec4(lr_struct[local_unit, l_adr])
  fl = wp.vec4(lr_flags[local_unit, l_adr])
  aniso = st[0]
  e2x = st[1]
  e2y = st[2]
  depth_disocc = st[3]
  is_ridge = fl[0]
  luma_instab = fl[1]
  invalid_flag = wp.where(fl[3] >= 1.5, 1.0, 0.0)
  is_dyn = wp.where(fl[3] - invalid_flag * 2.0 >= 0.5, 1.0, 0.0)

  alpha_scale = float(1.0)
  gamma_y_scale = float(1.0)
  gamma_c_scale = float(1.0)
  wiener_scale = float(1.0)
  d_theta = float(0.0)
  alpha_hf_bias = float(0.0)
  sharp_delta = float(0.0)

  if neural_on != 0:
    if pw == rw and ph == rh:
      p1 = wp.vec4(pred1[local_unit, c_adr_pred + ly * pw + lx])
      p2 = wp.vec4(pred2[local_unit, c_adr_pred + ly * pw + lx])
    else:
      p_pred = wp.vec2(p_lr[0] * (float(pw) / float(rw)), p_lr[1] * (float(ph) / float(rh)))
      p1 = _sample_vec4h_2d_bilinear(pred1, local_unit, c_adr_pred, pw, ph, p_pred)
      p2 = _sample_vec4h_2d_bilinear(pred2, local_unit, c_adr_pred, pw, ph, p_pred)
    alpha_scale = p1[0]
    gamma_y_scale = p1[1]
    wiener_scale = p1[2]
    d_theta = p1[3]
    gamma_c_scale = p2[0]
    alpha_hf_bias = p2[1]
    sharp_delta = p2[2]

  jit = tmp.jitter[w]
  bias = wp.where(depth_disocc > 0.25 or is_reset, 1.0, wp.min(1.45, 1.0 / wp.max(wp.min(sx, sy), 0.5)))

  c_acc = wp.vec3(0.0)
  w_acc = float(0.0)
  c_min = wp.vec3(1.0e30)
  c_max = wp.vec3(-1.0e30)

  for ky in range(-1, 2):
    ny = wp.clamp(ly + ky, 0, rh - 1)
    dy = float(ly + ky) + 0.5 + jit[1] - p_lr[1]
    for kx in range(-1, 2):
      nx = wp.clamp(lx + kx, 0, rw - 1)
      dx = float(lx + kx) + 0.5 + jit[0] - p_lr[0]
      tap_tm = _hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, c_adr_lr + ny * rw + nx)) * exp_s)
      c_min = wp.min(c_min, tap_tm)
      c_max = wp.max(c_max, tap_tm)
      wk = _karis_weight(rgb_to_ycocg(tap_tm)[0])
      wl = _aniso_lanczos_weight(dx, dy, aniso, e2x, e2y, bias)
      wt = wl * wk
      c_acc += tap_tm * wt
      w_acc += wt

  c_spatial = wp.where(
    wp.abs(w_acc) > 1.0e-5,
    wp.min(wp.max(c_acc / wp.where(wp.abs(w_acc) > 1.0e-5, w_acc, 1.0), c_min), c_max),
    _hdr_compress(color.sanitize_hdr(_read_hdr(lr_out, w, l_adr)) * exp_s),
  )

  dcx = float(lx) + 0.5 + jit[0] - p_lr[0]
  dcy = float(ly) + 0.5 + jit[1] - p_lr[1]
  dc_par = dcx * e2x + dcy * e2y
  dc_perp = dcx * e2y - dcy * e2x
  s_perp = 1.0 + 1.2 * aniso
  d_hit_sq = dc_perp * dc_perp * s_perp + dc_par * dc_par / s_perp
  w_hit = 1.0 / (1.0 + 1.85 * d_hit_sq)

  p_prev_hr = wp.vec2(float(hx) + 0.5 + mv_dil[0] / sx, float(hy) + 0.5 + mv_dil[1] / sy)
  in_hr = p_prev_hr[0] >= 0.0 and p_prev_hr[1] >= 0.0 and p_prev_hr[0] < float(ow) and p_prev_hr[1] < float(oh)
  prev_n = int(0)
  if not is_reset and invalid_flag < 0.5 and in_hr:
    px_h = wp.clamp(int(wp.floor(p_prev_hr[0])), 0, ow - 1)
    py_h = wp.clamp(int(wp.floor(p_prev_hr[1])), 0, oh - 1)
    prev_n = int(hist_len[w, prev_slot, c_adr_hr + py_h * ow + px_h])

  mu_rgb = wp.max(ycocg_to_rgb(mu), wp.vec3(0.0))

  if is_reset or invalid_flag >= 0.5 or not in_hr or prev_n <= 0:
    res_tm = wp.min(wp.max(c_spatial + sharp_delta * (c_spatial - mu_rgb), c_min), c_max)
    res_hdr = _hdr_uncompress(res_tm) / exp_s
    history[w, cur_slot, hr_adr] = _pack_hdr(res_hdr)
    hist_len[w, cur_slot, hr_adr] = wp.uint8(1)
    if write_hr_hdr != 0:
      store_hdr(hr_out, w, hr_adr, res_hdr)
    return res_hdr

  hist_tm = _sample_catmull_rom_5tap(history, w, prev_slot, c_adr_hr, ow, oh, p_prev_hr, exp_s)
  hist_ycc = rgb_to_ycocg(hist_tm)

  mot_fac = wp.clamp(wp.length(mv_dil) * 0.125 + depth_disocc + 0.35 * is_dyn, 0.0, 1.0)
  gamma_v0 = wp.static(_TSR_GAMMA_STATIC) * (1.0 - mot_fac) + wp.static(_TSR_GAMMA_MOVING) * mot_fac
  gamma_y = gamma_v0 * gamma_y_scale
  gamma_c = wp.static(_TSR_CHROMA_RATIO) * gamma_y * gamma_c_scale
  ext = wp.vec3(sigma[0] * gamma_y, sigma[1] * gamma_c, sigma[2] * gamma_c)
  clamped_tm = wp.max(ycocg_to_rgb(_clip_aabb_asym(mu, ext, hist_ycc)), wp.vec3(0.0))

  p0_v0 = 0.45 * is_ridge * (1.0 - depth_disocc) * (1.0 - is_dyn) * (1.0 - luma_instab)
  theta = _sharpen_theta(wp.clamp(p0_v0 + d_theta, 0.0, 1.0)) * (1.0 - depth_disocc)
  rect_tm = clamped_tm * (1.0 - theta) + hist_tm * theta

  # Scale effective HR history count: under motion, cap at 16 frames scaled by `area_ratio` so
  # moving/disoccluded edges stay responsive; on converged static pixels (`mot_fac == 0`), grow
  # full HR coverage smoothly up to `_TSR_MAX_HIST` so steady `alpha_lf` decays toward ~0.02-0.06
  # instead of stalling at ~0.20 forever.
  max_n = wp.static(float(_TSR_MAX_HIST)) * (1.0 - 0.75 * mot_fac)
  n_eff = wp.min(float(prev_n), max_n)
  area_ratio = sx * sy
  static_settle = wp.clamp((n_eff - 4.0) / 12.0, 0.0, 1.0) * (1.0 - mot_fac)
  eff_ratio = area_ratio + (1.0 - area_ratio) * static_settle
  min_alpha = wp.static(_TSR_MIN_ALPHA) * mot_fac + wp.static(_TSR_STATIC_MIN_ALPHA) * (1.0 - mot_fac)
  alpha_lf_base = wp.clamp(wp.max(min_alpha, w_hit / (n_eff * eff_ratio + w_hit)), min_alpha, 1.0)
  alpha_lf = wp.clamp(alpha_lf_base * alpha_scale, 0.02, 1.0)

  # Gate the 2-band Wiener HF boost by genuine motion / disocclusion / static lighting jumps so
  # jittered 0.5x LR edge taps never overwrite ~90 % of converged static HR history every frame.
  c_hf = c_spatial - mu_rgb
  h_hf = rect_tm - mu_rgb
  hf_diff = c_hf - h_hf
  hf_diff_sq = wp.dot(hf_diff, hf_diff)
  k_w = wp.static(_TSR_BASE_WIENER_K) * wiener_scale
  a_hf_raw = hf_diff_sq / (hf_diff_sq + k_w * sigma[0] * sigma[0] + 1.0e-4)
  clip_err = wp.length(hist_tm - clamped_tm)
  static_light_jump = wp.clamp((clip_err - 0.06) * 4.0, 0.0, 1.0) * wp.clamp(1.0 - sigma[0] * 6.0, 0.0, 1.0)
  hf_gate = wp.clamp(mot_fac + static_light_jump, 0.0, 1.0)
  a_hf = a_hf_raw * hf_gate
  alpha_hf = wp.clamp(alpha_lf + (1.0 - alpha_lf) * a_hf + alpha_hf_bias, alpha_lf, 1.0)

  resolved_tm = wp.max(
    rect_tm * (1.0 - alpha_lf) + c_spatial * alpha_lf + (alpha_hf - alpha_lf) * hf_diff,
    wp.vec3(0.0),
  )
  if sharp_delta != 0.0:
    resolved_tm = wp.min(wp.max(resolved_tm + sharp_delta * (resolved_tm - mu_rgb), c_min), c_max)

  res_hdr = _hdr_uncompress(resolved_tm) / exp_s
  new_n = wp.min(prev_n + 1, wp.static(_TSR_MAX_HIST))
  history[w, cur_slot, hr_adr] = _pack_hdr(res_hdr)
  hist_len[w, cur_slot, hr_adr] = wp.uint8(new_n)
  if write_hr_hdr != 0:
    store_hdr(hr_out, w, hr_adr, res_hdr)
  return res_hdr


@wp.kernel
def tsr_resolve_hr(
  # In:
  lr_out: OutputArrays,
  lr_mu: wp.array2d[wp.vec3h],
  lr_sigma: wp.array2d[wp.vec3h],
  lr_mv_dil: wp.array2d[wp.vec2h],
  lr_struct: wp.array2d[wp.vec4h],
  lr_flags: wp.array2d[wp.vec4h],
  pred1: wp.array2d[wp.vec4h],
  pred2: wp.array2d[wp.vec4h],
  tmp: Temporal,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lr_lens: wp.array1d[Lens],
  hr_lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  unit_offset: int,
  neural_on: int,
  write_hr_hdr: int,
  cam: int,
  cam_adr_lr: int,
  cam_adr_pred: int,
  cam_adr_hr: int,
  rw: int,
  rh: int,
  pw: int,
  ph: int,
  ow: int,
  oh: int,
  # In / Out:
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
  # Out:
  hr_out: OutputArrays,
):
  """HR temporal super-resolution resolve (`ow x oh`) for analytic `v0` and neural `v2`. Writes
  unexposed scene-linear HDR into R11G11B10F `history` (and optionally `hr_out`)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    local_unit = uc // ncam
    c_id = uc - local_unit * ncam
    c_adr_lr = lr_lens[c_id].adr
    c_adr_pred = c_id * (pw * ph)
    c_adr_hr = hr_lens[c_id].adr
  else:
    local_unit = uc
    c_id = cam
    c_adr_lr = cam_adr_lr
    c_adr_pred = cam_adr_pred
    c_adr_hr = cam_adr_hr
  w = _unit_world(worlds, unit_offset + local_unit)
  if w < 0 or skipped(lr_out, w) or (lr_lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  exp_s = _view_exp(exposure, auto_scale, lr_lens[c_id], w, c_id)
  _resolve_hr_pixel(
    lr_out,
    lr_mu,
    lr_sigma,
    lr_mv_dil,
    lr_struct,
    lr_flags,
    pred1,
    pred2,
    tmp,
    w,
    local_unit,
    c_id,
    i,
    c_adr_lr,
    c_adr_pred,
    c_adr_hr,
    rw,
    rh,
    pw,
    ph,
    ow,
    oh,
    exp_s,
    neural_on,
    write_hr_hdr,
    history,
    hist_len,
    hr_out,
  )


@wp.kernel
def tsr_resolve_hr_display(
  # In:
  lr_out: OutputArrays,
  lr_mu: wp.array2d[wp.vec3h],
  lr_sigma: wp.array2d[wp.vec3h],
  lr_mv_dil: wp.array2d[wp.vec2h],
  lr_struct: wp.array2d[wp.vec4h],
  lr_flags: wp.array2d[wp.vec4h],
  pred1: wp.array2d[wp.vec4h],
  pred2: wp.array2d[wp.vec4h],
  tmp: Temporal,
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  lr_lens: wp.array1d[Lens],
  hr_lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  env: EnvironmentArrays,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  unit_offset: int,
  neural_on: int,
  write_hr_hdr: int,
  cam: int,
  cam_adr_lr: int,
  cam_adr_pred: int,
  cam_adr_hr: int,
  rw: int,
  rh: int,
  pw: int,
  ph: int,
  ow: int,
  oh: int,
  # In / Out:
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
  # Out:
  hr_out: OutputArrays,
):
  """Fused HR TSR resolve + exposure + grading + tone-map + LUT + display write, eliminating the
  separate `post_deferred_display` pass and its full-frame HR history read."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    local_unit = uc // ncam
    c_id = uc - local_unit * ncam
    c_adr_lr = lr_lens[c_id].adr
    c_adr_pred = c_id * (pw * ph)
    c_adr_hr = hr_lens[c_id].adr
  else:
    local_unit = uc
    c_id = cam
    c_adr_lr = cam_adr_lr
    c_adr_pred = cam_adr_pred
    c_adr_hr = cam_adr_hr
  w = _unit_world(worlds, unit_offset + local_unit)
  if w < 0 or skipped(lr_out, w) or (lr_lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  a_scale = auto_scale[w % auto_scale.shape[0], c_id % auto_scale.shape[1]]
  manual_exp = exposure_at(exposure, w) * lr_lens[c_id].exposure
  disp_exp = manual_exp * a_scale
  exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  res_hdr = _resolve_hr_pixel(
    lr_out,
    lr_mu,
    lr_sigma,
    lr_mv_dil,
    lr_struct,
    lr_flags,
    pred1,
    pred2,
    tmp,
    w,
    local_unit,
    c_id,
    i,
    c_adr_lr,
    c_adr_pred,
    c_adr_hr,
    rw,
    rh,
    pw,
    ph,
    ow,
    oh,
    exp_s,
    neural_on,
    write_hr_hdr,
    history,
    hist_len,
    hr_out,
  )
  hr_adr = c_adr_hr + i
  c_disp = res_hdr * disp_exp
  a = float(1.0)
  if out_on(hr_out.bits, wp.static(OUT_ALPHA)):
    a = color.unpack_rgba(u32s(hr_out, hr_out.table.rgb)[w, hr_adr])[3]
  if graded != 0:
    shown = color.display_transform(
      transform.grade(batched1d(env.look, w), color.sanitize_hdr(c_disp)), env.params.tone_mapper
    )
  else:
    shown = color.display_transform(c_disp, env.params.tone_mapper)
  shown = lut_lib.apply_fused_display_lut(lut_table, lut_indices, lut_params, w, c_disp, shown)
  write_display(hr_out, w, hr_adr, c_adr_hr, ow * oh, shown, a)


@wp.kernel
def _tsr_reset_kernel(
  mask: wp.array1d[bool],
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
  lr_instab: wp.array3d[wp.vec4h],
  lr_feedback: wp.array3d[wp.vec4h],
):
  """Zeroes TSR temporal state only for masked worlds (empty mask: all worlds)."""
  w, i = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    if i < history.shape[2]:
      history[w, 0, i] = wp.uint32(0)
      history[w, 1, i] = wp.uint32(0)
      hist_len[w, 0, i] = wp.uint8(0)
      hist_len[w, 1, i] = wp.uint8(0)
    if i < lr_instab.shape[2]:
      z4 = wp.vec4h(wp.float16(0.0), wp.float16(0.0), wp.float16(0.0), wp.float16(0.0))
      lr_instab[w, 0, i] = z4
      lr_instab[w, 1, i] = z4
    if i < lr_feedback.shape[2]:
      z4 = wp.vec4h(wp.float16(0.0), wp.float16(0.0), wp.float16(0.0), wp.float16(0.0))
      lr_feedback[w, 0, i] = z4
      lr_feedback[w, 1, i] = z4


TSR_KERNELS: Final[tuple[wp.Kernel, ...]] = (
  tsr_analysis_lr,
  tsr_predict_v2,
  tsr_resolve_hr,
  tsr_resolve_hr_display,
  _tsr_reset_kernel,
)


@dataclass(frozen=True, slots=True)
class TsrPackedWeights:
  """Device-side packed `wp.vec4h` FP16 weights (`2,384 B`) for neural TSR `v2`."""

  w1: wp.array[wp.vec4h, [int]]
  b1: wp.array[wp.vec4h, [int]]
  w2: wp.array[wp.vec4h, [int]]
  b2: wp.array[wp.vec4h, [int]]
  param_count: int
  fp16_bytes: int


def _pad_last(arr: np.ndarray, multiple: int = 4) -> np.ndarray:
  rem = arr.shape[-1] % multiple
  if rem == 0:
    return np.ascontiguousarray(arr, dtype=np.float16)
  pad_w = [(0, 0)] * arr.ndim
  pad_w[-1] = (0, multiple - rem)
  return np.ascontiguousarray(np.pad(arr, pad_w, mode="constant"), dtype=np.float16)


def pack_tsr_weights(
  w1: np.ndarray,
  b1: np.ndarray,
  w2: np.ndarray,
  b2: np.ndarray,
  *,
  device: wp.Device | str = "cuda:0",
) -> TsrPackedWeights:
  """Packs `(w1, b1, w2, b2)` matrices into flat `wp.vec4h` FP16 device arrays."""
  param_count = w1.size + b1.size + w2.size + b2.size
  return TsrPackedWeights(
    w1=wp.array(_pad_last(w1, 4).reshape(-1, 4), dtype=wp.vec4h, device=device),
    b1=wp.array(_pad_last(b1, 4).reshape(-1, 4), dtype=wp.vec4h, device=device),
    w2=wp.array(_pad_last(w2, 4).reshape(-1, 4), dtype=wp.vec4h, device=device),
    b2=wp.array(_pad_last(b2, 4).reshape(-1, 4), dtype=wp.vec4h, device=device),
    param_count=param_count,
    fp16_bytes=param_count * 2,
  )


def zero_init_tsr_weights(*, device: wp.Device | str = "cuda:0", seed: int = 0) -> TsrPackedWeights:
  """Zero-init residual weights (`w2 = 0, b2 = 0`) guaranteed bit-exact identical to `v0`."""
  rng = np.random.default_rng(seed)
  w1 = rng.normal(0.0, 0.02, size=(V2_HID, V2_IN)).astype(np.float32)
  b1 = np.zeros(V2_HID, dtype=np.float32)
  w2 = np.zeros((V2_OUT, V2_HID), dtype=np.float32)
  b2 = np.zeros(V2_OUT, dtype=np.float32)
  return pack_tsr_weights(w1, b1, w2, b2, device=device)


def default_tsr_weights(*, device: wp.Device | str = "cuda:0") -> TsrPackedWeights:
  """Uploads the embedded Apache-2.0 scratch-trained `2,384 B` FP16 `v2` half-LR weights."""
  return pack_tsr_weights(*load_v2_half_lr_weights(), device=device)


@final
class Tsr[NWorld: IntVar]:
  """Pre-allocated pure-Warp Temporal Super-Resolution pass (`v0` analytic or `v2` neural).

  Defaults to `v2` half-LR (`2,384 B` FP16, `4.1x` fewer predictor FLOPs), supporting arbitrary
  LR -> HR scale (`0.5x`, `0.67x`, `1.0x`), CUDA-graph capture, and per-world RL resets.
  """

  def __init__(
    self,
    device: wp.Device | str,
    nworld: Int[NWorld],
    lr_sizes: Sequence[tuple[int, int]],
    hr_sizes: Sequence[tuple[int, int]],
    *,
    variant: TsrVariant = "v2",
    half_lr: bool = True,
    weights: TsrPackedWeights | None = None,
  ) -> None:
    """Allocates double-buffered FP16 history, LR analysis, and half-LR predictor buffers."""
    self.device = device
    self.nworld = nworld
    self.variant: TsrVariant = variant
    self.neural = variant == "v2"
    self.half_lr = half_lr and self.neural
    self.lr_sizes = list(lr_sizes)
    self.hr_sizes = list(hr_sizes)
    self.pred_sizes = [
      (max(1, rw // 2), max(1, rh // 2)) if self.half_lr else (rw, rh) for rw, rh in self.lr_sizes
    ]

    self.lr_adr: list[int] = []
    self.pred_adr: list[int] = []
    self.hr_adr: list[int] = []
    lr_tot = pred_tot = hr_tot = 0
    for (rw, rh), (pw, ph), (ow, oh) in zip(self.lr_sizes, self.pred_sizes, self.hr_sizes, strict=True):
      self.lr_adr.append(lr_tot)
      self.pred_adr.append(pred_tot)
      self.hr_adr.append(hr_tot)
      lr_tot += rw * rh
      pred_tot += pw * ph
      hr_tot += ow * oh
    self.lr_npix = lr_tot
    self.pred_npix = pred_tot
    self.hr_npix = hr_tot

    self.history = wp.zeros((nworld, 2, hr_tot), dtype=wp.uint32, device=device)
    self.hist_len = wp.zeros((nworld, 2, hr_tot), dtype=wp.uint8, device=device)
    self.lr_instab = wp.zeros((nworld, 2, lr_tot), dtype=wp.vec4h, device=device)
    fb_pix = pred_tot if self.neural else 1
    self.lr_feedback = wp.zeros((nworld, 2, fb_pix), dtype=wp.vec4h, device=device)

    # Ephemeral 1-frame scratch chunked to at most `TSR_SCRATCH_CHUNK` (32) worlds so it stays
    # 100% resident in L2 (`72 MiB` vs `1,152 MiB` at `512w x 256^2`).
    chunk_w = min(int(nworld), TSR_SCRATCH_CHUNK)
    self.scratch_worlds = chunk_w
    self.lr_mu = wp.zeros((chunk_w, lr_tot), dtype=wp.vec3h, device=device)
    self.lr_sigma = wp.zeros((chunk_w, lr_tot), dtype=wp.vec3h, device=device)
    self.lr_mv_dil = wp.zeros((chunk_w, lr_tot), dtype=wp.vec2h, device=device)
    self.lr_struct = wp.zeros((chunk_w, lr_tot), dtype=wp.vec4h, device=device)
    self.lr_flags = wp.zeros((chunk_w, lr_tot), dtype=wp.vec4h, device=device)

    p_pix = pred_tot if self.neural else 1
    self.pred1 = wp.zeros((chunk_w, p_pix), dtype=wp.vec4h, device=device)
    self.pred2 = wp.zeros((chunk_w, p_pix), dtype=wp.vec4h, device=device)
    # Lazily allocated only if the standalone `Tsr.step()` test helper is called without `hr_out`.
    self.hr_out: wp.array[wp.vec3, [int, int]] | None = None
    self._no_mask = wp.zeros(0, dtype=bool, device=device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=device)
    self._no_skip: wp.array[bool, [int]] = wp.zeros(1, dtype=bool, device=device)
    self._ones: wp.array[float, [int, int]] = wp.ones((1, 1), dtype=float, device=device)
    self._step_count: wp.array[int, [int, int]] = wp.ones((nworld, max(len(self.lr_sizes), 1)), dtype=int, device=device)
    lr_lenses: list[Lens] = []
    hr_lenses: list[Lens] = []
    for adr_l, adr_h in zip(self.lr_adr, self.hr_adr, strict=True):
      ll = Lens()
      ll.adr = adr_l
      ll.exposure = 1.0
      ll.wants = WANT_RGB
      lr_lenses.append(ll)
      hl = Lens()
      hl.adr = adr_h
      hl.exposure = 1.0
      hl.wants = WANT_RGB
      hr_lenses.append(hl)
    self._step_lr_lens: wp.array[Lens, [int]] = wp.array(lr_lenses, dtype=Lens, device=device)
    self._step_hr_lens: wp.array[Lens, [int]] = wp.array(hr_lenses, dtype=Lens, device=device)
    self._dummy_motion16: wp.array[wp.vec2h, [int, int]] = wp.zeros((1, 1), dtype=wp.vec2h, device=device)
    self._dummy_motion32: wp.array[wp.vec2, [int, int]] = wp.zeros((1, 1), dtype=wp.vec2, device=device)

    self.weights: TsrPackedWeights | None = (
      (weights if weights is not None else default_tsr_weights(device=device)) if self.neural else None
    )

  def set_weights(self, weights: TsrPackedWeights) -> None:
    """Replaces the active FP16 packed weights for neural `v2`."""
    self.weights = weights

  def vram_bytes(self) -> int:
    """Exact total device buffer footprint in bytes (persistent + chunked scratch + weights)."""
    arrays: list[wp.array] = [
      self.history,
      self.hist_len,
      self.lr_instab,
      self.lr_feedback,
      self.lr_mu,
      self.lr_sigma,
      self.lr_mv_dil,
      self.lr_struct,
      self.lr_flags,
      self.pred1,
      self.pred2,
    ]
    if self.hr_out is not None:
      arrays.append(self.hr_out)
    total = sum(a.capacity for a in arrays)
    if self.weights is not None:
      total += self.weights.fp16_bytes
    return int(total)

  def reset(self, worlds: wp.array[bool, [int]] | None = None) -> None:
    """Zeroes TSR history and recurrent state only for masked worlds (None: all)."""
    mask = self._no_mask if worlds is None else worlds
    max_n = max(self.hr_npix, self.lr_npix, self.lr_feedback.shape[2])
    wp.launch(
      _tsr_reset_kernel,
      dim=(self.nworld, max_n),
      inputs=[mask],
      outputs=[self.history, self.hist_len, self.lr_instab, self.lr_feedback],
      device=self.device,
    )

  def run(
    self,
    lr_out: OutputArrays,
    tmp: Temporal,
    exposure: wp.array[float, [int]],
    lr_lens: wp.array[Lens, [int]],
    hr_lens: wp.array[Lens, [int]],
    *,
    hr_out: OutputArrays | None = None,
    auto_scale: wp.array[float, [int, int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
    write_hr_hdr: bool = False,
    display: tuple[
      EnvironmentArrays,
      wp.array[wp.vec3, [int, int]],
      wp.array[int, [int]],
      wp.array[lut_lib.Lut3DParams, [1]],
      int,
    ]
    | None = None,
  ) -> None:
    """Executes one TSR frame over `lr_out` and `tmp` into `self.history` (and optionally
    `hr_out` when `write_hr_hdr=True`, or fused display/grading/LUT directly into `hr_out` when
    `display=(env, lut_table, lut_indices, lut_params, graded)` is supplied). Chunks worlds in
    blocks of `self.scratch_worlds` (<= 32) so all 7 ephemeral scratch arrays stay 100% L2-resident
    and 100% CUDA-graph capturable with zero host syncs."""
    scale = self._ones if auto_scale is None else auto_scale
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or self.nworld
    ncam = len(self.lr_sizes)
    hr_target = lr_out if hr_out is None else hr_out
    write_flag = 1 if (write_hr_hdr and hr_out is not None) else 0
    chunk_w = self.scratch_worlds
    uniform = (
      ncam >= 2
      and all(sz == self.lr_sizes[0] for sz in self.lr_sizes)
      and all(sz == self.hr_sizes[0] for sz in self.hr_sizes)
    )

    def _launch_chunk(
      unit_offset: int,
      chunk_n: int,
      cam_arg: int,
      adr_lr: int,
      adr_pred: int,
      adr_hr: int,
      rw: int,
      rh: int,
      pw: int,
      ph: int,
      ow: int,
      oh: int,
    ) -> None:
      n_rows = chunk_n * (-cam_arg) if cam_arg < 0 else chunk_n
      wp.launch(
        tsr_analysis_lr,
        dim=(n_rows, rw * rh),
        inputs=[lr_out, tmp, exposure, scale, lr_lens, w_arr, unit_offset, cam_arg, adr_lr, rw, rh],
        outputs=[self.lr_instab, self.lr_mu, self.lr_sigma, self.lr_mv_dil, self.lr_struct, self.lr_flags],
        device=self.device,
      )
      if self.neural:
        assert self.weights is not None
        wp.launch(
          tsr_predict_v2,
          dim=(n_rows, pw * ph),
          inputs=[
            lr_out,
            self.lr_sigma,
            self.lr_mv_dil,
            self.lr_struct,
            self.lr_flags,
            self.history,
            self.hist_len,
            tmp,
            exposure,
            scale,
            lr_lens,
            hr_lens,
            w_arr,
            unit_offset,
            cam_arg,
            adr_lr,
            adr_pred,
            adr_hr,
            rw,
            rh,
            pw,
            ph,
            ow,
            oh,
            self.weights.w1,
            self.weights.b1,
            self.weights.w2,
            self.weights.b2,
          ],
          outputs=[self.lr_feedback, self.pred1, self.pred2],
          device=self.device,
        )
      if display is not None:
        env, lut_table, lut_indices, lut_params, graded = display
        wp.launch(
          tsr_resolve_hr_display,
          dim=(n_rows, ow * oh),
          inputs=[
            lr_out,
            self.lr_mu,
            self.lr_sigma,
            self.lr_mv_dil,
            self.lr_struct,
            self.lr_flags,
            self.pred1,
            self.pred2,
            tmp,
            exposure,
            scale,
            lr_lens,
            hr_lens,
            w_arr,
            env,
            lut_table,
            lut_indices,
            lut_params,
            graded,
            unit_offset,
            1 if self.neural else 0,
            write_flag,
            cam_arg,
            adr_lr,
            adr_pred,
            adr_hr,
            rw,
            rh,
            pw,
            ph,
            ow,
            oh,
          ],
          outputs=[self.history, self.hist_len, hr_target],
          device=self.device,
        )
      else:
        wp.launch(
          tsr_resolve_hr,
          dim=(n_rows, ow * oh),
          inputs=[
            lr_out,
            self.lr_mu,
            self.lr_sigma,
            self.lr_mv_dil,
            self.lr_struct,
            self.lr_flags,
            self.pred1,
            self.pred2,
            tmp,
            exposure,
            scale,
            lr_lens,
            hr_lens,
            w_arr,
            unit_offset,
            1 if self.neural else 0,
            write_flag,
            cam_arg,
            adr_lr,
            adr_pred,
            adr_hr,
            rw,
            rh,
            pw,
            ph,
            ow,
            oh,
          ],
          outputs=[self.history, self.hist_len, hr_target],
          device=self.device,
        )

    for unit_offset in range(0, nunit, chunk_w):
      chunk_n = min(chunk_w, nunit - unit_offset)
      if uniform:
        rw, rh = self.lr_sizes[0]
        pw, ph = self.pred_sizes[0]
        ow, oh = self.hr_sizes[0]
        _launch_chunk(unit_offset, chunk_n, -ncam, 0, 0, 0, rw, rh, pw, ph, ow, oh)
      else:
        for c in range(ncam):
          rw, rh = self.lr_sizes[c]
          pw, ph = self.pred_sizes[c]
          ow, oh = self.hr_sizes[c]
          _launch_chunk(
            unit_offset, chunk_n, c, self.lr_adr[c], self.pred_adr[c], self.hr_adr[c], rw, rh, pw, ph, ow, oh
          )

  def step(
    self,
    *,
    lr_hdr: wp.array[wp.vec3, [int, int]],
    lr_depth: wp.array[float, [int, int]],
    lr_motion: wp.array[wp.vec2, [int, int]] | wp.array[wp.vec2h, [int, int]],
    lr_flow_status: wp.array[wp.uint8, [int, int]],
    lr_prev_gz: wp.array[wp.float16, [int, int, int]],
    lr_dynamic: wp.array[wp.uint8, [int, int]],
    jitter: wp.array[wp.vec2, [int]],
    frame_idx: wp.array[int, [int]],
    reset_flag: wp.array[wp.uint8, [int]],
    exp_scale: wp.array[float, [int]],
    hr_out: wp.array[wp.vec3, [int, int]] | None = None,
  ) -> wp.array[wp.vec3, [int, int]]:
    """Standalone tensor wrapper executing the production `run()` kernels on raw Warp arrays."""
    if hr_out is None:
      if self.hr_out is None:
        self.hr_out = wp.zeros((self.nworld, self.hr_npix), dtype=wp.vec3, device=self.device)
      out_buf = self.hr_out
    else:
      out_buf = hr_out
    lr_tbl = OutputTable()
    lr_tbl.hdr = wp.uint64(lr_hdr.ptr or 0)
    lr_tbl.depth = wp.uint64(lr_depth.ptr or 0)
    lr_tbl.flow_status = wp.uint64(lr_flow_status.ptr or 0)
    lr_tbl.world_skip = self._no_skip
    lr_arr = OutputArrays()
    lr_arr.table = lr_tbl
    lr_arr.rows, lr_arr.row = lr_hdr.shape[0], lr_hdr.shape[1]
    lr_arr.bits = OUT_HDR | OUT_DEPTH | OUT_FLOW_STATUS
    lr_arr.half = 0

    hr_tbl = OutputTable()
    hr_tbl.hdr = wp.uint64(out_buf.ptr or 0)
    hr_tbl.world_skip = self._no_skip
    hr_arr = OutputArrays()
    hr_arr.table = hr_tbl
    hr_arr.rows, hr_arr.row = out_buf.shape[0], out_buf.shape[1]
    hr_arr.bits = OUT_HDR
    hr_arr.half = 0

    tmp = Temporal()
    tmp.frame = frame_idx
    tmp.count = self._step_count
    tmp.gz = lr_prev_gz
    is_m16 = wp.types.types_equal(lr_motion.dtype, wp.vec2h)
    tmp.motion = self._dummy_motion32 if is_m16 else cast("wp.array[wp.vec2, [int, int]]", lr_motion)
    tmp.motion16 = cast("wp.array[wp.vec2h, [int, int]]", lr_motion) if is_m16 else self._dummy_motion16
    tmp.reset_history = reset_flag
    tmp.jitter = jitter
    tmp.dynamic_mask = lr_dynamic
    tmp.flags = TEMPORAL_MOTION16 if is_m16 else 0

    self.run(
      lr_arr,
      tmp,
      exp_scale,
      self._step_lr_lens,
      self._step_hr_lens,
      hr_out=hr_arr,
      auto_scale=self._ones,
      write_hr_hdr=True,
    )
    return out_buf
