"""Color math of the display path: the tone mappers that turn exposed HDR radiance into display
values, the sRGB transfer functions and the 8-bit RGBA packing of the color output.

Device functions (`display_transform`, `encode_display`, the tone mappers) and their host
counterparts (`srgb_to_linear`, `inverse_display_transform`: the exposed color a display value
comes from, solved on the host in NumPy).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import numpy.typing as npt
import warp as wp

from raywarp._base.types import ToneMapper
from raywarp.scene.images.colorspace import REC709_Y

if TYPE_CHECKING:
  from raywarp._base.dims import AnyRank

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})


# The sRGB transfer function (IEC 61966-2-1): linear segment slope and its end (linear / encoded),
# the power segment's exponent, scale and offset (encoded = scale x^(1/gamma) - offset).
SRGB_SLOPE: Final = 12.92
SRGB_LINEAR_CUTOFF: Final = 0.0031308
SRGB_ENCODED_CUTOFF: Final = 0.04045
SRGB_GAMMA: Final = 2.4
SRGB_SCALE: Final = 1.055
SRGB_OFFSET: Final = 0.055
# Largest 8-bit channel value (unorm8 <-> [0, 1]).
_UNORM8: Final = 255.0
# Khronos PBR Neutral: the toe below which the black offset is quadratic, and the offset above it.
_NEUTRAL_TOE: Final = 0.08
_NEUTRAL_OFFSET: Final = 0.04
# Troy Sobotka / Blender 4.0+ AgX: log2 EV domain [-12.47393, 4.026069] and display gamma (2.2).
# AgX Punchy look (Troy Sobotka / Benjamin Wrensch / Blender 4.0+ Medium-High/Punchy):
# +0.433 EV pre-exposure shift (`* 1.35`) paired with `power = 1.35` (`2.2 * 1.35 = 2.97`)
# anchors 18% middle grey cleanly while restoring crisp shadows without AgX Base's milky grey veil.
_AGX_LOOK_POWER: Final = 1.35
_AGX_LOOK_EV: Final = 0.4329594072761063  # log2(1.35)
_AGX_MIN_EV: Final = -12.47393 - _AGX_LOOK_EV
_AGX_MAX_EV: Final = 4.026069 - _AGX_LOOK_EV
_AGX_INV_SPAN: Final = 1.0 / (_AGX_MAX_EV - _AGX_MIN_EV)
_AGX_GAMMA: Final = 2.2 * _AGX_LOOK_POWER
# AgX inset / outset matrices (linear Rec. 709 <-> AgX inset working space, row-major).
_AGX_INSET: Final = wp.constant(
  wp.mat33(
    0.842479062253094,
    0.0784335999999992,
    0.0792237451477643,
    0.0423282422610123,
    0.878468636469772,
    0.0791661274605434,
    0.0423756549057051,
    0.0784336,
    0.879142973793104,
  )
)
_AGX_OUTSET: Final = wp.constant(
  wp.mat33(
    1.19687900512017,
    -0.0980208811401368,
    -0.0990297440797205,
    -0.0528968517574562,
    1.15190312990417,
    -0.0989611768448433,
    -0.0529716355144438,
    -0.0980434501171241,
    1.15107367264116,
  )
)


@wp.func
def sanitize_hdr(
  # In:
  c: wp.vec3,
) -> wp.vec3:
  """Clamps linear HDR to finite non-negative values safe for quadratic tone curves and grading."""
  hi = wp.static(1.0e15)
  return wp.vec3(
    wp.clamp(wp.where(wp.isfinite(c[0]), c[0], wp.where(c[0] > 0.0, hi, 0.0)), 0.0, hi),
    wp.clamp(wp.where(wp.isfinite(c[1]), c[1], wp.where(c[1] > 0.0, hi, 0.0)), 0.0, hi),
    wp.clamp(wp.where(wp.isfinite(c[2]), c[2], wp.where(c[2] > 0.0, hi, 0.0)), 0.0, hi),
  )


@wp.func
def tonemap_pbr_neutral(
  # In:
  color: wp.vec3,
) -> wp.vec3:
  """Khronos PBR Neutral tone mapper (keeps base colors under neutral light)."""
  color = sanitize_hdr(color)
  start_compression = wp.static(0.8 - _NEUTRAL_OFFSET)
  desaturation = 0.15

  x = wp.min(color[0], wp.min(color[1], color[2]))
  offset = wp.static(_NEUTRAL_OFFSET)
  if x < wp.static(_NEUTRAL_TOE):
    offset = x - 6.25 * x * x
  c = color - wp.vec3(offset)

  peak = wp.max(c[0], wp.max(c[1], c[2]))
  if peak < start_compression:
    return c

  d = 1.0 - start_compression
  new_peak = 1.0 - d * d / (peak + d - start_compression)
  c = c * (new_peak / peak)
  g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0)
  return c * (1.0 - g) + wp.vec3(new_peak * g)


@wp.func
def tonemap_aces(
  # In:
  color: wp.vec3,
) -> wp.vec3:
  """ACES RRT + ODT fit (Stephen Hill), operating on linear Rec.709."""
  color = sanitize_hdr(color)
  # sRGB -> ACES AP1 with the RRT saturation baked in.
  a = wp.mat33(0.59719, 0.35458, 0.04823, 0.07600, 0.90834, 0.01566, 0.02840, 0.13383, 0.83777)
  b = wp.mat33(1.60475, -0.53108, -0.07367, -0.10208, 1.10813, -0.00605, -0.00327, -0.07276, 1.07602)
  v = a @ color
  num = wp.cw_mul(v, v + wp.vec3(0.0245786)) - wp.vec3(0.000090537)
  den = wp.cw_mul(v, 0.983729 * v + wp.vec3(0.4329510)) + wp.vec3(0.238081)
  v = wp.cw_div(num, den)
  return b @ v


@wp.func
def tonemap_aces_rtx(
  # In:
  color: wp.vec3,
) -> wp.vec3:
  """Narkowicz's ACES fit as Omniverse RTX applies it ("acesApproximation").

  Exposure is applied before this curve, identically for every tone mapper.
  """
  x = sanitize_hdr(color)
  return wp.cw_div(wp.cw_mul(x, x * 2.51 + wp.vec3(0.03)), wp.cw_mul(x, x * 2.43 + wp.vec3(0.59)) + wp.vec3(0.14))


@wp.func
def tonemap_agx(
  # In:
  color: wp.vec3,
) -> wp.vec3:
  """Troy Sobotka / Blender 4.0+ AgX with the Punchy look (`+0.433 EV` pre-exposure `* 1.35` and
  `power = 1.35` contrast curve on top of the 2.2 display gamma: inset matrix -> log2 -> 6th-order
  contrast sigmoid -> outset matrix -> linear Rec. 709): anchors 18% middle grey with crisp shadows
  and clean highlight desaturation without ACES blue-to-purple skew."""
  v = _AGX_INSET @ sanitize_hdr(color)
  # Clamp to finite positive range before log2 (safe against 0 or huge HDR radiance).
  x = wp.vec3(
    wp.clamp((wp.log2(wp.clamp(v[0], 1.0e-10, 1.0e30)) - wp.static(_AGX_MIN_EV)) * wp.static(_AGX_INV_SPAN), 0.0, 1.0),
    wp.clamp((wp.log2(wp.clamp(v[1], 1.0e-10, 1.0e30)) - wp.static(_AGX_MIN_EV)) * wp.static(_AGX_INV_SPAN), 0.0, 1.0),
    wp.clamp((wp.log2(wp.clamp(v[2], 1.0e-10, 1.0e30)) - wp.static(_AGX_MIN_EV)) * wp.static(_AGX_INV_SPAN), 0.0, 1.0),
  )
  x2 = wp.cw_mul(x, x)
  x4 = wp.cw_mul(x2, x2)
  y = (
    15.5 * wp.cw_mul(x4, x2)
    - 40.14 * wp.cw_mul(x4, x)
    + 31.96 * x4
    - 6.868 * wp.cw_mul(x2, x)
    + 0.4298 * x2
    + 0.1191 * x
    - wp.vec3(0.00232)
  )
  out = _AGX_OUTSET @ y
  out = wp.min(wp.max(out, wp.vec3(0.0)), wp.vec3(1.0))
  return wp.vec3(
    wp.pow(out[0], wp.static(_AGX_GAMMA)),
    wp.pow(out[1], wp.static(_AGX_GAMMA)),
    wp.pow(out[2], wp.static(_AGX_GAMMA)),
  )


@wp.func
def srgb_oetf(
  # In:
  x: wp.float32,
) -> wp.float32:
  """Linear -> sRGB-encoded display value (the sRGB transfer function)."""
  if x <= wp.static(SRGB_LINEAR_CUTOFF):
    return wp.static(SRGB_SLOPE) * x
  return wp.static(SRGB_SCALE) * wp.pow(x, wp.static(1.0 / SRGB_GAMMA)) - wp.static(SRGB_OFFSET)


@wp.func
def srgb_oetf_fast8(
  # In:
  x: wp.float32,
) -> wp.float32:
  """Fast 3-`sqrt` minimax fit of `srgb_oetf` for 8-bit quantized output encoding (exact linear
  segment below `SRGB_LINEAR_CUTOFF`, endpoint-pinned at 1.0; max error `< 0.01 / 255` LSB,
  `PSNR > 74 dB`, zero `pow` transcendentals)."""
  if x <= wp.static(SRGB_LINEAR_CUTOFF):
    return wp.static(SRGB_SLOPE) * x
  s1 = wp.sqrt(x)
  s2 = wp.sqrt(s1)
  s3 = wp.sqrt(s2)
  return wp.clamp(
    -0.002911577 + 0.650586963 * s1 + 0.695447922 * s2 - 0.323733151 * s3 - 0.0193901565 * x,
    0.0,
    1.0,
  )


@wp.func
def srgb_eotf(
  # In:
  x: wp.float32,
) -> wp.float32:
  """SRGB-encoded display value -> linear."""
  if x <= wp.static(SRGB_ENCODED_CUTOFF):
    return x * wp.static(1.0 / SRGB_SLOPE)
  return wp.pow((x + wp.static(SRGB_OFFSET)) * wp.static(1.0 / SRGB_SCALE), wp.static(SRGB_GAMMA))


@wp.func
def luminance(
  # In:
  c: wp.vec3,
) -> wp.float32:
  """Relative luminance of linear Rec. 709 color."""
  return wp.dot(c, wp.static(wp.vec3(*REC709_Y)))


def srgb_to_linear(x: npt.ArrayLike) -> AnyRank[np.float64]:
  """SRGB display values in [0, 1] -> linear (host-side `srgb_eotf`)."""
  x = np.asarray(x, dtype=np.float64)
  return np.where(x <= SRGB_ENCODED_CUTOFF, x / SRGB_SLOPE, ((x + SRGB_OFFSET) / SRGB_SCALE) ** SRGB_GAMMA)


@wp.func
def display_transform(
  # In:
  color: wp.vec3,
  tone_mapper: wp.int32,
) -> wp.vec3:
  """Exposed linear HDR -> tone-mapped linear [0, 1].

  The result is still linear: average sub-pixel samples on it, then encode (`encode_display`).
  """
  c = sanitize_hdr(color)
  if tone_mapper == wp.static(int(ToneMapper.PBR_NEUTRAL)):
    c = tonemap_pbr_neutral(c)
  elif tone_mapper == wp.static(int(ToneMapper.ACES)):
    c = tonemap_aces(c)
  elif tone_mapper == wp.static(int(ToneMapper.ACES_RTX)):
    c = tonemap_aces_rtx(c)
  elif tone_mapper == wp.static(int(ToneMapper.AGX)):
    c = tonemap_agx(c)
  return wp.min(wp.max(c, wp.vec3(0.0)), wp.vec3(1.0))


# Newton iterations of `inverse_display_transform` and their stopping residual; the Jacobian's
# forward-difference step (relative to the color, with a floor) and the Levenberg-Marquardt damping.
_INVERSE_ITERATIONS: Final = 64
_INVERSE_TOLERANCE: Final = 1.0e-7
_JACOBIAN_STEP: Final = 1.0e-5
_MIN_JACOBIAN_STEP: Final = 1.0e-6
_LM_DAMPING: Final = 1.0e-6

# Host-side mirrors of the ACES and AgX 3x3 matrices (row-major, matching the device constants).
_ACES_A_HOST: Final = np.array(
  [
    [0.59719, 0.35458, 0.04823],
    [0.07600, 0.90834, 0.01566],
    [0.02840, 0.13383, 0.83777],
  ],
  dtype=np.float64,
)
_ACES_B_HOST: Final = np.array(
  [
    [1.60475, -0.53108, -0.07367],
    [-0.10208, 1.10813, -0.00605],
    [-0.00327, -0.07276, 1.07602],
  ],
  dtype=np.float64,
)
_AGX_INSET_HOST: Final = np.array(
  [
    [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
    [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
    [0.0423756549057051, 0.0784336, 0.879142973793104],
  ],
  dtype=np.float64,
)
_AGX_OUTSET_HOST: Final = np.array(
  [
    [1.19687900512017, -0.0980208811401368, -0.0990297440797205],
    [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
    [-0.0529716355144438, -0.0980434501171241, 1.15107367264116],
  ],
  dtype=np.float64,
)


def _display_transform_host(color: AnyRank[np.float64], tone_mapper: int) -> AnyRank[np.float64]:
  """Host-side float64 mirror of `display_transform` (matching every device tone mapper)."""
  hi = 1.0e15
  c = np.clip(np.where(np.isfinite(color), color, np.where(color > 0.0, hi, 0.0)), 0.0, hi)
  if tone_mapper == int(ToneMapper.PBR_NEUTRAL):
    start_compression = 0.8 - _NEUTRAL_OFFSET
    desaturation = 0.15
    x = np.min(c, axis=-1, keepdims=True)
    offset = np.where(x < _NEUTRAL_TOE, x - 6.25 * x * x, _NEUTRAL_OFFSET)
    c = c - offset
    peak = np.max(c, axis=-1, keepdims=True)
    d = 1.0 - start_compression
    safe_peak = np.where(peak >= start_compression, peak, 1.0)
    new_peak = 1.0 - (d * d) / (safe_peak + d - start_compression)
    compressed = c * (new_peak / safe_peak)
    g = 1.0 - 1.0 / (desaturation * (safe_peak - new_peak) + 1.0)
    compressed = compressed * (1.0 - g) + new_peak * g
    c = np.where(peak < start_compression, c, compressed)
  elif tone_mapper == int(ToneMapper.ACES):
    v = c @ _ACES_A_HOST.T
    num = v * (v + 0.0245786) - 0.000090537
    den = v * (0.983729 * v + 0.4329510) + 0.238081
    c = (num / den) @ _ACES_B_HOST.T
  elif tone_mapper == int(ToneMapper.ACES_RTX):
    c = (c * (c * 2.51 + 0.03)) / (c * (c * 2.43 + 0.59) + 0.14)
  elif tone_mapper == int(ToneMapper.AGX):
    v = c @ _AGX_INSET_HOST.T
    x = np.clip((np.log2(np.clip(v, 1.0e-10, 1.0e30)) - _AGX_MIN_EV) * _AGX_INV_SPAN, 0.0, 1.0)
    x2 = x * x
    x4 = x2 * x2
    y = (
      15.5 * (x4 * x2)
      - 40.14 * (x4 * x)
      + 31.96 * x4
      - 6.868 * (x2 * x)
      + 0.4298 * x2
      + 0.1191 * x
      - 0.00232
    )
    out = np.clip(y @ _AGX_OUTSET_HOST.T, 0.0, 1.0)
    c = np.power(out, _AGX_GAMMA)
  return np.clip(c, 0.0, 1.0)


_ACES_A_INV_HOST: Final = np.linalg.inv(_ACES_A_HOST)
_ACES_B_INV_HOST: Final = np.linalg.inv(_ACES_B_HOST)
_AGX_INSET_INV_HOST: Final = np.linalg.inv(_AGX_INSET_HOST)
_AGX_OUTSET_INV_HOST: Final = np.linalg.inv(_AGX_OUTSET_HOST)


def _solve_quadratic_pos(a: AnyRank[np.float64], b: AnyRank[np.float64], c: AnyRank[np.float64]) -> AnyRank[np.float64]:
  """Largest real root of `a * x^2 + b * x + c = 0` clamped to `[0, 1e15]`."""
  disc = np.maximum(b * b - 4.0 * a * c, 0.0)
  quad = np.abs(a) > 1.0e-12
  safe_a = np.where(quad, a, 1.0)
  safe_b = np.where(np.abs(b) > 1.0e-12, b, 1.0)
  root = np.where(quad, (-b + np.sqrt(disc)) / (2.0 * safe_a), -c / safe_b)
  return np.clip(root, 0.0, 1.0e15)


def _pbr_neutral_initial(target: AnyRank[np.float64]) -> AnyRank[np.float64]:
  """Exact analytical inverse of `tonemap_pbr_neutral` for reachable display colors."""
  start_compression = 0.8 - _NEUTRAL_OFFSET
  desaturation = 0.15
  d = 1.0 - start_compression
  new_peak = np.max(target, axis=-1, keepdims=True)
  in_shoulder = new_peak >= start_compression
  safe_np = np.where(in_shoulder, np.minimum(new_peak, 1.0 - 1.0e-9), 0.5)
  peak = start_compression - d + (d * d) / (1.0 - safe_np)
  g = 1.0 - 1.0 / (desaturation * (peak - safe_np) + 1.0)
  uncompressed = ((target - safe_np * g) / np.maximum(1.0 - g, 1.0e-12)) * (peak / safe_np)
  c = np.where(in_shoulder, np.maximum(uncompressed, 0.0), target)
  m = np.min(c, axis=-1, keepdims=True)
  offset = np.where(m < _NEUTRAL_OFFSET, np.sqrt(np.maximum(m, 0.0) / 6.25) - m, _NEUTRAL_OFFSET)
  return np.clip(c + offset, 0.0, 1.0e15)


def _aces_initial(target: AnyRank[np.float64]) -> AnyRank[np.float64]:
  """Exact analytical inverse of `tonemap_aces` for reachable display colors."""
  u = target @ _ACES_B_INV_HOST.T
  a = np.maximum(1.0 - 0.983729 * u, 1.0e-12)
  b = 0.0245786 - 0.4329510 * u
  c = -(0.000090537 + 0.238081 * u)
  v = _solve_quadratic_pos(a, b, c)
  return np.clip(v @ _ACES_A_INV_HOST.T, 0.0, 1.0e15)


def _aces_rtx_initial(target: AnyRank[np.float64]) -> AnyRank[np.float64]:
  """Exact analytical inverse of `tonemap_aces_rtx` for reachable display colors."""
  a = np.maximum(2.51 - 2.43 * target, 1.0e-12)
  b = 0.03 - 0.59 * target
  c = -0.14 * target
  return _solve_quadratic_pos(a, b, c)


def _agx_initial(target: AnyRank[np.float64]) -> AnyRank[np.float64]:
  """Exact 1D bisection inverse of `tonemap_agx` for reachable display colors."""
  out = np.power(np.clip(target, 0.0, 1.0), 1.0 / _AGX_GAMMA)
  y_target = out @ _AGX_OUTSET_INV_HOST.T
  lo = np.zeros_like(y_target)
  hi = np.ones_like(y_target)
  for _ in range(52):
    mid = 0.5 * (lo + hi)
    m2 = mid * mid
    m4 = m2 * m2
    y = 15.5 * (m4 * m2) - 40.14 * (m4 * mid) + 31.96 * m4 - 6.868 * (m2 * mid) + 0.4298 * m2 + 0.1191 * mid - 0.00232
    lo = np.where(y < y_target, mid, lo)
    hi = np.where(y < y_target, hi, mid)
  x = 0.5 * (lo + hi)
  v = np.power(2.0, x * (_AGX_MAX_EV - _AGX_MIN_EV) + _AGX_MIN_EV)
  return np.clip(v @ _AGX_INSET_INV_HOST.T, 0.0, 1.0e15)


def inverse_display_transform(display: npt.ArrayLike, tone_mapper: int) -> AnyRank[np.float64]:
  """Exposed linear HDR colors (..., 3) whose `display_transform` is `display` (display-linear).

  Solved purely on the host in NumPy via exact analytical / 1D-bisection inversion plus adaptive
  Levenberg-Marquardt Newton refinement for out-of-gamut / clamped colors (zero Warp launch or
  device-to-host sync).
  """
  d = np.asarray(display, dtype=np.float64)
  target = np.clip(d, 0.0, 1.0)
  if tone_mapper == int(ToneMapper.CLAMP) or target.size == 0:
    return target.copy()
  flat = target.reshape(-1, 3)
  nonzero = np.any(flat > 0.0, axis=-1)
  if not np.any(nonzero):
    return np.zeros_like(target)
  out = np.zeros_like(flat)
  t_act = flat[nonzero]
  if tone_mapper == int(ToneMapper.PBR_NEUTRAL):
    x = _pbr_neutral_initial(t_act)
  elif tone_mapper == int(ToneMapper.ACES):
    x = _aces_initial(t_act)
  elif tone_mapper == int(ToneMapper.ACES_RTX):
    x = _aces_rtx_initial(t_act)
  elif tone_mapper == int(ToneMapper.AGX):
    x = _agx_initial(t_act)
  else:
    x = t_act.copy()
  eye = np.eye(3, dtype=np.float64)
  lam = np.full(len(t_act), _LM_DAMPING, dtype=np.float64)
  active = np.ones(len(t_act), dtype=np.bool_)
  for _ in range(_INVERSE_ITERATIONS):
    idx = np.flatnonzero(active)
    if len(idx) == 0:
      break
    xa = x[idx]
    ya = _display_transform_host(xa, tone_mapper)
    ra = ya - t_act[idx]
    still = np.max(np.abs(ra), axis=-1) >= _INVERSE_TOLERANCE
    if not np.any(still):
      break
    idx = idx[still]
    xa = xa[still]
    ra = ra[still]
    active[:] = False
    active[idx] = True
    jac = np.empty((len(idx), 3, 3), dtype=np.float64)
    for k in range(3):
      h = np.maximum(_JACOBIAN_STEP * xa[:, k], _MIN_JACOBIAN_STEP)
      x_hi = xa.copy()
      x_lo = xa.copy()
      x_hi[:, k] = xa[:, k] + h
      x_lo[:, k] = np.maximum(xa[:, k] - h, 0.0)
      span = x_hi[:, k] - x_lo[:, k]
      jac[:, :, k] = (_display_transform_host(x_hi, tone_mapper) - _display_transform_host(x_lo, tone_mapper)) / span[:, None]
    jt = np.swapaxes(jac, 1, 2)
    jtj = jt @ jac
    rhs = np.einsum("nij,nj->ni", jt, ra)
    step = np.empty_like(xa)
    for row in range(len(idx)):
      step[row] = np.linalg.solve(jtj[row] + eye * lam[idx[row]], rhs[row])
    cand = np.clip(xa - step, 0.0, 1.0e15)
    rc = _display_transform_host(cand, tone_mapper) - t_act[idx]
    better = np.sum(rc * rc, axis=-1) < np.sum(ra * ra, axis=-1)
    x[idx] = np.where(better[:, None], cand, xa)
    lam[idx] = np.where(better, np.maximum(lam[idx] * 0.25, 1.0e-12), np.minimum(lam[idx] * 8.0, 1.0e6))
  out[nonzero] = x
  return out.reshape(d.shape)


@wp.func
def pack_rgba(
  # In:
  r: wp.float32,
  g: wp.float32,
  b: wp.float32,
  a: wp.float32,
) -> wp.uint32:
  """8-bit channel values (truncated and clamped to 0..255) packed in RGBA byte order."""
  return wp.uint32(
    (wp.clamp(wp.int32(a), 0, 255) << wp.int32(24))
    | (wp.clamp(wp.int32(b), 0, 255) << wp.int32(16))
    | (wp.clamp(wp.int32(g), 0, 255) << wp.int32(8))
    | wp.clamp(wp.int32(r), 0, 255)
  )


@wp.func
def unpack_rgba(
  # In:
  c: wp.uint32,
) -> wp.vec4:
  """`pack_rgba`'s bytes (R in the lowest) as floats in [0, 1]."""
  v = wp.int32(c)  # int32 bit operations (the sign bit is masked off)
  return wp.vec4(
    wp.float32(v & 0xFF) / wp.static(_UNORM8),
    wp.float32((v >> 8) & 0xFF) / wp.static(_UNORM8),
    wp.float32((v >> 16) & 0xFF) / wp.static(_UNORM8),
    wp.float32((v >> 24) & 0xFF) / wp.static(_UNORM8),
  )


@wp.func
def encode_display(
  # In:
  c: wp.vec3,
  alpha: wp.float32,
) -> wp.uint32:
  """Display-linear color in [0, 1] and alpha in [0, 1] -> 8-bit sRGB + alpha, RGBA byte order.

  One 32-bit store; alpha 1 (255) unless the coverage alpha is requested (`ColorOutput.alpha`).
  """
  # + 0.5: `pack_rgba` truncates, so the 8-bit values are rounded to nearest.
  return pack_rgba(
    srgb_oetf_fast8(wp.clamp(c[0], 0.0, 1.0)) * wp.static(_UNORM8) + 0.5,
    srgb_oetf_fast8(wp.clamp(c[1], 0.0, 1.0)) * wp.static(_UNORM8) + 0.5,
    srgb_oetf_fast8(wp.clamp(c[2], 0.0, 1.0)) * wp.static(_UNORM8) + 0.5,
    wp.clamp(alpha, 0.0, 1.0) * wp.static(_UNORM8) + 0.5,
  )
