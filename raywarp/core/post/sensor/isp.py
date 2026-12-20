"""Camera ISP effects for the sensor pass: fixed-pattern sensor noise (PRNU/DSNU), Bayer CFA
mosaic with 5x5 Malvar-He-Cutler linear demosaicing, and batched 8x8 DCT JPEG compression.

All passes are runtime-controlled and have zero cost when disabled (`prnu_sigma == 0`,
`dsnu_sigma == 0`, `bayer == 0`, `jpeg_quality == 0`).

A plain Warp module (`kernel_code.WARP_MODULES`).
"""

from __future__ import annotations

import math
from typing import Final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB, Cameras, OutputArrays, skipped
from raywarp.core.kernels.display import write_display
from raywarp.core.post.sensor.inputs import decode_display, read_alpha, srgb_decode, srgb_encode
from raywarp.core.trace.rays import camera

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Distinct deterministic stream ids for PRNU (gain) and DSNU (dark current offset).
_PRNU_STREAM: Final = 0x912E01
_DSNU_STREAM: Final = 0xD52E02

# Bayer pattern codes (`settings.sensor.BAYER_PATTERNS`).
BAYER_RGGB: Final = 1
BAYER_BGGR: Final = 2
BAYER_GRBG: Final = 3
BAYER_GBRG: Final = 4

# Orthonormal 1D 8-point DCT-II / IDCT-II butterfly constants (`0.5 * cos/sin(k * pi / 16)`).
_INV_SQRT8: Final = 1.0 / math.sqrt(8.0)
_HC1: Final = 0.5 * math.cos(math.pi / 16.0)
_HS1: Final = 0.5 * math.sin(math.pi / 16.0)
_HC3: Final = 0.5 * math.cos(3.0 * math.pi / 16.0)
_HS3: Final = 0.5 * math.sin(3.0 * math.pi / 16.0)
_HC6: Final = 0.5 * math.cos(6.0 * math.pi / 16.0)
_HS6: Final = 0.5 * math.sin(6.0 * math.pi / 16.0)

# Compact 8-element float32 vector for 1D butterfly stages (zero 8x8 matrix register spills).
_vec8 = wp.types.vector(8, wp.float32)

# Standard JPEG Annex K luminance & chrominance 8x8 quantization tables (row-major).
_LUMA_Q_BASE: Final = np.array(
  [
    [16, 11, 10, 16, 24, 40, 51, 61],
    [12, 12, 14, 19, 26, 58, 60, 55],
    [14, 13, 16, 24, 40, 57, 69, 56],
    [14, 17, 22, 29, 51, 87, 80, 62],
    [18, 22, 37, 56, 68, 109, 103, 77],
    [24, 35, 55, 64, 81, 104, 113, 92],
    [49, 64, 78, 87, 103, 121, 120, 101],
    [72, 92, 95, 98, 112, 100, 103, 99],
  ],
  dtype=np.float32,
).reshape(64)

_CHROMA_Q_BASE: Final = np.array(
  [
    [17, 18, 24, 47, 99, 99, 99, 99],
    [18, 21, 26, 66, 99, 99, 99, 99],
    [24, 26, 56, 99, 99, 99, 99, 99],
    [47, 66, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
    [99, 99, 99, 99, 99, 99, 99, 99],
  ],
  dtype=np.float32,
).reshape(64)


def jpeg_quant_tables(quality: int, device: wp.Device) -> tuple[wp.array[float, [64]], wp.array[float, [64]]]:
  """IJG/Annex-K luminance and chrominance 8x8 Q tables scaled for `quality` in 1..100."""
  q = max(1, min(100, quality))
  scale = 5000.0 / float(q) if q < 50 else 200.0 - 2.0 * float(q)
  luma = np.maximum(np.floor((_LUMA_Q_BASE * scale + 50.0) / 100.0), 1.0).astype(np.float32)
  chroma = np.maximum(np.floor((_CHROMA_Q_BASE * scale + 50.0) / 100.0), 1.0).astype(np.float32)
  luma_wp = wp.empty(64, dtype=float, device=device)
  chroma_wp = wp.empty(64, dtype=float, device=device)
  luma_wp.assign(luma)
  chroma_wp.assign(chroma)
  return luma_wp, chroma_wp


# ---------------------------------------------------------------------------
# PRNU / DSNU fixed-pattern sensor noise (deterministic per-pixel, locked across frames)
# ---------------------------------------------------------------------------


@wp.func
def _fpn_gauss(worldid: int, pixel_adr: int, channel: int, stream: int) -> float:
  """Deterministic standard-normal fixed-pattern sample keyed only on `(worldid, pixel_adr,
  channel)` and `stream` (independent of frame index so the pattern stays locked across frames)."""
  h = (
    wp.uint32(worldid) * wp.uint32(16777619)
    + wp.uint32(pixel_adr) * wp.uint32(374761393)
    + wp.uint32(channel) * wp.uint32(668265263)
  )
  h = (h ^ (h >> wp.uint32(13))) * wp.uint32(1274126177)
  h = h ^ (h >> wp.uint32(16))
  state = wp.rand_init(int(h & wp.uint32(0x7FFFFFFF)), stream)
  u1 = wp.max(wp.randf(state), wp.static(2.0**-24))
  u2 = wp.randf(state)
  return wp.sqrt(-2.0 * wp.log(u1)) * wp.cos(wp.static(2.0 * math.pi) * u2)


@wp.func(inline=True)
def _get_ch(v: wp.vec3, ch: int) -> float:
  """Selects component `ch` (0, 1 or 2) of `v` without dynamic vector indexing."""
  if ch == 0:
    return v[0]
  if ch == 1:
    return v[1]
  return v[2]


@wp.func(inline=True)
def _set_ch(v: wp.vec3, ch: int, val: float) -> wp.vec3:
  """Replaces component `ch` (0, 1 or 2) of `v` without dynamic vector indexing."""
  if ch == 0:
    return wp.vec3(val, v[1], v[2])
  if ch == 1:
    return wp.vec3(v[0], val, v[2])
  return wp.vec3(v[0], v[1], val)


@wp.func(inline=True)
def _apply_fpn_ch(v: float, worldid: int, pixel_adr: int, ch: int, prnu_sigma: float, dsnu_sigma: float) -> float:
  """Applies PRNU gain and DSNU offset to a single channel `ch`."""
  if prnu_sigma > 0.0:
    gain = wp.max(1.0 + prnu_sigma * _fpn_gauss(worldid, pixel_adr, ch, wp.static(_PRNU_STREAM)), 0.0)
    v = v * gain
  if dsnu_sigma > 0.0:
    v = v + dsnu_sigma * _fpn_gauss(worldid, pixel_adr, ch, wp.static(_DSNU_STREAM))
  return wp.max(v, 0.0)


@wp.func
def apply_fpn(
  # In:
  rgb: wp.vec3,
  worldid: int,
  pixel_adr: int,
  prnu_sigma: float,
  dsnu_sigma: float,
) -> wp.vec3:
  """Applies cross-frame-locked multiplicative PRNU gain and additive DSNU dark-signal noise."""
  if prnu_sigma <= 0.0 and dsnu_sigma <= 0.0:
    return rgb
  return wp.vec3(
    _apply_fpn_ch(rgb[0], worldid, pixel_adr, 0, prnu_sigma, dsnu_sigma),
    _apply_fpn_ch(rgb[1], worldid, pixel_adr, 1, prnu_sigma, dsnu_sigma),
    _apply_fpn_ch(rgb[2], worldid, pixel_adr, 2, prnu_sigma, dsnu_sigma),
  )


# ---------------------------------------------------------------------------
# Bayer CFA mosaic + 5x5 Malvar-He-Cutler (2004) linear demosaic
# ---------------------------------------------------------------------------


@wp.func
def bayer_channel(x: int, y: int, pattern: int) -> int:
  """Color channel index (`0=R, 1=G, 2=B`) at pixel `(x, y)` for Bayer `pattern` (1..4)."""
  px = x & 1
  py = y & 1
  if pattern == wp.static(BAYER_RGGB):
    if py == 0 and px == 0:
      return 0
    if py == 1 and px == 1:
      return 2
    return 1
  if pattern == wp.static(BAYER_BGGR):
    if py == 0 and px == 0:
      return 2
    if py == 1 and px == 1:
      return 0
    return 1
  if pattern == wp.static(BAYER_GRBG):
    if py == 0 and px == 1:
      return 0
    if py == 1 and px == 0:
      return 2
    return 1
  # BAYER_GBRG (4)
  if py == 0 and px == 1:
    return 2
  if py == 1 and px == 0:
    return 0
  return 1


@wp.func
def _bayer_r_row(y: int, pattern: int) -> bool:
  """Whether row `y` contains Red sites (otherwise it contains Blue sites)."""
  py = y & 1
  if pattern == wp.static(BAYER_RGGB) or pattern == wp.static(BAYER_GRBG):
    return py == 0
  return py == 1


@wp.func(inline=True)
def _mirror_bayer(coord: int, limit: int) -> int:
  """Parity-preserving mirror reflection into `[0, limit - 1]` so all 4 borders keep exact CFA
  color parity without edge false-color fringing."""
  if limit <= 1:
    return 0
  if limit == 2:
    return coord & 1
  c = coord
  if c < 0:
    c = -c
  if c >= limit:
    c = 2 * (limit - 1) - c
  return wp.clamp(c, 0, limit - 1)


@wp.func
def _cfa_at_flat(cfa: wp.array2d[float], w: int, adr: int, width: int, height: int, x: int, y: int) -> float:
  """Parity-preserving mirrored single-channel CFA read at `(x, y)` in flat camera slice `adr`."""
  cx = _mirror_bayer(x, width)
  cy = _mirror_bayer(y, height)
  return cfa[w, adr + cy * width + cx]


@wp.func
def _mhc_reconstruct(
  # In:
  x: int,
  y: int,
  pattern: int,
  c00: float,
  cl1: float,
  cr1: float,
  cu1: float,
  cd1: float,
  cl2: float,
  cr2: float,
  cu2: float,
  cd2: float,
  cul: float,
  cur: float,
  cdl: float,
  cdr: float,
) -> wp.vec3:
  """5x5 Malvar-He-Cutler (2004) gradient-corrected linear demosaicing from a 5x5 CFA patch."""
  ch = bayer_channel(x, y, pattern)
  cross1 = cl1 + cr1 + cu1 + cd1
  cross2 = cl2 + cr2 + cu2 + cd2
  diag1 = cul + cur + cdl + cdr
  if ch == 0:
    # Red site: interpolate G and B.
    g = (4.0 * c00 + 2.0 * cross1 - cross2) * 0.125
    b = (6.0 * c00 + 2.0 * diag1 - 1.5 * cross2) * 0.125
    return wp.vec3(wp.clamp(c00, 0.0, 1.0), wp.clamp(g, 0.0, 1.0), wp.clamp(b, 0.0, 1.0))
  if ch == 2:
    # Blue site: interpolate R and G.
    r = (6.0 * c00 + 2.0 * diag1 - 1.5 * cross2) * 0.125
    g = (4.0 * c00 + 2.0 * cross1 - cross2) * 0.125
    return wp.vec3(wp.clamp(r, 0.0, 1.0), wp.clamp(g, 0.0, 1.0), wp.clamp(c00, 0.0, 1.0))
  # Green site: horizontal filter for the row's color, vertical filter for the column's color.
  horiz = (5.0 * c00 + 4.0 * (cl1 + cr1) - diag1 - (cl2 + cr2) + 0.5 * (cu2 + cd2)) * 0.125
  vert = (5.0 * c00 + 4.0 * (cu1 + cd1) - diag1 - (cu2 + cd2) + 0.5 * (cl2 + cr2)) * 0.125
  if _bayer_r_row(y, pattern):
    return wp.vec3(wp.clamp(horiz, 0.0, 1.0), wp.clamp(c00, 0.0, 1.0), wp.clamp(vert, 0.0, 1.0))
  return wp.vec3(wp.clamp(vert, 0.0, 1.0), wp.clamp(c00, 0.0, 1.0), wp.clamp(horiz, 0.0, 1.0))


@wp.kernel
def bayer_mosaic_flat(
  # In:
  out: OutputArrays,
  cams: Cameras,
  cam: int,
  pattern: int,
  srgb8: wp.array1d[float],
  # Out:
  cfa: wp.array2d[float],
):
  """Subsamples display-linear RGB in `out` into a single-channel Bayer CFA mosaic (`cam < 0`
  batches `-cam` uniform-resolution cameras over `(nunit * ncam, npix)`)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
  else:
    unit = uc
    c = cam
  w = camera.launch_world(cams, unit)
  lens = cams.lens[c]
  if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_RGB)) == 0:
    return
  width = cams.camera_res[c][0]
  height = cams.camera_res[c][1]
  y = i // width
  x = i - y * width
  adr = lens.adr + i
  rgb = decode_display(out, srgb8, w, adr, lens.adr, width * height)
  ch = bayer_channel(x, y, pattern)
  cfa[w, adr] = _get_ch(wp.vec3(rgb[0], rgb[1], rgb[2]), ch)


@wp.kernel
def bayer_demosaic_flat(
  # In:
  cams: Cameras,
  cfa: wp.array2d[float],
  cam: int,
  pattern: int,
  # Out:
  out: OutputArrays,
):
  """Demosaics single-channel `cfa` with 5x5 Malvar-He-Cutler filter back into `out` (`cam < 0`
  batches `-cam` uniform-resolution cameras over `(nunit * ncam, npix)`)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
  else:
    unit = uc
    c = cam
  w = camera.launch_world(cams, unit)
  lens = cams.lens[c]
  if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_RGB)) == 0:
    return
  width = cams.camera_res[c][0]
  height = cams.camera_res[c][1]
  y = i // width
  x = i - y * width
  base = lens.adr
  rgb = _mhc_reconstruct(
    x,
    y,
    pattern,
    _cfa_at_flat(cfa, w, base, width, height, x, y),
    _cfa_at_flat(cfa, w, base, width, height, x - 1, y),
    _cfa_at_flat(cfa, w, base, width, height, x + 1, y),
    _cfa_at_flat(cfa, w, base, width, height, x, y - 1),
    _cfa_at_flat(cfa, w, base, width, height, x, y + 1),
    _cfa_at_flat(cfa, w, base, width, height, x - 2, y),
    _cfa_at_flat(cfa, w, base, width, height, x + 2, y),
    _cfa_at_flat(cfa, w, base, width, height, x, y - 2),
    _cfa_at_flat(cfa, w, base, width, height, x, y + 2),
    _cfa_at_flat(cfa, w, base, width, height, x - 1, y - 1),
    _cfa_at_flat(cfa, w, base, width, height, x + 1, y - 1),
    _cfa_at_flat(cfa, w, base, width, height, x - 1, y + 1),
    _cfa_at_flat(cfa, w, base, width, height, x + 1, y + 1),
  )
  alpha = read_alpha(out, w, base + i)
  write_display(out, w, base + i, base, width * height, rgb, alpha)


# ---------------------------------------------------------------------------
# Batched 8x8 DCT JPEG ISP (BT.601 YCbCr + Annex K quantization)
# ---------------------------------------------------------------------------


@wp.func
def _dct1d_8(x: _vec8) -> _vec8:
  """Orthonormal 1D 8-point Type-II DCT butterfly (zero loops, zero local memory)."""
  t0 = x[0] + x[7]
  t7 = x[0] - x[7]
  t1 = x[1] + x[6]
  t6 = x[1] - x[6]
  t2 = x[2] + x[5]
  t5 = x[2] - x[5]
  t3 = x[3] + x[4]
  t4 = x[3] - x[4]
  u0 = t0 + t3
  u3 = t0 - t3
  u1 = t1 + t2
  u2 = t1 - t2
  y0 = (u0 + u1) * wp.static(_INV_SQRT8)
  y4 = (u0 - u1) * wp.static(_INV_SQRT8)
  y2 = wp.static(_HS6) * u3 + wp.static(_HC6) * u2
  y6 = wp.static(_HC6) * u3 - wp.static(_HS6) * u2
  y1 = wp.static(_HC1) * t7 + wp.static(_HC3) * t6 + wp.static(_HS3) * t5 + wp.static(_HS1) * t4
  y3 = wp.static(_HC3) * t7 - wp.static(_HS1) * t6 - wp.static(_HC1) * t5 - wp.static(_HS3) * t4
  y5 = wp.static(_HS3) * t7 - wp.static(_HC1) * t6 + wp.static(_HS1) * t5 + wp.static(_HC3) * t4
  y7 = wp.static(_HS1) * t7 - wp.static(_HS3) * t6 + wp.static(_HC3) * t5 - wp.static(_HC1) * t4
  return _vec8(y0, y1, y2, y3, y4, y5, y6, y7)


@wp.func
def _idct1d_8(x: _vec8) -> _vec8:
  """Orthonormal 1D 8-point Type-II IDCT butterfly (exact transpose of `_dct1d_8`)."""
  v0 = (x[0] + x[4]) * wp.static(_INV_SQRT8)
  v1 = (x[0] - x[4]) * wp.static(_INV_SQRT8)
  v3 = wp.static(_HS6) * x[2] + wp.static(_HC6) * x[6]
  v2 = wp.static(_HC6) * x[2] - wp.static(_HS6) * x[6]
  t0 = v0 + v3
  t3 = v0 - v3
  t1 = v1 + v2
  t2 = v1 - v2
  t7 = wp.static(_HC1) * x[1] + wp.static(_HC3) * x[3] + wp.static(_HS3) * x[5] + wp.static(_HS1) * x[7]
  t6 = wp.static(_HC3) * x[1] - wp.static(_HS1) * x[3] - wp.static(_HC1) * x[5] - wp.static(_HS3) * x[7]
  t5 = wp.static(_HS3) * x[1] - wp.static(_HC1) * x[3] + wp.static(_HS1) * x[5] + wp.static(_HC3) * x[7]
  t4 = wp.static(_HS1) * x[1] - wp.static(_HS3) * x[3] + wp.static(_HC3) * x[5] - wp.static(_HC1) * x[7]
  return _vec8(t0 + t7, t1 + t6, t2 + t5, t3 + t4, t3 - t4, t2 - t5, t1 - t6, t0 - t7)


@wp.func
def _col_dct_quant_idct(col: _vec8, q_table: wp.array1d[float], u: int) -> _vec8:
  """1D column DCT -> Annex-K quantization -> 1D column IDCT for frequency column `u`."""
  c = _dct1d_8(col)
  q0 = q_table[u]
  q1 = q_table[8 + u]
  q2 = q_table[16 + u]
  q3 = q_table[24 + u]
  q4 = q_table[32 + u]
  q5 = q_table[40 + u]
  q6 = q_table[48 + u]
  q7 = q_table[56 + u]
  q = _vec8(
    wp.round(c[0] / q0) * q0,
    wp.round(c[1] / q1) * q1,
    wp.round(c[2] / q2) * q2,
    wp.round(c[3] / q3) * q3,
    wp.round(c[4] / q4) * q4,
    wp.round(c[5] / q5) * q5,
    wp.round(c[6] / q6) * q6,
    wp.round(c[7] / q7) * q7,
  )
  return _idct1d_8(q)


@wp.func
def _dct_quant_idct_rows(
  r0: _vec8,
  r1: _vec8,
  r2: _vec8,
  r3: _vec8,
  r4: _vec8,
  r5: _vec8,
  r6: _vec8,
  r7: _vec8,
  q_table: wp.array1d[float],
) -> tuple[_vec8, _vec8, _vec8, _vec8, _vec8, _vec8, _vec8, _vec8]:
  """Separable 2D 8x8 DCT -> quantize -> IDCT on 8 register rows (1 channel at a time)."""
  a0 = _dct1d_8(r0)
  a1 = _dct1d_8(r1)
  a2 = _dct1d_8(r2)
  a3 = _dct1d_8(r3)
  a4 = _dct1d_8(r4)
  a5 = _dct1d_8(r5)
  a6 = _dct1d_8(r6)
  a7 = _dct1d_8(r7)
  c0 = _col_dct_quant_idct(_vec8(a0[0], a1[0], a2[0], a3[0], a4[0], a5[0], a6[0], a7[0]), q_table, 0)
  c1 = _col_dct_quant_idct(_vec8(a0[1], a1[1], a2[1], a3[1], a4[1], a5[1], a6[1], a7[1]), q_table, 1)
  c2 = _col_dct_quant_idct(_vec8(a0[2], a1[2], a2[2], a3[2], a4[2], a5[2], a6[2], a7[2]), q_table, 2)
  c3 = _col_dct_quant_idct(_vec8(a0[3], a1[3], a2[3], a3[3], a4[3], a5[3], a6[3], a7[3]), q_table, 3)
  c4 = _col_dct_quant_idct(_vec8(a0[4], a1[4], a2[4], a3[4], a4[4], a5[4], a6[4], a7[4]), q_table, 4)
  c5 = _col_dct_quant_idct(_vec8(a0[5], a1[5], a2[5], a3[5], a4[5], a5[5], a6[5], a7[5]), q_table, 5)
  c6 = _col_dct_quant_idct(_vec8(a0[6], a1[6], a2[6], a3[6], a4[6], a5[6], a6[6], a7[6]), q_table, 6)
  c7 = _col_dct_quant_idct(_vec8(a0[7], a1[7], a2[7], a3[7], a4[7], a5[7], a6[7], a7[7]), q_table, 7)
  o0 = _idct1d_8(_vec8(c0[0], c1[0], c2[0], c3[0], c4[0], c5[0], c6[0], c7[0]))
  o1 = _idct1d_8(_vec8(c0[1], c1[1], c2[1], c3[1], c4[1], c5[1], c6[1], c7[1]))
  o2 = _idct1d_8(_vec8(c0[2], c1[2], c2[2], c3[2], c4[2], c5[2], c6[2], c7[2]))
  o3 = _idct1d_8(_vec8(c0[3], c1[3], c2[3], c3[3], c4[3], c5[3], c6[3], c7[3]))
  o4 = _idct1d_8(_vec8(c0[4], c1[4], c2[4], c3[4], c4[4], c5[4], c6[4], c7[4]))
  o5 = _idct1d_8(_vec8(c0[5], c1[5], c2[5], c3[5], c4[5], c5[5], c6[5], c7[5]))
  o6 = _idct1d_8(_vec8(c0[6], c1[6], c2[6], c3[6], c4[6], c5[6], c6[6], c7[6]))
  o7 = _idct1d_8(_vec8(c0[7], c1[7], c2[7], c3[7], c4[7], c5[7], c6[7], c7[7]))
  return o0, o1, o2, o3, o4, o5, o6, o7


@wp.func(inline=True)
def _rgb255_to_ycbcr(r: float, g: float, b: float) -> wp.vec3:
  """BT.601 level-shifted `(Y - 128, Cb, Cr)` from 8-bit-scaled sRGB `[0, 255]`."""
  return wp.vec3(
    0.299 * r + 0.587 * g + 0.114 * b - 128.0,
    -0.168736 * r - 0.331264 * g + 0.5 * b,
    0.5 * r - 0.418688 * g - 0.081312 * b,
  )


@wp.func(inline=True)
def _ycbcr_to_srgb01(ycbcr: wp.vec3) -> wp.vec3:
  """Clamped sRGB `[0, 1]` from level-shifted BT.601 `(Y - 128, Cb, Cr)`."""
  yy = ycbcr[0] + 128.0
  cb = ycbcr[1]
  cr = ycbcr[2]
  return wp.vec3(
    wp.clamp((yy + 1.402 * cr) / 255.0, 0.0, 1.0),
    wp.clamp((yy - 0.344136 * cb - 0.714136 * cr) / 255.0, 0.0, 1.0),
    wp.clamp((yy + 1.772 * cb) / 255.0, 0.0, 1.0),
  )


@wp.func
def _load_row_flat(
  buf: wp.array2d[wp.vec3],
  w: int,
  base: int,
  width: int,
  height: int,
  by: int,
  bx: int,
  dy: int,
  ch: int,
) -> _vec8:
  """Loads one 8-pixel row of channel `ch` from flat `buf` with edge clamping."""
  py = wp.min(by + dy, height - 1)
  row_adr = base + py * width
  x0 = wp.min(bx, width - 1)
  x1 = wp.min(bx + 1, width - 1)
  x2 = wp.min(bx + 2, width - 1)
  x3 = wp.min(bx + 3, width - 1)
  x4 = wp.min(bx + 4, width - 1)
  x5 = wp.min(bx + 5, width - 1)
  x6 = wp.min(bx + 6, width - 1)
  x7 = wp.min(bx + 7, width - 1)
  return _vec8(
    _get_ch(buf[w, row_adr + x0], ch),
    _get_ch(buf[w, row_adr + x1], ch),
    _get_ch(buf[w, row_adr + x2], ch),
    _get_ch(buf[w, row_adr + x3], ch),
    _get_ch(buf[w, row_adr + x4], ch),
    _get_ch(buf[w, row_adr + x5], ch),
    _get_ch(buf[w, row_adr + x6], ch),
    _get_ch(buf[w, row_adr + x7], ch),
  )


@wp.func
def _store_row_flat(
  buf: wp.array2d[wp.vec3],
  w: int,
  base: int,
  width: int,
  height: int,
  by: int,
  bx: int,
  dy: int,
  ch: int,
  row: _vec8,
) -> None:
  """Stores one 8-pixel row of channel `ch` into flat `buf` within `[0, width) x [0, height)`."""
  py = by + dy
  if py >= height:
    return
  row_adr = base + py * width
  if bx < width:
    buf[w, row_adr + bx] = _set_ch(buf[w, row_adr + bx], ch, row[0])
  if bx + 1 < width:
    buf[w, row_adr + bx + 1] = _set_ch(buf[w, row_adr + bx + 1], ch, row[1])
  if bx + 2 < width:
    buf[w, row_adr + bx + 2] = _set_ch(buf[w, row_adr + bx + 2], ch, row[2])
  if bx + 3 < width:
    buf[w, row_adr + bx + 3] = _set_ch(buf[w, row_adr + bx + 3], ch, row[3])
  if bx + 4 < width:
    buf[w, row_adr + bx + 4] = _set_ch(buf[w, row_adr + bx + 4], ch, row[4])
  if bx + 5 < width:
    buf[w, row_adr + bx + 5] = _set_ch(buf[w, row_adr + bx + 5], ch, row[5])
  if bx + 6 < width:
    buf[w, row_adr + bx + 6] = _set_ch(buf[w, row_adr + bx + 6], ch, row[6])
  if bx + 7 < width:
    buf[w, row_adr + bx + 7] = _set_ch(buf[w, row_adr + bx + 7], ch, row[7])


@wp.kernel
def jpeg_8x8_flat(
  # In:
  cams: Cameras,
  cam: int,
  q_luma: wp.array1d[float],
  q_chroma: wp.array1d[float],
  srgb8: wp.array1d[float],
  # Out:
  ycbcr: wp.array2d[wp.vec3],
  out: OutputArrays,
):
  """Batched 8x8 block DCT JPEG compression in place on camera `cam` of `out` using scratch
  `ycbcr` (1 channel at a time in 8-element registers; `cam < 0` batches `-cam` uniform cams)."""
  uc, block_id = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
  else:
    unit = uc
    c = cam
  w = camera.launch_world(cams, unit)
  lens = cams.lens[c]
  if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_RGB)) == 0:
    return
  width = cams.camera_res[c][0]
  height = cams.camera_res[c][1]
  npix = width * height
  base = lens.adr
  bx_count = (width + 7) // 8
  bx = (block_id % bx_count) * 8
  by = (block_id // bx_count) * 8
  # Runtime bounds prevent Warp from unrolling the 8x8 pixel and 3-channel loops.
  n_y = wp.min(8, height - by)
  n_x = wp.min(8, width - bx)
  for dy in range(n_y):
    py = by + dy
    for dx in range(n_x):
      px = bx + dx
      adr = base + py * width + px
      lin = decode_display(out, srgb8, w, adr, base, npix)
      r = srgb_encode(wp.clamp(lin[0], 0.0, 1.0)) * 255.0
      g = srgb_encode(wp.clamp(lin[1], 0.0, 1.0)) * 255.0
      b = srgb_encode(wp.clamp(lin[2], 0.0, 1.0)) * 255.0
      ycbcr[w, adr] = _rgb255_to_ycbcr(r, g, b)
  n_ch = int(3)
  for ch in range(n_ch):
    r0 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 0, ch)
    r1 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 1, ch)
    r2 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 2, ch)
    r3 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 3, ch)
    r4 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 4, ch)
    r5 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 5, ch)
    r6 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 6, ch)
    r7 = _load_row_flat(ycbcr, w, base, width, height, by, bx, 7, ch)
    if ch == 0:
      o0, o1, o2, o3, o4, o5, o6, o7 = _dct_quant_idct_rows(r0, r1, r2, r3, r4, r5, r6, r7, q_luma)
    else:
      o0, o1, o2, o3, o4, o5, o6, o7 = _dct_quant_idct_rows(r0, r1, r2, r3, r4, r5, r6, r7, q_chroma)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 0, ch, o0)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 1, ch, o1)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 2, ch, o2)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 3, ch, o3)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 4, ch, o4)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 5, ch, o5)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 6, ch, o6)
    _store_row_flat(ycbcr, w, base, width, height, by, bx, 7, ch, o7)
  for dy in range(n_y):
    py = by + dy
    for dx in range(n_x):
      px = bx + dx
      adr = base + py * width + px
      srgb = _ycbcr_to_srgb01(ycbcr[w, adr])
      lin_rgb = wp.vec3(srgb_decode(srgb[0]), srgb_decode(srgb[1]), srgb_decode(srgb[2]))
      alpha = read_alpha(out, w, adr)
      write_display(out, w, adr, base, npix, lin_rgb, alpha)
