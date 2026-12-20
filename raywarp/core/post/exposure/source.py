"""Where the deferred display reads a frame's scene-linear HDR image (`Source`): the "hdr" output
(float32, float16 or float16 of sqrt(radiance); unexposed: times the world's and the camera's
exposure). `fetch` reads one pixel's manually exposed color; `sample` a bilinear sample (clamped
to its own image), dispatching at runtime on `Source.kind`."""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.kernels.abi.tables import exposure_at

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# `Source` kinds: the hdr output, float32 / float16 / float16 of sqrt(radiance) (the internal
# image: `FloatOutput.sqrt`), or TAA/TSR double-buffered R11G11B10F sqrt(HDR) history (`uint32`,
# 4 B/px, zero write-back copy).
HDR: Final = 0
HDR16: Final = 1
HDR_SQRT16: Final = 2
HDR_TAA_SQRT16: Final = 3


@wp.func_native(
  """
  float c0 = (c[0] > 0.0f) ? ((c[0] < 4.2281205e9f) ? sqrtf(c[0]) : 65024.0f) : 0.0f;
  float c1 = (c[1] > 0.0f) ? ((c[1] < 4.2281205e9f) ? sqrtf(c[1]) : 65024.0f) : 0.0f;
  float c2 = (c[2] > 0.0f) ? ((c[2] < 4.1617981e9f) ? sqrtf(c[2]) : 64512.0f) : 0.0f;
  union { float f; unsigned int u; } fu;
  unsigned int r, g, b;

  // R: unsigned 11-bit float (5-bit exp, 6-bit mantissa, max 65024.0)
  if (!(c0 > 0.0f)) {
    r = 0u;
  } else {
    fu.f = c0;
    int e = (int)((fu.u >> 23) & 0xFFu) - 112;
    unsigned int m = fu.u & 0x7FFFFFu;
    if (e <= 0) {
      r = (unsigned int)(c0 * 1048576.0f + 0.5f);
    } else {
      unsigned int mr = m + (1u << 16);
      if (mr >= (1u << 23)) { mr = 0u; e += 1; }
      r = (e >= 31) ? 0x7BFu : (((unsigned int)e << 6) | (mr >> 17));
    }
  }

  // G: unsigned 11-bit float (5-bit exp, 6-bit mantissa, max 65024.0)
  if (!(c1 > 0.0f)) {
    g = 0u;
  } else {
    fu.f = c1;
    int e = (int)((fu.u >> 23) & 0xFFu) - 112;
    unsigned int m = fu.u & 0x7FFFFFu;
    if (e <= 0) {
      g = (unsigned int)(c1 * 1048576.0f + 0.5f);
    } else {
      unsigned int mr = m + (1u << 16);
      if (mr >= (1u << 23)) { mr = 0u; e += 1; }
      g = (e >= 31) ? 0x7BFu : (((unsigned int)e << 6) | (mr >> 17));
    }
  }

  // B: unsigned 10-bit float (5-bit exp, 5-bit mantissa, max 64512.0)
  if (!(c2 > 0.0f)) {
    b = 0u;
  } else {
    fu.f = c2;
    int e = (int)((fu.u >> 23) & 0xFFu) - 112;
    unsigned int m = fu.u & 0x7FFFFFu;
    if (e <= 0) {
      b = (unsigned int)(c2 * 524288.0f + 0.5f);
    } else {
      unsigned int mr = m + (1u << 17);
      if (mr >= (1u << 23)) { mr = 0u; e += 1; }
      b = (e >= 31) ? 0x3DFu : (((unsigned int)e << 5) | (mr >> 18));
    }
  }

  return (wp::uint32)(r | (g << 11) | (b << 22));
  """
)
def pack_r11g11b10f_sqrt(c: wp.vec3) -> wp.uint32:
  """Sanitizes and packs non-negative linear HDR as `sqrt(c)` in unsigned `R11G11B10F` (`uint32`,
  4 B/px; covers `[3.6e-12, 4.16e9]` nits with 0 NaN/Inf and ~60 dB sRGB parity)."""
  ...


@wp.func_native(
  """
  unsigned int p = (unsigned int)packed;
  union { float f; unsigned int u; } fu;
  float r, g, b;

  unsigned int cr = p & 0x7FFu;
  unsigned int er = cr >> 6;
  unsigned int mr = cr & 0x3Fu;
  if (er == 0u) {
    r = (float)mr * (1.0f / 1048576.0f);
  } else {
    fu.u = ((er + 112u) << 23) | (mr << 17);
    r = fu.f;
  }

  unsigned int cg = (p >> 11) & 0x7FFu;
  unsigned int eg = cg >> 6;
  unsigned int mg = cg & 0x3Fu;
  if (eg == 0u) {
    g = (float)mg * (1.0f / 1048576.0f);
  } else {
    fu.u = ((eg + 112u) << 23) | (mg << 17);
    g = fu.f;
  }

  unsigned int cb = (p >> 22) & 0x3FFu;
  unsigned int eb = cb >> 5;
  unsigned int mb = cb & 0x1Fu;
  if (eb == 0u) {
    b = (float)mb * (1.0f / 524288.0f);
  } else {
    fu.u = ((eb + 112u) << 23) | (mb << 18);
    b = fu.f;
  }

  return wp::vec3(r * r, g * g, b * b);
  """
)
def unpack_r11g11b10f_sqrt(packed: wp.uint32) -> wp.vec3:
  """Decodes unsigned `R11G11B10F` `sqrt(HDR)` (`uint32`, 4 B/px) back to linear HDR `vec3`."""
  ...


@wp.struct
class Source:
  """A frame's HDR image as the deferred display reads it (unused arrays: placeholders).

  Attributes:
    hdr, hdr16: the "hdr" output (unexposed radiance), float32 / float16 (or float16 of its
      square root: `HDR_SQRT16`).
    taa_history, taa_frame: TAA/TSR double-buffered `R11G11B10F` `sqrt(HDR)` history
      `(nworld, 2, npix)` (`uint32`, 4 B/px) and per-world frame counter `(nworld,)` when
      `kind == HDR_TAA_SQRT16` (skips `taa_write_back`).
    exposure: (1 or nworld,) the worlds' exposure; lens: the cameras (their exposure, address).
    worlds: the world of each launch unit (`Renderer.render(active=...)`'s list, -1 a hole;
      empty: unit u is world u). The passes over a frame's images launch one unit per entry, so
      the worlds not listed launch nothing.
    world_skip: (1 or nworld,) bool mask of skipped worlds (whose outputs & state stay untouched).
    kind: `HDR`, `HDR16`, `HDR_SQRT16`, or `HDR_TAA_SQRT16` selecting which buffer/encoding `fetch`
      reads.
  """

  hdr: wp.array2d[wp.vec3]
  hdr16: wp.array2d[wp.vec3h]
  taa_history: wp.array3d[wp.uint32]
  taa_frame: wp.array1d[int]
  exposure: wp.array1d[float]
  lens: wp.array1d[Lens]
  worlds: wp.array1d[int]
  world_skip: wp.array1d[bool]
  kind: int


@wp.func
def manual_exposure(
  # In:
  src: Source,
  w: int,
  cam: int,
) -> float:
  """The exposure the source's colors carry: the world's times the camera's."""
  return exposure_at(src.exposure, w) * src.lens[cam].exposure


@wp.func
def unit_world(
  # In:
  src: Source,
  unit: int,
) -> int:
  """The world of launch unit `unit` (-1: a hole of the active list, nothing to do)."""
  if src.worlds.shape[0] == 0:
    return unit
  return src.worlds[unit]


@wp.func(inline=True)
def is_skipped(
  # In:
  src: Source,
  w: int,
) -> bool:
  """Whether world `w` is skipped (`src.world_skip` empty: False)."""
  if src.world_skip.shape[0] == 0:
    return False
  return src.world_skip[w % src.world_skip.shape[0]]


@wp.func
def fetch_raw(
  # In:
  src: Source,
  w: int,
  cam: int,
  i: int,
) -> wp.vec3:
  """Pixel i (within its camera image) of world w, unexposed scene-linear radiance."""
  adr = src.lens[cam].adr + i
  if src.kind == wp.static(HDR16):
    return wp.vec3(src.hdr16[w, adr])
  if src.kind == wp.static(HDR_SQRT16):
    r = wp.vec3(src.hdr16[w, adr])
    return wp.cw_mul(r, r)
  if src.kind == wp.static(HDR_TAA_SQRT16):
    return unpack_r11g11b10f_sqrt(src.taa_history[w, src.taa_frame[w] % 2, adr])
  return src.hdr[w, adr]


@wp.func
def fetch(
  # In:
  src: Source,
  w: int,
  cam: int,
  i: int,
) -> wp.vec3:
  """Pixel i (within its camera image) of world w, exposed."""
  return fetch_raw(src, w, cam, i) * manual_exposure(src, w, cam)


@wp.func
def sample(
  # In:
  src: Source,
  w: int,
  cam: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec3:
  """The bilinear exposed color at pixel position p (pixel centres at integer + 0.5), clamped to
  the image's own border."""
  x = wp.clamp(p[0] - 0.5, 0.0, float(width - 1))
  y = wp.clamp(p[1] - 0.5, 0.0, float(height - 1))
  x0 = wp.min(int(x), width - 1)
  y0 = wp.min(int(y), height - 1)
  x1 = wp.min(x0 + 1, width - 1)
  y1 = wp.min(y0 + 1, height - 1)
  fx = x - float(x0)
  fy = y - float(y0)
  a = fetch(src, w, cam, y0 * width + x0) * (1.0 - fx) + fetch(src, w, cam, y0 * width + x1) * fx
  b = fetch(src, w, cam, y1 * width + x0) * (1.0 - fx) + fetch(src, w, cam, y1 * width + x1) * fx
  return a * (1.0 - fy) + b * fy
