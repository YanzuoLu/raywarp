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
# image: `FloatOutput.sqrt`), or TAA double-buffered sqrt-FP16 history (zero write-back copy).
HDR: Final = 0
HDR16: Final = 1
HDR_SQRT16: Final = 2
HDR_TAA_SQRT16: Final = 3


@wp.struct
class Source:
  """A frame's HDR image as the deferred display reads it (unused arrays: placeholders).

  Attributes:
    hdr, hdr16: the "hdr" output (unexposed radiance), float32 / float16 (or float16 of its
      square root: `HDR_SQRT16`).
    taa_history, taa_frame: TAA double-buffered sqrt-FP16 history `(nworld, 2, npix)` and
      per-world frame counter `(nworld,)` when `kind == HDR_TAA_SQRT16` (skips `taa_write_back`).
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
  taa_history: wp.array3d[wp.vec4h]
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
    h4 = src.taa_history[w, src.taa_frame[w] % 2, adr]
    r = wp.vec3(float(h4[0]), float(h4[1]), float(h4[2]))
    return wp.cw_mul(r, r)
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
