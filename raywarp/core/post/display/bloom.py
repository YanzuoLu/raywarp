"""Lean, CUDA-graph-capturable HDR bloom pass (`settings.Post.bloom_*`).

Operates on scene-linear HDR buffers before tone mapping via a multi-scale tent mip pyramid
(Jimenez 2014):

1. Soft-knee brightness threshold + 2x2 half-resolution extract with Karis-average firefly
   suppression (prevents isolated 1-spp specular fireflies from exploding into wide halos while
   preserving exact energy on smooth highlights).
2. Progressive 3x3 tent downsample chain (`[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16`) down to `max_levels`
   (or until `min(w, h) <= 2`).
3. Progressive 3x3 tent additive upsample back to mip 0, normalized by `1 / levels` so bloom
   intensity is independent of resolution and mip depth.
4. Additive bilinear composite onto the exposed linear HDR color before tone mapping (either
   inside `deferred_display` without mutating the `"hdr"` output buffer, or in-place via
   `apply` / `apply_flat`).

Zero overhead when `strength == 0.0` (early return, zero launches). Every mip buffer is allocated
at construction so `extract_source` / `apply` / `apply_flat` contain only fixed-shape device
launches (CUDA-graph capturable, no host readback).
"""

from __future__ import annotations

from typing import Final, final

import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.pipeline.platform.device import device_caps, launch_bands
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.post.exposure.source import Source
from raywarp.core.post.grading import color

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4})

# Default maximum mip pyramid depth (5 levels covers 32x-wide halos on 512px images).
DEFAULT_LEVELS: Final = 5
# Minimum mip dimension [px] below which downsampling stops.
_MIN_SIDE: Final = 2
# Fewest image rows per CPU band for bloom kernels (`device.launch_bands`; single launch on GPU).
_BLOOM_ROW_BAND: Final = 8
_BLOOM_BANDS_PER_CORE: Final = 2
# K007 fused bottom-mip turnaround (downsample L-2 -> L-1 + upsample-add L-1 -> L-2 in 1 block/row).
_TURNAROUND_BLOCK: Final = 256
_TURNAROUND_MAX_PIXELS: Final = 16384


@wp.func_native("""
#ifdef __CUDA_ARCH__
__syncthreads();
#endif
""")
def _block_sync() -> None:
  """Block barrier for CUDA fused bottom-mip turnaround (no-op on CPU)."""
  ...


@wp.func
def soft_threshold(
  # In:
  c: wp.vec3,
  threshold: float,
  knee: float,
) -> wp.vec3:
  """Quadratic soft-knee HDR bloom extraction: C1 continuous, zero below
  `threshold * (1 - knee)`, linear slope 1 above `threshold * (1 + knee)`."""
  rgb = color.sanitize_hdr(c)
  br = wp.max(rgb[0], wp.max(rgb[1], rgb[2]))
  if br <= 0.0:
    return wp.vec3(0.0)
  k = threshold * wp.max(knee, 0.0)
  if k > 0.0:
    soft = wp.clamp(br - threshold + k, 0.0, 2.0 * k)
    soft = (soft * soft) / (4.0 * k + 1.0e-5)
    contrib = wp.max(soft, br - threshold) / wp.max(br, 1.0e-5)
  else:
    contrib = wp.max(br - threshold, 0.0) / wp.max(br, 1.0e-5)
  return rgb * contrib


@wp.func(inline=True)
def _karis_weight(
  # In:
  c: wp.vec3,
) -> float:
  """Inverse-luminance Karis weight `1 / (1 + Y)` for firefly-safe first downsample."""
  return 1.0 / (1.0 + wp.max(color.luminance(c), 0.0))


@wp.func(inline=True)
def _pack_bloom(c: wp.vec3) -> wp.vec4h:
  """Packs non-negative HDR bloom color into 64-bit aligned FP16 `vec4h` (clamped to FP16 max)."""
  lim = wp.static(65000.0)
  return wp.vec4h(
    wp.float16(wp.clamp(c[0], 0.0, lim)),
    wp.float16(wp.clamp(c[1], 0.0, lim)),
    wp.float16(wp.clamp(c[2], 0.0, lim)),
    wp.float16(0.0),
  )


@wp.func(inline=True)
def _unpack_bloom(v: wp.vec4h) -> wp.vec3:
  """Unpacks 64-bit aligned FP16 `vec4h` bloom texel to FP32 `vec3`."""
  return wp.vec3(float(v[0]), float(v[1]), float(v[2]))


@wp.func
def sample_bilinear(
  # In:
  src: wp.array3d[wp.vec4h],
  world: int,
  u: float,
  v: float,
) -> wp.vec3:
  """Clamped bilinear fetch at pixel-center coordinates `(u, v)` (`x + 0.5`, `y + 0.5`)."""
  h = src.shape[1]
  w = src.shape[2]
  fx = wp.clamp(u - 0.5, 0.0, float(w - 1))
  fy = wp.clamp(v - 0.5, 0.0, float(h - 1))
  x0 = int(wp.floor(fx))
  y0 = int(wp.floor(fy))
  x1 = wp.min(x0 + 1, w - 1)
  y1 = wp.min(y0 + 1, h - 1)
  tx = fx - float(x0)
  ty = fy - float(y0)
  c00 = _unpack_bloom(src[world, y0, x0])
  c10 = _unpack_bloom(src[world, y0, x1])
  c01 = _unpack_bloom(src[world, y1, x0])
  c11 = _unpack_bloom(src[world, y1, x1])
  top = c00 + (c10 - c00) * tx
  bot = c01 + (c11 - c01) * tx
  return top + (bot - top) * ty


@wp.func
def _sample_bilinear_flat(
  # In:
  src: wp.array2d[wp.vec3],
  world: int,
  adr: int,
  w: int,
  h: int,
  u: float,
  v: float,
) -> wp.vec3:
  """Clamped bilinear fetch from flat 2D buffer `(nworld, stride)` at `(u, v)`."""
  fx = wp.clamp(u - 0.5, 0.0, float(w - 1))
  fy = wp.clamp(v - 0.5, 0.0, float(h - 1))
  x0 = int(wp.floor(fx))
  y0 = int(wp.floor(fy))
  x1 = wp.min(x0 + 1, w - 1)
  y1 = wp.min(y0 + 1, h - 1)
  tx = fx - float(x0)
  ty = fy - float(y0)
  c00 = src[world, adr + y0 * w + x0]
  c10 = src[world, adr + y0 * w + x1]
  c01 = src[world, adr + y1 * w + x0]
  c11 = src[world, adr + y1 * w + x1]
  top = c00 + (c10 - c00) * tx
  bot = c01 + (c11 - c01) * tx
  return top + (bot - top) * ty


@wp.func
def _tent3x3(
  # In:
  src: wp.array3d[wp.vec4h],
  world: int,
  u: float,
  v: float,
  step_x: float,
  step_y: float,
) -> wp.vec3:
  """Energy-normalized 3x3 tent filter `[1, 2, 1; 2, 4, 2; 1, 2, 1] / 16` around `(u, v)`.

  When `step_x == step_y == 1.0` (every downsample pass and default upsample), evaluates the exact
  separable 4x4 direct integer-texel footprint (16 aligned 64-bit loads vs 36 bilinear loads =
  2.25x less memory traffic, bit-exact symmetry and energy conservation).
  """
  if wp.abs(step_x - 1.0) < 1.0e-5 and wp.abs(step_y - 1.0) < 1.0e-5:
    sh = src.shape[1]
    sw = src.shape[2]
    fx = u - 0.5
    fy = v - 0.5
    x0 = int(wp.floor(fx))
    y0 = int(wp.floor(fy))
    tx = fx - float(x0)
    ty = fy - float(y0)
    xm1 = wp.clamp(x0 - 1, 0, sw - 1)
    x0c = wp.clamp(x0, 0, sw - 1)
    xp1 = wp.clamp(x0 + 1, 0, sw - 1)
    xp2 = wp.clamp(x0 + 2, 0, sw - 1)
    ym1 = wp.clamp(y0 - 1, 0, sh - 1)
    y0c = wp.clamp(y0, 0, sh - 1)
    yp1 = wp.clamp(y0 + 1, 0, sh - 1)
    yp2 = wp.clamp(y0 + 2, 0, sh - 1)
    wx0 = 0.25 * (1.0 - tx)
    wx1 = 0.5 - 0.25 * tx
    wx2 = 0.25 + 0.25 * tx
    wx3 = 0.25 * tx
    wy0 = 0.25 * (1.0 - ty)
    wy1 = 0.5 - 0.25 * ty
    wy2 = 0.25 + 0.25 * ty
    wy3 = 0.25 * ty
    r0 = (
      _unpack_bloom(src[world, ym1, xm1]) * wx0
      + _unpack_bloom(src[world, ym1, x0c]) * wx1
      + _unpack_bloom(src[world, ym1, xp1]) * wx2
      + _unpack_bloom(src[world, ym1, xp2]) * wx3
    )
    r1 = (
      _unpack_bloom(src[world, y0c, xm1]) * wx0
      + _unpack_bloom(src[world, y0c, x0c]) * wx1
      + _unpack_bloom(src[world, y0c, xp1]) * wx2
      + _unpack_bloom(src[world, y0c, xp2]) * wx3
    )
    r2 = (
      _unpack_bloom(src[world, yp1, xm1]) * wx0
      + _unpack_bloom(src[world, yp1, x0c]) * wx1
      + _unpack_bloom(src[world, yp1, xp1]) * wx2
      + _unpack_bloom(src[world, yp1, xp2]) * wx3
    )
    r3 = (
      _unpack_bloom(src[world, yp2, xm1]) * wx0
      + _unpack_bloom(src[world, yp2, x0c]) * wx1
      + _unpack_bloom(src[world, yp2, xp1]) * wx2
      + _unpack_bloom(src[world, yp2, xp2]) * wx3
    )
    return r0 * wy0 + r1 * wy1 + r2 * wy2 + r3 * wy3
  a = sample_bilinear(src, world, u - step_x, v - step_y)
  b = sample_bilinear(src, world, u, v - step_y)
  c = sample_bilinear(src, world, u + step_x, v - step_y)
  d = sample_bilinear(src, world, u - step_x, v)
  e = sample_bilinear(src, world, u, v)
  f = sample_bilinear(src, world, u + step_x, v)
  g = sample_bilinear(src, world, u - step_x, v + step_y)
  h = sample_bilinear(src, world, u, v + step_y)
  i = sample_bilinear(src, world, u + step_x, v + step_y)
  return (a + c + g + i + (b + d + f + h) * 2.0 + e * 4.0) * wp.static(1.0 / 16.0)


@wp.func(inline=True)
def _combine_quad(
  # In:
  c0: wp.vec3,
  c1: wp.vec3,
  c2: wp.vec3,
  c3: wp.vec3,
  karis: int,
) -> wp.vec3:
  """Averages 4 thresholded samples, optionally weighted by inverse luminance (Karis average)."""
  if karis != 0:
    w0 = _karis_weight(c0)
    w1 = _karis_weight(c1)
    w2 = _karis_weight(c2)
    w3 = _karis_weight(c3)
    return (c0 * w0 + c1 * w1 + c2 * w2 + c3 * w3) / wp.max(w0 + w1 + w2 + w3, 1.0e-6)
  return (c0 + c1 + c2 + c3) * 0.25


@wp.kernel
def _extract_flat(
  # In:
  src: wp.array2d[wp.vec3],
  adr: int,
  src_w: int,
  src_h: int,
  threshold: float,
  knee: float,
  karis: int,
  first_row: int,
  # Out:
  dst: wp.array3d[wp.vec4h],
) -> None:
  """Half-resolution soft-knee extract from flat 2D linear HDR `(nworld, stride)` at `adr`."""
  world, ry, x = wp.tid()
  y = first_row + ry
  sx = float(src_w) / float(dst.shape[2])
  sy = float(src_h) / float(dst.shape[1])
  u = (float(x) + 0.5) * sx
  v = (float(y) + 0.5) * sy
  dx = 0.25 * sx
  dy = 0.25 * sy
  c0 = soft_threshold(_sample_bilinear_flat(src, world, adr, src_w, src_h, u - dx, v - dy), threshold, knee)
  c1 = soft_threshold(_sample_bilinear_flat(src, world, adr, src_w, src_h, u + dx, v - dy), threshold, knee)
  c2 = soft_threshold(_sample_bilinear_flat(src, world, adr, src_w, src_h, u - dx, v + dy), threshold, knee)
  c3 = soft_threshold(_sample_bilinear_flat(src, world, adr, src_w, src_h, u + dx, v + dy), threshold, knee)
  dst[world, y, x] = _pack_bloom(_combine_quad(c0, c1, c2, c3, karis))


@wp.kernel
def extract_source(
  # In:
  src: Source,
  scale: wp.array2d[float],
  cam: int,
  src_w: int,
  src_h: int,
  threshold: float,
  knee: float,
  karis: int,
  first_row: int,
  # Out:
  dst: wp.array3d[wp.vec4h],
) -> None:
  """Half-resolution soft-knee extract from an exposed `Source` (`HDR`, `HDR16`, `HDR_SQRT16`,
  `HDR_TAA_SQRT16`), honoring `Source.worlds` and `WANT_RGB`. Pass `cam = -ncam` to batch `ncam`
  uniform-resolution cameras over `(nunit * ncam, rows, cols)` writing slice `world * ncam + c`."""
  uc, ry, x = wp.tid()
  y = first_row + ry
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
  else:
    unit = uc
    c = cam
  world = exposure_source.unit_world(src, unit)
  if world < 0 or exposure_source.is_skipped(src, world) or (src.lens[c].wants & wp.static(WANT_RGB)) == 0:
    return
  row = world * (-cam) + c if cam < 0 else world
  s = scale[world, c]
  dst_w = dst.shape[2]
  dst_h = dst.shape[1]
  if src_w == 2 * dst_w and src_h == 2 * dst_h:
    x0 = 2 * x
    row0 = (2 * y) * src_w
    row1 = row0 + src_w
    c0 = soft_threshold(exposure_source.fetch(src, world, c, row0 + x0) * s, threshold, knee)
    c1 = soft_threshold(exposure_source.fetch(src, world, c, row0 + x0 + 1) * s, threshold, knee)
    c2 = soft_threshold(exposure_source.fetch(src, world, c, row1 + x0) * s, threshold, knee)
    c3 = soft_threshold(exposure_source.fetch(src, world, c, row1 + x0 + 1) * s, threshold, knee)
  else:
    sx = float(src_w) / float(dst_w)
    sy = float(src_h) / float(dst_h)
    u = (float(x) + 0.5) * sx
    v = (float(y) + 0.5) * sy
    dx = 0.25 * sx
    dy = 0.25 * sy
    c0 = soft_threshold(exposure_source.sample(src, world, c, src_w, src_h, wp.vec2(u - dx, v - dy)) * s, threshold, knee)
    c1 = soft_threshold(exposure_source.sample(src, world, c, src_w, src_h, wp.vec2(u + dx, v - dy)) * s, threshold, knee)
    c2 = soft_threshold(exposure_source.sample(src, world, c, src_w, src_h, wp.vec2(u - dx, v + dy)) * s, threshold, knee)
    c3 = soft_threshold(exposure_source.sample(src, world, c, src_w, src_h, wp.vec2(u + dx, v + dy)) * s, threshold, knee)
  dst[row, y, x] = _pack_bloom(_combine_quad(c0, c1, c2, c3, karis))


@wp.kernel
def _downsample(
  # In:
  src: wp.array3d[wp.vec4h],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  lens: wp.array1d[Lens],
  cam: int,
  first_row: int,
  # Out:
  dst: wp.array3d[wp.vec4h],
) -> None:
  """3x3 tent downsample from `src` to half-resolution `dst`. Pass `cam <= -2` to batch `-cam`
  uniform-resolution cameras over `(nunit * ncam, rows, cols)` (`cam == -1`: single-cam)."""
  uc, ry, x = wp.tid()
  y = first_row + ry
  if cam <= -2:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    world = _unit_world(worlds, unit)
    if (
      world < 0
      or (world_skip.shape[0] > 0 and world_skip[world % world_skip.shape[0]])
      or (lens[c].wants & wp.static(WANT_RGB)) == 0
    ):
      return
    row = world * ncam + c
  else:
    world = _unit_world(worlds, uc)
    if (
      world < 0
      or (world_skip.shape[0] > 0 and world_skip[world % world_skip.shape[0]])
      or (cam >= 0 and (lens[cam].wants & wp.static(WANT_RGB)) == 0)
    ):
      return
    row = world
  sx = float(src.shape[2]) / float(dst.shape[2])
  sy = float(src.shape[1]) / float(dst.shape[1])
  u = (float(x) + 0.5) * sx
  v = (float(y) + 0.5) * sy
  dst[row, y, x] = _pack_bloom(_tent3x3(src, row, u, v, 1.0, 1.0))


@wp.kernel
def _upsample_add(
  # In:
  low: wp.array3d[wp.vec4h],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  lens: wp.array1d[Lens],
  cam: int,
  radius: float,
  first_row: int,
  # Out:
  high: wp.array3d[wp.vec4h],
) -> None:
  """Progressive 3x3 tent upsample of `low`, added into `high` (`cam <= -2` batches `-cam` cams)."""
  uc, ry, x = wp.tid()
  y = first_row + ry
  if cam <= -2:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    world = _unit_world(worlds, unit)
    if (
      world < 0
      or (world_skip.shape[0] > 0 and world_skip[world % world_skip.shape[0]])
      or (lens[c].wants & wp.static(WANT_RGB)) == 0
    ):
      return
    row = world * ncam + c
  else:
    world = _unit_world(worlds, uc)
    if (
      world < 0
      or (world_skip.shape[0] > 0 and world_skip[world % world_skip.shape[0]])
      or (cam >= 0 and (lens[cam].wants & wp.static(WANT_RGB)) == 0)
    ):
      return
    row = world
  u = (float(x) + 0.5) * float(low.shape[2]) / float(high.shape[2])
  v = (float(y) + 0.5) * float(low.shape[1]) / float(high.shape[1])
  high[row, y, x] = _pack_bloom(_unpack_bloom(high[row, y, x]) + _tent3x3(low, row, u, v, radius, radius))


@wp.kernel
def _bottom_turnaround(
  # In:
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  lens: wp.array1d[Lens],
  cam: int,
  radius: float,
  # In/Out:
  mip_hi: wp.array3d[wp.vec4h],
  mip_lo: wp.array3d[wp.vec4h],
) -> None:
  """K007 fused bottom-mip turnaround: downsamples `mip_hi -> mip_lo` and upsample-adds
  `mip_lo -> mip_hi` within one 256-thread block per `(world, cam)` slice (eliminates 1 launch
  and keeps `mip_lo` hot in L1/L2)."""
  uc, tid = wp.tid()
  bdim = wp.static(_TURNAROUND_BLOCK)
  if cam <= -2:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    world = _unit_world(worlds, unit)
    if (
      world < 0
      or (world_skip.shape[0] > 0 and world_skip[world % world_skip.shape[0]])
      or (lens[c].wants & wp.static(WANT_RGB)) == 0
    ):
      return
    row = world * ncam + c
  else:
    world = _unit_world(worlds, uc)
    if (
      world < 0
      or (world_skip.shape[0] > 0 and world_skip[world % world_skip.shape[0]])
      or (cam >= 0 and (lens[cam].wants & wp.static(WANT_RGB)) == 0)
    ):
      return
    row = world

  lo_h = mip_lo.shape[1]
  lo_w = mip_lo.shape[2]
  hi_h = mip_hi.shape[1]
  hi_w = mip_hi.shape[2]
  n_lo = lo_h * lo_w
  sx = float(hi_w) / float(lo_w)
  sy = float(hi_h) / float(lo_h)
  i = tid
  while i < n_lo:
    y = i // lo_w
    x = i - y * lo_w
    u = (float(x) + 0.5) * sx
    v = (float(y) + 0.5) * sy
    mip_lo[row, y, x] = _pack_bloom(_tent3x3(mip_hi, row, u, v, 1.0, 1.0))
    i = i + bdim
  _block_sync()

  n_hi = hi_h * hi_w
  isx = float(lo_w) / float(hi_w)
  isy = float(lo_h) / float(hi_h)
  j = tid
  while j < n_hi:
    y = j // hi_w
    x = j - y * hi_w
    u = (float(x) + 0.5) * isx
    v = (float(y) + 0.5) * isy
    cur = _unpack_bloom(mip_hi[row, y, x])
    mip_hi[row, y, x] = _pack_bloom(cur + _tent3x3(mip_lo, row, u, v, radius, radius))
    j = j + bdim


PYRAMID_KERNELS: Final[tuple[wp.Kernel, ...]] = (_downsample, _upsample_add, _bottom_turnaround)


@wp.kernel
def _composite_flat(
  # In:
  mip0: wp.array3d[wp.vec4h],
  adr: int,
  width: int,
  height: int,
  scale: float,
  first_row: int,
  # Out:
  hdr: wp.array2d[wp.vec3],
) -> None:
  """Additively composites `mip0` (bilinearly upsampled) scaled by `scale` onto flat 2D `hdr`."""
  world, ry, x = wp.tid()
  y = first_row + ry
  u = (float(x) + 0.5) * float(mip0.shape[2]) / float(width)
  v = (float(y) + 0.5) * float(mip0.shape[1]) / float(height)
  idx = adr + y * width + x
  hdr[world, idx] = hdr[world, idx] + sample_bilinear(mip0, world, u, v) * scale


def mip_sizes(width: int, height: int, max_levels: int = DEFAULT_LEVELS) -> list[tuple[int, int]]:
  """The `(w, h)` dimensions of the half-res mip pyramid for a `(width, height)` image."""
  if width < 1 or height < 1:
    raise ValueError(f"bloom image dimensions must be positive, got ({width}, {height})")
  if max_levels < 1:
    raise ValueError(f"bloom max_levels must be >= 1, got {max_levels}")
  w, h = max(1, width // 2), max(1, height // 2)
  out: list[tuple[int, int]] = [(w, h)]
  while len(out) < max_levels and min(w, h) > _MIN_SIDE:
    w, h = max(1, w // 2), max(1, h // 2)
    out.append((w, h))
  return out


@final
class Bloom:
  """Pre-allocated, CUDA-graph-capturable HDR bloom pyramid for `(nworld, height, width)` images.

  Args:
    device: Warp device (`"cpu"` or `"cuda:..."`).
    nworld: number of worlds in the batch.
    width: full-resolution image width [px].
    height: full-resolution image height [px].
    max_levels: maximum mip pyramid depth (default `DEFAULT_LEVELS`).
  """

  def __init__(
    self,
    device: wp.DeviceLike,
    nworld: int,
    width: int,
    height: int,
    *,
    max_levels: int = DEFAULT_LEVELS,
  ) -> None:
    """Allocates the half-res mip pyramid on `device` for `(nworld, height, width)` images."""
    if nworld < 1:
      raise ValueError(f"bloom nworld must be >= 1, got {nworld}")
    self.device = wp.get_device(device)
    self.nworld = nworld
    self.width = width
    self.height = height
    self.sizes = mip_sizes(width, height, max_levels)
    self.mips: list[wp.array[wp.vec4h, [int, int, int]]] = [
      wp.zeros((nworld, h, w), dtype=wp.vec4h, device=self.device) for w, h in self.sizes
    ]
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=self.device)
    self._no_skip: wp.array[bool, [int]] = wp.zeros(1, dtype=bool, device=self.device)
    self._no_lens: wp.array[Lens, [int]] = wp.zeros(1, dtype=Lens, device=self.device)

  @property
  def levels(self) -> int:
    """Number of mip levels in the pyramid."""
    return len(self.mips)

  def _launch_rows(
    self,
    kernel: wp.Kernel,
    nunit: int,
    rows: int,
    cols: int,
    inputs: list[object],
    outputs: list[object],
  ) -> None:
    """Launches a `(nunit, rows, cols)` bloom kernel banded across image rows on CPU
    (`launch_bands`; single launch on GPU)."""
    dev = self.device

    def band(a: int, b: int) -> None:
      wp.launch(kernel, dim=(nunit, b - a, cols), inputs=[*inputs, a], outputs=outputs, device=dev)

    launch_bands(
      kernel.module,
      device=dev,
      n=rows,
      launch=band,
      min_band=_BLOOM_ROW_BAND,
      per_core=_BLOOM_BANDS_PER_CORE,
    )

  def _run_pyramid(
    self,
    radius: float,
    worlds: wp.array[int, [int]],
    nunit: int,
    lens: wp.array[Lens, [int]] | None = None,
    cam: int = -1,
    world_skip: wp.array[bool, [int]] | None = None,
  ) -> None:
    """Downsample mip 0 -> mip L-1, then progressively upsample-add back to mip 0."""
    lens_arr = self._no_lens if lens is None else lens
    skip_arr = self._no_skip if world_skip is None else world_skip
    fuse_bottom = (
      self.levels >= 2
      and device_caps(self.device).parallel_launch
      and self.mips[-2].shape[1] * self.mips[-2].shape[2] <= _TURNAROUND_MAX_PIXELS
    )
    down_end = self.levels - 2 if fuse_bottom else self.levels - 1
    for k in range(down_end):
      src, dst = self.mips[k], self.mips[k + 1]
      self._launch_rows(_downsample, nunit, dst.shape[1], dst.shape[2], [src, worlds, skip_arr, lens_arr, cam], [dst])
    if fuse_bottom:
      wp.launch(
        _bottom_turnaround,
        dim=(nunit, _TURNAROUND_BLOCK),
        block_dim=_TURNAROUND_BLOCK,
        inputs=[worlds, skip_arr, lens_arr, cam, float(radius)],
        outputs=[self.mips[-2], self.mips[-1]],
        device=self.device,
      )
    up_start = self.levels - 3 if fuse_bottom else self.levels - 2
    for k in range(up_start, -1, -1):
      low, high = self.mips[k + 1], self.mips[k]
      self._launch_rows(
        _upsample_add,
        nunit,
        high.shape[1],
        high.shape[2],
        [low, worlds, skip_arr, lens_arr, cam, float(radius)],
        [high],
      )

  def extract_source(  # noqa: PLR0913  # the frame's source inputs
    self,
    src: Source,
    scale: wp.array[float, [int, int]],
    cam: int,
    nunit: int,
    *,
    threshold: float = 1.0,
    knee: float = 0.5,
    radius: float = 1.0,
    karis: bool = True,
  ) -> wp.array[wp.vec4h, [int, int, int]]:
    """Extracts exposed linear HDR from `src` for camera `cam` (or `-ncam` uniform-resolution
    cameras when `self.nworld == nworld * ncam`) into `self.mips[0]` and runs the pyramid."""
    mip0 = self.mips[0]
    n_rows = nunit * (-cam) if cam <= -2 else nunit
    self._launch_rows(
      extract_source,
      n_rows,
      mip0.shape[1],
      mip0.shape[2],
      [src, scale, cam, self.width, self.height, float(threshold), float(knee), int(karis)],
      [mip0],
    )
    self._run_pyramid(radius, src.worlds, n_rows, src.lens, cam, world_skip=src.world_skip)
    return mip0

  def apply(
    self,
    hdr: wp.array[wp.vec3, [int, int, int]],
    *,
    strength: float,
    threshold: float = 1.0,
    knee: float = 0.5,
    radius: float = 1.0,
    karis: bool = True,
  ) -> None:
    """Applies HDR bloom in-place to 3D `(nworld, height, width)` linear HDR buffer `hdr` via
    `apply_flat`. Returns immediately with zero kernel launches when `strength <= 0.0`."""
    self.apply_flat(
      hdr.reshape((self.nworld, self.height * self.width)),
      0,
      strength=strength,
      threshold=threshold,
      knee=knee,
      radius=radius,
      karis=karis,
    )

  def apply_flat(
    self,
    hdr: wp.array[wp.vec3, [int, int]],
    adr: int,
    *,
    strength: float,
    threshold: float = 1.0,
    knee: float = 0.5,
    radius: float = 1.0,
    karis: bool = True,
  ) -> None:
    """Applies HDR bloom in-place to flat 2D `(nworld, stride)` linear HDR buffer `hdr` at camera
    pixel offset `adr`. Returns immediately with zero launches when `strength <= 0.0`."""
    if strength <= 0.0:
      return
    mip0 = self.mips[0]
    self._launch_rows(
      _extract_flat,
      self.nworld,
      mip0.shape[1],
      mip0.shape[2],
      [hdr, adr, self.width, self.height, float(threshold), float(knee), int(karis)],
      [mip0],
    )
    self._run_pyramid(radius, self._no_worlds, self.nworld)
    scale = float(strength) / float(self.levels)
    self._launch_rows(
      _composite_flat,
      self.nworld,
      self.height,
      self.width,
      [mip0, adr, self.width, self.height, scale],
      [hdr],
    )
