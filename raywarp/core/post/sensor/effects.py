"""The sensor pass: what a real camera and depth sensor add to the final images
(`settings.Sensor`: rolling shutter, motion blur, vignetting, shot / read noise, ADC
quantisation, the response curve; active-stereo or range depth noise, dropouts and edge
dropouts), and the post anti-aliasing (`aa.post`: FXAA across the geometric edges of the final
color, the image each color effect starts from).

It runs after every other pass (the display is final) and only when an effect is on: no launch
and no memory otherwise. All its parameters are runtime (`SensorParams`, the per-world tables),
so turning an effect on or off never recompiles; its kernels read the output word at run time
(one set for every output layout).

Per frame, per camera:
1. `aa_filter`, `aa_write` (only with `aa.post`; `fxaa.py`): FXAA 3.11 (quality) on the display
   where the depth output shows a geometric edge (`aa_offset`), read in place: the anti-aliased
   colors of those pixels go to the pass's buffer and are marked, then written over the display
   (two launches, no copy of the image: a pixel off the edges costs its depth reads and one mark).
2. `refresh`: the clean image (what the render wrote this frame) is copied into the pass's own
   buffers. A skipped world's views keep their earlier clean copy, so the effects never compound
   frame over frame. Skipped when no effect reads a neighbour: the color pass then reads each
   pixel in place.
3. `tiles` (only while rolling shutter or motion blur is on): the fastest motion vector of each
   `MOTION_TILE`-square tile, then of its 3 x 3 tiles (`neighbour_max`).
4. `color`: each pixel resamples the clean image along the motion (rolling shutter, motion blur;
   `exposure_sample`), then vignette, noise, quantisation and response, written through the
   color layout's writer (the luminance output follows). `stereo`: one thread per image row
   scans it right to left (the occlusion: the running minimum of x - d(x)) and adds disparity
   noise; `range_pass`: one thread per pixel adds range noise. Both drop pixels (at random, at
   depth edges) and write the depth in the output's convention, misses where the sensor has no
   depth.

A plain Warp module (`kernel_code.WARP_MODULES`): none of it reaches the OptiX programs, so its
edits keep the prebuilt render builds.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR, put1
from raywarp.core.kernels.abi.structs import (
  WANT_DEPTH,
  WANT_RGB,
  Cameras,
  EnvironmentArrays,
  Lens,
  OutputArrays,
  f16s,
  f32s,
  skipped,
)
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import write_display
from raywarp.core.pipeline.platform.device import launch_bands
from raywarp.core.post.aa.fxaa import aa_filter, aa_filter_hdr, aa_write, aa_write_hdr
from raywarp.core.post.display import deferred
from raywarp.core.post.grading import color, transform
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.sensor import isp
from raywarp.core.post.sensor.inputs import (
  SensorParams,
  bilinear_corner,
  decode_display,
  motion_depth_at,
  power,
  read_alpha,
  read_hdr,
  soft_depth_compare,
  srgb_decode,
  srgb_encode,
)
from raywarp.core.trace.rays import camera, seeds
from raywarp.settings.fields import MISS_DEPTHS, TONE_MAPPERS, exposure_from_ev100
from raywarp.settings.sensor import BAYER_PATTERNS, IDENTITY_RESPONSE

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray
  from raywarp.settings import RenderSettings

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Per-world fields (`PerWorld(env=[...])`): name -> dtype; (full_well, read_noise), (a1, a2, a3),
# (toe, shoulder, center, gamma).
PER_WORLD_FIELDS: Final = {"sensor.noise": wp.vec2, "sensor.vignette": wp.vec3, "sensor.response": wp.vec4}
# Motion-blur taps per pixel of motion over the exposure, and their cap: a streak of n pixels
# takes n taps (one per pixel: no gaps), at most 32 (longer streaks are sampled more sparsely).
_MAX_TAPS: Final = 32
# Side of the motion tiles [pixels] (McGuire et al. 2012, "A reconstruction filter for plausible
# motion blur": the tile size is the largest blur radius): a pixel finds the fastest motion among
# its tile and the 8 next ones (`neighbour_max`), so a moving object's streak reaches at least
# `MOTION_TILE` pixels past its silhouette (the tap cap's length: longer streaks are sparse).
MOTION_TILE: Final = _MAX_TAPS
# Largest gap [pixels] between where a dominant-motion candidate was at an instant and the pixel
# for it to cover the pixel then (half a pixel: the point's footprint).
_COVER: Final = 0.5
# Photo-electron counts below which shot noise is drawn from the Poisson law itself; above, from
# its normal limit N(n, n) (same mean and variance; skewness 1 / sqrt(n) < 0.18, below the read
# noise's effect; the exact sampler's rejection loop is the pass's cost at a 1000s e- well).
_POISSON_EXACT: Final = 32.0
# Smallest response exponent / distance of its center from 0 and 1 (a per-world row's clamp).
_MIN_EXPONENT: Final = 1.0e-3
# Random streams of the color noise and of the depth noise / dropout.
_COLOR_STREAM: Final = 0x5E450
_DEPTH_STREAM: Final = 0xDE97
# Largest finite float16 value: noisy float16 depth is clamped to it so it never overflows to +Inf.
_HALF_MAX: Final = 65504.0
# Fewest pixels per CPU band for post-AA & sensor passes (`device.launch_bands`; 1 launch on GPU).
_SENSOR_BAND: Final = 2048
_SENSOR_BANDS_PER_CORE: Final = 2


@wp.func
def normal_pair(
  # In:
  state: wp.uint32,
) -> tuple[wp.vec2, wp.uint32]:
  """Two independent standard normal draws from one Box-Muller transform (`wp.randn` keeps one
  of its two)."""
  s = state
  u = wp.max(wp.randf(s), wp.static(2.0**-24))
  angle = wp.static(2.0 * 3.141592653589793) * wp.randf(s)
  r = wp.sqrt(-2.0 * wp.log(u))
  return wp.vec2(r * wp.cos(angle), r * wp.sin(angle)), s


@wp.func
def response(
  # In:
  x: float,
  curve: wp.vec4,
) -> float:
  """The camera response curve (toe, shoulder, center, gamma) at encoded value x (`Sensor`)."""
  # A per-world row is not validated: its parameters are clamped into the curve's domain.
  v = wp.clamp(x, 0.0, 1.0)
  toe = wp.max(curve[0], wp.static(_MIN_EXPONENT))
  shoulder = wp.max(curve[1], wp.static(_MIN_EXPONENT))
  center = wp.clamp(curve[2], wp.static(_MIN_EXPONENT), wp.static(1.0 - _MIN_EXPONENT))
  a = shoulder * center / ((shoulder - toe) * center + toe)
  y = float(0.0)
  if v <= center:
    y = a * power(v / center, toe)
  else:
    y = 1.0 - (1.0 - a) * power((1.0 - v) / (1.0 - center), shoulder)
  return power(y, wp.max(curve[3], wp.static(_MIN_EXPONENT)))


@wp.func
def vignette(
  # In:
  coeff: wp.vec3,
  x: float,
  y: float,
  width: int,
  height: int,
) -> float:
  """The lens falloff 1 + a1 r^2 + a2 r^4 + a3 r^6 in [0, 1] at pixel position (x, y)."""
  scale = 1.0 / float(wp.max(width, height))
  dx = (x - 0.5 * float(width)) * scale
  dy = (y - 0.5 * float(height)) * scale
  r2 = dx * dx + dy * dy
  return wp.clamp(1.0 + r2 * (coeff[0] + r2 * (coeff[1] + r2 * coeff[2])), 0.0, 1.0)


@wp.func
def shot_read_noise(
  # In:
  v: float,
  well: wp.vec2,
  n: float,
  state: wp.uint32,
) -> tuple[float, wp.uint32]:
  """Display-linear v with Poisson shot noise of v x full_well electrons and Gaussian read noise
  (`well`: (full_well, read_noise)), from the standard normal draw n; clamped to [0, 1] (the well
  and the ADC saturate). Below `_POISSON_EXACT` electrons the shot noise is drawn from the
  Poisson law; above, shot and read noise are one normal draw of their summed variance (the
  Poisson's normal limit plus an independent normal is normal)."""
  s = state
  full = wp.max(well[0], 1.0)  # a per-world row is not validated: at least one electron
  hi = wp.static(1.0e15)
  vc = wp.clamp(wp.where(wp.isfinite(v), v, wp.where(v > 0.0, hi, 0.0)), 0.0, hi)
  mean = wp.min(vc * full, wp.static(1.0e30))
  read = wp.max(well[1], 0.0)
  electrons = float(0.0)
  if mean < wp.static(_POISSON_EXACT):
    electrons = float(wp.poisson(s, mean)) + n * read
  else:
    electrons = mean + wp.sqrt(mean + read * read) * n
  return wp.clamp(electrons / full, 0.0, 1.0), s


@wp.func
def shot_read_noise_hdr(
  # In:
  v: float,
  well: wp.vec2,
  n: float,
  state: wp.uint32,
) -> tuple[float, wp.uint32]:
  """Scene-referred linear HDR v with Poisson shot noise of v x full_well electrons and Gaussian
  read noise (`well`: (full_well, read_noise)), floored at 0 without clipping highlights above 1
  before tone mapping."""
  s = state
  full = wp.max(well[0], 1.0)
  hi = wp.static(1.0e15)
  vc = wp.clamp(wp.where(wp.isfinite(v), v, wp.where(v > 0.0, hi, 0.0)), 0.0, hi)
  mean = wp.min(vc * full, wp.static(1.0e30))
  read = wp.max(well[1], 0.0)
  electrons = float(0.0)
  if mean < wp.static(_POISSON_EXACT):
    electrons = float(wp.poisson(s, mean)) + n * read
  else:
    electrons = mean + wp.sqrt(mean + read * read) * n
  return wp.max(electrons / full, 0.0), s


@wp.func
def frame_seed(
  # In:
  seed: wp.array1d[wp.int32],
  frame: wp.array1d[int],
  worldid: int,
) -> int:
  """The world's noise seed of the frame: the render seed and the world's sensor frame."""
  return int(wp.rand_init(seed[0], frame[worldid]))


@wp.func
def clean_texel(
  # In:
  clean: wp.array2d[wp.vec4h],
  worldid: int,
  adr: int,
  width: int,
  height: int,
  x: int,
  y: int,
) -> wp.vec4:
  """The clean image's pixel (x, y) of the camera at `adr`, clamped to its image."""
  return wp.vec4(clean[worldid, adr + wp.clamp(y, 0, height - 1) * width + wp.clamp(x, 0, width - 1)])


@wp.func
def bilinear(
  # In:
  clean: wp.array2d[wp.vec4h],
  worldid: int,
  adr: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec4:
  """The clean image of the camera at `adr` at position p [pixels], bilinear, clamped to it."""
  x0, y0, fx, fy = bilinear_corner(p)
  c00 = clean_texel(clean, worldid, adr, width, height, x0, y0)
  c10 = clean_texel(clean, worldid, adr, width, height, x0 + 1, y0)
  c01 = clean_texel(clean, worldid, adr, width, height, x0, y0 + 1)
  c11 = clean_texel(clean, worldid, adr, width, height, x0 + 1, y0 + 1)
  return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


@wp.func
def clean_hdr_texel(
  # In:
  clean: wp.array2d[wp.vec4],
  worldid: int,
  adr: int,
  width: int,
  height: int,
  x: int,
  y: int,
) -> wp.vec4:
  """The clean HDR image's pixel (x, y) of the camera at `adr`, clamped to its image."""
  return clean[worldid, adr + wp.clamp(y, 0, height - 1) * width + wp.clamp(x, 0, width - 1)]


@wp.func
def bilinear_hdr(
  # In:
  clean: wp.array2d[wp.vec4],
  worldid: int,
  adr: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec4:
  """The clean HDR image of the camera at `adr` at position p [pixels], bilinear, clamped to it."""
  x0, y0, fx, fy = bilinear_corner(p)
  c00 = clean_hdr_texel(clean, worldid, adr, width, height, x0, y0)
  c10 = clean_hdr_texel(clean, worldid, adr, width, height, x0 + 1, y0)
  c01 = clean_hdr_texel(clean, worldid, adr, width, height, x0, y0 + 1)
  c11 = clean_hdr_texel(clean, worldid, adr, width, height, x0 + 1, y0 + 1)
  return (c00 * (1.0 - fx) + c10 * fx) * (1.0 - fy) + (c01 * (1.0 - fx) + c11 * fx) * fy


@wp.func
def motion_at(
  # In:
  motion: wp.array2d[wp.vec2],
  worldid: int,
  adr: int,
  width: int,
  height: int,
  p: wp.vec2,
) -> wp.vec2:
  """The motion vector of the pixel at position p [pixels] (nearest, clamped to the image)."""
  x = wp.clamp(int(wp.floor(p[0])), 0, width - 1)
  y = wp.clamp(int(wp.floor(p[1])), 0, height - 1)
  return motion[worldid, adr + y * width + x]


@wp.func
def exposure_sample(
  # In:
  params: SensorParams,
  out: OutputArrays,
  lens: Lens,
  clean: wp.array2d[wp.vec4h],
  motion: wp.array2d[wp.vec2],
  near: wp.array2d[wp.vec2],
  worldid: int,
  adr: int,
  tile_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
) -> wp.vec4:
  """The pixel's display-linear color over its exposure (rolling shutter + motion blur).

  When a depth output is present (`OUT_DEPTH`), foreground/background classification uses a soft
  depth comparison (`soft_depth_compare`) so fast backgrounds never smear over static foregrounds;
  without a depth output, falls back to the speed heuristic.
  """
  p = wp.vec2(float(x) + 0.5, float(y) + 0.5)
  i = adr + y * width + x
  center_c = wp.vec4(clean[worldid, i])
  if params.rolling_shutter <= 0.0 and params.motion_blur <= 0.0:
    return center_c
  m = motion[worldid, i]
  tiles_x = (width + wp.static(MOTION_TILE - 1)) // wp.static(MOTION_TILE)
  v = near[worldid, tile_adr + (y // wp.static(MOTION_TILE)) * tiles_x + x // wp.static(MOTION_TILE)]
  if wp.length_sq(m) < 0.25 and wp.length_sq(v) < 0.25:
    return center_c
  start = params.rolling_shutter * (1.0 - p[1] / float(height))
  taps = 1
  if params.motion_blur > 0.0:
    reach = wp.max(wp.length(m), wp.length(v))
    taps = wp.clamp(int(wp.ceil(reach * params.motion_blur)), 1, wp.static(_MAX_TAPS))
  has_depth = out_on(out.bits, wp.static(OUT_DEPTH))
  z_p = float(0.0)
  if has_depth:
    z_p = motion_depth_at(out, params, lens, worldid, adr, width, height, p)
  c = wp.vec4(0.0)
  for k in range(taps):
    s = start + params.motion_blur * (float(k) + 0.5) / float(taps)
    own = p - m * s
    mq = motion_at(motion, worldid, adr, width, height, p - v * s)
    q = p - mq * s
    mq2 = motion_at(motion, worldid, adr, width, height, q)
    mo = motion_at(motion, worldid, adr, width, height, own)
    own_c = bilinear(clean, worldid, adr, width, height, own)
    cover = wp.length(mq2 - mq) * s <= wp.static(_COVER)
    if has_depth:
      z_own = motion_depth_at(out, params, lens, worldid, adr, width, height, own)
      if wp.length(mo - m) * s > wp.static(_COVER):
        own_ok = soft_depth_compare(z_p, z_own)
        own_c = wp.lerp(center_c, own_c, own_ok)
      take_q = float(0.0)
      if cover:
        z_q = motion_depth_at(out, params, lens, worldid, adr, width, height, q)
        fg_q = soft_depth_compare(z_q, z_own)
        fg_own = soft_depth_compare(z_own, z_q)
        q_faster = wp.where(wp.length_sq(mq2) > wp.length_sq(mo), fg_q, 0.0)
        q_nearer = wp.where(wp.length_sq(mq2) > 0.0, 1.0 - fg_own, 0.0)
        take_q = wp.max(q_faster, q_nearer)
      if take_q > 0.0:
        q_c = bilinear(clean, worldid, adr, width, height, q)
        c += wp.lerp(own_c, q_c, take_q)
      else:
        c += own_c
    else:
      if cover and wp.length_sq(mq2) > wp.length_sq(mo):
        c += bilinear(clean, worldid, adr, width, height, q)
      else:
        c += own_c
  return c / float(taps)


@wp.func
def exposure_sample_hdr(
  # In:
  params: SensorParams,
  out: OutputArrays,
  lens: Lens,
  clean: wp.array2d[wp.vec4],
  motion: wp.array2d[wp.vec2],
  near: wp.array2d[wp.vec2],
  worldid: int,
  adr: int,
  tile_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
) -> wp.vec4:
  """`exposure_sample` operating on scene-referred linear HDR float32 `clean`."""
  p = wp.vec2(float(x) + 0.5, float(y) + 0.5)
  i = adr + y * width + x
  center_c = clean[worldid, i]
  if params.rolling_shutter <= 0.0 and params.motion_blur <= 0.0:
    return center_c
  m = motion[worldid, i]
  tiles_x = (width + wp.static(MOTION_TILE - 1)) // wp.static(MOTION_TILE)
  v = near[worldid, tile_adr + (y // wp.static(MOTION_TILE)) * tiles_x + x // wp.static(MOTION_TILE)]
  if wp.length_sq(m) < 0.25 and wp.length_sq(v) < 0.25:
    return center_c
  start = params.rolling_shutter * (1.0 - p[1] / float(height))
  taps = 1
  if params.motion_blur > 0.0:
    reach = wp.max(wp.length(m), wp.length(v))
    taps = wp.clamp(int(wp.ceil(reach * params.motion_blur)), 1, wp.static(_MAX_TAPS))
  has_depth = out_on(out.bits, wp.static(OUT_DEPTH))
  z_p = float(0.0)
  if has_depth:
    z_p = motion_depth_at(out, params, lens, worldid, adr, width, height, p)
  c = wp.vec4(0.0)
  for k in range(taps):
    s = start + params.motion_blur * (float(k) + 0.5) / float(taps)
    own = p - m * s
    mq = motion_at(motion, worldid, adr, width, height, p - v * s)
    q = p - mq * s
    mq2 = motion_at(motion, worldid, adr, width, height, q)
    mo = motion_at(motion, worldid, adr, width, height, own)
    own_c = bilinear_hdr(clean, worldid, adr, width, height, own)
    cover = wp.length(mq2 - mq) * s <= wp.static(_COVER)
    if has_depth:
      z_own = motion_depth_at(out, params, lens, worldid, adr, width, height, own)
      if wp.length(mo - m) * s > wp.static(_COVER):
        own_ok = soft_depth_compare(z_p, z_own)
        own_c = wp.lerp(center_c, own_c, own_ok)
      take_q = float(0.0)
      if cover:
        z_q = motion_depth_at(out, params, lens, worldid, adr, width, height, q)
        fg_q = soft_depth_compare(z_q, z_own)
        fg_own = soft_depth_compare(z_own, z_q)
        q_faster = wp.where(wp.length_sq(mq2) > wp.length_sq(mo), fg_q, 0.0)
        q_nearer = wp.where(wp.length_sq(mq2) > 0.0, 1.0 - fg_own, 0.0)
        take_q = wp.max(q_faster, q_nearer)
      if take_q > 0.0:
        q_c = bilinear_hdr(clean, worldid, adr, width, height, q)
        c += wp.lerp(own_c, q_c, take_q)
      else:
        c += own_c
    else:
      if cover and wp.length_sq(mq2) > wp.length_sq(mo):
        c += bilinear_hdr(clean, worldid, adr, width, height, q)
      else:
        c += own_c
  return c / float(taps)


@wp.kernel
def tile_max(
  # In:
  cams: Cameras,
  out: OutputArrays,
  motion: wp.array2d[wp.vec2],
  cam: int,
  tile_adr: int,
  # Out:
  tiles: wp.array2d[wp.vec2],
):
  """The fastest motion vector of tile t of camera `cam` of world w (`MOTION_TILE` square;
  pass `cam = -ncam`, `tile_adr = tiles_per_cam` to batch `ncam` uniform-resolution cameras)."""
  uc, t = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    t_adr = c * tile_adr
  else:
    unit = uc
    c = cam
    t_adr = tile_adr
  w = camera.launch_world(cams, unit)
  if w < 0 or skipped(out, w) or (cams.lens[c].wants & wp.static(WANT_RGB)) == 0:
    return
  width = cams.camera_res[c][0]
  height = cams.camera_res[c][1]
  adr = cams.lens[c].adr
  tiles_x = (width + wp.static(MOTION_TILE - 1)) // wp.static(MOTION_TILE)
  x0 = (t % tiles_x) * wp.static(MOTION_TILE)
  y0 = (t // tiles_x) * wp.static(MOTION_TILE)
  best = wp.vec2(0.0)
  for y in range(y0, wp.min(y0 + wp.static(MOTION_TILE), height)):
    for x in range(x0, wp.min(x0 + wp.static(MOTION_TILE), width)):
      m = motion[w, adr + y * width + x]
      if wp.length_sq(m) > wp.length_sq(best):
        best = m
  tiles[w, t_adr + t] = best


@wp.kernel
def neighbour_max(
  # In:
  cams: Cameras,
  out: OutputArrays,
  tiles: wp.array2d[wp.vec2],
  cam: int,
  tile_adr: int,
  # Out:
  near: wp.array2d[wp.vec2],
):
  """The fastest tile motion among tile t of camera `cam` of world w and its 8 neighbours
  (`cam = -ncam`, `tile_adr = tiles_per_cam` batches `ncam` uniform-resolution cameras)."""
  uc, t = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    t_adr = c * tile_adr
  else:
    unit = uc
    c = cam
    t_adr = tile_adr
  w = camera.launch_world(cams, unit)
  if w < 0 or skipped(out, w) or (cams.lens[c].wants & wp.static(WANT_RGB)) == 0:
    return
  tiles_x = (cams.camera_res[c][0] + wp.static(MOTION_TILE - 1)) // wp.static(MOTION_TILE)
  tiles_y = (cams.camera_res[c][1] + wp.static(MOTION_TILE - 1)) // wp.static(MOTION_TILE)
  tx = t % tiles_x
  ty = t // tiles_x
  best = wp.vec2(0.0)
  for y in range(wp.max(ty - 1, 0), wp.min(ty + 2, tiles_y)):
    for x in range(wp.max(tx - 1, 0), wp.min(tx + 2, tiles_x)):
      m = tiles[w, t_adr + y * tiles_x + x]
      if wp.length_sq(m) > wp.length_sq(best):
        best = m
  near[w, t_adr + t] = best


def tile_count(width: int, height: int) -> int:
  """Motion tiles of a width x height camera (`MOTION_TILE` squares, the last ones cut)."""
  return -(-width // MOTION_TILE) * -(-height // MOTION_TILE)


@functools.cache
def _make_refresh():
  """Unified refresh kernel (runtime `is_depth`: 0 = display-linear color, 1 = clean depth)."""
  camera_ray = camera.make_camera_ray(distortion=False)

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True},
  )
  def refresh(
    # In:
    out: OutputArrays,
    cams: Cameras,
    params: SensorParams,
    cam: int,
    srgb8: wp.array1d[float],
    is_depth: int,
    first: int,
    # Out:
    clean: wp.array2d[wp.vec4h],
    clean_depth: wp.array2d[float],
  ):
    """Pixel `first + idx` of camera `cam` of world w (`cam < 0` batches `-cam` uniform cams)."""
    uc, idx = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
    else:
      unit = uc
      c_id = cam
    w = camera.launch_world(cams, unit)
    i = first + idx
    lens = cams.lens[c_id]
    want = wp.where(is_depth != 0, wp.static(WANT_DEPTH), wp.static(WANT_RGB))
    if w < 0 or skipped(out, w) or (lens.wants & want) == 0:
      return
    width = cams.camera_res[c_id][0]
    adr = lens.adr + i
    if is_depth == 0:
      clean[w, adr] = wp.vec4h(decode_display(out, srgb8, w, adr, lens.adr, width * cams.camera_res[c_id][1]))
    else:
      # The miss value is tested on the stored value (radial "far" misses are zfar along the ray).
      d = float(0.0)
      half = out_half(out.half, wp.static(OUT_DEPTH))
      if half:
        d = float(f16s(out, out.table.depth16, 1)[w, adr])
      else:
        d = f32s(out, out.table.depth)[w, adr]
      if camera.is_depth_miss(d, lens, params.radial, params.miss == wp.static(MISS_DEPTHS["far"]), half):
        d = 0.0
      elif params.radial and params.stereo:
        pix = camera.pixel_at(cams, out, False, w, c_id, i % width, i // width)
        pix.lens.aperture_radius = wp.float32(0.0)
        _origin, _direction, _span, axis = camera_ray(pix, 1, 0, 0)
        d = d * -axis[2]
      clean_depth[w, adr] = d

  return refresh


@wp.func
def _hdr_pixel(
  # In:
  out: OutputArrays,
  cams: Cameras,
  exposed: wp.array2d[wp.vec3],
  exposure: wp.array1d[float],
  scale: wp.array2d[float],
  worldid: int,
  cam: int,
  adr: int,
  has_deferred: int,
) -> wp.vec4:
  """Scene-referred exposed linear HDR color and coverage alpha of pixel `adr`."""
  if exposed.shape[0] > 0:
    rgb = exposed[worldid, adr]
  else:
    rgb = read_hdr(out, worldid, adr)
    if has_deferred != 0:
      rgb = rgb * (exposure_at(exposure, worldid) * cams.lens[cam].exposure * scale[worldid, cam])
    else:
      rgb = rgb * (exposure_at(exposure, worldid) * cams.lens[cam].exposure)
  return wp.vec4(rgb[0], rgb[1], rgb[2], read_alpha(out, worldid, adr))


@functools.cache
def _make_refresh_hdr():
  """Unified HDR clean-copy kernel (`has_deferred` selected at runtime)."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True},
  )
  def refresh_hdr(
    # In:
    out: OutputArrays,
    cams: Cameras,
    exposed: wp.array2d[wp.vec3],
    exposure: wp.array1d[float],
    scale: wp.array2d[float],
    cam: int,
    has_deferred: int,
    first: int,
    # Out:
    clean_hdr: wp.array2d[wp.vec4],
  ):
    """Pixel `first + idx` of camera `cam` of world w (`cam < 0` batches `-cam` uniform cams)."""
    uc, idx = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
    else:
      unit = uc
      c_id = cam
    w = camera.launch_world(cams, unit)
    i = first + idx
    lens = cams.lens[c_id]
    if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_RGB)) == 0:
      return
    adr = lens.adr + i
    clean_hdr[w, adr] = _hdr_pixel(out, cams, exposed, exposure, scale, w, c_id, adr, has_deferred)

  return refresh_hdr


@functools.cache
def _make_color_hdr():
  """Unified scene-referred linear HDR sensor pass (`direct`, `has_deferred`, and `graded` are
  runtime int flags so all 8 combinations compile into one CUDA module)."""
  display_plain = transform.make_display(False)
  display_graded = transform.make_display(True)

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True},
  )
  def color_pass_hdr(
    # In:
    cams: Cameras,
    params: SensorParams,
    clean_hdr: wp.array2d[wp.vec4],
    exposed: wp.array2d[wp.vec3],
    exposure: wp.array1d[float],
    scale: wp.array2d[float],
    env: EnvironmentArrays,
    lut_table: wp.array2d[wp.vec3],
    lut_indices: wp.array1d[int],
    lut_params: wp.array1d[lut_lib.Lut3DParams],
    motion: wp.array2d[wp.vec2],
    near: wp.array2d[wp.vec2],
    well: wp.array1d[wp.vec2],
    falloff: wp.array1d[wp.vec3],
    curve: wp.array1d[wp.vec4],
    seed: wp.array1d[wp.int32],
    frame: wp.array1d[int],
    cam: int,
    tile_adr: int,
    direct: int,
    has_deferred: int,
    graded: int,
    first: int,
    # Out:
    out: OutputArrays,
  ):
    """Pixel `first + idx` of camera `cam`, world w (`tile_adr`: first motion tile; `cam < 0`
    batches `-cam` uniform-resolution cameras with `tile_adr = tiles_per_cam`)."""
    uc, idx = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
      t_adr = c_id * tile_adr
    else:
      unit = uc
      c_id = cam
      t_adr = tile_adr
    w = camera.launch_world(cams, unit)
    i = first + idx
    lens = cams.lens[c_id]
    if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_RGB)) == 0:
      return
    width = cams.camera_res[c_id][0]
    height = cams.camera_res[c_id][1]
    y = i // width
    x = i - y * width
    if direct != 0:
      c = _hdr_pixel(out, cams, exposed, exposure, scale, w, c_id, lens.adr + i, has_deferred)
    else:
      c = exposure_sample_hdr(params, out, lens, clean_hdr, motion, near, w, lens.adr, t_adr, x, y, width, height)
    rgb = wp.vec3(c[0], c[1], c[2]) * vignette(falloff[w % falloff.shape[0]], float(x) + 0.5, float(y) + 0.5, width, height)
    rgb = isp.apply_fpn(rgb, w, lens.adr + i, params.prnu_sigma, params.dsnu_sigma)
    if params.noise:
      pseed = seeds.pixel_seed(frame_seed(seed, frame, w), w, lens.adr + i)
      s_norm = wp.rand_init(pseed, wp.static(_COLOR_STREAM + 3))
      fw = well[w % well.shape[0]]
      n01, s_norm = normal_pair(s_norm)
      n23, _ = normal_pair(s_norm)
      r, _ = shot_read_noise_hdr(rgb[0], fw, n01[0], wp.rand_init(pseed, wp.static(_COLOR_STREAM)))
      g, _ = shot_read_noise_hdr(rgb[1], fw, n01[1], wp.rand_init(pseed, wp.static(_COLOR_STREAM + 1)))
      b, _ = shot_read_noise_hdr(rgb[2], fw, n23[0], wp.rand_init(pseed, wp.static(_COLOR_STREAM + 2)))
      rgb = wp.vec3(r, g, b)
    hdr_in = rgb
    if has_deferred != 0:
      if graded != 0:
        rgb = display_graded(env, w, hdr_in)
      else:
        rgb = display_plain(env, w, hdr_in)
    else:
      rgb = color.display_transform(hdr_in, params.tone_mapper)
    rgb = lut_lib.apply_fused_display_lut(lut_table, lut_indices, lut_params, w, hdr_in, rgb)
    if params.levels > 0.0:
      for k in range(3):
        rgb[k] = wp.round(wp.clamp(rgb[k], 0.0, 1.0) * params.levels) / params.levels
    rc = curve[w % curve.shape[0]]
    if not (rc == wp.static(wp.vec4(*IDENTITY_RESPONSE))):
      for k in range(3):
        rgb[k] = srgb_decode(response(srgb_encode(wp.clamp(rgb[k], 0.0, 1.0)), rc))
    write_display(out, w, lens.adr + i, lens.adr, width * height, rgb, c[3])

  return color_pass_hdr


@functools.cache
def _make_color():
  """Unified display-space sensor `color_pass` kernel (`direct` selected at runtime)."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True},
  )
  def color_pass(
    # In:
    cams: Cameras,
    params: SensorParams,
    clean: wp.array2d[wp.vec4h],
    motion: wp.array2d[wp.vec2],
    near: wp.array2d[wp.vec2],
    well: wp.array1d[wp.vec2],
    falloff: wp.array1d[wp.vec3],
    curve: wp.array1d[wp.vec4],
    seed: wp.array1d[wp.int32],
    frame: wp.array1d[int],
    cam: int,
    tile_adr: int,
    srgb8: wp.array1d[float],
    direct: int,
    first: int,
    # Out:
    out: OutputArrays,
  ):
    """Pixel `first + idx` of camera `cam`, world w (`tile_adr`: first motion tile; `cam < 0`
    batches `-cam` uniform-resolution cameras with `tile_adr = tiles_per_cam`)."""
    uc, idx = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
      t_adr = c_id * tile_adr
    else:
      unit = uc
      c_id = cam
      t_adr = tile_adr
    w = camera.launch_world(cams, unit)
    i = first + idx
    lens = cams.lens[c_id]
    if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_RGB)) == 0:
      return
    width = cams.camera_res[c_id][0]
    height = cams.camera_res[c_id][1]
    y = i // width
    x = i - y * width
    if direct != 0:
      c = decode_display(out, srgb8, w, lens.adr + i, lens.adr, width * height)
    else:
      c = exposure_sample(params, out, lens, clean, motion, near, w, lens.adr, t_adr, x, y, width, height)
    rgb = wp.vec3(c[0], c[1], c[2]) * vignette(falloff[w % falloff.shape[0]], float(x) + 0.5, float(y) + 0.5, width, height)
    rgb = isp.apply_fpn(rgb, w, lens.adr + i, params.prnu_sigma, params.dsnu_sigma)
    if params.noise:
      pseed = seeds.pixel_seed(frame_seed(seed, frame, w), w, lens.adr + i)
      s_norm = wp.rand_init(pseed, wp.static(_COLOR_STREAM + 3))
      fw = well[w % well.shape[0]]
      n01, s_norm = normal_pair(s_norm)
      n23, _ = normal_pair(s_norm)
      r, _ = shot_read_noise(rgb[0], fw, n01[0], wp.rand_init(pseed, wp.static(_COLOR_STREAM)))
      g, _ = shot_read_noise(rgb[1], fw, n01[1], wp.rand_init(pseed, wp.static(_COLOR_STREAM + 1)))
      b, _ = shot_read_noise(rgb[2], fw, n23[0], wp.rand_init(pseed, wp.static(_COLOR_STREAM + 2)))
      rgb = wp.vec3(r, g, b)
    if params.levels > 0.0:
      for k in range(3):
        rgb[k] = wp.round(wp.clamp(rgb[k], 0.0, 1.0) * params.levels) / params.levels
    rc = curve[w % curve.shape[0]]
    if not (rc == wp.static(wp.vec4(*IDENTITY_RESPONSE))):
      for k in range(3):
        rgb[k] = srgb_decode(response(srgb_encode(wp.clamp(rgb[k], 0.0, 1.0)), rc))
    write_display(out, w, lens.adr + i, lens.adr, width * height, rgb, c[3])

  return color_pass


@wp.func
def jump(
  # In:
  clean_depth: wp.array2d[float],
  worldid: int,
  adr: int,
  z: float,
  threshold: float,
) -> bool:
  """Whether the clean depth at `adr` is a miss or differs from z by more than `threshold` z."""
  zn = clean_depth[worldid, adr]
  return zn <= 0.0 or wp.abs(zn - z) > threshold * z


@wp.func
def at_edge(
  # In:
  clean_depth: wp.array2d[float],
  worldid: int,
  base: int,
  x: int,
  y: int,
  width: int,
  height: int,
  threshold: float,
) -> bool:
  """Whether pixel (x, y) of the camera at `base` is at a depth edge: a 4-neighbour inside the
  image is a miss or jumps by more than `threshold` times the pixel's depth (`jump`)."""
  i = base + y * width + x
  z = clean_depth[worldid, i]
  edge = False
  if x > 0:
    edge = edge or jump(clean_depth, worldid, i - 1, z, threshold)
  if x < width - 1:
    edge = edge or jump(clean_depth, worldid, i + 1, z, threshold)
  if y > 0:
    edge = edge or jump(clean_depth, worldid, i - width, z, threshold)
  if y < height - 1:
    edge = edge or jump(clean_depth, worldid, i + width, z, threshold)
  return edge


@wp.func
def range_sigma(
  # In:
  coeff: wp.vec3,
  z: float,
) -> float:
  """The range model's noise [m rms] at depth z: sigma0 + k (z - z0)^2 (coeff: sigma0, z0, k)."""
  dz = z - coeff[1]
  return coeff[0] + coeff[2] * dz * dz


@wp.func
def miss_value(
  # In:
  params: SensorParams,
  zfar: float,
) -> float:
  """The depth output's miss value (`settings.MISS_DEPTHS`)."""
  miss = float(0.0)
  if params.miss == wp.static(MISS_DEPTHS["inf"]):
    miss = wp.inf
  elif params.miss == wp.static(MISS_DEPTHS["far"]):
    miss = wp.where(zfar > 0.0, zfar, wp.inf)
  return miss


@wp.func
def dropped(
  # In:
  params: SensorParams,
  clean_depth: wp.array2d[float],
  worldid: int,
  base: int,
  x: int,
  y: int,
  width: int,
  height: int,
  state: wp.uint32,
) -> tuple[bool, wp.uint32]:
  """Whether a valid pixel is dropped: at random (`dropout`), or at a depth edge (`edge_dropout`,
  `at_edge`)."""
  s = state
  out = wp.randf(s) < params.dropout
  if params.edge_dropout > 0.0 and wp.randf(s) < params.edge_dropout:
    out = out or at_edge(clean_depth, worldid, base, x, y, width, height, params.edge_threshold)
  return out, s


@functools.cache
def make_stereo():
  """stereo: camera `cam`'s rows through the active-stereo model (of undistorted perspective
  cameras, `check_cameras`), stored as the output word's depth."""
  camera_ray = camera.make_camera_ray(distortion=False)

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"enable_backward": False, "default_grid_stride": False, "fast_math": True},
  )
  def stereo_pass(
    # In:
    cams: Cameras,
    params: SensorParams,
    clean_depth: wp.array2d[float],
    seed: wp.array1d[wp.int32],
    frame: wp.array1d[int],
    cam: int,
    # Out:
    out: OutputArrays,
  ):
    """Row y of camera `cam` of world w, right to left (`cam < 0` batches `-cam` uniform cams)."""
    uc, y = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c_id = uc - unit * ncam
    else:
      unit = uc
      c_id = cam
    w = camera.launch_world(cams, unit)
    lens = cams.lens[c_id]
    if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_DEPTH)) == 0:
      return
    width = cams.camera_res[c_id][0]
    height = cams.camera_res[c_id][1]
    pix = camera.pixel_at(cams, out, False, w, c_id, 0, y)
    window = camera.frustum(pix)
    # Focal length [pixels] times the baseline: disparity = fb / z.
    # Horizontal disparity: fx [pixels] = W x image plane / window width.
    fb = float(width) * camera.image_plane(lens) / (window[1] - window[0]) * params.baseline
    miss = miss_value(params, lens.zfar)
    nearest = float(wp.inf)  # min over x' > x of x' - d(x')
    for k in range(width):
      x = width - 1 - k
      adr = lens.adr + y * width + x
      z = clean_depth[w, adr]
      value = miss
      if z > 0.0:
        d = fb / z
        hidden = nearest <= float(x) - d  # the right imager sees a nearer point there
        nearest = wp.min(nearest, float(x) - d)
        state = wp.rand_init(seeds.pixel_seed(frame_seed(seed, frame, w), w, adr), wp.static(_DEPTH_STREAM))
        dn = d + wp.randn(state) * params.disparity_noise
        if params.disparity_step > 0.0:
          dn = wp.round(dn / params.disparity_step) * params.disparity_step
        drop, state = dropped(params, clean_depth, w, lens.adr, x, y, width, height, state)
        if not hidden and not drop and dn > 0.0 and z >= params.min_depth and z <= params.max_depth:
          zn = fb / dn
          if wp.isfinite(zn) and zn >= params.min_depth and zn <= params.max_depth:
            if params.radial:
              pix.px = x
              pix.lens.aperture_radius = wp.float32(0.0)
              _origin, _direction, _span, axis = camera_ray(pix, 1, 0, 0)
              zn = zn / -axis[2]
            if out_half(out.half, wp.static(OUT_DEPTH)):
              zn = wp.min(zn, wp.static(_HALF_MAX))
            value = zn
      put1(out, out_half(out.half, wp.static(OUT_DEPTH)), out.table.depth, out.table.depth16, w, adr, value)

  return stereo_pass


@wp.kernel(enable_backward=False)
def range_pass(
  # In:
  cams: Cameras,
  params: SensorParams,
  clean_depth: wp.array2d[float],
  seed: wp.array1d[wp.int32],
  frame: wp.array1d[int],
  cam: int,
  first: int,
  # Out:
  out: OutputArrays,
):
  """Pixel `first + idx` of camera `cam` of world w through the range model, on the depth output's
  own value (any camera; `cam < 0` batches `-cam` uniform-resolution cameras)."""
  uc, idx = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
  else:
    unit = uc
    c_id = cam
  w = camera.launch_world(cams, unit)
  i = first + idx
  lens = cams.lens[c_id]
  if w < 0 or skipped(out, w) or (lens.wants & wp.static(WANT_DEPTH)) == 0:
    return
  width = cams.camera_res[c_id][0]
  adr = lens.adr + i
  z = clean_depth[w, adr]
  value = miss_value(params, lens.zfar)
  if z > 0.0:
    state = wp.rand_init(seeds.pixel_seed(frame_seed(seed, frame, w), w, adr), wp.static(_DEPTH_STREAM))
    zn = z + wp.randn(state) * range_sigma(params.range_noise, z)
    y = i // width
    drop, state = dropped(params, clean_depth, w, lens.adr, i - y * width, y, width, cams.camera_res[c_id][1], state)
    if (
      not drop
      and z >= params.min_depth
      and z <= params.max_depth
      and wp.isfinite(zn)
      and zn > 0.0
      and zn >= params.min_depth
      and zn <= params.max_depth
    ):
      if out_half(out.half, wp.static(OUT_DEPTH)):
        zn = wp.min(zn, wp.static(_HALF_MAX))
      value = zn
  put1(out, out_half(out.half, wp.static(OUT_DEPTH)), out.table.depth, out.table.depth16, w, adr, value)


@wp.kernel
def _advance(
  # In:
  skip: wp.array1d[bool],
  # Out:
  frame: wp.array1d[int],
):
  """One more sensor frame of world w unless it is skipped (wraps at 2^30 before int32 overflow)."""
  w = wp.tid()
  if not skip[w % skip.shape[0]]:
    frame[w] = (frame[w] + 1) & wp.static((1 << 30) - 1)


@wp.kernel
def _reset(
  # In:
  mask: wp.array1d[bool],
  # Out:
  frame: wp.array1d[int],
):
  """Restarts the sensor frame of the masked worlds (all with an empty mask)."""
  w = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    frame[w] = 0


def defaults(settings: RenderSettings) -> dict[str, tuple[float, ...]]:
  """The settings' row of each per-world field (`PER_WORLD_FIELDS`)."""
  s = settings.sensor
  return {"sensor.noise": (s.full_well, s.read_noise), "sensor.vignette": s.vignette, "sensor.response": s.response}


def params(settings: RenderSettings) -> SensorParams:
  """The runtime parameters of `settings`."""
  s, depth = settings.sensor, settings.outputs.depth
  p = SensorParams()
  p.rolling_shutter = 0.0 if s.ray_rolling_shutter else float(s.rolling_shutter)
  p.motion_blur = float(s.motion_blur)
  p.noise = s.noise
  p.levels = float(2**s.bits - 1) if s.bits > 0 else 0.0
  p.stereo = s.depth == "stereo"
  p.baseline = float(s.baseline)
  p.disparity_noise = float(s.disparity_noise)
  p.disparity_step = float(s.disparity_step)
  p.range_noise = wp.vec3(*s.range_noise)
  p.min_depth = float(s.min_depth)
  p.max_depth = float(s.max_depth)
  p.dropout = float(s.dropout)
  p.edge_dropout = float(s.edge_dropout)
  p.edge_threshold = float(s.edge_threshold)
  p.miss = MISS_DEPTHS[depth.miss] if depth is not None else 0
  p.radial = depth is not None and depth.convention == "radial"
  p.tone_mapper = TONE_MAPPERS[settings.post.tone_mapper]
  p.manual_exposure = float(exposure_from_ev100(settings.exposure.render_ev100()))
  p.prnu_sigma = float(s.prnu_sigma)
  p.dsnu_sigma = float(s.dsnu_sigma)
  p.bayer = BAYER_PATTERNS[s.bayer]
  p.jpeg_quality = s.jpeg_quality
  return p


@final
class Sensor:
  """The sensor pass of a Renderer (allocated while an effect or the post anti-aliasing is on).

  Memory: 8 B per pixel (the clean color, display-linear float16 + alpha) with a color effect or
  the post anti-aliasing (its anti-aliased colors), 1 B per pixel with the post anti-aliasing (its
  marks), 4 B per pixel (the clean depth) with a depth model, 16 B per `MOTION_TILE`-square tile
  with rolling shutter or motion blur (the tile motions), and one int per world. The color pass
  reads the display in place (no copy) when no effect reads a neighbour (noise, vignette and
  response alone).
  """

  def __init__(self, device: wp.Device, nworld: int, sizes: Sequence[tuple[int, int]]) -> None:
    """The pass of `nworld` worlds of cameras of `sizes` ((width, height) each) on `device`."""
    self.device = device
    self.nworld = nworld
    self.sizes = list(sizes)
    self.total = sum(w * h for w, h in self.sizes)
    self.tile_adr = [sum(tile_count(*size) for size in self.sizes[:cam]) for cam in range(len(self.sizes))]
    self.ntile = sum(tile_count(*size) for size in self.sizes)
    self.frame: wp.array[int, [int]] = wp.zeros(nworld, dtype=int, device=device)
    self._no_clean: wp.array[wp.vec4h, [int, int]] = wp.zeros((1, 1), dtype=wp.vec4h, device=device)
    self._no_clean_hdr: wp.array[wp.vec4, [int, int]] = wp.zeros((1, 1), dtype=wp.vec4, device=device)
    self._no_clean_depth: wp.array[float, [int, int]] = wp.zeros((1, 1), dtype=float, device=device)
    self._no_marked: wp.array[wp.uint8, [int, int]] = wp.zeros((1, 1), dtype=wp.uint8, device=device)
    self._no_cfa: wp.array[float, [int, int]] = wp.zeros((1, 1), dtype=float, device=device)
    self._no_jpeg_buf: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self.clean: wp.array[wp.vec4h, [int, int]] = self._no_clean
    self.clean_hdr: wp.array[wp.vec4, [int, int]] = self._no_clean_hdr
    self.clean_depth: wp.array[float, [int, int]] = self._no_clean_depth
    self.marked: wp.array[wp.uint8, [int, int]] = self._no_marked
    self._cfa: wp.array[float, [int, int]] = self._no_cfa
    self._jpeg_buf: wp.array[wp.vec3, [int, int]] = self._no_jpeg_buf
    self._q_luma: wp.array[float, [int]] | None = None
    self._q_chroma: wp.array[float, [int]] | None = None
    self._jpeg_quality: int = 0
    self._no_mask = wp.zeros(0, dtype=bool, device=device)
    self._no_motion = wp.zeros((1, 1), dtype=wp.vec2, device=device)
    self._no_exposed: wp.array[wp.vec3, [int, int]] = wp.zeros((0, 0), dtype=wp.vec3, device=device)
    self._manual_exposure: wp.array[float, [int]] = wp.ones(1, dtype=float, device=device)
    self._no_scale: wp.array[float, [int, int]] = wp.ones((1, max(len(self.sizes), 1)), dtype=float, device=device)
    self._no_env = EnvironmentArrays()
    self._no_lut_table: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self._no_lut_indices: wp.array[int, [int]] = wp.array([-1], dtype=wp.int32, device=device)
    self._no_lut_params: wp.array[lut_lib.Lut3DParams, [1]] = wp.zeros(1, dtype=lut_lib.Lut3DParams, device=device)
    self.tiles: wp.array[wp.vec2, [int, int]] = self._no_motion
    self.near: wp.array[wp.vec2, [int, int]] = self._no_motion
    # The 8-bit sRGB decode table (`decode_display`): 1 KB.
    self.srgb8: wp.array[float, [int]] = wp.array(color.srgb_to_linear(np.arange(256) / 255.0), dtype=float, device=device)
    self.params = SensorParams()
    self.color_on = False
    self.pixel_color_on = False
    self.isp_on = False
    self.has_hdr = False
    self.reads_motion = False
    self.antialias = False
    self.depth_on = False
    self.deferred_on = False
    self.lut_fused = False

  def configure(
    self,
    settings: RenderSettings,
    *,
    per_world: bool,
    noise_per_world: bool = False,
    deferred_on: bool | None = None,
  ) -> None:
    """Takes the settings' parameters and allocates the buffers of the effects that are on
    (`per_world`: a per-world sensor field is declared: the color effects run, their per-world
    values deciding; `noise_per_world`: `sensor.noise` is declared per world so shot/read noise
    is active even under default settings)."""
    self.params = params(settings)
    if noise_per_world:
      self.params.noise = True
    self._manual_exposure.assign([self.params.manual_exposure])
    s = settings.sensor
    self.reads_motion = s.reads_motion()
    self.pixel_color_on = (
      self.reads_motion
      or s.noise
      or s.bits > 0
      or any(s.vignette)
      or s.response != IDENTITY_RESPONSE
      or s.prnu_sigma > 0.0
      or s.dsnu_sigma > 0.0
      or per_world
    )
    self.isp_on = s.bayer != "off" or s.jpeg_quality > 0
    self.color_on = self.pixel_color_on or self.isp_on
    self.antialias = settings.aa.fxaa_enabled()
    self.depth_on = s.depth != "off"
    self.deferred_on = settings.deferred_display() if deferred_on is None else deferred_on
    self.has_hdr = self.deferred_on or (settings.written_outputs().hdr is not None)
    if not self.reads_motion:  # freed while the motion effects are off
      self.tiles = self.near = self._no_motion
    elif self.tiles is self._no_motion:  # the first configuration that needs them
      self.tiles = wp.zeros((self.nworld, self.ntile), dtype=wp.vec2, device=self.device)
      self.near = wp.zeros((self.nworld, self.ntile), dtype=wp.vec2, device=self.device)
    shape = (self.nworld, self.total)
    self._configure_buffers(shape)

  def _configure_buffers(self, shape: tuple[int, int]) -> None:
    """Allocates active sensor scratch buffers and releases disabled ones back to `(1, 1)`."""
    if self.depth_on:
      if self.clean_depth is self._no_clean_depth or self.clean_depth.shape != shape:
        self.clean_depth = wp.zeros(shape, dtype=float, device=self.device)
    else:
      self.clean_depth = self._no_clean_depth
    if self.pixel_color_on and self.has_hdr and (self.reads_motion or self.antialias):
      self._clean_hdr()
    else:
      self.clean_hdr = self._no_clean_hdr
    if self.antialias or (self.pixel_color_on and self.reads_motion and not self.has_hdr):
      self._clean()
    else:
      self.clean = self._no_clean
    if self.antialias:
      if self.marked is self._no_marked or self.marked.shape != shape:
        self.marked = wp.zeros(shape, dtype=wp.uint8, device=self.device)
    else:
      self.marked = self._no_marked
    if self.params.bayer > 0:
      if self._cfa is self._no_cfa or self._cfa.shape != shape:
        self._cfa = wp.zeros(shape, dtype=float, device=self.device)
    else:
      self._cfa = self._no_cfa
    if self.params.jpeg_quality > 0:
      if self._jpeg_buf is self._no_jpeg_buf or self._jpeg_buf.shape != shape:
        self._jpeg_buf = wp.zeros(shape, dtype=wp.vec3, device=self.device)
      if self._jpeg_quality != self.params.jpeg_quality:
        self._q_luma, self._q_chroma = isp.jpeg_quant_tables(self.params.jpeg_quality, self.device)
        self._jpeg_quality = self.params.jpeg_quality
    else:
      self._jpeg_buf = self._no_jpeg_buf

  def _launch_pix(
    self, kernel: wp.Kernel, nunit: int, n: int, inputs: list[object], outputs: list[object]
  ) -> None:
    """Launches a `(nunit, npix)` pixel kernel banded across CPU cores (`launch_bands`)."""
    dev = self.device

    def band(a: int, b: int) -> None:
      wp.launch(kernel, dim=(nunit, b - a), inputs=[*inputs, a], outputs=outputs, device=dev)

    launch_bands(
      kernel.module,
      device=dev,
      n=n,
      launch=band,
      min_band=_SENSOR_BAND,
      per_core=_SENSOR_BANDS_PER_CORE,
    )

  def _run_color(  # noqa: PLR0913  # sensor color pass inputs
    self,
    out: OutputArrays,
    cams: Cameras,
    *,
    motion: AnyDeviceArray,
    per_world: list[AnyDeviceArray],
    seed: wp.array[wp.int32, [1]],
    active_handoff: deferred.DeferredHandoff | None,
    exposure: wp.array[float, [int]] | None,
    nunit: int,
    use_hdr: bool,
  ) -> None:
    """Runs the per-camera (or uniform multi-camera) linear HDR or display sensor color pass."""
    p = self.params
    direct = not self.reads_motion
    ncam = len(self.sizes)
    uniform = ncam >= 2 and all(sz == self.sizes[0] for sz in self.sizes)
    cam_jobs = (
      [(-ncam, self.sizes[0][0], self.sizes[0][1], tile_count(*self.sizes[0]), nunit * ncam)]
      if uniform
      else [(cam, w, h, self.tile_adr[cam], nunit) for cam, (w, h) in enumerate(self.sizes)]
    )
    for cam_arg, width, height, t_adr, n_rows in cam_jobs:
      npix = width * height
      if self.reads_motion:
        self._tiles(out, cams, motion, cam_arg, nunit)
      if use_hdr:
        has_deferred = active_handoff is not None
        if active_handoff is not None:
          exposed, exp_arr, scale, env, graded = (
            active_handoff.exposed,
            active_handoff.exposure,
            active_handoff.scale,
            active_handoff.env,
            active_handoff.graded,
          )
          active_lut = active_handoff.lut
        else:
          exposed, exp_arr, scale, env, graded = (
            self._no_exposed,
            exposure if exposure is not None else self._manual_exposure,
            self._no_scale,
            self._no_env,
            False,
          )
          active_lut = None
        if active_lut is not None and active_lut.enabled and active_lut.table is not None:
          lut_table, lut_indices, lut_params = active_lut.table, active_lut.world_indices, active_lut.params
          self.lut_fused = True
        else:
          lut_table, lut_indices, lut_params = self._no_lut_table, self._no_lut_indices, self._no_lut_params
        if not direct:
          self._clean_hdr()
          self._launch_pix(
            _make_refresh_hdr(),
            n_rows,
            npix,
            [out, cams, exposed, exp_arr, scale, cam_arg, int(has_deferred)],
            [self.clean_hdr],
          )
        hdr_inputs: list[object] = [
          cams,
          p,
          self.clean_hdr,
          exposed,
          exp_arr,
          scale,
          env,
          lut_table,
          lut_indices,
          lut_params,
          motion,
          self.near,
          *per_world,
          seed,
          self.frame,
          cam_arg,
          t_adr,
          int(direct),
          int(has_deferred),
          int(graded),
        ]
        self._launch_pix(_make_color_hdr(), n_rows, npix, hdr_inputs, [out])
      else:
        if not direct:
          self._clean()
          self._launch_pix(
            _make_refresh(), n_rows, npix, [out, cams, p, cam_arg, self.srgb8, 0], [self.clean, self.clean_depth]
          )
        color_inputs: list[object] = [
          cams,
          p,
          self.clean,
          motion,
          self.near,
          *per_world,
          seed,
          self.frame,
          cam_arg,
          t_adr,
          self.srgb8,
          int(direct),
        ]
        self._launch_pix(_make_color(), n_rows, npix, color_inputs, [out])

  def run(  # noqa: C901, PLR0913, PLR0915  # sensor & FXAA pass orchestrator
    self,
    out: OutputArrays,
    cams: Cameras,
    *,
    seed: wp.array[wp.int32, [1]],
    motion: AnyDeviceArray | None,
    world: Mapping[str, AnyDeviceArray],
    skip: wp.array[bool, [int]],
    handoff: deferred.DeferredHandoff | None = None,
    exposure: wp.array[float, [int]] | None = None,
  ) -> None:
    """The pass over the frame's final outputs (`world`: the per-world tables by `PER_WORLD_FIELDS`
    name; `handoff`: optional deferred-display HDR state from `Imaging.run`; `exposure`: per-world
    exposure table for non-deferred HDR)."""
    motion = self._no_motion if motion is None else motion
    p, dev = self.params, self.device
    nunit = cams.worlds.shape[0] or self.nworld
    use_hdr = bool(out.bits & OUT_HDR)
    active_handoff = handoff if use_hdr and self.deferred_on else None
    self.lut_fused = False
    ncam = len(self.sizes)
    batched_aa = self.antialias and ncam >= 2 and all(sz == self.sizes[0] for sz in self.sizes)

    if self.antialias:
      if self.pixel_color_on and use_hdr and active_handoff is not None and active_handoff.exposed.shape[0] > 0:
        self._clean_hdr()
        if batched_aa:
          self._run_batched_aa_hdr(out, cams, active_handoff.exposed, nunit, ncam)
        else:
          for cam, (width, height) in enumerate(self.sizes):
            npix = width * height
            self._launch_pix(
              aa_filter_hdr,
              nunit,
              npix,
              [out, cams, p, active_handoff.exposed, cam, self.srgb8],
              [self.clean_hdr, self.marked],
            )
            self._launch_pix(aa_write_hdr, nunit, npix, [cams, self.clean_hdr, cam], [self.marked, active_handoff.exposed])
      elif not (self.pixel_color_on and use_hdr):
        if batched_aa:
          self._run_batched_aa(out, cams, nunit, ncam)
        else:
          for cam, (width, height) in enumerate(self.sizes):
            npix = width * height
            self._launch_pix(aa_filter, nunit, npix, [out, cams, p, cam, self.srgb8], [self.clean, self.marked])
            self._launch_pix(aa_write, nunit, npix, [cams, self.clean, cam], [self.marked, out])

    if self.pixel_color_on:
      per_world = [world[name] for name in PER_WORLD_FIELDS]
      self._run_color(
        out,
        cams,
        motion=motion,
        per_world=per_world,
        seed=seed,
        active_handoff=active_handoff,
        exposure=exposure,
        nunit=nunit,
        use_hdr=use_hdr,
      )
      if self.antialias and use_hdr and (active_handoff is None or active_handoff.exposed.shape[0] == 0):
        if batched_aa:
          self._run_batched_aa(out, cams, nunit, ncam)
        else:
          for cam, (width, height) in enumerate(self.sizes):
            npix = width * height
            self._launch_pix(aa_filter, nunit, npix, [out, cams, p, cam, self.srgb8], [self.clean, self.marked])
            self._launch_pix(aa_write, nunit, npix, [cams, self.clean, cam], [self.marked, out])

    if self.isp_on or self.depth_on:
      uniform = ncam >= 2 and all(sz == self.sizes[0] for sz in self.sizes)
      if uniform:
        w0, h0 = self.sizes[0]
        npix0 = w0 * h0
        n_rows = nunit * ncam
        if self.isp_on:
          self._run_isp(out, cams, -ncam, w0, h0, nunit)
        if self.depth_on:
          self._launch_pix(
            _make_refresh(), n_rows, npix0, [out, cams, p, -ncam, self.srgb8, 1], [self.clean, self.clean_depth]
          )
          depth_inputs: list[object] = [cams, p, self.clean_depth, seed, self.frame, -ncam]
          if p.stereo:
            wp.launch(make_stereo(), dim=(n_rows, h0), inputs=depth_inputs, outputs=[out], device=dev)
          else:
            self._launch_pix(range_pass, n_rows, npix0, depth_inputs, [out])
      else:
        for cam, (width, height) in enumerate(self.sizes):
          npix = width * height
          if self.isp_on:
            self._run_isp(out, cams, cam, width, height, nunit)
          if self.depth_on:
            self._launch_pix(
              _make_refresh(), nunit, npix, [out, cams, p, cam, self.srgb8, 1], [self.clean, self.clean_depth]
            )
            depth_inputs = [cams, p, self.clean_depth, seed, self.frame, cam]
            if p.stereo:
              wp.launch(make_stereo(), dim=(nunit, height), inputs=depth_inputs, outputs=[out], device=dev)
            else:
              self._launch_pix(range_pass, nunit, npix, depth_inputs, [out])
    wp.launch(_advance, dim=self.nworld, inputs=[skip], outputs=[self.frame], device=dev)

  def _run_batched_aa(self, out: OutputArrays, cams: Cameras, nunit: int, ncam: int) -> None:
    """Runs FXAA across all `ncam` uniform-resolution cameras in 1 filter + 1 write launch."""
    w0, h0 = self.sizes[0]
    npix0 = w0 * h0
    n_uc = nunit * ncam
    p, dev = self.params, self.device

    def _launch_all(kernel: wp.Kernel, inputs: list[object], outputs: list[object]) -> None:
      def band(a: int, b: int) -> None:
        wp.launch(kernel, dim=(n_uc, b - a), inputs=[*inputs, a], outputs=outputs, device=dev)

      launch_bands(
        kernel.module,
        device=dev,
        n=npix0,
        launch=band,
        min_band=_SENSOR_BAND,
        per_core=_SENSOR_BANDS_PER_CORE,
      )

    _launch_all(aa_filter, [out, cams, p, -ncam, self.srgb8], [self.clean, self.marked])
    _launch_all(aa_write, [cams, self.clean, -ncam], [self.marked, out])

  def _run_batched_aa_hdr(
    self, out: OutputArrays, cams: Cameras, exposed: wp.array[wp.vec3, [int, int]], nunit: int, ncam: int
  ) -> None:
    """Runs pre-sensor HDR FXAA over all `ncam` uniform-res cameras in 1 filter + 1 write."""
    w0, h0 = self.sizes[0]
    npix0 = w0 * h0
    n_uc = nunit * ncam
    p, dev = self.params, self.device

    def _launch_all(kernel: wp.Kernel, inputs: list[object], outputs: list[object]) -> None:
      def band(a: int, b: int) -> None:
        wp.launch(kernel, dim=(n_uc, b - a), inputs=[*inputs, a], outputs=outputs, device=dev)

      launch_bands(
        kernel.module,
        device=dev,
        n=npix0,
        launch=band,
        min_band=_SENSOR_BAND,
        per_core=_SENSOR_BANDS_PER_CORE,
      )

    _launch_all(aa_filter_hdr, [out, cams, p, exposed, -ncam, self.srgb8], [self.clean_hdr, self.marked])
    _launch_all(aa_write_hdr, [cams, self.clean_hdr, -ncam], [self.marked, exposed])

  def _clean(self) -> None:
    """Allocates the clean color on its first use (the color effects' copy, the post
    anti-aliasing's colors: one buffer, `aa_write` done before the copy)."""
    if self.clean is self._no_clean or self.clean.shape != (self.nworld, self.total):
      self.clean = wp.zeros((self.nworld, self.total), dtype=wp.vec4h, device=self.device)

  def _clean_hdr(self) -> None:
    """Allocates the clean linear HDR color on its first use."""
    if self.clean_hdr is self._no_clean_hdr or self.clean_hdr.shape != (self.nworld, self.total):
      self.clean_hdr = wp.zeros((self.nworld, self.total), dtype=wp.vec4, device=self.device)

  def _run_isp(self, out: OutputArrays, cams: Cameras, cam: int, width: int, height: int, nunit: int) -> None:
    """Optional Bayer CFA mosaic/demosaic and batched 8x8 DCT JPEG compression (`cam < 0` batches
    `-cam` uniform-resolution cameras into 1 launch per stage)."""
    p, dev = self.params, self.device
    n_rows = nunit * (-cam) if cam < 0 else nunit
    if p.bayer > 0:
      dim = (n_rows, width * height)
      wp.launch(isp.bayer_mosaic_flat, dim=dim, inputs=[out, cams, cam, p.bayer, self.srgb8], outputs=[self._cfa], device=dev)
      wp.launch(isp.bayer_demosaic_flat, dim=dim, inputs=[cams, self._cfa, cam, p.bayer], outputs=[out], device=dev)
    if p.jpeg_quality > 0 and self._q_luma is not None and self._q_chroma is not None:
      nblocks = ((width + 7) // 8) * ((height + 7) // 8)
      wp.launch(
        isp.jpeg_8x8_flat,
        dim=(n_rows, nblocks),
        inputs=[cams, cam, self._q_luma, self._q_chroma, self.srgb8],
        outputs=[self._jpeg_buf, out],
        device=dev,
      )

  def _tiles(self, out: OutputArrays, cams: Cameras, motion: AnyDeviceArray, cam: int, nunit: int) -> None:
    """Camera `cam`'s tile motions and maxima (`cam < 0` batches `-cam` uniform cameras)."""
    if cam < 0:
      ncam = -cam
      nt = tile_count(*self.sizes[0])
      dim = (nunit * ncam, nt)
      adr = nt
    else:
      dim = (nunit, tile_count(*self.sizes[cam]))
      adr = self.tile_adr[cam]
    dev = self.device
    wp.launch(tile_max, dim=dim, inputs=[cams, out, motion, cam, adr], outputs=[self.tiles], device=dev)
    wp.launch(neighbour_max, dim=dim, inputs=[cams, out, self.tiles, cam, adr], outputs=[self.near], device=dev)

  def reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Restarts the noise sequence of the masked worlds (None: all)."""
    wp.launch(
      _reset, dim=self.nworld, inputs=[self._no_mask if worlds is None else worlds], outputs=[self.frame], device=self.device
    )


def check_cameras(settings: RenderSettings, *, perspective: bool) -> None:
  """Raises ValueError for the stereo depth model on cameras that are not all undistorted
  perspective pinholes (`perspective`; ray bundles, orthographic, fisheye and distorted cameras
  have no rectified stereo pair whose rows are epipolar lines). The range model takes any camera."""
  if settings.sensor.depth == "stereo" and not perspective:
    raise ValueError(f"sensor.depth={settings.sensor.depth!r} models a rectified pair of undistorted perspective cameras")
