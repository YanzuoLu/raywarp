"""Automatic exposure per camera image (`settings.Exposure`; Filament §8.1.4), all on the device:
no host readback, graph-capturable, per-world state.

1. `meter`: each image's scene luminance (the source's exposed color divided by the manual
   exposure it carries), on the centre pixels of a grid of at least METER_SAMPLES cells
   (`meter_stride`), into a 256-bin EV100 histogram, weighted by the metering mode (integer
   weights 0..64: the sums are order independent, so a frame always meters the same; pixels of
   zero luminance, e.g. misses without an environment, carry no signal and are skipped). One block
   of `BLOCK` threads takes `BLOCK x PIXELS_PER_THREAD` cells of one image and accumulates a
   shared-memory histogram (`wp.tile_scatter_add`), then adds it to the image's global row once:
   one global atomic per bin and block, whatever the image content.
2. `_solve`: per (world, camera), the weighted mean EV of the bins between the `low` and `high`
   fractions of the weight (fractional bins at both ends) shown at the key, raised by the
   highlight protection (`protection`: a continuous function of the bright area, at most
   `_HIGHLIGHT_STOPS`), minus the compensation, clamped to [min_ev, max_ev]. Then, by
   `Exposure.adaptation` ("locked" keeps the EV, "continuous" follows the target at rate
   speed_up / speed_down (1 - exp(-frame_time speed)), "per_frame" takes it); a reset or first
   camera frame takes the target directly. Writes the factor the source's exposed colors are
   scaled by (2^-EV / the world's manual exposure; the camera's compensation is kept) and clears
   the histogram for the next frame. An image with no weighted pixel takes the manual EV on its
   first frame (a locked view then meters again on its next frame) and later keeps its EV, or
   takes the manual one per frame.

The display runs after `_solve` in the same frame, so every frame, the first included, shows at
its own exposure. A locked view that has its EV skips the metering (no cost per frame).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, final

import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.post.exposure import source
from raywarp.core.post.exposure.source import Source, fetch_raw
from raywarp.core.post.grading import color
from raywarp.settings.imaging import ADAPTATION, METERING

if TYPE_CHECKING:
  from raywarp.settings.imaging import Exposure

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4})

# Histogram bins and their EV100 range.
BINS: Final = 256
EV_LO: Final = -8.0
EV_HI: Final = 24.0
# Threads per metering block and pixels each thread meters.
BLOCK: Final = 256
PIXELS_PER_THREAD: Final = 16
# Pixels metered per image, at least: an image is metered on the centres of `meter_stride` x
# `meter_stride` cells (stride 1 below 4 x this). 128^2 samples put a 1/8 EV bin's share of the
# histogram within 1 % (binomial, any percentile), and the meter reads 1/16 of a 512^2 image.
METER_SAMPLES: Final = 1 << 14
# Largest integer pixel weight.
WEIGHT_MAX: Final = 64
# EV100 = log2(L x S / K) with S = 100, K = 12.5 (the reflected-light meter equation).
_METER_SCALE: Final = 100.0 / 12.5
# The exposed luminance of the metered luminance at its own EV100: 2^-EV100 L = K / S.
_METER_KEY: Final = 12.5 / 100.0
# The histogram band: the fractions of the weighted pixel count below / above which pixels are
# not metered (Unreal's default 10-90 %: a hot pixel or the sun disc does not darken the frame).
_LOW: Final = 0.1
_HIGH: Final = 0.9
# The highlight protection (`protection`): the pixels that would show above _WHITE (exposed
# luminance; PBR Neutral 0.96, i.e. clipped) darken the exposure by their mean overshoot in stops,
# scaled by a smoothstep of their weighted share of the frame from _AREA_LO to _AREA_HI, by at
# most _HIGHLIGHT_STOPS. A small bright area (a lamp, the sun disc, a specular highlight) is
# allowed to clip; a large one (a sunlit floor) keeps some texture; a window never crushes the
# room it lights. The percentile pairs used before (the brightest 5 % at <= 2.0 and 20 % at <=
# 0.9, up to 3 stops) metered interiors with a bright window 1.3 stops too dark (country kitchen:
# mean 45/255 against 105 with the window out of view) and, since a percentile jumps across the
# gap of a two-level histogram (room / window), made the exposure jump frame to frame (bedroom
# tour: +/- 6-8 / 255, max 30). Every term here is continuous in the image: the share and the
# overshoot use fractional bins, and the ramp starts at 0.
_WHITE: Final = 2.0
_AREA_LO: Final = 0.02
_AREA_HI: Final = 0.12
_HIGHLIGHT_STOPS: Final = 1.0
# Continuous histogram skewness compensation (`histogram_ev`): right-skewed high-contrast frames
# (dark background/velvet with a bright metallic subject or sunlit banners) shift EV up to protect
# highlights by at most `_SKEW_DARKEN_MAX`, while left-skewed high-key frames (bright snow/sky with
# dark silhouettes) shift EV down by at most `_SKEW_BRIGHTEN_MAX` so white snow does not turn grey.
# Uniform and symmetric histograms have zero skew (`upper == lower`) and are unchanged.
_SKEW_GAIN: Final = 0.5
_SKEW_BRIGHTEN_MAX: Final = 0.5
_SKEW_DARKEN_MAX: Final = 1.0
_SKEW_EPS: Final = 0.25
_SKEW_SQRT_EPS: Final = math.sqrt(_SKEW_EPS)
# Smooth low-light (night / moody interior) perceptual roll-off below EV 0: for `base_ev < 0`,
# `base_ev -> -_DARK_FLOOR * (-base_ev) / (_DARK_FLOOR - base_ev)` (C^1 at EV 0 with unit slope,
# strictly monotone, asymptotically bounded by `-_DARK_FLOOR` stops so dark/night scenes stay
# dark instead of amplifying +2.5..+6 EV into daytime).
_DARK_FLOOR: Final = 1.5
# Adaptation rates [1/s] to brighter / darker scenes (Unreal's defaults).
_SPEED_UP: Final = 3.0
_SPEED_DOWN: Final = 1.0
# Radius of the spot and scale of the centre weighting, a fraction of half the image height.
_SPOT: Final = 0.2


@wp.struct
class Metering:
  """The runtime metering settings (`settings.Exposure`).

  Attributes:
    mode: `settings.imaging.METERING` id.
    low, high: the histogram's rejected fractions.
    key: log2(key / 0.125) [EV]: the metered mean shows at `Exposure.key`.
    white: log2(_WHITE / 0.125) [EV]: a pixel this far above the exposure's EV clips.
    area_lo, area_hi: the bright share's ramp (`_AREA_LO`, `_AREA_HI`).
    highlight_stops: most the highlight protection darkens [EV].
    compensation, min_ev, max_ev: [EV].
    adaptation: `settings.imaging.ADAPTATION` id.
    rate_up, rate_down: 1 - exp(-frame_time x speed).
    spot: the spot radius / centre scale (fraction of half the image height).
  """

  mode: int
  low: float
  high: float
  key: float
  white: float
  area_lo: float
  area_hi: float
  highlight_stops: float
  compensation: float
  min_ev: float
  max_ev: float
  adaptation: int
  rate_up: float
  rate_down: float
  spot: float


@wp.func
def ev_bin(
  # In:
  luminance: float,
) -> int:
  """The histogram bin of scene luminance `luminance` (<= 0 or non-finite: bin 0)."""
  if not (luminance > 0.0) or not wp.isfinite(luminance):
    return 0
  ev = wp.log2(luminance * wp.static(_METER_SCALE))
  b = int(wp.floor((ev - wp.static(EV_LO)) * wp.static(BINS / (EV_HI - EV_LO))))
  return wp.clamp(b, 0, wp.static(BINS - 1))


@wp.func
def weight(
  # In:
  m: Metering,
  x: int,
  y: int,
  width: int,
  height: int,
) -> int:
  """Integer metering weight (0..WEIGHT_MAX) of pixel (x, y)."""
  if m.mode == wp.static(METERING["average"]):
    return wp.static(WEIGHT_MAX)
  half = 0.5 * float(height)
  dx = (float(x) + 0.5 - 0.5 * float(width)) / half
  dy = (float(y) + 0.5 - half) / half
  r = wp.sqrt(dx * dx + dy * dy) / m.spot
  if m.mode == wp.static(METERING["spot"]):
    return wp.where(r <= 1.0, wp.static(WEIGHT_MAX), 0)
  # Centre-weighted: a Gaussian of the radius, never below 1 (the whole frame still counts).
  return wp.max(int(wp.round(float(wp.static(WEIGHT_MAX)) * wp.exp(-0.5 * r * r))), 1)


@wp.kernel
def meter(
  # In:
  src: Source,
  m: Metering,
  cam: int,
  width: int,
  height: int,
  stride: int,
  ncam: int,
  valid: wp.array2d[wp.int32],
  # Out:
  histogram: wp.array2d[wp.int32],
):
  """One block of one image's metered cells: its shared histogram, then one atomic add per bin
  (nothing for a locked view that has its EV; launch_tiled over (launch units, blocks), block
  `BLOCK`; pass `cam = -1` to batch all `ncam` uniform-resolution cameras over
  `(nunit * ncam, blocks)`)."""
  row_id, block, lane = wp.tid()
  if cam < 0:
    unit = row_id // ncam
    c_id = row_id - unit * ncam
  else:
    unit = row_id
    c_id = cam
  w = source.unit_world(src, unit)
  if w < 0 or source.is_skipped(src, w) or (src.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return  # a hole/skipped world or non-RGB camera (uniform across the block)
  if locked(m, valid, w, c_id):
    return  # locked view already metered (uniform across the block)
  bins = wp.tile_zeros(shape=wp.static(BINS), dtype=wp.int32, storage="shared")
  cols = (width + stride - 1) // stride
  ncell = cols * ((height + stride - 1) // stride)
  first = block * wp.static(BLOCK * PIXELS_PER_THREAD)
  # Threads of the block (BLOCK on CUDA; one lane on the CPU, which then walks every pixel).
  lanes = wp.block_dim()
  iters = wp.static(BLOCK * PIXELS_PER_THREAD) // lanes
  for k in range(iters):
    c = first + k * lanes + lane
    b = int(0)
    wgt = int(0)
    if c < ncell:
      # The cell's centre pixel (clamped into a partial last cell).
      cy = c // cols
      x = wp.min((c - cy * cols) * stride + stride // 2, width - 1)
      y = wp.min(cy * stride + stride // 2, height - 1)
      lum = color.luminance(fetch_raw(src, w, c_id, y * width + x))
      # Pixels without finite positive light (a miss without environment or +Inf) are not metered.
      if lum > 0.0 and wp.isfinite(lum):
        b = ev_bin(lum)
        wgt = weight(m, x, y, width, height)
    wp.tile_scatter_add(bins, b, wgt, wgt > 0)
  wp.tile_atomic_add(histogram[w * ncam + c_id], bins)


@wp.func
def histogram_ev(
  # In:
  m: Metering,
  histogram: wp.array2d[wp.int32],
  row: int,
) -> wp.vec2:
  """(mean EV100 of the metered bins, total weight of the row) of a histogram row (fractional
  bins at the band's ends; mean 0 for an empty row)."""
  total = float(0.0)
  for b in range(wp.static(BINS)):
    total += float(histogram[row, b])
  lo = total * m.low
  hi = total * m.high
  below = float(0.0)
  num = float(0.0)
  den = float(0.0)
  for b in range(wp.static(BINS)):
    c = float(histogram[row, b])
    # The part of this bin between the cumulative counts lo and hi.
    take = wp.max(wp.min(below + c, hi) - wp.max(below, lo), 0.0)
    num += take * (wp.static(EV_LO) + (float(b) + 0.5) * wp.static((EV_HI - EV_LO) / BINS))
    den += take
    below += c
  # The band holds (high - low) of the weight: below 1 for a lone metered pixel of weight 1.
  if not (den > 0.0):
    return wp.vec2(0.0, total)
  inv_den = 1.0 / wp.max(den, 1.0e-30)
  mu = num * inv_den
  below = float(0.0)
  pos_var = float(0.0)
  neg_var = float(0.0)
  for b in range(wp.static(BINS)):
    c = float(histogram[row, b])
    take = wp.max(wp.min(below + c, hi) - wp.max(below, lo), 0.0)
    if take > 0.0:
      ev_b = wp.static(EV_LO) + (float(b) + 0.5) * wp.static((EV_HI - EV_LO) / BINS)
      d = ev_b - mu
      if d > 0.0:
        pos_var += take * d * d
      else:
        neg_var += take * d * d
    below += c
  upper = wp.sqrt(pos_var * inv_den + wp.static(_SKEW_EPS)) - wp.static(_SKEW_SQRT_EPS)
  lower = wp.sqrt(neg_var * inv_den + wp.static(_SKEW_EPS)) - wp.static(_SKEW_SQRT_EPS)
  skew_adj = wp.clamp(
    wp.static(_SKEW_GAIN) * (upper - lower),
    wp.static(-_SKEW_BRIGHTEN_MAX),
    wp.static(_SKEW_DARKEN_MAX),
  )
  return wp.vec2(mu + skew_adj, total)


@wp.func
def locked(
  # In:
  m: Metering,
  valid: wp.array2d[wp.int32],
  w: int,
  cam: int,
) -> bool:
  """Whether view (w, cam) keeps its metered EV this frame (locked adaptation, already metered on a
  lit frame; `valid == 2` means an unlit/empty attempt that re-meters when lit)."""
  return m.adaptation == wp.static(ADAPTATION["locked"]) and valid[w, cam] == 1


@wp.func
def protection(
  # In:
  m: Metering,
  histogram: wp.array2d[wp.int32],
  row: int,
  total: float,
  ev: float,
) -> float:
  """How far [EV] the highlight protection darkens exposure `ev` of a histogram row of weight
  `total` (`_WHITE`, `_AREA_LO`, `_AREA_HI`): the mean overshoot of the clipped weight times a
  smoothstep of its share, at most highlight_stops (fractional bins: continuous in `ev` and in
  the image)."""
  width = wp.static((EV_HI - EV_LO) / BINS)
  clip = ev + m.white
  share = float(0.0)
  over = float(0.0)
  for b in range(wp.static(BINS)):
    lo = wp.static(EV_LO) + float(b) * width
    part = wp.clamp((lo + width - clip) / width, 0.0, 1.0)
    if part > 0.0:
      c = float(histogram[row, b]) * part
      share += c
      over += c * (0.5 * (wp.max(lo, clip) + lo + width) - clip)
  if not (share > 0.0):
    return 0.0
  t = wp.clamp((share / total - m.area_lo) / (m.area_hi - m.area_lo), 0.0, 1.0)
  return wp.min(over / share, m.highlight_stops * t * t * (3.0 - 2.0 * t))


@wp.kernel
def _solve(
  # In:
  src: Source,
  m: Metering,
  ncam: int,
  params_gen_cur: int,
  # Data in / out:
  histogram: wp.array2d[wp.int32],
  ev: wp.array2d[float],
  metered_ev: wp.array2d[float],
  valid: wp.array2d[wp.int32],
  params_gen: wp.array2d[wp.int32],
  # Out:
  scale: wp.array2d[float],
  view: wp.array1d[float],
):
  """The exposure of view (w, cam) from its histogram (see the module doc); `view`: camera 0's
  exposure scale 2^-EV per world (the next frame's display-relative fill,
  `Environment.view_exposure`)."""
  unit, cam = wp.tid()
  w = source.unit_world(src, unit)
  if w < 0 or source.is_skipped(src, w):
    return  # a hole of the active list or a skipped world
  if (src.lens[cam].wants & wp.static(WANT_RGB)) == 0:
    scale[w, cam] = 1.0
    view[cam * ev.shape[0] + w] = 0.0
    params_gen[w, cam] = params_gen_cur
    return
  is_dirty = params_gen[w, cam] != params_gen_cur
  # Fast-path for locked views: `meter` skipped this row so the histogram is already zero; skip
  # the 256-bin clearing loop (and `wp.pow` when metering params are unchanged for `(w, cam)`).
  if locked(m, valid, w, cam):
    manual = wp.max(exposure_at(src.exposure, w), 1.0e-12)
    if not is_dirty:
      scale[w, cam] = view[cam * ev.shape[0] + w] / manual
      return
    base_ev = metered_ev[w, cam] - m.key
    if base_ev < 0.0:
      base_ev = -wp.static(_DARK_FLOOR) * (-base_ev) / (wp.static(_DARK_FLOOR) - base_ev)
    out = wp.clamp(base_ev - m.compensation, m.min_ev, m.max_ev)
    ev[w, cam] = out
    v_scale = wp.pow(2.0, -out)
    scale[w, cam] = v_scale / manual
    view[cam * ev.shape[0] + w] = v_scale
    params_gen[w, cam] = params_gen_cur
    return
  row = w * ncam + cam
  # The world's exposure (the colors' manual exposure without the camera's compensation): read
  # directly, not divided back out of the product (an underflowing product gave 0 / NaN).
  manual = wp.max(exposure_at(src.exposure, w), 1.0e-12)
  v_state = valid[w, cam]
  first = v_state == 0
  prev = wp.where(first, -wp.log2(manual), ev[w, cam])
  per_frame = m.adaptation == wp.static(ADAPTATION["per_frame"])
  measured = histogram_ev(m, histogram, row)
  # No metered pixel: keep previous EV (or manual on first / per_frame), and mark valid=2 in
  # locked mode so empty worlds do not stall eager renders while still re-metering if lit later.
  target = wp.where(per_frame or v_state == 2, -wp.log2(manual), prev)
  if measured[1] > 0.0:
    scene_ev = measured[0] + protection(m, histogram, row, measured[1], measured[0] - m.key)
    metered_ev[w, cam] = scene_ev
    base_ev = scene_ev - m.key
    if base_ev < 0.0:
      base_ev = -wp.static(_DARK_FLOOR) * (-base_ev) / (wp.static(_DARK_FLOOR) - base_ev)
    target = wp.clamp(base_ev - m.compensation, m.min_ev, m.max_ev)
    valid[w, cam] = 1
  elif m.adaptation == wp.static(ADAPTATION["locked"]):
    valid[w, cam] = 2
    if is_dirty:
      target = wp.clamp(-wp.log2(manual) - m.compensation, m.min_ev, m.max_ev)
  else:
    valid[w, cam] = 1
  out = target
  if m.adaptation == wp.static(ADAPTATION["continuous"]) and not first:
    rate = wp.where(target > prev, m.rate_up, m.rate_down)
    out = prev + (target - prev) * rate
  ev[w, cam] = out
  v_scale = wp.pow(2.0, -out)
  scale[w, cam] = v_scale / manual
  view[cam * ev.shape[0] + w] = v_scale
  params_gen[w, cam] = params_gen_cur
  for b in range(wp.static(BINS)):
    histogram[row, b] = 0


@wp.kernel
def _reset(
  # In:
  worlds: wp.array1d[bool],
  ncam: int,
  # Out:
  valid: wp.array2d[wp.int32],
  view: wp.array1d[float],
):
  """Forgets the adaptation (and the metered exposure) of the masked worlds' cameras."""
  w = wp.tid()
  if worlds[w]:
    nworld = valid.shape[0]
    for c in range(ncam):
      valid[w, c] = 0
      view[c * nworld + w] = 0.0


# The solve and reset kernels (`deferred.first_frame_kernels`: the warm-up list).
STATE_KERNELS: Final = (_solve, _reset)


def meter_stride(width: int, height: int) -> int:
  """The metering cell size of a `width` x `height` image: the largest that keeps at least
  METER_SAMPLES cells (1 below 4 x METER_SAMPLES pixels)."""
  return max(1, math.isqrt(width * height // METER_SAMPLES))


def metering(settings: Exposure) -> Metering:
  """The `Metering` struct of the settings."""
  m = Metering()
  m.mode = METERING[settings.metering]
  m.low, m.high = _LOW, _HIGH
  m.key = math.log2(settings.key / _METER_KEY)
  m.white = math.log2(_WHITE / _METER_KEY)
  m.area_lo, m.area_hi = _AREA_LO, _AREA_HI
  m.highlight_stops = _HIGHLIGHT_STOPS
  m.compensation, m.min_ev, m.max_ev = float(settings.compensation), float(settings.min_ev), float(settings.max_ev)
  m.adaptation = ADAPTATION[settings.adaptation]
  m.rate_up = 1.0 - math.exp(-settings.frame_time * _SPEED_UP)
  m.rate_down = 1.0 - math.exp(-settings.frame_time * _SPEED_DOWN)
  m.spot = _SPOT
  return m


@final
class AutoExposure:
  """The metering state of a Renderer's cameras: (nworld x ncam) histograms, EV, validity and
  the per-view scale the deferred display applies (`scale`)."""

  def __init__(self, device: wp.Device, nworld: int, ncam: int) -> None:
    """Zero state for `nworld` worlds of `ncam` cameras (every view starts unadapted)."""
    self.device, self.nworld, self.ncam = device, nworld, ncam
    self.histogram: wp.array[wp.int32, [int, int]] = wp.zeros((nworld * ncam, BINS), dtype=wp.int32, device=device)
    self.ev: wp.array[float, [int, int]] = wp.zeros((nworld, ncam), dtype=float, device=device)
    self.metered_ev: wp.array[float, [int, int]] = wp.zeros((nworld, ncam), dtype=float, device=device)
    self.valid: wp.array[wp.int32, [int, int]] = wp.zeros((nworld, ncam), dtype=wp.int32, device=device)
    self.params_gen: wp.array[wp.int32, [int, int]] = wp.full((nworld, ncam), -1, dtype=wp.int32, device=device)
    self.scale: wp.array[float, [int, int]] = wp.ones((nworld, ncam), dtype=float, device=device)
    # Camera-major metered exposure scale 2^-EV per (cam, world) (`cam * nworld + w`; camera 0
    # occupies `[0:nworld]`, so single-world readers of `EnvironmentArrays.view_exposure[worldid]`
    # keep seeing camera 0; inline `skip_display == 2` indexes `cam * nworld + worldid`).
    self.view: wp.array[float, [int]] = wp.zeros(nworld * ncam, dtype=float, device=device)
    self.metering = Metering()
    self.generation: int = 0
    self._params_gen: int = 0
    self._configured: bool = False

  def configure(self, settings: Exposure) -> None:
    """Takes the runtime settings (invalidates locked metering when `exposure.metering` or
    `exposure.key` changes so highlight protection is exact; bumps per-view `params_gen` so
    inactive/skipped worlds always pick up compensation/min_ev/max_ev changes)."""
    new_m = metering(settings)
    if (
      new_m.key != self.metering.key
      or new_m.compensation != self.metering.compensation
      or new_m.min_ev != self.metering.min_ev
      or new_m.max_ev != self.metering.max_ev
      or new_m.adaptation != self.metering.adaptation
      or new_m.mode != self.metering.mode
    ):
      self._params_gen += 1
    if self._configured and (new_m.mode != self.metering.mode or new_m.key != self.metering.key):
      self.valid.zero_()
      self.view.zero_()
      self.generation += 1
    self.metering = new_m
    self._configured = True

  def run(self, src: Source, sizes: list[tuple[int, int]], nunit: int) -> None:
    """Meters every view of the frame's `nunit` launch units (`Source.worlds`) and solves its
    exposure (`sizes`: each camera's (W, H)). Uniform-resolution multi-camera rigs batch metering
    into a single launch."""
    if len(sizes) >= 2 and all(sz == sizes[0] for sz in sizes):
      width, height = sizes[0]
      stride = meter_stride(width, height)
      cells = -(-width // stride) * -(-height // stride)
      blocks = -(-cells // (BLOCK * PIXELS_PER_THREAD))
      wp.launch_tiled(
        meter,
        dim=(nunit * self.ncam, blocks),
        inputs=[src, self.metering, -1, width, height, stride, self.ncam, self.valid],
        outputs=[self.histogram],
        block_dim=BLOCK,
        device=self.device,
      )
    else:
      for cam, (width, height) in enumerate(sizes):
        stride = meter_stride(width, height)
        cells = -(-width // stride) * -(-height // stride)
        blocks = -(-cells // (BLOCK * PIXELS_PER_THREAD))
        wp.launch_tiled(
          meter,
          dim=(nunit, blocks),
          inputs=[src, self.metering, cam, width, height, stride, self.ncam, self.valid],
          outputs=[self.histogram],
          block_dim=BLOCK,
          device=self.device,
        )
    wp.launch(
      _solve,
      dim=(nunit, self.ncam),
      inputs=[
        src,
        self.metering,
        self.ncam,
        self._params_gen,
        self.histogram,
        self.ev,
        self.metered_ev,
        self.valid,
        self.params_gen,
      ],
      outputs=[self.scale, self.view],
      device=self.device,
    )

  def reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """The masked worlds' cameras (None: all) take their next metering without adaptation."""
    self.generation += 1
    self._params_gen += 1
    if worlds is None:
      self.valid.zero_()
      self.view.zero_()
      return
    wp.launch(_reset, dim=self.nworld, inputs=[worlds, self.ncam], outputs=[self.valid, self.view], device=self.device)
