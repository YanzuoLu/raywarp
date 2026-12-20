"""sRGB 8-bit RGBA frames -> NV12 (Y'CbCr 4:2:0, BT.709, limited range), on the frames' device.

raywarp's `rgb` output is gamma-encoded sRGB (R'G'B'), so no transfer function is applied: the
BT.709 matrix converts R'G'B' to Y'CbCr exactly as a player converts it back. Limited ("tv")
range: Y' in [16, 235], Cb / Cr in [16, 240] (BT.709 table 3.2: Y = 16 + 219 E'Y,
C = 128 + 224 E'C). Chroma is the mean of each 2x2 block (center siting: the muxer tags
`chroma_sample_loc_type=1`).

One kernel serves both layouts: `rows` x `cols` tiles of the (H, W) input images per output frame
(1 x 1: one output frame per image). Output frames have even sizes (4:2:0 needs them): an odd
input edge is padded by repeating its last row / column; tiles past the last image are black.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Final, Protocol

import warp as wp

from raywarp.core.pipeline.platform.device import launch_bands

if TYPE_CHECKING:
  from shape_extensions import IntVar

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# BT.709 luma coefficients (ITU-R BT.709-6, item 3.2).
KR: Final = 0.2126
KB: Final = 0.0722
KG: Final = 1.0 - KR - KB
# Limited-range scales per 8-bit code value: 219 / 255 for luma, 224 / 255 for chroma.
Y_SCALE: Final = 219.0 / 255.0
C_SCALE: Final = 224.0 / 255.0
# Precomputed chroma divisor factors (avoids runtime float divisions in the 2x2 block kernel).
CB_SCALE: Final = C_SCALE / (2.0 * (1.0 - KB))
CR_SCALE: Final = C_SCALE / (2.0 * (1.0 - KR))
# Fewest output pixels per CPU band (`device.launch_bands`; one launch on a GPU).
_NV12_BAND_PIXELS: Final = 16_384


class Launch(Protocol):
  """A recorded NV12 conversion launch (GPU `wp.Launch` or banded CPU launch)."""

  def launch(self, stream: wp.Stream | None = None) -> None:
    """Runs the conversion on `stream` (ignored on CPU)."""
    ...


@dataclasses.dataclass(frozen=True)
class Tiling:
  """How (H, W) input images map onto output frames.

  Attributes:
    count: input images (nworld * ncam).
    height, width: one input image.
    rows, cols: tiles per output frame (1, 1: one output frame per image).
  """

  count: int
  height: int
  width: int
  rows: int = 1
  cols: int = 1

  def __post_init__(self) -> None:
    """Validates tiling dimensions."""
    if self.count < 1:
      raise ValueError(f"count must be at least 1, got {self.count}")
    if self.height < 1 or self.width < 1:
      raise ValueError(f"height and width must be positive, got ({self.height}, {self.width})")
    if self.rows < 1 or self.cols < 1:
      raise ValueError(f"rows and cols must be at least 1, got ({self.rows}, {self.cols})")

  @staticmethod
  def mosaic(count: int, height: int, width: int, cols: int = 0) -> Tiling:
    """All images on one frame, `cols` per row (0: ceil(sqrt(count)))."""
    if cols < 0:
      raise ValueError(f"cols must be >= 0, got {cols}")
    cols = cols or math.ceil(math.sqrt(count))
    return Tiling(count, height, width, math.ceil(count / cols), cols)

  @property
  def frames(self) -> int:
    """Output frames per write."""
    return math.ceil(self.count / (self.rows * self.cols))

  @property
  def frame_size(self) -> tuple[int, int]:
    """(height, width) of an output frame, rounded up to even."""
    return _even(self.rows * self.height), _even(self.cols * self.width)


def _even(n: int) -> int:
  return n + (n & 1)


@wp.func
def _luma(c: wp.vec3) -> float:
  return KR * c[0] + KG * c[1] + KB * c[2]


@wp.func
def _pixel(
  # In:
  images: wp.array4d[wp.vec4ub],
  frame: int,
  y: int,
  x: int,
  rows: int,
  cols: int,
) -> wp.vec3:
  """The R'G'B' code values (0-255) at output pixel (y, x) of `frame` (black past the last
  image)."""
  ncam, h, w = images.shape[1], images.shape[2], images.shape[3]
  ty = wp.min(y // h, rows - 1)
  tx = wp.min(x // w, cols - 1)
  i = frame * rows * cols + ty * cols + tx
  if i >= images.shape[0] * ncam:
    return wp.vec3(0.0)
  c = images[i // ncam, i % ncam, wp.min(y - ty * h, h - 1), wp.min(x - tx * w, w - 1)]
  return wp.vec3(float(c[0]), float(c[1]), float(c[2]))


@wp.func
def _code(v: float) -> wp.uint8:
  return wp.uint8(wp.clamp(v + 0.5, 0.0, 255.0))


@wp.kernel
def rgba_to_nv12(
  # In:
  images: wp.array4d[wp.vec4ub],
  rows: int,
  cols: int,
  block_offset: int,
  # Out:
  nv12: wp.array3d[wp.uint8],
):
  """One thread per 2x2 block of an output frame: 4 luma samples and the block's Cb, Cr pair.

  nv12: (frames, 3 H / 2, W): the Y plane (H rows), then the interleaved CbCr plane (H / 2 rows).
  """
  bid, bx = wp.tid()
  height = nv12.shape[1] * 2 // 3
  bh = height // 2
  idx = block_offset + bid
  f = idx // bh
  by = idx - f * bh
  y0 = 2 * by
  x0 = 2 * bx
  ncam, h, w = images.shape[1], images.shape[2], images.shape[3]
  ty = wp.min(y0 // h, rows - 1)
  tx = wp.min(x0 // w, cols - 1)
  ly0 = y0 - ty * h
  lx0 = x0 - tx * w
  mean = wp.vec3(0.0)
  if ly0 + 1 < h and lx0 + 1 < w:
    # Fast path (>99% of blocks): entire 2x2 block lies strictly in one tile (3 idivs vs 13).
    i = f * rows * cols + ty * cols + tx
    if i < images.shape[0] * ncam:
      world = i // ncam
      cam = i - world * ncam
      for dy in range(2):
        for dx in range(2):
          p = images[world, cam, ly0 + dy, lx0 + dx]
          c = wp.vec3(float(p[0]), float(p[1]), float(p[2]))
          nv12[f, y0 + dy, x0 + dx] = _code(16.0 + Y_SCALE * _luma(c))
          mean += c
    else:
      for dy in range(2):
        for dx in range(2):
          nv12[f, y0 + dy, x0 + dx] = wp.uint8(16)
  else:
    for dy in range(2):
      for dx in range(2):
        y, x = y0 + dy, x0 + dx
        c = _pixel(images, f, y, x, rows, cols)
        nv12[f, y, x] = _code(16.0 + Y_SCALE * _luma(c))
        mean += c
  mean *= 0.25
  luma = _luma(mean)
  nv12[f, height + by, x0] = _code(128.0 + CB_SCALE * (mean[2] - luma))
  nv12[f, height + by, x0 + 1] = _code(128.0 + CR_SCALE * (mean[0] - luma))


class _BandedLaunch[NWorld: IntVar, NCam: IntVar, H: IntVar, W: IntVar, F: IntVar, HC: IntVar, WC: IntVar]:
  """Banded CPU launch of `rgba_to_nv12` across host cores (`device.launch_bands`)."""

  def __init__(
    self,
    images: wp.array[wp.vec4ub, [NWorld, NCam, H, W]],
    tiling: Tiling,
    nv12: wp.array[wp.uint8, [F, HC, WC]],
  ) -> None:
    h, w = tiling.frame_size
    self._images = images
    self._tiling = tiling
    self._nv12 = nv12
    self._n = tiling.frames * (h // 2)
    self._bw = w // 2
    self._min_band = max(1, _NV12_BAND_PIXELS // max(1, 2 * w))

  def launch(self, stream: wp.Stream | None = None) -> None:
    """Runs `rgba_to_nv12` in parallel bands on the CPU."""
    del stream
    module = wp.get_module(__name__)
    rows, cols, bw = self._tiling.rows, self._tiling.cols, self._bw
    images, nv12 = self._images, self._nv12

    def band(a: int, b: int) -> None:
      wp.launch(
        rgba_to_nv12,
        (b - a, bw),
        inputs=[images, rows, cols, a],
        outputs=[nv12],
        device=images.device,
      )

    launch_bands(module, device=images.device, n=self._n, launch=band, min_band=self._min_band)


def convert[NWorld: IntVar, NCam: IntVar, H: IntVar, W: IntVar, F: IntVar, HC: IntVar, WC: IntVar](
  images: wp.array[wp.vec4ub, [NWorld, NCam, H, W]],
  tiling: Tiling,
  nv12: wp.array[wp.uint8, [F, HC, WC]],
  stream: wp.Stream | None = None,
) -> None:
  """Writes 4D `images` as NV12 frames into `nv12`: (tiling.frames, 3 H / 2, W) of the even frame
  size.

  Launched on `stream` (None: the device's current stream; parallelized in bands on CPU).
  """
  record(images, tiling, nv12).launch(stream)


def record[NWorld: IntVar, NCam: IntVar, H: IntVar, W: IntVar, F: IntVar, HC: IntVar, WC: IntVar](
  images: wp.array[wp.vec4ub, [NWorld, NCam, H, W]],
  tiling: Tiling,
  nv12: wp.array[wp.uint8, [F, HC, WC]],
) -> Launch:
  """The conversion of 4D `images` into `nv12` as a replayable launch (`convert`): on GPU, a
  recorded `wp.Launch` costing microseconds to replay; on CPU, a banded launch across cores."""
  if images.ndim != 4:
    raise ValueError(f"images must be 4D (nworld, ncam, H, W), got {images.ndim}D")
  if (images.shape[0] * images.shape[1], images.shape[2], images.shape[3]) != (
    tiling.count,
    tiling.height,
    tiling.width,
  ):
    raise ValueError(f"images is {tuple(images.shape)}, expected {tiling}")
  h, w = tiling.frame_size
  if tuple(nv12.shape) != (tiling.frames, h * 3 // 2, w):
    raise ValueError(f"nv12 is {tuple(nv12.shape)}, expected {(tiling.frames, h * 3 // 2, w)}")
  if not images.device.is_cuda:
    return _BandedLaunch(images, tiling, nv12)
  dims = (tiling.frames * (h // 2), w // 2)
  inputs = [images, tiling.rows, tiling.cols, 0]
  return wp.launch(rgba_to_nv12, dims, inputs=inputs, outputs=[nv12], device=images.device, record_cmd=True)
