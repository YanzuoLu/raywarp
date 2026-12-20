"""Independent random keys for render seeds, worlds and camera pixels."""

from __future__ import annotations

from typing import Final

import warp as wp


@wp.func
def pixel_seed(
  # In:
  seed: wp.int32,
  world: wp.int32,
  pixel: wp.int32,
) -> wp.int32:
  """Hash the three coordinates separately, without a flattened world x pixels int32 index.

  Incrementing the frame seed cannot translate the previous frame's random field by one pixel.
  A finite 32-bit key can still collide by chance; no batch-size-dependent arithmetic wrap
  aliases entire worlds. The pixel index is the camera-buffer address, independent of launch order.
  """
  world_key = wp.int32(wp.rand_init(seed, world))
  return wp.int32(wp.rand_init(world_key, pixel))


# The random key of a camera sample's shading, the light loops' (`seed`, `stream`; their shadow
# patterns, `shade.lights.area.pattern_of`): the stream carries PIXEL_KEY and the sample's own
# stream (2 x its index, below SUB_MASK); the seed is its screen tile's hash with the pixel's rank
# in the tile in its low RANK_BITS (`shading_seed`). Other shadings (GI probe rays, the first-hit
# shadow output) pass plain counters without PIXEL_KEY (it lies above any probe ray counter).
PIXEL_KEY: Final = 1 << 30
SUB_MASK: Final = 63
FRAME_SHIFT: Final = 6
FRAME_MASK: Final = (1 << 24) - 1
# A tile of 2^TILE_BITS x 2^TILE_BITS output pixels holds every rank once.
TILE_BITS: Final = 3
RANK_BITS: Final = 2 * TILE_BITS
RANK_MASK: Final = (1 << RANK_BITS) - 1


@wp.func
def morton_rank(
  # In:
  x: wp.int32,
  y: wp.int32,
) -> wp.int32:
  """The Morton (Z-order) index of (x, y) within its tile (bits x0 y0 x1 y1 x2 y2): every aligned
  2^m x 2^m block of the tile holds consecutive ranks."""
  rank = wp.int32(0)
  for b in range(wp.static(TILE_BITS)):
    rank = rank | (((x >> b) & 1) << (2 * b)) | (((y >> b) & 1) << (2 * b + 1))
  return rank


@wp.func
def shading_seed(
  # In:
  seed: wp.int32,
  world: wp.int32,
  adr: wp.int32,
  x: wp.int32,
  y: wp.int32,
  width: wp.int32,
) -> wp.int32:
  """The shading seed of output pixel (x, y) of a camera image `width` pixels wide whose buffer
  starts at `adr`: the hash of its tile (`pixel_seed` of world `world` and the tile's index after
  `adr`) with the pixel's `morton_rank` in its low RANK_BITS."""
  tiles = (width + wp.static((1 << TILE_BITS) - 1)) >> wp.static(TILE_BITS)
  tile = (y >> wp.static(TILE_BITS)) * tiles + (x >> wp.static(TILE_BITS))
  rank = morton_rank(x & wp.static((1 << TILE_BITS) - 1), y & wp.static((1 << TILE_BITS) - 1))
  return (pixel_seed(seed, world, adr + tile) & wp.static(~RANK_MASK)) | rank


@wp.func
def pixel_stream(
  # In:
  sub: wp.int32,
) -> wp.int32:
  """The stream of a camera sample's shading: PIXEL_KEY and its own stream `sub` (< 64)."""
  return wp.static(PIXEL_KEY) | (sub & wp.static(SUB_MASK))


@wp.func
def temporal_pixel_stream(
  # In:
  sub: wp.int32,
  frame: wp.int32,
) -> wp.int32:
  """The stream of a camera sample's shading carrying the world's temporal frame index in bits
  [6, 30) alongside PIXEL_KEY and `sub` (< 64)."""
  return (
    wp.static(PIXEL_KEY)
    | ((frame & wp.static(FRAME_MASK)) << wp.static(FRAME_SHIFT))
    | (sub & wp.static(SUB_MASK))
  )


@wp.func
def stream_frame(
  # In:
  stream: wp.int32,
) -> wp.int32:
  """The temporal frame index packed into `stream` (0 when not a camera-pixel stream)."""
  if (stream & wp.static(PIXEL_KEY)) == 0:
    return 0
  return (stream >> wp.static(FRAME_SHIFT)) & wp.static(FRAME_MASK)


@wp.func(inline=True)
def hash_float(
  # In:
  seed: int,
  stream: int,
) -> float:
  """Deterministic uniform float in `[0, 1)` from integer `(seed, stream)`."""
  return wp.randf(wp.rand_init(seed, stream))
