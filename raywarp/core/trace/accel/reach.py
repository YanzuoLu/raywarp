"""Which per-world instances a world draws: the one rule of both traversals.

A per-world instance is drawn when it is `placed` (finite and within `CELL_LIMIT`: not a diverged
simulation) and lies within `NEAR_RADIUS` of its world's reference position (`reference`: a body
parked or teleported far away is hidden). The OptiX traversal leaves the others out of its world
cell (`trace/optix/instances.py`), so a far body cannot stretch the cell and cost the world's other
geometry its precision; the software traversal shrinks their boxes out of its world tree
(`bounds.hide_bounds`), so both backends show the same image. Shared instances are always drawn.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.tables import batched

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Per-world instances placed farther than this [m] from the origin on any axis (or of a larger
# size, or not finite: a diverged simulation) are hidden: they cannot blow up their world's
# OptiX cell (each world's bounds affect only that world).
CELL_LIMIT: Final = 1.0e5
# Per-world instances farther than this from their world's reference position on any axis [m]
# are hidden. An OptiX world cell then spans at most ~2 x this plus the instances' sizes: a
# power-of-two scale of 2^-11 at worst, coordinates within ~1e-3 m in [b, 2b) cells; parked
# bodies (moved out of view, typically km away) and teleported ones leave it.
NEAR_RADIUS: Final = 1000.0
# Resolution of the per-world median's bisection [m] (`reference`): the reference only decides
# which instances are within `NEAR_RADIUS` of it (at most ~18 halvings of a 2 x CELL_LIMIT range).
MEDIAN_RESOLUTION: Final = 1.0
# Empty position box (`reference`'s starting value).
_BIG: Final = 1.0e30
# Upper bound for finite authored coordinates / radii included when scaling scene limits.
_AUTHORED_MAX: Final = 1.0e12


def default_limits() -> wp.vec3:
  """Default `(near_radius, cell_limit, median_resolution)` for metre-scale scenes."""
  return wp.vec3(NEAR_RADIUS, CELL_LIMIT, MEDIAN_RESOLUTION)


def scene_limits(
  radius: np.ndarray[[int], np.dtype[np.float32]],
  pos: np.ndarray[[int, 3], np.dtype[np.float32]],
  types: np.ndarray[[int], np.dtype[np.int32]],
) -> wp.vec3:
  """`(near_radius, cell_limit, median_resolution)` scaled to the authored scene extent.

  Scenes spanning <= 250 m keep the exact defaults `(NEAR_RADIUS, CELL_LIMIT, MEDIAN_RESOLUTION)`,
  while km / UAV-scale scenes widen reach and cell limits proportionally so legitimate dynamic
  actors are never silently culled.
  """
  r = np.asarray(radius, np.float64)
  p = np.asarray(pos, np.float64)
  if len(r) == 0 or len(p) == 0:
    return default_limits()
  sized = (
    np.isfinite(r)
    & (r > 0.0)
    & (r < _AUTHORED_MAX)
    & (np.asarray(types) != int(ShapeType.PLANE))
    & np.all(np.isfinite(p), axis=1)
    & np.all(np.abs(p) < _AUTHORED_MAX, axis=1)
  )
  if not sized.any():
    return default_limits()
  ps = p[sized]
  rs = r[sized, None]
  lo, hi = (ps - rs).min(axis=0), (ps + rs).max(axis=0)
  span = float((hi - lo).max())
  max_coord = float(np.max(np.abs(ps) + rs))
  near = max(NEAR_RADIUS, 4.0 * span)
  cell = max(CELL_LIMIT, 100.0 * near, 10.0 * max_coord)
  med = max(MEDIAN_RESOLUTION, near / 1000.0)
  return wp.vec3(near, cell, med)


@wp.func
def placed_in(
  # In:
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
  cell_limit: float,
) -> bool:
  """Whether a per-world instance at `pos` of rotation `rot` and size `size` is finite and within
  `cell_limit` (NaN fails every comparison; a rotation entry is at most 1 in magnitude)."""
  ok = True
  for i in range(3):
    ok = ok and wp.abs(pos[i]) <= cell_limit and wp.abs(size[i]) <= cell_limit
    for j in range(3):
      ok = ok and wp.abs(rot[i, j]) <= cell_limit
  return ok


@wp.func
def placed(
  # In:
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
) -> bool:
  """Whether a per-world instance at `pos` of rotation `rot` and size `size` is finite and within
  `CELL_LIMIT` (NaN fails every comparison; a rotation entry is at most 1 in magnitude)."""
  return placed_in(pos, rot, size, wp.static(CELL_LIMIT))


@wp.func
def within_reach_in(
  # In:
  ref: wp.vec3,
  pos: wp.vec3,
  near_radius: float,
) -> bool:
  """Whether scene position `pos` lies within `near_radius` of reference position `ref` on every
  axis."""
  d = pos - ref
  return wp.max(wp.max(wp.abs(d[0]), wp.abs(d[1])), wp.abs(d[2])) <= near_radius


@wp.func
def within_reach(
  # In:
  ref: wp.vec3,
  pos: wp.vec3,
) -> bool:
  """Whether scene position `pos` lies within `NEAR_RADIUS` of reference position `ref` on every
  axis."""
  return within_reach_in(ref, pos, wp.static(NEAR_RADIUS))


@wp.func
def drawn_in(
  # In:
  ref: wp.vec3,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
  limits: wp.vec3,
) -> bool:
  """Whether a per-world instance at `pos` (rotation `rot`, size `size`) of a world of reference
  position `ref` is drawn under `limits = (near_radius, cell_limit, median_resolution)`."""
  return placed_in(pos, rot, size, limits[1]) and within_reach_in(ref, pos, limits[0])


@wp.func
def drawn(
  # In:
  ref: wp.vec3,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
) -> bool:
  """Whether a per-world instance at `pos` (rotation `rot`, size `size`) of a world of reference
  position `ref` is drawn (see the module doc)."""
  return placed(pos, rot, size) and within_reach(ref, pos)


@wp.func
def reference_in(
  # Data in:
  instance_pos_in: wp.array2d[wp.vec3],
  instance_rot_in: wp.array2d[wp.mat33],
  # In:
  instance_size: wp.array2d[wp.vec3],
  ids: wp.array1d[int],
  cols: wp.array1d[int],
  worldid: int,
  limits: wp.vec3,
) -> wp.vec3:
  """World `worldid`'s reference position under `limits = (near_radius, cell_limit, median_res)`."""
  near_radius = limits[0]
  cell_limit = limits[1]
  median_res = limits[2]
  lo = wp.vec3(_BIG)
  hi = wp.vec3(-_BIG)
  n = int(0)
  for k in range(ids.shape[0]):
    col = cols[k]
    pos = wp.vec3(instance_pos_in[worldid, col])
    if placed_in(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k]), cell_limit):
      lo = wp.min(lo, pos)
      hi = wp.max(hi, pos)
      n += 1
  if n == 0:
    return wp.vec3(0.0)
  extent = hi - lo
  if wp.max(wp.max(extent[0], extent[1]), extent[2]) <= near_radius:
    return 0.5 * (lo + hi)
  out = wp.vec3(0.0)
  half = (n + 1) // 2
  for axis in range(3):
    a = lo[axis]
    b = hi[axis]
    while b - a > median_res:
      mid = 0.5 * (a + b)
      count = int(0)
      for k in range(ids.shape[0]):
        col = cols[k]
        pos = wp.vec3(instance_pos_in[worldid, col])
        if placed_in(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k]), cell_limit):
          if pos[axis] <= mid:
            count += 1
      if count >= half:
        b = mid
      else:
        a = mid
    out[axis] = b
  return out


@wp.func
def reference(
  # Data in:
  instance_pos_in: wp.array2d[wp.vec3],
  instance_rot_in: wp.array2d[wp.mat33],
  # In:
  instance_size: wp.array2d[wp.vec3],
  ids: wp.array1d[int],
  cols: wp.array1d[int],
  worldid: int,
) -> wp.vec3:
  """World `worldid`'s reference position (0 without a placed per-world instance; instance
  `ids[k]` at pose column `cols[k]`): the centre of its placed instance positions' box when the
  box spans at most `NEAR_RADIUS` per axis (every instance then lies within it of any point of the
  box, as of the median: the same instances in reach), else per axis the lower median, by
  bisection to `MEDIAN_RESOLUTION` (deterministic, no sort, one thread per world)."""
  return reference_in(
    instance_pos_in,
    instance_rot_in,
    instance_size,
    ids,
    cols,
    worldid,
    wp.vec3(wp.static(NEAR_RADIUS), wp.static(CELL_LIMIT), wp.static(MEDIAN_RESOLUTION)),
  )
