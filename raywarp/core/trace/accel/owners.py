"""The nearest owner of a camera ray after the caller-defined role filter.

`make_owner_cast` builds `owner_cast(geo, worldid, origin, direction, max_dist, role, rank, mask,
want, ninstance) -> OwnerHit`: a nearest-first walk of the scene BVHs (`ordered.py`) and analytic
planes over geometry whose role passes `(role[slot] & mask) == want`. A slot is an instance (its
index), or a deformable after them (`ninstance` + its flex id). Both faces are hit, no alpha test
is applied, and hidden instances or those unseen by the camera (`types.NO_CAMERA`) are passed.
Within the true nearest distance's window (`nearest.py`), lower rank then lower slot wins.
"""

from __future__ import annotations

import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.features import PLANES_NONE
from raywarp.core.kernels.abi.rays import CAMERA_RAY, SoftwareFields, Trees, new_ray, ray_passes
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.trace.accel.instances import (
  SHARED_TREE,
  WORLD_TREE,
  flex_primitive,
  make_intersect,
  make_intersect_flex,
  make_resolve,
  make_tree_on,
  make_tree_pose,
  tree_root,
)
from raywarp.core.trace.accel.nearest import Nearest, search_bound, start_nearest, takes_precedence
from raywarp.core.trace.accel.nodes import reciprocal
from raywarp.core.trace.accel.ordered import Cursor, NearStack, next_ordered, start_ordered
from raywarp.core.trace.accel.query import make_plane_hit

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.struct
class OwnerHit:
  """The nearest passing slot of an owner walk (-1: none), its distance along the ray and rank."""

  slot: int
  dist: float
  rank: int


@wp.func(inline=True)
def owner_closer(
  # Out:
  nearest: wp.ref[Nearest],
  # In:
  best: OwnerHit,
  dist: float,
  slot: int,
  rank: int,
  limit: float,
) -> OwnerHit:
  """Within the nearest window select the lower rank, then slot, then actual distance."""
  preferred = rank < best.rank or (rank == best.rank and (slot < best.slot or (slot == best.slot and dist < best.dist)))
  if not takes_precedence(nearest, limit, best.dist, dist, preferred):
    return best
  hit = OwnerHit()
  hit.slot = slot
  hit.dist = dist
  hit.rank = rank
  return hit


@wp.func(inline=True)
def passes(
  # In:
  role: wp.array1d[wp.int32],
  slot: int,
  mask: int,
  want: int,
) -> bool:
  """Whether slot `slot`'s role passes the filter `(role & mask) == want`."""
  return (int(role[slot]) & mask) == want


@specialize
def make_owner_cast(*, types: tuple[int, ...], trees: Trees, bound: int = 0):  # noqa: C901 (filters and scene structures)
  """owner_cast(geo, worldid, origin, direction, max_dist, role, rank, mask, want, ninstance) ->
  `OwnerHit` (see the module doc) over the scene structures of `trees` (`Features.trees`) and the
  instance types `types`; `bound` (Features.bound): the structures, visibility table and compact
  poses compiled in, read where the build word says so."""
  world_tree, shared_tree, compact, visibility, planes = trees
  ntree = int(world_tree) + int(shared_tree)
  order = (WORLD_TREE, SHARED_TREE) if world_tree else (SHARED_TREE, SHARED_TREE)
  has_flex = int(ShapeType.FLEX) in types
  has_planes = planes != PLANES_NONE
  resolve = make_resolve(visibility=visibility, bound=bound)
  meshes = int(ShapeType.MESH) in types or int(ShapeType.SDF) in types
  tree_pose = make_tree_pose(shared_tree=shared_tree, compact=compact, meshes=meshes, bound=bound)
  intersect = make_intersect(types=types, first_hit=False, two_sided=False, cut_away=None)
  intersect_flex = make_intersect_flex(first_hit=False)
  tree_on = make_tree_on(bound=bound)
  plane_hit = make_plane_hit(cull_backfaces=False, compact=compact, visibility=visibility, two_sided=False, bound=bound)

  @wp.func
  @device_generic
  def owner_cast[G: SoftwareFields](  # noqa: PLR0913 (the walk and its filter)
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    role: wp.array1d[wp.int32],
    rank: wp.array1d[wp.int32],
    mask: int,
    want: int,
    ninstance: int,
  ) -> OwnerHit:
    """The nearest passing slot before `max_dist` (see the module doc)."""
    best = OwnerHit()
    best.slot = -1
    best.dist = max_dist
    nearest = start_nearest(max_dist)
    ray = new_ray(origin, direction, max_dist, False)
    while True:
      if wp.static(has_planes):
        for k in range(geo.plane_ids.shape[0]):
          gi = geo.plane_ids[k]
          if not ray_passes(geo, gi, wp.static(CAMERA_RAY)) and passes(role, gi, mask, want):
            d, _n = plane_hit(geo, worldid, gi, origin, direction)
            best = owner_closer(nearest, best, d, gi, int(rank[gi]), max_dist)
      if wp.static(ntree > 0):
        rcp_dir = reciprocal(direction)
        s = NearStack()
        c = Cursor()
        k = int(0)
        while k < wp.static(ntree):
          tree = wp.where(k == 0, wp.static(order[0]), wp.static(order[1]))
          k += 1
          if not tree_on(geo, tree):
            continue
          tree_id, halves, root = tree_root(geo, worldid, tree)
          start_ordered(c, tree_id, halves, root, origin, rcp_dir, search_bound(nearest.distance, max_dist))
          while True:
            cut = search_bound(nearest.distance, max_dist)
            prim = next_ordered(c, s, origin, rcp_dir, cut)
            if prim < 0:
              break
            if wp.static(has_flex):
              fp = flex_primitive(geo, worldid, tree, prim)
              if fp >= 0:
                slot = ninstance + geo.flex_prim_flexid[fp]
                if passes(role, slot, mask, want):
                  hit = intersect_flex(geo, worldid, fp, ray, cut)
                  best = owner_closer(nearest, best, hit.dist, slot, int(rank[slot]), max_dist)
                continue
            gi = resolve(geo, worldid, tree, prim)
            if gi < 0 or ray_passes(geo, gi, wp.static(CAMERA_RAY)) or not passes(role, gi, mask, want):
              continue
            pos, rot = tree_pose(geo, worldid, tree, gi)
            hit = intersect(geo, worldid, gi, pos, rot, ray, cut)
            best = owner_closer(nearest, best, hit.dist, gi, int(rank[gi]), max_dist)
      if not nearest.retry:
        break
      # Re-evaluate at the final minimum, with the same role and visibility filters.
      nearest.retry = False
    return best

  return owner_cast
