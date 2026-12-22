"""The nearest owner of a camera ray: the closest geometry whose caller-defined role passes a filter.

`make_owner_cast` builds `owner_cast(geo, worldid, origin, direction, max_dist, role, rank, mask,
want, ninstance) -> OwnerHit`: one nearest-first walk of the scene BVHs (`ordered.py`) and the
analytic planes that only intersects the geometry whose role passes, `(role[slot] & mask) == want`.
A slot is an instance (its index), or a deformable after them (`ninstance` + its flex id). The walk
is the camera's view of the geometry, not of the materials: both faces are hit, no alpha test, the
instances hidden in the world or unseen by its camera rays (`trace.ray_visible`) are passed. Hits
within the traversal's tie window (`instances.closer`) go to the lower `rank`, then to the lower
slot.
"""

from __future__ import annotations

import warp as wp

from raywarp._base.types import RayVisibility, ShapeType
from raywarp.core.kernels.abi.features import PLANES_NONE
from raywarp.core.kernels.abi.rays import SoftwareFields, Trees, new_ray, ray_visible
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
  widen,
)
from raywarp.core.trace.accel.nodes import reciprocal
from raywarp.core.trace.accel.ordered import Cursor, NearStack, next_ordered, start_ordered
from raywarp.core.trace.accel.primitives import RAY_TOL_REL
from raywarp.core.trace.accel.query import make_plane_hit

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.struct
class OwnerHit:
  """The nearest passing slot of an owner walk (-1: none), its distance along the ray and rank."""

  slot: int
  dist: float
  rank: int


@wp.func
def owner_closer(
  # In:
  best: OwnerHit,
  dist: float,
  slot: int,
  rank: int,
) -> OwnerHit:
  """`best`, or slot `slot` hit at `dist` (< 0: no hit) where it is nearer: beyond the tie window
  (`instances.closer`'s, RAY_TOL_REL x max(best distance, 1)), or within it with a lower rank, or the
  same rank and a lower slot."""
  if dist < 0.0:
    return best
  hit = OwnerHit()
  hit.slot = slot
  hit.dist = dist
  hit.rank = rank
  if best.slot < 0:
    if dist < best.dist:
      return hit
    return best
  tol = RAY_TOL_REL * wp.max(best.dist, 1.0)
  if dist < best.dist - tol:
    return hit
  if wp.abs(dist - best.dist) <= tol and (rank < best.rank or (rank == best.rank and slot < best.slot)):
    return hit
  return best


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
def make_owner_cast(*, types: tuple[int, ...], trees: Trees, bound: int = 0):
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
    best.rank = 0
    ray = new_ray(origin, direction, max_dist, False)
    if wp.static(has_planes):
      for k in range(geo.plane_ids.shape[0]):
        gi = geo.plane_ids[k]
        if ray_visible(geo, worldid, gi, wp.static(int(RayVisibility.CAMERA))) and passes(role, gi, mask, want):
          d, _n = plane_hit(geo, worldid, gi, origin, direction)
          best = owner_closer(best, d, gi, int(rank[gi]))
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
        start_ordered(c, tree_id, halves, root, origin, rcp_dir, widen(best.dist))
        while True:
          cut = widen(best.dist)
          prim = next_ordered(c, s, origin, rcp_dir, cut)
          if prim < 0:
            break
          if wp.static(has_flex):
            fp = flex_primitive(geo, worldid, tree, prim)
            if fp >= 0:
              slot = ninstance + geo.flex_prim_flexid[fp]
              if passes(role, slot, mask, want):
                hit = intersect_flex(geo, worldid, fp, ray, cut)
                best = owner_closer(best, hit.dist, slot, int(rank[slot]))
              continue
          gi = resolve(geo, worldid, tree, prim)
          if gi < 0 or not passes(role, gi, mask, want):
            continue
          if not ray_visible(geo, worldid, gi, wp.static(int(RayVisibility.CAMERA))):
            continue
          pos, rot = tree_pose(geo, worldid, tree, gi)
          hit = intersect(geo, worldid, gi, pos, rot, ray, cut)
          best = owner_closer(best, hit.dist, gi, int(rank[gi]))
    return best

  return owner_cast
