"""Unordered scene-BVH ray cast (closest hit / any hit), specialised on the shape types present.

`make_cast_ray` builds `cast_ray(geo, worldid, ray) -> Hit`: it walks the BVH trees of the
traced instances (`Features.trees`: the world tree's group of this world, the shared tree) in
Warp's unordered order and sends each primitive whose leaf box the ray enters to the candidate
pieces of `instances.py`. One node stack is reused across trees (`next_unordered`, nodes read
through `nodes.py`). Keeping the current child outside that stack fits the depth-32 trees
Warp's SAH builder can produce; its public query pushes both children and can overflow there.
`make_shadow_cast` builds the translucent shadow query on the same walk: it multiplies the casters
in by original instance id, so the product does not depend on the order the trees visit them in.

Vendored from MuJoCo Warp (google-deepmind/mujoco_warp@6c33934b3cc0, `_src/ray.py` `ray_bvh`);
the per-primitive arithmetic, alpha skip, back-face rule and tie-break are MuJoCo Warp's (hits are
identical). Changed: geometry / `Ray` / `Hit` structs instead of 37 arguments and a 7-tuple; the
body split into named pieces (`instances.py`); the shared-instance tree; per-world visibility and
compact pose slots; two-sided instances; back faces culled inside the mesh queries (`meshes.py`).
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels import native
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import GeometryFields, Hit, Ray, SoftwareFields, casts_shadow, no_hit, world_entry
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.kernels.queue_fault import (
  FAULT_SHADOW_COUNT,
  FAULT_SHADOW_FACTOR,
  FAULT_SHADOW_INSTANCE,
  FAULT_SHADOW_OPTICS,
  FAULT_SHADOW_PRIMITIVE,
  FAULT_SHADOW_PRODUCT,
  FAULT_SHADOW_REPEAT,
  FAULT_SHADOW_WALK,
  FAULT_SHADOW_WORLD,
  QueueFault,
  latch_shadow_fault,
)
from raywarp.core.trace.accel.instances import (
  SHARED_TREE,
  WORLD_TREE,
  BvhTrees,
  Candidate,
  CutAway,
  TreeOn,
  closer,
  make_candidate,
  make_tree_on,
  tree_root,
  widen,
)
from raywarp.core.trace.accel.nodes import STACK, IntStack, ray_aabb, reciprocal, unordered_int_at, unordered_store

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.struct
class WalkStack:
  """Pending nodes of the unordered traversal, as the slots of their halves in the packed children
  (`packed.py`; dynamically indexed: shared or local memory).

  CUDA blocks <=128 use one shared stack per thread, so a second walk may start only after
  the first finishes. Scene candidates enter mesh queries with distinct stacks, never a walk's.
  """

  node: IntStack


@wp.struct
class Walk:
  """Scalar state of the unordered traversal, read at constant offsets only (registers): the stack
  depth, the node popped next, the current leaf's slots and the traversed tree's arrays.

  `next` is the packed slot of the node visited next (-1: pop the stack): an inner node's second
  child is visited right away, so it never needs a stack entry, and one free entry keeps both
  children. `nodes` / `drops`: nodes tested and children dropped by a full stack, read only by
  counted builds (`Features.counters`; dead stores otherwise).
  """

  count: int
  next: int
  slot: int
  slot_end: int
  halves: wp.uint64
  prims: wp.uint64
  nodes: int
  drops: int


@wp.func(inline=True)
def start_unordered(
  # Out:
  walk: wp.ref[Walk],
  s: wp.ref[WalkStack],
  # In:
  tree_id: wp.uint64,
  halves: wp.uint64,
  root: int,
  origin: wp.vec3,
  rcp_dir: wp.vec3,
  cut: float,
):
  """Resets the walk to the tree below node `root` (`halves`: the tree's packed children) and
  visits the root, which is nobody's packed child, from its own node."""
  walk.halves = halves
  walk.prims = native.bvh_prims(tree_id)
  walk.count = 0
  walk.next = -1
  walk.slot = 0
  walk.slot_end = 0
  node = native.bvh_node_at(native.bvh_lowers(tree_id), native.bvh_uppers(tree_id), root)
  walk.nodes += 1
  if ray_aabb(origin, rcp_dir, node.lower, node.upper, cut) >= 0.0:
    if node.leaf != 0:
      walk.slot = node.left
      walk.slot_end = node.right
    else:
      unordered_store(s.node, 0, 4 * root)
      walk.count = 1
      walk.next = 4 * root + 2


@wp.func(inline=True)
def next_unordered(
  # Out:
  walk: wp.ref[Walk],
  s: wp.ref[WalkStack],
  # In:
  origin: wp.vec3,
  rcp_dir: wp.vec3,
  cut: float,
) -> int:
  """Next primitive whose leaf box the ray enters before `cut`, -1 when done (Warp's
  `bvh_query_next` order)."""
  while walk.slot >= walk.slot_end:
    # Next node: the second child of the last inner node, else the top of the stack.
    slot = walk.next
    if slot >= 0:
      walk.next = -1
    else:
      if walk.count == 0:
        return -1
      walk.count -= 1
      slot = unordered_int_at(s.node, walk.count)
    node = native.packed_child(walk.halves, slot)
    walk.nodes += 1
    if ray_aabb(origin, rcp_dir, node.lower, node.upper, cut) >= 0.0:
      if node.leaf != 0:
        # A leaf hands out its primitives.
        walk.slot = node.left
        walk.slot_end = node.right
      else:
        # An inner node (`left`: its index): left pushed, right next (Warp's order: right
        # first). A popped node always frees a slot, so only a chain of `next` nodes at full
        # depth can drop a child.
        if walk.count < wp.static(STACK):
          unordered_store(s.node, walk.count, 4 * node.left)
          walk.count += 1
        else:
          walk.drops += 1
        walk.next = 4 * node.left + 2
  prim = native.bvh_primitive_at(walk.prims, walk.slot)
  walk.slot += 1
  return prim


@specialize
def make_cast_ray(
  *,
  types: tuple[int, ...],
  first_hit: bool,
  trees: BvhTrees,
  two_sided: bool,
  cut_away: CutAway | None,
  bound: int = 0,
  world_optics: bool = False,
):
  """cast_ray(geo, worldid, ray) -> Hit: the unordered traversal of `trees`, specialised at compile
  time.

  `types`: the `ShapeType` values present (absent types compile out, sparing registers).
  `first_hit`: any-hit query (shadow rays): cheaper mesh / flex queries, returns the first hit
  before `ray.max_dist` (callers test `instance_id != -1`). `trees` (`Features.trees` without the
  planes): the BVHs traversed, shared one first (its hits bound the world's query; it occludes
  most shadow rays), pose indexing, per-world visibility. `two_sided`, `world_optics`: see
  `make_intersect`.
  `cut_away`: the candidates' alpha test (`instances.make_intersect`; None: none). `bound`
  (Features.bound): the trees, visibility table and compact poses compiled in, each walked or read
  where the build word says so (`toggles.GEO_WORLD`, `GEO_SHARED`, `GEO_VISIBLE`, `GEO_COMPACT`).
  """
  world_tree, shared_tree = trees[0], trees[1]
  candidate = make_candidate(
    types=types,
    first_hit=first_hit,
    trees=trees,
    two_sided=two_sided,
    cut_away=cut_away,
    bound=bound,
    world_optics=world_optics,
  )
  ntree = int(world_tree) + int(shared_tree)
  first_tree = SHARED_TREE if shared_tree else WORLD_TREE
  tree_on = make_tree_on(bound=bound)
  return _stack_cast(candidate, tree_on, ntree=ntree, first_tree=first_tree, first_hit=first_hit)


def _stack_cast(candidate: Candidate, tree_on: TreeOn, *, ntree: int, first_tree: int, first_hit: bool):
  """`make_cast_ray`'s depth-safe traversal, shared tree first when present, with one node stack;
  `tree_on`: which trees the scene has (`instances.make_tree_on`)."""

  @wp.func
  @device_generic
  def cast_ray[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    ray: Ray,
  ) -> Hit:
    """Closest (or, any-hit, first) hit of `ray` in this world's trees (instance -1: none)."""
    best = no_hit(ray.max_dist)
    if wp.static(ntree > 0):
      rcp_dir = reciprocal(ray.direction)
      walk = Walk()
      s = WalkStack()
      # A runtime loop over the trees: one inlined copy of the walk and its candidate (a
      # `range(wp.static(...))` loop is unrolled: one copy per tree).
      k = int(0)
      while k < wp.static(ntree):
        tree = wp.where(k == 0, wp.static(first_tree), WORLD_TREE)
        k += 1
        if not tree_on(geo, tree):
          continue
        tree_id, halves, root = tree_root(geo, worldid, tree)
        start_unordered(walk, s, tree_id, halves, root, ray.origin, rcp_dir, widen(best.dist))
        prim = int(-1)
        while True:
          cut = widen(best.dist)
          prim = next_unordered(walk, s, ray.origin, rcp_dir, cut)
          if prim < 0:
            break
          # Any-hit queries keep the exact bound (their meshes test it directly).
          hit = candidate(geo, worldid, tree, prim, ray, wp.where(wp.static(first_hit), best.dist, cut))
          if wp.static(first_hit):
            # Shadow / occlusion rays pass the instances casting no shadow (`types.NO_SHADOW`).
            if hit.dist >= 0.0 and hit.dist < best.dist and casts_shadow(geo, hit.instance_id):
              return hit
          else:
            closer(best, hit)
    return best

  return cast_ray


# Original instance ids a shadow ray keeps per scan of its trees (`make_shadow_cast`): the width of
# its stash, not a bound on the casters it passes.
SHADOW_STASH: Final = 4
# An empty stash entry, above every instance id.
_EMPTY: Final = 2147483647


@wp.struct
class CasterStash:
  """One scan's translucent casters above the shadow ray's cursor: the `SHADOW_STASH` smallest
  original instance ids met, ascending (`_EMPTY` past those met), and how many the scan met.

  The rule every ordinary shadow walk folds its one-off instance transmittances with: scan the
  trees, keep the smallest ids above the cursor (`keep_caster`), multiply them in id order into the
  product carried from the scans before (`make_multiply_kept`), and scan again from the last one
  only while `above` exceeds the stash.
  """

  id0: int
  id1: int
  id2: int
  id3: int
  above: wp.int64


@wp.func(inline=True)
def empty_stash() -> CasterStash:
  """A stash before its scan."""
  stash = CasterStash()
  stash.id0 = wp.static(_EMPTY)
  stash.id1 = wp.static(_EMPTY)
  stash.id2 = wp.static(_EMPTY)
  stash.id3 = wp.static(_EMPTY)
  stash.above = wp.int64(0)
  return stash


@wp.func(inline=True)
def keep_caster(
  # Out:
  stash: wp.ref[CasterStash],
  # In:
  gi: int,
) -> bool:
  """Counts caster `gi` (above the cursor) and keeps it if it is among the smallest; False: `gi` is
  kept already (one instance met twice in a scan)."""
  stash.above += wp.int64(1)
  if gi <= stash.id3:
    if gi == stash.id0 or gi == stash.id1 or gi == stash.id2 or gi == stash.id3:
      return False
    if gi < stash.id2:
      stash.id3 = stash.id2
      if gi < stash.id1:
        stash.id2 = stash.id1
        if gi < stash.id0:
          stash.id1 = stash.id0
          stash.id0 = gi
        else:
          stash.id1 = gi
      else:
        stash.id2 = gi
    else:
      stash.id3 = gi
  return True


@specialize
def make_transmit_entry(*, world_optics: bool):
  """entry(geo, worldid, instance) -> its row of `instance_shadow_transmit` (the world's with
  `world_optics`, `trace.world_entry`)."""

  @wp.func(inline=True)
  @device_generic
  def transmit_entry[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    gi: int,
  ) -> int:
    """Instance gi's row of `instance_shadow_transmit`."""
    if wp.static(world_optics):
      return world_entry(geo.instance_type.shape[0], worldid, gi)
    return gi

  return transmit_entry


@specialize
def make_multiply_kept(*, world_optics: bool):
  """multiply_kept(geo, worldid, t, stash) -> `t` times the kept casters' transmittances in id
  order, rounded to f32 after each (`CasterStash`; rows checked by the scan that kept them)."""
  transmit_entry = make_transmit_entry(world_optics=world_optics)

  @wp.func(inline=True)
  @device_generic
  def multiply_kept[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    t: wp.vec3,
    stash: CasterStash,
  ) -> wp.vec3:
    """The running product times this scan's kept casters."""
    p = t
    if stash.above > wp.int64(0):
      p = wp.cw_mul(p, geo.instance_shadow_transmit[transmit_entry(geo, worldid, stash.id0)])
    if stash.above > wp.int64(1):
      p = wp.cw_mul(p, geo.instance_shadow_transmit[transmit_entry(geo, worldid, stash.id1)])
    if stash.above > wp.int64(2):
      p = wp.cw_mul(p, geo.instance_shadow_transmit[transmit_entry(geo, worldid, stash.id2)])
    if stash.above > wp.int64(3):
      p = wp.cw_mul(p, geo.instance_shadow_transmit[transmit_entry(geo, worldid, stash.id3)])
    return p

  return multiply_kept


@wp.func
def rejected(
  # In:
  fault: QueueFault,
  kind: int,
  worldid: int,
  ray: wp.int64,
  scan: int,
  cursor: int,
  gi: int,
  value: wp.int64,
  limit: wp.int64,
) -> wp.vec3:
  """0, the transmittance of a shadow ray whose query broke, after recording the fault
  (`queue_fault.latch_shadow_fault`)."""
  latch_shadow_fault(fault, kind, worldid, ray, scan, cursor, gi, value, limit)
  return wp.vec3(0.0)


@wp.func(inline=True)
@device_generic
def primitive_instance[G: SoftwareFields](
  # In:
  geo: G,
  worldid: int,
  tree: int,
  prim: int,
) -> tuple[int, int, int, int]:
  """(fault kind (0: none), original instance id (-1: a deformable primitive), offending value,
  its bound) of BVH primitive `prim` of `tree`, checked before any table is read with it."""
  gi = int(-1)
  if tree == SHARED_TREE:
    if prim < 0 or prim >= geo.shared_ids.shape[0]:
      return wp.static(FAULT_SHADOW_PRIMITIVE), -1, prim, geo.shared_ids.shape[0]
    gi = geo.shared_ids[prim]
  else:
    group = geo.bvh_ninstance + geo.bvh_nflexprim
    local = prim - worldid * group
    if local < 0 or local >= group:
      return wp.static(FAULT_SHADOW_PRIMITIVE), -1, prim, group
    if local >= geo.bvh_ninstance:
      return 0, -1, 0, 0
    if local >= geo.enabled_instance_ids.shape[0]:
      return wp.static(FAULT_SHADOW_PRIMITIVE), -1, prim, geo.enabled_instance_ids.shape[0]
    gi = geo.enabled_instance_ids[local]
  if gi < 0 or gi >= geo.instance_type.shape[0]:
    return wp.static(FAULT_SHADOW_INSTANCE), gi, gi, geo.instance_type.shape[0]
  return 0, gi, 0, 0


@specialize
def make_shadow_cast(  # noqa: C901, PLR0915 (one checked walk per scan)
  *,
  types: tuple[int, ...],
  trees: BvhTrees,
  two_sided: bool,
  cut_away: CutAway | None,
  bound: int = 0,
  world_optics: bool = False,
  switch_translucent: bool = False,
):
  """cast_shadow(geo, worldid, ray) -> RGB transmittance: the any-hit walk of `make_cast_ray`
  whose translucent casters (`instances.translucent_caster`) pass the ray, multiplied in by their
  original instance id, smallest first, whatever order the trees hand them out in; an opaque one
  (or a deformable) ends it with 0 (the OptiX shadow trace's any-hit rule,
  `trace/optix/device/trace.make_shadow`); `bound`, `world_optics` (the world's transmittance,
  `trace.world_entry`): as `make_cast_ray`'s.

  Each scan walks every tree of the world with the same ray and bounds and folds the casters above
  the cursor by the `CasterStash` rule; only a ray passing more casters than the stash scans again,
  past the ones already in. The first scan also returns 0 at the first blocker and counts the
  casters; each later scan must find exactly the ones left. A broken table or traversal is recorded
  in `geo.shadow_fault` (`queue_fault.latch_shadow_fault`) and gives 0.
  """
  world_tree, shared_tree = trees[0], trees[1]
  candidate = make_candidate(
    types=types,
    first_hit=True,
    trees=trees,
    two_sided=two_sided,
    cut_away=cut_away,
    bound=bound,
    world_optics=world_optics,
  )
  ntree = int(world_tree) + int(shared_tree)
  first_tree = SHARED_TREE if shared_tree else WORLD_TREE
  tree_on = make_tree_on(bound=bound)
  transmit_entry = make_transmit_entry(world_optics=world_optics)
  multiply_kept = make_multiply_kept(world_optics=world_optics)

  @wp.func
  @device_generic
  def cast_shadow[G: SoftwareFields](  # noqa: C901, PLR0915 (one checked walk per scan)
    # In:
    geo: G,
    worldid: int,
    ray: Ray,
  ) -> wp.vec3:
    """Transmittance of `ray` through this world's trees (see `make_shadow_cast`)."""
    t = wp.vec3(1.0)
    if wp.static(ntree > 0):
      fault = geo.shadow_fault
      ray_id = geo.shadow_ray
      nworld = geo.group_root.shape[0]
      ninstance = geo.instance_type.shape[0]
      nrow = geo.instance_shadow_transmit.shape[0]
      rcp_dir = reciprocal(ray.direction)
      cut = widen(ray.max_dist)
      walk = Walk()
      s = WalkStack()
      cursor = int(-1)
      scan = int(0)
      left = wp.int64(0)
      while True:
        stash = empty_stash()
        k = int(0)
        while k < wp.static(ntree):
          tree = wp.where(k == 0, wp.static(first_tree), WORLD_TREE)
          k += 1
          if not tree_on(geo, tree):
            continue
          if worldid < 0 or worldid >= nworld:
            return rejected(
              fault, wp.static(FAULT_SHADOW_WORLD), worldid, ray_id, scan, cursor, -1, wp.int64(worldid), wp.int64(nworld)
            )
          tree_id, halves, root = tree_root(geo, worldid, tree)
          start_unordered(walk, s, tree_id, halves, root, ray.origin, rcp_dir, cut)
          prim = int(-1)
          while True:
            prim = next_unordered(walk, s, ray.origin, rcp_dir, cut)
            if prim < 0:
              break
            bad, gi, value, limit = primitive_instance(geo, worldid, tree, prim)
            if bad != 0:
              return rejected(fault, bad, worldid, ray_id, scan, cursor, gi, wp.int64(value), wp.int64(limit))
            # A later scan only looks for the casters above the cursor (blockers ended the first).
            if scan > 0 and gi <= cursor:
              continue
            hit = candidate(geo, worldid, tree, prim, ray, ray.max_dist)
            if hit.dist < 0.0 or hit.dist >= ray.max_dist or not casts_shadow(geo, hit.instance_id):
              continue
            if scan == 0:
              if wp.static(switch_translucent):
                if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) == 0:
                  return wp.vec3(0.0)
              if hit.instance_id < 0:
                return wp.vec3(0.0)
              entry = transmit_entry(geo, worldid, gi)
              if entry >= nrow:
                return rejected(
                  fault, wp.static(FAULT_SHADOW_OPTICS), worldid, ray_id, scan, cursor, gi, wp.int64(entry), wp.int64(nrow)
                )
              factor = geo.instance_shadow_transmit[entry]
              for c in range(3):
                if not wp.isfinite(factor[c]):
                  bits = wp.int64(wp.cast(factor[c], wp.int32))
                  return rejected(fault, wp.static(FAULT_SHADOW_FACTOR), worldid, ray_id, scan, cursor, gi, bits, wp.int64(c))
              if wp.max(factor[0], wp.max(factor[1], factor[2])) <= 0.0:
                return wp.vec3(0.0)
            if not keep_caster(stash, gi):
              return rejected(
                fault, wp.static(FAULT_SHADOW_REPEAT), worldid, ray_id, scan, cursor, gi, wp.int64(gi), wp.int64(-1)
              )
        if walk.drops != 0:
          return rejected(
            fault, wp.static(FAULT_SHADOW_WALK), worldid, ray_id, scan, cursor, -1, wp.int64(walk.drops), wp.int64(0)
          )
        if scan == 0:
          left = stash.above
          if left > wp.int64(ninstance):
            return rejected(fault, wp.static(FAULT_SHADOW_COUNT), worldid, ray_id, scan, cursor, -1, left, wp.int64(ninstance))
        elif stash.above != left or stash.above == wp.int64(0):
          return rejected(fault, wp.static(FAULT_SHADOW_COUNT), worldid, ray_id, scan, cursor, stash.id0, stash.above, left)
        t = multiply_kept(geo, worldid, t, stash)
        if stash.above <= wp.int64(wp.static(SHADOW_STASH)):
          break
        left = stash.above - wp.int64(wp.static(SHADOW_STASH))
        cursor = stash.id3
        scan += 1
      for c in range(3):
        if not wp.isfinite(t[c]):
          bits = wp.int64(wp.cast(t[c], wp.int32))
          return rejected(fault, wp.static(FAULT_SHADOW_PRODUCT), worldid, ray_id, scan, cursor, -1, bits, wp.int64(c))
    return t

  return cast_shadow
