"""Unordered scene-BVH ray cast (closest hit / any hit), specialised on the shape types present.

`make_cast_ray` builds `cast_ray(geo, worldid, ray) -> Hit`: it walks the BVH trees of the
traced instances (`Features.trees`: the world tree's group of this world, the shared tree) in
Warp's unordered order and sends each primitive whose leaf box the ray enters to the candidate
pieces of `instances.py`. One node stack is reused across trees (`next_unordered`, nodes read
through `nodes.py`). Keeping the current child outside that stack fits the depth-32 trees
Warp's SAH builder can produce; its public query pushes both children and can overflow there.

Vendored from MuJoCo Warp (google-deepmind/mujoco_warp@6c33934b3cc0, `_src/ray.py` `ray_bvh`);
the per-primitive arithmetic, alpha skip, back-face rule and tie-break are MuJoCo Warp's (hits are
identical). Changed: geometry / `Ray` / `Hit` structs instead of 37 arguments and a 7-tuple; the
body split into named pieces (`instances.py`); the shared-instance tree; per-world visibility and
compact pose slots; two-sided instances; back faces culled inside the mesh queries (`meshes.py`).
"""

from __future__ import annotations

import warp as wp

from raywarp._base.types import LeafOptic, ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import Hit, Ray, SoftwareFields, casts_shadow, no_hit, world_transmit
from raywarp.core.kernels.abi.tables import batched, instance_rgba
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.kernels.medium import MediaView, on_shells, shell_hit
from raywarp.core.shade.lights.bvh import LightExtras, shadow_linked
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
  translucent_caster,
  tree_root,
  widen,
)
from raywarp.core.trace.accel.nodes import STACK, IntStack, ray_aabb, reciprocal, unordered_int_at, unordered_store
from raywarp.scene.model.shader_graph import ROOT_NLEAF
from raywarp.scene.model.types import AlphaMode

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
  shadow_walk: bool = False,
):
  """cast_ray(geo, worldid, ray) -> Hit: the unordered traversal of `trees`, specialised at compile
  time. `shadow_walk` instead takes a `ShadowQuery` and reports other hits at the closest distance.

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
  return _stack_cast(candidate, tree_on, ntree=ntree, first_tree=first_tree, first_hit=first_hit, shadow_walk=shadow_walk)


def _stack_cast(candidate: Candidate, tree_on: TreeOn, *, ntree: int, first_tree: int, first_hit: bool, shadow_walk: bool):
  """`make_cast_ray`'s depth-safe traversal, shared tree first when present, with one node stack."""

  @wp.func
  @device_generic
  def cast_filtered[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    ray: Ray,
    select: ShadowQuery,
    first: Hit,
    tied: bool,
  ) -> tuple[Hit, bool]:
    """Closest (or, any-hit, first) hit of `ray` in this world's trees (instance -1: none)."""
    best = first
    ties = tied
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
          if wp.static(shadow_walk):
            hit = candidate(geo, worldid, tree, prim, ray, cut, select.coverage)
            best, ties = closest_caster(geo, worldid, select, ray.max_dist, best, ties, hit)
          else:
            hit = candidate(geo, worldid, tree, prim, ray, wp.where(wp.static(first_hit), best.dist, cut))
            if wp.static(first_hit):
              # Shadow / occlusion rays pass the instances casting no shadow (`types.NO_SHADOW`).
              if hit.dist >= 0.0 and hit.dist < best.dist and casts_shadow(geo, hit.instance_id):
                return hit, False
            else:
              closer(best, hit)
    return best, ties

  @wp.func
  @device_generic
  def cast_ray[G: SoftwareFields](geo: G, worldid: int, ray: Ray) -> Hit:
    hit, _tied = cast_filtered(geo, worldid, ray, ShadowQuery(), no_hit(ray.max_dist), False)
    return hit

  if shadow_walk:
    return cast_filtered
  return cast_ray


@specialize
def make_caster_pass(*, world_optics: bool, switch_translucent: bool):
  """caster_pass(geo, worldid, hit) -> the RGB transmittance a shadow ray keeps past the caster
  `hit` (0: blocked): its translucent shadow transmittance (`instances.translucent_caster`;
  `world_optics`: the world's, `trace.world_entry`), 0 for an opaque one or, with
  `switch_translucent`, any one while the build's `toggles.TRANSLUCENT_SHADOWS` switch is off."""

  @wp.func(inline=True)
  @device_generic
  def caster_pass[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    hit: Hit,
  ) -> wp.vec3:
    """The transmittance past caster `hit` (see `make_caster_pass`)."""
    if wp.static(switch_translucent):
      if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) == 0:
        return wp.vec3(0.0)
    if wp.static(world_optics):
      # The world's transmittance read once (the per-instance form's two reads measured slower
      # with per-world entries on A100).
      passed = wp.vec3(0.0)
      if hit.instance_id >= 0:
        passed = world_transmit(geo, worldid, hit.instance_id)
      return passed
    if hit.instance_id >= 0 and translucent_caster(geo, hit.instance_id):
      return geo.instance_shadow_transmit[hit.instance_id]
    return wp.vec3(0.0)

  return caster_pass


@specialize
def make_shadow_cast(  # noqa: C901, PLR0915 (the shadow walk and its medium-shell variant)
  *,
  types: tuple[int, ...],
  trees: BvhTrees,
  two_sided: bool,
  cut_away: CutAway | None,
  bound: int = 0,
  world_optics: bool = False,
  switch_translucent: bool = False,
  shells: bool = False,
  graphs: bool = False,
):
  """cast_shadow(geo, worldid, ray) -> RGB transmittance: the any-hit walk of `make_cast_ray`
  whose translucent candidates (`instances.translucent_caster`) multiply their shadow transmittance
  in and are passed (each instance is one BVH primitive: met once per walk), an opaque one ending
  it with 0 (the OptiX shadow trace's any-hit rule, `trace/optix/device/trace.make_shadow`);
  `bound`, `world_optics` (the world's transmittance, `trace.world_entry`): as `make_cast_ray`'s.

  `shells`: cast_shadow(geo, worldid, ray, media, extras, li) passes every instance bounding a
  medium (`kernels.medium.on_shells`, `media` a `MediaView`) untouched, the ordered walk of
  `query.make_ordered_shadow` accounting for its boundaries, and every instance that casts no
  shadow for light row `li` under `extras`' shadow links (`bvh.shadow_linked`; li < 0: all cast).
  A media walk leaves all planes and, when `coverage` is set, native continuous coverage to
  the ordered queries. With `graphs` it leaves surface graphs (`roots`) to them too."""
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
  caster_pass = make_caster_pass(world_optics=world_optics, switch_translucent=switch_translucent)

  @wp.func
  @device_generic
  def cast_shadow[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    ray: Ray,
  ) -> wp.vec3:
    """Transmittance of `ray` through this world's trees (see `make_shadow_cast`)."""
    t = wp.vec3(1.0)
    if wp.static(ntree > 0):
      rcp_dir = reciprocal(ray.direction)
      walk = Walk()
      s = WalkStack()
      k = int(0)
      while k < wp.static(ntree):
        tree = wp.where(k == 0, wp.static(first_tree), WORLD_TREE)
        k += 1
        if not tree_on(geo, tree):
          continue
        tree_id, halves, root = tree_root(geo, worldid, tree)
        start_unordered(walk, s, tree_id, halves, root, ray.origin, rcp_dir, widen(ray.max_dist))
        prim = int(-1)
        while True:
          prim = next_unordered(walk, s, ray.origin, rcp_dir, widen(ray.max_dist))
          if prim < 0:
            break
          hit = candidate(geo, worldid, tree, prim, ray, ray.max_dist)
          if hit.dist >= 0.0 and hit.dist < ray.max_dist and casts_shadow(geo, hit.instance_id):
            passed = caster_pass(geo, worldid, hit)
            if wp.max(passed[0], wp.max(passed[1], passed[2])) <= 0.0:
              return wp.vec3(0.0)
            t = wp.cw_mul(t, passed)
    return t

  @wp.func
  @device_generic
  def cast_shadow_media[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    ray: Ray,
    media: MediaView,
    extras: wp.array1d[LightExtras],
    li: int,
    roots: wp.array2d[wp.int32],
    optics: wp.array2d[wp.float32],
    coverage: bool,
  ) -> wp.vec3:
    """Transmittance of the ordinary instances not owned by the ordered walk."""
    t = wp.vec3(1.0)
    if wp.static(ntree > 0):
      rcp_dir = reciprocal(ray.direction)
      walk = Walk()
      s = WalkStack()
      k = int(0)
      while k < wp.static(ntree):
        tree = wp.where(k == 0, wp.static(first_tree), WORLD_TREE)
        k += 1
        if not tree_on(geo, tree):
          continue
        tree_id, halves, root = tree_root(geo, worldid, tree)
        start_unordered(walk, s, tree_id, halves, root, ray.origin, rcp_dir, widen(ray.max_dist))
        prim = int(-1)
        while True:
          prim = next_unordered(walk, s, ray.origin, rcp_dir, widen(ray.max_dist))
          if prim < 0:
            break
          hit = candidate(geo, worldid, tree, prim, ray, ray.max_dist)
          if hit.dist >= 0.0 and hit.dist < ray.max_dist and casts_shadow(geo, hit.instance_id):
            gi = hit.instance_id
            if gi >= 0 and geo.instance_type[gi] == int(ShapeType.PLANE):
              continue
            if on_shells(media.table, media.shells, geo, worldid, gi):
              continue
            if wp.static(graphs):
              if graph_surface(geo, roots, worldid, gi):
                continue
            if coverage and coverage_material(geo, optics, worldid, gi) >= 0:
              continue
            if li >= 0 and extras.shape[0] > 0 and not shadow_linked(extras[0], li, gi):
              continue
            passed = caster_pass(geo, worldid, hit)
            if wp.max(passed[0], wp.max(passed[1], passed[2])) <= 0.0:
              return wp.vec3(0.0)
            t = wp.cw_mul(t, passed)
    return t

  if shells:
    return cast_shadow_media
  return cast_shadow


@wp.func
@device_generic
def graph_surface[G: SoftwareFields](
  # Model:
  geo: G,
  roots: wp.array2d[wp.int32],
  # In:
  worldid: int,
  instance: int,
) -> bool:
  """Whether instance `instance` shows a material with a graph of surface leaves in world
  `worldid` (`roots`: `GraphTables.roots`)."""
  if instance < 0:
    return False
  m = batched(geo.instance_material, worldid, instance)
  return m >= 0 and m < roots.shape[0] and roots[m, wp.static(ROOT_NLEAF)] > 0


@wp.func
@device_generic
def coverage_material[G: SoftwareFields](geo: G, optics: wp.array2d[float], worldid: int, instance: int) -> int:
  """Native continuous coverage is owned by the ordered walk, even if its old shadow row is zero."""
  if instance < 0:
    return -1
  m = batched(geo.instance_material, worldid, instance)
  if m < 0 or m >= optics.shape[0]:
    return -1
  mode = int(optics[m, wp.static(int(LeafOptic.ALPHA_MODE))])
  if mode == wp.static(int(AlphaMode.BLEND)):
    return m
  # A live alpha or an instance color can uncover an authored opaque, non-transmitting row.
  if mode == wp.static(int(AlphaMode.OPAQUE)) and optics[m, wp.static(int(LeafOptic.TRANSMISSION))] == 0.0:
    rgba, _row = instance_rgba(
      geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, instance
    )
    if rgba[3] < 1.0:
      return m
  return -1


@wp.struct
class ShadowQuery:
  """The ordered walk's caster filter and its cursor within an exact-distance group."""

  media: MediaView
  roots: wp.array2d[wp.int32]
  optics: wp.array2d[wp.float32]
  extras: wp.array1d[LightExtras]
  li: int
  opaque: bool
  coverage: bool
  graphs: bool
  group_t: float  # < 0: find the next distance, otherwise keep only this distance
  after: int  # keep lower instance ids at group_t
  only: int  # != -1: re-query this instance at group_t to restore a pending branch


@wp.func
@device_generic
def closest_caster[G: SoftwareFields](
  geo: G, worldid: int, select: ShadowQuery, limit: float, best: Hit, tied: bool, hit: Hit
) -> tuple[Hit, bool]:
  """Select a legal crossing before it can bound the traversal; report exact ties for the walk."""
  gi = hit.instance_id
  if gi == -1 or hit.dist < 0.0 or hit.dist >= limit:
    return best, tied
  if select.group_t >= 0.0:
    if hit.dist != select.group_t:
      return best, tied
    if select.only != -1:
      if gi != select.only:
        return best, tied
    elif gi >= select.after:
      return best, tied
  if not casts_shadow(geo, gi):
    return best, tied
  if select.li >= 0 and select.extras.shape[0] > 0 and not shadow_linked(select.extras[0], select.li, gi):
    return best, tied
  if not select.opaque:
    plane = gi >= 0 and geo.instance_type[gi] == int(ShapeType.PLANE)
    graphed = select.graphs and graph_surface(geo, select.roots, worldid, gi)
    cover = select.coverage and coverage_material(geo, select.optics, worldid, gi) >= 0
    if not (plane or graphed or cover):
      sm = shell_hit(select.media.table, select.media.shells, geo, worldid, gi, hit.face_id)
      if sm[0] < 0:
        return best, tied
  if best.instance_id == -1 or hit.dist < best.dist:
    return hit, False
  if hit.dist == best.dist and gi != best.instance_id:
    if gi > best.instance_id:
      return hit, True
    return best, True
  return best, tied
