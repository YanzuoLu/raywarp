"""The software ray queries: `make_trace` builds the `trace_closest` / `trace_any` pair of a
`Tracer`.

A query intersects the analytic planes kept out of the BVHs (`GeometryFields.plane_ids`, run-time
data; `Features.planes` none: no plane code; with shared scenery the worlds' trees stay small),
then traverses the scene BVHs (`ordered.py` nearest-first, or `cast.py` unordered) with the
planes' closest hit as its bound.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple, final

import warp as wp

from raywarp._base.types import TWO_SIDED, ShapeType
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_NONE, Features
from raywarp.core.kernels.abi.rays import (
  SHADOW_RAY,
  AlphaTest,
  BodyAny,
  BodyClosest,
  CastRay,
  GeometryFields,
  Hit,
  ProbeFeatures,
  SoftwareFields,
  TraceFeatures,
  Tracer,
  Trees,
  instance_pose,
  new_ray,
  no_hit,
  offset_floor,
  ray_kind,
  ray_offset,
  ray_visible,
  widen,
  world_transmit,
  world_twosided,
)
from raywarp.core.kernels.abi.tables import batched, instance_rgba, instance_visible
from raywarp.core.kernels.generic import compiled_out, device_generic, specialize
from raywarp.core.kernels.medium import (
  ERROR_SHADOW_EVENTS,
  MediaView,
  MediumTable,
  Shells,
  cross_hit,
  fresnel_dielectric,
  interface_at,
  report,
  row_ior,
  segment_transmittance,
  shell_hit,
  top_medium,
)
from raywarp.core.shade.lights.bvh import LightExtras
from raywarp.core.shade.materials.evaluate import make_native_shadow_tint
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace.accel import cutout, nodes
from raywarp.core.trace.accel.cast import graph_surface, linked_caster, make_cast_ray, make_caster_pass, make_shadow_cast
from raywarp.core.trace.accel.instances import BvhTrees, CutAway, HitFilter, closer, culled
from raywarp.core.trace.accel.ordered import make_ordered_cast
from raywarp.core.trace.accel.primitives import RAY_TOL_REL, ray_plane

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# plane_hit(geo, worldid, gi, origin, direction) -> (distance (< 0: no hit), normal).
type PlaneHit = Callable[[GeometryFields, int, int, wp.vec3, wp.vec3], tuple[float, wp.vec3]]


@specialize
def make_plane_hit(
  *,
  cull_backfaces: bool,
  compact: bool,
  visibility: bool,
  two_sided: bool,
  cut_away: CutAway | None = None,
  first_hit: bool = False,
  bound: int = 0,
  switches: int = 0,
  world_optics: bool = False,
):
  """The `PlaneHit` query: plane gi intersected analytically; transparent or hidden planes are not
  hit; `two_sided`: planes flagged `TWO_SIDED` in `geo.instance_twosided` are not culled (the
  world's flags with `world_optics`, Features.world_optics: `trace.world_entry`);
  `cut_away`: the alpha test (a plane is crossed once: a discarded hit is no hit; None: none);
  `first_hit`: the occlusion and shadow queries' test, which tests a cut-out plane unculled (as the
  traversals test a cut-out instance's crossings, `instances.make_cut_analytic`);
  `bound` (Features.bound): the visibility table and compact poses compiled in are read where the
  build word says so
  (`toggles.GEO_VISIBLE`, `GEO_COMPACT`); `switches` (Features.switches): culling a run-time
  setting read at run time (`toggles.setting`, `toggles.BACKFACE_CULLING`)."""
  pose = instance_pose(compact=compact, bound=bound)
  gate = toggles.bound_on(bound)
  setting = toggles.setting(switches, bound)
  alpha = cut_away is not None
  cut_first = alpha and first_hit  # the closest query's back faces of cut-out planes
  cut_out = cutout.cut_out if cut_first else compiled_out

  @wp.func
  @device_generic
  def plane_hit[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    gi: int,
    origin: wp.vec3,
    direction: wp.vec3,
  ) -> tuple[float, wp.vec3]:
    """(distance (< 0: no hit), normal) of plane `gi`."""
    d = float(-1.0)
    n = wp.vec3(0.0)
    rgba, _ = instance_rgba(geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, gi)
    show = rgba[3] != 0.0
    if wp.static(visibility):
      if gate(geo.bits, wp.static(toggles.GEO_VISIBLE)):
        show = show and instance_visible(geo.visible_slot, geo.instance_visible, worldid, gi)
    if show:
      pos, mat = pose(geo, worldid, gi)
      d, n = ray_plane(pos, mat, batched(geo.instance_size, worldid, gi), origin, direction)
      if wp.static(cull_backfaces):
        cull = setting(geo.rt.flags, geo.bits2, wp.static(toggles.BACKFACE_CULLING))
        if wp.static(two_sided):
          if gate(geo.bits, wp.static(toggles.SCENE_TWO_SIDED)):
            if wp.static(world_optics):
              cull = cull and (world_twosided(geo, worldid, gi) & wp.static(TWO_SIDED)) == 0
            else:
              cull = cull and (geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
        if wp.static(cut_first):
          # A back face read only: a cut-out plane is tested unculled.
          if cull and d >= 0.0 and wp.dot(direction, n) > 0.0:
            cull = not cut_out(geo, worldid, gi)
        d = culled(direction, cull, d, n)
      if wp.static(alpha):
        if d >= 0.0:
          hit = no_hit(d)
          hit.instance_id = gi
          hit.normal = n
          if cut_away(geo, worldid, hit, origin + direction * d, direction):  # pyrefly: ignore[not-callable]  # wp.static(alpha)
            d = -1.0
    return d, n

  return plane_hit


@final
class PlaneQueries(NamedTuple):
  """The analytic planes' queries of one plane form (`make_plane_queries`), shared by both
  backends.

  Attributes:
    closest: closest(geo, worldid, origin, direction, hit, skip=0) -> `hit` or a closer plane hit
      (`instances.closer`'s tie-break: the higher instance wins).
    any: any(geo, worldid, origin, direction, max_dist, skip=SHADOW_RAY) -> the instance of a plane
      hit before max_dist, -1: none.
    shadow: shadow(geo, worldid, origin, direction, max_dist, skip=SHADOW_RAY) -> the planes' RGB
      transmittance (a translucent plane multiplies its `instance_shadow_transmit`, an opaque one
      gives 0).

  Each meets the planes the rays of its `Ray.skip` `skip` see (`trace.ray_visible`).
  """

  closest: Callable[[GeometryFields, int, wp.vec3, wp.vec3, Hit, int], Hit]
  any: Callable[[GeometryFields, int, wp.vec3, wp.vec3, float, int], int]
  shadow: Callable[[GeometryFields, int, wp.vec3, wp.vec3, float, int], wp.vec3]


@specialize
def make_plane_queries(
  plane_hit: PlaneHit,
  occluder_hit: PlaneHit,
  *,
  world_optics: bool = False,
  switch_translucent: bool = False,
  accept: HitFilter | None = None,
):
  """The `PlaneQueries` over the instances of `GeometryFields.plane_ids` (run-time data): a loop
  over the table, one plane test in the code per query (unrolled chunks of 4 cost a one-plane
  robot scene's fast raygen 7 757 PTX instructions against 4 996; the plane ids compiled
  in, 4 589); `occluder_hit`: the occlusion and shadow queries' test (`make_plane_hit(first_hit=)`;
  `plane_hit` itself without an alpha test); `world_optics`: the shadow query reads the world's
  transmittance (Features.world_optics). Builds with PLANES_NONE compile none of it: the queries'
  callers skip them (`wp.static`)."""
  return PlaneQueries(
    _closest_planes(plane_hit, accept),
    _any_plane(occluder_hit),
    _planes_shadow(occluder_hit, world_optics=world_optics, switch_translucent=switch_translucent),
  )


@specialize
def _closest_planes(plane_hit: PlaneHit, accept: HitFilter | None):
  """`PlaneQueries.closest`."""
  filtered = accept is not None
  select_hit = accept if accept is not None else compiled_out

  @wp.func
  @device_generic
  def closest_step[G: GeometryFields, Q](
    # In:
    geo: G,
    worldid: int,
    k: int,
    origin: wp.vec3,
    direction: wp.vec3,
    best: Hit,
    skip: int,
    selection: Q,
  ) -> Hit:
    """`best` or plane k's hit, whichever is closer (none where the ray does not see the plane)."""
    gi = geo.plane_ids[k]
    if not ray_visible(geo, worldid, gi, ray_kind(skip)):
      return best
    d, n = plane_hit(geo, worldid, gi, origin, direction)
    hit = no_hit(d)
    hit.instance_id = gi
    hit.normal = n
    if wp.static(filtered):
      if d < 0.0 or not select_hit(geo, worldid, hit, selection):
        return best
    closer(best, hit)
    return best

  @wp.func
  @device_generic
  def closest[G: GeometryFields, Q](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    hit: Hit,
    skip: int = 0,
    selection: Q = 0,
  ) -> Hit:
    """`hit` or a closer hit of a plane the ray sees (`Ray.skip` `skip`)."""
    best = hit
    for k in range(geo.plane_ids.shape[0]):
      best = closest_step(geo, worldid, k, origin, direction, best, skip, selection)
    return best

  return closest


@specialize
def _any_plane(plane_hit: PlaneHit):
  """`PlaneQueries.any`."""

  @wp.func
  @device_generic
  def any_step[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    k: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int,
  ) -> int:
    """Plane k's instance if it is hit before max_dist, -1: not (or one the ray does not see)."""
    gi = geo.plane_ids[k]
    if not ray_visible(geo, worldid, gi, ray_kind(skip)):
      return -1
    d, _n = plane_hit(geo, worldid, gi, origin, direction)
    if d >= 0.0 and d < max_dist:
      return gi
    return -1

  @wp.func
  @device_generic
  def any_plane[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int = SHADOW_RAY,
  ) -> int:
    """A plane hit before max_dist (its instance id) of a plane the ray sees (`Ray.skip` `skip`),
    -1: none."""
    for k in range(geo.plane_ids.shape[0]):
      gi = any_step(geo, worldid, k, origin, direction, max_dist, skip)
      if gi != -1:
        return gi
    return -1

  return any_plane


@specialize
def _planes_shadow(plane_hit: PlaneHit, *, world_optics: bool, switch_translucent: bool = False):
  """`PlaneQueries.shadow` (`world_optics`: the world's transmittance, `trace.world_entry`)."""

  @wp.func
  @device_generic
  def shadow_step[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    k: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int,
    t: wp.vec3,
  ) -> wp.vec3:
    """`t` times plane k's transmittance if it is crossed before max_dist (0: blocked; a plane the
    ray does not see is passed)."""
    gi = geo.plane_ids[k]
    if not ray_visible(geo, worldid, gi, ray_kind(skip)):
      return t
    d, _n = plane_hit(geo, worldid, gi, origin, direction)
    if d >= 0.0 and d < max_dist:
      if wp.static(switch_translucent):
        if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) == 0:
          return wp.vec3(0.0)
      if wp.static(world_optics):
        pt = world_transmit(geo, worldid, gi)
      else:
        pt = geo.instance_shadow_transmit[gi]
      if wp.max(pt[0], wp.max(pt[1], pt[2])) <= 0.0:
        return wp.vec3(0.0)
      return wp.cw_mul(t, pt)
    return t

  @wp.func
  @device_generic
  def shadow[G: GeometryFields](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int = SHADOW_RAY,
  ) -> wp.vec3:
    """The transmittance before max_dist of the planes the ray sees (`Ray.skip` `skip`; 0: an
    opaque plane blocks)."""
    t = wp.vec3(1.0)
    for k in range(geo.plane_ids.shape[0]):
      t = shadow_step(geo, worldid, k, origin, direction, max_dist, skip, t)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return t
    return t

  return shadow


@wp.func
def plane_or_hit(
  # In:
  plane: Hit,
  hit: Hit,
) -> Hit:
  """The BVH hit, or the plane hit when the BVHs found nothing or it wins the tie (matching
  `instances.closer`: deformables, instance `FLEX_HIT`, lose ties)."""
  if plane.instance_id >= 0:
    if hit.instance_id == -1:
      return plane
    tol = RAY_TOL_REL * wp.max(hit.dist, 1.0)
    if plane.dist < hit.dist - tol or (wp.abs(plane.dist - hit.dist) <= tol and plane.instance_id > hit.instance_id):
      return plane
  return hit


def module_options(trees: Trees, *, ordered: bool = False) -> dict[str, wp.ModuleBuildOptions]:
  """Warp module options of kernels inlining `make_trace`'s queries.

  The native BVH node accessors for either depth-safe traversal (`cast.make_cast_ray`,
  `ordered.make_ordered_cast`).
  """
  if ordered or trees[0] or trees[1]:
    nodes.require_compatible()
    return {"extra_build_options": nodes.BUILD_OPTIONS}
  return {}


@specialize
def make_culls(cull_backfaces: bool, switches: int):
  """culls(flags) -> whether the software queries' rays cull back faces: compiled in
  (`cull_backfaces`) and, a tier build's run-time switch (`toggles.BACKFACE_CULLING` among
  `switches`), on in the launch's `Toggles.flags`."""
  on = toggles.switch(switches)

  @wp.func
  def culls(
    # In:
    flags: int,
  ) -> bool:
    """Whether the rays cull back faces (see `make_culls`)."""
    if wp.static(cull_backfaces):
      return on(flags, wp.static(toggles.BACKFACE_CULLING))
    return False

  return culls


@specialize
def make_any(cast_any: CastRay, planes: PlaneQueries | None, *, culls: Callable[[int], bool]):
  """trace_any: whether anything is hit, from the planes' (None: no plane code) and the BVHs'
  any-hit queries (`culls`: `make_culls`)."""
  has_planes = planes is not None
  any_plane = planes.any if planes is not None else compiled_out

  @wp.func
  @device_generic
  def trace_any[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int = SHADOW_RAY,
  ) -> bool:
    """Whether anything the ray sees (`Ray.skip` `skip`) is hit before `max_dist` (the first hit
    found, not the closest)."""
    ray = new_ray(origin, direction, max_dist, culls(geo.rt.flags), skip)
    if wp.static(has_planes):
      if any_plane(geo, worldid, origin, direction, max_dist, skip) != -1:
        return True
    return cast_any(geo, worldid, ray).instance_id != -1

  return trace_any


@specialize
def make_trace(
  *,
  types: tuple[int, ...],
  cull_backfaces: bool,
  ordered: bool,
  trees: Trees,
  two_sided: bool,
  alpha: AlphaTest | None = None,
  switches: int = 0,
  bound: int = 0,
  world_optics: bool = False,
  accept: HitFilter | None = None,
):
  """(trace_closest, trace_any) specialised on the instance types present.

  trace_closest(geo, worldid, origin, direction, max_dist, skip=0) / trace_any(geo, worldid,
  origin, direction, max_dist, skip=SHADOW_RAY): the closest / a hit of an instance the ray's kind
  sees (`Ray.skip`: `trace.CAMERA_RAY` for camera rays, `trace.ray_visible`). The queries take the
  software geometry (`SoftwareFields`; `trace.optix.device.trace.make_trace`
  builds the OptiX ones). `ordered`: the closest-hit query's nearest-first traversal (`ordered.py`),
  else MuJoCo Warp's (`cast.py`); the any-hit query always walks unordered: it stops at its first
  hit, so sorting children buys no pruning and costs a second box test per inner node. `trees`:
  `Features.trees` (`trace.Trees`: the BVHs, and the planes' loop form).
  `two_sided`: culling skips the instances flagged in `GeometryFields.instance_twosided`
  (Features.two_sided; `world_optics`: the world's flags, Features.world_optics). `alpha`:
  every candidate surface is alpha-tested where the traversal finds it (Features.alpha_cutout:
  `instances.make_intersect`), so the queries pass cut-out texels in one walk; None: no test.
  `switches` (Features.switches): culling a run-time switch (`make_culls`). `bound`
  (Features.bound): the structure bits it binds (`toggles.GEO_ALL`: a build compiling every
  structure, plane loop, pose indexing and visibility table, `kernels/probe.relight_features`),
  each read from the build word. With `accept`, closest takes a ray-specific selection after
  `skip` and checks it on planes and tree candidates before they can bound the walk.
  """
  two_sided = two_sided and cull_backfaces
  culls = make_culls(cull_backfaces, switches)
  cut_away = _cut_away(types, trees, alpha, bound)
  traced = {
    "types": types,
    "trees": _bvh_trees(trees),
    "two_sided": two_sided,
    "cut_away": cut_away,
    "bound": bound,
    "world_optics": world_optics,
  }
  if ordered:
    cast_closest = make_ordered_cast(**traced, accept=accept)
  else:
    cast_closest = make_cast_ray(**traced, first_hit=False, accept=accept)
  cast_any = make_cast_ray(**traced, first_hit=True)
  planes = _planes(
    trees,
    cull_backfaces=cull_backfaces,
    two_sided=two_sided,
    cut_away=cut_away,
    switches=switches,
    bound=bound,
    world_optics=world_optics,
    accept=accept,
  )
  has_planes = planes is not None
  nearest_plane = planes.closest if planes is not None else compiled_out

  @wp.func
  @device_generic
  def trace_closest[G: SoftwareFields, Q](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int = 0,
    selection: Q = 0,
  ) -> Hit:
    """Closest hit before `max_dist` of an instance the ray sees (`Ray.skip` `skip`; instance_id -1:
    none)."""
    ray = new_ray(origin, direction, max_dist, culls(geo.rt.flags), skip)
    if wp.static(has_planes):
      # Analytic planes first: their closest hit bounds the BVH queries.
      plane = nearest_plane(geo, worldid, origin, direction, no_hit(max_dist), skip, selection)
      ray.max_dist = plane.dist
      return plane_or_hit(plane, cast_closest(geo, worldid, ray, selection))
    return cast_closest(geo, worldid, ray, selection)

  return trace_closest, make_any(cast_any, planes, culls=culls)


def _bvh_trees(trees: Trees) -> BvhTrees:
  """`trees` without the planes' loop form: the BVH part the traversals are specialised on."""
  return trees[0], trees[1], trees[2], trees[3]


def _cut_away(types: tuple[int, ...], trees: Trees, alpha: AlphaTest | None, bound: int) -> CutAway | None:
  """The candidates' alpha test of `alpha` (`cutout.make_cut_away`; `bound`: its compact poses
  read where the build word says so), None without one."""
  if alpha is None:
    return None
  return cutout.make_cut_away(types, compact=trees[2], live_uv=alpha.live_uv, world_uv=alpha.world_uv, bound=bound)


def _planes(
  trees: Trees,
  *,
  cull_backfaces: bool,
  two_sided: bool,
  cut_away: CutAway | None,
  switches: int,
  bound: int,
  world_optics: bool,
  switch_translucent: bool = False,
  accept: HitFilter | None = None,
) -> PlaneQueries | None:
  """The planes' queries of `trees`' loop form (`Features.planes`), None: PLANES_NONE
  (`world_optics`: Features.world_optics)."""
  if trees[4] == PLANES_NONE:
    return None
  hits = [
    make_plane_hit(
      cull_backfaces=cull_backfaces,
      compact=trees[2],
      visibility=trees[3],
      two_sided=two_sided,
      cut_away=cut_away,
      first_hit=first,
      bound=bound,
      switches=switches,
      world_optics=world_optics,
    )
    for first in (False, cut_away is not None)
  ]
  return make_plane_queries(hits[0], hits[1], world_optics=world_optics, switch_translucent=switch_translucent, accept=accept)


@specialize
def make_shadow(
  *,
  types: tuple[int, ...],
  trees: Trees,
  cull_backfaces: bool,
  two_sided: bool,
  alpha: AlphaTest | None = None,
  switches: int = 0,
  bound: int = 0,
  world_optics: bool = False,
  switch_translucent: bool = False,
  shells: bool = False,
  graphs: bool = False,
):
  """RGB transmittance (0: blocked) through the casters a ray sees.

  `trace_shadow(geo, worldid, origin, direction, max_dist, skip=SHADOW_RAY)` combines the
  planes with one any-hit walk, as in the OptiX shadow trace. With `shells`, the signature
  is `trace_shadow_media(geo, worldid, origin, direction, max_dist, media, extras, li, roots)`.
  It uses SHADOW and skips unlinked instances and the ordered walk's planes, shells and, with
  `graphs`, graph surfaces. Culling, `bound` and `world_optics` are as in `make_trace`.
  """
  cut_away = _cut_away(types, trees, alpha, bound)
  two_sided = two_sided and cull_backfaces
  bvh = _bvh_trees(trees)
  cast_shadow = make_shadow_cast(
    types=types,
    trees=bvh,
    two_sided=two_sided,
    cut_away=cut_away,
    bound=bound,
    world_optics=world_optics,
    switch_translucent=switch_translucent,
    shells=shells,
    graphs=graphs,
  )
  planes = _planes(
    trees,
    cull_backfaces=cull_backfaces,
    two_sided=two_sided,
    cut_away=cut_away,
    switches=switches,
    bound=bound,
    world_optics=world_optics,
    switch_translucent=switch_translucent,
  )
  has_planes = planes is not None
  planes_shadow = planes.shadow if planes is not None else compiled_out
  culls = make_culls(cull_backfaces, switches)

  @wp.func
  @device_generic
  def trace_shadow[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    skip: int = SHADOW_RAY,
  ) -> wp.vec3:
    """The transmittance along a shadow ray before `max_dist` (see `make_shadow`)."""
    t = wp.vec3(1.0)
    if wp.static(has_planes):
      t = planes_shadow(geo, worldid, origin, direction, max_dist, skip)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return t
    return wp.cw_mul(t, cast_shadow(geo, worldid, new_ray(origin, direction, max_dist, culls(geo.rt.flags), skip)))

  @wp.func
  @device_generic
  def trace_shadow_media[G: SoftwareFields](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    media: MediaView,
    extras: wp.array1d[LightExtras],
    li: int,
    roots: wp.array2d[wp.int32],
  ) -> wp.vec3:
    """The transmittance along a shadow ray before `max_dist` through the BVH instances but those
    bounding a medium, unlinked from light `li` or, with `graphs`, shown with a graph (`roots`;
    see `make_shadow`)."""
    ray = new_ray(origin, direction, max_dist, culls(geo.rt.flags), wp.static(SHADOW_RAY))
    return cast_shadow(geo, worldid, ray, media, extras, li, roots)

  if shells:
    return trace_shadow_media
  return trace_shadow


@wp.struct
class ShadowCandidates:
  """Qualification shared by an ordered shadow walk, its replay and blocker queries."""

  table: MediumTable
  shells: Shells
  roots: wp.array2d[wp.int32]
  extras: wp.array1d[LightExtras]
  light: int
  all_casters: bool


@wp.func(inline=True)
def shadow_candidates(
  media: MediaView, roots: wp.array2d[wp.int32], extras: wp.array1d[LightExtras], li: int, all_casters: bool
) -> ShadowCandidates:
  """Selects one light's eligible ordered events, or all its casters."""
  select = ShadowCandidates()
  select.table = media.table
  select.shells = media.shells
  select.roots = roots
  select.extras = extras
  select.light = li
  select.all_casters = all_casters
  return select


@specialize
def _shadow_candidate(*, graphs: bool):
  """Every linked caster for opaque/soft queries; only the ordered events for transmission."""

  @wp.func(inline=True)
  @device_generic
  def accepts[G: SoftwareFields](geo: G, worldid: int, hit: Hit, select: ShadowCandidates) -> bool:
    gi = hit.instance_id
    if not linked_caster(select.extras, select.light, gi):
      return False
    if select.all_casters:
      return True
    if gi < 0:
      return False
    if geo.instance_type[gi] == int(ShapeType.PLANE):
      return True
    if wp.static(graphs):
      if graph_surface(geo, select.roots, worldid, gi):
        return True
    return shell_hit(select.table, select.shells, geo, worldid, gi, hit.face_id)[0] >= 0

  return accepts


@wp.struct
class ShellCandidates:
  """Eligible shell crossings for a root's initial stack (`shell` -1: every shell)."""

  table: MediumTable
  shells: Shells
  shell: int
  instance: int


@wp.func(inline=True)
@device_generic
def shell_candidate[G: SoftwareFields](geo: G, worldid: int, hit: Hit, select: ShellCandidates) -> bool:
  """Whether the hit bounds a medium and matches any stipulated shell and entrance instance."""
  if select.instance >= 0 and hit.instance_id != select.instance:
    return False
  shell = shell_hit(select.table, select.shells, geo, worldid, hit.instance_id, hit.face_id)[0]
  return shell >= 0 and (select.shell < 0 or shell == select.shell)


@specialize
def make_ordered_shadow(  # noqa: C901 (nearest hits, medium segments and their interfaces)
  f: Features,
  *,
  types: tuple[int, ...],
  trees: Trees,
  cull_backfaces: bool,
  two_sided: bool,
  ordered: bool,
  alpha: AlphaTest | None = None,
  switches: int = 0,
  bound: int = 0,
  world_optics: bool = False,
  switch_translucent: bool = False,
):
  """ordered_shadow(geo, mats, worldid, origin, direction, max_dist, media, lane, size, pixel,
  extras, li, opaque, coverage, footprint, spread) -> a shadow ray toward light row `li`'s RGB
  transmittance through the media it crosses. For a scene with medium shells or a world medium
  (`kernels/medium.py`); `opaque`: every caster blocks and only the media the ray travels in
  absorb; `coverage`: apply the material's tint at real entries using the ray's cone.

  The BVH casters bounding no medium pass as in `make_shadow` (one any-hit walk, each instance
  once; an opaque one blocks): culling, cut-outs, two-sided and no-shadow instances and the
  world's optics as there. Every instance unlinked from `li` (`extras`' shadow links,
  `bvh.shadow_linked`; li < 0: none) passes. The planes and shells are walked nearest first
  (`make_trace`'s closest hit, `ordered` as there; a plane passes its shadow transmittance, as
  `make_shadow`'s) from the stack of shadow lane `lane` (its `size` entries, filled by
  `kernels.medium.start_shadow`): each segment, the first and the last to `max_dist` included,
  passes exp(-(sigma_a + sigma_s) t) of the medium on top over its true length t (the offset past
  a boundary only moves the next query's origin); a real interface passes 1 - F of the
  unpolarised Fresnel reflectance between the indices on its sides (total internal reflection
  blocks: the straight connection to the light carries nothing); a false one (a lower-priority
  shell inside another) only updates the stack. More boundary events than `media.guard` fail the
  frame (`kernels.medium.report`, pixel `pixel`) and block.
  """
  rest = make_shadow(
    types=types,
    trees=trees,
    cull_backfaces=cull_backfaces,
    two_sided=two_sided,
    alpha=alpha,
    switches=switches,
    bound=bound,
    world_optics=world_optics,
    switch_translucent=switch_translucent,
    shells=True,
  )
  closest, _ = make_trace(
    types=types,
    cull_backfaces=cull_backfaces,
    ordered=ordered,
    trees=trees,
    two_sided=two_sided,
    alpha=alpha,
    switches=switches,
    bound=bound,
    world_optics=world_optics,
    accept=_shadow_candidate(graphs=False),
  )
  plane_pass = make_caster_pass(world_optics=world_optics, switch_translucent=switch_translucent)
  tint_at = make_native_shadow_tint(f)

  @wp.func
  @device_generic
  def ordered_shadow[G: SoftwareFields](
    # In:
    geo: G,
    mats: LayeredMaterials,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    media: MediaView,
    lane: int,
    size: int,
    pixel: int,
    extras: wp.array1d[LightExtras],
    li: int,
    opaque: bool,
    coverage: bool,
    footprint: float,
    spread: float,
  ) -> wp.vec3:
    """The transmittance along a shadow ray through its media before `max_dist`."""
    roots = mats.graph.roots
    select = shadow_candidates(media, roots, extras, li, opaque)
    t = wp.vec3(1.0)
    if not opaque:
      t = rest(geo, worldid, origin, direction, max_dist, media, extras, li, roots)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return wp.vec3(0.0)
    table = media.table
    n = size
    travelled = float(0.0)
    events = int(0)
    step = float(0.0)
    while travelled < max_dist:
      # The next query starts `step` past the last boundary; the segment keeps it.
      start = travelled + step
      hit = no_hit(0.0)
      if start < max_dist:
        hit = closest(geo, worldid, origin + direction * start, direction, max_dist - start, wp.static(SHADOW_RAY), select)
      end = max_dist
      if hit.instance_id != -1:
        end = start + hit.dist
      t = wp.cw_mul(t, segment_transmittance(table, top_medium(table, media.shadow, n, lane), end - travelled))
      if hit.instance_id == -1:
        break
      travelled = end
      point = origin + direction * end
      step = ray_offset(point, offset_floor(geo, hit.instance_id))
      gi = hit.instance_id
      if opaque:
        return wp.vec3(0.0)
      if gi >= 0 and geo.instance_type[gi] == int(ShapeType.PLANE):
        passed = plane_pass(geo, worldid, hit)
        if wp.max(passed[0], wp.max(passed[1], passed[2])) <= 0.0:
          return wp.vec3(0.0)
        t = wp.cw_mul(t, passed)
        continue
      sm = shell_hit(table, media.shells, geo, worldid, gi, hit.face_id)
      events += 1
      if events > media.guard:
        report(media, wp.static(ERROR_SHADOW_EVENTS), worldid, pixel, -1, -1, sm[0], events, lane, max_dist - end)
        return wp.vec3(0.0)
      ior = row_ior(table, worldid, sm[1])
      it = interface_at(table, media.shells, media.shadow, n, lane, sm[0], sm[1], ior, hit.normal, direction)
      if it.real:
        fr = fresnel_dielectric(wp.dot(hit.normal, direction), it.n1, it.n2)
        if fr >= 1.0:
          return wp.vec3(0.0)
        if coverage and it.enter:
          cone = footprint + spread * end
          t = wp.cw_mul(t, tint_at(geo, mats, worldid, hit, point, direction, cone, sm[1]))
        t = t * (1.0 - fr)
      n = cross_hit(media, media.shadow, n, lane, sm[0], gi, sm[1], -1, ior, it, worldid, pixel, -1, max_dist - end)
      if n < 0 or wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return wp.vec3(0.0)
    return t

  return ordered_shadow


class ShadowWalk(NamedTuple):
  """The primitives of a shadow walk through graphs, planes and medium shells in order
  (`make_shadow_walk`; the walk itself: `kernels.transport.make_graph_shadow`).

  Attributes:
    rest: rest(geo, worldid, origin, direction, max_dist, media, extras, li, roots) -> the RGB
      transmittance of the linked ordinary BVH casters, each met once (`make_shadow`).
    closest: closest(geo, worldid, origin, direction, max_dist, skip, selection) -> the closest
      hit that passes the ray's visibility and `ShadowCandidates` qualification.
    caster_pass: caster_pass(geo, worldid, hit) -> the transmittance past a caster that is no
      shell or graph surface: a plane's (`cast.make_caster_pass`).
  """

  rest: Callable
  closest: Callable
  caster_pass: Callable


@specialize
def make_shadow_walk(
  *,
  types: tuple[int, ...],
  trees: Trees,
  cull_backfaces: bool,
  two_sided: bool,
  ordered: bool,
  alpha: AlphaTest | None = None,
  switches: int = 0,
  bound: int = 0,
  world_optics: bool = False,
  switch_translucent: bool = False,
) -> ShadowWalk:
  """The `ShadowWalk` primitives of the queries `make_ordered_shadow` walks with (the same
  arguments)."""
  rest = make_shadow(
    types=types,
    trees=trees,
    cull_backfaces=cull_backfaces,
    two_sided=two_sided,
    alpha=alpha,
    switches=switches,
    bound=bound,
    world_optics=world_optics,
    switch_translucent=switch_translucent,
    shells=True,
    graphs=True,
  )
  closest, _ = make_trace(
    types=types,
    cull_backfaces=cull_backfaces,
    ordered=ordered,
    trees=trees,
    two_sided=two_sided,
    alpha=alpha,
    switches=switches,
    bound=bound,
    world_optics=world_optics,
    accept=_shadow_candidate(graphs=True),
  )
  return ShadowWalk(rest, closest, make_caster_pass(world_optics=world_optics, switch_translucent=switch_translucent))


def software_tracer(f: TraceFeatures, *, cull: bool) -> Tracer:
  """The software traversal's `Tracer` of `f` (`SoftwareBackend.tracer`).

  `cull`: the closest / any queries cull back faces (skipping `f.two_sided` instances); with
  `f.translucent_shadows`, the shadow query through translucent casters (`make_shadow`). With
  `f.alpha_cutout` the queries alpha-test their candidates (`make_trace`).
  """
  alpha = AlphaTest(f.live_material_uv, f.world_uv) if f.alpha_cutout else None
  # The structure bits of the word (a build compiling every structure, `toggles.GEO_ALL`); the
  # others are the shading's.
  traced = {
    "types": f.shape_types,
    "ordered": f.ordered_traversal,
    "trees": f.trees,
    "alpha": alpha,
    "bound": f.bound & toggles.GEO_ALL,
    "world_optics": f.world_optics,
  }
  closest, any_hit = make_trace(**traced, cull_backfaces=cull, two_sided=f.two_sided and cull, switches=f.switches)
  shadow = None
  if f.translucent_shadows:
    shadow = make_shadow(
      types=f.shape_types,
      trees=f.trees,
      cull_backfaces=cull,
      two_sided=f.two_sided,
      alpha=alpha,
      switches=f.switches,
      bound=f.bound & toggles.GEO_ALL,
      world_optics=f.world_optics,
    )
  return Tracer(closest, any_hit, shadow=shadow)


def unculled_queries(
  shape_types: tuple[int, ...], *, trees: Trees, alpha_cutout: bool, live_uv: bool = False, world_uv: bool = False
) -> tuple[BodyClosest, BodyAny]:
  """(closest, any) software queries without back-face culling of the probe / grid kernels
  (GI relocation, light-grid visibility): `ProbeFeatures(shape_types, trees)`'s,
  alpha-tested with `alpha_cutout` (Features.alpha_cutout).
  """
  features = ProbeFeatures(shape_types, trees, alpha_cutout=alpha_cutout, live_material_uv=live_uv, world_uv=world_uv)
  tracer = software_tracer(features, cull=False)
  return widen(tracer.closest), widen(tracer.any_hit)
