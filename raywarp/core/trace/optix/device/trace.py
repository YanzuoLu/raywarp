"""Ray queries through OptiX: the `trace_closest` / `trace_any` pair of `query.make_trace`, and the
shadow rays through translucent casters (`make_shadow`).

All worlds share one instance acceleration structure (IAS). Each world has one cell on a fixed
grid holding the per-world instances it draws (`trace.accel.reach`: within `reach.NEAR_RADIUS` of
the world's reference position; `instances.world_bounds`). The cell's bounds define a uniform
power-of-two scale into a unit cube. A body parked or teleported beyond `reach.NEAR_RADIUS` is
hidden: it would otherwise stretch the cell and quantise the world's other geometry (to
millimetres at 1e4 m), and a second cell per world cost every query a second trace site in the
raygen (+30 % on a robot scene with per-world instances at fast). Rays are clipped in
scene coordinates, start at their entry into the cell and are transformed into it; returned
distances are converted back to scene units. Moving another world cannot change this transform,
and a world's bounds are its current geometry's (see `accel.py`): neither another world nor an
earlier frame changes its trace coordinates.

A world's results do not depend on its index either: every cell lies in one binade per axis
(`world_offset`: coordinates in [b, 2b), one float spacing), its scale is a power of two (exact)
and rays start inside it. Two identical worlds then hold the same cell coordinates up to their
offsets, which are multiples of that spacing: differences of two cell points (the analytic hit
programs' ray minus centre, `hits.py`) are exact (Sterbenz) and equal in both worlds. Only
OptiX's own world-to-instance transform of a ray (its hardware triangle test) still rounds at
the offset's magnitude: box hits are re-solved here in scene coordinates (`refine_box`); mesh
triangle hits keep that float noise (distances and barycentrics within a few spacings, and a
grazing silhouette ray can hit in one world and miss in another).
The price: cell coordinates sit at |x| in [b, 2b) instead of around 0, a spacing of b · 2^-23
cell units (1 world: 2.4e-7 of the cell's extent; 512 worlds: 1.9e-6).

Planes are infinite or larger than the rest of the scene, so they are not instanced: they are
intersected analytically here with MuJoCo Warp's `ray_plane`, before the OptiX traces (a plane hit
bounds them): their ids are run-time data (`GeometryFields.plane_ids`), their loop form a build's
(`Features.planes`: a scene without planes compiles no plane code).
Hit distances are in the units of the (unit) ray direction, as in the software traversal.

Hits by instance type (see `accel.py`); every hit program writes the hit's instance index into
the payload (a triangle instance's OptiX id is the instance itself: `hits.instance_of`):
- meshes and boxes: hardware triangle hits. A mesh hit carries its face, barycentrics and world
  face normal (packed, `core/shade/materials/octahedral.py`); a box (a scaled unit cube) gets the
  normal of the cube face it hit.
- spheres and capsules: built-in linear curves. The closest-hit program re-runs MuJoCo Warp's
  `ray_sphere` / `ray_capsule` on the hit instance (`hits.make_curve_hit`), so distances and
  normals are the software traversal's.
- ellipsoids and cylinders: custom primitives whose intersection programs run MuJoCo Warp's
  `ray_*` functions (`hits.make_intersection`).
- shared scenery (`OptixFields.rt_shared`, traced before the world's cell, in scene
  coordinates): the same programs over the shared structures (`shared=True`: shared poses,
  world 0's sizes). Its traces mark the payload's world with `SHARED_RAY`.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, OptixFields, instance_pose
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace.accel.primitives import RAY_TOL_REL

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Entries of OptixFields.rt_cell.
CELL_LOWER: Final = 0  # cell lower corner, scene coordinates
CELL_UPPER: Final = 1  # cell upper corner
CELL_SCALE: Final = 2  # uniform scene-to-cell scale, repeated in xyz
CELL_CENTER: Final = 3  # cell centre
CELL_OFFSET: Final = 4  # cell grid centre, computed with world_offset in update_cell
CELL_REF: Final = 5  # the world's reference position (`trace.accel.reach.reference`)
CELL_SHADOW_LOWER: Final = 6  # caster-only cell lower corner, scene coordinates (lower.x > upper.x: empty)
CELL_SHADOW_UPPER: Final = 7  # caster-only cell upper corner, scene coordinates
CELL_SIZE: Final = 8
# Entries after the worlds' cells: the shared IAS's box (lower, upper; scene coordinates), which its
# builds and refits emit (`group.InstanceGroup` `bounds`), followed by the caster-only shared shadow
# box (`instances.shared_shadow_bounds`).
SHARED_LOWER: Final = 0
SHARED_UPPER: Final = 1
SHARED_SHADOW_LOWER: Final = 2
SHARED_SHADOW_UPPER: Final = 3
SHARED_BOX: Final = 4

# Shape types traced as built-in linear curves (linear swept spheres).
CURVE_TYPES: Final = (int(ShapeType.SPHERE), int(ShapeType.CAPSULE))
# Shape types intersected by custom-primitive programs.
CUSTOM_TYPES: Final = (int(ShapeType.ELLIPSOID), int(ShapeType.CYLINDER))
# Ray direction components below this are treated as parallel to the cell's slabs.
_PARALLEL_EPS: Final = 1.0e-20
# A world cell's and the shared box's padding (relative to the largest extent, plus absolute [scene
# units]): the slab tests' rounding never drops a hit on their faces.
CELL_PAD_REL: Final = 1.0e-3
CELL_PAD_ABS: Final = 1.0e-3
# OPTIX_RAY_FLAG_DISABLE_ANYHIT and OPTIX_RAY_FLAG_CULL_BACK_FACING_TRIANGLES (optix_types.h).
RAY_FLAG_DISABLE_ANYHIT: Final = 1
RAY_FLAG_CULL_BACK_FACING_TRIANGLES: Final = 1 << 4
# Added to the payload's world by traces of the shared IAS (worlds stay below it).
SHARED_RAY: Final = 1 << 30
# OptiX instance id of deformable part k's identity instance (`dynamic.DeformableGases`):
# FLEX_INSTANCE + k. The instances' own ids (the instances themselves) stay below it, within
# OptiX's 28 bits of instance id (OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID).
FLEX_INSTANCE: Final = 1 << 27
# Visibility-mask bit of the culling queries' rays: the custom-primitive intersection programs cull
# back faces only for them (`hits.make_intersection`), so one build serves culling and unculled
# queries (the light grid's, translucent shadows, the alpha test's). No instance has it (below).
RAY_MASK_CULL: Final = 1 << 7
# Visibility-mask bits of the instances: per-world mesh and box instances on `WORLD_BITS`, shared
# ones on `SHARED_BITS`, the identity instances of the curve and custom-primitive GASes on
# `GAS_BITS`, the deformables' on `FLEX_BITS`. The render's queries trace every bit (255, but for
# `RAY_MASK_CULL`); the shared bakes' (`BAKE_RAY_MASK`) leave the deformables out.
WORLD_BITS: Final = 1
SHARED_BITS: Final = 2
GAS_BITS: Final = 4
FLEX_BITS: Final = 8
# Visibility-mask bit of the (per-world or shared) triangle and box instances that cast no shadow
# (`types.NO_SHADOW`, USD `primvars:doNotCastShadows`): in place of their WORLD_BITS / SHARED_BITS,
# so that the shadow and occlusion queries (`make_any`, `make_shadow`), whose rays leave it out,
# skip them at no cost, while the closest-hit queries (camera, reflection, GI probe rays) see them.
NO_SHADOW_BITS: Final = 16
# Visibility mask of the shared bakes' rays (the GI programs, the light grid's visibility test):
# deformables never occlude a bake, on either backend (the software bakes hide their parts:
# `baked.Baked._hide_flex`).
BAKE_RAY_MASK: Final = 255 & ~FLEX_BITS


@wp.func
def cube_face_normal(
  # In:
  face: int,
) -> wp.vec3:
  """Outward normal of face `face` (triangles 2 face, 2 face + 1) of the unit cube
  (`mesh_inputs.unit_cube`). Selected per component: an indexed store would put the vector in
  local memory (a stack frame of 12 B per call site, kept by a module whose word has no box)."""
  axis = face // 2
  sign = wp.where(face % 2 == 0, 1.0, -1.0)
  return wp.vec3(wp.where(axis == 0, sign, 0.0), wp.where(axis == 1, sign, 0.0), wp.where(axis == 2, sign, 0.0))


@wp.func
def _binade(
  # In:
  cells: int,
) -> float:
  """The power of two b >= 2 · `cells` (>= 2): `cells` unit cells two apart fit in [b, 2b)."""
  b = float(2.0)
  while b < 2.0 * float(cells):
    b = 2.0 * b
  return b


@wp.func
def world_offset(
  # In:
  grid: wp.vec3i,
  c: int,
) -> wp.vec3:
  """Fixed centre of cell `c` in the IAS: odd integers b + 1, b + 3, ... per axis, unit cells with
  a unit gap, all inside [b, 2b) (`_binade`; see the module doc)."""
  ix = c % grid[0]
  iy = (c // grid[0]) % grid[1]
  iz = c // (grid[0] * grid[1])
  return wp.vec3(
    _binade(grid[0]) + 1.0 + 2.0 * float(ix),
    _binade(grid[1]) + 1.0 + 2.0 * float(iy),
    _binade(grid[2]) + 1.0 + 2.0 * float(iz),
  )


@wp.func
def world_reference(
  # In:
  cell: wp.array1d[wp.vec3],
  worldid: int,
) -> wp.vec3:
  """World `worldid`'s reference position (`trace.accel.reach.reference`, cached in its cell)."""
  return cell[worldid * CELL_SIZE + CELL_REF]


@wp.func
def world_scale(
  # In:
  cell: wp.array1d[wp.vec3],
  c: int,
) -> float:
  """Uniform scale of cell `c` only (a power of two); its normalized geometry fits in a unit
  cube."""
  return cell[c * CELL_SIZE + CELL_SCALE][0]


@wp.func
def cell_offset(
  # In:
  cell: wp.array1d[wp.vec3],
  c: int,
) -> wp.vec3:
  """The grid offset cached by the same per-world write that updates bounds and scale."""
  return cell[c * CELL_SIZE + CELL_OFFSET]


@wp.func
def to_cell(
  # In:
  cell: wp.array1d[wp.vec3],
  c: int,
  point: wp.vec3,
) -> wp.vec3:
  """Scene-coordinate `point` in cell `c`'s coordinates (centred before scaling, so that two
  large translated coordinates do not cancel)."""
  center = cell[c * CELL_SIZE + CELL_CENTER]
  return (point - center) * world_scale(cell, c) + cell_offset(cell, c)


@wp.func
def from_cell(
  # In:
  cell: wp.array1d[wp.vec3],
  c: int,
  point: wp.vec3,
) -> wp.vec3:
  """Cell `c`'s coordinates `point` in scene coordinates (`to_cell`'s inverse)."""
  return (point - cell_offset(cell, c)) / world_scale(cell, c) + cell[c * CELL_SIZE + CELL_CENTER]


@wp.func
def clip_to_box(
  # In:
  lower: wp.vec3,
  upper: wp.vec3,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
) -> wp.vec2:
  """Parameter interval [t0, t1] of the ray inside [lower, upper] (empty if t0 > t1)."""
  if lower[0] > upper[0]:
    return wp.vec2(1.0, 0.0)
  t0 = float(0.0)
  t1 = max_dist
  for k in range(3):
    dk = direction[k]
    if wp.abs(dk) < wp.static(_PARALLEL_EPS):
      if origin[k] < lower[k] or origin[k] > upper[k]:
        t0 = 1.0
        t1 = 0.0
    else:
      inv = 1.0 / dk
      a = (lower[k] - origin[k]) * inv
      b = (upper[k] - origin[k]) * inv
      t0 = wp.max(t0, wp.min(a, b))
      t1 = wp.min(t1, wp.max(a, b))
  return wp.vec2(t0, t1)


@wp.func
def clip_to_cell(
  # In:
  cell: wp.array1d[wp.vec3],
  c: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
) -> wp.vec2:
  """Parameter interval [t0, t1] of the ray inside cell `c` (empty if t0 > t1)."""
  lower = cell[c * wp.static(CELL_SIZE) + wp.static(CELL_LOWER)]
  upper = cell[c * wp.static(CELL_SIZE) + wp.static(CELL_UPPER)]
  return clip_to_box(lower, upper, origin, direction, max_dist)


@wp.func
def clip_to_shadow_cell(
  # In:
  cell: wp.array1d[wp.vec3],
  c: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
) -> wp.vec2:
  """Parameter interval [t0, t1] of a shadow ray inside cell `c`'s caster-only box
  (empty if t0 > t1)."""
  lower = cell[c * wp.static(CELL_SIZE) + wp.static(CELL_SHADOW_LOWER)]
  upper = cell[c * wp.static(CELL_SIZE) + wp.static(CELL_SHADOW_UPPER)]
  return clip_to_box(lower, upper, origin, direction, max_dist)


@wp.func
def shared_clip(
  # In:
  cell: wp.array1d[wp.vec3],
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
) -> wp.vec2:
  """Parameter interval [t0, t1] of the ray inside the padded shared IAS box (empty if t0 > t1)."""
  first = cell.shape[0] - wp.static(SHARED_BOX)
  lower = cell[first + wp.static(SHARED_LOWER)]
  upper = cell[first + wp.static(SHARED_UPPER)]
  if lower[0] > upper[0]:
    return wp.vec2(1.0, 0.0)
  pad = wp.static(CELL_PAD_REL) * wp.max(wp.max(upper[0] - lower[0], upper[1] - lower[1]), upper[2] - lower[2])
  pad = pad + wp.static(CELL_PAD_ABS)
  return clip_to_box(lower - wp.vec3(pad), upper + wp.vec3(pad), origin, direction, max_dist)


@wp.func
def shared_span(
  # In:
  cell: wp.array1d[wp.vec3],
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
) -> bool:
  """Whether the ray to `max_dist` meets the shared IAS's box (`shared_clip`)."""
  span = shared_clip(cell, origin, direction, max_dist)
  return span[0] <= span[1]


@wp.func
def shared_shadow_clip(
  # In:
  cell: wp.array1d[wp.vec3],
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
) -> wp.vec2:
  """Parameter interval [t0, t1] of a shadow ray inside the caster-only shared shadow box
  (empty if t0 > t1)."""
  first = cell.shape[0] - wp.static(SHARED_BOX)
  lower = cell[first + wp.static(SHARED_SHADOW_LOWER)]
  upper = cell[first + wp.static(SHARED_SHADOW_UPPER)]
  return clip_to_box(lower, upper, origin, direction, max_dist)


@wp.func
def above_shadow_ceiling(
  # In:
  cell: wp.array1d[wp.vec3],
  worldid: int,
  origin: wp.vec3,
  direction: wp.vec3,
  has_world: bool,
  has_shared: bool,
) -> bool:
  """Whether an upward ray starts strictly above every shadow caster (world and shared)."""
  if direction[2] <= 0.0:
    return False
  top = wp.float32(-1.0e30)
  if has_world:
    w_lo = cell[worldid * wp.static(CELL_SIZE) + wp.static(CELL_SHADOW_LOWER)]
    w_hi = cell[worldid * wp.static(CELL_SIZE) + wp.static(CELL_SHADOW_UPPER)]
    if w_lo[0] <= w_hi[0]:
      top = wp.max(top, w_hi[2])
  if has_shared:
    first = cell.shape[0] - wp.static(SHARED_BOX)
    s_lo = cell[first + wp.static(SHARED_SHADOW_LOWER)]
    s_hi = cell[first + wp.static(SHARED_SHADOW_UPPER)]
    if s_lo[0] <= s_hi[0]:
      top = wp.max(top, s_hi[2])
  return origin[2] > top + wp.static(CELL_PAD_ABS)


@specialize
def make_triangle_hit(*, has_mesh: bool, has_box: bool, compact: bool, bound: int = 0):
  """triangle_hit(geo, worldid, r, hit) -> the Hit of trace result `r` (on its instance
  `r.instance`).

  Triangles carry their barycentrics (a, b) and packed world face normal; curves and custom
  primitives a world normal (a, b, c). A mesh (or SDF) hit gets its mesh, face and barycentrics,
  a height field's its face and barycentrics (no mesh, as the software traversal's), a deformable
  part's (`FLEX_INSTANCE` + part) the software traversal's flex hit: `FLEX_HIT`, the part
  as mesh id, its face in the part's every-world mesh. `bound`: Features.bound (`instance_pose`).
  """
  pose = instance_pose(compact=compact, bound=bound)
  gate = toggles.bound_on(bound)  # the box's shape bit (`toggles.SHAPE_BOX`)

  @wp.func
  @device_generic
  def triangle_hit[G: OptixFields](
    # In:
    geo: G,
    worldid: int,
    r: native.TraceResult,
    hit: Hit,
  ) -> Hit:
    """`hit` set from trace result `r` (see `make_triangle_hit`)."""
    gi = r.instance
    n = wp.vec3(r.a, r.b, r.c)
    hit.bary_u = 0.0
    hit.bary_v = 0.0
    hit.face_id = -1
    hit.mesh_id = -1
    if wp.static(has_mesh):
      gtype = int(ShapeType.FLEX)
      if gi < wp.static(FLEX_INSTANCE):
        gtype = geo.instance_type[gi]
      # Meshes, SDFs, deformables (MESH and above) and height fields; curves and custom
      # primitives carry their world normal, boxes get theirs below.
      if gtype >= int(ShapeType.MESH) or gtype == int(ShapeType.HFIELD):
        hit.face_id = r.primitive
        # OptiX (b1, b2) weight vertices 1 and 2; MuJoCo Warp's (u, v) vertices 0 and 1.
        hit.bary_u = 1.0 - r.a - r.b
        hit.bary_v = r.a
        n = unpack_unit(r.normal)  # world face normal from the hit program (`core/shade/materials/octahedral.py`)
        if gtype == int(ShapeType.FLEX):
          hit.mesh_id = gi - wp.static(FLEX_INSTANCE)
          gi = wp.static(FLEX_HIT)
        elif gtype != int(ShapeType.HFIELD):
          hit.mesh_id = batched(geo.instance_mesh, worldid, gi)
    if wp.static(has_box):
      if gi >= 0 and gate(geo.bits, wp.static(toggles.SHAPE_BOX)):
        if geo.instance_type[gi] == int(ShapeType.BOX):
          _pb, rot = pose(geo, worldid, gi)
          n = rot @ cube_face_normal(r.primitive // 2)
    hit.instance_id = gi
    hit.dist = r.t
    hit.normal = wp.normalize(n)
    return hit

  return triangle_hit


@specialize
def make_refine_box(*, compact: bool, bound: int = 0):
  """refine_box(geo, worldid, origin, direction, side, hit): a per-world box hit on cube side
  `side` (`cube_face_normal`) gets the distance of the scene-space ray to that face's plane.

  OptiX tests the triangle with the ray in the box's frame, which its hardware computes from the
  cell coordinates (rounding at the world's offset); the scene-space distance is the same in every
  world. Other instances' hits are returned unchanged. `bound`: Features.bound (`instance_pose`).
  """
  pose = instance_pose(compact=compact, bound=bound)

  @wp.func
  @device_generic
  def refine_box[G: OptixFields](
    # In:
    geo: G,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    side: int,
    hit: Hit,
  ) -> Hit:
    """`hit` with a box hit's distance on its face plane (see `make_refine_box`)."""
    gi = hit.instance_id
    if gi < 0:  # a deformable's (`FLEX_HIT`)
      return hit
    if geo.instance_type[gi] != int(ShapeType.BOX):
      return hit
    pos, rot = pose(geo, worldid, gi)
    # The face's axis selected per component (an indexed read puts the matrix and the half sizes
    # in local memory: a 48 B stack frame, kept by a module whose word has no box).
    face = cube_face_normal(side)
    outward = rot @ face
    denom = wp.dot(outward, direction)
    if denom != 0.0:
      half = wp.dot(batched(geo.instance_size, worldid, gi), wp.cw_mul(face, face))
      t = (half - wp.dot(outward, origin - pos)) / denom
      if t > 0.0:
        hit.dist = t
    return hit

  return refine_box


@wp.func(inline=True)
def tie_cutoff(
  # In:
  dist: float,
) -> float:
  """Distance beyond which every hit loses to a hit at `dist` (`trace.accel.instances.closer`).

  A farther hit `t` loses when `dist < t - RAY_TOL_REL * max(t, 1)`; the margin (3 and 2 tie
  windows instead of 1) covers the float rounding of both sides.
  """
  return dist * (1.0 + 3.0 * wp.static(RAY_TOL_REL)) + 2.0 * wp.static(RAY_TOL_REL)


@wp.func
def _slab_exit(
  # In:
  p: float,
  v: float,
  half: float,
) -> float:
  """Distance along a box-frame axis at which a ray from `p` inside [-half, half] (direction
  component `v`) leaves the slab (1e30 when parallel)."""
  return wp.where(v > 0.0, (half - p) / v, wp.where(v < 0.0, (-half - p) / v, 1.0e30))


@wp.func
def _box_exit(
  # In:
  pos: wp.vec3,
  rot: wp.mat33,
  half: wp.vec3,
  origin: wp.vec3,
  direction: wp.vec3,
) -> tuple[float, wp.vec3]:
  """(distance, outward world normal) of the face a ray from inside the box (`pos`, `rot`, half
  sizes `half`) leaves through: the nearest slab exit, per component (no indexed reads: local
  memory in the OptiX raygen)."""
  frame = wp.transpose(rot)
  p = frame @ (origin - pos)
  v = frame @ direction
  tx = _slab_exit(p[0], v[0], half[0])
  ty = _slab_exit(p[1], v[1], half[1])
  tz = _slab_exit(p[2], v[2], half[2])
  t = wp.min(tx, wp.min(ty, tz))
  n = wp.vec3(wp.where(t == tx, wp.sign(v[0]), 0.0), 0.0, 0.0)
  if t != tx:
    n = wp.vec3(0.0, wp.where(t == ty, wp.sign(v[1]), 0.0), wp.where(t == ty, 0.0, wp.sign(v[2])))
  return t, rot @ n
