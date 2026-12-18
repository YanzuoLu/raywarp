"""Warp kernels writing the OptiX build inputs of a frame: cell bounds, instances, curves, boxes.

The OptiX structures (`accel.py`) hold two groups: per-world instances in their normalized cell
(`trace.to_cell`), and shared scenery, untranslated, posed by the shared pose table and world 0's
sizes, alpha and meshes. Each writer is one kernel factory over a compile-time `shared` flag
(launch dim (nworld, n) per world, (1, n) shared), so both groups apply one rule:

* `write_instances`: triangle instances (meshes and boxes) of the instance acceleration structure
  (IAS); hidden instances (alpha 0, per-world visibility table, no mesh, not drawn:
  `trace.accel.reach`) get visibility mask 0 (the shared group's records are written once for every
  world: its per-world visibility is the any-hit / intersection programs' test, `programs.py`).
* `write_curves`: the linear-curve segment of a sphere / capsule (radius 0 when hidden).
* `write_primitive_bounds`: the world box of an ellipsoid / cylinder (`bounds.world_aabb`, padded;
  a point when hidden) and its code (the instance, -1 - instance when hidden), read by the
  intersection programs.

Instance ids (OptiX keeps 28 bits): a triangle instance's id is its instance index in both groups
(the ray's world is the payload's, `hits.instance_of`).
Per-world kernels compute each world's bounds from the frame's poses alone (`world_bounds`: its
instances drawn, `trace.accel.reach`) and derive its cell's uniform scale (`update_cell`): a world's
cell transform and instance records depend on its current geometry only, never on earlier frames (a
refitted tree keeps its build's topology: that changes traversal order only, not the transforms).
Per-world instances that `trace.accel.reach` hides (a diverged simulation, a body parked or
teleported beyond `reach.NEAR_RADIUS`) are left out and hidden.

The static GASes' own inputs (packed face normals, the unit cube) are in `mesh_inputs.py`.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.rays import world_entry
from raywarp.core.kernels.abi.tables import batched, instance_rgba, instance_shown
from raywarp.core.kernels.generic import specialize
from raywarp.core.trace.accel import reach
from raywarp.core.trace.accel.bounds import world_aabb
from raywarp.core.trace.optix.device import trace as rt_trace

# Empty bounds (`world_bounds`' starting value): lower xyz +BIG, upper xyz -BIG.
BIG: Final = 1.0e30
# Bounds entries per world (`world_bounds`): lower xyz, upper xyz of its members in reach, its
# reference position, and caster-only shadow lower xyz, upper xyz.
BOUNDS: Final = 15
# Threads per world for tiled block reduction in `world_bounds`.
BOUNDS_BLOCK: Final = 128

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "block_dim": BOUNDS_BLOCK})
# Maximum per-world triangle instances and worlds using the single-launch fused setup megakernel
# (`write_world_fused`: bounds + cell + OptixInstance records in one block per world).
FUSED_SETUP_MAX_WORLD_INSTANCES: Final = 256
FUSED_SETUP_MAX_WORLDS: Final = 4096
# Custom-primitive AABB padding in acceleration coordinates, for rounding at grazing hits: relative
# to the box extent, plus an absolute floor (cell units per world, metres for shared geometry), plus
# 8 float spacings of the box's largest coordinate (2^-20 of it: world cells sit at |x| in [b, 2b),
# where a fixed floor below the spacing would add nothing).
_BOUND_PAD_REL: Final = 1.0e-4
_BOUND_PAD_ABS: Final = 1.0e-6
_BOUND_PAD_ULP: Final = 2.0**-20


@wp.struct
class OptixInstance:
  """Layout of OptixInstance (80 bytes): 3×4 row-major transform, ids, flags, child handle."""

  t0: wp.vec4
  t1: wp.vec4
  t2: wp.vec4
  instance_id: wp.uint32
  sbt_offset: wp.uint32
  visibility_mask: wp.uint32
  flags: wp.uint32
  handle: wp.uint64
  pad0: wp.uint32
  pad1: wp.uint32


# A custom primitive's box: lower xyz, upper xyz (OptixAabb).
Aabb = wp.types.vector(length=6, dtype=float)


@wp.func
def gas_frame(
  # Model:
  mesh_frame_t: wp.array1d[wp.mat33],
  # In:
  gtype: int,
  meshid: int,
  rot: wp.mat33,
) -> wp.mat33:
  """Linear part of an instance's GAS transform: `rot`, times R^T for a mesh (or SDF: traced as
  its mesh) GAS built in frame R."""
  if (gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF)) and meshid >= 0 and meshid < mesh_frame_t.shape[0]:
    return rot @ mesh_frame_t[meshid]
  return rot


@wp.func
def transform_rows(
  # In:
  rot: wp.mat33,
  pos: wp.vec3,
  inst: OptixInstance,
) -> OptixInstance:
  """`inst` with the 3×4 row-major transform [rot | pos]."""
  inst.t0 = wp.vec4(rot[0, 0], rot[0, 1], rot[0, 2], pos[0])
  inst.t1 = wp.vec4(rot[1, 0], rot[1, 1], rot[1, 2], pos[1])
  inst.t2 = wp.vec4(rot[2, 0], rot[2, 1], rot[2, 2], pos[2])
  return inst


@specialize
def _make_pose(*, shared: bool):
  """pose(...) of instance column / slot `col` in world `worldid`: position on its cell (per world)
  or in scene coordinates (shared, slot of the shared pose table), rotation, and whether a
  per-world instance is placed in the cell (`reach.drawn`; hidden when not)."""

  @wp.func
  def pose(
    # Data in:
    instance_pos_in: wp.array2d[wp.vec3],
    instance_rot_in: wp.array2d[wp.mat33],
    shared_pos_in: wp.array1d[wp.vec3],
    shared_rot_in: wp.array1d[wp.mat33],
    # In:
    cell: wp.array1d[wp.vec3],
    worldid: int,
    col: int,
    size: wp.vec3,
  ) -> tuple[wp.vec3, wp.mat33, bool]:
    """(position, rotation, placed) of the instance at column / slot `col` of size `size` (see
    `_make_pose`). A per-world instance outside the cell collapses to the cell's centre with a
    zero rotation, so that its build inputs stay finite and inside its world's cell."""
    if wp.static(shared):
      return shared_pos_in[col], shared_rot_in[col], True
    pos = wp.vec3(instance_pos_in[worldid, col])
    rot = wp.mat33(instance_rot_in[worldid, col])
    if reach.drawn(rt_trace.world_reference(cell, worldid), pos, rot, size):
      return rt_trace.to_cell(cell, worldid, pos), rot, True
    return rt_trace.cell_offset(cell, worldid), wp.mat33(0.0), False

  return pose


@specialize
def write_instances(*, shared: bool, world_optics: bool = False):
  """Kernel writing the triangle instance of (world, k): mesh or box instance `ids[k]` (see the
  module doc); `world_optics` (Features.world_optics): the instance flags are the world's
  (`group.InstanceTables.flags`).

  A mesh instance maps its GAS frame to the world (rot @ R^T) and references its mesh's GAS (or its
  own, `instance_handle`); a box instance scales the unit cube to the box's half sizes.
  """
  pose = _make_pose(shared=shared)

  @wp.kernel(module="unique", enable_backward=False)
  def triangle_instances(
    # Model:
    instance_type: wp.array1d[int],
    instance_mesh: wp.array2d[int],
    color_rule: int,
    instance_material: wp.array2d[int],
    instance_size: wp.array2d[wp.vec3],
    instance_color: wp.array2d[wp.vec4],
    material_base_color: wp.array2d[wp.vec4],
    mesh_handle: wp.array1d[wp.uint64],
    mesh_frame_t: wp.array1d[wp.mat33],
    cube_handle: wp.uint64,
    hfield_handle: wp.array1d[wp.uint64],
    instance_flags: wp.array1d[wp.uint32],
    instance_handle: wp.array1d[wp.uint64],
    instance_mask: wp.array1d[wp.uint32],
    # Data in:
    instance_pos_in: wp.array2d[wp.vec3],
    instance_rot_in: wp.array2d[wp.mat33],
    shared_pos_in: wp.array1d[wp.vec3],
    shared_rot_in: wp.array1d[wp.mat33],
    instance_visible_in: wp.array2d[int],
    visible_slot: wp.array1d[int],
    # In:
    use_visible: bool,
    ids: wp.array1d[int],
    cols: wp.array1d[int],
    cell: wp.array1d[wp.vec3],
    # Out:
    instances_out: wp.array1d[OptixInstance],
  ):
    """Triangle instance (world, k) of the group (see `write_instances`)."""
    worldid, k = wp.tid()
    gi = ids[k]
    col = cols[k]
    rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
    size = batched(instance_size, worldid, gi)
    pos, rot, ok = pose(instance_pos_in, instance_rot_in, shared_pos_in, shared_rot_in, cell, worldid, col, size)
    visible = ok and instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi)
    handle = cube_handle
    gtype = instance_type[gi]
    if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
      meshid = batched(instance_mesh, worldid, gi)
      nmesh = mesh_handle.shape[0]
      visible = visible and meshid >= 0 and meshid < nmesh
      handle = mesh_handle[wp.clamp(meshid, 0, nmesh - 1)]
      # A cut-out mesh with opacity micromaps has a GAS of its own (`omm/micromaps.py`; the same
      # mesh in every world).
      if instance_handle[gi] != wp.uint64(0):
        handle = instance_handle[gi]
      rot = gas_frame(mesh_frame_t, gtype, meshid, rot)
    elif gtype == int(ShapeType.HFIELD):
      # Its GAS holds the grid in the height field's frame (`dynamic.HeightFieldGases`).
      hid = batched(instance_mesh, worldid, gi)
      handle = hfield_handle[wp.clamp(hid, 0, hfield_handle.shape[0] - 1)]
      visible = visible and hid >= 0 and hid < hfield_handle.shape[0] and handle != wp.uint64(0)
    elif ok:
      rot = rot @ wp.diag(size)
    if wp.static(not shared):
      rot = rot * rt_trace.world_scale(cell, worldid)
    inst = transform_rows(rot, pos, OptixInstance())
    inst.instance_id = wp.uint32(gi)
    inst.sbt_offset = wp.uint32(0)
    inst.visibility_mask = wp.where(visible, instance_mask[gi], wp.uint32(0))
    if wp.static(world_optics):
      inst.flags = instance_flags[world_entry(instance_type.shape[0], worldid, gi)]
    else:
      inst.flags = instance_flags[gi]
    inst.handle = handle
    instances_out[worldid * ids.shape[0] + k] = inst

  return triangle_instances


@specialize
def write_curves(*, shared: bool):
  """Kernel writing the linear-curve segment (world, k) of sphere / capsule `ids[k]`: its axis, of
  its radius.

  Hidden instances get radius 0.
  """
  pose = _make_pose(shared=shared)

  @wp.kernel(module="unique", enable_backward=False)
  def curves(
    # Model:
    instance_type: wp.array1d[int],
    color_rule: int,
    instance_material: wp.array2d[int],
    instance_size: wp.array2d[wp.vec3],
    instance_color: wp.array2d[wp.vec4],
    material_base_color: wp.array2d[wp.vec4],
    # Data in:
    instance_pos_in: wp.array2d[wp.vec3],
    instance_rot_in: wp.array2d[wp.mat33],
    shared_pos_in: wp.array1d[wp.vec3],
    shared_rot_in: wp.array1d[wp.mat33],
    instance_visible_in: wp.array2d[int],
    visible_slot: wp.array1d[int],
    # In:
    use_visible: bool,
    ids: wp.array1d[int],
    cols: wp.array1d[int],
    cell: wp.array1d[wp.vec3],
    # Out:
    vertices_out: wp.array1d[wp.vec3],
    widths_out: wp.array1d[float],
  ):
    """Segment (world, k) of the group's curves (see `write_curves`)."""
    worldid, k = wp.tid()
    gi = ids[k]
    col = cols[k]
    rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
    size = batched(instance_size, worldid, gi)
    center, rot, ok = pose(instance_pos_in, instance_rot_in, shared_pos_in, shared_rot_in, cell, worldid, col, size)
    if wp.static(not shared):
      size = size * rt_trace.world_scale(cell, worldid)
    axis = wp.vec3(0.0)
    if instance_type[gi] == int(ShapeType.CAPSULE) and ok:
      axis = size[1] * wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2])
    i = worldid * ids.shape[0] + k
    vertices_out[2 * i] = center - axis
    vertices_out[2 * i + 1] = center + axis
    visible = ok and instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi)
    radius = wp.where(visible, size[0], 0.0)
    widths_out[2 * i] = radius
    widths_out[2 * i + 1] = radius

  return curves


@wp.func
def padded_aabb(
  # In:
  gtype: int,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
) -> Aabb:
  """The world box of a primitive (`bounds.world_aabb`), padded so that grazing hits survive
  rounding."""
  lower, upper = world_aabb(gtype, pos, rot, size)
  largest = wp.max(wp.max(wp.abs(lower), wp.abs(upper)))
  pad = (upper - lower) * wp.static(0.5 * _BOUND_PAD_REL) + wp.vec3(
    wp.static(_BOUND_PAD_ABS) + largest * wp.static(_BOUND_PAD_ULP)
  )
  lower = lower - pad
  upper = upper + pad
  return Aabb(lower[0], lower[1], lower[2], upper[0], upper[1], upper[2])


@specialize
def write_primitive_bounds(*, shared: bool):
  """Kernel writing the box of custom primitive (world, k), ellipsoid / cylinder `ids[k]`, and its
  code.

  The code is the instance, -1 - instance when hidden: hidden instances also shrink to a point.
  """
  pose = _make_pose(shared=shared)

  @wp.kernel(module="unique", enable_backward=False)
  def primitive_bounds(
    # Model:
    instance_type: wp.array1d[int],
    color_rule: int,
    instance_material: wp.array2d[int],
    instance_size: wp.array2d[wp.vec3],
    instance_color: wp.array2d[wp.vec4],
    material_base_color: wp.array2d[wp.vec4],
    # Data in:
    instance_pos_in: wp.array2d[wp.vec3],
    instance_rot_in: wp.array2d[wp.mat33],
    shared_pos_in: wp.array1d[wp.vec3],
    shared_rot_in: wp.array1d[wp.mat33],
    instance_visible_in: wp.array2d[int],
    visible_slot: wp.array1d[int],
    # In:
    use_visible: bool,
    ids: wp.array1d[int],
    cols: wp.array1d[int],
    cell: wp.array1d[wp.vec3],
    # Out:
    aabbs_out: wp.array1d[Aabb],
    code_out: wp.array2d[int],
  ):
    """Box and code of primitive (world, k) of the group (see `write_primitive_bounds`)."""
    worldid, k = wp.tid()
    gi = ids[k]
    col = cols[k]
    rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
    size = batched(instance_size, worldid, gi)
    center, rot, ok = pose(instance_pos_in, instance_rot_in, shared_pos_in, shared_rot_in, cell, worldid, col, size)
    if wp.static(not shared):
      size = size * rt_trace.world_scale(cell, worldid)
    visible = ok and instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi)
    i = worldid * ids.shape[0] + k
    aabbs_out[i] = Aabb(center[0], center[1], center[2], center[0], center[1], center[2])
    if visible:
      aabbs_out[i] = padded_aabb(instance_type[gi], center, rot, size)
    code_out[worldid, k] = wp.where(visible, gi, -1 - gi)

  return primitive_bounds


@wp.kernel
def write_gas_instance(
  # In:
  handle: wp.uint64,
  sbt_offset: wp.uint32,
  flags: wp.uint32,
  instance_id: wp.uint32,
  mask: wp.uint32,
  index: int,
  # Out:
  instances_out: wp.array1d[OptixInstance],
):
  """Identity instance `index` of a world-space GAS (curves, custom primitives, a deformable),
  with visibility mask `mask` (`trace.GAS_BITS`, a deformable's `trace.FLEX_BITS`)."""
  inst = transform_rows(wp.identity(3, dtype=float), wp.vec3(0.0), OptixInstance())
  inst.instance_id = instance_id
  inst.sbt_offset = sbt_offset
  inst.visibility_mask = mask
  inst.flags = flags
  inst.handle = handle
  instances_out[index] = inst


@wp.func
def _member_aabb(
  # Model:
  instance_type: wp.array1d[int],
  instance_mesh: wp.array2d[int],
  mesh_lower: wp.array1d[wp.vec3],
  mesh_upper: wp.array1d[wp.vec3],
  mesh_frame_t: wp.array1d[wp.mat33],
  hfield_half: wp.array1d[wp.vec3],
  # In:
  worldid: int,
  gi: int,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """World AABB of drawn instance `gi` in world `worldid`."""
  gtype = instance_type[gi]
  center = pos
  if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
    meshid = batched(instance_mesh, worldid, gi)
    size = wp.vec3(0.0)
    if meshid >= 0 and meshid < mesh_lower.shape[0]:
      rot = gas_frame(mesh_frame_t, gtype, meshid, rot)
      center = pos + rot @ (0.5 * (mesh_lower[meshid] + mesh_upper[meshid]))
      size = 0.5 * (mesh_upper[meshid] - mesh_lower[meshid])
  elif gtype == int(ShapeType.HFIELD):
    hid = batched(instance_mesh, worldid, gi)
    size = wp.vec3(0.0)
    if hid >= 0 and hid < hfield_half.shape[0]:
      size = hfield_half[hid]
  return world_aabb(gtype, center, rot, size)


@wp.kernel
def world_bounds(  # noqa: C901, PLR0915 (tiled block reduction + shadow bounds in one launch)
  # Model:
  instance_type: wp.array1d[int],
  instance_mesh: wp.array2d[int],
  color_rule: int,
  instance_material: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  instance_mask: wp.array1d[wp.uint32],
  mesh_lower: wp.array1d[wp.vec3],
  mesh_upper: wp.array1d[wp.vec3],
  mesh_frame_t: wp.array1d[wp.mat33],
  hfield_half: wp.array1d[wp.vec3],
  # Data in:
  instance_pos_in: wp.array2d[wp.vec3],
  instance_rot_in: wp.array2d[wp.mat33],
  instance_visible_in: wp.array2d[int],
  visible_slot: wp.array1d[int],
  # In:
  use_visible: bool,
  ids: wp.array1d[int],
  cols: wp.array1d[int],
  # Out:
  bounds_out: wp.array1d[float],
):
  """This world's `BOUNDS` entries in this frame (one block of `BOUNDS_BLOCK` threads per world:
  tiled block reduction; empty: lower > upper): the box of its drawn instances (`reach.drawn` at
  its `reach.reference`; the others are hidden), the reference, and the caster-only shadow box
  (skipping `NO_SHADOW_BITS` and hidden instances)."""
  worldid, lane = wp.tid()
  lanes = wp.block_dim()
  n = ids.shape[0]
  # Tiled `reach.reference`: bounds and count of placed instances, then bisection only if wide.
  p_lo = wp.vec3(wp.static(BIG))
  p_hi = wp.vec3(-wp.static(BIG))
  cnt = int(0)
  for k in range(lane, n, lanes):
    col = cols[k]
    pos = wp.vec3(instance_pos_in[worldid, col])
    if reach.placed(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k])):
      p_lo = wp.min(p_lo, pos)
      p_hi = wp.max(p_hi, pos)
      cnt += 1
  r_lo = wp.vec3(wp.tile_min(wp.tile(p_lo[0]))[0], wp.tile_min(wp.tile(p_lo[1]))[0], wp.tile_min(wp.tile(p_lo[2]))[0])
  r_hi = wp.vec3(wp.tile_max(wp.tile(p_hi[0]))[0], wp.tile_max(wp.tile(p_hi[1]))[0], wp.tile_max(wp.tile(p_hi[2]))[0])
  total = wp.tile_sum(wp.tile(cnt))[0]
  ref = wp.vec3(0.0)
  if total > 0:
    extent = r_hi - r_lo
    if wp.max(wp.max(extent[0], extent[1]), extent[2]) <= wp.static(reach.NEAR_RADIUS):
      ref = 0.5 * (r_lo + r_hi)
    else:
      half = (total + 1) // 2
      for axis in range(3):
        a = r_lo[axis]
        b = r_hi[axis]
        while b - a > wp.static(reach.MEDIAN_RESOLUTION):
          mid = 0.5 * (a + b)
          c = int(0)
          for k in range(lane, n, lanes):
            col = cols[k]
            pos = wp.vec3(instance_pos_in[worldid, col])
            if (
              reach.placed(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k]))
              and pos[axis] <= mid
            ):
              c += 1
          if wp.tile_sum(wp.tile(c))[0] >= half:
            b = mid
          else:
            a = mid
        ref[axis] = b
  lo = wp.vec3(wp.static(BIG))
  hi = wp.vec3(-wp.static(BIG))
  s_lo = wp.vec3(wp.static(BIG))
  s_hi = wp.vec3(-wp.static(BIG))
  for k in range(lane, n, lanes):
    gi = ids[k]
    col = cols[k]
    pos = wp.vec3(instance_pos_in[worldid, col])
    rot = wp.mat33(instance_rot_in[worldid, col])
    size = batched(instance_size, worldid, gi)
    if reach.drawn(ref, pos, rot, size):
      lower, upper = _member_aabb(
        instance_type, instance_mesh, mesh_lower, mesh_upper, mesh_frame_t, hfield_half, worldid, gi, pos, rot, size
      )
      lo = wp.min(lo, lower)
      hi = wp.max(hi, upper)
      if (instance_mask[gi] & wp.uint32(rt_trace.NO_SHADOW_BITS)) == wp.uint32(0):
        rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
        if instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi):
          s_lo = wp.min(s_lo, lower)
          s_hi = wp.max(s_hi, upper)
  base = worldid * wp.static(BOUNDS)
  for i in range(3):
    low = wp.tile_min(wp.tile(lo[i]))
    high = wp.tile_max(wp.tile(hi[i]))
    slow = wp.tile_min(wp.tile(s_lo[i]))
    shigh = wp.tile_max(wp.tile(s_hi[i]))
    if lane == 0:
      bounds_out[base + i] = low[0]
      bounds_out[base + 3 + i] = high[0]
      bounds_out[base + 6 + i] = ref[i]
      bounds_out[base + 9 + i] = slow[0]
      bounds_out[base + 12 + i] = shigh[0]


@wp.kernel
def shared_shadow_bounds(
  # Model:
  instance_type: wp.array1d[int],
  instance_mesh: wp.array2d[int],
  color_rule: int,
  instance_material: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  instance_mask: wp.array1d[wp.uint32],
  mesh_lower: wp.array1d[wp.vec3],
  mesh_upper: wp.array1d[wp.vec3],
  mesh_frame_t: wp.array1d[wp.mat33],
  hfield_half: wp.array1d[wp.vec3],
  # Data in:
  shared_pos_in: wp.array1d[wp.vec3],
  shared_rot_in: wp.array1d[wp.mat33],
  # In:
  ids: wp.array1d[int],
  cols: wp.array1d[int],
  # Out:
  cell_out: wp.array1d[wp.vec3],
):
  """Caster-only AABB of the shared group written into `cell_out`'s `SHARED_SHADOW_*` slots
  (padded when non-empty, else empty `BIG` / `-BIG`)."""
  _blk, lane = wp.tid()
  lanes = wp.block_dim()
  n = ids.shape[0]
  s_lo = wp.vec3(wp.static(BIG))
  s_hi = wp.vec3(-wp.static(BIG))
  for k in range(lane, n, lanes):
    gi = ids[k]
    if (instance_mask[gi] & wp.uint32(rt_trace.NO_SHADOW_BITS)) == wp.uint32(0):
      rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, 0, gi)
      if rgba[3] != 0.0:
        col = cols[k]
        pos = shared_pos_in[col]
        rot = shared_rot_in[col]
        size = batched(instance_size, 0, gi)
        lower, upper = _member_aabb(
          instance_type, instance_mesh, mesh_lower, mesh_upper, mesh_frame_t, hfield_half, 0, gi, pos, rot, size
        )
        s_lo = wp.min(s_lo, lower)
        s_hi = wp.max(s_hi, upper)
  lo = wp.vec3(wp.tile_min(wp.tile(s_lo[0]))[0], wp.tile_min(wp.tile(s_lo[1]))[0], wp.tile_min(wp.tile(s_lo[2]))[0])
  hi = wp.vec3(wp.tile_max(wp.tile(s_hi[0]))[0], wp.tile_max(wp.tile(s_hi[1]))[0], wp.tile_max(wp.tile(s_hi[2]))[0])
  if lane == 0:
    first = cell_out.shape[0] - wp.static(rt_trace.SHARED_BOX)
    if lo[0] <= hi[0]:
      ext = hi - lo
      largest = wp.max(wp.max(ext[0], ext[1]), ext[2])
      pad = wp.static(rt_trace.CELL_PAD_REL) * largest + wp.static(rt_trace.CELL_PAD_ABS)
      cell_out[first + wp.static(rt_trace.SHARED_SHADOW_LOWER)] = lo - wp.vec3(pad)
      cell_out[first + wp.static(rt_trace.SHARED_SHADOW_UPPER)] = hi + wp.vec3(pad)
    else:
      cell_out[first + wp.static(rt_trace.SHARED_SHADOW_LOWER)] = wp.vec3(wp.static(BIG))
      cell_out[first + wp.static(rt_trace.SHARED_SHADOW_UPPER)] = wp.vec3(-wp.static(BIG))


@wp.kernel
def no_bounds(
  # Out:
  bounds_out: wp.array1d[float],
):
  """This world's `BOUNDS` entries without a per-world instance: an empty box, reference 0
  (deformables widen the box, `dynamic.flex_bounds`)."""
  worldid = wp.tid()
  base = worldid * BOUNDS
  for i in range(3):
    bounds_out[base + i] = BIG
    bounds_out[base + 3 + i] = -BIG
    bounds_out[base + 6 + i] = 0.0
    bounds_out[base + 9 + i] = BIG
    bounds_out[base + 12 + i] = -BIG


@wp.kernel
def update_cell(
  # In:
  bounds: wp.array1d[float],
  grid: wp.vec3i,
  # Out:
  cell_out: wp.array1d[wp.vec3],
):
  """This world's padded cell bounds, uniform normalization scale, scene-coordinate center, grid
  offset, reference position and padded caster-only shadow bounds from its `world_bounds` entries
  (the padded geometry fits inside a unit cube; the scale is a power of two: exact products and
  quotients, `trace.py`'s module doc). An empty world has finite padding and scale."""
  worldid = wp.tid()
  base = worldid * BOUNDS
  lo = wp.vec3(bounds[base], bounds[base + 1], bounds[base + 2])
  hi = wp.vec3(bounds[base + 3], bounds[base + 4], bounds[base + 5])
  slot = worldid * rt_trace.CELL_SIZE
  if lo[0] > hi[0]:
    lo = wp.vec3(0.0)
    hi = wp.vec3(0.0)
  extent = hi - lo
  largest = wp.max(wp.max(extent[0], extent[1]), extent[2])
  pad = wp.static(rt_trace.CELL_PAD_REL) * largest + wp.static(rt_trace.CELL_PAD_ABS)
  cell_out[slot + rt_trace.CELL_LOWER] = lo - wp.vec3(pad)
  cell_out[slot + rt_trace.CELL_UPPER] = hi + wp.vec3(pad)
  span = largest + 4.0 * pad
  scale = float(1.0)
  while scale * span > 1.0:
    scale = 0.5 * scale
  while 2.0 * scale * span <= 1.0:
    scale = 2.0 * scale
  cell_out[slot + rt_trace.CELL_SCALE] = wp.vec3(scale)
  cell_out[slot + rt_trace.CELL_CENTER] = 0.5 * (lo + hi)
  cell_out[slot + rt_trace.CELL_OFFSET] = rt_trace.world_offset(grid, worldid)
  cell_out[slot + rt_trace.CELL_REF] = wp.vec3(bounds[base + 6], bounds[base + 7], bounds[base + 8])
  s_lo = wp.vec3(bounds[base + 9], bounds[base + 10], bounds[base + 11])
  s_hi = wp.vec3(bounds[base + 12], bounds[base + 13], bounds[base + 14])
  if s_lo[0] <= s_hi[0]:
    s_ext = s_hi - s_lo
    s_largest = wp.max(wp.max(s_ext[0], s_ext[1]), s_ext[2])
    s_pad = wp.static(rt_trace.CELL_PAD_REL) * s_largest + wp.static(rt_trace.CELL_PAD_ABS)
    cell_out[slot + rt_trace.CELL_SHADOW_LOWER] = s_lo - wp.vec3(s_pad)
    cell_out[slot + rt_trace.CELL_SHADOW_UPPER] = s_hi + wp.vec3(s_pad)
  else:
    cell_out[slot + rt_trace.CELL_SHADOW_LOWER] = wp.vec3(wp.static(BIG))
    cell_out[slot + rt_trace.CELL_SHADOW_UPPER] = wp.vec3(-wp.static(BIG))


@specialize
def write_world_fused(*, world_optics: bool = False):  # noqa: C901, PLR0915 (fused bounds + cell + instances megakernel)
  """Single-launch fused per-world setup kernel for triangle-only scenes (`ntri <=
  FUSED_SETUP_MAX_WORLD_INSTANCES` and `nworld <= FUSED_SETUP_MAX_WORLDS`): computes world bounds,
  caster-only shadow bounds, cell transform (`update_cell`), and per-world `OptixInstance` records
  (`write_instances`) in one block per world."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"default_grid_stride": False, "block_dim": BOUNDS_BLOCK},
  )
  def fused_world_setup(  # noqa: C901, PLR0915 (single-launch fused bounds + cell + instances)
    # Model:
    instance_type: wp.array1d[int],
    instance_mesh: wp.array2d[int],
    color_rule: int,
    instance_material: wp.array2d[int],
    instance_size: wp.array2d[wp.vec3],
    instance_color: wp.array2d[wp.vec4],
    material_base_color: wp.array2d[wp.vec4],
    mesh_handle: wp.array1d[wp.uint64],
    mesh_lower: wp.array1d[wp.vec3],
    mesh_upper: wp.array1d[wp.vec3],
    mesh_frame_t: wp.array1d[wp.mat33],
    cube_handle: wp.uint64,
    hfield_handle: wp.array1d[wp.uint64],
    hfield_half: wp.array1d[wp.vec3],
    instance_flags: wp.array1d[wp.uint32],
    instance_handle: wp.array1d[wp.uint64],
    instance_mask: wp.array1d[wp.uint32],
    # Data in:
    instance_pos_in: wp.array2d[wp.vec3],
    instance_rot_in: wp.array2d[wp.mat33],
    instance_visible_in: wp.array2d[int],
    visible_slot: wp.array1d[int],
    # In:
    use_visible: bool,
    ids: wp.array1d[int],
    cols: wp.array1d[int],
    grid: wp.vec3i,
    # Out:
    cell_out: wp.array1d[wp.vec3],
    instances_out: wp.array1d[OptixInstance],
  ):
    """Fused bounds, cell and triangle-instance writer for one world per block."""
    worldid, lane = wp.tid()
    lanes = wp.block_dim()
    n = ids.shape[0]
    p_lo = wp.vec3(wp.static(BIG))
    p_hi = wp.vec3(-wp.static(BIG))
    cnt = int(0)
    for k in range(lane, n, lanes):
      col = cols[k]
      pos = wp.vec3(instance_pos_in[worldid, col])
      if reach.placed(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k])):
        p_lo = wp.min(p_lo, pos)
        p_hi = wp.max(p_hi, pos)
        cnt += 1
    r_lo = wp.vec3(wp.tile_min(wp.tile(p_lo[0]))[0], wp.tile_min(wp.tile(p_lo[1]))[0], wp.tile_min(wp.tile(p_lo[2]))[0])
    r_hi = wp.vec3(wp.tile_max(wp.tile(p_hi[0]))[0], wp.tile_max(wp.tile(p_hi[1]))[0], wp.tile_max(wp.tile(p_hi[2]))[0])
    total = wp.tile_sum(wp.tile(cnt))[0]
    ref = wp.vec3(0.0)
    if total > 0:
      extent = r_hi - r_lo
      if wp.max(wp.max(extent[0], extent[1]), extent[2]) <= wp.static(reach.NEAR_RADIUS):
        ref = 0.5 * (r_lo + r_hi)
      else:
        half = (total + 1) // 2
        for axis in range(3):
          a = r_lo[axis]
          b = r_hi[axis]
          while b - a > wp.static(reach.MEDIAN_RESOLUTION):
            mid = 0.5 * (a + b)
            c = int(0)
            for k in range(lane, n, lanes):
              col = cols[k]
              pos = wp.vec3(instance_pos_in[worldid, col])
              if (
                reach.placed(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k]))
                and pos[axis] <= mid
              ):
                c += 1
            if wp.tile_sum(wp.tile(c))[0] >= half:
              b = mid
            else:
              a = mid
          ref[axis] = b
    lo = wp.vec3(wp.static(BIG))
    hi = wp.vec3(-wp.static(BIG))
    s_lo = wp.vec3(wp.static(BIG))
    s_hi = wp.vec3(-wp.static(BIG))
    for k in range(lane, n, lanes):
      gi = ids[k]
      col = cols[k]
      pos = wp.vec3(instance_pos_in[worldid, col])
      rot = wp.mat33(instance_rot_in[worldid, col])
      size = batched(instance_size, worldid, gi)
      if reach.drawn(ref, pos, rot, size):
        lower, upper = _member_aabb(
          instance_type, instance_mesh, mesh_lower, mesh_upper, mesh_frame_t, hfield_half, worldid, gi, pos, rot, size
        )
        lo = wp.min(lo, lower)
        hi = wp.max(hi, upper)
        if (instance_mask[gi] & wp.uint32(rt_trace.NO_SHADOW_BITS)) == wp.uint32(0):
          rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
          if instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi):
            s_lo = wp.min(s_lo, lower)
            s_hi = wp.max(s_hi, upper)
    w_lo = wp.vec3(wp.tile_min(wp.tile(lo[0]))[0], wp.tile_min(wp.tile(lo[1]))[0], wp.tile_min(wp.tile(lo[2]))[0])
    w_hi = wp.vec3(wp.tile_max(wp.tile(hi[0]))[0], wp.tile_max(wp.tile(hi[1]))[0], wp.tile_max(wp.tile(hi[2]))[0])
    ws_lo = wp.vec3(wp.tile_min(wp.tile(s_lo[0]))[0], wp.tile_min(wp.tile(s_lo[1]))[0], wp.tile_min(wp.tile(s_lo[2]))[0])
    ws_hi = wp.vec3(wp.tile_max(wp.tile(s_hi[0]))[0], wp.tile_max(wp.tile(s_hi[1]))[0], wp.tile_max(wp.tile(s_hi[2]))[0])
    c_lo = w_lo
    c_hi = w_hi
    if c_lo[0] > c_hi[0]:
      c_lo = wp.vec3(0.0)
      c_hi = wp.vec3(0.0)
    c_ext = c_hi - c_lo
    largest = wp.max(wp.max(c_ext[0], c_ext[1]), c_ext[2])
    pad = wp.static(rt_trace.CELL_PAD_REL) * largest + wp.static(rt_trace.CELL_PAD_ABS)
    span = largest + 4.0 * pad
    scale = float(1.0)
    while scale * span > 1.0:
      scale = 0.5 * scale
    while 2.0 * scale * span <= 1.0:
      scale = 2.0 * scale
    center = 0.5 * (c_lo + c_hi)
    offset = rt_trace.world_offset(grid, worldid)
    if lane == 0:
      slot = worldid * wp.static(rt_trace.CELL_SIZE)
      cell_out[slot + wp.static(rt_trace.CELL_LOWER)] = c_lo - wp.vec3(pad)
      cell_out[slot + wp.static(rt_trace.CELL_UPPER)] = c_hi + wp.vec3(pad)
      cell_out[slot + wp.static(rt_trace.CELL_SCALE)] = wp.vec3(scale)
      cell_out[slot + wp.static(rt_trace.CELL_CENTER)] = center
      cell_out[slot + wp.static(rt_trace.CELL_OFFSET)] = offset
      cell_out[slot + wp.static(rt_trace.CELL_REF)] = ref
      if ws_lo[0] <= ws_hi[0]:
        s_ext = ws_hi - ws_lo
        s_largest = wp.max(wp.max(s_ext[0], s_ext[1]), s_ext[2])
        s_pad = wp.static(rt_trace.CELL_PAD_REL) * s_largest + wp.static(rt_trace.CELL_PAD_ABS)
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_LOWER)] = ws_lo - wp.vec3(s_pad)
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_UPPER)] = ws_hi + wp.vec3(s_pad)
      else:
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_LOWER)] = wp.vec3(wp.static(BIG))
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_UPPER)] = wp.vec3(-wp.static(BIG))
    for k in range(lane, n, lanes):
      gi = ids[k]
      col = cols[k]
      rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
      size = batched(instance_size, worldid, gi)
      pos = wp.vec3(instance_pos_in[worldid, col])
      rot = wp.mat33(instance_rot_in[worldid, col])
      ok = reach.drawn(ref, pos, rot, size)
      cpos = wp.where(ok, (pos - center) * scale + offset, offset)
      crot = rot if ok else wp.mat33(0.0)
      visible = ok and instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi)
      handle = cube_handle
      gtype = instance_type[gi]
      if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
        meshid = batched(instance_mesh, worldid, gi)
        nmesh = mesh_handle.shape[0]
        visible = visible and meshid >= 0 and meshid < nmesh
        handle = mesh_handle[wp.clamp(meshid, 0, nmesh - 1)]
        if instance_handle[gi] != wp.uint64(0):
          handle = instance_handle[gi]
        crot = gas_frame(mesh_frame_t, gtype, meshid, crot)
      elif gtype == int(ShapeType.HFIELD):
        hid = batched(instance_mesh, worldid, gi)
        handle = hfield_handle[wp.clamp(hid, 0, hfield_handle.shape[0] - 1)]
        visible = visible and hid >= 0 and hid < hfield_handle.shape[0] and handle != wp.uint64(0)
      elif ok:
        crot = crot @ wp.diag(size)
      crot = crot * scale
      inst = transform_rows(crot, cpos, OptixInstance())
      inst.instance_id = wp.uint32(gi)
      inst.sbt_offset = wp.uint32(0)
      inst.visibility_mask = wp.where(visible, instance_mask[gi], wp.uint32(0))
      if wp.static(world_optics):
        inst.flags = instance_flags[world_entry(instance_type.shape[0], worldid, gi)]
      else:
        inst.flags = instance_flags[gi]
      inst.handle = handle
      instances_out[worldid * n + k] = inst

  return fused_world_setup


@specialize
def write_world_fused_mixed(*, world_optics: bool = False):  # noqa: C901, PLR0915 (fused bounds + cell + tri/curve/prim)
  """Single-launch fused per-world setup kernel for scenes with any mix of triangle (mesh/SDF/
  hfield/box), linear-curve (sphere/capsule), and custom-primitive (ellipsoid/cylinder) instances
  (`ntri + ncurve + nprim <= FUSED_SETUP_MAX_WORLD_INSTANCES` and `nworld <=
  FUSED_SETUP_MAX_WORLDS`): computes world bounds, caster-only shadow bounds, cell transform
  (`update_cell`), and writes triangle `OptixInstance` records, curve vertices/widths, and
  custom-primitive AABBs/codes in one block per world.

  `ids` and `cols` hold `tri_ids + curve_ids + prim_ids` in exact group order (`ntri`, `ncurve`,
  `nprim`)."""

  @wp.kernel(
    module="unique",
    enable_backward=False,
    module_options={"default_grid_stride": False, "block_dim": BOUNDS_BLOCK},
  )
  def fused_world_setup_mixed(  # noqa: C901, PLR0915 (single-launch fused bounds + cell + tri/curve/prim)
    # Model:
    instance_type: wp.array1d[int],
    instance_mesh: wp.array2d[int],
    color_rule: int,
    instance_material: wp.array2d[int],
    instance_size: wp.array2d[wp.vec3],
    instance_color: wp.array2d[wp.vec4],
    material_base_color: wp.array2d[wp.vec4],
    mesh_handle: wp.array1d[wp.uint64],
    mesh_lower: wp.array1d[wp.vec3],
    mesh_upper: wp.array1d[wp.vec3],
    mesh_frame_t: wp.array1d[wp.mat33],
    cube_handle: wp.uint64,
    hfield_handle: wp.array1d[wp.uint64],
    hfield_half: wp.array1d[wp.vec3],
    instance_flags: wp.array1d[wp.uint32],
    instance_handle: wp.array1d[wp.uint64],
    instance_mask: wp.array1d[wp.uint32],
    # Data in:
    instance_pos_in: wp.array2d[wp.vec3],
    instance_rot_in: wp.array2d[wp.mat33],
    instance_visible_in: wp.array2d[int],
    visible_slot: wp.array1d[int],
    # In:
    use_visible: bool,
    ids: wp.array1d[int],
    cols: wp.array1d[int],
    ntri: int,
    ncurve: int,
    nprim: int,
    grid: wp.vec3i,
    # Out:
    cell_out: wp.array1d[wp.vec3],
    instances_out: wp.array1d[OptixInstance],
    curve_vertices_out: wp.array1d[wp.vec3],
    curve_widths_out: wp.array1d[float],
    prim_aabbs_out: wp.array1d[Aabb],
    prim_code_out: wp.array2d[int],
  ):
    """Fused bounds, cell, and triangle / curve / primitive writer for one world per block."""
    worldid, lane = wp.tid()
    lanes = wp.block_dim()
    n = ntri + ncurve + nprim
    p_lo = wp.vec3(wp.static(BIG))
    p_hi = wp.vec3(-wp.static(BIG))
    cnt = int(0)
    for k in range(lane, n, lanes):
      col = cols[k]
      pos = wp.vec3(instance_pos_in[worldid, col])
      if reach.placed(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k])):
        p_lo = wp.min(p_lo, pos)
        p_hi = wp.max(p_hi, pos)
        cnt += 1
    r_lo = wp.vec3(wp.tile_min(wp.tile(p_lo[0]))[0], wp.tile_min(wp.tile(p_lo[1]))[0], wp.tile_min(wp.tile(p_lo[2]))[0])
    r_hi = wp.vec3(wp.tile_max(wp.tile(p_hi[0]))[0], wp.tile_max(wp.tile(p_hi[1]))[0], wp.tile_max(wp.tile(p_hi[2]))[0])
    total = wp.tile_sum(wp.tile(cnt))[0]
    ref = wp.vec3(0.0)
    if total > 0:
      extent = r_hi - r_lo
      if wp.max(wp.max(extent[0], extent[1]), extent[2]) <= wp.static(reach.NEAR_RADIUS):
        ref = 0.5 * (r_lo + r_hi)
      else:
        half = (total + 1) // 2
        for axis in range(3):
          a = r_lo[axis]
          b = r_hi[axis]
          while b - a > wp.static(reach.MEDIAN_RESOLUTION):
            mid = 0.5 * (a + b)
            c = int(0)
            for k in range(lane, n, lanes):
              col = cols[k]
              pos = wp.vec3(instance_pos_in[worldid, col])
              if (
                reach.placed(pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, ids[k]))
                and pos[axis] <= mid
              ):
                c += 1
            if wp.tile_sum(wp.tile(c))[0] >= half:
              b = mid
            else:
              a = mid
          ref[axis] = b
    lo = wp.vec3(wp.static(BIG))
    hi = wp.vec3(-wp.static(BIG))
    s_lo = wp.vec3(wp.static(BIG))
    s_hi = wp.vec3(-wp.static(BIG))
    for k in range(lane, n, lanes):
      gi = ids[k]
      col = cols[k]
      pos = wp.vec3(instance_pos_in[worldid, col])
      rot = wp.mat33(instance_rot_in[worldid, col])
      size = batched(instance_size, worldid, gi)
      if reach.drawn(ref, pos, rot, size):
        lower, upper = _member_aabb(
          instance_type, instance_mesh, mesh_lower, mesh_upper, mesh_frame_t, hfield_half, worldid, gi, pos, rot, size
        )
        lo = wp.min(lo, lower)
        hi = wp.max(hi, upper)
        if (instance_mask[gi] & wp.uint32(rt_trace.NO_SHADOW_BITS)) == wp.uint32(0):
          rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
          if instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi):
            s_lo = wp.min(s_lo, lower)
            s_hi = wp.max(s_hi, upper)
    w_lo = wp.vec3(wp.tile_min(wp.tile(lo[0]))[0], wp.tile_min(wp.tile(lo[1]))[0], wp.tile_min(wp.tile(lo[2]))[0])
    w_hi = wp.vec3(wp.tile_max(wp.tile(hi[0]))[0], wp.tile_max(wp.tile(hi[1]))[0], wp.tile_max(wp.tile(hi[2]))[0])
    ws_lo = wp.vec3(wp.tile_min(wp.tile(s_lo[0]))[0], wp.tile_min(wp.tile(s_lo[1]))[0], wp.tile_min(wp.tile(s_lo[2]))[0])
    ws_hi = wp.vec3(wp.tile_max(wp.tile(s_hi[0]))[0], wp.tile_max(wp.tile(s_hi[1]))[0], wp.tile_max(wp.tile(s_hi[2]))[0])
    c_lo = w_lo
    c_hi = w_hi
    if c_lo[0] > c_hi[0]:
      c_lo = wp.vec3(0.0)
      c_hi = wp.vec3(0.0)
    c_ext = c_hi - c_lo
    largest = wp.max(wp.max(c_ext[0], c_ext[1]), c_ext[2])
    pad = wp.static(rt_trace.CELL_PAD_REL) * largest + wp.static(rt_trace.CELL_PAD_ABS)
    span = largest + 4.0 * pad
    scale = float(1.0)
    while scale * span > 1.0:
      scale = 0.5 * scale
    while 2.0 * scale * span <= 1.0:
      scale = 2.0 * scale
    center = 0.5 * (c_lo + c_hi)
    offset = rt_trace.world_offset(grid, worldid)
    if lane == 0:
      slot = worldid * wp.static(rt_trace.CELL_SIZE)
      cell_out[slot + wp.static(rt_trace.CELL_LOWER)] = c_lo - wp.vec3(pad)
      cell_out[slot + wp.static(rt_trace.CELL_UPPER)] = c_hi + wp.vec3(pad)
      cell_out[slot + wp.static(rt_trace.CELL_SCALE)] = wp.vec3(scale)
      cell_out[slot + wp.static(rt_trace.CELL_CENTER)] = center
      cell_out[slot + wp.static(rt_trace.CELL_OFFSET)] = offset
      cell_out[slot + wp.static(rt_trace.CELL_REF)] = ref
      if ws_lo[0] <= ws_hi[0]:
        s_ext = ws_hi - ws_lo
        s_largest = wp.max(wp.max(s_ext[0], s_ext[1]), s_ext[2])
        s_pad = wp.static(rt_trace.CELL_PAD_REL) * s_largest + wp.static(rt_trace.CELL_PAD_ABS)
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_LOWER)] = ws_lo - wp.vec3(s_pad)
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_UPPER)] = ws_hi + wp.vec3(s_pad)
      else:
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_LOWER)] = wp.vec3(wp.static(BIG))
        cell_out[slot + wp.static(rt_trace.CELL_SHADOW_UPPER)] = wp.vec3(-wp.static(BIG))
    for k in range(lane, n, lanes):
      gi = ids[k]
      col = cols[k]
      rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, worldid, gi)
      size = batched(instance_size, worldid, gi)
      pos = wp.vec3(instance_pos_in[worldid, col])
      rot = wp.mat33(instance_rot_in[worldid, col])
      ok = reach.drawn(ref, pos, rot, size)
      cpos = wp.where(ok, (pos - center) * scale + offset, offset)
      crot = rot if ok else wp.mat33(0.0)
      visible = ok and instance_shown(visible_slot, instance_visible_in, rgba, use_visible, worldid, gi)
      gtype = instance_type[gi]
      if k < ntri:
        handle = cube_handle
        if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
          meshid = batched(instance_mesh, worldid, gi)
          nmesh = mesh_handle.shape[0]
          visible = visible and meshid >= 0 and meshid < nmesh
          handle = mesh_handle[wp.clamp(meshid, 0, nmesh - 1)]
          if instance_handle[gi] != wp.uint64(0):
            handle = instance_handle[gi]
          crot = gas_frame(mesh_frame_t, gtype, meshid, crot)
        elif gtype == int(ShapeType.HFIELD):
          hid = batched(instance_mesh, worldid, gi)
          handle = hfield_handle[wp.clamp(hid, 0, hfield_handle.shape[0] - 1)]
          visible = visible and hid >= 0 and hid < hfield_handle.shape[0] and handle != wp.uint64(0)
        elif ok:
          crot = crot @ wp.diag(size)
        crot = crot * scale
        inst = transform_rows(crot, cpos, OptixInstance())
        inst.instance_id = wp.uint32(gi)
        inst.sbt_offset = wp.uint32(0)
        inst.visibility_mask = wp.where(visible, instance_mask[gi], wp.uint32(0))
        if wp.static(world_optics):
          inst.flags = instance_flags[world_entry(instance_type.shape[0], worldid, gi)]
        else:
          inst.flags = instance_flags[gi]
        inst.handle = handle
        instances_out[worldid * ntri + k] = inst
      elif k < ntri + ncurve:
        ck = k - ntri
        csize = size * scale
        caxis = wp.vec3(0.0)
        if gtype == int(ShapeType.CAPSULE) and ok:
          caxis = csize[1] * wp.vec3(crot[0, 2], crot[1, 2], crot[2, 2])
        ci = worldid * ncurve + ck
        curve_vertices_out[2 * ci] = cpos - caxis
        curve_vertices_out[2 * ci + 1] = cpos + caxis
        radius = wp.where(visible, csize[0], 0.0)
        curve_widths_out[2 * ci] = radius
        curve_widths_out[2 * ci + 1] = radius
      else:
        pk = k - ntri - ncurve
        csize = size * scale
        pi = worldid * nprim + pk
        prim_aabbs_out[pi] = Aabb(cpos[0], cpos[1], cpos[2], cpos[0], cpos[1], cpos[2])
        if visible:
          prim_aabbs_out[pi] = padded_aabb(gtype, cpos, crot, csize)
        prim_code_out[worldid, pk] = wp.where(visible, gi, -1 - gi)

  return fused_world_setup_mixed
