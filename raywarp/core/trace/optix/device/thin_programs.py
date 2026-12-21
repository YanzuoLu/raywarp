"""Single fixed tiny OptiX module for 3-stage thin-trace / wavefront rendering.

One PTX and one `ModuleRecord` (zero bound values, `maxTraceDepth=1`, `numPayloadTypes=2`) serve
every scene, setting, output layout, `aa.spp`, camera lens model, GI bake, light grid, and area
shadow pass:
- `__raygen__primary`: pinhole / orthographic primary visibility buffer (`VisBuffer`, 16 B/sample)
- `__raygen__primary_distortion`: OpenCV distortion & Kannala-Brandt fisheye primary visibility
- `__raygen__primary_bundle`: per-pixel ray-bundle primary visibility
- `__raygen__trace_closest_batch`: batched closest-hit rays (reflections, translucent layers, GI,
  area shadows; analytic solid-glass `leave` when `inside >= 0`)
- `__raygen__trace_shadow_batch`: batched 40 B occlusion / translucent shadow rays (direct-indexed
  zero-atomic fast path for 1-caster scenes or compacted atomic scatter-add)
- Fixed miss, triangle, curve, and custom-primitive programs reading `p.geo` and `p.cams` directly
  from hardware broadcast `__constant__` `ThinLaunchParams` (well below OptiX's 8192 B cliff, zero
  global-memory struct copies, zero `inline=False` ABI stack frames, `fast_math=True`).
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from typing import Final, Protocol, cast

import warp as wp

from raywarp._base.types import TWO_SIDED, ShapeType
from raywarp.core.build.kernel_cache.local_cache import ModuleRecord
from raywarp.core.build.variants import tiers
from raywarp.core.kernels import native
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_NONE, Features
from raywarp.core.kernels.abi.rays import (
  Hit,
  LiveUvCutout,
  MeshInstance,
  casts_shadow,
  no_hit,
  offset_floor,
  ray_offset,
  world_transmit,
  world_twosided,
)
from raywarp.core.kernels.abi.structs import Cameras
from raywarp.core.kernels.abi.tables import batched, in_table, instance_rgba, instance_visible
from raywarp.core.kernels.abi.toggles import Toggles
from raywarp.core.kernels.wf_common import (
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  SH_FLAG_BUDGET,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_SHADOW_AOV,
  SH_FLAG_SOFT,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_BOX,
  THIN_CENTRED_FIRST,
  THIN_CULL,
  THIN_DIRECT_SHADOW,
  THIN_LEAVE_GLASS,
  THIN_LIGHT_LINKING,
  THIN_MESH,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_TWO_SIDED,
  THIN_WORLD,
  THIN_WORLD_OPTICS,
  THIN_WORLD_UV,
  WORLD_MASK,
  ClosestBatch,
  ShadowBatch,
  VisBuffer,
  WavefrontGeo,
  encode_vis_hit,
  wf_atomic_add_vec2,
  wf_atomic_or_u32,
)
from raywarp.core.post.temporal.state import PrevCamera
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights.bvh import LightExtras
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.accel import cutout
from raywarp.core.trace.accel.instances import closer, culled
from raywarp.core.trace.accel.primitives import (
  RAY_TOL_REL,
  ray_capsule,
  ray_cylinder,
  ray_ellipsoid,
  ray_plane,
  ray_sphere,
)
from raywarp.core.trace.optix.device import hits, intrinsics
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary


class SceneFlags(Protocol):
  """Read-only acceleration-structure flags consumed by hit groups and thin-trace launch setup."""

  @property
  def has_mesh(self) -> bool:
    """Triangle meshes."""
    ...

  @property
  def has_box(self) -> bool:
    """Boxes (custom primitives)."""
    ...

  @property
  def has_instances(self) -> bool:
    """Per-world instances (the world structure)."""
    ...

  @property
  def has_shared(self) -> bool:
    """Instances shared by every world (the shared structure)."""
    ...

  @property
  def translucent_triangles(self) -> bool:
    """Translucent shadow casters among the triangles."""
    ...

  @property
  def translucent_curves(self) -> tuple[bool, bool]:
    """Translucent casters among the curves, per structure (world, shared)."""
    ...

  @property
  def shared_visible(self) -> bool:
    """Per-world visibility of the shared instances."""
    ...

  @property
  def primitive_types(self) -> tuple[int, ...]:
    """The custom primitive types of the world structure."""
    ...

  @property
  def shared_primitive_types(self) -> tuple[int, ...]:
    """The custom primitive types of the shared structure."""
    ...

  @property
  def has_world_curves(self) -> bool:
    """Curves (spheres, capsules) in the world structure."""
    ...

  @property
  def has_shared_curves(self) -> bool:
    """Curves in the shared structure."""
    ...

  @property
  def has_omm(self) -> bool:
    """Opacity micromaps."""
    ...


def build_word(build: Features, effective: Features, scene: SceneFlags) -> int:
  """The value of build `build`'s toggle word over `scene`'s structures for a frame's effective
  `Features`: `tiers.word` plus the geometry bits `scene` uses (`toggles.GEO_*`)."""
  geometry = (
    (toggles.GEO_PLANES if effective.planes != PLANES_NONE else 0)
    | (toggles.GEO_WORLD if scene.has_instances else 0)
    | (toggles.GEO_SHARED if scene.has_shared else 0)
    | (toggles.GEO_COMPACT if effective.compact_poses else 0)
    | (toggles.GEO_VISIBLE if effective.visibility else 0)
    | (toggles.GEO_SHARED_VISIBLE if effective.visibility and scene.shared_visible else 0)
  )
  return tiers.word(build, effective) | (geometry & build.bound)


def intersection_name(gtype: int, *, shared: bool = False, shadow: bool = False) -> str:
  """The semantic name of the intersection program of custom type `gtype` (per-world or shared;
  `shadow`: the shadow traces' ray type)."""
  return f"__intersection__{ShapeType(gtype).name.lower()}{'_shared' if shared else ''}{'_shadow' if shadow else ''}"

# Semantic names of the five thin ray-generation programs in the single fixed module.
THIN_MODULE_NAME: Final = "raywarp_optix_thin"
THIN_PRIMARY: Final = "__raygen__primary"
THIN_PRIMARY_DISTORTION: Final = "__raygen__primary_distortion"
THIN_PRIMARY_BUNDLE: Final = "__raygen__primary_bundle"
THIN_CLOSEST_BATCH: Final = "__raygen__trace_closest_batch"
THIN_SHADOW_BATCH: Final = "__raygen__trace_shadow_batch"
THIN_RAYGENS: Final = (
  THIN_PRIMARY,
  THIN_PRIMARY_DISTORTION,
  THIN_PRIMARY_BUNDLE,
  THIN_CLOSEST_BATCH,
  THIN_SHADOW_BATCH,
)
# Register cap for the tiny thin-trace OptiX module.
THIN_MAX_REGISTERS: Final = 64
# Launch-parameter size target (well below OptiX's 8192 B local-copy cliff).
THIN_PARAMS_LIMIT: Final = 6144


@wp.struct
class ThinGeo:
  """Slim traversal-only geometry struct embedded in `__constant__` `ThinLaunchParams`."""

  instance_type: wp.array1d[int]
  instance_mesh: wp.array2d[int]
  instance_material: wp.array2d[int]
  instance_size: wp.array2d[wp.vec3]
  instance_color: wp.array2d[wp.vec4]
  material_base_color: wp.array2d[wp.vec4]
  color_rule: int
  rt: Toggles
  bits: int
  bits2: int
  instance_pos: wp.array2d[wp.vec3]
  instance_rot: wp.array2d[wp.mat33]
  instance_shadow_transmit: wp.array1d[wp.vec3]
  instance_twosided: wp.array1d[int]
  plane_ids: wp.array1d[int]
  pose_slot: wp.array1d[int]
  shared_pos: wp.array1d[wp.vec3]
  shared_rot: wp.array1d[wp.mat33]
  instance_visible: wp.array2d[int]
  visible_slot: wp.array1d[int]
  mesh_instance: wp.array1d[MeshInstance]
  nmesh: int
  cut: LiveUvCutout
  ray_floor: wp.array1d[float]
  rt_handle: wp.uint64
  rt_cell: wp.array1d[wp.vec3]
  rt_grid: wp.vec3i
  rt_shared: wp.uint64


def thin_geo_from(geo: WavefrontGeo) -> ThinGeo:
  """Copies the traversal-only fields of `WavefrontGeo` into `ThinGeo`."""
  t = ThinGeo()
  t.instance_type = geo.instance_type
  t.instance_mesh = geo.instance_mesh
  t.instance_material = geo.instance_material
  t.instance_size = geo.instance_size
  t.instance_color = geo.instance_color
  t.material_base_color = geo.material_base_color
  t.color_rule = geo.color_rule
  t.rt = geo.rt
  t.bits = geo.bits
  t.bits2 = geo.bits2
  t.instance_pos = geo.instance_pos
  t.instance_rot = geo.instance_rot
  t.instance_shadow_transmit = geo.instance_shadow_transmit
  t.instance_twosided = geo.instance_twosided
  t.plane_ids = geo.plane_ids
  t.pose_slot = geo.pose_slot
  t.shared_pos = geo.shared_pos
  t.shared_rot = geo.shared_rot
  t.instance_visible = geo.instance_visible
  t.visible_slot = geo.visible_slot
  t.mesh_instance = geo.mesh_instance
  t.nmesh = geo.nmesh
  t.cut = cast(LiveUvCutout, geo.cut)
  t.ray_floor = geo.ray_floor
  t.rt_handle = geo.rt_handle
  t.rt_cell = geo.rt_cell
  t.rt_grid = geo.rt_grid
  t.rt_shared = geo.rt_shared
  return t


@wp.struct
class ThinShadowBatch:
  """Slim shadow-batch struct embedded in `ThinLaunchParams` (`-228 B` vs `ShadowBatch`: omits
  host/filter-only `primary_scale`, `soft_filter`, `soft_unsh`, `soft_geom`, `soft_pix_info`)."""

  ray0: wp.array1d[wp.vec4]
  weight: wp.array1d[wp.vec3]
  meta: wp.array1d[wp.vec3i]
  count: wp.array1d[wp.int32]
  capacity: wp.int32
  accum_hdr: wp.array1d[wp.vec3]
  accum_direct: wp.array1d[wp.vec3]
  accum_indirect: wp.array1d[wp.vec3]
  budget_vis: wp.array1d[wp.vec3]
  shadow_aov: wp.array1d[wp.float32]
  soft_pen_param: wp.array1d[wp.vec4]
  soft_pix_dst: wp.array1d[wp.int32]
  soft_accum: wp.array1d[wp.vec3]
  soft_pen_acc: wp.array1d[wp.vec2]
  soft_state_bits: wp.array1d[wp.uint32]


def thin_shadow_batch_from(sq: ShadowBatch) -> ThinShadowBatch:
  """Copies the trace-side shadow queue fields from `ShadowBatch` into `ThinShadowBatch`."""
  ts = ThinShadowBatch()
  ts.ray0 = sq.ray0
  ts.weight = sq.weight
  ts.meta = sq.meta
  ts.count = sq.count
  ts.capacity = sq.capacity
  ts.accum_hdr = sq.accum_hdr
  ts.accum_direct = sq.accum_direct
  ts.accum_indirect = sq.accum_indirect
  ts.budget_vis = sq.budget_vis
  ts.shadow_aov = sq.shadow_aov
  ts.soft_pen_param = sq.soft_pen_param
  ts.soft_pix_dst = sq.soft_pix_dst
  ts.soft_accum = sq.soft_accum
  ts.soft_pen_acc = sq.soft_pen_acc
  ts.soft_state_bits = sq.soft_state_bits
  return ts


@wp.struct
class ThinLaunchParams:
  """Fixed `__constant__` launch parameters (~4.1 KB, well below OptiX's 8192 B cliff) shared by
  every thin-trace OptiX program with zero global-memory struct indirection."""

  geo: ThinGeo
  cams: Cameras
  prev_camera_ptr: wp.uint64
  prev_count_ptr: wp.uint64
  jitter_ptr: wp.uint64
  # The render's seed (`WavefrontChunk.seed`): the aperture key of the primary rays.
  seed_ptr: wp.uint64
  light_extras_ptr: wp.uint64
  shadow_light_idx_ptr: wp.uint64
  shadow_light_idx_len: int
  curve_instance: wp.array1d[int]
  prim_code: wp.array2d[int]
  shared_curve_instance: wp.array1d[int]
  shared_prim_code: wp.array2d[int]
  face_normal: wp.array1d[wp.uint32]
  vis: VisBuffer
  closest_batch: ClosestBatch
  shadow_batch: ThinShadowBatch
  offset: wp.int64
  world_offset: int
  chunk_worlds: int
  ray_offset: int
  chunk_nray: int
  nworld: int
  spp: int
  trace_flags: int
  launch_stride: int


def thin_params_size() -> int:
  """Byte size of `ThinLaunchParams` (checked <= `THIN_PARAMS_LIMIT` < 8192 B)."""
  return wp.types.type_size_in_bytes(ThinLaunchParams)


def thin_raygen_name(model: primary.CameraModel) -> str:
  """Primary raygen entrypoint name in the fixed thin module for camera model `model`."""
  if model == primary.DISTORTION:
    return THIN_PRIMARY_DISTORTION
  if model == primary.BUNDLE:
    return THIN_PRIMARY_BUNDLE
  return THIN_PRIMARY


def thin_module_record(
  *,
  has_curves: bool = True,
  has_custom: bool = True,
  opacity_micromaps: bool = True,
) -> ModuleRecord:
  """`ModuleRecord` for the thin OptiX module specialized to scene primitive capabilities
  (`has_curves`, `has_custom`, `opacity_micromaps`) so triangle-only scenes unlock pure-triangle
  OptiX RT-core traversal."""
  return ModuleRecord(
    has_curves=has_curves,
    has_custom=has_custom,
    opacity_micromaps=opacity_micromaps,
    max_registers=THIN_MAX_REGISTERS,
    bound=(),
  )


def thin_ptx_key(arch: int) -> str:
  """Cache key of the single fixed thin OptiX module PTX for target `arch` (invariant to scenes,
  settings, outputs, `aa.spp`, and camera models)."""
  inc = intrinsics.include_dir()
  parts = (
    "thin_wavefront_v2",
    arch,
    wp.config.version,
    (wp.config.mode, wp.config.optimization_level, wp.config.verify_fp, wp.config.verify_cuda, wp.config.lineinfo),
    intrinsics.header_version(inc) if inc is not None else None,
  )
  return hashlib.blake2b(repr(parts).encode(), digest_size=16).hexdigest()


def thin_anyhit_programs() -> frozenset[str]:
  """All six any-hit programs compiled into the fixed thin OptiX module."""
  return frozenset(
    {
      "__anyhit__triangle",
      "__anyhit__triangle_shadow",
      "__anyhit__curve",
      "__anyhit__curve_shadow",
      "__anyhit__curve_shared",
      "__anyhit__curve_shared_shadow",
    }
  )


def _thin_program(module: wp.Module, name: str) -> Callable[[Callable[[ThinLaunchParams], None]], wp.Kernel]:
  """Decorator registering `fn(p: ThinLaunchParams)` as OptiX entry `name` in `module`."""

  def decorator(fn: Callable[[ThinLaunchParams], None]) -> wp.Kernel:
    fn.__annotations__ = {fn.__code__.co_varnames[0]: ThinLaunchParams}
    return wp.kernel(fn, module=module, name=name, enable_backward=False, entry_point_abi="external_constant_params")

  return decorator


@wp.func(inline=True)
def _thin_pixel(
  # Model:
  cams: Cameras,
  # In:
  worldid: int,
  rayid: int,
) -> camera.Pixel:
  """Reconstructs `camera.Pixel` directly from `__constant__` `cams` (no `OutputArrays` needed)."""
  pix = camera.Pixel()
  pix.camid = -1
  loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
  if loc[0] == -1:
    return pix
  camid = loc[0]
  px = loc[1]
  py = loc[2]
  pix.camid = camid
  pix.worldid = worldid
  pix.lens = cams.lens[camid]
  pix.want_rgb = True
  pix.want_depth = False
  pix.want_seg = False
  pix.width = cams.camera_res[camid][0]
  pix.height = cams.camera_res[camid][1]
  pix.px = px
  pix.py = py
  pix.pixelid = py * pix.width + px
  pix.fovy = batched(cams.camera_fovy, worldid, camid)
  pix.intrinsics = batched(cams.camera_intrinsics, worldid, camid)
  pix.distortion = batched(cams.camera_distortion, worldid, camid)
  pix.rot = cams.camera_rot[worldid, camid]
  pix.pos = cams.camera_pos[worldid, camid]
  return pix


@wp.func(inline=True)
def _thin_triangle_normal(
  # Model:
  geo: ThinGeo,
  face_normal: wp.array1d[wp.uint32],
  # In:
  worldid: int,
  gi: int,
  face: int,
) -> wp.vec3:
  """Object-space triangle normal of mesh/SDF/hfield/flex hit."""
  if gi < wp.static(rt_trace.FLEX_INSTANCE):
    gtype = geo.instance_type[gi]
    if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
      mesh_id = in_table(batched(geo.instance_mesh, worldid, gi), geo.cut.mesh_adr.shape[0])
      if mesh_id >= 0:
        return unpack_unit(face_normal[geo.cut.mesh_adr[mesh_id].face + face])
  return native.optix_triangle_face_normal()


@wp.func(inline=True)
def _thin_merge_hit(best: Hit, candidate: Hit) -> Hit:
  """Merges `candidate` into `best` with `closer`'s tie window."""
  if best.instance_id == -1:
    return candidate
  closer(best, candidate)
  return best


def build_thin() -> wp.Module:  # noqa: C901, PLR0915  # single fixed OptiX module definition
  """Defines the ONE fixed tiny OptiX module (5 raygens + inlined hit/anyhit/IS programs)."""
  module = wp.Module(THIN_MODULE_NAME, None)
  bound = toggles.BOUND_ALL

  @wp.func(inline=True)
  def _thin_pose(geo: ThinGeo, worldid: int, gi: int) -> tuple[wp.vec3, wp.mat33]:
    """Pose `(pos, rot)` of instance `gi` supporting both shared and per-world compact poses."""
    if (geo.bits & wp.static(toggles.GEO_COMPACT)) != 0:
      slot = geo.pose_slot[gi]
      if slot < 0:
        s = -1 - slot
        return geo.shared_pos[s], geo.shared_rot[s]
      return geo.instance_pos[worldid, slot], geo.instance_rot[worldid, slot]
    if (geo.bits & wp.static(toggles.GEO_SHARED)) != 0:
      slot = geo.pose_slot[gi]
      if slot < 0:
        return geo.shared_pos[gi], geo.shared_rot[gi]
    return geo.instance_pos[worldid, gi], geo.instance_rot[worldid, gi]

  cut_plane_fn = cutout.make_cut_away((int(ShapeType.PLANE),), compact=True, live_uv=True, world_uv=True, bound=bound)
  cut_curve_fn = cutout.make_cut_away(
    (int(ShapeType.SPHERE), int(ShapeType.CAPSULE)), compact=True, live_uv=True, world_uv=True, bound=bound
  )
  cut_ellipsoid_fn = cutout.make_cut_away((int(ShapeType.ELLIPSOID),), compact=True, live_uv=True, world_uv=True, bound=bound)
  cut_cylinder_fn = cutout.make_cut_away((int(ShapeType.CYLINDER),), compact=True, live_uv=True, world_uv=True, bound=bound)
  triangle_hit = rt_trace.make_triangle_hit(has_mesh=True, has_box=True, compact=True, bound=bound)
  refine_box = rt_trace.make_refine_box(compact=True, bound=bound)

  @wp.func(inline=True)
  def _cut_plane(
    geo: ThinGeo, worldid: int, gi: int, normal: wp.vec3, dist: float, point: wp.vec3, direction: wp.vec3
  ) -> bool:
    hit = no_hit(dist)
    hit.instance_id = gi
    hit.normal = normal
    return cut_plane_fn(geo, worldid, hit, point, direction)

  @wp.func(inline=True)
  def _cut_curve(
    geo: ThinGeo, worldid: int, gi: int, normal: wp.vec3, dist: float, point: wp.vec3, direction: wp.vec3
  ) -> bool:
    hit = no_hit(dist)
    hit.instance_id = gi
    hit.normal = normal
    return cut_curve_fn(geo, worldid, hit, point, direction)

  @wp.func(inline=True)
  def _cut_ellipsoid(
    geo: ThinGeo, worldid: int, gi: int, normal: wp.vec3, dist: float, point: wp.vec3, direction: wp.vec3
  ) -> bool:
    hit = no_hit(dist)
    hit.instance_id = gi
    hit.normal = normal
    return cut_ellipsoid_fn(geo, worldid, hit, point, direction)

  @wp.func(inline=True)
  def _cut_cylinder(
    geo: ThinGeo, worldid: int, gi: int, normal: wp.vec3, dist: float, point: wp.vec3, direction: wp.vec3
  ) -> bool:
    hit = no_hit(dist)
    hit.instance_id = gi
    hit.normal = normal
    return cut_cylinder_fn(geo, worldid, hit, point, direction)

  @wp.func(inline=True)
  def _thin_plane_hit(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    gi: int,
    origin: wp.vec3,
    direction: wp.vec3,
    allow_cull: bool,
    first_hit: bool,
  ) -> tuple[float, wp.vec3]:
    """Runtime `THIN_WORLD_OPTICS`-aware analytic plane intersection."""
    d = float(-1.0)
    n = wp.vec3(0.0)
    rgba, _ = instance_rgba(geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, gi)
    show = rgba[3] != 0.0
    if (geo.bits & wp.static(toggles.GEO_VISIBLE)) != 0:
      show = show and instance_visible(geo.visible_slot, geo.instance_visible, worldid, gi)
    if show:
      pos, mat = _thin_pose(geo, worldid, gi)
      d, n = ray_plane(pos, mat, batched(geo.instance_size, worldid, gi), origin, direction)
      cull = allow_cull and (trace_flags & wp.static(THIN_CULL)) != 0
      if cull and (trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        bits = (
          world_twosided(geo, worldid, gi)
          if (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
          else geo.instance_twosided[gi]
        )
        cull = (bits & wp.static(TWO_SIDED)) == 0
      alpha = (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
      if alpha and first_hit and cull and d >= 0.0 and wp.dot(direction, n) > 0.0:
        cull = not cutout.cut_out(geo, worldid, gi)
      d = culled(direction, cull, d, n)
      if alpha and d >= 0.0:
        if _cut_plane(geo, worldid, gi, n, d, origin + direction * d, direction):
          d = -1.0
    return d, n

  @wp.func(inline=True)
  def _thin_planes_closest(
    geo: ThinGeo,
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    hit: Hit,
    allow_cull: bool,
  ) -> Hit:
    best = hit
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      d, n = _thin_plane_hit(geo, trace_flags, worldid, gi, origin, direction, allow_cull, False)
      cand = no_hit(d)
      cand.instance_id = gi
      cand.normal = n
      closer(best, cand)
    return best

  @wp.func(inline=True)
  def _thin_planes_any(
    geo: ThinGeo, trace_flags: int, worldid: int, origin: wp.vec3, direction: wp.vec3, max_dist: float
  ) -> int:
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      d, _n = _thin_plane_hit(geo, trace_flags, worldid, gi, origin, direction, True, True)
      if d >= 0.0 and d < max_dist and casts_shadow(geo, gi):
        return gi
    return -1

  @wp.func(inline=True)
  def _thin_planes_shadow(
    geo: ThinGeo, trace_flags: int, worldid: int, origin: wp.vec3, direction: wp.vec3, max_dist: float
  ) -> wp.vec3:
    t = wp.vec3(1.0)
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      d, _n = _thin_plane_hit(geo, trace_flags, worldid, gi, origin, direction, True, True)
      if d >= 0.0 and d < max_dist and casts_shadow(geo, gi):
        pt = (
          world_transmit(geo, worldid, gi)
          if (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
          else geo.instance_shadow_transmit[gi]
        )
        if wp.max(pt[0], wp.max(pt[1], pt[2])) <= 0.0:
          return wp.vec3(0.0)
        t = wp.cw_mul(t, pt)
    return t

  @wp.func(inline=True)
  def _thin_leave_hit(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    gi: int,
    origin: wp.vec3,
    direction: wp.vec3,
    hit: Hit,
  ) -> Hit:
    """Runtime `THIN_WORLD_OPTICS`-aware analytic solid-glass exit face query."""
    gtype = geo.instance_type[gi]
    if gtype != int(ShapeType.SPHERE) and gtype != int(ShapeType.BOX) and gtype != int(ShapeType.CAPSULE):
      return hit
    if (trace_flags & wp.static(THIN_CULL)) != 0:
      if (trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        bits = (
          world_twosided(geo, worldid, gi)
          if (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
          else geo.instance_twosided[gi]
        )
        if (bits & wp.static(TWO_SIDED)) == 0:
          return hit
      else:
        return hit
    pos, rot = _thin_pose(geo, worldid, gi)
    size = batched(geo.instance_size, worldid, gi)
    d = float(-1.0)
    n = wp.vec3(0.0)
    if gtype == int(ShapeType.SPHERE):
      d, n = ray_sphere(pos, size[0] * size[0], origin, direction)
    elif gtype == int(ShapeType.BOX):
      d, n = rt_trace._box_exit(pos, rot, size, origin, direction)
    else:
      d, n = ray_capsule(pos, rot, size, origin, direction)
    tol = wp.static(RAY_TOL_REL) * wp.max(hit.dist, 1.0)
    tie = wp.abs(d - hit.dist) <= tol and (hit.instance_id < 0 or gi > hit.instance_id)
    if d >= 0.0 and (d < hit.dist - tol or tie):
      hit.instance_id = gi
      hit.dist = d
      hit.normal = n
      hit.bary_u = 0.0
      hit.bary_v = 0.0
      hit.face_id = -1
      hit.mesh_id = -1
    return hit

  @wp.func(inline=True)
  def _trace_closest(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    allow_cull: bool,
  ) -> Hit:
    """Runtime-gated closest-hit query across planes, shared IAS, and per-world cell."""
    cull = allow_cull and (trace_flags & wp.static(THIN_CULL)) != 0
    anyhit = (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
    shared_anyhit = anyhit or (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0
    cull_flag = wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0)
    rflags = wp.uint32(cull_flag | wp.where(anyhit, 0, wp.static(rt_trace.RAY_FLAG_DISABLE_ANYHIT)))
    sflags = wp.uint32(cull_flag | wp.where(shared_anyhit, 0, wp.static(rt_trace.RAY_FLAG_DISABLE_ANYHIT)))
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    mask = wp.uint32(
      wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    )

    plane = no_hit(max_dist)
    bound_d = max_dist
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      plane = _thin_planes_closest(geo, trace_flags, worldid, origin, direction, plane, allow_cull)
      if plane.instance_id >= 0:
        bound_d = wp.min(max_dist, rt_trace.tie_cutoff(plane.dist))

    hit = no_hit(max_dist)
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, bound_d):
        s = native.optix_trace_closest(
          geo.rt_shared, origin, direction, 0.0, bound_d, sflags, mask, worldid + wp.static(rt_trace.SHARED_RAY)
        )
        if s.instance >= 0:
          hit = triangle_hit(geo, worldid, s, hit)
          bound_d = wp.min(bound_d, rt_trace.tie_cutoff(hit.dist))

    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, bound_d)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + span[0] * direction)
        r = native.optix_trace_closest(geo.rt_handle, start, direction, 0.0, (span[1] - span[0]) * scale, rflags, mask, worldid)
        if r.instance >= 0:
          r.t = span[0] + r.t / scale
          cell = triangle_hit(geo, worldid, r, no_hit(max_dist))
          if (trace_flags & wp.static(THIN_BOX)) != 0:
            cell = refine_box(geo, worldid, origin, direction, r.primitive // 2, cell)
          hit = _thin_merge_hit(hit, cell)

    if (trace_flags & wp.static(THIN_PLANES)) != 0 and plane.instance_id >= 0:
      hit = _thin_merge_hit(hit, plane)
    return hit

  @wp.func(inline=True)
  def _trace_any(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> bool:
    """Runtime-gated occlusion query (planes, shared IAS, world cell)."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    anyhit = (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
    shared_world = (
      anyhit or (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 or (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
    )
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      if _thin_planes_any(geo, trace_flags, worldid, origin, direction, max_dist) != -1:
        return True
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        if shared_world:
          if native.optix_trace_any_world(
            geo.rt_shared, origin, direction, 0.0, max_dist, mask, worldid + wp.static(rt_trace.SHARED_RAY)
          ):
            return True
        else:
          if native.optix_trace_any(geo.rt_shared, origin, direction, 0.0, max_dist, mask):
            return True
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + span[0] * direction)
        tmax = (span[1] - span[0]) * scale
        if anyhit:
          return native.optix_trace_any_world(geo.rt_handle, start, direction, 0.0, tmax, mask, worldid)
        return native.optix_trace_any(geo.rt_handle, start, direction, 0.0, tmax, mask)
    return False

  @wp.func(inline=True)
  def _trace_shadow(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> wp.vec3:
    """Runtime-gated shadow transmittance query through translucent casters."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    cull_flag = wp.uint32(wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0))
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    t = wp.vec3(1.0)
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _thin_planes_shadow(geo, trace_flags, worldid, origin, direction, max_dist)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return t
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        t = native.optix_trace_shadow(
          geo.rt_shared, origin, direction, 0.0, max_dist, cull_flag, mask, worldid + wp.static(rt_trace.SHARED_RAY), t
        )
        if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
          return t
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + span[0] * direction)
        t = native.optix_trace_shadow(
          geo.rt_handle, start, direction, 0.0, (span[1] - span[0]) * scale, cull_flag, mask, worldid, t
        )
    return t

  @wp.func(inline=True)
  def _trace_any_t(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> tuple[bool, float]:
    """Runtime-gated occlusion query returning `(occluded, world_t_block)` (`-1.0` on miss)."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    anyhit = (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
    shared_world = (
      anyhit or (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 or (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
    )
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      if _thin_planes_any(geo, trace_flags, worldid, origin, direction, max_dist) != -1:
        return True, -1.0
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        sw = worldid + wp.static(rt_trace.SHARED_RAY)
        if shared_world:
          th = native.optix_trace_any_world_t(geo.rt_shared, origin, direction, 0.0, max_dist, mask, sw)
        else:
          th = native.optix_trace_any_t(geo.rt_shared, origin, direction, 0.0, max_dist, mask, sw)
        if th >= 0.0:
          return True, th
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + span[0] * direction)
        tmax = (span[1] - span[0]) * scale
        if anyhit:
          th = native.optix_trace_any_world_t(geo.rt_handle, start, direction, 0.0, tmax, mask, worldid)
        else:
          th = native.optix_trace_any_t(geo.rt_handle, start, direction, 0.0, tmax, mask, worldid)
        if th >= 0.0:
          return True, span[0] + th / wp.max(scale, 1.0e-12)
    return False, -1.0

  @wp.func(inline=True)
  def _trace_shadow_t(
    # Model:
    geo: ThinGeo,
    # In:
    trace_flags: int,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> tuple[wp.vec3, float]:
    """Runtime-gated translucent shadow query returning `(transmittance, world_t_block)`."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    cull_flag = wp.uint32(wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0))
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    t = wp.vec3(1.0)
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _thin_planes_shadow(geo, trace_flags, worldid, origin, direction, max_dist)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return t, -1.0
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        res = intrinsics.optix_trace_shadow_t(
          geo.rt_shared, origin, direction, 0.0, max_dist, cull_flag, mask, worldid + wp.static(rt_trace.SHARED_RAY), t
        )
        t = wp.vec3(res[0], res[1], res[2])
        if res[3] >= 0.0:
          return wp.vec3(0.0), res[3]
        if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
          return t, -1.0
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + span[0] * direction)
        res = intrinsics.optix_trace_shadow_t(
          geo.rt_handle, start, direction, 0.0, (span[1] - span[0]) * scale, cull_flag, mask, worldid, t
        )
        t = wp.vec3(res[0], res[1], res[2])
        if res[3] >= 0.0:
          return wp.vec3(0.0), span[0] + res[3] / wp.max(scale, 1.0e-12)
    return t, -1.0

  # --- 3 primary raygen programs (all in the ONE fixed thin module) ---
  pinhole_ray, _pc = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, _dc = primary.make_camera_rays(primary.DISTORTION)
  bundle_ray, _bc = primary.make_camera_rays(primary.BUNDLE)

  def _define_primary(name: str, ray_fn) -> None:
    @_thin_program(module, name)
    def raygen_primary(p: ThinLaunchParams):
      """Primary visibility raygen: traces 1 ray per sample slot and writes 16 B `VisBuffer`."""
      slot = int(p.offset + wp.int64(native.optix_launch_index()))
      n_aa = p.spp
      spp2 = n_aa * n_aa
      total = p.chunk_worlds * p.chunk_nray * spp2
      if slot >= total:
        return
      pix_idx = slot // spp2
      sub = slot - pix_idx * spp2
      w_local = pix_idx // p.chunk_nray
      local_ray = pix_idx - w_local * p.chunk_nray
      unit = p.world_offset + w_local
      rayid = p.ray_offset + local_ray
      worldid, rayid = camera.launch_ids(p.cams, p.nworld, unit, rayid)
      if worldid < 0:
        encode_vis_hit(p.vis, slot, no_hit(0.0))
        return
      pix = _thin_pixel(p.cams, worldid, rayid)
      if pix.camid == -1:
        encode_vis_hit(p.vis, slot, no_hit(0.0))
        return
      if pix.lens.rolling_shutter > 0.0 and p.prev_count_ptr != wp.uint64(0):
        nw = p.cams.camera_pos.shape[0]
        nc = p.cams.camera_pos.shape[1]
        prev_cnt = wp.array(ptr=p.prev_count_ptr, dtype=int, shape=(nw, nc))
        if prev_cnt[worldid, pix.camid] > 0:
          prev_cam = wp.array(ptr=p.prev_camera_ptr, dtype=PrevCamera, shape=(nw, nc))[worldid, pix.camid]
          pix = camera.rolling_shutter_pixel(pix, prev_cam.pos, prev_cam.rot, True)
      if p.jitter_ptr != wp.uint64(0) and (pix.lens.wants & wp.static(kernel_structs.WANT_RGB)) != 0:
        pix.jitter = wp.array(ptr=p.jitter_ptr, dtype=wp.vec2, shape=(p.cams.camera_pos.shape[0],))[worldid]
      pix.lens_key = wp.uint32(wp.array(ptr=p.seed_ptr, dtype=wp.int32, shape=(1,))[0])
      centred = n_aa > 1 and (p.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0
      if sub == 0 and (n_aa == 1 or centred):
        origin, direction, max_dist, _axis = ray_fn(p.cams, pix, 1, 0, 0)
      else:
        origin, direction, max_dist, _axis = ray_fn(p.cams, pix, n_aa, sub % n_aa, sub // n_aa)
      hit = _trace_closest(p.geo, p.trace_flags, worldid, origin, direction, max_dist, True)
      encode_vis_hit(p.vis, slot, hit)

  _define_primary(THIN_PRIMARY, pinhole_ray)
  _define_primary(THIN_PRIMARY_DISTORTION, dist_ray)
  _define_primary(THIN_PRIMARY_BUNDLE, bundle_ray)

  # --- Stage 3B/3C/GI/Area batched closest-hit raygen ---
  @_thin_program(module, THIN_CLOSEST_BATCH)
  def raygen_closest_batch(p: ThinLaunchParams):
    """Traces one batched closest-hit ray (`ClosestBatch`) into `ClosestBatch.vis`."""
    i = int(p.offset + wp.int64(native.optix_launch_index()))
    n = wp.min(p.closest_batch.count[0], p.closest_batch.capacity)
    if i >= n:
      return
    r0 = p.closest_batch.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      encode_vis_hit(p.closest_batch.vis, i, no_hit(0.0))
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    direction = p.closest_batch.direction[i]
    meta = p.closest_batch.meta[i]
    wf = meta[0]
    worldid = wf & wp.static(WORLD_MASK)
    flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
    allow_cull = (flags & wp.static(CL_FLAG_UNCULLED)) == 0
    hit = _trace_closest(p.geo, p.trace_flags, worldid, origin, direction, max_dist, allow_cull)
    inside = meta[1]
    if inside >= 0 and (p.trace_flags & wp.static(THIN_LEAVE_GLASS)) != 0:
      hit = _thin_leave_hit(p.geo, p.trace_flags, worldid, inside, origin, direction, hit)
    encode_vis_hit(p.closest_batch.vis, i, hit)

  @wp.func(inline=True)
  def _thin_planes_shadow_linked(
    geo: ThinGeo,
    trace_flags: int,
    light_extras_ptr: wp.uint64,
    light_idx: int,
    allow_translucent: bool,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> wp.vec3:
    t = wp.vec3(1.0)
    link_on = (trace_flags & wp.static(THIN_LIGHT_LINKING)) != 0 and light_extras_ptr != wp.uint64(0) and light_idx >= 0
    for k in range(geo.plane_ids.shape[0]):
      gi = geo.plane_ids[k]
      if link_on:
        extras = wp.array(ptr=light_extras_ptr, dtype=LightExtras, shape=(1,))[0]
        if not bvh_lib.shadow_linked(extras, light_idx, gi):
          continue
      d, _n = _thin_plane_hit(geo, trace_flags, worldid, gi, origin, direction, True, True)
      if d >= 0.0 and d < max_dist and casts_shadow(geo, gi):
        if allow_translucent:
          pt = (
            world_transmit(geo, worldid, gi)
            if (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
            else geo.instance_shadow_transmit[gi]
          )
          if wp.max(pt[0], wp.max(pt[1], pt[2])) <= 0.0:
            return wp.vec3(0.0)
          t = wp.cw_mul(t, pt)
        else:
          return wp.vec3(0.0)
    return t

  @wp.func(inline=True)
  def _trace_shadow_linked(
    geo: ThinGeo,
    trace_flags: int,
    light_extras_ptr: wp.uint64,
    light_idx: int,
    allow_translucent: bool,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> tuple[wp.vec3, float]:
    """Single-pass hardware OptiX any-hit `shadowLink` shadow query returning `(vis, t_block)`."""
    cull = (trace_flags & wp.static(THIN_CULL)) != 0
    cull_flag = wp.uint32(wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0))
    vis_bits = wp.where((trace_flags & wp.static(THIN_BAKE_MASK)) != 0, wp.static(rt_trace.BAKE_RAY_MASK), 255)
    base_mask = wp.where(cull, vis_bits | wp.static(rt_trace.RAY_MASK_CULL), vis_bits & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    t = wp.vec3(1.0)
    if (trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _thin_planes_shadow_linked(
        geo, trace_flags, light_extras_ptr, light_idx, allow_translucent, worldid, origin, direction, max_dist
      )
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return t, -1.0
    if (trace_flags & wp.static(THIN_SHARED)) != 0:
      if rt_trace.shared_span(geo.rt_cell, origin, direction, max_dist):
        res = intrinsics.optix_trace_shadow_linked_t(
          geo.rt_shared,
          origin,
          direction,
          0.0,
          max_dist,
          cull_flag,
          mask,
          worldid + wp.static(rt_trace.SHARED_RAY),
          t,
          light_idx,
          allow_translucent,
        )
        t = wp.vec3(res[0], res[1], res[2])
        if res[3] >= 0.0:
          return wp.vec3(0.0), res[3]
        if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
          return t, -1.0
    if (trace_flags & wp.static(THIN_WORLD)) != 0:
      span = rt_trace.clip_to_cell(geo.rt_cell, worldid, origin, direction, max_dist)
      if span[0] <= span[1]:
        scale = rt_trace.world_scale(geo.rt_cell, worldid)
        start = rt_trace.to_cell(geo.rt_cell, worldid, origin + span[0] * direction)
        res = intrinsics.optix_trace_shadow_linked_t(
          geo.rt_handle,
          start,
          direction,
          0.0,
          (span[1] - span[0]) * scale,
          cull_flag,
          mask,
          worldid,
          t,
          light_idx,
          allow_translucent,
        )
        t = wp.vec3(res[0], res[1], res[2])
        if res[3] >= 0.0:
          return wp.vec3(0.0), span[0] + res[3] / wp.max(scale, 1.0e-12)
    return t, -1.0

  @wp.func(inline=True)
  def _shadow_eval_vis(
    geo: ThinGeo,
    trace_flags: int,
    light_extras_ptr: wp.uint64,
    light_idx: int,
    worldid: int,
    flags: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> wp.vec3:
    """Evaluates occlusion or translucent transmittance for one batched shadow ray."""
    allow_trans = (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0
    if (trace_flags & wp.static(THIN_LIGHT_LINKING)) != 0 and light_idx >= 0:
      t, _tb = _trace_shadow_linked(
        geo, trace_flags, light_extras_ptr, light_idx, allow_trans, worldid, origin, direction, max_dist
      )
      if allow_trans and (flags & wp.static(SH_FLAG_TINTED)) == 0:
        return wp.vec3(t[0])
      return t
    vis = wp.vec3(0.0)
    if allow_trans:
      t = _trace_shadow(geo, trace_flags, worldid, origin, direction, max_dist)
      if (flags & wp.static(SH_FLAG_TINTED)) != 0:
        vis = t
      else:
        vis = wp.vec3(t[0])
    else:
      if not _trace_any(geo, trace_flags, worldid, origin, direction, max_dist):
        vis = wp.vec3(1.0)
    return vis

  @wp.func(inline=True)
  def _shadow_eval_vis_t(
    geo: ThinGeo,
    trace_flags: int,
    light_extras_ptr: wp.uint64,
    light_idx: int,
    worldid: int,
    flags: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> tuple[wp.vec3, float]:
    """Evaluates visibility and world blocker distance for one penumbra-filtered shadow ray."""
    allow_trans = (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0
    if (trace_flags & wp.static(THIN_LIGHT_LINKING)) != 0 and light_idx >= 0:
      t, tb = _trace_shadow_linked(
        geo, trace_flags, light_extras_ptr, light_idx, allow_trans, worldid, origin, direction, max_dist
      )
      if allow_trans and (flags & wp.static(SH_FLAG_TINTED)) == 0:
        return wp.vec3(t[0]), tb
      return t, tb
    if allow_trans:
      t, tb = _trace_shadow_t(geo, trace_flags, worldid, origin, direction, max_dist)
      vis = t if (flags & wp.static(SH_FLAG_TINTED)) != 0 else wp.vec3(t[0])
      return vis, tb
    occ, tb = _trace_any_t(geo, trace_flags, worldid, origin, direction, max_dist)
    return wp.vec3(0.0) if occ else wp.vec3(1.0), tb

  @wp.func(inline=True)
  def _thin_scatter_soft(
    sq: ThinShadowBatch, idx: int, weight: wp.vec3, vis: wp.vec3, t_blk: float
  ):
    """OptiX-safe atomic scatter into Wavefront penumbra per-pixel accumulators."""
    if idx >= sq.soft_pix_dst.shape[0]:
      return
    pix_dst = sq.soft_pix_dst[idx]
    if pix_dst < 0:
      return
    vis_hi = wp.max(vis[0], wp.max(vis[1], vis[2]))
    bits = wp.uint32(shadow_penumbra.SOFT_BIT_ANY)
    if vis_hi < 0.999:
      bits = bits | wp.uint32(shadow_penumbra.SOFT_BIT_DARK)
    if vis_hi > 0.001:
      bits = bits | wp.uint32(shadow_penumbra.SOFT_BIT_LIT)
    wf_atomic_or_u32(sq.soft_state_bits, pix_dst, bits)
    if vis_hi > 0.0:
      wp.atomic_add(sq.soft_accum, pix_dst, wp.cw_mul(weight, vis))
    if vis_hi < 0.999:
      pp = sq.soft_pen_param[idx]
      c_lum = pp[0]
      if c_lum > 0.0:
        d_lit = pp[1]
        is_dir = d_lit < 0.0
        pen_px, occ_w = shadow_penumbra.penumbra_px(vis, t_blk, is_dir, wp.max(d_lit, 0.0), pp[2], pp[3])
        if occ_w > 0.001:
          pw = c_lum * occ_w
          wf_atomic_add_vec2(sq.soft_pen_acc, pix_dst, wp.vec2(pen_px * pw, pw))

  # --- Stage 3A batched shadow raygen (1 ray/thread, direct-indexed or compacted, 40 B) ---
  @_thin_program(module, THIN_SHADOW_BATCH)
  def raygen_shadow_batch(p: ThinLaunchParams):
    """Traces one 40 B shadow ray (`ShadowBatch`) and scatters visibility into accumulators."""
    i = int(p.offset + wp.int64(native.optix_launch_index()))
    direct = (p.trace_flags & wp.static(THIN_DIRECT_SHADOW)) != 0
    if direct:
      if i >= p.shadow_batch.capacity:
        return
    else:
      n = wp.min(p.shadow_batch.count[0], p.shadow_batch.capacity)
      if i >= n:
        return
    r0 = p.shadow_batch.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    weight = p.shadow_batch.weight[i]
    meta = p.shadow_batch.meta[i]
    wf = meta[0]
    worldid = wf & wp.static(WORLD_MASK)
    flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
    dst = meta[1]
    direction = unpack_unit(wp.cast(meta[2], wp.uint32))
    li = int(-1)
    if (
      (p.trace_flags & wp.static(THIN_LIGHT_LINKING)) != 0
      and p.shadow_light_idx_ptr != wp.uint64(0)
      and i < p.shadow_light_idx_len
    ):
      li = wp.array(ptr=p.shadow_light_idx_ptr, dtype=wp.int32, shape=(p.shadow_light_idx_len,))[i]
    if (flags & wp.static(SH_FLAG_SOFT)) != 0:
      vis, t_blk = _shadow_eval_vis_t(
        p.geo, p.trace_flags, p.light_extras_ptr, li, worldid, flags, origin, direction, max_dist
      )
      _thin_scatter_soft(p.shadow_batch, i, weight, vis, t_blk)
    else:
      vis = _shadow_eval_vis(
        p.geo, p.trace_flags, p.light_extras_ptr, li, worldid, flags, origin, direction, max_dist
      )
    if vis[0] == 0.0 and vis[1] == 0.0 and vis[2] == 0.0:
      return
    contrib = wp.cw_mul(weight, vis)
    if direct:
      p.shadow_batch.accum_hdr[dst] = p.shadow_batch.accum_hdr[dst] + contrib
      if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
        p.shadow_batch.accum_direct[dst] = p.shadow_batch.accum_direct[dst] + contrib
      return
    if (flags & wp.static(SH_FLAG_BUDGET)) != 0:
      wp.atomic_add(p.shadow_batch.budget_vis, dst, contrib)
      return
    if (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
      wp.atomic_add(p.shadow_batch.shadow_aov, dst, (contrib[0] + contrib[1] + contrib[2]) * wp.static(1.0 / 3.0))
      return
    wp.atomic_add(p.shadow_batch.accum_hdr, dst, contrib)
    if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
      wp.atomic_add(p.shadow_batch.accum_direct, dst, contrib)
    if (flags & wp.static(SH_FLAG_INDIRECT)) != 0:
      wp.atomic_add(p.shadow_batch.accum_indirect, dst, contrib)

  # --- Fixed miss and closest-hit programs ---
  @_thin_program(module, "__miss__render")
  def miss(_p: ThinLaunchParams):
    """Clears occlusion hit flag on miss."""
    native.optix_payload_type_both()
    native.optix_miss()

  @_thin_program(module, "__closesthit__triangle")
  def closesthit_triangle(p: ThinLaunchParams):
    """Triangle closest hit: barycentrics and packed world face normal."""
    native.optix_payload_type_camera()
    normal = wp.uint32(0)
    if (p.trace_flags & wp.static(THIN_MESH)) != 0:
      worldid, gi = hits.instance_of(native.optix_payload_world(), native.optix_instance_id())
      box = False
      if gi < wp.static(rt_trace.FLEX_INSTANCE):
        box = p.geo.instance_type[gi] == int(ShapeType.BOX)
      if not box:
        n = _thin_triangle_normal(p.geo, p.face_normal, worldid, gi, native.optix_primitive_index())
        normal = pack_unit(native.optix_object_to_world_normal(n))
    native.optix_closesthit_triangle(normal, native.optix_instance_id())

  @_thin_program(module, "__closesthit__custom")
  def closesthit_custom(_p: ThinLaunchParams):
    """Custom-primitive closest hit: forwards intersection attributes."""
    native.optix_payload_type_camera()
    native.optix_closesthit_custom()

  # --- Shared triangle any-hit helper (inlined directly into camera + shadow programs) ---
  cut_triangle = cutout.make_cut_triangle(has_mesh=True, has_box=True, live_uv=True, bound=bound)

  @wp.func(inline=True)
  def _anyhit_triangle_hidden(
    geo: ThinGeo,
    face_normal: wp.array1d[wp.uint32],
    trace_flags: int,
  ) -> tuple[bool, int, int]:
    world = native.optix_payload_world()
    worldid, gi = hits.instance_of(world, native.optix_instance_id())
    if gi >= wp.static(rt_trace.FLEX_INSTANCE):
      return False, worldid, gi
    hidden = False
    if (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
      hidden = world >= wp.static(rt_trace.SHARED_RAY) and not instance_visible(
        geo.visible_slot, geo.instance_visible, worldid, gi
      )
    if not hidden and (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
      tmax = native.optix_ray_tmax()
      world_dist = tmax / rt_trace.world_scale(geo.rt_cell, worldid) if world < wp.static(rt_trace.SHARED_RAY) else tmax
      handled = False
      if (trace_flags & wp.static(THIN_WORLD_UV)) != 0:
        point = native.optix_world_ray_origin() + native.optix_world_ray_direction() * tmax
        if world < wp.static(rt_trace.SHARED_RAY):
          point = rt_trace.from_cell(geo.rt_cell, worldid, point)
        face = native.optix_primitive_index()
        if geo.instance_type[gi] == int(ShapeType.BOX):
          normal = rt_trace.cube_face_normal(face // 2)
        else:
          normal = _thin_triangle_normal(geo, face_normal, worldid, gi, face)
        normal = native.optix_object_to_world_normal(normal)
        handled, hidden = cutout.world_cutout(geo, worldid, gi, point, normal, world_dist)
      if not handled:
        bary = native.optix_triangle_barycentrics()
        o = native.optix_object_ray_origin()
        d = native.optix_object_ray_direction()
        hidden = cut_triangle(geo, worldid, gi, native.optix_primitive_index(), bary, o, d, tmax, world_dist)
    return hidden, worldid, gi

  @wp.func(inline=True)
  def _thin_shadow_unlinked(p: ThinLaunchParams, gi: int) -> bool:
    """True when `gi` does NOT cast shadows for the current linked shadow ray (`p0 >> 16`)."""
    if (p.trace_flags & wp.static(THIN_LIGHT_LINKING)) == 0 or p.light_extras_ptr == wp.uint64(0):
      return False
    if gi >= wp.static(rt_trace.FLEX_INSTANCE):
      return False
    sh_li = intrinsics.optix_payload_shadow_light()
    if sh_li < 0:
      return False
    extras = wp.array(ptr=p.light_extras_ptr, dtype=LightExtras, shape=(1,))[0]
    return not bvh_lib.shadow_linked(extras, sh_li, gi)

  @wp.func(inline=True)
  def _shadow_attenuate_hit(geo: ThinGeo, trace_flags: int, worldid: int, gi: int) -> bool:
    """Attenuate shadow payload when `gi` is a translucent caster; returns True if attenuated."""
    if not intrinsics.optix_payload_shadow_translucent():
      return False
    t = (
      world_transmit(geo, worldid, gi)
      if (trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
      else geo.instance_shadow_transmit[gi]
    )
    if wp.max(t[0], wp.max(t[1], t[2])) > 0.0:
      native.optix_shadow_attenuate(gi, t)
      return True
    return False

  @_thin_program(module, "__anyhit__triangle")
  def anyhit_triangle(p: ThinLaunchParams):
    native.optix_payload_type_camera()
    hidden, _w, _gi = _anyhit_triangle_hidden(p.geo, p.face_normal, p.trace_flags)
    if hidden:
      native.optix_ignore_intersection()

  @_thin_program(module, "__anyhit__triangle_shadow")
  def anyhit_triangle_shadow(p: ThinLaunchParams):
    native.optix_payload_type_shadow()
    hidden, worldid, gi = _anyhit_triangle_hidden(p.geo, p.face_normal, p.trace_flags)
    if hidden or _thin_shadow_unlinked(p, gi):
      native.optix_ignore_intersection()
    elif gi < wp.static(rt_trace.FLEX_INSTANCE) and _shadow_attenuate_hit(p.geo, p.trace_flags, worldid, gi):
      native.optix_ignore_intersection()

  # --- Shared curve helpers (inlined directly into 2 closest-hits + 4 any-hits) ---
  @wp.func(inline=True)
  def _thin_curve_hit(
    geo: ThinGeo, indices: wp.array1d[int], is_shared: bool
  ) -> tuple[float, wp.vec3, int]:
    index = native.optix_primitive_index()
    if is_shared:
      gi = indices[index]
      pos, rot = _thin_pose(geo, 0, gi)
      size = batched(geo.instance_size, 0, gi)
    else:
      worldid, gi = hits.world_instance(index, indices)
      p0, rot = _thin_pose(geo, worldid, gi)
      pos = rt_trace.to_cell(geo.rt_cell, worldid, p0)
      size = batched(geo.instance_size, worldid, gi) * rt_trace.world_scale(geo.rt_cell, worldid)
    d, n = hits._curve_hit_at(
      geo, gi, pos, rot, size, native.optix_world_ray_origin(), native.optix_world_ray_direction(), native.optix_ray_tmax()
    )
    return d, n, gi

  @wp.func(inline=True)
  def _anyhit_curve_hidden(
    geo: ThinGeo,
    indices: wp.array1d[int],
    trace_flags: int,
    is_shared: bool,
  ) -> tuple[bool, int, int]:
    index = native.optix_primitive_index()
    if is_shared:
      worldid = native.optix_payload_world() - wp.static(rt_trace.SHARED_RAY)
      gi = indices[index]
    else:
      worldid, gi = hits.world_instance(index, indices)
    hidden = False
    if is_shared and (trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
      hidden = not instance_visible(geo.visible_slot, geo.instance_visible, worldid, gi)
    if not hidden and (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
      if cutout.cut_out(geo, worldid, gi):
        d, n, _gi = _thin_curve_hit(geo, indices, is_shared)
        direction = native.optix_world_ray_direction()
        point = native.optix_world_ray_origin() + direction * d
        d_scene = d
        if not is_shared:
          point = rt_trace.from_cell(geo.rt_cell, worldid, point)
          d_scene = d / rt_trace.world_scale(geo.rt_cell, worldid)
        hidden = _cut_curve(geo, worldid, gi, n, d_scene, point, direction)
    return hidden, worldid, gi

  @_thin_program(module, "__closesthit__curve")
  def closesthit_curve(p: ThinLaunchParams):
    native.optix_payload_type_camera()
    d, n, gi = _thin_curve_hit(p.geo, p.curve_instance, False)
    native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

  @_thin_program(module, "__closesthit__curve_shared")
  def closesthit_curve_shared(p: ThinLaunchParams):
    native.optix_payload_type_camera()
    d, n, gi = _thin_curve_hit(p.geo, p.shared_curve_instance, True)
    native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

  @_thin_program(module, "__anyhit__curve")
  def anyhit_curve(p: ThinLaunchParams):
    native.optix_payload_type_camera()
    hidden, _w, _gi = _anyhit_curve_hidden(p.geo, p.curve_instance, p.trace_flags, False)
    if hidden:
      native.optix_ignore_intersection()

  @_thin_program(module, "__anyhit__curve_shadow")
  def anyhit_curve_shadow(p: ThinLaunchParams):
    native.optix_payload_type_shadow()
    hidden, worldid, gi = _anyhit_curve_hidden(p.geo, p.curve_instance, p.trace_flags, False)
    if hidden or _thin_shadow_unlinked(p, gi) or _shadow_attenuate_hit(p.geo, p.trace_flags, worldid, gi):
      native.optix_ignore_intersection()

  @_thin_program(module, "__anyhit__curve_shared")
  def anyhit_curve_shared(p: ThinLaunchParams):
    native.optix_payload_type_camera()
    hidden, _w, _gi = _anyhit_curve_hidden(p.geo, p.shared_curve_instance, p.trace_flags, True)
    if hidden:
      native.optix_ignore_intersection()

  @_thin_program(module, "__anyhit__curve_shared_shadow")
  def anyhit_curve_shared_shadow(p: ThinLaunchParams):
    native.optix_payload_type_shadow()
    hidden, worldid, gi = _anyhit_curve_hidden(p.geo, p.shared_curve_instance, p.trace_flags, True)
    if hidden or _thin_shadow_unlinked(p, gi) or _shadow_attenuate_hit(p.geo, p.trace_flags, worldid, gi):
      native.optix_ignore_intersection()

  # --- Shared custom-primitive intersection helper (inlined directly, zero global struct copy) ---
  @wp.func(inline=True)
  def _thin_prim_hit(
    geo: ThinGeo, worldid: int, gi: int, pnt: wp.vec3, vec: wp.vec3, is_ellipsoid: bool, is_shared: bool
  ) -> tuple[float, wp.vec3]:
    pos, rot = _thin_pose(geo, worldid, gi)
    size = batched(geo.instance_size, worldid, gi)
    scale = float(1.0)
    if not is_shared:
      scale = rt_trace.world_scale(geo.rt_cell, worldid)
      pnt = (pnt - rt_trace.to_cell(geo.rt_cell, worldid, pos)) / scale
      pos = wp.vec3(0.0)
    if is_ellipsoid:
      d, n = ray_ellipsoid(pos, rot, size, pnt, vec)
    else:
      d, n = ray_cylinder(pos, rot, size, pnt, vec)
    if d >= 0.0:
      d = d * scale
    return d, n

  def _define_custom(gtype: int, shared: bool, shadow: bool) -> None:  # noqa: C901
    name = intersection_name(gtype, shared=shared, shadow=shadow)
    ell = gtype == int(ShapeType.ELLIPSOID)
    cut_fn = _cut_ellipsoid if ell else _cut_cylinder

    @_thin_program(module, name)
    def intersect_custom(p: ThinLaunchParams):  # noqa: C901
      if wp.static(shadow):
        native.optix_payload_type_shadow()
      else:
        native.optix_payload_type_camera()
      table = p.shared_prim_code if wp.static(shared) else p.prim_code
      index = native.optix_primitive_index()
      worldid = index // table.shape[1]
      code = table[worldid, index - worldid * table.shape[1]]
      if code < 0:
        return
      gi = code
      ray_world = worldid
      if wp.static(shared):
        ray_world = native.optix_payload_world() - wp.static(rt_trace.SHARED_RAY)
        if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
          if not instance_visible(p.geo.visible_slot, p.geo.instance_visible, ray_world, gi):
            return
      pnt = native.optix_world_ray_origin()
      vec = native.optix_world_ray_direction()
      d, n = _thin_prim_hit(p.geo, worldid, gi, pnt, vec, wp.static(ell), wp.static(shared))
      if d < 0.0:
        return
      tested = False
      if (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
        tested = cutout.cut_out(p.geo, ray_world, gi)
      cull = (int(native.optix_ray_mask()) & wp.static(rt_trace.RAY_MASK_CULL)) != 0
      if cull and (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        bits = (
          world_twosided(p.geo, ray_world, gi)
          if (p.trace_flags & wp.static(THIN_WORLD_OPTICS)) != 0
          else p.geo.instance_twosided[gi]
        )
        cull = (bits & wp.static(TWO_SIDED)) == 0
      if tested:
        cull = cull and not native.optix_first_hit_ray()
        scale = float(1.0) if wp.static(shared) else rt_trace.world_scale(p.geo.rt_cell, worldid)
        found_d = float(-1.0)
        for _crossing in range(2):
          if d < 0.0:
            break
          if culled(vec, cull, d, n) < 0.0:
            break
          point = pnt + vec * d
          d_scene = d
          if not wp.static(shared):
            point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
            d_scene = d / scale
          if not cut_fn(p.geo, ray_world, gi, n, d_scene, point, vec):
            found_d = d
            break
          skip = d + ray_offset(point, offset_floor(p.geo, gi)) * scale
          d, n = _thin_prim_hit(p.geo, worldid, gi, pnt + vec * skip, vec, wp.static(ell), wp.static(shared))
          d = wp.where(d >= 0.0, d + skip, -1.0)
        d = found_d
      else:
        d = culled(vec, cull, d, n)
      if d < 0.0:
        return
      if wp.static(shadow):
        if _thin_shadow_unlinked(p, gi) or _shadow_attenuate_hit(p.geo, p.trace_flags, ray_world, gi):
          return
      native.optix_report_intersection(d, n, gi)

  for gtype in rt_trace.CUSTOM_TYPES:
    for shared in (False, True):
      for shadow in (False, True):
        _define_custom(gtype, shared, shadow)

  wp.set_module_options(
    {
      "enable_backward": False,
      "default_grid_stride": False,
      "fast_math": True,
      "max_unroll": kernel_structs.MAX_UNROLL,
      "extra_build_options": intrinsics.build_options(),
    },
    module,
  )
  return module
