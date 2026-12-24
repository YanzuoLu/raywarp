"""Shared structs, constants, visibility encoding, warp-aggregated queues, and direct-light
helpers for the split Wavefront Stage 2-4 Warp shading modules.

Keeping shared structs and device helpers in this module lets `wf_primary.py`, `wf_secondary.py`,
`wf_finalize.py`, and `wf_gi.py` compile independently into small on-demand Warp modules instead
of one monolithic CUDA translation unit.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import Final, NamedTuple, cast

import warp as wp

from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp._base.types import MEDIUM_IOR, ROW_MEDIUM, RayVisibility, ShapeType, TexRole
from raywarp.core.kernels import first_hit, layer, lighting, reflections
from raywarp.core.kernels.abi import structs, toggles
from raywarp.core.kernels.abi.features import LIGHT_FORM_GENERAL, PLANES_SOME, RUNTIME_LIGHTS, Features
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_EMISSION,
  OUT_METALLIC,
  OUT_ROUGHNESS,
  OUT_SPLIT,
  put1,
  put3,
)
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  UNBOUNDED_SHADOW_DIST,
  GeometryFields,
  Hit,
  OptixFields,
  instance_pose,
  no_hit,
  optix_geometry_type,
  world_entry,
  world_hit,
)
from raywarp.core.kernels.abi.structs import Cameras, OutputArrays, ParamsFields
from raywarp.core.kernels.abi.tables import batched, in_table, instance_rgba, texture_id
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.state import PrevCamera
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import punctual, sources
from raywarp.core.shade.lights.punctual import Light, Lights
from raywarp.core.shade.materials import brdf, graph, shape_normal, texture
from raywarp.core.shade.materials.material import OPAQUE, Lobes, MaterialTables, Surface
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary

# Shared Warp module options for every Wavefront module (`fast_math=True`, `max_unroll=MAX_UNROLL`).
WF_MODULE_OPTIONS: Final[structs.ModuleOptions] = {
  "enable_backward": False,
  "default_grid_stride": False,
  "fast_math": True,
  "max_unroll": structs.MAX_UNROLL,
}


def wf_kernel_options(*, max_registers: int | None = 96) -> structs.KernelOptions:
  """Standard `@wp.kernel` options for independent Wavefront CUDA modules:
  `fast_math=True`, `max_unroll=MAX_UNROLL`, `enable_backward=False`, `grid_stride=False`, and an
  optional `cuda_max_registers` cap (`None` omits the cap to avoid local-memory stack spills;
  capped kernels enable CUDA SMEM spilling so excess spills use on-chip SMEM when available)."""
  opts: structs.KernelOptions = {
    "module": "unique",
    "enable_backward": False,
    "grid_stride": False,
    "module_options": dict(WF_MODULE_OPTIONS),
  }
  if max_registers is not None:
    opts["cuda_max_registers"] = max_registers
    opts["enable_cuda_smem_spilling"] = True
  return opts


wp.set_module_options(dict(WF_MODULE_OPTIONS))

# Shadow ray flags packed in upper 8 bits of `ShadowBatch.meta[i][0]` (low 24 bits: worldid).
WORLD_MASK: Final = 0x00FFFFFF
FLAG_SHIFT: Final = 24
SH_FLAG_DIRECT: Final = 1 << 0  # also accumulate into `accum_direct[dst_slot]`
SH_FLAG_INDIRECT: Final = 1 << 1  # also accumulate into `accum_indirect[dst_slot]`
SH_FLAG_BUDGET: Final = 1 << 2  # accumulate into `budget_vis[dst_slot]` instead of `accum_hdr`
SH_FLAG_SHADOW_AOV: Final = 1 << 3  # accumulate scalar luminance visibility into `shadow_aov[dst_slot]`
SH_FLAG_TRANSLUCENT: Final = 1 << 4  # trace translucent shadow casters (`trace_shadow`)
SH_FLAG_TINTED: Final = 1 << 5  # preserve RGB shadow transmittance (else grayscale channel 0)
SH_FLAG_BASE_REFL: Final = 1 << 6  # primary base glossy reflection (records hit distance for SVGF)
SH_FLAG_SOFT: Final = 1 << 7  # penumbra filter soft-shadow ray (scatters soft_accum/pen/state)

# A ray's kind in the ray flags: its `RayVisibility` bit as a KIND_BITS wide index (0: a raw
# geometry query, else 1 + the bit's position; `kind_flags`), which decides the instances it
# passes (`rays.ray_skip`). A kind field is read whole (`flags_kind`): indices share bits.
KIND_BITS: Final = 3
KIND_MASK: Final = (1 << KIND_BITS) - 1
# Closest-batch ray flags in upper bits of `ClosestBatch.meta[i][0]`: back faces not culled; the
# ray's kind at CL_KIND_SHIFT: `CL_FLAG_CAMERA` a camera ray (also its continuation through
# coverage layers, `layer.continuation_kind`), `CL_FLAG_SHADOW` a shadow ray, `CL_FLAG_DIFFUSE` a
# probe ray, `CL_FLAG_GLOSSY` a reflection ray.
CL_FLAG_UNCULLED: Final = 1 << 0
CL_KIND_SHIFT: Final = 1
CL_FLAG_CAMERA: Final = int(RayVisibility.CAMERA).bit_length() << CL_KIND_SHIFT
CL_FLAG_SHADOW: Final = int(RayVisibility.SHADOW).bit_length() << CL_KIND_SHIFT
CL_FLAG_DIFFUSE: Final = int(RayVisibility.DIFFUSE).bit_length() << CL_KIND_SHIFT
CL_FLAG_GLOSSY: Final = int(RayVisibility.GLOSSY).bit_length() << CL_KIND_SHIFT
# LayerQueue ray flags in upper bits of `LayerQueue.world_flags[i]`: primary hit was a completely
# transparent non-transmissive `AlphaMode.BLEND` texel (`opacity <= AOV_TRANSPARENT_EPS`), so the
# first visible layer behind it writes depth / normal / seg / surface AOVs; and the layer ray's
# kind at LAYER_KIND_SHIFT.
LAYER_FLAG_WRITE_OBS: Final = 1 << 0
# The previous interface's transmission and roughness, inherited across coverage.
LAYER_FLAG_TRANSMITTED: Final = 1 << 1
LAYER_FLAG_ROUGH: Final = 1 << 2
LAYER_KIND_SHIFT: Final = 3
AOV_TRANSPARENT_EPS: Final = 1.0e-3

# Runtime trace flags for `ThinLaunchParams.trace_flags`.
THIN_WORLD: Final = 1 << 0
THIN_SHARED: Final = 1 << 1
THIN_PLANES: Final = 1 << 2
THIN_MESH: Final = 1 << 3
THIN_BOX: Final = 1 << 4
THIN_CULL: Final = 1 << 5
THIN_TWO_SIDED: Final = 1 << 6
THIN_WORLD_OPTICS: Final = 1 << 7
THIN_ALPHA_CUTOUT: Final = 1 << 8
THIN_SHARED_VISIBLE: Final = 1 << 9
THIN_WORLD_UV: Final = 1 << 10
THIN_CENTRED_FIRST: Final = 1 << 11
THIN_TRANSLUCENT_SHADOWS: Final = 1 << 12
THIN_TINTED_SHADOWS: Final = 1 << 13
THIN_LEAVE_GLASS: Final = 1 << 14
THIN_BAKE_MASK: Final = 1 << 15
THIN_DIRECT_SHADOW: Final = 1 << 16
THIN_SINGLE_CAM: Final = 1 << 17
THIN_MULTI_SPP: Final = 1 << 18
THIN_REFLECT: Final = 1 << 19
# Wavefront `ThinLaunchParams` flag for single-pass hardware OptiX any-hit `shadowLink`.
THIN_LIGHT_LINKING: Final = 1 << 21

# Camera model ids for runtime dispatch in `WavefrontChunk.cam_model`.
CAM_PINHOLE: Final = 0
CAM_DISTORTION: Final = 1
CAM_BUNDLE: Final = 2

# Budget item resolution modes (`BudgetQueue.mode_flags`).
BUDGET_MODE_CASTER: Final = 0
BUDGET_MODE_FAR_FIELD: Final = 1

# Maximum top-K shadow budget slots supported at runtime (8 halves local register footprint vs 16).
_BUDGET_CAP: Final = 8
_BudgetIds = wp.types.vector(length=_BUDGET_CAP, dtype=int)
_HitSlotIds = wp.types.vector(length=_BUDGET_CAP + 1, dtype=int)
# Reflection cone spread (`spread = pixel_spread + 2 * alpha` for dominant, `+ 0.5 * alpha` for
# VNDF) corresponding to `roughness >= 0.25`, above which LightBVH reflection hits use cluster-only
# Barnes-Hut irradiance instead of top-K exact IES fetches.
_REFL_ROUGH_SPREAD_DOMINANT: Final = 0.125
_REFL_ROUGH_SPREAD_VNDF: Final = 0.031
_REFL_CLUSTER_MIN_WEIGHT: Final = 0.025
# Radiance threshold below which a light term is folded directly into immediate radiance instead
# of queuing a shadow ray (imperceptible at 8-bit/HDR while culling dim far lights).
_SHADOW_MIN_RAD: Final = 1.0e-4


@wp.func(inline=True)
def _shadow_worth_tracing(c: wp.vec3) -> bool:
  """Whether radiance `c` exceeds `_SHADOW_MIN_RAD` (worth tracing a shadow ray)."""
  return wp.max(c[0], wp.max(c[1], c[2])) > wp.static(_SHADOW_MIN_RAD)

# HDR sentinel stored when a supersampled sample shares its pixel's first sample's surface
# (radiance is never negative): Stage 4 finalize counts the first sample's radiance in its place.
SHARED: Final = -1.0
# Smallest cosine between two samples' geometric normals on one shared surface (60 degrees keeps
# analytic box/cylinder 90-degree creases apart while curved surfaces turn far less per pixel).
SHARED_COS: Final = 0.5


def shading_outputs(f: Features) -> int:
  """The outputs (`OUT_*` bits) whose pixel-centre value only full shading gives: direct /
  indirect and coated emission (`first_hit.split_lighting`); 0 in a build without the split."""
  if not first_hit.split_lighting(f):
    return 0
  return OUT_SPLIT | (OUT_EMISSION if f.coat_layer else 0)


@specialize
def make_is_translucent(f: Features):
  """`is_translucent(geo, mats, worldid, hit) -> bool`: whether `hit` may have opacity < `OPAQUE`
  when translucent layers are enabled (independent of `shadows.translucent`)."""
  setting = toggles.setting_on(f)
  translucent = f.transparency
  alpha_cutout = f.alpha_cutout
  alpha_map = f.textures and (f.opacity_map or f.base_color_map)
  vertex_colors = f.vertex_colors

  @wp.func(inline=True)
  @device_generic
  def is_translucent[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: int,
    hit: Hit,
  ) -> bool:
    """Whether `hit` may be translucent under the active transparency setting."""
    if wp.static(not translucent):
      return False
    if not setting(geo.rt.flags, geo.bits2, wp.static(toggles.TRANSPARENCY)):
      return False
    rgba, mat_id = instance_rgba(
      geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, hit.instance_id
    )
    if wp.static(alpha_cutout):
      if mat_id >= 0 and batched(geo.cut.material_alpha_cutoff, worldid, mat_id) > 0.0:
        return False
    if rgba[3] < wp.static(OPAQUE):
      return True
    if wp.static(alpha_map):
      if mat_id >= 0:
        ntex = mats.textures.shape[0]
        if (
          texture_id(mats.material_texture, ntex, worldid, mat_id, wp.static(int(TexRole.OPACITY))) >= 0
          or texture_id(mats.material_texture, ntex, worldid, mat_id, wp.static(int(TexRole.RGBA))) >= 0
        ):
          return True
    if wp.static(vertex_colors):
      if hit.mesh_id >= 0 and mats.mesh_adr[hit.mesh_id].color >= 0:
        return True
    return False

  return is_translucent
_BudgetFloats = wp.types.vector(length=_BUDGET_CAP, dtype=float)
_BudgetRgb = wp.types.matrix(shape=(_BUDGET_CAP, 3), dtype=float)

# Universal runtime-gated Features for Wavefront Stage 2-4 shading.
WAVEFRONT_FEATURES: Final = Features(
  shape_types=tuple(int(t) for t in ShapeType),
  traversal="optix",
  ordered_traversal=False,
  max_registers=0,
  block_dim=64,
  backface_culling=True,
  spp=1,
  any_rgb=True,
  unlit=False,
  fog=True,
  nlight=RUNTIME_LIGHTS,
  has_spot=True,
  ies=True,
  textured_lights=True,
  light_linking=True,
  shadows=True,
  shadow_samples=2,
  budget=_BUDGET_CAP,
  culling=True,
  light_cap=_BUDGET_CAP,
  hit_light_cap=_BUDGET_CAP,
  light_forms=LIGHT_FORM_GENERAL,
  area_lights=True,
  headlight=True,
  env_lit=True,
  env_background=True,
  textures=True,
  anisotropy=16,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  opacity_map=True,
  diffuse_roughness_map=True,
  scaled_normal_map=True,
  specular_aa=True,
  vertex_normals=True,
  transparency=True,
  mesh_frames=False,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  motion=False,
  gi=True,
  glossy=1,
  reflection_shadows=1,
  translucent_shadows=True,
  tinted_shadows=True,
  sun_disc=True,
  diffuse_roughness=True,
  clearcoat=True,
  alpha_cutout=True,
  two_sided=True,
  world_optics=False,
  specular_weight=True,
  light_panels=True,
  visible_lights=True,
  vertex_colors=True,
  unlit_emission=True,
  flex_materials=True,
  shared=True,
  world_tree=True,
  compact_poses=True,
  visibility=True,
  planes=PLANES_SOME,
  transmissive=True,
  refraction=True,
  glass_shapes=True,
  specular_anisotropy=True,
  fuzz=True,
  coat_layer=True,
  coat_normal=True,
  coat_normal_map=True,
  layered_maps=True,
  horizon_fade=True,
  run_sampling=True,
  run_counts=True,
  switches=toggles.ALL,
  bound=toggles.BOUND_ALL,
  word=0,
  out_word=0,
  scene_free=True,
)

# Lean static subset for standard opaque PBR + clearcoat / OpenPBR coat scenes (no coat_normal/
# fuzz/aniso/glass/layers/budget/area/IES/culling/flex/visible-lights/unlit); uses
# `LayeredMaterials` so coated robotics/OpenUSD scenes (`Material(coat_weight > 0)`) stay fast.
WAVEFRONT_FAST_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FEATURES,
  shape_types=tuple(int(t) for t in ShapeType if t != ShapeType.FLEX),
  fog=False,
  ies=False,
  textured_lights=False,
  light_linking=False,
  budget=0,
  culling=False,
  light_cap=0,
  hit_light_cap=0,
  area_lights=False,
  diffuse_roughness=False,
  diffuse_roughness_map=False,
  clearcoat=True,
  specular_weight=False,
  light_panels=False,
  visible_lights=False,
  unlit_emission=False,
  flex_materials=False,
  transparency=False,
  transmissive=False,
  refraction=False,
  glass_shapes=False,
  specular_anisotropy=False,
  fuzz=False,
  coat_layer=True,
  coat_normal=False,
  coat_normal_map=False,
  layered_maps=False,
  world_optics=False,
)

# Lean static subset for Wavefront GI probe, relight, basis, and local-probe shading:
# preserves textured diffuse bounce, clearcoat attenuation, transparency, area/IES/textured lights,
# and light linking while dropping fuzz, anisotropy, refraction, specular AA, diffuse roughness,
# and layered material codegen.
WAVEFRONT_GI_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FEATURES,
  anisotropy=1,
  specular_aa=False,
  diffuse_roughness=False,
  diffuse_roughness_map=False,
  clearcoat=True,
  refraction=False,
  glass_shapes=False,
  specular_anisotropy=False,
  fuzz=False,
  coat_layer=False,
  coat_normal=False,
  coat_normal_map=False,
  layered_maps=False,
  horizon_fade=False,
)

# Concrete geometry struct for all Wavefront shading kernels (`OptixFields` with live UV tables).
WavefrontGeo = optix_geometry_type(live_uv=True)


# Runtime pose helper for WavefrontGeo (`GEO_COMPACT` / `GEO_SHARED` aware).
_wf_pose = instance_pose(compact=True, bound=toggles.BOUND_ALL)


@wp.func_native(
  """
#ifdef __CUDA_ARCH__
return __umulhi(a, b);
#else
return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32);
#endif
"""
)
def umulhi(a: wp.uint32, b: wp.uint32) -> wp.uint32:
  """High 32 bits of unsigned 32x32->64 multiply (`mul.hi.u32` on CUDA)."""
  ...


@wp.func(inline=True)
def fast_div(n: int, d: int, mul: wp.uint32, shift: wp.uint32) -> int:
  """Exact 0-`idiv` unsigned integer division `n // d` for `0 <= n < 2^31` via `mul.hi.u32`."""
  if d <= 1:
    return n
  return int(umulhi(wp.uint32(n), mul) >> shift)


def magic_u32(d: int) -> tuple[wp.uint32, wp.uint32]:
  """Precomputes `(mul, shift)` for exact 0-`idiv` `fast_div(n, d, mul, shift)` (`n < 2^31`)."""
  if d <= 1:
    return wp.uint32(0), wp.uint32(0)
  if (d & (d - 1)) == 0:
    return wp.uint32(1 << 31), wp.uint32(d.bit_length() - 2)
  s = d.bit_length() - 1
  m = ((1 << (32 + s)) + d - 1) // d
  return wp.uint32(m), wp.uint32(s)


@wp.struct
class VisBuffer:
  """16 B/sample AoS packed visibility buffer (`vec4ui`: 1 x 128-bit `LDG.E.128`/`STG.E.128`).

  Lane 0: `instance_id` (`int32` bits; `0xFFFFFFFF` = `-1` miss).
  Lane 1: `t` (`float32` bits).
  Lane 2: `prim` (`int32` bits; `0xFFFFFFFF` = `-1` analytic/height-field).
  Lane 3: `packed` (`uint32`: `pack_bary16(u, v)` if `prim >= 0` else `pack_unit(normal)`).
  """

  data: wp.array1d[wp.vec4ui]


@wp.struct
class ClosestBatch:
  """Batched closest-hit ray queue (reflections, translucent layers, GI, and area shadows).

  `ray0` packs `(origin.x, origin.y, origin.z, max_dist)` into one 16 B `float4`; `meta` packs
  `(world_flags, inside)` into one 8 B `int2`.
  """

  ray0: wp.array1d[wp.vec4]
  direction: wp.array1d[wp.vec3]
  meta: wp.array1d[wp.vec2i]
  count: wp.array1d[wp.int32]
  capacity: wp.int32
  vis: VisBuffer


@wp.struct
class ShadowBatch:
  """Vector-aligned 40 B/ray shadow queue plus radiance/visibility scatter accumulators.

  `ray0`: `vec4(origin, max_dist)` (16 B), `weight`: `vec3(r, g, b)` (12 B exact fp32),
  `meta`: `vec3i(world_flags, dst_slot, int(pack_unit(direction)))` (12 B, 16+16-bit octahedral
  unit direction). Total = 40 B/ray across 3 coalesced arrays with exact HDR weights and zero
  float-cast NaN hazards.
  """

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
  primary_scale: wp.array1d[wp.float32]
  soft_filter: wp.int32
  soft_pen_param: wp.array1d[wp.vec4]
  soft_pix_dst: wp.array1d[wp.int32]
  soft_accum: wp.array1d[wp.vec3]
  soft_unsh: wp.array1d[wp.vec3]
  soft_pen_acc: wp.array1d[wp.vec2]
  soft_state_bits: wp.array1d[wp.uint32]
  soft_geom: wp.array1d[wp.uint32]
  soft_pix_info: wp.array1d[wp.vec4]


# The columns of a transport lane's event row (`BoundedShadowBatch`, word `ev_base + column *
# lanes + lane` of the pool): its phase, leaf and event cursors, the first emission of its current
# shadow window, the window's valid slots, the lane's emissions counted in this pass, its budget
# row and the instance it receives light on.
EV_PHASE: Final = 0
EV_LEAF: Final = 1
EV_EVENT: Final = 2
EV_BASE: Final = 3
EV_VALID: Final = 4
EV_TOTAL: Final = 5
EV_BUDGET: Final = 6
EV_LIT: Final = 7
EVENT_COLUMNS: Final = 8


@wp.struct
class BoundedShadowBatch:
  """A `ShadowBatch` written in bounded windows (the transport's, `make_shadow_emitters`): lane
  `lane` owns slots [lane * width, (lane + 1) * width); its emissions are numbered in order and
  those of its current window [EV_BASE, + width) fill its slots, each with its exact direction and
  light row (-1 for none) at the SLOT_WORDS words `extra_base + SLOT_WORDS * slot` of the pool
  (`words`, `reals` the same memory as floats). The lane's event row is pool column words
  `ev_base + EV_* * lanes + lane`. The immediate light, soft-filter writes and budget row (the
  lane's own) of a lane are taken in its first window only (EV_BASE 0). The other fields are
  `ShadowBatch`'s, its accumulators the transport's own. Bases, `lanes` and `width` are runtime
  values, so a pool resized for another lane count or window keeps the same arrays."""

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
  primary_scale: wp.array1d[wp.float32]
  soft_filter: wp.int32
  soft_pen_param: wp.array1d[wp.vec4]
  soft_pix_dst: wp.array1d[wp.int32]
  soft_accum: wp.array1d[wp.vec3]
  soft_unsh: wp.array1d[wp.vec3]
  soft_pen_acc: wp.array1d[wp.vec2]
  soft_state_bits: wp.array1d[wp.uint32]
  soft_geom: wp.array1d[wp.uint32]
  soft_pix_info: wp.array1d[wp.vec4]
  words: wp.array1d[wp.int32]
  reals: wp.array1d[wp.float32]
  ev_base: wp.int32
  extra_base: wp.int32
  lanes: wp.int32
  lane: wp.int32
  width: wp.int32


# A bounded shadow slot's words in the pool: its exact direction (3 floats) and its light row.
SLOT_WORDS: Final = 4
SLOT_LI: Final = 3

# The columns of a transport lane's shadow start (`ShadowStarts`): its stack's size, the shell and
# medium row its shading point lies on (-1: none), that point's geometric normal (3 floats: the
# side a shadow ray leaves into) and its pixel (failure reports); then what a graph shadow walk
# reads (`transport.make_graph_shadow`): the camera, the pending depth the path's own parents
# take (a shadow branches above it), the leaf row and refraction index the shading point's
# shell is crossed with, the ray cone (footprint, a float, and spread, a float), the spectral
# channel, the chunk sample and the path's key (low and high words).
START_SIZE: Final = 0
START_SHELL: Final = 1
START_MEDIUM: Final = 2
START_NORMAL: Final = 3
START_PIXEL: Final = 6
START_CAMERA: Final = 7
START_DEPTH: Final = 8
START_LEAF: Final = 9
START_IOR: Final = 10
START_FOOTPRINT: Final = 11
START_SPREAD: Final = 12
START_CHANNEL: Final = 13
START_SAMPLE: Final = 14
START_KEY_LO: Final = 15
START_KEY_HI: Final = 16
START_COLUMNS: Final = 17


@wp.struct
class ShadowStarts:
  """Where each transport lane's shadow rays start (`trace_ordered_batch`): column `START_*` of
  lane q is pool word `base + column * lanes + q` (`words`, `reals` the same memory as floats)."""

  words: wp.array1d[wp.int32]
  reals: wp.array1d[wp.float32]
  base: wp.int32
  lanes: wp.int32


@wp.func(inline=True)
def event_word(
  # Model:
  sq: BoundedShadowBatch,
  # In:
  lane: int,
  column: int,
) -> int:
  """The pool word of column `column` of lane `lane`'s event row."""
  return sq.ev_base + column * sq.lanes + lane


@wp.func(inline=True)
def slot_direction(
  # Model:
  sq: BoundedShadowBatch,
  # In:
  slot: int,
) -> wp.vec3:
  """The exact direction of bounded shadow slot `slot`."""
  w = sq.extra_base + wp.static(SLOT_WORDS) * slot
  return wp.vec3(sq.reals[w], sq.reals[w + 1], sq.reals[w + 2])


@wp.func(inline=True)
def slot_light(
  # Model:
  sq: BoundedShadowBatch,
  # In:
  slot: int,
) -> int:
  """The light row of bounded shadow slot `slot` (-1: none)."""
  return sq.words[sq.extra_base + wp.static(SLOT_WORDS) * slot + wp.static(SLOT_LI)]


@wp.struct
class ReflectQueue:
  """Compacted glossy/clearcoat reflection queue paired with `ClosestBatch` rays."""

  weight: wp.array1d[wp.vec3]
  unoccluded: wp.array1d[wp.vec3]
  cone_spread: wp.array1d[wp.vec2]
  world_flags: wp.array1d[wp.int32]
  dst_slot: wp.array1d[wp.int32]
  normal_packed: wp.array1d[wp.uint32]
  head_packed: wp.array1d[wp.uint32]
  seed_stream: wp.array1d[wp.vec2i]
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@wp.struct
class LayerQueue:
  """Compacted translucent continuation layer queue (ping-pong A/B across layer iterations)."""

  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  max_dist: wp.array1d[wp.float32]
  travelled: wp.array1d[wp.float32]
  throughput: wp.array1d[wp.float32]
  tint: wp.array1d[wp.vec3]
  cone_spread: wp.array1d[wp.vec2]
  head_packed: wp.array1d[wp.uint32]
  seed_stream: wp.array1d[wp.vec2i]
  world_flags: wp.array1d[wp.int32]
  dst_slot: wp.array1d[wp.int32]
  inside: wp.array1d[wp.int32]
  layers_counted: wp.array1d[wp.int32]
  medium: wp.array1d[layer.MediumStack]
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@wp.struct
class BudgetQueue:
  """Compacted shadow-budget and far-field visibility items resolved after Stage 3A shadows."""

  dst_slot: wp.array1d[wp.int32]
  mode_flags: wp.array1d[wp.int32]
  total: wp.array1d[wp.vec3]
  casters: wp.array1d[wp.vec3]
  traced: wp.array1d[wp.vec3]
  next_c: wp.array1d[wp.vec3]
  layer_scale: wp.array1d[wp.vec3]
  weakest_y: wp.array1d[wp.float32]
  next_y: wp.array1d[wp.float32]
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@wp.struct
class WavefrontChunk:
  """Per-chunk launch metadata shared by Stage 2, Stage 3, and Stage 4 kernels."""

  world_offset: wp.int32
  chunk_worlds: wp.int32
  ray_offset: wp.int32
  chunk_nray: wp.int32
  chunk_nray_mul: wp.uint32
  chunk_nray_shift: wp.uint32
  nunit: wp.int32
  spp: wp.int32
  spp_mul: wp.uint32
  spp_shift: wp.uint32
  spp2_mul: wp.uint32
  spp2_shift: wp.uint32
  cam_model: wp.int32
  trace_flags: wp.int32
  has_center_vis: wp.int32
  use_budget: wp.int32
  direct_shadow: wp.int32
  fused_display: wp.int32
  # Stage 2 pass: 0 shades every sample, k > 0 the k-th live leaf of a multi-leaf graph hit;
  # `leaf_live`: per sample, pass 0's count of its hit's live leaves where > 1 (else 0).
  leaf_pass: wp.int32
  leaf_live: wp.array1d[wp.int32]
  fog_height_falloff: wp.float32
  fog_base_height: wp.float32
  prev_camera: wp.array2d[PrevCamera]
  prev_count: wp.array2d[int]
  jitter: wp.array1d[wp.vec2]
  temporal_frame: wp.array1d[int]
  need_svgf: wp.int32
  svgf_diff_irrad: wp.array2d[wp.vec3]
  svgf_diff_albedo: wp.array2d[wp.vec3h]
  svgf_refl_dist_slot: wp.array1d[wp.float32]
  shadow_light_idx: wp.array1d[wp.int32]
  soft_filter: wp.int32
  nray_world: wp.int32
  soft_buf: wp.array1d[wp.uint32]
  unsh_buf: wp.array1d[wp.uint32]
  soft_meta: wp.array1d[wp.uint32]
  # The render's seed (one element): the aperture key of its primary rays (`_apply_lens_key`).
  seed: wp.array1d[wp.int32]


@wp.func(inline=True)
def _apply_lens_key(
  # In:
  pix: camera.Pixel,
  seed: wp.array1d[wp.int32],
) -> camera.Pixel:
  """Keys the pixel's thin-lens samples with the render's seed (`camera.Pixel.lens_key`): every
  kernel casting the frame's primary rays sets it, so they all take the same aperture point."""
  pix.lens_key = wp.uint32(seed[0])
  return pix


@wp.func(inline=True)
def _apply_jitter(
  # In:
  pix: camera.Pixel,
  jitter: wp.array1d[wp.vec2],
  worldid: int,
) -> camera.Pixel:
  """Applies per-world Halton TAA sub-pixel jitter to RGB cameras when active."""
  if jitter.shape[0] > 0 and (pix.lens.wants & wp.static(structs.WANT_RGB)) != 0:
    pix.jitter = jitter[worldid]
  return pix


@wp.func(inline=True)
def layer_ray_kind(flags: int) -> int:
  """The graph's Light Path bits from the layer's full visibility kind and roughness."""
  kind = flags_kind(flags, wp.static(LAYER_KIND_SHIFT))
  if kind == wp.static(int(RayVisibility.CAMERA)):
    return wp.static(graph.RAY_CAMERA)
  if kind == wp.static(int(RayVisibility.SHADOW)):
    return wp.static(graph.RAY_SHADOW)
  if kind == wp.static(int(RayVisibility.DIFFUSE)):
    return wp.static(graph.RAY_DIFFUSE | graph.RAY_REFLECTION)
  if kind == wp.static(int(RayVisibility.GLOSSY)) or kind == wp.static(int(RayVisibility.TRANSMISSION)):
    event = wp.where(
      kind == wp.static(int(RayVisibility.TRANSMISSION)), wp.static(graph.RAY_TRANSMISSION), wp.static(graph.RAY_REFLECTION)
    )
    singular = wp.where((flags & wp.static(LAYER_FLAG_ROUGH)) != 0, 0, wp.static(graph.RAY_SINGULAR))
    return event | wp.static(graph.RAY_GLOSSY) | singular
  return 0


@wp.func(inline=True)
def layer_kind_flags(flags: int, specular_only: bool, kind: int, roughness: float) -> int:
  """The outgoing Light Path bits: coverage preserves them, a specular interface replaces them."""
  if not specular_only:
    return flags & wp.static(LAYER_FLAG_TRANSMITTED | LAYER_FLAG_ROUGH)
  transmitted = wp.where(kind == wp.static(int(RayVisibility.TRANSMISSION)), wp.static(LAYER_FLAG_TRANSMITTED), 0)
  return transmitted | wp.where(roughness > 0.0, wp.static(LAYER_FLAG_ROUGH), 0)


@wp.func(inline=True)
def _apply_rolling_shutter(
  # In:
  pix: camera.Pixel,
  prev_camera: wp.array2d[PrevCamera],
  prev_count: wp.array2d[int],
  worldid: int,
) -> camera.Pixel:
  """SLERPs `pix` toward `prev_camera[worldid, pix.camid]` when ray rolling shutter is active."""
  if pix.lens.rolling_shutter > 0.0 and prev_count.shape[0] > 0:
    if prev_count[worldid, pix.camid] > 0:
      prev_cam = prev_camera[worldid, pix.camid]
      return camera.rolling_shutter_pixel(pix, prev_cam.pos, prev_cam.rot, True)
  return pix


@wp.func
def sample_pixel(
  # Model:
  cams: Cameras,
  # In:
  out: OutputArrays,
  chunk: WavefrontChunk,
  worldid: int,
  slot: int,
) -> camera.Pixel:
  """The camera pixel of chunk sample slot `slot` in world `worldid` as stage 2 shades it
  (rolling shutter, jitter and aperture key applied; `camid` -1 for none)."""
  spp2 = chunk.spp * chunk.spp
  pix_idx = fast_div(slot, spp2, chunk.spp2_mul, chunk.spp2_shift) if spp2 > 1 else slot
  if chunk.chunk_worlds <= 1:
    w_local = 0
    local_ray = pix_idx
  else:
    w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
    local_ray = pix_idx - w_local * chunk.chunk_nray
  _world, ray = camera.launch_ids(cams, chunk.nunit, chunk.world_offset + w_local, chunk.ray_offset + local_ray)
  pix = camera.setup_pixel(cams, out, True, worldid, ray)
  if pix.camid != -1:
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_jitter(pix, chunk.jitter, worldid)
    pix = _apply_lens_key(pix, chunk.seed)
  return pix


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  unsigned int mask = __activemask();
  #if __CUDA_ARCH__ >= 700
  mask = __match_any_sync(mask, reinterpret_cast<unsigned long long>(counter.data));
  #endif
  unsigned int lanemask_lt;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));
  unsigned int leader = __ffs(mask) - 1u;
  unsigned int count = __popc(mask);
  unsigned int rank = __popc(mask & lanemask_lt);
  int base = 0;
  if (rank == 0u) {
      base = atomicAdd(counter.data, (int)count);
  }
  base = __shfl_sync(mask, base, leader);
  return base + (int)rank;
  #elif defined(_MSC_VER)
  return (int)_InterlockedExchangeAdd(reinterpret_cast<volatile long*>(counter.data), 1);
  #else
  return __atomic_fetch_add(counter.data, 1, __ATOMIC_RELAXED);
  #endif
  """
)
def warp_atomic_alloc(counter: wp.array1d[wp.int32]) -> wp.int32:
  """Warp-aggregated atomic queue allocation using hardware `__match_any_sync` (sm_70+) +
  `%lanemask_lt` + single leader `atomicAdd` + `__shfl_sync` broadcast on CUDA; lock-free atomic
  fetch-add on multi-threaded CPU band launches."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  atomicAdd(&arr.data[idx], val);
  #elif defined(_MSC_VER)
  volatile long* ptr = reinterpret_cast<volatile long*>(&arr.data[idx]);
  union { float f; long i; } old_v, new_v;
  long cur = _InterlockedOr(ptr, 0);
  do {
      old_v.i = cur;
      new_v.f = old_v.f + val;
      cur = _InterlockedCompareExchange(ptr, new_v.i, old_v.i);
  } while (cur != old_v.i);
  #else
  unsigned int* ptr = reinterpret_cast<unsigned int*>(&arr.data[idx]);
  union { float f; unsigned int u; } old_v, new_v;
  old_v.u = __atomic_load_n(ptr, __ATOMIC_RELAXED);
  do {
      new_v.f = old_v.f + val;
  } while (!__atomic_compare_exchange_n(ptr, &old_v.u, new_v.u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  #endif
  """
)
def wf_atomic_add_f32(arr: wp.array1d[wp.float32], idx: int, val: float):
  """Thread-safe float32 atomic add on both CUDA and multi-threaded CPU band launches."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
  unsigned int active = __activemask();
  unsigned int peers = __match_any_sync(active, reinterpret_cast<unsigned long long>(&arr.data[slot]));
  unsigned int leader = __ffs(peers) - 1u;
  unsigned int lanemask_lt;
  asm("mov.u32 %0, %%lanemask_lt;" : "=r"(lanemask_lt));
  unsigned int rank = __popc(peers & lanemask_lt);
  float sx = val[0], sy = val[1], sz = val[2];
  if (__popc(peers) > 1u) {
      unsigned int rem = peers & ~(1u << leader);
      while (rem != 0u) {
          unsigned int src = __ffs(rem) - 1u;
          float ox = __shfl_sync(peers, sx, src);
          float oy = __shfl_sync(peers, sy, src);
          float oz = __shfl_sync(peers, sz, src);
          if (rank == 0u) {
              sx += ox;
              sy += oy;
              sz += oz;
          }
          rem &= rem - 1u;
      }
  }
  if (rank == 0u) {
      float* dst = reinterpret_cast<float*>(&arr.data[slot]);
      atomicAdd(dst + 0, sx);
      atomicAdd(dst + 1, sy);
      atomicAdd(dst + 2, sz);
  }
  #elif defined(__CUDA_ARCH__)
  float* dst = reinterpret_cast<float*>(&arr.data[slot]);
  atomicAdd(dst + 0, val[0]);
  atomicAdd(dst + 1, val[1]);
  atomicAdd(dst + 2, val[2]);
  #elif defined(_MSC_VER)
  for (int c = 0; c < 3; ++c) {
      volatile long* ptr = reinterpret_cast<volatile long*>(&arr.data[slot][c]);
      union { float f; long i; } old_v, new_v;
      long cur = _InterlockedOr(ptr, 0);
      do {
          old_v.i = cur;
          new_v.f = old_v.f + val[c];
          cur = _InterlockedCompareExchange(ptr, new_v.i, old_v.i);
      } while (cur != old_v.i);
  }
  #else
  for (int c = 0; c < 3; ++c) {
      unsigned int* ptr = reinterpret_cast<unsigned int*>(&arr.data[slot][c]);
      union { float f; unsigned int u; } old_v, new_v;
      old_v.u = __atomic_load_n(ptr, __ATOMIC_RELAXED);
      do {
          new_v.f = old_v.f + val[c];
      } while (!__atomic_compare_exchange_n(ptr, &old_v.u, new_v.u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  }
  #endif
  """
)
def warp_atomic_add_vec3(arr: wp.array1d[wp.vec3], slot: wp.int32, val: wp.vec3) -> None:
  """Per-slot warp-aggregated `vec3` atomic add via `__match_any_sync` on CUDA sm_70+, atomicAdd
  on pre-Volta CUDA, and lock-free CAS on multi-threaded CPU band launches."""
  ...


wf_atomic_add_vec3 = warp_atomic_add_vec3


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  float* dst = reinterpret_cast<float*>(&arr.data[slot]);
  atomicAdd(dst + 0, val[0]);
  atomicAdd(dst + 1, val[1]);
  #elif defined(_MSC_VER)
  for (int c = 0; c < 2; ++c) {
      volatile long* ptr = reinterpret_cast<volatile long*>(&arr.data[slot][c]);
      union { float f; long i; } old_v, new_v;
      long cur = _InterlockedOr(ptr, 0);
      do {
          old_v.i = cur;
          new_v.f = old_v.f + val[c];
          cur = _InterlockedCompareExchange(ptr, new_v.i, old_v.i);
      } while (cur != old_v.i);
  }
  #else
  for (int c = 0; c < 2; ++c) {
      unsigned int* ptr = reinterpret_cast<unsigned int*>(&arr.data[slot][c]);
      union { float f; unsigned int u; } old_v, new_v;
      old_v.u = __atomic_load_n(ptr, __ATOMIC_RELAXED);
      do {
          new_v.f = old_v.f + val[c];
      } while (!__atomic_compare_exchange_n(ptr, &old_v.u, new_v.u, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  }
  #endif
  """
)
def wf_atomic_add_vec2(arr: wp.array1d[wp.vec2], slot: wp.int32, val: wp.vec2) -> None:
  """Thread-safe `vec2` atomic add on both CUDA/OptiX and multi-threaded CPU band launches."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  atomicOr(&arr.data[slot], val);
  #elif defined(_MSC_VER)
  _InterlockedOr(reinterpret_cast<volatile long*>(&arr.data[slot]), static_cast<long>(val));
  #else
  __atomic_fetch_or(&arr.data[slot], val, __ATOMIC_RELAXED);
  #endif
  """
)
def wf_atomic_or_u32(arr: wp.array1d[wp.uint32], slot: wp.int32, val: wp.uint32) -> None:
  """Thread-safe `uint32` bitwise-OR on both CUDA/OptiX and multi-threaded CPU band launches."""
  ...


@wp.func(inline=True)
def pack_bary16(u: float, v: float) -> wp.uint32:
  """Packs normalized barycentrics `(u, v)` into two unorm16 integers in one uint32."""
  iu = wp.uint32(wp.int32(wp.clamp(u, 0.0, 1.0) * 65535.0 + 0.5)) & wp.uint32(0xFFFF)
  iv = wp.uint32(wp.int32(wp.clamp(v, 0.0, 1.0) * 65535.0 + 0.5)) & wp.uint32(0xFFFF)
  return iu | (iv << wp.uint32(16))


@wp.func(inline=True)
def unpack_bary16(packed: wp.uint32) -> tuple[float, float]:
  """Unpacks two unorm16 barycentrics `(u, v)` from `pack_bary16`."""
  u = wp.float32(packed & wp.uint32(0xFFFF)) * wp.static(1.0 / 65535.0)
  v = wp.float32(packed >> wp.uint32(16)) * wp.static(1.0 / 65535.0)
  return u, v


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  uint4 v = reinterpret_cast<const uint4*>(arr.data)[idx];
  return wp::vec4ui(v.x, v.y, v.z, v.w);
  #else
  return arr.data[idx];
  #endif
  """
)
def load_vec4ui(arr: wp.array1d[wp.vec4ui], idx: int) -> wp.vec4ui:
  """128-bit coalesced global load (`LDG.E.128`) on CUDA; plain element load on CPU."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  reinterpret_cast<uint4*>(arr.data)[idx] = make_uint4(v[0], v[1], v[2], v[3]);
  #else
  arr.data[idx] = v;
  #endif
  """
)
def store_vec4ui(arr: wp.array1d[wp.vec4ui], idx: int, v: wp.vec4ui):
  """128-bit coalesced global store (`STG.E.128`) on CUDA; plain element store on CPU."""
  ...


@wp.func(inline=True)
def load_vis_raw(vis: VisBuffer, slot: int) -> wp.vec4ui:
  """Loads one packed 16 B `VisBuffer` slot via a single 128-bit vector load."""
  return load_vec4ui(vis.data, slot)


@wp.func(inline=True)
def vis_gi(v: wp.vec4ui) -> int:
  """Unpacks `instance_id` (`int32`, `-1` on miss) from packed `VisBuffer` lane 0."""
  return wp.cast(v[0], wp.int32)


@wp.func(inline=True)
def vis_t(v: wp.vec4ui) -> float:
  """Unpacks hit distance `t` (`float32`) from packed `VisBuffer` lane 1."""
  return wp.cast(v[1], wp.float32)


@wp.func(inline=True)
def vis_prim(v: wp.vec4ui) -> int:
  """Unpacks primitive/face index (`int32`, `-1` for analytic/hfield) from lane 2."""
  return wp.cast(v[2], wp.int32)


@wp.func(inline=True)
def store_vis_t(vis: VisBuffer, slot: int, v: wp.vec4ui, t: float):
  """Updates hit distance lane `t` of packed `VisBuffer` slot `slot` via 128-bit store."""
  store_vec4ui(vis.data, slot, wp.vec4ui(v[0], wp.cast(t, wp.uint32), v[2], v[3]))


@wp.func(inline=True)
def encode_vis_hit(
  # Out:
  vis: VisBuffer,
  # In:
  slot: int,
  hit: Hit,
):
  """Stores a `Hit` into 16 B packed `VisBuffer` slot `slot` via one 128-bit `STG.E.128`."""
  if hit.instance_id == -1:
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.uint32(0xFFFFFFFF), wp.uint32(0), wp.uint32(0xFFFFFFFF), wp.uint32(0)))
    return
  t_bits = wp.cast(hit.dist, wp.uint32)
  if hit.instance_id == wp.static(FLEX_HIT):
    gi = wp.static(rt_trace.FLEX_INSTANCE) + hit.mesh_id
    pk = pack_bary16(hit.bary_u, hit.bary_v) if hit.face_id >= 0 else pack_unit(hit.normal)
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.cast(gi, wp.uint32), t_bits, wp.cast(hit.face_id, wp.uint32), pk))
    return
  if hit.face_id >= 0 and hit.mesh_id >= 0:
    pk = pack_bary16(hit.bary_u, hit.bary_v)
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.cast(hit.instance_id, wp.uint32), t_bits, wp.cast(hit.face_id, wp.uint32), pk))
  else:
    pk = pack_unit(hit.normal)
    store_vec4ui(vis.data, slot, wp.vec4ui(wp.cast(hit.instance_id, wp.uint32), t_bits, wp.uint32(0xFFFFFFFF), pk))


@wp.func(inline=True)
@device_generic
def _triangle_face_normal[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  worldid: int,
  gi: int,
  prim: int,
) -> wp.vec3:
  """Reconstructs exact fp32 world geometric face normal for mesh/SDF or flex triangle `prim`."""
  if gi >= wp.static(rt_trace.FLEX_INSTANCE):
    mesh = geo.flex_part[gi - wp.static(rt_trace.FLEX_INSTANCE)].mesh
    p0 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, prim * 3 + 0))
    p1 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, prim * 3 + 1))
    p2 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, prim * 3 + 2))
    n = wp.cross(p1 - p0, p2 - p0)
    if wp.abs(n[0]) + wp.abs(n[1]) + wp.abs(n[2]) == 0.0:
      return wp.vec3(0.0, 0.0, 1.0)
    return wp.normalize(n)
  mesh_id = batched(geo.instance_mesh, worldid, gi)
  if mats.mesh_adr.shape[0] <= 0 or mesh_id < 0:
    return wp.vec3(0.0, 0.0, 1.0)
  mesh_id = in_table(mesh_id, mats.mesh_adr.shape[0])
  m = mats.mesh_adr[mesh_id]
  f = mats.mesh_face[m.face + prim]
  v0 = mats.mesh_vert[m.vert + f[0]]
  v1 = mats.mesh_vert[m.vert + f[1]]
  v2 = mats.mesh_vert[m.vert + f[2]]
  n_obj = wp.cross(v1 - v0, v2 - v0)
  if wp.abs(n_obj[0]) + wp.abs(n_obj[1]) + wp.abs(n_obj[2]) == 0.0:
    n_obj = wp.vec3(0.0, 0.0, 1.0)
  _pos, rot = _wf_pose(geo, worldid, gi)
  return wp.normalize(rot @ n_obj)


@wp.func(inline=True)
@device_generic
def decode_vis_normal_raw[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  v: wp.vec4ui,
  worldid: int,
  gi: int,
  prim: int,
) -> wp.vec3:
  """Decodes the geometric unit normal from already-loaded packed `VisBuffer` word `v`."""
  if prim >= 0:
    return _triangle_face_normal(geo, mats, worldid, gi, prim)
  return wp.normalize(unpack_unit(v[3]))


@wp.func(inline=True)
def _safe_normalize(
  # In:
  v: wp.vec3,
) -> wp.vec3:
  """Unit vector of `v`, falling back to `(0, 0, 1)` on zero-length or non-finite input."""
  l2 = wp.length_sq(v)
  if l2 > 1.0e-24 and wp.isfinite(l2):
    return v * (1.0 / wp.sqrt(l2))
  return wp.vec3(0.0, 0.0, 1.0)


@wp.func
def _analytic_normal_core(
  # In:
  gtype: int,
  pos: wp.vec3,
  rot: wp.mat33,
  size: wp.vec3,
  origin: wp.vec3,
  direction: wp.vec3,
  dist: float,
  packed: wp.uint32,
) -> wp.vec3:
  """Exact fp32 analytic primitive normal using shifted `(origin - pos) + d*t`."""
  if gtype == int(ShapeType.PLANE):
    return _safe_normalize(wp.vec3(rot[0, 2], rot[1, 2], rot[2, 2]))
  rel = (origin - pos) + direction * dist
  if gtype == int(ShapeType.SPHERE):
    return _safe_normalize(rel)
  if gtype == int(ShapeType.BOX):
    ln = wp.transpose(rot) @ unpack_unit(packed)
    ax = wp.abs(ln[0])
    ay = wp.abs(ln[1])
    az = wp.abs(ln[2])
    axis_n = wp.vec3(0.0, 0.0, wp.where(ln[2] >= 0.0, 1.0, -1.0))
    if ax >= ay and ax >= az:
      axis_n = wp.vec3(wp.where(ln[0] >= 0.0, 1.0, -1.0), 0.0, 0.0)
    elif ay >= az:
      axis_n = wp.vec3(0.0, wp.where(ln[1] >= 0.0, 1.0, -1.0), 0.0)
    return _safe_normalize(rot @ axis_n)
  local = wp.transpose(rot) @ rel
  if gtype == int(ShapeType.CAPSULE):
    cz = wp.clamp(local[2], -size[1], size[1])
    return _safe_normalize(rot @ _safe_normalize(wp.vec3(local[0], local[1], local[2] - cz)))
  if gtype == int(ShapeType.ELLIPSOID):
    inv_x2 = 1.0 / wp.max(size[0] * size[0], 1.0e-20)
    inv_y2 = 1.0 / wp.max(size[1] * size[1], 1.0e-20)
    inv_z2 = 1.0 / wp.max(size[2] * size[2], 1.0e-20)
    return _safe_normalize(rot @ _safe_normalize(wp.vec3(local[0] * inv_x2, local[1] * inv_y2, local[2] * inv_z2)))
  if gtype == int(ShapeType.CYLINDER):
    ln = wp.transpose(rot) @ unpack_unit(packed)
    if wp.abs(ln[2]) > 0.5:
      return _safe_normalize(rot @ wp.vec3(0.0, 0.0, wp.where(ln[2] >= 0.0, 1.0, -1.0)))
    return _safe_normalize(rot @ _safe_normalize(wp.vec3(local[0], local[1], 0.0)))
  return _safe_normalize(unpack_unit(packed))


@wp.func(inline=True)
@device_generic
def _analytic_normal[G: OptixFields](
  # Model:
  geo: G,
  # In:
  worldid: int,
  gi: int,
  origin: wp.vec3,
  direction: wp.vec3,
  dist: float,
  packed: wp.uint32,
) -> wp.vec3:
  """Reconstructs the exact fp32 geometric normal for analytic primitives from `(geo, ray, dist)`
  and falls back to `unpack_unit(packed)` for height fields."""
  gtype = geo.instance_type[gi]
  if gtype == int(ShapeType.HFIELD):
    return _safe_normalize(unpack_unit(packed))
  pos, rot = _wf_pose(geo, worldid, gi)
  size = batched(geo.instance_size, worldid, gi)
  return _analytic_normal_core(gtype, pos, rot, size, origin, direction, dist, packed)


@wp.func(inline=True)
@device_generic
def decode_vis_hit_raw[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  v: wp.vec4ui,
  worldid: int,
  origin: wp.vec3,
  direction: wp.vec3,
) -> Hit:
  """Reconstructs a `Hit` from an already-loaded 16 B `VisBuffer` word `v`."""
  gi = vis_gi(v)
  if gi == -1:
    return no_hit(0.0)
  hit = Hit()
  hit.dist = vis_t(v)
  prim = vis_prim(v)
  pk = v[3]
  if gi >= wp.static(rt_trace.FLEX_INSTANCE):
    hit.instance_id = wp.static(FLEX_HIT)
    hit.mesh_id = gi - wp.static(rt_trace.FLEX_INSTANCE)
    hit.face_id = prim
    if prim >= 0:
      bu, bv = unpack_bary16(pk)
      hit.bary_u = bu
      hit.bary_v = bv
      hit.normal = _triangle_face_normal(geo, mats, worldid, gi, prim)
    else:
      hit.bary_u = 0.0
      hit.bary_v = 0.0
      hit.normal = wp.normalize(unpack_unit(pk))
    return hit
  hit.instance_id = gi
  if prim >= 0:
    hit.face_id = prim
    bu, bv = unpack_bary16(pk)
    hit.bary_u = bu
    hit.bary_v = bv
    raw_mesh = batched(geo.instance_mesh, worldid, gi)
    hit.mesh_id = in_table(raw_mesh, mats.mesh_adr.shape[0]) if (mats.mesh_adr.shape[0] > 0 and raw_mesh >= 0) else -1
    hit.normal = _triangle_face_normal(geo, mats, worldid, gi, prim)
    return hit
  hit.face_id = -1
  hit.mesh_id = -1
  hit.bary_u = 0.0
  hit.bary_v = 0.0
  hit.normal = _analytic_normal(geo, worldid, gi, origin, direction, hit.dist, pk)
  return hit


@wp.func(inline=True)
@device_generic
def decode_vis_hit[G: OptixFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  vis: VisBuffer,
  # In:
  worldid: int,
  slot: int,
  origin: wp.vec3,
  direction: wp.vec3,
) -> Hit:
  """Reconstructs a `Hit` from 16 B packed `VisBuffer` slot `slot` (1 x 128-bit load)."""
  return decode_vis_hit_raw(geo, mats, load_vis_raw(vis, slot), worldid, origin, direction)


@wp.func(inline=True)
def decode_vis_id_dist_raw(v: wp.vec4ui) -> Hit:
  """Lightweight decode of `instance_id` and `dist` from an already-loaded 16 B `VisBuffer` word."""
  gi = vis_gi(v)
  if gi == -1:
    return no_hit(0.0)
  hit = no_hit(vis_t(v))
  if gi >= wp.static(rt_trace.FLEX_INSTANCE):
    hit.instance_id = wp.static(FLEX_HIT)
    hit.mesh_id = gi - wp.static(rt_trace.FLEX_INSTANCE)
  else:
    hit.instance_id = gi
  return hit


@wp.func(inline=True)
def _pack_wf(worldid: int, flags: int) -> int:
  """Packs world index (low 24 bits) and flags (high 8 bits) into one int32."""
  return (worldid & wp.static(WORLD_MASK)) | (flags << wp.static(FLAG_SHIFT))


@wp.func(inline=True)
def kind_flags(kind: int, shift: int) -> int:
  """The kind field at `shift` (`CL_KIND_SHIFT`, `LAYER_KIND_SHIFT`) of a ray of `RayVisibility`
  bit `kind` (0: a raw query): the bit's index, 1 + its position."""
  index = int(0)
  bit = kind
  while bit != 0:
    index += 1
    bit = bit >> 1
  return index << shift


@wp.func(inline=True)
def flags_kind(flags: int, shift: int) -> int:
  """The `RayVisibility` bit of a ray of flags `flags`, its whole kind field at `shift` (0: a raw
  query; `kind_flags`)."""
  index = (flags >> shift) & wp.static(KIND_MASK)
  if index == 0:
    return 0
  return 1 << (index - 1)


@wp.func(inline=True)
def _store_shadow_slot(
  # Out:
  sq: ShadowBatch,
  # In:
  idx: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
):
  """Writes one aligned 40 B shadow ray record at index `idx` of `ShadowBatch`."""
  sq.ray0[idx] = wp.vec4(origin[0], origin[1], origin[2], max_dist)
  sq.weight[idx] = weight
  sq.meta[idx] = wp.vec3i(_pack_wf(worldid, flags), dst_slot, wp.cast(pack_unit(direction), wp.int32))


@wp.func(inline=True)
def _clear_direct_shadow_slot(
  # Out:
  sq: ShadowBatch,
  # In:
  slot: int,
):
  """Marks direct-indexed shadow slot `slot` empty via `max_dist = -1.0` (single float4 store)."""
  sq.ray0[slot] = wp.vec4(0.0, 0.0, 0.0, -1.0)


@wp.func(inline=True)
def _push_shadow_ray(
  # Out:
  sq: ShadowBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
):
  """Appends one shadow ray to `ShadowBatch` using warp-aggregated atomic allocation."""
  idx = warp_atomic_alloc(sq.count)
  if idx < sq.capacity:
    _store_shadow_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot)


@wp.func(inline=True)
def _push_shadow_ray_li(
  # Out:
  sq: ShadowBatch,
  shadow_light_idx: wp.array1d[wp.int32],
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  li: int,
):
  """Appends one shadow ray to `ShadowBatch` and records `li` when 64-bit `shadowLink` is active."""
  idx = warp_atomic_alloc(sq.count)
  if idx < sq.capacity:
    _store_shadow_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot)
    if shadow_light_idx.shape[0] > 1 and idx < shadow_light_idx.shape[0]:
      shadow_light_idx[idx] = li


@wp.func(inline=True)
def _push_soft_shadow_ray_li(
  # Out:
  sq: ShadowBatch,
  shadow_light_idx: wp.array1d[wp.int32],
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  li: int,
  pix_dst: int,
  c_lum: float,
  signed_d_lit: float,
  r_l: float,
  hit_cone: float,
):
  """Appends one penumbra-filtered shadow ray with blocker-distance parameters."""
  idx = warp_atomic_alloc(sq.count)
  if idx < sq.capacity:
    _store_shadow_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot)
    if shadow_light_idx.shape[0] > 1 and idx < shadow_light_idx.shape[0]:
      shadow_light_idx[idx] = li
    if idx < sq.soft_pix_dst.shape[0]:
      sq.soft_pix_dst[idx] = pix_dst
      sq.soft_pen_param[idx] = wp.vec4(c_lum, signed_d_lit, r_l, hit_cone)


@wp.func(inline=True)
def _every_pass(
  # In:
  _sq: ShadowBatch,
) -> bool:
  """An ordinary batch takes every emission's side effects."""
  return True


@wp.func(inline=True)
def _first_window(
  # In:
  sq: BoundedShadowBatch,
) -> bool:
  """Whether lane `sq.lane` emits its first window (the pass that takes its side effects)."""
  return sq.words[event_word(sq, sq.lane, wp.static(EV_BASE))] == 0


@wp.func(inline=True)
def _window_slot(
  # Out:
  sq: BoundedShadowBatch,
) -> int:
  """Numbers one emission of lane `sq.lane`: its slot when it falls in the lane's current window
  (the window's valid count raised to it), else -1."""
  lane = sq.lane
  total = event_word(sq, lane, wp.static(EV_TOTAL))
  e = sq.words[total]
  sq.words[total] = e + 1
  j = e - sq.words[event_word(sq, lane, wp.static(EV_BASE))]
  if j < 0 or j >= sq.width:
    return -1
  sq.words[event_word(sq, lane, wp.static(EV_VALID))] = j + 1
  return lane * sq.width + j


@wp.func(inline=True)
def _store_bounded_slot(
  # Out:
  sq: BoundedShadowBatch,
  # In:
  idx: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  li: int,
):
  """Writes the shadow ray record, exact direction and light row at slot `idx`."""
  sq.ray0[idx] = wp.vec4(origin[0], origin[1], origin[2], max_dist)
  sq.weight[idx] = weight
  sq.meta[idx] = wp.vec3i(_pack_wf(worldid, flags), dst_slot, wp.cast(pack_unit(direction), wp.int32))
  w = sq.extra_base + wp.static(SLOT_WORDS) * idx
  sq.reals[w] = direction[0]
  sq.reals[w + 1] = direction[1]
  sq.reals[w + 2] = direction[2]
  sq.words[w + wp.static(SLOT_LI)] = li


@wp.func(inline=True)
def _push_shadow_ray_bounded(
  # Out:
  sq: BoundedShadowBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
):
  """`_push_shadow_ray` into the lane's window (no light row)."""
  idx = _window_slot(sq)
  if idx >= 0:
    _store_bounded_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot, -1)


@wp.func(inline=True)
def _push_shadow_ray_li_bounded(
  # Out:
  sq: BoundedShadowBatch,
  _shadow_light_idx: wp.array1d[wp.int32],
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  li: int,
):
  """`_push_shadow_ray_li` into the lane's window (with its light row)."""
  idx = _window_slot(sq)
  if idx >= 0:
    _store_bounded_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot, li)


@wp.func(inline=True)
def _push_soft_shadow_ray_li_bounded(
  # Out:
  sq: BoundedShadowBatch,
  _shadow_light_idx: wp.array1d[wp.int32],
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  li: int,
  pix_dst: int,
  c_lum: float,
  signed_d_lit: float,
  r_l: float,
  hit_cone: float,
):
  """`_push_soft_shadow_ray_li` into the lane's window."""
  idx = _window_slot(sq)
  if idx >= 0:
    _store_bounded_slot(sq, idx, origin, direction, max_dist, weight, worldid, flags, dst_slot, li)
    if idx < sq.soft_pix_dst.shape[0]:
      sq.soft_pix_dst[idx] = pix_dst
      sq.soft_pen_param[idx] = wp.vec4(c_lum, signed_d_lit, r_l, hit_cone)


@wp.func(inline=True)
def _store_shadow_slot_bounded(
  # Out:
  sq: BoundedShadowBatch,
  # In:
  _idx: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
):
  """A direct-indexed record (`_store_shadow_slot`) goes to the lane's window as well."""
  _push_shadow_ray_bounded(sq, origin, direction, max_dist, weight, worldid, flags, dst_slot)


@wp.func(inline=True)
def _clear_direct_shadow_slot_bounded(
  # Out:
  _sq: BoundedShadowBatch,
  # In:
  _slot: int,
):
  """A bounded batch has no direct-indexed slots to clear."""
  return


@wp.func(inline=True)
def _alloc_budget_row(
  # Out:
  _sq: ShadowBatch,
  bq: BudgetQueue,
) -> int:
  """A budget row for an ordinary batch's emissions."""
  return warp_atomic_alloc(bq.count)


@wp.func(inline=True)
def _alloc_budget_row_bounded(
  # Out:
  sq: BoundedShadowBatch,
  bq: BudgetQueue,
) -> int:
  """The budget row of lane `sq.lane`, its own (a lane shades one event at a time and an event
  takes one row; `bq` holds a row per lane): in its first window marked taken (EV_BUDGET 1, the
  transport resolves it after the event's last window) and its traced visibility cleared."""
  lane = sq.lane
  if _first_window(sq) and lane < bq.capacity:
    sq.words[event_word(sq, lane, wp.static(EV_BUDGET))] = 1
    sq.budget_vis[2 * lane] = wp.vec3(0.0)
    sq.budget_vis[2 * lane + 1] = wp.vec3(0.0)
  return lane


@wp.func(inline=True)
@device_generic
def _scatter_soft_shadow_hit[S](
  # Out:
  sq: S,
  # In:
  idx: int,
  weight: wp.vec3,
  vis: wp.vec3,
  t_blk: float,
):
  """Scatters one penumbra-filtered shadow ray's visibility and blocker distance into per-pixel
  buffers (`soft_accum`, `soft_pen_acc`, `soft_state_bits`)."""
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
    wf_atomic_add_vec3(sq.soft_accum, pix_dst, wp.cw_mul(weight, vis))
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


@wp.func(inline=True)
def _push_closest_ray(
  # Out:
  cb: ClosestBatch,
  # In:
  idx: int,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  world_flags: int,
  inside: int,
):
  """Stores one ray at index `idx` of `ClosestBatch`."""
  cb.ray0[idx] = wp.vec4(origin[0], origin[1], origin[2], max_dist)
  cb.direction[idx] = direction
  cb.meta[idx] = wp.vec2i(world_flags, inside)


@wp.func(inline=True)
def _push_reflect_ray(
  # Out:
  rq: ReflectQueue,
  cb: ClosestBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  weight: wp.vec3,
  unoccluded: wp.vec3,
  footprint: float,
  spread: float,
  worldid: int,
  flags: int,
  dst_slot: int,
  normal: wp.vec3,
  headlight_dir: wp.vec3,
  pixel_seed: int,
  stream: int,
):
  """Appends one glossy/clearcoat reflection ray (`RayVisibility.GLOSSY`) to `ReflectQueue` and
  `ClosestBatch`."""
  idx = warp_atomic_alloc(rq.count)
  if idx < rq.capacity and idx < cb.capacity:
    _push_closest_ray(cb, idx, origin, direction, float(MJ_MAXVAL), _pack_wf(worldid, wp.static(CL_FLAG_GLOSSY)), -1)
    rq.weight[idx] = weight
    rq.unoccluded[idx] = unoccluded
    rq.cone_spread[idx] = wp.vec2(footprint, spread)
    rq.world_flags[idx] = _pack_wf(worldid, flags)
    rq.dst_slot[idx] = dst_slot
    rq.normal_packed[idx] = pack_unit(normal)
    rq.head_packed[idx] = pack_unit(headlight_dir)
    rq.seed_stream[idx] = wp.vec2i(pixel_seed, stream)


@wp.func(inline=True)
def write_primary_surface_aovs(
  # Out:
  out: OutputArrays,
  # In:
  worldid: int,
  adr: int,
  albedo: wp.vec3,
  normal: wp.vec3,
  surf: Surface,
  emitted: wp.vec3,
):
  """Writes immediate primary surface AOVs (direct/indirect/shadow finish in Stage 4)."""
  bits, half = out.bits, out.half
  if out_on(bits, wp.static(OUT_ALBEDO)):
    put3(out, out_half(half, wp.static(OUT_ALBEDO)), out.table.albedo, out.table.albedo16, worldid, adr, albedo)
  if out_on(bits, wp.static(first_hit.OUT_NORMAL)):
    put3(out, out_half(half, wp.static(first_hit.OUT_NORMAL)), out.table.normal, out.table.normal16, worldid, adr, normal)
  if out_on(bits, wp.static(OUT_ROUGHNESS)):
    put1(
      out,
      out_half(half, wp.static(OUT_ROUGHNESS)),
      out.table.roughness,
      out.table.roughness16,
      worldid,
      adr,
      surf.perceptual_roughness,
    )
  if out_on(bits, wp.static(OUT_METALLIC)):
    put1(
      out,
      out_half(half, wp.static(OUT_METALLIC)),
      out.table.metallic,
      out.table.metallic16,
      worldid,
      adr,
      surf.metallic,
    )
  if out_on(bits, wp.static(OUT_EMISSION)):
    put3(
      out, out_half(half, wp.static(OUT_EMISSION)), out.table.emission, out.table.emission16, worldid, adr, emitted
    )


@wp.func(inline=True)
def _push_layer_ray(
  # Out:
  lq: LayerQueue,
  cb: ClosestBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  travelled: float,
  remaining: float,
  throughput: float,
  tint: wp.vec3,
  footprint: float,
  spread: float,
  headlight_dir: wp.vec3,
  pixel_seed: int,
  stream: int,
  worldid: int,
  dst_slot: int,
  inside: int,
  layers_counted: int,
  medium: layer.MediumStack,
  flags: int = 0,
):
  """Appends one translucent continuation layer to `LayerQueue` and `ClosestBatch` (`flags`:
  `LAYER_FLAG_*` and the ray's kind at `LAYER_KIND_SHIFT`, which it is traced as)."""
  idx = warp_atomic_alloc(lq.count)
  if idx < lq.capacity and idx < cb.capacity:
    trace_flags = kind_flags(flags_kind(flags, wp.static(LAYER_KIND_SHIFT)), wp.static(CL_KIND_SHIFT))
    _push_closest_ray(cb, idx, origin, direction, remaining, _pack_wf(worldid, trace_flags), inside)
    lq.origin[idx] = origin
    lq.direction[idx] = direction
    lq.max_dist[idx] = max_dist
    lq.travelled[idx] = travelled
    lq.throughput[idx] = throughput
    lq.tint[idx] = tint
    lq.cone_spread[idx] = wp.vec2(footprint, spread)
    lq.head_packed[idx] = pack_unit(headlight_dir)
    lq.seed_stream[idx] = wp.vec2i(pixel_seed, stream)
    lq.world_flags[idx] = _pack_wf(worldid, flags)
    lq.dst_slot[idx] = dst_slot
    lq.inside[idx] = inside
    lq.layers_counted[idx] = layers_counted
    lq.medium[idx] = medium


@wp.func(inline=True)
def _add_direct_radiance(
  # Out:
  sq: ShadowBatch,
  # In:
  dst_slot: int,
  val: wp.vec3,
  flags: int,
):
  """Adds unshadowed radiance directly to `accum_hdr` (and `accum_direct`/`accum_indirect` AOVs)."""
  if (flags & wp.static(SH_FLAG_BUDGET)) != 0:
    warp_atomic_add_vec3(sq.budget_vis, dst_slot, val)
    return
  if (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
    wf_atomic_add_f32(sq.shadow_aov, dst_slot, (val[0] + val[1] + val[2]) * wp.static(1.0 / 3.0))
    return
  warp_atomic_add_vec3(sq.accum_hdr, dst_slot, val)
  if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
    warp_atomic_add_vec3(sq.accum_direct, dst_slot, val)
  if (flags & wp.static(SH_FLAG_INDIRECT)) != 0:
    warp_atomic_add_vec3(sq.accum_indirect, dst_slot, val)


@wp.func(inline=True)
def _add_direct_radiance_bounded(
  # Out:
  sq: BoundedShadowBatch,
  # In:
  dst_slot: int,
  val: wp.vec3,
  flags: int,
):
  """`_add_direct_radiance` in the lane's first window only."""
  if not _first_window(sq):
    return
  if (flags & wp.static(SH_FLAG_BUDGET)) != 0:
    warp_atomic_add_vec3(sq.budget_vis, dst_slot, val)
    return
  if (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
    wf_atomic_add_f32(sq.shadow_aov, dst_slot, (val[0] + val[1] + val[2]) * wp.static(1.0 / 3.0))
    return
  warp_atomic_add_vec3(sq.accum_hdr, dst_slot, val)
  if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
    warp_atomic_add_vec3(sq.accum_direct, dst_slot, val)
  if (flags & wp.static(SH_FLAG_INDIRECT)) != 0:
    warp_atomic_add_vec3(sq.accum_indirect, dst_slot, val)


@wp.func(inline=True)
def _thin_shadow_origin_normal(
  # Model:
  lit: Lights,
  # In:
  light: Light,
  lobes: Lobes,
  point: wp.vec3,
  normal: wp.vec3,
  origin: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """Selects `lobes.back_origin` and `-normal` for back-lit thin-walled foliage shadow rays."""
  if not lobes.thin_walled:
    return origin, normal
  is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
  if is_area:
    al = area_lights.area_of(light)
    if wp.dot(normal, al.center - point) < 0.0 and not area_lights.above_horizon(al, point, normal):
      return lobes.back_origin, -normal
    return origin, normal
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  l, _dist, _scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
  if wp.dot(normal, l) < 0.0:
    return lobes.back_origin, -normal
  return origin, normal


@wp.func(inline=True)
def _thin_shadow_origin_normal_ld(
  # Model:
  lit: Lights,
  # In:
  light: Light,
  lobes: Lobes,
  point: wp.vec3,
  normal: wp.vec3,
  origin: wp.vec3,
  l_dir: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """Selects `lobes.back_origin` and `-normal` for back-lit foliage using pre-evaluated `l_dir`."""
  if not lobes.thin_walled:
    return origin, normal
  is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
  if is_area:
    al = area_lights.area_of(light)
    if wp.dot(normal, al.center - point) < 0.0 and not area_lights.above_horizon(al, point, normal):
      return lobes.back_origin, -normal
    return origin, normal
  if wp.dot(normal, l_dir) < 0.0:
    return lobes.back_origin, -normal
  return origin, normal


@wp.func(inline=True)
def _finite_shadow_ray(
  # In:
  light: Light,
  origin: wp.vec3,
  l_dir: wp.vec3,
) -> tuple[wp.vec3, float]:
  """Targets `light.pos` from lifted `origin` so finite shadow rays never overshoot fixtures."""
  if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
    return l_dir, wp.static(UNBOUNDED_SHADOW_DIST)
  to_t = light.pos - origin
  d = wp.length(to_t)
  if d > 1.0e-6:
    return to_t / d, d * wp.static(area_lights.SHADOW_END)
  return l_dir, 0.0


class ShadowEmitters(NamedTuple):
  """The shadow-ray emitters of the direct lighting, all writing one kind of batch
  (`make_shadow_emitters`)."""

  single_direct_shadow_ld: Callable[..., tuple[bool, wp.vec3]]
  soft_penumbra_light: Callable[..., tuple[bool, wp.vec3]]
  light_shadows_linked_ld: Callable[..., None]
  light_shadows_linked: Callable[..., None]
  light_shadows: Callable[..., None]
  single_direct_punctual_shadow: Callable[..., bool]
  punctual_shadows: Callable[..., None]
  budget_caster: Callable[..., wp.vec3]


@functools.cache
def make_shadow_emitters(bounded: bool) -> ShadowEmitters:  # noqa: C901, PLR0915 (the emitters of one batch kind)
  """The shadow-ray emitters writing a `ShadowBatch` (records allocated in turn: the wavefront
  passes') or, `bounded`, a `BoundedShadowBatch` (each lane's emissions numbered, its current
  window's written to its own slots; its immediate light, soft-filter writes and budget row taken in
  its first window only: the transport's). The light selection and shadow geometry are one code."""
  Sink = BoundedShadowBatch if bounded else ShadowBatch
  push = _push_shadow_ray_bounded if bounded else _push_shadow_ray
  push_li = _push_shadow_ray_li_bounded if bounded else _push_shadow_ray_li
  push_soft_li = _push_soft_shadow_ray_li_bounded if bounded else _push_soft_shadow_ray_li
  store_slot = _store_shadow_slot_bounded if bounded else _store_shadow_slot
  add_direct = _add_direct_radiance_bounded if bounded else _add_direct_radiance
  side = _first_window if bounded else _every_pass

  @wp.func(inline=True)
  @device_generic
  def _emit_single_direct_shadow_ld(
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    # In:
    worldid: int,
    light: Light,
    origin: wp.vec3,
    normal: wp.vec3,
    l_dir: wp.vec3,
    _dist: float,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
  ) -> tuple[bool, wp.vec3]:
    """Direct-indexed 1-caster hard shadow emission reusing pre-evaluated `(l_dir, dist)`."""
    sh_flags = base_flags
    if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
      sh_flags = sh_flags | wp.static(SH_FLAG_TRANSLUCENT)
      if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
    is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
    if is_area:
      al = area_lights.area_of(light)
      to_target = al.center - origin
      d = wp.length(to_target)
      if d > 0.0 and wp.dot(to_target, normal) <= 0.0:
        to_target = area_lights.horizon_fallback_point(al, normal) - origin
        d = wp.length(to_target)
      if d <= 0.0 or wp.dot(to_target, normal) <= 0.0:
        return False, weight
      store_slot(
        sq, dst_slot, origin, to_target / d, d * wp.static(area_lights.SHADOW_END), weight, worldid, sh_flags, dst_slot
      )
      return True, wp.vec3(0.0)
    sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
    if max_d <= 0.0:
      return False, weight
    store_slot(sq, dst_slot, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot)
    return True, wp.vec3(0.0)

  @wp.func
  @device_generic
  def _emit_soft_penumbra_light(  # noqa: C901, PLR0915 (penumbra 1/2-ray blue-noise shadow emission)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    shadow_light_idx: wp.array1d[wp.int32],
    # In:
    worldid: int,
    light: Light,
    li: int,
    normal: wp.vec3,
    origin: wp.vec3,
    l_dir: wp.vec3,
    c: wp.vec3,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
    pix_dst: int,
    px: int,
    py: int,
    tframe: int,
    hit_cone: float,
  ) -> tuple[bool, wp.vec3]:
    """Emits 1- or 2-ray IGN blue-noise penumbra shadow rays for one soft light (`area`, `sun_disc`,
    or finite-radius punctual). Returns `(handled, immediate_add)`."""
    area_on = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    is_area = area_on and light.shape != wp.static(area_lights.SHAPE_NONE)
    is_dir = (not is_area) and light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
    is_soft = is_area or (is_dir and geo.rt.sun_disc != 0 and light.radius > 0.0) or ((not is_dir) and light.radius > 0.0)
    if not is_soft:
      return False, wp.vec3(0.0)

    al = area_lights.area_of(light) if is_area else area_lights.AreaLight()
    u0, u1 = shadow_penumbra.ign_blue_noise_uv(px, py, li, tframe)
    c_lum = wp.max(color.luminance(c), 1.0e-6)
    do1, d1, md1, dlit1, rl1, w1 = shadow_penumbra.soft_sample_ray(
      area_on, is_area, is_dir, light, al, origin, normal, l_dir, u0, u1
    )
    do2 = bool(False)
    d2 = l_dir
    md2 = float(0.0)
    dlit2 = float(0.0)
    rl2 = float(0.0)
    w2 = float(0.0)
    if sq.soft_filter == 2:
      u0s = u0 + 0.5
      u1s = u1 + 0.5
      do2, d2, md2, dlit2, rl2, w2 = shadow_penumbra.soft_sample_ray(
        area_on, is_area, is_dir, light, al, origin, normal, l_dir, u0s - wp.floor(u0s), u1s - wp.floor(u1s)
      )

    if side(sq):
      sq.soft_unsh[pix_dst] = sq.soft_unsh[pix_dst] + c
    if side(sq):
      sq.soft_state_bits[pix_dst] = sq.soft_state_bits[pix_dst] | wp.uint32(shadow_penumbra.SOFT_BIT_ANY)

    sh_flags = base_flags | wp.static(SH_FLAG_SOFT)
    if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
      sh_flags = sh_flags | wp.static(SH_FLAG_TRANSLUCENT)
      if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
    is_budget = (base_flags & wp.static(SH_FLAG_BUDGET)) != 0

    imm_add = wp.vec3(0.0)
    w_tot = w1 + w2
    if w_tot > 0.0:
      inv_w = 1.0 / w_tot
      if w1 > 0.0:
        ws1 = weight * (w1 * inv_w)
        if do1:
          push_soft_li(
            sq,
            shadow_light_idx,
            origin,
            d1,
            md1,
            ws1,
            worldid,
            sh_flags,
            dst_slot,
            li,
            pix_dst,
            c_lum,
            -1.0 if is_dir else dlit1,
            rl1,
            hit_cone,
          )
        else:
          if is_budget:
            add_direct(sq, dst_slot, ws1, base_flags)
          else:
            imm_add += ws1
          if side(sq):
            sq.soft_accum[pix_dst] = sq.soft_accum[pix_dst] + ws1
          if side(sq):
            sq.soft_state_bits[pix_dst] = sq.soft_state_bits[pix_dst] | wp.uint32(shadow_penumbra.SOFT_BIT_LIT)
      if sq.soft_filter == 2 and w2 > 0.0:
        ws2 = weight * (w2 * inv_w)
        if do2:
          push_soft_li(
            sq,
            shadow_light_idx,
            origin,
            d2,
            md2,
            ws2,
            worldid,
            sh_flags,
            dst_slot,
            li,
            pix_dst,
            c_lum,
            -1.0 if is_dir else dlit2,
            rl2,
            hit_cone,
          )
        else:
          if is_budget:
            add_direct(sq, dst_slot, ws2, base_flags)
          else:
            imm_add += ws2
          if side(sq):
            sq.soft_accum[pix_dst] = sq.soft_accum[pix_dst] + ws2
          if side(sq):
            sq.soft_state_bits[pix_dst] = sq.soft_state_bits[pix_dst] | wp.uint32(shadow_penumbra.SOFT_BIT_LIT)
      return True, imm_add

    if is_area:
      to_fb = area_lights.horizon_fallback_point(al, normal) - origin
      d_fb = wp.length(to_fb)
      if d_fb > 1.0e-6 and wp.dot(to_fb, normal) > 0.0:
        push_soft_li(
          sq,
          shadow_light_idx,
          origin,
          to_fb / d_fb,
          d_fb * wp.static(area_lights.SHADOW_END),
          weight,
          worldid,
          sh_flags,
          dst_slot,
          li,
          pix_dst,
          0.0,
          d_fb,
          0.5 * (al.half[0] + al.half[1]),
          hit_cone,
        )
        return True, imm_add

    if is_budget:
      add_direct(sq, dst_slot, weight, base_flags)
    else:
      imm_add += weight
    if side(sq):
      sq.soft_accum[pix_dst] = sq.soft_accum[pix_dst] + weight
    if side(sq):
      sq.soft_state_bits[pix_dst] = sq.soft_state_bits[pix_dst] | wp.uint32(shadow_penumbra.SOFT_BIT_LIT)
    return True, imm_add

  @wp.func
  @device_generic
  def _emit_light_shadows_linked_ld[G: OptixFields](  # noqa: C901, PLR0915  # handles all light kinds and sampling modes + linking
    # Model:
    geo: G,
    lit: Lights,
    # Out:
    sq: Sink,
    shadow_light_idx: wp.array1d[wp.int32],
    # In:
    worldid: int,
    light: Light,
    li: int,
    normal: wp.vec3,
    origin: wp.vec3,
    l_dir: wp.vec3,
    _dist: float,
    seed: int,
    stream: int,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
  ):
    """Emits shadow rays for one light `li` using pre-evaluated punctual `(l_dir, dist)`."""
    sh_flags = base_flags
    if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
      sh_flags = sh_flags | wp.static(SH_FLAG_TRANSLUCENT)
      if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
    is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
    if is_area:
      al = area_lights.area_of(light)
      count = wp.max(geo.rt.shadow_samples, 1)
      centre = count == 1
      is_rect = al.shape == wp.static(area_lights.SHAPE_RECT)
      base_v = al.center - origin
      r_ax = al.axis_x * al.half[0]
      r_ay = al.axis_y * al.half[1]
      d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
      pattern = wp.vec3i(0)
      if not centre:
        pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, count)
      if centre:
        to_target = base_v
        d = wp.length(to_target)
        if d > 0.0 and wp.dot(to_target, normal) <= 0.0:
          to_target = area_lights.horizon_fallback_point(al, normal) - origin
          d = wp.length(to_target)
        if d <= 0.0 or wp.dot(to_target, normal) <= 0.0:
          add_direct(sq, dst_slot, weight, base_flags)
        else:
          push_li(
            sq,
            shadow_light_idx,
            origin,
            to_target / d,
            d * wp.static(area_lights.SHADOW_END),
            weight,
            worldid,
            sh_flags,
            dst_slot,
            li,
          )
        return
      wsum = float(0.0)
      for k in range(count):
        u = area_lights.pattern_point(pattern, k)
        to_target = (
          base_v + r_ax * (2.0 * u[0] - 1.0) + r_ay * (2.0 * u[1] - 1.0)
          if is_rect
          else area_lights.sample_curved(al, origin, u) - origin
        )
        d2 = wp.dot(to_target, to_target)
        if d2 <= 0.0:
          wsum += 1.0
        else:
          d = wp.sqrt(d2)
          w_cos = wp.dot(to_target / d, normal)
          if w_cos > 0.0:
            if is_rect:
              s_d = d2_ref / wp.max(d2, 1.0e-12)
              wsum += w_cos * s_d * wp.sqrt(s_d)
            else:
              wsum += w_cos
      if wsum <= 0.0:
        to_fb = area_lights.horizon_fallback_point(al, normal) - origin
        d_fb = wp.length(to_fb)
        if d_fb > 0.0 and wp.dot(to_fb, normal) > 0.0:
          push_li(
            sq,
            shadow_light_idx,
            origin,
            to_fb / d_fb,
            d_fb * wp.static(area_lights.SHADOW_END),
            weight,
            worldid,
            sh_flags,
            dst_slot,
            li,
          )
        else:
          add_direct(sq, dst_slot, weight, base_flags)
        return
      inv_w = 1.0 / wsum
      for k in range(count):
        u = area_lights.pattern_point(pattern, k)
        to_target = (
          base_v + r_ax * (2.0 * u[0] - 1.0) + r_ay * (2.0 * u[1] - 1.0)
          if is_rect
          else area_lights.sample_curved(al, origin, u) - origin
        )
        d2 = wp.dot(to_target, to_target)
        if d2 <= 0.0:
          add_direct(sq, dst_slot, weight * inv_w, base_flags)
        else:
          d = wp.sqrt(d2)
          ray_d = to_target / d
          w_cos = wp.dot(ray_d, normal)
          if w_cos > 0.0:
            ray_w = w_cos
            if is_rect:
              s_d = d2_ref / wp.max(d2, 1.0e-12)
              ray_w = w_cos * s_d * wp.sqrt(s_d)
            push_li(
              sq,
              shadow_light_idx,
              origin,
              ray_d,
              d * wp.static(area_lights.SHADOW_END),
              weight * (ray_w * inv_w),
              worldid,
              sh_flags,
              dst_slot,
              li,
            )
      return

    # Punctual light: directional or point/spot/cosine (reuses pre-evaluated l_dir & dist).
    if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
      hard = geo.rt.sun_disc == 0 or light.radius <= 0.0
      nsample = int(1)
      if not hard:
        nsample = wp.max(geo.rt.shadow_samples, 1)
      if hard:
        push_li(sq, shadow_light_idx, origin, l_dir, wp.static(UNBOUNDED_SHADOW_DIST), weight, worldid, sh_flags, dst_slot, li)
        return
      one_minus_cos = 1.0 - wp.cos(light.radius)
      t1, t2 = texture.orthonormal_basis(l_dir)
      pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, nsample)
      w_s = weight * (1.0 / float(nsample))
      for k in range(nsample):
        u = area_lights.pattern_point(pattern, k)
        if nsample == 1:
          u = wp.vec2(0.0)
        cos_t = 1.0 - u[0] * one_minus_cos
        sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
        phi = wp.static(2.0 * wp.pi) * u[1]
        d_ray = l_dir * cos_t + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * sin_t
        if wp.dot(d_ray, normal) > 0.0:
          push_li(sq, shadow_light_idx, origin, d_ray, wp.static(UNBOUNDED_SHADOW_DIST), w_s, worldid, sh_flags, dst_slot, li)
      return

    # Point / spot / cosine punctual light.
    hard = geo.rt.shadow_samples <= 1 or light.radius <= 0.0
    if hard:
      sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
      if max_d <= 0.0:
        add_direct(sq, dst_slot, weight, base_flags)
        return
      push_li(sq, shadow_light_idx, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot, li)
      return
    nsample = wp.max(geo.rt.shadow_samples, 1)
    axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l_dir)
    t1, t2 = texture.orthonormal_basis(axis)
    pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, nsample)
    valid_n = int(0)
    for k in range(nsample):
      u = area_lights.pattern_point(pattern, k)
      r = light.radius * wp.sqrt(u[0])
      phi = wp.static(2.0 * wp.pi) * u[1]
      to_target = light.pos + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * r - origin
      d = wp.length(to_target)
      if d <= 0.0 or wp.dot(to_target, normal) > 0.0:
        valid_n += 1
    if valid_n <= 0:
      sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
      if max_d <= 0.0 or wp.dot(sh_dir, normal) <= 0.0:
        add_direct(sq, dst_slot, weight, base_flags)
      else:
        push_li(sq, shadow_light_idx, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot, li)
      return
    w_s = weight * (1.0 / float(valid_n))
    for k in range(nsample):
      u = area_lights.pattern_point(pattern, k)
      r = light.radius * wp.sqrt(u[0])
      phi = wp.static(2.0 * wp.pi) * u[1]
      to_target = light.pos + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * r - origin
      d = wp.length(to_target)
      if d <= 0.0:
        add_direct(sq, dst_slot, w_s, base_flags)
      elif wp.dot(to_target, normal) > 0.0:
        push_li(
          sq,
          shadow_light_idx,
          origin,
          to_target / d,
          d * wp.static(area_lights.SHADOW_END),
          w_s,
          worldid,
          sh_flags,
          dst_slot,
          li,
        )

  @wp.func
  @device_generic
  def _emit_light_shadows_linked[G: OptixFields](
    # Model:
    geo: G,
    lit: Lights,
    # Out:
    sq: Sink,
    shadow_light_idx: wp.array1d[wp.int32],
    # In:
    worldid: int,
    light: Light,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    seed: int,
    stream: int,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
  ):
    """Emits shadow rays for one light `li`, evaluating punctual `(l, dist)` on demand."""
    is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
    l_dir = wp.vec3(0.0)
    dist = float(0.0)
    if not is_area:
      spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
      l_dir, dist, _scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
    _emit_light_shadows_linked_ld(
      geo,
      lit,
      sq,
      shadow_light_idx,
      worldid,
      light,
      li,
      normal,
      origin,
      l_dir,
      dist,
      seed,
      stream,
      weight,
      dst_slot,
      base_flags,
    )

  @wp.func
  @device_generic
  def _emit_light_shadows[G: OptixFields](
    # Model:
    geo: G,
    lit: Lights,
    # Out:
    sq: Sink,
    # In:
    worldid: int,
    light: Light,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    seed: int,
    stream: int,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
  ):
    """Emits all shadow rays for one light `li` without `shadow_light_idx` tracking."""
    _emit_light_shadows_linked(
      geo, lit, sq, sq.count, worldid, light, li, point, normal, origin, seed, stream, weight, dst_slot, base_flags
    )

  @wp.func(inline=True)
  @device_generic
  def _emit_single_direct_punctual_shadow(
    # Model:
    geo: WavefrontGeo,
    # Out:
    sq: Sink,
    # In:
    worldid: int,
    light: Light,
    origin: wp.vec3,
    l_dir: wp.vec3,
    _dist: float,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
  ) -> bool:
    """Direct-indexed 1-caster hard punctual shadow emission reusing pre-evaluated
    `(l_dir, dist)`."""
    sh_flags = base_flags
    if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
      sh_flags = sh_flags | wp.static(SH_FLAG_TRANSLUCENT)
      if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
    sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
    if max_d <= 0.0:
      return False
    store_slot(sq, dst_slot, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot)
    return True

  @wp.func
  @device_generic
  def _emit_punctual_shadows(  # noqa: C901 (directional + finite hard/soft horizon-tested shadow emission)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    # In:
    worldid: int,
    light: Light,
    li: int,
    normal: wp.vec3,
    origin: wp.vec3,
    l_dir: wp.vec3,
    _dist: float,
    seed: int,
    stream: int,
    weight: wp.vec3,
    dst_slot: int,
    base_flags: int,
  ):
    """Emits shadow rays for one punctual light reusing pre-evaluated `(l_dir, dist)`."""
    sh_flags = base_flags
    if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
      sh_flags = sh_flags | wp.static(SH_FLAG_TRANSLUCENT)
      if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
    if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
      hard = geo.rt.sun_disc == 0 or light.radius <= 0.0
      if hard:
        push(sq, origin, l_dir, wp.static(UNBOUNDED_SHADOW_DIST), weight, worldid, sh_flags, dst_slot)
        return
      nsample = wp.max(geo.rt.shadow_samples, 1)
      one_minus_cos = 1.0 - wp.cos(light.radius)
      t1, t2 = texture.orthonormal_basis(l_dir)
      pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, nsample)
      w_s = weight * (1.0 / float(nsample))
      for k in range(nsample):
        u = area_lights.pattern_point(pattern, k)
        if nsample == 1:
          u = wp.vec2(0.0)
        cos_t = 1.0 - u[0] * one_minus_cos
        sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
        phi = wp.static(2.0 * wp.pi) * u[1]
        d_ray = l_dir * cos_t + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * sin_t
        if wp.dot(d_ray, normal) > 0.0:
          push(sq, origin, d_ray, wp.static(UNBOUNDED_SHADOW_DIST), w_s, worldid, sh_flags, dst_slot)
      return

    hard = geo.rt.shadow_samples <= 1 or light.radius <= 0.0
    if hard:
      sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
      if max_d <= 0.0:
        add_direct(sq, dst_slot, weight, base_flags)
        return
      push(sq, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot)
      return
    nsample = wp.max(geo.rt.shadow_samples, 1)
    axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l_dir)
    t1, t2 = texture.orthonormal_basis(axis)
    pattern = area_lights.pattern_of(seed, stream, lit.nlight, li, nsample)
    valid_n = int(0)
    for k in range(nsample):
      u = area_lights.pattern_point(pattern, k)
      r = light.radius * wp.sqrt(u[0])
      phi = wp.static(2.0 * wp.pi) * u[1]
      to_target = light.pos + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * r - origin
      d = wp.length(to_target)
      if d <= 0.0 or wp.dot(to_target, normal) > 0.0:
        valid_n += 1
    if valid_n <= 0:
      sh_dir, max_d = _finite_shadow_ray(light, origin, l_dir)
      if max_d <= 0.0 or wp.dot(sh_dir, normal) <= 0.0:
        add_direct(sq, dst_slot, weight, base_flags)
      else:
        push(sq, origin, sh_dir, max_d, weight, worldid, sh_flags, dst_slot)
      return
    w_s = weight * (1.0 / float(valid_n))
    for k in range(nsample):
      u = area_lights.pattern_point(pattern, k)
      r = light.radius * wp.sqrt(u[0])
      phi = wp.static(2.0 * wp.pi) * u[1]
      to_target = light.pos + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * r - origin
      d = wp.length(to_target)
      if d <= 0.0:
        add_direct(sq, dst_slot, w_s, base_flags)
      elif wp.dot(to_target, normal) > 0.0:
        push(sq, origin, to_target / d, d * wp.static(area_lights.SHADOW_END), w_s, worldid, sh_flags, dst_slot)

  @wp.func(inline=True)
  @device_generic
  def _emit_budget_caster(
    geo: WavefrontGeo,
    lit: Lights,
    sq: Sink,
    shadow_light_idx: wp.array1d[wp.int32],
    worldid: int,
    lobes: Lobes,
    t_li: int,
    t_c: wp.vec3,
    target_w: wp.vec3,
    target_dst: int,
    target_flags: int,
    dst_slot: int,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    seed: int,
    stream: int,
    filt_on: bool,
    soft_px: int,
    soft_py: int,
    soft_tf: int,
    soft_cone: float,
  ) -> wp.vec3:
    """Emits soft-penumbra or linked shadow rays for one top-K budgeted caster."""
    t_light = punctual.fetch(lit, worldid, t_li)
    sh_org, sh_n = _thin_shadow_origin_normal(lit, t_light, lobes, point, normal, origin)
    soft_handled = bool(False)
    soft_imm = wp.vec3(0.0)
    if filt_on:
      t_l_dir = wp.vec3(0.0)
      if not ((lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and t_light.shape != wp.static(area_lights.SHAPE_NONE)):
        t_l_dir, _td, _ts = punctual.eval_light(
          t_light, (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0, point, lit.falloff_floor
        )
      soft_handled, soft_imm = _emit_soft_penumbra_light(
        geo,
        lit,
        sq,
        shadow_light_idx,
        worldid,
        t_light,
        t_li,
        sh_n,
        sh_org,
        t_l_dir,
        t_c,
        target_w,
        target_dst,
        target_flags,
        dst_slot,
        soft_px,
        soft_py,
        soft_tf,
        soft_cone,
      )
    if not soft_handled:
      _emit_light_shadows_linked(
        geo,
        lit,
        sq,
        shadow_light_idx,
        worldid,
        t_light,
        t_li,
        point,
        sh_n,
        sh_org,
        seed,
        stream,
        target_w,
        target_dst,
        target_flags,
      )
    return soft_imm if soft_handled else wp.vec3(0.0)

  return ShadowEmitters(
    single_direct_shadow_ld=_emit_single_direct_shadow_ld,
    soft_penumbra_light=_emit_soft_penumbra_light,
    light_shadows_linked_ld=_emit_light_shadows_linked_ld,
    light_shadows_linked=_emit_light_shadows_linked,
    light_shadows=_emit_light_shadows,
    single_direct_punctual_shadow=_emit_single_direct_punctual_shadow,
    punctual_shadows=_emit_punctual_shadows,
    budget_caster=_emit_budget_caster,
  )


_EMITTERS = make_shadow_emitters(False)
_emit_single_direct_shadow_ld = _EMITTERS.single_direct_shadow_ld
_emit_soft_penumbra_light = _EMITTERS.soft_penumbra_light
_emit_light_shadows_linked_ld = _EMITTERS.light_shadows_linked_ld
_emit_light_shadows_linked = _EMITTERS.light_shadows_linked
_emit_light_shadows = _EMITTERS.light_shadows
_emit_single_direct_punctual_shadow = _EMITTERS.single_direct_punctual_shadow
_emit_punctual_shadows = _EMITTERS.punctual_shadows
_emit_budget_caster = _EMITTERS.budget_caster


@wp.func
@device_generic
def _noop_visibility[G: GeometryFields](
  # Model:
  _geo: G,
  # In:
  _worldid: int,
  _light: Light,
  _origin: wp.vec3,
  _normal: wp.vec3,
  _l: wp.vec3,
  _dist: float,
  _seed: int,
  _stream: int,
  _nlight: int,
  _li: int,
) -> wp.vec3:
  """Unused visibility placeholder for `make_area_evaluators` (Wavefront queues shadow rays)."""
  return wp.vec3(1.0)


@wp.func
@device_generic
def _noop_shadow_pass[G: GeometryFields](
  # Model:
  _geo: G,
  # In:
  _worldid: int,
  _origin: wp.vec3,
  _l: wp.vec3,
  _max_dist: float,
) -> wp.vec3:
  """Unused shadow-pass placeholder for `make_area_evaluators`."""
  return wp.vec3(1.0)


@wp.func(inline=True)
def _optics_row(geo: WavefrontGeo, worldid: int, instance_id: int) -> int:
  """Runtime per-world or static optics row index (supports `world_optics` without recompile)."""
  ninst = geo.instance_type.shape[0]
  if geo.instance_twosided.shape[0] > ninst:
    return world_entry(ninst, worldid, instance_id)
  return instance_id


@wp.func(inline=True)
def _optics_hit(geo: WavefrontGeo, worldid: int, hit: Hit) -> Hit:
  """Hit with `instance_id` mapped to the world's optics row when `world_optics` is active."""
  ninst = geo.instance_type.shape[0]
  if geo.instance_twosided.shape[0] > ninst:
    return world_hit(hit, ninst, worldid)
  return hit


@wp.func(inline=True)
def _in_solid_rt(geo: WavefrontGeo, optics: wp.array2d[wp.vec4], worldid: int, instance: int) -> bool:
  """Whether `instance` is a solid glass analytic primitive (runtime `world_optics` safe)."""
  gtype = geo.instance_type[instance]
  if gtype < int(ShapeType.SPHERE) or gtype > int(ShapeType.BOX):
    return False
  row = _optics_row(geo, worldid, instance)
  return optics[row, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)] > 0.0


@wp.func(inline=True)
@device_generic
def _wf_layer_count[P: ParamsFields](p: P, bits: int, bits2: int) -> int:
  """Runtime translucent layer loop bound matching `pixel._make_layer_count`."""
  if (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
    if (bits & wp.static(toggles.CLASS_GLASS)) != 0:
      return 2 * p.max_layers + 1
    return p.max_layers + 1
  return 1


@wp.func(inline=True)
@device_generic
def _wf_medium_priority[M: MaterialTables](
  # Model:
  geo: WavefrontGeo,
  mats: M,
  # In:
  worldid: int,
  instance_id: int,
) -> int:
  """Nested dielectric priority of `instance_id`'s material (0 when `surface_ext` is absent)."""
  if mats.surface_ext.shape[0] <= 0 or instance_id < 0:
    return 0
  mat_id = batched(geo.instance_material, worldid, instance_id)
  if mat_id < 0 or mat_id >= mats.surface_ext.shape[1]:
    return 0
  return mats.surface_ext[worldid % mats.surface_ext.shape[0], mat_id].medium_priority


@wp.func(inline=True)
def _wf_track_inside(
  # Model:
  geo: WavefrontGeo,
  # In:
  worldid: int,
  inside: int,
  hit: Hit,
  direction: wp.vec3,
  medium: layer.MediumStack,
) -> int:
  """Tracks the solid-glass primitive instance the ray continues inside
  (`pixel._make_glass_steps`)."""
  if (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
    if wp.dot(hit.normal, direction) < 0.0:
      return hit.instance_id
    _ior, _sigma, _prio, active_inst = layer.active_medium(medium)
    if active_inst < 0:
      return -1
    ninst = geo.instance_type.shape[0]
    if geo.instance_twosided.shape[0] > ninst:
      return active_inst - worldid * ninst
    return active_inst
  return inside


@wp.func(inline=True)
@device_generic
def _wf_smooth_exit_normal[M: MaterialTables](
  # Model:
  mats: M,
  # In:
  hit: Hit,
  gmat: wp.mat33,
) -> wp.vec3:
  """Viewer-oriented smooth shading normal on a solid dielectric exit hit (`hit.normal` points
  outward along `direction`, so `-hit.normal` faces the viewer)."""
  fallback = -hit.normal
  if hit.mesh_id < 0 or hit.mesh_id >= mats.mesh_adr.shape[0]:
    return fallback
  nadr = mats.mesh_adr[hit.mesh_id].normal
  if nadr < 0:
    return fallback
  if wp.abs(wp.determinant(gmat)) <= 1.0e-12:
    return fallback
  gmat_t = wp.transpose(gmat)
  ln = gmat_t @ fallback
  if wp.length_sq(ln) <= 1.0e-12:
    return fallback
  local_normal = wp.normalize(ln)
  face_adr = mats.mesh_adr[hit.mesh_id].face + hit.face_id
  b0 = hit.bary_u
  b1 = hit.bary_v
  b2 = 1.0 - b0 - b1
  n0, n1, n2, _side = shape_normal._corner_normals(mats, nadr, face_adr, b0, b1, b2, local_normal)
  sh_sum = n0 * b0 + n1 * b1 + n2 * b2
  if wp.length_sq(sh_sum) <= 1.0e-12:
    return fallback
  shading = wp.normalize(sh_sum)
  inv_t = wp.transpose(wp.inverse(gmat))
  world_n = inv_t @ shading
  if wp.length_sq(world_n) <= 1.0e-12:
    return fallback
  return wp.normalize(world_n)


@wp.func
def _wf_blend_glass(
  # Model:
  optics: wp.array2d[wp.vec4],
  # In:
  throughput: float,
  tint: wp.vec3,
  cover: layer.Coverage,
  direction: wp.vec3,
  opt_hit: Hit,
  spread: float,
  medium: layer.MediumStack,
  priority: int,
  shading_normal: wp.vec3,
) -> tuple[wp.vec3, float, wp.vec3, wp.vec3, float, int, layer.MediumStack]:
  """Out-of-line solid glass refraction + nested dielectric step using smooth `shading_normal`
  (guarded by the geometric hemisphere of `opt_hit.normal`)."""
  if opt_hit.instance_id < 0:
    scale = tint * throughput
    next_t = throughput * (1.0 - cover.opacity) * (1.0 - cover.reflected)
    next_tint = wp.cw_mul(tint, cover.color)
    return scale, next_t, next_tint, direction, spread, 1, medium
  row = optics[opt_hit.instance_id, wp.static(ROW_MEDIUM)]
  ior_hit = row[wp.static(MEDIUM_IOR)]
  sigma_hit = wp.vec3(row[0], row[1], row[2])
  exiting = layer.leaves_solid(optics, opt_hit.instance_id, opt_hit.normal, direction)
  counted = wp.where(exiting, 0, 1)
  if exiting:
    if medium.inst0 != opt_hit.instance_id and medium.inst1 != opt_hit.instance_id:
      dist = opt_hit.dist
      tint = wp.cw_mul(tint, wp.vec3(wp.exp(-row[0] * dist), wp.exp(-row[1] * dist), wp.exp(-row[2] * dist)))
  n_in, _s_in, _p_in, _i_in = layer.active_medium(medium)
  # Orient viewer-facing `shading_normal` outward to match `opt_hit.normal`, preserving entering/
  # exiting classification and falling back to geometric `opt_hit.normal` if smooth flips side.
  n_smooth = wp.where(exiting, -shading_normal, shading_normal)
  geo_dot = wp.dot(opt_hit.normal, direction)
  sm_dot = wp.dot(n_smooth, direction)
  use_smooth = wp.dot(n_smooth, opt_hit.normal) > 0.0 and (geo_dot * sm_dot > 0.0)
  n_opt = wp.where(use_smooth, n_smooth, opt_hit.normal)
  next_medium, next_dir, next_spread, is_real, is_tir = layer.nested_dielectric_step_tir(
    medium, opt_hit.instance_id, ior_hit, sigma_hit, priority, n_opt, cover.roughness, direction, spread
  )
  if is_real and use_smooth and (wp.dot(n_opt, next_dir) * wp.dot(opt_hit.normal, next_dir)) <= 0.0:
    n_opt = opt_hit.normal
    next_medium, next_dir, next_spread, is_real, is_tir = layer.nested_dielectric_step_tir(
      medium, opt_hit.instance_id, ior_hit, sigma_hit, priority, opt_hit.normal, cover.roughness, direction, spread
    )
  if not is_real:
    return wp.vec3(0.0), throughput, tint, next_dir, next_spread, 0, next_medium
  if is_tir:
    return wp.vec3(0.0), throughput, tint, next_dir, next_spread, counted, next_medium
  n_out, _s_out, _p_out, next_inst = layer.active_medium(next_medium)
  # Mean single-transit Beer-Lambert transmittance inside the exiting solid (1.0 for clear glass):
  # feeds `brdf.solid_exit_transmittance` so multi-bounce internal reflection conserves energy
  # without spawning a secondary internal ray tree.
  a_avg = wp.float32(1.0)
  if exiting:
    dist_m = wp.max(opt_hit.dist, 0.0)
    a_avg = (
      wp.exp(-sigma_hit[0] * dist_m) + wp.exp(-sigma_hit[1] * dist_m) + wp.exp(-sigma_hit[2] * dist_m)
    ) * wp.static(1.0 / 3.0)
  if exiting and next_inst >= 0:
    if wp.dot(opt_hit.normal, next_dir) < 0.0:
      return wp.vec3(0.0), throughput, tint, next_dir, next_spread, counted, next_medium
    r0 = (n_in - n_out) / wp.max(n_in + n_out, 1.0e-4)
    r0 = r0 * r0
    cosi = wp.clamp(wp.dot(n_opt, direction), 0.0, 1.0)
    eta_rel = n_in / wp.max(n_out, 1.0e-4)
    cos_f = cosi
    if eta_rel > 1.0:
      cos_f = wp.sqrt(wp.max(1.0 - eta_rel * eta_rel * (1.0 - cosi * cosi), 0.0))
    om = 1.0 - cos_f
    f_rel = r0 + (1.0 - r0) * (om * om * om * om * om)
    next_t = throughput * brdf.solid_exit_transmittance(f_rel, a_avg)
    return wp.vec3(0.0), next_t, tint, next_dir, next_spread, counted, next_medium
  scale = wp.where(exiting, wp.vec3(0.0), tint * throughput)
  exit_t = wp.where(exiting, brdf.solid_exit_transmittance(cover.reflected, a_avg), 1.0 - cover.reflected)
  next_t = throughput * wp.where(exiting, 1.0, 1.0 - cover.opacity) * exit_t
  next_tint = wp.where(exiting, tint, wp.cw_mul(tint, cover.color))
  return scale, next_t, next_tint, next_dir, next_spread, counted, next_medium


@wp.func
def _wf_blend_smooth(
  # Model:
  optics: wp.array2d[wp.vec4],
  # In:
  bits: int,
  switches: int,
  bits2: int,
  throughput: float,
  tint: wp.vec3,
  cover: layer.Coverage,
  direction: wp.vec3,
  opt_hit: Hit,
  spread: float,
  medium: layer.MediumStack,
  priority: int,
  shading_normal: wp.vec3,
) -> tuple[wp.vec3, float, wp.vec3, wp.vec3, float, int, layer.MediumStack]:
  """Computes `(layer_scale, next_throughput, next_tint, next_dir, next_spread, counted,
  next_medium)` matching `pixel._make_blend` with 2-slot priority nested dielectrics and smooth
  normal refraction."""
  if (switches & wp.static(toggles.TRANSPARENCY)) != 0 and (bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
    if (bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
      solid = (bits & wp.static(toggles.CLASS_GLASS)) != 0
      if solid:
        tint = layer.medium_absorb(medium, opt_hit.dist, tint)
        if cover.specular_only and opt_hit.instance_id >= 0:
          return _wf_blend_glass(
            optics, throughput, tint, cover, direction, opt_hit, spread, medium, priority, shading_normal
          )
      if not cover.specular_only:
        scale = tint * (throughput * cover.opacity)
        next_t = throughput * (1.0 - cover.opacity)
        return scale, next_t, tint, direction, spread, 1, medium
      scale = tint * throughput
      next_t = throughput * (1.0 - cover.opacity) * (1.0 - cover.reflected)
      next_tint = wp.cw_mul(tint, cover.color)
      return scale, next_t, next_tint, direction, spread, 1, medium
    scale = wp.vec3(throughput * cover.opacity)
    return scale, throughput * (1.0 - cover.opacity), tint, direction, spread, 1, medium
  return wp.vec3(1.0), 0.0, tint, direction, spread, 1, medium


@wp.kernel(enable_backward=False)
def reset_queues_kernel(
  # Out:
  sq_count: wp.array1d[wp.int32],
  rq_count: wp.array1d[wp.int32],
  lq_a_count: wp.array1d[wp.int32],
  lq_b_count: wp.array1d[wp.int32],
  bq_count: wp.array1d[wp.int32],
):
  """Zeroes all per-chunk queue counters on the device (zero D2H syncs; CUDA-graph-capturable)."""
  sq_count[0] = 0
  rq_count[0] = 0
  lq_a_count[0] = 0
  lq_b_count[0] = 0
  bq_count[0] = 0


@wp.kernel(enable_backward=False)
def reset_counter_kernel(
  # Out:
  count: wp.array1d[wp.int32],
):
  """Zeroes a single 1-element queue counter on the device."""
  count[0] = 0


@wp.kernel(enable_backward=False)
def reset_layer_counters_kernel(
  # Out:
  sq_count: wp.array1d[wp.int32],
  lq_out_count: wp.array1d[wp.int32],
  bq_count: wp.array1d[wp.int32],
):
  """Zeroes all three Stage 3C counters in one launch."""
  sq_count[0] = 0
  lq_out_count[0] = 0
  bq_count[0] = 0


@wp.kernel(enable_backward=False)
def zero_vec3_kernel(
  # Out:
  buf: wp.array1d[wp.vec3],
):
  """Zeroes a `vec3` scratch buffer on the device."""
  i = wp.tid()
  buf[i] = wp.vec3(0.0)


@wp.kernel(enable_backward=False)
def zero_float_kernel(
  # Out:
  buf: wp.array1d[wp.float32],
):
  """Zeroes a `float32` scratch buffer on the device."""
  i = wp.tid()
  buf[i] = 0.0


@wp.kernel(enable_backward=False)
def zero_soft_chunk_kernel(
  # Out:
  soft_accum: wp.array1d[wp.vec3],
  soft_unsh: wp.array1d[wp.vec3],
  soft_pen_acc: wp.array1d[wp.vec2],
  soft_state_bits: wp.array1d[wp.uint32],
  soft_geom: wp.array1d[wp.uint32],
):
  """Zeroes all per-chunk penumbra-filter pixel accumulators in one launch."""
  i = wp.tid()
  soft_accum[i] = wp.vec3(0.0)
  soft_unsh[i] = wp.vec3(0.0)
  soft_pen_acc[i] = wp.vec2(0.0)
  soft_state_bits[i] = wp.uint32(0)
  soft_geom[i] = wp.uint32(0)


@functools.cache
def make_camera_dispatch():
  """Returns cached `(eval_primary_ray, eval_pixel_cone)` runtime camera-model dispatchers."""
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, dist_cone = primary.make_camera_rays(primary.DISTORTION)
  bundle_ray_fn, bundle_cone_fn = primary.make_camera_rays(primary.BUNDLE)

  @wp.func(inline=True)
  def eval_primary_ray(
    # Model:
    cams: Cameras,
    # In:
    cam_model: int,
    pix: camera.Pixel,
    subdiv: int,
    sx: int,
    sy: int,
  ) -> tuple[wp.vec3, wp.vec3, float, wp.vec3]:
    """Runtime camera-model primary ray dispatch (pinhole / distortion / bundle)."""
    if cam_model == wp.static(CAM_PINHOLE):
      return pinhole_ray(cams, pix, subdiv, sx, sy)
    if cam_model == wp.static(CAM_DISTORTION):
      return dist_ray(cams, pix, subdiv, sx, sy)
    return bundle_ray_fn(cams, pix, subdiv, sx, sy)

  @wp.func(inline=True)
  def eval_pixel_cone(
    # Model:
    cams: Cameras,
    # In:
    cam_model: int,
    pix: camera.Pixel,
    subdiv: wp.int32,
    sx: wp.int32,
    sy: wp.int32,
  ) -> tuple[float, float]:
    """Runtime camera-model pixel cone about the same sample as the primary ray."""
    if cam_model == wp.static(CAM_PINHOLE):
      return pinhole_cone(cams, pix, subdiv, sx, sy)
    if cam_model == wp.static(CAM_DISTORTION):
      return dist_cone(cams, pix, subdiv, sx, sy)
    return bundle_cone_fn(cams, pix)

  return eval_primary_ray, eval_pixel_cone


@functools.cache
def make_light_evaluators():
  """Returns cached `(area_eval, cam_source, hit_source, head_entries)` for `WAVEFRONT_FEATURES`."""
  f = WAVEFRONT_FEATURES
  punctual_eval = light_evaluators.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f),
    light_visibility=_noop_visibility,
    wrapped=True,
    ies=True,
    textured_lights=True,
    light_linking=True,
    bound=f.bound,
  )
  area_eval = light_evaluators.make_area_evaluators(
    punctual=punctual_eval,
    ies=True,
    bound=f.bound,
    shadow_samples=2,
    shadow_pass=_noop_shadow_pass,
    specular_weight=True,
    tinted=True,
    clearcoat=True,
    layers=(True, True, True, True),
    textured_lights=True,
    light_linking=True,
    switches=toggles.switches_of(f),
  )
  cam_source = cast(
    sources.Source[_BudgetIds],
    sources.make_source(
      nlight=RUNTIME_LIGHTS,
      culling=True,
      cap=_BUDGET_CAP,
      has_spot=True,
      ies=True,
      bound=f.bound,
      counts=sources.counts_of(f, sources.CAMERA_CAP),
    ),
  )
  hit_source = cast(
    sources.Source[_BudgetIds],
    sources.make_source(
      nlight=RUNTIME_LIGHTS,
      culling=True,
      cap=_BUDGET_CAP,
      has_spot=True,
      ies=True,
      bound=f.bound,
      counts=sources.counts_of(f, sources.HIT_CAP),
    ),
  )
  head_entries = sources.make_entries(headlight=True, bound=f.bound)
  return area_eval, cam_source, hit_source, head_entries


@functools.cache
def make_gi_light_evaluators():
  """Returns cached `(area_eval, cam_source)` for `WAVEFRONT_GI_FEATURES` (preserves clearcoat,
  drops anisotropy, fuzz, coat_normal, and coat_layer LTC/BSDF codegen for GI probe kernels)."""
  f = WAVEFRONT_GI_FEATURES
  punctual_eval = light_evaluators.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f),
    light_visibility=_noop_visibility,
    wrapped=False,
    ies=True,
    textured_lights=True,
    light_linking=True,
    bound=f.bound,
  )
  area_eval = light_evaluators.make_area_evaluators(
    punctual=punctual_eval,
    ies=True,
    bound=f.bound,
    shadow_samples=2,
    shadow_pass=_noop_shadow_pass,
    specular_weight=True,
    tinted=True,
    clearcoat=f.clearcoat,
    layers=(False, False, False, False),
    textured_lights=True,
    light_linking=True,
    switches=toggles.switches_of(f),
  )
  cam_source = cast(
    sources.Source[int],
    sources.make_source(
      nlight=RUNTIME_LIGHTS,
      culling=True,
      cap=0,
      has_spot=True,
      ies=True,
      bound=f.bound,
      counts=sources.STATIC,
    ),
  )
  return area_eval, cam_source


@functools.cache
def _make_fast_punctual_helpers():
  """Shared punctual + headlight evaluators for `WAVEFRONT_FAST_FEATURES`."""
  f = WAVEFRONT_FAST_FEATURES
  punctual_eval = light_evaluators.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f),
    light_visibility=_noop_visibility,
    wrapped=False,
    ies=False,
    bound=f.bound,
  )
  head_entries = sources.make_entries(headlight=True, bound=f.bound)
  assert punctual_eval.prepared is not None
  return (
    head_entries.entries,
    head_entries.is_head,
    head_entries.light_at,
    head_entries.with_head,
    punctual_eval.prepared.term,
  )


@functools.cache
def make_fast_direct_shaper():
  """Returns cached `shade_direct_fast` for `WAVEFRONT_FAST_FEATURES` (punctual + headlight only;
  zero culling, light-cap, budget, IES, fuzz, clearcoat, or LTC area-light code)."""
  entries_fn, is_head_fn, light_at_fn, with_head_fn, term_fn = _make_fast_punctual_helpers()

  @wp.func
  def shade_direct_fast(
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: ShadowBatch,
    # In:
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    seed: int,
    stream: int,
    head_dir: wp.vec3,
    head: wp.vec3,
    dst_slot: int,
    aov_flags: int,
    direct_shadow: int,
  ) -> wp.vec3:
    """Lean punctual-only direct light loop for opaque standard-PBR scenes."""
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    immediate = wp.vec3(0.0)
    head_c = wp.vec3(0.0)
    wrote_direct = bool(False)
    last = lit.nlight
    n_extra = entries_fn(lit, head)
    for j in range(last + n_extra):
      li = wp.static(punctual.HEADLIGHT)
      is_h = is_head_fn(lit, j, last)
      if not is_h:
        li = j
      light = light_at_fn(lit, worldid, li, head_dir, head)
      c, caster, l_dir, dist = term_fn(lit, light, lobes, 0, point, normal, view, nov)
      if is_h:
        head_c = c
        continue
      if shadowed and caster and _shadow_worth_tracing(c):
        if direct_shadow != 0 and not wrote_direct:
          wrote_direct = _emit_single_direct_punctual_shadow(
            geo, sq, worldid, light, origin, l_dir, dist, c, dst_slot, aov_flags
          )
          if not wrote_direct:
            immediate += c
        else:
          _emit_punctual_shadows(
            geo, lit, sq, worldid, light, li, normal, origin, l_dir, dist, seed, stream, c, dst_slot, aov_flags
          )
      else:
        immediate += c
    if direct_shadow != 0 and not wrote_direct:
      _clear_direct_shadow_slot(sq, dst_slot)
    return with_head_fn(lit, immediate, head_c)

  return shade_direct_fast


@wp.func(inline=True)
def _use_refl_bvh_cluster(
  geo: WavefrontGeo,
  lit: Lights,
  ray_scale: wp.vec3,
  vndf_exposure: float,
  spread: float,
) -> bool:
  """Whether a LightBVH reflection hit should use cluster-only Barnes-Hut irradiance."""
  k_cap = geo.rt.hit_light_cap
  bvh_avail = (
    lit.extras.shape[0] > 0
    and lit.extras[0].bvh_active != 0
    and lit.extras[0].linking_active == 0
    and lit.nlight > wp.static(bvh_lib.RIS_MIN_LIGHTS)
  )
  bvh_on = bvh_avail and (k_cap > 0 or lit.nlight > wp.static(bvh_lib.LIGHT_BVH_MIN_LIGHTS))
  if not bvh_on:
    return False
  rough_thresh = wp.where(
    vndf_exposure > 0.0, wp.static(_REFL_ROUGH_SPREAD_VNDF), wp.static(_REFL_ROUGH_SPREAD_DOMINANT)
  )
  max_w = wp.max(ray_scale[0], wp.max(ray_scale[1], ray_scale[2]))
  return spread >= rough_thresh or max_w < wp.static(_REFL_CLUSTER_MIN_WEIGHT)


def _make_shade_hit_direct(  # noqa: C901, PLR0915 (unified fast/full reflection-hit direct light shaper)
  *,
  fast: bool,
  entries_fn,
  is_head_fn,
  light_at_fn,
  with_head_fn,
  term_fn,
  clamp_fn,
  ctx_fn=None,
  hit_begin=None,
  hit_light_of=None,
  hit_rem=None,
  refl_bvh_irrad=None,
  bounded: bool = False,
):
  """Unified reflection-hit direct light shaper (`fast=True` punctual-only, `False` full; its shadow
  rays into a `ShadowBatch`, or `bounded` a `BoundedShadowBatch`: `make_shadow_emitters`)."""
  Sink = BoundedShadowBatch if bounded else ShadowBatch
  em = make_shadow_emitters(bounded)
  emit_punctual = em.punctual_shadows
  emit_linked_ld = em.light_shadows_linked_ld

  @wp.func
  @device_generic
  def shade_hit_direct_and_queue(
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    shadow_light_idx: wp.array1d[wp.int32],
    # In:
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    seed: int,
    stream: int,
    sun: float,
    head_dir: wp.vec3,
    head: wp.vec3,
    ray_scale: wp.vec3,
    dst_slot: int,
    aov_flags: int,
    vndf_exposure: float,
    spread: float,
  ) -> wp.vec3:
    """Evaluates direct lights at a reflection hit (sun shadows queued if enabled)."""
    shadows_on = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    sun_shadow = geo.rt.reflection_shadows != 0 and shadows_on
    total = wp.vec3(0.0)
    head_c = wp.vec3(0.0)
    rough_cluster = bool(False)
    if wp.static(fast):
      first = int(0)
      last = lit.nlight
    else:
      ctx = ctx_fn(lit, lobes, normal, view, nov)  # pyrefly: ignore[not-callable]
      rough_cluster = _use_refl_bvh_cluster(geo, lit, ray_scale, vndf_exposure, spread)
      slots = _HitSlotIds(-1)
      first = int(0)
      last = int(0)
      rest = wp.vec3(0.0)
      if rough_cluster:
        profiled = (lit.bits & wp.static(toggles.CLASS_IES)) != 0
        rest, _n_cheap = refl_bvh_irrad(lit, worldid, point, normal, profiled, lobes.instance_id)  # pyrefly: ignore[not-callable]
        last = lit.extras[0].bvh_ndir
      else:
        slots, first, last, rest = hit_begin(geo, lit, worldid, point, normal, lobes.instance_id)  # pyrefly: ignore[not-callable]
    n_extra = entries_fn(lit, head)
    for j in range(first, last + n_extra):
      li = wp.static(punctual.HEADLIGHT)
      is_h = is_head_fn(lit, j, last)
      if not is_h:
        if wp.static(fast):
          li = j
        elif rough_cluster:
          li = lit.extras[0].bvh_dir_lights[j]
        else:
          li = hit_light_of(lit, slots, j)  # pyrefly: ignore[unbound-name, not-callable]
      light = light_at_fn(lit, worldid, li, head_dir, head)
      if wp.static(fast):
        c, caster, l_dir, dist = term_fn(lit, light, lobes, 0, point, normal, view, nov)
      else:
        c, caster, l_dir, dist = term_fn(lit, light, lobes, ctx, point, normal, view, nov)  # pyrefly: ignore[unbound-name]
      if is_h:
        head_c = c
        continue
      traced = sun_shadow and caster and _shadow_worth_tracing(c) and light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
      if traced:
        c_sh = clamp_fn(c, vndf_exposure) if vndf_exposure > 0.0 else c
        w_ray = wp.cw_mul(c_sh, ray_scale)
        if _shadow_worth_tracing(w_ray):
          if wp.static(fast):
            emit_punctual(
              geo, lit, sq, worldid, light, li, normal, origin, l_dir, dist, seed, stream, w_ray, dst_slot, aov_flags
            )
          else:
            sh_org, sh_n = _thin_shadow_origin_normal_ld(lit, light, lobes, point, normal, origin, l_dir)
            emit_linked_ld(
              geo,
              lit,
              sq,
              shadow_light_idx,
              worldid,
              light,
              li,
              sh_n,
              sh_org,
              l_dir,
              dist,
              seed,
              stream,
              w_ray,
              dst_slot,
              aov_flags,
            )
        else:
          total += c
      else:
        if shadows_on and caster and light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
          c = c * sun
        total += c
    if wp.static(not fast):
      rem = hit_rem(rest, lobes)  # pyrefly: ignore[unbound-name, not-callable]
      if wp.length_sq(rem) > 0.0:
        total += rem
    return with_head_fn(lit, total, head_c)

  return shade_hit_direct_and_queue


@functools.cache
def make_fast_hit_direct_shaper():
  """Returns cached `shade_hit_direct_fast` for `WAVEFRONT_FAST_FEATURES` (punctual + headlight
  only at reflection hits; zero `hit_source`, `area_eval`, IES, or `LayeredMaterials`)."""
  entries_fn, is_head_fn, light_at_fn, with_head_fn, term_fn = _make_fast_punctual_helpers()
  return _make_shade_hit_direct(
    fast=True,
    entries_fn=entries_fn,
    is_head_fn=is_head_fn,
    light_at_fn=light_at_fn,
    with_head_fn=with_head_fn,
    term_fn=term_fn,
    clamp_fn=reflections.soft_clamp_vndf,
  )


@functools.cache
def make_direct_shapers(bounded: bool = False):  # noqa: C901, PLR0915  # builds lean + budgeted direct light helpers
  """Returns cached `(shade_direct_lean, shade_direct_budgeted, shade_hit_direct)` where
  `shade_direct_lean` allocates zero `_Budget*` local arrays and `shade_direct_budgeted` is used
  only by the separate lazy `shade_primary_budgeted` / `shade_layer_budgeted` kernels (no
  `inline=False` ABI stack frame). Their shadow rays go to a `ShadowBatch`, or `bounded` to a
  `BoundedShadowBatch` (`make_shadow_emitters`)."""
  Sink = BoundedShadowBatch if bounded else ShadowBatch
  em = make_shadow_emitters(bounded)
  emit_soft = em.soft_penumbra_light
  emit_linked_ld = em.light_shadows_linked_ld
  emit_linked = em.light_shadows_linked
  emit_single_ld = em.single_direct_shadow_ld
  emit_budget = em.budget_caster
  clear_slot = _clear_direct_shadow_slot_bounded if bounded else _clear_direct_shadow_slot
  alloc_row = _alloc_budget_row_bounded if bounded else _alloc_budget_row
  area_eval, cam_source, hit_source, head_entries = make_light_evaluators()
  cam_begin = cam_source.begin_for or cam_source.begin
  cam_light_of, cam_rem = cam_source.light_of, cam_source.remainder
  entries_fn, is_head_fn, light_at_fn, with_head_fn = (
    head_entries.entries,
    head_entries.is_head,
    head_entries.light_at,
    head_entries.with_head,
  )
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  assert area_eval.prepared is not None
  term_fn = area_eval.prepared.term

  @wp.func
  @device_generic
  def shade_direct_lean(  # noqa: C901, PLR0915 (lean non-budgeted direct light loop)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    bq: BudgetQueue,
    shadow_light_idx: wp.array1d[wp.int32],
    # In:
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    seed: int,
    stream: int,
    head_dir: wp.vec3,
    head: wp.vec3,
    layer_scale: wp.vec3,
    dst_slot: int,
    aov_flags: int,
    direct_shadow: int,
  ) -> wp.vec3:
    """Lean non-budgeted direct light loop (zero `_Budget*` local memory, optional zero-atomic
    direct-indexed 1-caster shadow emission)."""
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    total_unsh = wp.vec3(0.0)
    immediate = wp.vec3(0.0)
    head_c = wp.vec3(0.0)
    wrote_direct = bool(False)
    filt_on = (
      sq.soft_filter != 0
      and dst_slot < sq.soft_geom.shape[0]
      and (sq.soft_geom[dst_slot] & wp.uint32(1 << 22)) != wp.uint32(0)
    )
    soft_px = int(0)
    soft_py = int(0)
    soft_tf = int(0)
    soft_cone = float(0.0)
    if filt_on:
      pinfo = sq.soft_pix_info[dst_slot]
      soft_px = int(pinfo[0])
      soft_py = int(pinfo[1])
      soft_tf = int(pinfo[2])
      soft_cone = pinfo[3]

    slots, first, last, rest = cam_begin(geo, lit, worldid, point, normal, lobes.instance_id)  # pyrefly: ignore[bad-argument-count]
    rem = cam_rem(rest, lobes)
    has_rem = wp.length_sq(rem) > 0.0
    far_bi = int(-1)
    if bq.capacity > 0 and has_rem and shadowed and wp.length_sq(layer_scale) > 0.0:
      bi = alloc_row(sq, bq)
      if bi < bq.capacity:
        far_bi = bi
      else:
        immediate += rem
    elif has_rem:
      immediate += rem

    n_extra = entries_fn(lit, head)
    for j in range(first, last + n_extra):
      li = wp.static(punctual.HEADLIGHT)
      is_h = is_head_fn(lit, j, last)
      if not is_h:
        li = cam_light_of(lit, slots, j)
      light = light_at_fn(lit, worldid, li, head_dir, head)
      c, caster, l_dir, dist = term_fn(lit, light, lobes, ctx, point, normal, view, nov)
      if is_h:
        head_c = c
        continue
      total_unsh += c
      if shadowed and caster and _shadow_worth_tracing(c):
        w_ray = wp.cw_mul(c, layer_scale)
        if _shadow_worth_tracing(w_ray):
          sh_org, sh_n = _thin_shadow_origin_normal_ld(lit, light, lobes, point, normal, origin, l_dir)
          soft_handled = bool(False)
          if filt_on:
            soft_dst = 2 * far_bi if far_bi >= 0 else dst_slot
            soft_flags = wp.static(SH_FLAG_BUDGET) if far_bi >= 0 else aov_flags
            soft_w = c if far_bi >= 0 else w_ray
            soft_handled, soft_imm = emit_soft(
              geo,
              lit,
              sq,
              shadow_light_idx,
              worldid,
              light,
              li,
              sh_n,
              sh_org,
              l_dir,
              c,
              soft_w,
              soft_dst,
              soft_flags,
              dst_slot,
              soft_px,
              soft_py,
              soft_tf,
              soft_cone,
            )
            if soft_handled:
              immediate += soft_imm
          if soft_handled:
            continue
          if far_bi >= 0:
            emit_linked_ld(
              geo,
              lit,
              sq,
              shadow_light_idx,
              worldid,
              light,
              li,
              sh_n,
              sh_org,
              l_dir,
              dist,
              seed,
              stream,
              c,
              2 * far_bi,
              wp.static(SH_FLAG_BUDGET),
            )
          elif direct_shadow != 0 and not wrote_direct:
            wrote, fallback = emit_single_ld(
              geo, lit, sq, worldid, light, sh_org, sh_n, l_dir, dist, w_ray, dst_slot, aov_flags
            )
            wrote_direct = wrote
            if not wrote and wp.length_sq(fallback) > 0.0:
              immediate += c
          else:
            emit_linked_ld(
              geo,
              lit,
              sq,
              shadow_light_idx,
              worldid,
              light,
              li,
              sh_n,
              sh_org,
              l_dir,
              dist,
              seed,
              stream,
              w_ray,
              dst_slot,
              aov_flags,
            )
        else:
          immediate += c
      else:
        immediate += c

    if direct_shadow != 0 and not wrote_direct:
      clear_slot(sq, dst_slot)

    if far_bi >= 0:
      bq.dst_slot[far_bi] = dst_slot
      bq.mode_flags[far_bi] = (wp.static(BUDGET_MODE_FAR_FIELD)) | (aov_flags << wp.static(FLAG_SHIFT))
      bq.total[far_bi] = total_unsh
      bq.casters[far_bi] = rem
      bq.traced[far_bi] = immediate
      bq.next_c[far_bi] = wp.vec3(0.0)
      bq.layer_scale[far_bi] = layer_scale
      bq.weakest_y[far_bi] = 0.0
      bq.next_y[far_bi] = 0.0
    return with_head_fn(lit, immediate, head_c)

  @wp.func
  @device_generic
  def shade_direct_budgeted(  # noqa: C901, PLR0915  # top-K shadow budget selection (dedicated kernel only)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    bq: BudgetQueue,
    shadow_light_idx: wp.array1d[wp.int32],
    # In:
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    seed: int,
    stream: int,
    head_dir: wp.vec3,
    head: wp.vec3,
    layer_scale: wp.vec3,
    dst_slot: int,
    aov_flags: int,
  ) -> wp.vec3:
    """Budgeted direct light loop holding the `_Budget*` selection arrays (called exclusively by
    `shade_primary_budgeted` and `shade_layer_budgeted`, never in non-budgeted kernels)."""
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    k_budget = geo.rt.budget
    top = _BudgetIds(-1)
    top_y = _BudgetFloats(0.0)
    top_c = _BudgetRgb()
    weakest = int(0)
    weak_y = float(0.0)
    for k in range(1, wp.static(_BUDGET_CAP)):
      if k >= k_budget:
        top_y[k] = 3.4e38

    total_unsh = wp.vec3(0.0)
    immediate = wp.vec3(0.0)
    casters = wp.vec3(0.0)
    head_c = wp.vec3(0.0)
    next_li = int(-1)
    next_y = float(-1.0)
    next_c = wp.vec3(0.0)
    filt_on = (
      sq.soft_filter != 0
      and dst_slot < sq.soft_geom.shape[0]
      and (sq.soft_geom[dst_slot] & wp.uint32(1 << 22)) != wp.uint32(0)
    )
    soft_px = int(0)
    soft_py = int(0)
    soft_tf = int(0)
    soft_cone = float(0.0)
    if filt_on:
      pinfo = sq.soft_pix_info[dst_slot]
      soft_px = int(pinfo[0])
      soft_py = int(pinfo[1])
      soft_tf = int(pinfo[2])
      soft_cone = pinfo[3]

    slots, first, last, rest = cam_begin(geo, lit, worldid, point, normal, lobes.instance_id)  # pyrefly: ignore[bad-argument-count]
    n_extra = entries_fn(lit, head)
    for j in range(first, last + n_extra):
      li = wp.static(punctual.HEADLIGHT)
      is_h = is_head_fn(lit, j, last)
      if not is_h:
        li = cam_light_of(lit, slots, j)
      light = light_at_fn(lit, worldid, li, head_dir, head)
      c, caster = unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)
      if is_h:
        head_c = c
        continue
      total_unsh += c
      if caster and _shadow_worth_tracing(c):
        casters += c
        y = color.luminance(c)
        out_li = li
        out_y = y
        out_c = c
        if y > weak_y:
          for k in range(wp.static(_BUDGET_CAP)):
            if k == weakest:
              out_li = top[k]
              out_y = top_y[k]
              out_c = top_c[k]
              top_y[k] = y
              top[k] = li
              top_c[k] = c
          weakest = int(0)
          weak_y = top_y[0]
          for k in range(1, wp.static(_BUDGET_CAP)):
            if top_y[k] < weak_y:
              weak_y = top_y[k]
              weakest = k
        if out_li >= 0:
          next_li, next_y, next_c = shadow_budget.keep_untraced(out_li, out_y, out_c, next_li, next_y, next_c)
      else:
        immediate += c

    rem = cam_rem(rest, lobes)
    has_rem = wp.length_sq(rem) > 0.0

    nslot = int(0)
    weakest_y = float(3.4e38)
    traced_sum = wp.vec3(0.0)
    for k in range(wp.static(_BUDGET_CAP)):
      if top[k] >= 0:
        nslot += 1
        weakest_y = wp.min(weakest_y, top_y[k])
        traced_sum += top_c[k]
    if next_li >= 0 and next_y > 0.0:
      bi = alloc_row(sq, bq)
      if bi < bq.capacity:
        bq.dst_slot[bi] = dst_slot
        bq.mode_flags[bi] = (wp.static(BUDGET_MODE_CASTER)) | (aov_flags << wp.static(FLAG_SHIFT))
        bq.total[bi] = total_unsh + rem
        bq.casters[bi] = casters + rem
        bq.traced[bi] = traced_sum
        bq.next_c[bi] = next_c
        bq.layer_scale[bi] = layer_scale
        bq.weakest_y[bi] = weakest_y
        bq.next_y[bi] = next_y
        for k in range(nslot):
          t_li = top[0]
          t_c = top_c[0]
          for i_s in range(1, wp.static(_BUDGET_CAP)):
            if k == i_s:
              t_li = top[i_s]
              t_c = top_c[i_s]
          emit_budget(
            geo,
            lit,
            sq,
            shadow_light_idx,
            worldid,
            lobes,
            t_li,
            t_c,
            t_c,
            2 * bi,
            wp.static(SH_FLAG_BUDGET),
            dst_slot,
            point,
            normal,
            origin,
            seed,
            stream,
            filt_on,
            soft_px,
            soft_py,
            soft_tf,
            soft_cone,
          )
        n_light = punctual.fetch(lit, worldid, next_li)
        n_org, n_n = _thin_shadow_origin_normal(lit, n_light, lobes, point, normal, origin)
        emit_linked(
          geo,
          lit,
          sq,
          shadow_light_idx,
          worldid,
          n_light,
          next_li,
          point,
          n_n,
          n_org,
          seed,
          stream,
          next_c,
          2 * bi + 1,
          wp.static(SH_FLAG_BUDGET),
        )
        return with_head_fn(lit, wp.vec3(0.0), head_c)
      else:
        # BudgetQueue overflow: fold untraced casters into `immediate` so they are never dropped.
        immediate += wp.max(casters - traced_sum, wp.vec3(0.0))

    far_bi = int(-1)
    if has_rem:
      if (next_li >= 0 and next_y > 0.0) or wp.length_sq(layer_scale) <= 0.0:
        immediate += rem
      else:
        bi = alloc_row(sq, bq)
        if bi < bq.capacity:
          far_bi = bi
        else:
          immediate += rem

    for k in range(nslot):
      t_li = top[0]
      t_c = top_c[0]
      for i_s in range(1, wp.static(_BUDGET_CAP)):
        if k == i_s:
          t_li = top[i_s]
          t_c = top_c[i_s]
      w_ray = wp.cw_mul(t_c, layer_scale)
      if wp.length_sq(w_ray) > 0.0:
        target_dst = 2 * far_bi if far_bi >= 0 else dst_slot
        target_flags = wp.static(SH_FLAG_BUDGET) if far_bi >= 0 else aov_flags
        target_w = t_c if far_bi >= 0 else w_ray
        immediate += emit_budget(
          geo,
          lit,
          sq,
          shadow_light_idx,
          worldid,
          lobes,
          t_li,
          t_c,
          target_w,
          target_dst,
          target_flags,
          dst_slot,
          point,
          normal,
          origin,
          seed,
          stream,
          filt_on,
          soft_px,
          soft_py,
          soft_tf,
          soft_cone,
        )

    if far_bi >= 0:
      bq.dst_slot[far_bi] = dst_slot
      bq.mode_flags[far_bi] = (wp.static(BUDGET_MODE_FAR_FIELD)) | (aov_flags << wp.static(FLAG_SHIFT))
      bq.total[far_bi] = total_unsh
      bq.casters[far_bi] = rem
      bq.traced[far_bi] = immediate
      bq.next_c[far_bi] = wp.vec3(0.0)
      bq.layer_scale[far_bi] = layer_scale
      bq.weakest_y[far_bi] = 0.0
      bq.next_y[far_bi] = 0.0
    return with_head_fn(lit, immediate, head_c)

  assert hit_source.is_capped is not None
  refl_bvh_irrad = sources.make_bvh_local_irradiance(
    has_spot=True,
    ies=True,
    bound=WAVEFRONT_FEATURES.bound,
    inv_theta2=sources.BVH_REFLECTION_INV_THETA2,
  )
  shade_hit_direct_and_queue = _make_shade_hit_direct(
    fast=False,
    entries_fn=entries_fn,
    is_head_fn=is_head_fn,
    light_at_fn=light_at_fn,
    with_head_fn=with_head_fn,
    term_fn=term_fn,
    clamp_fn=reflections.soft_clamp_vndf,
    ctx_fn=ctx_fn,
    hit_begin=hit_source.begin_for or hit_source.begin,
    hit_light_of=hit_source.light_of,
    hit_rem=hit_source.remainder,
    refl_bvh_irrad=refl_bvh_irrad,
    bounded=bounded,
  )
  return shade_direct_lean, shade_direct_budgeted, shade_hit_direct_and_queue
