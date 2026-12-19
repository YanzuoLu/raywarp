"""Single fixed zero-recompile OptiX inline fast-path module (`raywarp_optix_thin_fast`).

One lean fixed PTX (0.0 s NVRTC recompile forever) specialized via
`OptixModuleCompileBoundValueEntry` over invariant bitmask/mode words (`maxTraceDepth=1`,
`numPayloadTypes=2`) serves every eligible 1-SPP opaque pinhole PBR (and geometry-only depth/seg)
render in ONE single `optixLaunch` (`4.0 B/px` DRAM: zero VisBuffer, zero ShadowBatch, zero
atomic scatter, zero Finalize pass):
- `__raygen__fast_pbr_notex`: lean untextured 1-SPP PBR (and bound-folded geometry-only depth/seg)
- `__raygen__fast_pbr_coat_notex`: untextured 1-SPP PBR + OpenPBR clearcoat + GI + IBL + shadows
- `__raygen__fast_pbr_tex`: textured 1-SPP PBR (`anisotropy=1`, native `tex2DLod`, 0 `vprintf`)
- `__raygen__fast_pbr_coat_tex`: textured 1-SPP PBR + OpenPBR clearcoat (`anisotropy=1`) + GI

Reflections (`BALANCED`), glass/translucent layers (`QUALITY`), multi-SPP (`aa.spp > 1`),
non-pinhole cameras (`DISTORTION`/fisheye), TAA motion, and extra AOVs live in the separate lazy
companion module `thin_fast_rich_programs.py` (`raywarp_optix_thin_fast_rich`) so core 1-SPP
`FAST` keeps its minimal ~35 s compile footprint, `<= 128 B` continuation stack, and 80/96-reg
occupancy with zero spill.

Direct `__constant__` layout: `FastOptixGeometry` holds `FastCoatMaterials` once as `geo.cut` (zero
duplicated Cutout/texture/UV or pose/instance tables), keeping `FastLaunchParams` strictly below
`7,800 B` (well under OptiX's `8,192 B` `PARAMS_LIMIT` local-copy cliff) so every table descriptor
loads from 1-cycle hardware broadcast `__constant__` memory (`ld.const`) with zero global-memory
struct indirection and zero non-OptiX device calls (`inline=True`, 0 B `.local`).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from collections.abc import Callable
from typing import Final, cast

import warp as wp

from raywarp._base.types import (
  CLOSED_PANE,
  COAT_ROUGHNESS_SHIFT,
  COAT_WEIGHT_SHIFT,
  DEFAULT_MATERIAL_PARAMS,
  TWO_SIDED,
  LayerFlag,
  MaterialUvMapping,
  MeshAdr,
  ShapeType,
  tex_affine,
  uv_xform,
)
from raywarp._base.warp_structs import struct_mirror
from raywarp.core.build.kernel_cache.local_cache import ModuleRecord
from raywarp.core.kernels import ambient, lighting, native, surface
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_CHW8,
  OUT_CHW16,
  OUT_DEPTH,
  OUT_HDR,
  OUT_LUMINANCE,
  OUT_RGB8,
  OUT_RGBA,
  OUT_SEG,
)
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  UNBOUNDED_SHADOW_DIST,
  Hit,
  OptixFields,
  casts_shadow,
  frame_scale,
  no_hit,
  offset_floor,
  optix_geometry_type,
  ray_offset,
)
from raywarp.core.kernels.abi.structs import u32s
from raywarp.core.kernels.abi.tables import (
  batched,
  emission_radiance,
  exposure_at,
  in_table,
  instance_rgba,
  instance_visible,
)
from raywarp.core.kernels.abi.toggles import out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  THIN_BOX,
  THIN_CULL,
  THIN_MESH,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_SINGLE_CAM,
  THIN_TWO_SIDED,
  THIN_WORLD,
  WAVEFRONT_FAST_FEATURES,
  WavefrontGeo,
)
from raywarp.core.post.grading import color as grading_color
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.materials import evaluate, material, texture
from raywarp.core.shade.materials import flex as flex_lib
from raywarp.core.shade.materials.material import LayerConstants, LayeredMaterials, Lobes, Surface
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.materials.shape_normal import face_viewer, make_shape_normal
from raywarp.core.shade.materials.uv_frame import make_apply_maps
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.trace.accel.instances import closer, culled
from raywarp.core.trace.accel.primitives import ray_plane
from raywarp.core.trace.optix.device import hits, intrinsics
from raywarp.core.trace.optix.device import thin_fast_common as _common
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.optix.device.thin_fast_common import (
  FastEnvironmentArrays,
  FastLights,
  FastOutputArrays,
  InlineCameras,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  barrett_params as barrett_params,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  bound_layout_of as bound_layout_of,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  coat_row as _fast_coat_row,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  fast_div as _fast_div,
)
from raywarp.core.trace.optix.device.thin_fast_common import (
  optix_device_source_digest as optix_device_source_digest,
)
from raywarp.core.trace.optix.device.thin_programs import intersection_name
from raywarp.core.trace.rays import camera, primary

# Semantic names of the four fixed core 1-SPP inline fast-path ray-generation programs, plus the
# separate lazy alpha-blend companion (`FAST_ALPHA_MODULE_NAME`, never compiled on opaque `FAST`).
FAST_MODULE_NAME: Final = "raywarp_optix_thin_fast"
FAST_ALPHA_MODULE_NAME: Final = "raywarp_optix_thin_fast_alpha"
FAST_PBR_NOTEX: Final = "__raygen__fast_pbr_notex"
FAST_PBR_COAT_NOTEX: Final = "__raygen__fast_pbr_coat_notex"
FAST_PBR_TEX: Final = "__raygen__fast_pbr_tex"
FAST_PBR_COAT_TEX: Final = "__raygen__fast_pbr_coat_tex"
FAST_ALPHA_TAIL: Final = "__raygen__fast_alpha_tail"
FAST_CORE_RAYGENS: Final = (
  FAST_PBR_NOTEX,
  FAST_PBR_COAT_NOTEX,
  FAST_PBR_TEX,
  FAST_PBR_COAT_TEX,
)
FAST_RAYGENS: Final = (
  *FAST_CORE_RAYGENS,
  FAST_ALPHA_TAIL,
)
# Default register cap for the core fast module (80 uncoated / 96 coated via `fast_max_registers`).
FAST_MAX_REGISTERS: Final = 128
# Strict launch-parameter ceiling (strictly below OptiX's 8,192 B `PARAMS_LIMIT` local-copy cliff).
FAST_PARAMS_LIMIT: Final = 7800
# Maximum punctual lights supported by the inline fast path (scenes above fall back to Wavefront).
MAX_FAST_LIGHTS: Final = 16
# Maximum shadow caster budget supported inline in scalar registers (0 B .local).
FAST_SHADOW_BUDGET_MAX: Final = 4

# Output bits that indicate at least one color/radiance output is active (0 => geometry-only).
OUT_ANY_COLOR: Final = OUT_RGBA | OUT_RGB8 | OUT_CHW8 | OUT_CHW16 | OUT_HDR | OUT_LUMINANCE
# Bound trace_flags high bits (`FAST_UNIFORM_MULTICAM`/`FAST_FLEX` shared with `rich`;
# `FAST_ALPHA_BLEND` is fast-only, never passed to `RichLaunchParams`, disjoint from `THIN_*`).
FAST_ALPHA_BLEND: Final = 1 << 20
FAST_UNIFORM_MULTICAM: Final = 1 << 27
FAST_FLEX: Final = 1 << 28

_MESH: Final = int(ShapeType.MESH)
_SDF: Final = int(ShapeType.SDF)
_COAT_OPENPBR: Final = int(LayerFlag.COAT_OPENPBR)
_COAT_BASE_NORMAL: Final = int(LayerFlag.COAT_BASE_NORMAL)
_NO_METALLIC: Final = DEFAULT_MATERIAL_PARAMS[0]
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]
_NO_REFLECTANCE: Final = DEFAULT_MATERIAL_PARAMS[2]

# Lean runtime switch & bound masks restricted strictly to features supported by core `thin_fast`.
# Crucially omits `high(toggles.ANISOTROPY)` and `run_sampling`/`run_counts` so textured variants
# compile 1-tap isotropic filtering (zero 16-tap `ellipse_axes` bloat).
_FAST_SWITCHES: Final = (
  toggles.GI
  | toggles.ENV_LIT
  | toggles.ENV_BACKGROUND
  | toggles.SHADOWS
  | toggles.HEADLIGHT
  | toggles.BACKFACE_CULLING
)
_FAST_NOTEX_BOUND: Final = (
  toggles.SETTING_GI
  | toggles.SETTING_ENV_LIT
  | toggles.GEO_ALL
  | toggles.SHAPE_ALL
  | toggles.SCENE_SPOT
  | toggles.SCENE_TWO_SIDED
  | toggles.CLASS_HEADLIGHT
)
_FAST_COAT_BOUND: Final = _FAST_NOTEX_BOUND | toggles.CLASS_COAT | toggles.CLASS_LAYERS
_FAST_TEX_BOUND: Final = (
  _FAST_NOTEX_BOUND
  | toggles.CLASS_BASE_MAP
  | toggles.CLASS_MAPS
  | toggles.CLASS_MATERIALS
  | toggles.SCENE_HORIZON_FADE
  | toggles.high(
    toggles.MAT_VERTEX_COLORS
    | toggles.MAP_NORMAL
    | toggles.MAP_ORM
    | toggles.MAP_EMISSIVE
    | toggles.MAP_UV_SETS
    | toggles.MAP_WORLD_UV
    | toggles.MAP_LIVE_UV
  )
)

# Minimal deduplicated Feature specs (helpers share 1 copy instead of 4 across raygens).
_FAST_NOTEX_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FAST_FEATURES,
  light_forms=0,
  textures=False,
  anisotropy=1,
  base_color_map=False,
  normal_map=False,
  orm_map=False,
  emissive_map=False,
  opacity_map=False,
  scaled_normal_map=False,
  uv_maps=False,
  live_material_uv=False,
  world_uv=False,
  vertex_colors=False,
  reflection=False,
  glossy=0,
  reflection_shadows=0,
  translucent_shadows=False,
  tinted_shadows=False,
  alpha_cutout=False,
  shadow_samples=1,
  sun_disc=False,
  horizon_fade=False,
  run_sampling=False,
  run_counts=False,
  switches=_FAST_SWITCHES,
  bound=_FAST_NOTEX_BOUND,
)
_FAST_COAT_NOTEX_FEATURES: Final = dataclasses.replace(
  _FAST_NOTEX_FEATURES,
  clearcoat=True,
  coat_layer=True,
  coat_normal=True,
  bound=_FAST_COAT_BOUND,
)
_FAST_TEX_FEATURES: Final = dataclasses.replace(
  _FAST_NOTEX_FEATURES,
  textures=True,
  anisotropy=1,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  scaled_normal_map=True,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  vertex_colors=True,
  horizon_fade=True,
  bound=_FAST_TEX_BOUND,
)


@wp.struct
class FastCoatMaterials:
  """Compact material carrier for the core 1-SPP inline fast-path OptiX module (embedded once as
  `FastOptixGeometry.cut` directly in `__constant__` `FastLaunchParams`)."""

  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  material_tex_affine: wp.array3d[tex_affine]
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  texture_taps: int
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  material_mirror: wp.array2d[wp.float32]
  instance_shading: wp.array2d[wp.int32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  tex_layout: wp.array1d[wp.int32]
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  # OpenPBR clearcoat layer tables (subset of `LayeredMaterials`):
  material_layer: wp.array1d[LayerConstants]
  material_coat_color: wp.array2d[wp.vec3]
  material_coat_ior: wp.array2d[wp.float32]


# Concrete OptiX geometry carrying `FastCoatMaterials` once as `geo.cut` (zero duplicated tables,
# slim: omits unread `enabled_instance_ids` and `counters`, -112 B).
FastOptixGeometry = optix_geometry_type(live_uv=True, carrier=FastCoatMaterials, slim=True)


def _fast_mats_from(mats: LayeredMaterials) -> FastCoatMaterials:
  """Copies the fast-path material & OpenPBR clearcoat tables of `mats` into `FastCoatMaterials`."""
  fm = FastCoatMaterials()
  _common.copy_fields(fm, mats, _common.COMMON_MATS_FIELDS)
  return fm


def fast_geo_from(geo: WavefrontGeo, mats: LayeredMaterials) -> OptixFields:
  """Packs `geo` (`WavefrontGeo`) and `mats` (`LayeredMaterials`) into one `FastOptixGeometry`
  carrying `FastCoatMaterials` as `geo.cut` (zero duplicated Cutout/texture/UV or pose tables)."""
  fg = FastOptixGeometry()
  _common.copy_fields(fg, geo, _common.COMMON_GEO_FIELDS)
  fg.cut = cast(material.MaterialTables, _fast_mats_from(mats))
  return fg


@wp.struct
class FastLaunchParams:
  """Direct `__constant__` launch parameters (`<= 5,500 B`, strictly below OptiX's `8,192 B` cliff).

  Embeds slim `FastOptixGeometry` (holding `FastCoatMaterials` once as `geo.cut`), `FastLights`,
  `InlineCameras`, `FastEnvironmentArrays`, `FastOutputArrays`, curve/custom-IS descriptors, and
  8x4 tile / Barrett indexing scalars directly in hardware broadcast `__constant__` memory.
  """

  geo: FastOptixGeometry
  lit: FastLights
  cams: InlineCameras
  env: FastEnvironmentArrays
  out: FastOutputArrays
  curve_instance: wp.array1d[int]
  prim_code: wp.array2d[int]
  shared_curve_instance: wp.array1d[int]
  shared_prim_code: wp.array2d[int]
  face_normal: wp.array1d[wp.uint32]
  offset: wp.int64
  nunit: int
  nray: int
  trace_flags: int
  # Single-camera / uniform multi-camera 8x4 warp-coherent tile dispatch & Barrett zero-idiv pairs.
  single_cam_w: int
  single_cam_h: int
  tiles_x: int
  tiles_per_world: int
  tile_ncam: int
  total_threads: int
  barrett_m_tiles: wp.uint32
  barrett_s_tiles: wp.uint32
  barrett_m_ncam: wp.uint32
  barrett_s_ncam: wp.uint32
  barrett_m_tx: wp.uint32
  barrett_s_tx: wp.uint32
  barrett_m_nray: wp.uint32
  barrett_s_nray: wp.uint32
  # 1-byte-per-32-thread-tile marker written by opaque-first Launch 1 when `FAST_ALPHA_BLEND` hits
  # `surf.alpha < 1.0`, consumed by Launch 2 (`FAST_ALPHA_TAIL`) so 99.9% opaque pixels stay 80-reg.
  alpha_tile_ptr: wp.uint64
  alpha_tile_len: int


def fast_params_size() -> int:
  """Byte size of `FastLaunchParams` (verified `<= FAST_PARAMS_LIMIT` = 7,800 B < 8,192 B)."""
  return wp.types.type_size_in_bytes(FastLaunchParams)


def fast_raygen_name(*, textured: bool, coated: bool) -> str:
  """Selects the fixed core 1-SPP inline fast-path raygen entrypoint for `(textured, coated)`."""
  if textured:
    return FAST_PBR_COAT_TEX if coated else FAST_PBR_TEX
  return FAST_PBR_COAT_NOTEX if coated else FAST_PBR_NOTEX


# Invariant bitmask & mode fields of `FastLaunchParams` bound via OptiX
# `OptixModuleCompileBoundValueEntry` (never resolution, `nworld`, `nlight`, pointers, or `offset`).
_FAST_BOUND_FIELDS: Final[tuple[tuple[str, ...], ...]] = (
  ("geo", "color_rule"),
  ("geo", "rt", "flags"),
  ("geo", "rt", "budget"),
  ("geo", "bits"),
  ("geo", "bits2"),
  ("geo", "cut", "bits"),
  ("lit", "bits"),
  ("env", "params", "skip_display"),
  ("env", "params", "lighting_flags"),
  ("env", "params", "rt", "flags"),
  ("env", "bits"),
  ("out", "bits"),
  ("out", "half"),
  ("trace_flags",),
)


@functools.cache
def _fast_bound_layout() -> tuple[tuple[int, int], ...]:
  """Cached `(byte_offset, byte_size)` pairs for `_FAST_BOUND_FIELDS` in `FastLaunchParams`."""
  return bound_layout_of(FastLaunchParams(), _FAST_BOUND_FIELDS)


def fast_bound_entries(params: FastLaunchParams) -> tuple[tuple[int, str], ...]:
  """Deterministic `(byte_offset, hex_bytes)` bound-value entries for `params` covering only the
  invariant bitmask/mode fields (resolution, `nworld`, `nlight`, pointers, and `offset` stay
  unbound so changing them triggers zero OptiX module re-creates)."""
  raw = bytes(struct_mirror(params))
  return tuple((off, raw[off : off + sz].hex()) for off, sz in _fast_bound_layout())


def fast_max_registers(*, coated: bool, arch: int = 0) -> int:
  """Architecture-tuned register cap for the bound core 1-SPP inline fast-path OptiX module."""
  from raywarp.core.pipeline.platform.device import optix_fast_max_registers  # noqa: PLC0415

  return optix_fast_max_registers(arch, coated=coated)


def fast_module_record(
  *,
  max_registers: int = FAST_MAX_REGISTERS,
  bound: tuple[tuple[int, str], ...] = (),
  has_curves: bool = True,
  has_custom: bool = True,
  opacity_micromaps: bool = True,
) -> ModuleRecord:
  """`ModuleRecord` for the inline fast-path OptiX module specialized to scene capabilities and
  bound-value entries."""
  return ModuleRecord(
    has_curves=has_curves,
    has_custom=has_custom,
    opacity_micromaps=opacity_micromaps,
    max_registers=max_registers,
    bound=bound,
  )


def fast_ptx_key(arch: int, *, alpha_tail: bool = False) -> str:
  """Cache key of the fixed core 1-SPP inline fast-path OptiX PTX (`alpha_tail=False`) or its
  lazy alpha-blend tail companion (`alpha_tail=True`) for target `arch` (invariant to scenes,
  settings, outputs, resolutions, and `nworld`, and invalidated on AST-normalized device source
  changes)."""
  inc = intrinsics.include_dir()
  parts = (
    "thin_fast_alpha_optix_v2" if alpha_tail else "thin_fast_optix_v2",
    arch,
    optix_device_source_digest("fast"),
    wp.config.version,
    (wp.config.mode, wp.config.optimization_level, wp.config.verify_fp, wp.config.verify_cuda, wp.config.lineinfo),
    intrinsics.header_version(inc) if inc is not None else None,
  )
  return hashlib.blake2b(repr(parts).encode(), digest_size=16).hexdigest()


def fast_anyhit_programs() -> frozenset[str]:
  """Any-hit programs compiled into the core inline fast-path module (shared visibility gate)."""
  return frozenset(
    {
      "__anyhit__triangle",
      "__anyhit__triangle_shadow",
      "__anyhit__curve_shared",
      "__anyhit__curve_shared_shadow",
    }
  )


def _fast_program(module: wp.Module, name: str) -> Callable[[Callable[[FastLaunchParams], None]], wp.Kernel]:
  """Decorator registering `fn(p: FastLaunchParams)` as OptiX entry `name` in `module`."""

  def decorator(fn: Callable[[FastLaunchParams], None]) -> wp.Kernel:
    fn.__annotations__ = {fn.__code__.co_varnames[0]: FastLaunchParams}
    return wp.kernel(fn, module=module, name=name, enable_backward=False, entry_point_abi="external_constant_params")

  return decorator


@wp.func(inline=True)
def _fast_triangle_normal(p: FastLaunchParams, worldid: int, gi: int, face: int) -> wp.vec3:
  """Object-space triangle normal of mesh/SDF/hfield hit directly from `__constant__` `p.geo`."""
  if gi < wp.static(rt_trace.FLEX_INSTANCE):
    gtype = p.geo.instance_type[gi]
    if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
      mesh_id = in_table(batched(p.geo.instance_mesh, worldid, gi), p.geo.cut.mesh_adr.shape[0])
      return unpack_unit(p.face_normal[p.geo.cut.mesh_adr[mesh_id].face + face])
  return native.optix_triangle_face_normal()


@wp.func(inline=True)
def _fast_lobe_ambient_bounce(
  env: FastEnvironmentArrays,
  worldid: int,
  normal: wp.vec3,
  view: wp.vec3,
  nov: float,
  alpha: float,
  perceptual_roughness: float,
  fill: wp.vec3,
  probes: wp.vec4,
  gi_bounce: wp.vec3,
  ao_micro: float,
  ao_macro: float,
  spread: float,
) -> wp.vec3:
  """Lean occluded prefiltered ambient radiance of one GGX lobe reusing precomputed `gi_bounce`
  and `ao_macro`."""
  rt = env.params.rt
  gi_active = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt.flags & wp.static(toggles.GI)) != 0
  occlusion = ambient.specular_occlusion(nov, ao_micro * ao_macro, alpha)
  if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt.flags & wp.static(toggles.ENV_LIT)) != 0:
    e, yaw, scale = kernel_structs.env_lookup(env, worldid)
    sky = ambient.prefiltered_at(env, e, yaw, view, normal, alpha, perceptual_roughness, spread) * scale
    if gi_active:
      return (sky * probes[3] + gi_bounce) * occlusion
    return (fill + sky) * occlusion
  if gi_active:
    return wp.vec3(probes[0], probes[1], probes[2]) * occlusion
  return fill * occlusion


def _build_thin_fast_module(*, alpha_tail: bool) -> wp.Module:  # noqa: C901, PLR0915 (core vs lazy alpha-tail module)
  """Defines either the core 4-raygen opaque 1-SPP module (`alpha_tail=False`) or the lazy
  alpha-blend tail companion (`alpha_tail=True`, 0 compile cost on opaque `FAST`)."""
  module = wp.Module(FAST_ALPHA_MODULE_NAME if alpha_tail else FAST_MODULE_NAME, None)
  geo_bound = _FAST_NOTEX_BOUND

  # Shared shading & traversal helpers (inlined cleanly into the 4 raygens with 0 non-OptiX calls).
  triangle_hit = rt_trace.make_triangle_hit(has_mesh=True, has_box=True, compact=True, bound=geo_bound)
  refine_box = rt_trace.make_refine_box(compact=True, bound=geo_bound)
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE, ray_dof=False)
  display_fn = make_display(graded=False)
  bg_fn = make_background(_FAST_NOTEX_FEATURES)
  base_ambient = ambient.make_base_ambient(_FAST_NOTEX_FEATURES)
  coat_layers = material.layers_of(_FAST_COAT_NOTEX_FEATURES)
  shape_normal_notex = make_shape_normal(_FAST_NOTEX_FEATURES, has_mesh=True, has_primitive=True)
  shape_normal_tex = make_shape_normal(_FAST_TEX_FEATURES, has_mesh=True, has_primitive=True)
  apply_maps_tex = make_apply_maps(_FAST_TEX_FEATURES, has_mesh=True, has_primitive=True)
  lobes_uncoated = material.lobes_of(_FAST_NOTEX_FEATURES)
  lobes_coated = material.lobes_of(_FAST_COAT_NOTEX_FEATURES)
  bsdf_uncoated = lighting.make_bsdf_eval(_FAST_NOTEX_FEATURES)
  bsdf_coated = lighting.make_bsdf_eval(_FAST_COAT_NOTEX_FEATURES)

  @wp.func(inline=True)
  def _fast_plane_hit(
    p: FastLaunchParams,
    worldid: int,
    gi: int,
    origin: wp.vec3,
    direction: wp.vec3,
    allow_cull: bool,
  ) -> tuple[float, wp.vec3]:
    """Opaque analytic plane intersection directly from `__constant__` `p.geo`."""
    d = float(-1.0)
    n = wp.vec3(0.0)
    rgba, _ = instance_rgba(
      p.geo.color_rule, p.geo.instance_material, p.geo.instance_color, p.geo.material_base_color, worldid, gi
    )
    show = rgba[3] != 0.0
    if (p.geo.bits & wp.static(toggles.GEO_VISIBLE)) != 0:
      show = show and instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi)
    if show:
      pos, mat = _common.optix_pose(p.geo, worldid, gi)
      d, n = ray_plane(pos, mat, batched(p.geo.instance_size, worldid, gi), origin, direction)
      cull = allow_cull and (p.trace_flags & wp.static(THIN_CULL)) != 0
      if cull and (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        cull = (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
      d = culled(direction, cull, d, n)
    return d, n

  @wp.func(inline=True)
  def _fast_planes_closest(
    p: FastLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    hit: Hit,
  ) -> Hit:
    best = hit
    for k in range(p.geo.plane_ids.shape[0]):
      gi = p.geo.plane_ids[k]
      d, n = _fast_plane_hit(p, worldid, gi, origin, direction, True)
      cand = no_hit(d)
      cand.instance_id = gi
      cand.normal = n
      closer(best, cand)
    return best

  @wp.func(inline=True)
  def _fast_planes_any(
    p: FastLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> bool:
    for k in range(p.geo.plane_ids.shape[0]):
      gi = p.geo.plane_ids[k]
      d, _n = _fast_plane_hit(p, worldid, gi, origin, direction, True)
      if d >= 0.0 and d < max_dist and casts_shadow(p.geo, gi):
        return True
    return False

  @wp.func(inline=True)
  def _fast_trace_closest(
    p: FastLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> Hit:
    """Closest-hit primary trace across analytic planes, shared IAS, and per-world cell using
    ONE single `optixTrace` call site (runtime-bounded 2-stage loop prevents unroll duplication)."""
    cull = (p.trace_flags & wp.static(THIN_CULL)) != 0
    cull_flag = wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0)
    mask = wp.uint32(wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL)))

    hit = no_hit(max_dist)
    bound_d = max_dist
    if (p.trace_flags & wp.static(THIN_PLANES)) != 0:
      hit = _fast_planes_closest(p, worldid, origin, direction, hit)
      if hit.instance_id >= 0:
        bound_d = wp.min(max_dist, rt_trace.tie_cutoff(hit.dist))

    stage = wp.where((p.trace_flags & wp.static(THIN_SHARED)) != 0, 0, 1)
    end_stage = wp.where((p.trace_flags & wp.static(THIN_WORLD)) != 0, 2, 1)
    while stage < end_stage:
      do_trace = bool(False)
      handle = wp.uint64(0)
      t_org = origin
      t_min = float(0.0)
      t_max = bound_d
      t_flags = wp.uint32(cull_flag | wp.static(rt_trace.RAY_FLAG_DISABLE_ANYHIT))
      t_world = worldid
      t_t0 = float(0.0)
      t_scale = float(1.0)
      if stage == 0:
        sspan = rt_trace.shared_clip(p.geo.rt_cell, origin, direction, bound_d)
        if sspan[0] <= sspan[1]:
          do_trace = True
          handle = p.geo.rt_shared
          t_min = sspan[0]
          t_max = sspan[1]
          if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
            t_flags = wp.uint32(cull_flag)
          t_world = worldid + wp.static(rt_trace.SHARED_RAY)
      else:
        span = rt_trace.clip_to_cell(p.geo.rt_cell, worldid, origin, direction, bound_d)
        if span[0] <= span[1]:
          t_scale = rt_trace.world_scale(p.geo.rt_cell, worldid)
          do_trace = True
          handle = p.geo.rt_handle
          t_t0 = span[0]
          t_org = rt_trace.to_cell(p.geo.rt_cell, worldid, origin + t_t0 * direction)
          t_max = (span[1] - t_t0) * t_scale
      if do_trace:
        r = native.optix_trace_closest(handle, t_org, direction, t_min, t_max, t_flags, mask, t_world)
        if r.instance >= 0:
          if stage == 1:
            r.t = t_t0 + r.t / t_scale
          cand = triangle_hit(p.geo, worldid, r, no_hit(bound_d))
          if stage == 1 and (p.trace_flags & wp.static(THIN_BOX)) != 0:
            cand = refine_box(p.geo, worldid, origin, direction, r.primitive // 2, cand)
          hit = _common.merge_hit(hit, cand)
          bound_d = wp.min(bound_d, rt_trace.tie_cutoff(hit.dist))
      stage += 1
    return hit

  @wp.func(inline=True)
  def _fast_trace_any(
    p: FastLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> bool:
    """Inline hard shadow occlusion query using hardware `RAY_FLAG_DISABLE_ANYHIT` whenever
    per-world shared visibility is inactive (bound-folded by OptiX LLVM)."""
    cull = (p.trace_flags & wp.static(THIN_CULL)) != 0
    base_mask = wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    if (p.trace_flags & wp.static(THIN_PLANES)) != 0:
      if _fast_planes_any(p, worldid, origin, direction, max_dist):
        return True

    has_shared = (p.trace_flags & wp.static(THIN_SHARED)) != 0
    has_world = (p.trace_flags & wp.static(THIN_WORLD)) != 0
    if rt_trace.above_shadow_ceiling(p.geo.rt_cell, worldid, origin, direction, has_world, has_shared):
      return False

    stage = wp.where(has_shared, 0, 1)
    end_stage = wp.where(has_world, 2, 1)
    while stage < end_stage:
      do_trace = bool(False)
      handle = wp.uint64(0)
      t_org = origin
      t_min = float(0.0)
      t_max = max_dist
      t_world = worldid
      if stage == 0:
        sspan = rt_trace.shared_shadow_clip(p.geo.rt_cell, origin, direction, max_dist)
        if sspan[0] <= sspan[1]:
          do_trace = True
          handle = p.geo.rt_shared
          t_min = sspan[0]
          t_max = sspan[1]
          t_world = worldid + wp.static(rt_trace.SHARED_RAY)
      else:
        span = rt_trace.clip_to_shadow_cell(p.geo.rt_cell, worldid, origin, direction, max_dist)
        if span[0] <= span[1]:
          scale = rt_trace.world_scale(p.geo.rt_cell, worldid)
          do_trace = True
          handle = p.geo.rt_handle
          t_org = rt_trace.to_cell(p.geo.rt_cell, worldid, origin + span[0] * direction)
          t_max = (span[1] - span[0]) * scale
      if do_trace:
        if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 and stage == 0:
          if native.optix_trace_any_world(handle, t_org, direction, t_min, t_max, mask, t_world):
            return True
        else:
          if native.optix_trace_any(handle, t_org, direction, t_min, t_max, mask):
            return True
      stage += 1
    return False

  @wp.func(inline=True)
  def _fast_write_geometry(
    out: FastOutputArrays,
    trace_flags: int,
    worldid: int,
    adr: int,
    want_depth: bool,
    want_seg: bool,
    near_d: float,
    zfar: float,
    depth_z: float,
    hit: Hit,
  ):
    """Writes depth / segmentation from unpacked scalars so `camera.Pixel` dies before trace."""
    _common.write_geometry_core(
      out, trace_flags, wp.static(FAST_FLEX), worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit
    )

  @wp.func(inline=True)
  def _fast_write_pixel(
    env: FastEnvironmentArrays,
    out: FastOutputArrays,
    ncam: int,
    worldid: int,
    camid: int,
    adr: int,
    cam_adr: int,
    npix: int,
    lens_exposure: float,
    rad: wp.vec3,
    covered: float,
  ):
    """Inlined HDR (dead-code-eliminated via bound `out.bits` when `OUT_HDR == 0`) and direct
    display RGBA/RGB8/CHW writer."""
    ep = env.params
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if ep.skip_display != 1:
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        ncam,
        worldid,
        camid,
        lens_exposure,
        exposure_at(env.exposure, worldid) * lens_exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(out, worldid, adr, cam_adr, npix, shown, display_coverage(out, covered, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, covered, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  @wp.func(inline=True)
  def _fast_decode_pixel(p: FastLaunchParams, tid: int, has_color: bool) -> tuple[int, camera.Pixel]:
    """Maps 1D launch thread index to `(worldid, Pixel)` via 8x4 warp-coherent tiles (single cam
    or uniform-res multi-cam) or Barrett zero-`idiv` dispatch (heterogeneous multi-cam)."""
    pix = camera.Pixel()
    pix.camid = -1
    if (p.trace_flags & wp.static(THIN_SINGLE_CAM)) != 0:
      lane = tid & 31
      tile_global = tid >> 5
      uc = _fast_div(tile_global, p.barrett_m_tiles, p.barrett_s_tiles)
      tile_local = tile_global - uc * p.tiles_per_world
      unit = uc
      camid = int(0)
      if (p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)) != 0:
        unit = _fast_div(uc, p.barrett_m_ncam, p.barrett_s_ncam)
        camid = uc - unit * p.tile_ncam
      ty = _fast_div(tile_local, p.barrett_m_tx, p.barrett_s_tx)
      tx = tile_local - ty * p.tiles_x
      px = (tx << 3) + (lane & 7)
      py = (ty << 2) + (lane >> 3)
      if px >= p.single_cam_w or py >= p.single_cam_h:
        return -1, pix
      worldid = camera.launch_world(p.cams, unit)
      if worldid < 0:
        return -1, pix
      pix = camera.pixel_at(p.cams, p.out, has_color, worldid, camid, px, py)
      if not pix.want_rgb and not pix.want_depth and not pix.want_seg:
        pix.camid = -1
      return worldid, pix
    unit = _fast_div(tid, p.barrett_m_nray, p.barrett_s_nray)
    rayid = tid - unit * p.nray
    worldid = camera.launch_world(p.cams, unit)
    if worldid < 0:
      return -1, pix
    pix = camera.setup_pixel(p.cams, p.out, has_color, worldid, rayid)
    return worldid, pix

  def _make_fast_eval_surface(*, textured: bool, coated: bool):  # noqa: PLR0915 (inline surface factory)
    shape_normal_fn = shape_normal_tex if textured else shape_normal_notex

    @wp.func(inline=True)
    @concrete(geo=FastOptixGeometry, mats=FastCoatMaterials)
    def _fast_eval_surface(  # noqa: PLR0915 (bound-folded surface evaluation)
      geo: OptixFields,
      mats: LayeredMaterials,
      trace_flags: int,
      worldid: int,
      hit: Hit,
      point: wp.vec3,
      direction: wp.vec3,
      footprint: float,
    ) -> tuple[Surface, wp.vec3]:
      """Lean opaque PBR surface evaluation directly from `__constant__` `geo` / `geo.cut`."""
      gi = hit.instance_id
      if (trace_flags & wp.static(FAST_FLEX)) != 0 and gi == wp.static(FLEX_HIT):
        fsurf = Surface()
        fsurf.bits = mats.bits
        fsurf.bits2 = geo.bits2
        fsurf.instance_id = -1
        fsurf.occlusion = 1.0
        fsurf.emissive = wp.vec3(0.0)
        fsurf.f90 = wp.vec3(1.0)
        part = geo.flex_part[hit.mesh_id]
        frgba = part.rgba
        fsurf.base_color = wp.vec3(frgba[0], frgba[1], frgba[2])
        fsurf.alpha = frgba[3]
        fsurf.metallic = wp.static(_NO_METALLIC)
        fsurf.perceptual_roughness = wp.static(_NO_ROUGHNESS)
        fsurf.reflectance = wp.static(_NO_REFLECTANCE)
        fn = hit.normal
        if wp.dot(fn, direction) > 0.0:
          fn = -fn
        fshading, flift = flex_lib.flex_smooth_normal(geo, hit, fn)
        fshading = face_viewer(fshading, -direction)
        fray_eps = ray_offset(point, offset_floor(geo, -1))
        fsurf.origin = point + flift + fn * fray_eps
        fsurf.outward = fn
        fsurf.ambient_normal = material.ambient_normal(fn, fshading)
        if wp.static(coated):
          fsurf.coat_normal = fshading
          fsurf.coat_nov = wp.max(wp.dot(fshading, -direction), 1.0e-4)
        return fsurf, fshading
      surf, mat_id, emission = evaluate.instance_surface(geo, mats, worldid, gi)
      if (surf.bits2 & wp.static(toggles.MAT_REFLECTION)) != 0 and mat_id >= 0:
        surf.reflectance = evaluate.mirror_reflectance(mats, worldid, mat_id, surf.reflectance)
      coat_active = False
      if wp.static(coated):
        if (surf.bits & wp.static(toggles.CLASS_COAT)) != 0:
          coat_active = True
          coat_bits = batched(mats.instance_shading, worldid, gi)
          surf.clearcoat = wp.float32((coat_bits >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
          surf.clearcoat_roughness = wp.float32((coat_bits >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
          constants = mats.material_layer[mat_id]
          surf.coat_openpbr = (constants.flags & wp.static(_COAT_OPENPBR)) != 0
          surf.coat_darkening = constants.coat_darkening
          coat_row = _fast_coat_row(mats.material_coat_color.shape[1], mat_id)
          surf.coat_color = batched(mats.material_coat_color, worldid, coat_row)
          surf.coat_ior = batched(mats.material_coat_ior, worldid, _fast_coat_row(mats.material_coat_ior.shape[1], mat_id))

      gtype = geo.instance_type[gi]
      gpos, frame = _common.optix_pose(geo, worldid, gi)
      scale = frame_scale(frame)
      gmat = frame * (1.0 / scale)
      gmat_t = wp.transpose(gmat)
      local_dir, local_normal, side = evaluate.facing(gmat_t, direction, hit.normal)
      is_mesh = gtype == wp.static(_MESH) or gtype == wp.static(_SDF)
      surf, shading, side, lift, curvature = shape_normal_fn(
        geo, mats, worldid, hit, gtype, is_mesh, scale, local_normal, side, surf
      )

      cone = texture.surface_cone(footprint, local_normal, local_dir)
      unmapped = shading
      if wp.static(textured):
        any_map = wp.static(toggles.CLASS_BASE_MAP | toggles.CLASS_MAPS)
        if (surf.bits & any_map) != 0 and mat_id >= 0:
          local = gmat_t @ (point - gpos)
          surf, shading, emission = apply_maps_tex(
            geo,
            mats,
            worldid,
            hit,
            gtype,
            is_mesh,
            mat_id,
            point,
            gmat_t,
            scale,
            local,
            local_dir,
            local_normal,
            cone,
            footprint,
            side,
            shading,
            surf,
            emission,
          )

      shading = face_viewer(shading, -local_dir)
      normal = wp.normalize(gmat @ shading)
      if emission > 0.0:
        surf.emissive = material.scalar_emission(mats, worldid, mat_id, surf.base_color, emission)
      surf = evaluate._specular_aa(surf, cone * curvature, coat_active)
      surf.emissive = evaluate.front_emission(geo, gi, side, surf.emissive)
      surf.outward = wp.normalize(gmat @ local_normal)
      ray_eps = ray_offset(point, offset_floor(geo, gi))
      surf.origin = point + gmat @ lift + surf.outward * ray_eps
      geom_n = wp.normalize(gmat @ face_viewer(unmapped, -local_dir))
      surf.ambient_normal = material.ambient_normal(geom_n, normal)
      if wp.static(coated):
        coat_n = normal
        if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
          if (mats.material_layer[mat_id].flags & wp.static(_COAT_BASE_NORMAL)) == 0:
            coat_n = geom_n
        surf.coat_normal = coat_n
        surf.coat_nov = wp.max(wp.dot(coat_n, -direction), 1.0e-4)
      return surf, normal

    return _fast_eval_surface

  def _make_fast_indirect(*, coated: bool):
    @wp.func(inline=True)
    def _fast_indirect(
      env: FastEnvironmentArrays,
      worldid: int,
      lobes: Lobes,
      surf: Surface,
      point: wp.vec3,
      normal: wp.vec3,
      view: wp.vec3,
      nov: float,
      spread: float,
    ) -> wp.vec3:
      """Lean indirect lighting: Ambient Cube GI + IBL + fill + MBAO + optional coat lobe."""
      ao_micro = surf.occlusion
      mbao = (env.params.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
      ao_in = wp.where(mbao, 1.0, ao_micro)
      fill, irradiance, probes, _sky_seen, q_gi = _common.diffuse_ambient(
        env, env.params.rt.flags, worldid, point, surf.ambient_normal, surf.outward, ao_in, False
      )
      if mbao:
        irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
      rt = env.params.rt
      gi_active = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt.flags & wp.static(toggles.GI)) != 0
      ao_macro = float(1.0)
      gi_bounce = wp.vec3(probes[0], probes[1], probes[2])
      if gi_active:
        ao_macro = ambient.macro_specular_ao_tex(env, q_gi, normal, view)
        if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt.flags & wp.static(toggles.ENV_LIT)) != 0:
          gi_bounce = _common.gi_bounce(env, worldid, normal, probes)
      specular = _fast_lobe_ambient_bounce(
        env,
        worldid,
        normal,
        view,
        nov,
        lobes.alpha,
        lobes.perceptual_roughness,
        fill,
        probes,
        gi_bounce,
        ao_micro,
        ao_macro,
        spread,
      )
      if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
        specular = specular * ambient.horizon_fade(view, normal, surf.outward)
      base = base_ambient(lobes, nov, irradiance, specular)
      if wp.static(coated):
        if (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0:
          coat = wp.vec3(0.0)
          if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
            cn = lobes.coat_normal if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0 else normal
            c_gi_bounce = gi_bounce
            if (
              gi_active
              and (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0
              and (rt.flags & wp.static(toggles.ENV_LIT)) != 0
            ):
              c_gi_bounce = _common.gi_bounce(env, worldid, cn, probes)
            c_light = _fast_lobe_ambient_bounce(
              env,
              worldid,
              cn,
              view,
              lobes.coat_nov,
              lobes.coat_alpha,
              lobes.coat_roughness,
              fill,
              probes,
              c_gi_bounce,
              ao_micro,
              ao_macro,
              spread,
            )
            if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
              c_light = c_light * ambient.horizon_fade(view, cn, surf.outward)
            coat = c_light * lobes.coat_albedo
          return coat_layers(lobes, base, coat, lobes.coat_nov, wp.vec3(0.0))
      return base

    return _fast_indirect

  def _make_fast_direct_budgeted(*, coated: bool):  # noqa: C901, PLR0915 (scalar top-4 budget)
    bsdf_b = bsdf_coated if coated else bsdf_uncoated

    @wp.func(inline=True)
    def _fast_direct_budgeted(  # noqa: C901, PLR0915 (scalar-register top-4 shadow budget, 0 B .local)
      p: FastLaunchParams,
      worldid: int,
      lobes: Lobes,
      point: wp.vec3,
      normal: wp.vec3,
      sh_origin: wp.vec3,
      view: wp.vec3,
      nov: float,
    ) -> wp.vec3:
      """Scalar-register top-K (`<= 4`, `0 B .local`) shadow-budgeted direct lighting matching
      Wavefront `resolve_budget` bit-for-bit (`shadow_budget.ratio_estimate` + C0 margin blend)."""
      k_bud = wp.min(p.geo.rt.budget, wp.static(FAST_SHADOW_BUDGET_MAX))
      b_i0 = int(-1)
      b_i1 = int(-1)
      b_i2 = int(-1)
      b_i3 = int(-1)
      b_y0 = float(0.0)
      b_y1 = wp.where(1 >= k_bud, 3.4e38, 0.0)
      b_y2 = wp.where(2 >= k_bud, 3.4e38, 0.0)
      b_y3 = wp.where(3 >= k_bud, 3.4e38, 0.0)
      b_c0 = wp.vec3(0.0)
      b_c1 = wp.vec3(0.0)
      b_c2 = wp.vec3(0.0)
      b_c3 = wp.vec3(0.0)
      weakest = int(0)
      weak_y = float(0.0)
      next_li = int(-1)
      next_y = float(0.0)
      next_c = wp.vec3(0.0)
      total = wp.vec3(0.0)
      casters = wp.vec3(0.0)

      spotted = (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
      for j in range(p.lit.nlight):
        light = punctual.fetch(p.lit, worldid, j)
        if not light.active:
          continue
        cast_sh = light.cast_shadow
        l_dir, l_dist, l_scale = punctual.eval_light(light, spotted, point, p.lit.falloff_floor)
        widen = light_evaluators.source_widening(light, l_dist)
        nol = wp.dot(normal, l_dir)
        if nol <= 0.0 or wp.length_sq(l_scale) <= 0.0:
          continue
        c = bsdf_b(lobes, normal, view, nov, l_dir, nol, l_scale, widen)
        if wp.length_sq(c) <= 0.0:
          continue
        total = total + c
        if cast_sh:
          casters = casters + c
          y = grading_color.luminance(c)
          if y > weak_y:
            ev_li = b_i0
            ev_c = b_c0
            if weakest == 0:
              ev_li, ev_c = b_i0, b_c0
              b_y0, b_i0, b_c0 = y, j, c
            elif weakest == 1:
              ev_li, ev_c = b_i1, b_c1
              b_y1, b_i1, b_c1 = y, j, c
            elif weakest == 2:
              ev_li, ev_c = b_i2, b_c2
              b_y2, b_i2, b_c2 = y, j, c
            else:
              ev_li, ev_c = b_i3, b_c3
              b_y3, b_i3, b_c3 = y, j, c
            if ev_li >= 0:
              next_li, next_y, next_c = shadow_budget.keep_untraced(ev_li, weak_y, ev_c, next_li, next_y, next_c)
            weakest, weak_y = 0, b_y0
            if b_y1 < weak_y:
              weakest, weak_y = 1, b_y1
            if b_y2 < weak_y:
              weakest, weak_y = 2, b_y2
            if b_y3 < weak_y:
              weakest, weak_y = 3, b_y3
          else:
            next_li, next_y, next_c = shadow_budget.keep_untraced(j, y, c, next_li, next_y, next_c)

      traced = wp.vec3(0.0)
      lit_traced = wp.vec3(0.0)
      lit_next = wp.vec3(0.0)
      for bk in range(5):
        bi = b_i0
        bc = b_c0
        if bk == 1:
          bi, bc = b_i1, b_c1
        elif bk == 2:
          bi, bc = b_i2, b_c2
        elif bk == 3:
          bi, bc = b_i3, b_c3
        elif bk == 4:
          bi, bc = next_li, next_c
        if bi < 0:
          continue
        if bk < 4:
          traced = traced + bc
        bl = punctual.fetch(p.lit, worldid, bi)
        sh_dir = -bl.dir
        max_d = wp.static(UNBOUNDED_SHADOW_DIST)
        if bl.type != wp.static(punctual.LIGHT_DIRECTIONAL):
          to_t = bl.pos - sh_origin
          d = wp.length(to_t)
          if d > 1.0e-6:
            sh_dir = to_t / wp.max(d, 1.0e-12)
            max_d = d * wp.static(area_lights.SHADOW_END)
          else:
            max_d = 0.0
        if max_d <= 0.0 or not _fast_trace_any(p, worldid, sh_origin, sh_dir, max_d):
          if bk < 4:
            lit_traced = lit_traced + bc
          else:
            lit_next = bc

      shaded = shadow_budget.ratio_estimate(total, casters, traced, lit_traced)
      if next_li >= 0 and next_y > 0.0:
        margin = wp.clamp((weak_y - next_y) / wp.max(weak_y, 1.0e-30), 0.0, 1.0)
        shaded_more = shadow_budget.ratio_estimate(total, casters, traced + next_c, lit_traced + lit_next)
        shaded = shaded_more + (shaded - shaded_more) * margin
      return shaded

    return _fast_direct_budgeted

  # --- 4 fixed lean 1-SPP inline PBR raygen entrypoints ---
  def _define_fast_raygen(name: str, *, textured: bool, coated: bool) -> None:  # noqa: C901, PLR0915
    lobes_fn = lobes_coated if coated else lobes_uncoated
    bsdf_fn = bsdf_coated if coated else bsdf_uncoated
    eval_surface_fn = _make_fast_eval_surface(textured=textured, coated=coated)
    indirect_fn = _make_fast_indirect(coated=coated)
    direct_budget_fn = _make_fast_direct_budgeted(coated=coated)

    @_fast_program(module, name)
    def raygen_fast(p: FastLaunchParams):  # noqa: C901, PLR0915
      """Lean 1-SPP single-launch inline PBR raygen (bound-folds cleanly to pure 1-trace
      geometry-only depth/seg when `OUT_ANY_COLOR == 0`)."""
      tid = int(p.offset + wp.int64(native.optix_launch_index()))
      if tid >= p.total_threads:
        return
      has_color = out_on(p.out.bits, wp.static(OUT_ANY_COLOR))
      worldid, pix = _fast_decode_pixel(p, tid, has_color)
      if worldid < 0 or pix.camid == -1:
        return
      camid = pix.camid
      adr = camera.buffer_index(pix)
      cam_adr = pix.lens.adr
      npix = pix.width * pix.height
      lens_exp = pix.lens.exposure
      want_rgb = has_color and pix.want_rgb
      want_depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
      want_seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))

      origin, direction, max_dist, depth_axis = pinhole_ray(p.cams, pix, 1, 0, 0)
      near_d = float(0.0)
      zfar = float(0.0)
      depth_z = float(1.0)
      if want_depth:
        near_d = camera.near_ray_dist(depth_axis, pix.lens.znear)
        zfar = pix.lens.zfar
        depth_z = -depth_axis[2]

      spread = float(0.0)
      width = float(0.0)
      head_dir = wp.vec3(0.0)
      if want_rgb:
        spread, width = pinhole_cone(p.cams, pix)
        if (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0:
          head_dir = camera.headlight_dir(pix)
      # `pix` and `depth_axis` are 100% dead before the primary `optixTrace`!
      hit = _fast_trace_closest(p, worldid, origin, direction, max_dist)

      alpha_on = (p.trace_flags & wp.static(FAST_ALPHA_BLEND)) != 0
      if not alpha_on:
        if want_depth or want_seg:
          _fast_write_geometry(p.out, p.trace_flags, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit)
        if not want_rgb:
          return

      if hit.instance_id == -1:
        if alpha_on and (want_depth or want_seg):
          _fast_write_geometry(p.out, p.trace_flags, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit)
        if want_rgb:
          rad = bg_fn(p.env, p.env.params, worldid, direction, spread, True)
          _fast_write_pixel(p.env, p.out, p.cams.lens.shape[0], worldid, camid, adr, cam_adr, npix, lens_exp, rad, 0.0)
        return

      point = origin + direction * hit.dist
      cone = width + spread * hit.dist
      surf, normal = eval_surface_fn(
        p.geo, p.geo.cut, p.trace_flags, worldid, hit, point, direction, cone  # pyrefly: ignore[bad-argument-type]
      )
      if alpha_on:
        if surf.alpha < 1.0:
          wp.array(ptr=p.alpha_tile_ptr, dtype=wp.uint8, shape=(p.alpha_tile_len,))[tid >> 5] = wp.uint8(1)
          return
        if want_depth or want_seg:
          _fast_write_geometry(p.out, p.trace_flags, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit)
        if not want_rgb:
          return

      ep = p.env.params
      world_exp = exposure_at(p.env.exposure, worldid)
      rt_flags = p.geo.rt.flags
      if (rt_flags & wp.static(toggles.UNLIT)) != 0:
        u_rad = surf.base_color / world_exp + emission_radiance(surf.emissive, world_exp, ep.relative_emission)
        _fast_write_pixel(p.env, p.out, p.cams.lens.shape[0], worldid, camid, adr, cam_adr, npix, lens_exp, u_rad, 1.0)
        return

      view = -direction
      nov = wp.max(wp.dot(normal, view), 1.0e-4)
      lobes = lobes_fn(p.env.dfg_lut, surf, nov)

      emitted = emission_radiance(surf.emissive, world_exp, ep.relative_emission)
      if wp.static(coated):
        emitted = surface.coat_emission(lobes, emitted)

      rad = emitted + indirect_fn(p.env, worldid, lobes, surf, point, normal, view, nov, spread)
      sh_origin = surf.origin
      # `surf` is now 100% dead before direct lighting and shadow traces!

      # Hoist headlight OUT of the shadow loop (headlights never cast shadows).
      if (rt_flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0:
        head = ep.headlight_color * (ep.headlight_intensity / world_exp)
        if wp.length_sq(head) > 0.0:
          h_dir = -head_dir
          h_nol = wp.dot(normal, h_dir)
          if h_nol > 0.0:
            rad = rad + bsdf_fn(lobes, normal, view, nov, h_dir, h_nol, head, 0.0)

      # Inline direct punctual light loop + immediate hard shadow rays (0 B DRAM, 0 atomics).
      shadowed = (rt_flags & wp.static(toggles.SHADOWS)) != 0 and (p.geo.bits2 & wp.static(toggles.SHADOWS)) != 0
      if shadowed and p.geo.rt.budget > 0:
        rad = rad + direct_budget_fn(p, worldid, lobes, point, normal, sh_origin, view, nov)
      else:
        for j in range(p.lit.nlight):
          light = punctual.fetch(p.lit, worldid, j)
          if not light.active:
            continue
          cast_sh = light.cast_shadow
          is_dir = light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
          l_pos = light.pos
          l_dir, l_dist, l_scale = punctual.eval_light(
            light, (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0, point, p.lit.falloff_floor
          )
          widen = light_evaluators.source_widening(light, l_dist)
          # `light` (132 B) is now 100% dead before `bsdf_fn` and `_fast_trace_any`!
          nol = wp.dot(normal, l_dir)
          if nol > 0.0 and wp.length_sq(l_scale) > 0.0:
            c = bsdf_fn(lobes, normal, view, nov, l_dir, nol, l_scale, widen)
            if shadowed and cast_sh and wp.length_sq(c) > 0.0:
              sh_dir = l_dir
              max_d = wp.static(UNBOUNDED_SHADOW_DIST)
              if not is_dir:
                to_t = l_pos - sh_origin
                d = wp.length(to_t)
                if d > 1.0e-6:
                  sh_dir = to_t / wp.max(d, 1.0e-12)
                  max_d = d * wp.static(area_lights.SHADOW_END)
                else:
                  max_d = 0.0
              if max_d <= 0.0 or not _fast_trace_any(p, worldid, sh_origin, sh_dir, max_d):
                rad = rad + c
            else:
              rad = rad + c

      _fast_write_pixel(p.env, p.out, p.cams.lens.shape[0], worldid, camid, adr, cam_adr, npix, lens_exp, rad, 1.0)

  def _define_fast_alpha_tail() -> None:  # noqa: C901, PLR0915
    """Dedicated 2nd-pass raygen for tiles marked by Launch 1 (`alpha_tile[tid >> 5] != 0`):
    99.9% of warps exit on instruction 2 in ~0.5 ms while Launch 1 stays at full 80-reg speed."""
    eval_surface_fn = _make_fast_eval_surface(textured=True, coated=True)
    indirect_fn = _make_fast_indirect(coated=True)
    direct_budget_fn = _make_fast_direct_budgeted(coated=True)

    @_fast_program(module, FAST_ALPHA_TAIL)
    def raygen_fast_alpha_tail(p: FastLaunchParams):  # noqa: C901, PLR0915
      tid = int(p.offset + wp.int64(native.optix_launch_index()))
      if tid >= p.total_threads:
        return
      if wp.array(ptr=p.alpha_tile_ptr, dtype=wp.uint8, shape=(p.alpha_tile_len,))[tid >> 5] == wp.uint8(0):
        return
      has_color = out_on(p.out.bits, wp.static(OUT_ANY_COLOR))
      worldid, pix = _fast_decode_pixel(p, tid, has_color)
      if worldid < 0 or pix.camid == -1:
        return
      camid = pix.camid
      adr = camera.buffer_index(pix)
      cam_adr = pix.lens.adr
      npix = pix.width * pix.height
      lens_exp = pix.lens.exposure
      want_rgb = has_color and pix.want_rgb
      want_depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
      want_seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))

      origin, direction, max_dist, depth_axis = pinhole_ray(p.cams, pix, 1, 0, 0)
      near_d = float(0.0)
      zfar = float(0.0)
      depth_z = float(1.0)
      if want_depth:
        near_d = camera.near_ray_dist(depth_axis, pix.lens.znear)
        zfar = pix.lens.zfar
        depth_z = -depth_axis[2]

      spread = float(0.0)
      width = float(0.0)
      head_dir = wp.vec3(0.0)
      if want_rgb:
        spread, width = pinhole_cone(p.cams, pix)
        if (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0:
          head_dir = camera.headlight_dir(pix)

      ep = p.env.params
      rt_flags = p.geo.rt.flags
      shadowed = (rt_flags & wp.static(toggles.SHADOWS)) != 0 and (p.geo.bits2 & wp.static(toggles.SHADOWS)) != 0
      cull_on = (rt_flags & wp.static(toggles.BACKFACE_CULLING)) != 0 and (
        p.geo.bits2 & wp.static(toggles.BACKFACE_CULLING)
      ) != 0

      cur_origin = origin
      rem_dist = max_dist
      travelled = float(0.0)
      acc_rad = wp.vec3(0.0)
      throughput = float(1.0)
      covered = float(0.0)
      aov_written = bool(False)
      need_bg = bool(False)
      max_steps = wp.max(ep.max_layers, 1)

      for step in range(max_steps):
        hit = _fast_trace_closest(p, worldid, cur_origin, direction, rem_dist)
        if hit.instance_id == -1:
          if want_rgb:
            need_bg = True
          break

        point = cur_origin + direction * hit.dist
        hit_dist_total = travelled + hit.dist
        cone = width + spread * hit_dist_total
        surf, normal = eval_surface_fn(
          p.geo, p.geo.cut, p.trace_flags, worldid, hit, point, direction, cone  # pyrefly: ignore[bad-argument-type]
        )

        a = surf.alpha
        if a < 1.0 and hit.instance_id >= 0 and cull_on:
          if (p.geo.instance_twosided[hit.instance_id] & wp.static(CLOSED_PANE)) != 0:
            ac = wp.clamp(a, 0.0, 1.0)
            a = ac * (2.0 - ac)
        opacity = wp.clamp(a, 0.0, 1.0)

        invisible_blend = opacity <= wp.static(AOV_TRANSPARENT_EPS)
        if not aov_written and not invisible_blend:
          if want_depth or want_seg:
            obs_hit = hit
            obs_hit.dist = hit_dist_total
            _fast_write_geometry(
              p.out, p.trace_flags, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, obs_hit
            )
          aov_written = True
          covered = 1.0
          if not want_rgb:
            return

        layer_w = throughput * opacity
        next_t = throughput * (1.0 - opacity)
        stop_after = next_t < 1.0e-3
        if not stop_after:
          offset_sign = wp.where(wp.dot(direction, hit.normal) >= 0.0, 1.0, -1.0)
          cur_origin = point + hit.normal * (offset_sign * ray_offset(point, offset_floor(p.geo, hit.instance_id)))
          travelled = hit_dist_total
          rem_dist = wp.max(max_dist - travelled, 0.0)
          throughput = next_t

        if want_rgb and layer_w > 0.0:
          world_exp = exposure_at(p.env.exposure, worldid)
          if (rt_flags & wp.static(toggles.UNLIT)) != 0:
            l_rad = surf.base_color / world_exp + emission_radiance(surf.emissive, world_exp, ep.relative_emission)
            acc_rad = acc_rad + l_rad * layer_w
          else:
            view = -direction
            nov = wp.max(wp.dot(normal, view), 1.0e-4)
            lobes = lobes_coated(p.env.dfg_lut, surf, nov)
            emitted = surface.coat_emission(lobes, emission_radiance(surf.emissive, world_exp, ep.relative_emission))
            l_rad = emitted + indirect_fn(p.env, worldid, lobes, surf, point, normal, view, nov, spread)
            sh_origin = surf.origin

            if (rt_flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0:
              head = ep.headlight_color * (ep.headlight_intensity / world_exp)
              if wp.length_sq(head) > 0.0:
                h_dir = -head_dir
                h_nol = wp.dot(normal, h_dir)
                if h_nol > 0.0:
                  l_rad = l_rad + bsdf_coated(lobes, normal, view, nov, h_dir, h_nol, head, 0.0)

            if shadowed and p.geo.rt.budget > 0:
              l_rad = l_rad + direct_budget_fn(p, worldid, lobes, point, normal, sh_origin, view, nov)
            else:
              for j in range(p.lit.nlight):
                light = punctual.fetch(p.lit, worldid, j)
                if not light.active:
                  continue
                cast_sh = light.cast_shadow
                is_dir = light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
                l_pos = light.pos
                l_dir, l_dist, l_scale = punctual.eval_light(
                  light, (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0, point, p.lit.falloff_floor
                )
                widen = light_evaluators.source_widening(light, l_dist)
                nol = wp.dot(normal, l_dir)
                if nol > 0.0 and wp.length_sq(l_scale) > 0.0:
                  c = bsdf_coated(lobes, normal, view, nov, l_dir, nol, l_scale, widen)
                  if shadowed and cast_sh and wp.length_sq(c) > 0.0:
                    sh_dir = l_dir
                    max_d = wp.static(UNBOUNDED_SHADOW_DIST)
                    if not is_dir:
                      to_t = l_pos - sh_origin
                      d = wp.length(to_t)
                      if d > 1.0e-6:
                        sh_dir = to_t / wp.max(d, 1.0e-12)
                        max_d = d * wp.static(area_lights.SHADOW_END)
                      else:
                        max_d = 0.0
                    if max_d <= 0.0 or not _fast_trace_any(p, worldid, sh_origin, sh_dir, max_d):
                      l_rad = l_rad + c
                  else:
                    l_rad = l_rad + c

            acc_rad = acc_rad + l_rad * layer_w

        if stop_after:
          break
        if step == max_steps - 1:
          if want_rgb:
            need_bg = True
          break

      if not aov_written:
        if want_depth or want_seg:
          _fast_write_geometry(
            p.out, p.trace_flags, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, no_hit(0.0)
          )
        if not want_rgb:
          return

      if need_bg:
        acc_rad = acc_rad + bg_fn(p.env, ep, worldid, direction, spread, True) * throughput

      _fast_write_pixel(p.env, p.out, p.cams.lens.shape[0], worldid, camid, adr, cam_adr, npix, lens_exp, acc_rad, covered)

  if alpha_tail:
    _define_fast_alpha_tail()
  else:
    _define_fast_raygen(FAST_PBR_NOTEX, textured=False, coated=False)
    _define_fast_raygen(FAST_PBR_COAT_NOTEX, textured=False, coated=True)
    _define_fast_raygen(FAST_PBR_TEX, textured=True, coated=False)
    _define_fast_raygen(FAST_PBR_COAT_TEX, textured=True, coated=True)

  # --- Fixed miss and closest-hit programs (reading ONLY __constant__ FastLaunchParams) ---
  @_fast_program(module, "__miss__render")
  def miss(_p: FastLaunchParams):
    """Clears occlusion hit flag on miss."""
    native.optix_payload_type_both()
    native.optix_miss()

  @_fast_program(module, "__closesthit__triangle")
  def closesthit_triangle(p: FastLaunchParams):
    """Triangle closest hit: barycentrics and packed world face normal."""
    native.optix_payload_type_camera()
    normal = wp.uint32(0)
    if (p.trace_flags & wp.static(THIN_MESH)) != 0:
      worldid, gi = hits.instance_of(native.optix_payload_world(), native.optix_instance_id())
      box = False
      if (p.trace_flags & wp.static(THIN_BOX)) != 0 and gi < wp.static(rt_trace.FLEX_INSTANCE):
        box = p.geo.instance_type[gi] == int(ShapeType.BOX)
      if not box:
        n = _fast_triangle_normal(p, worldid, gi, native.optix_primitive_index())
        normal = pack_unit(native.optix_object_to_world_normal(n))
    native.optix_closesthit_triangle(normal, native.optix_instance_id())

  @_fast_program(module, "__closesthit__custom")
  def closesthit_custom(_p: FastLaunchParams):
    """Custom-primitive closest hit: forwards intersection attributes."""
    native.optix_payload_type_camera()
    native.optix_closesthit_custom()

  # --- Lean any-hit programs (per-world shared visibility gate only; no alpha-cutout bloat) ---
  @wp.func(inline=True)
  def _fast_anyhit_triangle_hidden(p: FastLaunchParams) -> bool:
    if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) == 0:
      return False
    world = native.optix_payload_world()
    if world < wp.static(rt_trace.SHARED_RAY):
      return False
    worldid, gi = hits.instance_of(world, native.optix_instance_id())
    if gi >= wp.static(rt_trace.FLEX_INSTANCE):
      return False
    return not instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi)

  @_fast_program(module, "__anyhit__triangle")
  def anyhit_triangle(p: FastLaunchParams):
    native.optix_payload_type_camera()
    if _fast_anyhit_triangle_hidden(p):
      native.optix_ignore_intersection()

  @_fast_program(module, "__anyhit__triangle_shadow")
  def anyhit_triangle_shadow(p: FastLaunchParams):
    native.optix_payload_type_shadow()
    if _fast_anyhit_triangle_hidden(p):
      native.optix_ignore_intersection()

  @_fast_program(module, "__closesthit__curve")
  def closesthit_curve(p: FastLaunchParams):
    native.optix_payload_type_camera()
    d, n, gi = _common.curve_hit(
      p.geo,
      p.curve_instance,
      False,
      native.optix_primitive_index(),
      native.optix_world_ray_origin(),
      native.optix_world_ray_direction(),
      native.optix_ray_tmax(),
    )
    native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

  @_fast_program(module, "__closesthit__curve_shared")
  def closesthit_curve_shared(p: FastLaunchParams):
    native.optix_payload_type_camera()
    d, n, gi = _common.curve_hit(
      p.geo,
      p.shared_curve_instance,
      True,
      native.optix_primitive_index(),
      native.optix_world_ray_origin(),
      native.optix_world_ray_direction(),
      native.optix_ray_tmax(),
    )
    native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

  @wp.func(inline=True)
  def _fast_anyhit_curve_shared_hidden(p: FastLaunchParams) -> bool:
    if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) == 0:
      return False
    worldid = native.optix_payload_world() - wp.static(rt_trace.SHARED_RAY)
    gi = p.shared_curve_instance[native.optix_primitive_index()]
    return not instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi)

  @_fast_program(module, "__anyhit__curve_shared")
  def anyhit_curve_shared(p: FastLaunchParams):
    native.optix_payload_type_camera()
    if _fast_anyhit_curve_shared_hidden(p):
      native.optix_ignore_intersection()

  @_fast_program(module, "__anyhit__curve_shared_shadow")
  def anyhit_curve_shared_shadow(p: FastLaunchParams):
    native.optix_payload_type_shadow()
    if _fast_anyhit_curve_shared_hidden(p):
      native.optix_ignore_intersection()

  # --- Custom-primitive intersection programs (ellipsoid / cylinder, world + shared) ---
  def _define_custom(gtype: int, shared: bool, shadow: bool) -> None:
    name = intersection_name(gtype, shared=shared, shadow=shadow)
    ell = gtype == int(ShapeType.ELLIPSOID)

    @_fast_program(module, name)
    def intersect_custom(p: FastLaunchParams):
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
      d, n = _common.prim_hit(p.geo, worldid, gi, pnt, vec, wp.static(ell), wp.static(shared))
      if d < 0.0:
        return
      cull = (int(native.optix_ray_mask()) & wp.static(rt_trace.RAY_MASK_CULL)) != 0
      if cull and (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        cull = (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
      d = culled(vec, cull, d, n)
      if d < 0.0:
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


def build_thin_fast() -> wp.Module:
  """Defines the core 4-raygen opaque 1-SPP inline fast-path OptiX module (zero `FAST_ALPHA_TAIL`
  compile cost on 100% opaque `FAST` scenes)."""
  return _build_thin_fast_module(alpha_tail=False)


def build_thin_fast_alpha() -> wp.Module:
  """Defines the lazy companion OptiX module containing `FAST_ALPHA_TAIL` (compiled on demand
  only when a `FAST` scene enables `alpha_blend`)."""
  return _build_thin_fast_module(alpha_tail=True)
