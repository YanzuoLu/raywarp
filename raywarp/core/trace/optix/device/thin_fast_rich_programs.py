"""Separate LAZY companion OptiX inline fast-path module (`raywarp_optix_thin_fast_rich`).

NEVER compiled or loaded when running core 1-SPP opaque pinhole `FAST` renders (which stay on
`raywarp_optix_thin_fast`). Lazily compiled once per `arch` (0.0 s NVRTC recompile forever) and
specialized via `OptixModuleCompileBoundValueEntry` whenever a frame uses any rich inline feature:
- `__raygen__fast_refl`: 1-bounce dominant specular/metallic reflections (`BALANCED` + optional
  `QUALITY` sun-shadowed reflections), non-pinhole cameras (`DISTORTION`/fisheye), extra AOVs
  (`normal`, `albedo`, `position`, `uv`, `roughness`, `metallic`, `emission`, `semantic`,
  `material`), and optional TAA jitter + primary vis export.
- `__raygen__fast_glass`: `QUALITY` / `BALANCED` glass & translucent layers (Fresnel reflection,
  Snell refraction, Beer-Lambert absorption, 2-slot nested dielectric stack, analytic exit faces,
  tinted/translucent shadow transmittance, optional 1-bounce dominant reflections, distortion,
  extra AOVs, and TAA motion).
- `__raygen__fast_spp`: thread-per-sample multi-SPP (`aa.spp > 1`, ZERO `for sy/sx` loop!) with
  tile-coherent `(tile_global, sub, lane)` dispatch (0 intra-warp atomic conflicts), scalar
  `wp.atomic_add` into a float32 accumulation buffer, and a tiny Warp finalize pass.

Also provides two tiny `enable_backward=False` Warp helper kernels:
- `make_finalize_spp_accum()`: converts `spp_accum` -> `store_hdr` + `display_fn` + `write_display`.
- `make_write_rich_motion()`: computes exact `motion` / `flow_status` / `tmp.gz` for TAA from
  the primary `(vis_inst, vis_t)` written by `__raygen__fast_refl` / `__raygen__fast_glass`.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
from collections.abc import Callable
from typing import Final, Literal, cast

import warp as wp

from raywarp._base.types import (
  COAT_ROUGHNESS_SHIFT,
  COAT_WEIGHT_SHIFT,
  DEFAULT_MATERIAL_PARAMS,
  MEDIUM_IOR,
  ROW_MEDIUM,
  TWO_SIDED,
  LayerFlag,
  MaterialUvMapping,
  MeshAdr,
  ProjectionType,
  ShadingFlag,
  ShapeType,
  TexRole,
  tex_affine,
  uv_xform,
)
from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp._base.warp_structs import struct_mirror
from raywarp.core.build.kernel_cache.local_cache import ModuleRecord
from raywarp.core.kernels import ambient, first_hit, layer, lighting, native, reflections, surface
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_ALPHA,
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_EMISSION,
  OUT_FIRST,
  OUT_HDR,
  OUT_METALLIC,
  OUT_MISS_FAR,
  OUT_MISS_INF,
  OUT_NORMAL,
  OUT_ROUGHNESS,
  OUT_SEG,
  OUT_SEG_SEMANTIC,
  put1,
  put3,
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
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, i32s, u32s
from raywarp.core.kernels.abi.tables import (
  batched,
  batched1d,
  emission_radiance,
  exposure_at,
  in_table,
  instance_rgba,
  instance_visible,
  material_rgba,
  material_value,
  table_row,
)
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  CAM_DISTORTION,
  CAM_PINHOLE,
  THIN_ALPHA_CUTOUT,
  THIN_BOX,
  THIN_CENTRED_FIRST,
  THIN_CULL,
  THIN_LEAVE_GLASS,
  THIN_MESH,
  THIN_PLANES,
  THIN_REFLECT,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_SINGLE_CAM,
  THIN_TINTED_SHADOWS,
  THIN_TRANSLUCENT_SHADOWS,
  THIN_TWO_SIDED,
  THIN_WORLD,
  THIN_WORLD_UV,
  WAVEFRONT_FAST_FEATURES,
  WAVEFRONT_FEATURES,
  WavefrontGeo,
  _wf_blend_smooth,
  _wf_layer_count,
  _wf_smooth_exit_normal,
  wf_kernel_options,
)
from raywarp.core.post.grading import color as grading_color
from raywarp.core.post.grading.transform import make_display
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import probes as gi_probes
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import ltc, punctual, sources
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import brdf, evaluate, maps, material, texture
from raywarp.core.shade.materials import flex as flex_lib
from raywarp.core.shade.materials.material import LayerConstants, LayeredMaterials, Lobes, Surface, SurfaceExt
from raywarp.core.shade.materials.octahedral import oct_decode, oct_encode, pack_unit, unpack_unit
from raywarp.core.shade.materials.shape_normal import face_viewer, make_shape_normal
from raywarp.core.shade.materials.uv_frame import make_mapped, make_uv_frame
from raywarp.core.shade.materials.uv_maps import make_taps, make_uv_maps
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.core.shade.reflections import local_probes as local_probes_lib
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.shade.shadows import compaction as shadow_compaction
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
from raywarp.core.trace.optix.device.thin_fast_programs import (
  FAST_FLEX,
  FAST_UNIFORM_MULTICAM,
  OUT_ANY_COLOR,
  _fast_coat_row,
  _fast_div,
  bound_layout_of,
  optix_device_source_digest,
)
from raywarp.core.trace.optix.device.thin_programs import intersection_name
from raywarp.core.trace.rays import camera, primary
from raywarp.core.trace.rays import seeds as ray_seeds

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Semantic names of the 5 lazy split rich companion modules (`refl`, `bounce`, `glass`,
# `glass_bounce`, `spp`) and their dedicated raygen entrypoints. Splitting primary shading from
# 1-bounce compacted reflection tracing cuts NVRTC compile time, drops primary register pressure
# (raising SM occupancy on all matte & glossy pixels), and runs bounce rays at 100% warp density.
type RichKind = Literal["refl", "glass", "glass_opaque", "spp", "bounce", "glass_bounce"]
RICH_KIND_REFL: Final[RichKind] = "refl"
RICH_KIND_GLASS: Final[RichKind] = "glass"
RICH_KIND_GLASS_OPAQUE: Final[RichKind] = "glass_opaque"
RICH_KIND_SPP: Final[RichKind] = "spp"
RICH_KIND_BOUNCE: Final[RichKind] = "bounce"
RICH_KIND_GLASS_BOUNCE: Final[RichKind] = "glass_bounce"
RICH_KINDS: Final[tuple[RichKind, ...]] = (
  RICH_KIND_REFL,
  RICH_KIND_GLASS,
  RICH_KIND_GLASS_OPAQUE,
  RICH_KIND_SPP,
  RICH_KIND_BOUNCE,
  RICH_KIND_GLASS_BOUNCE,
)
RICH_MODULE_NAME: Final = "raywarp_optix_thin_fast_rich"
RICH_MODULE_NAMES: Final[dict[RichKind, str]] = {
  RICH_KIND_REFL: "raywarp_optix_thin_fast_refl",
  RICH_KIND_GLASS: "raywarp_optix_thin_fast_glass",
  RICH_KIND_GLASS_OPAQUE: "raywarp_optix_thin_fast_glass_opaque",
  RICH_KIND_SPP: "raywarp_optix_thin_fast_spp",
  RICH_KIND_BOUNCE: "raywarp_optix_thin_fast_bounce",
  RICH_KIND_GLASS_BOUNCE: "raywarp_optix_thin_fast_glass_bounce",
}
RICH_REFL: Final = "__raygen__fast_refl"
RICH_GLASS: Final = "__raygen__fast_glass"
RICH_GLASS_OPAQUE: Final = "__raygen__fast_glass_opaque"
RICH_SPP: Final = "__raygen__fast_spp"
RICH_BOUNCE: Final = "__raygen__fast_refl_bounce"
RICH_GLASS_BOUNCE: Final = "__raygen__fast_glass_bounce"
RICH_RAYGENS: Final = (
  RICH_REFL,
  RICH_GLASS,
  RICH_GLASS_OPAQUE,
  RICH_SPP,
  RICH_BOUNCE,
  RICH_GLASS_BOUNCE,
)
RICH_RAYGEN_BY_KIND: Final[dict[RichKind, str]] = {
  RICH_KIND_REFL: RICH_REFL,
  RICH_KIND_GLASS: RICH_GLASS,
  RICH_KIND_GLASS_OPAQUE: RICH_GLASS_OPAQUE,
  RICH_KIND_SPP: RICH_SPP,
  RICH_KIND_BOUNCE: RICH_BOUNCE,
  RICH_KIND_GLASS_BOUNCE: RICH_GLASS_BOUNCE,
}
RICH_KIND_BY_RAYGEN: Final[dict[str, RichKind]] = {
  RICH_REFL: RICH_KIND_REFL,
  RICH_GLASS: RICH_KIND_GLASS,
  RICH_GLASS_OPAQUE: RICH_KIND_GLASS_OPAQUE,
  RICH_SPP: RICH_KIND_SPP,
  RICH_BOUNCE: RICH_KIND_BOUNCE,
  RICH_GLASS_BOUNCE: RICH_KIND_GLASS_BOUNCE,
}
RICH_MAX_REGISTERS: Final = 128

# Flat `uint64` pointer-table slot indices for the K030 compacted glass continuation queue
# (`AUX_GLASS_QUEUE_PTR`, +0 B in `__constant__` params, 0 B `.local` stack).
GQ_COUNT: Final = 0
GQ_CAPACITY: Final = 1
GQ_SLOTS: Final = 2
GQ_PTRS_LEN: Final = 3

# Flat `uint64` pointer-table slot indices for the compacted 2-pass reflection queue
# (`RichLaunchParams.refl_queue_ptr`, +8 B in `__constant__` params, 0 B `.local` stack).
RQ_COUNT: Final = 0
RQ_CAPACITY: Final = 1
RQ_PIX_ID: Final = 2
RQ_PRIM_RAD: Final = 3
RQ_ORIGIN: Final = 4
RQ_RAY_DIR: Final = 5
RQ_OPEN_RGB: Final = 6
RQ_WEIGHT: Final = 7
RQ_CONE_SPREAD: Final = 8
RQ_NORMALS_HEAD: Final = 9
RQ_COAT_DIR: Final = 10
RQ_COAT_SPREAD: Final = 11
RQ_COAT_OPEN: Final = 12
RQ_COAT_WEIGHT: Final = 13
RQ_GLASS_ACCUM: Final = 14
RQ_GLASS_RESOLVE: Final = 15
RQ_GLASS_RES_CAP: Final = 16
RQ_PTRS_LEN: Final = 17

# Flat `uint64` aux pointer/metadata table indices packed behind `RichLaunchParams.aux_ptrs`
# (reclaims ~280 B from `__constant__` `RichLaunchParams`, keeping it `<= 7,550 B < 7,680 B`).
AUX_FACE_NORMAL_PTR: Final = 0
AUX_FACE_NORMAL_LEN: Final = 1
AUX_SPP_ACCUM_PTR: Final = 2
AUX_JITTER_PTR: Final = 3
AUX_VIS_INST_PTR: Final = 4
AUX_VIS_T_PTR: Final = 5
AUX_SEED_PTR: Final = 6
AUX_TEMPORAL_FRAME_PTR: Final = 7
AUX_RS_POS_PTR: Final = 8
AUX_RS_ROT_PTR: Final = 9
AUX_RS_STRIDE: Final = 10
AUX_RS_NCAM: Final = 11
AUX_SOFT_BUF_PTR: Final = 12
AUX_UNSH_BUF_PTR: Final = 13
AUX_SOFT_META_PTR: Final = 14
AUX_SH_COMPACT_PTR: Final = 15
AUX_REFL_QUEUE_PTR: Final = 16
AUX_CURVE_INST_PTR: Final = 17
AUX_CURVE_INST_LEN: Final = 18
AUX_PRIM_CODE_PTR: Final = 19
AUX_PRIM_CODE_COLS: Final = 20
AUX_SHARED_CURVE_PTR: Final = 21
AUX_SHARED_CURVE_LEN: Final = 22
AUX_SHARED_PRIM_PTR: Final = 23
AUX_SHARED_PRIM_COLS: Final = 24
AUX_GLASS_QUEUE_PTR: Final = 25
AUX_SVGF_DIFF_IRRAD_PTR: Final = 26
AUX_SVGF_SPEC_RAD_PTR: Final = 27
AUX_SVGF_DIFF_ALBEDO_PTR: Final = 28
AUX_SVGF_REFL_DIST_PTR: Final = 29
AUX_PTRS_LEN: Final = 30

# Cosine threshold for Base + Clearcoat Single-Ray Merge (`dot(base_dir, coat_dir) > 0.999`,
# < 2.56 deg; exact sky-miss radiance preserved, < 0.002 sRGB parity on coated hits).
COAT_MERGE_COS: Final = 0.999

# Bound-folded single-projection `cam_model` constants (disjoint from PINHOLE=0 / DISTORTION=1).
# Binding the active projection lets OptiX LLVM fold away the other 3 distortion models completely.
RICH_CAM_OPENCV: Final = 2
RICH_CAM_FISHEYE: Final = 3
RICH_CAM_FTHETA: Final = 4
RICH_CAM_DOUBLE_SPHERE: Final = 5

# Rich-only bound trace flags (disjoint from `wf_common.THIN_*` and `FAST_*`; `RICH_CENTRED_FIRST`
# aliases `THIN_CENTRED_FIRST` = bit 11, `RICH_VISIBLE_LIGHTS` reuses unused bit 16, and
# `RICH_SVGF` reuses unused `THIN_MULTI_SPP` = bit 18).
RICH_VISIBLE_LIGHTS: Final = 1 << 16
RICH_SVGF: Final = 1 << 18
RICH_TEXTURED: Final = 1 << 20
RICH_COATED: Final = 1 << 21
RICH_TAA_MOTION: Final = 1 << 22
RICH_CENTRED_FIRST: Final = THIN_CENTRED_FIRST
RICH_SOFT_SHADOWS: Final = 1 << 23
RICH_LIGHT_GRID: Final = 1 << 24
RICH_LIGHT_PANELS: Final = 1 << 25
RICH_ANISO: Final = 1 << 26
# Bits 27 and 28 are reserved by `FAST_UNIFORM_MULTICAM` and `FAST_FLEX` (`thin_fast_programs.py`).
RICH_LIGHT_CAP: Final = 1 << 29
RICH_ROLLING_SHUTTER: Final = 1 << 30

# Maximum inline soft-shadow sample count supported in `thin_fast_rich` & `thin_fast_software_rich`.
RICH_MAX_SHADOW_SAMPLES: Final = 8

# Maximum top-K exact lights ranked inline in `thin_fast_rich` (BALANCED=4, QUALITY=8, refl=2).
RICH_LIGHT_CAP_MAX: Final = 8
_RichTopIds = wp.types.vector(length=RICH_LIGHT_CAP_MAX, dtype=int)

_MESH: Final = int(ShapeType.MESH)
_SDF: Final = int(ShapeType.SDF)
_COAT_OPENPBR: Final = int(LayerFlag.COAT_OPENPBR)
_TRANSMISSIVE: Final = int(ShadingFlag.TRANSMISSIVE)
_NO_METALLIC: Final = DEFAULT_MATERIAL_PARAMS[0]
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]
_NO_REFLECTANCE: Final = DEFAULT_MATERIAL_PARAMS[2]

_RICH_SURFACE_AOVS: Final = OUT_ALBEDO | OUT_NORMAL | OUT_ROUGHNESS | OUT_METALLIC | OUT_EMISSION
_RICH_HIT_AOVS: Final = OUT_FIRST & ~_RICH_SURFACE_AOVS

# Switch & bound masks for the rich companion module (isotropic 1-tap textures, clearcoat,
# reflections, glass/transmissive layers, and first-hit AOVs — zero 16-tap anisotropy bloat).
_RICH_SWITCHES: Final = (
  toggles.GI
  | toggles.ENV_LIT
  | toggles.ENV_BACKGROUND
  | toggles.SHADOWS
  | toggles.HEADLIGHT
  | toggles.BACKFACE_CULLING
  | toggles.TRANSPARENCY
)
_RICH_BOUND: Final = (
  toggles.SETTING_GI
  | toggles.SETTING_ENV_LIT
  | toggles.GEO_ALL
  | toggles.SHAPE_ALL
  | toggles.FLEX
  | toggles.FLEX_MATERIALS
  | toggles.SCENE_SPOT
  | toggles.SCENE_TWO_SIDED
  | toggles.SCENE_HORIZON_FADE
  | toggles.CLASS_AREA
  | toggles.CLASS_CULLING
  | toggles.CLASS_HEADLIGHT
  | toggles.CLASS_COAT
  | toggles.CLASS_LAYERS
  | toggles.CLASS_GLASS
  | toggles.CLASS_BASE_MAP
  | toggles.CLASS_MAPS
  | toggles.CLASS_MATERIALS
  | toggles.high(
    toggles.MAT_DIFFUSE_ROUGHNESS
    | toggles.MAT_SPECULAR_WEIGHT
    | toggles.MAT_VERTEX_COLORS
    | toggles.MAP_NORMAL
    | toggles.MAP_ORM
    | toggles.MAP_EMISSIVE
    | toggles.MAP_OPACITY
    | toggles.MAP_UV_SETS
    | toggles.MAP_WORLD_UV
    | toggles.MAP_LIVE_UV
    | toggles.SURF_TRANSMISSIVE
    | toggles.GLASS_SHAPES
    | toggles.TRANSPARENCY
  )
)

_RICH_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FAST_FEATURES,
  shape_types=tuple(int(t) for t in ShapeType),
  light_forms=0,
  area_lights=True,
  culling=True,
  light_panels=True,
  flex_materials=True,
  specular_weight=True,
  diffuse_roughness=True,
  textures=True,
  anisotropy=1,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  opacity_map=True,
  scaled_normal_map=True,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  vertex_colors=True,
  clearcoat=True,
  coat_layer=True,
  reflection=True,
  glossy=1,
  reflection_shadows=1,
  transparency=True,
  transmissive=True,
  refraction=True,
  glass_shapes=True,
  translucent_shadows=True,
  tinted_shadows=True,
  alpha_cutout=True,
  shadow_samples=1,
  sun_disc=False,
  horizon_fade=True,
  run_sampling=False,
  run_counts=False,
  switches=_RICH_SWITCHES,
  bound=_RICH_BOUND,
)

_RICH_FEATURES_ANISO: Final = dataclasses.replace(
  _RICH_FEATURES,
  anisotropy=toggles.TAPS_CAPACITY,
  bound=_RICH_BOUND | toggles.high(toggles.ANISOTROPY | toggles.RUN_COUNTS),
)

# Opaque subset for `refl` & `spp` (no glass/transmissive/refraction/translucent-shadow codegen).
_RICH_FEATURES_OPAQUE: Final = dataclasses.replace(
  _RICH_FEATURES,
  transparency=False,
  transmissive=False,
  refraction=False,
  glass_shapes=False,
  translucent_shadows=False,
  tinted_shadows=False,
)
_RICH_FEATURES_OPAQUE_ANISO: Final = dataclasses.replace(
  _RICH_FEATURES_OPAQUE,
  anisotropy=toggles.TAPS_CAPACITY,
  bound=_RICH_BOUND | toggles.high(toggles.ANISOTROPY | toggles.RUN_COUNTS),
)
# Lean 1-bounce reflection surface subset (1-tap isotropic, opaque, no opacity_map; keeps
# base/normal/ORM/emissive/scaled_normal/world_uv/live_uv/vertex_colors for exact parity).
_RICH_FEATURES_REFL: Final = dataclasses.replace(
  _RICH_FEATURES_OPAQUE,
  anisotropy=1,
  opacity_map=False,
)


@wp.struct
class RichMaterials:
  """Material carrier for the lazy rich companion OptiX module (embedded once as
  `RichOptixGeometry.cut` directly in `__constant__` `RichLaunchParams`).

  Extends `FastCoatMaterials` with `instance_optics` (glass IOR + Beer-Lambert extinction).
  """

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
  # OpenPBR clearcoat layer tables:
  material_layer: wp.array1d[LayerConstants]
  material_coat_color: wp.array2d[wp.vec3]
  material_coat_ior: wp.array2d[wp.float32]
  # Glass / solid dielectric optics (IOR + Beer-Lambert extinction + nested priority):
  instance_optics: wp.array2d[wp.vec4]
  surface_ext: wp.array2d[SurfaceExt]
  # OpenPBR specular weight & EON rough diffuse tables:
  material_shading: wp.array1d[wp.int32]
  material_specular_weight: wp.array2d[wp.float32]
  material_diffuse_roughness: wp.array2d[wp.float32]
  material_diffuse_source: wp.array1d[wp.vec2]
  # Alpha-cutout & emissive area-light panel tables (bound-gated in rich):
  material_alpha_cutoff: wp.array2d[wp.float32]
  mip_coverage: wp.float32
  instance_emitter_light: wp.array1d[wp.int32]


# Concrete OptiX geometry carrying `RichMaterials` once as `geo.cut` (zero duplicated tables).
RichOptixGeometry = optix_geometry_type(live_uv=True, carrier=RichMaterials)


def _rich_mats_from(mats: LayeredMaterials) -> RichMaterials:
  """Copies the material, clearcoat, and glass optics tables of `mats` into `RichMaterials`."""
  rm = RichMaterials()
  rm.mesh_adr = mats.mesh_adr
  rm.mesh_vert = mats.mesh_vert
  rm.mesh_normal = mats.mesh_normal
  rm.mesh_face = mats.mesh_face
  rm.material_texture = mats.material_texture
  rm.material_tex_affine = mats.material_tex_affine
  rm.material_tex_variation = mats.material_tex_variation
  rm.material_tex_uniform = mats.material_tex_uniform
  rm.texture_taps = mats.texture_taps
  rm.bits = mats.bits
  rm.material_tex_repeat = mats.material_tex_repeat
  rm.material_uv_world = mats.material_uv_world
  rm.material_emission = mats.material_emission
  rm.mesh_facetexcoord = mats.mesh_facetexcoord
  rm.mesh_facenormal = mats.mesh_facenormal
  rm.mesh_texcoord = mats.mesh_texcoord
  rm.material_base_metalness = mats.material_base_metalness
  rm.material_specular_roughness = mats.material_specular_roughness
  rm.material_reflectance = mats.material_reflectance
  rm.material_mirror = mats.material_mirror
  rm.instance_shading = mats.instance_shading
  rm.textures = mats.textures
  rm.tex_size = mats.tex_size
  rm.tex_layout = mats.tex_layout
  rm.mesh_facecolor = mats.mesh_facecolor
  rm.mesh_color = mats.mesh_color
  rm.material_uv_mapping = mats.material_uv_mapping
  rm.mesh_uv_second = mats.mesh_uv_second
  rm.material_layer = mats.material_layer
  rm.material_coat_color = mats.material_coat_color
  rm.material_coat_ior = mats.material_coat_ior
  rm.instance_optics = mats.instance_optics
  rm.surface_ext = mats.surface_ext
  rm.material_shading = mats.material_shading
  rm.material_specular_weight = mats.material_specular_weight
  rm.material_diffuse_roughness = mats.material_diffuse_roughness
  rm.material_diffuse_source = mats.material_diffuse_source
  rm.material_alpha_cutoff = mats.material_alpha_cutoff
  rm.mip_coverage = mats.mip_coverage
  rm.instance_emitter_light = mats.instance_emitter_light
  return rm


def rich_geo_from(geo: WavefrontGeo, mats: LayeredMaterials) -> OptixFields:
  """Packs `geo` (`WavefrontGeo`) and `mats` (`LayeredMaterials`) into one `RichOptixGeometry`."""
  rg = RichOptixGeometry()
  rg.instance_type = geo.instance_type
  rg.instance_mesh = geo.instance_mesh
  rg.instance_material = geo.instance_material
  rg.instance_size = geo.instance_size
  rg.instance_color = geo.instance_color
  rg.material_base_color = geo.material_base_color
  rg.color_rule = geo.color_rule
  rg.rt = geo.rt
  rg.bits = geo.bits
  rg.bits2 = geo.bits2
  rg.instance_pos = geo.instance_pos
  rg.instance_rot = geo.instance_rot
  rg.instance_shadow_transmit = geo.instance_shadow_transmit
  rg.instance_twosided = geo.instance_twosided
  rg.plane_ids = geo.plane_ids
  rg.pose_slot = geo.pose_slot
  rg.shared_pos = geo.shared_pos
  rg.shared_rot = geo.shared_rot
  rg.instance_visible = geo.instance_visible
  rg.visible_slot = geo.visible_slot
  rg.mesh_instance = geo.mesh_instance
  rg.enabled_instance_ids = geo.enabled_instance_ids
  rg.nmesh = geo.nmesh
  rg.flex_part = geo.flex_part
  rg.flex_uv = geo.flex_uv
  rg.flex_normal = geo.flex_normal
  rg.cut = cast(material.MaterialTables, _rich_mats_from(mats))
  rg.counters = geo.counters
  rg.ray_floor = geo.ray_floor
  rg.rt_handle = geo.rt_handle
  rg.rt_cell = geo.rt_cell
  rg.rt_grid = geo.rt_grid
  rg.rt_shared = geo.rt_shared
  return rg


@wp.struct
class RichLaunchParams:
  """Direct `__constant__` launch parameters (`<= 7,550 B`, well below `7,680 B` and OptiX's
  `8,192 B` cliff) for the lazy rich companion OptiX module. Infrequent aux pointers and curve/
  custom-primitive descriptors live behind the single `aux_ptrs` device table."""

  geo: RichOptixGeometry
  lit: Lights
  cams: Cameras
  env: EnvironmentArrays
  out: OutputArrays
  aux_ptrs: wp.uint64
  offset: wp.int64
  nunit: int
  nray: int
  trace_flags: int
  cam_model: int
  spp: int
  soft_filter: int
  shadow_compact: int
  single_cam_w: int
  single_cam_h: int
  tiles_x: int
  tiles_per_world: int
  tile_ncam: int
  total_threads: int
  barrett_m_tiles: wp.uint32
  barrett_m_ncam: wp.uint32
  barrett_m_tx: wp.uint32
  barrett_m_nray: wp.uint32
  barrett_m_spp2: wp.uint32
  barrett_m_spp: wp.uint32
  barrett_s_tile: wp.uint32
  barrett_s_sub: wp.uint32


@wp.func(inline=True)
def _rich_aux(p: RichLaunchParams, slot: int) -> wp.uint64:
  """Reads entry `slot` from the 30-entry device aux table (`0` if unbound)."""
  if p.aux_ptrs == wp.uint64(0):
    return wp.uint64(0)
  return wp.array(ptr=p.aux_ptrs, dtype=wp.uint64, shape=(wp.static(AUX_PTRS_LEN),))[slot]


def rich_params_size() -> int:
  """Byte size of `RichLaunchParams` (verified `<= FAST_PARAMS_LIMIT` = 7,800 B < 8,192 B)."""
  return wp.types.type_size_in_bytes(RichLaunchParams)


def rich_kind_for_program(program: str) -> RichKind:
  """Maps a rich raygen (`RICH_REFL` / `RICH_GLASS` / `RICH_SPP`) to its split module kind."""
  return RICH_KIND_BY_RAYGEN[program]


def rich_module_name(kind: RichKind) -> str:
  """Semantic Warp/OptiX module name for split rich module `kind`."""
  return RICH_MODULE_NAMES[kind]


def rich_raygen_name(*, spp: int, glass: bool) -> str:
  """Selects the lazy rich companion raygen entrypoint for `(spp, glass)`."""
  if spp > 1:
    return RICH_SPP
  if glass:
    return RICH_GLASS
  return RICH_REFL


_RICH_BOUND_FIELDS: Final[tuple[tuple[str, ...], ...]] = (
  ("geo", "color_rule"),
  ("geo", "rt", "flags"),
  ("geo", "rt", "reflection_shadows"),
  ("geo", "rt", "light_cap"),
  ("geo", "rt", "hit_light_cap"),
  ("geo", "bits"),
  ("geo", "bits2"),
  ("geo", "cut", "bits"),
  ("lit", "bits"),
  ("env", "params", "max_layers"),
  ("env", "params", "skip_display"),
  ("env", "params", "lighting_flags"),
  ("env", "params", "rt", "flags"),
  ("env", "params", "rt", "glossy"),
  ("env", "bits"),
  ("out", "bits"),
  ("out", "half"),
  ("trace_flags",),
  ("cam_model",),
  ("spp",),
  ("soft_filter",),
  ("shadow_compact",),
)


@functools.cache
def _rich_bound_layout() -> tuple[tuple[int, int], ...]:
  """Cached `(byte_offset, byte_size)` pairs for `_RICH_BOUND_FIELDS` in `RichLaunchParams`."""
  return bound_layout_of(RichLaunchParams(), _RICH_BOUND_FIELDS)


def rich_bound_entries(params: RichLaunchParams) -> tuple[tuple[int, str], ...]:
  """Deterministic `(byte_offset, hex_bytes)` bound-value entries for `params` covering only
  invariant bitmask/mode fields (resolution, `nworld`, `nlight`, pointers, and `offset` stay
  unbound so changing them triggers zero OptiX module re-creates)."""
  raw = bytes(struct_mirror(params))
  return tuple((off, raw[off : off + sz].hex()) for off, sz in _rich_bound_layout())


def rich_max_registers(
  *,
  program: str,
  coated: bool,
  reflections: bool,
  area_lights: bool = False,
  light_grid: bool = False,
  arch: int = 0,
  textured: bool = False,
) -> int:
  """Architecture-tuned register cap for the bound lazy rich OptiX module (80/96/128/255)."""
  from raywarp.core.pipeline.platform.device import optix_rich_max_registers  # noqa: PLC0415

  return optix_rich_max_registers(
    arch,
    program=program,
    coated=coated,
    reflections=reflections,
    area_lights=area_lights,
    light_grid=light_grid,
    textured=textured,
  )


def rich_module_record(
  *,
  max_registers: int = RICH_MAX_REGISTERS,
  bound: tuple[tuple[int, str], ...] = (),
) -> ModuleRecord:
  """`ModuleRecord` for the lazy rich companion OptiX module with bound-value entries."""
  return ModuleRecord(
    has_curves=True,
    has_custom=True,
    opacity_micromaps=True,
    max_registers=max_registers,
    bound=bound,
  )


def rich_ptx_key(arch: int, kind: RichKind = RICH_KIND_REFL) -> str:
  """Cache key of split lazy rich companion OptiX PTX (`refl`/`bounce`/`glass`/`glass_bounce`/`spp`)
  for `arch` (automatically invalidated on AST-normalized rich device source changes)."""
  inc = intrinsics.include_dir()
  parts = (
    f"thin_fast_{kind}_optix_v6",
    arch,
    optix_device_source_digest("rich"),
    wp.config.version,
    (wp.config.mode, wp.config.optimization_level, wp.config.verify_fp, wp.config.verify_cuda, wp.config.lineinfo),
    intrinsics.header_version(inc) if inc is not None else None,
  )
  return hashlib.blake2b(repr(parts).encode(), digest_size=16).hexdigest()


def rich_anyhit_programs(kind: RichKind = RICH_KIND_GLASS) -> frozenset[str]:
  """Any-hit programs compiled into the split lazy rich module `kind` (`refl`, `bounce`, and `spp`
  omit shadow-payload any-hit programs since they never trace translucent shadow rays)."""
  base = {
    "__anyhit__triangle",
    "__anyhit__curve",
    "__anyhit__curve_shared",
  }
  if kind in (RICH_KIND_GLASS, RICH_KIND_GLASS_OPAQUE, RICH_KIND_GLASS_BOUNCE):
    base |= {
      "__anyhit__triangle_shadow",
      "__anyhit__curve_shadow",
      "__anyhit__curve_shared_shadow",
    }
  return frozenset(base)


def _rich_program(module: wp.Module, name: str) -> Callable[[Callable[[RichLaunchParams], None]], wp.Kernel]:
  """Decorator registering `fn(p: RichLaunchParams)` as OptiX entry `name` in `module`."""

  def decorator(fn: Callable[[RichLaunchParams], None]) -> wp.Kernel:
    fn.__annotations__ = {fn.__code__.co_varnames[0]: RichLaunchParams}
    return wp.kernel(fn, module=module, name=name, enable_backward=False, entry_point_abi="external_constant_params")

  return decorator


@wp.func(inline=True)
@concrete(geo=RichOptixGeometry)
def _rich_pose(geo: OptixFields, worldid: int, gi: int) -> tuple[wp.vec3, wp.mat33]:
  """Pose `(pos, rot)` of instance `gi` directly from `__constant__` `p.geo`."""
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


@wp.func(inline=True)
def _rich_triangle_normal(p: RichLaunchParams, worldid: int, gi: int, face: int) -> wp.vec3:
  """Object-space triangle normal of mesh/SDF/hfield hit directly from `__constant__` `p.geo`."""
  if gi < wp.static(rt_trace.FLEX_INSTANCE):
    gtype = p.geo.instance_type[gi]
    if gtype == int(ShapeType.MESH) or gtype == int(ShapeType.SDF):
      mesh_id = in_table(batched(p.geo.instance_mesh, worldid, gi), p.geo.cut.mesh_adr.shape[0])
      fn_ptr = _rich_aux(p, wp.static(AUX_FACE_NORMAL_PTR))
      fn_len = int(_rich_aux(p, wp.static(AUX_FACE_NORMAL_LEN)))
      fn_arr = wp.array(ptr=fn_ptr, dtype=wp.uint32, shape=(fn_len,))
      return unpack_unit(fn_arr[p.geo.cut.mesh_adr[mesh_id].face + face])
  return native.optix_triangle_face_normal()


@wp.func(inline=True)
def _pack_rgb9e5(c: wp.vec3) -> wp.uint32:
  """Packs non-negative linear HDR `c` into shared-exponent RGB9E5 (`uint32`, 4 B/px)."""
  r = wp.clamp(c[0], 0.0, 65408.0)
  g = wp.clamp(c[1], 0.0, 65408.0)
  b = wp.clamp(c[2], 0.0, 65408.0)
  mc = wp.max(r, wp.max(g, b))
  if mc <= 1.0e-12:
    return wp.uint32(0)
  exp_s = wp.clamp(int(wp.floor(wp.log2(mc))) + 16, 0, 31)
  inv_d = wp.exp(float(24 - exp_s) * wp.static(0.6931471805599453))
  if int(mc * inv_d + 0.5) >= 512 and exp_s < 31:
    exp_s = exp_s + 1
    inv_d = inv_d * 0.5
  rm = wp.clamp(int(r * inv_d + 0.5), 0, 511)
  gm = wp.clamp(int(g * inv_d + 0.5), 0, 511)
  bm = wp.clamp(int(b * inv_d + 0.5), 0, 511)
  return (
    wp.uint32(rm)
    | (wp.uint32(gm) << wp.uint32(9))
    | (wp.uint32(bm) << wp.uint32(18))
    | (wp.uint32(exp_s) << wp.uint32(27))
  )


@wp.func(inline=True)
def _unpack_rgb9e5(u: wp.uint32) -> wp.vec3:
  """Unpacks shared-exponent RGB9E5 (`uint32`) to linear HDR `vec3`."""
  if u == wp.uint32(0):
    return wp.vec3(0.0)
  exp_s = int((u >> wp.uint32(27)) & wp.uint32(31))
  scale = wp.exp(float(exp_s - 24) * wp.static(0.6931471805599453))
  rm = float(u & wp.uint32(511))
  gm = float((u >> wp.uint32(9)) & wp.uint32(511))
  bm = float((u >> wp.uint32(18)) & wp.uint32(511))
  return wp.vec3(rm * scale, gm * scale, bm * scale)


@wp.func(inline=True)
def _pack_vis_rgb8(v: wp.vec3) -> wp.uint32:
  """Packs RGB visibility in `[0, 1]^3` into 24-bit `uint32`."""
  r = wp.uint32(wp.clamp(int(v[0] * 255.0 + 0.5), 0, 255))
  g = wp.uint32(wp.clamp(int(v[1] * 255.0 + 0.5), 0, 255))
  b = wp.uint32(wp.clamp(int(v[2] * 255.0 + 0.5), 0, 255))
  return r | (g << wp.uint32(8)) | (b << wp.uint32(16))


@wp.func(inline=True)
def _unpack_vis_rgb8(u: wp.uint32) -> wp.vec3:
  """Unpacks 24-bit RGB8 visibility to `[0, 1]^3`."""
  return wp.vec3(
    float(u & wp.uint32(255)) * wp.static(1.0 / 255.0),
    float((u >> wp.uint32(8)) & wp.uint32(255)) * wp.static(1.0 / 255.0),
    float((u >> wp.uint32(16)) & wp.uint32(255)) * wp.static(1.0 / 255.0),
  )


@wp.func(inline=True)
def _rich_merge_hit(best: Hit, candidate: Hit) -> Hit:
  """Merges `candidate` into `best` with `closer`'s tie window."""
  if best.instance_id == -1:
    return candidate
  closer(best, candidate)
  return best


@wp.func(inline=True)
def _rich_curve_hit(p: RichLaunchParams, indices: wp.array1d[int], is_shared: bool) -> tuple[float, wp.vec3, int]:
  """Exact sphere/capsule linear-curve hit directly from `__constant__` `p.geo`."""
  index = native.optix_primitive_index()
  if is_shared:
    gi = indices[index]
    pos, rot = _rich_pose(p.geo, 0, gi)
    size = batched(p.geo.instance_size, 0, gi)
  else:
    worldid, gi = hits.world_instance(index, indices)
    p0, rot = _rich_pose(p.geo, worldid, gi)
    pos = rt_trace.to_cell(p.geo.rt_cell, worldid, p0)
    size = batched(p.geo.instance_size, worldid, gi) * rt_trace.world_scale(p.geo.rt_cell, worldid)
  d, n = hits._curve_hit_at(
    p.geo, gi, pos, rot, size, native.optix_world_ray_origin(), native.optix_world_ray_direction(), native.optix_ray_tmax()
  )
  return d, n, gi


@wp.func(inline=True)
def _rich_prim_hit(
  p: RichLaunchParams, worldid: int, gi: int, pnt: wp.vec3, vec: wp.vec3, is_ellipsoid: bool, is_shared: bool
) -> tuple[float, wp.vec3]:
  """Exact ellipsoid/cylinder custom-primitive hit directly from `__constant__` `p.geo`."""
  pos, rot = _rich_pose(p.geo, worldid, gi)
  size = batched(p.geo.instance_size, worldid, gi)
  scale = float(1.0)
  if not is_shared:
    scale = rt_trace.world_scale(p.geo.rt_cell, worldid)
    pnt = (pnt - rt_trace.to_cell(p.geo.rt_cell, worldid, pos)) / scale
    pos = wp.vec3(0.0)
  if is_ellipsoid:
    d, n = ray_ellipsoid(pos, rot, size, pnt, vec)
  else:
    d, n = ray_cylinder(pos, rot, size, pnt, vec)
  if d >= 0.0:
    d = d * scale
  return d, n


@wp.func(inline=True)
def _rich_gi_bounce(
  env: EnvironmentArrays,
  worldid: int,
  normal: wp.vec3,
  probes: wp.vec4,
) -> wp.vec3:
  """Indirect GI bounce radiance with direct SH9 sky separated (`ambient.gi_bounce_radiance`)."""
  return ambient.gi_bounce_radiance(env, worldid, normal, probes)


@wp.func(inline=True)
def _rich_lobe_ambient_bounce(
  env: EnvironmentArrays,
  worldid: int,
  point: wp.vec3,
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
) -> tuple[wp.vec3, wp.vec3]:
  """Lean `(occluded, unoccluded)` prefiltered ambient radiance of one GGX lobe
  (reuses caller-computed `ao_macro` and `gi_bounce` across base & coat lobes; supports
  bound-folded Lagarde parallax-corrected `local_probes` with zero cost when disabled)."""
  rt = env.params.rt
  gi_active = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt.flags & wp.static(toggles.GI)) != 0
  occlusion = ambient.specular_occlusion(nov, ao_micro * ao_macro, alpha)
  local_rad = wp.vec3(0.0)
  local_w = float(0.0)
  if (env.params.lighting_flags & wp.static(kernel_structs.FLAG_LOCAL_PROBES)) != 0 and env.local_probes.shape[0] > 0:
    lp_table = env.local_probes[0]
    if lp_table.nprobe > 0:
      local_rad, local_w = local_probes_lib.sample_local_probes(
        lp_table, point, normal, view, alpha, perceptual_roughness, spread
      )
  if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt.flags & wp.static(toggles.ENV_LIT)) != 0:
    e, yaw, scale = kernel_structs.env_lookup(env, worldid)
    sky = ambient.prefiltered_at(env, e, yaw, view, normal, alpha, perceptual_roughness, spread) * scale
    if gi_active:
      base_spec = sky * probes[3] + gi_bounce
      if local_w > 0.0:
        base_spec = base_spec * (1.0 - local_w) + local_rad * local_w
      return base_spec * occlusion, sky
    if local_w > 0.0:
      mixed = (fill + sky) * (1.0 - local_w) + local_rad * local_w
      return mixed * occlusion, mixed
    return (fill + sky) * occlusion, fill + sky
  if gi_active:
    probe = wp.vec3(probes[0], probes[1], probes[2])
    if local_w > 0.0:
      probe = probe * (1.0 - local_w) + local_rad * local_w
    return probe * occlusion, probe
  if local_w > 0.0:
    mixed = fill * (1.0 - local_w) + local_rad * local_w
    return mixed * occlusion, mixed
  return fill * occlusion, fill


@wp.func(inline=True)
def _rich_lobe_ambient(
  env: EnvironmentArrays,
  worldid: int,
  normal: wp.vec3,
  view: wp.vec3,
  nov: float,
  alpha: float,
  perceptual_roughness: float,
  fill: wp.vec3,
  probes: wp.vec4,
  ao_micro: float,
  ao_macro: float,
  spread: float,
) -> tuple[wp.vec3, wp.vec3]:
  """Lean `(occluded, unoccluded)` prefiltered ambient radiance of one GGX lobe
  (reuses caller-computed `ao_macro` across base & coat lobes)."""
  rt = env.params.rt
  gi_bounce = wp.vec3(probes[0], probes[1], probes[2])
  if (
    (env.bits & wp.static(toggles.SETTING_GI)) != 0
    and (rt.flags & wp.static(toggles.GI)) != 0
    and (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0
    and (rt.flags & wp.static(toggles.ENV_LIT)) != 0
  ):
    gi_bounce = _rich_gi_bounce(env, worldid, normal, probes)
  return _rich_lobe_ambient_bounce(
    env,
    worldid,
    wp.vec3(0.0),
    normal,
    view,
    nov,
    alpha,
    perceptual_roughness,
    fill,
    probes,
    gi_bounce,
    ao_micro,
    ao_macro,
    spread,
  )


@wp.func(inline=True)
def _rich_diffuse_ambient(
  env: EnvironmentArrays,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
  ao: float,
) -> tuple[wp.vec3, wp.vec3, wp.vec4, float, wp.vec3]:
  """Lean Ambient Cube SVOPP GI + DR relight + SH9 IBL + fill + sky fraction seen (returns
  `q_gi` so relight and directional specular AO reuse the SVOPP-clamped texel coordinate)."""
  fill = batched1d(env.ambient_radiance, worldid)
  shown = ambient.display_exposure(env, worldid)
  user = env.params.ambient * wp.where(shown > 0.0, ao / shown, 0.0)
  probes = wp.vec4(0.0)
  q_gi = wp.vec3(0.0)
  rt = env.params.rt
  env_on = (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt.flags & wp.static(toggles.ENV_LIT)) != 0
  if (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt.flags & wp.static(toggles.GI)) != 0:
    vol = env.gi
    group = vol.world_group[table_row(worldid, vol.world_group.shape[0])]
    g, q_gi = gi_cube.ambient_with_q(vol.cube, group, point, normal, outward)
    inv_s = 1.0 / vol.scale
    k, d = gi_probes.relit_pair_at(vol, worldid, q_gi, normal)
    probes = wp.vec4(g[0] * inv_s * k[0] + d[0], g[1] * inv_s * k[1] + d[1], g[2] * inv_s * k[2] + d[2], g[3])
    if env_on:
      probes = ambient.open_sky(env, worldid, point, normal, probes)
    return fill, wp.vec3(probes[0], probes[1], probes[2]) * ao + user, probes, probes[3], q_gi
  if env_on:
    e, yaw, scale = kernel_structs.env_lookup(env, worldid)
    sky = envmap.eval_sh9(env.env_sh, e, envmap.rotate_yaw(normal, -yaw)) * scale
    return fill, (fill + sky) * ao + user, probes, float(1.0), q_gi
  return fill, fill * ao + user, probes, float(1.0), q_gi


@wp.func(inline=True)
def _rich_diffuse_ambient_fast(
  env: EnvironmentArrays,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
  ao: float,
) -> tuple[wp.vec3, wp.vec3, wp.vec4, float, wp.vec3]:
  """Fast 3-fetch HW-trilinear Ambient Cube GI + DR relight + SH9 IBL + fill for 1-bounce
  secondary reflection hits and interior fallbacks (zero SVOPP 8-corner loop, zero `walls`)."""
  fill = batched1d(env.ambient_radiance, worldid)
  shown = ambient.display_exposure(env, worldid)
  user = env.params.ambient * wp.where(shown > 0.0, ao / shown, 0.0)
  probes = wp.vec4(0.0)
  q_gi = wp.vec3(0.0)
  rt = env.params.rt
  env_on = (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt.flags & wp.static(toggles.ENV_LIT)) != 0
  if (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt.flags & wp.static(toggles.GI)) != 0:
    vol = env.gi
    group = vol.world_group[table_row(worldid, vol.world_group.shape[0])]
    g, q_gi = gi_cube.ambient_fast(vol.cube, group, point, normal, outward)
    inv_s = 1.0 / vol.scale
    k, d = gi_probes.relit_pair_at(vol, worldid, q_gi, normal)
    probes = wp.vec4(g[0] * inv_s * k[0] + d[0], g[1] * inv_s * k[1] + d[1], g[2] * inv_s * k[2] + d[2], g[3])
    if env_on:
      probes = ambient.open_sky(env, worldid, point, normal, probes)
    return fill, wp.vec3(probes[0], probes[1], probes[2]) * ao + user, probes, probes[3], q_gi
  if env_on:
    e, yaw, scale = kernel_structs.env_lookup(env, worldid)
    sky = envmap.eval_sh9(env.env_sh, e, envmap.rotate_yaw(normal, -yaw)) * scale
    return fill, (fill + sky) * ao + user, probes, float(1.0), q_gi
  return fill, fill * ao + user, probes, float(1.0), q_gi


@wp.func(inline=True)
def _rich_medium_priority(
  geo: RichOptixGeometry,
  mats: RichMaterials,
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
def _rich_unpack_medium(
  geo: RichOptixGeometry,
  mats: RichMaterials,
  worldid: int,
  inst0: int,
  inst1: int,
) -> layer.MediumStack:
  """Reconstructs the 2-slot `MediumStack` from 2 compact loop-carried instance IDs `(inst0,
  inst1)` so the full 12-register stack never stays live across `optixTrace` calls."""
  m = layer.empty_medium_stack()
  if inst0 >= 0:
    row0 = mats.instance_optics[inst0, wp.static(ROW_MEDIUM)]
    m.inst0 = inst0
    m.ior0 = row0[wp.static(MEDIUM_IOR)]
    m.sigma0 = wp.vec3(row0[0], row0[1], row0[2])
    m.prio0 = _rich_medium_priority(geo, mats, worldid, inst0)
    if inst1 >= 0:
      row1 = mats.instance_optics[inst1, wp.static(ROW_MEDIUM)]
      m.inst1 = inst1
      m.ior1 = row1[wp.static(MEDIUM_IOR)]
      m.sigma1 = wp.vec3(row1[0], row1[1], row1[2])
      m.prio1 = _rich_medium_priority(geo, mats, worldid, inst1)
  return m


@wp.func(inline=True)
def _rich_in_solid(geo: RichOptixGeometry, optics: wp.array2d[wp.vec4], instance: int) -> bool:
  """Whether `instance` is a solid glass analytic primitive."""
  gtype = geo.instance_type[instance]
  if gtype < int(ShapeType.SPHERE) or gtype > int(ShapeType.BOX):
    return False
  return optics[instance, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)] > 0.0


@wp.func(inline=True)
def _rich_track_inside(
  geo: RichOptixGeometry,
  inside: int,
  hit: Hit,
  direction: wp.vec3,
  medium: layer.MediumStack,
) -> int:
  """Tracks the solid-glass primitive instance the ray continues inside."""
  if (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
    if hit.instance_id >= 0 and wp.dot(hit.normal, direction) < 0.0:
      return hit.instance_id
    _ior, _sigma, _prio, active_inst = layer.active_medium(medium)
    if active_inst < 0:
      return -1
    return active_inst
  return inside


@wp.func(inline=True)
def _rich_cell_range(
  lit: Lights,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[int, int, int, wp.vec3]:
  """Inline light-grid cell lookup matching `sources.make_cell` (0 non-OptiX calls)."""
  zero = wp.vec3(0.0)
  rows = lit.grid_valid.shape[0] // 2
  if rows == 0 or lit.grid_valid[worldid % rows] == 0:
    return -1, 0, lit.nlight, zero
  q = (point - lit.grid_origin) * lit.grid_inv_cell
  if (
    q[0] < 0.0
    or q[1] < 0.0
    or q[2] < 0.0
    or q[0] >= float(lit.grid_dims[0])
    or q[1] >= float(lit.grid_dims[1])
    or q[2] >= float(lit.grid_dims[2])
  ):
    return -1, 0, lit.nlight, zero
  c = punctual.cell_of(lit.grid_origin, lit.grid_inv_cell, lit.grid_dims, point, normal)
  far = sources.far_field(lit, worldid, c, normal)
  ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
  ndynamic = lit.grid_start[ncell + 1] - lit.grid_start[ncell]
  if ndynamic == 0:
    return -2, lit.grid_start[c], lit.grid_start[c + 1], far
  count = lit.grid_start[c + 1] - lit.grid_start[c]
  return c, 0, count + ndynamic, far


@wp.func(inline=True)
def _rich_cell_light(lit: Lights, cell: int, j: int) -> int:
  """Light id of grid slot `j` matching `sources.make_cell`."""
  if cell == -2:
    return lit.grid_lights[j]
  if cell >= 0:
    start = lit.grid_start[cell]
    count = lit.grid_start[cell + 1] - start
    if j >= count:
      ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
      return lit.grid_lights[lit.grid_start[ncell] + j - count]
    return lit.grid_lights[start + j]
  return j


@wp.func(inline=True)
def _rich_far_remainder(rest: wp.vec3, lobes: Lobes, coated: bool) -> wp.vec3:
  """Irradiance remainder (light-grid far field + capped-out lights) matching
  `sources.lobe_remainder`."""
  albedo = lobes.diffuse_color + wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)
  if coated and lobes.coat > 0.0:
    albedo = wp.cw_mul(albedo, material.coat_base_scale(lobes, lobes.coat_nov)) + wp.vec3(lobes.coat_albedo)
  return wp.cw_mul(wp.max(rest, wp.vec3(0.0)), albedo) * brdf.diffuse_lambert()


@wp.func(inline=True)
def _rich_light_estimate(
  lit: Lights,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> wp.vec3:
  """Cheap hot-record irradiance estimate matching `sources._make_estimate`."""
  hot = punctual.fetch_hot(lit, worldid, li)
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  l, _dist, scale = punctual.eval_hot(lit, worldid, li, hot, spotted, point)
  e = scale * wp.max(wp.dot(normal, l), 0.0)
  return wp.where((hot.flags & wp.static(punctual.HOT_ACTIVE)) != 0, e, wp.vec3(0.0))


@wp.func
def _rich_rank_top4(
  lit: Lights,
  worldid: int,
  cell: int,
  first: int,
  last: int,
  k_cap: int,
  far: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[_RichTopIds, int, wp.vec3, int, float, float]:
  """4-slot scalar-register top-K (`<= 4`, 8 scalar regs, 0 B `.local`) light ranking plus
  `(next_li, weak_y, next_y)` for C0 continuous `(K+1)`-th margin handoff across rank swaps."""
  i0 = int(-1)
  i1 = int(-1)
  i2 = int(-1)
  i3 = int(-1)
  y0 = float(0.0)
  y1 = wp.where(1 >= k_cap, 3.4e38, 0.0)
  y2 = wp.where(2 >= k_cap, 3.4e38, 0.0)
  y3 = wp.where(3 >= k_cap, 3.4e38, 0.0)
  weakest = int(0)
  weak_y = float(0.0)
  next_li = int(-1)
  next_y = float(0.0)
  total = far
  for j in range(first, last):
    li = _rich_cell_light(lit, cell, j)
    e = _rich_light_estimate(lit, worldid, li, point, normal)
    y = grading_color.luminance(e)
    if y > 0.0:
      total = total + e
      if y > weak_y:
        ev_li = i0
        if weakest == 0:
          ev_li = i0
          y0, i0 = y, li
        elif weakest == 1:
          ev_li = i1
          y1, i1 = y, li
        elif weakest == 2:
          ev_li = i2
          y2, i2 = y, li
        else:
          ev_li = i3
          y3, i3 = y, li
        if ev_li >= 0 and weak_y > next_y:
          next_y = weak_y
          next_li = ev_li
        weakest, weak_y = 0, y0
        if y1 < weak_y:
          weakest, weak_y = 1, y1
        if y2 < weak_y:
          weakest, weak_y = 2, y2
        if y3 < weak_y:
          weakest, weak_y = 3, y3
      elif y > next_y:
        next_y = y
        next_li = li
  top = _RichTopIds(i0, i1, i2, i3, -1, -1, -1, -1)
  n = wp.where(i0 >= 0, 1, 0) + wp.where(i1 >= 0, 1, 0) + wp.where(i2 >= 0, 1, 0) + wp.where(i3 >= 0, 1, 0)
  for k in range(n):
    total = total - _rich_light_estimate(lit, worldid, _rich_top_light(top, k), point, normal)
  return top, n, total, next_li, weak_y, next_y


@wp.func
def _rich_rank_top(  # noqa: C901, PLR0915 (scalar top-4 / top-8 heap for minimal regs & 0 B .local)
  lit: Lights,
  worldid: int,
  cell: int,
  first: int,
  last: int,
  k_cap: int,
  far: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[_RichTopIds, int, wp.vec3, int, float, float]:
  """Scalar-register top-K (`<= 8`, 0 B `.local`) light ranking matching `sources._capped` plus
  `(next_li, weak_y, next_y)` for continuous `(K+1)`-th margin handoff across rank swaps."""
  if k_cap <= 4:
    return _rich_rank_top4(lit, worldid, cell, first, last, k_cap, far, point, normal)
  i0 = int(-1)
  i1 = int(-1)
  i2 = int(-1)
  i3 = int(-1)
  i4 = int(-1)
  i5 = int(-1)
  i6 = int(-1)
  i7 = int(-1)
  y0 = float(0.0)
  y1 = float(0.0)
  y2 = float(0.0)
  y3 = float(0.0)
  y4 = float(0.0)
  y5 = wp.where(5 >= k_cap, 3.4e38, 0.0)
  y6 = wp.where(6 >= k_cap, 3.4e38, 0.0)
  y7 = wp.where(7 >= k_cap, 3.4e38, 0.0)
  weakest = int(0)
  weak_y = float(0.0)
  next_li = int(-1)
  next_y = float(0.0)
  total = far
  for j in range(first, last):
    li = _rich_cell_light(lit, cell, j)
    e = _rich_light_estimate(lit, worldid, li, point, normal)
    y = grading_color.luminance(e)
    if y > 0.0:
      total = total + e
      if y > weak_y:
        ev_li = i0
        if weakest == 0:
          ev_li = i0
          y0, i0 = y, li
        elif weakest == 1:
          ev_li = i1
          y1, i1 = y, li
        elif weakest == 2:
          ev_li = i2
          y2, i2 = y, li
        elif weakest == 3:
          ev_li = i3
          y3, i3 = y, li
        elif weakest == 4:
          ev_li = i4
          y4, i4 = y, li
        elif weakest == 5:
          ev_li = i5
          y5, i5 = y, li
        elif weakest == 6:
          ev_li = i6
          y6, i6 = y, li
        else:
          ev_li = i7
          y7, i7 = y, li
        if ev_li >= 0 and weak_y > next_y:
          next_y = weak_y
          next_li = ev_li
        weakest, weak_y = 0, y0
        if y1 < weak_y:
          weakest, weak_y = 1, y1
        if y2 < weak_y:
          weakest, weak_y = 2, y2
        if y3 < weak_y:
          weakest, weak_y = 3, y3
        if y4 < weak_y:
          weakest, weak_y = 4, y4
        if y5 < weak_y:
          weakest, weak_y = 5, y5
        if y6 < weak_y:
          weakest, weak_y = 6, y6
        if y7 < weak_y:
          weakest, weak_y = 7, y7
      elif y > next_y:
        next_y = y
        next_li = li
  top = _RichTopIds(i0, i1, i2, i3, i4, i5, i6, i7)
  n = (
    wp.where(i0 >= 0, 1, 0)
    + wp.where(i1 >= 0, 1, 0)
    + wp.where(i2 >= 0, 1, 0)
    + wp.where(i3 >= 0, 1, 0)
    + wp.where(i4 >= 0, 1, 0)
    + wp.where(i5 >= 0, 1, 0)
    + wp.where(i6 >= 0, 1, 0)
    + wp.where(i7 >= 0, 1, 0)
  )
  for k in range(n):
    total = total - _rich_light_estimate(lit, worldid, _rich_top_light(top, k), point, normal)
  return top, n, total, next_li, weak_y, next_y


@wp.func(inline=True)
def _rich_top_light(top: _RichTopIds, idx: int) -> int:
  """Constant-indexed read of `top[idx]` (0 B `.local` even with `MAX_UNROLL=6`)."""
  if idx == 0:
    return top[0]
  if idx == 1:
    return top[1]
  if idx == 2:
    return top[2]
  if idx == 3:
    return top[3]
  if idx == 4:
    return top[4]
  if idx == 5:
    return top[5]
  if idx == 6:
    return top[6]
  return top[7]


@wp.func
def _rich_light_is_exact(
  p: RichLaunchParams,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> bool:
  """Whether light `li` was shaded exactly at `(point, normal)` (for panel-light deduplication)."""
  if (p.trace_flags & wp.static(RICH_LIGHT_GRID)) == 0 and (p.trace_flags & wp.static(RICH_LIGHT_CAP)) == 0:
    return True
  cell = int(-1)
  first = int(0)
  last = p.lit.nlight
  if (p.trace_flags & wp.static(RICH_LIGHT_GRID)) != 0:
    cell, first, last, _far = _rich_cell_range(p.lit, worldid, point, normal)
  k_cap = wp.where(
    (p.trace_flags & wp.static(RICH_LIGHT_CAP)) != 0,
    wp.min(p.geo.rt.light_cap, wp.static(RICH_LIGHT_CAP_MAX)),
    0,
  )
  ranked = k_cap > 0 and (last - first) > k_cap
  y = float(0.0)
  if ranked:
    y = grading_color.luminance(_rich_light_estimate(p.lit, worldid, li, point, normal))
  found = bool(False)
  above = int(0)
  for j in range(first, last):
    other = _rich_cell_light(p.lit, cell, j)
    if other == li:
      found = True
    elif ranked and above < k_cap:
      other_y = grading_color.luminance(_rich_light_estimate(p.lit, worldid, other, point, normal))
      if other_y > y or (other_y == y and not found):
        above += 1
  return found and (not ranked or (y > 0.0 and above < k_cap))


@wp.func(inline=True)
def _rich_write_surface_aovs(
  out: OutputArrays,
  worldid: int,
  adr: int,
  albedo: wp.vec3,
  normal: wp.vec3,
  roughness: float,
  metallic: float,
  emitted: wp.vec3,
):
  """Writes primary surface AOVs (all branches bound-folded away when `out.bits` lacks them)."""
  bits, half = out.bits, out.half
  if out_on(bits, wp.static(OUT_ALBEDO)):
    put3(out, out_half(half, wp.static(OUT_ALBEDO)), out.table.albedo, out.table.albedo16, worldid, adr, albedo)
  if out_on(bits, wp.static(OUT_NORMAL)):
    put3(out, out_half(half, wp.static(OUT_NORMAL)), out.table.normal, out.table.normal16, worldid, adr, normal)
  if out_on(bits, wp.static(OUT_ROUGHNESS)):
    put1(out, out_half(half, wp.static(OUT_ROUGHNESS)), out.table.roughness, out.table.roughness16, worldid, adr, roughness)
  if out_on(bits, wp.static(OUT_METALLIC)):
    put1(out, out_half(half, wp.static(OUT_METALLIC)), out.table.metallic, out.table.metallic16, worldid, adr, metallic)
  if out_on(bits, wp.static(OUT_EMISSION)):
    put3(out, out_half(half, wp.static(OUT_EMISSION)), out.table.emission, out.table.emission16, worldid, adr, emitted)


def build_thin_fast_rich_kind(kind: RichKind) -> wp.Module:  # noqa: C901, PLR0915 (split lazy rich OptiX module)
  """Defines ONE of the 5 split lazy rich companion OptiX modules (`refl`, `bounce`, `glass`,
  `glass_bounce`, or `spp`) containing ONLY its dedicated raygen + shared miss/hit/anyhit/IS
  programs (0 non-OptiX calls, 0 B .local, 0 vprintf)."""
  is_refl = kind == RICH_KIND_REFL
  is_glass = kind == RICH_KIND_GLASS
  is_glass_opaque = kind == RICH_KIND_GLASS_OPAQUE
  is_spp = kind == RICH_KIND_SPP
  is_bounce = kind == RICH_KIND_BOUNCE
  is_glass_bounce = kind == RICH_KIND_GLASS_BOUNCE
  is_any_bounce = is_bounce or is_glass_bounce
  is_any_glass = is_glass or is_glass_opaque or is_glass_bounce
  need_bounce_shader = is_spp or is_any_bounce
  module = wp.Module(rich_module_name(kind), None)
  module.options["enable_backward"] = False
  geo_bound = _RICH_BOUND

  feat = _RICH_FEATURES if is_any_glass else _RICH_FEATURES_OPAQUE
  feat_aniso = _RICH_FEATURES_ANISO if is_any_glass else _RICH_FEATURES_OPAQUE_ANISO
  triangle_hit = rt_trace.make_triangle_hit(has_mesh=True, has_box=True, compact=True, bound=geo_bound)
  refine_box = rt_trace.make_refine_box(compact=True, bound=geo_bound)
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE)
  display_fn = make_display(graded=False)
  bg_fn = make_background(feat)
  base_ambient = ambient.make_base_ambient(feat)
  coat_layers = material.layers_of(feat)
  shape_normal_fn = make_shape_normal(feat, has_mesh=True, has_primitive=True)
  uv_frame_primary = make_uv_frame(feat_aniso, has_mesh=True, has_primitive=True)
  uv_maps_primary = make_uv_maps(feat_aniso)
  taps_primary = make_taps(feat_aniso)
  mapped_primary = make_mapped(feat_aniso)
  uv_frame_refl = make_uv_frame(_RICH_FEATURES_REFL, has_mesh=True, has_primitive=True)
  uv_maps_refl = make_uv_maps(_RICH_FEATURES_REFL)
  taps_refl = make_taps(_RICH_FEATURES_REFL)
  mapped_refl = make_mapped(_RICH_FEATURES_REFL)
  cut_triangle = cutout.make_cut_triangle(has_mesh=True, has_box=True, live_uv=True, bound=geo_bound)
  cut_plane_fn = cutout.make_cut_away((int(ShapeType.PLANE),), compact=True, live_uv=True, world_uv=True, bound=geo_bound)
  cut_curve_fn = cutout.make_cut_away(
    (int(ShapeType.SPHERE), int(ShapeType.CAPSULE)), compact=True, live_uv=True, world_uv=True, bound=geo_bound
  )
  cut_ellipsoid_fn = cutout.make_cut_away(
    (int(ShapeType.ELLIPSOID),), compact=True, live_uv=True, world_uv=True, bound=geo_bound
  )
  cut_cylinder_fn = cutout.make_cut_away(
    (int(ShapeType.CYLINDER),), compact=True, live_uv=True, world_uv=True, bound=geo_bound
  )
  lobes_fn = material.lobes_of(feat)
  bsdf_fn = lighting.make_bsdf_eval(feat)
  diffuse_fn = material.diffuse_parameters(enabled=True)
  weight_of = material.specular_weight_parameter(enabled=True)
  cover_fn = layer.make_coverage(_RICH_FEATURES, fold=True) if (is_glass or is_glass_opaque) else None
  write_hit_fn = first_hit.make_write_hit(feat)

  @wp.func(inline=True)
  def _rich_ltc_base(
    lit: Lights,
    lobes: Lobes,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, wp.vec4, wp.vec3]:
    """Compact 10-float LTC base `(t1, minv4, spec)` held across light loops instead of 208 B
    `ltc.Frame` (`t2 = cross(normal, t1)` and optional coat LTC are reconstructed only on area
    lights, saving ~8-14 live registers across every shadow `optixTrace` call)."""
    t1, _t2 = ltc.view_axes(normal, view)
    scale = wp.static(float(ltc.LTC_SIZE - 1) / float(ltc.LTC_SIZE))
    bias = wp.static(0.5 / float(ltc.LTC_SIZE))
    uv = wp.vec2(lobes.perceptual_roughness * scale + bias, wp.sqrt(wp.max(1.0 - nov, 0.0)) * scale + bias)
    m = texture.tex2d_f4(lit.ltc_minv, uv[0], uv[1])
    mag = texture.tex2d_f2(lit.ltc_mag, uv[0], uv[1])
    f0 = lobes.f0
    f90 = lobes.f90
    spec_f = f0 * mag[0] + (f90 - f0) * mag[1]
    if lobes.has_f82_tint:
      spec_f = wp.max(spec_f - brdf.f82_dip(f0, f90, lobes.f82_tint, nov) * mag[0], wp.vec3(0.0))
    return t1, m, wp.cw_mul(spec_f, lobes.energy_comp)

  @wp.func(inline=True)
  def _rich_coat_ltc(
    lit: Lights,
    lobes: Lobes,
    nov: float,
  ) -> tuple[wp.mat33, float]:
    """On-demand clearcoat LTC `(coat_minv, coat_spec)` for coated area-light pixels."""
    scale = wp.static(float(ltc.LTC_SIZE - 1) / float(ltc.LTC_SIZE))
    bias = wp.static(0.5 / float(ltc.LTC_SIZE))
    layered = (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0
    f0c = wp.where(layered, lobes.coat_f0, wp.static(material.COAT_F0))
    nov_c = wp.where(layered, lobes.coat_nov, nov)
    uvc = wp.vec2(lobes.coat_roughness * scale + bias, wp.sqrt(wp.max(1.0 - nov_c, 0.0)) * scale + bias)
    mc = texture.tex2d_f4(lit.ltc_minv, uvc[0], uvc[1])
    magc = texture.tex2d_f2(lit.ltc_mag, uvc[0], uvc[1])
    return wp.mat33(mc[0], 0.0, mc[1], 0.0, mc[2], 0.0, mc[3], 0.0, 1.0), lobes.coat * (
      f0c * magc[0] + (1.0 - f0c) * magc[1]
    )

  @wp.func(inline=True)
  def _rich_eval_area_light(
    lit: Lights,
    light: area_lights.AreaLight,
    ltc_t1: wp.vec3,
    ltc_m: wp.vec4,
    ltc_spec: wp.vec3,
    normal: wp.vec3,
    nov: float,
    lobes: Lobes,
    point: wp.vec3,
    coated: bool,
  ) -> wp.vec3:
    """Bit-exact inline LTC area-light evaluation from compact 10-float `(ltc_t1, ltc_m, ltc_spec)`
    (coat LTC fetched only on coated pixels; diffuse bypasses `identity(3)` matmuls)."""
    window = area_lights.range_window(light, point, normal)
    if window <= 0.0:
      return wp.vec3(0.0)
    fr = ltc.Frame()
    fr.t1 = ltc_t1
    fr.t2 = wp.cross(normal, ltc_t1)
    fr.n = normal
    shape = area_lights.local_shape(light, point, fr)
    has_coat = coated and (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0
    base_minv = wp.mat33(ltc_m[0], 0.0, ltc_m[1], 0.0, ltc_m[2], 0.0, ltc_m[3], 0.0, 1.0)
    coat_minv = base_minv
    coat_spec = float(0.0)
    if has_coat:
      coat_minv, coat_spec = _rich_coat_ltc(lit, lobes, nov)
    spec_ff = float(0.0)
    coat_ff = float(0.0)
    n_sc = wp.where(has_coat, 2, 1)
    sc = int(0)
    while sc < n_sc:
      m = coat_minv if (coated and sc == 1) else base_minv
      ff = area_lights.shape_integral(shape, m)
      if coated and sc == 1:
        coat_ff = ff
      else:
        spec_ff = ff
      sc += 1
    diff_ff = float(0.0)
    if wp.length_sq(lobes.diffuse_color) > 0.0:
      if shape.quad:
        diff_ff = ltc.quad_integral(shape.p0, shape.p1, shape.p2, shape.p3)
      else:
        diff_ff = ltc.ellipse_integral(shape.p0, shape.p1, shape.p2)
    radiance = light.radiance * window
    base = wp.cw_mul(lobes.diffuse_color * diff_ff + ltc_spec * spec_ff, radiance)
    coat = wp.vec3(0.0)
    if has_coat:
      coat = radiance * (coat_spec * coat_ff)
    return coat_layers(lobes, base, coat, lobes.coat_nov, wp.vec3(0.0))

  @wp.func(inline=True)
  def _rich_eval_area_light_compact(
    lit: Lights,
    light: area_lights.AreaLight,
    ltc_t1: wp.vec3,
    ltc_m: wp.vec4,
    ltc_spec: wp.vec3,
    normal: wp.vec3,
    nov: float,
    lobes: Lobes,
    point: wp.vec3,
    coated: bool,
  ) -> wp.vec3:
    """Compact 1-site LTC area-light evaluation used on secondary 1-bounce reflection hits
    from 10-float `(ltc_t1, ltc_m, ltc_spec)`."""
    window = area_lights.range_window(light, point, normal)
    if window <= 0.0:
      return wp.vec3(0.0)
    fr = ltc.Frame()
    fr.t1 = ltc_t1
    fr.t2 = wp.cross(normal, ltc_t1)
    fr.n = normal
    shape = area_lights.local_shape(light, point, fr)
    has_diff = wp.length_sq(lobes.diffuse_color) > 0.0
    has_coat = coated and (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0
    base_minv = wp.mat33(ltc_m[0], 0.0, ltc_m[1], 0.0, ltc_m[2], 0.0, ltc_m[3], 0.0, 1.0)
    coat_minv = base_minv
    coat_spec = float(0.0)
    if has_coat:
      coat_minv, coat_spec = _rich_coat_ltc(lit, lobes, nov)
    spec_ff = float(0.0)
    diff_ff = float(0.0)
    coat_ff = float(0.0)
    n_pass = wp.where(has_coat, 3, wp.where(has_diff, 2, 1))
    k = int(0)
    while k < n_pass:
      run_k = bool(True)
      m = base_minv
      if k == 1:
        run_k = has_diff
        m = wp.identity(3, dtype=float)
      elif k == 2:
        m = coat_minv
      if run_k:
        ff = area_lights.shape_integral(shape, m)
        if k == 0:
          spec_ff = ff
        elif k == 1:
          diff_ff = ff
        else:
          coat_ff = ff
      k += 1
    radiance = light.radiance * window
    base = wp.cw_mul(lobes.diffuse_color * diff_ff + ltc_spec * spec_ff, radiance)
    coat = wp.vec3(0.0)
    if has_coat:
      coat = radiance * (coat_spec * coat_ff)
    return coat_layers(lobes, base, coat, lobes.coat_nov, wp.vec3(0.0))

  @wp.func(inline=True)
  def _rich_wide_ray_from_dir(
    pix: camera.Pixel, ray_dir_cam: wp.vec3, ok: bool
  ) -> tuple[wp.vec3, wp.vec3, float, wp.vec3]:
    """Converts wide-angle `(ray_dir_cam, ok)` to world `(origin, dir, max_dist, depth_axis)`."""
    axis = wp.vec3(0.0, 0.0, -1.0)
    far = camera.max_ray_dist(axis, pix.lens.zfar)
    d_cam = ray_dir_cam
    if not ok:
      d_cam = axis
      far = 0.0
    near = camera.near_ray_dist(axis, pix.lens.znear)
    direction = pix.rot @ d_cam
    return pix.pos + direction * near, direction, wp.max(far - near, 0.0), axis

  @wp.func
  def _rich_camera_ray_and_cone(  # noqa: C901, PLR0915 (bound-folded per-projection camera ray + cone)
    p: RichLaunchParams,
    pix: camera.Pixel,
    subdiv: int,
    sx: int,
    sy: int,
    need_cone: bool,
  ) -> tuple[wp.vec3, wp.vec3, float, wp.vec3, float, float]:
    """Bound-folded single-projection primary ray + pixel cone (0 non-OptiX calls, 0 B `.local`):
    each non-pinhole projection (`OPENCV`, `FISHEYE`, `FTHETA`, `DOUBLE_SPHERE`) compiles ONLY its
    own math and reuses the `(0, 0)` camera-frame ray on `subdiv == 1`. Mixed multi-camera
    `CAM_DISTORTION` dispatches directly to the same 4 inlined paths via `pix.lens.projection`."""
    cm = p.cam_model
    if cm == wp.static(CAM_DISTORTION):
      proj = pix.lens.projection
      if proj == wp.static(int(ProjectionType.FISHEYE)):
        cm = wp.static(RICH_CAM_FISHEYE)
      elif proj == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
        cm = wp.static(RICH_CAM_DOUBLE_SPHERE)
      elif proj == wp.static(int(ProjectionType.FTHETA)):
        cm = wp.static(RICH_CAM_FTHETA)
      else:
        cm = wp.static(RICH_CAM_OPENCV)
    if cm == wp.static(RICH_CAM_FISHEYE):
      d0 = wp.vec3(0.0, 0.0, -1.0)
      ok0 = bool(False)
      c0 = d0
      spread = float(0.0)
      step = int(0)
      max_step = wp.where(need_cone, 4, 1)
      while step < max_step:
        s_div = wp.where(step == 0, subdiv, 1)
        s_x = wp.where(step == 0, sx, wp.where(step == 2, 1, wp.where(step == 3, -1, 0)))
        s_y = wp.where(step == 0, sy, 0)
        dr, okr = camera.fisheye_frame_ray(pix, s_div, s_x, s_y)
        if step == 0:
          d0 = dr
          ok0 = okr
          if not need_cone:
            break
          if not wp.static(is_spp) or subdiv <= 1:
            c0 = dr
            if not okr:
              break
            step = 2
            continue
        elif step == 1:
          c0 = dr
          if not okr:
            break
        elif okr:
          spread = wp.length(dr - c0)
          break
        step += 1
      org, direction, max_dist, axis = _rich_wide_ray_from_dir(pix, d0, ok0)
      return org, direction, max_dist, axis, spread, 0.0
    if cm == wp.static(RICH_CAM_DOUBLE_SPHERE):
      d0 = wp.vec3(0.0, 0.0, -1.0)
      ok0 = bool(False)
      c0 = d0
      spread = float(0.0)
      step = int(0)
      max_step = wp.where(need_cone, 4, 1)
      while step < max_step:
        s_div = wp.where(step == 0, subdiv, 1)
        s_x = wp.where(step == 0, sx, wp.where(step == 2, 1, wp.where(step == 3, -1, 0)))
        s_y = wp.where(step == 0, sy, 0)
        dr, okr = camera.double_sphere_frame_ray(pix, s_div, s_x, s_y)
        if step == 0:
          d0 = dr
          ok0 = okr
          if not need_cone:
            break
          if not wp.static(is_spp) or subdiv <= 1:
            c0 = dr
            if not okr:
              break
            step = 2
            continue
        elif step == 1:
          c0 = dr
          if not okr:
            break
        elif okr:
          spread = wp.length(dr - c0)
          break
        step += 1
      org, direction, max_dist, axis = _rich_wide_ray_from_dir(pix, d0, ok0)
      return org, direction, max_dist, axis, spread, 0.0
    if cm == wp.static(RICH_CAM_FTHETA):
      d0 = wp.vec3(0.0, 0.0, -1.0)
      ok0 = bool(False)
      c0 = d0
      spread = float(0.0)
      step = int(0)
      max_step = wp.where(need_cone, 4, 1)
      while step < max_step:
        s_div = wp.where(step == 0, subdiv, 1)
        s_x = wp.where(step == 0, sx, wp.where(step == 2, 1, wp.where(step == 3, -1, 0)))
        s_y = wp.where(step == 0, sy, 0)
        dr, okr = camera.ftheta_frame_ray(pix, s_div, s_x, s_y)
        if step == 0:
          d0 = dr
          ok0 = okr
          if not need_cone:
            break
          if not wp.static(is_spp) or subdiv <= 1:
            c0 = dr
            if not okr:
              break
            step = 2
            continue
        elif step == 1:
          c0 = dr
          if not okr:
            break
        elif okr:
          spread = wp.length(dr - c0)
          break
        step += 1
      org, direction, max_dist, axis = _rich_wide_ray_from_dir(pix, d0, ok0)
      return org, direction, max_dist, axis, spread, 0.0
    if cm == wp.static(RICH_CAM_OPENCV):
      d0 = wp.vec3(0.0, 0.0, -1.0)
      o0 = wp.vec3(0.0)
      ok0 = bool(False)
      c0 = d0
      co0 = o0
      spread = float(0.0)
      width = float(0.0)
      step = int(0)
      max_step = wp.where(need_cone, 4, 1)
      while step < max_step:
        s_div = wp.where(step == 0, subdiv, 1)
        s_x = wp.where(step == 0, sx, wp.where(step == 2, 1, wp.where(step == 3, -1, 0)))
        s_y = wp.where(step == 0, sy, 0)
        dr, or_, okr = camera.opencv_frame_ray(pix, s_div, s_x, s_y)
        if step == 0:
          ok0 = okr
          if okr:
            d0 = dr
            o0 = or_
          if not need_cone or not okr:
            break
          if not wp.static(is_spp) or subdiv <= 1:
            c0 = dr
            co0 = or_
            step = 2
            continue
        elif step == 1:
          c0 = dr
          co0 = or_
          if not okr:
            break
        elif okr:
          spread = wp.length(dr - c0)
          width = wp.length(or_ - co0)
          break
        step += 1
      if ok0 and pix.lens.aperture_radius > 0.0:
        d0, o0 = camera.thin_lens_ray(pix, d0, o0, subdiv, sx, sy)
      near = camera.near_ray_dist(d0, pix.lens.znear)
      far = wp.where(ok0, wp.max(camera.max_ray_dist(d0, pix.lens.zfar) - near, 0.0), 0.0)
      direction = pix.rot @ d0
      org = pix.pos + pix.rot @ o0 + direction * near
      return org, direction, far, d0, spread, width
    org, direction, max_dist, axis = pinhole_ray(p.cams, pix, subdiv, sx, sy)
    spread = float(0.0)
    width = float(0.0)
    if need_cone:
      spread, width = pinhole_cone(p.cams, pix)
    return org, direction, max_dist, axis, spread, width

  @wp.func(inline=True)
  def _rich_plane_hit(
    p: RichLaunchParams,
    worldid: int,
    gi: int,
    origin: wp.vec3,
    direction: wp.vec3,
    allow_cull: bool,
  ) -> tuple[float, wp.vec3]:
    """Analytic plane intersection directly from `__constant__` `p.geo`."""
    d = float(-1.0)
    n = wp.vec3(0.0)
    rgba, _ = instance_rgba(
      p.geo.color_rule, p.geo.instance_material, p.geo.instance_color, p.geo.material_base_color, worldid, gi
    )
    show = rgba[3] != 0.0
    if (p.geo.bits & wp.static(toggles.GEO_VISIBLE)) != 0:
      show = show and instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi)
    if show:
      pos, mat = _rich_pose(p.geo, worldid, gi)
      d, n = ray_plane(pos, mat, batched(p.geo.instance_size, worldid, gi), origin, direction)
      cull = allow_cull and (p.trace_flags & wp.static(THIN_CULL)) != 0
      if cull and (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        cull = (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
      d = culled(direction, cull, d, n)
      if d >= 0.0 and (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
        cand = no_hit(d)
        cand.instance_id = gi
        cand.normal = n
        if cut_plane_fn(p.geo, worldid, cand, origin + direction * d, direction):
          d = -1.0
    return d, n

  @wp.func(inline=True)
  def _rich_planes_closest(
    p: RichLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    hit: Hit,
  ) -> Hit:
    best = hit
    for k in range(p.geo.plane_ids.shape[0]):
      gi = p.geo.plane_ids[k]
      d, n = _rich_plane_hit(p, worldid, gi, origin, direction, True)
      cand = no_hit(d)
      cand.instance_id = gi
      cand.normal = n
      closer(best, cand)
    return best

  @wp.func(inline=True)
  def _rich_planes_vis(
    p: RichLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    use_translucent: bool,
  ) -> wp.vec3:
    """Unified plane shadow visibility (bound-folded opaque early-out vs translucent tint)."""
    t = wp.vec3(1.0)
    for k in range(p.geo.plane_ids.shape[0]):
      gi = p.geo.plane_ids[k]
      d, _n = _rich_plane_hit(p, worldid, gi, origin, direction, True)
      if d >= 0.0 and d < max_dist and casts_shadow(p.geo, gi):
        if wp.static(is_any_glass) and use_translucent:
          pt = p.geo.instance_shadow_transmit[gi]
          if wp.max(pt[0], wp.max(pt[1], pt[2])) <= 0.0:
            return wp.vec3(0.0)
          t = wp.cw_mul(t, pt)
        else:
          return wp.vec3(0.0)
    return t

  if is_glass:

    @wp.func(inline=True)
    def _rich_leave_hit(
      p: RichLaunchParams,
      worldid: int,
      gi: int,
      origin: wp.vec3,
      direction: wp.vec3,
      hit: Hit,
    ) -> Hit:
      """Analytic solid-glass exit face query for sphere/box/capsule."""
      gtype = p.geo.instance_type[gi]
      if gtype != int(ShapeType.SPHERE) and gtype != int(ShapeType.BOX) and gtype != int(ShapeType.CAPSULE):
        return hit
      if (p.trace_flags & wp.static(THIN_CULL)) != 0:
        if (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
          if (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0:
            return hit
        else:
          return hit
      pos, rot = _rich_pose(p.geo, worldid, gi)
      size = batched(p.geo.instance_size, worldid, gi)
      d = float(-1.0)
      n = wp.vec3(0.0)
      if gtype == int(ShapeType.SPHERE):
        d, n = ray_sphere(pos, size[0] * size[0], origin, direction)
      elif gtype == int(ShapeType.BOX):
        d, n = rt_trace._box_exit(pos, rot, size, origin, direction)
      else:
        d, n = ray_capsule(pos, rot, size, origin, direction)
      if hit.instance_id < 0:
        accept = d >= 0.0 and d < hit.dist
      else:
        tol = wp.static(RAY_TOL_REL) * wp.max(hit.dist, 1.0)
        tie = wp.abs(d - hit.dist) <= tol and gi > hit.instance_id
        accept = d >= 0.0 and (d < hit.dist - tol or tie)
      if accept:
        hit.instance_id = gi
        hit.dist = d
        hit.normal = n
        hit.bary_u = 0.0
        hit.bary_v = 0.0
        hit.face_id = -1
        hit.mesh_id = -1
      return hit

  @wp.func
  def _rich_trace_closest(
    p: RichLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
  ) -> Hit:
    """Closest-hit trace across planes, shared IAS, and per-world cell (1 `optixTrace` site)."""
    cull = (p.trace_flags & wp.static(THIN_CULL)) != 0
    cull_flag = wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0)
    mask = wp.uint32(wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL)))

    hit = no_hit(max_dist)
    bound_d = max_dist
    if (p.trace_flags & wp.static(THIN_PLANES)) != 0:
      hit = _rich_planes_closest(p, worldid, origin, direction, hit)
      if hit.instance_id >= 0:
        bound_d = wp.min(max_dist, rt_trace.tie_cutoff(hit.dist))

    stage = wp.where((p.trace_flags & wp.static(THIN_SHARED)) != 0, 0, 1)
    end_stage = wp.where((p.trace_flags & wp.static(THIN_WORLD)) != 0, 2, 1)
    cutout_on = (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0
    base_ah_flag = wp.where(cutout_on, 0, wp.static(rt_trace.RAY_FLAG_DISABLE_ANYHIT))
    while stage < end_stage:
      do_trace = bool(False)
      handle = wp.uint64(0)
      t_org = origin
      t_min = float(0.0)
      t_max = bound_d
      t_flags = wp.uint32(cull_flag | base_ah_flag)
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
          hit = _rich_merge_hit(hit, cand)
          bound_d = wp.min(bound_d, rt_trace.tie_cutoff(hit.dist))
      stage += 1
    return hit

  @wp.func(inline=True)
  def _rich_vis_ray(  # noqa: C901 (unified bound-folded opaque/translucent shadow visibility)
    p: RichLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    use_translucent_shadow: bool,
  ) -> wp.vec3:
    """Unified shadow visibility query (single plane + clip/stage loop; bound-folded between
    hardware `optix_trace_any` and translucent/tinted `optix_trace_shadow` in `glass`)."""
    cull = (p.trace_flags & wp.static(THIN_CULL)) != 0
    base_mask = wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    t = wp.vec3(1.0)
    if (p.trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _rich_planes_vis(p, worldid, origin, direction, max_dist, use_translucent_shadow)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return wp.vec3(0.0)

    has_shared = (p.trace_flags & wp.static(THIN_SHARED)) != 0
    has_world = (p.trace_flags & wp.static(THIN_WORLD)) != 0
    if rt_trace.above_shadow_ceiling(p.geo.rt_cell, worldid, origin, direction, has_world, has_shared):
      if wp.static(is_any_glass) and use_translucent_shadow:
        if (p.trace_flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
          return t
        return wp.vec3(t[0])
      return wp.vec3(1.0)

    cull_flag = wp.uint32(wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0))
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
        if wp.static(is_any_glass) and use_translucent_shadow:
          t = native.optix_trace_shadow(handle, t_org, direction, t_min, t_max, cull_flag, mask, t_world, t)
          if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
            return t
        else:
          need_ah = (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0 or (
            (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 and stage == 0
          )
          if need_ah:
            if native.optix_trace_any_world(handle, t_org, direction, t_min, t_max, mask, t_world):
              return wp.vec3(0.0)
          elif native.optix_trace_any(handle, t_org, direction, t_min, t_max, mask):
            return wp.vec3(0.0)
      stage += 1
    if wp.static(is_any_glass) and use_translucent_shadow:
      if (p.trace_flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        return t
      return wp.vec3(t[0])
    return wp.vec3(1.0)

  @wp.func
  def _rich_vis_ray_t(  # noqa: C901 (blocker-distance occlusion trace for 1-ray penumbra filter)
    p: RichLaunchParams,
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    max_dist: float,
    use_translucent_shadow: bool,
  ) -> tuple[wp.vec3, float]:
    """Shadow visibility + world blocker distance (`t_block < 0` on miss or plane/translucent)."""
    cull = (p.trace_flags & wp.static(THIN_CULL)) != 0
    base_mask = wp.where(cull, 255, 255 & ~wp.static(rt_trace.RAY_MASK_CULL))
    mask = wp.uint32(base_mask & ~wp.static(rt_trace.NO_SHADOW_BITS))

    t = wp.vec3(1.0)
    if (p.trace_flags & wp.static(THIN_PLANES)) != 0:
      t = _rich_planes_vis(p, worldid, origin, direction, max_dist, use_translucent_shadow)
      if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
        return wp.vec3(0.0), -1.0

    has_shared = (p.trace_flags & wp.static(THIN_SHARED)) != 0
    has_world = (p.trace_flags & wp.static(THIN_WORLD)) != 0
    if rt_trace.above_shadow_ceiling(p.geo.rt_cell, worldid, origin, direction, has_world, has_shared):
      if wp.static(is_any_glass) and use_translucent_shadow:
        if (p.trace_flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
          return t, -1.0
        return wp.vec3(t[0]), -1.0
      return wp.vec3(1.0), -1.0

    cull_flag = wp.uint32(wp.where(cull, wp.static(rt_trace.RAY_FLAG_CULL_BACK_FACING_TRIANGLES), 0))
    stage = wp.where(has_shared, 0, 1)
    end_stage = wp.where(has_world, 2, 1)
    while stage < end_stage:
      do_trace = bool(False)
      handle = wp.uint64(0)
      t_org = origin
      t_min = float(0.0)
      t_max = max_dist
      t_world = worldid
      span_off = float(0.0)
      inv_scale = float(1.0)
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
          span_off = span[0]
          inv_scale = 1.0 / wp.max(scale, 1.0e-12)
      if do_trace:
        if wp.static(is_any_glass) and use_translucent_shadow:
          res = intrinsics.optix_trace_shadow_t(handle, t_org, direction, t_min, t_max, cull_flag, mask, t_world, t)
          t = wp.vec3(res[0], res[1], res[2])
          if res[3] >= 0.0:
            return wp.vec3(0.0), span_off + res[3] * inv_scale
          if wp.max(t[0], wp.max(t[1], t[2])) <= 0.0:
            return t, -1.0
        else:
          need_ah = (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0 or (
            (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 and stage == 0
          )
          if need_ah:
            th = native.optix_trace_any_world_t(handle, t_org, direction, t_min, t_max, mask, t_world)
          else:
            th = native.optix_trace_any_t(handle, t_org, direction, t_min, t_max, mask, t_world)
          if th >= 0.0:
            return wp.vec3(0.0), span_off + th * inv_scale
      stage += 1
    if wp.static(is_any_glass) and use_translucent_shadow:
      if (p.trace_flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        return t, -1.0
      return wp.vec3(t[0]), -1.0
    return wp.vec3(1.0), -1.0

  @wp.func(inline=True)
  def _rich_write_geometry(
    p: RichLaunchParams,
    worldid: int,
    adr: int,
    want_depth: bool,
    want_seg: bool,
    near_d: float,
    zfar: float,
    depth_z: float,
    hit: Hit,
    origin: wp.vec3,
    direction: wp.vec3,
  ):
    """Writes depth, seg, and bound-folded first-hit AOVs (`semantic`, `position`, `uv`,
    `material`, `geometric`)."""
    out = p.out
    if want_seg and out_on(out.bits, wp.static(OUT_SEG)):
      semantic = out_on(out.bits, wp.static(OUT_SEG_SEMANTIC))
      seg = wp.where(semantic, 0, -1)
      if (p.trace_flags & wp.static(FAST_FLEX)) != 0 and hit.instance_id == wp.static(FLEX_HIT):
        seg = out.table.flex_segment + wp.where(semantic, 0, hit.mesh_id)
      elif hit.instance_id != -1:
        seg = batched(out.table.segment_id, worldid, hit.instance_id)
      i32s(out, out.table.seg)[worldid, adr] = seg
    if want_depth and out_on(out.bits, wp.static(OUT_DEPTH)):
      depth = wp.float32(0.0)
      if out_on(out.bits, wp.static(OUT_MISS_INF)):
        depth = wp.inf
      elif out_on(out.bits, wp.static(OUT_MISS_FAR)):
        depth = wp.where(zfar > 0.0, zfar, wp.inf)
      if hit.instance_id != -1:
        dist = hit.dist + near_d
        depth = wp.where(out_on(out.bits, wp.static(OUT_DEPTH_RADIAL)), dist, dist * depth_z)
      put1(out, out_half(out.half, wp.static(OUT_DEPTH)), out.table.depth, out.table.depth16, worldid, adr, depth)
    if out_on(out.bits, wp.static(_RICH_HIT_AOVS)):
      write_hit_fn(p.geo, out, worldid, adr, hit, origin, direction)

  @wp.func(inline=True)
  def _rich_write_pixel(
    p: RichLaunchParams,
    worldid: int,
    camid: int,
    adr: int,
    rad: wp.vec3,
    covered: float,
  ):
    """Inlined HDR (folded out when `OUT_HDR == 0`) and direct display writer. Reloads `cam_adr`,
    `npix`, and `lens_exp` only on the inline-display path so they stay dead across `optixTrace`."""
    env = p.env
    out = p.out
    ep = env.params
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if ep.skip_display != 1:
      single_only = (p.trace_flags & wp.static(THIN_SINGLE_CAM)) != 0 and (
        p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)
      ) == 0
      c_id = wp.where(single_only, 0, camid)
      lens = p.cams.lens[c_id]
      cam_adr = wp.where(single_only, 0, lens.adr)
      res = p.cams.camera_res[c_id]
      npix = wp.where(single_only, p.single_cam_w * p.single_cam_h, res[0] * res[1])
      lens_exp = lens.exposure
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        p.cams.lens.shape[0],
        worldid,
        c_id,
        lens_exp,
        exposure_at(env.exposure, worldid) * lens_exp,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(out, worldid, adr, cam_adr, npix, shown, display_coverage(out, covered, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, covered, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  @wp.func(inline=True)
  def _rich_apply_rolling_shutter(p: RichLaunchParams, worldid: int, pix: camera.Pixel) -> camera.Pixel:
    """Applies precomputed per-scanline rolling-shutter pose when `RICH_ROLLING_SHUTTER` is on."""
    rs_pos_ptr = _rich_aux(p, wp.static(AUX_RS_POS_PTR))
    if (p.trace_flags & wp.static(RICH_ROLLING_SHUTTER)) != 0 and rs_pos_ptr != wp.uint64(0):
      rs_ncam = int(_rich_aux(p, wp.static(AUX_RS_NCAM)))
      rs_stride = int(_rich_aux(p, wp.static(AUX_RS_STRIDE)))
      rs_rot_ptr = _rich_aux(p, wp.static(AUX_RS_ROT_PTR))
      n_rs = p.cams.camera_pos.shape[0] * rs_ncam * rs_stride
      slot = (worldid * rs_ncam + pix.camid) * rs_stride + pix.py
      pix.pos = wp.array(ptr=rs_pos_ptr, dtype=wp.vec3, shape=(n_rs,))[slot]
      pix.rot = wp.array(ptr=rs_rot_ptr, dtype=wp.mat33, shape=(n_rs,))[slot]
    return pix

  @wp.func(inline=True)
  def _rich_shadow_seed_stream(
    p: RichLaunchParams,
    worldid: int,
    cam_adr: int,
    px: int,
    py: int,
    width: int,
    sub_idx: int,
  ) -> tuple[int, int]:
    """Computes `(pixel_seed, stream)` matching `wf_primary.py` when `RICH_SOFT_SHADOWS` is on."""
    if (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) == 0:
      return 0, 0
    seed_val = int(0)
    seed_ptr = _rich_aux(p, wp.static(AUX_SEED_PTR))
    if seed_ptr != wp.uint64(0):
      seed_val = wp.array(ptr=seed_ptr, dtype=wp.int32, shape=(1,))[0]
    sh_seed = ray_seeds.shading_seed(seed_val, worldid, cam_adr, px, py, width)
    tf_ptr = _rich_aux(p, wp.static(AUX_TEMPORAL_FRAME_PTR))
    if tf_ptr != wp.uint64(0):
      tframe = wp.array(ptr=tf_ptr, dtype=wp.int32, shape=(p.cams.camera_pos.shape[0],))[worldid]
      return sh_seed, ray_seeds.temporal_pixel_stream(2 * sub_idx, tframe)
    return sh_seed, ray_seeds.pixel_stream(2 * sub_idx)

  if not is_spp:

    @wp.func(inline=True)
    def _rich_apply_taa_jitter(p: RichLaunchParams, worldid: int, pix: camera.Pixel) -> camera.Pixel:
      """Applies per-world Halton TAA sub-pixel jitter when `RICH_TAA_MOTION` is bound on."""
      jitter_ptr = _rich_aux(p, wp.static(AUX_JITTER_PTR))
      if (p.trace_flags & wp.static(RICH_TAA_MOTION)) != 0 and jitter_ptr != wp.uint64(0):
        if (pix.lens.wants & wp.static(kernel_structs.WANT_RGB)) != 0:
          pix.jitter = wp.array(ptr=jitter_ptr, dtype=wp.vec2, shape=(p.cams.camera_pos.shape[0],))[worldid]
      return pix

    @wp.func(inline=True)
    def _rich_store_primary_vis(p: RichLaunchParams, worldid: int, adr: int, hit: Hit):
      """Stores primary `(instance_id, dist)` for `_write_rich_motion` when TAA motion is active."""
      vis_inst_ptr = _rich_aux(p, wp.static(AUX_VIS_INST_PTR))
      if (p.trace_flags & wp.static(RICH_TAA_MOTION)) != 0 and vis_inst_ptr != wp.uint64(0):
        vis_t_ptr = _rich_aux(p, wp.static(AUX_VIS_T_PTR))
        n_slots = p.cams.camera_pos.shape[0] * p.nray
        slot = worldid * p.nray + adr
        wp.array(ptr=vis_inst_ptr, dtype=wp.int32, shape=(n_slots,))[slot] = hit.instance_id
        wp.array(ptr=vis_t_ptr, dtype=wp.float32, shape=(n_slots,))[slot] = hit.dist

    @wp.func(inline=True)
    def _rich_clear_soft_buf(p: RichLaunchParams, worldid: int, adr: int):
      """Marks pixel as having no filtered soft shadow (`state = 0`) when `soft_filter` is on."""
      soft_meta_ptr = _rich_aux(p, wp.static(AUX_SOFT_META_PTR))
      if p.soft_filter != 0 and soft_meta_ptr != wp.uint64(0):
        n_slots = p.cams.camera_pos.shape[0] * p.nray
        wp.array(ptr=soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[worldid * p.nray + adr] = wp.uint32(0)

    @wp.func(inline=True)
    def _rich_clear_svgf(p: RichLaunchParams, worldid: int, adr: int):
      """Zeroes SVGF demodulation buffers on sky misses / visible-light hits (bound-folded off)."""
      if (p.trace_flags & wp.static(RICH_SVGF)) == 0:
        return
      n_slots = p.out.rows * p.out.row
      slot = worldid * p.out.row + adr
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_DIFF_IRRAD_PTR)), dtype=wp.vec3, shape=(n_slots,))[slot] = wp.vec3(
        0.0
      )
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_SPEC_RAD_PTR)), dtype=wp.vec3, shape=(n_slots,))[slot] = wp.vec3(0.0)
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_DIFF_ALBEDO_PTR)), dtype=wp.vec3h, shape=(n_slots,))[slot] = (
        wp.vec3h(0.0)
      )
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_REFL_DIST_PTR)), dtype=wp.float16, shape=(n_slots,))[slot] = (
        wp.float16(0.0)
      )

    @wp.func(inline=True)
    def _rich_store_svgf_primary(
      p: RichLaunchParams,
      worldid: int,
      adr: int,
      diff_irrad: wp.vec3,
      albedo_d: wp.vec3,
      spec_init: wp.vec3,
    ):
      """Writes primary-hit SVGF demodulation guides (bound-folded away when `RICH_SVGF == 0`)."""
      if (p.trace_flags & wp.static(RICH_SVGF)) == 0:
        return
      n_slots = p.out.rows * p.out.row
      slot = worldid * p.out.row + adr
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_DIFF_IRRAD_PTR)), dtype=wp.vec3, shape=(n_slots,))[slot] = diff_irrad
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_SPEC_RAD_PTR)), dtype=wp.vec3, shape=(n_slots,))[slot] = spec_init
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_DIFF_ALBEDO_PTR)), dtype=wp.vec3h, shape=(n_slots,))[slot] = (
        wp.vec3h(albedo_d)
      )
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_REFL_DIST_PTR)), dtype=wp.float16, shape=(n_slots,))[slot] = (
        wp.float16(0.0)
      )

    @wp.func(inline=True)
    def _rich_add_svgf_bounce(
      p: RichLaunchParams,
      worldid: int,
      adr: int,
      refl_rad: wp.vec3,
      base_hit_dist: float,
    ):
      """Adds 1-bounce reflection radiance & virtual hit distance to SVGF guides (bound-folded)."""
      if (p.trace_flags & wp.static(RICH_SVGF)) == 0:
        return
      n_slots = p.out.rows * p.out.row
      slot = worldid * p.out.row + adr
      spec_buf = wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_SPEC_RAD_PTR)), dtype=wp.vec3, shape=(n_slots,))
      spec_buf[slot] = spec_buf[slot] + refl_rad
      wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_REFL_DIST_PTR)), dtype=wp.float16, shape=(n_slots,))[slot] = (
        wp.float16(wp.min(base_hit_dist, wp.static(temporal_state.HALF_MAX)))
      )

    @wp.func(inline=True)
    def _rich_add_svgf_bounce_atomic(
      p: RichLaunchParams,
      worldid: int,
      adr: int,
      refl_rad: wp.vec3,
      base_hit_dist: float,
    ):
      """Race-free atomic SVGF bounce accumulation for multi-layer glass scenes (bound-folded)."""
      if (p.trace_flags & wp.static(RICH_SVGF)) == 0:
        return
      n_slots = p.out.rows * p.out.row
      slot = worldid * p.out.row + adr
      spec_f = wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_SPEC_RAD_PTR)), dtype=wp.float32, shape=(n_slots * 3,))
      b3 = slot * 3
      wp.atomic_add(spec_f, b3 + 0, refl_rad[0])
      wp.atomic_add(spec_f, b3 + 1, refl_rad[1])
      wp.atomic_add(spec_f, b3 + 2, refl_rad[2])
      if base_hit_dist > 0.0:
        wp.array(ptr=_rich_aux(p, wp.static(AUX_SVGF_REFL_DIST_PTR)), dtype=wp.float16, shape=(n_slots,))[slot] = (
          wp.float16(wp.min(base_hit_dist, wp.static(temporal_state.HALF_MAX)))
        )

    @wp.func(inline=True)
    def _rich_clear_compact(p: RichLaunchParams, worldid: int, adr: int):
      """Marks sky / visible-light pixel invalid for shadow-edge temporal compaction."""
      sh_compact_ptr = _rich_aux(p, wp.static(AUX_SH_COMPACT_PTR))
      if p.shadow_compact != 0 and sh_compact_ptr != wp.uint64(0):
        ptrs = wp.array(ptr=sh_compact_ptr, dtype=wp.uint64, shape=(wp.static(shadow_compaction.PTR_COUNT),))
        n_slots = p.cams.camera_pos.shape[0] * p.nray
        slot = worldid * p.nray + adr
        tf_ptr = _rich_aux(p, wp.static(AUX_TEMPORAL_FRAME_PTR))
        tf = wp.array(ptr=tf_ptr, dtype=wp.int32, shape=(p.cams.camera_pos.shape[0],))[worldid]
        cur_off = (tf & 1) * n_slots
        wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_GEOM)], dtype=wp.vec2ui, shape=(2 * n_slots,))[
          cur_off + slot
        ] = wp.vec2ui(wp.uint32(0xFFFFFFFF), wp.uint32(0))
        wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_CUR_MASK)], dtype=wp.uint32, shape=(n_slots,))[slot] = (
          wp.uint32(0)
        )

    @wp.func(inline=True)
    def _rich_load_settled_packed(
      p: RichLaunchParams,
      worldid: int,
      camid: int,
      px: int,
      py: int,
      adr: int,
      hit: Hit,
      point: wp.vec3,
      normal: wp.vec3,
    ) -> wp.uint32:
      """Writes current compact `(inst, normal, log2_z)` and returns 1 `uint32` register holding
      per-light settled bits (`low16 = lit, high16 = dark`) when `shadow_compact == 1`."""
      sh_compact_ptr = _rich_aux(p, wp.static(AUX_SH_COMPACT_PTR))
      if p.shadow_compact == 0 or sh_compact_ptr == wp.uint64(0):
        return wp.uint32(0)
      ptrs = wp.array(ptr=sh_compact_ptr, dtype=wp.uint64, shape=(wp.static(shadow_compaction.PTR_COUNT),))
      nworld = p.cams.camera_pos.shape[0]
      n_slots = nworld * p.nray
      slot = worldid * p.nray + adr
      tf_ptr = _rich_aux(p, wp.static(AUX_TEMPORAL_FRAME_PTR))
      tf = wp.array(ptr=tf_ptr, dtype=wp.int32, shape=(nworld,))[worldid]
      parity = tf & 1
      cur_off = parity * n_slots
      prev_off = (1 - parity) * n_slots

      nz_pack = shadow_compaction.pack_geom_nz(normal, hit.dist)
      inst_u = wp.uint32(hit.instance_id)
      geom_arr = wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_GEOM)], dtype=wp.vec2ui, shape=(2 * n_slots,))
      geom_arr[cur_off + slot] = wp.vec2ui(inst_u, nz_pack)

      if tf < 3 or wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_RESET)], dtype=wp.uint8, shape=(nworld,))[
        worldid
      ] != wp.uint8(0):
        return wp.uint32(0)

      # Per-pixel phase jitter (N=4) eliminates 8x4 block-boundary pulsing on outer penumbra tails.
      pix_hash = (px * 73856093) ^ (py * 19349663)
      if ((pix_hash + tf) & wp.static(shadow_compaction.SETTLED_INTERVAL - 1)) == 0:
        return wp.uint32(0)

      # Fast path when camera is static; else 6-line exact pinhole reprojection into `prev_camera`.
      ncam = p.cams.lens.shape[0]
      cam_st = wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_CAM_STATIC)], dtype=wp.uint8, shape=(nworld * ncam,))[
        worldid * ncam + camid
      ]
      prev_slot = slot
      if cam_st == wp.uint8(0):
        if p.cam_model != wp.static(CAM_PINHOLE):
          return wp.uint32(0)
        reproj = wp.array(
          ptr=ptrs[wp.static(shadow_compaction.PTR_PREV_CAM)],
          dtype=wp.vec4,
          shape=(nworld * ncam * 4,),
        )
        rb = (worldid * ncam + camid) * 4
        r3 = reproj[rb + 3]
        if r3[0] == 0.0:
          return wp.uint32(0)
        r0 = reproj[rb + 0]
        r1 = reproj[rb + 1]
        r2 = reproj[rb + 2]
        pz = -(r2[0] * point[0] + r2[1] * point[1] + r2[2] * point[2] + r2[3])
        c_lens = p.cams.lens[camid]
        if pz <= wp.max(c_lens.znear, 1.0e-4):
          return wp.uint32(0)
        inv_pz = 1.0 / pz
        pcx = (r0[0] * point[0] + r0[1] * point[1] + r0[2] * point[2] + r0[3]) * inv_pz
        pcy = (r1[0] * point[0] + r1[1] * point[1] + r1[2] * point[2] + r1[3]) * inv_pz
        px_p = int(wp.floor(r3[0] * pcx + r3[1]))
        py_p = int(wp.floor(r3[2] * pcy + r3[3]))
        c_res = p.cams.camera_res[camid]
        if px_p < 0 or px_p >= c_res[0] or py_p < 0 or py_p >= c_res[1]:
          return wp.uint32(0)
        prev_slot = worldid * p.nray + c_lens.adr + py_p * c_res[0] + px_p

      gp = geom_arr[prev_off + prev_slot]
      if gp[0] != inst_u:
        return wp.uint32(0)
      lz_cur = wp.clamp(wp.log2(wp.max(hit.dist, 1.0e-4)), -14.0, 18.0)
      lz_prv = float((gp[1] >> wp.uint32(16)) & wp.uint32(0xFFFF)) * wp.static(32.0 / 65535.0) - 14.0
      if wp.abs(lz_prv - lz_cur) > 0.05:
        return wp.uint32(0)
      ux_p = float(gp[1] & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
      uy_p = float((gp[1] >> wp.uint32(6)) & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
      if wp.dot(normal, oct_decode(wp.vec2(ux_p, uy_p))) < 0.92:
        return wp.uint32(0)

      packed = wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_SETTLED)], dtype=wp.uint32, shape=(n_slots,))[
        prev_slot
      ]
      dirty = wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_LIGHT_DIRTY)], dtype=wp.uint32, shape=(nworld,))[
        worldid
      ]
      keep = (~dirty) & wp.uint32(0xFFFF)
      return packed & (keep | (keep << wp.uint32(16)))

    @wp.func(inline=True)
    def _rich_sphere_hit_cone(
      origin: wp.vec3,
      l_dir: wp.vec3,
      max_dist: float,
      tan_theta: float,
      sph: wp.vec4,
    ) -> bool:
      """True if any shadow ray in `(origin, l_dir, max_dist, tan_theta)` can touch `sph`."""
      r = sph[3]
      oc = wp.vec3(sph[0], sph[1], sph[2]) - origin
      proj = wp.dot(oc, l_dir)
      if proj < -r or proj > max_dist + r:
        return False
      t_c = wp.clamp(proj, 0.0, max_dist)
      r_eff = r + wp.max(proj, 0.0) * tan_theta + 0.015
      diff = oc - l_dir * t_c
      return wp.dot(diff, diff) <= r_eff * r_eff

    @wp.func(inline=True)
    def _rich_hits_moving_caster(
      p: RichLaunchParams,
      worldid: int,
      origin: wp.vec3,
      l_dir: wp.vec3,
      max_dist: float,
      tan_theta: float,
    ) -> bool:
      """O(1) merged-sphere + swept-link test preventing trailing shadows on moving objects."""
      sh_compact_ptr = _rich_aux(p, wp.static(AUX_SH_COMPACT_PTR))
      if sh_compact_ptr == wp.uint64(0):
        return False
      ptrs = wp.array(ptr=sh_compact_ptr, dtype=wp.uint64, shape=(wp.static(shadow_compaction.PTR_COUNT),))
      nworld = p.cams.camera_pos.shape[0]
      cnt = wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_MOVING_CNT)], dtype=wp.int32, shape=(nworld,))[worldid]
      if cnt == 0:
        return False
      if cnt < 0:
        return True
      stride = wp.static(shadow_compaction.MOVING_SPHERE_STRIDE)
      spheres = wp.array(ptr=ptrs[wp.static(shadow_compaction.PTR_MOVING_SPH)], dtype=wp.vec4, shape=(nworld * stride,))
      base = worldid * stride
      if not _rich_sphere_hit_cone(origin, l_dir, max_dist, tan_theta, spheres[base]):
        return False
      for k in range(cnt):
        if _rich_sphere_hit_cone(origin, l_dir, max_dist, tan_theta, spheres[base + 1 + k]):
          return True
      return False

    @wp.func(inline=True)
    def _rich_soft_tframe(p: RichLaunchParams, worldid: int) -> int:
      """Temporal frame counter for 1-ray blue-noise jitter (`0` when temporal state absent)."""
      if p.soft_filter == 0:
        return 0
      tf = int(0)
      tf_ptr = _rich_aux(p, wp.static(AUX_TEMPORAL_FRAME_PTR))
      if tf_ptr != wp.uint64(0):
        tf = wp.array(ptr=tf_ptr, dtype=wp.int32, shape=(p.cams.camera_pos.shape[0],))[worldid]
      seed_ptr = _rich_aux(p, wp.static(AUX_SEED_PTR))
      if seed_ptr != wp.uint64(0):
        tf = tf + wp.array(ptr=seed_ptr, dtype=wp.int32, shape=(1,))[0]
      return tf & 1023

  @wp.func(inline=True)
  def _rich_store_soft_buf(
    p: RichLaunchParams,
    worldid: int,
    adr: int,
    soft_sum: wp.vec3,
    unsh_sum: wp.vec3,
    pen_px: float,
    hit_dist: float,
    normal: wp.vec3,
    soft_state: int,
  ):
    """Writes compact 12 B/px (`3 x uint32`, -40% VRAM vs 20 B/px) soft-shadow filter buffers:
    - `soft_meta`: `oct12_n[0..11] | logz10[12..21] | pen8[22..29] | state2[30..31]`
    - `unsh_buf`: RGB9E5 HDR unshadowed direct light (read once at center pixel on edges)
    - `soft_buf`: RGB8 visibility ratio `soft_sum / unsh_sum` (only written on `state == 3`)."""
    soft_meta_ptr = _rich_aux(p, wp.static(AUX_SOFT_META_PTR))
    if wp.static(not is_spp) and p.soft_filter != 0 and soft_meta_ptr != wp.uint64(0):
      n_slots = p.cams.camera_pos.shape[0] * p.nray
      slot = worldid * p.nray + adr
      if soft_state == 0:
        wp.array(ptr=soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = wp.uint32(0)
        return
      uv = oct_encode(normal)
      qx = wp.uint32(wp.clamp(int((uv[0] * 0.5 + 0.5) * 63.0 + 0.5), 0, 63))
      qy = wp.uint32(wp.clamp(int((uv[1] * 0.5 + 0.5) * 63.0 + 0.5), 0, 63))
      lz = wp.clamp(wp.log2(wp.max(hit_dist, 1.0e-4)), -10.0, 14.0)
      qz = wp.uint32(wp.clamp(int((lz + 10.0) * wp.static(1023.0 / 24.0) + 0.5), 0, 1023))
      qpen = wp.uint32(wp.clamp(int(pen_px * wp.static(255.0 / 4.0) + 0.5), 0, 255))
      meta = (
        (wp.uint32(soft_state) << wp.uint32(30))
        | (qpen << wp.uint32(22))
        | (qz << wp.uint32(12))
        | (qy << wp.uint32(6))
        | qx
      )
      if soft_state == 3:
        vr = wp.where(unsh_sum[0] > 1.0e-12, wp.clamp(soft_sum[0] / wp.max(unsh_sum[0], 1.0e-12), 0.0, 1.0), 1.0)
        vg = wp.where(unsh_sum[1] > 1.0e-12, wp.clamp(soft_sum[1] / wp.max(unsh_sum[1], 1.0e-12), 0.0, 1.0), 1.0)
        vb = wp.where(unsh_sum[2] > 1.0e-12, wp.clamp(soft_sum[2] / wp.max(unsh_sum[2], 1.0e-12), 0.0, 1.0), 1.0)
        soft_buf_ptr = _rich_aux(p, wp.static(AUX_SOFT_BUF_PTR))
        wp.array(ptr=soft_buf_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = _pack_vis_rgb8(wp.vec3(vr, vg, vb))
      unsh_buf_ptr = _rich_aux(p, wp.static(AUX_UNSH_BUF_PTR))
      wp.array(ptr=unsh_buf_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = _pack_rgb9e5(unsh_sum)
      wp.array(ptr=soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = meta

  @wp.func(inline=True)
  def _rich_decode_pixel_1spp(p: RichLaunchParams, tid: int, has_color: bool) -> tuple[int, camera.Pixel]:
    """Maps 1D thread index to `(worldid, Pixel)` via 8x4 tiles (single cam or uniform-res
    multi-cam) or Barrett dispatch (heterogeneous multi-cam)."""
    pix = camera.Pixel()
    pix.camid = -1
    if (p.trace_flags & wp.static(THIN_SINGLE_CAM)) != 0:
      lane = tid & 31
      tile_global = tid >> 5
      uc = _fast_div(tile_global, p.barrett_m_tiles, p.barrett_s_tile & wp.uint32(0xFF))
      tile_local = tile_global - uc * p.tiles_per_world
      unit = uc
      camid = int(0)
      if (p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)) != 0:
        unit = _fast_div(uc, p.barrett_m_ncam, (p.barrett_s_tile >> wp.uint32(8)) & wp.uint32(0xFF))
        camid = uc - unit * p.tile_ncam
      ty = _fast_div(tile_local, p.barrett_m_tx, (p.barrett_s_tile >> wp.uint32(16)) & wp.uint32(0xFF))
      tx = tile_local - ty * p.tiles_x
      px = (tx << 3) + (lane & 7)
      py = (ty << 2) + (lane >> 3)
      if px >= p.single_cam_w or py >= p.single_cam_h:
        return -1, pix
      worldid = camera.launch_world(p.cams, unit)
      if worldid < 0:
        return -1, pix
      pix = camera.pixel_at(p.cams, p.out, has_color, worldid, camid, px, py)
      if not pix.want_rgb and not pix.want_depth and not pix.want_seg and not out_on(p.out.bits, wp.static(OUT_FIRST)):
        pix.camid = -1
      return worldid, pix
    unit = _fast_div(tid, p.barrett_m_nray, (p.barrett_s_tile >> wp.uint32(24)) & wp.uint32(0xFF))
    rayid = tid - unit * p.nray
    worldid = camera.launch_world(p.cams, unit)
    if worldid < 0:
      return -1, pix
    pix = camera.setup_pixel(p.cams, p.out, has_color, worldid, rayid)
    return worldid, pix

  if is_spp:

    @wp.func(inline=True)
    def _rich_decode_pixel_spp(p: RichLaunchParams, tid: int, has_color: bool) -> tuple[int, camera.Pixel, int]:
      """Tile-coherent thread-per-sample decoder: `(tile_global, sub, lane)` for single-cam and
      uniform-res multi-cam so every warp traces 32 distinct pixels at the SAME sub-pixel offset
      `(sx, sy)` (0 intra-warp atomic conflicts + hot L2 reuse across consecutive warps!)."""
      pix = camera.Pixel()
      pix.camid = -1
      spp2 = p.spp * p.spp
      s_spp2 = p.barrett_s_sub & wp.uint32(0xFF)
      if (p.trace_flags & wp.static(THIN_SINGLE_CAM)) != 0:
        lane = tid & 31
        tile_and_sub = tid >> 5
        tile_global = _fast_div(tile_and_sub, p.barrett_m_spp2, s_spp2)
        sub = tile_and_sub - tile_global * spp2
        uc = _fast_div(tile_global, p.barrett_m_tiles, p.barrett_s_tile & wp.uint32(0xFF))
        tile_local = tile_global - uc * p.tiles_per_world
        unit = uc
        camid = int(0)
        if (p.trace_flags & wp.static(FAST_UNIFORM_MULTICAM)) != 0:
          unit = _fast_div(uc, p.barrett_m_ncam, (p.barrett_s_tile >> wp.uint32(8)) & wp.uint32(0xFF))
          camid = uc - unit * p.tile_ncam
        ty = _fast_div(tile_local, p.barrett_m_tx, (p.barrett_s_tile >> wp.uint32(16)) & wp.uint32(0xFF))
        tx = tile_local - ty * p.tiles_x
        px = (tx << 3) + (lane & 7)
        py = (ty << 2) + (lane >> 3)
        if px >= p.single_cam_w or py >= p.single_cam_h:
          return -1, pix, 0
        worldid = camera.launch_world(p.cams, unit)
        if worldid < 0:
          return -1, pix, 0
        pix = camera.pixel_at(p.cams, p.out, has_color, worldid, camid, px, py)
        if not pix.want_rgb and not pix.want_depth and not pix.want_seg and not out_on(p.out.bits, wp.static(OUT_FIRST)):
          pix.camid = -1
        return worldid, pix, sub
      pix_tid = _fast_div(tid, p.barrett_m_spp2, s_spp2)
      sub = tid - pix_tid * spp2
      unit = _fast_div(pix_tid, p.barrett_m_nray, (p.barrett_s_tile >> wp.uint32(24)) & wp.uint32(0xFF))
      rayid = pix_tid - unit * p.nray
      worldid = camera.launch_world(p.cams, unit)
      if worldid < 0:
        return -1, pix, 0
      pix = camera.setup_pixel(p.cams, p.out, has_color, worldid, rayid)
      return worldid, pix, sub

  def _make_eval_surface(*, aniso_maps: bool, allow_transmissive_static: bool):  # noqa: C901, PLR0915 (primary vs refl)
    uv_frame_fn = uv_frame_primary if aniso_maps else uv_frame_refl
    uv_maps_fn = uv_maps_primary if aniso_maps else uv_maps_refl
    taps_fn = taps_primary if aniso_maps else taps_refl
    mapped_fn = mapped_primary if aniso_maps else mapped_refl

    @wp.func
    @concrete(geo=RichOptixGeometry, mats=RichMaterials)
    def _eval_surface(  # noqa: C901, PLR0915 (bound-folded surface evaluation; flex & geom share 1 uv_maps)
      geo: OptixFields,
      mats: LayeredMaterials,
      trace_flags: int,
      worldid: int,
      hit: Hit,
      point: wp.vec3,
      direction: wp.vec3,
      footprint: float,
      allow_transmissive: bool,
    ) -> tuple[Surface, wp.vec3]:
      """Rich PBR surface evaluation directly from `__constant__` `geo` / `geo.cut` (flex and
      regular geoms share a single `uv_maps` call site; texture, coat, anisotropy, flex,
      alpha-cutout, and transmissive branches are bound-folded by OptiX LLVM)."""
      gi = hit.instance_id
      coated = (trace_flags & wp.static(RICH_COATED)) != 0
      is_flex = (trace_flags & wp.static(FAST_FLEX)) != 0 and gi == wp.static(FLEX_HIT)

      surf = Surface()
      mat_id = int(-1)
      emission = float(0.0)
      coat_active = bool(False)
      gtype = int(-1)
      is_mesh = bool(False)
      gpos = wp.vec3(0.0)
      scale = float(1.0)
      gmat = wp.identity(3, dtype=float)
      gmat_t = gmat
      local_dir = direction
      local_normal = hit.normal
      side = float(1.0)
      shading = hit.normal
      unmapped = hit.normal
      lift = wp.vec3(0.0)
      curvature = float(0.0)
      can_map = bool(False)
      flex_uvadr = int(-1)

      if is_flex:
        surf.bits = mats.bits
        surf.bits2 = geo.bits2
        surf.instance_id = -1
        surf.occlusion = 1.0
        surf.emissive = wp.vec3(0.0)
        surf.f90 = wp.vec3(1.0)
        if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0:
          surf.specular_weight = 1.0
        part = geo.flex_part[hit.mesh_id]
        frgba = part.rgba
        if wp.dot(local_normal, direction) > 0.0:
          local_normal = -local_normal
          side = -1.0
        if wp.static(aniso_maps):
          shading, lift = flex_lib.flex_smooth_normal(geo, hit, local_normal)
          shading = face_viewer(shading, -direction)
        else:
          shading = local_normal
        unmapped = local_normal
        if (surf.bits & wp.static(toggles.FLEX_MATERIALS)) != 0:
          mat_id = part.material
          if wp.static(aniso_maps):
            fmodel = wp.int32(0)
            if mat_id >= 0 and mat_id < mats.material_shading.shape[0]:
              fmodel = mats.material_shading[mat_id]
            if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0:
              if (surf.bits2 & wp.static(toggles.MAT_SPECULAR_WEIGHT)) != 0:
                fw, _fm = weight_of(mats, worldid, mat_id)
                surf.specular_weight = fw
                surf.preserve_specular_coefficients = (fmodel & wp.static(int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL))) != 0
              if (surf.bits2 & wp.static(toggles.MAT_DIFFUSE_ROUGHNESS)) != 0:
                fdv = diffuse_fn(mats, worldid, mat_id)
                surf.diffuse_roughness = fdv[0]
                surf.diffuse_base_weight = fdv[1]
            if coated:
              if (surf.bits & wp.static(toggles.CLASS_COAT)) != 0:
                surf.clearcoat = wp.float32((fmodel >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
                surf.clearcoat_roughness = wp.float32((fmodel >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(
                  1.0 / 255.0
                )
              if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
                fconst = mats.material_layer[mat_id]
                surf.coat_openpbr = (fconst.flags & wp.static(_COAT_OPENPBR)) != 0
                surf.coat_darkening = fconst.coat_darkening
                surf.coat_color = batched(
                  mats.material_coat_color, worldid, _fast_coat_row(mats.material_coat_color.shape[1], mat_id)
                )
                surf.coat_ior = batched(
                  mats.material_coat_ior, worldid, _fast_coat_row(mats.material_coat_ior.shape[1], mat_id)
                )
          frgba = material_rgba(geo.color_rule, geo.material_base_color, worldid, mat_id, frgba)
          surf.metallic = material_value(mats.material_base_metalness, worldid, mat_id, wp.static(_NO_METALLIC))
          surf.perceptual_roughness = material_value(
            mats.material_specular_roughness, worldid, mat_id, wp.static(_NO_ROUGHNESS)
          )
          surf.reflectance = material_value(mats.material_reflectance, worldid, mat_id, wp.static(_NO_REFLECTANCE))
          surf.base_color = wp.vec3(frgba[0], frgba[1], frgba[2])
          surf.alpha = frgba[3]
          emission = material_value(mats.material_emission, worldid, mat_id, 0.0)
          if wp.static(aniso_maps):
            flex_uvadr = part.uvadr
            can_map = mat_id >= 0 and flex_uvadr >= 0 and hit.face_id >= 0
        else:
          surf.base_color = wp.vec3(frgba[0], frgba[1], frgba[2])
          surf.alpha = frgba[3]
          surf.metallic = wp.static(_NO_METALLIC)
          surf.perceptual_roughness = wp.static(_NO_ROUGHNESS)
          surf.reflectance = wp.static(_NO_REFLECTANCE)
      else:
        surf, mat_id, emission = evaluate.instance_surface(geo, mats, worldid, gi)
        if (surf.bits & wp.static(toggles.CLASS_MATERIALS)) != 0:
          if (surf.bits2 & wp.static(toggles.MAT_REFLECTION)) != 0 and mat_id >= 0:
            surf.reflectance = evaluate.mirror_reflectance(mats, worldid, mat_id, surf.reflectance)
          if (surf.bits2 & wp.static(toggles.MAT_SPECULAR_WEIGHT)) != 0:
            weight, model = weight_of(mats, worldid, mat_id)
            surf.specular_weight = weight
            surf.preserve_specular_coefficients = (model & wp.static(int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL))) != 0
          if (surf.bits2 & wp.static(toggles.MAT_DIFFUSE_ROUGHNESS)) != 0:
            diffuse_values = diffuse_fn(mats, worldid, mat_id)
            surf.diffuse_roughness = diffuse_values[0]
            surf.diffuse_base_weight = diffuse_values[1]
        if coated:
          if (surf.bits & wp.static(toggles.CLASS_COAT)) != 0:
            coat_active = True
            coat_bits = batched(mats.instance_shading, worldid, gi)
            surf.clearcoat = wp.float32((coat_bits >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
            surf.clearcoat_roughness = wp.float32((coat_bits >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(
              1.0 / 255.0
            )
          if (surf.bits & wp.static(toggles.CLASS_LAYERS)) != 0 and mat_id >= 0:
            constants = mats.material_layer[mat_id]
            surf.coat_openpbr = (constants.flags & wp.static(_COAT_OPENPBR)) != 0
            surf.coat_darkening = constants.coat_darkening
            coat_row = _fast_coat_row(mats.material_coat_color.shape[1], mat_id)
            surf.coat_color = batched(mats.material_coat_color, worldid, coat_row)
            surf.coat_ior = batched(mats.material_coat_ior, worldid, _fast_coat_row(mats.material_coat_ior.shape[1], mat_id))

        gtype = geo.instance_type[gi]
        gpos, frame = _rich_pose(geo, worldid, gi)
        scale = frame_scale(frame)
        gmat = frame * (1.0 / scale)
        gmat_t = wp.transpose(gmat)
        local_dir, local_normal, side = evaluate.facing(gmat_t, direction, hit.normal)
        is_mesh = gtype == wp.static(_MESH) or gtype == wp.static(_SDF)
        surf, shading, side, lift, curvature = shape_normal_fn(
          geo, mats, worldid, hit, gtype, is_mesh, scale, local_normal, side, surf
        )
        unmapped = shading
        can_map = mat_id >= 0

      cone = texture.surface_cone(footprint, local_normal, local_dir)
      if (trace_flags & wp.static(RICH_TEXTURED)) != 0:
        any_map = wp.static(toggles.CLASS_BASE_MAP | toggles.CLASS_MAPS)
        if (surf.bits & any_map) != 0 and can_map:
          if mapped_fn(mats, worldid, mat_id):
            repeat = batched(mats.material_tex_repeat, worldid, mat_id)
            has_uv = bool(False)
            uv = wp.vec2(0.0)
            tangent = wp.vec3(0.0)
            bitangent = wp.vec3(0.0)
            uv_per_length = float(0.0)
            if wp.static(aniso_maps) and is_flex:
              has_uv = True
              uv, tangent, bitangent, uv_per_length = flex_lib.flex_uv_frame(geo, hit, flex_uvadr, repeat)
            else:
              local = gmat_t @ (point - gpos)
              uniform = batched(mats.material_tex_uniform, worldid, mat_id)
              has_uv, uv, tangent, bitangent, uv_per_length = uv_frame_fn(
                geo, mats, worldid, hit, gtype, is_mesh, mat_id, point, gmat_t, scale, local, local_normal, repeat, uniform
              )
            surf, shading, emission = uv_maps_fn(
              mats,
              worldid,
              mat_id,
              has_uv,
              uv,
              tangent,
              bitangent,
              uv_per_length,
              cone,
              footprint,
              local_dir,
              local_normal,
              side,
              shading,
              True,
              taps_fn(geo, mats),
              surf,
              emission,
            )
          elif not is_flex and mats.material_tex_variation.shape[0] > 1:
            hue = batched(mats.material_tex_variation, worldid, mat_id)[3]
            if hue != 0.0:
              affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
              if mats.material_tex_affine[affine_world, mat_id, wp.static(int(TexRole.RGB))][1][3] != 0.0:
                surf.base_color = maps.rotate_hue(surf.base_color, hue)

      shading = face_viewer(shading, -local_dir)
      normal = wp.where(is_flex, shading, wp.normalize(gmat @ shading))
      if (trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0 and mat_id >= 0:
        if batched(geo.cut.material_alpha_cutoff, worldid, mat_id) > 0.0:
          surf.alpha = 1.0
      if emission > 0.0:
        surf.emissive = material.scalar_emission(mats, worldid, mat_id, surf.base_color, emission)
      if not is_flex:
        surf = evaluate._specular_aa(surf, cone * curvature, coat_active)
        if wp.static(allow_transmissive_static) and allow_transmissive:
          if (
            (surf.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
            and surf.alpha < wp.static(material.OPAQUE)
            and (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
            and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
          ):
            sh_bits = batched(mats.instance_shading, worldid, gi)
            surf.specular_only = (sh_bits & wp.static(_TRANSMISSIVE)) != 0
        surf.emissive = evaluate.front_emission(geo, gi, side, surf.emissive)
      surf.outward = wp.where(is_flex, local_normal, wp.normalize(gmat @ local_normal))
      ray_eps = ray_offset(point, offset_floor(geo, wp.where(is_flex, -1, gi)))
      surf.origin = point + wp.where(is_flex, lift, gmat @ lift) + surf.outward * ray_eps
      surf.ambient_normal = material.ambient_normal(
        wp.where(is_flex, surf.outward, wp.normalize(gmat @ face_viewer(unmapped, -local_dir))), normal
      )
      if coated:
        surf.coat_normal = normal
        surf.coat_nov = wp.max(wp.dot(normal, -direction), 1.0e-4)
      return surf, normal

    return _eval_surface

  _rich_eval_surface = (
    _make_eval_surface(aniso_maps=True, allow_transmissive_static=is_any_glass) if not is_any_bounce else None
  )
  _rich_eval_surface_refl = (
    _make_eval_surface(aniso_maps=False, allow_transmissive_static=is_any_glass) if need_bounce_shader else None
  )

  @wp.func
  def _rich_indirect(  # noqa: C901, PLR0915
    env: EnvironmentArrays,
    trace_flags: int,
    worldid: int,
    lobes: Lobes,
    ao_micro: float,
    amb_normal: wp.vec3,
    outward: wp.vec3,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    spread: float,
  ) -> tuple[
    wp.vec3,
    float,
    wp.vec3,
    float,
    wp.vec3,
    wp.vec3,
    float,
    wp.vec3,
    float,
    wp.vec3,
    wp.vec3,
    wp.vec3,
  ]:
    """Primary/layer indirect lighting + optional dominant reflection setup (folded away when
    `THIN_REFLECT == 0`; takes only 7 floats from `Surface` so `surf` dies before shadows)."""
    ep = env.params
    gi_active = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (ep.rt.flags & wp.static(toggles.GI)) != 0
    env_active = (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (ep.rt.flags & wp.static(toggles.ENV_LIT)) != 0
    refl_on = (trace_flags & wp.static(THIN_REFLECT)) != 0
    coated = (trace_flags & wp.static(RICH_COATED)) != 0
    base_w = float(0.0)
    base_dir = wp.vec3(0.0)
    base_spread = spread
    base_shown = float(0.0)
    if refl_on:
      alpha = lobes.alpha
      w_b = reflections.shown_weight(ep, lobes, reflections.core_share(alpha))
      if w_b > 0.0:
        d_b = brdf.dominant_direction(view, normal, alpha)
        if wp.dot(d_b, normal) > wp.static(1.0e-4) and wp.dot(d_b, outward) > 0.0:
          w_b = refl_fade.smooth_reflection_weight(
            w_b,
            lobes.perceptual_roughness,
            ep.reflection_max_roughness,
            ep.reflection_fade_roughness,
            wp.dot(d_b, outward),
          )
          if w_b > 0.0:
            base_w = w_b
            base_dir = d_b
            base_spread = spread + 2.0 * alpha
            base_shown = ambient.specular_occlusion(nov, ao_micro, alpha) * base_w
    h_base = float(1.0)
    if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
      h_base = ambient.horizon_fade(view, normal, outward)
    base_spec_gain = wp.vec3(0.0)
    if refl_on:
      base_spec_gain = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp) * (base_shown * h_base)

    # Pure specular smooth surfaces (clear glass panes, water, mirrors) with traced reflection
    # replacing ambient specular (`base_w >= 0.9999`) have zero diffuse and zero ambient specular:
    # skip SVOPP GI / walls / AO / SH9 fetches completely and only fetch prefiltered sky fallback.
    diffuse_zero = (lobes.diffuse_color[0] + lobes.diffuse_color[1] + lobes.diffuse_color[2]) <= 0.0
    no_coat = (not coated) or ((lobes.bits & wp.static(toggles.CLASS_COAT)) == 0) or (lobes.coat <= 0.0)
    no_local_probes = (ep.lighting_flags & wp.static(kernel_structs.FLAG_LOCAL_PROBES)) == 0
    if refl_on and diffuse_zero and env_active and base_w >= 0.9999 and no_coat and no_local_probes:
      e_env, yaw_env, scale_env = kernel_structs.env_lookup(env, worldid)
      base_open = ambient.prefiltered_at(
        env, e_env, yaw_env, view, normal, lobes.alpha, lobes.perceptual_roughness, spread
      ) * scale_env
      if not gi_active:
        base_open = base_open + batched1d(env.ambient_radiance, worldid)
      return (
        wp.vec3(0.0),
        base_w,
        base_dir,
        base_spread,
        base_open,
        base_spec_gain,
        0.0,
        wp.vec3(0.0),
        spread,
        wp.vec3(0.0),
        wp.vec3(0.0),
        wp.vec3(0.0),
      )

    mbao = (ep.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
    ao_in = wp.where(mbao, 1.0, ao_micro)
    fill, irradiance, probes, _sky_seen, q_gi = _rich_diffuse_ambient(env, worldid, point, amb_normal, outward, ao_in)
    if mbao:
      irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
    ao_macro = float(1.0)
    gi_bounce = wp.vec3(probes[0], probes[1], probes[2])
    if gi_active:
      ao_macro = ambient.macro_specular_ao_tex(env, q_gi, normal, view)
      if env_active:
        gi_bounce = _rich_gi_bounce(env, worldid, normal, probes)
    specular, base_open = _rich_lobe_ambient_bounce(
      env,
      worldid,
      point,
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
    if refl_on and base_w > 0.0:
      specular = specular * (1.0 - base_w)
    specular = specular * h_base
    base = base_ambient(lobes, nov, irradiance, specular)

    coat_w = float(0.0)
    coat_dir = wp.vec3(0.0)
    coat_spread = spread
    coat_open = wp.vec3(0.0)
    coat_weight = wp.vec3(0.0)
    base_weight = base_spec_gain
    if coated:
      if (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0:
        coat = wp.vec3(0.0)
        coat_gain = wp.vec3(0.0)
        if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
          c_light, c_open = _rich_lobe_ambient_bounce(
            env,
            worldid,
            point,
            normal,
            view,
            lobes.coat_nov,
            lobes.coat_alpha,
            lobes.coat_roughness,
            fill,
            probes,
            gi_bounce,
            ao_micro,
            ao_macro,
            spread,
          )
          coat_open = c_open
          coat_shown = float(0.0)
          if refl_on:
            w_c, d_c, s_c = reflections.prepare_coat_ray(ep, lobes, outward, normal, view, spread)
            if w_c > 0.0:
              w_c = refl_fade.smooth_reflection_weight(
                w_c,
                lobes.coat_roughness,
                ep.reflection_max_roughness,
                ep.reflection_fade_roughness,
                wp.dot(d_c, outward),
              )
              if w_c > 0.0:
                coat_w = w_c
                coat_dir = d_c
                coat_spread = s_c
                coat_shown = ambient.specular_occlusion(lobes.coat_nov, ao_micro, lobes.coat_alpha) * coat_w
                c_light = c_light * (1.0 - coat_w)
          h_coat = float(1.0)
          if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
            h_coat = ambient.horizon_fade(view, normal, outward)
            c_light = c_light * h_coat
          coat = c_light * lobes.coat_albedo
          if refl_on:
            coat_gain = wp.vec3(coat_shown * h_coat * lobes.coat_albedo)
        zero = wp.vec3(0.0)
        rad = coat_layers(lobes, base, coat, lobes.coat_nov, zero)
        if refl_on:
          base_weight = coat_layers(lobes, base_spec_gain, zero, lobes.coat_nov, zero)
          coat_weight = coat_layers(lobes, zero, coat_gain, lobes.coat_nov, zero)
        return (
          rad,
          base_w,
          base_dir,
          base_spread,
          base_open,
          base_weight,
          coat_w,
          coat_dir,
          coat_spread,
          coat_open,
          coat_weight,
          irradiance,
        )
    return (
      base,
      base_w,
      base_dir,
      base_spread,
      base_open,
      base_weight,
      coat_w,
      coat_dir,
      coat_spread,
      coat_open,
      coat_weight,
      irradiance,
    )

  @wp.func(inline=True)
  def _rich_hit_ambient(
    env: EnvironmentArrays,
    trace_flags: int,
    worldid: int,
    lobes: Lobes,
    surf: Surface,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    spread: float,
  ) -> tuple[wp.vec3, float, wp.vec3]:
    """Bounce ambient radiance, sky fraction seen, and GI probe irradiance for a 1-bounce hit."""
    ao_micro = surf.occlusion
    mbao = (env.params.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
    ao_in = wp.where(mbao, 1.0, ao_micro)
    fill, irradiance, probes, sky_seen, q_gi = _rich_diffuse_ambient_fast(
      env, worldid, point, surf.ambient_normal, surf.outward, ao_in
    )
    if mbao:
      irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
    gi_active = (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (env.params.rt.flags & wp.static(toggles.GI)) != 0
    env_active = (
      (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (env.params.rt.flags & wp.static(toggles.ENV_LIT)) != 0
    )
    ao_macro = float(1.0)
    probe_rgb = wp.vec3(probes[0], probes[1], probes[2])
    gi_bounce = probe_rgb
    if gi_active:
      ao_macro = ambient.macro_specular_ao_tex(env, q_gi, normal, view)
      if env_active:
        gi_bounce = _rich_gi_bounce(env, worldid, normal, probes)
    specular, _open = _rich_lobe_ambient_bounce(
      env,
      worldid,
      point,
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
    coated = (trace_flags & wp.static(RICH_COATED)) != 0
    if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
      specular = specular * ambient.horizon_fade(view, normal, surf.outward)
    base = base_ambient(lobes, nov, irradiance, specular)
    if coated:
      if (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0:
        coat = wp.vec3(0.0)
        if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
          c_light, _c_open = _rich_lobe_ambient_bounce(
            env,
            worldid,
            point,
            normal,
            view,
            lobes.coat_nov,
            lobes.coat_alpha,
            lobes.coat_roughness,
            fill,
            probes,
            gi_bounce,
            ao_micro,
            ao_macro,
            spread,
          )
          if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
            c_light = c_light * ambient.horizon_fade(view, normal, surf.outward)
          coat = c_light * lobes.coat_albedo
        return coat_layers(lobes, base, coat, lobes.coat_nov, wp.vec3(0.0)), sky_seen, probe_rgb
    return base, sky_seen, probe_rgb

  @wp.func(inline=True)
  def _rich_soft_sample(  # noqa: PLR0915 (bound-folded rect/curved/dir/point blocker ray)
    p: RichLaunchParams,
    worldid: int,
    area_on: bool,
    is_area: bool,
    is_dir: bool,
    light: punctual.Light,
    al: area_lights.AreaLight,
    sh_origin: wp.vec3,
    normal: wp.vec3,
    l_dir: wp.vec3,
    u0: float,
    u1: float,
    hit_cone: float,
    use_translucent_shadow: bool,
    write_soft: bool,
  ) -> tuple[wp.vec3, float, float, float]:
    """Traces one blue-noise blocker-distance shadow ray; returns `(vis_w, ray_w, pen_px, occ_w)`
    with solid-angle rect/curved weighting matching `_rich_direct_lights`'s reference loop."""
    r_dir = l_dir
    r_max_d = wp.static(UNBOUNDED_SHADOW_DIST)
    d_lit = float(1.0)
    r_l = float(0.0)
    ray_w = float(1.0)
    do_r = bool(True)
    if area_on and is_area:
      if al.shape == wp.static(area_lights.SHAPE_RECT):
        base_v = al.center - sh_origin
        d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
        to_t = (
          base_v
          + al.axis_x * ((2.0 * u0 - 1.0) * al.half[0])
          + al.axis_y * ((2.0 * u1 - 1.0) * al.half[1])
        )
        r_l = 0.5 * (al.half[0] + al.half[1])
      else:
        d2_ref = float(1.0)
        to_t = area_lights.sample_curved(al, sh_origin, wp.vec2(u0, u1)) - sh_origin
        r_l = wp.max(al.radius, al.half[0])
      d2 = wp.dot(to_t, to_t)
      if d2 <= 1.0e-12:
        return wp.vec3(1.0), 1.0, 0.0, 0.0
      d_lit = wp.sqrt(d2)
      r_dir = to_t / d_lit
      cos_r = wp.dot(r_dir, normal)
      if cos_r <= 0.0:
        return wp.vec3(0.0), 0.0, 0.0, 0.0
      r_max_d = d_lit * wp.static(area_lights.SHADOW_END)
      if al.shape == wp.static(area_lights.SHAPE_RECT):
        s_d = d2_ref / wp.max(d2, 1.0e-12)
        ray_w = cos_r * s_d * wp.sqrt(s_d)
      else:
        ray_w = cos_r
    elif is_dir:
      r_l = light.radius
      one_m_c = 1.0 - wp.cos(light.radius)
      t1, t2 = texture.orthonormal_basis(l_dir)
      phi = wp.static(2.0 * wp.pi) * u1
      cos_t = 1.0 - u0 * one_m_c
      sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
      r_dir = l_dir * cos_t + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * sin_t
      do_r = wp.dot(r_dir, normal) > 0.0
    else:
      r_l = light.radius
      axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l_dir)
      t1, t2 = texture.orthonormal_basis(axis)
      phi = wp.static(2.0 * wp.pi) * u1
      rad_s = light.radius * wp.sqrt(u0)
      to_t = (light.pos - sh_origin) + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * rad_s
      d_lit = wp.length(to_t)
      if d_lit <= 1.0e-6:
        do_r = False
      else:
        r_dir = to_t / d_lit
        r_max_d = d_lit * wp.static(area_lights.SHADOW_END)
    vis_k = wp.vec3(1.0)
    t_blk = float(-1.0)
    if do_r:
      vis_k, t_blk = _rich_vis_ray_t(p, worldid, sh_origin, r_dir, r_max_d, use_translucent_shadow)
    pen_px = float(0.0)
    occ_w = float(0.0)
    if write_soft:
      vk_hi = wp.max(vis_k[0], wp.max(vis_k[1], vis_k[2]))
      if vk_hi < 0.999:
        occ_w = 1.0 - vk_hi
        pen_px = float(1.5)
        if t_blk >= 0.0:
          w_pen = wp.where(is_dir, t_blk * r_l, r_l * t_blk / wp.max(d_lit - t_blk, 0.08 * d_lit))
          pen_px = wp.clamp(w_pen / wp.max(hit_cone, 1.0e-5), 0.0, 4.0)
    return vis_k * ray_w, ray_w, pen_px, occ_w

  @wp.func
  def _rich_direct_lights(  # noqa: C901, PLR0915 (bound-folded hard vs soft direct lighting)
    p: RichLaunchParams,
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    sh_origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    world_exp: float,
    head_dir: wp.vec3,
    sh_seed: int,
    sh_stream: int,
    use_translucent_shadow: bool,
    px: int,
    py: int,
    tframe: int,
    hit_cone: float,
    hit_dist: float,
    adr: int,
    write_soft: bool,
    settled_packed: wp.uint32,
  ) -> wp.vec3:
    """Primary/layer direct headlight + punctual + bound-folded LTC area lights with hard shadows
    strictly split from soft shadows (`RICH_SOFT_SHADOWS == 0` folds away all soft-shadow loops,
    `soft_filter` 1/2 executes zero-loop bound-folded 1- or 2-ray penumbra tracing, and
    `shadow_compact == 1` skips settled interior casters cleanly)."""
    acc = wp.vec3(0.0)
    rt_flags = p.geo.rt.flags
    ep = p.env.params
    headlight_on = (rt_flags & wp.static(toggles.HEADLIGHT)) != 0 and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0

    area_on = (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
    soft_on = (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0
    filt_on = wp.static((not is_spp) and (not is_glass)) and (p.soft_filter != 0)
    compact_on = wp.static((not is_spp) and (not is_glass)) and (p.shadow_compact != 0)
    ltc_t1 = wp.vec3(0.0)
    ltc_m = wp.vec4(0.0)
    ltc_spec = wp.vec3(0.0)
    if area_on:
      ltc_t1, ltc_m, ltc_spec = _rich_ltc_base(p.lit, lobes, normal, view, nov)

    shadowed = (rt_flags & wp.static(toggles.SHADOWS)) != 0 and (p.geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    grid_on = (p.trace_flags & wp.static(RICH_LIGHT_GRID)) != 0
    cap_on = (p.trace_flags & wp.static(RICH_LIGHT_CAP)) != 0
    cell = int(-1)
    loop_start = int(0)
    loop_end = p.lit.nlight
    use_top = bool(False)
    top = _RichTopIds(-1)
    rem_irrad = wp.vec3(0.0)
    rank_next_li = int(-1)
    rank_weak_y = float(0.0)
    rank_next_y = float(0.0)
    if grid_on or cap_on:
      far = wp.vec3(0.0)
      if grid_on:
        cell, loop_start, loop_end, far = _rich_cell_range(p.lit, worldid, point, normal)
      k_cap = wp.where(cap_on, wp.min(p.geo.rt.light_cap, wp.static(RICH_LIGHT_CAP_MAX)), 0)
      if k_cap > 0 and (loop_end - loop_start) > k_cap:
        top, n_top, rem_irrad, rank_next_li, rank_weak_y, rank_next_y = _rich_rank_top(
          p.lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal
        )
        use_top = True
        loop_start = 0
        loop_end = n_top
      elif grid_on:
        rem_irrad = far

    track_vis = (grid_on or cap_on) and shadowed
    shad_sum = wp.vec3(0.0)
    unsh_sum = wp.vec3(0.0)
    has_next = int(0)
    if use_top and rank_next_li >= 0 and rank_next_y > 0.0:
      has_next = 1
    next_c = wp.vec3(0.0)
    next_contrib = wp.vec3(0.0)
    soft_acc = wp.vec3(0.0)
    soft_unsh = wp.vec3(0.0)
    pen_num = float(0.0)
    pen_w_sum = float(0.0)
    saw_lit = bool(False)
    saw_dark = bool(False)
    any_soft = bool(False)
    cur_lit_mask = wp.uint32(0)
    cur_dark_mask = wp.uint32(0)
    iter_start = wp.where(headlight_on, loop_start - 1, loop_start)
    for idx in range(iter_start, loop_end + has_next):
      is_head = headlight_on and idx < loop_start
      is_next = has_next != 0 and idx == loop_end
      is_area = bool(False)
      is_dir = bool(False)
      cast_sh = bool(False)
      c = wp.vec3(0.0)
      l_dir = wp.vec3(0.0)
      l_dist = float(0.0)
      l_scale = wp.vec3(0.0)
      widen = float(0.0)
      j = int(0)
      light = punctual.Light()
      al = area_lights.AreaLight()
      if is_head:
        l_scale = ep.headlight_color * (ep.headlight_intensity / world_exp)
        l_dir = -head_dir
      else:
        j = idx
        if is_next:
          j = rank_next_li
        elif grid_on or cap_on:
          if use_top:
            j = _rich_top_light(top, idx)
          elif grid_on:
            j = _rich_cell_light(p.lit, cell, idx)
        light = punctual.fetch(p.lit, worldid, j)
        if not light.active:
          continue
        if area_on and light.shape != wp.static(area_lights.SHAPE_NONE):
          is_area = True
          al = area_lights.area_of(light)
          c = _rich_eval_area_light(p.lit, al, ltc_t1, ltc_m, ltc_spec, normal, nov, lobes, point, coated)
          if wp.length_sq(c) <= 0.0:
            continue
          cast_sh = al.cast_shadow
        else:
          cast_sh = light.cast_shadow
          is_dir = light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
          l_dir, l_dist, l_scale = punctual.eval_light(
            light, (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0, point, p.lit.falloff_floor
          )
          widen = light_evaluators.source_widening(light, l_dist)
      if not is_area:
        nol = wp.dot(normal, l_dir)
        if nol <= 0.0 or wp.length_sq(l_scale) <= 0.0:
          continue
        c = bsdf_fn(lobes, normal, view, nov, l_dir, nol, l_scale, widen)
        if wp.length_sq(c) <= 0.0:
          continue

      if not (shadowed and cast_sh):
        if is_next:
          next_c = c
          next_contrib = c
        else:
          acc = acc + c
          if track_vis and not is_head:
            shad_sum = shad_sum + c
            unsh_sum = unsh_sum + c
        continue

      if is_next:
        next_c = c
      elif track_vis:
        unsh_sum = unsh_sum + c

      # `iso-native` shadow-edge temporal compaction: skip settled unanimous interior casters!
      if wp.static((not is_spp) and (not is_glass)):
        if compact_on and write_soft and (not is_next) and j < wp.static(shadow_compaction.COMPACT_MAX_LIGHTS):
          j_bit = wp.uint32(1) << wp.uint32(j)
          s_lit = (settled_packed & j_bit) != wp.uint32(0)
          s_dark = ((settled_packed >> wp.uint32(16)) & j_bit) != wp.uint32(0)
          if s_lit or s_dark:
            c_dir = l_dir
            c_dist = wp.static(UNBOUNDED_SHADOW_DIST)
            c_tan = float(0.0)
            if area_on and is_area:
              to_c = al.center - sh_origin
              dc = wp.length(to_c)
              if dc > 1.0e-6:
                c_dir = to_c / dc
                c_dist = dc
                c_tan = wp.max(al.radius, wp.max(al.half[0], al.half[1])) / dc
            elif is_dir:
              c_tan = wp.where(p.geo.rt.sun_disc != 0, light.radius, 0.0)
            else:
              to_c = light.pos - sh_origin
              dc = wp.length(to_c)
              if dc > 1.0e-6:
                c_dir = to_c / dc
                c_dist = dc
                c_tan = light.radius / dc
            if not _rich_hits_moving_caster(p, worldid, sh_origin, c_dir, c_dist, c_tan):
              if s_lit:
                cur_lit_mask = cur_lit_mask | j_bit
                contrib = c
              else:
                cur_dark_mask = cur_dark_mask | j_bit
                contrib = wp.vec3(0.0)
              if filt_on:
                is_sf = (
                  is_area
                  or (is_dir and p.geo.rt.sun_disc != 0 and light.radius > 0.0)
                  or ((not is_dir) and light.radius > 0.0)
                )
                if is_sf:
                  any_soft = True
                  if s_lit:
                    saw_lit = True
                  else:
                    saw_dark = True
                  soft_acc = soft_acc + contrib
                  soft_unsh = soft_unsh + c
              acc = acc + contrib
              if track_vis:
                shad_sum = shad_sum + contrib
              continue

      # Bound-folded 1- or 2-ray IGN blue-noise + blocker-distance contact-hardening (1 or 2).
      # Gated statically on `not (is_spp or is_glass)` so non-filterable glass / refracted layers
      # never compile or run 1-SPP shadow-filter code or carry extra `optixTrace` continuations.
      if wp.static((not is_spp) and (not is_glass)) and filt_on and write_soft and not is_next:
        is_soft_1 = bool(False)
        if is_area:
          is_soft_1 = True
        elif is_dir:
          is_soft_1 = p.geo.rt.sun_disc != 0 and light.radius > 0.0
        else:
          is_soft_1 = light.radius > 0.0
        if is_soft_1:
          # Spatial IGN blue noise + pure temporal R2 Cranley-Patterson rotation (no per-frame
          # spatial shift, avoiding integer phase resonance with the R2 golden-ratio stride).
          tf_f = float(tframe & 1023)
          fx = float(px) + 5.588238 * float(j)
          fy = float(py) + 7.123456 * float(j)
          p0 = 0.06711056 * fx + 0.00583715 * fy
          g0 = 52.9829189 * (p0 - wp.floor(p0))
          u0_r = (g0 - wp.floor(g0)) + 0.7548776662 * tf_f
          u0 = u0_r - wp.floor(u0_r)
          p1 = 0.06711056 * (fx + 11.3) + 0.00583715 * (fy + 19.7)
          g1 = 52.9829189 * (p1 - wp.floor(p1))
          u1_r = (g1 - wp.floor(g1)) + 0.5698402910 * tf_f
          u1 = u1_r - wp.floor(u1_r)
          c_lum = wp.max(grading_color.luminance(c), 1.0e-6)
          vis_w, w_tot, pen1, occ1 = _rich_soft_sample(
            p,
            worldid,
            area_on,
            is_area,
            is_dir,
            light,
            al,
            sh_origin,
            normal,
            l_dir,
            u0,
            u1,
            hit_cone,
            use_translucent_shadow,
            write_soft,
          )
          if occ1 > 0.001:
            pw1 = c_lum * occ1
            pen_num = pen_num + pen1 * pw1
            pen_w_sum = pen_w_sum + pw1
          if p.soft_filter == 2:
            u0s = u0 + 0.5
            u1s = u1 + 0.5
            vis_w2, w2, pen2, occ2 = _rich_soft_sample(
              p,
              worldid,
              area_on,
              is_area,
              is_dir,
              light,
              al,
              sh_origin,
              normal,
              l_dir,
              u0s - wp.floor(u0s),
              u1s - wp.floor(u1s),
              hit_cone,
              use_translucent_shadow,
              write_soft,
            )
            if occ2 > 0.001:
              pw2 = c_lum * occ2
              pen_num = pen_num + pen2 * pw2
              pen_w_sum = pen_w_sum + pw2
            vis_w = vis_w + vis_w2
            w_tot = w_tot + w2
          if w_tot > 0.0:
            vis = vis_w * (1.0 / w_tot)
          elif area_on and is_area:
            to_fb = area_lights.horizon_fallback_point(al, normal) - sh_origin
            d_fb = wp.length(to_fb)
            if d_fb > 1.0e-6 and wp.dot(to_fb, normal) > 0.0:
              vis = _rich_vis_ray(
                p, worldid, sh_origin, to_fb / d_fb, d_fb * wp.static(area_lights.SHADOW_END), use_translucent_shadow
              )
            else:
              vis = wp.vec3(1.0)
          else:
            vis = wp.vec3(1.0)
          vis_hi = wp.max(vis[0], wp.max(vis[1], vis[2]))
          vis_lo = wp.min(vis[0], wp.min(vis[1], vis[2]))
          if (
          wp.static((not is_spp) and (not is_glass))
          and compact_on
          and write_soft
          and j < wp.static(shadow_compaction.COMPACT_MAX_LIGHTS)
        ):
            j_bit = wp.uint32(1) << wp.uint32(j)
            if vis_lo >= 0.999:
              cur_lit_mask = cur_lit_mask | j_bit
            elif vis_hi <= 0.001:
              cur_dark_mask = cur_dark_mask | j_bit
          if write_soft:
            any_soft = True
            if vis_hi < 0.999:
              saw_dark = True
            if vis_hi > 0.001:
              saw_lit = True
          contrib = wp.cw_mul(c, vis)
          if write_soft:
            soft_acc = soft_acc + contrib
            soft_unsh = soft_unsh + c
          acc = acc + contrib
          if track_vis:
            shad_sum = shad_sum + contrib
          continue

      # Bound-folded hard vs soft shadow split: when `RICH_SOFT_SHADOWS == 0`, `use_soft_loop` is
      # a compile-time False so OptiX LLVM eliminates all soft-shadow loops, `SphericalRect`, and
      # `pattern` state, letting `light` and `al` die before `_rich_vis_ray`!
      use_soft_loop = bool(False)
      if (not filt_on) and soft_on and p.geo.rt.shadow_samples > 1:
        if is_area:
          use_soft_loop = True
        elif is_dir:
          use_soft_loop = p.geo.rt.sun_disc != 0 and light.radius > 0.0
        else:
          use_soft_loop = light.radius > 0.0
      if not use_soft_loop:
        sh_dir = l_dir
        sh_dist = wp.static(UNBOUNDED_SHADOW_DIST)
        if area_on and is_area:
          to_c = al.center - sh_origin
          if wp.dot(to_c, normal) <= 0.0:
            to_c = area_lights.horizon_fallback_point(al, normal) - sh_origin
            if wp.dot(to_c, normal) <= 0.0:
              acc = acc + c
              if track_vis:
                shad_sum = shad_sum + c
              continue
          d = wp.length(to_c)
          if d <= 0.0:
            acc = acc + c
            if track_vis:
              shad_sum = shad_sum + c
            continue
          sh_dir = to_c / wp.max(d, 1.0e-12)
          sh_dist = d * wp.static(area_lights.SHADOW_END)
        elif not is_dir:
          to_t = light.pos - sh_origin
          d = wp.length(to_t)
          if d <= 1.0e-6:
            acc = acc + c
            if track_vis:
              shad_sum = shad_sum + c
            continue
          sh_dir = to_t / wp.max(d, 1.0e-12)
          sh_dist = d * wp.static(area_lights.SHADOW_END)
        vis_h = _rich_vis_ray(p, worldid, sh_origin, sh_dir, sh_dist, use_translucent_shadow)
        if (
          wp.static((not is_spp) and (not is_glass))
          and compact_on
          and write_soft
          and j < wp.static(shadow_compaction.COMPACT_MAX_LIGHTS)
        ):
          j_bit = wp.uint32(1) << wp.uint32(j)
          if wp.min(vis_h[0], wp.min(vis_h[1], vis_h[2])) >= 0.999:
            cur_lit_mask = cur_lit_mask | j_bit
          elif wp.max(vis_h[0], wp.max(vis_h[1], vis_h[2])) <= 0.001:
            cur_dark_mask = cur_dark_mask | j_bit
        contrib = wp.cw_mul(c, vis_h)
        acc = acc + contrib
        if track_vis:
          shad_sum = shad_sum + contrib
        continue

      nsample = wp.max(p.geo.rt.shadow_samples, 1)
      pattern = area_lights.pattern_of(sh_seed, sh_stream, p.lit.nlight, j, nsample)
      is_rect = bool(False)
      one_minus_cos = float(0.0)
      d2_ref = float(1.0)
      base_v = l_dir
      t1 = wp.vec3(0.0)
      t2 = wp.vec3(0.0)
      if area_on and is_area:
        is_rect = al.shape == wp.static(area_lights.SHAPE_RECT)
        if is_rect:
          base_v = al.center - sh_origin
          t1 = al.axis_x * al.half[0]
          t2 = al.axis_y * al.half[1]
          d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
      elif is_dir:
        one_minus_cos = 1.0 - wp.cos(light.radius)
        t1, t2 = texture.orthonormal_basis(l_dir)
      else:
        axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l_dir)
        t1, t2 = texture.orthonormal_basis(axis)
        t1 = t1 * light.radius
        t2 = t2 * light.radius
        base_v = light.pos - sh_origin
      vis_sum = wp.vec3(0.0)
      w_sum = float(0.0)
      for k in range(nsample):
        u = area_lights.pattern_point(pattern, k)
        r_dir = base_v
        r_max_d = wp.static(UNBOUNDED_SHADOW_DIST)
        do_ray = bool(True)
        ray_w = float(1.0)
        if area_on and is_area:
          if is_rect:
            to_t = base_v + t1 * (2.0 * u[0] - 1.0) + t2 * (2.0 * u[1] - 1.0)
          else:
            to_t = area_lights.sample_curved(al, sh_origin, u) - sh_origin
          d2 = wp.dot(to_t, to_t)
          if d2 <= 0.0:
            vis_sum = vis_sum + wp.vec3(1.0)
            w_sum = w_sum + 1.0
            do_ray = False
          else:
            d = wp.sqrt(d2)
            r_dir = to_t / d
            r_max_d = d * wp.static(area_lights.SHADOW_END)
            cos_r = wp.dot(r_dir, normal)
            if cos_r <= 0.0:
              do_ray = False
            else:
              if is_rect:
                # Uniform-area solid-angle weight: cos_r * cos_l / d^2 == h_plane * cos_r / d^3;
                # scale by d2_ref^(3/2) so weights stay O(1) across micro and macro scales.
                s_d = d2_ref / wp.max(d2, 1.0e-12)
                ray_w = cos_r * s_d * wp.sqrt(s_d)
              else:
                ray_w = cos_r
              w_sum = w_sum + ray_w
        else:
          w_sum = w_sum + 1.0
          phi = wp.static(2.0 * wp.pi) * u[1]
          disk = t1 * wp.cos(phi) + t2 * wp.sin(phi)
          if is_dir:
            cos_t = 1.0 - u[0] * one_minus_cos
            sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
            r_dir = base_v * cos_t + disk * sin_t
            do_ray = wp.dot(r_dir, normal) > 0.0
          else:
            to_t = base_v + disk * wp.sqrt(u[0])
            d = wp.length(to_t)
            if d <= 0.0:
              vis_sum = vis_sum + wp.vec3(1.0)
              do_ray = False
            else:
              r_dir = to_t / d
              r_max_d = d * wp.static(area_lights.SHADOW_END)
        if do_ray:
          vis_sum = vis_sum + _rich_vis_ray(p, worldid, sh_origin, r_dir, r_max_d, use_translucent_shadow) * ray_w
      contrib = wp.vec3(0.0)
      vis_avg = wp.vec3(0.0)
      if w_sum > 0.0:
        vis_avg = vis_sum * (1.0 / w_sum)
        contrib = wp.cw_mul(c, vis_avg)
      elif area_on and is_area:
        to_fb = area_lights.horizon_fallback_point(al, normal) - sh_origin
        d_fb = wp.length(to_fb)
        if d_fb > 0.0 and wp.dot(to_fb, normal) > 0.0:
          vis_avg = _rich_vis_ray(
            p, worldid, sh_origin, to_fb / d_fb, d_fb * wp.static(area_lights.SHADOW_END), use_translucent_shadow
          )
          contrib = wp.cw_mul(c, vis_avg)
        else:
          vis_avg = wp.vec3(1.0)
          contrib = c
      if is_next:
        next_contrib = contrib
      else:
        if (
          wp.static((not is_spp) and (not is_glass))
          and compact_on
          and write_soft
          and j < wp.static(shadow_compaction.COMPACT_MAX_LIGHTS)
        ):
          j_bit = wp.uint32(1) << wp.uint32(j)
          if wp.min(vis_avg[0], wp.min(vis_avg[1], vis_avg[2])) >= 0.999:
            cur_lit_mask = cur_lit_mask | j_bit
          elif wp.max(vis_avg[0], wp.max(vis_avg[1], vis_avg[2])) <= 0.001:
            cur_dark_mask = cur_dark_mask | j_bit
        acc = acc + contrib
        if track_vis:
          shad_sum = shad_sum + contrib
    if grid_on or cap_on:
      rem_rad = _rich_far_remainder(rem_irrad, lobes, coated)
      vis_k = float(1.0)
      if shadowed:
        vis_k = shadow_budget.visible_share(shad_sum, unsh_sum)
      res_k = acc + rem_rad * vis_k
      if has_next != 0:
        margin = wp.clamp((rank_weak_y - rank_next_y) / wp.max(rank_weak_y, 1.0e-30), 0.0, 1.0)
        rem_more_irrad = wp.max(rem_irrad - _rich_light_estimate(p.lit, worldid, rank_next_li, point, normal), wp.vec3(0.0))
        rem_more_rad = _rich_far_remainder(rem_more_irrad, lobes, coated)
        vis_k1 = float(1.0)
        if shadowed:
          vis_k1 = shadow_budget.visible_share(shad_sum + next_contrib, unsh_sum + next_c)
        res_k1 = (acc + next_contrib) + rem_more_rad * vis_k1
        acc = res_k1 + (res_k - res_k1) * margin
      else:
        acc = res_k
    if wp.static((not is_spp) and (not is_glass)):
      sh_compact_ptr = _rich_aux(p, wp.static(AUX_SH_COMPACT_PTR))
      if compact_on and write_soft and sh_compact_ptr != wp.uint64(0):
        ptrs_w = wp.array(ptr=sh_compact_ptr, dtype=wp.uint64, shape=(wp.static(shadow_compaction.PTR_COUNT),))
        n_slots = p.cams.camera_pos.shape[0] * p.nray
        wp.array(ptr=ptrs_w[wp.static(shadow_compaction.PTR_CUR_MASK)], dtype=wp.uint32, shape=(n_slots,))[
          worldid * p.nray + adr
        ] = cur_lit_mask | (cur_dark_mask << wp.uint32(16))
      if filt_on and write_soft:
        st_s = int(0)
        if any_soft:
          if saw_lit and saw_dark:
            st_s = 3
          elif saw_lit:
            st_s = 1
          else:
            st_s = 2
        pen_out = wp.where(pen_w_sum > 1.0e-9, pen_num / wp.max(pen_w_sum, 1.0e-9), 0.0)
        _rich_store_soft_buf(
          p, worldid, adr, soft_acc, soft_unsh, pen_out, hit_dist, normal, st_s
        )
    return acc

  if need_bounce_shader:

    @wp.func
    def _rich_trace_reflections(  # noqa: C901, PLR0915 (separate 1-bounce reflection pass, folded when THIN_REFLECT == 0)
      p: RichLaunchParams,
      worldid: int,
      sh_origin: wp.vec3,
      src_normal: wp.vec3,
      cone: float,
      world_exp: float,
      head_dir: wp.vec3,
      layer_scale: wp.vec3,
      base_w: float,
      base_dir: wp.vec3,
      base_spread: float,
      base_open: wp.vec3,
      base_weight: wp.vec3,
      coat_w: float,
      coat_dir: wp.vec3,
      coat_spread: float,
      coat_open: wp.vec3,
      coat_weight: wp.vec3,
      use_translucent_shadow: bool,
    ) -> tuple[wp.vec3, float]:
      """1-bounce dominant reflection pass (base + optional coat) with lazy compact LTC & sun
      shadows. Returns `(reflection_radiance, base_hit_dist)`."""
      acc = wp.vec3(0.0)
      base_hit_dist = float(0.0)
      if (p.trace_flags & wp.static(THIN_REFLECT)) == 0:
        return acc, base_hit_dist
      coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
      rt_flags = p.geo.rt.flags
      ep = p.env.params
      shadows_on = (rt_flags & wp.static(toggles.SHADOWS)) != 0 and (p.geo.bits2 & wp.static(toggles.SHADOWS)) != 0
      sun_shadow = p.geo.rt.reflection_shadows != 0 and shadows_on
      has_base = base_w > 0.0 and wp.length_sq(base_weight) > 0.0
      refl_end = wp.where(has_base, 1, 0)
      if coated:
        if coat_w > 0.0 and wp.length_sq(coat_weight) > 0.0:
          refl_end = 2
      for rpass in range(refl_end):
        r_active = has_base
        r_dir = base_dir
        r_spread = base_spread
        r_open = base_open
        r_weight = base_weight
        if coated and rpass == 1:
          r_active = coat_w > 0.0 and wp.length_sq(coat_weight) > 0.0
          r_dir = coat_dir
          r_spread = coat_spread
          r_open = coat_open
          r_weight = coat_weight
        if r_active:
          eff_weight = wp.cw_mul(r_weight, layer_scale)
          if wp.length_sq(eff_weight) > 0.0:
            r_hit = _rich_trace_closest(p, worldid, sh_origin, r_dir, wp.static(float(MJ_MAXVAL)))
            if r_hit.instance_id == -1:
              acc = acc + wp.cw_mul(r_open, eff_weight)
            else:
              if rpass == 0:
                base_hit_dist = r_hit.dist
              r_pt = sh_origin + r_dir * r_hit.dist
              r_cone = cone + r_spread * r_hit.dist
              r_surf, r_normal = _rich_eval_surface_refl(  # pyrefly: ignore[not-callable]
                p.geo, p.geo.cut, p.trace_flags, worldid, r_hit, r_pt, r_dir, r_cone, wp.static(is_any_glass)  # pyrefly: ignore[bad-argument-type]
              )
              r_view = -r_dir
              r_nov = wp.max(wp.dot(r_normal, r_view), 1.0e-4)
              r_lobes = lobes_fn(p.env.dfg_lut, r_surf, r_nov)
              r_amb, sky_seen, r_probe_irrad = _rich_hit_ambient(
                p.env, p.trace_flags, worldid, r_lobes, r_surf, r_pt, r_normal, r_view, r_nov, r_spread
              )
              r_alpha = float(1.0)
              r_base_color = wp.vec3(0.0)
              r_spec_only = bool(False)
              if wp.static(is_any_glass):
                r_alpha = r_surf.alpha
                r_base_color = r_surf.base_color
                r_spec_only = r_surf.specular_only
              r_emissive = r_surf.emissive
              if (p.trace_flags & wp.static(RICH_LIGHT_PANELS)) != 0:
                if (
                  (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0
                  and r_emissive[0] + r_emissive[1] + r_emissive[2] > 0.0
                  and r_hit.instance_id >= 0
                  and (rt_flags & wp.static(toggles.LIGHT_PANELS)) != 0
                ):
                  pli = p.geo.cut.instance_emitter_light[r_hit.instance_id]
                  if pli >= 0:
                    panel = punctual.fetch(p.lit, worldid, pli)
                    is_planar = panel.shape == wp.static(area_lights.SHAPE_RECT) or panel.shape == wp.static(
                      area_lights.SHAPE_DISK
                    )
                    emits_toward = (not is_planar) or wp.dot(sh_origin - panel.pos, panel.dir) > 0.0
                    if panel.active and emits_toward:
                      if _rich_light_is_exact(p, worldid, pli, sh_origin, src_normal):
                        r_emissive = wp.vec3(0.0)
                    elif is_planar and pli > 0:
                      # Two-sided panels emit adjacent opposite-facing lights `(pli - 1, pli)`
                      # mapped onto `instance_emitter_light[inst] = pli`; check sibling `pli - 1`.
                      prev_panel = punctual.fetch(p.lit, worldid, pli - 1)
                      if (
                        prev_panel.active
                        and prev_panel.shape == panel.shape
                        and wp.dot(prev_panel.dir, panel.dir) < -0.99
                        and wp.dot(sh_origin - prev_panel.pos, prev_panel.dir) > 0.0
                      ):
                        if _rich_light_is_exact(p, worldid, pli - 1, sh_origin, src_normal):
                          r_emissive = wp.vec3(0.0)
              r_emitted = emission_radiance(r_emissive, world_exp, ep.relative_emission)
              if coated:
                r_emitted = surface.coat_emission(r_lobes, r_emitted)
              r_rad = r_emitted + r_amb
              r_sh_origin = r_surf.origin
              r_head_on = (
                (rt_flags & wp.static(toggles.HEADLIGHT)) != 0
                and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0
              )
              sun = reflections.sun_visibility(sky_seen)
              r_area_on = (p.lit.bits & wp.static(toggles.CLASS_AREA)) != 0
              r_ltc_t1 = wp.vec3(0.0)
              r_ltc_m = wp.vec4(0.0)
              r_ltc_spec = wp.vec3(0.0)
              r_has_ltc = bool(False)
              r_grid_on = (p.trace_flags & wp.static(RICH_LIGHT_GRID)) != 0
              r_cap_on = p.geo.rt.hit_light_cap > 0
              r_cell = int(-1)
              r_start = int(0)
              r_end = p.lit.nlight
              r_use_top = bool(False)
              r_top = _RichTopIds(-1)
              if r_grid_on or r_cap_on:
                r_far = wp.vec3(0.0)
                if r_grid_on:
                  r_cell, r_start, r_end, r_far = _rich_cell_range(p.lit, worldid, r_pt, r_normal)
                r_kcap = wp.where(r_cap_on, wp.min(p.geo.rt.hit_light_cap, wp.static(RICH_LIGHT_CAP_MAX)), 0)
                if r_kcap > 0 and (r_end - r_start) > r_kcap:
                  r_top, r_ntop, r_rem, _r_nli, _r_wy, _r_ny = _rich_rank_top(
                    p.lit, worldid, r_cell, r_start, r_end, r_kcap, r_far, r_pt, r_normal
                  )
                  r_rad = r_rad + _rich_far_remainder(r_rem, r_lobes, coated)
                  r_use_top = True
                  r_start = 0
                  r_end = r_ntop
                elif r_grid_on:
                  r_rad = r_rad + _rich_far_remainder(r_far, r_lobes, coated)
              r_iter_start = wp.where(r_head_on, r_start - 1, r_start)
              for ridx in range(r_iter_start, r_end):
                r_is_head = r_head_on and ridx < r_start
                r_cast = bool(False)
                r_is_dir = bool(False)
                rl_dir = -head_dir
                rl_scale = wp.vec3(0.0)
                r_widen = float(0.0)
                if r_is_head:
                  rl_scale = ep.headlight_color * (ep.headlight_intensity / world_exp)
                else:
                  rj = ridx
                  if r_grid_on or r_cap_on:
                    if r_use_top:
                      rj = _rich_top_light(r_top, ridx)
                    elif r_grid_on:
                      rj = _rich_cell_light(p.lit, r_cell, ridx)
                  rlight = punctual.fetch(p.lit, worldid, rj)
                  if not rlight.active:
                    continue
                  if r_area_on and rlight.shape != wp.static(area_lights.SHAPE_NONE):
                    if not r_has_ltc:
                      r_ltc_t1, r_ltc_m, r_ltc_spec = _rich_ltc_base(p.lit, r_lobes, r_normal, r_view, r_nov)
                      r_has_ltc = True
                    r_rad = r_rad + _rich_eval_area_light_compact(
                      p.lit,
                      area_lights.area_of(rlight),
                      r_ltc_t1,
                      r_ltc_m,
                      r_ltc_spec,
                      r_normal,
                      r_nov,
                      r_lobes,
                      r_pt,
                      coated,
                    )
                    continue
                  r_cast = rlight.cast_shadow
                  r_is_dir = rlight.type == wp.static(punctual.LIGHT_DIRECTIONAL)
                  rl_dir, rl_dist, rl_scale = punctual.eval_light(
                    rlight, (p.lit.bits & wp.static(toggles.SCENE_SPOT)) != 0, r_pt, p.lit.falloff_floor
                  )
                  r_widen = light_evaluators.source_widening(rlight, rl_dist)
                r_nol = wp.dot(r_normal, rl_dir)
                if r_nol > 0.0 and wp.length_sq(rl_scale) > 0.0:
                  rc = bsdf_fn(r_lobes, r_normal, r_view, r_nov, rl_dir, r_nol, rl_scale, r_widen)
                  if sun_shadow and r_cast and r_is_dir and wp.length_sq(rc) > 0.0:
                    r_rad = r_rad + wp.cw_mul(
                      rc,
                      _rich_vis_ray(
                        p, worldid, r_sh_origin, rl_dir, wp.static(UNBOUNDED_SHADOW_DIST), use_translucent_shadow
                      ),
                    )
                  else:
                    if shadows_on and r_cast and r_is_dir:
                      rc = rc * sun
                    r_rad = r_rad + rc
              if wp.static(is_any_glass):
                if (rt_flags & wp.static(toggles.TRANSPARENCY)) != 0 and (p.geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
                  r_rad = reflections._blend_translucent_hit(
                    r_rad,
                    r_open,
                    r_probe_irrad,
                    sky_seen,
                    r_lobes,
                    r_alpha,
                    r_base_color,
                    r_spec_only,
                    True,
                  )
              acc = acc + wp.cw_mul(r_rad, eff_weight)
      return acc, base_hit_dist

  if is_refl or is_glass or is_glass_opaque:

    @wp.func(inline=True)
    def _rich_enqueue_refl(
      p: RichLaunchParams,
      worldid: int,
      adr: int,
      camid: int,
      prim_rad: wp.vec3,
      sh_origin: wp.vec3,
      src_normal: wp.vec3,
      cone: float,
      head_dir: wp.vec3,
      layer_scale: wp.vec3,
      base_w: float,
      base_dir: wp.vec3,
      base_spread: float,
      base_open: wp.vec3,
      base_weight: wp.vec3,
      coat_w: float,
      coat_dir: wp.vec3,
      coat_spread: float,
      coat_open: wp.vec3,
      coat_weight: wp.vec3,
    ) -> tuple[bool, wp.vec3]:
      """Merges aligned base+coat lobes into a single reflection ray (`dot > COAT_MERGE_COS`),
      promotes coat-only lobes into slot 0, and appends a compact entry into `p.refl_queue_ptr`.
      Returns `(enqueued, overflow_fallback_rad)`."""
      if (p.trace_flags & wp.static(THIN_REFLECT)) == 0:
        return False, wp.vec3(0.0)
      coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
      eb_w = wp.cw_mul(base_weight, layer_scale)
      ec_w = wp.cw_mul(coat_weight, layer_scale) if coated else wp.vec3(0.0)
      has_b = base_w > 0.0 and wp.length_sq(eb_w) > 0.0
      has_c = coated and coat_w > 0.0 and wp.length_sq(ec_w) > 0.0
      if not has_b and not has_c:
        return False, wp.vec3(0.0)
      r_dir = base_dir
      r_spr = base_spread
      r_open = base_open
      r_wt = eb_w
      c_dir = coat_dir
      c_spr = coat_spread
      c_open = coat_open
      c_wt = ec_w
      if has_b and has_c:
        if wp.dot(r_dir, c_dir) > wp.static(COAT_MERGE_COS):
          wb_l = r_wt[0] + r_wt[1] + r_wt[2]
          wc_l = c_wt[0] + c_wt[1] + c_wt[2]
          inv_wl = 1.0 / wp.max(wb_l + wc_l, 1.0e-12)
          r_dir = wp.normalize(r_dir * wb_l + c_dir * wc_l)
          r_spr = (r_spr * wb_l + c_spr * wc_l) * inv_wl
          w_tot = r_wt + c_wt
          r_open = wp.vec3(
            (r_open[0] * r_wt[0] + c_open[0] * c_wt[0]) / wp.max(w_tot[0], 1.0e-12),
            (r_open[1] * r_wt[1] + c_open[1] * c_wt[1]) / wp.max(w_tot[1], 1.0e-12),
            (r_open[2] * r_wt[2] + c_open[2] * c_wt[2]) / wp.max(w_tot[2], 1.0e-12),
          )
          r_wt = w_tot
          has_c = False
          c_wt = wp.vec3(0.0)
      elif has_c:
        r_dir = c_dir
        r_spr = c_spr
        r_open = c_open
        r_wt = c_wt
        has_c = False
        c_wt = wp.vec3(0.0)

      refl_queue_ptr = _rich_aux(p, wp.static(AUX_REFL_QUEUE_PTR))
      ptrs = wp.array(ptr=refl_queue_ptr, dtype=wp.uint64, shape=(wp.static(RQ_PTRS_LEN),))
      cnt = wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(2,))
      cap = int(ptrs[wp.static(RQ_CAPACITY)])
      slot_q = wp.atomic_add(cnt, 0, 1)
      if slot_q >= cap:
        fb = wp.cw_mul(r_open, r_wt)
        if has_c:
          fb = fb + wp.cw_mul(c_open, c_wt)
        return False, fb
      wp.array(ptr=ptrs[wp.static(RQ_PIX_ID)], dtype=wp.vec3i, shape=(cap,))[slot_q] = wp.vec3i(worldid, adr, camid)
      if wp.static(is_refl):
        wp.array(ptr=ptrs[wp.static(RQ_PRIM_RAD)], dtype=wp.vec3, shape=(cap,))[slot_q] = prim_rad
      wp.array(ptr=ptrs[wp.static(RQ_ORIGIN)], dtype=wp.vec3, shape=(cap,))[slot_q] = sh_origin
      wp.array(ptr=ptrs[wp.static(RQ_RAY_DIR)], dtype=wp.vec3, shape=(cap,))[slot_q] = r_dir
      wp.array(ptr=ptrs[wp.static(RQ_OPEN_RGB)], dtype=wp.vec3, shape=(cap,))[slot_q] = r_open
      wp.array(ptr=ptrs[wp.static(RQ_WEIGHT)], dtype=wp.vec3, shape=(cap,))[slot_q] = r_wt
      wp.array(ptr=ptrs[wp.static(RQ_CONE_SPREAD)], dtype=wp.vec2, shape=(cap,))[slot_q] = wp.vec2(cone, r_spr)
      wp.array(ptr=ptrs[wp.static(RQ_NORMALS_HEAD)], dtype=wp.vec2ui, shape=(cap,))[slot_q] = wp.vec2ui(
        pack_unit(src_normal), pack_unit(head_dir)
      )
      if coated:
        wp.array(ptr=ptrs[wp.static(RQ_COAT_WEIGHT)], dtype=wp.vec3, shape=(cap,))[slot_q] = c_wt
        if has_c:
          wp.array(ptr=ptrs[wp.static(RQ_COAT_DIR)], dtype=wp.vec3, shape=(cap,))[slot_q] = c_dir
          wp.array(ptr=ptrs[wp.static(RQ_COAT_SPREAD)], dtype=float, shape=(cap,))[slot_q] = c_spr
          wp.array(ptr=ptrs[wp.static(RQ_COAT_OPEN)], dtype=wp.vec3, shape=(cap,))[slot_q] = c_open
      return True, wp.vec3(0.0)

  # =========================================================================
  # Raygen 1 / 1B: `__raygen__fast_refl` / `__raygen__fast_glass_opaque` (K030)
  # =========================================================================
  if is_refl or is_glass_opaque:
    prim_name = RICH_GLASS_OPAQUE if is_glass_opaque else RICH_REFL

    @_rich_program(module, prim_name)
    def raygen_fast_refl(p: RichLaunchParams):  # noqa: C901, PLR0915 (straight-line primary + separate reflection pass)
      """1-SPP opaque rich raygen (also K030 Pass 1A for glass scenes: shades 90-98% opaque hits
      at 96-128 regs and compacts translucent/glass hits into `AUX_GLASS_QUEUE_PTR`)."""
      local_tid = int(native.optix_launch_index())
      tid = int(p.offset + wp.int64(local_tid))
      if tid >= p.total_threads:
        return
      has_color = out_on(p.out.bits, wp.static(OUT_ANY_COLOR))
      worldid, pix = _rich_decode_pixel_1spp(p, tid, has_color)
      if worldid < 0 or pix.camid == -1:
        return
      pix = _rich_apply_rolling_shutter(p, worldid, pix)
      pix = _rich_apply_taa_jitter(p, worldid, pix)
      camid = pix.camid
      adr = camera.buffer_index(pix)
      cam_adr_sh = wp.where((p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0, pix.lens.adr, 0)
      cam_w_sh = wp.where((p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0, pix.width, 0)
      need_px = p.soft_filter != 0 or p.shadow_compact != 0 or (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0
      px_py = wp.where(need_px, (pix.py << 16) | (pix.px & 0xFFFF), 0)
      want_rgb = has_color and pix.want_rgb
      want_depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
      want_seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))
      want_hit_aovs = out_on(p.out.bits, wp.static(_RICH_HIT_AOVS))
      want_surf_aovs = out_on(p.out.bits, wp.static(_RICH_SURFACE_AOVS))

      need_cone = want_rgb or want_surf_aovs or wp.static(is_glass_opaque)
      origin, direction, max_dist, depth_axis, spread, width = _rich_camera_ray_and_cone(p, pix, 1, 0, 0, need_cone)
      near_d = float(0.0)
      zfar = float(0.0)
      depth_z = float(1.0)
      if want_depth:
        near_d = camera.near_ray_dist(depth_axis, pix.lens.znear)
        zfar = pix.lens.zfar
        depth_z = -depth_axis[2]

      head_dir = wp.vec3(0.0)
      if (
        want_rgb
        and (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
        and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0
      ):
        head_dir = camera.headlight_dir(pix)

      hit = _rich_trace_closest(p, worldid, origin, direction, max_dist)
      _rich_store_primary_vis(p, worldid, adr, hit)

      ep = p.env.params
      if (p.trace_flags & wp.static(RICH_VISIBLE_LIGHTS)) != 0 and p.lit.nvisible > 0:
        vl_lim = wp.where(hit.instance_id == -1, max_dist, hit.dist)
        s_res = visible_lights.closest(p.lit.lights, p.lit.visible, p.lit.nvisible, worldid, origin, direction, vl_lim)
        if s_res[3] > 0.0:
          if want_depth or want_seg or want_hit_aovs:
            _rich_write_geometry(
              p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, no_hit(0.0), origin, direction
            )
          _rich_clear_soft_buf(p, worldid, adr)
          _rich_clear_compact(p, worldid, adr)
          _rich_clear_svgf(p, worldid, adr)
          vl_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          if want_surf_aovs:
            _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, vl_rad)
          if want_rgb:
            _rich_write_pixel(p, worldid, camid, adr, vl_rad, 1.0)
          return
      if hit.instance_id == -1:
        if want_depth or want_seg or want_hit_aovs:
          _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit, origin, direction)
        _rich_clear_soft_buf(p, worldid, adr)
        _rich_clear_compact(p, worldid, adr)
        _rich_clear_svgf(p, worldid, adr)
        if want_surf_aovs:
          _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
        if want_rgb:
          rad = bg_fn(p.env, ep, worldid, direction, spread, True)
          _rich_write_pixel(p, worldid, camid, adr, rad, 0.0)
        return

      if not wp.static(is_glass_opaque):
        if want_depth or want_seg or want_hit_aovs:
          _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit, origin, direction)
        if not want_rgb and not want_surf_aovs:
          return

      if wp.static(is_glass_opaque):
        rt_flags_g = p.geo.rt.flags
        is_solid_exit = (
          (p.geo.cut.bits & wp.static(toggles.CLASS_GLASS)) != 0
          and (p.geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
          and (rt_flags_g & wp.static(toggles.TRANSPARENCY)) != 0
          and (p.geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
          and hit.instance_id >= 0
          and hit.instance_id != wp.static(FLEX_HIT)
          and layer.leaves_solid(p.geo.cut.instance_optics, hit.instance_id, hit.normal, direction)
        )
        if is_solid_exit:
          gq_ptr = _rich_aux(p, wp.static(AUX_GLASS_QUEUE_PTR))
          gptrs = wp.array(ptr=gq_ptr, dtype=wp.uint64, shape=(wp.static(GQ_PTRS_LEN),))
          gcap = int(gptrs[wp.static(GQ_CAPACITY)])
          gcnt = wp.array(ptr=gptrs[wp.static(GQ_COUNT)], dtype=int, shape=(1,))
          gslot = wp.atomic_add(gcnt, 0, 1)
          if gslot < gcap:
            wp.array(ptr=gptrs[wp.static(GQ_SLOTS)], dtype=wp.int32, shape=(gcap,))[gslot] = wp.int32(local_tid)
          return

      point = origin + direction * hit.dist
      cone = width + spread * hit.dist
      surf, normal = _rich_eval_surface(
        p.geo, p.geo.cut, p.trace_flags, worldid, hit, point, direction, cone, wp.static(is_glass_opaque)  # pyrefly: ignore[bad-argument-type]
      )
      if wp.static(is_glass_opaque):
        cover = cover_fn(p.geo, p.env, surf, normal, direction, hit)  # pyrefly: ignore[not-callable]
        if cover.specular_only or cover.opacity < 0.99999:
          gq_ptr = _rich_aux(p, wp.static(AUX_GLASS_QUEUE_PTR))
          gptrs = wp.array(ptr=gq_ptr, dtype=wp.uint64, shape=(wp.static(GQ_PTRS_LEN),))
          gcap = int(gptrs[wp.static(GQ_CAPACITY)])
          gcnt = wp.array(ptr=gptrs[wp.static(GQ_COUNT)], dtype=int, shape=(1,))
          gslot = wp.atomic_add(gcnt, 0, 1)
          if gslot < gcap:
            wp.array(ptr=gptrs[wp.static(GQ_SLOTS)], dtype=wp.int32, shape=(gcap,))[gslot] = wp.int32(local_tid)
          return
        if want_depth or want_seg or want_hit_aovs:
          _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit, origin, direction)
        if not want_rgb and not want_surf_aovs:
          return

      world_exp = exposure_at(p.env.exposure, worldid)
      emitted = emission_radiance(surf.emissive, world_exp, ep.relative_emission)
      view = -direction
      nov = wp.max(wp.dot(normal, view), 1.0e-4)
      lobes = lobes_fn(p.env.dfg_lut, surf, nov)
      if (p.trace_flags & wp.static(RICH_COATED)) != 0:
        emitted = surface.coat_emission(lobes, emitted)
      if want_surf_aovs:
        _rich_write_surface_aovs(
          p.out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, emitted
        )
      if not want_rgb:
        return

      # Extract only 10 floats from `surf` so `surf` dies before direct lights & shadows.
      ao_micro = surf.occlusion
      amb_normal = surf.ambient_normal
      outward = surf.outward
      sh_origin = surf.origin
      px_s = px_py & 0xFFFF
      py_s = px_py >> 16
      sh_seed, sh_stream = _rich_shadow_seed_stream(p, worldid, cam_adr_sh, px_s, py_s, cam_w_sh, 0)
      soft_tf = _rich_soft_tframe(p, worldid)
      settled_pk = _rich_load_settled_packed(p, worldid, camid, px_s, py_s, adr, hit, point, normal)
      use_tsh = wp.static(is_glass_opaque) and (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0
      # Direct lighting runs BEFORE `_rich_indirect` so the 22 reflection registers (`base_*`,
      # `coat_*`) are not live across the LTC light loop and shadow `optixTrace` calls.
      dir_rad = _rich_direct_lights(
        p,
        worldid,
        lobes,
        point,
        normal,
        sh_origin,
        view,
        nov,
        world_exp,
        head_dir,
        sh_seed,
        sh_stream,
        use_tsh,
        px_s,
        py_s,
        soft_tf,
        cone,
        hit.dist,
        adr,
        True,
        settled_pk,
      )
      rad = emitted + dir_rad
      (
        ind_rad,
        base_w,
        base_dir,
        base_spread,
        base_open,
        base_weight,
        coat_w,
        coat_dir,
        coat_spread,
        coat_open,
        coat_weight,
        diff_irrad,
      ) = _rich_indirect(
        p.env,
        p.trace_flags,
        worldid,
        lobes,
        ao_micro,
        amb_normal,
        outward,
        point,
        normal,
        view,
        nov,
        spread,
      )
      rad = rad + ind_rad
      if (p.trace_flags & wp.static(RICH_SVGF)) != 0:
        albedo_d = wp.max(lobes.diffuse_color, wp.vec3(0.0))
        spec_init = wp.max(ind_rad - wp.cw_mul(diff_irrad, albedo_d), wp.vec3(0.0)) + dir_rad
        _rich_store_svgf_primary(p, worldid, adr, diff_irrad, albedo_d, spec_init)
      if (p.trace_flags & wp.static(THIN_REFLECT)) != 0:
        queued, fb_rad = _rich_enqueue_refl(
          p,
          worldid,
          adr,
          camid,
          wp.vec3(0.0) if wp.static(is_glass_opaque) else rad,
          sh_origin,
          normal,
          cone,
          head_dir,
          wp.vec3(1.0),
          base_w,
          base_dir,
          base_spread,
          base_open,
          base_weight,
          coat_w,
          coat_dir,
          coat_spread,
          coat_open,
          coat_weight,
        )
        if queued:
          if wp.static(is_glass_opaque):
            refl_queue_ptr = _rich_aux(p, wp.static(AUX_REFL_QUEUE_PTR))
            ptrs_g = wp.array(ptr=refl_queue_ptr, dtype=wp.uint64, shape=(wp.static(RQ_PTRS_LEN),))
            cnt_g = wp.array(ptr=ptrs_g[wp.static(RQ_COUNT)], dtype=int, shape=(2,))
            res_cap = int(ptrs_g[wp.static(RQ_GLASS_RES_CAP)])
            nworld_g = p.cams.camera_pos.shape[0]
            g_acc = wp.array(ptr=ptrs_g[wp.static(RQ_GLASS_ACCUM)], dtype=wp.float32, shape=(nworld_g * p.nray * 4,))
            g_base = (worldid * p.nray + adr) * 4
            g_acc[g_base + 0] = rad[0]
            g_acc[g_base + 1] = rad[1]
            g_acc[g_base + 2] = rad[2]
            g_acc[g_base + 3] = 1.0
            r_slot = wp.atomic_add(cnt_g, 1, 1)
            if r_slot < res_cap:
              wp.array(ptr=ptrs_g[wp.static(RQ_GLASS_RESOLVE)], dtype=wp.vec3i, shape=(res_cap,))[r_slot] = wp.vec3i(
                worldid, adr, camid
              )
          return
        if (p.trace_flags & wp.static(RICH_SVGF)) != 0 and wp.length_sq(fb_rad) > 0.0:
          _rich_add_svgf_bounce(p, worldid, adr, fb_rad, 0.0)
        rad = rad + fb_rad
      _rich_write_pixel(p, worldid, camid, adr, rad, 1.0)

  # =========================================================================
  # Raygen 2: `__raygen__fast_glass` (ONLY compiled in `raywarp_optix_thin_fast_glass`)
  # =========================================================================
  if is_glass:

    @_rich_program(module, RICH_GLASS)
    def raygen_fast_glass(p: RichLaunchParams):  # noqa: C901, PLR0915 (clean layer loop + separate reflection pass)
      """Glass & translucent layer raygen (supports both full-frame mode and K030 compacted
      `AUX_GLASS_QUEUE_PTR` mode): clean `for step in range(max_iters):` layer loop with exit-face
      fast shading, nested dielectric priority, smooth exit normals, final-iteration TIR fallback,
      direct lights before indirect, and separate 1-bounce reflections."""
      gq_ptr = _rich_aux(p, wp.static(AUX_GLASS_QUEUE_PTR))
      if gq_ptr != wp.uint64(0):
        gptrs = wp.array(ptr=gq_ptr, dtype=wp.uint64, shape=(wp.static(GQ_PTRS_LEN),))
        gcap = int(gptrs[wp.static(GQ_CAPACITY)])
        n_g = wp.min(wp.array(ptr=gptrs[wp.static(GQ_COUNT)], dtype=int, shape=(1,))[0], gcap)
        q_idx = int(native.optix_launch_index())
        if q_idx >= n_g:
          return
        local_g = int(wp.array(ptr=gptrs[wp.static(GQ_SLOTS)], dtype=wp.int32, shape=(gcap,))[q_idx])
        tid = int(p.offset + wp.int64(local_g))
      else:
        tid = int(p.offset + wp.int64(native.optix_launch_index()))
      if tid >= p.total_threads:
        return
      has_color = out_on(p.out.bits, wp.static(OUT_ANY_COLOR))
      worldid, pix = _rich_decode_pixel_1spp(p, tid, has_color)
      if worldid < 0 or pix.camid == -1:
        return
      pix = _rich_apply_rolling_shutter(p, worldid, pix)
      pix = _rich_apply_taa_jitter(p, worldid, pix)
      camid = pix.camid
      adr = camera.buffer_index(pix)
      cam_adr_sh = wp.where((p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0, pix.lens.adr, 0)
      cam_w_sh = wp.where((p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0, pix.width, 0)
      need_px = (p.trace_flags & wp.static(RICH_SOFT_SHADOWS)) != 0
      px_py = wp.where(need_px, (pix.py << 16) | (pix.px & 0xFFFF), 0)
      want_rgb = has_color and pix.want_rgb
      want_depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
      want_seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))
      want_hit_aovs = out_on(p.out.bits, wp.static(_RICH_HIT_AOVS))
      want_surf_aovs = out_on(p.out.bits, wp.static(_RICH_SURFACE_AOVS))

      need_cone = want_rgb or want_surf_aovs
      origin, direction, max_dist, depth_axis, spread, width = _rich_camera_ray_and_cone(p, pix, 1, 0, 0, need_cone)
      near_d = float(0.0)
      zfar = float(0.0)
      depth_z = float(1.0)
      if want_depth:
        near_d = camera.near_ray_dist(depth_axis, pix.lens.znear)
        zfar = pix.lens.zfar
        depth_z = -depth_axis[2]

      head_dir = wp.vec3(0.0)
      if (
        want_rgb
        and (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
        and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0
      ):
        head_dir = camera.headlight_dir(pix)

      ep = p.env.params
      world_exp = exposure_at(p.env.exposure, worldid)
      max_iters = _wf_layer_count(ep, p.geo.bits, p.geo.bits2)
      use_translucent_sh = (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0
      coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
      rt_flags = p.geo.rt.flags

      cur_origin = origin
      cur_dir = direction
      cur_spread = spread
      travelled = float(0.0)
      throughput = float(1.0)
      tint = wp.vec3(1.0)
      rad = wp.vec3(0.0)
      covered = float(0.0)
      inside = int(-1)
      layers_done = int(0)
      med_inst0 = int(-1)
      med_inst1 = int(-1)
      need_bg = bool(False)
      aov_written = bool(False)
      pix_has_refl = bool(False)

      for step in range(max_iters):
        remaining = wp.where(layers_done == ep.max_layers, 0.0, max_dist - travelled)
        hit = no_hit(0.0)
        if remaining > 0.0:
          hit = _rich_trace_closest(p, worldid, cur_origin, cur_dir, remaining)
        if inside >= 0 and (p.trace_flags & wp.static(THIN_LEAVE_GLASS)) != 0:
          hit = _rich_leave_hit(p, worldid, inside, cur_origin, cur_dir, hit)

        if step == 0:
          _rich_store_primary_vis(p, worldid, adr, hit)
          _rich_clear_soft_buf(p, worldid, adr)
          _rich_clear_compact(p, worldid, adr)

        if (p.trace_flags & wp.static(RICH_VISIBLE_LIGHTS)) != 0 and p.lit.nvisible > 0:
          vl_lim = wp.where(hit.instance_id == -1, remaining, hit.dist)
          s_res = visible_lights.closest(
            p.lit.lights, p.lit.visible, p.lit.nvisible, worldid, cur_origin, cur_dir, vl_lim
          )
          if s_res[3] > 0.0:
            vl_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
            if not aov_written:
              if want_depth or want_seg or want_hit_aovs:
                miss_h = no_hit(0.0)
                _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, miss_h, cur_origin, cur_dir)
              if want_surf_aovs:
                _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, vl_rad)
              _rich_clear_svgf(p, worldid, adr)
              aov_written = True
            covered = 1.0
            if not want_rgb:
              return
            if (p.geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
              rad = rad + wp.cw_mul(vl_rad, tint) * throughput
            else:
              rad = rad + vl_rad * throughput
            break

        if hit.instance_id == -1:
          if not aov_written:
            if want_depth or want_seg or want_hit_aovs:
              _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit, cur_origin, cur_dir)
            if want_surf_aovs:
              _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
            _rich_clear_svgf(p, worldid, adr)
            aov_written = True
          if not want_rgb:
            return
          handled_solid = False
          if remaining == 0.0 and inside >= 0 and (p.geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
            if _rich_in_solid(p.geo, p.geo.cut.instance_optics, inside):
              _fill, ahead, _probes, _sky, _q = _rich_diffuse_ambient_fast(p.env, worldid, cur_origin, cur_dir, cur_dir, 1.0)
              rad = rad + wp.cw_mul(ahead, tint) * throughput
              handled_solid = True
          if not handled_solid:
            need_bg = True
          break

        point = cur_origin + cur_dir * hit.dist
        is_solid_exit = (
          (aov_written or not want_surf_aovs)
          and (p.geo.cut.bits & wp.static(toggles.CLASS_GLASS)) != 0
          and (p.geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
          and (rt_flags & wp.static(toggles.TRANSPARENCY)) != 0
          and (p.geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
          and hit.instance_id >= 0
          and hit.instance_id != wp.static(FLEX_HIT)
          and layer.leaves_solid(p.geo.cut.instance_optics, hit.instance_id, hit.normal, cur_dir)
        )
        cone = width + cur_spread * (travelled + hit.dist)
        surf = Surface()
        normal = wp.vec3(0.0)
        emitted = wp.vec3(0.0)
        cover = layer.Coverage()
        obs_this_step = bool(False)
        if is_solid_exit:
          if not aov_written:
            if want_depth or want_seg or want_hit_aovs:
              obs_hit = hit
              obs_hit.dist = travelled + hit.dist
              _rich_write_geometry(
                p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, obs_hit, cur_origin - cur_dir * travelled, cur_dir
              )
            _rich_clear_svgf(p, worldid, adr)
            aov_written = True
            covered = 1.0
          if not want_rgb:
            return
          _epos, emat = _rich_pose(p.geo, worldid, hit.instance_id)
          normal = _wf_smooth_exit_normal(p.geo.cut, hit, emat)
          exit_out = -normal
          exit_cov_n = wp.where(
            wp.dot(exit_out, hit.normal) > 0.0 and wp.dot(exit_out, cur_dir) > 0.0, exit_out, hit.normal
          )
          cover = layer.exit_solid_coverage(
            p.geo,
            p.geo.cut.material_specular_roughness,
            p.geo.cut.instance_optics,
            worldid,
            hit.instance_id,
            hit.instance_id,
            exit_cov_n,
            cur_dir,
          )
        else:
          surf, normal = _rich_eval_surface(
            p.geo, p.geo.cut, p.trace_flags, worldid, hit, point, cur_dir, cone, True  # pyrefly: ignore[bad-argument-type]
          )
          emitted = emission_radiance(surf.emissive, world_exp, ep.relative_emission)
          cover = cover_fn(p.geo, p.env, surf, normal, cur_dir, hit)
          invisible_blend = (
            (rt_flags & wp.static(toggles.TRANSPARENCY)) != 0
            and (p.geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
            and not cover.specular_only
            and cover.opacity <= wp.static(AOV_TRANSPARENT_EPS)
          )
          if not aov_written and not invisible_blend:
            if want_depth or want_seg or want_hit_aovs:
              obs_hit = hit
              obs_hit.dist = travelled + hit.dist
              _rich_write_geometry(
                p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, obs_hit, cur_origin - cur_dir * travelled, cur_dir
              )
            if want_surf_aovs:
              emitted_aov = emitted
              if coated and out_on(p.out.bits, wp.static(OUT_EMISSION)) and surf.clearcoat > 0.0 and surf.coat_openpbr:
                nov_aov = wp.max(wp.dot(normal, -cur_dir), 1.0e-4)
                t2 = material.coat_transmittance(surf.coat_color, wp.max(surf.coat_ior, 1.0e-3), nov_aov, nov_aov)
                single = wp.vec3(wp.sqrt(t2[0]), wp.sqrt(t2[1]), wp.sqrt(t2[2]))
                emitted_aov = wp.cw_mul(emitted_aov, wp.vec3(1.0 - surf.clearcoat) + single * surf.clearcoat)
              _rich_write_surface_aovs(
                p.out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, emitted_aov
              )
            aov_written = True
            obs_this_step = True
            covered = 1.0
            if not want_rgb:
              return

        prio = _rich_medium_priority(p.geo, p.geo.cut, worldid, hit.instance_id)
        medium = _rich_unpack_medium(p.geo, p.geo.cut, worldid, med_inst0, med_inst1)
        layer_scale, next_t, next_tint, next_dir, next_spread, counted, next_medium = _wf_blend_smooth(
          p.geo.cut.instance_optics,
          p.geo.cut.bits,
          ep.rt.flags,
          p.geo.bits2,
          throughput,
          tint,
          cover,
          cur_dir,
          hit,
          cur_spread,
          medium,
          prio,
          normal,
        )

        # Advance continuation state BEFORE direct/indirect shading so `next_*`, `next_medium`,
        # `medium`, and `hit` all die before shadow `optixTrace` (only 2 int32 IDs survive)!
        sh_view = -cur_dir
        sh_spread = cur_spread
        stop_after = layer.throughput_below_min(next_t, next_tint)
        tir_fallback = (not stop_after) and (step == max_iters - 1)
        if not stop_after:
          layers_done = layers_done + counted
          travelled = travelled + hit.dist
          offset_sign = wp.where(wp.dot(next_dir, hit.normal) >= 0.0, 1.0, -1.0)
          cur_origin = point + hit.normal * (offset_sign * ray_offset(point, offset_floor(p.geo, hit.instance_id)))
          cur_dir = next_dir
          cur_spread = next_spread
          throughput = next_t
          tint = next_tint
          inside = _rich_track_inside(p.geo, inside, hit, next_dir, next_medium)
          med_inst0 = next_medium.inst0
          med_inst1 = next_medium.inst1

        if not is_solid_exit and wp.length_sq(layer_scale) > 0.0:
          nov = wp.max(wp.dot(normal, sh_view), 1.0e-4)
          lobes = lobes_fn(p.env.dfg_lut, surf, nov)
          if coated:
            emitted = surface.coat_emission(lobes, emitted)
          ao_micro = surf.occlusion
          amb_normal = surf.ambient_normal
          outward = surf.outward
          sh_origin = surf.origin
          px_s = px_py & 0xFFFF
          py_s = px_py >> 16
          sh_seed, sh_stream = _rich_shadow_seed_stream(p, worldid, cam_adr_sh, px_s, py_s, cam_w_sh, 0)
          l_dir = _rich_direct_lights(
            p,
            worldid,
            lobes,
            point,
            normal,
            sh_origin,
            sh_view,
            nov,
            world_exp,
            head_dir,
            sh_seed,
            sh_stream,
            use_translucent_sh,
            px_s,
            py_s,
            0,
            cone,
            hit.dist,
            adr,
            False,
            wp.uint32(0),
          )
          l_rad = emitted + l_dir
          (
            ind_rad,
            base_w,
            base_dir,
            base_spread,
            base_open,
            base_weight,
            coat_w,
            coat_dir,
            coat_spread,
            coat_open,
            coat_weight,
            diff_irrad_g,
          ) = _rich_indirect(
            p.env,
            p.trace_flags,
            worldid,
            lobes,
            ao_micro,
            amb_normal,
            outward,
            point,
            normal,
            sh_view,
            nov,
            sh_spread,
          )
          if obs_this_step and (p.trace_flags & wp.static(RICH_SVGF)) != 0:
            albedo_g = wp.max(lobes.diffuse_color, wp.vec3(0.0))
            spec_g = wp.max(ind_rad - wp.cw_mul(diff_irrad_g, albedo_g), wp.vec3(0.0)) + l_dir
            _rich_store_svgf_primary(p, worldid, adr, diff_irrad_g, albedo_g, spec_g)
          rad = rad + wp.cw_mul(l_rad + ind_rad, layer_scale)
          if (p.trace_flags & wp.static(THIN_REFLECT)) != 0:
            queued_l, fb_l = _rich_enqueue_refl(
              p,
              worldid,
              adr,
              camid,
              wp.vec3(0.0),
              sh_origin,
              normal,
              cone,
              head_dir,
              layer_scale,
              base_w,
              base_dir,
              base_spread,
              base_open,
              base_weight,
              coat_w,
              coat_dir,
              coat_spread,
              coat_open,
              coat_weight,
            )
            if queued_l:
              pix_has_refl = True
            else:
              if obs_this_step and (p.trace_flags & wp.static(RICH_SVGF)) != 0 and wp.length_sq(fb_l) > 0.0:
                _rich_add_svgf_bounce_atomic(p, worldid, adr, fb_l, 0.0)
              rad = rad + fb_l
        elif obs_this_step and not is_solid_exit:
          _rich_clear_svgf(p, worldid, adr)

        if stop_after:
          break
        if tir_fallback:
          need_bg = True
          break

      if not aov_written:
        if want_depth or want_seg or want_hit_aovs:
          miss_h = no_hit(0.0)
          _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, miss_h, cur_origin, cur_dir)
        if want_surf_aovs:
          _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
        _rich_clear_svgf(p, worldid, adr)
        if not want_rgb:
          return

      if need_bg:
        bg = bg_fn(p.env, ep, worldid, cur_dir, cur_spread, True)
        if (p.geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
          rad = rad + wp.cw_mul(bg, tint) * throughput
        else:
          rad = rad + bg * throughput

      if (p.trace_flags & wp.static(THIN_REFLECT)) != 0 and pix_has_refl:
        refl_queue_ptr = _rich_aux(p, wp.static(AUX_REFL_QUEUE_PTR))
        ptrs_g = wp.array(ptr=refl_queue_ptr, dtype=wp.uint64, shape=(wp.static(RQ_PTRS_LEN),))
        cnt_g = wp.array(ptr=ptrs_g[wp.static(RQ_COUNT)], dtype=int, shape=(2,))
        res_cap = int(ptrs_g[wp.static(RQ_GLASS_RES_CAP)])
        nworld_g = p.cams.camera_pos.shape[0]
        g_acc = wp.array(ptr=ptrs_g[wp.static(RQ_GLASS_ACCUM)], dtype=wp.float32, shape=(nworld_g * p.nray * 4,))
        g_base = (worldid * p.nray + adr) * 4
        g_acc[g_base + 0] = rad[0]
        g_acc[g_base + 1] = rad[1]
        g_acc[g_base + 2] = rad[2]
        g_acc[g_base + 3] = covered
        r_slot = wp.atomic_add(cnt_g, 1, 1)
        if r_slot < res_cap:
          wp.array(ptr=ptrs_g[wp.static(RQ_GLASS_RESOLVE)], dtype=wp.vec3i, shape=(res_cap,))[r_slot] = wp.vec3i(
            worldid, adr, camid
          )
        return

      _rich_write_pixel(p, worldid, camid, adr, rad, covered)

  # =========================================================================
  # Raygen 2B / 2C: Compacted 2-Pass Reflection Bounce (`bounce` / `glass_bounce`)
  # =========================================================================
  if is_any_bounce:
    bounce_name = RICH_GLASS_BOUNCE if is_glass_bounce else RICH_BOUNCE

    @_rich_program(module, bounce_name)
    def raygen_fast_bounce(p: RichLaunchParams):
      """Compacted Pass 2 reflection raygen: straight-line 1 thread = 1 active glossy ray emitted
      by Pass 1 (no grid-stride loop so OptiX schedules/retires warps freely with zero tail-stall
      accumulation, 0 host syncs, CUDA-graph safe, zero `array_t` descriptors live across
      `optixTrace`)."""
      refl_queue_ptr = _rich_aux(p, wp.static(AUX_REFL_QUEUE_PTR))
      if (p.trace_flags & wp.static(THIN_REFLECT)) == 0 or refl_queue_ptr == wp.uint64(0):
        return
      ptrs = wp.array(ptr=refl_queue_ptr, dtype=wp.uint64, shape=(wp.static(RQ_PTRS_LEN),))
      cap = int(ptrs[wp.static(RQ_CAPACITY)])
      n_q = wp.min(wp.array(ptr=ptrs[wp.static(RQ_COUNT)], dtype=int, shape=(2,))[0], cap)
      idx = int(native.optix_launch_index())
      if idx >= n_q:
        return
      coated = (p.trace_flags & wp.static(RICH_COATED)) != 0
      use_translucent_sh = wp.static(is_glass_bounce) and (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) != 0
      nworld_g = p.cams.camera_pos.shape[0]
      pid = wp.array(ptr=ptrs[wp.static(RQ_PIX_ID)], dtype=wp.vec3i, shape=(cap,))[idx]
      worldid = pid[0]
      adr = pid[1]
      camid = pid[2]
      world_exp = exposure_at(p.env.exposure, worldid)
      sh_origin = wp.array(ptr=ptrs[wp.static(RQ_ORIGIN)], dtype=wp.vec3, shape=(cap,))[idx]
      nh = wp.array(ptr=ptrs[wp.static(RQ_NORMALS_HEAD)], dtype=wp.vec2ui, shape=(cap,))[idx]
      src_normal = unpack_unit(nh[0])
      head_dir = unpack_unit(nh[1])
      cs = wp.array(ptr=ptrs[wp.static(RQ_CONE_SPREAD)], dtype=wp.vec2, shape=(cap,))[idx]
      base_dir = wp.array(ptr=ptrs[wp.static(RQ_RAY_DIR)], dtype=wp.vec3, shape=(cap,))[idx]
      base_open = wp.array(ptr=ptrs[wp.static(RQ_OPEN_RGB)], dtype=wp.vec3, shape=(cap,))[idx]
      base_weight = wp.array(ptr=ptrs[wp.static(RQ_WEIGHT)], dtype=wp.vec3, shape=(cap,))[idx]
      coat_w = float(0.0)
      coat_dir = wp.vec3(0.0)
      coat_spread = float(0.0)
      coat_open = wp.vec3(0.0)
      coat_weight = wp.vec3(0.0)
      if coated:
        cw_v = wp.array(ptr=ptrs[wp.static(RQ_COAT_WEIGHT)], dtype=wp.vec3, shape=(cap,))[idx]
        if wp.length_sq(cw_v) > 0.0:
          coat_w = 1.0
          coat_weight = cw_v
          coat_dir = wp.array(ptr=ptrs[wp.static(RQ_COAT_DIR)], dtype=wp.vec3, shape=(cap,))[idx]
          coat_spread = wp.array(ptr=ptrs[wp.static(RQ_COAT_SPREAD)], dtype=float, shape=(cap,))[idx]
          coat_open = wp.array(ptr=ptrs[wp.static(RQ_COAT_OPEN)], dtype=wp.vec3, shape=(cap,))[idx]
      refl_rad, base_hit_dist = _rich_trace_reflections(
        p,
        worldid,
        sh_origin,
        src_normal,
        cs[0],
        world_exp,
        head_dir,
        wp.vec3(1.0),
        1.0,
        base_dir,
        cs[1],
        base_open,
        base_weight,
        coat_w,
        coat_dir,
        coat_spread,
        coat_open,
        coat_weight,
        use_translucent_sh,
      )
      if wp.static(is_glass_bounce):
        if (p.trace_flags & wp.static(RICH_SVGF)) != 0:
          _rich_add_svgf_bounce_atomic(p, worldid, adr, refl_rad, base_hit_dist)
        g_acc = wp.array(ptr=ptrs[wp.static(RQ_GLASS_ACCUM)], dtype=wp.float32, shape=(nworld_g * p.nray * 4,))
        g_base = (worldid * p.nray + adr) * 4
        wp.atomic_add(g_acc, g_base + 0, refl_rad[0])
        wp.atomic_add(g_acc, g_base + 1, refl_rad[1])
        wp.atomic_add(g_acc, g_base + 2, refl_rad[2])
      else:
        if (p.trace_flags & wp.static(RICH_SVGF)) != 0:
          _rich_add_svgf_bounce(p, worldid, adr, refl_rad, base_hit_dist)
        prim_rad = wp.array(ptr=ptrs[wp.static(RQ_PRIM_RAD)], dtype=wp.vec3, shape=(cap,))[idx]
        _rich_write_pixel(p, worldid, camid, adr, prim_rad + refl_rad, 1.0)

  # =========================================================================
  # Raygen 3: `__raygen__fast_spp` (ONLY compiled in `raywarp_optix_thin_fast_spp`)
  # =========================================================================
  if is_spp:

    @_rich_program(module, RICH_SPP)
    def raygen_fast_spp(p: RichLaunchParams):  # noqa: C901, PLR0915 (straight-line thread-per-sample multi-SPP)
      """Pure straight-line thread-per-sample multi-SPP raygen (ZERO sample loops!): 1 OptiX
      thread = 1 sub-pixel sample `(sx, sy)` with exact Raywarp R2 stratified jitter, tile-coherent
      `(tile, sub, lane)` atomic accumulation into `spp_accum`, and 1-SPP register pressure."""
      tid = int(p.offset + wp.int64(native.optix_launch_index()))
      if tid >= p.total_threads:
        return
      has_color = out_on(p.out.bits, wp.static(OUT_ANY_COLOR))
      worldid, pix, sub = _rich_decode_pixel_spp(p, tid, has_color)
      if worldid < 0 or pix.camid == -1:
        return
      pix = _rich_apply_rolling_shutter(p, worldid, pix)
      adr = camera.buffer_index(pix)
      cam_adr = pix.lens.adr
      want_rgb = has_color and pix.want_rgb
      want_depth = pix.want_depth and out_on(p.out.bits, wp.static(OUT_DEPTH))
      want_seg = pix.want_seg and out_on(p.out.bits, wp.static(OUT_SEG))
      want_hit_aovs = out_on(p.out.bits, wp.static(_RICH_HIT_AOVS))
      want_surf_aovs = out_on(p.out.bits, wp.static(_RICH_SURFACE_AOVS))
      is_sub0 = sub == 0
      if not want_rgb and not is_sub0:
        return

      n_aa = p.spp
      spp2 = n_aa * n_aa
      inv_spp2 = 1.0 / wp.float32(spp2)
      centred = (p.trace_flags & wp.static(RICH_CENTRED_FIRST)) != 0
      need_cone = want_rgb or (is_sub0 and want_surf_aovs)

      if is_sub0 and (centred or not want_rgb):
        sd = int(1)
        sx = int(0)
        sy = int(0)
      else:
        sd = n_aa
        sy = _fast_div(sub, p.barrett_m_spp, (p.barrett_s_sub >> wp.uint32(8)) & wp.uint32(0xFF))
        sx = sub - sy * n_aa

      origin, direction, max_dist, depth_axis, spread, width = _rich_camera_ray_and_cone(p, pix, sd, sx, sy, need_cone)
      near_d = float(0.0)
      zfar = float(0.0)
      depth_z = float(1.0)
      if is_sub0 and want_depth:
        near_d = camera.near_ray_dist(depth_axis, pix.lens.znear)
        zfar = pix.lens.zfar
        depth_z = -depth_axis[2]

      if not is_sub0:
        inv_aa = 1.0 / wp.float32(n_aa)
        spread = spread * inv_aa
        width = width * inv_aa

      head_dir = wp.vec3(0.0)
      if (
        need_cone
        and want_rgb
        and (p.geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
        and (p.lit.bits & wp.static(toggles.CLASS_HEADLIGHT)) != 0
      ):
        head_dir = camera.headlight_dir(pix)

      sh_seed, sh_stream = _rich_shadow_seed_stream(p, worldid, cam_adr, pix.px, pix.py, pix.width, sub)

      hit = _rich_trace_closest(p, worldid, origin, direction, max_dist)
      if is_sub0 and (want_depth or want_seg or want_hit_aovs):
        _rich_write_geometry(p, worldid, adr, want_depth, want_seg, near_d, zfar, depth_z, hit, origin, direction)
      if not want_rgb and not (is_sub0 and want_surf_aovs):
        return

      ep = p.env.params
      base = (worldid * p.nray + adr) * 4
      spp_accum_ptr = _rich_aux(p, wp.static(AUX_SPP_ACCUM_PTR))
      spp_accum = wp.array(ptr=spp_accum_ptr, dtype=wp.float32, shape=(p.cams.camera_pos.shape[0] * p.nray * 4,))
      if (p.trace_flags & wp.static(RICH_VISIBLE_LIGHTS)) != 0 and p.lit.nvisible > 0:
        vl_lim = wp.where(hit.instance_id == -1, max_dist, hit.dist)
        s_res = visible_lights.closest(p.lit.lights, p.lit.visible, p.lit.nvisible, worldid, origin, direction, vl_lim)
        if s_res[3] > 0.0:
          vl_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          if is_sub0 and want_surf_aovs:
            _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, vl_rad)
          if want_rgb:
            scaled = vl_rad * inv_spp2
            wp.atomic_add(spp_accum, base + 0, scaled[0])
            wp.atomic_add(spp_accum, base + 1, scaled[1])
            wp.atomic_add(spp_accum, base + 2, scaled[2])
            if out_on(p.out.bits, wp.static(OUT_ALPHA)):
              wp.atomic_add(spp_accum, base + 3, inv_spp2)
          return
      if hit.instance_id == -1:
        if is_sub0 and want_surf_aovs:
          _rich_write_surface_aovs(p.out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
        if want_rgb:
          scaled = bg_fn(p.env, ep, worldid, direction, spread, True) * inv_spp2
          wp.atomic_add(spp_accum, base + 0, scaled[0])
          wp.atomic_add(spp_accum, base + 1, scaled[1])
          wp.atomic_add(spp_accum, base + 2, scaled[2])
        return

      point = origin + direction * hit.dist
      cone = width + spread * hit.dist
      surf, normal = _rich_eval_surface(
        p.geo, p.geo.cut, p.trace_flags, worldid, hit, point, direction, cone, False  # pyrefly: ignore[bad-argument-type]
      )
      world_exp = exposure_at(p.env.exposure, worldid)
      emitted = emission_radiance(surf.emissive, world_exp, ep.relative_emission)
      view = -direction
      nov = wp.max(wp.dot(normal, view), 1.0e-4)
      lobes = lobes_fn(p.env.dfg_lut, surf, nov)
      if (p.trace_flags & wp.static(RICH_COATED)) != 0:
        emitted = surface.coat_emission(lobes, emitted)
      if is_sub0 and want_surf_aovs:
        _rich_write_surface_aovs(
          p.out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, emitted
        )
      if not want_rgb:
        return
      ao_micro = surf.occlusion
      amb_normal = surf.ambient_normal
      outward = surf.outward
      sh_origin = surf.origin
      s_rad = emitted + _rich_direct_lights(
        p,
        worldid,
        lobes,
        point,
        normal,
        sh_origin,
        view,
        nov,
        world_exp,
        head_dir,
        sh_seed,
        sh_stream,
        False,
        0,
        0,
        0,
        cone,
        hit.dist,
        adr,
        False,
        wp.uint32(0),
      )
      (
        ind_rad,
        base_w,
        base_dir,
        base_spread,
        base_open,
        base_weight,
        coat_w,
        coat_dir,
        coat_spread,
        coat_open,
        coat_weight,
        _diff_irrad_s,
      ) = _rich_indirect(
        p.env,
        p.trace_flags,
        worldid,
        lobes,
        ao_micro,
        amb_normal,
        outward,
        point,
        normal,
        view,
        nov,
        spread,
      )
      spp_refl_rad, _spp_rdist = _rich_trace_reflections(
        p,
        worldid,
        sh_origin,
        normal,
        cone,
        world_exp,
        head_dir,
        wp.vec3(1.0),
        base_w,
        base_dir,
        base_spread,
        base_open,
        base_weight,
        coat_w,
        coat_dir,
        coat_spread,
        coat_open,
        coat_weight,
        False,
      )
      s_rad = s_rad + ind_rad + spp_refl_rad
      scaled = s_rad * inv_spp2
      wp.atomic_add(spp_accum, base + 0, scaled[0])
      wp.atomic_add(spp_accum, base + 1, scaled[1])
      wp.atomic_add(spp_accum, base + 2, scaled[2])
      if out_on(p.out.bits, wp.static(OUT_ALPHA)):
        wp.atomic_add(spp_accum, base + 3, inv_spp2)

  # --- Fixed miss and closest-hit programs ---
  @_rich_program(module, "__miss__render")
  def miss(_p: RichLaunchParams):
    """Clears occlusion hit flag on miss."""
    native.optix_payload_type_both()
    native.optix_miss()

  @_rich_program(module, "__closesthit__triangle")
  def closesthit_triangle(p: RichLaunchParams):
    """Triangle closest hit: fast `t`-only early-out on blocker rays, else barycentrics + normal."""
    native.optix_payload_type_camera()
    if native.optix_first_hit_ray():
      native.optix_closesthit_t()
      return
    normal = wp.uint32(0)
    if (p.trace_flags & wp.static(THIN_MESH)) != 0:
      worldid, gi = hits.instance_of(native.optix_payload_world(), native.optix_instance_id())
      box = False
      if (p.trace_flags & wp.static(THIN_BOX)) != 0 and gi < wp.static(rt_trace.FLEX_INSTANCE):
        box = p.geo.instance_type[gi] == int(ShapeType.BOX)
      if not box:
        n = _rich_triangle_normal(p, worldid, gi, native.optix_primitive_index())
        normal = pack_unit(native.optix_object_to_world_normal(n))
    native.optix_closesthit_triangle(normal, native.optix_instance_id())

  @_rich_program(module, "__closesthit__custom")
  def closesthit_custom(_p: RichLaunchParams):
    """Custom-primitive closest hit: forwards intersection attributes."""
    native.optix_payload_type_camera()
    native.optix_closesthit_custom()

  if is_any_glass:

    @_rich_program(module, "__closesthit__shadow_t")
    def closesthit_shadow_t(_p: RichLaunchParams):
      """Opaque blocker distance writer for translucent-aware penumbra rays (`trace_shadow_t`)."""
      native.optix_payload_type_shadow()
      intrinsics.optix_closesthit_shadow_t()

  # --- Any-hit programs (shared visibility + bound-folded alpha cutout & translucent shadows) ---
  @wp.func(inline=True)
  def _rich_anyhit_triangle_hidden(p: RichLaunchParams) -> tuple[bool, int]:
    world = native.optix_payload_world()
    worldid, gi = hits.instance_of(world, native.optix_instance_id())
    if gi >= wp.static(rt_trace.FLEX_INSTANCE):
      return False, gi
    hidden = False
    if (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0 and world >= wp.static(rt_trace.SHARED_RAY):
      if not instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi):
        hidden = True
    if not hidden and (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
      tmax = native.optix_ray_tmax()
      world_dist = tmax / rt_trace.world_scale(p.geo.rt_cell, worldid) if world < wp.static(rt_trace.SHARED_RAY) else tmax
      handled = False
      if (p.trace_flags & wp.static(THIN_WORLD_UV)) != 0:
        point = native.optix_world_ray_origin() + native.optix_world_ray_direction() * tmax
        if world < wp.static(rt_trace.SHARED_RAY):
          point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
        face = native.optix_primitive_index()
        if p.geo.instance_type[gi] == int(ShapeType.BOX):
          normal = rt_trace.cube_face_normal(face // 2)
        else:
          normal = _rich_triangle_normal(p, worldid, gi, face)
        normal = native.optix_object_to_world_normal(normal)
        handled, hidden = cutout.world_cutout(p.geo, worldid, gi, point, normal, world_dist)
      if not handled:
        bary = native.optix_triangle_barycentrics()
        o = native.optix_object_ray_origin()
        d = native.optix_object_ray_direction()
        hidden = cut_triangle(p.geo, worldid, gi, native.optix_primitive_index(), bary, o, d, tmax, world_dist)
    return hidden, gi

  if is_any_glass:

    @wp.func(inline=True)
    def _rich_shadow_attenuate(p: RichLaunchParams, gi: int) -> bool:
      if (p.trace_flags & wp.static(THIN_TRANSLUCENT_SHADOWS)) == 0:
        return False
      t = p.geo.instance_shadow_transmit[gi]
      if wp.max(t[0], wp.max(t[1], t[2])) > 0.0:
        native.optix_shadow_attenuate(gi, t)
        return True
      return False

  @_rich_program(module, "__anyhit__triangle")
  def anyhit_triangle(p: RichLaunchParams):
    native.optix_payload_type_camera()
    hidden, _gi = _rich_anyhit_triangle_hidden(p)
    if hidden:
      native.optix_ignore_intersection()

  if is_any_glass:

    @_rich_program(module, "__anyhit__triangle_shadow")
    def anyhit_triangle_shadow(p: RichLaunchParams):
      native.optix_payload_type_shadow()
      hidden, gi = _rich_anyhit_triangle_hidden(p)
      if hidden:
        native.optix_ignore_intersection()
      elif gi < wp.static(rt_trace.FLEX_INSTANCE) and _rich_shadow_attenuate(p, gi):
        native.optix_ignore_intersection()

  @_rich_program(module, "__closesthit__curve")
  def closesthit_curve(p: RichLaunchParams):
    native.optix_payload_type_camera()
    if native.optix_first_hit_ray():
      native.optix_closesthit_t()
      return
    ci = wp.array(
      ptr=_rich_aux(p, wp.static(AUX_CURVE_INST_PTR)),
      dtype=int,
      shape=(int(_rich_aux(p, wp.static(AUX_CURVE_INST_LEN))),),
    )
    d, n, gi = _rich_curve_hit(p, ci, False)
    native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

  @_rich_program(module, "__closesthit__curve_shared")
  def closesthit_curve_shared(p: RichLaunchParams):
    native.optix_payload_type_camera()
    if native.optix_first_hit_ray():
      native.optix_closesthit_t()
      return
    sci = wp.array(
      ptr=_rich_aux(p, wp.static(AUX_SHARED_CURVE_PTR)),
      dtype=int,
      shape=(int(_rich_aux(p, wp.static(AUX_SHARED_CURVE_LEN))),),
    )
    d, n, gi = _rich_curve_hit(p, sci, True)
    native.optix_set_hit(d, gi, native.optix_primitive_index(), n)

  @wp.func(inline=True)
  def _rich_anyhit_curve_hidden(
    p: RichLaunchParams, indices: wp.array1d[int], is_shared: bool
  ) -> tuple[bool, int]:
    index = native.optix_primitive_index()
    if is_shared:
      worldid = native.optix_payload_world() - wp.static(rt_trace.SHARED_RAY)
      gi = indices[index]
    else:
      worldid, gi = hits.world_instance(index, indices)
    hidden = False
    if is_shared and (p.trace_flags & wp.static(THIN_SHARED_VISIBLE)) != 0:
      if not instance_visible(p.geo.visible_slot, p.geo.instance_visible, worldid, gi):
        hidden = True
    if not hidden and (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
      if cutout.cut_out(p.geo, worldid, gi):
        d, n, _gi = _rich_curve_hit(p, indices, is_shared)
        direction = native.optix_world_ray_direction()
        point = native.optix_world_ray_origin() + direction * d
        if not is_shared:
          point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
        cand = no_hit(d)
        cand.instance_id = gi
        cand.normal = n
        hidden = cut_curve_fn(p.geo, worldid, cand, point, direction)
    return hidden, gi

  @_rich_program(module, "__anyhit__curve")
  def anyhit_curve(p: RichLaunchParams):
    native.optix_payload_type_camera()
    ci = wp.array(
      ptr=_rich_aux(p, wp.static(AUX_CURVE_INST_PTR)),
      dtype=int,
      shape=(int(_rich_aux(p, wp.static(AUX_CURVE_INST_LEN))),),
    )
    hidden, _gi = _rich_anyhit_curve_hidden(p, ci, False)
    if hidden:
      native.optix_ignore_intersection()

  if is_any_glass:

    @_rich_program(module, "__anyhit__curve_shadow")
    def anyhit_curve_shadow(p: RichLaunchParams):
      native.optix_payload_type_shadow()
      ci = wp.array(
        ptr=_rich_aux(p, wp.static(AUX_CURVE_INST_PTR)),
        dtype=int,
        shape=(int(_rich_aux(p, wp.static(AUX_CURVE_INST_LEN))),),
      )
      hidden, gi = _rich_anyhit_curve_hidden(p, ci, False)
      if hidden or _rich_shadow_attenuate(p, gi):
        native.optix_ignore_intersection()

  @_rich_program(module, "__anyhit__curve_shared")
  def anyhit_curve_shared(p: RichLaunchParams):
    native.optix_payload_type_camera()
    sci = wp.array(
      ptr=_rich_aux(p, wp.static(AUX_SHARED_CURVE_PTR)),
      dtype=int,
      shape=(int(_rich_aux(p, wp.static(AUX_SHARED_CURVE_LEN))),),
    )
    hidden, _gi = _rich_anyhit_curve_hidden(p, sci, True)
    if hidden:
      native.optix_ignore_intersection()

  if is_any_glass:

    @_rich_program(module, "__anyhit__curve_shared_shadow")
    def anyhit_curve_shared_shadow(p: RichLaunchParams):
      native.optix_payload_type_shadow()
      sci = wp.array(
        ptr=_rich_aux(p, wp.static(AUX_SHARED_CURVE_PTR)),
        dtype=int,
        shape=(int(_rich_aux(p, wp.static(AUX_SHARED_CURVE_LEN))),),
      )
      hidden, gi = _rich_anyhit_curve_hidden(p, sci, True)
      if hidden or _rich_shadow_attenuate(p, gi):
        native.optix_ignore_intersection()

  # --- Custom-primitive intersection programs (ellipsoid / cylinder, world + shared) ---
  def _define_custom(gtype: int, shared: bool, shadow: bool) -> None:  # noqa: C901 (custom IS + cutout)
    name = intersection_name(gtype, shared=shared, shadow=shadow)
    ell = gtype == int(ShapeType.ELLIPSOID)
    cut_fn = cut_ellipsoid_fn if ell else cut_cylinder_fn

    @_rich_program(module, name)
    def intersect_custom(p: RichLaunchParams):  # noqa: C901 (bound-folded custom IS + cutout)
      if wp.static(shadow):
        native.optix_payload_type_shadow()
      else:
        native.optix_payload_type_camera()
      ptr_slot = wp.static(AUX_SHARED_PRIM_PTR if shared else AUX_PRIM_CODE_PTR)
      cols_slot = wp.static(AUX_SHARED_PRIM_COLS if shared else AUX_PRIM_CODE_COLS)
      cols = wp.max(int(_rich_aux(p, cols_slot)), 1)
      index = native.optix_primitive_index()
      worldid = index // cols
      n_rows = 1 if wp.static(shared) else p.cams.camera_pos.shape[0]
      code = wp.array(ptr=_rich_aux(p, ptr_slot), dtype=int, shape=(n_rows * cols,))[index]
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
      d, n = _rich_prim_hit(p, worldid, gi, pnt, vec, wp.static(ell), wp.static(shared))
      if d < 0.0:
        return
      tested = False
      if (p.trace_flags & wp.static(THIN_ALPHA_CUTOUT)) != 0:
        tested = cutout.cut_out(p.geo, ray_world, gi)
      cull = (int(native.optix_ray_mask()) & wp.static(rt_trace.RAY_MASK_CULL)) != 0
      if cull and (p.trace_flags & wp.static(THIN_TWO_SIDED)) != 0:
        cull = (p.geo.instance_twosided[gi] & wp.static(TWO_SIDED)) == 0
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
          if not wp.static(shared):
            point = rt_trace.from_cell(p.geo.rt_cell, worldid, point)
          cand = no_hit(d)
          cand.instance_id = gi
          cand.normal = n
          if not cut_fn(p.geo, ray_world, cand, point, vec):
            found_d = d
            break
          skip = d + ray_offset(point, offset_floor(p.geo, gi)) * scale
          d, n = _rich_prim_hit(p, worldid, gi, pnt + vec * skip, vec, wp.static(ell), wp.static(shared))
          d = wp.where(d >= 0.0, d + skip, -1.0)
        d = found_d
      else:
        d = culled(vec, cull, d, n)
      if d < 0.0:
        return
      if wp.static(shadow):
        if _rich_shadow_attenuate(p, gi):
          return
      native.optix_report_intersection(d, n, gi)

  custom_shadows = (False, True) if is_any_glass else (False,)
  for gtype in rt_trace.CUSTOM_TYPES:
    for shared in (False, True):
      for shadow in custom_shadows:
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


def build_thin_fast_refl() -> wp.Module:
  """Builds the lazy `raywarp_optix_thin_fast_refl` OptiX module (`__raygen__fast_refl` only)."""
  return build_thin_fast_rich_kind(RICH_KIND_REFL)


def build_thin_fast_bounce() -> wp.Module:
  """Builds lazy `raywarp_optix_thin_fast_bounce` OptiX module (`__raygen__fast_refl_bounce`)."""
  return build_thin_fast_rich_kind(RICH_KIND_BOUNCE)


def build_thin_fast_glass() -> wp.Module:
  """Builds the lazy `raywarp_optix_thin_fast_glass` OptiX module (`__raygen__fast_glass` only)."""
  return build_thin_fast_rich_kind(RICH_KIND_GLASS)


def build_thin_fast_glass_opaque() -> wp.Module:
  """Builds the lazy `raywarp_optix_thin_fast_glass_opaque` OptiX module (K030 Pass 1A)."""
  return build_thin_fast_rich_kind(RICH_KIND_GLASS_OPAQUE)


def build_thin_fast_glass_bounce() -> wp.Module:
  """Builds the lazy `raywarp_optix_thin_fast_glass_bounce` OptiX module
  (`__raygen__fast_glass_bounce`)."""
  return build_thin_fast_rich_kind(RICH_KIND_GLASS_BOUNCE)


def build_thin_fast_spp() -> wp.Module:
  """Builds the lazy `raywarp_optix_thin_fast_spp` OptiX module (`__raygen__fast_spp` only)."""
  return build_thin_fast_rich_kind(RICH_KIND_SPP)


def build_thin_fast_rich(kind: RichKind = RICH_KIND_REFL) -> wp.Module:
  """Builds the split lazy rich companion OptiX module for `kind`."""
  return build_thin_fast_rich_kind(kind)


RICH_BUILDERS: Final[dict[RichKind, Callable[[], wp.Module]]] = {
  RICH_KIND_REFL: build_thin_fast_refl,
  RICH_KIND_BOUNCE: build_thin_fast_bounce,
  RICH_KIND_GLASS: build_thin_fast_glass,
  RICH_KIND_GLASS_OPAQUE: build_thin_fast_glass_opaque,
  RICH_KIND_GLASS_BOUNCE: build_thin_fast_glass_bounce,
  RICH_KIND_SPP: build_thin_fast_spp,
}


@functools.cache
def make_zero_optix_refl_queue() -> wp.Kernel:
  """1-thread CUDA-graph-safe reset for OptiX reflection & K030 glass queues (`count[0..2]=0`)."""

  @wp.kernel(**wf_kernel_options(max_registers=32))
  def zero_optix_refl_queue(count: wp.array1d[int]):
    count[0] = 0
    count[1] = 0
    if count.shape[0] > 2:
      count[2] = 0

  return zero_optix_refl_queue


@functools.cache
def make_resolve_glass_refl() -> wp.Kernel:
  """Compacted Pass 3 resolve kernel for reflective glass pixels: reads `(rad, covered)` from
  `glass_accum` for ONLY the `count[1]` reflective pixels emitted by `__raygen__fast_glass`,
  writes HDR/display, and self-zeroes each consumed `glass_accum` slot."""
  display_fn = make_display(graded=False)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def resolve_glass_refl(
    cams: Cameras,
    env: EnvironmentArrays,
    count: wp.array1d[int],
    resolve_pix: wp.array1d[wp.vec3i],
    glass_accum: wp.array1d[wp.float32],
    res_cap: int,
    nray: int,
    out: OutputArrays,
  ):
    n_res = wp.min(count[1], res_cap)
    idx = wp.tid()
    if idx >= n_res:
      return
    ep = env.params
    ncam = cams.lens.shape[0]
    pid = resolve_pix[idx]
    worldid = pid[0]
    adr = pid[1]
    camid = pid[2]
    base = (worldid * nray + adr) * 4
    rad = wp.vec3(glass_accum[base + 0], glass_accum[base + 1], glass_accum[base + 2])
    cov = glass_accum[base + 3]
    glass_accum[base + 0] = 0.0
    glass_accum[base + 1] = 0.0
    glass_accum[base + 2] = 0.0
    glass_accum[base + 3] = 0.0
    lens_c = cams.lens[camid]
    res_c = cams.camera_res[camid]
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if ep.skip_display != 1:
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        ncam,
        worldid,
        camid,
        lens_c.exposure,
        exposure_at(env.exposure, worldid) * lens_c.exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(out, worldid, adr, lens_c.adr, res_c[0] * res_c[1], shown, display_coverage(out, cov, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, cov, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return resolve_glass_refl


@functools.cache
def make_precompute_rolling_shutter() -> wp.Kernel:
  """Tiny `<5 us` Warp kernel precomputing per-scanline rolling-shutter camera poses
  `(rs_pos, rs_rot)` over `nunit * ncam * max_h` threads (avoids per-pixel SLERP)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def precompute_rolling_shutter(
    cams: Cameras,
    prev_camera: wp.array2d[temporal_state.PrevCamera],
    prev_count: wp.array2d[int],
    nunit: int,
    ncam: int,
    max_h: int,
    rs_pos: wp.array1d[wp.vec3],
    rs_rot: wp.array1d[wp.mat33],
  ):
    idx = wp.tid()
    total = nunit * ncam * max_h
    if idx >= total:
      return
    per_unit = ncam * max_h
    unit = idx // per_unit
    rem = idx - unit * per_unit
    cam = rem // max_h
    y = rem - cam * max_h
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return
    h = cams.camera_res[cam][1]
    if y >= h:
      return
    slot = (worldid * ncam + cam) * max_h + y
    curr_pos = cams.camera_pos[worldid, cam]
    curr_rot = cams.camera_rot[worldid, cam]
    rs = cams.lens[cam].rolling_shutter
    if rs > 0.0 and prev_count.shape[0] > 0 and prev_count[worldid, cam] > 0:
      prev_cam = prev_camera[worldid, cam]
      t = camera.scanline_time(y, h, rs)
      pos, rot = camera.slerp_camera_pose(prev_cam.pos, prev_cam.rot, curr_pos, curr_rot, t)
      rs_pos[slot] = pos
      rs_rot[slot] = rot
    else:
      rs_pos[slot] = curr_pos
      rs_rot[slot] = curr_rot

  return precompute_rolling_shutter


@functools.cache
def make_finalize_spp_accum() -> wp.Kernel:
  """Tiny Warp finalize kernel converting float32 `spp_accum` (written atomically by
  `__raygen__fast_spp`) into `store_hdr` + `display_fn` + `write_display`, and self-zeroing each
  consumed slot so the next frame needs zero memset."""
  display_fn = make_display(graded=False)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def finalize_spp_accum(
    cams: Cameras,
    env: EnvironmentArrays,
    spp_accum: wp.array1d[wp.float32],
    nray: int,
    single_w: int,
    single_h: int,
    ncam: int,
    out: OutputArrays,
  ):
    unit, rayid = wp.tid()
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return
    if single_w > 0:
      npix_c = single_w * single_h
      cam = 0 if ncam <= 1 else rayid // npix_c
      rem = rayid - cam * npix_c
      py = rem // single_w
      px = rem - py * single_w
      pix = camera.pixel_at(cams, out, True, worldid, cam, px, py)
    else:
      pix = camera.setup_pixel(cams, out, True, worldid, rayid)
    if pix.camid == -1 or not pix.want_rgb:
      return
    adr = camera.buffer_index(pix)
    base = (worldid * nray + adr) * 4
    rad = wp.vec3(spp_accum[base + 0], spp_accum[base + 1], spp_accum[base + 2])
    cov = spp_accum[base + 3]
    spp_accum[base + 0] = 0.0
    spp_accum[base + 1] = 0.0
    spp_accum[base + 2] = 0.0
    spp_accum[base + 3] = 0.0
    ep = env.params
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if ep.skip_display != 1:
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        cams.lens.shape[0],
        worldid,
        pix.camid,
        pix.lens.exposure,
        exposure_at(env.exposure, worldid) * pix.lens.exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(
        out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, cov, 1.0)
      )
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, cov, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return finalize_spp_accum


@functools.cache
def make_write_rich_motion() -> wp.Kernel:
  """Tiny Warp motion/history kernel for `thin_fast_rich` TAA frames (reads primary
  `(vis_inst, vis_t)` indexed by `worldid * nray + adr`)."""
  motion_f = dataclasses.replace(WAVEFRONT_FEATURES, motion=True)
  wh_pinhole = temporal_state.make_write_history(motion_f, primary.PINHOLE)
  wh_dist = temporal_state.make_write_history(motion_f, primary.DISTORTION)
  pinhole_ray, _pc = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, _dc = primary.make_camera_rays(primary.DISTORTION)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def write_rich_motion(
    geo: WavefrontGeo,
    cams: Cameras,
    vis_inst: wp.array1d[wp.int32],
    vis_t: wp.array1d[wp.float32],
    rs_pos: wp.array1d[wp.vec3],
    rs_rot: wp.array1d[wp.mat33],
    rs_stride: int,
    rs_ncam: int,
    nray: int,
    single_w: int,
    single_h: int,
    cam_model: int,
    out: OutputArrays,
    tmp: temporal_state.Temporal,
  ):
    unit, rayid = wp.tid()
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return
    if single_w > 0:
      npix_c = single_w * single_h
      cam = 0 if rs_ncam <= 1 else rayid // npix_c
      rem = rayid - cam * npix_c
      py = rem // single_w
      px = rem - py * single_w
      pix = camera.pixel_at(cams, out, True, worldid, cam, px, py)
    else:
      loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
      if loc[0] == -1:
        return
      pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
    adr = camera.buffer_index(pix)
    slot = worldid * nray + adr
    hit = no_hit(vis_t[slot])
    hit.instance_id = vis_inst[slot]
    ray_pix = pix
    if rs_stride > 0 and rs_pos.shape[0] > 0:
      rslot = (worldid * rs_ncam + pix.camid) * rs_stride + pix.py
      ray_pix.pos = rs_pos[rslot]
      ray_pix.rot = rs_rot[rslot]
    if (tmp.flags & wp.static(temporal_state.TEMPORAL_TAA)) != 0 and (pix.lens.wants & wp.static(kernel_structs.WANT_RGB)) != 0:
      ray_pix.jitter = tmp.jitter[worldid]
    if cam_model != 0:
      origin, direction, max_dist, depth_axis = dist_ray(cams, ray_pix, 1, 0, 0)
      if hit.instance_id == -1 and max_dist <= 0.0:
        direction = wp.vec3(0.0)
      wh_dist(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)
    else:
      origin, direction, max_dist, depth_axis = pinhole_ray(cams, ray_pix, 1, 0, 0)
      if hit.instance_id == -1 and max_dist <= 0.0:
        direction = wp.vec3(0.0)
      wh_pinhole(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)

  return write_rich_motion


@functools.cache
def make_filter_soft_shadows() -> wp.Kernel:  # noqa: C901, PLR0915 (edge-only penumbra filter kernel)
  """1-pass edge-only blocker-distance contact-hardening surface-aware penumbra visibility filter.

  Skips ~88-92% of pixels via a fast `uint32` neighborhood homogeneity check; on penumbra edge
  pixels, computes the minimum blocker-distance screen penumbra radius `pen_px` across occluded
  same-surface neighbors (hardening contact shadows where `t_block -> 0`) and filters ONLY the
  RGB visibility ratio `V = sum(w * soft) / sum(w * unsh)` so textures & specular stay sharp.
  """
  from raywarp.core.post.display.helpers import read_hdr as _read_hdr

  @wp.func(inline=True)
  def _unpack_oct12(m: wp.uint32) -> wp.vec3:
    ux = float(m & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
    uy = float((m >> wp.uint32(6)) & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
    return oct_decode(wp.vec2(ux, uy))

  @wp.func(inline=True)
  def _unpack_logz10(m: wp.uint32) -> float:
    return float((m >> wp.uint32(12)) & wp.uint32(1023)) * wp.static(24.0 / 1023.0) - 10.0

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def filter_soft_shadows(  # noqa: C901, PLR0915 (edge-only 12 B/px 8x4 tile penumbra filter kernel)
    cams: Cameras,
    soft_buf: wp.array1d[wp.uint32],
    unsh_buf: wp.array1d[wp.uint32],
    soft_meta: wp.array1d[wp.uint32],
    cam: int,
    cam_adr: int,
    width: int,
    height: int,
    nray: int,
    filter_samples: int,
    out: OutputArrays,
  ):
    uc, ty, tx, lane = wp.tid()
    x = tx * 8 + (lane & 7)
    y = ty * 4 + (lane >> 3)
    if x >= width or y >= height:
      return
    unit = uc
    c = cam
    c_adr = cam_adr
    if cam < 0:
      ncam = -cam
      unit = uc // ncam
      c = uc - unit * ncam
      c_adr = cams.lens[c].adr
    worldid = camera.launch_world(cams, unit)
    if worldid < 0 or (cams.lens[c].wants & wp.static(kernel_structs.WANT_RGB)) == 0:
      return
    i = y * width + x
    adr = c_adr + i
    w_base = worldid * nray + c_adr
    m0 = soft_meta[w_base + i]
    st0 = int((m0 >> wp.uint32(30)) & wp.uint32(3))
    if st0 == 0:
      return

    # Fast edge-only early-out: check 3x3 + 4 radius-2 cardinal neighbors (13 L1 uint32 loads).
    any_lit = st0 == 1 or st0 == 3
    any_dark = st0 == 2 or st0 == 3
    for ky in range(-1, 2):
      ny = wp.clamp(y + ky, 0, height - 1)
      row_off = w_base + ny * width
      for kx in range(-1, 2):
        nx = wp.clamp(x + kx, 0, width - 1)
        stq = int((soft_meta[row_off + nx] >> wp.uint32(30)) & wp.uint32(3))
        if stq == 1 or stq == 3:
          any_lit = True
        if stq == 2 or stq == 3:
          any_dark = True
    if not (any_lit and any_dark):
      # Check 4 radius-2 cardinal taps to catch wide-penumbra tails.
      for tap in range(4):
        txp = wp.clamp(x + wp.where(tap == 0, -2, wp.where(tap == 1, 2, 0)), 0, width - 1)
        typ = wp.clamp(y + wp.where(tap == 2, -2, wp.where(tap == 3, 2, 0)), 0, height - 1)
        stq = int((soft_meta[w_base + typ * width + txp] >> wp.uint32(30)) & wp.uint32(3))
        if stq == 1 or stq == 3:
          any_lit = True
        if stq == 2 or stq == 3:
          any_dark = True
    if not (any_lit and any_dark):
      return

    n0 = _unpack_oct12(m0)
    z0 = _unpack_logz10(m0)
    d0 = wp.exp(z0 * wp.static(0.6931471805599453))

    # Tangent plane-distance basis (`|dot(n0, p_q - p_0)| <= plane_tol`): preserves full filter
    # window across grazing floor/wall planes while cleanly rejecting geometric depth steps.
    lens0 = cams.lens[c]
    cam_rot = cams.camera_rot[worldid, c]
    fovy = cams.camera_fovy[worldid % cams.camera_fovy.shape[0], c]
    intr = cams.camera_intrinsics[worldid % cams.camera_intrinsics.shape[0], c]
    plane = camera.image_plane(lens0)
    win = camera.camera_window(lens0.projection, fovy, lens0.sensorsize, intr, width, height, plane)
    du = (win[1] - win[0]) / float(width)
    dv = (win[3] - win[2]) / float(height)
    dvx = cam_rot @ wp.vec3(du, 0.0, 0.0)
    dvy = cam_rot @ wp.vec3(0.0, dv, 0.0)
    is_persp = lens0.projection == wp.static(int(ProjectionType.PERSPECTIVE))
    if is_persp:
      u0 = win[0] + (float(x) + 0.5) * du
      v0_y = win[2] + (float(y) + 0.5) * dv
      ray_v0 = cam_rot @ wp.vec3(u0, v0_y, -plane)
      ray_len0 = wp.max(wp.length(ray_v0), 1.0e-6)
      r0 = ray_v0 * (1.0 / ray_len0)
      p0_rel = r0 * d0
      pix_w = d0 * wp.max(wp.length(dvx), wp.length(dvy)) / ray_len0
    else:
      ray_v0 = wp.vec3(0.0)
      r0 = cam_rot @ wp.vec3(0.0, 0.0, -1.0)
      p0_rel = r0 * d0
      pix_w = wp.max(wp.length(dvx), wp.length(dvy))
    cos_v0 = wp.max(wp.abs(wp.dot(n0, r0)), 0.15)
    plane_tol_pen = wp.max(0.042 * d0 * cos_v0, 1.8 * pix_w)
    plane_tol = wp.max(0.035 * d0 * cos_v0, 1.5 * pix_w)

    # Contact hardening: 3x3 same-surface window reads ONLY `soft_meta` (0 unsh/soft reads).
    pen_min = float(8.0)
    if st0 >= 2:
      p0_s = float((m0 >> wp.uint32(22)) & wp.uint32(255)) * wp.static(4.0 / 255.0)
      if p0_s > 0.0:
        pen_min = p0_s
    for ky in range(-1, 2):
      ny = wp.clamp(y + ky, 0, height - 1)
      row_off = w_base + ny * width
      for kx in range(-1, 2):
        nx = wp.clamp(x + kx, 0, width - 1)
        mq = soft_meta[row_off + nx]
        stq = int((mq >> wp.uint32(30)) & wp.uint32(3))
        if stq >= 2:
          if wp.dot(n0, _unpack_oct12(mq)) > 0.88:
            dq = wp.exp(_unpack_logz10(mq) * wp.static(0.6931471805599453))
            if is_persp:
              dp = wp.normalize(ray_v0 + dvx * float(nx - x) + dvy * float(ny - y)) * dq - p0_rel
            else:
              dp = r0 * (dq - d0) + dvx * float(nx - x) + dvy * float(ny - y)
            if wp.abs(wp.dot(n0, dp)) <= plane_tol_pen:
              pq = float((mq >> wp.uint32(22)) & wp.uint32(255)) * wp.static(4.0 / 255.0)
              if pq > 0.0 and pq < pen_min:
                pen_min = pq
    if pen_min >= 7.5:
      pen_min = 1.5
    if pen_min < 0.12:
      # Razor-sharp contact shadow right where blocker touches receiver: no spatial blur!
      return

    t_pen = wp.clamp((pen_min - 0.12) / 0.33, 0.0, 1.0)
    blend_pen = t_pen * t_pen * (3.0 - 2.0 * t_pen)
    if filter_samples >= 2:
      t_r2 = wp.clamp((pen_min - 1.15) / 0.35, 0.0, 1.0)
      sigma = wp.clamp(0.48 * pen_min, 0.30, 1.40)
    else:
      t_r2 = wp.clamp((pen_min - 0.90) / 0.35, 0.0, 1.0)
      sigma = wp.clamp(0.8 * pen_min, 0.45, 2.2)
    ring2_w = t_r2 * t_r2 * (3.0 - 2.0 * t_r2)
    rad_px = wp.where(ring2_w > 0.0, 2, 1)
    inv_2sig2 = 0.5 / (sigma * sigma)
    # 1 exp() instead of 25: d2 in {-2..2}^2 only takes values {0, 1, 2, 4, 5, 8}.
    e1 = wp.exp(-inv_2sig2)
    e2 = e1 * e1
    e4 = e2 * e2
    e5 = e4 * e1
    e8 = e4 * e4
    num = wp.vec3(0.0)
    den = float(0.0)
    for ky in range(-rad_px, rad_px + 1):
      ny = wp.clamp(y + ky, 0, height - 1)
      row_off = w_base + ny * width
      for kx in range(-rad_px, rad_px + 1):
        nx = wp.clamp(x + kx, 0, width - 1)
        slot_q = row_off + nx
        mq = soft_meta[slot_q]
        stq = int((mq >> wp.uint32(30)) & wp.uint32(3))
        if stq == 0:
          continue
        if wp.dot(n0, _unpack_oct12(mq)) < 0.90:
          continue
        dq = wp.exp(_unpack_logz10(mq) * wp.static(0.6931471805599453))
        if is_persp:
          dp = wp.normalize(ray_v0 + dvx * float(nx - x) + dvy * float(ny - y)) * dq - p0_rel
        else:
          dp = r0 * (dq - d0) + dvx * float(nx - x) + dvy * float(ny - y)
        if wp.abs(wp.dot(n0, dp)) > plane_tol:
          continue
        d2 = kx * kx + ky * ky
        wt = wp.where(
          d2 == 0,
          1.0,
          wp.where(
            d2 == 1,
            e1,
            wp.where(d2 == 2, e2, wp.where(d2 == 4, e4, wp.where(d2 == 5, e5, e8))),
          ),
        )
        if d2 >= 4:
          wt = wt * ring2_w
        den = den + wt
        if stq == 1:
          num = num + wp.vec3(wt)
        elif stq == 3:
          num = num + _unpack_vis_rgb8(soft_buf[slot_q]) * wt

    v_raw = num * (1.0 / wp.max(den, 1.0e-12))
    v_clamped = wp.vec3(
      wp.clamp(v_raw[0], 0.0, 1.0),
      wp.clamp(v_raw[1], 0.0, 1.0),
      wp.clamp(v_raw[2], 0.0, 1.0),
    )
    v_filt = wp.where(den > 1.0e-12, v_clamped, wp.vec3(1.0))
    unsh0 = _unpack_rgb9e5(unsh_buf[w_base + i])
    if st0 == 1:
      v0 = wp.vec3(1.0)
    elif st0 == 2:
      v0 = wp.vec3(0.0)
    else:
      v0 = _unpack_vis_rgb8(soft_buf[w_base + i])
    hdr0 = _read_hdr(out, worldid, adr)
    hdr1 = wp.max(hdr0 + wp.cw_mul(unsh0, v_filt - v0) * blend_pen, wp.vec3(0.0))
    store_hdr(out, worldid, adr, hdr1)

  return filter_soft_shadows

