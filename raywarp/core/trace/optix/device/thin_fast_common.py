"""Shared inline OptiX helpers for `thin_fast_programs` and `thin_fast_rich_programs`.

Every device function here is `@wp.func(inline=True)` (generic over concrete `Fast*`/`Rich*` struct
carriers via `@device_generic`) so OptiX LLVM specializes and inlines them with `0 B .local` stack
and `0 call.uni` device calls.
"""

from __future__ import annotations

import ctypes
from typing import Final

import warp as wp

from raywarp._base.warp_structs import struct_mirror
from raywarp.core.kernels import ambient
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_MISS_FAR,
  OUT_MISS_INF,
  OUT_SEG,
  OUT_SEG_SEMANTIC,
  put1,
)
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, OptixFields
from raywarp.core.kernels.abi.structs import (
  Cameras,
  EnvFields,
  EnvironmentArrays,
  Lens,
  OutputArrays,
  OutputCore,
  i32s,
  lens_coefficients,
)
from raywarp.core.kernels.abi.tables import batched, batched1d, table_row
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.generic import device_generic
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import probes as gi_probes
from raywarp.core.shade.gi.probes import RenderVolume, render_volume_from
from raywarp.core.shade.lights.bvh import LightExtras
from raywarp.core.shade.lights.ies_table import IesTable
from raywarp.core.shade.lights.punctual import Light, LightHot, Lights
from raywarp.core.shade.reflections.local_probes import LocalProbeTable
from raywarp.core.trace.accel.instances import closer
from raywarp.core.trace.accel.primitives import ray_cylinder, ray_ellipsoid
from raywarp.core.trace.optix.device import hits
from raywarp.core.trace.optix.device import trace as rt_trace

# Common base fields copied from `WavefrontGeo` into `FastOptixGeometry` / `RichOptixGeometry`.
COMMON_GEO_FIELDS: Final[tuple[str, ...]] = (
  "instance_type",
  "instance_mesh",
  "instance_material",
  "instance_size",
  "instance_color",
  "material_base_color",
  "color_rule",
  "rt",
  "bits",
  "bits2",
  "instance_pos",
  "instance_rot",
  "instance_shadow_transmit",
  "instance_twosided",
  "plane_ids",
  "pose_slot",
  "shared_pos",
  "shared_rot",
  "instance_visible",
  "visible_slot",
  "mesh_instance",
  "nmesh",
  "flex_part",
  "flex_uv",
  "flex_normal",
  "ray_floor",
  "rt_handle",
  "rt_cell",
  "rt_grid",
  "rt_shared",
)

# Base material fields copied from `LayeredMaterials` into `FastCoatMaterials` / `RichMaterials`.
COMMON_MATS_FIELDS: Final[tuple[str, ...]] = (
  "mesh_adr",
  "mesh_vert",
  "mesh_normal",
  "mesh_face",
  "material_texture",
  "material_tex_affine",
  "material_tex_variation",
  "material_tex_uniform",
  "texture_taps",
  "bits",
  "material_tex_repeat",
  "material_uv_world",
  "material_emission",
  "mesh_facetexcoord",
  "mesh_facenormal",
  "mesh_texcoord",
  "material_base_metalness",
  "material_specular_roughness",
  "material_reflectance",
  "material_mirror",
  "instance_shading",
  "textures",
  "tex_size",
  "tex_layout",
  "mesh_facecolor",
  "mesh_color",
  "material_uv_mapping",
  "mesh_uv_second",
  "material_layer",
  "material_coat_color",
  "material_coat_ior",
)


def copy_fields(dst: object, src: object, fields: tuple[str, ...]) -> None:
  """Copies listed attribute names from `src` to `dst`."""
  for name in fields:
    setattr(dst, name, getattr(src, name))


# Slim inline OptiX LaunchParams sub-structs (strip structurally unread host/bake/bundle/fog fields
# to shrink `FastLaunchParams` ~-2,000 B and `RichLaunchParams` ~-1,300 B with zero feature loss).


@wp.struct
class InlineToggles:
  """Minimal runtime toggles for `FastParams` / `InlineParams` (`8 B`, `-28 B` vs `Toggles`)."""

  flags: int
  glossy: int


@wp.struct
class FastParams:
  """Slim runtime settings for `FastLaunchParams` (omits fog, reflections, and `spp`)."""

  headlight_color: wp.vec3
  headlight_intensity: float
  ambient: wp.vec3
  inv_texel_angle: float
  background_map: int
  background_scale: float
  tone_mapper: int
  max_layers: int
  skip_display: int
  relative_emission: int
  lighting_flags: int
  rt: InlineToggles


@wp.struct
class InlineParams:
  """Slim runtime settings for `RichLaunchParams` (omits fog height; uses `InlineToggles`)."""

  headlight_color: wp.vec3
  headlight_intensity: float
  ambient: wp.vec3
  inv_texel_angle: float
  background_map: int
  background_scale: float
  tone_mapper: int
  reflection_max_roughness: float
  reflection_fade_roughness: float
  reflection_min_weight: float
  max_layers: int
  spp: int
  skip_display: int
  relative_emission: int
  lighting_flags: int
  rt: InlineToggles


@wp.struct
class InlineCameras:
  """Slim cameras for inline OptiX fast/rich (`-284 B` vs `Cameras`: omits RayBundle fields)."""

  lens: wp.array1d[Lens]
  camera_fovy: wp.array2d[float]
  camera_intrinsics: wp.array2d[wp.vec4]
  camera_distortion: wp.array2d[lens_coefficients]
  camera_pos: wp.array2d[wp.vec3]
  camera_rot: wp.array2d[wp.mat33]
  nrender: int
  nray: int
  nworld: int
  worlds: wp.array1d[int]
  order: wp.array1d[wp.vec2i]
  camera_res: wp.array1d[wp.vec2i]


@wp.struct
class FastLights:
  """Slim punctual-only light struct for `FastLaunchParams` (`72 B`, `-616 B` vs `Lights`)."""

  lights: wp.array2d[Light]
  nlight: wp.int32
  bits: wp.int32
  bits2: wp.int32
  falloff_floor: wp.float32


@wp.struct
class RichLights:
  """Light struct for `RichLaunchParams` (includes `ies` and `extras` for inline IES, LightBVH,
  and hardware any-hit light/shadow linking while keeping `RichLaunchParams <= 6,400 B`)."""

  lights: wp.array2d[Light]
  hot: wp.array2d[LightHot]
  nlight: wp.int32
  grid_origin: wp.vec3
  grid_inv_cell: wp.float32
  grid_dims: wp.vec3i
  grid_start: wp.array[wp.int32]
  grid_lights: wp.array[wp.int32]
  grid_valid: wp.array[wp.int32]
  grid_far: wp.array[wp.vec3]
  ltc_minv: wp.Texture2D
  ltc_mag: wp.Texture2D
  ies: IesTable
  visible: wp.array[wp.vec2i]
  nvisible: wp.int32
  bits: wp.int32
  bits2: wp.int32
  falloff_floor: wp.float32
  extras: wp.array1d[LightExtras]


@wp.struct
class FastEnvironmentArrays:
  """Slim environment struct for `FastLaunchParams` (`-656 B` vs `EnvironmentArrays`: uses
  `RenderVolume` + `FastParams`, omits `fog_color`, `fog_range`, `look`, `local_probes`)."""

  exposure: wp.array1d[float]
  ambient_radiance: wp.array1d[wp.vec3]
  background: wp.vec3
  dfg_lut: wp.Texture2D
  env_radiance: wp.array1d[wp.Texture2D]
  env_prefiltered: wp.array1d[wp.Texture3D]
  env_sh: wp.array2d[wp.vec3]
  env_scale: wp.array1d[float]
  env_id: wp.array1d[int]
  env_intensity: wp.array1d[float]
  env_yaw: wp.array1d[float]
  env_sun: wp.array1d[wp.vec4]
  env_sun_radiance: wp.array1d[wp.vec3]
  view_exposure: wp.array1d[float]
  gi: RenderVolume
  params: FastParams
  bits: int
  bits2: int


@wp.struct
class RichEnvironmentArrays:
  """Slim environment struct for `RichLaunchParams` (`-580 B` vs `EnvironmentArrays`: uses
  `RenderVolume` + `InlineParams`, omits `fog_color`, `fog_range`, `look`)."""

  exposure: wp.array1d[float]
  ambient_radiance: wp.array1d[wp.vec3]
  background: wp.vec3
  dfg_lut: wp.Texture2D
  env_radiance: wp.array1d[wp.Texture2D]
  env_prefiltered: wp.array1d[wp.Texture3D]
  env_sh: wp.array2d[wp.vec3]
  env_scale: wp.array1d[float]
  env_id: wp.array1d[int]
  env_intensity: wp.array1d[float]
  env_yaw: wp.array1d[float]
  env_sun: wp.array1d[wp.vec4]
  env_sun_radiance: wp.array1d[wp.vec3]
  view_exposure: wp.array1d[float]
  gi: RenderVolume
  local_probes: wp.array1d[LocalProbeTable]
  params: InlineParams
  bits: int
  bits2: int


@wp.struct
class FastOutputTable:
  """Slim output table for `FastLaunchParams` (`-304 B`: color, depth, seg, HDR, luminance)."""

  wants: int
  segment_id: wp.array2d[int]
  flex_segment: int
  rgb: wp.uint64
  rgb_hwc: wp.uint64
  chw8: wp.uint64
  chw16: wp.uint64
  depth: wp.uint64
  depth16: wp.uint64
  seg: wp.uint64
  hdr: wp.uint64
  hdr16: wp.uint64
  luminance: wp.uint64
  luminance16: wp.uint64


@wp.struct
class FastOutputArrays:
  """Slim output wrapper for `FastLaunchParams`."""

  table: FastOutputTable
  rows: int
  row: int
  bits: int
  half: int


@wp.struct
class RichOutputTable:
  """Slim output table for `RichLaunchParams` (`-116 B` vs `OutputTable`: omits `world_skip`,
  `shadow_light`, `direct`/`16`, `indirect`/`16`, `shadow`/`16`, `flow_status`)."""

  wants: int
  segment_id: wp.array2d[int]
  flex_segment: int
  semantic_id: wp.array2d[int]
  semantic_flex: int
  rgb: wp.uint64
  rgb_hwc: wp.uint64
  chw8: wp.uint64
  chw16: wp.uint64
  depth: wp.uint64
  depth16: wp.uint64
  seg: wp.uint64
  semantic: wp.uint64
  hdr: wp.uint64
  hdr16: wp.uint64
  albedo: wp.uint64
  albedo16: wp.uint64
  normal: wp.uint64
  normal16: wp.uint64
  position: wp.uint64
  position16: wp.uint64
  uv: wp.uint64
  uv16: wp.uint64
  material: wp.uint64
  roughness: wp.uint64
  roughness16: wp.uint64
  metallic: wp.uint64
  metallic16: wp.uint64
  emission: wp.uint64
  emission16: wp.uint64
  luminance: wp.uint64
  luminance16: wp.uint64


@wp.struct
class RichOutputArrays:
  """Slim output wrapper for `RichLaunchParams`."""

  table: RichOutputTable
  rows: int
  row: int
  bits: int
  half: int


_INLINE_CAM_FIELDS: Final[tuple[str, ...]] = (
  "lens",
  "camera_fovy",
  "camera_intrinsics",
  "camera_distortion",
  "camera_pos",
  "camera_rot",
  "nrender",
  "nray",
  "nworld",
  "worlds",
  "order",
  "camera_res",
)
_FAST_LIGHT_FIELDS: Final[tuple[str, ...]] = ("lights", "nlight", "bits", "bits2", "falloff_floor")
_RICH_LIGHT_FIELDS: Final[tuple[str, ...]] = (
  *_FAST_LIGHT_FIELDS,
  "hot",
  "grid_origin",
  "grid_inv_cell",
  "grid_dims",
  "grid_start",
  "grid_lights",
  "grid_valid",
  "grid_far",
  "ltc_minv",
  "ltc_mag",
  "ies",
  "visible",
  "nvisible",
  "extras",
)
_ENV_CORE_FIELDS: Final[tuple[str, ...]] = (
  "exposure",
  "ambient_radiance",
  "background",
  "dfg_lut",
  "env_radiance",
  "env_prefiltered",
  "env_sh",
  "env_scale",
  "env_id",
  "env_intensity",
  "env_yaw",
  "env_sun",
  "env_sun_radiance",
  "view_exposure",
  "bits",
  "bits2",
)
_FAST_PARAMS_FIELDS: Final[tuple[str, ...]] = (
  "headlight_color",
  "headlight_intensity",
  "ambient",
  "inv_texel_angle",
  "background_map",
  "background_scale",
  "tone_mapper",
  "max_layers",
  "skip_display",
  "relative_emission",
  "lighting_flags",
)
_RICH_PARAMS_FIELDS: Final[tuple[str, ...]] = (
  *_FAST_PARAMS_FIELDS,
  "reflection_max_roughness",
  "reflection_fade_roughness",
  "reflection_min_weight",
  "spp",
)
_FAST_OUT_TABLE_FIELDS: Final[tuple[str, ...]] = (
  "wants",
  "segment_id",
  "flex_segment",
  "rgb",
  "rgb_hwc",
  "chw8",
  "chw16",
  "depth",
  "depth16",
  "seg",
  "hdr",
  "hdr16",
  "luminance",
  "luminance16",
)
_RICH_OUT_TABLE_FIELDS: Final[tuple[str, ...]] = (
  *_FAST_OUT_TABLE_FIELDS,
  "semantic_id",
  "semantic_flex",
  "semantic",
  "albedo",
  "albedo16",
  "normal",
  "normal16",
  "position",
  "position16",
  "uv",
  "uv16",
  "material",
  "roughness",
  "roughness16",
  "metallic",
  "metallic16",
  "emission",
  "emission16",
)


def inline_cameras_from(cams: Cameras) -> InlineCameras:
  """Copies the non-bundle fields of `Cameras` into `InlineCameras`."""
  ic = InlineCameras()
  copy_fields(ic, cams, _INLINE_CAM_FIELDS)
  return ic


def fast_lights_from(lit: Lights) -> FastLights:
  """Copies the punctual-only fields of `Lights` into `FastLights`."""
  fl = FastLights()
  copy_fields(fl, lit, _FAST_LIGHT_FIELDS)
  return fl


def rich_lights_from(lit: Lights) -> RichLights:
  """Copies the rich lighting fields of `Lights` (including `ies` & `extras`) into `RichLights`."""
  rl = RichLights()
  copy_fields(rl, lit, _RICH_LIGHT_FIELDS)
  return rl


def fast_env_from(env: EnvironmentArrays) -> FastEnvironmentArrays:
  """Copies the fast-path environment fields into `FastEnvironmentArrays`."""
  fe = FastEnvironmentArrays()
  copy_fields(fe, env, _ENV_CORE_FIELDS)
  fe.gi = render_volume_from(env.gi)
  fp = FastParams()
  copy_fields(fp, env.params, _FAST_PARAMS_FIELDS)
  rt = InlineToggles()
  rt.flags = env.params.rt.flags
  rt.glossy = env.params.rt.glossy
  fp.rt = rt
  fe.params = fp
  return fe


def rich_env_from(env: EnvironmentArrays) -> RichEnvironmentArrays:
  """Copies the rich-path environment fields into `RichEnvironmentArrays`."""
  re_ = RichEnvironmentArrays()
  copy_fields(re_, env, _ENV_CORE_FIELDS)
  re_.gi = render_volume_from(env.gi)
  re_.local_probes = env.local_probes
  ip = InlineParams()
  copy_fields(ip, env.params, _RICH_PARAMS_FIELDS)
  rt = InlineToggles()
  rt.flags = env.params.rt.flags
  rt.glossy = env.params.rt.glossy
  ip.rt = rt
  re_.params = ip
  return re_


def fast_out_from(out: OutputArrays) -> FastOutputArrays:
  """Copies the fast-path output descriptors into `FastOutputArrays`."""
  fo = FastOutputArrays()
  ft = FastOutputTable()
  copy_fields(ft, out.table, _FAST_OUT_TABLE_FIELDS)
  fo.table = ft
  fo.rows = out.rows
  fo.row = out.row
  fo.bits = out.bits
  fo.half = out.half
  return fo


def rich_out_from(out: OutputArrays) -> RichOutputArrays:
  """Copies the rich-path output descriptors into `RichOutputArrays`."""
  ro = RichOutputArrays()
  rt = RichOutputTable()
  copy_fields(rt, out.table, _RICH_OUT_TABLE_FIELDS)
  ro.table = rt
  ro.rows = out.rows
  ro.row = out.row
  ro.bits = out.bits
  ro.half = out.half
  return ro


def barrett_params(divisor: int) -> tuple[int, int]:
  """Unsigned 32-bit reciprocal `(m, s)` for exact zero-`idiv` floor division `x // divisor`
  over all `0 <= x < 2^31` and `1 <= divisor < 2^31`.

  When `divisor` is a power of two, returns `(0, log2(divisor))` so device code executes a single
  bit shift `x >> s`; otherwise returns `(ceil(2^(32 + k - 1) / divisor), 32 + k - 1)` where
  `k = divisor.bit_length()`, guaranteeing `m < 2^32` and zero rounding error for all `x < 2^31`.
  """
  if divisor <= 0:
    raise ValueError(f"divisor must be positive, got {divisor}")
  if (divisor & (divisor - 1)) == 0:
    return 0, divisor.bit_length() - 1
  shift = 32 + divisor.bit_length() - 1
  magic = ((1 << shift) + divisor - 1) // divisor
  return magic, shift


def bound_layout_of(struct_instance: object, fields: tuple[tuple[str, ...], ...]) -> tuple[tuple[int, int], ...]:
  """Computes sorted `(byte_offset, byte_size)` pairs for `fields` in a Warp struct instance."""
  mirror = struct_mirror(struct_instance)
  root_cls = type(mirror)
  layout: list[tuple[int, int]] = []
  for path in fields:
    cls: type[ctypes.Structure] = root_cls
    off = 0
    ftype: type[ctypes._CData] = root_cls
    for part in path:
      fld = getattr(cls, part)
      off += int(fld.offset)
      ftype = next(f[1] for f in cls._fields_ if f[0] == part)
      if issubclass(ftype, ctypes.Structure):
        cls = ftype
    layout.append((off, ctypes.sizeof(ftype)))
  layout.sort()
  return tuple(layout)


def optix_device_source_digest(scope: str = "fast") -> str:
  """Cached AST-normalized digest of Raywarp device sources scoped to OptiX program `scope`
  (`"thin"`, `"fast"`, `"rich"`, or `"all"`), so comment edits and unrelated post/host edits never
  invalidate cached OptiX PTX."""
  from raywarp.core.build.kernel_cache import kernel_code  # noqa: PLC0415

  return kernel_code.program_digest(scope)  # pyrefly: ignore[bad-argument-type]


@wp.func(inline=True)
def fast_div(x: int, m: wp.uint32, s: wp.uint32) -> int:
  """Zero-`idiv` unsigned floor division `x // d` using precomputed `barrett_params(d)`."""
  if m == wp.uint32(0):
    return int(wp.uint32(x) >> s)
  return int((wp.uint64(wp.uint32(x)) * wp.uint64(m)) >> wp.uint64(s))


@wp.func(inline=True)
def coat_row(ncolumn: int, mat_id: int) -> int:
  """Clamps `mat_id` into clearcoat table columns `[0, ncolumn)`."""
  if mat_id < ncolumn:
    return mat_id
  return 0


@wp.func(inline=True)
@device_generic
def optix_pose[G: OptixFields](geo: G, worldid: int, gi: int) -> tuple[wp.vec3, wp.mat33]:
  """Pose `(pos, rot)` of instance `gi` directly from `__constant__` `geo`."""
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
def merge_hit(best: Hit, candidate: Hit) -> Hit:
  """Merges `candidate` into `best` with `closer`'s tie window."""
  if best.instance_id == -1:
    return candidate
  closer(best, candidate)
  return best


@wp.func(inline=True)
@device_generic
def curve_hit[G: OptixFields](
  geo: G,
  indices: wp.array1d[int],
  is_shared: bool,
  prim_index: int,
  ray_org: wp.vec3,
  ray_dir: wp.vec3,
  ray_tmax: float,
) -> tuple[float, wp.vec3, int]:
  """Exact sphere/capsule linear-curve hit directly from `__constant__` `geo`."""
  if is_shared:
    gi = indices[prim_index]
    pos, rot = optix_pose(geo, 0, gi)
    size = batched(geo.instance_size, 0, gi)
  else:
    worldid, gi = hits.world_instance(prim_index, indices)
    p0, rot = optix_pose(geo, worldid, gi)
    pos = rt_trace.to_cell(geo.rt_cell, worldid, p0)
    size = batched(geo.instance_size, worldid, gi) * rt_trace.world_scale(geo.rt_cell, worldid)
  d, n = hits._curve_hit_at(geo, gi, pos, rot, size, ray_org, ray_dir, ray_tmax)
  return d, n, gi


@wp.func(inline=True)
@device_generic
def prim_hit[G: OptixFields](
  geo: G,
  worldid: int,
  gi: int,
  pnt: wp.vec3,
  vec: wp.vec3,
  is_ellipsoid: bool,
  is_shared: bool,
) -> tuple[float, wp.vec3]:
  """Exact ellipsoid/cylinder custom-primitive hit directly from `__constant__` `geo`."""
  pos, rot = optix_pose(geo, worldid, gi)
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


@wp.func(inline=True)
@device_generic
def gi_bounce[E: EnvFields](
  env: E,
  worldid: int,
  normal: wp.vec3,
  probes: wp.vec4,
) -> wp.vec3:
  """Indirect GI bounce radiance with directional sky separated (`ambient.gi_bounce_radiance`)."""
  return ambient.gi_bounce_radiance(env, worldid, normal, probes)


@wp.func(inline=True)
@device_generic
def diffuse_ambient[E: EnvFields](
  env: E,
  rt_flags: int,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
  outward: wp.vec3,
  ao: float,
  fast_gi: bool,
) -> tuple[wp.vec3, wp.vec3, wp.vec4, float, wp.vec3]:
  """Shared Ambient Cube GI (full SVOPP when `fast_gi=False`, 3-fetch HW-trilinear when
  `fast_gi=True`) + DR relight + SH9 IBL + fill + sky fraction seen + `q_gi`."""
  fill = batched1d(env.ambient_radiance, worldid)
  shown = ambient.display_exposure(env, worldid)
  user = env.params.ambient * wp.where(shown > 0.0, ao / shown, 0.0)
  probes = wp.vec4(0.0)
  q_gi = wp.vec3(0.0)
  env_on = (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (rt_flags & wp.static(toggles.ENV_LIT)) != 0
  if (env.bits & wp.static(toggles.SETTING_GI)) != 0 and (rt_flags & wp.static(toggles.GI)) != 0:
    vol = env.gi
    group = vol.world_group[table_row(worldid, vol.world_group.shape[0])]
    if fast_gi:
      g, q_gi = gi_cube.ambient_fast(vol.cube, group, point, normal, outward)
    else:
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
@device_generic
def write_geometry_core[O: OutputCore](
  out: O,
  trace_flags: int,
  flex_flag: int,
  worldid: int,
  adr: int,
  want_depth: bool,
  want_seg: bool,
  near_d: float,
  zfar: float,
  depth_z: float,
  hit: Hit,
):
  """Writes depth and segmentation from unpacked scalars so `camera.Pixel` dies before trace."""
  if want_seg and out_on(out.bits, wp.static(OUT_SEG)):
    semantic = out_on(out.bits, wp.static(OUT_SEG_SEMANTIC))
    seg = wp.where(semantic, 0, -1)
    if (trace_flags & flex_flag) != 0 and hit.instance_id == wp.static(FLEX_HIT):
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
