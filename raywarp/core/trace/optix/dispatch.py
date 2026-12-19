"""Inline fast-path tier dispatch, scene-capability derivation, and Wavefront struct builders.

Extracted from `wavefront.py` so dispatch gates (`inline_fast_tier`, `can_use_inline_fast`,
`can_use_sw_inline_fast`, `_rich_cam_model_id`) and Wavefront struct/chunk builders live in a
focused, acyclic module shared by both `wavefront.py` and `gi_rays.py`.
"""

from __future__ import annotations

import functools
import weakref
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

import numpy as np
import warp as wp

from raywarp.core.build.variants import tiers
from raywarp.core.kernels import wf_secondary
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_DIRECT,
  OUT_FIRST,
  OUT_FLOW_STATUS,
  OUT_INDIRECT,
  OUT_SEG,
  OUT_SHADOW,
)
from raywarp.core.kernels.abi.rays import FlexPart
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.wf_common import (
  CAM_BUNDLE,
  CAM_DISTORTION,
  CAM_PINHOLE,
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_BOX,
  THIN_CENTRED_FIRST,
  THIN_CULL,
  THIN_LEAVE_GLASS,
  THIN_MESH,
  THIN_PLANES,
  THIN_SHARED,
  THIN_SHARED_VISIBLE,
  THIN_TINTED_SHADOWS,
  THIN_TRANSLUCENT_SHADOWS,
  THIN_TWO_SIDED,
  THIN_WORLD,
  THIN_WORLD_OPTICS,
  THIN_WORLD_UV,
  WAVEFRONT_FEATURES,
  ClosestBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
)
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.temporal.state import PrevCamera
from raywarp.core.shade.environment import ibl
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayerConstants, LayeredMaterials, Materials
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.optix.thin_fast_software import OUT_RICH_AOVS, SW_FAST_MAX_LIGHTS, sw_fast_mode
from raywarp.core.trace.optix.thin_software import _SW_FAST_EXOTIC_MESH_TYPES
from raywarp.core.trace.rays import primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix import accel
  from raywarp.core.trace.optix.device.thin_programs import SceneFlags

# Outputs excluded from both inline fast & lazy rich paths (split lighting stays in Wavefront).
_INLINE_SPLIT_AOV_BITS: Final = OUT_DIRECT | OUT_INDIRECT | OUT_SHADOW
# Extra first-hit / surface AOVs handled by lazy `thin_fast_rich` (never compiled into core `fast`).
_RICH_EXTRA_AOV_BITS: Final = (OUT_FIRST | OUT_FLOW_STATUS) & ~_INLINE_SPLIT_AOV_BITS

# Live/per-world material fields that can make an otherwise rough surface reflective.
_REFLECTIVE_FIELDS: Final = frozenset(
  {
    "material.specular_roughness",
    "material.mirror",
    "material.coat_weight",
    "material.coat_roughness",
    "instance.material",
  }
)


def inline_fast_tier(  # noqa: C901 (single canonical 2-module dispatch gate)
  ctx: FrameContext,
  *,
  out_bits: int,
  has_reflective: bool = False,
  max_rays_per_caster: int = 1,
  has_optix_tracer: bool = True,
) -> Literal["none", "fast", "rich"]:
  """Classifies `ctx` into the 2-module OptiX inline fast path:
  - `"fast"`: core 1-SPP opaque pinhole PBR or geometry-only depth/seg (`raywarp_optix_thin_fast`)
  - `"rich"`: lazy companion (`raywarp_optix_thin_fast_rich`) for `BALANCED` reflections,
    `QUALITY` glass/translucent layers, thread-per-sample `aa.spp > 1`, `DISTORTION`/fisheye
    cameras, extra AOVs (`normal`/`albedo`/`position`/`uv`/`roughness`/`metallic`/`emission`/
    `semantic`/`material`), or 1-SPP TAA/motion
  - `"none"`: seamless Wavefront fallback (volumetric fog, area/IES/linked/visible lights,
    `nlight > 16`, VNDF/local-probe reflections, SVGF/RTAO/SSS, alpha-cutout, deformables, etc.).
  """
  if not has_optix_tracer:
    return "none"
  eff = ctx.effective
  s = ctx.settings
  if ctx.camera_model == primary.BUNDLE:
    return "none"
  has_flex = ctx.scene.deformables.count > 0
  if has_flex and any(int(d) == 1 for d in ctx.scene.deformables.dim):
    return "none"
  has_ray_rs = s.sensor.ray_rolling_shutter and s.sensor.rolling_shutter > 0.0
  has_dof_ray = s.post.dof_mode == "ray" and s.post.dof_aperture > 0.0
  if eff.world_optics or eff.counters:
    return "none"
  if (out_bits & _INLINE_SPLIT_AOV_BITS) != 0:
    return "none"

  is_dist = ctx.camera_model == primary.DISTORTION
  has_extra_aovs = (out_bits & _RICH_EXTRA_AOV_BITS) != 0
  has_motion = ctx.history is not None or eff.motion
  has_cutout = eff.alpha_cutout or eff.opacity_map

  # Geometry-only renders (e.g. Outputs.of("depth") / Outputs.of("depth", "seg")):
  if not eff.any_rgb:
    if has_motion or s.aa.spp != 1:
      return "none"
    if is_dist or has_extra_aovs or has_cutout or has_ray_rs or has_dof_ray:
      return "rich"
    return "fast"

  if eff.unlit:
    return "none"
  if s.aa.spp < 1 or (s.aa.spp > 1 and s.aa.fxaa_enabled()):
    return "none"
  if s.post.sss_strength > 0.0 or s.rtao_enabled():
    return "none"
  has_svgf = s.svgf_enabled()
  if has_svgf and (has_dof_ray or not has_motion):
    return "none"
  if has_motion and s.aa.spp > 1:
    return "none"
  if s.gi.basis:
    return "none"
  if s.reflections.enabled:
    if (
      s.reflections.mode != "dominant"
      or s.reflections.shadows not in ("off", "sun")
      or eff.reflection_shadows > 1
      or eff.glossy > 1
    ):
      return "none"
  has_light_grid = eff.culling
  if ctx.scene.nlight > thin_fast_programs.MAX_FAST_LIGHTS and not has_light_grid:
    return "none"
  if (
    eff.light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
    or eff.hit_light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
  ) and (has_light_grid or ctx.scene.nlight > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX):
    return "none"

  if (
    eff.glossy > 1
    or eff.reflection_shadows > 1
    or eff.fog
    or eff.fuzz
    or eff.specular_anisotropy
    or eff.coat_normal
    or eff.coat_normal_map
    or eff.detail_normal
    or eff.layered_maps
    or eff.diffuse_roughness_map
    or eff.specular_curve
    or eff.unlit_emission
    or (eff.area_lights and s.shadows.area_rays > 0)
    or eff.ies
    or eff.textured_lights
    or eff.light_linking
    or ctx.tables.linking_active
    or ctx.light_bvh is not None
    or (eff.shadows and eff.budget > 0)
    or eff.shadow_samples > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES
    or max_rays_per_caster > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES
    or ctx.tables.surface_ext is not None
  ):
    return "none"

  has_full_glass = (
    eff.transmissive
    or eff.refraction
    or eff.glass_shapes
    or eff.translucent_shadows
    or eff.tinted_shadows
    or eff.world_optics
  )
  has_glass = has_full_glass or eff.transparency
  # Multi-SPP + translucent/glass layers stays in Wavefront so `__raygen__fast_spp` stays 0-spill.
  if s.aa.spp > 1 and has_glass:
    return "none"

  has_soft_shadows = eff.shadows and (eff.shadow_samples > 1 or max_rays_per_caster > 1 or s.soft_shadow_filter())
  need_refl = (
    (eff.glossy > 0 and has_reflective)
    or ctx.local_probes is not None
    or (ctx.params.lighting_flags & kernel_structs.FLAG_LOCAL_PROBES) != 0
  )
  need_rich_lighting = (
    eff.area_lights
    or (eff.visible_lights and s.lighting.visible_lights)
    or eff.specular_weight
    or eff.diffuse_roughness
    or has_light_grid
    or (0 < eff.light_cap < ctx.scene.nlight)
    or eff.light_panels
    or (eff.textures and eff.anisotropy > 1)
    or eff.flex_materials
    or has_cutout
    or has_soft_shadows
  )
  # Simple non-refractive alpha-blended geoms (`eff.transparency` without refraction/transmission/
  # opacity_map/translucent shadows) stay in `"fast"` via bound-folded `FAST_ALPHA_BLEND` so a
  # single translucent debug marker (e.g. Franka `mocap_target`) never kicks 100% of opaque pixels
  # into `__raygen__fast_glass`.
  if (
    s.aa.spp > 1
    or has_full_glass
    or need_refl
    or need_rich_lighting
    or is_dist
    or has_extra_aovs
    or has_motion
    or has_dof_ray
    or has_ray_rs
  ):
    return "rich"
  return "fast"


def can_use_inline_fast(
  ctx: FrameContext,
  *,
  out_bits: int,
  has_reflective: bool = False,
  max_rays_per_caster: int = 1,
  has_optix_tracer: bool = True,
) -> bool:
  """Whether `ctx` qualifies for either the core (`"fast"`) or lazy companion (`"rich"`)
  OptiX inline fast path (`inline_fast_tier(...) != "none"`)."""
  return (
    inline_fast_tier(
      ctx,
      out_bits=out_bits,
      has_reflective=has_reflective,
      max_rays_per_caster=max_rays_per_caster,
      has_optix_tracer=has_optix_tracer,
    )
    != "none"
  )


def _camera_model_id(model: primary.CameraModel) -> int:
  """Runtime camera model enum for `WavefrontChunk.cam_model`."""
  if model == primary.DISTORTION:
    return CAM_DISTORTION
  if model == primary.BUNDLE:
    return CAM_BUNDLE
  return CAM_PINHOLE


def _rich_cam_model_id(ctx: FrameContext) -> int:
  """Bound-folded single-projection camera model id for `thin_fast_rich` so OptiX LLVM compiles
  ONLY the active lens model (`OPENCV`, `FISHEYE`, `FTHETA`, or `DOUBLE_SPHERE`)."""
  if ctx.camera_model != primary.DISTORTION:
    return CAM_PINHOLE
  projs = {s.projection for s in ctx.cameras.specs}
  if projs == {"fisheye"}:
    return thin_fast_rich_programs.RICH_CAM_FISHEYE
  if projs == {"ftheta"}:
    return thin_fast_rich_programs.RICH_CAM_FTHETA
  if projs == {"double_sphere"}:
    return thin_fast_rich_programs.RICH_CAM_DOUBLE_SPHERE
  if projs <= {"perspective", "orthographic"}:
    return thin_fast_rich_programs.RICH_CAM_OPENCV
  return CAM_DISTORTION


def _alloc_vis(n: int, device: wp.Device) -> VisBuffer:
  """Allocates a packed 16 B/slot (`vec4ui`, 128-bit coalesced) `VisBuffer` of `n` slots."""
  v = VisBuffer()
  v.data = wp.zeros(n, dtype=wp.vec4ui, device=device)
  return v


def _alloc_closest_batch(cap: int, device: wp.Device, *, count: wp.array1d[wp.int32] | None = None) -> ClosestBatch:
  """Allocates a fixed-capacity `ClosestBatch` and its paired output `VisBuffer`."""
  cb = ClosestBatch()
  cb.ray0 = wp.zeros(cap, dtype=wp.vec4, device=device)
  cb.direction = wp.zeros(cap, dtype=wp.vec3, device=device)
  cb.meta = wp.zeros(cap, dtype=wp.vec2i, device=device)
  cb.count = count if count is not None else wp.zeros(1, dtype=wp.int32, device=device)
  cb.capacity = cap
  cb.vis = _alloc_vis(cap, device)
  return cb


def _alloc_linked_shadow_state(cap: int, device: wp.Device) -> wf_secondary.LinkedShadowState:
  """Allocates a fixed-capacity `LinkedShadowState` SoA for 64-bit `shadowLink` walks."""
  st = wf_secondary.LinkedShadowState()
  st.origin = wp.zeros(cap, dtype=wp.vec3, device=device)
  st.direction = wp.zeros(cap, dtype=wp.vec3, device=device)
  st.remaining = wp.zeros(cap, dtype=wp.float32, device=device)
  st.vis = wp.zeros(cap, dtype=wp.vec3, device=device)
  st.active = wp.zeros(cap, dtype=wp.int32, device=device)
  st.last_inst = wp.zeros(cap, dtype=wp.vec2i, device=device)
  return st


@functools.cache
def _dummy_layers(device_str: str) -> tuple[wp.array1d[LayerConstants], wp.array1d[wp.uint32], wp.Texture2D]:
  """Cached minimal placeholder tables for `LayeredMaterials` on scenes without layers."""
  dev = wp.get_device(device_str)
  return (
    wp.zeros(1, dtype=LayerConstants, device=dev),
    wp.zeros(1, dtype=wp.uint32, device=dev),
    ibl.cloth_texture(dev),
  )


@functools.cache
def _dummy_flex_part(device_str: str) -> wp.array1d[FlexPart]:
  """Cached 1-element dummy `FlexPart` array for scenes without deformables."""
  return wp.zeros(1, dtype=FlexPart, device=wp.get_device(device_str))


@functools.cache
def _dummy_flex_normal(device_str: str) -> wp.array1d[wp.uint32]:
  """Cached 1-element dummy packed normal array for scenes without deformables."""
  return wp.zeros(1, dtype=wp.uint32, device=wp.get_device(device_str))


@functools.cache
def _dummy_vec3(device_str: str) -> wp.array1d[wp.vec3]:
  return wp.zeros(1, dtype=wp.vec3, device=wp.get_device(device_str))


@functools.cache
def _dummy_int(device_str: str) -> wp.array1d[int]:
  return wp.empty(0, dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_int2d(device_str: str) -> wp.array2d[int]:
  return wp.empty((0, 0), dtype=int, device=wp.get_device(device_str))


@functools.cache
def _dummy_prev_camera(device_str: str) -> wp.array2d[PrevCamera]:
  return wp.empty((0, 0), dtype=PrevCamera, device=wp.get_device(device_str))


@functools.cache
def _dummy_vec2(device_str: str) -> wp.array1d[wp.vec2]:
  return wp.empty(0, dtype=wp.vec2, device=wp.get_device(device_str))


@functools.cache
def _dummy_vec3_2d(device_str: str) -> wp.array2d[wp.vec3]:
  return wp.empty((0, 0), dtype=wp.vec3, device=wp.get_device(device_str))


@functools.cache
def _dummy_vec3h_2d(device_str: str) -> wp.array2d[wp.vec3h]:
  return wp.empty((0, 0), dtype=wp.vec3h, device=wp.get_device(device_str))


@functools.cache
def _dummy_f32_1d(device_str: str) -> wp.array1d[wp.float32]:
  return wp.zeros(1, dtype=wp.float32, device=wp.get_device(device_str))


@functools.cache
def _dummy_i32_1d(device_str: str) -> wp.array1d[wp.int32]:
  return wp.zeros(1, dtype=wp.int32, device=wp.get_device(device_str))


@functools.cache
def _dummy_u8_2d(device_str: str) -> wp.array2d[wp.uint8]:
  return wp.empty((0, 0), dtype=wp.uint8, device=wp.get_device(device_str))


@functools.cache
def _dummy_u32_1d(device_str: str) -> wp.array1d[wp.uint32]:
  return wp.zeros(1, dtype=wp.uint32, device=wp.get_device(device_str))


def _new_chunk(
  device: wp.Device,
  ctx: FrameContext | None = None,
  *,
  refl_dist_slot: wp.array1d[wp.float32] | None = None,
  shadow_light_idx: wp.array1d[wp.int32] | None = None,
) -> WavefrontChunk:
  """Creates a `WavefrontChunk` with temporal, TAA, SVGF, and linking bound."""
  dev_str = str(wp.get_device(device))
  chunk = WavefrontChunk()
  if ctx is not None and ctx.history is not None:
    tmp = ctx.history.struct
    chunk.prev_camera = tmp.prev_camera
    chunk.prev_count = tmp.count
    chunk.jitter = tmp.jitter if ctx.settings.taa_enabled() else _dummy_vec2(dev_str)
    chunk.temporal_frame = tmp.frame
    need_svgf = ctx.settings.svgf_enabled()
    chunk.need_svgf = int(need_svgf)
    chunk.svgf_diff_irrad = tmp.diffuse_irrad if need_svgf else _dummy_vec3_2d(dev_str)
    chunk.svgf_diff_albedo = tmp.diffuse_albedo if need_svgf else _dummy_vec3h_2d(dev_str)
    chunk.svgf_refl_dist_slot = (
      refl_dist_slot if (need_svgf and refl_dist_slot is not None) else _dummy_f32_1d(dev_str)
    )
  else:
    chunk.prev_camera = _dummy_prev_camera(dev_str)
    chunk.prev_count = _dummy_int2d(dev_str)
    chunk.jitter = _dummy_vec2(dev_str)
    chunk.temporal_frame = _dummy_int(dev_str)
    chunk.need_svgf = 0
    chunk.svgf_diff_irrad = _dummy_vec3_2d(dev_str)
    chunk.svgf_diff_albedo = _dummy_vec3h_2d(dev_str)
    chunk.svgf_refl_dist_slot = _dummy_f32_1d(dev_str)
  chunk.shadow_light_idx = shadow_light_idx if shadow_light_idx is not None else _dummy_i32_1d(dev_str)
  chunk.soft_filter = 0
  chunk.nray_world = 0
  chunk.soft_buf = _dummy_u32_1d(dev_str)
  chunk.unsh_buf = _dummy_u32_1d(dev_str)
  chunk.soft_meta = _dummy_u32_1d(dev_str)
  return chunk


def _wavefront_word(ctx: FrameContext, scene_flags: SceneFlags | None) -> int:
  """Full runtime build word for `WAVEFRONT_FEATURES` matching `ctx.effective` and `scene_flags`."""
  eff = ctx.effective
  if scene_flags is not None:
    word = thin_programs.build_word(WAVEFRONT_FEATURES, eff, scene_flags)
  else:
    geo = (
      (toggles.GEO_PLANES if eff.planes != 0 else 0)
      | (toggles.GEO_WORLD if eff.world_tree else 0)
      | (toggles.GEO_SHARED if eff.shared else 0)
      | (toggles.GEO_COMPACT if eff.compact_poses else 0)
      | (toggles.GEO_VISIBLE if eff.visibility else 0)
      | (toggles.GEO_SHARED_VISIBLE if eff.visibility and eff.shared else 0)
    )
    word = tiers.word(WAVEFRONT_FEATURES, eff) | (geo & WAVEFRONT_FEATURES.bound)
  word |= toggles.high(toggles.SOFT_SHADOWS | toggles.ANISOTROPY)
  if ctx.tables.surface_ext is not None:
    word |= toggles.high(
      toggles.SURF_EXT | toggles.SURF_TRANSLUCENCY | toggles.SURF_PROCEDURAL | toggles.SURF_SPECULAR_COLOR
    )
  return word


def _wavefront_trace_flags(  # noqa: C901 (packs runtime THIN_* bitmask from ctx and scene flags)
  ctx: FrameContext,
  scene_flags: SceneFlags | None,
  *,
  centred: bool,
  bake: bool = False,
) -> int:
  """Runtime `THIN_*` trace bitmask for Stage 1, Stage 3, GI, and light-grid OptiX launches."""
  eff = ctx.effective
  flags = 0
  if scene_flags is not None:
    if scene_flags.has_instances:
      flags |= THIN_WORLD
    if scene_flags.has_shared:
      flags |= THIN_SHARED
    if scene_flags.has_mesh:
      flags |= THIN_MESH
    if scene_flags.has_box:
      flags |= THIN_BOX
    if eff.visibility and scene_flags.shared_visible:
      flags |= THIN_SHARED_VISIBLE
  else:
    if eff.world_tree:
      flags |= THIN_WORLD
    if eff.shared:
      flags |= THIN_SHARED
    flags |= THIN_MESH | THIN_BOX
  if eff.planes != 0:
    flags |= THIN_PLANES
  if not bake and eff.backface_culling:
    flags |= THIN_CULL
  if eff.two_sided:
    flags |= THIN_TWO_SIDED
  if eff.world_optics:
    flags |= THIN_WORLD_OPTICS
  if eff.alpha_cutout:
    flags |= THIN_ALPHA_CUTOUT
  if eff.world_uv:
    flags |= THIN_WORLD_UV
  if centred:
    flags |= THIN_CENTRED_FIRST
  if eff.translucent_shadows:
    flags |= THIN_TRANSLUCENT_SHADOWS
  if eff.tinted_shadows:
    flags |= THIN_TINTED_SHADOWS
  if not bake and eff.glass_shapes:
    flags |= THIN_LEAVE_GLASS
  if bake:
    flags |= THIN_BAKE_MASK
  return flags


class _SceneCaps(NamedTuple):
  """Host-cached per-generation light & material caps for Wavefront launch sizing/gating."""

  n_casters: int
  has_reflective: bool
  max_rays_per_caster: int
  n_dir_casters: int


class _StaticSceneCaps(NamedTuple):
  """One-time host summary of immutable `GpuScene` tables (zero D2H syncs on later frames)."""

  n_casters: int
  n_dir_casters: int
  has_light_radius: bool
  min_roughness: float
  has_mirror: bool
  has_default_mat: bool


_STATIC_CAPS_CACHE: Final[
  dict[int, dict[tuple[int, frozenset[str], frozenset[str]], _StaticSceneCaps]]
] = {}


def _cached_static_scene_caps(ctx: FrameContext) -> _StaticSceneCaps:
  """Host-cached `_StaticSceneCaps` for `ctx.scene` (zero repeated D2H `host_copy` syncs)."""
  binding_slots = frozenset(ctx.scene.binding.slots(None))
  scene = ctx.scene
  scene_id = id(scene)
  key = (scene.nlight, frozenset(ctx.per_world_fields), binding_slots)
  per_scene = _STATIC_CAPS_CACHE.get(scene_id)
  if per_scene is None:
    per_scene = {}
    _STATIC_CAPS_CACHE[scene_id] = per_scene
    weakref.finalize(scene, _STATIC_CAPS_CACHE.pop, scene_id, None)
  cached = per_scene.get(key)
  if cached is None:
    cached = _static_scene_caps(ctx)
    per_scene[key] = cached
  return cached


def _static_scene_caps(ctx: FrameContext) -> _StaticSceneCaps:
  """Reads immutable `ctx.scene.tables` once per `(scene, nlight, per_world, binding)`."""
  n_casters = _count_casters_raw(ctx)
  n_dir = _count_dir_casters(ctx, n_casters)
  live = ctx.per_world_fields | set(ctx.scene.binding.slots(None))
  if "light.radius" in live or "light.shape" in live:
    has_light_radius = True
  else:
    rad_tbl = ctx.scene.tables.get("light.radius")
    has_light_radius = rad_tbl is not None and bool(np.any(np.asarray(host_copy(rad_tbl), dtype=np.float32) > 0.0))
  min_rough = float("inf")
  rough_tbl = ctx.scene.tables.get("material.specular_roughness")
  if rough_tbl is not None and rough_tbl.size > 0:
    min_rough = float(np.min(np.asarray(host_copy(rough_tbl), dtype=np.float32)))
  mirror_tbl = ctx.scene.tables.get("material.mirror")
  has_mirror = mirror_tbl is not None and mirror_tbl.size > 0 and bool(
    np.any(np.asarray(host_copy(mirror_tbl), dtype=np.float32) > 0.0)
  )
  mat_tbl = ctx.scene.tables.get("instance.material")
  has_default_mat = mat_tbl is None or bool(np.any(np.asarray(host_copy(mat_tbl), dtype=np.int32) < 0))
  return _StaticSceneCaps(n_casters, n_dir, has_light_radius, min_rough, has_mirror, has_default_mat)


def _derive_scene_caps(ctx: FrameContext, static: _StaticSceneCaps) -> _SceneCaps:
  """Derives frame `_SceneCaps` from cached `_StaticSceneCaps` and `ctx` with zero D2H reads."""
  eff = ctx.effective
  n_casters = static.n_casters
  sh_samples = max(eff.shadow_samples, 1)
  if sh_samples <= 1 or ctx.scene.nlight <= 0:
    max_rays = 1
  elif eff.area_lights or static.has_light_radius:
    max_rays = sh_samples
  else:
    max_rays = 1

  if not (eff.any_rgb and not eff.unlit and eff.glossy > 0):
    has_refl = False
  elif eff.reflection or eff.clearcoat or eff.orm_map:
    has_refl = True
  elif (ctx.per_world_fields | set(ctx.scene.binding.slots(None))) & _REFLECTIVE_FIELDS:
    has_refl = True
  else:
    max_r = ctx.params.reflection_max_roughness
    has_refl = static.min_roughness < max_r or static.has_mirror or (0.5 < max_r and static.has_default_mat)
  return _SceneCaps(n_casters, has_refl, max_rays, static.n_dir_casters)


def _count_casters_raw(ctx: FrameContext) -> int:
  """Reads `light.cast_shadow` once to count potential shadow-casting lights for `ctx`."""
  nlight = ctx.scene.nlight
  if nlight <= 0:
    return 0
  if "light.cast_shadow" in ctx.per_world_fields or "light.cast_shadow" in ctx.scene.binding.slots(None):
    return nlight
  table = ctx.scene.tables.get("light.cast_shadow")
  if table is None:
    return nlight
  if not isinstance(table, wp.array):
    table = table.values
  arr = np.asarray(host_copy(table), bool)
  rows = arr.reshape(-1, arr.shape[-1]) if arr.size else np.zeros((1, 0), bool)
  base_casters = int(rows.any(axis=0).sum())
  extra = max(0, nlight - int(rows.shape[1]))
  return min(nlight, base_casters + extra)


def _count_casters(ctx: FrameContext) -> int:
  """Potential shadow-casting light count for `ctx` (cached via `_static_scene_caps`)."""
  return _cached_static_scene_caps(ctx).n_casters


def _max_rays_per_caster(ctx: FrameContext) -> int:
  """Exact upper bound on shadow rays emitted per casting light for `ctx` (1 for hard lights)."""
  return _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).max_rays_per_caster


def _count_dir_casters(ctx: FrameContext, n_casters: int) -> int:
  """Number of shadow-casting directional lights in `ctx` (the only kind traced in Stage 3B)."""
  if n_casters <= 0 or ctx.scene.nlight <= 0:
    return 0
  live = ctx.per_world_fields | set(ctx.scene.binding.slots(None))
  if "light.type" in live or "light.cast_shadow" in live:
    return n_casters
  type_tbl = ctx.scene.tables.get("light.type")
  if type_tbl is None:
    return n_casters
  types = np.asarray(host_copy(type_tbl), dtype=np.int32)
  is_dir = np.any(types == punctual.LIGHT_DIRECTIONAL, axis=0)
  extra = max(0, ctx.scene.nlight - int(is_dir.shape[0]))
  cast_tbl = ctx.scene.tables.get("light.cast_shadow")
  if cast_tbl is None:
    return min(n_casters, int(is_dir.sum()) + extra)
  casts = np.any(np.asarray(host_copy(cast_tbl), dtype=bool), axis=0)
  n = min(len(is_dir), len(casts))
  return min(n_casters, int(np.sum(is_dir[:n] & casts[:n])) + extra)


def _copy_struct[S](s: S) -> S:
  """Shallow copy of a Warp struct instance."""
  out = type(s)()
  for name, value in bake_cache.fields(s).items():
    setattr(out, name, value)
  return out


def _materials_from_layered(mats: LayeredMaterials) -> Materials:
  """Extracts the lean `Materials` view (leading 26 fields) from `LayeredMaterials`."""
  fast = Materials()
  for name in bake_cache.fields(fast):
    setattr(fast, name, getattr(mats, name))
  return fast


def _has_reflective(ctx: FrameContext) -> bool:
  """Whether any surface in `ctx` can emit a glossy, mirror, or clearcoat reflection ray."""
  return _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).has_reflective


def build_wavefront_structs(  # noqa: PLR0915 (populates all Wavefront frame structs)
  ctx: FrameContext,
  frame: Frame,
  scene_obj: accel.OptixScene | None,
) -> tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays]:
  """Builds the fixed-layout structs (`WavefrontGeo`, `LayeredMaterials`, ...) for any scene."""
  dev_str = str(wp.get_device(ctx.scene.device))
  word = _wavefront_word(ctx, scene_obj)
  rt = toggles.of(ctx.effective)
  rt.flags |= toggles.SOFT_SHADOWS | toggles.ANISOTROPY
  if ctx.effective.tinted_shadows:
    rt.flags |= THIN_TINTED_SHADOWS
  rt.glossy = ctx.params.rt.glossy

  geo = frame_structs._common(WavefrontGeo(), ctx, frame, live_uv=True)
  toggles.store(geo, word)
  geo.rt = rt
  if scene_obj is not None:
    geo.rt_handle = wp.uint64(scene_obj.worlds.handle)
    geo.rt_cell = scene_obj.tables.cell
    geo.rt_grid = scene_obj.tables.grid
    geo.rt_shared = wp.uint64(scene_obj.shared.handle)
    geo.plane_ids = scene_obj.plane_table
    geo.flex_part = scene_obj.flex_part
    geo.flex_normal = scene_obj.flex_normal
  else:
    geo.rt_handle = wp.uint64(0)
    geo.rt_cell = _dummy_vec3(dev_str)
    geo.rt_grid = wp.vec3i(1, 1, 1)
    geo.rt_shared = wp.uint64(0)
    geo.plane_ids = ctx.tables.planes
    geo.flex_part = ctx.software.bvh.deformables.parts if ctx.software.bvh is not None else _dummy_flex_part(dev_str)
    geo.flex_normal = ctx.software.bvh.deformables.normals if ctx.software.bvh is not None else _dummy_flex_normal(dev_str)

  meshes = ctx.scene.meshes
  tables = ctx.tables
  mats = LayeredMaterials()
  mats.bits = word & toggles.HALF
  mats.mesh_adr = meshes.adr
  mats.mesh_vert = meshes.vert
  mats.mesh_normal = meshes.normal
  mats.mesh_face = meshes.face
  mats.material_texture = frame.material_texture
  mats.material_tex_affine = frame.material_tex_affine
  mats.material_tex_variation = frame.material_tex_variation
  mats.material_tex_uniform = frame.material_tex_uniform
  mats.texture_taps = ctx.effective.anisotropy
  mats.material_tex_repeat = frame.material_tex_repeat
  mats.material_uv_world = frame.material_uv_world
  mats.material_emission = frame.material_emission
  mats.mesh_facetexcoord = meshes.facetexcoord
  mats.mesh_facenormal = meshes.facenormal
  mats.mesh_texcoord = meshes.texcoord
  mats.instance_shading = frame.instance_shading
  mats.material_base_metalness = frame.material_base_metalness
  mats.material_specular_roughness = frame.material_specular_roughness
  mats.material_reflectance = frame.material_reflectance
  mats.material_mirror = frame.material_mirror
  mats.instance_emitter_light = tables.emitter_light
  mats.textures = ctx.scene.texture_array
  mats.tex_size = ctx.scene.tex_size
  mats.tex_layout = ctx.scene.tex_layout
  mats.mesh_facecolor = meshes.facecolor
  mats.mesh_color = meshes.color
  mats.material_alpha_cutoff = frame_structs.alpha_cutoffs(ctx, frame)
  mats.material_uv_mapping, mats.mesh_uv_second = frame_structs._uv_mappings(ctx)
  mats.mip_coverage = float(ctx.settings.surfaces.foliage_mip_coverage)
  mats.instance_optics = tables.optics
  mats.material_specular_anisotropy = frame.material_specular_anisotropy
  mats.material_fuzz = frame.material_fuzz
  mats.material_fuzz_color = frame.material_fuzz_color
  mats.material_coat_color = frame.material_coat_color
  mats.material_coat_ior = frame.material_coat_eta
  mats.material_layer, mats.mesh_tangent, mats.cloth_lut = (
    tables.layers if tables.layers is not None else _dummy_layers(dev_str)
  )
  mats.material_diffuse_roughness = frame.material_base_diffuse_roughness
  mats.material_specular_weight = frame.material_specular_weight
  mats.material_diffuse_source = tables.diffuse_source if tables.diffuse_source is not None else tables.no_diffuse_source
  mats.material_shading = tables.material_shading
  mats.surface_ext = tables.surface_ext if tables.surface_ext is not None else tables.no_surface_ext

  lit = frame_structs.lights_struct(ctx, ctx.light_grid)
  toggles.store(lit, word & ~toggles.GEO_ALL)

  env = frame_structs.environment(ctx, frame)
  toggles.store(env, word & ~toggles.GEO_ALL)
  env.params.rt = rt

  cams = ctx.camera_struct(frame)
  out = ctx.buffers.struct(ctx.output_tables())
  return geo, mats, lit, cams, env, out


def can_use_sw_inline_fast(  # noqa: C901 (feature/output dispatch gate for inline fast path)
  ctx: FrameContext,
  caps: _SceneCaps | None = None,
  out_bits: int | None = None,
) -> bool:
  """Whether `ctx` qualifies for the zero-recompile software inline fast path:
  - Core lean 1-SPP pinhole opaque kernels (`sw_fast_pbr_{prims,mesh,tex}`, 1 launch/frame, 128 B
    stack on `prims`, also geometry-only `depth`/`seg`)
  - Lazy rich kernels in `thin_fast_software_rich.py` (`sw_fast_pbr_aov` lean 1-SPP inline AOVs +
    `distortion`/`fisheye`, `sw_fast_pbr_spp_*` 1-thread-per-sample `aa.spp > 1`, `sw_fast_pbr_refl`
    1-bounce dominant reflections + LTC area lights + `specular_weight`/`diffuse_roughness` +
    inline AOVs + `distortion`/`fisheye` cameras, and `sw_fast_pbr_glass` translucent/glass layers
    + refraction + tinted shadows + LTC area lights).

  Complex features (VNDF reflections, local reflection probes, fog, soft `shadows.area_rays > 0`,
  IES/textured/linked lights, ray-traced DoF, GI basis, `spp > 1` + FXAA, deformables, bundle
  cameras, temporal history/TAA/SVGF/RTAO, SSS, alpha cutout, world optics,
  `direct`/`indirect`/`shadow`/`motion` AOVs, or `nlight > 16`) fall through to `WavefrontRenderer`.
  """
  eff = ctx.effective
  s = ctx.settings
  bits = ctx.buffers.layout.bits if out_bits is None else out_bits
  if ctx.scene.deformables.count > 0:
    return False
  if s.post.dof_mode == "ray" and s.post.dof_aperture > 0.0:
    return False
  if s.sensor.ray_rolling_shutter and s.sensor.rolling_shutter > 0.0:
    return False
  if eff.any_rgb and eff.unlit:
    return False
  if not eff.any_rgb and (bits & (OUT_DEPTH | OUT_SEG | OUT_RICH_AOVS)) == 0:
    return False
  if s.aa.spp < 1 or ctx.camera_model not in (primary.PINHOLE, primary.DISTORTION):
    return False
  if s.aa.spp > 1 and s.aa.fxaa_enabled():
    return False
  if s.gi.basis or s.svgf_enabled() or s.rtao_enabled():
    return False
  if eff.counters:
    return False
  if ctx.local_probes is not None or ctx.tables.surface_ext is not None:
    return False
  if s.reflections.local_probes is not False:
    return False
  if (ctx.params.lighting_flags & kernel_structs.FLAG_LOCAL_PROBES) != 0:
    return False
  if s.post.sss_strength > 0.0:
    return False
  if (bits & (OUT_DIRECT | OUT_INDIRECT | OUT_SHADOW)) != 0:
    return False
  has_motion = ctx.history is not None or eff.motion
  if has_motion and (s.aa.spp > 1 or not eff.any_rgb or ctx.history is None):
    return False
  if (bits & OUT_FLOW_STATUS) != 0 and ctx.history is None:
    return False
  if eff.alpha_cutout or eff.opacity_map or eff.world_optics:
    return False
  if not eff.any_rgb:
    return True
  has_light_grid = bool(eff.culling)
  if ctx.scene.nlight > SW_FAST_MAX_LIGHTS and not has_light_grid:
    return False
  if (
    eff.light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
    or eff.hit_light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
  ) and (has_light_grid or ctx.scene.nlight > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX):
    return False
  if ctx.light_bvh is not None or ctx.tables.linking_active:
    return False
  if s.shadows.area_rays > 0:
    return False
  if s.shadow_temporal_compaction():
    return False
  if (
    eff.fog
    or eff.ies
    or eff.textured_lights
    or eff.light_linking
    or eff.diffuse_roughness_map
    or eff.specular_curve
    or eff.unlit_emission
    or eff.specular_anisotropy
    or eff.fuzz
    or eff.coat_normal_map
    or eff.detail_normal
    or eff.layered_maps
    or eff.glossy > 1
    or eff.reflection_shadows > 1
    or (eff.shadows and eff.budget > 0)
    or eff.shadow_samples > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES
  ):
    return False
  n_casters = caps.n_casters if caps is not None else _count_casters(ctx)
  max_rays = caps.max_rays_per_caster if caps is not None else _max_rays_per_caster(ctx)
  if s.reflections.enabled:
    r = s.reflections
    if r.mode != "dominant" or r.shadows not in ("off", "sun"):
      return False
  if eff.shadows and n_casters > 0:
    if max_rays > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES:
      return False
  has_reflective = caps.has_reflective if caps is not None else _has_reflective(ctx)
  mode, _, _ = sw_fast_mode(ctx, has_reflective=has_reflective, out_bits=out_bits)
  if mode in ("refl", "glass"):
    # `SDF` and `HFIELD` are omitted from `refl`/`glass` BVH loops to keep NVRTC fast.
    if any(int(t) in _SW_FAST_EXOTIC_MESH_TYPES for t in eff.shape_types):
      return False
  return True
