"""Inline fast-path tier dispatch, scene-capability derivation, and Wavefront struct builders.

Extracted from `wavefront.py` so dispatch gates (`inline_fast_tier`, `can_use_inline_fast`,
`can_use_sw_inline_fast`, `_rich_cam_model_id`) and Wavefront struct/chunk builders live in a
focused, acyclic module shared by both `wavefront.py` and `gi_rays.py`.
"""

from __future__ import annotations

import dataclasses
import functools
import weakref
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, final

import numpy as np
import warp as wp

from raywarp.core.build.variants import tiers
from raywarp.core.kernels import wf_secondary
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
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials, Materials
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.optix.thin_fast_software import OUT_RICH_AOVS, SW_FAST_MAX_LIGHTS, sw_fast_mode
from raywarp.core.trace.optix.thin_software import _SW_FAST_EXOTIC_MESH_TYPES
from raywarp.core.trace.rays import primary
from raywarp.scene.model.shader_graph import LEAF_MATERIAL, ROOT_LEAF, ROOT_VOLUME, Continuation, GraphUse, continuation_mode
from raywarp.scene.model.unsupported import UnsupportedInputError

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
    "material.coat_weight",
    "material.coat_roughness",
    "instance.material",
  }
)


# Light fields blocking Light BVH auto-selection when per-world (matches `baked.GRID_FIELDS`).
_BVH_BLOCK_FIELDS: Final = frozenset(
  {
    "light.pos",
    "light.dir",
    "light.range",
    "light.type",
    "light.cutoff",
    "light.cone_inner",
    "light.shape",
    "light.axis",
    "light.size",
  }
)


def will_use_light_bvh(ctx: FrameContext) -> bool:
  """Whether this frame has or will build the SAOH Light BVH (matches `BakedState.grid_for`)."""
  if ctx.light_bvh is not None:
    return True
  from raywarp.core.shade.lights import bvh as bvh_lib  # noqa: PLC0415

  nlight = 0 if ctx.effective.nlight == 0 else ctx.scene.nlight
  if nlight <= 0:
    return False
  bvh_opt = ctx.settings.lighting.light_bvh
  dr_blocks_bvh = bool(ctx.per_world_fields & _BVH_BLOCK_FIELDS) and bvh_opt is not True
  return not dr_blocks_bvh and ((bvh_opt is True) or (bvh_opt == "auto" and nlight > bvh_lib.LIGHT_BVH_MIN_LIGHTS))


def inline_fast_tier(  # noqa: C901 (single canonical 2-module dispatch gate)
  ctx: FrameContext,
  *,
  out_bits: int,
  has_reflective: bool = False,
  max_rays_per_caster: int = 1,
  has_optix_tracer: bool = True,
  has_light_bvh: bool | None = None,
) -> Literal["none", "fast", "rich"]:
  """Classifies `ctx` into the 2-module OptiX inline fast path:
  - `"fast"`: core 1-SPP opaque pinhole PBR or geometry-only depth/seg (`raywarp_optix_thin_fast`)
  - `"rich"`: lazy companion (`raywarp_optix_thin_fast_rich`) for `BALANCED` reflections,
    `QUALITY` glass/translucent layers, thread-per-sample `aa.spp > 1`, `DISTORTION`/fisheye
    cameras, extra AOVs (`normal`/`albedo`/`position`/`uv`/`roughness`/`metallic`/`emission`/
    `semantic`/`material`), or 1-SPP TAA/motion
  - `"none"`: seamless Wavefront fallback (volumetric fog, area/IES/linked/visible lights,
    `nlight > 16`, VNDF reflections, SVGF/SSS, alpha-cutout, deformables, node graphs, etc.).
  """
  if not has_optix_tracer:
    return "none"
  if ctx.scene.graph is not None and (ctx.effective.any_rgb or out_bits & _RICH_EXTRA_AOV_BITS):
    return "none"  # the OptiX programs shade no node graphs
  eff = ctx.effective
  s = ctx.settings
  if ctx.camera_model == primary.BUNDLE:
    return "none"
  has_flex = ctx.scene.deformables.count > 0
  if has_flex and any(int(d) == 1 for d in ctx.scene.deformables.dim):
    return "none"
  has_ray_rs = s.sensor.ray_rolling_shutter and s.sensor.rolling_shutter > 0.0
  has_dof_ray = s.post.dof_mode == "ray" and s.post.dof_aperture > 0.0
  if eff.world_optics:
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

  if s.aa.spp < 1:
    return "none"
  if s.post.sss_strength > 0.0:
    return "none"
  has_svgf = s.svgf_enabled()
  if has_svgf and (has_dof_ray or not has_motion):
    return "none"
  if has_motion and s.aa.spp > 1:
    return "none"
  if s.gi.basis:
    return "none"
  if not eff.unlit and s.reflections.enabled:
    if (
      s.reflections.mode != "dominant"
      or s.reflections.shadows not in ("off", "sun")
      or eff.reflection_shadows > 1
      or eff.glossy > 1
    ):
      return "none"
  has_light_grid = not eff.unlit and eff.culling
  bvh_active = (ctx.light_bvh is not None) if has_light_bvh is None else has_light_bvh
  has_light_bvh_eff = not eff.unlit and bvh_active
  has_light_linking = not eff.unlit and (eff.light_linking or ctx.tables.linking_active)
  if not eff.unlit and ctx.scene.nlight > thin_fast_programs.MAX_FAST_LIGHTS and not has_light_grid and not has_light_bvh_eff:
    return "none"
  if (
    not eff.unlit
    and (
      eff.light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
      or eff.hit_light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
    )
    and (has_light_grid or has_light_bvh_eff or ctx.scene.nlight > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX)
  ):
    return "none"

  if (
    eff.glossy > 1
    or eff.reflection_shadows > 1
    or eff.fog
    or eff.fuzz
    or eff.specular_anisotropy
    or eff.layered_maps
    or eff.diffuse_roughness_map
    or eff.unlit_emission
    or (eff.area_lights and s.shadows.area_rays > 0)
    or eff.textured_lights
    or (eff.shadows and eff.budget > thin_fast_programs.FAST_SHADOW_BUDGET_MAX)
    or eff.shadow_samples > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES
    or max_rays_per_caster > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES
    or ctx.tables.surface_ext is not None
  ):
    return "none"

  has_full_glass = eff.transmissive or eff.refraction or eff.glass_shapes or eff.world_optics
  has_glass = has_full_glass or eff.transparency
  # Multi-SPP + translucent/glass layers stays in Wavefront so `__raygen__fast_spp` stays 0-spill.
  if s.aa.spp > 1 and has_glass:
    return "none"

  soft_casters = _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).has_soft_casters
  has_soft_shadows = (
    not eff.unlit
    and eff.shadows
    and soft_casters
    and (eff.shadow_samples > 1 or max_rays_per_caster > 1 or s.soft_shadow_filter())
  )
  need_refl = not eff.unlit and eff.glossy > 0 and has_reflective
  need_rich_lighting = (
    (
      not eff.unlit
      and (
        eff.area_lights
        or (eff.visible_lights and s.lighting.visible_lights)
        or eff.specular_weight
        or eff.diffuse_roughness
        or eff.ies
        or has_light_grid
        or has_light_bvh_eff
        or has_light_linking
        or (0 < eff.light_cap < ctx.scene.nlight)
        or eff.light_panels
        or has_soft_shadows
        or (eff.shadows and (eff.translucent_shadows or eff.tinted_shadows))
      )
    )
    or (eff.textures and eff.anisotropy > 1)
    or eff.coat_normal_map
    or eff.flex_materials
    or has_cutout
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
  chunk.leaf_pass = 0
  chunk.leaf_live = _dummy_i32_1d(dev_str)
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
    word |= toggles.high(toggles.SURF_EXT | toggles.SURF_TRANSLUCENCY | toggles.SURF_SPECULAR_COLOR)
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
  has_reflective_translucent: bool = True
  has_soft_casters: bool = True


class _StaticSceneCaps(NamedTuple):
  """One-time host summary of immutable `GpuScene` tables (zero D2H syncs on later frames)."""

  n_casters: int
  n_dir_casters: int
  has_light_radius: bool
  has_non_dir_light_radius: bool
  min_roughness: float
  has_default_mat: bool
  min_trans_roughness: float
  trans_has_default_mat: bool
  trans_refl_live: bool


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


def _static_translucent_refl_caps(  # noqa: C901 (one-time host translucent reflectivity scan)
  ctx: FrameContext,
  live: frozenset[str] | set[str],
  mat_arr: np.ndarray | None,
  rough_arr: np.ndarray | None,
) -> tuple[float, bool, bool]:
  """One-time host scan for `has_reflective_translucent` (`AR-1` C3 1.0x vs 1.25x ray cap)."""
  trans_live_fields = _REFLECTIVE_FIELDS | {
    "instance.color",
    "material.base_color",
    "material.transmission_weight",
  }
  if live & trans_live_fields:
    return float("inf"), False, True
  min_trans_rough = float("inf")
  trans_has_default = False
  ninst = ctx.scene.ninstance
  if ninst <= 0:
    return min_trans_rough, trans_has_default, False
  is_trans = np.zeros(ninst, dtype=bool)
  sh_t = ctx.scene.instance_shadow_transmit
  if len(sh_t) >= ninst:
    is_trans |= (sh_t[:ninst].reshape(ninst, 3) > 0.0).any(axis=1)
  opt = ctx.scene.instance_optics
  if opt.shape[0] >= ninst and opt.size > 0:
    is_trans |= np.any(opt[:ninst] != 0.0, axis=tuple(range(1, opt.ndim)))
  icol_tbl = ctx.scene.tables.get("instance.color")
  if icol_tbl is not None and icol_tbl.size > 0:
    icol = np.asarray(host_copy(icol_tbl), dtype=np.float32)
    if icol.ndim >= 2 and icol.shape[-1] == 4:
      is_trans |= np.any(icol.reshape(-1, icol.shape[-2], 4)[:, :ninst, 3] < 1.0, axis=0)
  if mat_arr is not None:
    m_2d = mat_arr.reshape(-1, mat_arr.shape[-1])[:, :ninst]
    bcol_tbl = ctx.scene.tables.get("material.base_color")
    tw_tbl = ctx.scene.tables.get("material.transmission_weight")
    mat_trans: np.ndarray | None = None
    if bcol_tbl is not None and bcol_tbl.size > 0:
      bc = np.asarray(host_copy(bcol_tbl), dtype=np.float32)
      if bc.ndim >= 2 and bc.shape[-1] == 4:
        mat_trans = np.any(bc.reshape(-1, bc.shape[-2], 4)[:, :, 3] < 1.0, axis=0)
    if isinstance(tw_tbl, wp.array) and tw_tbl.size > 0:
      tw_mask = np.any(np.asarray(host_copy(tw_tbl), dtype=np.float32).reshape(-1, tw_tbl.shape[-1]) > 0.0, axis=0)
      mat_trans = tw_mask if mat_trans is None else (mat_trans[: len(tw_mask)] | tw_mask)
    if mat_trans is not None and len(mat_trans) > 0:
      valid_m = (m_2d >= 0) & (m_2d < len(mat_trans))
      is_trans |= np.any(valid_m & mat_trans[np.where(valid_m, m_2d, 0)], axis=0)
  if not np.any(is_trans):
    return min_trans_rough, trans_has_default, False
  if mat_arr is None:
    return min_trans_rough, True, False
  m_2d = mat_arr.reshape(-1, mat_arr.shape[-1])[:, :ninst]
  trans_mats = m_2d[:, is_trans]
  trans_has_default = bool(np.any(trans_mats < 0))
  used_m = np.unique(trans_mats[trans_mats >= 0])
  if len(used_m) > 0:
    if rough_arr is not None:
      r_2d = rough_arr.reshape(-1, rough_arr.shape[-1])
      valid_u = used_m[used_m < r_2d.shape[1]]
      if len(valid_u) > 0:
        min_trans_rough = min(min_trans_rough, float(np.min(r_2d[:, valid_u])))
    cw_tbl = ctx.scene.tables.get("material.coat_weight")
    cr_tbl = ctx.scene.tables.get("material.coat_roughness")
    if isinstance(cw_tbl, wp.array) and cw_tbl.size > 0:
      cw_2d = np.asarray(host_copy(cw_tbl), dtype=np.float32).reshape(-1, cw_tbl.shape[-1])
      valid_u = used_m[used_m < cw_2d.shape[1]]
      if len(valid_u) > 0 and bool(np.any(cw_2d[:, valid_u] > 0.0)):
        if isinstance(cr_tbl, wp.array) and cr_tbl.size > 0:
          cr_2d = np.asarray(host_copy(cr_tbl), dtype=np.float32).reshape(-1, cr_tbl.shape[-1])
          coat_m = valid_u[np.any(cw_2d[:, valid_u] > 0.0, axis=0)]
          coat_m = coat_m[coat_m < cr_2d.shape[1]]
          if len(coat_m) > 0:
            min_trans_rough = min(min_trans_rough, float(np.min(cr_2d[:, coat_m])))
        else:
          min_trans_rough = 0.0
  return min_trans_rough, trans_has_default, False


def _static_scene_caps(ctx: FrameContext) -> _StaticSceneCaps:
  """Reads immutable `ctx.scene.tables` once per `(scene, nlight, per_world, binding)`."""
  n_casters = _count_casters_raw(ctx)
  n_dir = _count_dir_casters(ctx, n_casters)
  live = ctx.per_world_fields | set(ctx.scene.binding.slots(None))
  if "light.radius" in live or "light.shape" in live:
    has_light_radius = True
    has_non_dir_light_radius = True
  else:
    rad_tbl = ctx.scene.tables.get("light.radius")
    if rad_tbl is not None and rad_tbl.size > 0:
      rads = np.asarray(host_copy(rad_tbl), dtype=np.float32)
      has_light_radius = bool(np.any(rads > 0.0))
      if not has_light_radius:
        has_non_dir_light_radius = False
      elif "light.type" in live or "light.cast_shadow" in live:
        has_non_dir_light_radius = True
      else:
        type_tbl = ctx.scene.tables.get("light.type")
        if type_tbl is None:
          has_non_dir_light_radius = True
        else:
          ltypes = np.asarray(host_copy(type_tbl), dtype=np.int32)
          rad_2d = rads.reshape(-1, rads.shape[-1])
          non_dir_2d = (ltypes != punctual.LIGHT_DIRECTIONAL).reshape(-1, ltypes.shape[-1])
          n_l = min(rad_2d.shape[1], non_dir_2d.shape[1])
          has_rad_col = np.any(rad_2d[:, :n_l] > 0.0, axis=0)
          is_non_dir_col = np.any(non_dir_2d[:, :n_l], axis=0)
          cast_tbl = ctx.scene.tables.get("light.cast_shadow")
          if cast_tbl is not None:
            casts_col = np.any(np.asarray(host_copy(cast_tbl), dtype=bool).reshape(-1, cast_tbl.shape[-1])[:, :n_l], axis=0)
          else:
            casts_col = np.ones(n_l, dtype=bool)
          has_non_dir_light_radius = bool(np.any(has_rad_col & is_non_dir_col & casts_col))
    else:
      has_light_radius = False
      has_non_dir_light_radius = False

  min_rough = float("inf")
  rough_arr: np.ndarray | None = None
  rough_tbl = ctx.scene.tables.get("material.specular_roughness")
  if rough_tbl is not None and rough_tbl.size > 0:
    rough_arr = np.asarray(host_copy(rough_tbl), dtype=np.float32)
    min_rough = float(np.min(rough_arr))
  mat_arr: np.ndarray | None = None
  mat_tbl = ctx.scene.tables.get("instance.material")
  if mat_tbl is not None and mat_tbl.size > 0:
    mat_arr = np.asarray(host_copy(mat_tbl), dtype=np.int32)
  has_default_mat = mat_arr is None or bool(np.any(mat_arr < 0))
  min_trans_rough, trans_has_default, trans_refl_live = _static_translucent_refl_caps(ctx, live, mat_arr, rough_arr)
  return _StaticSceneCaps(
    n_casters,
    n_dir,
    has_light_radius,
    has_non_dir_light_radius,
    min_rough,
    has_default_mat,
    min_trans_rough,
    trans_has_default,
    trans_refl_live,
  )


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

  max_r = ctx.params.reflection_max_roughness
  if not (eff.any_rgb and not eff.unlit and eff.glossy > 0):
    has_refl = False
    has_refl_trans = False
  elif eff.clearcoat or eff.orm_map:
    has_refl = True
    has_refl_trans = (
      static.trans_refl_live
      or eff.orm_map
      or static.min_trans_roughness < max_r
      or (0.5 < max_r and static.trans_has_default_mat)
    )
  elif (ctx.per_world_fields | set(ctx.scene.binding.slots(None))) & _REFLECTIVE_FIELDS:
    has_refl = True
    has_refl_trans = True
  else:
    has_refl = static.min_roughness < max_r or (0.5 < max_r and static.has_default_mat)
    has_refl_trans = has_refl and (
      static.trans_refl_live
      or static.min_trans_roughness < max_r
      or (0.5 < max_r and static.trans_has_default_mat)
    )

  has_soft_casters = (
    eff.shadows
    and n_casters > 0
    and (eff.area_lights or static.has_non_dir_light_radius or (eff.sun_disc and static.has_light_radius))
  )
  return _SceneCaps(n_casters, has_refl, max_rays, static.n_dir_casters, has_refl_trans, has_soft_casters)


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


# Per-world fields and binding slots that can give a leaf coverage (an alpha below 1: a color
# table bound, or declared with `PerWorld.alpha`) or transmission after the upload
# (`continuation_modes`).
_COVERAGE_FIELDS: Final = frozenset({"instance.color", "material.base_color"})
# The tables that map or test a leaf's coverage (its opacity texture and map, a MASK's cutoff).
_MAP_COVERAGE_FIELDS: Final = frozenset({"material.texture", "material.tex_affine", "material.alpha_cutoff"})
_TRANSMISSION_FIELDS: Final = frozenset({"material.transmission_weight", "instance.shading"})


def _switching_fields(ctx: FrameContext) -> tuple[frozenset[str], frozenset[str]]:
  """(the per-world fields and binding slots that can give a leaf coverage, those that can give
  it transmission): a declared color table keeps the scene's alpha unless `PerWorld.alpha`; a
  declared opacity texture, map or cutoff table can."""
  bound = frozenset(ctx.scene.binding.slots(None))
  declared = ctx.per_world_fields
  coverage = (bound | (declared if ctx.per_world_alpha else frozenset())) & _COVERAGE_FIELDS
  coverage |= (bound | declared) & _MAP_COVERAGE_FIELDS
  return coverage, (bound | declared) & _TRANSMISSION_FIELDS


def traced_reflection(ctx: FrameContext) -> bool:
  """Whether the frame traces base or coat reflection rays: lit color with reflections on
  (`Features.glossy`), whatever a surface's roughness, color or weight."""
  eff = ctx.effective
  return bool(eff.any_rgb and not eff.unlit and eff.glossy > 0)


_MODES_CACHE: Final[dict[int, dict[tuple[frozenset[str], frozenset[str], bool], dict[int, Continuation]]]] = {}


def continuation_modes(ctx: FrameContext) -> dict[int, Continuation]:
  """How a hit continues on each material row the frame can show (`shader_graph.continuation_mode`
  of its `GpuScene._graph_uses`, with the coverage and transmission the per-world tables and the
  binding can switch on; every row when they choose materials). Empty for a scene without graphs."""
  scene = ctx.scene
  uses = scene._graph_uses  # noqa: SLF001 (the upload's host metadata for the dispatch)
  if not uses:
    return {}
  live = frozenset(ctx.per_world_fields | set(scene.binding.slots(None)))
  traced = traced_reflection(ctx)
  covering, transmitting = _switching_fields(ctx)
  per_scene = _MODES_CACHE.get(id(scene))
  if per_scene is None:
    per_scene = _MODES_CACHE[id(scene)] = {}
    weakref.finalize(scene, _MODES_CACHE.pop, id(scene), None)
  key = (live, covering, traced)
  modes = per_scene.get(key)
  if modes is None:
    shown = scene.material_use.instance_material
    rows = range(len(uses)) if "instance.material" in live else np.unique(shown[shown >= 0]).tolist()
    coverage, transmission = bool(covering), bool(transmitting)
    modes = per_scene[key] = {
      m: continuation_mode(
        uses[m].leaf_count,
        traced_reflection=traced,
        has_coverage=uses[m].has_coverage or coverage,
        has_transmission=uses[m].has_transmission or transmission,
        has_medium=uses[m].has_medium,
        has_dispersion=uses[m].has_dispersion,
        graph_opacity=uses[m].graph_opacity,
      )
      for m in rows
    }
  return modes


def leaf_passes(ctx: FrameContext) -> int:
  """How many stage 2 passes a wavefront frame shades its primary hits in: the most leaves a
  material row it can show shades locally (`Continuation.LOCAL`, one pass per live leaf), else 1."""
  if not ctx.effective.any_rgb:
    return 1
  uses = ctx.scene._graph_uses  # noqa: SLF001 (the upload's host metadata for the dispatch)
  return max((uses[m].leaf_count for m, mode in continuation_modes(ctx).items() if mode == Continuation.LOCAL), default=1)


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
    geo.rt_handle = wp.uint64(scene_obj.worlds.handle if scene_obj.worlds is not None else 0)
    geo.rt_cell = scene_obj.tables.cell
    geo.rt_grid = scene_obj.tables.grid
    geo.rt_shared = wp.uint64(scene_obj.shared.handle if scene_obj.shared is not None else 0)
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
    tables.layers if tables.layers is not None else frame_structs.empty_layers(dev_str)
  )
  mats.material_diffuse_roughness = frame.material_base_diffuse_roughness
  mats.material_specular_weight = frame.material_specular_weight
  mats.material_diffuse_source = tables.diffuse_source if tables.diffuse_source is not None else tables.no_diffuse_source
  mats.material_shading = tables.material_shading
  mats.surface_ext = tables.surface_ext if tables.surface_ext is not None else tables.no_surface_ext
  mats.graph = frame_structs.graph_tables(ctx, frame)
  mats.graph_scratch = tables.graph_scratch

  lit = frame_structs.lights_struct(ctx, ctx.light_grid)
  toggles.store(lit, word & ~toggles.GEO_ALL)

  env = frame_structs.environment(ctx, frame)
  toggles.store(env, word & ~toggles.GEO_ALL)
  env.params.rt = rt

  cams = ctx.camera_struct(frame)
  out = ctx.buffers.struct(ctx.output_tables())
  return geo, mats, lit, cams, env, out


def transport_reach(ctx: FrameContext) -> bool:
  """Whether the software traversal's lit rays of the frame run through the transport from their
  first ray: a medium the scene can reach (a closed medium shell, solid glass of zero absorption
  too, or a world that is not vacuum: `GpuScene.media`) or a material row the frame can show that
  continues one ray per leaf (`continuation_modes`). The camera's (`needs_transport`) and the GI
  bakes' (`gi_transport`) one test."""
  if ctx.features.traversal != "software":
    return False
  return ctx.scene.media is not None or Continuation.TRANSPORT in continuation_modes(ctx).values()


def needs_transport(ctx: FrameContext) -> bool:
  """Whether the frame's samples run through the transport (`WavefrontRenderer.
  _render_transport_chunk`) from their first ray: a color or lit output and `transport_reach`.
  The one predicate of every software path's choice of the camera's."""
  return bool(ctx.effective.any_rgb) and transport_reach(ctx)


def gi_transport(ctx: FrameContext) -> bool:
  """Whether the GI bakes of the frame (its probe, relight and basis rays: `WavefrontGiRays`) run
  through the transport from their first ray (`TransportRunner.trace_gi`): `transport_reach`,
  whatever the cameras output (a standalone `update_gi` too). Geometry queries and the GI's
  placement, walls, static distances and contact occlusion never do."""
  return transport_reach(ctx)


def graph_shadows(ctx: FrameContext) -> bool:
  """Whether the transport's shadow rays walk graph surfaces (`transport.make_graph_shadow`): the
  scene has a material with a graph of surface leaves (the shadow walk then meets every instance
  showing one in order; the ordered walk without them, `query.make_ordered_shadow`)."""
  return ctx.scene.graph is not None and ctx.scene.graph.leaves_max > 0


def refuse_graph_transport(ctx: FrameContext) -> None:
  """Raises for the first material with a graph whose hits continue one ray per leaf
  (`continuation_modes`) in a frame the OptiX traversal renders: only the software traversal
  has the transport (`needs_transport`).

  Raises:
    UnsupportedInputError: naming the instance, the material, the leaf and why it continues.
  """
  found = _transport_row(ctx)
  if found is None:
    return
  instance, material, leaves, why = found
  raise UnsupportedInputError(
    instance=instance,
    material=material,
    field="shader graph",
    message=(
      f"{instance}: the shader graph of material {material!r} ({leaves} leaves) needs a continuation of "
      f"its own: {why}; the OptiX traversal has no transport for it. Fix: "
      "RenderSettings(performance=Performance(traversal='software'))"
    ),
  )


def _scattering(ctx: FrameContext) -> tuple[str, str, str] | None:
  """(instance, material, sigma_s) of the scene's first medium that scatters (sigma_s > 0: the
  world's first, else a medium a solid, a graph leaf or a graph's volume bounds); None without."""
  media = ctx.scene.media
  if media is None:
    return None
  rows = media.rows
  scattering = np.flatnonzero(np.any(rows.sigma_s > 0.0, axis=1)).tolist()
  if not scattering:
    return None
  r = rows.world if rows.world in scattering else scattering[0]
  sigma = ", ".join(f"{float(c):g}" for c in rows.sigma_s[r])
  if r == rows.world:
    return "world", "world medium", sigma
  use = ctx.scene.material_use
  shown = use.instance_material.tolist()
  instance = use.instances[shown.index(r)] if r in shown else "any instance (a graph leaf or a per-world material)"
  return instance, use.materials[r], sigma


def refuse_scattering(ctx: FrameContext) -> None:
  """Raises for a frame the transport renders (`needs_transport`) in a scene with a medium that
  scatters (sigma_s > 0: the world's, or one a solid, a graph leaf or a graph's volume bounds):
  the transport integrates the absorption and the emission of media, not their scattering.

  Raises:
    UnsupportedInputError: naming the world (or an instance showing the material), the material
      (or the world's medium), the field and the fix.
  """
  if not needs_transport(ctx):
    return
  found = _scattering(ctx)
  if found is None:
    return
  instance, material, sigma = found
  if instance == "world":
    raise UnsupportedInputError(
      instance=instance,
      material=material,
      field="sigma_s",
      message=(
        f"the world's medium scatters (sigma_s ({sigma}) 1/m); raywarp does not render volume scattering. "
        "Fix: a world medium of sigma_s (0, 0, 0) (it absorbs and emits)"
      ),
    )
  raise UnsupportedInputError(
    instance=instance,
    material=material,
    field="sigma_s",
    message=(
      f"{instance}: material {material!r} bounds a medium that scatters (sigma_s ({sigma}) 1/m); raywarp does "
      "not render volume scattering. Fix: a medium of sigma_s (0, 0, 0) (it absorbs and emits)"
    ),
  )


def refuse_gi_transport(ctx: FrameContext) -> None:
  """Raises while the software GI would bake a frame the transport reaches (`gi_transport`, its
  cameras' outputs aside) in a way its roots do not trace yet: through a medium that scatters, or
  across several worlds (the GI's pages and bases per world are not in the transport). It is
  refused before any bake, cache read or page write (`Baked.probes`, the renderer's
  configuration, a standalone `update_gi` too). A single world's GI through media that absorb and
  emit or graphs that continue in the transport bakes there; a frame without GI, on the OptiX
  traversal or that reaches no transport is not refused.

  Raises:
    UnsupportedInputError: naming the instance (or the world), the material (or the world's
      medium), the field and why.
  """
  if not ctx.effective.gi or not gi_transport(ctx):
    return
  found = _scattering(ctx)
  if found is not None:
    instance, material, sigma = found
    raise UnsupportedInputError(
      instance=instance,
      material=material,
      field="sigma_s",
      message=(
        f"{instance}: {material!r} scatters (sigma_s ({sigma}) 1/m); the software GI does not trace volume "
        "scattering yet. Fix: a medium of sigma_s (0, 0, 0), or RenderSettings(gi=GI(enabled=False))"
      ),
    )
  if ctx.nworld <= 1:
    return
  fix = f"Fix: one world, or RenderSettings(gi=GI(enabled=False)) until the GI traces {ctx.nworld} worlds' media"
  media = ctx.scene.media
  if media is not None and media.shells.count > 0:
    use = ctx.scene.material_use
    owner = int(media.shells.owner[0])
    instance = use.instances[owner]
    material = use.materials[int(use.instance_material[owner])]
    raise UnsupportedInputError(
      instance=instance,
      material=material,
      field="medium",
      message=(
        f"{instance}: material {material!r} bounds a medium (a closed shell); the software GI does not trace "
        f"media across {ctx.nworld} worlds yet. {fix}"
      ),
    )
  if media is not None and not media.rows.vacuum:
    raise UnsupportedInputError(
      instance="world",
      material="world medium",
      field="world medium",
      message=f"the world's medium is not vacuum; the software GI does not trace media across {ctx.nworld} worlds yet. {fix}",
    )
  found_row = _transport_row(ctx)
  if found_row is None:
    return
  instance, material, leaves, why = found_row
  raise UnsupportedInputError(
    instance=instance,
    material=material,
    field="shader graph",
    message=(
      f"{instance}: the shader graph of material {material!r} ({leaves} leaves) needs a continuation of "
      f"its own: {why}; the software GI does not trace it across {ctx.nworld} worlds yet. {fix}"
    ),
  )


def _transport_row(ctx: FrameContext) -> tuple[str, str, int, str] | None:
  """(instance, material, leaves, why) of the first material with a graph whose hits continue one
  ray per leaf (`continuation_modes`): an instance showing it, its name, its leaf count and why
  it continues; None without one."""
  scene = ctx.scene
  if scene.graph is None:
    return None
  program = scene.graph.program
  uses: tuple[GraphUse, ...] = scene._graph_uses  # noqa: SLF001 (the upload's host metadata)
  rows = [m for m, mode in continuation_modes(ctx).items() if mode == Continuation.TRANSPORT and program.has_graph(m)]
  if not rows:
    return None
  m = min(rows)
  use = uses[m]
  first_leaf = int(program.roots[m, ROOT_LEAF])
  bases = program.leaves[first_leaf : first_leaf + use.leaf_count, LEAF_MATERIAL].tolist()
  names = scene.material_use.materials
  shown = scene.material_use.instance_material.tolist()
  instance = scene.material_use.instances[shown.index(m)] if m in shown else "any instance (per-world material)"

  def leaf_with(flag: str) -> str:
    k = next((k for k, b in enumerate(bases) if getattr(uses[b], flag)), None)
    return "a leaf" if k is None else f"leaf {k} ({names[bases[k]]!r})"

  covering, transmitting = _switching_fields(ctx)
  if use.has_medium:
    solid = f"{leaf_with('has_medium')} bounds a medium (solid glass)"
    why = "its volume is a medium" if program.roots[m, ROOT_VOLUME] >= 0 else solid
  elif use.has_dispersion:
    why = f"{leaf_with('has_dispersion')} disperses"
  elif use.has_coverage:
    why = f"{leaf_with('has_coverage')} is partly covered (an alpha below 1, a cutout or a mask)"
  elif covering:
    why = f"{' and '.join(sorted(covering))} (per world or bound) can give it an alpha below 1"
  elif use.has_transmission:
    why = f"{leaf_with('has_transmission')} transmits"
  elif transmitting:
    why = f"{' and '.join(sorted(transmitting))} (per world or bound) can make it transmit"
  else:
    why = f"its {use.leaf_count} leaves each trace their own reflection (reflections are on)"
  return instance, names[m], use.leaf_count, why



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
  IES/textured/linked lights, ray-traced DoF, GI basis, deformables, bundle
  cameras, temporal history/TAA/SVGF, SSS, alpha cutout, world optics,
  `direct`/`indirect`/`shadow`/`motion` AOVs, or `nlight > 16`) fall through to `WavefrontRenderer`.
  """
  eff = ctx.effective
  s = ctx.settings
  bits = ctx.buffers.layout.bits if out_bits is None else out_bits
  if needs_transport(ctx):
    return False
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
  if s.gi.basis or s.svgf_enabled():
    return False
  if ctx.tables.surface_ext is not None:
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
  has_light_grid = eff.culling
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
    or eff.unlit_emission
    or eff.specular_anisotropy
    or eff.fuzz
    or eff.coat_normal_map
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
    if any(t in _SW_FAST_EXOTIC_MESH_TYPES for t in eff.shape_types):
      return False
  return True


# --- Execution tier & Wavefront fallback explainer (zero hot-path overhead) ----------------------

type ExecutionTier = Literal["inline_fast", "inline_rich", "wavefront", "software_fast", "software_rich"]


@final
@dataclasses.dataclass(frozen=True, slots=True)
class DispatchExplanation:
  """Selected execution tier and active gate reasons for a `FrameContext`.

  Attributes:
    backend: active traversal backend (`"optix"` or `"software"`).
    tier: resolved execution tier (`"inline_fast"`, `"inline_rich"`, `"wavefront"`,
      `"software_fast"`, or `"software_rich"`).
    fallback_reasons: every active gate that disqualified inline fast/rich execution (empty unless
      `tier == "wavefront"`).
    rich_reasons: every active feature that promoted execution from `"inline_fast"` /
      `"software_fast"` into `"inline_rich"` / `"software_rich"`.
  """

  backend: str
  tier: ExecutionTier
  fallback_reasons: tuple[str, ...] = ()
  rich_reasons: tuple[str, ...] = ()

  @property
  def is_wavefront_fallback(self) -> bool:
    """Whether the frame fell back to multi-stage Wavefront execution."""
    return self.tier == "wavefront"

  def to_dict(self) -> dict[str, object]:
    """Serialises the dispatch explanation into a JSON-compatible dictionary."""
    return {
      "backend": self.backend,
      "tier": self.tier,
      "is_wavefront_fallback": self.is_wavefront_fallback,
      "fallback_reasons": list(self.fallback_reasons),
      "rich_reasons": list(self.rich_reasons),
    }

  def summary(self) -> str:
    """One-line human-readable tier and fallback summary."""
    if self.fallback_reasons:
      reasons = ", ".join(self.fallback_reasons)
      return f"{self.tier} (backend={self.backend}; wavefront fallback: {reasons})"
    if self.rich_reasons:
      reasons = ", ".join(self.rich_reasons)
      return f"{self.tier} (backend={self.backend}; rich triggers: {reasons})"
    return f"{self.tier} (backend={self.backend})"


def _optix_fallback_reasons(  # noqa: C901, PLR0915 (exhaustive mirror of inline_fast_tier gates)
  ctx: FrameContext,
  *,
  out_bits: int,
  max_rays_per_caster: int,
  n_casters: int,
  has_optix_tracer: bool,
) -> tuple[str, ...]:
  """Collects every active gate in `inline_fast_tier` that disqualifies OptiX inline execution."""
  reasons: list[str] = []
  if not has_optix_tracer:
    reasons.append("no_optix_tracer")
  if ctx.scene.graph is not None and (ctx.effective.any_rgb or out_bits & _RICH_EXTRA_AOV_BITS):
    reasons.append("node_graphs")
  eff = ctx.effective
  s = ctx.settings
  if ctx.camera_model == primary.BUNDLE:
    reasons.append("bundle_camera")
  has_flex = ctx.scene.deformables.count > 0
  if has_flex and any(int(d) == 1 for d in ctx.scene.deformables.dim):
    reasons.append("flex_1d_curves")
  if eff.world_optics:
    reasons.append("world_optics")
  if (out_bits & _INLINE_SPLIT_AOV_BITS) != 0:
    split_names: list[str] = []
    if out_bits & OUT_DIRECT:
      split_names.append("direct")
    if out_bits & OUT_INDIRECT:
      split_names.append("indirect")
    if out_bits & OUT_SHADOW:
      split_names.append("shadow")
    reasons.append(f"split_lighting_aovs ({','.join(split_names)})")

  has_motion = ctx.history is not None or eff.motion
  if not eff.any_rgb:
    if has_motion:
      reasons.append("geometry_only_motion")
    if s.aa.spp != 1:
      reasons.append(f"geometry_only_spp (spp={s.aa.spp})")
    return tuple(reasons)

  if s.aa.spp < 1:
    reasons.append(f"invalid_spp (spp={s.aa.spp})")
  if s.post.sss_strength > 0.0:
    reasons.append("sss")
  has_dof_ray = s.post.dof_mode == "ray" and s.post.dof_aperture > 0.0
  if s.svgf_enabled() and (has_dof_ray or not has_motion):
    reasons.append("svgf")
  if has_motion and s.aa.spp > 1:
    reasons.append("motion_multi_spp")
  if s.gi.basis:
    reasons.append("gi_basis")
  if not eff.unlit and s.reflections.enabled:
    if s.reflections.mode != "dominant":
      reasons.append(f"reflections_mode ({s.reflections.mode})")
    if s.reflections.shadows not in ("off", "sun"):
      reasons.append(f"reflections_shadows ({s.reflections.shadows})")
  if eff.glossy > 1:
    reasons.append(f"glossy_bounces ({eff.glossy})")
  if eff.reflection_shadows > 1:
    reasons.append("reflection_shadows_all")
  has_light_grid = not eff.unlit and eff.culling
  has_light_bvh = not eff.unlit and ctx.light_bvh is not None
  if not eff.unlit and ctx.scene.nlight > thin_fast_programs.MAX_FAST_LIGHTS and not has_light_grid and not has_light_bvh:
    reasons.append(f"light_count (nlight={ctx.scene.nlight} > {thin_fast_programs.MAX_FAST_LIGHTS}, no light_grid/bvh)")
  if (
    not eff.unlit
    and (
      eff.light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
      or eff.hit_light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
    )
    and (has_light_grid or has_light_bvh or ctx.scene.nlight > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX)
  ):
    reasons.append(
      f"light_cap (cap={eff.light_cap}, hit_cap={eff.hit_light_cap} > {thin_fast_rich_programs.RICH_LIGHT_CAP_MAX})"
    )
  if eff.fog:
    reasons.append("fog")
  if eff.fuzz:
    reasons.append("fuzz")
  if eff.specular_anisotropy:
    reasons.append("specular_anisotropy")
  if eff.layered_maps:
    reasons.append("layered_maps")
  if eff.diffuse_roughness_map:
    reasons.append("diffuse_roughness_map")
  if eff.unlit_emission:
    reasons.append("unlit_emission")
  if eff.area_lights and s.shadows.area_rays > 0:
    reasons.append(f"area_shadow_rays ({s.shadows.area_rays})")
  if eff.textured_lights:
    reasons.append("textured_lights")
  if eff.shadows and eff.budget > thin_fast_programs.FAST_SHADOW_BUDGET_MAX:
    reasons.append(f"shadow_budget (casters={n_casters} > max={eff.budget})")
  if eff.shadow_samples > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES:
    reasons.append(f"shadow_samples ({eff.shadow_samples} > {thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES})")
  if max_rays_per_caster > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES:
    reasons.append(
      f"max_rays_per_caster ({max_rays_per_caster} > {thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES})"
    )
  if ctx.tables.surface_ext is not None:
    reasons.append("surface_ext")

  has_full_glass = eff.transmissive or eff.refraction or eff.glass_shapes or eff.world_optics
  has_glass = has_full_glass or eff.transparency
  if s.aa.spp > 1 and has_glass:
    reasons.append("multi_spp_glass")
  return tuple(reasons)


def _optix_rich_reasons(  # noqa: C901, PLR0915 (exhaustive mirror of inline_fast_tier rich triggers)
  ctx: FrameContext,
  *,
  out_bits: int,
  has_reflective: bool,
  max_rays_per_caster: int,
) -> tuple[str, ...]:
  """Collects every active trigger that routes OptiX inline execution to `inline_rich`."""
  eff = ctx.effective
  s = ctx.settings
  reasons: list[str] = []
  is_dist = ctx.camera_model == primary.DISTORTION
  has_extra_aovs = (out_bits & _RICH_EXTRA_AOV_BITS) != 0
  has_motion = ctx.history is not None or eff.motion
  has_cutout = eff.alpha_cutout or eff.opacity_map
  has_ray_rs = s.sensor.ray_rolling_shutter and s.sensor.rolling_shutter > 0.0
  has_dof_ray = s.post.dof_mode == "ray" and s.post.dof_aperture > 0.0

  if is_dist:
    reasons.append("distortion_camera")
  if has_extra_aovs:
    reasons.append("extra_aovs")
  if has_cutout:
    reasons.append("alpha_cutout")
  if has_ray_rs:
    reasons.append("ray_rolling_shutter")
  if has_dof_ray:
    reasons.append("ray_dof")
  if not eff.any_rgb:
    return tuple(reasons)

  if s.aa.spp > 1:
    reasons.append(f"multi_spp (spp={s.aa.spp})")
  has_full_glass = eff.transmissive or eff.refraction or eff.glass_shapes or eff.world_optics
  if has_full_glass:
    reasons.append("glass_transmission")
  if eff.shadows and (eff.translucent_shadows or eff.tinted_shadows):
    reasons.append("translucent_shadows")
  if eff.glossy > 0 and has_reflective:
    reasons.append("reflections")
  if eff.area_lights:
    reasons.append("area_lights")
  if eff.visible_lights and s.lighting.visible_lights:
    reasons.append("visible_lights")
  if eff.specular_weight:
    reasons.append("specular_weight")
  if eff.diffuse_roughness:
    reasons.append("diffuse_roughness")
  if not eff.unlit:
    if eff.ies:
      reasons.append("ies_profiles")
    if eff.culling:
      reasons.append("light_grid")
    if ctx.light_bvh is not None:
      reasons.append("light_bvh")
    if eff.light_linking or ctx.tables.linking_active:
      reasons.append("light_linking")
    if 0 < eff.light_cap < ctx.scene.nlight:
      reasons.append(f"light_cap ({eff.light_cap}/{ctx.scene.nlight})")
  if eff.light_panels:
    reasons.append("light_panels")
  if eff.textures and eff.anisotropy > 1:
    reasons.append(f"anisotropic_textures ({eff.anisotropy}x)")
  if eff.coat_normal_map:
    reasons.append("coat_normal_map")
  if eff.flex_materials:
    reasons.append("flex_materials")
  soft_casters = _derive_scene_caps(ctx, _cached_static_scene_caps(ctx)).has_soft_casters
  if eff.shadows and soft_casters and (eff.shadow_samples > 1 or max_rays_per_caster > 1 or s.soft_shadow_filter()):
    reasons.append(f"soft_shadows (filter={s.shadows.filter}, samples={eff.shadow_samples})")
  if has_motion:
    reasons.append("taa_or_motion")
  return tuple(reasons)


def _software_fallback_reasons(  # noqa: C901, PLR0915 (exhaustive mirror of can_use_sw_inline_fast gates)
  ctx: FrameContext,
  *,
  out_bits: int,
  n_casters: int,
  has_reflective: bool,
  max_rays_per_caster: int,
) -> tuple[str, ...]:
  """Collects every active gate in `can_use_sw_inline_fast` that disqualifies software inline."""
  eff = ctx.effective
  s = ctx.settings
  reasons: list[str] = []
  if needs_transport(ctx):
    reasons.append("software_transport")
  if ctx.scene.deformables.count > 0:
    reasons.append("deformables")
  if s.post.dof_mode == "ray" and s.post.dof_aperture > 0.0:
    reasons.append("ray_dof")
  if s.sensor.ray_rolling_shutter and s.sensor.rolling_shutter > 0.0:
    reasons.append("ray_rolling_shutter")
  if eff.any_rgb and eff.unlit:
    reasons.append("unlit")
  if not eff.any_rgb and (out_bits & (OUT_DEPTH | OUT_SEG | OUT_RICH_AOVS)) == 0:
    reasons.append("unsupported_geometry_only_outputs")
  if s.aa.spp < 1:
    reasons.append(f"invalid_spp (spp={s.aa.spp})")
  if ctx.camera_model not in (primary.PINHOLE, primary.DISTORTION):
    reasons.append("bundle_camera")
  if s.gi.basis:
    reasons.append("gi_basis")
  if s.svgf_enabled():
    reasons.append("svgf")
  if ctx.tables.surface_ext is not None:
    reasons.append("surface_ext")
  if s.post.sss_strength > 0.0:
    reasons.append("sss")
  if (out_bits & (OUT_DIRECT | OUT_INDIRECT | OUT_SHADOW)) != 0:
    reasons.append("split_lighting_aovs")
  has_motion = ctx.history is not None or eff.motion
  if has_motion and (s.aa.spp > 1 or not eff.any_rgb or ctx.history is None):
    reasons.append("unsupported_motion_mode")
  if (out_bits & OUT_FLOW_STATUS) != 0 and ctx.history is None:
    reasons.append("flow_status_without_history")
  if eff.alpha_cutout or eff.opacity_map:
    reasons.append("alpha_cutout")
  if eff.world_optics:
    reasons.append("world_optics")
  if not eff.any_rgb:
    return tuple(reasons)

  has_light_grid = eff.culling
  if ctx.scene.nlight > SW_FAST_MAX_LIGHTS and not has_light_grid:
    reasons.append(f"light_count (nlight={ctx.scene.nlight} > {SW_FAST_MAX_LIGHTS}, no light_grid)")
  if (
    eff.light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
    or eff.hit_light_cap > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX
  ) and (has_light_grid or ctx.scene.nlight > thin_fast_rich_programs.RICH_LIGHT_CAP_MAX):
    reasons.append(
      f"light_cap (cap={eff.light_cap}, hit_cap={eff.hit_light_cap} > {thin_fast_rich_programs.RICH_LIGHT_CAP_MAX})"
    )
  if ctx.light_bvh is not None:
    reasons.append("light_bvh")
  if ctx.tables.linking_active or eff.light_linking:
    reasons.append("light_linking")
  if s.shadows.area_rays > 0:
    reasons.append(f"area_shadow_rays ({s.shadows.area_rays})")
  if s.shadow_temporal_compaction():
    reasons.append("shadow_temporal_compaction")
  if eff.fog:
    reasons.append("fog")
  if eff.ies:
    reasons.append("ies_profiles")
  if eff.textured_lights:
    reasons.append("textured_lights")
  if eff.diffuse_roughness_map:
    reasons.append("diffuse_roughness_map")
  if eff.unlit_emission:
    reasons.append("unlit_emission")
  if eff.specular_anisotropy:
    reasons.append("specular_anisotropy")
  if eff.fuzz:
    reasons.append("fuzz")
  if eff.coat_normal_map:
    reasons.append("coat_normal_map")
  if eff.layered_maps:
    reasons.append("layered_maps")
  if eff.glossy > 1:
    reasons.append(f"glossy_bounces ({eff.glossy})")
  if eff.reflection_shadows > 1:
    reasons.append("reflection_shadows_all")
  if eff.shadows and eff.budget > 0:
    reasons.append(f"shadow_budget (casters={n_casters} > max={eff.budget})")
  if eff.shadow_samples > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES:
    reasons.append(f"shadow_samples ({eff.shadow_samples} > {thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES})")
  if s.reflections.enabled:
    if s.reflections.mode != "dominant":
      reasons.append(f"reflections_mode ({s.reflections.mode})")
    if s.reflections.shadows not in ("off", "sun"):
      reasons.append(f"reflections_shadows ({s.reflections.shadows})")
  if eff.shadows and n_casters > 0 and max_rays_per_caster > thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES:
    reasons.append(
      f"max_rays_per_caster ({max_rays_per_caster} > {thin_fast_rich_programs.RICH_MAX_SHADOW_SAMPLES})"
    )
  mode, _, _ = sw_fast_mode(ctx, has_reflective=has_reflective, out_bits=out_bits)
  if mode in ("refl", "glass") and any(t in _SW_FAST_EXOTIC_MESH_TYPES for t in eff.shape_types):
    reasons.append("sw_rich_exotic_shapes")
  return tuple(reasons)


def explain_fallback(
  ctx: FrameContext,
  *,
  backend: str | None = None,
  out_bits: int | None = None,
  has_reflective: bool | None = None,
  max_rays_per_caster: int | None = None,
  has_optix_tracer: bool | None = None,
) -> tuple[str, ...]:
  """Returns the exact list of active gates disqualifying inline fast/rich execution for `ctx`.

  An empty tuple means `ctx` runs on an inline fast/rich tier without falling back to Wavefront.
  """
  return explain_dispatch(
    ctx,
    backend=backend,
    out_bits=out_bits,
    has_reflective=has_reflective,
    max_rays_per_caster=max_rays_per_caster,
    has_optix_tracer=has_optix_tracer,
  ).fallback_reasons


def explain_dispatch(
  ctx: FrameContext,
  *,
  backend: str | None = None,
  out_bits: int | None = None,
  has_reflective: bool | None = None,
  max_rays_per_caster: int | None = None,
  has_optix_tracer: bool | None = None,
) -> DispatchExplanation:
  """Classifies `ctx`'s execution tier (`inline_fast`, `inline_rich`, `wavefront`, `software_fast`,
  or `software_rich`) and returns every active fallback or rich-tier trigger reason."""
  active_backend = ctx.effective.traversal if backend is None else backend
  bits = ctx.buffers.layout.bits if out_bits is None else out_bits
  caps = _derive_scene_caps(ctx, _cached_static_scene_caps(ctx))
  refl = caps.has_reflective if has_reflective is None else has_reflective
  max_rays = caps.max_rays_per_caster if max_rays_per_caster is None else max_rays_per_caster

  if active_backend == "optix":
    use_optix = True if has_optix_tracer is None else has_optix_tracer
    raw_tier = inline_fast_tier(
      ctx,
      out_bits=bits,
      has_reflective=refl,
      max_rays_per_caster=max_rays,
      has_optix_tracer=use_optix,
    )
    if raw_tier == "none":
      fb = _optix_fallback_reasons(
        ctx,
        out_bits=bits,
        max_rays_per_caster=max_rays,
        n_casters=caps.n_casters,
        has_optix_tracer=use_optix,
      )
      return DispatchExplanation(backend="optix", tier="wavefront", fallback_reasons=fb)
    if raw_tier == "rich":
      rr = _optix_rich_reasons(ctx, out_bits=bits, has_reflective=refl, max_rays_per_caster=max_rays)
      return DispatchExplanation(backend="optix", tier="inline_rich", rich_reasons=rr)
    return DispatchExplanation(backend="optix", tier="inline_fast")

  sw_ok = can_use_sw_inline_fast(ctx, caps=caps, out_bits=bits)
  if not sw_ok:
    fb = _software_fallback_reasons(
      ctx,
      out_bits=bits,
      n_casters=caps.n_casters,
      has_reflective=refl,
      max_rays_per_caster=max_rays,
    )
    return DispatchExplanation(backend=active_backend, tier="wavefront", fallback_reasons=fb)
  mode, _, _ = sw_fast_mode(ctx, has_reflective=refl, out_bits=bits)
  if mode == "core":
    return DispatchExplanation(backend=active_backend, tier="software_fast")
  return DispatchExplanation(backend=active_backend, tier="software_rich", rich_reasons=(f"sw_mode={mode}",))
