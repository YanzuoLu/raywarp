"""Zero-recompile single-pass software inline fast path (`thin_fast_software`) for non-RTX GPUs
(A100, H100, H200, Blackwell datacenter, Jetson Orin/Thor, A10G/L4 software mode) and multi-core
CPUs.

Core module compiles at most 3 ultra-lean 1-SPP pinhole opaque kernels (`@functools.cache`, ZERO
`for sy/sx` loop, ZERO scene/setting specialization, 0.0 s recompile across scenes, resolutions,
`nworld`, cameras, outputs, and domain randomization):
- `sw_fast_pbr_prims`: untextured primitive-only (`PLANE/SPHERE/CAPSULE/BOX/ELLIPSOID/CYLINDER`)
  1-SPP opaque pinhole PBR + cheap inline clearcoat + GI + IBL + direct punctual lights + inline
  hard shadows + direct RGBA/RGB8/CHW8/CHW16/HDR or deferred-HDR auto-exposure + optional depth/seg
  (also early-returns cleanly on geometry-only `depth`/`seg` frames)
- `sw_fast_pbr_mesh`: untextured all-non-flex shapes (primitives + `MESH/SDF/HFIELD`)
- `sw_fast_pbr_tex`: all-non-flex shapes + `anisotropy=1` native `tex2DLod` textures & vertex colors

Rich features (`aa.spp > 1` 1-thread-per-sample kernels, `BALANCED` 1-bounce reflections,
`QUALITY` glass/translucent layers + tinted shadows, inline extra AOVs, and `distortion`/`fisheye`
cameras) live in the separate LAZY module `thin_fast_software_rich.py`, which is never imported or
compiled for core 1-SPP `FAST` workloads.

Key performance architecture:
- 1 single kernel launch per frame on 1-SPP (0 `VisBuffer`, 0 `ShadowBatch`, 0 `ReflectQueue`, 0
  `finalize` pass -> 4 B/px DRAM traffic instead of 232.6 B/px)
- HDR write elimination: skips `store_hdr` whenever `OUT_HDR` is off
- `block_dim=64`, unconstrained registers (`cuda_max_registers=None`, avoiding BVH inner-loop
  spills), unordered traversal (`ordered=False`) using 1 compact 6,400 B shared-memory BVH stack
- Single-site `bsdf_eval` (headlight folded into the punctual loop) and single-site display exit
  to minimize SASS instruction footprint and register spills (`128 B` stack on `prims`)
- 8x4 warp-coherent 2D pixel tile dispatch with Barrett shift-multiply (zero `idiv` overhead)
- Multi-core CPU `launch_bands` fan-out
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Final, Literal, final

import warp as wp

from raywarp._base.types import RenderOrder
from raywarp.core.build.variants import tiers
from raywarp.core.kernels import ambient, first_hit, lighting
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_ALPHA,
  OUT_ANY_COLOR,
  OUT_DEPTH,
  OUT_EMISSION,
  OUT_HDR,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_ROUGHNESS,
  OUT_SEG,
  put1,
  put3,
)
from raywarp.core.kernels.abi.rays import Hit, SoftwareGeometry
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, u32s
from raywarp.core.kernels.abi.tables import emission_radiance, exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.surface import coat_emission
from raywarp.core.kernels.wf_common import (
  CAM_DISTORTION,
  CAM_PINHOLE,
  THIN_TINTED_SHADOWS,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  WavefrontGeo,
  _finite_shadow_ray,
  shading_outputs,
)
from raywarp.core.pipeline.platform.device import device_caps, launch_bands
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace import frame_structs
from raywarp.core.trace.accel import packed, query
from raywarp.core.trace.optix.thin_software import (
  _SW_FAST_ALL_SHAPES,
  _SW_FAST_EXOTIC_MESH_TYPES,
  _SW_FAST_MESH_FEATURES,
  _SW_FAST_MESH_SHAPES,
  _SW_FAST_MESH_TYPES,
  _SW_FAST_PRIM_SHAPES,
  _SW_FAST_PRIMS_FEATURES,
  _SW_FAST_SHARED_TREES,
  _SW_FAST_TEX_FEATURES,
  _SW_FAST_TREES,
  OUT_RICH_AOVS,
  SW_FAST_BLOCK_DIM,
  SW_FAST_MAX_REGISTERS,
  FastSwDispatch,
  FastSwGeo,
  _barrett_div,
  _record_sw_fast_compile,
  _sw_fast_module_options,
)
from raywarp.core.trace.optix.thin_software import (
  SW_FAST_MAX_LIGHTS as SW_FAST_MAX_LIGHTS,
)
from raywarp.core.trace.optix.thin_software import (
  reset_sw_fast_compile_count as reset_sw_fast_compile_count,
)
from raywarp.core.trace.optix.thin_software import (
  sw_fast_compile_count as sw_fast_compile_count,
)
from raywarp.core.trace.rays import camera, primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.context import FrameContext

wp.set_module_options(dict(WF_MODULE_OPTIONS))

_SW_FAST_CPU_BAND: Final = 1024
_SW_FAST_CPU_BANDS_PER_CORE: Final = 4
_SHADING_AOV_BITS: Final = shading_outputs(WAVEFRONT_FEATURES)

type SwFastMode = Literal["core", "aov", "spp", "refl", "glass"]


def sw_fast_mode(
  ctx: FrameContext,
  *,
  has_reflective: bool | None = None,
  out_bits: int | None = None,
) -> tuple[SwFastMode, bool, bool]:
  """Selects `(mode, textures, has_meshes)` for `ctx` across core and lazy rich kernels.

  Modes:
  - `("core", tex, mesh)`: lean 1-SPP pinhole opaque (or geometry-only `depth`/`seg`) in core module
  - `("aov", True, True)`: lean 1-SPP no-refl/no-glass AOVs and/or `distortion` camera in `rich`
  - `("spp", tex, mesh)`: 1-thread-per-sample `aa.spp > 1` opaque pinhole in lazy `rich` module
  - `("refl", True, True)`: 1-bounce reflections, LTC area lights, `specular_weight` /
    `diffuse_roughness`, and/or `spp > 1` AOVs/`distortion` camera in `rich`
  - `("glass", True, True)`: translucent/glass layers + refraction + tinted shadows + LTC area
    lights in `rich`
  """
  eff = ctx.effective
  bits = ctx.buffers.layout.bits if out_bits is None else out_bits
  has_rich_aovs = bool(bits & OUT_RICH_AOVS)
  has_distortion = ctx.camera_model != primary.PINHOLE
  has_motion = ctx.history is not None or eff.motion
  has_vis_lights = bool(eff.visible_lights and ctx.settings.lighting.visible_lights)
  has_flex = ctx.scene.deformables.count > 0
  has_light_grid = bool(eff.culling) or (0 < eff.light_cap < ctx.scene.nlight) or (ctx.scene.nlight > SW_FAST_MAX_LIGHTS)
  has_light_panels = bool(eff.light_panels)
  has_soft_shadows = bool(eff.shadows and (eff.shadow_samples > 1 or ctx.settings.soft_shadow_filter()))
  shape_set = set(eff.shape_types)
  has_exotic_mesh = bool(shape_set & _SW_FAST_EXOTIC_MESH_TYPES)
  use_tex = eff.textures or eff.vertex_colors or has_exotic_mesh
  has_meshes = True if use_tex else bool(shape_set & _SW_FAST_MESH_TYPES)
  if not eff.any_rgb:
    if has_flex:
      return "refl", True, True
    if has_rich_aovs or has_distortion:
      return "aov", True, True
    return "core", has_exotic_mesh, has_meshes
  has_glass = (
    eff.transparency
    or eff.transmissive
    or eff.refraction
    or eff.glass_shapes
    or eff.translucent_shadows
    or eff.tinted_shadows
  )
  if has_glass:
    return "glass", use_tex, has_meshes
  use_refl = (eff.glossy > 0 or eff.reflection) if has_reflective is None else (has_reflective or eff.reflection)
  if (
    use_refl
    or eff.area_lights
    or eff.specular_weight
    or eff.diffuse_roughness
    or has_flex
    or has_light_grid
    or has_light_panels
    or has_soft_shadows
  ):
    return "refl", use_tex, has_meshes
  if has_rich_aovs or has_distortion or has_motion or has_vis_lights:
    if ctx.settings.aa.spp > 1:
      return "refl", use_tex, has_meshes
    return "aov", True, True
  if ctx.settings.aa.spp > 1:
    return "spp", use_tex, has_meshes
  return "core", use_tex, has_meshes


def _barrett_u32(d: int) -> tuple[int, int]:
  """Returns exact `(mul, shift)` so `(uint64(n) * mul) >> shift == n // d` for `0 <= n < 2**31`."""
  if d <= 1:
    return 1, 0
  s = (d - 1).bit_length()
  shift = 31 + s
  mul = ((1 << shift) + d - 1) // d
  return mul, shift


def _is_lean_shared_core(ctx: FrameContext) -> bool:
  """Whether `ctx` qualifies for the lean single-tree shared-BVH non-GI/non-IBL 1-SPP core kernel
  (zero GI/IBL/world-tree/planes register bloat; same kernel serves uncoated, clearcoat, depth,
  seg, HDR, and all `nworld`/resolutions with 0 recompiles)."""
  eff = ctx.effective
  sw = ctx.software
  bvh = sw.bvh
  # `shared_bvh_id` is built lazily on first `refit()`, so check `bvh_id == 0` (matching
  # `eff.shared and not eff.world_tree`) so warmup and first frame select the exact same kernel.
  bvh_ok = bvh is None or bvh.bvh_id == 0
  return (
    not eff.gi
    and not eff.env_lit
    and not eff.env_background
    and not eff.two_sided
    and eff.backface_culling
    and eff.planes == 0
    and not eff.world_tree
    and eff.shared
    and eff.compact_poses
    and not eff.visibility
    and bvh_ok
  )


# Maximum sample threads per 2-pass reflection chunk (caps compacted `SwReflQueue` VRAM to
# ~320 MiB on 512-world scenes while keeping 16w/1w single-chunk and 64w at 4 chunks).
_SW_REFL_CHUNK_THREADS: Final = 4_194_304
# Fixed grid-stride thread count for Pass 2 (`sw_fast_pbr_refl_bounce*`): 512 blocks x 256 threads
# saturates all 132 H200 SMs while remaining 100% CUDA-graph safe (no host sync on `rq.count`).
_SW_REFL_BOUNCE_STRIDE: Final = 131_072


def _sw_aov_spec(ctx: FrameContext | None) -> dict[str, bool]:
  """2-variant specialization (`iso` / `aniso`) for `sw_fast_pbr_aov`."""
  if ctx is None:
    return {"aniso": False}
  eff = ctx.effective
  return {"aniso": bool(eff.textures and eff.anisotropy > 1)}


def _sw_refl_spec(ctx: FrameContext | None, *, out_bits: int | None = None) -> dict[str, bool]:
  """3-variant uber spec (`notex` / `tex` / `tex_aniso`) for Pass 1 `sw_fast_pbr_refl*`."""
  del out_bits
  if ctx is None:
    return {"textures": True, "aniso": False}
  eff = ctx.effective
  use_tex = bool(eff.textures or eff.vertex_colors)
  return {
    "textures": use_tex,
    "aniso": bool(use_tex and eff.textures and eff.anisotropy > 1),
  }


def _sw_bounce_spec(ctx: FrameContext | None, *, glass: bool, use_accum: bool) -> dict[str, bool]:
  """3-variant uber spec (`notex` / `tex` / `glass`) for Pass 2 `sw_fast_pbr_refl_bounce*`."""
  del use_accum
  if glass:
    return {"textures": True, "glass": True}
  if ctx is None:
    return {"textures": True, "glass": False}
  eff = ctx.effective
  use_tex = bool(eff.textures or eff.vertex_colors)
  return {"textures": use_tex, "glass": False}


def _sw_glass_spec(ctx: FrameContext | None, *, out_bits: int | None = None) -> dict[str, bool]:
  """2-variant uber specialization (`notex` / `tex`) for Pass 1 `sw_fast_pbr_glass*`."""
  del out_bits
  if ctx is None:
    return {"textures": False}
  eff = ctx.effective
  return {"textures": bool(eff.textures or eff.vertex_colors)}


@wp.func(inline=True)
def _decode_tiled_xy(
  disp: FastSwDispatch,
  tile_global: int,
  lane: int,
) -> tuple[int, int, int, int]:
  """Decodes a warp-coherent 8x4 pixel tile index + lane into `(unit, camid, px, py)`."""
  uc = _barrett_div(tile_global, disp.inv_tpw_mul, disp.inv_tpw_shift)
  tile_in_world = tile_global - uc * disp.tiles_per_world
  if disp.tile_ncam > 1:
    unit = _barrett_div(uc, disp.inv_ncam_mul, disp.inv_ncam_shift)
    camid = uc - unit * disp.tile_ncam
  else:
    unit = uc
    camid = 0
  ty = _barrett_div(tile_in_world, disp.inv_tx_mul, disp.inv_tx_shift)
  tx = tile_in_world - ty * disp.tiles_x
  px = (tx << 3) + (lane & 7)
  py = (ty << 2) + (lane >> 3)
  return unit, camid, px, py


@wp.func(inline=True)
def _write_rich_surface_aovs(
  # Out:
  out: OutputArrays,
  # In:
  worldid: int,
  adr: int,
  albedo: wp.vec3,
  normal: wp.vec3,
  roughness: float,
  metallic: float,
  emitted: wp.vec3,
):
  """Writes immediate primary surface AOVs (`albedo`, shading `normal`, `roughness`, `metallic`,
  `emission`) gated by `out.bits`."""
  bits, half = out.bits, out.half
  if out_on(bits, wp.static(OUT_ALBEDO)):
    put3(out, out_half(half, wp.static(OUT_ALBEDO)), out.table.albedo, out.table.albedo16, worldid, adr, albedo)
  if out_on(bits, wp.static(OUT_NORMAL)):
    put3(out, out_half(half, wp.static(OUT_NORMAL)), out.table.normal, out.table.normal16, worldid, adr, normal)
  if out_on(bits, wp.static(OUT_ROUGHNESS)):
    put1(
      out,
      out_half(half, wp.static(OUT_ROUGHNESS)),
      out.table.roughness,
      out.table.roughness16,
      worldid,
      adr,
      roughness,
    )
  if out_on(bits, wp.static(OUT_METALLIC)):
    put1(
      out,
      out_half(half, wp.static(OUT_METALLIC)),
      out.table.metallic,
      out.table.metallic16,
      worldid,
      adr,
      metallic,
    )
  if out_on(bits, wp.static(OUT_EMISSION)):
    put3(
      out, out_half(half, wp.static(OUT_EMISSION)), out.table.emission, out.table.emission16, worldid, adr, emitted
    )


@wp.func(inline=True)
def _sw_apply_taa_jitter(cams: Cameras, disp: FastSwDispatch, worldid: int, pix: camera.Pixel) -> camera.Pixel:
  """Applies per-world Halton TAA sub-pixel jitter when `disp.jitter_ptr` is set."""
  if disp.jitter_ptr != wp.uint64(0) and pix.want_rgb:
    pix.jitter = wp.array(ptr=disp.jitter_ptr, dtype=wp.vec2, shape=(cams.camera_pos.shape[0],))[worldid]
  return pix


@wp.func(inline=True)
def _sw_store_primary_vis(cams: Cameras, disp: FastSwDispatch, worldid: int, adr: int, hit: Hit):
  """Stores primary `(instance_id, dist)` for `write_rich_motion` when TAA/motion is active."""
  if disp.vis_inst_ptr != wp.uint64(0):
    n_slots = cams.camera_pos.shape[0] * disp.nray
    slot = worldid * disp.nray + adr
    wp.array(ptr=disp.vis_inst_ptr, dtype=wp.int32, shape=(n_slots,))[slot] = hit.instance_id
    wp.array(ptr=disp.vis_t_ptr, dtype=wp.float32, shape=(n_slots,))[slot] = hit.dist


@functools.cache
def _make_sw_fast_pbr_cached(  # noqa: C901, PLR0915 (single-pass inline software PBR kernel factory)
  *,
  textures: bool,
  has_meshes: bool,
  lean_shared: bool = False,
  has_exotic: bool = False,
  clearcoat: bool = True,
  aniso: bool = False,
  aov: bool = False,
) -> wp.Kernel:
  """Cached factory for the fixed lean 1-SPP inline software PBR kernels (`aov=False` core,
  `aov=True` inline extra AOVs + distortion/fisheye + TAA + visible area lights)."""
  _record_sw_fast_compile()
  lean = lean_shared and not aov
  use_aniso = (textures or aov) and aniso
  if aov:
    f = dataclasses.replace(_SW_FAST_TEX_FEATURES, anisotropy=toggles.TAPS_CAPACITY if use_aniso else 1)
    shapes = _SW_FAST_ALL_SHAPES
    k_name = "sw_fast_pbr_aov_aniso" if use_aniso else "sw_fast_pbr_aov"
    use_ordered = False
  elif textures:
    f = _SW_FAST_TEX_FEATURES
    if use_aniso:
      f = dataclasses.replace(f, anisotropy=toggles.TAPS_CAPACITY)
    aniso_sfx = "_aniso" if use_aniso else ""
    if has_exotic:
      shapes = _SW_FAST_ALL_SHAPES
      k_name = f"sw_fast_pbr_tex_exotic{aniso_sfx}"
      use_ordered = False
    else:
      shapes = _SW_FAST_MESH_SHAPES if has_meshes else _SW_FAST_PRIM_SHAPES
      f = dataclasses.replace(f, shape_types=shapes, clearcoat=clearcoat, coat_normal=clearcoat)
      suffix = ("_m" if has_meshes else "_p") + ("" if clearcoat else "_nc") + aniso_sfx
      if lean:
        k_name = f"sw_fast_pbr_tex_fast{suffix}"
      else:
        k_name = "sw_fast_pbr_tex" if (has_meshes and clearcoat and not use_aniso) else f"sw_fast_pbr_tex{suffix}"
      use_ordered = has_meshes
  elif has_meshes:
    f = _SW_FAST_MESH_FEATURES
    k_name = "sw_fast_pbr_mesh_fast" if lean else "sw_fast_pbr_mesh"
    shapes = _SW_FAST_MESH_SHAPES
    use_ordered = True
  else:
    f = _SW_FAST_PRIMS_FEATURES
    k_name = "sw_fast_pbr_prims_fast" if lean else "sw_fast_pbr_prims"
    shapes = _SW_FAST_PRIM_SHAPES
    use_ordered = False

  if lean:
    f = dataclasses.replace(f, gi=False, env_lit=False, env_background=False)
    closest_fn, any_fn = query.make_trace(
      types=shapes,
      cull_backfaces=True,
      ordered=use_ordered,
      trees=_SW_FAST_SHARED_TREES,
      two_sided=False,
      counted=False,
      alpha=None,
      switches=0,
      bound=0,
      world_optics=False,
    )
  else:
    closest_fn, any_fn = query.make_trace(
      types=shapes,
      cull_backfaces=True,
      ordered=use_ordered,
      trees=_SW_FAST_TREES,
      two_sided=True,
      counted=False,
      alpha=None,
      switches=toggles.BACKFACE_CULLING,
      bound=toggles.GEO_ALL | toggles.SCENE_TWO_SIDED,
      world_optics=False,
    )
  closest = query.widen(closest_fn)
  any_hit = query.widen(any_fn)
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, dist_cone = primary.make_camera_rays(primary.DISTORTION) if aov else (pinhole_ray, pinhole_cone)
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  layered_ambient = ambient.make_layered_ambient(f)
  write_hit = first_hit.make_write_hit(f) if aov else None
  bg_fn = make_background(f)
  bsdf_eval = lighting.make_bsdf_eval(f)
  relative_emission = material.make_relative_emission(f)
  display_fn = make_display(graded=False)
  # Full O3 optimization (optimization_level=None) eliminates 406 PTX st.local spills in `tex`.
  mod_opts = _sw_fast_module_options()

  @wp.kernel(
    name=k_name,
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=SW_FAST_MAX_REGISTERS,
    module_options=mod_opts,
  )
  @concrete(geo=FastSwGeo)
  def sw_fast_pbr(  # noqa: C901, PLR0915 (single-pass 1-SPP inline software PBR kernel)
    # Model:
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    disp: FastSwDispatch,
    start_offset: int,
    # Out:
    out: OutputArrays,
  ):
    """Single-pass 1-SPP inline software BVH trace + opaque PBR + clearcoat + GI + shadows."""
    slot = start_offset + wp.tid()
    if slot >= disp.total_threads:
      return

    pix = camera.Pixel()
    pix.camid = -1
    worldid = int(-1)
    use_tiled = disp.single_cam != 0
    if wp.static(not aov):
      use_tiled = use_tiled and cams.order[0][0] == wp.static(int(RenderOrder.TILED))
    if use_tiled:
      unit, camid, px, py = _decode_tiled_xy(disp, slot >> 5, slot & 31)
      if px >= disp.width or py >= disp.height:
        return
      worldid = camera.launch_world(cams, unit)
      if worldid < 0:
        return
      pix = camera.pixel_at(cams, out, True, worldid, camid, px, py)
      want_any = pix.want_rgb or pix.want_depth or pix.want_seg
      if wp.static(aov):
        want_any = want_any or out_on(out.bits, wp.static(OUT_RICH_AOVS))
      if not want_any:
        return
    else:
      if wp.static(not aov):
        if slot >= disp.nunit * disp.nray:
          return
      unit = _barrett_div(slot, disp.inv_nray_mul, disp.inv_nray_shift)
      rayid = slot - unit * disp.nray
      worldid, rayid = camera.launch_ids(cams, disp.nunit, unit, rayid)
      if worldid < 0:
        return
      if wp.static(aov):
        loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
        if loc[0] == -1:
          return
        pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
        if (
          not pix.want_rgb
          and not pix.want_depth
          and not pix.want_seg
          and not out_on(out.bits, wp.static(OUT_RICH_AOVS))
        ):
          return
      else:
        pix = camera.setup_pixel(cams, out, True, worldid, rayid)
        if pix.camid == -1:
          return

    if wp.static(aov):
      pix = _sw_apply_taa_jitter(cams, disp, worldid, pix)
      if disp.cam_model == wp.static(CAM_DISTORTION):
        origin, direction, max_dist, depth_axis = dist_ray(cams, pix, 1, 0, 0)
      else:
        origin, direction, max_dist, depth_axis = pinhole_ray(cams, pix, 1, 0, 0)
    else:
      origin, direction, max_dist, depth_axis = pinhole_ray(cams, pix, 1, 0, 0)

    hit = closest(geo, worldid, origin, direction, max_dist)
    adr = camera.buffer_index(pix)
    if wp.static(aov):
      _sw_store_primary_vis(cams, disp, worldid, adr, hit)

    if out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG)):
      primary.write_geometry(out, worldid, pix, hit, depth_axis)
    if wp.static(aov):
      if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
        write_hit(geo, out, worldid, adr, hit, origin, direction)  # pyrefly: ignore[not-callable]
    if not pix.want_rgb:
      return

    if wp.static(aov):
      if disp.cam_model == wp.static(CAM_DISTORTION):
        spread, width = dist_cone(cams, pix)
      else:
        spread, width = pinhole_cone(cams, pix)
    else:
      spread, width = pinhole_cone(cams, pix)
    p = env.params
    rad = wp.vec3(0.0)
    covered = float(0.0)
    saw_vl = bool(False)
    if wp.static(aov):
      if lit.nvisible > 0:
        vl_lim = wp.where(hit.instance_id == -1, max_dist, hit.dist)
        s_res = visible_lights.closest(lit.lights, lit.visible, lit.nvisible, worldid, origin, direction, vl_lim)
        if s_res[3] > 0.0:
          rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          covered = 1.0
          saw_vl = True
          if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
            _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, rad)
          if not out_on(out.bits, wp.static(OUT_ANY_COLOR)):
            return

    if not saw_vl and hit.instance_id == -1:
      if wp.static(aov):
        if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
          _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
        if not out_on(out.bits, wp.static(OUT_ANY_COLOR)):
          return
      rad = bg_fn(env, p, worldid, direction, spread, True)
    elif not saw_vl:
      covered = 1.0
      point = origin + direction * hit.dist
      cone = width + spread * hit.dist
      surf, normal = eval_surface(geo, mats, worldid, hit, point, direction, cone)
      view = -direction
      nov = wp.max(wp.dot(normal, view), 1.0e-4)
      lobes = shading_lobes(env.dfg_lut, surf, nov)
      world_exp = exposure_at(env.exposure, worldid)

      emissive_val = surf.emissive
      if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
        emissive_val = coat_emission(lobes, emissive_val)
      rel = relative_emission(p.relative_emission, surf)
      emitted = emission_radiance(emissive_val, world_exp, rel)

      if wp.static(aov):
        if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
          _write_rich_surface_aovs(
            out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, emitted
          )
        if not out_on(out.bits, wp.static(OUT_ANY_COLOR)):
          return

      # Non-traced ambient + optional Ambient Cube GI + split-sum IBL + clearcoat.
      ao_micro = surf.occlusion
      mbao = (p.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
      fill, irradiance, probes, _sky_seen = diffuse_ambient(
        env, worldid, point, surf.ambient_normal, surf.outward, wp.where(mbao, 1.0, ao_micro)
      )
      if mbao:
        irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
      specular, _open = lobe_ambient(
        env,
        worldid,
        point,
        normal,
        surf.outward,
        view,
        nov,
        lobes.alpha,
        lobes.perceptual_roughness,
        fill,
        probes,
        ao_micro,
        spread,
      )
      if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
        specular = specular * ambient.horizon_fade(view, normal, surf.outward)
      indirect = base_ambient(lobes, nov, irradiance, specular)
      if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
        indirect = layered_ambient(env, worldid, lobes, surf, point, normal, view, nov, fill, probes, spread, indirect)

      # Direct punctual lights + headlight (single `bsdf_eval` call site) + inline hard shadows.
      shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
      spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
      n_scene = lit.nlight
      head_on = (
        (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
        and p.headlight_intensity > 0.0
        and wp.length_sq(p.headlight_color) > 0.0
      )
      has_head = 1 if head_on else 0
      direct = wp.vec3(0.0)
      for li in range(n_scene + has_head):
        is_head = li >= n_scene
        if is_head:
          light = punctual.headlight(p.headlight_color, p.headlight_intensity / world_exp, camera.headlight_dir(pix))
        else:
          light = punctual.fetch(lit, worldid, li)
        if not light.active:
          continue
        l, dist, scale = punctual.eval_light(light, spotted and not is_head, point, lit.falloff_floor)
        if wp.length_sq(scale) == 0.0:
          continue
        nol = wp.dot(normal, l)
        if nol <= 0.0:
          continue
        widen = 0.0 if is_head else light_evaluators.source_widening(light, dist)
        c = bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen)
        if not is_head and shadowed and light.cast_shadow and wp.length_sq(c) > 0.0:
          sh_dir, sh_dist = _finite_shadow_ray(light, surf.origin, l)
          if sh_dist <= 0.0 or not any_hit(geo, worldid, surf.origin, sh_dir, sh_dist):
            direct += c
        else:
          direct += c

      rad = emitted + indirect + direct

    # Single unified display / deferred-HDR store exit (skip HDR DRAM store unless OUT_HDR is on).
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if p.skip_display != 1:
      exposure = inline_exposure(
        p.skip_display,
        env.view_exposure,
        cams.lens.shape[0],
        worldid,
        pix.camid,
        pix.lens.exposure,
        exposure_at(env.exposure, worldid) * pix.lens.exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, covered, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, covered, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return sw_fast_pbr


def make_sw_fast_pbr(
  *,
  textures: bool,
  has_meshes: bool = True,
  reflections: bool = False,
  lean_shared: bool = False,
  has_exotic: bool = False,
  clearcoat: bool = True,
  aniso: bool = False,
) -> wp.Kernel:
  """Builds one of the core 1-SPP inline software PBR kernels (`sw_fast_pbr_prims[_fast]`,
  `sw_fast_pbr_mesh[_fast]`, `sw_fast_pbr_tex[_fast|_exotic]`); `reflections=True` lazily delegates
  to `thin_fast_software_rich.make_sw_fast_pbr_refl`."""
  if reflections:
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    return rich.make_sw_fast_pbr_refl()
  return _make_sw_fast_pbr_cached(
    textures=textures,
    has_meshes=has_meshes if not has_exotic else True,
    lean_shared=lean_shared and not has_exotic,
    has_exotic=has_exotic and textures,
    clearcoat=clearcoat if (textures and not has_exotic) else True,
    aniso=aniso and textures,
  )


def sw_fast_kernels_for_mode(
  mode: SwFastMode,
  *,
  textures: bool,
  has_meshes: bool,
  spp: int = 1,
  lean_shared: bool = False,
  ctx: FrameContext | None = None,
) -> list[wp.Kernel]:
  """Returns the active inline software fast kernel(s) for `mode` (lazy-importing `rich` only when
  `mode != "core"`)."""
  has_exotic = bool(ctx is not None and (set(ctx.effective.shape_types) & _SW_FAST_EXOTIC_MESH_TYPES))
  has_coat = bool(ctx is None or ctx.effective.clearcoat)
  has_aniso = bool(ctx is not None and ctx.effective.textures and ctx.effective.anisotropy > 1)
  if mode == "core":
    return [
      make_sw_fast_pbr(
        textures=textures,
        has_meshes=has_meshes,
        lean_shared=lean_shared,
        has_exotic=has_exotic,
        clearcoat=has_coat,
        aniso=has_aniso,
      )
    ]
  from raywarp.core.trace.optix import thin_fast_software_rich as rich

  if mode == "aov":
    return [rich.make_sw_fast_pbr_aov(**_sw_aov_spec(ctx))]
  if mode == "spp":
    out = [
      rich.make_sw_fast_pbr_spp(
        textures=textures, has_meshes=has_meshes, lean_shared=lean_shared and not textures, aniso=has_aniso
      )
    ]
    if spp != 2:
      out.append(rich.make_sw_fast_spp_resolve())
    return out
  if mode == "refl":
    out = [
      rich.make_sw_fast_zero_refl_queue(),
      rich.make_sw_fast_pbr_refl(**_sw_refl_spec(ctx)),
      rich.make_sw_fast_pbr_refl_bounce(**_sw_bounce_spec(ctx, glass=False, use_accum=spp > 1)),
    ]
    if spp > 1:
      out.append(rich.make_sw_fast_spp_resolve())
    return out
  return [
    rich.make_sw_fast_zero_refl_queue(),
    rich.make_sw_fast_pbr_glass(**_sw_glass_spec(ctx)),
    rich.make_sw_fast_pbr_refl_bounce(**_sw_bounce_spec(ctx, glass=True, use_accum=True)),
    rich.make_sw_fast_spp_resolve(),
  ]


def _build_fast_sw_geo(ctx: FrameContext, frame: Frame) -> SoftwareGeometry:
  """Builds `FastSwGeo` with full runtime shading/geometry word bits and software BVH handles."""
  scene = ctx.scene
  flex = scene.deformables
  sw = ctx.software
  eff = ctx.effective
  rot_trace = sw.rot_trace if sw.rot_trace is not None else frame.instance_rot

  geo = frame_structs._common(FastSwGeo(), ctx, frame, live_uv=True)
  geo_bits = (
    (toggles.GEO_PLANES if eff.planes != 0 else 0)
    | (toggles.GEO_WORLD if eff.world_tree and sw.bvh is not None and sw.bvh.bvh_id != 0 else 0)
    | (toggles.GEO_SHARED if eff.shared and sw.bvh is not None and sw.bvh.shared_bvh_id != 0 else 0)
    | (toggles.GEO_COMPACT if eff.compact_poses else 0)
    | (toggles.GEO_VISIBLE if eff.visibility else 0)
    | (toggles.GEO_SHARED_VISIBLE if eff.visibility and eff.shared else 0)
  )
  word = (tiers.word(WAVEFRONT_FEATURES, eff) & ~toggles.GEO_ALL) | geo_bits
  toggles.store(geo, word)
  geo.rt = toggles.of(eff)
  geo.rt.flags |= toggles.ANISOTROPY
  if eff.tinted_shadows:
    geo.rt.flags |= THIN_TINTED_SHADOWS

  geo.plane_ids = ctx.tables.planes
  geo.flex_vertadr = flex.vertadr
  geo.flex_edge = flex.edge
  geo.flex_radius = flex.radius
  geo.flex_vert = frame.flex_vert
  geo.instance_rot_trace = rot_trace
  if sw.bvh is not None:
    sw.bvh.fill_geometry(geo)
  else:
    geo.bvh_ninstance = len(scene.rendered)
    geo.bvh_nflexprim = 0

  meshes = scene.meshes
  if meshes.hfield_bvh_id is not None and meshes.hfield_nodes is not None:
    geo.hfield_bvh_id, geo.hfield_nodes = meshes.hfield_bvh_id, meshes.hfield_nodes
  else:
    geo.hfield_bvh_id = geo.hfield_nodes = ctx.tables.no_hfields
  geo.mesh_bvh_id = sw.mesh_bvh_id
  geo.mesh_nodes = packed.packed_nodes(sw.mesh_bvh_id)
  geo.flex_prim_flexid = flex.prim_flexid
  geo.flex_prim_edgeid = flex.prim_edgeid
  return geo


def _build_dispatch(  # noqa: PLR0915 (populates compact Barrett dispatch descriptor)
  ctx: FrameContext,
  cams: Cameras,
  out_bits: int,
  *,
  seed: wp.array1d[wp.int32] | None = None,
  vis_inst: wp.array1d[wp.int32] | None = None,
  vis_t: wp.array1d[wp.float32] | None = None,
  soft_filter: int = 0,
  soft_buf: wp.array1d[wp.uint32] | None = None,
  unsh_buf: wp.array1d[wp.uint32] | None = None,
  soft_meta: wp.array1d[wp.uint32] | None = None,
) -> FastSwDispatch:
  """Builds the compact zero-`idiv` 8x4 tile (or multi-camera) dispatch descriptor."""
  disp = FastSwDispatch()
  disp.nunit = ctx.nunit
  disp.nray = ctx.nray
  disp.seed_ptr = wp.uint64(seed.ptr or 0) if seed is not None else wp.uint64(0)
  if ctx.history is not None:
    tmp = ctx.history.struct
    disp.jitter_ptr = wp.uint64(tmp.jitter.ptr or 0) if ctx.settings.taa_enabled() else wp.uint64(0)
    disp.temporal_frame_ptr = wp.uint64(tmp.frame.ptr or 0)
  else:
    disp.jitter_ptr = wp.uint64(0)
    disp.temporal_frame_ptr = wp.uint64(0)
  disp.vis_inst_ptr = wp.uint64(vis_inst.ptr or 0) if vis_inst is not None else wp.uint64(0)
  disp.vis_t_ptr = wp.uint64(vis_t.ptr or 0) if vis_t is not None else wp.uint64(0)
  disp.soft_filter = soft_filter
  disp.soft_buf_ptr = wp.uint64(soft_buf.ptr or 0) if soft_buf is not None else wp.uint64(0)
  disp.unsh_buf_ptr = wp.uint64(unsh_buf.ptr or 0) if unsh_buf is not None else wp.uint64(0)
  disp.soft_meta_ptr = wp.uint64(soft_meta.ptr or 0) if soft_meta is not None else wp.uint64(0)
  spp = max(ctx.settings.aa.spp, 1) if ctx.effective.any_rgb else 1
  disp.spp = spp
  spp2_mul, spp2_shift = _barrett_u32(spp * spp)
  spp_mul, spp_shift = _barrett_u32(spp)
  disp.inv_spp2_mul = wp.uint32(spp2_mul)
  disp.inv_spp2_shift = spp2_shift
  disp.inv_spp_mul = wp.uint32(spp_mul)
  disp.inv_spp_shift = spp_shift
  disp.cam_model = CAM_DISTORTION if ctx.camera_model == primary.DISTORTION else CAM_PINHOLE
  disp.centred = 1 if (spp > 1 and bool(out_bits & (_SHADING_AOV_BITS | OUT_RICH_AOVS))) else 0
  disp.npix_world = sum(w * h for w, h in ctx.buffers.sizes)
  ncam = int(cams.nrender)
  uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
  if uniform_tiled:
    width, height = ctx.cameras.sizes[0]
    tiles_x = (width + 7) // 8
    tiles_y = (height + 3) // 4
    tiles_per_world = max(tiles_x * tiles_y, 1)
    disp.single_cam = 1
    disp.tile_ncam = ncam
    disp.width = width
    disp.height = height
    disp.tiles_x = tiles_x
    disp.tiles_per_world = tiles_per_world
    tpw_mul, tpw_shift = _barrett_u32(tiles_per_world)
    nc_mul, nc_shift = _barrett_u32(ncam)
    tx_mul, tx_shift = _barrett_u32(max(tiles_x, 1))
    nr_mul, nr_shift = _barrett_u32(max(ctx.nray, 1))
    disp.inv_tpw_mul = wp.uint32(tpw_mul)
    disp.inv_tpw_shift = tpw_shift
    disp.inv_ncam_mul = wp.uint32(nc_mul)
    disp.inv_ncam_shift = nc_shift
    disp.inv_tx_mul = wp.uint32(tx_mul)
    disp.inv_tx_shift = tx_shift
    disp.inv_nray_mul = wp.uint32(nr_mul)
    disp.inv_nray_shift = nr_shift
    disp.total_threads = ctx.nunit * ncam * tiles_per_world * 32
  else:
    disp.single_cam = 0
    disp.tile_ncam = 1
    disp.width = 0
    disp.height = 0
    disp.tiles_x = 1
    disp.tiles_per_world = 1
    disp.inv_tpw_mul = wp.uint32(1)
    disp.inv_tpw_shift = 0
    disp.inv_ncam_mul = wp.uint32(1)
    disp.inv_ncam_shift = 0
    disp.inv_tx_mul = wp.uint32(1)
    disp.inv_tx_shift = 0
    nr_mul, nr_shift = _barrett_u32(max(ctx.nray, 1))
    disp.inv_nray_mul = wp.uint32(nr_mul)
    disp.inv_nray_shift = nr_shift
    disp.total_threads = ctx.nunit * ctx.nray
  return disp


@final
class SoftwareInlineFastRenderer:
  """Single-pass inline software fast-path runner (1 launch/frame on 1-SPP, 0 scratch VRAM on
  1-SPP, 0 recompiles, CUDA-graph-safe, lazy `thin_fast_software_rich` dispatch)."""

  def __init__(self, device: wp.Device) -> None:
    """Creates the inline software fast-path runner on `device`."""
    self.device = device
    self._is_cpu = device_caps(device).kind == "cpu"
    self._geo_cache: tuple[Frame, tuple[object, ...], SoftwareGeometry] | None = None
    self._k_prims: wp.Kernel | None = None
    self._k_prims_fast: wp.Kernel | None = None
    self._k_mesh: wp.Kernel | None = None
    self._k_mesh_fast: wp.Kernel | None = None
    self._k_tex: wp.Kernel | None = None
    self._k_tex_fast: wp.Kernel | None = None
    self._k_tex_exotic: wp.Kernel | None = None
    # Lazy rich kernels & reusable SPP accumulation scratch (allocated once before graph capture).
    self._k_spp_prims: wp.Kernel | None = None
    self._k_spp_prims_fast: wp.Kernel | None = None
    self._k_spp_mesh: wp.Kernel | None = None
    self._k_spp_mesh_fast: wp.Kernel | None = None
    self._k_spp_tex: wp.Kernel | None = None
    self._k_spp_resolve: wp.Kernel | None = None
    self._k_zero_rq: wp.Kernel | None = None
    self._k_aov: wp.Kernel | None = None
    self._k_core_cache: dict[tuple[object, ...], wp.Kernel] = {}
    self._k_rich_cache: dict[tuple[object, ...], wp.Kernel] = {}
    self._spp_hdr: wp.array[wp.vec3, [int]] | None = None
    self._spp_cov: wp.array[wp.float32, [int]] | None = None
    self._dummy_hdr: wp.array[wp.vec3, [int]] | None = None
    self._dummy_cov: wp.array[wp.float32, [int]] | None = None
    self._rq_cache: tuple[int, bool, bool, object] | None = None
    self._vis_inst: wp.array[wp.int32, [int]] | None = None
    self._vis_t: wp.array[wp.float32, [int]] | None = None
    self._dummy_rs_pos: wp.array[wp.vec3, [int]] | None = None
    self._dummy_rs_rot: wp.array[wp.mat33, [int]] | None = None
    self._k_write_motion: wp.Kernel | None = None
    self._soft_buf: wp.array1d[wp.uint32] | None = None
    self._unsh_buf: wp.array1d[wp.uint32] | None = None
    self._soft_meta: wp.array1d[wp.uint32] | None = None

  def _ensure_soft_filter_bufs(
    self, needed: int
  ) -> tuple[wp.array1d[wp.uint32], wp.array1d[wp.uint32], wp.array1d[wp.uint32]]:
    """Returns reusable 12 B/px `(soft_buf, unsh_buf, soft_meta)` arrays for penumbra filtering."""
    size = max(needed, 1)
    if self._soft_meta is None or len(self._soft_meta) < size:
      self._soft_buf = wp.zeros(size, dtype=wp.uint32, device=self.device)
      self._unsh_buf = wp.zeros(size, dtype=wp.uint32, device=self.device)
      self._soft_meta = wp.zeros(size, dtype=wp.uint32, device=self.device)
    assert self._soft_buf is not None and self._unsh_buf is not None and self._soft_meta is not None
    return self._soft_buf, self._unsh_buf, self._soft_meta

  def _ensure_vis_buffers(self, needed: int) -> tuple[wp.array[wp.int32, [int]], wp.array[wp.float32, [int]]]:
    """Returns reusable primary visibility buffers `(vis_inst, vis_t)` for `write_rich_motion`."""
    size = max(needed, 1)
    if self._vis_inst is None or len(self._vis_inst) < size:
      self._vis_inst = wp.empty(size, dtype=wp.int32, device=self.device)
      self._vis_t = wp.empty(size, dtype=wp.float32, device=self.device)
    assert self._vis_inst is not None and self._vis_t is not None
    return self._vis_inst, self._vis_t

  def _ensure_dummy_rs(self) -> tuple[wp.array[wp.vec3, [int]], wp.array[wp.mat33, [int]]]:
    """Returns empty rolling-shutter placeholder arrays for `write_rich_motion`."""
    if self._dummy_rs_pos is None or self._dummy_rs_rot is None:
      self._dummy_rs_pos = wp.empty(0, dtype=wp.vec3, device=self.device)
      self._dummy_rs_rot = wp.empty(0, dtype=wp.mat33, device=self.device)
    return self._dummy_rs_pos, self._dummy_rs_rot

  def _ensure_refl_queue(self, needed: int, *, clearcoat: bool, use_panels: bool) -> object:
    """Returns reusable `SwReflQueue` of capacity >= `needed` (coat/panel arrays allocated only
    when enabled; zero steady-state allocations for CUDA-graph compatibility)."""
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    cap = max(needed, 1)
    cached = self._rq_cache
    if cached is not None:
      c_cap, c_coat, c_pan, rq = cached
      if c_cap >= cap and (not clearcoat or c_coat) and (not use_panels or c_pan):
        return rq
      cap = max(cap, c_cap)
      clearcoat = clearcoat or c_coat
      use_panels = use_panels or c_pan
    dev = self.device
    rq = rich.SwReflQueue()
    rq.count = wp.zeros(1, dtype=int, device=dev)
    rq.capacity = cap
    rq.worldid = wp.empty(cap, dtype=int, device=dev)
    rq.adr = wp.empty(cap, dtype=int, device=dev)
    rq.cam_lens = wp.empty(cap, dtype=wp.vec3i, device=dev)
    rq.prim_rad = wp.empty(cap, dtype=wp.vec3, device=dev)
    rq.refl_origin = wp.empty(cap, dtype=wp.vec3, device=dev)
    pan_n = cap if use_panels else 1
    rq.prim_point = wp.empty(pan_n, dtype=wp.vec3, device=dev)
    rq.prim_normal = wp.empty(pan_n, dtype=wp.uint32, device=dev)
    rq.head_dir = wp.empty(cap, dtype=wp.uint32, device=dev)
    rq.cone_spread = wp.empty(cap, dtype=wp.vec2, device=dev)
    rq.ray_dir = wp.empty(cap, dtype=wp.vec3, device=dev)
    rq.open_rgb = wp.empty(cap, dtype=wp.vec3, device=dev)
    rq.weight = wp.empty(cap, dtype=wp.vec3, device=dev)
    coat_n = cap if clearcoat else 1
    rq.coat_dir = wp.empty(coat_n, dtype=wp.vec3, device=dev)
    rq.coat_spread = wp.empty(coat_n, dtype=float, device=dev)
    rq.coat_open = wp.empty(coat_n, dtype=wp.vec3, device=dev)
    rq.coat_weight = wp.empty(coat_n, dtype=wp.vec3, device=dev)
    self._rq_cache = (cap, clearcoat, use_panels, rq)
    return rq

  def _ensure_spp_buffers(self, needed: int) -> tuple[wp.array[wp.vec3, [int]], wp.array[wp.float32, [int]]]:
    """Returns reusable zeroed SPP accumulation buffers of at least `needed` elements (zero
    allocations on steady state / CUDA graph capture; `sw_fast_spp_resolve` re-zeroes after)."""
    size = max(needed, 1)
    if self._spp_hdr is None or len(self._spp_hdr) < size:
      self._spp_hdr = wp.zeros(size, dtype=wp.vec3, device=self.device)
      self._spp_cov = wp.zeros(size, dtype=wp.float32, device=self.device)
    assert self._spp_hdr is not None and self._spp_cov is not None
    return self._spp_hdr, self._spp_cov

  def _ensure_dummy_buffers(self) -> tuple[wp.array[wp.vec3, [int]], wp.array[wp.float32, [int]]]:
    """Returns 1-element dummy accumulation buffers for 1-SPP rich launches (never written)."""
    if self._dummy_hdr is None or self._dummy_cov is None:
      self._dummy_hdr = wp.zeros(1, dtype=wp.vec3, device=self.device)
      self._dummy_cov = wp.zeros(1, dtype=wp.float32, device=self.device)
    return self._dummy_hdr, self._dummy_cov

  def _get_geo(self, ctx: FrameContext, frame: Frame) -> SoftwareGeometry:
    """Returns cached `FastSwGeo` for `(ctx, frame)` with zero allocations on steady state."""
    sw = ctx.software
    bvh_id = int(sw.bvh.bvh_id) if sw.bvh is not None else 0
    shared_bvh_id = int(sw.bvh.shared_bvh_id) if sw.bvh is not None else 0
    rot_ptr = int(sw.rot_trace.ptr or 0) if sw.rot_trace is not None else 0
    mesh_ptr = int(sw.mesh_bvh_id.ptr or 0)
    flex_ptr = int(sw.bvh.deformables.parts.ptr or 0) if sw.bvh is not None else 0
    key: tuple[object, ...] = (ctx.generation, id(frame), bvh_id, shared_bvh_id, rot_ptr, mesh_ptr, flex_ptr)
    cached = self._geo_cache
    if cached is not None and cached[1] == key and frame.same(cached[0]):
      return cached[2]
    sw_geo = _build_fast_sw_geo(ctx, frame)
    self._geo_cache = (frame, key, sw_geo)
    return sw_geo

  def _launch_kernel(self, kernel: wp.Kernel, total: int, inputs: list[object], outputs: list[object]) -> None:
    """Launches `kernel` over `total` threads (multi-core CPU bands or CUDA `block_dim=64`)."""
    if self._is_cpu:
      base_off = int(inputs[-1]) if inputs and isinstance(inputs[-1], int) else 0

      def _band(a: int, b: int) -> None:
        band_inputs = list(inputs)
        band_inputs[-1] = base_off + a
        wp.launch(kernel, dim=b - a, inputs=band_inputs, outputs=outputs, device=self.device)

      launch_bands(
        kernel.module,
        device=self.device,
        n=total,
        launch=_band,
        min_band=_SW_FAST_CPU_BAND,
        per_core=_SW_FAST_CPU_BANDS_PER_CORE,
      )
    else:
      wp.launch(
        kernel,
        dim=total,
        inputs=inputs,
        outputs=outputs,
        block_dim=SW_FAST_BLOCK_DIM,
        device=self.device,
      )

  def _select_core_kernel(
    self,
    *,
    use_tex: bool,
    has_meshes: bool,
    lean_shared: bool = False,
    has_exotic: bool = False,
    clearcoat: bool = True,
    aniso: bool = False,
  ) -> wp.Kernel:
    """Returns the cached core 1-SPP kernel for `(use_tex, has_meshes, lean, exotic, coat)`."""
    if use_tex:
      key: tuple[object, ...] = (True, has_meshes, lean_shared, has_exotic, clearcoat, aniso)
      k = self._k_core_cache.get(key)
      if k is None:
        k = make_sw_fast_pbr(
          textures=True,
          has_meshes=has_meshes,
          lean_shared=lean_shared,
          has_exotic=has_exotic,
          clearcoat=clearcoat,
          aniso=aniso,
        )
        self._k_core_cache[key] = k
      return k
    if has_meshes:
      if lean_shared:
        if self._k_mesh_fast is None:
          self._k_mesh_fast = make_sw_fast_pbr(textures=False, has_meshes=True, lean_shared=True)
        return self._k_mesh_fast
      if self._k_mesh is None:
        self._k_mesh = make_sw_fast_pbr(textures=False, has_meshes=True)
      return self._k_mesh
    if lean_shared:
      if self._k_prims_fast is None:
        self._k_prims_fast = make_sw_fast_pbr(textures=False, has_meshes=False, lean_shared=True)
      return self._k_prims_fast
    if self._k_prims is None:
      self._k_prims = make_sw_fast_pbr(textures=False, has_meshes=False)
    return self._k_prims

  def _select_spp_kernel(
    self, *, use_tex: bool, has_meshes: bool, lean_shared: bool = False, aniso: bool = False
  ) -> wp.Kernel:
    """Returns the cached `sw_fast_pbr_spp_*` kernel for `(use_tex, has_meshes, lean_shared)`."""
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    if use_tex:
      key: tuple[object, ...] = ("spp_tex", aniso)
      k = self._k_rich_cache.get(key)
      if k is None:
        k = rich.make_sw_fast_pbr_spp(textures=True, has_meshes=True, aniso=aniso)
        self._k_rich_cache[key] = k
      return k
    if has_meshes:
      if lean_shared:
        if self._k_spp_mesh_fast is None:
          self._k_spp_mesh_fast = rich.make_sw_fast_pbr_spp(textures=False, has_meshes=True, lean_shared=True)
        return self._k_spp_mesh_fast
      if self._k_spp_mesh is None:
        self._k_spp_mesh = rich.make_sw_fast_pbr_spp(textures=False, has_meshes=True)
      return self._k_spp_mesh
    if lean_shared:
      if self._k_spp_prims_fast is None:
        self._k_spp_prims_fast = rich.make_sw_fast_pbr_spp(textures=False, has_meshes=False, lean_shared=True)
      return self._k_spp_prims_fast
    if self._k_spp_prims is None:
      self._k_spp_prims = rich.make_sw_fast_pbr_spp(textures=False, has_meshes=False)
    return self._k_spp_prims

  def _select_rich_kernel(
    self,
    mode: SwFastMode,
    *,
    use_tex: bool,
    has_meshes: bool,
    lean_shared: bool = False,
    ctx: FrameContext | None = None,
    out_bits: int | None = None,
  ) -> wp.Kernel:
    """Lazily imports `thin_fast_software_rich` and returns the cached kernel for `mode`."""
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    if mode == "aov":
      spec = _sw_aov_spec(ctx)
      key: tuple[object, ...] = ("aov", *spec.values())
      k = self._k_rich_cache.get(key)
      if k is None:
        k = rich.make_sw_fast_pbr_aov(**spec)
        self._k_rich_cache[key] = k
      return k
    if mode == "spp":
      has_aniso = bool(ctx is not None and ctx.effective.textures and ctx.effective.anisotropy > 1)
      return self._select_spp_kernel(use_tex=use_tex, has_meshes=has_meshes, lean_shared=lean_shared, aniso=has_aniso)
    if mode == "refl":
      spec = _sw_refl_spec(ctx, out_bits=out_bits)
      key = ("refl", *spec.values())
      k = self._k_rich_cache.get(key)
      if k is None:
        k = rich.make_sw_fast_pbr_refl(**spec)
        self._k_rich_cache[key] = k
      return k
    spec = _sw_glass_spec(ctx, out_bits=out_bits)
    key = ("glass", *spec.values())
    k = self._k_rich_cache.get(key)
    if k is None:
      k = rich.make_sw_fast_pbr_glass(**spec)
      self._k_rich_cache[key] = k
    return k

  def _select_bounce_kernel(self, ctx: FrameContext, *, glass: bool, use_accum: bool) -> wp.Kernel:
    """Returns the cached Pass 2 compacted reflection bounce kernel."""
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    spec = _sw_bounce_spec(ctx, glass=glass, use_accum=use_accum)
    key: tuple[object, ...] = ("bounce", *spec.values())
    k = self._k_rich_cache.get(key)
    if k is None:
      k = rich.make_sw_fast_pbr_refl_bounce(**spec)
      self._k_rich_cache[key] = k
    return k

  def _launch_write_motion(
    self,
    ctx: FrameContext,
    wf_geo: WavefrontGeo,
    cams: Cameras,
    out: OutputArrays,
    vis_inst: wp.array[wp.int32, [int]],
    vis_t: wp.array[wp.float32, [int]],
  ) -> None:
    """Launches `make_write_rich_motion()` from primary `(vis_inst, vis_t)` for TAA/motion."""
    assert ctx.history is not None
    if self._k_write_motion is None:
      from raywarp.core.trace.optix.device import thin_fast_rich_programs

      self._k_write_motion = thin_fast_rich_programs.make_write_rich_motion()
    rs_pos, rs_rot = self._ensure_dummy_rs()
    ncam = int(cams.nrender)
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    sw0 = ctx.cameras.sizes[0][0] if uniform_tiled else 0
    sh0 = ctx.cameras.sizes[0][1] if uniform_tiled else 0
    cam_model = 1 if ctx.camera_model == primary.DISTORTION else 0
    wp.launch(
      self._k_write_motion,
      dim=(ctx.nunit, ctx.nray),
      inputs=[wf_geo, cams, vis_inst, vis_t, rs_pos, rs_rot, 0, ncam, ctx.nray, sw0, sh0, cam_model],
      outputs=[out, ctx.history.struct],
      device=self.device,
    )

  def render(  # noqa: C901, PLR0915 (dispatches core, aov, spp, refl, glass + motion)
    self,
    ctx: FrameContext,
    frame: Frame,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    out: OutputArrays,
    *,
    has_reflective: bool | None = None,
    seed: wp.array1d[wp.int32] | None = None,
    wf_geo: WavefrontGeo | None = None,
  ) -> None:
    """Executes the frame via 1 core launch or 2-pass zero-spill primary + compacted bounce
    (`refl`/`glass`), with zero host-device syncs and full CUDA-graph compatibility."""
    need_motion = ctx.history is not None and ctx.effective.any_rgb
    vis_inst: wp.array[wp.int32, [int]] | None = None
    vis_t: wp.array[wp.float32, [int]] | None = None
    if need_motion:
      vis_inst, vis_t = self._ensure_vis_buffers(ctx.nworld * ctx.nray)
    use_soft_filter = (
      ctx.settings.soft_shadow_filter()
      and ctx.effective.any_rgb
      and ctx.effective.shadows
      and ctx.settings.aa.spp == 1
      and int(cams.nrender) > 0
    )
    sf_samples = min(max(ctx.settings.shadows.samples, 1), 2) if use_soft_filter else 0
    soft_buf: wp.array1d[wp.uint32] | None = None
    unsh_buf: wp.array1d[wp.uint32] | None = None
    soft_meta: wp.array1d[wp.uint32] | None = None
    if use_soft_filter:
      soft_buf, unsh_buf, soft_meta = self._ensure_soft_filter_bufs(ctx.nworld * ctx.nray)
    disp = _build_dispatch(
      ctx,
      cams,
      out.bits,
      seed=seed,
      vis_inst=vis_inst,
      vis_t=vis_t,
      soft_filter=sf_samples,
      soft_buf=soft_buf,
      unsh_buf=unsh_buf,
      soft_meta=soft_meta,
    )
    if disp.total_threads <= 0:
      return
    mode, use_tex, has_meshes = sw_fast_mode(ctx, has_reflective=has_reflective, out_bits=out.bits)
    sw_geo = self._get_geo(ctx, frame)

    if mode == "core":
      has_exotic = bool(set(ctx.effective.shape_types) & _SW_FAST_EXOTIC_MESH_TYPES)
      kernel = self._select_core_kernel(
        use_tex=use_tex,
        has_meshes=has_meshes,
        lean_shared=_is_lean_shared_core(ctx) and not has_exotic,
        has_exotic=has_exotic,
        clearcoat=bool(ctx.effective.clearcoat),
        aniso=bool(ctx.effective.textures and ctx.effective.anisotropy > 1),
      )
      self._launch_kernel(kernel, disp.total_threads, [sw_geo, mats, lit, cams, env, disp, 0], [out])
      return
    if mode == "aov":
      kernel = self._select_rich_kernel("aov", use_tex=True, has_meshes=True, ctx=ctx, out_bits=out.bits)
      self._launch_kernel(kernel, disp.total_threads, [sw_geo, mats, lit, cams, env, disp, 0], [out])
      if need_motion and wf_geo is not None and vis_inst is not None and vis_t is not None:
        self._launch_write_motion(ctx, wf_geo, cams, out, vis_inst, vis_t)
      return

    spp = disp.spp
    use_dof = ctx.settings.post.dof_mode == "ray" and ctx.settings.post.dof_aperture > 0.0
    use_msaa2 = mode == "spp" and spp == 2 and not use_dof
    sample_threads = disp.total_threads if use_msaa2 else disp.total_threads * spp * spp

    if mode == "spp":
      if spp > 1 and not use_msaa2:
        accum_hdr, accum_cov = self._ensure_spp_buffers(ctx.nworld * disp.npix_world)
      else:
        accum_hdr, accum_cov = self._ensure_dummy_buffers()
      kernel = self._select_rich_kernel(
        mode,
        use_tex=use_tex,
        has_meshes=has_meshes,
        lean_shared=not use_tex and _is_lean_shared_core(ctx),
        ctx=ctx,
        out_bits=out.bits,
      )
      self._launch_kernel(
        kernel,
        sample_threads,
        [sw_geo, mats, lit, cams, env, disp, 0],
        [out, accum_hdr, accum_cov],
      )
      if spp > 1 and not use_msaa2:
        if self._k_spp_resolve is None:
          from raywarp.core.trace.optix import thin_fast_software_rich as rich

          self._k_spp_resolve = rich.make_sw_fast_spp_resolve()
        self._launch_kernel(
          self._k_spp_resolve,
          disp.total_threads,
          [cams, env, disp, 0],
          [out, accum_hdr, accum_cov],
        )
      return

    # 2-pass zero-spill rich path (`refl`/`glass`): Pass 1 primary/layers -> Pass 2 bounce.
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    is_glass = mode == "glass"
    use_accum = is_glass or spp > 1
    if use_accum:
      accum_hdr, accum_cov = self._ensure_spp_buffers(ctx.nworld * disp.npix_world)
    else:
      accum_hdr, accum_cov = self._ensure_dummy_buffers()

    k_prim = self._select_rich_kernel(mode, use_tex=use_tex, has_meshes=has_meshes, ctx=ctx, out_bits=out.bits)
    k_bounce = self._select_bounce_kernel(ctx, glass=is_glass, use_accum=use_accum)
    if self._k_zero_rq is None:
      self._k_zero_rq = rich.make_sw_fast_zero_refl_queue()

    chunk_lim = _SW_REFL_CHUNK_THREADS
    chunk_cap = min(sample_threads, chunk_lim) * (2 if is_glass else 1)
    rq = self._ensure_refl_queue(
      chunk_cap,
      clearcoat=bool(ctx.effective.clearcoat),
      use_panels=bool(ctx.effective.light_panels and ctx.effective.area_lights),
    )

    offset = 0
    while offset < sample_threads:
      n_chunk = min(chunk_lim, sample_threads - offset)
      wp.launch(self._k_zero_rq, dim=1, inputs=[rq.count], device=self.device)
      if self._is_cpu:
        wp.launch(
          k_prim,
          dim=n_chunk,
          inputs=[sw_geo, mats, lit, cams, env, disp, offset],
          outputs=[out, accum_hdr, accum_cov, rq],
          device=self.device,
        )
      else:
        self._launch_kernel(
          k_prim,
          n_chunk,
          [sw_geo, mats, lit, cams, env, disp, offset],
          [out, accum_hdr, accum_cov, rq],
        )
      b_stride = min(n_chunk, 4096 if self._is_cpu else _SW_REFL_BOUNCE_STRIDE)
      if self._is_cpu:
        wp.launch(
          k_bounce,
          dim=b_stride,
          inputs=[sw_geo, mats, lit, cams, env, disp, rq, b_stride],
          outputs=[out, accum_hdr],
          device=self.device,
        )
      else:
        wp.launch(
          k_bounce,
          dim=b_stride,
          inputs=[sw_geo, mats, lit, cams, env, disp, rq, b_stride],
          outputs=[out, accum_hdr],
          block_dim=SW_FAST_BLOCK_DIM,
          device=self.device,
        )
      offset += n_chunk

    if use_accum:
      if self._k_spp_resolve is None:
        self._k_spp_resolve = rich.make_sw_fast_spp_resolve()
      self._launch_kernel(
        self._k_spp_resolve,
        disp.total_threads,
        [cams, env, disp, 0],
        [out, accum_hdr, accum_cov],
      )
    if use_soft_filter:
      from raywarp.core.shade.shadows import penumbra as shadow_penumbra  # noqa: PLC0415

      assert soft_buf is not None and unsh_buf is not None and soft_meta is not None
      shadow_penumbra.launch_filter_soft_shadows(ctx, cams, out, soft_buf, unsh_buf, soft_meta, sf_samples, self.device)
    if need_motion and wf_geo is not None and vis_inst is not None and vis_t is not None:
      self._launch_write_motion(ctx, wf_geo, cams, out, vis_inst, vis_t)

  def close(self) -> None:
    """Drops cached per-frame geometry references and scratch arrays (kernels remain cached)."""
    self._geo_cache = None
    self._spp_hdr = None
    self._spp_cov = None
    self._dummy_hdr = None
    self._dummy_cov = None
    self._rq_cache = None
    self._vis_inst = None
    self._vis_t = None
    self._dummy_rs_pos = None
    self._dummy_rs_rot = None
    self._soft_buf = None
    self._unsh_buf = None
    self._soft_meta = None
