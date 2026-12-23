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

import math
from typing import TYPE_CHECKING, Final, Literal, final

import warp as wp

from raywarp.core.build.variants import tiers
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import SoftwareGeometry
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.queue_fault import STAGE_INLINE, SoftwareQueueFault
from raywarp.core.kernels.wf_common import (
  CAM_DISTORTION,
  CAM_PINHOLE,
  THIN_TINTED_SHADOWS,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  WavefrontGeo,
  layer_count,
  shading_outputs,
)
from raywarp.core.pipeline.platform.device import device_caps, host_copy, launch_bands
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace import frame_structs
from raywarp.core.trace.accel import packed
from raywarp.core.trace.optix.legacy_scratch import (
  DEFAULT_LEGACY_ARENA_BYTES,
  MAX_DEVICE_ROWS,
  ScratchLayout,
  ScratchPlan,
  ScratchTable,
  plan_legacy_scratch,
  soa_tables,
)
from raywarp.core.trace.optix.thin_software import (
  _SW_FAST_EXOTIC_MESH_TYPES,
  _SW_FAST_MESH_TYPES,
  SW_FAST_BLOCK_DIM,
  FastSwDispatch,
  FastSwGeo,
  _make_sw_fast_pbr_cached,
)
from raywarp.core.trace.optix.thin_software import (
  OUT_RICH_AOVS as OUT_RICH_AOVS,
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
from raywarp.core.trace.rays import primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix.thin_fast_software_rich import SwReflQueue

wp.set_module_options(dict(WF_MODULE_OPTIONS))

_SW_FAST_CPU_BAND: Final = 1024
_SW_FAST_CPU_BOUNCE_BAND: Final = 64
_SW_FAST_CPU_BANDS_PER_CORE: Final = 4
_SW_FAST_MAX_LAUNCH: Final = 1 << 30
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
  has_vis_lights = eff.visible_lights and ctx.settings.lighting.visible_lights
  has_flex = ctx.scene.deformables.count > 0
  has_light_grid = eff.culling or (0 < eff.light_cap < ctx.scene.nlight) or (ctx.scene.nlight > SW_FAST_MAX_LIGHTS)
  has_light_panels = eff.light_panels
  has_soft_shadows = eff.shadows and (eff.shadow_samples > 1 or ctx.settings.soft_shadow_filter())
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
  use_refl = (eff.glossy > 0) if has_reflective is None else has_reflective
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


# Fixed grid-stride thread count for Pass 2 (`sw_fast_pbr_refl_bounce*`): 512 blocks x 256 threads
# saturates all 132 H200 SMs while remaining 100% CUDA-graph safe (no host sync on `rq.count`).
_SW_REFL_BOUNCE_STRIDE: Final = 131_072


def _sw_aov_spec(ctx: FrameContext | None) -> dict[str, bool]:
  """2-variant specialization (`iso` / `aniso`) for `sw_fast_pbr_aov`."""
  if ctx is None:
    return {"aniso": False}
  eff = ctx.effective
  return {"aniso": eff.textures and eff.anisotropy > 1}


def _sw_refl_spec(ctx: FrameContext | None, *, out_bits: int | None = None) -> dict[str, bool]:
  """3-variant uber spec (`notex` / `tex` / `tex_aniso`) for Pass 1 `sw_fast_pbr_refl*`."""
  del out_bits
  if ctx is None:
    return {"textures": True, "aniso": False}
  eff = ctx.effective
  use_tex = eff.textures or eff.vertex_colors
  return {
    "textures": use_tex,
    "aniso": use_tex and eff.textures and eff.anisotropy > 1,
  }


def _sw_bounce_spec(ctx: FrameContext | None, *, glass: bool, use_accum: bool) -> dict[str, bool]:
  """3-variant uber spec (`notex` / `tex` / `glass`) for Pass 2 `sw_fast_pbr_refl_bounce*`."""
  del use_accum
  if glass:
    return {"textures": True, "glass": True}
  if ctx is None:
    return {"textures": True, "glass": False}
  eff = ctx.effective
  use_tex = eff.textures or eff.vertex_colors
  return {"textures": use_tex, "glass": False}


def _sw_glass_spec(ctx: FrameContext | None, *, out_bits: int | None = None) -> dict[str, bool]:
  """2-variant uber specialization (`notex` / `tex`) for Pass 1 `sw_fast_pbr_glass*`."""
  del out_bits
  if ctx is None:
    return {"textures": False}
  eff = ctx.effective
  return {"textures": eff.textures or eff.vertex_colors}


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


def _inline_scratch_plan(
  total: int, spp2: int, rows: int, *, resolve: bool, coat: bool, panels: bool, available: int | None
) -> ScratchPlan:
  """Plan the exact SoA reflection columns and per-sample HDR/coverage storage of the widest block
  of the `total` sample threads: bounded by the bytes and the device's 32-bit rows, not a fixed
  lane count, so a frame whose columns fit is one block."""
  tables: list[ScratchTable] = []
  if resolve:
    tables.append(ScratchTable("samples", "root", 16))
  if rows:
    tables.extend(soa_tables("reflection", "reflection", {
      "worldid": 4, "adr": 4, "cam_lens": 12, "prim_rad": 12, "refl_origin": 12,
      "head_dir": 4, "cone_spread": 8, "ray_dir": 12, "open_rgb": 12, "weight": 12,
    }))
    tables.extend(soa_tables("panel", "reflection" if panels else "fixed", {"point": 12, "normal": 4}))
    tables.extend(soa_tables("coat", "reflection" if coat else "fixed", {"dir": 12, "spread": 4, "open": 12, "weight": 12}))
    tables.append(ScratchTable("reflection.count", "fixed", 4))
    if resolve:
      tables.append(ScratchTable("reflection.first", "root", 4))
      tables.append(ScratchTable("reflection.next", "reflection", 4))

  def plan() -> ScratchPlan:
    return plan_legacy_scratch(
      ScratchLayout("software inline", "reflection" if rows else "samples", total, total, tuple(tables),
                    samples_per_pixel=spp2, reflections_per_root=rows),
      lane_cap=MAX_DEVICE_ROWS, arena_bytes=DEFAULT_LEGACY_ARENA_BYTES, available_bytes=available, whole=True,
    )

  result = plan()
  if result.roots < spp2:
    tables.append(ScratchTable("partial_pixel", "fixed", 16))
    result = plan()
  return result


def _inline_block(total: int, spp2: int, group: int, widest: int) -> tuple[int, int]:
  """(block width, linear samples flag) for `total` sample threads whose widest fitting block is
  `widest`: the whole frame when it fits, else the fewest blocks of whole `group`s of samples
  aligned to the thread blocks, each as narrow as that count allows; a width below one such unit
  keeps whole groups, then whole pixels (linear samples), as it is."""
  chunk = widest
  linear = int(spp2 > 1 and chunk < group)
  if linear == 0 and chunk < total:
    block = math.lcm(group, SW_FAST_BLOCK_DIM)
    chunk = (chunk // block * block) or (chunk // group * group) or chunk
    if chunk % block == 0:
      blocks = -(-total // chunk)
      per_block = -(-total // blocks)
      chunk = min(chunk, -(-per_block // block) * block)
  if linear != 0 and chunk >= spp2:
    chunk -= chunk % spp2
  return chunk, linear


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
  has_coat = ctx is None or ctx.effective.clearcoat
  has_aniso = ctx is not None and ctx.effective.textures and ctx.effective.anisotropy > 1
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
  ncam = cams.nrender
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
    disp.total_threads = wp.int64(ctx.nunit * ncam * tiles_per_world * 32)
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
    disp.total_threads = wp.int64(ctx.nunit * ctx.nray)
  return disp


@final
class SoftwareInlineFastRenderer:
  """Single-pass inline software fast-path runner (1 launch/frame on 1-SPP, 0 scratch VRAM on
  1-SPP, 0 recompiles, CUDA-graph-safe, lazy `thin_fast_software_rich` dispatch)."""

  def __init__(self, device: wp.Device, *, fault: SoftwareQueueFault | None = None) -> None:
    """Creates the inline software fast-path runner on `device`."""
    self.device = device
    self._fault = fault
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
    self._rq_cache: tuple[int, int, bool, bool, SwReflQueue] | None = None
    self._samples: wp.array[wp.vec4, [int]] | None = None
    self._partial_pixel: wp.array[wp.vec4, [int]] | None = None
    self._dummy_samples = wp.empty(0, dtype=wp.vec4, device=device)
    self.available_bytes: int | None = None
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

  def _ensure_refl_queue(self, needed: int, roots: int, *, clearcoat: bool, use_panels: bool) -> SwReflQueue:
    """Returns reusable `SwReflQueue` of capacity >= `needed` rows for chunks of up to `roots`
    Pass 1 threads (coat/panel arrays allocated only when enabled; zero steady-state allocations
    for CUDA-graph compatibility)."""
    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    cap = max(needed, 1)
    cached = self._rq_cache
    if cached is not None:
      c_cap, c_roots, c_coat, c_pan, rq = cached
      if (c_cap, c_roots, c_coat, c_pan) == (cap, roots, clearcoat, use_panels):
        return rq
    dev = self.device
    rq = rich.SwReflQueue()
    rq.count = wp.zeros(1, dtype=int, device=dev)
    rq.capacity = cap
    if roots:
      rq.first = wp.empty(roots, dtype=int, device=dev)
      rq.next = wp.empty(cap, dtype=int, device=dev)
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
    self._rq_cache = (cap, roots, clearcoat, use_panels, rq)
    return rq

  def _ensure_samples(self, needed: int) -> wp.array[wp.vec4, [int]]:
    """Returns the chunk's reusable per-sample HDR/coverage scratch."""
    if self._samples is None or len(self._samples) != needed:
      self._samples = wp.empty(needed, dtype=wp.vec4, device=self.device)
    return self._samples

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
    """Launches `kernel` over `total` threads (multi-core CPU bands or chunked CUDA launches)."""
    base_off = int(inputs[-1]) if inputs and isinstance(inputs[-1], (int, wp.int64)) else 0
    if self._is_cpu:

      def _band(a: int, b: int) -> None:
        band_inputs = list(inputs)
        band_inputs[-1] = wp.int64(base_off + a)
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
      offset = 0
      while offset < total:
        n_chunk = min(_SW_FAST_MAX_LAUNCH, total - offset)
        chunk_inputs = list(inputs)
        chunk_inputs[-1] = wp.int64(base_off + offset)
        wp.launch(
          kernel,
          dim=n_chunk,
          inputs=chunk_inputs,
          outputs=outputs,
          block_dim=SW_FAST_BLOCK_DIM,
          device=self.device,
        )
        offset += n_chunk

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
      has_aniso = ctx is not None and ctx.effective.textures and ctx.effective.anisotropy > 1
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
      from raywarp.core.trace.optix import rich_post

      self._k_write_motion = rich_post.make_write_rich_motion()
    rs_pos, rs_rot = self._ensure_dummy_rs()
    ncam = cams.nrender
    uniform_tiled = ncam >= 1 and len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
    sw0 = ctx.cameras.sizes[0][0] if uniform_tiled else 0
    sh0 = ctx.cameras.sizes[0][1] if uniform_tiled else 0
    cam_model = 1 if ctx.camera_model == primary.DISTORTION else 0
    wp.launch(
      self._k_write_motion,
      dim=(ctx.nunit, ctx.nray),
      inputs=[wf_geo, cams, vis_inst, vis_t, rs_pos, rs_rot, 0, ncam, ctx.nray, sw0, sh0, cam_model, -1],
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
    has_soft_casters: bool = True,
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
      and has_soft_casters
      and ctx.settings.aa.spp == 1
      and cams.nrender > 0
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
    if int(disp.total_threads) <= 0:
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
        clearcoat=ctx.effective.clearcoat,
        aniso=ctx.effective.textures and ctx.effective.anisotropy > 1,
      )
      self._launch_kernel(kernel, int(disp.total_threads), [sw_geo, mats, lit, cams, env, disp, wp.int64(0)], [out])
      return
    if mode == "aov":
      kernel = self._select_rich_kernel("aov", use_tex=True, has_meshes=True, ctx=ctx, out_bits=out.bits)
      self._launch_kernel(kernel, int(disp.total_threads), [sw_geo, mats, lit, cams, env, disp, wp.int64(0)], [out])
      if need_motion and wf_geo is not None and vis_inst is not None and vis_t is not None:
        self._launch_write_motion(ctx, wf_geo, cams, out, vis_inst, vis_t)
      return

    from raywarp.core.trace.optix import thin_fast_software_rich as rich

    spp2 = int(disp.spp) ** 2
    is_glass = mode == "glass"
    use_dof = ctx.settings.post.dof_mode == "ray" and ctx.settings.post.dof_aperture > 0.0
    use_msaa2 = mode == "spp" and disp.spp == 2 and not use_dof
    resolve = is_glass or (disp.spp > 1 and not use_msaa2)
    sample_threads = int(disp.total_threads) * (1 if use_msaa2 else spp2)
    k_prim = self._select_rich_kernel(
      mode,
      use_tex=use_tex,
      has_meshes=has_meshes,
      lean_shared=mode == "spp" and not use_tex and _is_lean_shared_core(ctx),
      ctx=ctx,
      out_bits=out.bits,
    )
    if use_msaa2:
      self._launch_kernel(
        k_prim, sample_threads, [sw_geo, mats, lit, cams, env, disp, wp.int64(0), wp.int64(0)], [out, self._dummy_samples]
      )
      return

    rows = 0 if mode == "spp" else 1
    if is_glass:
      rows = layer_count(int(env.params.rt.flags), int(env.params.max_layers), int(mats.bits), int(sw_geo.bits2))
    coated = bool(rows and ctx.effective.clearcoat)
    panels = bool(rows and ctx.effective.light_panels and ctx.effective.area_lights)
    plan = _inline_scratch_plan(
      sample_threads, spp2, rows, resolve=resolve, coat=coated, panels=panels, available=self.available_bytes,
    )
    group = spp2 * (32 if disp.single_cam != 0 else 1)
    chunk, disp.linear_samples = _inline_block(sample_threads, spp2, group, plan.roots)
    if rows:
      rq = self._ensure_refl_queue(chunk * rows, chunk if resolve else 0, clearcoat=coated, use_panels=panels)
      if self._fault is None:
        self._fault = SoftwareQueueFault(self.device)
      rq.fault = self._fault.view(STAGE_INLINE, spp2=spp2)
      k_bounce = self._select_bounce_kernel(ctx, glass=is_glass, use_accum=resolve)
      if self._k_zero_rq is None:
        self._k_zero_rq = rich.make_sw_fast_zero_refl_queue()
    else:
      rq = rich.SwReflQueue()
      k_bounce = None
    if resolve and self._k_spp_resolve is None:
      self._k_spp_resolve = rich.make_sw_fast_spp_resolve()
    samples = self._ensure_samples(chunk) if resolve else self._dummy_samples
    partial = self._dummy_samples
    if chunk < spp2:
      if self._partial_pixel is None:
        self._partial_pixel = wp.empty(1, dtype=wp.vec4, device=self.device)
      partial = self._partial_pixel
    else:
      self._partial_pixel = None

    offset = 0
    while offset < sample_threads:
      n_chunk = min(chunk, sample_threads - offset)
      if chunk < spp2:
        n_chunk = min(n_chunk, spp2 - offset % spp2)
      if k_bounce is not None:
        assert self._k_zero_rq is not None
        wp.launch(self._k_zero_rq, dim=1, inputs=[rq, int(offset == 0)], device=self.device)
      self._launch_kernel(
        k_prim,
        n_chunk,
        [sw_geo, mats, lit, cams, env, disp, wp.int64(offset), wp.int64(offset)],
        [out, samples, rq] if k_bounce is not None else [out, samples],
      )
      if k_bounce is not None:
        self._launch_bounce(k_bounce, sw_geo, mats, lit, cams, env, disp, rq, out, n_chunk)
      if resolve:
        assert self._k_spp_resolve is not None
        self._launch_kernel(
          self._k_spp_resolve,
          max(1, n_chunk // spp2),
          [cams, env, disp, rq, samples, wp.int64(offset), n_chunk, wp.int64(0)],
          [out, partial],
        )
      offset += n_chunk

    if use_soft_filter:
      from raywarp.core.trace.optix import rich_post  # noqa: PLC0415

      assert soft_buf is not None and unsh_buf is not None and soft_meta is not None
      rich_post.launch_filter_soft_shadows(ctx, cams, out, soft_buf, unsh_buf, soft_meta, sf_samples, self.device)
    if need_motion and wf_geo is not None and vis_inst is not None and vis_t is not None:
      self._launch_write_motion(ctx, wf_geo, cams, out, vis_inst, vis_t)

  def _launch_bounce(  # noqa: PLR0913 (the bounce kernel's arguments)
    self,
    kernel: wp.Kernel,
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    disp: FastSwDispatch,
    rq: SwReflQueue,
    out: OutputArrays,
    n_chunk: int,
  ) -> None:
    """Traces compacted reflection rows, with a fixed grid-stride width on CUDA."""
    args = [geo, mats, lit, cams, env, disp, rq]
    if self._is_cpu:
      n_refl = min(int(host_copy(rq.count)[0]), rq.capacity)
      if n_refl == 0:
        return

      def _bounce_band(a: int, b: int) -> None:
        wp.launch(kernel, dim=b - a, inputs=[*args, n_refl, a], outputs=[out], device=self.device)

      launch_bands(
        kernel.module,
        device=self.device,
        n=n_refl,
        launch=_bounce_band,
        min_band=_SW_FAST_CPU_BOUNCE_BAND,
        per_core=_SW_FAST_CPU_BANDS_PER_CORE,
      )
    else:
      stride = min(n_chunk, _SW_REFL_BOUNCE_STRIDE)
      wp.launch(
        kernel, dim=stride, inputs=[*args, stride, 0], outputs=[out], block_dim=SW_FAST_BLOCK_DIM, device=self.device
      )

  def queue_error(self) -> RuntimeError | None:
    """Return a completed queue fault without waiting for pending device work."""
    return self._fault.error() if self._fault is not None else None

  def close(self) -> None:
    """Drops cached per-frame geometry references and scratch arrays (kernels remain cached)."""
    self._geo_cache = None
    self._samples = None
    self._partial_pixel = None
    self._rq_cache = None
    self._vis_inst = None
    self._vis_t = None
    self._dummy_rs_pos = None
    self._dummy_rs_rot = None
    self._soft_buf = None
    self._unsh_buf = None
    self._soft_meta = None
