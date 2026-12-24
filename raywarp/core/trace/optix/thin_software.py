"""Zero-recompile universal software BVH `ThinTracer` (`SoftwareThinTracer`) for non-RTX GPUs
(A100, H100, H200, Blackwell datacenter, Jetson Orin/Thor) and multi-core CPUs.

Compiles at most 2 fixed universal variants keyed on `(alpha_cutout: bool, world_optics: bool)`
(plus a lazy translucent shadow kernel and rare `world_optics=True` per-world optics variant)
using `LiveUvSoftwareGeometry`, all `ShapeType`s (including deformables), runtime `GEO_ALL`
structure gates, and runtime `BACKFACE_CULLING` switching — triggering 0 recompiles across
different scenes, lighting setups, materials, GI modes, outputs, camera models, and `aa.spp`.

CUDA launches run at `block_dim=64` (keeping `ordered.py`'s 32-bit `__shared__` `NearStack` within
16.3 KiB <= 24 KiB SMEM for higher occupancy and zero bank conflicts) with `cuda_max_registers=128`
(primary/closest) / `80` (shadow) and ZERO host-device syncs (CUDA-graph-safe). CPU launches fan out
across all CPU cores via `device.launch_bands` with lock-free thread-safe float/vec3 atomic
accumulation.
"""

from __future__ import annotations

import dataclasses
import functools
import sys
from typing import TYPE_CHECKING, Final, final

import warp as wp

from raywarp._base.types import RenderOrder, ShapeType
from raywarp.core.kernels import ambient, first_hit, lighting, path_rng, path_wavefront, transport
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_SOME
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_ALPHA,
  OUT_ANY_COLOR,
  OUT_DEPTH,
  OUT_EMISSION,
  OUT_GEOMETRIC,
  OUT_HDR,
  OUT_MATERIAL,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_ROUGHNESS,
  OUT_SEG,
  OUT_SEMANTIC,
  OUT_UV,
  put1,
  put3,
)
from raywarp.core.kernels.abi.rays import (
  CAMERA_RAY,
  SHADOW_RAY,
  AlphaTest,
  FlexPart,
  Hit,
  SoftwareGeometry,
  no_hit,
  ray_skip,
  software_geometry_type,
)
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, u32s
from raywarp.core.kernels.abi.tables import batched, emission_radiance, exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete, device_generic
from raywarp.core.kernels.medium import (
  ERROR_PATH_EVENTS,
  ERROR_PENDING_DEPTH,
  ERROR_SHADOW_EVENTS,
  report,
)
from raywarp.core.kernels.surface import coat_emission
from raywarp.core.kernels.wf_common import (
  CAM_DISTORTION,
  CAM_PINHOLE,
  CL_FLAG_UNCULLED,
  CL_KIND_SHIFT,
  EV_VALID,
  FLAG_SHIFT,
  SH_FLAG_BUDGET,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_SHADOW_AOV,
  SH_FLAG_SOFT,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  START_FOOTPRINT,
  START_PIXEL,
  START_SPREAD,
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_CENTRED_FIRST,
  THIN_CULL,
  THIN_TRANSLUCENT_SHADOWS,
  WAVEFRONT_FAST_FEATURES,
  WF_MODULE_OPTIONS,
  WORLD_MASK,
  ClosestBatch,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
  _apply_jitter,
  _apply_lens_key,
  _apply_rolling_shutter,
  _finite_shadow_ray,
  _scatter_soft_shadow_hit,
  encode_vis_hit,
  event_word,
  flags_kind,
  slot_direction,
  slot_light,
)
from raywarp.core.kernels.wf_common import (
  wf_atomic_add_f32 as _atomic_add_f32,
)
from raywarp.core.kernels.wf_common import (
  wf_atomic_add_vec3 as _atomic_add_vec3,
)
from raywarp.core.pipeline.platform.device import device_caps, launch_bands
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import graph, material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace import frame_structs
from raywarp.core.trace.accel import deformable_bvh, nodes, owners, packed, query
from raywarp.core.trace.rays import camera, primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.context import FrameContext

wp.set_module_options(dict(WF_MODULE_OPTIONS))

# Block size for software thin BVH kernels on CUDA: keeps `ordered.py`'s 32-bit `__shared__`
# `NearStack` (`32 * 64 * (4 + 4) = 16 KiB`) below the 24 KiB SMEM cliff with 0 bank conflicts.
SW_THIN_BLOCK_DIM: Final = 64
# Warp-coherent 2D pixel tile dimensions for primary rays (8x4 = 32 threads = 1 warp).
SW_TILE_W: Final = 8
SW_TILE_H: Final = 4
SW_TILE_THREADS: Final = SW_TILE_W * SW_TILE_H
_SW_DEFAULT_BATCH_LAUNCH_CAP: Final = 524_288
_SW_CPU_BAND: Final = 1024
_SW_CPU_BANDS_PER_CORE: Final = 4

_ALL_SHAPE_TYPES: Final = tuple(int(t) for t in ShapeType)
_UNIVERSAL_TREES: Final = (True, True, True, True, PLANES_SOME)
_UNIVERSAL_BOUND: Final = toggles.GEO_ALL | toggles.high(toggles.MAP_LIVE_UV)
_LIVE_SW_GEO: Final = software_geometry_type(live_uv=True)

_SW_THIN_COMPILE_COUNT: list[int] = [0]


def software_thin_compile_count() -> int:
  """Number of universal software thin-trace kernels created in this process (for zero-recompile
  verification tests)."""
  return _SW_THIN_COMPILE_COUNT[0]


def reset_software_thin_compile_count() -> None:
  """Resets the software thin-trace kernel creation counter (for tests)."""
  _SW_THIN_COMPILE_COUNT[0] = 0


def _batch_launch_cap() -> int:
  """Grid-stride batch launch width cap, respecting `wavefront._BATCH_LAUNCH_CAP` overrides."""
  wf_mod = sys.modules.get("raywarp.core.trace.optix.wavefront")
  if wf_mod is not None:
    return int(getattr(wf_mod, "_BATCH_LAUNCH_CAP", _SW_DEFAULT_BATCH_LAUNCH_CAP))
  return _SW_DEFAULT_BATCH_LAUNCH_CAP


def _sw_module_options() -> dict[str, object]:
  """Warp module options for software thin-trace kernels (`block_dim=64`, direct BVH accessors)."""
  nodes.require_compatible()
  return {**WF_MODULE_OPTIONS, "block_dim": SW_THIN_BLOCK_DIM, "extra_build_options": nodes.BUILD_OPTIONS}


@wp.struct
class TileDispatch:
  """Compact 24 B zero-idiv 8x4 warp-coherent pixel-tile dispatch metadata for `sw_trace_primary`
  (`width == 0`: general linear fallback for multi-camera or partial-image chunks)."""

  width: wp.int32
  height: wp.int32
  tiles_img_mul: wp.uint32
  tiles_x_mul: wp.uint32
  nray_mul: wp.uint32
  shifts: wp.int32


def _fast_div_params(divisor: int) -> tuple[int, int]:
  """Precomputed `(mul, shift)` for exact unsigned integer division `floor(n / divisor)` over
  `0 <= n < 2^31` via `(uint64(n) * mul) >> (31 + shift)` with zero hardware `idiv`."""
  if divisor <= 1:
    return 1 << 31, 0
  shift = (divisor - 1).bit_length()
  mul = ((1 << (31 + shift)) + divisor - 1) // divisor
  return mul, shift


def _make_tile_dispatch(
  width: int,
  height: int,
  chunk_nray: int,
) -> tuple[TileDispatch, int]:
  """Builds a compact `TileDispatch` struct and returns `(td, tiles_per_img * 32)` for an 8x4
  warp-coherent pixel-tile launch."""
  tiles_x = (width + SW_TILE_W - 1) // SW_TILE_W
  tiles_y = (height + SW_TILE_H - 1) // SW_TILE_H
  tiles_per_img = tiles_x * tiles_y
  ti_mul, ti_shift = _fast_div_params(tiles_per_img)
  tx_mul, tx_shift = _fast_div_params(tiles_x)
  nr_mul, nr_shift = _fast_div_params(chunk_nray)
  td = TileDispatch()
  td.width = width
  td.height = height
  td.tiles_img_mul = wp.uint32(ti_mul)
  td.tiles_x_mul = wp.uint32(tx_mul)
  td.nray_mul = wp.uint32(nr_mul)
  td.shifts = ti_shift | (tx_shift << 8) | (nr_shift << 16)
  return td, tiles_per_img * SW_TILE_THREADS


@wp.func_native(
  """
  const unsigned long long prod = (unsigned long long)(unsigned int)n * (unsigned long long)mul;
  return (int)(prod >> (31u + (unsigned int)shift));
  """
)
def _u32_div(n: int, mul: wp.uint32, shift: int) -> int:
  """Exact unsigned integer division `floor(n / d)` via precomputed `(mul, shift)` (zero `idiv`)."""
  ...


@wp.func(inline=True)
def _pixel_to_rayid(rows: int, px: int, py: int, width: int, height: int) -> int:
  """Exact inverse of `camera.thread_pixel(rows, index, width, height)` (zero `idiv` for rows
  1/4/8)."""
  if rows <= 1:
    return py * width + px
  if rows == 4:
    band = py >> 2
    y_in = py & 3
    n = wp.min(4, height - (band << 2))
    return ((band * width) << 2) + px * n + y_in
  if rows == 8:
    band = py >> 3
    y_in = py & 7
    n = wp.min(8, height - (band << 3))
    return ((band * width) << 3) + px * n + y_in
  band = py // rows
  y_in = py - band * rows
  n = wp.min(rows, height - band * rows)
  return band * width * rows + px * n + y_in


@functools.cache
def _make_primary_kernel(  # noqa: C901, PLR0915  # universal primary trace + 8x4 tile dispatch
  alpha_cutout: bool, world_optics: bool = False
) -> wp.Kernel:
  """Builds the universal Stage 1 software primary visibility kernel for `(alpha_cutout,
  world_optics)` (`block_dim=64`, `cuda_max_registers=128`, 8x4 warp-coherent pixel-tile dispatch
  with zero extra `idiv`, and `start_offset` for CPU multi-core)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, _any = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
  )
  closest = query.widen(closest_fn)
  pinhole_ray, _pc = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, _dc = primary.make_camera_rays(primary.DISTORTION)
  bundle_ray, _bc = primary.make_camera_rays(primary.BUNDLE)
  mod_opts = _sw_module_options()

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=128,
    module_options=mod_opts,
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_primary(  # noqa: C901, PLR0915  # 8x4 tiled + linear primary visibility kernel
    geo: SoftwareGeometry,
    cams: Cameras,
    chunk: WavefrontChunk,
    spp: int,
    start_offset: int,
    td: TileDispatch,
    vis: VisBuffer,
  ):
    """Universal software Stage 1 primary visibility trace populating `VisBuffer` (16 B/sample).

    When `td.width > 0`, maps each 32-thread warp to an 8x4 2D pixel tile of one `(world, sub)`
    using bitshifts and precomputed reciprocal multiplies (zero `idiv` in the tile path) and
    writes into the exact canonical `VisBuffer` slot for pixel-identical Stage 2/4 parity.
    """
    spp2 = spp * spp
    slot = int(0)
    worldid = int(-1)
    camid = int(-1)
    px = int(0)
    py = int(0)
    width = int(0)
    height = int(0)
    sub = int(0)

    if td.width > 0:
      tid = start_offset + wp.tid()
      warp_id = tid >> 5
      lane = tid & 31
      lx = lane & 7
      ly = lane >> 3
      tiles_x = (td.width + 7) >> 3
      tiles_per_img = tiles_x * ((td.height + 3) >> 2)
      ws = _u32_div(warp_id, td.tiles_img_mul, td.shifts & 0xFF)
      tile_idx = warp_id - ws * tiles_per_img
      ty = _u32_div(tile_idx, td.tiles_x_mul, (td.shifts >> 8) & 0xFF)
      tx = tile_idx - ty * tiles_x
      px = (tx << 3) | lx
      py = (ty << 2) | ly
      if px >= td.width or py >= td.height:
        return
      if spp == 1:
        w_local, sub = ws, 0
      elif spp == 2:
        w_local, sub = ws >> 2, ws & 3
      elif spp == 4:
        w_local, sub = ws >> 4, ws & 15
      else:
        w_local = ws // spp2
        sub = ws - w_local * spp2
      if w_local >= chunk.chunk_worlds:
        return
      out_unit = chunk.world_offset + w_local
      worldid = camera.launch_world(cams, out_unit)
      ord_vec = cams.order[0]
      rows = camera.order_rows(ord_vec)
      out_ray = _pixel_to_rayid(rows, px, py, td.width, td.height)
      group = camera.order_worlds(ord_vec[0])
      if group == 1:
        slot = (w_local * chunk.chunk_nray + out_ray) * spp2 + sub
      else:
        first = out_unit & (-group)
        size = wp.min(group, chunk.nunit - first)
        r = out_ray * size + (out_unit - first)
        src_u_rel = _u32_div(r, td.nray_mul, (td.shifts >> 16) & 0xFF)
        src_ray = r - src_u_rel * chunk.chunk_nray
        src_w_local = first + src_u_rel - chunk.world_offset
        slot = (src_w_local * chunk.chunk_nray + src_ray) * spp2 + sub
      if worldid < 0:
        encode_vis_hit(vis, slot, no_hit(0.0))
        return
      camid = 0
      width = td.width
      height = td.height
    else:
      slot = start_offset + wp.tid()
      total = chunk.chunk_worlds * chunk.chunk_nray * spp2
      if slot >= total:
        return
      pix_idx = slot // spp2
      sub = slot - pix_idx * spp2
      w_local = pix_idx // chunk.chunk_nray
      local_ray = pix_idx - w_local * chunk.chunk_nray
      unit = chunk.world_offset + w_local
      rayid = chunk.ray_offset + local_ray
      worldid, rayid = camera.launch_ids(cams, chunk.nunit, unit, rayid)
      if worldid < 0:
        encode_vis_hit(vis, slot, no_hit(0.0))
        return
      loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
      if loc[0] == -1:
        encode_vis_hit(vis, slot, no_hit(0.0))
        return
      camid = loc[0]
      px = loc[1]
      py = loc[2]
      width = cams.camera_res[camid][0]
      height = cams.camera_res[camid][1]

    pix = camera.Pixel()
    pix.camid = camid
    pix.worldid = worldid
    pix.lens = cams.lens[camid]
    pix.width = width
    pix.height = height
    pix.px = px
    pix.py = py
    pix.pixelid = py * width + px
    pix.fovy = batched(cams.camera_fovy, worldid, camid)
    pix.intrinsics = batched(cams.camera_intrinsics, worldid, camid)
    pix.distortion = batched(cams.camera_distortion, worldid, camid)
    pix.rot = cams.camera_rot[worldid, camid]
    pix.pos = cams.camera_pos[worldid, camid]
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_jitter(pix, chunk.jitter, worldid)
    pix = _apply_lens_key(pix, chunk.seed)

    centred = spp > 1 and (chunk.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0
    if sub == 0 and (spp == 1 or centred):
      sd, sx, sy = 1, 0, 0
    elif spp == 2:
      sd, sx, sy = 2, sub & 1, sub >> 1
    elif spp == 4:
      sd, sx, sy = 4, sub & 3, sub >> 2
    else:
      sd, sx, sy = spp, sub % spp, sub // spp
    if chunk.cam_model == wp.static(CAM_PINHOLE):
      origin, direction, max_dist, _axis = pinhole_ray(cams, pix, sd, sx, sy)
    elif chunk.cam_model == wp.static(CAM_DISTORTION):
      origin, direction, max_dist, _axis = dist_ray(cams, pix, sd, sx, sy)
    else:
      origin, direction, max_dist, _axis = bundle_ray(cams, pix, sd, sx, sy)
    hit = closest(geo, worldid, origin, direction, max_dist, wp.static(CAMERA_RAY))
    encode_vis_hit(vis, slot, hit)

  return sw_trace_primary


@functools.cache
def _make_closest_kernel(alpha_cutout: bool, world_optics: bool = False) -> wp.Kernel:
  """Builds the universal Stage 3B/3C/GI/Area software closest-hit batch kernel for
  `(alpha_cutout, world_optics)` (`block_dim=64`, `cuda_max_registers=128`)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, _any = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
  )
  closest_unc_fn, _any_unc = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=False,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=False,
    alpha=alpha,
    switches=0,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
  )
  closest = query.widen(closest_fn)
  closest_unculled = query.widen(closest_unc_fn)
  mod_opts = _sw_module_options()

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=128,
    module_options=mod_opts,
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_closest_batch(
    geo: SoftwareGeometry,
    cb: ClosestBatch,
    start_offset: int,
    stride: int,
  ):
    """Universal software batched closest-hit trace (grid-stride, honors `THIN_CULL`,
    `CL_FLAG_UNCULLED` and the ray's kind, `flags_kind`)."""
    n = wp.min(cb.count[0], cb.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      r0 = cb.ray0[i]
      max_dist = r0[3]
      if max_dist <= 0.0:
        encode_vis_hit(cb.vis, i, no_hit(0.0))
      else:
        origin = wp.vec3(r0[0], r0[1], r0[2])
        direction = cb.direction[i]
        wf = cb.meta[i][0]
        worldid = wf & wp.static(WORLD_MASK)
        flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
        skip = ray_skip(flags_kind(flags, wp.static(CL_KIND_SHIFT)))
        if (flags & wp.static(CL_FLAG_UNCULLED)) != 0:
          hit = closest_unculled(geo, worldid, origin, direction, max_dist, skip)
        else:
          hit = closest(geo, worldid, origin, direction, max_dist, skip)
        encode_vis_hit(cb.vis, i, hit)
      i += step

  return sw_trace_closest_batch


@functools.cache
def _make_owners_kernel(model: primary.CameraModel) -> wp.Kernel:
  """Builds the universal software owner-query kernel of camera model `model` (`owners.py`: one
  pixel-centre camera ray per pixel of one camera in one world, no jitter, depth of field or
  rolling shutter; the front pass, then the mover pass where asked)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  ray_fn, _cone = primary.make_camera_rays(model, ray_dof=False)
  owner_cast = owners.make_owner_cast(types=_ALL_SHAPE_TYPES, trees=_UNIVERSAL_TREES, bound=_UNIVERSAL_BOUND)

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, module_options=_sw_module_options())
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_owners(  # noqa: PLR0913 (the query's tables and its outputs)
    geo: SoftwareGeometry,
    cams: Cameras,
    camid: int,
    worldid: int,
    ident: wp.array1d[wp.int32],
    role: wp.array1d[wp.int32],
    rank: wp.array1d[wp.int32],
    excluded: int,
    required: int,
    mover: int,
    max_dist: float,
    ninstance: int,
    # Out:
    front_id: wp.array2d[wp.int32],
    front_depth: wp.array2d[wp.float32],
    front_distance: wp.array2d[wp.float32],
    mover_id: wp.array2d[wp.int32],
  ):
    """The front owner (role & excluded == 0) of pixel (py, px) and, `mover` != 0, its mover owner
    (role & required == required): their `ident`, the front hit's depth and distance from the eye
    (0: no hit)."""
    py, px = wp.tid()
    pix = camera.Pixel()
    pix.camid = camid
    pix.worldid = worldid
    lens = cams.lens[camid]
    lens.aperture_radius = 0.0
    pix.lens = lens
    pix.want_rgb = True
    pix.want_depth = True
    pix.want_seg = True
    pix.width = front_id.shape[1]
    pix.height = front_id.shape[0]
    pix.px = px
    pix.py = py
    pix.pixelid = py * pix.width + px
    pix.fovy = batched(cams.camera_fovy, worldid, camid)
    pix.intrinsics = batched(cams.camera_intrinsics, worldid, camid)
    pix.distortion = batched(cams.camera_distortion, worldid, camid)
    pix.rot = cams.camera_rot[worldid, camid]
    pix.pos = cams.camera_pos[worldid, camid]
    pix.jitter = wp.vec2(0.0, 0.0)
    origin, direction, ray_max, axis = ray_fn(cams, pix, 1, 0, 0)
    # The ray starts on the near plane; distances are the eye's.
    near = camera.near_ray_dist(axis, lens.znear)
    limit = wp.min(ray_max, max_dist - near)
    fid = int(0)
    depth = float(0.0)
    dist = float(0.0)
    mid = int(0)
    if ray_max > 0.0 and limit > 0.0:
      front = owner_cast(geo, worldid, origin, direction, limit, role, rank, excluded, 0, ninstance)
      if front.slot >= 0:
        fid = int(ident[front.slot])
        dist = front.dist + near
        depth = dist * -axis[2]
      if mover != 0:
        moving = owner_cast(geo, worldid, origin, direction, limit, role, rank, required, required, ninstance)
        if moving.slot >= 0:
          mid = int(ident[moving.slot])
    front_id[py, px] = fid
    front_depth[py, px] = depth
    front_distance[py, px] = dist
    mover_id[py, px] = mid

  return sw_trace_owners


@functools.cache
def _make_shadow_kernel(  # noqa: C901, PLR0915 (direct + grid-stride shadow batch kernel factory)
  alpha_cutout: bool, translucent: bool, world_optics: bool = False
) -> wp.Kernel:
  """Builds the universal Stage 3A/GI/Grid/Area software shadow batch kernel for `(alpha_cutout,
  translucent, world_optics)` (`block_dim=64`, `cuda_max_registers=80`). Both opaque
  `any_hit` and translucent `shadow_fn` honor runtime `BACKFACE_CULLING` (set from `THIN_CULL`)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, any_fn = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=False,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
  )
  closest_hit = query.widen(closest_fn)
  any_hit = query.widen(any_fn)
  shadow_fn = (
    query.widen(
      query.make_shadow(
        types=_ALL_SHAPE_TYPES,
        trees=_UNIVERSAL_TREES,
        cull_backfaces=True,
        two_sided=True,
        alpha=alpha,
        switches=toggles.BACKFACE_CULLING,
        bound=_UNIVERSAL_BOUND,
        world_optics=world_optics,
      )
    )
    if translucent
    else None
  )
  mod_opts = _sw_module_options()

  @wp.func(inline=True)
  @concrete(geo=_LIVE_SW_GEO)
  def _sw_shadow_eval_vis(
    geo: SoftwareGeometry, worldid: int, flags: int, origin: wp.vec3, direction: wp.vec3, max_dist: float
  ) -> wp.vec3:
    vis = wp.vec3(0.0)
    did_translucent = False
    if wp.static(translucent):
      if (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0:
        t = shadow_fn(geo, worldid, origin, direction, max_dist)  # pyrefly: ignore[not-callable]
        vis = t if (flags & wp.static(SH_FLAG_TINTED)) != 0 else wp.vec3(t[0])
        did_translucent = True
    if not did_translucent:
      if not any_hit(geo, worldid, origin, direction, max_dist):
        vis = wp.vec3(1.0)
    return vis

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=80,
    module_options=mod_opts,
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_shadow_batch(  # noqa: C901 (direct + compacted soft/hard shadow scatter)
    geo: SoftwareGeometry,
    sq: ShadowBatch,
    direct: int,
    start_offset: int,
    stride: int,
  ):
    """Universal software shadow trace (1-to-1 direct or grid-stride thread-safe atomic scatter)."""
    if direct != 0:
      i = start_offset + wp.tid()
      if i >= sq.capacity:
        return
      r0 = sq.ray0[i]
      max_dist = r0[3]
      if max_dist <= 0.0:
        return
      origin = wp.vec3(r0[0], r0[1], r0[2])
      weight = sq.weight[i]
      meta = sq.meta[i]
      wf = meta[0]
      worldid = wf & wp.static(WORLD_MASK)
      flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = meta[1]
      direction = unpack_unit(wp.cast(meta[2], wp.uint32))
      vis = _sw_shadow_eval_vis(geo, worldid, flags, origin, direction, max_dist)
      if vis[0] == 0.0 and vis[1] == 0.0 and vis[2] == 0.0:
        return
      contrib = wp.cw_mul(weight, vis)
      sq.accum_hdr[dst] = sq.accum_hdr[dst] + contrib
      if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
        sq.accum_direct[dst] = sq.accum_direct[dst] + contrib
      return

    n = wp.min(sq.count[0], sq.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      r0 = sq.ray0[i]
      max_dist = r0[3]
      if max_dist > 0.0:
        origin = wp.vec3(r0[0], r0[1], r0[2])
        weight = sq.weight[i]
        meta = sq.meta[i]
        wf = meta[0]
        worldid = wf & wp.static(WORLD_MASK)
        flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
        dst = meta[1]
        direction = unpack_unit(wp.cast(meta[2], wp.uint32))
        vis = _sw_shadow_eval_vis(geo, worldid, flags, origin, direction, max_dist)
        if (flags & wp.static(SH_FLAG_SOFT)) != 0:
          t_blk = float(-1.0)
          if wp.max(vis[0], wp.max(vis[1], vis[2])) <= 0.001:
            # The nearest blocker the shadow ray sees.
            hb = closest_hit(geo, worldid, origin, direction, max_dist, wp.static(SHADOW_RAY))
            if hb.instance_id != -1:
              t_blk = hb.dist
          _scatter_soft_shadow_hit(sq, i, weight, vis, t_blk)
        if vis[0] != 0.0 or vis[1] != 0.0 or vis[2] != 0.0:
          contrib = wp.cw_mul(weight, vis)
          if (flags & wp.static(SH_FLAG_BUDGET)) != 0:
            _atomic_add_vec3(sq.budget_vis, dst, contrib)
          elif (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
            _atomic_add_f32(sq.shadow_aov, dst, (contrib[0] + contrib[1] + contrib[2]) * wp.static(1.0 / 3.0))
          else:
            _atomic_add_vec3(sq.accum_hdr, dst, contrib)
            if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
              _atomic_add_vec3(sq.accum_direct, dst, contrib)
            if (flags & wp.static(SH_FLAG_INDIRECT)) != 0:
              _atomic_add_vec3(sq.accum_indirect, dst, contrib)
      i += step

  return sw_trace_shadow_batch


@functools.cache
def _make_camera_stack_kernel(
  alpha_cutout: bool, world_optics: bool = False, graphs: bool = False, path: bool = False,
) -> wp.Kernel:
  """Builds the transport's camera stack kernel (`trace_camera_stacks`) for `(alpha_cutout,
  world_optics, graphs)`: one thread per input state rebuilds the medium stack its origin lies in
  (`transport.make_initial_stack`; `graphs`: a scene with graphs of surface leaves)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, _any_fn = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
    accept=query.shell_candidate,
  )
  initial = transport.make_initial_stack(transport.WAVEFRONT_FEATURES, closest_fn, graphs)

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    module_options=_sw_module_options(),
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_camera_stacks(
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    cams: Cameras,
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: transport.TransportWork,
    out: OutputArrays,
  ):
    """When a block starts (CTL_INIT), the medium stack of input state `tid`
    (`transport.InitialStack`: the shells around its origin entered from the farthest, a graph
    surface bounding one branching into its leaves entering the solid by their weights and one
    straight branch). Each combination of branches is a state of its share: the first is the input
    state, the others its pending parents (resumed at their first hit when it ends,
    `transport.push_parent`; past D the block re-runs deeper, CTL_OVERFLOW, or past the last ladder
    shape the frame fails). Nothing before the origin is added: no light or loss of the clipped
    path. The lane's shadow stack holds the walk's crossings meanwhile."""
    k = wp.tid()
    lay = transport.layout_of(words, reals, work.ctl)
    if work.ctl[transport.CTL_INIT] == 0 or k >= work.ctl[transport.CTL_ACTIVE]:
      return
    lane = transport.get_i(lay, lay.in_base, transport.S_LANE, k)
    if lane < 0:
      return
    view = work.media
    view.stack = transport.lane_stack(lay)
    scratch = transport.shadow_stack(lay)
    worldid = transport.get_i(lay, lay.in_base, transport.S_WORLD, k)
    origin = transport.get_v(lay, lay.in_base, transport.S_ORIGIN, k)
    direction = transport.get_v(lay, lay.in_base, transport.S_DIRECTION, k)
    skip = wp.static(CAMERA_RAY)
    pixel = transport.get_i(lay, lay.root_base, transport.R_PIXEL, lane)
    n, events = initial.behind(geo, view, scratch, worldid, origin, direction, lane, skip, pixel)
    if n < 0:
      return
    if events > view.guard:
      report(
        view,
        ERROR_PATH_EVENTS,
        worldid,
        pixel,
        transport.get_i(lay, lay.root_base, transport.R_SAMPLE, lane),
        -1,
        -1,
        events,
        lane,
        0.0,
      )
      return
    footprint = transport.get_f(lay, lay.in_base, transport.S_FOOTPRINT, k)
    camid = transport.get_i(lay, lay.in_base, transport.S_CAMERA, k)
    glane = int(0)
    if wp.static(graphs):
      glane = graph.lane_of(wp.int64(lane), mats.graph_scratch)
    kind = wp.static(graph.RAY_CAMERA)
    total = initial.branches(
      geo, mats, cams, out, view, scratch, worldid, origin, direction, footprint, camid, kind, skip, glane, lane, n, pixel
    )
    depth = int(0)
    start = total - 1
    end = int(-1)
    if wp.static(path):
      # One camera-volume history per colour sample, not one continuation per entrance leaf.
      start = wp.min(int(path_wavefront.random(lay, k, 15) * float(total)), total - 1)
      end = start - 1
    for t in range(start, end, -1):
      size, share = initial.combination(
        geo,
        mats,
        cams,
        out,
        view,
        scratch,
        view.stack,
        worldid,
        origin,
        direction,
        footprint,
        camid,
        kind,
        skip,
        glane,
        lane,
        n,
        t,
        pixel,
      )
      if size < 0:
        return
      transport.set_i(lay, lay.in_base, transport.S_STACK, k, size)
      if wp.static(path):
        transport.set_v(lay, lay.in_base, transport.S_BETA, k, wp.vec3(share * float(total)))
      else:
        transport.set_v(lay, lay.in_base, transport.S_BETA, k, wp.vec3(share))
        transport.set_i(lay, lay.in_base, transport.S_SPLIT, k, depth)
      if not wp.static(path) and t > 0:
        if not transport.push_parent(lay, k, lane, depth, transport.PHASE_EVENT, 0):
          if work.ctl[transport.CTL_STEP] + 1 >= work.ctl[transport.CTL_STEPS]:
            report(
              view,
              ERROR_PENDING_DEPTH,
              worldid,
              transport.get_i(lay, lay.root_base, transport.R_PIXEL, lane),
              transport.get_i(lay, lay.root_base, transport.R_SAMPLE, lane),
              -1,
              -1,
              depth + 1,
              lane,
              0.0,
            )
          wp.atomic_max(work.ctl, transport.CTL_OVERFLOW, depth + 1)
          return
        depth += 1
        wp.atomic_max(work.ctl, transport.CTL_DEEPEST, depth)

  return sw_trace_camera_stacks


@wp.func
def _blocker(hit: Hit) -> float:
  """Distance of a qualified blocker for the penumbra filter (-1: no hit)."""
  return wp.where(hit.instance_id == -1, -1.0, hit.dist)


@wp.func
@device_generic
def _merge_shadow[S](
  # Out:
  sq: S,
  # In:
  i: int,
  dst: int,
  flags: int,
  weight: wp.vec3,
  vis: wp.vec3,
  t_blk: float,
):
  """Merges shadow ray `i` of batch `sq` (a `ShadowBatch` or a `BoundedShadowBatch`) of visibility
  `vis` as `_make_shadow_kernel` does: its penumbra sample (SH_FLAG_SOFT, blocker distance
  `t_blk`), then its weighted contribution to target `dst`'s budget row, shadow AOV or
  accumulators."""
  if (flags & wp.static(SH_FLAG_SOFT)) != 0:
    _scatter_soft_shadow_hit(sq, i, weight, vis, t_blk)
  if vis[0] != 0.0 or vis[1] != 0.0 or vis[2] != 0.0:
    contrib = wp.cw_mul(weight, vis)
    if (flags & wp.static(SH_FLAG_BUDGET)) != 0:
      _atomic_add_vec3(sq.budget_vis, dst, contrib)
    elif (flags & wp.static(SH_FLAG_SHADOW_AOV)) != 0:
      _atomic_add_f32(sq.shadow_aov, dst, (contrib[0] + contrib[1] + contrib[2]) * wp.static(1.0 / 3.0))
    else:
      _atomic_add_vec3(sq.accum_hdr, dst, contrib)
      if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
        _atomic_add_vec3(sq.accum_direct, dst, contrib)
      if (flags & wp.static(SH_FLAG_INDIRECT)) != 0:
        _atomic_add_vec3(sq.accum_indirect, dst, contrib)


@functools.cache
def _make_ordered_shadow_kernel(alpha_cutout: bool, world_optics: bool = False, graphs: bool = False) -> wp.Kernel:
  """Builds the transport's shadow kernel (`trace_ordered_batch`) for `(alpha_cutout,
  world_optics, graphs)`: one thread per lane walks its window's shadow rays in turn through
  `query.make_ordered_shadow`, or with `graphs` (a scene with graphs of surface leaves) through
  `transport.make_graph_shadow`, and merges each as `_make_shadow_kernel` does."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  ordered_shadow = query.make_ordered_shadow(
    transport.WAVEFRONT_FEATURES,
    types=_ALL_SHAPE_TYPES,
    trees=_UNIVERSAL_TREES,
    cull_backfaces=True,
    two_sided=True,
    ordered=False,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
  )
  walk = query.make_shadow_walk(
    types=_ALL_SHAPE_TYPES,
    trees=_UNIVERSAL_TREES,
    cull_backfaces=True,
    two_sided=True,
    ordered=False,
    alpha=alpha,
    switches=toggles.BACKFACE_CULLING,
    bound=_UNIVERSAL_BOUND,
    world_optics=world_optics,
  )
  closest_hit = walk.closest
  graph_shadow = transport.make_graph_shadow(transport.WAVEFRONT_FEATURES, walk) if graphs else None

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    module_options=_sw_module_options(),
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_trace_ordered_batch(
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: transport.TransportWork,
    start_offset: int,
    out: OutputArrays,
  ):
    """The shadow rays of lane `start_offset + tid` in its window, one after another."""
    lane = start_offset + wp.tid()
    lay = transport.layout_of(words, reals, work.ctl)
    if lane >= lay.q:
      return
    sq = transport.bounded_batch(work, lay, lane)
    media = transport.media_view(work, lay)
    valid = sq.words[event_word(sq, lane, wp.static(EV_VALID))]
    if valid <= 0:
      return
    pixel = transport.get_i(lay, lay.out_base, wp.static(START_PIXEL), lane)
    for j in range(valid):
      i = lane * sq.width + j
      r0 = sq.ray0[i]
      max_dist = r0[3]
      if max_dist <= 0.0:
        continue
      origin = wp.vec3(r0[0], r0[1], r0[2])
      weight = sq.weight[i]
      meta = sq.meta[i]
      wf = meta[0]
      worldid = wf & wp.static(WORLD_MASK)
      flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = meta[1]
      direction = slot_direction(sq, i)
      opaque = (flags & wp.static(SH_FLAG_TRANSLUCENT)) == 0
      coverage = not opaque and (flags & wp.static(SH_FLAG_TINTED)) != 0
      li = slot_light(sq, i)
      roots = mats.graph.roots
      t = wp.vec3(0.0)
      if wp.static(graphs):
        t = graph_shadow(geo, mats, cams, out, lit, lay, work, lane, j)
      else:
        n = transport.start_shadow(geo, lay, media, worldid, lit.extras, li, direction, lane, max_dist)
        if n < 0:
          return
        footprint = transport.get_f(lay, lay.out_base, wp.static(START_FOOTPRINT), lane)
        spread = transport.get_f(lay, lay.out_base, wp.static(START_SPREAD), lane)
        t = ordered_shadow(
          geo,
          mats,
          worldid,
          origin,
          direction,
          max_dist,
          media,
          lane,
          n,
          pixel,
          lit.extras,
          li,
          opaque,
          coverage,
          footprint,
          spread,
        )
      vis = t if opaque or coverage else wp.vec3(t[0])
      t_blk = float(-1.0)
      if (flags & wp.static(SH_FLAG_SOFT)) != 0 and wp.max(vis[0], wp.max(vis[1], vis[2])) <= 0.001:
        selection = query.shadow_candidates(media, roots, lit.extras, li, True)
        t_blk = _blocker(closest_hit(geo, worldid, origin, direction, max_dist, wp.static(SHADOW_RAY), selection))
      _merge_shadow(sq, i, dst, flags, weight, vis, t_blk)

  return sw_trace_ordered_batch


@functools.cache
def _make_path_shadow_kernel(world_optics: bool) -> wp.Kernel:
  walk = query.make_shadow_walk(types=_ALL_SHAPE_TYPES, trees=_UNIVERSAL_TREES, cull_backfaces=False,
                                two_sided=True, ordered=False, bound=_UNIVERSAL_BOUND, world_optics=world_optics)
  shadow = path_wavefront.make_shadow(walk)

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, module_options=_sw_module_options())
  @concrete(geo=_LIVE_SW_GEO)
  def trace_path_shadow(
    geo: SoftwareGeometry, mats: LayeredMaterials, lit: Lights, cams: Cameras, out: OutputArrays,
    words: wp.array1d[int], reals: wp.array1d[float], work: transport.TransportWork, limit: int,
  ):
    lane = wp.tid()
    lay = transport.layout_of(words, reals, work.ctl)
    if lane < work.ctl[wp.static(transport.CTL_ROOTS)] and transport.get_i(lay, lay.event_base, wp.static(transport.EV_VALID), lane) > 0:
      if transport._phase(lay, lane) == wp.static(transport.PHASE_SHADOW):
        work.sq.accum_hdr[lane] = shadow(geo, mats, cams, lit, out, lay, work, lane, limit)
        transport.set_i(lay, lay.event_base, wp.static(transport.EV_VALID), lane, 0)

  return trace_path_shadow


@functools.cache
def _make_path_occlusion_kernel(world_optics: bool) -> wp.Kernel:
  _, any_hit = query.make_trace(types=_ALL_SHAPE_TYPES, trees=_UNIVERSAL_TREES, cull_backfaces=False,
                                two_sided=False, ordered=False, bound=_UNIVERSAL_BOUND, world_optics=world_optics)
  occlusion = path_wavefront.make_occlusion(any_hit)

  @wp.kernel(module="unique", enable_backward=False, grid_stride=False, module_options=_sw_module_options())
  @concrete(geo=_LIVE_SW_GEO)
  def trace_path_occlusion(
    geo: SoftwareGeometry, mats: LayeredMaterials, cams: Cameras, out: OutputArrays,
    words: wp.array1d[int], reals: wp.array1d[float], work: transport.TransportWork, sampler: path_rng.Sampler,
  ):
    k = wp.tid()
    if k < work.ctl[wp.static(transport.CTL_ACTIVE)]:
      occlusion(geo, mats, cams, out, transport.layout_of(words, reals, work.ctl), work, sampler, k)

  return trace_path_occlusion


@functools.cache
def _make_parentless_kernels(  # noqa: PLR0915 (the start's stacks, their walks, the merge)
  alpha_cutout: bool, world_optics: bool = False, graphs: bool = False
) -> tuple[wp.Kernel, wp.Kernel]:
  """Builds the kernels of a transport frame's shadow batch without parent paths
  (`trace_parentless`: the GI, light grid and area passes' rays) for `(alpha_cutout,
  world_optics, graphs)`: the walk and the merge of the block's slice of the batch, lane k its ray
  CTL_START + k. The walk rebuilds the medium stack the ray starts in
  (`transport.make_initial_stack`, the graphs run for a shadow ray of render camera 0), walks each
  combination of its branches as the transport's own shadow rays walk
  (`query.make_ordered_shadow`, or with `graphs` `transport.make_graph_walk` above no pending
  parent) and keeps the sum by their shares in the lane's output state; the merge adds the
  slice's to the batch's targets as `_make_shadow_kernel` does unless a ray of the slice needed
  more pending depth than the block's shape holds (the slice is walked again deeper)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  trace_args = {
    "types": _ALL_SHAPE_TYPES,
    "cull_backfaces": True,
    "trees": _UNIVERSAL_TREES,
    "two_sided": True,
    "alpha": alpha,
    "switches": toggles.BACKFACE_CULLING,
    "bound": _UNIVERSAL_BOUND,
    "world_optics": world_optics,
  }
  stack_closest, _ = query.make_trace(ordered=True, accept=query.shell_candidate, **trace_args)
  closest_fn, _ = query.make_trace(ordered=False, **trace_args)
  closest_hit = query.widen(closest_fn)
  f = transport.WAVEFRONT_FEATURES
  initial = transport.make_initial_stack(f, stack_closest, graphs)
  ordered_shadow = query.make_ordered_shadow(f, ordered=False, **trace_args)
  graph_walk = transport.make_graph_walk(f, query.make_shadow_walk(ordered=False, **trace_args)) if graphs else None

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    module_options=_sw_module_options(),
  )
  @concrete(geo=_LIVE_SW_GEO)
  def sw_walk_parentless(
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: transport.TransportWork,
    sq: ShadowBatch,
    start_offset: int,
    out: OutputArrays,
  ):
    """The visibility of the slice's ray of lane `start_offset + tid` (see
    `_make_parentless_kernels`)."""
    lane = start_offset + wp.tid()
    lay = transport.layout_of(words, reals, work.ctl)
    if lane >= work.ctl[transport.CTL_ROOTS]:
      return
    s = lay.out_base
    transport.set_i(lay, s, transport.S_LANE, lane, -1)
    i = work.ctl[transport.CTL_START] + lane
    r0 = sq.ray0[i]
    max_dist = r0[3]
    if max_dist <= 0.0:
      return
    origin = wp.vec3(r0[0], r0[1], r0[2])
    meta = sq.meta[i]
    worldid = meta[0] & wp.static(WORLD_MASK)
    flags = (meta[0] >> wp.static(FLAG_SHIFT)) & 0xFF
    direction = unpack_unit(wp.cast(meta[2], wp.uint32))
    opaque = (flags & wp.static(SH_FLAG_TRANSLUCENT)) == 0
    view = transport.media_view(work, lay)
    # No parent path holds the lane's own stack: it keeps the start's crossings.
    skip = wp.static(SHADOW_RAY)
    n, events = initial.behind(geo, view, view.stack, worldid, origin, direction, lane, skip, -1)
    if n < 0:
      return
    if events > view.guard:
      report(view, ERROR_SHADOW_EVENTS, worldid, -1, i, -1, -1, events, lane, max_dist)
      return
    glane = int(0)
    if wp.static(graphs):
      glane = graph.lane_of(wp.int64(lane), mats.graph_scratch)
    shadow_ray = wp.static(graph.RAY_SHADOW)
    total = initial.branches(
      geo, mats, cams, out, view, view.stack, worldid, origin, direction, 0.0, 0, shadow_ray, skip, glane, lane, n, -1
    )
    at = transport.ShadowStart()
    at.worldid = worldid
    at.origin = origin
    at.direction = direction
    at.max_dist = max_dist
    at.opaque = opaque
    at.coverage = not opaque and (flags & wp.static(SH_FLAG_TINTED)) != 0
    at.li = -1
    at.pixel = -1
    at.camid = 0
    at.depth = 0
    at.footprint = 0.0
    at.spread = 0.0
    at.channel = transport.CHANNEL_RGB
    t = wp.vec3(0.0)
    for c in range(total):
      size, share = initial.combination(
        geo,
        mats,
        cams,
        out,
        view,
        view.stack,
        view.shadow,
        worldid,
        origin,
        direction,
        0.0,
        0,
        shadow_ray,
        skip,
        glane,
        lane,
        n,
        c,
        -1,
      )
      if size < 0:
        return
      if share <= 0.0:
        continue
      if wp.static(graphs):
        t += share * graph_walk(geo, mats, cams, out, lit, lay, work, lane, i, at, size)
      else:
        t += share * ordered_shadow(
          geo,
          mats,
          worldid,
          origin,
          direction,
          max_dist,
          view,
          lane,
          size,
          -1,
          lit.extras,
          -1,
          opaque,
          at.coverage,
          at.footprint,
          at.spread,
        )
    vis = t if opaque or at.coverage else wp.vec3(t[0])
    t_blk = float(-1.0)
    if (flags & wp.static(SH_FLAG_SOFT)) != 0 and wp.max(vis[0], wp.max(vis[1], vis[2])) <= 0.001:
      t_blk = _blocker(closest_hit(geo, worldid, origin, direction, max_dist, skip))
    transport.set_v(lay, s, transport.S_BETA, lane, vis)
    transport.set_f(lay, s, transport.S_REMAINING, lane, t_blk)
    transport.set_i(lay, s, transport.S_LANE, lane, lane)

  @wp.kernel(
    module="unique",
    enable_backward=False,
    grid_stride=False,
    module_options=_sw_module_options(),
  )
  def sw_merge_parentless(
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: transport.TransportWork,
    sq: ShadowBatch,
  ):
    """The visibility of the slice's ray of lane `tid` into its target (see
    `_make_parentless_kernels`)."""
    lane = wp.tid()
    lay = transport.layout_of(words, reals, work.ctl)
    if work.ctl[transport.CTL_OVERFLOW] > 0 or lane >= work.ctl[transport.CTL_ROOTS]:
      return
    s = lay.out_base
    if transport.get_i(lay, s, transport.S_LANE, lane) < 0:
      return
    i = work.ctl[transport.CTL_START] + lane
    meta = sq.meta[i]
    flags = (meta[0] >> wp.static(FLAG_SHIFT)) & 0xFF
    vis = transport.get_v(lay, s, transport.S_BETA, lane)
    _merge_shadow(sq, i, meta[1], flags, sq.weight[i], vis, transport.get_f(lay, s, transport.S_REMAINING, lane))

  return sw_walk_parentless, sw_merge_parentless


def _build_universal_sw_geo(
  ctx: FrameContext,
  frame: Frame,
  *,
  cull: bool,
  hidden_flex: wp.array[FlexPart, [int]] | None,
) -> SoftwareGeometry:
  """Builds a `LiveUvSoftwareGeometry` struct with universal `GEO_ALL | high(MAP_LIVE_UV)` bits,
  runtime `BACKFACE_CULLING` toggle, and optional hidden deformables for `THIN_BAKE_MASK`."""
  scene = ctx.scene
  flex = scene.deformables
  sw = ctx.software
  eff = ctx.effective
  rot_trace = sw.rot_trace if sw.rot_trace is not None else frame.instance_rot

  geo = frame_structs._common(_LIVE_SW_GEO(), ctx, frame, live_uv=True)
  word = (
    (toggles.GEO_PLANES if eff.planes != 0 else 0)
    | (toggles.GEO_WORLD if eff.world_tree and sw.bvh is not None and sw.bvh.bvh_id != 0 else 0)
    | (toggles.GEO_SHARED if eff.shared and sw.bvh is not None and sw.bvh.shared_bvh_id != 0 else 0)
    | (toggles.GEO_COMPACT if eff.compact_poses else 0)
    | (toggles.GEO_VISIBLE if eff.visibility else 0)
    | (toggles.GEO_SHARED_VISIBLE if eff.visibility and eff.shared else 0)
    | (toggles.high(toggles.MAP_LIVE_UV) if eff.live_material_uv else 0)
    | (toggles.high(toggles.MAP_OPACITY) if eff.opacity_map else 0)
    | (toggles.high(toggles.MAT_VERTEX_COLORS) if eff.vertex_colors else 0)
  )
  toggles.store(geo, word)

  rt = toggles.of(eff)
  if cull:
    rt.flags |= toggles.BACKFACE_CULLING
  else:
    rt.flags &= ~toggles.BACKFACE_CULLING
  geo.rt = rt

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
  if hidden_flex is not None:
    geo.flex_part = hidden_flex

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


@final
class SoftwareThinTracer:
  """Zero-recompile universal software BVH implementation of `ThinTracer` for non-RTX GPUs and
  multi-core CPUs."""

  def __init__(self, device: wp.Device) -> None:
    """Creates a universal software thin tracer executing on `device`."""
    self.device = device
    self._is_cpu = device_caps(device).kind == "cpu"
    self._geo_cache: dict[tuple[bool, bool], tuple[Frame, tuple[object, ...], SoftwareGeometry]] = {}
    self._hidden_flex: tuple[int, wp.array[FlexPart, [int]]] | None = None

  def _get_hidden_flex(self, ctx: FrameContext) -> wp.array[FlexPart, [int]] | None:
    if ctx.scene.deformables.count == 0 or ctx.software.bvh is None:
      return None
    parts = ctx.software.bvh.deformables.parts
    ptr = int(parts.ptr or 0)
    cached = self._hidden_flex
    if cached is not None and cached[0] == ptr:
      return cached[1]
    hid = deformable_bvh.hidden(parts)
    self._hidden_flex = (ptr, hid)
    return hid

  def _sw_geo(self, ctx: FrameContext, frame: Frame, *, bake: bool, cull: bool) -> SoftwareGeometry:
    """Returns cached `LiveUvSoftwareGeometry` for `(ctx, frame, bake, cull)`."""
    sw = ctx.software
    bvh_id = int(sw.bvh.bvh_id) if sw.bvh is not None else 0
    shared_bvh_id = int(sw.bvh.shared_bvh_id) if sw.bvh is not None else 0
    flex_ptr = int(sw.bvh.deformables.parts.ptr or 0) if sw.bvh is not None else 0
    rot_ptr = int(sw.rot_trace.ptr or 0) if sw.rot_trace is not None else 0
    mesh_ptr = int(sw.mesh_bvh_id.ptr or 0)
    key: tuple[object, ...] = (ctx.generation, id(frame), bvh_id, shared_bvh_id, flex_ptr, rot_ptr, mesh_ptr)
    slot = (bake, cull)
    cached = self._geo_cache.get(slot)
    if cached is not None and cached[1] == key and frame.same(cached[0]):
      return cached[2]
    hidden = self._get_hidden_flex(ctx) if bake else None
    sw_geo = _build_universal_sw_geo(ctx, frame, cull=cull, hidden_flex=hidden)
    self._geo_cache[slot] = (frame, key, sw_geo)
    return sw_geo

  def _use_bands(self) -> bool:
    """Whether to fan launches across CPU cores."""
    return self._is_cpu

  def trace_primary(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,  # noqa: ARG002
    cams: Cameras,
    chunk: WavefrontChunk,
    vis: VisBuffer,
    spp: int,
  ) -> None:
    """Traces Stage 1 primary visibility rays through universal software BVHs into `vis`."""
    spp2 = spp * spp
    total = chunk.chunk_worlds * chunk.chunk_nray * spp2
    if total <= 0:
      return
    td = TileDispatch()
    launch_n = total
    sizes = getattr(ctx.cameras, "sizes", ())
    if (
      len(sizes) == 1
      and cams.nrender == 1
      and chunk.ray_offset == 0
      and chunk.chunk_nray == sizes[0][0] * sizes[0][1]
      and (chunk.chunk_worlds == chunk.nunit or chunk.nunit < camera.MIXED_WORLDS)
    ):
      w, h = int(sizes[0][0]), int(sizes[0][1])
      td, tile_threads = _make_tile_dispatch(w, h, chunk.chunk_nray)
      launch_n = chunk.chunk_worlds * spp2 * tile_threads
    eff = ctx.effective
    alpha_cutout = bool(chunk.trace_flags & THIN_ALPHA_CUTOUT)
    bake = bool(chunk.trace_flags & THIN_BAKE_MASK)
    cull = bool(chunk.trace_flags & THIN_CULL)
    k_prim = _make_primary_kernel(alpha_cutout, eff.world_optics)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(k_prim, dim=b - a, inputs=[sw_geo, cams, chunk, spp, a, td, vis], device=self.device)

      launch_bands(
        k_prim.module, device=self.device, n=launch_n, launch=_band, min_band=_SW_CPU_BAND, per_core=_SW_CPU_BANDS_PER_CORE
      )
    else:
      wp.launch(
        k_prim,
        dim=launch_n,
        inputs=[sw_geo, cams, chunk, spp, 0, td, vis],
        block_dim=SW_THIN_BLOCK_DIM,
        device=self.device,
      )

  def trace_closest_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,  # noqa: ARG002
    cams: Cameras,  # noqa: ARG002
    chunk: WavefrontChunk,
    cb: ClosestBatch,
    *,
    max_count: int | None = None,
  ) -> None:
    """Traces Stage 3B/3C/GI/Area closest-hit batch `cb` through universal software BVHs
    (zero D2H syncs on CUDA; multi-core banded on CPU)."""
    eff = ctx.effective
    alpha_cutout = bool(chunk.trace_flags & THIN_ALPHA_CUTOUT)
    bake = bool(chunk.trace_flags & THIN_BAKE_MASK)
    cull = bool(chunk.trace_flags & THIN_CULL)
    cap_limit = _batch_launch_cap()
    cap = cb.capacity if max_count is None else min(cb.capacity, max_count)
    launch_n = min(cap, cap_limit)
    if launch_n <= 0:
      return
    k_closest = _make_closest_kernel(alpha_cutout, eff.world_optics)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(k_closest, dim=b - a, inputs=[sw_geo, cb, a, launch_n], device=self.device)

      launch_bands(
        k_closest.module,
        device=self.device,
        n=launch_n,
        launch=_band,
        min_band=_SW_CPU_BAND,
        per_core=_SW_CPU_BANDS_PER_CORE,
      )
    else:
      wp.launch(
        k_closest,
        dim=launch_n,
        inputs=[sw_geo, cb, 0, launch_n],
        block_dim=SW_THIN_BLOCK_DIM,
        device=self.device,
      )

  def trace_shadow_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    geo: WavefrontGeo,  # noqa: ARG002
    cams: Cameras,  # noqa: ARG002
    chunk: WavefrontChunk,
    sq: ShadowBatch,
    *,
    max_count: int | None = None,
    direct: bool = False,
  ) -> None:
    """Traces Stage 3A/GI/Grid/Area shadow batch `sq` through universal software BVHs
    (zero D2H syncs on CUDA; multi-core banded on CPU; honors `THIN_CULL` & `THIN_BAKE_MASK`)."""
    eff = ctx.effective
    alpha_cutout = bool(chunk.trace_flags & THIN_ALPHA_CUTOUT)
    translucent = bool(chunk.trace_flags & THIN_TRANSLUCENT_SHADOWS)
    bake = bool(chunk.trace_flags & THIN_BAKE_MASK)
    cull = bool(chunk.trace_flags & THIN_CULL)
    cap_limit = _batch_launch_cap()
    cap = sq.capacity if max_count is None else min(sq.capacity, max_count)
    launch_n = cap if direct else min(cap, cap_limit)
    if launch_n <= 0:
      return
    k_shadow = _make_shadow_kernel(alpha_cutout, translucent, eff.world_optics)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    direct_i = int(direct)
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(k_shadow, dim=b - a, inputs=[sw_geo, sq, direct_i, a, launch_n], device=self.device)

      launch_bands(
        k_shadow.module,
        device=self.device,
        n=launch_n,
        launch=_band,
        min_band=_SW_CPU_BAND,
        per_core=_SW_CPU_BANDS_PER_CORE,
      )
    else:
      wp.launch(
        k_shadow,
        dim=launch_n,
        inputs=[sw_geo, sq, direct_i, 0, launch_n],
        block_dim=SW_THIN_BLOCK_DIM,
        device=self.device,
      )

  def trace_owners(  # noqa: PLR0913 (the query's tables and its outputs)
    self,
    ctx: FrameContext,
    frame: Frame,
    cams: Cameras,
    *,
    camid: int,
    worldid: int,
    tables: tuple[wp.array, wp.array, wp.array],
    excluded: int,
    required: int | None,
    max_dist: float,
    out: tuple[wp.array, wp.array, wp.array, wp.array],
  ) -> None:
    """Traces the owner query (`_make_owners_kernel`) of camera `camid` in world `worldid` into
    `out` (front id, front depth, front distance, mover id; each (height, width)); `tables`:
    (ident, role, rank), one entry per instance, then per deformable."""
    k_owners = _make_owners_kernel(ctx.camera_model)
    sw_geo = self._sw_geo(ctx, frame, bake=False, cull=False)
    height, width = out[0].shape
    wp.launch(
      k_owners,
      dim=(height, width),
      inputs=[
        sw_geo,
        cams,
        camid,
        worldid,
        *tables,
        excluded,
        0 if required is None else required,
        int(required is not None),
        max_dist,
        ctx.scene.ninstance,
      ],
      outputs=list(out),
      block_dim=SW_THIN_BLOCK_DIM,
      device=self.device,
    )

  def trace_ordered_batch(
    self,
    ctx: FrameContext,
    frame: Frame,
    structs: tuple[LayeredMaterials, Lights, Cameras, OutputArrays],
    words: wp.array,
    work: transport.TransportWork,
    lanes: int,
    *,
    alpha_cutout: bool,
    cull: bool,
    graphs: bool,
  ) -> None:
    """Traces the current shadow window of each transport lane of the block in the pool `words`
    (at most `lanes`; `_make_ordered_shadow_kernel`, through graph surfaces with `graphs`): each
    lane's in emission order, the lanes in parallel."""
    if lanes <= 0:
      return
    mats, lit, cams, out = structs
    k = _make_ordered_shadow_kernel(alpha_cutout, ctx.effective.world_optics, graphs)
    sw_geo = self._sw_geo(ctx, frame, bake=False, cull=cull)
    reals = words.view(wp.float32)
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(k, dim=b - a, inputs=[sw_geo, mats, lit, cams, words, reals, work, a], outputs=[out], device=self.device)

      launch_bands(k.module, device=self.device, n=lanes, launch=_band, min_band=_SW_CPU_BAND, per_core=_SW_CPU_BANDS_PER_CORE)
    else:
      wp.launch(
        k,
        dim=lanes,
        inputs=[sw_geo, mats, lit, cams, words, reals, work, 0],
        outputs=[out],
        block_dim=SW_THIN_BLOCK_DIM,
        device=self.device,
      )

  def trace_path_shadow(
    self, ctx: FrameContext, frame: Frame, structs: tuple[LayeredMaterials, Lights, Cameras, OutputArrays],
    words: wp.array, work: transport.TransportWork, lanes: int, limit: int,
  ) -> None:
    k = _make_path_shadow_kernel(ctx.effective.world_optics)
    geo = self._sw_geo(ctx, frame, bake=False, cull=False)
    mats, lit, cams, out = structs
    wp.launch(k, dim=lanes, inputs=[geo, mats, lit, cams, out, words, words.view(wp.float32), work, limit],
              block_dim=SW_THIN_BLOCK_DIM, device=self.device)

  def trace_path_occlusion(
    self, ctx: FrameContext, frame: Frame, structs: tuple[LayeredMaterials, Cameras, OutputArrays],
    words: wp.array, work: transport.TransportWork, lanes: int, sampler: path_rng.Sampler,
  ) -> None:
    """The occlusion values the graphs read at the hits of the closest batch just traced."""
    k = _make_path_occlusion_kernel(ctx.effective.world_optics)
    geo = self._sw_geo(ctx, frame, bake=False, cull=False)
    wp.launch(k, dim=lanes, inputs=[geo, *structs, words, words.view(wp.float32), work, sampler],
              block_dim=SW_THIN_BLOCK_DIM, device=self.device)

  def trace_parentless(
    self,
    ctx: FrameContext,
    frame: Frame,
    structs: tuple[LayeredMaterials, Lights, Cameras, OutputArrays],
    sq: ShadowBatch,
    words: wp.array,
    work: transport.TransportWork,
    lanes: int,
    *,
    alpha_cutout: bool,
    cull: bool,
    bake: bool,
    graphs: bool,
  ) -> None:
    """Walks the block's slice of shadow batch `sq`, rays without parent paths, each from the
    medium stack it starts in (at most `lanes`; through graph surfaces with `graphs`), and merges
    it into the batch's targets unless it overflowed (`_make_parentless_kernels`)."""
    mats, lit, cams, out = structs
    walk, merge = _make_parentless_kernels(alpha_cutout, ctx.effective.world_optics, graphs)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    reals = words.view(wp.float32)
    dev = self.device
    if self._use_bands():

      def _band(a: int, b: int) -> None:
        wp.launch(walk, dim=b - a, inputs=[sw_geo, mats, lit, cams, words, reals, work, sq, a], outputs=[out], device=dev)

      launch_bands(walk.module, device=dev, n=lanes, launch=_band, min_band=_SW_CPU_BAND, per_core=_SW_CPU_BANDS_PER_CORE)
    else:
      wp.launch(
        walk,
        dim=lanes,
        inputs=[sw_geo, mats, lit, cams, words, reals, work, sq, 0],
        outputs=[out],
        block_dim=SW_THIN_BLOCK_DIM,
        device=dev,
      )
    wp.launch(merge, dim=lanes, inputs=[words, reals, work, sq], block_dim=SW_THIN_BLOCK_DIM, device=dev)

  def trace_camera_stacks(
    self,
    ctx: FrameContext,
    frame: Frame,
    structs: tuple[LayeredMaterials, Cameras, OutputArrays],
    words: wp.array,
    work: transport.TransportWork,
    lanes: int,
    *,
    alpha_cutout: bool,
    cull: bool,
    graphs: bool,
    path: bool = False,
  ) -> None:
    """Fills the medium stack of each of the transport block's input states (at most `lanes`) with
    the shells its origin lies in, the graph surfaces bounding them crossed forwards with `graphs`
    (`_make_camera_stack_kernel`)."""
    mats, cams, out = structs
    k = _make_camera_stack_kernel(alpha_cutout, ctx.effective.world_optics, graphs, path)
    sw_geo = self._sw_geo(ctx, frame, bake=False, cull=cull)
    reals = words.view(wp.float32)
    wp.launch(
      k, dim=lanes, inputs=[sw_geo, mats, cams, words, reals, work], outputs=[out],
      block_dim=SW_THIN_BLOCK_DIM, device=self.device,
    )

  def close(self) -> None:
    """Drops cached per-frame geometry references (universal kernels remain process-cached)."""
    self._geo_cache.clear()
    self._hidden_flex = None


# ---------------------------------------------------------------------------
# Shared inline software fast-path definitions (imported by both
# `thin_fast_software.py` and lazy `thin_fast_software_rich.py` with 0 cycle)
# ---------------------------------------------------------------------------

SW_FAST_BLOCK_DIM: Final = 256
SW_FAST_MAX_REGISTERS: Final[int | None] = 128
SW_FAST_MAX_LIGHTS: Final = 16

OUT_RICH_AOVS: Final = (
  OUT_ALBEDO
  | OUT_NORMAL
  | OUT_GEOMETRIC
  | OUT_SEMANTIC
  | OUT_POSITION
  | OUT_UV
  | OUT_MATERIAL
  | OUT_ROUGHNESS
  | OUT_METALLIC
  | OUT_EMISSION
)

_SW_FAST_PRIM_SHAPES: Final = (
  int(ShapeType.PLANE),
  int(ShapeType.SPHERE),
  int(ShapeType.CAPSULE),
  int(ShapeType.BOX),
  int(ShapeType.ELLIPSOID),
  int(ShapeType.CYLINDER),
)
_SW_FAST_MESH_SHAPES: Final = (*_SW_FAST_PRIM_SHAPES, int(ShapeType.MESH))
_SW_FAST_ALL_SHAPES: Final = tuple(int(t) for t in ShapeType if t != ShapeType.FLEX)
_SW_FAST_FLEX_SHAPES: Final = tuple(int(t) for t in ShapeType)
_SW_FAST_MESH_TYPES: Final = frozenset({int(ShapeType.MESH), int(ShapeType.SDF), int(ShapeType.HFIELD)})
_SW_FAST_EXOTIC_MESH_TYPES: Final = frozenset({int(ShapeType.SDF), int(ShapeType.HFIELD)})
_SW_FAST_TREES: Final = (True, True, True, True, PLANES_SOME)
_SW_FAST_SHARED_TREES: Final = (False, True, True, False, 0)

FastSwGeo = _LIVE_SW_GEO

_SW_FAST_BASE_SWITCHES: Final = (
  toggles.BACKFACE_CULLING | toggles.SHADOWS | toggles.HEADLIGHT | toggles.GI | toggles.ENV_LIT | toggles.ENV_BACKGROUND
)
_SW_FAST_BASE_BOUND: Final = (
  toggles.GEO_ALL
  | toggles.CLASS_COAT
  | toggles.CLASS_LAYERS
  | toggles.SCENE_SPOT
  | toggles.SCENE_TWO_SIDED
  | toggles.SCENE_HORIZON_FADE
  | toggles.SETTING_GI
  | toggles.SETTING_ENV_LIT
  | toggles.high(toggles.SHADOWS | toggles.BACKFACE_CULLING)
)
_SW_FAST_TEX_BOUND: Final = (
  _SW_FAST_BASE_BOUND
  | toggles.CLASS_BASE_MAP
  | toggles.CLASS_MAPS
  | toggles.high(
    toggles.MAP_NORMAL
    | toggles.MAP_ORM
    | toggles.MAP_EMISSIVE
    | toggles.MAP_UV_SETS
    | toggles.MAP_WORLD_UV
    | toggles.MAP_LIVE_UV
    | toggles.MAT_VERTEX_COLORS
  )
)

_SW_FAST_MESH_FEATURES: Final = dataclasses.replace(
  WAVEFRONT_FAST_FEATURES,
  shape_types=_SW_FAST_MESH_SHAPES,
  traversal="software",
  ordered_traversal=True,
  max_registers=SW_FAST_MAX_REGISTERS or 0,
  block_dim=SW_FAST_BLOCK_DIM,
  light_forms=0,
  shadow_samples=1,
  sun_disc=False,
  translucent_shadows=False,
  tinted_shadows=False,
  glossy=0,
  reflection_shadows=0,
  clearcoat=True,
  coat_layer=True,
  alpha_cutout=False,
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
  run_sampling=False,
  run_counts=False,
  switches=_SW_FAST_BASE_SWITCHES,
  bound=_SW_FAST_BASE_BOUND,
)

_SW_FAST_PRIMS_FEATURES: Final = dataclasses.replace(
  _SW_FAST_MESH_FEATURES,
  shape_types=_SW_FAST_PRIM_SHAPES,
  ordered_traversal=False,
  vertex_normals=False,
)

_SW_FAST_TEX_FEATURES: Final = dataclasses.replace(
  _SW_FAST_MESH_FEATURES,
  shape_types=_SW_FAST_ALL_SHAPES,
  textures=True,
  anisotropy=1,
  base_color_map=True,
  normal_map=True,
  orm_map=True,
  emissive_map=True,
  scaled_normal_map=True,
  coat_normal=True,
  uv_maps=True,
  live_material_uv=True,
  world_uv=True,
  vertex_colors=True,
  bound=_SW_FAST_TEX_BOUND,
)

_SW_FAST_COMPILE_COUNT: list[int] = [0]


def _record_sw_fast_compile() -> None:
  """Increments the inline software fast kernel creation counter (shared with `rich`)."""
  _SW_FAST_COMPILE_COUNT[0] += 1


def sw_fast_compile_count() -> int:
  """Number of inline software fast kernels created in this process (for zero-recompile tests)."""
  return _SW_FAST_COMPILE_COUNT[0]


def reset_sw_fast_compile_count() -> None:
  """Resets the inline software fast kernel creation counter (for tests)."""
  _SW_FAST_COMPILE_COUNT[0] = 0


@wp.struct
class FastSwDispatch:
  """Compact zero-`idiv` 8x4 warp-coherent pixel tile & 1-thread-per-sample dispatch descriptor."""

  total_threads: wp.int64
  single_cam: wp.int32
  nunit: wp.int32
  nray: wp.int32
  width: wp.int32
  height: wp.int32
  tiles_x: wp.int32
  tiles_per_world: wp.int32
  tile_ncam: wp.int32
  inv_tpw_mul: wp.uint32
  inv_tpw_shift: wp.int32
  inv_ncam_mul: wp.uint32
  inv_ncam_shift: wp.int32
  inv_tx_mul: wp.uint32
  inv_tx_shift: wp.int32
  inv_nray_mul: wp.uint32
  inv_nray_shift: wp.int32
  spp: wp.int32
  inv_spp2_mul: wp.uint32
  inv_spp2_shift: wp.int32
  inv_spp_mul: wp.uint32
  inv_spp_shift: wp.int32
  cam_model: wp.int32
  centred: wp.int32
  npix_world: wp.int32
  seed_ptr: wp.uint64
  jitter_ptr: wp.uint64
  vis_inst_ptr: wp.uint64
  vis_t_ptr: wp.uint64
  temporal_frame_ptr: wp.uint64
  soft_filter: wp.int32
  soft_buf_ptr: wp.uint64
  unsh_buf_ptr: wp.uint64
  soft_meta_ptr: wp.uint64


@wp.func(inline=True)
def _barrett_div(n: int, mul: wp.uint32, shift: int) -> int:
  """Division-free `n // d` via precomputed Barrett `(mul, shift)` for `0 <= n < 2**31`."""
  return int((wp.uint64(n) * wp.uint64(mul)) >> wp.uint64(shift))


def _sw_fast_module_options(*, optimization_level: int | None = None) -> dict[str, object]:
  """Warp module options for inline software fast kernels (`block_dim=256`, BVH accessors)."""
  nodes.require_compatible()
  opts: dict[str, object] = {
    **WF_MODULE_OPTIONS,
    "block_dim": SW_FAST_BLOCK_DIM,
    "extra_build_options": nodes.BUILD_OPTIONS,
  }
  if optimization_level is not None:
    opts["optimization_level"] = optimization_level
  return opts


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
    f = dataclasses.replace(
      _SW_FAST_TEX_FEATURES,
      anisotropy=toggles.TAPS_CAPACITY if use_aniso else 1,
      switches=_SW_FAST_TEX_FEATURES.switches | (toggles.ANISOTROPY if use_aniso else 0),
    )
    shapes = _SW_FAST_ALL_SHAPES
    k_name = "sw_fast_pbr_aov_aniso" if use_aniso else "sw_fast_pbr_aov"
    use_ordered = False
  elif textures:
    f = _SW_FAST_TEX_FEATURES
    if use_aniso:
      f = dataclasses.replace(
        f, anisotropy=toggles.TAPS_CAPACITY, switches=f.switches | toggles.ANISOTROPY
      )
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
    start_offset: wp.int64,
    # Out:
    out: OutputArrays,
  ):
    """Single-pass 1-SPP inline software BVH trace + opaque PBR + clearcoat + GI + shadows."""
    slot = start_offset + wp.int64(wp.tid())
    if slot >= disp.total_threads:
      return

    pix = camera.Pixel()
    pix.camid = -1
    worldid = int(-1)
    use_tiled = disp.single_cam != 0
    if wp.static(not aov):
      use_tiled = use_tiled and cams.order[0][0] == wp.static(int(RenderOrder.TILED))
    if use_tiled:
      unit, camid, px, py = _decode_tiled_xy(disp, int(slot >> wp.int64(5)), int(slot & wp.int64(31)))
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
        if slot >= wp.int64(disp.nunit) * wp.int64(disp.nray):
          return
      nray64 = wp.int64(disp.nray)
      unit = int(slot // nray64)
      rayid = int(slot - wp.int64(unit) * nray64)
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

    hit = closest(geo, worldid, origin, direction, max_dist, wp.static(CAMERA_RAY))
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
