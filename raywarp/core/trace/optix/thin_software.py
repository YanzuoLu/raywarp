"""Zero-recompile universal software BVH `ThinTracer` (`SoftwareThinTracer`) for non-RTX GPUs
(A100, H100, H200, Blackwell datacenter, Jetson Orin/Thor) and multi-core CPUs.

Compiles at most 2 fixed universal variants keyed on `(alpha_cutout: bool, counters: bool)`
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

from raywarp._base.types import NO_SHADOW, ShapeType
from raywarp.core.kernels.abi import counters as counters_lib
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_SOME
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_EMISSION,
  OUT_GEOMETRIC,
  OUT_MATERIAL,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_ROUGHNESS,
  OUT_SEMANTIC,
  OUT_UV,
)
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  AlphaTest,
  FlexPart,
  SoftwareGeometry,
  no_hit,
  software_geometry_type,
)
from raywarp.core.kernels.abi.structs import Cameras
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  CAM_DISTORTION,
  CAM_PINHOLE,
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
  _apply_rolling_shutter,
  _scatter_soft_shadow_hit,
  encode_vis_hit,
)
from raywarp.core.kernels.wf_common import (
  wf_atomic_add_f32 as _atomic_add_f32,
)
from raywarp.core.kernels.wf_common import (
  wf_atomic_add_vec3 as _atomic_add_vec3,
)
from raywarp.core.pipeline.platform.device import device_caps, launch_bands
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace import frame_structs
from raywarp.core.trace.accel import deformable_bvh, nodes, packed, query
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
  alpha_cutout: bool, counters: bool, world_optics: bool = False
) -> wp.Kernel:
  """Builds the universal Stage 1 software primary visibility kernel for `(alpha_cutout, counters,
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
    counted=counters,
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
    if wp.static(counters):
      counters_lib.add(geo, worldid, wp.static(counters_lib.CLOSEST), 1)
    hit = closest(geo, worldid, origin, direction, max_dist)
    encode_vis_hit(vis, slot, hit)

  return sw_trace_primary


@functools.cache
def _make_closest_kernel(alpha_cutout: bool, counters: bool, world_optics: bool = False) -> wp.Kernel:
  """Builds the universal Stage 3B/3C/GI/Area software closest-hit batch kernel for
  `(alpha_cutout, counters, world_optics)` (`block_dim=64`, `cuda_max_registers=128`)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, _any = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=True,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    counted=counters,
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
    counted=counters,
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
    """Universal software batched closest-hit trace (grid-stride, honors `THIN_CULL` and
    `CL_FLAG_UNCULLED`)."""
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
        if wp.static(counters):
          counters_lib.add(geo, worldid, wp.static(counters_lib.CLOSEST), 1)
        if (flags & wp.static(CL_FLAG_UNCULLED)) != 0:
          hit = closest_unculled(geo, worldid, origin, direction, max_dist)
        else:
          hit = closest(geo, worldid, origin, direction, max_dist)
        encode_vis_hit(cb.vis, i, hit)
      i += step

  return sw_trace_closest_batch


@functools.cache
def _make_shadow_kernel(  # noqa: C901, PLR0915 (direct + grid-stride shadow batch kernel factory)
  alpha_cutout: bool, counters: bool, translucent: bool, world_optics: bool = False
) -> wp.Kernel:
  """Builds the universal Stage 3A/GI/Grid/Area software shadow batch kernel for `(alpha_cutout,
  counters, translucent, world_optics)` (`block_dim=64`, `cuda_max_registers=80`). Both opaque
  `any_hit` and translucent `shadow_fn` honor runtime `BACKFACE_CULLING` (set from `THIN_CULL`)."""
  _SW_THIN_COMPILE_COUNT[0] += 1
  alpha = AlphaTest(live_uv=True, world_uv=True) if alpha_cutout else None
  closest_fn, any_fn = query.make_trace(
    types=_ALL_SHAPE_TYPES,
    cull_backfaces=True,
    ordered=False,
    trees=_UNIVERSAL_TREES,
    two_sided=True,
    counted=counters,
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
        counted=counters,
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
    if wp.static(counters):
      counters_lib.add(geo, worldid, wp.static(counters_lib.SHADOW), 1)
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
            hb = closest_hit(geo, worldid, origin, direction, max_dist)
            if hb.instance_id != -1:
              if hb.instance_id == wp.static(FLEX_HIT) or (geo.instance_twosided[hb.instance_id] & wp.static(NO_SHADOW)) == 0:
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

  def _use_bands(self, ctx: FrameContext) -> bool:
    """Whether to fan launches across CPU cores (serial when CUDA or when CPU counters are on)."""
    return self._is_cpu and not ctx.effective.counters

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
    k_prim = _make_primary_kernel(alpha_cutout, eff.counters, eff.world_optics)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    if self._use_bands(ctx):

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
    k_closest = _make_closest_kernel(alpha_cutout, eff.counters, eff.world_optics)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    if self._use_bands(ctx):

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
    k_shadow = _make_shadow_kernel(alpha_cutout, eff.counters, translucent, eff.world_optics)
    sw_geo = self._sw_geo(ctx, frame, bake=bake, cull=cull)
    direct_i = int(direct)
    if self._use_bands(ctx):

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
  reflection=False,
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

  total_threads: wp.int32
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
