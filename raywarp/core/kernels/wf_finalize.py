"""Wavefront Stage 4 finalize & motion kernels in independent Warp modules (`module="unique"`):
- `make_finalize_chunk_fast`: lean no-fog finalize kernel (zero `eval_primary_ray` / fog code)
- `make_finalize_chunk`: full fog (uniform + exponential height fog), `aa.spp` downsample
  skipping `vis` reads on `SHARED` / no-fog samples, AOV flush, tone mapping, and display write
- `make_write_motion`: dedicated `outputs.motion` / `flow_status` kernel over `primary_vis` /
  `center_vis` launched only when `ctx.history is not None` (zero register bloat in Stage 2).
"""

from __future__ import annotations

import dataclasses
import functools

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import OUT_ALPHA, OUT_DIRECT, OUT_INDIRECT, OUT_SHADOW, put1, put3
from raywarp.core.kernels.abi.rays import FLEX_HIT
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, u32s
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  CAM_DISTORTION,
  CAM_PINHOLE,
  SHARED,
  THIN_CENTRED_FIRST,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
  _apply_jitter,
  _apply_rolling_shutter,
  decode_vis_id_dist_raw,
  decode_vis_normal_raw,
  fast_div,
  load_vis_raw,
  make_camera_dispatch,
  vis_gi,
  vis_prim,
  vis_t,
  wf_kernel_options,
)
from raywarp.core.post.grading.transform import make_display
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.shade.environment.fog import make_apply_fog
from raywarp.core.shade.materials import octahedral
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary

wp.set_module_options(dict(WF_MODULE_OPTIONS))


@wp.func(inline=True)
def _write_soft_filter_bufs(
  # In:
  chunk: WavefrontChunk,
  sq: ShadowBatch,
  worldid: int,
  adr: int,
  pix_idx: int,
):
  """Packs per-pixel penumbra visibility, unshadowed radiance, and geometry metadata."""
  if chunk.soft_filter == 0:
    return
  slot_f = worldid * chunk.nray_world + adr
  sb = sq.soft_state_bits[pix_idx]
  if (sb & wp.uint32(shadow_penumbra.SOFT_BIT_ANY)) == wp.uint32(0):
    chunk.soft_meta[slot_f] = wp.uint32(0)
    return
  saw_lit = (sb & wp.uint32(shadow_penumbra.SOFT_BIT_LIT)) != wp.uint32(0)
  saw_dark = (sb & wp.uint32(shadow_penumbra.SOFT_BIT_DARK)) != wp.uint32(0)
  st_s = 3 if (saw_lit and saw_dark) else (1 if saw_lit else 2)
  pen_acc = sq.soft_pen_acc[pix_idx]
  pen_out = pen_acc[0] / wp.max(pen_acc[1], 1.0e-9) if pen_acc[1] > 1.0e-9 else 0.0
  geom_m = sq.soft_geom[pix_idx] & wp.uint32(0x3FFFFF)
  chunk.unsh_buf[slot_f] = shadow_penumbra.pack_rgb9e5(sq.soft_unsh[pix_idx])
  chunk.soft_meta[slot_f] = shadow_penumbra.pack_soft_meta(geom_m, pen_out, st_s)
  if st_s == 3:
    unsh = sq.soft_unsh[pix_idx]
    acc = sq.soft_accum[pix_idx]
    vr = wp.clamp(acc[0] / unsh[0], 0.0, 1.0) if unsh[0] > 1.0e-7 else 1.0
    vg = wp.clamp(acc[1] / unsh[1], 0.0, 1.0) if unsh[1] > 1.0e-7 else 1.0
    vb = wp.clamp(acc[2] / unsh[2], 0.0, 1.0) if unsh[2] > 1.0e-7 else 1.0
    chunk.soft_buf[slot_f] = shadow_penumbra.pack_vis_rgb8(wp.vec3(vr, vg, vb))


@functools.cache
def make_finalize_chunk_fast() -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 4 no-fog finalize)
  """Lean Stage 4 finalize kernel for no-fog frames: never references `eval_primary_ray` or fog
  functions (`fast_math=True`, `max_unroll=MAX_UNROLL`, `cuda_max_registers=64`)."""
  display_fn = make_display(graded=False)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def finalize_chunk_fast(  # noqa: C901 (Stage 4 no-fog downsample + display + AOV)
    # Model:
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    vis: VisBuffer,
    sq: ShadowBatch,
    start_offset: int,
    # Out:
    out: OutputArrays,
  ):
    """Finalizes one no-fog output pixel `pix_idx = start_offset + wp.tid()` (0-idiv)."""
    pix_idx = start_offset + wp.tid()
    if chunk.chunk_worlds <= 1:
      w_local = 0
      local_ray = pix_idx
    else:
      w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
      local_ray = pix_idx - w_local * chunk.chunk_nray
    unit = chunk.world_offset + w_local
    rayid = chunk.ray_offset + local_ray
    worldid, rayid = camera.launch_ids(cams, chunk.nunit, unit, rayid)
    if worldid < 0:
      return
    pix = camera.setup_pixel(cams, out, True, worldid, rayid)
    if pix.camid == -1 or not pix.want_rgb:
      return

    n_aa = chunk.spp
    spp2 = n_aa * n_aa
    base = pix_idx * spp2
    exposure = exposure_at(env.exposure, worldid) * pix.lens.exposure
    adr = camera.buffer_index(pix)
    need_alpha = out_on(out.bits, wp.static(OUT_ALPHA))

    s0 = sq.accum_hdr[base]
    hdr_sum = s0
    covered = float(0.0)
    inst0_hit = False
    if need_alpha:
      inst0_hit = vis_gi(load_vis_raw(vis, base)) != -1
      if inst0_hit:
        covered += 1.0

    for sub in range(1, spp2):
      slot = base + sub
      val = sq.accum_hdr[slot]
      if val[0] == wp.static(SHARED):
        hdr_sum += s0
        if inst0_hit:
          covered += 1.0
      else:
        hdr_sum += val
        if need_alpha and vis_gi(load_vis_raw(vis, slot)) != -1:
          covered += 1.0

    inv = 1.0 / float(spp2)
    mean = hdr_sum * inv
    store_hdr(out, worldid, adr, mean)
    _write_soft_filter_bufs(chunk, sq, worldid, adr, pix_idx)
    if env.params.skip_display != 1:
      disp_exp = inline_exposure(
        env.params.skip_display,
        env.view_exposure,
        cams.lens.shape[0],
        worldid,
        pix.camid,
        pix.lens.exposure,
        exposure,
      )
      shown = display_fn(env, worldid, mean * disp_exp)
      write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, covered, inv))
    elif need_alpha:
      alpha = display_coverage(out, covered, inv)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

    bits, half = out.bits, out.half
    if out_on(bits, wp.static(OUT_DIRECT)) or out_on(bits, wp.static(OUT_INDIRECT)):
      ps = sq.primary_scale[pix_idx]
      inv_ps = 1.0 / ps if ps > 0.0 else 1.0
      if out_on(bits, wp.static(OUT_DIRECT)):
        put3(
          out,
          out_half(half, wp.static(OUT_DIRECT)),
          out.table.direct,
          out.table.direct16,
          worldid,
          adr,
          sq.accum_direct[base] * inv_ps,
        )
      if out_on(bits, wp.static(OUT_INDIRECT)):
        put3(
          out,
          out_half(half, wp.static(OUT_INDIRECT)),
          out.table.indirect,
          out.table.indirect16,
          worldid,
          adr,
          sq.accum_indirect[base] * inv_ps,
        )
    if out_on(bits, wp.static(OUT_SHADOW)):
      put1(
        out,
        out_half(half, wp.static(OUT_SHADOW)),
        out.table.shadow,
        out.table.shadow16,
        worldid,
        adr,
        sq.shadow_aov[pix_idx],
      )

  return finalize_chunk_fast


@functools.cache
def make_finalize_chunk() -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 4 finalize kernel factory)
  """Stage 4 finalize kernel: distance/height fog, `aa.spp` downsample skipping `vis` reads on
  `SHARED` and no-fog samples, AOV flush, tone mapping, and `OutputArrays` write."""
  f = WAVEFRONT_FEATURES
  setting = toggles.setting_on(f)
  fog_fn = make_apply_fog(setting)
  display_fn = make_display(graded=False)
  eval_primary_ray, _eval_cone = make_camera_dispatch()

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def finalize_chunk(  # noqa: C901, PLR0915 (Stage 4 fog + downsample + display + AOV flush kernel)
    # Model:
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    vis: VisBuffer,
    sq: ShadowBatch,
    start_offset: int,
    # Out:
    out: OutputArrays,
  ):
    """Finalizes one output pixel `pix_idx = start_offset + wp.tid()` of the chunk (0-idiv)."""
    pix_idx = start_offset + wp.tid()
    if chunk.chunk_worlds <= 1:
      w_local = 0
      local_ray = pix_idx
    else:
      w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
      local_ray = pix_idx - w_local * chunk.chunk_nray
    unit = chunk.world_offset + w_local
    rayid = chunk.ray_offset + local_ray
    worldid, rayid = camera.launch_ids(cams, chunk.nunit, unit, rayid)
    if worldid < 0:
      return
    pix = camera.setup_pixel(cams, out, True, worldid, rayid)
    if pix.camid == -1 or not pix.want_rgb:
      return
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_jitter(pix, chunk.jitter, worldid)

    n_aa = chunk.spp
    spp2 = n_aa * n_aa
    base = pix_idx * spp2
    exposure = exposure_at(env.exposure, worldid) * pix.lens.exposure
    adr = camera.buffer_index(pix)

    fog_on = (env.params.rt.flags & wp.static(toggles.FOG)) != 0 and (env.bits2 & wp.static(toggles.FOG)) != 0
    use_height_fog = fog_on and chunk.fog_height_falloff > 0.0
    need_alpha = out_on(out.bits, wp.static(OUT_ALPHA))
    centred = n_aa > 1 and (chunk.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0

    # Sample 0 radiance (skip VisBuffer reads completely when fog and alpha are off).
    s0 = sq.accum_hdr[base]
    inst0 = int(-1)
    if fog_on or need_alpha:
      v0 = load_vis_raw(vis, base)
      inst0 = vis_gi(v0)
      if inst0 >= wp.static(rt_trace.FLEX_INSTANCE):
        inst0 = wp.static(FLEX_HIT)
      if fog_on:
        t0 = vis_t(v0)
        fog_inst0 = inst0 if inst0 != -1 else (0 if t0 > 0.0 else -1)
        if use_height_fog:
          if n_aa == 1 or centred:
            o0, d0, _m0, _a0 = eval_primary_ray(cams, chunk.cam_model, pix, 1, 0, 0)
          else:
            o0, d0, _m0, _a0 = eval_primary_ray(cams, chunk.cam_model, pix, n_aa, 0, 0)
          s0 = fog_fn(env, worldid, s0, o0, d0, fog_inst0, t0, exposure)
        else:
          s0 = fog_fn(env, worldid, s0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), fog_inst0, t0, exposure)

    hdr_sum = s0
    covered = float(0.0)
    if need_alpha and inst0 != -1:
      covered += 1.0

    for sub in range(1, spp2):
      slot = base + sub
      val = sq.accum_hdr[slot]
      if val[0] == wp.static(SHARED):
        hdr_sum += s0
        if need_alpha and inst0 != -1:
          covered += 1.0
      else:
        if fog_on or need_alpha:
          vs = load_vis_raw(vis, slot)
          inst_s = vis_gi(vs)
          if inst_s >= wp.static(rt_trace.FLEX_INSTANCE):
            inst_s = wp.static(FLEX_HIT)
          if fog_on:
            t_s = vis_t(vs)
            fog_inst_s = inst_s if inst_s != -1 else (0 if t_s > 0.0 else -1)
            if use_height_fog:
              os_, ds_, _ms, _as = eval_primary_ray(cams, chunk.cam_model, pix, n_aa, sub % n_aa, sub // n_aa)
              val = fog_fn(env, worldid, val, os_, ds_, fog_inst_s, t_s, exposure)
            else:
              val = fog_fn(env, worldid, val, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), fog_inst_s, t_s, exposure)
          if need_alpha and inst_s != -1:
            covered += 1.0
        hdr_sum += val

    inv = 1.0 / float(spp2)
    mean = hdr_sum * inv
    store_hdr(out, worldid, adr, mean)
    _write_soft_filter_bufs(chunk, sq, worldid, adr, pix_idx)
    if env.params.skip_display != 1:
      disp_exp = inline_exposure(
        env.params.skip_display,
        env.view_exposure,
        cams.lens.shape[0],
        worldid,
        pix.camid,
        pix.lens.exposure,
        exposure,
      )
      shown = display_fn(env, worldid, mean * disp_exp)
      write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, covered, inv))
    elif need_alpha:
      alpha = display_coverage(out, covered, inv)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

    bits, half = out.bits, out.half
    if out_on(bits, wp.static(OUT_DIRECT)) or out_on(bits, wp.static(OUT_INDIRECT)):
      ps = sq.primary_scale[pix_idx]
      inv_ps = 1.0 / ps if ps > 0.0 else 1.0
      if out_on(bits, wp.static(OUT_DIRECT)):
        put3(
          out,
          out_half(half, wp.static(OUT_DIRECT)),
          out.table.direct,
          out.table.direct16,
          worldid,
          adr,
          sq.accum_direct[base] * inv_ps,
        )
      if out_on(bits, wp.static(OUT_INDIRECT)):
        put3(
          out,
          out_half(half, wp.static(OUT_INDIRECT)),
          out.table.indirect,
          out.table.indirect16,
          worldid,
          adr,
          sq.accum_indirect[base] * inv_ps,
        )
    if out_on(bits, wp.static(OUT_SHADOW)):
      put1(
        out,
        out_half(half, wp.static(OUT_SHADOW)),
        out.table.shadow,
        out.table.shadow16,
        worldid,
        adr,
        sq.shadow_aov[pix_idx],
      )

  return finalize_chunk


@wp.func(inline=True)
def _write_svgf_temporal(
  # In:
  chunk: WavefrontChunk,
  sq: ShadowBatch,
  worldid: int,
  adr: int,
  pix_idx: int,
  base: int,
  hit_id: int,
  want_rgb: bool,
  # Out:
  tmp: temporal_state.Temporal,
) -> None:
  """Finalizes SVGF specular radiance and reflection distance into `Temporal`."""
  if hit_id == -1 or not want_rgb:
    tmp.diffuse_irrad[worldid, adr] = wp.vec3(0.0)
    tmp.specular_rad[worldid, adr] = wp.vec3(0.0)
    tmp.diffuse_albedo[worldid, adr] = wp.vec3h(0.0)
    tmp.refl_dist[worldid, adr] = wp.float16(0.0)
    return
  ps = sq.primary_scale[pix_idx]
  inv_ps = 1.0 / ps if ps > 0.0 else 1.0
  ind_total = sq.accum_indirect[base] * inv_ps
  dir_total = sq.accum_direct[base] * inv_ps
  e_diff = tmp.diffuse_irrad[worldid, adr]
  albedo_d = wp.vec3(tmp.diffuse_albedo[worldid, adr])
  diff_ind = wp.cw_mul(e_diff, albedo_d)
  spec_ind = wp.max(ind_total - diff_ind, wp.vec3(0.0))
  tmp.specular_rad[worldid, adr] = spec_ind + dir_total
  tmp.refl_dist[worldid, adr] = wp.float16(wp.min(chunk.svgf_refl_dist_slot[base], wp.static(temporal_state.HALF_MAX)))


@functools.cache
def make_write_motion() -> wp.Kernel:
  """Dedicated `outputs.motion` / `flow_status` kernel over `primary_vis` / `center_vis`."""
  motion_f = dataclasses.replace(WAVEFRONT_FEATURES, motion=True)
  wh_pinhole = temporal_state.make_write_history(motion_f, primary.PINHOLE)
  wh_dist = temporal_state.make_write_history(motion_f, primary.DISTORTION)
  wh_bundle = temporal_state.make_write_history(motion_f, primary.BUNDLE)
  eval_primary_ray, _eval_cone = make_camera_dispatch()

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def write_motion(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    cams: Cameras,
    # In:
    chunk: WavefrontChunk,
    primary_vis: VisBuffer,
    center_vis: VisBuffer,
    sq: ShadowBatch,
    start_offset: int,
    # Out:
    out: OutputArrays,
    tmp: temporal_state.Temporal,
  ):
    """Computes exact unjittered motion vectors, flow status, previous-frame depth, RTAO geometric
    normals, and SVGF specular/reflection-distance channels for each chunk pixel (0-idiv)."""
    pix_idx = start_offset + wp.tid()
    if chunk.chunk_worlds <= 1:
      w_local = 0
      local_ray = pix_idx
    else:
      w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
      local_ray = pix_idx - w_local * chunk.chunk_nray
    unit = chunk.world_offset + w_local
    rayid = chunk.ray_offset + local_ray
    worldid, rayid = camera.launch_ids(cams, chunk.nunit, unit, rayid)
    if worldid < 0:
      return
    loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
    if loc[0] == -1:
      return
    pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
    base = pix_idx * chunk.spp * chunk.spp
    if chunk.has_center_vis != 0:
      v_hit = load_vis_raw(center_vis, pix_idx)
    else:
      v_hit = load_vis_raw(primary_vis, base)
    hit = decode_vis_id_dist_raw(v_hit)
    ray_pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    ray_pix = _apply_jitter(ray_pix, chunk.jitter, worldid)
    origin, direction, max_dist, depth_axis = eval_primary_ray(cams, chunk.cam_model, ray_pix, 1, 0, 0)
    if hit.instance_id == -1 and max_dist <= 0.0:
      direction = wp.vec3(0.0)
    adr = camera.buffer_index(pix)
    if chunk.cam_model == wp.static(CAM_PINHOLE):
      wh_pinhole(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)
    elif chunk.cam_model == wp.static(CAM_DISTORTION):
      wh_dist(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)
    else:
      wh_bundle(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)
    if (tmp.flags & wp.static(temporal_state.TEMPORAL_RTAO)) != 0:
      if hit.instance_id == -1:
        tmp.geo_normal_oct[worldid, adr] = wp.uint32(0)
      else:
        n_geo = decode_vis_normal_raw(geo, mats, v_hit, worldid, vis_gi(v_hit), vis_prim(v_hit))
        ng = wp.where(wp.dot(n_geo, direction) > 0.0, -n_geo, n_geo)
        tmp.geo_normal_oct[worldid, adr] = octahedral.pack_unit(ng)
    if (tmp.flags & wp.static(temporal_state.TEMPORAL_SVGF)) != 0:
      _write_svgf_temporal(chunk, sq, worldid, adr, pix_idx, base, hit.instance_id, pix.want_rgb, tmp)

  return write_motion
