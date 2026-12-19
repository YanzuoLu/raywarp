"""Wavefront Stage 3 secondary kernels in independent Warp modules (`module="unique"`):
- `make_resolve_budget`: shadow-budget ratio blends and far-field visibility shares
- `make_shade_reflection`: glossy/clearcoat reflection shading with single-pass height/distance fog
- `make_shade_layer`: iterative translucent/refractive layer shading with lean/budgeted split
- `make_area_primary_emit`, `make_area_shade_emit`, `make_area_reduce`: soft area-shadow pass
  (`shadows.area_rays`) routed through the single fixed thin tracer.
"""

from __future__ import annotations

import functools
from typing import cast

import warp as wp

from raywarp.core.kernels import ambient, first_hit, layer, reflections, surface
from raywarp.core.kernels.abi import counters, toggles
from raywarp.core.kernels.abi.features import RUNTIME_LIGHTS
from raywarp.core.kernels.abi.output_layout import OUT_NORMAL, OUT_POSITION
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, casts_shadow, instance_pose, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, skipped, vec3hs, vec3s
from raywarp.core.kernels.abi.tables import batched1d, emission_radiance, exposure_at
from raywarp.core.kernels.abi.toggles import out_half
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  BUDGET_MODE_CASTER,
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  LAYER_FLAG_WRITE_OBS,
  SH_FLAG_BASE_REFL,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_SOFT,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  THIN_TINTED_SHADOWS,
  WAVEFRONT_FAST_FEATURES,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  WORLD_MASK,
  BudgetQueue,
  ClosestBatch,
  LayerQueue,
  ReflectQueue,
  ShadowBatch,
  WavefrontChunk,
  WavefrontGeo,
  _add_direct_radiance,
  _apply_jitter,
  _apply_rolling_shutter,
  _emit_light_shadows,
  _in_solid_rt,
  _optics_hit,
  _optics_row,
  _pack_wf,
  _push_closest_ray,
  _push_layer_ray,
  _push_reflect_ray,
  _push_shadow_ray,
  _scatter_soft_shadow_hit,
  _thin_shadow_origin_normal,
  _wf_blend_smooth,
  _wf_medium_priority,
  _wf_smooth_exit_normal,
  _wf_track_inside,
  decode_vis_hit,
  fast_div,
  load_vis_raw,
  make_camera_dispatch,
  make_direct_shapers,
  make_fast_hit_direct_shaper,
  make_light_evaluators,
  vis_gi,
  vis_t,
  warp_atomic_alloc,
  wf_atomic_add_vec3,
  wf_kernel_options,
  write_primary_surface_aovs,
)
from raywarp.core.post.grading import color
from raywarp.core.shade.ao import rtao as rtao_lib
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.environment.fog import fog_exposure, height_fog_amount
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import ltc, punctual, sources
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import brdf, material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.shadows import area as area_lib
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary, seeds

wp.set_module_options(dict(WF_MODULE_OPTIONS))


@wp.struct
class AreaPixelQueue:
  """Compacted active pixels needing soft area-light re-tracing (`shadows.area_rays`)."""

  world_adr: wp.array1d[wp.vec2i]
  pixel_info: wp.array1d[wp.vec3i]
  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  cone: wp.array1d[wp.vec2]
  item_range: wp.array1d[wp.vec2i]
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@wp.struct
class AreaItemQueue:
  """Compacted per-(pixel, area light) records reduced after batched soft+hard shadow tracing."""

  c_fade: wp.array1d[wp.vec3]
  v_weight: wp.array1d[wp.float32]
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@functools.cache
def make_resolve_budget() -> wp.Kernel:
  """Stage 3A resolve kernel for shadow-budget ratio blends and far-field visibility shares."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def resolve_budget(
    # In:
    bq: BudgetQueue,
    stride: int,
    start_offset: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Resolves `BudgetQueue` items from `sq.budget_vis` into `sq.accum_hdr` (grid-stride)."""
    n = wp.min(bq.count[0], bq.capacity)
    step = wp.max(stride, 1)
    bi = start_offset + wp.tid()
    while bi < n:
      mf = bq.mode_flags[bi]
      mode = mf & wp.static(WORLD_MASK)
      aov_flags = (mf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = bq.dst_slot[bi]
      layer_scale = bq.layer_scale[bi]
      if mode == wp.static(BUDGET_MODE_CASTER):
        total = bq.total[bi]
        casters = bq.casters[bi]
        traced = bq.traced[bi]
        lit_traced = sq.budget_vis[2 * bi]
        lit_next = sq.budget_vis[2 * bi + 1]
        shaded = shadow_budget.ratio_estimate(total, casters, traced, lit_traced)
        next_y = bq.next_y[bi]
        weakest_y = bq.weakest_y[bi]
        if next_y > 0.0:
          margin = wp.clamp((weakest_y - next_y) / wp.max(weakest_y, 1.0e-30), 0.0, 1.0)
          shaded_more = shadow_budget.ratio_estimate(total, casters, traced + bq.next_c[bi], lit_traced + lit_next)
          shaded = shaded_more + (shaded - shaded_more) * margin
        wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(shaded, layer_scale))
        if (aov_flags & wp.static(SH_FLAG_DIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_direct, dst, wp.cw_mul(shaded, layer_scale))
      else:
        unshadowed_total = bq.total[bi]
        rem = bq.casters[bi]
        lit_traced = sq.budget_vis[2 * bi]
        shaded_now = bq.traced[bi] + lit_traced
        contrib = lit_traced + rem * shadow_budget.visible_share(shaded_now, unshadowed_total)
        wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(contrib, layer_scale))
        if (aov_flags & wp.static(SH_FLAG_DIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_direct, dst, wp.cw_mul(contrib, layer_scale))
      bi += step

  return resolve_budget


@functools.cache
def make_shade_reflection_fast(*, counted: bool = False) -> wp.Kernel:  # noqa: PLR0915 (Stage 3B Warp kernel factory)
  """Lean Stage 3B reflection shading kernel for standard opaque no-fog PBR scenes (`Materials`,
  `WAVEFRONT_FAST_FEATURES`, punctual + headlight direct lighting only, grid-stride)."""
  f = WAVEFRONT_FAST_FEATURES
  eval_surface = make_eval_surface(f, surface_ext=False)
  shading_lobes = material.lobes_of(f)
  hit_ambient = ambient.make_hit_ambient(f)
  relative_emission = material.make_relative_emission(f)
  shade_hit_direct_fast = make_fast_hit_direct_shaper(counted=counted)

  @wp.kernel(**wf_kernel_options(max_registers=128))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_reflection_fast(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    rq: ReflectQueue,
    cb: ClosestBatch,
    stride: int,
    start_offset: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Shades standard opaque PBR glossy reflection hits and emits sun shadows (grid-stride)."""
    n = wp.min(rq.count[0], rq.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      wf = rq.world_flags[i]
      worldid = wf & wp.static(WORLD_MASK)
      aov_flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = rq.dst_slot[i]
      weight = rq.weight[i]
      unoccluded = rq.unoccluded[i]

      r0 = cb.ray0[i]
      origin = wp.vec3(r0[0], r0[1], r0[2])
      direction = cb.direction[i]
      hit = decode_vis_hit(geo, mats, cb.vis, worldid, i, origin, direction)
      if hit.instance_id == -1:
        miss_rad = unoccluded
        if env.params.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          miss_rad = reflections.soft_clamp_vndf(miss_rad, exposure_at(env.exposure, worldid))
        contrib = wp.cw_mul(miss_rad, weight)
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      else:
        cs = rq.cone_spread[i]
        footprint = cs[0]
        spread = cs[1]
        q = origin + direction * hit.dist
        cone = footprint + spread * hit.dist
        surf, n_hit = eval_surface(geo, mats, worldid, hit, q, direction, cone)
        view = -direction
        nov = wp.max(wp.dot(n_hit, view), 1.0e-4)
        lobes = shading_lobes(env.dfg_lut, surf, nov)
        amb_rad, sky_seen, _probe_irrad = hit_ambient(env, worldid, lobes, surf, q, n_hit, view, nov, spread)
        sun = reflections.sun_visibility(sky_seen)
        exposure = exposure_at(env.exposure, worldid)
        p = env.params
        head = wp.vec3(0.0)
        if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
          head = p.headlight_color * (p.headlight_intensity / exposure)

        headlight_dir = unpack_unit(rq.head_packed[i])
        ss = rq.seed_stream[i]
        pixel_seed = ss[0]
        stream = ss[1]

        vndf_exp = exposure if p.rt.glossy == wp.static(reflections.GLOSSY_VNDF) else 0.0
        direct_imm = shade_hit_direct_fast(
          geo,
          lit,
          sq,
          worldid,
          lobes,
          q,
          n_hit,
          surf.origin,
          view,
          nov,
          pixel_seed,
          stream,
          sun,
          headlight_dir,
          head,
          weight,
          dst,
          aov_flags,
          vndf_exp,
        )
        emissive_val = surf.emissive
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          emissive_val = surface.coat_emission(lobes, emissive_val)
        rel = relative_emission(p.relative_emission, surf)
        radiance = direct_imm + amb_rad + emission_radiance(emissive_val, exposure, rel)
        if p.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          radiance = reflections.soft_clamp_vndf(radiance, exposure)
        contrib = wp.cw_mul(radiance, weight)
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      i += step

  return shade_reflection_fast


@functools.cache
def make_shade_reflection(*, counted: bool = False) -> wp.Kernel:  # noqa: C901, PLR0915 (single Stage 3B Warp kernel factory)
  """Stage 3B reflection shading kernel: shades hits from `ReflectQueue` + `ClosestBatch.vis`
  with single-pass distance/height fog evaluation (grid-stride)."""
  f = WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  hit_ambient = ambient.make_hit_ambient(f)
  relative_emission = material.make_relative_emission(f)
  panel_emissive = reflections._make_panel_emissive(f)
  _lean, _budgeted, shade_hit_direct_and_queue = make_direct_shapers(counted=counted)

  @wp.kernel(**wf_kernel_options(max_registers=None))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_reflection(  # noqa: PLR0915 (single Stage 3B reflection shading kernel)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    rq: ReflectQueue,
    cb: ClosestBatch,
    stride: int,
    start_offset: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Shades glossy/clearcoat reflection hits and emits sun shadows into `sq` (grid-stride)."""
    n = wp.min(rq.count[0], rq.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      wf = rq.world_flags[i]
      worldid = wf & wp.static(WORLD_MASK)
      aov_flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = rq.dst_slot[i]
      weight = rq.weight[i]
      unoccluded = rq.unoccluded[i]

      r0 = cb.ray0[i]
      origin = wp.vec3(r0[0], r0[1], r0[2])
      direction = cb.direction[i]
      hit = decode_vis_hit(geo, mats, cb.vis, worldid, i, origin, direction)
      if hit.instance_id == -1:
        miss_rad = unoccluded
        if env.params.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          miss_rad = reflections.soft_clamp_vndf(miss_rad, exposure_at(env.exposure, worldid))
        contrib = wp.cw_mul(miss_rad, weight)
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      else:
        if chunk.need_svgf != 0 and (aov_flags & wp.static(SH_FLAG_BASE_REFL)) != 0:
          chunk.svgf_refl_dist_slot[dst] = hit.dist
        cs = rq.cone_spread[i]
        footprint = cs[0]
        spread = cs[1]
        q = origin + direction * hit.dist
        cone = footprint + spread * hit.dist
        surf, n_hit = eval_surface(geo, mats, worldid, hit, q, direction, cone)
        view = -direction
        nov = wp.max(wp.dot(n_hit, view), 1.0e-4)
        lobes = shading_lobes(env.dfg_lut, surf, nov)
        amb_rad, sky_seen, probe_irrad = hit_ambient(env, worldid, lobes, surf, q, n_hit, view, nov, spread)
        sun = reflections.sun_visibility(sky_seen)
        exposure = exposure_at(env.exposure, worldid)
        p = env.params
        head = wp.vec3(0.0)
        if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
          head = p.headlight_color * (p.headlight_intensity / exposure)

        src_normal = unpack_unit(rq.normal_packed[i])
        headlight_dir = unpack_unit(rq.head_packed[i])
        ss = rq.seed_stream[i]
        pixel_seed = ss[0]
        stream = ss[1]

        # Single fog transmittance evaluation (distance and exponential height fog).
        shadow_scale = weight
        if (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
          op = wp.clamp(surf.alpha, 0.0, 1.0)
          if op < 1.0 and not surf.specular_only:
            shadow_scale = shadow_scale * op
        fog_on = (p.rt.flags & wp.static(toggles.FOG)) != 0 and (env.bits2 & wp.static(toggles.FOG)) != 0
        fog_t = float(1.0)
        if fog_on:
          fog_t = 1.0 - height_fog_amount(
            batched1d(env.fog_range, worldid),
            chunk.fog_height_falloff,
            chunk.fog_base_height,
            origin,
            direction,
            hit.dist,
          )
          shadow_scale = shadow_scale * fog_t

        vndf_exp = exposure if p.rt.glossy == wp.static(reflections.GLOSSY_VNDF) else 0.0
        direct_imm = shade_hit_direct_and_queue(
          geo,
          lit,
          sq,
          chunk.shadow_light_idx,
          worldid,
          lobes,
          q,
          n_hit,
          surf.origin,
          view,
          nov,
          pixel_seed,
          stream,
          sun,
          headlight_dir,
          head,
          shadow_scale,
          dst,
          aov_flags,
          vndf_exp,
        )
        emissive = panel_emissive(geo, mats, lit, worldid, hit.instance_id, origin, src_normal, surf.emissive)
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          emissive = surface.coat_emission(lobes, emissive)
        rel = relative_emission(p.relative_emission, surf)
        radiance = direct_imm + amb_rad + emission_radiance(emissive, exposure, rel)
        if (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
          radiance = reflections._blend_translucent_hit(
            radiance,
            unoccluded,
            probe_irrad,
            sky_seen,
            lobes,
            surf.alpha,
            surf.base_color,
            surf.specular_only,
            True,
          )
        if fog_on:
          fog_col = batched1d(env.fog_color, worldid) / fog_exposure(env, worldid, exposure)
          radiance = radiance * fog_t + fog_col * (1.0 - fog_t)
        if p.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          radiance = reflections.soft_clamp_vndf(radiance, exposure)
        contrib = wp.cw_mul(radiance, weight)
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      i += step

  return shade_reflection


def _build_shade_layer(*, counted: bool = False) -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3C unified factory)
  """Builds the unified Stage 3C translucent layer shading kernel (grid-stride, handling both
  non-budgeted and top-K budgeted shadows via runtime `geo.rt.budget > 0`)."""
  f = WAVEFRONT_FEATURES
  counting = counted
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  deferred_indirect = surface.make_deferred_indirect(f, traced=True)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  cover_fn = layer.make_coverage(f, fold=True)
  bg_fn = make_background(f)
  pose_fn = instance_pose(compact=f.compact_poses, bound=f.bound)
  relative_emission = material.make_relative_emission(f)
  write_hit = first_hit.make_write_hit(f)
  eval_primary_ray, _eval_pixel_cone = make_camera_dispatch()
  shade_direct_lean, shade_direct_budgeted, _shade_hit = make_direct_shapers(counted=counting)

  @wp.kernel(name="shade_layer", **wf_kernel_options(max_registers=None))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_layer(  # noqa: C901, PLR0915  # full translucent layer step
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    lq_in: LayerQueue,
    cb_in: ClosestBatch,
    stride: int,
    shadow_light_idx: wp.array1d[wp.int32],
    is_last_iter: int,
    start_offset: int,
    # Out:
    out: OutputArrays,
    sq: ShadowBatch,
    rq: ReflectQueue,
    refl_cb: ClosestBatch,
    lq_out: LayerQueue,
    cb_out: ClosestBatch,
    bq: BudgetQueue,
  ):
    """Shades translucent layers behind the first surface (grid-stride)."""
    n = wp.min(lq_in.count[0], lq_in.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      wf = lq_in.world_flags[i]
      worldid = wf & wp.static(WORLD_MASK)
      write_obs = ((wf >> wp.static(FLAG_SHIFT)) & wp.static(LAYER_FLAG_WRITE_OBS)) != 0
      dst = lq_in.dst_slot[i]
      origin = lq_in.origin[i]
      direction = lq_in.direction[i]
      max_dist = lq_in.max_dist[i]
      travelled = lq_in.travelled[i]
      throughput = lq_in.throughput[i]
      tint = lq_in.tint[i]
      cs = lq_in.cone_spread[i]
      footprint = cs[0]
      spread = cs[1]
      headlight_dir = unpack_unit(lq_in.head_packed[i])
      ss = lq_in.seed_stream[i]
      pixel_seed = ss[0]
      stream = ss[1]
      inside = lq_in.inside[i]
      layers_done = lq_in.layers_counted[i]
      medium = lq_in.medium[i]
      p = env.params

      remaining = wp.where(layers_done == p.max_layers, 0.0, max_dist - travelled)
      hit = decode_vis_hit(geo, mats, cb_in.vis, worldid, i, origin, direction)
      done = False

      behind = wp.where(hit.instance_id == -1, remaining, hit.dist)
      if (lit.bits & wp.static(toggles.SCENE_VISIBLE_LIGHTS)) != 0 and lit.nvisible > 0:
        s_res = visible_lights.closest_textured(
          lit.lights, lit.visible, lit.nvisible, lit.extras, worldid, origin, direction, behind
        )
        if s_res[3] > 0.0:
          light_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(light_rad, tint) * throughput)
          else:
            wf_atomic_add_vec3(sq.accum_hdr, dst, light_rad * throughput)
          done = True

      if not done and hit.instance_id == -1:
        handled_solid = False
        if remaining == 0.0 and inside >= 0 and (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
          if _in_solid_rt(geo, mats.instance_optics, worldid, inside):
            _fill, ahead, _probes, _sky = diffuse_ambient(env, worldid, origin, direction, direction, 1.0)
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(ahead, tint) * throughput)
            handled_solid = True
        if not handled_solid:
          bg = bg_fn(env, p, worldid, direction, spread, True)
          if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(bg, tint) * throughput)
          else:
            wf_atomic_add_vec3(sq.accum_hdr, dst, bg * throughput)
        done = True

      if not done:
        if wp.static(counting):
          counters.add(geo, worldid, wp.static(counters.LAYERS), 1)
        point = origin + direction * hit.dist
        opt_hit = _optics_hit(geo, worldid, hit)
        prio = _wf_medium_priority(geo, mats, worldid, hit.instance_id)
        is_solid_exit = (
          (mats.bits & wp.static(toggles.CLASS_GLASS)) != 0
          and (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
          and (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
          and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
          and hit.instance_id >= 0
          and hit.instance_id != wp.static(FLEX_HIT)
          and layer.leaves_solid(mats.instance_optics, opt_hit.instance_id, opt_hit.normal, direction)
        )
        if is_solid_exit:
          _epos, emat = pose_fn(geo, worldid, hit.instance_id)
          exit_normal = _wf_smooth_exit_normal(mats, hit, emat)
          exit_out = -exit_normal
          exit_cov_n = wp.where(
            wp.dot(exit_out, opt_hit.normal) > 0.0 and wp.dot(exit_out, direction) > 0.0, exit_out, opt_hit.normal
          )
          cover = layer.exit_solid_coverage(
            geo,
            mats.material_specular_roughness,
            mats.instance_optics,
            worldid,
            hit.instance_id,
            opt_hit.instance_id,
            exit_cov_n,
            direction,
            layer.exit_medium_ior(medium, opt_hit.instance_id),
          )
          _layer_scale, next_t, next_tint, next_dir, next_spread, counted, next_medium = _wf_blend_smooth(
            mats.instance_optics,
            mats.bits,
            p.rt.flags,
            geo.bits2,
            throughput,
            tint,
            cover,
            direction,
            opt_hit,
            spread,
            medium,
            prio,
            exit_normal,
          )
        else:
          cone = footprint + spread * (travelled + hit.dist)
          surf, normal = eval_surface(geo, mats, worldid, hit, point, direction, cone)
          cover = cover_fn(geo, env, surf, normal, direction, opt_hit)
          if write_obs and (cover.specular_only or cover.opacity > wp.static(AOV_TRANSPARENT_EPS)):
            spp2 = chunk.spp * chunk.spp
            pix_idx = fast_div(dst, spp2, chunk.spp2_mul, chunk.spp2_shift) if spp2 > 1 else dst
            if chunk.chunk_worlds <= 1:
              w_local = 0
              local_ray = pix_idx
            else:
              w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
              local_ray = pix_idx - w_local * chunk.chunk_nray
            unit = chunk.world_offset + w_local
            rayid = chunk.ray_offset + local_ray
            _ow, oray = camera.launch_ids(cams, chunk.nunit, unit, rayid)
            opix = camera.setup_pixel(cams, out, True, worldid, oray)
            if opix.camid != -1:
              opix = _apply_rolling_shutter(opix, chunk.prev_camera, chunk.prev_count, worldid)
              opix = _apply_jitter(opix, chunk.jitter, worldid)
              obs_org, obs_dir, _obs_max, obs_axis = eval_primary_ray(cams, chunk.cam_model, opix, 1, 0, 0)
              obs_hit = hit
              obs_hit.dist = travelled + hit.dist
              obs_adr = camera.buffer_index(opix)
              primary.write_geometry(out, worldid, opix, obs_hit, obs_axis)
              write_hit(geo, out, worldid, obs_adr, obs_hit, obs_org, obs_dir)
              rel_obs = relative_emission(p.relative_emission, surf)
              em_obs = emission_radiance(surf.emissive, exposure_at(env.exposure, worldid), rel_obs)
              write_primary_surface_aovs(out, worldid, obs_adr, cover.base_color, normal, surf, em_obs)
            write_obs = False

          layer_scale, next_t, next_tint, next_dir, next_spread, counted, next_medium = _wf_blend_smooth(
            mats.instance_optics,
            mats.bits,
            p.rt.flags,
            geo.bits2,
            throughput,
            tint,
            cover,
            direction,
            opt_hit,
            spread,
            medium,
            prio,
            normal,
          )

          if wp.length_sq(layer_scale) > 0.0:
            is_unlit = (geo.rt.flags & wp.static(toggles.UNLIT)) != 0
            if is_unlit:
              unlit_rad = surface.shade_unlit(
                geo,
                lit,
                env,
                p,
                worldid,
                mats,
                surf,
                point,
                normal,
                -direction,
                cone,
                spread,
                headlight_dir,
                pixel_seed,
                stream,
              )
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(unlit_rad, layer_scale))
            else:
              view = -direction
              nov = wp.max(wp.dot(normal, view), 1.0e-4)
              lobes = shading_lobes(env.dfg_lut, surf, nov)
              world_exp = exposure_at(env.exposure, worldid)
              emissive_val = surf.emissive
              if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
                emissive_val = surface.coat_emission(lobes, emissive_val)
              rel = relative_emission(p.relative_emission, surf)
              emitted = emission_radiance(emissive_val, world_exp, rel)
              (
                indirect_env,
                base_w,
                base_dir,
                base_spread,
                base_unoccluded,
                base_weight,
                coat_w,
                coat_dir,
                coat_normal,
                coat_spread,
                coat_unoccluded,
                coat_weight,
                _diff_irrad_ind,
                _diff_albedo,
              ) = deferred_indirect(env, p, worldid, lobes, surf, point, normal, view, nov, spread, pixel_seed, stream + 1)
              head = wp.vec3(0.0)
              if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
                head = p.headlight_color * (p.headlight_intensity / world_exp)
              if geo.rt.budget > 0:
                direct_imm = shade_direct_budgeted(
                  geo,
                  lit,
                  sq,
                  bq,
                  shadow_light_idx,
                  worldid,
                  lobes,
                  point,
                  normal,
                  surf.origin,
                  view,
                  nov,
                  pixel_seed,
                  stream,
                  headlight_dir,
                  head,
                  layer_scale,
                  dst,
                  0,
                )
              else:
                direct_imm = shade_direct_lean(
                  geo,
                  lit,
                  sq,
                  bq,
                  shadow_light_idx,
                  worldid,
                  lobes,
                  point,
                  normal,
                  surf.origin,
                  view,
                  nov,
                  pixel_seed,
                  stream,
                  headlight_dir,
                  head,
                  layer_scale,
                  dst,
                  0,
                  0,
                )
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(emitted + indirect_env + direct_imm, layer_scale))
              if base_w > 0.0:
                w_base = wp.cw_mul(base_weight, layer_scale)
                if wp.length_sq(w_base) > 0.0:
                  if wp.static(counting):
                    counters.add(geo, worldid, wp.static(counters.REFLECTION), 1)
                  _push_reflect_ray(
                    rq,
                    refl_cb,
                    surf.origin,
                    base_dir,
                    w_base,
                    base_unoccluded,
                    cone,
                    base_spread,
                    worldid,
                    0,
                    dst,
                    normal,
                    headlight_dir,
                    pixel_seed,
                    stream + 1,
                  )
              if coat_w > 0.0:
                w_coat = wp.cw_mul(coat_weight, layer_scale)
                if wp.length_sq(w_coat) > 0.0:
                  if wp.static(counting):
                    counters.add(geo, worldid, wp.static(counters.REFLECTION), 1)
                  _push_reflect_ray(
                    rq,
                    refl_cb,
                    surf.origin,
                    coat_dir,
                    w_coat,
                    coat_unoccluded,
                    cone,
                    coat_spread,
                    worldid,
                    0,
                    dst,
                    coat_normal,
                    headlight_dir,
                    pixel_seed,
                    stream + 2,
                  )

        if not layer.throughput_below_min(next_t, next_tint):
          if is_last_iter != 0:
            bg_fb = bg_fn(env, p, worldid, next_dir, next_spread, True)
            if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(bg_fb, next_tint) * next_t)
            else:
              wf_atomic_add_vec3(sq.accum_hdr, dst, bg_fb * next_t)
          else:
            next_layers = layers_done + counted
            next_travelled = travelled + hit.dist
            offset_sign = wp.where(wp.dot(next_dir, opt_hit.normal) >= 0.0, 1.0, -1.0)
            next_origin = point + opt_hit.normal * (offset_sign * ray_offset(point, offset_floor(geo, hit.instance_id)))
            next_inside = _wf_track_inside(geo, worldid, inside, hit, next_dir, next_medium)
            next_rem = wp.where(next_layers == p.max_layers, 0.0, max_dist - next_travelled)
            next_flags = wp.where(write_obs, wp.static(LAYER_FLAG_WRITE_OBS), 0)
            _push_layer_ray(
              lq_out,
              cb_out,
              next_origin,
              next_dir,
              max_dist,
              next_travelled,
              next_rem,
              next_t,
              next_tint,
              footprint,
              next_spread,
              headlight_dir,
              pixel_seed,
              stream,
              worldid,
              dst,
              next_inside,
              next_layers,
              next_medium,
              next_flags,
            )
      i += step

  return shade_layer


@functools.cache
def make_shade_layer(*, counted: bool = False) -> wp.Kernel:
  """Stage 3C unified translucent layer shading kernel (supports both non-budgeted and top-K
  budgeted shadow paths at runtime, eliminating the duplicate `shade_layer_budgeted` module)."""
  return _build_shade_layer(counted=counted)


@functools.cache
def make_area_primary_emit() -> wp.Kernel:
  """Emits primary re-trace rays for pixels with softening area lights (`shadows.area_rays`)."""
  f = WAVEFRONT_FEATURES
  cell_source = cast(
    "sources.Source[int]",
    sources.make_source(
      nlight=RUNTIME_LIGHTS, culling=True, cap=0, has_spot=True, ies=True, columns=(-1, -1), bound=f.bound
    ),
  )
  cell_begin, cell_light_of = cell_source.begin, cell_source.light_of
  pinhole_ray, pinhole_cone = primary.make_pinhole_rays(distortion=True)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def area_primary_emit(
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    cams: Cameras,
    # Data in:
    out: OutputArrays,
    chunk: WavefrontChunk,
    # In:
    first_unit: int,
    n_units: int,
    npix: int,
    # Out:
    launch: area_lib.AreaLaunch,
    pq: AreaPixelQueue,
    cb: ClosestBatch,
  ):
    """Checks cell area lights at each pixel in the chunk and queues primary rays to trace."""
    t = wp.tid()
    if t >= n_units:
      return
    unit = first_unit + t
    worldid = unit // npix
    adr = unit - worldid * npix
    if skipped(out, worldid):
      return
    pos = (
      wp.vec3(vec3hs(out, out.table.position16)[worldid, adr])
      if out_half(out.half, wp.static(OUT_POSITION))
      else vec3s(out, out.table.position)[worldid, adr]
    )
    hit_normal = area_lib.read_normal(out, worldid, adr)
    near = float(0.0)
    if wp.length_sq(hit_normal) > 0.0:
      cell, c_first, c_last, _c_rest = cell_begin(geo, lit, worldid, pos, wp.normalize(hit_normal))
      for j in range(c_first, c_last):
        li = cell_light_of(lit, cell, j)
        near = wp.max(near, area_lib.softness(punctual.fetch(lit, worldid, li), pos))
    if near <= 0.0:
      area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
      return
    pixel = area_lib.camera_of(cams, adr)
    pix = camera.pixel_at(cams, out, True, worldid, pixel[0], pixel[1], pixel[2])
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_jitter(pix, chunk.jitter, worldid)
    if cams.ray_direction.shape[0] > 0 and cams.ray_res[pixel[0]][0] > 0:
      ray_origin, direction, max_dist, _axis = primary.bundle_primary_ray(cams, pix, 1, 0, 0)
      spread, width = primary.bundle_cone(cams, pix)
    else:
      ray_origin, direction, max_dist, _axis = pinhole_ray(cams, pix, 1, 0, 0)
      spread, width = pinhole_cone(cams, pix)
    seen_dist = wp.dot(pos - ray_origin, direction)
    if seen_dist <= 0.0 or max_dist <= 0.0:
      area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
      return
    idx = warp_atomic_alloc(pq.count)
    if idx < pq.capacity and idx < cb.capacity:
      _push_closest_ray(
        cb, idx, ray_origin, direction, wp.min(seen_dist * wp.static(area_lib._REACH), max_dist), _pack_wf(worldid, 0), -1
      )
      pq.world_adr[idx] = wp.vec2i(worldid, adr)
      pq.pixel_info[idx] = pixel
      pq.origin[idx] = ray_origin
      pq.direction[idx] = direction
      pq.cone[idx] = wp.vec2(width, spread)

  return area_primary_emit


@functools.cache
def make_area_shade_emit() -> wp.Kernel:  # noqa: C901, PLR0915 (area shadow shading + ray emission)
  """Shades re-traced area-shadow hits and emits batched soft + hard shadow rays into `sq`."""
  f = WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  area_eval, cam_source, _hit_src, _head = make_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  cam_begin, cam_light_of = cam_source.begin, cam_source.light_of

  @wp.func
  def _area_eval_surface(
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
  ) -> tuple[material.Surface, wp.vec3]:
    return eval_surface(geo, mats, worldid, hit, point, direction, footprint)

  @wp.func
  def _area_unshadowed(
    lit: Lights,
    light: punctual.Light,
    lobes: material.Lobes,
    ctx: ltc.Frame,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, bool]:
    return unshadowed_fn(lit, light, lobes, ctx, point, normal, view, nov)

  @wp.func
  def _area_cam_begin(
    geo: WavefrontGeo,
    lit: Lights,
    worldid: int,
    point: wp.vec3,
    normal: wp.vec3,
  ):
    return cam_begin(geo, lit, worldid, point, normal)

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def area_shade_emit(  # noqa: C901, PLR0915
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    cb: ClosestBatch,
    # Out:
    launch: area_lib.AreaLaunch,
    pq: AreaPixelQueue,
    iq: AreaItemQueue,
    sq: ShadowBatch,
  ):
    """Shades one re-traced pixel and pushes soft + hard shadow rays for qualifying area lights."""
    k = wp.tid()
    n = wp.min(pq.count[0], pq.capacity)
    if k >= n:
      return
    wa = pq.world_adr[k]
    worldid = wa[0]
    adr = wa[1]
    ray_origin = pq.origin[k]
    direction = pq.direction[k]
    hit = decode_vis_hit(geo, mats, cb.vis, worldid, k, ray_origin, direction)
    if hit.instance_id == -1:
      pq.item_range[k] = wp.vec2i(0, 0)
      area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
      return

    cs = pq.cone[k]
    footprint = cs[0] + cs[1] * hit.dist
    point = ray_origin + direction * hit.dist
    surf, normal = _area_eval_surface(geo, mats, worldid, hit, point, direction, footprint)
    view = -direction
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    origin = surf.origin

    slots, first_li, last_li, _rest = _area_cam_begin(geo, lit, worldid, point, normal)
    # Unified 3-phase pass (0: survey thresholds, 1: count qualifying lights, 2: emit items and
    # shadow rays) sharing a single `unshadowed_fn` call site to avoid triplicating LTC+BRDF code.
    lum = float(0.0)
    casters = launch.casters
    budget = wp.min(casters, wp.static(area_lib.MAX_CASTERS))
    strongest = area_lib._Strongest()
    ncaster = int(0)
    least = float(0.0)
    traced_from = float(0.0)
    n_qual = int(0)
    item_base = int(0)
    item_end = int(0)
    cur = int(0)
    pixel = pq.pixel_info[k]
    first = area_lib.sample_index(pixel, launch.rays)
    key = area_lib.render_seed(cams, launch, worldid, pixel)
    sh_flags = int(0)
    if (geo.rt.flags & wp.static(toggles.TRANSLUCENT_SHADOWS)) != 0:
      sh_flags = wp.static(SH_FLAG_TRANSLUCENT)
      if (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0:
        sh_flags = sh_flags | wp.static(SH_FLAG_TINTED)
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0

    phase = int(0)
    while phase < 3:
      for j in range(first_li, last_li):
        if phase == 2 and cur >= item_end:
          break
        li = cam_light_of(lit, slots, j)
        light = punctual.fetch(lit, worldid, li)
        angle_fade = area_lib.softness(light, origin)
        if phase > 0 and angle_fade <= 0.0:
          continue
        c, casts = _area_unshadowed(lit, light, lobes, ctx, point, normal, view, nov)
        share = color.luminance(c)
        if phase == 0:
          if casts:
            ncaster += 1
            if budget > 0:
              strongest = area_lib.keep_strongest(strongest, budget, share)
          if angle_fade > 0.0:
            lum += share
        elif casts and share > 0.0 and share >= least and share >= traced_from:
          if phase == 1:
            n_qual += 1
          else:
            fade = angle_fade * wp.where(least > 0.0, wp.clamp(share / wp.max(least, 1.0e-30) - 1.0, 0.0, 1.0), 1.0)
            al = area_lights.area_of(light)
            sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, origin)
            rect = area_lights.SphericalRect()
            if al.shape == wp.static(area_lights.SHAPE_RECT):
              rect = area_lights.rect_of(al, sh_org)
            pat = area_lib.light_pattern(worldid, li)
            wsum = float(0.0)
            for s_i in range(launch.rays):
              to_t = area_lib.light_point(al, rect, sh_org, area_lights.pattern_point(pat, first + s_i)) - sh_org
              d = wp.length(to_t)
              if d > 0.0:
                cos = wp.dot(to_t / d, sh_n)
                if cos > 0.0:
                  wsum += cos
            iq.c_fade[cur] = c * fade
            iq.v_weight[cur] = wsum
            sq.accum_hdr[2 * cur] = wp.vec3(0.0)
            sq.accum_hdr[2 * cur + 1] = wp.vec3(0.0)
            inv_w = 1.0 / wp.max(wsum, 1.0e-20)
            if wsum > 0.0:
              if shadowed:
                for s_i in range(launch.rays):
                  to_t = area_lib.light_point(al, rect, sh_org, area_lights.pattern_point(pat, first + s_i)) - sh_org
                  d = wp.length(to_t)
                  if d > 0.0:
                    ray_d = to_t / d
                    cos = wp.dot(ray_d, sh_n)
                    if cos > 0.0:
                      _push_shadow_ray(
                        sq,
                        sh_org,
                        ray_d,
                        d * wp.static(area_lights.SHADOW_END),
                        wp.vec3(cos * inv_w),
                        worldid,
                        sh_flags,
                        2 * cur,
                      )
              else:
                sq.accum_hdr[2 * cur] = wp.vec3(1.0)
            else:
              to_fb = area_lights.horizon_fallback_point(al, sh_n) - sh_org
              d_fb = wp.length(to_fb)
              if shadowed and d_fb > 0.0 and wp.dot(to_fb, sh_n) > 0.0:
                iq.v_weight[cur] = 1.0
                _push_shadow_ray(
                  sq,
                  sh_org,
                  to_fb / d_fb,
                  d_fb * wp.static(area_lights.SHADOW_END),
                  wp.vec3(1.0),
                  worldid,
                  sh_flags,
                  2 * cur,
                )
              elif not shadowed:
                iq.v_weight[cur] = 1.0
                sq.accum_hdr[2 * cur] = wp.vec3(1.0)
            if shadowed:
              _emit_light_shadows(
                geo,
                lit,
                sq,
                worldid,
                light,
                li,
                point,
                sh_n,
                sh_org,
                key,
                wp.static(area_lib._STREAM),
                wp.vec3(1.0),
                2 * cur + 1,
                0,
              )
            else:
              sq.accum_hdr[2 * cur + 1] = wp.vec3(1.0)
            cur += 1
      if phase == 0:
        if lum <= 0.0:
          pq.item_range[k] = wp.vec2i(0, 0)
          area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
          return
        least = wp.where(casters > 0, lum / float(wp.max(casters, 1)), 0.0)
        traced_from = wp.where(budget > 0 and ncaster > budget, strongest[wp.max(budget - 1, 0)], 0.0)
      elif phase == 1:
        if n_qual == 0:
          pq.item_range[k] = wp.vec2i(0, 0)
          area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
          return
        item_base = wp.atomic_add(iq.count, 0, n_qual)
        item_end = wp.min(item_base + n_qual, iq.capacity)
        pq.item_range[k] = wp.vec2i(item_base, item_end)
        cur = item_base
      phase += 1

  return area_shade_emit


@functools.cache
def make_area_reduce() -> wp.Kernel:
  """Reduces soft & hard area-shadow visibilities into `AreaLaunch` outputs."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def area_reduce(
    # In:
    pq: AreaPixelQueue,
    iq: AreaItemQueue,
    sq: ShadowBatch,
    # Out:
    launch: area_lib.AreaLaunch,
  ):
    """Combines per-light soft/hard visibility items back into pixel `(worldid, adr)`."""
    k = wp.tid()
    n = wp.min(pq.count[0], pq.capacity)
    if k >= n:
      return
    rng = pq.item_range[k]
    if rng[0] >= rng[1]:
      return
    wa = pq.world_adr[k]
    worldid = wa[0]
    adr = wa[1]
    soft = wp.vec3(0.0)
    hard = wp.vec3(0.0)
    total = wp.vec3(0.0)
    state = int(0)
    for cur in range(rng[0], rng[1]):
      c_fade = iq.c_fade[cur]
      wsum = iq.v_weight[cur]
      v_rgb = sq.accum_hdr[2 * cur]
      v_hard = sq.accum_hdr[2 * cur + 1]
      seen = wp.cw_mul(c_fade, v_hard)
      soft += wp.where(wsum > 0.0, wp.cw_mul(c_fade, v_rgb), seen)
      hard += seen
      total += c_fade
      state = area_lib.state_of(state, wsum, v_rgb)
    area_lib.write_sums(launch, worldid, adr, soft, hard, total, state)

  return area_reduce


@functools.cache
def make_rtao_emit() -> wp.Kernel:
  """Emits 1-spp cosine-weighted short hemisphere RTAO rays into `ShadowBatch` (direct mode)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def rtao_emit(
    # In:
    out: OutputArrays,
    launch: rtao_lib.RtaoLaunch,
    first: int,
    cnt: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Packs one 1-spp RTAO visibility ray per pixel for direct `trace_shadow_batch`."""
    i = wp.tid()
    if i >= cnt:
      return
    unit = first + i
    worldid = unit // launch.npix
    adr = unit - worldid * launch.npix
    if skipped(out, worldid):
      sq.ray0[i] = wp.vec4(0.0)
      sq.accum_hdr[i] = wp.vec3(1.0)
      return
    normal = rtao_lib._read_vec3(out, wp.static(OUT_NORMAL), out.table.normal, out.table.normal16, worldid, adr)
    n2 = wp.length_sq(normal)
    if n2 <= 1.0e-12:
      sq.ray0[i] = wp.vec4(0.0)
      sq.accum_hdr[i] = wp.vec3(1.0)
      return
    n = normal * (1.0 / wp.sqrt(n2))
    pos = rtao_lib._read_vec3(out, wp.static(OUT_POSITION), out.table.position, out.table.position16, worldid, adr)
    ng = n
    if launch.geo_normal_oct.shape[1] == launch.npix:
      oct_val = launch.geo_normal_oct[worldid, adr]
      if oct_val != wp.uint32(0):
        ng = unpack_unit(oct_val)
    t, b = brdf.orthonormal_basis(n)
    pixel_hash = wp.uint32(seeds.pixel_seed(launch.seed[0], worldid, adr))
    frame_idx = launch.frame[worldid % launch.frame.shape[0]]
    u = brdf.r2_sample_2d(pixel_hash, frame_idx)
    phi = wp.static(2.0 * wp.pi) * u[0]
    cos_theta = wp.sqrt(wp.clamp(1.0 - u[1], 0.0, 1.0))
    sin_theta = wp.sqrt(wp.clamp(u[1], 0.0, 1.0))
    direction = wp.normalize(t * (sin_theta * wp.cos(phi)) + b * (sin_theta * wp.sin(phi)) + n * cos_theta)
    d_ng = wp.dot(direction, ng)
    if d_ng < 0.0:
      direction = direction - ng * (2.0 * d_ng)
      d_ng = -d_ng
    if d_ng < 0.02:
      direction = wp.normalize(direction + ng * (0.02 - d_ng))
    pos_scale = 1.0 + wp.length(pos)
    eps = wp.where(
      out_half(out.half, wp.static(OUT_POSITION)),
      wp.max(2.5e-3, 2.5e-3 * pos_scale),
      wp.max(1.0e-4, 1.0e-4 * pos_scale),
    )
    org = pos + ng * eps
    sq.accum_hdr[i] = wp.vec3(0.0)
    sq.ray0[i] = wp.vec4(org[0], org[1], org[2], launch.radius)
    sq.weight[i] = wp.vec3(1.0, 0.0, 0.0)
    sq.meta[i] = wp.vec3i(worldid & wp.static(WORLD_MASK), i, wp.cast(pack_unit(direction), wp.int32))

  return rtao_emit


@functools.cache
def make_rtao_reduce() -> wp.Kernel:
  """Copies 1-spp RTAO visibility from `ShadowBatch.accum_hdr` into `RtaoLaunch.raw_ao`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def rtao_reduce(
    # In:
    out: OutputArrays,
    sq: ShadowBatch,
    first: int,
    cnt: int,
    # Out:
    launch: rtao_lib.RtaoLaunch,
  ):
    """Stores direct-mode binary visibility (1 = unoccluded, 0 = occluded) into `launch.raw_ao`."""
    i = wp.tid()
    if i >= cnt:
      return
    unit = first + i
    worldid = unit // launch.npix
    adr = unit - worldid * launch.npix
    if skipped(out, worldid):
      return
    launch.raw_ao[worldid, adr] = wp.float16(sq.accum_hdr[i][0])

  return rtao_reduce


# ---------------------------------------------------------------------------
# 64-bit UsdLux `shadowLink` Batched Closest-Hit Walk (zero ThinLaunchParams changes)
# ---------------------------------------------------------------------------


@wp.struct
class LinkedShadowState:
  """Per-ray walk state for 64-bit `shadowLink` filtering via `ClosestBatch`."""

  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  remaining: wp.array1d[wp.float32]
  vis: wp.array1d[wp.vec3]
  active: wp.array1d[wp.int32]
  last_inst: wp.array1d[wp.vec2i]


@functools.cache
def make_linked_shadow_init() -> wp.Kernel:
  """Copies active `ShadowBatch` rays into `LinkedShadowState` + `ClosestBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def linked_shadow_init(
    # In:
    sq: ShadowBatch,
    stride: int,
    # Out:
    st: LinkedShadowState,
    cb: ClosestBatch,
  ):
    """Initializes `LinkedShadowState` and queues the first closest-hit pass (grid-stride)."""
    n = wp.min(sq.count[0], sq.capacity)
    if wp.tid() == 0:
      cb.count[0] = n
    step = wp.max(stride, 1)
    i = wp.tid()
    while i < n:
      r0 = sq.ray0[i]
      max_d = r0[3]
      if max_d > 0.0:
        org = wp.vec3(r0[0], r0[1], r0[2])
        d = unpack_unit(wp.cast(sq.meta[i][2], wp.uint32))
        worldid = sq.meta[i][0] & wp.static(WORLD_MASK)
        st.origin[i] = org
        st.direction[i] = d
        st.remaining[i] = max_d
        st.vis[i] = wp.vec3(1.0)
        st.active[i] = 1
        st.last_inst[i] = wp.vec2i(-1, -1)
        _push_closest_ray(cb, i, org, d, max_d, _pack_wf(worldid, wp.static(CL_FLAG_UNCULLED)), -1)
      else:
        st.active[i] = 0
        cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      i += step

  return linked_shadow_init


@functools.cache
def make_linked_shadow_emit() -> wp.Kernel:
  """Re-emits surviving active `LinkedShadowState` rays into `ClosestBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def linked_shadow_emit(
    # In:
    sq: ShadowBatch,
    st: LinkedShadowState,
    stride: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Pushes active linked-shadow continuation rays into `cb` (inactive get `max_dist = -1`)."""
    n = wp.min(sq.count[0], sq.capacity)
    step = wp.max(stride, 1)
    i = wp.tid()
    while i < n:
      if st.active[i] != 0 and st.remaining[i] > 0.0:
        worldid = sq.meta[i][0] & wp.static(WORLD_MASK)
        _push_closest_ray(
          cb, i, st.origin[i], st.direction[i], st.remaining[i], _pack_wf(worldid, wp.static(CL_FLAG_UNCULLED)), -1
        )
      else:
        cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      i += step

  return linked_shadow_emit


@functools.cache
def make_linked_shadow_step() -> wp.Kernel:  # noqa: C901, PLR0915 (64-bit shadowLink closest-hit walk)
  """Steps active linked-shadow rays past unlinked occluders or scatters unoccluded radiance."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def linked_shadow_step(  # noqa: C901, PLR0915 (64-bit shadowLink + NO_SHADOW + translucent pass-through)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # In:
    cb: ClosestBatch,
    shadow_light_idx: wp.array1d[wp.int32],
    stride: int,
    final_step: int,
    # Out:
    st: LinkedShadowState,
    sq: ShadowBatch,
  ):
    """Filters `cb.vis` hits against `bvh_lib.shadow_linked` and scatters surviving visibility."""
    n = wp.min(sq.count[0], sq.capacity)
    step = wp.max(stride, 1)
    i = wp.tid()
    while i < n:
      if st.active[i] != 0:
        meta = sq.meta[i]
        wf = meta[0]
        flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
        dst = meta[1]
        v_hit = load_vis_raw(cb.vis, i)
        gi = vis_gi(v_hit)
        if gi == -1:
          vis_fin = st.vis[i]
          if (flags & wp.static(SH_FLAG_SOFT)) != 0:
            _scatter_soft_shadow_hit(sq, i, sq.weight[i], vis_fin, -1.0)
          contrib = wp.cw_mul(sq.weight[i], vis_fin)
          if wp.length_sq(contrib) > 0.0:
            _add_direct_radiance(sq, dst, contrib, flags)
          st.active[i] = 0
        else:
          t_hit = vis_t(v_hit)
          worldid = wf & wp.static(WORLD_MASK)
          li = shadow_light_idx[i] if i < shadow_light_idx.shape[0] else -1
          linked = True
          opt_row = gi
          if gi >= 0 and gi < wp.static(rt_trace.FLEX_INSTANCE):
            opt_row = _optics_row(geo, worldid, gi)
            if opt_row < geo.instance_twosided.shape[0] and not casts_shadow(geo, opt_row):
              linked = False
            elif li >= 0 and lit.extras.shape[0] > 0:
              linked = bvh_lib.shadow_linked(lit.extras[0], li, gi)
          if not linked:
            d = st.direction[i]
            hit_p = st.origin[i] + d * t_hit
            eps = ray_offset(hit_p, offset_floor(geo, gi))
            rem = st.remaining[i] - (t_hit + eps)
            if rem <= 0.0 or final_step != 0:
              vis_fin = st.vis[i]
              if (flags & wp.static(SH_FLAG_SOFT)) != 0:
                _scatter_soft_shadow_hit(sq, i, sq.weight[i], vis_fin, -1.0)
              contrib = wp.cw_mul(sq.weight[i], vis_fin)
              if wp.length_sq(contrib) > 0.0:
                _add_direct_radiance(sq, dst, contrib, flags)
              st.active[i] = 0
            else:
              st.origin[i] = hit_p + d * eps
              st.remaining[i] = rem
          else:
            # Shadow-linked occluder: check translucent shadow transmittance if enabled, using
            # per-world `_optics_row` and 2-slot entry/exit instance deduplication.
            passed = False
            if (
              (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0
              and gi >= 0
              and gi < wp.static(rt_trace.FLEX_INSTANCE)
              and opt_row < geo.instance_shadow_transmit.shape[0]
            ):
              tr = geo.instance_shadow_transmit[opt_row]
              if tr[0] > 0.0 or tr[1] > 0.0 or tr[2] > 0.0:
                seen = st.last_inst[i]
                if gi == seen[0] or gi == seen[1]:
                  vis_next = st.vis[i]
                else:
                  st.last_inst[i] = wp.vec2i(gi, seen[0])
                  tr_eff = tr if (flags & wp.static(SH_FLAG_TINTED)) != 0 else wp.vec3(color.luminance(tr))
                  vis_next = wp.cw_mul(st.vis[i], tr_eff)
                if wp.length_sq(vis_next) > 1.0e-6:
                  d = st.direction[i]
                  hit_p = st.origin[i] + d * t_hit
                  eps = ray_offset(hit_p, offset_floor(geo, gi))
                  rem = st.remaining[i] - (t_hit + eps)
                  st.vis[i] = vis_next
                  if rem <= 0.0 or final_step != 0:
                    if (flags & wp.static(SH_FLAG_SOFT)) != 0:
                      _scatter_soft_shadow_hit(sq, i, sq.weight[i], vis_next, -1.0)
                    contrib = wp.cw_mul(sq.weight[i], vis_next)
                    if wp.length_sq(contrib) > 0.0:
                      _add_direct_radiance(sq, dst, contrib, flags)
                    st.active[i] = 0
                  else:
                    st.origin[i] = hit_p + d * eps
                    st.remaining[i] = rem
                  passed = True
            if not passed:
              if (flags & wp.static(SH_FLAG_SOFT)) != 0:
                _scatter_soft_shadow_hit(sq, i, sq.weight[i], wp.vec3(0.0), t_hit)
              st.active[i] = 0
      i += step

  return linked_shadow_step
