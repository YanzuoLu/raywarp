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
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import RUNTIME_LIGHTS
from raywarp.core.kernels.abi.output_layout import OUT_POSITION
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, casts_shadow, instance_pose, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, skipped, vec3hs, vec3s
from raywarp.core.kernels.abi.tables import batched1d, emission_radiance, exposure_at
from raywarp.core.kernels.abi.toggles import out_half
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.queue_fault import FAULT_AREA, FAULT_CHAIN, FAULT_REEMISSION, QueueFault, latch_queue_fault
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  BUDGET_MODE_CASTER,
  CL_FLAG_UNCULLED,
  EMIT_AOV,
  EMIT_BUDGET,
  EMIT_FAST,
  EMIT_LEAN,
  EMIT_REFLECT_FAST,
  FLAG_SHIFT,
  LAYER_FLAG_WRITE_OBS,
  SH_FLAG_BASE_REFL,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_SOFT,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  SHADOW_COUNT,
  SHADOW_REPLAY,
  THIN_TINTED_SHADOWS,
  WAVEFRONT_FAST_FEATURES,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  WORLD_MASK,
  AreaShadowPattern,
  BudgetQueue,
  ClosestBatch,
  LayerQueue,
  ReflectQueue,
  ShadowBatch,
  WavefrontChunk,
  WavefrontGeo,
  _add_direct_radiance,
  _add_shadow_chain,
  _apply_jitter,
  _apply_rolling_shutter,
  _clear_chain,
  _clear_shadow_chain,
  _emit_light_shadows_linked,
  _emit_prepared_area_shadow,
  _in_solid_rt,
  _optics_hit,
  _optics_row,
  _pack_wf,
  _prepare_area_shadow,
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
  add_vec3_term,
  decode_vis_hit,
  fast_div,
  load_vis_raw,
  make_camera_dispatch,
  make_direct_shapers,
  make_fast_direct_shaper,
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
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.environment.fog import fog_exposure, height_fog_amount
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import ltc, punctual, sources
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.shade.shadows import area as area_lib
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary

wp.set_module_options(dict(WF_MODULE_OPTIONS))


@wp.struct
class AreaRoot:
  """One already shaded area-query root and its full-candidate qualification thresholds."""

  lobes: material.Lobes
  point: wp.vec3
  normal: wp.vec3
  origin: wp.vec3
  view: wp.vec3
  nov: float
  least: float
  traced_from: float
  qualified: int
  first_sample: int
  seed: int
  sh_flags: int
  shadowed: int


@wp.struct
class AreaPixelSum:
  """An area pixel's unrounded sum across consecutive light-item windows."""

  soft: wp.vec3
  hard: wp.vec3
  total: wp.vec3
  state: int


@wp.struct
class AreaItemShadow:
  """Normalized soft and hard sampling state, shared by all windows of one selected item."""

  hard: AreaShadowPattern
  rect: area_lights.SphericalRect
  pattern: wp.vec3i
  world: int
  pixel: int
  light: int
  first_sample: int
  rays: int
  flags: int
  shadowed: int
  wsum: float


@wp.struct
class AreaPixelQueue:
  """Compacted active pixels needing soft area-light re-tracing (`shadows.area_rays`)."""

  world_adr: wp.array1d[wp.vec2i]
  pixel_info: wp.array1d[wp.vec3i]
  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  cone: wp.array1d[wp.vec2]
  item_range: wp.array1d[wp.vec2i]
  roots: wp.array1d[AreaRoot]
  sums: wp.array1d[AreaPixelSum]
  windowed: int
  fault: QueueFault
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@wp.struct
class AreaItemQueue:
  """Compacted per-(pixel, area light) records reduced after batched soft+hard shadow tracing."""

  c_fade: wp.array1d[wp.vec3]
  v_weight: wp.array1d[wp.float32]
  shadows: wp.array1d[AreaItemShadow]
  count: wp.array1d[wp.int32]
  capacity: wp.int32


@wp.func(inline=True)
def _resolve_budget_row(bq: BudgetQueue, sq: ShadowBatch, bi: int) -> wp.vec3:
  """A budget row's contribution after both visibility streams are complete."""
  mode = bq.mode_flags[bi] & wp.static(WORLD_MASK)
  total = bq.total[bi]
  casters = bq.casters[bi]
  traced = bq.traced[bi]
  lit_traced = sq.budget_vis[2 * bi]
  if mode == wp.static(BUDGET_MODE_CASTER):
    shaded = shadow_budget.ratio_estimate(total, casters, traced, lit_traced)
    next_y = bq.next_y[bi]
    weakest_y = bq.weakest_y[bi]
    if next_y > 0.0:
      margin = wp.clamp((weakest_y - next_y) / wp.max(weakest_y, 1.0e-30), 0.0, 1.0)
      lit_next = sq.budget_vis[2 * bi + 1]
      shaded_more = shadow_budget.ratio_estimate(total, casters, traced + bq.next_c[bi], lit_traced + lit_next)
      shaded = shaded_more + (shaded - shaded_more) * margin
    return wp.cw_mul(shaded, bq.layer_scale[bi])
  contrib = lit_traced + casters * shadow_budget.visible_share(traced + lit_traced, total)
  return wp.cw_mul(contrib, bq.layer_scale[bi])


@functools.cache
def make_resolve_budget() -> wp.Kernel:
  """Scattered resolve of shadow-budget and far-field visibility rows."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def resolve_budget(
    # In:
    bq: BudgetQueue,
    stride: int,
    start_offset: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Resolves completed visibility rows into their destination samples (grid-stride)."""
    n = wp.min(bq.count[0], bq.capacity)
    step = wp.max(stride, 1)
    bi = start_offset + wp.tid()
    while bi < n:
      dst = bq.dst_slot[bi]
      flags = (bq.mode_flags[bi] >> wp.static(FLAG_SHIFT)) & 0xFF
      contrib = _resolve_budget_row(bq, sq, bi)
      wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
      if (flags & wp.static(SH_FLAG_DIRECT)) != 0:
        wf_atomic_add_vec3(sq.accum_direct, dst, contrib)
      bi += step

  return resolve_budget


@functools.cache
def make_reset_ordered() -> wp.Kernel:
  """Reset the current shadow and budget chains; the reflection chains start once per chunk."""

  @wp.kernel(**wf_kernel_options(max_registers=32))
  def reset_ordered(
    n_roots: int, n_producers: int, reset_reflections: int, sq: ShadowBatch, bq: BudgetQueue, rq: ReflectQueue
  ):
    i = wp.tid()
    if sq.ordered != 0 and i < n_producers:
      _clear_shadow_chain(sq, i)
      if sq.phase == wp.static(SHADOW_COUNT):
        sq.emitted[i] = wp.int64(0)
        sq.event_budget[i] = -1
    if bq.ordered != 0 and i < n_roots:
      _clear_chain(bq.first, bq.last, i)
    if rq.ordered != 0 and reset_reflections != 0 and i < n_roots:
      _clear_chain(rq.first, rq.last, i)

  return reset_ordered


@wp.func(inline=True)
def _reflect_row_valid(rq: ReflectQueue, root: int, row: int) -> bool:
  n = wp.min(rq.count[0], rq.capacity)
  if row < 0 or row >= n:
    latch_queue_fault(rq.fault, wp.static(FAULT_CHAIN), -1, root, row, wp.int64(0), wp.int64(row), wp.int64(n))
    return False
  if rq.dst_slot[row] != root:
    world = rq.world_flags[row] & wp.static(WORLD_MASK)
    latch_queue_fault(rq.fault, wp.static(FAULT_CHAIN), world, root, row, wp.int64(0),
                      wp.int64(rq.dst_slot[row]), wp.int64(root))
    return False
  return True


@wp.func(inline=True)
def _next_reflection(rq: ReflectQueue, root: int, row: int) -> int:
  following = rq.next[row]
  if following != -1 and following <= row:
    world = rq.world_flags[row] & wp.static(WORLD_MASK)
    latch_queue_fault(rq.fault, wp.static(FAULT_CHAIN), world, root, row, wp.int64(0), wp.int64(following), wp.int64(row))
    return -1
  return following


@functools.cache
def make_shadow_prefix() -> wp.Kernel:
  """Logical ordinal bases for one stage, independent of compacted producer order."""

  @wp.kernel(**wf_kernel_options(max_registers=32))
  def shadow_prefix(
    rq: ReflectQueue, n_samples: int, spp2: int, reflections: int, start_offset: int, sq: ShadowBatch
  ):
    i = start_offset + wp.tid()
    if reflections != 0:
      prefix = wp.int64(0)
      ri = rq.first[i]
      while ri != -1 and _reflect_row_valid(rq, i, ri):
        sq.prefix[ri] = prefix
        prefix += sq.emitted[ri]
        ri = _next_reflection(rq, i, ri)
    elif i < n_samples:
      sq.prefix[i] = wp.int64(0)
    else:
      sq.prefix[i] = sq.emitted[(i - n_samples) * spp2]

  return shadow_prefix


@functools.cache
def make_clear_shadow_window() -> wp.Kernel:
  """Reset the physical rows and chain ends, retaining the counted logical producers."""

  @wp.kernel(**wf_kernel_options(max_registers=32))
  def clear_shadow_window(rq: ReflectQueue, reflections: int, sq: ShadowBatch):
    i = wp.tid()
    if i == 0:
      sq.count[0] = 0
    if reflections == 0 or i < rq.count[0]:
      _clear_shadow_chain(sq, i)

  return clear_shadow_window


@functools.cache
def make_replay_shadows(*, reflections: bool) -> wp.Kernel:
  """Re-enter only the selected light emission loop, with its frozen first-pass arguments."""
  lean, budgeted, hit = make_direct_shapers()
  fast_hit = make_fast_hit_direct_shaper()
  fast = make_fast_direct_shaper()
  name = "replay_reflection_shadows" if reflections else "replay_surface_shadows"

  @wp.kernel(name=name, **wf_kernel_options(max_registers=None))
  @concrete(geo=WavefrontGeo)
  def replay_shadows(
    geo: WavefrontGeo,
    lit: Lights,
    rq: ReflectQueue,
    bq: BudgetQueue,
    shadow_light_idx: wp.array1d[wp.int32],
    start_offset: int,
    sq: ShadowBatch,
  ):
    i = start_offset + wp.tid()
    if wp.static(reflections):
      if i >= rq.count[0]:
        return
    first = sq.prefix[i]
    num = sq.emitted[i]
    if num <= wp.int64(0) or first + num <= sq.window_first or first >= sq.window_first + wp.int64(sq.window_width):
      return
    sq.producer = i
    sq.cursor[i] = wp.int64(0)
    event = sq.event[i]
    sq.root = event.dst * sq.fault.spp2 if event.kind == wp.static(EMIT_AOV) else event.dst
    if wp.static(reflections):
      if event.kind == wp.static(EMIT_REFLECT_FAST):
        fast_hit(
          geo, lit, sq, shadow_light_idx, event.world, event.lobes, event.point, event.normal, event.origin,
          event.view, event.nov, event.seed, event.stream, event.sun, event.head_dir, event.head, event.scale,
          event.dst, event.flags, event.vndf_exposure, event.spread,
        )
      else:
        hit(
          geo, lit, sq, shadow_light_idx, event.world, event.lobes, event.point, event.normal, event.origin,
          event.view, event.nov, event.seed, event.stream, event.sun, event.head_dir, event.head, event.scale,
          event.dst, event.flags, event.vndf_exposure, event.spread,
        )
    else:
      if event.kind == wp.static(EMIT_FAST):
        fast(
          geo, lit, sq, event.world, event.lobes, event.point, event.normal, event.origin, event.view, event.nov,
          event.seed, event.stream, event.head_dir, event.head, event.dst, event.flags, 0,
        )
      elif event.kind == wp.static(EMIT_LEAN):
        lean(
          geo, lit, sq, bq, shadow_light_idx, event.world, event.lobes, event.point, event.normal, event.origin,
          event.view, event.nov, event.seed, event.stream, event.head_dir, event.head, event.scale, event.dst, event.flags, 0,
        )
      elif event.kind == wp.static(EMIT_BUDGET):
        budgeted(
          geo, lit, sq, bq, shadow_light_idx, event.world, event.lobes, event.point, event.normal, event.origin,
          event.view, event.nov, event.seed, event.stream, event.head_dir, event.head, event.scale, event.dst, event.flags,
        )
      elif event.kind == wp.static(EMIT_AOV):
        light = punctual.fetch(lit, event.world, event.light)
        _emit_light_shadows_linked(
          geo, lit, sq, shadow_light_idx, event.world, light, event.light, event.point, event.normal, event.origin,
          event.seed, event.stream, event.scale, event.dst, event.flags,
        )
    if sq.cursor[i] != num:
      latch_queue_fault(
        sq.fault, wp.static(FAULT_REEMISSION), event.world, sq.root, i, sq.window_first, sq.cursor[i], num,
      )

  return replay_shadows


@functools.cache
def make_reduce_shadows() -> wp.Kernel:
  """One writer per camera sample, after Stage 3A or one Stage 3C shadow batch."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def reduce_shadows(
    bq: BudgetQueue,
    n_samples: int,
    n_center: int,
    resolve_budget: int,
    start_offset: int,
    sq: ShadowBatch,
  ):
    """Consume the sample's shadow and budget rows in order, adding onto existing sums."""
    i = start_offset + wp.tid()
    _add_shadow_chain(sq, i)
    if i < n_center:
      # Only the independent center observation emits to this pixel's shadow AOV.
      _add_shadow_chain(sq, n_samples + i)
    if bq.ordered != 0 and resolve_budget != 0:
      bi = bq.first[i]
      n = wp.min(bq.capacity, bq.count[0])
      while bi != -1:
        if bi < 0 or bi >= n or bq.dst_slot[bi] != i:
          latch_queue_fault(sq.fault, wp.static(FAULT_CHAIN), -1, i, i, sq.window_first, wp.int64(bi), wp.int64(n))
          return
        v = _resolve_budget_row(bq, sq, bi)
        sq.accum_hdr[i] = add_vec3_term(sq.accum_hdr[i], v)
        if ((bq.mode_flags[bi] >> wp.static(FLAG_SHIFT)) & wp.static(SH_FLAG_DIRECT)) != 0:
          sq.accum_direct[i] = add_vec3_term(sq.accum_direct[i], v)
        following = bq.next[bi]
        if following != -1 and following <= bi:
          latch_queue_fault(sq.fault, wp.static(FAULT_CHAIN), -1, i, i, sq.window_first, wp.int64(following), wp.int64(bi))
          return
        bi = following

  return reduce_shadows


@functools.cache
def make_reduce_reflections() -> wp.Kernel:
  """Submit all local reflection terms, then all reflection shadow terms, per sample."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def reduce_reflections(rq: ReflectQueue, include_local: int, include_shadows: int, start_offset: int, sq: ShadowBatch):
    i = start_offset + wp.tid()
    ri = rq.first[i]
    if ri == -1:
      return
    if include_local != 0:
      hdr = sq.accum_hdr[i]
      while ri != -1 and _reflect_row_valid(rq, i, ri):
        flags = (rq.world_flags[ri] >> wp.static(FLAG_SHIFT)) & 0xFF
        imm = rq.unoccluded[ri]
        has_imm = imm[0] != 0.0 or imm[1] != 0.0 or imm[2] != 0.0
        if has_imm:
          hdr = hdr + imm
        hdr = hdr + rq.weight[ri]
        if (flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          indirect = sq.accum_indirect[i]
          if has_imm:
            indirect = indirect + imm
          sq.accum_indirect[i] = indirect + rq.weight[ri]
        ri = _next_reflection(rq, i, ri)
      sq.accum_hdr[i] = hdr
    if include_shadows != 0:
      ri = rq.first[i]
      while ri != -1 and _reflect_row_valid(rq, i, ri):
        _add_shadow_chain(sq, ri)
        ri = _next_reflection(rq, i, ri)

  return reduce_reflections


@functools.cache
def _make_shade_reflection(*, fast: bool) -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3B reflection kernel factory)
  """Unified Stage 3B reflection shading kernel factory (`fast=True`: lean opaque no-fog PBR at
  128 regs; `fast=False`: full fog, translucency, light panels, SVGF reflection distance)."""
  f = WAVEFRONT_FAST_FEATURES if fast else WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f, surface_ext=not fast)
  shading_lobes = material.lobes_of(f)
  hit_ambient = ambient.make_hit_ambient(f)
  relative_emission = material.make_relative_emission(f)
  panel_emissive = None if fast else reflections._make_panel_emissive(f)
  if fast:
    shade_hit_direct = make_fast_hit_direct_shaper()
  else:
    _lean, _budgeted, shade_hit_direct = make_direct_shapers()
  k_name = "shade_reflection_fast" if fast else "shade_reflection"
  max_regs = 128 if fast else None

  @wp.kernel(name=k_name, **wf_kernel_options(max_registers=max_regs))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_reflection(  # noqa: C901, PLR0915 (single Stage 3B reflection shading kernel)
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
      sq.root = dst
      weight = rq.weight[i]
      unoccluded = rq.unoccluded[i]
      sq.producer = i if rq.ordered != 0 else dst
      _clear_shadow_chain(sq, sq.producer)
      if sq.phase == wp.static(SHADOW_COUNT):
        sq.emitted[sq.producer] = wp.int64(0)
        sq.event_budget[sq.producer] = -1
      if rq.ordered != 0:
        sq.reflection_local = 1
        sq.reflection_immediate = rq.unoccluded
        rq.unoccluded[i] = wp.vec3(0.0)

      r0 = cb.ray0[i]
      origin = wp.vec3(r0[0], r0[1], r0[2])
      direction = cb.direction[i]
      hit = decode_vis_hit(geo, mats, cb.vis, worldid, i, origin, direction)
      contrib = wp.vec3(0.0)
      if hit.instance_id == -1:
        miss_rad = unoccluded
        if env.params.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          miss_rad = reflections.soft_clamp_vndf(miss_rad, exposure_at(env.exposure, worldid))
        contrib = wp.cw_mul(miss_rad, weight)
      else:
        if wp.static(not fast):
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

        headlight_dir = unpack_unit(rq.head_packed[i])
        ss = rq.seed_stream[i]
        pixel_seed = ss[0]
        stream = ss[1]

        shadow_scale = weight
        fog_on = False
        fog_t = float(1.0)
        if wp.static(not fast):
          # Single fog transmittance evaluation (distance and exponential height fog).
          if (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
            op = wp.clamp(surf.alpha, 0.0, 1.0)
            if op < 1.0 and not surf.specular_only:
              shadow_scale = shadow_scale * op
          fog_on = (p.rt.flags & wp.static(toggles.FOG)) != 0 and (env.bits2 & wp.static(toggles.FOG)) != 0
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
        direct_imm = shade_hit_direct(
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
          spread,
        )
        if wp.static(fast):
          emissive = surf.emissive
        else:
          src_normal = unpack_unit(rq.normal_packed[i])
          emissive = panel_emissive(geo, mats, lit, worldid, hit.instance_id, origin, src_normal, surf.emissive)  # pyrefly: ignore[not-callable]
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          emissive = surface.coat_emission(lobes, emissive)
        rel = relative_emission(p.relative_emission, surf)
        radiance = direct_imm + amb_rad + emission_radiance(emissive, exposure, rel)
        if wp.static(not fast):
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
      if rq.ordered != 0:
        rq.weight[i] = contrib
      else:
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      i += step

  return shade_reflection


def make_shade_reflection_fast() -> wp.Kernel:
  """Lean Stage 3B reflection shading kernel for standard opaque no-fog PBR scenes (`Materials`,
  `WAVEFRONT_FAST_FEATURES`, punctual + headlight direct lighting only, grid-stride)."""
  return _make_shade_reflection(fast=True)


def make_shade_reflection() -> wp.Kernel:
  """Stage 3B reflection shading kernel: shades hits from `ReflectQueue` + `ClosestBatch.vis`
  with single-pass distance/height fog evaluation (grid-stride)."""
  return _make_shade_reflection(fast=False)


def _build_shade_layer() -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3C unified factory)
  """Builds the unified Stage 3C translucent layer shading kernel (grid-stride, handling both
  non-budgeted and top-K budgeted shadows via runtime `geo.rt.budget > 0`)."""
  f = WAVEFRONT_FEATURES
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
  shade_direct_lean, shade_direct_budgeted, _shade_hit = make_direct_shapers()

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
      sq.producer = dst
      sq.root = dst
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
def make_shade_layer() -> wp.Kernel:
  """Stage 3C unified translucent layer shading kernel (supports both non-budgeted and top-K
  budgeted shadow paths at runtime, eliminating the duplicate `shade_layer_budgeted` module)."""
  return _build_shade_layer()


@functools.cache
def make_area_primary_emit() -> wp.Kernel:
  """Emits primary re-trace rays for pixels with softening area lights (`shadows.area_rays`)."""
  f = WAVEFRONT_FEATURES
  cell_source = cast(
    "sources.Source[int]",
    sources.make_source(
      nlight=RUNTIME_LIGHTS, culling=True, cap=0, has_spot=True, ies=True, bound=f.bound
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
    cap = wp.min(pq.capacity, cb.capacity)
    if idx >= cap:
      latch_queue_fault(pq.fault, wp.static(FAULT_AREA), worldid, adr, adr, wp.int64(0),
                        wp.int64(idx) + wp.int64(1), wp.int64(cap))
    if idx < cap:
      _push_closest_ray(
        cb, idx, ray_origin, direction, wp.min(seen_dist * wp.static(area_lib._REACH), max_dist), _pack_wf(worldid, 0), -1
      )
      pq.world_adr[idx] = wp.vec2i(worldid, adr)
      pq.pixel_info[idx] = pixel
      pq.origin[idx] = ray_origin
      pq.direction[idx] = direction
      pq.cone[idx] = wp.vec2(width, spread)

  return area_primary_emit


@wp.func
def _area_item_input(
  geo: WavefrontGeo, light: punctual.Light, world: int, pixel: int, li: int, origin: wp.vec3, normal: wp.vec3,
  first: int, rays: int, seed: int, flags: int, shadowed: int, nlight: int,
) -> AreaItemShadow:
  item_shadow = AreaItemShadow()
  al = area_lights.area_of(light)
  if shadowed != 0:
    item_shadow.hard = _prepare_area_shadow(
      al, origin, normal, wp.max(geo.rt.shadow_samples, 1), seed, wp.static(area_lib._STREAM), nlight, li,
    )
  else:
    item_shadow.hard.area = al
    item_shadow.hard.origin = origin
    item_shadow.hard.normal = normal
  if al.shape == wp.static(area_lights.SHAPE_RECT):
    item_shadow.rect = area_lights.rect_of(al, origin)
  item_shadow.pattern = area_lib.light_pattern(world, li)
  item_shadow.world = world
  item_shadow.pixel = pixel
  item_shadow.light = li
  item_shadow.first_sample = first
  item_shadow.rays = rays
  item_shadow.flags = flags
  item_shadow.shadowed = shadowed
  wsum = float(0.0)
  for s in range(rays):
    to_t = area_lib.light_point(al, item_shadow.rect, origin, area_lights.pattern_point(item_shadow.pattern, first + s)) - origin
    d = wp.length(to_t)
    if d > 0.0:
      cos = wp.dot(to_t / d, normal)
      if cos > 0.0:
        wsum += cos
  item_shadow.wsum = wsum
  return item_shadow


@wp.func
def _emit_area_item(sq: ShadowBatch, iq: AreaItemQueue, cur: int, e: AreaItemShadow):
  al, origin, normal = e.hard.area, e.hard.origin, e.hard.normal
  if e.shadowed == 0:
    if sq.phase != wp.static(SHADOW_REPLAY):
      iq.v_weight[cur] = e.wsum if e.wsum > 0.0 else 1.0
      sq.accum_hdr[2 * cur] = wp.vec3(1.0)
      sq.accum_hdr[2 * cur + 1] = wp.vec3(1.0)
    return
  sq.producer = cur
  sq.root = e.pixel
  if e.wsum > 0.0:
    inv_w = 1.0 / wp.max(e.wsum, 1.0e-20)
    for s in range(e.rays):
      to_t = area_lib.light_point(al, e.rect, origin, area_lights.pattern_point(e.pattern, e.first_sample + s)) - origin
      d = wp.length(to_t)
      if d > 0.0:
        ray_d = to_t / d
        cos = wp.dot(ray_d, normal)
        if cos > 0.0:
          _push_shadow_ray(sq, origin, ray_d, d * wp.static(area_lights.SHADOW_END),
                           wp.vec3(cos * inv_w), e.world, e.flags, 2 * cur)
  else:
    to_fb = area_lights.horizon_fallback_point(al, normal) - origin
    d_fb = wp.length(to_fb)
    if d_fb > 0.0 and wp.dot(to_fb, normal) > 0.0:
      if sq.phase != wp.static(SHADOW_REPLAY):
        iq.v_weight[cur] = 1.0
      _push_shadow_ray(sq, origin, to_fb / d_fb, d_fb * wp.static(area_lights.SHADOW_END),
                       wp.vec3(1.0), e.world, e.flags, 2 * cur)
  _emit_prepared_area_shadow(sq, sq.count, e.hard, e.world, e.light, wp.vec3(1.0), 2 * cur + 1, e.flags, 0)


@wp.func
def _start_area_item(sq: ShadowBatch, iq: AreaItemQueue, cur: int, c_fade: wp.vec3, e: AreaItemShadow):
  iq.c_fade[cur] = c_fade
  iq.v_weight[cur] = e.wsum
  sq.accum_hdr[2 * cur] = wp.vec3(0.0)
  sq.accum_hdr[2 * cur + 1] = wp.vec3(0.0)
  _clear_shadow_chain(sq, cur)
  if sq.phase == wp.static(SHADOW_COUNT):
    iq.shadows[cur] = e
    sq.emitted[cur] = wp.int64(0)
    sq.prefix[cur] = wp.int64(0)
  _emit_area_item(sq, iq, cur, e)


@functools.cache
def _make_area_shaders() -> tuple[wp.Kernel, wp.Kernel]:  # noqa: C901, PLR0915 (area shadow shading + ray emission)
  """Shades re-traced area-shadow hits and emits batched soft + hard shadow rays into `sq`."""
  f = WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  area_eval, cam_source, _hit_src, _head = make_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  cam_begin = cam_source.begin_for or cam_source.begin
  cam_light_of = cam_source.light_of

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
    inst_id: int,
  ):
    return cam_begin(geo, lit, worldid, point, normal, inst_id)  # pyrefly: ignore[bad-argument-count]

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
    if pq.windowed != 0:
      pq.roots[k] = AreaRoot()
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

    slots, first_li, last_li, _rest = _area_cam_begin(geo, lit, worldid, point, normal, lobes.instance_id)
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
            sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, point, normal, origin)
            e = _area_item_input(geo, light, worldid, adr, li, sh_org, sh_n, first, launch.rays, key, sh_flags,
                                 int(shadowed), lit.nlight)
            _start_area_item(sq, iq, cur, c * fade, e)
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
        if pq.windowed != 0:
          root = AreaRoot()
          root.lobes = lobes
          root.point = point
          root.normal = normal
          root.origin = origin
          root.view = view
          root.nov = nov
          root.least = least
          root.traced_from = traced_from
          root.qualified = n_qual
          root.first_sample = first
          root.seed = key
          root.sh_flags = sh_flags
          root.shadowed = int(shadowed)
          pq.roots[k] = root
          pq.sums[k] = AreaPixelSum()
          return
        item_base = wp.atomic_add(iq.count, 0, n_qual)
        item_end = wp.min(item_base + n_qual, iq.capacity)
        if item_base + n_qual > iq.capacity:
          latch_queue_fault(sq.fault, wp.static(FAULT_AREA), worldid, adr, k, wp.int64(0),
                            wp.int64(item_base) + wp.int64(n_qual), wp.int64(iq.capacity))
        pq.item_range[k] = wp.vec2i(item_base, item_end)
        cur = item_base
      phase += 1

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo)
  def area_emit_items(
    geo: WavefrontGeo, lit: Lights, item_first: int, item_width: int, rays: int,
    pq: AreaPixelQueue, iq: AreaItemQueue, sq: ShadowBatch,
  ):
    k = wp.tid()
    if k >= wp.min(pq.count[0], pq.capacity):
      return
    root = pq.roots[k]
    n = wp.min(item_width, root.qualified - item_first)
    if n <= 0:
      pq.item_range[k] = wp.vec2i(0, 0)
      return
    base = wp.atomic_add(iq.count, 0, n)
    end = base + n
    if end > iq.capacity:
      wa = pq.world_adr[k]
      latch_queue_fault(sq.fault, wp.static(FAULT_AREA), wa[0], wa[1], k, wp.int64(item_first),
                        wp.int64(end), wp.int64(iq.capacity))
      pq.item_range[k] = wp.vec2i(0, 0)
      return
    pq.item_range[k] = wp.vec2i(base, end)
    world = pq.world_adr[k][0]
    slots, first_li, last_li, _rest = _area_cam_begin(geo, lit, world, root.point, root.normal, root.lobes.instance_id)
    ctx = ctx_fn(lit, root.lobes, root.normal, root.view, root.nov)
    ordinal = int(0)
    cur = base
    for j in range(first_li, last_li):
      li = cam_light_of(lit, slots, j)
      light = punctual.fetch(lit, world, li)
      fade = area_lib.softness(light, root.origin)
      if fade <= 0.0:
        continue
      c, casts = _area_unshadowed(lit, light, root.lobes, ctx, root.point, root.normal, root.view, root.nov)
      share = color.luminance(c)
      if casts and share > 0.0 and share >= root.least and share >= root.traced_from:
        if ordinal >= item_first:
          w = fade * wp.where(root.least > 0.0, wp.clamp(share / wp.max(root.least, 1.0e-30) - 1.0, 0.0, 1.0), 1.0)
          org, normal = _thin_shadow_origin_normal(lit, light, root.lobes, root.point, root.normal, root.origin)
          e = _area_item_input(geo, light, world, pq.world_adr[k][1], li, org, normal, root.first_sample, rays, root.seed,
                               root.sh_flags, root.shadowed, lit.nlight)
          _start_area_item(sq, iq, cur, c * w, e)
          cur += 1
          if cur == end:
            break
        ordinal += 1
    if cur != end:
      latch_queue_fault(sq.fault, wp.static(FAULT_REEMISSION), world, pq.world_adr[k][1], k, wp.int64(item_first),
                        wp.int64(cur - base), wp.int64(n))
      pq.item_range[k] = wp.vec2i(base, cur)

  return area_shade_emit, area_emit_items


def make_area_shade_emit() -> wp.Kernel:
  """Shade the area batch's primary hits and select lights over the whole candidate set."""
  return _make_area_shaders()[0]


def make_area_emit_items() -> wp.Kernel:
  """Emit a consecutive range of qualified items from already shaded area roots."""
  return _make_area_shaders()[1]


@functools.cache
def make_replay_area_shadows() -> wp.Kernel:
  """Re-emit only the current shadow window of each selected area item."""

  @wp.kernel(**wf_kernel_options(max_registers=96))
  def replay_area_shadows(iq: AreaItemQueue, sq: ShadowBatch):
    i = wp.tid()
    if i >= wp.min(iq.count[0], iq.capacity) or sq.emitted[i] <= sq.window_first:
      return
    sq.cursor[i] = wp.int64(0)
    item_shadow = iq.shadows[i]
    _emit_area_item(sq, iq, i, item_shadow)
    if sq.cursor[i] != sq.emitted[i]:
      latch_queue_fault(sq.fault, wp.static(FAULT_REEMISSION), item_shadow.world, item_shadow.pixel, i, sq.window_first,
                        sq.cursor[i], sq.emitted[i])

  return replay_area_shadows


@functools.cache
def make_clear_area_window() -> wp.Kernel:
  """Discard a consumed area window's row links and physical count, not its visibility sums."""

  @wp.kernel(**wf_kernel_options(max_registers=32))
  def clear_area_window(iq: AreaItemQueue, sq: ShadowBatch):
    i = wp.tid()
    if i == 0:
      sq.count[0] = 0
    if i < wp.min(iq.count[0], iq.capacity):
      _clear_shadow_chain(sq, i)

  return clear_area_window


@functools.cache
def make_area_reduce() -> wp.Kernel:
  """Reduces soft & hard area-shadow visibilities into `AreaLaunch` outputs."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def area_reduce(
    # In:
    pq: AreaPixelQueue,
    iq: AreaItemQueue,
    sq: ShadowBatch,
    item_first: int,
    finish_items: int,
    # Out:
    launch: area_lib.AreaLaunch,
  ):
    """Adds each ray to its item, and each completed item to its pixel in light order."""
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
    if pq.windowed != 0:
      sums = pq.sums[k]
      soft = wp.vec3(sums.soft)
      hard = wp.vec3(sums.hard)
      total = wp.vec3(sums.total)
      state = int(sums.state)
    for cur in range(rng[0], rng[1]):
      if sq.ordered != 0:
        _add_shadow_chain(sq, cur)
      if finish_items == 0:
        continue
      c_fade = iq.c_fade[cur]
      wsum = iq.v_weight[cur]
      v_rgb = sq.accum_hdr[2 * cur]
      v_hard = sq.accum_hdr[2 * cur + 1]
      seen = wp.cw_mul(c_fade, v_hard)
      soft += wp.where(wsum > 0.0, wp.cw_mul(c_fade, v_rgb), seen)
      hard += seen
      total += c_fade
      state = area_lib.state_of(state, wsum, v_rgb)
    if finish_items == 0:
      return
    if pq.windowed != 0 and item_first + rng[1] - rng[0] < pq.roots[k].qualified:
      sums = AreaPixelSum()
      sums.soft = soft
      sums.hard = hard
      sums.total = total
      sums.state = state
      pq.sums[k] = sums
    else:
      area_lib.write_sums(launch, worldid, adr, soft, hard, total, state)

  return area_reduce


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
        if sq.ordered != 0:
          sq.weight[i] = wp.vec3(0.0)
          if (sq.meta[i][0] & wp.static(SH_FLAG_SOFT << FLAG_SHIFT)) != 0:
            sq.soft_pen_param[i] = wp.vec4(0.0)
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


@wp.func(inline=True)
def _finish_linked_ray(
  # Out:
  sq: ShadowBatch,
  # In:
  i: int,
  vis: wp.vec3,
  t_blk: float,
  dst: int,
  flags: int,
):
  """Ends linked shadow ray `i` with visibility `vis` (blocker at `t_blk`, -1: none): scatters it
  as the shadow trace does, or (an ordered batch) leaves `weight` x `vis` in its `weight`."""
  weight = sq.weight[i]
  if (flags & wp.static(SH_FLAG_SOFT)) != 0:
    _scatter_soft_shadow_hit(sq, i, weight, vis, t_blk)
  contrib = wp.cw_mul(weight, vis)
  if sq.ordered != 0:
    sq.weight[i] = contrib
  elif wp.length_sq(contrib) > 0.0:
    _add_direct_radiance(sq, dst, contrib, flags)


@functools.cache
def make_linked_shadow_step() -> wp.Kernel:  # noqa: C901, PLR0915 (64-bit shadowLink closest-hit walk)
  """Steps active linked-shadow rays past unlinked occluders or scatters unoccluded radiance."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def linked_shadow_step(  # noqa: PLR0915 (64-bit shadowLink + NO_SHADOW + translucent pass-through)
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
    """Filters `cb.vis` hits against `bvh_lib.shadow_linked` and scatters surviving visibility (an
    ordered batch: each ending ray leaves its result in its `weight`, `_finish_linked_ray`)."""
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
          _finish_linked_ray(sq, i, st.vis[i], -1.0, dst, flags)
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
              _finish_linked_ray(sq, i, st.vis[i], -1.0, dst, flags)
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
                    _finish_linked_ray(sq, i, vis_next, -1.0, dst, flags)
                    st.active[i] = 0
                  else:
                    st.origin[i] = hit_p + d * eps
                    st.remaining[i] = rem
                  passed = True
            if not passed:
              _finish_linked_ray(sq, i, wp.vec3(0.0), t_hit, dst, flags)
              st.active[i] = 0
      i += step

  return linked_shadow_step
