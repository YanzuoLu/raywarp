"""Wavefront Stage 3 secondary kernels in independent Warp modules (`module="unique"`):
- `make_resolve_budget`: shadow-budget ratio blends and far-field visibility shares
- `make_shade_reflection`: glossy/clearcoat reflection shading with single-pass height/distance fog
- `make_shade_layer`: iterative translucent/refractive layer shading with lean/budgeted split
- `make_area_primary_emit`, `make_area_shade_emit`, `make_area_reduce`: soft area-shadow pass
  (`shadows.area_rays`) routed through the single fixed thin tracer; `make_area_items`: its
  selection, pairs and rays at one shading point (the transport's too).
"""

from __future__ import annotations

import functools
from typing import cast

import warp as wp

from raywarp._base.types import RayVisibility
from raywarp.core.kernels import ambient, first_hit, layer, reflections, surface
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import RUNTIME_LIGHTS
from raywarp.core.kernels.abi.output_layout import OUT_POSITION
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, instance_pose, offset_floor, ray_offset, ray_visible
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, skipped, vec3hs, vec3s
from raywarp.core.kernels.abi.tables import batched1d, emission_radiance, exposure_at
from raywarp.core.kernels.abi.toggles import out_half
from raywarp.core.kernels.generic import concrete, device_generic
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  BUDGET_MODE_CASTER,
  CL_FLAG_CAMERA,
  CL_FLAG_SHADOW,
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  LAYER_FLAG_WRITE_OBS,
  LAYER_KIND_SHIFT,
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
  BoundedShadowBatch,
  BudgetQueue,
  ClosestBatch,
  LayerQueue,
  ReflectQueue,
  ShadowBatch,
  WavefrontChunk,
  WavefrontGeo,
  _add_direct_radiance,
  _apply_jitter,
  _apply_lens_key,
  _apply_rolling_shutter,
  _first_window,
  _in_solid_rt,
  _optics_hit,
  _optics_row,
  _pack_wf,
  _push_closest_ray,
  _push_layer_ray,
  _push_reflect_ray,
  _push_shadow_ray,
  _push_shadow_ray_li_bounded,
  _scatter_soft_shadow_hit,
  _thin_shadow_origin_normal,
  _wf_blend_smooth,
  _wf_medium_priority,
  _wf_smooth_exit_normal,
  _wf_track_inside,
  decode_vis_hit,
  flags_kind,
  kind_flags,
  layer_kind_flags,
  layer_ray_kind,
  load_vis_raw,
  make_camera_dispatch,
  make_direct_shapers,
  make_fast_hit_direct_shaper,
  make_light_evaluators,
  make_shadow_emitters,
  sample_pixel,
  vis_gi,
  vis_t,
  warp_atomic_alloc,
  wf_atomic_add_vec3,
  wf_kernel_options,
  write_primary_surface_aovs,
)
from raywarp.core.post.grading import color
from raywarp.core.shade.environment.background import make_world_radiance
from raywarp.core.shade.environment.fog import fog_exposure, height_fog_amount
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import ltc, punctual, sources
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import graph, material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials, Lobes, Surface
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.shade.shadows import area as area_lib
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary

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


@wp.func
@device_generic
def resolve_budget_row[S](
  # In:
  bq: BudgetQueue,
  bi: int,
  # Out:
  sq: S,
):
  """Resolves budget row `bi` from `sq.budget_vis` into `sq.accum_hdr` (and `accum_direct` when
  its flags ask): a shadow budget's ratio blend or a far field's visible share (`sq`: a
  `ShadowBatch` or the transport's `BoundedShadowBatch`)."""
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
      resolve_budget_row(bq, bi, sq)
      bi += step

  return resolve_budget


@functools.cache
def _make_shade_reflection(*, fast: bool) -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3B reflection kernel factory)
  """Unified Stage 3B reflection shading kernel factory (`fast=True`: lean opaque no-fog PBR at
  128 regs; `fast=False`: full fog, translucency, light panels, SVGF reflection distance, node
  graphs: each live leaf shaded with its weight)."""
  f = WAVEFRONT_FAST_FEATURES if fast else WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f, surface_ext=not fast)
  begin_hit = None if fast else graph.make_begin_hit(f)
  leaf_surface = None if fast else graph.make_leaf_surface(f)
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

  @wp.func(inline=True)
  def reflected_radiance(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    rq: ReflectQueue,
    i: int,
    worldid: int,
    hit: Hit,
    origin: wp.vec3,
    direction: wp.vec3,
    spread: float,
    surf: Surface,
    n_hit: wp.vec3,
    weight: wp.vec3,
    unoccluded: wp.vec3,
    dst: int,
    aov_flags: int,
    # Out:
    sq: ShadowBatch,
  ) -> wp.vec3:
    """The radiance reflection item `i` sees at its hit on surface `surf`, its shadow rays emitted
    with `weight`."""
    q = origin + direction * hit.dist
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
    return radiance

  @wp.kernel(name=k_name, **wf_kernel_options(max_registers=max_regs))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_reflection(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    rq: ReflectQueue,
    cb: ClosestBatch,
    out: OutputArrays,
    stride: int,
    start_offset: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Shades glossy/clearcoat reflection hits and emits sun shadows into `sq` (grid-stride)."""
    n = wp.min(rq.count[0], rq.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    lane = graph.lane_of(wp.int64(i), mats.graph_scratch)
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
        if wp.static(fast):
          surf, n_hit = eval_surface(geo, mats, worldid, hit, q, direction, cone)
          radiance = reflected_radiance(
            geo,
            mats,
            lit,
            env,
            chunk,
            rq,
            i,
            worldid,
            hit,
            origin,
            direction,
            spread,
            surf,
            n_hit,
            weight,
            unoccluded,
            dst,
            aov_flags,
            sq,
          )
          contrib = wp.cw_mul(radiance, weight)
        else:
          if chunk.need_svgf != 0 and (aov_flags & wp.static(SH_FLAG_BASE_REFL)) != 0:
            chunk.svgf_refl_dist_slot[dst] = hit.dist
          # The hit's graph leaves, each with its weight; a reflection only reaches roots of one
          # live leaf (more trace their own continuation: `shader_graph.continuation_mode`).
          camid = int(-1)
          if graph.has_graph(mats.graph, graph.hit_material(geo, worldid, hit)):
            camid = sample_pixel(cams, out, chunk, worldid, dst).camid
          mat_id, nleaf, gctx = begin_hit(  # pyrefly: ignore[not-callable]
            geo,
            mats,
            cams,
            out,
            worldid,
            hit,
            q,
            direction,
            cone,
            camid,
            wp.static(graph.RAY_GLOSSY | graph.RAY_REFLECTION),
            lane,
          )
          contrib = wp.vec3(0.0)
          for ordinal in range(nleaf):
            _leaf, _base, w_leaf, surf, n_hit = leaf_surface(  # pyrefly: ignore[not-callable]
              geo, mats, worldid, hit, q, direction, cone, mat_id, ordinal, gctx, lane, mats.graph_scratch
            )
            if w_leaf > 0.0:
              leaf_weight = weight * w_leaf
              radiance = reflected_radiance(
                geo,
                mats,
                lit,
                env,
                chunk,
                rq,
                i,
                worldid,
                hit,
                origin,
                direction,
                spread,
                surf,
                n_hit,
                leaf_weight,
                unoccluded,
                dst,
                aov_flags,
                sq,
              )
              contrib += wp.cw_mul(radiance, leaf_weight)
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


@wp.struct
class LayerTerms:
  """The local terms of a surface layer a ray meets (`make_layer_terms`), before the layer's share
  (its `layer_scale`) weights them.

  Attributes:
    unlit: `surfaces.shading="unlit"`: only `unlit_rad` holds.
    unlit_rad: the unlit radiance (`surface.shade_unlit`).
    lobes: the shading lobes the direct lighting evaluates (`material.lobes_of`).
    view: the direction toward the ray's origin.
    nov: max(n . view, 1e-4).
    head: the headlight color (0 without one).
    emitted: the surface's emitted radiance (the coat's share under a coat).
    indirect_env: its ambient radiance (`surface.make_deferred_indirect`).
    base_w, base_dir, base_spread, base_unoccluded, base_weight: the base reflection ray (traced
      where base_w > 0), its cone spread, the environment it falls back to and its weight.
    coat_w, coat_dir, coat_normal, coat_spread, coat_unoccluded, coat_weight: the coat's, about
      the coat normal.
  """

  unlit: wp.bool
  unlit_rad: wp.vec3
  lobes: Lobes
  view: wp.vec3
  nov: wp.float32
  head: wp.vec3
  emitted: wp.vec3
  indirect_env: wp.vec3
  base_w: wp.float32
  base_dir: wp.vec3
  base_spread: wp.float32
  base_unoccluded: wp.vec3
  base_weight: wp.vec3
  coat_w: wp.float32
  coat_dir: wp.vec3
  coat_normal: wp.vec3
  coat_spread: wp.float32
  coat_unoccluded: wp.vec3
  coat_weight: wp.vec3


@functools.cache
def make_layer_terms():
  """layer_terms(geo, mats, lit, env, worldid, surf, normal, point, direction, cone, spread,
  headlight_dir, pixel_seed, stream) -> `LayerTerms` of a layer of surface `surf` (shading normal
  `normal`) hit at `point` by a ray along `direction` of cone width `cone` and spread `spread`:
  the wavefront layers' local shading (`WAVEFRONT_FEATURES`), the surface evaluated and the layer's
  share computed by the caller. The direct lighting of `lobes` is the caller's (it emits shadow
  rays where its queue goes)."""
  f = WAVEFRONT_FEATURES
  shading_lobes = material.lobes_of(f)
  deferred_indirect = surface.make_deferred_indirect(f, traced=True)
  relative_emission = material.make_relative_emission(f)

  @wp.func
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def layer_terms(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    worldid: int,
    surf: material.Surface,
    normal: wp.vec3,
    point: wp.vec3,
    direction: wp.vec3,
    cone: float,
    spread: float,
    headlight_dir: wp.vec3,
    pixel_seed: int,
    stream: int,
  ) -> LayerTerms:
    """The local terms of a layer (see `make_layer_terms`)."""
    p = env.params
    terms = LayerTerms()
    terms.unlit = (geo.rt.flags & wp.static(toggles.UNLIT)) != 0
    if terms.unlit:
      terms.unlit_rad = surface.shade_unlit(
        geo, lit, env, p, worldid, mats, surf, point, normal, -direction, cone, spread, headlight_dir, pixel_seed, stream
      )
      return terms
    terms.view = -direction
    terms.nov = wp.max(wp.dot(normal, terms.view), 1.0e-4)
    terms.lobes = shading_lobes(env.dfg_lut, surf, terms.nov)
    world_exp = exposure_at(env.exposure, worldid)
    emissive_val = surf.emissive
    if (terms.lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
      emissive_val = surface.coat_emission(terms.lobes, emissive_val)
    terms.emitted = emission_radiance(emissive_val, world_exp, relative_emission(p.relative_emission, surf))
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
    ) = deferred_indirect(
      env, p, worldid, terms.lobes, surf, point, normal, terms.view, terms.nov, spread, pixel_seed, stream + 1
    )
    terms.indirect_env = indirect_env
    terms.base_w = base_w
    terms.base_dir = base_dir
    terms.base_spread = base_spread
    terms.base_unoccluded = base_unoccluded
    terms.base_weight = base_weight
    terms.coat_w = coat_w
    terms.coat_dir = coat_dir
    terms.coat_normal = coat_normal
    terms.coat_spread = coat_spread
    terms.coat_unoccluded = coat_unoccluded
    terms.coat_weight = coat_weight
    if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
      terms.head = p.headlight_color * (p.headlight_intensity / world_exp)
    return terms

  return layer_terms


def _build_shade_layer() -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3C unified factory)
  """Builds the unified Stage 3C translucent layer shading kernel (grid-stride, handling both
  non-budgeted and top-K budgeted shadows via runtime `geo.rt.budget > 0`). A hit on a node graph
  shades as `shade_primary` shades it: one live leaf weighted, several (opaque) one per
  `WavefrontChunk.leaf_pass`."""
  f = WAVEFRONT_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  leaf_aovs = graph.make_leaf_aovs(f)
  layer_terms = make_layer_terms()
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  cover_fn = layer.make_coverage(f, fold=True)
  bg_fn = make_world_radiance(f)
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
    """Shades translucent layers behind the first surface (grid-stride; pass `chunk.leaf_pass` > 0
    only the hits with more live graph leaves than that)."""
    n = wp.min(lq_in.count[0], lq_in.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    lane = graph.lane_of(wp.int64(i), mats.graph_scratch)
    later = chunk.leaf_pass > 0
    while i < n:
      wf = lq_in.world_flags[i]
      worldid = wf & wp.static(WORLD_MASK)
      in_flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
      write_obs = (in_flags & wp.static(LAYER_FLAG_WRITE_OBS)) != 0
      kind = flags_kind(in_flags, wp.static(LAYER_KIND_SHIFT))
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
          if later:
            pass
          elif (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(light_rad, tint) * throughput)
          else:
            wf_atomic_add_vec3(sq.accum_hdr, dst, light_rad * throughput)
          done = True

      if later and not done and hit.instance_id == -1:
        done = True
      if not done and hit.instance_id == -1:
        handled_solid = False
        if remaining == 0.0 and inside >= 0 and (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
          if _in_solid_rt(geo, mats.instance_optics, worldid, inside):
            _fill, ahead, _probes, _sky = diffuse_ambient(env, worldid, origin, direction, direction, 1.0)
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(ahead, tint) * throughput)
            handled_solid = True
        if not handled_solid:
          ray = layer_ray_kind(in_flags) if env.world_ray_maps.shape[0] > 0 else wp.static(graph.RAY_CAMERA)
          bg = bg_fn(env, p, worldid, direction, spread, ray)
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
        out_flags = in_flags & wp.static(LAYER_FLAG_WRITE_OBS)
        skip = False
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
          # The hit's graph leaves (`shade_primary`), Camera and Window of its sample's camera.
          lpix = camera.Pixel()
          lpix.camid = -1
          if write_obs or graph.has_graph(mats.graph, graph.hit_material(geo, worldid, hit)):
            lpix = sample_pixel(cams, out, chunk, worldid, dst)
          mat_id, nleaf, gctx = begin_hit(
            geo, mats, cams, out, worldid, hit, point, direction, cone, lpix.camid, layer_ray_kind(in_flags), lane
          )
          nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
          multi = nlive > 1
          if multi:
            ordinal = graph.live_leaf(mats.graph, mat_id, chunk.leaf_pass, lane, mats.graph_scratch)
          skip = later and (not multi or ordinal < 0)
          _leaf, _base, w_leaf, surf, normal = leaf_surface(
            geo, mats, worldid, hit, point, direction, cone, mat_id, wp.max(ordinal, 0), gctx, lane, mats.graph_scratch
          )
          if ordinal < 0:
            w_leaf = 0.0
          cover = cover_fn(geo, env, surf, normal, direction, opt_hit)
          if write_obs and (cover.specular_only or cover.opacity > wp.static(AOV_TRANSPARENT_EPS)):
            if lpix.camid != -1 and not later:
              obs_org, obs_dir, _obs_max, obs_axis = eval_primary_ray(cams, chunk.cam_model, lpix, 1, 0, 0)
              obs_hit = hit
              obs_hit.dist = travelled + hit.dist
              obs_adr = camera.buffer_index(lpix)
              primary.write_geometry(out, worldid, lpix, obs_hit, obs_axis)
              write_hit(geo, out, worldid, obs_adr, obs_hit, obs_org, obs_dir)
              if multi:
                bc, nm, ro, me, em = leaf_aovs(
                  geo,
                  mats,
                  worldid,
                  hit,
                  point,
                  direction,
                  cone,
                  mat_id,
                  nleaf,
                  gctx,
                  lane,
                  exposure_at(env.exposure, worldid),
                  p.relative_emission,
                  env.dfg_lut,
                  False,
                )
                merged = surf
                merged.perceptual_roughness = ro
                merged.metallic = me
                write_primary_surface_aovs(out, worldid, obs_adr, bc, nm, merged, em)
              else:
                rel_obs = relative_emission(p.relative_emission, surf)
                em_obs = emission_radiance(surf.emissive, exposure_at(env.exposure, worldid), rel_obs)
                write_primary_surface_aovs(out, worldid, obs_adr, cover.base_color, normal, surf, em_obs)
            write_obs = False
            out_flags = 0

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
          layer_scale = layer_scale * w_leaf
          next_t = next_t * w_leaf

          if wp.length_sq(layer_scale) > 0.0 and not skip:
            terms = layer_terms(
              geo, mats, lit, env, worldid, surf, normal, point, direction, cone, spread, headlight_dir, pixel_seed, stream
            )
            if terms.unlit:
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(terms.unlit_rad, layer_scale))
            else:
              if geo.rt.budget > 0:
                direct_imm = shade_direct_budgeted(
                  geo,
                  lit,
                  sq,
                  bq,
                  shadow_light_idx,
                  worldid,
                  terms.lobes,
                  point,
                  normal,
                  surf.origin,
                  terms.view,
                  terms.nov,
                  pixel_seed,
                  stream,
                  headlight_dir,
                  terms.head,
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
                  terms.lobes,
                  point,
                  normal,
                  surf.origin,
                  terms.view,
                  terms.nov,
                  pixel_seed,
                  stream,
                  headlight_dir,
                  terms.head,
                  layer_scale,
                  dst,
                  0,
                  0,
                )
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(terms.emitted + terms.indirect_env + direct_imm, layer_scale))
              if terms.base_w > 0.0:
                w_base = wp.cw_mul(terms.base_weight, layer_scale)
                if wp.length_sq(w_base) > 0.0:
                  _push_reflect_ray(
                    rq,
                    refl_cb,
                    surf.origin,
                    terms.base_dir,
                    w_base,
                    terms.base_unoccluded,
                    cone,
                    terms.base_spread,
                    worldid,
                    0,
                    dst,
                    normal,
                    headlight_dir,
                    pixel_seed,
                    stream + 1,
                  )
              if terms.coat_w > 0.0:
                w_coat = wp.cw_mul(terms.coat_weight, layer_scale)
                if wp.length_sq(w_coat) > 0.0:
                  _push_reflect_ray(
                    rq,
                    refl_cb,
                    surf.origin,
                    terms.coat_dir,
                    w_coat,
                    terms.coat_unoccluded,
                    cone,
                    terms.coat_spread,
                    worldid,
                    0,
                    dst,
                    terms.coat_normal,
                    headlight_dir,
                    pixel_seed,
                    stream + 2,
                  )

        if not later and not layer.throughput_below_min(next_t, next_tint):
          next_kind = layer.continuation_kind(kind, cover, direction, next_dir, opt_hit.normal)
          next_flags = (
            out_flags
            | layer_kind_flags(in_flags, cover.specular_only, next_kind, cover.roughness)
            | kind_flags(next_kind, wp.static(LAYER_KIND_SHIFT))
          )
          if is_last_iter != 0:
            ray = layer_ray_kind(next_flags) if env.world_ray_maps.shape[0] > 0 else wp.static(graph.RAY_CAMERA)
            bg_fb = bg_fn(env, p, worldid, next_dir, next_spread, ray)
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
    pix = _apply_lens_key(pix, chunk.seed)
    if cams.ray_direction.shape[0] > 0 and cams.ray_res[pixel[0]][0] > 0:
      ray_origin, direction, max_dist, _axis = primary.bundle_primary_ray(cams, pix, 1, 0, 0)
      spread, width = primary.bundle_cone(cams, pix)
    else:
      ray_origin, direction, max_dist, _axis = pinhole_ray(cams, pix, 1, 0, 0)
      spread, width = pinhole_cone(cams, pix, 1, 0, 0)
    seen_dist = wp.dot(pos - ray_origin, direction)
    if seen_dist <= 0.0 or max_dist <= 0.0:
      area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
      return
    idx = warp_atomic_alloc(pq.count)
    if idx < pq.capacity and idx < cb.capacity:
      # The pixel's camera ray again: it passes the instances unseen by the camera.
      _push_closest_ray(
        cb,
        idx,
        ray_origin,
        direction,
        wp.min(seen_dist * wp.static(area_lib._REACH), max_dist),
        _pack_wf(worldid, wp.static(CL_FLAG_CAMERA)),
        -1,
      )
      pq.world_adr[idx] = wp.vec2i(worldid, adr)
      pq.pixel_info[idx] = pixel
      pq.origin[idx] = ray_origin
      pq.direction[idx] = direction
      pq.cone[idx] = wp.vec2(width, spread)

  return area_primary_emit


@wp.func(inline=True)
def _push_area_ray(
  # Out:
  sq: ShadowBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  _li: int,
):
  """An area ray of the pass' batch (its records in turn; no light row)."""
  _push_shadow_ray(sq, origin, direction, max_dist, weight, worldid, flags, dst_slot)


@wp.func(inline=True)
def _push_area_ray_bounded(
  # Out:
  sq: BoundedShadowBatch,
  # In:
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: float,
  weight: wp.vec3,
  worldid: int,
  flags: int,
  dst_slot: int,
  li: int,
):
  """An area ray into the lane's window, with its light row (the transport's)."""
  _push_shadow_ray_li_bounded(sq, sq.count, origin, direction, max_dist, weight, worldid, flags, dst_slot, li)


@wp.func(inline=True)
def _every_side(
  # In:
  _sq: ShadowBatch,
) -> bool:
  """A pass' batch takes every write."""
  return True


@functools.cache
def make_area_items(bounded: bool):  # noqa: C901, PLR0915 (the selection, pairs and rays of one shading point)
  """area_items(geo, lit, sq, count, c_fade, v_weight, base, capacity, rows, rays, casters, worldid,
  pixel, key, stream, lobes, point, normal, view, nov, origin, scale) -> (first item, end): the
  area lights the soft area shadows soften at one shading point (`area.py`: its cell's lights the
  render traces, within `casters` of the strongest and at least 1 / `casters` of their radiance,
  faded in), each an item: `c_fade` its unshadowed radiance times its fade and `scale`,
  `v_weight` the cosine sum of its `rays` area rays, its soft visibility in accumulator row
  `rows` + 2 item and its hard one (the render's own rays: `key`, `stream`) in the next row. The
  items are [base, capacity) (`base` < 0: allocated from `count`); (-1, -1) for none. Writes
  `sq`, a `ShadowBatch`, or with `bounded` the lane's windows of a `BoundedShadowBatch` (its
  items and rows set in its first window only, the transport's)."""
  Sink = BoundedShadowBatch if bounded else ShadowBatch
  push = _push_area_ray_bounded if bounded else _push_area_ray
  side = _first_window if bounded else _every_side
  light_shadows = make_shadow_emitters(bounded).light_shadows
  area_eval, cam_source, _hit_src, _head = make_light_evaluators()
  ctx_fn, unshadowed_fn = area_eval.context, area_eval.unshadowed
  cam_begin = cam_source.begin_for or cam_source.begin
  cam_light_of = cam_source.light_of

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

  @wp.func
  @device_generic
  def area_items(  # noqa: C901, PLR0915
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # Out:
    sq: Sink,
    count: wp.array1d[wp.int32],
    c_fade: wp.array1d[wp.vec3],
    v_weight: wp.array1d[wp.float32],
    # In:
    base: int,
    capacity: int,
    rows: int,
    rays: int,
    casters: int,
    worldid: int,
    pixel: wp.vec3i,
    key: int,
    stream: int,
    lobes: material.Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    origin: wp.vec3,
    scale: wp.vec3,
  ) -> wp.vec2i:
    """The items of one shading point (see `make_area_items`)."""
    ctx = ctx_fn(lit, lobes, normal, view, nov)
    slots, first_li, last_li, _rest = _area_cam_begin(geo, lit, worldid, point, normal, lobes.instance_id)
    own = side(sq)
    # Unified 3-phase pass (0: survey thresholds, 1: count qualifying lights, 2: emit items and
    # shadow rays) sharing a single `unshadowed_fn` call site to avoid triplicating LTC+BRDF code.
    lum = float(0.0)
    budget = wp.min(casters, wp.static(area_lib.MAX_CASTERS))
    strongest = area_lib._Strongest()
    ncaster = int(0)
    least = float(0.0)
    traced_from = float(0.0)
    n_qual = int(0)
    item_base = int(0)
    item_end = int(0)
    cur = int(0)
    first = area_lib.sample_index(pixel, rays)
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
            for s_i in range(rays):
              to_t = area_lib.light_point(al, rect, sh_org, area_lights.pattern_point(pat, first + s_i)) - sh_org
              d = wp.length(to_t)
              if d > 0.0:
                cos = wp.dot(to_t / d, sh_n)
                if cos > 0.0:
                  wsum += cos
            soft_row = rows + 2 * cur
            if own:
              c_fade[cur] = wp.cw_mul(c, scale * fade)
              v_weight[cur] = wsum
              sq.accum_hdr[soft_row] = wp.vec3(0.0)
              sq.accum_hdr[soft_row + 1] = wp.vec3(0.0)
            inv_w = 1.0 / wp.max(wsum, 1.0e-20)
            if wsum > 0.0:
              if shadowed:
                for s_i in range(rays):
                  to_t = area_lib.light_point(al, rect, sh_org, area_lights.pattern_point(pat, first + s_i)) - sh_org
                  d = wp.length(to_t)
                  if d > 0.0:
                    ray_d = to_t / d
                    cos = wp.dot(ray_d, sh_n)
                    if cos > 0.0:
                      push(
                        sq,
                        sh_org,
                        ray_d,
                        d * wp.static(area_lights.SHADOW_END),
                        wp.vec3(cos * inv_w),
                        worldid,
                        sh_flags,
                        soft_row,
                        li,
                      )
              elif own:
                sq.accum_hdr[soft_row] = wp.vec3(1.0)
            else:
              to_fb = area_lights.horizon_fallback_point(al, sh_n) - sh_org
              d_fb = wp.length(to_fb)
              if shadowed and d_fb > 0.0 and wp.dot(to_fb, sh_n) > 0.0:
                if own:
                  v_weight[cur] = 1.0
                push(
                  sq,
                  sh_org,
                  to_fb / d_fb,
                  d_fb * wp.static(area_lights.SHADOW_END),
                  wp.vec3(1.0),
                  worldid,
                  sh_flags,
                  soft_row,
                  li,
                )
              elif not shadowed and own:
                v_weight[cur] = 1.0
                sq.accum_hdr[soft_row] = wp.vec3(1.0)
            if shadowed:
              light_shadows(
                geo, lit, sq, worldid, light, li, point, sh_n, sh_org, key, stream, wp.vec3(1.0), soft_row + 1, 0
              )
            elif own:
              sq.accum_hdr[soft_row + 1] = wp.vec3(1.0)
            cur += 1
      if phase == 0:
        if lum <= 0.0:
          return wp.vec2i(-1, -1)
        least = wp.where(casters > 0, lum / float(wp.max(casters, 1)), 0.0)
        traced_from = wp.where(budget > 0 and ncaster > budget, strongest[wp.max(budget - 1, 0)], 0.0)
      elif phase == 1:
        if n_qual == 0:
          return wp.vec2i(-1, -1)
        item_base = base
        if base < 0:
          item_base = wp.atomic_add(count, 0, n_qual)
        item_end = wp.min(item_base + n_qual, capacity)
        cur = item_base
      phase += 1
    return wp.vec2i(item_base, item_end)

  return area_items


@functools.cache
def make_area_shade_emit() -> wp.Kernel:
  """Shades re-traced area-shadow hits and emits batched soft + hard shadow rays into `sq`: a hit
  on a node graph one live leaf, weighted, per `leaf_pass` (`area_reduce` adds the later ones)."""
  f = WAVEFRONT_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  shading_lobes = material.lobes_of(f)
  area_items = make_area_items(False)

  @wp.func
  def _area_eval_surface(
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    ordinal: int,
    gctx: graph.ShadingPoint,
    lane: int,
  ) -> tuple[float, material.Surface, wp.vec3]:
    _leaf, _base, w, surf, normal = leaf_surface(
      geo, mats, worldid, hit, point, direction, footprint, mat_id, ordinal, gctx, lane, mats.graph_scratch
    )
    return w, surf, normal

  @wp.kernel(**wf_kernel_options(max_registers=96))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def area_shade_emit(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    cb: ClosestBatch,
    out: OutputArrays,
    leaf_pass: int,
    # Out:
    launch: area_lib.AreaLaunch,
    pq: AreaPixelQueue,
    iq: AreaItemQueue,
    sq: ShadowBatch,
  ):
    """Shades one re-traced pixel and pushes soft + hard shadow rays for qualifying area lights
    (one launch over at most a node graph's scratch lanes: the thread's lane)."""
    k = wp.tid()
    n = wp.min(pq.count[0], pq.capacity)
    if k >= n:
      return
    later = leaf_pass > 0
    wa = pq.world_adr[k]
    worldid = wa[0]
    adr = wa[1]
    ray_origin = pq.origin[k]
    direction = pq.direction[k]
    hit = decode_vis_hit(geo, mats, cb.vis, worldid, k, ray_origin, direction)
    if hit.instance_id == -1:
      pq.item_range[k] = wp.vec2i(0, 0)
      if not later:
        area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
      return

    cs = pq.cone[k]
    footprint = cs[0] + cs[1] * hit.dist
    point = ray_origin + direction * hit.dist
    lane = graph.lane_of(wp.int64(k), mats.graph_scratch)
    mat_id, _nleaf, gctx = begin_hit(
      geo, mats, cams, out, worldid, hit, point, direction, footprint, pq.pixel_info[k][0], wp.static(graph.RAY_CAMERA), lane
    )
    nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    if nlive > 1:
      ordinal = graph.live_leaf(mats.graph, mat_id, leaf_pass, lane, mats.graph_scratch)
    if later and (nlive <= 1 or ordinal < 0):
      pq.item_range[k] = wp.vec2i(0, 0)
      return
    w_leaf, surf, normal = _area_eval_surface(
      geo, mats, worldid, hit, point, direction, footprint, mat_id, wp.max(ordinal, 0), gctx, lane
    )
    if ordinal < 0:
      w_leaf = 0.0
    view = -direction
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    pixel = pq.pixel_info[k]
    key = area_lib.render_seed(cams, launch, worldid, pixel)
    rng = area_items(
      geo,
      lit,
      sq,
      iq.count,
      iq.c_fade,
      iq.v_weight,
      -1,
      iq.capacity,
      0,
      launch.rays,
      launch.casters,
      worldid,
      pixel,
      key,
      wp.static(area_lib._STREAM),
      lobes,
      point,
      normal,
      view,
      nov,
      surf.origin,
      wp.vec3(w_leaf),
    )
    if rng[0] < 0:
      pq.item_range[k] = wp.vec2i(0, 0)
      if not later:
        area_lib.write_sums(launch, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), wp.vec3(0.0), wp.static(area_lib.NONE))
      return
    pq.item_range[k] = rng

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
    add: int,
    # Out:
    launch: area_lib.AreaLaunch,
  ):
    """Combines per-light soft/hard visibility items back into pixel `(worldid, adr)`, added to its
    sums where `add` (a later leaf pass, `area_shade_emit`)."""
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
    if add != 0:
      soft = area_lib.unsqrt(launch.soft[worldid, adr])
      hard = area_lib.unsqrt(launch.hard[worldid, adr])
      total = area_lib.unsqrt(launch.unshadowed[worldid, adr])
      state = int(launch.state[worldid, adr])
    for cur in range(rng[0], rng[1]):
      c_fade = iq.c_fade[cur]
      wsum = iq.v_weight[cur]
      v_rgb = sq.accum_hdr[2 * cur]
      lit_soft, lit_hard = area_lib.item_terms(c_fade, wsum, v_rgb, sq.accum_hdr[2 * cur + 1])
      soft += lit_soft
      hard += lit_hard
      total += c_fade
      state = area_lib.state_of(state, wsum, v_rgb)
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
        _push_closest_ray(cb, i, org, d, max_d, _pack_wf(worldid, wp.static(CL_FLAG_UNCULLED | CL_FLAG_SHADOW)), -1)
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
        flags = wp.static(CL_FLAG_UNCULLED | CL_FLAG_SHADOW)
        _push_closest_ray(cb, i, st.origin[i], st.direction[i], st.remaining[i], _pack_wf(worldid, flags), -1)
      else:
        cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      i += step

  return linked_shadow_emit


@functools.cache
def make_linked_shadow_step() -> wp.Kernel:  # noqa: C901, PLR0915 (64-bit shadowLink closest-hit walk)
  """Steps active linked-shadow rays past unlinked occluders or scatters unoccluded radiance."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def linked_shadow_step(  # noqa: C901, PLR0915 (64-bit shadowLink + shadow ray visibility + translucent pass-through)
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
            if not ray_visible(geo, worldid, gi, wp.static(int(RayVisibility.SHADOW))):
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
