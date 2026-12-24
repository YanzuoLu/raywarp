"""Wavefront Stage 2 primary shading kernels in independent Warp modules (`module="unique"`):
- `make_shade_primary_fast`: lean static `Materials` kernel for standard opaque PBR scenes
  (no clearcoat/fuzz/aniso/glass/layers/budget/area/IES/culling/flex/visible-lights/unlit)
- `make_shade_primary`: unified full Stage 2 shading kernel (runtime `geo.rt.budget > 0` branch
  handles both budgeted and non-budgeted shadow lighting without compiling a duplicate module).

All kernels compile with `fast_math=True`, `max_unroll=MAX_UNROLL`, and zero `inline=False` ABI
stack spills (`shade_primary_fast` capped at 128 registers; full primary uncapped to avoid
local-memory stack spills).
"""

from __future__ import annotations

import functools

import warp as wp

from raywarp._base.types import LayerFlag, RayVisibility
from raywarp.core.kernels import first_hit, layer, surface
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_ALPHA,
  OUT_ANY_COLOR,
  OUT_DEPTH,
  OUT_DIRECT,
  OUT_EMISSION,
  OUT_GEOMETRIC,
  OUT_INDIRECT,
  OUT_MATERIAL,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_ROUGHNESS,
  OUT_SEG,
  OUT_SEMANTIC,
  OUT_SHADOW,
  OUT_UV,
  put1,
  put3,
)
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, no_hit, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, u32s
from raywarp.core.kernels.abi.tables import emission_radiance, exposure_at, material_id, table_row
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  LAYER_FLAG_WRITE_OBS,
  LAYER_KIND_SHIFT,
  SH_FLAG_BASE_REFL,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_SHADOW_AOV,
  THIN_CENTRED_FIRST,
  WAVEFRONT_FAST_FEATURES,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  BudgetQueue,
  ClosestBatch,
  LayerQueue,
  ReflectQueue,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
  _apply_jitter,
  _apply_lens_key,
  _apply_rolling_shutter,
  _clear_direct_shadow_slot,
  _emit_light_shadows_linked,
  _optics_hit,
  _push_layer_ray,
  _push_reflect_ray,
  _wf_blend_smooth,
  _wf_layer_count,
  _wf_medium_priority,
  _wf_track_inside,
  decode_vis_hit,
  decode_vis_hit_raw,
  fast_div,
  kind_flags,
  layer_kind_flags,
  load_vis_raw,
  make_camera_dispatch,
  make_direct_shapers,
  make_fast_direct_shaper,
  store_vis_t,
  vis_gi,
  wf_kernel_options,
  write_primary_surface_aovs,
)
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import ies as ies_lib
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import graph, material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials, Materials, Surface, SurfaceExt
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary, seeds

wp.set_module_options(dict(WF_MODULE_OPTIONS))


_write_primary_surface_aovs = write_primary_surface_aovs


@wp.func(inline=True)
def _clear_primary_surface_aovs(
  # Out:
  out: OutputArrays,
  # In:
  worldid: int,
  adr: int,
  emitted: wp.vec3,
):
  """Clears primary surface AOVs on sky/miss or visible-light pixels (writing `emitted` to
  `emission`)."""
  bits, half = out.bits, out.half
  zero3 = wp.vec3(0.0)
  if out_on(bits, wp.static(OUT_ALBEDO)):
    put3(out, out_half(half, wp.static(OUT_ALBEDO)), out.table.albedo, out.table.albedo16, worldid, adr, zero3)
  if out_on(bits, wp.static(first_hit.OUT_NORMAL)):
    put3(out, out_half(half, wp.static(first_hit.OUT_NORMAL)), out.table.normal, out.table.normal16, worldid, adr, zero3)
  if out_on(bits, wp.static(OUT_ROUGHNESS)):
    put1(out, out_half(half, wp.static(OUT_ROUGHNESS)), out.table.roughness, out.table.roughness16, worldid, adr, 0.0)
  if out_on(bits, wp.static(OUT_METALLIC)):
    put1(out, out_half(half, wp.static(OUT_METALLIC)), out.table.metallic, out.table.metallic16, worldid, adr, 0.0)
  if out_on(bits, wp.static(OUT_EMISSION)):
    put3(
      out, out_half(half, wp.static(OUT_EMISSION)), out.table.emission, out.table.emission16, worldid, adr, emitted
    )


@wp.func
def _emit_shadow_aov(
  # Model:
  geo: WavefrontGeo,
  lit: Lights,
  # Out:
  sq: ShadowBatch,
  shadow_light_idx: wp.array1d[wp.int32],
  # In:
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
  origin: wp.vec3,
  seed: int,
  pix_idx: int,
):
  """Computes or queues visibility for the `OUT_SHADOW` AOV matching `first_hit.make_shadow`."""
  light = punctual.fetch(lit, worldid, li)
  if not light.active:
    sq.shadow_aov[pix_idx] = 0.0
    return
  is_area = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0 and light.shape != wp.static(area_lights.SHAPE_NONE)
  if is_area:
    al = area_lights.area_of(light)
    win = area_lights._emitter_range_window(al, point)
    if win <= 0.0 or wp.length_sq(al.radiance) == 0.0 or not area_lights.above_horizon(al, point, normal):
      sq.shadow_aov[pix_idx] = 0.0
      return
    if (lit.bits & wp.static(toggles.CLASS_IES)) != 0 and light.ies != 0:
      to_c = al.center - point
      d_c = wp.length(to_c)
      if d_c > 1.0e-6 and ies_lib.factor(lit.ies, light, to_c / d_c) <= 0.0:
        sq.shadow_aov[pix_idx] = 0.0
        return
  else:
    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    l, _dist, scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
    if (lit.bits & wp.static(toggles.CLASS_IES)) != 0:
      scale = scale * ies_lib.factor(lit.ies, light, l)
    if wp.dot(normal, l) <= 0.0 or wp.length_sq(scale) == 0.0:
      sq.shadow_aov[pix_idx] = 0.0
      return
  shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
  if not (light.cast_shadow and shadowed):
    sq.shadow_aov[pix_idx] = 1.0
    return
  sq.shadow_aov[pix_idx] = 0.0
  _emit_light_shadows_linked(
    geo,
    lit,
    sq,
    shadow_light_idx,
    worldid,
    light,
    li,
    point,
    normal,
    origin,
    seed,
    0,
    wp.vec3(1.0),
    pix_idx,
    wp.static(SH_FLAG_SHADOW_AOV),
  )


@wp.func(inline=True)
def _encode_sss_weight(w: float) -> wp.uint8:
  """Encodes SSS weight in `[0, 1]` into 1 byte (exact 0 for <= 0; [1, 255] for > 0)."""
  if w <= 0.0:
    return wp.uint8(0)
  q = int(wp.clamp(w, 0.0, 1.0) * 255.0 + 0.5)
  return wp.uint8(wp.min(wp.max(q, 1), 255))


@wp.func(inline=True)
def _material_sss_weight(
  surface_ext: wp.array2d[SurfaceExt],
  mat_sss_weight: wp.array1d[float],
  worldid: int,
  mat: int,
) -> float:
  """SSS weight of material row `mat` (0 for none, < 0 or thin-walled)."""
  if mat < 0:
    return 0.0
  w = float(0.0)
  if mat < mat_sss_weight.shape[0]:
    w = mat_sss_weight[mat]
  if surface_ext.shape[0] > 0 and mat < surface_ext.shape[1]:
    ext = surface_ext[table_row(worldid, surface_ext.shape[0]), mat]
    if (ext.flags & wp.static(int(LayerFlag.THIN_WALLED))) != 0:
      return 0.0
    if ext.subsurface_weight > 0.0:
      w = ext.subsurface_weight
  return w


@wp.func(inline=True)
def _hit_sss_mask(
  geo: WavefrontGeo,
  surface_ext: wp.array2d[SurfaceExt],
  mat_sss_weight: wp.array1d[float],
  worldid: int,
  hit: Hit,
) -> wp.uint8:
  """Encoded per-material SSS mask byte for `hit` (0 on miss or non-SSS material)."""
  gi = hit.instance_id
  mat = int(-1)
  if gi >= 0:
    mat = material_id(geo.instance_material, geo.material_base_color.shape[1], worldid, gi)
  elif gi == wp.static(FLEX_HIT):
    mat = geo.flex_part[hit.mesh_id].material
  return _encode_sss_weight(_material_sss_weight(surface_ext, mat_sss_weight, worldid, mat))


@wp.func
def _leaves_sss_mask(
  mats: LayeredMaterials,
  mat_sss_weight: wp.array1d[float],
  worldid: int,
  mat_id: int,
  lane: int,
) -> wp.uint8:
  """Encoded SSS mask byte of a hit on graph material `mat_id` (`graph.begin_hit` having run in
  `lane`): its live leaves' base material weights, averaged by leaf weight."""
  total = float(0.0)
  weighted = float(0.0)
  for ordinal in range(graph.leaf_count(mats.graph, mat_id)):
    _leaf, base, w = graph.graph_leaf(mats.graph, mat_id, ordinal, lane, mats.graph_scratch)
    if w > 0.0:
      total += w
      weighted += w * _material_sss_weight(mats.surface_ext, mat_sss_weight, worldid, base)
  return _encode_sss_weight(wp.where(total > 0.0, weighted / total, 0.0))


@wp.func(inline=True)
def _surface_sss_mask(
  geo: WavefrontGeo,
  mats: LayeredMaterials,
  mat_sss_weight: wp.array1d[float],
  worldid: int,
  hit: Hit,
  mat_id: int,
  lane: int,
) -> wp.uint8:
  """Encoded SSS mask byte of a shaded hit on root material `mat_id` (`graph.begin_hit`): its
  leaves' (`_leaves_sss_mask`) with a graph, else its material's (`_hit_sss_mask`)."""
  if graph.has_graph(mats.graph, mat_id):
    return _leaves_sss_mask(mats, mat_sss_weight, worldid, mat_id, lane)
  return _hit_sss_mask(geo, mats.surface_ext, mat_sss_weight, worldid, hit)


@wp.func(inline=True)
def _store_or_add(
  # Out:
  arr: wp.array1d[wp.vec3],
  # In:
  i: int,
  value: wp.vec3,
  add: bool,
):
  """`arr[i] = value`, or `+= value` where `add` (a later leaf pass of the same sample)."""
  if add:
    arr[i] = arr[i] + value
  else:
    arr[i] = value


@wp.func(inline=True)
def _minimal_inst_hit(gi: int) -> Hit:
  """Minimal `Hit` carrying only instance/flex identity for fast opacity checks."""
  h = no_hit(0.0)
  if gi >= wp.static(rt_trace.FLEX_INSTANCE):
    h.instance_id = wp.static(FLEX_HIT)
    h.mesh_id = gi - wp.static(rt_trace.FLEX_INSTANCE)
  else:
    h.instance_id = gi
  return h


@functools.cache
def make_shade_primary_fast() -> wp.Kernel:  # noqa: C901, PLR0915 (lean Stage 2 fast kernel factory)
  """Lean Stage 2 Wavefront primary shading kernel for standard opaque PBR + 1-lobe clearcoat
  scenes (`Materials`, zero OpenPBR coat_layer/fuzz/aniso/glass/layers/budget/area/IES/culling/
  flex/visible-lights/unlit/surface_ext code; 0-idiv 4D launch; 1-elem device table pointers)."""
  f = WAVEFRONT_FAST_FEATURES
  eval_surface = make_eval_surface(f, surface_ext=False)
  shading_lobes = material.lobes_of(f)
  deferred_indirect = surface.make_deferred_indirect(f, traced=True)
  bg_fn = make_background(f)
  relative_emission = material.make_relative_emission(f)
  write_hit = first_hit.make_write_hit(f)
  display_fn = make_display(graded=False)
  eval_primary_ray, eval_pixel_cone = make_camera_dispatch()
  shade_direct_fast = make_fast_direct_shaper()

  @wp.kernel(**wf_kernel_options(max_registers=128))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_primary_fast(  # noqa: C901, PLR0915
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    seed: wp.array1d[wp.int32],
    chunk: WavefrontChunk,
    vis: VisBuffer,
    mat_sss_weight: wp.array1d[float],
    start_offset: int,
    # Out:
    out: OutputArrays,
    sq: ShadowBatch,
    rq: ReflectQueue,
    refl_cb: ClosestBatch,
    sss_mask: wp.array2d[wp.uint8],
  ):
    """Shades one primary sample slot `i = start_offset + wp.tid()` (0-idiv `mul.hi.u32`)."""
    i = start_offset + wp.tid()
    n_aa = chunk.spp
    spp2 = n_aa * n_aa
    if n_aa == 1:
      pix_idx = i
      sub = 0
      sy = 0
      sx = 0
    else:
      pix_idx = fast_div(i, spp2, chunk.spp2_mul, chunk.spp2_shift)
      sub = i - pix_idx * spp2
      sy = fast_div(sub, n_aa, chunk.spp_mul, chunk.spp_shift)
      sx = sub - sy * n_aa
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
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

    pix = camera.setup_pixel(cams, out, True, worldid, rayid)
    if pix.camid == -1:
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_jitter(pix, chunk.jitter, worldid)
    pix = _apply_lens_key(pix, chunk.seed)

    v_cur = load_vis_raw(vis, i)
    gi = vis_gi(v_cur)
    if not pix.want_rgb and sub > 0:
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

    centred = n_aa > 1 and (chunk.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0

    if sub == 0 and (n_aa == 1 or centred or not pix.want_rgb):
      sd, rx, ry = 1, 0, 0
    else:
      sd, rx, ry = n_aa, sx, sy
    origin, direction, _max_dist, depth_axis = eval_primary_ray(cams, chunk.cam_model, pix, sd, rx, ry)

    if not pix.want_rgb:
      hit = decode_vis_hit_raw(geo, mats, v_cur, worldid, origin, direction)
      adr = camera.buffer_index(pix)
      primary.write_geometry(out, worldid, pix, hit, depth_axis)
      write_hit(geo, out, worldid, adr, hit, origin, direction)
      if sss_mask.shape[0] > 0:
        sss_mask[worldid, adr] = wp.uint8(0)
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

    pixel_spread, pixel_width = eval_pixel_cone(cams, chunk.cam_model, pix, sd, rx, ry)

    p = env.params
    if n_aa > 1 and sub == 0:
      spread = pixel_spread
      width = pixel_width
    else:
      inv_aa = 1.0 / float(n_aa)
      spread = pixel_spread * inv_aa
      width = pixel_width * inv_aa

    obs_here = sub == 0 and (n_aa == 1 or centred)

    if gi == -1:
      bg_rad = bg_fn(env, p, worldid, direction, spread, True)
      if chunk.fused_display != 0:
        adr = camera.buffer_index(pix)
        store_hdr(out, worldid, adr, bg_rad)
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
          shown = display_fn(env, worldid, bg_rad * exposure)
          write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 0.0, 1.0))
        elif out_on(out.bits, wp.static(OUT_ALPHA)):
          alpha = display_coverage(out, 0.0, 1.0)
          u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      else:
        sq.accum_hdr[i] = bg_rad
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      if obs_here:
        miss_h = no_hit(0.0)
        adr = camera.buffer_index(pix)
        primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
        write_hit(geo, out, worldid, adr, miss_h, origin, direction)
        _clear_primary_surface_aovs(out, worldid, adr, wp.vec3(0.0))
        if sss_mask.shape[0] > 0:
          sss_mask[worldid, adr] = wp.uint8(0)
        if out_on(out.bits, wp.static(OUT_SHADOW)):
          sq.shadow_aov[pix_idx] = 1.0
      return

    hit = decode_vis_hit_raw(geo, mats, v_cur, worldid, origin, direction)
    headlight_dir = camera.headlight_dir(pix)
    pixel_seed = seeds.shading_seed(seed[0], worldid, pix.lens.adr, pix.px, pix.py, pix.width)
    if chunk.temporal_frame.shape[0] > 0:
      stream = seeds.temporal_pixel_stream(sub, chunk.temporal_frame[worldid])
    else:
      stream = seeds.pixel_stream(2 * sub)

    point = origin + direction * hit.dist
    cone = width + spread * hit.dist
    surf, normal = eval_surface(geo, mats, worldid, hit, point, direction, cone)
    view = -direction
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    world_exp = exposure_at(env.exposure, worldid)
    emissive_val = surf.emissive
    if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
      emissive_val = surface.coat_emission(lobes, emissive_val)
    rel = relative_emission(p.relative_emission, surf)
    emitted = emission_radiance(emissive_val, world_exp, rel)

    if not out_on(out.bits, wp.static(OUT_ANY_COLOR)):
      if obs_here:
        adr = camera.buffer_index(pix)
        primary.write_geometry(out, worldid, pix, hit, depth_axis)
        write_hit(geo, out, worldid, adr, hit, origin, direction)
        _write_primary_surface_aovs(out, worldid, adr, surf.base_color, normal, surf, emitted)
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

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

    # Emit reflection rays before `shade_direct_fast` so reflection registers die early.
    want_direct = obs_here and out_on(out.bits, wp.static(OUT_DIRECT))
    want_indirect = obs_here and out_on(out.bits, wp.static(OUT_INDIRECT))
    refl_flags = wp.static(SH_FLAG_INDIRECT) if want_indirect else 0
    if base_w > 0.0 and wp.length_sq(base_weight) > 0.0:
      _push_reflect_ray(
        rq,
        refl_cb,
        surf.origin,
        base_dir,
        base_weight,
        base_unoccluded,
        cone,
        base_spread,
        worldid,
        refl_flags,
        i,
        normal,
        headlight_dir,
        pixel_seed,
        stream + 1,
      )
    if coat_w > 0.0 and wp.length_sq(coat_weight) > 0.0:
      _push_reflect_ray(
        rq,
        refl_cb,
        surf.origin,
        coat_dir,
        coat_weight,
        coat_unoccluded,
        cone,
        coat_spread,
        worldid,
        refl_flags,
        i,
        coat_normal,
        headlight_dir,
        pixel_seed,
        stream + 2,
      )

    # Flush optional geometry/surface AOVs before `shade_direct_fast` (skip on RGB-only frames).
    if obs_here and (
      out.bits
      & wp.static(
        OUT_DEPTH
        | OUT_SEG
        | OUT_ALBEDO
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
    ) != 0:
      adr = camera.buffer_index(pix)
      primary.write_geometry(out, worldid, pix, hit, depth_axis)
      write_hit(geo, out, worldid, adr, hit, origin, direction)
      _write_primary_surface_aovs(out, worldid, adr, surf.base_color, normal, surf, emitted)
    if obs_here and sss_mask.shape[0] > 0:
      sss_mask[worldid, camera.buffer_index(pix)] = _hit_sss_mask(geo, mats.surface_ext, mat_sss_weight, worldid, hit)

    head = wp.vec3(0.0)
    if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
      head = p.headlight_color * (p.headlight_intensity / world_exp)

    sh_aov_flags = wp.static(SH_FLAG_DIRECT) if want_direct else 0

    direct_imm = shade_direct_fast(
      geo,
      lit,
      sq,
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
      i,
      sh_aov_flags,
      chunk.direct_shadow,
    )

    rad = emitted + indirect_env + direct_imm
    if chunk.fused_display != 0:
      adr = camera.buffer_index(pix)
      store_hdr(out, worldid, adr, rad)
      if p.skip_display != 1:
        exposure = inline_exposure(
          p.skip_display,
          env.view_exposure,
          cams.lens.shape[0],
          worldid,
          pix.camid,
          pix.lens.exposure,
          world_exp * pix.lens.exposure,
        )
        shown = display_fn(env, worldid, rad * exposure)
        write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 1.0, 1.0))
      elif out_on(out.bits, wp.static(OUT_ALPHA)):
        alpha = display_coverage(out, 1.0, 1.0)
        u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
    else:
      sq.accum_hdr[i] = rad
      if want_direct or want_indirect:
        sq.primary_scale[pix_idx] = 1.0
      if want_direct:
        sq.accum_direct[i] = direct_imm
      if want_indirect:
        sq.accum_indirect[i] = indirect_env

  return shade_primary_fast


def _build_shade_primary() -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 2 unified factory)
  """Builds the unified full Stage 2 primary shading kernel (handling both non-budgeted and top-K
  budgeted shadow paths via runtime `geo.rt.budget > 0`) in its own `module="unique"` module."""
  f = WAVEFRONT_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  leaf_aovs = graph.make_leaf_aovs(f)
  shading_lobes = material.lobes_of(f)
  deferred_indirect = surface.make_deferred_indirect(f, traced=True)
  cover_fn = layer.make_coverage(f, fold=True)
  bg_fn = make_background(f)
  relative_emission = material.make_relative_emission(f)
  write_hit = first_hit.make_write_hit(f)
  display_fn = make_display(graded=False)
  eval_primary_ray, eval_pixel_cone = make_camera_dispatch()
  shade_direct_lean, shade_direct_budgeted, _shade_hit_direct = make_direct_shapers()

  @wp.func
  def write_surface_aovs(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    env: EnvironmentArrays,
    # Out:
    out: OutputArrays,
    # In:
    worldid: int,
    adr: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    cone: float,
    mat_id: int,
    nleaf: int,
    gctx: graph.ShadingPoint,
    lane: int,
    multi: bool,
    coated: bool,
    albedo: wp.vec3,
    normal: wp.vec3,
    surf: Surface,
    emitted: wp.vec3,
  ):
    """`write_primary_surface_aovs` of a hit: of its live leaves summed by weight
    (`graph.make_leaf_aovs`, `coated`: emission under each leaf's coat) where `multi`, else of the
    shaded surface `surf`."""
    if multi:
      exposure = exposure_at(env.exposure, worldid)
      relative = env.params.relative_emission
      bc, nm, ro, me, em = leaf_aovs(
        geo, mats, worldid, hit, point, direction, cone, mat_id, nleaf, gctx, lane, exposure, relative, env.dfg_lut, coated
      )
      merged = surf
      merged.perceptual_roughness = ro
      merged.metallic = me
      _write_primary_surface_aovs(out, worldid, adr, bc, nm, merged, em)
    else:
      _write_primary_surface_aovs(out, worldid, adr, albedo, normal, surf, emitted)

  @wp.kernel(name="shade_primary", **wf_kernel_options(max_registers=None))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_primary(  # noqa: C901, PLR0915  # full Stage 2 primary shading kernel
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    seed: wp.array1d[wp.int32],
    chunk: WavefrontChunk,
    vis: VisBuffer,
    mat_sss_weight: wp.array1d[float],
    start_offset: int,
    # Out:
    out: OutputArrays,
    sq: ShadowBatch,
    rq: ReflectQueue,
    refl_cb: ClosestBatch,
    lq: LayerQueue,
    layer_cb: ClosestBatch,
    bq: BudgetQueue,
    sss_mask: wp.array2d[wp.uint8],
  ):
    """Shades one primary sample slot `i = start_offset + wp.tid()` (0-idiv `mul.hi.u32`); pass
    `chunk.leaf_pass` > 0 only the samples whose hit has more live graph leaves than that."""
    i = start_offset + wp.tid()
    later = chunk.leaf_pass > 0
    if later and chunk.leaf_live[i] <= chunk.leaf_pass:
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return
    n_aa = chunk.spp
    spp2 = n_aa * n_aa
    if n_aa == 1:
      pix_idx = i
      sub = 0
      sy = 0
      sx = 0
    else:
      pix_idx = fast_div(i, spp2, chunk.spp2_mul, chunk.spp2_shift)
      sub = i - pix_idx * spp2
      sy = fast_div(sub, n_aa, chunk.spp_mul, chunk.spp_shift)
      sx = sub - sy * n_aa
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
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

    pix = camera.setup_pixel(cams, out, True, worldid, rayid)
    if pix.camid == -1:
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_jitter(pix, chunk.jitter, worldid)
    pix = _apply_lens_key(pix, chunk.seed)
    if chunk.need_svgf != 0:
      chunk.svgf_refl_dist_slot[i] = 0.0

    # Single 128-bit coalesced load of packed 16 B VisBuffer slot.
    v_cur = load_vis_raw(vis, i)
    gi = vis_gi(v_cur)

    # Geometry-only camera (sub > 0 exits immediately without touching camera ray math).
    if not pix.want_rgb and sub > 0:
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

    centred = n_aa > 1 and (chunk.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0
    has_vis_lights = (lit.bits & wp.static(toggles.SCENE_VISIBLE_LIGHTS)) != 0 and lit.nvisible > 0

    # Single primary-ray + pixel-cone evaluation for the current sample.
    if sub == 0 and (n_aa == 1 or centred or not pix.want_rgb):
      sd, rx, ry = 1, 0, 0
    else:
      sd, rx, ry = n_aa, sx, sy
    origin, direction, max_dist, depth_axis = eval_primary_ray(cams, chunk.cam_model, pix, sd, rx, ry)

    # Geometry-only camera sample 0 writes depth/seg/first-hit and exits.
    if not pix.want_rgb:
      hit = decode_vis_hit_raw(geo, mats, v_cur, worldid, origin, direction)
      adr = camera.buffer_index(pix)
      primary.write_geometry(out, worldid, pix, hit, depth_axis)
      write_hit(geo, out, worldid, adr, hit, origin, direction)
      if sss_mask.shape[0] > 0:
        sss_mask[worldid, adr] = wp.uint8(0)
      if chunk.fused_display == 0:
        sq.accum_hdr[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      return

    pixel_spread, pixel_width = eval_pixel_cone(cams, chunk.cam_model, pix, sd, rx, ry)

    p = env.params

    # Ray cone footprint & spread (sample 0 covers the pixel footprint when multisampling).
    if n_aa > 1 and sub == 0:
      spread = pixel_spread
      width = pixel_width
    else:
      inv_aa = 1.0 / float(n_aa)
      spread = pixel_spread * inv_aa
      width = pixel_width * inv_aa

    # Observation outputs (sample 0 when spp==1 or centred; center_vis handled separately).
    obs_here = sub == 0 and (n_aa == 1 or centred)

    # Miss early-out (avoids full VisBuffer decode on sky/background samples).
    if gi == -1:
      vis_hit = False
      miss_rad = wp.vec3(0.0)
      if has_vis_lights:
        s_res = visible_lights.closest_textured(
          lit.lights, lit.visible, lit.nvisible, lit.extras, worldid, origin, direction, max_dist
        )
        if s_res[3] > 0.0:
          miss_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          store_vis_t(vis, i, v_cur, s_res[3])
          vis_hit = True
      if not vis_hit:
        miss_rad = bg_fn(env, p, worldid, direction, spread, True)
      if chunk.fused_display != 0:
        adr = camera.buffer_index(pix)
        store_hdr(out, worldid, adr, miss_rad)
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
          shown = display_fn(env, worldid, miss_rad * exposure)
          write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 0.0, 1.0))
        elif out_on(out.bits, wp.static(OUT_ALPHA)):
          alpha = display_coverage(out, 0.0, 1.0)
          u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      else:
        sq.accum_hdr[i] = miss_rad
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      if obs_here:
        miss_h = no_hit(0.0)
        adr = camera.buffer_index(pix)
        primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
        write_hit(geo, out, worldid, adr, miss_h, origin, direction)
        _clear_primary_surface_aovs(out, worldid, adr, wp.where(vis_hit, miss_rad, wp.vec3(0.0)))
        if sss_mask.shape[0] > 0:
          sss_mask[worldid, adr] = wp.uint8(0)
        if chunk.need_svgf != 0:
          chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
          chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
        if out_on(out.bits, wp.static(OUT_SHADOW)):
          sq.shadow_aov[pix_idx] = 1.0
      return

    hit = decode_vis_hit_raw(geo, mats, v_cur, worldid, origin, direction)

    # Visible area light in front of primary hit.
    if has_vis_lights:
      s_res = visible_lights.closest_textured(
        lit.lights, lit.visible, lit.nvisible, lit.extras, worldid, origin, direction, hit.dist
      )
      if s_res[3] > 0.0:
        vl_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
        if chunk.fused_display != 0:
          adr = camera.buffer_index(pix)
          store_hdr(out, worldid, adr, vl_rad)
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
            shown = display_fn(env, worldid, vl_rad * exposure)
            write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 1.0, 1.0))
          elif out_on(out.bits, wp.static(OUT_ALPHA)):
            alpha = display_coverage(out, 1.0, 1.0)
            u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
        else:
          sq.accum_hdr[i] = vl_rad
        if chunk.prev_count.shape[0] == 0 or chunk.has_center_vis != 0:
          store_vis_t(vis, i, v_cur, s_res[3])
        if chunk.direct_shadow != 0:
          _clear_direct_shadow_slot(sq, i)
        if obs_here:
          miss_h = no_hit(0.0)
          adr = camera.buffer_index(pix)
          primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
          write_hit(geo, out, worldid, adr, miss_h, origin, direction)
          _clear_primary_surface_aovs(out, worldid, adr, vl_rad)
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = wp.uint8(0)
          if chunk.need_svgf != 0:
            chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
          if out_on(out.bits, wp.static(OUT_SHADOW)):
            sq.shadow_aov[pix_idx] = 1.0
        return

    headlight_dir = camera.headlight_dir(pix)
    pixel_seed = seeds.shading_seed(seed[0], worldid, pix.lens.adr, pix.px, pix.py, pix.width)
    if chunk.temporal_frame.shape[0] > 0:
      stream = seeds.temporal_pixel_stream(sub, chunk.temporal_frame[worldid])
    else:
      stream = seeds.pixel_stream(2 * sub)

    # Evaluate surface & coverage: the hit's graph leaves (`graph.begin_hit`). One live leaf shades
    # as its material does, scaled by its weight; with more (opaque, no traced reflection:
    # `shader_graph.continuation_mode` LOCAL) pass k shades the k-th into the same sample, its
    # shadow rays and budget rows a batch of their own, the surface AOVs merged in pass 0.
    point = origin + direction * hit.dist
    cone = width + spread * hit.dist
    lane = graph.lane_of(wp.int64(i), mats.graph_scratch)
    mat_id, nleaf, gctx = begin_hit(
      geo, mats, cams, out, worldid, hit, point, direction, cone, pix.camid, wp.static(graph.RAY_CAMERA), lane
    )
    nlive, ordinal = graph.live_leaves(mats.graph, mat_id, lane, mats.graph_scratch)
    multi = nlive > 1
    if multi:
      ordinal = graph.live_leaf(mats.graph, mat_id, chunk.leaf_pass, lane, mats.graph_scratch)
      if not later:
        chunk.leaf_live[i] = nlive
    _leaf, _base, w_leaf, surf, normal = leaf_surface(
      geo, mats, worldid, hit, point, direction, cone, mat_id, wp.max(ordinal, 0), gctx, lane, mats.graph_scratch
    )
    if ordinal < 0:
      w_leaf = 0.0
    opt_hit = _optics_hit(geo, worldid, hit)
    cover = cover_fn(geo, env, surf, normal, direction, opt_hit)
    invisible_blend = (
      (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
      and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
      and (not cover.specular_only)
      and (cover.opacity <= wp.static(AOV_TRANSPARENT_EPS))
    )

    # Determine compositing scale & continuation layer before shading.
    medium0 = layer.empty_medium_stack()
    prio = _wf_medium_priority(geo, mats, worldid, hit.instance_id)
    layer_scale, next_t, next_tint, next_dir, next_spread, counted, next_medium = _wf_blend_smooth(
      mats.instance_optics,
      mats.bits,
      p.rt.flags,
      geo.bits2,
      1.0,
      wp.vec3(1.0),
      cover,
      direction,
      opt_hit,
      spread,
      medium0,
      prio,
      normal,
    )
    cover_scale = layer_scale  # every leaf's (`ShadowBatch.primary_scale`)
    layer_scale = layer_scale * w_leaf
    next_t = next_t * w_leaf

    is_unlit = (geo.rt.flags & wp.static(toggles.UNLIT)) != 0
    if is_unlit:
      unlit_rad = surface.shade_unlit(
        geo, lit, env, p, worldid, mats, surf, point, normal, -direction, cone, spread, headlight_dir, pixel_seed, stream
      )
      u_out = wp.cw_mul(unlit_rad, layer_scale)
      if chunk.fused_display != 0:
        adr = camera.buffer_index(pix)
        store_hdr(out, worldid, adr, u_out)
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
          shown = display_fn(env, worldid, u_out * exposure)
          write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 1.0, 1.0))
        elif out_on(out.bits, wp.static(OUT_ALPHA)):
          alpha = display_coverage(out, 1.0, 1.0)
          u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      else:
        _store_or_add(sq.accum_hdr, i, u_out, later)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      if obs_here and not later:
        adr = camera.buffer_index(pix)
        if invisible_blend:
          miss_h = no_hit(0.0)
          primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
          write_hit(geo, out, worldid, adr, miss_h, origin, direction)
          _clear_primary_surface_aovs(out, worldid, adr, wp.vec3(0.0))
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = wp.uint8(0)
          if chunk.need_svgf != 0:
            chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
        else:
          primary.write_geometry(out, worldid, pix, hit, depth_axis)
          write_hit(geo, out, worldid, adr, hit, origin, direction)
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = _surface_sss_mask(geo, mats, mat_sss_weight, worldid, hit, mat_id, lane)
          rel_u = relative_emission(p.relative_emission, surf)
          em_u = emission_radiance(surf.emissive, exposure_at(env.exposure, worldid), rel_u)
          write_surface_aovs(
            geo,
            mats,
            env,
            out,
            worldid,
            adr,
            hit,
            point,
            direction,
            cone,
            mat_id,
            nleaf,
            gctx,
            lane,
            multi,
            False,
            cover.base_color,
            normal,
            surf,
            em_u,
          )
          if chunk.need_svgf != 0:
            chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
    elif wp.length_sq(layer_scale) <= 0.0:
      # Zero-contribution primary hit (e.g. alpha=0 invisible layer or skipped exit): bypass full
      # BSDF, GI, shadow, and reflection work while keeping primary AOVs and continuation layers.
      if chunk.fused_display != 0:
        adr = camera.buffer_index(pix)
        store_hdr(out, worldid, adr, wp.vec3(0.0))
        if p.skip_display != 1:
          shown = display_fn(env, worldid, wp.vec3(0.0))
          write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 1.0, 1.0))
        elif out_on(out.bits, wp.static(OUT_ALPHA)):
          alpha = display_coverage(out, 1.0, 1.0)
          u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      elif not later:
        sq.accum_hdr[i] = wp.vec3(0.0)
        want_direct = obs_here and (out_on(out.bits, wp.static(OUT_DIRECT)) or chunk.need_svgf != 0)
        want_indirect = obs_here and (out_on(out.bits, wp.static(OUT_INDIRECT)) or chunk.need_svgf != 0)
        if want_direct or want_indirect:
          sq.primary_scale[pix_idx] = 1.0
        if want_direct:
          sq.accum_direct[i] = wp.vec3(0.0)
        if want_indirect:
          sq.accum_indirect[i] = wp.vec3(0.0)
      if chunk.direct_shadow != 0:
        _clear_direct_shadow_slot(sq, i)
      if obs_here and not later:
        adr = camera.buffer_index(pix)
        if invisible_blend:
          miss_h = no_hit(0.0)
          primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
          write_hit(geo, out, worldid, adr, miss_h, origin, direction)
          _clear_primary_surface_aovs(out, worldid, adr, wp.vec3(0.0))
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = wp.uint8(0)
          if chunk.need_svgf != 0:
            chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
          if out_on(out.bits, wp.static(OUT_SHADOW)):
            sq.shadow_aov[pix_idx] = 1.0
        else:
          primary.write_geometry(out, worldid, pix, hit, depth_axis)
          write_hit(geo, out, worldid, adr, hit, origin, direction)
          _write_primary_surface_aovs(out, worldid, adr, cover.base_color, normal, surf, wp.vec3(0.0))
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = _surface_sss_mask(geo, mats, mat_sss_weight, worldid, hit, mat_id, lane)
          if chunk.need_svgf != 0:
            chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
          if out_on(out.bits, wp.static(OUT_SHADOW)):
            sq.shadow_aov[pix_idx] = 1.0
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

      if not out_on(out.bits, wp.static(OUT_ANY_COLOR)):
        if obs_here and not later:
          adr = camera.buffer_index(pix)
          if invisible_blend:
            miss_h = no_hit(0.0)
            primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
            write_hit(geo, out, worldid, adr, miss_h, origin, direction)
            _clear_primary_surface_aovs(out, worldid, adr, wp.vec3(0.0))
          else:
            primary.write_geometry(out, worldid, pix, hit, depth_axis)
            write_hit(geo, out, worldid, adr, hit, origin, direction)
            write_surface_aovs(
              geo,
              mats,
              env,
              out,
              worldid,
              adr,
              hit,
              point,
              direction,
              cone,
              mat_id,
              nleaf,
              gctx,
              lane,
              multi,
              True,
              cover.base_color,
              normal,
              surf,
              emitted,
            )
        if chunk.fused_display == 0:
          sq.accum_hdr[i] = wp.vec3(0.0)
        if chunk.direct_shadow != 0:
          _clear_direct_shadow_slot(sq, i)
        return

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
        diff_irrad_ind,
        diff_albedo,
      ) = deferred_indirect(env, p, worldid, lobes, surf, point, normal, view, nov, spread, pixel_seed, stream + 1)

      head = wp.vec3(0.0)
      if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
        head = p.headlight_color * (p.headlight_intensity / world_exp)

      want_direct = obs_here and (out_on(out.bits, wp.static(OUT_DIRECT)) or chunk.need_svgf != 0)
      want_indirect = obs_here and (out_on(out.bits, wp.static(OUT_INDIRECT)) or chunk.need_svgf != 0)
      sh_aov_flags = int(0)
      if want_direct:
        sh_aov_flags = sh_aov_flags | wp.static(SH_FLAG_DIRECT)

      if (
        chunk.soft_filter != 0
        and n_aa == 1
        and not multi
        and layer.throughput_below_min(next_t, next_tint)
        and layer_scale[0] >= 0.999
      ):
        tf_s = (chunk.temporal_frame[worldid] if chunk.temporal_frame.shape[0] > 0 else 0) + seed[0]
        sq.soft_geom[i] = shadow_penumbra.pack_geom_meta(normal, hit.dist) | wp.uint32(1 << 22)
        sq.soft_pix_info[i] = wp.vec4(float(pix.px), float(pix.py), float(tf_s & 1023), cone)

      if geo.rt.budget > 0:
        direct_imm = shade_direct_budgeted(
          geo,
          lit,
          sq,
          bq,
          chunk.shadow_light_idx,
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
          i,
          sh_aov_flags,
        )
      else:
        direct_imm = shade_direct_lean(
          geo,
          lit,
          sq,
          bq,
          chunk.shadow_light_idx,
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
          i,
          sh_aov_flags,
          chunk.direct_shadow,
        )

      rad = wp.cw_mul(emitted + indirect_env + direct_imm, layer_scale)
      if chunk.fused_display != 0:
        adr = camera.buffer_index(pix)
        store_hdr(out, worldid, adr, rad)
        if p.skip_display != 1:
          exposure = inline_exposure(
            p.skip_display,
            env.view_exposure,
            cams.lens.shape[0],
            worldid,
            pix.camid,
            pix.lens.exposure,
            world_exp * pix.lens.exposure,
          )
          shown = display_fn(env, worldid, rad * exposure)
          write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 1.0, 1.0))
        elif out_on(out.bits, wp.static(OUT_ALPHA)):
          alpha = display_coverage(out, 1.0, 1.0)
          u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      else:
        _store_or_add(sq.accum_hdr, i, rad, later)
        if (want_direct or want_indirect) and not later:
          p_scale = cover_scale[0]
          sq.primary_scale[pix_idx] = p_scale if p_scale > 0.0 else 1.0
        if want_direct:
          d_out = wp.cw_mul(direct_imm, layer_scale) if layer_scale[0] > 0.0 else direct_imm
          _store_or_add(sq.accum_direct, i, d_out, later)
        if want_indirect:
          i_out = wp.cw_mul(indirect_env, layer_scale) if layer_scale[0] > 0.0 else indirect_env
          _store_or_add(sq.accum_indirect, i, i_out, later)

      refl_flags = wp.static(SH_FLAG_INDIRECT) if want_indirect else 0
      base_refl_flags = refl_flags | (wp.static(SH_FLAG_BASE_REFL) if chunk.need_svgf != 0 and obs_here else 0)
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
            base_refl_flags,
            i,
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
            refl_flags,
            i,
            coat_normal,
            headlight_dir,
            pixel_seed,
            stream + 2,
          )

      if obs_here and multi and chunk.need_svgf != 0:
        # Every leaf's demodulated diffuse: sum w albedo and w irradiance * albedo over the
        # passes, the last one dividing (`wf_finalize` remodulates their product).
        adr = camera.buffer_index(pix)
        leaf_albedo = wp.max(diff_albedo, wp.vec3(0.0)) * w_leaf
        leaf_diffuse = wp.cw_mul(diff_irrad_ind, leaf_albedo)
        if later:
          leaf_albedo += wp.vec3(chunk.svgf_diff_albedo[worldid, adr])
          leaf_diffuse += chunk.svgf_diff_irrad[worldid, adr]
        if chunk.leaf_pass == nlive - 1:
          for c in range(3):
            leaf_diffuse[c] = wp.where(leaf_albedo[c] > 0.0, leaf_diffuse[c] / leaf_albedo[c], 0.0)
        chunk.svgf_diff_irrad[worldid, adr] = leaf_diffuse
        chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(leaf_albedo)
      if obs_here and not later:
        adr = camera.buffer_index(pix)
        if invisible_blend:
          miss_h = no_hit(0.0)
          primary.write_geometry(out, worldid, pix, miss_h, depth_axis)
          write_hit(geo, out, worldid, adr, miss_h, origin, direction)
          _clear_primary_surface_aovs(out, worldid, adr, wp.vec3(0.0))
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = wp.uint8(0)
          if chunk.need_svgf != 0:
            chunk.svgf_diff_irrad[worldid, adr] = wp.vec3(0.0)
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(0.0)
          if out_on(out.bits, wp.static(OUT_SHADOW)):
            sq.shadow_aov[pix_idx] = 1.0
        else:
          primary.write_geometry(out, worldid, pix, hit, depth_axis)
          write_hit(geo, out, worldid, adr, hit, origin, direction)
          write_surface_aovs(
            geo,
            mats,
            env,
            out,
            worldid,
            adr,
            hit,
            point,
            direction,
            cone,
            mat_id,
            nleaf,
            gctx,
            lane,
            multi,
            True,
            cover.base_color,
            normal,
            surf,
            emitted,
          )
          if sss_mask.shape[0] > 0:
            sss_mask[worldid, adr] = _surface_sss_mask(geo, mats, mat_sss_weight, worldid, hit, mat_id, lane)
          if chunk.need_svgf != 0 and not multi:
            chunk.svgf_diff_irrad[worldid, adr] = diff_irrad_ind
            chunk.svgf_diff_albedo[worldid, adr] = wp.vec3h(wp.max(diff_albedo, wp.vec3(0.0)))
          if out_on(out.bits, wp.static(OUT_SHADOW)):
            _emit_shadow_aov(
              geo,
              lit,
              sq,
              chunk.shadow_light_idx,
              worldid,
              out.table.shadow_light,
              point,
              normal,
              surf.origin,
              pixel_seed,
              pix_idx,
            )

    # Enqueue translucent continuation layer if remaining tinted throughput >= MIN_THROUGHPUT.
    if not later and not layer.throughput_below_min(next_t, next_tint) and _wf_layer_count(p, mats.bits, geo.bits2) > 1:
      offset_sign = wp.where(wp.dot(next_dir, opt_hit.normal) >= 0.0, 1.0, -1.0)
      next_origin = point + opt_hit.normal * (offset_sign * ray_offset(point, offset_floor(geo, hit.instance_id)))
      inside = _wf_track_inside(geo, worldid, -1, hit, next_dir, next_medium)
      remaining = wp.where(counted == p.max_layers, 0.0, max_dist - hit.dist)
      kind = layer.continuation_kind(wp.static(int(RayVisibility.CAMERA)), cover, direction, next_dir, opt_hit.normal)
      layer_flags = (
        wp.where(obs_here and invisible_blend, wp.static(LAYER_FLAG_WRITE_OBS), 0)
        | layer_kind_flags(0, cover.specular_only, kind, cover.roughness)
        | kind_flags(kind, wp.static(LAYER_KIND_SHIFT))
      )
      _push_layer_ray(
        lq,
        layer_cb,
        next_origin,
        next_dir,
        max_dist,
        hit.dist,
        remaining,
        next_t,
        next_tint,
        width,
        next_spread,
        headlight_dir,
        pixel_seed,
        stream,
        worldid,
        i,
        inside,
        counted,
        next_medium,
        layer_flags,
      )

  return shade_primary


@functools.cache
def make_shade_primary() -> wp.Kernel:
  """Stage 2 unified full primary shading kernel (supports both non-budgeted and top-K budgeted
  shadow paths at runtime, eliminating the duplicate `shade_primary_budgeted` module compile)."""
  return _build_shade_primary()


@functools.cache
def make_shade_center_obs() -> wp.Kernel:  # noqa: PLR0915 (geometry, the leaves' surface outputs, SSS mask and shadow output)
  """Dedicated Stage 2A center-pixel observation & surface-AOV kernel launched only when
  `spp > 1 and not centred and need_obs` (`center_vis`), keeping duplicate `eval_surface` and
  `decode_vis_hit` out of the hot primary shading kernels. A hit on a node graph shades its first
  live leaf, its surface AOVs its live leaves' summed by weight (`graph.make_leaf_aovs`)."""
  f = WAVEFRONT_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  leaf_aovs = graph.make_leaf_aovs(f)
  relative_emission = material.make_relative_emission(f)
  write_hit = first_hit.make_write_hit(f)
  eval_primary_ray, eval_pixel_cone = make_camera_dispatch()

  @wp.kernel(**wf_kernel_options(max_registers=128))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_center_obs(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    seed: wp.array1d[wp.int32],
    chunk: WavefrontChunk,
    center_vis: VisBuffer,
    mat_sss_weight: wp.array1d[float],
    start_offset: int,
    # Out:
    out: OutputArrays,
    sq: ShadowBatch,
    sss_mask: wp.array2d[wp.uint8],
  ):
    """Writes pixel-center geometry, surface AOVs, SSS mask, and optional shadow AOV (0-idiv)."""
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
    pix = _apply_lens_key(pix, chunk.seed)

    p = env.params

    c_org, c_dir, _c_max, c_axis = eval_primary_ray(cams, chunk.cam_model, pix, 1, 0, 0)
    c_hit = decode_vis_hit(geo, mats, center_vis, worldid, pix_idx, c_org, c_dir)
    c_adr = camera.buffer_index(pix)
    primary.write_geometry(out, worldid, pix, c_hit, c_axis)
    write_hit(geo, out, worldid, c_adr, c_hit, c_org, c_dir)
    want_aovs = out_on(out.bits, wp.static(OUT_ALBEDO | OUT_NORMAL | OUT_ROUGHNESS | OUT_METALLIC | OUT_EMISSION | OUT_SHADOW))
    lane = graph.lane_of(wp.int64(pix_idx), mats.graph_scratch)
    c_mat = int(-1)
    c_nleaf = int(1)
    c_ctx = graph.ShadingPoint()
    c_pt = wp.vec3(0.0)
    c_cone = float(0.0)
    if c_hit.instance_id != -1 and (want_aovs or sss_mask.shape[0] > 0):
      pixel_spread, pixel_width = eval_pixel_cone(cams, chunk.cam_model, pix, 1, 0, 0)
      c_pt = c_org + c_dir * c_hit.dist
      c_cone = pixel_width + pixel_spread * c_hit.dist
      c_mat, c_nleaf, c_ctx = begin_hit(
        geo, mats, cams, out, worldid, c_hit, c_pt, c_dir, c_cone, pix.camid, wp.static(graph.RAY_CAMERA), lane
      )
    if sss_mask.shape[0] > 0:
      sss_mask[worldid, c_adr] = _surface_sss_mask(geo, mats, mat_sss_weight, worldid, c_hit, c_mat, lane)
    if want_aovs:
      if c_hit.instance_id != -1:
        nlive, first = graph.live_leaves(mats.graph, c_mat, lane, mats.graph_scratch)
        _c_leaf, _c_base, _c_w, c_surf, c_normal = leaf_surface(
          geo, mats, worldid, c_hit, c_pt, c_dir, c_cone, c_mat, wp.max(first, 0), c_ctx, lane, mats.graph_scratch
        )
        if nlive > 1:
          bc, nm, ro, me, em = leaf_aovs(
            geo,
            mats,
            worldid,
            c_hit,
            c_pt,
            c_dir,
            c_cone,
            c_mat,
            c_nleaf,
            c_ctx,
            lane,
            exposure_at(env.exposure, worldid),
            p.relative_emission,
            env.dfg_lut,
            False,
          )
          merged = c_surf
          merged.perceptual_roughness = ro
          merged.metallic = me
          _write_primary_surface_aovs(out, worldid, c_adr, bc, nm, merged, em)
        else:
          c_rel = relative_emission(p.relative_emission, c_surf)
          c_emitted = first_hit.emission_term(c_surf, exposure_at(env.exposure, worldid), c_rel)
          _write_primary_surface_aovs(out, worldid, c_adr, c_surf.base_color, c_normal, c_surf, c_emitted)
        if out_on(out.bits, wp.static(OUT_SHADOW)):
          c_seed = seeds.shading_seed(seed[0], worldid, pix.lens.adr, pix.px, pix.py, pix.width)
          _emit_shadow_aov(
            geo,
            lit,
            sq,
            chunk.shadow_light_idx,
            worldid,
            out.table.shadow_light,
            c_pt,
            c_normal,
            c_surf.origin,
            c_seed,
            pix_idx,
          )
      else:
        _write_primary_surface_aovs(out, worldid, c_adr, wp.vec3(0.0), wp.vec3(0.0), material.Surface(), wp.vec3(0.0))
        if out_on(out.bits, wp.static(OUT_SHADOW)):
          sq.shadow_aov[pix_idx] = 1.0

  return shade_center_obs


@functools.cache
def make_shade_geometry_only() -> wp.Kernel:
  """Ultra-lean Stage 2 geometry-only kernel for LiDAR / depth / segmentation / first-hit AOVs
  (`not eff.any_rgb`; zero material, lighting, GI, fog, or secondary-queue code, 48-reg cap,
  0-idiv 2D launch)."""
  write_hit = first_hit.make_write_hit(WAVEFRONT_FEATURES)
  eval_primary_ray, _eval_pixel_cone = make_camera_dispatch()

  @wp.kernel(**wf_kernel_options(max_registers=48))
  @concrete(geo=WavefrontGeo, mats=Materials)
  def shade_geometry_only(
    # Model:
    geo: WavefrontGeo,
    mats: Materials,
    cams: Cameras,
    # In:
    chunk: WavefrontChunk,
    vis: VisBuffer,
    start_offset: int,
    # Out:
    out: OutputArrays,
  ):
    """Decodes primary `VisBuffer` hits and writes geometry/first-hit outputs (0-idiv)."""
    i = start_offset + wp.tid()
    if chunk.chunk_worlds <= 1:
      w_local = 0
      local_ray = i
    else:
      w_local = fast_div(i, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
      local_ray = i - w_local * chunk.chunk_nray
    unit = chunk.world_offset + w_local
    rayid = chunk.ray_offset + local_ray
    worldid, rayid = camera.launch_ids(cams, chunk.nunit, unit, rayid)
    if worldid < 0:
      return
    loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
    if loc[0] == -1:
      return
    pix = camera.pixel_at(cams, out, False, worldid, loc[0], loc[1], loc[2])
    pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
    pix = _apply_lens_key(pix, chunk.seed)
    origin, direction, _max_dist, depth_axis = eval_primary_ray(cams, chunk.cam_model, pix, 1, 0, 0)
    hit = decode_vis_hit(geo, mats, vis, worldid, i, origin, direction)
    adr = camera.buffer_index(pix)
    primary.write_geometry(out, worldid, pix, hit, depth_axis)
    write_hit(geo, out, worldid, adr, hit, origin, direction)

  return shade_geometry_only
