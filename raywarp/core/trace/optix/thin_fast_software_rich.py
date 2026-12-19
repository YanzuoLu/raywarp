"""LAZY rich software inline fast-path kernels (`thin_fast_software_rich`) for non-RTX GPUs and
multi-core CPUs.

Never imported or compiled on core 1-SPP `FAST` pinhole opaque workloads (keeps core
`thin_fast_software.py` lean at ~0.82 MiB / 128 B stack). Loaded lazily on first use of:
- `sw_fast_pbr_spp_{prims,mesh,tex}` + `sw_fast_spp_resolve`: 1-thread-per-sub-pixel-sample
  `aa.spp > 1` opaque pinhole PBR (ZERO `for sy/sx` loop, same ~128 B stack as 1-SPP on `prims`,
  warp-coherent 8x4 tiles, thread-safe atomic accumulation + self-zeroing resolve pass)
- `sw_fast_pbr_refl`: `BALANCED` 1-bounce dominant reflections (`shadows="off"` or `"sun"`),
  inline extra AOVs (`normal`, `albedo`, `position`, `uv`, `roughness`, `metallic`, `emission`,
  `semantic`, `material`), and `distortion`/`fisheye` cameras (`spp == 1` direct single launch or
  `spp > 1` 1-thread-per-sample + resolve)
- `sw_fast_pbr_glass`: `QUALITY`/`BALANCED`/`FAST` translucent & solid glass layers + Fresnel
  reflection/refraction + Beer-Lambert medium absorption + translucent/tinted shadows + inline
  AOVs + `distortion`/`fisheye` cameras + `spp >= 1`
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Final

import warp as wp

from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp._base.types import MEDIUM_IOR, NO_SHADOW, ROW_MEDIUM, RenderOrder, ShapeType
from raywarp.core.kernels import ambient, first_hit, layer, lighting, reflections
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_ALPHA,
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
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  UNBOUNDED_SHADOW_DIST,
  Hit,
  SoftwareGeometry,
  instance_pose,
  no_hit,
  offset_floor,
  ray_offset,
)
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, u32s
from raywarp.core.kernels.abi.tables import emission_radiance, exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.surface import coat_emission
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  CAM_DISTORTION,
  THIN_TINTED_SHADOWS,
  WF_MODULE_OPTIONS,
  _finite_shadow_ray,
  _wf_blend_smooth,
  _wf_layer_count,
  _wf_smooth_exit_normal,
)
from raywarp.core.post.grading import color as grading_color
from raywarp.core.post.grading.transform import make_display
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.lights import area as area_lib
from raywarp.core.shade.lights import evaluators as light_evaluators
from raywarp.core.shade.lights import ltc, punctual, sources
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import brdf, material, texture
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials, Lobes
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.accel import query
from raywarp.core.trace.optix.thin_software import (
  _SW_FAST_ALL_SHAPES,
  _SW_FAST_BASE_BOUND,
  _SW_FAST_BASE_SWITCHES,
  _SW_FAST_MESH_FEATURES,
  _SW_FAST_MESH_SHAPES,
  _SW_FAST_PRIM_SHAPES,
  _SW_FAST_PRIMS_FEATURES,
  _SW_FAST_SHARED_TREES,
  _SW_FAST_TEX_BOUND,
  _SW_FAST_TEX_FEATURES,
  _SW_FAST_TREES,
  OUT_RICH_AOVS,
  SW_FAST_MAX_REGISTERS,
  FastSwDispatch,
  FastSwGeo,
  _atomic_add_f32,
  _atomic_add_vec3,
  _barrett_div,
  _record_sw_fast_compile,
  _sw_fast_module_options,
)
from raywarp.core.trace.rays import camera, primary
from raywarp.core.trace.rays import seeds as ray_seeds

wp.set_module_options(dict(WF_MODULE_OPTIONS))

_SW_FAST_REFL_SWITCHES: Final = _SW_FAST_BASE_SWITCHES | toggles.LIGHT_PANELS
_SW_FAST_REFL_BOUND: Final = (
  _SW_FAST_TEX_BOUND
  | toggles.CLASS_AREA
  | toggles.CLASS_MATERIALS
  | toggles.high(
    toggles.MAT_REFLECTION
    | toggles.REFLECTION_SHADOWS
    | toggles.MAT_DIFFUSE_ROUGHNESS
    | toggles.MAT_SPECULAR_WEIGHT
  )
)
_SW_FAST_REFL_FEATURES: Final = dataclasses.replace(
  _SW_FAST_TEX_FEATURES,
  shape_types=_SW_FAST_MESH_SHAPES,
  flex_materials=False,
  anisotropy=1,
  culling=False,
  light_cap=0,
  hit_light_cap=0,
  run_counts=False,
  area_lights=True,
  light_panels=True,
  specular_weight=True,
  diffuse_roughness=True,
  reflection=True,
  glossy=1,
  reflection_shadows=1,
  switches=_SW_FAST_REFL_SWITCHES,
  bound=_SW_FAST_REFL_BOUND,
)

_SW_FAST_GLASS_SWITCHES: Final = _SW_FAST_REFL_SWITCHES | toggles.TRANSPARENCY | toggles.TRANSLUCENT_SHADOWS
_SW_FAST_GLASS_BOUND: Final = (
  _SW_FAST_BASE_BOUND
  | toggles.CLASS_AREA
  | toggles.CLASS_MATERIALS
  | toggles.CLASS_GLASS
  | toggles.high(
    toggles.MAT_REFLECTION
    | toggles.REFLECTION_SHADOWS
    | toggles.MAT_DIFFUSE_ROUGHNESS
    | toggles.MAT_SPECULAR_WEIGHT
    | toggles.TRANSPARENCY
    | toggles.SURF_TRANSMISSIVE
    | toggles.GLASS_SHAPES
  )
)
_SW_FAST_GLASS_FEATURES: Final = dataclasses.replace(
  _SW_FAST_MESH_FEATURES,
  shape_types=_SW_FAST_MESH_SHAPES,
  ordered_traversal=False,
  flex_materials=False,
  anisotropy=1,
  culling=False,
  light_cap=0,
  hit_light_cap=0,
  run_counts=False,
  area_lights=True,
  light_panels=True,
  specular_weight=True,
  diffuse_roughness=True,
  reflection=True,
  glossy=1,
  reflection_shadows=1,
  transparency=True,
  transmissive=True,
  refraction=True,
  glass_shapes=True,
  translucent_shadows=True,
  tinted_shadows=True,
  switches=_SW_FAST_GLASS_SWITCHES,
  bound=_SW_FAST_GLASS_BOUND,
)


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
def _sw_soft_tframe(cams: Cameras, disp: FastSwDispatch, worldid: int) -> int:
  """Temporal frame counter + render seed for penumbra blue-noise jitter."""
  if disp.soft_filter == 0:
    return 0
  tf = int(0)
  if disp.temporal_frame_ptr != wp.uint64(0):
    tf = wp.array(ptr=disp.temporal_frame_ptr, dtype=wp.int32, shape=(cams.camera_pos.shape[0],))[worldid]
  if disp.seed_ptr != wp.uint64(0):
    tf = tf + wp.array(ptr=disp.seed_ptr, dtype=wp.int32, shape=(1,))[0]
  return tf & 1023


@wp.func(inline=True)
def _sw_clear_soft_buf(cams: Cameras, disp: FastSwDispatch, worldid: int, adr: int) -> None:
  """Marks pixel as having no filtered soft shadow (`state = 0`) when `soft_filter` is on."""
  if disp.soft_filter != 0 and disp.soft_meta_ptr != wp.uint64(0):
    n_slots = cams.camera_pos.shape[0] * disp.nray
    wp.array(ptr=disp.soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[worldid * disp.nray + adr] = wp.uint32(0)


@wp.func(inline=True)
def _sw_store_soft_buf(
  cams: Cameras,
  disp: FastSwDispatch,
  worldid: int,
  adr: int,
  soft_sum: wp.vec3,
  unsh_sum: wp.vec3,
  pen_px: float,
  hit_dist: float,
  normal: wp.vec3,
  soft_state: int,
) -> None:
  """Writes compact 12 B/px `(soft_buf, unsh_buf, soft_meta)` matching `_rich_store_soft_buf`."""
  if disp.soft_filter == 0 or disp.soft_meta_ptr == wp.uint64(0):
    return
  n_slots = cams.camera_pos.shape[0] * disp.nray
  slot = worldid * disp.nray + adr
  if soft_state == 0:
    wp.array(ptr=disp.soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = wp.uint32(0)
    return
  geom = shadow_penumbra.pack_geom_meta(normal, hit_dist)
  meta = shadow_penumbra.pack_soft_meta(geom, pen_px, soft_state)
  if soft_state == 3:
    vr = wp.where(unsh_sum[0] > 1.0e-12, wp.clamp(soft_sum[0] / wp.max(unsh_sum[0], 1.0e-12), 0.0, 1.0), 1.0)
    vg = wp.where(unsh_sum[1] > 1.0e-12, wp.clamp(soft_sum[1] / wp.max(unsh_sum[1], 1.0e-12), 0.0, 1.0), 1.0)
    vb = wp.where(unsh_sum[2] > 1.0e-12, wp.clamp(soft_sum[2] / wp.max(unsh_sum[2], 1.0e-12), 0.0, 1.0), 1.0)
    wp.array(ptr=disp.soft_buf_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = shadow_penumbra.pack_vis_rgb8(
      wp.vec3(vr, vg, vb)
    )
  wp.array(ptr=disp.unsh_buf_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = shadow_penumbra.pack_rgb9e5(unsh_sum)
  wp.array(ptr=disp.soft_meta_ptr, dtype=wp.uint32, shape=(n_slots,))[slot] = meta


@wp.func(inline=True)
def _sw_same_surface(h0: Hit, hk: Hit) -> bool:
  """Whether sub-pixel hit `hk` lies on the same continuous surface as `h0` (MSAA2 reuse)."""
  if h0.instance_id != hk.instance_id:
    return False
  if h0.instance_id == -1:
    return True
  if h0.instance_id == wp.static(FLEX_HIT):
    return False
  if h0.face_id >= 0 and h0.face_id == hk.face_id:
    return True
  if wp.dot(h0.normal, hk.normal) <= 0.96:
    return False
  return wp.abs(h0.dist - hk.dist) <= 0.02 * wp.max(h0.dist, 1.0)


@wp.func(inline=True)
def _decode_pixel_slot(
  # Model:
  cams: Cameras,
  out: OutputArrays,
  # In:
  disp: FastSwDispatch,
  slot: int,
  allow_rich_aovs: bool,
) -> tuple[int, camera.Pixel]:
  """Maps 1-thread-per-pixel `slot` to `(worldid, pix)` using warp-coherent 8x4 pixel tiles
  (single-cam or uniform multi-cam) or linear fallback (mixed-res multi-cam)."""
  pix = camera.Pixel()
  pix.camid = -1
  worldid = int(-1)
  if disp.single_cam != 0 and cams.order[0][0] == wp.static(int(RenderOrder.TILED)):
    lane = slot & 31
    tile_global = slot >> 5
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
    if px >= disp.width or py >= disp.height:
      return -1, pix
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return -1, pix
    pix = camera.pixel_at(cams, out, True, worldid, camid, px, py)
  else:
    if slot >= disp.nunit * disp.nray:
      return -1, pix
    unit = _barrett_div(slot, disp.inv_nray_mul, disp.inv_nray_shift)
    rayid = slot - unit * disp.nray
    worldid, rayid = camera.launch_ids(cams, disp.nunit, unit, rayid)
    if worldid < 0:
      return -1, pix
    loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
    if loc[0] == -1:
      return -1, pix
    pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
  want_any = pix.want_rgb or pix.want_depth or pix.want_seg
  if allow_rich_aovs:
    want_any = want_any or out_on(out.bits, wp.static(OUT_RICH_AOVS))
  if not want_any:
    return -1, pix
  return worldid, pix


@wp.func(inline=True)
def _decode_sample_slot(
  # Model:
  cams: Cameras,
  out: OutputArrays,
  # In:
  disp: FastSwDispatch,
  slot: int,
  allow_rich_aovs: bool,
) -> tuple[int, camera.Pixel, int, int, int]:
  """Maps 1 thread `slot` to `(worldid, pix, sub, sx, sy)` with warp-coherent 8x4 pixel tiles
  (every warp executes the same `(sx, sy)` subsample across 32 distinct pixels -> 0 intra-warp
  atomic conflicts)."""
  pix = camera.Pixel()
  pix.camid = -1
  n_aa = wp.max(disp.spp, 1)
  spp2 = n_aa * n_aa
  sub = int(0)
  sx = int(0)
  sy = int(0)
  worldid = int(-1)
  if disp.single_cam != 0:
    lane = slot & 31
    warp_global = slot >> 5
    if n_aa > 1:
      tile_global = _barrett_div(warp_global, disp.inv_spp2_mul, disp.inv_spp2_shift)
      sub = warp_global - tile_global * spp2
      sy = _barrett_div(sub, disp.inv_spp_mul, disp.inv_spp_shift)
      sx = sub - sy * n_aa
    else:
      tile_global = warp_global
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
    if px >= disp.width or py >= disp.height:
      return -1, pix, 0, 0, 0
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return -1, pix, 0, 0, 0
    pix = camera.pixel_at(cams, out, True, worldid, camid, px, py)
    want_any = pix.want_rgb or pix.want_depth or pix.want_seg
    if allow_rich_aovs:
      want_any = want_any or out_on(out.bits, wp.static(OUT_RICH_AOVS))
    if not want_any:
      return -1, pix, 0, 0, 0
  else:
    if n_aa > 1:
      pix_slot = _barrett_div(slot, disp.inv_spp2_mul, disp.inv_spp2_shift)
      sub = slot - pix_slot * spp2
      sy = _barrett_div(sub, disp.inv_spp_mul, disp.inv_spp_shift)
      sx = sub - sy * n_aa
    else:
      pix_slot = slot
    unit = _barrett_div(pix_slot, disp.inv_nray_mul, disp.inv_nray_shift)
    rayid = pix_slot - unit * disp.nray
    worldid, rayid = camera.launch_ids(cams, disp.nunit, unit, rayid)
    if worldid < 0:
      return -1, pix, 0, 0, 0
    loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
    if loc[0] == -1:
      return -1, pix, 0, 0, 0
    pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
    want_any = pix.want_rgb or pix.want_depth or pix.want_seg
    if allow_rich_aovs:
      want_any = want_any or out_on(out.bits, wp.static(OUT_RICH_AOVS))
    if not want_any:
      return -1, pix, 0, 0, 0
  return worldid, pix, sub, sx, sy


@functools.cache
def make_sw_fast_spp_resolve() -> wp.Kernel:
  """Lightweight SPP resolve kernel: divides accumulated HDR & coverage by `spp^2`, writes HDR
  (when `OUT_HDR` is on) + display outputs, and self-zeroes `accum_hdr`/`accum_cov` so repeated
  frames & CUDA-graph replays need zero separate memset launches."""
  _record_sw_fast_compile()
  display_fn = make_display(graded=False)
  mod_opts = _sw_fast_module_options()

  @wp.kernel(
    name="sw_fast_spp_resolve",
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=64,
    module_options=mod_opts,
  )
  def sw_fast_spp_resolve(
    # Model:
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    disp: FastSwDispatch,
    start_offset: int,
    # Out:
    out: OutputArrays,
    accum_hdr: wp.array1d[wp.vec3],
    accum_cov: wp.array1d[wp.float32],
  ):
    """Resolves accumulated `aa.spp > 1` pixel HDR into `out` and resets scratch to 0."""
    slot = start_offset + wp.tid()
    if slot >= disp.total_threads:
      return

    pix = camera.Pixel()
    pix.camid = -1
    worldid = int(-1)
    if disp.single_cam != 0:
      lane = slot & 31
      tile_global = slot >> 5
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
      if px >= disp.width or py >= disp.height:
        return
      worldid = camera.launch_world(cams, unit)
      if worldid < 0:
        return
      pix = camera.pixel_at(cams, out, True, worldid, camid, px, py)
      if not pix.want_rgb:
        return
    else:
      unit = _barrett_div(slot, disp.inv_nray_mul, disp.inv_nray_shift)
      rayid = slot - unit * disp.nray
      worldid, rayid = camera.launch_ids(cams, disp.nunit, unit, rayid)
      if worldid < 0:
        return
      pix = camera.setup_pixel(cams, out, True, worldid, rayid)
      if pix.camid == -1 or not pix.want_rgb:
        return

    n_aa = wp.max(disp.spp, 1)
    inv_spp2 = 1.0 / float(n_aa * n_aa)
    adr = camera.buffer_index(pix)
    acc_idx = worldid * disp.npix_world + adr
    rad = accum_hdr[acc_idx] * inv_spp2
    accum_hdr[acc_idx] = wp.vec3(0.0)
    covered = float(0.0)
    if out_on(out.bits, wp.static(OUT_ALPHA)):
      covered = accum_cov[acc_idx]
      accum_cov[acc_idx] = 0.0

    p = env.params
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
      write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, covered, inv_spp2))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, covered, inv_spp2)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return sw_fast_spp_resolve


@functools.cache
def _make_sw_fast_pbr_spp_cached(  # noqa: C901, PLR0915 (1-thread-per-sample SPP kernel factory)
  *, textures: bool, has_meshes: bool, lean_shared: bool = False, aniso: bool = False
) -> wp.Kernel:
  """Cached factory for the lean `aa.spp > 1` opaque pinhole PBR kernels (`sw_fast_pbr_spp_prims`,
  `sw_fast_pbr_spp_mesh`, `sw_fast_pbr_spp_tex`, plus `lean_shared` single-tree shared-BVH fast
  variants)."""
  _record_sw_fast_compile()
  lean = lean_shared and not textures
  use_aniso = textures and aniso
  if textures:
    f = _SW_FAST_TEX_FEATURES
    if use_aniso:
      f = dataclasses.replace(f, anisotropy=toggles.TAPS_CAPACITY)
    k_name = "sw_fast_pbr_spp_tex_aniso" if use_aniso else "sw_fast_pbr_spp_tex"
    shapes = _SW_FAST_ALL_SHAPES
    use_ordered = False
  elif has_meshes:
    f = _SW_FAST_MESH_FEATURES
    k_name = "sw_fast_pbr_spp_mesh_fast" if lean else "sw_fast_pbr_spp_mesh"
    shapes = _SW_FAST_MESH_SHAPES
    use_ordered = True
  else:
    f = _SW_FAST_PRIMS_FEATURES
    k_name = "sw_fast_pbr_spp_prims_fast" if lean else "sw_fast_pbr_spp_prims"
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
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  layered_ambient = ambient.make_layered_ambient(f)
  bg_fn = make_background(f)
  bsdf_eval = lighting.make_bsdf_eval(f)
  relative_emission = material.make_relative_emission(f)
  display_fn = make_display(graded=False)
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
  def sw_fast_pbr_spp(  # noqa: C901, PLR0915 (MSAA2 same_surface + spp>2 inline PBR kernel)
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
    accum_hdr: wp.array1d[wp.vec3],
    accum_cov: wp.array1d[wp.float32],
  ):
    """Inline software BVH trace + opaque PBR for `aa.spp > 1`:
    - `spp == 2`: 1-thread-per-pixel MSAA `same_surface` shading reuse (4 cheap primary traces,
      1 shade on flat/smooth interiors, 4 shades on silhouettes/creases, direct display write with
      zero atomics, zero scratch buffer, and zero resolve launch).
    - `spp > 2`: 1-thread-per-sample atomic HDR accumulation + `sw_fast_spp_resolve`."""
    slot = start_offset + wp.tid()
    n_aa = wp.max(disp.spp, 1)
    msaa2 = n_aa == 2
    worldid = int(-1)
    pix = camera.Pixel()
    pix.camid = -1
    sub = int(0)
    sx = int(0)
    sy = int(0)
    if msaa2:
      if slot >= disp.total_threads:
        return
      worldid, pix = _decode_pixel_slot(cams, out, disp, slot, False)
    else:
      if slot >= disp.total_threads * n_aa * n_aa:
        return
      worldid, pix, sub, sx, sy = _decode_sample_slot(cams, out, disp, slot, False)
    if worldid < 0:
      return
    if not pix.want_rgb and sub > 0:
      return

    o0 = wp.vec3(0.0)
    d0 = wp.vec3(0.0)
    hit0 = no_hit(0.0)
    n_iters = int(1)
    need_center_geo = (msaa2 or sub == 0) and out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG))
    n_pre = 2 if (need_center_geo and pix.want_rgb) else 1
    for p_step in range(n_pre):
      is_center = need_center_geo and p_step == 0
      if is_center:
        r_sd, r_sx, r_sy = 1, 0, 0
      elif msaa2:
        r_sd, r_sx, r_sy = 2, 0, 0
      else:
        r_sd, r_sx, r_sy = n_aa, sx, sy
      po, pd, pm, pax = pinhole_ray(cams, pix, r_sd, r_sx, r_sy)
      ph = closest(geo, worldid, po, pd, pm)
      if is_center:
        primary.write_geometry(out, worldid, pix, ph, pax)
        if not pix.want_rgb:
          return
      else:
        o0, d0, hit0 = po, pd, ph
        if (
          not need_center_geo
          and (msaa2 or sub == 0)
          and disp.centred == 0
          and out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG))
        ):
          primary.write_geometry(out, worldid, pix, hit0, pax)
        if not pix.want_rgb:
          return

    if msaa2:
      n_iters = 4

    pixel_spread, pixel_width = pinhole_cone(cams, pix)
    p = env.params
    pixel_rad = wp.vec3(0.0)
    pixel_cov = float(0.0)

    for it in range(n_iters):
      origin = o0
      direction = d0
      hit = hit0
      spread = pixel_spread
      width = pixel_width
      if it == 0:
        if not msaa2 and sub > 0:
          inv_aa = 1.0 / float(n_aa)
          spread = pixel_spread * inv_aa
          width = pixel_width * inv_aa
      else:
        origin, direction, max_dist, _ax = pinhole_ray(cams, pix, 2, it & 1, it >> 1)
        hit = closest(geo, worldid, origin, direction, max_dist)
        spread = pixel_spread * 0.5
        width = pixel_width * 0.5

      rad = wp.vec3(0.0)
      hit_geo = False

      if hit.instance_id == -1:
        rad = bg_fn(env, p, worldid, direction, spread, True)
      else:
        hit_geo = True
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

      pixel_rad += rad
      if hit_geo:
        pixel_cov += 1.0

    adr = camera.buffer_index(pix)
    if msaa2:
      inv_n = 1.0 if n_iters == 1 else 0.25
      final_rad = pixel_rad * inv_n
      if out_on(out.bits, wp.static(OUT_HDR)):
        store_hdr(out, worldid, adr, final_rad)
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
        shown = display_fn(env, worldid, final_rad * exposure)
        write_display(
          out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, pixel_cov, inv_n)
        )
      elif out_on(out.bits, wp.static(OUT_ALPHA)):
        alpha = display_coverage(out, pixel_cov, inv_n)
        u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
    else:
      acc_idx = worldid * disp.npix_world + adr
      _atomic_add_vec3(accum_hdr, acc_idx, pixel_rad)
      if pixel_cov > 0.0 and out_on(out.bits, wp.static(OUT_ALPHA)):
        _atomic_add_f32(accum_cov, acc_idx, 1.0)

  return sw_fast_pbr_spp


def make_sw_fast_pbr_spp(
  *, textures: bool, has_meshes: bool = True, lean_shared: bool = False, aniso: bool = False
) -> wp.Kernel:
  """Builds one of the `aa.spp > 1` inline PBR kernels."""
  return _make_sw_fast_pbr_spp_cached(
    textures=textures,
    has_meshes=True if textures else has_meshes,
    lean_shared=lean_shared and not textures,
    aniso=aniso and textures,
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
def make_sw_fast_pbr_aov(  # noqa: C901, PLR0915 (2-variant inline AOV + distortion PBR factory)
  *, aniso: bool = False
) -> wp.Kernel:
  """Cached factory for `sw_fast_pbr_aov`: 2-variant (`iso`/`aniso`) 1-SPP no-reflection,
  no-glass, no-LTC kernel supporting inline extra AOVs, `distortion`/`fisheye` cameras, TAA
  jitter/motion, anisotropic textures, and visible area lights (1 single launch/frame)."""
  _record_sw_fast_compile()
  f = dataclasses.replace(_SW_FAST_TEX_FEATURES, anisotropy=toggles.TAPS_CAPACITY if aniso else 1)
  k_name = "sw_fast_pbr_aov_aniso" if aniso else "sw_fast_pbr_aov"
  closest_fn, any_fn = query.make_trace(
    types=_SW_FAST_ALL_SHAPES,
    cull_backfaces=True,
    ordered=False,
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
  dist_ray, dist_cone = primary.make_camera_rays(primary.DISTORTION)
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  layered_ambient = ambient.make_layered_ambient(f)
  write_hit = first_hit.make_write_hit(f)
  bg_fn = make_background(f)
  bsdf_eval = lighting.make_bsdf_eval(f)
  relative_emission = material.make_relative_emission(f)
  display_fn = make_display(graded=False)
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
  def sw_fast_pbr_aov(  # noqa: C901, PLR0915 (lean 1-SPP inline AOV + distortion PBR kernel)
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
    """Single-pass 1-SPP inline software PBR + inline extra AOVs + distortion/fisheye cameras."""
    slot = start_offset + wp.tid()
    if slot >= disp.total_threads:
      return

    pix = camera.Pixel()
    pix.camid = -1
    worldid = int(-1)
    if disp.single_cam != 0:
      lane = slot & 31
      tile_global = slot >> 5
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
      if px >= disp.width or py >= disp.height:
        return
      worldid = camera.launch_world(cams, unit)
      if worldid < 0:
        return
      pix = camera.pixel_at(cams, out, True, worldid, camid, px, py)
      if not pix.want_rgb and not pix.want_depth and not pix.want_seg and not out_on(out.bits, wp.static(OUT_RICH_AOVS)):
        return
    else:
      unit = _barrett_div(slot, disp.inv_nray_mul, disp.inv_nray_shift)
      rayid = slot - unit * disp.nray
      worldid, rayid = camera.launch_ids(cams, disp.nunit, unit, rayid)
      if worldid < 0:
        return
      loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
      if loc[0] == -1:
        return
      pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
      if not pix.want_rgb and not pix.want_depth and not pix.want_seg and not out_on(out.bits, wp.static(OUT_RICH_AOVS)):
        return

    pix = _sw_apply_taa_jitter(cams, disp, worldid, pix)
    if disp.cam_model == wp.static(CAM_DISTORTION):
      origin, direction, max_dist, depth_axis = dist_ray(cams, pix, 1, 0, 0)
    else:
      origin, direction, max_dist, depth_axis = pinhole_ray(cams, pix, 1, 0, 0)

    hit = closest(geo, worldid, origin, direction, max_dist)
    adr = camera.buffer_index(pix)
    _sw_store_primary_vis(cams, disp, worldid, adr, hit)
    if out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG)):
      primary.write_geometry(out, worldid, pix, hit, depth_axis)
    if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
      write_hit(geo, out, worldid, adr, hit, origin, direction)
    if not pix.want_rgb:
      return

    if disp.cam_model == wp.static(CAM_DISTORTION):
      spread, width = dist_cone(cams, pix)
    else:
      spread, width = pinhole_cone(cams, pix)

    p = env.params
    rad = wp.vec3(0.0)
    covered = float(0.0)
    saw_vl = bool(False)
    if lit.nvisible > 0:
      vl_lim = wp.where(hit.instance_id == -1, max_dist, hit.dist)
      s_res = visible_lights.closest(lit.lights, lit.visible, lit.nvisible, worldid, origin, direction, vl_lim)
      if s_res[3] > 0.0:
        rad = wp.vec3(s_res[0], s_res[1], s_res[2])
        covered = 1.0
        saw_vl = True
        if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
          _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, rad)

    if not saw_vl and hit.instance_id == -1:
      if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
        _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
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

      if out_on(out.bits, wp.static(OUT_RICH_AOVS)):
        _write_rich_surface_aovs(
          out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, emitted
        )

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

  return sw_fast_pbr_aov


@wp.func(inline=True)
def _sw_shadow_seed_stream(
  cams: Cameras, disp: FastSwDispatch, worldid: int, pix: camera.Pixel, sub: int
) -> tuple[int, int]:
  """Computes `(pixel_seed, stream)` matching `wf_primary.py` for inline soft shadows."""
  seed_val = int(0)
  if disp.seed_ptr != wp.uint64(0):
    seed_val = wp.array(ptr=disp.seed_ptr, dtype=wp.int32, shape=(1,))[0]
  sh_seed = ray_seeds.shading_seed(seed_val, worldid, pix.lens.adr, pix.px, pix.py, pix.width)
  if disp.temporal_frame_ptr != wp.uint64(0):
    tframe = wp.array(ptr=disp.temporal_frame_ptr, dtype=wp.int32, shape=(cams.camera_pos.shape[0],))[worldid]
    return sh_seed, ray_seeds.temporal_pixel_stream(2 * sub, tframe)
  return sh_seed, ray_seeds.pixel_stream(2 * sub)


_SW_LIGHT_CAP_MAX: Final = 8
_SwTopIds = wp.types.vector(8, int)


@wp.struct
class SwReflQueue:
  """Compacted reflection-ray queue passed from Pass 1 (`sw_fast_pbr_refl*` / `sw_fast_pbr_glass*`)
  to Pass 2 (`sw_fast_pbr_refl_bounce*`).

  Eliminates all reflection state and secondary BVH/shading spills from the primary pass, gives
  Pass 2 100% warp coherence across reflective pixels, and removes the duplicate reflection loop
  from `sw_fast_pbr_glass`. Coat arrays are size-1 dummies when `clearcoat=False`.
  """

  count: wp.array1d[int]
  capacity: int
  worldid: wp.array1d[int]
  adr: wp.array1d[int]
  cam_lens: wp.array1d[wp.vec3i]
  prim_rad: wp.array1d[wp.vec3]
  refl_origin: wp.array1d[wp.vec3]
  prim_point: wp.array1d[wp.vec3]
  prim_normal: wp.array1d[wp.uint32]
  head_dir: wp.array1d[wp.uint32]
  cone_spread: wp.array1d[wp.vec2]
  ray_dir: wp.array1d[wp.vec3]
  open_rgb: wp.array1d[wp.vec3]
  weight: wp.array1d[wp.vec3]
  coat_dir: wp.array1d[wp.vec3]
  coat_spread: wp.array1d[float]
  coat_open: wp.array1d[wp.vec3]
  coat_weight: wp.array1d[wp.vec3]


@wp.struct
class _SwLtcBase:
  """Compact 13-float (52 B) hoisted LTC frame (`t1, t2, (m00, m02, m11, m20), spec`), vs 208 B
  `ltc.Frame`. Computed lazily once per surface outside the light loop."""

  t1: wp.vec3
  t2: wp.vec3
  m: wp.vec4
  spec: wp.vec3


@wp.kernel(name="sw_fast_zero_refl_queue", module="unique", enable_backward=False, grid_stride=False)
def _zero_refl_queue(count: wp.array1d[int]):
  """Resets `SwReflQueue.count[0] = 0` inside CUDA graphs (1 thread, zero host sync)."""
  count[0] = 0


def make_sw_fast_zero_refl_queue() -> wp.Kernel:
  """Returns the 1-thread CUDA-graph-safe `SwReflQueue` counter reset kernel."""
  return _zero_refl_queue


@wp.func(inline=True)
def _sw_cell_range(
  lit: Lights,
  worldid: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[int, int, int, wp.vec3]:
  """Inline light-grid cell lookup matching `sources.make_cell` (0 B `.local`)."""
  zero = wp.vec3(0.0)
  rows = lit.grid_valid.shape[0] // 2
  if rows == 0 or lit.grid_valid[worldid % rows] == 0:
    return -1, 0, lit.nlight, zero
  q = (point - lit.grid_origin) * lit.grid_inv_cell
  if (
    q[0] < 0.0
    or q[1] < 0.0
    or q[2] < 0.0
    or q[0] >= float(lit.grid_dims[0])
    or q[1] >= float(lit.grid_dims[1])
    or q[2] >= float(lit.grid_dims[2])
  ):
    return -1, 0, lit.nlight, zero
  c = punctual.cell_of(lit.grid_origin, lit.grid_inv_cell, lit.grid_dims, point, normal)
  far = sources.far_field(lit, worldid, c, normal)
  ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
  ndynamic = lit.grid_start[ncell + 1] - lit.grid_start[ncell]
  if ndynamic == 0:
    return -2, lit.grid_start[c], lit.grid_start[c + 1], far
  count = lit.grid_start[c + 1] - lit.grid_start[c]
  return c, 0, count + ndynamic, far


@wp.func(inline=True)
def _sw_cell_light(lit: Lights, cell: int, j: int) -> int:
  """Light id of grid slot `j` matching `sources.make_cell`."""
  if cell == -2:
    return lit.grid_lights[j]
  if cell >= 0:
    start = lit.grid_start[cell]
    count = lit.grid_start[cell + 1] - start
    if j >= count:
      ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
      return lit.grid_lights[lit.grid_start[ncell] + j - count]
    return lit.grid_lights[start + j]
  return j


@wp.func(inline=True)
def _sw_far_remainder(rest: wp.vec3, lobes: Lobes) -> wp.vec3:
  """Irradiance remainder (light-grid far field + capped-out lights) matching
  `sources.lobe_remainder`."""
  albedo = lobes.diffuse_color + wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)
  if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
    albedo = wp.cw_mul(albedo, material.coat_base_scale(lobes, lobes.coat_nov)) + wp.vec3(lobes.coat_albedo)
  return wp.cw_mul(wp.max(rest, wp.vec3(0.0)), albedo) * brdf.diffuse_lambert()


@wp.func(inline=True)
def _sw_hot_estimate(
  lit: Lights,
  hot_row: int,
  worldid: int,
  li: int,
  spotted: bool,
  falloff: float,
  point: wp.vec3,
  normal: wp.vec3,
) -> wp.vec3:
  """Hot-record irradiance estimate with pre-hoisted `hot_row`/`spotted`/`falloff` and
  early range & horizon culling BEFORE `sqrt`, `div`, and loading `color_intensity`."""
  c = punctual._hot_quad(lit.hot, hot_row, li, 2)
  flags = punctual._bits(c[3])
  if (flags & wp.static(punctual.HOT_ACTIVE)) == 0:
    return wp.vec3(0.0)
  ltype = flags & wp.static(punctual.HOT_TYPE_MASK)
  if ltype == wp.static(punctual.LIGHT_DIRECTIONAL):
    nol = wp.dot(normal, wp.vec3(-c[0], -c[1], -c[2]))
    if nol <= 0.0:
      return wp.vec3(0.0)
    b = punctual._hot_quad(lit.hot, hot_row, li, 1)
    return wp.vec3(b[0], b[1], b[2]) * nol
  a = punctual._hot_quad(lit.hot, hot_row, li, 0)
  d = wp.vec3(a[0], a[1], a[2]) - point
  nd = wp.dot(normal, d)
  if nd <= 0.0:
    return wp.vec3(0.0)
  d2 = wp.length_sq(d)
  inv_r2 = a[3]
  if inv_r2 > 0.0 and d2 * inv_r2 >= 1.0:
    return wp.vec3(0.0)
  inv_d = 1.0 / wp.sqrt(wp.max(d2, 1.0e-12))
  nol = nd * inv_d
  att = 1.0 / (d2 + falloff * falloff)
  if inv_r2 > 0.0:
    x = d2 * inv_r2
    w = wp.max(1.0 - x * x, 0.0)
    att = att * (w * w)
  if (flags & wp.static(punctual.HOT_CLASSIC)) != 0:
    att = punctual._classic(att, punctual.fetch(lit, worldid, li).attenuation, d2 * inv_d)
  b = punctual._hot_quad(lit.hot, hot_row, li, 1)
  if spotted:
    cos_theta = -wp.dot(d, wp.vec3(c[0], c[1], c[2])) * inv_d
    att = punctual._lobe(att, ltype, cos_theta)
    if (flags & wp.static(punctual.HOT_CONED)) != 0 and cos_theta <= b[3]:
      att = att * punctual.cone_factor(punctual.fetch(lit, worldid, li), cos_theta)
  return wp.vec3(b[0], b[1], b[2]) * (att * nol)


@wp.func(inline=True)
def _sw_top_light(top: _SwTopIds, idx: int) -> int:
  """Constant-indexed read of `top[idx]` (0 B `.local`)."""
  if idx == 0:
    return top[0]
  if idx == 1:
    return top[1]
  if idx == 2:
    return top[2]
  if idx == 3:
    return top[3]
  if idx == 4:
    return top[4]
  if idx == 5:
    return top[5]
  if idx == 6:
    return top[6]
  return top[7]


@wp.func
def _sw_rank_top4(
  lit: Lights,
  worldid: int,
  cell: int,
  first: int,
  last: int,
  k_cap: int,
  far: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[_SwTopIds, int, wp.vec3]:
  """4-slot scalar-register top-K (`<= 4`, 8 scalar regs, 0 B `.local`) light ranking with
  pre-hoisted `hot_row`, `spotted`, and `cell == -2` fast-path."""
  i0 = int(-1)
  i1 = int(-1)
  i2 = int(-1)
  i3 = int(-1)
  y0 = float(0.0)
  y1 = wp.where(1 >= k_cap, 3.4e38, 0.0)
  y2 = wp.where(2 >= k_cap, 3.4e38, 0.0)
  y3 = wp.where(3 >= k_cap, 3.4e38, 0.0)
  weakest = int(0)
  weak_y = float(0.0)
  total = far
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor
  c_start = int(0)
  c_count = int(0)
  dyn_start = int(0)
  if cell >= 0:
    c_start = lit.grid_start[cell]
    c_count = lit.grid_start[cell + 1] - c_start
    ncell = lit.grid_dims[0] * lit.grid_dims[1] * lit.grid_dims[2]
    dyn_start = lit.grid_start[ncell]
  for j in range(first, last):
    if cell == -2:
      li = lit.grid_lights[j]
    elif cell >= 0:
      li = lit.grid_lights[dyn_start + j - c_count] if j >= c_count else lit.grid_lights[c_start + j]
    else:
      li = j
    e = _sw_hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal)
    y = grading_color.luminance(e)
    if y > 0.0:
      total = total + e
      if y > weak_y:
        if weakest == 0:
          y0, i0 = y, li
        elif weakest == 1:
          y1, i1 = y, li
        elif weakest == 2:
          y2, i2 = y, li
        else:
          y3, i3 = y, li
        weakest, weak_y = 0, y0
        if y1 < weak_y:
          weakest, weak_y = 1, y1
        if y2 < weak_y:
          weakest, weak_y = 2, y2
        if y3 < weak_y:
          weakest, weak_y = 3, y3
  top = _SwTopIds(i0, i1, i2, i3, -1, -1, -1, -1)
  n = wp.where(i0 >= 0, 1, 0) + wp.where(i1 >= 0, 1, 0) + wp.where(i2 >= 0, 1, 0) + wp.where(i3 >= 0, 1, 0)
  for k in range(n):
    total = total - _sw_hot_estimate(lit, hot_row, worldid, _sw_top_light(top, k), spotted, falloff, point, normal)
  return top, n, total


@wp.func
def _sw_rank_top8(  # noqa: C901, PLR0915 (scalar top-8 heap for 0 B .local)
  lit: Lights,
  worldid: int,
  cell: int,
  first: int,
  last: int,
  k_cap: int,
  far: wp.vec3,
  point: wp.vec3,
  normal: wp.vec3,
) -> tuple[_SwTopIds, int, wp.vec3]:
  """8-slot scalar-register top-K (`5..8`, 0 B `.local`) light ranking."""
  i0 = int(-1)
  i1 = int(-1)
  i2 = int(-1)
  i3 = int(-1)
  i4 = int(-1)
  i5 = int(-1)
  i6 = int(-1)
  i7 = int(-1)
  y0 = float(0.0)
  y1 = float(0.0)
  y2 = float(0.0)
  y3 = float(0.0)
  y4 = float(0.0)
  y5 = wp.where(5 >= k_cap, 3.4e38, 0.0)
  y6 = wp.where(6 >= k_cap, 3.4e38, 0.0)
  y7 = wp.where(7 >= k_cap, 3.4e38, 0.0)
  weakest = int(0)
  weak_y = float(0.0)
  total = far
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor
  for j in range(first, last):
    li = _sw_cell_light(lit, cell, j)
    e = _sw_hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal)
    y = grading_color.luminance(e)
    if y > 0.0:
      total = total + e
      if y > weak_y:
        if weakest == 0:
          y0, i0 = y, li
        elif weakest == 1:
          y1, i1 = y, li
        elif weakest == 2:
          y2, i2 = y, li
        elif weakest == 3:
          y3, i3 = y, li
        elif weakest == 4:
          y4, i4 = y, li
        elif weakest == 5:
          y5, i5 = y, li
        elif weakest == 6:
          y6, i6 = y, li
        else:
          y7, i7 = y, li
        weakest, weak_y = 0, y0
        if y1 < weak_y:
          weakest, weak_y = 1, y1
        if y2 < weak_y:
          weakest, weak_y = 2, y2
        if y3 < weak_y:
          weakest, weak_y = 3, y3
        if y4 < weak_y:
          weakest, weak_y = 4, y4
        if y5 < weak_y:
          weakest, weak_y = 5, y5
        if y6 < weak_y:
          weakest, weak_y = 6, y6
        if y7 < weak_y:
          weakest, weak_y = 7, y7
  top = _SwTopIds(i0, i1, i2, i3, i4, i5, i6, i7)
  n = (
    wp.where(i0 >= 0, 1, 0)
    + wp.where(i1 >= 0, 1, 0)
    + wp.where(i2 >= 0, 1, 0)
    + wp.where(i3 >= 0, 1, 0)
    + wp.where(i4 >= 0, 1, 0)
    + wp.where(i5 >= 0, 1, 0)
    + wp.where(i6 >= 0, 1, 0)
    + wp.where(i7 >= 0, 1, 0)
  )
  for k in range(n):
    total = total - _sw_hot_estimate(lit, hot_row, worldid, _sw_top_light(top, k), spotted, falloff, point, normal)
  return top, n, total


@wp.func
@concrete(geo=FastSwGeo)
def _sw_light_is_exact(
  geo: SoftwareGeometry,
  lit: Lights,
  worldid: int,
  li: int,
  point: wp.vec3,
  normal: wp.vec3,
) -> bool:
  """Whether camera-ray direct lighting evaluates light `li` exactly (for `panel_emissive`
  double-count suppression under LightGrid + light_cap)."""
  cell, first, last, _far = _sw_cell_range(lit, worldid, point, normal)
  k_cap = wp.min(geo.rt.light_cap, wp.static(_SW_LIGHT_CAP_MAX))
  ranked = k_cap > 0 and (last - first) > k_cap
  hot_row = punctual.table_row(worldid, lit.hot.shape[0])
  spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
  falloff = lit.falloff_floor
  y = float(0.0)
  if ranked:
    y = grading_color.luminance(_sw_hot_estimate(lit, hot_row, worldid, li, spotted, falloff, point, normal))
  found = bool(False)
  above = int(0)
  for j in range(first, last):
    other = _sw_cell_light(lit, cell, j)
    if other == li:
      found = True
    elif ranked and above < k_cap:
      other_y = grading_color.luminance(
        _sw_hot_estimate(lit, hot_row, worldid, other, spotted, falloff, point, normal)
      )
      if other_y > y or (other_y == y and not found):
        above += 1
  return found and (not ranked or (y > 0.0 and above < k_cap))


@wp.func(inline=False)
def _sw_ellipse_slow(c: wp.vec3, v1: wp.vec3, v2: wp.vec3) -> float:
  """Register-ABI `__noinline__` wrapper around `ltc.ellipse_integral` (9 floats in, 1 float out,
  0 B stack args): isolates the 180-reg Jacobi SVD + `solve_cubic` peak from BVH traversal."""
  return ltc.ellipse_integral(c, v1, v2)


@wp.func(inline=False)
def _sw_quad_slow(p0: wp.vec3, p1: wp.vec3, p2: wp.vec3, p3: wp.vec3) -> float:
  """Register-ABI `__noinline__` wrapper around `ltc.quad_integral` (12 floats in, 1 float out,
  0 B stack args): isolates horizon-clipping & `atan2` registers from BVH traversal."""
  return ltc.quad_integral(p0, p1, p2, p3)


@wp.func(inline=True)
def _sw_ellipse_fast(c: wp.vec3, v1: wp.vec3, v2: wp.vec3) -> float:
  """Inline `SMALL_ELLIPSE` fast path (<3.6 deg bulbs, 0 function calls), delegating large
  ellipses to register-ABI `__noinline__` `_sw_ellipse_slow`."""
  n = wp.cross(v1, v2)
  c_sq = wp.dot(c, c)
  if wp.length(n) < wp.static(ltc.SMALL_ELLIPSE) * c_sq:
    c_len = wp.sqrt(wp.max(c_sq, 1.0e-30))
    return wp.abs(wp.dot(n, c)) / (wp.max(c_sq, 1.0e-30) * c_len) * wp.max(c[2] / c_len, 0.0)
  return _sw_ellipse_slow(c, v1, v2)


@wp.func(inline=True)
def _sw_ltc_mul(m: wp.vec4, v: wp.vec3) -> wp.vec3:
  """Sparse 5-FMA `M^-1 @ v` for LTC matrix `(m00, m02, m11, m20)` (`m01=m10=m12=m21=0, m22=1`)."""
  return wp.vec3(m[0] * v[0] + m[1] * v[2], m[2] * v[1], m[3] * v[0] + v[2])


@wp.func
def _sw_build_ltc_base(
  lit: Lights,
  lobes: Lobes,
  normal: wp.vec3,
  view: wp.vec3,
  nov: float,
) -> _SwLtcBase:
  """Builds the compact 13-float `_SwLtcBase` once per shading point outside the light loop."""
  b = _SwLtcBase()
  t1, t2 = ltc.view_axes(normal, view)
  b.t1 = t1
  b.t2 = t2
  scale = wp.static(float(ltc.LTC_SIZE - 1) / float(ltc.LTC_SIZE))
  bias = wp.static(0.5 / float(ltc.LTC_SIZE))
  uv = wp.vec2(lobes.perceptual_roughness * scale + bias, wp.sqrt(wp.max(1.0 - nov, 0.0)) * scale + bias)
  b.m = texture.tex2d_f4(lit.ltc_minv, uv[0], uv[1])
  mag = texture.tex2d_f2(lit.ltc_mag, uv[0], uv[1])
  f0 = lobes.f0
  f90 = lobes.f90
  spec_f = f0 * mag[0] + (f90 - f0) * mag[1]
  if lobes.has_f82_tint:
    spec_f = wp.max(spec_f - brdf.f82_dip(f0, f90, lobes.f82_tint, nov) * mag[0], wp.vec3(0.0))
  b.spec = wp.cw_mul(spec_f, lobes.energy_comp)
  return b


@functools.cache
def _make_sw_eval_area_with_base(  # noqa: C901, PLR0915 (compact 1-site LTC evaluator)
  f_bound: int, has_coat: bool, coat_normal: bool
):
  """Compact 1-site LTC area-light evaluator consuming the hoisted 13-float `_SwLtcBase`.

  Uses a single `quad_integral` + `ellipse_integral` call site shared across specular, diffuse
  (identity `(1, 0, 1, 0)`), and optional clearcoat lobes (halving `solve_cubic` code & spills).
  """
  coat_layers = (
    material.layers_of(dataclasses.replace(_SW_FAST_REFL_FEATURES, clearcoat=True, bound=f_bound)) if has_coat else None
  )
  ltc_frame_full = (
    ltc.make_frame_func(
      specular_curve=False,
      clearcoat=has_coat,
      specular_weight=True,
      anisotropy=False,
      coat_normal=True,
      coat_layer=False,
      fuzz=False,
      bound=f_bound,
    )
    if coat_normal
    else None
  )
  eval_area_full = (
    area_lib.make_eval_area_light(
      clearcoat=has_coat,
      anisotropy=False,
      coat_normal=True,
      fuzz=False,
      bound=f_bound,
    )
    if coat_normal
    else None
  )

  @wp.func
  def _sw_eval_area_with_base(  # noqa: C901, PLR0915 (1-site LTC evaluator with hoisted base)
    lit: Lights,
    light: punctual.Light,
    base_ltc: _SwLtcBase,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    window_in: float,
  ) -> wp.vec3:
    al = area_lib.area_of(light)
    if wp.static(coat_normal):
      fr = ltc_frame_full(lit, lobes, normal, view, nov)  # pyrefly: ignore[not-callable]
      return eval_area_full(al, fr, lobes, point)  # pyrefly: ignore[not-callable]
    window = window_in if window_in >= 0.0 else area_lib.range_window(al, point, normal)
    if window <= 0.0:
      return wp.vec3(0.0)
    has_diff = wp.length_sq(lobes.diffuse_color) > 0.0
    do_coat = bool(False)
    coat_m = wp.vec4(1.0, 0.0, 1.0, 0.0)
    coat_spec = float(0.0)
    if wp.static(has_coat):
      if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
        do_coat = True
        scale = wp.static(float(ltc.LTC_SIZE - 1) / float(ltc.LTC_SIZE))
        bias = wp.static(0.5 / float(ltc.LTC_SIZE))
        uvc = wp.vec2(lobes.coat_roughness * scale + bias, wp.sqrt(wp.max(1.0 - nov, 0.0)) * scale + bias)
        coat_m = texture.tex2d_f4(lit.ltc_minv, uvc[0], uvc[1])
        magc = texture.tex2d_f2(lit.ltc_mag, uvc[0], uvc[1])
        f0c = wp.static(material.COAT_F0)
        coat_spec = lobes.coat * (f0c * magc[0] + (1.0 - f0c) * magc[1])

    spec_ff = float(0.0)
    diff_ff = float(0.0)
    coat_ff = float(0.0)
    if al.shape == wp.static(area_lib.SHAPE_SPHERE):
      # Single-pass exact sphere LTC:
      # - Diffuse: exact Snyder 1996 `sphere_horizon` (0 `solve_cubic`).
      # - Specular (small sphere): exact cofactor identity matches `ltc.ellipse_integral`'s
      #   `SMALL_ELLIPSE` branch bit-for-bit without `orthonormal_basis` or `p1`/`p2` transforms.
      q_s = al.center - point
      d2_s = wp.max(wp.length_sq(q_s), 1.0e-12)
      inv_d = 1.0 / wp.sqrt(d2_s)
      q_n = wp.dot(q_s, normal)
      r2_s = al.radius * al.radius
      sin2_s = wp.min(r2_s / d2_s, 1.0)
      if has_diff:
        diff_ff = ltc.sphere_horizon(q_n * inv_d, sin2_s)
      rd2 = r2_s / wp.max(1.0 - sin2_s, 1.0e-4)
      p0 = wp.vec3(wp.dot(q_s, base_ltc.t1), wp.dot(q_s, base_ltc.t2), q_n)
      c_spec = _sw_ltc_mul(base_ltc.m, p0)
      c_sq = wp.max(wp.dot(c_spec, c_spec), 1.0e-30)
      m0 = base_ltc.m[0]
      m1 = base_ltc.m[1]
      m2 = base_ltc.m[2]
      m3 = base_ltc.m[3]
      det_core = m0 - m1 * m3
      cof_p0 = wp.vec3(m2 * (p0[0] - m3 * p0[2]), det_core * p0[1], m2 * (m0 * p0[2] - m1 * p0[0]))
      n_len_sq = wp.dot(cof_p0, cof_p0) * (rd2 * rd2 / d2_s)
      small_lim = wp.static(ltc.SMALL_ELLIPSE) * c_sq
      if n_len_sq < small_lim * small_lim and not do_coat:
        spec_ff = wp.abs(m2 * det_core) * (rd2 * d2_s * inv_d) * wp.max(c_spec[2], 0.0) / (c_sq * c_sq)
      else:
        rd = wp.sqrt(rd2)
        u_s, v_s = texture.orthonormal_basis(q_s * inv_d)
        p1 = wp.vec3(wp.dot(u_s, base_ltc.t1), wp.dot(u_s, base_ltc.t2), wp.dot(u_s, normal)) * rd
        p2 = wp.vec3(wp.dot(v_s, base_ltc.t1), wp.dot(v_s, base_ltc.t2), wp.dot(v_s, normal)) * rd
        if n_len_sq < small_lim * small_lim:
          spec_ff = wp.abs(m2 * det_core) * (rd2 * d2_s * inv_d) * wp.max(c_spec[2], 0.0) / (c_sq * c_sq)
        else:
          spec_ff = _sw_ellipse_slow(c_spec, _sw_ltc_mul(base_ltc.m, p1), _sw_ltc_mul(base_ltc.m, p2))
        if wp.static(has_coat):
          if do_coat:
            coat_ff = _sw_ellipse_fast(_sw_ltc_mul(coat_m, p0), _sw_ltc_mul(coat_m, p1), _sw_ltc_mul(coat_m, p2))
    else:
      is_quad = al.shape == wp.static(area_lib.SHAPE_RECT) or al.shape == wp.static(area_lib.SHAPE_TUBE)
      p0 = wp.vec3(0.0)
      p1 = wp.vec3(0.0)
      p2 = wp.vec3(0.0)
      p3 = wp.vec3(0.0)
      if is_quad:
        c = al.center
        u = al.axis_x * al.half[0]
        v = al.axis_y * al.half[1]
        if al.shape == wp.static(area_lib.SHAPE_TUBE):
          c, u, v = area_lib.facing_axes(al, point)
        q = c - point
        q0 = q - u - v
        q1 = q + u - v
        q2 = q + u + v
        q3 = q - u + v
        p0 = wp.vec3(wp.dot(q0, base_ltc.t1), wp.dot(q0, base_ltc.t2), wp.dot(q0, normal))
        p1 = wp.vec3(wp.dot(q1, base_ltc.t1), wp.dot(q1, base_ltc.t2), wp.dot(q1, normal))
        p2 = wp.vec3(wp.dot(q2, base_ltc.t1), wp.dot(q2, base_ltc.t2), wp.dot(q2, normal))
        p3 = wp.vec3(wp.dot(q3, base_ltc.t1), wp.dot(q3, base_ltc.t2), wp.dot(q3, normal))
      else:
        q = al.center - point
        u = al.axis_x * al.radius
        v = al.axis_y * al.radius
        p0 = wp.vec3(wp.dot(q, base_ltc.t1), wp.dot(q, base_ltc.t2), wp.dot(q, normal))
        p1 = wp.vec3(wp.dot(u, base_ltc.t1), wp.dot(u, base_ltc.t2), wp.dot(u, normal))
        p2 = wp.vec3(wp.dot(v, base_ltc.t1), wp.dot(v, base_ltc.t2), wp.dot(v, normal))
      n_sc = int(2)
      if wp.static(has_coat):
        if do_coat:
          n_sc = 3
      for sc in range(n_sc):
        if sc == 1 and not has_diff:
          continue
        m = base_ltc.m
        if sc == 1:
          m = wp.vec4(1.0, 0.0, 1.0, 0.0)
        elif sc == 2:
          m = coat_m
        if is_quad:
          ff = _sw_quad_slow(_sw_ltc_mul(m, p0), _sw_ltc_mul(m, p1), _sw_ltc_mul(m, p2), _sw_ltc_mul(m, p3))
        else:
          ff = _sw_ellipse_fast(_sw_ltc_mul(m, p0), _sw_ltc_mul(m, p1), _sw_ltc_mul(m, p2))
        if sc == 0:
          spec_ff = ff
        elif sc == 1:
          diff_ff = ff
        else:
          coat_ff = ff

    radiance = al.radiance * window
    base = wp.cw_mul(lobes.diffuse_color * diff_ff + base_ltc.spec * spec_ff, radiance)
    if wp.static(has_coat):
      coat = radiance * (coat_spec * coat_ff) if do_coat else wp.vec3(0.0)
      return coat_layers(lobes, base, coat, lobes.coat_nov, wp.vec3(0.0))  # pyrefly: ignore[not-callable]
    return base

  return _sw_eval_area_with_base


def _sw_rich_features(*, textures: bool, glass: bool = False, aniso: bool = False):
  """Builds the lean uber-variant `Features` shared by Pass 1 (`refl`/`glass`) and Pass 2."""
  shapes = _SW_FAST_MESH_SHAPES
  use_ordered = True
  base_f = _SW_FAST_TEX_FEATURES if textures else _SW_FAST_MESH_FEATURES
  switches = _SW_FAST_BASE_SWITCHES | toggles.LIGHT_PANELS
  bound = (
    (_SW_FAST_TEX_BOUND if textures else _SW_FAST_BASE_BOUND)
    | toggles.CLASS_AREA
    | toggles.CLASS_MATERIALS
    | toggles.high(
      toggles.MAT_REFLECTION
      | toggles.REFLECTION_SHADOWS
      | toggles.MAT_DIFFUSE_ROUGHNESS
      | toggles.MAT_SPECULAR_WEIGHT
    )
  )
  if glass:
    switches = switches | toggles.TRANSPARENCY | toggles.TRANSLUCENT_SHADOWS
    bound = (
      bound
      | toggles.CLASS_GLASS
      | toggles.CLASS_LAYERS
      | toggles.high(
        toggles.TRANSPARENCY | toggles.SURF_TRANSMISSIVE | toggles.TRANSLUCENT_SHADOWS | toggles.GLASS_SHAPES
      )
    )
  f = dataclasses.replace(
    base_f,
    shape_types=shapes,
    ordered_traversal=use_ordered,
    flex_materials=False,
    anisotropy=toggles.TAPS_CAPACITY if (textures and aniso) else 1,
    culling=False,
    light_cap=0,
    hit_light_cap=0,
    run_counts=False,
    area_lights=True,
    light_panels=True,
    clearcoat=True,
    coat_normal=textures,
    specular_weight=True,
    diffuse_roughness=True,
    reflection=True,
    glossy=1,
    reflection_shadows=1,
    transparency=glass,
    transmissive=glass,
    refraction=glass,
    glass_shapes=glass,
    translucent_shadows=glass,
    tinted_shadows=glass,
    switches=switches,
    bound=bound,
  )
  return f, shapes, use_ordered


def _sw_make_trace_pair(*, shapes: tuple[int, ...], use_ordered: bool, lean_shared: bool):
  """Returns `(closest, any_hit)` widened software BVH queries."""
  if lean_shared:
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
  return query.widen(closest_fn), query.widen(any_fn)


@functools.cache
def make_sw_fast_pbr_refl(  # noqa: C901, PLR0915 (Pass 1 zero-reflection primary kernel factory)
  *,
  textures: bool = True,
  aniso: bool = False,
) -> wp.Kernel:
  """Cached factory for Pass 1 (`sw_fast_pbr_refl*`): 3-variant uber specialization (`notex` /
  `tex` / `tex_aniso`) with hoisted 13-float `_SwLtcBase`, runtime LightGrid + `light_cap` up to 8,
  hard/soft shadow split, and compacted reflection queue emission."""
  _record_sw_fast_compile()
  use_aniso = textures and aniso
  if textures and not use_aniso:
    k_name = "sw_fast_pbr_refl"
  elif textures:
    k_name = "sw_fast_pbr_refl_aniso"
  else:
    k_name = "sw_fast_pbr_refl_notex"

  f, shapes, use_ordered = _sw_rich_features(textures=textures, glass=False, aniso=use_aniso)
  closest, any_hit = _sw_make_trace_pair(shapes=shapes, use_ordered=use_ordered, lean_shared=False)
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, dist_cone = primary.make_camera_rays(primary.DISTORTION)
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  deferred_layered = ambient.make_deferred_layered_ambient(f)
  prepare_dominant = reflections.make_prepare_dominant_ray(anisotropy=False, bound=f.bound)
  write_hit = first_hit.make_write_hit(f)
  bg_fn = make_background(f)
  bsdf_eval = lighting.make_bsdf_eval(f)
  eval_area_base = _make_sw_eval_area_with_base(f.bound, True, textures)
  relative_emission = material.make_relative_emission(f)
  display_fn = make_display(graded=False)
  mod_opts = _sw_fast_module_options()

  @wp.func
  @concrete(geo=FastSwGeo)
  def _eval_direct_hard(  # noqa: C901, PLR0915 (scoped direct lighting with hoisted _SwLtcBase)
    geo: SoftwareGeometry,
    lit: Lights,
    env: EnvironmentArrays,
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    sh_origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    world_exp: float,
    head_dir: wp.vec3,
  ) -> wp.vec3:
    """Primary direct lighting: runtime LightGrid/cap + hoisted `_SwLtcBase` + hard shadows."""
    p = env.params
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    area_on = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    head_on = (
      (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
      and p.headlight_intensity > 0.0
      and wp.length_sq(p.headlight_color) > 0.0
    )

    direct = wp.vec3(0.0)
    cell, loop_start, loop_end, far = _sw_cell_range(lit, worldid, point, normal)
    use_top = bool(False)
    top = _SwTopIds(-1)
    rem_irrad = far
    k_cap = wp.min(geo.rt.light_cap, wp.static(_SW_LIGHT_CAP_MAX))
    if k_cap > 0 and (loop_end - loop_start) > k_cap:
      if k_cap <= 4:
        top, n_top, rem = _sw_rank_top4(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      else:
        top, n_top, rem = _sw_rank_top8(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      rem_irrad = rem
      use_top = True
      loop_start = 0
      loop_end = n_top
    has_rem = use_top or cell != -1
    track_vis = has_rem and shadowed
    shad_sum = wp.vec3(0.0)
    unsh_sum = wp.vec3(0.0)

    if head_on:
      h_light = punctual.headlight(p.headlight_color, p.headlight_intensity / world_exp, head_dir)
      hl, _hd, hscale = punctual.eval_light(h_light, False, point, lit.falloff_floor)
      hnol = wp.dot(normal, hl)
      if hnol > 0.0 and wp.length_sq(hscale) > 0.0:
        direct += bsdf_eval(lobes, normal, view, nov, hl, hnol, hscale, 0.0)

    has_ltc = bool(False)
    base_ltc = _SwLtcBase()
    for idx in range(loop_start, loop_end):
      li = _sw_top_light(top, idx) if use_top else _sw_cell_light(lit, cell, idx)
      light = punctual.fetch(lit, worldid, li)
      if not light.active:
        continue
      c = wp.vec3(0.0)
      need_sh = False
      sh_dir = wp.vec3(0.0)
      sh_dist = float(0.0)
      did_area = False
      if area_on and light.shape != wp.static(area_lib.SHAPE_NONE):
        did_area = True
        al = area_lib.area_of(light)
        win = area_lib.range_window(al, point, normal)
        if win <= 0.0:
          continue
        if track_vis and light.cast_shadow:
          if not wp.static(textures) and not has_ltc:
            base_ltc = _sw_build_ltc_base(lit, lobes, normal, view, nov)
            has_ltc = True
          c_area = eval_area_base(lit, light, base_ltc, lobes, point, normal, view, nov, win)
          if wp.length_sq(c_area) == 0.0:
            continue
          unsh_sum += c_area
          to_target = light.pos - sh_origin
          d = wp.length(to_target)
          if d > 0.0:
            if wp.dot(to_target, normal) <= 0.0:
              to_target = area_lib.horizon_fallback_point(al, normal) - sh_origin
              d = wp.length(to_target)
            if (
              d > 0.0
              and wp.dot(to_target, normal) > 0.0
              and any_hit(geo, worldid, sh_origin, to_target / d, d * wp.static(area_lib.SHADOW_END))
            ):
              continue
          direct += c_area
          shad_sum += c_area
          continue
        if shadowed and light.cast_shadow:
          to_target = light.pos - sh_origin
          d = wp.length(to_target)
          if d > 0.0:
            if wp.dot(to_target, normal) <= 0.0:
              to_target = area_lib.horizon_fallback_point(al, normal) - sh_origin
              d = wp.length(to_target)
            if (
              d > 0.0
              and wp.dot(to_target, normal) > 0.0
              and any_hit(geo, worldid, sh_origin, to_target / d, d * wp.static(area_lib.SHADOW_END))
            ):
              continue
        if not wp.static(textures) and not has_ltc:
          base_ltc = _sw_build_ltc_base(lit, lobes, normal, view, nov)
          has_ltc = True
        direct += eval_area_base(lit, light, base_ltc, lobes, point, normal, view, nov, win)
        continue
      if not did_area:
        l, dist, scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
        if wp.length_sq(scale) == 0.0:
          continue
        nol = wp.dot(normal, l)
        if nol <= 0.0:
          continue
        widen = light_evaluators.source_widening(light, dist)
        c = bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen)
        if wp.length_sq(c) == 0.0:
          continue
        if track_vis and light.cast_shadow:
          unsh_sum += c
        if shadowed and light.cast_shadow:
          if light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
            need_sh = True
            sh_dir = l
            sh_dist = wp.static(UNBOUNDED_SHADOW_DIST)
          else:
            sh_dir, sh_dist = _finite_shadow_ray(light, sh_origin, l)
            need_sh = sh_dist > 0.0
      if not need_sh or not any_hit(geo, worldid, sh_origin, sh_dir, sh_dist):
        direct += c
        if track_vis and light.cast_shadow:
          shad_sum += c
    if has_rem:
      rem_rad = _sw_far_remainder(rem_irrad, lobes)
      if shadowed:
        rem_rad = rem_rad * shadow_budget.visible_share(shad_sum, unsh_sum)
      direct += rem_rad
    return direct

  @wp.func(inline=True)
  @concrete(geo=FastSwGeo)
  def _sw_soft_sample_opaque(
    geo: SoftwareGeometry,
    worldid: int,
    area_on: bool,
    is_area: bool,
    is_dir: bool,
    light: punctual.Light,
    al: area_lib.AreaLight,
    sh_origin: wp.vec3,
    normal: wp.vec3,
    l_dir: wp.vec3,
    u0: float,
    u1: float,
    hit_cone: float,
  ) -> tuple[wp.vec3, float, float, float]:
    """Traces one blue-noise opaque blocker-distance shadow ray for `shadows.filter="penumbra"`."""
    do_r, r_dir, r_max_d, d_lit, r_l, ray_w = shadow_penumbra.soft_sample_ray(
      area_on, is_area, is_dir, light, al, sh_origin, normal, l_dir, u0, u1
    )
    if ray_w <= 0.0:
      return wp.vec3(0.0), 0.0, 0.0, 0.0
    vis_k = wp.vec3(1.0)
    t_blk = float(-1.0)
    if do_r and any_hit(geo, worldid, sh_origin, r_dir, r_max_d):
      vis_k = wp.vec3(0.0)
      hb = closest(geo, worldid, sh_origin, r_dir, r_max_d)
      if hb.instance_id != -1:
        if hb.instance_id == wp.static(FLEX_HIT) or (geo.instance_twosided[hb.instance_id] & wp.static(NO_SHADOW)) == 0:
          t_blk = hb.dist
    pen_px, occ_w = shadow_penumbra.penumbra_px(vis_k, t_blk, is_dir, d_lit, r_l, hit_cone)
    return vis_k * ray_w, ray_w, pen_px, occ_w

  @wp.func
  @concrete(geo=FastSwGeo)
  def _eval_direct_soft(  # noqa: C901, PLR0915 (scoped soft-shadow + penumbra direct lighting)
    geo: SoftwareGeometry,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    disp: FastSwDispatch,
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    sh_origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    world_exp: float,
    head_dir: wp.vec3,
    sh_seed: int,
    sh_stream: int,
    px: int,
    py: int,
    tframe: int,
    hit_cone: float,
    hit_dist: float,
    adr: int,
    write_soft: bool,
  ) -> wp.vec3:
    """Primary direct lighting with hoisted `_SwLtcBase` + inline soft/penumbra shadows."""
    p = env.params
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    area_on = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    head_on = (
      (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
      and p.headlight_intensity > 0.0
      and wp.length_sq(p.headlight_color) > 0.0
    )
    filt_on = write_soft and disp.soft_filter != 0
    soft_acc = wp.vec3(0.0)
    soft_unsh = wp.vec3(0.0)
    pen_num = float(0.0)
    pen_w_sum = float(0.0)
    any_soft = bool(False)
    saw_lit = bool(False)
    saw_dark = bool(False)

    direct = wp.vec3(0.0)
    cell, loop_start, loop_end, far = _sw_cell_range(lit, worldid, point, normal)
    use_top = bool(False)
    top = _SwTopIds(-1)
    rem_irrad = far
    k_cap = wp.min(geo.rt.light_cap, wp.static(_SW_LIGHT_CAP_MAX))
    if k_cap > 0 and (loop_end - loop_start) > k_cap:
      if k_cap <= 4:
        top, n_top, rem = _sw_rank_top4(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      else:
        top, n_top, rem = _sw_rank_top8(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      rem_irrad = rem
      use_top = True
      loop_start = 0
      loop_end = n_top
    has_rem = use_top or cell != -1
    track_vis = has_rem and shadowed
    shad_sum = wp.vec3(0.0)
    unsh_sum = wp.vec3(0.0)

    if head_on:
      h_light = punctual.headlight(p.headlight_color, p.headlight_intensity / world_exp, head_dir)
      hl, _hd, hscale = punctual.eval_light(h_light, False, point, lit.falloff_floor)
      hnol = wp.dot(normal, hl)
      if hnol > 0.0 and wp.length_sq(hscale) > 0.0:
        direct += bsdf_eval(lobes, normal, view, nov, hl, hnol, hscale, 0.0)

    has_ltc = bool(False)
    base_ltc = _SwLtcBase()
    for idx in range(loop_start, loop_end):
      li = _sw_top_light(top, idx) if use_top else _sw_cell_light(lit, cell, idx)
      light = punctual.fetch(lit, worldid, li)
      if not light.active:
        continue
      c = wp.vec3(0.0)
      did_area = False
      if area_on and light.shape != wp.static(area_lib.SHAPE_NONE):
        did_area = True
        if not wp.static(textures) and not has_ltc:
          base_ltc = _sw_build_ltc_base(lit, lobes, normal, view, nov)
          has_ltc = True
        c = eval_area_base(lit, light, base_ltc, lobes, point, normal, view, nov, -1.0)
        if wp.length_sq(c) == 0.0:
          continue
        if shadowed and light.cast_shadow:
          if track_vis:
            unsh_sum += c
          al = area_lib.area_of(light)
          contrib = wp.vec3(0.0)
          if filt_on:
            u0, u1 = shadow_penumbra.ign_blue_noise_uv(px, py, li, tframe)
            c_lum = wp.max(grading_color.luminance(c), 1.0e-6)
            vis_w, w_tot, pen1, occ1 = _sw_soft_sample_opaque(
              geo, worldid, True, True, False, light, al, sh_origin, normal, wp.vec3(0.0), u0, u1, hit_cone
            )
            if occ1 > 0.001:
              pw1 = c_lum * occ1
              pen_num += pen1 * pw1
              pen_w_sum += pw1
            if disp.soft_filter == 2:
              u0s = u0 + 0.5
              u1s = u1 + 0.5
              vis_w2, w2, pen2, occ2 = _sw_soft_sample_opaque(
                geo,
                worldid,
                True,
                True,
                False,
                light,
                al,
                sh_origin,
                normal,
                wp.vec3(0.0),
                u0s - wp.floor(u0s),
                u1s - wp.floor(u1s),
                hit_cone,
              )
              if occ2 > 0.001:
                pw2 = c_lum * occ2
                pen_num += pen2 * pw2
                pen_w_sum += pw2
              vis_w += vis_w2
              w_tot += w2
            if w_tot > 0.0:
              vis_v = vis_w * (1.0 / w_tot)
            else:
              to_fb = area_lib.horizon_fallback_point(al, normal) - sh_origin
              d_fb = wp.length(to_fb)
              if d_fb > 1.0e-6 and wp.dot(to_fb, normal) > 0.0 and any_hit(
                geo, worldid, sh_origin, to_fb / d_fb, d_fb * wp.static(area_lib.SHADOW_END)
              ):
                vis_v = wp.vec3(0.0)
              else:
                vis_v = wp.vec3(1.0)
            vis_hi = wp.max(vis_v[0], wp.max(vis_v[1], vis_v[2]))
            any_soft = True
            if vis_hi < 0.999:
              saw_dark = True
            if vis_hi > 0.001:
              saw_lit = True
            contrib = wp.cw_mul(c, vis_v)
            soft_acc += contrib
            soft_unsh += c
          else:
            ns_sh = wp.max(geo.rt.shadow_samples, 1)
            if ns_sh == 1:
              to_target = al.center - sh_origin
              d = wp.length(to_target)
              if d > 0.0 and wp.dot(to_target, normal) <= 0.0:
                to_target = area_lib.horizon_fallback_point(al, normal) - sh_origin
                d = wp.length(to_target)
              if (
                d <= 0.0
                or wp.dot(to_target, normal) <= 0.0
                or not any_hit(geo, worldid, sh_origin, to_target / d, d * wp.static(area_lib.SHADOW_END))
              ):
                contrib = c
            else:
              pat = area_lib.pattern_of(sh_seed, sh_stream, lit.nlight, li, ns_sh)
              is_rect = al.shape == wp.static(area_lib.SHAPE_RECT)
              base_v = al.center - sh_origin
              r_ax = al.axis_x * al.half[0]
              r_ay = al.axis_y * al.half[1]
              d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
              vis = float(0.0)
              w_sum = float(0.0)
              for s_i in range(ns_sh):
                u_s = area_lib.pattern_point(pat, s_i)
                to_t = (
                  base_v + r_ax * (2.0 * u_s[0] - 1.0) + r_ay * (2.0 * u_s[1] - 1.0)
                  if is_rect
                  else area_lib.sample_curved(al, sh_origin, u_s) - sh_origin
                )
                d2 = wp.dot(to_t, to_t)
                if d2 <= 0.0:
                  vis += 1.0
                  w_sum += 1.0
                else:
                  d = wp.sqrt(d2)
                  r_dir = to_t / d
                  cos_r = wp.dot(r_dir, normal)
                  if cos_r > 0.0:
                    ray_w = cos_r
                    if is_rect:
                      s_d = d2_ref / wp.max(d2, 1.0e-12)
                      ray_w = cos_r * s_d * wp.sqrt(s_d)
                    w_sum += ray_w
                    if not any_hit(geo, worldid, sh_origin, r_dir, d * wp.static(area_lib.SHADOW_END)):
                      vis += ray_w
              if w_sum > 0.0:
                contrib = c * (vis / w_sum)
              else:
                to_fb = area_lib.horizon_fallback_point(al, normal) - sh_origin
                d_fb = wp.length(to_fb)
                if d_fb <= 0.0 or wp.dot(to_fb, normal) <= 0.0:
                  contrib = c
                elif not any_hit(geo, worldid, sh_origin, to_fb / d_fb, d_fb * wp.static(area_lib.SHADOW_END)):
                  contrib = c
          direct += contrib
          if track_vis:
            shad_sum += contrib
        else:
          direct += c
      if not did_area:
        l, dist, scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
        if wp.length_sq(scale) == 0.0:
          continue
        nol = wp.dot(normal, l)
        if nol <= 0.0:
          continue
        widen = light_evaluators.source_widening(light, dist)
        c = bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen)
        if wp.length_sq(c) == 0.0:
          continue
        if shadowed and light.cast_shadow:
          if track_vis:
            unsh_sum += c
          contrib = wp.vec3(0.0)
          is_dir_p = light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
          is_soft_p = filt_on and (
            (is_dir_p and geo.rt.sun_disc != 0 and light.radius > 0.0) or ((not is_dir_p) and light.radius > 0.0)
          )
          if is_soft_p:
            u0, u1 = shadow_penumbra.ign_blue_noise_uv(px, py, li, tframe)
            c_lum = wp.max(grading_color.luminance(c), 1.0e-6)
            empty_al = area_lib.AreaLight()
            vis_w, w_tot, pen1, occ1 = _sw_soft_sample_opaque(
              geo, worldid, False, False, is_dir_p, light, empty_al, sh_origin, normal, l, u0, u1, hit_cone
            )
            if occ1 > 0.001:
              pw1 = c_lum * occ1
              pen_num += pen1 * pw1
              pen_w_sum += pw1
            if disp.soft_filter == 2:
              u0s = u0 + 0.5
              u1s = u1 + 0.5
              vis_w2, w2, pen2, occ2 = _sw_soft_sample_opaque(
                geo,
                worldid,
                False,
                False,
                is_dir_p,
                light,
                empty_al,
                sh_origin,
                normal,
                l,
                u0s - wp.floor(u0s),
                u1s - wp.floor(u1s),
                hit_cone,
              )
              if occ2 > 0.001:
                pw2 = c_lum * occ2
                pen_num += pen2 * pw2
                pen_w_sum += pw2
              vis_w += vis_w2
              w_tot += w2
            vis_v = vis_w * (1.0 / w_tot) if w_tot > 0.0 else wp.vec3(1.0)
            vis_hi = wp.max(vis_v[0], wp.max(vis_v[1], vis_v[2]))
            any_soft = True
            if vis_hi < 0.999:
              saw_dark = True
            if vis_hi > 0.001:
              saw_lit = True
            contrib = wp.cw_mul(c, vis_v)
            soft_acc += contrib
            soft_unsh += c
          elif is_dir_p:
            ns_sh = wp.max(geo.rt.shadow_samples, 1)
            if geo.rt.sun_disc != 0 and light.radius > 0.0:
              t1_s, t2_s = texture.orthonormal_basis(l)
              one_m_cos = 1.0 - wp.cos(light.radius)
              pat = area_lib.pattern_of(sh_seed, sh_stream, lit.nlight, li, ns_sh)
              vis = float(0.0)
              for s_i in range(ns_sh):
                u_s = area_lib.pattern_point(pat, s_i)
                if ns_sh == 1:
                  u_s = wp.vec2(0.0)
                cos_t = 1.0 - u_s[0] * one_m_cos
                sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
                phi = wp.static(2.0 * wp.pi) * u_s[1]
                sh_d = l * cos_t + (t1_s * wp.cos(phi) + t2_s * wp.sin(phi)) * sin_t
                if wp.dot(sh_d, normal) > 0.0 and not any_hit(
                  geo, worldid, sh_origin, sh_d, wp.static(UNBOUNDED_SHADOW_DIST)
                ):
                  vis += 1.0
              contrib = c * (vis / float(ns_sh))
            elif not any_hit(geo, worldid, sh_origin, l, wp.static(UNBOUNDED_SHADOW_DIST)):
              contrib = c
          elif geo.rt.shadow_samples > 1 and light.radius > 0.0:
            ns_sh = geo.rt.shadow_samples
            axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l)
            t1_s, t2_s = texture.orthonormal_basis(axis)
            pat = area_lib.pattern_of(sh_seed, sh_stream, lit.nlight, li, ns_sh)
            vis = float(0.0)
            for s_i in range(ns_sh):
              u_s = area_lib.pattern_point(pat, s_i)
              r_s = light.radius * wp.sqrt(u_s[0])
              phi = wp.static(2.0 * wp.pi) * u_s[1]
              to_t = light.pos + (t1_s * wp.cos(phi) + t2_s * wp.sin(phi)) * r_s - sh_origin
              d = wp.length(to_t)
              if d <= 0.0 or not any_hit(geo, worldid, sh_origin, to_t / d, d * wp.static(area_lib.SHADOW_END)):
                vis += 1.0
            contrib = c * (vis / float(ns_sh))
          else:
            sh_dir, sh_dist = _finite_shadow_ray(light, sh_origin, l)
            if sh_dist <= 0.0 or not any_hit(geo, worldid, sh_origin, sh_dir, sh_dist):
              contrib = c
          direct += contrib
          if track_vis:
            shad_sum += contrib
        else:
          direct += c
    if has_rem:
      rem_rad = _sw_far_remainder(rem_irrad, lobes)
      if shadowed:
        rem_rad = rem_rad * shadow_budget.visible_share(shad_sum, unsh_sum)
      direct += rem_rad
    if filt_on:
      st_s = int(0)
      if any_soft:
        if saw_lit and saw_dark:
          st_s = 3
        elif saw_lit:
          st_s = 1
        else:
          st_s = 2
      pen_out = wp.where(pen_w_sum > 1.0e-9, pen_num / wp.max(pen_w_sum, 1.0e-9), 0.0)
      _sw_store_soft_buf(cams, disp, worldid, adr, soft_acc, soft_unsh, pen_out, hit_dist, normal, st_s)
    return direct

  @wp.kernel(
    name=k_name,
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=SW_FAST_MAX_REGISTERS,
    module_options=mod_opts,
  )
  @concrete(geo=FastSwGeo)
  def sw_fast_pbr_refl(  # noqa: C901, PLR0915 (Pass 1 zero-reflection primary inline kernel)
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
    accum_hdr: wp.array1d[wp.vec3],
    accum_cov: wp.array1d[wp.float32],
    rq: SwReflQueue,
  ):
    """Pass 1 inline primary shader: matte/sky pixels finish immediately; reflective pixels emit
    a compacted entry into `rq` for Pass 2 (`sw_fast_pbr_refl_bounce*`)."""
    slot = start_offset + wp.tid()
    n_aa = wp.max(disp.spp, 1)
    is_multi = n_aa > 1
    want_rich = out_on(out.bits, wp.static(OUT_RICH_AOVS))
    if is_multi:
      if slot >= disp.total_threads * n_aa * n_aa:
        return
      worldid, pix, sub, sx, sy = _decode_sample_slot(cams, out, disp, slot, want_rich)
    else:
      if slot >= disp.total_threads:
        return
      worldid, pix = _decode_pixel_slot(cams, out, disp, slot, want_rich)
      sub = 0
      sx = 0
      sy = 0
    if worldid < 0:
      return
    if is_multi and not pix.want_rgb and sub > 0:
      return
    if not is_multi:
      pix = _sw_apply_taa_jitter(cams, disp, worldid, pix)

    is_dist = disp.cam_model == wp.static(CAM_DISTORTION)
    if is_multi:
      if sub == 0 and disp.centred == 0 and pix.want_rgb and out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG)):
        if is_dist:
          co, cd, cm, cax = dist_ray(cams, pix, 1, 0, 0)
        else:
          co, cd, cm, cax = pinhole_ray(cams, pix, 1, 0, 0)
        ch = closest(geo, worldid, co, cd, cm)
        primary.write_geometry(out, worldid, pix, ch, cax)

    if is_multi and not (sub == 0 and (disp.centred != 0 or not pix.want_rgb)):
      sd, rx, ry = n_aa, sx, sy
    else:
      sd, rx, ry = 1, 0, 0

    if is_dist:
      origin, direction, max_dist, depth_axis = dist_ray(cams, pix, sd, rx, ry)
      pixel_spread, pixel_width = dist_cone(cams, pix)
    else:
      origin, direction, max_dist, depth_axis = pinhole_ray(cams, pix, sd, rx, ry)
      pixel_spread, pixel_width = pinhole_cone(cams, pix)

    if is_multi and sub > 0:
      inv_aa = 1.0 / float(n_aa)
      prim_spread = pixel_spread * inv_aa
      prim_width = pixel_width * inv_aa
    else:
      prim_spread = pixel_spread
      prim_width = pixel_width

    adr = camera.buffer_index(pix)
    if not is_multi:
      _sw_clear_soft_buf(cams, disp, worldid, adr)
    head_dir = camera.headlight_dir(pix)
    use_soft_sh = geo.rt.shadow_samples > 1 or geo.rt.sun_disc != 0
    sh_seed = int(0)
    sh_stream = int(0)
    if use_soft_sh:
      sh_seed, sh_stream = _sw_shadow_seed_stream(cams, disp, worldid, pix, sub)
    p = env.params

    # Primary ray trace (ZERO reflection state live across BVH traversal!).
    hit = closest(geo, worldid, origin, direction, max_dist)
    if not is_multi:
      _sw_store_primary_vis(cams, disp, worldid, adr, hit)
    if sub == 0:
      if (not is_multi or disp.centred != 0 or not pix.want_rgb) and out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG)):
        primary.write_geometry(out, worldid, pix, hit, depth_axis)
      if want_rich:
        write_hit(geo, out, worldid, adr, hit, origin, direction)
      if not pix.want_rgb:
        if want_rich:
          if hit.instance_id == -1:
            _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
          else:
            pt_a = origin + direction * hit.dist
            cn_a = prim_width + prim_spread * hit.dist
            sf_a, nm_a = eval_surface(geo, mats, worldid, hit, pt_a, direction, cn_a)
            em_a = emission_radiance(
              sf_a.emissive, exposure_at(env.exposure, worldid), relative_emission(p.relative_emission, sf_a)
            )
            _write_rich_surface_aovs(
              out, worldid, adr, sf_a.base_color, nm_a, sf_a.perceptual_roughness, sf_a.metallic, em_a
            )
        return

    if lit.nvisible > 0:
      vl_lim = wp.where(hit.instance_id == -1, max_dist, hit.dist)
      s_res = visible_lights.closest(lit.lights, lit.visible, lit.nvisible, worldid, origin, direction, vl_lim)
      if s_res[3] > 0.0:
        if not is_multi:
          _sw_clear_soft_buf(cams, disp, worldid, adr)
        vl_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
        if want_rich and sub == 0:
          _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, vl_rad)
        if is_multi:
          acc_idx = worldid * disp.npix_world + adr
          _atomic_add_vec3(accum_hdr, acc_idx, vl_rad)
          if out_on(out.bits, wp.static(OUT_ALPHA)):
            _atomic_add_f32(accum_cov, acc_idx, 1.0)
          return
        if out_on(out.bits, wp.static(OUT_HDR)):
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
        return

    if hit.instance_id == -1:
      if not is_multi:
        _sw_clear_soft_buf(cams, disp, worldid, adr)
      if want_rich and sub == 0:
        _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
      rad = bg_fn(env, p, worldid, direction, prim_spread, True)
      if is_multi:
        _atomic_add_vec3(accum_hdr, worldid * disp.npix_world + adr, rad)
        return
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
        write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 0.0, 1.0))
      elif out_on(out.bits, wp.static(OUT_ALPHA)):
        alpha = display_coverage(out, 0.0, 1.0)
        u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      return

    # Primary hit shading.
    point = origin + direction * hit.dist
    cone = prim_width + prim_spread * hit.dist
    surf, normal = eval_surface(geo, mats, worldid, hit, point, direction, cone)
    view = -direction
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    world_exp = exposure_at(env.exposure, worldid)

    emissive_val = surf.emissive
    if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
      emissive_val = coat_emission(lobes, emissive_val)
    rad = emission_radiance(emissive_val, world_exp, relative_emission(p.relative_emission, surf))
    if want_rich and sub == 0:
      _write_rich_surface_aovs(out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, rad)

    if use_soft_sh or ((not is_multi) and disp.soft_filter != 0):
      tframe_s = _sw_soft_tframe(cams, disp, worldid) if ((not is_multi) and disp.soft_filter != 0) else 0
      rad += _eval_direct_soft(
        geo,
        lit,
        cams,
        env,
        disp,
        worldid,
        lobes,
        point,
        normal,
        surf.origin,
        view,
        nov,
        world_exp,
        head_dir,
        sh_seed,
        sh_stream,
        pix.px,
        pix.py,
        tframe_s,
        cone,
        hit.dist,
        adr,
        not is_multi,
      )
    else:
      rad += _eval_direct_hard(
        geo, lit, env, worldid, lobes, point, normal, surf.origin, view, nov, world_exp, head_dir
      )

    ao_micro = surf.occlusion
    mbao = (p.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
    fill, irradiance, probes, _sky0 = diffuse_ambient(
      env, worldid, point, surf.ambient_normal, surf.outward, wp.where(mbao, 1.0, ao_micro)
    )
    if mbao:
      irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
    specular, unoccluded = lobe_ambient(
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
      prim_spread,
    )
    bw, bdir, bspr = prepare_dominant(p, lobes, surf.outward, normal, view, prim_spread, 0, 0)
    if bw > 0.0:
      bw = refl_fade.smooth_reflection_weight(
        bw,
        lobes.perceptual_roughness,
        p.reflection_max_roughness,
        p.reflection_fade_roughness,
        wp.dot(bdir, surf.outward),
      )
    bshown = float(0.0)
    if bw > 0.0:
      bshown = ambient.specular_occlusion(nov, ao_micro, lobes.alpha) * bw
      specular = specular * (1.0 - bw)
    h_base = float(1.0)
    if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
      h_base = ambient.horizon_fade(view, normal, surf.outward)
      specular = specular * h_base
    base = base_ambient(lobes, nov, irradiance, specular)
    base_spec_gain = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp) * (bshown * h_base)

    indirect = base
    base_weight = base_spec_gain if bw > 0.0 else wp.vec3(0.0)
    coat_dir = wp.vec3(0.0)
    coat_spread = float(0.0)
    coat_open = wp.vec3(0.0)
    coat_weight = wp.vec3(0.0)
    if (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0:
      cw = float(0.0)
      if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
        cn = lobes.coat_normal if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0 else normal
        cw, cdir, cspr = reflections.prepare_coat_ray(p, lobes, surf.outward, cn, view, prim_spread)
        if cw > 0.0:
          cw = refl_fade.smooth_reflection_weight(
            cw,
            lobes.coat_roughness,
            p.reflection_max_roughness,
            p.reflection_fade_roughness,
            wp.dot(cdir, surf.outward),
          )
        if cw > 0.0:
          coat_dir = cdir
          coat_spread = cspr
      indirect, b_wt, c_open, c_wt = deferred_layered(
        env, worldid, lobes, surf, point, normal, view, nov, fill, probes, prim_spread, base, base_spec_gain, cw
      )
      base_weight = b_wt if bw > 0.0 else wp.vec3(0.0)
      coat_open = c_open
      coat_weight = c_wt if cw > 0.0 else wp.vec3(0.0)
    rad += indirect

    need_refl = wp.length_sq(base_weight) > 0.0 or wp.length_sq(coat_weight) > 0.0

    if need_refl:
      slot_q = wp.atomic_add(rq.count, 0, 1)
      if slot_q < rq.capacity:
        rq.worldid[slot_q] = worldid
        rq.adr[slot_q] = adr
        rq.cam_lens[slot_q] = wp.vec3i(pix.camid, pix.lens.adr, pix.width * pix.height)
        rq.prim_rad[slot_q] = rad
        rq.refl_origin[slot_q] = surf.origin
        if slot_q < rq.prim_point.shape[0]:
          rq.prim_point[slot_q] = point
          rq.prim_normal[slot_q] = pack_unit(normal)
        rq.head_dir[slot_q] = pack_unit(head_dir)
        rq.cone_spread[slot_q] = wp.vec2(cone, bspr)
        rq.ray_dir[slot_q] = bdir
        rq.open_rgb[slot_q] = unoccluded
        rq.weight[slot_q] = base_weight
        if slot_q < rq.coat_weight.shape[0]:
          rq.coat_dir[slot_q] = coat_dir
          rq.coat_spread[slot_q] = coat_spread
          rq.coat_open[slot_q] = coat_open
          rq.coat_weight[slot_q] = coat_weight
        if is_multi:
          acc_idx = worldid * disp.npix_world + adr
          _atomic_add_vec3(accum_hdr, acc_idx, rad)
          if out_on(out.bits, wp.static(OUT_ALPHA)):
            _atomic_add_f32(accum_cov, acc_idx, 1.0)
        return
      rad += wp.cw_mul(unoccluded, base_weight) + wp.cw_mul(coat_open, coat_weight)

    if is_multi:
      acc_idx = worldid * disp.npix_world + adr
      _atomic_add_vec3(accum_hdr, acc_idx, rad)
      if out_on(out.bits, wp.static(OUT_ALPHA)):
        _atomic_add_f32(accum_cov, acc_idx, 1.0)
      return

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
        world_exp * pix.lens.exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, 1.0, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, 1.0, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return sw_fast_pbr_refl


@functools.cache
def make_sw_fast_pbr_refl_bounce(  # noqa: C901, PLR0915 (Pass 2 coherent compacted reflection bounce factory)
  *,
  textures: bool = True,
  glass: bool = False,
) -> wp.Kernel:
  """Cached factory for Pass 2 (`sw_fast_pbr_refl_bounce*`): 3-variant uber specialization
  (`notex` / `tex` / `glass`) shared by `sw_fast_pbr_refl*` and `sw_fast_pbr_glass*`."""
  _record_sw_fast_compile()
  if glass:
    k_name = "sw_fast_pbr_refl_bounce_glass"
  elif textures:
    k_name = "sw_fast_pbr_refl_bounce"
  else:
    k_name = "sw_fast_pbr_refl_bounce_notex"

  f, shapes, use_ordered = _sw_rich_features(textures=textures, glass=glass, aniso=False)
  closest, any_hit = _sw_make_trace_pair(shapes=shapes, use_ordered=use_ordered, lean_shared=False)
  shadow_fn = (
    query.widen(
      query.make_shadow(
        types=shapes,
        trees=_SW_FAST_TREES,
        cull_backfaces=True,
        two_sided=True,
        counted=False,
        alpha=None,
        switches=toggles.BACKFACE_CULLING,
        bound=toggles.GEO_ALL | toggles.SCENE_TWO_SIDED,
        world_optics=False,
        switch_translucent=True,
      )
    )
    if glass
    else None
  )
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  layered_ambient = ambient.make_layered_ambient(f)
  bsdf_eval = lighting.make_bsdf_eval(f)
  eval_area_base = _make_sw_eval_area_with_base(f.bound, True, textures)
  relative_emission = material.make_relative_emission(f)
  display_fn = make_display(graded=False)
  mod_opts = _sw_fast_module_options()

  @wp.func
  @concrete(geo=FastSwGeo)
  def _shade_bounce_ray(  # noqa: C901, PLR0915 (scoped single reflection ray trace + shade)
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    worldid: int,
    refl_org: wp.vec3,
    refl_dir: wp.vec3,
    prim_cone: float,
    refl_spread: float,
    open_rgb: wp.vec3,
    prim_point: wp.vec3,
    prim_normal: wp.vec3,
    head_dir: wp.vec3,
  ) -> wp.vec3:
    """Traces and shades one reflection ray."""
    hit = closest(geo, worldid, refl_org, refl_dir, float(MJ_MAXVAL))
    if hit.instance_id == -1:
      return open_rgb
    p = env.params
    point = refl_org + refl_dir * hit.dist
    cone = prim_cone + refl_spread * hit.dist
    surf, normal = eval_surface(geo, mats, worldid, hit, point, refl_dir, cone)
    view = -refl_dir
    nov = wp.max(wp.dot(normal, view), 1.0e-4)
    lobes = shading_lobes(env.dfg_lut, surf, nov)
    world_exp = exposure_at(env.exposure, worldid)

    emissive_val = surf.emissive
    if (
      (lit.bits & wp.static(toggles.CLASS_AREA)) != 0
      and (p.rt.flags & wp.static(toggles.LIGHT_PANELS)) != 0
      and emissive_val[0] + emissive_val[1] + emissive_val[2] > 0.0
      and hit.instance_id >= 0
      and hit.instance_id < mats.instance_emitter_light.shape[0]
    ):
      eli = mats.instance_emitter_light[hit.instance_id]
      if eli >= 0:
        panel = punctual.fetch(lit, worldid, eli)
        if (
          panel.active
          and wp.dot(prim_point - panel.pos, panel.dir) > 0.0
          and _sw_light_is_exact(geo, lit, worldid, eli, prim_point, prim_normal)
        ):
          emissive_val = wp.vec3(0.0)
    if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
      emissive_val = coat_emission(lobes, emissive_val)
    emitted = emission_radiance(emissive_val, world_exp, relative_emission(p.relative_emission, surf))

    ao_micro = surf.occlusion
    mbao = (p.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
    fill, irradiance, probes, sky_seen = diffuse_ambient(
      env, worldid, point, surf.ambient_normal, surf.outward, wp.where(mbao, 1.0, ao_micro)
    )
    if mbao:
      irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
    specular, _unocc = lobe_ambient(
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
      refl_spread,
    )
    if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
      specular = specular * ambient.horizon_fade(view, normal, surf.outward)
    indirect = base_ambient(lobes, nov, irradiance, specular)
    if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
      indirect = layered_ambient(
        env, worldid, lobes, surf, point, normal, view, nov, fill, probes, refl_spread, indirect
      )

    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    area_on = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    head_on = (
      (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
      and p.headlight_intensity > 0.0
      and wp.length_sq(p.headlight_color) > 0.0
    )
    shadows_on = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    sun = reflections.sun_visibility(sky_seen)
    sun_shadow = geo.rt.reflection_shadows != 0 and shadows_on
    tinted_sh = wp.static(glass) and (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0

    direct = wp.vec3(0.0)
    cell, loop_start, loop_end, far = _sw_cell_range(lit, worldid, point, normal)
    use_top = bool(False)
    top = _SwTopIds(-1)
    k_cap = wp.min(geo.rt.hit_light_cap, wp.static(_SW_LIGHT_CAP_MAX))
    if k_cap > 0 and (loop_end - loop_start) > k_cap:
      if k_cap <= 4:
        top, n_top, rem = _sw_rank_top4(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      else:
        top, n_top, rem = _sw_rank_top8(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      direct += _sw_far_remainder(rem, lobes)
      use_top = True
      loop_start = 0
      loop_end = n_top
    elif cell != -1:
      direct += _sw_far_remainder(far, lobes)

    if head_on:
      h_light = punctual.headlight(p.headlight_color, p.headlight_intensity / world_exp, head_dir)
      hl, _hd, hscale = punctual.eval_light(h_light, False, point, lit.falloff_floor)
      hnol = wp.dot(normal, hl)
      if hnol > 0.0 and wp.length_sq(hscale) > 0.0:
        direct += bsdf_eval(lobes, normal, view, nov, hl, hnol, hscale, 0.0)

    has_ltc = bool(False)
    base_ltc = _SwLtcBase()
    for idx in range(loop_start, loop_end):
      li = _sw_top_light(top, idx) if use_top else _sw_cell_light(lit, cell, idx)
      light = punctual.fetch(lit, worldid, li)
      if not light.active:
        continue
      did_area = False
      if area_on and light.shape != wp.static(area_lib.SHAPE_NONE):
        did_area = True
        if not wp.static(textures) and not has_ltc:
          base_ltc = _sw_build_ltc_base(lit, lobes, normal, view, nov)
          has_ltc = True
        direct += eval_area_base(lit, light, base_ltc, lobes, point, normal, view, nov, -1.0)
      if not did_area:
        l, dist, scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
        if wp.length_sq(scale) == 0.0:
          continue
        nol = wp.dot(normal, l)
        if nol <= 0.0:
          continue
        widen = light_evaluators.source_widening(light, dist)
        c = bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen)
        if wp.length_sq(c) == 0.0:
          continue
        if shadows_on and light.cast_shadow and light.type == wp.static(punctual.LIGHT_DIRECTIONAL):
          if sun_shadow:
            if wp.static(glass):
              vis_sh = shadow_fn(geo, worldid, surf.origin, l, wp.static(UNBOUNDED_SHADOW_DIST))  # pyrefly: ignore[not-callable]
              direct += wp.cw_mul(c, vis_sh if tinted_sh else wp.vec3(vis_sh[0]))
            elif not any_hit(geo, worldid, surf.origin, l, wp.static(UNBOUNDED_SHADOW_DIST)):
              direct += c
          else:
            direct += c * sun
        else:
          direct += c
    hit_rad = emitted + indirect + direct
    if wp.static(glass):
      if (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
        hit_rad = reflections._blend_translucent_hit(
          hit_rad,
          open_rgb,
          wp.vec3(probes[0], probes[1], probes[2]),
          sky_seen,
          lobes,
          surf.alpha,
          surf.base_color,
          surf.specular_only,
          True,
        )
    return hit_rad

  @wp.kernel(
    name=k_name,
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=SW_FAST_MAX_REGISTERS,
    module_options=mod_opts,
  )
  @concrete(geo=FastSwGeo)
  def sw_fast_pbr_refl_bounce(
    # Model:
    geo: SoftwareGeometry,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    disp: FastSwDispatch,
    rq: SwReflQueue,
    stride: int,
    # Out:
    out: OutputArrays,
    accum_hdr: wp.array1d[wp.vec3],
  ):
    """Pass 2 grid-stride reflection bounce kernel: 100% compacted, CUDA-graph safe."""
    n = wp.min(rq.count[0], rq.capacity)
    step = wp.max(stride, 1)
    use_accum = wp.static(glass) or disp.spp > 1
    pan_len = rq.prim_point.shape[0]
    coat_len = rq.coat_weight.shape[0]
    i = wp.tid()
    while i < n:
      worldid = rq.worldid[i]
      adr = rq.adr[i]
      cl = rq.cam_lens[i]
      camid = cl[0]
      lens_adr = cl[1]
      wh_pix = cl[2]
      refl_org = rq.refl_origin[i]
      cs = rq.cone_spread[i]
      prim_cone = cs[0]
      base_spread = cs[1]
      prim_point = rq.prim_point[i] if i < pan_len else wp.vec3(0.0)
      prim_normal = unpack_unit(rq.prim_normal[i]) if i < pan_len else wp.vec3(0.0, 0.0, 1.0)
      head_dir = unpack_unit(rq.head_dir[i])
      base_w = rq.weight[i]
      refl_rad = wp.vec3(0.0)
      if wp.length_sq(base_w) > 0.0:
        hit_rad = _shade_bounce_ray(
          geo,
          mats,
          lit,
          env,
          worldid,
          refl_org,
          rq.ray_dir[i],
          prim_cone,
          base_spread,
          rq.open_rgb[i],
          prim_point,
          prim_normal,
          head_dir,
        )
        refl_rad += wp.cw_mul(hit_rad, base_w)
      if i < coat_len:
        coat_w = rq.coat_weight[i]
        if wp.length_sq(coat_w) > 0.0:
          coat_rad = _shade_bounce_ray(
            geo,
            mats,
            lit,
            env,
            worldid,
            refl_org,
            rq.coat_dir[i],
            prim_cone,
            rq.coat_spread[i],
            rq.coat_open[i],
            prim_point,
            prim_normal,
            head_dir,
          )
          refl_rad += wp.cw_mul(coat_rad, coat_w)

      if use_accum:
        _atomic_add_vec3(accum_hdr, worldid * disp.npix_world + adr, refl_rad)
      else:
        rad = rq.prim_rad[i] + refl_rad
        p = env.params
        if out_on(out.bits, wp.static(OUT_HDR)):
          store_hdr(out, worldid, adr, rad)
        if p.skip_display != 1:
          lens = cams.lens[camid]
          exposure = inline_exposure(
            p.skip_display,
            env.view_exposure,
            cams.lens.shape[0],
            worldid,
            camid,
            lens.exposure,
            exposure_at(env.exposure, worldid) * lens.exposure,
          )
          shown = display_fn(env, worldid, rad * exposure)
          write_display(out, worldid, adr, lens_adr, wh_pix, shown, display_coverage(out, 1.0, 1.0))
        elif out_on(out.bits, wp.static(OUT_ALPHA)):
          alpha = display_coverage(out, 1.0, 1.0)
          u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)
      i += step

  return sw_fast_pbr_refl_bounce


@functools.cache
def make_sw_fast_pbr_glass(  # noqa: C901, PLR0915 (Pass 1 reflection-free glass/translucent kernel factory)
  *,
  textures: bool = False,
) -> wp.Kernel:
  """Cached factory for Pass 1 (`sw_fast_pbr_glass*`): 2-variant uber specialization (`notex` /
  `tex`) for translucent & solid glass layers + Beer-Lambert + tinted/soft shadows, emitting
  reflections to `sw_fast_pbr_refl_bounce_glass`."""
  _record_sw_fast_compile()
  k_name = "sw_fast_pbr_glass_tex" if textures else "sw_fast_pbr_glass"

  f, shapes, use_ordered = _sw_rich_features(textures=textures, glass=True, aniso=False)
  closest_fn, _ = query.make_trace(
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
  shadow_fn = query.widen(
    query.make_shadow(
      types=shapes,
      trees=_SW_FAST_TREES,
      cull_backfaces=True,
      two_sided=True,
      counted=False,
      alpha=None,
      switches=toggles.BACKFACE_CULLING,
      bound=toggles.GEO_ALL | toggles.SCENE_TWO_SIDED,
      world_optics=False,
      switch_translucent=True,
    )
  )
  pose_fn = instance_pose(compact=True, bound=toggles.GEO_ALL)
  closest = query.widen(closest_fn)
  pinhole_ray, pinhole_cone = primary.make_camera_rays(primary.PINHOLE)
  dist_ray, dist_cone = primary.make_camera_rays(primary.DISTORTION)
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  deferred_layered = ambient.make_deferred_layered_ambient(f)
  prepare_dominant = reflections.make_prepare_dominant_ray(anisotropy=False, bound=f.bound)
  write_hit = first_hit.make_write_hit(f)
  bg_fn = make_background(f)
  bsdf_eval = lighting.make_bsdf_eval(f)
  eval_area_base = _make_sw_eval_area_with_base(f.bound, True, textures)
  relative_emission = material.make_relative_emission(f)
  cover_fn = layer.make_coverage(f, fold=True)
  mod_opts = _sw_fast_module_options()

  @wp.func(inline=True)
  @concrete(geo=FastSwGeo)
  def _sw_soft_sample_glass(
    geo: SoftwareGeometry,
    worldid: int,
    tinted_sh: bool,
    area_on: bool,
    is_area: bool,
    is_dir: bool,
    light: punctual.Light,
    al: area_lib.AreaLight,
    sh_origin: wp.vec3,
    normal: wp.vec3,
    l_dir: wp.vec3,
    u0: float,
    u1: float,
    hit_cone: float,
  ) -> tuple[wp.vec3, float, float, float]:
    """Traces one blue-noise translucent-aware blocker-distance shadow ray for glass scenes."""
    do_r, r_dir, r_max_d, d_lit, r_l, ray_w = shadow_penumbra.soft_sample_ray(
      area_on, is_area, is_dir, light, al, sh_origin, normal, l_dir, u0, u1
    )
    if ray_w <= 0.0:
      return wp.vec3(0.0), 0.0, 0.0, 0.0
    vis_k = wp.vec3(1.0)
    t_blk = float(-1.0)
    if do_r:
      vis_raw = shadow_fn(geo, worldid, sh_origin, r_dir, r_max_d)
      vis_k = vis_raw if tinted_sh else wp.vec3(vis_raw[0])
      if wp.max(vis_k[0], wp.max(vis_k[1], vis_k[2])) <= 0.001:
        hb = closest(geo, worldid, sh_origin, r_dir, r_max_d)
        if hb.instance_id != -1:
          if hb.instance_id == wp.static(FLEX_HIT) or (geo.instance_twosided[hb.instance_id] & wp.static(NO_SHADOW)) == 0:
            t_blk = hb.dist
    pen_px, occ_w = shadow_penumbra.penumbra_px(vis_k, t_blk, is_dir, d_lit, r_l, hit_cone)
    return vis_k * ray_w, ray_w, pen_px, occ_w

  @wp.func
  @concrete(geo=FastSwGeo)
  def _eval_glass_direct(  # noqa: C901, PLR0915 (scoped direct + tinted/soft shadow evaluator)
    geo: SoftwareGeometry,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    disp: FastSwDispatch,
    worldid: int,
    lobes: Lobes,
    point: wp.vec3,
    normal: wp.vec3,
    sh_origin: wp.vec3,
    view: wp.vec3,
    nov: float,
    world_exp: float,
    head_dir: wp.vec3,
    sh_seed: int,
    sh_stream: int,
    px: int,
    py: int,
    tframe: int,
    hit_cone: float,
    hit_dist: float,
    adr: int,
    write_soft: bool,
  ) -> wp.vec3:
    """Scoped direct lighting for glass/translucent layers with hoisted `_SwLtcBase`."""
    p = env.params
    shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
    tinted_sh = (geo.rt.flags & wp.static(THIN_TINTED_SHADOWS)) != 0
    spotted = (lit.bits & wp.static(toggles.SCENE_SPOT)) != 0
    area_on = (lit.bits & wp.static(toggles.CLASS_AREA)) != 0
    head_on = (
      (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0
      and p.headlight_intensity > 0.0
      and wp.length_sq(p.headlight_color) > 0.0
    )
    filt_on = write_soft and disp.soft_filter != 0
    soft_acc = wp.vec3(0.0)
    soft_unsh = wp.vec3(0.0)
    pen_num = float(0.0)
    pen_w_sum = float(0.0)
    any_soft = bool(False)
    saw_lit = bool(False)
    saw_dark = bool(False)

    direct = wp.vec3(0.0)
    cell, loop_start, loop_end, far = _sw_cell_range(lit, worldid, point, normal)
    use_top = bool(False)
    top = _SwTopIds(-1)
    rem_irrad = far
    k_cap = wp.min(geo.rt.light_cap, wp.static(_SW_LIGHT_CAP_MAX))
    if k_cap > 0 and (loop_end - loop_start) > k_cap:
      if k_cap <= 4:
        top, n_top, rem = _sw_rank_top4(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      else:
        top, n_top, rem = _sw_rank_top8(lit, worldid, cell, loop_start, loop_end, k_cap, far, point, normal)
      rem_irrad = rem
      use_top = True
      loop_start = 0
      loop_end = n_top
    has_rem = use_top or cell != -1
    track_vis = has_rem and shadowed
    shad_sum = wp.vec3(0.0)
    unsh_sum = wp.vec3(0.0)

    if head_on:
      h_light = punctual.headlight(p.headlight_color, p.headlight_intensity / world_exp, head_dir)
      hl, _hd, hscale = punctual.eval_light(h_light, False, point, lit.falloff_floor)
      hnol = wp.dot(normal, hl)
      if hnol > 0.0 and wp.length_sq(hscale) > 0.0:
        direct += bsdf_eval(lobes, normal, view, nov, hl, hnol, hscale, 0.0)

    has_ltc = bool(False)
    base_ltc = _SwLtcBase()
    for idx in range(loop_start, loop_end):
      li = _sw_top_light(top, idx) if use_top else _sw_cell_light(lit, cell, idx)
      light = punctual.fetch(lit, worldid, li)
      if not light.active:
        continue
      c = wp.vec3(0.0)
      need_sh = False
      sh_dir = wp.vec3(0.0)
      sh_dist = float(0.0)
      did_area = False
      if area_on and light.shape != wp.static(area_lib.SHAPE_NONE):
        did_area = True
        if not wp.static(textures) and not has_ltc:
          base_ltc = _sw_build_ltc_base(lit, lobes, normal, view, nov)
          has_ltc = True
        c = eval_area_base(lit, light, base_ltc, lobes, point, normal, view, nov, -1.0)
        if wp.length_sq(c) == 0.0:
          continue
        if shadowed and light.cast_shadow:
          if track_vis:
            unsh_sum += c
          al = area_lib.area_of(light)
          if filt_on:
            u0, u1 = shadow_penumbra.ign_blue_noise_uv(px, py, li, tframe)
            c_lum = wp.max(grading_color.luminance(c), 1.0e-6)
            vis_w, w_tot, pen1, occ1 = _sw_soft_sample_glass(
              geo, worldid, tinted_sh, True, True, False, light, al, sh_origin, normal, wp.vec3(0.0), u0, u1, hit_cone
            )
            if occ1 > 0.001:
              pw1 = c_lum * occ1
              pen_num += pen1 * pw1
              pen_w_sum += pw1
            if disp.soft_filter == 2:
              u0s = u0 + 0.5
              u1s = u1 + 0.5
              vis_w2, w2, pen2, occ2 = _sw_soft_sample_glass(
                geo,
                worldid,
                tinted_sh,
                True,
                True,
                False,
                light,
                al,
                sh_origin,
                normal,
                wp.vec3(0.0),
                u0s - wp.floor(u0s),
                u1s - wp.floor(u1s),
                hit_cone,
              )
              if occ2 > 0.001:
                pw2 = c_lum * occ2
                pen_num += pen2 * pw2
                pen_w_sum += pw2
              vis_w += vis_w2
              w_tot += w2
            if w_tot > 0.0:
              vis_v = vis_w * (1.0 / w_tot)
            else:
              to_fb = area_lib.horizon_fallback_point(al, normal) - sh_origin
              d_fb = wp.length(to_fb)
              if d_fb > 1.0e-6 and wp.dot(to_fb, normal) > 0.0:
                vis_fb = shadow_fn(geo, worldid, sh_origin, to_fb / d_fb, d_fb * wp.static(area_lib.SHADOW_END))
                vis_v = vis_fb if tinted_sh else wp.vec3(vis_fb[0])
              else:
                vis_v = wp.vec3(1.0)
            vis_hi = wp.max(vis_v[0], wp.max(vis_v[1], vis_v[2]))
            any_soft = True
            if vis_hi < 0.999:
              saw_dark = True
            if vis_hi > 0.001:
              saw_lit = True
            contrib_a = wp.cw_mul(c, vis_v)
            soft_acc += contrib_a
            soft_unsh += c
            direct += contrib_a
            if track_vis:
              shad_sum += contrib_a
            continue
          ns_sh = wp.max(geo.rt.shadow_samples, 1)
          if ns_sh > 1:
            pat = area_lib.pattern_of(sh_seed, sh_stream, lit.nlight, li, ns_sh)
            is_rect = al.shape == wp.static(area_lib.SHAPE_RECT)
            base_v = al.center - sh_origin
            r_ax = al.axis_x * al.half[0]
            r_ay = al.axis_y * al.half[1]
            d2_ref = wp.max(wp.dot(base_v, base_v), 1.0e-8)
            vis_v = wp.vec3(0.0)
            w_sum = float(0.0)
            for s_i in range(ns_sh):
              u_s = area_lib.pattern_point(pat, s_i)
              to_t = (
                base_v + r_ax * (2.0 * u_s[0] - 1.0) + r_ay * (2.0 * u_s[1] - 1.0)
                if is_rect
                else area_lib.sample_curved(al, sh_origin, u_s) - sh_origin
              )
              d2 = wp.dot(to_t, to_t)
              if d2 <= 0.0:
                vis_v += wp.vec3(1.0)
                w_sum += 1.0
              else:
                d = wp.sqrt(d2)
                r_dir = to_t / d
                cos_r = wp.dot(r_dir, normal)
                if cos_r > 0.0:
                  ray_w = cos_r
                  if is_rect:
                    s_d = d2_ref / wp.max(d2, 1.0e-12)
                    ray_w = cos_r * s_d * wp.sqrt(s_d)
                  w_sum += ray_w
                  vis_sh = shadow_fn(geo, worldid, sh_origin, r_dir, d * wp.static(area_lib.SHADOW_END))
                  vis_v += (vis_sh if tinted_sh else wp.vec3(vis_sh[0])) * ray_w
            contrib_a = wp.vec3(0.0)
            if w_sum > 0.0:
              contrib_a = wp.cw_mul(c, vis_v * (1.0 / w_sum))
            else:
              to_fb = area_lib.horizon_fallback_point(al, normal) - sh_origin
              d_fb = wp.length(to_fb)
              if d_fb <= 0.0 or wp.dot(to_fb, normal) <= 0.0:
                contrib_a = c
              else:
                vis_fb = shadow_fn(geo, worldid, sh_origin, to_fb / d_fb, d_fb * wp.static(area_lib.SHADOW_END))
                contrib_a = wp.cw_mul(c, vis_fb if tinted_sh else wp.vec3(vis_fb[0]))
            direct += contrib_a
            if track_vis:
              shad_sum += contrib_a
            continue
          to_target = light.pos - sh_origin
          d = wp.length(to_target)
          if d > 0.0 and wp.dot(to_target, normal) <= 0.0:
            to_target = area_lib.horizon_fallback_point(al, normal) - sh_origin
            d = wp.length(to_target)
          if d > 0.0 and wp.dot(to_target, normal) > 0.0:
            need_sh = True
            sh_dir = to_target / d
            sh_dist = d * wp.static(area_lib.SHADOW_END)
      if not did_area:
        l, dist, scale = punctual.eval_light(light, spotted, point, lit.falloff_floor)
        if wp.length_sq(scale) == 0.0:
          continue
        nol = wp.dot(normal, l)
        if nol <= 0.0:
          continue
        widen = light_evaluators.source_widening(light, dist)
        c = bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen)
        if wp.length_sq(c) == 0.0:
          continue
        if shadowed and light.cast_shadow:
          if track_vis:
            unsh_sum += c
          is_dir_g = light.type == wp.static(punctual.LIGHT_DIRECTIONAL)
          is_soft_g = filt_on and (
            (is_dir_g and geo.rt.sun_disc != 0 and light.radius > 0.0) or ((not is_dir_g) and light.radius > 0.0)
          )
          if is_soft_g:
            u0, u1 = shadow_penumbra.ign_blue_noise_uv(px, py, li, tframe)
            c_lum = wp.max(grading_color.luminance(c), 1.0e-6)
            empty_al = area_lib.AreaLight()
            vis_w, w_tot, pen1, occ1 = _sw_soft_sample_glass(
              geo, worldid, tinted_sh, False, False, is_dir_g, light, empty_al, sh_origin, normal, l, u0, u1, hit_cone
            )
            if occ1 > 0.001:
              pw1 = c_lum * occ1
              pen_num += pen1 * pw1
              pen_w_sum += pw1
            if disp.soft_filter == 2:
              u0s = u0 + 0.5
              u1s = u1 + 0.5
              vis_w2, w2, pen2, occ2 = _sw_soft_sample_glass(
                geo,
                worldid,
                tinted_sh,
                False,
                False,
                is_dir_g,
                light,
                empty_al,
                sh_origin,
                normal,
                l,
                u0s - wp.floor(u0s),
                u1s - wp.floor(u1s),
                hit_cone,
              )
              if occ2 > 0.001:
                pw2 = c_lum * occ2
                pen_num += pen2 * pw2
                pen_w_sum += pw2
              vis_w += vis_w2
              w_tot += w2
            vis_v = vis_w * (1.0 / w_tot) if w_tot > 0.0 else wp.vec3(1.0)
            vis_hi = wp.max(vis_v[0], wp.max(vis_v[1], vis_v[2]))
            any_soft = True
            if vis_hi < 0.999:
              saw_dark = True
            if vis_hi > 0.001:
              saw_lit = True
            contrib_g = wp.cw_mul(c, vis_v)
            soft_acc += contrib_g
            soft_unsh += c
            direct += contrib_g
            if track_vis:
              shad_sum += contrib_g
            continue
          if is_dir_g:
            ns_sh = wp.max(geo.rt.shadow_samples, 1)
            if geo.rt.sun_disc != 0 and light.radius > 0.0:
              t1_s, t2_s = texture.orthonormal_basis(l)
              one_m_cos = 1.0 - wp.cos(light.radius)
              pat = area_lib.pattern_of(sh_seed, sh_stream, lit.nlight, li, ns_sh)
              vis_v = wp.vec3(0.0)
              for s_i in range(ns_sh):
                u_s = area_lib.pattern_point(pat, s_i)
                if ns_sh == 1:
                  u_s = wp.vec2(0.0)
                cos_t = 1.0 - u_s[0] * one_m_cos
                sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
                phi = wp.static(2.0 * wp.pi) * u_s[1]
                sh_d = l * cos_t + (t1_s * wp.cos(phi) + t2_s * wp.sin(phi)) * sin_t
                if wp.dot(sh_d, normal) > 0.0:
                  vis_sh = shadow_fn(geo, worldid, sh_origin, sh_d, wp.static(UNBOUNDED_SHADOW_DIST))
                  vis_v += vis_sh if tinted_sh else wp.vec3(vis_sh[0])
              contrib_d = wp.cw_mul(c, vis_v / float(ns_sh))
              direct += contrib_d
              if track_vis:
                shad_sum += contrib_d
              continue
            need_sh = True
            sh_dir = l
            sh_dist = wp.static(UNBOUNDED_SHADOW_DIST)
          elif geo.rt.shadow_samples > 1 and light.radius > 0.0:
            ns_sh = geo.rt.shadow_samples
            axis = wp.where(light.type == wp.static(punctual.LIGHT_COSINE), light.dir, l)
            t1_s, t2_s = texture.orthonormal_basis(axis)
            pat = area_lib.pattern_of(sh_seed, sh_stream, lit.nlight, li, ns_sh)
            vis_v = wp.vec3(0.0)
            for s_i in range(ns_sh):
              u_s = area_lib.pattern_point(pat, s_i)
              r_s = light.radius * wp.sqrt(u_s[0])
              phi = wp.static(2.0 * wp.pi) * u_s[1]
              to_t = light.pos + (t1_s * wp.cos(phi) + t2_s * wp.sin(phi)) * r_s - sh_origin
              d = wp.length(to_t)
              if d <= 0.0:
                vis_v += wp.vec3(1.0)
              else:
                vis_sh = shadow_fn(geo, worldid, sh_origin, to_t / d, d * wp.static(area_lib.SHADOW_END))
                vis_v += vis_sh if tinted_sh else wp.vec3(vis_sh[0])
            contrib_p = wp.cw_mul(c, vis_v / float(ns_sh))
            direct += contrib_p
            if track_vis:
              shad_sum += contrib_p
            continue
          else:
            sh_dir, sh_dist = _finite_shadow_ray(light, sh_origin, l)
            need_sh = sh_dist > 0.0
      if not need_sh:
        direct += c
        if track_vis and light.cast_shadow:
          shad_sum += c
      else:
        vis_sh = shadow_fn(geo, worldid, sh_origin, sh_dir, sh_dist)
        contrib_s = wp.cw_mul(c, vis_sh if tinted_sh else wp.vec3(vis_sh[0]))
        direct += contrib_s
        if track_vis and light.cast_shadow:
          shad_sum += contrib_s
    if has_rem:
      rem_rad = _sw_far_remainder(rem_irrad, lobes)
      if shadowed:
        rem_rad = rem_rad * shadow_budget.visible_share(shad_sum, unsh_sum)
      direct += rem_rad
    if filt_on:
      st_s = int(0)
      if any_soft:
        if saw_lit and saw_dark:
          st_s = 3
        elif saw_lit:
          st_s = 1
        else:
          st_s = 2
      pen_out = wp.where(pen_w_sum > 1.0e-9, pen_num / wp.max(pen_w_sum, 1.0e-9), 0.0)
      _sw_store_soft_buf(cams, disp, worldid, adr, soft_acc, soft_unsh, pen_out, hit_dist, normal, st_s)
    return direct

  @wp.kernel(
    name=k_name,
    module="unique",
    enable_backward=False,
    grid_stride=False,
    cuda_max_registers=SW_FAST_MAX_REGISTERS,
    module_options=mod_opts,
  )
  @concrete(geo=FastSwGeo)
  def sw_fast_pbr_glass(  # noqa: C901, PLR0915 (Pass 1 reflection-free glass + translucent layers kernel)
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
    accum_hdr: wp.array1d[wp.vec3],
    accum_cov: wp.array1d[wp.float32],
    rq: SwReflQueue,
  ):
    """Pass 1 glass/translucent layer tracer: traces layers, emits Fresnel/glossy reflections
    to `rq` for Pass 2 (`sw_fast_pbr_refl_bounce_glass`), and accumulates into `accum_hdr`."""
    slot = start_offset + wp.tid()
    n_aa = wp.max(disp.spp, 1)
    is_multi = n_aa > 1
    want_rich = out_on(out.bits, wp.static(OUT_RICH_AOVS))
    if is_multi:
      if slot >= disp.total_threads * n_aa * n_aa:
        return
      worldid, pix, sub, sx, sy = _decode_sample_slot(cams, out, disp, slot, want_rich)
    else:
      if slot >= disp.total_threads:
        return
      worldid, pix = _decode_pixel_slot(cams, out, disp, slot, want_rich)
      sub = 0
      sx = 0
      sy = 0
    if worldid < 0:
      return
    if is_multi and not pix.want_rgb and sub > 0:
      return
    if not is_multi:
      pix = _sw_apply_taa_jitter(cams, disp, worldid, pix)

    is_dist = disp.cam_model == wp.static(CAM_DISTORTION)
    if is_multi:
      if sub == 0 and disp.centred == 0 and pix.want_rgb and out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG)):
        if is_dist:
          co, cd, cm, cax = dist_ray(cams, pix, 1, 0, 0)
        else:
          co, cd, cm, cax = pinhole_ray(cams, pix, 1, 0, 0)
        ch = closest(geo, worldid, co, cd, cm)
        primary.write_geometry(out, worldid, pix, ch, cax)

    if is_multi and not (sub == 0 and (disp.centred != 0 or not pix.want_rgb)):
      sd, rx, ry = n_aa, sx, sy
    else:
      sd, rx, ry = 1, 0, 0

    if is_dist:
      cur_org, cur_dir, max_dist, depth_axis = dist_ray(cams, pix, sd, rx, ry)
      pixel_spread, pixel_width = dist_cone(cams, pix)
    else:
      cur_org, cur_dir, max_dist, depth_axis = pinhole_ray(cams, pix, sd, rx, ry)
      pixel_spread, pixel_width = pinhole_cone(cams, pix)

    if is_multi and sub > 0:
      inv_aa = 1.0 / float(n_aa)
      cur_spread = pixel_spread * inv_aa
      footprint = pixel_width * inv_aa
    else:
      cur_spread = pixel_spread
      footprint = pixel_width

    adr = camera.buffer_index(pix)
    if not is_multi:
      _sw_clear_soft_buf(cams, disp, worldid, adr)
    head_dir = camera.headlight_dir(pix)
    sh_seed = int(0)
    sh_stream = int(0)
    if geo.rt.shadow_samples > 1 or geo.rt.sun_disc != 0:
      sh_seed, sh_stream = _sw_shadow_seed_stream(cams, disp, worldid, pix, sub)
    p = env.params
    rad = wp.vec3(0.0)
    covered = float(0.0)

    cur_rem = max_dist
    travelled = float(0.0)
    throughput = float(1.0)
    tint = wp.vec3(1.0)
    inside = int(-1)
    layers_done = int(0)
    medium = layer.empty_medium_stack()
    max_iters = _wf_layer_count(p, mats.bits, geo.bits2)
    aov_written = bool(False)
    want_geom_aov = (
      sub == 0
      and (not is_multi or disp.centred != 0 or not pix.want_rgb)
      and out_on(out.bits, wp.static(OUT_DEPTH | OUT_SEG))
    )

    for layer_idx in range(max_iters):
      if cur_rem <= 0.0:
        hit = no_hit(0.0)
      else:
        hit = closest(geo, worldid, cur_org, cur_dir, cur_rem)

      if not is_multi and layer_idx == 0:
        _sw_store_primary_vis(cams, disp, worldid, adr, hit)

      if lit.nvisible > 0:
        vl_lim = wp.where(hit.instance_id == -1, cur_rem, hit.dist)
        s_res = visible_lights.closest(lit.lights, lit.visible, lit.nvisible, worldid, cur_org, cur_dir, vl_lim)
        if s_res[3] > 0.0:
          vl_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          if not aov_written:
            if want_geom_aov:
              primary.write_geometry(out, worldid, pix, no_hit(0.0), depth_axis)
            if want_rich and sub == 0:
              write_hit(geo, out, worldid, adr, no_hit(0.0), cur_org, cur_dir)
              _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, vl_rad)
            aov_written = True
          covered = 1.0
          if not pix.want_rgb:
            return
          if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            rad += wp.cw_mul(vl_rad, tint) * throughput
          else:
            rad += vl_rad * throughput
          break

      if hit.instance_id == -1:
        if not aov_written:
          if want_geom_aov:
            primary.write_geometry(out, worldid, pix, hit, depth_axis)
          if want_rich and sub == 0:
            write_hit(geo, out, worldid, adr, hit, cur_org, cur_dir)
            _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
          aov_written = True
          if not pix.want_rgb:
            return
        handled_solid = int(0)
        if layer_idx > 0 and cur_rem <= 0.0 and inside >= 0 and (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
          gtype = geo.instance_type[inside]
          if gtype >= int(ShapeType.SPHERE) and gtype <= int(ShapeType.BOX):
            if mats.instance_optics[inside, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)] > 0.0:
              _f, ahead, _pr, _sk = diffuse_ambient(env, worldid, cur_org, cur_dir, cur_dir, 1.0)
              rad += wp.cw_mul(ahead, tint) * throughput
              handled_solid = 1
        if handled_solid == 0:
          bg = bg_fn(env, p, worldid, cur_dir, cur_spread, True)
          if layer_idx == 0:
            rad += bg
          elif (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            rad += wp.cw_mul(bg, tint) * throughput
          else:
            rad += bg * throughput
        break

      point = cur_org + cur_dir * hit.dist
      exiting_solid = (
        (mats.bits & wp.static(toggles.CLASS_GLASS)) != 0
        and (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
        and (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
        and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
        and hit.instance_id >= 0
        and hit.instance_id != wp.static(FLEX_HIT)
        and layer.leaves_solid(mats.instance_optics, hit.instance_id, hit.normal, cur_dir)
      )
      surf = material.Surface()
      normal = hit.normal
      cone = footprint + cur_spread * (travelled + hit.dist)
      if not exiting_solid:
        surf, normal = eval_surface(geo, mats, worldid, hit, point, cur_dir, cone)

      if exiting_solid:
        _epos, emat = pose_fn(geo, worldid, hit.instance_id)
        exit_nrm = _wf_smooth_exit_normal(mats, hit, emat)
        exit_out = -exit_nrm
        exit_cov_n = wp.where(
          wp.dot(exit_out, hit.normal) > 0.0 and wp.dot(exit_out, cur_dir) > 0.0, exit_out, hit.normal
        )
        cover = layer.exit_solid_coverage(
          geo,
          mats.material_specular_roughness,
          mats.instance_optics,
          worldid,
          hit.instance_id,
          hit.instance_id,
          exit_cov_n,
          cur_dir,
        )
        sh_nrm = exit_nrm
      else:
        cover = cover_fn(geo, env, surf, normal, cur_dir, hit)
        sh_nrm = normal

      invisible_blend = (
        not exiting_solid
        and (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
        and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
        and not cover.specular_only
        and cover.opacity <= wp.static(AOV_TRANSPARENT_EPS)
      )
      if not aov_written and not invisible_blend:
        obs_hit = hit
        obs_hit.dist = travelled + hit.dist
        if want_geom_aov:
          primary.write_geometry(out, worldid, pix, obs_hit, depth_axis)
        if want_rich and sub == 0:
          write_hit(geo, out, worldid, adr, hit, cur_org, cur_dir)
          if exiting_solid:
            _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), normal, 0.0, 0.0, wp.vec3(0.0))
          else:
            em_g = emission_radiance(
              surf.emissive, exposure_at(env.exposure, worldid), relative_emission(p.relative_emission, surf)
            )
            _write_rich_surface_aovs(
              out, worldid, adr, surf.base_color, normal, surf.perceptual_roughness, surf.metallic, em_g
            )
        aov_written = True
        covered = 1.0
        if not pix.want_rgb:
          return

      l_scale, nt, ntint, ndir, nspread, counted, nmed = _wf_blend_smooth(
        mats.instance_optics,
        mats.bits,
        p.rt.flags,
        geo.bits2,
        throughput,
        tint,
        cover,
        cur_dir,
        hit,
        cur_spread,
        medium,
        0,
        sh_nrm,
      )
      has_next = int(0)
      next_org = wp.vec3(0.0)
      next_dir_l = cur_dir
      next_rem_l = float(0.0)
      next_trav_l = travelled
      next_t_l = float(0.0)
      next_tint_l = tint
      next_spread_l = cur_spread
      next_inside_l = inside
      next_layers_l = layers_done
      next_medium_l = medium

      if not layer.throughput_below_min(nt, ntint):
        if layer_idx + 1 < max_iters:
          has_next = 1
          next_layers_l = layers_done + counted
          next_trav_l = travelled + hit.dist
          offset_sign = wp.where(wp.dot(ndir, hit.normal) >= 0.0, 1.0, -1.0)
          next_org = point + hit.normal * (offset_sign * ray_offset(point, offset_floor(geo, hit.instance_id)))
          next_dir_l = ndir
          next_t_l = nt
          next_tint_l = ntint
          next_spread_l = nspread
          next_medium_l = nmed
          next_rem_l = wp.where(next_layers_l == p.max_layers, 0.0, max_dist - next_trav_l)
          if (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
            if hit.instance_id >= 0 and wp.dot(hit.normal, ndir) < 0.0:
              next_inside_l = hit.instance_id
            else:
              _ior, _sig, _pr2, act_inst = layer.active_medium(nmed)
              next_inside_l = act_inst
          else:
            next_inside_l = inside
        elif (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
          final_in = hit.instance_id if (hit.instance_id >= 0 and wp.dot(hit.normal, ndir) < 0.0) else inside
          if final_in >= 0:
            gtype_f = geo.instance_type[final_in]
            if gtype_f >= int(ShapeType.SPHERE) and gtype_f <= int(ShapeType.BOX):
              if mats.instance_optics[final_in, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)] > 0.0:
                _f2, ahead2, _probes2, _sk2 = diffuse_ambient(env, worldid, point, ndir, ndir, 1.0)
                rad += wp.cw_mul(ahead2, ntint) * nt

      if not exiting_solid and wp.length_sq(l_scale) > 0.0:
        view = -cur_dir
        nov = wp.max(wp.dot(normal, view), 1.0e-4)
        lobes = shading_lobes(env.dfg_lut, surf, nov)
        world_exp = exposure_at(env.exposure, worldid)
        emissive_val = surf.emissive
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          emissive_val = coat_emission(lobes, emissive_val)
        step_rad = emission_radiance(emissive_val, world_exp, relative_emission(p.relative_emission, surf))
        write_soft_g = (not is_multi) and disp.soft_filter != 0 and layer_idx == 0 and has_next == 0
        tframe_g = _sw_soft_tframe(cams, disp, worldid) if write_soft_g else 0
        step_rad += _eval_glass_direct(
          geo,
          lit,
          cams,
          env,
          disp,
          worldid,
          lobes,
          point,
          normal,
          surf.origin,
          view,
          nov,
          world_exp,
          head_dir,
          sh_seed,
          sh_stream,
          pix.px,
          pix.py,
          tframe_g,
          cone,
          hit.dist,
          adr,
          write_soft_g,
        )

        ao_micro = surf.occlusion
        mbao = (p.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
        fill, irradiance, probes, _sky0 = diffuse_ambient(
          env, worldid, point, surf.ambient_normal, surf.outward, wp.where(mbao, 1.0, ao_micro)
        )
        if mbao:
          irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
        specular, unoccluded = lobe_ambient(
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
          cur_spread,
        )
        bw, bdir, bspr = prepare_dominant(p, lobes, surf.outward, normal, view, cur_spread, 0, 0)
        if bw > 0.0:
          bw = refl_fade.smooth_reflection_weight(
            bw,
            lobes.perceptual_roughness,
            p.reflection_max_roughness,
            p.reflection_fade_roughness,
            wp.dot(bdir, surf.outward),
          )
        bshown = float(0.0)
        if bw > 0.0:
          bshown = ambient.specular_occlusion(nov, ao_micro, lobes.alpha) * bw
          specular = specular * (1.0 - bw)
        h_base = float(1.0)
        if (lobes.bits & wp.static(toggles.SCENE_HORIZON_FADE)) != 0:
          h_base = ambient.horizon_fade(view, normal, surf.outward)
          specular = specular * h_base
        base = base_ambient(lobes, nov, irradiance, specular)
        base_spec_gain = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp) * (bshown * h_base)

        indirect = base
        base_weight = wp.cw_mul(base_spec_gain, l_scale) if bw > 0.0 else wp.vec3(0.0)
        coat_dir = wp.vec3(0.0)
        coat_spread = float(0.0)
        coat_open = wp.vec3(0.0)
        coat_weight = wp.vec3(0.0)
        if (lobes.bits & wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)) != 0:
          cw = float(0.0)
          if (lobes.bits & wp.static(toggles.CLASS_COAT)) != 0 and lobes.coat > 0.0:
            cn = lobes.coat_normal if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0 else normal
            cw, cdir, cspr = reflections.prepare_coat_ray(p, lobes, surf.outward, cn, view, cur_spread)
            if cw > 0.0:
              cw = refl_fade.smooth_reflection_weight(
                cw,
                lobes.coat_roughness,
                p.reflection_max_roughness,
                p.reflection_fade_roughness,
                wp.dot(cdir, surf.outward),
              )
            if cw > 0.0:
              coat_dir = cdir
              coat_spread = cspr
          indirect, b_wt, c_open, c_wt = deferred_layered(
            env, worldid, lobes, surf, point, normal, view, nov, fill, probes, cur_spread, base, base_spec_gain, cw
          )
          base_weight = wp.cw_mul(b_wt, l_scale) if bw > 0.0 else wp.vec3(0.0)
          coat_open = c_open
          coat_weight = wp.cw_mul(c_wt, l_scale) if cw > 0.0 else wp.vec3(0.0)
        step_rad += indirect
        rad += wp.cw_mul(step_rad, l_scale)

        need_refl = wp.length_sq(base_weight) > 0.0 or wp.length_sq(coat_weight) > 0.0
        if need_refl:
          slot_q = wp.atomic_add(rq.count, 0, 1)
          if slot_q < rq.capacity:
            rq.worldid[slot_q] = worldid
            rq.adr[slot_q] = adr
            rq.cam_lens[slot_q] = wp.vec3i(pix.camid, pix.lens.adr, pix.width * pix.height)
            rq.prim_rad[slot_q] = wp.vec3(0.0)
            rq.refl_origin[slot_q] = surf.origin
            if slot_q < rq.prim_point.shape[0]:
              rq.prim_point[slot_q] = point
              rq.prim_normal[slot_q] = pack_unit(normal)
            rq.head_dir[slot_q] = pack_unit(head_dir)
            rq.cone_spread[slot_q] = wp.vec2(cone, bspr)
            rq.ray_dir[slot_q] = bdir
            rq.open_rgb[slot_q] = unoccluded
            rq.weight[slot_q] = base_weight
            if slot_q < rq.coat_weight.shape[0]:
              rq.coat_dir[slot_q] = coat_dir
              rq.coat_spread[slot_q] = coat_spread
              rq.coat_open[slot_q] = coat_open
              rq.coat_weight[slot_q] = coat_weight
          else:
            rad += wp.cw_mul(unoccluded, base_weight) + wp.cw_mul(coat_open, coat_weight)

      if has_next == 0:
        break
      cur_org = next_org
      cur_dir = next_dir_l
      cur_rem = next_rem_l
      travelled = next_trav_l
      throughput = next_t_l
      tint = next_tint_l
      cur_spread = next_spread_l
      inside = next_inside_l
      layers_done = next_layers_l
      medium = next_medium_l

    if not aov_written:
      if want_geom_aov:
        primary.write_geometry(out, worldid, pix, no_hit(0.0), depth_axis)
      if want_rich and sub == 0:
        write_hit(geo, out, worldid, adr, no_hit(0.0), cur_org, cur_dir)
        _write_rich_surface_aovs(out, worldid, adr, wp.vec3(0.0), wp.vec3(0.0), 0.0, 0.0, wp.vec3(0.0))
      if not pix.want_rgb:
        return

    acc_idx = worldid * disp.npix_world + adr
    _atomic_add_vec3(accum_hdr, acc_idx, rad)
    if covered > 0.0 and out_on(out.bits, wp.static(OUT_ALPHA)):
      _atomic_add_f32(accum_cov, acc_idx, 1.0)

  return sw_fast_pbr_glass
