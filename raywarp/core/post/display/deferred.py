"""The deferred display pass (`RenderSettings.deferred_display`): the frame's scene-linear HDR
image through automatic exposure, chromatic aberration and the grading into the display outputs,
after the render.

Off (the default) nothing here is allocated or launched. On, the render also writes the "hdr"
output (`RenderSettings.written_outputs`); per frame:

1. automatic exposure (`exposure.AutoExposure`): metering + solve, one launch per camera + one;
2. per camera, `make_display`'s kernel (on the CPU in bands of pixels over the cores): each
   pixel's exposed color (per-channel positions where the world's chromatic aberration strength
   is not 0: a run-time branch) times its view's exposure scale, with the contact AO on its
   ambient share occluded by the dynamic objects' proxies (`contact.apply`; off: the kernel
   variant without that code), through `transform.make_display`, written by `display.write_display`
   in the output word's layout (the coverage alpha kept).

The launches cover the frame's launch units (`Source.worlds`: every world, or the entries of
`Renderer.render(active=...)`'s list, holes returning at once): the worlds not listed launch
nothing and keep their outputs and exposure state. Every launch has a fixed shape (CUDA-graph
capturable), and nothing is read back to the host.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING, Final, cast, final

import warp as wp

from raywarp.core.kernels.abi.output_layout import (
  OUT_ALPHA,
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_HDR_SQRT,
  OUT_MISS_FAR,
  BufferKind,
  OutputLayout,
)
from raywarp.core.kernels.abi.structs import WANT_RGB, EnvironmentArrays, Lens, OutputArrays, skipped, u32s
from raywarp.core.kernels.abi.tables import batched, batched1d, table_row
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.pipeline.platform.device import launch_bands
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.aa import tsr as tsr_lib
from raywarp.core.post.display import bloom as bloom_lib
from raywarp.core.post.display import dof as dof_lib
from raywarp.core.post.display import lens
from raywarp.core.post.display import sss as sss_lib
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.exposure import auto as exposure_lib
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.post.exposure.source import Source
from raywarp.core.post.grading import color, transform
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.temporal.state import HALF_MAX, Temporal
from raywarp.core.shade.ao import contact
from raywarp.core.shade.shadows import area
from raywarp.core.trace.rays import camera

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp._base.dims import AnyDeviceArray
  from raywarp.settings import RenderSettings

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4})

# Fewest pixels per CPU band of a display launch (`device.launch_bands`; one launch on a GPU).
DISPLAY_BAND: Final = 4096


@final
@dataclasses.dataclass(frozen=True, slots=True)
class DeferredHandoff:
  """Scene-referred linear HDR state handed from `Imaging.run` to `Sensor.run`."""

  exposed: wp.array[wp.vec3, [int, int]]
  exposure: wp.array[float, [int]]
  scale: wp.array[float, [int, int]]
  env: EnvironmentArrays
  graded: bool
  lut: lut_lib.Lut3DPass | None = None


@wp.func
def _display(
  # Model:
  env: EnvironmentArrays,
  # In:
  worldid: int,
  exposed: wp.vec3,
  graded: int,
) -> wp.vec3:
  """Exposed scene-linear HDR -> display-linear [0, 1], with grading when `graded != 0`."""
  if graded != 0:
    c = transform.grade(batched1d(env.look, worldid), color.sanitize_hdr(exposed))
    return color.display_transform(c, env.params.tone_mapper)
  return color.display_transform(exposed, env.params.tone_mapper)


@wp.func
def _exposed(
  # In:
  src: Source,
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  intrinsics: wp.array2d[wp.vec4],
  world: int,
  cam: int,
  x: int,
  y: int,
  i: int,
  width: int,
  height: int,
) -> wp.vec3:
  """Pixel i's (x, y) exposed color (its chromatic aberration's channel positions around the
  camera's optical principal point)."""
  c = exposure_source.fetch(src, world, cam, i)
  strength = env.look[table_row(world, env.look.shape[0])].aberration
  if strength != 0.0:
    center = lens.principal_point(src.lens[cam], batched(intrinsics, world, cam), width, height)
    ab = lens.channel_positions(x, y, center, strength)
    red = exposure_source.sample(src, world, cam, width, height, wp.vec2(ab[0, 0], ab[0, 1]))
    blue = exposure_source.sample(src, world, cam, width, height, wp.vec2(ab[1, 0], ab[1, 1]))
    c = wp.vec3(red[0], c[1], blue[2])
  return c * scale[world, cam]


@wp.func
def _write(
  # In:
  src: Source,
  env: EnvironmentArrays,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  world: int,
  cam: int,
  i: int,
  width: int,
  height: int,
  c: wp.vec3,
  graded: int,
  # Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
):
  """Writes pixel i's scene-linear exposed HDR (when `exposed_out` is allocated for the sensor
  pass) and its displayed color `c` (with optional fused 3D LUT) in the output word's layout."""
  adr = src.lens[cam].adr + i
  if exposed_out.shape[0] > 0:
    exposed_out[world, adr] = c
  a = float(1.0)
  if out_on(out.bits, wp.static(OUT_ALPHA)):
    a = color.unpack_rgba(u32s(out, out.table.rgb)[world, adr])[3]
  shown = _display(env, world, c, graded)
  shown = lut_lib.apply_fused_display_lut(lut_table, lut_indices, lut_params, world, c, shown)
  write_display(out, world, adr, src.lens[cam].adr, width * height, shown, a)


_DISPLAY_OPTS: Final = {"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4}


@functools.cache
def make_display(*, ao: bool) -> wp.Kernel:
  """The deferred display kernel, with contact AO (`ao`: in its own module so AO off compiles
  none of `contact`) or without (source kind and grading are runtime flags)."""
  # Bind `contact.apply` only when `ao=True` so Warp's AST scanner never references `contact`
  # in the AO-off module.
  apply_ao = contact.apply if ao else cast("Callable[..., wp.vec3]", None)

  @wp.kernel(module="unique", enable_backward=False, module_options=_DISPLAY_OPTS)
  @concrete(proxies=contact.Proxies if ao else int)
  def deferred_display(
    # In:
    src: Source,
    env: EnvironmentArrays,
    scale: wp.array2d[float],
    intrinsics: wp.array2d[wp.vec4],
    proxies: contact.Proxies,
    strength: float,
    bloom_mip: wp.array3d[wp.vec4h],
    bloom_scale: float,
    lut_table: wp.array2d[wp.vec3],
    lut_indices: wp.array1d[int],
    lut_params: wp.array1d[lut_lib.Lut3DParams],
    graded: int,
    cam: int,
    width: int,
    height: int,
    first: int,
    # Out:
    out: OutputArrays,
    exposed_out: wp.array2d[wp.vec3],
  ):
    """Pixel `first` + j of camera `cam` of launch unit `unit`'s world (see the module doc;
    `first`: the launch's first pixel, `Imaging.run`'s bands; pass `cam = -ncam` to batch `ncam`
    uniform-resolution cameras over `(nunit * ncam, b - a)`)."""
    row_id, j = wp.tid()
    if cam < 0:
      ncam = -cam
      unit = row_id // ncam
      c_id = row_id - unit * ncam
    else:
      unit = row_id
      c_id = cam
    i = first + j
    world = exposure_source.unit_world(src, unit)
    if world < 0 or skipped(out, world) or (src.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
      return
    y = i // width
    x = i - y * width
    c = _exposed(src, env, scale, intrinsics, world, c_id, x, y, i, width, height)
    if wp.static(ao):
      c = apply_ao(
        c, out, proxies, src.lens[c_id], world, c_id, src.lens[c_id].adr, x, y, width, height, strength, wp.vec2(0.0, 0.0)
      )
    if bloom_scale > 0.0:
      u = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(width)
      v = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(height)
      b_row = world * (-cam) + c_id if cam < 0 else world
      c = c + bloom_lib.sample_bilinear(bloom_mip, b_row, u, v) * bloom_scale
    _write(src, env, lut_table, lut_indices, lut_params, world, c_id, i, width, height, c, graded, out, exposed_out)

  return deferred_display


deferred_display: Final = make_display(ao=False)


_TAA_TILE: Final = 16
_TAA_APRON: Final = 18
_TAA_APRON_N: Final = 324
_TAA_BLOCK_DIM: Final = 256
# 2 * _TAA_BLOCK_DIM so every cooperative `while k < _TAA_SMEM_N` fill runs the exact
# same iteration count on all 256 CUDA lanes (Warp's `tile_element_assign` emits a
# block-wide tile sync on every write, so a non-multiple-of-256 loop deadlocks CUDA!).
_TAA_SMEM_N: Final = 512


@wp.func_native(
  """
  #ifdef __CUDA_ARCH__
  __syncthreads();
  #endif
  """
)
def _block_sync() -> None:
  """CUDA block barrier for 16x16 shared-memory tile (no-op on CPU)."""
  ...


@wp.func(inline=True)
def _bilateral_weight(z_tap: float, z_c: float, is_miss: bool) -> float:
  """Depth-aware bilateral upsample weight (0 for sky/miss taps; sharp edge stop on jumps)."""
  if is_miss:
    return 0.0
  dz = wp.abs(z_tap - z_c) / wp.max(z_c, 1.0e-3)
  return 1.0 / (1.0 + 625.0 * dz * dz)


@wp.func(inline=True)
def _upsample_ao_vis_taps(
  ao_vis: wp.array2d[wp.uint8],
  world: int,
  ao_base: int,
  ao_hw: int,
  hx0: int,
  hy0: int,
  odd_x: bool,
  odd_y: bool,
  zc: float,
  z_xm: float,
  z_xp: float,
  z_ym: float,
  z_yp: float,
  z00: float,
  z10: float,
  z01: float,
  z11: float,
  lens_c: Lens,
  radial: bool,
  miss_far: bool,
  depth_half: bool,
) -> float:
  """Depth-aware 2x2 bilateral upsample of half-res `ao_vis` from smem-loaded neighbor depths."""
  if camera.is_depth_miss(zc, lens_c, radial, miss_far, depth_half):
    return 1.0
  inv_255 = wp.static(1.0 / 255.0)
  if not odd_x and not odd_y:
    return float(ao_vis[world, ao_base + hy0 * ao_hw + hx0]) * inv_255
  if odd_x and not odd_y:
    w0 = _bilateral_weight(z_xm, zc, camera.is_depth_miss(z_xm, lens_c, radial, miss_far, depth_half))
    w1 = _bilateral_weight(z_xp, zc, camera.is_depth_miss(z_xp, lens_c, radial, miss_far, depth_half))
    ws = w0 + w1
    if ws <= 0.0:
      return 1.0
    v0 = float(ao_vis[world, ao_base + hy0 * ao_hw + hx0]) * inv_255
    v1 = float(ao_vis[world, ao_base + hy0 * ao_hw + (hx0 + 1)]) * inv_255
    return (v0 * w0 + v1 * w1) / ws
  if not odd_x and odd_y:
    w0 = _bilateral_weight(z_ym, zc, camera.is_depth_miss(z_ym, lens_c, radial, miss_far, depth_half))
    w1 = _bilateral_weight(z_yp, zc, camera.is_depth_miss(z_yp, lens_c, radial, miss_far, depth_half))
    ws = w0 + w1
    if ws <= 0.0:
      return 1.0
    v0 = float(ao_vis[world, ao_base + hy0 * ao_hw + hx0]) * inv_255
    v1 = float(ao_vis[world, ao_base + (hy0 + 1) * ao_hw + hx0]) * inv_255
    return (v0 * w0 + v1 * w1) / ws
  w00 = _bilateral_weight(z00, zc, camera.is_depth_miss(z00, lens_c, radial, miss_far, depth_half))
  w10 = _bilateral_weight(z10, zc, camera.is_depth_miss(z10, lens_c, radial, miss_far, depth_half))
  w01 = _bilateral_weight(z01, zc, camera.is_depth_miss(z01, lens_c, radial, miss_far, depth_half))
  w11 = _bilateral_weight(z11, zc, camera.is_depth_miss(z11, lens_c, radial, miss_far, depth_half))
  ws = w00 + w10 + w01 + w11
  if ws <= 0.0:
    return 1.0
  r0 = ao_base + hy0 * ao_hw
  r1 = ao_base + (hy0 + 1) * ao_hw
  v00 = float(ao_vis[world, r0 + hx0]) * inv_255
  v10 = float(ao_vis[world, r0 + hx0 + 1]) * inv_255
  v01 = float(ao_vis[world, r1 + hx0]) * inv_255
  v11 = float(ao_vis[world, r1 + hx0 + 1]) * inv_255
  return (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) / ws


@wp.kernel(module="unique", enable_backward=False, module_options=_DISPLAY_OPTS)
def deferred_taa_display(  # noqa: C901, PLR0915 (16x16 smem-tiled fused TAA + AO + Bloom + Display)
  # In:
  src: Source,
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  tmp: Temporal,
  ao_vis: wp.array2d[wp.uint8],
  ao_strength: float,
  ao_hw: int,
  ao_hh: int,
  ao_adr: int,
  bloom_mip: wp.array3d[wp.vec4h],
  bloom_scale: float,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  cam: int,
  width: int,
  height: int,
  # Out / In-Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
):
  """16x16 shared-memory-tiled (`18x18` apron, 5.1 KiB SMEM) fused TAA + depth-bilateral half-res
  Contact AO + pre-TAA Bloom composite + exposure + grading + tone-map + LUT + display write.
  Zero `contact.Proxies`/`box_occlusion` code or `.local` spills; 7.1x fewer 3x3 global HDR/depth
  reads; computes `_hdr_compress`+`rgb_to_ycocg` once per apron texel instead of 9x."""
  row_id, tile_y, tile_x, lane = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = row_id // ncam
    c_id = row_id - unit * ncam
    ao_base = c_id * (ao_hw * ao_hh)
  else:
    unit = row_id
    c_id = cam
    ao_base = ao_adr
  world = exposure_source.unit_world(src, unit)
  if world < 0 or skipped(out, world) or (src.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return

  sm_z = wp.tile_zeros(shape=(512,), dtype=float, storage="shared")
  sm_y0 = wp.tile_zeros(shape=(512,), dtype=float, storage="shared")
  sm_y1 = wp.tile_zeros(shape=(512,), dtype=float, storage="shared")
  sm_y2 = wp.tile_zeros(shape=(512,), dtype=float, storage="shared")

  a_scale = scale[world % scale.shape[0], c_id % scale.shape[1]]
  manual_exp = exposure_source.manual_exposure(src, world, c_id)
  disp_exp = manual_exp * a_scale
  exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  lens_c = src.lens[c_id]
  c_adr = lens_c.adr
  cur_slot = tmp.frame[world] % 2
  is_reset = tmp.reset_history[world] != wp.uint8(0) or tmp.count[world, c_id] == 0
  radial = out_on(out.bits, wp.static(OUT_DEPTH_RADIAL))
  miss_far = out_on(out.bits, wp.static(OUT_MISS_FAR))
  depth_half = out_half(out.half, wp.static(OUT_DEPTH))

  lanes = wp.block_dim()
  bx0 = tile_x * wp.static(_TAA_TILE)
  by0 = tile_y * wp.static(_TAA_TILE)

  # Phase 1: cooperative load of 18x18 depth apron (coalesced, 100% block-uniform loop).
  k = lane
  while k < wp.static(_TAA_SMEM_N):
    z_val = float(0.0)
    if k < wp.static(_TAA_APRON_N):
      ly = k // wp.static(_TAA_APRON)
      lx = k - ly * wp.static(_TAA_APRON)
      gx = wp.clamp(bx0 + lx - 1, 0, width - 1)
      gy = wp.clamp(by0 + ly - 1, 0, height - 1)
      z_val = taa_lib._read_depth(out, world, c_adr + gy * width + gx)
    sm_z[k] = z_val
    k += lanes
  _block_sync()

  # Uniform reset fast path: skip YCoCg smem fill and 3x3 stats entirely.
  if is_reset:
    p = lane
    while p < wp.static(_TAA_BLOCK_DIM):
      ty = p >> 4
      tx = p & 15
      x = bx0 + tx
      y = by0 + ty
      if x < width and y < height:
        i = y * width + x
        adr = c_adr + i
        cur_hdr = color.sanitize_hdr(_read_hdr(out, world, adr))
        if ao_strength > 0.0:
          lx_r = tx + 1
          ly_r = ty + 1
          hx0_r = x >> 1
          hy0_r = y >> 1
          ox_r = (x & 1) != 0 and (hx0_r + 1) < ao_hw
          oy_r = (y & 1) != 0 and (hy0_r + 1) < ao_hh
          vis = _upsample_ao_vis_taps(
            ao_vis,
            world,
            ao_base,
            ao_hw,
            hx0_r,
            hy0_r,
            ox_r,
            oy_r,
            sm_z[ly_r * 18 + lx_r],
            sm_z[ly_r * 18 + (lx_r - 1)],
            sm_z[ly_r * 18 + (lx_r + 1)],
            sm_z[(ly_r - 1) * 18 + lx_r],
            sm_z[(ly_r + 1) * 18 + lx_r],
            sm_z[(ly_r - 1) * 18 + (lx_r - 1)],
            sm_z[(ly_r - 1) * 18 + (lx_r + 1)],
            sm_z[(ly_r + 1) * 18 + (lx_r - 1)],
            sm_z[(ly_r + 1) * 18 + (lx_r + 1)],
            lens_c,
            radial,
            miss_far,
            depth_half,
          )
          if vis < 1.0:
            cur_hdr = wp.cw_mul(cur_hdr, contact.vis_to_attenuation(cur_hdr * exp_s, out, world, adr, vis, ao_strength))
        history[world, cur_slot, adr] = taa_lib._pack_hdr(cur_hdr)
        hist_len[world, cur_slot, adr] = wp.uint8(1)
        c_disp = cur_hdr * disp_exp
        if bloom_scale > 0.0:
          u = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(width)
          v = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(height)
          b_row = world * (-cam) + c_id if cam < 0 else world
          c_disp = c_disp + bloom_lib.sample_bilinear(bloom_mip, b_row, u, v) * bloom_scale
        _write(src, env, lut_table, lut_indices, lut_params, world, c_id, i, width, height, c_disp, graded, out, exposed_out)
      p += lanes
    return

  # Phase 2: cooperative load of 18x18 HDR -> optional bilateral AO -> log-compress -> YCoCg smem.
  # 100% block-uniform loop (`_TAA_SMEM_N = 2 * _TAA_BLOCK_DIM`) so Warp's per-write tile barrier
  # never executes under divergent lane masks on CUDA.
  k = lane
  while k < wp.static(_TAA_SMEM_N):
    ycc = wp.vec3(0.0)
    if k < wp.static(_TAA_APRON_N):
      ly = k // wp.static(_TAA_APRON)
      lx = k - ly * wp.static(_TAA_APRON)
      gx = wp.clamp(bx0 + lx - 1, 0, width - 1)
      gy = wp.clamp(by0 + ly - 1, 0, height - 1)
      gadr = c_adr + gy * width + gx
      raw_hdr = color.sanitize_hdr(_read_hdr(out, world, gadr))
      if ao_strength > 0.0:
        hx0 = gx >> 1
        hy0 = gy >> 1
        ox = (gx & 1) != 0 and (hx0 + 1) < ao_hw and lx > 0 and lx < 17
        oy = (gy & 1) != 0 and (hy0 + 1) < ao_hh and ly > 0 and ly < 17
        lxm = wp.max(lx - 1, 0)
        lxp = wp.min(lx + 1, 17)
        lym = wp.max(ly - 1, 0)
        lyp = wp.min(ly + 1, 17)
        vis = _upsample_ao_vis_taps(
          ao_vis,
          world,
          ao_base,
          ao_hw,
          hx0,
          hy0,
          ox,
          oy,
          sm_z[ly * 18 + lx],
          sm_z[ly * 18 + lxm],
          sm_z[ly * 18 + lxp],
          sm_z[lym * 18 + lx],
          sm_z[lyp * 18 + lx],
          sm_z[lym * 18 + lxm],
          sm_z[lym * 18 + lxp],
          sm_z[lyp * 18 + lxm],
          sm_z[lyp * 18 + lxp],
          lens_c,
          radial,
          miss_far,
          depth_half,
        )
        if vis < 1.0:
          raw_hdr = wp.cw_mul(raw_hdr, contact.vis_to_attenuation(raw_hdr * exp_s, out, world, gadr, vis, ao_strength))
      ycc = taa_lib.rgb_to_ycocg(taa_lib._hdr_compress_clean(raw_hdr * exp_s))
    sm_y0[k] = ycc[0]
    sm_y1[k] = ycc[1]
    sm_y2[k] = ycc[2]
    k += lanes
  _block_sync()

  # Phase 3: 16x16 TAA resolve using 100% smem-resident 3x3 neighborhood + optional Bloom + Display.
  inv_n = wp.static(1.0 / 9.0)
  p = lane
  while p < wp.static(_TAA_BLOCK_DIM):
    ty = p >> 4
    tx = p & 15
    x = bx0 + tx
    y = by0 + ty
    if x < width and y < height:
      i = y * width + x
      adr = c_adr + i
      cx = tx + 1
      cy = ty + 1
      best_z = float(1.0e30)
      max_z = float(0.0)
      center_z = float(0.0)
      any_hit = bool(False)
      any_miss = bool(False)
      best_adr = adr
      m1 = wp.vec3(0.0)
      m2 = wp.vec3(0.0)
      for dy in range(-1, 2):
        s_row = (cy + dy) * wp.static(_TAA_APRON)
        ny = wp.clamp(y + dy, 0, height - 1)
        g_row = c_adr + ny * width
        for dx in range(-1, 2):
          sk = s_row + (cx + dx)
          nz = sm_z[sk]
          is_hit = not camera.is_depth_miss(nz, lens_c, radial, miss_far, depth_half)
          if is_hit:
            any_hit = True
            if nz < best_z:
              best_z = nz
              best_adr = g_row + wp.clamp(x + dx, 0, width - 1)
            if nz > max_z:
              max_z = nz
          else:
            any_miss = True
          if dx == 0 and dy == 0:
            center_z = wp.where(is_hit, wp.min(nz, wp.static(HALF_MAX)), 0.0)
          nycc = wp.vec3(sm_y0[sk], sm_y1[sk], sm_y2[sk])
          m1 += nycc
          m2 += wp.cw_mul(nycc, nycc)
      mu = m1 * inv_n
      sigma = wp.vec3(
        wp.sqrt(wp.max(m2[0] * inv_n - mu[0] * mu[0], 0.0)),
        wp.sqrt(wp.max(m2[1] * inv_n - mu[1] * mu[1], 0.0)),
        wp.sqrt(wp.max(m2[2] * inv_n - mu[2] * mu[2], 0.0)),
      )
      is_depth_edge = (any_hit and any_miss) or (any_hit and (max_z - best_z) > 0.10 * wp.max(best_z, 1.0e-3))
      ck = cy * wp.static(_TAA_APRON) + cx
      cur_ycc = wp.vec3(sm_y0[ck], sm_y1[ck], sm_y2[ck])
      cur_tm = wp.max(taa_lib.ycocg_to_rgb(cur_ycc), wp.vec3(0.0))
      cur_hdr = taa_lib._hdr_uncompress(cur_tm) / exp_s
      c_disp = taa_lib.resolve_from_stats(
        out,
        tmp,
        world,
        c_adr,
        x,
        y,
        adr,
        width,
        height,
        exp_s,
        disp_exp,
        cur_hdr,
        cur_tm,
        cur_ycc,
        best_adr,
        mu,
        sigma,
        is_depth_edge,
        center_z,
        history,
        hist_len,
      )
      if bloom_scale > 0.0:
        u = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(width)
        v = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(height)
        b_row = world * (-cam) + c_id if cam < 0 else world
        c_disp = c_disp + bloom_lib.sample_bilinear(bloom_mip, b_row, u, v) * bloom_scale
      _write(src, env, lut_table, lut_indices, lut_params, world, c_id, i, width, height, c_disp, graded, out, exposed_out)
    p += lanes


@wp.func(inline=True)
def _cpu_hdr_with_ao(
  out: OutputArrays,
  ao_vis: wp.array2d[wp.uint8],
  ao_strength: float,
  ao_base: int,
  ao_hw: int,
  ao_hh: int,
  lens_c: Lens,
  radial: bool,
  miss_far: bool,
  depth_half: bool,
  world: int,
  c_adr: int,
  width: int,
  height: int,
  gx: int,
  gy: int,
  exp_s: float,
) -> wp.vec3:
  """Reads linear HDR at `(gx, gy)` and applies decoupled half-res bilateral Contact AO."""
  gadr = c_adr + gy * width + gx
  raw_hdr = color.sanitize_hdr(_read_hdr(out, world, gadr))
  if ao_strength > 0.0:
    hx0 = gx >> 1
    hy0 = gy >> 1
    ox = (gx & 1) != 0 and (hx0 + 1) < ao_hw
    oy = (gy & 1) != 0 and (hy0 + 1) < ao_hh
    gxm = wp.max(gx - 1, 0)
    gxp = wp.min(gx + 1, width - 1)
    gym = wp.max(gy - 1, 0)
    gyp = wp.min(gy + 1, height - 1)
    r0 = c_adr + gym * width
    r1 = c_adr + gy * width
    r2 = c_adr + gyp * width
    vis = _upsample_ao_vis_taps(
      ao_vis,
      world,
      ao_base,
      ao_hw,
      hx0,
      hy0,
      ox,
      oy,
      taa_lib._read_depth(out, world, r1 + gx),
      taa_lib._read_depth(out, world, r1 + gxm),
      taa_lib._read_depth(out, world, r1 + gxp),
      taa_lib._read_depth(out, world, r0 + gx),
      taa_lib._read_depth(out, world, r2 + gx),
      taa_lib._read_depth(out, world, r0 + gxm),
      taa_lib._read_depth(out, world, r0 + gxp),
      taa_lib._read_depth(out, world, r2 + gxm),
      taa_lib._read_depth(out, world, r2 + gxp),
      lens_c,
      radial,
      miss_far,
      depth_half,
    )
    if vis < 1.0:
      raw_hdr = wp.cw_mul(raw_hdr, contact.vis_to_attenuation(raw_hdr * exp_s, out, world, gadr, vis, ao_strength))
  return raw_hdr


@wp.kernel(module="unique", enable_backward=False, module_options=_DISPLAY_OPTS)
def deferred_taa_display_cpu(  # noqa: PLR0915 (non-tiled CPU-banded fused TAA + AO + Bloom + Display)
  # In:
  src: Source,
  env: EnvironmentArrays,
  scale: wp.array2d[float],
  tmp: Temporal,
  ao_vis: wp.array2d[wp.uint8],
  ao_strength: float,
  ao_hw: int,
  ao_hh: int,
  ao_adr: int,
  bloom_mip: wp.array3d[wp.vec4h],
  bloom_scale: float,
  lut_table: wp.array2d[wp.vec3],
  lut_indices: wp.array1d[int],
  lut_params: wp.array1d[lut_lib.Lut3DParams],
  graded: int,
  cam: int,
  width: int,
  height: int,
  y_off: int,
  # Out / In-Out:
  out: OutputArrays,
  exposed_out: wp.array2d[wp.vec3],
  history: wp.array3d[wp.uint32],
  hist_len: wp.array3d[wp.uint8],
):
  """Thread-safe non-tiled CPU fused TAA + bilateral Contact AO + Bloom + Display kernel.

  Avoids Warp's process-global CPU tile shared-memory arena (`wp.launch_tiled`), allowing
  `launch_bands` to scale linearly across all CPU cores with exact parity to
  `deferred_taa_display`."""
  row_id, dy_band, x = wp.tid()
  y = y_off + dy_band
  if cam < 0:
    ncam = -cam
    unit = row_id // ncam
    c_id = row_id - unit * ncam
    ao_base = c_id * (ao_hw * ao_hh)
  else:
    unit = row_id
    c_id = cam
    ao_base = ao_adr
  world = exposure_source.unit_world(src, unit)
  if world < 0 or skipped(out, world) or (src.lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return

  a_scale = scale[world % scale.shape[0], c_id % scale.shape[1]]
  manual_exp = exposure_source.manual_exposure(src, world, c_id)
  disp_exp = manual_exp * a_scale
  exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  lens_c = src.lens[c_id]
  c_adr = lens_c.adr
  cur_slot = tmp.frame[world] % 2
  is_reset = tmp.reset_history[world] != wp.uint8(0) or tmp.count[world, c_id] == 0
  radial = out_on(out.bits, wp.static(OUT_DEPTH_RADIAL))
  miss_far = out_on(out.bits, wp.static(OUT_MISS_FAR))
  depth_half = out_half(out.half, wp.static(OUT_DEPTH))
  i = y * width + x
  adr = c_adr + i

  if is_reset:
    cur_hdr = _cpu_hdr_with_ao(
      out,
      ao_vis,
      ao_strength,
      ao_base,
      ao_hw,
      ao_hh,
      lens_c,
      radial,
      miss_far,
      depth_half,
      world,
      c_adr,
      width,
      height,
      x,
      y,
      exp_s,
    )
    history[world, cur_slot, adr] = taa_lib._pack_hdr(cur_hdr)
    hist_len[world, cur_slot, adr] = wp.uint8(1)
    c_disp = cur_hdr * disp_exp
    if bloom_scale > 0.0:
      u = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(width)
      v = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(height)
      b_row = world * (-cam) + c_id if cam < 0 else world
      c_disp = c_disp + bloom_lib.sample_bilinear(bloom_mip, b_row, u, v) * bloom_scale
    _write(src, env, lut_table, lut_indices, lut_params, world, c_id, i, width, height, c_disp, graded, out, exposed_out)
    return

  inv_n = wp.static(1.0 / 9.0)
  best_z = float(1.0e30)
  max_z = float(0.0)
  center_z = float(0.0)
  any_hit = bool(False)
  any_miss = bool(False)
  best_adr = adr
  m1 = wp.vec3(0.0)
  m2 = wp.vec3(0.0)
  cur_ycc = wp.vec3(0.0)
  for dy in range(-1, 2):
    ny = wp.clamp(y + dy, 0, height - 1)
    g_row = c_adr + ny * width
    for dx in range(-1, 2):
      nx = wp.clamp(x + dx, 0, width - 1)
      nadr = g_row + nx
      nz = taa_lib._read_depth(out, world, nadr)
      is_hit = not camera.is_depth_miss(nz, lens_c, radial, miss_far, depth_half)
      if is_hit:
        any_hit = True
        if nz < best_z:
          best_z = nz
          best_adr = nadr
        if nz > max_z:
          max_z = nz
      else:
        any_miss = True
      if dx == 0 and dy == 0:
        center_z = wp.where(is_hit, wp.min(nz, wp.static(HALF_MAX)), 0.0)
      raw_hdr = _cpu_hdr_with_ao(
        out,
        ao_vis,
        ao_strength,
        ao_base,
        ao_hw,
        ao_hh,
        lens_c,
        radial,
        miss_far,
        depth_half,
        world,
        c_adr,
        width,
        height,
        nx,
        ny,
        exp_s,
      )
      nycc = taa_lib.rgb_to_ycocg(taa_lib._hdr_compress_clean(raw_hdr * exp_s))
      if dx == 0 and dy == 0:
        cur_ycc = nycc
      m1 += nycc
      m2 += wp.cw_mul(nycc, nycc)
  mu = m1 * inv_n
  sigma = wp.vec3(
    wp.sqrt(wp.max(m2[0] * inv_n - mu[0] * mu[0], 0.0)),
    wp.sqrt(wp.max(m2[1] * inv_n - mu[1] * mu[1], 0.0)),
    wp.sqrt(wp.max(m2[2] * inv_n - mu[2] * mu[2], 0.0)),
  )
  is_depth_edge = (any_hit and any_miss) or (any_hit and (max_z - best_z) > 0.10 * wp.max(best_z, 1.0e-3))
  cur_tm = wp.max(taa_lib.ycocg_to_rgb(cur_ycc), wp.vec3(0.0))
  cur_hdr = taa_lib._hdr_uncompress(cur_tm) / exp_s
  c_disp = taa_lib.resolve_from_stats(
    out,
    tmp,
    world,
    c_adr,
    x,
    y,
    adr,
    width,
    height,
    exp_s,
    disp_exp,
    cur_hdr,
    cur_tm,
    cur_ycc,
    best_adr,
    mu,
    sigma,
    is_depth_edge,
    center_z,
    history,
    hist_len,
  )
  if bloom_scale > 0.0:
    u = (float(x) + 0.5) * float(bloom_mip.shape[2]) / float(width)
    v = (float(y) + 0.5) * float(bloom_mip.shape[1]) / float(height)
    b_row = world * (-cam) + c_id if cam < 0 else world
    c_disp = c_disp + bloom_lib.sample_bilinear(bloom_mip, b_row, u, v) * bloom_scale
  _write(src, env, lut_table, lut_indices, lut_params, world, c_id, i, width, height, c_disp, graded, out, exposed_out)


@functools.cache
def make_taa_display(*, ao: bool = False) -> wp.Kernel:
  """Returns the single 16x16 shared-memory-tiled fused TAA + display kernel (Contact AO is
  decoupled into `contact.half_res_vis_kernel`, keeping `deferred_taa_display` 100% spill-free)."""
  del ao
  return deferred_taa_display


def source_kind(layout: OutputLayout) -> int:
  """The source the deferred display reads under this output layout (`exposure_source` kinds:
  the "hdr" output's dtype)."""
  if layout.bits & OUT_HDR_SQRT:
    return exposure_source.HDR_SQRT16
  return exposure_source.HDR16 if layout.is_half("hdr") else exposure_source.HDR


# Every source `source_kind` returns: the render's "hdr" image (its dtype is the output word's:
# one more output or dtype changes the source, not the kernels).
SOURCE_KINDS: Final = (
  exposure_source.HDR,
  exposure_source.HDR16,
  exposure_source.HDR_SQRT16,
  exposure_source.HDR_TAA_SQRT16,
)


def can_fuse_taa(
  settings: RenderSettings,
  *,
  has_taa: bool = True,
  has_history: bool = True,
  sensor_pixel_on: bool = False,
  per_world_aberration: bool = False,
) -> bool:
  """Single source of truth for whether TAA + half-res Contact AO + Pre-TAA Bloom + display fuses
  into one `deferred_taa_display` kernel launch (shared by `first_frame_kernels` and `Renderer`)."""
  post_dof = settings.post.dof_aperture > 0.0 and settings.post.dof_mode == "post"
  need_taa_wb = settings.outputs.hdr is not None or settings.post.sss_strength > 0.0 or post_dof or sensor_pixel_on
  return (
    settings.taa_enabled()
    and not settings.tsr_enabled()
    and has_taa
    and has_history
    and not need_taa_wb
    and (settings.outputs.rgb is not None or settings.outputs.luminance is not None)
    and settings.sensor.aberration <= 0.0
    and not per_world_aberration
  )


def can_fuse_tsr(
  settings: RenderSettings,
  *,
  has_tsr: bool = True,
  has_history: bool = True,
  sensor_pixel_on: bool = False,
  per_world_aberration: bool = False,
) -> bool:
  """Single source of truth for whether TSR HR resolve + display/grading/LUT fuses into
  `tsr_resolve_hr_display`, eliminating the separate `post_deferred_display` pass."""
  post_dof = settings.post.dof_aperture > 0.0 and settings.post.dof_mode == "post"
  return (
    settings.tsr_enabled()
    and has_tsr
    and has_history
    and not sensor_pixel_on
    and settings.post.sss_strength <= 0.0
    and not post_dof
    and (settings.outputs.rgb is not None or settings.outputs.luminance is not None)
    and settings.post.bloom_strength <= 0.0
    and settings.sensor.aberration <= 0.0
    and not per_world_aberration
  )


def first_frame_kernels(settings: RenderSettings) -> list[wp.Kernel]:
  """The deferred display's kernels under `settings` (`warmup`): compiles only what `settings`
  actually executes on frame 1 (empty when `deferred_display()` is off)."""
  if not settings.deferred_display():
    return []
  ao = settings.contact_ao() > 0.0
  bloom = settings.post.bloom_strength > 0.0
  sss = settings.post.sss_strength > 0.0
  dof = settings.post.dof_aperture > 0.0 and settings.post.dof_mode == "post"
  tsr_on = settings.tsr_enabled()
  taa_fused = can_fuse_taa(settings, sensor_pixel_on=settings.sensor.color())
  tsr_fused = can_fuse_tsr(settings, sensor_pixel_on=settings.sensor.color())
  if taa_fused:
    out: list[wp.Kernel] = [deferred_taa_display]
    if ao:
      out.append(contact.half_res_vis_kernel)
  elif settings.taa_enabled() and not tsr_on:
    out = [taa_lib.make_resolve_ao() if ao else taa_lib.taa_resolve, make_display(ao=False)]
  elif tsr_on:
    tsr_ks: list[wp.Kernel] = [
      tsr_lib.tsr_analysis_lr,
      tsr_lib.tsr_resolve_hr_display if tsr_fused else tsr_lib.tsr_resolve_hr,
    ]
    if settings.aa.tsr_variant() == "v2":
      tsr_ks.append(tsr_lib.tsr_predict_v2)
    if ao:
      tsr_ks.append(contact.apply_hdr_kernel)
    out = tsr_ks if tsr_fused else [*tsr_ks, make_display(ao=False)]
  else:
    out = [make_display(ao=ao)]
  if settings.auto_exposure():
    out.extend((exposure_lib.meter, *exposure_lib.STATE_KERNELS))
  gather = [contact.gather_kernel, contact.group_kernel, contact.group_rect_kernel, contact.bin_kernel] if ao else []
  bloom_kernels = [bloom_lib.extract_source, *bloom_lib.PYRAMID_KERNELS] if bloom else []
  sss_kernels = list(sss_lib.FLAT_KERNELS) if sss else []
  dof_kernels = list(dof_lib.FLAT_KERNELS) if dof else []
  return [*out, *gather, *bloom_kernels, *sss_kernels, *dof_kernels]


def reachable_kernels() -> list[wp.Kernel]:
  """Every deferred display kernel a run-time setting change reaches, whatever the settings: the
  display with and without contact AO, the exposure meter and state kernels, the soft area
  shadows' filter (`area.apply_kernel`), the contact AO's proxy gather, grouping, rect projection,
  binning, half-res visibility and pre-TSR apply kernels, standalone TAA/TSR kernels, the bloom
  extract and pyramid kernels, and the separable SSS and tiled post-DoF kernels."""
  displays = [
    make_display(ao=False),
    make_display(ao=True),
    deferred_taa_display,
    taa_lib.make_resolve_ao(),
    *tsr_lib.TSR_KERNELS,
  ]
  state = [exposure_lib.meter, *exposure_lib.STATE_KERNELS]
  ao = (
    contact.gather_kernel,
    contact.group_kernel,
    contact.group_rect_kernel,
    contact.bin_kernel,
    contact.half_res_vis_kernel,
    contact.apply_hdr_kernel,
  )
  bloom_kernels = (bloom_lib.extract_source, *bloom_lib.PYRAMID_KERNELS)
  extra = [area.apply_kernel, *ao, *bloom_kernels, *sss_lib.FLAT_KERNELS, *dof_lib.FLAT_KERNELS]
  return [*displays, *state, *extra]


@final
class Imaging:
  """The deferred display of a Renderer: its exposure state and the per-frame launches (see the
  module doc). Built only when `deferred_display()` is on."""

  def __init__(self, device: wp.Device, nworld: int, sizes: list[tuple[int, int]]) -> None:
    """Empty state for `nworld` worlds of cameras of `sizes` ((W, H) each)."""
    self.device, self.nworld, self.sizes = device, nworld, list(sizes)
    self.total = sum(w * h for w, h in self.sizes)
    self.auto: exposure_lib.AutoExposure | None = None
    self.ones: wp.array[float, [int, int]] = wp.ones((nworld, len(sizes)), dtype=float, device=device)
    self.placeholders = Placeholders(device)
    self._sizes: wp.array[wp.vec2i, [int]] = wp.array([wp.vec2i(w, h) for w, h in self.sizes], dtype=wp.vec2i, device=device)
    self._no_intrinsics: wp.array[wp.vec4, [int, int]] = wp.zeros((1, max(len(sizes), 1)), dtype=wp.vec4, device=device)
    self._no_exposed: wp.array[wp.vec3, [int, int]] = wp.zeros((0, 0), dtype=wp.vec3, device=device)
    self.exposed: wp.array[wp.vec3, [int, int]] = self._no_exposed
    self._bloom: list[bloom_lib.Bloom] | None = None
    self._bloom_batched: bloom_lib.Bloom | None = None
    self._uniform_cams = len(self.sizes) >= 2 and all(sz == self.sizes[0] for sz in self.sizes)
    self.handoff: DeferredHandoff | None = None
    self._sss: list[sss_lib.SeparableSSS] | None = None
    self._sss_batched: sss_lib.SeparableSSS | None = None
    self._dof: list[dof_lib.TiledDoF] | None = None
    self._dof_batched: dof_lib.TiledDoF | None = None
    self._hdr_fx_scratch: wp.array[wp.vec3, [int, int]] | None = None
    self._ao_half_sizes: list[tuple[int, int]] = [(max(1, (w + 1) // 2), max(1, (h + 1) // 2)) for w, h in self.sizes]
    self._ao_half_adr: list[int] = [sum(w * h for w, h in self._ao_half_sizes[:c]) for c in range(len(self._ao_half_sizes))]
    self._ao_half_total = sum(w * h for w, h in self._ao_half_sizes)
    self._ao_adr: list[int] = [sum(w * h for w, h in self.sizes[:c]) for c in range(len(self.sizes))]
    self._ao_vis: wp.array[wp.uint8, [int, int]] | None = None
    self.settings: RenderSettings | None = None

  def configure(self, settings: RenderSettings, *, need_exposed: bool | None = None) -> None:  # noqa: C901, PLR0915 (allocates deferred post stages)
    """(Re)allocates what the settings use; kept state survives runtime changes."""
    if not settings.auto_exposure():
      self.auto = None
    elif self.auto is None:
      self.auto = exposure_lib.AutoExposure(self.device, self.nworld, len(self.sizes))
    if self.auto is not None:
      self.auto.configure(settings.exposure)
    want_exposed = settings.sensor.color() if need_exposed is None else need_exposed
    if want_exposed:
      if self.exposed.shape != (self.nworld, self.total):
        self.exposed = wp.zeros((self.nworld, self.total), dtype=wp.vec3, device=self.device)
    else:
      self.exposed = self._no_exposed
    if settings.post.bloom_strength > 0.0:
      if self._uniform_cams:
        if self._bloom_batched is None:
          w0, h0 = self.sizes[0]
          self._bloom_batched = bloom_lib.Bloom(self.device, self.nworld * len(self.sizes), w0, h0)
        self._bloom = None
      else:
        if self._bloom is None:
          self._bloom = [bloom_lib.Bloom(self.device, self.nworld, w, h) for w, h in self.sizes]
        self._bloom_batched = None
    else:
      self._bloom = None
      self._bloom_batched = None
    if settings.post.sss_strength > 0.0:
      if self._uniform_cams:
        if self._sss_batched is None:
          w0, h0 = self.sizes[0]
          self._sss_batched = sss_lib.SeparableSSS(self.device, self.nworld, w0, h0, ncam=len(self.sizes))
        self._sss_batched._ensure_kernel(settings.post.sss_falloff)  # noqa: SLF001  # pre-upload outside graph capture
        self._sss = None
      else:
        if self._sss is None:
          self._sss = [sss_lib.SeparableSSS(self.device, self.nworld, w, h) for w, h in self.sizes]
        for s in self._sss:
          s._ensure_kernel(settings.post.sss_falloff)  # noqa: SLF001  # pre-upload outside graph capture
        self._sss_batched = None
    else:
      self._sss = None
      self._sss_batched = None
    if settings.post.dof_aperture > 0.0 and settings.post.dof_mode == "post":
      if self._uniform_cams:
        if self._dof_batched is None:
          w0, h0 = self.sizes[0]
          self._dof_batched = dof_lib.TiledDoF(self.device, self.nworld * len(self.sizes), w0, h0)
        self._dof = None
      else:
        if self._dof is None:
          self._dof = [dof_lib.TiledDoF(self.device, self.nworld, w, h) for w, h in self.sizes]
        self._dof_batched = None
    else:
      self._dof = None
      self._dof_batched = None
    need_dof_scratch = (
      settings.post.dof_aperture > 0.0 and settings.post.dof_mode == "post" and settings.outputs.hdr is not None
    )
    if need_dof_scratch:
      if self._hdr_fx_scratch is None or self._hdr_fx_scratch.shape != (self.nworld, self.total):
        self._hdr_fx_scratch = wp.zeros((self.nworld, self.total), dtype=wp.vec3, device=self.device)
    else:
      self._hdr_fx_scratch = None
    if settings.contact_ao() > 0.0 and settings.taa_enabled() and not settings.tsr_enabled():
      if self._ao_vis is None or self._ao_vis.shape != (self.nworld, self._ao_half_total):
        self._ao_vis = wp.full((self.nworld, self._ao_half_total), wp.uint8(255), dtype=wp.uint8, device=self.device)
    else:
      self._ao_vis = None
    self.settings = settings

  def reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """The masked worlds' cameras (None: all) meter their next frame without adaptation."""
    if self.auto is not None:
      self.auto.reset(worlds)

  def run(  # noqa: C901, PLR0913, PLR0915 (deferred display pipeline orchestrator)
    self,
    src: Source,
    kind: int,
    env: EnvironmentArrays,
    out: OutputArrays,
    fovy: wp.array[float, [int, int]],
    ao: tuple[float, contact.Proxies] | None,
    *,
    intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    depth: wp.array[float, [int, int]] | None = None,
    seg: wp.array[int, [int, int]] | None = None,
    sss_mask: wp.array[wp.uint8, [int, int]] | None = None,
    pre_display: Callable[[], Source | None] | None = None,
    pre_display_applied_ao: bool = False,
    fused_taa: tuple[taa_lib.Taa, Temporal] | None = None,
    fused_tsr: Callable[
      [
        EnvironmentArrays,
        wp.array[wp.vec3, [int, int]],
        wp.array[int, [int]],
        wp.array[lut_lib.Lut3DParams, [1]],
        int,
      ],
      None,
    ]
    | None = None,
    lut: lut_lib.Lut3DPass | None = None,
    handoff_lut: lut_lib.Lut3DPass | None = None,
    force_graded: bool = False,
    meter_src: Source | None = None,
    meter_sizes: list[tuple[int, int]] | None = None,
    skip_auto: bool = False,
  ) -> DeferredHandoff:
    """The frame's deferred display (see the module doc) into the outputs `out`; `fovy`: the
    cameras' vertical fields of view [deg] (1 or nworld, ncam), `ao`: the contact AO's strength
    and the frame's proxies (None: off), `intrinsics`: optional camera intrinsics (1 or nworld,
    ncam) for lateral chromatic aberration's optical principal point, `depth` / `seg`: optional flat
    buffers for linear-HDR Burley SSS and tiled DoF. Returns the scene-referred linear HDR handoff
    for `Sensor.run`."""
    s = self.settings
    if s is None:
      raise RuntimeError("Imaging.run before configure")
    scale = self.ones
    nunit = src.worlds.shape[0] or self.nworld
    if self.auto is not None:
      if not skip_auto:
        self.auto.run(src if meter_src is None else meter_src, self.sizes if meter_sizes is None else meter_sizes, nunit)
      scale = self.auto.scale
    graded_flag = int(s.grading.enabled or force_graded)
    if lut is not None and lut.enabled and lut.table is not None:
      lut_table, lut_indices, lut_params = lut.table, lut.world_indices, lut.params
    else:
      lut_table = self.placeholders.lut_table
      lut_indices = self.placeholders.lut_indices
      lut_params = self.placeholders.lut_params
    ncam = len(self.sizes)
    if fused_tsr is not None:
      fused_tsr(env, lut_table, lut_indices, lut_params, graded_flag)
      handoff = DeferredHandoff(
        exposed=self.exposed,
        exposure=src.exposure,
        scale=scale,
        env=env,
        graded=bool(graded_flag),
        lut=handoff_lut,
      )
      self.handoff = handoff
      return handoff
    if fused_taa is not None:
      return self._run_fused_taa(
        src,
        env,
        scale,
        out,
        ao,
        fused_taa=fused_taa,
        lut_table=lut_table,
        lut_indices=lut_indices,
        lut_params=lut_params,
        graded_flag=graded_flag,
        nunit=nunit,
        handoff_lut=handoff_lut,
      )
    if pre_display is not None:
      post_src = pre_display()
      if post_src is not None:
        src = post_src
        kind = post_src.kind
    if pre_display_applied_ao:
      ao = None
    cam_intrinsics = intrinsics if intrinsics is not None else (ao[1].intrinsics if ao is not None else self._no_intrinsics)
    need_sss = s.post.sss_strength > 0.0
    need_post_dof = s.post.dof_aperture > 0.0 and s.post.dof_mode == "post"
    if need_sss or need_post_dof:
      if kind != exposure_source.HDR:
        raise ValueError("linear-HDR post effects (SSS, post DoF) require a float32 linear HDR buffer")
      if depth is None:
        raise ValueError("linear-HDR post effects (SSS, post DoF) require a float32 planar depth buffer")
      # Separable Burley SSS is material subsurface shading: diffuse in-place on `src.hdr` so both
      # linear `outputs.hdr` and tone-mapped `outputs.rgb` include SSS (non-SSS pixels stay exact).
      if need_sss:
        self._run_sss(
          src.hdr,
          fovy,
          lens_table=src.lens,
          intrinsics=cam_intrinsics,
          depth=depth,
          seg=seg,
          sss_mask=sss_mask,
          worlds=src.worlds,
          world_skip=src.world_skip,
          nunit=nunit,
        )
      # Post-DoF is a camera-lens optical blur: copy to scratch when user `outputs.hdr` is
      # requested so raw linear scene radiance stays unblurred while bloom/display see bokeh.
      if need_post_dof:
        hdr_target = src.hdr
        if s.outputs.hdr is not None:
          if self._hdr_fx_scratch is None or self._hdr_fx_scratch.shape != src.hdr.shape:
            self._hdr_fx_scratch = wp.zeros(src.hdr.shape, dtype=wp.vec3, device=self.device)
          wp.copy(self._hdr_fx_scratch, src.hdr)
          hdr_target = self._hdr_fx_scratch
          src_copy = Source()
          src_copy.kind = src.kind
          src_copy.hdr = hdr_target
          src_copy.hdr16 = src.hdr16
          src_copy.taa_history = src.taa_history
          src_copy.taa_frame = src.taa_frame
          src_copy.exposure = src.exposure
          src_copy.lens = src.lens
          src_copy.worlds = src.worlds
          src_copy.world_skip = src.world_skip
          src = src_copy
        self._run_post_dof(
          hdr_target,
          fovy,
          lens_table=src.lens,
          intrinsics=cam_intrinsics,
          depth=depth,
          worlds=src.worlds,
          world_skip=src.world_skip,
          nunit=nunit,
        )
    ncam = len(self.sizes)
    bloom_active = s.post.bloom_strength > 0.0 and (self._bloom_batched is not None or self._bloom is not None)
    bloom_batched_mip: wp.array[wp.vec4h, [int, int, int]] | None = None
    bloom_mips: list[wp.array[wp.vec4h, [int, int, int]]] = []
    if bloom_active:
      if self._bloom_batched is not None and self._uniform_cams:
        bloom_batched_mip = self._bloom_batched.extract_source(
          src,
          scale,
          -ncam,
          nunit,
          threshold=s.post.bloom_threshold,
          knee=s.post.bloom_knee,
        )
      elif self._bloom is not None:
        for cam, _size in enumerate(self.sizes):
          bloom_mips.append(
            self._bloom[cam].extract_source(
              src,
              scale,
              cam,
              nunit,
              threshold=s.post.bloom_threshold,
              knee=s.post.bloom_knee,
            )
          )
    if ao is not None:
      contact.bin_proxies(ao[1], src.lens, self._sizes, self.device)
    ao_proxies: object = ao[1] if ao is not None else 0
    ao_strength = ao[0] if ao is not None else 0.0
    kernel = make_display(ao=ao is not None)
    if self._uniform_cams and (not bloom_active or bloom_batched_mip is not None):
      width, height = self.sizes[0]
      if bloom_active and bloom_batched_mip is not None and self._bloom_batched is not None:
        bmip = bloom_batched_mip
        bscale = float(s.post.bloom_strength) / float(self._bloom_batched.levels)
      else:
        bmip = self.placeholders.bloom
        bscale = 0.0

      def band_all(a: int, b: int) -> None:
        """Pixels [a, b) across all `ncam` uniform-resolution cameras in one launch."""
        inputs = [
          src,
          env,
          scale,
          cam_intrinsics,
          ao_proxies,
          ao_strength,
          bmip,
          bscale,
          lut_table,
          lut_indices,
          lut_params,
          graded_flag,
          -ncam,
          width,
          height,
          a,
        ]
        wp.launch(kernel, dim=(nunit * ncam, b - a), inputs=inputs, outputs=[out, self.exposed], device=self.device)

      launch_bands(kernel.module, device=self.device, n=width * height, launch=band_all, min_band=DISPLAY_BAND)
    else:
      for cam, (width, height) in enumerate(self.sizes):
        if bloom_active and self._bloom is not None:
          bmip = bloom_mips[cam]
          bscale = float(s.post.bloom_strength) / float(self._bloom[cam].levels)
        else:
          bmip = self.placeholders.bloom
          bscale = 0.0

        def band(
          a: int,
          b: int,
          cam: int = cam,
          width: int = width,
          height: int = height,
          bmip: wp.array[wp.vec4h, [int, int, int]] = bmip,
          bscale: float = bscale,
          graded_flag: int = graded_flag,
          lut_table: wp.array[wp.vec3, [int, int]] = lut_table,
          lut_indices: wp.array[int, [int]] = lut_indices,
          lut_params: wp.array[lut_lib.Lut3DParams, [1]] = lut_params,
        ) -> None:
          """Pixels [a, b) of camera `cam`."""
          inputs = [
            src,
            env,
            scale,
            cam_intrinsics,
            ao_proxies,
            ao_strength,
            bmip,
            bscale,
            lut_table,
            lut_indices,
            lut_params,
            graded_flag,
            cam,
            width,
            height,
            a,
          ]
          wp.launch(kernel, dim=(nunit, b - a), inputs=inputs, outputs=[out, self.exposed], device=self.device)

        launch_bands(kernel.module, device=self.device, n=width * height, launch=band, min_band=DISPLAY_BAND)
    handoff = DeferredHandoff(
      exposed=self.exposed,
      exposure=src.exposure,
      scale=scale,
      env=env,
      graded=bool(graded_flag),
      lut=handoff_lut,
    )
    self.handoff = handoff
    return handoff

  def _launch_fused_taa_pass(
    self,
    n_rows: int,
    width: int,
    height: int,
    inputs_base: list[object],
    taa_outputs: list[object],
  ) -> None:
    """Launches CPU-banded `deferred_taa_display_cpu` or GPU smem-tiled `deferred_taa_display`."""
    if self.device.is_cpu:

      def _band(a: int, b: int) -> None:
        wp.launch(
          deferred_taa_display_cpu,
          dim=(n_rows, b - a, width),
          inputs=[*inputs_base, a],
          outputs=taa_outputs,
          device=self.device,
        )

      launch_bands(
        deferred_taa_display_cpu.module,
        device=self.device,
        n=height,
        launch=_band,
        min_band=max(8, 2048 // max(width, 1)),
        per_core=2,
      )
      return
    tx = (width + _TAA_TILE - 1) // _TAA_TILE
    ty = (height + _TAA_TILE - 1) // _TAA_TILE
    wp.launch_tiled(
      deferred_taa_display,
      dim=(n_rows, ty, tx),
      inputs=inputs_base,
      outputs=taa_outputs,
      block_dim=_TAA_BLOCK_DIM,
      device=self.device,
    )

  def _run_fused_taa(  # noqa: PLR0913  # fused TAA + half-res AO + pre-TAA Bloom + display
    self,
    src: Source,
    env: EnvironmentArrays,
    scale: wp.array[float, [int, int]],
    out: OutputArrays,
    ao: tuple[float, contact.Proxies] | None,
    *,
    fused_taa: tuple[taa_lib.Taa, Temporal],
    lut_table: wp.array[wp.vec3, [int, int]],
    lut_indices: wp.array[int, [int]],
    lut_params: wp.array[lut_lib.Lut3DParams, [1]],
    graded_flag: int,
    nunit: int,
    handoff_lut: lut_lib.Lut3DPass | None,
  ) -> DeferredHandoff:
    """Runs decoupled half-res Contact AO (when active) + pre-TAA Bloom extract (when active) +
    16x16 smem-tiled `deferred_taa_display` (skips `taa_write_back` and `deferred_display`)."""
    s = self.settings
    assert s is not None
    taa_pass, tmp = fused_taa
    ncam = len(self.sizes)
    # 1. Decoupled half-res Contact AO visibility pass (4x fewer AO evals, 0 spills in TAA).
    ao_active = ao is not None and ao[0] > 0.0 and ao[1].count > 0
    if ao_active and ao is not None:
      if self._ao_vis is None or self._ao_vis.shape != (self.nworld, self._ao_half_total):
        self._ao_vis = wp.full((self.nworld, self._ao_half_total), wp.uint8(255), dtype=wp.uint8, device=self.device)
      contact.bin_proxies(ao[1], src.lens, self._sizes, self.device)
      contact.run_half_res_vis(
        out,
        tmp,
        ao[1],
        src.lens,
        self.sizes,
        self._ao_half_sizes,
        self._ao_adr,
        self._ao_half_adr,
        src.worlds,
        nunit,
        self._ao_vis,
        self.device,
      )
      ao_vis_arr = self._ao_vis
      ao_strength = float(ao[0])
    else:
      ao_vis_arr = self.placeholders.u8_2d
      ao_strength = 0.0

    # 2. Pre-TAA Bloom extraction on raw `out.hdr` (already Karis-firefly-filtered & L2-hot),
    # keeping `can_fuse_taa() == True` and eliminating the extra `post_deferred_display` pass!
    bloom_active = s.post.bloom_strength > 0.0 and (self._bloom_batched is not None or self._bloom is not None)
    bloom_batched_mip: wp.array[wp.vec4h, [int, int, int]] | None = None
    bloom_mips: list[wp.array[wp.vec4h, [int, int, int]]] = []
    if bloom_active:
      if self._bloom_batched is not None and self._uniform_cams:
        bloom_batched_mip = self._bloom_batched.extract_source(
          src,
          scale,
          -ncam,
          nunit,
          threshold=s.post.bloom_threshold,
          knee=s.post.bloom_knee,
        )
      elif self._bloom is not None:
        for cam, _size in enumerate(self.sizes):
          bloom_mips.append(
            self._bloom[cam].extract_source(
              src,
              scale,
              cam,
              nunit,
              threshold=s.post.bloom_threshold,
              knee=s.post.bloom_knee,
            )
          )

    # 3. 16x16 shared-memory-tiled (GPU) or row-banded (CPU) fused TAA + AO + Bloom + Display.
    taa_outputs: list[object] = [out, self.exposed, taa_pass.history, taa_pass.hist_len]
    if self._uniform_cams and (not bloom_active or bloom_batched_mip is not None):
      width, height = self.sizes[0]
      hw, hh = self._ao_half_sizes[0]
      if bloom_active and bloom_batched_mip is not None and self._bloom_batched is not None:
        bmip = bloom_batched_mip
        bscale = float(s.post.bloom_strength) / float(self._bloom_batched.levels)
      else:
        bmip = self.placeholders.bloom
        bscale = 0.0
      inputs_base: list[object] = [
        src,
        env,
        scale,
        tmp,
        ao_vis_arr,
        ao_strength,
        hw,
        hh,
        0,
        bmip,
        bscale,
        lut_table,
        lut_indices,
        lut_params,
        graded_flag,
        -ncam,
        width,
        height,
      ]
      self._launch_fused_taa_pass(nunit * ncam, width, height, inputs_base, taa_outputs)
    else:
      for cam, (width, height) in enumerate(self.sizes):
        hw, hh = self._ao_half_sizes[cam]
        ao_adr = self._ao_half_adr[cam] if ao_active else 0
        if bloom_active and self._bloom is not None:
          bmip = bloom_mips[cam]
          bscale = float(s.post.bloom_strength) / float(self._bloom[cam].levels)
        else:
          bmip = self.placeholders.bloom
          bscale = 0.0
        inputs_cam: list[object] = [
          src,
          env,
          scale,
          tmp,
          ao_vis_arr,
          ao_strength,
          hw,
          hh,
          ao_adr,
          bmip,
          bscale,
          lut_table,
          lut_indices,
          lut_params,
          graded_flag,
          cam,
          width,
          height,
        ]
        self._launch_fused_taa_pass(nunit, width, height, inputs_cam, taa_outputs)
    handoff = DeferredHandoff(
      exposed=self.exposed,
      exposure=src.exposure,
      scale=scale,
      env=env,
      graded=bool(graded_flag),
      lut=handoff_lut,
    )
    self.handoff = handoff
    return handoff

  def _run_sss(
    self,
    hdr: wp.array[wp.vec3, [int, int]],
    fovy: wp.array[float, [int, int]],
    *,
    lens_table: wp.array[Lens, [int]] | None = None,
    intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    depth: wp.array[float, [int, int]] | None,
    seg: wp.array[int, [int, int]] | None,
    sss_mask: wp.array[wp.uint8, [int, int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
    world_skip: wp.array[bool, [int]] | None = None,
    nunit: int | None = None,
  ) -> None:
    """Separable Burley subsurface scattering pass in-place on linear HDR `hdr`."""
    s = self.settings
    if s is None or depth is None:
      return
    p = s.post
    ncam = len(self.sizes)
    if p.sss_strength <= 0.0:
      return
    if self._sss_batched is not None and self._uniform_cams and lens_table is not None:
      self._sss_batched.apply_flat(
        hdr,
        depth,
        0,
        seg=seg,
        mask=sss_mask,
        fovy_deg=fovy,
        lens=lens_table,
        intrinsics=intrinsics,
        cam=-ncam,
        strength=p.sss_strength,
        width_m=p.sss_width,
        falloff=p.sss_falloff,
        worlds=worlds,
        world_skip=world_skip,
        nunit=nunit,
      )
    elif self._sss is not None:
      adr = 0
      for cam, (width, height) in enumerate(self.sizes):
        self._sss[cam].apply_flat(
          hdr,
          depth,
          adr,
          seg=seg,
          mask=sss_mask,
          fovy_deg=fovy,
          lens=lens_table,
          intrinsics=intrinsics,
          cam=cam,
          strength=p.sss_strength,
          width_m=p.sss_width,
          falloff=p.sss_falloff,
          worlds=worlds,
          world_skip=world_skip,
          nunit=nunit,
        )
        adr += width * height

  def _run_post_dof(
    self,
    hdr: wp.array[wp.vec3, [int, int]],
    fovy: wp.array[float, [int, int]],
    *,
    lens_table: wp.array[Lens, [int]] | None = None,
    intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    depth: wp.array[float, [int, int]] | None,
    worlds: wp.array[int, [int]] | None = None,
    world_skip: wp.array[bool, [int]] | None = None,
    nunit: int | None = None,
  ) -> None:
    """Tiled linear-HDR post-DoF bokeh gather pass before bloom and tone mapping."""
    s = self.settings
    if s is None or depth is None:
      return
    p = s.post
    ncam = len(self.sizes)
    if not (p.dof_aperture > 0.0 and p.dof_mode == "post"):
      return
    miss_far = s.outputs.depth is not None and s.outputs.depth.miss == "far"
    if self._dof_batched is not None and self._uniform_cams and lens_table is not None:
      self._dof_batched.apply_flat(
        hdr,
        depth,
        fovy,
        -ncam,
        0,
        aperture=p.dof_aperture,
        focus_dist=p.dof_focus_distance,
        max_coc=p.dof_max_coc,
        lens=lens_table,
        intrinsics=intrinsics,
        worlds=worlds,
        world_skip=world_skip,
        nunit=nunit,
        miss_far=miss_far,
      )
    elif self._dof is not None:
      adr = 0
      for cam, (width, height) in enumerate(self.sizes):
        self._dof[cam].apply_flat(
          hdr,
          depth,
          fovy,
          cam,
          adr,
          aperture=p.dof_aperture,
          focus_dist=p.dof_focus_distance,
          max_coc=p.dof_max_coc,
          lens=lens_table,
          intrinsics=intrinsics,
          worlds=worlds,
          world_skip=world_skip,
          nunit=nunit,
          miss_far=miss_far,
        )
        adr += width * height


def source(
  *,
  kind: int,
  flat: dict[BufferKind, AnyDeviceArray] | None = None,
  exposure: wp.array[float, [int]],
  lens_table: wp.array[Lens, [int]],
  worlds: wp.array[int, [int]],
  placeholders: Placeholders,
  world_skip: wp.array[bool, [int]] | None = None,
  taa_history: wp.array[wp.uint32, [int, int, int]] | None = None,
  taa_frame: wp.array[int, [int]] | None = None,
) -> Source:
  """The `Source` struct of a frame over the output buffers `flat` (`render_outputs.Buffers.flat`;
  unused arrays: `placeholders`) and the launch units' `worlds` (`Source.worlds`)."""
  src = Source()
  src.kind = kind
  # The hdr output's dtype follows its spec (float32 or float16): one of the two fields.
  src.hdr = flat["hdr"] if (flat is not None and kind == exposure_source.HDR) else placeholders.vec3
  half = flat is not None and kind in (exposure_source.HDR16, exposure_source.HDR_SQRT16)
  src.hdr16 = cast("wp.array[wp.vec3h, [int, int]]", flat["hdr"]) if half and flat is not None else placeholders.vec3h
  src.taa_history = taa_history if taa_history is not None else placeholders.u32_3d
  src.taa_frame = taa_frame if taa_frame is not None else placeholders.int_1d
  src.exposure, src.lens, src.worlds = exposure, lens_table, worlds
  src.world_skip = world_skip if world_skip is not None else placeholders.bool_1d
  return src


@final
class Placeholders:
  """Small arrays standing for a `Source`'s unused fields."""

  def __init__(self, device: wp.Device) -> None:
    """The placeholders on `device`."""
    self.vec3: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self.vec3h: wp.array[wp.vec3h, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3h, device=device)
    self.vec3h_3d: wp.array[wp.vec3h, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec3h, device=device)
    self.vec4h_3d: wp.array[wp.vec4h, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec4h, device=device)
    self.u32_3d: wp.array[wp.uint32, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.uint32, device=device)
    self.u8_2d: wp.array[wp.uint8, [int, int]] = wp.zeros((1, 1), dtype=wp.uint8, device=device)
    self.int_1d: wp.array[int, [int]] = wp.zeros(1, dtype=int, device=device)
    self.bool_1d: wp.array[bool, [int]] = wp.zeros(1, dtype=bool, device=device)
    self.bloom: wp.array[wp.vec4h, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec4h, device=device)
    self.lut_table: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self.lut_indices: wp.array[int, [int]] = wp.array([-1], dtype=wp.int32, device=device)
    self.lut_params: wp.array[lut_lib.Lut3DParams, [1]] = wp.zeros(1, dtype=lut_lib.Lut3DParams, device=device)
