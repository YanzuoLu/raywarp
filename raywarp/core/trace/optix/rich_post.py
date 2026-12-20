"""Plain Warp post-processing and auxiliary kernels for inline rich rendering.

Lives in `kernel_code.WARP_MODULES` (outside `PTX_PACKAGES`), so editing any post/motion/queue
kernel never invalidates cached OptiX PTX, and CPU/SW backends never import the OptiX device module:
- `make_zero_optix_refl_queue`: 1-thread reset for reflection / K030 glass queues
- `make_resolve_glass_refl`: compacted Pass 3 resolve for reflective glass pixels
- `make_precompute_rolling_shutter`: per-scanline camera pose SLERP
- `make_finalize_spp_accum`: multi-SPP accumulation finalize + self-zero
- `make_write_rich_motion`: TAA motion/history pass from primary `(vis_inst, vis_t)`
- `make_filter_soft_shadows` & `launch_filter_soft_shadows`: edge-only contact-hardening penumbra
  visibility filter.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import TYPE_CHECKING

import warp as wp

from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi.output_layout import OUT_ALPHA, OUT_DEPTH, OUT_DEPTH_RADIAL, OUT_HDR
from raywarp.core.kernels.abi.rays import no_hit
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays, f16s, f32s, u32s
from raywarp.core.kernels.abi.tables import exposure_at
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import coverage as display_coverage
from raywarp.core.kernels.display import inline_exposure, store_hdr, write_display
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import WAVEFRONT_FEATURES, WavefrontGeo, wf_kernel_options
from raywarp.core.pipeline.platform.device import launch_bands
from raywarp.core.post.display.helpers import read_hdr as _read_hdr
from raywarp.core.post.grading.transform import make_display
from raywarp.core.post.temporal import state as temporal_state
from raywarp.core.shade.materials.octahedral import oct_decode
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.rays import camera, primary

if TYPE_CHECKING:
  from raywarp.core.trace.context import FrameContext

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@functools.cache
def make_zero_optix_refl_queue() -> wp.Kernel:
  """1-thread CUDA-graph-safe reset for OptiX reflection & K030 glass queues (`count[0..2]=0`)."""

  @wp.kernel(**wf_kernel_options(max_registers=32))
  def zero_optix_refl_queue(count: wp.array1d[int]):
    count[0] = 0
    count[1] = 0
    if count.shape[0] > 2:
      count[2] = 0

  return zero_optix_refl_queue


@functools.cache
def make_resolve_glass_refl() -> wp.Kernel:
  """Compacted Pass 3 resolve kernel for reflective glass pixels: reads `(rad, covered)` from
  `r_slot`-indexed chunked `glass_accum` sequentially (100% coalesced) for ONLY the `count[1]`
  reflective pixels emitted by `__raygen__fast_glass`/`__raygen__fast_glass_opaque`, writes
  HDR/display, and self-zeroes each consumed slot."""
  display_fn = make_display(graded=False)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def resolve_glass_refl(
    cams: Cameras,
    env: EnvironmentArrays,
    count: wp.array1d[int],
    resolve_pix: wp.array1d[wp.vec2ui],
    glass_accum: wp.array1d[wp.float32],
    res_cap: int,
    out: OutputArrays,
  ):
    n_res = wp.min(count[1], res_cap)
    idx = wp.tid()
    if idx >= n_res:
      return
    ep = env.params
    ncam = cams.lens.shape[0]
    pid = resolve_pix[idx]
    worldid = int(pid[0] & wp.uint32(0x3FFFFF))
    camid = int(pid[0] >> wp.uint32(22))
    adr = int(pid[1])
    base = wp.int64(idx) * wp.int64(4)
    rad = wp.vec3(glass_accum[base + wp.int64(0)], glass_accum[base + wp.int64(1)], glass_accum[base + wp.int64(2)])
    cov = glass_accum[base + wp.int64(3)]
    glass_accum[base + wp.int64(0)] = 0.0
    glass_accum[base + wp.int64(1)] = 0.0
    glass_accum[base + wp.int64(2)] = 0.0
    glass_accum[base + wp.int64(3)] = 0.0
    lens_c = cams.lens[camid]
    res_c = cams.camera_res[camid]
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if ep.skip_display != 1:
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        ncam,
        worldid,
        camid,
        lens_c.exposure,
        exposure_at(env.exposure, worldid) * lens_c.exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(out, worldid, adr, lens_c.adr, res_c[0] * res_c[1], shown, display_coverage(out, cov, 1.0))
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, cov, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return resolve_glass_refl


@functools.cache
def make_precompute_rolling_shutter() -> wp.Kernel:
  """Tiny `<5 us` Warp kernel precomputing per-scanline rolling-shutter camera poses
  `(rs_pos, rs_rot)` over `nunit * ncam * max_h` threads (avoids per-pixel SLERP)."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def precompute_rolling_shutter(
    cams: Cameras,
    prev_camera: wp.array2d[temporal_state.PrevCamera],
    prev_count: wp.array2d[int],
    nunit: int,
    ncam: int,
    max_h: int,
    rs_pos: wp.array1d[wp.vec3],
    rs_rot: wp.array1d[wp.mat33],
  ):
    idx = wp.tid()
    total = nunit * ncam * max_h
    if idx >= total:
      return
    per_unit = ncam * max_h
    unit = idx // per_unit
    rem = idx - unit * per_unit
    cam = rem // max_h
    y = rem - cam * max_h
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return
    h = cams.camera_res[cam][1]
    if y >= h:
      return
    slot = (worldid * ncam + cam) * max_h + y
    curr_pos = cams.camera_pos[worldid, cam]
    curr_rot = cams.camera_rot[worldid, cam]
    rs = cams.lens[cam].rolling_shutter
    if rs > 0.0 and prev_count.shape[0] > 0 and prev_count[worldid, cam] > 0:
      prev_cam = prev_camera[worldid, cam]
      t = camera.scanline_time(y, h, rs)
      pos, rot = camera.slerp_camera_pose(prev_cam.pos, prev_cam.rot, curr_pos, curr_rot, t)
      rs_pos[slot] = pos
      rs_rot[slot] = rot
    else:
      rs_pos[slot] = curr_pos
      rs_rot[slot] = curr_rot

  return precompute_rolling_shutter


@functools.cache
def make_finalize_spp_accum() -> wp.Kernel:
  """Tiny Warp finalize kernel converting float32 `spp_accum` (written atomically by
  `__raygen__fast_spp`) into `store_hdr` + `display_fn` + `write_display`, and self-zeroing each
  consumed slot so the next frame needs zero memset."""
  display_fn = make_display(graded=False)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def finalize_spp_accum(
    cams: Cameras,
    env: EnvironmentArrays,
    spp_accum: wp.array1d[wp.float32],
    nray: int,
    single_w: int,
    single_h: int,
    ncam: int,
    out: OutputArrays,
  ):
    unit, rayid = wp.tid()
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return
    if single_w > 0:
      npix_c = single_w * single_h
      cam = 0 if ncam <= 1 else rayid // npix_c
      rem = rayid - cam * npix_c
      py = rem // single_w
      px = rem - py * single_w
      pix = camera.pixel_at(cams, out, True, worldid, cam, px, py)
    else:
      pix = camera.setup_pixel(cams, out, True, worldid, rayid)
    if pix.camid == -1 or not pix.want_rgb:
      return
    adr = camera.buffer_index(pix)
    base = (wp.int64(worldid) * wp.int64(nray) + wp.int64(adr)) * wp.int64(4)
    rad = wp.vec3(spp_accum[base + wp.int64(0)], spp_accum[base + wp.int64(1)], spp_accum[base + wp.int64(2)])
    cov = spp_accum[base + wp.int64(3)]
    spp_accum[base + wp.int64(0)] = 0.0
    spp_accum[base + wp.int64(1)] = 0.0
    spp_accum[base + wp.int64(2)] = 0.0
    spp_accum[base + wp.int64(3)] = 0.0
    ep = env.params
    if out_on(out.bits, wp.static(OUT_HDR)):
      store_hdr(out, worldid, adr, rad)
    if ep.skip_display != 1:
      exposure = inline_exposure(
        ep.skip_display,
        env.view_exposure,
        cams.lens.shape[0],
        worldid,
        pix.camid,
        pix.lens.exposure,
        exposure_at(env.exposure, worldid) * pix.lens.exposure,
      )
      shown = display_fn(env, worldid, rad * exposure)
      write_display(
        out, worldid, adr, pix.lens.adr, pix.width * pix.height, shown, display_coverage(out, cov, 1.0)
      )
    elif out_on(out.bits, wp.static(OUT_ALPHA)):
      alpha = display_coverage(out, cov, 1.0)
      u32s(out, out.table.rgb)[worldid, adr] = wp.uint32(int(wp.clamp(alpha, 0.0, 1.0) * 255.0 + 0.5) << 24)

  return finalize_spp_accum


@functools.cache
def make_write_rich_motion() -> wp.Kernel:
  """Tiny Warp motion/history kernel for `thin_fast_rich` TAA frames.

  Supports both whole-world chunked `vis_inst` (`unit_offset >= 0`, indexed by
  `local_unit * nray + adr`) and legacy unchunked `vis_inst` (`unit_offset < 0`, indexed by
  `worldid * nray + adr`). When `vis_t` is empty (`vis_t.shape[0] == 0`), recovers exact
  `hit.dist` directly from `out.depth` so `_rich_vis_t` (`-512 MiB` @ 512w) is never allocated."""
  motion_f = dataclasses.replace(WAVEFRONT_FEATURES, motion=True)
  wh_pinhole = temporal_state.make_write_history(motion_f, primary.PINHOLE)
  wh_dist = temporal_state.make_write_history(motion_f, primary.DISTORTION)
  pinhole_ray, _pc = primary.make_camera_rays(primary.PINHOLE, ray_dof=False)
  dist_ray, _dc = primary.make_camera_rays(primary.DISTORTION, ray_dof=False)

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def write_rich_motion(
    geo: WavefrontGeo,
    cams: Cameras,
    vis_inst: wp.array1d[wp.int32],
    vis_t: wp.array1d[wp.float32],
    rs_pos: wp.array1d[wp.vec3],
    rs_rot: wp.array1d[wp.mat33],
    rs_stride: int,
    rs_ncam: int,
    nray: int,
    single_w: int,
    single_h: int,
    cam_model: int,
    unit_offset: int,
    out: OutputArrays,
    tmp: temporal_state.Temporal,
  ):
    local_unit, rayid = wp.tid()
    unit = local_unit + unit_offset if unit_offset >= 0 else local_unit
    worldid = camera.launch_world(cams, unit)
    if worldid < 0:
      return
    if single_w > 0:
      npix_c = single_w * single_h
      cam = 0 if rs_ncam <= 1 else rayid // npix_c
      rem = rayid - cam * npix_c
      py = rem // single_w
      px = rem - py * single_w
      pix = camera.pixel_at(cams, out, True, worldid, cam, px, py)
    else:
      loc = camera.locate_ray(cams, camera.order_rows(cams.order[0]), rayid)
      if loc[0] == -1:
        return
      pix = camera.pixel_at(cams, out, True, worldid, loc[0], loc[1], loc[2])
    adr = camera.buffer_index(pix)
    buf_row = local_unit if unit_offset >= 0 else worldid
    slot = buf_row * nray + adr
    inst_id = vis_inst[slot]
    ray_pix = pix
    if rs_stride > 0 and rs_pos.shape[0] > 0:
      rslot = (worldid * rs_ncam + pix.camid) * rs_stride + pix.py
      ray_pix.pos = rs_pos[rslot]
      ray_pix.rot = rs_rot[rslot]
    if (tmp.flags & wp.static(temporal_state.TEMPORAL_TAA)) != 0 and (pix.lens.wants & wp.static(kernel_structs.WANT_RGB)) != 0:
      ray_pix.jitter = tmp.jitter[worldid]
    if cam_model != 0:
      origin, direction, max_dist, depth_axis = dist_ray(cams, ray_pix, 1, 0, 0)
    else:
      origin, direction, max_dist, depth_axis = pinhole_ray(cams, ray_pix, 1, 0, 0)
    if inst_id == -1 and max_dist <= 0.0:
      direction = wp.vec3(0.0)
    hit_dist = float(0.0)
    if vis_t.shape[0] > 0:
      hit_dist = vis_t[slot]
    elif inst_id != -1 and out_on(out.bits, wp.static(OUT_DEPTH)):
      if out_half(out.half, wp.static(OUT_DEPTH)):
        d_raw = float(f16s(out, out.table.depth16, 1)[worldid, adr])
      else:
        d_raw = f32s(out, out.table.depth)[worldid, adr]
      eye_d = d_raw if out_on(out.bits, wp.static(OUT_DEPTH_RADIAL)) else d_raw / wp.max(-depth_axis[2], 1.0e-6)
      hit_dist = wp.max(eye_d - camera.near_ray_dist(depth_axis, ray_pix.lens.znear), 0.0)
    hit = no_hit(hit_dist)
    hit.instance_id = inst_id
    if cam_model != 0:
      wh_dist(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)
    else:
      wh_pinhole(geo, out, tmp, ray_pix, worldid, adr, hit, origin, direction, depth_axis)

  return write_rich_motion


@functools.cache
def make_filter_soft_shadows() -> wp.Kernel:  # noqa: C901, PLR0915 (edge-only penumbra filter kernel)
  """1-pass edge-only blocker-distance contact-hardening surface-aware penumbra visibility filter.

  Skips ~88-92% of pixels via a fast `uint32` neighborhood homogeneity check; on penumbra edge
  pixels, computes the minimum blocker-distance screen penumbra radius `pen_px` across occluded
  same-surface neighbors (hardening contact shadows where `t_block -> 0`) and filters ONLY the
  RGB visibility ratio `V = sum(w * soft) / sum(w * unsh)` so textures & specular stay sharp.
  """

  @wp.func(inline=True)
  def _unpack_oct12(m: wp.uint32) -> wp.vec3:
    ux = float(m & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
    uy = float((m >> wp.uint32(6)) & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
    return oct_decode(wp.vec2(ux, uy))

  @wp.func(inline=True)
  def _unpack_logz10(m: wp.uint32) -> float:
    return float((m >> wp.uint32(12)) & wp.uint32(1023)) * wp.static(24.0 / 1023.0) - 10.0

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def filter_soft_shadows(  # noqa: C901, PLR0915 (edge-only 12 B/px 8x4 tile penumbra filter kernel)
    cams: Cameras,
    soft_buf: wp.array1d[wp.uint32],
    unsh_buf: wp.array1d[wp.uint32],
    soft_meta: wp.array1d[wp.uint32],
    cam: int,
    cam_adr: int,
    width: int,
    height: int,
    nray: int,
    filter_samples: int,
    unit_offset: int,
    ty_offset: int,
    out: OutputArrays,
  ):
    uc, ty, tx, lane = wp.tid()
    x = tx * 8 + (lane & 7)
    y = (ty + ty_offset) * 4 + (lane >> 3)
    if x >= width or y >= height:
      return
    local_unit = uc
    c = cam
    c_adr = cam_adr
    if cam < 0:
      ncam = -cam
      local_unit = uc // ncam
      c = uc - local_unit * ncam
      c_adr = cams.lens[c].adr
    unit = local_unit + unit_offset if unit_offset >= 0 else local_unit
    worldid = camera.launch_world(cams, unit)
    if worldid < 0 or (cams.lens[c].wants & wp.static(kernel_structs.WANT_RGB)) == 0:
      return
    i = y * width + x
    adr = c_adr + i
    buf_row = local_unit if unit_offset >= 0 else worldid
    w_base = buf_row * nray + c_adr
    m0 = soft_meta[w_base + i]
    st0 = int((m0 >> wp.uint32(30)) & wp.uint32(3))
    if st0 == 0:
      return

    # Fast edge-only early-out: check 3x3 + 4 radius-2 cardinal neighbors (13 L1 uint32 loads).
    any_lit = st0 == 1 or st0 == 3
    any_dark = st0 == 2 or st0 == 3
    for ky in range(-1, 2):
      ny = wp.clamp(y + ky, 0, height - 1)
      row_off = w_base + ny * width
      for kx in range(-1, 2):
        nx = wp.clamp(x + kx, 0, width - 1)
        stq = int((soft_meta[row_off + nx] >> wp.uint32(30)) & wp.uint32(3))
        if stq == 1 or stq == 3:
          any_lit = True
        if stq == 2 or stq == 3:
          any_dark = True
    if not (any_lit and any_dark):
      # Check 4 radius-2 cardinal taps to catch wide-penumbra tails.
      for tap in range(4):
        txp = wp.clamp(x + wp.where(tap == 0, -2, wp.where(tap == 1, 2, 0)), 0, width - 1)
        typ = wp.clamp(y + wp.where(tap == 2, -2, wp.where(tap == 3, 2, 0)), 0, height - 1)
        stq = int((soft_meta[w_base + typ * width + txp] >> wp.uint32(30)) & wp.uint32(3))
        if stq == 1 or stq == 3:
          any_lit = True
        if stq == 2 or stq == 3:
          any_dark = True
    if not (any_lit and any_dark):
      return

    n0 = _unpack_oct12(m0)
    z0 = _unpack_logz10(m0)
    d0 = wp.exp(z0 * wp.static(0.6931471805599453))

    # Tangent plane-distance basis (`|dot(n0, p_q - p_0)| <= plane_tol`): preserves full filter
    # window across grazing floor/wall planes while cleanly rejecting geometric depth steps.
    lens0 = cams.lens[c]
    cam_rot = cams.camera_rot[worldid, c]
    fovy = cams.camera_fovy[worldid % cams.camera_fovy.shape[0], c]
    intr = cams.camera_intrinsics[worldid % cams.camera_intrinsics.shape[0], c]
    plane = camera.image_plane(lens0)
    win = camera.camera_window(lens0.projection, fovy, lens0.sensorsize, intr, width, height, plane)
    du = (win[1] - win[0]) / float(width)
    dv = (win[3] - win[2]) / float(height)
    dvx = cam_rot @ wp.vec3(du, 0.0, 0.0)
    dvy = cam_rot @ wp.vec3(0.0, dv, 0.0)
    is_persp = lens0.projection == wp.static(int(ProjectionType.PERSPECTIVE))
    if is_persp:
      u0 = win[0] + (float(x) + 0.5) * du
      v0_y = win[2] + (float(y) + 0.5) * dv
      ray_v0 = cam_rot @ wp.vec3(u0, v0_y, -plane)
      ray_len0 = wp.max(wp.length(ray_v0), 1.0e-6)
      r0 = ray_v0 * (1.0 / ray_len0)
      p0_rel = r0 * d0
      pix_w = d0 * wp.max(wp.length(dvx), wp.length(dvy)) / ray_len0
    else:
      ray_v0 = wp.vec3(0.0)
      r0 = cam_rot @ wp.vec3(0.0, 0.0, -1.0)
      p0_rel = r0 * d0
      pix_w = wp.max(wp.length(dvx), wp.length(dvy))
    cos_v0 = wp.max(wp.abs(wp.dot(n0, r0)), 0.15)
    plane_tol_pen = wp.max(0.042 * d0 * cos_v0, 1.8 * pix_w)
    plane_tol = wp.max(0.035 * d0 * cos_v0, 1.5 * pix_w)

    # Contact hardening: 3x3 same-surface window reads ONLY `soft_meta` (0 unsh/soft reads).
    pen_min = float(8.0)
    if st0 >= 2:
      p0_s = float((m0 >> wp.uint32(22)) & wp.uint32(255)) * wp.static(4.0 / 255.0)
      if p0_s > 0.0:
        pen_min = p0_s
    for ky in range(-1, 2):
      ny = wp.clamp(y + ky, 0, height - 1)
      row_off = w_base + ny * width
      for kx in range(-1, 2):
        nx = wp.clamp(x + kx, 0, width - 1)
        mq = soft_meta[row_off + nx]
        stq = int((mq >> wp.uint32(30)) & wp.uint32(3))
        if stq >= 2:
          if wp.dot(n0, _unpack_oct12(mq)) > 0.88:
            dq = wp.exp(_unpack_logz10(mq) * wp.static(0.6931471805599453))
            if is_persp:
              dp = wp.normalize(ray_v0 + dvx * float(nx - x) + dvy * float(ny - y)) * dq - p0_rel
            else:
              dp = r0 * (dq - d0) + dvx * float(nx - x) + dvy * float(ny - y)
            if wp.abs(wp.dot(n0, dp)) <= plane_tol_pen:
              pq = float((mq >> wp.uint32(22)) & wp.uint32(255)) * wp.static(4.0 / 255.0)
              if pq > 0.0 and pq < pen_min:
                pen_min = pq
    if pen_min >= 7.5:
      pen_min = 1.5
    if pen_min < 0.12:
      # Razor-sharp contact shadow right where blocker touches receiver: no spatial blur!
      return

    t_pen = wp.clamp((pen_min - 0.12) / 0.33, 0.0, 1.0)
    blend_pen = t_pen * t_pen * (3.0 - 2.0 * t_pen)
    if filter_samples >= 2:
      t_r2 = wp.clamp((pen_min - 1.15) / 0.35, 0.0, 1.0)
      sigma = wp.clamp(0.48 * pen_min, 0.30, 1.40)
    else:
      t_r2 = wp.clamp((pen_min - 0.90) / 0.35, 0.0, 1.0)
      sigma = wp.clamp(0.8 * pen_min, 0.45, 2.2)
    ring2_w = t_r2 * t_r2 * (3.0 - 2.0 * t_r2)
    rad_px = wp.where(ring2_w > 0.0, 2, 1)
    inv_2sig2 = 0.5 / (sigma * sigma)
    # 1 exp() instead of 25: d2 in {-2..2}^2 only takes values {0, 1, 2, 4, 5, 8}.
    e1 = wp.exp(-inv_2sig2)
    e2 = e1 * e1
    e4 = e2 * e2
    e5 = e4 * e1
    e8 = e4 * e4
    num = wp.vec3(0.0)
    den = float(0.0)
    for ky in range(-rad_px, rad_px + 1):
      ny = wp.clamp(y + ky, 0, height - 1)
      row_off = w_base + ny * width
      for kx in range(-rad_px, rad_px + 1):
        nx = wp.clamp(x + kx, 0, width - 1)
        slot_q = row_off + nx
        mq = soft_meta[slot_q]
        stq = int((mq >> wp.uint32(30)) & wp.uint32(3))
        if stq == 0:
          continue
        if wp.dot(n0, _unpack_oct12(mq)) < 0.90:
          continue
        dq = wp.exp(_unpack_logz10(mq) * wp.static(0.6931471805599453))
        if is_persp:
          dp = wp.normalize(ray_v0 + dvx * float(nx - x) + dvy * float(ny - y)) * dq - p0_rel
        else:
          dp = r0 * (dq - d0) + dvx * float(nx - x) + dvy * float(ny - y)
        if wp.abs(wp.dot(n0, dp)) > plane_tol:
          continue
        d2 = kx * kx + ky * ky
        wt = wp.where(
          d2 == 0,
          1.0,
          wp.where(
            d2 == 1,
            e1,
            wp.where(d2 == 2, e2, wp.where(d2 == 4, e4, wp.where(d2 == 5, e5, e8))),
          ),
        )
        if d2 >= 4:
          wt = wt * ring2_w
        den = den + wt
        if stq == 1:
          num = num + wp.vec3(wt)
        elif stq == 3:
          num = num + shadow_penumbra.unpack_vis_rgb8(soft_buf[slot_q]) * wt

    v_raw = num * (1.0 / wp.max(den, 1.0e-12))
    v_clamped = wp.vec3(
      wp.clamp(v_raw[0], 0.0, 1.0),
      wp.clamp(v_raw[1], 0.0, 1.0),
      wp.clamp(v_raw[2], 0.0, 1.0),
    )
    v_filt = wp.where(den > 1.0e-12, v_clamped, wp.vec3(1.0))
    unsh0 = shadow_penumbra.unpack_rgb9e5(unsh_buf[w_base + i])
    if st0 == 1:
      v0 = wp.vec3(1.0)
    elif st0 == 2:
      v0 = wp.vec3(0.0)
    else:
      v0 = shadow_penumbra.unpack_vis_rgb8(soft_buf[w_base + i])
    hdr0 = _read_hdr(out, worldid, adr)
    hdr1 = wp.max(hdr0 + wp.cw_mul(unsh0, v_filt - v0) * blend_pen, wp.vec3(0.0))
    store_hdr(out, worldid, adr, hdr1)

  return filter_soft_shadows


def launch_filter_soft_shadows(
  ctx: FrameContext,
  cams: Cameras,
  out: OutputArrays,
  soft_buf: wp.array1d[wp.uint32],
  unsh_buf: wp.array1d[wp.uint32],
  soft_meta: wp.array1d[wp.uint32],
  sf_samples: int,
  device: wp.Device,
  *,
  unit_offset: int = -1,
  nunit: int | None = None,
) -> None:
  """Launches `make_filter_soft_shadows()` across all rendered cameras on `device` (CUDA or CPU).

  `unit_offset >= 0` indexes chunked `(nunit, nray)` buffers by `local_unit`; `unit_offset < 0`
  indexes legacy unchunked `(nworld, nray)` buffers by `worldid`."""
  ncam = cams.nrender
  launch_units = ctx.nunit if nunit is None else nunit
  if ncam <= 0 or launch_units <= 0:
    return
  k_filt = make_filter_soft_shadows()
  uniform_tiled = len(ctx.cameras.sizes) == ncam and len(set(ctx.cameras.sizes)) == 1
  if uniform_tiled:
    w0, h0 = ctx.cameras.sizes[0]
    tx0 = (w0 + 7) // 8
    ty0 = (h0 + 3) // 4

    def _band_all(a: int, b: int) -> None:
      wp.launch(
        k_filt,
        dim=(launch_units * ncam, b - a, tx0, 32),
        inputs=[cams, soft_buf, unsh_buf, soft_meta, -ncam, 0, w0, h0, ctx.nray, sf_samples, unit_offset, a],
        outputs=[out],
        device=device,
      )

    launch_bands(k_filt.module, device=device, n=ty0, launch=_band_all, min_band=2, per_core=2)
  else:
    for ci, (wc, hc) in enumerate(ctx.cameras.sizes[:ncam]):
      txc = (wc + 7) // 8
      tyc = (hc + 3) // 4
      cam_adr_c = ctx.cameras.adr[ci]

      def _band_cam(
        a: int,
        b: int,
        ci_c: int = ci,
        adr_c: int = cam_adr_c,
        wc_c: int = wc,
        hc_c: int = hc,
        txc_c: int = txc,
      ) -> None:
        wp.launch(
          k_filt,
          dim=(launch_units, b - a, txc_c, 32),
          inputs=[cams, soft_buf, unsh_buf, soft_meta, ci_c, adr_c, wc_c, hc_c, ctx.nray, sf_samples, unit_offset, a],
          outputs=[out],
          device=device,
        )

      launch_bands(k_filt.module, device=device, n=tyc, launch=_band_cam, min_band=2, per_core=2)
