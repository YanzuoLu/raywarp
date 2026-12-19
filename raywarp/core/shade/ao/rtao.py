"""1-spp ray-traced ambient occlusion (`lighting.rtao`): a separate short-ray `trace_any` pass
reusing the primary G-buffer (`position`, `normal`, `depth`, `seg`), followed by temporal
accumulation and a geometry-guided a-trous wavelet filter that modulates indirect diffuse ambient
and `ambient.specular_occlusion` (never direct lights or emission).

When `post.denoiser="svgf"` is also active, `Rtao.trace_only` writes the raw 1-spp occlusion
scalar into `RtaoLaunch.raw_ao` and SVGF filters and applies it jointly in its fused pass. All
buffers are pre-allocated and every launch has a fixed shape (CUDA-graph capturable, zero host
synchronisation).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, final

import warp as wp

from raywarp.core.kernels import ambient
from raywarp.core.kernels.abi.output_layout import (
  OUT_DEPTH,
  OUT_HDR,
  OUT_HDR_SQRT,
  OUT_INDIRECT,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_ROUGHNESS,
  FlowStatus,
)
from raywarp.core.kernels.abi.structs import (
  WANT_RGB,
  Lens,
  OutputArrays,
  f16s,
  f32s,
  i32s,
  skipped,
  u8s,
  vec3hs,
  vec3s,
)
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.temporal.state import Temporal, read_motion
from raywarp.core.shade.materials import brdf, octahedral

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Fewest pixels per CPU band (`device.launch_bands`; one launch on a GPU).
BAND: Final = 1024
# Standalone RTAO filter constants (when SVGF is off).
_RTAO_ALPHA: Final = 0.05
_RTAO_MAX_HIST: Final = 32
_RTAO_ATROUS_PASSES: Final = 3
_RTAO_NORMAL_COS: Final = 0.9
_RTAO_DEPTH_REL: Final = 0.1
_RTAO_NORMAL_POWER: Final = 64.0
# 5-tap cubic B-spline a-trous weights [1/16, 1/4, 3/8, 1/4, 1/16].
_ATROUS_W: Final = wp.constant(wp.types.vector(5, wp.float32)(0.0625, 0.25, 0.375, 0.25, 0.0625))


@wp.struct
class RtaoLaunch:
  """Launch parameters for the 1-spp RTAO short-ray visibility pass (`Rtao`).

  Attributes:
    raw_ao: (nworld, npix) raw 1-spp binary visibility (1 = unoccluded, 0 = occluded).
    geo_normal_oct: (nworld, npix) octahedral-packed outward geometric normal for ray-origin offset.
    seed: (1,) render seed array.
    frame: (nworld,) per-world temporal frame counter.
    radius: maximum occlusion ray length [m].
    npix: total pixels per world across all cameras.
  """

  raw_ao: wp.array2d[wp.float16]
  geo_normal_oct: wp.array2d[wp.uint32]
  seed: wp.array1d[wp.int32]
  frame: wp.array1d[int]
  radius: float
  npix: int


@wp.func
def _read_vec3(
  # In:
  out: OutputArrays,
  half_bit: int,
  full_ptr: wp.uint64,
  half_ptr: wp.uint64,
  worldid: int,
  adr: int,
) -> wp.vec3:
  """Reads a float32 or float16 vec3 output buffer."""
  if out_half(out.half, half_bit):
    return wp.vec3(vec3hs(out, half_ptr)[worldid, adr])
  return vec3s(out, full_ptr)[worldid, adr]


@wp.func
def _read_scalar(
  # In:
  out: OutputArrays,
  half_bit: int,
  full_ptr: wp.uint64,
  half_ptr: wp.uint64,
  worldid: int,
  adr: int,
) -> float:
  """Reads a float32 or float16 scalar output buffer."""
  if out_half(out.half, half_bit):
    return float(f16s(out, half_ptr, 1)[worldid, adr])
  return f32s(out, full_ptr)[worldid, adr]


@wp.func
def _read_hdr(
  # In:
  out: OutputArrays,
  worldid: int,
  adr: int,
) -> wp.vec3:
  """Reads pixel `adr`'s linear HDR radiance (float32, float16 or float16 sqrt)."""
  if out_on(out.bits, wp.static(OUT_HDR_SQRT)):
    s = wp.vec3(vec3hs(out, out.table.hdr16)[worldid, adr])
    return wp.cw_mul(s, s)
  if out_half(out.half, wp.static(OUT_HDR)):
    return wp.vec3(vec3hs(out, out.table.hdr16)[worldid, adr])
  return vec3s(out, out.table.hdr)[worldid, adr]


@wp.kernel
def _rtao_reset(
  # In:
  mask: wp.array1d[bool],
  # Out:
  hist_len: wp.array2d[wp.uint8],
  prev_ao: wp.array2d[wp.float16],
  prev_seg: wp.array2d[wp.int32],
  prev_depth: wp.array2d[wp.float32],
):
  """Zeroes standalone RTAO temporal state only for masked worlds (empty mask: all)."""
  w, i = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    hist_len[w, i] = wp.uint8(0)
    prev_ao[w, i] = wp.float16(1.0)
    prev_seg[w, i] = -1
    prev_depth[w, i] = 0.0


@wp.func
def _rtao_spatial_3x3(
  # In:
  out: OutputArrays,
  raw_ao: wp.array2d[wp.float16],
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  seg: int,
) -> tuple[float, float]:
  """3x3 same-segment raw RTAO average and tap count for coherent occluder-teleport rejection."""
  sp_ao = float(0.0)
  sp_n = float(0.0)
  for ky in range(-1, 2):
    ny = wp.clamp(y + ky, 0, height - 1)
    for kx in range(-1, 2):
      nx = wp.clamp(x + kx, 0, width - 1)
      nadr = cam_adr + ny * width + nx
      if i32s(out, out.table.seg)[w, nadr] == seg:
        sp_ao += float(raw_ao[w, nadr])
        sp_n += 1.0
  return sp_ao / wp.max(sp_n, 1.0), sp_n


@wp.kernel
def _rtao_reproject(  # noqa: PLR0915 (batched multi-cam RTAO temporal reprojection)
  # In:
  out: OutputArrays,
  tmp: Temporal,
  raw_ao: wp.array2d[wp.float16],
  prev_ao: wp.array2d[wp.float16],
  prev_seg: wp.array2d[wp.int32],
  prev_depth: wp.array2d[wp.float32],
  prev_normal_oct: wp.array2d[wp.uint32],
  prev_hist_len: wp.array2d[wp.uint8],
  lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  # Out:
  ao_out: wp.array2d[wp.float16],
  hist_len_out: wp.array2d[wp.uint8],
):
  """Temporal reprojection of 1-spp RTAO with 2x2 tap consistency and per-world reset
  (`cam < 0`: batch `-cam` uniform-resolution cameras in 1 launch)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = cam_adr
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = c_adr + i
  seg = i32s(out, out.table.seg)[w, adr]
  depth = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, adr)
  cur_ao = float(raw_ao[w, adr])
  if seg == -1 or depth <= 0.0:
    ao_out[w, adr] = wp.float16(1.0)
    hist_len_out[w, adr] = wp.uint8(0)
    return
  normal = _read_vec3(out, wp.static(OUT_NORMAL), out.table.normal, out.table.normal16, w, adr)
  n2 = wp.length_sq(normal)
  if n2 <= 1.0e-12:
    ao_out[w, adr] = wp.float16(1.0)
    hist_len_out[w, adr] = wp.uint8(0)
    return
  n = normal * (1.0 / wp.sqrt(n2))
  is_reset = tmp.reset_history[w] != wp.uint8(0) or tmp.count[w, c_id] == 0
  status = int(u8s(out, out.table.flow_status, 1)[w, adr])
  y = i // width
  x = i - y * width
  valid = not is_reset and status == wp.static(int(FlowStatus.VALID))
  acc_ao = float(0.0)
  acc_len = float(0.0)
  w_sum = float(0.0)
  if valid:
    mv = read_motion(tmp, w, adr)
    p_prev = wp.vec2(float(x) + 0.5, float(y) + 0.5) + mv
    if p_prev[0] >= 0.0 and p_prev[1] >= 0.0 and p_prev[0] < float(width) and p_prev[1] < float(height):
      q = p_prev - wp.vec2(0.5, 0.5)
      x0 = int(wp.floor(q[0]))
      y0 = int(wp.floor(q[1]))
      fx = q[0] - float(x0)
      fy = q[1] - float(y0)
      for dy in range(2):
        ty = y0 + dy
        wy = wp.where(dy == 0, 1.0 - fy, fy)
        for dx in range(2):
          tx = x0 + dx
          wx = wp.where(dx == 0, 1.0 - fx, fx)
          if tx >= 0 and tx < width and ty >= 0 and ty < height:
            tadr = c_adr + ty * width + tx
            tlen = int(prev_hist_len[w, tadr])
            if tlen > 0 and prev_seg[w, tadr] == seg:
              tz = prev_depth[w, tadr]
              if tz > 0.0 and wp.abs(depth - tz) <= wp.static(_RTAO_DEPTH_REL) * wp.max(depth, tz) + 1.0e-3:
                tn = octahedral.unpack_unit(prev_normal_oct[w, tadr])
                if wp.dot(n, tn) >= wp.static(_RTAO_NORMAL_COS):
                  bw = wx * wy
                  acc_ao += bw * float(prev_ao[w, tadr])
                  acc_len += bw * float(tlen)
                  w_sum += bw
  if w_sum > 1.0e-4:
    prev_val = acc_ao / w_sum
    sp_ao, sp_n = _rtao_spatial_3x3(out, raw_ao, w, c_adr, x, y, width, height, seg)
    if sp_n < 3.0 or wp.min(wp.abs(cur_ao - prev_val), wp.abs(sp_ao - prev_val)) <= 0.35:
      new_len = wp.min(int(wp.floor(acc_len / w_sum + 0.5)) + 1, wp.static(_RTAO_MAX_HIST))
      alpha = wp.max(wp.static(_RTAO_ALPHA), 1.0 / float(new_len))
      ao_out[w, adr] = wp.float16(prev_val * (1.0 - alpha) + cur_ao * alpha)
      hist_len_out[w, adr] = wp.uint8(new_len)
      return
  ao_out[w, adr] = wp.float16(cur_ao)
  hist_len_out[w, adr] = wp.uint8(1)


@wp.func
def _depth_grad(
  # In:
  out: OutputArrays,
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  depth: float,
) -> float:
  """Screen-space planar depth gradient floor for slanted-surface a-trous tolerance."""
  z_l = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + y * width + wp.max(x - 1, 0))
  z_r = _read_scalar(
    out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + y * width + wp.min(x + 1, width - 1)
  )
  z_u = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + wp.max(y - 1, 0) * width + x)
  z_d = _read_scalar(
    out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, cam_adr + wp.min(y + 1, height - 1) * width + x
  )
  dz_x = wp.min(wp.abs(depth - z_l), wp.abs(z_r - depth))
  dz_y = wp.min(wp.abs(depth - z_u), wp.abs(z_d - depth))
  return wp.max(wp.max(dz_x, dz_y), 1.0e-3 * depth)


@wp.func
def _apply_rtao_hdr(
  # In:
  out: OutputArrays,
  camera_pos: wp.array2d[wp.vec3],
  w: int,
  cam: int,
  adr: int,
  n: wp.vec3,
  ao_filt: float,
  strength: float,
) -> None:
  """Modulates indirect diffuse ambient and `ambient.specular_occlusion` on `out.hdr`."""
  ao_d = wp.clamp(1.0 - strength * (1.0 - wp.clamp(ao_filt, 0.0, 1.0)), 0.0, 1.0)
  if ao_d >= 1.0:
    return
  pos = _read_vec3(out, wp.static(OUT_POSITION), out.table.position, out.table.position16, w, adr)
  to_cam = camera_pos[w % camera_pos.shape[0], cam] - pos
  cam_d = wp.length(to_cam)
  view = wp.where(cam_d > 1.0e-6, to_cam / wp.max(cam_d, 1.0e-6), n)
  nov = wp.max(wp.dot(n, view), 1.0e-4)
  roughness = _read_scalar(out, wp.static(OUT_ROUGHNESS), out.table.roughness, out.table.roughness16, w, adr)
  metallic = _read_scalar(out, wp.static(OUT_METALLIC), out.table.metallic, out.table.metallic16, w, adr)
  _pr, alpha = brdf.roughness_to_alpha(roughness)
  ao_s = ambient.specular_occlusion(nov, ao_d, alpha)
  # Smooth mirrors rely on traced reflection rays that already resolve crevice occlusion; fade
  # specular AO out toward 1.0 below roughness 0.25 and protect sharp mirror reflections (including
  # dielectric / `mirror > 0` surfaces with `metallic == 0`) from diffuse RTAO double-darkening.
  mirror_t = wp.clamp(roughness * 4.0, 0.0, 1.0)
  mirror_t = mirror_t * mirror_t * (3.0 - 2.0 * mirror_t)
  ao_s = 1.0 + (ao_s - 1.0) * mirror_t
  om = 1.0 - nov
  f_diel = 0.04 + 0.96 * (om * om * om * om * om)
  spec_share = wp.clamp(metallic + (1.0 - metallic) * f_diel, 0.0, 1.0)
  sharp_t = wp.clamp(roughness * 20.0, 0.0, 1.0)
  sharp_mirror = 1.0 - sharp_t * sharp_t * (3.0 - 2.0 * sharp_t)
  spec_share = wp.max(spec_share, sharp_mirror)
  eff_ao = ao_d * (1.0 - spec_share) + ao_s * spec_share
  ind = _read_vec3(out, wp.static(OUT_INDIRECT), out.table.indirect, out.table.indirect16, w, adr)
  hdr = _read_hdr(out, w, adr)
  store_hdr(out, w, adr, wp.max(hdr + ind * (eff_ao - 1.0), wp.vec3(0.0)))


@wp.func
def _rtao_atrous_filter(
  # In:
  out: OutputArrays,
  ao_in: wp.array2d[wp.float16],
  w: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
  step: int,
  seg: int,
  depth: float,
  n: wp.vec3,
) -> float:
  """5x5 geometry-guided a-trous accumulation for standalone RTAO."""
  grad_z = _depth_grad(out, w, cam_adr, x, y, width, height, depth)
  w_sum = _ATROUS_W[2] * _ATROUS_W[2]
  ao_sum = w_sum * float(ao_in[w, cam_adr + y * width + x])
  for ky in range(-2, 3):
    ny = y + ky * step
    if ny < 0 or ny >= height:
      continue
    wy = _ATROUS_W[ky + 2]
    for kx in range(-2, 3):
      if kx == 0 and ky == 0:
        continue
      nx = x + kx * step
      if nx < 0 or nx >= width:
        continue
      nadr = cam_adr + ny * width + nx
      if i32s(out, out.table.seg)[w, nadr] != seg:
        continue
      nz = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, nadr)
      if nz <= 0.0:
        continue
      nn_raw = _read_vec3(out, wp.static(OUT_NORMAL), out.table.normal, out.table.normal16, w, nadr)
      nn2 = wp.length_sq(nn_raw)
      if nn2 <= 1.0e-12:
        continue
      nn = nn_raw * (1.0 / wp.sqrt(nn2))
      w_z = wp.exp(-wp.abs(depth - nz) / (grad_z * float(step) * 2.0 + 1.0e-4))
      nd = wp.max(0.0, wp.dot(n, nn))
      nd2 = nd * nd
      nd4 = nd2 * nd2
      nd8 = nd4 * nd4
      nd16 = nd8 * nd8
      nd32 = nd16 * nd16
      w_n = nd32 * nd32
      weight = wy * _ATROUS_W[kx + 2] * w_z * w_n
      ao_sum += weight * float(ao_in[w, nadr])
      w_sum += weight
  return ao_sum / wp.max(w_sum, 1.0e-6)


@wp.kernel
def _rtao_atrous(
  # In:
  out: OutputArrays,
  ao_in: wp.array2d[wp.float16],
  hist_len_in: wp.array2d[wp.uint8],
  camera_pos: wp.array2d[wp.vec3],
  lens: wp.array1d[Lens],
  worlds: wp.array1d[int],
  strength: float,
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  step: int,
  write_history: int,
  final_pass: int,
  # Out:
  ao_out: wp.array2d[wp.float16],
  prev_ao: wp.array2d[wp.float16],
  prev_seg: wp.array2d[wp.int32],
  prev_depth: wp.array2d[wp.float32],
  prev_normal_oct: wp.array2d[wp.uint32],
  prev_hist_len: wp.array2d[wp.uint8],
):
  """5x5 geometry-guided a-trous pass on standalone RTAO with pass-1 history feedback and fused
  final-pass HDR indirect diffuse + specular occlusion modulation (`cam < 0`: batch `-cam` cams)."""
  uc, i = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = cam_adr
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  adr = c_adr + i
  seg = i32s(out, out.table.seg)[w, adr]
  depth = _read_scalar(out, wp.static(OUT_DEPTH), out.table.depth, out.table.depth16, w, adr)
  if seg == -1 or depth <= 0.0:
    if final_pass == 0:
      ao_out[w, adr] = wp.float16(1.0)
    if write_history != 0:
      prev_ao[w, adr] = wp.float16(1.0)
      prev_seg[w, adr] = -1
      prev_depth[w, adr] = 0.0
      prev_normal_oct[w, adr] = wp.uint32(0)
      prev_hist_len[w, adr] = wp.uint8(0)
    return
  normal = _read_vec3(out, wp.static(OUT_NORMAL), out.table.normal, out.table.normal16, w, adr)
  n2 = wp.length_sq(normal)
  n = wp.where(n2 > 1.0e-12, normal * (1.0 / wp.sqrt(wp.max(n2, 1.0e-12))), wp.vec3(0.0, 0.0, 1.0))
  y = i // width
  x = i - y * width
  filtered = _rtao_atrous_filter(out, ao_in, w, c_adr, x, y, width, height, step, seg, depth, n)
  if write_history != 0:
    prev_ao[w, adr] = wp.float16(wp.clamp(filtered, 0.0, 1.0))
    prev_seg[w, adr] = seg
    prev_depth[w, adr] = depth
    prev_normal_oct[w, adr] = octahedral.pack_unit(n)
    prev_hist_len[w, adr] = hist_len_in[w, adr]
  if final_pass == 0:
    ao_out[w, adr] = wp.float16(wp.clamp(filtered, 0.0, 1.0))
  elif n2 > 1.0e-12:
    _apply_rtao_hdr(out, camera_pos, w, c_id, adr, n, filtered, strength)


# trace(launch): backend launch callback (`TraceBackend.rtao`).
type Trace = Callable[[RtaoLaunch], None]


@final
class Rtao:
  """Per-renderer 1-spp RTAO pass state and launches (`lighting.rtao`)."""

  def __init__(self, device: wp.Device, nworld: int, sizes: Sequence[tuple[int, int]], adr: Sequence[int]) -> None:
    """Pre-allocates RTAO trace and temporal-spatial filter buffers on `device`."""
    self.device, self.nworld = device, nworld
    self.cameras = list(zip(adr, sizes, strict=True))
    npix = sum(w * h for w, h in sizes)
    self.npix = npix
    self.launch = RtaoLaunch()
    self.launch.raw_ao = wp.ones((nworld, npix), dtype=wp.float16, device=device)
    self.launch.geo_normal_oct = wp.zeros((1, 1), dtype=wp.uint32, device=device)
    self.launch.seed = wp.zeros(1, dtype=wp.int32, device=device)
    self.launch.frame = wp.zeros(nworld, dtype=int, device=device)
    self.launch.radius = 0.5
    self.launch.npix = npix
    # Standalone temporal + a-trous buffers (FP16 ping-pong: half bandwidth for AO in [0, 1]).
    self.ao_ping = wp.ones((nworld, npix), dtype=wp.float16, device=device)
    self.ao_pong = wp.ones((nworld, npix), dtype=wp.float16, device=device)
    self.prev_ao = wp.ones((nworld, npix), dtype=wp.float16, device=device)
    self.prev_seg = wp.full((nworld, npix), -1, dtype=wp.int32, device=device)
    self.prev_depth = wp.zeros((nworld, npix), dtype=wp.float32, device=device)
    self.prev_normal_oct = wp.zeros((nworld, npix), dtype=wp.uint32, device=device)
    self.hist_len = wp.zeros((nworld, npix), dtype=wp.uint8, device=device)
    self.prev_hist_len = wp.zeros((nworld, npix), dtype=wp.uint8, device=device)
    self._no_mask = wp.zeros(0, dtype=bool, device=device)
    self._no_worlds = wp.zeros(0, dtype=int, device=device)
    default_lens = Lens()
    default_lens.wants = WANT_RGB
    self._default_lens = wp.array([default_lens] * max(len(self.cameras), 1), dtype=Lens, device=device)

  def reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Resets standalone RTAO temporal history only for masked worlds (None: all)."""
    mask = self._no_mask if worlds is None else worlds
    wp.launch(
      _rtao_reset,
      dim=(self.nworld, self.npix),
      inputs=[mask],
      outputs=[self.prev_hist_len, self.prev_ao, self.prev_seg, self.prev_depth],
      device=self.device,
    )

  def trace_only(
    self,
    radius: float,
    trace_pass: Trace,
    seed: wp.array[wp.int32, [1]],
    frame: wp.array[int, [int]],
    geo_normal_oct: wp.array[wp.uint32, [int, int]],
  ) -> None:
    """Runs only the 1-spp `trace_any` visibility pass into `self.launch.raw_ao` (for SVGF)."""
    self.launch.geo_normal_oct = geo_normal_oct
    self.launch.seed = seed
    self.launch.frame = frame
    self.launch.radius = float(radius)
    trace_pass(self.launch)

  def run(
    self,
    radius: float,
    strength: float,
    trace_pass: Trace,
    out: OutputArrays,
    tmp: Temporal,
    camera_pos: wp.array[wp.vec3, [int, int]],
    seed: wp.array[wp.int32, [1]],
    *,
    lens: wp.array[Lens, [int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
  ) -> None:
    """Traces 1-spp RTAO, filters it temporally + spatially (batched across uniform-resolution
    cameras), and modulates indirect light in `out.hdr` (fused into the final a-trous pass)."""
    self.trace_only(radius, trace_pass, seed, tmp.frame, tmp.geo_normal_oct)
    lens_arr = self._default_lens if lens is None else lens
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or self.nworld
    ncam = len(self.cameras)
    if ncam >= 2 and lens is not None and all(sz == self.cameras[0][1] for _, sz in self.cameras):
      width, height = self.cameras[0][1]
      npix = width * height
      n_rows = nunit * ncam
      wp.launch(
        _rtao_reproject,
        dim=(n_rows, npix),
        inputs=[
          out,
          tmp,
          self.launch.raw_ao,
          self.prev_ao,
          self.prev_seg,
          self.prev_depth,
          self.prev_normal_oct,
          self.prev_hist_len,
          lens_arr,
          w_arr,
          -ncam,
          0,
          width,
          height,
        ],
        outputs=[self.ao_ping, self.hist_len],
        device=self.device,
      )
      src_ao, dst_ao = self.ao_ping, self.ao_pong
      for p in range(_RTAO_ATROUS_PASSES):
        step = 1 << p
        wp.launch(
          _rtao_atrous,
          dim=(n_rows, npix),
          inputs=[
            out,
            src_ao,
            self.hist_len,
            camera_pos,
            lens_arr,
            w_arr,
            float(strength),
            -ncam,
            0,
            width,
            height,
            step,
            int(p == 0),
            int(p == _RTAO_ATROUS_PASSES - 1),
          ],
          outputs=[dst_ao, self.prev_ao, self.prev_seg, self.prev_depth, self.prev_normal_oct, self.prev_hist_len],
          device=self.device,
        )
        src_ao, dst_ao = dst_ao, src_ao
      return
    for cam, (cam_adr, (width, height)) in enumerate(self.cameras):
      npix = width * height
      wp.launch(
        _rtao_reproject,
        dim=(nunit, npix),
        inputs=[
          out,
          tmp,
          self.launch.raw_ao,
          self.prev_ao,
          self.prev_seg,
          self.prev_depth,
          self.prev_normal_oct,
          self.prev_hist_len,
          lens_arr,
          w_arr,
          cam,
          cam_adr,
          width,
          height,
        ],
        outputs=[self.ao_ping, self.hist_len],
        device=self.device,
      )
      src_ao, dst_ao = self.ao_ping, self.ao_pong
      for p in range(_RTAO_ATROUS_PASSES):
        step = 1 << p
        wp.launch(
          _rtao_atrous,
          dim=(nunit, npix),
          inputs=[
            out,
            src_ao,
            self.hist_len,
            camera_pos,
            lens_arr,
            w_arr,
            float(strength),
            cam,
            cam_adr,
            width,
            height,
            step,
            int(p == 0),
            int(p == _RTAO_ATROUS_PASSES - 1),
          ],
          outputs=[dst_ao, self.prev_ao, self.prev_seg, self.prev_depth, self.prev_normal_oct, self.prev_hist_len],
          device=self.device,
        )
        src_ao, dst_ao = dst_ao, src_ao
