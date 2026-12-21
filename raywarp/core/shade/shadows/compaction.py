"""`iso-native`-style Shadow-Edge Temporal Compaction (`AWAY / EDGE / SETTLED`) with zero-lag
dynamic light and moving-caster swept-shadow-cone invalidation.

Architecture (0 host syncs, 100% CUDA-graph capturable via GPU-side `parity = tframe & 1`):
- `AWAY`: backfacing (`N·L <= 0`) or inactive light -> 0 shadow rays (already skipped per light).
- `EDGE`: within 13-tap (3x3 + 4 radius-2 cardinal) shadow transition or geometry silhouette,
  unsettled (< 2 consecutive unanimous frames), disoccluded, light changed, or shadow ray hits
  any moving caster's swept bounding sphere (covering BOTH `prev` and `cur` poses, padded by the
  light's angular radius) -> full shadow ray budget every frame.
- `SETTLED`: 13-tap same-surface unanimous interior for >= 2 consecutive frames -> skips all
  shadow rays on 3/4 frames and traces 1 warp-coherent validation pass every `N=4` frames using
  8x4 tile-phase scrambling `((hash(px >> 3, py >> 2) + tframe) & 3) == 0` (all 32 threads in a
  settled 8x4 warp take the exact same branch -> zero SIMT divergence!).

Per-light bitmask (`uint32`: low 16 bits = `lit`, high 16 bits = `dark`) tracks up to 16 casters
independently, so a pixel fully lit by Light 0 while inside Light 1's penumbra still compacts
Light 0 cleanly without affecting Light 1.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.types import NO_SHADOW, ProjectionType, ShapeType
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi.output_layout import FlowStatus
from raywarp.core.kernels.abi.rays import frame_scale
from raywarp.core.kernels.abi.structs import Cameras, OutputArrays, u8s
from raywarp.core.kernels.wf_common import wf_kernel_options
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.temporal.state import PrevCamera, Temporal, read_motion
from raywarp.core.shade.lights.punctual import Light
from raywarp.core.shade.materials.octahedral import oct_decode, oct_encode
from raywarp.core.trace.rays import camera

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.worlds.sharing import Layout

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Maximum per-world moving shadow casters tracked individually via swept bounding spheres;
# if a world exceeds this count in one step, `moving_count[w]` is set to -1 (safe full trace).
MAX_MOVING_CASTERS: Final = 16
# Stride per world in `moving_spheres`: slot 0 = merged enclosing sphere, slots 1..16 = links.
MOVING_SPHERE_STRIDE: Final = 1 + MAX_MOVING_CASTERS
# Device pointer table indices passed via 1 `sh_compact_ptr` (saves 64 B in RichLaunchParams).
PTR_SETTLED: Final = 0
PTR_CUR_MASK: Final = 1
PTR_GEOM: Final = 2
PTR_LIGHT_DIRTY: Final = 3
PTR_CAM_STATIC: Final = 4
PTR_PREV_CAM: Final = 5
PTR_MOVING_SPH: Final = 6
PTR_MOVING_CNT: Final = 7
PTR_RESET: Final = 8
PTR_COUNT: Final = 9
# Maximum shadow-casting light IDs tracked independently in the 32-bit `(lit16|dark16<<16)` mask.
COMPACT_MAX_LIGHTS: Final = 16
# Tile-phase validation cadence (`N=4` frames per settled 8x4 tile).
SETTLED_INTERVAL: Final = 4


@wp.func(inline=True)
def tile_phase_hash(px: int, py: int) -> int:
  """8x4 warp-uniform tile hash so all 32 lanes of an 8x4 warp share the exact same validation
  cadence (`0%` SIMT divergence in settled warps)."""
  return ((px >> 3) * 73856093) ^ ((py >> 2) * 19349663)


@wp.func(inline=True)
def _unpack_oct12(packed: wp.uint32) -> wp.vec3:
  ux = float(packed & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
  uy = float((packed >> wp.uint32(6)) & wp.uint32(63)) * wp.static(2.0 / 63.0) - 1.0
  return oct_decode(wp.vec2(ux, uy))


@wp.func(inline=True)
def _unpack_logz16(packed: wp.uint32) -> float:
  # Quantized log2(hit_dist) in [-14.0, 18.0] stored in bits 16..31 (0..65535 -> 0.0005 step).
  q = float((packed >> wp.uint32(16)) & wp.uint32(0xFFFF))
  return q * wp.static(32.0 / 65535.0) - 14.0


@wp.func(inline=True)
def pack_geom_nz(normal: wp.vec3, hit_dist: float) -> wp.uint32:
  """Packs unit normal (12-bit octahedral) + quantized `log2(hit_dist)` (16-bit) into `uint32`."""
  uv = oct_encode(normal)
  qx = wp.uint32(wp.clamp(int((uv[0] * 0.5 + 0.5) * 63.0 + 0.5), 0, 63))
  qy = wp.uint32(wp.clamp(int((uv[1] * 0.5 + 0.5) * 63.0 + 0.5), 0, 63))
  lz = wp.clamp(wp.log2(wp.max(hit_dist, 1.0e-4)), -14.0, 18.0)
  qz = wp.uint32(wp.clamp(int((lz + 14.0) * wp.static(65535.0 / 32.0) + 0.5), 0, 65535))
  return qx | (qy << wp.uint32(6)) | (qz << wp.uint32(16))


@wp.kernel(**wf_kernel_options(max_registers=48))
def _reset_frame_flags(
  tframe: wp.array1d[int],
  reset_history: wp.array1d[wp.uint8],
  light_dirty: wp.array1d[wp.uint32],
  moving_count: wp.array1d[wp.int32],
  moving_spheres: wp.array1d[wp.vec4],
):
  """Initializes per-world dirty light bitmask and moving-caster count for the new frame."""
  w = wp.tid()
  if tframe[w] == 0 or reset_history[w] != wp.uint8(0):
    light_dirty[w] = wp.uint32(0xFFFFFFFF)
  else:
    light_dirty[w] = wp.uint32(0)
  moving_count[w] = 0
  moving_spheres[w * wp.static(MOVING_SPHERE_STRIDE)] = wp.vec4(0.0, 0.0, 0.0, 0.0)


@wp.kernel(**wf_kernel_options(max_registers=64))
def _check_lights_dirty(
  cur_lights: wp.array2d[Light],
  prev_lights: wp.array2d[Light],
  light_dirty: wp.array1d[wp.uint32],
):
  """Sets bit `j` in `light_dirty[w]` whenever shadow-casting light `j` changed since last frame."""
  w, j = wp.tid()
  row = w % cur_lights.shape[0]
  c = cur_lights[row, j]
  p = prev_lights[w, j]
  changed = (
    c.active != p.active
    or c.cast_shadow != p.cast_shadow
    or c.type != p.type
    or c.shape != p.shape
    or wp.length_sq(c.pos - p.pos) > 1.0e-10
    or wp.length_sq(c.dir - p.dir) > 1.0e-10
    or wp.length_sq(c.color_intensity - p.color_intensity) > 1.0e-10
    or wp.abs(c.radius - p.radius) > 1.0e-5
    or wp.length_sq(c.half - p.half) > 1.0e-10
    or wp.length_sq(c.axis_x - p.axis_x) > 1.0e-10
    or wp.length_sq(c.axis_y - p.axis_y) > 1.0e-10
    or wp.abs(c.cos_outer - p.cos_outer) > 1.0e-5
    or wp.abs(c.cos_inner - p.cos_inner) > 1.0e-5
    or wp.abs(c.inv_range_sq - p.inv_range_sq) > 1.0e-7
    or (c.range != p.range and (c.inv_range_sq > 0.0 or p.inv_range_sq > 0.0))
    or wp.length_sq(c.attenuation - p.attenuation) > 1.0e-10
    or c.tex_id != p.tex_id
    or c.ies != p.ies
  )
  if changed:
    wp.atomic_or(light_dirty, w, wp.uint32(1) << wp.uint32(j))


@wp.kernel(**wf_kernel_options(max_registers=48))
def _check_instance_casters_dirty(
  cur_vis: wp.array2d[int],
  prev_vis: wp.array2d[int],
  cur_size: wp.array2d[wp.vec3],
  prev_size: wp.array2d[wp.vec3],
  cur_mesh: wp.array2d[int],
  prev_mesh: wp.array2d[int],
  cur_color: wp.array2d[wp.vec4],
  prev_color: wp.array2d[wp.vec4],
  light_dirty: wp.array1d[wp.uint32],
  moving_count: wp.array1d[wp.int32],
):
  """Invalidates compacted shadows for world `w` whenever any instance's visibility, size, mesh,
  or alpha opacity changed since the previous frame (0 D2H syncs, graph-safe)."""
  w, gi = wp.tid()
  changed = bool(False)
  if cur_vis.shape[0] > 0 and gi < cur_vis.shape[1] and gi < prev_vis.shape[1]:
    if cur_vis[w % cur_vis.shape[0], gi] != prev_vis[w % prev_vis.shape[0], gi]:
      changed = True
  if not changed and cur_size.shape[0] > 0 and gi < cur_size.shape[1] and gi < prev_size.shape[1]:
    if wp.length_sq(cur_size[w % cur_size.shape[0], gi] - prev_size[w % prev_size.shape[0], gi]) > 1.0e-10:
      changed = True
  if not changed and cur_mesh.shape[0] > 0 and gi < cur_mesh.shape[1] and gi < prev_mesh.shape[1]:
    if cur_mesh[w % cur_mesh.shape[0], gi] != prev_mesh[w % prev_mesh.shape[0], gi]:
      changed = True
  if not changed and cur_color.shape[0] > 0 and gi < cur_color.shape[1] and gi < prev_color.shape[1]:
    if wp.abs(cur_color[w % cur_color.shape[0], gi][3] - prev_color[w % prev_color.shape[0], gi][3]) > 1.0e-5:
      changed = True
  if changed:
    light_dirty[w] = wp.uint32(0xFFFFFFFF)
    moving_count[w] = -1


@wp.kernel(**wf_kernel_options(max_registers=48))
def _check_material_opacity_dirty(
  cur_mat: wp.array2d[wp.vec4],
  prev_mat: wp.array2d[wp.vec4],
  light_dirty: wp.array1d[wp.uint32],
  moving_count: wp.array1d[wp.int32],
):
  """Invalidates compacted shadows for world `w` whenever any material's base alpha changed."""
  w, mi = wp.tid()
  if wp.abs(cur_mat[w % cur_mat.shape[0], mi][3] - prev_mat[w % prev_mat.shape[0], mi][3]) > 1.0e-5:
    light_dirty[w] = wp.uint32(0xFFFFFFFF)
    moving_count[w] = -1


@wp.kernel(**wf_kernel_options(max_registers=48))
def _check_flex_dirty(
  cur_vert: wp.array2d[wp.vec3],
  prev_vert: wp.array2d[wp.vec3],
  light_dirty: wp.array1d[wp.uint32],
  moving_count: wp.array1d[wp.int32],
):
  """Invalidates compacted shadows for world `w` whenever deformable flex vertices moved."""
  w, vi = wp.tid()
  if wp.length_sq(cur_vert[w % cur_vert.shape[0], vi] - prev_vert[w % prev_vert.shape[0], vi]) > 1.0e-10:
    light_dirty[w] = wp.uint32(0xFFFFFFFF)
    moving_count[w] = -1


@wp.kernel(**wf_kernel_options(max_registers=48))
def _copy_prev_lights(
  cur_lights: wp.array2d[Light],
  prev_lights: wp.array2d[Light],
):
  """Snapshots current packed lights into `prev_lights` for next frame's dirty comparison."""
  w, j = wp.tid()
  row = w % cur_lights.shape[0]
  prev_lights[w, j] = cur_lights[row, j]


@wp.kernel(**wf_kernel_options(max_registers=64))
def _check_cam_static(
  cams: Cameras,
  prev_camera: wp.array2d[PrevCamera],
  cam_sizes: wp.array1d[wp.vec2i],
  cam_static: wp.array1d[wp.uint8],
  prev_cam_reproj: wp.array1d[wp.vec4],
):
  """Flags `cam_static` and precomputes 4-vec4 pinhole reprojection for `prev_camera`."""
  w, c = wp.tid()
  ncam = prev_camera.shape[1]
  p = prev_camera[w, c]
  pos = cams.camera_pos[w, c]
  rot = cams.camera_rot[w, c]
  fovy = cams.camera_fovy[w % cams.camera_fovy.shape[0], c]
  intr = cams.camera_intrinsics[w % cams.camera_intrinsics.shape[0], c]
  dist = cams.camera_distortion[w % cams.camera_distortion.shape[0], c]
  dp = wp.length_sq(pos - p.pos)
  dr = (
    wp.length_sq(wp.vec3(rot[0, 0] - p.rot[0, 0], rot[0, 1] - p.rot[0, 1], rot[0, 2] - p.rot[0, 2]))
    + wp.length_sq(wp.vec3(rot[1, 0] - p.rot[1, 0], rot[1, 1] - p.rot[1, 1], rot[1, 2] - p.rot[1, 2]))
    + wp.length_sq(wp.vec3(rot[2, 0] - p.rot[2, 0], rot[2, 1] - p.rot[2, 1], rot[2, 2] - p.rot[2, 2]))
  )
  di = wp.length_sq(intr - p.intrinsics)
  dd = float(0.0)
  for k in range(12):
    dv = dist[k] - p.distortion[k]
    dd = dd + dv * dv
  same = dp <= 1.0e-12 and dr <= 1.0e-12 and wp.abs(fovy - p.fovy) <= 1.0e-7 and di <= 1.0e-12 and dd <= 1.0e-12
  slot = w * ncam + c
  cam_static[slot] = wp.uint8(1) if same else wp.uint8(0)
  base = slot * 4
  if not same:
    lens = cams.lens[c]
    if lens.projection == wp.static(int(ProjectionType.PERSPECTIVE)):
      sz = cam_sizes[c]
      w_px = sz[0]
      h_px = sz[1]
      c0 = wp.vec3(p.rot[0, 0], p.rot[1, 0], p.rot[2, 0])
      c1 = wp.vec3(p.rot[0, 1], p.rot[1, 1], p.rot[2, 1])
      c2 = wp.vec3(p.rot[0, 2], p.rot[1, 2], p.rot[2, 2])
      plane = camera.image_plane(lens)
      win = camera.camera_window(lens.projection, p.fovy, lens.sensorsize, p.intrinsics, w_px, h_px, plane)
      inv_dx = float(w_px) / wp.max(win[1] - win[0], 1.0e-12)
      inv_dy = float(h_px) / (win[3] - win[2])
      prev_cam_reproj[base + 0] = wp.vec4(c0[0], c0[1], c0[2], -wp.dot(c0, p.pos))
      prev_cam_reproj[base + 1] = wp.vec4(c1[0], c1[1], c1[2], -wp.dot(c1, p.pos))
      prev_cam_reproj[base + 2] = wp.vec4(c2[0], c2[1], c2[2], -wp.dot(c2, p.pos))
      prev_cam_reproj[base + 3] = wp.vec4(plane * inv_dx, -win[0] * inv_dx, plane * inv_dy, -win[2] * inv_dy)
    else:
      prev_cam_reproj[base + 3] = wp.vec4(0.0, 0.0, 0.0, 0.0)


@wp.kernel(**wf_kernel_options(max_registers=64))
def _gather_moving_casters(
  cur_pos: wp.array2d[wp.vec3],
  cur_rot: wp.array2d[wp.mat33],
  prev_pos: wp.array2d[wp.vec3],
  prev_rot: wp.array2d[wp.mat33],
  dyn_cols: wp.array1d[wp.int32],
  dyn_local_c: wp.array1d[wp.vec3],
  dyn_local_r: wp.array1d[wp.float32],
  moving_count: wp.array1d[wp.int32],
  moving_spheres: wp.array1d[wp.vec4],
):
  """Emits swept bounding spheres `(C_mid, R_swept)` enclosing both `prev` and `cur` poses of every
  shadow-casting dynamic instance that moved since the previous frame."""
  w, k = wp.tid()
  col = dyn_cols[k]
  row = w % cur_pos.shape[0]
  prev_row = w % prev_pos.shape[0]
  p_cur = cur_pos[row, col]
  p_prv = prev_pos[prev_row, col]
  r_cur = cur_rot[row, col]
  r_prv = prev_rot[prev_row, col]
  moved = wp.length_sq(p_cur - p_prv) > 1.0e-10
  if not moved:
    dr = (
      wp.length_sq(wp.vec3(r_cur[0, 0] - r_prv[0, 0], r_cur[0, 1] - r_prv[0, 1], r_cur[0, 2] - r_prv[0, 2]))
      + wp.length_sq(wp.vec3(r_cur[1, 0] - r_prv[1, 0], r_cur[1, 1] - r_prv[1, 1], r_cur[1, 2] - r_prv[1, 2]))
      + wp.length_sq(wp.vec3(r_cur[2, 0] - r_prv[2, 0], r_cur[2, 1] - r_prv[2, 1], r_cur[2, 2] - r_prv[2, 2]))
    )
    moved = dr > 1.0e-10
  if not moved:
    return
  lc = dyn_local_c[k]
  lr = dyn_local_r[k]
  c_cur = p_cur + r_cur @ lc
  c_prv = p_prv + r_prv @ lc
  s_max = wp.max(frame_scale(r_cur), frame_scale(r_prv))
  c_mid = (c_cur + c_prv) * 0.5
  r_swept = 0.5 * wp.length(c_cur - c_prv) + lr * s_max * 1.08 + 0.015
  idx = wp.atomic_add(moving_count, w, 1)
  if idx < wp.static(MAX_MOVING_CASTERS):
    base = w * wp.static(MOVING_SPHERE_STRIDE)
    moving_spheres[base + 1 + idx] = wp.vec4(c_mid[0], c_mid[1], c_mid[2], r_swept)


@wp.kernel(**wf_kernel_options(max_registers=48))
def _merge_moving_spheres(
  moving_count: wp.array1d[wp.int32],
  moving_spheres: wp.array1d[wp.vec4],
):
  """Computes one world-level merged bounding sphere in slot 0 for O(1) static-pixel early-out."""
  w = wp.tid()
  cnt = moving_count[w]
  base = w * wp.static(MOVING_SPHERE_STRIDE)
  if cnt <= 0:
    moving_spheres[base] = wp.vec4(0.0, 0.0, 0.0, 0.0)
    return
  if cnt > wp.static(MAX_MOVING_CASTERS):
    moving_count[w] = -1
    moving_spheres[base] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    return
  cm = wp.vec3(0.0)
  for k in range(cnt):
    s = moving_spheres[base + 1 + k]
    cm = cm + wp.vec3(s[0], s[1], s[2])
  cm = cm * (1.0 / float(cnt))
  rm = float(0.0)
  for k in range(cnt):
    s = moving_spheres[base + 1 + k]
    rm = wp.max(rm, wp.length(wp.vec3(s[0], s[1], s[2]) - cm) + s[3])
  moving_spheres[base] = wp.vec4(cm[0], cm[1], cm[2], rm)


@wp.kernel(**wf_kernel_options(max_registers=64))
def _classify_shadow_settled(  # noqa: C901, PLR0915 (8x4 warp-tile 13-tap shadow-edge classifier)
  cams: Cameras,
  tmp: Temporal,
  out: OutputArrays,
  cur_mask: wp.array1d[wp.uint32],
  geom_buf: wp.array2d[wp.vec2ui],
  unanimous_buf: wp.array2d[wp.vec2ui],
  light_dirty: wp.array1d[wp.uint32],
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  nray: int,
  settled_out: wp.array1d[wp.uint32],
):
  """8x4 warp-coherent shadow-edge classifier (`settled_next = u1 & prev_u2`, 3-frame settle).

  Runs after `write_rich_motion` so reprojected `prev_(u1, u2)` is gated by `FlowStatus.VALID`
  and instance/depth/normal agreement, requiring >= 3 consecutive frames of 17-tap same-surface
  unanimity per light before entering `SETTLED`.
  """
  uc, ty, tx, lane = wp.tid()
  x = tx * 8 + (lane & 7)
  y = ty * 4 + (lane >> 3)
  if x >= width or y >= height:
    return
  unit = uc
  c = cam
  c_adr = cam_adr
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c = uc - unit * ncam
    c_adr = cams.lens[c].adr
  worldid = camera.launch_world(cams, unit)
  if worldid < 0 or (cams.lens[c].wants & wp.static(kernel_structs.WANT_RGB)) == 0:
    return

  i = y * width + x
  adr = c_adr + i
  slot = worldid * nray + adr
  tf = tmp.frame[worldid]
  parity = tf & 1
  prev_parity = 1 - parity

  g0 = geom_buf[parity, slot]
  inst0 = g0[0]
  if inst0 == wp.uint32(0xFFFFFFFF) or tmp.reset_history[worldid] != wp.uint8(0):
    settled_out[slot] = wp.uint32(0)
    unanimous_buf[parity, slot] = wp.vec2ui(wp.uint32(0), wp.uint32(0))
    return

  m0 = cur_mask[slot]
  and_lit = m0 & wp.uint32(0xFFFF)
  and_dark = (m0 >> wp.uint32(16)) & wp.uint32(0xFFFF)
  if (and_lit | and_dark) == wp.uint32(0):
    settled_out[slot] = wp.uint32(0)
    unanimous_buf[parity, slot] = wp.vec2ui(wp.uint32(0), wp.uint32(0))
    return

  n0 = _unpack_oct12(g0[1])
  z0 = _unpack_logz16(g0[1])
  w_base = worldid * nray + c_adr

  # 3x3 same-surface bitwise AND across all 16 lights simultaneously.
  for ky in range(-1, 2):
    ny = wp.clamp(y + ky, 0, height - 1)
    row_off = w_base + ny * width
    for kx in range(-1, 2):
      nx = wp.clamp(x + kx, 0, width - 1)
      sq = row_off + nx
      gq = geom_buf[parity, sq]
      same = gq[0] == inst0
      if same:
        same = wp.abs(_unpack_logz16(gq[1]) - z0) < 0.05 and wp.dot(n0, _unpack_oct12(gq[1])) > 0.92
      if same:
        mq = cur_mask[sq]
        and_lit = and_lit & (mq & wp.uint32(0xFFFF))
        and_dark = and_dark & ((mq >> wp.uint32(16)) & wp.uint32(0xFFFF))
      else:
        and_lit = wp.uint32(0)
        and_dark = wp.uint32(0)

  # 8 wide-penumbra guard taps (radius-2 diagonal + radius-4 cardinal) prevent outer penumbra tails
  # from prematurely entering `SETTLED` (eliminates 8x4 tile-boundary dashes on wide area lights).
  if (and_lit | and_dark) != wp.uint32(0):
    for tap in range(8):
      dx = wp.where(
        tap == 0,
        -2,
        wp.where(
          tap == 1,
          2,
          wp.where(
            tap == 2,
            -2,
            wp.where(tap == 3, 2, wp.where(tap == 4, -4, wp.where(tap == 5, 4, 0))),
          ),
        ),
      )
      dy = wp.where(
        tap == 0,
        -2,
        wp.where(
          tap == 1,
          -2,
          wp.where(
            tap == 2,
            2,
            wp.where(tap == 3, 2, wp.where(tap == 6, -4, wp.where(tap == 7, 4, 0))),
          ),
        ),
      )
      txp = wp.clamp(x + dx, 0, width - 1)
      typ = wp.clamp(y + dy, 0, height - 1)
      sq = w_base + typ * width + txp
      gq = geom_buf[parity, sq]
      same = gq[0] == inst0
      if same:
        same = wp.abs(_unpack_logz16(gq[1]) - z0) < 0.05 and wp.dot(n0, _unpack_oct12(gq[1])) > 0.92
      if same:
        mq = cur_mask[sq]
        and_lit = and_lit & (mq & wp.uint32(0xFFFF))
        and_dark = and_dark & ((mq >> wp.uint32(16)) & wp.uint32(0xFFFF))
      else:
        and_lit = wp.uint32(0)
        and_dark = wp.uint32(0)

  unanimous_now = and_lit | (and_dark << wp.uint32(16))
  if tf == 0 or unanimous_now == wp.uint32(0):
    unanimous_buf[parity, slot] = wp.vec2ui(unanimous_now, wp.uint32(0))
    settled_out[slot] = wp.uint32(0)
    return

  # Require >= 3 consecutive unanimous frames (`u1=now`, `u2=now&prev_u1`, `u3=now&prev_u2`)
  # so outer penumbra tails with sparse blocker hits never prematurely enter `SETTLED`.
  prev_u1 = wp.uint32(0)
  prev_u2 = wp.uint32(0)
  st = int(u8s(out, out.table.flow_status, 1)[worldid, adr])
  if st == wp.static(int(FlowStatus.VALID)):
    mv = read_motion(tmp, worldid, adr)
    px_p = int(wp.floor(float(x) + 0.5 + mv[0]))
    py_p = int(wp.floor(float(y) + 0.5 + mv[1]))
    if px_p >= 0 and px_p < width and py_p >= 0 and py_p < height:
      p_slot = w_base + py_p * width + px_p
      gp = geom_buf[prev_parity, p_slot]
      if gp[0] == inst0 and wp.abs(_unpack_logz16(gp[1]) - z0) < 0.05 and wp.dot(n0, _unpack_oct12(gp[1])) > 0.92:
        pu = unanimous_buf[prev_parity, p_slot]
        prev_u1 = pu[0]
        prev_u2 = pu[1]

  keep = (~light_dirty[worldid]) & wp.uint32(0xFFFF)
  keep32 = keep | (keep << wp.uint32(16))
  u2_now = unanimous_now & prev_u1 & keep32
  unanimous_buf[parity, slot] = wp.vec2ui(unanimous_now, u2_now)
  settled_out[slot] = unanimous_now & prev_u2 & keep32


def _dynamic_caster_spheres(scene: GpuScene, layout: Layout, frame: Frame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Precomputes `(pose_cols, local_centre, local_radius)` for dynamic shadow-casting instances."""
  types = host_copy(scene.instance_type).astype(np.int64)
  rendered = np.zeros(len(types), bool)
  rendered[np.asarray(scene.rendered, np.int64)] = True
  moving = np.asarray(layout.dynamic, bool).copy()
  for group in ("pose", "size", "mesh"):
    moving |= np.asarray(layout.groups[group], bool)
  # A declared ray visibility column may turn shadows on in any world (`trace.ray_visible`).
  casts = ((np.asarray(scene.instance_twosided[: len(types)], np.int64) & NO_SHADOW) == 0) | (
    np.asarray(layout.ray_visibility_slot, np.int64) >= 0
  )
  ids = np.flatnonzero(rendered & moving & casts).astype(np.int32)
  if len(ids) == 0:
    return np.zeros(0, np.int32), np.zeros((0, 3), np.float32), np.zeros(0, np.float32)

  cols = np.asarray(layout.pose_slot, np.int32)[ids]
  sizes_all = np.asarray(host_copy(frame.instance_size), np.float32)
  if sizes_all.ndim == 2:
    sizes_all = sizes_all[None, :, :]
  meshes_all = np.asarray(host_copy(frame.instance_mesh), np.int32)
  if meshes_all.ndim == 1:
    meshes_all = meshes_all[None, :]
  mc_arr, mh_arr = scene.meshes.local_boxes()
  mc = host_copy(mc_arr) if mc_arr.shape[0] > 0 else np.zeros((0, 3), np.float32)
  mh = host_copy(mh_arr) if mh_arr.shape[0] > 0 else np.zeros((0, 3), np.float32)

  local_c = np.zeros((len(ids), 3), np.float32)
  local_r = np.zeros(len(ids), np.float32)
  for k, gi in enumerate(ids):
    gt = int(types[gi])
    sz_rows = sizes_all[:, gi, :]
    if gt in (int(ShapeType.MESH), int(ShapeType.SDF)):
      ms = np.unique(meshes_all[:, gi])
      valid_ms = [int(m) for m in ms if 0 <= int(m) < len(mh)]
      if len(valid_ms) == 1:
        m0 = valid_ms[0]
        local_c[k] = mc[m0]
        local_r[k] = float(np.sqrt(np.sum(mh[m0] * mh[m0])))
      elif len(valid_ms) > 1:
        lo_m = np.min(mc[valid_ms] - mh[valid_ms], axis=0)
        hi_m = np.max(mc[valid_ms] + mh[valid_ms], axis=0)
        local_c[k] = 0.5 * (lo_m + hi_m)
        diff_m = hi_m - lo_m
        local_r[k] = 0.5 * float(np.sqrt(np.sum(diff_m * diff_m)))
    elif gt == int(ShapeType.SPHERE):
      local_r[k] = float(np.max(sz_rows[:, 0]))
    elif gt == int(ShapeType.CAPSULE):
      local_r[k] = float(np.max(np.hypot(sz_rows[:, 0], sz_rows[:, 1] + sz_rows[:, 0])))
    elif gt == int(ShapeType.CYLINDER):
      local_r[k] = float(np.max(np.hypot(sz_rows[:, 0], sz_rows[:, 1])))
    elif gt in (int(ShapeType.BOX), int(ShapeType.ELLIPSOID)):
      local_r[k] = float(np.max(np.linalg.norm(sz_rows, axis=1)))
    else:
      local_r[k] = float(max(float(np.max(np.linalg.norm(sz_rows, axis=1))), 0.1))
  # Keep only columns with valid per-world pose slots (`col >= 0`).
  keep = cols >= 0
  return cols[keep], local_c[keep], local_r[keep]


@final
class ShadowCompactionState:
  """Persistent GPU buffers and zero-sync pre/post kernels for shadow-edge temporal compaction."""

  def __init__(
    self,
    *,
    scene: GpuScene,
    layout: Layout,
    frame: Frame,
    nworld: int,
    nray: int,
    sizes: list[tuple[int, int]],
    nlight: int,
    device: wp.Device,
  ) -> None:
    """Allocates double-buffered compaction masks and precomputes dynamic caster bounds."""
    self.device = device
    self.nworld = nworld
    self.nray = nray
    self.sizes = tuple(sizes)
    self.ncam = len(sizes)
    self.nlight = min(nlight, COMPACT_MAX_LIGHTS)
    self.n_slots = max(nworld * nray, 1)
    sz_arr = np.array(sizes if sizes else [(1, 1)], dtype=np.int32)
    self._cam_sizes = wp.array(sz_arr, dtype=wp.vec2i, device=device)

    self.settled_mask = wp.zeros(self.n_slots, dtype=wp.uint32, device=device)
    self.cur_mask = wp.zeros(self.n_slots, dtype=wp.uint32, device=device)
    self.geom_buf = wp.zeros((2, self.n_slots), dtype=wp.vec2ui, device=device)
    self.unanimous_buf = wp.zeros((2, self.n_slots), dtype=wp.vec2ui, device=device)
    self.light_dirty = wp.full(nworld, 0xFFFFFFFF, dtype=wp.uint32, device=device)
    self.prev_lights = wp.zeros((nworld, max(self.nlight, 1)), dtype=Light, device=device)
    self.cam_static = wp.zeros(max(nworld * self.ncam, 1), dtype=wp.uint8, device=device)
    self.prev_cam_reproj = wp.zeros(max(nworld * self.ncam * 4, 4), dtype=wp.vec4, device=device)
    self.moving_spheres = wp.zeros(nworld * MOVING_SPHERE_STRIDE, dtype=wp.vec4, device=device)
    self.moving_count = wp.zeros(nworld, dtype=wp.int32, device=device)
    self.ptrs = wp.zeros(PTR_COUNT, dtype=wp.uint64, device=device)
    self._ptrs_key: tuple[int, int] | None = None

    cols, lc, lr = _dynamic_caster_spheres(scene, layout, frame)
    self.n_dyn = len(cols)
    if self.n_dyn > 0:
      self._dyn_cols = wp.array(cols, dtype=wp.int32, device=device)
      self._dyn_local_c = wp.array(lc, dtype=wp.vec3, device=device)
      self._dyn_local_r = wp.array(lr, dtype=wp.float32, device=device)
    else:
      self._dyn_cols = wp.zeros(1, dtype=wp.int32, device=device)
      self._dyn_local_c = wp.zeros(1, dtype=wp.vec3, device=device)
      self._dyn_local_r = wp.zeros(1, dtype=wp.float32, device=device)

    # Device snapshots for zero-sync invalidation of visibility, size, mesh, opacity, and flex.
    self._prev_visible = wp.clone(frame.instance_visible)
    self._prev_size = wp.clone(frame.instance_size)
    self._prev_mesh = wp.clone(frame.instance_mesh)
    self._prev_inst_color = wp.clone(frame.instance_color)
    self._prev_mat_color = wp.clone(frame.material_base_color)
    self._prev_flex_vert = (
      wp.clone(frame.flex_vert) if frame.flex_vert.size > 0 else wp.zeros((1, 0), dtype=wp.vec3, device=device)
    )
    self._last_frame: Frame | None = None

  def matches(self, *, nworld: int, nray: int, sizes: list[tuple[int, int]], nlight: int) -> bool:
    """Whether allocated buffer dimensions match `(nworld, nray, sizes, nlight)`."""
    return (
      self.nworld == nworld
      and self.nray == nray
      and self.sizes == tuple(sizes)
      and self.nlight == min(nlight, COMPACT_MAX_LIGHTS)
    )

  def prepare(
    self,
    *,
    cams: Cameras,
    tmp: Temporal,
    lit_lights: wp.array2d[Light],
    frame: Frame,
    static_poses: bool,
  ) -> None:
    """Runs zero-sync GPU dirty-light, static-camera, and moving-caster swept-sphere checks."""
    dev = self.device
    key = (int(self.prev_cam_reproj.ptr or 0), int(tmp.reset_history.ptr or 0))
    if self._ptrs_key != key:
      table = np.array(
        [
          int(self.settled_mask.ptr or 0),
          int(self.cur_mask.ptr or 0),
          int(self.geom_buf.ptr or 0),
          int(self.light_dirty.ptr or 0),
          int(self.cam_static.ptr or 0),
          key[0],
          int(self.moving_spheres.ptr or 0),
          int(self.moving_count.ptr or 0),
          key[1],
        ],
        dtype=np.uint64,
      )
      wp.copy(self.ptrs, wp.array(table, dtype=wp.uint64, device="cpu"))
      self._ptrs_key = key
    wp.launch(
      _reset_frame_flags,
      dim=self.nworld,
      inputs=[tmp.frame, tmp.reset_history],
      outputs=[self.light_dirty, self.moving_count, self.moving_spheres],
      device=dev,
    )
    if self.nlight > 0:
      wp.launch(
        _check_lights_dirty,
        dim=(self.nworld, self.nlight),
        inputs=[lit_lights, self.prev_lights],
        outputs=[self.light_dirty],
        device=dev,
      )
    if self.ncam > 0:
      wp.launch(
        _check_cam_static,
        dim=(self.nworld, self.ncam),
        inputs=[cams, tmp.prev_camera, self._cam_sizes],
        outputs=[self.cam_static, self.prev_cam_reproj],
        device=dev,
      )
    if (
      not static_poses
      and self.n_dyn > 0
      and frame.instance_pos.shape[0] > 0
      and tmp.prev_instance_pos.shape[0] > 0
      and tmp.prev_instance_pos.shape[1] == frame.instance_pos.shape[1]
    ):
      wp.launch(
        _gather_moving_casters,
        dim=(self.nworld, self.n_dyn),
        inputs=[
          frame.instance_pos,
          frame.instance_rot,
          tmp.prev_instance_pos,
          tmp.prev_instance_rot,
          self._dyn_cols,
          self._dyn_local_c,
          self._dyn_local_r,
        ],
        outputs=[self.moving_count, self.moving_spheres],
        device=dev,
      )
      wp.launch(
        _merge_moving_spheres,
        dim=self.nworld,
        inputs=[],
        outputs=[self.moving_count, self.moving_spheres],
        device=dev,
      )

    # Zero-sync invalidation on visibility, size, mesh, opacity, or deformable flex vertex changes.
    self._last_frame = frame
    shape_mismatch = (
      frame.instance_visible.shape != self._prev_visible.shape
      or frame.instance_size.shape != self._prev_size.shape
      or frame.instance_mesh.shape != self._prev_mesh.shape
      or frame.instance_color.shape != self._prev_inst_color.shape
      or frame.material_base_color.shape != self._prev_mat_color.shape
      or (frame.flex_vert.size > 0 and frame.flex_vert.shape != self._prev_flex_vert.shape)
    )
    if shape_mismatch:
      self.light_dirty.fill_(0xFFFFFFFF)
      self.moving_count.fill_(-1)
    else:
      ninst_chk = max(
        frame.instance_visible.shape[1],
        frame.instance_size.shape[1],
        frame.instance_mesh.shape[1],
        frame.instance_color.shape[1],
      )
      if ninst_chk > 0:
        wp.launch(
          _check_instance_casters_dirty,
          dim=(self.nworld, ninst_chk),
          inputs=[
            frame.instance_visible,
            self._prev_visible,
            frame.instance_size,
            self._prev_size,
            frame.instance_mesh,
            self._prev_mesh,
            frame.instance_color,
            self._prev_inst_color,
          ],
          outputs=[self.light_dirty, self.moving_count],
          device=dev,
        )
      if frame.material_base_color.shape[0] > 0 and frame.material_base_color.shape[1] > 0:
        wp.launch(
          _check_material_opacity_dirty,
          dim=(self.nworld, frame.material_base_color.shape[1]),
          inputs=[frame.material_base_color, self._prev_mat_color],
          outputs=[self.light_dirty, self.moving_count],
          device=dev,
        )
      if frame.flex_vert.size > 0:
        wp.launch(
          _check_flex_dirty,
          dim=(self.nworld, frame.flex_vert.shape[1]),
          inputs=[frame.flex_vert, self._prev_flex_vert],
          outputs=[self.light_dirty, self.moving_count],
          device=dev,
        )

  def classify(
    self,
    *,
    cams: Cameras,
    tmp: Temporal,
    out: OutputArrays,
    lit_lights: wp.array2d[Light],
    nunit: int,
    sizes: list[tuple[int, int]],
    adrs: list[int],
    uniform_tiled: bool,
  ) -> None:
    """Classifies `SETTLED` vs `EDGE` for next frame (8x4 tiles) and snapshots `prev_lights`."""
    dev = self.device
    ncam = len(sizes)
    if uniform_tiled and ncam > 0:
      w0, h0 = sizes[0]
      tx0 = (w0 + 7) // 8
      ty0 = (h0 + 3) // 4
      wp.launch(
        _classify_shadow_settled,
        dim=(nunit * ncam, ty0, tx0, 32),
        inputs=[
          cams,
          tmp,
          out,
          self.cur_mask,
          self.geom_buf,
          self.unanimous_buf,
          self.light_dirty,
          -ncam,
          0,
          w0,
          h0,
          self.nray,
        ],
        outputs=[self.settled_mask],
        device=dev,
      )
    else:
      for ci, (wc, hc) in enumerate(sizes):
        txc = (wc + 7) // 8
        tyc = (hc + 3) // 4
        wp.launch(
          _classify_shadow_settled,
          dim=(nunit, tyc, txc, 32),
          inputs=[
            cams,
            tmp,
            out,
            self.cur_mask,
            self.geom_buf,
            self.unanimous_buf,
            self.light_dirty,
            ci,
            adrs[ci],
            wc,
            hc,
            self.nray,
          ],
          outputs=[self.settled_mask],
          device=dev,
        )
    if self.nlight > 0:
      wp.launch(
        _copy_prev_lights,
        dim=(self.nworld, self.nlight),
        inputs=[lit_lights],
        outputs=[self.prev_lights],
        device=dev,
      )
    f_snap = self._last_frame
    if f_snap is not None:
      if self._prev_visible.shape == f_snap.instance_visible.shape:
        wp.copy(self._prev_visible, f_snap.instance_visible)
      else:
        self._prev_visible = wp.clone(f_snap.instance_visible)
      if self._prev_size.shape == f_snap.instance_size.shape:
        wp.copy(self._prev_size, f_snap.instance_size)
      else:
        self._prev_size = wp.clone(f_snap.instance_size)
      if self._prev_mesh.shape == f_snap.instance_mesh.shape:
        wp.copy(self._prev_mesh, f_snap.instance_mesh)
      else:
        self._prev_mesh = wp.clone(f_snap.instance_mesh)
      if self._prev_inst_color.shape == f_snap.instance_color.shape:
        wp.copy(self._prev_inst_color, f_snap.instance_color)
      else:
        self._prev_inst_color = wp.clone(f_snap.instance_color)
      if self._prev_mat_color.shape == f_snap.material_base_color.shape:
        wp.copy(self._prev_mat_color, f_snap.material_base_color)
      else:
        self._prev_mat_color = wp.clone(f_snap.material_base_color)
      if f_snap.flex_vert.size > 0:
        if self._prev_flex_vert.shape == f_snap.flex_vert.shape:
          wp.copy(self._prev_flex_vert, f_snap.flex_vert)
        else:
          self._prev_flex_vert = wp.clone(f_snap.flex_vert)
