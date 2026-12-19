"""16x16 tile-binned projected decals (`core/post/decals.py`).

Projects oriented bounding box (OBB) decals onto rendered geometry in screen space with per-world
poses, OBB local `[-0.5, 0.5]^3` containment, surface-normal angle cutoff (preventing grazing
projection stretch), and smooth edge feathering:

1. `_clear_tiles`: zeroes per-tile decal counts.
2. `_bin_decals`: projects each decal OBB's 8 world corners through the camera frustum into
   screen-space 16x16 tiles (`DECAL_TILE = 16`) per world.
3. `_apply_decals`: each pixel evaluates only the decals binned into its own 16x16 tile,
   blending albedo / HDR radiance and optional roughness in linear space.

Zero overhead when `ndecal == 0`. Pre-allocated tile tables keep every launch fixed-shape
(CUDA-graph capturable, no host readback).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.post.display.helpers import unit_world as _unit_world

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

  from raywarp._base.dims import Floats

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Screen-space tile edge length [px] for decal binning.
DECAL_TILE: Final = 16
# Maximum number of decals stored per 16x16 tile.
MAX_DECALS_PER_TILE: Final = 32


@wp.struct
class Decal:
  """One projected OBB decal instance (per-world pose and appearance).

  Attributes:
    inv_xform: 4x4 affine matrix mapping world points into unit OBB space `[-0.5, 0.5]^3`.
    center: OBB center in world space [m].
    axis_x, axis_y, axis_z: OBB half-extent axes in world space [m] (8 corners are
      `center +/- axis_x +/- axis_y +/- axis_z`).
    forward: unit world-space projection normal (surface normals with `dot(n, forward) < angle_cos`
      are rejected).
    color: linear RGB colour and alpha opacity `(r, g, b, a)`.
    roughness: target perceptual roughness in `[0, 1]` (`< 0`: leave surface roughness unchanged).
    angle_cos: minimum `dot(surface_normal, forward)` required for projection.
    fade_edge: feather width along OBB boundaries in `[0, 0.5]`.
  """

  inv_xform: wp.mat44
  center: wp.vec3
  axis_x: wp.vec3
  axis_y: wp.vec3
  axis_z: wp.vec3
  forward: wp.vec3
  color: wp.vec4
  roughness: wp.float32
  angle_cos: wp.float32
  fade_edge: wp.float32


def make_decal(
  pos: tuple[float, float, float],
  size: tuple[float, float, float],
  color: tuple[float, float, float, float],
  *,
  rot: Floats[[3, 3]] | None = None,
  roughness: float = -1.0,
  angle_deg: float = 60.0,
  fade_edge: float = 0.05,
) -> Decal:
  """Builds a `Decal` struct from world position `pos`, full OBB extents `size = (sx, sy, sz)`,
  rotation matrix `rot` (3x3, defaults to identity where `+Z` is the projection normal), linear
  RGBA `color`, optional roughness override, angle cutoff [deg], and edge feather."""
  r = np.eye(3, dtype=np.float64) if rot is None else np.asarray(rot, dtype=np.float64).reshape(3, 3)
  sx, sy, sz = (max(float(s), 1.0e-5) for s in size)
  p = np.asarray(pos, dtype=np.float64).reshape(3)
  # World-to-OBB-local: scale^-1 * R^T * (x - p).
  inv_scale = np.diag(np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float64))
  lin = inv_scale @ r.T
  tr = -(lin @ p)
  m = np.eye(4, dtype=np.float32)
  m[:3, :3] = lin.astype(np.float32)
  m[:3, 3] = tr.astype(np.float32)
  fwd_norm = math.sqrt(float(r[0, 2] * r[0, 2] + r[1, 2] * r[1, 2] + r[2, 2] * r[2, 2]))
  fwd = r[:, 2] / max(fwd_norm, 1.0e-8)
  d = Decal()
  d.inv_xform = wp.mat44(*m.reshape(-1).tolist())
  d.center = wp.vec3(float(p[0]), float(p[1]), float(p[2]))
  d.axis_x = wp.vec3(*(r[:, 0] * (0.5 * sx)).astype(np.float32).tolist())
  d.axis_y = wp.vec3(*(r[:, 1] * (0.5 * sy)).astype(np.float32).tolist())
  d.axis_z = wp.vec3(*(r[:, 2] * (0.5 * sz)).astype(np.float32).tolist())
  d.forward = wp.vec3(float(fwd[0]), float(fwd[1]), float(fwd[2]))
  d.color = wp.vec4(float(color[0]), float(color[1]), float(color[2]), float(color[3]))
  d.roughness = float(roughness)
  d.angle_cos = float(math.cos(math.radians(angle_deg)))
  d.fade_edge = float(max(min(fade_edge, 0.5), 0.0))
  return d


@wp.func(inline=True)
def _edge_weight(
  # In:
  coord: float,
  fade: float,
) -> float:
  """Smooth edge fade weight in `[0, 1]` for local OBB coordinate `coord` in `[-0.5, 0.5]`."""
  dist = 0.5 - wp.abs(coord)
  if dist <= 0.0:
    return 0.0
  if fade <= 1.0e-6 or dist >= fade:
    return 1.0
  t = dist / fade
  return t * t * (3.0 - 2.0 * t)


@wp.func
def eval_decal_at(
  # In:
  decal: Decal,
  world_pos: wp.vec3,
  world_normal: wp.vec3,
) -> tuple[bool, wp.vec2, float]:
  """Projects `world_pos` and `world_normal` into `decal`'s OBB space, returning
  `(inside, uv, effective_alpha)` with OBB bounds, angle cutoff and edge feathering applied."""
  ndf = wp.dot(world_normal, decal.forward)
  if ndf < decal.angle_cos:
    return False, wp.vec2(0.0), 0.0
  p4 = decal.inv_xform @ wp.vec4(world_pos[0], world_pos[1], world_pos[2], 1.0)
  lx = p4[0]
  ly = p4[1]
  lz = p4[2]
  if wp.abs(lx) > 0.5 or wp.abs(ly) > 0.5 or wp.abs(lz) > 0.5:
    return False, wp.vec2(0.0), 0.0
  wx = _edge_weight(lx, decal.fade_edge)
  wy = _edge_weight(ly, decal.fade_edge)
  wz = _edge_weight(lz, decal.fade_edge)
  alpha = decal.color[3] * wx * wy * wz
  if alpha <= 0.0:
    return False, wp.vec2(0.0), 0.0
  return True, wp.vec2(lx + 0.5, ly + 0.5), alpha


@wp.kernel
def _clear_tiles(
  # In:
  worlds: wp.array1d[int],
  ncam: int,
  # Out:
  tile_counts: wp.array2d[int],
) -> None:
  """Zeroes per-world (or per-`(world, cam)`) 16x16 decal tile counts for active launch units."""
  uc, t = wp.tid()
  if ncam > 1:
    unit = uc // ncam
    c_id = uc - unit * ncam
  else:
    unit = uc
    c_id = 0
  w = _unit_world(worlds, unit)
  if w < 0:
    return
  row = w * ncam + c_id if ncam > 1 else w
  tile_counts[row, t] = 0


@wp.func
def _camera_projection(
  fovy_deg: float,
  intr: wp.vec4,
  sensor_w: float,
  sensor_h: float,
  width: int,
  height: int,
) -> wp.vec4:
  """Returns `(fx, fy, cx, cy)` in pixels from either custom intrinsics or symmetric `fovy_deg`."""
  if sensor_w > 0.0 and sensor_h > 0.0 and intr[0] > 0.0 and intr[1] > 0.0:
    sw = sensor_w
    sh = sensor_h
    aspect = float(width) / float(height)
    s_aspect = sw / sh
    if aspect > s_aspect:
      sh = sw / aspect
    elif aspect < s_aspect:
      sw = sh * aspect
    return wp.vec4(
      intr[0] * float(width) / sw,
      intr[1] * float(height) / sh,
      (0.5 - intr[2] / sw) * float(width),
      (0.5 - intr[3] / sh) * float(height),
    )
  fovy = fovy_deg * wp.static(math.pi / 180.0)
  fy = 0.5 * float(height) / wp.max(wp.tan(0.5 * fovy), 1.0e-5)
  return wp.vec4(fy, fy, 0.5 * float(width), 0.5 * float(height))


@wp.kernel
def _bin_decals(
  # In:
  decals: wp.array2d[Decal],
  cam_pos: wp.array1d[wp.vec3],
  cam_rot: wp.array1d[wp.mat33],
  cam_fovy_deg: wp.array1d[float],
  cam_intrinsics: wp.array1d[wp.vec4],
  sensor_w: float,
  sensor_h: float,
  conservative_full: int,
  worlds: wp.array1d[int],
  world_skip: wp.array1d[wp.bool],
  use_skip: int,
  width: int,
  height: int,
  tiles_x: int,
  tiles_y: int,
  # Out:
  tile_counts: wp.array2d[int],
  tile_ids: wp.array3d[int],
) -> None:
  """Projects decal `(w, di)` OBB corners into screen space and bins it into 16x16 tiles."""
  unit, di = wp.tid()
  w = _unit_world(worlds, unit)
  if w < 0 or decals.shape[0] <= 0 or di >= decals.shape[1]:
    return
  if use_skip != 0 and world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]:
    return
  d = decals[w % decals.shape[0], di]
  if d.color[3] <= 0.0:
    return
  if conservative_full != 0 or cam_pos.shape[0] <= 0 or cam_rot.shape[0] <= 0 or cam_fovy_deg.shape[0] <= 0:
    tx0, tx1, ty0, ty1 = 0, tiles_x - 1, 0, tiles_y - 1
  else:
    cpos = cam_pos[w % cam_pos.shape[0]]
    crot_t = wp.transpose(cam_rot[w % cam_rot.shape[0]])
    intr_v = cam_intrinsics[w % cam_intrinsics.shape[0]] if cam_intrinsics.shape[0] > 0 else wp.vec4(0.0)
    proj = _camera_projection(
      cam_fovy_deg[w % cam_fovy_deg.shape[0]],
      intr_v,
      sensor_w,
      sensor_h,
      width,
      height,
    )
    min_x, max_x, min_y, max_y = float(width), float(-1.0), float(height), float(-1.0)
    any_front, any_behind = int(0), int(0)
    for k in range(8):
      sx = wp.where((k & 1) != 0, 1.0, -1.0)
      sy = wp.where((k & 2) != 0, 1.0, -1.0)
      sz = wp.where((k & 4) != 0, 1.0, -1.0)
      pc = crot_t @ (d.center + d.axis_x * sx + d.axis_y * sy + d.axis_z * sz - cpos)
      z = -pc[2]
      if z > 1.0e-4:
        any_front = 1
        px = proj[2] + (pc[0] / z) * proj[0]
        py = proj[3] - (pc[1] / z) * proj[1]
        min_x = wp.min(min_x, px)
        max_x = wp.max(max_x, px)
        min_y = wp.min(min_y, py)
        max_y = wp.max(max_y, py)
      else:
        any_behind = 1
    if any_front == 0:
      return
    if any_behind != 0:
      min_x, max_x, min_y, max_y = 0.0, float(width - 1), 0.0, float(height - 1)
    if max_x < 0.0 or min_x >= float(width) or max_y < 0.0 or min_y >= float(height):
      return
    cl_x0 = wp.clamp(min_x, 0.0, float(width - 1))
    cl_x1 = wp.clamp(max_x, 0.0, float(width - 1))
    cl_y0 = wp.clamp(min_y, 0.0, float(height - 1))
    cl_y1 = wp.clamp(max_y, 0.0, float(height - 1))
    tx0 = wp.clamp(int(wp.floor(cl_x0)) // wp.static(DECAL_TILE), 0, tiles_x - 1)
    tx1 = wp.clamp(int(wp.floor(cl_x1)) // wp.static(DECAL_TILE), 0, tiles_x - 1)
    ty0 = wp.clamp(int(wp.floor(cl_y0)) // wp.static(DECAL_TILE), 0, tiles_y - 1)
    ty1 = wp.clamp(int(wp.floor(cl_y1)) // wp.static(DECAL_TILE), 0, tiles_y - 1)
  for ty in range(ty0, ty1 + 1):
    for tx in range(tx0, tx1 + 1):
      tidx = ty * tiles_x + tx
      slot = wp.atomic_add(tile_counts, w, tidx, 1)
      if slot < wp.static(MAX_DECALS_PER_TILE):
        tile_ids[w, tidx, slot] = di


@wp.kernel
def _bin_decals_batched(
  # In:
  decals: wp.array2d[Decal],
  cam_pos: wp.array2d[wp.vec3],
  cam_rot: wp.array2d[wp.mat33],
  cam_fovy_deg: wp.array2d[float],
  cam_intrinsics: wp.array2d[wp.vec4],
  lens: wp.array1d[Lens],
  sensor_sizes: wp.array1d[wp.vec2],
  conservative_flags: wp.array1d[int],
  ncam: int,
  worlds: wp.array1d[int],
  world_skip: wp.array1d[wp.bool],
  use_skip: int,
  width: int,
  height: int,
  tiles_x: int,
  tiles_y: int,
  # Out:
  tile_counts: wp.array2d[int],
  tile_ids: wp.array3d[int],
) -> None:
  """Batched multi-camera variant of `_bin_decals` over `(nunit * ncam, ndecal)`."""
  uc, di = wp.tid()
  unit = uc // ncam
  c_id = uc - unit * ncam
  w = _unit_world(worlds, unit)
  if w < 0 or decals.shape[0] <= 0 or di >= decals.shape[1] or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  if use_skip != 0 and world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]:
    return
  d = decals[w % decals.shape[0], di]
  if d.color[3] <= 0.0:
    return
  row = w * ncam + c_id
  if (
    conservative_flags[c_id] != 0
    or cam_pos.shape[0] <= 0
    or cam_pos.shape[1] <= 0
    or cam_rot.shape[0] <= 0
    or cam_rot.shape[1] <= 0
    or cam_fovy_deg.shape[0] <= 0
    or cam_fovy_deg.shape[1] <= 0
  ):
    tx0, tx1, ty0, ty1 = 0, tiles_x - 1, 0, tiles_y - 1
  else:
    cpos = cam_pos[w % cam_pos.shape[0], c_id % cam_pos.shape[1]]
    crot_t = wp.transpose(cam_rot[w % cam_rot.shape[0], c_id % cam_rot.shape[1]])
    ss = sensor_sizes[c_id]
    intr_v = (
      cam_intrinsics[w % cam_intrinsics.shape[0], c_id % cam_intrinsics.shape[1]]
      if (cam_intrinsics.shape[0] > 0 and cam_intrinsics.shape[1] > 0)
      else wp.vec4(0.0)
    )
    proj = _camera_projection(
      cam_fovy_deg[w % cam_fovy_deg.shape[0], c_id % cam_fovy_deg.shape[1]],
      intr_v,
      ss[0],
      ss[1],
      width,
      height,
    )
    min_x, max_x, min_y, max_y = float(width), float(-1.0), float(height), float(-1.0)
    any_front, any_behind = int(0), int(0)
    for k in range(8):
      sx = wp.where((k & 1) != 0, 1.0, -1.0)
      sy = wp.where((k & 2) != 0, 1.0, -1.0)
      sz = wp.where((k & 4) != 0, 1.0, -1.0)
      pc = crot_t @ (d.center + d.axis_x * sx + d.axis_y * sy + d.axis_z * sz - cpos)
      z = -pc[2]
      if z > 1.0e-4:
        any_front = 1
        px = proj[2] + (pc[0] / z) * proj[0]
        py = proj[3] - (pc[1] / z) * proj[1]
        min_x = wp.min(min_x, px)
        max_x = wp.max(max_x, px)
        min_y = wp.min(min_y, py)
        max_y = wp.max(max_y, py)
      else:
        any_behind = 1
    if any_front == 0:
      return
    if any_behind != 0:
      min_x, max_x, min_y, max_y = 0.0, float(width - 1), 0.0, float(height - 1)
    if max_x < 0.0 or min_x >= float(width) or max_y < 0.0 or min_y >= float(height):
      return
    cl_x0 = wp.clamp(min_x, 0.0, float(width - 1))
    cl_x1 = wp.clamp(max_x, 0.0, float(width - 1))
    cl_y0 = wp.clamp(min_y, 0.0, float(height - 1))
    cl_y1 = wp.clamp(max_y, 0.0, float(height - 1))
    tx0 = wp.clamp(int(wp.floor(cl_x0)) // wp.static(DECAL_TILE), 0, tiles_x - 1)
    tx1 = wp.clamp(int(wp.floor(cl_x1)) // wp.static(DECAL_TILE), 0, tiles_x - 1)
    ty0 = wp.clamp(int(wp.floor(cl_y0)) // wp.static(DECAL_TILE), 0, tiles_y - 1)
    ty1 = wp.clamp(int(wp.floor(cl_y1)) // wp.static(DECAL_TILE), 0, tiles_y - 1)
  for ty in range(ty0, ty1 + 1):
    for tx in range(tx0, tx1 + 1):
      tidx = ty * tiles_x + tx
      slot = wp.atomic_add(tile_counts, row, tidx, 1)
      if slot < wp.static(MAX_DECALS_PER_TILE):
        tile_ids[row, tidx, slot] = di


@wp.kernel
def _sort_tiles(
  # In:
  worlds: wp.array1d[int],
  ncam: int,
  tile_counts: wp.array2d[int],
  # Out:
  tile_ids: wp.array3d[int],
) -> None:
  """Sorts each 16x16 tile's binned decal indices in ascending `di` order so overlapping
  non-commutative alpha blends are 100% deterministic across parallel GPU threads."""
  uc, tidx = wp.tid()
  if ncam > 1:
    unit = uc // ncam
    c_id = uc - unit * ncam
  else:
    unit = uc
    c_id = 0
  w = _unit_world(worlds, unit)
  if w < 0:
    return
  row = w * ncam + c_id if ncam > 1 else w
  raw_count = tile_counts[row, tidx]
  if raw_count <= 1 or raw_count > wp.static(MAX_DECALS_PER_TILE):
    return
  for i in range(1, raw_count):
    key = tile_ids[row, tidx, i]
    j = i - 1
    while j >= 0 and tile_ids[row, tidx, j] > key:
      tile_ids[row, tidx, j + 1] = tile_ids[row, tidx, j]
      j -= 1
    tile_ids[row, tidx, j + 1] = key


@wp.kernel
def _apply_decals(
  # In:
  decals: wp.array2d[Decal],
  tile_counts: wp.array2d[int],
  tile_ids: wp.array3d[int],
  position: wp.array3d[wp.vec3],
  normal: wp.array3d[wp.vec3],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[wp.bool],
  use_skip: int,
  tiles_x: int,
  write_roughness: int,
  # Out:
  color_buf: wp.array3d[wp.vec3],
  roughness_buf: wp.array3d[float],
) -> None:
  """Applies all decals binned into pixel `(x, y)`'s 16x16 tile onto `color_buf` (and optionally
  `roughness_buf`)."""
  unit, y, x = wp.tid()
  w = _unit_world(worlds, unit)
  if w < 0 or decals.shape[0] <= 0:
    return
  if use_skip != 0 and world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]:
    return
  tidx = (y // wp.static(DECAL_TILE)) * tiles_x + (x // wp.static(DECAL_TILE))
  raw_count = tile_counts[w, tidx]
  if raw_count <= 0:
    return
  overflow = raw_count > wp.static(MAX_DECALS_PER_TILE)
  count = decals.shape[1] if overflow else raw_count
  nrm = normal[w, y, x]
  if wp.length_sq(nrm) < 1.0e-6:
    return
  nrm = wp.normalize(nrm)
  pos = position[w, y, x]
  c = color_buf[w, y, x]
  r = float(0.0)
  if write_roughness != 0:
    r = roughness_buf[w, y, x]
  for k in range(count):
    di = k if overflow else tile_ids[w, tidx, k]
    d = decals[w % decals.shape[0], di]
    hit, _uv, alpha = eval_decal_at(d, pos, nrm)
    if hit:
      dc = wp.vec3(d.color[0], d.color[1], d.color[2])
      c = c + (dc - c) * alpha
      if write_roughness != 0 and d.roughness >= 0.0:
        r = r + (d.roughness - r) * alpha
  color_buf[w, y, x] = c
  if write_roughness != 0:
    roughness_buf[w, y, x] = r


@wp.kernel
def _apply_decals_flat_batched(
  # In:
  decals: wp.array2d[Decal],
  tile_counts: wp.array2d[int],
  tile_ids: wp.array3d[int],
  position: wp.array2d[wp.vec3],
  normal: wp.array2d[wp.vec3],
  lens: wp.array1d[Lens],
  ncam: int,
  worlds: wp.array1d[int],
  world_skip: wp.array1d[wp.bool],
  use_skip: int,
  width: int,
  tiles_x: int,
  write_roughness: int,
  # Out:
  color_buf: wp.array2d[wp.vec3],
  roughness_buf: wp.array2d[float],
) -> None:
  """Batched multi-camera flat variant of `_apply_decals` over `(nunit * ncam, height, width)`."""
  uc, y, x = wp.tid()
  unit = uc // ncam
  c_id = uc - unit * ncam
  w = _unit_world(worlds, unit)
  if w < 0 or decals.shape[0] <= 0 or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  if use_skip != 0 and world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]:
    return
  row = w * ncam + c_id
  tidx = (y // wp.static(DECAL_TILE)) * tiles_x + (x // wp.static(DECAL_TILE))
  raw_count = tile_counts[row, tidx]
  if raw_count <= 0:
    return
  overflow = raw_count > wp.static(MAX_DECALS_PER_TILE)
  count = decals.shape[1] if overflow else raw_count
  adr = lens[c_id].adr + y * width + x
  nrm = normal[w, adr]
  if wp.length_sq(nrm) < 1.0e-6:
    return
  nrm = wp.normalize(nrm)
  pos = position[w, adr]
  c = color_buf[w, adr]
  r = float(0.0)
  if write_roughness != 0:
    r = roughness_buf[w, adr]
  for k in range(count):
    di = k if overflow else tile_ids[row, tidx, k]
    d = decals[w % decals.shape[0], di]
    hit, _uv, alpha = eval_decal_at(d, pos, nrm)
    if hit:
      dc = wp.vec3(d.color[0], d.color[1], d.color[2])
      c = c + (dc - c) * alpha
      if write_roughness != 0 and d.roughness >= 0.0:
        r = r + (d.roughness - r) * alpha
  color_buf[w, adr] = c
  if write_roughness != 0:
    roughness_buf[w, adr] = r


@final
class DecalPass[NWorld: IntVar, H: IntVar, W: IntVar]:
  """Pre-allocated, CUDA-graph-capturable 16x16 tile-binned projected decal pass."""

  tile_counts: wp.array[int, [NWorld, int]]
  tile_ids: wp.array[int, [NWorld, int, 32]]

  def __init__(self, device: wp.DeviceLike, nworld: Int[NWorld], width: Int[W], height: Int[H]) -> None:
    """Allocates 16x16 screen-space tile lists on `device` for `(nworld, height, width)`."""
    if nworld < 1 or width < 1 or height < 1:
      raise ValueError(f"DecalPass dimensions must be positive, got ({nworld}, {height}, {width})")
    self.device = wp.get_device(device)
    self.nworld = nworld
    self.width = width
    self.height = height
    self.tiles_x = (width + DECAL_TILE - 1) // DECAL_TILE
    self.tiles_y = (height + DECAL_TILE - 1) // DECAL_TILE
    self.ntile = self.tiles_x * self.tiles_y
    self.tile_counts = wp.zeros((nworld, self.ntile), dtype=int, device=self.device)
    self.tile_ids = wp.zeros((nworld, self.ntile, MAX_DECALS_PER_TILE), dtype=int, device=self.device)
    self._no_roughness: wp.array[float, [int, int, int]] = wp.zeros((1, 1, 1), dtype=float, device=self.device)
    self._no_roughness_2d: wp.array[float, [int, int]] = wp.zeros((1, 1), dtype=float, device=self.device)
    self._no_intrinsics: wp.array[wp.vec4, [int]] = wp.zeros((1,), dtype=wp.vec4, device=self.device)
    self._no_intrinsics_2d: wp.array[wp.vec4, [int, int]] = wp.zeros((1, 1), dtype=wp.vec4, device=self.device)
    self._no_skip: wp.array[wp.bool, [int]] = wp.zeros((1,), dtype=wp.bool, device=self.device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=self.device)

  def apply[NRow: IntVar, NDecal: IntVar](  # noqa: PLR0913  # decal pass buffers and camera parameters
    self,
    decals: wp.array[Decal, [NRow, NDecal]],
    *,
    cam_pos: wp.array[wp.vec3, [int]],
    cam_rot: wp.array[wp.mat33, [int]],
    cam_fovy_deg: wp.array[float, [int]],
    position: wp.array[wp.vec3, [NWorld, H, W]],
    normal: wp.array[wp.vec3, [NWorld, H, W]],
    color_buf: wp.array[wp.vec3, [NWorld, H, W]],
    roughness_buf: wp.array[float, [NWorld, H, W]] | None = None,
    cam_intrinsics: wp.array[wp.vec4, [int]] | None = None,
    sensor_size: tuple[float, float] = (0.0, 0.0),
    conservative_full: bool = False,
    world_skip: wp.array[wp.bool, [int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
  ) -> None:
    """Bins per-world `decals` (shape `(1 or nworld, ndecal)`) into 16x16 tiles and composites them
    in-place onto `color_buf` (and optional `roughness_buf`). Zero launches if `ndecal == 0`."""
    ndecal = decals.shape[1]
    if decals.shape[0] <= 0 or ndecal <= 0:
      return
    intr = self._no_intrinsics if (cam_intrinsics is None or cam_intrinsics.shape[0] <= 0) else cam_intrinsics
    has_skip = world_skip is not None and world_skip.shape[0] > 0
    use_skip = 1 if has_skip else 0
    skip_buf = world_skip if (has_skip and world_skip is not None) else self._no_skip
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or self.nworld
    if nunit < 1 or nunit > self.nworld:
      raise ValueError(f"DecalPass.apply: nunit={nunit} out of range [1, {self.nworld}]")
    wp.launch(_clear_tiles, dim=(nunit, self.ntile), inputs=[w_arr, 1], outputs=[self.tile_counts], device=self.device)
    wp.launch(
      _bin_decals,
      dim=(nunit, ndecal),
      inputs=[
        decals,
        cam_pos,
        cam_rot,
        cam_fovy_deg,
        intr,
        float(sensor_size[0]),
        float(sensor_size[1]),
        1 if conservative_full else 0,
        w_arr,
        skip_buf,
        use_skip,
        self.width,
        self.height,
        self.tiles_x,
        self.tiles_y,
      ],
      outputs=[self.tile_counts, self.tile_ids],
      device=self.device,
    )
    wp.launch(
      _sort_tiles,
      dim=(nunit, self.ntile),
      inputs=[w_arr, 1, self.tile_counts],
      outputs=[self.tile_ids],
      device=self.device,
    )
    use_r = 0 if roughness_buf is None else 1
    rbuf = self._no_roughness if roughness_buf is None else roughness_buf
    wp.launch(
      _apply_decals,
      dim=(nunit, self.height, self.width),
      inputs=[decals, self.tile_counts, self.tile_ids, position, normal, w_arr, skip_buf, use_skip, self.tiles_x, use_r],
      outputs=[color_buf, rbuf],
      device=self.device,
    )

  def apply_batched_flat[NRow: IntVar, NDecal: IntVar](  # noqa: PLR0913  # batched multi-cam decal pass
    self,
    decals: wp.array[Decal, [NRow, NDecal]],
    *,
    cam_pos: wp.array[wp.vec3, [int, int]],
    cam_rot: wp.array[wp.mat33, [int, int]],
    cam_fovy_deg: wp.array[float, [int, int]],
    lens: wp.array[Lens, [int]],
    sensor_sizes: wp.array[wp.vec2, [int]],
    conservative_flags: wp.array[int, [int]],
    ncam: int,
    position: wp.array[wp.vec3, [int, int]],
    normal: wp.array[wp.vec3, [int, int]],
    color_buf: wp.array[wp.vec3, [int, int]],
    roughness_buf: wp.array[float, [int, int]] | None = None,
    cam_intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    world_skip: wp.array[wp.bool, [int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
  ) -> None:
    """Batched uniform-resolution multi-camera decal pass (`4` launches total for all `ncam`)."""
    ndecal = decals.shape[1]
    if decals.shape[0] <= 0 or ndecal <= 0:
      return
    if ncam < 1:
      raise ValueError(f"DecalPass.apply_batched_flat: ncam must be >= 1, got {ncam}")
    intr = (
      self._no_intrinsics_2d
      if (cam_intrinsics is None or cam_intrinsics.shape[0] <= 0 or cam_intrinsics.shape[1] <= 0)
      else cam_intrinsics
    )
    has_skip = world_skip is not None and world_skip.shape[0] > 0
    use_skip = 1 if has_skip else 0
    skip_buf = world_skip if (has_skip and world_skip is not None) else self._no_skip
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or (self.nworld // ncam)
    n_rows = nunit * ncam
    if n_rows < 1 or n_rows > self.nworld:
      raise ValueError(f"DecalPass.apply_batched_flat: n_rows={n_rows} out of range [1, {self.nworld}]")
    wp.launch(
      _clear_tiles, dim=(n_rows, self.ntile), inputs=[w_arr, ncam], outputs=[self.tile_counts], device=self.device
    )
    wp.launch(
      _bin_decals_batched,
      dim=(n_rows, ndecal),
      inputs=[
        decals,
        cam_pos,
        cam_rot,
        cam_fovy_deg,
        intr,
        lens,
        sensor_sizes,
        conservative_flags,
        ncam,
        w_arr,
        skip_buf,
        use_skip,
        self.width,
        self.height,
        self.tiles_x,
        self.tiles_y,
      ],
      outputs=[self.tile_counts, self.tile_ids],
      device=self.device,
    )
    wp.launch(
      _sort_tiles,
      dim=(n_rows, self.ntile),
      inputs=[w_arr, ncam, self.tile_counts],
      outputs=[self.tile_ids],
      device=self.device,
    )
    use_r = 0 if roughness_buf is None else 1
    rbuf = self._no_roughness_2d if roughness_buf is None else roughness_buf
    wp.launch(
      _apply_decals_flat_batched,
      dim=(n_rows, self.height, self.width),
      inputs=[
        decals,
        self.tile_counts,
        self.tile_ids,
        position,
        normal,
        lens,
        ncam,
        w_arr,
        skip_buf,
        use_skip,
        self.width,
        self.tiles_x,
        use_r,
      ],
      outputs=[color_buf, rbuf],
      device=self.device,
    )
