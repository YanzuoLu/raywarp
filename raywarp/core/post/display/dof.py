"""Tiled 3-stage linear-HDR gather Depth of Field (Bokeh).

Operates on scene-referred linear HDR radiance before bloom and tone mapping so out-of-focus
specular highlights conserve energy and form bright, smooth bokeh discs. Pipeline per frame:

1. Parallel per-pixel signed thin-lens CoC followed by a separable 16-wide row/column tile
   reduction to 16x16 `(max_abs_coc, min_near_coc)` tiles.
2. 3x3 tile neighborhood dilation for foreground near-field bokeh bleed across tile borders.
3. Fast-path tiled gather: tiles with `max_abs_coc < 0.5` copy center directly; active tiles
   gather golden-angle Vogel-spiral taps with per-pixel blue-noise rotation and CoC-safe bilinear
   fetches into separated near (sampled over near-CoC radius) and far/in-focus layers.

Zero overhead when `dof_aperture <= 0`: no buffers allocated, no kernels launched.
"""

from __future__ import annotations

import math
from typing import Final, final

import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.post.display.helpers import focal_length_y_px as _focal_length_y_px
from raywarp.core.post.display.helpers import unit_world as _unit_world

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

DOF_TILE: Final = 16
_GOLDEN_ANGLE: Final = 2.399963229728653  # pi * (3 - sqrt(5))
_COS_GOLDEN: Final = math.cos(_GOLDEN_ANGLE)
_SIN_GOLDEN: Final = math.sin(_GOLDEN_ANGLE)
_GATHER_TAPS: Final = 32
_INV_TAPS: Final = 1.0 / float(_GATHER_TAPS)


@wp.func
def compute_coc(
  # In:
  depth: float,
  aperture: float,
  focus_dist: float,
  fy_px: float,
  max_coc: float,
  miss_far: float = 0.0,
) -> float:
  """Signed thin-lens circle-of-confusion radius [pixels]: negative in near field, 0 at
  `focus_dist`, positive in far field (clamped to `[-max_coc, max_coc]`). When `miss_far > 0`,
  depths `>= miss_far` are treated as sky misses (`z = +inf`)."""
  if aperture <= 0.0 or max_coc <= 0.0:
    return 0.0
  fd = wp.max(focus_dist, 1.0e-4)
  if not wp.isfinite(depth) or depth <= 0.0 or (miss_far > 0.0 and depth >= miss_far):
    return wp.clamp(aperture * fy_px / fd, -max_coc, max_coc)
  z = wp.max(depth, 1.0e-4)
  coc = aperture * fy_px * (z - fd) / (z * fd)
  return wp.clamp(coc, -max_coc, max_coc)


@wp.func(inline=True)
def _smooth_cover(radius: float, dist: float) -> float:
  """Smooth coverage weight in [0, 1] for a disc of `radius` [px] reaching distance `dist` [px]."""
  return wp.clamp(radius - dist + 0.5, 0.0, 1.0)


@wp.func(inline=True)
def _rotate_golden(dx: float, dy: float) -> tuple[float, float]:
  """Advances a unit Vogel-spiral tap direction by one golden angle step."""
  return (
    dx * wp.static(_COS_GOLDEN) - dy * wp.static(_SIN_GOLDEN),
    dx * wp.static(_SIN_GOLDEN) + dy * wp.static(_COS_GOLDEN),
  )


@wp.func(inline=True)
def _pixel_angle(x: int, y: int) -> float:
  """Per-pixel Interleaved Gradient Noise rotation angle in `[0, 2*pi)` to break Vogel spiral
  polka-dot patterns into smooth bokeh discs."""
  u = 0.06711056 * float(x) + 0.00583715 * float(y)
  v = 52.9829189 * (u - wp.floor(u))
  return (v - wp.floor(v)) * wp.static(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Stage 1: Parallel per-pixel CoC + separable 16-wide tile max/min reduction
# ---------------------------------------------------------------------------


@wp.kernel
def _coc_pixel_flat(
  # In:
  depth: wp.array2d[float],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  adr: int,
  width: int,
  height: int,
  aperture: float,
  focus_dist: float,
  fovy_deg: wp.array2d[float],
  lens: wp.array1d[Lens],
  intrinsics: wp.array2d[wp.vec4],
  use_lens: int,
  cam: int,
  max_coc: float,
  miss_far_flag: int,
  # Out:
  coc_out: wp.array3d[float],
):
  """Stage 1a (flat): coalesced per-pixel signed thin-lens CoC from flat camera slice `adr`
  (`cam < 0` batches `-cam` uniform-resolution cameras into `coc_out[w * ncam + c]`)."""
  uc, y, x = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = adr
  w = _unit_world(worlds, unit)
  if w < 0 or (world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]):
    return
  if (cam < 0 or use_lens != 0) and (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  row = w * (-cam) + c_id if cam < 0 else w
  fovy = fovy_deg[w % fovy_deg.shape[0], c_id]
  if use_lens != 0:
    fy_px = _focal_length_y_px(
      lens[c_id], intrinsics[w % intrinsics.shape[0], c_id % intrinsics.shape[1]], fovy, width, height
    )
  else:
    half_rad = wp.clamp(fovy, 1.0, 179.0) * wp.static(0.5 * math.pi / 180.0)
    fy_px = 0.5 * float(height) / wp.max(wp.tan(half_rad), 1.0e-4)
  far_cutoff = lens[c_id].zfar if (miss_far_flag != 0 and (cam < 0 or use_lens != 0)) else 0.0
  coc_out[row, y, x] = compute_coc(depth[w, c_adr + y * width + x], aperture, focus_dist, fy_px, max_coc, far_cutoff)


@wp.kernel
def _tile_reduce_x(
  # In:
  coc: wp.array3d[float],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  ncam: int,
  # Out:
  row_tiles: wp.array3d[wp.vec2],
):
  """Stage 1b: 16-wide horizontal CoC reduction `(max_abs_coc, min_near_coc)` per scanline."""
  uc, y, tx = wp.tid()
  if ncam > 1:
    unit = uc // ncam
    c_id = uc - unit * ncam
    w = _unit_world(worlds, unit)
    if w < 0 or (world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]):
      return
    row = w * ncam + c_id
  else:
    row = _unit_world(worlds, uc)
    if row < 0 or (world_skip.shape[0] > 0 and world_skip[row % world_skip.shape[0]]):
      return
  width = coc.shape[2]
  x0 = tx * wp.static(DOF_TILE)
  x1 = wp.min(x0 + wp.static(DOF_TILE), width)
  max_abs = float(0.0)
  min_near = float(0.0)
  for x in range(x0, x1):
    c = coc[row, y, x]
    max_abs = wp.max(max_abs, wp.abs(c))
    min_near = wp.min(min_near, c)
  row_tiles[row, y, tx] = wp.vec2(max_abs, min_near)


@wp.kernel
def _tile_reduce_y(
  # In:
  row_tiles: wp.array3d[wp.vec2],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  ncam: int,
  # Out:
  tiles: wp.array3d[wp.vec2],
):
  """Stage 1c: 16-wide vertical reduction from `row_tiles` into 16x16 `(max_abs, min_near)`."""
  uc, ty, tx = wp.tid()
  if ncam > 1:
    unit = uc // ncam
    c_id = uc - unit * ncam
    w = _unit_world(worlds, unit)
    if w < 0 or (world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]):
      return
    row = w * ncam + c_id
  else:
    row = _unit_world(worlds, uc)
    if row < 0 or (world_skip.shape[0] > 0 and world_skip[row % world_skip.shape[0]]):
      return
  height = row_tiles.shape[1]
  y0 = ty * wp.static(DOF_TILE)
  y1 = wp.min(y0 + wp.static(DOF_TILE), height)
  max_abs = float(0.0)
  min_near = float(0.0)
  for y in range(y0, y1):
    t = row_tiles[row, y, tx]
    max_abs = wp.max(max_abs, t[0])
    min_near = wp.min(min_near, t[1])
  tiles[row, ty, tx] = wp.vec2(max_abs, min_near)


# ---------------------------------------------------------------------------
# Stage 2: Tile neighborhood dilation (radius = ceil(max_coc / DOF_TILE))
# ---------------------------------------------------------------------------


@wp.kernel
def _dilate_tiles(
  # In:
  tiles_in: wp.array3d[wp.vec2],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  ncam: int,
  rad: int,
  # Out:
  tiles_out: wp.array3d[wp.vec2],
):
  """Stage 2: `(2*rad + 1) x (2*rad + 1)` tile neighborhood dilation for foreground bokeh bleed."""
  uc, ty, tx = wp.tid()
  if ncam > 1:
    unit = uc // ncam
    c_id = uc - unit * ncam
    w = _unit_world(worlds, unit)
    if w < 0 or (world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]):
      return
    row = w * ncam + c_id
  else:
    row = _unit_world(worlds, uc)
    if row < 0 or (world_skip.shape[0] > 0 and world_skip[row % world_skip.shape[0]]):
      return
  th = tiles_in.shape[1]
  tw = tiles_in.shape[2]
  max_abs = float(0.0)
  min_near = float(0.0)
  y0 = wp.max(ty - rad, 0)
  y1 = wp.min(ty + rad + 1, th)
  x0 = wp.max(tx - rad, 0)
  x1 = wp.min(tx + rad + 1, tw)
  for ny in range(y0, y1):
    for nx in range(x0, x1):
      t = tiles_in[row, ny, nx]
      max_abs = wp.max(max_abs, t[0])
      min_near = wp.min(min_near, t[1])
  tiles_out[row, ty, tx] = wp.vec2(max_abs, min_near)


# ---------------------------------------------------------------------------
# Stage 3: CoC-safe bilinear linear-HDR gather (energy-conserving)
# ---------------------------------------------------------------------------


@wp.func(inline=True)
def _bilinear_far_flat(
  # In:
  src: wp.array2d[wp.vec3],
  adr: int,
  coc_map: wp.array3d[float],
  w: int,
  coc_row: int,
  width: int,
  height: int,
  fx: float,
  fy: float,
  c_far: float,
  dist: float,
) -> tuple[wp.vec3, float]:
  """CoC-safe bilinear linear-HDR far-field tap (sharp foreground corners get zero weight)."""
  cx = wp.clamp(fx, 0.0, float(width - 1))
  cy = wp.clamp(fy, 0.0, float(height - 1))
  x0 = int(wp.floor(cx))
  y0 = int(wp.floor(cy))
  x1 = wp.min(x0 + 1, width - 1)
  y1 = wp.min(y0 + 1, height - 1)
  tx = cx - float(x0)
  ty = cy - float(y0)
  w00 = (1.0 - tx) * (1.0 - ty)
  w10 = tx * (1.0 - ty)
  w01 = (1.0 - tx) * ty
  w11 = tx * ty
  rgb = wp.vec3(0.0)
  wsum = float(0.0)
  e00 = wp.min(c_far, wp.max(coc_map[coc_row, y0, x0], 0.0))
  if e00 > 0.25:
    fw = _smooth_cover(e00, dist) * w00
    rgb += src[w, adr + y0 * width + x0] * fw
    wsum += fw
  e10 = wp.min(c_far, wp.max(coc_map[coc_row, y0, x1], 0.0))
  if e10 > 0.25:
    fw = _smooth_cover(e10, dist) * w10
    rgb += src[w, adr + y0 * width + x1] * fw
    wsum += fw
  e01 = wp.min(c_far, wp.max(coc_map[coc_row, y1, x0], 0.0))
  if e01 > 0.25:
    fw = _smooth_cover(e01, dist) * w01
    rgb += src[w, adr + y1 * width + x0] * fw
    wsum += fw
  e11 = wp.min(c_far, wp.max(coc_map[coc_row, y1, x1], 0.0))
  if e11 > 0.25:
    fw = _smooth_cover(e11, dist) * w11
    rgb += src[w, adr + y1 * width + x1] * fw
    wsum += fw
  return rgb, wsum


@wp.func(inline=True)
def _bilinear_near_flat(
  # In:
  src: wp.array2d[wp.vec3],
  adr: int,
  coc_map: wp.array3d[float],
  w: int,
  coc_row: int,
  width: int,
  height: int,
  fx: float,
  fy: float,
  r_near_sq: float,
  dist: float,
) -> tuple[wp.vec3, float]:
  """CoC-safe bilinear linear-HDR near-field tap weighted by near-disc inverse area density."""
  cx = wp.clamp(fx, 0.0, float(width - 1))
  cy = wp.clamp(fy, 0.0, float(height - 1))
  x0 = int(wp.floor(cx))
  y0 = int(wp.floor(cy))
  x1 = wp.min(x0 + 1, width - 1)
  y1 = wp.min(y0 + 1, height - 1)
  tx = cx - float(x0)
  ty = cy - float(y0)
  w00 = (1.0 - tx) * (1.0 - ty)
  w10 = tx * (1.0 - ty)
  w01 = (1.0 - tx) * ty
  w11 = tx * ty
  rgb = wp.vec3(0.0)
  wsum = float(0.0)
  c00 = coc_map[coc_row, y0, x0]
  if c00 < -0.25:
    rs = -c00
    nw = _smooth_cover(rs, dist) * w00 * wp.min(r_near_sq / wp.max(rs * rs, 0.25), 16.0)
    rgb += src[w, adr + y0 * width + x0] * nw
    wsum += nw
  c10 = coc_map[coc_row, y0, x1]
  if c10 < -0.25:
    rs = -c10
    nw = _smooth_cover(rs, dist) * w10 * wp.min(r_near_sq / wp.max(rs * rs, 0.25), 16.0)
    rgb += src[w, adr + y0 * width + x1] * nw
    wsum += nw
  c01 = coc_map[coc_row, y1, x0]
  if c01 < -0.25:
    rs = -c01
    nw = _smooth_cover(rs, dist) * w01 * wp.min(r_near_sq / wp.max(rs * rs, 0.25), 16.0)
    rgb += src[w, adr + y1 * width + x0] * nw
    wsum += nw
  c11 = coc_map[coc_row, y1, x1]
  if c11 < -0.25:
    rs = -c11
    nw = _smooth_cover(rs, dist) * w11 * wp.min(r_near_sq / wp.max(rs * rs, 0.25), 16.0)
    rgb += src[w, adr + y1 * width + x1] * nw
    wsum += nw
  return rgb, wsum


@wp.kernel
def _gather_bokeh_flat(  # noqa: PLR0915 (gather bokeh kernel with batched camera dispatch)
  # In:
  src: wp.array2d[wp.vec3],
  worlds: wp.array1d[int],
  lens: wp.array1d[Lens],
  cam: int,
  adr: int,
  width: int,
  height: int,
  coc_map: wp.array3d[float],
  tiles: wp.array3d[wp.vec2],
  # Out:
  dst: wp.array3d[wp.vec3],
):
  """Stage 3 (flat): energy-conserving linear-HDR gather bokeh into scratch `dst`."""
  uc, y, x = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = adr
  w = _unit_world(worlds, unit)
  if w < 0 or (cam < 0 and (lens[c_id].wants & wp.static(WANT_RGB)) == 0):
    return
  row = w * (-cam) + c_id if cam < 0 else w
  center_rgb = src[w, c_adr + y * width + x]
  tile = tiles[row, y // wp.static(DOF_TILE), x // wp.static(DOF_TILE)]
  r_max = tile[0]
  if r_max < 0.5:
    dst[row, y, x] = center_rgb
    return
  center_coc = coc_map[row, y, x]
  angle0 = _pixel_angle(x, y)
  c0 = wp.cos(angle0)
  s0 = wp.sin(angle0)
  c_far = wp.max(center_coc, 0.0)
  far_col = center_rgb
  if c_far > 0.25:
    far_sum = center_rgb
    far_w = float(1.0)
    dx = c0
    dy = s0
    taps = int(_GATHER_TAPS)
    for k in range(taps):
      dist = wp.sqrt((float(k) + 0.5) * wp.static(_INV_TAPS)) * c_far
      fx = float(x) + dist * dx
      fy = float(y) + dist * dy
      s_rgb, fw = _bilinear_far_flat(src, c_adr, coc_map, w, row, width, height, fx, fy, c_far, dist)
      far_sum += s_rgb
      far_w += fw
      dx, dy = _rotate_golden(dx, dy)
    far_col = far_sum / wp.max(far_w, 1.0e-6)
  r_near = -tile[1]
  if r_near > 0.25:
    r_near_sq = r_near * r_near
    tap_sum = wp.vec3(0.0)
    tap_w = float(0.0)
    dx = c0
    dy = s0
    taps = int(_GATHER_TAPS)
    for k in range(taps):
      dist = wp.sqrt((float(k) + 0.5) * wp.static(_INV_TAPS)) * r_near
      fx = float(x) + dist * dx
      fy = float(y) + dist * dy
      s_rgb, nw = _bilinear_near_flat(src, c_adr, coc_map, w, row, width, height, fx, fy, r_near_sq, dist)
      tap_sum += s_rgb
      tap_w += nw
      dx, dy = _rotate_golden(dx, dy)
    center_t = wp.clamp((-center_coc - 0.25) * 4.0, 0.0, 1.0)
    center_t = center_t * center_t * (3.0 - 2.0 * center_t)
    near_sum = tap_sum
    near_w = tap_w
    if center_t > 0.0:
      rs0 = -center_coc
      area0 = wp.min(r_near_sq / wp.max(rs0 * rs0, 0.25), 16.0) * center_t
      near_sum += center_rgb * area0
      near_w += area0
    if near_w > 1.0e-6:
      near_col = near_sum / near_w
      tap_alpha = wp.clamp(tap_w * wp.static(_INV_TAPS), 0.0, 1.0)
      alpha = tap_alpha + (1.0 - tap_alpha) * center_t
      dst[row, y, x] = wp.lerp(far_col, near_col, alpha)
      return
  dst[row, y, x] = far_col


@wp.kernel
def _copy_back_flat(
  # In:
  src: wp.array3d[wp.vec3],
  worlds: wp.array1d[int],
  world_skip: wp.array1d[bool],
  lens: wp.array1d[Lens],
  use_lens: int,
  cam: int,
  adr: int,
  width: int,
  # Out:
  dst: wp.array2d[wp.vec3],
):
  """Copies 3D DoF scratch back into flat `(nworld, total_pix)` linear HDR buffer."""
  uc, y, x = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
  else:
    unit = uc
    c_id = cam
    c_adr = adr
  w = _unit_world(worlds, unit)
  if w < 0 or (world_skip.shape[0] > 0 and world_skip[w % world_skip.shape[0]]):
    return
  if (cam < 0 or use_lens != 0) and (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  row = w * (-cam) + c_id if cam < 0 else w
  dst[w, c_adr + y * width + x] = src[row, y, x]


FLAT_KERNELS: Final[tuple[wp.Kernel, ...]] = (
  _coc_pixel_flat,
  _tile_reduce_x,
  _tile_reduce_y,
  _dilate_tiles,
  _gather_bokeh_flat,
  _copy_back_flat,
)


@final
class TiledDoF:
  """Pre-allocated tiled linear-HDR gather Bokeh state for one camera."""

  def __init__(self, device: wp.Device, nworld: int, width: int, height: int) -> None:
    """Allocates CoC, tile and gather scratch buffers for `(nworld, height, width)` on `device`."""
    self.device = device
    self.nworld = nworld
    self.width = width
    self.height = height
    self.tiles_x = max((width + DOF_TILE - 1) // DOF_TILE, 1)
    self.tiles_y = max((height + DOF_TILE - 1) // DOF_TILE, 1)
    self._coc: wp.array[float, [int, int, int]] = wp.zeros((nworld, height, width), dtype=float, device=device)
    self._row_tiles: wp.array[wp.vec2, [int, int, int]] = wp.zeros(
      (nworld, height, self.tiles_x), dtype=wp.vec2, device=device
    )
    self._tiles: wp.array[wp.vec2, [int, int, int]] = wp.zeros(
      (nworld, self.tiles_y, self.tiles_x), dtype=wp.vec2, device=device
    )
    self._dilated: wp.array[wp.vec2, [int, int, int]] = wp.zeros(
      (nworld, self.tiles_y, self.tiles_x), dtype=wp.vec2, device=device
    )
    self._scratch: wp.array[wp.vec3, [int, int, int]] = wp.zeros((nworld, height, width), dtype=wp.vec3, device=device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=device)
    self._no_skip: wp.array[bool, [int]] = wp.zeros(1, dtype=bool, device=device)
    self._scalar_fovy: wp.array[float, [int, int]] = wp.zeros((1, 1), dtype=float, device=device)
    self._no_lens: wp.array[Lens, [int]] = wp.zeros(1, dtype=Lens, device=device)
    self._no_intrinsics: wp.array[wp.vec4, [int, int]] = wp.zeros((1, 1), dtype=wp.vec4, device=device)

  def _reduce_and_dilate(
    self,
    max_coc: float,
    worlds: wp.array[int, [int]],
    world_skip: wp.array[bool, [int]],
    nunit: int,
    *,
    ncam: int = 1,
  ) -> None:
    """Reduces per-pixel `_coc` into 16x16 `_tiles` and dilates across `ceil(max_coc/16)` tiles."""
    rad = max(1, math.ceil(float(max_coc) / float(DOF_TILE)))
    n_rows = nunit * ncam
    row_dim = (n_rows, self.height, self.tiles_x)
    tile_dim = (n_rows, self.tiles_y, self.tiles_x)
    wp.launch(
      _tile_reduce_x, dim=row_dim, inputs=[self._coc, worlds, world_skip, ncam], outputs=[self._row_tiles], device=self.device
    )
    wp.launch(
      _tile_reduce_y,
      dim=tile_dim,
      inputs=[self._row_tiles, worlds, world_skip, ncam],
      outputs=[self._tiles],
      device=self.device,
    )
    wp.launch(
      _dilate_tiles,
      dim=tile_dim,
      inputs=[self._tiles, worlds, world_skip, ncam, rad],
      outputs=[self._dilated],
      device=self.device,
    )

  def apply(
    self,
    hdr: wp.array[wp.vec3, [int, int, int]],
    depth: wp.array[float, [int, int, int]],
    *,
    aperture: float,
    focus_dist: float,
    fovy_deg: float = 45.0,
    max_coc: float = 12.0,
  ) -> wp.array[wp.vec3, [int, int, int]]:
    """Applies tiled linear-HDR DoF in place on `(nworld, H, W)` `hdr` via `apply_flat`."""
    if aperture <= 0.0 or max_coc <= 0.0:
      return hdr
    self._scalar_fovy.fill_(float(fovy_deg))
    flat_shape = (self.nworld, self.height * self.width)
    self.apply_flat(
      hdr.reshape(flat_shape),
      depth.reshape(flat_shape),
      self._scalar_fovy,
      cam=0,
      adr=0,
      aperture=aperture,
      focus_dist=focus_dist,
      max_coc=max_coc,
    )
    return hdr

  def apply_flat(
    self,
    hdr: wp.array[wp.vec3, [int, int]],
    depth: wp.array[float, [int, int]],
    fovy_deg: wp.array[float, [int, int]],
    cam: int,
    adr: int,
    *,
    aperture: float,
    focus_dist: float,
    max_coc: float = 12.0,
    lens: wp.array[Lens, [int]] | None = None,
    intrinsics: wp.array[wp.vec4, [int, int]] | None = None,
    worlds: wp.array[int, [int]] | None = None,
    world_skip: wp.array[bool, [int]] | None = None,
    nunit: int | None = None,
    miss_far: bool = False,
  ) -> None:
    """Applies tiled linear-HDR DoF in place on camera `cam`'s slice at `adr`."""
    if aperture <= 0.0 or max_coc <= 0.0:
      return
    w_arr = self._no_worlds if worlds is None else worlds
    skip_arr = self._no_skip if world_skip is None else world_skip
    ncam_b = -cam if cam < 0 else 1
    n_u = (w_arr.shape[0] or (self.nworld // ncam_b)) if nunit is None else nunit
    use_lens = 1 if (lens is not None and intrinsics is not None) else 0
    lens_arr = self._no_lens if lens is None else lens
    intr_arr = self._no_intrinsics if intrinsics is None else intrinsics
    pix_dim = (n_u * ncam_b, self.height, self.width)
    wp.launch(
      _coc_pixel_flat,
      dim=pix_dim,
      inputs=[
        depth,
        w_arr,
        skip_arr,
        adr,
        self.width,
        self.height,
        float(aperture),
        float(focus_dist),
        fovy_deg,
        lens_arr,
        intr_arr,
        use_lens,
        cam,
        float(max_coc),
        int(miss_far),
      ],
      outputs=[self._coc],
      device=self.device,
    )
    self._reduce_and_dilate(max_coc, w_arr, skip_arr, n_u, ncam=ncam_b)
    wp.launch(
      _gather_bokeh_flat,
      dim=pix_dim,
      inputs=[hdr, w_arr, lens_arr, cam, adr, self.width, self.height, self._coc, self._dilated],
      outputs=[self._scratch],
      device=self.device,
    )
    wp.launch(
      _copy_back_flat,
      dim=pix_dim,
      inputs=[self._scratch, w_arr, skip_arr, lens_arr, use_lens, cam, adr, self.width],
      outputs=[hdr],
      device=self.device,
    )
