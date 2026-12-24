"""Which camera pixel each GPU thread renders, and the ray a camera's projection casts through
it, plus the inverse projection of a point back to the image.

`setup_pixel` maps a thread to (camera, pixel) (one camera search: `locate_ray`); `camera_ray`
is the primary ray through a sub-pixel cell: pinhole / orthographic / intrinsics (MuJoCo Warp's
`compute_ray`, `projection.py`), optionally through OpenCV's lens distortion (`undistort`), or a
Kannala-Brandt fisheye (`fisheye_frame_ray`); `project` is its inverse. Each camera's constants
(projection, sensor, clip planes, exposure, buffer address, the outputs it writes) are one
`Lens`; its lens coefficients are per world (`Cameras.camera_distortion`). The kernels' primary
rays (camera projection or ray bundle) are built by `primary.make_camera_rays`.

Fisheye cameras (`ProjectionType.FISHEYE`, OpenCV's `cv::fisheye` model): a ray at angle theta
from the optical axis lands at distorted angle theta_d = theta (1 + k1 theta^2 + k2 theta^4 +
k3 theta^6 + k4 theta^8) from the principal point, on the image plane of the intrinsics (or, with
fovy, the equidistant image whose height spans fovy degrees of theta_d); k = 0 is the f-theta
lens. Rays beyond 90 degrees (fields wider than 180) are exact; image points past the model's
fold (theta_d no longer increasing) or beyond theta = 180 degrees have no ray and render as misses.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import MAXVAL as MJ_MAXVAL
from raywarp._base.types import ProjectionType, RenderOrder
from raywarp.core.kernels.abi.structs import (
  WANT_DEPTH,
  WANT_RGB,
  WANT_SEG,
  CameraFields,
  Lens,
  OutputCore,
  lens_coefficients,
)
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.trace.rays.projection import camera_window, compute_ray

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Heights of the pixel bands of RenderOrder.TILED (`Cameras.order`, `tile_rows`): 4 x 8 warps
# keep shaded rays coherent; 8 x 4 warps fill 32-byte sectors of 4-byte outputs, faster where the
# stores dominate (unshaded, unlit).
TILE_ROWS: Final = 8
STORE_TILE_ROWS: Final = 4
# Worlds sharing a warp in RenderOrder.MIXED (with 32 / MIXED_WORLDS pixels of a row each) and in
# RenderOrder.WORLD (one pixel each).
MIXED_WORLDS: Final = 4
WORLD_WORLDS: Final = 32
# Floor of -z of camera-frame ray directions when converting the planar far plane to a distance.
_MIN_FORWARD: Final = 1.0e-6
# Fixed-point iterations of `undistort` (OpenCV's undistortPoints default is 5; 10 converge to
# float precision for the usual |k1| < 0.5 lenses).
UNDISTORT_ITERATIONS: Final = 10
# Floor of the depth -z of a camera-frame point projected by `project` (a point at the eye).
_MIN_DEPTH: Final = 1.0e-12
# Newton iterations of `fisheye_theta` (OpenCV's fisheye::undistortPoints default criteria: 10;
# quadratic convergence reaches float precision in 3-5 for calibrated lenses).
FISHEYE_ITERATIONS: Final = 10
# Largest |theta_d(theta) - theta_d| [rad] of a converged `fisheye_theta` (float32 precision on
# angles up to pi, with margin).
_FISHEYE_RESIDUAL: Final = 1.0e-5
# Points at which `fisheye_increasing` checks the model's slope on [0, theta].
_FISHEYE_SLOPE_SAMPLES: Final = 8
# Roberts R2 low-discrepancy constants (1 / g, 1 / g^2 where g = 1.324717957244746 is the plastic
# constant) for deterministic stratified sub-pixel jitter when `aa.spp > 1`.
_R2_X: Final = 0.7548776662466927
_R2_Y: Final = 0.5698402909980532
# Kensler 2013 CMJ uint32 hash constants (module-level `wp.constant` avoids int32 literal warnings).
_CMJ_P0: Final = wp.constant(wp.uint32(0xE170893D))
_CMJ_P1: Final = wp.constant(wp.uint32(0x0929EB3F))
_CMJ_P2: Final = wp.constant(wp.uint32(0x6935FA69))
_CMJ_P3: Final = wp.constant(wp.uint32(0x74DCB303))
_CMJ_P4: Final = wp.constant(wp.uint32(0x9E501CC3))
_CMJ_P5: Final = wp.constant(wp.uint32(0xC860A3DF))
_CMJ_R0: Final = wp.constant(wp.uint32(0xB36534E5))
_CMJ_R1: Final = wp.constant(wp.uint32(0x93FC4795))
_CMJ_R2: Final = wp.constant(wp.uint32(0xDF6E307F))
_CMJ_S0: Final = wp.constant(wp.uint32(1597334677))
_CMJ_S1: Final = wp.constant(wp.uint32(3812015801))
_CMJ_S2: Final = wp.constant(wp.uint32(0x9E3779B9))
_CMJ_S3: Final = wp.constant(wp.uint32(0x85EBCA6B))
_CMJ_S4: Final = wp.constant(wp.uint32(0xC2B2AE35))
_CMJ_M0: Final = wp.constant(wp.uint32(0x51633E2D))
_CMJ_M1: Final = wp.constant(wp.uint32(0xA511E9B3))
_CMJ_M2: Final = wp.constant(wp.uint32(0x63D83595))
_CMJ_M3: Final = wp.constant(wp.uint32(0xA399D265))
_CMJ_M4: Final = wp.constant(wp.uint32(0x711AD6A5))
# The largest float32 below 0.5 and below 1: the far edges of the half-open aperture quadrants of
# `_keyed_lens_sample_uv`.
_BELOW_HALF: Final = 0.5 - 2.0**-25
_BELOW_ONE: Final = 1.0 - 2.0**-24


@wp.func
def concentric_disk(
  # In:
  u: wp.float32,
  v: wp.float32,
) -> wp.vec2:
  """Shirley-Chiu concentric mapping from `[0, 1)^2` to the unit disk `x^2 + y^2 <= 1`."""
  sx = 2.0 * u - 1.0
  sy = 2.0 * v - 1.0
  if sx == 0.0 and sy == 0.0:
    return wp.vec2(0.0, 0.0)
  r = float(0.0)
  theta = float(0.0)
  if wp.abs(sx) > wp.abs(sy):
    r = sx
    theta = wp.static(0.25 * wp.pi) * (sy / sx)
  else:
    r = sy
    theta = wp.static(0.5 * wp.pi) - wp.static(0.25 * wp.pi) * (sx / sy)
  return wp.vec2(r * wp.cos(theta), r * wp.sin(theta))


@wp.func
def regular_polygon(
  # In:
  corners: wp.float32,
  rotation: wp.float32,
  u: wp.float32,
  v: wp.float32,
) -> wp.vec2:
  """Area-uniform mapping from `[0, 1)^2` to the regular polygon of `corners` corners inscribed in
  the unit circle, turned counterclockwise by `rotation` [rad] (0: its first side faces +x).

  `u * corners` picks the triangle between the centre and one side, its fraction and `v` a uniform
  point of the triangle (Turk 1990's square-root warp).
  """
  s = u * corners
  side = wp.floor(s)
  t = wp.sqrt(s - side)
  a = 1.0 - t
  b = v * t
  half = wp.pi / corners
  p = wp.vec2((a + b) * wp.cos(half), (a - b) * wp.sin(half))
  angle = rotation + side * 2.0 * half
  c = wp.cos(angle)
  sn = wp.sin(angle)
  return wp.vec2(c * p[0] - sn * p[1], sn * p[0] + c * p[1])


@wp.func
def aperture_point(
  # In:
  lens: Lens,
  u: wp.float32,
  v: wp.float32,
) -> wp.vec2:
  """The point of `lens`'s unit aperture at `(u, v)` in `[0, 1)^2`: the disk (`concentric_disk`) or
  the regular polygon of `lens.dof_blades` blades turned by `lens.dof_blade_rotation`
  (`regular_polygon`), its x divided by `lens.dof_aperture_ratio` (anamorphic bokeh).

  A ratio of exactly 0 is a `Lens` built without one (its fields start at zero): it stands for 1,
  a round aperture. The camera rig always writes a positive ratio.
  """
  p = wp.vec2(0.0)
  if lens.dof_blades == 0:
    p = concentric_disk(u, v)
  else:
    p = regular_polygon(wp.float32(lens.dof_blades), lens.dof_blade_rotation, u, v)
  ratio = wp.where(lens.dof_aperture_ratio == 0.0, 1.0, lens.dof_aperture_ratio)
  return wp.vec2(p[0] / ratio, p[1])


@wp.func(inline=True)
def _cmj_permute(
  # In:
  i: wp.uint32,
  l: wp.uint32,
  p: wp.uint32,
) -> wp.uint32:
  """Kensler 2013 cycle-walking bijective permutation of `i` in `[0, l)`."""
  w = l - wp.uint32(1)
  w = w | (w >> wp.uint32(1))
  w = w | (w >> wp.uint32(2))
  w = w | (w >> wp.uint32(4))
  w = w | (w >> wp.uint32(8))
  w = w | (w >> wp.uint32(16))
  done = bool(False)
  while not done:
    i = i ^ p
    i = i * _CMJ_P0
    i = i ^ (p >> wp.uint32(16))
    i = i ^ ((i & w) >> wp.uint32(4))
    i = i ^ (p >> wp.uint32(8))
    i = i * _CMJ_P1
    i = i ^ (p >> wp.uint32(23))
    i = i ^ ((i & w) >> wp.uint32(1))
    i = i * (wp.uint32(1) | (p >> wp.uint32(27)))
    i = i * _CMJ_P2
    i = i ^ ((i & w) >> wp.uint32(11))
    i = i * _CMJ_P3
    i = i ^ ((i & w) >> wp.uint32(2))
    i = i * _CMJ_P4
    i = i ^ ((i & w) >> wp.uint32(2))
    i = i * _CMJ_P5
    i = i & w
    i = i ^ (i >> wp.uint32(5))
    done = i < l
  return (i + p) % l


@wp.func(inline=True)
def _cmj_randfloat(
  # In:
  i: wp.uint32,
  p: wp.uint32,
) -> wp.float32:
  """Kensler 2013 hash-to-float in `[0, 1)`."""
  i = i ^ p
  i = i ^ (i >> wp.uint32(17))
  i = i ^ (i >> wp.uint32(10))
  i = i * _CMJ_R0
  i = i ^ (i >> wp.uint32(12))
  i = i ^ (i >> wp.uint32(21))
  i = i * _CMJ_R1
  i = i ^ _CMJ_R2
  i = i ^ (i >> wp.uint32(17))
  i = i * (wp.uint32(1) | (p >> wp.uint32(18)))
  return wp.float32(i) * wp.static(1.0 / 4294967808.0)


@wp.func
def _lens_sample_uv(
  # In:
  px: wp.int32,
  py: wp.int32,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  temporal_key: wp.uint32,
) -> wp.vec2:
  """Kensler 2013 permuted stratified 2D Correlated Multi-Jittered (CMJ) lens sample in `[0, 1)^2`,
  decorrelated from `_sample_offset`'s pixel jitter (and decorrelated across TAA frames when
  `temporal_key != 0`)."""
  seed = wp.uint32(px) * _CMJ_S0 ^ (wp.uint32(py) * _CMJ_S1) ^ _CMJ_S2 ^ temporal_key
  seed = (seed ^ (seed >> wp.uint32(16))) * _CMJ_S3
  seed = (seed ^ (seed >> wp.uint32(13))) * _CMJ_S4
  seed = seed ^ (seed >> wp.uint32(16))
  if subdiv <= 1:
    return wp.vec2(
      _cmj_randfloat(wp.uint32(0), seed * _CMJ_M3),
      _cmj_randfloat(wp.uint32(0), seed * _CMJ_M4),
    )
  m = wp.uint32(subdiv)
  n = m
  total = m * n
  idx = wp.uint32(sy * subdiv + sx)
  s = _cmj_permute(idx, total, seed * _CMJ_M0)
  col = s % m
  row = s // m
  sx_c = _cmj_permute(col, m, seed * _CMJ_M1)
  sy_c = _cmj_permute(row, n, seed * _CMJ_M2)
  jx = _cmj_randfloat(s, seed * _CMJ_M3)
  jy = _cmj_randfloat(s, seed * _CMJ_M4)
  inv_m = 1.0 / wp.float32(subdiv)
  u = (wp.float32(col) + (wp.float32(sy_c) + jx) * inv_m) * inv_m
  v = (wp.float32(row) + (wp.float32(sx_c) + jy) * inv_m) * inv_m
  return wp.vec2(u, v)


@wp.func
def _keyed_lens_sample_uv(
  # In:
  px: wp.int32,
  py: wp.int32,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  temporal_key: wp.uint32,
  lens_key: wp.uint32,
) -> wp.vec2:
  """The lens sample in `[0, 1)^2` of aperture key `lens_key` (`Pixel.lens_key`).

  Key 0 is `_lens_sample_uv`'s sample. Key n + 1 takes group g = n >> 2, decorrelated from the
  other groups like another TAA frame, and draws `_lens_sample_uv`'s sample of g into quadrant
  j = (n & 3) xor p of the unit square, where p is a fixed permutation of the pixel and g. The four
  keys of one group therefore take one sample in each quadrant of every pixel. Each quadrant is
  half-open, so a sample never lands on the far edge of the square.
  """
  if lens_key == wp.uint32(0):
    return _lens_sample_uv(px, py, subdiv, sx, sy, temporal_key)
  n = lens_key - wp.uint32(1)
  g = n >> wp.uint32(2)
  uv = _lens_sample_uv(px, py, subdiv, sx, sy, temporal_key ^ (g * _CMJ_S3))
  p = ((wp.uint32(px) * _CMJ_S0) ^ (wp.uint32(py) * _CMJ_S1) ^ g) & wp.uint32(3)
  j = (n & wp.uint32(3)) ^ p
  cx = wp.float32(j & wp.uint32(1))
  cy = wp.float32(j >> wp.uint32(1))
  u = wp.min((uv[0] + cx) * 0.5, wp.where(cx > 0.0, wp.static(_BELOW_ONE), wp.static(_BELOW_HALF)))
  v = wp.min((uv[1] + cy) * 0.5, wp.where(cy > 0.0, wp.static(_BELOW_ONE), wp.static(_BELOW_HALF)))
  return wp.vec2(u, v)


@wp.func
def _sample_offset(
  # In:
  px: wp.int32,
  py: wp.int32,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
) -> tuple[wp.float32, wp.float32]:
  """Sub-pixel offset in [0, 1)^2 inside cell (sx, sy): exact cell centre (0.5, 0.5) when
  `subdiv <= 1`, else a deterministic R2 low-discrepancy sample with a per-pixel Cranley-Patterson
  rotation so `aa.spp > 1` breaks regular-grid Moire while staying stratified per cell."""
  if subdiv <= 1:
    return wp.float32(0.5), wp.float32(0.5)
  h = wp.uint32(px) * wp.uint32(374761393) + wp.uint32(py) * wp.uint32(668265263)
  h = (h ^ (h >> wp.uint32(13))) * wp.uint32(1274126177)
  h = h ^ (h >> wp.uint32(16))
  ox = wp.float32(h & wp.uint32(0xFFFF)) * wp.static(1.0 / 65536.0)
  oy = wp.float32(h >> wp.uint32(16)) * wp.static(1.0 / 65536.0)
  s = wp.float32(sy * subdiv + sx + 1)
  jx = ox + s * wp.static(_R2_X)
  jy = oy + s * wp.static(_R2_Y)
  return jx - wp.floor(jx), jy - wp.floor(jy)


@wp.func
def order_worlds(
  # In:
  order: wp.int32,
) -> wp.int32:
  """Worlds interleaved in a warp by RenderOrder `order` (1: one world per warp)."""
  if order == wp.static(int(RenderOrder.WORLD)):
    return wp.static(WORLD_WORLDS)
  if order == wp.static(int(RenderOrder.MIXED)):
    return wp.static(MIXED_WORLDS)
  return 1


@wp.func
def order_rows(
  # In:
  order: wp.vec2i,
) -> wp.int32:
  """Height of the pixel bands of the frame's order (`Cameras.order`: RenderOrder, TILED's band
  height); 1: row-major pixels."""
  if order[0] == wp.static(int(RenderOrder.TILED)):
    return order[1]
  return 1


def tile_rows(*, store_bound: bool) -> int:
  """TILED's band height: `STORE_TILE_ROWS` for builds whose output stores dominate (no shading or
  unlit shading: measured 6 % faster on a large interior, unlit, at 1024²), else `TILE_ROWS` (1-2 %
  faster shaded)."""
  return STORE_TILE_ROWS if store_bound else TILE_ROWS


@wp.func
def thread_ids(
  # In:
  order: wp.int32,
  nworld: wp.int32,
  nray: wp.int32,
  i: wp.int32,
  j: wp.int32,
) -> tuple[wp.int32, wp.int32]:
  """(worldid, rayid) of thread (i, j) = wp.tid() of an (nworld, nray) launch (flat thread
  i * nray + j), the bijection of RenderOrder `order`.

  Worlds are taken in groups of `order_worlds` (the last one smaller); inside a group consecutive
  threads take the group's worlds for one ray, then the next ray. One world per group is the
  identity.
  """
  group = order_worlds(order)
  if group == 1:
    return i, j
  first = (i // group) * group
  size = wp.min(group, nworld - first)
  # The thread's index within its group's threads (int64 avoids overflow when group * nray >= 2^31).
  r = wp.int64(i - first) * wp.int64(nray) + wp.int64(j)
  size64 = wp.int64(size)
  ray64 = r // size64
  return first + int(r - ray64 * size64), int(ray64)


@wp.func
@device_generic
def launch_ids[C: CameraFields](
  # Model:
  cams: C,
  # In:
  nworld: wp.int32,
  i: wp.int32,
  j: wp.int32,
) -> tuple[wp.int32, wp.int32]:
  """(worldid, rayid) of thread (i, j) of an (nworld units, cams.nray) render launch in the
  frame's order (`Cameras.order`); worldid -1: a hole of the active list (nothing to render)."""
  unit, ray = thread_ids(cams.order[0][0], nworld, cams.nray, i, j)
  return launch_world(cams, unit), ray


@wp.func
@device_generic
def launch_world[C: CameraFields](
  # Model:
  cams: C,
  # In:
  unit: wp.int32,
) -> wp.int32:
  """The world of render-launch unit `unit`: the unit itself without an active list
  (`Cameras.worlds` empty), else the list's entry (-1: a hole)."""
  if cams.worlds.shape[0] == 0:
    return unit
  return cams.worlds[unit]


@wp.func
def thread_pixel(
  # In:
  rows: wp.int32,
  index: wp.int32,
  width: wp.int32,
  height: wp.int32,
) -> wp.vec2i:
  """Thread index within a camera image -> (px, py): bands of `rows` rows (`order_rows`) traversed
  column by column (rows 1: row-major)."""
  if rows > 1:
    band = index // (width * rows)
    n = wp.min(rows, height - band * rows)
    i = index - band * width * rows
    return wp.vec2i(i // n, band * rows + i % n)
  return wp.vec2i(index % width, index // width)


@wp.struct
class Pixel:
  """A camera pixel rendered by one thread.

  Attributes:
    camid: rendering camera (index into the context's active cameras), -1 if nothing to do.
    pixelid: row-major pixel index within the camera image.
    px: pixel column.
    py: pixel row.
    width: image width.
    height: image height.
    want_rgb: whether the camera renders RGB.
    want_depth: whether the camera renders depth.
    want_seg: whether the camera renders segmentation.
    lens: the camera's constants (projection, sensor, clip planes, exposure, buffer address,
      outputs).
    fovy: vertical field of view.
    intrinsics: camera intrinsics.
    distortion: the world's lens coefficients of the camera (`lens_coefficients`).
    rot: camera frame in world.
    pos: camera position in world.
    jitter: per-pixel sub-pixel offset in [-0.5, 0.5] pixels for TAA (zero otherwise).
    lens_key: the aperture key of the pixel's thin-lens samples (`thin_lens_ray`): 0 for one
      fixed sample per pixel and sub-pixel cell, else the render's seed (`Renderer.render`), so
      four consecutive nonzero seeds 4g + 1 .. 4g + 4 sample the four quadrants of the aperture.
  """

  camid: wp.int32
  worldid: wp.int32
  pixelid: wp.int32
  px: wp.int32
  py: wp.int32
  width: wp.int32
  height: wp.int32
  want_rgb: bool
  want_depth: bool
  want_seg: bool
  lens: Lens
  fovy: wp.float32
  intrinsics: wp.vec4
  distortion: lens_coefficients
  rot: wp.mat33
  pos: wp.vec3
  jitter: wp.vec2
  lens_key: wp.uint32


@wp.func(inline=True)
def radial_focus(projection: wp.int32) -> bool:
  """Wide-angle lenses focus along each ray, not on a common axial plane."""
  return (
    projection == wp.static(int(ProjectionType.FISHEYE))
    or projection == wp.static(int(ProjectionType.FTHETA))
    or projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
  )


@wp.func
def thin_lens_offset(
  # In:
  pix: Pixel,
  ray_dir_cam: wp.vec3,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
) -> tuple[wp.vec3, wp.vec3]:
  """Camera-space aperture offset for the actual primary sample, reused by its differential rays.

  The two terms preserve the addition order to a wide-angle ray's base origin. Its aperture
  basis is fixed by the primary direction, not the neighbour's. Planar projections use one term.
  """
  temporal_key = wp.uint32(0)
  if pix.jitter[0] != 0.0 or pix.jitter[1] != 0.0:
    jx_q = wp.uint32(wp.int32(wp.round((pix.jitter[0] + 0.5) * 4096.0)))
    jy_q = wp.uint32(wp.int32(wp.round((pix.jitter[1] + 0.5) * 4096.0)))
    temporal_key = (jx_q * _CMJ_S0) ^ (jy_q * _CMJ_S1)
  uv = _keyed_lens_sample_uv(pix.px, pix.py, subdiv, sx, sy, temporal_key, pix.lens_key)
  disk = aperture_point(pix.lens, uv[0], uv[1]) * pix.lens.aperture_radius
  if radial_focus(pix.lens.projection):
    up = wp.vec3(0.0, 0.0, 1.0)
    if wp.abs(ray_dir_cam[2]) >= 0.999:
      up = wp.vec3(1.0, 0.0, 0.0)
    tx = wp.normalize(wp.cross(up, ray_dir_cam))
    ty = wp.cross(ray_dir_cam, tx)
    return tx * disk[0], ty * disk[1]
  return wp.vec3(disk[0], disk[1], 0.0), wp.vec3(0.0)


@wp.func
def focus_at_aperture(
  pix: Pixel, ray_dir_cam: wp.vec3, ray_offset_cam: wp.vec3, aperture_u: wp.vec3, aperture_v: wp.vec3
) -> tuple[wp.vec3, wp.vec3]:
  """Aim one unperturbed ray through the supplied aperture towards its own focal point."""
  focus_z = wp.max(pix.lens.focus_distance, 1.0e-4)
  if radial_focus(pix.lens.projection):
    p_focus = ray_offset_cam + ray_dir_cam * focus_z
    new_offset = ray_offset_cam + aperture_u + aperture_v
    return wp.normalize(p_focus - new_offset), new_offset
  t_focus = focus_z / wp.max(-ray_dir_cam[2], wp.static(_MIN_FORWARD))
  p_focus = ray_offset_cam + ray_dir_cam * t_focus
  new_offset = ray_offset_cam + aperture_u
  return wp.normalize(p_focus - new_offset), new_offset


@wp.func
def thin_lens_ray(
  pix: Pixel,
  ray_dir_cam: wp.vec3,
  ray_offset_cam: wp.vec3,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
) -> tuple[wp.vec3, wp.vec3]:
  """Perturb a camera-frame ray through a keyed aperture; a closed aperture leaves it unchanged."""
  if pix.lens.aperture_radius <= 0.0:
    return ray_dir_cam, ray_offset_cam
  aperture_u, aperture_v = thin_lens_offset(pix, ray_dir_cam, subdiv, sx, sy)
  return focus_at_aperture(pix, ray_dir_cam, ray_offset_cam, aperture_u, aperture_v)


@wp.func
def scanline_time(
  # In:
  py: wp.int32,
  height: wp.int32,
  rolling_shutter: wp.float32,
) -> wp.float32:
  """Normalized shutter readout timestamp in `[1 - rolling_shutter, 1]` for scanline `py`.

  The last scanline (`py = height - 1`) reads out at `t = 1` (current frame pose), while top
  scanlines read out earlier (`t -> 1 - rolling_shutter`), interpolated back toward the previous
  frame's camera pose.
  """
  frac = (wp.float32(py) + 0.5) / wp.float32(wp.max(height, 1))
  return wp.clamp(1.0 - rolling_shutter * (1.0 - frac), 0.0, 1.0)


@wp.func(inline=True)
def _quat_from_mat33(
  # In:
  m: wp.mat33,
) -> wp.quat:
  """Constant-index Shepperd `mat33 -> quat` matching `wp.quat_from_matrix` without dynamic
  `m[max_diag, max_diag]` indexing (eliminates 72 B `.local` spills in OptiX raygens and
  Wavefront finalize/motion kernels)."""
  m00 = m[0, 0]
  m11 = m[1, 1]
  m22 = m[2, 2]
  tr = m00 + m11 + m22
  if tr >= 0.0:
    h = wp.sqrt(tr + 1.0)
    w = 0.5 * h
    inv = 0.5 / h
    x = (m[2, 1] - m[1, 2]) * inv
    y = (m[0, 2] - m[2, 0]) * inv
    z = (m[1, 0] - m[0, 1]) * inv
  elif m00 >= m11 and m00 >= m22:
    h = wp.sqrt((m00 - (m11 + m22)) + 1.0)
    x = 0.5 * h
    inv = 0.5 / h
    y = (m[0, 1] + m[1, 0]) * inv
    z = (m[2, 0] + m[0, 2]) * inv
    w = (m[2, 1] - m[1, 2]) * inv
  elif m11 >= m22:
    h = wp.sqrt((m11 - (m22 + m00)) + 1.0)
    y = 0.5 * h
    inv = 0.5 / h
    z = (m[1, 2] + m[2, 1]) * inv
    x = (m[0, 1] + m[1, 0]) * inv
    w = (m[0, 2] - m[2, 0]) * inv
  else:
    h = wp.sqrt((m22 - (m00 + m11)) + 1.0)
    z = 0.5 * h
    inv = 0.5 / h
    x = (m[2, 0] + m[0, 2]) * inv
    y = (m[1, 2] + m[2, 1]) * inv
    w = (m[1, 0] - m[0, 1]) * inv
  return wp.normalize(wp.quat(x, y, z, w))


@wp.func
def slerp_camera_pose(
  # In:
  prev_pos: wp.vec3,
  prev_rot: wp.mat33,
  curr_pos: wp.vec3,
  curr_rot: wp.mat33,
  t: wp.float32,
) -> tuple[wp.vec3, wp.mat33]:
  """Interpolates camera pose `(pos, rot)` at `t in [0, 1]` via linear position blend and
  shortest-arc quaternion SLERP (`prev` at `t=0`, `curr` at `t=1`)."""
  pos = prev_pos + (curr_pos - prev_pos) * t
  q0 = _quat_from_mat33(prev_rot)
  q1 = _quat_from_mat33(curr_rot)
  if wp.dot(q0, q1) < 0.0:
    q1 = -q1
  q = wp.quat_slerp(q0, q1, t)
  q_len = wp.length(q)
  if q_len > 1.0e-8:
    q = q * (1.0 / q_len)
  return pos, wp.quat_to_matrix(q)


@wp.func
def rolling_shutter_pixel(
  # In:
  pix: Pixel,
  prev_pos: wp.vec3,
  prev_rot: wp.mat33,
  has_prev: bool,
) -> Pixel:
  """Returns `pix` with its camera pose `(pos, rot)` SLERP-interpolated for scanline `pix.py`
  when ray-traced rolling shutter (`pix.lens.rolling_shutter > 0`) and a previous frame pose
  are available; unchanged otherwise."""
  if not has_prev or pix.lens.rolling_shutter <= 0.0:
    return pix
  t = scanline_time(pix.py, pix.height, pix.lens.rolling_shutter)
  out = pix
  pos, rot = slerp_camera_pose(prev_pos, prev_rot, pix.pos, pix.rot, t)
  out.pos = pos
  out.rot = rot
  return out


@wp.func
def buffer_index(
  # In:
  pix: Pixel,
) -> wp.int32:
  """The pixel's flat index in the output buffers (its camera's `Lens.adr` + `pixelid`)."""
  return pix.lens.adr + pix.pixelid


@wp.func
@device_generic
def setup_pixel[C: CameraFields, O: OutputCore](
  # Model:
  cams: C,
  out: O,
  # In:
  any_rgb: bool,
  worldid: wp.int32,
  rayid: wp.int32,
) -> Pixel:
  """The pixel of global ray `rayid` (active cameras' images concatenated) and its camera.

  `camid` -1: nothing to do (past the last camera, or a camera rendering none of rgb / depth /
  seg). The render launch maps its threads to rendered worlds only (`launch_ids`).
  """
  pix = Pixel()
  pix.camid = -1
  loc = locate_ray(cams, order_rows(cams.order[0]), rayid)
  if loc[0] == -1:
    return pix
  pix = pixel_at(cams, out, any_rgb, worldid, loc[0], loc[1], loc[2])
  if not pix.want_rgb and not pix.want_depth and not pix.want_seg:
    pix.camid = -1
  return pix


@wp.func
@device_generic
def pixel_at[C: CameraFields, O: OutputCore](
  # Model:
  cams: C,
  out: O,
  # In:
  any_rgb: bool,
  worldid: wp.int32,
  camid: wp.int32,
  px: wp.int32,
  py: wp.int32,
) -> Pixel:
  """The pixel (px, py) of rendering camera `camid` (`setup_pixel` without the thread mapping):
  the outputs it writes are the Renderer's (`OutputTable.wants`) the camera keeps (`Lens.wants`).

  Unlike `setup_pixel` it keeps cameras that render none of rgb / depth / seg (motion only).
  """
  pix = Pixel()
  pix.camid = camid
  pix.worldid = worldid
  pix.lens = cams.lens[camid]
  wants = out.table.wants & pix.lens.wants
  pix.want_rgb = False
  if any_rgb:
    pix.want_rgb = (wants & wp.static(WANT_RGB)) != 0
  pix.want_depth = (wants & wp.static(WANT_DEPTH)) != 0
  pix.want_seg = (wants & wp.static(WANT_SEG)) != 0
  pix.width = cams.camera_res[camid][0]
  pix.height = cams.camera_res[camid][1]
  pix.px = px
  pix.py = py
  pix.pixelid = py * pix.width + px
  pix.fovy = batched(cams.camera_fovy, worldid, camid)
  pix.intrinsics = batched(cams.camera_intrinsics, worldid, camid)
  # Read only by the lens models (`primary.CameraModel.distortion`) and the reprojection
  # (`project`): the load is dead code elsewhere.
  pix.distortion = batched(cams.camera_distortion, worldid, camid)
  pix.rot = cams.camera_rot[worldid, camid]
  pix.pos = cams.camera_pos[worldid, camid]
  pix.jitter = wp.vec2(0.0, 0.0)
  pix.lens_key = wp.uint32(0)
  return pix


@wp.func
@device_generic
def locate_ray[C: CameraFields](
  # Model:
  cams: C,
  # In:
  rows: wp.int32,
  rayid: wp.int32,
) -> wp.vec3i:
  """(camid, px, py) of global ray `rayid` (camid -1 past the last camera) with bands of `rows`
  rows (`thread_pixel`): the one camera search."""
  offset = wp.int32(0)
  for i in range(cams.nrender):
    npix = cams.camera_res[i][0] * cams.camera_res[i][1]
    if rayid < offset + npix:
      p = thread_pixel(rows, rayid - offset, cams.camera_res[i][0], cams.camera_res[i][1])
      return wp.vec3i(i, p[0], p[1])
    offset += npix
  return wp.vec3i(-1, 0, 0)


# Threads of one SIMT warp (the CUDA warp size): `locate_sample` gives a warp one sample index.
WARP_THREADS: Final = 32


@wp.func
@device_generic
def locate_sample[C: CameraFields](
  # Model:
  cams: C,
  # In:
  rows: wp.int32,
  rayid: wp.int32,
) -> wp.vec3i:
  """(camid, px, py) of global ray `rayid` of a supersampled image (n x n samples per output
  pixel, n the lens's `scale`): each run of `WARP_THREADS` threads takes one sample index s of
  `WARP_THREADS` output pixels (in `thread_pixel` order of the output image), so the samples a
  shading-sharing build skips (`pixel.make_pixel_body`) leave whole warps idle."""
  offset = wp.int32(0)
  for i in range(cams.nrender):
    npix = cams.camera_res[i][0] * cams.camera_res[i][1]
    if rayid < offset + npix:
      n = cams.lens[i].scale
      w = cams.camera_res[i][0] // n
      h = cams.camera_res[i][1] // n
      k = n * n
      local = rayid - offset
      full = (w * h) // wp.static(WARP_THREADS) * wp.static(WARP_THREADS)
      s = wp.int32(0)
      low = wp.int32(0)
      if local < full * k:
        block = local // (wp.static(WARP_THREADS) * k)
        within = local - block * wp.static(WARP_THREADS) * k
        s = within // wp.static(WARP_THREADS)
        low = block * wp.static(WARP_THREADS) + within - s * wp.static(WARP_THREADS)
      else:
        rest = w * h - full
        t = local - full * k
        s = t // rest
        low = full + t - s * rest
      p = thread_pixel(rows, low, w, h)
      return wp.vec3i(i, p[0] * n + s % n, p[1] * n + s // n)
    offset += npix
  return wp.vec3i(-1, 0, 0)


@wp.func
def frustum(
  # In:
  pix: Pixel,
) -> wp.vec4:
  """(left, right, top, bottom) of the pixel's camera window (`projection.camera_window`).

  Perspective: on the plane z = -`image_plane`; orthographic: on the camera plane; fisheye /
  f-theta: in distorted angles or pixel offsets (`fisheye_window`); double sphere: in normalized
  image coordinates (`double_sphere_window`).
  """
  lens = pix.lens
  if lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    return double_sphere_window(pix)
  if (
    lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or lens.projection == wp.static(int(ProjectionType.FTHETA))
  ):
    return fisheye_window(pix)
  plane = image_plane(lens)
  return camera_window(lens.projection, pix.fovy, lens.sensorsize, pix.intrinsics, pix.width, pix.height, plane)


@wp.func
def image_plane(
  # In:
  lens: Lens,
) -> wp.float32:
  """Distance of a perspective camera's image window (`frustum`, `camera_frame_ray`): the near
  plane, or 1 for a camera without one (znear 0: a window of zero size would cast no ray)."""
  return wp.where(lens.znear > 0.0, lens.znear, 1.0)


@wp.func
def fisheye_window(
  # In:
  pix: Pixel,
) -> wp.vec4:
  """(left, right, top, bottom) of a fisheye camera's image in distorted normalised coordinates
  (theta_d times the direction around the axis, x right, y up): the intrinsics' window on the
  plane at distance 1 (OpenCV's x_d = (u - cx) / fx), else the equidistant window whose height
  spans `fovy` degrees of theta_d."""
  lens = pix.lens
  if lens.sensorsize[1] != 0.0:
    perspective = wp.static(int(ProjectionType.PERSPECTIVE))
    return camera_window(perspective, pix.fovy, lens.sensorsize, pix.intrinsics, pix.width, pix.height, 1.0)
  top = pix.fovy * wp.static(wp.pi / 360.0)
  right = top * wp.float32(pix.width) / wp.float32(pix.height)
  return wp.vec4(-right, right, top, -top)


@wp.func
def radial_terms(
  # In:
  k: lens_coefficients,
  r2: wp.float32,
) -> wp.vec2:
  """(numerator, denominator) of OpenCV's radial factor at r^2 = `r2`: 1 + k1 r^2 + k2 r^4 +
  k3 r^6 over 1 + k4 r^2 + k5 r^4 + k6 r^6 (the rational model; k4 = k5 = k6 = 0: the
  polynomial one)."""
  num = 1.0 + ((k[4] * r2 + k[1]) * r2 + k[0]) * r2
  den = 1.0 + ((k[7] * r2 + k[6]) * r2 + k[5]) * r2
  return wp.vec2(num, den)


@wp.func
def offset_terms(
  # In:
  k: lens_coefficients,
  x: wp.float32,
  y: wp.float32,
  r2: wp.float32,
) -> wp.vec2:
  """OpenCV's additive terms at normalised (x, y): tangential (p1, p2) and thin prism (s1 r^2 +
  s2 r^4, s3 r^2 + s4 r^4)."""
  dx = 2.0 * k[2] * x * y + k[3] * (r2 + 2.0 * x * x) + (k[9] * r2 + k[8]) * r2
  dy = k[2] * (r2 + 2.0 * y * y) + 2.0 * k[3] * x * y + (k[11] * r2 + k[10]) * r2
  return wp.vec2(dx, dy)


@wp.func
def distort(
  # In:
  k: lens_coefficients,
  xn: wp.float32,
  yn: wp.float32,
) -> wp.vec2:
  """OpenCV's lens distortion (k1, k2, p1, p2, k3, k4, k5, k6, s1, s2, s3, s4: `cv::projectPoints`
  without the tilt) of normalised image coordinates (x right, y down)."""
  r2 = xn * xn + yn * yn
  radial = radial_terms(k, r2)
  d = offset_terms(k, xn, yn, r2)
  if wp.abs(radial[1]) <= 1.0e-12:
    return wp.vec2(xn, yn) + d
  return wp.vec2(xn, yn) * (radial[0] / radial[1]) + d


@wp.func
def undistort_valid(
  # In:
  k: lens_coefficients,
  xd: wp.float32,
  yd: wp.float32,
) -> tuple[wp.vec2, bool]:
  """The inverse of `distort` via damped 2D Newton-Raphson with exact analytic Jacobian for
  OpenCV's 12-parameter rational + tangential + thin-prism model (`k1..k6, p1, p2, s1..s4`),
  returning `(undistorted_xy, valid)`.

  Rejects points past the lens fold: unbounded iterates (`r2 > 1e4`), non-positive radial factor,
  non-positive signed Jacobian determinant (`det <= 1e-12`), unconverged forward residual, or
  non-monotonic radial curve along `[0, r]`.
  """
  x = xd
  y = yd
  for _ in range(wp.static(UNDISTORT_ITERATIONS)):
    r2 = x * x + y * y
    if r2 > 1.0e4 or not wp.isfinite(r2):
      return wp.vec2(xd, yd), False
    radial = radial_terms(k, r2)
    if radial[0] * radial[1] <= 0.0:
      return wp.vec2(xd, yd), False
    inv_den = 1.0 / radial[1]
    rad = radial[0] * inv_den
    dnum = k[0] + (2.0 * k[1] + 3.0 * k[4] * r2) * r2
    dden = k[5] + (2.0 * k[6] + 3.0 * k[7] * r2) * r2
    drad = (dnum - rad * dden) * inv_den
    off = offset_terms(k, x, y, r2)
    fx = x * rad + off[0] - xd
    fy = y * rad + off[1] - yd
    dsx = k[8] + 2.0 * k[9] * r2
    dsy = k[10] + 2.0 * k[11] * r2
    j00 = rad + 2.0 * x * x * drad + 2.0 * k[2] * y + 6.0 * k[3] * x + 2.0 * x * dsx
    j01 = 2.0 * x * y * drad + 2.0 * k[2] * x + 2.0 * k[3] * y + 2.0 * y * dsx
    j10 = 2.0 * x * y * drad + 2.0 * k[2] * x + 2.0 * k[3] * y + 2.0 * x * dsy
    j11 = rad + 2.0 * y * y * drad + 6.0 * k[2] * y + 2.0 * k[3] * x + 2.0 * y * dsy
    det = j00 * j11 - j01 * j10
    if det <= 1.0e-12 or not wp.isfinite(det):
      return wp.vec2(xd, yd), False
    inv_det = 1.0 / det
    dx = (j11 * fx - j01 * fy) * inv_det
    dy = (-j10 * fx + j00 * fy) * inv_det
    step2 = dx * dx + dy * dy
    if step2 > 0.25:
      scale = 0.5 / wp.sqrt(step2)
      dx = dx * scale
      dy = dy * scale
    x = x - dx
    y = y - dy
    if step2 <= 1.0e-14:
      break
  if not (wp.isfinite(x) and wp.isfinite(y)):
    return wp.vec2(xd, yd), False
  r2 = x * x + y * y
  if r2 > 1.0e4:
    return wp.vec2(xd, yd), False
  radial = radial_terms(k, r2)
  if radial[0] * radial[1] <= 0.0:
    return wp.vec2(xd, yd), False
  rad = radial[0] / radial[1]
  off = offset_terms(k, x, y, r2)
  fx = x * rad + off[0] - xd
  fy = y * rad + off[1] - yd
  err2 = fx * fx + fy * fy
  if not wp.isfinite(err2) or err2 > 1.0e-8 * wp.max(1.0, xd * xd + yd * yd):
    return wp.vec2(xd, yd), False
  # 4-sample radial monotonicity check along (0, r]: ensures solution lies on the inner monotonic
  # branch (d/ds [s * rad(s^2)] = rad(s^2) + 2*s^2*drad(s^2) > 0).
  for m in range(1, 5):
    s2 = r2 * (wp.float32(m) * 0.25)
    mr = radial_terms(k, s2)
    if mr[0] * mr[1] <= 0.0:
      return wp.vec2(xd, yd), False
    m_inv = 1.0 / mr[1]
    m_rad = mr[0] * m_inv
    m_dnum = k[0] + (2.0 * k[1] + 3.0 * k[4] * s2) * s2
    m_dden = k[5] + (2.0 * k[6] + 3.0 * k[7] * s2) * s2
    m_drad = (m_dnum - m_rad * m_dden) * m_inv
    if m_rad + 2.0 * s2 * m_drad <= 0.0:
      return wp.vec2(xd, yd), False
  return wp.vec2(x, y), True


@wp.func
def undistort(
  # In:
  k: lens_coefficients,
  xd: wp.float32,
  yd: wp.float32,
) -> wp.vec2:
  """Convenience wrapper around `undistort_valid` returning `(xd, yd)` when invalid."""
  u, _ok = undistort_valid(k, xd, yd)
  return u


@wp.func
def fisheye_theta_d(
  # In:
  k: lens_coefficients,
  theta: wp.float32,
) -> wp.float32:
  """The Kannala-Brandt distorted angle theta (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 +
  k4 theta^8) of the angle `theta` from the optical axis."""
  t2 = theta * theta
  return theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


@wp.func
def fisheye_slope(
  # In:
  k: lens_coefficients,
  theta: wp.float32,
) -> wp.float32:
  """The slope of `fisheye_theta_d` (d theta_d / d theta)."""
  t2 = theta * theta
  return 1.0 + t2 * (3.0 * k[0] + t2 * (5.0 * k[1] + t2 * (7.0 * k[2] + t2 * 9.0 * k[3])))


@wp.func
def fisheye_increasing(
  # In:
  k: lens_coefficients,
  theta: wp.float32,
) -> bool:
  """Whether the model is increasing on [0, theta] (the slope positive at `_FISHEYE_SLOPE_SAMPLES`
  evenly spaced angles up to theta) and theta within [0, pi]: past its fold the model maps two
  angles to one image point, and an angle beyond pi is no ray."""
  ok = theta >= 0.0 and theta <= wp.pi
  n = wp.static(_FISHEYE_SLOPE_SAMPLES)
  for i in range(n):
    ok = ok and fisheye_slope(k, theta * wp.float32(i + 1) / wp.float32(n)) > 0.0
  return ok


@wp.func
def fisheye_theta(
  # In:
  k: lens_coefficients,
  theta_d: wp.float32,
) -> tuple[wp.float32, bool]:
  """(theta, valid) of distorted angle `theta_d` >= 0: OpenCV's Newton iteration
  (`cv::fisheye::undistortPoints`) from theta = theta_d, valid when it converged to an angle on
  the model's increasing branch within [0, pi] (`fisheye_increasing`)."""
  theta = theta_d
  for _ in range(wp.static(FISHEYE_ITERATIONS)):
    slope = fisheye_slope(k, theta)
    if slope <= 0.0:
      return theta, False
    step = (fisheye_theta_d(k, theta) - theta_d) / slope
    theta = theta - step
    if wp.abs(step) <= 1.0e-7:
      break
  residual = wp.abs(fisheye_theta_d(k, theta) - theta_d)
  return theta, residual <= wp.static(_FISHEYE_RESIDUAL) and fisheye_increasing(k, theta)


@wp.func
def _sample_window(pix: Pixel, subdiv: int, sx: int, sy: int, shift_x: int = 0) -> wp.vec2:
  """Image fractions of a raster sample (rows top down)."""
  jx, jy = _sample_offset(pix.px, pix.py, subdiv, sx, sy)
  if subdiv <= 1:
    jx += pix.jitter[0]
    jy += pix.jitter[1]
  return wp.vec2(
    (wp.float32((pix.px + shift_x) * subdiv + sx) + jx) / wp.float32(pix.width * subdiv),
    (wp.float32(pix.py * subdiv + sy) + jy) / wp.float32(pix.height * subdiv),
  )


@wp.func
def fisheye_frame_ray(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  shift_x: wp.int32 = 0,
) -> tuple[wp.vec3, bool]:
  """(camera-frame direction, valid) of the fisheye ray through sub-pixel cell (sx, sy) (as
  `camera_frame_ray`): the cell centre's distorted angle and azimuth (`fisheye_window`) through
  `fisheye_theta`. Invalid past the model's valid range (the direction is then that of the
  unconverged angle)."""
  return _fisheye_ray_at(fisheye_window(pix), pix.distortion, _sample_window(pix, subdiv, sx, sy, shift_x))


@wp.func
def _fisheye_ray_at(window: wp.vec4, distortion: lens_coefficients, uv: wp.vec2) -> tuple[wp.vec3, bool]:
  u, v = uv[0], uv[1]
  x = window[0] + (window[1] - window[0]) * u
  y = window[2] + (window[3] - window[2]) * v
  theta_d = wp.sqrt(x * x + y * y)
  theta, ok = fisheye_theta(distortion, theta_d)
  if not ok:
    return wp.vec3(0.0, 0.0, -1.0), False
  scale = wp.float32(1.0)
  if theta_d > 0.0:
    scale = wp.sin(theta) / theta_d
  return wp.vec3(x * scale, y * scale, -wp.cos(theta)), True


@wp.func
def ftheta_poly(
  # In:
  k: lens_coefficients,
  x: wp.float32,
) -> wp.float32:
  """6th-order polynomial `k0 + k1 x + k2 x^2 + k3 x^3 + k4 x^4 + k5 x^5 + k6 x^6` (Horner)."""
  return k[0] + x * (k[1] + x * (k[2] + x * (k[3] + x * (k[4] + x * (k[5] + x * k[6])))))


@wp.func
def ftheta_slope(
  # In:
  k: lens_coefficients,
  x: wp.float32,
) -> wp.float32:
  """Derivative `dP / dx` of `ftheta_poly`."""
  return k[1] + x * (2.0 * k[2] + x * (3.0 * k[3] + x * (4.0 * k[4] + x * (5.0 * k[5] + x * 6.0 * k[6]))))


@wp.func
def ftheta_max_angle(
  # In:
  k: lens_coefficients,
) -> wp.float32:
  """Valid maximum incidence angle [rad] of an f-theta lens (`k[8]`, defaulting to pi)."""
  return wp.where(k[8] > 0.0, wp.min(k[8], wp.pi), wp.pi)


@wp.func
def ftheta_linear_fwd(
  # In:
  k: lens_coefficients,
  x: wp.float32,
  y: wp.float32,
) -> wp.vec2:
  """Applies 3DGRUT affine sensor term `[[c, d], [e, 1]]` (`k[9..11]`; identity when `c == 0`)."""
  c = k[9]
  if c == 0.0:
    return wp.vec2(x, y)
  return wp.vec2(c * x + k[10] * y, k[11] * x + y)


@wp.func
def ftheta_linear_inv(
  # In:
  k: lens_coefficients,
  x: wp.float32,
  y: wp.float32,
) -> wp.vec2:
  """Applies the inverse of `ftheta_linear_fwd` (`[[1, -d], [-e, c]] / (c - d*e)`)."""
  c = k[9]
  if c == 0.0:
    return wp.vec2(x, y)
  d = k[10]
  e = k[11]
  det = c - d * e
  if wp.abs(det) <= 1.0e-12:
    return wp.vec2(x, y)
  inv_det = 1.0 / det
  return wp.vec2((x - d * y) * inv_det, (-e * x + c * y) * inv_det)


@wp.func
def ftheta_increasing(
  # In:
  k: lens_coefficients,
  x: wp.float32,
) -> bool:
  """Whether `ftheta_poly` has positive slope on `[0, x]`."""
  ok = x >= 0.0
  n = wp.static(_FISHEYE_SLOPE_SAMPLES)
  for i in range(n):
    ok = ok and ftheta_slope(k, x * wp.float32(i + 1) / wp.float32(n)) > 0.0
  return ok


@wp.func
def ftheta_unproject_theta(
  # In:
  k: lens_coefficients,
  r_d: wp.float32,
) -> tuple[wp.float32, bool]:
  """`(theta, valid)` for distorted image radius `r_d >= 0` of a 6th-order polynomial f-theta lens.

  `k[7] < 0.5`: `angle_to_pixeldist` (`r_d = P(theta)` inverted via Newton-Raphson).
  `k[7] >= 0.5`: `pixeldist_to_angle` (`theta = P(r_d)` evaluated directly).
  """
  max_ang = ftheta_max_angle(k)
  if k[7] >= 0.5:
    theta = ftheta_poly(k, r_d)
    ok = theta >= 0.0 and theta <= max_ang and ftheta_increasing(k, r_d)
    return wp.clamp(theta, 0.0, max_ang), ok
  # `angle_to_pixeldist`: Newton-Raphson from linear approximation `(r_d - k0) / k1`.
  theta = wp.float32(0.0)
  if wp.abs(k[1]) > 1.0e-8:
    theta = wp.clamp((r_d - k[0]) / k[1], 0.0, max_ang)
  else:
    theta = wp.min(r_d, max_ang)
  for _ in range(wp.static(FISHEYE_ITERATIONS)):
    slope = ftheta_slope(k, theta)
    if slope <= 1.0e-8:
      return wp.clamp(theta, 0.0, max_ang), False
    step = (ftheta_poly(k, theta) - r_d) / slope
    theta = theta - step
    if wp.abs(step) <= 1.0e-7:
      break
  tol = wp.static(_FISHEYE_RESIDUAL) * wp.max(1.0, r_d)
  residual = wp.abs(ftheta_poly(k, theta) - r_d)
  ok = (
    residual <= tol
    and theta >= 0.0
    and theta <= max_ang
    and ftheta_increasing(k, theta)
  )
  return wp.clamp(theta, 0.0, max_ang), ok


@wp.func
def ftheta_project_radius(
  # In:
  k: lens_coefficients,
  theta: wp.float32,
) -> tuple[wp.float32, bool]:
  """`(r_d, valid)` for incidence angle `theta >= 0` of a 6th-order polynomial f-theta lens."""
  max_ang = ftheta_max_angle(k)
  if theta < 0.0 or theta > max_ang:
    return wp.float32(0.0), False
  if k[7] < 0.5:
    r_d = ftheta_poly(k, theta)
    return r_d, r_d >= 0.0 and ftheta_increasing(k, theta)
  # `pixeldist_to_angle`: Newton-Raphson solving `P(r_d) = theta`.
  r_d = wp.float32(0.0)
  if wp.abs(k[1]) > 1.0e-12:
    r_d = wp.max((theta - k[0]) / k[1], 0.0)
  else:
    r_d = theta
  converging = bool(True)
  for _ in range(wp.static(FISHEYE_ITERATIONS)):
    if converging:
      slope = ftheta_slope(k, r_d)
      if slope > 1.0e-12:
        r_d = r_d - (ftheta_poly(k, r_d) - theta) / slope
      else:
        converging = False
  residual = wp.abs(ftheta_poly(k, r_d) - theta)
  ok = converging and residual <= wp.static(_FISHEYE_RESIDUAL) and r_d >= 0.0 and ftheta_increasing(k, r_d)
  return wp.max(r_d, 0.0), ok


@wp.func
def ftheta_frame_ray(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  shift_x: wp.int32 = 0,
) -> tuple[wp.vec3, bool]:
  """`(camera-frame direction, valid)` of a 6th-order f-theta ray through cell `(sx, sy)`."""
  return _ftheta_ray_at(fisheye_window(pix), pix.distortion, _sample_window(pix, subdiv, sx, sy, shift_x))


@wp.func
def _ftheta_ray_at(window: wp.vec4, distortion: lens_coefficients, uv: wp.vec2) -> tuple[wp.vec3, bool]:
  x_img = window[0] + (window[1] - window[0]) * uv[0]
  y_img_up = window[2] + (window[3] - window[2]) * uv[1]
  d = ftheta_linear_inv(distortion, x_img, -y_img_up)
  r_d = wp.sqrt(d[0] * d[0] + d[1] * d[1])
  theta, ok = ftheta_unproject_theta(distortion, r_d)
  if not ok:
    return wp.vec3(0.0, 0.0, -1.0), False
  if r_d > 0.0:
    scale = wp.sin(theta) / r_d
    return wp.vec3(d[0] * scale, -d[1] * scale, -wp.cos(theta)), True
  return wp.vec3(0.0, 0.0, -1.0), True


@wp.func
def double_sphere_project(
  # In:
  xi: wp.float32,
  alpha: wp.float32,
  p_cam: wp.vec3,
) -> tuple[wp.vec2, bool]:
  """Closed-form Double Sphere (Usenko et al. 2018) forward projection of OpenGL camera-frame point
  `p_cam` (`+X` right, `+Y` up, `-Z` forward) to normalized image coords `(mx, my)` (`+x` right,
  `+y` up) and whether `p_cam` lies in the model's exact bijective (monotonic, positive-denominator)
  domain."""
  if alpha < 0.0 or alpha > 1.0 or 1.0 + xi <= 0.0:
    return wp.vec2(0.0, 0.0), False
  x = p_cam[0]
  y = p_cam[1]
  z_fwd = -p_cam[2]
  d1 = wp.sqrt(x * x + y * y + z_fwd * z_fwd)
  if d1 <= 1.0e-12:
    return wp.vec2(0.0, 0.0), False
  # Sphere 1 monotonicity (exact for |xi| > 1; always satisfied for -1 < xi < 1).
  if d1 + xi * z_fwd < -1.0e-5 * d1:
    return wp.vec2(0.0, 0.0), False
  z_s = z_fwd + xi * d1
  d2 = wp.sqrt(x * x + y * y + z_s * z_s)
  denom = alpha * d2 + (1.0 - alpha) * z_s
  if denom <= 1.0e-12:
    return wp.vec2(0.0, 0.0), False
  # Sphere 2 domain: exact bijectivity z_s > -w1 * d2 (no fold, positive denom).
  if alpha <= 0.5:
    w1 = alpha / (1.0 - alpha)
    if z_s <= -w1 * d2:
      return wp.vec2(0.0, 0.0), False
  else:
    w1 = (1.0 - alpha) / alpha
    if z_s < -w1 * d2 - 1.0e-5 * d2:
      return wp.vec2(0.0, 0.0), False
  inv_denom = 1.0 / denom
  return wp.vec2(x * inv_denom, y * inv_denom), True


@wp.func
def double_sphere_window(
  # In:
  pix: Pixel,
) -> wp.vec4:
  """(left, right, top, bottom) of a Double Sphere camera's image in normalized coordinates
  (`mx = (u - cx) / fx` right, `my = -(v - cy) / fy` up): the intrinsics' window on the plane at
  distance 1, else the symmetric window whose vertical edges span `fovy` degrees under `(xi, alpha)`
  (reducing to `tan(fovy / 2)` for `xi = 0, alpha = 0`)."""
  lens = pix.lens
  if lens.sensorsize[1] != 0.0:
    perspective = wp.static(int(ProjectionType.PERSPECTIVE))
    return camera_window(perspective, pix.fovy, lens.sensorsize, pix.intrinsics, pix.width, pix.height, 1.0)
  xi = pix.distortion[0]
  alpha = pix.distortion[1]
  half = pix.fovy * wp.static(wp.pi / 360.0)
  proj, ok = double_sphere_project(xi, alpha, wp.vec3(0.0, wp.sin(half), -wp.cos(half)))
  top = wp.float32(0.0)
  if ok and proj[1] > 0.0:
    top = proj[1]
  elif alpha > 0.5 and alpha <= 1.0:
    top = 1.0 / wp.sqrt(2.0 * alpha - 1.0)
  else:
    top = half
  right = top * wp.float32(pix.width) / wp.float32(pix.height)
  return wp.vec4(-right, right, top, -top)


@wp.func
def double_sphere_frame_ray(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  shift_x: wp.int32 = 0,
) -> tuple[wp.vec3, bool]:
  """`(camera-frame unit direction, valid)` of a closed-form Double Sphere ray (Usenko et al. 2018,
  zero Newton iterations) through sub-pixel cell `(sx, sy)`."""
  if pix.distortion[1] < 0.0 or pix.distortion[1] > 1.0 or 1.0 + pix.distortion[0] <= 0.0:
    return wp.vec3(0.0, 0.0, -1.0), False
  return _double_sphere_ray_at(double_sphere_window(pix), pix.distortion, _sample_window(pix, subdiv, sx, sy, shift_x))


@wp.func
def _double_sphere_ray_at(window: wp.vec4, distortion: lens_coefficients, uv: wp.vec2) -> tuple[wp.vec3, bool]:
  xi, alpha = distortion[0], distortion[1]
  mx = window[0] + (window[1] - window[0]) * uv[0]
  my = window[2] + (window[3] - window[2]) * uv[1]
  r2 = mx * mx + my * my
  disc1 = 1.0 - (2.0 * alpha - 1.0) * r2
  if alpha > 0.5 and disc1 < 0.0:
    return wp.vec3(0.0, 0.0, -1.0), False
  den = alpha * wp.sqrt(wp.max(disc1, 0.0)) + (1.0 - alpha)
  mz = wp.float32(0.0)
  if den > 1.0e-12:
    mz = (1.0 - alpha * alpha * r2) / den
  disc2 = mz * mz + (1.0 - xi * xi) * r2
  if disc2 < 0.0:
    return wp.vec3(0.0, 0.0, -1.0), False
  m2 = mz * mz + r2
  if m2 <= 1.0e-12:
    return wp.vec3(0.0, 0.0, -1.0), False
  factor = (mz * xi + wp.sqrt(disc2)) / m2
  if factor <= 0.0:
    return wp.vec3(0.0, 0.0, -1.0), False
  return wp.normalize(wp.vec3(factor * mx, factor * my, -(factor * mz - xi))), True


@wp.func
def project(
  # In:
  pix: Pixel,
  window: wp.vec4,
  p_cam: wp.vec3,
) -> tuple[wp.vec2, bool]:
  """Image position [pixels, pixel centres at i + 0.5] of camera-frame point `p_cam`.

  The inverse of the camera rays (`window` = `frustum`, the lens distortion / fisheye / f-theta /
  double-sphere models included); False behind a perspective camera or outside a wide-angle lens's
  valid range.
  """
  if pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    proj, ok = double_sphere_project(pix.distortion[0], pix.distortion[1], p_cam)
    return window_pixel(pix, window, proj[0], proj[1]), ok
  if pix.lens.projection == wp.static(int(ProjectionType.FISHEYE)):
    x = p_cam[0]
    y = p_cam[1]
    r = wp.sqrt(x * x + y * y)
    if r <= 0.0 and p_cam[2] >= 0.0:
      return wp.vec2(0.0, 0.0), False
    theta = wp.atan2(r, -p_cam[2])
    scale = wp.float32(0.0)
    if r > 0.0:
      scale = fisheye_theta_d(pix.distortion, theta) / r
    return window_pixel(pix, window, x * scale, y * scale), fisheye_increasing(pix.distortion, theta)
  if pix.lens.projection == wp.static(int(ProjectionType.FTHETA)):
    x = p_cam[0]
    y = p_cam[1]
    r = wp.sqrt(x * x + y * y)
    if r <= 0.0 and p_cam[2] >= 0.0:
      return wp.vec2(0.0, 0.0), False
    theta = wp.atan2(r, -p_cam[2])
    r_d, ok = ftheta_project_radius(pix.distortion, theta)
    xd = wp.float32(0.0)
    yd_down = wp.float32(0.0)
    if r > 0.0:
      s = r_d / r
      xd = x * s
      yd_down = -y * s
    img = ftheta_linear_fwd(pix.distortion, xd, yd_down)
    return window_pixel(pix, window, img[0], -img[1]), ok
  return pinhole_project(pix, window, p_cam)


@wp.func
def pinhole_project(
  # In:
  pix: Pixel,
  window: wp.vec4,
  p_cam: wp.vec3,
) -> tuple[wp.vec2, bool]:
  """`project` of a perspective (OpenCV distortion included) or orthographic camera."""
  lens = pix.lens
  x = p_cam[0]
  y = p_cam[1]
  ok = True
  if lens.projection != wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    ok = p_cam[2] < 0.0
    plane = image_plane(lens)
    s = plane / wp.max(-p_cam[2], wp.static(_MIN_DEPTH))
    x = x * s
    y = y * s
    if wp.length_sq(pix.distortion) != 0.0:
      # On the window plane: normalised coordinates (y down) distorted by the lens.
      xn = x / plane
      yn = -y / plane
      r2 = xn * xn + yn * yn
      if ok:
        # Guard OpenCV rational denominator sign/singularity and 4-sample radial fold monotonicity.
        for m in range(1, 5):
          s2 = r2 * (wp.float32(m) * 0.25)
          mr = radial_terms(pix.distortion, s2)
          if mr[0] * mr[1] <= 0.0 or wp.abs(mr[1]) <= 1.0e-12:
            ok = False
            break
          m_inv = 1.0 / mr[1]
          m_rad = mr[0] * m_inv
          m_dnum = pix.distortion[0] + (2.0 * pix.distortion[1] + 3.0 * pix.distortion[4] * s2) * s2
          m_dden = pix.distortion[5] + (2.0 * pix.distortion[6] + 3.0 * pix.distortion[7] * s2) * s2
          m_drad = (m_dnum - m_rad * m_dden) * m_inv
          if m_rad + 2.0 * s2 * m_drad <= 0.0:
            ok = False
            break
      d = distort(pix.distortion, xn, yn)
      x = d[0] * plane
      y = -d[1] * plane
  return window_pixel(pix, window, x, y), ok


@wp.func
def window_pixel(
  # In:
  pix: Pixel,
  window: wp.vec4,
  x: wp.float32,
  y: wp.float32,
) -> wp.vec2:
  """Image position [pixels] of window point (x, y) (`frustum`'s units)."""
  u = (x - window[0]) / (window[1] - window[0])
  v = (y - window[2]) / (window[3] - window[2])
  return wp.vec2(u * wp.float32(pix.width), v * wp.float32(pix.height))


@specialize
def make_project(*, fisheye: bool):
  """project_point(pix, p_cam): `project` through the camera's own window (`frustum`), with
  the fisheye models compiled in only with `fisheye` (`primary.CameraModel.distortion`): the
  programs of other camera models (motion) carry no fisheye code."""

  @wp.func
  def project_point(
    # In:
    pix: Pixel,
    p_cam: wp.vec3,
  ) -> tuple[wp.vec2, bool]:
    """Image position of camera-frame point `p_cam` and whether the camera images it."""
    if wp.static(fisheye):
      return project(pix, frustum(pix), p_cam)
    window = camera_window(
      pix.lens.projection, pix.fovy, pix.lens.sensorsize, pix.intrinsics, pix.width, pix.height, image_plane(pix.lens)
    )
    return pinhole_project(pix, window, p_cam)

  return project_point


@wp.func
def headlight_dir(
  # In:
  pix: Pixel,
) -> wp.vec3:
  """Direction of the headlight's light: the camera's viewing direction (-z)."""
  return -wp.vec3(pix.rot[0, 2], pix.rot[1, 2], pix.rot[2, 2])


@wp.func
def camera_frame_ray(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  shift_x: wp.int32 = 0,
) -> tuple[wp.vec3, wp.vec3]:
  """(direction, origin offset) in the camera frame of the ray through sub-pixel cell (sx, sy).

  The pixel is divided into subdiv × subdiv cells; the ray goes through the centre of cell
  (sx, sy), so subdiv 1 and (0, 0) give the pixel centre (and (1, 0) the next pixel's). No lens
  distortion (`distorted_frame_ray`). `shift_x` moves the raster point in whole pixels without
  changing the actual cell and its jittered sample.
  """
  lens = pix.lens
  znear = image_plane(lens)
  if subdiv <= 1:
    if pix.jitter[0] == 0.0 and pix.jitter[1] == 0.0:
      return compute_ray(
        lens.projection,
        pix.fovy,
        lens.sensorsize,
        pix.intrinsics,
        pix.width,
        pix.height,
        pix.px + sx + shift_x,
        pix.py + sy,
        znear,
      )
    window = camera_window(lens.projection, pix.fovy, lens.sensorsize, pix.intrinsics, pix.width, pix.height, znear)
    u = (wp.float32(pix.px + sx + shift_x) + 0.5 + pix.jitter[0]) / wp.float32(pix.width)
    v = (wp.float32(pix.py + sy) + 0.5 + pix.jitter[1]) / wp.float32(pix.height)
    x = window[0] + (window[1] - window[0]) * u
    y = window[2] + (window[3] - window[2]) * v
    if lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
      return wp.vec3(0.0, 0.0, -1.0), wp.vec3(x, y, 0.0)
    return wp.normalize(wp.vec3(x, y, -znear)), wp.vec3(0.0, 0.0, 0.0)
  img_w = pix.width * subdiv
  img_h = pix.height * subdiv
  window = camera_window(lens.projection, pix.fovy, lens.sensorsize, pix.intrinsics, img_w, img_h, znear)
  jx, jy = _sample_offset(pix.px, pix.py, subdiv, sx, sy)
  u = (wp.float32((pix.px + shift_x) * subdiv + sx) + jx) / wp.float32(img_w)
  v = (wp.float32(pix.py * subdiv + sy) + jy) / wp.float32(img_h)
  x = window[0] + (window[1] - window[0]) * u
  y = window[2] + (window[3] - window[2]) * v
  if lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    return wp.vec3(0.0, 0.0, -1.0), wp.vec3(x, y, 0.0)
  return wp.normalize(wp.vec3(x, y, -znear)), wp.vec3(0.0, 0.0, 0.0)


@wp.func
def opencv_frame_ray(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  shift_x: wp.int32 = 0,
) -> tuple[wp.vec3, wp.vec3, bool]:
  """Single-projection perspective + OpenCV `undistort_valid` camera-frame ray (zero wide-angle
  fisheye / f-theta / double-sphere code), returning `(direction, offset, valid)`."""
  direction, offset = camera_frame_ray(pix, subdiv, sx, sy, shift_x)
  if pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)) or wp.length_sq(pix.distortion) == 0.0:
    return direction, offset, True
  inv_z = -1.0 / direction[2]
  u, ok = undistort_valid(pix.distortion, direction[0] * inv_z, -direction[1] * inv_z)
  if not ok:
    return wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0, 0.0, 0.0), False
  return wp.normalize(wp.vec3(u[0], -u[1], -1.0)), offset, True


@wp.func
def distorted_frame_ray_valid(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
  shift_x: wp.int32 = 0,
) -> tuple[wp.vec3, wp.vec3, bool]:
  """`(direction, offset, valid)` of `camera_frame_ray` through the camera's lens model: a
  fisheye's (`fisheye_frame_ray`), an f-theta polynomial's (`ftheta_frame_ray`), a closed-form
  Double Sphere's (`double_sphere_frame_ray`), or a perspective camera's OpenCV distortion."""
  if pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    ds_direction, ds_valid = double_sphere_frame_ray(pix, subdiv, sx, sy, shift_x)
    return ds_direction, wp.vec3(0.0), ds_valid
  if pix.lens.projection == wp.static(int(ProjectionType.FISHEYE)):
    fisheye_direction, fisheye_valid = fisheye_frame_ray(pix, subdiv, sx, sy, shift_x)
    return fisheye_direction, wp.vec3(0.0), fisheye_valid
  if pix.lens.projection == wp.static(int(ProjectionType.FTHETA)):
    ftheta_direction, ftheta_valid = ftheta_frame_ray(pix, subdiv, sx, sy, shift_x)
    return ftheta_direction, wp.vec3(0.0), ftheta_valid
  return opencv_frame_ray(pix, subdiv, sx, sy, shift_x)


@wp.func
def distorted_frame_ray(
  # In:
  pix: Pixel,
  subdiv: wp.int32,
  sx: wp.int32,
  sy: wp.int32,
) -> tuple[wp.vec3, wp.vec3]:
  """`camera_frame_ray` through the camera's lens model: a fisheye's (`fisheye_frame_ray`), an
  f-theta polynomial's (`ftheta_frame_ray`), a Double Sphere's (`double_sphere_frame_ray`), or a
  perspective camera's OpenCV distortion (`Pixel.distortion`; none: the pinhole ray itself)."""
  direction, offset, _valid = distorted_frame_ray_valid(pix, subdiv, sx, sy)
  return direction, offset


@wp.func
def _bump_ray_at(pix: Pixel, window: wp.vec4, uv: wp.vec2) -> tuple[wp.vec3, wp.vec3, bool]:
  """Evaluate the same lens at a fixed raster position without drawing another sample."""
  projection = pix.lens.projection
  if projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    direction, valid = _double_sphere_ray_at(window, pix.distortion, uv)
    return direction, wp.vec3(0.0), valid
  if projection == wp.static(int(ProjectionType.FISHEYE)):
    direction, valid = _fisheye_ray_at(window, pix.distortion, uv)
    return direction, wp.vec3(0.0), valid
  if projection == wp.static(int(ProjectionType.FTHETA)):
    direction, valid = _ftheta_ray_at(window, pix.distortion, uv)
    return direction, wp.vec3(0.0), valid
  x = window[0] + (window[1] - window[0]) * uv[0]
  y = window[2] + (window[3] - window[2]) * uv[1]
  if projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    return wp.vec3(0.0, 0.0, -1.0), wp.vec3(x, y, 0.0), True
  direction = wp.normalize(wp.vec3(x, y, -image_plane(pix.lens)))
  if wp.length_sq(pix.distortion) == 0.0:
    return direction, wp.vec3(0.0), True
  inv_z = -1.0 / direction[2]
  u, valid = undistort_valid(pix.distortion, direction[0] * inv_z, -direction[1] * inv_z)
  return wp.normalize(wp.vec3(u[0], -u[1], -1.0)), wp.vec3(0.0), valid


@wp.func
def _bump_cone_step(
  pix: Pixel, window: wp.vec4, uv: wp.vec2, step: wp.vec2, direction: wp.vec3, offset: wp.vec3
) -> tuple[float, float]:
  d, o, valid = _bump_ray_at(pix, window, uv + step)
  if not valid:
    d, o, valid = _bump_ray_at(pix, window, uv - step)
    if not valid:
      return 0.0, 0.0
  return wp.length(d - direction), wp.length(o - offset)


@wp.func
def bump_camera_cone(pix: Pixel, subdiv: int, sx: int, sy: int) -> tuple[float, float]:
  """(Spread, width) of the compact differential before thin-lens sampling.

  Measure one full pixel to the right and up from the actual sample, in the camera's full raster
  (independent of AA subdivision). Width includes propagation to the clipped ray origin once.
  Ray-bundle cameras use their calibrated cone instead.
  """
  direction, offset, valid = distorted_frame_ray_valid(pix, subdiv, sx, sy)
  if not valid:
    return 0.0, 0.0
  window = frustum(pix)
  uv = _sample_window(pix, subdiv, sx, sy)
  dx, ox = _bump_cone_step(pix, window, uv, wp.vec2(1.0 / float(pix.width), 0.0), direction, offset)
  dy, oy = _bump_cone_step(pix, window, uv, wp.vec2(0.0, -1.0 / float(pix.height)), direction, offset)
  spread = 0.5 * (dx + dy)
  axis = direction
  projection = pix.lens.projection
  if (
    projection == wp.static(int(ProjectionType.FISHEYE))
    or projection == wp.static(int(ProjectionType.FTHETA))
    or projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
  ):
    axis = wp.vec3(0.0, 0.0, -1.0)
  return spread, 0.5 * (ox + oy) + near_ray_dist(axis, pix.lens.znear) * spread


@specialize
def make_camera_ray(*, distortion: bool, ray_dof: bool = True):
  """camera_ray(pix, subdiv, sx, sy) -> (world origin, world direction, max distance, depth
  axis) of the camera's primary ray through sub-pixel cell (sx, sy) (`primary.make_camera_rays`),
  through the lens models with `distortion` (`primary.CameraModel.distortion`: OpenCV distortion,
  fisheye, 6th-order polynomial f-theta, closed-form Double Sphere); `ray_dof=False` compiles out
  `thin_lens_ray` completely for pinhole / non-DoF kernels.

  Pinhole / orthographic rays start on the near plane z = -znear and end on the far plane (the
  depth axis is the camera-frame direction: planar depth); fisheye / f-theta / double-sphere rays
  start znear along themselves and end zfar along themselves (depth axis -z: the distance along the
  ray, which stays defined beyond 90 degrees); a wide-angle pixel without a ray gets max distance 0
  along the optical axis (a miss, as a ray bundle's pixel without a ray).
  """

  @wp.func
  def fisheye_ray(
    # In:
    pix: Pixel,
    subdiv: wp.int32,
    sx: wp.int32,
    sy: wp.int32,
  ) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.vec3]:
    """The fisheye / f-theta / double-sphere camera's primary ray (see `make_camera_ray`)."""
    axis = wp.vec3(0.0, 0.0, -1.0)
    if pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
      ray_dir_cam, ok = double_sphere_frame_ray(pix, subdiv, sx, sy)
    elif pix.lens.projection == wp.static(int(ProjectionType.FTHETA)):
      ray_dir_cam, ok = ftheta_frame_ray(pix, subdiv, sx, sy)
    else:
      ray_dir_cam, ok = fisheye_frame_ray(pix, subdiv, sx, sy)
    far = max_ray_dist(axis, pix.lens.zfar)
    ray_offset_cam = wp.vec3(0.0, 0.0, 0.0)
    if not ok:
      ray_dir_cam = axis
      far = 0.0
    elif wp.static(ray_dof):
      if pix.lens.aperture_radius > 0.0:
        ray_dir_cam, ray_offset_cam = thin_lens_ray(pix, ray_dir_cam, ray_offset_cam, subdiv, sx, sy)
    near = near_ray_dist(axis, pix.lens.znear)
    direction = pix.rot @ ray_dir_cam
    return pix.pos + pix.rot @ ray_offset_cam + direction * near, direction, wp.max(far - near, 0.0), axis

  @wp.func
  def camera_ray(
    # In:
    pix: Pixel,
    subdiv: wp.int32,
    sx: wp.int32,
    sy: wp.int32,
  ) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.vec3]:
    """The primary ray through cell (sx, sy) (see `make_camera_ray`)."""
    ok = bool(True)
    if wp.static(distortion):
      if (
        pix.lens.projection == wp.static(int(ProjectionType.FISHEYE))
        or pix.lens.projection == wp.static(int(ProjectionType.FTHETA))
        or pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
      ):
        return fisheye_ray(pix, subdiv, sx, sy)
      ray_dir_cam, ray_offset_cam, ok = distorted_frame_ray_valid(pix, subdiv, sx, sy)
    else:
      ray_dir_cam, ray_offset_cam = camera_frame_ray(pix, subdiv, sx, sy)
    if not ok:
      ray_dir_cam = wp.vec3(0.0, 0.0, -1.0)
      ray_offset_cam = wp.vec3(0.0, 0.0, 0.0)
    elif wp.static(ray_dof):
      if pix.lens.aperture_radius > 0.0:
        ray_dir_cam, ray_offset_cam = thin_lens_ray(pix, ray_dir_cam, ray_offset_cam, subdiv, sx, sy)
    # The ray starts on the near plane: nearer hits are clipped.
    near = near_ray_dist(ray_dir_cam, pix.lens.znear)
    far = wp.where(ok, wp.max(max_ray_dist(ray_dir_cam, pix.lens.zfar) - near, 0.0), 0.0)
    direction = pix.rot @ ray_dir_cam
    return pix.pos + pix.rot @ ray_offset_cam + direction * near, direction, far, ray_dir_cam

  return camera_ray


@wp.func
def max_ray_dist(
  # In:
  ray_dir_cam: wp.vec3,
  zfar: wp.float32,
) -> wp.float32:
  """Distance to the far plane along a camera ray (unbounded when zfar <= 0)."""
  if zfar > 0.0:
    return zfar / wp.max(-ray_dir_cam[2], wp.static(_MIN_FORWARD))
  return wp.float32(MJ_MAXVAL)


@wp.func
def near_ray_dist(
  # In:
  depth_axis: wp.vec3,
  znear: wp.float32,
) -> wp.float32:
  """Distance to the near plane along a camera ray (0 when znear <= 0): primary rays start there,
  so hits nearer than znear are clipped.

  `depth_axis` is the ray's camera-frame direction (`primary.make_camera_rays`): the near plane is
  planar for pinhole cameras (z = -znear) and a distance along the ray for ray bundles."""
  if znear > 0.0:
    return znear / wp.max(-depth_axis[2], wp.static(_MIN_FORWARD))
  return 0.0


@wp.func
def eye_distance(
  # In:
  dist: wp.float32,
  depth_axis: wp.vec3,
  znear: wp.float32,
) -> wp.float32:
  """Distance from the eye of a primary hit `dist` along the ray from its near-plane origin."""
  return dist + near_ray_dist(depth_axis, znear)


@wp.func
def view_depth(
  # In:
  lens: Lens,
  p_cam: wp.vec3,
) -> wp.float32:
  """Depth of camera-frame point `p_cam` in the convention of the camera's primary rays
  (`make_camera_ray`'s depth axis): planar (-z), the distance from the eye for fisheye / f-theta /
  double sphere."""
  if (
    lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or lens.projection == wp.static(int(ProjectionType.FTHETA))
    or lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
  ):
    return wp.length(p_cam)
  return -p_cam[2]


@wp.func
def is_depth_miss(
  # In:
  d: wp.float32,
  lens: Lens,
  radial: bool,
  miss_far: bool,
  half: bool,
) -> bool:
  """Whether stored depth `d` is a miss (non-finite, `<= 0`, or the `miss="far"` sentinel).

  For pinhole/orthographic cameras with radial depth (`OUT_DEPTH_RADIAL`), valid far-corner hits
  have radial distance `zfar / cos(theta) > zfar`, whereas misses store exactly `zfar` (quantized
  to float16 when `half` is True); radial projections (`FISHEYE`, `FTHETA`, `DOUBLE_SPHERE`) clip
  at radial `zfar`, so `d >= far` is a miss.
  """
  if not wp.isfinite(d) or d <= 0.0:
    return True
  if not miss_far or lens.zfar <= 0.0:
    return False
  far = lens.zfar
  if half:
    far = float(wp.float16(wp.min(far, wp.static(65504.0))))
  is_radial_proj = (
    lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or lens.projection == wp.static(int(ProjectionType.FTHETA))
    or lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
  )
  if radial and not is_radial_proj:
    return d == far
  return d >= far
