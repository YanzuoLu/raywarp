"""Batched GPU-friendly ray query helpers reusing `WavefrontRenderer`'s thin tracer.

Zero kernel recompiles across both OptiX hardware and Software BVH backends:

- `probe_rays`: arbitrary batched `(origin, direction, world_id, max_dist)` closest-hit queries.
- `pick_pixel`: batched `(px, py, camera, world_id)` primary camera picking queries (pinhole,
  orthographic, OpenCV distortion, fisheye, and ray bundles): camera rays, which pass the
  instances unseen by the camera.
- `sample_free_space` / `FreeSpace.sample`: batched robotics collision-free clearance and
  inside-geometry sampling via unculled Fibonacci-sphere ray fans.
- `nearest_owners`: per pixel of one camera, the nearest geometry whose caller-defined role passes
  a filter, and the caller's id of it (`trace/accel/owners.py`, software traversal).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, Final, NamedTuple, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.rays import FLEX_HIT
from raywarp.core.kernels.abi.structs import Cameras
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  CL_FLAG_CAMERA,
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  WORLD_MASK,
  ClosestBatch,
  WavefrontGeo,
  decode_vis_hit,
)
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.shade.materials.material import Materials
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.core.trace.rays import primary

if TYPE_CHECKING:
  from collections.abc import Sequence

  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.renderer import Renderer
  from raywarp.core.trace.context import FrameContext
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Default maximum ray distance [m] for `probe_rays` and `sample_free_space`.
DEFAULT_MAX_DIST: Final = 1.0e6
# Golden angle [rad] for deterministic Fibonacci sphere ray fans.
_GOLDEN_ANGLE: Final = math.pi * (3.0 - math.sqrt(5.0))


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RayHits:
  """Batched GPU/CPU ray-query results returned by `probe_rays` and `pick_pixel`.

  Attributes:
    hit: `(N,)` bool — whether each ray intersected geometry.
    instance_id: `(N,)` int32 — hit instance id (`-1` on miss, `FLEX_HIT` (`-2`) for deformables).
    dist: `(N,)` float32 — hit distance along the unit ray direction (`0.0` on miss).
    position: `(N,)` vec3 — world-space hit point `origin + dist * direction` (`(0, 0, 0)` on miss).
    normal: `(N,)` vec3 — unit geometric world normal (`(0, 0, 0)` on miss).
    face_id: `(N,)` int32 — triangle index for meshes/SDFs/deformables (`-1` for analytic / miss).
  """

  hit: wp.array[wp.bool, [int]]
  instance_id: wp.array[wp.int32, [int]]
  dist: wp.array[wp.float32, [int]]
  position: wp.array[wp.vec3, [int]]
  normal: wp.array[wp.vec3, [int]]
  face_id: wp.array[wp.int32, [int]]


@final
class OwnerHits(NamedTuple):
  """Per-pixel results of `nearest_owners`, each a (height, width) device array, 0 where nothing
  passes.

  Attributes:
    front_id: int32 caller id (`ident`) of the nearest geometry whose role passes `excluded`.
    front_depth: float32 its depth along the camera's optical axis (the depth output's planar
      convention).
    front_distance: float32 its distance from the eye along the ray.
    mover_id: int32 caller id of the nearest geometry whose role holds `required` (0 everywhere
      without `required`).
  """

  front_id: wp.array[wp.int32, [int, int]]
  front_depth: wp.array[wp.float32, [int, int]]
  front_distance: wp.array[wp.float32, [int, int]]
  mover_id: wp.array[wp.int32, [int, int]]


@final
@dataclasses.dataclass(frozen=True, slots=True)
class FreeSpaceSamples:
  """Batched free-space clearance and occupancy results returned by `sample_free_space`.

  Attributes:
    points: `(M,)` vec3 — evaluated candidate 3D positions.
    clearance: `(M,)` float32 — min hit distance across the ray fan (`max_dist` if unobstructed).
    inside: `(M,)` bool — True when most fan hits strike back-faces (inside closed geometry).
    is_free: `(M,)` bool — `(not inside) and (clearance >= min_clearance)`.
  """

  points: wp.array[wp.vec3, [int]]
  clearance: wp.array[wp.float32, [int]]
  inside: wp.array[wp.bool, [int]]
  is_free: wp.array[wp.bool, [int]]


@functools.cache
def fibonacci_sphere(n: int) -> np.ndarray[[int, 3], np.dtype[np.float32]]:
  """`n` deterministic, evenly distributed unit vectors on the unit sphere (Fibonacci lattice)."""
  if n < 1:
    raise ValueError(f"fibonacci_sphere count must be >= 1, got {n}")
  idx = np.arange(n).astype(np.float64)
  z = 1.0 - 2.0 * (idx + 0.5) / float(n)
  r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
  phi = idx * _GOLDEN_ANGLE
  dirs = np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)
  norms = np.linalg.norm(dirs, axis=1, keepdims=True)
  return (dirs / np.maximum(norms, 1.0e-12)).astype(np.float32)


@wp.kernel(enable_backward=False)
def _pack_probe_rays_kernel(
  origins: wp.array1d[wp.vec3],
  directions: wp.array1d[wp.vec3],
  world_ids: wp.array1d[wp.int32],
  max_dists: wp.array1d[wp.float32],
  ray_flags: int,
  nworld: int,
  # Out:
  cb: ClosestBatch,
):
  """Packs batched `(origin, direction, world_id, max_dist)` queries into `ClosestBatch`."""
  i = wp.tid()
  o = origins[i]
  d = directions[i]
  d_len = wp.length(d)
  md = max_dists[i]
  w = world_ids[i]
  o_ok = wp.isfinite(o[0]) and wp.isfinite(o[1]) and wp.isfinite(o[2])
  d_ok = wp.isfinite(d[0]) and wp.isfinite(d[1]) and wp.isfinite(d[2]) and wp.isfinite(d_len) and d_len > 1.0e-12
  md_ok = wp.isfinite(md) and md > 0.0
  if not (o_ok and d_ok and md_ok) or w < 0 or w >= nworld:
    cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    cb.direction[i] = wp.vec3(0.0, 0.0, 1.0)
    cb.meta[i] = wp.vec2i(0, -1)
    return
  dn = d * (1.0 / d_len)
  cb.ray0[i] = wp.vec4(o[0], o[1], o[2], md)
  cb.direction[i] = dn
  wf = (w & wp.static(WORLD_MASK)) | (ray_flags << wp.static(FLAG_SHIFT))
  cb.meta[i] = wp.vec2i(wf, -1)


@wp.kernel(enable_backward=False)
@concrete(geo=WavefrontGeo, mats=Materials)
def _decode_ray_hits_kernel(
  geo: WavefrontGeo,
  mats: Materials,
  cb: ClosestBatch,
  # Out:
  hit_out: wp.array1d[wp.bool],
  inst_out: wp.array1d[wp.int32],
  dist_out: wp.array1d[wp.float32],
  pos_out: wp.array1d[wp.vec3],
  norm_out: wp.array1d[wp.vec3],
  face_out: wp.array1d[wp.int32],
):
  """Decodes `ClosestBatch.vis` into `RayHits` arrays."""
  i = wp.tid()
  r0 = cb.ray0[i]
  if r0[3] <= 0.0:
    hit_out[i] = False
    inst_out[i] = -1
    dist_out[i] = 0.0
    pos_out[i] = wp.vec3(0.0)
    norm_out[i] = wp.vec3(0.0)
    face_out[i] = -1
    return
  origin = wp.vec3(r0[0], r0[1], r0[2])
  direction = cb.direction[i]
  worldid = cb.meta[i][0] & wp.static(WORLD_MASK)
  h = decode_vis_hit(geo, mats, cb.vis, worldid, i, origin, direction)
  if h.instance_id == -1:
    hit_out[i] = False
    inst_out[i] = -1
    dist_out[i] = 0.0
    pos_out[i] = wp.vec3(0.0)
    norm_out[i] = wp.vec3(0.0)
    face_out[i] = -1
    return
  hit_out[i] = True
  inst_out[i] = wp.where(h.instance_id == wp.static(FLEX_HIT), wp.static(FLEX_HIT), h.instance_id)
  dist_out[i] = h.dist
  pos_out[i] = origin + direction * h.dist
  norm_out[i] = h.normal
  face_out[i] = h.face_id


@functools.cache
def _make_pick_pack_kernel(model: primary.CameraModel) -> wp.Kernel:
  """Cached kernel generating primary camera rays for batched `(px, py, camid, worldid)` picks."""
  ray_fn, _cone_fn = primary.make_camera_rays(model)

  @wp.kernel(module="unique", enable_backward=False)
  def pack_pick_pixels(
    cams: Cameras,
    px_in: wp.array1d[wp.int32],
    py_in: wp.array1d[wp.int32],
    cam_ids: wp.array1d[wp.int32],
    world_ids: wp.array1d[wp.int32],
    nworld: int,
    # Out:
    cb: ClosestBatch,
  ):
    i = wp.tid()
    w = world_ids[i]
    c = cam_ids[i]
    px = px_in[i]
    py = py_in[i]
    if w < 0 or w >= nworld or c < 0 or c >= cams.nrender:
      cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      cb.direction[i] = wp.vec3(0.0, 0.0, 1.0)
      cb.meta[i] = wp.vec2i(0, -1)
      return
    width = cams.camera_res[c][0]
    height = cams.camera_res[c][1]
    if px < 0 or px >= width or py < 0 or py >= height:
      cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      cb.direction[i] = wp.vec3(0.0, 0.0, 1.0)
      cb.meta[i] = wp.vec2i(0, -1)
      return
    pix = camera_lib.Pixel()
    pix.camid = c
    pix.worldid = w
    lens = cams.lens[c]
    lens.aperture_radius = 0.0
    pix.lens = lens
    pix.want_rgb = True
    pix.want_depth = False
    pix.want_seg = False
    pix.width = width
    pix.height = height
    pix.px = px
    pix.py = py
    pix.pixelid = py * width + px
    pix.fovy = batched(cams.camera_fovy, w, c)
    pix.intrinsics = batched(cams.camera_intrinsics, w, c)
    pix.distortion = batched(cams.camera_distortion, w, c)
    pix.rot = cams.camera_rot[w, c]
    pix.pos = cams.camera_pos[w, c]
    pix.jitter = wp.vec2(0.0, 0.0)
    origin, direction, max_dist, _axis = ray_fn(cams, pix, 1, 0, 0)
    cb.ray0[i] = wp.vec4(origin[0], origin[1], origin[2], max_dist)
    cb.direction[i] = direction
    # A camera ray: it passes the instances unseen by the camera.
    cb.meta[i] = wp.vec2i((w & wp.static(WORLD_MASK)) | (wp.static(CL_FLAG_CAMERA) << wp.static(FLAG_SHIFT)), -1)

  return pack_pick_pixels


@wp.kernel(enable_backward=False)
def _pack_freespace_rays_kernel(
  centers: wp.array1d[wp.vec3],
  world_ids: wp.array1d[wp.int32],
  dirs: wp.array1d[wp.vec3],
  max_dist: float,
  nworld: int,
  # Out:
  cb: ClosestBatch,
):
  """Packs `M * K` unculled Fibonacci-sphere rays for `sample_free_space`."""
  m, k = wp.tid()
  ndir = dirs.shape[0]
  slot = m * ndir + k
  o = centers[m]
  w = world_ids[m]
  d = dirs[k]
  o_ok = wp.isfinite(o[0]) and wp.isfinite(o[1]) and wp.isfinite(o[2])
  md_ok = wp.isfinite(max_dist) and max_dist > 0.0
  if not (o_ok and md_ok) or w < 0 or w >= nworld:
    cb.ray0[slot] = wp.vec4(0.0, 0.0, 0.0, -1.0)
    cb.direction[slot] = d
    cb.meta[slot] = wp.vec2i(0, -1)
    return
  cb.ray0[slot] = wp.vec4(o[0], o[1], o[2], max_dist)
  cb.direction[slot] = d
  wf = (w & wp.static(WORLD_MASK)) | (wp.static(CL_FLAG_UNCULLED) << wp.static(FLAG_SHIFT))
  cb.meta[slot] = wp.vec2i(wf, -1)


@wp.kernel(enable_backward=False)
@concrete(geo=WavefrontGeo, mats=Materials)
def _reduce_freespace_kernel(
  geo: WavefrontGeo,
  mats: Materials,
  cb: ClosestBatch,
  ndir: int,
  max_dist: float,
  min_clearances: wp.array1d[wp.float32],
  # Out:
  clearance_out: wp.array1d[wp.float32],
  inside_out: wp.array1d[wp.bool],
  is_free_out: wp.array1d[wp.bool],
):
  """Reduces each candidate point's `ndir` unculled hits into `(clearance, inside, is_free)`."""
  m = wp.tid()
  base = m * ndir
  min_d = max_dist
  n_valid = int(0)
  n_hit = int(0)
  n_back = int(0)
  for k in range(ndir):
    slot = base + k
    r0 = cb.ray0[slot]
    if r0[3] > 0.0:
      n_valid += 1
      origin = wp.vec3(r0[0], r0[1], r0[2])
      direction = cb.direction[slot]
      worldid = cb.meta[slot][0] & wp.static(WORLD_MASK)
      h = decode_vis_hit(geo, mats, cb.vis, worldid, slot, origin, direction)
      if h.instance_id != -1:
        n_hit += 1
        if h.dist < min_d:
          min_d = h.dist
        if wp.dot(direction, h.normal) > 0.0:
          n_back += 1
  if n_valid == 0:
    clearance_out[m] = 0.0
    inside_out[m] = False
    is_free_out[m] = False
    return
  is_inside = n_hit > 0 and (2 * n_back >= n_hit)
  clearance_out[m] = wp.where(is_inside, 0.0, min_d)
  inside_out[m] = is_inside
  is_free_out[m] = (not is_inside) and wp.isfinite(min_clearances[m]) and (min_d >= min_clearances[m])


def _to_vec3_array(
  values: wp.array | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
  device: wp.Device,
  name: str,
) -> wp.array[wp.vec3, [int]]:
  """Converts a `(3,)` or `(N, 3)` input to a contiguous `(N,)` `wp.vec3` array on `device`."""
  if isinstance(values, wp.array):
    if values.dtype == wp.vec3 and values.ndim == 1:
      return values if wp.get_device(values.device) == device else wp.array(values, dtype=wp.vec3, device=device)
    if values.dtype == wp.float32 and values.ndim == 2 and values.shape[1] == 3:
      host = host_copy(values)
      return wp.array(np.ascontiguousarray(host, dtype=np.float32), dtype=wp.vec3, device=device)
    raise ValueError(f"{name}: expected (N,) vec3 or (N, 3) float32 array, got {values.dtype} {values.shape}")
  arr = np.asarray(values, dtype=np.float32)
  if arr.ndim == 1 and arr.shape[0] == 3:
    arr = arr.reshape(1, 3)
  if arr.ndim != 2 or arr.shape[1] != 3:
    raise ValueError(f"{name}: expected shape (3,) or (N, 3), got {arr.shape}")
  return wp.array(np.ascontiguousarray(arr), dtype=wp.vec3, device=device)


def _to_int_array(
  values: int | np.integer | wp.array | np.ndarray | Sequence[int] | None,
  n: int,
  default: int,
  device: wp.Device,
  name: str,
) -> wp.array[wp.int32, [int]]:
  """Converts a scalar, None, or `(N,)` int sequence/array to a `(N,)` int32 array on `device`."""
  if values is None:
    return wp.full(n, default, dtype=wp.int32, device=device)
  if isinstance(values, (int, np.integer)) and not isinstance(values, bool):
    return wp.full(n, int(np.asarray(values, dtype=np.int64).reshape(-1)[0]), dtype=wp.int32, device=device)
  if isinstance(values, wp.array):
    if values.ndim != 1 or values.shape[0] != n:
      raise ValueError(f"{name}: expected length {n}, got shape {values.shape}")
    if values.dtype == wp.int32 and wp.get_device(values.device) == device:
      return values
    return wp.array(host_copy(values).astype(np.int32), dtype=wp.int32, device=device)
  arr = np.asarray(values, dtype=np.int32)
  if arr.ndim == 0:
    return wp.full(n, int(arr), dtype=wp.int32, device=device)
  if arr.ndim != 1 or arr.shape[0] != n:
    raise ValueError(f"{name}: expected length {n}, got shape {arr.shape}")
  return wp.array(np.ascontiguousarray(arr), dtype=wp.int32, device=device)


def _to_float_array(
  values: float | int | np.floating | np.integer | wp.array | np.ndarray | Sequence[float] | None,
  n: int,
  default: float,
  device: wp.Device,
  name: str,
) -> wp.array[wp.float32, [int]]:
  """Converts a scalar, None, or `(N,)` float input to a `(N,)` float32 array on `device`."""
  if values is None:
    return wp.full(n, float(default), dtype=wp.float32, device=device)
  if isinstance(values, (int, float, np.integer, np.floating)) and not isinstance(values, bool):
    return wp.full(n, float(np.asarray(values, dtype=np.float64).reshape(-1)[0]), dtype=wp.float32, device=device)
  if isinstance(values, wp.array):
    if values.ndim != 1 or values.shape[0] != n:
      raise ValueError(f"{name}: expected length {n}, got shape {values.shape}")
    if values.dtype == wp.float32 and wp.get_device(values.device) == device:
      return values
    return wp.array(host_copy(values).astype(np.float32), dtype=wp.float32, device=device)
  arr = np.asarray(values, dtype=np.float32)
  if arr.ndim == 0:
    return wp.full(n, float(arr), dtype=wp.float32, device=device)
  if arr.ndim != 1 or arr.shape[0] != n:
    raise ValueError(f"{name}: expected length {n}, got shape {arr.shape}")
  return wp.array(np.ascontiguousarray(arr), dtype=wp.float32, device=device)


def _empty_hits(device: wp.Device) -> RayHits:
  """Zero-length `RayHits` on `device`."""
  return RayHits(
    hit=wp.zeros(0, dtype=wp.bool, device=device),
    instance_id=wp.zeros(0, dtype=wp.int32, device=device),
    dist=wp.zeros(0, dtype=wp.float32, device=device),
    position=wp.zeros(0, dtype=wp.vec3, device=device),
    normal=wp.zeros(0, dtype=wp.vec3, device=device),
    face_id=wp.zeros(0, dtype=wp.int32, device=device),
  )


def _trace_and_decode(
  wf: WavefrontRenderer,
  ctx: FrameContext,
  frame: Frame,
  cb: ClosestBatch,
  n: int,
) -> RayHits:
  """Traces `n` packed rays in `cb` via `wf.tracer.trace_closest_batch` and decodes `RayHits`."""
  from raywarp.core.trace.optix.wavefront import (  # noqa: PLC0415
    _materials_from_layered,
    _new_chunk,
    _set_count_kernel,
    _wavefront_trace_flags,
    build_wavefront_structs,
  )

  dev = wf.device
  if n <= 0:
    return _empty_hits(dev)
  geo, layered_mats, _lit, cams, _env, _out = build_wavefront_structs(ctx, frame, wf.scene)
  mats = _materials_from_layered(layered_mats)
  chunk = _new_chunk(dev)
  chunk.spp = 1
  chunk.trace_flags = _wavefront_trace_flags(ctx, wf.scene, centred=False, bake=False)
  wp.launch(_set_count_kernel, dim=1, inputs=[cb.count, n], device=dev)
  wf.tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, cb, max_count=n)
  hit_out = wp.empty(n, dtype=wp.bool, device=dev)
  inst_out = wp.empty(n, dtype=wp.int32, device=dev)
  dist_out = wp.empty(n, dtype=wp.float32, device=dev)
  pos_out = wp.empty(n, dtype=wp.vec3, device=dev)
  norm_out = wp.empty(n, dtype=wp.vec3, device=dev)
  face_out = wp.empty(n, dtype=wp.int32, device=dev)
  wp.launch(
    _decode_ray_hits_kernel,
    dim=n,
    inputs=[geo, mats, cb],
    outputs=[hit_out, inst_out, dist_out, pos_out, norm_out, face_out],
    device=dev,
  )
  return RayHits(
    hit=hit_out,
    instance_id=inst_out,
    dist=dist_out,
    position=pos_out,
    normal=norm_out,
    face_id=face_out,
  )


def probe_rays_batched(
  wf: WavefrontRenderer,
  ctx: FrameContext,
  frame: Frame,
  origins: wp.array | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
  directions: wp.array | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
  *,
  world_ids: int | np.integer | wp.array | np.ndarray | Sequence[int] | None = None,
  max_dist: float | wp.array | np.ndarray | Sequence[float] = DEFAULT_MAX_DIST,
  cull: bool = True,
) -> RayHits:
  """Traces a batch of arbitrary rays through `wf.tracer` with zero recompiles."""
  from raywarp.core.trace.optix.wavefront import _alloc_closest_batch  # noqa: PLC0415

  dev = wf.device
  o_arr = _to_vec3_array(origins, dev, "origins")
  d_arr = _to_vec3_array(directions, dev, "directions")
  n = int(o_arr.shape[0])
  if int(d_arr.shape[0]) != n:
    raise ValueError(f"origins ({n}) and directions ({d_arr.shape[0]}) must have the same length")
  if n == 0:
    return _empty_hits(dev)
  w_arr = _to_int_array(world_ids, n, 0, dev, "world_ids")
  m_arr = _to_float_array(max_dist, n, DEFAULT_MAX_DIST, dev, "max_dist")
  cb = _alloc_closest_batch(n, dev)
  rflags = 0 if cull else CL_FLAG_UNCULLED
  wp.launch(
    _pack_probe_rays_kernel,
    dim=n,
    inputs=[o_arr, d_arr, w_arr, m_arr, rflags, ctx.nworld],
    outputs=[cb],
    device=dev,
  )
  return _trace_and_decode(wf, ctx, frame, cb, n)


def pick_pixel_batched(
  wf: WavefrontRenderer,
  ctx: FrameContext,
  frame: Frame,
  px: int | np.integer | wp.array | np.ndarray | Sequence[int],
  py: int | np.integer | wp.array | np.ndarray | Sequence[int],
  *,
  camera: int | str | wp.array | np.ndarray | Sequence[int] = 0,
  world_ids: int | np.integer | wp.array | np.ndarray | Sequence[int] | None = None,
  camera_names: Sequence[str] = (),
) -> RayHits:
  """Traces batched primary camera rays for pixel coordinates `(px, py)` with zero recompiles."""
  from raywarp.core.trace.optix.wavefront import _alloc_closest_batch  # noqa: PLC0415

  dev = wf.device
  if isinstance(camera, str):
    if camera not in camera_names:
      raise ValueError(f"unknown camera {camera!r}; available: {list(camera_names)}")
    camera = camera_names.index(camera)

  def _len_of(v: object) -> int | None:
    if v is None or isinstance(v, (int, np.integer)):
      return None
    if isinstance(v, wp.array):
      return int(v.shape[0]) if v.ndim == 1 else 1
    arr = np.asarray(v)
    return int(arr.shape[0]) if arr.ndim == 1 else None

  lengths = [ln for ln in (_len_of(px), _len_of(py), _len_of(camera), _len_of(world_ids)) if ln is not None]
  if len(set(lengths)) > 1:
    raise ValueError(f"pick_pixel batch arguments must have matching lengths, got {lengths}")
  n = lengths[0] if lengths else 1
  if n == 0:
    return _empty_hits(dev)

  px_arr = _to_int_array(px, n, 0, dev, "px")
  py_arr = _to_int_array(py, n, 0, dev, "py")
  cam_arr = _to_int_array(camera, n, 0, dev, "camera")
  w_arr = _to_int_array(world_ids, n, 0, dev, "world_ids")
  cams = ctx.camera_struct(frame)
  cb = _alloc_closest_batch(n, dev)
  k_pack = _make_pick_pack_kernel(ctx.camera_model)
  wp.launch(
    k_pack,
    dim=n,
    inputs=[cams, px_arr, py_arr, cam_arr, w_arr, ctx.nworld],
    outputs=[cb],
    device=dev,
  )
  return _trace_and_decode(wf, ctx, frame, cb, n)


def sample_free_space_batched(
  wf: WavefrontRenderer,
  ctx: FrameContext,
  frame: Frame,
  centers: wp.array | np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
  *,
  bounds: tuple[Sequence[float], Sequence[float]] | None = None,
  count: int | None = None,
  seed: int = 0,
  world_ids: int | np.integer | wp.array | np.ndarray | Sequence[int] | None = None,
  n_directions: int = 26,
  clearance: float | wp.array | np.ndarray | Sequence[float] = 0.0,
  max_dist: float = DEFAULT_MAX_DIST,
) -> FreeSpaceSamples:
  """Evaluates obstacle clearance and inside-geometry status at batched 3D candidate points."""
  from raywarp.core.trace.optix.wavefront import (  # noqa: PLC0415
    _alloc_closest_batch,
    _materials_from_layered,
    _new_chunk,
    _set_count_kernel,
    _wavefront_trace_flags,
    build_wavefront_structs,
  )

  dev = wf.device
  if n_directions < 4:
    raise ValueError(f"n_directions must be >= 4, got {n_directions}")
  if max_dist <= 0.0 or not math.isfinite(max_dist):
    raise ValueError(f"max_dist must be positive and finite, got {max_dist}")
  if centers is None:
    if bounds is None or count is None or count < 1:
      raise ValueError("sample_free_space requires either `centers` or both `bounds=(lo, hi)` and `count >= 1`")
    lo = np.asarray(bounds[0], dtype=np.float64).reshape(3)
    hi = np.asarray(bounds[1], dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi)) and np.all(lo < hi)):
      raise ValueError(f"bounds must be finite (lo, hi) with lo < hi, got {bounds!r}")
    rng = np.random.default_rng(seed)
    pts_np = rng.uniform(lo, hi, size=(count, 3)).astype(np.float32)
    pts = wp.array(pts_np, dtype=wp.vec3, device=dev)
  else:
    pts = _to_vec3_array(centers, dev, "centers")
  m = int(pts.shape[0])
  if m == 0:
    return FreeSpaceSamples(
      points=pts,
      clearance=wp.zeros(0, dtype=wp.float32, device=dev),
      inside=wp.zeros(0, dtype=wp.bool, device=dev),
      is_free=wp.zeros(0, dtype=wp.bool, device=dev),
    )

  w_arr = _to_int_array(world_ids, m, 0, dev, "world_ids")
  c_arr = _to_float_array(clearance, m, 0.0, dev, "clearance")
  dirs = wp.array(fibonacci_sphere(n_directions), dtype=wp.vec3, device=dev)
  total_rays = m * n_directions
  cb = _alloc_closest_batch(total_rays, dev)
  wp.launch(
    _pack_freespace_rays_kernel,
    dim=(m, n_directions),
    inputs=[pts, w_arr, dirs, float(max_dist), ctx.nworld],
    outputs=[cb],
    device=dev,
  )
  geo, layered_mats, _lit, cams, _env, _out = build_wavefront_structs(ctx, frame, wf.scene)
  mats = _materials_from_layered(layered_mats)
  chunk = _new_chunk(dev)
  chunk.spp = 1
  chunk.trace_flags = _wavefront_trace_flags(ctx, wf.scene, centred=False, bake=False)
  wp.launch(_set_count_kernel, dim=1, inputs=[cb.count, total_rays], device=dev)
  wf.tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, cb, max_count=total_rays)

  clr_out = wp.empty(m, dtype=wp.float32, device=dev)
  in_out = wp.empty(m, dtype=wp.bool, device=dev)
  free_out = wp.empty(m, dtype=wp.bool, device=dev)
  wp.launch(
    _reduce_freespace_kernel,
    dim=m,
    inputs=[geo, mats, cb, n_directions, float(max_dist), c_arr],
    outputs=[clr_out, in_out, free_out],
    device=dev,
  )
  return FreeSpaceSamples(points=pts, clearance=clr_out, inside=in_out, is_free=free_out)


def nearest_owners_batched(  # noqa: PLR0913 (the query's tables and filters)
  wf: WavefrontRenderer,
  ctx: FrameContext,
  frame: Frame,
  ident: wp.array,
  role: wp.array,
  rank: wp.array,
  *,
  excluded: int,
  required: int | None,
  camera: int,
  world: int,
  max_dist: float,
) -> OwnerHits:
  """`Renderer.nearest_owners` on the frame's software scene structures (`wf.tracer`: a
  `SoftwareThinTracer`)."""
  dev = wf.device
  n = ctx.scene.ninstance + ctx.scene.deformables.count
  for name, table in (("ident", ident), ("role", role), ("rank", rank)):
    if (
      not isinstance(table, wp.array)
      or table.dtype != wp.int32
      or table.ndim != 1
      or table.shape[0] != n
      or not table.is_contiguous
      or wp.get_device(table.device) != dev
    ):
      raise ValueError(
        f"nearest_owners: {name} must be a contiguous int32 array of {n} entries (one per instance, then one per "
        f"deformable) on {dev}, got {getattr(table, 'dtype', type(table).__name__)} {getattr(table, 'shape', '')}"
      )
  if not 0 <= world < ctx.nworld:
    raise ValueError(f"nearest_owners: world {world} outside [0, {ctx.nworld})")
  cams = ctx.camera_struct(frame)
  if not 0 <= camera < cams.nrender:
    raise ValueError(f"nearest_owners: camera {camera} outside [0, {cams.nrender})")
  if not (max_dist > 0.0 and math.isfinite(max_dist)):
    raise ValueError(f"nearest_owners: max_dist must be positive and finite, got {max_dist}")
  width, height = (int(v) for v in ctx.cameras.sizes[camera])
  hits = OwnerHits(
    front_id=wp.zeros((height, width), dtype=wp.int32, device=dev),
    front_depth=wp.zeros((height, width), dtype=wp.float32, device=dev),
    front_distance=wp.zeros((height, width), dtype=wp.float32, device=dev),
    mover_id=wp.zeros((height, width), dtype=wp.int32, device=dev),
  )
  wf.tracer.trace_owners(
    ctx,
    frame,
    cams,
    camid=camera,
    worldid=world,
    tables=(ident, role, rank),
    excluded=int(excluded),
    required=None if required is None else int(required),
    max_dist=float(max_dist),
    out=tuple(hits),
  )
  return hits


@final
class FreeSpace:
  """Robotics free-space clearance & occupancy sampler bound to `Renderer` (`FreeSpace.sample`)."""

  def __init__(self, renderer: Renderer) -> None:
    """Binds a free-space sampler to `renderer`."""
    self._renderer = renderer

  def sample(
    self,
    centers: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    *,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    count: int | None = None,
    seed: int = 0,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    n_directions: int = 26,
    clearance: float | AnyDeviceArray | np.ndarray | Sequence[float] = 0.0,
    max_dist: float = DEFAULT_MAX_DIST,
    sim: object | None = None,
  ) -> FreeSpaceSamples:
    """Samples free-space clearance and inside-geometry status at candidate 3D points."""
    return self._renderer.sample_free_space(
      centers,
      bounds=bounds,
      count=count,
      seed=seed,
      world_ids=world_ids,
      n_directions=n_directions,
      clearance=clearance,
      max_dist=max_dist,
      sim=sim,
    )
