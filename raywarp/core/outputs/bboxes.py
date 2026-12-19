"""2D/3D bounding boxes, truncation and occlusion AOVs computed from the last render's outputs.

Opt-in (`Renderer.bounding_boxes`): zero compile-time impact on render kernels and zero overhead
when unused. Three graph-capturable GPU passes:

1. **Tight 2D BBoxes** (`_tight_bbox_runs` + `_finalize_tight`): run-coalesced atomic min/max
   over 32-pixel horizontal spans of `seg` or `semantic` (up to 32x fewer atomics) producing
   `bbox_2d_tight` (`[x_min, y_min, x_max, y_max]` in pixel-boundary coordinates `[0, W] x [0, H]`)
   and `visible_pixels`.
2. **3D OBBs & Loose 2D BBoxes** (`_world_obbs` + `_project_obbs`): uniform-scale-aware 3D OBBs
   in world and OpenCV camera frames (`x` right, `y` down, `z` forward), exact 3D near-plane edge
   clipping of all 12 OBB edges, Andrew's Monotone Chain 2D convex hull, and Sutherland-Hodgman
   viewport clipping producing `bbox_2d_loose`, `truncation` in `[0, 1]`, and `"projected_box"`
   occlusion.
3. **Exact Isolated Occlusion** (optional `occlusion="exact"`, `_exact_occlusion_rows` +
   `_finalize_exact`): isolated per-object raycast over `bbox_2d_loose` using analytic primitives
   and mesh BLASes for exact BOP / Replicator occlusion.

Supports multi-geom object `groups`, `active` world skipping (`world_skip`), and `out=` in-place
reuse for zero-allocation CUDA graph capture.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Final, Literal, final

import numpy as np
import warp as wp

from raywarp._base.types import ProjectionType, ShapeType
from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.kernels.abi.tables import instance_rgba, instance_visible
from raywarp.core.outputs import ground_truth
from raywarp.core.pipeline.worlds import sharing
from raywarp.core.trace.accel import meshes as accel_meshes
from raywarp.core.trace.accel import primitives
from raywarp.core.trace.rays import camera as cam_rays

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

  from raywarp.core.outputs.render_outputs import Buffers
  from raywarp.core.pipeline.cameras import CameraRig
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

type BBoxSource = Literal["seg", "semantic"]
type OcclusionMode = Literal["projected_box", "exact"]

# Horizontal pixel span per thread in Pass 1 (up to 32x fewer atomics on coherent masks).
_RUN_WIDTH: Final = 32
# Horizontal pixel span per thread in Pass 3 (`occlusion="exact"`) on CUDA so wide boxes
# parallelize across SMs instead of executing up to 1,920 serial BVH raycasts on one thread.
_EXACT_SPAN_CUDA: Final = 32
# Fixed local storage for clipped 2D polygons (distorted / fisheye OBB corners + edge midpoints
# <= 26 verts, +4 viewport clips <= 30).
_MAX_POLY: Final = 32
_PolyMat = wp.types.matrix(shape=(32, 2), dtype=wp.float32)
_CornerMat = wp.types.matrix(shape=(8, 3), dtype=wp.float32)
_Clip3DMat = wp.types.matrix(shape=(32, 3), dtype=wp.float32)
_SENTINEL_MAX: Final = 1 << 29
_FISHEYE_MAX_THETA: Final = float(wp.pi) - 1.0e-4

_camera_ray_distorted = cam_rays.make_camera_ray(distortion=True)


@wp.struct
class _GroupTable:
  """2D CSR table mapping `(world_row, obj)` to its member scene instance indices."""

  adr: wp.array2d[int]
  count: wp.array2d[int]
  members: wp.array1d[int]


@wp.struct
class _BlasTable:
  """Mesh and height-field BLAS ids for isolated per-object raycasting (`occlusion="exact"`)."""

  mesh_bvh: wp.array1d[wp.uint64]
  hfield_bvh: wp.array1d[wp.uint64]


@wp.func
def _flush_run(
  w: wp.int32,
  c: wp.int32,
  obj: wp.int32,
  x0: wp.int32,
  x1: wp.int32,
  y: wp.int32,
  count: wp.int32,
  min_x: wp.array3d[wp.int32],
  min_y: wp.array3d[wp.int32],
  max_x: wp.array3d[wp.int32],
  max_y: wp.array3d[wp.int32],
  vis: wp.array3d[wp.int32],
) -> None:
  """Updates atomic 2D tight bbox bounds and visible count for one horizontal pixel run."""
  wp.atomic_min(min_x, w, c, obj, x0)
  wp.atomic_max(max_x, w, c, obj, x1 + 1)
  wp.atomic_min(min_y, w, c, obj, y)
  wp.atomic_max(max_y, w, c, obj, y + 1)
  wp.atomic_add(vis, w, c, obj, count)


@wp.kernel
def _reset_tight(
  skip: wp.array1d[bool],
  min_x: wp.array3d[wp.int32],
  min_y: wp.array3d[wp.int32],
  max_x: wp.array3d[wp.int32],
  max_y: wp.array3d[wp.int32],
  vis: wp.array3d[wp.int32],
) -> None:
  """Resets Pass 1 atomic accumulators for active worlds only."""
  w, c, o = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  min_x[w, c, o] = wp.static(_SENTINEL_MAX)
  min_y[w, c, o] = wp.static(_SENTINEL_MAX)
  max_x[w, c, o] = 0
  max_y[w, c, o] = 0
  vis[w, c, o] = 0


@wp.kernel
def _tight_bbox_runs(
  # In:
  lens: wp.array1d[Lens],
  res: wp.array1d[wp.vec2i],
  label_img: wp.array2d[wp.int32],
  id_to_obj: wp.array2d[wp.int32],
  skip: wp.array1d[bool],
  n_spans_x: wp.int32,
  # Out:
  min_x: wp.array3d[wp.int32],
  min_y: wp.array3d[wp.int32],
  max_x: wp.array3d[wp.int32],
  max_y: wp.array3d[wp.int32],
  vis: wp.array3d[wp.int32],
) -> None:
  """Pass 1: coalesces 32-pixel horizontal runs before updating per-object atomic tight bounds."""
  w, c, span_idx = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  width = res[c][0]
  height = res[c][1]
  y = span_idx // n_spans_x
  sx = span_idx - y * n_spans_x
  x_start = sx * wp.static(_RUN_WIDTH)
  if y >= height or x_start >= width:
    return
  x_end = wp.min(x_start + wp.static(_RUN_WIDTH), width)
  row_base = lens[c].adr + y * width
  lut_row = w % id_to_obj.shape[0]
  n_map = id_to_obj.shape[1]

  cur_obj = wp.int32(-1)
  run_x0 = wp.int32(0)
  run_x1 = wp.int32(0)
  run_cnt = wp.int32(0)
  for x in range(x_start, x_end):
    raw_id = label_img[w, row_base + x]
    obj = id_to_obj[lut_row, raw_id] if (raw_id >= 0 and raw_id < n_map) else wp.int32(-1)
    if obj == cur_obj:
      if obj >= 0:
        run_x1 = x
        run_cnt += 1
    else:
      if cur_obj >= 0:
        _flush_run(w, c, cur_obj, run_x0, run_x1, y, run_cnt, min_x, min_y, max_x, max_y, vis)
      cur_obj = obj
      run_x0 = x
      run_x1 = x
      run_cnt = 1 if obj >= 0 else 0
  if cur_obj >= 0:
    _flush_run(w, c, cur_obj, run_x0, run_x1, y, run_cnt, min_x, min_y, max_x, max_y, vis)


@wp.kernel
def _finalize_tight(
  skip: wp.array1d[bool],
  min_x: wp.array3d[wp.int32],
  min_y: wp.array3d[wp.int32],
  max_x: wp.array3d[wp.int32],
  max_y: wp.array3d[wp.int32],
  vis: wp.array3d[wp.int32],
  bbox_tight: wp.array3d[wp.vec4],
) -> None:
  """Writes final float `[x_min, y_min, x_max, y_max]` tight 2D bboxes (zero when invisible)."""
  w, c, o = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  if vis[w, c, o] <= 0:
    bbox_tight[w, c, o] = wp.vec4(0.0)
  else:
    bbox_tight[w, c, o] = wp.vec4(float(min_x[w, c, o]), float(min_y[w, c, o]), float(max_x[w, c, o]), float(max_y[w, c, o]))


@wp.func
def _orthonormal_frame(rot: wp.mat33) -> tuple[wp.mat33, wp.float32]:
  """Decomposes a uniformly scaled rotation `s * R` into `(R, s)`."""
  s = wp.length(wp.vec3(rot[0, 0], rot[1, 0], rot[2, 0]))
  inv_s = 1.0 / wp.max(s, 1.0e-12)
  return rot * inv_s, s


@wp.func
def _instance_shown(inst: ground_truth.Instances, w: wp.int32, k: wp.int32) -> bool:
  """Whether instance `k` is visible (not hidden by `instance.visible == 0` or alpha 0) in `w`."""
  if not instance_visible(inst.visible_slot, inst.visible, w, k):
    return False
  rgba, _ = instance_rgba(
    inst.color_rule, inst.instance_material, inst.instance_color, inst.material_base_color, w, k
  )
  return rgba[3] > 0.0


@wp.kernel
def _world_obbs(
  inst: ground_truth.Instances,
  groups: _GroupTable,
  skip: wp.array1d[bool],
  center_out: wp.array2d[wp.vec3],
  rot_out: wp.array2d[wp.mat33],
  extents_out: wp.array2d[wp.vec3],
) -> None:
  """Pass 2a: computes uniform-scale-aware world-space 3D OBBs for each tracked object / group."""
  w, o = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  rw = w % groups.adr.shape[0]
  start = groups.adr[rw, o]
  end = start + groups.count[rw, o]
  if start >= end:
    center_out[w, o] = wp.vec3(0.0)
    rot_out[w, o] = wp.identity(3, dtype=float)
    extents_out[w, o] = wp.vec3(0.0)
    return
  first_idx = int(-1)
  n_shown = int(0)
  for idx in range(start, end):
    if _instance_shown(inst, w, groups.members[idx]):
      if first_idx < 0:
        first_idx = idx
      n_shown += 1
  if n_shown == 0:
    center_out[w, o] = wp.vec3(0.0)
    rot_out[w, o] = wp.identity(3, dtype=float)
    extents_out[w, o] = wp.vec3(0.0)
    return
  k0 = groups.members[first_idx]
  p0, r0_raw = ground_truth._pose(inst, w, k0)
  r0, s0 = _orthonormal_frame(r0_raw)
  if n_shown == 1:
    lo, hi = ground_truth._local_box(inst, w, k0)
    center_out[w, o] = p0 + r0_raw @ (0.5 * (lo + hi))
    rot_out[w, o] = r0
    extents_out[w, o] = (hi - lo) * s0
    return

  r0_t = wp.transpose(r0)
  g_min = wp.vec3(1.0e30)
  g_max = wp.vec3(-1.0e30)
  for idx in range(start, end):
    k = groups.members[idx]
    if not _instance_shown(inst, w, k):
      continue
    pk, rk_raw = ground_truth._pose(inst, w, k)
    lo, hi = ground_truth._local_box(inst, w, k)
    for ci in range(8):
      cx = lo[0] if (ci & 1) == 0 else hi[0]
      cy = lo[1] if (ci & 2) == 0 else hi[1]
      cz = lo[2] if (ci & 4) == 0 else hi[2]
      pw = pk + rk_raw @ wp.vec3(cx, cy, cz)
      pl = r0_t @ (pw - p0)
      g_min = wp.min(g_min, pl)
      g_max = wp.max(g_max, pl)
  center_out[w, o] = p0 + r0 @ (0.5 * (g_min + g_max))
  rot_out[w, o] = r0
  extents_out[w, o] = wp.max(g_max - g_min, wp.vec3(0.0))


@wp.func
def _cross2d(ax: wp.float32, ay: wp.float32, bx: wp.float32, by: wp.float32, cx: wp.float32, cy: wp.float32) -> wp.float32:
  """2D cross product `(B - A) x (C - A)`."""
  return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


@wp.func
def _poly_area(pts: _PolyMat, n: wp.int32) -> wp.float32:
  """Unsigned shoelace area of an `n`-vertex 2D polygon."""
  if n < 3:
    return wp.float32(0.0)
  acc = wp.float32(0.0)
  for i in range(n):
    j = (i + 1) % n
    acc += pts[i, 0] * pts[j, 1] - pts[j, 0] * pts[i, 1]
  return 0.5 * wp.abs(acc)


@wp.func
def _convex_hull(pts: _PolyMat, n: wp.int32) -> tuple[_PolyMat, wp.int32]:
  """Andrew's Monotone Chain 2D convex hull over `n <= 16` points."""
  # Insertion sort lexicographically by (x, y).
  for i in range(1, n):
    kx = pts[i, 0]
    ky = pts[i, 1]
    j = i - 1
    while j >= 0 and (pts[j, 0] > kx or (pts[j, 0] == kx and pts[j, 1] > ky)):
      pts[j + 1, 0] = pts[j, 0]
      pts[j + 1, 1] = pts[j, 1]
      j -= 1
    pts[j + 1, 0] = kx
    pts[j + 1, 1] = ky

  hull = _PolyMat()
  k = wp.int32(0)
  # Lower hull.
  for i in range(n):
    px = pts[i, 0]
    py = pts[i, 1]
    while k >= 2 and _cross2d(hull[k - 2, 0], hull[k - 2, 1], hull[k - 1, 0], hull[k - 1, 1], px, py) <= 0.0:
      k -= 1
    if k < wp.static(_MAX_POLY):
      hull[k, 0] = px
      hull[k, 1] = py
      k += 1
  # Upper hull.
  t = k + 1
  for rev in range(n - 1):
    i = n - 2 - rev
    px = pts[i, 0]
    py = pts[i, 1]
    while k >= t and _cross2d(hull[k - 2, 0], hull[k - 2, 1], hull[k - 1, 0], hull[k - 1, 1], px, py) <= 0.0:
      k -= 1
    if k < wp.static(_MAX_POLY):
      hull[k, 0] = px
      hull[k, 1] = py
      k += 1
  nhull = wp.max(k - 1, 0) if n > 1 else n
  return hull, nhull


@wp.func
def _clip_edge(
  pts: _PolyMat,
  n: wp.int32,
  axis: wp.int32,
  bound: wp.float32,
  keep_ge: wp.int32,
) -> tuple[_PolyMat, wp.int32]:
  """Sutherland-Hodgman polygon clip against one axis-aligned viewport half-plane."""
  out = _PolyMat()
  m = wp.int32(0)
  if n <= 0:
    return out, 0
  for i in range(n):
    j = (i + 1) % n
    ax, ay = pts[i, 0], pts[i, 1]
    bx, by = pts[j, 0], pts[j, 1]
    va = ax if axis == 0 else ay
    vb = bx if axis == 0 else by
    in_a = (va >= bound) if keep_ge != 0 else (va <= bound)
    in_b = (vb >= bound) if keep_ge != 0 else (vb <= bound)
    if in_a and in_b:
      if m < wp.static(_MAX_POLY):
        out[m, 0] = bx
        out[m, 1] = by
        m += 1
    elif in_a and not in_b:
      t = (bound - va) / wp.where(wp.abs(vb - va) > 1.0e-12, vb - va, 1.0e-12)
      if m < wp.static(_MAX_POLY):
        out[m, 0] = ax + (bx - ax) * t
        out[m, 1] = ay + (by - ay) * t
        m += 1
    elif not in_a and in_b:
      t = (bound - va) / wp.where(wp.abs(vb - va) > 1.0e-12, vb - va, 1.0e-12)
      if m < wp.static(_MAX_POLY):
        out[m, 0] = ax + (bx - ax) * t
        out[m, 1] = ay + (by - ay) * t
        m += 1
      if m < wp.static(_MAX_POLY):
        out[m, 0] = bx
        out[m, 1] = by
        m += 1
  return out, m


@wp.func
def _clip_box_edges_near(corners: _CornerMat, z_clip: wp.float32, add_midpoints: wp.int32) -> tuple[_Clip3DMat, wp.int32]:
  """Clips the 8 OBB corners and 12 edges against the OpenCV near plane `z >= z_clip`.

  When `add_midpoints != 0` (distorted lenses), also appends each surviving clipped edge midpoint
  so curved distortion silhouettes are enclosed by the 2D hull.
  """
  pts3 = _Clip3DMat()
  n = wp.int32(0)
  for i in range(8):
    if corners[i, 2] >= z_clip:
      pts3[n, 0] = corners[i, 0]
      pts3[n, 1] = corners[i, 1]
      pts3[n, 2] = corners[i, 2]
      n += 1
  # Test the 12 edges (pairs differing by a single bit: 1, 2, or 4).
  for i in range(8):
    for bit_idx in range(3):
      bit = 1 << bit_idx
      if (i & bit) == 0:
        j = i | bit
        za = corners[i, 2]
        zb = corners[j, 2]
        in_a = za >= z_clip
        in_b = zb >= z_clip
        if in_a != in_b:
          t = (z_clip - za) / (zb - za)
          cx = corners[i, 0] + (corners[j, 0] - corners[i, 0]) * t
          cy = corners[i, 1] + (corners[j, 1] - corners[i, 1]) * t
          if n < wp.static(_MAX_POLY):
            pts3[n, 0] = cx
            pts3[n, 1] = cy
            pts3[n, 2] = z_clip
            n += 1
          if add_midpoints != 0 and n < wp.static(_MAX_POLY):
            k = i if in_a else j
            pts3[n, 0] = 0.5 * (corners[k, 0] + cx)
            pts3[n, 1] = 0.5 * (corners[k, 1] + cy)
            pts3[n, 2] = 0.5 * (corners[k, 2] + z_clip)
            n += 1
        elif in_a and in_b and add_midpoints != 0 and n < wp.static(_MAX_POLY):
          pts3[n, 0] = 0.5 * (corners[i, 0] + corners[j, 0])
          pts3[n, 1] = 0.5 * (corners[i, 1] + corners[j, 1])
          pts3[n, 2] = 0.5 * (za + zb)
          n += 1
  return pts3, n


@wp.func
def _project_fisheye_point(
  pix: cam_rays.Pixel,
  window: wp.vec4,
  px3: wp.float32,
  py3: wp.float32,
  pz3: wp.float32,
) -> tuple[wp.vec2, wp.float32, bool]:
  """Projects one OpenCV camera-frame 3D point through a fisheye or f-theta lens."""
  p_cam = wp.vec3(px3, -py3, -pz3)
  if wp.length(p_cam) <= 1.0e-6:
    return wp.vec2(0.0, 0.0), wp.float32(0.0), False
  r_xy = wp.sqrt(p_cam[0] * p_cam[0] + p_cam[1] * p_cam[1])
  theta = wp.atan2(r_xy, -p_cam[2])
  if theta >= wp.static(_FISHEYE_MAX_THETA):
    return wp.vec2(0.0, 0.0), wp.float32(0.0), False
  uv, ok = cam_rays.project(pix, window, p_cam)
  if not ok or not wp.isfinite(uv[0]) or not wp.isfinite(uv[1]):
    return wp.vec2(0.0, 0.0), wp.float32(0.0), False
  if pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    proj, ds_ok = cam_rays.double_sphere_project(pix.distortion[0], pix.distortion[1], p_cam)
    if not ds_ok:
      return wp.vec2(0.0, 0.0), wp.float32(0.0), False
    td = wp.length(proj)
  elif pix.lens.projection == wp.static(int(ProjectionType.FTHETA)):
    r_d, td_ok = cam_rays.ftheta_project_radius(pix.distortion, theta)
    if not td_ok:
      return wp.vec2(0.0, 0.0), wp.float32(0.0), False
    xd = wp.float32(0.0)
    yd_down = wp.float32(0.0)
    if r_xy > 0.0:
      s = r_d / r_xy
      xd = p_cam[0] * s
      yd_down = -p_cam[1] * s
    img = cam_rays.ftheta_linear_fwd(pix.distortion, xd, yd_down)
    td = wp.length(img)
  else:
    td = cam_rays.fisheye_theta_d(pix.distortion, theta)
  return uv, td, True


@wp.func
def _project_fisheye_corners(
  pix: cam_rays.Pixel,
  window: wp.vec4,
  corners: _CornerMat,
) -> tuple[_PolyMat, wp.int32]:
  """Projects OBB corners and edge midpoints through a fisheye lens."""
  pts2 = _PolyMat()
  n2 = wp.int32(0)
  max_wx = wp.max(wp.abs(window[0]), wp.abs(window[1]))
  max_wy = wp.max(wp.abs(window[2]), wp.abs(window[3]))
  max_td = wp.sqrt(max_wx * max_wx + max_wy * max_wy)
  all_behind = wp.int32(1)
  any_in_view = wp.int32(0)
  for ci in range(8):
    if corners[ci, 2] > 0.0:
      all_behind = wp.int32(0)
    uv, td, ok = _project_fisheye_point(pix, window, corners[ci, 0], corners[ci, 1], corners[ci, 2])
    if ok:
      if td <= max_td:
        any_in_view = wp.int32(1)
      if n2 < wp.static(_MAX_POLY):
        pts2[n2, 0] = uv[0]
        pts2[n2, 1] = uv[1]
        n2 += 1
  if all_behind != 0 and any_in_view == 0:
    return pts2, wp.int32(0)
  for i in range(8):
    for bit_idx in range(3):
      bit = 1 << bit_idx
      if (i & bit) == 0:
        j = i | bit
        mx = 0.5 * (corners[i, 0] + corners[j, 0])
        my = 0.5 * (corners[i, 1] + corners[j, 1])
        mz = 0.5 * (corners[i, 2] + corners[j, 2])
        uv, _td, ok = _project_fisheye_point(pix, window, mx, my, mz)
        if ok and n2 < wp.static(_MAX_POLY):
          pts2[n2, 0] = uv[0]
          pts2[n2, 1] = uv[1]
          n2 += 1
  return pts2, n2


@wp.func
def _project_corners_2d(
  pix: cam_rays.Pixel,
  window: wp.vec4,
  corners: _CornerMat,
) -> tuple[_PolyMat, wp.int32]:
  """Projects OBB corners (and edge midpoints for fisheye/distorted lenses) to pixel 2D."""
  lens = pix.lens
  is_ortho = lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
  if (
    lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or lens.projection == wp.static(int(ProjectionType.FTHETA))
    or lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
  ):
    return _project_fisheye_corners(pix, window, corners)
  pts2 = _PolyMat()
  n2 = wp.int32(0)

  has_dist = (not is_ortho) and wp.length_sq(pix.distortion) != 0.0
  z_clip = wp.float32(-1.0e10) if is_ortho else wp.max(lens.znear, wp.float32(1.0e-4))
  pts3, n3 = _clip_box_edges_near(corners, z_clip, wp.int32(1) if has_dist else wp.int32(0))
  for i in range(n3):
    px3 = pts3[i, 0]
    py3 = pts3[i, 1]
    pz3 = pts3[i, 2]
    p_cam = wp.vec3(px3, -py3, -pz3)
    if has_dist:
      inv_z = 1.0 / wp.max(pz3, wp.float32(1.0e-6))
      xn = px3 * inv_z
      yn = py3 * inv_z
      rad = cam_rays.radial_terms(pix.distortion, xn * xn + yn * yn)
      if rad[0] * rad[1] > 0.0:
        uv, _ok = cam_rays.project(pix, window, p_cam)
      else:
        plane = cam_rays.image_plane(lens)
        uv = cam_rays.window_pixel(pix, window, xn * plane, -yn * plane)
    else:
      uv, _ok = cam_rays.project(pix, window, p_cam)
    if wp.isfinite(uv[0]) and wp.isfinite(uv[1]) and n2 < wp.static(_MAX_POLY):
      pts2[n2, 0] = uv[0]
      pts2[n2, 1] = uv[1]
      n2 += 1
  return pts2, n2


@wp.kernel
def _project_obbs(  # noqa: PLR0913, PLR0915  # single pass computing cam OBBs, loose 2D bbox & truncation
  # In:
  views: ground_truth.Views,
  center_world: wp.array2d[wp.vec3],
  rot_world: wp.array2d[wp.mat33],
  extents: wp.array2d[wp.vec3],
  vis: wp.array3d[wp.int32],
  skip: wp.array1d[bool],
  # Out:
  center_cam_out: wp.array3d[wp.vec3],
  rot_cam_out: wp.array3d[wp.mat33],
  bbox_loose_out: wp.array3d[wp.vec4],
  truncation_out: wp.array3d[wp.float32],
  unocc_out: wp.array3d[wp.int32],
  occlusion_out: wp.array3d[wp.float32],
) -> None:
  """Pass 2b: OpenCV camera OBBs, near-plane-clipped loose 2D bboxes, truncation & box occlusion."""
  w, c, o = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  cam_pos = views.pos[w % views.pos.shape[0], c]
  cam_rot = views.rot[w % views.rot.shape[0], c]
  cam_rot_t = wp.transpose(cam_rot)
  cw = center_world[w, o]
  rw = rot_world[w, o]
  ext = extents[w, o]

  # Convert world OBB to OpenCV camera frame (x right, y down, z forward).
  dc = cam_rot_t @ (cw - cam_pos)
  c_cv = wp.vec3(dc[0], -dc[1], -dc[2])
  rm = cam_rot_t @ rw
  r_cv = wp.mat33(
    rm[0, 0], rm[0, 1], rm[0, 2],
    -rm[1, 0], -rm[1, 1], -rm[1, 2],
    -rm[2, 0], -rm[2, 1], -rm[2, 2],
  )  # fmt: skip
  center_cam_out[w, c, o] = c_cv
  rot_cam_out[w, c, o] = r_cv

  # Build the 8 OBB corners in OpenCV camera frame.
  half = 0.5 * ext
  corners = _CornerMat()
  for ci in range(8):
    sx = -half[0] if (ci & 1) == 0 else half[0]
    sy = -half[1] if (ci & 2) == 0 else half[1]
    sz = -half[2] if (ci & 4) == 0 else half[2]
    p = c_cv + r_cv @ wp.vec3(sx, sy, sz)
    corners[ci, 0] = p[0]
    corners[ci, 1] = p[1]
    corners[ci, 2] = p[2]

  lens = views.lens[c]
  res = views.res[c]
  pix = cam_rays.Pixel()
  pix.width = res[0]
  pix.height = res[1]
  pix.lens = lens
  pix.fovy = views.fovy[w % views.fovy.shape[0], c]
  pix.intrinsics = views.intrinsics[w % views.intrinsics.shape[0], c]
  pix.distortion = views.distortion[w % views.distortion.shape[0], c]
  window = cam_rays.frustum(pix)

  pts2, n2 = _project_corners_2d(pix, window, corners)
  if n2 < 1:
    bbox_loose_out[w, c, o] = wp.vec4(0.0)
    truncation_out[w, c, o] = wp.float32(1.0)
    unocc_out[w, c, o] = 0
    occlusion_out[w, c, o] = wp.float32(1.0) if vis[w, c, o] <= 0 else wp.float32(0.0)
    return

  hull, nhull = _convex_hull(pts2, n2)
  area_full = _poly_area(hull, nhull)
  wf = float(res[0])
  hf = float(res[1])
  poly, npoly = _clip_edge(hull, nhull, 0, wp.float32(0.0), 1)
  poly, npoly = _clip_edge(poly, npoly, 0, wf, 0)
  poly, npoly = _clip_edge(poly, npoly, 1, wp.float32(0.0), 1)
  poly, npoly = _clip_edge(poly, npoly, 1, hf, 0)
  area_clip = _poly_area(poly, npoly)

  if npoly < 1 or area_clip <= 1.0e-6:
    bbox_loose_out[w, c, o] = wp.vec4(0.0)
    truncation_out[w, c, o] = wp.float32(1.0)
    unocc_out[w, c, o] = 0
    occlusion_out[w, c, o] = wp.float32(1.0) if vis[w, c, o] <= 0 else wp.float32(0.0)
    return

  bx0 = wf
  by0 = hf
  bx1 = wp.float32(0.0)
  by1 = wp.float32(0.0)
  for i in range(npoly):
    bx0 = wp.min(bx0, poly[i, 0])
    by0 = wp.min(by0, poly[i, 1])
    bx1 = wp.max(bx1, poly[i, 0])
    by1 = wp.max(by1, poly[i, 1])
  bbox_loose_out[w, c, o] = wp.vec4(
    wp.clamp(bx0, 0.0, wf), wp.clamp(by0, 0.0, hf), wp.clamp(bx1, 0.0, wf), wp.clamp(by1, 0.0, hf)
  )
  truncation_out[w, c, o] = wp.clamp(1.0 - area_clip / wp.max(area_full, wp.float32(1.0e-6)), 0.0, 1.0)
  unocc = wp.max(int(wp.rint(area_clip)), 1)
  unocc_out[w, c, o] = unocc
  occlusion_out[w, c, o] = wp.clamp(1.0 - float(vis[w, c, o]) / float(unocc), 0.0, 1.0)


@wp.func
def _hit_prepared_instance(
  shape: wp.int32,
  pos: wp.vec3,
  rot: wp.mat33,
  r_unit: wp.mat33,
  scale: wp.float32,
  size: wp.vec3,
  mesh_idx: wp.int32,
  blas: _BlasTable,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: wp.float32,
) -> bool:
  """Isolated ray intersection against a pre-unpacked instance (pose/size hoisted per span)."""
  t = wp.float32(-1.0)
  if shape == wp.static(int(ShapeType.SPHERE)):
    r = size[0] * scale
    t, _n = primitives.ray_sphere(pos, r * r, origin, direction)
  elif shape == wp.static(int(ShapeType.BOX)):
    t, _n = primitives.ray_box(pos, r_unit, size * scale, origin, direction)
  elif shape == wp.static(int(ShapeType.CAPSULE)):
    t, _n = primitives.ray_capsule(pos, r_unit, size * scale, origin, direction)
  elif shape == wp.static(int(ShapeType.CYLINDER)):
    t, _n = primitives.ray_cylinder(pos, r_unit, size * scale, origin, direction)
  elif shape == wp.static(int(ShapeType.ELLIPSOID)):
    t, _n = primitives.ray_ellipsoid(pos, r_unit, size * scale, origin, direction)
  elif shape == wp.static(int(ShapeType.PLANE)):
    t, _n = primitives.ray_plane(pos, r_unit, size, origin, direction)
  elif shape == wp.static(int(ShapeType.MESH)) or shape == wp.static(int(ShapeType.SDF)):
    if mesh_idx >= 0 and mesh_idx < blas.mesh_bvh.shape[0]:
      bvh_id = blas.mesh_bvh[mesh_idx]
      if bvh_id != wp.uint64(0):
        lpnt, lvec = accel_meshes.mesh_ray(pos, rot, origin, direction)
        q = wp.mesh_query_ray(bvh_id, lpnt, lvec, max_dist)
        if q.result and q.t >= 0.0 and q.t <= max_dist:
          return True
    return False
  elif shape == wp.static(int(ShapeType.HFIELD)):
    if mesh_idx >= 0 and mesh_idx < blas.hfield_bvh.shape[0]:
      bvh_id = blas.hfield_bvh[mesh_idx]
      if bvh_id != wp.uint64(0):
        lpnt, lvec = accel_meshes.mesh_ray(pos, rot, origin, direction)
        q = wp.mesh_query_ray(bvh_id, lpnt, lvec, max_dist)
        if q.result and q.t >= 0.0 and q.t <= max_dist:
          return True
    return False
  return t >= 0.0 and t <= max_dist


@wp.func
def _hit_single_instance(
  inst: ground_truth.Instances,
  blas: _BlasTable,
  w: wp.int32,
  k: wp.int32,
  origin: wp.vec3,
  direction: wp.vec3,
  max_dist: wp.float32,
) -> bool:
  """Isolated ray intersection against a single scene instance `k` (analytic shape or BLAS mesh)."""
  if not _instance_shown(inst, w, k):
    return False
  shape = inst.shape[k]
  pos, rot = ground_truth._pose(inst, w, k)
  r_unit, scale = _orthonormal_frame(rot)
  size = inst.size[w % inst.size.shape[0], k]
  mesh_idx = inst.mesh[w % inst.mesh.shape[0], k]
  return _hit_prepared_instance(shape, pos, rot, r_unit, scale, size, mesh_idx, blas, origin, direction, max_dist)


@wp.kernel
def _reset_unocc(skip: wp.array1d[bool], unocc: wp.array3d[wp.int32]) -> None:
  """Zeroes exact unoccluded pixel counters for active worlds."""
  w, c, o = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  unocc[w, c, o] = 0


@wp.func
def _trace_exact_span_single(
  pix: cam_rays.Pixel,
  inst: ground_truth.Instances,
  blas: _BlasTable,
  w: wp.int32,
  k0: wp.int32,
  px0: wp.int32,
  px1: wp.int32,
  width: wp.int32,
) -> wp.int32:
  """Traces one horizontal pixel span `[px0, px1)` against a single hoisted instance `k0`."""
  if not _instance_shown(inst, w, k0):
    return wp.int32(0)
  shape0 = inst.shape[k0]
  pos0, rot0 = ground_truth._pose(inst, w, k0)
  r_unit0, scale0 = _orthonormal_frame(rot0)
  size0 = inst.size[w % inst.size.shape[0], k0]
  mesh0 = inst.mesh[w % inst.mesh.shape[0], k0]
  hits = wp.int32(0)
  p = pix
  for px in range(px0, px1):
    p.px = px
    p.pixelid = p.py * width + px
    origin, direction, max_dist, _ = _camera_ray_distorted(p, 1, 0, 0)
    if max_dist <= 0.0:
      continue
    if _hit_prepared_instance(shape0, pos0, rot0, r_unit0, scale0, size0, mesh0, blas, origin, direction, max_dist):
      hits += 1
  return hits


@wp.func
def _trace_exact_span_group(
  pix: cam_rays.Pixel,
  inst: ground_truth.Instances,
  groups: _GroupTable,
  blas: _BlasTable,
  w: wp.int32,
  start: wp.int32,
  end: wp.int32,
  px0: wp.int32,
  px1: wp.int32,
  width: wp.int32,
) -> wp.int32:
  """Traces one horizontal pixel span `[px0, px1)` against a multi-instance group `[start, end)`."""
  hits = wp.int32(0)
  p = pix
  for px in range(px0, px1):
    p.px = px
    p.pixelid = p.py * width + px
    origin, direction, max_dist, _ = _camera_ray_distorted(p, 1, 0, 0)
    if max_dist <= 0.0:
      continue
    for idx in range(start, end):
      if _hit_single_instance(inst, blas, w, groups.members[idx], origin, direction, max_dist):
        hits += 1
        break
  return hits


@wp.kernel
def _exact_occlusion_rows(  # noqa: PLR0913  # isolated per-object span raycast inputs
  # In:
  views: ground_truth.Views,
  inst: ground_truth.Instances,
  groups: _GroupTable,
  blas: _BlasTable,
  bbox_loose: wp.array3d[wp.vec4],
  skip: wp.array1d[bool],
  ncam: wp.int32,
  nobj: wp.int32,
  n_spans_x: wp.int32,
  span_width: wp.int32,
  # Out:
  unocc_out: wp.array3d[wp.int32],
) -> None:
  """Pass 3: isolated per-object raycast over horizontal pixel spans inside `bbox_2d_loose`."""
  flat_obj, span_idx = wp.tid()
  o = flat_obj % nobj
  tmp = flat_obj // nobj
  c = tmp % ncam
  w = tmp // ncam
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  box = bbox_loose[w, c, o]
  if box[2] <= box[0] or box[3] <= box[1]:
    return
  res = views.res[c]
  py = span_idx // n_spans_x
  sx = span_idx - py * n_spans_x
  iy0 = wp.max(int(wp.floor(box[1])), 0)
  iy1 = wp.min(int(wp.ceil(box[3])), res[1])
  if py < iy0 or py >= iy1:
    return
  ix0 = wp.max(int(wp.floor(box[0])), 0)
  ix1 = wp.min(int(wp.ceil(box[2])), res[0])
  px0 = wp.max(ix0, sx * span_width)
  px1 = wp.min(ix1, (sx + 1) * span_width)
  if px0 >= px1:
    return

  rw = w % groups.adr.shape[0]
  start = groups.adr[rw, o]
  end = start + groups.count[rw, o]
  if start >= end:
    return

  pix = cam_rays.Pixel()
  pix.camid = c
  pix.worldid = w
  pix.width = res[0]
  pix.height = res[1]
  pix.py = py
  pix.lens = views.lens[c]
  pix.lens.aperture_radius = wp.float32(0.0)
  pix.fovy = views.fovy[w % views.fovy.shape[0], c]
  pix.intrinsics = views.intrinsics[w % views.intrinsics.shape[0], c]
  pix.distortion = views.distortion[w % views.distortion.shape[0], c]
  pix.pos = views.pos[w % views.pos.shape[0], c]
  pix.rot = views.rot[w % views.rot.shape[0], c]

  if end - start == 1:
    row_hits = _trace_exact_span_single(pix, inst, blas, w, groups.members[start], px0, px1, res[0])
  else:
    row_hits = _trace_exact_span_group(pix, inst, groups, blas, w, start, end, px0, px1, res[0])
  if row_hits > 0:
    wp.atomic_add(unocc_out, w, c, o, row_hits)


@wp.kernel
def _finalize_exact(
  skip: wp.array1d[bool],
  vis: wp.array3d[wp.int32],
  unocc: wp.array3d[wp.int32],
  occlusion_out: wp.array3d[wp.float32],
) -> None:
  """Computes exact occlusion `1 - visible_pixels / unoccluded_pixels` in `[0, 1]`."""
  w, c, o = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  u = unocc[w, c, o]
  v = vis[w, c, o]
  if u <= 0:
    occlusion_out[w, c, o] = wp.float32(1.0) if v <= 0 else wp.float32(0.0)
  else:
    occlusion_out[w, c, o] = wp.clamp(1.0 - float(v) / float(u), 0.0, 1.0)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class BoundingBoxes[NWorld: IntVar, NCam: IntVar]:
  """2D/3D bounding boxes, truncation and occlusion AOVs (`Renderer.bounding_boxes`).

  Attributes:
    object_ids: tracked object ids along the `nobj` axis (segment ids, semantic class ids, or
      group indices).
    group_names: group labels when `groups` was passed as a mapping (else None).
    bbox_2d_tight: `(nworld, ncam, nobj)` vec4 `[x_min, y_min, x_max, y_max]` from visible pixels.
    bbox_2d_loose: `(nworld, ncam, nobj)` vec4 `[x_min, y_min, x_max, y_max]` from near-plane and
      viewport-clipped 3D OBB projection.
    visible_pixels: `(nworld, ncam, nobj)` int32 visible pixel count.
    unoccluded_pixels: `(nworld, ncam, nobj)` int32 unoccluded pixel count (clipped hull area for
      `"projected_box"`, isolated raycast hit count for `"exact"`).
    occlusion: `(nworld, ncam, nobj)` float32 occlusion fraction in `[0, 1]`.
    truncation: `(nworld, ncam, nobj)` float32 frustum truncation fraction in `[0, 1]`.
    obb_center_world: `(nworld, nobj)` vec3 3D OBB center in world coordinates [m].
    obb_rot_world: `(nworld, nobj)` mat33 3D OBB orthonormal orientation in world coordinates.
    obb_extents: `(nworld, nobj)` vec3 3D OBB full `(width, height, depth)` extents [m].
    obb_center_cam: `(nworld, ncam, nobj)` vec3 3D OBB center in OpenCV camera frame [m].
    obb_rot_cam: `(nworld, ncam, nobj)` mat33 3D OBB orientation in OpenCV camera frame.
  """

  object_ids: tuple[int, ...]
  group_names: tuple[str, ...] | None
  bbox_2d_tight: wp.array[wp.vec4, [NWorld, NCam, int]]
  bbox_2d_loose: wp.array[wp.vec4, [NWorld, NCam, int]]
  visible_pixels: wp.array[int, [NWorld, NCam, int]]
  unoccluded_pixels: wp.array[int, [NWorld, NCam, int]]
  occlusion: wp.array[float, [NWorld, NCam, int]]
  truncation: wp.array[float, [NWorld, NCam, int]]
  obb_center_world: wp.array[wp.vec3, [NWorld, int]]
  obb_rot_world: wp.array[wp.mat33, [NWorld, int]]
  obb_extents: wp.array[wp.vec3, [NWorld, int]]
  obb_center_cam: wp.array[wp.vec3, [NWorld, NCam, int]]
  obb_rot_cam: wp.array[wp.mat33, [NWorld, NCam, int]]
  _min_x: wp.array[int, [NWorld, NCam, int]]
  _min_y: wp.array[int, [NWorld, NCam, int]]
  _max_x: wp.array[int, [NWorld, NCam, int]]
  _max_y: wp.array[int, [NWorld, NCam, int]]
  _id_to_obj: wp.array[int, [int, int]]
  _group_adr: wp.array[int, [int, int]]
  _group_count: wp.array[int, [int, int]]
  _group_members: wp.array[int, [int]]
  _empty_u64: wp.array[wp.uint64, [int]]
  _key: tuple[object, ...]


def _resolve_group_spec[S](
  scene: GpuScene[S],
  groups: Mapping[str, sharing.Patterns] | Sequence[Sequence[int]],
) -> tuple[tuple[str, ...] | None, tuple[tuple[int, ...], ...]]:
  """Resolves explicit multi-instance `groups` against scene metadata (zero GPU work)."""
  if isinstance(groups, Mapping):
    group_names: tuple[str, ...] | None = tuple(groups.keys())
    member_lists = tuple(
      tuple(np.flatnonzero(sharing.match(scene.instance_names, pat, what="bounding_boxes")).astype(np.int32).tolist())
      for pat in groups.values()
    )
  else:
    group_names = None
    member_lists = tuple(tuple(grp) for grp in groups)
  if not member_lists or any(len(m) == 0 for m in member_lists):
    raise ValueError("every bounding_boxes group must contain at least one instance")
  for members in member_lists:
    for inst_idx in members:
      if not 0 <= inst_idx < scene.ninstance:
        raise ValueError(f"group instance index {inst_idx} out of range [0, {scene.ninstance})")
  return group_names, member_lists


def _resolve_grouped[S](
  scene: GpuScene[S],
  seg_ids: np.ndarray[[int, int], np.dtype[np.int32]],
  groups: Mapping[str, sharing.Patterns] | Sequence[Sequence[int]],
) -> tuple[tuple[int, ...], tuple[str, ...] | None, np.ndarray[[int, int], np.dtype[np.int32]], list[list[list[int]]]]:
  """Resolves explicit multi-instance `groups` into object ids, 2D lut and member lists."""
  group_names, member_lists = _resolve_group_spec(scene, groups)
  max_id = int(seg_ids.max()) if seg_ids.size else 0
  rows = seg_ids.shape[0]
  lut = np.full((rows, max(max_id + 1, 1)), -1, dtype=np.int32)
  for w in range(rows):
    for o, members in enumerate(member_lists):
      for inst_idx in members:
        sid = int(seg_ids[w, inst_idx])
        if sid >= 0:
          lut[w, sid] = o
  return tuple(range(len(member_lists))), group_names, lut, [[list(m) for m in member_lists]]


def _resolve_objects[S](
  scene: GpuScene[S],
  *,
  nworld: int,
  source: BBoxSource,
  seg_ids: np.ndarray[[int, int], np.dtype[np.int32]],
  sem_ids: np.ndarray[[int, int], np.dtype[np.int32]],
  groups: Mapping[str, sharing.Patterns] | Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], tuple[str, ...] | None, np.ndarray[[int, int], np.dtype[np.int32]], list[list[list[int]]]]:
  """Builds `(object_ids, group_names, id_to_obj_lut_2d, world_member_lists)` for Pass 1 & 2."""
  table = sem_ids if source == "semantic" else seg_ids
  if table.ndim != 2 or table.shape[0] not in (1, nworld):
    raise ValueError(f"bounding_boxes {source} table must have shape (1 or {nworld}, ninstance), got {table.shape}")
  if groups is not None:
    if source != "seg":
      raise ValueError("bounding_boxes(groups=...) requires source='seg'")
    return _resolve_grouped(scene, seg_ids, groups)

  rendered = [int(i) for i in scene.rendered.tolist()]
  min_id = 1 if source == "semantic" else 0
  rows = table.shape[0]
  per_world_by_id: list[dict[int, list[int]]] = []
  all_ids: set[int] = set()
  for w in range(rows):
    by_id: dict[int, list[int]] = {}
    for inst_idx in rendered:
      obj_id = int(table[w, inst_idx])
      if obj_id >= min_id:
        by_id.setdefault(obj_id, []).append(inst_idx)
        all_ids.add(obj_id)
    per_world_by_id.append(by_id)
  ids = sorted(all_ids)
  max_id = max(ids) if ids else 0
  lut = np.full((1, max_id + 1), -1, dtype=np.int32)
  for o, obj_id in enumerate(ids):
    lut[0, obj_id] = o
  world_member_lists = [[by_id.get(obj_id, []) for obj_id in ids] for by_id in per_world_by_id]
  return tuple(ids), None, lut, world_member_lists


def _allocate_result[NWorld: IntVar, NCam: IntVar](
  *,
  nworld: Int[NWorld],
  ncam: Int[NCam],
  object_ids: tuple[int, ...],
  group_names: tuple[str, ...] | None,
  lut: np.ndarray[[int, int], np.dtype[np.int32]],
  world_member_lists: list[list[list[int]]],
  key: tuple[object, ...],
  device: wp.Device,
) -> BoundingBoxes[NWorld, NCam]:
  """Allocates all output and scratch arrays for a `BoundingBoxes` result."""
  nobj = len(object_ids)
  shape3 = (nworld, ncam, max(nobj, 1))
  shape2 = (nworld, max(nobj, 1))
  n_grp_rows = len(world_member_lists)
  adr = np.zeros((n_grp_rows, max(nobj, 1)), dtype=np.int32)
  count = np.zeros((n_grp_rows, max(nobj, 1)), dtype=np.int32)
  flat_members: list[int] = []
  for w, member_lists in enumerate(world_member_lists):
    for o, members in enumerate(member_lists):
      adr[w, o] = len(flat_members)
      count[w, o] = len(members)
      flat_members.extend(members)
  members_arr = np.asarray(flat_members if flat_members else [0], dtype=np.int32)
  return BoundingBoxes(
    object_ids=object_ids,
    group_names=group_names,
    bbox_2d_tight=wp.zeros(shape3, dtype=wp.vec4, device=device),
    bbox_2d_loose=wp.zeros(shape3, dtype=wp.vec4, device=device),
    visible_pixels=wp.zeros(shape3, dtype=int, device=device),
    unoccluded_pixels=wp.zeros(shape3, dtype=int, device=device),
    occlusion=wp.zeros(shape3, dtype=float, device=device),
    truncation=wp.zeros(shape3, dtype=float, device=device),
    obb_center_world=wp.zeros(shape2, dtype=wp.vec3, device=device),
    obb_rot_world=wp.zeros(shape2, dtype=wp.mat33, device=device),
    obb_extents=wp.zeros(shape2, dtype=wp.vec3, device=device),
    obb_center_cam=wp.zeros(shape3, dtype=wp.vec3, device=device),
    obb_rot_cam=wp.zeros(shape3, dtype=wp.mat33, device=device),
    _min_x=wp.zeros(shape3, dtype=int, device=device),
    _min_y=wp.zeros(shape3, dtype=int, device=device),
    _max_x=wp.zeros(shape3, dtype=int, device=device),
    _max_y=wp.zeros(shape3, dtype=int, device=device),
    _id_to_obj=wp.array(lut, dtype=int, device=device),
    _group_adr=wp.array(adr, dtype=int, device=device),
    _group_count=wp.array(count, dtype=int, device=device),
    _group_members=wp.array(members_arr, dtype=int, device=device),
    _empty_u64=wp.zeros(0, dtype=wp.uint64, device=device),
    _key=key,
  )


def compute[S, NWorld: IntVar](  # noqa: C901, PLR0913  # renderer state and request parameters
  *,
  scene: GpuScene[S],
  rig: CameraRig[NWorld],
  buffers: Buffers[NWorld],
  views: ground_truth.Views,
  inst: ground_truth.Instances,
  seg_table: np.ndarray[[int, int], np.dtype[np.int32]] | None,
  sem_table: np.ndarray[[int, int], np.dtype[np.int32]] | None,
  skip: wp.array[bool, [int]],
  source: BBoxSource = "seg",
  occlusion: OcclusionMode = "projected_box",
  groups: Mapping[str, sharing.Patterns] | Sequence[Sequence[int]] | None = None,
  out: BoundingBoxes[int, int] | None = None,
  table_version: object = None,
) -> BoundingBoxes[int, int]:
  """Computes 2D/3D bounding boxes, truncation and occlusion AOVs on the device.

  When `out` is provided (from an earlier call with the same request), writes all buffers in place
  with zero allocations and zero host reads (100% CUDA-graph capturable).
  """
  if source not in ("seg", "semantic"):
    raise ValueError(f"bounding_boxes source must be 'seg' or 'semantic', got {source!r}")
  if occlusion not in ("projected_box", "exact"):
    raise ValueError(f"bounding_boxes occlusion must be 'projected_box' or 'exact', got {occlusion!r}")
  if rig.rays is not None:
    raise ValueError("bounding_boxes does not support ray-bundle cameras")
  found = buffers.flat_of(source)
  if found is None:
    raise ValueError(f"bounding_boxes(source={source!r}) needs the {source} output (outputs.{source})")
  label_img = found[1]
  nworld = label_img.shape[0]
  ncam = rig.ncam
  device = rig.device

  if out is None:
    if seg_table is None or sem_table is None:
      raise ValueError("bounding_boxes requires seg_table and sem_table when out is None")
    object_ids, group_names, lut, world_member_lists = _resolve_objects(
      scene, nworld=nworld, source=source, seg_ids=seg_table, sem_ids=sem_table, groups=groups
    )
    group_spec = _resolve_group_spec(scene, groups) if groups is not None else None
    key: tuple[object, ...] = (nworld, ncam, source, group_spec, table_version)
    result = _allocate_result(
      nworld=nworld,
      ncam=ncam,
      object_ids=object_ids,
      group_names=group_names,
      lut=lut,
      world_member_lists=world_member_lists,
      key=key,
      device=device,
    )
  else:
    result = out
    if wp.get_device(result.bbox_2d_tight.device) != device:
      raise ValueError(f"bounding_boxes(out=...) is on {result.bbox_2d_tight.device}, expected {device}")
    if result._key[0] != nworld or result._key[1] != ncam or result._key[2] != source:
      raise ValueError("bounding_boxes(out=...) does not match the renderer or source")
    if len(result._key) > 4 and result._key[4] != table_version:
      raise ValueError(
        "bounding_boxes(out=...) is stale after set_semantics() / set_segment_table(); omit out to rebuild"
      )
    if groups is not None:
      if source != "seg":
        raise ValueError("bounding_boxes(groups=...) requires source='seg'")
      if result._key[3] != _resolve_group_spec(scene, groups):
        raise ValueError("bounding_boxes(out=...) does not match groups")
    elif result._key[3] is not None:
      raise ValueError("bounding_boxes(out=...) was created with groups; pass matching groups or omit out")

  nobj = len(result.object_ids)
  if nobj == 0:
    return result

  # Pass 1: Run-coalesced tight 2D bboxes & visible pixel counts.
  wp.launch(
    _reset_tight,
    dim=(nworld, ncam, nobj),
    inputs=[skip],
    outputs=[result._min_x, result._min_y, result._max_x, result._max_y, result.visible_pixels],
    device=device,
  )
  max_w = max(w for w, _ in rig.sizes)
  max_h = max(h for _, h in rig.sizes)
  n_spans_x = (max_w + _RUN_WIDTH - 1) // _RUN_WIDTH
  wp.launch(
    _tight_bbox_runs,
    dim=(nworld, ncam, max_h * n_spans_x),
    inputs=[rig.lens, rig.res, label_img, result._id_to_obj, skip, n_spans_x],
    outputs=[result._min_x, result._min_y, result._max_x, result._max_y, result.visible_pixels],
    device=device,
  )
  wp.launch(
    _finalize_tight,
    dim=(nworld, ncam, nobj),
    inputs=[skip, result._min_x, result._min_y, result._max_x, result._max_y, result.visible_pixels],
    outputs=[result.bbox_2d_tight],
    device=device,
  )

  # Pass 2: 3D OBBs (world + OpenCV cam) + near-plane & viewport-clipped loose 2D bboxes.
  grp = _GroupTable()
  grp.adr = result._group_adr
  grp.count = result._group_count
  grp.members = result._group_members
  wp.launch(
    _world_obbs,
    dim=(nworld, nobj),
    inputs=[inst, grp, skip],
    outputs=[result.obb_center_world, result.obb_rot_world, result.obb_extents],
    device=device,
  )
  wp.launch(
    _project_obbs,
    dim=(nworld, ncam, nobj),
    inputs=[views, result.obb_center_world, result.obb_rot_world, result.obb_extents, result.visible_pixels, skip],
    outputs=[
      result.obb_center_cam,
      result.obb_rot_cam,
      result.bbox_2d_loose,
      result.truncation,
      result.unoccluded_pixels,
      result.occlusion,
    ],
    device=device,
  )

  # Pass 3: Optional exact isolated per-object raycast occlusion.
  if occlusion == "exact":
    blas = _BlasTable()
    blas.mesh_bvh = scene.meshes.bvhs("sah", used=None, framed=False) if scene.meshes.nmesh > 0 else result._empty_u64
    blas.hfield_bvh = scene.meshes.hfield_bvh_id if scene.meshes.hfield_bvh_id is not None else result._empty_u64
    wp.launch(_reset_unocc, dim=(nworld, ncam, nobj), inputs=[skip], outputs=[result.unoccluded_pixels], device=device)
    exact_span = _EXACT_SPAN_CUDA if device.is_cuda else max(max_w, 1)
    n_exact_spans_x = (max_w + exact_span - 1) // exact_span
    wp.launch(
      _exact_occlusion_rows,
      dim=(nworld * ncam * nobj, max_h * n_exact_spans_x),
      inputs=[views, inst, grp, blas, result.bbox_2d_loose, skip, ncam, nobj, n_exact_spans_x, exact_span],
      outputs=[result.unoccluded_pixels],
      device=device,
    )
    wp.launch(
      _finalize_exact,
      dim=(nworld, ncam, nobj),
      inputs=[skip, result.visible_pixels, result.unoccluded_pixels],
      outputs=[result.occlusion],
      device=device,
    )
  return result
