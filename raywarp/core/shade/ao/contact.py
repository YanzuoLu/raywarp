"""Contact ambient occlusion of the dynamic objects: an analytic occlusion of each pixel by box and
sphere proxies of the per-world instances, applied by the deferred display pass
(`post/display/deferred.py`) from the render's depth output.

GI probes and the environment's visibility are baked over the static scenery: they are blind to
the per-world instances (a robot, a grasped or a randomised object), which then cast no indirect
shadow under environment or GI light. Those instances are exactly what this pass adds: each one
is a proxy, its local box (a mesh's box, a primitive's extents) or, for a sphere, the sphere,
posed per world and camera every frame (`ProxySet.gather`, one small launch; a hidden instance
has none). A round mesh (no vertex near its box's corners, `round_meshes`: a fruit, a toy, a
bottle; a writable mesh as its last update left it, `ProxySet.refresh_meshes`) gets the ellipsoid
inscribed in its box, so that its occlusion is round, not the box's rectangle. Groups of 8
consecutive proxies (a body's parts, mostly) get the bounding sphere of their reach, and 16 x 16
pixel screen tiles list the groups whose sphere they may see (two more small launches): a pixel
tests its tile's groups' spheres, then only the proxies of the groups it lies in. Static contacts
stay the probes' and the environment's (no double darkening).

Per pixel, the view-space point and its normal come from the depth output (the normal from the
depth's central differences, taking the smaller step on each axis so that it does not cross a
silhouette). Each proxy occludes the projected solid angle it covers (the form factor of its
silhouette; Quilez's analytic box and sphere occlusion; an ellipsoid as the sphere of its
volume in the frame that makes it one, `ellipsoid_occlusion`), faded to 0 at REACH times its size;
the proxies combine as independent occluders, visible = prod(1 - F_i); a proxy below the point's
tangent plane covers nothing. The receivers are the static scenery: a point inside a proxy is on
a dynamic object and is left as it is (overlapping proxies of a robot's links would otherwise
draw seams where one's box ends on the other).
No noise, no taps, no temporal state: the same pixel shows the same occlusion every frame.

Only the ambient part of the pixel is darkened. It is estimated after shading: the share of the
exposed color below AMBIENT_LEVEL of display white (a dim pixel is mostly indirect light, a
bright one mostly direct light, which the occlusion does not shadow). This is an approximation,
cheap and noise-free.

With the AO on, the render writes a planar "depth" output if the outputs hold none
(`RenderSettings.written_outputs`); the strength `lighting.contact_ao` scales the occlusion (0:
off: the display kernel variant without this code, no proxies gathered).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.types import NO_SHADOW, ProjectionType, RayVisibility, ShapeType
from raywarp.core.kernels.abi.output_layout import (
  OUT_ALBEDO,
  OUT_DEPTH,
  OUT_DEPTH_RADIAL,
  OUT_DIRECT,
  OUT_EMISSION,
  OUT_HDR,
  OUT_HDR_SQRT,
  OUT_INDIRECT,
)
from raywarp.core.kernels.abi.rays import frame_scale
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens, OutputArrays, f16s, f32s, lens_coefficients, skipped, vec3hs, vec3s
from raywarp.core.kernels.abi.tables import batched, exposure_at, instance_ray_visible, instance_rgba, instance_shown
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr
from raywarp.core.pipeline.cameras import bundle_rays_for_lens
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.state import Temporal
from raywarp.core.trace.accel import lbvh, reach
from raywarp.core.trace.rays import camera, primary

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.dynamic_meshes import DynamicMeshes, ShapeWork
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene, Meshes
  from raywarp.core.pipeline.worlds.sharing import Layout

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True, "max_unroll": 4})

# A proxy occludes out to REACH times its bounding radius (its form factor is below ~1 / REACH^2
# there), faded to 0 over that distance.
REACH: Final = 3.0
# A point within INSIDE times a proxy's extents is on a dynamic object (the depth's float
# rounding, a mesh's surface inside its box): it is not occluded.
INSIDE: Final = 1.02
# A round cross-section's box: the square of the disc's area (half side r sqrt(pi) / 2), so a
# cylinder's or capsule's proxy covers as much as the shape, not its bounding square.
ROUND: Final = math.sqrt(math.pi) / 2.0
# The exposed luminance up to which a pixel counts as ambient light (display-relative: middle
# grey 0.18 and a little above); a brighter pixel's darkening is scaled down by its share below it.
AMBIENT_LEVEL: Final = 0.25
# A mesh is round (its proxy the ellipsoid inscribed in its box) when its vertices stay away from
# the box's corners: the mean over the 8 corners of the distance to the nearest vertex, over the
# box's half diagonal, is at least ROUND_GAP. A sphere's is 1 - 1 / sqrt(3) = 0.42, a cylinder of
# height = diameter 0.24, any box-like mesh (a vertex at each corner) 0: the threshold sits between
# boxes and the roundest prisms.
ROUND_GAP: Final = 0.2
# Vertices per block of the writable meshes' classification on the device (`ProxySet.
# refresh_meshes`): a block keeps its vertices' nearest squared distance to each corner of their
# copy's box (8 float64, 64 bytes), a copy the nearest over its blocks.
ROUND_BLOCK: Final = 256
_vec8d = wp.types.vector(length=8, dtype=wp.float64)
# A copy's box as `round_meshes` takes it: centre, half extents, half diagonal (float64).
_box7d = wp.types.vector(length=7, dtype=wp.float64)
# `round_meshes`' float64 arithmetic as numpy does it: no fused multiply-add, no fast math.
_EXACT: Final = {"enable_backward": False, "fast_math": False, "fuse_fp": False}
# Proxy kinds: the occluder's form factor is a box's but for spheres and ellipsoids, and a point is
# on the object within its true shape (`_inside`): a box, a sphere, a round prism along z
# (capsules, cylinders: radius half / ROUND) or an ellipsoid (semi-axes half / ROUND; primitive
# ellipsoids and round meshes).
KIND_BOX: Final = 0
KIND_SPHERE: Final = 1
KIND_ROUND: Final = 2
KIND_ELLIPSOID: Final = 3
# The shapes that get a proxy (planes, height fields, deformables do not).
_PROXY_SHAPES: Final = (
  ShapeType.SPHERE,
  ShapeType.CAPSULE,
  ShapeType.ELLIPSOID,
  ShapeType.CYLINDER,
  ShapeType.BOX,
  ShapeType.MESH,
  ShapeType.SDF,
)
_INV_TWO_PI: Final = 1.0 / (2.0 * math.pi)
# Screen tiles [px] and the slots of a tile's bin (a count and BIN - 1 group indices): a pixel tests
# only the groups of its tile (`bin_kernel`), never falling back to a full-scene linear scan.
# `BIN - 1 <= 30` so the per-tile group hit bitmask fits in a positive signed 32-bit int.
TILE: Final = 16
BIN: Final = 24
# Proxies per group (`Proxies.groups`): a pixel tests a group's tight AABB/sphere, then its proxies.
GROUP: Final = 8
# Hard per-(world, camera) proxy budget (`128` groups max): normal robot/tabletop scenes sit well
# below this cap (`0` extra work), while dense 10k-50k dynamic-instance scenes deterministically
# select the top `MAX_PROXIES` frustum-visible proxies by angular size (`radius / dist`) on GPU.
MAX_PROXIES: Final = 1024
_SCORE_BUCKETS: Final = 16
_MIN_ANG_SIZE: Final = 0.002
# A proxy whose reach comes this close to the camera plane [view-space depth, m] covers every tile.
_NEAR_PLANE: Final = 1.0e-4


@wp.struct
class Proxies:
  """The proxies of a frame in each camera's view space, (nworld, ncam x count) each: the centre,
  the box axes (rows: unit axes, view space; the local point is axes @ (p - centre)), the half
  extents (a sphere: its radius in x), the kind (per world: a round mesh's is KIND_ELLIPSOID);
  `count` proxies per camera. The proxies form
  `ngroup` groups of GROUP consecutive ones (one body's parts, mostly: instances are listed body by
  body); `groups` (nworld, ncam x ngroup) holds each group's bounding sphere of its proxies' reach
  (centre, radius). `bins` (nworld, ncam x max_tiles x BIN) lists per TILE x TILE pixel tile the
  groups whose sphere its pixels may fall in: a count, then their indices (a count of -1: more than
  BIN - 1, every group is tested); `tiles_x` (ncam,) the tiles per image row of each camera."""

  centre: wp.array2d[wp.vec3]
  centre_reach2: wp.array2d[wp.vec4]
  axes: wp.array2d[wp.mat33]
  half: wp.array2d[wp.vec3]
  ellipsoid_r: wp.array2d[float]
  kind: wp.array2d[int]
  count: int
  groups: wp.array2d[wp.vec4]
  group_min: wp.array2d[wp.vec3]
  group_max: wp.array2d[wp.vec3]
  group_rects: wp.array2d[wp.vec4]
  ngroup: int
  bins: wp.array2d[int]
  tiles_x: wp.array[int]
  max_tiles: int
  fovy: wp.array2d[float]
  intrinsics: wp.array2d[wp.vec4]
  distortion: wp.array2d[lens_coefficients]
  ray_origin: wp.array1d[wp.vec3]
  ray_direction: wp.array1d[wp.vec3]
  ray_adr: wp.array1d[int]
  ray_res: wp.array1d[wp.vec2i]
  ray_world_stride: int
  is_bundle: int


@wp.func
def _local_box(
  # In:
  gtype: int,
  size: wp.vec3,
  mesh: int,
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
) -> tuple[wp.vec3, wp.vec3]:
  """(centre, half extents) of an instance's proxy box in its own frame (`bounds.world_aabb`'s
  shapes): a mesh's box, a primitive's extents (capsules and cylinders along local z; round
  cross-sections by their area-equal square, `ROUND`)."""
  if gtype == ShapeType.MESH or gtype == ShapeType.SDF:
    if mesh < 0:
      return wp.vec3(0.0), wp.vec3(0.0)
    return mesh_centre[mesh], mesh_half[mesh]
  r = size[0] * wp.static(ROUND)
  if gtype == ShapeType.SPHERE:
    return wp.vec3(0.0), wp.vec3(size[0], size[0], size[0])
  if gtype == ShapeType.CAPSULE:
    return wp.vec3(0.0), wp.vec3(r, r, size[1] + size[0])
  if gtype == ShapeType.CYLINDER:
    return wp.vec3(0.0), wp.vec3(r, r, size[1])
  if gtype == ShapeType.ELLIPSOID:
    return wp.vec3(0.0), size * wp.static(ROUND)
  return wp.vec3(0.0), size  # box


@wp.func
def _casts(
  # Model:
  color_rule: int,
  instance_material: wp.array2d[int],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  visible_slot: wp.array[int],
  ray_visibility_slot: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_ray_visibility: wp.array2d[int],
  # In:
  use_visible: int,
  static_casts: bool,
  reference: wp.vec3,
  pos: wp.vec3,
  frame: wp.mat33,
  size: wp.vec3,
  scale: float,
  reach_limits: wp.vec3,
  w: int,
  gi: int,
) -> bool:
  """Whether instance gi's proxy darkens world w: it has an extent (`scale`), is shown there
  (`instance_shown`), drawn (`reach.drawn_in`) and met by the world's shadow rays (its column's
  `RayVisibility.SHADOW` where declared, else `static_casts`: not `NO_SHADOW`)."""
  if scale <= 1.0e-12:
    return False
  rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, w, gi)
  if not instance_shown(visible_slot, instance_visible, rgba, use_visible != 0, w, gi):
    return False
  if not reach.drawn_in(reference, pos, frame, size, reach_limits):
    return False
  shadow = wp.static(int(RayVisibility.SHADOW))
  return instance_ray_visible(instance_ray_visibility, ray_visibility_slot[gi], static_casts, w, shadow)


@wp.kernel
def gather_kernel(
  # Model:
  color_rule: int,
  instance_type: wp.array[int],
  instance_mesh: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_material: wp.array2d[int],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  visible_slot: wp.array[int],
  ray_visibility_slot: wp.array[int],
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  kinds: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_ray_visibility: wp.array2d[int],
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  use_visible: int,
  ids: wp.array[int],
  columns: wp.array[int],
  static_casts: wp.array[int],
  count: int,
  reference: wp.array[wp.vec3],
  reach_limits: wp.vec3,
  # Out:
  centre_out: wp.array2d[wp.vec3],
  centre_reach2_out: wp.array2d[wp.vec4],
  axes_out: wp.array2d[wp.mat33],
  half_out: wp.array2d[wp.vec3],
  ellipsoid_r_out: wp.array2d[float],
  kind_out: wp.array2d[int],
) -> None:
  """Proxy k of world w in camera c's view space (camera frame: x right, y up, -z forward) and its
  kind (`kinds`, the ellipsoid of a round mesh: `mesh_round`); a hidden instance (alpha 0, hidden in
  its world: `instance_shown`, or culled by `reach.drawn_in`) gets no extent."""
  w, c, k = wp.tid()
  gi = ids[k]
  col = columns[k]
  if col < 0 or col >= instance_pos.shape[1] or instance_pos.shape[0] <= 0 or instance_rot.shape[0] <= 0:
    i = c * count + k
    half_out[w, i] = wp.vec3(0.0)
    centre_reach2_out[w, i] = wp.vec4(0.0)
    ellipsoid_r_out[w, i] = 0.0
    return
  pos = instance_pos[w % instance_pos.shape[0], col]
  frame = instance_rot[w % instance_rot.shape[0], col]  # a mesh instance's: s R (its box scaled by s)
  size = instance_size[w % instance_size.shape[0], gi]
  scale = frame_scale(frame)
  if scale > 1.0e-12:
    rot = frame * (1.0 / scale)
  else:
    scale = 0.0
    rot = wp.identity(n=3, dtype=float)
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], size, mesh, mesh_centre, mesh_half)
  kind = kinds[k]
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      kind = wp.static(KIND_ELLIPSOID)
      half = half * wp.static(ROUND)  # the ellipsoid kind's extents (`_inside`)
  if not _casts(
    color_rule,
    instance_material,
    instance_color,
    material_base_color,
    visible_slot,
    ray_visibility_slot,
    instance_visible,
    instance_ray_visibility,
    use_visible,
    static_casts[k] != 0,
    reference[w],
    pos,
    frame,
    size,
    scale,
    reach_limits,
    w,
    gi,
  ):
    half = wp.vec3(0.0)
  view = wp.transpose(camera_rot[w % camera_rot.shape[0], c % camera_rot.shape[1]])
  i = c * count + k
  c_view = view @ (pos + frame @ local - camera_pos[w % camera_pos.shape[0], c % camera_pos.shape[1]])
  centre_out[w, i] = c_view
  # Rows: the instance's axes in view space.
  axes_out[w, i] = wp.transpose(view @ rot)
  half_scaled = half * scale
  half_out[w, i] = half_scaled
  reach2 = wp.static(REACH * REACH) * wp.dot(half_scaled, half_scaled)
  centre_reach2_out[w, i] = wp.vec4(c_view[0], c_view[1], c_view[2], reach2)
  er = float(0.0)
  if kind == wp.static(KIND_ELLIPSOID):
    semi = half_scaled * wp.static(1.0 / ROUND)
    if semi[0] > 0.0 and semi[1] > 0.0 and semi[2] > 0.0:
      er = wp.pow(semi[0] * semi[1] * semi[2], 1.0 / 3.0)
  ellipsoid_r_out[w, i] = er
  kind_out[w, i] = kind


@wp.func(inline=True)
def _proxy_bucket(c_view: wp.vec3, half_scaled: wp.vec3) -> int:
  """Frustum-depth check and logarithmic angular-size importance bucket in `[0, _SCORE_BUCKETS - 1]`
  (`-1` if hidden or completely behind the camera near plane)."""
  r2 = wp.dot(half_scaled, half_scaled)
  if r2 <= 0.0:
    return -1
  radius = wp.sqrt(r2)
  reach = wp.static(REACH) * radius
  if -c_view[2] + reach <= wp.static(_NEAR_PLANE):
    return -1
  dist = wp.max(wp.length(c_view), 1.0e-3)
  ang = radius / dist
  ratio = wp.max(ang / wp.static(_MIN_ANG_SIZE), 1.0)
  return wp.clamp(int(wp.floor(wp.log2(ratio))), 0, wp.static(_SCORE_BUCKETS - 1))


@wp.kernel
def score_proxies_kernel(  # noqa: PLR0913  # mirrors gather_kernel inputs for large-scene top-K selection
  # Model:
  color_rule: int,
  instance_type: wp.array[int],
  instance_mesh: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_material: wp.array2d[int],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  visible_slot: wp.array[int],
  ray_visibility_slot: wp.array[int],
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_ray_visibility: wp.array2d[int],
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  use_visible: int,
  ids: wp.array[int],
  columns: wp.array[int],
  static_casts: wp.array[int],
  reference: wp.array[wp.vec3],
  reach_limits: wp.vec3,
  # Out:
  hist: wp.array3d[wp.int32],
) -> None:
  """Pass 1 of top-`MAX_PROXIES` selection for `raw_count > MAX_PROXIES`: histograms visible
  proxies into `_SCORE_BUCKETS` logarithmic angular-size buckets per `(world, cam)`."""
  w, c, k = wp.tid()
  gi = ids[k]
  col = columns[k]
  if col < 0 or col >= instance_pos.shape[1] or instance_pos.shape[0] <= 0 or instance_rot.shape[0] <= 0:
    return
  pos = instance_pos[w % instance_pos.shape[0], col]
  frame = instance_rot[w % instance_rot.shape[0], col]
  size = instance_size[w % instance_size.shape[0], gi]
  scale = frame_scale(frame)
  if not _casts(
    color_rule,
    instance_material,
    instance_color,
    material_base_color,
    visible_slot,
    ray_visibility_slot,
    instance_visible,
    instance_ray_visibility,
    use_visible,
    static_casts[k] != 0,
    reference[w],
    pos,
    frame,
    size,
    scale,
    reach_limits,
    w,
    gi,
  ):
    return
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], size, mesh, mesh_centre, mesh_half)
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      half = half * wp.static(ROUND)
  view = wp.transpose(camera_rot[w % camera_rot.shape[0], c % camera_rot.shape[1]])
  c_view = view @ (pos + frame @ local - camera_pos[w % camera_pos.shape[0], c % camera_pos.shape[1]])
  b = _proxy_bucket(c_view, half * scale)
  if b >= 0:
    wp.atomic_add(hist, w, c, b, 1)


@wp.kernel
def select_cutoff_kernel(
  # In:
  hist: wp.array3d[wp.int32],
  cap: int,
  # Out:
  cutoff: wp.array2d[wp.vec2i],
) -> None:
  """Pass 2 of top-`MAX_PROXIES` selection: picks `(b_cut, stride)` per `(world, cam)` so at most
  `cap` highest-angular-size proxies are kept deterministically (0 host reads, graph safe)."""
  w, c = wp.tid()
  taken = int(0)
  b_cut = int(0)
  stride = int(1)
  for rev in range(wp.static(_SCORE_BUCKETS)):
    b = wp.static(_SCORE_BUCKETS - 1) - rev
    cnt = hist[w, c, b]
    if taken + cnt > cap:
      rem = cap - taken
      if rem <= 0:
        b_cut = b + 1
        stride = 1
      else:
        b_cut = b
        stride = wp.max((cnt + rem - 1) // rem, 1)
      break
    taken += cnt
  cutoff[w, c] = wp.vec2i(b_cut, stride)


@wp.kernel
def gather_compact_kernel(  # noqa: PLR0913  # mirrors gather_kernel with top-K cutoff filter
  # Model:
  color_rule: int,
  instance_type: wp.array[int],
  instance_mesh: wp.array2d[int],
  instance_size: wp.array2d[wp.vec3],
  instance_material: wp.array2d[int],
  instance_color: wp.array2d[wp.vec4],
  material_base_color: wp.array2d[wp.vec4],
  visible_slot: wp.array[int],
  ray_visibility_slot: wp.array[int],
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  kinds: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_ray_visibility: wp.array2d[int],
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  use_visible: int,
  ids: wp.array[int],
  columns: wp.array[int],
  static_casts: wp.array[int],
  cap: int,
  cutoff: wp.array2d[wp.vec2i],
  reference: wp.array[wp.vec3],
  reach_limits: wp.vec3,
  # In / Out:
  write_idx: wp.array2d[wp.int32],
  # Out:
  centre_out: wp.array2d[wp.vec3],
  centre_reach2_out: wp.array2d[wp.vec4],
  axes_out: wp.array2d[wp.mat33],
  half_out: wp.array2d[wp.vec3],
  ellipsoid_r_out: wp.array2d[float],
  kind_out: wp.array2d[int],
) -> None:
  """Pass 3 of top-`MAX_PROXIES` selection: compacts `<= cap` accepted proxies into `[0, cap)`."""
  w, c, k = wp.tid()
  gi = ids[k]
  col = columns[k]
  if col < 0 or col >= instance_pos.shape[1] or instance_pos.shape[0] <= 0 or instance_rot.shape[0] <= 0:
    return
  pos = instance_pos[w % instance_pos.shape[0], col]
  frame = instance_rot[w % instance_rot.shape[0], col]
  size = instance_size[w % instance_size.shape[0], gi]
  scale = frame_scale(frame)
  if not _casts(
    color_rule,
    instance_material,
    instance_color,
    material_base_color,
    visible_slot,
    ray_visibility_slot,
    instance_visible,
    instance_ray_visibility,
    use_visible,
    static_casts[k] != 0,
    reference[w],
    pos,
    frame,
    size,
    scale,
    reach_limits,
    w,
    gi,
  ):
    return
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], size, mesh, mesh_centre, mesh_half)
  kind = kinds[k]
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      kind = wp.static(KIND_ELLIPSOID)
      half = half * wp.static(ROUND)
  view = wp.transpose(camera_rot[w % camera_rot.shape[0], c % camera_rot.shape[1]])
  c_view = view @ (pos + frame @ local - camera_pos[w % camera_pos.shape[0], c % camera_pos.shape[1]])
  half_scaled = half * scale
  b = _proxy_bucket(c_view, half_scaled)
  if b < 0:
    return
  cut = cutoff[w, c]
  b_cut = cut[0]
  stride = cut[1]
  if b < b_cut or (b == b_cut and (k % stride) != 0):
    return
  slot = wp.atomic_add(write_idx, w, c, 1)
  if slot >= cap:
    return
  rot = frame * (1.0 / scale)
  i = c * cap + slot
  centre_out[w, i] = c_view
  axes_out[w, i] = wp.transpose(view @ rot)
  half_out[w, i] = half_scaled
  reach2 = wp.static(REACH * REACH) * wp.dot(half_scaled, half_scaled)
  centre_reach2_out[w, i] = wp.vec4(c_view[0], c_view[1], c_view[2], reach2)
  er = float(0.0)
  if kind == wp.static(KIND_ELLIPSOID):
    semi = half_scaled * wp.static(1.0 / ROUND)
    if semi[0] > 0.0 and semi[1] > 0.0 and semi[2] > 0.0:
      er = wp.pow(semi[0] * semi[1] * semi[2], 1.0 / 3.0)
  ellipsoid_r_out[w, i] = er
  kind_out[w, i] = kind


@wp.func
def _camera_pixel(
  # In:
  lens: Lens,
  fovy: float,
  intrinsics: wp.vec4,
  distortion: lens_coefficients,
  x: int,
  y: int,
  width: int,
  height: int,
  jitter: wp.vec2,
) -> camera.Pixel:
  """Minimal `camera.Pixel` carrying projection parameters and TAA jitter for `(x, y)`."""
  pix = camera.Pixel()
  pix.lens = lens
  pix.fovy = fovy
  pix.intrinsics = intrinsics
  pix.distortion = distortion
  pix.width = width
  pix.height = height
  pix.px = x
  pix.py = y
  pix.jitter = jitter
  return pix


@wp.func
def _screen_rect_box(
  # In:
  pix: camera.Pixel,
  window: wp.vec4,
  box_min: wp.vec3,
  box_max: wp.vec3,
  width: int,
  height: int,
) -> wp.vec4:
  """`(x0, y0, x1, y1)` [px] bounding the projection of view-space AABB `[box_min, box_max]`
  through `camera.project`, culling boxes strictly behind the perspective near plane or outside
  the viewport so off-screen/behind-camera groups never pollute screen tiles."""
  empty = wp.vec4(1.0e30, 1.0e30, -1.0e30, -1.0e30)
  ortho = pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
  curved = (
    pix.lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or pix.lens.projection == wp.static(int(ProjectionType.FTHETA))
    or pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
    or wp.length_sq(pix.distortion) != 0.0
  )
  # Camera looks along -z: if even the furthest -z corner (`box_min[2]`) is behind `-_NEAR_PLANE`,
  # the entire AABB lies behind the perspective camera plane and is 100% invisible.
  if not ortho and not curved and -box_min[2] <= wp.static(_NEAR_PLANE):
    return empty
  lo = wp.vec2(1.0e30, 1.0e30)
  hi = wp.vec2(-1.0e30, -1.0e30)
  ncorners = int(8)
  for k in range(ncorners):
    corner = wp.vec3(
      wp.where((k & 1) != 0, box_max[0], box_min[0]),
      wp.where((k & 2) != 0, box_max[1], box_min[1]),
      wp.where((k & 4) != 0, box_max[2], box_min[2]),
    )
    if not ortho and -corner[2] <= wp.static(_NEAR_PLANE):
      return wp.vec4(0.0, 0.0, float(width), float(height))
    pt, ok = camera.project(pix, window, corner)
    if not ok:
      return wp.vec4(0.0, 0.0, float(width), float(height))
    lo = wp.vec2(wp.min(lo[0], pt[0]), wp.min(lo[1], pt[1]))
    hi = wp.vec2(wp.max(hi[0], pt[0]), wp.max(hi[1], pt[1]))
  if curved:
    # Curved projections (fisheye / lens distortion) can bow edges outward beyond projected corners.
    pad = wp.static(float(TILE))
    lo = lo - wp.vec2(pad)
    hi = hi + wp.vec2(pad)
  else:
    # 1-px pad keeps sub-pixel TAA jitter inside the binned tile footprint.
    lo = lo - wp.vec2(1.0)
    hi = hi + wp.vec2(1.0)
  if hi[0] < 0.0 or lo[0] >= float(width) or hi[1] < 0.0 or lo[1] >= float(height):
    return empty
  return wp.vec4(lo[0], lo[1], hi[0], hi[1])


@wp.func
def _screen_rect(
  # In:
  pix: camera.Pixel,
  window: wp.vec4,
  centre: wp.vec3,
  reach: float,
  width: int,
  height: int,
) -> wp.vec4:
  """(x0, y0, x1, y1) [px] bounding the projection of the cube of half side `reach` about view-space
  `centre` through the camera's actual projection."""
  r = wp.vec3(reach, reach, reach)
  return _screen_rect_box(pix, window, centre - r, centre + r, width, height)


@wp.kernel
def group_kernel(
  # In:
  proxies: Proxies,
  # Out:
  groups: wp.array2d[wp.vec4],
  group_min: wp.array2d[wp.vec3],
  group_max: wp.array2d[wp.vec3],
) -> None:
  """Group g of camera c of world w: the bounding sphere and tight view-space AABB of its proxies'
  reach (REACH x their bounding radius; radius 0: no visible proxy)."""
  w, c, g = wp.tid()
  first = c * proxies.count
  end = wp.min((g + 1) * wp.static(GROUP), proxies.count)
  centre = wp.vec3(0.0)
  gmin = wp.vec3(1.0e30, 1.0e30, 1.0e30)
  gmax = wp.vec3(-1.0e30, -1.0e30, -1.0e30)
  n = float(0.0)
  for k in range(g * wp.static(GROUP), end):
    half = proxies.half[w, first + k]
    if wp.length_sq(half) > 0.0:
      ck = proxies.centre[w, first + k]
      reach = wp.static(REACH) * wp.length(half)
      centre += ck
      gmin = wp.min(gmin, ck - wp.vec3(reach))
      gmax = wp.max(gmax, ck + wp.vec3(reach))
      n += 1.0
  radius = float(0.0)
  if n > 0.0:
    centre = centre / n
    for k in range(g * wp.static(GROUP), end):
      half = proxies.half[w, first + k]
      if wp.length_sq(half) > 0.0:
        reach = wp.static(REACH) * wp.length(half)
        radius = wp.max(radius, wp.length(proxies.centre[w, first + k] - centre) + reach)
  slot = c * proxies.ngroup + g
  groups[w, slot] = wp.vec4(centre[0], centre[1], centre[2], radius)
  group_min[w, slot] = gmin
  group_max[w, slot] = gmax


@wp.kernel
def group_rect_kernel(
  # Data in:
  lens: wp.array1d[Lens],
  # In:
  sizes: wp.array[wp.vec2i],
  proxies: Proxies,
  # Out:
  group_rects: wp.array2d[wp.vec4],
) -> None:
  """Precomputes the screen bounding rectangle `(x0, y0, x1, y1)` of group `g` for camera `c` of
  world `w` once per frame so `bin_kernel` does a 4-float overlap per tile instead of `8x`
  `camera.project` per group per tile."""
  w, c, g = wp.tid()
  slot = c * proxies.ngroup + g
  sphere = proxies.groups[w, slot]
  if sphere[3] <= 0.0:
    group_rects[w, slot] = wp.vec4(1.0e30, 1.0e30, -1.0e30, -1.0e30)
    return
  width, height = sizes[c][0], sizes[c][1]
  if proxies.is_bundle != 0:
    # Arbitrary ray-bundle cameras (e.g. 360-degree equirectangular) can image behind -z or beyond
    # any pinhole frustum: cover the viewport so per-pixel 3D group AABB/sphere tests cull cleanly.
    group_rects[w, slot] = wp.vec4(0.0, 0.0, float(width), float(height))
    return
  pix = _camera_pixel(
    lens[c],
    batched(proxies.fovy, w, c),
    batched(proxies.intrinsics, w, c),
    batched(proxies.distortion, w, c),
    0,
    0,
    width,
    height,
    wp.vec2(0.0, 0.0),
  )
  window = camera.frustum(pix)
  if proxies.group_min.shape[0] > 0:
    group_rects[w, slot] = _screen_rect_box(
      pix, window, proxies.group_min[w, slot], proxies.group_max[w, slot], width, height
    )
  else:
    group_rects[w, slot] = _screen_rect(pix, window, wp.vec3(sphere[0], sphere[1], sphere[2]), sphere[3], width, height)


@wp.func(inline=True)
def _group_importance(sphere: wp.vec4) -> float:
  """Projected angular reach `radius / max(dist, 1e-3)` prioritizing close/large occluders."""
  dist = wp.max(wp.length(wp.vec3(sphere[0], sphere[1], sphere[2])), 1.0e-3)
  return sphere[3] / dist


@wp.kernel
def bin_kernel(
  # In:
  sizes: wp.array[wp.vec2i],
  proxies: Proxies,
  # Out:
  bins: wp.array2d[int],
) -> None:
  """Tile t of camera c of world w: up to `BIN - 1` highest-importance overlapping groups (strict
  per-tile cap; never writes `-1` to trigger an `O(ngroup)` full-scene scan per pixel)."""
  w, c, t = wp.tid()
  height = sizes[c][1]
  tx = proxies.tiles_x[c]
  ty = (height + wp.static(TILE) - 1) // wp.static(TILE)
  if t >= tx * ty:
    return
  x0 = float((t % tx) * wp.static(TILE))
  y0 = float((t // tx) * wp.static(TILE))
  x1 = x0 + wp.static(float(TILE))
  y1 = y0 + wp.static(float(TILE))
  base = (c * proxies.max_tiles + t) * wp.static(BIN)
  gbase = c * proxies.ngroup
  n = int(0)
  for g in range(proxies.ngroup):
    r = proxies.group_rects[w, gbase + g]
    if r[0] < x1 and r[2] >= x0 and r[1] < y1 and r[3] >= y0:
      if n < wp.static(BIN - 1):
        bins[w, base + 1 + n] = g
        n += 1
      else:
        imp = _group_importance(proxies.groups[w, gbase + g])
        min_j = int(0)
        min_imp = _group_importance(proxies.groups[w, gbase + bins[w, base + 1]])
        for j in range(1, wp.static(BIN - 1)):
          j_imp = _group_importance(proxies.groups[w, gbase + bins[w, base + 1 + j]])
          if j_imp < min_imp:
            min_imp = j_imp
            min_j = j
        if imp > min_imp:
          bins[w, base + 1 + min_j] = g
  bins[w, base] = n


def bin_proxies(
  proxies: Proxies,
  lens: wp.array[Lens, [int]],
  sizes: wp.array[wp.vec2i, [int]],
  device: wp.Device,
) -> None:
  """Bins each camera's proxy groups into screen tiles using the cameras' `lens` projection."""
  if proxies.count <= 0:
    return
  bundle_info = bundle_rays_for_lens(lens)
  if bundle_info is not None:
    rays, ray_world_stride = bundle_info
    proxies.ray_origin = rays[0]
    proxies.ray_direction = rays[1]
    proxies.ray_adr = rays[2]
    proxies.ray_res = rays[3]
    proxies.ray_world_stride = ray_world_stride
    proxies.is_bundle = 1
  else:
    proxies.is_bundle = 0
  nworld = proxies.centre.shape[0]
  ncam = sizes.shape[0]
  wp.launch(
    group_rect_kernel,
    dim=(nworld, ncam, proxies.ngroup),
    inputs=[lens, sizes, proxies],
    outputs=[proxies.group_rects],
    device=device,
  )
  wp.launch(
    bin_kernel,
    dim=(nworld, ncam, proxies.max_tiles),
    inputs=[sizes, proxies],
    outputs=[proxies.bins],
    device=device,
  )


def _morton_order(pos: np.ndarray) -> np.ndarray:
  """Returns permutation indices sorting 3D points `pos` along a 10-bit Z-order curve so consecutive
  `GROUP` proxies are spatially local (tight group AABBs even for 50k scattered instances)."""
  p = np.asarray(pos, dtype=np.float64).reshape(-1, 3)
  lo = np.min(p, axis=0)
  span = np.maximum(np.max(p, axis=0) - lo, 1.0e-6)
  q = np.clip(((p - lo) / span * 1023.0).astype(np.uint32), 0, 1023)

  def _part1by2(v: np.ndarray) -> np.ndarray:
    v = np.bitwise_and(np.bitwise_or(v, np.left_shift(v, 16)), 0x030000FF)
    v = np.bitwise_and(np.bitwise_or(v, np.left_shift(v, 8)), 0x0300F00F)
    v = np.bitwise_and(np.bitwise_or(v, np.left_shift(v, 4)), 0x030C30C3)
    return np.bitwise_and(np.bitwise_or(v, np.left_shift(v, 2)), 0x09249249)

  code = np.bitwise_or(
    np.bitwise_or(_part1by2(q[:, 0]), np.left_shift(_part1by2(q[:, 1]), 1)),
    np.left_shift(_part1by2(q[:, 2]), 2),
  )
  return np.argsort(code, kind="mergesort")


@final
class ProxySet:
  """The proxies of a Renderer's per-world instances (module doc) and their per-frame buffers.

  Attributes:
    count: active proxy capacity per camera (`min(raw_count, MAX_PROXIES)`; 0 darkens nothing).
    raw_count: total dynamic proxied instances in the scene.
  """

  def __init__(self, scene: GpuScene, layout: Layout, nworld: int, sizes: list[tuple[int, int]]) -> None:  # noqa: PLR0915  # selection and per-frame buffers
    """The proxies of `scene`'s rendered instances of a proxied shape whose geometry changes per
    world: moved by the simulator or declared per world (pose, size, mesh), that cast shadows
    (not `NO_SHADOW`) or may per world (a declared ray visibility column, whose
    `RayVisibility.SHADOW` bit then decides, `_casts`). Instances per world for another reason (a
    per-world colour, optics or ray visibility table) are static scenery: the probes see them."""
    types = host_copy(scene.instance_type).astype(np.int64)
    rendered = np.zeros(len(types), bool)
    rendered[np.asarray(scene.rendered, np.int64)] = True
    moving = np.asarray(layout.dynamic, bool).copy()
    for group in ("pose", "size", "mesh", "deform"):
      moving |= np.asarray(layout.groups[group], bool)
    casts_shadow = (np.asarray(scene.instance_twosided[: len(types)], np.int64) & NO_SHADOW) == 0
    # A declared ray visibility column may turn the shadow rays on (`RayVisibility.SHADOW`).
    can_cast = casts_shadow | (np.asarray(layout.ray_visibility_slot) >= 0)
    chosen = rendered & moving & can_cast & np.isin(types, [int(s) for s in _PROXY_SHAPES])
    ids = np.flatnonzero(chosen).astype(np.int32)
    pose_slots = np.asarray(layout.pose_slot, np.int32)
    if len(ids) > 0:
      ids = ids[pose_slots[ids] >= 0]
    if len(ids) > 64:
      init_pos = np.asarray(scene.init_pose.pos, dtype=np.float32)
      if len(init_pos) >= int(ids.max()) + 1:
        ids = ids[_morton_order(init_pos[ids])]
    self.raw_count = len(ids)
    self.count = min(self.raw_count, MAX_PROXIES)
    device = scene.device
    n = max(self.count, 1)
    pad = np.zeros(1, np.int32)
    self._ids = wp.array(ids if self.raw_count else pad, dtype=int, device=device)
    self._columns = wp.array(pose_slots[ids] if self.raw_count else pad, dtype=int, device=device)
    self._visible_slot = wp.array(np.asarray(layout.visible_slot, np.int32), dtype=int, device=device)
    self._ray_slot = wp.array(np.asarray(layout.ray_visibility_slot, np.int32), dtype=int, device=device)
    self._static_casts = wp.array(casts_shadow[ids].astype(np.int32) if self.raw_count else pad, dtype=int, device=device)
    self._use_visible = int(layout.nvisible > 0)
    self._scene = scene
    ncam = self._ncam = len(sizes)
    tiles = [(-(-w // TILE), -(-h // TILE)) for w, h in sizes]
    max_tiles = max(tx * ty for tx, ty in tiles)
    self._sizes = wp.array([wp.vec2i(w, h) for w, h in sizes], dtype=wp.vec2i, device=device)
    # Fetched here, not per frame: their first use uploads them (never inside a graph capture).
    self._mesh_boxes = scene.meshes.local_boxes()
    self.proxies = Proxies()
    self.proxies.centre = wp.zeros((nworld, ncam * n), dtype=wp.vec3, device=device)
    self.proxies.centre_reach2 = wp.zeros((nworld, ncam * n), dtype=wp.vec4, device=device)
    self.proxies.axes = wp.zeros((nworld, ncam * n), dtype=wp.mat33, device=device)
    self.proxies.half = wp.zeros((nworld, ncam * n), dtype=wp.vec3, device=device)
    self.proxies.ellipsoid_r = wp.zeros((nworld, ncam * n), dtype=float, device=device)
    self._kinds = wp.array(_kinds(types[ids]) if self.raw_count else pad, dtype=int, device=device)
    # Every mesh's roundness (a per-world mesh choice reads its own; host work only with proxies).
    # The writable meshes' rows are classified on the device (`refresh_meshes`).
    flags = round_meshes(_static_points(scene.meshes)) if self.raw_count else pad
    self._round = wp.array(flags if len(flags) else pad, dtype=int, device=device)
    self._writable: DynamicMeshes | None = None
    self._writable_round: WritableRound | None = None
    self.proxies.kind = wp.zeros((nworld, ncam * n), dtype=int, device=device)
    self.proxies.count = self.count
    self.proxies.ngroup = ngroup = -(-n // GROUP)
    self.proxies.groups = wp.zeros((nworld, ncam * ngroup), dtype=wp.vec4, device=device)
    self.proxies.group_min = wp.zeros((nworld, ncam * ngroup), dtype=wp.vec3, device=device)
    self.proxies.group_max = wp.zeros((nworld, ncam * ngroup), dtype=wp.vec3, device=device)
    self.proxies.group_rects = wp.zeros((nworld, ncam * ngroup), dtype=wp.vec4, device=device)
    self.proxies.bins = wp.zeros((nworld, ncam * max_tiles * BIN), dtype=int, device=device)
    self.proxies.tiles_x = wp.array([tx for tx, _ in tiles], dtype=int, device=device)
    self.proxies.max_tiles = max_tiles
    self.proxies.fovy = wp.zeros((1, ncam), dtype=float, device=device)
    self.proxies.intrinsics = wp.zeros((1, ncam), dtype=wp.vec4, device=device)
    self.proxies.distortion = wp.zeros((1, ncam), dtype=lens_coefficients, device=device)
    self._init_bundle_placeholders(device)
    self._hist = (
      wp.zeros((nworld, ncam, _SCORE_BUCKETS), dtype=wp.int32, device=device) if self.raw_count > MAX_PROXIES else None
    )
    self._cutoff = wp.zeros((nworld, ncam), dtype=wp.vec2i, device=device) if self.raw_count > MAX_PROXIES else None
    self._write_idx = wp.zeros((nworld, ncam), dtype=wp.int32, device=device) if self.raw_count > MAX_PROXIES else None
    self._init_reach(scene, layout, nworld, types.astype(np.int32), pad, device)

  def _init_bundle_placeholders(self, device: wp.Device) -> None:
    """Initializes zero-cost placeholder ray-bundle arrays on `self.proxies` (`is_bundle = 0`)."""
    self._bundle_dummy_vec3 = wp.zeros(1, dtype=wp.vec3, device=device)
    self._bundle_dummy_adr = wp.zeros(1, dtype=int, device=device)
    self._bundle_dummy_res = wp.zeros(1, dtype=wp.vec2i, device=device)
    self.proxies.ray_origin = self._bundle_dummy_vec3
    self.proxies.ray_direction = self._bundle_dummy_vec3
    self.proxies.ray_adr = self._bundle_dummy_adr
    self.proxies.ray_res = self._bundle_dummy_res
    self.proxies.ray_world_stride = 0
    self.proxies.is_bundle = 0

  def _init_reach(
    self,
    scene: GpuScene,
    layout: Layout,
    nworld: int,
    types: np.ndarray,
    pad: np.ndarray,
    device: wp.Device,
  ) -> None:
    """Sets up per-world reach reference tables matching traversal (`reach.drawn_in`)."""
    per_world = np.asarray(layout.per_world, bool).copy()
    per_world[np.asarray(layout.planes, np.int64)] = False
    rendered_ids = np.asarray(scene.rendered, np.int32)
    world_ids = rendered_ids[per_world[rendered_ids]]
    world_cols = np.asarray(layout.pose_slot, np.int32)[world_ids] if layout.compact else world_ids
    self._nworld_inst = len(world_ids)
    self._world_ids = wp.array(world_ids if self._nworld_inst else pad, dtype=int, device=device)
    self._world_cols = wp.array(world_cols if self._nworld_inst else pad, dtype=int, device=device)
    self._reference = wp.zeros(nworld, dtype=wp.vec3, device=device)
    self._reach_limits = reach.scene_limits(scene.bound_radius, scene.init_pose.pos, types)

  def refresh_meshes(self, writable: DynamicMeshes) -> None:
    """Keeps `writable`'s rows of the round flags (`WritableRound`), on the current stream outside
    a graph: the first call for `writable` classifies every copy with vertices, the next ones the
    copies whose vertices it wrote since (`DynamicMeshes.take_shapes`). A set without proxies
    reads none (`writable` then logs nothing)."""
    if not self.raw_count:
      writable.stop_shapes()
      return
    if self._writable is not writable:
      work = writable.take_shapes(every=True)
      self._writable, self._writable_round = writable, WritableRound(work, self._scene.device)
    else:
      work = writable.take_shapes()
    self._writable_round.write(work, writable.meshes.vert, self._round)

  def gather(self, frame: Frame, camera_pos: wp.array2d[wp.vec3], camera_rot: wp.array2d[wp.mat33]) -> Proxies:
    """The frame's proxies in each camera's view space and their groups' spheres (tile binning runs
    with the camera `Lens` table in `bin_proxies`)."""
    p = self.proxies
    p.fovy = frame.camera_fovy
    p.intrinsics = frame.camera_intrinsics
    p.distortion = frame.camera_distortion
    if self.count:
      scene = self._scene
      nworld = p.centre.shape[0]
      if self._nworld_inst > 0:
        wp.launch_tiled(
          lbvh.world_references,
          dim=(nworld,),
          inputs=[
            frame.instance_size,
            frame.instance_pos,
            frame.instance_rot,
            self._world_ids,
            self._world_cols,
            self._reach_limits,
          ],
          outputs=[self._reference],
          block_dim=lbvh.REDUCE_BLOCK,
          device=scene.device,
        )
      if self.raw_count > MAX_PROXIES and self._hist is not None and self._cutoff is not None and self._write_idx is not None:
        self._hist.zero_()
        self._write_idx.zero_()
        p.half.zero_()
        p.centre_reach2.zero_()
        wp.launch(
          score_proxies_kernel,
          dim=(nworld, self._ncam, self.raw_count),
          inputs=[
            int(scene.color_rule),
            scene.instance_type,
            frame.instance_mesh,
            frame.instance_size,
            frame.instance_material,
            frame.instance_color,
            frame.material_base_color,
            self._visible_slot,
            self._ray_slot,
            *self._mesh_boxes,
            self._round,
            frame.instance_visible,
            frame.instance_ray_visibility,
            frame.instance_pos,
            frame.instance_rot,
            camera_pos,
            camera_rot,
            self._use_visible,
            self._ids,
            self._columns,
            self._static_casts,
            self._reference,
            self._reach_limits,
          ],
          outputs=[self._hist],
          device=scene.device,
        )
        wp.launch(
          select_cutoff_kernel,
          dim=(nworld, self._ncam),
          inputs=[self._hist, self.count],
          outputs=[self._cutoff],
          device=scene.device,
        )
        wp.launch(
          gather_compact_kernel,
          dim=(nworld, self._ncam, self.raw_count),
          inputs=[
            int(scene.color_rule),
            scene.instance_type,
            frame.instance_mesh,
            frame.instance_size,
            frame.instance_material,
            frame.instance_color,
            frame.material_base_color,
            self._visible_slot,
            self._ray_slot,
            *self._mesh_boxes,
            self._round,
            self._kinds,
            frame.instance_visible,
            frame.instance_ray_visibility,
            frame.instance_pos,
            frame.instance_rot,
            camera_pos,
            camera_rot,
            self._use_visible,
            self._ids,
            self._columns,
            self._static_casts,
            self.count,
            self._cutoff,
            self._reference,
            self._reach_limits,
            self._write_idx,
          ],
          outputs=[p.centre, p.centre_reach2, p.axes, p.half, p.ellipsoid_r, p.kind],
          device=scene.device,
        )
      else:
        wp.launch(
          gather_kernel,
          dim=(nworld, self._ncam, self.count),
          inputs=[
            int(scene.color_rule),
            scene.instance_type,
            frame.instance_mesh,
            frame.instance_size,
            frame.instance_material,
            frame.instance_color,
            frame.material_base_color,
            self._visible_slot,
            self._ray_slot,
            *self._mesh_boxes,
            self._round,
            self._kinds,
            frame.instance_visible,
            frame.instance_ray_visibility,
            frame.instance_pos,
            frame.instance_rot,
            camera_pos,
            camera_rot,
            self._use_visible,
            self._ids,
            self._columns,
            self._static_casts,
            self.count,
            self._reference,
            self._reach_limits,
          ],
          outputs=[p.centre, p.centre_reach2, p.axes, p.half, p.ellipsoid_r, p.kind],
          device=scene.device,
        )
      wp.launch(
        group_kernel,
        dim=(nworld, self._ncam, p.ngroup),
        inputs=[p],
        outputs=[p.groups, p.group_min, p.group_max],
        device=scene.device,
      )
    return self.proxies


@final
class WritableRound:
  """The round flags (`round_meshes`) of the writable meshes' rows, classified on the device from
  each copy's vertices (`round_blocks_kernel`: `ROUND_BLOCK` per block, `round_flags_kernel`: per
  copy, kept), a sub-slot's row taking its copy's class while it has triangles, 0 else
  (`round_rows_kernel`). Its buffers hold every copy and sub-slot, and the blocks of the writable
  vertex segments at once (the pools grow: again)."""

  def __init__(self, work: ShapeWork, device: wp.Device) -> None:
    """Buffers for the copies and sub-slots of `work` (`DynamicMeshes.take_shapes`)."""
    self.device = device
    self.flags = wp.zeros(max(work.ncopy, 1), dtype=int, device=device)
    self._copies = wp.zeros(max(work.ncopy, 1), dtype=wp.vec4i, device=device)
    self._boxes = wp.zeros(max(work.ncopy, 1), dtype=_box7d, device=device)
    self._rows = wp.zeros(max(work.nslot, 1), dtype=wp.vec3i, device=device)
    self._nearest = self._blocks(work)

  def _blocks(self, work: ShapeWork) -> wp.array2d[wp.float64]:
    """The blocks of every copy at once: those of the writable vertex segments, one partial each."""
    return wp.zeros((-(-work.vertices // ROUND_BLOCK) + work.ncopy, 8), dtype=wp.float64, device=self.device)

  def write(self, work: ShapeWork, vert: wp.array[wp.vec3], mesh_round: wp.array[int]) -> None:
    """Classifies the copies of `work` from their vertices in `vert` and writes the rows of `work`
    into `mesh_round`; nothing for none."""
    if n := len(work.copies):
      centre, half, norm, flat = _round_box(work.bounds[:, 0], work.bounds[:, 1])
      count = np.where(flat, 0, work.count)  # flat or without vertices: 0
      blocks = -(-count // ROUND_BLOCK)
      if int(blocks.sum()) > self._nearest.shape[0]:
        self._nearest = self._blocks(work)
      _send(self._copies, np.stack([work.copies, work.vert, count, np.cumsum(blocks) - blocks], axis=1).astype(np.int32))
      _send(self._boxes, np.concatenate([centre, half, norm[:, None]], axis=1))
      if blocks.any():
        wp.launch_tiled(
          round_blocks_kernel,
          dim=(n, int(blocks.max())),
          inputs=[vert, self._copies, self._boxes],
          outputs=[self._nearest],
          block_dim=ROUND_BLOCK,
          device=self.device,
        )
      wp.launch_tiled(
        round_flags_kernel,
        dim=(n,),
        inputs=[self._copies, self._boxes, self._nearest, ROUND_GAP],
        outputs=[self.flags],
        block_dim=ROUND_BLOCK,
        device=self.device,
      )
    if r := len(work.rows):
      _send(self._rows, work.rows)
      wp.launch(round_rows_kernel, dim=r, inputs=[self._rows, self.flags], outputs=[mesh_round], device=self.device)


def round_meshes(points: list[np.ndarray]) -> np.ndarray:
  """(nmesh,) int32: 1 for a round mesh (`ROUND_GAP`: no vertex near its box's corners), 0 else
  (and for a mesh without vertices or a flat one)."""
  out = np.zeros(len(points), np.int32)
  corners = np.array([[(k >> a & 1) * 2.0 - 1.0 for a in range(3)] for k in range(8)])
  for m, pts in enumerate(points):
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if len(p) == 0:
      continue
    centre, half, norm_half, flat = _round_box(p.min(axis=0), p.max(axis=0))
    if flat:
      continue  # a plane's box has no volume to be round in
    unit = (p - centre) / half  # in [-1, 1]^3
    nearest = np.full(8, np.inf)
    for a in range(0, len(unit), 1 << 16):
      d2 = (((unit[a : a + (1 << 16), None, :] - corners[None]) * half) ** 2).sum(axis=2)
      nearest = np.minimum(nearest, d2.min(axis=0))
    out[m] = int(np.sqrt(nearest).mean() / norm_half >= ROUND_GAP)
  return out


def _round_box(lo: np.ndarray, hi: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
  """The box `round_meshes` takes of vertices of lowest and highest coordinates `lo`, `hi`
  ((..., 3), as float64): its centre, half extents, half diagonal and whether it is flat."""
  lo, hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
  half = 0.5 * (hi - lo)
  flat = np.any(half <= 1.0e-9 * np.maximum(half.max(axis=-1), 1.0e-30)[..., None], axis=-1)
  norm = np.sqrt(half[..., 0] * half[..., 0] + half[..., 1] * half[..., 1] + half[..., 2] * half[..., 2])
  return 0.5 * (lo + hi), half, norm, flat


def _static_points(meshes: Meshes) -> list[np.ndarray]:
  """`meshes.points`, without vertices for the writable meshes' rows (`ProxySet.refresh_meshes`
  classifies them)."""
  if meshes.writable is None:
    return meshes.points
  rows = {row for asset in meshes.writable.assets for copy in asset.copies for row in copy.rows}
  return [np.zeros((0, 3), np.float32) if m in rows else p for m, p in enumerate(meshes.points)]


def _send(dest: wp.array, values: np.ndarray) -> None:
  """Writes host `values` (rows of `dest`'s dtype) at the start of `dest`."""
  wp.copy(dest, wp.array(np.ascontiguousarray(values), dtype=dest.dtype, device="cpu"), count=len(values))


@wp.func
def _corner(k: int) -> wp.vec3d:
  """Corner k of the box [-1, 1]^3 (`round_meshes`' order: bit a of k sets axis a)."""
  return wp.vec3d(wp.float64((k & 1) * 2 - 1), wp.float64((k >> 1 & 1) * 2 - 1), wp.float64((k >> 2 & 1) * 2 - 1))


@wp.kernel(module="unique", module_options=_EXACT)
def round_blocks_kernel(
  # In:
  vert: wp.array[wp.vec3],
  copies: wp.array[wp.vec4i],
  boxes: wp.array[_box7d],
  # Out:
  nearest: wp.array2d[wp.float64],
) -> None:
  """Block b of changed copy d (`copies`: its copy, first row in `vert`, vertex count (0: flat),
  first block; `boxes`: `_round_box`): the nearest squared distance of its `ROUND_BLOCK` vertices
  to each corner of the box (`round_meshes`' arithmetic), row first + b of `nearest`."""
  d, b, lane = wp.tid()
  copy = copies[d]
  first = b * wp.static(ROUND_BLOCK)
  if first >= copy[2]:
    return
  box = boxes[d]
  centre = wp.vec3d(box[0], box[1], box[2])
  half = wp.vec3d(box[3], box[4], box[5])
  best = _vec8d(wp.float64(wp.inf))
  end = wp.min(first + wp.static(ROUND_BLOCK), copy[2])
  i = first + lane
  while i < end:
    unit = wp.cw_div(wp.vec3d(vert[copy[1] + i]) - centre, half)
    for k in range(8):
      t = wp.cw_mul(unit - _corner(k), half)
      best[k] = wp.min(best[k], t[0] * t[0] + t[1] * t[1] + t[2] * t[2])
    i += wp.block_dim()
  for k in range(8):
    low = wp.tile_min(wp.tile(best[k]))[0]
    if lane == 0:
      nearest[copy[3] + b, k] = low


@wp.kernel(module="unique", module_options=_EXACT)
def round_flags_kernel(
  # In:
  copies: wp.array[wp.vec4i],
  boxes: wp.array[_box7d],
  nearest: wp.array2d[wp.float64],
  gap: wp.float64,
  # Out:
  flags: wp.array[int],
) -> None:
  """Changed copy d's class (`round_meshes`: the mean distance of the box's corners to their
  nearest vertices over its half diagonal at least `gap`; 0 without vertices or flat: vertex
  count 0) from its blocks' rows of `nearest` (`round_blocks_kernel`), in `flags` (per copy)."""
  d, lane = wp.tid()
  copy = copies[d]
  if copy[2] == 0:
    if lane == 0:
      flags[copy[0]] = 0
    return
  blocks = (copy[2] + wp.static(ROUND_BLOCK - 1)) // wp.static(ROUND_BLOCK)
  best = _vec8d(wp.float64(wp.inf))
  j = lane
  while j < blocks:
    for k in range(8):
      best[k] = wp.min(best[k], nearest[copy[3] + j, k])
    j += wp.block_dim()
  dist = _vec8d()
  for k in range(8):
    dist[k] = wp.sqrt(wp.tile_min(wp.tile(best[k]))[0])
  if lane == 0:
    # numpy's pairwise order of the mean of eight
    mean = ((dist[0] + dist[1]) + (dist[2] + dist[3])) + ((dist[4] + dist[5]) + (dist[6] + dist[7]))
    flags[copy[0]] = wp.where(mean / wp.float64(8.0) / boxes[d][6] >= gap, 1, 0)


@wp.kernel(module="unique", enable_backward=False)
def round_rows_kernel(
  # In:
  rows: wp.array[wp.vec3i],
  flags: wp.array[int],
  # Out:
  mesh_round: wp.array[int],
) -> None:
  """Row r of `rows` (a mesh row, its copy, 1 with triangles) takes its copy's class, 0 without
  triangles."""
  r = wp.tid()
  row = rows[r]
  mesh_round[row[0]] = wp.where(row[2] != 0, flags[row[1]], 0)


def _kinds(types: np.ndarray) -> np.ndarray:
  """(n,) int32 proxy kinds of instances of ShapeTypes `types`."""
  kind = np.full(len(types), KIND_BOX, np.int32)
  kind[types == int(ShapeType.SPHERE)] = KIND_SPHERE
  kind[(types == int(ShapeType.CAPSULE)) | (types == int(ShapeType.CYLINDER))] = KIND_ROUND
  kind[types == int(ShapeType.ELLIPSOID)] = KIND_ELLIPSOID
  return kind


@wp.func
def depth_at(
  # In:
  out: OutputArrays,
  world: int,
  adr: int,
) -> float:
  """The depth output at pixel `adr` [m] (float32 or float16; radial depth read as planar, close
  enough at a pixel's reach); 0 for a miss (zero, inf or beyond float16)."""
  z = float(0.0)
  if out_half(out.half, wp.static(OUT_DEPTH)):
    z = float(f16s(out, out.table.depth16, 1)[world, adr])
  else:
    z = f32s(out, out.table.depth)[world, adr]
  if not (z > 0.0 and z < 1.0e30):
    return 0.0
  return z


@wp.func
def _bundle_point(
  # In:
  out: OutputArrays,
  proxies: Proxies,
  world: int,
  cam: int,
  base: int,
  width: int,
  height: int,
  x: int,
  y: int,
  jitter: wp.vec2,
) -> tuple[wp.vec3, wp.vec3, bool]:
  """(view-space point, view-space ray direction, valid) of ray-bundle camera pixel `(x, y)`
  from radial depth (`primary.bundle_ray_core`)."""
  if x < 0 or x >= width or y < 0 or y >= height:
    return wp.vec3(0.0), wp.vec3(0.0), False
  z = depth_at(out, world, base + y * width + x)
  if z <= 0.0:
    return wp.vec3(0.0), wp.vec3(0.0), False
  ray_dir, ray_org = primary.bundle_ray_core(
    proxies.ray_res,
    proxies.ray_adr,
    proxies.ray_direction,
    proxies.ray_origin,
    proxies.ray_world_stride,
    cam,
    world,
    width,
    height,
    x,
    y,
    1,
    0,
    0,
    jitter,
  )
  if wp.length_sq(ray_dir) <= 0.0:
    return wp.vec3(0.0), wp.vec3(0.0), False
  return ray_org + ray_dir * z, ray_dir, True


@wp.func
def _point(
  # In:
  out: OutputArrays,
  world: int,
  base: int,
  pix: camera.Pixel,
  x: int,
  y: int,
) -> tuple[wp.vec3, bool]:
  """(view-space point, valid) of camera pixel (x, y) using the camera's actual projection
  (perspective, intrinsics, OpenCV distortion, orthographic, fisheye)."""
  if x < 0 or x >= pix.width or y < 0 or y >= pix.height:
    return wp.vec3(0.0), False
  z = depth_at(out, world, base + y * pix.width + x)
  if z <= 0.0:
    return wp.vec3(0.0), False
  p = pix
  p.px = x
  p.py = y
  if p.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE)):
    ray_dir, ok = camera.double_sphere_frame_ray(p, 1, 0, 0)
    if not ok:
      return wp.vec3(0.0), False
    return ray_dir * z, True
  if p.lens.projection == wp.static(int(ProjectionType.FISHEYE)):
    ray_dir, ok = camera.fisheye_frame_ray(p, 1, 0, 0)
    if not ok:
      return wp.vec3(0.0), False
    return ray_dir * z, True
  if p.lens.projection == wp.static(int(ProjectionType.FTHETA)):
    ray_dir, ok = camera.ftheta_frame_ray(p, 1, 0, 0)
    if not ok:
      return wp.vec3(0.0), False
    return ray_dir * z, True
  ray_dir, ray_offset = camera.distorted_frame_ray(p, 1, 0, 0)
  if p.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    return ray_offset + ray_dir * z, True
  if out_on(out.bits, wp.static(OUT_DEPTH_RADIAL)):
    return ray_dir * z, True
  return ray_dir * (z / wp.max(-ray_dir[2], 1.0e-6)), True


@wp.func
def _step(
  # In:
  p: wp.vec3,
  a: wp.vec3,
  a_ok: bool,
  b: wp.vec3,
  b_ok: bool,
) -> wp.vec3:
  """The smaller of the steps p -> a and b -> p by distance (the side that crosses no silhouette;
  an invalid neighbour never)."""
  da = wp.where(a_ok, wp.length(a - p), 1.0e30)
  db = wp.where(b_ok, wp.length(p - b), 1.0e30)
  return wp.where(da <= db, a - p, p - b)


@wp.func(inline=True)
def _fast_acos(x: float) -> float:
  """4-term Abramowitz & Stegun 4.4.45 minimax `acos` (`6.8e-5 rad` max error over `[-1, 1]`,
  zero transcendental `acos` instructions)."""
  neg = wp.where(x < 0.0, 1.0, 0.0)
  ax = wp.clamp(wp.abs(x), 0.0, 1.0)
  r = ((-0.0187293 * ax + 0.0742610) * ax - 0.2121144) * ax + 1.5707288
  r = r * wp.sqrt(1.0 - ax)
  return wp.where(neg > 0.5, wp.static(math.pi) - r, r)


@wp.func(inline=True)
def _edge(
  # In:
  n: wp.vec3,
  a: wp.vec3,
  b: wp.vec3,
) -> float:
  """One silhouette edge's term of the projected solid angle: n . normalize(a x b) x angle(a, b)
  (a, b unit directions)."""
  cr = wp.cross(a, b)
  len_cr = wp.length(cr)
  if len_cr <= 1.0e-12:
    return 0.0
  return wp.dot(n, cr) / len_cr * _fast_acos(wp.dot(a, b))


@wp.func(inline=True)
def _clipped_edge_d(
  # In:
  n: wp.vec3,
  a: wp.vec3,
  b: wp.vec3,
  da: float,
  db: float,
  w: float,
) -> tuple[float, wp.vec3, bool, wp.vec3, bool]:
  """Clips unit-sphere edge `(a, b)` with precomputed `(da, db) = (n . a, n . b)` to the upper
  hemisphere `n . v >= 0`: returns `(signed integral * w, exit, has_exit, enter, has_enter)`."""
  zero = wp.vec3(0.0)
  ea = zero
  eb = zero
  valid = False
  ex = zero
  hx = False
  en = zero
  hn = False
  if da > 0.0 and db > 0.0:
    ea = a
    eb = b
    valid = True
  elif da > 0.0 and db <= 0.0:
    c = a * (-db) + b * da
    lc = wp.length(c)
    if lc > 1.0e-12:
      c = c / lc
      ea = a
      eb = c
      valid = True
      ex = c
      hx = True
    else:
      ex = a
      hx = True
  elif da <= 0.0 and db > 0.0:
    c = b * (-da) + a * db
    lc = wp.length(c)
    if lc > 1.0e-12:
      c = c / lc
      ea = c
      eb = b
      valid = True
      en = c
      hn = True
    else:
      en = b
      hn = True
  val = float(0.0)
  if valid:
    val = w * _edge(n, ea, eb)
  return val, ex, hx, en, hn


@wp.func
def box_occlusion(
  # In:
  p: wp.vec3,
  n: wp.vec3,
  half: wp.vec3,
) -> float:
  """The form factor of the box of `half` extents about the origin seen from point p (outside it)
  with normal n, both in the box frame: its silhouette hexagon clipped to the tangent-plane
  hemisphere `n . v >= 0` (exact projected solid angle / pi, no horizon leak). Fully unrolled in
  registers (0 B `.local` stack spills) with an above-horizon fast path and 4-term minimax acos."""
  f = wp.vec3(
    half[0] * wp.where(p[0] >= 0.0, 1.0, -1.0),
    half[1] * wp.where(p[1] >= 0.0, 1.0, -1.0),
    half[2] * wp.where(p[2] >= 0.0, 1.0, -1.0),
  )
  s = wp.vec3(
    wp.where(half[0] >= wp.abs(p[0]), 1.0, -1.0),
    wp.where(half[1] >= wp.abs(p[1]), 1.0, -1.0),
    wp.where(half[2] >= wp.abs(p[2]), 1.0, -1.0),
  )
  v0 = wp.normalize(wp.cw_mul(wp.vec3(1.0, 1.0, -1.0), f) - p)
  v1 = wp.normalize(wp.cw_mul(wp.vec3(1.0, s[0], s[0]), f) - p)
  v2 = wp.normalize(wp.cw_mul(wp.vec3(1.0, -1.0, 1.0), f) - p)
  v3 = wp.normalize(wp.cw_mul(wp.vec3(s[2], s[2], 1.0), f) - p)
  v4 = wp.normalize(wp.cw_mul(wp.vec3(-1.0, 1.0, 1.0), f) - p)
  v5 = wp.normalize(wp.cw_mul(wp.vec3(s[1], 1.0, s[1]), f) - p)

  neg_p = -p
  orient = (
    wp.dot(neg_p, wp.cross(v0, v1))
    + wp.dot(neg_p, wp.cross(v1, v2))
    + wp.dot(neg_p, wp.cross(v2, v3))
    + wp.dot(neg_p, wp.cross(v3, v4))
    + wp.dot(neg_p, wp.cross(v4, v5))
    + wp.dot(neg_p, wp.cross(v5, v0))
  )
  w = wp.where(orient >= 0.0, 1.0, -1.0)

  d0 = wp.dot(n, v0)
  d1 = wp.dot(n, v1)
  d2 = wp.dot(n, v2)
  d3 = wp.dot(n, v3)
  d4 = wp.dot(n, v4)
  d5 = wp.dot(n, v5)

  # Fast path: entire silhouette hexagon lies strictly above the tangent plane (zero clipping).
  if d0 > 0.0 and d1 > 0.0 and d2 > 0.0 and d3 > 0.0 and d4 > 0.0 and d5 > 0.0:
    total = w * (
      _edge(n, v0, v1)
      + _edge(n, v1, v2)
      + _edge(n, v2, v3)
      + _edge(n, v3, v4)
      + _edge(n, v4, v5)
      + _edge(n, v5, v0)
    )
    return wp.max(total, 0.0) * wp.static(_INV_TWO_PI)

  # Straddling horizon: explicitly unrolled 6 edges in registers (no mat_t<6,3> dynamic indexing).
  t0, ex0, hx0, en0, hn0 = _clipped_edge_d(n, v0, v1, d0, d1, w)
  t1, ex1, hx1, en1, hn1 = _clipped_edge_d(n, v1, v2, d1, d2, w)
  t2, ex2, hx2, en2, hn2 = _clipped_edge_d(n, v2, v3, d2, d3, w)
  t3, ex3, hx3, en3, hn3 = _clipped_edge_d(n, v3, v4, d3, d4, w)
  t4, ex4, hx4, en4, hn4 = _clipped_edge_d(n, v4, v5, d4, d5, w)
  t5, ex5, hx5, en5, hn5 = _clipped_edge_d(n, v5, v0, d5, d0, w)

  total = t0 + t1 + t2 + t3 + t4 + t5
  c_exit = wp.vec3(0.0)
  c_enter = wp.vec3(0.0)
  c_exit = wp.where(hx0, ex0, c_exit)
  c_exit = wp.where(hx1, ex1, c_exit)
  c_exit = wp.where(hx2, ex2, c_exit)
  c_exit = wp.where(hx3, ex3, c_exit)
  c_exit = wp.where(hx4, ex4, c_exit)
  c_exit = wp.where(hx5, ex5, c_exit)
  c_enter = wp.where(hn0, en0, c_enter)
  c_enter = wp.where(hn1, en1, c_enter)
  c_enter = wp.where(hn2, en2, c_enter)
  c_enter = wp.where(hn3, en3, c_enter)
  c_enter = wp.where(hn4, en4, c_enter)
  c_enter = wp.where(hn5, en5, c_enter)
  has_exit = hx0 or hx1 or hx2 or hx3 or hx4 or hx5
  has_enter = hn0 or hn1 or hn2 or hn3 or hn4 or hn5
  if has_exit and has_enter:
    total += _fast_acos(wp.dot(c_exit, c_enter))
  return wp.max(total, 0.0) * wp.static(_INV_TWO_PI)


@wp.func
def sphere_occlusion(
  # In:
  d: wp.vec3,
  n: wp.vec3,
  radius: float,
) -> float:
  """The form factor of a sphere of `radius` at offset d from a point with normal n, the sphere
  above the tangent plane: cos(theta) (r / |d|)^2 (Quilez, "sphere ambient occlusion")."""
  l2 = wp.dot(d, d)
  if l2 <= 0.0:
    return 0.0
  return wp.max(wp.dot(n, d), 0.0) * radius * radius / (l2 * wp.sqrt(l2))


@wp.func
def _ellipsoid_occlusion_r(
  # In:
  local: wp.vec3,
  n: wp.vec3,
  semi: wp.vec3,
  r: float,
) -> float:
  """`ellipsoid_occlusion` with precomputed `r = cbrt(semi.x * semi.y * semi.z)` (0 `wp.pow`)."""
  if r <= 0.0 or semi[0] <= 0.0 or semi[1] <= 0.0 or semi[2] <= 0.0:
    return 0.0
  stretch = wp.cw_div(wp.vec3(r), semi)
  q = wp.cw_mul(local, stretch)
  m = wp.cw_div(n, stretch)
  if wp.length_sq(m) <= 0.0:
    return 0.0
  return sphere_occlusion(-q, wp.normalize(m), r)


@wp.func
def ellipsoid_occlusion(
  # In:
  local: wp.vec3,
  n: wp.vec3,
  semi: wp.vec3,
) -> float:
  """The form factor of the ellipsoid of semi-axes `semi` about the origin seen from point `local`
  with normal n (both in its frame), approximated as `sphere_occlusion` of the sphere of the same
  volume in the frame where the ellipsoid is that sphere (the point scaled, the normal by the
  inverse transpose): round and stretched like the ellipsoid, exact for a sphere."""
  if semi[0] <= 0.0 or semi[1] <= 0.0 or semi[2] <= 0.0:
    return 0.0
  r = wp.pow(semi[0] * semi[1] * semi[2], 1.0 / 3.0)
  return _ellipsoid_occlusion_r(local, n, semi, r)


@wp.func
def _inside(
  # In:
  kind: int,
  local: wp.vec3,
  half: wp.vec3,
) -> bool:
  """Whether `local` (in the proxy's frame) lies within INSIDE times the proxy's true shape (the
  kinds above): on the dynamic object itself."""
  a = wp.vec3(wp.abs(local[0]), wp.abs(local[1]), wp.abs(local[2]))
  if kind == wp.static(KIND_SPHERE):
    return wp.length_sq(local) <= wp.static(INSIDE * INSIDE) * half[0] * half[0]
  if kind == wp.static(KIND_ELLIPSOID):
    if half[0] <= 0.0 or half[1] <= 0.0 or half[2] <= 0.0:
      return False
    e = wp.cw_div(local, half * wp.static(1.0 / ROUND))
    return wp.length_sq(e) <= wp.static(INSIDE * INSIDE)
  if kind == wp.static(KIND_ROUND):
    r = half[0] * wp.static(INSIDE / ROUND)
    return local[0] * local[0] + local[1] * local[1] <= r * r and a[2] <= half[2] * wp.static(INSIDE)
  return a[0] <= half[0] * wp.static(INSIDE) and a[1] <= half[1] * wp.static(INSIDE) and a[2] <= half[2] * wp.static(INSIDE)


@wp.func
def _eval_group_proxies(
  # In:
  proxies: Proxies,
  world: int,
  first: int,
  g: int,
  p: wp.vec3,
  n: wp.vec3,
  visible: float,
) -> float:
  """Accumulates proxy visibility for group `g` using packed `centre_reach2` early distance cull."""
  has_cr2 = proxies.centre_reach2.shape[0] > 0
  end_k = wp.min((g + 1) * wp.static(GROUP), proxies.count)
  for k in range(g * wp.static(GROUP), end_k):
    i = first + k
    if has_cr2:
      cr = proxies.centre_reach2[world, i]
      reach2 = cr[3]
      if reach2 <= 0.0:
        continue
      d = wp.vec3(cr[0], cr[1], cr[2]) - p
      l2 = wp.dot(d, d)
      if l2 >= reach2:
        continue
      half = proxies.half[world, i]
    else:
      half = proxies.half[world, i]
      d = proxies.centre[world, i] - p
      r2 = wp.dot(half, half)
      l2 = wp.dot(d, d)
      reach2 = wp.static(REACH * REACH) * r2
      if l2 >= reach2 or r2 <= 0.0:
        continue
    axes = proxies.axes[world, i]
    local = -(axes @ d)  # p in the proxy's frame
    kind = proxies.kind[world, i]
    if _inside(kind, local, half):
      continue
    # The proxy's support along n: entirely below the tangent plane, it covers nothing.
    an = axes @ n
    if wp.dot(n, d) + wp.abs(an[0]) * half[0] + wp.abs(an[1]) * half[1] + wp.abs(an[2]) * half[2] <= 0.0:
      continue
    occ = float(0.0)
    if kind == wp.static(KIND_SPHERE):
      occ = sphere_occlusion(d, n, half[0])
    elif kind == wp.static(KIND_ELLIPSOID):
      occ = _ellipsoid_occlusion_r(local, an, half * wp.static(1.0 / ROUND), proxies.ellipsoid_r[world, i])
    else:
      occ = box_occlusion(local, an, half)
    visible *= 1.0 - wp.clamp(occ, 0.0, 1.0) * (1.0 - l2 / reach2)
  return visible


@wp.func(inline=True)
def _group_contains(
  # In:
  proxies: Proxies,
  world: int,
  slot: int,
  p: wp.vec3,
) -> bool:
  """Tests point `p` against group `slot`'s tight view-space AABB (if present) and reach sphere."""
  if proxies.group_min.shape[0] > 0:
    gmin = proxies.group_min[world, slot]
    gmax = proxies.group_max[world, slot]
    if (
      p[0] < gmin[0]
      or p[0] > gmax[0]
      or p[1] < gmin[1]
      or p[1] > gmax[1]
      or p[2] < gmin[2]
      or p[2] > gmax[2]
    ):
      return False
  sphere = proxies.groups[world, slot]
  return wp.length_sq(wp.vec3(sphere[0], sphere[1], sphere[2]) - p) < sphere[3] * sphere[3]


@wp.func
def _hit_groups_mask(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  base_bin: int,
  listed: int,
  p: wp.vec3,
) -> int:
  """Single-pass group-reach test returning a bitmask over `bins` entries (`0`: no group in reach;
  `-1`: overflow bin `listed < 0` with at least one group in reach)."""
  gbase = cam * proxies.ngroup
  if listed < 0:
    for g in range(proxies.ngroup):
      if _group_contains(proxies, world, gbase + g, p):
        return -1
    return 0
  mask = int(0)
  for j in range(listed):
    g = proxies.bins[world, base_bin + 1 + j]
    if _group_contains(proxies, world, gbase + g, p):
      mask = mask | (1 << j)
  return mask


@wp.func
def _proxy_visibility_masked(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  base_bin: int,
  listed: int,
  hit_mask: int,
  p: wp.vec3,
  n: wp.vec3,
) -> float:
  """Evaluates proxy visibility only for groups accepted by `_hit_groups_mask` (zero duplicate
  `bins`/`groups` sphere tests)."""
  visible = float(1.0)
  first = cam * proxies.count
  gbase = cam * proxies.ngroup
  if hit_mask < 0:
    for g in range(proxies.ngroup):
      if _group_contains(proxies, world, gbase + g, p):
        visible = _eval_group_proxies(proxies, world, first, g, p, n, visible)
    return visible
  for j in range(listed):
    if (hit_mask & (1 << j)) != 0:
      g = proxies.bins[world, base_bin + 1 + j]
      visible = _eval_group_proxies(proxies, world, first, g, p, n, visible)
  return visible


@wp.func
def proxy_visibility(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  x: int,
  y: int,
  p: wp.vec3,
  n: wp.vec3,
) -> float:
  """The visible fraction (1: open) of view-space point p with normal n of camera pixel (x, y)
  under the proxies of its tile's bin (module doc); 1 for a point inside a proxy (on a dynamic
  object)."""
  tile = (y // wp.static(TILE)) * proxies.tiles_x[cam] + x // wp.static(TILE)
  base_bin = (cam * proxies.max_tiles + tile) * wp.static(BIN)
  listed = proxies.bins[world, base_bin]
  if listed == 0:
    return 1.0
  mask = _hit_groups_mask(proxies, world, cam, base_bin, listed, p)
  if mask == 0:
    return 1.0
  return _proxy_visibility_masked(proxies, world, cam, base_bin, listed, mask, p, n)


@wp.func
def _read_vec3(
  # In:
  out: OutputArrays,
  bit: int,
  ptr32: wp.uint64,
  ptr16: wp.uint64,
  world: int,
  adr: int,
) -> wp.vec3:
  """Reads a float32 or float16 vec3 output buffer at `(world, adr)`."""
  if out_half(out.half, bit):
    return wp.vec3(vec3hs(out, ptr16)[world, adr])
  return vec3s(out, ptr32)[world, adr]


@wp.func
def _read_hdr(
  # In:
  out: OutputArrays,
  world: int,
  adr: int,
) -> wp.vec3:
  """Reads the unexposed HDR buffer at `(world, adr)`."""
  if out_on(out.bits, wp.static(OUT_HDR_SQRT)):
    s = wp.vec3(vec3hs(out, out.table.hdr16)[world, adr])
    return wp.cw_mul(s, s)
  if out_half(out.half, wp.static(OUT_HDR)):
    return wp.vec3(vec3hs(out, out.table.hdr16)[world, adr])
  return vec3s(out, out.table.hdr)[world, adr]


@wp.func
def _indirect_share(
  # In:
  c: wp.vec3,
  out: OutputArrays,
  world: int,
  adr: int,
) -> wp.vec3:
  """Per-channel share of pixel `adr`'s light that is indirect (occluded by contact AO).

  Uses the exact `direct` / `indirect` outputs when present; otherwise normalises by `albedo` when
  present so dark albedos in direct sunlight are not double-shadowed, falling back to
  `AMBIENT_LEVEL` on exposed luminance when no guide buffer is written."""
  has_direct = out_on(out.bits, wp.static(OUT_DIRECT))
  has_indirect = out_on(out.bits, wp.static(OUT_INDIRECT))
  emis = wp.vec3(0.0)
  if out_on(out.bits, wp.static(OUT_EMISSION)):
    emis = wp.max(_read_vec3(out, wp.static(OUT_EMISSION), out.table.emission, out.table.emission16, world, adr), wp.vec3(0.0))
  if has_direct and has_indirect:
    direct = wp.max(_read_vec3(out, wp.static(OUT_DIRECT), out.table.direct, out.table.direct16, world, adr), wp.vec3(0.0))
    indirect = wp.max(
      _read_vec3(out, wp.static(OUT_INDIRECT), out.table.indirect, out.table.indirect16, world, adr), wp.vec3(0.0)
    )
    total = direct + indirect + emis
    return wp.vec3(
      wp.where(total[0] > 1.0e-12, wp.clamp(indirect[0] / wp.max(total[0], 1.0e-12), 0.0, 1.0), 0.0),
      wp.where(total[1] > 1.0e-12, wp.clamp(indirect[1] / wp.max(total[1], 1.0e-12), 0.0, 1.0), 0.0),
      wp.where(total[2] > 1.0e-12, wp.clamp(indirect[2] / wp.max(total[2], 1.0e-12), 0.0, 1.0), 0.0),
    )
  if has_indirect and out_on(out.bits, wp.static(OUT_HDR)):
    indirect = wp.max(
      _read_vec3(out, wp.static(OUT_INDIRECT), out.table.indirect, out.table.indirect16, world, adr), wp.vec3(0.0)
    )
    hdr = wp.max(_read_hdr(out, world, adr), wp.vec3(0.0))
    return wp.vec3(
      wp.where(hdr[0] > 1.0e-12, wp.clamp(indirect[0] / wp.max(hdr[0], 1.0e-12), 0.0, 1.0), 0.0),
      wp.where(hdr[1] > 1.0e-12, wp.clamp(indirect[1] / wp.max(hdr[1], 1.0e-12), 0.0, 1.0), 0.0),
      wp.where(hdr[2] > 1.0e-12, wp.clamp(indirect[2] / wp.max(hdr[2], 1.0e-12), 0.0, 1.0), 0.0),
    )
  if has_direct and out_on(out.bits, wp.static(OUT_HDR)):
    direct = wp.max(_read_vec3(out, wp.static(OUT_DIRECT), out.table.direct, out.table.direct16, world, adr), wp.vec3(0.0))
    hdr = wp.max(_read_hdr(out, world, adr), wp.vec3(0.0))
    indirect = wp.max(hdr - direct - emis, wp.vec3(0.0))
    return wp.vec3(
      wp.where(hdr[0] > 1.0e-12, wp.clamp(indirect[0] / wp.max(hdr[0], 1.0e-12), 0.0, 1.0), 0.0),
      wp.where(hdr[1] > 1.0e-12, wp.clamp(indirect[1] / wp.max(hdr[1], 1.0e-12), 0.0, 1.0), 0.0),
      wp.where(hdr[2] > 1.0e-12, wp.clamp(indirect[2] / wp.max(hdr[2], 1.0e-12), 0.0, 1.0), 0.0),
    )
  lum = color.luminance(c)
  if out_on(out.bits, wp.static(OUT_ALBEDO)):
    albedo = _read_vec3(out, wp.static(OUT_ALBEDO), out.table.albedo, out.table.albedo16, world, adr)
    alb_y = wp.clamp(color.luminance(albedo), 0.05, 1.0)
    irrad = lum / alb_y
    ref_irrad = wp.static(AMBIENT_LEVEL * 2.0)  # matches AMBIENT_LEVEL at 50 % albedo
    return wp.vec3(wp.where(irrad > ref_irrad, ref_irrad / wp.max(irrad, 1.0e-30), 1.0))
  return wp.vec3(wp.where(lum > wp.static(AMBIENT_LEVEL), wp.static(AMBIENT_LEVEL) / wp.max(lum, 1.0e-30), 1.0))


@wp.func(inline=True)
def _pinhole_point(
  # In:
  out: OutputArrays,
  world: int,
  base: int,
  width: int,
  height: int,
  x: int,
  y: int,
  sx: float,
  bx: float,
  sy: float,
  by: float,
) -> tuple[wp.vec3, bool]:
  """Fast 4-op undistorted perspective planar-depth unprojection for pixel `(x, y)`."""
  if x < 0 or x >= width or y < 0 or y >= height:
    return wp.vec3(0.0), False
  z = depth_at(out, world, base + y * width + x)
  if z <= 0.0:
    return wp.vec3(0.0), False
  return wp.vec3((float(x) * sx + bx) * z, (float(y) * sy + by) * z, -z), True


@wp.func(inline=True)
def _normal_from_neighbors(
  # In:
  p: wp.vec3,
  px1: wp.vec3,
  ok_x1: bool,
  px0: wp.vec3,
  ok_x0: bool,
  py0: wp.vec3,
  ok_y0: bool,
  py1: wp.vec3,
  ok_y1: bool,
  is_ortho: bool,
) -> tuple[wp.vec3, bool]:
  """Computes camera-facing surface normal from 4 already-unprojected neighbor view-space points."""
  if not (ok_x1 or ok_x0) or not (ok_y0 or ok_y1):
    return wp.vec3(0.0), False
  dx = _step(p, px1, ok_x1, px0, ok_x0)
  dy = _step(p, py0, ok_y0, py1, ok_y1)
  n = wp.cross(dx, dy)
  if wp.length_sq(n) <= 0.0:
    return wp.vec3(0.0), False
  n = wp.normalize(n)
  view = wp.where(is_ortho, wp.vec3(0.0, 0.0, 1.0), -p)
  if wp.dot(n, view) < 0.0:
    n = -n
  return n, True


@wp.func
def _normal_from_point(
  # In:
  out: OutputArrays,
  world: int,
  base: int,
  pix: camera.Pixel,
  x: int,
  y: int,
  p: wp.vec3,
) -> tuple[wp.vec3, bool]:
  """View-space surface normal facing the camera at pixel (x, y) given its already-unprojected
  view-space point `p`."""
  px1, ok_x1 = _point(out, world, base, pix, x + 1, y)
  px0, ok_x0 = _point(out, world, base, pix, x - 1, y)
  py0, ok_y0 = _point(out, world, base, pix, x, y - 1)
  py1, ok_y1 = _point(out, world, base, pix, x, y + 1)
  is_ortho = pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
  return _normal_from_neighbors(p, px1, ok_x1, px0, ok_x0, py0, ok_y0, py1, ok_y1, is_ortho)


@wp.func
def surface(
  # In:
  out: OutputArrays,
  world: int,
  base: int,
  pix: camera.Pixel,
  x: int,
  y: int,
) -> tuple[wp.vec3, wp.vec3, bool]:
  """(view-space point, normal facing the camera, found) of camera pixel (x, y) from the depth
  output (`base`: the camera's first pixel index; not found: a miss or no usable normal)."""
  p, ok = _point(out, world, base, pix, x, y)
  if not ok:
    return p, wp.vec3(0.0), False
  n, n_ok = _normal_from_point(out, world, base, pix, x, y, p)
  return p, n, n_ok


@wp.func
def pixel_visibility(
  # In:
  out: OutputArrays,
  proxies: Proxies,
  lens: Lens,
  world: int,
  cam: int,
  base: int,
  x: int,
  y: int,
  width: int,
  height: int,
  jitter: wp.vec2,
) -> float:
  """Raw geometric contact AO visibility in `[0, 1]` (`1.0`: unoccluded / sky / outside reach)
  at pixel `(x, y)` with sky early-out, fast affine pinhole unprojection, tight group AABB culling,
  and single-loop `bins`/`groups` traversal."""
  if proxies.count == 0 or not out_on(out.bits, wp.static(OUT_DEPTH)):
    return 1.0
  # Early-out on empty screen tiles BEFORE any depth reads or camera unprojections.
  tile = (y // wp.static(TILE)) * proxies.tiles_x[cam] + x // wp.static(TILE)
  base_bin = (cam * proxies.max_tiles + tile) * wp.static(BIN)
  listed = proxies.bins[world, base_bin]
  if listed == 0:
    return 1.0
  # Early-out on sky / miss pixels BEFORE constructing camera projection parameters.
  z_center = depth_at(out, world, base + y * width + x)
  if z_center <= 0.0:
    return 1.0
  is_bundle = proxies.is_bundle != 0
  if is_bundle:
    p, ray_dir, ok = _bundle_point(out, proxies, world, cam, base, width, height, x, y, jitter)
    if not ok:
      return 1.0
    hit_mask = _hit_groups_mask(proxies, world, cam, base_bin, listed, p)
    if hit_mask == 0:
      return 1.0
    px1, _d1, ok_x1 = _bundle_point(out, proxies, world, cam, base, width, height, x + 1, y, jitter)
    px0, _d0, ok_x0 = _bundle_point(out, proxies, world, cam, base, width, height, x - 1, y, jitter)
    py0, _dy0, ok_y0 = _bundle_point(out, proxies, world, cam, base, width, height, x, y - 1, jitter)
    py1, _dy1, ok_y1 = _bundle_point(out, proxies, world, cam, base, width, height, x, y + 1, jitter)
    n, n_ok = _normal_from_neighbors(p, px1, ok_x1, px0, ok_x0, py0, ok_y0, py1, ok_y1, False)
    if not n_ok:
      return 1.0
    if wp.dot(n, -ray_dir) < 0.0:
      n = -n
    return _proxy_visibility_masked(proxies, world, cam, base_bin, listed, hit_mask, p, n)
  fovy = batched(proxies.fovy, world, cam)
  intr = batched(proxies.intrinsics, world, cam)
  dist = batched(proxies.distortion, world, cam)
  fast_pinhole = (
    not is_bundle
    and lens.projection == wp.static(int(ProjectionType.PERSPECTIVE))
    and wp.length_sq(dist) == 0.0
    and not out_on(out.bits, wp.static(OUT_DEPTH_RADIAL))
  )
  if fast_pinhole:
    znear = camera.image_plane(lens)
    win = camera.camera_window(lens.projection, fovy, lens.sensorsize, intr, width, height, znear)
    inv_z = 1.0 / znear
    inv_w = 1.0 / float(width)
    inv_h = 1.0 / float(height)
    dx_w = (win[1] - win[0]) * inv_w
    dy_w = (win[3] - win[2]) * inv_h
    sx = dx_w * inv_z
    bx = (win[0] + dx_w * (0.5 + jitter[0])) * inv_z
    sy = dy_w * inv_z
    by = (win[2] + dy_w * (0.5 + jitter[1])) * inv_z
    p = wp.vec3((float(x) * sx + bx) * z_center, (float(y) * sy + by) * z_center, -z_center)
    hit_mask = _hit_groups_mask(proxies, world, cam, base_bin, listed, p)
    if hit_mask == 0:
      return 1.0
    px1, ok_x1 = _pinhole_point(out, world, base, width, height, x + 1, y, sx, bx, sy, by)
    px0, ok_x0 = _pinhole_point(out, world, base, width, height, x - 1, y, sx, bx, sy, by)
    py0, ok_y0 = _pinhole_point(out, world, base, width, height, x, y - 1, sx, bx, sy, by)
    py1, ok_y1 = _pinhole_point(out, world, base, width, height, x, y + 1, sx, bx, sy, by)
    n, n_ok = _normal_from_neighbors(p, px1, ok_x1, px0, ok_x0, py0, ok_y0, py1, ok_y1, False)
    if not n_ok:
      return 1.0
    return _proxy_visibility_masked(proxies, world, cam, base_bin, listed, hit_mask, p, n)

  pix = _camera_pixel(lens, fovy, intr, dist, x, y, width, height, jitter)
  p, ok = _point(out, world, base, pix, x, y)
  if not ok:
    return 1.0
  hit_mask = _hit_groups_mask(proxies, world, cam, base_bin, listed, p)
  if hit_mask == 0:
    return 1.0
  n, n_ok = _normal_from_point(out, world, base, pix, x, y, p)
  if not n_ok:
    return 1.0
  return _proxy_visibility_masked(proxies, world, cam, base_bin, listed, hit_mask, p, n)


@wp.func(inline=True)
def vis_to_attenuation(
  # In:
  c: wp.vec3,
  out: OutputArrays,
  world: int,
  adr: int,
  visible: float,
  strength: float,
) -> wp.vec3:
  """Converts scalar contact AO visibility `visible in [0, 1]` to per-channel attenuation in
  `(0, 1]` using `_indirect_share` (zero proxy or geometry code; safe inside tiled TAA)."""
  if strength <= 0.0 or visible >= 1.0:
    return wp.vec3(1.0)
  share = _indirect_share(c, out, world, adr)
  return wp.vec3(1.0) - share * (strength * (1.0 - visible))


@wp.func
def factor(
  # In:
  c: wp.vec3,
  out: OutputArrays,
  proxies: Proxies,
  lens: Lens,
  world: int,
  cam: int,
  base: int,
  x: int,
  y: int,
  width: int,
  height: int,
  strength: float,
  jitter: wp.vec2,
) -> wp.vec3:
  """Per-channel contact AO multiplier in `(0, 1]` for exposed color `c` at camera pixel `(x, y)`
  with sub-pixel `jitter` (`wp.vec3(1.0)` when unoccluded, outside reach, or AO off)."""
  if strength <= 0.0:
    return wp.vec3(1.0)
  visible = pixel_visibility(out, proxies, lens, world, cam, base, x, y, width, height, jitter)
  return vis_to_attenuation(c, out, world, base + y * width + x, visible, strength)


@wp.func
def apply(
  # In:
  c: wp.vec3,
  out: OutputArrays,
  proxies: Proxies,
  lens: Lens,
  world: int,
  cam: int,
  base: int,
  x: int,
  y: int,
  width: int,
  height: int,
  strength: float,
  jitter: wp.vec2,
) -> wp.vec3:
  """Exposed color `c` of camera pixel (x, y) with its ambient share occluded (module doc); as it
  is without the depth output (`out.bits`), a strength or proxies."""
  return wp.cw_mul(c, factor(c, out, proxies, lens, world, cam, base, x, y, width, height, strength, jitter))


@wp.kernel
def half_res_vis_kernel(
  # In:
  out: OutputArrays,
  tmp: Temporal,
  proxies: Proxies,
  lens: wp.array1d[Lens],
  cam: int,
  cam_adr: int,
  half_adr: int,
  width: int,
  height: int,
  hw: int,
  hh: int,
  worlds: wp.array1d[int],
  # Out:
  vis_out: wp.array2d[wp.uint8],
) -> None:
  """Decoupled half-resolution (`hw x hh`) contact AO visibility pass writing `uint8` visibility
  in `[0, 255]` (`255`: open) for depth-aware bilateral 2x2 upsampling inside tiled TAA display."""
  uc, hi = wp.tid()
  if cam < 0:
    ncam = -cam
    unit = uc // ncam
    c_id = uc - unit * ncam
    c_adr = lens[c_id].adr
    h_adr = c_id * (hw * hh)
  else:
    unit = uc
    c_id = cam
    c_adr = cam_adr
    h_adr = half_adr
  w = _unit_world(worlds, unit)
  if w < 0 or skipped(out, w) or (lens[c_id].wants & wp.static(WANT_RGB)) == 0:
    return
  hy = hi // hw
  hx = hi - hy * hw
  fx = wp.min(hx * 2, width - 1)
  fy = wp.min(hy * 2, height - 1)
  vis = pixel_visibility(out, proxies, lens[c_id], w, c_id, c_adr, fx, fy, width, height, tmp.jitter[w])
  vis_out[w, h_adr + hi] = wp.uint8(wp.clamp(wp.round(vis * 255.0), 0.0, 255.0))


def run_half_res_vis(
  out: OutputArrays,
  tmp: Temporal,
  proxies: Proxies,
  lens: wp.array[Lens, [int]],
  sizes: list[tuple[int, int]],
  half_sizes: list[tuple[int, int]],
  adr: list[int],
  half_adr: list[int],
  worlds: wp.array[int, [int]],
  nunit: int,
  vis_out: wp.array[wp.uint8, [int, int]],
  device: wp.Device,
) -> None:
  """Runs decoupled half-resolution contact AO visibility across all cameras (CUDA-graph safe)."""
  if proxies.count <= 0:
    return
  ncam = len(sizes)
  if ncam >= 2 and all(sz == sizes[0] for sz in sizes):
    width, height = sizes[0]
    hw, hh = half_sizes[0]
    wp.launch(
      half_res_vis_kernel,
      dim=(nunit * ncam, hw * hh),
      inputs=[out, tmp, proxies, lens, -ncam, 0, 0, width, height, hw, hh, worlds],
      outputs=[vis_out],
      device=device,
    )
    return
  for c, ((width, height), (hw, hh), c_adr, h_adr) in enumerate(zip(sizes, half_sizes, adr, half_adr, strict=True)):
    wp.launch(
      half_res_vis_kernel,
      dim=(nunit, hw * hh),
      inputs=[out, tmp, proxies, lens, c, c_adr, h_adr, width, height, hw, hh, worlds],
      outputs=[vis_out],
      device=device,
    )


@wp.kernel
def apply_hdr_kernel(
  # In:
  tmp: Temporal,
  proxies: Proxies,
  lens: wp.array1d[Lens],
  exposure: wp.array1d[float],
  auto_scale: wp.array2d[float],
  strength: float,
  cam: int,
  cam_adr: int,
  width: int,
  height: int,
  worlds: wp.array1d[int],
  # In / Out:
  out: OutputArrays,
) -> None:
  """Pre-TSR in-place jitter-matched contact AO on unexposed `out.hdr` (early-outs on empty
  tiles and unoccluded pixels before reading `out.hdr`; `cam < 0`: batch `-cam` cameras)."""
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
  y = i // width
  x = i - y * width
  visible = pixel_visibility(out, proxies, lens[c_id], w, c_id, c_adr, x, y, width, height, tmp.jitter[w])
  if visible >= 1.0:
    return
  adr = c_adr + i
  cur_hdr = color.sanitize_hdr(_read_hdr(out, w, adr))
  a_scale = auto_scale[w % auto_scale.shape[0], c_id % auto_scale.shape[1]]
  manual_exp = exposure_at(exposure, w) * lens[c_id].exposure
  exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  att = vis_to_attenuation(cur_hdr * exp_s, out, w, adr, visible, strength)
  if att[0] < 1.0 or att[1] < 1.0 or att[2] < 1.0:
    store_hdr(out, w, adr, wp.cw_mul(cur_hdr, att))


def apply_hdr(
  out: OutputArrays,
  tmp: Temporal,
  proxies: Proxies,
  lens: wp.array[Lens, [int]],
  sizes: list[tuple[int, int]],
  adr: list[int],
  exposure: wp.array[float, [int]],
  auto_scale: wp.array[float, [int, int]],
  strength: float,
  worlds: wp.array[int, [int]],
  nunit: int,
  device: wp.Device,
) -> None:
  """Applies pre-TSR jitter-matched contact AO in-place onto `out.hdr` across all cameras."""
  if strength <= 0.0 or proxies.count <= 0:
    return
  ncam = len(sizes)
  if ncam >= 2 and all(sz == sizes[0] for sz in sizes):
    width, height = sizes[0]
    wp.launch(
      apply_hdr_kernel,
      dim=(nunit * ncam, width * height),
      inputs=[tmp, proxies, lens, exposure, auto_scale, float(strength), -ncam, 0, width, height, worlds],
      outputs=[out],
      device=device,
    )
    return
  for c, ((width, height), c_adr) in enumerate(zip(sizes, adr, strict=True)):
    wp.launch(
      apply_hdr_kernel,
      dim=(nunit, width * height),
      inputs=[tmp, proxies, lens, exposure, auto_scale, float(strength), c, c_adr, width, height, worlds],
      outputs=[out],
      device=device,
    )
