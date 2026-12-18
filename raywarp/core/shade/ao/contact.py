"""Contact ambient occlusion of the dynamic objects: an analytic occlusion of each pixel by box and
sphere proxies of the per-world instances, applied by the deferred display pass
(`post/display/deferred.py`) from the render's depth output.

GI probes and the environment's visibility are baked over the static scenery: they are blind to
the per-world instances (a robot, a grasped or a randomised object), which then cast no indirect
shadow under environment or GI light. Those instances are exactly what this pass adds: each one
is a proxy, its local box (a mesh's box, a primitive's extents) or, for a sphere, the sphere,
posed per world and camera every frame (`ProxySet.gather`, one small launch; a hidden instance
has none). A round mesh (no vertex near its box's corners, `round_meshes`: a fruit, a toy, a
bottle) gets the ellipsoid inscribed in its box, so that its occlusion is round, not the box's
rectangle. Groups of 8 consecutive proxies (a body's parts, mostly) get the bounding sphere of
their reach, and 16 x 16 pixel screen tiles list the groups whose sphere they may see (two more
small launches): a pixel tests its tile's groups' spheres, then only the proxies of the groups it
lies in. Static contacts stay
the probes' and the environment's (no double darkening).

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

from raywarp._base.types import NO_SHADOW, ProjectionType, ShapeType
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
from raywarp.core.kernels.abi.tables import batched, exposure_at, instance_rgba, instance_shown
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import store_hdr
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.display.helpers import unit_world as _unit_world
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.state import Temporal
from raywarp.core.trace.rays import camera

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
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
# Screen tiles [px] and the slots of a tile's bin (a count and BIN - 1 proxy indices): a pixel tests
# only the proxies of its tile (`bin_kernel`), not every one.
TILE: Final = 16
BIN: Final = 16
# Proxies per group (`Proxies.groups`): a pixel tests a group's sphere, then its proxies.
GROUP: Final = 8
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
  axes: wp.array2d[wp.mat33]
  half: wp.array2d[wp.vec3]
  ellipsoid_r: wp.array2d[float]
  kind: wp.array2d[int]
  count: int
  groups: wp.array2d[wp.vec4]
  group_rects: wp.array2d[wp.vec4]
  ngroup: int
  bins: wp.array2d[int]
  tiles_x: wp.array[int]
  max_tiles: int
  fovy: wp.array2d[float]
  intrinsics: wp.array2d[wp.vec4]
  distortion: wp.array2d[lens_coefficients]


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
  mesh_centre: wp.array[wp.vec3],
  mesh_half: wp.array[wp.vec3],
  mesh_round: wp.array[int],
  kinds: wp.array[int],
  # Data in:
  instance_visible: wp.array2d[int],
  instance_pos: wp.array2d[wp.vec3],
  instance_rot: wp.array2d[wp.mat33],
  camera_pos: wp.array2d[wp.vec3],
  camera_rot: wp.array2d[wp.mat33],
  # In:
  use_visible: int,
  ids: wp.array[int],
  columns: wp.array[int],
  count: int,
  # Out:
  centre_out: wp.array2d[wp.vec3],
  axes_out: wp.array2d[wp.mat33],
  half_out: wp.array2d[wp.vec3],
  ellipsoid_r_out: wp.array2d[float],
  kind_out: wp.array2d[int],
) -> None:
  """Proxy k of world w in camera c's view space (camera frame: x right, y up, -z forward) and its
  kind (`kinds`, the ellipsoid of a round mesh: `mesh_round`); a hidden instance (alpha 0, or
  hidden in its world: `instance_shown`) gets no extent."""
  w, c, k = wp.tid()
  gi = ids[k]
  col = columns[k]
  pos = instance_pos[w, col]
  frame = instance_rot[w, col]  # a mesh instance's: s R (its box scaled by s)
  scale = frame_scale(frame)
  if scale > 1.0e-12:
    rot = frame * (1.0 / scale)
  else:
    scale = 0.0
    rot = wp.identity(n=3, dtype=float)
  mesh = instance_mesh[w % instance_mesh.shape[0], gi]
  if mesh >= mesh_half.shape[0]:
    mesh = -1
  local, half = _local_box(instance_type[gi], instance_size[w % instance_size.shape[0], gi], mesh, mesh_centre, mesh_half)
  kind = kinds[k]
  if mesh >= 0 and (instance_type[gi] == ShapeType.MESH or instance_type[gi] == ShapeType.SDF):
    if mesh_round[mesh] != 0:
      kind = wp.static(KIND_ELLIPSOID)
      half = half * wp.static(ROUND)  # the ellipsoid kind's extents (`_inside`)
  rgba, _ = instance_rgba(color_rule, instance_material, instance_color, material_base_color, w, gi)
  if not instance_shown(visible_slot, instance_visible, rgba, use_visible != 0, w, gi):
    half = wp.vec3(0.0)
  view = wp.transpose(camera_rot[w, c])
  i = c * count + k
  centre_out[w, i] = view @ (pos + frame @ local - camera_pos[w, c])
  # Rows: the instance's axes in view space.
  axes_out[w, i] = wp.transpose(view @ rot)
  half_scaled = half * scale
  half_out[w, i] = half_scaled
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
  `centre` through the camera's actual projection (`camera.project`; any corner invalid or behind a
  perspective camera: the whole image)."""
  ortho = pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
  curved = (
    pix.lens.projection == wp.static(int(ProjectionType.FISHEYE))
    or pix.lens.projection == wp.static(int(ProjectionType.FTHETA))
    or pix.lens.projection == wp.static(int(ProjectionType.DOUBLE_SPHERE))
    or wp.length_sq(pix.distortion) != 0.0
  )
  lo = wp.vec2(1.0e30, 1.0e30)
  hi = wp.vec2(-1.0e30, -1.0e30)
  ncorners = int(8)
  for k in range(ncorners):
    corner = centre + wp.vec3(
      wp.where((k & 1) != 0, reach, -reach), wp.where((k & 2) != 0, reach, -reach), wp.where((k & 4) != 0, reach, -reach)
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
  return wp.vec4(lo[0], lo[1], hi[0], hi[1])


@wp.kernel
def group_kernel(
  # In:
  proxies: Proxies,
  # Out:
  groups: wp.array2d[wp.vec4],
) -> None:
  """Group g of camera c of world w: the bounding sphere of its proxies' reach (REACH x their
  bounding radius; radius 0: no visible proxy)."""
  w, c, g = wp.tid()
  first = c * proxies.count
  end = wp.min((g + 1) * wp.static(GROUP), proxies.count)
  centre = wp.vec3(0.0)
  n = float(0.0)
  for k in range(g * wp.static(GROUP), end):
    if wp.length_sq(proxies.half[w, first + k]) > 0.0:
      centre += proxies.centre[w, first + k]
      n += 1.0
  radius = float(0.0)
  if n > 0.0:
    centre = centre / n
    for k in range(g * wp.static(GROUP), end):
      half = proxies.half[w, first + k]
      if wp.length_sq(half) > 0.0:
        reach = wp.static(REACH) * wp.length(half)
        radius = wp.max(radius, wp.length(proxies.centre[w, first + k] - centre) + reach)
  groups[w, c * proxies.ngroup + g] = wp.vec4(centre[0], centre[1], centre[2], radius)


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
  group_rects[w, slot] = _screen_rect(pix, window, wp.vec3(sphere[0], sphere[1], sphere[2]), sphere[3], width, height)


@wp.kernel
def bin_kernel(
  # In:
  sizes: wp.array[wp.vec2i],
  proxies: Proxies,
  # Out:
  bins: wp.array2d[int],
) -> None:
  """Tile t of camera c of world w: groups whose precomputed screen rect overlaps it."""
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
  bins[w, base] = wp.where(n < wp.static(BIN), n, -1)


def bin_proxies(
  proxies: Proxies,
  lens: wp.array[Lens, [int]],
  sizes: wp.array[wp.vec2i, [int]],
  device: wp.Device,
) -> None:
  """Bins each camera's proxy groups into screen tiles using the cameras' `lens` projection."""
  if proxies.count <= 0:
    return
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


@final
class ProxySet:
  """The proxies of a Renderer's per-world instances (module doc) and their per-frame buffers.

  Attributes:
    count: the number of proxies (0: the AO darkens nothing).
  """

  def __init__(self, scene: GpuScene, layout: Layout, nworld: int, sizes: list[tuple[int, int]]) -> None:
    """The proxies of `scene`'s rendered instances of a proxied shape whose geometry changes per
    world: moved by the simulator or declared per world (pose, size, mesh). Instances per world
    for another reason (a per-world colour or optics table) are static scenery: the probes see
    them."""
    types = host_copy(scene.instance_type).astype(np.int64)
    rendered = np.zeros(len(types), bool)
    rendered[np.asarray(scene.rendered, np.int64)] = True
    moving = np.asarray(layout.dynamic, bool).copy()
    for group in ("pose", "size", "mesh"):
      moving |= np.asarray(layout.groups[group], bool)
    casts_shadow = (np.asarray(scene.instance_twosided[: len(types)], np.int64) & NO_SHADOW) == 0
    chosen = rendered & moving & casts_shadow & np.isin(types, [int(s) for s in _PROXY_SHAPES])
    ids = np.flatnonzero(chosen).astype(np.int32)
    self.count = len(ids)
    device = scene.device
    n = max(self.count, 1)
    pad = np.zeros(1, np.int32)
    self._ids = wp.array(ids if self.count else pad, dtype=int, device=device)
    self._columns = wp.array(np.asarray(layout.pose_slot, np.int32)[ids] if self.count else pad, dtype=int, device=device)
    self._visible_slot = wp.array(np.asarray(layout.visible_slot, np.int32), dtype=int, device=device)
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
    self.proxies.axes = wp.zeros((nworld, ncam * n), dtype=wp.mat33, device=device)
    self.proxies.half = wp.zeros((nworld, ncam * n), dtype=wp.vec3, device=device)
    self.proxies.ellipsoid_r = wp.zeros((nworld, ncam * n), dtype=float, device=device)
    self._kinds = wp.array(_kinds(types[ids]) if self.count else pad, dtype=int, device=device)
    # Every mesh's roundness (a per-world mesh choice reads its own; host work only with proxies).
    flags = round_meshes(scene.meshes.points) if self.count else pad
    self._round = wp.array(flags if len(flags) else pad, dtype=int, device=device)
    self.proxies.kind = wp.zeros((nworld, ncam * n), dtype=int, device=device)
    self.proxies.count = self.count
    self.proxies.ngroup = ngroup = -(-n // GROUP)
    self.proxies.groups = wp.zeros((nworld, ncam * ngroup), dtype=wp.vec4, device=device)
    self.proxies.group_rects = wp.zeros((nworld, ncam * ngroup), dtype=wp.vec4, device=device)
    self.proxies.bins = wp.zeros((nworld, ncam * max_tiles * BIN), dtype=int, device=device)
    self.proxies.tiles_x = wp.array([tx for tx, _ in tiles], dtype=int, device=device)
    self.proxies.max_tiles = max_tiles
    self.proxies.fovy = wp.zeros((1, ncam), dtype=float, device=device)
    self.proxies.intrinsics = wp.zeros((1, ncam), dtype=wp.vec4, device=device)
    self.proxies.distortion = wp.zeros((1, ncam), dtype=lens_coefficients, device=device)

  def gather(self, frame: Frame, camera_pos: wp.array2d[wp.vec3], camera_rot: wp.array2d[wp.mat33]) -> Proxies:
    """The frame's proxies in each camera's view space and their groups' spheres (tile binning runs
    with the camera `Lens` table in `bin_proxies`)."""
    p = self.proxies
    p.fovy = frame.camera_fovy
    p.intrinsics = frame.camera_intrinsics
    p.distortion = frame.camera_distortion
    if self.count:
      scene = self._scene
      wp.launch(
        gather_kernel,
        dim=(p.centre.shape[0], self._ncam, self.count),
        inputs=[
          int(scene.color_rule),
          scene.instance_type,
          frame.instance_mesh,
          frame.instance_size,
          frame.instance_material,
          frame.instance_color,
          frame.material_base_color,
          self._visible_slot,
          *self._mesh_boxes,
          self._round,
          self._kinds,
          frame.instance_visible,
          frame.instance_pos,
          frame.instance_rot,
          camera_pos,
          camera_rot,
          self._use_visible,
          self._ids,
          self._columns,
          self.count,
        ],
        outputs=[p.centre, p.axes, p.half, p.ellipsoid_r, p.kind],
        device=scene.device,
      )
      wp.launch(
        group_kernel, dim=(p.centre.shape[0], self._ncam, p.ngroup), inputs=[p], outputs=[p.groups], device=scene.device
      )
    return self.proxies


def round_meshes(points: list[np.ndarray]) -> np.ndarray:
  """(nmesh,) int32: 1 for a round mesh (`ROUND_GAP`: no vertex near its box's corners), 0 else
  (and for a mesh without vertices or a flat one)."""
  out = np.zeros(len(points), np.int32)
  corners = np.array([[(k >> a & 1) * 2.0 - 1.0 for a in range(3)] for k in range(8)])
  for m, pts in enumerate(points):
    p = np.asarray(pts, np.float64).reshape(-1, 3)
    if len(p) == 0:
      continue
    lo, hi = p.min(axis=0), p.max(axis=0)
    half = 0.5 * (hi - lo)
    if np.any(half <= 1.0e-9 * max(float(half.max()), 1.0e-30)):
      continue  # flat: a plane's box has no volume to be round in
    unit = (p - 0.5 * (lo + hi)) / half  # in [-1, 1]^3
    nearest = np.full(8, np.inf)
    for a in range(0, len(unit), 1 << 16):
      d2 = (((unit[a : a + (1 << 16), None, :] - corners[None]) * half) ** 2).sum(axis=2)
      nearest = np.minimum(nearest, d2.min(axis=0))
    norm_half = math.sqrt(float(half[0] * half[0] + half[1] * half[1] + half[2] * half[2]))
    out[m] = int(np.sqrt(nearest).mean() / norm_half >= ROUND_GAP)
  return out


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


@wp.func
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
  return wp.dot(n, cr) / len_cr * wp.acos(wp.clamp(wp.dot(a, b), -1.0, 1.0))


_HexVerts = wp.types.matrix(shape=(6, 3), dtype=float)


@wp.func
def _clipped_edge(
  # In:
  n: wp.vec3,
  a: wp.vec3,
  b: wp.vec3,
  w: float,
) -> tuple[float, wp.vec3, bool, wp.vec3, bool]:
  """Clips unit-sphere edge (a, b) to the upper hemisphere `n . v >= 0`: returns (signed edge
  integral * `w`, exit point, has_exit, enter point, has_enter)."""
  da = wp.dot(n, a)
  db = wp.dot(n, b)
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
  hemisphere `n . v >= 0` (exact projected solid angle / pi, no horizon leak)."""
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
  verts = _HexVerts(
    v0[0], v0[1], v0[2],
    v1[0], v1[1], v1[2],
    v2[0], v2[1], v2[2],
    v3[0], v3[1], v3[2],
    v4[0], v4[1], v4[2],
    v5[0], v5[1], v5[2],
  )
  orient = float(0.0)
  nedges = int(6)
  for k in range(nedges):
    orient += wp.dot(-p, wp.cross(verts[k], verts[(k + 1) % nedges]))
  w = wp.where(orient >= 0.0, 1.0, -1.0)
  total = float(0.0)
  c_exit = wp.vec3(0.0)
  c_enter = wp.vec3(0.0)
  has_exit = bool(False)
  has_enter = bool(False)
  for k in range(nedges):
    t, ex, hx, en, hn = _clipped_edge(n, verts[k], verts[(k + 1) % nedges], w)
    total += t
    c_exit = wp.where(hx, ex, c_exit)
    has_exit = has_exit or hx
    c_enter = wp.where(hn, en, c_enter)
    has_enter = has_enter or hn
  if has_exit and has_enter:
    total += wp.acos(wp.clamp(wp.dot(c_exit, c_enter), -1.0, 1.0))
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
  visible = float(1.0)
  first = cam * proxies.count
  tile = (y // wp.static(TILE)) * proxies.tiles_x[cam] + x // wp.static(TILE)
  base = (cam * proxies.max_tiles + tile) * wp.static(BIN)
  listed = proxies.bins[world, base]
  total = wp.where(listed < 0, proxies.ngroup, listed)
  for j in range(total):
    g = j
    if listed >= 0:
      g = proxies.bins[world, base + 1 + j]
    sphere = proxies.groups[world, cam * proxies.ngroup + g]
    if wp.length_sq(wp.vec3(sphere[0], sphere[1], sphere[2]) - p) >= sphere[3] * sphere[3]:
      continue
    for k in range(g * wp.static(GROUP), wp.min((g + 1) * wp.static(GROUP), proxies.count)):
      i = first + k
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
  if not (ok_x1 or ok_x0) or not (ok_y0 or ok_y1):
    return wp.vec3(0.0), False
  dx = _step(p, px1, ok_x1, px0, ok_x0)
  dy = _step(p, py0, ok_y0, py1, ok_y1)
  n = wp.cross(dx, dy)
  if wp.length_sq(n) <= 0.0:
    return wp.vec3(0.0), False
  n = wp.normalize(n)
  # Face toward the camera ray (orthographic: +z; perspective / fisheye: -p).
  view = wp.where(pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)), wp.vec3(0.0, 0.0, 1.0), -p)
  if wp.dot(n, view) < 0.0:
    n = -n
  return n, True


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
def _any_group_in_reach(
  # In:
  proxies: Proxies,
  world: int,
  cam: int,
  base_bin: int,
  listed: int,
  p: wp.vec3,
) -> bool:
  """True iff view-space point `p` lies inside any proxy group's reach sphere in its tile."""
  total = wp.where(listed < 0, proxies.ngroup, listed)
  gbase = cam * proxies.ngroup
  for j in range(total):
    g = j
    if listed >= 0:
      g = proxies.bins[world, base_bin + 1 + j]
    sphere = proxies.groups[world, gbase + g]
    if wp.length_sq(wp.vec3(sphere[0], sphere[1], sphere[2]) - p) < sphere[3] * sphere[3]:
      return True
  return False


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
  if strength <= 0.0 or proxies.count == 0 or not out_on(out.bits, wp.static(OUT_DEPTH)):
    return wp.vec3(1.0)
  # Early-out on empty screen tiles BEFORE any depth reads or camera unprojections.
  tile = (y // wp.static(TILE)) * proxies.tiles_x[cam] + x // wp.static(TILE)
  base_bin = (cam * proxies.max_tiles + tile) * wp.static(BIN)
  listed = proxies.bins[world, base_bin]
  if listed == 0:
    return wp.vec3(1.0)
  pix = _camera_pixel(
    lens,
    batched(proxies.fovy, world, cam),
    batched(proxies.intrinsics, world, cam),
    batched(proxies.distortion, world, cam),
    x,
    y,
    width,
    height,
    jitter,
  )
  p, ok = _point(out, world, base, pix, x, y)
  if not ok:
    return wp.vec3(1.0)
  # Early-out before 4-neighbour depth unprojection + normal reconstruction outside reach spheres.
  if not _any_group_in_reach(proxies, world, cam, base_bin, listed, p):
    return wp.vec3(1.0)
  n, n_ok = _normal_from_point(out, world, base, pix, x, y, p)
  if not n_ok:
    return wp.vec3(1.0)
  visible = proxy_visibility(proxies, world, cam, x, y, p, n)
  if visible >= 1.0:
    return wp.vec3(1.0)
  share = _indirect_share(c, out, world, base + y * width + x)
  return wp.vec3(1.0) - share * (strength * (1.0 - visible))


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
  tiles; `cam < 0`: batch `-cam` uniform-resolution cameras)."""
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
  tile = (y // wp.static(TILE)) * proxies.tiles_x[c_id] + x // wp.static(TILE)
  base_bin = (c_id * proxies.max_tiles + tile) * wp.static(BIN)
  if proxies.bins[w, base_bin] == 0:
    return
  adr = c_adr + i
  cur_hdr = color.sanitize_hdr(_read_hdr(out, w, adr))
  a_scale = auto_scale[w % auto_scale.shape[0], c_id % auto_scale.shape[1]]
  manual_exp = exposure_at(exposure, w) * lens[c_id].exposure
  exp_s = wp.max(manual_exp * wp.where(a_scale > 0.0, a_scale, 1.0), 1.0e-12)
  att = factor(cur_hdr * exp_s, out, proxies, lens[c_id], w, c_id, c_adr, x, y, width, height, strength, tmp.jitter[w])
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
