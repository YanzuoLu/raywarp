"""Thin-lens aperture samples keyed by the render seed (`camera.Pixel.lens_key`)."""

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi.structs import Cameras, Lens
from raywarp.core.kernels.wf_common import CAM_PINHOLE, make_camera_dispatch
from raywarp.core.pipeline import cameras
from raywarp.core.trace.rays import camera

_PIXELS = 64
_GROUPS = (0, 1, 7, 536870910)


@wp.func
def _pixel(px: int, py: int, key: wp.uint32, aperture: float, focus: float) -> camera.Pixel:
  pix = camera.Pixel()
  pix.px = px
  pix.py = py
  pix.width = 64
  pix.height = 64
  lens = Lens()
  lens.projection = 0
  lens.aperture_radius = aperture
  lens.focus_distance = focus
  pix.lens = lens
  pix.lens_key = key
  return pix


@wp.kernel
def _uv(keys: wp.array1d[wp.uint32], subdiv: int, out: wp.array2d[wp.vec2]):
  k, p = wp.tid()
  out[k, p] = camera._keyed_lens_sample_uv(p % 8, p // 8, subdiv, p % subdiv, (p // 3) % subdiv, wp.uint32(0), keys[k])


@wp.kernel
def _rays(keys: wp.array1d[wp.uint32], focus: float, origins: wp.array2d[wp.vec3], dirs: wp.array2d[wp.vec3]):
  k, p = wp.tid()
  pix = _pixel(p % 8, p // 8, keys[k], 0.1, focus)
  d, o = camera.thin_lens_ray(pix, wp.normalize(wp.vec3(0.2, -0.1, -1.0)), wp.vec3(0.0), 1, 0, 0)
  origins[k, p] = o
  dirs[k, p] = d


@wp.kernel
def _unkeyed(origins: wp.array1d[wp.vec3], keys: wp.array1d[wp.uint32]):
  p = wp.tid()
  keys[p] = camera.Pixel().lens_key
  uv = camera._lens_sample_uv(p % 8, p // 8, 1, 0, 0, wp.uint32(0))
  disk = camera.concentric_disk(uv[0], uv[1]) * 0.1
  origins[p] = wp.vec3(disk[0], disk[1], 0.0)


def _zeros(shape, dtype):
  return wp.zeros(shape, dtype=dtype, device="cpu")


def _launch(kernel, dim, inputs, outputs):
  wp.launch(kernel, dim=dim, inputs=inputs, outputs=outputs, device="cpu")
  return [o.numpy() for o in outputs]


def test_key_zero_keeps_the_unkeyed_sample():
  """A pixel without a key (a new Pixel, or key 0) takes the one fixed CMJ disk sample."""
  keys = _zeros(1, wp.uint32)
  origins, _dirs = _launch(_rays, (1, _PIXELS), [keys, 3.0], [_zeros((1, _PIXELS), wp.vec3), _zeros((1, _PIXELS), wp.vec3)])
  expected, unset = _launch(_unkeyed, _PIXELS, [], [_zeros(_PIXELS, wp.vec3), wp.ones(_PIXELS, dtype=wp.uint32, device="cpu")])
  np.testing.assert_array_equal(origins[0], expected)
  np.testing.assert_array_equal(unset, 0)


def test_four_consecutive_keys_sample_each_quadrant_once():
  """Keys 4g + 1 .. 4g + 4 put one sample of every pixel in each half-open quadrant of the
  aperture square, and groups differ."""
  for subdiv in (1, 3):
    keys = np.array([4 * g + 1 + k for g in _GROUPS for k in range(4)], np.uint32)
    (uv,) = _launch(
      _uv,
      (len(keys), _PIXELS),
      [wp.array(keys, dtype=wp.uint32, device="cpu"), subdiv],
      [_zeros((len(keys), _PIXELS), wp.vec2)],
    )
    assert np.all(uv >= 0.0) and np.all(uv < 1.0)
    quadrant = (uv[..., 0] >= 0.5).astype(int) + 2 * (uv[..., 1] >= 0.5).astype(int)
    per_group = quadrant.reshape(len(_GROUPS), 4, _PIXELS)
    np.testing.assert_array_equal(np.sort(per_group, axis=1), np.broadcast_to(np.arange(4)[None, :, None], per_group.shape))
    groups = uv.reshape(len(_GROUPS), 4, _PIXELS, 2)
    for a in range(len(_GROUPS)):
      for b in range(a):
        assert not np.array_equal(groups[a], groups[b])


def test_keyed_rays_meet_on_the_focal_plane():
  """Every key's ray of a pixel passes through the same point of the focal plane."""
  keys = wp.array(np.arange(0, 9, dtype=np.uint32), dtype=wp.uint32, device="cpu")
  shape = (keys.shape[0], _PIXELS)
  origins, dirs = _launch(_rays, shape, [keys, 3.0], [_zeros(shape, wp.vec3), _zeros(shape, wp.vec3)])
  assert np.all(np.linalg.norm(origins[..., :2], axis=-1) <= 0.1 + 1e-6)
  focus = origins + dirs * (-3.0 / dirs[..., 2:3])
  np.testing.assert_allclose(focus, np.broadcast_to(focus[:1], focus.shape), atol=1e-5)
  assert np.unique(origins.reshape(-1, 3), axis=0).shape[0] == origins.shape[0] * origins.shape[1]


@wp.kernel
def _aperture(blades: int, rotation: float, ratio: float, uv: wp.array1d[wp.vec2], out: wp.array1d[wp.vec2]):
  i = wp.tid()
  lens = Lens()
  lens.dof_blades = blades
  lens.dof_blade_rotation = rotation
  lens.dof_aperture_ratio = ratio
  out[i] = camera.aperture_point(lens, uv[i][0], uv[i][1])


def _aperture_points(blades: int, rotation: float, ratio: float, uv: np.ndarray) -> np.ndarray:
  (points,) = _launch(
    _aperture, len(uv), [blades, rotation, ratio, wp.array(uv, dtype=wp.vec2, device="cpu")], [_zeros(len(uv), wp.vec2)]
  )
  return points


def _polygon(corners: int, rotation: float, uv: np.ndarray) -> np.ndarray:
  """The regular polygon map in float64: a side's triangle by u, a square-root warp inside it."""
  s = uv[:, 0] * corners
  side = np.floor(s)
  t = np.sqrt(s - side)
  a, b = 1.0 - t, uv[:, 1] * t
  half = np.pi / corners
  p = np.stack([(a + b) * np.cos(half), (a - b) * np.sin(half)], axis=-1)
  angle = rotation + side * 2.0 * half
  c, sn = np.cos(angle), np.sin(angle)
  return np.stack([c * p[:, 0] - sn * p[:, 1], sn * p[:, 0] + c * p[:, 1]], axis=-1)


def test_blades_draw_a_turned_regular_polygon():
  """`dof_blades` corners inscribed in the unit circle, the first side facing the rotation's
  direction (counterclockwise from +x in the camera frame, x right and y up)."""
  rng = np.random.default_rng(3)
  uv = rng.random((4096, 2)).astype(np.float32)
  for blades, rotation in ((3, 0.0), (5, 0.4), (6, np.pi / 2), (9, -1.0)):
    points = _aperture_points(blades, rotation, 1.0, uv)
    np.testing.assert_allclose(points, _polygon(blades, rotation, uv.astype(np.float64)), atol=1e-5)
    normals = rotation + 2.0 * np.pi * np.arange(blades) / blades
    reach = points @ np.stack([np.cos(normals), np.sin(normals)])
    assert reach.max() <= np.cos(np.pi / blades) + 1e-6  # inside every side
    np.testing.assert_allclose(reach.max(axis=0), np.cos(np.pi / blades), atol=0.02)  # touching each side
    # Area-uniform: each of the blades' triangles holds its share of the samples.
    sector = np.floor(
      ((np.arctan2(points[:, 1], points[:, 0]) - normals[0] + np.pi / blades) % (2 * np.pi)) * blades / (2 * np.pi)
    )
    np.testing.assert_allclose(np.bincount(sector.astype(int), minlength=blades) / len(uv), 1.0 / blades, atol=0.02)


def test_ratio_squeezes_the_aperture_horizontally():
  """`dof_aperture_ratio` divides the x of the disk or polygon and keeps its y."""
  uv = np.random.default_rng(4).random((256, 2)).astype(np.float32)
  for blades in (0, 6):
    round_ = _aperture_points(blades, 0.3, 1.0, uv)
    for ratio in (0.5, 2.0):
      squeezed = _aperture_points(blades, 0.3, ratio, uv)
      np.testing.assert_array_equal(squeezed[:, 1], round_[:, 1])
      np.testing.assert_allclose(squeezed[:, 0], round_[:, 0] / ratio, rtol=1e-6)


@wp.kernel
def _host_lens(lenses: wp.array1d[Lens], origins: wp.array2d[wp.vec3], dirs: wp.array2d[wp.vec3]):
  k, p = wp.tid()
  pix = camera.Pixel()
  pix.px = p % 8
  pix.py = p // 8
  pix.lens = lenses[k]
  pix.lens_key = wp.uint32(p % 5)
  d, o = camera.thin_lens_ray(pix, wp.normalize(wp.vec3(0.2, -0.1, -1.0)), wp.vec3(0.0), 1, 0, 0)
  origins[k, p] = o
  dirs[k, p] = d


def test_a_lens_without_a_ratio_is_round():
  """A Lens whose ratio was never set (0, as built on the host or in a kernel) samples exactly the
  aperture of ratio 1, for the disk and for turned blades; without an aperture rays stay put."""
  uv = np.random.default_rng(6).random((512, 2)).astype(np.float32)
  for blades, rotation in ((0, 0.0), (6, 0.4), (5, -1.2)):
    np.testing.assert_array_equal(_aperture_points(blades, rotation, 0.0, uv), _aperture_points(blades, rotation, 1.0, uv))
  rows = []
  for aperture, blades, ratio in ((0.1, 0, None), (0.1, 0, 1.0), (0.1, 6, None), (0.1, 6, 1.0), (0.0, 6, None)):
    lens = Lens()
    lens.aperture_radius, lens.focus_distance, lens.dof_blades, lens.dof_blade_rotation = aperture, 3.0, blades, 0.4
    if ratio is not None:
      lens.dof_aperture_ratio = ratio
    rows.append(lens)
  shape = (len(rows), _PIXELS)
  origins, dirs = _launch(
    _host_lens, shape, [wp.array(rows, dtype=Lens, device="cpu")], [_zeros(shape, wp.vec3), _zeros(shape, wp.vec3)]
  )
  np.testing.assert_array_equal(origins[0], origins[1])
  np.testing.assert_array_equal(dirs[0], dirs[1])
  np.testing.assert_array_equal(origins[2], origins[3])
  np.testing.assert_array_equal(dirs[2], dirs[3])
  assert not np.array_equal(origins[0], origins[2])
  np.testing.assert_array_equal(origins[4], 0.0)
  np.testing.assert_allclose(
    dirs[4], np.broadcast_to(np.array([0.2, -0.1, -1.0]) / np.linalg.norm([0.2, -0.1, -1.0]), dirs[4].shape), atol=1e-7
  )


def test_default_shape_is_the_disk():
  """No blades and ratio 1: the concentric disk sample itself."""
  uv = np.random.default_rng(5).random((256, 2)).astype(np.float32)
  points = _aperture_points(0, 0.7, 1.0, uv)
  u, v = 2.0 * uv[:, 0] - 1.0, 2.0 * uv[:, 1] - 1.0
  wide = np.abs(u) > np.abs(v)
  r = np.where(wide, u, v)
  theta = np.where(wide, np.pi / 4 * v / np.where(wide, u, 1.0), np.pi / 2 - np.pi / 4 * u / np.where(wide, 1.0, v))
  np.testing.assert_allclose(points, np.stack([r * np.cos(theta), r * np.sin(theta)], axis=-1), atol=2e-6)


def test_post_checks_the_aperture_shape():
  """Blades are 0 or at least 3, the rotation finite and the ratio positive and finite."""
  rw.settings.Post(dof_blades=3, dof_blade_rotation=-0.5, dof_aperture_ratio=0.5)
  bad = (
    {"dof_blades": 1},
    {"dof_blades": 2},
    {"dof_blades": -1},
    {"dof_blade_rotation": math.nan},
    {"dof_aperture_ratio": 0.0},
    {"dof_aperture_ratio": -1.0},
    {"dof_aperture_ratio": math.inf},
    {"dof_aperture_ratio": math.nan},
  )
  for fields in bad:
    with pytest.raises(ValueError, match=next(iter(fields))):
      rw.settings.Post(**fields)


def test_lens_table_carries_the_aperture_shape():
  """The camera rig writes the shape into every camera's lens row (`Lens`, run-time data)."""
  spec = rw.CameraSpec(fovy=45.0)
  table = cameras._lens_table(
    [spec, spec],
    [(8, 8), (4, 4)],
    [(0.01, 10.0)] * 2,
    [0, 64],
    [7, 7],
    device=wp.get_device("cpu"),
    optics=(0.1, 2.0, 0.0, 6, 0.3, 1.5),
  )
  rows = table.numpy()
  np.testing.assert_array_equal(rows["dof_blades"], 6)
  np.testing.assert_allclose(rows["dof_blade_rotation"], 0.3)
  np.testing.assert_allclose(rows["dof_aperture_ratio"], 1.5)
  default = cameras._lens_table([spec], [(8, 8)], [(0.01, 10.0)], [0], [7], device=wp.get_device("cpu")).numpy()
  assert (default["dof_blades"][0], default["dof_blade_rotation"][0], default["dof_aperture_ratio"][0]) == (0, 0.0, 1.0)


def _scene() -> rw.GpuScene:
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  tri = b.add_mesh(np.array([[0, 0, -2], [1, 0, -2], [0, 1, -2]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=tri, material=m, path="tri")
  return rw.upload(b.build(), "cpu")


def test_set_lens_optics_takes_a_positive_finite_ratio():
  """The rig writes the real ratio into the main and the supersampled lens rows; 0, negative and
  non-finite ratios raise."""
  rig = cameras.CameraRig(_scene(), [rw.CameraSpec(fovy=45.0)], nworld=1, width=8, height=8)
  optics = {"aperture_radius": 0.1, "focus_distance": 2.0, "rolling_shutter": 0.0, "blades": 5, "blade_rotation": 0.2}
  rig.set_lens_optics(**optics, aperture_ratio=0.5)
  for table in (rig.lens, rig.scaled_lens(2)):
    np.testing.assert_array_equal(table.numpy()["dof_aperture_ratio"], 0.5)
  for ratio in (0.0, -1.0, math.inf, math.nan):
    with pytest.raises(ValueError, match="aperture ratio"):
      rig.set_lens_optics(**optics, aperture_ratio=ratio)
  np.testing.assert_array_equal(rig.lens.numpy()["dof_aperture_ratio"], 0.5)


def test_aperture_shape_updates_keep_captured_graphs():
  """Blades, rotation and ratio change in the lens rows in place: the renderer's graph version
  (what captured graphs check) stays."""
  settings = rw.RenderSettings(
    performance=rw.settings.Performance(traversal="software"), post=rw.settings.Post(dof_mode="ray", dof_aperture=0.1)
  )
  r = rw.Renderer(_scene(), nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(8, 8), settings=settings)
  try:
    version = r._graph_version()  # noqa: SLF001
    r.update_settings(**{"post.dof_blades": 6, "post.dof_blade_rotation": 0.5, "post.dof_aperture_ratio": 2.0})
    assert r._graph_version() == version  # noqa: SLF001
    row = r._rig.lens.numpy()[0]  # noqa: SLF001
    assert (row["dof_blades"], row["dof_blade_rotation"], row["dof_aperture_ratio"]) == (6, np.float32(0.5), 2.0)
  finally:
    r.close()


_camera_ray = camera.make_camera_ray(distortion=False)


@wp.kernel
def _orthographic(keys: wp.array1d[wp.uint32], aperture: float, origins: wp.array2d[wp.vec3], dirs: wp.array2d[wp.vec3]):
  k, p = wp.tid()
  pix = _pixel(p % 8, p // 8, keys[k], aperture, 3.0)
  pix.width = 8
  pix.height = 8
  pix.lens.projection = wp.static(int(ProjectionType.ORTHOGRAPHIC))
  pix.lens.znear = 0.5
  pix.fovy = 2.0
  pix.rot = wp.identity(3, dtype=float)
  origin, direction, _far, _axis = _camera_ray(pix, 1, 0, 0)
  origins[k, p] = origin
  dirs[k, p] = direction


def test_orthographic_rays_focus_on_their_parallel_ray():
  """An orthographic pixel's lens rays start on the near plane and meet its parallel ray on the
  focal plane, one aperture point per key."""
  keys = wp.array(np.arange(0, 5, dtype=np.uint32), dtype=wp.uint32, device="cpu")
  shape = (keys.shape[0], _PIXELS)
  pinhole = _launch(_orthographic, shape, [keys, 0.0], [_zeros(shape, wp.vec3), _zeros(shape, wp.vec3)])
  origins, dirs = _launch(_orthographic, shape, [keys, 0.1], [_zeros(shape, wp.vec3), _zeros(shape, wp.vec3)])
  np.testing.assert_array_equal(pinhole[1], np.broadcast_to([0.0, 0.0, -1.0], pinhole[1].shape))
  np.testing.assert_allclose(origins[..., 2], -0.5, atol=1e-6)
  focus = origins + dirs * ((-3.0 - origins[..., 2:3]) / dirs[..., 2:3])
  np.testing.assert_allclose(focus[..., :2], pinhole[0][..., :2], atol=1e-5)
  lens = origins[..., :2] - dirs[..., :2] * (origins[..., 2:3] / dirs[..., 2:3]) - pinhole[0][..., :2]
  assert np.all(np.linalg.norm(lens, axis=-1) <= 0.1 + 1e-6)
  assert np.unique(np.round(lens, 7).reshape(-1, 2), axis=0).shape[0] == lens.shape[0] * lens.shape[1]


_primary, _cone = make_camera_dispatch()


@wp.kernel
def _sample_cones(
  subdiv: int,
  projection: int,
  jitter: wp.vec2,
  samples: wp.array2d[wp.vec2],
  primary: wp.array2d[wp.vec3],
  aperture: wp.array2d[wp.vec3],
  raster: wp.array2d[wp.vec2],
  negative: wp.array2d[wp.vec2],
):
  k, p = wp.tid()
  sx, sy = p % subdiv, (p // subdiv) % subdiv
  px, py = p % 8 + 23, p // 8 + 24
  pix = _pixel(px, py, wp.uint32(k), 0.3, 4.5)
  pix.rot = wp.identity(3, dtype=float)
  pix.fovy = wp.where(projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)), 2.0, 40.0)
  pix.lens.projection = projection
  pix.lens.znear = 0.001
  pix.jitter = jitter
  cams = Cameras()
  spread, width = _cone(cams, wp.static(CAM_PINHOLE), pix, subdiv, sx, sy)
  samples[k, p] = wp.vec2(spread, width)
  _o, d, _max_dist, _axis = _primary(cams, wp.static(CAM_PINHOLE), pix, subdiv, sx, sy)
  primary[k, p] = d
  d0, o0 = camera.camera_frame_ray(pix, subdiv, sx, sy)
  d1, o1 = camera.camera_frame_ray(pix, subdiv, sx, sy, 1)
  au, av = camera.thin_lens_offset(pix, d0, subdiv, sx, sy)
  aperture[k, p] = au + av
  jx, jy = camera._sample_offset(px, py, subdiv, sx, sy)
  if subdiv <= 1:
    jx += jitter[0]
    jy += jitter[1]
  raster[k, p] = wp.vec2(
    wp.float32(px) + (wp.float32(sx) + jx) / wp.float32(subdiv), wp.float32(py) + (wp.float32(sy) + jy) / wp.float32(subdiv)
  )
  pix.lens_key = wp.uint32(k + 1)
  bu, bv = camera.thin_lens_offset(pix, d1, subdiv, sx, sy)
  _d0, l0 = camera.focus_at_aperture(pix, d0, o0, au, av)
  _d1, l1 = camera.focus_at_aperture(pix, d1, o1, bu, bv)
  pix.lens.aperture_radius = 0.0
  old_spread, _old_width = _cone(cams, wp.static(CAM_PINHOLE), pix, subdiv, sx, sy)
  negative[k, p] = wp.vec2(old_spread, wp.length(l1 - l0))


@pytest.mark.parametrize("subdiv,jitter", [(1, (0.0, 0.0)), (1, (0.19, -0.22)), (3, (-0.22, 0.16))])
def test_keyed_cone_reuses_aperture_at_the_actual_raster_sample(subdiv, jitter):
  shape = (17, _PIXELS)
  got, directions, aperture, raster, bad = _launch(
    _sample_cones,
    shape,
    [subdiv, int(ProjectionType.PERSPECTIVE), wp.vec2(*jitter)],
    [_zeros(shape, wp.vec2), _zeros(shape, wp.vec3), _zeros(shape, wp.vec3), _zeros(shape, wp.vec2), _zeros(shape, wp.vec2)],
  )
  focal_xy = (raster.astype(np.float64) - 32) * [1.0, -1.0] * (4.5 * math.tan(math.radians(20)) / 32)
  p0 = np.concatenate([focal_xy, np.full((*focal_xy.shape[:2], 1), -4.5)], axis=-1)
  p1 = p0.copy()
  p1[..., 0] += 4.5 * math.tan(math.radians(20)) / 32
  d0, d1 = p0 - aperture, p1 - aperture
  d0 /= np.linalg.norm(d0, axis=-1, keepdims=True)
  d1 /= np.linalg.norm(d1, axis=-1, keepdims=True)
  spread = np.linalg.norm(d1 - d0, axis=-1)
  np.testing.assert_allclose(directions, d0, rtol=0.0, atol=1e-6)
  np.testing.assert_allclose(got[1:, :, 0], spread[1:], rtol=0.0, atol=1e-6)
  np.testing.assert_array_equal(got[:, :, 1], 0.0)
  np.testing.assert_array_equal(got[0, :, 0], bad[0, :, 0])
  assert np.max(np.abs(got[1:, :, 0] - bad[1:, :, 0])) > 1e-5
  assert bad[1:, :, 1].max() > 1e-5


def test_orthographic_cone_keeps_the_pixel_width_through_an_aperture():
  shape = (17, _PIXELS)
  got, *_ = _launch(
    _sample_cones,
    shape,
    [3, int(ProjectionType.ORTHOGRAPHIC), wp.vec2(0.0)],
    [_zeros(shape, wp.vec2), _zeros(shape, wp.vec3), _zeros(shape, wp.vec3), _zeros(shape, wp.vec2), _zeros(shape, wp.vec2)],
  )
  np.testing.assert_array_equal(got[:, :, 0], 0.0)
  np.testing.assert_allclose(got[:, :, 1], 2.0 / 64, rtol=0.0, atol=1e-6)
