"""Rendering materials with node graphs (`shade/materials/graph.py`) on the software inline kernels
and on the wavefront: a Mix at 0 or 1 renders its leaf, a Mix or Add of leaves without reflection
rays renders the weighted sum of their images (seen directly or through a glass pane), a Window
mask splits the image along the camera's x, Light Path's camera ray tells a direct view from one
through glass, a flat mesh reads Generated 0.5 along its flat axis, Window and Camera at a camera
ray's hit are its own camera's projection of the point through every lens, and a graph whose
leaves each trace reflections, or may be partly covered by per-world colors, renders through the
transport (`dispatch.needs_transport`) as the weighted sum of its leaves' images."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.optix.dispatch import explain_dispatch, needs_transport
from raywarp.scene import Camera
from raywarp.scene.model.lights import Light
from raywarp.scene.model.shader_graph import ENUMS, Binding, GraphBuilder, GraphProgram, Op, Shader, Value
from raywarp.scene.model.types import LightKind

_W, _H = 32, 24
_A = rw.Material(base_color=(0.8, 0.2, 0.1), specular_roughness=0.6, name="a")
_B = rw.Material(base_color=(0.1, 0.3, 0.9), specular_roughness=0.3, name="b")
_PANE = rw.Material(
  base_color=(1.0, 1.0, 1.0), specular_roughness=0.0, transmission_weight=1.0, geometry_thin_walled=True, name="pane"
)
# The software inline kernels, and the wavefront (a `direct` output only it writes).
_PATHS = {"inline": "software_rich", "wavefront": "wavefront"}

Root = Callable[[GraphBuilder, int, int], Shader]


def _devices() -> list[str]:
  return ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


def _scene(material: Root | int, *, pane: bool = False, lights: int = 1) -> rw.Scene:
  """A slab filling the view of a camera above it, lit by `lights` distant lights; the slab shows
  `a` (0), `b` (1) or a graph root `material(builder, a, b)`, seen through a glass pane where
  `pane`."""
  b = rw.SceneBuilder()
  a_id, b_id = b.add_material(_A), b.add_material(_B)
  shown = (a_id, b_id)[material] if isinstance(material, int) else b.add_material(rw.Material(name="root"))
  if not isinstance(material, int):
    g = GraphBuilder()
    program: GraphProgram = g.build(material(g, a_id, b_id))
    b.set_material_graph(shown, program)
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=shown, xform=np.eye(4, dtype=np.float32), path="/slab")
  if pane:
    lift = np.c_[np.eye(3), [0.0, 0.0, 1.5]].astype(np.float32)
    b.add_instance("box", size=(4.0, 4.0, 0.01), material=b.add_material(_PANE), xform=lift, path="/pane")
  b.add_camera("cam", Camera(focal_length=35.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]].astype(np.float32)))
  tilts = (
    np.array([[1.0, 0.0, 0.0], [0.0, 0.8, -0.6], [0.0, 0.6, 0.8]]),
    np.array([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]]),
  )
  for tilt in tilts[:lights]:
    b.add_light(Light(kind=LightKind.DISTANT, intensity=3.0, xform=np.c_[tilt, [0.0, 0.0, 0.0]].astype(np.float32)))
  return b.build()


def _settings(path: str, reflections: bool, spp: int) -> rw.RenderSettings:
  kinds = ("hdr", "albedo", "direct") if path == "wavefront" else ("hdr", "albedo")
  return rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "reflections.enabled": reflections,
      "outputs": rw.Outputs.of(*kinds),
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "aa.spp": spp,
    }
  )


def _render(
  material: Root | int,
  device: str,
  path: str = "inline",
  *,
  reflections: bool = False,
  pane: bool = False,
  lights: int = 1,
  spp: int = 1,
  transport: bool = False,
) -> dict[str, np.ndarray]:
  """The outputs, each (H, W, 3), of `_scene(material, pane=pane, lights=lights)` on `path`
  (through the transport where `transport`, else not)."""
  gpu = rw.upload(_scene(material, pane=pane, lights=lights), device=device)
  with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=_settings(path, reflections, spp)) as r:
    out = r.render()
    tier = explain_dispatch(r.context())
    assert tier.tier == _PATHS[path], tier
    assert needs_transport(r.context()) == transport
    images = {"hdr": out.hdr, "albedo": out.albedo, **({"direct": out.direct} if path == "wavefront" else {})}
    return {k: v.numpy().reshape(_H, _W, -1)[..., :3] for k, v in images.items()}


def _mix(fac: float) -> Root:
  return lambda g, a, b: g.mix(g.const(fac), g.leaf(a), g.leaf(b))


def _window_x(g: GraphBuilder, x: int, y: int) -> Shader:
  return g.mix(g.node(Op.SEPARATE, [g.node(Op.WINDOW, [])], output=0), g.leaf(x), g.leaf(y))


def _assert_images(got: dict[str, np.ndarray], want: dict[str, np.ndarray], *, rtol: float, atol: float) -> None:
  for k, image in want.items():
    np.testing.assert_allclose(got[k], image, rtol=rtol, atol=atol, err_msg=k)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("reflections", [False, True])
def test_a_mix_at_its_ends_renders_its_leaf(device: str, path: str, reflections: bool) -> None:
  for fac, leaf in ((0.0, 0), (1.0, 1)):
    want = _render(leaf, device, path, reflections=reflections)
    got = _render(_mix(fac), device, path, reflections=reflections)
    assert want["hdr"].max() > 0.01
    _assert_images(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("lights", [1, 2])
def test_mix_and_add_render_the_weighted_sum_of_their_leaves(device: str, path: str, lights: int) -> None:
  a = _render(0, device, path, lights=lights)
  b = _render(1, device, path, lights=lights)
  got = _render(_mix(0.25), device, path, lights=lights)
  _assert_images(got, {k: 0.75 * a[k] + 0.25 * b[k] for k in a}, rtol=1e-4, atol=1e-5)
  added = _render(lambda g, x, y: g.add(g.leaf(x), g.leaf(y)), device, path, lights=lights)
  np.testing.assert_allclose(added["hdr"], a["hdr"] + b["hdr"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
def test_a_mix_behind_glass_renders_the_weighted_sum_through_it(device: str, path: str) -> None:
  a = _render(0, device, path, pane=True)
  b = _render(1, device, path, pane=True)
  got = _render(_mix(0.25), device, path, pane=True)
  assert not np.allclose(a["hdr"], _render(0, device, path)["hdr"])
  np.testing.assert_allclose(got["hdr"], 0.75 * a["hdr"] + 0.25 * b["hdr"], rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
def test_light_path_tells_a_camera_ray_from_a_transmitted_one(device: str, path: str) -> None:
  def camera_ray(g: GraphBuilder, x: int, y: int) -> Shader:
    return g.mix(g.node(Op.RAY_KIND, [], sub=ENUMS["ray_kind.flag"]["Is Camera Ray"]), g.leaf(x), g.leaf(y))

  direct = _render(camera_ray, device, path)["hdr"]
  np.testing.assert_allclose(direct, _render(1, device, path)["hdr"], rtol=1e-5, atol=1e-6)
  through = _render(camera_ray, device, path, pane=True)["hdr"]
  np.testing.assert_allclose(through, _render(0, device, path, pane=True)["hdr"], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
def test_a_window_mask_splits_the_image_along_x(device: str, path: str) -> None:
  a = _render(0, device, path)
  b = _render(1, device, path)
  got = _render(_window_x, device, path)
  t = ((np.arange(_W) + 0.5) / _W)[None, :, None]
  np.testing.assert_allclose(got["hdr"], (1.0 - t) * a["hdr"] + t * b["hdr"], rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
def test_swapping_a_mix_s_shaders_with_the_complementary_factor_renders_the_same(device: str, path: str) -> None:
  """Mix(f, a, b) and Mix(1 - f, b, a) of the window's x f: the same image."""

  def swapped(g: GraphBuilder, x: int, y: int) -> Shader:
    fac = g.node(Op.SEPARATE, [g.node(Op.WINDOW, [])], output=0)
    rest = g.node(Op.MATH, [g.const(1.0), fac, g.const(0.0)], sub=ENUMS["math.operation"]["SUBTRACT"])
    return g.mix(rest, g.leaf(y), g.leaf(x))

  want = _render(_window_x, device, path)
  _assert_images(_render(swapped, device, path), want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("device", _devices())
def test_multisampled_surface_outputs_merge_the_leaves(device: str) -> None:
  a = _render(0, device, "wavefront", spp=2)
  b = _render(1, device, "wavefront", spp=2)
  got = _render(_mix(0.25), device, "wavefront", spp=2)
  _assert_images(got, {k: 0.75 * a[k] + 0.25 * b[k] for k in a}, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_leaves_that_each_trace_reflections_render_through_the_transport(device: str) -> None:
  """Reflections on, the Window mask's leaves each continue a reflection ray of their own: the
  transport shades them one by one, each leaf's terms and reflection weighted by its share."""
  a = _render(0, device, "wavefront", reflections=True)
  b = _render(1, device, "wavefront", reflections=True)
  got = _render(_window_x, device, "wavefront", reflections=True, transport=True)
  t = ((np.arange(_W) + 0.5) / _W)[None, :, None]
  _assert_images(got, {k: (1.0 - t) * a[k] + t * b[k] for k in a}, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("device", _devices())
def test_per_world_colors_make_leaves_continue_only_when_their_alpha_varies(device: str) -> None:
  """A per-world color table that may change the leaves' alpha makes the Mix continue one ray per
  leaf (the transport); with the scene's alpha of 1 it renders what the local sum does."""
  gpu = rw.upload(_scene(_mix(0.25)), device=device)
  images = []
  for alpha in (False, True):
    per_world = rw.PerWorld(material=["base_color"], alpha=alpha)
    settings = _settings("wavefront", False, 1)
    with rw.Renderer(gpu, nworld=2, resolution=(_W, _H), settings=settings, per_world=per_world) as r:
      out = r.render()
      assert needs_transport(r.context()) == alpha
      images.append({k: getattr(out, k).numpy() for k in ("hdr", "albedo", "direct")})
  _assert_images(images[1], images[0], rtol=1e-4, atol=1e-5)


def _render_flat(axis: int | None, device: str, path: str) -> np.ndarray:
  """The hdr image, (H, W), of a turned unlit quad flat along its own z (lifted 0.3 m off its
  origin) emitting gray Generated[`axis`] (None: 0.5) on a black base."""
  b = rw.SceneBuilder()
  black = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, name="black"))
  root = b.add_material(rw.Material(name="root"))
  g = GraphBuilder()
  if axis is None:
    value = g.const(0.5)
  else:
    value = g.node(Op.SEPARATE, [g.node(Op.GENERATED, [])], output=axis)
  gray = g.node(Op.COMBINE, [value, value, value])
  b.set_material_graph(root, g.build(g.leaf(black, {Binding.EMISSION: gray})))
  points = np.array([[-0.6, -0.5, 0.3], [0.8, -0.5, 0.3], [0.8, 0.7, 0.3], [-0.6, 0.7, 0.3]], np.float32)
  mesh = b.add_mesh(points, np.array([[0, 1, 2], [0, 2, 3]], np.int32))
  c, s = np.cos(0.3), np.sin(0.3)
  turn = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.1], [0.0, s, c, -0.3]], np.float32)
  b.add_instance("mesh", mesh=mesh, material=root, xform=turn, path="/quad")
  b.add_camera("cam", Camera(focal_length=35.0, xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]].astype(np.float32)))
  gpu = rw.upload(b.build(), device=device)
  with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=_settings(path, False, 1)) as r:
    out = r.render()
    assert explain_dispatch(r.context()).tier == _PATHS[path]
    return out.hdr.numpy().reshape(_H, _W, -1)[..., 0].astype(np.float64)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
def test_a_flat_mesh_reads_generated_one_half_along_its_flat_axis(device: str, path: str) -> None:
  """Blender's texture space: the box centre reads 0.5 and a flat axis takes half size 1, so the
  whole quad reads Generated z = 0.5 while x and y span [0, 1] over its box."""
  half = _render_flat(None, device, path)
  hit = half > 0.0
  assert hit.sum() > 0.2 * hit.size
  np.testing.assert_allclose(_render_flat(2, device, path), half, rtol=1e-5, atol=1e-7)
  for axis in (0, 1):
    value = _render_flat(axis, device, path)[hit] / half[hit] * 0.5
    lo, hi = float(value.min()), float(value.max())
    assert 0.0 <= lo < 0.15 and 0.85 < hi <= 1.0, (axis, lo, hi)


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("path", _PATHS)
def test_a_bound_base_color_renders_like_the_same_constant_material(device: str, path: str) -> None:
  want = _render(1, device, path)
  bound = {Binding.BASE_COLOR: _B.base_color, Binding.ROUGHNESS: _B.specular_roughness}
  got = _render(lambda g, a, _b: g.leaf(a, {k: g.const(v) for k, v in bound.items()}), device, path)
  np.testing.assert_allclose(got["albedo"], want["albedo"], rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(got["hdr"], want["hdr"], rtol=1e-4, atol=1e-6)


# Camera 0 of each lens, and camera 1 (a plain perspective one, turned): each world's own poses.
_LENSES = {
  "perspective": rw.CameraSpec(fovy=50.0),
  "orthographic": rw.CameraSpec(fovy=2.5, projection="orthographic"),
  "principal_point": rw.CameraSpec(intrinsics=(20.0, 20.0, 14.0, 9.0), sensor_size=(32.0, 24.0)),
  "distortion": rw.CameraSpec(fovy=55.0, distortion=(-0.12, 0.03, 0.002, -0.001)),
  "fisheye": rw.CameraSpec(fovy=140.0, projection="fisheye"),
}


def _render_coordinates(lens: str, device: str, value: Callable[[GraphBuilder], Value]) -> dict[str, np.ndarray]:
  """The hdr and depth images, (world, camera, H, W, ...), of a black slab emitting `value(g)` (a
  color), seen by camera 0 of `_LENSES[lens]` and a turned perspective camera 1 in two worlds of
  different poses."""
  b = rw.SceneBuilder()
  black = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, name="black"))
  root = b.add_material(rw.Material(name="root"))
  g = GraphBuilder()
  b.set_material_graph(root, g.build(g.leaf(black, {Binding.EMISSION: value(g)})))
  b.add_instance("box", size=(50.0, 50.0, 0.05), material=root, xform=np.eye(4, dtype=np.float32), path="/slab")
  settings = rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "reflections.enabled": False,
      "outputs": rw.Outputs.of("hdr", "depth"),
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
    }
  )
  cameras = [_LENSES[lens], rw.CameraSpec(fovy=40.0)]
  with rw.Renderer(rw.upload(b.build(), device=device), nworld=2, cameras=cameras, resolution=(_W, _H), settings=settings) as r:
    c, s = np.cos(0.2), np.sin(0.2)
    poses = np.array(
      [
        [[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0], [0.4, 0.2, 2.5, 0.0, s / 2, 0.0, c]],
        [[0.3, -0.2, 2.2, s / 2, 0.0, 0.0, c], [-0.5, 0.1, 3.2, 0.0, 0.0, s / 2, c]],
      ],
      np.float32,
    )
    poses[..., 3:] /= np.linalg.norm(poses[..., 3:], axis=-1, keepdims=True)
    r.camera_pose.assign(poses)
    out = r.render()
    depth = out.depth
    assert depth is not None
    return {
      "hdr": out.hdr.numpy().reshape(2, 2, _H, _W, -1)[..., :3].astype(np.float64),
      "depth": depth.numpy().reshape(2, 2, _H, _W).astype(np.float64),
    }


@pytest.mark.parametrize("device", _devices())
@pytest.mark.parametrize("lens", _LENSES)
def test_window_at_a_camera_ray_s_hit_is_its_pixel_centre_and_camera_z_its_depth(device: str, lens: str) -> None:
  """Window (u, v) from the bottom-left corner and the Camera frame's forward depth of the point a
  camera ray hits, through every lens, in each camera and world: the coordinates are the ray's own
  camera's projection of the point (a lens model's own, distortion included)."""

  def window(g: GraphBuilder) -> Value:
    w = g.node(Op.WINDOW, [])
    return g.node(Op.COMBINE, [g.node(Op.SEPARATE, [w], output=0), g.node(Op.SEPARATE, [w], output=1), g.const(0.5)])

  def camera_z(g: GraphBuilder) -> Value:
    forward = g.node(Op.SEPARATE, [g.node(Op.CAMERA, [])], output=2)
    z = g.node(Op.MATH, [forward, g.const(0.1), g.const(0.0)], sub=ENUMS["math.operation"]["MULTIPLY"])
    return g.node(Op.COMBINE, [z, g.const(0.5), g.const(0.5)])

  got = _render_coordinates(lens, device, window)["hdr"]
  hit = got[..., 2] > 0.0
  assert hit[:, 1].all() and hit[:, 0].mean() > 0.5
  u = got[..., 0] / got[..., 2] * 0.5
  v = got[..., 1] / got[..., 2] * 0.5
  px, py = np.meshgrid((np.arange(_W) + 0.5) / _W, 1.0 - (np.arange(_H) + 0.5) / _H)
  tol = 1e-3 if lens in ("distortion", "fisheye") else 1e-4
  np.testing.assert_allclose(u[hit], np.broadcast_to(px, u.shape)[hit], atol=tol)
  np.testing.assert_allclose(v[hit], np.broadcast_to(py, v.shape)[hit], atol=tol)
  if lens == "fisheye":
    return  # its depth output is the distance along the ray
  images = _render_coordinates(lens, device, camera_z)
  z = images["hdr"][..., 0] / images["hdr"][..., 1] * 0.5 / 0.1
  np.testing.assert_allclose(z[hit], images["depth"][hit], rtol=1e-4)
