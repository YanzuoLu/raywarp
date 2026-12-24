"""The occlusion a material graph reads (`Op.OCCLUSION`) against Cycles' Ambient Occlusion node: a floor
under a cube hidden from the camera, which blocks the floor's rays unless it casts no shadow, and a cube
shaded by the rays below its own surface."""

import math

import numpy as np
import pytest

import raywarp as rw
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op
from raywarp.scene.model.types import InstanceFlags
from raywarp.settings.sampling import PathTracing

DEVICE = "cpu"
RES = 80
CASTER = int(InstanceFlags.VISIBLE | InstanceFlags.CAST_SHADOW)
NO_CASTER = int(InstanceFlags.VISIBLE)
# Cycles' means over rings 0.1 wide around the image centre: a cube of side 0.6 centred 0.6 above the floor
# with distance 1, and the top of a cube of side 1 with distance 0.4 on the inside.
FLOOR = (0.458, 0.509, 0.605, 0.705, 0.772, 0.818, 0.857, 0.891, 0.919, 0.945, 0.967, 0.984, 0.996, 1.0)
INSIDE = (1.0, 0.974, 0.881, 0.739)


def _cube(b: rw.SceneBuilder, side: float, z: float, material: int, flags: int = int(InstanceFlags.DEFAULT)) -> None:
  points = np.array([(x, y, w) for x in (-0.5, 0.5) for y in (-0.5, 0.5) for w in (-0.5, 0.5)]) * side
  quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
  tris = [t for a, c, d, e in quads for t in ((a, c, d), (a, d, e))]
  b.add_instance("mesh", mesh=b.add_mesh(points, tris), material=material, flags=flags,
                 xform=np.c_[np.eye(3), (0.0, 0.0, z)])


def _occluded(b: rw.SceneBuilder, distance: float, *, inside: bool = False) -> int:
  """A material whose emission is the occlusion value."""
  black = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, name="black"))
  root = b.add_material(rw.Material(name="occluded"))
  g = GraphBuilder()
  value = g.node(Op.SPLAT, [g.node(Op.OCCLUSION, [], params=[(distance, 16, float(inside), 0)])])
  b.set_material_graph(root, g.build(g.leaf(black, {Binding.EMISSION: value})))
  return root


def _settings(samples: int) -> rw.RenderSettings:
  return rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    path=PathTracing(samples=samples),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False),
  )


def _rings(b: rw.SceneBuilder, count: int, top: float = 0.0) -> np.ndarray:
  """The means of the image over `count` rings 0.1 wide, seen from 60 above `top`, 4 across."""
  camera = rw.CameraSpec(fovy=2.0 * math.degrees(math.atan(2.0 / 60.0)))
  with rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[camera], resolution=(RES, RES),
                   settings=_settings(64)) as r:
    r.camera_pose.assign(np.array([[(0.0, 0.0, top + 60.0, 0.0, 0.0, 0.0, 1.0)]], np.float32))
    r.render()
    image = np.asarray(r.outputs.hdr.numpy()).reshape(RES, RES, -1)[..., 0]
  y, x = np.mgrid[:RES, :RES] - (RES - 1) / 2
  radius = np.hypot(x, y) * 4.0 / RES
  return np.array([image[(radius >= 0.1 * i) & (radius < 0.1 * (i + 1))].mean() for i in range(count)])


@pytest.mark.parametrize("casts", [True, False])
def test_a_floor_is_occluded_by_the_casters_near_it(casts: bool) -> None:
  b = rw.SceneBuilder()
  floor = b.add_mesh([(-8, -8, 0), (8, -8, 0), (8, 8, 0), (-8, 8, 0)], [(0, 1, 2), (0, 2, 3)])
  b.add_instance("mesh", mesh=floor, material=_occluded(b, 1.0))
  _cube(b, 0.6, 0.6, b.add_material(rw.Material(name="caster")), CASTER if casts else NO_CASTER)
  got = _rings(b, len(FLOOR))
  np.testing.assert_allclose(got, FLOOR if casts else np.ones(len(FLOOR)), atol=0.01)


def test_a_solid_is_occluded_from_the_inside() -> None:
  b = rw.SceneBuilder()
  _cube(b, 1.0, 0.0, _occluded(b, 0.4, inside=True))
  np.testing.assert_allclose(_rings(b, len(INSIDE), top=0.5), INSIDE, atol=0.01)


def test_occlusion_needs_path_tracing() -> None:
  b = rw.SceneBuilder()
  _cube(b, 1.0, 0.0, _occluded(b, 1.0))
  with pytest.raises(ValueError, match="ambient occlusion"):
    rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[rw.CameraSpec(fovy=40.0)], resolution=(8, 8),
                settings=_settings(0))
