"""The media of an upload (`pipeline/upload/media.py`): the medium rows of the materials and the
world, and the closed shells bounding them."""

from __future__ import annotations

import math

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.upload.media import host_media, host_shells
from raywarp.scene.model.medium import Medium
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op

# A cube's corners and outward-wound triangles.
_CORNERS = np.array([[x, y, z] for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)], np.float32)
_TRIS = np.array(
  [
    [0, 1, 3],
    [0, 3, 2],
    [4, 6, 7],
    [4, 7, 5],
    [0, 4, 5],
    [0, 5, 1],
    [2, 3, 7],
    [2, 7, 6],
    [0, 2, 6],
    [0, 6, 4],
    [1, 5, 7],
    [1, 7, 3],
  ],
  np.int32,
)


def _cube(
  half: float, center: tuple[float, float, float] = (0.0, 0.0, 0.0), *, flip: bool = False
) -> tuple[np.ndarray, np.ndarray]:
  tris = _TRIS[:, ::-1].copy() if flip else _TRIS
  return _CORNERS * np.float32(half) + np.asarray(center, np.float32), tris


def _solid(color: tuple[float, float, float] = (1.0, 1.0, 1.0), ior: float = 1.5, **extras: object) -> rw.Material:
  ex = rw.scene.OpenPbrExtras(**extras) if extras else None  # pyrefly: ignore[bad-argument-type]
  return rw.Material(transmission_weight=1.0, specular_ior=ior, transmission_color=color, extras=ex)


def _scene(parts: list[tuple[np.ndarray, np.ndarray, rw.Material, str]]) -> rw.Scene:
  b = rw.SceneBuilder()
  for points, tris, mat, path in parts:
    b.add_instance("mesh", mesh=b.add_mesh(points, tris), material=b.add_material(mat), path=path)
  return b.build()


def test_shells_number_closed_components_and_orient_them():
  """Nine droplets of one mesh are nine shells; an inward-wound cube is flipped; an object split by
  material keeps one shell; an open surface or two media on one surface are errors."""
  drops = [_cube(0.1, (0.5 * (k % 3), 0.5 * (k // 3), 0.0)) for k in range(9)]
  points = np.concatenate([p for p, _ in drops])
  tris = np.concatenate([t + 8 * k for k, (_, t) in enumerate(drops)])
  scene = _scene([(points, tris, _solid(), "/drops")])
  shells = host_shells(scene, host_media(scene))
  assert shells.count == 9
  assert shells.instance_shell.tolist() == [0]
  assert shells.entry_pairs.shape == (0, 2)
  assert shells.face_component.reshape(9, 12).tolist() == [[k] * 12 for k in range(9)]

  p, t = _cube(1.0, flip=True)
  scene = _scene([(p, t, _solid(), "/flipped")])
  assert host_shells(scene, host_media(scene)).flip.tolist() == [-1]

  p, t = _cube(1.0)
  b = rw.SceneBuilder()
  clear, frosted = b.add_material(_solid()), b.add_material(_solid())
  b.add_instance("mesh", mesh=b.add_mesh(p, t[:5]), material=clear, path="/glass")
  b.add_instance("mesh", mesh=b.add_mesh(p, t[5:]), material=frosted, path="/glass")
  split = b.build()
  shells = host_shells(split, host_media(split))
  assert (shells.count, shells.instance_shell.tolist(), shells.instance_faces.tolist()) == (1, [0, 0], [-1, -1])
  assert shells.owner.tolist() == [0]
  assert shells.entry_pairs.tolist() == [[0, 1]]

  scene = _scene([(p, t[:11], _solid(), "/open")])
  with pytest.raises(ValueError, match=r"'/open'.*open or branching"):
    host_shells(scene, host_media(scene))
  b = rw.SceneBuilder()
  water, glass = b.add_material(_solid(ior=1.33)), b.add_material(_solid())
  b.add_instance("mesh", mesh=b.add_mesh(p, t[:5]), material=water, path="/mixed")
  b.add_instance("mesh", mesh=b.add_mesh(p, t[5:]), material=glass, path="/mixed")
  mixed = b.build()
  with pytest.raises(ValueError, match="two different media"):
    host_shells(mixed, host_media(mixed))


def test_a_graph_volume_is_the_medium_of_its_material():
  """The constant coefficients of a graph's volume fill the row of the graph's material, whose
  index is its solid leaf's, and an anisotropy without scattering is ignored."""
  b = rw.SceneBuilder()
  root, water = b.add_material(rw.Material()), b.add_material(_solid(ior=1.33))
  g = GraphBuilder()
  sigma_a = g.node(Op.MUL, [g.const((0.2, 0.1, 0.4)), g.node(Op.SPLAT, [g.const(0.5)])])
  zero = g.const((0.0, 0.0, 0.0))
  g_varying = g.node(Op.BACKFACING, [])
  volume = {Binding.SIGMA_A: sigma_a, Binding.SIGMA_S: zero, Binding.G: g_varying, Binding.VOLUME_EMISSION: zero}
  b.set_material_graph(root, g.build(g.leaf(water), volume=volume))
  p, t = _cube(1.0)
  b.add_instance("mesh", mesh=b.add_mesh(p, t), material=root, path="/water")
  scene = b.build()
  media = host_media(scene)
  np.testing.assert_allclose(media.sigma_a[root], (0.1, 0.05, 0.2), rtol=1e-6)
  np.testing.assert_allclose(media.ior[root], 1.33, rtol=1e-6)
  assert media.bounds.tolist()[root] and host_shells(scene, media).count == 1


def test_media_rows_hold_materials_and_the_world():
  """A row per material (solids' volumes, index and priority; others clear of index 1) and the
  world's last; a scatter color on a thin wall is an error."""
  b = rw.SceneBuilder()
  plain = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  solid = b.add_material(_solid((0.5, 0.5, 0.5), ior=1.33, transmission_depth=1.0, transmission_scatter=(0.2, 0.2, 0.2)))
  b.meta["surface_ext"] = {"1": {"medium_priority": 3}}
  b.set_world_medium(Medium(sigma_s=(0.01, 0.01, 0.01), g=0.2))
  media = host_media(b.build())
  assert media.world == 2
  np.testing.assert_allclose(media.ior, (0.0, 1.33, 1.0), rtol=1e-6)
  assert media.priority.tolist() == [0, 3, 0]
  np.testing.assert_allclose(media.sigma_s[1], (0.2, 0.2, 0.2), rtol=1e-6)
  np.testing.assert_allclose(media.sigma_a[1] + media.sigma_s[1], -math.log(0.5), rtol=1e-6)
  np.testing.assert_allclose(media.sigma_s[2], (0.01, 0.01, 0.01), rtol=1e-6)
  assert media.bounds.tolist() == [False, True]
  b.set_material_medium(solid, Medium(sigma_a=(0.0, 1.0, 2.0), emission=(0.5, 0.5, 0.5)))
  media = host_media(b.build())
  np.testing.assert_allclose(media.sigma_a[1], (0.0, 1.0, 2.0))
  np.testing.assert_allclose(media.emission[1], (0.5, 0.5, 0.5))
  b.set_material_medium(plain, Medium(sigma_a=(1.0, 1.0, 1.0)))
  with pytest.raises(ValueError, match="needs a solid material"):
    host_media(b.build())
  b = rw.SceneBuilder()
  b.add_material(
    rw.Material(
      transmission_weight=1.0,
      geometry_thin_walled=True,
      extras=rw.scene.OpenPbrExtras(transmission_depth=1.0, transmission_scatter=(0.2, 0.2, 0.2)),
    )
  )
  with pytest.raises(ValueError, match="needs a solid volume"):
    host_media(b.build())
