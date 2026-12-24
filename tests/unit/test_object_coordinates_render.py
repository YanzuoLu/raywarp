"""Rendering a node graph's coordinates of the source object (Cycles' Object coordinates, its
object-space normal and Generated): every hit reads its world point through the inverse of the
source object's map to the world, L = P B A and t = the pose's position + P B b (the pose P, the
instance's mesh-copy stretch B, the declared object-to-baked map A, b per world), whatever was
baked into the mesh; Generated normalizes them by the source mesh's own box; writing A or b moves
no geometry, and a world reads its own."""

from __future__ import annotations

import dataclasses
import functools
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline import baked as baked_lib
from raywarp.core.pipeline.platform import tuning
from raywarp.core.shade.materials import graph as graph_lib
from raywarp.core.trace import frame_structs, queries
from raywarp.scene import Camera
from raywarp.scene.model.lights import Light
from raywarp.scene.model.mesh_update import MeshUpdate
from raywarp.scene.model.shader_graph import ENUMS, Binding, GraphBuilder, Op
from raywarp.scene.model.types import InstanceFlags, LightKind
from raywarp.scene.model.unsupported import UnsupportedInputError

pytestmark = pytest.mark.slow  # the shading kernels take minutes to compile on the CPU

_W, _H = 40, 30
_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
# A box off its object's origin (the offsets and the translation both count).
_LO, _HI = np.array([-0.6, -0.4, 0.2]), np.array([0.5, 0.7, 0.9])
_CORNERS = np.array([[x, y, z] for z in (0, 1) for y in (0, 1) for x in (0, 1)], np.float64)
_BOX = _LO + _CORNERS * (_HI - _LO)
_FACES = np.array(
  [[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]],
  np.int32,
)
# Readouts as the emission of a black surface: 0.5 + scale x (the value).
_SCALE = 0.2


def _rot(angle: float, axis: int) -> np.ndarray:
  c, s = math.cos(angle), math.sin(angle)
  i, j = [k for k in range(3) if k != axis]
  m = np.eye(3)
  m[i, i], m[i, j], m[j, i], m[j, j] = c, -s, s, c
  return m


# Source object -> world maps (linear part, translation) of the cases.
_TURN = _rot(0.5, 2) @ _rot(0.3, 0)
_MAPS = {
  "posed": (1.3 * _TURN, np.array([0.4, -0.3, 0.2])),
  "stretched": (_TURN @ np.diag([1.6, 0.5, 1.0]), np.array([-0.2, 0.3, 0.1])),
  "sheared": (_TURN @ np.array([[1.0, 0.4, 0.0], [0.0, 1.0, 0.2], [0.0, 0.0, 1.0]]), np.array([0.1, 0.1, -0.2])),
  "mirrored": (_TURN @ np.diag([-1.0, 0.8, 1.2]), np.array([0.3, 0.0, 0.0])),
}


def _readout(g: GraphBuilder, reader: str):  # noqa: ANN202
  """0.5 + `_SCALE` x the coordinates `reader` reads (Object, Generated, the object-space normal)."""
  op, sub = {"object": (Op.OBJECT, 0), "generated": (Op.GENERATED, 0), "object_normal": (Op.NORMAL, 1)}[reader]
  value = g.node(op, [], sub=sub)
  point = ENUMS["mapping.vector_type"]["POINT"]
  return g.node(Op.MAPPING, [value, g.const((0.5, 0.5, 0.5)), g.const((0.0, 0.0, 0.0)), g.const((_SCALE,) * 3)], sub=point)


def _builder(reader: str | None, camera: np.ndarray | None = None) -> tuple[rw.SceneBuilder, int, int]:
  """A builder with a camera (looking at the origin from outside, or at `camera` (3, 4)), a light
  and materials: plain (black, unlit) and one emitting the readout of `reader` (None: 0.5)."""
  b = rw.SceneBuilder()
  plain = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, name="plain"))
  reads = b.add_material(rw.Material(name="reads"))
  g = GraphBuilder()
  readout = g.const((0.5, 0.5, 0.5)) if reader is None else _readout(g, reader)
  b.set_material_graph(reads, g.build(g.leaf(plain, {Binding.EMISSION: readout})))
  focal = 30.0 if camera is None else 12.0
  if camera is None:
    eye = np.array([2.2, -3.0, 2.6])
    f = -eye / np.linalg.norm(eye)
    r = np.cross(f, [0.0, 0.0, 1.0])
    r /= np.linalg.norm(r)
    camera = np.c_[np.stack([r, np.cross(r, f), -f], axis=1), eye]
  b.add_camera("cam", Camera(focal_length=focal, horizontal_aperture=24.0, vertical_aperture=18.0, xform=camera.astype(np.float32)))
  b.add_light(Light(kind=LightKind.DISTANT, intensity=3.0, xform=np.c_[np.eye(3), np.zeros(3)].astype(np.float32)))
  return b, plain, reads


def _settings() -> rw.RenderSettings:
  return rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "reflections.enabled": False,
      "outputs": rw.Outputs.of("hdr", "position", "normal", "depth", "seg"),
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "aa.spp": 1,
    }
  )


@functools.cache
def _unit(device: str) -> float:
  """The hdr value of a unit emission (the exposure's scale): a box emitting 0.5."""
  b, _plain, reads = _builder(None)
  b.add_instance("mesh", mesh=b.add_mesh(_BOX.astype(np.float32), _FACES), material=reads, path="/box")
  with rw.Renderer(rw.upload(b.build(), device=device), nworld=1, resolution=(_W, _H), settings=_settings()) as r:
    out = r.render()
    hdr = out.hdr.numpy().reshape(_H, _W, -1)[..., :3].astype(np.float64)
    depth = out.depth.numpy().reshape(_H, _W)
  lit = hdr[np.isfinite(depth) & (depth > 0.0)]
  assert len(lit) and np.ptp(lit) <= 1e-5 * lit.max()
  return float(lit.mean()) / 0.5


def _images(out: rw.RenderOutputs, nworld: int, device: str) -> dict[str, np.ndarray]:
  hdr = out.hdr.numpy().reshape(nworld, _H, _W, -1)[..., :3].astype(np.float64)
  return {
    "value": (hdr / _unit(device) - 0.5) / _SCALE,
    "position": out.position.numpy().reshape(nworld, _H, _W, -1)[..., :3].astype(np.float64),
    "normal": out.normal.numpy().reshape(nworld, _H, _W, 3).astype(np.float64),
    "depth": out.depth.numpy().reshape(nworld, _H, _W).copy(),
    "seg": out.seg.numpy().reshape(nworld, _H, _W, -1).copy(),
  }


def _hit(image: dict[str, np.ndarray]) -> np.ndarray:
  hit = np.isfinite(image["depth"]) & (image["depth"] > 0.0)
  assert hit.sum() > 0.05 * hit.size
  return hit


def _object(image: dict[str, np.ndarray], linear: np.ndarray, origin: np.ndarray) -> np.ndarray:
  """The independent Object coordinates of each hit, L^-1 (P - t), in float64."""
  return (image["position"] - origin) @ np.linalg.inv(linear).T


def _generated(obj: np.ndarray) -> np.ndarray:
  """Blender's Generated of source object coordinates `obj` over the box's texture space."""
  centre, half = 0.5 * (_LO + _HI), 0.5 * (_HI - _LO)
  return (obj - centre) * (0.5 / half) + 0.5


def _render(scene: rw.Scene, device: str, *, nworld: int = 1, per_world: rw.PerWorld | None = None, write=None) -> dict[str, np.ndarray]:  # noqa: ANN001
  with rw.Renderer(rw.upload(scene, device=device), nworld=nworld, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    if write is not None:
      write(r)
    return _images(r.render(), nworld, device)


def _posed(case: str, reader: str) -> rw.Scene:
  """The box at `_MAPS[case]` as its instance's transform (a stretch the upload bakes into a copy)."""
  b, _plain, reads = _builder(reader)
  mesh = b.add_mesh(_BOX.astype(np.float32), _FACES)
  linear, origin = _MAPS[case]
  b.add_instance("mesh", mesh=mesh, material=reads, xform=np.c_[linear, origin].astype(np.float32), path="/box")
  return b.build()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", _MAPS)
@pytest.mark.parametrize("reader", ["object", "generated"])
def test_a_transformed_instance_reads_its_source_object_coordinates(device: str, case: str, reader: str) -> None:
  got = _render(_posed(case, reader), device)
  hit = _hit(got)
  obj = _object(got, *_MAPS[case])
  want = obj if reader == "object" else _generated(obj)
  np.testing.assert_allclose(got["value"][hit], want[hit], atol=2e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", _MAPS)
def test_a_transformed_instance_reads_its_object_space_normal(device: str, case: str) -> None:
  got = _render(_posed(case, "object_normal"), device)
  hit = _hit(got)
  linear, _origin = _MAPS[case]
  n = got["normal"][hit]
  want = n @ linear  # L^T n per row
  want /= np.linalg.norm(want, axis=-1, keepdims=True)
  np.testing.assert_allclose(got["value"][hit], want, atol=2e-4)


def _baked(case: str, reader: str, *, rigid: bool) -> tuple[rw.Scene, np.ndarray, np.ndarray, np.ndarray]:
  """The box baked into its mesh by `_MAPS[case]` before the upload (mesh = A object + b), as an
  environment uploads a static object (`rigid` False: A the whole map, b its translation, the
  identity pose) or a rigid one (A the map's stretch, b 0, the pose its rotation and
  translation); returns the scene, A, b and the pose (3, 4)."""
  b, _plain, reads = _builder(reader)
  linear, origin = _MAPS[case]
  if rigid:
    u, s, vt = np.linalg.svd(linear)
    rot = u @ vt
    if np.linalg.det(rot) < 0.0:
      u[:, -1] *= -1.0
      rot = u @ vt
    a, offset, pose = np.linalg.inv(rot) @ linear, np.zeros(3), np.c_[rot, origin]
  else:
    a, offset, pose = linear, origin, np.c_[np.eye(3), np.zeros(3)]
  # A mirror reverses the baked triangles, which keep facing out (as an environment bakes them).
  faces = _FACES[:, [0, 2, 1]] if np.linalg.det(a) < 0.0 else _FACES
  mesh = b.add_mesh((_BOX @ a.T + offset).astype(np.float32), faces)
  b.add_instance("mesh", mesh=mesh, material=reads, xform=pose.astype(np.float32), path="/box")
  return b.build(), a, offset, pose


def _write(a: np.ndarray, offset: np.ndarray):  # noqa: ANN202
  def write(r: rw.Renderer) -> None:
    r.per_world.columns("instance.object_to_baked", "/box").assign(np.asarray(a, np.float32).reshape(-1, 1, 3, 3))
    r.per_world.columns("instance.object_to_baked_offset", "/box").assign(np.asarray(offset, np.float32).reshape(-1, 1, 3))

  return write


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", _MAPS)
@pytest.mark.parametrize("rigid", [False, True], ids=["static", "rigid"])
def test_a_baked_mesh_reads_its_source_object_through_the_declared_map(device: str, case: str, rigid: bool) -> None:
  """Object coordinates and the object-space normal of a mesh baked with A, b read through the
  whole map, also when only its stretch went to the mesh; writing A and b moves nothing."""
  scene, a, offset, _pose = _baked(case, "object", rigid=rigid)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  before = _render(scene, device, per_world=per_world)
  got = _render(scene, device, per_world=per_world, write=_write(a, offset))
  for name in ("depth", "seg", "position", "normal"):
    np.testing.assert_array_equal(got[name], before[name], err_msg=name)
  hit = _hit(got)
  np.testing.assert_allclose(got["value"][hit], _object(got, *_MAPS[case])[hit], atol=2e-4)
  scene_n, a, offset, _pose = _baked(case, "object_normal", rigid=rigid)
  normals = _render(scene_n, device, per_world=per_world, write=_write(a, offset))
  want = normals["normal"][hit] @ _MAPS[case][0]
  want /= np.linalg.norm(want, axis=-1, keepdims=True)
  np.testing.assert_allclose(normals["value"][hit], want, atol=2e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_a_back_face_reads_the_same_object_coordinates(device: str) -> None:
  """Seen from inside the box (every face's back), the Object coordinates are still L^-1 (P - t):
  no side turns them."""
  linear, origin = _MAPS["sheared"]
  centre = linear @ (0.5 * (_LO + _HI)) + origin
  b, _plain, reads = _builder("object", camera=np.c_[_rot(0.4, 1), centre])
  mesh = b.add_mesh(_BOX.astype(np.float32), _FACES)
  b.add_instance(
    "mesh", mesh=mesh, material=reads, xform=np.c_[linear, origin].astype(np.float32), path="/box",
    flags=int(InstanceFlags.DEFAULT | InstanceFlags.DOUBLE_SIDED),
  )  # fmt: skip
  got = _render(b.build(), device)
  hit = _hit(got)
  np.testing.assert_allclose(got["value"][hit], _object(got, linear, origin)[hit], atol=2e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_two_worlds_read_their_own_maps_and_a_row_broadcasts(device: str) -> None:
  scene, a, offset, _pose = _baked("sheared", "object", rigid=False)
  other = _MAPS["mirrored"][0]  # the same mesh read as baked by another map
  per_world = rw.PerWorld(object_to_baked=["/box"])
  with rw.Renderer(rw.upload(scene, device=device), nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    view = r.per_world.columns("instance.object_to_baked", "/box")
    offsets = r.per_world.columns("instance.object_to_baked_offset", "/box")
    assert view.shape == offsets.shape == (2, 1)
    view.assign(a.reshape(1, 1, 3, 3).astype(np.float32))  # one row: every world's
    offsets.assign(offset.reshape(1, 1, 3).astype(np.float32))
    same = _images(r.render(), 2, device)
    view.assign(np.stack([a, other])[:, None].astype(np.float32))
    offsets.assign(np.stack([offset, -offset])[:, None].astype(np.float32))
    got = _images(r.render(), 2, device)
  for name in ("depth", "seg", "position"):
    np.testing.assert_array_equal(got[name], same[name], err_msg=name)
  hit = _hit({k: v[0] for k, v in got.items()})
  np.testing.assert_array_equal(same["value"][1], same["value"][0])
  np.testing.assert_allclose(got["value"][0][hit], _object({k: v[0] for k, v in got.items()}, a, offset)[hit], atol=2e-4)
  np.testing.assert_allclose(got["value"][1][hit], _object({k: v[1] for k, v in got.items()}, other, -offset)[hit], atol=2e-4)


def _merge_scene() -> rw.Scene:
  """Two stretched boxes reading Object and two plain ones, every one of one material group."""
  b, plain, reads = _builder("object")
  mesh = b.add_mesh(_BOX.astype(np.float32), _FACES)
  for k, mat in enumerate((plain, plain, reads, reads)):
    linear = 0.5 * _MAPS["stretched"][0]
    b.add_instance("mesh", mesh=mesh, material=mat, xform=np.c_[linear, [1.2 * k - 1.8, 0.0, 0.0]].astype(np.float32), label="a", segment=3)
  return b.build()


@pytest.mark.parametrize("device", _DEVICES)
def test_static_merging_renders_the_object_readers_as_unmerged(device: str) -> None:
  results = {}
  for merge in (False, True):
    gpu = rw.upload(_merge_scene(), device=device, options=rw.SceneOptions(merge_static_meshes=merge))
    results[merge] = gpu.ninstance
    with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=_settings()) as r:
      results[merge, "image"] = _images(r.render(), 1, device)
  assert results[True] == results[False] - 1  # the plain pair merges, the readers stay
  for name in ("value", "depth", "position"):
    np.testing.assert_allclose(results[True, "image"][name], results[False, "image"][name], atol=1e-5, err_msg=name)


@pytest.mark.parametrize("device", _DEVICES)
def test_prepared_static_merging_keeps_each_swappable_source_frame(device: str) -> None:
  """A plain pair that would merge keeps both transforms when each column may show Object."""
  b, plain, reads = _builder("object")
  mesh = b.add_mesh(_BOX.astype(np.float32), _FACES)
  origins = (np.array([-0.7, 0.0, 0.0]), np.array([0.65, 0.0, 0.0]))
  linears = (np.diag([0.55, 0.7, 0.6]), np.diag([0.65, 0.5, 0.65]))
  for linear, origin in zip(linears, origins, strict=True):
    b.add_instance("mesh", mesh=mesh, material=plain, path="/parts", label="same", segment=7, xform=np.c_[linear, origin].astype(np.float32))
  scene = b.build()
  per_world = rw.PerWorld(material=["instance.material"])
  expected = []
  for merge in (False, True):
    opts = rw.SceneOptions(merge_static_meshes=merge, prepare_material_swaps=merge)
    gpu = rw.upload(scene, device=device, options=opts)
    assert gpu.ninstance == 2 and gpu.instance_stretch is not None
    with rw.Renderer(gpu, nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
      initial = _images(r.render(), 2, device)
      selected = r.per_world["instance.material"]
      images = []
      for i in (1, 0):
        materials = np.full((2, 2), plain, np.int32)
        materials[1, i] = reads
        selected.assign(materials)
        images.append(_images(r.render(), 2, device))
        got = images[-1]
        for name in ("depth", "seg", "position", "normal"):
          np.testing.assert_array_equal(got[name], initial[name])
        np.testing.assert_array_equal(got["value"][0], initial["value"][0])
        world = {name: v[1] for name, v in got.items()}
        second = world["position"][..., 0] > 0.0
        own = _hit(world) & (second if i == 1 else ~second)
        other = _hit(world) & ~own
        assert own.any() and other.any()
        np.testing.assert_allclose(world["value"][own], _object(world, linears[i], origins[i])[own], atol=1e-5, rtol=0.0)
        np.testing.assert_array_equal(world["value"][other], initial["value"][1][other])
      selected.assign(np.full((2, 2), plain, np.int32))
      np.testing.assert_array_equal(_images(r.render(), 2, device)["value"], initial["value"])
      if not merge:
        expected = images
      else:
        for actual, independent in zip(images, expected, strict=True):
          for name in actual:
            np.testing.assert_array_equal(actual[name], independent[name])


@pytest.mark.parametrize("device", _DEVICES)
def test_an_instance_given_an_object_reader_per_world_reads_its_copy_stretch(device: str) -> None:
  """The stretched box shows the plain material; world 1 gives it the reader: the copy's stretch
  is there for it (any material may be given to any instance)."""
  b, plain, reads = _builder("object")
  linear, origin = _MAPS["stretched"]
  mesh = b.add_mesh(_BOX.astype(np.float32), _FACES)
  b.add_instance("mesh", mesh=mesh, material=plain, xform=np.c_[linear, origin].astype(np.float32), path="/box")
  per_world = rw.PerWorld(material=["instance.material"])

  def swap(r: rw.Renderer) -> None:
    table = r.per_world["instance.material"]
    values = table.numpy()
    values[1, 0] = reads
    table.assign(values)

  got = _render(b.build(), device, nworld=2, per_world=per_world, write=swap)
  world = {k: v[1] for k, v in got.items()}
  hit = _hit(world)
  np.testing.assert_allclose(world["value"][hit], _object(world, linear, origin)[hit], atol=2e-4)


@pytest.mark.parametrize("device", _DEVICES)
def test_register_mesh_keeps_the_maps_and_starts_the_new_instances_at_the_identity(device: str) -> None:
  scene, a, offset, _pose = _baked("stretched", "object", rigid=False)
  # A writable mesh beside the box, of the plain material (an asset to add to).
  b, plain, reads = _builder("object")
  box = b.add_mesh((_BOX @ a.T + offset).astype(np.float32), _FACES)
  b.add_instance("mesh", mesh=box, material=reads, path="/box")
  grid = np.array([[-3.0, -3.0, -1.0], [3.0, -3.0, -1.0], [0.0, 3.0, -1.0]], np.float32)
  ids = b.add_dynamic_mesh(0, MeshUpdate(0, grid, triangles=np.array([[0, 1, 2]], np.int32), material=np.zeros(1, np.int32)), materials=[plain])
  b.add_instance("mesh", mesh=ids[plain], material=plain, path="d0_m0")
  per_world = rw.PerWorld(object_to_baked=["/box", "d*"])
  with rw.Renderer(rw.upload(b.build(), device=device), nworld=1, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    _write(a, offset)(r)
    first = _images(r.render(), 1, device)
    scene_before = r.scene
    with pytest.raises(UnsupportedInputError, match="instance_stretch") as bad:
      r.register_mesh(
        MeshUpdate(7, grid, triangles=np.array([[0, 1, 2]], np.int32)),
        materials=[reads], owner=70, pose=np.diag([1.0, 1.0, 0.0, 1.0]).astype(np.float32),
      )
    assert bad.value.instance == f"d70_m{reads}" and r.scene is scene_before
    np.testing.assert_array_equal(_images(r.render(), 1, device)["value"], first["value"])
    r.register_mesh(MeshUpdate(7, grid * 0.1, triangles=np.array([[0, 1, 2]], np.int32), material=np.zeros(1, np.int32)), materials=[plain], owner=70, pose=np.eye(4, dtype=np.float32))
    np.testing.assert_allclose(r.per_world.columns("instance.object_to_baked", "/box").numpy()[0, 0], a, rtol=1e-6)
    np.testing.assert_allclose(r.per_world.columns("instance.object_to_baked_offset", "/box").numpy()[0, 0], offset, rtol=1e-6)
    new = r.per_world.columns("instance.object_to_baked", "d70_m0").numpy()[0, 0]
    np.testing.assert_array_equal(new, np.eye(3, dtype=np.float32))
    np.testing.assert_array_equal(r.per_world.columns("instance.object_to_baked_offset", "d70_m0").numpy()[0, 0], np.zeros(3))
    again = _images(r.render(), 1, device)
  # The box's hits (the plain writable triangle behind it emits nothing: -0.5 / _SCALE).
  hit = _hit({k: v[0] for k, v in first.items()}) & (first["value"][0][..., 1] > -2.0)
  assert hit.sum() > 0.05 * hit.size
  np.testing.assert_allclose(first["value"][0][hit], _object({k: v[0] for k, v in first.items()}, *_MAPS["stretched"])[hit], atol=2e-4)
  box = hit & np.all(first["seg"][0] == again["seg"][0], axis=-1)
  np.testing.assert_allclose(again["value"][0][box], first["value"][0][box], atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
def test_register_mesh_moves_the_overrides_of_a_merged_row_not_onto_the_new_asset(device: str) -> None:
  b, plain, alternate = _builder(None)
  mesh = b.add_mesh(_BOX.astype(np.float32), _FACES)
  for t in (-0.7, 0.7):
    b.add_instance("mesh", mesh=mesh, material=plain, path="/part", label="part", segment=4,
                   xform=np.c_[np.eye(3) * 0.5, [t, 0.0, 0.0]].astype(np.float32))
  update = MeshUpdate(0, _BOX.astype(np.float32), triangles=_FACES)
  dynamic = b.add_dynamic_mesh(0, update, materials=[plain])
  b.add_instance("mesh", mesh=dynamic[plain], material=plain, path="d0_m0")
  gpu = rw.upload(b.build(), device=device, options=rw.SceneOptions(merge_static_meshes=True, prepare_material_swaps=True))
  assert gpu.ninstance == 2  # the library has a graph, but none reads a source frame
  per_world = rw.PerWorld(material=["instance.material", "instance.color"], object_to_baked=["/part", "d*"])
  with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    r.per_world["instance.material"].assign([[plain, alternate]])
    r.per_world["instance.color"].assign([[[0.1, 0.2, 0.3, 1.0], [0.4, 0.5, 0.6, 1.0]]])
    r.per_world.columns("instance.object_to_baked_offset", "/part").assign([[[1.0, 2.0, 3.0]]])
    r.register_mesh(MeshUpdate(1, update.positions, triangles=update.triangles), materials=[plain], owner=1, pose=np.eye(4, dtype=np.float32))
    assert r.scene.ninstance == 3
    np.testing.assert_array_equal(r.per_world["instance.material"].numpy(), [[plain, plain, alternate]])
    colors = r.per_world["instance.color"].numpy()[0, :, :3]
    np.testing.assert_allclose(colors[[0, 2]], [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], rtol=1e-6)
    np.testing.assert_array_equal(r.per_world.columns("instance.object_to_baked_offset", "/part").numpy(), [[[1.0, 2.0, 3.0]]])
    np.testing.assert_array_equal(r.per_world.columns("instance.object_to_baked_offset", "d1_m0").numpy(), [[[0.0, 0.0, 0.0]]])


@pytest.mark.skipif(not wp.is_cuda_available(), reason="a captured graph")
def test_a_captured_frame_reads_the_maps_written_after_its_capture() -> None:
  """Writing A and b in place needs no new capture: the replay equals a fresh renderer's frame."""
  scene, a, offset, _pose = _baked("sheared", "object", rigid=False)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  with rw.Renderer(rw.upload(scene, device="cuda:0"), nworld=1, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    r.render(seed=3)
    view = r.per_world.columns("instance.object_to_baked", "/box")
    graph = r.capture(seed=3)
    _write(a, offset)(r)
    graph.launch()
    got = _images(r.outputs, 1, "cuda:0")
  with rw.Renderer(rw.upload(scene, device="cuda:0"), nworld=1, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    _write(a, offset)(r)
    want = _images(r.render(seed=3), 1, "cuda:0")
  for name in ("depth", "seg"):
    np.testing.assert_array_equal(got[name], want[name], err_msg=name)
  np.testing.assert_allclose(got["value"], want["value"], atol=1e-6)
  assert view.shape == (1, 1)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="the probe bake on the device")
def test_declaring_a_source_frame_preserves_probe_and_ao_geometry(record_property) -> None:
  scene, a, offset, _pose = _baked("stretched", "object", rigid=False)
  center = _BOX.mean(axis=0) @ a.T + offset
  ray_p = (center + np.array([0.0, 0.0, 3.0])).astype(np.float32)[None]
  ray_d = np.array([[0.0, 0.0, -1.0]], np.float32)
  settings = _settings().replace(**{"gi.enabled": True, "gi.basis": False, "gi.update_every": 0, "gi.bake_updates": 1})
  states = []
  for decl in (None, rw.PerWorld(object_to_baked=["/box"])):
    gpu = rw.upload(scene, device="cuda:0")
    with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=settings, per_world=decl) as r:
      r.render()
      ctx, frame = r.context(), r._frame()
      assert ctx.gi is not None and ctx.software.bvh is not None
      bvh = ctx.software.bvh
      probe_geo = r._baked._probe_geometry(ctx, frame, r._backend, traverse=False, refit=False)
      np.testing.assert_array_equal(probe_geo.instance_color.numpy(), frame.instance_color.numpy())
      see, _, walls = baked_lib._see_through_split(ctx)
      ao = baked_lib._emitters(frame, see).numpy()
      assert see[0] == walls.numpy()[0] == ao[0] == 0
      wf = r._backend.wavefront_renderer(ctx, frame)
      probe_frame = dataclasses.replace(frame, instance_color=probe_geo.instance_color)
      hit = queries.probe_rays_batched(wf, ctx, probe_frame, ray_p, ray_d, cull=False)
      assert hit.hit.numpy().tolist() == [True] and hit.instance_id.numpy().tolist() == [0]
      # The old mask was equivalent to zeroing this instance's alpha. The same ray then misses.
      hidden = frame.instance_color.numpy().copy()
      hidden[0, 0, 3] = 0.0
      masked = dataclasses.replace(probe_frame, instance_color=wp.array(hidden, dtype=wp.vec4, device=gpu.device))
      assert not queries.probe_rays_batched(wf, ctx, masked, ray_p, ray_d, cull=False).hit.numpy().any()
      states.append((hit.dist.numpy(), bvh.shared_ids.numpy(), bvh.shared_lower.numpy(), bvh.shared_upper.numpy(),
                     ctx.gi.cube.ao.numpy(), ctx.gi.struct.distance.numpy()))
  for reference, declared in zip(*states, strict=True):
    np.testing.assert_array_equal(reference, declared)
  record_property("probe_hit_owner", 0)
  record_property("probe_distance", states[1][0].tolist())
  record_property("shared_ids", states[1][1].tolist())
  record_property("ao_range", [float(states[1][4].min()), float(states[1][4].max())])


def _gi_source_scene() -> rw.Scene:
  b, _plain, reads = _builder("object")
  b.add_instance("mesh", mesh=b.add_mesh(_BOX.astype(np.float32), _FACES), material=reads, path="/emitter", segment=1)
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_weight=0.0, name="receiver"))
  b.add_instance("plane", size=(2.0, 2.0, 0.0), material=white, path="/receiver", segment=2)
  return b.build()


def _gi_source_renderer(scene: rw.Scene, worlds: int, *, gi: bool = True) -> rw.Renderer:
  settings = _settings().replace(**{
    "gi.enabled": gi, "gi.basis": False, "gi.update_every": 0, "gi.bake_updates": 1, "gi.rays": 32,
    "gi.bounds": ((-2.0, -2.0, -0.1), (2.0, 2.0, 1.5)), "gi.spacing": 0.5,
  })
  gpu = rw.upload(scene, device="cuda:0", options=rw.SceneOptions(emissive_lights=False))
  return rw.Renderer(gpu, nworld=worlds, resolution=(_W, _H), settings=settings, per_world=rw.PerWorld(object_to_baked=["/emitter"]))


def _gi_image(r: rw.Renderer) -> tuple[np.ndarray, np.ndarray]:
  out = r.render()
  raw = out.hdr.numpy().reshape(r.nworld, _H, _W, -1)[..., :3].astype(np.float64)
  pos = out.position.numpy().reshape(r.nworld, _H, _W, -1)[..., :3]
  depth = out.depth.numpy().reshape(r.nworld, _H, _W)
  r.poll_transport()
  receiver = (depth > 0.0) & (np.abs(pos[..., 2]) < 1e-4)
  assert receiver.sum() > 0
  return raw, receiver


@pytest.mark.skipif(not wp.is_cuda_available(), reason="the probe bake on the device")
def test_each_source_column_is_a_live_shared_gi_input(record_property) -> None:
  """Hash each source column in one world even with periodic updates disabled. Record first-frame
  and cold receiver values separately from the base renderer's later rebake."""
  scene = _gi_source_scene()
  a = np.eye(3, dtype=np.float32)[None, None]
  b = np.zeros((1, 1, 3), np.float32)
  with _gi_source_renderer(scene, 1, gi=False) as direct:
    direct_hdr, receiver = _gi_image(direct)
  with _gi_source_renderer(scene, 1) as r:
    before, _ = _gi_image(r)
    assert r.per_world_fields == frozenset()
    assert r.context().source_gi_fields == {"instance_object_to_baked", "instance_object_to_baked_offset"}
    assert r._baked.gi is not None and not r._baked._static_gi_ok
    assert r._baked.gi.groups._live >= r.context().source_gi_fields
    previous = before
    for which in ("a", "b"):
      vol = r._baked.gi
      assert vol is not None
      digest = vol.groups.shared_baked.numpy().copy()
      count = len(r._baked.log.bakes)
      if which == "a":
        a[0, 0] = np.diag([0.7, 0.8, 0.5])
        r.per_world.columns("instance.object_to_baked", "/emitter").assign(a)
      else:
        b[0, 0] = (0.5, 0.25, 0.1)
        r.per_world.columns("instance.object_to_baked_offset", "/emitter").assign(b)
      changed, _ = _gi_image(r)
      current = vol.groups.shared.numpy().copy()
      assert not np.array_equal(digest, current)
      first_bakes = len(r._baked.log.bakes) - count
      for _ in range(2):
        later, _ = _gi_image(r)
      assert len(r._baked.log.bakes) > count
      with _gi_source_renderer(scene, 1) as independent:
        independent.per_world.columns("instance.object_to_baked", "/emitter").assign(a)
        independent.per_world.columns("instance.object_to_baked_offset", "/emitter").assign(b)
        want, _ = _gi_image(independent)
      assert np.max(np.abs(want[receiver] - previous[receiver])) > 1e-6
      record_property(f"{which}_digest", [digest.tolist(), current.tolist()])
      record_property(f"{which}_bakes", [first_bakes, len(r._baked.log.bakes) - count])
      record_property(f"{which}_receiver_mean_indirect", [
        (v[receiver] - direct_hdr[receiver]).mean(axis=0).tolist() for v in (previous, changed, later, want)
      ])
      record_property(f"{which}_cold_difference", [float(np.max(np.abs(v - want))) for v in (changed, later)])
      previous = want
  with _gi_source_renderer(scene, 1) as r:
    _gi_image(r)
    r.capture()
    assert r._baked._capture_dynamic_shared


@pytest.mark.skipif(not wp.is_cuda_available(), reason="probe groups on the device")
@pytest.mark.parametrize("worlds", [2, 4])
def test_source_columns_participate_in_cold_gi_groups(worlds: int, record_property) -> None:
  with _gi_source_renderer(_gi_source_scene(), worlds) as r:
    a = np.tile(np.eye(3, dtype=np.float32), (worlds, 1, 1, 1))
    a[worlds // 2 :, 0] = np.diag([0.7, 0.8, 0.5])
    b = np.zeros((worlds, 1, 3), np.float32)
    av = r.per_world.columns("instance.object_to_baked", "/emitter")
    bv = r.per_world.columns("instance.object_to_baked_offset", "/emitter")
    av.assign(a)
    start, receiver = _gi_image(r)
    vol = r._baked.gi
    assert vol is not None
    if worlds == 2:
      assert vol.relight is not None
      relight = vol.relight
      before = relight.world_digest.numpy().copy()
      assert len(np.unique(before, axis=0)) == 2
      for field, view, values in (("a", av, a), ("b", bv, b)):
        if field == "a":
          values[1, 0, 1, 1] = 1.15
        else:
          values[1, 0] = (0.5, 0.25, 0.1)
        now = r._baked.log.snapshot(worlds).relights
        view.assign(values)
        first, _ = _gi_image(r)
        for _ in range(2):
          live, _ = _gi_image(r)
        assert r._baked.gi is not None and r._baked.gi.relight is not None
        current = r._baked.gi.relight.world_digest.numpy().copy()
        np.testing.assert_array_equal(current[0], before[0])
        assert not np.array_equal(current[1], before[1])
        calls = r._baked.log.snapshot(worlds).relights - now
        assert calls[0] == 0 and calls[1] > 0
        record_property(f"{field}_digests", [before.tolist(), current.tolist()])
        record_property(f"{field}_relights", calls.tolist())
        record_property(f"{field}_receiver_means", [x[receiver].mean(axis=0).tolist() for x in (start, first, live)])
        before = current
    else:
      assert vol.relight is None and vol.groups.ngroup == 2
      initial = vol.groups.world_group.numpy().copy()
      swap = [2, 3, 0, 1]
      assert initial[0] == initial[1] and initial[2] == initial[3] and initial[0] != initial[2]
      av.assign(a[swap])
      current, _ = _gi_image(r)
      np.testing.assert_array_equal(vol.groups.world_group.numpy(), initial[swap])
      record_property("representatives", vol.groups.rep.numpy().tolist())
      record_property("groups", [initial.tolist(), vol.groups.world_group.numpy().tolist()])
      record_property("swap_image_difference", float(np.max(np.abs(current - start[swap]))))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("case", ["stretched", "mirrored"])
def test_a_stretched_writable_instance_reads_its_source_object_coordinates(device: str, case: str) -> None:
  """A writable mesh's instance at a stretched transform reads the copy written with its rest
  stretch: Object is still L^-1 (P - t) over the asset's own points."""
  b, _plain, reads = _builder("object")
  linear, origin = _MAPS[case]
  first = MeshUpdate(0, _BOX.astype(np.float32), triangles=_FACES, material=np.full(len(_FACES), reads, np.int32))
  ids = b.add_dynamic_mesh(0, first, materials=[reads])
  b.add_instance("mesh", mesh=ids[reads], material=reads, xform=np.c_[linear, origin].astype(np.float32), path="d0_m1")
  got = _render(b.build(), device)
  hit = _hit(got)
  np.testing.assert_allclose(got["value"][hit], _object(got, linear, origin)[hit], atol=2e-4)


_REP_QUAD = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
_REP_TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
_REP_STEPS = np.array([[0, 0, 0], [3e-3, 0, 2e-6], [0, 4e-3, -3e-6]], np.float32)
_REP_DOT = (0.25, 0.3, 0.9)


@wp.kernel
def _source_samples(
  tables: graph_lib.GraphTables,
  positions: wp.array1d[wp.vec3],
  ids: wp.array1d[int],
  pos: wp.array1d[wp.vec3],
  rot: wp.array1d[wp.mat33],
  steps: wp.array1d[wp.vec3],
  root: int,
  scratch: wp.array3d[wp.vec4],
  output: wp.array2d[wp.vec4],
):
  lane = wp.tid()
  i = ids[lane]
  world = lane // 2
  centre = graph_lib.source_point(tables, world, i, positions[lane], pos[i], rot[i])
  for j in range(3):
    sample = centre if j == 0 else graph_lib.moved(centre, steps[j], wp.vec2(0.0), wp.vec2(0.0))
    graph_lib.eval_graph(tables, root, sample, lane, scratch)
    leaf, _mat, _weight = graph_lib.graph_leaf(tables, root, 0, lane, scratch)
    vector = graph_lib.read_binding(tables, leaf, wp.static(int(Binding.BASE_COLOR)), lane, scratch)
    dot = graph_lib.read_binding(tables, leaf, wp.static(int(Binding.EMISSION)), lane, scratch)
    output[lane, j] = wp.vec4(vector[0], vector[1], vector[2], dot[0])


def _representative_scene(linears: np.ndarray, origins: np.ndarray, points: np.ndarray) -> tuple[rw.Scene, int]:
  b, plain, root = _builder("object")
  g = GraphBuilder()
  point = g.node(Op.OBJECT, [])
  dot = g.node(Op.DOT, [point, g.const(_REP_DOT)])
  b.set_material_graph(root, g.build(g.leaf(plain, {Binding.BASE_COLOR: point, Binding.EMISSION: dot})))
  mesh = b.add_mesh(points, _REP_TRIS)
  for i, (linear, origin) in enumerate(zip(linears, origins, strict=True)):
    b.add_instance("mesh", mesh=mesh, material=root, path=f"/quad{i}", segment=i + 41, xform=np.c_[linear, origin].astype(np.float32))
  return b.build(), root


def _representative_reads(gpu: rw.GpuScene, root: int, a: np.ndarray, b: np.ndarray, ray_origins: np.ndarray):
  device = gpu.device
  worlds = len(a)
  per_world = rw.PerWorld(object_to_baked=["/quad*"])
  with rw.Renderer(gpu, nworld=worlds, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    r.per_world.columns("instance.object_to_baked", "/quad*").assign(a)
    r.per_world.columns("instance.object_to_baked_offset", "/quad*").assign(b)
    hit = r.probe_rays(
      np.tile(ray_origins, (worlds, 1)), np.tile([0, 0, -1], (2 * worlds, 1)),
      world_ids=np.repeat(np.arange(worlds, dtype=np.int32), 2),
    )
    assert hit.hit.numpy().all()
    np.testing.assert_array_equal(hit.instance_id.numpy(), np.tile([0, 1], worlds))
    frame = r._frame(None)
    assert r.layout.compact and r.layout.nshared == 2
    pos, rot = frame.shared_poses(r.layout)
    table = frame_structs.graph_tables(r.context(), frame)
    steps = wp.array(_REP_STEPS, dtype=wp.vec3, device=device)
    assert gpu.graph is not None
    scratch = wp.empty((graph_lib.NPAGES, gpu.graph.program.max_registers, 2 * worlds), dtype=wp.vec4, device=device)
    output = wp.empty((2 * worlds, 3), dtype=wp.vec4, device=device)
    wp.launch(_source_samples, dim=2 * worlds, inputs=[table, hit.position, hit.instance_id, pos, rot, steps, root, scratch],
              outputs=[output], device=device)
    return (
      output.numpy().reshape(worlds, 2, 3, 4), hit.position.numpy().reshape(worlds, 2, 3),
      hit.dist.numpy().reshape(worlds, 2), hit.face_id.numpy().reshape(worlds, 2),
    )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("first", [0, 1])
def test_rounded_key_readers_use_the_same_actual_copy_at_all_three_points(device: str, first: int, record_property) -> None:
  stretches = np.repeat(np.diag([1.0, 1.0, 0.001])[None], 2, axis=0).astype(np.float32)
  stretches[1, 0, 2] = stretches[1, 2, 0] = 4e-8
  if first:
    stretches = stretches[::-1].copy()
  s = np.cbrt(np.linalg.det(stretches.astype(np.float64)))
  authored = stretches / s[:, None, None]
  np.testing.assert_array_equal(np.round(authored[0], 6), np.round(authored[1], 6))
  origins = np.array([[-1.75, 0.0, 0.0], [1.75, 0.0, 0.0]], np.float32)
  scene, root = _representative_scene(stretches, origins, _REP_QUAD)
  options = rw.SceneOptions(morton_reorder=False)
  gpu = rw.upload(scene, device=device, options=options)
  mesh = gpu.tables["instance.mesh"].numpy()[0]
  assert mesh[0] == mesh[1] and gpu.instance_stretch is not None
  rest = gpu.instance_stretch.numpy()
  np.testing.assert_array_equal(rest[0].view(np.uint32), rest[1].view(np.uint32))
  np.testing.assert_allclose(rest[0], authored[0], atol=1e-12, rtol=1e-7)
  pose = np.asarray(gpu.init_pose.rot)
  np.testing.assert_allclose(pose, np.eye(3)[None] * s[:, None, None], rtol=1e-7, atol=1e-12)
  vertices = gpu.meshes.points[mesh[0]]
  np.testing.assert_allclose(vertices, _REP_QUAD.astype(np.float64) @ authored[0].T, atol=1e-12, rtol=1e-7)
  np.testing.assert_array_equal(gpu.meshes.faces[mesh[0]], _REP_TRIS)
  a = np.tile(np.eye(3, dtype=np.float32), (2, 2, 1, 1))
  a[1, 0, 0, 1] = 0.1
  a[1, 1, 0, 0] = 0.9
  b = np.zeros((2, 2, 3), np.float32)
  b[1] = [[0.02, 0.01, 1e-6], [0.04, 0.03, -1e-6]]
  rays = origins + np.array([0.75, 0.125, 2.0], np.float32)
  got, hit, depth, face = _representative_reads(gpu, root, a, b, rays.astype(np.float32))
  values = hit[:, :, None, :].astype(np.float64) + _REP_STEPS
  pb = pose.astype(np.float64) @ rest.astype(np.float64)
  linear = pb @ a
  t = origins + np.einsum("ixy,wiy->wix", pb, b)
  obj = np.einsum("wixy,wiky->wikx", np.linalg.inv(linear), values - t[:, :, None, :])
  expected = np.concatenate([obj, (obj @ _REP_DOT)[..., None]], axis=-1)
  assert np.all(np.abs(got - expected) <= 1e-5 * np.maximum(1.0, np.abs(expected)))
  wrong_linear = pose.astype(np.float64) @ authored @ a
  wrong_t = origins + np.einsum("ixy,wiy->wix", pose.astype(np.float64) @ authored, b)
  wrong = np.einsum("wixy,wiky->wikx", np.linalg.inv(wrong_linear), values - wrong_t[:, :, None, :])
  wrong_error = float(np.max(np.abs(wrong[:, 1] - obj[:, 1])))
  assert wrong_error > 1e-5
  for w in range(2):
    independent, independent_root = _representative_scene(pose, origins, vertices)
    cold = rw.upload(independent, device=device, options=options)
    flat_a = (rest.astype(np.float64) @ a[w:w+1]).astype(np.float32)
    flat_b = np.einsum("ixy,wiy->wix", rest.astype(np.float64), b[w:w+1]).astype(np.float32)
    want, cold_hit, cold_depth, cold_face = _representative_reads(cold, independent_root, flat_a, flat_b, rays.astype(np.float32))
    np.testing.assert_array_equal(hit[w:w+1], cold_hit)
    np.testing.assert_array_equal(depth[w:w+1], cold_depth)
    np.testing.assert_array_equal(face[w:w+1], cold_face)
    assert np.all(np.abs(want - got[w:w+1]) <= 1e-5 * np.maximum(1.0, np.abs(expected[w:w+1])))
  record_property("mesh", mesh.tolist())
  record_property("representative_bits", rest.view(np.uint32).tolist())
  record_property("actual_pose", pose.tolist())
  record_property("centre_and_offsets", got.tolist())
  record_property("maximum_f64_error", float(np.max(np.abs(got - expected))))
  record_property("wrong_representative_error", wrong_error)


@pytest.mark.parametrize("device", _DEVICES)
def test_source_columns_reset_only_the_affected_worlds_native_taa(device: str, record_property) -> None:
  scene, a0, b0, _pose = _baked("stretched", "object", rigid=False)
  scene_gpu = rw.upload(scene, device=device)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  output = dataclasses.replace(
    rw.Outputs.of("hdr", "rgb", "depth", "seg"), motion=rw.settings.MotionOutput(status=True)
  )
  settings = _settings().replace(**{"aa.mode": "taa", "outputs": output})
  with rw.Renderer(scene_gpu, nworld=2, resolution=(_W, _H), settings=settings, per_world=per_world) as r, rw.Renderer(
    scene_gpu, nworld=2, resolution=(_W, _H), settings=settings, per_world=per_world
  ) as control:
    assert r._source_history is not None and r._history is not None and r._taa is not None
    assert control._history is not None and control._taa is not None
    control._source_history = None
    manual = wp.zeros(2, dtype=int, device=device)
    control._history.struct.reset_color = manual
    active = wp.array([0, 1], dtype=int, device=device)
    a = np.tile(np.asarray(a0, np.float32), (2, 1, 1, 1))
    b = np.tile(np.asarray(b0, np.float32), (2, 1, 1))

    def write(field: str) -> None:
      for out in (r, control):
        if field in ("a", "both"):
          out.per_world.columns("instance.object_to_baked", "/box").assign(a)
        if field in ("b", "both"):
          out.per_world.columns("instance.object_to_baked_offset", "/box").assign(b)

    def draw(reset: int) -> list[int]:
      manual.assign([0, reset])
      got = r.render(seed=3, active=active)
      want = control.render(seed=3, active=active)
      for field in ("hdr", "rgb", "depth", "seg", "motion", "flow_status"):
        np.testing.assert_array_equal(getattr(got, field).numpy(), getattr(want, field).numpy(), err_msg=field)
      r.poll_transport()
      control.poll_transport()
      history = r._history.struct
      expected = control._history.struct
      for field in ("frame", "count", "jitter"):
        np.testing.assert_array_equal(getattr(history, field).numpy(), getattr(expected, field).numpy(), err_msg=field)
      frames = history.frame.numpy()
      slot = (frames - 1) % 2
      lens = r._taa.hist_len.numpy()[np.arange(2), slot]
      want_lens = control._taa.hist_len.numpy()[np.arange(2), slot]
      np.testing.assert_array_equal(lens, want_lens)
      return lens.max(axis=1).tolist()

    write("both")
    draw(1)
    for _ in range(4):
      draw(0)
    version = r._graph_version()
    counts = []
    a[1, 0] *= 0.85
    write("a")
    counts.append(draw(1))
    counts.append(draw(0))
    b[1, 0] += [0.08, -0.05, 0.02]
    write("b")
    counts.append(draw(1))
    counts.append(draw(0))
    write("both")  # writing the exact same maps does not invalidate anything
    counts.append(draw(0))
    a[1, 0], b[1, 0] = a0, b0
    write("both")
    counts.append(draw(1))
    counts.append(draw(0))
    active.assign([0, -1])
    a[1, 0] *= 0.95
    write("a")
    counts.append(draw(0))
    active.assign([0, 1])
    counts.append(draw(1))
    counts.append(draw(0))
    assert all(c[0] > 1 for c in counts)
    assert all(counts[k][1] == 1 for k in (0, 2, 5, 8))
    assert r._graph_version() == version
    record_property("taa_history_lengths", counts)
  with rw.Renderer(scene_gpu, nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world) as no_taa:
    assert no_taa._source_history is None


def _source_failure(r: rw.Renderer, device: str, call) -> UnsupportedInputError:
  with pytest.raises(UnsupportedInputError) as got:
    call()
    wp.synchronize_device(device)
    r.poll_transport()
  return got.value


def _watch_cadence(monkeypatch: pytest.MonkeyPatch, every: int) -> None:
  # Watch has an off path even though the public tuning constructor requires a positive cadence.
  test_tuning = dataclasses.replace(tuning.current())
  object.__setattr__(test_tuning, "validate_every", every)
  monkeypatch.setattr(tuning, "current", lambda: test_tuning)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("every", "write"), [(0, "host"), (1, "device"), (3, "array")])
def test_bad_source_maps_are_refused_before_publication(
  device: str, every: int, write: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  scene, _a, _offset, _pose = _baked("stretched", "object", rigid=False)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  _watch_cadence(monkeypatch, every)
  with rw.Renderer(
    rw.upload(scene, device=device), nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world
  ) as r:
    previous = _images(r.render(), 2, device)
    view = r.per_world.columns("instance.object_to_baked", "/box")
    bad = np.stack([np.eye(3), np.diag([1.0, 1.0, 0.0])]).astype(np.float32)[:, None]
    if write == "host":
      view.assign(bad[1:])  # one host row is broadcast to both worlds
    elif write == "device":
      view.assign(wp.array(bad, dtype=wp.mat33, device=device))
    else:
      view.array.assign(bad)
    e = _source_failure(r, device, r.render)
    assert (e.field, e.instance, e.material) == ("instance.object_to_baked", "/box", "reads")
    assert "submission 2" in str(e) and "column 0" in str(e) and "singular" in str(e)
    if write != "host":
      assert "world 1" in str(e)
    # The rejected submission cannot replace the last ready HDR, ids or depths.
    after = _images(r.outputs, 2, device)
    for name in ("value", "depth", "seg"):
      np.testing.assert_array_equal(after[name], previous[name])


@pytest.mark.parametrize("device", _DEVICES)
def test_swapping_to_an_inverse_reader_checks_the_live_table_on_its_first_frame(device: str) -> None:
  b, plain, reads = _builder("object")
  b.add_instance("mesh", mesh=b.add_mesh(_BOX.astype(np.float32), _FACES), material=plain, path="/box")
  per_world = rw.PerWorld(object_to_baked=["/box"], material=["instance.material"])
  with rw.Renderer(rw.upload(b.build(), device=device), nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    view = r.per_world.columns("instance.object_to_baked", "/box")
    view.assign(np.zeros((1, 1, 3, 3), np.float32))
    r.render()
    wp.synchronize_device(device)
    r.poll_transport()
    source = wp.array([[plain], [reads]], dtype=int, device=device)
    r.bind_per_world("instance.material", source)
    e = _source_failure(r, device, r.render)
    assert e.field == "instance.object_to_baked" and e.material == "reads"
    assert "world 1" in str(e) and "submission 2" in str(e)


@pytest.mark.parametrize("device", _DEVICES)
def test_profile_requires_a_finite_baked_offset(device: str) -> None:
  scene, _a, _offset, _pose = _baked("stretched", "object", rigid=False)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  with rw.Renderer(rw.upload(scene, device=device), nworld=1, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    r.per_world.columns("instance.object_to_baked_offset", "/box").assign(np.array([[[0.0, np.inf, 0.0]]], np.float32))
    with pytest.raises(UnsupportedInputError, match="submission 1") as got:
      r.profile(attribution="none")
    assert got.value.field == "instance.object_to_baked_offset"


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA replay and pinned notification")
def test_captured_source_error_retains_the_first_submission_after_the_input_is_corrected(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  device = "cuda:0"
  scene, _a, _offset, _pose = _baked("stretched", "object", rigid=False)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  valid = np.tile(np.eye(3, dtype=np.float32), (2, 1, 1, 1))
  bad = valid.copy()
  bad[1, 0, 2, 2] = 0.0
  _watch_cadence(monkeypatch, 0)
  with rw.Renderer(
    rw.upload(scene, device=device), nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world
  ) as r:
    view = r.per_world.columns("instance.object_to_baked", "/box")
    input_array = wp.array(valid, dtype=wp.mat33, device=device)
    captured = r.capture(step=lambda: view.assign(input_array))
    wp.synchronize_device(device)
    r.poll_transport()
    input_array.assign(bad)
    captured.launch()
    input_array.assign(valid)
    # Submit an already recorded frame before the host consumes the notification. Its later
    # good values cannot erase the failed submission or make its output publishable.
    captured.segments.launch()
    wp.synchronize_device(device)
    np.testing.assert_array_equal(view.numpy(), valid)
    with pytest.raises(UnsupportedInputError, match="world 1") as got:
      r.poll_transport()
    assert got.value.field == "instance.object_to_baked" and "singular" in str(got.value)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA final notification without another render")
def test_close_checks_the_final_source_submission() -> None:
  device = "cuda:0"
  scene, _a, _offset, _pose = _baked("stretched", "object", rigid=False)
  per_world = rw.PerWorld(object_to_baked=["/box"])
  r = rw.Renderer(rw.upload(scene, device=device), nworld=1, resolution=(_W, _H), settings=_settings(), per_world=per_world)
  r.render()
  r.per_world.columns("instance.object_to_baked", "/box").assign(np.zeros((1, 1, 3, 3), np.float32))
  r.render()
  with pytest.raises(UnsupportedInputError, match="submission 2"):
    r.close()
  r.close()
