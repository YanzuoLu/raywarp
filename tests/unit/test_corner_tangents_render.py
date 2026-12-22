"""Rendering a tangent-space Normal Map node on meshes with corner tangent layers
(`gpu_scene.CornerFrames`): every hit takes the normal the reference forms from the mesh's
object-space tangent, bitangent sign and normal of the UV set the node names through the inverse
transpose of the source object's map (a stretched, sheared or mirrored instance's mesh copy and a
declared per-world object-to-baked matrix included), a mesh without that set keeps its shading
normal (no other set stands in, the upload reports it), and the map changes neither depth nor ids."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from fixtures import shader_graph_reference as ref

import raywarp as rw
from raywarp.scene import Camera
from raywarp.scene.model.lights import Light
from raywarp.scene.model.mesh_update import MeshCapacity, MeshUpdate
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op
from raywarp.scene.model.types import LightKind

pytestmark = pytest.mark.slow  # the shading kernels take minutes to compile on the CPU

_W, _H = 40, 30
_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_QUAD = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]])
_TRIS = np.array([[0, 1, 2], [0, 2, 3]])
_COLOR = (0.75, 0.35, 0.85)
# The layers' tangents (constant over the quad: their interpolation is exact), not unit, not in the
# plane, and the second set's sign negative.
_T0 = np.array([0.9, 0.3, 0.05, 1.0])
_T1 = np.array([-0.2, 1.1, -0.1, -1.0])
# The authored normals: tilted the same at every corner, not unit.
_N = np.array([0.1, -0.05, 0.95])


def _xform(angle: float, scale: float) -> np.ndarray:
  c, s = math.cos(angle), math.sin(angle)
  return np.c_[scale * np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3)]


def _scene(
  *, uv_set: int | None, layers: tuple[int, ...] = (0, 1), smooth: bool = True, strength: float = 1.0,
  xform=None, original: np.ndarray | None = None, writable: MeshUpdate | None = None,
) -> rw.Scene:
  """The quad (its tangent `layers`, authored normals with `smooth`) under an oblique camera, its
  material a leaf whose normal is a tangent-space Normal Map of UV set `uv_set` (None: none)."""
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5, name="base"))
  root = b.add_material(rw.Material(name="root"))
  g = GraphBuilder()
  bindings = {}
  if uv_set is not None:
    color = g.const((*_COLOR, 1.0))
    bindings[Binding.NORMAL] = g.node(Op.NORMAL_MAP, [color, g.const(strength)], sub=0, params=[(float(uv_set), 0.0, 0.0, 0.0)])
  b.set_material_graph(root, g.build(g.leaf(base, bindings)))
  attributes = {"uvs": _QUAD[:, :2] * 0.5 + 0.5}
  if smooth:
    attributes["normals"] = np.tile(_N, (4, 1))
  if original is not None:
    attributes["object_normals"] = np.tile(original, (2, 3, 1))
  if 0 in layers:
    attributes["tangents"] = np.tile(_T0, (4, 1))
  if 1 in layers:
    attributes["tangents1"], attributes["tangent1_idx"] = np.tile(_T1, (6, 1)), np.arange(6).reshape(2, 3)
  if writable is None:
    mesh = b.add_mesh(_QUAD, _TRIS, **attributes)
  else:
    mesh = b.add_dynamic_mesh(writable.asset, writable, materials=[root], capacity=MeshCapacity(4, (2,)))[root]
  b.add_instance("mesh", mesh=mesh, material=root, xform=_xform(0.0, 1.0) if xform is None else xform, path="/quad")
  eye = np.array([0.05, -0.2, 4.5])  # every mapped normal faces the camera (cosine >= 0.18)
  f = -eye / np.linalg.norm(eye)
  r = np.cross(f, [0.0, 0.0, 1.0])
  r /= np.linalg.norm(r)
  rot = np.stack([r, np.cross(r, f), -f], axis=1)
  b.add_camera("cam", Camera(focal_length=35.0, horizontal_aperture=24.0, vertical_aperture=18.0, xform=np.c_[rot, eye]))
  b.add_light(Light(kind=LightKind.DISTANT, intensity=3.0, xform=np.c_[np.eye(3), np.zeros(3)].astype(np.float32)))
  return b.build()


def _settings() -> rw.RenderSettings:
  return rw.RenderSettings.fast(
    **{
      "performance.traversal": "software",
      "gi.enabled": False,
      "reflections.enabled": False,
      "outputs": rw.Outputs.of("hdr", "normal", "depth", "seg"),
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "aa.spp": 1,
    }
  )


def _images(out: rw.RenderOutputs, nworld: int = 1) -> dict[str, np.ndarray]:
  return {
    "normal": out.normal.numpy().reshape(nworld, _H, _W, 3).astype(np.float64)[0 if nworld == 1 else slice(None)],
    "depth": out.depth.numpy().reshape(nworld, _H, _W).copy()[0 if nworld == 1 else slice(None)],
    "seg": out.seg.numpy().reshape(nworld, _H, _W, -1).copy()[0 if nworld == 1 else slice(None)],
  }


def _render(scene: rw.Scene, device: str) -> dict[str, np.ndarray]:
  with rw.Renderer(rw.upload(scene, device=device), nworld=1, resolution=(_W, _H), settings=_settings()) as r:
    return _images(r.render())


def _want(
  uv_set: int, *, smooth: bool = True, strength: float = 1.0, xform=None, baked=None,
  original: np.ndarray | None = None, tangent1: np.ndarray = _T1,
) -> np.ndarray:
  """The reference's world normal (`shader_graph_reference.normal_map`) on the quad's front (`baked`: the
  source object's map to the mesh, A)."""
  m = np.eye(4)
  m[:3] = _xform(0.0, 1.0) if xform is None else xform
  linear = m[:3, :3] @ (np.eye(3) if baked is None else baked)
  ng = ref._unit(np.linalg.inv(m[:3, :3]).T @ [0.0, 0.0, 1.0])  # noqa: SLF001
  flat = ref._unit(linear.T @ ng)  # noqa: SLF001
  point = {
    "n": ng,
    "ng": ng,
    "incoming": np.array([0.0, 0.0, 1.0]),
    "object_linear": linear,
    "object_normal": original if original is not None else (_N if smooth else flat),
    "tangent0": _T0,
    "tangent1": tangent1,
  }
  return ref.normal_map(0, np.array(_COLOR), strength, np.array([float(uv_set), 0.0, 0.0, 0.0]), point)


def _angle_deg(a: np.ndarray, b: np.ndarray) -> float:
  a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
  return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)))


def _angles(image: dict[str, np.ndarray], want: np.ndarray) -> np.ndarray:
  hit = np.isfinite(image["depth"]) & (image["depth"] > 0.0) & (np.linalg.norm(image["normal"], axis=-1) > 0.5)
  assert hit.sum() > 0.3 * hit.size
  return np.array([_angle_deg(n, want) for n in image["normal"][hit]])


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
  ("uv_set", "smooth", "strength", "xform"),
  [
    (0, True, 1.0, None),
    (1, True, 1.0, None),
    (0, False, 1.0, None),
    (1, True, 0.4, None),
    (0, True, 2.0, _xform(0.5, 1.3)),
    # Mesh copies of stretched instances (their source object's frame read back through it).
    (0, True, 1.0, np.c_[np.diag([1.3, 0.7, 1.0]), np.zeros(3)]),
    (1, False, 1.0, np.c_[[[1.0, 0.4, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], np.zeros(3)]),
    (0, True, 1.0, np.c_[np.diag([-1.0, 1.0, 1.0]), np.zeros(3)]),
  ],
  ids=["set0", "set1", "flat", "weak", "rotated", "stretched", "sheared", "mirrored"],
)
def test_a_tangent_space_normal_map_forms_the_reference_normal(device: str, uv_set: int, smooth: bool, strength: float, xform) -> None:  # noqa: ANN001
  plain = _render(_scene(uv_set=None, smooth=smooth, xform=xform), device)
  got = _render(_scene(uv_set=uv_set, smooth=smooth, strength=strength, xform=xform), device)
  np.testing.assert_array_equal(got["depth"], plain["depth"])
  np.testing.assert_array_equal(got["seg"], plain["seg"])
  want = _want(uv_set, smooth=smooth, strength=strength, xform=xform)
  assert _angles(plain, want).min() > 5.0
  assert _angles(got, want).max() < 0.05


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("mirrored", [False, True])
def test_an_explicit_object_normal_is_the_tangent_frame_base(device: str, mirrored: bool) -> None:
  pose = np.c_[np.diag([-1.0 if mirrored else 1.0, 0.7, 1.4]), np.zeros(3)]
  original = np.array([-0.28, 0.25, 1.2], np.float32)
  got = _render(_scene(uv_set=1, xform=pose, original=original), device)
  control = _render(_scene(uv_set=1, xform=pose), device)
  expected = _want(1, xform=pose, original=original)
  assert _angles(got, expected).max() < 0.1
  assert _angles(control, expected).min() > 1.0
  for key in ("depth", "seg"):
    np.testing.assert_array_equal(got[key], control[key])


@pytest.mark.parametrize("device", _DEVICES)
def test_a_missing_set_keeps_the_shading_normal_and_is_reported(device: str) -> None:
  scene = _scene(uv_set=1, layers=(0,))
  got = _render(scene, device)
  plain = _render(_scene(uv_set=None, layers=(0,)), device)
  np.testing.assert_array_equal(got["normal"], plain["normal"])
  assert scene.report.approximated["graph.normal_map.no_tangents(uv1)"] == 1


_BAKED = (np.array([[1.2, 0.3, 0.0], [0.0, 0.8, 0.0], [0.1, 0.0, 1.0]]), np.diag([-1.0, 1.0, 1.0]))


@pytest.mark.parametrize("device", _DEVICES)
def test_each_world_reads_its_object_to_baked_matrix(device: str) -> None:
  """Two worlds of one declared instance, each its own matrix A (written as NumPy, one world's row
  broadcast first), against the reference through the pose times A; its offset b moves no
  geometry and turns no normal; an undeclared or unmatched request raises."""
  scene = _scene(uv_set=0)
  per_world = rw.PerWorld(object_to_baked=["/quad"])
  with rw.Renderer(rw.upload(scene, device=device), nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    view = r.per_world.columns("instance.object_to_baked", "/quad")
    assert view.shape == (2, 1)
    np.testing.assert_array_equal(view.numpy(), np.broadcast_to(np.eye(3, dtype=np.float32), (2, 1, 3, 3)))
    identity = _images(r.render(), 2)
    view.assign(_BAKED[0].reshape(1, 1, 3, 3))  # one row: every world's
    np.testing.assert_allclose(view.numpy(), np.broadcast_to(_BAKED[0], (2, 1, 3, 3)), atol=1e-7)
    view.assign(np.stack(_BAKED)[:, None])
    got = _images(r.render(), 2)
    offset = r.per_world.columns("instance.object_to_baked_offset", "/quad")
    assert offset.shape == (2, 1)
    np.testing.assert_array_equal(offset.numpy(), np.zeros((2, 1, 3), np.float32))
    offset.assign(np.array([[[0.5, -2.0, 3.0]], [[-1.0, 0.25, 0.0]]], np.float32))
    shifted = _images(r.render(), 2)
    with pytest.raises(ValueError, match="no instance|matches nothing|not declared|matching"):
      r.per_world.columns("instance.object_to_baked", "/nothing")
  for w in range(2):
    np.testing.assert_array_equal(got["depth"][w], identity["depth"][w])
    for name in ("depth", "seg", "normal"):
      np.testing.assert_array_equal(shifted[name][w], got[name][w])
    want = _want(0, baked=_BAKED[w])
    assert _angles({k: v[w] for k, v in got.items()}, want).max() < 0.05
    assert _angles({k: v[w] for k, v in identity.items()}, want).min() > 1.0


@pytest.mark.parametrize("device", _DEVICES)
def test_replay_reads_only_the_changed_writable_tangent_and_each_worlds_matrix(device: str, record_property) -> None:
  original = np.array([-0.28, 0.25, 1.2], np.float32)
  changed = np.array([0.85, 0.5, 0.1, -1.0], np.float32)
  pose = np.c_[np.diag([-1.0, 0.7, 1.4]), np.zeros(3)]
  update = MeshUpdate(
    0, _QUAD, triangles=_TRIS, normals=np.tile(_N, (2, 3, 1)),
    tangents1=np.tile(_T1, (2, 3, 1)), object_normals=np.tile(original, (2, 3, 1)),
  )
  host = _scene(uv_set=1, xform=pose, writable=update)
  gpu = rw.upload(host, device=device)
  per_world = rw.PerWorld(object_to_baked=["/quad"])
  with rw.Renderer(gpu, nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world) as r:
    before = _images(r.render(seed=17), 2)
    captured = r.capture(seed=17) if wp.get_device(device).is_cuda else None
    version = r.debug.graph_version()
    writer, tables = r._writable, gpu.meshes.corners
    assert writer is not None and tables is not None
    old_stats = writer.stats.copy()
    r.update_meshes([MeshUpdate(0, _QUAD, tangents1=np.tile(changed, (2, 3, 1)))], frame=1)

    def frame() -> dict[str, np.ndarray]:
      if captured is None:
        return _images(r.render(seed=17), 2)
      captured.launch()
      return _images(r.outputs, 2)

    modified = frame()
    assert r.debug.graph_version() == version and gpu.meshes.corners is tables
    assert writer.stats["builds"] == old_stats["builds"] and writer.stats["refits"] == old_stats["refits"]
    assert writer.stats["upload_bytes"] - old_stats["upload_bytes"] == 2 * 3 * 16
    columns = r.per_world.columns("instance.object_to_baked", "/quad")
    columns.assign(np.stack([np.eye(3), _BAKED[0]])[:, None])
    shifted = frame()
    assert r.debug.graph_version() == version and gpu.meshes.corners is tables
    for name in ("depth", "seg"):
      np.testing.assert_array_equal(before[name], modified[name])
      np.testing.assert_array_equal(before[name], shifted[name])
    np.testing.assert_array_equal(modified["normal"][0], shifted["normal"][0])
    errors = []
    for w, baked in enumerate((np.eye(3), _BAKED[0])):
      want = _want(1, xform=pose, baked=baked, original=original, tangent1=changed)
      errors.append(float(_angles({k: v[w] for k, v in shifted.items()}, want).max()))
    assert max(errors) < 0.1
    assert _angles({k: v[0] for k, v in before.items()}, _want(1, xform=pose, original=original, tangent1=changed)).min() > 1.0
    record_property("max_degrees_by_world", errors)
    record_property("tangent_upload_bytes", writer.stats["upload_bytes"] - old_stats["upload_bytes"])


def test_an_undeclared_object_to_baked_request_says_what_to_declare() -> None:
  scene = _scene(uv_set=0)
  with rw.Renderer(rw.upload(scene, device="cpu"), nworld=1, resolution=(_W, _H), settings=_settings()) as r:
    with pytest.raises(ValueError, match="object_to_baked"):
      r.per_world.columns("instance.object_to_baked", "/quad")
