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
from raywarp.scene.model.types import InstanceFlags, LightKind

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
_UNDISPLACED = np.array([0.33, 0.21, 1.03], np.float32)
_UNDISPLACED_EDIT = np.array([-0.29, 0.22, 1.02], np.float32)


def _xform(angle: float, scale: float) -> np.ndarray:
  c, s = math.cos(angle), math.sin(angle)
  return np.c_[scale * np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), np.zeros(3)]


def _scene(
  *, uv_set: int | None, layers: tuple[int, ...] = (0, 1), smooth: bool = True, strength: float = 1.0,
  xform=None, original: np.ndarray | None = None, writable: MeshUpdate | None = None,
  undisplaced: np.ndarray | None = None, use_original_base: bool = False, back: bool = False,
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
    bindings[Binding.NORMAL] = g.node(
      Op.NORMAL_MAP, [color, g.const(strength)], sub=0, params=[(float(uv_set), 0.0, float(use_original_base), 0.0)]
    )
  b.set_material_graph(root, g.build(g.leaf(base, bindings)))
  attributes = {"uvs": _QUAD[:, :2] * 0.5 + 0.5}
  if smooth:
    attributes["normals"] = np.tile(_N, (4, 1))
  if original is not None:
    attributes["object_normals"] = np.tile(original, (2, 3, 1))
  if undisplaced is not None:
    attributes["undisplaced_normals"] = np.tile(undisplaced, (2, 3, 1))
  if 0 in layers:
    attributes["tangents"] = np.tile(_T0, (4, 1))
  if 1 in layers:
    attributes["tangents1"], attributes["tangent1_idx"] = np.tile(_T1, (6, 1)), np.arange(6).reshape(2, 3)
  if writable is None:
    mesh = b.add_mesh(_QUAD, _TRIS, **attributes)
  else:
    mesh = b.add_dynamic_mesh(writable.asset, writable, materials=[root], capacity=MeshCapacity(4, (2,)))[root]
  flags = InstanceFlags.DEFAULT | InstanceFlags.DOUBLE_SIDED if back else InstanceFlags.DEFAULT
  b.add_instance("mesh", mesh=mesh, material=root, xform=_xform(0.0, 1.0) if xform is None else xform, path="/quad", flags=flags)
  eye = np.array([0.05, -0.2, -4.5 if back else 4.5])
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
  undisplaced: np.ndarray | None = None, use_original_base: bool = False, back: bool = False,
) -> np.ndarray:
  """The reference's world normal (`shader_graph_reference.normal_map`) on the quad's front (`baked`: the
  source object's map to the mesh, A)."""
  m = np.eye(4)
  m[:3] = _xform(0.0, 1.0) if xform is None else xform
  linear = m[:3, :3] @ (np.eye(3) if baked is None else baked)
  normal = np.linalg.inv(m[:3, :3]).T
  ng = ref._unit(normal @ [0.0, 0.0, 1.0])  # noqa: SLF001
  flat = ref._unit(linear.T @ ng)  # noqa: SLF001
  n = ref._unit(normal @ _N) if smooth else ng  # noqa: SLF001
  point = {
    "n": -n if back else n,
    "ng": ng,
    "incoming": np.array([0.0, 0.0, -1.0 if back else 1.0]),
    "object_linear": linear,
    "object_normal": (_N if original is None else original) if smooth else flat,
    "undisplaced_normal": undisplaced if smooth and undisplaced is not None and np.any(undisplaced) else None,
    "tangent0": _T0,
    "tangent1": tangent1,
  }
  opts = np.array([float(uv_set), 0.0, float(use_original_base), 0.0])
  return ref.normal_map(0, np.array(_COLOR), strength, opts, point)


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
@pytest.mark.parametrize(
  ("writable", "mirrored", "back", "original_base"),
  [(False, False, False, False), (False, True, True, True), (True, False, False, True), (True, True, True, False)],
  ids=["static-front", "static-mirrored-back", "writable-front", "writable-mirrored-back"],
)
def test_a_flat_hit_keeps_its_geometric_base_with_explicit_corner_normals(
  device: str, writable: bool, mirrored: bool, back: bool, original_base: bool, record_property,
) -> None:
  """The authored source layer is present and writable but not a flat face's tangent frame base."""
  pose = np.c_[np.diag([-1.0, 0.7, 1.4]), np.zeros(3)] if mirrored else _xform(0.0, 1.0)

  def host(original: np.ndarray | None, *, smooth: bool = False) -> rw.Scene:
    update = None
    if writable:
      update = MeshUpdate(
        0, _QUAD, triangles=_TRIS, tangents1=np.tile(_T1, (2, 3, 1)),
        normals=np.tile(_N, (2, 3, 1)) if smooth else None,
        object_normals=np.tile(original, (2, 3, 1)) if original is not None else None,
        undisplaced_normals=np.tile(_UNDISPLACED_EDIT, (2, 3, 1)) if not smooth else None,
      )
    return _scene(
      uv_set=1, smooth=smooth, xform=pose, writable=update, back=back, original=original,
      undisplaced=_UNDISPLACED_EDIT if not smooth else None, use_original_base=original_base,
    )

  flat = _render(host(None), device)
  gpu = rw.upload(host(_UNDISPLACED), device=device)
  with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=_settings()) as r:
    got = _images(r.render())
    d = -1.0 if back else 1.0
    origins = _QUAD[_TRIS].mean(axis=1) @ pose[:, :3].T + [0.0, 0.0, 2.0 * d]
    hits = r.probe_rays(origins, [[0.0, 0.0, -d]] * len(_TRIS), cull=False)
    assert hits.hit.numpy().tolist() == [True] * len(_TRIS)
    instance = hits.instance_id.numpy()
    assert instance.tolist() == [int(instance[0])] * len(_TRIS)
    meshes, face = gpu.meshes, hits.face_id.numpy()
    mesh = int(gpu.tables["instance.mesh"].numpy()[0, instance[0]])
    assert meshes.normaladr.numpy()[mesh] < 0
    assert sorted(face.tolist()) == [0, 1]
    local = meshes.face.numpy()[meshes.faceadr.numpy()[mesh] + face]
    winding = [0, 2, 1] if mirrored else [0, 1, 2]
    np.testing.assert_array_equal(local, _TRIS[:, winding])
    corners = meshes.corners
    assert corners is not None
    start = int(corners.object_normal_adr.numpy()[mesh])
    tangent = int(corners.tangent_adr.numpy()[mesh, 1])
    assert start >= 0 and tangent >= 0
    rows = 3 * face[:, None] + np.arange(3)
    stored = corners.object_normal.numpy()[start + rows].view(np.uint32)
    np.testing.assert_array_equal(stored, np.tile(_UNDISPLACED, (2, 3, 1)).view(np.uint32))
    np.testing.assert_array_equal(
      corners.tangent.numpy()[tangent + rows].view(np.uint32), np.tile(_T1.astype(np.float32), (2, 3, 1)).view(np.uint32),
    )
    record_property("flat_hit_source_rows", [mesh, face.tolist(), local.tolist(), start, tangent, stored.tolist()])
    if writable:
      replacement = np.tile(_UNDISPLACED_EDIT, (2, 3, 1))
      assert r._writable is not None
      snapshot = r._writable.stats.copy()
      r.update_meshes([MeshUpdate(0, _QUAD, object_normals=replacement)], frame=1)
      np.testing.assert_array_equal(corners.object_normal.numpy()[start + rows].view(np.uint32), replacement.view(np.uint32))
      assert r._writable.stats["upload_bytes"] - snapshot["upload_bytes"] == replacement.nbytes
      assert r._writable.stats["builds"] == snapshot["builds"] and r._writable.stats["refits"] == snapshot["refits"]
      after = _images(r.render())
      for key in ("normal", "depth", "seg"):
        np.testing.assert_array_equal(after[key].view(np.uint8), got[key].view(np.uint8))
  want = _want(1, smooth=False, xform=pose, original=_UNDISPLACED, use_original_base=original_base, back=back)
  error = float(_angles(got, want).max())
  record_property("flat_hit_max_degrees", error)
  assert error <= 0.1
  for key in ("normal", "depth", "seg"):
    np.testing.assert_array_equal(got[key].view(np.uint8), flat[key].view(np.uint8))

  smooth = _render(host(_UNDISPLACED, smooth=True), device)
  smooth_control = _render(host(None, smooth=True), device)
  want = _want(1, xform=pose, original=_UNDISPLACED, back=back)
  assert _angles(smooth, want).max() <= 0.1 and _angles(smooth_control, want).min() > 1.0
  for key in ("depth", "seg"):
    np.testing.assert_array_equal(smooth[key].view(np.uint8), smooth_control[key].view(np.uint8))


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


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
  ("smooth", "back", "mirrored", "present", "requested", "strength"),
  [(True, False, False, True, True, 0.4), (True, True, True, True, True, 1.4),
   (True, False, False, True, False, 0.4), (True, False, False, False, True, 0.4),
   (False, True, False, True, True, 0.4)],
  ids=["smooth", "smooth-back-mirrored", "disabled", "missing", "flat-back"],
)
def test_original_base_uses_world_strength_only_on_smooth_hits_with_the_layer(
  device: str, smooth: bool, back: bool, mirrored: bool, present: bool, requested: bool, strength: float, record_property
) -> None:
  pose = np.c_[np.diag([-1.0 if mirrored else 1.0, 0.7, 1.4]), np.zeros(3)]
  base = _UNDISPLACED if present else None
  host = _scene(uv_set=1, smooth=smooth, xform=pose, strength=strength, undisplaced=base, use_original_base=requested, back=back)
  gpu = rw.upload(host, device=device)
  tables = gpu.meshes.corners
  assert tables is not None
  if not present or not requested:
    assert tables.undisplaced_adr is None and tables.undisplaced is None
  with rw.Renderer(gpu, nworld=1, resolution=(_W, _H), settings=_settings()) as renderer:
    got = _images(renderer.render())
  control = _render(_scene(uv_set=1, smooth=smooth, xform=pose, strength=strength, back=back), device)
  for name in ("depth", "seg"):
    np.testing.assert_array_equal(got[name], control[name])
  want = _want(1, smooth=smooth, xform=pose, strength=strength, undisplaced=base, use_original_base=requested, back=back)
  error = float(_angles(got, want).max())
  assert error < 0.1
  if present and requested and smooth:
    wrong = float(_angles(control, want).min())
    assert wrong > 1.0
    record_property("using_current_normal_min_degrees", wrong)
  else:
    np.testing.assert_array_equal(got["normal"], control["normal"])
  record_property("original_base_max_degrees", error)


@pytest.mark.parametrize("device", _DEVICES)
def test_writable_original_base_changes_shading_without_refitting_the_mesh(device: str, record_property) -> None:
  pose = np.c_[np.diag([-1.0, 0.7, 1.4]), np.zeros(3)]
  strength, singular = 0.4, np.diag([1.0, 1.0, 0.0])
  update = MeshUpdate(
    0, _QUAD, triangles=_TRIS, normals=np.tile(_N, (2, 3, 1)), tangents1=np.tile(_T1, (2, 3, 1)),
    undisplaced_normals=np.tile(_UNDISPLACED, (2, 3, 1)),
  )
  host = _scene(uv_set=1, strength=strength, xform=pose, writable=update, use_original_base=True, back=True)
  gpu = rw.upload(host, device=device)
  per_world = rw.PerWorld(object_to_baked=["/quad"])
  args = dict(nworld=2, resolution=(_W, _H), settings=_settings(), per_world=per_world)
  own = rw.upload(host, device=device)
  with rw.Renderer(gpu, **args) as r, rw.Renderer(own, **args) as control:
    with pytest.raises(ValueError, match="another open Renderer"):
      rw.Renderer(gpu, **args)
    matrices = np.stack([np.eye(3), singular])[:, None]
    for renderer in (r, control):
      renderer.per_world.columns("instance.object_to_baked", "/quad").assign(matrices)
    before = _images(r.render(seed=17), 2)
    initial_control = _images(control.render(seed=17), 2)
    captured = r.capture(seed=17) if wp.get_device(device).is_cuda else None
    version = r.debug.graph_version()
    writer, tables = r._writable, gpu.meshes.corners
    assert writer is not None and tables is not None
    old = writer.stats.copy()
    r.update_meshes([MeshUpdate(0, _QUAD, undisplaced_normals=np.tile(_UNDISPLACED_EDIT, (2, 3, 1)))], frame=1)
    if captured is not None:
      captured.launch()
    got = _images(r.outputs if captured is not None else r.render(seed=17), 2)
    assert r.debug.graph_version() == version and gpu.meshes.corners is tables
    assert writer.stats["builds"] == old["builds"] and writer.stats["refits"] == old["refits"]
    assert writer.stats["upload_bytes"] - old["upload_bytes"] == 2 * 3 * 12
    r.update_meshes([MeshUpdate(0, _QUAD, undisplaced_normals=np.zeros((2, 3, 3), np.float32))], frame=2)
    if captured is not None:
      captured.launch()
    missing = _images(r.outputs if captured is not None else r.render(seed=17), 2)
    kept = _images(control.render(seed=17), 2)
  for name in ("depth", "seg", "normal"):
    np.testing.assert_array_equal(before[name], initial_control[name])
    np.testing.assert_array_equal(before[name], kept[name])
  for name in ("depth", "seg"):
    np.testing.assert_array_equal(got[name], before[name])
    np.testing.assert_array_equal(missing[name], before[name])
  errors = []
  for w, baked in enumerate((np.eye(3), singular)):
    for image, base in ((before, _UNDISPLACED), (got, _UNDISPLACED_EDIT), (missing, None)):
      want = _want(1, xform=pose, strength=strength, baked=baked, undisplaced=base, use_original_base=True, back=True)
      errors.append(float(_angles({k: v[w] for k, v in image.items()}, want).max()))
  assert max(errors) < 0.1
  # A rank-two source map still has an area normal, but collapses both original bases to the same
  # cofactor direction. The other world distinguishes the base edit.
  np.testing.assert_array_equal(got["normal"][1], before["normal"][1])
  assert _angles({k: v[0] for k, v in before.items()}, _want(
    1, xform=pose, strength=strength, undisplaced=_UNDISPLACED_EDIT, use_original_base=True, back=True
  )).min() > 1.0
  record_property("writable_original_base_max_degrees", errors)


def test_an_undeclared_object_to_baked_request_says_what_to_declare() -> None:
  scene = _scene(uv_set=0)
  with rw.Renderer(rw.upload(scene, device="cpu"), nworld=1, resolution=(_W, _H), settings=_settings()) as r:
    with pytest.raises(ValueError, match="object_to_baked"):
      r.per_world.columns("instance.object_to_baked", "/quad")
