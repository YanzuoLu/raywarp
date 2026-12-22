"""Original corner-normal storage, preprocessing and the versioned scene boundary."""

from __future__ import annotations

import dataclasses
import struct
from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.renderer import _check_scene_inputs
from raywarp.core.pipeline.upload import mesh_lod
from raywarp.core.pipeline.upload import meshes as upload_meshes
from raywarp.core.pipeline.upload.options import MeshLod
from raywarp.scene.build.chunk import chunk_mesh
from raywarp.scene.build.displacement import displaced_mesh
from raywarp.scene.model import geometry, rayw
from raywarp.scene.model.mesh_update import MeshUpdate
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op
from raywarp.scene.model.unsupported import UnsupportedInputError
from raywarp.session.cache import assemble_meshes, extract_mesh_blob, mesh_digests

_POINTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
_TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
_OBJ = np.arange(18, dtype=np.float32).reshape(2, 3, 3) * np.float32(0.125)
_OBJ[0, 0, 0] = -0.0
_UNDISPLACED = _OBJ[..., ::-1].copy() + np.float32(0.25)
_FIELDS = ("object_normals", "undisplaced_normals")
_BOTH = dict(zip(_FIELDS, (_OBJ, _UNDISPLACED), strict=True))


def _bits(got: np.ndarray, want: np.ndarray) -> None:
  np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("fields", [(), *_FIELDS, _FIELDS])
def test_storage_keeps_split_corners_in_both_material_parts(fields) -> None:
  fields = (fields,) if isinstance(fields, str) else fields
  attrs = {key: _BOTH[key] for key in fields}
  b = rw.SceneBuilder()
  m0, m1, empty = b.add_mesh_parts(_POINTS, _TRIS, tri_part=[1, 0], nparts=3, **attrs)
  assert empty < 0
  table = b.build().meshes
  for m, idx in ((m0, 1), (m1, 0)):
    got = table.get(m).original_corners()
    assert set(got) == set(fields)
    for name in fields:
      _bits(got[name], _BOTH[name][idx:idx+1])
      np.testing.assert_array_equal(getattr(table.get(m), name[:-1] + "_idx"), [[3 * idx, 3 * idx + 1, 3 * idx + 2]])
  if fields:
    b.add_mesh(_POINTS, _TRIS, **attrs)
    assert b.add_mesh(_POINTS, _TRIS, **attrs) == 2
    changed = {name: v.copy() for name, v in attrs.items()}
    changed[fields[0]][0, 0, 1] += 0.5
    assert b.add_mesh(_POINTS, _TRIS, **changed) == 3


@pytest.mark.parametrize("name", _FIELDS)
def test_original_normal_input_checks_shape_and_finiteness(name: str) -> None:
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match="per-corner shape"):
    b.add_mesh(_POINTS, _TRIS, **{name: _OBJ.reshape(-1, 3)})
  bad = _OBJ.copy()
  bad[0, 1, 0] = np.inf
  with pytest.raises(ValueError, match="NaN / inf"):
    b.add_mesh(_POINTS, _TRIS, **{name: bad})


def _mesh(**attrs) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material())
  m = b.add_mesh(_POINTS, _TRIS, **attrs)
  b.add_instance("mesh", mesh=m, material=mat, path="/surface")
  return b.build()


@pytest.mark.parametrize("compression", [False, "zlib"])
def test_scene_file_and_mesh_blobs_keep_original_corners(compression, tmp_path: Path) -> None:
  scene = _mesh(**_BOTH)
  name = tmp_path / "scene.rayw"
  scene.save(name, compress=compression)
  assert struct.unpack_from("<I", name.read_bytes(), len(rayw.MAGIC)) == (4,)
  assert rayw.read_header(name)["version"] == 4
  loaded = rw.Scene.load(name)
  assert mesh_digests(loaded) == mesh_digests(scene)
  blob = extract_mesh_blob(loaded, 0)
  table = assemble_meshes([b"row"], {b"row": blob})
  for field, want in _BOTH.items():
    _bits(loaded.meshes.get(0).original_corners()[field], want)
    _bits(table.get(0).original_corners()[field], want)
  broken = loaded.arrays()
  for field, value in (("object_normals", None), ("undisplaced_normal_num", [-1]), ("object_normal_idx", [[7, 1, 2], [3, 4, 5]])):
    key = f"meshes.{field}"
    bad = dict(broken)
    if value is None:
      del bad[key]
    else:
      bad[key] = np.asarray(value, np.int32)
    named = tmp_path / f"bad-{field}.rayw"
    rayw.save(named, bad, lambda: {})
    with pytest.raises(ValueError, match=r"object_normal|undisplaced_normal"):
      rw.Scene.load(named)


@pytest.mark.parametrize(("binary", "json"), [(1, 1), (2, 2), (3, 3), (3, 4), (4, 3)])
def test_old_or_mismatched_heads_need_a_rebuild(binary: int, json: int, tmp_path: Path) -> None:
  scene = _mesh(**_BOTH)
  path = tmp_path / "scene.rayw"
  scene.save(path)
  data = path.read_bytes().replace(b'"version":4', f'"version":{json}'.encode())
  data = data[:len(rayw.MAGIC)] + struct.pack("<I", binary) + data[len(rayw.MAGIC)+4:]
  path.write_bytes(data)
  with pytest.raises(ValueError, match="convert its source again"):
    rw.Scene.load(path)
  with pytest.raises(ValueError, match="convert its source again"):
    rayw.read_header(path)
  key = rayw.CacheKey(adapter="test", source="source", options={}, code="c")
  assert not rayw.fresh(path, key) and rw.Scene.load_fresh(path, key) is None


def test_chunk_morton_lod_and_displacement_carry_the_original_corners() -> None:
  scene = _mesh(**_BOTH)
  chunks = chunk_mesh(_POINTS, _TRIS, _BOTH, max_tris=1)
  order = [0 if np.any((chunk.points == _POINTS[1]).all(axis=1)) else 1 for chunk in chunks]
  assert sorted(order) == [0, 1]
  for chunk, i in zip(chunks, order, strict=True):
    for key, want in _BOTH.items():
      _bits(chunk.attributes[key], want[i:i+1])
  morton, _ = geometry.morton_reorder_table(scene.meshes, min_tris=1)
  lod = mesh_lod.apply_mesh_lod(scene, MeshLod(ratio=1.0, reorder=True), LoadReport())
  for table in (morton, lod.meshes):
    v = table.get(0)
    for j, tri in enumerate(v.points[v.tris]):
      i = next(i for i, t in enumerate(_POINTS[_TRIS]) if np.array_equal(t, tri))
      for key, want in _BOTH.items():
        _bits(v.original_corners()[key][j], want[i])
  moved, tris, attrs = displaced_mesh(scene.meshes.get(0), 0.1, None, wrap=(0, 0), level=1, report=LoadReport())
  assert len(tris) == 8 and np.all(moved[:, 2] > 0)
  weights = np.array([[[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]],
                      [[0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5]],
                      [[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1]],
                      [[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]], np.float32)
  for key, want in _BOTH.items():
    expected = np.einsum("vij,tjk->vtik", weights, want)
    np.testing.assert_array_equal(attrs[key], expected.reshape(-1, 3, 3))


def test_lod_decimation_preserves_the_original_layers_without_normalizing_them() -> None:
  pytest.importorskip("fast_simplification")
  size = 8
  x, y = np.meshgrid(np.linspace(0, 1, size), np.linspace(0, 1, size))
  points = np.stack((x.ravel(), y.ravel(), np.zeros(size * size)), axis=1)
  lo = np.arange(size * size, dtype=np.int32).reshape(size, size)[:-1, :-1].reshape(-1)
  tris = np.concatenate((np.stack((lo, lo + 1, lo + size), axis=1), np.stack((lo + 1, lo + size + 1, lo + size), axis=1)))
  want = (np.array([0.125, 0.5, 0.25], np.float32), np.array([0.75, -0.125, 0.5], np.float32))
  b = rw.SceneBuilder()
  b.add_mesh(points, tris, **{name: np.tile(normal, (len(tris), 3, 1)) for name, normal in zip(_FIELDS, want, strict=True)})
  simplified = mesh_lod.apply_mesh_lod(b.build(), MeshLod(ratio=0.65, min_triangles=4), LoadReport())
  view = simplified.meshes.get(0)
  assert 0 < len(view.tris) < len(tris)
  for name, normal in zip(_FIELDS, want, strict=True):
    _bits(view.original_corners()[name], np.tile(normal, (len(view.tris), 3, 1)))


def test_merge_and_place_preserve_original_layers_and_keep_plain_merging() -> None:
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material())
  plain = b.add_mesh(_POINTS, _TRIS)
  for j in range(2):
    b.add_instance("mesh", mesh=plain, material=mat, path="/plain", segment=7, label="part", xform=np.c_[np.eye(3), [2 * j, 0, 0]])
  for name, values in _BOTH.items():
    mesh = b.add_mesh(_POINTS, _TRIS, **{name: values})
    for j in range(2):
      b.add_instance("mesh", mesh=mesh, material=mat, path=f"/{name}", segment=7, label="part", xform=np.c_[np.diag([-1, 1, 1]), [2 * j, 0, 0]])
  update = MeshUpdate(0, _POINTS.copy(), triangles=_TRIS)
  writable = b.add_dynamic_mesh(0, update, materials=[mat])[mat]
  b.add_instance("mesh", mesh=writable, material=mat, path="/dynamic")
  gpu = rw.upload(b.build(), device="cpu", options=rw.SceneOptions(merge_static_meshes=True))
  assert gpu.ninstance == 6 and gpu.report.counts["gpu.instances_merged"] == 1
  assert gpu.meshes.corners is None
  # Inspect host copies after both preprocessing passes; intact attributes are immaterial to
  # merging qualification even when the material has no graph or tangent readers.
  host = b.build()
  merged = upload_meshes.merge_static_meshes(host, report=LoadReport(), keep=frozenset({int(writable)}))
  from raywarp.core.pipeline.upload import writable as upload_writable

  stretched, _, _ = upload_meshes.bake_stretches_with_transforms(merged, scaled=True, report=LoadReport(), paths=gpu.instance_names)
  placed = upload_writable.place(stretched, upload_writable.declared(stretched))
  for i, path in enumerate(gpu.instance_names):
    if path[1:] in _BOTH:
      got = placed.meshes.get(int(placed.instances.mesh[i])).original_corners()[path[1:]]
      _bits(got, _BOTH[path[1:]][:, [0, 2, 1]])


def test_declared_dynamic_layers_cannot_be_missing_from_the_source_spans(tmp_path: Path) -> None:
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material())
  update = MeshUpdate(0, np.empty((0, 3), np.float32), triangles=np.empty((0, 3), np.int32))
  slot = b.add_dynamic_mesh(0, update, materials=[mat])[mat]
  b.add_instance("mesh", mesh=slot, material=mat)
  scene = b.build()
  path = tmp_path / "dynamic.rayw"
  scene.save(path)
  assert rw.Scene.load(path).meta["dynamic_meshes"] == scene.meta["dynamic_meshes"]
  data = scene.meta["dynamic_meshes"][0]
  for field in (*_FIELDS, "tangents1"):
    bad = dataclasses.replace(scene, meta={"dynamic_meshes": [{**data, "attributes": [field]}]})
    bad.save(path)
    with pytest.raises(ValueError, match=rf"{field}.*expected 1 from its declaration"):
      rw.Scene.load(path)
    with pytest.raises(ValueError, match=rf"{field}.*expected 1 from its declaration"):
      rw.upload(bad, device="cpu")


@pytest.mark.parametrize(
  ("original", "requested", "has_tangent", "smooth"),
  [(False, True, True, True), (True, False, True, True), (True, True, False, True),
   (True, True, True, True), (True, True, True, False)],
)
def test_active_original_base_is_refused_until_the_node_consumes_it(
  original: bool, requested: bool, has_tangent: bool, smooth: bool
) -> None:
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="plain"))
  mat = b.add_material(rw.Material(name="normal_map"))
  g = GraphBuilder()
  value = g.node(Op.NORMAL_MAP, [g.const((0.6, 0.4, 1.0)), g.const(0.5)], sub=0, params=[(0.0, 0.0, float(requested), 0.0)])
  b.set_material_graph(mat, g.build(g.leaf(base, {Binding.NORMAL: value})))
  attrs = {}
  if original:
    attrs["undisplaced_normals"] = _UNDISPLACED
  attrs["object_normals"] = _OBJ
  if smooth:
    attrs["normals"] = np.tile([0.0, 0.0, 1.0], (4, 1)).astype(np.float32)
  if has_tangent:
    attrs["tangents"] = np.tile([1, 0, 0, 1], (4, 1)).astype(np.float32)
  mesh = b.add_mesh(_POINTS, _TRIS, **attrs)
  b.add_instance("mesh", mesh=mesh, material=mat, path="/panel")
  gpu = rw.upload(b.build(), device="cpu")
  if has_tangent:
    assert gpu.meshes.corners is not None
    _bits(gpu.meshes.corners.object_normal.numpy().reshape(2, 3, 3), _OBJ)
  if original and requested and has_tangent and smooth:
    with pytest.raises(UnsupportedInputError, match="undisplaced_normals") as got:
      rw.Renderer(gpu, nworld=1, resolution=(4, 4))
    assert (got.value.instance, got.value.material) == ("/panel", "normal_map")
  else:
    _check_scene_inputs(gpu, None)
