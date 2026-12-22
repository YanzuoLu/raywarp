"""The corner tangent layers of meshes (`MeshAttributes.tangents` / `tangents1`): their host tables,
the scene and upload steps that move triangles or corners, and the corner frames the upload
expands for a node graph's tangent space (`gpu_scene.CornerFrames`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.upload import mesh_lod
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.pipeline.upload.options import MeshLod
from raywarp.scene.build import displacement
from raywarp.scene.build.chunk import chunk_mesh
from raywarp.scene.build.mesh_pool import finite_attributes
from raywarp.scene.model import geometry
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.tables import Meshes
from raywarp.session import cache


def _grid(n: int, seed: int = 0) -> dict[str, np.ndarray]:
  """A bumpy n x n quad grid: points, triangles, per-vertex normals and UVs, a per-vertex tangent
  layer of set 0 and a corner-indexed one of set 1 (each corner its own row, both signs)."""
  rng = np.random.default_rng(seed)
  x, y = np.meshgrid(np.linspace(-1.0, 1.0, n + 1), np.linspace(-1.0, 1.0, n + 1))
  points = np.stack([x.ravel(), y.ravel(), 0.1 * rng.standard_normal(x.size)], axis=1).astype(np.float32)
  q = (np.arange(n)[:, None] * (n + 1) + np.arange(n)[None, :]).ravel()
  tris = np.concatenate([np.stack([q, q + 1, q + n + 2], 1), np.stack([q, q + n + 2, q + n + 1], 1)]).astype(np.int32)
  normals = rng.normal(size=(len(points), 3)).astype(np.float32) * 0.1 + np.float32([0.0, 0.0, 1.0])
  tangents = np.c_[rng.normal(size=(len(points), 3)), rng.choice([-1.0, 1.0], len(points))].astype(np.float32)
  tangents1 = np.c_[rng.normal(size=(tris.size, 3)), rng.choice([-1.0, 1.0], tris.size)].astype(np.float32)
  tangents1[::7] = 0.0  # corners without a tangent
  return {
    "points": points,
    "tris": tris,
    "normals": normals,
    "uvs": points[:, :2] * 0.5 + 0.5,
    "uvs1": points[:, 1::-1].copy(),
    "tangents": tangents,
    "tangents1": tangents1,
    "tangent1_idx": np.arange(tris.size, dtype=np.int32).reshape(-1, 3),
  }


def _add(b: rw.SceneBuilder, g: dict[str, np.ndarray], *layers: str) -> int:
  """`g` added to `b` with the tangent layers `layers` ("tangents", "tangents1")."""
  extra = {}
  if "tangents" in layers:
    extra["tangents"] = g["tangents"]
  if "tangents1" in layers:
    extra["tangents1"], extra["tangent1_idx"] = g["tangents1"], g["tangent1_idx"]
  return b.add_mesh(g["points"], g["tris"], normals=g["normals"], uvs=g["uvs"], uvs1=g["uvs1"], **extra)


def _corners(meshes: Meshes, m: int, k: int) -> np.ndarray:
  """(T, 3, 4) mesh m's corner tangents of set k as its view reads them ((0, 3, 4): none)."""
  v = meshes.get(m)
  values, index = (v.tangents, v.tangent_idx) if k == 0 else (v.tangents1, v.tangent1_idx)
  return values[index] if len(values) else np.zeros((0, 3, 4), np.float32)


def _by_triangle(points: np.ndarray, tris: np.ndarray, corners: np.ndarray) -> dict[bytes, bytes]:
  """Each triangle's corner values keyed by its corner points (both rotated so the smallest point
  comes first: an order-independent match of triangles and corners)."""
  out = {}
  for t, c in zip(tris, corners, strict=True):
    p = points[t]
    first = min(range(3), key=lambda i: p[i].tobytes())
    order = [(first + i) % 3 for i in range(3)]
    out[p[order].tobytes()] = np.ascontiguousarray(c[order]).tobytes()
  return out


def test_add_mesh_stores_the_tangent_layers() -> None:
  g = _grid(3)
  b = rw.SceneBuilder()
  plain = b.add_mesh(g["points"], g["tris"])
  both = _add(b, g, "tangents", "tangents1")
  only1 = _add(b, g, "tangents1")
  m = b.build().meshes
  np.testing.assert_array_equal(_corners(m, both, 0), g["tangents"][g["tris"]])
  np.testing.assert_array_equal(_corners(m, both, 1), g["tangents1"].reshape(-1, 3, 4))
  np.testing.assert_array_equal(_corners(m, only1, 1), g["tangents1"].reshape(-1, 3, 4))
  assert int(m.tangent_num[plain]) == int(m.tangent1_num[plain]) == int(m.tangent_num[only1]) == 0
  # The second set follows the first in the shared pool; the rows of meshes without a layer are -1.
  assert int(m.tangent1_adr[both]) == int(m.tangent_adr[both]) + len(g["tangents"])
  assert (m.get(plain).tangent_idx == -1).all() and (m.get(only1).tangent_idx == -1).all()


@pytest.mark.parametrize(
  ("attributes", "message"),
  [
    ({"tangent_idx": np.zeros((1, 3), np.int32)}, "tangent_idx without tangents"),
    ({"tangents": [[1.0, 0.0, 0.0, 0.5]] * 3}, "bitangent signs"),
    ({"tangents": [[1.0, 0.0, 0.0, np.nan]] * 3}, "NaN"),
    ({"tangents": [[1.0, 0.0, 0.0, 1.0]] * 2}, "per vertex"),
    ({"tangents1": [[1.0, 0.0, 0.0, 1.0]], "tangent1_idx": [[0, 0, 1]]}, "out of range"),
  ],
)
def test_add_mesh_rejects_broken_tangent_layers(attributes: dict, message: str) -> None:
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match=message):
    b.add_mesh(np.eye(3, dtype=np.float32), [[0, 1, 2]], **attributes)


def test_zero_rows_mark_corners_without_a_tangent_and_broken_layers_can_be_dropped() -> None:
  b = rw.SceneBuilder()
  m = b.add_mesh(np.eye(3, dtype=np.float32), [[0, 1, 2]], tangents=[[0.0, 0.0, 0.0, 0.0], [1, 0, 0, 1], [0, 1, 0, -1]])
  assert int(b.build().meshes.tangent_num[m]) == 3
  report = LoadReport()
  kept = finite_attributes({"tangents": [[np.inf, 0.0, 0.0, 1.0]] * 3, "tangent_idx": [[0, 1, 2]]}, report, "mesh")
  assert kept["tangents"] is None and kept["tangent_idx"] is None
  assert report.dropped


def test_meshes_differing_only_in_tangents_are_not_shared() -> None:
  g = _grid(2)
  b = rw.SceneBuilder()
  a = _add(b, g, "tangents")
  assert _add(b, g, "tangents") == a
  flipped = dict(g, tangents=g["tangents"] * np.float32([1.0, 1.0, 1.0, -1.0]))
  assert _add(b, flipped, "tangents") != a
  assert _add(b, g) != a


def test_tangent_layers_survive_rayw_and_the_session_cache(tmp_path) -> None:  # noqa: ANN001
  g = _grid(3)
  b = rw.SceneBuilder()
  b.add_mesh(g["points"], g["tris"])
  _add(b, g, "tangents1")
  _add(b, g, "tangents", "tangents1")
  scene = b.build()
  path = tmp_path / "t.rayw"
  scene.save(path)
  loaded = rw.Scene.load(path)
  for name in ("tangent_adr", "tangent_num", "tangent1_adr", "tangent1_num", "tangents", "tangent_idx", "tangent1_idx"):
    np.testing.assert_array_equal(getattr(loaded.meshes, name), getattr(scene.meshes, name), err_msg=name)
  blobs = {cache.mesh_digests(scene)[i]: cache.extract_mesh_blob(scene, i) for i in range(len(scene.meshes))}
  again = cache.assemble_meshes(list(blobs), blobs)
  for i in range(len(scene.meshes)):
    for k in (0, 1):
      np.testing.assert_array_equal(_corners(again, i, k), _corners(scene.meshes, i, k))


def test_chunks_lods_and_morton_order_keep_each_corner_tangent() -> None:
  g = _grid(12, seed=3)
  attributes = {k: g[k] for k in ("normals", "uvs", "tangents", "tangents1", "tangent1_idx")}
  want0 = _by_triangle(g["points"], g["tris"], g["tangents"][g["tris"]])
  want1 = _by_triangle(g["points"], g["tris"], g["tangents1"].reshape(-1, 3, 4))
  chunks = chunk_mesh(g["points"], g["tris"], attributes, max_tris=50)
  got0, got1 = {}, {}
  for c in chunks:
    a = c.attributes
    got0 |= _by_triangle(c.points, c.tris, a["tangents"][a["tangent_idx"]])
    got1 |= _by_triangle(c.points, c.tris, a["tangents1"][a["tangent1_idx"]])
  assert got0 == want0 and got1 == want1

  b = rw.SceneBuilder()
  m = _add(b, g, "tangents", "tangents1")
  scene = b.build()
  reordered, count = geometry.morton_reorder_table(scene.meshes, min_tris=1)
  assert count == 1
  v = reordered.get(m)
  assert _by_triangle(v.points, v.tris, _corners(reordered, m, 0)) == want0
  assert _by_triangle(v.points, v.tris, _corners(reordered, m, 1)) == want1

  lod = mesh_lod.apply_mesh_lod(scene, MeshLod(ratio=1.0, reorder=True), LoadReport()).scene.meshes
  v = lod.get(m)
  assert _by_triangle(v.points, v.tris, _corners(lod, m, 0)) == want0
  assert _by_triangle(v.points, v.tris, _corners(lod, m, 1)) == want1


def test_displacement_interpolates_the_undisplaced_tangents() -> None:
  g = _grid(2)
  b = rw.SceneBuilder()
  m = _add(b, g, "tangents", "tangents1")
  view = b.build().meshes.get(m)
  _points, tris, attributes = displacement.displaced_mesh(view, 0.05, None, wrap=(0, 0), level=1, report=LoadReport())
  for name, index, src in (
    ("tangents", "tangent_idx", view.tangents[view.tangent_idx]),
    ("tangents1", "tangent1_idx", view.tangents1[view.tangent1_idx]),
  ):
    out = attributes[name][attributes[index]]  # (T, 3, 4): each parent triangle's four children follow in blocks of T
    n = len(src)
    np.testing.assert_array_equal(out[:n, 0], src[:, 0])
    np.testing.assert_array_equal(out[n : 2 * n, 1], src[:, 1])
    np.testing.assert_allclose(out[3 * n :, 0], (src[:, 0] + src[:, 1]) * 0.5)
  assert len(tris) == 4 * len(view.tris)


def test_static_merging_copies_the_tangents_of_the_meshes_it_keeps() -> None:
  g = _grid(2)
  b = rw.SceneBuilder()
  plain = _add(b, g)
  layered = _add(b, g, "tangents", "tangents1")
  mat = b.add_material(rw.Material())
  other = b.add_material(rw.Material(base_color=(0.2, 0.4, 0.6)))
  for x in (0.0, 3.0):
    b.add_instance("mesh", mesh=plain, material=mat, xform=np.c_[np.eye(3, dtype=np.float32), [x, 0.0, 0.0]], segment=7)
  b.add_instance("mesh", mesh=layered, material=other, xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 3.0, 0.0]])
  scene = b.build()
  report = LoadReport()
  merged = mesh_upload.merge_static_meshes(scene, report=report)
  assert report.counts["gpu.meshes_merged"] == 1
  hm = merged.meshes
  kept = [m for m in merged.instances.mesh.tolist() if int(hm.tangent_num[m]) > 0]
  assert len(kept) == 1
  for k in (0, 1):
    np.testing.assert_array_equal(_corners(hm, kept[0], k), _corners(scene.meshes, layered, k))
  chunk = next(m for m in merged.instances.mesh.tolist() if m != kept[0])
  assert int(hm.tangent_num[chunk]) == int(hm.tangent1_num[chunk]) == 0
  assert (hm.get(chunk).tangent_idx == -1).all() and (hm.get(chunk).tangent1_idx == -1).all()


def _merge_fixture() -> rw.Scene:
  """Two plain instances and tangent instances (set 0, set 1, both; mirrored, stretched) of one
  material, label and segment: only the plain ones may merge."""
  g = _grid(2)
  b = rw.SceneBuilder()
  plain = _add(b, g)
  layers = {k: _add(b, g, *names) for k, names in enumerate((("tangents",), ("tangents1",), ("tangents", "tangents1")))}
  mat = b.add_material(rw.Material())
  for x in (0.0, 3.0):
    b.add_instance("mesh", mesh=plain, material=mat, xform=np.c_[np.eye(3, dtype=np.float32), [x, 0.0, 0.0]], label="a", segment=7)
  for k, (scale, mesh) in enumerate(zip(([1.0, 1.0, 1.0], [-1.0, 1.0, 1.0], [0.5, 2.0, 1.0]), layers.values(), strict=True)):
    xform = np.c_[np.diag(scale).astype(np.float32), [0.0, 3.0 * (k + 1), 0.0]]
    b.add_instance("mesh", mesh=mesh, material=mat, xform=xform, label="a", segment=7)
  return b.build()


def test_static_merging_leaves_meshes_with_tangent_layers_alone() -> None:
  scene = _merge_fixture()
  report = LoadReport()
  merged = mesh_upload.merge_static_meshes(scene, report=report)
  assert report.counts["gpu.meshes_merged"] == 1 and report.counts["gpu.instances_merged"] == 1
  assert len(merged.instances) == len(scene.instances) - 1
  # The tangent instances keep their own mesh, transform and corner tangents, in their order.
  hm = merged.meshes
  kept = [i for i, m in enumerate(merged.instances.mesh.tolist()) if int(hm.tangent_num[m]) + int(hm.tangent1_num[m]) > 0]
  assert len(kept) == 3
  for i, j in zip(kept, range(2, 5), strict=True):
    mi, mj = int(merged.instances.mesh[i]), int(scene.instances.mesh[j])
    np.testing.assert_array_equal(merged.instances.xform[i], scene.instances.xform[j])
    for k in (0, 1):
      np.testing.assert_array_equal(_corners(merged.meshes, mi, k), _corners(scene.meshes, mj, k))
  chunk = int(merged.instances.mesh[[i for i in range(len(merged.instances)) if i not in kept][0]])
  assert int(merged.meshes.tangent_num[chunk]) == int(merged.meshes.tangent1_num[chunk]) == 0
  assert (merged.meshes.get(chunk).tangent_idx == -1).all()


def test_stretch_copies_share_the_tangents_and_read_their_source_normals() -> None:
  g = _grid(2)
  b = rw.SceneBuilder()
  m = _add(b, g, "tangents", "tangents1")
  mat = b.add_material(rw.Material())
  b.add_instance("mesh", mesh=m, material=mat, xform=np.c_[np.diag([-0.5, 1.0, 2.0]).astype(np.float32), [0.0, 0.0, 0.0]])
  b.add_instance("mesh", mesh=m, material=mat, xform=np.c_[np.eye(3, dtype=np.float32), [3.0, 0.0, 0.0]])
  scene = b.build()
  baked, _xf, stretches = mesh_upload.bake_stretches_with_transforms(scene, scaled=True, report=LoadReport(), paths=["a", "b"])
  source = stretches.source
  copy = int(baked.instances.mesh[0])
  assert copy == len(scene.meshes) and source.tolist() == [*range(len(scene.meshes)), m]
  s = np.cbrt(1.0)  # |det diag(-0.5, 1, 2)| = 1: the pose keeps no uniform scale
  np.testing.assert_allclose(stretches.stretch, [np.diag([-0.5, 1.0, 2.0]) / s, np.eye(3)], atol=1e-6)
  for k in (0, 1):  # the mirror reverses the copy's triangles: corners 1 and 2 swap
    np.testing.assert_array_equal(_corners(baked.meshes, copy, k), _corners(scene.meshes, m, k)[:, [0, 2, 1]])
  assert int(baked.meshes.tangent_adr[copy]) == int(scene.meshes.tangent_adr[m])

  used = np.array([m, copy], np.int64)
  frames = mesh_upload.corner_frames(baked.meshes, used, sets=frozenset({0, 1}), normal_source=source, uploaded=[], device="cpu")
  assert frames is not None
  nt = len(g["tris"])
  np.testing.assert_array_equal(frames.tangent_adr.numpy(), [[0, 2 * 3 * nt], [3 * nt, 3 * 3 * nt]])
  np.testing.assert_array_equal(frames.object_normal_adr.numpy(), [0, 3 * nt])
  corner_normals = frames.object_normal.numpy().reshape(2, nt, 3, 3)
  authored = g["normals"][g["tris"]]
  np.testing.assert_array_equal(corner_normals[0], authored)
  np.testing.assert_array_equal(corner_normals[1], authored[:, [0, 2, 1]])  # unstretched, mirrored order
  tangent = frames.tangent.numpy().reshape(4, nt, 3, 4)
  np.testing.assert_array_equal(tangent[0], _corners(scene.meshes, m, 0))
  np.testing.assert_array_equal(tangent[3], _corners(scene.meshes, m, 1)[:, [0, 2, 1]])


def test_instances_sharing_a_rounded_copy_read_the_stretch_it_was_written_with() -> None:
  g = _grid(2)
  b = rw.SceneBuilder()
  m = _add(b, g, "tangents")
  mat = b.add_material(rw.Material())
  first, second = np.diag([1.5, 1.0, 0.5]), np.diag([1.5 + 2e-7, 1.0, 0.5 - 1e-7])  # one key once rounded
  for k, linear in enumerate((first, second)):
    b.add_instance("mesh", mesh=m, material=mat, xform=np.c_[linear.astype(np.float32), [3.0 * k, 0.0, 0.0]])
  scene = b.build()
  baked, xf, stretches = mesh_upload.bake_stretches_with_transforms(scene, scaled=True, report=LoadReport(), paths=["a", "b"])
  assert int(baked.instances.mesh[0]) == int(baked.instances.mesh[1]) == len(scene.meshes)  # one copy
  copy = baked.meshes.get(len(scene.meshes))
  np.testing.assert_array_equal(stretches.stretch[0], stretches.stretch[1])
  # The copy's points are its source's through that stretch (the uniform scale stays in the pose).
  source = scene.meshes.get(m)
  np.testing.assert_allclose(copy.points, source.points @ stretches.stretch[0].T, rtol=1e-6, atol=1e-6)
  s = np.cbrt(abs(np.linalg.det(first)))
  np.testing.assert_allclose(xf.stretch[0], s * np.eye(3), rtol=1e-6)


@pytest.mark.parametrize("sets", [frozenset(), frozenset({0}), frozenset({1})])
def test_corner_frames_hold_only_the_sets_read(sets: frozenset[int]) -> None:
  g = _grid(2)
  b = rw.SceneBuilder()
  flat = b.add_mesh(g["points"], g["tris"])
  m = _add(b, g, "tangents", "tangents1")
  hm = b.build().meshes
  used = np.array([flat, m], np.int64)
  frames = mesh_upload.corner_frames(hm, used, sets=sets, normal_source=np.arange(len(hm)), uploaded=[], device="cpu")
  if not sets:
    assert frames is None
    return
  assert frames is not None
  (k,) = sets
  adr = frames.tangent_adr.numpy()
  assert adr[0].tolist() == [-1, -1] and adr[1, k] == 0 and adr[1, 1 - k] == -1
  np.testing.assert_array_equal(frames.tangent.numpy().reshape(-1, 3, 4), _corners(hm, m, k))
  assert frames.object_normal_adr.numpy().tolist() == [-1, 0]  # a flat mesh reads its face's normal


def test_core_meshes_expand_the_frames_a_graph_reads() -> None:
  scene = _merge_fixture()
  used = np.arange(len(scene.meshes), dtype=np.int64)
  meshes, _uploaded = mesh_upload.core_meshes(scene, used, second_set=True, report=LoadReport(), device=wp.get_device("cpu"))
  assert meshes.corners is None  # no graph reads a tangent space
  meshes, uploaded = mesh_upload.core_meshes(
    scene, used, second_set=True, report=LoadReport(), device=wp.get_device("cpu"), tangent_sets=frozenset({0, 1})
  )
  assert meshes.corners is not None
  assert any(device is meshes.corners.tangent for _host, device, _digest in uploaded)
