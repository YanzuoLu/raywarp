"""Generated source ownership, exact remapping and the device interpolation step."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.dynamic_meshes import _PoolSizing
from raywarp.core.pipeline.gpu_scene.writable import Geometry
from raywarp.core.pipeline.renderer import _check_scene_inputs
from raywarp.core.pipeline.upload.mesh_lod import _transfer_generated, apply_mesh_lod
from raywarp.core.shade.materials.graph import generated_step
from raywarp.scene.build.displacement import displaced_mesh
from raywarp.scene.build.mesh_pool import MeshPool
from raywarp.scene.model.geometry import morton_reorder_table
from raywarp.scene.model.mesh_update import MeshCapacity, MeshPeak, MeshUpdate
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op
from raywarp.scene.model.types import Wrap
from raywarp.scene.model.unsupported import UnsupportedInputError
from raywarp.session.cache import assemble_meshes, extract_mesh_blob, mesh_digests

_POINTS = np.array([[0, 0, 0], [2, 0, 0], [0, 4, 0]], dtype=np.float32)
_FACES = np.array([[0, 1, 2]], dtype=np.int32)
_GEN = np.array([[0, 0, 0.5], [1, 0, 0.5], [0, 1, 0.5]], dtype=np.float32)
_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


def _graph(base: int):
  g = GraphBuilder()
  return g.build(g.leaf(base, {Binding.EMISSION: g.node(Op.GENERATED, [])}))


def test_static_authorship_shares_sub_slots_without_aliasing_other_sources(tmp_path: Path) -> None:
  b = rw.SceneBuilder()
  parts = b.add_mesh_parts(_POINTS, np.repeat(_FACES, 2, axis=0), tri_part=[0, 1], nparts=2, generated=_GEN.astype(">f8"))
  same = b.add_mesh_parts(_POINTS, np.repeat(_FACES, 2, axis=0), tri_part=[0, 1], nparts=2, generated=_GEN)
  changed = b.add_mesh(_POINTS, _FACES, generated=-_GEN)
  ordinary = b.add_mesh(_POINTS, _FACES)
  assert same == parts and changed not in parts and ordinary != changed
  path = tmp_path / "source.rayw"
  host = b.build()
  host.save(path, compress=True)
  reloaded = rw.Scene.load(path)
  table = reloaded.meshes
  np.testing.assert_array_equal(table.generated_adr[parts], [0, 0])
  assert len(table.generated) == 6 and table.generated.dtype.str == "<f4"
  np.testing.assert_array_equal(table.get(int(changed)).generated, -_GEN)
  assert table.get(int(ordinary)).generated is None
  digest = mesh_digests(reloaded)
  reconstructed = assemble_meshes(list(digest), {d: extract_mesh_blob(reloaded, i) for i, d in enumerate(digest)})
  for i in (*parts, changed):
    np.testing.assert_array_equal(reconstructed.get(int(i)).generated.view("<u4"), table.get(int(i)).generated.view("<u4"))


@pytest.mark.parametrize("values", [np.zeros((3, 2)), np.zeros((2, 3)), np.full((3, 3), np.inf)])
def test_generated_is_finite_and_one_row_per_vertex(values: np.ndarray) -> None:
  with pytest.raises(ValueError, match="generated"):
    rw.SceneBuilder().add_mesh(_POINTS, _FACES, generated=values)
  with pytest.raises(ValueError, match="generated"):
    MeshUpdate(0, _POINTS, generated=values)


def test_empty_declaration_roundtrip_and_independent_vertex_updates(tmp_path: Path) -> None:
  b = rw.SceneBuilder()
  material = b.add_material(rw.Material())
  empty_points = np.empty((0, 3), dtype=np.float32)
  empty = MeshUpdate(0, empty_points, triangles=np.empty((0, 3), np.int32), generated=empty_points)
  slots = b.add_dynamic_mesh(0, empty, materials=[material], capacity=MeshCapacity(3, (1,)))
  b.add_instance("mesh", mesh=slots[material], material=material)
  path = tmp_path / "empty.rayw"
  b.build().save(path)
  s = rw.Scene.load(path)
  assert s.meta["dynamic_meshes"][0]["generated"] is True
  assert s.meshes.generated_adr[0] == -1 and len(s.meshes.generated) == 0
  prior = Geometry.of(empty, (material,))
  with pytest.raises(ValueError, match="full generated"):
    prior.updated(MeshUpdate(0, _POINTS, triangles=_FACES), (material,), frozenset())
  live, changes = prior.updated(MeshUpdate(0, _POINTS, triangles=_FACES, generated=_GEN), (material,), frozenset())
  assert changes.generated
  again, delta = live.updated(MeshUpdate(0, _POINTS + 1), (material,), frozenset())
  assert delta.points and not delta.generated and again.generated is live.generated
  rewritten, delta = again.updated(MeshUpdate(0, again.positions, generated=_GEN + 2), (material,), frozenset())
  assert delta.generated and not (delta.points or delta.triangles or delta.corners)
  np.testing.assert_array_equal(rewritten.as_update(0, [material]).generated, _GEN + 2)
  assert MeshUpdate(0, _POINTS, generated=_GEN).ntriangle is None
  with pytest.raises(ValueError, match="initial MeshUpdate"):
    Geometry.of(MeshUpdate(0, _POINTS, triangles=_FACES), (material,)).updated(
      MeshUpdate(0, _POINTS, generated=_GEN),
      (material,),
      frozenset(),
    )


@pytest.mark.parametrize("submit", [lambda a: a, np.ndarray.view, np.ndarray.copy], ids=["same", "view", "copy"])
def test_generated_snapshot_is_independent_of_reused_host_buffers(submit) -> None:
  initial = _GEN.copy()
  prior = Geometry.of(MeshUpdate(0, _POINTS, triangles=_FACES, generated=initial), (0,))
  assert not np.shares_memory(prior.generated, initial)
  initial[:] = 7
  np.testing.assert_array_equal(prior.generated, _GEN)
  buf = np.ones((3, 3), dtype="<f4")
  prev, first = prior.updated(MeshUpdate(0, _POINTS, generated=buf), (0,), frozenset())
  assert first.generated and not np.shares_memory(prev.generated, buf)
  same = buf.copy()
  kept, unchanged = prev.updated(MeshUpdate(0, _POINTS, generated=same), (0,), frozenset())
  assert not unchanged.generated and kept.generated is prev.generated
  same[0, 0] = 2
  buf[0, 1] = 3
  omitted, unchanged = kept.updated(MeshUpdate(0, _POINTS), (0,), frozenset())
  assert not unchanged.generated and omitted.generated is prev.generated
  np.testing.assert_array_equal(prev.generated, np.ones((3, 3), dtype="<f4"))
  changed, delta = omitted.updated(MeshUpdate(0, _POINTS, generated=submit(same)), (0,), frozenset())
  assert delta.generated and not np.shares_memory(changed.generated, same)
  np.testing.assert_array_equal(changed.generated, same)


def test_generated_signed_zero_and_append_restore_share_committed_snapshot() -> None:
  p = Geometry.of(MeshUpdate(0, _POINTS, triangles=_FACES, generated=_GEN), (0,))
  source = _GEN.copy()
  source[0, 0] = -0.0
  signed, changed = p.updated(MeshUpdate(0, _POINTS, generated=source), (0,), frozenset())
  assert changed.generated and signed.generated.view("<u4")[0, 0] == 0x80000000
  committed = signed.as_update(0, (0,), borrow=True)
  restored, changed = p.updated(committed, (0,), frozenset(), reuse_snapshots=True)
  assert changed.generated and restored.generated is signed.generated
  rebuilt = Geometry.of(committed, (0,))
  equal, changed = rebuilt.updated(committed, (0,), frozenset(), reuse_snapshots=True)
  assert not changed.generated and equal.generated is signed.generated
  source[0, 0] = +0.0
  withdrawn, changed = restored.updated(MeshUpdate(0, _POINTS, generated=source), (0,), frozenset())
  assert changed.generated and withdrawn.generated.view("<u4")[0, 0] == 0
  empty = np.empty((0, 3), dtype="<f4")
  vanished, changed = withdrawn.updated(MeshUpdate(0, empty, triangles=_FACES[:0], generated=empty), (0,), frozenset())
  assert changed.generated and vanished.generated.shape == (0, 3)
  revived, changed = vanished.updated(MeshUpdate(0, _POINTS, triangles=_FACES, generated=source), (0,), frozenset())
  assert changed.generated and not np.shares_memory(revived.generated, source)


@pytest.mark.parametrize(("triangle_budget", "faces"), [(16, 16), (4, 4)])
def test_displacement_prepare_refines_generated_to_the_actual_texel_budget(triangle_budget: int, faces: int) -> None:
  b = rw.SceneBuilder(displacement_options=rw.scene.DisplacementOptions(max_level=2, max_triangles=triangle_budget))
  m = b.add_mesh(_POINTS, _FACES, uvs=[[0, 0], [1, 0], [0, 1]], generated=_GEN)
  height = np.linspace(0, 1, 16, dtype=np.float32).reshape(4, 4, 1)
  tex = b.add_texture(height, colorspace="data", wrap=(Wrap.CLAMP, Wrap.CLAMP))
  disp = rw.scene.Displacement(amount=rw.scene.TextureRef(tex, channel=0, scale=(0.25,) * 4))
  material = b.add_material(rw.Material(name="height", displacement=disp))
  b.add_instance("mesh", mesh=m, material=material)
  scene = b.build()
  actual = scene.meshes.get(int(scene.instances.mesh[0]))
  assert len(actual.tris) == faces and np.ptp(actual.points[:, 2]) > 0.015
  want = np.column_stack((actual.points[:, 0] / 2, actual.points[:, 1] / 4, np.full(len(actual.points), 0.5, np.float32)))
  np.testing.assert_array_equal(actual.generated.view("<u4"), want.view("<u4"))
  assert scene.report.approximated["displacement.refinement_limited"] == 1


def test_displacement_does_not_weld_distinct_source_points_that_move_to_the_same_position() -> None:
  b = rw.SceneBuilder()
  p = np.vstack((_POINTS, _POINTS + np.array([0, 0, 0.5], np.float32)))
  m = b.add_mesh(p, [[0, 1, 2], [3, 5, 4]], generated=np.vstack((_GEN, _GEN)))
  material = b.add_material(rw.Material(displacement=rw.scene.Displacement(amount=0.25)))
  b.add_instance("mesh", mesh=m, material=material)
  scene = b.build()
  actual = scene.meshes.get(int(scene.instances.mesh[0]))
  assert len(actual.points) == 6 and len(np.unique(actual.points, axis=0)) == 3
  assert not set(actual.tris[0]) & set(actual.tris[1])
  np.testing.assert_array_equal(actual.points[:, 2], 0.25)
  np.testing.assert_array_equal(actual.normals[actual.normal_idx[0]], np.tile([0, 0, 1], (3, 1)))
  np.testing.assert_array_equal(actual.normals[actual.normal_idx[1]], np.tile([0, 0, -1], (3, 1)))
  np.testing.assert_array_equal(actual.generated[actual.tris], [_GEN, _GEN[[0, 2, 1]]])


def _grid() -> tuple[np.ndarray, np.ndarray]:
  x, y = np.meshgrid(np.linspace(0, 2, 5), np.linspace(-1, 1, 5))
  points = np.column_stack((x.ravel(), y.ravel(), 0.08 * (x * y).ravel())).astype(np.float32)
  tris = []
  for row in range(4):
    for c in range(4):
      a = row * 5 + c
      tris.extend(((a, a + 1, a + 6), (a, a + 6, a + 5)))
  # This unused extremum is part of the source texture box, but not the accepted LOD geometry.
  return np.vstack((points, np.array([[4, 0, 0]], np.float32))), np.asarray(tris, dtype=np.int32)


def _lod_scene(generated: np.ndarray | None, *, reader: bool) -> rw.Scene:
  points, tris = _grid()
  b = rw.SceneBuilder()
  plain = b.add_material(rw.Material(name="plain"))
  reads = b.add_material(rw.Material(name="coordinates"))
  b.set_material_graph(reads, _graph(plain))
  mesh = b.add_mesh(points, tris, generated=generated)
  b.add_instance("mesh", mesh=mesh, material=reads if reader else plain, path="/surface")
  return b.build()


def test_real_lod_conflict_and_source_box_preserved() -> None:
  pytest.importorskip("fast_simplification")
  points, tris = _grid()
  opts = rw.SceneOptions(mesh_lod=rw.MeshLod(ratio=0.5, min_triangles=4, preserve_border=False))
  conflicting = _lod_scene(points, reader=False)
  lod = apply_mesh_lod(conflicting, opts.mesh_lod, LoadReport())
  assert 0 < len(lod.scene.meshes.tris) < len(tris)
  assert "different generated values" in lod.generated_loss[0]
  gpu = rw.upload(conflicting, device="cpu", options=opts)
  assert _check_scene_inputs(gpu, None) is None
  with pytest.raises(UnsupportedInputError, match=r"/surface.*coordinates.*LOD.*different generated"):
    _check_scene_inputs(gpu, rw.PerWorld(material=["instance.material"]))
  assert _check_scene_inputs(gpu, None) is None
  with pytest.raises(UnsupportedInputError, match="different generated values"):
    rw.upload(_lod_scene(points, reader=True), device="cpu", options=opts)

  same = np.broadcast_to(np.array([-1, 0.5, 2], np.float32), points.shape)
  equal = rw.upload(_lod_scene(same, reader=True), device="cpu", options=opts)
  plan = _check_scene_inputs(equal, None)
  assert plan is not None
  addr, values = plan.pack_static()
  assert len(equal.meshes.faces[0]) < len(tris) and addr[0] == 0
  np.testing.assert_array_equal(values, same[: len(values)])

  native = rw.upload(_lod_scene(None, reader=True), device="cpu", options=opts)
  plan = _check_scene_inputs(native, None)
  assert plan is not None
  _, values = plan.pack_static()
  kept = native.meshes.points[0]
  assert kept[:, 0].max() < points[:, 0].max() and len(kept) < len(points)
  np.testing.assert_allclose(values[:, 0], kept[:, 0] / 4, atol=1e-6)
  assert np.max(np.abs(values[:, 0] - kept[:, 0] / kept[:, 0].max())) > 0.15
  limited = apply_mesh_lod(conflicting, dataclasses.replace(opts.mesh_lod, max_error=1e-10), LoadReport())
  assert len(limited.scene.meshes.tris) == len(tris) and not limited.generated_loss


def test_collapse_requires_the_same_bits_and_does_not_mix_deleted_sources() -> None:
  values = np.array([[0.0, 1.0, 0.5], [-0.0, 1.0, 0.5], [2.0, 2.0, 2.0]], np.float32)
  same = np.array([0, 0, -1], np.int32)
  output, loss = _transfer_generated(values, same, 1)
  assert output is None and "points 0 and 1" in loss
  values[1] = values[0]
  output, loss = _transfer_generated(values, same, 1)
  assert loss is None
  np.testing.assert_array_equal(output.view("<u4"), values[:1].view("<u4"))


def test_dead_generated_leaf_does_not_require_a_source() -> None:
  b = rw.SceneBuilder()
  plain = b.add_material(rw.Material(name="plain"))
  mix = b.add_material(rw.Material(name="mixed"))
  g = GraphBuilder()
  unused = g.leaf(plain, {Binding.EMISSION: g.node(Op.GENERATED, [])})
  b.set_material_graph(mix, g.build(g.mix(g.const(0.0), g.leaf(plain, {}), unused)))
  m = b.add_mesh(_POINTS, _FACES)
  b.add_instance("mesh", mesh=m, material=mix)
  gpu = rw.upload(b.build(), device="cpu")
  assert gpu.meshes.generated_source is None and _check_scene_inputs(gpu, None) is None


def test_vertex_reordering_moves_generated_with_points() -> None:
  points, _tris = _grid()
  values = points * 3 + (4, -2, 1)
  mesh = _lod_scene(values, reader=False).meshes
  reordered, n = morton_reorder_table(mesh, min_tris=1)
  assert n == 1 and not np.array_equal(reordered.points, mesh.points)
  view = reordered.get(0)
  np.testing.assert_allclose(view.generated, view.points * 3 + (4, -2, 1), atol=1e-6)
  view = apply_mesh_lod(_lod_scene(values, reader=False), rw.MeshLod(ratio=1, reorder=True), LoadReport()).scene.meshes.get(0)
  np.testing.assert_allclose(view.generated, view.points * 3 + (4, -2, 1), atol=1e-6)


@pytest.mark.parametrize(("level", "ntri", "welded", "split"), [(0, 2, 4, 6), (1, 8, 9, 12), (2, 32, 25, 30)])
def test_displacement_preserves_both_sides_of_welded_source_seams(level: int, ntri: int, welded: int, split: int) -> None:
  b = rw.SceneBuilder()
  points = [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 0, 0], [1, 1, 0], [0, 1, 0]]
  tris = [[0, 1, 2], [3, 4, 5]]
  g = np.column_stack(([0, 1, 2, 4, 8, 6], np.zeros((6, 2)))).astype(np.float32)
  mid = b.add_mesh(points, tris, uvs=[[0.25, 0.5]] * 3 + [[0.75, 0.5]] * 3, generated=g)
  see = b.build().meshes.get(int(mid))
  report = LoadReport()
  tex = rw.scene.TextureRef(0, channel=0)
  xyz, faces, a = displaced_mesh(
    see, tex, np.array([[0, 1]], np.float32), wrap=(Wrap.CLAMP, Wrap.CLAMP), level=level, report=report
  )
  assert len(faces) == ntri and len(xyz) == split and len(np.unique(xyz, axis=0)) == welded
  assert report.approximated["displacement.uv_seam_averaged"] == 1
  diagonal = xyz[:, 0] == xyz[:, 1]
  np.testing.assert_array_equal(xyz[diagonal, 2], 0.5)
  bare, _, attributes = displaced_mesh(
    dataclasses.replace(see, generated=None),
    tex,
    np.array([[0, 1]], np.float32),
    wrap=(Wrap.CLAMP, Wrap.CLAMP),
    level=level,
    report=LoadReport(),
  )
  lookup = {tuple(p): n for p, n in zip(bare, attributes["normals"], strict=True)}
  np.testing.assert_array_equal(a["normals"], [lookup[tuple(p)] for p in xyz])
  for x, want in [
    (0.0, [0, 4]),
    (1.0, [2, 8]),
    *([(0.5, [1, 6])] if level else []),
    *([(0.25, [0.5, 5])] if level == 2 else []),
  ]:
    mask = diagonal & (xyz[:, 0] == x)
    np.testing.assert_array_equal(np.sort(a["generated"][mask, 0]), want)
    np.testing.assert_array_equal(a["normals"][mask][0], a["normals"][mask][1])


@pytest.mark.parametrize("displaced_first", [True, False])
def test_displaced_without_generated_is_a_distinct_persistent_mesh(displaced_first: bool) -> None:
  pool = MeshPool()
  report = LoadReport()
  ids = [
    pool.add(_POINTS, _FACES, {}, report=report, generated_displaced=flag)[0]
    for flag in (displaced_first, not displaced_first, displaced_first)
  ]
  assert ids[0] != ids[1] and ids[0] == ids[2]
  np.testing.assert_array_equal(pool.table().generated_displaced, [displaced_first, not displaced_first])


def test_peak_counts_independent_sources_not_their_stretch_copies() -> None:
  def update(asset: int, n: int) -> MeshUpdate:
    points = np.resize(_POINTS, (n, 3))
    return MeshUpdate(asset, points, triangles=_FACES, generated=points + 0.5)

  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  reads = b.add_material(rw.Material(name="reads"))
  b.set_material_graph(reads, _graph(base))
  for a, n in enumerate((100, 10)):
    part = b.add_dynamic_mesh(a, update(a, n), materials=[reads], capacity=MeshCapacity(100, (1,)))
    b.add_instance("mesh", mesh=part[reads], material=reads)
    if a == 0:
      b.add_instance("mesh", mesh=part[reads], material=reads, xform=np.c_[np.diag((2, 1, 1)), np.zeros(3)])
  gpu = rw.upload(b.build(), device="cpu")
  plan = _check_scene_inputs(gpu, None)
  assert plan is not None and len(plan.writable[0]) == 2
  first = [Geometry.of(update(a, n), [reads]) for a, n in enumerate((100, 10))]
  second = [Geometry.of(update(a, n), [reads]) for a, n in enumerate((10, 100))]
  peak = MeshPeak(210, 3, 0, 0, 0, 0, generated_vertices=110)
  size = _PoolSizing(gpu.meshes, None, peak, plan)
  assert size.peak_of(first)["generated_vertices"] == size.peak_of(second)["generated_vertices"] == 110
  mode, fixed = size.initial(first)
  assert mode == "fixed" and fixed.size["generated"] == 200
  tight = _PoolSizing(gpu.meshes, size.peak_bytes(peak), peak, plan)
  mode, compact = tight.initial(first)
  assert mode == "compact" and compact.size["generated"] == 110
  np.testing.assert_array_equal(compact.generated, [0, 100])
  np.testing.assert_array_equal(tight.compact_layout(second).generated, [0, 10])
  too_small = _PoolSizing(gpu.meshes, None, dataclasses.replace(peak, generated_vertices=109), plan)
  with pytest.raises(ValueError, match=r"frame 5, sample 2: MeshPeak.generated_vertices.*109.*110"):
    too_small.check_peak(second, 5, 2)


def test_actual_displacement_flag_survives_file_and_material_selection(tmp_path: Path) -> None:
  b = rw.SceneBuilder()
  plain = b.add_material(rw.Material(name="plain"))
  moved = b.add_material(rw.Material(name="displaced", displacement=rw.scene.Displacement(amount=0.125)))
  reads = b.add_material(rw.Material(name="source reader"))
  b.set_material_graph(reads, _graph(plain))
  mesh = b.add_mesh(_POINTS, _FACES)
  b.add_instance("mesh", mesh=mesh, material=moved, path="/displaced")
  b.add_instance("mesh", mesh=mesh, material=plain, path="/untouched")
  s = b.build()
  path = tmp_path / "displaced.rayw"
  s.save(path)
  s = rw.Scene.load(path)
  ids = s.instances.mesh.tolist()
  assert ids[0] != ids[1] and tuple(s.meshes.generated_displaced[ids]) == (1, 0)
  digests = mesh_digests(s)
  table = assemble_meshes(list(digests), {d: extract_mesh_blob(s, i) for i, d in enumerate(digests)})
  np.testing.assert_array_equal(table.generated_displaced, s.meshes.generated_displaced)
  gpu = rw.upload(s, device="cpu", options=rw.SceneOptions(prepare_material_swaps=True))
  assert _check_scene_inputs(gpu, None) is None
  with pytest.raises(UnsupportedInputError, match=r"/displaced.*source reader.*pre-displacement generated") as info:
    _check_scene_inputs(gpu, rw.PerWorld(material=["instance.material"]))
  assert info.value.field == "generated" and _check_scene_inputs(gpu, None) is None
  selected = s.instances.material.copy()
  selected[0] = reads
  with pytest.raises(UnsupportedInputError, match="pre-displacement generated"):
    rw.upload(dataclasses.replace(s, instances=dataclasses.replace(s.instances, material=selected)), device="cpu")


@wp.kernel
def _steps(out: wp.array2d[wp.vec3]):
  i = wp.tid()
  g0 = wp.vec3(0.0, 0.0, 0.5)
  g1 = wp.vec3(1.0, 0.0, 0.5)
  g2 = wp.vec3(0.0, 1.0, 0.5)
  duv = wp.vec2(0.125, 0.0)
  if i == 1:
    duv = wp.vec2(0.0, 0.0625)
  elif i == 2:
    duv = wp.vec2(0.125, -0.25)
  d = generated_step(g0, g1, g2, duv)
  out[i, 0] = d
  out[i, 1] = wp.vec3(0.125, 0.375, 0.5) + 0.5 * d
  out[i, 2] = generated_step(g0, g2, g1, wp.vec2(duv[1], duv[0]))


@pytest.mark.parametrize("device", _DEVICES)
def test_injected_same_triangle_steps(device: str) -> None:
  out = wp.empty((3, 3), dtype=wp.vec3, device=device)
  wp.launch(_steps, 3, outputs=[out], device=device)
  steps = np.array([[0.125, 0], [0, 0.0625], [0.125, -0.25]], dtype=np.float64)
  want = steps @ (_GEN[1:].astype(np.float64) - _GEN[0])
  actual = out.numpy()
  np.testing.assert_array_equal(actual[:, 0], want)
  np.testing.assert_array_equal(actual[:, 1], np.array([0.125, 0.375, 0.5]) + 0.5 * want)
  np.testing.assert_array_equal(actual[:2, 1], [[0.1875, 0.375, 0.5], [0.125, 0.40625, 0.5]])
  np.testing.assert_array_equal(actual[:, 2], want)
