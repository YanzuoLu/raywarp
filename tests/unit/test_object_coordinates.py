"""What a node graph's source object frame (Object and Generated coordinates, object-space normals,
Normal Map tangent and object spaces: `GraphProgram.reads_source_frame`) asks of the upload: an
instance that may show such a material keeps its own transform when static meshes merge, and every
instance gets its mesh copy's stretch while any material reads one (none otherwise). Generated is
refused, before any allocation, on an instance whose mesh keeps no source coordinates (a declared
object-to-baked map, a writable mesh) that can show a material reading it."""

from __future__ import annotations

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.renderer import _check_scene_inputs
from raywarp.core.pipeline.upload import build as upload_build
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.pipeline.upload.materials import material_use
from raywarp.scene.model.graph_inputs import refuse_lost_generated
from raywarp.scene.model.mesh_update import MeshUpdate
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.shader_graph import ENUMS, Binding, GraphBuilder, Op
from raywarp.scene.model.unsupported import MaterialUse, UnsupportedInputError

_QUAD = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]], np.float32)
_TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
_SPACE = ENUMS["normal_map.space"]


def _color(g: GraphBuilder, reader: str):  # noqa: ANN202
  """A color the graph derives from `reader` (an input op or a Normal Map space)."""
  if reader == "object":
    return g.node(Op.OBJECT, [])
  if reader == "generated":
    return g.node(Op.GENERATED, [])
  if reader == "object_normal":
    return g.node(Op.NORMAL, [], sub=1)
  if reader == "uv":
    return g.node(Op.UV, [])
  if reader == "position":
    return g.node(Op.POSITION, [])
  return None


def _graph(base: int, reader: str):  # noqa: ANN202
  """One leaf on `base` whose base color (or normal, a Normal Map of space `reader`) reads
  `reader`."""
  g = GraphBuilder()
  bindings = {}
  if reader.startswith("normal_map."):
    space = _SPACE[reader.removeprefix("normal_map.")]
    bindings[Binding.NORMAL] = g.node(
      Op.NORMAL_MAP, [g.const((0.5, 0.5, 1.0, 1.0)), g.const(1.0)], sub=space, params=[(0.0, 0.0, 0.0, 0.0)]
    )
  else:
    bindings[Binding.BASE_COLOR] = _color(g, reader)
  return g.build(g.leaf(base, bindings))


_READERS = {
  "object": True,
  "generated": True,
  "object_normal": True,
  "normal_map.TANGENT": True,
  "normal_map.OBJECT": True,
  "normal_map.BLENDER_OBJECT": True,
  "normal_map.WORLD": False,
  "normal_map.BLENDER_WORLD": False,
  "uv": False,
  "position": False,
}


def _scene(reader: str, *, plain_reader: str = "uv") -> rw.Scene:
  """Two static instances of a material reading `plain_reader` (path "/plain") and two of a material
  reading `reader` ("/framed"), every one of one mesh, label and segment, at their own (stretched)
  transforms."""
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  plain = b.add_material(rw.Material(name="plain"))
  framed = b.add_material(rw.Material(name="framed"))
  b.set_material_graph(plain, _graph(base, plain_reader))
  b.set_material_graph(framed, _graph(base, reader))
  mesh = b.add_mesh(_QUAD, _TRIS, uvs=_QUAD[:, :2] * 0.5 + 0.5)
  stretched = np.diag([1.5, 0.5, 1.0]).astype(np.float32)
  for k, (mat, name) in enumerate(((plain, "plain"), (plain, "plain"), (framed, "framed"), (framed, "framed"))):
    xform = np.c_[stretched if k % 2 else np.eye(3, dtype=np.float32), [3.0 * k, 0.0, 0.0]]
    b.add_instance("mesh", mesh=mesh, material=mat, xform=xform, label="a", segment=7, path=f"/{name}")
  return b.build()


@pytest.mark.parametrize(("reader", "reads"), list(_READERS.items()), ids=list(_READERS))
def test_the_source_frame_readers_are_the_graph_inputs_of_the_source_object(reader: str, reads: bool) -> None:
  graph = _scene(reader).graph
  assert graph is not None
  assert graph.reads_source_frame(2) == reads
  assert graph.reads_source_frame() == reads  # the plain material reads UVs only
  assert not graph.reads_source_frame(1)
  assert graph.reads_generated() == (reader == "generated")


@pytest.mark.parametrize(("reader", "reads"), list(_READERS.items()), ids=list(_READERS))
def test_static_merging_keeps_the_instances_whose_material_reads_their_source_frame(reader: str, reads: bool) -> None:
  scene = _scene(reader)
  report = LoadReport()
  merged = mesh_upload.merge_static_meshes(scene, report=report)
  # The plain pair always merges; the other pair merges too when its material reads no source frame.
  assert report.counts["gpu.instances_merged"] == (1 if reads else 2)
  framed = np.flatnonzero(np.asarray(merged.instances.material) == 2)
  assert len(framed) == (2 if reads else 1)
  if reads:  # each keeps its transform and mesh, in order
    np.testing.assert_array_equal(merged.instances.xform[framed], scene.instances.xform[2:])
    np.testing.assert_array_equal(merged.instances.mesh[framed], scene.instances.mesh[2:])


@pytest.mark.parametrize(("reader", "reads"), list(_READERS.items()), ids=list(_READERS))
def test_every_instance_gets_its_copy_stretch_while_a_material_reads_a_source_frame(reader: str, reads: bool) -> None:
  scene = _scene(reader)
  baked_scene, _xf, baked = mesh_upload.bake_stretches_with_transforms(scene, scaled=True, report=LoadReport(), paths=["a"] * 4)
  stretch = upload_build._instance_stretch(baked_scene, baked, ())  # noqa: SLF001
  if not reads:
    assert stretch is None  # no consumer: no scene-sized table
    return
  assert stretch is not None
  got = stretch
  s = np.cbrt(1.5 * 0.5)  # the pose keeps the stretch's uniform part
  for k in range(4):
    want = np.diag([1.5, 0.5, 1.0]) / s if k % 2 else np.eye(3)
    np.testing.assert_allclose(got[k], want, rtol=1e-6)


def test_a_source_frame_reader_no_instance_shows_still_gets_the_stretches() -> None:
  """A material no instance shows now may be given to one later (a per-world material table): its
  graph alone allocates the stretches, no instance of it has to be there."""
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  spare = b.add_material(rw.Material(name="spare"))
  b.set_material_graph(spare, _graph(base, "object"))
  mesh = b.add_mesh(_QUAD, _TRIS)
  b.add_instance("mesh", mesh=mesh, material=base, xform=np.c_[np.diag([2.0, 1.0, 1.0]).astype(np.float32), np.zeros(3)])
  scene = b.build()
  baked_scene, _xf, baked = mesh_upload.bake_stretches_with_transforms(scene, scaled=True, report=LoadReport(), paths=["a"])
  stretch = upload_build._instance_stretch(baked_scene, baked, ())  # noqa: SLF001
  assert stretch is not None
  np.testing.assert_allclose(stretch[0], np.diag([2.0, 1.0, 1.0]) / np.cbrt(2.0), rtol=1e-6)


def scene_material_use(scene: rw.Scene) -> MaterialUse:
  """The scene's record of which instance shows which material (as the upload keeps it)."""
  names = [scene.instances.paths.tolist()[int(p)] if p >= 0 else "" for p in scene.instances.prim]
  return material_use(scene, names, scene.instances.material.tolist())


def _refusal_scene(
  reader: str, *, writable: bool = False, empty: bool = False, shown: str = "framed", linear: np.ndarray | None = None
) -> rw.Scene:
  """A box instance "/box" of a material reading `reader` ("framed"; or of "plain", reading UVs,
  with `shown`), static or `writable` (its second sub-slot `empty` of triangles, of the reader)."""
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  plain = b.add_material(rw.Material(name="plain"))
  framed = b.add_material(rw.Material(name="framed"))
  b.set_material_graph(plain, _graph(base, "uv"))
  b.set_material_graph(framed, _graph(base, reader))
  material = framed if shown == "framed" else plain
  transform = np.c_[np.eye(3) if linear is None else linear, np.zeros(3)].astype(np.float32)
  if writable:
    first = MeshUpdate(0, _QUAD, triangles=_TRIS, material=np.full(2, plain if empty else material, np.int32))
    ids = b.add_dynamic_mesh(0, first, materials=[plain, framed] if empty else [material])
    for m, mesh in ids.items():
      b.add_instance("mesh", mesh=mesh, material=m, path=f"/box_m{m}", xform=transform)
  else:
    b.add_instance("mesh", mesh=b.add_mesh(_QUAD, _TRIS), material=material, path="/box", xform=transform)
  return b.build()


@pytest.mark.parametrize(
  ("case", "where"),
  [("declared", "/box"), ("writable", "/box_m2"), ("empty_slot", "/box_m2"), ("swapped", "/box")],
)
def test_generated_is_refused_where_the_source_coordinates_are_lost(case: str, where: str) -> None:
  """Before any allocation: a declared object-to-baked map, a writable mesh (an empty sub-slot
  too) and a per-world material table that can give the reader to a declared instance."""
  scene = _refusal_scene(
    "generated", writable=case in ("writable", "empty_slot"), empty=case == "empty_slot", shown="plain" if case == "swapped" else "framed"
  )
  per_world = {
    "declared": rw.PerWorld(object_to_baked=["/box"]),
    "swapped": rw.PerWorld(object_to_baked=["/box"], material=["instance.material"]),
  }.get(case)
  with pytest.raises(UnsupportedInputError, match="generated") as raised:
    rw.Renderer(rw.upload(scene, device="cpu"), nworld=1, resolution=(8, 6), per_world=per_world)
  assert raised.value.instance == where and raised.value.material == "framed" and raised.value.field == "generated"
  assert where in str(raised.value) and "'framed'" in str(raised.value)


@pytest.mark.parametrize(
  ("reader", "declared", "any_material"),
  [("generated", False, False), ("object", True, False), ("generated", True, False), ("object", True, True)],
  ids=["undeclared", "object", "not_shown", "object_any"],
)
def test_generated_is_kept_where_nothing_lost_reads_it(reader: str, declared: bool, any_material: bool) -> None:
  """Undeclared instances read Generated over their own mesh, Object needs no source mesh, and a
  reader no lost instance can show is no use."""
  scene = _refusal_scene(reader, shown="plain" if reader == "generated" and declared else "framed")
  use = scene_material_use(scene)
  refuse_lost_generated(use, scene.graph, {0: "a mesh baked from its source object"} if declared else {}, any_material=any_material)


def test_a_reader_another_material_can_give_is_refused_with_any_material() -> None:
  scene = _refusal_scene("generated", shown="plain")
  with pytest.raises(UnsupportedInputError, match="generated"):
    refuse_lost_generated(scene_material_use(scene), scene.graph, {0: "a writable mesh"}, any_material=True)


def test_a_writable_copy_s_rest_stretch_is_its_instances_stretch() -> None:
  """A writable mesh's stretched instance reads the copy written with its rest stretch: that
  rest is the instance's stretch, which with its pose (the rotation and uniform part) makes the
  instance's transform again; the asset's own rows have none."""
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  framed = b.add_material(rw.Material(name="framed"))
  b.set_material_graph(framed, _graph(base, "object"))
  first = MeshUpdate(0, _QUAD, triangles=_TRIS, material=np.full(2, framed, np.int32))
  ids = b.add_dynamic_mesh(0, first, materials=[framed])
  stretch = np.array([[1.6, 0.3, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 1.0]])
  b.add_instance("mesh", mesh=ids[framed], material=framed, xform=np.c_[stretch, [1.0, 0.0, 0.0]].astype(np.float32), path="/a")
  b.add_instance("mesh", mesh=ids[framed], material=framed, path="/b")
  gpu = rw.upload(b.build(), device="cpu")
  assert gpu.instance_stretch is not None
  got = gpu.instance_stretch.numpy()
  pose = np.asarray(gpu.init_pose.rot, np.float64)
  np.testing.assert_allclose(pose[0] @ got[0], stretch, atol=1e-5)
  assert not np.allclose(got[0], np.eye(3), atol=1e-3)
  np.testing.assert_array_equal(got[1], np.eye(3, dtype=np.float32))


@pytest.mark.parametrize(
  ("case", "linear", "detail"),
  [
    ("static", np.diag([1.0, 1.0, 0.0]), "unscaled"),
    ("writable", np.diag([1.0, 1.0, 0.0]), "before baking"),
    ("rounded", np.diag([1.0, 1.0, 1e-14]), "singular"),
    ("empty", np.diag([1.0, 1.0, 0.0]), "before baking"),
    ("swappable", np.diag([1.0, 1.0, 0.0]), "before baking"),
    ("lost_rank", np.array([[1.0, 0.0, 1.0], [0.0, 2.0, 2.0], [1.0, 2.0, 3.0]]), "before baking"),
  ],
)
def test_fixed_inverse_checks_the_source_and_actual_copy_before_allocating(
  case: str, linear: np.ndarray, detail: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  scene = _refusal_scene(
    "object", writable=case != "static", empty=case == "empty", shown="plain" if case == "swappable" else "framed", linear=linear
  )
  per_world = rw.PerWorld(material=["instance.material"]) if case == "swappable" else None
  gpu = rw.upload(scene, device="cpu", options=rw.SceneOptions(prepare_material_swaps=True))
  assert gpu.instance_stretch is not None
  det = np.linalg.det(gpu.instance_stretch.numpy().astype(np.float64))
  if case == "rounded":
    assert np.linalg.det(linear) != 0.0 and np.all(det == 0.0)
  if case == "lost_rank":
    assert np.linalg.det(linear) == 0.0 and np.all(det != 0.0)
  monkeypatch.setattr(rw.Renderer, "_setup", lambda *_: pytest.fail("allocated before validating the source frame"))
  with pytest.raises(UnsupportedInputError, match=detail) as got:
    rw.Renderer(gpu, nworld=1, resolution=(8, 6), per_world=per_world)
  e = got.value
  assert e.field == "instance_stretch" and e.material == "framed"
  assert e.instance == ("/box" if case == "static" else "/box_m1" if case == "swappable" else "/box_m2")
  assert all(word in str(e) for word in ("construction", "column undeclared", "mesh/sub-slot", "OBJECT", "D=", "S="))
  if case == "swappable":
    _check_scene_inputs(gpu, None)  # preparation alone does not make the unused reader reachable


@pytest.mark.parametrize("reader", ["object_normal", "normal_map.TANGENT", "normal_map.OBJECT"])
def test_a_direction_reader_does_not_invert_a_flattened_copy(reader: str) -> None:
  gpu = rw.upload(_refusal_scene(reader, writable=True, linear=np.diag([1.0, 1.0, 0.0])), device="cpu")
  assert gpu.instance_stretch is not None
  assert np.linalg.det(gpu.instance_stretch.numpy()[0]) == 0.0
  _check_scene_inputs(gpu, None)


def test_source_frame_readers_ignore_dead_bindings_but_not_leaf_weights() -> None:
  g = GraphBuilder()
  dead = g.leaf(1, {Binding.BASE_COLOR: g.node(Op.OBJECT, [])})
  plain = g.leaf(0, {Binding.BASE_COLOR: g.const((0.1, 0.2, 0.3))})
  program = g.build(g.mix(g.const(0.0), plain, dead))
  assert not program.reads_source_frame() and not program.source_inverse_ops()
  weight = g.node(Op.DOT, [g.node(Op.OBJECT, []), g.const((1.0, 0.0, 0.0))])
  program = g.build(g.mix(weight, plain, plain))
  assert program.reads_source_frame() and program.source_inverse_ops() == (Op.OBJECT,)


def _merge_candidates(reader: str, *, n: int = 2) -> rw.Scene:
  b = rw.SceneBuilder()
  plain = b.add_material(rw.Material(name="plain"))
  spare = b.add_material(rw.Material(name="spare"))
  b.set_material_graph(spare, _graph(plain, reader))
  mesh = b.add_mesh(_QUAD, _TRIS)
  for i in range(n):
    xform = np.c_[np.diag([1.0, 1.0 + i, 1.0]), [3.0 * i, 0.0, 0.0]].astype(np.float32)
    b.add_instance("mesh", mesh=mesh, material=plain, path="/part", segment=4, xform=xform)
  return b.build()


@pytest.mark.parametrize("reader", ["object", "object_normal", "uv"])
def test_static_merge_prepares_for_the_whole_material_selector(reader: str, monkeypatch: pytest.MonkeyPatch) -> None:
  per_world = rw.PerWorld(material=["instance.material"])
  scene = _merge_candidates(reader)
  def upload(*, merge: bool, prepare: bool = False) -> rw.GpuScene:
    return rw.upload(scene, device="cpu", options=rw.SceneOptions(merge_static_meshes=merge, prepare_material_swaps=prepare))

  gpu = upload(merge=True)
  assert gpu.ninstance == 1
  _check_scene_inputs(gpu, None)
  if reader == "uv":
    _check_scene_inputs(gpu, per_world)
  else:
    monkeypatch.setattr(rw.Renderer, "_setup", lambda *_: pytest.fail("allocated before refusing an actual lost source"))
    with pytest.raises(UnsupportedInputError, match="prepare_material_swaps=True") as got:
      rw.Renderer(gpu, nworld=1, resolution=(8, 6), per_world=per_world)
    e = got.value
    assert (e.field, e.instance, e.material) == ("instance.material", "/part", "spare")
    assert "merged instance row 0" in str(e)
    _check_scene_inputs(gpu, None)  # refusal did not change the shared upload
  unmerged = upload(merge=False)  # the same host scene and cumulative report
  assert unmerged.ninstance == 2
  _check_scene_inputs(unmerged, per_world)
  prepared = upload(merge=True, prepare=True)
  assert prepared.ninstance == (1 if reader == "uv" else 2)
  _check_scene_inputs(prepared, per_world)


def test_requesting_a_merge_that_never_happened_does_not_refuse_swaps() -> None:
  gpu = rw.upload(_merge_candidates("object", n=1), device="cpu", options=rw.SceneOptions(merge_static_meshes=True))
  _check_scene_inputs(gpu, rw.PerWorld(material=["instance.material"]))
