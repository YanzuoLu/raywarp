"""The source corners of writable assets are raw, addressed lanes, independent of BLAS updates."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.gpu_scene import dynamic_meshes
from raywarp.core.pipeline.gpu_scene.dynamic_meshes import DynamicMeshes
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.upload import writable as upload_writable
from raywarp.scene.model.mesh_update import MeshCapacity, MeshPeak, MeshUpdate
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_POINTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
_TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
_FIELDS = ("tangents", "tangents1", "object_normals", "undisplaced_normals")


def _attributes(n: int) -> dict[str, np.ndarray]:
  a = np.arange(9 * n, dtype=np.float32).reshape(n, 3, 3) * np.float32(0.125)
  zeros = np.zeros((n, 3, 1), np.float32)
  return {
    "tangents": np.concatenate([a + 1, zeros + 1], axis=2),
    "tangents1": np.concatenate([a + 2, zeros - 1], axis=2),
    "object_normals": a + 3,
    "undisplaced_normals": a + 4,
  }


def _scene(*, declared: bool, fallback: bool = False, empty: bool = False, readers: bool = True):
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  one = b.add_material(rw.Material(name="set0"))
  two = b.add_material(rw.Material(name="set1"))
  candidate = b.add_material(rw.Material(name="undisplaced"))
  if readers:
    for mat, uv, original in ((one, 0, False), (two, 1, False), (candidate, 0, True)):
      g = GraphBuilder()
      normal = g.node(Op.NORMAL_MAP, [g.const((0.55, 0.45, 1.0)), g.const(1.0)], sub=0, params=[(float(uv), 0.0, float(original), 0.0)])
      b.set_material_graph(mat, g.build(g.leaf(base, {Binding.NORMAL: normal})))
  indices = np.arange(6, dtype=np.int32).reshape(2, 3)
  static = b.add_mesh(_POINTS, _TRIS, tangent_idx=indices, tangent1_idx=indices, **_attributes(2))
  b.add_instance("mesh", mesh=static, material=one, path="/static")
  raw = _attributes(0 if empty else 2)
  if fallback:
    raw["normals"] = raw.pop("object_normals")
  positions = _POINTS[:0] if empty else _POINTS
  tris = _TRIS[:0] if empty else _TRIS
  materials = np.full(len(tris), two, np.int32)  # the first sub-slot is empty, the second carries the whole source
  initial = MeshUpdate(0, positions, triangles=tris, material=materials, **raw)
  cap = MeshCapacity(256, (400, 400)) if declared else None
  ids = b.add_dynamic_mesh(0, initial, materials=[one, two], capacity=cap)
  for mat, mid in ids.items():
    for copy, pose in enumerate((np.eye(3), np.diag([-1.0, 0.7, 1.4]))):
      b.add_instance("mesh", mesh=mid, material=mat, path=f"/asset{mat}/{copy}", xform=np.c_[pose, [3 * copy, 0, 0]])
  return b.build(), initial, one, two


def _dynamic(scene: rw.GpuScene, *, budget: int | None = None, peak: MeshPeak | None = None) -> DynamicMeshes:
  return DynamicMeshes(
    scene.meshes, mesh_instances=scene.mesh_instances, material_uv=scene.material_uv,
    instance_mesh=scene.tables["instance.mesh"].numpy()[0], budget=budget, peak=peak,
  )


def _assert_sources(d: DynamicMeshes, update: MeshUpdate, o_mat: int, t_mat: int, *, asset: int = 0) -> None:
  table = d.meshes.corners
  assert table is not None and table.undisplaced_adr is not None and table.undisplaced is not None
  tbase, obase, ubase = table.tangent_adr.numpy(), table.object_normal_adr.numpy(), table.undisplaced_adr.numpy()
  assert update.material is not None
  pools = {"tangents": table.tangent.numpy(), "tangents1": table.tangent.numpy(),
           "object_normals": table.object_normal.numpy(), "undisplaced_normals": table.undisplaced.numpy()}
  for copy in d.declared.assets[asset].copies:
    corners = [0, 2, 1] if copy.mirrored else [0, 1, 2]
    for mesh, mat in zip(copy.rows, (o_mat, t_mat), strict=True):
      assert mesh >= 0
      mask = update.material == mat
      n = 3 * int(mask.sum())
      addresses = (tbase[mesh, 0], tbase[mesh, 1], obase[mesh], ubase[mesh])
      if not n:
        assert addresses == (-1, -1, -1, -1)
        continue
      for key, addr in zip(_FIELDS, addresses, strict=True):
        assert addr >= 0
        source = getattr(update, key)
        if key == "object_normals" and source is None:
          source = update.normals
        assert source is not None
        want = source[mask][:, corners].reshape(n, -1)
        np.testing.assert_array_equal(pools[key][addr:addr+n].view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("fallback", [False, True])
def test_original_corner_updates_are_in_place_and_only_write_the_changed_layer(
  device: str, fallback: bool, tmp_path: Path, monkeypatch, record_property
) -> None:
  host, initial, m0, m1 = _scene(declared=True, fallback=fallback)
  path = tmp_path / "four-layers.rayw"
  host.save(path, compress="zlib")
  reopened = rw.Scene.load(path)
  original = upload_writable.declared(reopened)[0].initial
  assert initial.attributes() == original.attributes()
  for key in original.attributes():
    np.testing.assert_array_equal(getattr(original, key).view(np.uint32), getattr(initial, key).view(np.uint32))
  gpu = rw.upload(reopened, device=device)
  assert gpu.meshes.corners is not None
  prefix = gpu.meshes.corners.tangent.numpy().copy()
  d = _dynamic(gpu)
  try:
    assert d.mode == "fixed"
    _assert_sources(d, initial, m0, m1)
    assert d.meshes.corners is not None
    table = d.meshes.corners
    np.testing.assert_array_equal(table.tangent.numpy()[:len(prefix)], prefix)
    # A renderer adopts the BLAS tables. Even after adoption no unrelated table is resent.
    d.meshes.bvhs(tuning.MESH_BVH, used=None)
    d.take_shapes(every=True)

    def no_readback(*_args, **_kwargs):
      pytest.fail("an in-place source corner update copied a device table back")

    current, uploads = initial, {}
    fields = [("tangents", 16), ("tangents1", 16), ("undisplaced_normals", 12)]
    if not fallback:
      fields.append(("object_normals", 12))
    for frame, (field, size) in enumerate(fields, 1):
      changed = getattr(current, field).copy()
      changed[..., 1] = 0.75
      old = d.stats.copy()
      with monkeypatch.context() as patch:
        patch.setattr(dynamic_meshes, "host_copy", no_readback)
        assert d.update([MeshUpdate(0, _POINTS.copy(), **{field: changed})], frame=frame, sample=0) == (False, True)
      assert d.meshes.corners is table
      assert d.stats["builds"] == old["builds"] and d.stats["refits"] == old["refits"]
      uploads[field] = d.stats["upload_bytes"] - old["upload_bytes"]
      assert uploads[field] == len(_TRIS) * 3 * size * 2
      work = d.take_shapes()
      assert len(work.copies) == len(work.rows) == 0
      current = dataclasses.replace(current, **{field: changed})
      _assert_sources(d, current, m0, m1)
    parts = np.array([m1, m0], np.int32)
    d.update([MeshUpdate(0, _POINTS, material=parts)], frame=5, sample=0)
    current = dataclasses.replace(current, material=parts)
    _assert_sources(d, current, m0, m1)
    moved = _POINTS + np.array([0.125, 0.0, 0.0], np.float32)
    old = d.stats.copy()
    d.update([MeshUpdate(0, moved)], frame=6, sample=0)
    assert d.stats["refits"] > old["refits"] and d.meshes.corners is table
    _assert_sources(d, dataclasses.replace(current, positions=moved), m0, m1)
    record_property("corner_only_upload_bytes", uploads)
    addresses = dict(
      tangent=table.tangent_adr.numpy().tolist(), object_normal=table.object_normal_adr.numpy().tolist(),
      undisplaced=table.undisplaced_adr.numpy().tolist(),
    )
    traces = []
    tangent_bits = table.tangent.numpy().view(np.uint32)
    lanes = (
      (tangent_bits, addresses["tangent"], 0), (tangent_bits, addresses["tangent"], 1),
      (table.object_normal.numpy().view(np.uint32), addresses["object_normal"], None),
      (table.undisplaced.numpy().view(np.uint32), addresses["undisplaced"], None),
    )
    for copy in d.declared.assets[0].copies:
      for mesh, mat in zip(copy.rows, (m0, m1), strict=True):
        selected = np.flatnonzero(current.material == mat)
        assert mesh >= 0 and len(selected) == 1
        row = {"mesh": mesh, "source_triangle": int(selected[0]), "mirrored": copy.mirrored, "B": copy.shape.tolist()}
        for field, (pool, starts, component) in zip(_FIELDS, lanes, strict=True):
          start = starts[mesh] if component is None else starts[mesh][component]
          row[field] = pool[start : start + 3].tolist()
        traces.append(row)
    record_property("address_rows", addresses)
    record_property("source_corner_u32", traces)
  finally:
    d.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_compact_peak_checks_every_source_layer_at_initial_write(device: str, record_property) -> None:
  host, initial, m0, m1 = _scene(declared=True, fallback=True)
  gpu = rw.upload(host, device=device)
  peak = MeshPeak(8, 4, 12, 0, 0, 0, 12, 12, 12, 12)
  for name in ("tangent0_corners", "tangent1_corners", "object_normal_corners", "undisplaced_normal_corners"):
    with pytest.raises(ValueError, match=rf"MeshPeak\.{name}: declared 11.*hold 12"):
      _dynamic(gpu, budget=64_000, peak=dataclasses.replace(peak, **{name: 11}))
    assert gpu.meshes.writer() is None
  d = _dynamic(gpu, budget=64_000, peak=peak)
  try:
    assert d.mode == "compact"
    assert d._sizing.peak_of(d._geometry) == dataclasses.asdict(peak)
    _assert_sources(d, initial, m0, m1)
    record_property("mesh_peak", dataclasses.asdict(peak))
    record_property("layout_capacity_bytes", d._sizing.peak_bytes(peak))
    record_property("source_addresses_bytes", d._sizing.source_address_bytes)
  finally:
    d.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_empty_source_declarations_rebind_after_growth(device: str, record_property) -> None:
  host, _empty, m0, m1 = _scene(declared=False, empty=True)
  gpu = rw.upload(host, device=device)
  d = _dynamic(gpu)
  try:
    old = gpu.meshes.corners
    assert old is not None
    tr = np.tile(_TRIS, (3, 1))
    update = MeshUpdate(0, _POINTS.copy(), triangles=tr, material=np.full(len(tr), m1, np.int32), **_attributes(len(tr)))
    relaid, dirty = d.update([update], frame=1, sample=0)
    assert relaid and dirty and gpu.meshes.corners is not old
    _assert_sources(d, update, m0, m1)
    new = gpu.meshes.corners
    assert new is not None
    def sizes(corners):
      return {f.name: v.capacity for f in dataclasses.fields(corners) if (v := getattr(corners, f.name)) is not None}

    record_property("source_layer_capacities", [sizes(old), sizes(new)])
    assert any(any(v is old for v in retired) for _, retired in d._pending)
    record_property("source_layer_live_generation_bytes", sum(sizes(old).values()) + sum(sizes(new).values()))
    record_property("static_prefix_rows", d.declared.tail)
    with pytest.raises(ValueError, match=r"missing.*object_normals"):
      fields = {name: getattr(update, name) for name in _FIELDS if name != "object_normals"}
      d.update([MeshUpdate(0, _POINTS, triangles=tr.copy(), material=update.material, **fields)], frame=2, sample=0)
    _assert_sources(d, update, m0, m1)
  finally:
    d.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_compact_update_checks_each_source_peak_before_writing(device: str) -> None:
  host, initial, _, m1 = _scene(declared=True, empty=True)
  gpu = rw.upload(host, device=device)
  peak = MeshPeak(8, 4, 0, 0, 0, 0, 12, 12, 12, 12)
  update = MeshUpdate(0, _POINTS, triangles=_TRIS, material=np.full(2, m1, np.int32), **_attributes(2))
  for name in ("tangent0_corners", "tangent1_corners", "object_normal_corners", "undisplaced_normal_corners"):
    d = _dynamic(gpu, budget=64_000, peak=dataclasses.replace(peak, **{name: 11}))
    try:
      assert d.mode == "compact"
      old_stats = d.stats.copy()
      with pytest.raises(ValueError, match=rf"MeshPeak\.{name}: declared 11.*hold 12"):
        d.update([update], frame=1, sample=1)
      assert not np.any(d.active.numpy()) and d.version == 0 and d.stats == old_stats
      assert all(len(row.triangles) == len(initial.triangles) for row in d.current_updates())
    finally:
      d.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_independent_peak_fields_follow_disjoint_subsample_loads(device: str, record_property) -> None:
  host, empty, _, m1 = _scene(declared=True, fallback=True, empty=True)
  empty_t = _TRIS[:0]

  def other(n: int) -> MeshUpdate:
    return MeshUpdate(
      1, _POINTS if n else _POINTS[:0], triangles=np.tile(_TRIS, (n // 2 + 1, 1))[:n],
      tangents1=_attributes(n)["tangents1"], colors=np.ones((n, 3, 4), np.float32),
      uv0=np.zeros((n, 3, 2), np.float32), uv1=np.zeros((n, 3, 2), np.float32),
    )

  def first(n: int) -> MeshUpdate:
    if not n:
      return dataclasses.replace(empty, triangles=empty_t)
    raw = _attributes(n)
    raw["normals"] = raw.pop("object_normals")
    return MeshUpdate(0, _POINTS, triangles=_TRIS[:n], material=np.full(n, m1, np.int32), **raw)

  host, _ = upload_writable.append_asset(host, other(0), materials=(m1,), owner=1, xform=np.eye(4, dtype=np.float32)[:3])
  gpu = rw.upload(host, device=device)
  peak = MeshPeak(12, 5, 12, 15, 15, 15, 12, 15, 12, 12)
  d = _dynamic(gpu, budget=64_000, peak=peak)
  try:
    assert d.mode == "compact"
    corners = gpu.meshes.corners
    traces = []
    for sample, (counts, want) in enumerate((
      ((2, 0), (8, 4, 12, 0, 0, 0, 12, 12, 12, 12, 0)),
      ((0, 5), (4, 5, 0, 15, 15, 15, 0, 15, 0, 0, 0)),
      ((1, 2), (12, 4, 6, 6, 6, 6, 6, 12, 6, 6, 0)),
    )):
      assert d.update([first(counts[0]), other(counts[1])], frame=1, sample=sample) == (False, True)
      actual = d._sizing.peak_of(d._geometry)
      assert tuple(actual.values()) == want
      assert gpu.meshes.corners is corners
      traces.append(actual)
    assert {key: max(row[key] for row in traces) for key in traces[0]} == dataclasses.asdict(peak)
    record_property("independent_peak_samples", traces)
  finally:
    d.close()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="large writable BLAS on the card")
@pytest.mark.slow
def test_source_corner_addresses_cross_a_full_face_block() -> None:
  host, _, m0, m1 = _scene(declared=False, empty=True)
  gpu = rw.upload(host, device="cuda:0")
  d = _dynamic(gpu)
  try:
    n = 65_539
    tr = np.tile(_TRIS, (n // 2 + 1, 1))[:n]
    update = MeshUpdate(0, _POINTS, triangles=tr, material=np.full(n, m1, np.int32), **_attributes(n))
    assert d.update([update], frame=1, sample=0) == (True, True)
    _assert_sources(d, update, m0, m1)
  finally:
    d.close()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.slow
def test_register_mesh_keeps_static_prefix_old_edits_and_each_arrays_initial_value(device: str) -> None:
  host, initial, m0, m1 = _scene(declared=False)
  gpu = rw.upload(host, device=device)
  assert gpu.meshes.corners is not None
  prefix = gpu.meshes.corners.tangent.numpy().copy()
  settings = rw.RenderSettings.fast(**{"performance.traversal": "software", "gi.enabled": False})
  with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 6), settings=settings) as r:
    edited = dataclasses.replace(initial, tangents=initial.tangents * np.array([2, 1, 1, 1], np.float32))
    r.update_meshes([edited], frame=1)
    for i in (1, 2):
      raw = _attributes(2)
      raw["undisplaced_normals"] *= i + 2
      added = MeshUpdate(i, _POINTS, triangles=_TRIS, material=np.array([m1, m1], np.int32), **raw)
      r.register_mesh(added, materials=[m0, m1], owner=i, pose=np.eye(4, dtype=np.float32))
      new = r._writable
      assert new is not None and new.meshes.corners is not None
      np.testing.assert_array_equal(new.meshes.corners.tangent.numpy()[:len(prefix)], prefix)
      _assert_sources(new, edited, m0, m1)
      _assert_sources(new, added, m0, m1, asset=i)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.slow
def test_append_checks_the_peak_of_preserved_live_source_values_before_replacing_the_renderer(device: str) -> None:
  host, _, m0, m1 = _scene(declared=True, empty=True)
  gpu = rw.upload(host, device=device)
  settings = rw.RenderSettings.fast(**{"performance.traversal": "software", "gi.enabled": False, "outputs": rw.Outputs.of("depth")})
  peak = MeshPeak(16, 8, 0, 0, 0, 0, 12, 30, 30, 30)
  with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 6), settings=settings,
                   dynamic_mesh_budget_bytes=64_000, dynamic_mesh_peak=peak) as r:
    current = MeshUpdate(0, _POINTS, triangles=_TRIS, material=np.full(2, m1, np.int32), **_attributes(2))
    r.update_meshes([current], frame=1)
    d = r._writable
    assert d is not None
    r.camera_pose.assign(np.tile([[[0.5, 0.5, 3, 0, 0, 0, 1]]], (2, 1, 1)).astype(np.float32))
    before = r.render().depth.numpy().copy()
    assert (before > 0).any()
    with pytest.raises(ValueError, match=r"MeshPeak\.tangent0_corners: declared 12.*hold 18"):
      r.register_mesh(dataclasses.replace(current, asset=1), materials=[m0, m1], owner=1, pose=np.eye(4, dtype=np.float32))
    assert r.scene is gpu and r._writable is d and gpu.meshes.writer() is d
    _assert_sources(d, current, m0, m1)
    np.testing.assert_array_equal(r.render().depth.numpy(), before)


def test_dynamic_tangents_can_create_a_pool_without_a_static_corner_frame() -> None:
  b = rw.SceneBuilder()
  base = b.add_material(rw.Material(name="base"))
  mat = b.add_material(rw.Material(name="second_set"))
  g = GraphBuilder()
  n = g.node(Op.NORMAL_MAP, [g.const((0.6, 0.4, 1.0)), g.const(1.0)], sub=0, params=[(1.0, 0.0, 0.0, 0.0)])
  b.set_material_graph(mat, g.build(g.leaf(base, {Binding.NORMAL: n})))
  initial = MeshUpdate(0, _POINTS, triangles=_TRIS, tangents1=_attributes(2)["tangents1"])
  mesh = b.add_dynamic_mesh(0, initial, materials=[mat])[mat]
  b.add_instance("mesh", mesh=mesh, material=mat)
  gpu = rw.upload(b.build(), device="cpu")
  assert gpu.meshes.corners is None
  with pytest.raises(ValueError, match="initial segments"):
    _dynamic(gpu, budget=1)
  assert gpu.meshes.writer() is None and gpu.meshes.corners is None
  d = _dynamic(gpu)
  try:
    table = d.meshes.corners
    assert table is not None
    np.testing.assert_array_equal(table.tangent_adr.numpy(), [[-1, 0]])
    np.testing.assert_array_equal(table.object_normal_adr.numpy(), [-1])
    np.testing.assert_array_equal(table.tangent.numpy().view(np.uint32), initial.tangents1.reshape(-1, 4).view(np.uint32))
  finally:
    d.close()


def test_writable_source_declarations_reject_bad_shapes_signs_and_undeclared_updates() -> None:
  raw = _attributes(2)
  bad = raw["tangents"].copy()
  bad[0, 0, 3] = 0.0
  with pytest.raises(ValueError, match="bitangent signs"):
    MeshUpdate(0, _POINTS, triangles=_TRIS, tangents=bad)
  with pytest.raises(ValueError, match="object_normals"):
    MeshUpdate(0, _POINTS, triangles=_TRIS, object_normals=np.ones((2, 3, 4), np.float32))
  bad = raw["undisplaced_normals"].copy()
  bad[0, 1, 0] = np.inf
  with pytest.raises(ValueError, match="undisplaced_normals"):
    MeshUpdate(0, _POINTS, triangles=_TRIS, undisplaced_normals=bad)
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material())
  rows = b.add_dynamic_mesh(0, MeshUpdate(0, _POINTS, triangles=_TRIS), materials=[mat])
  b.add_instance("mesh", mesh=rows[mat], material=mat)
  d = _dynamic(rw.upload(b.build(), device="cpu"))
  try:
    with pytest.raises(ValueError, match="tangents1"):
      d.update([MeshUpdate(0, _POINTS, tangents1=np.zeros((2, 3, 4), np.float32))], frame=1, sample=0)
    assert d.version == 0
  finally:
    d.close()


def test_device_source_pools_are_absent_without_a_graph_reader() -> None:
  host, _, _, _ = _scene(declared=True, readers=False)
  gpu = rw.upload(host, device="cpu")
  d = _dynamic(gpu)
  try:
    assert d.meshes.corners is None
    assert d.declared.tail["tangent"] == d.declared.tail["object_normal"] == d.declared.tail["undisplaced"] == 0
    assert MeshPeak(1, 1, 0, 0, 0, 0).tangent0_corners == 0
  finally:
    d.close()
