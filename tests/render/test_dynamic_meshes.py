"""Writable meshes (`scene/model/mesh_update.py`, `core/pipeline/gpu_scene/dynamic_meshes.py`):
declaration, upload layout, the registry's updates, capacities and lease, and renders against a
static scene of the same geometry built from scratch."""

from __future__ import annotations

import collections
import dataclasses

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.gpu_scene import dynamic_meshes
from raywarp.core.pipeline.gpu_scene.dynamic_meshes import DynamicMeshes
from raywarp.core.pipeline.gpu_scene.writable import Change, corner_plan
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.shade.ao import contact
from raywarp.core.shade.materials import octahedral
from raywarp.core.trace.accel import packed as packed_lib
from raywarp.scene.model.material import OpenPbrExtras
from raywarp.scene.model.mesh_update import MeshCapacity, MeshPeak, MeshUpdate

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]

# A 2 x 2 quad grid at z = 0 (9 vertices, 8 triangles: two per quad, quads 0 and 2 of material A).
_GRID = np.array([[x - 1.0, y - 1.0, 0.0] for y in range(3) for x in range(3)], np.float32)
_TRIS = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]], np.int32)
_SECOND = np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int32)  # sub-slot of each triangle
_NORMALS = np.tile(np.array([0.0, 0.0, 1.0], np.float32), (8, 3, 1))
_UV = _GRID[_TRIS][..., :2] * 0.5 + 0.5
_MIRROR = np.c_[np.diag([0.5, 0.5, -0.5]), [0.6, 0.6, 0.5]]  # a scaled mirror: a copy of its own
_IDENTITY = np.c_[np.eye(3), np.zeros(3)]


def _materials(b: rw.SceneBuilder, *, anisotropy: float = 0.0) -> tuple[int, int]:
  """Two materials (red, green), of specular `anisotropy` (the scene's meshes then get tangents)."""
  extras = OpenPbrExtras(specular_roughness_anisotropy=anisotropy) if anisotropy else None
  return tuple(b.add_material(rw.Material(base_color=c, extras=extras)) for c in ((1, 0, 0), (0, 1, 0)))  # type: ignore[return-value]


def _tangent_table(gpu: rw.GpuScene) -> wp.array:
  """The scene's vertex-tangent table as a Renderer uploads it (empty without anisotropy)."""
  layers = gpu.layers
  host = layers.mesh_tangent if layers is not None and layers.mesh_tangent is not None else np.zeros(0, np.uint32)
  return wp.array(host, dtype=wp.uint32, device=gpu.device)


def _update(
  asset: int, points: np.ndarray, tris: np.ndarray | None = None, part: np.ndarray | None = None, **corners: np.ndarray
) -> MeshUpdate:
  """A MeshUpdate of the two-material assets (`part`: sub-slot 0 / 1 of each triangle)."""
  material = None if part is None else np.asarray(part, np.int32)
  return MeshUpdate(asset, points, triangles=tris, material=material, **corners)


_CAPACITY = MeshCapacity(32, (24, 24))


def _scene(
  *, capacity: MeshCapacity | None = _CAPACITY, xforms: tuple[np.ndarray, ...] = (_IDENTITY,), assets: int = 1
) -> rw.Scene:
  """A static triangle, then `assets` writable grids of two materials, one instance per sub-slot
  and transform (named `d<asset>_m<material>` as an environment would)."""
  b = rw.SceneBuilder()
  ma, mb = _materials(b)
  floor = b.add_mesh(np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=floor, material=ma, path="floor")
  for a in range(assets):
    ids = b.add_dynamic_mesh(a, _update(a, _GRID, _TRIS, _SECOND), materials=[ma, mb], capacity=capacity)
    for k, xf in enumerate(xforms):
      for m, mesh in ids.items():
        b.add_instance("mesh", mesh=mesh, material=m, xform=xf, path=f"d{a}{k}_m{m}")
  return b.build()


def _static(
  geometry: list[tuple[np.ndarray, np.ndarray, np.ndarray]], *, xforms: tuple[np.ndarray, ...] = (_IDENTITY,)
) -> rw.Scene:
  """The scene `_scene` shows after updates to `geometry` (per asset: points, triangles, sub-slot
  of each), built from scratch (no instance for an empty sub-slot)."""
  b = rw.SceneBuilder()
  ma, mb = _materials(b)
  floor = b.add_mesh(np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=floor, material=ma, path="floor")
  for a, (points, tris, part) in enumerate(geometry):
    for k, xf in enumerate(xforms):
      for j, m in enumerate((ma, mb)):
        sel = tris[part == j]
        if len(sel):
          b.add_instance("mesh", mesh=b.add_mesh(points, sel), material=m, xform=xf, path=f"d{a}{k}_m{m}")
  return b.build()


def _registry(gpu: rw.GpuScene, **kwargs: object) -> DynamicMeshes:
  """A registry of `gpu`'s writable meshes (as a Renderer makes it)."""
  mesh = np.asarray(host_copy(gpu.tables["instance.mesh"])).reshape(-1)[: gpu.ninstance]
  args = {"budget": None, "peak": None, **kwargs}
  return DynamicMeshes(gpu.meshes, mesh_instances=gpu.mesh_instances, material_uv=gpu.material_uv, instance_mesh=mesh, **args)  # type: ignore[arg-type]


# Declaration --------------------------------------------------------------------------------------


def test_mesh_update_converts_and_checks():
  u = MeshUpdate(3, _GRID.astype(np.float64), triangles=_TRIS.astype(np.int64), colors=np.ones((8, 3, 3)))
  assert u.positions.dtype == np.dtype("<f4") and u.triangles is not None and u.triangles.dtype == np.dtype("<i4")
  assert u.colors is not None and u.colors.shape == (8, 3, 4) and np.all(u.colors[..., 3] == 1.0)
  with pytest.raises(ValueError, match="indices must be in"):
    MeshUpdate(0, _GRID[:4], triangles=_TRIS)
  with pytest.raises(ValueError, match="expected shape"):
    MeshUpdate(0, _GRID, triangles=_TRIS, normals=np.zeros((7, 3, 3)))
  with pytest.raises(ValueError, match="NaN"):
    MeshUpdate(0, np.full((1, 3), np.nan))
  with pytest.raises(ValueError, match="nonnegative"):
    MeshPeak(1, 1, 1, 1, 1, -1)


def test_add_dynamic_mesh_keeps_one_row_per_material_and_the_order():
  b = rw.SceneBuilder()
  ma, mb = _materials(b)
  mc = b.add_material(rw.Material())
  ids = b.add_dynamic_mesh(5, _update(5, _GRID, _TRIS, np.where(_SECOND == 1, mb, ma)), materials=[ma, mb, mc])
  assert list(ids) == [ma, mb, mc] and len(set(ids.values())) == 3  # the empty sub-slot has its row
  with pytest.raises(ValueError, match="declared once"):
    b.add_dynamic_mesh(5, _update(5, _GRID, _TRIS, np.where(_SECOND == 1, mb, ma)), materials=[ma, mb])
  with pytest.raises(ValueError, match="hold the initial"):
    b.add_dynamic_mesh(
      6, _update(6, _GRID, _TRIS, np.where(_SECOND == 1, mb, ma)), materials=[ma, mb], capacity=MeshCapacity(4, (8, 8))
    )
  host = b.build()
  hm = host.meshes
  rows = [int(hm.tri_num[ids[m]]) for m in (ma, mb, mc)]
  assert rows == [4, 4, 0]


# Upload layout ------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_upload_places_the_writable_segments_after_the_static_rows(device):
  gpu = rw.upload(_scene(xforms=(_IDENTITY, _MIRROR)), device)
  writable = gpu.meshes.writable
  assert writable is not None
  (asset,) = writable.assets
  assert len(asset.copies) == 2 and asset.copies[1].mirrored
  assert writable.tail == {"vert": 3, "face": 1, "normal": 0, "uv": 0, "color": 0,
                           "tangent": 0, "object_normal": 0, "undisplaced": 0}
  vertadr, faceadr = host_copy(gpu.meshes.vertadr), host_copy(gpu.meshes.faceadr)
  first, mirrored = asset.copies
  assert [int(faceadr[m]) for m in first.rows] == [1, 25] and int(vertadr[first.rows[0]]) == 3
  vert = host_copy(gpu.meshes.vert)
  copy = vert[int(vertadr[mirrored.rows[0]]) :][:9]
  np.testing.assert_allclose(copy, _GRID @ mirrored.shape.T.astype(np.float32), rtol=1e-6)
  face = host_copy(gpu.meshes.face)
  own = face[int(faceadr[first.rows[0]]) :][:4]
  flipped = face[int(faceadr[mirrored.rows[0]]) :][:4]
  np.testing.assert_array_equal(flipped, own[:, [0, 2, 1]])  # the mirror's winding reversed


# Registry -----------------------------------------------------------------------------------------


@pytest.mark.parametrize("device", _DEVICES)
def test_moving_points_refits_and_swapping_a_diagonal_rebuilds_its_sub_slot_only(device):
  gpu = rw.upload(_scene(), device)
  reg = _registry(gpu)
  try:
    built = reg.stats["builds"]
    for f in range(3):
      reg.update([_update(0, _GRID + np.array([0.0, 0.0, 0.1 * f], np.float32))], frame=f, sample=0)
    assert reg.stats["builds"] == built and reg.stats["refits"] == 2 * 2  # two changed frames, two sub-slots
    gens = [s.generation for s in reg._slots]  # noqa: SLF001
    swapped = _TRIS.copy()
    swapped[0], swapped[1] = [0, 1, 3], [1, 4, 3]  # quad 0 (sub-slot 0) cut along its other diagonal
    relaid, dirty = reg.update([_update(0, _GRID, swapped, _SECOND)], frame=3, sample=0)
    assert not relaid and dirty
    assert [s.generation - g for s, g in zip(reg._slots, gens, strict=True)] == [1, 0]  # noqa: SLF001
    face = host_copy(gpu.meshes.face)
    fb = int(host_copy(gpu.meshes.faceadr)[reg._slots[0].row])  # noqa: SLF001
    np.testing.assert_array_equal(face[fb : fb + 4], swapped[_SECOND == 0])
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_capacity_beyond_its_declaration_fails_before_writing(device):
  gpu = rw.upload(_scene(capacity=MeshCapacity(9, (4, 4))), device)
  reg = _registry(gpu)
  try:
    before = host_copy(gpu.meshes.vert).copy()
    more = np.concatenate([_TRIS, [[0, 2, 8]]])
    with pytest.raises(
      ValueError, match=r"frame 7, sample 2: asset 0 triangles of material 1: declared capacity 4, the update gives 5"
    ):
      reg.update([_update(0, _GRID + 1.0, more, np.r_[_SECOND, 1])], frame=7, sample=2)
    np.testing.assert_array_equal(host_copy(gpu.meshes.vert), before)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_undeclared_slots_grow_by_half_and_keep_their_geometry(device):
  gpu = rw.upload(_scene(capacity=None), device)
  reg = _registry(gpu)
  try:
    assert reg.mode == "grow"
    rng = np.random.default_rng(0)
    for frame, ntri in enumerate((10, 30, 30, 100_000 // 50)):
      points = rng.random((ntri + 2, 3)).astype(np.float32)
      tris = rng.integers(0, ntri + 2, (ntri, 3)).astype(np.int32)
      part = (np.arange(ntri) % 2).astype(np.int32)
      before = reg._layout.fcap.copy()  # noqa: SLF001
      relaid, _ = reg.update([_update(0, points, tris, part)], frame=frame, sample=0)
      fcap = reg._layout.fcap  # noqa: SLF001
      counts = np.bincount(part, minlength=2)
      assert np.all(fcap >= counts) and relaid == bool(np.any(counts > before))
      if relaid:
        assert np.all(fcap == np.where(counts > before, np.maximum(counts, np.ceil(1.5 * before)), before))
      vb = int(host_copy(gpu.meshes.vertadr)[reg._slots[0].row])  # noqa: SLF001
      np.testing.assert_array_equal(host_copy(gpu.meshes.vert)[vb : vb + len(points)], points)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_tangents_and_growth_without_static_corner_values(device):
  # The scene's only mesh is writable: the tables keep no static normal rows.
  b = rw.SceneBuilder()
  ma, mb = _materials(b, anisotropy=0.8)
  ids = b.add_dynamic_mesh(0, _update(0, _GRID, _TRIS, _SECOND, normals=_NORMALS, uv0=_UV), materials=[ma, mb])
  for m, mesh in ids.items():
    b.add_instance("mesh", mesh=mesh, material=m, path=f"d00_m{m}")
  gpu = rw.upload(b.build(), device)
  reg = _registry(gpu)
  try:
    tangents = reg.bind_tangents(_tangent_table(gpu))
    assert tangents.shape[0] == gpu.meshes.normal.shape[0]
    tris = np.concatenate([_TRIS, _TRIS[:, ::-1]])
    part = np.r_[_SECOND, _SECOND]
    normals, uv = np.concatenate([_NORMALS, -_NORMALS]), np.concatenate([_UV, _UV[:, ::-1]])
    relaid, _ = reg.update([_update(0, _GRID, tris, part, normals=normals, uv0=uv)], frame=1, sample=0)
    assert relaid and reg.bind_tangents(tangents).shape[0] == gpu.meshes.normal.shape[0]
  finally:
    reg.close()


# Corner values derived from the geometry ---------------------------------------------------------

# The grid with its centre raised (the quads around it bend); quad 0 cut along its other diagonal.
_RAISED = _GRID + np.array([0.0, 0.0, 0.6], np.float32) * (np.arange(9) == 4)[:, None]
_SWAPPED = np.concatenate([[[0, 1, 3], [1, 4, 3]], _TRIS[2:]]).astype(np.int32)
# Every triangle's corners at UV (0, 0), (1, 0), (0, 1): its tangent along its first edge.
_EDGE_UV = np.tile(np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], np.float32), (8, 1, 1))
_STRETCH = np.c_[np.diag([1.0, 2.0, 0.5]), np.zeros(3)]  # not similar: a copy of its own
_FLAT = np.c_[np.diag([1.0, 1.0, 0.0]), [0.0, 0.0, 0.3]]  # singular: a flattened copy


def _corner_scene(initial: MeshUpdate, xforms: tuple[np.ndarray, ...], *, anisotropy: float = 0.0) -> rw.Scene:
  """Writable asset 0 of two materials from `initial`, one instance per sub-slot and transform."""
  b = rw.SceneBuilder()
  ma, mb = _materials(b, anisotropy=anisotropy)
  ids = b.add_dynamic_mesh(0, initial, materials=[ma, mb], capacity=_CAPACITY)
  for k, xf in enumerate(xforms):
    for m, mesh in ids.items():
      b.add_instance("mesh", mesh=mesh, material=m, xform=xf, path=f"d0{k}_m{m}")
  return b.build()


def _corner_registry(
  initial: MeshUpdate, xforms: tuple[np.ndarray, ...], device: str, *, tangents: bool = True
) -> DynamicMeshes:
  """A registry of `_corner_scene` with its tangent table bound, of anisotropic materials
  (`tangents`) or not (an empty table: no tangents kept)."""
  gpu = rw.upload(_corner_scene(initial, xforms, anisotropy=0.8 if tangents else 0.0), device)
  reg = _registry(gpu)
  reg.bind_tangents(_tangent_table(gpu))
  return reg


def _slot_rows(reg: DynamicMeshes) -> list[dict[str, np.ndarray]]:
  """Each uploaded sub-slot as the device holds it: triangles, inverse, UV ranges (but an empty
  one's, never read) and the packed rows of every corner attribute and of the tangents (copies: a
  CPU host copy aliases the array)."""
  meshes, lay = reg.meshes, reg._layout  # noqa: SLF001
  pools = {"normals": meshes.normal, "uv0": meshes.texcoord, "uv1": meshes.texcoord, "colors": meshes.color}
  host = {name: host_copy(pool).copy() for name, pool in pools.items()}
  if reg._tangents is not None:  # noqa: SLF001
    host["tangents"] = host_copy(reg._tangents).copy()  # noqa: SLF001
  face = host_copy(meshes.face).copy()
  out = []
  for k, slot in enumerate(reg._slots):  # noqa: SLF001
    if slot.row < 0:
      continue
    t, fb = len(slot.triangles), int(lay.face[k])
    rows = {"triangles": face[fb : fb + t], "inverse": slot.inverse.copy()}
    if t:
      rows["uv_range"], rows["uv1_range"] = slot.uv_range.copy(), slot.uv1_range.copy()
    for name in host:
      base = int(lay.corner["normals" if name == "tangents" else name][k])
      if base >= 0:
        rows[name] = host[name][base : base + 3 * t]
    out.append(rows)
  return out


def _assert_rows_of_a_fresh_bake(
  reg: DynamicMeshes, update: MeshUpdate, xforms: tuple[np.ndarray, ...], device: str, *, tangents: bool = True
) -> None:
  """The registry's rows equal those of a registry made from scratch with `update` as its first
  frame (every value baked from the geometry)."""
  fresh = _corner_registry(update, xforms, device, tangents=tangents)
  try:
    _assert_same_rows(reg, fresh)
  finally:
    fresh.close()


def _assert_same_rows(reg: DynamicMeshes, want: DynamicMeshes) -> None:
  """Every uploaded sub-slot of `reg` holds the rows of `want`'s (`_slot_rows`)."""
  got, ref = _slot_rows(reg), _slot_rows(want)
  assert len(got) == len(ref)
  for k, (g, w) in enumerate(zip(got, ref, strict=True)):
    assert g.keys() == w.keys()
    for name in w:
      np.testing.assert_array_equal(g[name], w[name], err_msg=f"slot {k} {name}")


@pytest.mark.parametrize("device", _DEVICES)
def test_a_new_cut_with_the_same_corner_values_rewrites_the_tangents(device):
  # The corner values and grouping stay; the second triangle's first edge turns from (1, 1, 0.6) to
  # (0, 1, 0.6): its tangents follow.
  first = _update(0, _RAISED, _TRIS, _SECOND, normals=_NORMALS, uv0=_EDGE_UV)
  reg = _corner_registry(first, (_IDENTITY, _MIRROR), device)
  try:
    before = _slot_rows(reg)
    cut = _update(0, _RAISED, _SWAPPED, _SECOND, normals=_NORMALS, uv0=_EDGE_UV)
    reg.update([cut], frame=1, sample=0)
    after = _slot_rows(reg)
    for copy in (0, 2):  # sub-slot 0 of each copy
      assert not np.array_equal(after[copy]["tangents"][3:6], before[copy]["tangents"][3:6])
      np.testing.assert_array_equal(after[copy]["normals"], before[copy]["normals"])
    _assert_rows_of_a_fresh_bake(reg, cut, (_IDENTITY, _MIRROR), device)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_stretched_copies_take_the_normals_their_stretch_zeroes_from_the_current_faces(device):
  # Zero corner normals stay zero under any stretch: a stretched copy's are its triangles' own,
  # changed by a new cut or by moving points although the given values stay.
  normals = _NORMALS * (np.arange(8) % 2 == 0)[:, None, None]
  xforms = (_IDENTITY, _STRETCH, _FLAT)
  first = _update(0, _RAISED, _TRIS, _SECOND, normals=normals, uv0=_UV)
  reg = _corner_registry(first, xforms, device)
  try:
    cut = _update(0, _RAISED, _SWAPPED, _SECOND, normals=normals, uv0=_UV)
    reg.update([cut], frame=1, sample=0)
    _assert_rows_of_a_fresh_bake(reg, cut, xforms, device)
    moved = _RAISED * np.array([1.0, 1.0, -1.5], np.float32)
    reg.update([_update(0, moved)], frame=2, sample=0)
    _assert_rows_of_a_fresh_bake(reg, _update(0, moved, _SWAPPED, _SECOND, normals=normals, uv0=_UV), xforms, device)
  finally:
    reg.close()


_ALL = frozenset({"normals", "uv0", "uv1", "colors"})


@pytest.mark.parametrize(
  ("change", "whole", "transformed", "has_tangents", "plan"),
  [
    (Change(False, False, frozenset()), True, False, True, (_ALL, _ALL, True)),
    (Change(False, False, frozenset()), False, True, True, (frozenset(), frozenset(), False)),
    (Change(True, False, frozenset()), False, False, False, (frozenset(), frozenset(), False)),
    (Change(True, False, frozenset()), False, False, True, (frozenset(), {"normals", "uv0"}, True)),
    (Change(False, True, frozenset()), False, False, True, (frozenset(), {"normals", "uv0"}, True)),
    (Change(False, True, frozenset()), False, True, False, ({"normals"}, {"normals"}, False)),
    (Change(True, False, frozenset()), False, True, True, ({"normals"}, {"normals", "uv0"}, True)),
    (Change(False, False, frozenset({"uv0"})), False, False, True, ({"uv0"}, {"normals", "uv0"}, True)),
    (Change(False, False, frozenset({"uv1", "colors"})), False, True, True, ({"uv1", "colors"}, {"uv1", "colors"}, False)),
  ],
)
def test_corner_plan_bakes_what_an_update_changes(change, whole, transformed, has_tangents, plan):
  got = corner_plan(change, whole=whole, transformed=transformed, attributes=_ALL, has_tangents=has_tangents)
  assert got == plan
  # Without first-set UVs no tangents: nothing read for them.
  write, read, tangent = corner_plan(
    change, whole=whole, transformed=transformed, attributes=_ALL - {"uv0"}, has_tangents=has_tangents
  )
  assert not tangent and read == write


def _spy(monkeypatch: pytest.MonkeyPatch) -> dict[str, list | collections.Counter]:
  """What a registry's updates bake (per `bake_parts` call: whether its copy is unstretched, the
  attributes it bakes), pack (function -> calls) and send of the corner values (pool -> bytes)."""
  seen: dict[str, list | collections.Counter] = {"baked": [], "packed": collections.Counter(), "sent": collections.Counter()}
  bake_parts = dynamic_meshes.bake_parts

  def baking(geo: object, shape: np.ndarray, positions: np.ndarray, **kwargs: object) -> list:
    parts = bake_parts(geo, shape, positions, **kwargs)  # type: ignore[arg-type]
    seen["baked"].append((bool(np.array_equal(shape, np.eye(3))), frozenset().union(*(p.corners for p in parts))))  # type: ignore[union-attr]
    return parts

  monkeypatch.setattr(dynamic_meshes, "bake_parts", baking)
  for name in ("pack_normals_host", "pack_uvs_host", "pack_tangents_host"):
    pack = getattr(octahedral, name)
    monkeypatch.setattr(octahedral, name, lambda *a, _n=name, _f=pack: seen["packed"].update([_n]) or _f(*a))  # type: ignore[union-attr]
  send = DynamicMeshes._send  # noqa: SLF001

  def sending(self: DynamicMeshes, dest: wp.array, offset: int, values: np.ndarray) -> None:
    pools = {"normal": self.meshes.normal, "uv": self.meshes.texcoord, "color": self.meshes.color, "tangent": self._tangents}  # noqa: SLF001
    name = next((n for n, pool in pools.items() if pool is dest), None)
    if name is not None and len(values):
      seen["sent"].update({name: values.nbytes})  # type: ignore[union-attr]
    send(self, dest, offset, values)

  monkeypatch.setattr(DynamicMeshes, "_send", sending)
  return seen


@pytest.mark.parametrize("device", _DEVICES)
def test_a_new_cut_of_an_unstretched_copy_bakes_no_corner_values(monkeypatch, device):
  attrs = {"normals": _NORMALS, "uv0": _UV, "colors": np.ones((8, 3, 4), np.float32)}
  reg = _corner_registry(_update(0, _GRID, _TRIS, _SECOND, **attrs), (_IDENTITY,), device, tangents=False)
  try:
    seen = _spy(monkeypatch)
    built = reg.stats["builds"]
    cut = _update(0, _GRID, _SWAPPED, _SECOND, **{name: values.copy() for name, values in attrs.items()})
    reg.update([cut], frame=1, sample=0)
    assert reg.stats["builds"] - built == 1  # sub-slot 0's BLAS
    assert seen["baked"] == [(True, frozenset())]  # its triangles alone
    assert not seen["packed"] and not seen["sent"]
    _assert_rows_of_a_fresh_bake(reg, cut, (_IDENTITY,), device, tangents=False)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_updates_bake_only_the_corner_values_they_change(monkeypatch, device):
  # An unstretched copy, a mirror, a stretch and a flattening one, all four attributes, tangents.
  xforms = (_IDENTITY, _MIRROR, _STRETCH, _FLAT)
  rng = np.random.default_rng(1)
  geo: dict[str, np.ndarray] = {
    "triangles": _TRIS,
    "material": _SECOND,
    "normals": _NORMALS * (np.arange(8) % 3 != 0)[:, None, None],
    "uv0": _EDGE_UV,
    "uv1": _UV,
    "colors": rng.random((8, 3, 4)).astype(np.float32),
  }
  points = _RAISED
  reg = _corner_registry(MeshUpdate(0, points, **geo), xforms, device)
  empty = {"triangles": np.zeros((0, 3), np.int32), "material": np.zeros(0, np.int32)}
  empty.update({n: np.zeros((0, 3, w), np.float32) for n, w in (("normals", 3), ("uv0", 2), ("uv1", 2), ("colors", 4))})
  cut = {"triangles": _SWAPPED, "material": _SECOND}
  regrouped = {"triangles": _SWAPPED, "material": 1 - _SECOND}
  inputs = frozenset({"normals", "uv0"})
  # (points, what the frame gives, attributes baked by the unstretched / transformed copies (None:
  # no bake), what it packs, the pools it sends to)
  steps = [
    (points * 1.3, {}, inputs, inputs, {"normals", "tangents"}, {"normal", "tangent"}),
    (points * 1.3, {**cut, **{n: geo[n] for n in _ALL}}, inputs, inputs, {"normals", "tangents"}, {"normal", "tangent"}),
    (points * 1.3, {"colors": geo["colors"][::-1].copy()}, {"colors"}, {"colors"}, set(), {"color"}),
    (points * 1.3, {"uv1": _UV + 0.25}, {"uv1"}, {"uv1"}, {"uvs"}, {"uv"}),
    (points * 1.3, {"uv0": _EDGE_UV[:, ::-1].copy()}, inputs, inputs, {"uvs", "tangents"}, {"uv", "tangent"}),
    (points * 1.3, lambda: {n: geo[n].copy() for n in _ALL}, None, None, set(), set()),  # new arrays of the same values
    (
      points * 1.3,
      {**regrouped, **{n: geo[n] for n in _ALL}},
      _ALL,
      _ALL,
      {"normals", "uvs", "tangents"},
      {"normal", "uv", "color", "tangent"},
    ),
    (np.zeros((0, 3), np.float32), empty, _ALL, _ALL, {"normals", "tangents"}, set()),
    (
      points,
      {**cut, **{n: geo[n] for n in _ALL}},
      _ALL,
      _ALL,
      {"normals", "uvs", "tangents"},
      {"normal", "uv", "color", "tangent"},
    ),
  ]
  try:
    seen = _spy(monkeypatch)
    for frame, (p, given, unstretched, transformed, packed, sent) in enumerate(steps):
      for record in seen.values():
        record.clear()
      if callable(given):
        given = given()
      reg.update([MeshUpdate(0, p, **given)], frame=frame, sample=0)
      geo.update(given)
      want = {
        (identity, frozenset(names)) for identity, names in ((True, unstretched), (False, transformed)) if names is not None
      }
      assert set(seen["baked"]) == want, f"frame {frame}"
      assert {name.removeprefix("pack_").removesuffix("_host") for name in seen["packed"]} == packed, f"frame {frame}"
      assert set(seen["sent"]) == sent, f"frame {frame}"
      _assert_rows_of_a_fresh_bake(reg, MeshUpdate(0, p, **geo), xforms, device)
  finally:
    reg.close()


# Sub-slots declared empty ------------------------------------------------------------------------

_WIDTHS = {"normals": 3, "uv0": 2, "uv1": 2, "colors": 4}
# The first frame of an asset declared empty: the grid with tilted normals and both UV sets.
_SHEET = {
  "normals": np.tile(np.array([0.0, 0.6, 0.8], np.float32), (8, 3, 1)),
  "uv0": _EDGE_UV,
  "uv1": _UV,
}
# (attributes the asset declares, specular anisotropy of its material)
_EMPTY_SLOTS = [
  (("normals",), 0.0),
  (("normals", "uv0"), 0.8),
  (("normals", "uv0", "uv1"), 0.0),
  (("normals", "uv0", "uv1"), 0.8),
]


def _slot_scene(initial: MeshUpdate, *, anisotropy: float) -> rw.Scene:
  """A static triangle with corner normals and writable asset 0 of one material from `initial`."""
  b = rw.SceneBuilder()
  ma, _ = _materials(b, anisotropy=anisotropy)
  floor = np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32)
  normals = {"normals": np.tile(np.array([0.0, 0.0, 1.0], np.float32), (3, 1)), "normal_idx": np.arange(3)[None]}
  b.add_instance("mesh", mesh=b.add_mesh(floor, np.array([[0, 1, 2]], np.int32), **normals), material=ma, path="floor")
  ids = b.add_dynamic_mesh(0, initial, materials=[ma], capacity=MeshCapacity(32, (24,)))
  b.add_instance("mesh", mesh=ids[ma], material=ma, path=f"d00_m{ma}")
  return b.build()


def _declared_empty(names: tuple[str, ...]) -> MeshUpdate:
  """An empty first frame of an asset carrying `names`."""
  corners = {n: np.zeros((0, 3, _WIDTHS[n]), np.float32) for n in names}
  return MeshUpdate(0, np.zeros((0, 3), np.float32), triangles=np.zeros((0, 3), np.int32), **corners)


def _sheet(names: tuple[str, ...]) -> MeshUpdate:
  """The sheet with the attributes `names`."""
  return MeshUpdate(0, _GRID, triangles=_TRIS, **{n: _SHEET[n] for n in names})


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("names", "anisotropy"), _EMPTY_SLOTS)
def test_a_slot_declared_empty_beside_static_normals_takes_its_first_frame(device, names, anisotropy):
  # The scene's static normal rows precede the writable ones; without anisotropy the Renderer's
  # tangent table is empty and stays so, with it the scene's table spans the normal pool.
  gpu = rw.upload(_slot_scene(_declared_empty(names), anisotropy=anisotropy), device)
  reg = _registry(gpu)
  try:
    table = _tangent_table(gpu)
    static = host_copy(table).copy()
    assert reg.bind_tangents(table) is table
    assert (reg._tangents is None) == (not anisotropy)  # noqa: SLF001
    reg.update([_sheet(names)], frame=1, sample=0)
    tail = gpu.meshes.writable.tail["normal"]  # type: ignore[union-attr]
    np.testing.assert_array_equal(host_copy(table)[:tail], static[:tail])
    fresh_gpu = rw.upload(_slot_scene(_sheet(names), anisotropy=anisotropy), device)
    fresh = _registry(fresh_gpu)
    try:
      fresh.bind_tangents(_tangent_table(fresh_gpu))
      _assert_same_rows(reg, fresh)
    finally:
      fresh.close()
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_compact_mode_packs_to_the_peak_and_never_grows(device):
  gpu = rw.upload(_scene(capacity=MeshCapacity(1000, (1000, 1000)), assets=2), device)
  with pytest.raises(ValueError, match="dynamic_mesh_peak"):
    _registry(gpu, budget=200_000)
  peak = MeshPeak(vertices=18, triangles=17, normal_corners=0, uv0_corners=0, uv1_corners=0, color_corners=0)
  reg = _registry(gpu, budget=200_000, peak=peak)
  try:
    assert reg.mode == "compact"
    size = gpu.meshes.vert.shape[0]
    # A and B take turns at the peak: each frame packed again in pools of the peak's size.
    for frame in range(4):
      big, small = (0, 1) if frame % 2 else (1, 0)
      more = np.concatenate([_TRIS, [[0, 2, 8]]])
      reg.update([_update(big, _GRID, more, np.r_[_SECOND, 0]), _update(small, _GRID, _TRIS, _SECOND)], frame=frame, sample=0)
      assert gpu.meshes.vert.shape[0] == size
    with pytest.raises(ValueError, match=r"MeshPeak.triangles: declared 17, the writable meshes hold 18"):
      reg.update([_update(1, _GRID, np.concatenate([_TRIS, [[0, 2, 8]]]), np.r_[_SECOND, 0])], frame=9, sample=1)
    with pytest.raises(ValueError, match="compact pools"):
      _registry(rw.upload(_scene(capacity=MeshCapacity(1000, (1000, 1000)), assets=2), device), budget=1000, peak=peak)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_one_writer_per_scene(device):
  gpu = rw.upload(_scene(), device)
  first = _registry(gpu)
  with pytest.raises(ValueError, match="another open Renderer"):
    _registry(gpu)
  other = _registry(rw.upload(_scene(), device))  # an independent upload has its own pools
  other.close()
  first.close()
  _registry(gpu).close()  # free again once closed


# Contact AO round flags ---------------------------------------------------------------------------


def _ball(n: int = 6) -> tuple[np.ndarray, np.ndarray]:
  """A UV sphere of radius 0.5 (points, triangles): a round mesh to the contact AO."""
  t, p = np.meshgrid(np.pi * np.arange(1, n) / n, np.pi * np.arange(2 * n) / n, indexing="ij")
  ring = 0.5 * np.stack([np.sin(t) * np.cos(p), np.sin(t) * np.sin(p), np.cos(t)], axis=-1).reshape(-1, 3)
  points = np.concatenate([[[0.0, 0.0, 0.5], [0.0, 0.0, -0.5]], ring]).astype(np.float32)

  def at(i: int, j: int) -> int:
    return 2 + i * 2 * n + j % (2 * n)

  tris = [(0, at(0, j), at(0, j + 1)) for j in range(2 * n)] + [(1, at(n - 2, j + 1), at(n - 2, j)) for j in range(2 * n)]
  for i in range(n - 2):
    for j in range(2 * n):
      tris += [(at(i, j), at(i + 1, j), at(i, j + 1)), (at(i, j + 1), at(i + 1, j), at(i + 1, j + 1))]
  return points, np.asarray(tris, np.int32)


def _cornered(c: float) -> tuple[np.ndarray, np.ndarray]:
  """The ball and a vertex at c times each corner of its box (1: the ball's box, a box to the
  contact AO; their mean distance to the corners over the half diagonal 1 - c: round up to 0.8)."""
  ball, tris = _ball()
  corners = 0.5 * c * np.array([[(k >> a & 1) * 2.0 - 1.0 for a in range(3)] for k in range(8)])
  n = len(ball)
  return np.concatenate([ball, corners]).astype(np.float32), np.r_[tris, [[n + k, 2, 3] for k in range(8)]].astype(np.int32)


def _round_scene(initial: MeshUpdate) -> rw.Scene:
  """A static triangle and writable asset 0 of two materials from `initial`, as it is and stretched
  (a copy of its own)."""
  b = rw.SceneBuilder()
  ma, mb = _materials(b)
  floor = b.add_mesh(np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=floor, material=ma, path="floor")
  ids = b.add_dynamic_mesh(0, initial, materials=[ma, mb], capacity=MeshCapacity(1000, (1000, 1000)))
  for k, xf in enumerate((_IDENTITY, _STRETCH)):
    for m, mesh in ids.items():
      b.add_instance("mesh", mesh=mesh, material=m, xform=xf, path=f"d0{k}_m{m}")
  return b.build()


def _cpu_round(gpu: rw.GpuScene) -> tuple[list[int], np.ndarray]:
  """The writable rows and their round flags as `contact.round_meshes` gives their points (0
  without triangles)."""
  meshes = gpu.meshes
  rows = [row for asset in meshes.writable.assets for copy in asset.copies for row in copy.rows]  # type: ignore[union-attr]
  return rows, np.array([contact.round_meshes([meshes.points[r]])[0] if len(meshes.faces[r]) else 0 for r in rows])


_NOTHING = MeshUpdate(0, np.zeros((0, 3), np.float32), triangles=np.zeros((0, 3), np.int32), material=np.zeros(0, np.int32))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("compact", [False, True])
def test_writable_rows_take_the_round_class_of_their_copies(device, compact):
  ball, tris = _ball()
  one = np.ones(len(tris), np.int32)
  half = (np.arange(len(tris)) % 2).astype(np.int32)
  corner = np.r_[half, np.zeros(8, np.int32)]
  # (what, update, (copies classified, rows written))
  steps = [
    ("a ball", _update(0, ball, tris, half), (2, 4)),
    ("a vertex at each corner of the same box", _update(0, *_cornered(1.0), corner), (2, 4)),
    ("the ball again", _update(0, ball, tris, half), (2, 4)),
    ("round, just", _update(0, *_cornered(0.79), corner), (2, 4)),
    ("a box, just", _update(0, *_cornered(0.81), corner), (2, 4)),
    ("flat", _update(0, ball * np.float32((1, 1, 0)), tris, half), (2, 4)),
    ("nothing", _NOTHING, (2, 4)),
    ("the ball from nothing", _update(0, ball, tris, half), (2, 4)),
    ("all of it on one material", _update(0, ball, tris, one), (0, 2)),
    ("a new cut", _update(0, ball, tris[::-1].copy(), one), (0, 0)),
    ("the same content", _update(0, ball.copy(), tris[::-1].copy(), one), (0, 0)),
    ("both materials again", _update(0, ball, tris, half), (0, 2)),
  ]
  gpu = rw.upload(_round_scene(_NOTHING), device)
  peak = MeshPeak(vertices=140, triangles=256, normal_corners=0, uv0_corners=0, uv1_corners=0, color_corners=0)
  reg = _registry(gpu, budget=200_000, peak=peak) if compact else _registry(gpu)
  try:
    assert reg.mode == ("compact" if compact else "fixed")
    mesh_round = wp.zeros(len(gpu.meshes.points), dtype=int, device=device)
    work = reg.take_shapes(every=True)
    assert len(work.copies) == 0 and len(work.rows) == 4  # no copy has vertices
    flags = contact.WritableRound(work, gpu.device)
    flags.write(work, gpu.meshes.vert, mesh_round)
    for frame, (what, update, writes) in enumerate(steps, 1):
      reg.update([update], frame=frame, sample=0)
      work = reg.take_shapes()
      assert (len(work.copies), len(work.rows)) == writes, what
      flags.write(work, gpu.meshes.vert, mesh_round)
      rows, want = _cpu_round(gpu)
      np.testing.assert_array_equal(host_copy(mesh_round)[rows], want, err_msg=what)
      if what in ("a ball", "the ball again", "round, just"):
        assert want.all(), what
      if what in ("a vertex at each corner of the same box", "a box, just", "flat", "nothing"):
        assert not want.any(), what
    reg.stop_shapes()  # its reader gone: nothing logged
    reg.update([_update(0, ball * 1.5, tris, half)], frame=99, sample=0)
    assert reg._shapes is None  # noqa: SLF001
  finally:
    reg.close()


# Renders against a static rebuild -----------------------------------------------------------------

_OUTPUTS = ("depth", "seg", "normal")


def _renderer(gpu: rw.GpuScene) -> rw.Renderer:
  """A small depth / seg / normal renderer looking down at the grids."""
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of(*_OUTPUTS),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(48, 32), settings=settings)
  r.camera_pose.assign(np.array([[[0.3, 0.2, 4.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
  return r


def _frame(r: rw.Renderer) -> dict[str, np.ndarray]:
  """One render's outputs, seg as instance paths."""
  r.render()
  out = {name: getattr(r.outputs, name).numpy().copy() for name in _OUTPUTS}
  names = r.scene.instance_names
  out["seg"] = np.vectorize(lambda i: names[i] if i >= 0 else "")(out["seg"])
  return out


def _assert_same(got: dict[str, np.ndarray], want: dict[str, np.ndarray], what: str) -> None:
  """Equal hits (seg), depth and normals."""
  np.testing.assert_array_equal(got["seg"], want["seg"], err_msg=what)
  hit = want["seg"] != ""
  np.testing.assert_allclose(got["depth"][hit], want["depth"][hit], rtol=1e-5, atol=1e-5, err_msg=what)
  np.testing.assert_allclose(got["normal"][hit], want["normal"][hit], atol=1e-3, err_msg=what)


def _check(
  frames: list[tuple[int, list[MeshUpdate], list[tuple[np.ndarray, np.ndarray, np.ndarray]]]], device: str, **scene: object
) -> None:
  """Renders each frame's updates and the static scene of the geometry they leave; equal."""
  xforms = scene.get("xforms", (_IDENTITY,))
  r = _renderer(rw.upload(_scene(**scene), device))  # type: ignore[arg-type]
  try:
    for frame, updates, geometry in frames:
      r.update_meshes(updates, frame=frame)
      ref = _renderer(rw.upload(_static(geometry, xforms=xforms), device))  # type: ignore[arg-type]
      try:
        _assert_same(_frame(r), _frame(ref), f"frame {frame}")
      finally:
        ref.close()
  finally:
    r.close()


@pytest.mark.slow  # CPU kernels for two scenes (~1 min)
@pytest.mark.parametrize("device", _DEVICES)
def test_renders_match_a_static_rebuild(device):
  raised = _GRID.copy()
  raised[4, 2] = 0.6
  swapped = _TRIS.copy()
  swapped[0], swapped[1] = [0, 1, 3], [1, 4, 3]
  grown = np.concatenate([raised * 1.7, [[0.0, 0.0, 1.2]]]).astype(np.float32)
  extra = np.concatenate([swapped, [[0, 1, 9]]]).astype(np.int32)
  frames = [
    (1, [_update(0, raised)], [(raised, _TRIS, _SECOND)]),  # deformed
    (2, [_update(0, raised, swapped, _SECOND)], [(raised, swapped, _SECOND)]),  # a diagonal swapped
    (3, [_update(0, raised, swapped, 1 - _SECOND)], [(raised, swapped, 1 - _SECOND)]),  # materials swapped
    (9, [_update(0, grown, extra, np.r_[_SECOND, 1])], [(grown, extra, np.r_[_SECOND, 1])]),  # beyond its box, out of order
    (
      4,
      [_update(0, np.zeros((0, 3)), np.zeros((0, 3), np.int32), np.zeros(0))],
      [(np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros(0, np.int32))],
    ),
    (5, [_update(0, raised, swapped, _SECOND)], [(raised, swapped, _SECOND)]),  # back from empty
  ]
  _check(frames, device, xforms=(_IDENTITY, _MIRROR))


@pytest.mark.slow  # CPU kernels of the layered lobes for twelve renderers (minutes)
@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(("names", "anisotropy"), _EMPTY_SLOTS)
def test_a_slot_declared_empty_renders_its_first_frame_as_an_upload_of_it(device, names, anisotropy):
  settings = rw.RenderSettings.balanced(
    **{
      "outputs": rw.Outputs.of("hdr", *_OUTPUTS),
      "performance.traversal": "software",
      "gi.enabled": False,
      "environment.enabled": False,
    }
  )
  lights = rw.Lighting([rw.Light.point((0.5, 0.3, 2.5))])

  def render(scene: rw.Scene, updates: list[MeshUpdate]) -> dict[str, np.ndarray]:
    r = rw.Renderer(
      rw.upload(scene.with_lighting(lights), device),
      nworld=1,
      cameras=[rw.CameraSpec(fovy=60.0)],
      resolution=(48, 32),
      settings=settings,
    )
    try:
      r.camera_pose.assign(np.array([[[0.3, 0.2, 4.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      if updates:
        r.update_meshes(updates, frame=0)
      out = _frame(r)
      out["hdr"] = r.outputs.hdr.numpy().copy()
      return out
    finally:
      r.close()

  frame = _sheet(names)
  got = render(_slot_scene(_declared_empty(names), anisotropy=anisotropy), [frame])
  what = f"{names}, anisotropy {anisotropy}"
  # The same declaration uploaded with the sheet from the start: the same image.
  uploaded = render(_slot_scene(frame, anisotropy=anisotropy), [])
  _assert_same(got, uploaded, what)
  np.testing.assert_array_equal(got["hdr"], uploaded["hdr"], err_msg=what)
  # The sheet as a static mesh (one value per corner): the same hits, depths and normals (its
  # shading differs by the contact occlusion of per-world instances alone).
  b = rw.SceneBuilder()
  ma, _ = _materials(b, anisotropy=anisotropy)
  floor = np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32)
  normals = {"normals": np.tile(np.array([0.0, 0.0, 1.0], np.float32), (3, 1)), "normal_idx": np.arange(3)[None]}
  b.add_instance("mesh", mesh=b.add_mesh(floor, np.array([[0, 1, 2]], np.int32), **normals), material=ma, path="floor")
  corners = np.arange(3 * len(_TRIS)).reshape(-1, 3)
  pools = {"normals": ("normals", "normal_idx"), "uv0": ("uvs", "uv_idx"), "uv1": ("uvs1", "uv1_idx")}
  attrs = {}
  for n in names:
    pool, index = pools[n]
    attrs[pool], attrs[index] = _SHEET[n].reshape(-1, _WIDTHS[n]), corners
  b.add_instance("mesh", mesh=b.add_mesh(_GRID, _TRIS, **attrs), material=ma, path=f"d00_m{ma}")
  _assert_same(got, render(b.build(), []), what)


@pytest.mark.slow  # CPU kernels for three renderers (~1 min)
@pytest.mark.parametrize("device", _DEVICES)
def test_a_ball_written_into_an_empty_slot_occludes_as_one_declared_with_it(device):
  settings = rw.RenderSettings.balanced(
    **{
      "outputs": rw.Outputs.of("hdr", "rgb", "depth"),
      "performance.traversal": "software",
      "gi.enabled": False,
      "environment.enabled": False,
    }
  )
  ball, tris = _ball()

  def render(initial: MeshUpdate, updates: list[MeshUpdate], ao: float) -> dict[str, np.ndarray]:
    b = rw.SceneBuilder()
    ma, _ = _materials(b)
    floor = np.array([[-3, -3, -0.55], [3, -3, -0.55], [0, 3, -0.55]], np.float32)
    b.add_instance("mesh", mesh=b.add_mesh(floor, np.array([[0, 1, 2]], np.int32)), material=ma, path="floor")
    ids = b.add_dynamic_mesh(0, initial, materials=[ma], capacity=MeshCapacity(100, (200,)))
    b.add_instance("mesh", mesh=ids[ma], material=ma, path=f"d00_m{ma}")
    scene = b.build().with_lighting(rw.Lighting([rw.Light.point((0.5, 0.3, 2.5))]))
    r = rw.Renderer(
      rw.upload(scene, device),
      nworld=1,
      cameras=[rw.CameraSpec(fovy=60.0)],
      resolution=(48, 32),
      settings=settings.replace({"lighting.contact_ao": ao}),
    )
    try:
      r.camera_pose.assign(np.array([[[0.3, 0.2, 4.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      if updates:
        r.update_meshes(updates, frame=0)
      r.render()
      out = {name: getattr(r.outputs, name).numpy().copy() for name in ("hdr", "rgb")}
      if ao:
        out["round"] = host_copy(r._proxies._round)[int(ids[ma])]  # noqa: SLF001
        out["kind"] = r._proxies.proxies.kind.numpy().copy()  # noqa: SLF001
      return out
    finally:
      r.close()

  shown = MeshUpdate(0, ball, triangles=tris)
  written = render(MeshUpdate(0, np.zeros((0, 3), np.float32), triangles=np.zeros((0, 3), np.int32)), [shown], 0.35)
  declared = render(shown, [], 0.35)
  assert written["round"] == declared["round"] == 1
  np.testing.assert_array_equal(written["kind"], declared["kind"])
  assert (declared["kind"] == contact.KIND_ELLIPSOID).all()
  for name in ("hdr", "rgb"):
    np.testing.assert_array_equal(written[name], declared[name], err_msg=name)
  # The occlusion acts: without it the floor beside the ball is lit otherwise.
  assert (render(shown, [], 0.0)["hdr"] != declared["hdr"]).any()


@pytest.mark.slow  # CPU kernels (~1 min)
@pytest.mark.parametrize("device", _DEVICES)
def test_assets_of_equal_content_keep_their_own_slots(device):
  moved = _GRID + np.array([0.0, 0.0, 0.4], np.float32)
  frames = [(1, [_update(1, moved)], [(_GRID, _TRIS, _SECOND), (moved, _TRIS, _SECOND)])]
  _check(frames, device, assets=2)


@pytest.mark.slow  # CPU kernels for three renderers (~1 min)
@pytest.mark.parametrize("device", _DEVICES)
def test_register_mesh_adds_an_asset_and_keeps_the_geometry(device):
  gpu = rw.upload(_scene(), device)
  r = _renderer(gpu)
  try:
    raised = _GRID + np.array([0.0, 0.0, 0.3], np.float32)
    r.update_meshes([_update(0, raised)], frame=1)
    ids = r.register_mesh(_update(7, _GRID * 0.4, _TRIS, None), materials=[0], owner=70, pose=np.eye(4, dtype=np.float32))
    assert list(ids) == [0]
    slots = r.mesh_manifest().slots
    assert [(s.asset, s.owner) for s in slots] == [(0, 0), (0, 0), (7, 70)]
    assert r.scene is not gpu and gpu.meshes.writer() is None
    got = _frame(r)
    b = rw.SceneBuilder()
    ma, mb = _materials(b)
    floor = b.add_mesh(np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32), np.array([[0, 1, 2]], np.int32))
    b.add_instance("mesh", mesh=floor, material=ma, path="floor")
    for j, m in enumerate((ma, mb)):
      b.add_instance("mesh", mesh=b.add_mesh(raised, _TRIS[_SECOND == j]), material=m, path=f"d00_m{m}")
    b.add_instance("mesh", mesh=b.add_mesh(_GRID * 0.4, _TRIS), material=ma, path="d70_m0")
    ref = _renderer(rw.upload(b.build(), device))
    try:
      _assert_same(got, _frame(ref), "after register_mesh")
    finally:
      ref.close()
  finally:
    r.close()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("grow", ["vertices", "faces"])
def test_register_mesh_adopts_the_final_geometry_once(device, grow, monkeypatch):
  # No image kernel is needed to inspect what the first image will read.
  monkeypatch.setattr(rw.Renderer, "_start_compiles", lambda self: None)
  with _renderer(rw.upload(_scene(capacity=None), device)) as r:
    points = np.concatenate([_GRID, _GRID]) if grow == "vertices" else _GRID.copy()
    part = _SECOND if grow == "vertices" else np.zeros(len(_TRIS), np.int32)
    r.update_meshes([_update(0, points, _TRIS, part)], frame=5)
    old = r._writable
    assert old.stats["relayouts"] == 1
    old_points, old_triangles = old._geometry[0].positions, old._geometry[0].triangles
    r.register_mesh(_update(7, _GRID, _TRIS, None), materials=[0], owner=70, pose=np.eye(4, dtype=np.float32))
    writer = r._writable
    assert writer.version == old.version + 1 and r._mesh_frame == 5
    assert writer._geometry[0].positions is old_points and writer._geometry[0].triangles is old_triangles
    ids = r._software.mesh_bvh_id
    assert any(ids is mirror.array for mirror in writer._ids)
    addresses = packed_lib._PACKED[ids][0]
    assert any(addresses is mirror.array for mirror in writer._addresses)
    built = 0
    live_ids, live_packed = ids.numpy(), addresses.numpy()
    for slot in writer._slots:
      assert slot.row >= 0
      assert live_ids[slot.row] == (writer._placeholder if slot.mesh is None else slot.mesh).id
      assert live_packed[slot.row] == (0 if slot.packed is None else slot.packed.host_addresses[0])
      built += slot.mesh is not None
    assert writer.stats["builds"] == built and writer.stats["updates"] == 1


@pytest.mark.slow  # CPU kernels (~1 min)
@pytest.mark.parametrize("device", _DEVICES)
def test_static_scenes_share_renderers_and_writable_ones_do_not(device):
  static = rw.upload(_static([(_GRID, _TRIS, _SECOND)]), device)
  a, b = _renderer(static), _renderer(static)
  a.close()
  b.close()
  gpu = rw.upload(_scene(), device)
  r = _renderer(gpu)
  with pytest.raises(ValueError, match="another open Renderer"):
    _renderer(gpu)
  r.close()
  _renderer(gpu).close()


def test_mesh_update_is_frozen():
  u = MeshUpdate(0, _GRID)
  with pytest.raises(dataclasses.FrozenInstanceError):
    u.asset = 1  # type: ignore[misc]
