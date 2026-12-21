"""Strand attributes of writable meshes (`MeshUpdate.strands`): validation, the scene's
declaration, and the registry's strand pools (`gpu_scene/dynamic_meshes.py`) per copy and
sub-slot."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.dynamic_meshes import DynamicMeshes
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.upload import writable as writable_upload
from raywarp.scene.model.mesh_update import MeshCapacity, MeshPeak, MeshUpdate, StrandAttributes

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]

# A 2 x 2 quad grid at z = 0 (9 vertices, 8 triangles), quads 0 and 2 of the first material.
_GRID = np.array([[x - 1.0, y - 1.0, 0.0] for y in range(3) for x in range(3)], np.float32)
_TRIS = np.array([[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4], [3, 4, 7], [3, 7, 6], [4, 5, 8], [4, 8, 7]], np.int32)
_PART = np.array([0, 0, 1, 1, 0, 0, 1, 1], np.int32)
_IDENTITY = np.c_[np.eye(3), np.zeros(3)]
_STRETCH = np.c_[np.diag([2.0, 1.0, -0.5]), [0.5, 0.0, 0.0]]  # non-uniform and mirrored: a copy of its own


def _strands(scale: float = 1.0, ntri: int = 8, nvert: int = 9) -> StrandAttributes:
  """Strand attributes of the grid: triangle t on strand t // 4, segment t % 4; vertex tangents
  along x, radii `scale` x 0.1 (i + 1), curve normals along z."""
  t = np.arange(ntri)
  tangent = np.c_[np.tile([1.0, 0.0, 0.0], (nvert, 1)), scale * 0.1 * (np.arange(nvert) + 1)]
  return StrandAttributes(np.c_[t // 4, t % 4], tangent, np.tile([0.0, 0.0, 1.0], (nvert, 1)))


def _scene(
  *, strands: bool = True, xforms: tuple[np.ndarray, ...] = (_IDENTITY,), capacity: MeshCapacity | None = None
) -> rw.Scene:
  """A static triangle and a writable two-material grid (with strand attributes), one instance per
  sub-slot and transform."""
  b = rw.SceneBuilder()
  ma = b.add_material(rw.Material(base_color=(1, 0, 0)))
  mb = b.add_material(rw.Material(base_color=(0, 1, 0)))
  floor = b.add_mesh(np.array([[-3, -3, -1], [3, -3, -1], [0, 3, -1]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=floor, material=ma, path="floor")
  initial = MeshUpdate(
    0, _GRID, triangles=_TRIS, material=np.where(_PART == 1, mb, ma), strands=_strands() if strands else None
  )
  ids = b.add_dynamic_mesh(0, initial, materials=[ma, mb], capacity=capacity)
  for k, xf in enumerate(xforms):
    for m, mesh in ids.items():
      b.add_instance("mesh", mesh=mesh, material=m, xform=xf, path=f"d0{k}_m{m}")
  return b.build()


def _registry(gpu: rw.GpuScene, **kwargs: object) -> DynamicMeshes:
  """A registry of `gpu`'s writable meshes (as a Renderer makes it)."""
  mesh = np.asarray(host_copy(gpu.tables["instance.mesh"])).reshape(-1)[: gpu.ninstance]
  args = {"budget": None, "peak": None, **kwargs}
  return DynamicMeshes(gpu.meshes, mesh_instances=gpu.mesh_instances, material_uv=gpu.material_uv, instance_mesh=mesh, **args)  # type: ignore[arg-type]


def _rows(reg: DynamicMeshes, slot: int, ntri: int, nvert: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """(segment rows, tangent and radius rows, axis rows) of a sub-slot as its tables address them."""
  pools = reg.strands
  assert pools is not None
  face, vert = int(host_copy(pools.face_adr)[slot]), int(host_copy(pools.vert_adr)[slot])
  assert face >= 0 and vert >= 0
  return (
    host_copy(pools.segment)[face : face + ntri],
    host_copy(pools.tangent_radius)[vert : vert + nvert],
    host_copy(pools.axis)[vert : vert + nvert],
  )


def test_strand_attributes_check_their_counts():
  s = _strands()
  assert s.ntri == 8 and s.nvert == 9 and s.strand_segment.dtype == np.dtype("<i4")
  with pytest.raises(ValueError, match="nonnegative"):
    StrandAttributes(-np.ones((1, 2), np.int32), np.zeros((1, 4)), np.zeros((1, 3)))
  with pytest.raises(ValueError, match="radii are nonnegative"):
    StrandAttributes(np.zeros((1, 2), np.int32), -np.ones((1, 4)), np.zeros((1, 3)))
  with pytest.raises(ValueError, match="expected shape"):
    StrandAttributes(np.zeros((1, 2), np.int32), np.zeros((2, 4)), np.zeros((1, 3)))
  with pytest.raises(ValueError, match="triangle and 9 vertex rows"):
    MeshUpdate(0, _GRID, triangles=_TRIS[:7], strands=s)
  with pytest.raises(ValueError, match="vertex rows"):
    MeshUpdate(0, _GRID[:8], strands=_strands(nvert=9))
  assert MeshUpdate(0, _GRID, strands=s).ntriangle == 8


def test_the_declaration_keeps_the_initial_strand_attributes():
  scene = _scene()
  (asset,) = writable_upload.declared(scene)
  assert asset.strands and asset.initial.strands is not None
  for name in ("strand_segment", "tangent_radius", "axis"):
    np.testing.assert_array_equal(getattr(asset.initial.strands, name), getattr(_strands(), name))
  (plain,) = writable_upload.declared(_scene(strands=False))
  assert not plain.strands


@pytest.mark.parametrize("device", _DEVICES)
def test_a_mesh_without_strand_attributes_has_no_strand_pools(device):
  reg = _registry(rw.upload(_scene(strands=False), device))
  try:
    assert reg.strands is None
    with pytest.raises(ValueError, match="carries no strand attributes"):
      reg.update([MeshUpdate(0, _GRID, strands=_strands())], frame=1, sample=0)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_copies_bake_their_stretch_into_the_strand_rows(device):
  reg = _registry(rw.upload(_scene(xforms=(_IDENTITY, _STRETCH)), device))
  try:
    order = np.argsort(_PART, kind="stable")
    for slot in range(2):  # the asset's own rows
      segment, tangent, axis = _rows(reg, slot, 4, 9)
      np.testing.assert_array_equal(segment, _strands().strand_segment[order[4 * slot : 4 * slot + 4]])
      np.testing.assert_array_equal(tangent, _strands().tangent_radius)
      np.testing.assert_array_equal(axis, _strands().axis)
    # The stretched copy: S x = 2 x, S y = y, S z = -0.5 z; the cross-section (the y-z plane) scales
    # its area by 0.5, the radius by sqrt(0.5).
    segment, tangent, axis = _rows(reg, 2, 4, 9)
    np.testing.assert_array_equal(segment, _strands().strand_segment[order[:4]])
    np.testing.assert_allclose(tangent[:, :3], np.tile([1.0, 0.0, 0.0], (9, 1)), atol=1e-7)
    np.testing.assert_allclose(tangent[:, 3], np.sqrt(0.5) * 0.1 * (np.arange(9) + 1), rtol=1e-6)
    np.testing.assert_allclose(axis, np.tile([0.0, 0.0, -1.0], (9, 1)), atol=1e-7)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_updates_rewrite_keep_and_require_strand_attributes(device):
  reg = _registry(rw.upload(_scene(), device))
  try:
    order = np.argsort(_PART, kind="stable")
    reg.update([MeshUpdate(0, _GRID + 0.5)], frame=1, sample=0)  # points alone keep the rows
    np.testing.assert_array_equal(_rows(reg, 0, 4, 9)[1], _strands().tangent_radius)
    reg.update([MeshUpdate(0, _GRID, strands=_strands(scale=2.0))], frame=2, sample=0)
    np.testing.assert_allclose(_rows(reg, 1, 4, 9)[1][:, 3], 0.2 * (np.arange(9) + 1), rtol=1e-6)
    with pytest.raises(ValueError, match="come with the asset's strand attributes"):
      reg.update([MeshUpdate(0, _GRID, triangles=_TRIS, material=_PART)], frame=3, sample=0)
    # Regrouped triangles: each sub-slot's rows follow its triangles.
    part = 1 - _PART
    reg.update([MeshUpdate(0, _GRID, triangles=_TRIS, material=part, strands=_strands())], frame=4, sample=0)
    order = np.argsort(part, kind="stable")
    np.testing.assert_array_equal(_rows(reg, 0, 4, 9)[0], _strands().strand_segment[order[:4]])
    # An empty frame needs none.
    reg.update([MeshUpdate(0, np.zeros((0, 3)), triangles=np.zeros((0, 3)), material=np.zeros(0))], frame=5, sample=0)
  finally:
    reg.close()


@pytest.mark.parametrize("device", _DEVICES)
def test_growth_and_compact_pools_keep_the_strand_rows(device):
  reg = _registry(rw.upload(_scene(), device))
  try:
    assert reg.mode == "grow"
    tris, part = np.concatenate([_TRIS, _TRIS]), np.r_[_PART, _PART]
    relaid, _ = reg.update([MeshUpdate(0, _GRID, triangles=tris, material=part, strands=_strands(ntri=16))], frame=1, sample=0)
    assert relaid
    order = np.argsort(part, kind="stable")
    np.testing.assert_array_equal(_rows(reg, 1, 8, 9)[0], _strands(ntri=16).strand_segment[order[8:]])
  finally:
    reg.close()
  gpu = rw.upload(_scene(capacity=MeshCapacity(1000, (1000, 1000))), device)
  peak = MeshPeak(vertices=9, triangles=8, normal_corners=0, uv0_corners=0, uv1_corners=0, color_corners=0)
  reg = _registry(gpu, budget=100_000, peak=peak)
  try:
    assert reg.mode == "compact" and reg.strands is not None
    assert reg.strands.tangent_radius.shape[0] == 9 and reg.strands.segment.shape[0] == 8
    np.testing.assert_array_equal(_rows(reg, 1, 4, 9)[1], _strands().tangent_radius)
  finally:
    reg.close()
