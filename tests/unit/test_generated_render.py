"""Actual software hits read the vertex layer, including mirrored and writable meshes."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from test_object_coordinates_render import _H, _W, _builder, _images, _settings

import raywarp as rw
from raywarp.core.kernels.abi.rays import Hit
from raywarp.core.shade.materials.graph import mesh_generated_values
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace import frame_structs
from raywarp.scene.model.mesh_update import MeshCapacity, MeshUpdate
from raywarp.scene.model.types import InstanceFlags

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_POINTS = np.array([[-0.8, -0.7, 0.0], [0.9, -0.6, 0.0], [0.15, 0.8, 0.0]], np.float32)
_FACE = np.array([[0, 1, 2]], np.int32)
_A = np.array([[-0.5, 0.1, 0.5], [0.25, 1.4, 0.5], [1.25, -0.4, 0.5]], np.float32)
_B = np.array([[0.75, 1.0, 0.5], [0.25, -0.2, 0.5], [0.0, 0.7, 0.5]], np.float32)
_TRI_FLAGS = int(InstanceFlags.DEFAULT | InstanceFlags.DOUBLE_SIDED)


@wp.kernel
def _corners(
  mat: LayeredMaterials,
  meshes: wp.array2d[int],
  instances: wp.array1d[int],
  faces: wp.array1d[int],
  ids: wp.array1d[wp.vec3i],
  values: wp.array2d[wp.vec3],
):
  i = wp.tid()
  hit = Hit()
  hit.mesh_id = meshes[0, instances[i]]
  hit.face_id = faces[i]
  mesh = mat.mesh_adr[hit.mesh_id]
  ids[i] = mat.mesh_face[mesh.face + hit.face_id]
  a, b, c = mesh_generated_values(mat, hit)
  values[i, 0] = a
  values[i, 1] = b
  values[i, 2] = c


def _sample(r: rw.Renderer, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Verifies source bytes through the kernel's final face row of an actual ray hit."""
  ray = r.probe_rays([[0.0, 0.0, 2.0]], [[0, 0, -1]], cull=False)
  assert ray.hit.numpy().tolist() == [True]
  frame = r._frame(None)
  mats = LayeredMaterials()
  mats.mesh_adr, mats.mesh_face = r.scene.meshes.adr, r.scene.meshes.face
  mats.graph = frame_structs.graph_tables(r.context(), frame)
  indices = wp.empty(1, dtype=wp.vec3i, device=r.device)
  corners = wp.empty((1, 3), dtype=wp.vec3, device=r.device)
  wp.launch(
    _corners, 1, inputs=[mats, frame.instance_mesh, ray.instance_id, ray.face_id], outputs=[indices, corners], device=r.device
  )
  actual, ids = corners.numpy()[0], indices.numpy()[0]
  bits = actual.view(np.uint32)
  np.testing.assert_array_equal(bits, expected[ids].view(np.uint32))
  return ids, ray.face_id.numpy(), bits


def _assert_image(image: dict[str, np.ndarray], world: np.ndarray, g: np.ndarray) -> float:
  tri = world.astype(np.float64)
  hit = (image["depth"] > 0) & np.isfinite(image["depth"])
  assert hit.sum() >= 18
  rows = image["position"][hit]
  w = (rows[:, :2] - tri[0, :2]) @ np.linalg.inv((tri[1:, :2] - tri[0, :2]).T).T
  weights = np.column_stack((1 - w.sum(axis=1), w))
  assert np.all(weights >= -1e-3)
  expected = weights @ g.astype(np.float64)
  actual = image["value"][hit]
  np.testing.assert_allclose(actual, expected, atol=2e-4, rtol=2e-4)
  return float(np.max(np.abs(actual - expected) / np.maximum(1.0, np.abs(expected))))


@pytest.mark.parametrize("device", _DEVICES)
def test_mirrored_mesh_shares_its_source_and_does_not_require_a_baking_inverse(device: str, record_property) -> None:
  b, _, reads = _builder("generated")
  mesh = b.add_mesh(_POINTS, _FACE, generated=_A)
  mirror = np.array([[-1.0, 0.25, 0.0], [0.0, 0.75, 0.0], [0.0, 0.0, 1.0]], np.float32)
  b.add_instance("mesh", mesh=mesh, material=reads, xform=np.c_[mirror, np.zeros(3)], path="/source", flags=_TRI_FLAGS)
  with rw.Renderer(
    rw.upload(b.build(), device=device),
    nworld=2,
    resolution=(_W, _H),
    settings=_settings(),
    per_world=rw.PerWorld(object_to_baked=["/source"]),
  ) as r:
    identity = np.eye(3, dtype=np.float32)
    flat = identity.copy()
    flat[2, 2] = 0
    r.per_world.columns("instance.object_to_baked").assign(np.stack((identity, flat))[:, None])
    out = _images(r.render(), 2, device)
    np.testing.assert_array_equal(out["value"][0], out["value"][1])
    record_property("generated_scaled_error", _assert_image(out, _POINTS @ mirror.T, _A))
    point_ids, face, bits = _sample(r, _A)
    np.testing.assert_array_equal(point_ids, [0, 2, 1])
    record_property("face_local_points_generated_u32", [face.tolist(), point_ids.tolist(), bits.tolist()])
    assert r._tables.generated.values.shape[0] == len(_POINTS)


@pytest.mark.parametrize("device", _DEVICES)
def test_only_generated_change_keeps_ray_geometry_and_pool_addresses(device: str, record_property) -> None:
  b, _, reads = _builder("generated")
  empty = np.empty((0, 3), np.float32)
  slots = b.add_dynamic_mesh(
    0, MeshUpdate(0, empty, triangles=_FACE[:0], generated=empty), materials=[reads], capacity=MeshCapacity(3, (1,))
  )
  b.add_instance("mesh", mesh=slots[reads], material=reads, path="/surface", flags=_TRI_FLAGS)
  with rw.Renderer(rw.upload(b.build(), device=device), nworld=1, resolution=(_W, _H), settings=_settings()) as r:
    r.update_meshes([MeshUpdate(0, _POINTS, triangles=_FACE, generated=_A)], frame=0)
    before = _images(r.render(), 1, device)
    registry = r._writable
    pool = r._tables.generated
    stats = dict(registry.stats)
    original_ptr = pool.values.ptr, pool.adr.ptr
    ids_a, face_a, bits_a = _sample(r, _A)
    gen = r.context().generation
    r.update_meshes([MeshUpdate(0, _POINTS, generated=_B)], frame=1)
    assert r.context().generation == gen
    after = _images(r.render(), 1, device)
    ids_b, face_b, bits_b = _sample(r, _B)
    record_property("before_generated_scaled_error", _assert_image(before, _POINTS, _A))
    record_property("after_generated_scaled_error", _assert_image(after, _POINTS, _B))
    for field in ("seg", "depth", "position"):
      np.testing.assert_array_equal(before[field], after[field])
    assert (pool.values.ptr, pool.adr.ptr) == original_ptr
    assert registry.stats["generated_upload_bytes"] - stats["generated_upload_bytes"] == _B.nbytes
    assert registry.stats["generated_address_upload_bytes"] == stats["generated_address_upload_bytes"]
    assert [registry.stats[k] for k in ("builds", "refits", "relayouts")] == [
      stats[k] for k in ("builds", "refits", "relayouts")
    ]
    stats = dict(registry.stats)
    r.update_meshes([MeshUpdate(0, _POINTS, generated=_B.copy())], frame=2)
    assert registry.stats["generated_upload_bytes"] == stats["generated_upload_bytes"]
    record_property("before_face_local_points_generated_u32", [face_a.tolist(), ids_a.tolist(), bits_a.tolist()])
    record_property("after_face_local_points_generated_u32", [face_b.tolist(), ids_b.tolist(), bits_b.tolist()])
    record_property("generated_dirty_h2d", int(_B.nbytes))
