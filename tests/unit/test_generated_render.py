"""Actual software hits read the vertex layer, including mirrored and writable meshes."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
import pytest
import warp as wp
from test_object_coordinates_render import _H, _W, _builder, _images, _readout, _settings

import raywarp as rw
from raywarp.core.kernels.abi.rays import Hit
from raywarp.core.pipeline.graph import FrameGraphs
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade.materials.graph import mesh_generated_values
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace import frame_structs
from raywarp.scene.model.mesh_update import MeshCapacity, MeshUpdate
from raywarp.scene.model.shader_graph import Binding, GraphBuilder
from raywarp.scene.model.types import InstanceFlags
from raywarp.scene.model.unsupported import UnsupportedInputError

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_POINTS = np.array([[-0.8, -0.7, 0.0], [0.9, -0.6, 0.0], [0.15, 0.8, 0.0]], np.float32)
_FACE = np.array([[0, 1, 2]], np.int32)
_A = np.array([[-0.5, 0.1, 0.5], [0.25, 1.4, 0.5], [1.25, -0.4, 0.5]], np.float32)
_B = np.array([[0.75, 1.0, 0.5], [0.25, -0.2, 0.5], [0.0, 0.7, 0.5]], np.float32)
_TRI_FLAGS = int(InstanceFlags.DEFAULT | InstanceFlags.DOUBLE_SIDED)
_VIEW_HEIGHT = 2.25
_CAMERA = rw.CameraSpec(projection="orthographic", fovy=_VIEW_HEIGHT, znear=0.01)
# A fixed subpixel translation separates the test rays from triangle-edge ties.
_FRONT = (0.017578125, -0.013671875, 2, 0, 0, 0, 1)
_BACK = (0.017578125, -0.013671875, -2, 1, 0, 0, 0)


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


def _ray_reference(world: np.ndarray, faces: np.ndarray, generated: np.ndarray, back: bool):
  """Ray/triangle intersection in FP64, independent of renderer hit positions and indices."""
  row, col = np.indices((_H, _W), dtype=np.float64)
  y_sign = -1.0 if back else 1.0
  x = (col + 0.5 - _W / 2) * (_VIEW_HEIGHT / _H)
  y = y_sign * (_H / 2 - row - 0.5) * (_VIEW_HEIGHT / _H)
  camera = _BACK if back else _FRONT
  origin = np.stack((x + camera[0], y + camera[1], np.full_like(x, camera[2])), axis=-1)
  direction = np.array([0, 0, -y_sign], dtype=np.float64)
  dist = np.full((_H, _W), np.inf)
  expected = np.zeros_like(origin)
  margin = np.zeros_like(x)
  points, generated = world.astype(np.float64), generated.astype(np.float64)
  for face in faces:
    a, b, c = points[face]
    ab, ac = b - a, c - a
    p = np.cross(direction, ac)
    det = ab @ p
    if abs(det) < 1e-14:
      continue
    shift = origin - a
    q = np.cross(shift, ab)
    u, v, t = (shift @ p) / det, (q @ direction) / det, (q @ ac) / det
    weights = np.stack((1 - u - v, u, v), axis=-1)
    inside = weights.min(axis=-1)
    take = (t >= 0.01) & (t < dist) & (inside >= 0)
    dist[take] = t[take]
    expected[take] = weights[take] @ generated[face]
    margin[take] = inside[take]
  hit = np.isfinite(dist)
  pos = origin + np.where(hit, dist, 0)[..., None] * direction
  return hit, margin > 0.002, expected, pos


def _assert_image(
  image: dict[str, np.ndarray], world: np.ndarray, g: np.ndarray, *, faces: np.ndarray = _FACE, back: bool = False
) -> dict[str, object]:
  expected_hit, stable, expected, pos = _ray_reference(world, faces, g, back)
  actual_hit = (image["depth"] > 0) & np.isfinite(image["depth"])
  np.testing.assert_array_equal(image["seg"][..., 0] >= 0, actual_hit)
  hit_stats = {
    "predicted": int(expected_hit.sum()),
    "rendered": int(actual_hit.sum()),
    "intersection": int((expected_hit & actual_hit).sum()),
    "union": int((expected_hit | actual_hit).sum()),
    "false_negative": int((expected_hit & ~actual_hit).sum()),
    "false_positive": int((~expected_hit & actual_hit).sum()),
    "stable": int(stable.sum()),
  }
  np.testing.assert_array_equal(actual_hit, expected_hit, err_msg=str(hit_stats))
  assert stable.sum() >= 18
  expected = expected[stable]
  scaled = np.abs(image["value"][stable] - expected) / np.maximum(1.0, np.abs(expected))
  worst, component = np.unravel_index(scaled.argmax(), scaled.shape)
  maximum = float(scaled[worst, component])
  pixel = np.argwhere(stable)[worst].tolist()
  assert maximum <= 1e-5, (maximum, pixel, component)
  np.testing.assert_allclose(image["position"][stable], pos[stable], atol=1e-5, rtol=1e-5)
  return {
    **hit_stats,
    "scaled_error": maximum,
    "pixel_yx": pixel,
    "component": int(component),
    "reference_position": pos[tuple(pixel)].tolist(),
  }


def _pose(r: rw.Renderer, *poses) -> None:
  r.camera_pose.assign(np.asarray(poses, np.float32)[:, None, :])


@pytest.mark.parametrize("device", _DEVICES)
def test_mirrored_mesh_shares_its_source_and_does_not_require_a_baking_inverse(device: str, record_property) -> None:
  b, _, reads = _builder("generated")
  mesh = b.add_mesh(_POINTS, _FACE, generated=_A)
  mirror = np.array([[-1.0, 0.25, 0.0], [0.0, 0.75, 0.0], [0.0, 0.0, 1.0]], np.float32)
  b.add_instance("mesh", mesh=mesh, material=reads, xform=np.c_[mirror, np.zeros(3)], path="/source", flags=_TRI_FLAGS)
  with rw.Renderer(
    rw.upload(b.build(), device=device),
    nworld=2,
    cameras=[_CAMERA],
    resolution=(_W, _H),
    settings=_settings(),
    per_world=rw.PerWorld(object_to_baked=["/source"]),
  ) as r:
    _pose(r, _FRONT, _FRONT)
    identity = np.eye(3, dtype=np.float32)
    flat = identity.copy()
    flat[2, 2] = 0
    r.per_world.columns("instance.object_to_baked").assign(np.stack((identity, flat))[:, None])
    out = _images(r.render(), 2, device)
    np.testing.assert_array_equal(out["value"][0], out["value"][1])
    record_property(
      "f64_mirror_and_flattened", [_assert_image({k: v[i] for k, v in out.items()}, _POINTS @ mirror.T, _A) for i in range(2)]
    )
    point_ids, face, bits = _sample(r, _A)
    np.testing.assert_array_equal(point_ids, [0, 2, 1])
    record_property("face_local_points_generated_u32", [face.tolist(), point_ids.tolist(), bits.tolist()])
    assert r._tables.generated.values.shape[0] == len(_POINTS)


def _writable_scene(*, empty_start: bool = False) -> rw.Scene:
  b, _, reads = _builder("generated")
  p = _POINTS[:0] if empty_start else _POINTS
  f = _FACE[:0] if empty_start else _FACE
  g = _A[:0] if empty_start else _A
  n = np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (len(f), 3, 3))
  slots = b.add_dynamic_mesh(
    0, MeshUpdate(0, p, triangles=f, normals=n, generated=g), materials=[reads], capacity=MeshCapacity(3, (1,))
  )
  b.add_instance("mesh", mesh=slots[reads], material=reads, path="/surface", flags=_TRI_FLAGS)
  return b.build()


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("submit", [lambda a: a, np.ndarray.view, np.ndarray.copy], ids=["same", "view", "copy"])
def test_only_generated_change_keeps_ray_geometry_and_pool_addresses(device: str, submit, record_property) -> None:
  scene = rw.upload(_writable_scene(empty_start=True), device=device)
  with rw.Renderer(scene, nworld=1, cameras=[_CAMERA], resolution=(_W, _H), settings=_settings()) as r:
    _pose(r, _FRONT)
    buf = _A.copy()
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0], np.float32), (1, 3, 3))
    r.update_meshes([MeshUpdate(0, _POINTS, triangles=_FACE, normals=normals, generated=buf)], frame=0)
    ids_a, face_a, bits_a = _sample(r, _A)
    r.render()  # stabilize graph recording before measuring a fixed-layout update
    before = _images(r.render(), 1, device)
    registry = r._writable
    pool = r._tables.generated
    stats = dict(registry.stats)
    ptr = pool.values.ptr, pool.adr.ptr
    corners = scene.meshes.normal.numpy().copy()
    tlas = r._software.bvh
    graphs = [id(item[2]) for item in r._graphs._graphs] if r._graphs else []
    if r._graphs:
      assert graphs
    gen, digest = r.context().generation, bake_cache.registered(pool.values)
    addr_digest = bake_cache.registered(pool.adr)
    buf[:] = _B
    assert digest == bake_cache.registered(pool.values)
    r.update_meshes([MeshUpdate(0, _POINTS, generated=submit(buf))], frame=1)
    assert r.context().generation == gen and r._software.bvh is tlas
    changed_digest = bake_cache.registered(pool.values)
    assert changed_digest != digest and bake_cache.registered(pool.adr) == addr_digest
    after = _images(r.render(), 1, device)
    if r._graphs:
      assert [id(item[2]) for item in r._graphs._graphs] == graphs
    ids_b, face_b, bits_b = _sample(r, _B)
    for label, image, values in (("before", before, _A), ("after", after, _B)):
      record_property(f"{label}_f64", _assert_image({k: v[0] for k, v in image.items()}, _POINTS, values))
    assert not np.array_equal(before["value"], after["value"])
    for field in ("seg", "depth", "position"):
      np.testing.assert_array_equal(before[field], after[field])
    assert (pool.values.ptr, pool.adr.ptr) == ptr
    np.testing.assert_array_equal(scene.meshes.normal.numpy(), corners)
    deltas = {k: registry.stats[k] - stats[k] for k in stats}
    assert deltas["upload_bytes"] == deltas["generated_upload_bytes"] == _B.nbytes
    assert all(deltas[k] == 0 for k in ("generated_address_upload_bytes", "builds", "refits", "relayouts"))

    # Neither an equal replacement buffer nor a rejected whole batch becomes the live snapshot.
    same = _B.copy()
    r.update_meshes([MeshUpdate(0, _POINTS, generated=same)], frame=2)
    same[:] = _A
    unchanged = dict(registry.stats)
    with pytest.raises(ValueError, match="given twice"):
      r.update_meshes([MeshUpdate(0, _POINTS, generated=same), MeshUpdate(0, _POINTS)], frame=3)
    assert registry.stats == unchanged
    r.update_meshes([MeshUpdate(0, _POINTS)], frame=3)
    assert registry.stats["upload_bytes"] == unchanged["upload_bytes"]
    assert bake_cache.registered(pool.values) == changed_digest
    _sample(r, _B)
    r.update_meshes([MeshUpdate(0, _POINTS, generated=same)], frame=4)
    assert registry.stats["generated_upload_bytes"] - unchanged["generated_upload_bytes"] == _A.nbytes
    assert bake_cache.registered(pool.values) == digest
    _sample(r, _A)
    record_property("before_face_local_points_generated_u32", [face_a.tolist(), ids_a.tolist(), bits_a.tolist()])
    record_property("after_face_local_points_generated_u32", [face_b.tolist(), ids_b.tolist(), bits_b.tolist()])
    record_property("generated_update_counters", deltas)


@pytest.mark.parametrize("device", _DEVICES)
def test_off_center_split_shape_fan_from_front_and_back(device: str, record_property) -> None:
  b, plain, first = _builder("generated")
  second = b.add_material(rw.Material(name="second"))
  g = GraphBuilder()
  b.set_material_graph(second, g.build(g.leaf(plain, {Binding.EMISSION: _readout(g, "generated")})))
  current = np.array(
    [[-0.79, -0.57, 0], [0.83, -0.63, 0.12], [0.93, 0.56, 0], [-0.49, 0.71, 0.04], [0.19, 0.08, 0.32]], np.float32
  )
  faces = np.array([[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]], np.int32)
  slots = np.array([first, second, second, first], np.int32)
  # Two different sources have the same deformed fan, including the off-centre apex.
  a = np.vstack((_A, [[0.4, 0.3, 0.25], [0.15, 0.2, 0.7]])).astype(np.float32)
  changed = a.copy()
  changed[-1] = [0.65, -0.25, 0.05]
  ids = b.add_dynamic_mesh(
    0,
    MeshUpdate(0, current, triangles=faces, material=slots, generated=a),
    materials=[first, second],
    capacity=MeshCapacity(5, (2, 2)),
  )
  for mat in (first, second):
    b.add_instance("mesh", mesh=ids[mat], material=mat, path=f"/part{mat}", flags=_TRI_FLAGS)
  with rw.Renderer(
    rw.upload(b.build(), device=device), nworld=2, cameras=[_CAMERA], resolution=(_W, _H), settings=_settings()
  ) as r:
    _pose(r, _FRONT, _BACK)
    before = _images(r.render(), 2, device)
    r.update_meshes([MeshUpdate(0, current, generated=changed)], frame=0)
    after = _images(r.render(), 2, device)
    for field in ("seg", "depth", "position"):
      np.testing.assert_array_equal(before[field], after[field])
    assert not np.array_equal(before["value"], after["value"])
    for i in range(2):
      visible = before["depth"][i] > 0
      assert len(np.unique(before["seg"][i][visible])) == 2
      for label, image, values in (("before", before, a), ("after", after, changed)):
        record_property(
          f"{label}_f64_side{i}", _assert_image({k: v[i] for k, v in image.items()}, current, values, faces=faces, back=bool(i))
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_displaced_source_rejection_does_not_disturb_an_open_renderer(device: str, record_property) -> None:
  b, _, _ = _builder("generated")
  displaced = b.add_material(rw.Material(displacement=rw.scene.Displacement(amount=0.125), name="displaced"))
  b.add_instance("mesh", mesh=b.add_mesh(_POINTS, _FACE), material=displaced, path="/displaced", flags=_TRI_FLAGS)
  scene = rw.upload(b.build(), device=device, options=rw.SceneOptions(prepare_material_swaps=True))
  with rw.Renderer(scene, nworld=1, cameras=[_CAMERA], resolution=(_W, _H), settings=_settings()) as r:
    _pose(r, _FRONT)
    before = _images(r.render(), 1, device)
    assert np.count_nonzero(before["depth"]) >= 18
    with pytest.raises(UnsupportedInputError, match="pre-displacement generated") as failure:
      rw.Renderer(
        scene,
        nworld=1,
        cameras=[_CAMERA],
        resolution=(_W, _H),
        settings=_settings(),
        per_world=rw.PerWorld(material=["instance.material"]),
      )
    assert failure.value.field == "generated" and failure.value.instance == "/displaced" and r.scene is scene
    after = _images(r.render(), 1, device)
    for field in before:
      np.testing.assert_array_equal(before[field], after[field])
    record_property("displaced_source_error", str(failure.value))


@pytest.mark.parametrize("device", _DEVICES)
def test_reused_generated_with_native_taa_matches_explicit_history_resets(device: str, record_property) -> None:
  settings = _settings().replace(**{"aa.mode": "taa", "outputs": rw.Outputs.of("hdr", "rgb", "seg", "depth")})
  scene = _writable_scene()
  with (
    rw.Renderer(rw.upload(scene, device=device), nworld=1, resolution=(_W, _H), settings=settings) as r,
    rw.Renderer(rw.upload(scene, device=device), nworld=1, resolution=(_W, _H), settings=settings) as control,
  ):
    assert r._history is not None and r._taa is not None
    assert control._history is not None and control._taa is not None
    buf = _A.copy()
    lengths = []

    def step(frame: int, reset: bool, count: int) -> None:
      r.update_meshes([MeshUpdate(0, _POINTS, generated=buf)], frame=frame)
      with patch.object(control, "reset_history"):
        control.update_meshes([MeshUpdate(0, _POINTS, generated=buf.copy())], frame=frame)
      if reset:
        control.reset_history()
      got, want = r.render(seed=7), control.render(seed=7)
      for field in ("hdr", "rgb", "seg", "depth"):
        np.testing.assert_array_equal(getattr(got, field).numpy(), getattr(want, field).numpy(), err_msg=field)
      for field in ("frame", "count", "jitter"):
        np.testing.assert_array_equal(
          getattr(r._history.struct, field).numpy(), getattr(control._history.struct, field).numpy()
        )
      np.testing.assert_array_equal(r._history.struct.count.numpy(), [[count]])
      np.testing.assert_array_equal(r._taa.hist_len.numpy(), control._taa.hist_len.numpy())
      lengths.append(count)

    for frame in range(4):
      step(frame, frame == 0, frame + 1)
    version = r._graph_version()
    with patch.object(FrameGraphs, "_record", side_effect=AssertionError("unexpected graph recording")):
      buf[:] = _B
      step(4, True, 1)
      step(5, False, 2)
      step(6, False, 3)
      buf[:] = _A
      step(7, True, 1)
      step(8, False, 2)
    assert r._graph_version() == version
    record_property("taa_counts", lengths)
