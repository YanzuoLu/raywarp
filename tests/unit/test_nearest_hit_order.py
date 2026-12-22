"""Closest software hits follow the nearest surface's tie window, not BVH visit order."""

from itertools import permutations

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.features import PLANES_NONE, PLANES_SOME
from raywarp.core.kernels.abi.rays import SoftwareGeometry
from raywarp.core.trace.accel import bounds, query
from raywarp.core.trace.accel.packed import PackedNodes

TREES = (False, True, False, False, PLANES_NONE)
MIXED = (True, True, False, False, PLANES_SOME)


def _trace(*, ordered: bool, trees=TREES):
  """The same ray through the software query's closest entry, with raw face and barycentrics."""
  closest, _any_hit = query.make_trace(
    types=(int(ShapeType.MESH),), cull_backfaces=False, ordered=ordered, trees=trees, two_sided=False
  )

  @wp.kernel(module="unique", enable_backward=False, module_options=query.module_options(trees, ordered=ordered))
  def run(geo: SoftwareGeometry, limit: float, identity: wp.array1d[wp.vec2i], params: wp.array1d[wp.vec3]):
    hit = closest(geo, 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), limit)
    identity[0] = wp.vec2i(hit.instance_id, hit.face_id)
    params[0] = wp.vec3(hit.dist, hit.bary_u, hit.bary_v)

  return run


def _tree(count: int, far: float, device: str):
  """One rooted BVH of identical conservative boxes."""
  lower = wp.full(count, wp.vec3(-1.0, -1.0, 0.0), dtype=wp.vec3, device=device)
  upper = wp.full(count, wp.vec3(3.0, 2.0, far), dtype=wp.vec3, device=device)
  groups = wp.zeros(count, dtype=int, device=device)
  bvh = wp.Bvh(lower, upper, groups=groups, constructor="sah")
  pack = PackedNodes(wp.array([bvh.id], dtype=wp.uint64, device=device), meshes=False)
  root = wp.empty(1, dtype=int, device=device)
  wp.launch(bounds.group_roots, dim=1, inputs=[bvh.id], outputs=[root], device=device)
  return bvh, pack, root


def _scene(distances: np.ndarray, device: str):
  """A nonculled mesh at each distance, initially all in the shared tree."""
  meshes = []
  for t in distances:
    # Face 0 is off the ray. Face 1 hits at exactly t with barycentrics (1/4, 1/4, 1/2).
    points = np.array([(2, 1, t), (3, 1, t), (3, 2, t), (-1, -1, t), (1, -1, t), (0, 1, t)], np.float32)
    meshes.append(wp.Mesh(wp.array(points, dtype=wp.vec3, device=device), wp.array(np.arange(6, dtype=np.int32), device=device)))
  count = len(meshes)
  # Equal conservative boxes make every remapping of these primitives valid. The slot, mesh,
  # material, face, transform and ray stay the same across runs.
  bvh, tree, root = _tree(count, float(max(distances) + 1.0), device)
  ids = wp.array([m.id for m in meshes], dtype=wp.uint64, device=device)
  packed = PackedNodes(ids, meshes=True)
  geo = SoftwareGeometry()
  geo.shared_bvh_id = bvh.id
  geo.shared_nodes = wp.uint64(int(tree.host_addresses[0]))
  geo.shared_root = int(root.numpy()[0])
  geo.shared_ids = wp.array(np.arange(count, dtype=np.int32), dtype=int, device=device)
  geo.shared_pos = wp.zeros(count, dtype=wp.vec3, device=device)
  rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3)).copy()
  geo.shared_rot = wp.array(rotations, dtype=wp.mat33, device=device)
  geo.instance_rot_trace = wp.array(rotations[None], dtype=wp.mat33, device=device)
  geo.instance_type = wp.full(count, int(ShapeType.MESH), dtype=int, device=device)
  geo.instance_mesh = wp.array(np.arange(count, dtype=np.int32)[None], dtype=int, device=device)
  geo.instance_material = wp.array(np.arange(count, dtype=np.int32)[None], dtype=int, device=device)
  geo.instance_color = wp.full((1, count), wp.vec4(1.0), dtype=wp.vec4, device=device)
  geo.material_base_color = wp.full((1, count), wp.vec4(1.0), dtype=wp.vec4, device=device)
  geo.mesh_bvh_id = ids
  geo.mesh_nodes = packed.addresses
  geo.nmesh = count
  return geo, (bvh, tree, meshes, packed)


def _oracle(distances: np.ndarray, ray_limit: float) -> tuple[int, float]:
  valid = {ind: t for ind, t in enumerate(distances) if 0 <= t < ray_limit}
  if not valid:
    return -1, ray_limit
  distance = min(valid.values())
  window = np.float32(1e-6) * max(distance, np.float32(1.0))
  winner = max(ind for ind, t in valid.items() if t - distance <= window)
  return winner, float(valid[winner])


def _from_bits(*bits: int) -> np.ndarray:
  return np.array(bits, np.uint32).view(np.float32)


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_closest_hit_is_in_the_true_nearest_window(ordered: bool, device: str) -> None:
  """All equal-box leaf permutations produce the oracle's exact slot, face and distance."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  run = _trace(ordered=ordered)
  out_ids = wp.empty(1, dtype=wp.vec2i, device=device)
  out_data = wp.empty(1, dtype=wp.vec3, device=device)
  near = 0x3F57C766
  near_pair = _from_bits(near, near + 15)
  cases = [
    (near_pair, 2.0),
    (_from_bits(near, near + 12, near + 24), 2.0),
    (_from_bits(near, near), 2.0),
    (_from_bits(near, near + 16), 2.0),
    (_from_bits(near, near + 17), 2.0),
    (near_pair, float(near_pair[1])),
    (near_pair, float(near_pair[0])),
    (near_pair, float(_from_bits(near + 14)[0])),
    (_from_bits(0x3F7FFFFB, 0x3F800003), 2.0),
    (_from_bits(0x3F800001, 0x3F800009), 2.0),
    (_from_bits(0x3F800001, 0x3F80000A), 2.0),
    (_from_bits(0x42C80000, 0x42C8000D), 110.0),
    (_from_bits(0x42C80000, 0x42C8000E), 110.0),
  ]
  mismatches = []
  for distances, ray_limit in cases:
    geo, _resources = _scene(distances, device)
    inst, distance = _oracle(distances, ray_limit)
    want = ((inst, -1 if inst < 0 else 1), (distance, 0.0 if inst < 0 else 0.25, 0.0 if inst < 0 else 0.25))
    for order in permutations(range(len(distances))):
      geo.shared_ids.assign(np.array(order, dtype=np.int32))
      wp.launch(run, dim=1, inputs=[geo, ray_limit], outputs=[out_ids, out_data], device=device)
      got = tuple(out_ids.numpy()[0]), tuple(out_data.numpy()[0])
      if got != want:
        mismatches.append((distances.view(np.uint32).tolist(), ray_limit, order, got, want))
  assert not mismatches, mismatches


@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_planes_world_and_shared_trees_use_one_window(ordered: bool, device: str) -> None:
  """Keep the middle surface of a chained tie regardless of which structure holds it."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  run = _trace(ordered=ordered, trees=MIXED)
  distances = _from_bits(0x3F57C766, 0x3F57C772, 0x3F57C77E)
  out_ids = wp.empty(1, dtype=wp.vec2i, device=device)
  out_data = wp.empty(1, dtype=wp.vec3, device=device)
  geo, _res = _scene(distances, device)
  shared, shared_pack, shared_root = _tree(1, 2.0, device)
  world, world_pack, world_root = _tree(1, 2.0, device)
  geo.bvh_id, geo.shared_bvh_id = world.id, shared.id
  geo.bvh_nodes = wp.uint64(int(world_pack.host_addresses[0]))
  geo.shared_nodes = wp.uint64(int(shared_pack.host_addresses[0]))
  geo.group_root, geo.shared_root = world_root, int(shared_root.numpy()[0])
  geo.bvh_ninstance = 1
  geo.instance_rot = geo.instance_rot_trace
  geo.instance_size = wp.zeros((1, 3), dtype=wp.vec3, device=device)
  for plane, world_slot, shared_slot in permutations(range(3)):
    types = np.full(3, int(ShapeType.MESH), np.int32)
    types[plane] = int(ShapeType.PLANE)
    geo.instance_type.assign(types)
    geo.plane_ids = wp.array([plane], dtype=int, device=device)
    geo.enabled_instance_ids = wp.array([world_slot], dtype=int, device=device)
    geo.shared_ids = wp.array([shared_slot], dtype=int, device=device)
    pos = np.zeros((1, 3, 3), dtype=np.float32)
    pos[0, plane, 2] = distances[plane]
    geo.instance_pos = wp.array(pos, dtype=wp.vec3, device=device)
    wp.launch(run, dim=1, inputs=[geo, 2.0], outputs=[out_ids, out_data], device=device)
    assert tuple(out_ids.numpy()[0]) == (1, -1 if plane == 1 else 1)
    assert out_data.numpy()[0, 0].view(np.uint32) == distances[1].view(np.uint32)
