"""Owner ordering is independent of BVH order, filtering and the color tie-break."""

from itertools import permutations

import numpy as np
import pytest
import warp as wp
from test_exact_hit_order import FLEX_TREES, _flex_scene, _swap
from test_nearest_hit_order import MIXED, TREES, _from_bits, _scene, _tree

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.rays import CAMERA_RAY, SoftwareGeometry
from raywarp.core.trace.accel import owners, query


def _query(trees=TREES, types=(int(ShapeType.MESH),)):
  """Use the same owner walk separately for the front and moving masks."""
  cast = owners.make_owner_cast(types=types, trees=trees)

  @wp.kernel(module="unique", enable_backward=False, module_options=query.module_options(trees, ordered=True))
  def run(  # noqa: PLR0913 (rays and the two role filters)
    geo: SoftwareGeometry,
    role: wp.array1d[int],
    rank: wp.array1d[int],
    limit: float,
    ninstance: int,
    front: int,
    mover: int,
    ids: wp.array1d[wp.vec2i],
    t: wp.array1d[wp.vec2],
  ):
    a = cast(geo, 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), limit, role, rank, front, 0, ninstance)
    b = cast(geo, 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), limit, role, rank, mover, mover, ninstance)
    ids[0] = wp.vec2i(a.slot, b.slot)
    t[0] = wp.vec2(a.dist, b.dist)

  return run


def _run_case(run, geo, ranks, roles, ninstance, limit, masks, expected, device):
  """Compare slot and distance bits with an independent enumeration of the valid crossings."""
  role = wp.array(roles, dtype=int, device=device)
  rank = wp.array(ranks, dtype=int, device=device)
  ids = wp.empty(1, dtype=wp.vec2i, device=device)
  t = wp.empty(1, dtype=wp.vec2, device=device)
  wp.launch(run, dim=1, inputs=[geo, role, rank, limit, ninstance, *masks], outputs=[ids, t], device=device)
  np.testing.assert_array_equal(ids.numpy()[0], [slot for slot, _ in expected])
  np.testing.assert_array_equal(t.numpy()[0].view(np.uint32), np.array([distance for _, distance in expected], np.float32).view(np.uint32))


def _expected(distances, ranks, roles, limit, mask, want):
  """Filter first, then rank exactly the candidates that tie the actual nearest eligible hit."""
  valid = [(i, t) for i, t in enumerate(distances) if 0 <= t < limit and (roles[i] & mask) == want]
  if not valid:
    return -1, limit
  d = min(t for _, t in valid)
  window = np.float32(1e-6) * max(d, np.float32(1.0))
  return min(((i, t) for i, t in valid if t - d <= window), key=lambda v: (ranks[v[0]], v[0]))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_owner_window_filters_and_limits(device: str) -> None:
  """Slots, ranks and roles stay fixed across every permutation of the shared leaf."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  run = _query()
  near = 0x3F57C766
  cases = [
    (_from_bits(near + 15, near), [0, 0], [0, 1], 2.0, (0, 1)),
    (_from_bits(near + 15, near), [2, 1], [0, 1], 2.0, (0, 1)),
    (_from_bits(near + 15, near), [0, 1], [0, 1], float(_from_bits(near + 15)[0]), (0, 1)),
    (_from_bits(near + 15, near), [0, 1], [0, 1], float(_from_bits(near + 14)[0]), (0, 1)),
    (_from_bits(near + 15, near), [0, 1], [0, 1], float(_from_bits(near)[0]), (0, 1)),
    (_from_bits(near + 24, near + 12, near), [2, 3, 4], [0, 0, 0], 2.0, (0, 0)),
    (_from_bits(near + 24, near + 12, near), [2, 3, 4], [1, 2, 1], 2.0, (2, 1)),
    (_from_bits(near + 24, near + 12, near), [2, 3, 4], [1, 2, 1], 2.0, (0, 0)),
    (_from_bits(near, near), [1, 0], [1, 1], 2.0, (0, 1)),
  ]
  for distances, ranks, roles, limit, masks in cases:
    geo, _resources = _scene(distances, device)
    count = len(distances)
    geo.instance_twosided = wp.zeros(count, dtype=int, device=device)
    want = [_expected(distances, ranks, roles, limit, m, v) for m, v in zip(masks, (0, masks[1]), strict=True)]
    for order in permutations(range(count)):
      geo.shared_ids.assign(np.asarray(order, dtype=np.int32))
      _run_case(run, geo, ranks, roles, count, limit, masks, want, device)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_hidden_plane_cannot_prune_or_win_a_retry(device: str) -> None:
  """A skipped near plane cannot prune the middle candidate of a shrinking tie window."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  distances = _from_bits(0x3F57C77E, 0x3F57C772, 0x3F57C766, 0x3F000000, 0x40400000)
  geo, _resources = _scene(distances, device)
  world, world_pack, world_root = _tree(3, 2.0, device)
  # World-first owner pass sees far, middle, near in one leaf, invalidating the first winner.
  shared, shared_pack, shared_root = _tree(1, 4.0, device)
  geo.bvh_id, geo.shared_bvh_id = world.id, shared.id
  geo.bvh_nodes = wp.uint64(int(world_pack.host_addresses[0]))
  geo.shared_nodes = wp.uint64(int(shared_pack.host_addresses[0]))
  geo.group_root, geo.shared_root = world_root, int(shared_root.numpy()[0])
  geo.bvh_ninstance = 3
  geo.enabled_instance_ids = wp.array([0, 1, 2], dtype=int, device=device)
  geo.shared_ids = wp.array([4], dtype=int, device=device)
  geo.plane_ids = wp.array([3], dtype=int, device=device)
  geo.instance_type.assign(np.array([int(ShapeType.MESH)] * 3 + [int(ShapeType.PLANE), int(ShapeType.MESH)], dtype=np.int32))
  geo.instance_twosided = wp.array([0, 0, 0, int(CAMERA_RAY), 0], dtype=int, device=device)
  geo.instance_rot = geo.instance_rot_trace
  geo.instance_size = wp.zeros((1, 5), dtype=wp.vec3, device=device)
  pos = np.zeros((1, 5, 3), dtype=np.float32)
  pos[0, 3, 2] = distances[3]
  geo.instance_pos = wp.array(pos, dtype=wp.vec3, device=device)
  want = [(1, distances[1]), (1, distances[1])]
  _run_case(_query(MIXED), geo, [0, 1, 2, 0, 0], [0] * 5, 5, 2.0, (0, 0), want, device)

  # Color has the opposite instance priority. Keep the far, middle, near visitation sequence.
  geo.instance_mesh.assign(np.array([[2, 1, 0, 3, 4]], dtype=np.int32))
  geo.enabled_instance_ids.assign(np.array([2, 1, 0], dtype=np.int32))
  closest, _any_hit = query.make_trace(
    types=(int(ShapeType.MESH),), cull_backfaces=False, ordered=True, trees=MIXED, two_sided=False
  )

  @wp.kernel(module="unique", enable_backward=False, module_options=query.module_options(MIXED, ordered=True))
  def color(geometry: SoftwareGeometry, skip: int, ids: wp.array1d[int], t: wp.array1d[float]):
    hit = closest(geometry, 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), 2.0, skip)
    ids[0] = hit.instance_id
    t[0] = hit.dist

  ids = wp.empty(1, dtype=int, device=device)
  t = wp.empty(1, dtype=float, device=device)
  for skip, slot in ((int(CAMERA_RAY), 1), (0, 3)):
    wp.launch(color, dim=1, inputs=[geo, skip], outputs=[ids, t], device=device)
    assert int(ids.numpy()[0]) == slot
    assert t.numpy()[0].view(np.uint32) == distances[slot].view(np.uint32)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_owner_flex_slots_are_not_the_color_order(device: str) -> None:
  """Flex slots follow the regular rows and use the lower rank and lower slot."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  run = _query(FLEX_TREES, (int(ShapeType.FLEX),))
  edge = np.array([(-1, 0, 3), (1, 0, 3)], np.float32)
  geo, tree, pack = _flex_scene(np.stack([edge, edge]), False, device)
  assert tree.id != 0 and pack.host_addresses[0] != 0
  # Ray-capsule arithmetic need not round to the independent exact 2.875 on each device.
  nregular = 1
  roles = wp.zeros(3, dtype=int, device=device)
  rank = wp.zeros(3, dtype=int, device=device)
  ids = wp.empty(1, dtype=wp.vec2i, device=device)
  dist = wp.empty(1, dtype=wp.vec2, device=device)
  wp.launch(run, dim=1, inputs=[geo, roles, rank, 4.0, nregular, 0, 0], outputs=[ids, dist], device=device)
  exact = float(dist.numpy()[0, 0])
  assert abs(exact - 2.875) < 1e-6
  for order in range(2):
    if order:
      wp.launch(_swap, dim=1, inputs=[tree.id, False, 0, 0], device=device)
      pack.refresh()
    for ranks, roles, mask, mover, front_slot, move_slot in (
      ([0, 3, 3], [0, 1, 1], 0, 1, 1, 1),
      ([0, 5, 3], [0, 1, 1], 0, 1, 2, 2),
      ([0, 3, 5], [0, 2, 1], 2, 1, 2, 2),
      ([0, 3, 5], [0, 2, 1], 0, 1, 1, 2),
    ):
      _run_case(run, geo, ranks, roles, nregular, 4.0, (mask, mover),
                [(front_slot, exact), (move_slot, exact)], device)
