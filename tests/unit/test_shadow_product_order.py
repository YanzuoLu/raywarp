"""A translucent shadow ray multiplies its casters' transmittances in by original instance id,
whatever order the scene trees hand them out in, and rejects a broken table before reading it."""

from __future__ import annotations

import functools

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.features import PLANES_NONE
from raywarp.core.kernels.abi.rays import SoftwareGeometry
from raywarp.core.kernels.queue_fault import STAGE_SHARED_SHADOW, QueueFault, SoftwareQueueFault
from raywarp.core.trace.accel import bounds, cast, nodes, query
from raywarp.core.trace.accel.bvh import check_instance_tables
from raywarp.core.trace.accel.packed import PackedNodes

DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
SPHERE = int(ShapeType.SPHERE)
RADIUS = 0.2
LIMIT = 40.0
OPTIONS = {"extra_build_options": nodes.BUILD_OPTIONS}


@functools.cache
def _shadow(world: bool, shared: bool) -> wp.Kernel:
  trees = (world, shared, False, False, PLANES_NONE)
  shadow = query.make_shadow(types=(SPHERE,), trees=trees, cull_backfaces=False, two_sided=False)

  @wp.kernel(module="unique", enable_backward=False, module_options=query.module_options(trees))
  def run(
    # In:
    geo: SoftwareGeometry,
    fault: QueueFault,
    worlds: wp.array1d[int],
    # Out:
    out: wp.array1d[wp.vec3],
  ) -> None:
    i = wp.tid()
    geo.shadow_fault = fault
    geo.shadow_ray = wp.int64(i)
    out[i] = shadow(geo, worlds[i], wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), LIMIT)

  return run


@wp.kernel(module="unique", enable_backward=False, module_options=OPTIONS)
def _visits(
  # In:
  tree: wp.uint64,
  halves: wp.uint64,
  root: int,
  # Out:
  prims: wp.array1d[int],
) -> None:
  """The world tree's primitives in the order the shadow walk meets them."""
  rcp = nodes.reciprocal(wp.vec3(0.0, 0.0, 1.0))
  walk = cast.Walk()
  stack = cast.WalkStack()
  cast.start_unordered(walk, stack, tree, halves, root, wp.vec3(0.0), rcp, LIMIT)
  k = int(0)
  prim = cast.next_unordered(walk, stack, wp.vec3(0.0), rcp, LIMIT)
  while prim >= 0:
    prims[k] = prim
    k += 1
    prim = cast.next_unordered(walk, stack, wp.vec3(0.0), rcp, LIMIT)


class _Scene:
  """Spheres on the +z axis, instance `along[k]` at depth k, the others beside the ray; the world
  tree holds `world` and the shared tree `shared` (each list in primitive order), with leaves up to
  `leaf_size` wide."""

  def __init__(
    self,
    device: str,
    transmit: np.ndarray,
    along: list[int],
    *,
    world: list[int],
    shared: list[int] = (),
    constructor: str = "sah",
    leaf_size: int = 4,
  ) -> None:
    n = len(transmit)
    centers = np.zeros((n, 3), np.float32)
    centers[:, 0] = 5.0
    centers[np.asarray(along, int), 0] = 0.0
    centers[np.asarray(along, int), 2] = 1.0 + 0.5 * np.arange(len(along))
    self.keep = []
    geo = SoftwareGeometry()
    geo.instance_type = wp.full(n, SPHERE, dtype=int, device=device)
    geo.instance_material = wp.full((1, n), -1, dtype=int, device=device)
    geo.instance_color = wp.full((1, n), wp.vec4(1.0), dtype=wp.vec4, device=device)
    geo.material_base_color = wp.full((1, 1), wp.vec4(1.0), dtype=wp.vec4, device=device)
    geo.instance_size = wp.full((1, n), wp.vec3(RADIUS), dtype=wp.vec3, device=device)
    geo.instance_pos = wp.array(centers[None], dtype=wp.vec3, device=device)
    geo.instance_rot = wp.array(np.tile(np.eye(3, dtype=np.float32), (1, n, 1, 1)), dtype=wp.mat33, device=device)
    geo.instance_twosided = wp.zeros(n, dtype=int, device=device)
    geo.instance_shadow_transmit = wp.array(np.asarray(transmit, np.float32), dtype=wp.vec3, device=device)
    geo.group_root = wp.zeros(1, dtype=int, device=device)
    geo.bvh_ninstance = len(world)
    geo.enabled_instance_ids = wp.array(np.asarray([*world, 0][: max(len(world), 1)], np.int32), dtype=int, device=device)
    if world:
      tree, halves = self._tree(device, centers[world], constructor, leaf_size)
      geo.bvh_id = tree.id
      geo.bvh_nodes = halves
      wp.launch(bounds.group_roots, 1, inputs=[tree.id], outputs=[geo.group_root], device=device)
    geo.shared_ids = wp.array(np.asarray([*shared, 0][: max(len(shared), 1)], np.int32), dtype=int, device=device)
    geo.shared_pos = wp.array(centers, dtype=wp.vec3, device=device)
    geo.shared_rot = wp.array(np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), dtype=wp.mat33, device=device)
    if shared:
      tree, halves = self._tree(device, centers[shared], constructor, leaf_size)
      root = wp.zeros(1, dtype=int, device=device)
      wp.launch(bounds.group_roots, 1, inputs=[tree.id], outputs=[root], device=device)
      geo.shared_bvh_id = tree.id
      geo.shared_nodes = halves
      geo.shared_root = int(root.numpy()[0])
    self.geo = geo
    self.device = device
    self.trees = (bool(world), bool(shared))

  def _tree(self, device: str, centers: np.ndarray, constructor: str, leaf_size: int) -> tuple[wp.Bvh, wp.uint64]:
    lower = wp.array(centers - RADIUS, dtype=wp.vec3, device=device)
    upper = wp.array(centers + RADIUS, dtype=wp.vec3, device=device)
    groups = wp.zeros(len(centers), dtype=int, device=device)
    tree = wp.Bvh(lower, upper, groups=groups, constructor=constructor, leaf_size=leaf_size)
    packed = PackedNodes(wp.array([tree.id], dtype=wp.uint64, device=device), meshes=False)
    self.keep += [lower, upper, groups, tree, packed]
    return tree, wp.uint64(int(packed.host_addresses[0]))

  def visits(self) -> list[int]:
    """The world tree's primitives as the walk meets them."""
    prims = wp.full(self.geo.bvh_ninstance, -1, dtype=int, device=self.device)
    wp.launch(
      _visits,
      1,
      inputs=[self.geo.bvh_id, self.geo.bvh_nodes, int(self.geo.group_root.numpy()[0])],
      outputs=[prims],
      device=self.device,
    )
    return prims.numpy().tolist()

  def shadow(self, worlds: list[int] = (0,)) -> tuple[np.ndarray, RuntimeError | None]:
    fault = SoftwareQueueFault(wp.get_device(self.device))
    out = wp.full(len(worlds), wp.vec3(-1.0), dtype=wp.vec3, device=self.device)
    ids = wp.array(np.asarray(worlds, np.int32), dtype=int, device=self.device)
    wp.launch(
      _shadow(*self.trees),
      len(worlds),
      inputs=[self.geo, fault.view(STAGE_SHARED_SHADOW), ids],
      outputs=[out],
      device=self.device,
    )
    wp.synchronize_device(self.device)
    return out.numpy(), fault.error()


def _product(transmit: np.ndarray, order: list[int]) -> np.ndarray:
  """f32 product of the rows of `transmit` in `order`, rounded after each factor."""
  t = np.ones(3, np.float32)
  for k in order:
    t = (t * np.asarray(transmit[k], np.float32)).astype(np.float32)
  return t


def _bits(values: np.ndarray) -> list[str]:
  return [f"{int(b):08x}" for b in np.asarray(values, np.float32).reshape(-1).view(np.uint32)]


THREE = np.repeat(np.array([[0.3], [0.6], [0.7]], np.float32), 3, axis=1)
NINE = np.repeat(np.array([[0.3], [0.6], [0.7], [0.9], [0.95], [0.85], [0.65], [0.8], [0.75]], np.float32), 3, axis=1)


@pytest.mark.parametrize("device", DEVICES)
def test_three_casters_in_any_leaf_order(device: str) -> None:
  # By id the product rounds to 3e010625; met farthest first it rounds to 3e010626.
  assert _bits(_product(THREE, [0, 1, 2])) == ["3e010625"] * 3
  assert _bits(_product(THREE, [2, 1, 0])) == ["3e010626"] * 3
  visited = set()
  for along in ([0, 1, 2], [2, 1, 0]):
    for world in ([0, 1, 2], [2, 1, 0]):
      scene = _Scene(device, THREE, along, world=world)
      visited.add(tuple(world[p] for p in scene.visits()))
      vis, error = scene.shadow()
      assert error is None
      assert _bits(vis) == ["3e010625"] * 3, (along, world)
  assert {(0, 1, 2), (2, 1, 0)} <= visited, visited


@pytest.mark.parametrize("device", DEVICES)
def test_casters_split_between_trees(device: str) -> None:
  for along in ([0, 1, 2], [2, 1, 0]):
    vis, error = _Scene(device, THREE, along, world=[1], shared=[2, 0]).shadow()
    assert error is None
    assert _bits(vis) == ["3e010625"] * 3, along


@pytest.mark.parametrize("device", DEVICES)
def test_nine_casters_one_running_product(device: str) -> None:
  expected = _bits(_product(NINE, range(9)))
  assert expected == ["3d124743"] * 3
  # The wrong products a fixed shadow ray must not give: four-wide subtotals, the last caster
  # dropped, the reverse order.
  groups = [_product(NINE, range(k, min(k + 4, 9))) for k in range(0, 9, 4)]
  assert _bits(_product(np.stack(groups), range(3))) == ["3d124744"] * 3
  assert _bits(_product(NINE, range(8))) == ["3d4309af"] * 3
  assert _bits(_product(NINE, range(8, -1, -1))) == ["3d124745"] * 3
  rng = np.random.default_rng(9)
  # The scene trees' builder and another split; the packed traversal reads the depth they record.
  for constructor in ("sah", "median"):
    for leaf_size in (1, 4):
      along = rng.permutation(9).tolist()
      world = rng.permutation(9).tolist()
      vis, error = _Scene(device, NINE, along, world=world, constructor=constructor, leaf_size=leaf_size).shadow()
      assert error is None
      assert _bits(vis) == expected, (constructor, leaf_size, along, world)
  shared = rng.permutation(9).tolist()
  vis, error = _Scene(device, NINE, rng.permutation(9).tolist(), world=shared[:4], shared=shared[4:]).shadow()
  assert error is None
  assert _bits(vis) == expected


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("count", [0, 1, 2, 3, 4, 5, 8, 9, 17, 65])
def test_any_number_of_casters(device: str, count: int) -> None:
  rng = np.random.default_rng(count)
  # One more instance, beside the ray, so that a tree is walked even without casters.
  transmit = rng.uniform(0.55, 1.0, (count + 1, 3)).astype(np.float32)
  along = rng.permutation(count).tolist()
  ids = rng.permutation(count + 1).tolist()
  split = int(rng.integers(0, count + 2))
  vis, error = _Scene(device, transmit, along, world=ids[:split], shared=ids[split:]).shadow()
  assert error is None
  assert _bits(vis) == _bits(_product(transmit, sorted(along))), (count, along, ids, split)


@pytest.mark.parametrize("device", DEVICES)
def test_blockers_and_dark_channels(device: str) -> None:
  for blocker in (0, 8):
    transmit = NINE.copy()
    transmit[blocker] = 0.0
    vis, error = _Scene(device, transmit, list(range(9)), world=list(range(9))).shadow()
    assert error is None
    assert _bits(vis) == ["00000000"] * 3, blocker
  transmit = NINE.copy()
  transmit[4, 1] = 0.0
  vis, error = _Scene(device, transmit, list(range(9)), world=list(range(9))).shadow()
  assert error is None
  assert _bits(vis) == _bits(_product(transmit, range(9)))
  assert vis[0, 1] == 0.0 and vis[0, 0] > 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_broken_tables_are_rejected(device: str) -> None:
  scene = _Scene(device, THREE, [0, 1, 2], world=[0, 1, 2])
  _, error = scene.shadow([0, 1])
  assert "shared batch shadow transmittance, world index, world 1, ray 1, scan 0" in str(error)
  assert "value 1, limit 1" in str(error)

  scene.geo.enabled_instance_ids = wp.array([0, 3, 2], dtype=int, device=device)
  _, error = scene.shadow()
  assert "original instance index, world 0, ray 0, scan 0, cursor -1, instance 3, value 3, limit 3" in str(error)

  bad = THREE.copy()
  bad[1, 2] = np.nan
  _, error = _Scene(device, bad, [0, 1, 2], world=[0, 1, 2]).shadow()
  assert "non-finite transmittance factor" in str(error)
  assert "instance 1, component 2, bits 0x7fc00000" in str(error)

  short = _Scene(device, THREE, [0, 1, 2], world=[0, 1, 2])
  short.geo.instance_shadow_transmit = wp.array(THREE[:2], dtype=wp.vec3, device=device)
  _, error = short.shadow()
  assert "transmittance entry" in str(error) and "value 2, limit 2" in str(error)


def test_instance_tables_are_checked_when_built() -> None:
  check_instance_tables([2, 0], [1, 3], ninstance=4, nworld=8, nflexprim=1)
  for world, shared, message in (
    ([0, 4], [1], "world tree names instance 4, outside the scene's 4 instances"),
    ([0], [-1], "shared tree names instance -1"),
    ([0, 2, 0], [1], "world tree names instance 0 2 times"),
    ([0, 2], [2, 1], "instance 2 is in both the world and the shared tree"),
  ):
    with pytest.raises(ValueError, match=message):
      check_instance_tables(world, shared, ninstance=4, nworld=1, nflexprim=0)
  with pytest.raises(ValueError, match="per-world instance entries"):
    check_instance_tables([0], [1], ninstance=1 << 16, nworld=1 << 15, nflexprim=0)
