"""Depth-32 SAH trees preserve every candidate and masked analytic hit after refitting."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import NO_SHADOW, ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi.features import PLANES_NONE
from raywarp.core.kernels.abi.rays import SoftwareGeometry
from raywarp.core.trace.accel import cast, nodes, ordered, query
from raywarp.core.trace.accel.packed import PackedNodes


@wp.func_native("return wp::bvh_get(tree).max_depth;")
def _depth(tree: wp.uint64) -> int: ...


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _tree_info(
  # In:
  tree: wp.uint64,
  # Out:
  info: wp.array1d[int],
) -> None:
  info[0] = wp.bvh_get_group_root(tree, 0)
  info[1] = _depth(tree)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _candidates(
  # In:
  tree: wp.uint64,
  halves: wp.uint64,
  root: int,
  # Out:
  counts: wp.array2d[int],
) -> None:
  origin = wp.vec3(-2.0, 0.0, 0.0)
  rcp = nodes.reciprocal(wp.vec3(1.0, 0.0, 0.0))
  near = ordered.NearStack()
  cursor = ordered.Cursor()
  ordered.start_ordered(cursor, tree, halves, root, origin, rcp, 10.0)
  primitive = ordered.next_ordered(cursor, near, origin, rcp, 10.0)
  while primitive >= 0:
    counts[0, primitive] += 1
    primitive = ordered.next_ordered(cursor, near, origin, rcp, 10.0)
  walk = cast.Walk()
  stack = cast.WalkStack()
  cast.start_unordered(walk, stack, tree, halves, root, origin, rcp, 10.0)
  primitive = cast.next_unordered(walk, stack, origin, rcp, 10.0)
  while primitive >= 0:
    counts[1, primitive] += 1
    primitive = cast.next_unordered(walk, stack, origin, rcp, 10.0)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _stack_threads(
  # Out:
  errors: wp.array2d[int],
) -> None:
  """Each thread retains all its own pending siblings across divergent reads."""
  row, column = wp.tid()
  identity = row * errors.shape[1] + column
  stack = cast.WalkStack()
  for depth in range(nodes.STACK):
    nodes.unordered_store(stack.node, depth, identity * nodes.STACK + depth)
  failures = int(0)
  for step in range(nodes.STACK):
    depth = (step + identity) % nodes.STACK
    if nodes.unordered_int_at(stack.node, depth) != identity * nodes.STACK + depth:
      failures += 1
  errors[row, column] = failures


@pytest.mark.parametrize("device,block_dim", [("cpu", 64), ("cuda:0", 64), ("cuda:0", 128), ("cuda:0", 256), ("cuda:0", 512)])
def test_unordered_stack_storage_is_private_to_each_thread(device: str, block_dim: int) -> None:
  """CUDA shared stack and large-block local fallback preserve independent thread state."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  errors = wp.empty((3, 173), dtype=int, device=device)
  wp.launch(_stack_threads, dim=errors.shape, outputs=[errors], device=device, block_dim=block_dim)
  np.testing.assert_array_equal(errors.numpy(), np.zeros(errors.shape, dtype=np.int32))


type TraceCases = Callable[[SoftwareGeometry, wp.array1d[int], wp.array1d[float], wp.array1d[int]], None]


def _trace_cases(*, nearest_first: bool) -> TraceCases:
  trees = (False, True, False, False, PLANES_NONE)
  closest, any_hit = query.make_trace(
    types=(int(ShapeType.BOX),), cull_backfaces=False, ordered=nearest_first, trees=trees, two_sided=False
  )

  @wp.kernel(module="unique", enable_backward=False, module_options=query.module_options(trees, ordered=nearest_first))
  def run(
    # In:
    geo: SoftwareGeometry,
    # Out:
    ids: wp.array1d[int],
    distances: wp.array1d[float],
    occluded: wp.array1d[int],
  ) -> None:
    world = wp.tid()
    origin = wp.vec3(-2.0, 0.0, 0.0)
    direction = wp.vec3(1.0, 0.0, 0.0)
    hit = closest(geo, world, origin, direction, 10.0)
    ids[world] = hit.instance_id
    distances[world] = hit.dist
    occluded[world] = int(any_hit(geo, world, origin, direction, 10.0))

  return run


def _boxes(n: int, *, device: str) -> SoftwareGeometry:
  # World i keeps only instance i opaque: every tree leaf must remain reachable by real queries.
  colors = np.zeros((n, n, 4), dtype=np.float32)
  colors[np.arange(n), np.arange(n), 3] = 1.0
  geo = SoftwareGeometry()
  geo.shared_ids = wp.array(np.arange(n).astype(np.int32), dtype=int, device=device)
  geo.shared_pos = wp.zeros(n, dtype=wp.vec3, device=device)
  geo.shared_rot = wp.array(np.tile(np.eye(3, dtype=np.float32), (n, 1, 1)), dtype=wp.mat33, device=device)
  geo.instance_type = wp.full(n, int(ShapeType.BOX), dtype=int, device=device)
  geo.instance_size = wp.full((1, n), wp.vec3(0.5), dtype=wp.vec3, device=device)
  geo.instance_material = wp.full((1, n), -1, dtype=int, device=device)
  geo.instance_color = wp.array(colors, dtype=wp.vec4, device=device)
  geo.material_base_color = wp.zeros((1, 0), dtype=wp.vec4, device=device)
  # The occlusion query reads every hit's `NO_SHADOW` bit (`rays.casts_shadow`).
  geo.instance_twosided = wp.zeros(n, dtype=int, device=device)
  return geo


def test_empty_bvh_tracer_needs_no_private_preamble(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(wp, "__version__", "1.20.0")
  trees = (False, False, False, False, PLANES_NONE)
  options = query.module_options(trees, ordered=False)
  assert options == {}
  closest, any_hit = query.make_trace(types=(), cull_backfaces=False, ordered=False, trees=trees, two_sided=False)

  @wp.kernel(module="unique", enable_backward=False, module_options=options)
  def empty(
    # In:
    geo: SoftwareGeometry,
    # Out:
    results: wp.array1d[int],
  ) -> None:
    origin = wp.vec3(0.0)
    direction = wp.vec3(1.0, 0.0, 0.0)
    results[0] = closest(geo, 0, origin, direction, 10.0).instance_id
    results[1] = int(any_hit(geo, 0, origin, direction, 10.0))

  results = wp.zeros(2, dtype=int, device="cpu")
  wp.launch(empty, dim=1, inputs=[SoftwareGeometry()], outputs=[results], device="cpu")
  np.testing.assert_array_equal(results.numpy(), [-1, 0])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("mirrored", [False, True])
def test_depth32_sah_keeps_candidates_and_masked_box_hits(device: str, mirrored: bool) -> None:
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  nodes.require_compatible()
  # Highly nonuniform but finite boxes reach the actual SAH builder's depth limit. Mirroring
  # swaps the deep branch: ordered traversal formerly lost leaves; public unordered queries
  # could overflow their unchecked stack. Refit then gives all boxes ordinary metre-scale size.
  x = np.exp2(np.arange(161) - 80).astype(np.float32)
  n = len(x)
  lo = np.zeros((n, 3), dtype=np.float32)
  hi = np.full((n, 3), 1.0e-20, dtype=np.float32)
  lo[:, 0] = -1.1 * x if mirrored else x
  hi[:, 0] = -x if mirrored else 1.1 * x
  lower = wp.array(lo, dtype=wp.vec3, device=device)
  upper = wp.array(hi, dtype=wp.vec3, device=device)
  groups = wp.zeros(n, dtype=int, device=device)
  tree = wp.Bvh(lower, upper, groups=groups, constructor="sah")
  info = wp.zeros(2, dtype=int, device=device)
  wp.launch(_tree_info, dim=1, inputs=[tree.id], outputs=[info], device=device)
  root, depth = info.numpy().tolist()
  # The builders' depth boundary: 32 levels in Warp 1.18; 1.19 stops one level earlier (a free
  # stack slot for queries pushing both children).
  boundary = 32 if wp.__version__.startswith("1.18.") else 31
  assert depth == boundary, "fixture must reach the builder's actual stack-depth boundary"
  lower.fill_(wp.vec3(-0.5))
  upper.fill_(wp.vec3(0.5))
  tree.refit()
  counts = wp.zeros((2, n), dtype=int, device=device)
  halves = PackedNodes(wp.array([tree.id], dtype=wp.uint64, device=device), meshes=False)
  wp.launch(
    _candidates, dim=1, inputs=[tree.id, wp.uint64(int(halves.host_addresses[0])), root], outputs=[counts], device=device
  )
  np.testing.assert_array_equal(counts.numpy(), np.ones((2, n), dtype=np.int32))
  geo = _boxes(n, device=device)
  geo.shared_bvh_id = tree.id
  geo.shared_nodes = wp.uint64(int(halves.host_addresses[0]))
  geo.shared_root = root
  ids = wp.empty(n, dtype=int, device=device)
  distances = wp.empty(n, dtype=float, device=device)
  occluded = wp.empty(n, dtype=int, device=device)
  for nearest_first in (False, True):
    wp.launch(_trace_cases(nearest_first=nearest_first), dim=n, inputs=[geo], outputs=[ids, distances, occluded], device=device)
    np.testing.assert_array_equal(ids.numpy(), np.arange(n).astype(np.int32))
    np.testing.assert_array_equal(distances.numpy(), np.full(n, 1.5, dtype=np.float32))
    np.testing.assert_array_equal(occluded.numpy(), np.ones(n, dtype=np.int32))


def test_occlusion_skips_the_instances_casting_no_shadow() -> None:
  """The occlusion (shadow) query passes an instance with the `NO_SHADOW` bit (USD
  `primvars:doNotCastShadows`, `rays.casts_shadow`) and the closest-hit query still sees it, on
  geometry built as the traversal tests build it (every instance's bits given)."""
  nodes.require_compatible()
  n = 4
  lower = wp.full(n, wp.vec3(-0.5), dtype=wp.vec3, device="cpu")
  upper = wp.full(n, wp.vec3(0.5), dtype=wp.vec3, device="cpu")
  tree = wp.Bvh(lower, upper, groups=wp.zeros(n, dtype=int, device="cpu"), constructor="sah")
  info = wp.zeros(2, dtype=int, device="cpu")
  wp.launch(_tree_info, dim=1, inputs=[tree.id], outputs=[info], device="cpu")
  halves = PackedNodes(wp.array([tree.id], dtype=wp.uint64, device="cpu"), meshes=False)
  geo = _boxes(n, device="cpu")
  geo.shared_bvh_id = tree.id
  geo.shared_nodes = wp.uint64(int(halves.host_addresses[0]))
  geo.shared_root = int(info.numpy()[0])
  geo.instance_twosided = wp.array([NO_SHADOW, 0, NO_SHADOW, 0], dtype=int, device="cpu")
  ids = wp.empty(n, dtype=int, device="cpu")
  distances = wp.empty(n, dtype=float, device="cpu")
  occluded = wp.empty(n, dtype=int, device="cpu")
  wp.launch(_trace_cases(nearest_first=False), dim=n, inputs=[geo], outputs=[ids, distances, occluded], device="cpu")
  np.testing.assert_array_equal(ids.numpy(), np.arange(n))
  np.testing.assert_array_equal(occluded.numpy(), [0, 1, 0, 1])


def test_packing_rejects_a_tree_deeper_than_the_stacks(monkeypatch: pytest.MonkeyPatch) -> None:
  """A tree deeper than the traversal stacks raises where its packed nodes are built, instead of
  queries silently skipping the subtrees a full stack drops (here: a depth-32 SAH tree against
  stacks of 16 entries)."""
  x = np.exp2(np.arange(161) - 80).astype(np.float32)
  lo = np.zeros((len(x), 3), dtype=np.float32)
  hi = np.full((len(x), 3), 1.0e-20, dtype=np.float32)
  lo[:, 0], hi[:, 0] = x, 1.1 * x
  tree = wp.Bvh(wp.array(lo, dtype=wp.vec3, device="cpu"), wp.array(hi, dtype=wp.vec3, device="cpu"), constructor="sah")
  ids = wp.array([tree.id], dtype=wp.uint64, device="cpu")
  PackedNodes(ids, meshes=False)
  depth = wp.zeros((2, 1), dtype=int, device="cpu")
  wp.launch(_depths, dim=1, inputs=[ids, wp.zeros(1, dtype=wp.uint64, device="cpu")], outputs=[depth], device="cpu")
  recorded = wp.zeros(1, dtype=int, device="cpu")
  wp.launch(_recorded, dim=1, inputs=[tree.id], outputs=[recorded], device="cpu")
  assert depth.numpy()[0, 0] == recorded.numpy()[0] > 16  # a SAH tree's own record
  monkeypatch.setattr(nodes, "STACK", 16)
  with pytest.raises(RuntimeError, match="exceeds the 16-entry traversal stacks"):
    PackedNodes(ids, meshes=False)


# Plain Warp BVHs of every builder, Warp's CUDA LBVH among them -----------------------------------

# (device, builder): Warp builds LBVH trees on CUDA only (its CPU "lbvh" is SAH).
_BUILDERS = [("cpu", "sah"), *([("cuda:0", "lbvh"), ("cuda:0", "sah")] if wp.is_cuda_available() else [])]
# A word no packed half holds (a NaN): what the packed buffer holds before a repack.
_POISON = 0x7FBADBAD
_CUT = 10.0


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(tree);
  if (word == 8) return bvh.primitive_indices[row];
  if (word == 9) return *bvh.root;
  return ((const int*)(word < 4 ? bvh.node_lowers : bvh.node_uppers))[4 * row + word % 4];
  """
)
def _raw(tree: wp.uint64, row: int, word: int) -> int:
  """Word `word` < 8 of node `row` of the tree (its lower then upper half: x, y, z, index | leaf
  bit << 31), the primitive of its leaf slot `row` (8) or its root (9)."""
  ...


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _raw_tree(
  # In:
  tree: wp.uint64,
  # Out:
  meta_out: wp.array1d[int],
  nodes_out: wp.array2d[int],
  prims_out: wp.array1d[int],
) -> None:
  """The tree's (depth the stacks must hold, node capacity, root), its nodes' halves (as many as
  `nodes_out` has rows) and its leaf slots' primitives."""
  row = wp.tid()
  if row == 0:
    meta_out[0] = native.bvh_max_depth(tree)
    meta_out[1] = native.bvh_max_nodes(tree)
    meta_out[2] = _raw(tree, 0, 9)
  if row < nodes_out.shape[0]:
    for word in range(8):
      nodes_out[row, word] = _raw(tree, row, word)
  if row < prims_out.shape[0]:
    prims_out[row] = _raw(tree, row, 8)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _walk_counts(
  # In:
  tree: wp.uint64,
  halves: wp.uint64,
  root: int,
  origin: wp.array1d[wp.vec3],
  direction: wp.array1d[wp.vec3],
  # Out:
  counts: wp.array3d[int],
  drops: wp.array2d[int],
) -> None:
  """Per walk (0 ordered, 1 unordered) and ray: how often each primitive is handed out below
  `root`, and the children a full stack dropped."""
  ray = wp.tid()
  o = origin[ray]
  rcp = nodes.reciprocal(direction[ray])
  near = ordered.NearStack()
  cursor = ordered.Cursor()
  ordered.start_ordered(cursor, tree, halves, root, o, rcp, _CUT)
  primitive = ordered.next_ordered(cursor, near, o, rcp, _CUT)
  while primitive >= 0:
    counts[0, ray, primitive] += 1
    primitive = ordered.next_ordered(cursor, near, o, rcp, _CUT)
  drops[0, ray] = cursor.drops
  walk = cast.Walk()
  stack = cast.WalkStack()
  cast.start_unordered(walk, stack, tree, halves, root, o, rcp, _CUT)
  primitive = cast.next_unordered(walk, stack, o, rcp, _CUT)
  while primitive >= 0:
    counts[1, ray, primitive] += 1
    primitive = cast.next_unordered(walk, stack, o, rcp, _CUT)
  drops[1, ray] = walk.drops


def _raw_nodes(tree: wp.Bvh, nitem: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """(depth, node capacity, root), the (capacity, 8) node words and the (nitem,) slot primitives
  of `tree`."""
  meta = wp.zeros(3, dtype=int, device=tree.device)
  wp.launch(
    _raw_tree,
    dim=1,
    inputs=[tree.id],
    outputs=[meta, wp.zeros((0, 8), dtype=int, device=tree.device), wp.zeros(0, dtype=int, device=tree.device)],
    device=tree.device,
  )
  capacity = int(meta.numpy()[1])
  node = wp.zeros((capacity, 8), dtype=int, device=tree.device)
  prims = wp.zeros(nitem, dtype=int, device=tree.device)
  wp.launch(_raw_tree, dim=max(capacity, nitem), inputs=[tree.id], outputs=[meta, node, prims], device=tree.device)
  return meta.numpy(), node.numpy().view(np.uint32), prims.numpy()


def _reference(
  node: np.ndarray, prims: np.ndarray, root: int, start: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
  """Per ray, how often each primitive lies in a leaf whose box the ray surely enters before
  `_CUT`, and in one it may enter (float64, within 1e-6 of a box face), on an unbounded walk of the
  tree's own nodes from `root`."""
  lower, upper = node[:, :3].view(np.float32).astype(np.float64), node[:, 4:7].view(np.float32).astype(np.float64)
  leaf = node[:, 3] >> 31 == 1
  first, second = node[:, 3] & 0x7FFFFFFF, node[:, 7] & 0x7FFFFFFF
  sure = np.zeros((len(start), len(prims)), np.int64)
  maybe = np.zeros_like(sure)
  for ray, (o, v) in enumerate(zip(start.astype(np.float64), d.astype(np.float64), strict=True)):
    pending = [(root, True)]
    while pending:
      i, surely = pending.pop()
      with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = (lower[i] - o) / v, (upper[i] - o) / v
      enter = max(np.fmax.reduce(np.fmin(t0, t1)), 0.0)
      leave = min(np.fmin.reduce(np.fmax(t0, t1)), _CUT)
      if leave < enter - 1e-6:
        continue
      surely = surely and leave > enter + 1e-6
      if leaf[i]:
        maybe[ray, prims[first[i] : second[i]]] += 1
        if surely:
          sure[ray, prims[first[i] : second[i]]] += 1
      else:
        pending += [(int(first[i]), surely), (int(second[i]), surely)]
  return sure, maybe


def _assert_written(node: np.ndarray, root: int, packed: PackedNodes) -> None:
  """Asserts that the packed row of every inner node the root reaches is written (the walks would
  read a poisoned row's words as children)."""
  rows = packed.halves.numpy().view(np.uint32)
  leaf = node[:, 3] >> 31 == 1
  pending = [root]
  while pending:
    i = pending.pop()
    if not leaf[i]:
      assert not np.any(rows[4 * i : 4 * i + 4] == _POISON), f"node {i}'s packed children not written"
      pending += [int(node[i, 3] & 0x7FFFFFFF), int(node[i, 7] & 0x7FFFFFFF)]


def _box_set(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray]:
  """`n` boxes across the x axis, random along it; for n = 100, nested boxes of one centre (one
  Morton code: an LBVH ladder, packed into one leaf from 32 levels down)."""
  if n == 100:
    half = np.linspace(0.05, 1.0, n)[:, None] * np.array([1.0, 0.5, 0.3])
    return (-half).astype(np.float32), half.astype(np.float32)
  x = rng.uniform(-1.0, 1.0, n)
  lo = np.stack([x, -rng.uniform(0.01, 0.5, n), -rng.uniform(0.01, 0.5, n)], 1)
  hi = np.stack([x + rng.uniform(0.0, 0.3, n), rng.uniform(0.01, 0.5, n), rng.uniform(0.01, 0.5, n)], 1)
  return lo.astype(np.float32), hi.astype(np.float32)


@pytest.mark.parametrize(("device", "constructor"), _BUILDERS)
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 17, 100, 1000])
def test_packed_walks_of_plain_bvhs_hand_out_every_candidate_once(device: str, constructor: str, grouped: bool, n: int) -> None:
  """A plain Warp BVH (the scene trees' kind) through `PackedNodes`: from its root and, grouped,
  from each group's root, the ordered and unordered walks over its packed children (poisoned
  before every pack) hand out each primitive whose leaf box a ray enters once, as an unbounded walk
  of the tree's own nodes does, with no child dropped by a full stack; after a refit and `refresh`
  too. The ray along the x axis enters every box."""
  rng = np.random.default_rng(n)
  lo, hi = _box_set(rng, n)
  groups = rng.integers(0, 3, n).astype(np.int32) if grouped else None
  start = np.concatenate([[[-3.0, 0.0, 0.0], [-3.0, 5.0, 0.0]], 3.0 * rng.normal(size=(62, 3))]).astype(np.float32)
  target = np.concatenate([[[1.0, 0.0, 0.0], [1.0, 5.0, 0.0]], rng.uniform(-1.0, 1.0, (62, 3))])
  d = ((target - start) / np.linalg.norm(target - start, axis=1, keepdims=True)).astype(np.float32)
  with wp.ScopedDevice(device):
    lower, upper = wp.array(lo, dtype=wp.vec3), wp.array(hi, dtype=wp.vec3)
    tree = wp.Bvh(lower, upper, constructor=constructor, groups=None if groups is None else wp.array(groups, dtype=int))
    packed = PackedNodes(wp.array([tree.id], dtype=wp.uint64), meshes=False)
    origin, direction = wp.array(start, dtype=wp.vec3), wp.array(d, dtype=wp.vec3)
    roots = wp.zeros(3, dtype=int)
    for refit in (False, True):
      if refit:
        lower.assign(1.1 * lo + rng.uniform(-0.005, 0.0, lo.shape).astype(np.float32))
        upper.assign(1.1 * hi + rng.uniform(0.0, 0.005, hi.shape).astype(np.float32))
        tree.refit()
      packed.halves.assign(np.full(packed.halves.shape, _POISON, np.uint32).view(np.float32))
      packed.refresh()
      raw, node, prims = _raw_nodes(tree, n)
      _assert_written(node, int(raw[2]), packed)
      below = [(int(raw[2]), np.ones(n, bool))]
      if groups is not None:
        wp.launch(_group_roots, dim=3, inputs=[tree.id], outputs=[roots])
        below += [(int(r), groups == g) for g, r in enumerate(roots.numpy()) if r >= 0]
      for root, members in below:
        counts = wp.zeros((2, len(start), n), dtype=int)
        drops = wp.zeros((2, len(start)), dtype=int)
        wp.launch(
          _walk_counts,
          dim=len(start),
          inputs=[tree.id, wp.uint64(int(packed.host_addresses[0])), root, origin, direction],
          outputs=[counts, drops],
        )
        sure, maybe = _reference(node, prims, root, start, d)
        got = counts.numpy()
        np.testing.assert_array_equal(drops.numpy(), 0)
        np.testing.assert_array_equal(got[:, 0], np.broadcast_to(members.astype(int), (2, n)), err_msg=f"axis ray, root {root}")
        np.testing.assert_array_equal(got[:, 1], 0)
        assert np.all(got <= 1) and np.all(got >= sure) and np.all(got <= maybe), f"root {root}, refit {refit}"


@wp.kernel(module="unique", enable_backward=False)
def _group_roots(
  # In:
  tree: wp.uint64,
  # Out:
  root_out: wp.array1d[int],
) -> None:
  """Root of group g of the tree (-1: none)."""
  g = wp.tid()
  root_out[g] = wp.bvh_get_group_root(tree, g)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _depths(
  # In:
  trees: wp.array1d[wp.uint64],
  meshes: wp.array1d[wp.uint64],
  # Out:
  depth_out: wp.array2d[int],
) -> None:
  """The depth the stacks must hold of each plain tree (row 0) and mesh BVH (row 1)."""
  i = wp.tid()
  depth_out[0, i] = native.bvh_max_depth(trees[i])
  depth_out[1, i] = native.mesh_max_depth(meshes[i])


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _recorded(
  # In:
  tree: wp.uint64,
  # Out:
  depth_out: wp.array1d[int],
) -> None:
  """The depth Warp recorded for the tree (`max_depth`)."""
  depth_out[0] = _depth(tree)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="Warp builds LBVH trees on CUDA only")
def test_lbvh_trees_need_the_stack_their_build_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
  """Warp's CUDA LBVH builder records no depth (a plain tree's field is left uninitialised, a
  mesh's zero): both kinds of LBVH tree report the bound of their build, BVH_QUERY_STACK_SIZE
  (32), an empty id 0; 32-entry traversal stacks take them, 31-entry ones refuse them. A SAH tree
  reports its recorded depth."""
  rng = np.random.default_rng(10)
  lo, hi = _box_set(rng, 1000)
  points = rng.uniform(-1.0, 1.0, (300, 3)).astype(np.float32)
  with wp.ScopedDevice("cuda:0"):
    lower, upper = wp.array(lo, dtype=wp.vec3), wp.array(hi, dtype=wp.vec3)
    lbvh = wp.Bvh(lower, upper, constructor="lbvh")
    sah = wp.Bvh(lower, upper, constructor="sah")
    mesh = wp.Mesh(
      points=wp.array(points, dtype=wp.vec3),
      indices=wp.array(np.arange(300, dtype=np.int32), dtype=wp.int32),
      bvh_constructor="lbvh",
      bvh_leaf_size=2,
    )
    trees = wp.array([lbvh.id, 0, sah.id], dtype=wp.uint64)
    meshes = wp.array([mesh.id, 0, 0], dtype=wp.uint64)
    depth = wp.zeros((2, 3), dtype=int)
    wp.launch(_depths, dim=3, inputs=[trees, meshes], outputs=[depth])
    recorded = wp.zeros(1, dtype=int)
    wp.launch(_recorded, dim=1, inputs=[sah.id], outputs=[recorded])
    np.testing.assert_array_equal(depth.numpy(), [[32, 0, int(recorded.numpy()[0])], [32, 0, 0]])
    plain, meshed = wp.array([lbvh.id], dtype=wp.uint64), wp.array([mesh.id], dtype=wp.uint64)
    PackedNodes(plain, meshes=False)
    PackedNodes(meshed, meshes=True)
    monkeypatch.setattr(nodes, "STACK", 31)
    with pytest.raises(RuntimeError, match="exceeds the 31-entry traversal stacks"):
      PackedNodes(plain, meshes=False)
    with pytest.raises(RuntimeError, match="exceeds the 31-entry traversal stacks"):
      PackedNodes(meshed, meshes=True)
