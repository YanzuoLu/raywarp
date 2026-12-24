"""A warp leaves a traversal whole: the lanes that enter a mesh query or a walk over the scene tree
together go on together behind it (`trace.accel.nodes`, loop exits). The compiler counts on it: it
keeps values of the code behind the loop in registers that all lanes of a warp share."""

from typing import Final

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels import native
from raywarp.core.trace.accel import cast, nodes, ordered
from raywarp.core.trace.accel.packed import PackedNodes

_OPTIONS: Final = {"extra_build_options": nodes.BUILD_OPTIONS, "fast_math": True}
_WIDTH: Final = 2048
_QUERIES: Final = ("closest", "any", "walk")
_WALKS: Final = ("unordered", "ordered")


@wp.func_native("""
#if defined(__CUDA_ARCH__)
return (int)__activemask();
#else
return 1;
#endif
""")
def _lanes() -> int:
  """The lanes of the warp that run this instruction together."""
  ...


@wp.func
def _direction(i: int) -> wp.vec3:
  """Ray i of a pinhole view whose warps are tiles of 8 x 4 pixels."""
  tile = i // 32
  x = (tile % (_WIDTH // 8)) * 8 + i % 8
  y = (tile // (_WIDTH // 8)) * 4 + (i % 32) // 8
  return wp.normalize(wp.vec3((float(x) + 0.5) / float(_WIDTH) - 0.5, (float(y) + 0.5) / float(_WIDTH) - 0.5, -1.0))


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def _mesh_queries(
  # In:
  mesh: wp.uint64,
  halves: wp.uint64,
  origin: wp.vec3,
  # Out:
  split: wp.array[int],
  hits: wp.array[int],
):
  """Counts the lanes that come out of each of `_QUERIES` with others than they went in with."""
  direction = _direction(wp.tid())
  lanes = _lanes()
  closest = native.mesh_closest(mesh, halves, origin, direction, 1.0e30, -1, False, wp.uint64(0)).t >= 0.0
  if _lanes() != lanes:
    wp.atomic_add(split, 0, 1)
  lanes = _lanes()
  occluded = native.mesh_any(mesh, halves, origin, direction, 1.0e30, -1, wp.uint64(0))
  if _lanes() != lanes:
    wp.atomic_add(split, 1, 1)
  walk = nodes.MeshWalk()
  nodes.mesh_walk_start(walk, mesh, 1.0e30, -1)
  lanes = _lanes()
  crossed = nodes.mesh_walk_next(walk, mesh, halves, origin, direction, False, wp.uint64(0))
  if _lanes() != lanes:
    wp.atomic_add(split, 2, 1)
  wp.atomic_add(hits, 0, int(closest))
  wp.atomic_add(hits, 1, int(occluded))
  wp.atomic_add(hits, 2, int(crossed))


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def _tree_walks(
  # In:
  tree: wp.uint64,
  halves: wp.uint64,
  root: int,
  origin: wp.vec3,
  # Out:
  split: wp.array[int],
  hits: wp.array[int],
):
  """Counts the lanes that come out of each of `_WALKS` with others than they went in with."""
  rcp = nodes.reciprocal(_direction(wp.tid()))
  walk = cast.Walk()
  stack = cast.WalkStack()
  cast.start_unordered(walk, stack, tree, halves, root, origin, rcp, 1.0e30)
  lanes = _lanes()
  entered = int(0)
  while cast.next_unordered(walk, stack, origin, rcp, 1.0e30) >= 0:
    entered += 1
  if _lanes() != lanes:
    wp.atomic_add(split, 0, 1)
  cursor = ordered.Cursor()
  near = ordered.NearStack()
  ordered.start_ordered(cursor, tree, halves, root, origin, rcp, 1.0e30)
  lanes = _lanes()
  entered_nearest = int(0)
  while ordered.next_ordered(cursor, near, origin, rcp, 1.0e30) >= 0:
    entered_nearest += 1
  if _lanes() != lanes:
    wp.atomic_add(split, 1, 1)
  wp.atomic_add(hits, 0, int(entered > 0))
  wp.atomic_add(hits, 1, int(entered_nearest > 0))


@wp.kernel(module="unique", enable_backward=False)
def _root(
  # In:
  tree: wp.uint64,
  # Out:
  root: wp.array[int],
):
  root[0] = wp.bvh_get_group_root(tree, 0)


def _shell(ntri: int) -> np.ndarray:
  """(ntri, 3, 3) vertices of small random triangles spread over the unit sphere."""
  rng = np.random.default_rng(0)
  centre = rng.normal(size=(ntri, 1, 3))
  centre /= np.linalg.norm(centre, axis=2, keepdims=True)
  size = 2.8 / np.sqrt(ntri)
  return (centre + size * rng.normal(size=(ntri, 3, 3))).astype(np.float32)


def _split(kernel: wp.Kernel, inputs: list, names: tuple[str, ...], *, views: int, block_dim: int) -> dict[str, int]:
  """The lanes split by each of `names` over `views` random views of the shell."""
  rng = np.random.default_rng(1)
  split, hits = (wp.zeros(len(names), dtype=int, device="cuda:0") for _ in range(2))
  for origin in rng.uniform((-1.5, -1.5, 1.0), (1.5, 1.5, 4.0), (views, 3)):
    wp.launch(
      kernel,
      dim=_WIDTH * _WIDTH,
      inputs=[*inputs, wp.vec3(*origin)],
      outputs=[split, hits],
      device="cuda:0",
      block_dim=block_dim,
    )
  assert (hits.numpy() > 0).all()
  return dict(zip(names, split.numpy().tolist(), strict=True))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
def test_warps_leave_mesh_queries_whole() -> None:
  points = _shell(20000)
  mesh = wp.Mesh(
    points=wp.array(points.reshape(-1, 3), dtype=wp.vec3, device="cuda:0"),
    indices=wp.array(np.arange(3 * len(points)), dtype=wp.int32, device="cuda:0"),
    bvh_constructor="cubql",
    bvh_leaf_size=2,
  )
  packed = PackedNodes(wp.array([mesh.id], dtype=wp.uint64, device="cuda:0"), meshes=True)
  split = _split(_mesh_queries, [mesh.id, wp.uint64(int(packed.host_addresses[0]))], _QUERIES, views=200, block_dim=256)
  assert split == dict.fromkeys(_QUERIES, 0)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("block_dim", [64, 256])
def test_warps_leave_tree_walks_whole(block_dim: int) -> None:
  points = _shell(40000)
  tree = wp.Bvh(
    wp.array(points.min(axis=1), dtype=wp.vec3, device="cuda:0"),
    wp.array(points.max(axis=1), dtype=wp.vec3, device="cuda:0"),
    groups=wp.zeros(len(points), dtype=int, device="cuda:0"),
    constructor="sah",
  )
  packed = PackedNodes(wp.array([tree.id], dtype=wp.uint64, device="cuda:0"), meshes=False)
  root = wp.zeros(1, dtype=int, device="cuda:0")
  wp.launch(_root, dim=1, inputs=[tree.id], outputs=[root], device="cuda:0")
  inputs = [tree.id, wp.uint64(int(packed.host_addresses[0])), int(root.numpy()[0])]
  split = _split(_tree_walks, inputs, _WALKS, views=400, block_dim=block_dim)
  assert split == dict.fromkeys(_WALKS, 0)
