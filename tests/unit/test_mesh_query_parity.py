"""Our mesh BLAS queries (`native.mesh_closest` / `mesh_any` over packed children) against Warp's
`mesh_query_ray` / `mesh_query_ray_anyhit` on randomized meshes: closest hits, back-face culling,
group (flex) roots, a full traversal stack (built with a 2-entry stack), and the resumable walk of
alpha-tested meshes (`nodes.mesh_walk_next`) against the queries on the kept faces alone; and the
packed children of every BVH builder's trees (Warp's CUDA LBVH among them) against the trees they
pack and against brute-force hits, built, refit, rebuilt and repacked in a replayed graph."""

from collections.abc import Callable
from typing import Final

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels import native
from raywarp.core.trace.accel import deformable_bvh, nodes
from raywarp.core.trace.accel.packed import PackedNodes

_DEVICES: Final = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
# (device, builder) of the trees: Warp builds LBVH trees on CUDA only (its CPU "lbvh" is SAH).
_BUILDERS: Final = [
  ("cpu", "sah"),
  ("cpu", "cubql"),
  *([("cuda:0", "lbvh"), ("cuda:0", "sah"), ("cuda:0", "cubql")] if wp.is_cuda_available() else []),
]
_FAR: Final = 100.0
_OPTIONS: Final = {"extra_build_options": nodes.BUILD_OPTIONS}
# The same queries with a 4-entry stack: deeper trees fill it.
_SMALL: Final = "#define MJPBR_MESH_STACK 4\n" + nodes.BUILD_OPTIONS.extra_cpu_preamble
_SMALL_OPTIONS: Final = {"extra_build_options": wp.ModuleBuildOptions(extra_cuda_preamble=_SMALL, extra_cpu_preamble=_SMALL)}


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def _ours(
  # In:
  mesh: wp.uint64,
  halves: wp.uint64,
  origin: wp.array[wp.vec3],
  direction: wp.array[wp.vec3],
  root: int,
  cull: wp.bool,
  # Out:
  t_out: wp.array[float],
  face_out: wp.array[int],
  normal_out: wp.array[wp.vec3],
  any_out: wp.array[wp.bool],
):
  """Ray i against the mesh: our closest hit (t -1: none), its face and normal, our any hit."""
  i = wp.tid()
  q = native.mesh_closest(mesh, halves, origin[i], direction[i], _FAR, root, cull, wp.uint64(0))
  t_out[i] = q.t
  face_out[i] = q.face
  normal_out[i] = q.normal
  any_out[i] = native.mesh_any(mesh, halves, origin[i], direction[i], _FAR, root, wp.uint64(0))


@wp.kernel(module="unique", enable_backward=False, module_options=_SMALL_OPTIONS)
def _ours_small_stack(
  # In:
  mesh: wp.uint64,
  halves: wp.uint64,
  origin: wp.array[wp.vec3],
  direction: wp.array[wp.vec3],
  # Out:
  t_out: wp.array[float],
  any_out: wp.array[wp.bool],
):
  """`_ours` (no cull, the root) with a 4-entry stack."""
  i = wp.tid()
  t_out[i] = native.mesh_closest(mesh, halves, origin[i], direction[i], _FAR, -1, False, wp.uint64(0)).t
  any_out[i] = native.mesh_any(mesh, halves, origin[i], direction[i], _FAR, -1, wp.uint64(0))


@wp.kernel(module="unique", enable_backward=False, module_options=_OPTIONS)
def _walk(
  # In:
  mesh: wp.uint64,
  halves: wp.uint64,
  origin: wp.array[wp.vec3],
  direction: wp.array[wp.vec3],
  cull: wp.bool,
  ignored: int,
  # Out:
  t_out: wp.array[float],
  face_out: wp.array[int],
  normal_out: wp.array[wp.vec3],
  any_out: wp.array[wp.bool],
):
  """The walk's closest and any hit of ray i, ignoring the faces f with f % `ignored` == 0 (as an
  alpha test would; 0: none)."""
  i = wp.tid()
  walk = nodes.MeshWalk()
  nodes.mesh_walk_start(walk, mesh, _FAR, -1)
  t_out[i] = -1.0
  face_out[i] = -1
  while nodes.mesh_walk_next(walk, mesh, halves, origin[i], direction[i], cull, wp.uint64(0)):
    if ignored == 0 or walk.face % ignored != 0:
      t_out[i] = walk.t
      face_out[i] = walk.face
      normal_out[i] = walk.normal
      walk.limit = walk.t
  nodes.mesh_walk_start(walk, mesh, _FAR, -1)
  any_out[i] = False
  while nodes.mesh_walk_next(walk, mesh, halves, origin[i], direction[i], False, wp.uint64(0)):
    if ignored == 0 or walk.face % ignored != 0:
      any_out[i] = True
      break


@wp.kernel(module="unique", enable_backward=False)
def _warps(
  # In:
  mesh: wp.uint64,
  origin: wp.array[wp.vec3],
  direction: wp.array[wp.vec3],
  root: int,
  # Out:
  t_out: wp.array[float],
  face_out: wp.array[int],
  normal_out: wp.array[wp.vec3],
  any_out: wp.array[wp.bool],
):
  """Ray i against the mesh: Warp's closest hit (t -1: none), face, unit normal, any hit."""
  i = wp.tid()
  q = wp.mesh_query_ray(mesh, origin[i], direction[i], _FAR, root)
  t_out[i] = wp.where(q.result, q.t, -1.0)
  face_out[i] = wp.where(q.result, q.face, -1)
  normal_out[i] = wp.where(q.result, wp.normalize(q.normal), wp.vec3(0.0))
  any_out[i] = wp.mesh_query_ray_anyhit(mesh, origin[i], direction[i], _FAR, root)


def _soup(rng: np.random.Generator, ntri: int) -> tuple[np.ndarray, np.ndarray]:
  """(3 ntri, 3) vertices, (ntri, 3) indices: random triangles of mixed sizes in the unit cube,
  a few slivers and coplanar pairs (the watertight test's edge cases)."""
  centre = rng.uniform(-1, 1, (ntri, 1, 3))
  size = np.exp(rng.uniform(np.log(0.01), np.log(0.5), (ntri, 1, 1)))
  tris = centre + size * rng.normal(size=(ntri, 3, 3))
  tris[: ntri // 20, 2] = 0.5 * (tris[: ntri // 20, 0] + tris[: ntri // 20, 1]) + 1e-4  # slivers
  tris[ntri // 20 : ntri // 10, :, 2] = 0.25  # coplanar at z = 0.25
  return tris.reshape(-1, 3).astype(np.float32), np.arange(3 * ntri).astype(np.int32).reshape(-1, 3)


def _rays(rng: np.random.Generator, n: int, direction: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
  """n rays from a sphere of radius 3 towards the unit cube (all along `direction` if given)."""
  start = rng.normal(size=(n, 3))
  start = 3.0 * start / np.linalg.norm(start, axis=1, keepdims=True)
  if direction is None:
    d = rng.uniform(-0.8, 0.8, (n, 3)) - start
  else:
    d = np.broadcast_to(direction, (n, 3)).copy()
    start = rng.uniform(-1.2, 1.2, (n, 3)) - 3.0 * direction
  return start.astype(np.float32), (d / np.linalg.norm(d, axis=1, keepdims=True)).astype(np.float32)


def _mesh(
  points: np.ndarray, indices: np.ndarray, groups: np.ndarray | None = None, *, constructor: str | None = None
) -> wp.Mesh:
  """A BLAS over `points` / `indices` with `constructor`, by default as the scene builds them:
  cubql, or with `groups` (one per world) a flex's (`trace.accel.deformable_bvh`: SAH); leaf size
  2."""
  if constructor is None:
    constructor = "cubql" if groups is None else deformable_bvh.CONSTRUCTOR
  return wp.Mesh(
    points=wp.array(points, dtype=wp.vec3),
    indices=wp.array(indices.ravel(), dtype=wp.int32),
    groups=None if groups is None else wp.array(groups, dtype=int),
    bvh_constructor=constructor,
    bvh_leaf_size=2,
  )


def _query(mesh: wp.Mesh, start: np.ndarray, d: np.ndarray, *, root: int = -1, cull: bool = False):
  """((t, face, normal, any) ours, (t, face, normal, any) Warp's) of the rays."""
  ids = wp.array([mesh.id], dtype=wp.uint64)
  packed = PackedNodes(ids, meshes=True)
  n = len(start)
  origin, direction = wp.array(start, dtype=wp.vec3), wp.array(d, dtype=wp.vec3)
  results = []
  for kernel, extra in ((_ours, [wp.uint64(int(packed.host_addresses[0]))]), (_warps, [])):
    out = [wp.zeros(n, dtype=float), wp.zeros(n, dtype=int), wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.bool)]
    inputs = [mesh.id, *extra, origin, direction, root] + ([cull] if kernel is _ours else [])
    wp.launch(kernel, dim=n, inputs=inputs, outputs=out)
    results.append(tuple(a.numpy() for a in out))
  return results


def _same_closest(t: np.ndarray, other: np.ndarray) -> np.ndarray:
  """Asserts that closest hits `t` on one tree and `other` on another tree of the same
  triangles agree: the same rays hit, at the same distance up to one float ulp (a near tie, e.g.
  coplanar triangles, can be skipped by its box's rounded entry distance in one tree only).
  Returns where they are bit-identical (nearly all)."""
  np.testing.assert_array_equal(t > 0, other > 0)
  np.testing.assert_allclose(t, other, rtol=2e-7)
  same = t == other
  assert same.mean() > 0.99
  return same & (t > 0)


def _same_as_warps(device: str, ntri: int, ours: tuple[np.ndarray, ...], warps: tuple[np.ndarray, ...]) -> None:
  """Asserts that our query (t, face, normal, any hit) and Warp's (`_query`) on the same tree of
  `_soup(rng, ntri)` agree: the same rays hit, with the same any hits, at distances equal up to how
  the two triangle tests round, and where those are bit for bit the faces and normals are.

  On the CPU the tests round alike, but where two of the soup's coplanar triangles tie (either is
  the closest, a few ulps apart): a relative 2e-7, 99 % bit for bit. On CUDA the compiler
  contracts their products into multiply-adds otherwise: about 30 % of the distances differ by a
  few float32 ulps (a relative 2e-6, half of them bit for bit), and so do the boxes' entry
  distances, which can order the visits of two coplanar triangles at one distance otherwise (the
  other face reported at a bit-identical distance)."""
  t, face, normal, hit = ours
  wt, wface, wnormal, whit = warps
  cuda = wp.get_device(device).is_cuda
  np.testing.assert_array_equal(t > 0, wt > 0)
  np.testing.assert_array_equal(hit, whit)
  np.testing.assert_allclose(t, wt, rtol=2e-6 if cuda else 2e-7)
  same = t == wt
  assert same.mean() > (0.5 if cuda else 0.99)
  same &= t > 0
  tie = np.zeros(ntri, bool)
  if cuda:
    tie[ntri // 20 : ntri // 10] = True  # the soup's coplanar triangles
  differ = same & (face != wface)
  assert np.all(tie[face[differ]] & tie[wface[differ]]), (face[differ], wface[differ])
  one = same & (face == wface)
  np.testing.assert_allclose(normal[one], wnormal[one], atol=1e-6)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_closest_and_any_hit_match_warps(device: str, seed: int) -> None:
  """The t, face and normal of `mesh_query_ray` (`_same_as_warps`), the any hit of its any-hit
  query, on random triangle soups."""
  rng = np.random.default_rng(seed)
  with wp.ScopedDevice(device):
    mesh = _mesh(*_soup(rng, 3000))
    ours, warps = _query(mesh, *_rays(rng, 4096))
  t, _, _, hit = ours
  assert (t > 0).mean() > 0.3  # most rays meet the soup
  _same_as_warps(device, 3000, ours, warps)
  np.testing.assert_array_equal(hit, t > 0)


@pytest.mark.parametrize("device", _DEVICES)
def test_culling_is_the_closest_front_face(device: str) -> None:
  """Parallel rays: culling back faces gives Warp's closest hit on the front faces alone."""
  rng = np.random.default_rng(3)
  points, indices = _soup(rng, 3000)
  direction = np.array([0.3, -0.5, -0.8]) / np.sqrt(0.98)  # unit
  tri = points[indices]
  front = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) @ direction < 0.0
  with wp.ScopedDevice(device):
    start, d = _rays(rng, 4096, direction)
    (t, face, _, _), _ = _query(_mesh(points, indices), start, d, cull=True)
    _, (wt, wface, _, _) = _query(_mesh(points, indices[front]), start, d)
  assert (t > 0).mean() > 0.3
  same = _same_closest(t, wt)
  np.testing.assert_array_equal(face[same], np.flatnonzero(front)[wface[same]])


@pytest.mark.parametrize("device", _DEVICES)
def test_group_roots_query_their_group_only(device: str) -> None:
  """A grouped mesh (one group per world, as a flex's): a query below a group's root gives Warp's
  result for that root, and that of the group's triangles alone."""
  rng = np.random.default_rng(4)
  points, indices = _soup(rng, 2000)
  groups = rng.integers(0, 3, len(indices)).astype(np.int32)
  with wp.ScopedDevice(device):
    mesh = _mesh(points, indices, groups)
    roots = wp.zeros(3, dtype=int)
    wp.launch(_group_roots, dim=3, inputs=[mesh.id], outputs=[roots])
    start, d = _rays(rng, 2048)
    for g, root in enumerate(roots.numpy()):
      ours, warps = _query(mesh, start, d, root=int(root))
      _same_as_warps(device, 2000, ours, warps)
      t, face, _, _ = ours
      assert np.all(groups[face[t > 0]] == g)
      (alone, _, _, _), _ = _query(_mesh(points, indices[groups == g]), start, d)
      _same_closest(t, alone)


@wp.kernel(module="unique", enable_backward=False)
def _group_roots(
  # In:
  mesh: wp.uint64,
  # Out:
  root_out: wp.array[int],
):
  """Root node of group g of the mesh."""
  g = wp.tid()
  root_out[g] = wp.mesh_get_group_root(mesh, g)


def test_a_full_stack_drops_the_far_child_and_goes_on() -> None:
  """With a 4-entry stack the 3000-triangle tree (over 10 levels) fills it: the queries drop the
  far child and go on. Hits stay real (never closer than the closest) and nearly every ray that
  meets the mesh still finds a hit; ending the query at a full stack (as Warp's does) found 2.6 %
  of them on this mesh."""
  rng = np.random.default_rng(5)
  with wp.ScopedDevice("cpu"):
    mesh = _mesh(*_soup(rng, 3000))
    start, d = _rays(rng, 4096)
    (t, _, _, hit), _ = _query(mesh, start, d)
    packed = PackedNodes(wp.array([mesh.id], dtype=wp.uint64), meshes=True)
    small_t, small_any = wp.zeros(len(start), dtype=float), wp.zeros(len(start), dtype=wp.bool)
    inputs = [mesh.id, wp.uint64(int(packed.host_addresses[0])), wp.array(start, dtype=wp.vec3), wp.array(d, dtype=wp.vec3)]
    wp.launch(_ours_small_stack, dim=len(start), inputs=inputs, outputs=[small_t, small_any])
  small, small_hit = small_t.numpy(), small_any.numpy()
  assert not np.any(small_hit & ~hit) and not np.any((small > 0) & ~hit)  # never a hit that is not there
  found = small > 0
  assert np.all(small[found] >= t[found])
  assert found[hit].mean() > 0.95
  assert small_hit[hit].mean() > 0.95


@wp.func_native("return *wp::mesh_get(mesh).bvh.root;")
def _root(
  # In:
  mesh: wp.uint64,
) -> int:
  """The root node index of the mesh's BVH."""
  ...


@wp.kernel(module="unique", enable_backward=False)
def _roots(
  # In:
  mesh: wp.uint64,
  # Out:
  root_out: wp.array[int],
):
  """The root node index of the mesh's BVH."""
  root_out[0] = _root(mesh)


def _depth(mesh: wp.Mesh) -> int:
  """Levels of the mesh's tree, from its packed children: the deepest leaf's depth below the root
  (root = 0)."""
  packed = PackedNodes(wp.array([mesh.id], dtype=wp.uint64), meshes=True)
  root = wp.zeros(1, dtype=int)
  wp.launch(_roots, dim=1, inputs=[mesh.id], outputs=[root])
  halves = packed.halves.numpy().view(np.uint32).reshape(-1, 4, 4)  # (node, half, xyz + i|b)
  word = halves[:, [0, 2], 3]  # both children's lower halves: index | leaf bit
  inner: np.ndarray = np.right_shift(word, 31) == 0
  depth, level = 0, root.numpy()
  while len(level) and depth <= 64:
    level = np.unique((word[level] & 0x7FFFFFFF)[inner[level]])  # a broken tree's repeats once
    depth += 1
  return depth


@pytest.mark.parametrize(
  ("device", "constructor"), [(d, None) for d in _DEVICES] + [(d, "lbvh") for d in _DEVICES if d != "cpu"]
)
def test_scene_builders_trees_fit_the_stack(device: str, constructor: str | None) -> None:
  """The mesh queries' 32-entry stack holds one far sibling per level: the BLAS builders' trees
  (cubql, as the scene's; SAH, as a flex's; LBVH) stay within 32 levels, also on a degenerate mesh
  (triangles at geometrically shrinking distances, a classic deep-tree input)."""
  rng = np.random.default_rng(6)
  scale = 2.0 ** -np.arange(100).astype(np.float64)
  chain = (scale[:, None, None] * (1.0 + 0.1 * rng.normal(size=(100, 3, 3)))).astype(np.float32)
  for points, indices in (_soup(rng, 20000), (chain.reshape(-1, 3), np.arange(300).astype(np.int32).reshape(-1, 3))):
    for groups in (None, np.zeros(len(indices), np.int32)):
      with wp.ScopedDevice(device):
        depth = _depth(_mesh(points, indices, groups, constructor=constructor))
      assert 1 < depth <= 32, (depth, groups is None)


def _walked(mesh: wp.Mesh, start: np.ndarray, d: np.ndarray, *, cull: bool, ignored: int):
  """(t, face, normal, any) of the walk over `mesh`, ignoring faces f % `ignored` == 0."""
  ids = wp.array([mesh.id], dtype=wp.uint64)
  packed = PackedNodes(ids, meshes=True)
  n = len(start)
  out = [wp.zeros(n, dtype=float), wp.zeros(n, dtype=int), wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.bool)]
  inputs = [mesh.id, wp.uint64(int(packed.host_addresses[0])), wp.array(start, dtype=wp.vec3), wp.array(d, dtype=wp.vec3)]
  wp.launch(_walk, dim=n, inputs=[*inputs, cull, ignored], outputs=out)
  return tuple(a.numpy() for a in out)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("cull", [False, True])
def test_walk_without_ignored_faces_is_the_closest_query(device: str, cull: bool) -> None:
  """Accepting every candidate, the walk gives `mesh_closest`'s hit bit for bit."""
  rng = np.random.default_rng(4)
  with wp.ScopedDevice(device):
    mesh = _mesh(*_soup(rng, 3000))
    start, d = _rays(rng, 4096)
    (t, face, normal, hit), _ = _query(mesh, start, d, cull=cull)
    wt, wface, wnormal, whit = _walked(mesh, start, d, cull=cull, ignored=0)
  assert (t > 0).mean() > 0.3
  np.testing.assert_array_equal(wt, t)
  np.testing.assert_array_equal(wface, face)
  np.testing.assert_allclose(wnormal[t > 0], normal[t > 0], atol=1e-6)
  np.testing.assert_array_equal(whit, hit)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("cull", [False, True])
def test_walk_ignoring_faces_is_the_query_on_the_kept_faces(device: str, cull: bool) -> None:
  """Ignoring every third face (an alpha test's rejections), the walk's closest and any hit are
  those of the mesh without those faces; the ignored layers in front cost no restart."""
  rng = np.random.default_rng(5)
  points, indices = _soup(rng, 3000)
  kept = np.arange(len(indices)) % 3 != 0
  with wp.ScopedDevice(device):
    start, d = _rays(rng, 4096)
    wt, wface, _, whit = _walked(_mesh(points, indices), start, d, cull=cull, ignored=3)
    (t, face, _, hit), _ = _query(_mesh(points, indices[kept]), start, d, cull=cull)
  assert (t > 0).mean() > 0.3
  same = _same_closest(wt, t)
  # Equal distances: the same face, except exact ties (coplanar faces) visited in another order.
  assert (wface[same] == np.flatnonzero(kept)[face[same]]).mean() > 0.999
  np.testing.assert_array_equal(whit, hit)


# Packed children of every builder's trees -------------------------------------------------------

# A word no packed half holds (a NaN): what the packed buffer holds before a repack.
_POISON: Final = 0x7FBADBAD


@wp.func_native(
  """
  const wp::BVH bvh = mesh ? wp::mesh_get(tree).bvh : wp::bvh_get(tree);
  if (field == 0) return bvh.max_nodes;
  if (field == 1) return bvh.num_items;
  return *bvh.root;
  """
)
def _tree_field(
  # In:
  tree: wp.uint64,
  mesh: int,
  field: int,
) -> int:
  """Field `field` of tree `tree` (a mesh's BVH when `mesh` != 0): 0 its node capacity, 1 its item
  count, 2 its root."""
  ...


@wp.func_native(
  """
  const wp::BVH bvh = mesh ? wp::mesh_get(tree).bvh : wp::bvh_get(tree);
  if (word == 8) return bvh.primitive_indices[row];
  return ((const int*)(word < 4 ? bvh.node_lowers : bvh.node_uppers))[4 * row + word % 4];
  """
)
def _tree_word(
  # In:
  tree: wp.uint64,
  mesh: int,
  row: int,
  word: int,
) -> int:
  """Word `word` < 8 of node `row` (its lower then upper half: x, y, z, index | leaf bit << 31) or,
  for word 8, the primitive of leaf slot `row` of tree `tree` (a mesh's BVH when `mesh` != 0)."""
  ...


@wp.kernel(module="unique", enable_backward=False)
def _tree_fields(
  # In:
  tree: wp.uint64,
  mesh: int,
  # Out:
  fields_out: wp.array1d[int],
):
  """Fields 0, 1 and 2 (`_tree_field`) of the tree."""
  k = wp.tid()
  fields_out[k] = _tree_field(tree, mesh, k)


@wp.kernel(module="unique", enable_backward=False)
def _tree_words(
  # In:
  tree: wp.uint64,
  mesh: int,
  # Out:
  nodes_out: wp.array2d[int],
  prims_out: wp.array1d[int],
):
  """The halves of every node of the tree and the primitive of every leaf slot."""
  row = wp.tid()
  if row < nodes_out.shape[0]:
    for word in range(8):
      nodes_out[row, word] = _tree_word(tree, mesh, row, word)
  if row < prims_out.shape[0]:
    prims_out[row] = _tree_word(tree, mesh, row, 8)


def _assert_packed(
  tree: int,
  packed: PackedNodes,
  *,
  points: np.ndarray | None = None,
  indices: np.ndarray | None = None,
  repack: Callable[[], None] | None = None,
) -> None:
  """Fills `packed` (the packed children of the one tree `tree`: a mesh's BVH when `points` and
  `indices` are given, else a Warp BVH) with poison, repacks it (`repack`, by default
  `packed.refresh`), and asserts that from the tree's root on every inner node's packed row holds
  both children's halves as the tree does (an inner child's own index in its lower half,
  `nodes.pack_node`), that the leaves reached cover every leaf slot once and, for a mesh, that
  every slot's row holds its triangle and primitive (`nodes.mesh_pack_node`). Rows the root does
  not reach (a leaf's, a node's below a packed leaf) are not read."""
  mesh = int(points is not None)
  device = packed.halves.device
  fields = wp.zeros(3, dtype=int, device=device)
  wp.launch(_tree_fields, dim=3, inputs=[tree, mesh], outputs=[fields], device=device)
  max_nodes, nitem, root = (int(x) for x in fields.numpy())
  words = wp.zeros((max_nodes, 8), dtype=int, device=device)
  prims = wp.zeros(nitem, dtype=int, device=device)
  wp.launch(_tree_words, dim=max(max_nodes, nitem), inputs=[tree, mesh], outputs=[words, prims], device=device)
  node = words.numpy().view(np.uint32)
  packed.halves.assign(np.full(packed.halves.shape, _POISON, np.uint32).view(np.float32))
  (repack or packed.refresh)()
  rows = packed.halves.numpy().view(np.uint32)  # one half per row
  leaf = node[:, 3] >> 31 == 1
  first, second = node[:, 3] & 0x7FFFFFFF, node[:, 7] & 0x7FFFFFFF  # the children, or a leaf's slots
  reached = np.zeros(nitem, np.int64)
  pending = [root]
  while pending:
    i = pending.pop()
    if leaf[i]:
      reached[first[i] : second[i]] += 1
      continue
    for k, child in enumerate((int(first[i]), int(second[i]))):
      lower, upper = node[child, :4].copy(), node[child, 4:].copy()
      if not leaf[child]:
        lower[3] = child
        upper[3] &= 0x80000000
      pending.append(child)
      np.testing.assert_array_equal(rows[4 * i + 2 * k : 4 * i + 2 * k + 2], [lower, upper], err_msg=f"node {i} child {k}")
  np.testing.assert_array_equal(reached, 1, err_msg="leaf slots reached from the root")
  if points is not None and indices is not None:
    slot_prim = prims.numpy()
    tris = rows[4 * max_nodes : 4 * max_nodes + 3 * nitem].reshape(nitem, 3, 4)
    np.testing.assert_array_equal(tris[..., :3].view(np.float32), points[indices[slot_prim]])
    np.testing.assert_array_equal(tris[:, 0, 3], slot_prim)
    np.testing.assert_array_equal(tris[:, 1:, 3], 0)


def _triangles(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """(3 n, 3) vertices and (n, 3) indices of the (n, 3, 3) triangles `tri`."""
  return tri.reshape(-1, 3).astype(np.float32), np.arange(3 * len(tri), dtype=np.int32).reshape(-1, 3)


def _unit(v: np.ndarray) -> np.ndarray:
  return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _shape(name: str, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
  """Meshes that shape trees apart: `_soup`s of 1 to 17 triangles and of 1000 (no power of two);
  100 triangles scaled about one box centre, off the plane through it (one Morton code for all: a
  ladder, which an LBVH packs into one leaf from 32 levels down; distinct depths along a ray); 30
  coincident copies of each of 3 triangles; 300 slivers 1 to 2 long and 1e-6 to 1e-3 wide."""
  if name.isdigit():
    return _soup(rng, int(name))
  if name == "same_centre":
    base = np.array([[-1.0, -1.0, 0.2], [1.0, -1.0, -0.2], [-1.0, 1.0, 0.0]])  # its box centre: 0
    return _triangles(np.linspace(0.3, 1.0, 100)[:, None, None] * base)
  if name == "coincident":
    return _triangles(np.repeat(_soup(rng, 3)[0].reshape(3, 3, 3), 30, axis=0))
  n = 300
  centre = rng.uniform(-0.8, 0.8, (n, 3))
  axis = _unit(rng.normal(size=(n, 3)))
  side = _unit(np.cross(axis, rng.normal(size=(n, 3))))
  half = rng.uniform(0.5, 1.0, (n, 1))
  width = np.exp(rng.uniform(np.log(1e-6), np.log(1e-3), (n, 1)))
  return _triangles(np.stack([centre - half * axis, centre + half * axis, centre + width * side], axis=1))


_SHAPES: Final = ("1", "2", "3", "4", "17", "1000", "same_centre", "coincident", "slivers")


def _probe_rays(rng: np.random.Generator, points: np.ndarray, indices: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
  """`n` rays from a sphere of radius 3: half towards random points of the triangles, an eighth
  each through their vertices and edge midpoints, a quarter through the unit cube; then 64 in the
  planes of triangles, along one of their edges."""
  tri = points[indices].astype(np.float64)
  k = rng.integers(0, len(tri), n)
  target = np.einsum("nk,nkd->nd", rng.dirichlet(np.ones(3), n), tri[k])
  q = n // 8
  corner = rng.integers(0, 3, 2 * q)
  target[:q] = tri[k[:q], corner[:q]]
  target[q : 2 * q] = 0.5 * (tri[k[q : 2 * q], corner[q:]] + tri[k[q : 2 * q], (corner[q:] + 1) % 3])
  target[n - 2 * q :] = rng.uniform(-1.0, 1.0, (2 * q, 3))
  start = 3.0 * _unit(rng.normal(size=(n, 3)))
  j = rng.integers(0, len(tri), 64)
  edge = _unit(tri[j, 1] - tri[j, 0])
  start = np.concatenate([start, tri[j, 0] - 2.0 * edge])
  d = np.concatenate([_unit(target - start[:n]), edge])
  return start.astype(np.float32), d.astype(np.float32)


def _ray_triangle(o: np.ndarray, d: np.ndarray, tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Float64 (distance, edge margin, |cos|) of rays (o, d) across the planes of triangles `tri`
  (broadcast: (..., 3) rays, (..., 3, 3) triangles): the distance along the ray to the plane, the
  signed distance of the crossing to the nearest edge (> 0: inside), the cosine to the normal."""
  v0, v1, v2 = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
  e1, e2 = v1 - v0, v2 - v0
  normal = np.cross(e1, e2)
  area = np.linalg.norm(normal, axis=-1)
  p = np.cross(d, e2)
  s = o - v0
  q = np.cross(s, e1)
  with np.errstate(divide="ignore", invalid="ignore"):
    inv = 1.0 / np.sum(e1 * p, axis=-1)
    u = np.sum(s * p, axis=-1) * inv
    v = np.sum(d * q, axis=-1) * inv
    t = np.sum(e2 * q, axis=-1) * inv
    heights = [area / np.linalg.norm(v2 - v1, axis=-1), area / np.linalg.norm(e2, axis=-1), area / np.linalg.norm(e1, axis=-1)]
    margin = np.minimum(np.minimum((1.0 - u - v) * heights[0], u * heights[1]), v * heights[2])
    cos = np.abs(np.sum(d * normal, axis=-1)) / (area * np.linalg.norm(d, axis=-1))
  return np.nan_to_num(t, nan=-1.0), np.nan_to_num(margin, nan=-1.0), np.nan_to_num(cos, nan=0.0)


# A crossing whose distance to an edge, seen along the ray (at least its distance in the plane
# times the cosine to the normal), is this small, or one at a grazing angle (cosine), has no certain
# float32 answer.
_EDGE: Final = 1e-6
_GRAZE: Final = 1e-2


def _brute_force(
  points: np.ndarray, indices: np.ndarray, start: np.ndarray, d: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """Per ray, the float64 distance of its closest hit (inf: none), whether that answer is certain
  (no crossing up to it lies within `_EDGE` of an edge, and the ray meets the box of no triangle at
  a grazing angle) and whether one triangle alone is hit there (no coincident or coplanar one at
  the same distance, which either query may report)."""
  tri = points[indices].astype(np.float64)
  box_lo, box_hi = tri.min(axis=1) - 1e-4, tri.max(axis=1) + 1e-4
  closest = np.full(len(start), np.inf)
  certain = np.zeros(len(start), bool)
  alone = np.zeros(len(start), bool)
  for lo in range(0, len(start), 256):
    o, dd = start[lo : lo + 256, None].astype(np.float64), d[lo : lo + 256, None].astype(np.float64)
    t, margin, cos = _ray_triangle(o, dd, tri[None])
    with np.errstate(divide="ignore", invalid="ignore"):
      t0, t1 = (box_lo - o) / dd, (box_hi - o) / dd
    enter = np.fmax.reduce(np.fmin(t0, t1), axis=-1)
    leave = np.fmin.reduce(np.fmax(t0, t1), axis=-1)
    grazed = (cos <= _GRAZE) & (leave >= np.maximum(enter, 0.0))
    edge = margin * cos
    sure = (t > 0.0) & (edge > _EDGE) & (cos > _GRAZE)
    unsure = (t > 0.0) & (edge > -_EDGE) & ~sure
    hits = np.where(sure, t, np.inf)
    hit = hits.min(axis=1)
    second = np.partition(hits, 1, axis=1)[:, 1] if hits.shape[1] > 1 else np.full(len(hit), np.inf)
    near = np.where(grazed, 0.0, np.where(unsure, t, np.inf)).min(axis=1)  # a grazing crossing's t says nothing
    closest[lo : lo + 256] = hit
    certain[lo : lo + 256] = np.isinf(near) | (near > hit * (1.0 + 1e-6) + 1e-6)
    alone[lo : lo + 256] = second > hit * (1.0 + 1e-6) + 1e-6
  return closest, certain, alone


def _agree(t: np.ndarray, other: np.ndarray) -> None:
  """Asserts that closest hits `t` over the packed children and `other` by Warp's own query agree:
  the same rays hit, at distances equal up to rounding (on CUDA the compiler fuses the products of
  the two triangle tests into multiply-adds differently: a few ulps for about 30 % of the hits),
  most of them bit for bit."""
  np.testing.assert_array_equal(t > 0, other > 0)
  np.testing.assert_allclose(t, other, rtol=2e-6)
  assert (t == other).mean() > 0.5


def _assert_answers(
  mesh: wp.Mesh,
  packed: PackedNodes,
  points: np.ndarray,
  indices: np.ndarray,
  start: np.ndarray,
  d: np.ndarray,
  *,
  root: int = -1,
  members: np.ndarray | None = None,
) -> None:
  """Every closest hit over `packed` below node `root` (-1: the root) lies on its triangle (one of
  `members`, by default every one) and is the walk's, and the any-hit query hits exactly then;
  where brute force over `members` is certain (rays clear of edges and grazing angles, whose
  float32 answers may differ between triangle tests) ours are its hits and Warp's own query's."""
  n = len(start)
  origin, direction = wp.array(start, dtype=wp.vec3), wp.array(d, dtype=wp.vec3)
  halves = wp.uint64(int(packed.host_addresses[0]))
  outs = []
  for kernel, inputs in (
    (_ours, [mesh.id, halves, origin, direction, root, False]),
    (_warps, [mesh.id, origin, direction, root]),
    (_walk, [mesh.id, halves, origin, direction, False, 0]),
  ):
    out = [wp.zeros(n, dtype=float), wp.zeros(n, dtype=int), wp.zeros(n, dtype=wp.vec3), wp.zeros(n, dtype=wp.bool)]
    wp.launch(kernel, dim=n, inputs=inputs, outputs=out)
    outs.append(tuple(a.numpy() for a in out))
  (t, face, _, hit), (wt, wface, _, whit), (kt, kface, _, khit) = outs
  np.testing.assert_array_equal(hit, t > 0)
  if root == -1:  # the walk starts at the root
    np.testing.assert_array_equal(kt, t)
    np.testing.assert_array_equal(kface, face)
    np.testing.assert_array_equal(khit, hit)
  members = np.ones(len(indices), bool) if members is None else members
  tri = points[indices].astype(np.float64)
  on = np.flatnonzero(t > 0)
  assert np.all(members[face[on]])
  ft, fmargin, fcos = _ray_triangle(start[on].astype(np.float64), d[on].astype(np.float64), tri[face[on]])
  real = fcos > 1e-3  # along a triangle's plane the float64 crossing says nothing
  np.testing.assert_allclose(ft[real], t[on][real], rtol=1e-4, atol=1e-6)
  assert np.all(fmargin[real] * fcos[real] > -_EDGE)
  closest, certain, alone = _brute_force(points, indices[members], start, d)
  assert certain.sum() > n // 4 and np.isfinite(closest[certain]).any()
  _agree(t[certain], wt[certain])
  one = certain & alone & (t > 0)
  np.testing.assert_array_equal(face[one], wface[one])
  np.testing.assert_array_equal(hit[certain], whit[certain])
  np.testing.assert_array_equal(t[certain] > 0, np.isfinite(closest[certain]))
  sure = certain & np.isfinite(closest)
  np.testing.assert_allclose(t[sure], closest[sure], rtol=2e-5)


@pytest.mark.parametrize(("device", "constructor"), _BUILDERS)
@pytest.mark.parametrize("shape", _SHAPES)
def test_packed_mesh_trees_of_every_builder(device: str, constructor: str, shape: str) -> None:
  """A mesh BLAS's packed children hold every node and triangle its root reaches, and the queries
  over them answer as Warp's own query, the walk, the any-hit query and brute force: built, refit
  to moved points, rebuilt over reordered triangles and, on CUDA, repacked by a replayed graph."""
  rng = np.random.default_rng(8)
  points, indices = _shape(shape, np.random.default_rng(7))
  start, d = _probe_rays(rng, points, indices, 2048)
  with wp.ScopedDevice(device):
    mesh = _mesh(points, indices, constructor=constructor)
    packed = PackedNodes(wp.array([mesh.id], dtype=wp.uint64), meshes=True)
    _assert_packed(mesh.id, packed, points=points, indices=indices)
    _assert_answers(mesh, packed, points, indices, start, d)
    moved = (1.1 * points + rng.normal(scale=0.01, size=points.shape)).astype(np.float32)
    mesh.points.assign(moved)
    mesh.refit()
    _assert_packed(mesh.id, packed, points=moved, indices=indices)
    _assert_answers(mesh, packed, moved, indices, start, d)
    order = indices[rng.permutation(len(indices))]
    rebuilt = _mesh(moved, order, constructor=constructor)
    again = PackedNodes(wp.array([rebuilt.id], dtype=wp.uint64), meshes=True)
    _assert_packed(rebuilt.id, again, points=moved, indices=order)
    _assert_answers(rebuilt, again, moved, order, start, d)
    if device != "cpu":
      with wp.ScopedCapture(force_module_load=False) as capture:  # its kernel is loaded
        packed.refresh()
      graph = capture.graph
      assert graph is not None
      replayed = (points + rng.normal(scale=0.01, size=points.shape)).astype(np.float32)
      mesh.points.assign(replayed)
      mesh.refit()
      _assert_packed(mesh.id, packed, points=replayed, indices=indices, repack=lambda: wp.capture_launch(graph))
      _assert_answers(mesh, packed, replayed, indices, start, d)


@pytest.mark.parametrize(("device", "constructor"), [(d, c) for d, c in _BUILDERS if c != "cubql"])
def test_packed_group_trees_of_every_builder(device: str, constructor: str) -> None:
  """A grouped mesh BLAS (one group per world, as a flex's; the OptiX backend builds them with
  LBVH): its packed children hold every node and triangle the root reaches, and the queries below
  each group's root (a node inside the tree) answer as Warp's query below it and as brute force
  over the group's triangles; built and refit."""
  rng = np.random.default_rng(9)
  points, indices = _soup(rng, 1500)
  groups = rng.integers(0, 3, len(indices)).astype(np.int32)
  start, d = _probe_rays(rng, points, indices, 2048)
  with wp.ScopedDevice(device):
    mesh = _mesh(points, indices, groups, constructor=constructor)
    packed = PackedNodes(wp.array([mesh.id], dtype=wp.uint64), meshes=True)
    roots = wp.zeros(3, dtype=int)
    wp.launch(_group_roots, dim=3, inputs=[mesh.id], outputs=[roots])
    for refit in (False, True):
      if refit:
        points = (1.1 * points + rng.normal(scale=0.01, size=points.shape)).astype(np.float32)
        mesh.points.assign(points)
        mesh.refit()
      _assert_packed(mesh.id, packed, points=points, indices=indices)
      for g, root in enumerate(roots.numpy()):
        _assert_answers(mesh, packed, points, indices, start, d, root=int(root), members=groups == g)
