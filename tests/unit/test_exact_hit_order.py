"""Exact face and flex ties preserve the winning geometry when BVH leaves are reordered."""

from typing import Final

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi.features import PLANES_NONE
from raywarp.core.kernels.abi.rays import FLEX_HIT, FlexPart, Hit, SoftwareGeometry, new_ray
from raywarp.core.trace.accel import bounds, instances, nodes, query
from raywarp.core.trace.accel.packed import PackedNodes

OPTIONS: Final = {"extra_build_options": nodes.BUILD_OPTIONS}
FLEX_TREES: Final = (True, False, False, False, PLANES_NONE)


@wp.func_native("""
const auto& m = wp::mesh_get(id);
int* p = m.bvh.primitive_indices;
int u = 0, v = 0;
for (int j = 0; j < m.bvh.num_items; ++j) {
  if (p[j] == a) u = j;
  if (p[j] == b) v = j;
}
int t = p[u]; p[u] = p[v]; p[v] = t;
""")
def _swap_mesh_prims(id: wp.uint64, a: int, b: int): ...


@wp.func_native("int* p = wp::bvh_get(id).primitive_indices; int t = p[0]; p[0] = p[1]; p[1] = t;")
def _swap_tree_prims(id: wp.uint64): ...


@wp.kernel(module="unique", enable_backward=False, module_options=OPTIONS)
def _swap(id: wp.uint64, mesh: bool, a: int, b: int):
  """Swap two primitives with the same leaf or identical conservative boxes."""
  if mesh:
    _swap_mesh_prims(id, a, b)
  else:
    _swap_tree_prims(id)


@wp.kernel(module="unique", enable_backward=False, module_options=OPTIONS)
def _mesh_hit(
  id: wp.uint64, halves: wp.uint64, root: int, limit: float, cull: bool, face: wp.array1d[int], data: wp.array1d[wp.vec4]
):
  """Plain mesh BLAS, with the same grouped entry as a native flex when `root` is set."""
  hit = native.mesh_closest(id, halves, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), limit, root, cull, wp.uint64(0))
  face[0] = hit.face
  data[0] = wp.vec4(hit.t, hit.u, hit.v, hit.normal[2])


@wp.func
def _reject_face(geo: SoftwareGeometry, world: int, hit: Hit, at: wp.vec3, along: wp.vec3) -> bool:
  """Predicate standing in for the sampled alpha at the candidate face."""
  return hit.face_id == geo.instance_material[world, 0] and wp.dot(at, along) > 0.0


_CUT_MESH = instances.make_cut_mesh(first_hit=False, cut_away=_reject_face)


@wp.kernel(module="unique", enable_backward=False, module_options=OPTIONS)
def _cut_hit(
  geo: SoftwareGeometry,
  ids: wp.array1d[wp.uint64],
  halves: wp.array1d[wp.uint64],
  limit: float,
  face_out: wp.array1d[int],
  data: wp.array1d[wp.vec4],
):
  """Real software mesh cutout walk, substituting a face-dependent alpha result."""
  ray = new_ray(wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), limit, False)
  t, normal, u, v, face = _CUT_MESH(geo, 0, 0, ids, halves, 0, wp.vec3(0.0), wp.identity(n=3, dtype=float), ray, limit, False)
  face_out[0] = face
  data[0] = wp.vec4(t, u, v, normal[2])


@wp.kernel(module="unique", enable_backward=False)
def _group_root(mesh: wp.uint64, root: wp.array1d[int]):
  """The second world's root of a grouped mesh."""
  root[0] = wp.mesh_get_group_root(mesh, 1)


def _pack(id: wp.uint64, *, meshes: bool, device: str) -> PackedNodes:
  """Packed children and optional gathered triangles of one tree."""
  return PackedNodes(wp.array([id], dtype=wp.uint64, device=device), meshes=meshes)


def _mesh(rows: np.ndarray, group: np.ndarray | None, leaf: int, device: str) -> wp.Mesh:
  """Build a mesh with the supplied original row order."""
  return wp.Mesh(
    wp.array(rows.reshape(-1, 3), dtype=wp.vec3, device=device),
    wp.array(np.arange(rows.size // 3, dtype=np.int32), dtype=int, device=device),
    groups=None if group is None else wp.array(group, dtype=int, device=device),
    bvh_constructor="sah", bvh_leaf_size=leaf,
  )


def _same_hit(a: np.ndarray, b: np.ndarray) -> None:
  """All numeric attributes belong to the same winning face or edge."""
  np.testing.assert_array_equal(a.view(np.uint32), b.view(np.uint32))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("leaf_size", [1, 4])
def test_mesh_exact_tie_uses_original_face(device: str, leaf_size: int) -> None:
  """Coincident faces, group roots, culling, alpha, and exact (not epsilon) in-slot ties."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  a = np.array([(-1, -1, 3), (1, -1, 3), (0, 1, 3)], np.float32)
  b = a[::-1].copy()
  other_world = a.copy()
  other_world[:, 2] = 1.0
  plus = np.stack([a, b])
  minus = plus.copy()
  minus[1, :, 2] = np.nextafter(np.float32(3.0), np.float32(0.0))
  face = wp.empty(1, dtype=int, device=device)
  data = wp.empty(1, dtype=wp.vec4, device=device)
  geo = SoftwareGeometry()
  geo.instance_material = wp.full((1, 1), -1, dtype=int, device=device)

  def hits(mesh: wp.Mesh, packed: PackedNodes, root: int = -1, cull: bool = False, limit: float = 9.0):
    wp.launch(_mesh_hit, dim=1, inputs=[mesh.id, int(packed.host_addresses[0]), root, limit, cull],
              outputs=[face, data], device=device)
    return int(face.numpy()[0]), data.numpy()[0].copy()

  single = [_mesh(np.array([tri]), None, leaf_size, device) for tri in (a, b, minus[1])]
  alone, cut_alone = [], []
  for m in single:
    packed = _pack(m.id, meshes=True, device=device)
    alone.append(hits(m, packed)[1])
    wp.launch(_cut_hit, dim=1, inputs=[geo, packed.ids, packed.addresses, 9.0], outputs=[face, data], device=device)
    assert int(face.numpy()[0]) == 0
    cut_alone.append(data.numpy()[0].copy())
  assert alone[0][0] == alone[1][0]
  assert int(alone[0][0].view(np.uint32)) - int(alone[2][0].view(np.uint32)) == 1
  assert tuple(np.sign(normal[3]) for normal in alone[:2]) == (1.0, -1.0)

  groups = np.array([0, 1, 1], np.int32)
  grouped = _mesh(np.stack([other_world, *plus]), groups, leaf_size, device)
  grouped_pack = _pack(grouped.id, meshes=True, device=device)
  root = wp.empty(1, dtype=int, device=device)
  wp.launch(_group_root, dim=1, inputs=[grouped.id], outputs=[root], device=device)
  group_root = int(root.numpy()[0])
  for order in range(2):
    if order:
      wp.launch(_swap, dim=1, inputs=[grouped.id, True, 1, 2], device=device)
      grouped_pack.refresh()
    got, row = hits(grouped, grouped_pack, root=group_root)
    assert got == 1
    _same_hit(row, alone[0])

  # The unequal-distance swap keeps a common leaf, so the same box bounds both faces.
  scenes = [(plus, leaf_size, 0)]
  if leaf_size == 4:
    scenes.append((minus, 4, 1))
  for rows, leaf, want in scenes:
    mesh = _mesh(rows, None, leaf, device)
    pack = _pack(mesh.id, meshes=True, device=device)
    expected = alone[0] if want == 0 else alone[2]
    for order in range(2):
      if order:
        wp.launch(_swap, dim=1, inputs=[mesh.id, True, 0, 1], device=device)
        pack.refresh()
      got, row = hits(mesh, pack)
      assert got == want
      _same_hit(row, expected)
      got, _ = hits(mesh, pack, limit=float(expected[0]))
      assert got == -1
      for rejected, accepted in ((-1, want), (0, 1)):
        geo.instance_material.fill_(rejected)
        wp.launch(_cut_hit, dim=1, inputs=[geo, pack.ids, pack.addresses, 9.0], outputs=[face, data], device=device)
        assert int(face.numpy()[0]) == accepted
        _same_hit(data.numpy()[0], cut_alone[0] if accepted == 0 else cut_alone[1 if want == 0 else 2])
      got, row = hits(mesh, pack, cull=True)
      assert got == 1
      _same_hit(row, alone[1 if want == 0 else 2])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_third_exact_mesh_candidate_and_culling(device: str) -> None:
  """A third face can win an exact tie, but a back face never displaces either front face."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  back = np.array([(-1, -1, 3), (1, -1, 3), (0, 1, 3)], np.float32)
  front = back[::-1]
  rows = np.stack([back, front, np.roll(front, -1, axis=0)])
  mesh = _mesh(rows, None, 4, device)
  pack = _pack(mesh.id, meshes=True, device=device)
  face = wp.empty(1, dtype=int, device=device)
  data = wp.empty(1, dtype=wp.vec4, device=device)
  for order in (False, True):
    if order:
      wp.launch(_swap, dim=1, inputs=[mesh.id, True, 0, 2], device=device)
      pack.refresh()
    for cull, winner in ((False, 0), (True, 1)):
      wp.launch(_mesh_hit, dim=1, inputs=[mesh.id, int(pack.host_addresses[0]), -1, 9.0, cull],
                outputs=[face, data], device=device)
      assert int(face.numpy()[0]) == winner
      chosen = data.numpy()[0].copy()
      alone = _mesh(rows[winner:winner + 1], None, 4, device)
      alone_pack = _pack(alone.id, meshes=True, device=device)
      wp.launch(_mesh_hit, dim=1, inputs=[alone.id, int(alone_pack.host_addresses[0]), -1, 9.0, cull],
                outputs=[face, data], device=device)
      assert int(face.numpy()[0]) == 0
      _same_hit(chosen, data.numpy()[0])


def _flex_query(ordered: bool):
  """Exercise the software scene traversal, not just the tie comparator."""
  closest, _any = query.make_trace(types=(int(ShapeType.FLEX),), cull_backfaces=False, ordered=ordered,
                                   trees=FLEX_TREES, two_sided=False)

  @wp.kernel(module="unique", enable_backward=False, module_options=OPTIONS)
  def run(geo: SoftwareGeometry, i: wp.array1d[wp.vec3i], row: wp.array1d[wp.vec4]):
    hit = closest(geo, 0, wp.vec3(0.0), wp.vec3(0.0, 0.0, 1.0), 9.0)
    i[0] = wp.vec3i(hit.instance_id, hit.mesh_id, hit.face_id)
    row[0] = wp.vec4(hit.dist, hit.normal[0], hit.normal[1], hit.normal[2])

  return run


def _flex_scene(edges: np.ndarray, same_slot: bool, device: str):
  """Place all segments in identical conservative boxes, leaving their tables intact."""
  count = len(edges)
  lo = wp.full(count, wp.vec3(-2.0, -2.0, 2.0), dtype=wp.vec3, device=device)
  hi = wp.full(count, wp.vec3(2.0, 2.0, 4.0), dtype=wp.vec3, device=device)
  groups = wp.zeros(count, dtype=int, device=device)
  tree = wp.Bvh(lo, hi, groups=groups, constructor="sah")
  pack = _pack(tree.id, meshes=False, device=device)
  root = wp.empty(1, dtype=int, device=device)
  wp.launch(bounds.group_roots, dim=1, inputs=[tree.id], outputs=[root], device=device)
  geo = SoftwareGeometry()
  geo.bvh_id = tree.id
  geo.bvh_nodes = wp.uint64(int(pack.host_addresses[0]))
  geo.group_root = root
  geo.bvh_ninstance = 0
  geo.bvh_nflexprim = count
  parts = [FlexPart() for _ in range(count)]
  for i, part in enumerate(parts):
    part.rgba, part.material = wp.vec4(float(i), 0.0, 1.0 - float(i), 1.0), -1
  geo.flex_part = wp.array(parts, dtype=FlexPart, device=device)
  slots = np.zeros(count, np.int32) if same_slot else np.arange(count, dtype=np.int32)
  geo.flex_prim_flexid = wp.array(slots, dtype=int, device=device)
  geo.flex_prim_edgeid = wp.array(np.arange(count, dtype=np.int32), dtype=int, device=device)
  geo.flex_vertadr = wp.array(2 * slots, dtype=int, device=device)
  indexed = np.arange(2 * count, dtype=np.int32).reshape(-1, 2) if same_slot else np.tile([0, 1], (count, 1))
  geo.flex_edge = wp.array(indexed.astype(np.int32), dtype=wp.vec2i, device=device)
  geo.flex_radius = wp.full(count, 0.125, dtype=float, device=device)
  geo.flex_vert = wp.array(edges.reshape(1, -1, 3), dtype=wp.vec3, device=device)
  return geo, tree, pack


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("ordered", [False, True])
def test_native_flex_identity_and_edge_order(device: str, ordered: bool) -> None:
  """Different flexes prefer higher ids; within one flex an exact tie prefers the original edge."""
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("CUDA unavailable")
  run = _flex_query(ordered)
  identity = wp.empty(1, dtype=wp.vec3i, device=device)
  row = wp.empty(1, dtype=wp.vec4, device=device)

  def hit(geo: SoftwareGeometry):
    wp.launch(run, dim=1, inputs=[geo], outputs=[identity, row], device=device)
    return tuple(int(v) for v in identity.numpy()[0]), row.numpy()[0].copy()

  segments = np.array([[(-0.1, -1, 3), (-0.1, 1, 3)], [(0.1, -1, 3), (0.1, 1, 3)]], np.float32)
  for same_slot, offset in ((False, 0.0), (False, 2e-6), (False, 5e-6), (True, 0.0), (True, -2e-6)):
    edges = segments.copy()
    edges[1, :, 2] += np.float32(offset)
    device_rows = []
    for segment in edges:
      g, live_tree, live_pack = _flex_scene(segment[None], False, device)
      _, single = hit(g)
      assert live_tree.id != 0 and live_pack.host_addresses[0] != 0
      device_rows.append(single)
    assert device_rows[0][1] * device_rows[1][1] < 0.0
    d = min(data[0] for data in device_rows)
    # A perpendicular ray intersects each capsule's central cylinder (not its endcaps).
    np.testing.assert_allclose([r[0] for r in device_rows], edges[:, 0, 2] - 0.075, atol=2e-6, rtol=0)
    if same_slot:
      winner = min((data[0], i) for i, data in enumerate(device_rows))[1]
    else:
      winner = max(i for i, data in enumerate(device_rows) if data[0] - d <= np.float32(1e-6) * d)
    assert winner == (int(offset < 0.0) if same_slot else int(offset != 5e-6))
    geo, tree, pack = _flex_scene(edges, same_slot, device)
    for order in range(2):
      if order:
        wp.launch(_swap, dim=1, inputs=[tree.id, False, 0, 0], device=device)
        pack.refresh()
      inst, data = hit(geo)
      assert inst == (FLEX_HIT, 0 if same_slot else winner, -1)
      _same_hit(data, device_rows[winner])
