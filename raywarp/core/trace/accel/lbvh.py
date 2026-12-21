"""In-place LBVH rebuild of the world BVH (`bvh.SceneBvh`), with scratch owned by the caller and
every launch gated on the device.

The world BVH groups its primitives by world, `group_size` per world, world w's at
[w · group_size, (w + 1) · group_size). A rebuild gives it a new topology from the current boxes:
Warp's grouped LBVH (Karras 2012, `warp/native/bvh.cu`: key = world << 32 | 30-bit Morton code of
the box centre, the same bottom-up hierarchy with its group-preserving parent choice, leaves
packed below `BVH_QUERY_STACK_SIZE` levels), written into the `wp.Bvh`'s own node buffers. Two
differences from `wp.Bvh.rebuild`:
* no allocation: Warp's builder allocates its scratch on every call, which a CUDA graph's
  conditional body cannot hold, so a captured frame could not rebuild. The scratch is allocated
  here once;
* every kernel reads the cadence's gate (`cadence.Cadence.due`) and returns when it is closed:
  an eager frame launches the rebuild every frame and it runs on the device's schedule, without
  `wp.capture_if`'s per-frame host read of the gate. A captured frame records the launches as a
  `wp.capture_if` body: replays skip them on the frames without a rebuild. Without conditional
  graph nodes (a driver older than CUDA 12.4, `DeviceCaps.conditional_graphs`) a captured frame
  records the launches as an eager frame enqueues them: every replay runs them on the device's
  schedule like an eager frame, and no tree buffer is written while the gate is closed.
The Morton codes are relative to each world's own centre bounds (Warp's span every world: worlds
far apart, as in tiled environment grids, then share few code bits); the sort within a world is
a rank count over its `group_size` boxes (no global sort, no sort scratch).

The new topology carries no bounds: the caller refits after it (`wp.Bvh.refit`, which also
recomputes the packed leaves), then repacks its children (`packed.PackedNodes.refresh`).
"""

from __future__ import annotations

from typing import Final, final

import warp as wp

from raywarp.core.kernels.abi.tables import batched
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.trace.accel import reach

# Threads per world for tiled block reductions (`world_bounds`, `world_references`).
REDUCE_BLOCK: Final = 128

wp.set_module_options({"enable_backward": False, "block_dim": REDUCE_BLOCK})
# Empty box sentinel for tiled reductions.
_BIG: Final = 1.0e30
# Bit mask for a 30-bit Morton code inside the packed uint64 sort key `(world << 30) | code`.
_MORTON_MASK: Final = 0x3FFFFFFF


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  if (bvh.num_leaf_nodes != bvh.num_items || bvh.max_nodes < 2 * bvh.num_items - 1) return 0;
  return 1;
  """
)
def _rebuildable(
  # In:
  bvh_id: wp.uint64,
) -> int:
  """1 when the tree has one leaf per item and room for an LBVH's 2 n - 1 nodes (Warp's refit
  then walks every leaf of the new topology), else 0."""
  ...


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  bvh.primitive_indices[slot] = item;
  range_left.data[slot] = slot;
  range_right.data[slot] = slot;
  if (slot + 1 < bvh.num_items) children.data[slot] = 0;
  """
)
def _leaf(
  # In:
  bvh_id: wp.uint64,
  slot: int,
  item: int,
  # Out:
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
  children: wp.array1d[int],
):
  """Leaf `slot` holds item `item`; its key range is itself; inner node n + slot (if any) has no
  child yet."""
  ...


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  const int n = bvh.num_items;
  volatile int* lefts = range_left.data;
  volatile int* rights = range_right.data;
  volatile int* parents = bvh.node_parents;
  volatile wp::BVHPackedNodeHalf* lowers = bvh.node_lowers;
  volatile wp::BVHPackedNodeHalf* uppers = bvh.node_uppers;
  const int* prims = bvh.primitive_indices;
  // Key of slot k: world << 32 | Morton code; delta(k): leading equal bits of keys k and k + 1.
  #define MJPBR_KEY(k) ((((wp::uint64)((k) / group_size)) << 32) | (wp::uint64)(unsigned int)codes.data[k])
  #if defined(__CUDA_ARCH__)
  #define MJPBR_CLZ(x) __clzll(x)
  #else
  #define MJPBR_CLZ(x) __builtin_clzll(x)
  #endif
  #define MJPBR_DELTA(k) ((MJPBR_KEY(k) ^ MJPBR_KEY((k) + 1)) == 0 ? 64 : MJPBR_CLZ(MJPBR_KEY(k) ^ MJPBR_KEY((k) + 1)))
  int index = leaf;
  for (;;) {
    const int left = lefts[index];
    const int right = rights[index];
    if (left == 0 && right == n - 1) {
      *bvh.root = index;
      parents[index] = -1;
      break;
    }
    // Warp's parent choice: stay in the node's world while one neighbour does, else the side of
    // the longer common key prefix (ties: the primitives' parity).
    bool parent_right = false;
    if (left == 0) {
      parent_right = true;
    } else {
      bool decided = false;
      const int group = left / group_size;
      if (group == right / group_size) {
        const bool same_right = right < n - 1 && (right + 1) / group_size == group;
        const bool same_left = (left - 1) / group_size == group;
        if (same_right != same_left) {
          parent_right = same_right;
          decided = true;
        }
      }
      if (!decided) {
        if (right != n - 1 && MJPBR_DELTA(right) >= MJPBR_DELTA(left - 1)) {
          if (MJPBR_DELTA(right) == MJPBR_DELTA(left - 1))
            parent_right = ((prims[left - 1] % 2) ^ (prims[right] % 2)) != 0;
          else
            parent_right = true;
        }
      }
    }
    int parent;
    if (parent_right) {
      parent = right + n;
      parents[index] = parent;
      lowers[parent].i = (unsigned int)index;
      lefts[parent] = left;
    } else {
      parent = left + n - 1;
      parents[index] = parent;
      uppers[parent].i = (unsigned int)index;
      rights[parent] = right;
    }
    #if defined(__CUDA_ARCH__)
    __threadfence();
    #endif
    // The second child to arrive completes the parent and goes on up.
    if (wp::atomic_add(children.data + (parent - n), 1) == 1) {
      lowers[parent].b = 0;
      index = parent;
    } else {
      break;
    }
  }
  #undef MJPBR_DELTA
  #undef MJPBR_CLZ
  #undef MJPBR_KEY
  """
)
def _climb(
  # In:
  bvh_id: wp.uint64,
  leaf: int,
  group_size: int,
  codes: wp.array1d[wp.int32],
  # Out:
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
  children: wp.array1d[int],
):
  """Links leaf `leaf`'s ancestors bottom-up (Warp's `build_hierarchy`, topology only)."""
  ...


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  const int left = range_left.data[node];
  const int right = range_right.data[node] + 1;
  const int w = left / group_size;
  if (w != (right - 1) / group_size) return;
  int depth = 1;
  for (int p = bvh.node_parents[node]; p != -1; p = bvh.node_parents[p]) depth++;
  if (right - left <= bvh.leaf_size || depth >= BVH_QUERY_STACK_SIZE) {
    bvh.node_lowers[node].b = 1;
    bvh.node_lowers[node].i = (unsigned int)left;
    bvh.node_uppers[node].i = (unsigned int)right;
  }
  """
)
def _pack_leaf(
  # In:
  bvh_id: wp.uint64,
  node: int,
  group_size: int,
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
):
  """Node `node` becomes a leaf over its slots when they are one world's and at most the leaf
  size, or when it lies `BVH_QUERY_STACK_SIZE` levels deep (Warp's `mark_packed_leaf_nodes`)."""
  ...


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  bvh.primitive_indices[slot] = item;
  range_left.data[slot] = slot;
  range_right.data[slot] = slot;
  if (local_k + 1 < group_size) children.data[slot] = 0;
  if (local_k == 0) {
    const int old_root = roots.data[w];
    const int up = bvh.node_parents[old_root];
    upper_parent.data[local_w] = up;
    upper_is_left.data[local_w] = (up != -1 && (int)bvh.node_lowers[up].i == old_root) ? 1 : 0;
  }
  """
)
def _stagger_leaf(
  # In:
  bvh_id: wp.uint64,
  slot: int,
  local_k: int,
  group_size: int,
  item: int,
  w: int,
  local_w: int,
  roots: wp.array1d[int],
  # Out:
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
  children: wp.array1d[int],
  upper_parent: wp.array1d[int],
  upper_is_left: wp.array1d[int],
):
  """Writes one sorted leaf of a single world's staggered rebuild and records the world's current
  attachment point in the static cross-world upper tree."""
  ...


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  const int n = bvh.num_items;
  const int w_first = w * group_size;
  const int w_last = w_first + group_size - 1;
  volatile int* lefts = range_left.data;
  volatile int* rights = range_right.data;
  volatile int* parents = bvh.node_parents;
  volatile wp::BVHPackedNodeHalf* lowers = bvh.node_lowers;
  volatile wp::BVHPackedNodeHalf* uppers = bvh.node_uppers;
  const int* prims = bvh.primitive_indices;
  #if defined(__CUDA_ARCH__)
  #define MJPBR_CLZ(x) __clzll(x)
  #else
  #define MJPBR_CLZ(x) __builtin_clzll(x)
  #endif
  #define MJPBR_WKEY(k) ((wp::uint64)(unsigned int)codes.data[k])
  #define MJPBR_WDELTA(k) ((MJPBR_WKEY(k) ^ MJPBR_WKEY((k) + 1)) == 0 ? 64 : MJPBR_CLZ(MJPBR_WKEY(k) ^ MJPBR_WKEY((k) + 1)))
  int index = leaf;
  for (;;) {
    const int left = lefts[index];
    const int right = rights[index];
    if (left == w_first && right == w_last) {
      const int up = upper_parent.data[local_w];
      parents[index] = up;
      if (up != -1) {
        if (upper_is_left.data[local_w] != 0) {
          lowers[up].i = (unsigned int)index;
        } else {
          uppers[up].i = (unsigned int)index;
        }
      } else {
        *bvh.root = index;
      }
      roots.data[w] = index;
      break;
    }
    bool parent_right = false;
    if (left == w_first) {
      parent_right = true;
    } else if (right == w_last) {
      parent_right = false;
    } else {
      const int dr = MJPBR_WDELTA(right);
      const int dl = MJPBR_WDELTA(left - 1);
      if (dr >= dl) {
        if (dr == dl)
          parent_right = ((prims[left - 1] % 2) ^ (prims[right] % 2)) != 0;
        else
          parent_right = true;
      }
    }
    int parent;
    if (parent_right) {
      parent = right + n;
      parents[index] = parent;
      lowers[parent].i = (unsigned int)index;
      lefts[parent] = left;
    } else {
      parent = left + n - 1;
      parents[index] = parent;
      uppers[parent].i = (unsigned int)index;
      rights[parent] = right;
    }
    #if defined(__CUDA_ARCH__)
    __threadfence();
    #endif
    if (wp::atomic_add(children.data + (parent - n), 1) == 1) {
      lowers[parent].b = 0;
      index = parent;
    } else {
      break;
    }
  }
  #undef MJPBR_WDELTA
  #undef MJPBR_WKEY
  #undef MJPBR_CLZ
  """
)
def _climb_world(
  # In:
  bvh_id: wp.uint64,
  leaf: int,
  w: int,
  local_w: int,
  group_size: int,
  codes: wp.array1d[wp.int32],
  upper_parent: wp.array1d[int],
  upper_is_left: wp.array1d[int],
  # Out:
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
  children: wp.array1d[int],
  roots: wp.array1d[int],
):
  """Rebuilds world `w`'s subtree bottom-up in place and re-attaches its root to the static upper
  tree."""
  ...


@wp.func
def _part1by2(
  # In:
  v: int,
) -> int:
  """The 10 low bits of `v`, two zero bits after each."""
  x = v & 0x3FF
  x = (x | (x << 16)) & 0x030000FF
  x = (x | (x << 8)) & 0x0300F00F
  x = (x | (x << 4)) & 0x030C30C3
  x = (x | (x << 2)) & 0x09249249
  return x


@wp.func
def _cell(
  # In:
  x: float,
) -> int:
  """Morton cell (0..1023) of a coordinate normalised to [0, 1] (0 for NaN: inf x 0 of a
  degenerate world box)."""
  if not (x >= 0.0):
    return 0
  return int(wp.min(x * 1024.0, 1023.0))


@wp.func
def _finite(
  # In:
  v: wp.vec3,
) -> bool:
  """All components finite (a diverged pose's box is not)."""
  return wp.isfinite(v[0]) and wp.isfinite(v[1]) and wp.isfinite(v[2])


@wp.kernel
def world_references(
  # Model:
  instance_size: wp.array2d[wp.vec3],
  # Data in:
  instance_pos_in: wp.array2d[wp.vec3],
  instance_rot_in: wp.array2d[wp.mat33],
  # In:
  enabled_instance_ids: wp.array[int],
  pose_cols: wp.array[int],
  reach_limits: wp.vec3,
  # Out:
  reference_out: wp.array[wp.vec3],
):
  """World w's reference position (`reach.reference_in`) over its world-tree instances, reduced
  across one block per world (`REDUCE_BLOCK` threads)."""
  worldid, lane = wp.tid()
  lanes = wp.block_dim()
  n = enabled_instance_ids.shape[0]
  near_radius = reach_limits[0]
  cell_limit = reach_limits[1]
  median_res = reach_limits[2]
  lo = wp.vec3(wp.static(_BIG))
  hi = wp.vec3(-wp.static(_BIG))
  cnt = int(0)
  for k in range(lane, n, lanes):
    col = pose_cols[k]
    pos = wp.vec3(instance_pos_in[worldid, col])
    if reach.placed_in(
      pos, wp.mat33(instance_rot_in[worldid, col]), batched(instance_size, worldid, enabled_instance_ids[k]), cell_limit
    ):
      lo = wp.min(lo, pos)
      hi = wp.max(hi, pos)
      cnt += 1
  r_lo = wp.vec3(
    wp.tile_min(wp.tile(lo[0]))[0],
    wp.tile_min(wp.tile(lo[1]))[0],
    wp.tile_min(wp.tile(lo[2]))[0],
  )
  r_hi = wp.vec3(
    wp.tile_max(wp.tile(hi[0]))[0],
    wp.tile_max(wp.tile(hi[1]))[0],
    wp.tile_max(wp.tile(hi[2]))[0],
  )
  total = wp.tile_sum(wp.tile(cnt))[0]
  ref = wp.vec3(0.0)
  if total > 0:
    extent = r_hi - r_lo
    if wp.max(wp.max(extent[0], extent[1]), extent[2]) <= near_radius:
      ref = 0.5 * (r_lo + r_hi)
    else:
      half = (total + 1) // 2
      for axis in range(3):
        a = r_lo[axis]
        b = r_hi[axis]
        while b - a > median_res:
          mid = 0.5 * (a + b)
          c = int(0)
          for k in range(lane, n, lanes):
            col = pose_cols[k]
            pos = wp.vec3(instance_pos_in[worldid, col])
            if reach.placed_in(
              pos,
              wp.mat33(instance_rot_in[worldid, col]),
              batched(instance_size, worldid, enabled_instance_ids[k]),
              cell_limit,
            ):
              if pos[axis] <= mid:
                c += 1
          if wp.tile_sum(wp.tile(c))[0] >= half:
            b = mid
          else:
            a = mid
        ref[axis] = b
  if lane == 0:
    reference_out[worldid] = ref


@wp.kernel
def world_bounds(
  # In:
  due: wp.array1d[int],
  group_size: int,
  lower: wp.array1d[wp.vec3],
  upper: wp.array1d[wp.vec3],
  # Out:
  low_out: wp.array1d[wp.vec3],
  inv_out: wp.array1d[wp.vec3],
):
  """World w's box of its primitives' finite centres: its lower corner and inverse extent,
  reduced across one block per world (`REDUCE_BLOCK` threads)."""
  w, lane = wp.tid()
  if due[0] == 0:
    return
  lanes = wp.block_dim()
  lo = wp.vec3(wp.static(_BIG))
  hi = wp.vec3(-wp.static(_BIG))
  base = w * group_size
  for k in range(lane, group_size, lanes):
    c = 0.5 * (lower[base + k] + upper[base + k])
    if _finite(c):
      lo = wp.min(lo, c)
      hi = wp.max(hi, c)
  r_lo = wp.vec3(
    wp.tile_min(wp.tile(lo[0]))[0],
    wp.tile_min(wp.tile(lo[1]))[0],
    wp.tile_min(wp.tile(lo[2]))[0],
  )
  r_hi = wp.vec3(
    wp.tile_max(wp.tile(hi[0]))[0],
    wp.tile_max(wp.tile(hi[1]))[0],
    wp.tile_max(wp.tile(hi[2]))[0],
  )
  if lane == 0:
    if r_lo[0] > r_hi[0]:
      r_lo = wp.vec3(0.0)
      r_hi = wp.vec3(0.0)
    extent = r_hi - r_lo
    low_out[w] = r_lo
    inv_out[w] = wp.vec3(
      wp.where(extent[0] > 0.0, 1.0 / extent[0], 0.0),
      wp.where(extent[1] > 0.0, 1.0 / extent[1], 0.0),
      wp.where(extent[2] > 0.0, 1.0 / extent[2], 0.0),
    )


@wp.kernel
def morton_codes(
  # In:
  due: wp.array1d[int],
  group_size: int,
  lower: wp.array1d[wp.vec3],
  upper: wp.array1d[wp.vec3],
  low: wp.array1d[wp.vec3],
  inv: wp.array1d[wp.vec3],
  # Out:
  keys_out: wp.array1d[wp.uint64],
  vals_out: wp.array1d[wp.int32],
):
  """30-bit Morton code of primitive i's centre in its world's centre box (0: not finite), packed
  into `(world << 30) | code` sort keys and primitive indices."""
  i = wp.tid()
  if due[0] == 0:
    return
  w = i // group_size
  c = 0.5 * (lower[i] + upper[i])
  code = int(0)
  if _finite(c):
    u = wp.cw_mul(c - low[w], inv[w])
    code = (_part1by2(_cell(u[2])) << 2) | (_part1by2(_cell(u[1])) << 1) | _part1by2(_cell(u[0]))
  keys_out[i] = (wp.uint64(w) << wp.uint64(30)) | wp.uint64(code)
  vals_out[i] = wp.int32(i)


@wp.kernel
def write_leaves(
  # In:
  due: wp.array1d[int],
  bvh_id: wp.uint64,
  keys: wp.array1d[wp.uint64],
  vals: wp.array1d[wp.int32],
  # Out:
  sorted_out: wp.array1d[wp.int32],
  range_left_out: wp.array1d[int],
  range_right_out: wp.array1d[int],
  children_out: wp.array1d[int],
):
  """Writes sorted primitive slot `slot` into the BVH leaf buffers."""
  slot = wp.tid()
  if due[0] == 0:
    return
  sorted_out[slot] = wp.int32(keys[slot] & wp.uint64(wp.static(_MORTON_MASK)))
  _leaf(bvh_id, slot, vals[slot], range_left_out, range_right_out, children_out)


@wp.kernel
def hierarchy(
  # In:
  due: wp.array1d[int],
  bvh_id: wp.uint64,
  group_size: int,
  code: wp.array1d[wp.int32],
  # Out:
  range_left_out: wp.array1d[int],
  range_right_out: wp.array1d[int],
  children_out: wp.array1d[int],
):
  """Leaf i's ancestors (`_climb`)."""
  i = wp.tid()
  if due[0] == 0:
    return
  _climb(bvh_id, i, group_size, code, range_left_out, range_right_out, children_out)


@wp.kernel
def pack_leaves(
  # In:
  due: wp.array1d[int],
  bvh_id: wp.uint64,
  group_size: int,
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
):
  """Node k's packed-leaf marking (`_pack_leaf`)."""
  k = wp.tid()
  if due[0] == 0:
    return
  _pack_leaf(bvh_id, k, group_size, range_left, range_right)


@wp.kernel
def group_roots(
  # In:
  due: wp.array1d[int],
  bvh_id: wp.uint64,
  # Out:
  group_root_out: wp.array1d[int],
):
  """World w's root node in the new topology."""
  w = wp.tid()
  if due[0] == 0:
    return
  group_root_out[w] = wp.bvh_get_group_root(bvh_id, w)


@wp.kernel
def stagger_world_bounds(
  # In:
  frames: wp.array1d[int],
  rebuild_every: int,
  batch: int,
  nworld: int,
  group_size: int,
  lower: wp.array1d[wp.vec3],
  upper: wp.array1d[wp.vec3],
  # Out:
  low_out: wp.array1d[wp.vec3],
  inv_out: wp.array1d[wp.vec3],
):
  """Centre box (lower corner and inverse extent) of staggered batch world `local_w`."""
  local_w, lane = wp.tid()
  slot = wp.max(frames[0] - 1, 0) % rebuild_every
  w = slot * batch + local_w
  if w >= nworld:
    return
  lanes = wp.block_dim()
  lo = wp.vec3(wp.static(_BIG))
  hi = wp.vec3(-wp.static(_BIG))
  base = w * group_size
  for k in range(lane, group_size, lanes):
    c = 0.5 * (lower[base + k] + upper[base + k])
    if _finite(c):
      lo = wp.min(lo, c)
      hi = wp.max(hi, c)
  r_lo = wp.vec3(
    wp.tile_min(wp.tile(lo[0]))[0],
    wp.tile_min(wp.tile(lo[1]))[0],
    wp.tile_min(wp.tile(lo[2]))[0],
  )
  r_hi = wp.vec3(
    wp.tile_max(wp.tile(hi[0]))[0],
    wp.tile_max(wp.tile(hi[1]))[0],
    wp.tile_max(wp.tile(hi[2]))[0],
  )
  if lane == 0:
    if r_lo[0] > r_hi[0]:
      r_lo = wp.vec3(0.0)
      r_hi = wp.vec3(0.0)
    extent = r_hi - r_lo
    low_out[local_w] = r_lo
    inv_out[local_w] = wp.vec3(
      wp.where(extent[0] > 0.0, 1.0 / extent[0], 0.0),
      wp.where(extent[1] > 0.0, 1.0 / extent[1], 0.0),
      wp.where(extent[2] > 0.0, 1.0 / extent[2], 0.0),
    )


@wp.kernel
def stagger_morton_codes(
  # In:
  frames: wp.array1d[int],
  rebuild_every: int,
  batch: int,
  nworld: int,
  group_size: int,
  lower: wp.array1d[wp.vec3],
  upper: wp.array1d[wp.vec3],
  low: wp.array1d[wp.vec3],
  inv: wp.array1d[wp.vec3],
  # Out:
  keys_out: wp.array1d[wp.uint64],
  vals_out: wp.array1d[wp.int32],
):
  """30-bit Morton codes for the active staggered batch of worlds (`(local_w << 30) | code`)."""
  tid = wp.tid()
  local_w = tid // group_size
  local_k = tid - local_w * group_size
  slot = wp.max(frames[0] - 1, 0) % rebuild_every
  w = slot * batch + local_w
  if w >= nworld:
    keys_out[tid] = wp.uint64(local_w) << wp.uint64(30)
    vals_out[tid] = wp.int32(-1)
    return
  i = w * group_size + local_k
  c = 0.5 * (lower[i] + upper[i])
  code = int(0)
  if _finite(c):
    u = wp.cw_mul(c - low[local_w], inv[local_w])
    code = (_part1by2(_cell(u[2])) << 2) | (_part1by2(_cell(u[1])) << 1) | _part1by2(_cell(u[0]))
  keys_out[tid] = (wp.uint64(local_w) << wp.uint64(30)) | wp.uint64(code)
  vals_out[tid] = i


@wp.kernel
def stagger_write_leaves(
  # In:
  frames: wp.array1d[int],
  rebuild_every: int,
  batch: int,
  nworld: int,
  group_size: int,
  bvh_id: wp.uint64,
  keys: wp.array1d[wp.uint64],
  vals: wp.array1d[wp.int32],
  roots: wp.array1d[int],
  # Out:
  sorted_out: wp.array1d[wp.int32],
  range_left_out: wp.array1d[int],
  range_right_out: wp.array1d[int],
  children_out: wp.array1d[int],
  upper_parent_out: wp.array1d[int],
  upper_is_left_out: wp.array1d[int],
):
  """Writes sorted leaves for the active staggered batch and records upper-tree attachment."""
  tid = wp.tid()
  local_w = tid // group_size
  local_k = tid - local_w * group_size
  slot = wp.max(frames[0] - 1, 0) % rebuild_every
  w = slot * batch + local_w
  if w >= nworld:
    return
  leaf = w * group_size + local_k
  sorted_out[leaf] = wp.int32(keys[tid] & wp.uint64(wp.static(_MORTON_MASK)))
  _stagger_leaf(
    bvh_id,
    leaf,
    local_k,
    group_size,
    vals[tid],
    w,
    local_w,
    roots,
    range_left_out,
    range_right_out,
    children_out,
    upper_parent_out,
    upper_is_left_out,
  )


@wp.kernel
def stagger_hierarchy(
  # In:
  frames: wp.array1d[int],
  rebuild_every: int,
  batch: int,
  nworld: int,
  group_size: int,
  bvh_id: wp.uint64,
  code: wp.array1d[wp.int32],
  upper_parent: wp.array1d[int],
  upper_is_left: wp.array1d[int],
  # Out:
  range_left_out: wp.array1d[int],
  range_right_out: wp.array1d[int],
  children_out: wp.array1d[int],
  roots_out: wp.array1d[int],
):
  """Rebuilds each active staggered world's subtree bottom-up and updates `roots_out[w]`."""
  tid = wp.tid()
  local_w = tid // group_size
  local_k = tid - local_w * group_size
  slot = wp.max(frames[0] - 1, 0) % rebuild_every
  w = slot * batch + local_w
  if w >= nworld:
    return
  _climb_world(
    bvh_id,
    w * group_size + local_k,
    w,
    local_w,
    group_size,
    code,
    upper_parent,
    upper_is_left,
    range_left_out,
    range_right_out,
    children_out,
    roots_out,
  )


@wp.kernel
def stagger_pack_leaves(
  # In:
  frames: wp.array1d[int],
  rebuild_every: int,
  batch: int,
  nworld: int,
  group_size: int,
  n_items: int,
  bvh_id: wp.uint64,
  range_left: wp.array1d[int],
  range_right: wp.array1d[int],
):
  """Marks packed leaves for the active staggered batch's `2 * group_size - 1` nodes per world."""
  tid = wp.tid()
  per_world = 2 * group_size - 1
  local_w = tid // per_world
  local_n = tid - local_w * per_world
  slot = wp.max(frames[0] - 1, 0) % rebuild_every
  w = slot * batch + local_w
  if w >= nworld:
    return
  if local_n < group_size:
    node = w * group_size + local_n
  else:
    node = n_items + w * group_size + (local_n - group_size)
  _pack_leaf(bvh_id, node, group_size, range_left, range_right)


@wp.kernel
def check(
  # In:
  bvh_id: wp.uint64,
  # Out:
  ok_out: wp.array1d[int],
):
  """`_rebuildable` of the tree."""
  ok_out[0] = _rebuildable(bvh_id)


@final
class Rebuild:
  """The scratch of the in-place rebuilds of one grouped `wp.Bvh` (`nworld` groups of
  `group_size` primitives) and their gated launches.

  Raises (constructor):
    RuntimeError: for a tree whose node buffers do not fit an LBVH of its items (a tree built with
      leaves of several primitives).
  """

  def __init__(self, bvh: wp.Bvh, nworld: int, group_size: int) -> None:
    """Allocates the scratch (once: `rebuild` allocates nothing)."""
    device = bvh.device
    ok = wp.zeros(1, dtype=int, device=device)
    wp.launch(check, dim=1, inputs=[bvh.id], outputs=[ok], device=device)
    if not int(host_copy(ok)[0]):
      raise RuntimeError(
        "the world BVH cannot be rebuilt in place: its build packed several primitives into a leaf (leaf_size > 1, "
        "or leaves packed at the traversal stack's depth), and Warp's refit walks one leaf per primitive"
      )
    self.bvh = bvh
    self.nworld = nworld
    self.group_size = group_size
    n = nworld * group_size
    self._n = n
    self._low = wp.zeros(nworld, dtype=wp.vec3, device=device)
    self._inv = wp.zeros(nworld, dtype=wp.vec3, device=device)
    # 2*n scratch for Warp's stable radix sort (`wp.utils.radix_sort_pairs`). Zeroed: the sort has
    # no gate and runs on every eager frame (and every replay without conditional nodes), so it
    # reads these keys before any rebuild wrote them. Its output is read by `write_leaves` only.
    self._keys = wp.zeros(max(2 * n, 1), dtype=wp.uint64, device=device)
    self._vals = wp.zeros(max(2 * n, 1), dtype=wp.int32, device=device)
    self._end_bit = min(64, 30 + (nworld - 1).bit_length())
    self._sorted = wp.zeros(n, dtype=wp.int32, device=device)
    self._left = wp.zeros(2 * n - 1, dtype=int, device=device)
    self._right = wp.zeros(2 * n - 1, dtype=int, device=device)
    self._children = wp.zeros(max(n - 1, 1), dtype=int, device=device)
    self._always_due = wp.ones(1, dtype=int, device=device)
    self._upper_parent = wp.zeros(nworld, dtype=int, device=device)
    self._upper_is_left = wp.zeros(nworld, dtype=int, device=device)
    self._stagger_ready = False
    self._stagger_warmed: set[tuple[int, int]] = set()
    if group_size > 1:
      # Reserve Warp's persistent radix-sort temp storage outside any CUDA graph capture.
      wp.utils.radix_sort_pairs(self._keys, self._vals, n, begin_bit=0, end_bit=self._end_bit)

  def rebuild_now(
    self,
    lower: wp.array[wp.vec3, [int]],
    upper: wp.array[wp.vec3, [int]],
    roots: wp.array[int, [int]],
  ) -> None:
    """Unconditionally rebuilds all worlds into LBVH layout (initializes the static upper tree for
    subsequent staggered per-world rebuilds)."""
    self._launch(self._always_due, lower, upper, roots)
    self._stagger_ready = True

  def can_stagger(self, rebuild_every: int) -> bool:
    """Whether `rebuild_staggered` can run safely without allocating or changing state inside a
    CUDA graph capture."""
    g = self.group_size
    if g <= 1:
      return False
    if not device_caps(self.bvh.device).capturing():
      return True
    batch = (self.nworld + rebuild_every - 1) // rebuild_every
    batch_n = batch * g
    batch_end_bit = min(64, 30 + max(batch - 1, 0).bit_length())
    return self._stagger_ready and (batch_n, batch_end_bit) in self._stagger_warmed

  def rebuild_staggered(
    self,
    frames: wp.array[int, [int]],
    rebuild_every: int,
    lower: wp.array[wp.vec3, [int]],
    upper: wp.array[wp.vec3, [int]],
    roots: wp.array[int, [int]],
  ) -> None:
    """Rebuilds `ceil(nworld / rebuild_every)` worlds per frame in place without touching other
    worlds or the static cross-world upper tree, eliminating frame-`rebuild_every` p99 spikes.

    On the very first call (converting from the initial SAH tree), performs one full LBVH build so
    every world's internal nodes live in its disjoint `[n + w*g, n + (w+1)*g - 2]` slice.
    """
    g = self.group_size
    if g <= 1:
      return
    batch = (self.nworld + rebuild_every - 1) // rebuild_every
    batch_n = batch * g
    batch_end_bit = min(64, 30 + max(batch - 1, 0).bit_length())
    capturing = device_caps(self.bvh.device).capturing()
    if capturing and (not self._stagger_ready or (batch_n, batch_end_bit) not in self._stagger_warmed):
      return
    if not self._stagger_ready:
      self.rebuild_now(lower, upper, roots)
      if (batch_n, batch_end_bit) not in self._stagger_warmed:
        wp.utils.radix_sort_pairs(self._keys, self._vals, batch_n, begin_bit=0, end_bit=batch_end_bit)
        self._stagger_warmed.add((batch_n, batch_end_bit))
      return
    if (batch_n, batch_end_bit) not in self._stagger_warmed:
      wp.utils.radix_sort_pairs(self._keys, self._vals, batch_n, begin_bit=0, end_bit=batch_end_bit)
      self._stagger_warmed.add((batch_n, batch_end_bit))
    device, bvh_id = self.bvh.device, self.bvh.id
    wp.launch_tiled(
      stagger_world_bounds,
      dim=(batch,),
      inputs=[frames, rebuild_every, batch, self.nworld, g, lower, upper],
      outputs=[self._low, self._inv],
      block_dim=REDUCE_BLOCK,
      device=device,
    )
    wp.launch(
      stagger_morton_codes,
      dim=batch_n,
      inputs=[frames, rebuild_every, batch, self.nworld, g, lower, upper, self._low, self._inv],
      outputs=[self._keys, self._vals],
      device=device,
    )
    wp.utils.radix_sort_pairs(self._keys, self._vals, batch_n, begin_bit=0, end_bit=batch_end_bit)
    wp.launch(
      stagger_write_leaves,
      dim=batch_n,
      inputs=[frames, rebuild_every, batch, self.nworld, g, bvh_id, self._keys, self._vals, roots],
      outputs=[self._sorted, self._left, self._right, self._children, self._upper_parent, self._upper_is_left],
      device=device,
    )
    wp.launch(
      stagger_hierarchy,
      dim=batch_n,
      inputs=[frames, rebuild_every, batch, self.nworld, g, bvh_id, self._sorted, self._upper_parent, self._upper_is_left],
      outputs=[self._left, self._right, self._children, roots],
      device=device,
    )
    wp.launch(
      stagger_pack_leaves,
      dim=batch * (2 * g - 1),
      inputs=[frames, rebuild_every, batch, self.nworld, g, self._n, bvh_id, self._left, self._right],
      device=device,
    )

  def rebuild(
    self,
    due: wp.array[int, [int]],
    lower: wp.array[wp.vec3, [int]],
    upper: wp.array[wp.vec3, [int]],
    roots: wp.array[int, [int]],
  ) -> None:
    """A new topology from the boxes `lower` / `upper` (the tree's items) and the worlds' `roots`,
    on the frames `due` opens (no work otherwise; nothing allocated). The caller refits next.

    A captured frame records the launches as a conditional body (`wp.capture_if`): replays skip
    them on the frames without a rebuild. Eagerly each kernel tests the gate (`capture_if` would
    read it back to the host, a synchronisation), and so does every replay of a frame captured
    without conditional graph nodes (`DeviceCaps.conditional_graphs`), recorded as eagerly."""
    caps = device_caps(self.bvh.device)
    if caps.capturing() and caps.conditional_graphs:
      wp.capture_if(due, on_true=lambda: self._launch(due, lower, upper, roots))
    elif not caps.parallel_launch and not int(host_copy(due)[0]):
      return
    else:
      self._launch(due, lower, upper, roots)

  def _launch(
    self,
    due: wp.array[int, [int]],
    lower: wp.array[wp.vec3, [int]],
    upper: wp.array[wp.vec3, [int]],
    roots: wp.array[int, [int]],
  ) -> None:
    """The rebuild's gated launches (`rebuild`): while `due` is closed every kernel returns before
    writing, and the radix sort between them, which has no gate, permutes the scratch keys only."""
    device, n, g, bvh_id = self.bvh.device, self._n, self.group_size, self.bvh.id
    wp.launch_tiled(
      world_bounds,
      dim=(self.nworld,),
      inputs=[due, g, lower, upper],
      outputs=[self._low, self._inv],
      block_dim=REDUCE_BLOCK,
      device=device,
    )
    wp.launch(
      morton_codes,
      dim=n,
      inputs=[due, g, lower, upper, self._low, self._inv],
      outputs=[self._keys, self._vals],
      device=device,
    )
    if g > 1:
      wp.utils.radix_sort_pairs(self._keys, self._vals, n, begin_bit=0, end_bit=self._end_bit)
    scratch = [self._left, self._right, self._children]
    wp.launch(
      write_leaves, dim=n, inputs=[due, bvh_id, self._keys, self._vals], outputs=[self._sorted, *scratch], device=device
    )
    wp.launch(hierarchy, dim=n, inputs=[due, bvh_id, g, self._sorted], outputs=scratch, device=device)
    wp.launch(pack_leaves, dim=2 * n - 1, inputs=[due, bvh_id, g, self._left, self._right], device=device)
    wp.launch(group_roots, dim=self.nworld, inputs=[due, bvh_id], outputs=[roots], device=device)
