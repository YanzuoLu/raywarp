"""Direct access to Warp BVH nodes and traversal stacks (`cast.py`, `ordered.py`), and our mesh
BLAS queries (`native.mesh_closest` / `mesh_any`, `meshes.py`).

Our traversals read nodes through native accessors (`native.bvh_lowers` / `bvh_uppers` /
`bvh_prims` once per tree, then `bvh_node_at` / `bvh_primitive_at`, registered by
`core/kernels/native.py`); their C++ is this module's preamble, which every kernel inlining them
gets through `BUILD_OPTIONS` (`query.module_options`). The unordered walk uses Warp's depth-major
CUDA shared-stack layout for blocks <=128; CPU and larger blocks keep the local vector.

The private packed-node contract is verified for the Warp release families `VALIDATED_WARP`.
Kernel selection rejects other families before compilation; widening the set requires the
private-contract tests (every private Warp symbol raywarp uses, the node-access parity on CPU
and CUDA) and moving the package's warp-lang cap with it. Named C++ fields avoid copying a
descriptor layout into Python.

Both single-tree and two-tree scene queries use these accessors: Warp 1.18's public query can
overflow its stack on depth-32 SAH trees, so it is no alternative path.
"""

from __future__ import annotations

from typing import Final

import warp as wp

# The Warp release families (major.minor) whose private contracts were verified; the package caps
# warp-lang below the family after the last one.
# 1.19 is excluded: its float32 texture sampling is 36-46 % slower on sm_120 (warp#2258).
VALIDATED_WARP: Final = ("1.18", "1.20")


def require_compatible() -> None:
  """Raises RuntimeError for a warp-lang outside `VALIDATED_WARP` (the direct node traversal reads
  Warp's private BVH contracts), before a kernel selects it."""
  if ".".join(wp.__version__.split(".")[:2]) not in VALIDATED_WARP:
    families = ", ".join(f"{s}.x" for s in VALIDATED_WARP)
    raise RuntimeError(
      f"direct Warp BVH traversal requires a validated warp-lang ({families}); found {wp.__version__}. "
      "Install a validated Warp version (pip install raywarp resolves one)."
    )


_PREAMBLE: Final = r"""
// The mesh queries' stack depth (a test builds them with a smaller one to exercise a full stack).
#ifndef MJPBR_MESH_STACK
#define MJPBR_MESH_STACK BVH_QUERY_STACK_SIZE
#endif
// The mesh queries are called, not inlined, on the GPU: one stack frame (the 32-entry traversal
// stacks) serves every call site of a kernel instead of one per inlined copy (the per-thread local
// memory the driver reserves for every resident thread), and one copy of the loop is compiled.
#if defined(__CUDA_ARCH__)
#define MJPBR_QUERY static __noinline__
#else
#define MJPBR_QUERY inline
#endif
namespace mjpbr {
static_assert(sizeof(wp::BVHPackedNodeHalf) == 16,
              "raywarp requires the validated Warp packed BVH node contract");
// One active scene Walk (unordered or ordered) per thread. Its scene-candidate calls may enter
// Warp mesh queries, whose stacks have separate storage; no candidate recursively enters another
// scene Walk. Sharing one 32-bit node stack between unordered and ordered traversals saves 8 KiB
// of static SMEM in kernels that run both (e.g. inline primary + shadow traversal).
// Depth-major CUDA shared stacks (24 levels in SMEM + local overflow for depths 24..31):
// - blocks <= 64 (the mesh / wavefront / inline-fast default): shared `node` (6 KiB, 32-bit packed
//   ref, zero 64-bit bank conflicts) + FP16 round-down `t` (3 KiB, `cvt.rm.f16.f32`) = 9 KiB
//   (+ 256 B Warp runtime = 9.25 KiB <= 10 KiB aligned -> 10 blocks/SM = 20 warps = 41.7% FULL
//   occupancy on sm_86/sm_89 100 KiB SMEM, vs 12.25 KiB -> 13 KiB aligned -> 7 blocks = 29.2%);
// - 64 < blocks <= 128: both `node` (12 KiB) and FP16 `t` (6 KiB) fit in 18 KiB SMEM;
// - depths 24..31 (pathological >16M-prim / degenerate SAH trees), blocks > 128, and CPU fall back
//   transparently to `local[depth]`.
#ifndef MJPBR_SMEM_STACK_DEPTH
#define MJPBR_SMEM_STACK_DEPTH 24
#endif
CUDA_CALLABLE inline int& scene_node_stack_slot(int* local, int depth) {
#if defined(__CUDA_ARCH__) && WP_TILE_BLOCK_DIM <= 128
  if (depth < MJPBR_SMEM_STACK_DEPTH) {
    __shared__ int stack[MJPBR_SMEM_STACK_DEPTH * WP_TILE_BLOCK_DIM];
    const int thread = int(threadIdx.x) + int(blockDim.x)
        * (int(threadIdx.y) + int(blockDim.y) * int(threadIdx.z));
    return stack[depth * WP_TILE_BLOCK_DIM + thread];
  }
#endif
  return local[depth];
}
CUDA_CALLABLE inline int& unordered_stack_slot(int* local, int depth) {
  return scene_node_stack_slot(local, depth);
}
CUDA_CALLABLE inline int& ordered_node_slot(int* local, int depth) {
  return scene_node_stack_slot(local, depth);
}
#if defined(__CUDA_ARCH__) && WP_TILE_BLOCK_DIM <= 128
// Conservative FP16 round-down (`cvt.rm.f16.f32`) for ordered BVH entry distances:
// `decode(encode(t)) <= t` always holds (clamped at 65504.0f so far distances never false-cull),
// cutting ordered `t` SMEM to 3 KiB at block_dim=64 (6 KiB at block_dim=128).
CUDA_CALLABLE inline unsigned short encode_tmin_fp16_rd(float t) {
  const float clamped = fminf(fmaxf(t, 0.0f), 65504.0f);
  unsigned short h;
  asm("cvt.rm.f16.f32 %0, %1;" : "=h"(h) : "f"(clamped));
  return h;
}
CUDA_CALLABLE inline float decode_tmin_fp16_rd(unsigned short h) {
  float f;
  asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
  return f;
}
CUDA_CALLABLE inline unsigned short& ordered_t_smem_slot(int depth) {
  __shared__ unsigned short stack[MJPBR_SMEM_STACK_DEPTH * WP_TILE_BLOCK_DIM];
  const int thread = int(threadIdx.x) + int(blockDim.x)
      * (int(threadIdx.y) + int(blockDim.y) * int(threadIdx.z));
  return stack[depth * WP_TILE_BLOCK_DIM + thread];
}
#endif
CUDA_CALLABLE inline float ordered_t_load(const float* local, int depth) {
#if defined(__CUDA_ARCH__) && WP_TILE_BLOCK_DIM <= 128
  if (depth < MJPBR_SMEM_STACK_DEPTH) {
    return decode_tmin_fp16_rd(ordered_t_smem_slot(depth));
  }
#endif
  return local[depth];
}
CUDA_CALLABLE inline void ordered_t_write(float* local, int depth, float value) {
#if defined(__CUDA_ARCH__) && WP_TILE_BLOCK_DIM <= 128
  if (depth < MJPBR_SMEM_STACK_DEPTH) {
    ordered_t_smem_slot(depth) = encode_tmin_fp16_rd(value);
    return;
  }
#endif
  local[depth] = value;
}
// Compact 32-bit ordered-traversal node reference:
// - bit 31 == 0: inner node index `left` (0 .. 2^31 - 1).
// - bit 31 == 1, bit 30 == 0: inline leaf with `count = ((ref >> 26) & 0xF) + 1` in [1, 16] and
//   `left = ref & 0x03FFFFFF` (< 67M primitives), zero memory reads on pop.
// - bit 31 == 1, bit 30 == 1: indirect leaf storing `child_slot >> 1`; pop loads `[left, right)`
//   from `halves[(ref & 0x3FFFFFFF) << 1]` (handles >16-prim, empty, or >=67M-prim leaves).
CUDA_CALLABLE inline int pack_ordered_ref(int left, int right, int leaf, int child_slot) {
  if (!leaf) return left;
  const int count = right - left;
  if (count >= 1 && count <= 16 && (unsigned int)left < 0x04000000u) {
    return (int)(0x80000000u | ((unsigned int)(count - 1) << 26) | (unsigned int)left);
  }
  return (int)(0xC0000000u | ((unsigned int)(child_slot >> 1) & 0x3FFFFFFFu));
}
CUDA_CALLABLE inline int ordered_ref_is_leaf(int ref) { return ref < 0 ? 1 : 0; }
CUDA_CALLABLE inline int ordered_ref_left(wp::uint64 halves, int ref) {
  if (ref >= 0) return ref;
  const unsigned int u = (unsigned int)ref;
  if ((u & 0x40000000u) == 0u) return (int)(u & 0x03FFFFFFu);
  const int slot = (int)((u & 0x3FFFFFFFu) << 1);
  return int(((const wp::BVHPackedNodeHalf*)halves)[slot].i);
}
CUDA_CALLABLE inline int ordered_ref_right(wp::uint64 halves, int ref) {
  if (ref >= 0) return 0;
  const unsigned int u = (unsigned int)ref;
  if ((u & 0x40000000u) == 0u) return (int)((u & 0x03FFFFFFu) + ((u >> 26) & 0xFu) + 1u);
  const int slot = (int)((u & 0x3FFFFFFFu) << 1);
  return int(((const wp::BVHPackedNodeHalf*)halves)[slot + 1].i);
}
// One BVH node: bounds plus children (inner node) or primitive slot range [left, right) (leaf).
struct BvhNode {
  wp::vec3 lower;
  int left;
  wp::vec3 upper;
  int right;
  int leaf;
};

// A tree's descriptor fields, read once per traversed tree (not once per node: `bvh_get(id)` is a
// load through the id on every call, which the compiler does not hoist out of the loop).
CUDA_CALLABLE inline wp::uint64 bvh_lowers(wp::uint64 id) { return (wp::uint64)wp::bvh_get(id).node_lowers; }
CUDA_CALLABLE inline wp::uint64 bvh_uppers(wp::uint64 id) { return (wp::uint64)wp::bvh_get(id).node_uppers; }
CUDA_CALLABLE inline wp::uint64 bvh_prims(wp::uint64 id) { return (wp::uint64)wp::bvh_get(id).primitive_indices; }

CUDA_CALLABLE inline BvhNode bvh_node_at(wp::uint64 lowers, wp::uint64 uppers, int index) {
  const wp::BVHPackedNodeHalf lo = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)lowers, index);
  const wp::BVHPackedNodeHalf hi = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)uppers, index);
  BvhNode n;
  n.lower = wp::vec3(lo.x, lo.y, lo.z);
  n.left = int(lo.i);
  n.upper = wp::vec3(hi.x, hi.y, hi.z);
  n.right = int(hi.i);
  n.leaf = int(lo.b);
  return n;
}

CUDA_CALLABLE inline int bvh_primitive_at(wp::uint64 prims, int slot) { return ((const int*)prims)[slot]; }

// Mesh BLAS queries: Warp's `mesh_query_ray(_anyhit)` traversal (near child first, the same
// box tests and leaf order: hits identical) over packed children (below), with the watertight triangle test's per-ray shear
// computed once per query (Warp's `intersect_ray_tri_woop` recomputes it, with 2-3 divisions, for
// every triangle and indexes the vertices dynamically: local memory) and closest-hit stack entries
// skipped unread once a nearer hit is known.
//
// Stack bound: the stack holds at most one far sibling per inner node on the path to the current
// node, so a tree whose leaves are at most MJPBR_MESH_STACK (BVH_QUERY_STACK_SIZE, 32) levels
// below the root never fills it. Warp's CPU (SAH, median) and LBVH builders stop splitting at that depth; a deeper
// tree (another builder, degenerate input) would fill it, and the far child of a full stack is
// dropped (its subtree unvisited) while the walk goes on: Warp's query ends there, missing the
// near subtree and everything still pending too.
//
// Loop exits: every loop over the nodes ends at its head only, never by a jump out of its body. A
// jump out of a divergent region takes the leaving lanes off that region's convergence barrier and
// leaves them runnable while the others go on, and the GPU can then release the barrier behind the
// loop without them: the warp returns split, although the compiler keeps values of the code that
// follows in registers all lanes share. A finished ray therefore pops a sentinel (MESH_DONE, read
// from the stack so that no compiler pass can turn it back into a jump); loops written in Python
// use `nodes.opaque`.
struct MeshHit {
  float t;  // < 0: no hit
  float u;
  float v;
  int face;
  wp::vec3 normal;  // unit, mesh frame
};

// Component k of v by selects (constant indices only: registers).
CUDA_CALLABLE inline float pick(const wp::vec3& v, int k) { return k == 0 ? v[0] : (k == 1 ? v[1] : v[2]); }

// The per-ray part of the watertight test (Woop, Benthin, Wald 2013): branchless shear basis
// vectors `(rx, ry, rz)` computed once per ray so each triangle replaces 18 `pick()` selects with
// 3-term FMA/dot products, and `Az/Bz/Cz` are deferred until after the 2D edge test passes.
struct WoopRay {
  wp::vec3 rx;
  wp::vec3 ry;
  wp::vec3 rz;
};

CUDA_CALLABLE inline WoopRay woop_ray(const wp::vec3& dir) {
  int kz = wp::max_dim(dir);
  int kx = kz + 1;
  if (kx == 3) kx = 0;
  int ky = kx + 1;
  if (ky == 3) ky = 0;
  const float dz = pick(dir, kz);
  if (dz < 0.0f) {
    const int tmp = kx;
    kx = ky;
    ky = tmp;
  }
  const float sx = pick(dir, kx) / dz;
  const float sy = pick(dir, ky) / dz;
  const float sz = 1.0f / dz;
  WoopRay r;
  r.rx = wp::vec3(kx == 0 ? 1.0f : (kz == 0 ? -sx : 0.0f),
                  kx == 1 ? 1.0f : (kz == 1 ? -sx : 0.0f),
                  kx == 2 ? 1.0f : (kz == 2 ? -sx : 0.0f));
  r.ry = wp::vec3(ky == 0 ? 1.0f : (kz == 0 ? -sy : 0.0f),
                  ky == 1 ? 1.0f : (kz == 1 ? -sy : 0.0f),
                  ky == 2 ? 1.0f : (kz == 2 ? -sy : 0.0f));
  r.rz = wp::vec3(kz == 0 ? sz : 0.0f,
                  kz == 1 ? sz : 0.0f,
                  kz == 2 ? sz : 0.0f);
  return r;
}

// `intersect_ray_tri_woop` after its per-ray setup: branchless shear projection, deferred `Az/Bz/Cz`
// and deferred `1.0f / det` + `(u, v)` until after the edge test and `max_t` bound check.
// When `cull` is true, back faces (`U < 0 || V < 0 || W < 0`) are rejected before `det` / `T`.
CUDA_CALLABLE inline bool woop_triangle(const WoopRay& r, const wp::vec3& p, const wp::vec3& a, const wp::vec3& b,
                                        const wp::vec3& c, bool cull, float max_t, float& t, float& u, float& v) {
  const wp::vec3 A = a - p;
  const wp::vec3 B = b - p;
  const wp::vec3 C = c - p;
  const float Ax = A[0] * r.rx[0] + A[1] * r.rx[1] + A[2] * r.rx[2];
  const float Ay = A[0] * r.ry[0] + A[1] * r.ry[1] + A[2] * r.ry[2];
  const float Bx = B[0] * r.rx[0] + B[1] * r.rx[1] + B[2] * r.rx[2];
  const float By = B[0] * r.ry[0] + B[1] * r.ry[1] + B[2] * r.ry[2];
  const float Cx = C[0] * r.rx[0] + C[1] * r.rx[1] + C[2] * r.rx[2];
  const float Cy = C[0] * r.ry[0] + C[1] * r.ry[1] + C[2] * r.ry[2];
  float U = wp::diff_product(Cx, By, Cy, Bx);
  float V = wp::diff_product(Ax, Cy, Ay, Cx);
  float W = wp::diff_product(Bx, Ay, By, Ax);
  if (U == 0.0f || V == 0.0f || W == 0.0f) {
    const double CxBy = (double)Cx * (double)By;
    const double CyBx = (double)Cy * (double)Bx;
    U = (float)(CxBy - CyBx);
    const double AxCy = (double)Ax * (double)Cy;
    const double AyCx = (double)Ay * (double)Cx;
    V = (float)(AxCy - AyCx);
    const double BxAy = (double)Bx * (double)Ay;
    const double ByAx = (double)By * (double)Ax;
    W = (float)(BxAy - ByAx);
  }
  if (cull) {
    if (U < 0.0f || V < 0.0f || W < 0.0f) return false;
  } else {
    if ((U < 0.0f || V < 0.0f || W < 0.0f) && (U > 0.0f || V > 0.0f || W > 0.0f)) return false;
  }
  const float det = U + V + W;
  if (det == 0.0f) return false;
  const float Az = A[0] * r.rz[0] + A[1] * r.rz[1] + A[2] * r.rz[2];
  const float Bz = B[0] * r.rz[0] + B[1] * r.rz[1] + B[2] * r.rz[2];
  const float Cz = C[0] * r.rz[0] + C[1] * r.rz[1] + C[2] * r.rz[2];
  const float T = U * Az + V * Bz + W * Cz;
  const int det_sign = wp::sign_mask(det);
  const float T_signed = wp::xorf(T, det_sign);
  if (T_signed < 0.0f) return false;
  if (T_signed > max_t * fabsf(det) * 1.000001f) return false;
  const float rcp_det = 1.0f / det;
  const float tt = T * rcp_det;
  if (tt < 0.0f || tt >= max_t) return false;
  u = U * rcp_det;
  v = V * rcp_det;
  t = tt;
  return true;
}

// Division-free shadow-ray triangle test: skips `1.0f / det` and barycentric writes by testing
// `0 <= xorf(T, det_sign) < max_t * fabsf(det)`.
CUDA_CALLABLE inline bool woop_triangle_any(const WoopRay& r, const wp::vec3& p, const wp::vec3& a, const wp::vec3& b,
                                            const wp::vec3& c, float max_t) {
  const wp::vec3 A = a - p;
  const wp::vec3 B = b - p;
  const wp::vec3 C = c - p;
  const float Ax = A[0] * r.rx[0] + A[1] * r.rx[1] + A[2] * r.rx[2];
  const float Ay = A[0] * r.ry[0] + A[1] * r.ry[1] + A[2] * r.ry[2];
  const float Bx = B[0] * r.rx[0] + B[1] * r.rx[1] + B[2] * r.rx[2];
  const float By = B[0] * r.ry[0] + B[1] * r.ry[1] + B[2] * r.ry[2];
  const float Cx = C[0] * r.rx[0] + C[1] * r.rx[1] + C[2] * r.rx[2];
  const float Cy = C[0] * r.ry[0] + C[1] * r.ry[1] + C[2] * r.ry[2];
  float U = wp::diff_product(Cx, By, Cy, Bx);
  float V = wp::diff_product(Ax, Cy, Ay, Cx);
  float W = wp::diff_product(Bx, Ay, By, Ax);
  if (U == 0.0f || V == 0.0f || W == 0.0f) {
    const double CxBy = (double)Cx * (double)By;
    const double CyBx = (double)Cy * (double)Bx;
    U = (float)(CxBy - CyBx);
    const double AxCy = (double)Ax * (double)Cy;
    const double AyCx = (double)Ay * (double)Cx;
    V = (float)(AxCy - AyCx);
    const double BxAy = (double)Bx * (double)Ay;
    const double ByAx = (double)By * (double)Ax;
    W = (float)(BxAy - ByAx);
  }
  if ((U < 0.0f || V < 0.0f || W < 0.0f) && (U > 0.0f || V > 0.0f || W > 0.0f)) return false;
  const float det = U + V + W;
  if (det == 0.0f) return false;
  const float Az = A[0] * r.rz[0] + A[1] * r.rz[1] + A[2] * r.rz[2];
  const float Bz = B[0] * r.rz[0] + B[1] * r.rz[1] + B[2] * r.rz[2];
  const float Cz = C[0] * r.rz[0] + C[1] * r.rz[1] + C[2] * r.rz[2];
  const float T = U * Az + V * Bz + W * Cz;
  const int det_sign = wp::sign_mask(det);
  const float T_signed = wp::xorf(T, det_sign);
  return T_signed >= 0.0f && T_signed < max_t * fabsf(det);
}

// Packed BVH2 children (Aila-Laine 2009): for inner node i, the lower and upper halves of its
// left child, then of its right child, in 64 contiguous bytes at halves[4 i] (one cache line
// instead of four sectors in two arrays). A leaf child keeps Warp's halves (leaf bit, primitive
// slot range); an inner child's halves carry its own node index (`i` of the lower half), so the
// traversal's node reference (`bvh_query_node_pack` of the halves) is the index to read next.
CUDA_CALLABLE inline void pack_node(const wp::BVH& bvh, wp::uint64 halves, int index) {
  if (index >= bvh.num_nodes) return;
  const wp::BVHPackedNodeHalf lo = bvh.node_lowers[index];
  if (lo.b) return;
  wp::BVHPackedNodeHalf* out = (wp::BVHPackedNodeHalf*)halves + 4 * index;
  const int child[2] = {int(lo.i), int(bvh.node_uppers[index].i)};
  for (int k = 0; k < 2; ++k) {
    wp::BVHPackedNodeHalf l = bvh.node_lowers[child[k]];
    wp::BVHPackedNodeHalf u = bvh.node_uppers[child[k]];
    if (!l.b) {
      l.i = (unsigned int)child[k];
      u.i = 0u;
    }
    out[2 * k] = l;
    out[2 * k + 1] = u;
  }
}

// A mesh's triangles gathered in leaf-slot order after its packed children: slot s (the
// triangle `primitive_indices[s]`) is three 16-byte vertices at packed_tris(...)[3 s] loaded via
// 128-bit `__ldg` on CUDA, with `primitive_indices[s]` bit-packed into `out[0].w` so even a hit
// never chases `mesh.bvh.primitive_indices`. Same vertices, same hits.
struct alignas(16) Vertex4 {
  float x;
  float y;
  float z;
  float w;
};

CUDA_CALLABLE inline float int_as_float_bits(int i) {
#if defined(__CUDA_ARCH__)
  return __int_as_float(i);
#else
  float f;
  memcpy(&f, &i, sizeof(f));
  return f;
#endif
}

CUDA_CALLABLE inline int float_as_int_bits(float f) {
#if defined(__CUDA_ARCH__)
  return __float_as_int(f);
#else
  int i;
  memcpy(&i, &f, sizeof(i));
  return i;
#endif
}

CUDA_CALLABLE inline const Vertex4* packed_tris(wp::uint64 halves, const wp::BVH& bvh) {
  return (const Vertex4*)(halves + (wp::uint64)64 * (wp::uint64)bvh.max_nodes);
}

CUDA_CALLABLE inline wp::vec4 load_v4(const Vertex4* q) {
#if defined(__CUDA_ARCH__)
  const float4 v = __ldg(reinterpret_cast<const float4*>(q));
  return wp::vec4(v.x, v.y, v.z, v.w);
#else
  return wp::vec4(q->x, q->y, q->z, q->w);
#endif
}

CUDA_CALLABLE inline wp::vec3 load_v3(const Vertex4* q) {
#if defined(__CUDA_ARCH__)
  const float4 v = __ldg(reinterpret_cast<const float4*>(q));
  return wp::vec3(v.x, v.y, v.z);
#else
  return wp::vec3(q->x, q->y, q->z);
#endif
}

// Node capacity, triangle count and packing (children of node `index`, triangle of slot `index`)
// of a mesh's BVH (id 0: none), or node capacity and packing of a plain Warp BVH.
CUDA_CALLABLE inline int mesh_max_nodes(wp::uint64 id) { return id == 0 ? 0 : wp::mesh_get(id).bvh.max_nodes; }
CUDA_CALLABLE inline int mesh_num_items(wp::uint64 id) { return id == 0 ? 0 : wp::mesh_get(id).bvh.num_items; }
CUDA_CALLABLE inline void mesh_pack_node(wp::uint64 id, wp::uint64 halves, int index) {
  if (id == 0) return;
  const wp::Mesh& mesh = wp::mesh_get(id);
  pack_node(mesh.bvh, halves, index);
  if (index < mesh.bvh.num_items) {
    const int prim = mesh.bvh.primitive_indices[index];
    Vertex4* out = (Vertex4*)packed_tris(halves, mesh.bvh) + 3 * index;
    for (int k = 0; k < 3; ++k) {
      const wp::vec3 p = mesh.points[mesh.indices[prim * 3 + k]];
      out[k].x = p[0];
      out[k].y = p[1];
      out[k].z = p[2];
      out[k].w = k == 0 ? int_as_float_bits(prim) : 0.0f;
    }
  }
}
CUDA_CALLABLE inline int bvh_max_nodes(wp::uint64 id) { return id == 0 ? 0 : wp::bvh_get(id).max_nodes; }
// The recorded depth of a mesh's BVH or a plain BVH (0: none, or not recorded by a build that
// kept the tree within BVH_QUERY_STACK_SIZE levels).
CUDA_CALLABLE inline int mesh_max_depth(wp::uint64 id) { return id == 0 ? 0 : wp::mesh_get(id).bvh.max_depth; }
CUDA_CALLABLE inline int bvh_max_depth(wp::uint64 id) { return id == 0 ? 0 : wp::bvh_get(id).max_depth; }
CUDA_CALLABLE inline void bvh_pack_node(wp::uint64 id, wp::uint64 halves, int index) {
  if (id != 0) pack_node(wp::bvh_get(id), halves, index);
}

// A packed child (its lower half at `slot`) as a BvhNode: bounds, then the slot range of a
// leaf or, for an inner node, its own index in `left`.
CUDA_CALLABLE inline BvhNode packed_child(wp::uint64 halves, int slot) {
  const wp::BVHPackedNodeHalf lo = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)halves, slot);
  const wp::BVHPackedNodeHalf hi = wp::bvh_load_node((const wp::BVHPackedNodeHalf*)halves, slot + 1);
  BvhNode n;
  n.lower = wp::vec3(lo.x, lo.y, lo.z);
  n.left = int(lo.i);
  n.upper = wp::vec3(hi.x, hi.y, hi.z);
  n.right = int(hi.i);
  n.leaf = int(lo.b);
  return n;
}

// One inner node's expansion (`node_idx`: its inner node index): both children's box tests before
// `limit` (Warp's `mesh_query_ray_intersect_aabb`), the nearer hit child first, encoded as compact
// 32-bit `pack_ordered_ref` references (halving stack storage and eliminating 64-bit stack spills).
struct Expansion {
  int near;     // the child to visit next (hits >= 1)
  int far;      // the other hit child (hits == 2)
  float far_t;  // its box entry distance
  int hits;     // children hit: 0, 1 or 2
};

// FMA slab test for non-axis-aligned rays (`fast_aabb`): `fmaf(box, rcp_dir, -start * rcp_dir)`
// replaces `(box - start) * rcp_dir` with 6 single-cycle FMAs per box and folds `lmin < limit`.
CUDA_CALLABLE inline float fmin2(float a, float b) {
#if defined(__CUDA_ARCH__)
  return fminf(a, b);
#else
  return a < b ? a : b;
#endif
}

CUDA_CALLABLE inline float fmax2(float a, float b) {
#if defined(__CUDA_ARCH__)
  return fmaxf(a, b);
#else
  return a > b ? a : b;
#endif
}

CUDA_CALLABLE inline bool intersect_aabb_fma(const wp::vec3& rcp_dir, const wp::vec3& neg_origin_rcp,
                                             const wp::vec3& lower, const wp::vec3& upper, float limit, float& t) {
  const float x0 = fmaf(lower[0], rcp_dir[0], neg_origin_rcp[0]);
  const float x1 = fmaf(upper[0], rcp_dir[0], neg_origin_rcp[0]);
  const float y0 = fmaf(lower[1], rcp_dir[1], neg_origin_rcp[1]);
  const float y1 = fmaf(upper[1], rcp_dir[1], neg_origin_rcp[1]);
  const float z0 = fmaf(lower[2], rcp_dir[2], neg_origin_rcp[2]);
  const float z1 = fmaf(upper[2], rcp_dir[2], neg_origin_rcp[2]);
  const float lmin = fmax2(fmax2(fmin2(x0, x1), fmin2(y0, y1)), fmin2(z0, z1));
  const float lmax = fmin2(fmin2(fmax2(x0, x1), fmax2(y0, y1)), fmax2(z0, z1));
  t = lmin;
  return (lmax >= 0.0f) & (lmax >= lmin) & (lmin < limit);
}

CUDA_CALLABLE inline Expansion expand(const wp::BVHPackedNodeHalf* packed, int node_idx, const wp::vec3& start,
                                      const wp::vec3& dir, const wp::vec3& rcp_dir, const wp::vec3& neg_origin_rcp,
                                      bool fast_aabb, float limit) {
  const int index = 4 * node_idx;
  const wp::BVHPackedNodeHalf ll = wp::bvh_load_node(packed, index);
  const wp::BVHPackedNodeHalf lu = wp::bvh_load_node(packed, index + 1);
  const wp::BVHPackedNodeHalf rl = wp::bvh_load_node(packed, index + 2);
  const wp::BVHPackedNodeHalf ru = wp::bvh_load_node(packed, index + 3);
  float t0 = FLT_MAX;
  float t1 = FLT_MAX;
  bool h0;
  bool h1;
  if (fast_aabb) {
    h0 = intersect_aabb_fma(rcp_dir, neg_origin_rcp, wp::vec3(ll.x, ll.y, ll.z), wp::vec3(lu.x, lu.y, lu.z), limit, t0);
    h1 = intersect_aabb_fma(rcp_dir, neg_origin_rcp, wp::vec3(rl.x, rl.y, rl.z), wp::vec3(ru.x, ru.y, ru.z), limit, t1);
  } else {
    h0 = wp::mesh_query_ray_intersect_aabb(start, dir, rcp_dir, false, wp::vec3(ll.x, ll.y, ll.z),
                                           wp::vec3(lu.x, lu.y, lu.z), t0) && t0 < limit;
    h1 = wp::mesh_query_ray_intersect_aabb(start, dir, rcp_dir, false, wp::vec3(rl.x, rl.y, rl.z),
                                           wp::vec3(ru.x, ru.y, ru.z), t1) && t1 < limit;
  }
  const int ln = pack_ordered_ref(int(ll.i), int(lu.i), int(ll.b), index);
  const int rn = pack_ordered_ref(int(rl.i), int(ru.i), int(rl.b), index + 2);
  const bool near_left = h0 && (!h1 || t0 < t1);
  Expansion e;
  e.near = near_left ? ln : rn;
  e.far = near_left ? rn : ln;
  e.far_t = near_left ? t1 : t0;
  e.hits = int(h0) + int(h1);
  return e;
}

// The bottom entry of the closest and any-hit queries' stacks: no node is left.
constexpr int MESH_DONE = -1;

// Pops the next pending node the ray enters before `limit` (entries beyond it are skipped unread),
// or the MESH_DONE below them.
CUDA_CALLABLE inline int pop_nearer(const int* stack, const float* stack_t, int& count, float limit) {
  do {
    --count;
  } while (count > 0 && !(stack_t[count] < limit));
  return stack[count];
}

CUDA_CALLABLE inline void decode_leaf_range(wp::uint64 halves, int ref, int& pc, int& end) {
  const unsigned int u = (unsigned int)ref;
  if ((u & 0x40000000u) == 0u) {
    pc = (int)(u & 0x03FFFFFFu);
    end = pc + (int)(((u >> 26) & 0xFu) + 1u);
  } else {
    const int slot = (int)((u & 0x3FFFFFFFu) << 1);
    const wp::BVHPackedNodeHalf* packed = (const wp::BVHPackedNodeHalf*)halves;
    pc = int(packed[slot].i);
    end = int(packed[slot + 1].i);
  }
}

// Traversal counts of a counted query (`Features.counters` builds): `counts` is the address of
// three consecutive int64 counters of a contiguous row of the counters table (`context.py`): BLAS
// nodes expanded, triangles tested, dropped stack entries; or 0 (no counting: the counting code is
// compiled out of every call site passing a constant 0).
struct QueryCounts {
  int nodes = 0;
  int tris = 0;
  int drops = 0;
};

CUDA_CALLABLE inline void add_count(wp::uint64 address, int n) {
  if (n == 0) return;
#if defined(__CUDA_ARCH__)
  atomicAdd((unsigned long long*)address, (unsigned long long)(long long)n);
#else
  *(long long*)address += n;  // CPU kernels run one thread at a time
#endif
}

CUDA_CALLABLE inline void add_counts(wp::uint64 counts, const QueryCounts& c) {
  add_count(counts, c.nodes);
  add_count(counts + 8, c.tris);
  add_count(counts + 16, c.drops);
}

// Closest hit of the ray (start, dir) before max_t on mesh `id` (packed children and triangles at `halves`)
// below node `root` (-1: the root). `cull`: back faces (dot(dir, normal) >= 0) are skipped inside
// the leaves. `start`/`dir` passed by value so `__noinline__` keeps them in registers (no local spills).
template <bool COUNT>
CUDA_CALLABLE MJPBR_QUERY MeshHit mesh_closest_t(wp::uint64 id, wp::uint64 halves, wp::vec3 start,
                                                 wp::vec3 dir, float max_t, int root, bool cull,
                                                 wp::uint64 counts) {
  if (id == 0 || halves == 0) {
    MeshHit miss;
    miss.t = -1.0f;
    miss.u = 0.0f;
    miss.v = 0.0f;
    miss.face = -1;
    miss.normal = wp::vec3(0.0f);
    return miss;
  }
  const wp::BVHPackedNodeHalf* packed = (const wp::BVHPackedNodeHalf*)halves;
  const wp::Mesh& mesh = wp::mesh_get(id);
  const Vertex4* tris = packed_tris(halves, mesh.bvh);
  const WoopRay ray = woop_ray(dir);
  MeshHit hit;
  hit.t = max_t;
  hit.face = -1;
  hit.u = 0.0f;
  hit.v = 0.0f;
  QueryCounts n;
  const int root_idx = root == -1 ? *mesh.bvh.root : root;
  const wp::BVHPackedNodeHalf root_lo = wp::bvh_load_node(mesh.bvh.node_lowers, root_idx);
  int node = root_idx;
  if (root_lo.b) {
    const int r_pc = int(root_lo.i);
    const int r_end = int(wp::bvh_load_node(mesh.bvh.node_uppers, root_idx).i);
    const int r_cnt = r_end - r_pc;
    if (r_cnt >= 1 && r_cnt <= 16 && (unsigned int)r_pc < 0x04000000u) {
      node = (int)(0x80000000u | ((unsigned int)(r_cnt - 1) << 26) | (unsigned int)r_pc);
    } else {
      node = -2;
    }
  }
  int stack[MJPBR_MESH_STACK + 1];
  float stack_t[MJPBR_MESH_STACK + 1];
  stack[0] = MESH_DONE;
  int count = 1;
  const wp::vec3 safe = wp::mesh_query_ray_safe_dir(dir);
  const wp::vec3 rcp_dir(1.0f / safe[0], 1.0f / safe[1], 1.0f / safe[2]);
  const wp::vec3 neg_origin_rcp(-start[0] * rcp_dir[0], -start[1] * rcp_dir[1], -start[2] * rcp_dir[2]);
  const bool fast_aabb = wp::mesh_query_ray_use_fast_aabb(dir);
  while (node != MESH_DONE) {
    if (node < 0) {
      int pc, end;
      if (node == -2) {
        pc = int(root_lo.i);
        end = int(wp::bvh_load_node(mesh.bvh.node_uppers, root_idx).i);
      } else {
        decode_leaf_range(halves, node, pc, end);
      }
      for (; pc < end; ++pc) {
        if (COUNT) ++n.tris;
        const wp::vec3 a = load_v3(tris + 3 * pc);
        const wp::vec3 b = load_v3(tris + 3 * pc + 1);
        const wp::vec3 c = load_v3(tris + 3 * pc + 2);
        float t, u, v;
        if (woop_triangle(ray, start, a, b, c, cull, hit.t, t, u, v)) {
          hit.t = t;
          hit.u = u;
          hit.v = v;
          hit.face = pc;  // the slot; its primitive and normal below
        }
      }
      node = pop_nearer(stack, stack_t, count, hit.t);
      continue;
    }
    if (COUNT) ++n.nodes;
    const Expansion e = expand(packed, node, start, dir, rcp_dir, neg_origin_rcp, fast_aabb, hit.t);
    if (e.hits == 2) {
      if (count <= MJPBR_MESH_STACK) {  // full (a tree deeper than 32 levels, see above): the far child is dropped
        stack[count] = e.far;
        stack_t[count] = e.far_t;
        ++count;
      } else if (COUNT) {
        ++n.drops;
      }
      node = e.near;
    } else if (e.hits == 1) {
      node = e.near;
    } else {
      node = pop_nearer(stack, stack_t, count, hit.t);
    }
  }
  if (COUNT) add_counts(counts, n);
  if (hit.face < 0) {
    hit.t = -1.0f;
    hit.normal = wp::vec3(0.0f);
  } else {
    const wp::vec4 va = load_v4(tris + 3 * hit.face);
    const wp::vec3 b = load_v3(tris + 3 * hit.face + 1);
    const wp::vec3 c = load_v3(tris + 3 * hit.face + 2);
    const wp::vec3 a(va[0], va[1], va[2]);
    hit.face = float_as_int_bits(va[3]);
    hit.normal = wp::normalize(wp::cross(b - a, c - a));
  }
  return hit;
}

// Whether the ray hits mesh `id` below node `root` (-1: the root) before max_t (shadow rays).
template <bool COUNT>
CUDA_CALLABLE MJPBR_QUERY bool mesh_any_t(wp::uint64 id, wp::uint64 halves, wp::vec3 start, wp::vec3 dir,
                                          float max_t, int root, wp::uint64 counts) {
  if (id == 0 || halves == 0) return false;
  const wp::BVHPackedNodeHalf* packed = (const wp::BVHPackedNodeHalf*)halves;
  const wp::Mesh& mesh = wp::mesh_get(id);
  const Vertex4* tris = packed_tris(halves, mesh.bvh);
  const WoopRay ray = woop_ray(dir);
  QueryCounts n;
  const int root_idx = root == -1 ? *mesh.bvh.root : root;
  const wp::BVHPackedNodeHalf root_lo = wp::bvh_load_node(mesh.bvh.node_lowers, root_idx);
  int node = root_idx;
  if (root_lo.b) {
    const int r_pc = int(root_lo.i);
    const int r_end = int(wp::bvh_load_node(mesh.bvh.node_uppers, root_idx).i);
    const int r_cnt = r_end - r_pc;
    if (r_cnt >= 1 && r_cnt <= 16 && (unsigned int)r_pc < 0x04000000u) {
      node = (int)(0x80000000u | ((unsigned int)(r_cnt - 1) << 26) | (unsigned int)r_pc);
    } else {
      node = -2;
    }
  }
  int stack[MJPBR_MESH_STACK + 1];
  stack[0] = MESH_DONE;
  int count = 1;
  bool found = false;
  const wp::vec3 safe = wp::mesh_query_ray_safe_dir(dir);
  const wp::vec3 rcp_dir(1.0f / safe[0], 1.0f / safe[1], 1.0f / safe[2]);
  const wp::vec3 neg_origin_rcp(-start[0] * rcp_dir[0], -start[1] * rcp_dir[1], -start[2] * rcp_dir[2]);
  const bool fast_aabb = wp::mesh_query_ray_use_fast_aabb(dir);
  while (node != MESH_DONE) {
    if (node < 0) {
      int pc, end;
      if (node == -2) {
        pc = int(root_lo.i);
        end = int(wp::bvh_load_node(mesh.bvh.node_uppers, root_idx).i);
      } else {
        decode_leaf_range(halves, node, pc, end);
      }
      for (; pc < end && !found; ++pc) {
        if (COUNT) ++n.tris;
        const wp::vec3 a = load_v3(tris + 3 * pc);
        const wp::vec3 b = load_v3(tris + 3 * pc + 1);
        const wp::vec3 c = load_v3(tris + 3 * pc + 2);
        found = woop_triangle_any(ray, start, a, b, c, max_t);
      }
      count = found ? 0 : count - 1;  // a hit goes straight to the sentinel
      node = stack[count];
      continue;
    }
    if (COUNT) ++n.nodes;
    const Expansion e = expand(packed, node, start, dir, rcp_dir, neg_origin_rcp, fast_aabb, max_t);
    if (e.hits == 2) {
      if (count <= MJPBR_MESH_STACK) {
        stack[count++] = e.far;
      } else if (COUNT) {
        ++n.drops;  // full: the far child is dropped
      }
      node = e.near;
    } else if (e.hits == 1) {
      node = e.near;
    } else {
      node = stack[--count];
    }
  }
  if (COUNT) add_counts(counts, n);
  return found;
}

// The queries: `counts` 0 (a constant at every uncounted call site, which removes the counting
// copy) or the address of the counters (`QueryCounts`).
CUDA_CALLABLE inline MeshHit mesh_closest(wp::uint64 id, wp::uint64 halves, const wp::vec3& start, const wp::vec3& dir,
                                          float max_t, int root, bool cull, wp::uint64 counts) {
  if (counts != 0) return mesh_closest_t<true>(id, halves, start, dir, max_t, root, cull, counts);
  return mesh_closest_t<false>(id, halves, start, dir, max_t, root, cull, 0);
}

CUDA_CALLABLE inline bool mesh_any(wp::uint64 id, wp::uint64 halves, const wp::vec3& start, const wp::vec3& dir,
                                   float max_t, int root, wp::uint64 counts) {
  if (counts != 0) return mesh_any_t<true>(id, halves, start, dir, max_t, root, counts);
  return mesh_any_t<false>(id, halves, start, dir, max_t, root, 0);
}
// A resumable closest-hit walk of one mesh BLAS for alpha-tested meshes: `mesh_walk_next` stops at
// every candidate triangle hit before the walk's limit (in nearest-node-first order, as
// `mesh_closest`) and hands it to the caller, which tests the triangle's texel and either ignores
// it or accepts it (a closest query then lowers `limit` to its distance; an any-hit query stops).
// One traversal visits each node once, however many cut-out layers the ray crosses. The walk's
// state is a Warp struct W (`nodes.MeshWalk`): its pending 32-bit node refs and entry distances,
// the current node (MESH_WALK_NONE: pop next) and leaf slots, the limit, and the candidate (t, u,
// v, primitive, mesh-frame unit normal).
constexpr int MESH_WALK_NONE = -1;

// The walk holds `nodes.STACK` (32) pending nodes: a smaller (test) stack fits, a larger one does not.
static_assert(MJPBR_MESH_STACK <= 32, "MeshWalk holds 32 pending nodes");

template <class W>
CUDA_CALLABLE inline void mesh_walk_start(W& w, wp::uint64 id, float max_t, int root) {
  if (id == 0) {
    w.count = 0;
    w.limit = max_t;
    w.node = MESH_WALK_NONE;
    w.slot = 0;
    w.slot_end = 0;
    return;
  }
  const wp::Mesh& mesh = wp::mesh_get(id);
  const int root_idx = root == -1 ? *mesh.bvh.root : root;
  const wp::BVHPackedNodeHalf lo = wp::bvh_load_node(mesh.bvh.node_lowers, root_idx);
  w.count = 0;
  w.limit = max_t;
  if (lo.b) {
    w.node = MESH_WALK_NONE;
    w.slot = int(lo.i);
    w.slot_end = int(wp::bvh_load_node(mesh.bvh.node_uppers, root_idx).i);
  } else {
    w.node = root_idx;
    w.slot = 0;
    w.slot_end = 0;
  }
}

template <class W, bool COUNT>
CUDA_CALLABLE MJPBR_QUERY bool mesh_walk_next_t(W& w, wp::uint64 id, wp::uint64 halves, wp::vec3 start,
                                                wp::vec3 dir, bool cull, wp::uint64 counts) {
  if (id == 0 || halves == 0) return false;
  const wp::BVHPackedNodeHalf* packed = (const wp::BVHPackedNodeHalf*)halves;
  const wp::Mesh& mesh = wp::mesh_get(id);
  const wp::vec3 safe = wp::mesh_query_ray_safe_dir(dir);
  const wp::vec3 rcp_dir(1.0f / safe[0], 1.0f / safe[1], 1.0f / safe[2]);
  const wp::vec3 neg_origin_rcp(-start[0] * rcp_dir[0], -start[1] * rcp_dir[1], -start[2] * rcp_dir[2]);
  const bool fast_aabb = wp::mesh_query_ray_use_fast_aabb(dir);
  const WoopRay ray = woop_ray(dir);
  const Vertex4* tris = packed_tris(halves, mesh.bvh);
  const float limit = w.limit;
  QueryCounts n;
  int count = w.count;
  int node = w.node;
  int pc = w.slot;
  int end = w.slot_end;
  int face = -1;  // the candidate's primitive
  while (face < 0 && (pc < end || node != MESH_WALK_NONE || count > 0)) {
    for (; pc < end && face < 0; ++pc) {
      if (COUNT) ++n.tris;
      const wp::vec4 va = load_v4(tris + 3 * pc);
      const wp::vec3 a(va[0], va[1], va[2]);
      const wp::vec3 b = load_v3(tris + 3 * pc + 1);
      const wp::vec3 c = load_v3(tris + 3 * pc + 2);
      float t, u, v;
      if (woop_triangle(ray, start, a, b, c, cull, limit, t, u, v)) {
        w.t = t;
        w.u = u;
        w.v = v;
        w.normal = wp::normalize(wp::cross(b - a, c - a));
        face = float_as_int_bits(va[3]);
      }
    }
    if (face < 0 && node == MESH_WALK_NONE) {
      // Pending nodes entered beyond the limit are skipped unread.
      while (count > 0 && node == MESH_WALK_NONE) {
        --count;
        if (w.stack_t.c[count] < limit) node = w.stack.c[count];
      }
    }
    if (node < MESH_WALK_NONE) {
      decode_leaf_range(halves, node, pc, end);
      node = MESH_WALK_NONE;
    } else if (node != MESH_WALK_NONE) {
      if (COUNT) ++n.nodes;
      const Expansion e = expand(packed, node, start, dir, rcp_dir, neg_origin_rcp, fast_aabb, limit);
      if (e.hits == 2) {
        if (count < MJPBR_MESH_STACK) {  // full: the far child is dropped (see `mesh_closest_t`)
          w.stack.c[count] = e.far;
          w.stack_t.c[count] = e.far_t;
          ++count;
        } else if (COUNT) {
          ++n.drops;
        }
      }
      node = e.hits > 0 ? e.near : MESH_WALK_NONE;
    }
  }
  if (face >= 0) w.face = face;
  w.count = count;
  w.node = node;
  w.slot = pc;
  w.slot_end = end;
  if (COUNT) add_counts(counts, n);
  return face >= 0;
}

template <class W>
CUDA_CALLABLE inline bool mesh_walk_next(W& w, wp::uint64 id, wp::uint64 halves, const wp::vec3& start,
                                         const wp::vec3& dir, bool cull, wp::uint64 counts) {
  if (counts != 0) return mesh_walk_next_t<W, true>(w, id, halves, start, dir, cull, counts);
  return mesh_walk_next_t<W, false>(w, id, halves, start, dir, cull, 0);
}
}  // namespace mjpbr
"""

# Module option of every kernel that inlines a traversal reading nodes directly.
BUILD_OPTIONS: Final = wp.ModuleBuildOptions(extra_cuda_preamble=_PREAMBLE, extra_cpu_preamble=_PREAMBLE)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
asm volatile("" : "+r"(x));
#endif
return x;
""")
def opaque(x: int) -> int:
  """An identity the compiler cannot see through.

  A loop that ends by `done = opaque(1)` and tests `done` at its head keeps that test: the compiler
  cannot turn the assignment into a jump out of the loop's body (`_PREAMBLE`, loop exits).
  """
  ...


# Pending siblings for a traced subtree of depth <= 32. The current child is held separately;
# pushing both children would need 33 slots at Warp's SAH builder's deepest permitted leaf.
STACK: Final = 32
IntStack = wp.types.vector(length=STACK, dtype=int)
FloatStack = wp.types.vector(length=STACK, dtype=float)


@wp.struct
class MeshWalk:
  """State of a resumable mesh-BLAS walk (`mesh_walk_start` / `mesh_walk_next`, C++ above): pending
  32-bit node references and entry distances, the current node and leaf slots, the limit (the walk
  skips hits at or beyond it; a closest query lowers it to each accepted hit), and the last
  candidate: distance `t`, barycentrics (u, v) as `native.mesh_closest`'s, primitive `face` and
  mesh-frame unit `normal`."""

  stack: IntStack
  stack_t: FloatStack
  count: int
  node: int
  slot: int
  slot_end: int
  limit: float
  t: float
  u: float
  v: float
  face: int
  normal: wp.vec3


@wp.func_native("mjpbr::mesh_walk_start(walk, mesh_id, max_t, root);")
def mesh_walk_start(
  # Out:
  walk: wp.ref[MeshWalk],
  # In:
  mesh_id: wp.uint64,
  max_t: float,
  root: int,
) -> None:
  """Starts `walk` at node `root` (-1: the root) of mesh `mesh_id` with limit `max_t`."""
  ...


@wp.func_native("return mjpbr::mesh_walk_next(walk, mesh_id, halves, start, dir, cull, counts);")
def mesh_walk_next(
  # Out:
  walk: wp.ref[MeshWalk],
  # In:
  mesh_id: wp.uint64,
  halves: wp.uint64,
  start: wp.vec3,
  dir: wp.vec3,
  cull: bool,
  counts: wp.uint64,
) -> bool:
  """The next candidate triangle hit before `walk.limit` (in `walk.t` ...), False when none is left;
  `cull`: back faces skipped; `counts`: traversal counters' address (0: none)."""
  ...


@wp.func_native("return mjpbr::unordered_stack_slot(stack.c, i);")
def unordered_int_at(
  # In:
  stack: wp.ref[IntStack],
  i: int,
) -> int:
  """Entry `i` of the active unordered walk's stack (shared memory on CUDA blocks <= 128, else
  `stack` itself: local)."""
  ...


@wp.func_native("mjpbr::unordered_stack_slot(stack.c, i) = value;")
def unordered_store(
  # Out:
  stack: wp.ref[IntStack],
  # In:
  i: int,
  value: int,
) -> None:
  """Writes entry `i` of the active unordered walk's stack (storage as `unordered_int_at`): every
  entry is written before it is read, so the shared scratch needs no initialisation."""
  ...


@wp.func_native("return mjpbr::ordered_node_slot(stack.c, i);")
def ordered_node_at(
  # In:
  stack: wp.ref[IntStack],
  i: int,
) -> int:
  """Entry `i` of the active ordered walk's node stack (32-bit packed ref; shared memory on CUDA
  blocks <= 64, else `stack` itself: local)."""
  ...


@wp.func_native("mjpbr::ordered_node_slot(stack.c, i) = value;")
def ordered_node_store(
  # Out:
  stack: wp.ref[IntStack],
  # In:
  i: int,
  value: int,
) -> None:
  """Writes entry `i` of the active ordered walk's node stack (storage as `ordered_node_at`)."""
  ...


@wp.func_native("return mjpbr::ordered_t_load(stack.c, i);")
def ordered_t_at(
  # In:
  stack: wp.ref[FloatStack],
  i: int,
) -> float:
  """Entry `i` of the active ordered walk's entry-distance stack (FP16 round-down shared memory
  on CUDA blocks <= 128, else `stack` itself: local)."""
  ...


@wp.func_native("mjpbr::ordered_t_write(stack.c, i, value);")
def ordered_t_store(
  # Out:
  stack: wp.ref[FloatStack],
  # In:
  i: int,
  value: float,
) -> None:
  """Writes entry `i` of the active ordered walk's entry-distance stack (conservative FP16
  round-down on CUDA blocks <= 128, exact float32 on CPU/large blocks)."""
  ...


@wp.func_native("return mjpbr::pack_ordered_ref(left, right, leaf, child_slot);")
def pack_ordered_ref(
  # In:
  left: int,
  right: int,
  leaf: int,
  child_slot: int,
) -> int:
  """Packs a child's `(left, right, leaf)` into a 32-bit ordered-stack ref, falling back to an
  indirect packed-child slot reference when a leaf holds >16 primitives."""
  ...


@wp.func_native("return mjpbr::ordered_ref_left(halves, ref);")
def ordered_ref_left(
  # In:
  halves: wp.uint64,
  ref: int,
) -> int:
  """Left child index or leaf primitive start of a 32-bit ordered-stack reference."""
  ...


@wp.func_native("return mjpbr::ordered_ref_right(halves, ref);")
def ordered_ref_right(
  # In:
  halves: wp.uint64,
  ref: int,
) -> int:
  """Leaf primitive end of a 32-bit ordered-stack reference (0 for inner nodes)."""
  ...


@wp.func_native("return mjpbr::ordered_ref_is_leaf(ref);")
def ordered_ref_leaf(
  # In:
  ref: int,
) -> int:
  """1 if 32-bit ordered-stack reference `ref` is a leaf, else 0."""
  ...


@wp.func
def ray_aabb(
  # In:
  origin: wp.vec3,
  rcp_dir: wp.vec3,
  lower: wp.vec3,
  upper: wp.vec3,
  max_t: float,
) -> float:
  """Entry distance (>= 0) of the ray into the closed box, or -1 if missed or beyond max_t.

  Slab test with the near / far face picked by the direction's sign (Williams et al. 2005): the
  ray is inside all three slabs on [tmin, tmax]. An axis the ray does not move along (`rcp_dir`
  +-inf, `reciprocal`) gives -inf / +inf inside its slab and an empty interval outside it; on a
  face of that slab, 0 x inf = NaN, which Warp's min / max drop (C fmin / fmax): the slab
  constrains nothing, so a ray lying in a box face still enters the box (picking the faces by
  min / max of both products made that axis +inf / +inf or -inf / -inf instead: a miss)."""
  near = wp.vec3(
    wp.where(rcp_dir[0] >= 0.0, lower[0], upper[0]),
    wp.where(rcp_dir[1] >= 0.0, lower[1], upper[1]),
    wp.where(rcp_dir[2] >= 0.0, lower[2], upper[2]),
  )
  far = wp.vec3(
    wp.where(rcp_dir[0] >= 0.0, upper[0], lower[0]),
    wp.where(rcp_dir[1] >= 0.0, upper[1], lower[1]),
    wp.where(rcp_dir[2] >= 0.0, upper[2], lower[2]),
  )
  t_near = wp.cw_mul(near - origin, rcp_dir)
  t_far = wp.cw_mul(far - origin, rcp_dir)
  tmin = wp.max(wp.max(t_near[0], t_near[1]), t_near[2])
  tmax = wp.min(wp.min(t_far[0], t_far[1]), t_far[2])
  entry = wp.max(tmin, 0.0)
  if tmax >= entry and entry < max_t:
    return entry
  return -1.0


@wp.func
def reciprocal(
  # In:
  direction: wp.vec3,
) -> wp.vec3:
  """Per-component 1 / direction (inf on zero components, as the slab test expects)."""
  return wp.vec3(1.0 / direction[0], 1.0 / direction[1], 1.0 / direction[2])
