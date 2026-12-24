"""Device evaluation of material node graphs (`scene.model.shader_graph`): one interpreter for every
graph, the tables are run-time data (no kernel per graph, no table size in a kernel key).

`eval_graph(tables, mat_id, ctx, lane, scratch)` runs material `mat_id`'s instructions in order at
shading point `ctx`, writing each result to its register `scratch[0, register, lane]`;
`read_binding(tables, leaf, semantic, lane, scratch)` then reads a leaf's bound value and
`leaf_weight` its weight. `eval_height(tables, leaf, ctx, lane, scratch)` evaluates the same code at
another point on the second page (`scratch[1]`) and returns the leaf's HEIGHT binding, leaving the
first page's results intact (a bump reads the height at three points; nothing here calls a bump).

The ops follow Blender 5.2's Cycles SVM formulas (`intern/cycles/kernel/svm`), reimplemented: the
safe Math variants, Perlin noise with its fractal modes, Voronoi in 1-4 dimensions, Wave, Checker,
Gradient, the Mix blend modes, color ramps (Blender's color-band evaluation), Mapping, Separate /
Combine (RGB, HSV, HSL), Layer Weight and Fresnel. Colors are RGB in xyz (alpha unread).
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import UV_MESH, ProjectionType, ShapeType, uv_xform
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import FLEX_HIT, GeometryFields, Hit, instance_pose
from raywarp.core.kernels.abi.structs import CameraFields, OutputCore
from raywarp.core.kernels.abi.tables import batched, emission_radiance, material_id, material_rgba, tinted_rgba
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.kernels.surface import coat_emission
from raywarp.core.shade.materials import bump, evaluate, texture
from raywarp.core.shade.materials.material import GraphTables, LayeredMaterials, Surface, lobes_of, make_relative_emission
from raywarp.core.shade.materials.shape_normal import make_smooth_normal
from raywarp.core.trace.accel.bounds import world_aabb
from raywarp.core.trace.rays import camera
from raywarp.scene.model.shader_graph import (
  BINDING_REGISTER,
  BINDING_SEMANTIC,
  BINDING_TEXTURE,
  CODE_ARG,
  CODE_DST,
  CODE_MODE,
  CODE_NPARAM,
  CODE_OP,
  CODE_PARAM,
  ENUMS,
  LEAF_BINDING,
  LEAF_MATERIAL,
  LEAF_NBINDING,
  LEAF_WEIGHT,
  OPTION_CLAMP,
  ROOT_CODE,
  ROOT_LEAF,
  ROOT_NCODE,
  ROOT_NLEAF,
  ROOT_VOLUME,
  Binding,
  Op,
)

# Keep the device-side public names used by the existing integrators.
from raywarp.scene.model.shader_graph import (
  RAY_CAMERA as RAY_CAMERA,
  RAY_DIFFUSE as RAY_DIFFUSE,
  RAY_GLOSSY as RAY_GLOSSY,
  RAY_REFLECTION as RAY_REFLECTION,
  RAY_SHADOW as RAY_SHADOW,
  RAY_SINGULAR as RAY_SINGULAR,
  RAY_TRANSMISSION as RAY_TRANSMISSION,
)

wp.set_module_options({"enable_backward": False})

_MESH: Final = int(ShapeType.MESH)
_SDF: Final = int(ShapeType.SDF)
_FLEX: Final = int(ShapeType.FLEX)
# Pages of the register scratch: the shading point's results, and the bump's offset points.
PAGE_MAIN: Final = 0
PAGE_OFFSET: Final = 1
NPAGES: Final = 2
# Scratch budget: both pages of every lane in one block (32 MiB), at most 65536 lanes.
SCRATCH_BYTES: Final = 32 * 1024 * 1024
MAX_LANES: Final = 65536

_FLT_MAX: Final = 3.402823466e38
_INV_UINT: Final = 1.0 / 4294967296.0  # Cycles' uint_to_float_incl: 1 / float(0xFFFFFFFF)
_INV_INT: Final = 1.0 / 2147483648.0  # 1 / float(0x7FFFFFFF)


def lanes(registers: int) -> int:
  """Lanes of one scratch block for a peak of `registers` registers: both pages within 32 MiB."""
  return min(MAX_LANES, SCRATCH_BYTES // (NPAGES * 16 * max(registers, 1)))


@wp.struct
class ShadingPoint:
  """Where a graph is evaluated (world units, Z up; `shader_graph` module docstring).

  Attributes:
    position: world position P.
    object_position: P in the instance's source object frame, L^-1 (P - t) (Cycles' Object
      coordinates; L `object_linear`, t `object_origin`).
    generated: the source vertices' Generated coordinates interpolated at the mesh hit, or the
      primitive's own coordinate mapping.
    generated_primitive: the analytic primitive mapping is available for an offset point.
    ng: the outward geometric normal (world, unit).
    n: the shading normal on the viewer's side (world, unit).
    tangent, bitangent: the shading frame's T and B (world, unit).
    incoming: I, the unit direction back to the viewer.
    camera: P in camera space (x right, y up, z forward).
    window: (x, y, 0) normalized device coordinates of P, origin bottom-left.
    resolution: the render camera's image size in pixels (width, height): Window's change to the
      next pixel is 1 / resolution.
    object_normal: the object-space normal a Normal Map's tangent space stands on (Cycles'
      `svm_node_normal_map`): a smooth mesh's authored corner normals interpolated, not normalized
      (`GraphTables.corner_object_normal`), else the face's unturned normal in object space.
    tangent0, tangent1: the object-space tangent (xyz) and bitangent sign (w) of UV sets 0 and 1,
      the corners' interpolated, not normalized (`GraphTables.corner_tangent`); zero where the mesh
      has none.
    object_linear: L, the linear part of the map from the instance's source object to the world
      (`object_linear`): a Normal Map's object-space vectors reach the world through its inverse
      transpose.
    uv0, uv1: the hit's UVs of sets 0 and 1.
    dpdx, dpdy: P's change to the next pixel in x / y (on the tangent plane).
    object_to_world, world_to_object: the source object frame x -> L x + t and its inverse.
    world_to_camera: world -> camera space (z forward).
    projection: camera space -> NDC: x' = m00 x / z + m02, y' = m11 y / z + m12 (perspective, m33
      0) or x' = m00 x + m03, y' = m11 y + m13 (orthographic, m33 1).
    ray_kind: the `RAY_*` bits of the ray that hit.
    occlusion: the material's occlusion values (`Op.OCCLUSION`; 1: nothing near).
  """

  position: wp.vec3
  instance: wp.int32
  attribute: wp.vec4
  bump_dx: wp.vec3
  bump_dy: wp.vec3
  bump_uv0: wp.vec4
  bump_uv1: wp.vec4
  bump_generated_dx: wp.vec3
  bump_generated_dy: wp.vec3
  bump_attribute_dx: wp.vec4
  bump_attribute_dy: wp.vec4
  object_position: wp.vec3
  generated: wp.vec3
  generated_primitive: bool
  generated_scale: wp.vec3
  generated_offset: wp.vec3
  ng: wp.vec3
  n: wp.vec3
  tangent: wp.vec3
  bitangent: wp.vec3
  incoming: wp.vec3
  camera: wp.vec3
  window: wp.vec3
  resolution: wp.vec2
  object_normal: wp.vec3
  undisplaced_normal: wp.vec3
  has_undisplaced_normal: bool
  tangent0: wp.vec4
  tangent1: wp.vec4
  object_linear: wp.mat33
  uv0: wp.vec2
  uv1: wp.vec2
  dpdx: wp.vec3
  dpdy: wp.vec3
  object_to_world: wp.mat44
  world_to_object: wp.mat44
  world_to_camera: wp.mat44
  projection: wp.mat44
  ray_kind: wp.int32
  occlusion: wp.vec4


# ------------------------------------------------------------------------------------------------
# Shading point helpers.


@wp.func
def project_window(world_to_camera: wp.mat44, projection: wp.mat44, p: wp.vec3) -> tuple[wp.vec3, wp.vec3]:
  """(camera-space P, window coordinates) of world point `p`."""
  c4 = world_to_camera @ wp.vec4(p[0], p[1], p[2], 1.0)
  c = wp.vec3(c4[0], c4[1], c4[2])
  if projection[3, 3] == 0.0:
    inv_z = wp.where(c[2] != 0.0, 1.0 / c[2], 0.0)
    x = projection[0, 0] * c[0] * inv_z + projection[0, 2]
    y = projection[1, 1] * c[1] * inv_z + projection[1, 2]
  else:
    x = projection[0, 0] * c[0] + projection[0, 3]
    y = projection[1, 1] * c[1] + projection[1, 3]
  return c, wp.vec3(x, y, 0.0)


@wp.func
def moved(ctx: ShadingPoint, dp: wp.vec3, duv0: wp.vec2, duv1: wp.vec2) -> ShadingPoint:
  """`ctx` at P + dp with UVs moved by duv0 / duv1: the position-derived coordinates (Object,
  primitive Generated, Camera, Window) recomputed, the normals, frame and incoming direction kept.
  For mesh Generated the caller supplies a same-triangle offset separately. The Object
  coordinates move by L^-1 dp from the centre's (`world_to_object`'s linear part, Cycles'
  `svm_node_tex_coord_derivative`); dp is the offset as given (a filter width applied once, not
  turned on a back face)."""
  out = ctx
  out.position = ctx.position + dp
  w = ctx.world_to_object
  out.object_position = ctx.object_position + wp.vec3(
    w[0, 0] * dp[0] + w[0, 1] * dp[1] + w[0, 2] * dp[2],
    w[1, 0] * dp[0] + w[1, 1] * dp[1] + w[1, 2] * dp[2],
    w[2, 0] * dp[0] + w[2, 1] * dp[1] + w[2, 2] * dp[2],
  )  # fmt: skip
  if ctx.generated_primitive:
    out.generated = wp.cw_mul(out.object_position, ctx.generated_scale) + ctx.generated_offset
  out.uv0 = ctx.uv0 + duv0
  out.uv1 = ctx.uv1 + duv1
  cam, win = project_window(ctx.world_to_camera, ctx.projection, out.position)
  out.camera = cam
  out.window = win
  return out


# ------------------------------------------------------------------------------------------------
# Hashes (Bob Jenkins' lookup3 and PCG, as Cycles' util/hash.h).


@wp.func
def _rot(x: wp.uint32, k: wp.uint32) -> wp.uint32:
  return (x << k) | (x >> (wp.uint32(32) - k))


@wp.func
def _final(a_in: wp.uint32, b_in: wp.uint32, c_in: wp.uint32) -> wp.uint32:
  """lookup3's final mix of (a, b, c); returns c."""
  a = a_in
  b = b_in
  c = c_in
  c = c ^ b
  c = c - _rot(b, wp.uint32(14))
  a = a ^ c
  a = a - _rot(c, wp.uint32(11))
  b = b ^ a
  b = b - _rot(a, wp.uint32(25))
  c = c ^ b
  c = c - _rot(b, wp.uint32(16))
  a = a ^ c
  a = a - _rot(c, wp.uint32(4))
  b = b ^ a
  b = b - _rot(a, wp.uint32(14))
  c = c ^ b
  c = c - _rot(b, wp.uint32(24))
  return c


@wp.func
def hash_uint(kx: wp.uint32) -> wp.uint32:
  """Jenkins' lookup3 hash of one key (Cycles' hash_uint)."""
  a = wp.uint32(0xDEADBEEF) + wp.uint32(4 + 13)
  return _final(a + kx, a, a)


@wp.func
def hash_uint2(kx: wp.uint32, ky: wp.uint32) -> wp.uint32:
  """Jenkins' lookup3 hash of two keys (Cycles' hash_uint2)."""
  a = wp.uint32(0xDEADBEEF) + wp.uint32(8 + 13)
  return _final(a + kx, a + ky, a)


@wp.func
def hash_uint3(kx: wp.uint32, ky: wp.uint32, kz: wp.uint32) -> wp.uint32:
  """Jenkins' lookup3 hash of three keys (Cycles' hash_uint3)."""
  a = wp.uint32(0xDEADBEEF) + wp.uint32(12 + 13)
  return _final(a + kx, a + ky, a + kz)


@wp.func
def hash_uint4(kx: wp.uint32, ky: wp.uint32, kz: wp.uint32, kw: wp.uint32) -> wp.uint32:
  """Jenkins' lookup3 hash of four keys (Cycles' hash_uint4)."""
  init = wp.uint32(0xDEADBEEF) + wp.uint32(16 + 13)
  a = init + kx
  b = init + ky
  c = init + kz
  # lookup3's mix(a, b, c).
  a = a - c
  a = a ^ _rot(c, wp.uint32(4))
  c = c + b
  b = b - a
  b = b ^ _rot(a, wp.uint32(6))
  a = a + c
  c = c - b
  c = c ^ _rot(b, wp.uint32(8))
  b = b + a
  a = a - c
  a = a ^ _rot(c, wp.uint32(16))
  c = c + b
  b = b - a
  b = b ^ _rot(a, wp.uint32(19))
  a = a + c
  c = c - b
  c = c ^ _rot(b, wp.uint32(4))
  b = b + a
  a = a + kw
  return _final(a, b, c)


@wp.func
def _to_float(h: wp.uint32) -> float:
  return wp.float32(h) * wp.static(_INV_UINT)


@wp.func
def _bits(x: float) -> wp.uint32:
  return wp.cast(x, wp.uint32)


@wp.func
def hash_float(k: float) -> float:
  """The hash of a float's bits, in [0, 1] (Cycles' hash_float_to_float)."""
  return _to_float(hash_uint(_bits(k)))


@wp.func
def hash_float2(kx: float, ky: float) -> float:
  """The hash of two floats' bits, in [0, 1] (Cycles' hash_float2_to_float)."""
  return _to_float(hash_uint2(_bits(kx), _bits(ky)))


@wp.func
def hash_float3(kx: float, ky: float, kz: float) -> float:
  """The hash of three floats' bits, in [0, 1] (Cycles' hash_float3_to_float)."""
  return _to_float(hash_uint3(_bits(kx), _bits(ky), _bits(kz)))


@wp.func
def hash_float4(kx: float, ky: float, kz: float, kw: float) -> float:
  """The hash of four floats' bits, in [0, 1] (Cycles' hash_float4_to_float)."""
  return _to_float(hash_uint4(_bits(kx), _bits(ky), _bits(kz), _bits(kw)))


@wp.func
def _ashr16(v: wp.uint32) -> wp.uint32:
  """Returns v ^ (v >> 16) with an arithmetic shift (the int vector hashes' shift is signed)."""
  return v ^ wp.uint32(wp.int32(v) >> 16)


@wp.func
def hash_pcg2(x: int, y: int) -> wp.vec2:
  """hash_int2_to_float2: PCG 2D, in [0, 1]."""
  vx = wp.uint32(x) * wp.uint32(1664525) + wp.uint32(1013904223)
  vy = wp.uint32(y) * wp.uint32(1664525) + wp.uint32(1013904223)
  vx = vx + vy * wp.uint32(1664525)
  vy = vy + vx * wp.uint32(1664525)
  vx = _ashr16(vx)
  vy = _ashr16(vy)
  vx = vx + vy * wp.uint32(1664525)
  vy = vy + vx * wp.uint32(1664525)
  m = wp.uint32(0x7FFFFFFF)
  return wp.vec2(wp.float32(vx & m), wp.float32(vy & m)) * wp.static(_INV_INT)


@wp.func
def hash_pcg3(x: int, y: int, z: int) -> wp.vec3:
  """hash_int3_to_float3: PCG 3D, in [0, 1]."""
  vx = wp.uint32(x) * wp.uint32(1664525) + wp.uint32(1013904223)
  vy = wp.uint32(y) * wp.uint32(1664525) + wp.uint32(1013904223)
  vz = wp.uint32(z) * wp.uint32(1664525) + wp.uint32(1013904223)
  vx = vx + vy * vz
  vy = vy + vz * vx
  vz = vz + vx * vy
  vx = _ashr16(vx)
  vy = _ashr16(vy)
  vz = _ashr16(vz)
  vx = vx + vy * vz
  vy = vy + vz * vx
  vz = vz + vx * vy
  m = wp.uint32(0x7FFFFFFF)
  return wp.vec3(wp.float32(vx & m), wp.float32(vy & m), wp.float32(vz & m)) * wp.static(_INV_INT)


@wp.func
def hash_pcg4(x: int, y: int, z: int, w: int) -> wp.vec4:
  """hash_int4_to_float4: PCG 4D, in [0, 1]."""
  vx = wp.uint32(x) * wp.uint32(1664525) + wp.uint32(1013904223)
  vy = wp.uint32(y) * wp.uint32(1664525) + wp.uint32(1013904223)
  vz = wp.uint32(z) * wp.uint32(1664525) + wp.uint32(1013904223)
  vw = wp.uint32(w) * wp.uint32(1664525) + wp.uint32(1013904223)
  vx = vx + vy * vw
  vy = vy + vz * vx
  vz = vz + vx * vy
  vw = vw + vy * vz
  vx = _ashr16(vx)
  vy = _ashr16(vy)
  vz = _ashr16(vz)
  vw = _ashr16(vw)
  vx = vx + vy * vw
  vy = vy + vz * vx
  vz = vz + vx * vy
  vw = vw + vy * vz
  m = wp.uint32(0x7FFFFFFF)
  return wp.vec4(wp.float32(vx & m), wp.float32(vy & m), wp.float32(vz & m), wp.float32(vw & m)) * wp.static(_INV_INT)


# ------------------------------------------------------------------------------------------------
# Perlin noise (Cycles' svm/noise.h) on a packed (x, y, z, w) point: 1D reads w, 2D x y, 3D x y z.


@wp.func
def _fade(t: float) -> float:
  return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


@wp.func
def _negate_if(v: float, c: int) -> float:
  return wp.where(c != 0, -v, v)


@wp.func
def _grad1(h_in: wp.uint32, x: float) -> float:
  h = wp.int32(h_in & wp.uint32(15))
  g = wp.float32(1 + (h & 7))
  return _negate_if(g, h & 8) * x


@wp.func
def _grad2(h_in: wp.uint32, x: float, y: float) -> float:
  h = wp.int32(h_in & wp.uint32(7))
  u = wp.where(h < 4, x, y)
  v = 2.0 * wp.where(h < 4, y, x)
  return _negate_if(u, h & 1) + _negate_if(v, h & 2)


@wp.func
def _grad3(h_in: wp.uint32, x: float, y: float, z: float) -> float:
  h = wp.int32(h_in & wp.uint32(15))
  u = wp.where(h < 8, x, y)
  vt = wp.where(h == 12 or h == 14, x, z)
  v = wp.where(h < 4, y, vt)
  return _negate_if(u, h & 1) + _negate_if(v, h & 2)


@wp.func
def _grad4(h_in: wp.uint32, x: float, y: float, z: float, w: float) -> float:
  h = wp.int32(h_in & wp.uint32(31))
  u = wp.where(h < 24, x, y)
  v = wp.where(h < 16, y, z)
  s = wp.where(h < 8, z, w)
  return _negate_if(u, h & 1) + _negate_if(v, h & 2) + _negate_if(s, h & 4)


@wp.func
def _lerp(a: float, b: float, t: float) -> float:
  return (1.0 - t) * a + t * b


@wp.func
def _tri_mix(
  v0: float, v1: float, v2: float, v3: float, v4: float, v5: float, v6: float, v7: float, x: float, y: float, z: float
) -> float:
  x1 = 1.0 - x
  y1 = 1.0 - y
  z1 = 1.0 - z
  return z1 * (y1 * (v0 * x1 + v1 * x) + y * (v2 * x1 + v3 * x)) + z * (y1 * (v4 * x1 + v5 * x) + y * (v6 * x1 + v7 * x))


@wp.func
def _u(i: int) -> wp.uint32:
  return wp.uint32(i)


@wp.func
def perlin_1d(x: float) -> float:
  """Unscaled 1D gradient noise (Cycles' perlin_1d)."""
  f = wp.floor(x)
  X = wp.int32(f)
  fx = x - f
  return _lerp(_grad1(hash_uint(_u(X)), fx), _grad1(hash_uint(_u(X + 1)), fx - 1.0), _fade(fx))


@wp.func
def perlin_2d(x: float, y: float) -> float:
  """Unscaled 2D gradient noise (Cycles' perlin_2d)."""
  f0 = wp.floor(x)
  f1 = wp.floor(y)
  X = wp.int32(f0)
  Y = wp.int32(f1)
  fx = x - f0
  fy = y - f1
  u = _fade(fx)
  v = _fade(fy)
  v0 = _grad2(hash_uint2(_u(X), _u(Y)), fx, fy)
  v1 = _grad2(hash_uint2(_u(X + 1), _u(Y)), fx - 1.0, fy)
  v2 = _grad2(hash_uint2(_u(X), _u(Y + 1)), fx, fy - 1.0)
  v3 = _grad2(hash_uint2(_u(X + 1), _u(Y + 1)), fx - 1.0, fy - 1.0)
  x1 = 1.0 - u
  return (1.0 - v) * (v0 * x1 + v1 * u) + v * (v2 * x1 + v3 * u)


@wp.func
def perlin_3d(x: float, y: float, z: float) -> float:
  """Unscaled 3D gradient noise (Cycles' perlin_3d)."""
  f0 = wp.floor(x)
  f1 = wp.floor(y)
  f2 = wp.floor(z)
  X = wp.int32(f0)
  Y = wp.int32(f1)
  Z = wp.int32(f2)
  fx = x - f0
  fy = y - f1
  fz = z - f2
  return _tri_mix(
    _grad3(hash_uint3(_u(X), _u(Y), _u(Z)), fx, fy, fz),
    _grad3(hash_uint3(_u(X + 1), _u(Y), _u(Z)), fx - 1.0, fy, fz),
    _grad3(hash_uint3(_u(X), _u(Y + 1), _u(Z)), fx, fy - 1.0, fz),
    _grad3(hash_uint3(_u(X + 1), _u(Y + 1), _u(Z)), fx - 1.0, fy - 1.0, fz),
    _grad3(hash_uint3(_u(X), _u(Y), _u(Z + 1)), fx, fy, fz - 1.0),
    _grad3(hash_uint3(_u(X + 1), _u(Y), _u(Z + 1)), fx - 1.0, fy, fz - 1.0),
    _grad3(hash_uint3(_u(X), _u(Y + 1), _u(Z + 1)), fx, fy - 1.0, fz - 1.0),
    _grad3(hash_uint3(_u(X + 1), _u(Y + 1), _u(Z + 1)), fx - 1.0, fy - 1.0, fz - 1.0),
    _fade(fx),
    _fade(fy),
    _fade(fz),
  )


@wp.func
def _perlin_4d_slice(
  X: int, Y: int, Z: int, W: int, fx: float, fy: float, fz: float, fw: float, u: float, v: float, t: float
) -> float:
  """The trilinear blend of one w-slice of 4D Perlin noise."""
  return _tri_mix(
    _grad4(hash_uint4(_u(X), _u(Y), _u(Z), _u(W)), fx, fy, fz, fw),
    _grad4(hash_uint4(_u(X + 1), _u(Y), _u(Z), _u(W)), fx - 1.0, fy, fz, fw),
    _grad4(hash_uint4(_u(X), _u(Y + 1), _u(Z), _u(W)), fx, fy - 1.0, fz, fw),
    _grad4(hash_uint4(_u(X + 1), _u(Y + 1), _u(Z), _u(W)), fx - 1.0, fy - 1.0, fz, fw),
    _grad4(hash_uint4(_u(X), _u(Y), _u(Z + 1), _u(W)), fx, fy, fz - 1.0, fw),
    _grad4(hash_uint4(_u(X + 1), _u(Y), _u(Z + 1), _u(W)), fx - 1.0, fy, fz - 1.0, fw),
    _grad4(hash_uint4(_u(X), _u(Y + 1), _u(Z + 1), _u(W)), fx, fy - 1.0, fz - 1.0, fw),
    _grad4(hash_uint4(_u(X + 1), _u(Y + 1), _u(Z + 1), _u(W)), fx - 1.0, fy - 1.0, fz - 1.0, fw),
    u,
    v,
    t,
  )


@wp.func
def perlin_4d(x: float, y: float, z: float, w: float) -> float:
  """Unscaled 4D gradient noise (Cycles' perlin_4d)."""
  f0 = wp.floor(x)
  f1 = wp.floor(y)
  f2 = wp.floor(z)
  f3 = wp.floor(w)
  X = wp.int32(f0)
  Y = wp.int32(f1)
  Z = wp.int32(f2)
  W = wp.int32(f3)
  fx = x - f0
  fy = y - f1
  fz = z - f2
  fw = w - f3
  u = _fade(fx)
  v = _fade(fy)
  t = _fade(fz)
  s = _fade(fw)
  a = _perlin_4d_slice(X, Y, Z, W, fx, fy, fz, fw, u, v, t)
  b = _perlin_4d_slice(X, Y, Z, W + 1, fx, fy, fz, fw - 1.0, u, v, t)
  return _lerp(a, b, s)


@wp.func
def _wrap_coord(x: float) -> float:
  """The coordinate repeated every 100000 (fmodf), with Cycles' precision correction."""
  return wp.mod(x, 100000.0) + wp.where(wp.abs(x) >= 1000000.0, 0.5, 0.0)


@wp.func
def snoise(p: wp.vec4, dims: int) -> float:
  """Signed Perlin noise of `dims` dimensions at packed point `p` (Cycles' snoise_Nd)."""
  if dims == 1:
    return 0.25 * perlin_1d(_wrap_coord(p[3]))
  if dims == 2:
    return 0.6616 * perlin_2d(_wrap_coord(p[0]), _wrap_coord(p[1]))
  if dims == 3:
    return 0.9820 * perlin_3d(_wrap_coord(p[0]), _wrap_coord(p[1]), _wrap_coord(p[2]))
  return 0.8344 * perlin_4d(_wrap_coord(p[0]), _wrap_coord(p[1]), _wrap_coord(p[2]), _wrap_coord(p[3]))


@wp.func
def noise_fbm(p: wp.vec4, dims: int, detail: float, roughness: float, lacunarity: float, normalize: bool) -> float:
  """Fractal Brownian motion, in [0, 1] when `normalize` (Cycles' noise_fbm)."""
  fscale = float(1.0)
  amp = float(1.0)
  maxamp = float(0.0)
  total = float(0.0)
  for _i in range(wp.int32(detail) + 1):
    t = snoise(fscale * p, dims)
    total += t * amp
    maxamp += amp
    amp *= roughness
    fscale *= lacunarity
  rmd = detail - wp.floor(detail)
  if rmd != 0.0:
    t = snoise(fscale * p, dims)
    sum2 = total + t * amp
    if normalize:
      return _lerp(0.5 * total / maxamp + 0.5, 0.5 * sum2 / (maxamp + amp) + 0.5, rmd)
    return _lerp(total, sum2, rmd)
  if normalize:
    return 0.5 * total / maxamp + 0.5
  return total


@wp.func
def noise_multi_fractal(p_in: wp.vec4, dims: int, detail: float, roughness: float, lacunarity: float) -> float:
  """Multifractal noise (Cycles' noise_multi_fractal)."""
  p = p_in
  value = float(1.0)
  pwr = float(1.0)
  for _i in range(wp.int32(detail) + 1):
    value *= pwr * snoise(p, dims) + 1.0
    pwr *= roughness
    p = p * lacunarity
  rmd = detail - wp.floor(detail)
  if rmd != 0.0:
    value *= rmd * pwr * snoise(p, dims) + 1.0
  return value


@wp.func
def noise_hetero_terrain(p_in: wp.vec4, dims: int, detail: float, roughness: float, lacunarity: float, offset: float) -> float:
  """Heterogeneous terrain noise (Cycles' noise_hetero_terrain)."""
  p = p_in
  pwr = roughness
  value = offset + snoise(p, dims)
  p = p * lacunarity
  for _i in range(1, wp.int32(detail) + 1):
    increment = (snoise(p, dims) + offset) * pwr * value
    value += increment
    pwr *= roughness
    p = p * lacunarity
  rmd = detail - wp.floor(detail)
  if rmd != 0.0:
    increment = (snoise(p, dims) + offset) * pwr * value
    value += rmd * increment
  return value


@wp.func
def noise_hybrid_multi_fractal(
  p_in: wp.vec4, dims: int, detail: float, roughness: float, lacunarity: float, offset: float, gain: float
) -> float:
  """Hybrid multifractal noise (Cycles' noise_hybrid_multi_fractal)."""
  p = p_in
  pwr = float(1.0)
  value = float(0.0)
  weight = float(1.0)
  i = int(0)
  while weight > 0.001 and i <= wp.int32(detail):
    weight = wp.min(weight, 1.0)
    signal = (snoise(p, dims) + offset) * pwr
    pwr *= roughness
    value += weight * signal
    weight *= gain * signal
    p = p * lacunarity
    i += 1
  rmd = detail - wp.floor(detail)
  if rmd != 0.0 and weight > 0.001:
    weight = wp.min(weight, 1.0)
    signal = (snoise(p, dims) + offset) * pwr
    value += rmd * weight * signal
  return value


@wp.func
def noise_ridged_multi_fractal(
  p_in: wp.vec4, dims: int, detail: float, roughness: float, lacunarity: float, offset: float, gain: float
) -> float:
  """Ridged multifractal noise (Cycles' noise_ridged_multi_fractal)."""
  p = p_in
  pwr = roughness
  signal = offset - wp.abs(snoise(p, dims))
  signal *= signal
  value = signal
  weight = float(1.0)
  for _i in range(1, wp.int32(detail) + 1):
    p = p * lacunarity
    weight = wp.clamp(signal * gain, 0.0, 1.0)
    signal = offset - wp.abs(snoise(p, dims))
    signal *= signal
    signal *= weight
    value += signal * pwr
    pwr *= roughness
  return value


@wp.func
def noise_select(
  p: wp.vec4,
  dims: int,
  detail: float,
  roughness: float,
  lacunarity: float,
  offset: float,
  gain: float,
  kind: int,
  normalize: bool,
) -> float:
  """Cycles' noise_select over the noise types (`ENUMS["noise.noise_type"]`)."""
  if kind == 0:
    return noise_multi_fractal(p, dims, detail, roughness, lacunarity)
  if kind == 1:
    return noise_fbm(p, dims, detail, roughness, lacunarity, normalize)
  if kind == 2:
    return noise_hybrid_multi_fractal(p, dims, detail, roughness, lacunarity, offset, gain)
  if kind == 3:
    return noise_ridged_multi_fractal(p, dims, detail, roughness, lacunarity, offset, gain)
  return noise_hetero_terrain(p, dims, detail, roughness, lacunarity, offset)


@wp.func
def _seed_offset(seed: float, dims: int) -> wp.vec4:
  """Cycles' random_floatN_offset(seed) on the packed point's axes of `dims` dimensions."""
  if dims == 1:
    return wp.vec4(0.0, 0.0, 0.0, 100.0 + hash_float(seed) * 100.0)
  ox = 100.0 + hash_float2(seed, 0.0) * 100.0
  oy = 100.0 + hash_float2(seed, 1.0) * 100.0
  if dims == 2:
    return wp.vec4(ox, oy, 0.0, 0.0)
  oz = 100.0 + hash_float2(seed, 2.0) * 100.0
  if dims == 3:
    return wp.vec4(ox, oy, oz, 0.0)
  return wp.vec4(ox, oy, oz, 100.0 + hash_float2(seed, 3.0) * 100.0)


@wp.func
def noise_texture(
  co: wp.vec4, dims: int, detail: float, roughness: float, lacunarity: float, offset: float, gain: float,
  distortion: float, kind: int, normalize: bool, color: bool,
) -> wp.vec4:  # fmt: skip
  """(value, then the color's G and B in yzw when `color`) of the Noise Texture at packed `co`."""
  p = co
  if distortion != 0.0:
    d = wp.vec4(0.0)
    if dims == 1:
      d[3] = snoise(p + _seed_offset(0.0, 1), 1) * distortion
    else:
      d[0] = snoise(p + _seed_offset(0.0, dims), dims) * distortion
      d[1] = snoise(p + _seed_offset(1.0, dims), dims) * distortion
      if dims >= 3:
        d[2] = snoise(p + _seed_offset(2.0, dims), dims) * distortion
      if dims == 4:
        d[3] = snoise(p + _seed_offset(3.0, dims), dims) * distortion
    p = p + d
  value = noise_select(p, dims, detail, roughness, lacunarity, offset, gain, kind, normalize)
  g = float(0.0)
  b = float(0.0)
  if color:
    # The color seeds follow the distortion's: 1D 1 / 2, 2D 2 / 3, 3D 3 / 4, 4D 4 / 5.
    s = wp.float32(wp.where(dims == 1, 1, dims))
    g = noise_select(p + _seed_offset(s, dims), dims, detail, roughness, lacunarity, offset, gain, kind, normalize)
    b = noise_select(p + _seed_offset(s + 1.0, dims), dims, detail, roughness, lacunarity, offset, gain, kind, normalize)
  return wp.vec4(value, g, b, 0.0)


# ------------------------------------------------------------------------------------------------
# Voronoi (Cycles' svm/voronoi.h) on a packed point of 1-4 dimensions.


@wp.func
def _vor_jitter(cell: wp.vec4, dims: int) -> wp.vec4:
  """The feature point's offset in [0, 1] of cell `cell` (integer coordinates)."""
  if dims == 1:
    return wp.vec4(0.0, 0.0, 0.0, hash_float(cell[3]))
  if dims == 2:
    h2 = hash_pcg2(wp.int32(cell[0]), wp.int32(cell[1]))
    return wp.vec4(h2[0], h2[1], 0.0, 0.0)
  if dims == 3:
    h3 = hash_pcg3(wp.int32(cell[0]), wp.int32(cell[1]), wp.int32(cell[2]))
    return wp.vec4(h3[0], h3[1], h3[2], 0.0)
  return hash_pcg4(wp.int32(cell[0]), wp.int32(cell[1]), wp.int32(cell[2]), wp.int32(cell[3]))


@wp.func
def _vor_color(cell: wp.vec4, dims: int) -> wp.vec3:
  """The cell's color."""
  if dims == 1:
    return wp.vec3(hash_float(cell[3]), hash_float2(cell[3], 1.0), hash_float2(cell[3], 2.0))
  if dims == 2:
    return hash_pcg3(wp.int32(cell[0]), wp.int32(cell[1]), 0)
  if dims == 3:
    return hash_pcg3(wp.int32(cell[0]), wp.int32(cell[1]), wp.int32(cell[2]))
  h = hash_pcg4(wp.int32(cell[0]), wp.int32(cell[1]), wp.int32(cell[2]), wp.int32(cell[3]))
  return wp.vec3(h[0], h[1], h[2])


@wp.func
def _vor_dist(a: wp.vec4, b: wp.vec4, dims: int, metric: int, exponent: float, bound: bool) -> float:
  """The metric distance (or its monotone bound: squared Euclidean, the Minkowski sum) over the
  first `dims` axes (1D: |b - a| whatever the metric)."""
  if dims == 1:
    return wp.abs(b[3] - a[3])
  d = a - b
  n = wp.where(dims == 4, 4, dims)
  if metric == 0:
    s = float(0.0)
    for i in range(n):
      s += d[i] * d[i]
    return wp.where(bound, s, wp.sqrt(s))
  if metric == 1:
    s = float(0.0)
    for i in range(n):
      s += wp.abs(d[i])
    return s
  if metric == 2:
    s = float(0.0)
    for i in range(n):
      s = wp.max(s, wp.abs(d[i]))
    return s
  s = float(0.0)
  for i in range(n):
    s += wp.pow(wp.abs(d[i]), exponent)
  return wp.where(bound, s, wp.pow(s, 1.0 / exponent))


@wp.func
def _vor_offset(k: int, dims: int, radius: int) -> wp.vec4:
  """The k-th cell offset of the (2 radius + 1)^dims neighbourhood (x fastest)."""
  side = 2 * radius + 1
  o = wp.vec4(0.0)
  if dims == 1:
    o[3] = wp.float32(k - radius)
    return o
  o[0] = wp.float32(k % side - radius)
  o[1] = wp.float32((k / side) % side - radius)
  if dims >= 3:
    o[2] = wp.float32((k / (side * side)) % side - radius)
  if dims == 4:
    o[3] = wp.float32((k / (side * side * side)) % side - radius)
  return o


@wp.func
def _vor_count(dims: int, radius: int) -> int:
  side = 2 * radius + 1
  n = side
  for _i in range(dims - 1):
    n *= side
  return n


@wp.func
def _vor_floor(coord: wp.vec4, dims: int) -> wp.vec4:
  out = wp.vec4(wp.floor(coord[0]), wp.floor(coord[1]), wp.floor(coord[2]), wp.floor(coord[3]))
  if dims == 1:
    out = wp.vec4(0.0, 0.0, 0.0, out[3])
  elif dims == 2:
    out = wp.vec4(out[0], out[1], 0.0, 0.0)
  elif dims == 3:
    out = wp.vec4(out[0], out[1], out[2], 0.0)
  return out


@wp.struct
class VoronoiOctave:
  """One Voronoi octave's distance, color and position (Cycles' VoronoiOutput)."""

  distance: float
  color: wp.vec3
  position: wp.vec4


@wp.func
def voronoi_f1_f2(coord: wp.vec4, dims: int, metric: int, exponent: float, randomness: float, second: bool) -> VoronoiOctave:
  """F1 (or F2 when `second`) of one octave."""
  cell = _vor_floor(coord, dims)
  local = coord - cell
  d1 = float(_FLT_MAX)
  d2 = float(_FLT_MAX)
  off1 = wp.vec4(0.0)
  off2 = wp.vec4(0.0)
  pos1 = wp.vec4(0.0)
  pos2 = wp.vec4(0.0)
  # 1D and F2 select by the true distance; F1 of 2-4D by its bound (the same order).
  bound = dims > 1 and not second
  for k in range(_vor_count(dims, 1)):
    off = _vor_offset(k, dims, 1)
    point = off + _vor_jitter(cell + off, dims) * randomness
    dist = _vor_dist(point, local, dims, metric, exponent, bound)
    if dist < d1:
      d2 = d1
      off2 = off1
      pos2 = pos1
      d1 = dist
      off1 = off
      pos1 = point
    elif dist < d2:
      d2 = dist
      off2 = off
      pos2 = point
  out = VoronoiOctave()
  if second:
    out.distance = d2
    out.color = _vor_color(cell + off2, dims)
    out.position = pos2 + cell
  else:
    out.distance = wp.where(dims == 1, d1, _vor_dist(pos1, local, dims, metric, exponent, False))
    out.color = _vor_color(cell + off1, dims)
    out.position = pos1 + cell
  return out


@wp.func
def _smoothstep(e0: float, e1: float, x: float) -> float:
  if x < e0:
    return 0.0
  if x >= e1:
    return 1.0
  t = (x - e0) / (e1 - e0)
  return (3.0 - 2.0 * t) * (t * t)


@wp.func
def voronoi_smooth_f1(
  coord: wp.vec4, dims: int, metric: int, exponent: float, randomness: float, smoothness: float
) -> VoronoiOctave:
  """Smooth F1 of one octave (Cycles' voronoi_smooth_f1)."""
  cell = _vor_floor(coord, dims)
  local = coord - cell
  sd = float(0.0)
  sc = wp.vec3(0.0)
  sp = wp.vec4(0.0)
  h = float(-1.0)
  for k in range(_vor_count(dims, 2)):
    off = _vor_offset(k, dims, 2)
    point = off + _vor_jitter(cell + off, dims) * randomness
    dist = _vor_dist(point, local, dims, metric, exponent, False)
    if h == -1.0:
      h = 1.0
    else:
      h = _smoothstep(0.0, 1.0, 0.5 + 0.5 * (sd - dist) / smoothness)
    corr = smoothness * h * (1.0 - h)
    sd = _lerp(sd, dist, h) - corr
    corr /= 1.0 + 3.0 * smoothness
    col = _vor_color(cell + off, dims)
    sc = (1.0 - h) * sc + h * col - wp.vec3(corr)
    sp = (1.0 - h) * sp + h * point - wp.vec4(corr)
  out = VoronoiOctave()
  out.distance = sd
  out.color = sc
  out.position = cell + sp
  if dims < 4:
    # Only the used axes carry the position (Cycles' voronoi_position per dimension).
    out.position = _vor_floor(out.position, dims) + (out.position - _vor_floor(out.position, dims))
    if dims == 1:
      out.position = wp.vec4(0.0, 0.0, 0.0, out.position[3])
    elif dims == 2:
      out.position = wp.vec4(out.position[0], out.position[1], 0.0, 0.0)
    else:
      out.position = wp.vec4(out.position[0], out.position[1], out.position[2], 0.0)
  return out


@wp.func
def voronoi_distance_to_edge(coord: wp.vec4, dims: int, randomness: float) -> float:
  """The distance to the nearest cell edge (Cycles' voronoi_distance_to_edge)."""
  cell = _vor_floor(coord, dims)
  local = coord - cell
  n = _vor_count(dims, 1)
  if dims == 1:
    # 1D: the distance to the midpoints with both neighbours (Cycles' 1D variant).
    mid = local[3]
    left = -1.0 + hash_float(cell[3] - 1.0) * randomness
    centre = hash_float(cell[3]) * randomness
    right = 1.0 + hash_float(cell[3] + 1.0) * randomness
    to_left = (centre + left) / 2.0
    to_right = (centre + right) / 2.0
    # The point's own cell is the one whose feature is nearest.
    d_left = wp.abs(left - mid)
    d_centre = wp.abs(centre - mid)
    d_right = wp.abs(right - mid)
    if d_left < d_centre and d_left < d_right:
      right = centre
      centre = left
      left = -2.0 + hash_float(cell[3] - 2.0) * randomness
    elif d_right < d_centre:
      left = centre
      centre = right
      right = 2.0 + hash_float(cell[3] + 2.0) * randomness
    to_left = (centre + left) / 2.0
    to_right = (centre + right) / 2.0
    return wp.min(wp.abs(mid - to_left), wp.abs(to_right - mid))
  closest = wp.vec4(0.0)
  min_d = float(_FLT_MAX)
  for k in range(n):
    off = _vor_offset(k, dims, 1)
    v = off + _vor_jitter(cell + off, dims) * randomness - local
    d = wp.dot(v, v)
    if d < min_d:
      min_d = d
      closest = v
  min_d = float(_FLT_MAX)
  for k in range(n):
    off = _vor_offset(k, dims, 1)
    v = off + _vor_jitter(cell + off, dims) * randomness - local
    perp = v - closest
    if wp.dot(perp, perp) > 0.0001:
      edge = wp.dot((closest + v) / 2.0, wp.normalize(perp))
      min_d = wp.min(min_d, edge)
  return min_d


@wp.func
def voronoi_n_sphere_radius(coord: wp.vec4, dims: int, randomness: float) -> float:
  """The radius of the nearest cell's inscribed sphere (Cycles' voronoi_n_sphere_radius)."""
  cell = _vor_floor(coord, dims)
  local = coord - cell
  n = _vor_count(dims, 1)
  closest = wp.vec4(0.0)
  closest_off = wp.vec4(0.0)
  min_d = float(_FLT_MAX)
  for k in range(n):
    off = _vor_offset(k, dims, 1)
    point = off + _vor_jitter(cell + off, dims) * randomness
    d = wp.length_sq(point - local)
    if d < min_d:
      min_d = d
      closest = point
      closest_off = off
  min_d = float(_FLT_MAX)
  nearest = wp.vec4(0.0)
  for k in range(n):
    off0 = _vor_offset(k, dims, 1)
    if wp.length_sq(off0) == 0.0:
      continue
    off = off0 + closest_off
    point = off + _vor_jitter(cell + off, dims) * randomness
    d = wp.length_sq(closest - point)
    if d < min_d:
      min_d = d
      nearest = point
  return wp.length(nearest - closest) / 2.0


@wp.func
def voronoi_texture(  # noqa: C901, PLR0913, PLR0915 (the node's inputs, Cycles' branches per feature)
  co: wp.vec4, dims: int, feature: int, metric: int, detail_in: float, roughness_in: float, lacunarity: float,
  smoothness_in: float, exponent: float, randomness_in: float, scale: float, normalize: bool, output: int,
) -> wp.vec4:  # fmt: skip
  """Output socket `output` (0 Distance, 1 Color, 2 Position, 3 W, 4 Radius) of the Voronoi
  Texture at packed `co` (already scaled)."""
  detail = wp.clamp(detail_in, 0.0, 15.0)
  roughness = wp.clamp(roughness_in, 0.0, 1.0)
  randomness = wp.clamp(randomness_in, 0.0, 1.0)
  smoothness = wp.clamp(smoothness_in / 2.0, 0.0, 0.5)
  zero_input = detail == 0.0 or roughness == 0.0
  half = 0.5 + 0.5 * randomness
  if feature == 3:  # DISTANCE_TO_EDGE
    if output != 0:
      return wp.vec4(0.0)
    amplitude = float(1.0)
    max_amp = half
    fscale = float(1.0)
    distance = float(8.0)
    for i in range(wp.int32(wp.ceil(detail)) + 1):
      od = voronoi_distance_to_edge(co * fscale, dims, randomness)
      if zero_input:
        distance = od
        break
      if wp.float32(i) <= detail:
        max_amp = _lerp(max_amp, half / fscale, amplitude)
        distance = _lerp(distance, wp.min(distance, od / fscale), amplitude)
        fscale *= lacunarity
        amplitude *= roughness
      else:
        rmd = detail - wp.floor(detail)
        if rmd != 0.0:
          lerp_amp = _lerp(max_amp, half / fscale, amplitude)
          max_amp = _lerp(max_amp, lerp_amp, rmd)
          lerp_d = _lerp(distance, wp.min(distance, od / fscale), amplitude)
          distance = _lerp(distance, wp.min(distance, lerp_d), rmd)
    if normalize:
      distance /= max_amp
    return wp.vec4(distance, 0.0, 0.0, 0.0)
  if feature == 4:  # N_SPHERE_RADIUS
    if output != 4:
      return wp.vec4(0.0)
    return wp.vec4(voronoi_n_sphere_radius(co, dims, randomness), 0.0, 0.0, 0.0)
  # F1, F2, SMOOTH_F1 with the fractal sum.
  second = feature == 1
  max_distance = float(0.0)
  if dims == 1:
    max_distance = half
  else:
    max_distance = _vor_dist(wp.vec4(0.0), wp.vec4(half), dims, metric, exponent, False)
  if second:
    max_distance *= 2.0
  amplitude = float(1.0)
  max_amp = float(0.0)
  fscale = float(1.0)
  dist = float(0.0)
  col = wp.vec3(0.0)
  pos = wp.vec4(0.0)
  for i in range(wp.int32(wp.ceil(detail)) + 1):
    o = VoronoiOctave()
    if feature == 2 and smoothness != 0.0:
      o = voronoi_smooth_f1(co * fscale, dims, metric, exponent, randomness, smoothness)
    else:
      o = voronoi_f1_f2(co * fscale, dims, metric, exponent, randomness, second)
    if zero_input:
      max_amp = 1.0
      dist = o.distance
      col = o.color
      pos = o.position
      break
    if wp.float32(i) <= detail:
      max_amp += amplitude
      dist += o.distance * amplitude
      col += o.color * amplitude
      pos = (1.0 - amplitude) * pos + amplitude * (o.position / fscale)
      fscale *= lacunarity
      amplitude *= roughness
    else:
      rmd = detail - wp.floor(detail)
      if rmd != 0.0:
        max_amp = _lerp(max_amp, max_amp + amplitude, rmd)
        dist = _lerp(dist, dist + o.distance * amplitude, rmd)
        col = (1.0 - rmd) * col + rmd * (col + o.color * amplitude)
        inner = (1.0 - amplitude) * pos + amplitude * (o.position / fscale)
        pos = (1.0 - rmd) * pos + rmd * inner
  if normalize:
    dist /= max_amp * max_distance
    col /= max_amp
  if scale != 0.0:
    pos = pos / scale
  else:
    pos = wp.vec4(0.0)
  if output == 0:
    return wp.vec4(dist, 0.0, 0.0, 0.0)
  if output == 1:
    return wp.vec4(col[0], col[1], col[2], 1.0)
  if output == 2:
    return wp.vec4(pos[0], pos[1], pos[2], 0.0)
  if output == 3:
    return wp.vec4(pos[3], 0.0, 0.0, 0.0)
  return wp.vec4(0.0)


# ------------------------------------------------------------------------------------------------
# Closed-form ops.


@wp.func
def _safe_div(a: float, b: float) -> float:
  return wp.where(b != 0.0, a / b, 0.0)


@wp.func
def _fract(x: float) -> float:
  return x - wp.floor(x)


@wp.func
def _safe_pow(a: float, b: float) -> float:
  if a < 0.0 and b != wp.float32(wp.int32(b)):
    return 0.0
  if b == 0.0:
    return 1.0
  if a == 0.0:
    return 0.0
  if a < 0.0:
    p = wp.pow(-a, b)
    return wp.where(wp.mod(-b, 2.0) == 0.0, p, -p)
  return wp.pow(a, b)


@wp.func
def _smoothmin(a: float, b: float, k: float) -> float:
  if k != 0.0:
    h = wp.max(k - wp.abs(a - b), 0.0) / k
    return wp.min(a, b) - h * h * h * k * (1.0 / 6.0)
  return wp.min(a, b)


@wp.func
def _wrapf(v: float, vmax: float, vmin: float) -> float:
  r = vmax - vmin
  return wp.where(r != 0.0, v - r * wp.floor((v - vmin) / r), vmin)


@wp.func
def math_op(op: int, a: float, b: float, c: float) -> float:  # noqa: C901 (one branch per operation)
  """Blender's Math node (`ENUMS["math.operation"]` DNA values), Cycles' svm_math."""
  if op == 0:
    return a + b
  if op == 1:
    return a - b
  if op == 2:
    return a * b
  if op == 3:
    return _safe_div(a, b)
  if op == 4:
    return wp.sin(a)
  if op == 5:
    return wp.cos(a)
  if op == 6:
    return wp.tan(a)
  if op == 7:
    return wp.asin(wp.clamp(a, -1.0, 1.0))
  if op == 8:
    return wp.acos(wp.clamp(a, -1.0, 1.0))
  if op == 9:
    return wp.atan(a)
  if op == 10:
    return _safe_pow(a, b)
  if op == 11:
    if a <= 0.0 or b <= 0.0:
      return 0.0
    return _safe_div(wp.log(a), wp.log(b))
  if op == 12:
    return wp.min(a, b)
  if op == 13:
    return wp.max(a, b)
  if op == 14:
    return wp.floor(a + 0.5)
  if op == 15:
    return wp.where(a < b, 1.0, 0.0)
  if op == 16:
    return wp.where(a > b, 1.0, 0.0)
  if op == 17:
    return wp.where(b != 0.0, wp.mod(a, b), 0.0)
  if op == 18:
    return wp.abs(a)
  if op == 19:
    if a == 0.0 and b == 0.0:
      return 0.0
    return wp.atan2(a, b)
  if op == 20:
    return wp.floor(a)
  if op == 21:
    return wp.ceil(a)
  if op == 22:
    return a - wp.floor(a)
  if op == 23:
    return wp.sqrt(wp.max(a, 0.0))
  if op == 24:
    return wp.where(a > 0.0, 1.0 / wp.sqrt(wp.max(a, 1.0e-38)), 0.0)
  if op == 25:
    if a == 0.0:
      return 0.0
    return wp.where(a < 0.0, -1.0, 1.0)
  if op == 26:
    return wp.exp(a)
  if op == 27:
    return a * wp.static(3.14159265358979 / 180.0)
  if op == 28:
    return a * wp.static(180.0 / 3.14159265358979)
  if op == 29:
    return wp.sinh(a)
  if op == 30:
    return wp.cosh(a)
  if op == 31:
    return wp.tanh(a)
  if op == 32:
    return wp.where(a >= 0.0, wp.floor(a), wp.ceil(a))
  if op == 33:
    return wp.floor(_safe_div(a, b)) * b
  if op == 34:
    return _wrapf(a, b, c)
  if op == 35:
    return wp.where(a == b or wp.abs(a - b) <= wp.max(c, 1.1920929e-07), 1.0, 0.0)
  if op == 36:
    return a * b + c
  if op == 37:
    if b == 0.0:
      return 0.0
    return wp.abs(_fract((a - b) / (b * 2.0)) * b * 2.0 - b)
  if op == 38:
    return _smoothmin(a, b, c)
  if op == 39:
    return -_smoothmin(-a, -b, c)
  if op == 40:
    return wp.where(b != 0.0, a - wp.floor(a / b) * b, 0.0)
  return 0.0


@wp.func
def _safe_div3(a: wp.vec3, b: wp.vec3) -> wp.vec3:
  return wp.vec3(_safe_div(a[0], b[0]), _safe_div(a[1], b[1]), _safe_div(a[2], b[2]))


@wp.func
def _safe_normalize(a: wp.vec3) -> wp.vec3:
  t = wp.length(a)
  return wp.where(t != 0.0, a / wp.max(t, 1.0e-38), a)


@wp.func
def _floor3(a: wp.vec3) -> wp.vec3:
  return wp.vec3(wp.floor(a[0]), wp.floor(a[1]), wp.floor(a[2]))


@wp.func
def vector_math_op(op: int, a: wp.vec3, b: wp.vec3, c: wp.vec3, s: float) -> wp.vec4:  # noqa: C901, PLR0915 (one branch per operation)
  """Blender's Vector Math node: (vector xyz, value w), Cycles' svm_vector_math."""
  v = wp.vec3(0.0)
  f = float(0.0)
  if op == 0:
    v = a + b
  elif op == 1:
    v = a - b
  elif op == 2:
    v = wp.cw_mul(a, b)
  elif op == 3:
    v = _safe_div3(a, b)
  elif op == 4:
    v = wp.cross(a, b)
  elif op == 5:
    lb = wp.dot(b, b)
    v = wp.where(lb != 0.0, (wp.dot(a, b) / wp.max(lb, 1.0e-38)) * b, wp.vec3(0.0))
  elif op == 6:
    n = _safe_normalize(b)
    v = a - 2.0 * wp.dot(n, a) * n
  elif op == 7:
    f = wp.dot(a, b)
  elif op == 8:
    f = wp.length(a - b)
  elif op == 9:
    f = wp.length(a)
  elif op == 10:
    v = a * s
  elif op == 11:
    v = _safe_normalize(a)
  elif op == 12:
    v = wp.cw_mul(_floor3(_safe_div3(a, b)), b)
  elif op == 13:
    v = _floor3(a)
  elif op == 14:
    v = wp.vec3(wp.ceil(a[0]), wp.ceil(a[1]), wp.ceil(a[2]))
  elif op == 15:
    v = wp.vec3(
      wp.where(b[0] != 0.0, wp.mod(a[0], b[0]), 0.0),
      wp.where(b[1] != 0.0, wp.mod(a[1], b[1]), 0.0),
      wp.where(b[2] != 0.0, wp.mod(a[2], b[2]), 0.0),
    )
  elif op == 16:
    v = a - _floor3(a)
  elif op == 17:
    v = wp.vec3(wp.abs(a[0]), wp.abs(a[1]), wp.abs(a[2]))
  elif op == 18:
    v = wp.vec3(wp.min(a[0], b[0]), wp.min(a[1], b[1]), wp.min(a[2], b[2]))
  elif op == 19:
    v = wp.vec3(wp.max(a[0], b[0]), wp.max(a[1], b[1]), wp.max(a[2], b[2]))
  elif op == 20:
    v = wp.vec3(_wrapf(a[0], b[0], c[0]), _wrapf(a[1], b[1], c[1]), _wrapf(a[2], b[2], c[2]))
  elif op == 21:
    v = wp.vec3(wp.sin(a[0]), wp.sin(a[1]), wp.sin(a[2]))
  elif op == 22:
    v = wp.vec3(wp.cos(a[0]), wp.cos(a[1]), wp.cos(a[2]))
  elif op == 23:
    v = wp.vec3(wp.tan(a[0]), wp.tan(a[1]), wp.tan(a[2]))
  elif op == 24:
    n = _safe_normalize(b)
    k = 1.0 - s * s * (1.0 - wp.dot(n, a) * wp.dot(n, a))
    v = wp.where(k < 0.0, wp.vec3(0.0), s * a - (s * wp.dot(n, a) + wp.sqrt(wp.max(k, 0.0))) * n)
  elif op == 25:
    v = wp.where(wp.dot(c, b) < 0.0, a, -a)
  elif op == 26:
    v = wp.cw_mul(a, b) + c
  elif op == 27:
    v = wp.vec3(_safe_pow(a[0], b[0]), _safe_pow(a[1], b[1]), _safe_pow(a[2], b[2]))
  elif op == 28:
    v = wp.vec3(math_op(25, a[0], 0.0, 0.0), math_op(25, a[1], 0.0, 0.0), math_op(25, a[2], 0.0, 0.0))
  elif op == 29:
    v = _floor3(a + wp.vec3(0.5))
  return wp.vec4(v[0], v[1], v[2], f)


@wp.func
def euler_rows(r: wp.vec3) -> wp.mat33:
  """Cycles' euler_to_transform (XYZ Euler, radians) as a matrix of rows."""
  cx = wp.cos(r[0])
  cy = wp.cos(r[1])
  cz = wp.cos(r[2])
  sx = wp.sin(r[0])
  sy = wp.sin(r[1])
  sz = wp.sin(r[2])
  return wp.mat33(
    cy * cz, sy * sx * cz - cx * sz, sy * cx * cz + sx * sz,
    cy * sz, sy * sx * sz + cx * cz, sy * cx * sz - sx * cz,
    -sy, cy * sx, cy * cx,
  )  # fmt: skip


@wp.func
def mapping_op(kind: int, v: wp.vec3, loc: wp.vec3, rot: wp.vec3, scale: wp.vec3) -> wp.vec3:
  """Blender's Mapping node (`ENUMS["mapping.vector_type"]`)."""
  m = euler_rows(rot)
  if kind == 0:
    return m @ wp.cw_mul(v, scale) + loc
  if kind == 1:
    return _safe_div3(wp.transpose(m) @ (v - loc), scale)
  if kind == 2:
    return m @ wp.cw_mul(v, scale)
  return _safe_normalize(m @ _safe_div3(v, scale))


@wp.func
def rgb_to_hsv(rgb: wp.vec3) -> wp.vec3:
  """RGB to HSV (Cycles' rgb_to_hsv)."""
  cmax = wp.max(rgb[0], wp.max(rgb[1], rgb[2]))
  cmin = wp.min(rgb[0], wp.min(rgb[1], rgb[2]))
  cdelta = cmax - cmin
  v = cmax
  s = float(0.0)
  h = float(0.0)
  if cmax != 0.0:
    s = cdelta / cmax
  if s != 0.0:
    c = (wp.vec3(cmax) - rgb) / cdelta
    if rgb[0] == cmax:
      h = c[2] - c[1]
    elif rgb[1] == cmax:
      h = 2.0 + c[0] - c[2]
    else:
      h = 4.0 + c[1] - c[0]
    h /= 6.0
    if h < 0.0:
      h += 1.0
  return wp.vec3(h, s, v)


@wp.func
def hsv_to_rgb(hsv: wp.vec3) -> wp.vec3:
  """HSV to RGB (Cycles' hsv_to_rgb)."""
  h = hsv[0]
  s = hsv[1]
  v = hsv[2]
  if s == 0.0:
    return wp.vec3(v, v, v)
  if h == 1.0:
    h = 0.0
  h *= 6.0
  i = wp.floor(h)
  f = h - i
  p = v * (1.0 - s)
  q = v * (1.0 - s * f)
  t = v * (1.0 - s * (1.0 - f))
  if i == 0.0:
    return wp.vec3(v, t, p)
  if i == 1.0:
    return wp.vec3(q, v, p)
  if i == 2.0:
    return wp.vec3(p, v, t)
  if i == 3.0:
    return wp.vec3(p, q, v)
  if i == 4.0:
    return wp.vec3(t, p, v)
  return wp.vec3(v, p, q)


@wp.func
def rgb_to_hsl(rgb: wp.vec3) -> wp.vec3:
  """RGB to HSL (Cycles' rgb_to_hsl)."""
  cmax = wp.max(rgb[0], wp.max(rgb[1], rgb[2]))
  cmin = wp.min(rgb[0], wp.min(rgb[1], rgb[2]))
  l = wp.min(1.0, (cmax + cmin) / 2.0)
  h = float(0.0)
  s = float(0.0)
  if cmax != cmin:
    cdelta = cmax - cmin
    s = wp.where(l > 0.5, cdelta / (2.0 - cmax - cmin), cdelta / (cmax + cmin))
    if cmax == rgb[0]:
      h = (rgb[1] - rgb[2]) / cdelta + wp.where(rgb[1] < rgb[2], 6.0, 0.0)
    elif cmax == rgb[1]:
      h = (rgb[2] - rgb[0]) / cdelta + 2.0
    else:
      h = (rgb[0] - rgb[1]) / cdelta + 4.0
  return wp.vec3(h / 6.0, s, l)


@wp.func
def hsl_to_rgb(hsl: wp.vec3) -> wp.vec3:
  """HSL to RGB (Cycles' hsl_to_rgb)."""
  h = hsl[0]
  s = hsl[1]
  l = hsl[2]
  nr = wp.clamp(wp.abs(h * 6.0 - 3.0) - 1.0, 0.0, 1.0)
  ng = wp.clamp(2.0 - wp.abs(h * 6.0 - 2.0), 0.0, 1.0)
  nb = wp.clamp(2.0 - wp.abs(h * 6.0 - 4.0), 0.0, 1.0)
  chroma = (1.0 - wp.abs(2.0 * l - 1.0)) * s
  return wp.vec3((nr - 0.5) * chroma + l, (ng - 0.5) * chroma + l, (nb - 0.5) * chroma + l)


@wp.func
def _lerp3(a: wp.vec3, b: wp.vec3, t: float) -> wp.vec3:
  return (1.0 - t) * a + t * b


@wp.func
def _dodge(c1: float, c2: float, t: float) -> float:
  if c1 == 0.0:
    return c1
  tmp = 1.0 - t * c2
  if tmp <= 0.0:
    return 1.0
  return wp.min(c1 / tmp, 1.0)


@wp.func
def _burn(c1: float, c2: float, tm: float, t: float) -> float:
  tmp = tm + t * c2
  if tmp <= 0.0:
    return 0.0
  return wp.clamp(1.0 - (1.0 - c1) / tmp, 0.0, 1.0)


@wp.func
def _overlay(c1: float, c2: float, tm: float, t: float) -> float:
  if c1 < 0.5:
    return c1 * (tm + 2.0 * t * c2)
  return 1.0 - (tm + 2.0 * t * (1.0 - c2)) * (1.0 - c1)


@wp.func
def mix_blend(blend: int, t: float, a: wp.vec3, b: wp.vec3) -> wp.vec3:  # noqa: C901 (one branch per blend type)
  """Cycles' svm_mix of blend type `blend` (`ENUMS["mix.blend_type"]`)."""
  tm = 1.0 - t
  if blend == 0:
    return _lerp3(a, b, t)
  if blend == 1:
    return _lerp3(a, a + b, t)
  if blend == 2:
    return _lerp3(a, wp.cw_mul(a, b), t)
  if blend == 3:
    return _lerp3(a, a - b, t)
  if blend == 4:
    return wp.vec3(1.0) - wp.cw_mul(wp.vec3(tm) + t * (wp.vec3(1.0) - b), wp.vec3(1.0) - a)
  if blend == 5:
    return wp.vec3(
      wp.where(b[0] != 0.0, tm * a[0] + t * a[0] / b[0], a[0]),
      wp.where(b[1] != 0.0, tm * a[1] + t * a[1] / b[1], a[1]),
      wp.where(b[2] != 0.0, tm * a[2] + t * a[2] / b[2], a[2]),
    )
  if blend == 6:
    return _lerp3(a, wp.vec3(wp.abs(a[0] - b[0]), wp.abs(a[1] - b[1]), wp.abs(a[2] - b[2])), t)
  if blend == 7:
    return _lerp3(a, wp.vec3(wp.min(a[0], b[0]), wp.min(a[1], b[1]), wp.min(a[2], b[2])), t)
  if blend == 8:
    return _lerp3(a, wp.vec3(wp.max(a[0], b[0]), wp.max(a[1], b[1]), wp.max(a[2], b[2])), t)
  if blend == 9:
    return wp.vec3(_overlay(a[0], b[0], tm, t), _overlay(a[1], b[1], tm, t), _overlay(a[2], b[2], tm, t))
  if blend == 10:
    return wp.vec3(_dodge(a[0], b[0], t), _dodge(a[1], b[1], t), _dodge(a[2], b[2], t))
  if blend == 11:
    return wp.vec3(_burn(a[0], b[0], tm, t), _burn(a[1], b[1], tm, t), _burn(a[2], b[2], tm, t))
  if blend == 12:
    hsv2 = rgb_to_hsv(b)
    if hsv2[1] != 0.0:
      hsv = rgb_to_hsv(a)
      return _lerp3(a, hsv_to_rgb(wp.vec3(hsv2[0], hsv[1], hsv[2])), t)
    return a
  if blend == 13:
    hsv = rgb_to_hsv(a)
    if hsv[1] != 0.0:
      hsv2 = rgb_to_hsv(b)
      return hsv_to_rgb(wp.vec3(hsv[0], tm * hsv[1] + t * hsv2[1], hsv[2]))
    return a
  if blend == 14:
    hsv = rgb_to_hsv(a)
    hsv2 = rgb_to_hsv(b)
    return hsv_to_rgb(wp.vec3(hsv[0], hsv[1], tm * hsv[2] + t * hsv2[2]))
  if blend == 15:
    hsv2 = rgb_to_hsv(b)
    if hsv2[1] != 0.0:
      hsv = rgb_to_hsv(a)
      return _lerp3(a, hsv_to_rgb(wp.vec3(hsv2[0], hsv2[1], hsv[2])), t)
    return a
  if blend == 16:
    one = wp.vec3(1.0)
    scr = one - wp.cw_mul(one - b, one - a)
    return tm * a + t * (wp.cw_mul(wp.cw_mul(one - a, b), a) + wp.cw_mul(a, scr))
  if blend == 17:
    return a + t * (2.0 * b - wp.vec3(1.0))
  e = _lerp3(a, a + b - 2.0 * wp.cw_mul(a, b), t)
  return wp.vec3(wp.max(e[0], 0.0), wp.max(e[1], 0.0), wp.max(e[2], 0.0))


@wp.func
def _sat3(c: wp.vec3) -> wp.vec3:
  return wp.vec3(wp.clamp(c[0], 0.0, 1.0), wp.clamp(c[1], 0.0, 1.0), wp.clamp(c[2], 0.0, 1.0))


@wp.func
def _hue_interp(kind: int, mfac: float, fac: float, h1_in: float, h2_in: float) -> float:
  """Blender's colorband_hue_interp."""
  h1 = wp.where(h1_in < 1.0, h1_in, h1_in - 1.0)
  h2 = wp.where(h2_in < 1.0, h2_in, h2_in - 1.0)
  mode = int(0)
  if kind == 0:  # NEAR
    if h1 < h2 and h2 - h1 > 0.5:
      mode = 1
    elif h1 > h2 and h2 - h1 < -0.5:
      mode = 2
  elif kind == 1:  # FAR
    if h1 == h2:
      mode = 1
    elif h1 < h2 and h2 - h1 < 0.5:
      mode = 1
    elif h1 > h2 and h2 - h1 > -0.5:
      mode = 2
  elif kind == 3:  # CCW
    if h1 > h2:
      mode = 2
  elif h1 < h2:  # CW
    mode = 1
  if mode == 0:
    return mfac * h1 + fac * h2
  if mode == 1:
    h = mfac * (h1 + 1.0) + fac * h2
    return wp.where(h < 1.0, h, h - 1.0)
  h = mfac * h1 + fac * (h2 + 1.0)
  return wp.where(h < 1.0, h, h - 1.0)


@wp.func
def ramp_op(  # noqa: PLR0915 (Blender's interpolation modes)
  params: wp.array1d[wp.vec4], p0: int, nrows: int, ipo_in: int, color_mode: int, hue: int, x: float
) -> wp.vec4:
  """Blender's BKE_colorband_evaluate of the stops at params[p0 : p0 + nrows] (position rows x,
  color rows RGBA, alternating) at `x`."""
  tot = nrows / 2
  ipo = wp.where(color_mode == 0, ipo_in, 0)
  first = params[p0 + 1]
  if tot == 1:
    return first
  if x <= params[p0][0] and (ipo == 0 or ipo == 1 or ipo == 4):
    return first
  a = int(0)
  while a < tot:
    if params[p0 + 2 * a][0] > x:
      break
    a += 1
  # cbd1: the stop after x (a virtual one at 1 past the last), cbd2 the one before (0 before the
  # first).
  pos1 = float(0.0)
  col1 = wp.vec4(0.0)
  pos2 = float(0.0)
  col2 = wp.vec4(0.0)
  if a == tot:
    col2 = params[p0 + 2 * (a - 1) + 1]
    pos2 = params[p0 + 2 * (a - 1)][0]
    col1 = col2
    pos1 = 1.0
  elif a == 0:
    col1 = params[p0 + 1]
    pos1 = params[p0][0]
    col2 = col1
    pos2 = 0.0
  else:
    col1 = params[p0 + 2 * a + 1]
    pos1 = params[p0 + 2 * a][0]
    col2 = params[p0 + 2 * (a - 1) + 1]
    pos2 = params[p0 + 2 * (a - 1)][0]
  if a == tot and (ipo == 0 or ipo == 1 or ipo == 4):
    return col2
  if ipo == 4:
    return col2
  fac = float(0.0)
  if pos2 != pos1:
    fac = (x - pos1) / (pos2 - pos1)
  else:
    fac = wp.where(a != tot, 0.0, 1.0)
  if ipo == 2 or ipo == 3:
    col0 = wp.where(a >= tot - 1, col1, params[p0 + 2 * (a + 1) + 1])
    col3 = wp.where(a < 2, col2, params[p0 + 2 * (a - 2) + 1])
    t = wp.clamp(fac, 0.0, 1.0)
    t2 = t * t
    t3 = t2 * t
    w0 = float(0.0)
    w1 = float(0.0)
    w2 = float(0.0)
    w3 = float(0.0)
    if ipo == 3:
      fc = 0.71
      w0 = -fc * t3 + 2.0 * fc * t2 - fc * t
      w1 = (2.0 - fc) * t3 + (fc - 3.0) * t2 + 1.0
      w2 = (fc - 2.0) * t3 + (3.0 - 2.0 * fc) * t2 + fc * t
      w3 = fc * t3 - fc * t2
    else:
      w0 = -0.16666666 * t3 + 0.5 * t2 - 0.5 * t + 0.16666666
      w1 = 0.5 * t3 - t2 + 0.66666666
      w2 = -0.5 * t3 + 0.5 * t2 + 0.5 * t + 0.16666666
      w3 = 0.16666666 * t3
    out = w3 * col3 + w2 * col2 + w1 * col1 + w0 * col0
    return wp.vec4(
      wp.clamp(out[0], 0.0, 1.0), wp.clamp(out[1], 0.0, 1.0), wp.clamp(out[2], 0.0, 1.0), wp.clamp(out[3], 0.0, 1.0)
    )
  if ipo == 1:
    f2 = fac * fac
    fac = 3.0 * f2 - 2.0 * f2 * fac
  mfac = 1.0 - fac
  if color_mode == 1 or color_mode == 2:
    c1 = wp.vec3(col1[0], col1[1], col1[2])
    c2 = wp.vec3(col2[0], col2[1], col2[2])
    h1 = wp.vec3(0.0)
    h2 = wp.vec3(0.0)
    if color_mode == 1:
      h1 = rgb_to_hsv(c1)
      h2 = rgb_to_hsv(c2)
    else:
      h1 = rgb_to_hsl(c1)
      h2 = rgb_to_hsl(c2)
    hh = wp.vec3(_hue_interp(hue, mfac, fac, h1[0], h2[0]), mfac * h1[1] + fac * h2[1], mfac * h1[2] + fac * h2[2])
    rgb = wp.where(color_mode == 1, hsv_to_rgb(hh), hsl_to_rgb(hh))
    return wp.vec4(rgb[0], rgb[1], rgb[2], mfac * col1[3] + fac * col2[3])
  return mfac * col1 + fac * col2


@wp.func
def wave_op(
  kind: int,
  bands: int,
  rings: int,
  profile: int,
  p_in: wp.vec3,
  distortion: float,
  detail: float,
  dscale: float,
  drough: float,
  phase: float,
) -> float:
  """Cycles' svm_wave."""
  p = (p_in + wp.vec3(0.000001)) * 0.999999
  n = float(0.0)
  if kind == 0:
    if bands == 0:
      n = p[0] * 20.0
    elif bands == 1:
      n = p[1] * 20.0
    elif bands == 2:
      n = p[2] * 20.0
    else:
      n = (p[0] + p[1] + p[2]) * 10.0
  else:
    rp = p
    if rings == 0:
      rp = wp.vec3(0.0, p[1], p[2])
    elif rings == 1:
      rp = wp.vec3(p[0], 0.0, p[2])
    elif rings == 2:
      rp = wp.vec3(p[0], p[1], 0.0)
    n = wp.length(rp) * 20.0
  n += phase
  if distortion != 0.0:
    q = p * dscale
    n += distortion * (noise_fbm(wp.vec4(q[0], q[1], q[2], 0.0), 3, detail, drough, 2.0, True) * 2.0 - 1.0)
  if profile == 0:
    return 0.5 + 0.5 * wp.sin(n - wp.static(3.14159265358979 / 2.0))
  if profile == 1:
    n /= wp.static(2.0 * 3.14159265358979)
    return n - wp.floor(n)
  n /= wp.static(2.0 * 3.14159265358979)
  return wp.abs(n - wp.floor(n + 0.5)) * 2.0


@wp.func
def checker_op(p_in: wp.vec3) -> float:
  """1 on the unit checker's cells of even parity at `p_in`, else 0 (Cycles' svm_checker)."""
  p = (p_in + wp.vec3(0.000001)) * 0.999999
  xi = wp.abs(wp.int32(wp.floor(p[0])))
  yi = wp.abs(wp.int32(wp.floor(p[1])))
  zi = wp.abs(wp.int32(wp.floor(p[2])))
  return wp.where(((xi % 2) == (yi % 2)) == ((zi % 2) != 0), 1.0, 0.0)


@wp.func
def gradient_op(kind: int, p: wp.vec3) -> float:
  """The gradient of type `kind` (`ENUMS["gradient.gradient_type"]`) at `p` (svm_gradient)."""
  x = p[0]
  y = p[1]
  z = p[2]
  f = float(0.0)
  if kind == 0:
    f = x
  elif kind == 1:
    r = wp.max(x, 0.0)
    f = r * r
  elif kind == 2:
    r = wp.min(wp.max(x, 0.0), 1.0)
    t = r * r
    f = 3.0 * t - 2.0 * t * r
  elif kind == 3:
    f = (x + y) * 0.5
  elif kind == 4:
    f = wp.atan2(y, x) / wp.static(2.0 * 3.14159265358979) + 0.5
  else:
    r = wp.max(0.999999 - wp.sqrt(x * x + y * y + z * z), 0.0)
    f = wp.where(kind == 5, r * r, wp.where(kind == 6, r, 0.0))
  return wp.clamp(f, 0.0, 1.0)


@wp.func
def fresnel_dielectric_cos(cosi: float, eta: float) -> float:
  """Unpolarized dielectric Fresnel reflectance at incidence cosine `cosi`."""
  c = wp.abs(cosi)
  g = eta * eta - 1.0 + c * c
  if g > 0.0:
    g = wp.sqrt(g)
    a = (g - c) / (g + c)
    b = (c * (g + c) - 1.0) / (c * (g - c) + 1.0)
    return 0.5 * a * a * (1.0 + b * b)
  return 1.0


@wp.func
def layer_weight_op(output: int, blend_in: float, n: wp.vec3, ctx: ShadingPoint) -> float:
  """Layer Weight: output 0 Fresnel, 1 Facing."""
  blend = blend_in
  backfacing = wp.dot(ctx.ng, ctx.incoming) < 0.0
  if output == 0:
    eta = wp.max(1.0 - blend, 1.0e-5)
    eta = wp.where(backfacing, eta, 1.0 / eta)
    return fresnel_dielectric_cos(wp.dot(ctx.incoming, n), eta)
  f = wp.abs(wp.dot(ctx.incoming, n))
  if blend != 0.5:
    blend = wp.clamp(blend, 0.0, 1.0 - 1.0e-5)
    blend = wp.where(blend < 0.5, 2.0 * blend, 0.5 / (1.0 - blend))
    f = wp.pow(f, blend)
  return 1.0 - f


@wp.func
def fresnel_op(ior: float, n: wp.vec3, ctx: ShadingPoint) -> float:
  """Fresnel node: the reflectance of index `ior` about normal `n`, inverted when the ray exits."""
  eta = wp.max(ior, 1.0e-5)
  eta = wp.where(wp.dot(ctx.ng, ctx.incoming) < 0.0, 1.0 / eta, eta)
  return fresnel_dielectric_cos(wp.dot(ctx.incoming, n), eta)


# ------------------------------------------------------------------------------------------------
# The Normal Map node.


@wp.func
def _safe_unit(v: wp.vec3) -> wp.vec3:
  """`v` normalized, zero for a zero or non-finite vector."""
  n = wp.length(v)
  if not (n > 0.0) or not wp.isfinite(n):
    return wp.vec3(0.0)
  return v * (1.0 / n)


@wp.func
def object_linear(tables: GraphTables, worldid: int, iid: int, pose_linear: wp.mat33) -> wp.mat33:
  """L, the linear part of instance `iid`'s map from its source object to the world: its pose's
  (`pose_linear`) times the linear map of its mesh copy (`GraphTables.instance_stretch`) times its
  source-to-mesh matrix of world `worldid` (`GraphTables.object_to_baked`; the identity where
  either is absent)."""
  out = pose_linear
  if iid < tables.instance_stretch.shape[0]:
    out = out @ tables.instance_stretch[iid]
  if iid < tables.compact_slot.shape[0]:
    slot = tables.compact_slot[iid]
    if slot >= 0:
      out = out @ batched(tables.object_to_baked, worldid, slot)
  return out


@wp.func
def object_origin(tables: GraphTables, worldid: int, iid: int, pose_pos: wp.vec3, pose_linear: wp.mat33) -> wp.vec3:
  """t, instance `iid`'s source object origin in the world: its pose's position (`pose_pos`) plus
  its pose's linear part (`pose_linear`) times the linear map of its mesh copy
  (`GraphTables.instance_stretch`) times the offset b its mesh was baked with in world `worldid`
  (`GraphTables.object_to_baked_offset`; zero where absent). With `object_linear`'s L, world P = L
  object + t."""
  out = pose_pos
  if iid < tables.compact_slot.shape[0]:
    slot = tables.compact_slot[iid]
    if slot >= 0:
      b = batched(tables.object_to_baked_offset, worldid, slot)
      if iid < tables.instance_stretch.shape[0]:
        b = tables.instance_stretch[iid] @ b
      out = out + pose_linear @ b
  return out


@wp.func
def source_point(
  tables: GraphTables, worldid: int, iid: int, point: wp.vec3, pos: wp.vec3, pose: wp.mat33
) -> ShadingPoint:
  """The centre and affine maps of a shading point in its source object frame. `moved` uses the
  same inverse for the derivatives. The pose used by the intersection is unchanged."""
  sp = ShadingPoint()
  linear = object_linear(tables, worldid, iid, pose)
  origin = object_origin(tables, worldid, iid, pos, pose)
  inverse = wp.inverse(linear)
  sp.position = point
  sp.occlusion = wp.vec4(1.0)
  sp.instance = iid
  sp.object_linear = linear
  sp.object_position = inverse @ (point - origin)
  sp.object_to_world = _affine(linear, origin)
  sp.world_to_object = _affine(inverse, -(inverse @ origin))
  return sp


@wp.func
def _normal_to_world(linear: wp.mat33, v: wp.vec3, outward: wp.vec3) -> wp.vec3:
  """The unit world direction of object-space normal `v` through the inverse transpose of
  `linear`: its cofactor matrix, signed by the determinant; a singular `linear` (a flattened
  object with area) turns to the side of the face's outward world normal `outward`."""
  a = wp.vec3(linear[0, 0], linear[1, 0], linear[2, 0])
  b = wp.vec3(linear[0, 1], linear[1, 1], linear[2, 1])
  c = wp.vec3(linear[0, 2], linear[1, 2], linear[2, 2])
  n = wp.cross(b, c) * v[0] + wp.cross(c, a) * v[1] + wp.cross(a, b) * v[2]
  det = wp.dot(a, wp.cross(b, c))
  if wp.abs(det) > 1.0e-12 * wp.length(a) * wp.length(b) * wp.length(c):
    if det < 0.0:
      n = -n
  elif wp.dot(n, outward) < 0.0:
    n = -n
  return _safe_unit(n)


@wp.func
def normal_map_op(space: int, color: wp.vec3, strength: float, options: wp.vec4, ctx: ShadingPoint) -> wp.vec3:
  """The Normal Map node (Cycles 5.2's `svm_node_normal_map`): the world normal, on the viewer's
  side, of the encoded color (2 c - 1, green negated with `options[1]`) in `space` (`ENUMS
  ["normal_map.space"]`). TANGENT: on the hit's UV set `options[0]` tangent frame (`ctx.tangent0` /
  `tangent1`, `ctx.object_normal`: T, its sign times N x T and N in object space), x and y scaled by
  the strength and z mixed from 1 by the saturated strength, the frame's vector through the inverse
  transpose of the source object's map `ctx.object_linear`; OBJECT through it too; WORLD as it is; the
  BLENDER_* spaces with y and z negated first; then negated on a back face. Outside the tangent
  space a strength other than 1 mixes from the shading normal linearly (at least 0). The shading
  normal stands for a point without the UV set's tangents (a zero tangent) and for a zero or
  non-finite result. With `options[2]` and a smooth hit carrying an undisplaced normal, that
  normal forms the tangent frame and strength mixes linearly in world space instead."""
  c = (color - wp.vec3(0.5)) * 2.0
  if options[1] != 0.0:
    c = wp.vec3(c[0], -c[1], c[2])
  back = wp.dot(ctx.ng, ctx.incoming) < 0.0
  outward = ctx.ng
  n = wp.vec3(0.0)
  linear = True
  if space == 0:
    t4 = wp.where(options[0] != 0.0, ctx.tangent1, ctx.tangent0)
    if t4 == wp.vec4(0.0):
      return ctx.n
    t = wp.vec3(t4[0], t4[1], t4[2])
    linear = options[2] != 0.0 and ctx.has_undisplaced_normal
    base = wp.where(linear, ctx.undisplaced_normal, ctx.object_normal)
    if not linear:
      c = wp.vec3(c[0] * strength, c[1] * strength, 1.0 + (c[2] - 1.0) * wp.clamp(strength, 0.0, 1.0))
    b = wp.cross(base, t) * t4[3]
    local = _safe_unit(t * c[0] + b * c[1] + base * c[2])
    n = _normal_to_world(ctx.object_linear, local, outward)
  else:
    if space == 3 or space == 4:
      c = wp.vec3(c[0], -c[1], -c[2])
    if space == 1 or space == 3:
      n = _normal_to_world(ctx.object_linear, c, outward)
    else:
      n = _safe_unit(c)
  if back:
    n = -n
  if linear and strength != 1.0:
    n = _safe_unit(ctx.n + (n - ctx.n) * wp.max(strength, 0.0))
  if wp.length_sq(n) == 0.0 or not wp.isfinite(n):
    return ctx.n
  return n


# ------------------------------------------------------------------------------------------------
# Cycles SVM value operators (`map_range.h`, `white_noise.h`, `brick.h`, `vector_rotate.h`).


@wp.func
def map_range(
  kind: int, vector: bool, clamp_result: bool, value: float, lo: float, hi: float, a: float, b: float, steps: float,
) -> float:
  f = float(0.0)
  if lo != hi:
    reversed_edges = not vector and lo > hi and kind >= 2
    if reversed_edges:
      f = (value - hi) / (lo - hi)
    else:
      f = (value - lo) / (hi - lo)
    if kind == 1:
      f = wp.floor(f * (steps + 1.0)) / steps if steps > 0.0 else 0.0
    elif kind == 2:
      f = wp.clamp(f, 0.0, 1.0)
      f = (3.0 - 2.0 * f) * (f * f)
    elif kind == 3:
      f = wp.clamp(f, 0.0, 1.0)
      f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    if reversed_edges:
      f = 1.0 - f
  result = a + f * (b - a) if vector or lo != hi else 0.0
  return wp.clamp(result, wp.min(a, b), wp.max(a, b)) if clamp_result and kind < 2 else result


@wp.func
def white_noise(dim: int, v: wp.vec3, w: float, color: bool) -> wp.vec4:
  x, y, z = v[0], v[1], v[2]
  f, g, b = float(0.0), float(0.0), float(0.0)
  if dim == 1:
    f = hash_float(w)
    if color:
      g, b = hash_float2(w, 1.0), hash_float2(w, 2.0)
  elif dim == 2:
    f = hash_float2(x, y)
    if color:
      g, b = hash_float3(x, y, 1.0), hash_float3(x, y, 2.0)
  elif dim == 3:
    f = hash_float3(x, y, z)
    if color:
      g, b = hash_float4(x, y, z, 1.0), hash_float4(x, y, z, 2.0)
  else:
    f = hash_float4(x, y, z, w)
    if color:
      g, b = hash_float4(z, x, w, y), hash_float4(w, z, y, x)
  return wp.vec4(f, g, b, wp.where(color, 1.0, 0.0))


@wp.func
def brick(
  p: wp.vec3, mortar_size: float, smooth: float, bias: float, width: float, height: float, options: wp.vec4,
) -> wp.vec2:
  row = int(wp.floor(p[1] / height))
  offset_frequency, squash_frequency = int(options[1]), int(options[3])
  offset = float(0.0)
  if offset_frequency != 0 and squash_frequency != 0:
    if row % squash_frequency == 0:
      width = width * options[2]
    if row % offset_frequency == 0:
      offset = width * options[0]
  block = int(wp.floor((p[0] + offset) / width))
  x = p[0] + offset - width * float(block)
  y = p[1] - height * float(row)
  n = ((wp.uint32(row) << wp.uint32(16)) + (wp.uint32(block) & wp.uint32(0xFFFF)) + wp.uint32(1013)) & wp.uint32(0x7FFFFFFF)
  n = (n >> wp.uint32(13)) ^ n
  h = (n * (n * n * wp.uint32(60493) + wp.uint32(19990303)) + wp.uint32(1376312589)) & wp.uint32(0x7FFFFFFF)
  tint = wp.clamp(0.5 * (float(h) / 1073741824.0) + bias, 0.0, 1.0)
  distance = wp.min(wp.min(x, y), wp.min(width - x, height - y))
  mortar = float(0.0)
  if distance < mortar_size:
    if smooth == 0.0:
      mortar = 1.0
    else:
      t = wp.clamp((1.0 - distance / mortar_size) / smooth, 0.0, 1.0)
      mortar = t * t * (3.0 - 2.0 * t)
  return wp.vec2(tint, mortar)


@wp.func
def vector_rotate(
  kind: int, invert: bool, value: wp.vec3, centre: wp.vec3, axis: wp.vec3, angle: float, rotation: wp.vec3,
) -> wp.vec3:
  v = value - centre
  if kind == 4:
    m = euler_rows(rotation)
    if invert:
      m = wp.transpose(m)
    return centre + m @ v
  if kind == 1:
    axis = wp.vec3(1.0, 0.0, 0.0)
  elif kind == 2:
    axis = wp.vec3(0.0, 1.0, 0.0)
  elif kind == 3:
    axis = wp.vec3(0.0, 0.0, 1.0)
  length = wp.length(axis)
  if length == 0.0:
    return value
  axis = axis / length
  if invert:
    angle = -angle
  c, s = wp.cos(angle), wp.sin(angle)
  return centre + v * c + wp.cross(axis, v) * s + axis * wp.dot(axis, v) * (1.0 - c)


# The interpreter.


@wp.func
def _v3(v: wp.vec4) -> wp.vec3:
  return wp.vec3(v[0], v[1], v[2])


@wp.func
def _v4(v: wp.vec3, w: float) -> wp.vec4:
  return wp.vec4(v[0], v[1], v[2], w)


@wp.func
def _arg(tables: GraphTables, scratch: wp.array3d[wp.vec4], page: int, lane: int, a0: int, k: int) -> wp.vec4:
  return scratch[page, tables.args[a0 + k], lane]


@wp.func
def _srgb_to_linear(c: float) -> float:
  if c < 0.04045:
    return wp.max(c, 0.0) * wp.static(1.0 / 12.92)
  return wp.pow((c + 0.055) * wp.static(1.0 / 1.055), 2.4)


@wp.func
def _cubic(a: float) -> wp.vec3:
  """Two bilinear reads for the four cubic B-spline texels around fraction `a`: the weight of the
  first (the second's is the rest) and the offsets of both from the texel before."""
  w0 = wp.static(1.0 / 6.0) * (a * (a * (3.0 - a) - 3.0) + 1.0)
  w1 = wp.static(1.0 / 6.0) * (a * a * (3.0 * a - 6.0) + 4.0)
  w3 = wp.static(1.0 / 6.0) * a * a * a
  g = w0 + w1
  return wp.vec3(g, w1 / g - 1.0, w3 / (1.0 - g) + 1.0)


@wp.func
def _image(tables: GraphTables, tex: int, uv: wp.vec2, interpolation: int, unassociate: bool, srgb: bool) -> wp.vec4:
  """Cycles' `svm_image_texture` of scene texture `tex` at `uv`: the full-size image whatever the
  footprint (the samples of a pixel filter it), its color divided by alpha and decoded after the
  filter."""
  image = tables.textures[tex]
  layout = tables.tex_layout[tex]
  size = tables.tex_size[tex]
  if interpolation == wp.static(ENUMS["image.interpolation"]["Linear"]):
    r = texture.sample_layout(image, layout, uv, 0.0)
  elif interpolation == wp.static(ENUMS["image.interpolation"]["Closest"]):
    place = wp.vec2((wp.floor(uv[0] * size[0]) + 0.5) / size[0], (wp.floor(uv[1] * size[1]) + 0.5) / size[1])
    r = texture.sample_layout(image, layout, place, 0.0)
  else:
    # Smart is Cubic (Cycles' `kernel_image_interp`).
    x, y = uv[0] * size[0] - 0.5, uv[1] * size[1] - 0.5
    px, py = wp.floor(x), wp.floor(y)
    cx, cy = _cubic(x - px), _cubic(y - py)
    x0, x1 = (px + cx[1] + 0.5) / size[0], (px + cx[2] + 0.5) / size[0]
    y0, y1 = (py + cy[1] + 0.5) / size[1], (py + cy[2] + 0.5) / size[1]
    low = cx[0] * texture.sample_layout(image, layout, wp.vec2(x0, y0), 0.0) + (1.0 - cx[0]) * texture.sample_layout(
      image, layout, wp.vec2(x1, y0), 0.0
    )
    high = cx[0] * texture.sample_layout(image, layout, wp.vec2(x0, y1), 0.0) + (1.0 - cx[0]) * texture.sample_layout(
      image, layout, wp.vec2(x1, y1), 0.0
    )
    r = cy[0] * low + (1.0 - cy[0]) * high
  alpha = r[3]
  color = _v3(r)
  if unassociate and alpha != 0.0:
    color = color / alpha
  if srgb:
    color = wp.vec3(_srgb_to_linear(color[0]), _srgb_to_linear(color[1]), _srgb_to_linear(color[2]))
  return _v4(color, alpha)


@wp.func
def _box_weights(normal: wp.vec3, blend: float) -> wp.vec3:
  """How much each axis' face of a box projection shows at the object-space `normal`: one face,
  or a blend of two or three within `blend` of their edges (Cycles' `svm_node_tex_image_box`)."""
  n = wp.vec3(wp.abs(normal[0]), wp.abs(normal[1]), wp.abs(normal[2]))
  n = n / (n[0] + n[1] + n[2])
  limit = 0.5 * (1.0 + blend)
  if n[0] > limit * (n[0] + n[1]) and n[0] > limit * (n[0] + n[2]):
    return wp.vec3(1.0, 0.0, 0.0)
  if n[1] > limit * (n[0] + n[1]) and n[1] > limit * (n[1] + n[2]):
    return wp.vec3(0.0, 1.0, 0.0)
  if n[2] > limit * (n[0] + n[2]) and n[2] > limit * (n[1] + n[2]):
    return wp.vec3(0.0, 0.0, 1.0)
  if blend <= 0.0:
    return wp.vec3(1.0, 0.0, 0.0)
  low = 0.5 * (1.0 - blend)
  if n[2] < (1.0 - limit) * (n[1] + n[0]):
    w = wp.clamp((n[0] / (n[0] + n[1]) - low) / blend, 0.0, 1.0)
    return wp.vec3(w, 1.0 - w, 0.0)
  if n[0] < (1.0 - limit) * (n[1] + n[2]):
    w = wp.clamp((n[1] / (n[1] + n[2]) - low) / blend, 0.0, 1.0)
    return wp.vec3(0.0, w, 1.0 - w)
  if n[1] < (1.0 - limit) * (n[0] + n[2]):
    w = wp.clamp((n[0] / (n[0] + n[2]) - low) / blend, 0.0, 1.0)
    return wp.vec3(w, 0.0, 1.0 - w)
  return ((2.0 - limit) * n + wp.vec3(limit - 1.0)) / (2.0 * limit - 1.0)


@wp.func
def _box_image(
  tables: GraphTables, tex: int, p: wp.vec3, blend: float, interpolation: int, unassociate: bool, srgb: bool, ctx: ShadingPoint
) -> wp.vec4:
  """`_image` with a box projection: the texture on the faces of the box around `p`."""
  n = _safe_unit(_v3(wp.transpose(ctx.object_to_world) @ _v4(ctx.n, 0.0)))
  weight = _box_weights(n, blend)
  out = wp.vec4(0.0)
  for axis in range(3):
    if weight[axis] > 0.0:
      # The images face outward, none mirrored.
      u, v = wp.where(axis == 1, p[0], p[1]), wp.where(axis == 2, p[0], p[2])
      if wp.where(axis == 0, n[0] < 0.0, n[axis] > 0.0):
        u = 1.0 - u
      out += weight[axis] * _image(tables, tex, wp.vec2(u, v), interpolation, unassociate, srgb)
  return out


@wp.func
def _ray_flag(kind: int, sub: int) -> float:
  return wp.where((kind & (1 << sub)) != 0, 1.0, 0.0)


@wp.func
def _attribute_value(v: wp.vec4, first: int, sub: int, output: int) -> wp.vec4:
  """ATTRIBUTE: the attribute stored in the channels of `v` from `first` on; Alpha has its own."""
  x = v[first]
  if sub == wp.static(ENUMS["attribute.kind"]["FLOAT"]) or output == 3:
    return wp.vec4(x, x, x, 1.0)
  y = v[first + 1]
  z = float(0.0)
  if sub != wp.static(ENUMS["attribute.kind"]["FLOAT2"]):
    z = v[first + 2]
  elif output == 2:
    return wp.vec4(x, 0.0, 0.0, 0.0)
  if output == 2:
    return wp.vec4((x + y + z) * wp.static(1.0 / 3.0), 0.0, 0.0, 0.0)
  return wp.vec4(x, y, z, 1.0)


@wp.func
def _vector_transform(kind: int, source: int, target: int, v: wp.vec3, origin: wp.vec3, ctx: ShadingPoint) -> wp.vec3:
  """VECTOR_TRANSFORM: a direction, point or normal of space `source` (world, object, camera) in
  space `target`; `origin` is the authored world's place of the renderer's origin."""
  if source == target:
    return v
  point = wp.where(kind == wp.static(ENUMS["vector_transform.vector_type"]["POINT"]), 1.0, 0.0)
  normal = kind == wp.static(ENUMS["vector_transform.vector_type"]["NORMAL"])
  camera_to_world = wp.transpose(ctx.world_to_camera)  # of its orthonormal linear part
  h = _v4(v, point)
  w = v - point * origin
  if source == wp.static(ENUMS["vector_transform.space"]["OBJECT"]):
    w = _v3(ctx.object_to_world @ h)
    if normal:
      w = _safe_unit(_v3(wp.transpose(ctx.world_to_object) @ h))
  elif source == wp.static(ENUMS["vector_transform.space"]["CAMERA"]):
    shift = point * wp.vec3(ctx.world_to_camera[0, 3], ctx.world_to_camera[1, 3], ctx.world_to_camera[2, 3])
    w = _v3(camera_to_world @ _v4(v - shift, 0.0))
    if normal:
      w = _safe_unit(w)
  h = _v4(w, point)
  if target == wp.static(ENUMS["vector_transform.space"]["OBJECT"]):
    if normal:
      return _safe_unit(_v3(wp.transpose(ctx.object_to_world) @ h))
    return _v3(ctx.world_to_object @ h)
  if target == wp.static(ENUMS["vector_transform.space"]["CAMERA"]):
    out = _v3(ctx.world_to_camera @ h)
    if normal:
      return _safe_unit(out)
    return out
  return w + point * origin


@wp.func
def _camera_value(v: wp.vec3, output: int) -> wp.vec4:
  if output == 0:
    return _v4(_safe_unit(v), 0.0)
  f = wp.where(output == 1, v[2], wp.length(v))
  return wp.vec4(f, 0.0, 0.0, 0.0)


@wp.func
def _offset_coord(t: GraphTables, ctx: ShadingPoint, params: wp.vec4, step: wp.vec4) -> wp.vec4:
  op, sub, output = int(params[0]), int(params[1]), int(params[2])
  x, y = step[0], step[1]
  dp = x * ctx.bump_dx + y * ctx.bump_dy
  if op == wp.static(int(Op.POSITION)):
    return _v4(ctx.position + t.world_origin + dp, 0.0)
  if op == wp.static(int(Op.OBJECT)):
    return _v4(ctx.object_position + _v3(ctx.world_to_object @ _v4(dp, 0.0)), 0.0)
  if op == wp.static(int(Op.GENERATED)):
    if ctx.generated_primitive:
      obj = ctx.object_position + _v3(ctx.world_to_object @ _v4(dp, 0.0))
      return _v4(wp.cw_mul(obj, ctx.generated_scale) + ctx.generated_offset, 0.0)
    return _v4(ctx.generated + x * ctx.bump_generated_dx + y * ctx.bump_generated_dy, 0.0)
  if op == wp.static(int(Op.UV)):
    uv = wp.where(sub == 1, ctx.uv1, ctx.uv0)
    d = wp.where(sub == 1, ctx.bump_uv1, ctx.bump_uv0)
    return wp.vec4(uv[0] + x * d[0] + y * d[2], uv[1] + x * d[1] + y * d[3], 0.0, 0.0)
  if op == wp.static(int(Op.ATTRIBUTE)):
    attribute = ctx.attribute + x * ctx.bump_attribute_dx + y * ctx.bump_attribute_dy
    return _attribute_value(attribute, int(params[3]), sub, output)
  cam, window = project_window(ctx.world_to_camera, ctx.projection, ctx.position + dp)
  if op == wp.static(int(Op.WINDOW)):
    return _v4(window, 0.0)
  if op == wp.static(int(Op.CAMERA_DATA)):
    return _camera_value(cam, output)
  return _v4(cam, 0.0)


@wp.func
def _perturb_point(
  ctx: ShadingPoint, normal: wp.vec3, dx: wp.vec3, dy: wp.vec3, hx: float, hy: float,
  width: float, distance: float, strength: float, object_space: bool,
) -> wp.vec3:
  if distance == 0.0 or strength <= 0.0:
    return normal
  if object_space:
    inv = wp.inverse(ctx.object_linear)
    obj_n = _safe_unit(wp.transpose(ctx.object_linear) @ normal)
    n = bump.perturb(obj_n, inv @ dx, inv @ dy, hx, hy, width, distance, strength)
    return _safe_unit(wp.transpose(inv) @ n)
  return bump.perturb(normal, dx, dy, hx, hy, width, distance, strength)


@wp.func(inline=False)
def run_code(tables: GraphTables, root: int, ctx: ShadingPoint, lane: int, scratch: wp.array3d[wp.vec4], page: int):  # noqa: C901, PLR0915 (one branch per op)
  """Runs one root into the lane's chosen page, with one interpreter shared by all hit samples."""
  start = tables.roots[root, wp.static(ROOT_CODE)]
  count = tables.roots[root, wp.static(ROOT_NCODE)]
  for i in range(start, start + count):
    op = tables.code[i, wp.static(CODE_OP)]
    dst = tables.code[i, wp.static(CODE_DST)]
    a0 = tables.code[i, wp.static(CODE_ARG)]
    p0 = tables.code[i, wp.static(CODE_PARAM)]
    npar = tables.code[i, wp.static(CODE_NPARAM)]
    word = tables.code[i, wp.static(CODE_MODE)]
    sub = word & 0xFFFF
    out = (word >> 16) & 0xFF
    option = (word >> 24) & 0xFF
    r = wp.vec4(0.0)
    if op == wp.static(int(Op.CONST)):
      r = tables.params[p0]
    elif op == wp.static(int(Op.POSITION)):
      r = _v4(ctx.position + tables.world_origin, 0.0)
    elif op == wp.static(int(Op.OBJECT)):
      r = _v4(ctx.object_position, 0.0)
    elif op == wp.static(int(Op.GENERATED)):
      r = _v4(ctx.generated, 0.0)
    elif op == wp.static(int(Op.UV)):
      uv = wp.where(sub == 1, ctx.uv1, ctx.uv0)
      r = wp.vec4(uv[0], uv[1], 0.0, 0.0)
    elif op == wp.static(int(Op.NORMAL)):
      if sub == 1:
        # A normal moves to object space by the frame's transpose (the inverse's inverse transpose).
        no = wp.transpose(ctx.object_to_world) @ wp.vec4(ctx.n[0], ctx.n[1], ctx.n[2], 0.0)
        r = _v4(_safe_normalize(wp.vec3(no[0], no[1], no[2])), 0.0)
      elif sub == 2:
        r = _v4(wp.where(wp.dot(ctx.ng, ctx.incoming) < 0.0, -ctx.ng, ctx.ng), 0.0)
      else:
        r = _v4(ctx.n, 0.0)
    elif op == wp.static(int(Op.CAMERA)):
      r = _v4(ctx.camera, 0.0)
    elif op == wp.static(int(Op.CAMERA_DATA)):
      r = _camera_value(ctx.camera, out)
    elif op == wp.static(int(Op.BACKFACING)):
      r = wp.vec4(wp.where(wp.dot(ctx.ng, ctx.incoming) < 0.0, 1.0, 0.0), 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.OCCLUSION)):
      r = wp.vec4(ctx.occlusion[sub], 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.OBJECT_RANDOM)):
      if ctx.instance >= 0 and ctx.instance < tables.name_seed.shape[0]:
        r = wp.vec4(_to_float(hash_uint2(tables.name_seed[ctx.instance], wp.uint32(0))), 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.ATTRIBUTE)):
      r = _attribute_value(ctx.attribute, int(tables.params[p0][0]), sub, out)
    elif op == wp.static(int(Op.OFFSET_COORD)):
      r = _offset_coord(tables, ctx, tables.params[p0], tables.params[p0 + 1])
    elif op == wp.static(int(Op.AFFINE)):
      point = _v4(_v3(_arg(tables, scratch, page, lane, a0, 0)), 1.0)
      r = wp.vec4(
        wp.dot(tables.params[p0], point), wp.dot(tables.params[p0 + 1], point), wp.dot(tables.params[p0 + 2], point), 0.0
      )
    elif op == wp.static(int(Op.VECTOR_TRANSFORM)):
      turned = _vector_transform(
        sub,
        wp.int32(_arg(tables, scratch, page, lane, a0, 1)[0]),
        wp.int32(_arg(tables, scratch, page, lane, a0, 2)[0]),
        _v3(_arg(tables, scratch, page, lane, a0, 0)),
        tables.world_origin,
        ctx,
      )
      r = _v4(turned, 0.0)
    elif op == wp.static(int(Op.BUMP_NORMAL)):
      bump_height = _arg(tables, scratch, page, lane, a0, 0)[0]
      bump_dist = _arg(tables, scratch, page, lane, a0, 5)[0]
      if _arg(tables, scratch, page, lane, a0, 7)[0] != 0.0:
        bump_dist = -bump_dist
      bump_n = _perturb_point(
        ctx, _v3(_arg(tables, scratch, page, lane, a0, 3)), ctx.bump_dx, ctx.bump_dy,
        _arg(tables, scratch, page, lane, a0, 1)[0] - bump_height,
        _arg(tables, scratch, page, lane, a0, 2)[0] - bump_height,
        _arg(tables, scratch, page, lane, a0, 6)[0], bump_dist, _arg(tables, scratch, page, lane, a0, 4)[0],
        _arg(tables, scratch, page, lane, a0, 8)[0] != 0.0,
      )
      r = _v4(bump_n, 0.0)
    elif op == wp.static(int(Op.WINDOW)):
      r = _v4(ctx.window, 0.0)
    elif op == wp.static(int(Op.REFLECTION)):
      r = _v4(2.0 * wp.dot(ctx.n, ctx.incoming) * ctx.n - ctx.incoming, 0.0)
    elif op == wp.static(int(Op.INCOMING)):
      r = _v4(ctx.incoming, 0.0)
    elif op == wp.static(int(Op.TANGENT)):
      r = _v4(wp.where(sub == 1, ctx.bitangent, ctx.tangent), 0.0)
    elif op == wp.static(int(Op.NORMAL_MAP)):
      nm = normal_map_op(
        sub, _v3(_arg(tables, scratch, page, lane, a0, 0)), _arg(tables, scratch, page, lane, a0, 1)[0], tables.params[p0], ctx
      )
      r = _v4(nm, 0.0)
    elif op == wp.static(int(Op.RAY_KIND)):
      r = wp.vec4(_ray_flag(ctx.ray_kind, sub), 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.MAPPING)):
      v = mapping_op(
        sub,
        _v3(_arg(tables, scratch, page, lane, a0, 0)),
        _v3(_arg(tables, scratch, page, lane, a0, 1)),
        _v3(_arg(tables, scratch, page, lane, a0, 2)),
        _v3(_arg(tables, scratch, page, lane, a0, 3)),
      )
      r = _v4(v, 0.0)
    elif op == wp.static(int(Op.MATH)):
      f = math_op(
        sub,
        _arg(tables, scratch, page, lane, a0, 0)[0],
        _arg(tables, scratch, page, lane, a0, 1)[0],
        _arg(tables, scratch, page, lane, a0, 2)[0],
      )
      if (option & wp.static(OPTION_CLAMP)) != 0:
        f = wp.clamp(f, 0.0, 1.0)
      r = wp.vec4(f, 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.VECTOR_MATH)):
      vm = vector_math_op(
        sub,
        _v3(_arg(tables, scratch, page, lane, a0, 0)),
        _v3(_arg(tables, scratch, page, lane, a0, 1)),
        _v3(_arg(tables, scratch, page, lane, a0, 2)),
        _arg(tables, scratch, page, lane, a0, 3)[0],
      )
      r = wp.where(out == 1, wp.vec4(vm[3], 0.0, 0.0, 0.0), wp.vec4(vm[0], vm[1], vm[2], 0.0))
    elif op == wp.static(int(Op.MAP_RANGE)):
      range_value = _arg(tables, scratch, page, lane, a0, 0)
      range_lo = _arg(tables, scratch, page, lane, a0, 1)
      range_hi = _arg(tables, scratch, page, lane, a0, 2)
      range_a = _arg(tables, scratch, page, lane, a0, 3)
      range_b = _arg(tables, scratch, page, lane, a0, 4)
      range_steps = _arg(tables, scratch, page, lane, a0, 5)
      range_clamp = _arg(tables, scratch, page, lane, a0, 6)[0] != 0.0
      for j in range(wp.where(out == 0, 1, 3)):
        r[j] = map_range(sub, out != 0, range_clamp, range_value[j], range_lo[j], range_hi[j], range_a[j], range_b[j], range_steps[j])
    elif op == wp.static(int(Op.VECTOR_ROTATE)):
      r = _v4(vector_rotate(
        sub, _arg(tables, scratch, page, lane, a0, 5)[0] != 0.0,
        _v3(_arg(tables, scratch, page, lane, a0, 0)), _v3(_arg(tables, scratch, page, lane, a0, 1)),
        _v3(_arg(tables, scratch, page, lane, a0, 2)), _arg(tables, scratch, page, lane, a0, 3)[0],
        _v3(_arg(tables, scratch, page, lane, a0, 4)),
      ), 0.0)
    elif op == wp.static(int(Op.SEPARATE)):
      c = _v3(_arg(tables, scratch, page, lane, a0, 0))
      if sub == 1:
        c = rgb_to_hsv(c)
      elif sub == 2:
        c = rgb_to_hsl(c)
      r = wp.vec4(c[out], 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.COMBINE)):
      c = wp.vec3(
        _arg(tables, scratch, page, lane, a0, 0)[0],
        _arg(tables, scratch, page, lane, a0, 1)[0],
        _arg(tables, scratch, page, lane, a0, 2)[0],
      )
      if sub == 1:
        c = hsv_to_rgb(c)
      elif sub == 2:
        c = hsl_to_rgb(c)
      r = _v4(c, wp.where(sub == 0, 0.0, 1.0))
    elif op == wp.static(int(Op.RAMP_TABLE)):
      ramp_fraction = wp.clamp(_arg(tables, scratch, page, lane, a0, 0)[0], 0.0, 1.0) * float(npar - 1)
      ramp_index = wp.clamp(int(ramp_fraction), 0, npar - 1)
      ramp_t = ramp_fraction - float(ramp_index)
      ramp_color = tables.params[p0 + ramp_index]
      if ramp_t > 0.0 and _arg(tables, scratch, page, lane, a0, 1)[0] != 0.0:
        ramp_color = (1.0 - ramp_t) * ramp_color + ramp_t * tables.params[p0 + ramp_index + 1]
      r = wp.where(out == 1, wp.vec4(ramp_color[3], 0.0, 0.0, 0.0),
                   wp.vec4(ramp_color[0], ramp_color[1], ramp_color[2], 1.0))
    elif op == wp.static(int(Op.RAMP)):
      col = ramp_op(
        tables.params,
        p0,
        npar,
        sub,
        wp.int32(_arg(tables, scratch, page, lane, a0, 1)[0]),
        wp.int32(_arg(tables, scratch, page, lane, a0, 2)[0]),
        _arg(tables, scratch, page, lane, a0, 0)[0],
      )
      r = wp.where(out == 1, wp.vec4(col[3], 0.0, 0.0, 0.0), col)
    elif op == wp.static(int(Op.MIX_COLOR)):
      fac = _arg(tables, scratch, page, lane, a0, 0)
      a = _arg(tables, scratch, page, lane, a0, 1)
      b = _arg(tables, scratch, page, lane, a0, 2)
      data_type = wp.int32(_arg(tables, scratch, page, lane, a0, 3)[0])
      non_uniform = _arg(tables, scratch, page, lane, a0, 4)[0] != 0.0
      clamp_factor = _arg(tables, scratch, page, lane, a0, 5)[0] != 0.0
      clamp_result = _arg(tables, scratch, page, lane, a0, 6)[0] != 0.0
      if data_type == 2:
        t = fac[0]
        if clamp_factor:
          t = wp.clamp(t, 0.0, 1.0)
        m = mix_blend(sub, t, _v3(a), _v3(b))
        if clamp_result:
          m = _sat3(m)
        r = _v4(m, 1.0)
      elif data_type == 1:
        tv = wp.where(non_uniform, _v3(fac), wp.vec3(fac[0]))
        if clamp_factor:
          tv = _sat3(tv)
        m = wp.cw_mul(_v3(a), wp.vec3(1.0) - tv) + wp.cw_mul(_v3(b), tv)
        r = _v4(m, 0.0)
      else:
        t = fac[0]
        if clamp_factor:
          t = wp.clamp(t, 0.0, 1.0)
        r = wp.vec4(a[0] * (1.0 - t) + b[0] * t, 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.IMAGE)):
      place = _v3(_arg(tables, scratch, page, lane, a0, 0))
      row = tables.bindings[p0, wp.static(BINDING_TEXTURE)]
      unassociate = _arg(tables, scratch, page, lane, a0, 4)[0] != 0.0
      encoded = _arg(tables, scratch, page, lane, a0, 5)[0] != 0.0
      if _arg(tables, scratch, page, lane, a0, 2)[0] == wp.static(float(ENUMS["image.projection"]["BOX"])):
        tex = _box_image(tables, row, place, _arg(tables, scratch, page, lane, a0, 1)[0], sub, unassociate, encoded, ctx)
      else:
        tex = _image(tables, row, wp.vec2(place[0], place[1]), sub, unassociate, encoded)
      r = wp.where(out == 1, wp.vec4(tex[3], 0.0, 0.0, 0.0), tex)
    elif op == wp.static(int(Op.WHITE_NOISE)):
      noise_point = _v3(_arg(tables, scratch, page, lane, a0, 0))
      r = white_noise(sub, noise_point, _arg(tables, scratch, page, lane, a0, 1)[0], out == 1)
    elif op == wp.static(int(Op.BRICK)):
      brick_point = _v3(_arg(tables, scratch, page, lane, a0, 0)) * _arg(tables, scratch, page, lane, a0, 4)[0]
      brick_values = brick(
        brick_point, _arg(tables, scratch, page, lane, a0, 5)[0], _arg(tables, scratch, page, lane, a0, 6)[0],
        _arg(tables, scratch, page, lane, a0, 7)[0], _arg(tables, scratch, page, lane, a0, 8)[0],
        _arg(tables, scratch, page, lane, a0, 9)[0], tables.params[p0],
      )
      mortar_factor = brick_values[1]
      if out == 1:
        r = wp.vec4(mortar_factor, 0.0, 0.0, 0.0)
      else:
        brick_a = _v3(_arg(tables, scratch, page, lane, a0, 1))
        brick_b = _v3(_arg(tables, scratch, page, lane, a0, 2))
        mortar_color = _v3(_arg(tables, scratch, page, lane, a0, 3))
        if mortar_factor != 1.0:
          brick_a = brick_a * (1.0 - brick_values[0]) + brick_b * brick_values[0]
        r = _v4(brick_a * (1.0 - mortar_factor) + mortar_color * mortar_factor, 1.0)
    elif op == wp.static(int(Op.NOISE)):
      vec = _v3(_arg(tables, scratch, page, lane, a0, 0))
      w = _arg(tables, scratch, page, lane, a0, 1)[0]
      scale = _arg(tables, scratch, page, lane, a0, 2)[0]
      detail = wp.clamp(_arg(tables, scratch, page, lane, a0, 3)[0], 0.0, 15.0)
      rough = wp.max(_arg(tables, scratch, page, lane, a0, 4)[0], 0.0)
      dims = wp.int32(_arg(tables, scratch, page, lane, a0, 9)[0])
      co = wp.vec4(vec[0], vec[1], vec[2], w) * scale
      if dims == 2:
        co = wp.vec4(co[0], co[1], 0.0, 0.0)
      elif dims == 3:
        co = wp.vec4(co[0], co[1], co[2], 0.0)
      elif dims == 1:
        co = wp.vec4(0.0, 0.0, 0.0, co[3])
      nz = noise_texture(
        co,
        dims,
        detail,
        rough,
        _arg(tables, scratch, page, lane, a0, 5)[0],
        _arg(tables, scratch, page, lane, a0, 6)[0],
        _arg(tables, scratch, page, lane, a0, 7)[0],
        _arg(tables, scratch, page, lane, a0, 8)[0],
        sub,
        _arg(tables, scratch, page, lane, a0, 10)[0] != 0.0,
        out == 1,
      )
      r = wp.where(out == 1, wp.vec4(nz[0], nz[1], nz[2], 1.0), wp.vec4(nz[0], 0.0, 0.0, 0.0))
    elif op == wp.static(int(Op.WAVE)):
      f = wave_op(
        sub,
        wp.int32(_arg(tables, scratch, page, lane, a0, 7)[0]),
        wp.int32(_arg(tables, scratch, page, lane, a0, 8)[0]),
        wp.int32(_arg(tables, scratch, page, lane, a0, 9)[0]),
        _v3(_arg(tables, scratch, page, lane, a0, 0)) * _arg(tables, scratch, page, lane, a0, 1)[0],
        _arg(tables, scratch, page, lane, a0, 2)[0],
        _arg(tables, scratch, page, lane, a0, 3)[0],
        _arg(tables, scratch, page, lane, a0, 4)[0],
        _arg(tables, scratch, page, lane, a0, 5)[0],
        _arg(tables, scratch, page, lane, a0, 6)[0],
      )
      r = wp.where(out == 0, wp.vec4(f, f, f, 1.0), wp.vec4(f, 0.0, 0.0, 0.0))
    elif op == wp.static(int(Op.CHECKER)):
      f = checker_op(_v3(_arg(tables, scratch, page, lane, a0, 0)) * _arg(tables, scratch, page, lane, a0, 3)[0])
      if out == 0:
        r = wp.where(f == 1.0, _arg(tables, scratch, page, lane, a0, 1), _arg(tables, scratch, page, lane, a0, 2))
      else:
        r = wp.vec4(f, 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.GRADIENT)):
      f = gradient_op(sub, _v3(_arg(tables, scratch, page, lane, a0, 0)))
      r = wp.where(out == 0, wp.vec4(f, f, f, 1.0), wp.vec4(f, 0.0, 0.0, 0.0))
    elif op == wp.static(int(Op.VORONOI)):
      vec = _v3(_arg(tables, scratch, page, lane, a0, 0))
      w = _arg(tables, scratch, page, lane, a0, 1)[0]
      scale = _arg(tables, scratch, page, lane, a0, 2)[0]
      dims = wp.int32(_arg(tables, scratch, page, lane, a0, 9)[0])
      co = wp.vec4(vec[0], vec[1], vec[2], w) * scale
      if dims == 2:
        co = wp.vec4(co[0], co[1], 0.0, 0.0)
      elif dims == 3:
        co = wp.vec4(co[0], co[1], co[2], 0.0)
      elif dims == 1:
        co = wp.vec4(0.0, 0.0, 0.0, co[3])
      r = voronoi_texture(
        co,
        dims,
        sub,
        wp.int32(_arg(tables, scratch, page, lane, a0, 10)[0]),
        _arg(tables, scratch, page, lane, a0, 3)[0],
        _arg(tables, scratch, page, lane, a0, 4)[0],
        _arg(tables, scratch, page, lane, a0, 5)[0],
        _arg(tables, scratch, page, lane, a0, 6)[0],
        _arg(tables, scratch, page, lane, a0, 7)[0],
        _arg(tables, scratch, page, lane, a0, 8)[0],
        scale,
        _arg(tables, scratch, page, lane, a0, 11)[0] != 0.0,
        out,
      )
    elif op == wp.static(int(Op.LAYER_WEIGHT)):
      f = layer_weight_op(out, _arg(tables, scratch, page, lane, a0, 0)[0], _v3(_arg(tables, scratch, page, lane, a0, 1)), ctx)
      r = wp.vec4(f, 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.FRESNEL)):
      f = fresnel_op(_arg(tables, scratch, page, lane, a0, 0)[0], _v3(_arg(tables, scratch, page, lane, a0, 1)), ctx)
      r = wp.vec4(f, 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.DOT)):
      r = wp.vec4(
        wp.dot(_v3(_arg(tables, scratch, page, lane, a0, 0)), _v3(_arg(tables, scratch, page, lane, a0, 1))), 0.0, 0.0, 0.0
      )
    elif op == wp.static(int(Op.COLOR_TO_SCALAR)):
      c = _v3(_arg(tables, scratch, page, lane, a0, 0))
      f = wp.where(sub == 0, wp.dot(c, _v3(tables.params[p0])), (c[0] + c[1] + c[2]) * wp.static(1.0 / 3.0))
      r = wp.vec4(f, 0.0, 0.0, 0.0)
    elif op == wp.static(int(Op.SPLAT)):
      f = _arg(tables, scratch, page, lane, a0, 0)[0]
      r = wp.vec4(f, f, f, f)
    elif op == wp.static(int(Op.CLAMP01)):
      x = _arg(tables, scratch, page, lane, a0, 0)
      r = wp.vec4(wp.clamp(x[0], 0.0, 1.0), wp.clamp(x[1], 0.0, 1.0), wp.clamp(x[2], 0.0, 1.0), wp.clamp(x[3], 0.0, 1.0))
    elif op == wp.static(int(Op.ONE_MINUS)):
      r = wp.vec4(1.0) - _arg(tables, scratch, page, lane, a0, 0)
    elif op == wp.static(int(Op.MUL)):
      r = wp.cw_mul(_arg(tables, scratch, page, lane, a0, 0), _arg(tables, scratch, page, lane, a0, 1))
    scratch[page, dst, lane] = r


@wp.func
def eval_graph(tables: GraphTables, mat_id: int, ctx: ShadingPoint, lane: int, scratch: wp.array3d[wp.vec4]):
  """Runs material `mat_id`'s graph at `ctx` into the first page of lane `lane`."""
  run_code(tables, mat_id, ctx, lane, scratch, wp.static(PAGE_MAIN))


@wp.func
def binding_row(tables: GraphTables, leaf: int, semantic: int) -> int:
  """The binding row of `semantic` on leaf `leaf` (-1: not bound)."""
  b0 = tables.leaves[leaf, wp.static(LEAF_BINDING)]
  nb = tables.leaves[leaf, wp.static(LEAF_NBINDING)]
  for b in range(b0, b0 + nb):
    if tables.bindings[b, wp.static(BINDING_SEMANTIC)] == semantic:
      return b
  return -1


@wp.func
def read_binding(tables: GraphTables, leaf: int, semantic: int, lane: int, scratch: wp.array3d[wp.vec4]) -> wp.vec4:
  """The first page's value bound to `semantic` on leaf `leaf` (zero when not bound:
  `binding_row` tells)."""
  b = binding_row(tables, leaf, semantic)
  if b < 0:
    return wp.vec4(0.0)
  return scratch[wp.static(PAGE_MAIN), tables.bindings[b, wp.static(BINDING_REGISTER)], lane]


@wp.func
def leaf_weight(tables: GraphTables, leaf: int, lane: int, scratch: wp.array3d[wp.vec4]) -> float:
  """Leaf `leaf`'s weight (the product of its path's Mix factors; 1 without a register)."""
  reg = tables.leaves[leaf, wp.static(LEAF_WEIGHT)]
  if reg < 0:
    return 1.0
  return scratch[wp.static(PAGE_MAIN), reg, lane][0]


@wp.func
def eval_height(tables: GraphTables, leaf: int, ctx: ShadingPoint, lane: int, scratch: wp.array3d[wp.vec4]) -> float:
  """Leaf `leaf`'s HEIGHT binding evaluated at `ctx` on the second page (the first page's results
  stay as they are); 0 when the leaf binds no height."""
  b = binding_row(tables, leaf, wp.static(int(Binding.HEIGHT)))
  if b < 0:
    return 0.0
  run_code(tables, tables.leaf_root[leaf], ctx, lane, scratch, wp.static(PAGE_OFFSET))
  return scratch[wp.static(PAGE_OFFSET), tables.bindings[b, wp.static(BINDING_REGISTER)], lane][0]


# ------------------------------------------------------------------------------------------------
# Leaves: the materials a graph shades with, their weights and bound inputs.


@wp.func
def has_graph(tables: GraphTables, mat_id: int) -> bool:
  """Whether material `mat_id` shades through a graph (code, leaves or a volume)."""
  if mat_id < 0 or mat_id >= tables.roots.shape[0]:
    return False
  return (
    tables.roots[mat_id, wp.static(ROOT_NCODE)] > 0
    or tables.roots[mat_id, wp.static(ROOT_NLEAF)] > 0
    or tables.roots[mat_id, wp.static(ROOT_VOLUME)] >= 0
  )


@wp.func
def leaf_count(tables: GraphTables, mat_id: int) -> int:
  """The leaves material `mat_id` shades with: its graph's (one: a material without surface
  leaves is its own single leaf, `graph_leaf`)."""
  if mat_id < 0 or mat_id >= tables.roots.shape[0]:
    return 1
  return wp.max(tables.roots[mat_id, wp.static(ROOT_NLEAF)], 1)


@wp.func
def graph_leaf(
  tables: GraphTables, mat_id: int, ordinal: int, lane: int, scratch: wp.array3d[wp.vec4]
) -> tuple[int, int, float]:
  """(leaf row, base material row, weight) of leaf `ordinal` (from 0, in leaf order) of material
  `mat_id`, the weight read from the first page (`eval_graph` first). A material without surface
  leaves is its single leaf (-1, `mat_id`, 1)."""
  if mat_id < 0 or mat_id >= tables.roots.shape[0] or tables.roots[mat_id, wp.static(ROOT_NLEAF)] == 0:
    return -1, mat_id, 1.0
  leaf = tables.roots[mat_id, wp.static(ROOT_LEAF)] + ordinal
  return leaf, tables.leaves[leaf, wp.static(LEAF_MATERIAL)], leaf_weight(tables, leaf, lane, scratch)


@wp.func
def live_leaves(tables: GraphTables, mat_id: int, lane: int, scratch: wp.array3d[wp.vec4]) -> tuple[int, int]:
  """(how many leaves of material `mat_id` weigh > 0 at the point `eval_graph` ran at, the first
  one's ordinal, -1 without one): one live leaf shades as a single material does (its reflection
  rays, its layer's continuation), as `shader_graph.continuation_mode` counts leaves."""
  count = int(0)
  first = int(-1)
  for ordinal in range(leaf_count(tables, mat_id)):
    _leaf, _base, w = graph_leaf(tables, mat_id, ordinal, lane, scratch)
    if w > 0.0:
      if first < 0:
        first = ordinal
      count += 1
  return count, first


@wp.func
def live_leaf(tables: GraphTables, mat_id: int, k: int, lane: int, scratch: wp.array3d[wp.vec4]) -> int:
  """The ordinal of the `k`-th (from 0) leaf of material `mat_id` that weighs > 0 at the point
  `eval_graph` ran at (`live_leaves`), -1 past the last."""
  seen = int(0)
  for ordinal in range(leaf_count(tables, mat_id)):
    _leaf, _base, w = graph_leaf(tables, mat_id, ordinal, lane, scratch)
    if w > 0.0:
      if seen == k:
        return ordinal
      seen += 1
  return -1


@wp.func
def bound_inputs(tables: GraphTables, leaf: int, lane: int, scratch: wp.array3d[wp.vec4]) -> evaluate.BoundInputs:
  """The surface inputs leaf `leaf` binds (< 0: none), read from the first page."""
  inputs = evaluate.BoundInputs()
  if leaf < 0:
    return inputs
  b0 = tables.leaves[leaf, wp.static(LEAF_BINDING)]
  nb = tables.leaves[leaf, wp.static(LEAF_NBINDING)]
  for b in range(b0, b0 + nb):
    semantic = tables.bindings[b, wp.static(BINDING_SEMANTIC)]
    v = scratch[wp.static(PAGE_MAIN), tables.bindings[b, wp.static(BINDING_REGISTER)], lane]
    if semantic == wp.static(int(Binding.BASE_COLOR)):
      inputs.base_color = wp.max(_v3(v), wp.vec3(0.0))
    elif semantic == wp.static(int(Binding.ROUGHNESS)):
      inputs.roughness = wp.clamp(v[0], 0.0, 1.0)
    elif semantic == wp.static(int(Binding.METALNESS)):
      inputs.metalness = wp.clamp(v[0], 0.0, 1.0)
    elif semantic == wp.static(int(Binding.EMISSION)):
      inputs.emission = wp.max(_v3(v), wp.vec3(0.0))
    elif semantic == wp.static(int(Binding.NORMAL)):
      inputs.normal = _v3(v)
    elif semantic == wp.static(int(Binding.COAT)):
      inputs.coat = v[0]
    elif semantic == wp.static(int(Binding.ALPHA)):
      inputs.alpha = v[0]
    elif semantic == wp.static(int(Binding.TRANSMISSION)):
      inputs.transmission = v[0]
    elif semantic == wp.static(int(Binding.IOR)):
      inputs.ior = v[0]
    elif semantic == wp.static(int(Binding.COAT_NORMAL)):
      inputs.coat_normal = _v3(v)
    elif semantic == wp.static(int(Binding.COAT_ROUGHNESS)):
      inputs.coat_roughness = wp.clamp(v[0], 0.0, 1.0)
    if semantic < 31:
      inputs.bound = inputs.bound | (1 << semantic)
  return inputs


@wp.func
@device_generic
def leaf_rgba[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  worldid: int,
  instance_id: int,
  base: int,
  inputs: evaluate.BoundInputs,
) -> wp.vec4:
  """The color instance `instance_id` shows with base material row `base` (`tables.material_rgba`
  of the instance's color), its base color the bound one where `inputs` binds it."""
  rgba = batched(geo.instance_color, worldid, instance_id)
  if (inputs.bound & wp.static(evaluate.BOUND_BASE_COLOR)) != 0 and base >= 0:
    material = batched(geo.material_base_color, worldid, base)
    return tinted_rgba(
      geo.color_rule, rgba, wp.vec4(inputs.base_color[0], inputs.base_color[1], inputs.base_color[2], material[3])
    )
  return material_rgba(geo.color_rule, geo.material_base_color, worldid, base, rgba)


@wp.func
def _affine(m: wp.mat33, t: wp.vec3) -> wp.mat44:
  """The 4 x 4 affine map x -> m x + t."""
  return wp.mat44(
    m[0, 0], m[0, 1], m[0, 2], t[0],
    m[1, 0], m[1, 1], m[1, 2], t[1],
    m[2, 0], m[2, 1], m[2, 2], t[2],
    0.0, 0.0, 0.0, 1.0,
  )  # fmt: skip


@wp.func
def _camera_frame(pix: camera.Pixel) -> tuple[wp.mat44, wp.mat44]:
  """(world -> camera space with z forward, camera space -> window `projection`) of the render
  camera of `pix` (`ShadingPoint`): a perspective or orthographic window; a fisheye, f-theta or
  double-sphere lens projects through a perspective of its window."""
  rt = wp.transpose(pix.rot)
  flip = wp.mat33(rt[0, 0], rt[0, 1], rt[0, 2], rt[1, 0], rt[1, 1], rt[1, 2], -rt[2, 0], -rt[2, 1], -rt[2, 2])
  world_to_camera = _affine(flip, -(flip @ pix.pos))
  window = camera.frustum(pix)
  left, right, top, bottom = window[0], window[1], window[2], window[3]
  sx = wp.where(right != left, 1.0 / (right - left), 0.0)
  sy = wp.where(top != bottom, 1.0 / (top - bottom), 0.0)
  projection = wp.mat44(0.0)
  if pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC)):
    projection = wp.mat44(sx, 0.0, 0.0, -left * sx, 0.0, sy, 0.0, -bottom * sy, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)
  else:
    plane = camera.image_plane(pix.lens)
    projection = wp.mat44(
      plane * sx, 0.0, -left * sx, 0.0, 0.0, plane * sy, -bottom * sy, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
  return world_to_camera, projection


@wp.func
def mesh_generated_values(mats: LayeredMaterials, hit: Hit) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """The three source values of a mesh hit with a bound Generated span, in final face order."""
  mesh = mats.mesh_adr[hit.mesh_id]
  ids = mats.mesh_face[mesh.face + hit.face_id]
  start = mats.graph.mesh_generated_adr[hit.mesh_id]
  values = mats.graph.generated
  return values[start + ids[0]], values[start + ids[1]], values[start + ids[2]]


@wp.func
def generated_step(g0: wp.vec3, g1: wp.vec3, g2: wp.vec3, duv: wp.vec2) -> wp.vec3:
  """Unfiltered same-triangle Generated increment for the weights of corners 1 and 2."""
  du, dv = duv[0], duv[1]
  return du * g1 + dv * g2 - (du + dv) * g0


# shading_point(geo, mats, worldid, hit, point, direction, footprint, pix, ray_kind)
# -> ShadingPoint.
@specialize
def make_shading_point(f: Features):  # noqa: C901, PLR0915 (every coordinate the input nodes read)
  """The `ShadingPoint` of a (non-deformable) hit: its instance's source object frame (Object
  coordinates L^-1 (P - t): `object_linear`, `object_origin`), the mesh's source vertices or the
  primitive's box (Generated), the normals (the mesh's interpolated normal), the UV sets 0 and 1
  with their tangent frame and densities (the mesh's own sets: a mesh without a second set reads
  its first), the render camera of `pix` (Camera, Window) and the `RAY_*` bits `ray_kind`.

  `footprint`: the ray cone's width at the hit (`make_leaf_surface`): the derivatives to the next
  pixel are that width along the tangent frame (isotropic).
  """
  pose = instance_pose(compact=f.compact_poses, bound=f.bound)
  smooth_normal = make_smooth_normal(specular_aa=False)
  has_mesh = _MESH in f.shape_types or _SDF in f.shape_types
  has_primitive = any(t not in (_MESH, _SDF, _FLEX) for t in f.shape_types)
  primitive_uv = texture.make_primitive_uv(f.shape_types, f.bound)

  @wp.func
  @device_generic
  def shading_point[G: GeometryFields](  # noqa: C901, PLR0915 (every coordinate the input nodes read)
    geo: G,
    mats: LayeredMaterials,
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
    pix: camera.Pixel,
    ray_kind: wp.int32,
  ) -> ShadingPoint:
    iid = hit.instance_id
    gtype = geo.instance_type[iid]
    gpos, frame = pose(geo, worldid, iid)
    rot, rot_t, _scale, affine = evaluate.shape_frame(frame)
    normal_to_world = wp.transpose(rot_t)
    local = rot_t @ (point - gpos)  # the shape frame, world units
    sp = source_point(mats.graph, worldid, iid, point, gpos, frame)
    sp.incoming = -direction
    sp.ray_kind = ray_kind
    is_mesh = gtype == _MESH or gtype == _SDF
    on_triangle = is_mesh and hit.mesh_id >= 0 and hit.face_id >= 0
    if wp.static(has_mesh):
      if on_triangle:
        mesh = mats.mesh_adr[hit.mesh_id]
        if mesh.color >= 0:
          attr0, attr1, attr2 = _attribute_corners(mats, mesh.color, mesh.face + hit.face_id)
          sp.attribute = hit.bary_u * attr0 + hit.bary_v * attr1 + (1.0 - hit.bary_u - hit.bary_v) * attr2
      if on_triangle and hit.mesh_id < mats.graph.mesh_generated_adr.shape[0]:
        if mats.graph.mesh_generated_adr[hit.mesh_id] >= 0:
          g0, g1, g2 = mesh_generated_values(mats, hit)
          sp.generated = hit.bary_u * g0 + hit.bary_v * g1 + (1.0 - hit.bary_u - hit.bary_v) * g2
    if wp.static(has_primitive):
      if not is_mesh:
        lo, hi = world_aabb(gtype, wp.vec3(0.0), wp.identity(n=3, dtype=float), batched(geo.instance_size, worldid, iid))
        gs = wp.vec3(0.0)
        for k in range(3):
          half = 0.5 * (hi[k] - lo[k])
          if half == 0.0:
            half = 1.0
          elif half < 1.0e-5:
            half = 1.0e-5
          gs[k] = 0.5 / half
        sp.generated_primitive = True
        sp.generated_scale = gs
        sp.generated_offset = wp.vec3(0.5) - wp.cw_mul(0.5 * (lo + hi), gs)
        sp.generated = wp.cw_mul(sp.object_position, gs) + sp.generated_offset
    # Normals: the geometric one outward, the shading one on the viewer's side.
    _local_dir, local_normal, side = evaluate.facing_in_frame(rot, rot_t, affine, direction, hit.normal)
    sp.ng = wp.normalize(normal_to_world @ (local_normal * side))
    # A flat face's object-space normal: its unturned world normal through L's transpose (Cycles'
    # `object_inverse_normal_transform`).
    sp.object_normal = _safe_unit(wp.transpose(sp.object_linear) @ sp.ng)
    shading = local_normal
    if wp.static(has_mesh):
      if on_triangle:
        nadr = mats.mesh_adr[hit.mesh_id].normal
        if nadr >= 0:
          shading, _side, _lift, _curvature = smooth_normal(mats, hit, nadr, local_normal)
        # The tangent space's corners as authored, interpolated raw (Cycles' tangent space).
        if hit.mesh_id < mats.graph.mesh_tangent_adr.shape[0]:
          g = mats.graph
          b = wp.vec3(hit.bary_u, hit.bary_v, 1.0 - hit.bary_u - hit.bary_v)
          corner = 3 * hit.face_id
          if nadr >= 0 and hit.mesh_id < g.mesh_undisplaced_adr.shape[0]:
            uadr = g.mesh_undisplaced_adr[hit.mesh_id]
            if uadr >= 0:
              c = uadr + corner
              u0, u1, u2 = g.corner_undisplaced[c], g.corner_undisplaced[c + 1], g.corner_undisplaced[c + 2]
              sp.undisplaced_normal = u0 * b[0] + u1 * b[1] + u2 * b[2]
              # A declared layer can carry a zero row for a triangle without an original base.
              zero = wp.vec3(0.0)
              sp.has_undisplaced_normal = not (u0 == zero and u1 == zero and u2 == zero)
          oadr = g.mesh_object_normal_adr[hit.mesh_id]
          if nadr >= 0 and oadr >= 0:
            c = oadr + corner
            sp.object_normal = (
              g.corner_object_normal[c] * b[0] + g.corner_object_normal[c + 1] * b[1] + g.corner_object_normal[c + 2] * b[2]
            )
          tadr = g.mesh_tangent_adr[hit.mesh_id]
          if tadr[0] >= 0:
            c = tadr[0] + corner
            sp.tangent0 = g.corner_tangent[c] * b[0] + g.corner_tangent[c + 1] * b[1] + g.corner_tangent[c + 2] * b[2]
          if tadr[1] >= 0:
            c = tadr[1] + corner
            sp.tangent1 = g.corner_tangent[c] * b[0] + g.corner_tangent[c + 1] * b[1] + g.corner_tangent[c + 2] * b[2]
    n = wp.normalize(normal_to_world @ shading)
    sp.n = n
    # UV sets and the tangent frame (dp/du, dp/dv of set 0).
    tangent = wp.vec3(0.0)
    bitangent = wp.vec3(0.0)
    if wp.static(has_mesh):
      if on_triangle:
        mesh = mats.mesh_adr[hit.mesh_id]
        own = wp.vec2i(wp.static(UV_MESH), 0)
        has0, a0, b0, c0 = texture.triangle_uvs(
          mats.mesh_facetexcoord, mats.mesh_texcoord, mesh, own, uv_xform(0.0), hit.face_id
        )
        if has0:
          uv, t, b, _density = texture.mesh_triangle_frame(
            mats.mesh_vert, mats.mesh_face, mesh, hit.face_id, hit.bary_u, hit.bary_v, a0, b0, c0, wp.vec2(1.0)
          )
          sp.uv0 = uv
          sp.uv1 = uv
          tangent = rot @ t
          bitangent = rot @ b
        if hit.mesh_id < mats.mesh_uv_second.shape[0]:
          second = mats.mesh_uv_second[hit.mesh_id]
          if second[0] != wp.static(UV_MESH):
            # Graph inputs read the mesh's authored UV1 without a material transform.
            has1, a1, b1, c1 = texture.triangle_uvs(
              mats.mesh_facetexcoord, mats.mesh_texcoord, mesh, second, uv_xform(1.0, 0.0, 0.0, 0.0, 1.0, 0.0), hit.face_id
            )
            if has1:
              uv, _t1, _b1, _density1 = texture.mesh_triangle_frame(
                mats.mesh_vert, mats.mesh_face, mesh, hit.face_id, hit.bary_u, hit.bary_v, a1, b1, c1, wp.vec2(1.0)
              )
              sp.uv1 = uv
    if wp.static(has_primitive):
      if not is_mesh:
        size = batched(geo.instance_size, worldid, iid)
        t1, t2 = texture.orthonormal_basis(local_normal)
        uv_raw, rep, offset, grad_u, grad_v = primitive_uv(mats.bits, gtype, local, local_normal, size, wp.vec2(1.0), False)
        du = grad_u * rep[0]
        dv = grad_v * rep[1]
        t, b, _density = texture.frame_from_uv_jacobian(
          t1, t2, wp.vec2(wp.dot(du, t1), wp.dot(du, t2)), wp.vec2(wp.dot(dv, t1), wp.dot(dv, t2))
        )
        sp.uv0 = wp.cw_mul(uv_raw, rep) + offset
        sp.uv1 = sp.uv0
        tangent = rot @ t
        bitangent = rot @ b
    # The shading frame: dp/du made orthogonal to N, dp/dv keeping its side.
    tangent = tangent - n * wp.dot(n, tangent)
    if wp.length_sq(tangent) > 1.0e-20:
      tangent = wp.normalize(tangent)
      sign = wp.where(wp.dot(wp.cross(n, tangent), bitangent) < 0.0, -1.0, 1.0)
      bitangent = wp.cross(n, tangent) * sign
    else:
      tangent, bitangent = texture.orthonormal_basis(n)
    sp.tangent = tangent
    sp.bitangent = bitangent
    sp.dpdx = tangent * footprint
    sp.dpdy = bitangent * footprint
    # The render camera.
    world_to_camera, projection = _camera_frame(pix)
    sp.world_to_camera = world_to_camera
    sp.projection = projection
    cam, win = project_window(world_to_camera, projection, point)
    sp.camera = cam
    sp.window = win
    sp.resolution = wp.vec2(float(pix.width), float(pix.height))
    pinhole = (
      pix.lens.projection == wp.static(int(ProjectionType.PERSPECTIVE))
      or pix.lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
    ) and wp.length_sq(pix.distortion) == 0.0
    if not pinhole:
      img, _ok = camera.project(pix, camera.frustum(pix), wp.transpose(pix.rot) @ (point - pix.pos))
      sp.window = wp.vec3(img[0] / float(pix.width), 1.0 - img[1] / float(pix.height), 0.0)
    if mats.graph.value_bump != 0:
      sp = _value_bump_frame(mats, hit, sp, frame, footprint)
    return sp

  return shading_point


@wp.func
def _attribute_corners(mats: LayeredMaterials, addr: int, face: int) -> tuple[wp.vec4, wp.vec4, wp.vec4]:
  ids = mats.mesh_facecolor[face]
  if ids[0] < 0 or ids[1] < 0 or ids[2] < 0:
    return wp.vec4(0.0), wp.vec4(0.0), wp.vec4(0.0)
  return mats.mesh_color[addr + ids[0]], mats.mesh_color[addr + ids[1]], mats.mesh_color[addr + ids[2]]


@wp.func
def _uv_step(a: wp.vec2, b: wp.vec2, c: wp.vec2, step: wp.vec2) -> wp.vec2:
  return (b - a) * step[0] + (c - a) * step[1]


@wp.func
def _offset_height_point(
  mats: LayeredMaterials, hit: Hit, ctx: ShadingPoint, frame: wp.mat33, side: float, dp: wp.vec3,
) -> ShadingPoint:
  """The same triangle at a bump offset. A bump does not cast rays or switch triangles."""
  if hit.mesh_id < 0 or hit.face_id < 0:
    return moved(ctx, dp, wp.vec2(0.0), wp.vec2(0.0))
  mesh = mats.mesh_adr[hit.mesh_id]
  ids = mats.mesh_face[mesh.face + hit.face_id]
  p0 = mats.mesh_vert[mesh.vert + ids[0]]
  e1 = frame @ (mats.mesh_vert[mesh.vert + ids[1]] - p0)
  e2 = frame @ (mats.mesh_vert[mesh.vert + ids[2]] - p0)
  step = bump.barycentric_step(side * e1, side * e2, ctx.ng, dp)
  has0, a0, b0, c0 = texture.triangle_uvs(
    mats.mesh_facetexcoord, mats.mesh_texcoord, mesh, wp.vec2i(wp.static(UV_MESH), 0), uv_xform(0.0), hit.face_id,
  )
  uv0 = wp.vec2(0.0)
  if has0:
    uv0 = _uv_step(a0, b0, c0, step)
  uv1 = uv0
  if hit.mesh_id < mats.mesh_uv_second.shape[0]:
    uvset = mats.mesh_uv_second[hit.mesh_id]
    if uvset[0] != wp.static(UV_MESH):
      has1, a1, b1, c1 = texture.triangle_uvs(
        mats.mesh_facetexcoord, mats.mesh_texcoord, mesh, uvset, uv_xform(0.0), hit.face_id,
      )
      if has1:
        uv1 = _uv_step(a1, b1, c1, step)
  shifted = moved(ctx, dp, uv0, uv1)
  if mesh.color >= 0:
    a, b, c = _attribute_corners(mats, mesh.color, mesh.face + hit.face_id)
    shifted.attribute = ctx.attribute + (b - a) * step[0] + (c - a) * step[1]
  if hit.mesh_id < mats.graph.mesh_generated_adr.shape[0] and mats.graph.mesh_generated_adr[hit.mesh_id] >= 0:
    g0, g1, g2 = mesh_generated_values(mats, hit)
    shifted.generated = ctx.generated + generated_step(g0, g1, g2, step)
  return shifted


@wp.func
def _value_bump_frame(
  mats: LayeredMaterials, hit: Hit, ctx: ShadingPoint, frame: wp.mat33, footprint: float,
) -> ShadingPoint:
  """Prepare reusable coordinate differentials for Bump expressions shared by graph values."""
  dx, dy, side = bump.compact_frame(ctx.ng, ctx.incoming, footprint)
  sx = _offset_height_point(mats, hit, ctx, frame, side, dx)
  sy = _offset_height_point(mats, hit, ctx, frame, side, dy)
  out = ctx
  out.bump_dx = dx
  out.bump_dy = dy
  u0x, u0y = sx.uv0 - ctx.uv0, sy.uv0 - ctx.uv0
  u1x, u1y = sx.uv1 - ctx.uv1, sy.uv1 - ctx.uv1
  out.bump_uv0 = wp.vec4(u0x[0], u0x[1], u0y[0], u0y[1])
  out.bump_uv1 = wp.vec4(u1x[0], u1x[1], u1y[0], u1y[1])
  out.bump_generated_dx = sx.generated - ctx.generated
  out.bump_generated_dy = sy.generated - ctx.generated
  out.bump_attribute_dx = sx.attribute - ctx.attribute
  out.bump_attribute_dy = sy.attribute - ctx.attribute
  return out


@wp.func
def _bump_normal(
  mats: LayeredMaterials, hit: Hit, ctx: ShadingPoint, frame: wp.mat33, footprint: float,
  leaf: int, lane: int, scratch: wp.array3d[wp.vec4], bound: int,
) -> wp.vec3:
  """Evaluate Height at the hit and its x/y neighbours without disturbing the centre bindings."""
  g = mats.graph
  normal = ctx.n
  if bound & wp.static(1 << int(Binding.INPUT_NORMAL)):
    normal = _v3(read_binding(g, leaf, wp.static(int(Binding.INPUT_NORMAL)), lane, scratch))
  if not (bound & wp.static(1 << int(Binding.HEIGHT))):
    return normal
  strength, distance, width = 1.0, 0.1, 0.1
  if bound & wp.static(1 << int(Binding.STRENGTH)):
    strength = wp.max(0.0, read_binding(g, leaf, wp.static(int(Binding.STRENGTH)), lane, scratch)[0])
  if bound & wp.static(1 << int(Binding.DISTANCE)):
    distance = read_binding(g, leaf, wp.static(int(Binding.DISTANCE)), lane, scratch)[0]
  if bound & wp.static(1 << int(Binding.FILTER_WIDTH)):
    width = read_binding(g, leaf, wp.static(int(Binding.FILTER_WIDTH)), lane, scratch)[0]
  if strength == 0.0 or distance == 0.0 or footprint <= 0.0:
    return normal
  if read_binding(g, leaf, wp.static(int(Binding.INVERT)), lane, scratch)[0] != 0.0:
    distance = -distance
  dx, dy, side = bump.compact_frame(ctx.ng, ctx.incoming, footprint)
  hc = read_binding(g, leaf, wp.static(int(Binding.HEIGHT)), lane, scratch)[0]
  sx = _offset_height_point(mats, hit, ctx, frame, side, dx * width)
  sy = _offset_height_point(mats, hit, ctx, frame, side, dy * width)
  hx = eval_height(g, leaf, sx, lane, scratch)
  hy = eval_height(g, leaf, sy, lane, scratch)
  return _perturb_point(ctx, normal, dx, dy, hx - hc, hy - hc, width, distance, strength,
                        read_binding(g, leaf, wp.static(int(Binding.OBJECT_SPACE)), lane, scratch)[0] != 0.0)


# leaf_surface(geo, mats, worldid, hit, point, direction, footprint, mat_id, ordinal, ctx, lane,
# scratch) -> (leaf row, base material row, weight, surface, shading normal).
@specialize
def make_leaf_surface(f: Features, *, authored_normals: bool = False):
  """leaf_surface(geo, mats, worldid, hit, point, direction, footprint, mat_id, ordinal, ctx,
  lane, scratch) -> (leaf row, base material row, weight, Surface, shading normal): leaf `ordinal`
  of root material `mat_id` at a hit, `eval_graph` having run at `ctx` (`mats`: a
  `LayeredMaterials`, its `graph`; `scratch`: its `graph_scratch`). The surface is `evaluate`'s of
  the leaf's base material row and the instance's color, the leaf's bound values over its inputs
  (`bound_inputs`); a material without surface leaves is its own leaf (`graph_leaf`), shaded as
  `make_eval_surface(f)` shades it. The first seven arguments are `make_eval_surface(f)`'s.
  """
  surface_at = evaluate.make_surface_at(f, graph_inputs=True, authored_normals=authored_normals)
  pose = instance_pose(compact=f.compact_poses, bound=f.bound)
  flex = _FLEX in f.shape_types  # deformables (their hits: `FLEX_HIT`, no graph: `begin_hit`)
  flex_surface = evaluate.make_flex_surface(f)
  gate = toggles.bound_on(f.bound)  # the deformables bit

  @wp.func
  @device_generic
  def leaf_surface[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    # In:
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
    mat_id: wp.int32,
    ordinal: wp.int32,
    ctx: ShadingPoint,
    lane: wp.int32,
    scratch: wp.array3d[wp.vec4],
  ) -> tuple[wp.int32, wp.int32, wp.float32, Surface, wp.vec3]:
    """(leaf row, base material row, weight, surface, shading normal) of leaf `ordinal`."""
    if wp.static(flex):
      if gate(geo.bits, wp.static(toggles.FLEX)) and hit.instance_id == wp.static(FLEX_HIT):
        flex_hit, flex_normal = flex_surface(geo, mats, worldid, hit, point, direction, footprint)
        return -1, -1, 1.0, flex_hit, flex_normal
    leaf, base, w = graph_leaf(mats.graph, mat_id, ordinal, lane, scratch)
    inputs = bound_inputs(mats.graph, leaf, lane, scratch)
    if inputs.bound & wp.static((1 << int(Binding.HEIGHT)) | (1 << int(Binding.INPUT_NORMAL))):
      _pos, frame = pose(geo, worldid, hit.instance_id)
      inputs.normal = _bump_normal(mats, hit, ctx, frame, footprint, leaf, lane, scratch, inputs.bound)
      inputs.bound = inputs.bound | wp.static(evaluate.BOUND_NORMAL)
    rgba = leaf_rgba(geo, worldid, hit.instance_id, base, inputs)
    surface, normal = surface_at(geo, mats, worldid, hit, point, direction, footprint, base, rgba, leaf < 0, inputs)
    return leaf, base, w, surface, normal

  return leaf_surface


@wp.func
def lane_of(index: wp.int64, scratch: wp.array3d[wp.vec4]) -> wp.int32:
  """The scratch lane of launch slot `index`: its residue modulo the block width (`scratch`'s last
  axis). Distinct for the slots running together while one launch spans at most one block width
  of consecutive slots (the dispatch splits launches so)."""
  return wp.int32(index % wp.int64(wp.max(scratch.shape[2], 1)))


@wp.func
@device_generic
def hit_material[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  worldid: wp.int32,
  hit: Hit,
) -> wp.int32:
  """The material row instance hit `hit` shows (`tables.material_id`), -1 for none or a
  deformable."""
  if hit.instance_id < 0:
    return -1
  return material_id(geo.instance_material, geo.material_base_color.shape[1], worldid, hit.instance_id)


# begin_hit(geo, mats, cams, out, worldid, hit, point, direction, footprint, camid, ray_kind, lane)
# -> (root material row, leaf count, ShadingPoint).
@specialize
def make_begin_hit(f: Features):
  """begin_hit(geo, mats, cams, out, worldid, hit, point, direction, footprint, camid, ray_kind,
  lane) -> (root material row, leaf count, ShadingPoint): the material the hit instance shows
  (`hit_material`), its graph run at the hit when it has one (`eval_graph` in lane `lane` of
  `mats.graph_scratch`), and the leaves `make_leaf_surface(f)` then shades in ordinal order (1 for
  a material without surface leaves). `geo`, `mats`, `worldid`, `hit`, `point`, `direction` and
  `footprint` are `make_eval_surface(f)`'s; Camera and Window are the hit point's in render camera
  `camid` of the world as the frame places it, whatever ray reached it (no pixel's jitter or
  rolling shutter: Cycles' `tex_coord.h`); `ray_kind` is the `RAY_*` bits of the ray.
  A ray other than a shadow ray reads the occlusion its pass wrote for the lane (`mats.graph_occlusion`).
  """
  shading_point = make_shading_point(f)

  @wp.func
  @device_generic
  def begin_hit[G: GeometryFields, C: CameraFields, O: OutputCore](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    cams: C,
    out: O,
    # In:
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
    camid: wp.int32,
    ray_kind: wp.int32,
    lane: wp.int32,
  ) -> tuple[wp.int32, wp.int32, ShadingPoint]:
    """(root material row, leaf count, shading point) of a hit."""
    if mats.graph.source_rejected.shape[0] != 0 and mats.graph.source_rejected[0] != 0:
      return -1, 0, ShadingPoint()
    mat_id = hit_material(geo, worldid, hit)
    ctx = ShadingPoint()
    if has_graph(mats.graph, mat_id):
      cam = camera.pixel_at(cams, out, True, worldid, camid, 0, 0)
      ctx = shading_point(geo, mats, worldid, hit, point, direction, footprint, cam, ray_kind)
      if lane < mats.graph_occlusion.shape[0] and (ray_kind & wp.static(RAY_SHADOW)) == 0:
        ctx.occlusion = mats.graph_occlusion[lane]
      eval_graph(mats.graph, mat_id, ctx, lane, mats.graph_scratch)
    return mat_id, leaf_count(mats.graph, mat_id), ctx

  return begin_hit


@wp.struct
class LeafAovs:
  """The surface outputs of a hit's leaves, summed by weight (`add_leaf_aovs`,
  `leaf_aov_values`)."""

  base_color: wp.vec3
  normal: wp.vec3
  roughness: wp.float32
  metallic: wp.float32
  emission: wp.vec3
  weight: wp.float32


@wp.func
def add_leaf_aovs(
  acc: LeafAovs, w: float, base_color: wp.vec3, normal: wp.vec3, roughness: float, metallic: float, emission: wp.vec3
) -> LeafAovs:
  """`acc` with a leaf of weight `w` added."""
  out = acc
  out.base_color = acc.base_color + base_color * w
  out.normal = acc.normal + normal * w
  out.roughness = acc.roughness + roughness * w
  out.metallic = acc.metallic + metallic * w
  out.emission = acc.emission + emission * w
  out.weight = acc.weight + w
  return out


@wp.func
def leaf_aov_values(acc: LeafAovs) -> tuple[wp.vec3, wp.vec3, float, float, wp.vec3]:
  """(base color, normal, roughness, metallic, emission) of a hit's leaves: the colors summed by
  weight (an Add's two sides both count), the normal the unit weighted sum, roughness and
  metallic the weighted mean."""
  inv = wp.where(acc.weight > 0.0, 1.0 / acc.weight, 0.0)
  n = acc.normal
  if wp.length_sq(n) > 0.0:
    n = wp.normalize(n)
  return acc.base_color, n, acc.roughness * inv, acc.metallic * inv, acc.emission


# leaf_aovs(geo, mats, worldid, hit, point, direction, footprint, mat_id, nleaf, ctx, lane,
# exposure, relative, dfg_lut, coated) -> (base color, normal, roughness, metallic, emission).
@specialize
def make_leaf_aovs(f: Features):
  """leaf_aovs(geo, mats, worldid, hit, point, direction, footprint, mat_id, nleaf, ctx, lane,
  exposure, relative, dfg_lut, coated) -> (base color, normal, roughness, metallic, emission): the
  surface outputs of the `nleaf` leaves of root `mat_id` at a hit (`begin_hit` having run at
  `ctx`), summed by weight (`leaf_aov_values`); the emission is each leaf's `Surface.emissive`
  (`coated`: under its coat, `surface.coat_emission` of its lobes on `dfg_lut`) as
  `tables.emission_radiance` gives it for the world's `exposure` and `Params.relative_emission`
  `relative`."""
  leaf_surface = make_leaf_surface(f)
  relative_emission = make_relative_emission(f)
  shading_lobes = lobes_of(f)

  @wp.func
  @device_generic
  def leaf_aovs[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    # In:
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
    mat_id: wp.int32,
    nleaf: wp.int32,
    ctx: ShadingPoint,
    lane: wp.int32,
    exposure: wp.float32,
    relative: wp.int32,
    dfg_lut: wp.Texture2D,
    coated: bool,
  ) -> tuple[wp.vec3, wp.vec3, wp.float32, wp.float32, wp.vec3]:
    """(base color, normal, roughness, metallic, emission) of a hit's leaves."""
    acc = LeafAovs()
    for ordinal in range(nleaf):
      _leaf, _base, w, surface, normal = leaf_surface(
        geo, mats, worldid, hit, point, direction, footprint, mat_id, ordinal, ctx, lane, mats.graph_scratch
      )
      if w > 0.0:
        emissive = surface.emissive
        if coated:
          lobes = shading_lobes(dfg_lut, surface, wp.max(wp.dot(normal, -direction), 1.0e-4))
          if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
            emissive = coat_emission(lobes, emissive)
        emission = emission_radiance(emissive, exposure, relative_emission(relative, surface))
        acc = add_leaf_aovs(acc, w, surface.base_color, normal, surface.perceptual_roughness, surface.metallic, emission)
    return leaf_aov_values(acc)

  return leaf_aovs
