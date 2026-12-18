"""The texture frame of a hit: UV, tangent frame and UV density, from a mesh triangle's UVs or a
primitive's analytic mapping (`texture.make_primitive_uv`), and the material's maps there
(`make_apply_maps`: the frame, then `uv_maps.make_uv_maps`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Final, cast

import warp as wp

from raywarp._base.types import UV_MESH, MeshAdr, TexRole, uv_xform
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import Cutout, GeometryFields, Hit, LiveUvCutout
from raywarp.core.kernels.abi.tables import batched, table_row
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials import maps, texture
from raywarp.core.shade.materials.material import MaterialTables, Surface
from raywarp.core.shade.materials.uv_maps import make_taps, make_uv_maps

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_ROLE_RGB: Final = int(TexRole.RGB)
_ROLE_RGBA: Final = int(TexRole.RGBA)
# Maximum UV sets per mesh supported by `role_uv_bits` (2 bits per role -> sets 0..3).
MAX_UV_SETS: Final = 4


def pack_role_uv_bits(role_sets: Mapping[int | TexRole, int]) -> int:
  """Packs per-role UV set indices (0..3) into a 32-bit `role_uv_bits` mask (2 bits per role)."""
  bits = 0
  for role, uv_set in role_sets.items():
    r = int(role)
    s = uv_set
    if not (0 <= r < 16):
      raise ValueError(f"TexRole index out of range [0, 16): {r}")
    if not (0 <= s < MAX_UV_SETS):
      raise ValueError(f"UV set index out of range [0, {MAX_UV_SETS}): {s}")
    bits = (bits & ~(3 << (2 * r))) | (s << (2 * r))
  return bits


@wp.func(inline=True)
def role_uv_set(
  # In:
  role_uv_bits: wp.uint32,
  role: int,
) -> int:
  """Extracts the 2-bit UV set index (0..3) assigned to `TexRole` `role` in `role_uv_bits`."""
  if role < 0 or role >= 16:
    return 0
  return int((role_uv_bits >> wp.uint32(2 * role)) & wp.uint32(3))


@wp.func
def extra_uv_address(
  # Model:
  mesh_adr: wp.array1d[MeshAdr],
  mesh_uv_extra: wp.array1d[wp.vec2i],
  # In:
  mesh_id: int,
  uv_set: int,
) -> wp.vec2i:
  """Resolves `(texcoord_adr, face_row_adr)` for UV set `uv_set` in `0..3` of mesh `mesh_id`.

  Set 0 reads `mesh_adr[mesh_id]`; sets 1..3 read packed 3-per-mesh rows in `mesh_uv_extra`
  (`3 * mesh_id + (uv_set - 1)`) when packed for multi-UV (`shape[0] >= 3 * nmesh`), or the
  legacy 1-per-mesh `mesh_uv_second[mesh_id]` for set 1. Missing sets fall back to set 0.
  """
  mesh = mesh_adr[mesh_id]
  base = wp.vec2i(mesh.texcoord, mesh.face)
  if uv_set <= 0 or uv_set >= wp.static(MAX_UV_SETS):
    return base
  nmesh = mesh_adr.shape[0]
  if mesh_uv_extra.shape[0] >= 3 * nmesh:
    row = mesh_uv_extra[3 * mesh_id + (uv_set - 1)]
    if row[0] != wp.static(UV_MESH) and row[0] >= 0:
      return row
    return base
  if uv_set == 1 and mesh_id < mesh_uv_extra.shape[0]:
    row = mesh_uv_extra[mesh_id]
    if row[0] != wp.static(UV_MESH) and row[0] >= 0:
      return row
  return base


@wp.func
def mesh_uv_for_set(
  # Model:
  mesh_adr: wp.array1d[MeshAdr],
  mesh_uv_extra: wp.array1d[wp.vec2i],
  mesh_facetexcoord: wp.array1d[wp.vec3i],
  mesh_texcoord: wp.array1d[wp.vec2s],
  mesh_vert: wp.array1d[wp.vec3],
  mesh_face: wp.array1d[wp.vec3i],
  # In:
  hit: Hit,
  uv_set: int,
  repeat: wp.vec2,
) -> tuple[bool, wp.vec2, wp.vec3, wp.vec3, float]:
  """Evaluates `(has_uv, uv, tangent, bitangent, uv_per_length)` for mesh UV set `uv_set` (0..3)."""
  mesh = mesh_adr[hit.mesh_id]
  adr = extra_uv_address(mesh_adr, mesh_uv_extra, hit.mesh_id, uv_set)
  ident = uv_xform(1.0, 0.0, 0.0, 0.0, 1.0, 0.0)
  has_uv, uv0, uv1, uv2 = texture.triangle_uvs(mesh_facetexcoord, mesh_texcoord, mesh, adr, ident, hit.face_id)
  if not has_uv:
    return False, wp.vec2(0.0), wp.vec3(0.0), wp.vec3(0.0), 0.0
  uv, tangent, bitangent, uv_per_length = texture.mesh_triangle_frame(
    mesh_vert, mesh_face, mesh, hit.face_id, hit.bary_u, hit.bary_v, uv0, uv1, uv2, repeat
  )
  return True, uv, tangent, bitangent, uv_per_length


@wp.func
@device_generic
def role_uv_frame[M: MaterialTables](
  # Model:
  mats: M,
  # In:
  hit: Hit,
  role_uv_bits: wp.uint32,
  role: int,
  repeat: wp.vec2,
  base_uv: wp.vec2,
  base_tangent: wp.vec3,
  base_bitangent: wp.vec3,
  base_density: float,
  scale: float,
) -> tuple[wp.vec2, wp.vec3, wp.vec3, float]:
  """Returns the `(uv, tangent, bitangent, uv_per_length)` for `TexRole` `role`, reading its
  independent UV set (0..3) from `role_uv_bits` when non-zero; otherwise returns the base frame
  with zero extra mesh lookups."""
  uv_set = role_uv_set(role_uv_bits, role)
  if uv_set == 0 or hit.mesh_id < 0 or hit.face_id < 0:
    return base_uv, base_tangent, base_bitangent, base_density
  has_uv, uv, tangent, bitangent, density = mesh_uv_for_set(
    mats.mesh_adr,
    mats.mesh_uv_second,
    mats.mesh_facetexcoord,
    mats.mesh_texcoord,
    mats.mesh_vert,
    mats.mesh_face,
    hit,
    uv_set,
    repeat,
  )
  if not has_uv:
    return base_uv, base_tangent, base_bitangent, base_density
  return uv, tangent * scale, bitangent * scale, density / scale


# A paired accessor: used only when both the factory and geometry carrier select live UVs.
type UvAddress = Callable[[Cutout | LiveUvCutout | MaterialTables, int, int], tuple[wp.vec2i, uv_xform]]


@wp.func(inline=True)
@device_generic
def _live_uv_address[C: LiveUvCutout | MaterialTables](
  # Model:
  cut: C,
  # In:
  mesh_id: int,
  mat_id: int,
) -> tuple[wp.vec2i, uv_xform]:
  """(texcoord address, corner row address) of mesh `mesh_id`'s UV set selected by material
  `mat_id`'s live UV mapping (its second set where the mesh has one), and the mapping's
  transform."""
  mapping = cut.material_uv_mapping[mat_id]
  mesh = cut.mesh_adr[mesh_id]
  adr = wp.vec2i(mesh.texcoord, mesh.face)
  if mapping.uv_set == 1:
    second = cut.mesh_uv_second[mesh_id]
    if second[0] != wp.static(UV_MESH):
      adr = second
  return adr, mapping.xform


def live_uv_address() -> UvAddress:
  """Accessor narrowed by the same static flag that selects LiveUvCutout at launch (an OptiX shaded
  build's alpha-test tables are its material carrier, which holds the live-UV tables too)."""
  return cast(UvAddress, _live_uv_address)


@specialize
def make_mesh_uv_frame(*, uv_maps: bool, live_uv: bool, bound: int):
  """The UV, tangent frame and density of a mesh hit using its selected material.

  `uv_maps`: Features.uv_maps (the instance's own UVs; `bound`, Features.bound: read with the maps
  class bit); `live_uv`: Features.live_material_uv (the selected material's live UV mapping, in
  its place where the word's bit has it, `toggles.MAP_LIVE_UV`).
  """
  address = live_uv_address()
  gate = toggles.bound_on(bound)
  field = toggles.bound_on(bound, high=True)  # the field bits (`toggles.MAP_UV_SETS`, `MAP_LIVE_UV`)

  @wp.func
  @device_generic
  def mesh_uv_frame[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    # In:
    hit: Hit,
    mat_id: int,
    repeat: wp.vec2,
  ) -> tuple[bool, wp.vec2, wp.vec3, wp.vec3, float]:
    """The texture frame of a mesh triangle hit, in the shape frame."""
    # The corner UVs: the instance's UV set and transform (uv_maps), else the mesh's.
    adr = wp.vec2i(wp.static(UV_MESH), 0)
    m = uv_xform(0.0)
    live = bool(False)
    if wp.static(live_uv):
      live = field(geo.bits2, wp.static(toggles.MAP_LIVE_UV))
      if live:
        adr, m = address(geo.cut, hit.mesh_id, mat_id)
    if wp.static(uv_maps):
      if not live and gate(mats.bits, wp.static(toggles.CLASS_MAPS)) and field(geo.bits2, wp.static(toggles.MAP_UV_SETS)):
        own = geo.mesh_instance[hit.instance_id]
        adr = own.texcoord
        m = own.uv_xform
    mesh = mats.mesh_adr[hit.mesh_id]
    has_uv, uv0, uv1, uv2 = texture.triangle_uvs(mats.mesh_facetexcoord, mats.mesh_texcoord, mesh, adr, m, hit.face_id)
    if not has_uv:
      return False, wp.vec2(0.0), wp.vec3(0.0), wp.vec3(0.0), 0.0
    uv, tangent, bitangent, uv_per_length = texture.mesh_triangle_frame(
      mats.mesh_vert, mats.mesh_face, mesh, hit.face_id, hit.bary_u, hit.bary_v, uv0, uv1, uv2, repeat
    )
    return True, uv, tangent, bitangent, uv_per_length

  return mesh_uv_frame


@wp.func
def world_projected(
  # In:
  m: uv_xform,
) -> bool:
  """Whether `material.uv_world` row `m` is a world projection (zeros: mesh UVs)."""
  return m[0, 0] != 0.0 or m[0, 1] != 0.0 or m[1, 0] != 0.0 or m[1, 1] != 0.0


@wp.func
def world_uv_frame(
  # In:
  m: uv_xform,
  point: wp.vec3,
  normal: wp.vec3,
  gmat_t: wp.mat33,
) -> tuple[wp.vec2, wp.vec3, wp.vec3, float]:
  """(uv, tangent, bitangent, uv_per_length) of a world-projected material (`material.uv_world`
  `m`): the world `point` on the plane of the dominant axis of the geometric `normal` (y, z /
  x, z / x, y for an x- / y- / z-facing point; Unreal's world-aligned projection with a hard
  blend), through `m`. The frame (dp/du, dp/dv) is returned in the shape frame (`gmat_t`)."""
  a = wp.abs(normal)
  e0 = wp.vec3(1.0, 0.0, 0.0)
  e1 = wp.vec3(0.0, 1.0, 0.0)
  if a[0] >= a[1] and a[0] >= a[2]:
    e0 = wp.vec3(0.0, 1.0, 0.0)
    e1 = wp.vec3(0.0, 0.0, 1.0)
  elif a[1] >= a[2]:
    e1 = wp.vec3(0.0, 0.0, 1.0)
  q = wp.vec2(wp.dot(point, e0), wp.dot(point, e1))
  uv = wp.vec2(m[0, 0] * q[0] + m[0, 1] * q[1] + m[0, 2], m[1, 0] * q[0] + m[1, 1] * q[1] + m[1, 2])
  det = m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]
  if wp.abs(det) < 1.0e-20:
    return uv, wp.vec3(0.0), wp.vec3(0.0), 0.0
  # dq / d(uv) = M^-1: the world directions of +u and +v on the plane.
  tangent = (e0 * m[1, 1] - e1 * m[1, 0]) / det
  bitangent = (e1 * m[0, 0] - e0 * m[0, 1]) / det
  return uv, gmat_t @ tangent, gmat_t @ bitangent, wp.sqrt(wp.abs(det))


@wp.func
def triplanar_weights(
  # In:
  world_normal: wp.vec3,
  sharpness: float,
) -> wp.vec3:
  """Normalized smooth triplanar blend weights `|n|^sharpness / sum(|n|^sharpness)`."""
  s = wp.max(sharpness, 0.5)
  ax = wp.pow(wp.max(wp.abs(world_normal[0]), 1.0e-5), s)
  ay = wp.pow(wp.max(wp.abs(world_normal[1]), 1.0e-5), s)
  az = wp.pow(wp.max(wp.abs(world_normal[2]), 1.0e-5), s)
  inv = 1.0 / wp.max(ax + ay + az, 1.0e-8)
  return wp.vec3(ax * inv, ay * inv, az * inv)


@wp.func
def triplanar_uvs(
  # In:
  world_pos: wp.vec3,
  scale: float,
) -> tuple[wp.vec2, wp.vec2, wp.vec2]:
  """World-space projection UVs `(uv_x, uv_y, uv_z)` for the X, Y, Z triplanar axes."""
  p = world_pos * scale
  return wp.vec2(p[1], p[2]), wp.vec2(p[0], p[2]), wp.vec2(p[0], p[1])


@wp.func
def triplanar_sample_3tap(
  # Model:
  tex: wp.Texture2D,
  # In:
  layout: int,
  world_pos: wp.vec3,
  world_normal: wp.vec3,
  scale: float,
  sharpness: float,
  lod: float,
) -> wp.vec4:
  """Smooth 3-tap world-space triplanar texture sample weighted by `triplanar_weights`."""
  w = triplanar_weights(world_normal, sharpness)
  uv_x, uv_y, uv_z = triplanar_uvs(world_pos, scale)
  cx = texture.sample_layout(tex, layout, uv_x, lod)
  cy = texture.sample_layout(tex, layout, uv_y, lod)
  cz = texture.sample_layout(tex, layout, uv_z, lod)
  return cx * w[0] + cy * w[1] + cz * w[2]


@wp.func
def triplanar_whiteout_normal(
  # Model:
  tex: wp.Texture2D,
  # In:
  layout: int,
  world_pos: wp.vec3,
  world_normal: wp.vec3,
  scale: float,
  sharpness: float,
  lod: float,
) -> wp.vec3:
  """Smooth 3-tap Whiteout triplanar normal map blending (Golus 2017): perturbs `world_normal`
  across X, Y and Z projections without tangent-space seams."""
  w = triplanar_weights(world_normal, sharpness)
  uv_x, uv_y, uv_z = triplanar_uvs(world_pos, scale)
  tx = texture.sample_layout(tex, layout, uv_x, lod)
  ty = texture.sample_layout(tex, layout, uv_y, lod)
  tz = texture.sample_layout(tex, layout, uv_z, lod)
  nx = wp.vec3(tx[0], tx[1], tx[2]) * 2.0 - wp.vec3(1.0)
  ny = wp.vec3(ty[0], ty[1], ty[2]) * 2.0 - wp.vec3(1.0)
  nz = wp.vec3(tz[0], tz[1], tz[2]) * 2.0 - wp.vec3(1.0)
  # Whiteout swizzle into world axes, preserving sign along each projection axis.
  wn_x = wp.vec3(wp.abs(nx[2]) * world_normal[0], nx[0] + world_normal[1], nx[1] + world_normal[2])
  wn_y = wp.vec3(ny[0] + world_normal[0], wp.abs(ny[2]) * world_normal[1], ny[1] + world_normal[2])
  wn_z = wp.vec3(nz[0] + world_normal[0], nz[1] + world_normal[1], wp.abs(nz[2]) * world_normal[2])
  blended = wn_x * w[0] + wn_y * w[1] + wn_z * w[2]
  if wp.length_sq(blended) <= 1.0e-12:
    return world_normal
  return wp.normalize(blended)


@wp.func
def triplanar_stochastic_1tap(
  # In:
  world_pos: wp.vec3,
  world_normal: wp.vec3,
  scale: float,
  sharpness: float,
  hash_u: float,
  gmat_t: wp.mat33,
) -> tuple[wp.vec2, wp.vec3, wp.vec3, float]:
  """Stochastic 1-tap triplanar frame: probabilistically selects one projection plane from
  `triplanar_weights` using uniform `hash_u` in `[0, 1)`, returning `(uv, tangent, bitangent,
  uv_per_length)` in the shape frame with 1x texture bandwidth and unbiased expectation."""
  w = triplanar_weights(world_normal, sharpness)
  p = world_pos * scale
  inv_s = 1.0 / wp.max(wp.abs(scale), 1.0e-6)
  if hash_u < w[0]:
    return wp.vec2(p[1], p[2]), gmat_t @ wp.vec3(0.0, inv_s, 0.0), gmat_t @ wp.vec3(0.0, 0.0, inv_s), wp.abs(scale)
  if hash_u < w[0] + w[1]:
    return wp.vec2(p[0], p[2]), gmat_t @ wp.vec3(inv_s, 0.0, 0.0), gmat_t @ wp.vec3(0.0, 0.0, inv_s), wp.abs(scale)
  return wp.vec2(p[0], p[1]), gmat_t @ wp.vec3(inv_s, 0.0, 0.0), gmat_t @ wp.vec3(0.0, inv_s, 0.0), wp.abs(scale)


@specialize
def make_uv_frame(f: Features, *, has_mesh: bool, has_primitive: bool):
  """uv_frame(...) -> (has_uv, uv, tangent, bitangent, uv_per_length) of a hit, shape frame.

  Features.uv_maps: `make_mesh_uv_frame`; Features.world_uv: `world_uv_frame` for
  the materials with a `material.uv_world` map; the primitives' analytic mappings of
  Features.shape_types.
  """
  mesh_uv_frame = make_mesh_uv_frame(uv_maps=f.uv_maps, live_uv=f.live_material_uv, bound=f.bound)
  primitive_uv = texture.make_primitive_uv(f.shape_types, f.bound)
  world_uv = f.world_uv
  gate = toggles.bound_on(f.bound)  # the maps class bit
  field = toggles.bound_on(f.bound, high=True)  # the world UV's field bit (`toggles.MAP_WORLD_UV`)

  @wp.func
  @device_generic
  def uv_frame[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: int,
    hit: Hit,
    gtype: int,
    is_mesh: bool,
    mat_id: int,
    point: wp.vec3,
    gmat_t: wp.mat33,
    scale: float,
    local: wp.vec3,
    local_normal: wp.vec3,
    repeat: wp.vec2,
    uniform: bool,
  ) -> tuple[bool, wp.vec2, wp.vec3, wp.vec3, float]:
    """The hit's texture frame: the material's world projection, mesh triangle UVs, or a
    primitive's analytic mapping.

    `point`: the hit in the world (`gmat_t`: world to shape frame, world units; `scale`: a mesh
    instance's, which scales its triangles); `local`: the hit in the shape frame (primitives);
    tangent = dp/du, bitangent = dp/dv.
    """
    if wp.static(world_uv):
      if gate(mats.bits, wp.static(toggles.CLASS_MAPS)) and field(geo.bits2, wp.static(toggles.MAP_WORLD_UV)):
        m = batched(mats.material_uv_world, worldid, mat_id)
        if world_projected(m):
          uv, tangent, bitangent, uv_per_length = world_uv_frame(m, point, hit.normal, gmat_t)
          return True, uv, tangent, bitangent, uv_per_length
    has_uv = False
    uv = wp.vec2(0.0)
    tangent = wp.vec3(0.0)
    bitangent = wp.vec3(0.0)
    uv_per_length = float(0.0)
    if wp.static(has_mesh):
      if is_mesh and hit.mesh_id >= 0 and hit.face_id >= 0:
        has_uv, uv, tangent, bitangent, uv_per_length = mesh_uv_frame(geo, mats, hit, mat_id, repeat)
        tangent = tangent * scale
        bitangent = bitangent * scale
        uv_per_length = uv_per_length / scale
    if wp.static(has_primitive):
      if not is_mesh:
        size = batched(geo.instance_size, worldid, hit.instance_id)
        t1, t2 = texture.orthonormal_basis(local_normal)
        uv0, rep, offset, grad_u, grad_v = primitive_uv(mats.bits, gtype, local, local_normal, size, repeat, uniform)
        # The repeated UVs' derivatives along the tangent basis (t1, t2).
        du = grad_u * rep[0]
        dv = grad_v * rep[1]
        tangent, bitangent, uv_per_length = texture.frame_from_uv_jacobian(
          t1, t2, wp.vec2(wp.dot(du, t1), wp.dot(du, t2)), wp.vec2(wp.dot(dv, t1), wp.dot(dv, t2))
        )
        uv = wp.cw_mul(uv0, rep) + offset
        has_uv = True
    return has_uv, uv, tangent, bitangent, uv_per_length

  return uv_frame


# mapped(mats, worldid, mat_id) -> whether the material binds a sampled map (`make_mapped`).
type Mapped = Callable[[MaterialTables, int, int], bool]


def map_roles(f: Features, classes: int = -1) -> int:
  """The bit mask of the texture roles the maps of `f` sample (`TexRole` bits), of the map classes
  `classes` (`toggles.CLASS_BASE_MAP / MAPS / LAYER_MAPS` bits; -1: every class)."""
  base, other, layer = (classes & c != 0 for c in (toggles.CLASS_BASE_MAP, toggles.CLASS_MAPS, toggles.CLASS_LAYER_MAPS))
  roles = (
    (base and f.base_color_map, (TexRole.RGB, TexRole.RGBA)),
    (other and f.orm_map, (TexRole.ORM, TexRole.OCCLUSION, TexRole.ROUGHNESS, TexRole.METALLIC)),
    (other and f.normal_map, (TexRole.NORMAL,)),
    (other and f.opacity_map, (TexRole.OPACITY,)),
    (other and f.emissive_map, (TexRole.EMISSIVE,)),
    (other and f.diffuse_roughness_map, (TexRole.DIFFUSE_ROUGHNESS,)),
    ((base or other) and f.textures, (TexRole.SPECULAR_COLOR,)),
    (layer and f.layered_maps, (TexRole.ANISOTROPY, TexRole.FUZZ, TexRole.SPECULAR_COLOR)),
    (layer and f.coat_normal_map, (TexRole.COAT_NORMAL,)),
    (layer and f.detail_normal, (TexRole.DETAIL_NORMAL,)),
  )
  return sum({1 << int(r) for on, rs in roles if on for r in rs})


@specialize
def make_mapped(f: Features):
  """mapped(mats, worldid, mat_id): whether material `mat_id` binds a texture in world `worldid` to
  a role the maps of `f` sample (`map_roles`: the others' ids are not read; unrolled, one load and
  one max per compiled role of the material's row, no branch: an id >= 0 is bound, its range
  is `texture_id`'s)."""
  mask = map_roles(f)
  nrole = max(mask.bit_length(), 1)
  # The roles of each map class (read with its class bit, `toggles.bound_on`).
  gate = toggles.bound_on(f.bound)
  base, other, layer = (map_roles(f, c) for c in (toggles.CLASS_BASE_MAP, toggles.CLASS_MAPS, toggles.CLASS_LAYER_MAPS))

  @wp.func
  @device_generic
  def mapped[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    worldid: int,
    mat_id: int,
  ) -> bool:
    """Whether the material has a map the build samples (`make_mapped`)."""
    ids = mats.material_texture
    row = table_row(worldid, ids.shape[0])
    roles = ids.shape[2]
    sampled = int(0)  # the roles of the map classes on (a constant once bound)
    if gate(mats.bits, wp.static(toggles.CLASS_BASE_MAP)):
      sampled = sampled | wp.static(base)
    if gate(mats.bits, wp.static(toggles.CLASS_MAPS)):
      sampled = sampled | wp.static(other)
    if gate(mats.bits, wp.static(toggles.CLASS_LAYER_MAPS)):
      sampled = sampled | wp.static(layer)
    bound = int(-1)
    for role in range(wp.static(nrole)):
      if wp.static(mask) >> role & 1 != 0:
        if (sampled >> role) & 1 != 0 and role < roles:
          bound = wp.max(bound, ids[row, mat_id, role])
    return bound >= 0

  return mapped


@specialize
def make_apply_maps(f: Features, *, has_mesh: bool, has_primitive: bool):
  """apply_maps(...) -> (surface, shading normal, emission) with the material's texture maps."""
  uv_frame = make_uv_frame(f, has_mesh=has_mesh, has_primitive=has_primitive)
  uv_maps = make_uv_maps(f)
  taps = make_taps(f)
  mapped = make_mapped(f)

  base_color_map = f.base_color_map

  @wp.func
  @device_generic
  def apply_maps[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: int,
    hit: Hit,
    gtype: int,
    is_mesh: bool,
    mat_id: int,
    point: wp.vec3,
    gmat_t: wp.mat33,
    scale: float,
    local: wp.vec3,
    local_dir: wp.vec3,
    local_normal: wp.vec3,
    cone: float,
    width: float,
    side: float,
    shading: wp.vec3,
    surface: Surface,
    emission: float,
  ) -> tuple[Surface, wp.vec3, float]:
    """The hit's texture frame, then its maps: (surface, shading normal, emission strength).

    `point` / `local`: the hit in the world / shape frame (`gmat_t`: world to shape; `scale`: a
    mesh instance's, `uv_frame`), `local_dir` the ray; `width`: the ray cone's width at the hit,
    `cone` its footprint on the surface.
    """
    if not mapped(mats, worldid, mat_id):
      # No map: surface, normal and emission as they are (every role's code reads a bound id).
      # If a constant RGB texture was folded into `base_color` (`tex_affine[RGB][1][3] != 0`)
      # and per-world `tex_variation` rotates hue, apply Oklab hue rotation without a texture fetch.
      if wp.static(base_color_map):
        if mats.material_tex_variation.shape[0] > 0:
          hue = batched(mats.material_tex_variation, worldid, mat_id)[3]
          if hue != 0.0:
            affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
            if mats.material_tex_affine[affine_world, mat_id, wp.static(_ROLE_RGB)][1][3] != 0.0:
              surface.base_color = maps.rotate_hue(surface.base_color, hue)
      return surface, shading, emission
    repeat = batched(mats.material_tex_repeat, worldid, mat_id)
    uniform = batched(mats.material_tex_uniform, worldid, mat_id)
    has_uv, uv, tangent, bitangent, uv_per_length = uv_frame(
      geo, mats, worldid, hit, gtype, is_mesh, mat_id, point, gmat_t, scale, local, local_normal, repeat, uniform
    )
    return uv_maps(
      mats,
      worldid,
      mat_id,
      has_uv,
      uv,
      tangent,
      bitangent,
      uv_per_length,
      cone,
      width,
      local_dir,
      local_normal,
      side,
      shading,
      True,
      taps(geo, mats),
      surface,
      emission,
    )

  return apply_maps
