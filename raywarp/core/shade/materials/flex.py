"""What a deformable (MuJoCo flex: cloth, soft bodies) looks like where a ray hit it: its color,
and with Features.flex_materials its material and textures.

MuJoCo's flex material semantics (`engine_vis_visualize.c`: `setMaterial`, `mjv_updateActiveFlex`):
the flex rgba unless it is the default (0.5, 0.5, 0.5, 1), then the material's (the scene's
`ColorRule`, like geoms); the material's metalness / roughness / reflectance /
emission; its textures only on a surface with texture coordinates (`Deformables.corner_uv`,
`texrepeat` scaling them, no `texuniform`). The maps are the geoms' (`shade/materials/maps.py`:
every role, the normal map in the triangle's UV frame: `uv_maps.make_uv_maps`). Both backends report
a flex hit alike (part, face in its every-world mesh, barycentrics, geometric normal), and this
reads the meshes' world-space triangles (`FlexPart.mesh`).
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import COAT_ROUGHNESS_SHIFT, COAT_WEIGHT_SHIFT, DEFAULT_MATERIAL_PARAMS, LayerFlag, ShadingFlag
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import GeometryFields, Hit, offset_floor, ray_offset
from raywarp.core.kernels.abi.tables import batched, material_rgba, material_value, table_row
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials import brdf, texture
from raywarp.core.shade.materials.layers import make_coat_frame, make_layer_frame, make_layer_inputs
from raywarp.core.shade.materials.material import (
  MaterialTables,
  Surface,
  ambient_normal,
  apply_procedural_dr,
  diffuse_parameters,
  scalar_emission,
  specular_weight_parameter,
)
from raywarp.core.shade.materials.octahedral import unpack_unit_or_zero
from raywarp.core.shade.materials.shape_normal import face_viewer
from raywarp.core.shade.materials.uv import vertex_normal
from raywarp.core.shade.materials.uv_maps import make_taps, make_uv_maps

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_NO_METALLIC: Final = DEFAULT_MATERIAL_PARAMS[0]
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]
_NO_REFLECTANCE: Final = DEFAULT_MATERIAL_PARAMS[2]
_EXT_THIN_WALLED: Final = int(LayerFlag.THIN_WALLED)
_EXT_SPECULAR_COLOR: Final = int(LayerFlag.SPECULAR_COLOR)
_EXT_PROCEDURAL_DR: Final = int(LayerFlag.PROCEDURAL_DR)


@wp.func
@device_generic
def flex_smooth_normal[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  hit: Hit,
  geom_normal: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """Interpolated smooth world normal and Hanika 2021 shadow-terminator lift for a flex triangle hit
  (`geom_normal`: viewer-facing geometric face normal)."""
  part = geo.flex_part[hit.mesh_id]
  nadr = part.normaladr
  if nadr < 0 or hit.face_id < 0 or part.mesh == wp.uint64(0) or geo.flex_normal.shape[0] <= 0:
    return geom_normal, wp.vec3(0.0)
  nc = nadr + hit.face_id * 3
  if nc + 2 >= geo.flex_normal.shape[0]:
    return geom_normal, wp.vec3(0.0)
  b0 = hit.bary_u
  b1 = hit.bary_v
  b2 = 1.0 - b0 - b1
  r0 = unpack_unit_or_zero(geo.flex_normal[nc + 0])
  r1 = unpack_unit_or_zero(geo.flex_normal[nc + 1])
  r2 = unpack_unit_or_zero(geo.flex_normal[nc + 2])
  if wp.dot(r0 * b0 + r1 * b1 + r2 * b2, geom_normal) < 0.0:
    r0 = -r0
    r1 = -r1
    r2 = -r2
  n0 = vertex_normal(r0, geom_normal)
  n1 = vertex_normal(r1, geom_normal)
  n2 = vertex_normal(r2, geom_normal)
  shading = wp.normalize(n0 * b0 + n1 * b1 + n2 * b2)
  mesh = part.mesh
  p0 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, hit.face_id * 3 + 0))
  p1 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, hit.face_id * 3 + 1))
  p2 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, hit.face_id * 3 + 2))
  q = p0 * b0 + p1 * b1 + p2 * b2
  lift = (
    n0 * (-b0 * wp.min(wp.dot(q - p0, n0), 0.0))
    + n1 * (-b1 * wp.min(wp.dot(q - p1, n1), 0.0))
    + n2 * (-b2 * wp.min(wp.dot(q - p2, n2), 0.0))
  )
  return shading, lift


@wp.func
@device_generic
def flex_uv_frame[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  hit: Hit,
  adr: wp.int32,
  repeat: wp.vec2,
) -> tuple[wp.vec2, wp.vec3, wp.vec3, wp.float32]:
  """(uv, tangent, bitangent, uv_per_length) of a flex triangle hit, world frame; `adr`: the flex's
  first corner row of `flex_uv`."""
  part = geo.flex_part[hit.mesh_id]
  mesh = part.mesh
  corner = adr + (hit.face_id % part.nface) * 3  # the face in its world's group
  p0 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, hit.face_id * 3 + 0))
  e1 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, hit.face_id * 3 + 1)) - p0
  e2 = wp.mesh_get_point(mesh, wp.mesh_get_index(mesh, hit.face_id * 3 + 2)) - p0
  uv0 = geo.flex_uv[corner]
  uv1 = geo.flex_uv[corner + 1]
  uv2 = geo.flex_uv[corner + 2]
  return texture.triangle_frame(e1, e2, hit.bary_u, hit.bary_v, uv0, uv1, uv2, repeat)


@wp.func
@device_generic
def flex_uv[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  worldid: wp.int32,
  hit: Hit,
  mat_id: wp.int32,
) -> wp.vec2:
  """The texture coordinate the maps of material `mat_id` read at a flex hit (the uv output; 0
  without UVs or a material)."""
  adr = geo.flex_part[hit.mesh_id].uvadr
  if adr < 0 or hit.face_id < 0 or mat_id < 0:
    return wp.vec2(0.0)
  uv, _tangent, _bitangent, _per_length = flex_uv_frame(geo, hit, adr, batched(geo.cut.material_tex_repeat, worldid, mat_id))
  return uv


@specialize
def make_flex_maps(f: Features):
  """flex_maps(geo, mats, worldid, hit, mat_id, direction, normal, side, width, surface,
  emission) -> (surface, shading normal, emission) with the material's maps
  (`uv_maps.make_uv_maps`)."""
  uv_maps = make_uv_maps(f)
  taps = make_taps(f)

  @wp.func
  @device_generic
  def flex_maps[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: wp.int32,
    hit: Hit,
    mat_id: wp.int32,
    direction: wp.vec3,
    normal: wp.vec3,
    side: wp.float32,
    shading: wp.vec3,
    width: wp.float32,
    surface: Surface,
    emission: wp.float32,
  ) -> tuple[Surface, wp.vec3, wp.float32]:
    """The maps at a flex triangle hit with UVs (`normal`: viewer-facing geometric, `shading`:
    smooth shading normal, world frame; `width`: the ray cone's width at the hit); unchanged without
    UVs (MuJoCo: no texture)."""
    adr = geo.flex_part[hit.mesh_id].uvadr
    if adr < 0 or hit.face_id < 0:
      return surface, shading, emission
    repeat = batched(mats.material_tex_repeat, worldid, mat_id)
    uv, tangent, bitangent, uv_per_length = flex_uv_frame(geo, hit, adr, repeat)
    cone = texture.surface_cone(width, normal, direction)
    return uv_maps(
      mats,
      worldid,
      mat_id,
      True,
      uv,
      tangent,
      bitangent,
      uv_per_length,
      cone,
      width,
      direction,
      normal,
      side,
      shading,
      True,
      taps(geo, mats),
      surface,
      emission,
    )

  return flex_maps


@wp.func
def _rotate_tangent(
  # In:
  t: wp.vec3,
  n: wp.vec3,
  angle: float,
) -> wp.vec3:
  """Tangent `t` (orthogonal to unit `n`) turned by `angle` counter-clockwise about `n`."""
  if angle == 0.0:
    return t
  return t * wp.cos(angle) + wp.cross(n, t) * wp.sin(angle)


@specialize
def make_flex_surface(f: Features):  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
  """flex_surface(geo, mats, worldid, hit, point, direction, footprint) -> (surface, viewer-facing
  normal) of a flex hit: its color over the default material, or (Features.flex_materials) its
  material's parameters, layered lobes (fuzz, wrap, coat, anisotropy) and maps (module doc)."""
  materials = f.flex_materials
  textures = materials and f.textures
  flex_maps = make_flex_maps(f)
  diffuse = diffuse_parameters(enabled=f.diffuse_roughness)
  weight_of = specular_weight_parameter(enabled=f.specular_weight)
  layered = f.layered
  coat_frame = f.coat_normal or f.coat_layer
  layer_inputs = make_layer_inputs(f)
  coat_frame_of = make_coat_frame(f)
  layer_frame = make_layer_frame(f, has_mesh=False, has_primitive=False)
  gate = toggles.bound_on(f.bound)  # the materials, map class, deformable-materials and specular-curve bits
  field = toggles.bound_on(f.bound, high=True)
  any_map = toggles.CLASS_BASE_MAP | toggles.CLASS_MAPS | toggles.CLASS_LAYER_MAPS

  @wp.func
  @device_generic
  def flex_surface[G: GeometryFields, M: MaterialTables](  # noqa: C901, PLR0915 (a gate per lobe / role)
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
  ) -> tuple[Surface, wp.vec3]:
    """(surface, viewer-facing shading normal) of flex `hit.mesh_id`'s hit at `point`."""
    surface = Surface()
    surface.bits = mats.bits  # the build word (`evaluate.instance_surface`)
    surface.bits2 = geo.bits2
    surface.instance_id = -1
    surface.occlusion = 1.0
    surface.emissive = wp.vec3(0.0)
    surface.f90 = wp.vec3(1.0)
    materials_on = False
    if wp.static(f.specular_weight or f.diffuse_roughness or f.unlit_emission):
      materials_on = gate(surface.bits, wp.static(toggles.CLASS_MATERIALS))
    if wp.static(f.specular_weight):
      if materials_on:
        surface.specular_weight = 1.0
    layered_on = False
    if wp.static(layered or coat_frame):
      layered_on = gate(surface.bits, wp.static(toggles.CLASS_LAYERS))
    part = geo.flex_part[hit.mesh_id]
    rgba = part.rgba
    normal = hit.normal
    side = wp.float32(1.0)
    if wp.dot(normal, direction) > 0.0:
      normal = -normal
      side = -1.0
    shading, lift = flex_smooth_normal(geo, hit, normal)
    shading = face_viewer(shading, -direction)
    unmapped = shading
    model = wp.int32(0)
    with_materials = False
    if wp.static(materials):
      with_materials = gate(surface.bits, wp.static(toggles.FLEX_MATERIALS))
    if with_materials:
      mat_id = part.material
      if wp.static(f.specular_weight or f.clearcoat or f.specular_curve or f.unlit_emission):
        if mat_id >= 0 and mat_id < mats.material_shading.shape[0]:
          model = mats.material_shading[mat_id]
      if wp.static(f.specular_weight):
        if materials_on:
          weight, _flags = weight_of(mats, worldid, mat_id)
          surface.specular_weight = weight
          surface.preserve_specular_coefficients = (model & wp.static(int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL))) != 0
      if wp.static(f.diffuse_roughness):
        if materials_on:
          diffuse_values = diffuse(mats, worldid, mat_id)
          surface.diffuse_roughness = diffuse_values[0]
          surface.diffuse_base_weight = diffuse_values[1]
      if wp.static(f.clearcoat):
        if gate(surface.bits, wp.static(toggles.CLASS_COAT)):
          surface.clearcoat = wp.float32((model >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
          surface.clearcoat_roughness = wp.float32((model >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(1.0 / 255.0)
      if wp.static(layered):
        if layered_on:
          surface = layer_inputs(mats, worldid, mat_id, surface)
      rgba = material_rgba(geo.color_rule, geo.material_base_color, worldid, mat_id, rgba)
      surface.metallic = material_value(mats.material_base_metalness, worldid, mat_id, wp.static(_NO_METALLIC))
      surface.perceptual_roughness = material_value(mats.material_specular_roughness, worldid, mat_id, wp.static(_NO_ROUGHNESS))
      surface.reflectance = material_value(mats.material_reflectance, worldid, mat_id, wp.static(_NO_REFLECTANCE))
      surface.base_color = wp.vec3(rgba[0], rgba[1], rgba[2])
      surface.alpha = rgba[3]
      emission = material_value(mats.material_emission, worldid, mat_id, 0.0)
      if wp.static(textures):
        if gate(surface.bits, wp.static(any_map)) and mat_id >= 0:
          surface, shading, emission = flex_maps(
            geo, mats, worldid, hit, mat_id, direction, normal, side, shading, footprint, surface, emission
          )
      shading = face_viewer(shading, -direction)
      if mats.surface_ext.shape[0] > 0 and mat_id >= 0 and mat_id < mats.surface_ext.shape[1]:
        ext = mats.surface_ext[table_row(worldid, mats.surface_ext.shape[0]), mat_id]
        if (ext.flags & wp.static(_EXT_SPECULAR_COLOR)) != 0 or (
          ext.specular_color[0] != 1.0 or ext.specular_color[1] != 1.0 or ext.specular_color[2] != 1.0
        ):
          if surface.has_specular_color:
            surface.specular_color = wp.cw_mul(surface.specular_color, ext.specular_color)
          else:
            surface.specular_color = ext.specular_color
            surface.has_specular_color = True
        if ext.subsurface_weight > 0.0:
          surface.subsurface_weight = ext.subsurface_weight
          surface.subsurface_color = ext.subsurface_color
          surface.subsurface_radius = ext.subsurface_radius
          surface.thin_walled = (ext.flags & wp.static(_EXT_THIN_WALLED)) != 0
        if (
          (ext.flags & wp.static(_EXT_PROCEDURAL_DR)) != 0
          or ext.dirt_amount > 0.0
          or ext.edge_wear > 0.0
          or ext.wetness > 0.0
        ):
          surface, shading = apply_procedural_dr(surface, point, shading, 0.0, ext)
          shading = face_viewer(shading, -direction)
      if wp.static(f.alpha_cutout):
        if mat_id >= 0:
          if batched(geo.cut.material_alpha_cutoff, worldid, mat_id) > 0.0:
            surface.alpha = 1.0
      if wp.static(f.specular_curve):
        curve = gate(surface.bits, wp.static(toggles.SCENE_SPECULAR_CURVE))
        if curve and (model & wp.static(int(ShadingFlag.SPECULAR_CURVE))) != 0:
          surface.preserve_specular_coefficients = True
          surface.has_specular_curve = True
          surface.f90 = brdf.f90_curve(surface.base_color, surface.metallic, surface.reflectance, surface.perceptual_roughness)
      if emission > 0.0:
        surface.emissive = scalar_emission(mats, worldid, mat_id, surface.base_color, emission)
      if wp.static(f.unlit_emission):
        if materials_on and field(surface.bits2, wp.static(toggles.MAT_UNLIT)):
          if (model & wp.static(int(ShadingFlag.UNLIT))) != 0:
            surface.emissive = surface.base_color + surface.emissive
            surface.base_color = wp.vec3(0.0)
            surface.metallic = 0.0
            surface.reflectance = 0.0
            surface.clearcoat = 0.0
            surface.fuzz_weight = 0.0
            surface.subsurface_weight = 0.0
            surface.wrap = 0.0
            surface.unlit = True
            surface.display_emission = True
          elif (model & wp.static(int(ShadingFlag.DISPLAY_EMISSION))) != 0:
            surface.display_emission = True
      if wp.static(coat_frame):
        if layered_on:
          surface = coat_frame_of(
            mats, mat_id, unmapped, shading, direction, wp.identity(3, dtype=float), shading, direction, surface
          )
      if wp.static(layered):
        if layered_on:
          aniso_raw = surface.anisotropy
          rot_raw = surface.tangent[0]
          nov = wp.max(wp.dot(shading, -direction), 1.0e-4)
          surface = layer_frame(
            geo, mats, worldid, hit, 0, False, point, normal, wp.identity(3, dtype=float), shading, nov, surface
          )
          if wp.static(f.specular_anisotropy):
            if (
              field(surface.bits2, wp.static(toggles.LAYER_ANISOTROPY))
              and aniso_raw != 0.0
              and part.uvadr >= 0
              and hit.face_id >= 0
              and mat_id >= 0
            ):
              repeat = batched(mats.material_tex_repeat, worldid, mat_id)
              _uv, uv_t, _uv_b, _per_l = flex_uv_frame(geo, hit, part.uvadr, repeat)
              t_proj = uv_t - shading * wp.dot(shading, uv_t)
              if wp.length_sq(t_proj) > 1.0e-12:
                rot = rot_raw + wp.where(aniso_raw < 0.0, wp.static(0.5 * wp.pi), 0.0)
                t = _rotate_tangent(wp.normalize(t_proj), shading, rot)
                surface.tangent = t
                surface.bitangent = wp.cross(shading, t)
    else:
      surface.base_color = wp.vec3(rgba[0], rgba[1], rgba[2])
      surface.alpha = rgba[3]
      surface.metallic = wp.static(_NO_METALLIC)
      surface.perceptual_roughness = wp.static(_NO_ROUGHNESS)
      surface.reflectance = wp.static(_NO_REFLECTANCE)
    ray_eps = ray_offset(point, offset_floor(geo, -1))
    surface.origin = point + lift + normal * ray_eps
    surface.back_origin = point - normal * ray_eps
    surface.outward = normal
    surface.ambient_normal = ambient_normal(unmapped, shading)
    return surface, shading

  return flex_surface
