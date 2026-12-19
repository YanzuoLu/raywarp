"""The description of a surface at a hit (color, metalness, roughness, ...), the material tables it
is read from, and the BRDF constants derived from it once per hit.

The surface is the core's subset of OpenPBR (the material tables hold the values derived from
the canonical `rw.Material` at upload, `pipeline.derive.materials`): a metal / dielectric mix of
`base_metalness`, `specular_roughness`, the reflectance of `specular_weight` / `specular_ior`,
optionally under a coat (Features.clearcoat): a dielectric GGX lobe of F0 0.04 (Features.coat_layer:
of the coat's own IOR) over the base, which receives what the coat's Fresnel transmits. Surfaces
are evaluated at hits by `shade.materials.evaluate`; `Lobes` are the per-hit BRDF constants every
light and the ambient term reuse.

The material carriers (`Materials`, `RoughDiffuseMaterials`, `WeightedMaterials`,
`RoughWeightedMaterials`, `LayeredMaterials`) share their leading fields; each adds the tables of
the optional lobes its Features compile in (`material_type`), so a build without them binds no
extra array descriptor.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final, cast

import warp as wp

from raywarp._base.types import MaterialUvMapping, MeshAdr, TexRole, tex_affine, uv_xform
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.tables import material_value, table_row
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.environment import ibl
from raywarp.core.shade.materials import brdf, openpbr_lobes

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Surfaces with alpha below this are translucent layers (composited front to back by the camera
# and probe rays; shaded specular-only, `make_shading_lobes`).
OPAQUE: Final = 0.99

# F0 of the clearcoat layer (a dielectric of index 1.5, glTF KHR_materials_clearcoat).
COAT_F0: Final = 0.04
_ROLE_EMISSIVE: Final = int(TexRole.EMISSIVE)


@wp.struct
class Surface:
  """Shading inputs at a hit point, in linear color.

  Attributes:
    base_color: base color (albedo for dielectrics, F0 for metals).
    alpha: opacity.
    metallic: metalness in [0, 1].
    perceptual_roughness: roughness before the α = r² remap.
    reflectance: dielectric reflectance, F0 = 0.16 · reflectance².
    specular_weight: OpenPBR `specular_weight` (Features.specular_weight with its field bit; else
      0 and unread by `make_shading_lobes`).
    preserve_specular_coefficients: an authored native specular level / custom curve model
      (ShadingFlag.DIELECTRIC_SPECULAR_LEVEL / SPECULAR_CURVE): the weight leaves its Fresnel
      coefficients as they are.
    emissive: emitted radiance before exposure compensation.
    occlusion: ambient occlusion in [0, 1].
    f90: specular reflectance at grazing incidence (1, or the Unreal specular curve's).
    clearcoat: clearcoat layer weight in [0, 1] (Features.clearcoat; else 0).
    clearcoat_roughness: the coat's perceptual roughness.
    specular_only: a translucent layer of a transmissive material (Features.transmissive).
    origin: world origin of the secondary rays (shadow, reflection) leaving the hit: the hit
      point moved onto the vertex tangent planes of a smooth mesh (Hanika 2021: no shadow-
      terminator notches on low-poly meshes), then offset by `ray_offset` along the geometric
      normal on the viewer's side (never along the shading normal: a bent or mapped normal
      would start rays under the surface).
    outward: the unit geometric normal on the viewer's side. Reflection rays under it are not
      traced (a mapped or bent normal reflects grazing views under the surface, where they
      hit the surface itself and show a displaced copy of its texture).
    ambient_normal: the unit normal the diffuse ambient (GI probes, environment irradiance) is
      looked up about: half-way between the interpolated normal and the mapped one
      (`evaluate.ambient_normal`). A normal map's relief shows in the ambient light at a quarter of
      its contrast (half the tilt), not as per-pixel grain.
    bits, bits2: the build word's copy, both halves (the carrier's first, the geometry's second:
      `GeometryFields.bits2`), read by the bound gates past the carrier (`toggles.bound_on`; a
      constant once the OptiX module binds it).
  """

  bits: wp.int32
  bits2: wp.int32
  instance_id: wp.int32
  base_color: wp.vec3
  alpha: wp.float32
  metallic: wp.float32
  perceptual_roughness: wp.float32
  reflectance: wp.float32
  specular_weight: wp.float32
  preserve_specular_coefficients: bool
  has_specular_curve: bool
  emissive: wp.vec3
  occlusion: wp.float32
  f90: wp.vec3
  clearcoat: wp.float32
  clearcoat_roughness: wp.float32
  # A translucent layer of a transmissive material: its specular, its diffuse weighted by its
  # opacity (`make_shading_lobes`).
  specular_only: bool
  # An unlit material (`ShadingFlag.UNLIT`, Features.unlit_emission): no lobe, its color in
  # `emissive`, shown display-relative (the emission sites).
  unlit: bool
  # Display-relative emission (an unlit material, or `ShadingFlag.DISPLAY_EMISSION`: glTF's
  # emissive factor on a lit surface), read by the emission sites (`make_relative_emission`).
  display_emission: bool
  origin: wp.vec3
  outward: wp.vec3
  ambient_normal: wp.vec3
  diffuse_roughness: float
  diffuse_base_weight: float
  # Layered lobes (Features.layered; zero / unread otherwise). Anisotropy a in [0, 1] stretching
  # the lobe along `tangent` (world, unit, orthogonal to the shading normal; `bitangent` = n x t;
  # `layers.layer_inputs` holds the material's rotation in tangent[0] until `layer_frame`).
  anisotropy: float
  tangent: wp.vec3
  bitangent: wp.vec3
  # Fuzz: weight F, Charlie alpha, color, and its directional albedo E_fuzz(NoV) (cloth table).
  fuzz_weight: float
  fuzz_alpha: float
  fuzz_color: wp.vec3
  fuzz_albedo: float
  # Cloth wrapped diffuse width (0: Lambert) and subsurface tint.
  wrap: float
  wrap_tint: wp.vec3
  # The OpenPBR coat (Features.coat_layer): its law (False: glTF's), color, IOR, darkening.
  coat_openpbr: bool
  coat_color: wp.vec3
  coat_ior: float
  coat_darkening: float
  # The coat's own shading normal (world, viewer-facing) and its NoV (Features.coat_layer /
  # coat_normal; the base's without Features.coat_normal).
  coat_normal: wp.vec3
  coat_nov: float
  # The coat normal map's normal in the shape frame (zero: no coat map), until `eval_surface`.
  coat_normal_local: wp.vec3
  # OpenPBR specular_color (F82-tint edge color on metals / tinted dielectric F0; active when
  # `has_specular_color` is True so zero-initialized `Surface()` stays neutral white).
  has_specular_color: bool
  specular_color: wp.vec3
  # Subsurface scattering & thin-walled foliage translucency parameters.
  subsurface_weight: wp.float32
  subsurface_color: wp.vec3
  subsurface_radius: wp.vec3
  thin_walled: bool
  # Back-side secondary ray origin (`point - outward * eps`) for thin-walled back-lit shadows.
  back_origin: wp.vec3
  # Deferred geometric specular AA variance `k2` applied after `anisotropic_alpha` split.
  spec_aa_var: wp.float32


@wp.struct
class SurfaceExt:
  """Packed per-material (and per-world DR) surface realism descriptor.

  Packed inside `LayerConstants` and exposed as a single `wp.array2d[SurfaceExt]` descriptor on
  `MaterialTables` so OptiX launch parameters stay strictly under `PARAMS_LIMIT` (8192 B) with
  zero overhead when inactive.

  Attributes:
    specular_color: OpenPBR `specular_color` (F82-tint grazing color on metals, tinted dielectric
      F0; default `(1, 1, 1)`).
    subsurface_weight: subsurface / thin-walled translucency weight in `[0, 1]` (0: off).
    subsurface_color: scatter / translucency tint RGB.
    subsurface_radius: Burley SSS mean free path per channel [m].
    dirt_amount: procedural cavity/AO & upward-slope dirt blend in `[0, 1]`.
    dirt_color: procedural dirt linear albedo.
    edge_wear: procedural curvature-driven edge wear blend in `[0, 1]`.
    edge_wear_color: procedural exposed/worn linear albedo.
    wetness: procedural wetness / puddle intensity in `[0, 1]`.
    medium_priority: nested dielectric priority for solid transmissive media (higher wins).
    flags: `LayerFlag` extension bits (`THIN_WALLED`, `SPECULAR_COLOR`, `SUBSURFACE`,
      `PROCEDURAL_DR`).
  """

  specular_color: wp.vec3
  subsurface_weight: wp.float32
  subsurface_color: wp.vec3
  subsurface_radius: wp.vec3
  dirt_amount: wp.float32
  dirt_color: wp.vec3
  edge_wear: wp.float32
  edge_wear_color: wp.vec3
  wetness: wp.float32
  medium_priority: wp.int32
  flags: wp.int32


def default_surface_ext() -> SurfaceExt:
  """Returns a neutral `SurfaceExt` (identity specular colour, all extensions off)."""
  ext = SurfaceExt()
  ext.specular_color = wp.vec3(1.0, 1.0, 1.0)
  ext.subsurface_weight = 0.0
  ext.subsurface_color = wp.vec3(0.8, 0.8, 0.8)
  ext.subsurface_radius = wp.vec3(0.0, 0.0, 0.0)
  ext.dirt_amount = 0.0
  ext.dirt_color = wp.vec3(0.12, 0.09, 0.06)
  ext.edge_wear = 0.0
  ext.edge_wear_color = wp.vec3(0.75, 0.75, 0.75)
  ext.wetness = 0.0
  ext.medium_priority = 0
  ext.flags = 0
  return ext


@wp.func
def _hash3(
  # In:
  p: wp.vec3i,
) -> float:
  """Deterministic 3D integer lattice hash in `[0, 1)` for procedural DR noise."""
  h = wp.uint32(p[0]) * wp.uint32(374761393) + wp.uint32(p[1]) * wp.uint32(668265263) + wp.uint32(p[2]) * wp.uint32(2147483647)
  h = (h ^ (h >> wp.uint32(13))) * wp.uint32(1274126177)
  h = h ^ (h >> wp.uint32(16))
  return float(h & wp.uint32(0xFFFFFF)) * wp.static(1.0 / 16777216.0)


@wp.func
def value_noise3(
  # In:
  p: wp.vec3,
) -> float:
  """Smooth 3D trilinear value noise in `[0, 1]` for procedural dirt and puddle modulation."""
  ix = int(wp.floor(p[0]))
  iy = int(wp.floor(p[1]))
  iz = int(wp.floor(p[2]))
  fx = p[0] - float(ix)
  fy = p[1] - float(iy)
  fz = p[2] - float(iz)
  ux = fx * fx * (3.0 - 2.0 * fx)
  uy = fy * fy * (3.0 - 2.0 * fy)
  uz = fz * fz * (3.0 - 2.0 * fz)
  c000 = _hash3(wp.vec3i(ix, iy, iz))
  c100 = _hash3(wp.vec3i(ix + 1, iy, iz))
  c010 = _hash3(wp.vec3i(ix, iy + 1, iz))
  c110 = _hash3(wp.vec3i(ix + 1, iy + 1, iz))
  c001 = _hash3(wp.vec3i(ix, iy, iz + 1))
  c101 = _hash3(wp.vec3i(ix + 1, iy, iz + 1))
  c011 = _hash3(wp.vec3i(ix, iy + 1, iz + 1))
  c111 = _hash3(wp.vec3i(ix + 1, iy + 1, iz + 1))
  x00 = c000 + (c100 - c000) * ux
  x10 = c010 + (c110 - c010) * ux
  x01 = c001 + (c101 - c001) * ux
  x11 = c011 + (c111 - c011) * ux
  y0 = x00 + (x10 - x00) * uy
  y1 = x01 + (x11 - x01) * uy
  return y0 + (y1 - y0) * uz


@wp.func
def _apply_procedural_dr_core(
  # In:
  base_color: wp.vec3,
  roughness: float,
  metallic: float,
  reflectance: float,
  occlusion: float,
  world_pos: wp.vec3,
  world_normal: wp.vec3,
  curvature: float,
  ext: SurfaceExt,
) -> tuple[wp.vec3, float, float, float, wp.vec3]:
  """Out-of-line procedural weathering core (compact args: avoids copying full `Surface`)."""
  out_c = base_color
  out_r = roughness
  out_m = metallic
  out_ref = reflectance
  out_n = world_normal
  n_val = value_noise3(world_pos * 2.5)
  if ext.dirt_amount > 0.0:
    cavity = wp.clamp(1.0 - occlusion, 0.0, 1.0)
    up_dust = wp.clamp(world_normal[2], 0.0, 1.0)
    dirt_mask = wp.clamp(ext.dirt_amount * wp.clamp(0.6 * cavity + 0.4 * up_dust * up_dust + 0.35 * n_val, 0.0, 1.0), 0.0, 1.0)
    out_c = out_c + (ext.dirt_color - out_c) * dirt_mask
    out_r = out_r + (0.92 - out_r) * dirt_mask
    out_m = out_m * (1.0 - dirt_mask)
  if ext.edge_wear > 0.0:
    curv_mask = wp.clamp((wp.abs(curvature) - 0.15) * 2.0, 0.0, 1.0)
    wear_mask = wp.clamp(ext.edge_wear * curv_mask * (0.65 + 0.35 * n_val), 0.0, 1.0)
    out_c = out_c + (ext.edge_wear_color - out_c) * wear_mask
    out_r = out_r + (0.22 - out_r) * wear_mask
    out_m = out_m + (0.85 - out_m) * wear_mask
  if ext.wetness > 0.0:
    wet = wp.clamp(ext.wetness, 0.0, 1.0)
    darken = 1.0 - 0.45 * wet * (1.0 - out_m)
    out_c = out_c * darken
    out_r = wp.max(out_r * (1.0 - 0.65 * wet), 0.045)
    up_pool = wp.clamp((world_normal[2] - 0.75) * 4.0, 0.0, 1.0)
    puddle_noise = value_noise3(wp.vec3(world_pos[0] * 1.5, world_pos[1] * 1.5, 0.0))
    puddle = wp.clamp((wet * up_pool + 0.35 * puddle_noise - 0.55) * 3.0, 0.0, 1.0) * up_pool
    if puddle > 0.0:
      out_r = out_r + (0.05 - out_r) * puddle
      out_ref = out_ref + (0.354 - out_ref) * puddle
      out_m = out_m * (1.0 - puddle)
      out_n = wp.normalize(out_n * (1.0 - puddle) + wp.vec3(0.0, 0.0, 1.0) * puddle)
  return out_c, out_r, out_m, out_ref, out_n


@wp.func(inline=True)
def apply_procedural_dr(
  # In:
  surface: Surface,
  world_pos: wp.vec3,
  world_normal: wp.vec3,
  curvature: float,
  ext: SurfaceExt,
) -> tuple[Surface, wp.vec3]:
  """Applies procedural domain-randomization weathering driven by curvature, up-vector and AO."""
  c, r, m, ref, out_n = _apply_procedural_dr_core(
    surface.base_color,
    surface.perceptual_roughness,
    surface.metallic,
    surface.reflectance,
    surface.occlusion,
    world_pos,
    world_normal,
    curvature,
    ext,
  )
  surface.base_color = c
  surface.perceptual_roughness = r
  surface.metallic = m
  surface.reflectance = ref
  return surface, out_n


@wp.func
def ambient_normal(
  # In:
  smooth: wp.vec3,
  mapped: wp.vec3,
) -> wp.vec3:
  """The ambient lookup normal (`Surface.ambient_normal`) of unit interpolated and mapped normals:
  their half vector (the mapped one where they are opposite).

  Why half-way: the ambient light varies with the normal far more than a normal map's footprint
  can show at one sample per pixel. A probe volume's (or environment's) irradiance differs by
  direction (a floor's up face sees the lit ceiling, its side faces the walls), so a fine map's
  per-texel tilts turn into per-pixel grain (a carpet, rough plaster): the half vector keeps the
  relief at a quarter of its contrast (sin^2 of half the tilt) and removes the grain.
  """
  h = smooth + mapped
  if wp.length_sq(h) <= 1.0e-12:
    return mapped
  return wp.normalize(h)


@wp.struct
class LayerConstants:
  """A material's static layer constants (Features.layered;
  `core.pipeline.gpu_scene.gpu_scene.LayerTables`, uploaded by
  `context.RendererTables.prepare_layers`).

  Attributes:
    coat_darkening: OpenPBR `coat_darkening` d in [0, 1] (0: an untinted glTF-law coat).
    wrap: cloth wrapped-diffuse width w (0: Lambert; `RaywarpExt.wrap`).
    wrap_tint: the cloth's subsurface tint saturate(tint + NoL) (Filament's cloth model).
    detail_uv: the detail normal map's UV transform applied to the material's base UVs.
    flags: LayerFlag bits.
    ext: packed `SurfaceExt` scalars (0 bytes added to `LaunchParams`).
  """

  coat_darkening: wp.float32
  wrap: wp.float32
  wrap_tint: wp.vec3
  detail_uv: uv_xform
  flags: wp.int32
  ext: SurfaceExt


@wp.struct
class Materials:
  """Material, texture and mesh-attribute arrays read by surface evaluation."""

  # Model:
  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  # Texel map per material and TexRole (scale * texel + bias, `types.tex_affine`).
  material_tex_affine: wp.array3d[tex_affine]
  # Texture variation per material (u, v offset, UV rotation, hue; `material.tex_variation`).
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  # The run-time texture taps (`Toggles.anisotropy`; read by a build reading them at run time).
  texture_taps: int
  # The build word's copy (`kernels/abi/toggles.py`, `tiers.word`): every bound bit but the
  # geometry's (`GEO_*`), which an OptiX module binds (`trace/optix/device/params.bound_words`);
  # unread without bound bits. The first half (the second: `GeometryFields.bits2`, copied into
  # `Surface.bits2`).
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  # World-projected UV map per material (Features.world_uv; zeros: mesh UVs).
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  # Render context:
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  material_shading: wp.array1d[wp.int32]
  instance_shading: wp.array2d[wp.int32]
  # Light standing for each instance's emission (emissive panels turned into lights), -1 none:
  # GI probe rays and reflection rays skip that emission while the light is active.
  instance_emitter_light: wp.array1d[wp.int32]
  material_mirror: wp.array2d[wp.float32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  # Texel layout per texture (`types.TEX_LAYOUT_*`, `texture.apply_layout`).
  tex_layout: wp.array1d[wp.int32]
  # Vertex colors (read only with Features.vertex_colors; per-mesh address: `MeshAdr.color`)
  # and per-face corner indices (aligned with `mesh_face`); the instances whose
  # material reads them: `ShadingFlag.VERTEX_COLOR` of `instance_shading`.
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  # The alpha test's own tables (`trace/accel/cutout.py`): an OptiX shaded build's geometry holds
  # its carrier as `GeometryFields.cut` (one copy of the shared texture / UV tables in its launch
  # parameters, `trace/optix/device/params.py`). Cutoff per material (0: no test); the live-material
  # UV mappings (empty without Features.live_material_uv).
  material_alpha_cutoff: wp.array2d[wp.float32]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  mip_coverage: wp.float32
  # Per (world, instance), its material's optics rows (`pipeline/upload/optics.py`, (1 or nworld,
  # max(ninstance, 1), OPTICS_ROWS)):
  # Beer-Lambert extinction and refraction index, read at transmissive layers; the rows a
  # surface's ShadingFlag.OPTICS bit selects (run-time data, no kernel key).
  instance_optics: wp.array2d[wp.vec4]
  # Packed per-world / per-material surface realism descriptor (`SurfaceExt`, (0, 0) when off).
  surface_ext: wp.array2d[SurfaceExt]


@wp.struct
class RoughDiffuseMaterials:
  """`Materials` plus the EON diffuse-roughness tables (Features.diffuse_roughness)."""

  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  material_tex_affine: wp.array3d[tex_affine]
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  # The run-time texture taps (`Toggles.anisotropy`; read by a build reading them at run time).
  texture_taps: int
  # The build word's copy (`kernels/abi/toggles.py`, `tiers.word`): every bound bit but the
  # geometry's (`GEO_*`), which an OptiX module binds (`trace/optix/device/params.bound_words`);
  # unread without bound bits. The first half (the second: `GeometryFields.bits2`, copied into
  # `Surface.bits2`).
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  material_shading: wp.array1d[wp.int32]
  instance_shading: wp.array2d[wp.int32]
  instance_emitter_light: wp.array1d[wp.int32]
  material_mirror: wp.array2d[wp.float32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  tex_layout: wp.array1d[wp.int32]
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  material_alpha_cutoff: wp.array2d[wp.float32]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  mip_coverage: wp.float32
  # Per (world, instance), its material's optics rows (`pipeline/upload/optics.py`, (1 or nworld,
  # max(ninstance, 1), OPTICS_ROWS)):
  # Beer-Lambert extinction and refraction index, read at transmissive layers; the rows a
  # surface's ShadingFlag.OPTICS bit selects (run-time data, no kernel key).
  instance_optics: wp.array2d[wp.vec4]
  surface_ext: wp.array2d[SurfaceExt]
  material_diffuse_roughness: wp.array2d[wp.float32]
  material_diffuse_source: wp.array1d[wp.vec2]


@wp.struct
class WeightedMaterials:
  """`Materials` plus the specular-weight tables (Features.specular_weight)."""

  # Model:
  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  # Texel map per material and TexRole (scale * texel + bias, `types.tex_affine`).
  material_tex_affine: wp.array3d[tex_affine]
  # Texture variation per material (u, v offset, UV rotation, hue; `material.tex_variation`).
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  # The run-time texture taps (`Toggles.anisotropy`; read by a build reading them at run time).
  texture_taps: int
  # The build word's copy (`kernels/abi/toggles.py`, `tiers.word`): every bound bit but the
  # geometry's (`GEO_*`), which an OptiX module binds (`trace/optix/device/params.bound_words`);
  # unread without bound bits. The first half (the second: `GeometryFields.bits2`, copied into
  # `Surface.bits2`).
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  # World-projected UV map per material (Features.world_uv; zeros: mesh UVs).
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  # Render context:
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  material_shading: wp.array1d[wp.int32]
  instance_shading: wp.array2d[wp.int32]
  # Light standing for each instance's emission (emissive panels turned into lights), -1 none:
  # GI probe rays and reflection rays skip that emission while the light is active.
  instance_emitter_light: wp.array1d[wp.int32]
  material_mirror: wp.array2d[wp.float32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  # Texel layout per texture (`types.TEX_LAYOUT_*`, `texture.apply_layout`).
  tex_layout: wp.array1d[wp.int32]
  # Vertex colors (read only with Features.vertex_colors; per-mesh address: `MeshAdr.color`)
  # and per-face corner indices (aligned with `mesh_face`); the instances whose
  # material reads them: `ShadingFlag.VERTEX_COLOR` of `instance_shading`.
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  material_alpha_cutoff: wp.array2d[wp.float32]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  mip_coverage: wp.float32
  # Per (world, instance), its material's optics rows (`pipeline/upload/optics.py`, (1 or nworld,
  # max(ninstance, 1), OPTICS_ROWS)):
  # Beer-Lambert extinction and refraction index, read at transmissive layers; the rows a
  # surface's ShadingFlag.OPTICS bit selects (run-time data, no kernel key).
  instance_optics: wp.array2d[wp.vec4]
  surface_ext: wp.array2d[SurfaceExt]
  material_specular_weight: wp.array2d[wp.float32]


@wp.struct
class RoughWeightedMaterials:
  """`Materials` plus the EON and the specular-weight tables (both Features flags)."""

  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  material_tex_affine: wp.array3d[tex_affine]
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  # The run-time texture taps (`Toggles.anisotropy`; read by a build reading them at run time).
  texture_taps: int
  # The build word's copy (`kernels/abi/toggles.py`, `tiers.word`): every bound bit but the
  # geometry's (`GEO_*`), which an OptiX module binds (`trace/optix/device/params.bound_words`);
  # unread without bound bits. The first half (the second: `GeometryFields.bits2`, copied into
  # `Surface.bits2`).
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  material_shading: wp.array1d[wp.int32]
  instance_shading: wp.array2d[wp.int32]
  instance_emitter_light: wp.array1d[wp.int32]
  material_mirror: wp.array2d[wp.float32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  tex_layout: wp.array1d[wp.int32]
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  material_alpha_cutoff: wp.array2d[wp.float32]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  mip_coverage: wp.float32
  # Per (world, instance), its material's optics rows (`pipeline/upload/optics.py`, (1 or nworld,
  # max(ninstance, 1), OPTICS_ROWS)):
  # Beer-Lambert extinction and refraction index, read at transmissive layers; the rows a
  # surface's ShadingFlag.OPTICS bit selects (run-time data, no kernel key).
  instance_optics: wp.array2d[wp.vec4]
  surface_ext: wp.array2d[SurfaceExt]
  material_specular_weight: wp.array2d[wp.float32]
  material_diffuse_roughness: wp.array2d[wp.float32]
  material_diffuse_source: wp.array1d[wp.vec2]


@wp.struct
class LayeredMaterials:
  """The carrier of the layered lobes (Features.layered: anisotropy, fuzz, the OpenPBR coat,
  detail normals), a superset of `RoughWeightedMaterials` whose EON / specular-weight arrays are
  placeholders unless their own Features flags are on (their accessors are compiled out)."""

  mesh_adr: wp.array1d[MeshAdr]
  mesh_vert: wp.array1d[wp.vec3]
  mesh_normal: wp.array1d[wp.uint32]
  mesh_face: wp.array1d[wp.vec3i]
  material_texture: wp.array3d[wp.int32]
  material_tex_affine: wp.array3d[tex_affine]
  material_tex_variation: wp.array2d[wp.vec4]
  material_tex_uniform: wp.array2d[bool]
  # The run-time texture taps (`Toggles.anisotropy`; read by a build reading them at run time).
  texture_taps: int
  # The build word's copy (`kernels/abi/toggles.py`, `tiers.word`): every bound bit but the
  # geometry's (`GEO_*`), which an OptiX module binds (`trace/optix/device/params.bound_words`);
  # unread without bound bits. The first half (the second: `GeometryFields.bits2`, copied into
  # `Surface.bits2`).
  bits: wp.int32
  material_tex_repeat: wp.array2d[wp.vec2]
  material_uv_world: wp.array2d[uv_xform]
  material_emission: wp.array2d[wp.float32]
  mesh_facetexcoord: wp.array1d[wp.vec3i]
  mesh_facenormal: wp.array1d[wp.vec3i]
  mesh_texcoord: wp.array1d[wp.vec2s]
  material_base_metalness: wp.array2d[wp.float32]
  material_specular_roughness: wp.array2d[wp.float32]
  material_reflectance: wp.array2d[wp.float32]
  material_shading: wp.array1d[wp.int32]
  instance_shading: wp.array2d[wp.int32]
  instance_emitter_light: wp.array1d[wp.int32]
  material_mirror: wp.array2d[wp.float32]
  textures: wp.array1d[wp.Texture2D]
  tex_size: wp.array1d[wp.vec2]
  tex_layout: wp.array1d[wp.int32]
  mesh_facecolor: wp.array1d[wp.vec3i]
  mesh_color: wp.array1d[wp.vec4]
  material_alpha_cutoff: wp.array2d[wp.float32]
  material_uv_mapping: wp.array1d[MaterialUvMapping]
  mesh_uv_second: wp.array1d[wp.vec2i]
  mip_coverage: wp.float32
  # Per (world, instance), its material's optics rows (`pipeline/upload/optics.py`, (1 or nworld,
  # max(ninstance, 1), OPTICS_ROWS)):
  # Beer-Lambert extinction and refraction index, read at transmissive layers; the rows a
  # surface's ShadingFlag.OPTICS bit selects (run-time data, no kernel key).
  instance_optics: wp.array2d[wp.vec4]
  surface_ext: wp.array2d[SurfaceExt]
  material_specular_weight: wp.array2d[wp.float32]
  material_diffuse_roughness: wp.array2d[wp.float32]
  material_diffuse_source: wp.array1d[wp.vec2]
  # (world, material) OpenPBR anisotropy a in [-1, 1] (a < 0: the stretch turned a quarter turn,
  # Filament's signed convention) and the stretch direction's rotation [rad] from dp/du.
  material_specular_anisotropy: wp.array2d[wp.vec2]
  # (world, material) fuzz (weight F, Charlie roughness α) and its color.
  material_fuzz: wp.array2d[wp.vec2]
  material_fuzz_color: wp.array2d[wp.vec3]
  # (world, material) OpenPBR coat color (transmittance² at normal incidence) and coat IOR.
  material_coat_color: wp.array2d[wp.vec3]
  material_coat_ior: wp.array2d[wp.float32]
  # Static per-material layer constants (`LayerConstants`).
  material_layer: wp.array1d[LayerConstants]
  # The fuzz lobe's directional albedo table (`ibl.cloth_texture`).
  cloth_lut: wp.Texture2D
  # Per-vertex UV tangents (xyz, w: bitangent handedness), addressed like `mesh_normal`
  # (`MeshAdr.normal`, `mesh_facenormal`); empty without Features.specular_anisotropy.
  mesh_tangent: wp.array1d[wp.uint32]


# A closed set: every callable receives the carrier selected by the same Features.
type MaterialTables = Materials | RoughDiffuseMaterials | WeightedMaterials | RoughWeightedMaterials | LayeredMaterials


@specialize
def material_type(*, diffuse_roughness: bool, specular_weight: bool = False, layered: bool = False) -> type[MaterialTables]:
  """Concrete material layout of the compiled shading feature set (`layered`: Features.layered,
  the one carrier holding every optional array)."""
  if layered:
    return LayeredMaterials
  if specular_weight:
    return RoughWeightedMaterials if diffuse_roughness else WeightedMaterials
  return RoughDiffuseMaterials if diffuse_roughness else Materials


# diffuse_parameters(mats, worldid, material_id) -> (EON roughness, base weight); the carrier is
# the one `material_type` selects for the same Features.
type DiffuseParameters = Callable[[MaterialTables, int, int], wp.vec2]


@wp.func(inline=True)
@device_generic
def _diffuse_parameters[M: RoughDiffuseMaterials | RoughWeightedMaterials | LayeredMaterials](
  # Model:
  mats: M,
  # In:
  worldid: int,
  material_id: int,
) -> wp.vec2:
  """(EON roughness, base weight) of material `material_id`: (0, 1), the Lambert lobe, without a
  rough-diffuse table, an eligible substrate or a valid roughness."""
  if material_id < 0 or mats.material_diffuse_roughness.shape[1] == 0:
    return wp.vec2(0.0, 1.0)
  source = mats.material_diffuse_source[material_id]
  if source[1] == 0.0 or source[0] == 0.0:
    return wp.vec2(0.0, 1.0)
  roughness = material_value(mats.material_diffuse_roughness, worldid, material_id, 0.0)
  if not wp.isfinite(roughness) or roughness < 0.0 or roughness > 1.0:
    roughness = 0.0  # Lambert; the asynchronous range validator reports the invalid input.
  return wp.vec2(roughness, source[0])


@wp.func(inline=True)
@device_generic
def _no_diffuse_parameters[M: MaterialTables](
  # Model:
  _mats: M,
  # In:
  _worldid: int,
  _material_id: int,
) -> wp.vec2:
  """(0, 1): the Lambert lobe (builds without Features.diffuse_roughness)."""
  return wp.vec2(0.0, 1.0)


@specialize
def diffuse_parameters(*, enabled: bool) -> DiffuseParameters:
  """The EON parameters' accessor of Features.diffuse_roughness `enabled` (its carrier, from
  `material_type`, holds the tables), else the Lambert lobe's constant."""
  if enabled:
    # Same compile-time condition as material_type and the launch-param factory.
    return cast(DiffuseParameters, _diffuse_parameters)
  return _no_diffuse_parameters


# specular_weight(mats, worldid, mat_id) -> (weight, ShadingFlag model bits).
type SpecularWeight = Callable[[MaterialTables, int, int], tuple[float, int]]


@wp.func(inline=True)
@device_generic
def _specular_weight[M: WeightedMaterials | RoughWeightedMaterials | LayeredMaterials](
  # Model:
  mats: M,
  # In:
  worldid: int,
  mat_id: int,
) -> tuple[float, int]:
  """(canonical specular weight, ShadingFlag model bits) of material `mat_id` (weight 1 without a
  material; an invalid weight reads 0)."""
  flags = wp.int32(0)
  if mat_id >= 0 and mat_id < mats.material_shading.shape[0]:
    flags = mats.material_shading[mat_id]
  value = material_value(mats.material_specular_weight, worldid, mat_id, 1.0)
  if not wp.isfinite(value) or value < 0.0:
    return 0.0, flags  # The asynchronous range validator reports the invalid input.
  return value, flags


@wp.func(inline=True)
@device_generic
def _unit_specular_weight[M: MaterialTables](
  # Model:
  _mats: M,
  # In:
  _worldid: int,
  _mat_id: int,
) -> tuple[float, int]:
  """(1, no model bits) (builds without Features.specular_weight)."""
  return 1.0, 0


@specialize
def specular_weight_parameter(*, enabled: bool) -> SpecularWeight:
  """The specular weight's accessor of Features.specular_weight `enabled` (its carrier, from
  `material_type`, holds the tables), else the unit weight."""
  if enabled:
    return cast(SpecularWeight, _specular_weight)
  return _unit_specular_weight


@wp.struct
class Lobes:
  """BRDF inputs of a surface seen at NoV (Filament's split-sum terms).

  Attributes:
    perceptual_roughness: clamped perceptual roughness.
    alpha: GGX roughness (perceptual_roughness²).
    f0: specular reflectance at normal incidence.
    f90: specular reflectance at grazing incidence.
    energy_comp: multiscatter energy compensation of the specular lobe.
    spec_albedo: directional albedo of the specular lobe.
    diffuse_color: diffuse albedo weighted by (1 - metallic)(1 - spec_albedo): Lambert's, or EON's
      directional albedo at NoV for a rough diffuse lobe (`diffuse_roughness` > 0).
    coat: clearcoat weight (0: none; Features.clearcoat).
    coat_alpha: the coat's GGX roughness.
    coat_roughness: the coat's clamped perceptual roughness.
    coat_albedo: coat weight x the coat lobe's directional albedo at NoV: the base's ambient
      light is scaled by 1 - coat_albedo.
    diffuse_roughness: the EON lobe's roughness (0: Lambert's; Features.diffuse_roughness).
    diffuse_single, diffuse_multi: its view factors (`openpbr_lobes.eon_split`), weighted.
    bits, bits2: the build word's copy (`Surface`'s), read by the bound gates of the lobes' users.
  """

  bits: wp.int32
  bits2: wp.int32
  instance_id: wp.int32
  perceptual_roughness: wp.float32
  alpha: wp.float32
  f0: wp.vec3
  f90: wp.vec3
  energy_comp: wp.vec3
  spec_albedo: wp.vec3
  diffuse_color: wp.vec3
  coat: wp.float32
  coat_alpha: wp.float32
  coat_roughness: wp.float32
  coat_albedo: wp.float32
  diffuse_roughness: float
  diffuse_single: wp.vec3
  diffuse_multi: wp.vec3
  # Anisotropic GGX (Features.specular_anisotropy): a in [0, 1] (0: isotropic), (α_t, α_b), the
  # world frame (tangent, bitangent) the lobe is stretched in.
  anisotropy: float
  alpha_t: float
  alpha_b: float
  tangent: wp.vec3
  bitangent: wp.vec3
  # Fuzz (Features.fuzz): weight F, Charlie α, color, albedo E = min(E_fuzz(NoV), 1), the direct
  # lobe's normalisation min(1, 1 / E_fuzz(NoV)) and the layers below's scale 1 - F E.
  fuzz_weight: float
  fuzz_alpha: float
  fuzz_color: wp.vec3
  fuzz_albedo: float
  fuzz_norm: float
  under_fuzz: float
  # Cloth wrapped diffuse width (0: Lambert) and tint.
  wrap: float
  wrap_tint: wp.vec3
  # Coat F0 (COAT_F0 without Features.coat_layer), its law, color (T² at normal incidence),
  # IOR, and the base's darkening lerp(1, Δ, C d) (vec3(1): none).
  coat_f0: float
  coat_openpbr: bool
  coat_color: wp.vec3
  coat_ior: float
  coat_darkening: wp.vec3
  # The coat's shading normal and its NoV (Features.coat_normal; else the base's).
  coat_normal: wp.vec3
  coat_nov: float
  # OpenPBR F82-tint grazing colour for metals (active when `has_f82_tint` is True so
  # zero-initialized `Lobes()` stays standard Schlick) and metalness.
  has_f82_tint: bool
  f82_tint: wp.vec3
  metallic: wp.float32
  # Thin-walled foliage translucency & SSS diffusion inputs carried into light / ambient loops.
  subsurface_weight: wp.float32
  subsurface_color: wp.vec3
  thin_walled: bool
  back_origin: wp.vec3
  thin_walled_diffuse: wp.vec3


# shading_lobes(dfg_lut, surface, nov) -> Lobes (`make_shading_lobes`).
type ShadingLobes = Callable[[wp.Texture2D, Surface, float], Lobes]


@specialize
def make_shading_lobes(  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
  *,
  specular_curve: bool,
  clearcoat: bool,
  specular_layers: bool,
  diffuse_roughness: bool = False,
  specular_weight: bool = False,
  specular_anisotropy: bool = False,
  fuzz: bool = False,
  coat_layer: bool = False,
  coat_normal: bool = False,
  unlit_emission: bool = False,
  bound: int = 0,
):
  """shading_lobes(dfg_lut, surface, nov) -> Lobes.

  `specular_curve` reads the surface's F90 (Features.specular_curve), else F90 = 1; `clearcoat`
  the coat (Features.clearcoat), else no coat; `specular_layers` (Features.transmissive): a
  surface flagged `specular_only` (a translucent layer of a transmissive material) keeps its
  Fresnel-weighted specular, its diffuse lobe (direct, ambient, GI) weighted by its opacity
  1 - t, and the transmission to the next layer. `specular_weight` scales the metal coefficients
  after computing the existing compensation, and removes the index-matched dielectric; native
  authored models retain their coefficients. Mixed-metal compensation and nonzero dielectric
  Fresnel remain approximate.
  The layered lobes (`specular_anisotropy`, `fuzz`, `coat_layer`, `coat_normal`: their Features
  flags) are `_anisotropic_lobe`, `_fuzz_lobe` and `_coat_lobe`'s. `unlit_emission` (its
  Features flag): an unlit surface (`Surface.unlit`) has no specular lobe (F0 = F90 = 0) and a
  black base, so no light reaches it. `bound` (Features.bound): the lobes of the bound classes and
  the specular curve read the build word (`Surface.bits`).
  """
  gate = toggles.bound_on(bound)
  field = toggles.bound_on(bound, high=True)  # the specular weight's field bit (`toggles.MAT_SPECULAR_WEIGHT`)

  @wp.func(inline=not (fuzz or specular_anisotropy))
  def shading_lobes(  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
    # Model:
    dfg_lut: wp.Texture2D,
    # In:
    surface: Surface,
    nov: wp.float32,
  ) -> Lobes:
    """The BRDF lobes of `surface` seen at NoV `nov` (split-sum DFG terms from `dfg_lut`)."""
    lobes = Lobes()
    lobes.bits = surface.bits
    lobes.bits2 = surface.bits2
    lobes.instance_id = surface.instance_id
    materials_on = False
    if wp.static(specular_weight or diffuse_roughness):
      materials_on = gate(surface.bits, wp.static(toggles.CLASS_MATERIALS))
    layered_on = False
    if wp.static(specular_anisotropy or fuzz or coat_layer or coat_normal):
      layered_on = gate(surface.bits, wp.static(toggles.CLASS_LAYERS))
    pr, alpha = brdf.roughness_to_alpha(surface.perceptual_roughness)
    if wp.static(specular_anisotropy):
      # Widen isotropic roughness for deferred spec-AA BEFORE `sample_dfg` / `energy_comp` /
      # `diffuse_color` (including degenerate-tangent fallback where `anisotropy == 0`);
      # `_anisotropic_lobe` reads raw `surface.perceptual_roughness` for the `(at, ab)` split.
      if surface.spec_aa_var > 0.0:
        alpha = wp.sqrt(wp.min(alpha * alpha + surface.spec_aa_var, 1.0))
        pr = wp.sqrt(alpha)
    lobes.perceptual_roughness = pr
    lobes.alpha = alpha
    lobes.metallic = surface.metallic
    sc = surface.specular_color
    has_tint = surface.has_specular_color and (sc[0] != 1.0 or sc[1] != 1.0 or sc[2] != 1.0)
    if has_tint:
      lobes.f0 = brdf.surface_f0_tinted(surface.base_color, surface.metallic, surface.reflectance, sc)
      lobes.f82_tint = brdf.f82_tint_for_surface(surface.metallic, sc)
      lobes.has_f82_tint = surface.metallic > 0.0
    else:
      lobes.f0 = brdf.surface_f0(surface.base_color, surface.metallic, surface.reflectance)
      lobes.f82_tint = wp.vec3(1.0)
      lobes.has_f82_tint = False
    lobes.subsurface_weight = surface.subsurface_weight
    lobes.subsurface_color = surface.subsurface_color
    lobes.thin_walled = surface.thin_walled
    lobes.back_origin = surface.back_origin
    dfg_ms = ibl.sample_dfg_ms(dfg_lut, nov, pr)
    dfg = wp.vec2(dfg_ms[0], dfg_ms[1])
    f90_d = wp.vec3(1.0)
    f0_m = surface.base_color
    f90_m = wp.vec3(1.0)
    curve = False
    if wp.static(specular_curve):
      curve = gate(surface.bits, wp.static(toggles.SCENE_SPECULAR_CURVE))
    if curve:
      lobes.f90 = surface.f90
      lobes.spec_albedo = brdf.specular_albedo_rgb(lobes.f0, lobes.f90, dfg)
      if surface.has_specular_curve:
        f90_d = wp.vec3(
          wp.min(2.0 * surface.reflectance * surface.reflectance, 1.0) * wp.max(1.0 - surface.perceptual_roughness, 0.0)
        )
        f90_m = surface.base_color
    else:
      lobes.f90 = wp.vec3(1.0)
      lobes.spec_albedo = brdf.specular_albedo(lobes.f0, dfg)
    if lobes.has_f82_tint:
      unw_albedo = wp.max(
        lobes.spec_albedo - brdf.f82_dip(lobes.f0, lobes.f90, lobes.f82_tint, nov) * dfg[1],
        wp.vec3(0.0),
      )
      lobes.energy_comp = brdf.energy_compensation_openpbr_f82(lobes.f0, lobes.f90, lobes.f82_tint, dfg_ms, unw_albedo)
    else:
      lobes.energy_comp = brdf.energy_compensation_openpbr(lobes.f0, lobes.f90, dfg_ms, lobes.spec_albedo)
    if wp.static(specular_weight):
      # Off in the word, the weight was never read (`evaluate.eval_surface`): the scene build's
      # unweighted lobes.
      weighted = materials_on and field(surface.bits2, wp.static(toggles.MAT_SPECULAR_WEIGHT))
      if weighted and not surface.preserve_specular_coefficients:
        weighted_f0, weighted_f90 = brdf.weighted_fresnel(
          surface.base_color, surface.metallic, surface.reflectance, surface.specular_weight
        )
        if has_tint:
          d_scalar = wp.static(brdf.DIELECTRIC_F0_SCALE) * surface.reflectance * surface.reflectance
          f0_d_t = wp.vec3(
            wp.clamp(d_scalar * sc[0], 0.0, 1.0),
            wp.clamp(d_scalar * sc[1], 0.0, 1.0),
            wp.clamp(d_scalar * sc[2], 0.0, 1.0),
          )
          weighted_f0 = surface.base_color * (surface.metallic * surface.specular_weight) + f0_d_t * (1.0 - surface.metallic)
        lobes.f0 = weighted_f0
        lobes.f90 = weighted_f90
        lobes.spec_albedo = brdf.specular_albedo_rgb(lobes.f0, lobes.f90, dfg)
        f90_d = wp.vec3(wp.where(surface.reflectance > 0.0, 1.0, 0.0))
        f0_m = surface.base_color * surface.specular_weight
        f90_m = wp.vec3(surface.specular_weight)
    if lobes.has_f82_tint:
      # Apply OpenPBR F82-tint grazing dip to the split-sum IBL specular directional albedo.
      lobes.spec_albedo = wp.max(
        lobes.spec_albedo - brdf.f82_dip(lobes.f0, lobes.f90, lobes.f82_tint, nov) * dfg[1],
        wp.vec3(0.0),
      )
    if wp.static(unlit_emission):
      if surface.unlit:
        lobes.f0 = wp.vec3(0.0)
        lobes.f90 = wp.vec3(0.0)
        lobes.spec_albedo = wp.vec3(0.0)
        lobes.subsurface_weight = 0.0
        f90_d = wp.vec3(0.0)
        f0_m = wp.vec3(0.0)
        f90_m = wp.vec3(0.0)
    # Energy-conserving coupling: the diffuse lobe gets what the dielectric's compensated
    # (multiscatter) specular leaves, E_ss x the compensation (a white non-absorbing dielectric's
    # furnace albedo is exactly 1); a partly metallic surface blends its two specular albedos
    # (`_metal_mix`).
    reflected, comp = _metal_mix(surface, lobes, dfg_ms, f90_d, f0_m, f90_m, nov)
    lobes.energy_comp = comp
    lobes.diffuse_color = brdf.coupled_diffuse(surface.base_color, surface.metallic, reflected)
    if wp.static(diffuse_roughness):
      if materials_on and surface.diffuse_roughness > 0.0 and surface.metallic < 1.0:
        lobes.diffuse_roughness = surface.diffuse_roughness
        # EON's substrate albedo is physical [0,1], including texture/instance modulation.
        rho = surface.base_color / surface.diffuse_base_weight
        rho = wp.vec3(wp.clamp(rho[0], 0.0, 1.0), wp.clamp(rho[1], 0.0, 1.0), wp.clamp(rho[2], 0.0, 1.0))
        weight = (wp.vec3(1.0) - reflected) * ((1.0 - surface.metallic) * surface.diffuse_base_weight)
        # The diffuse albedo every integrated light (image-based, GI probes, LTC area lights)
        # scales: EON's exact directional albedo at NoV (exact under uniform radiance; the
        # analytic albedo ratio over Lambert's integral elsewhere). Punctual lights evaluate the
        # lobe itself from its view factors (`openpbr_lobes.eon_eval_split`: per light only what
        # depends on it).
        lobes.diffuse_color = wp.cw_mul(openpbr_lobes.eon_albedo(rho, lobes.diffuse_roughness, nov), weight)
        single, multi = openpbr_lobes.eon_split(rho, lobes.diffuse_roughness, nov)
        lobes.diffuse_single = wp.cw_mul(single, weight)
        lobes.diffuse_multi = wp.cw_mul(multi, weight)
    if wp.static(specular_layers):
      if surface.specular_only:
        # OpenPBR's base mixes diffuse and transmission by t; the layer's opacity is 1 - t (the
        # transmitted share passes to the next layer: `layer.composite_transmissive`).
        lobes.diffuse_color = lobes.diffuse_color * surface.alpha
        if wp.static(diffuse_roughness):  # zero without the materials class
          lobes.diffuse_single = lobes.diffuse_single * surface.alpha
          lobes.diffuse_multi = lobes.diffuse_multi * surface.alpha
    if surface.thin_walled and lobes.subsurface_weight > 0.0:
      # OpenPBR 1.1 thin-walled foliage energy conservation: front reflection gets `(1 - w) * base`;
      # back-side translucency uses `w * subsurface_color` coupled by `(1 - metallic)*(1 - E_spec)`
      # (stored in `thin_walled_diffuse` so `base_color` never multiplies `subsurface_color`).
      w_sss = wp.clamp(lobes.subsurface_weight, 0.0, 1.0)
      lobes.thin_walled_diffuse = brdf.coupled_diffuse(wp.vec3(1.0), surface.metallic, reflected)
      lobes.diffuse_color = lobes.diffuse_color * (1.0 - w_sss)
      if wp.static(diffuse_roughness):
        lobes.diffuse_single = lobes.diffuse_single * (1.0 - w_sss)
        lobes.diffuse_multi = lobes.diffuse_multi * (1.0 - w_sss)
    if wp.static(specular_anisotropy):
      if layered_on:
        lobes = _anisotropic_lobe(surface, lobes)
    if wp.static(fuzz):
      if layered_on:
        if wp.static(unlit_emission) and surface.unlit:
          lobes.under_fuzz = 1.0
          lobes.fuzz_norm = 1.0
          lobes.fuzz_weight = 0.0
          lobes.wrap = 0.0
        else:
          lobes = _fuzz_lobe(surface, lobes)
    coated = False
    if wp.static(clearcoat):
      coated = gate(surface.bits, wp.static(toggles.CLASS_COAT))
    if coated:
      if surface.clearcoat > 0.0 and not (wp.static(unlit_emission) and surface.unlit):
        openpbr = False
        if wp.static(coat_layer or coat_normal):
          openpbr = layered_on
        if openpbr:
          lobes = _coat_lobe(dfg_lut, surface, lobes)
        else:
          pr_c, alpha_c = brdf.roughness_to_alpha(surface.clearcoat_roughness)
          dfg_c = ibl.sample_dfg(dfg_lut, nov, pr_c)
          lobes.coat = surface.clearcoat
          lobes.coat_alpha = alpha_c
          lobes.coat_roughness = pr_c
          lobes.coat_albedo = surface.clearcoat * (dfg_c[0] * wp.static(1.0 - COAT_F0) + dfg_c[1] * wp.static(COAT_F0))
    return lobes

  return shading_lobes


@wp.func
def _metal_mix(
  # In:
  surface: Surface,
  lobes: Lobes,
  dfg_ms: wp.vec4,
  f90_d: wp.vec3,
  f0_m: wp.vec3,
  f90_m: wp.vec3,
  nov: wp.float32,
) -> tuple[wp.vec3, wp.vec3]:
  """(the dielectric lobe's compensated albedo E_d ec_d: what the diffuse lobe is coupled to, the
  specular lobe's compensation) of a surface of metalness m. A metal / dielectric mix is two lobes:
  its specular albedo is (1 - m) E_d ec_d + m E_m ec_m, its diffuse (1 - m)(1 - E_d ec_d). One
  GGX lobe of the mixed F0 has the albedo E(F0) (linear in F0) but a compensation ec(F0) and a
  coupling 1 - E(F0) ec(F0) that are not: a white half-metal kept 69-76 % of a white furnace.
  The dielectric lobe uses its own grazing `f90_d` (no metallic grazing leak) and the metal lobe
  computes Adobe OpenPBR 1.1 multi-scatter compensation from its unweighted `surface.base_color`
  (with OpenPBR F82 edge-tint dip applied when `lobes.has_f82_tint` so partial metals keep their
  grazing dip in IBL) so energy conservation and `metallic -> 1.0` continuity hold under
  `specular_weight` / `specular_curve`."""
  m = surface.metallic
  dfg = wp.vec2(dfg_ms[0], dfg_ms[1])
  d_scalar = wp.static(brdf.DIELECTRIC_F0_SCALE) * surface.reflectance * surface.reflectance
  f0_d = wp.vec3(d_scalar)
  if surface.has_specular_color:
    sc = surface.specular_color
    f0_d = wp.vec3(
      wp.clamp(d_scalar * sc[0], 0.0, 1.0),
      wp.clamp(d_scalar * sc[1], 0.0, 1.0),
      wp.clamp(d_scalar * sc[2], 0.0, 1.0),
    )
  spec_d = brdf.specular_albedo_rgb(f0_d, f90_d, dfg)
  comp_d = brdf.energy_compensation_openpbr(f0_d, f90_d, dfg_ms, spec_d)
  reflected = wp.cw_mul(spec_d, comp_d)
  reflected = wp.min(wp.max(reflected, wp.vec3(0.0)), wp.vec3(1.0))
  comp = lobes.energy_comp
  if m > 0.0 and m < 1.0:
    spec_m = brdf.specular_albedo_rgb(f0_m, f90_m, dfg)
    f90_m_unw = wp.where(
      surface.has_specular_curve and surface.preserve_specular_coefficients, surface.base_color, wp.vec3(1.0)
    )
    unw_m = brdf.specular_albedo_rgb(surface.base_color, f90_m_unw, dfg)
    if lobes.has_f82_tint:
      spec_m = wp.max(spec_m - brdf.f82_dip(f0_m, f90_m, surface.specular_color, nov) * dfg[1], wp.vec3(0.0))
      unw_m = wp.max(
        unw_m - brdf.f82_dip(surface.base_color, f90_m_unw, surface.specular_color, nov) * dfg[1], wp.vec3(0.0)
      )
      comp_m = brdf.energy_compensation_openpbr_f82(
        surface.base_color, f90_m_unw, surface.specular_color, dfg_ms, unw_m
      )
    else:
      comp_m = brdf.energy_compensation_openpbr(surface.base_color, f90_m_unw, dfg_ms, unw_m)
    e_m = wp.cw_mul(spec_m, comp_m)
    target = reflected * (1.0 - m) + e_m * m
    albedo = lobes.spec_albedo
    c0 = wp.where(albedo[0] > 1.0e-6, target[0] / wp.max(albedo[0], 1.0e-6), comp[0])
    c1 = wp.where(albedo[1] > 1.0e-6, target[1] / wp.max(albedo[1], 1.0e-6), comp[1])
    c2 = wp.where(albedo[2] > 1.0e-6, target[2] / wp.max(albedo[2], 1.0e-6), comp[2])
    comp = wp.vec3(c0, c1, c2)
  return reflected, comp


@specialize
def make_relative_emission(f: Features):
  """relative_emission(relative, surface) -> the emission mode of `surface`
  (`tables.emission_radiance`): `relative` (`Params.relative_emission`), display-relative for an
  unlit material or a display-relative emission (`Surface.display_emission`,
  Features.unlit_emission)."""
  unlit = f.unlit_emission

  @wp.func(inline=True)
  def relative_emission(
    # In:
    relative: int,
    surface: Surface,
  ) -> int:
    """1: display-relative emission, 0: radiance."""
    if wp.static(unlit):
      if surface.display_emission:
        return 1
    return relative

  return relative_emission


def lobes_of(f: Features) -> ShadingLobes:
  """`make_shading_lobes` of every lobe Features `f` compiles in (the camera, reflection-hit and
  probe shading share one lobe model)."""
  return make_shading_lobes(
    specular_weight=f.specular_weight,
    diffuse_roughness=f.diffuse_roughness,
    specular_curve=f.specular_curve,
    clearcoat=f.clearcoat,
    specular_layers=f.transmissive,
    specular_anisotropy=f.specular_anisotropy,
    fuzz=f.fuzz,
    coat_layer=f.coat_layer,
    coat_normal=f.coat_normal,
    unlit_emission=f.unlit_emission,
    bound=f.bound,
  )


@wp.func
def bent_normal(
  # In:
  lobes: Lobes,
  normal: wp.vec3,
  view: wp.vec3,
) -> wp.vec3:
  """The normal the base specular's image-based lookups reflect about: the anisotropic bent
  normal where `Lobes.anisotropy` > 0, else `normal`."""
  if lobes.anisotropy > 0.0:
    return brdf.anisotropic_bent_normal(
      view, normal, lobes.tangent, lobes.bitangent, lobes.anisotropy, lobes.perceptual_roughness
    )
  return normal


@wp.func
def _anisotropic_lobe(
  # In:
  surface: Surface,
  lobes: Lobes,
) -> Lobes:
  """`lobes` with the anisotropic GGX roughness (α_t, α_b) of `surface.anisotropy` (OpenPBR's
  mapping, `brdf.anisotropic_alpha`) in the surface's tangent frame; adds deferred geometric
  curvature variance `surface.spec_aa_var` in quadrature AFTER the split from the raw roughness so
  `(1 - a)` never crushes AA variance."""
  if surface.anisotropy > 0.0:
    _raw_pr, raw_alpha = brdf.roughness_to_alpha(surface.perceptual_roughness)
    ab = brdf.anisotropic_alpha(raw_alpha, surface.anisotropy)
    k2 = surface.spec_aa_var
    if k2 > 0.0:
      max_at = wp.max(ab[0], 1.0)
      max_ab = wp.max(ab[1], 1.0)
      lobes.alpha_t = wp.min(wp.sqrt(ab[0] * ab[0] + k2), max_at)
      lobes.alpha_b = wp.min(wp.sqrt(ab[1] * ab[1] + k2), max_ab)
      lobes.alpha = wp.sqrt(wp.min(raw_alpha * raw_alpha + k2, 1.0))
      lobes.perceptual_roughness = wp.sqrt(lobes.alpha)
    else:
      lobes.alpha_t = ab[0]
      lobes.alpha_b = ab[1]
    lobes.anisotropy = surface.anisotropy
    lobes.tangent = surface.tangent
    lobes.bitangent = surface.bitangent
  return lobes


@wp.func
def _fuzz_lobe(
  # In:
  surface: Surface,
  lobes: Lobes,
) -> Lobes:
  """`lobes` with the fuzz layer (OpenPBR: F f_fuzz + (1 - F E_fuzz) f_base): the Charlie lobe's
  albedo E = min(E_fuzz, 1), the direct lobe's normalisation min(1, 1 / E_fuzz) (Charlie with
  Neubelt's visibility reflects more than it receives at grazing low roughness: its albedo is
  held at 1) and the scale 1 - F E of every layer below. Also the cloth wrap of the diffuse."""
  lobes.under_fuzz = 1.0
  lobes.fuzz_norm = 1.0
  lobes.wrap = surface.wrap
  lobes.wrap_tint = surface.wrap_tint
  if surface.fuzz_weight > 0.0:
    e = surface.fuzz_albedo
    lobes.fuzz_weight = surface.fuzz_weight
    lobes.fuzz_alpha = wp.max(surface.fuzz_alpha, wp.static(brdf.MIN_CHARLIE_ALPHA))
    lobes.fuzz_color = surface.fuzz_color
    lobes.fuzz_albedo = wp.min(e, 1.0)
    if e > 1.0:
      lobes.fuzz_norm = 1.0 / e
    lobes.under_fuzz = 1.0 - surface.fuzz_weight * lobes.fuzz_albedo
  return lobes


@wp.func
def coat_transmittance(
  # In:
  coat_color: wp.vec3,
  coat_ior: float,
  mu_i: float,
  mu_o: float,
) -> wp.vec3:
  """OpenPBR's coat absorption T^(1 / mu_i' + 1 / mu_o') with T² = `coat_color` (the
  transmittance at normal incidence), mu' the refracted cosines sqrt(1 - (1 - mu²) / η²)."""
  if coat_color[0] >= 0.9999 and coat_color[1] >= 0.9999 and coat_color[2] >= 0.9999:
    return wp.vec3(1.0)
  eta = wp.max(coat_ior, 1.0e-3)
  inv_eta2 = 1.0 / (eta * eta)
  ti = wp.sqrt(wp.max(1.0 - (1.0 - mu_i * mu_i) * inv_eta2, 1.0e-4))
  to = wp.sqrt(wp.max(1.0 - (1.0 - mu_o * mu_o) * inv_eta2, 1.0e-4))
  k = 0.5 * (1.0 / ti + 1.0 / to)
  return wp.vec3(
    wp.pow(wp.max(coat_color[0], 0.0), k), wp.pow(wp.max(coat_color[1], 0.0), k), wp.pow(wp.max(coat_color[2], 0.0), k)
  )


@wp.func
def _coat_lobe(
  # Model:
  dfg_lut: wp.Texture2D,
  # In:
  surface: Surface,
  lobes: Lobes,
) -> Lobes:
  """`lobes` with the coat of its own IOR (Schlick F0((n - 1) / (n + 1))²), normal and, for an
  OpenPBR coat, its darkening of the base lerp(1, (1 - K) / (1 - E_b K), C d) (OpenPBR 1.1:
  K = lerp(F(mu_o), 1 - (1 - E_F(η)) / η², base roughness); E_b the base's albedo at NoV, its
  multiple scattering included)."""
  pr_c, alpha_c = brdf.roughness_to_alpha(surface.clearcoat_roughness)
  lobes.coat_normal = surface.coat_normal
  lobes.coat_nov = surface.coat_nov
  f0 = wp.static(COAT_F0)
  if surface.coat_openpbr:
    f0 = brdf.dielectric_f0(surface.coat_ior)
  dfg_c = ibl.sample_dfg(dfg_lut, surface.coat_nov, pr_c)
  lobes.coat = surface.clearcoat
  lobes.coat_alpha = alpha_c
  lobes.coat_roughness = pr_c
  lobes.coat_f0 = f0
  lobes.coat_albedo = surface.clearcoat * (dfg_c[0] * (1.0 - f0) + dfg_c[1] * f0)
  lobes.coat_openpbr = surface.coat_openpbr
  lobes.coat_color = surface.coat_color
  lobes.coat_ior = wp.max(surface.coat_ior, 1.0e-3)
  lobes.coat_darkening = wp.vec3(1.0)
  if surface.coat_openpbr and surface.coat_darkening > 0.0:
    x = 1.0 - wp.clamp(surface.coat_nov, 0.0, 1.0)
    x2 = x * x
    k_s = f0 + (1.0 - f0) * (x2 * x2 * x)
    eta = wp.max(surface.coat_ior, 1.0e-3)
    k_r = wp.where(
      eta >= 1.0,
      1.0 - (1.0 - brdf.fresnel_average(eta)) / (eta * eta),
      brdf.fresnel_average(1.0 / eta),
    )
    # OpenPBR 1.1 coat darkening: interpolate between specular internal reflection K_s and
    # Lambertian TIR K_r by the diffuse-weighted base roughness (smooth dielectrics scatter
    # hemispherically with roughness 1.0, while metals follow perceptual_roughness).
    e_spec = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)
    e_b = e_spec + lobes.diffuse_color
    spec_lum = wp.clamp((e_spec[0] + e_spec[1] + e_spec[2]) * wp.static(1.0 / 3.0), 0.0, 1.0)
    diff_share = (1.0 - surface.metallic) * (1.0 - spec_lum) * wp.where(surface.specular_only, surface.alpha, 1.0)
    base_roughness = lobes.perceptual_roughness + (1.0 - lobes.perceptual_roughness) * diff_share
    k = wp.clamp(k_s + (k_r - k_s) * base_roughness, 0.0, 0.9999)
    amount = surface.clearcoat * surface.coat_darkening
    for c in range(3):
      delta = (1.0 - k) / wp.max(1.0 - wp.min(e_b[c], 1.0) * k, 1.0e-4)
      lobes.coat_darkening[c] = 1.0 + (delta - 1.0) * amount
  return lobes


@wp.func
def coat_base_scale(
  # In:
  lobes: Lobes,
  nol: float,
) -> wp.vec3:
  """The factor of the layers under the coat for light arriving at NoL `nol` (albedo scaling, the
  same law for direct, area and image-based light): an OpenPBR coat lerp(1, T (1 - E_coat(NoV)), C)
  x its darkening, T its transmittance along both directions; a glTF coat 1 - C E_coat(NoV)."""
  if lobes.coat_openpbr:
    t = coat_transmittance(lobes.coat_color, lobes.coat_ior, nol, lobes.coat_nov)
    return wp.cw_mul(wp.vec3(1.0 - lobes.coat) + t * (lobes.coat - lobes.coat_albedo), lobes.coat_darkening)
  return wp.vec3(1.0 - lobes.coat_albedo)


# layers(lobes, base, coat, coat_nol, fuzz_term) -> radiance (`make_layers`).
type Layers = Callable[[Lobes, wp.vec3, wp.vec3, float, wp.vec3], wp.vec3]


@specialize
def make_layers(*, clearcoat: bool, layered_coat: bool, fuzz: bool, bound: int):
  """layers(lobes, base, coat, coat_nol, fuzz_term) -> the radiance of the layer stack: `base` (the
  base lobes' radiance) under the coat plus the coat lobe's `coat`, under the fuzz layer plus the
  fuzz lobe's `fuzz_term` (OpenPBR's albedo-scaling layering, one law for punctual, area and
  image-based light: only the lobe integrals differ).

  The coat passes `coat_base_scale(lobes, coat_nol)` of the base (`layered_coat`: Features
  coat_layer / coat_normal, the OpenPBR law where `Lobes.coat_openpbr`), else the glTF law
  1 - C E_coat(NoV); the fuzz 1 - F E_fuzz. `clearcoat` / `fuzz`: their Features (each layer
  compiled in only with its Features flag). With `coat` and `fuzz_term` zero it is the attenuation
  the layers apply to anything under them. `bound` (Features.bound): the coat and layers classes
  read the build word (`Lobes.bits`).
  """
  gate = toggles.bound_on(bound)

  @wp.func
  def layers(
    # In:
    lobes: Lobes,
    base: wp.vec3,
    coat: wp.vec3,
    coat_nol: float,
    fuzz_term: wp.vec3,
  ) -> wp.vec3:
    """`base` under the coat and fuzz layers plus their lobes (`make_layers`)."""
    out = base
    layered_on = False
    if wp.static(layered_coat or fuzz):
      layered_on = gate(lobes.bits, wp.static(toggles.CLASS_LAYERS))
    coated = False
    if wp.static(clearcoat):
      coated = gate(lobes.bits, wp.static(toggles.CLASS_COAT))
    if coated:
      if lobes.coat > 0.0:
        openpbr = False
        if wp.static(layered_coat):
          openpbr = layered_on
        if openpbr:
          out = wp.cw_mul(out, coat_base_scale(lobes, coat_nol)) + coat
        else:
          out = out * (1.0 - lobes.coat_albedo) + coat
    if wp.static(fuzz):
      if layered_on and lobes.fuzz_weight > 0.0:
        out = out * lobes.under_fuzz + fuzz_term
    return out

  return layers


def layers_of(f: Features) -> Layers:
  """`make_layers` of the layers Features `f` compiles in."""
  return make_layers(clearcoat=f.clearcoat, layered_coat=f.coat_layer or f.coat_normal, fuzz=f.fuzz, bound=f.bound)


@wp.func(inline=True)
@device_generic
def scalar_emission[M: MaterialTables](
  # Model:
  mats: M,
  # In:
  worldid: wp.int32,
  mat_id: wp.int32,
  base_color: wp.vec3,
  emission: wp.float32,
) -> wp.vec3:
  """Emitted radiance when no emissive texture was sampled (`emission > 0`).

  Host materials with a constant emission color store their normalised RGB tint in
  `material_tex_affine[w, mat_id, TexRole.EMISSIVE]` row 0 with a non-zero sentinel in
  `affine[1][3]`, keeping `TexRole.EMISSIVE` unbound (`texid = -1`, no 1x1 white texture).
  MuJoCo materials leave `TEX_IDENTITY` (`affine[1][3] == 0`) so emission scales `base_color`.
  """
  if mat_id >= 0 and mats.material_tex_affine.shape[0] > 0 and mats.material_tex_affine.shape[2] > wp.static(_ROLE_EMISSIVE):
    affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
    affine = mats.material_tex_affine[affine_world, mat_id, wp.static(_ROLE_EMISSIVE)]
    if affine[1][3] != 0.0:
      return wp.vec3(affine[0][0], affine[0][1], affine[0][2]) * emission
  return base_color * emission
