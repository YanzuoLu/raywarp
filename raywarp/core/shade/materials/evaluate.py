"""What the surface looks like where a ray hit it: its material parameters, textures and shading
normal, assembled from the instance, material and mesh tables.

`make_eval_surface(f)` returns eval_surface(geo, mats, worldid, hit, point, direction, footprint)
-> (Surface, world shading normal): `make_surface_at(f)`'s surface_at of the hit instance's
material and color. surface_at takes the material row, color, shading bits' source and the values
bound over its inputs (`BoundInputs`, a graph leaf's: `shade/materials/graph.py`) explicitly. Both
are composed of named `@wp.func` pieces (not forced inline:
measured on the CPU, `inline=True` on the shading pieces cost 11 % on primitives, 4 % on a
textured glTF asset, by code growth; the compiler inlines what pays):

  flex_surface                      a flex hit's whole surface (`shade/materials/flex.py`)
  instance_surface                  base parameters (instance + material tables)
  layer_inputs                      the layered lobes' material values (`shade/materials/layers.py`)
  shape_normal                      vertex colors and the shading normal
                                    (`shade/materials/shape_normal.py`)
  apply_maps                        the material's texture maps (`uv_frame.py`, `maps.py`)
  finish_surface                    emission, alpha cut-out, clearcoat bits, specular AA, F90,
                                    a transmissive layer's specular-only flag
  coat_frame / layer_frame          the coat's normal, the anisotropy frame and fuzz albedo
                                    (`shade/materials/layers.py`)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import warp as wp

from raywarp._base.types import (
  COAT_ROUGHNESS_SHIFT,
  COAT_WEIGHT_SHIFT,
  DEFAULT_MATERIAL_PARAMS,
  TWO_SIDED,
  LayerFlag,
  ShadingFlag,
  ShapeType,
  TexRole,
)
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  GeometryFields,
  Hit,
  frame_scale,
  instance_pose,
  offset_floor,
  ray_offset,
  world_entry,
)
from raywarp.core.kernels.abi.tables import batched, instance_rgba, material_value, table_row
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials import maps, texture
from raywarp.core.shade.materials.flex import make_flex_surface
from raywarp.core.shade.materials.layers import make_coat_frame, make_layer_frame, make_layer_inputs
from raywarp.core.shade.materials.material import (
  OPAQUE,
  MaterialTables,
  Surface,
  SurfaceExt,
  ambient_normal,
  diffuse_parameters,
  scalar_emission,
  specular_weight_parameter,
)
from raywarp.core.shade.materials.shape_normal import face_viewer, make_shape_normal
from raywarp.core.shade.materials.uv_frame import make_apply_maps
from raywarp.scene.model.shader_graph import Binding

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_TRANSMISSIVE: Final = int(ShadingFlag.TRANSMISSIVE)
_UNLIT: Final = int(ShadingFlag.UNLIT)
_DISPLAY_EMISSION: Final = int(ShadingFlag.DISPLAY_EMISSION)
_EXT_THIN_WALLED: Final = int(LayerFlag.THIN_WALLED)
_EXT_SPECULAR_COLOR: Final = int(LayerFlag.SPECULAR_COLOR)
_MESH: Final = int(ShapeType.MESH)
_SDF: Final = int(ShapeType.SDF)
_FLEX: Final = int(ShapeType.FLEX)

# Filament / Kaplanyan-Hill geometric specular anti-aliasing constants (screen-space variance,
# threshold, and minimum |n.d| floor for grazing projected footprint extent).
_SPECULAR_AA_VARIANCE: Final = 0.15
_SPECULAR_AA_THRESHOLD: Final = 0.2
_SPECULAR_AA_MIN_NOD: Final = 0.08


# Instances without a material: MuJoCo's default material (shininess 0.5 ->
# perceptual roughness 0.5, specular 0.5 -> reflectance 0.5), a dielectric.
_NO_METALLIC: Final = DEFAULT_MATERIAL_PARAMS[0]
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]
_NO_REFLECTANCE: Final = DEFAULT_MATERIAL_PARAMS[2]

# Re-exported from `material` for callers/tests referencing `evaluate.SurfaceExt`.
_REEXPORTS: Final = (SurfaceExt,)

# `BoundInputs.bound` bits of the inputs a surface reads from it (`shader_graph.Binding` k: bit k).
BOUND_BASE_COLOR: Final = 1 << int(Binding.BASE_COLOR)
BOUND_ROUGHNESS: Final = 1 << int(Binding.ROUGHNESS)
BOUND_METALNESS: Final = 1 << int(Binding.METALNESS)
BOUND_EMISSION: Final = 1 << int(Binding.EMISSION)
BOUND_NORMAL: Final = 1 << int(Binding.NORMAL)
BOUND_COAT: Final = 1 << int(Binding.COAT)


@wp.struct
class BoundInputs:
  """Values bound over a material's inputs at one hit (a graph leaf's bindings), read where
  `bound` has the input's bit (`BOUND_*`; zero: the material's own inputs).

  Attributes:
    bound: the `BOUND_*` bits of the bound inputs.
    base_color: the base color (linear RGB), in place of the material's (its alpha stays).
    roughness, metalness: the specular roughness and metalness.
    emission: emitted radiance [nits], in place of the material's emission.
    normal: the world shading normal (unnormalized), in place of the interpolated and mapped one.
    coat: the coat weight.
  """

  bound: wp.int32
  base_color: wp.vec3
  roughness: wp.float32
  metalness: wp.float32
  emission: wp.vec3
  normal: wp.vec3
  coat: wp.float32


@wp.func(inline=True)
@device_generic
def shading_bits[M: MaterialTables](
  # Model:
  mats: M,
  # In:
  worldid: wp.int32,
  instance_id: wp.int32,
  mat_id: wp.int32,
  own: bool,
) -> wp.int32:
  """The `ShadingFlag` bits (and coat bytes) a surface shades with: its instance's (`own`;
  `instance_shading`, under a declared per-world value too), else material `mat_id`'s own
  (`material_shading`: a graph leaf's base material)."""
  if own:
    return batched(mats.instance_shading, worldid, instance_id)
  if mat_id >= 0 and mat_id < mats.material_shading.shape[0]:
    return mats.material_shading[mat_id]
  return 0


@wp.func
def facing(
  # In:
  gmat_t: wp.mat33,
  direction: wp.vec3,
  normal: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.float32]:
  """(ray direction, geometric normal turned to the viewer, side seen) in the shape frame.

  Side +1: the viewer sees the front (the outward / winding normal's side); -1 the back.
  """
  local_dir = gmat_t @ direction
  local_normal = gmat_t @ normal
  side = wp.float32(1.0)
  if wp.dot(local_normal, local_dir) > 0.0:
    local_normal = -local_normal
    side = -1.0
  return local_dir, local_normal, side


@wp.func
@device_generic
def instance_surface[G: GeometryFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  worldid: wp.int32,
  instance_id: wp.int32,
) -> tuple[Surface, wp.int32, wp.float32]:
  """(surface, material id, emission strength) of an instance from its and its material's tables.

  Metallic, roughness and reflectance are the material's (looked up through the live
  `instance_material`), MuJoCo's default material without one.
  """
  rgba, mat_id = instance_rgba(
    geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, instance_id
  )
  surface, emission = material_surface(geo, mats, worldid, instance_id, mat_id, rgba)
  return surface, mat_id, emission


@wp.func
@device_generic
def material_surface[G: GeometryFields, M: MaterialTables](
  # Model:
  geo: G,
  mats: M,
  # In:
  worldid: wp.int32,
  instance_id: wp.int32,
  mat_id: wp.int32,
  rgba: wp.vec4,
) -> tuple[Surface, wp.float32]:
  """(surface, emission strength) of instance `instance_id` shown with material row `mat_id` (< 0:
  MuJoCo's default material) in color `rgba` (the material's tinted by the instance's color rule:
  `tables.material_rgba`)."""
  surface = Surface()
  # The build word, for the gates past the carrier (`toggles.bound_on`).
  surface.bits = mats.bits
  surface.bits2 = geo.bits2
  surface.instance_id = instance_id
  surface.occlusion = 1.0
  surface.emissive = wp.vec3(0.0)
  surface.f90 = wp.vec3(1.0)
  surface.base_color = wp.vec3(rgba[0], rgba[1], rgba[2])
  surface.alpha = rgba[3]
  surface.metallic = material_value(mats.material_base_metalness, worldid, mat_id, wp.static(_NO_METALLIC))
  surface.perceptual_roughness = material_value(mats.material_specular_roughness, worldid, mat_id, wp.static(_NO_ROUGHNESS))
  surface.reflectance = material_value(mats.material_reflectance, worldid, mat_id, wp.static(_NO_REFLECTANCE))
  emission = wp.float32(0.0)
  if mat_id >= 0:
    emission = batched(mats.material_emission, worldid, mat_id)
  return surface, emission


# eval_surface(geo, mats, worldid, hit, point, direction, footprint) -> (surface, shading normal).
type EvalSurface = Callable[[GeometryFields, MaterialTables, int, Hit, wp.vec3, wp.vec3, float], tuple[Surface, wp.vec3]]


@wp.func
def _specular_aa(
  # In:
  surface: Surface,
  dn: float,
  coated: bool,
) -> Surface:
  """`surface` with its roughness widened for a normal change `dn` across the footprint (Filament:
  α² += min(2 σ², threshold)), the coat's too when `coated`. For anisotropic surfaces, defers
  widening via `surface.spec_aa_var` so `_anisotropic_lobe` adds variance in quadrature to
  `(alpha_t, alpha_b)` after `anisotropic_alpha` instead of letting `(1 - a)` crush AA."""
  kernel = wp.min(2.0 * wp.static(_SPECULAR_AA_VARIANCE) * dn * dn, wp.static(_SPECULAR_AA_THRESHOLD))
  if surface.anisotropy != 0.0:
    surface.spec_aa_var = wp.min(surface.spec_aa_var + kernel, 1.0)
  else:
    surface.perceptual_roughness = maps.widen_roughness(surface.perceptual_roughness, kernel)
  if coated:
    surface.clearcoat_roughness = maps.widen_roughness(surface.clearcoat_roughness, kernel)
  return surface


@wp.func
def unlit_surface(
  # In:
  surface: Surface,
) -> Surface:
  """`surface` of an unlit material (`ShadingFlag.UNLIT`): its base color moved into its emission
  (shown display-relative at the emission sites: `Surface.unlit`), no lobe left for light to
  reflect (black base, no specular, no coat)."""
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
  return surface


@specialize
def _make_unlit(f: Features):
  """unlit(mats, worldid, instance_id, mat_id, own, surface) -> `surface`, as `unlit_surface` where
  its material is unlit (`ShadingFlag.UNLIT` of `shading_bits`), with its emission display-relative
  where the material's is (`ShadingFlag.DISPLAY_EMISSION`, `Surface.display_emission`; both
  Features.unlit_emission, read where the build word has the materials class and its field bit,
  `toggles.MAT_UNLIT`)."""
  compiled = f.unlit_emission
  gate = toggles.bound_on(f.bound)
  field = toggles.bound_on(f.bound, high=True)

  @wp.func(inline=True)
  @device_generic
  def unlit[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    worldid: wp.int32,
    instance_id: wp.int32,
    mat_id: wp.int32,
    own: bool,
    surface: Surface,
  ) -> Surface:
    """`surface`, unlit where its material is, its emission display-relative where the
    material's is."""
    if wp.static(compiled):
      if gate(surface.bits, wp.static(toggles.CLASS_MATERIALS)) and field(surface.bits2, wp.static(toggles.MAT_UNLIT)):
        shading = shading_bits(mats, worldid, instance_id, mat_id, own)
        if (shading & wp.static(_UNLIT)) != 0:
          return unlit_surface(surface)
        surface.display_emission = (shading & wp.static(_DISPLAY_EMISSION)) != 0
    return surface

  return unlit


@specialize
def make_finish_surface(f: Features):
  """finish_surface(...) -> the surface after emission, cut-out, clearcoat, specular AA, F90 and the
  unlit materials (`unlit_surface`)."""
  alpha_cutout = f.alpha_cutout
  clearcoat = f.clearcoat
  specular_aa = f.specular_aa
  transmissive = f.transmissive
  unlit = _make_unlit(f)
  gate = toggles.bound_on(f.bound)  # the coat class bit
  field = toggles.bound_on(f.bound, high=True)  # the transmissive field bit
  setting = toggles.setting_on(f)  # translucent layers: a tier build reads them at run time

  @wp.func
  @device_generic
  def finish_surface[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: wp.int32,
    instance_id: wp.int32,
    mat_id: wp.int32,
    own: bool,
    emission: wp.float32,
    cone: wp.float32,
    curvature: wp.float32,
    surface: Surface,
  ) -> Surface:
    """The parameters that depend on the textured ones (emission: 0 without a material; `own`:
    the instance's shading bits, `shading_bits`)."""
    if emission > 0.0:
      surface.emissive = scalar_emission(mats, worldid, mat_id, surface.base_color, emission)

    if wp.static(alpha_cutout):
      # A cut-out surface that passed the alpha test (cutout.py) is opaque.
      if mat_id >= 0:
        if batched(geo.cut.material_alpha_cutoff, worldid, mat_id) > 0.0:
          surface.alpha = 1.0

    coated = False
    if wp.static(clearcoat):
      coated = gate(surface.bits, wp.static(toggles.CLASS_COAT))

    if wp.static(specular_aa):  # the normal maps' Toksvig term: `uv_maps` (loaded before `apply_maps`)
      surface = _specular_aa(surface, cone * curvature, coated)

    if wp.static(transmissive):
      # A translucent layer of glass reflects and transmits, no diffuse lobe (translucent layers
      # on: with them off every surface is opaque, shaded whole; the transmissive field bit on).
      if (
        field(surface.bits2, wp.static(toggles.SURF_TRANSMISSIVE))
        and surface.alpha < wp.static(OPAQUE)
        and setting(geo.rt.flags, geo.bits2, wp.static(toggles.TRANSPARENCY))
      ):
        bits = shading_bits(mats, worldid, instance_id, mat_id, own)  # translucent hits only
        surface.specular_only = (bits & wp.static(_TRANSMISSIVE)) != 0
    return unlit(mats, worldid, instance_id, mat_id, own, surface)

  return finish_surface


@wp.func(inline=True)
@device_generic
def front_emission[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  instance_id: int,
  side: float,
  emissive: wp.vec3,
) -> wp.vec3:
  """`emissive` of a surface seen from `side` (< 0: its back): a single-sided emitter's back emits
  nothing. Nested: only an emitting back face reads the two-sided table."""
  if side < 0.0:
    if emissive[0] + emissive[1] + emissive[2] > 0.0:
      if (geo.instance_twosided[instance_id] & wp.static(TWO_SIDED)) == 0:
        return wp.vec3(0.0)
  return emissive


@specialize
def make_eval_surface(f: Features, *, surface_ext: bool = True):
  """eval_surface(geo, mats, worldid, hit, point, direction, footprint) -> (Surface, normal): the
  surface of the hit instance's material and color (`make_surface_at`).

  Specialised on the shape types and material features of `f` (see the module docstring).
  """
  flex = _FLEX in f.shape_types  # deformables (their hits: `FLEX_HIT`)
  flex_surface = make_flex_surface(f)
  gate = toggles.bound_on(f.bound)  # the deformables bit
  surface_at = make_surface_at(f, surface_ext=surface_ext)

  @wp.func
  @device_generic
  def eval_surface[G: GeometryFields, M: MaterialTables](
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
    """Surface parameters and the viewer-facing shading normal at a hit.

    `footprint` is the ray-cone width at the hit point (before projection on the surface).
    """
    instance_id = hit.instance_id
    if wp.static(flex):
      if gate(geo.bits, wp.static(toggles.FLEX)) and instance_id == wp.static(FLEX_HIT):
        flex_hit, flex_normal = flex_surface(geo, mats, worldid, hit, point, direction, footprint)
        return flex_hit, flex_normal
    rgba, mat_id = instance_rgba(
      geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, instance_id
    )
    return surface_at(geo, mats, worldid, hit, point, direction, footprint, mat_id, rgba, True, BoundInputs())

  return eval_surface


@specialize
def make_surface_at(f: Features, *, surface_ext: bool = True, graph_inputs: bool = False):  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
  """surface_at(geo, mats, worldid, hit, point, direction, footprint, mat_id, rgba, own, inputs) ->
  (Surface, normal): the surface of a (non-deformable) hit shown with material row `mat_id` in
  color `rgba`, its shading bits the instance's where `own` (`shading_bits`), with the values
  `inputs` binds over the material's inputs (`graph_inputs`: read them; else not compiled in).

  Specialised on the shape types and material features of `f` (see the module docstring).
  """
  instance_types = f.shape_types
  pose = instance_pose(compact=f.compact_poses, bound=f.bound)
  has_mesh = _MESH in instance_types or _SDF in instance_types
  has_primitive = any(t not in (_MESH, _SDF, _FLEX) for t in instance_types)
  textures = f.textures
  shape_normal = make_shape_normal(f, has_mesh=has_mesh, has_primitive=has_primitive, explicit=True)
  apply_maps = make_apply_maps(f, has_mesh=has_mesh, has_primitive=has_primitive)
  finish_surface = make_finish_surface(f)
  diffuse = diffuse_parameters(enabled=f.diffuse_roughness)
  weight_of = specular_weight_parameter(enabled=f.specular_weight)
  layered = f.layered
  coat_frame = f.coat_normal or f.coat_layer
  layer_inputs = make_layer_inputs(f)
  coat_frame_of = make_coat_frame(f)
  world_optics = f.world_optics  # the emitter's two-sided bit: its world's (`trace.world_entry`)
  layer_frame = make_layer_frame(f, has_mesh=has_mesh, has_primitive=has_primitive)
  gate = toggles.bound_on(f.bound)  # the material, layers, map class and deformables bits
  field = toggles.bound_on(f.bound, high=True)  # the materials class's fields (`toggles.MAT_*`)
  # Any map class: `apply_maps` gates each slot on its own class.
  any_map = toggles.CLASS_BASE_MAP | toggles.CLASS_MAPS | toggles.CLASS_LAYER_MAPS

  @wp.func
  @device_generic
  def surface_at[G: GeometryFields, M: MaterialTables](  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
    # Model:
    geo: G,
    mats: M,
    # In:
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
    mat_id: wp.int32,
    rgba: wp.vec4,
    own: bool,
    inputs: BoundInputs,
  ) -> tuple[Surface, wp.vec3]:
    """Surface parameters and the viewer-facing shading normal at a hit.

    `footprint` is the ray-cone width at the hit point (before projection on the surface).
    """
    instance_id = hit.instance_id
    surface, emission = material_surface(geo, mats, worldid, instance_id, mat_id, rgba)
    if wp.static(graph_inputs):
      if (inputs.bound & wp.static(BOUND_ROUGHNESS)) != 0:
        surface.perceptual_roughness = inputs.roughness
      if (inputs.bound & wp.static(BOUND_METALNESS)) != 0:
        surface.metallic = inputs.metalness
    materials_on = False
    if wp.static(f.specular_weight or f.diffuse_roughness):
      materials_on = gate(surface.bits, wp.static(toggles.CLASS_MATERIALS))
    if wp.static(f.specular_weight):
      if materials_on and field(surface.bits2, wp.static(toggles.MAT_SPECULAR_WEIGHT)):
        weight, model = weight_of(mats, worldid, mat_id)
        surface.specular_weight = weight
        surface.preserve_specular_coefficients = (model & wp.static(int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL))) != 0
    if wp.static(f.diffuse_roughness):
      if materials_on and field(surface.bits2, wp.static(toggles.MAT_DIFFUSE_ROUGHNESS)):
        diffuse_values = diffuse(mats, worldid, mat_id)
        surface.diffuse_roughness = diffuse_values[0]
        surface.diffuse_base_weight = diffuse_values[1]
    layered_on = False
    if wp.static(layered or coat_frame):
      layered_on = gate(surface.bits, wp.static(toggles.CLASS_LAYERS))
    if wp.static(f.clearcoat):
      if wp.static(graph_inputs):
        # A bound coat weight coats a base row without one (its coat roughness the row's).
        if (inputs.bound & wp.static(BOUND_COAT)) != 0:
          surface.bits = surface.bits | wp.static(toggles.CLASS_COAT)
      # Load clearcoat weight and roughness before `apply_maps` so coat normal-map Toksvig AA
      # (`uv_maps.make_layer_normals`) widens the authored coat roughness instead of being lost.
      if gate(surface.bits, wp.static(toggles.CLASS_COAT)):
        coat_bits = shading_bits(mats, worldid, instance_id, mat_id, own)
        surface.clearcoat = wp.float32((coat_bits >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        surface.clearcoat_roughness = wp.float32((coat_bits >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        if wp.static(graph_inputs):
          if (inputs.bound & wp.static(BOUND_COAT)) != 0:
            surface.clearcoat = wp.clamp(inputs.coat, 0.0, 1.0)
    if wp.static(layered):
      if layered_on:
        surface = layer_inputs(mats, worldid, mat_id, surface)

    gtype = geo.instance_type[instance_id]
    # The shape frame: the instance's rotation, in world units (a mesh instance's frame s R:
    # what is read from its mesh vertices is scaled by s).
    gpos, frame = pose(geo, worldid, instance_id)
    scale = frame_scale(frame)
    if scale > 1.0e-12:
      gmat = frame * (1.0 / scale)
    else:
      scale = 1.0
      gmat = wp.identity(n=3, dtype=float)
    gmat_t = wp.transpose(gmat)
    local_dir, local_normal, side = facing(gmat_t, direction, hit.normal)
    is_mesh = gtype == _MESH or gtype == _SDF
    surface, shading, side, lift, curvature = shape_normal(
      geo, mats, worldid, hit, gtype, is_mesh, scale, local_normal, side, surface, mat_id, own
    )

    cone = texture.surface_cone(footprint, local_normal, local_dir)
    unmapped = shading  # the coat's normal without its own map (OpenPBR / glTF default)
    local = gmat_t @ (point - gpos)

    did_maps = False
    if wp.static(textures):
      if gate(surface.bits, wp.static(any_map)) and mat_id >= 0:
        surface, shading, emission = apply_maps(
          geo,
          mats,
          worldid,
          hit,
          gtype,
          is_mesh,
          mat_id,
          point,
          gmat_t,
          scale,
          local,
          local_dir,
          local_normal,
          cone,
          footprint,
          side,
          shading,
          surface,
          emission,
        )
        did_maps = True
    if not did_maps and mat_id >= 0 and mats.material_tex_variation.shape[0] > 0:
      hue = batched(mats.material_tex_variation, worldid, mat_id)[3]
      if hue != 0.0 and mats.material_tex_affine.shape[0] > 0:
        affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
        if mats.material_tex_affine[affine_world, mat_id, wp.static(int(TexRole.RGB))][1][3] != 0.0:
          surface.base_color = maps.rotate_hue(surface.base_color, hue)
    if wp.static(graph_inputs):
      if (inputs.bound & wp.static(BOUND_EMISSION)) != 0:
        surface.emissive = inputs.emission
        emission = 0.0  # `finish_surface` keeps it
      if (inputs.bound & wp.static(BOUND_NORMAL)) != 0:
        bound_normal = gmat_t @ inputs.normal
        if wp.length_sq(bound_normal) > 0.0:
          shading = wp.normalize(bound_normal)

    # Interpolated and mapped normals can face away from the viewer near silhouettes.
    shading = face_viewer(shading, -local_dir)
    normal = wp.normalize(gmat @ shading)
    # Per-world / per-material `SurfaceExt` descriptor (specular_color / SSS / thin-walled).
    if wp.static(surface_ext):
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
    # Grazing-aware projected footprint extent `footprint / max(|n.d|, 0.08)` for geometric
    # curvature AA (0 on flat surfaces where `curvature == 0`; equal to `cone` at normal incidence).
    aa_cone = footprint / wp.max(wp.abs(wp.dot(local_normal, local_dir)), wp.static(_SPECULAR_AA_MIN_NOD))
    surface = finish_surface(geo, mats, worldid, instance_id, mat_id, own, emission, aa_cone, curvature, surface)
    # A single-sided emitter emits from its front face only (USD / Mitsuba): its back is dark for
    # camera, reflection and probe rays alike, as its panel light (`scene/lighting/emissive.py`)
    # lights only the front side. Gated on the finished emissive color (an emissive map or tint sets
    # it).
    if wp.static(world_optics):
      entry = world_entry(geo.instance_type.shape[0], worldid, instance_id)
      surface.emissive = front_emission(geo, entry, side, surface.emissive)
    else:
      surface.emissive = front_emission(geo, instance_id, side, surface.emissive)
    # Secondary-ray origin: along the geometric normal, from the lifted point.
    surface.outward = wp.normalize(gmat @ local_normal)
    ray_eps = ray_offset(point, offset_floor(geo, instance_id))
    surface.origin = point + gmat @ lift + surface.outward * ray_eps
    surface.back_origin = point - surface.outward * ray_eps
    surface.ambient_normal = ambient_normal(wp.normalize(gmat @ face_viewer(unmapped, -local_dir)), normal)
    if wp.static(coat_frame):
      if layered_on:
        surface = coat_frame_of(mats, mat_id, unmapped, shading, local_dir, gmat, normal, direction, surface)
    if wp.static(layered):
      if layered_on:
        nov = wp.max(wp.dot(normal, -direction), 1.0e-4)
        surface = layer_frame(geo, mats, worldid, hit, gtype, is_mesh, local, local_normal, gmat, normal, nov, surface)
    return surface, normal

  return surface_at
