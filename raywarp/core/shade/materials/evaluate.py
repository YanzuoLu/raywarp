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
  LEAF_BASE_TINT,
  LEAF_COUPLED_COAT,
  LEAF_RAW_BASE,
  LEAF_ROUGHNESS_MAP,
  TWO_SIDED,
  ColorRule,
  LayerFlag,
  LeafOptic,
  ShadingFlag,
  ShapeType,
  TexRole,
  tex_affine,
)
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import (
  FLEX_HIT,
  GeometryFields,
  Hit,
  frame_affine,
  frame_scale,
  instance_pose,
  offset_floor,
  ray_offset,
  world_entry,
)
from raywarp.core.kernels.abi.tables import (
  batched,
  finite_rgba,
  instance_rgba,
  material_value,
  table_row,
  texture_id,
)
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials import maps, texture
from raywarp.core.shade.materials.flex import make_flex_surface
from raywarp.core.shade.materials.layers import make_coat_frame, make_layer_frame, make_layer_inputs
from raywarp.core.shade.materials.material import (
  OPAQUE,
  GraphTables,
  LayeredMaterials,
  MaterialTables,
  Surface,
  SurfaceExt,
  ambient_normal,
  diffuse_parameters,
  scalar_emission,
  specular_weight_parameter,
  substrate_diffuse,
)
from raywarp.core.shade.materials.shape_normal import face_viewer, make_path_shape_normal, make_shape_normal, vertex_rgba
from raywarp.core.shade.materials.uv_frame import make_apply_maps, make_uv_frame
from raywarp.core.shade.materials.uv_maps import make_taps
from raywarp.scene.model.shader_graph import Binding
from raywarp.scene.model.types import AlphaMode

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_TRANSMISSIVE: Final = int(ShadingFlag.TRANSMISSIVE)
_UNLIT: Final = int(ShadingFlag.UNLIT)
_DISPLAY_EMISSION: Final = int(ShadingFlag.DISPLAY_EMISSION)
_EXT_THIN_WALLED: Final = int(LayerFlag.THIN_WALLED)
_EXT_SPECULAR_COLOR: Final = int(LayerFlag.SPECULAR_COLOR)
_MESH: Final = int(ShapeType.MESH)
_ROLE_RGB: Final = int(TexRole.RGB)
_ROLE_RGBA: Final = int(TexRole.RGBA)
_ROLE_OPACITY: Final = int(TexRole.OPACITY)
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
BOUND_ALPHA: Final = 1 << int(Binding.ALPHA)
BOUND_TRANSMISSION: Final = 1 << int(Binding.TRANSMISSION)
BOUND_IOR: Final = 1 << int(Binding.IOR)
BOUND_COAT_NORMAL: Final = 1 << int(Binding.COAT_NORMAL)
BOUND_COAT_ROUGHNESS: Final = 1 << int(Binding.COAT_ROUGHNESS)
# The bound inputs a leaf's color, opacity and reflectance are resolved from (`resolve_optics`).
BOUND_OPTICS: Final = BOUND_BASE_COLOR | BOUND_COAT | BOUND_ALPHA | BOUND_TRANSMISSION | BOUND_IOR
# The opacity floor of a transmitting surface (`derive.materials._TRANSMISSIVE_MIN_OPACITY`) and the
# largest reflectance (`derive.materials.MAX_REFLECTANCE`).
_SEE_THROUGH_FLOOR: Final = 2.0**-10
_MAX_REFLECTANCE: Final = 2.5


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
    alpha: the geometric coverage (0 is a valid value: none).
    transmission: the transmission weight (0: none).
    ior: the specular index of refraction.
    coat_normal: the coat's world normal (unnormalized), in place of its own or the base's.
    coat_roughness: the coat's roughness.
  """

  bound: wp.int32
  base_color: wp.vec3
  roughness: wp.float32
  metalness: wp.float32
  emission: wp.vec3
  normal: wp.vec3
  coat: wp.float32
  alpha: wp.float32
  transmission: wp.float32
  ior: wp.float32
  coat_normal: wp.vec3
  coat_roughness: wp.float32


@wp.struct
class Optics:
  """A material row's color, coverage, transmission and index under the values bound over its
  inputs (`resolve_optics`), at a hit with its textures, vertex and instance colors and alpha test
  (`make_leaf_hit`).

  Attributes:
    color: the surface color (`derive.materials._base_rgb`): `opaque` + `through`, at a hit the
      opaque share times the color texel (`derive.materials.base_shares`).
    tint: the color per unit transmission of the light the surface transmits, times the base
      weight (a glTF base color tint at a hit times the color texel).
    opaque: the share of `color` a color texture multiplies (`derive.materials.base_shares`).
    through: the transmitted share of `color` (OpenPBR's, no texture: `base_shares`).
    cover: the geometric coverage a: from `resolve_optics` the continuous factor a MASK tests
      (`mask`) once the hit's factors multiplied it; at a hit the final one.
    mask: the alpha mode is MASK: the coverage passes (1) or fails (0) `cutoff` at a hit.
    cutoff: the MASK cutoff on the coverage.
    transmission: the transmission weight t in [0, 1].
    opacity: the opacity the layers composite with: a, times max(1 - t, floor) where t > 0
      (`derive.materials._alpha`).
    ior: the specular index of refraction (a solid's, entering it).
    reflectance: the dielectric reflectance of the index (`derive.materials._reflectance`, a
      coupled coat's base index and a thin wall's two interfaces as there).
    thin: the row is thin-walled.
  """

  color: wp.vec3
  tint: wp.vec3
  opaque: wp.vec3
  through: wp.vec3
  cover: wp.float32
  mask: bool
  cutoff: wp.float32
  transmission: wp.float32
  opacity: wp.float32
  ior: wp.float32
  reflectance: wp.float32
  thin: bool


@wp.func
def _lerp3(a: wp.vec3, b: wp.vec3, t: float) -> wp.vec3:
  """The blend of `a` and `b` by `t`: `a` at t <= 0, exactly `b` at 1 (`derive.materials._lerp`)."""
  if t <= 0.0:
    return a
  if t == 1.0:
    return b
  return a + (b - a) * t


@wp.func
def raw_coverage(
  # Model:
  tables: GraphTables,
) -> bool:
  """Whether the alpha of the raw base colors (`GraphTables.raw_base_color`) is a geometric
  opacity (`PerWorld.alpha`); else it keeps the scene's convention and coverage reads the row's
  own opacity."""
  return tables.raw_alpha != 0


@wp.func
def _raw_input(
  # In:
  table: wp.array2d[wp.float32],
  worldid: int,
  row: int,
  own: float,
) -> float:
  """World `worldid`'s value of material row `row` in a (1 or nworld, m) raw input table
  (`GraphTables`), the row's own optic column `own` where the table holds no rows."""
  if row < table.shape[1]:
    return batched(table, worldid, row)
  return own


@wp.func
def leaf_shares(
  # Model:
  table: wp.array2d[wp.float32],
  # In:
  row: int,
  base_color: wp.vec3,
  tint: wp.vec3,
  t: float,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """(opaque share O, transmitted share T, tint per unit transmission) of the color of material
  row `row` of the underived optics `table` (`LeafOptic` columns) with raw base color B =
  `base_color`, OpenPBR surface tint `tint` and transmission weight `t`, times the base weight w
  (`derive.materials._base_rgb`, `base_shares`): D the base blended to the subsurface color,
  OpenPBR O = w (1 - t) D, T = w t tint, its tint w tint; a glTF tint (`LEAF_BASE_TINT`) is B,
  O = w ((1 - t) D + t B) (the texture tints it all), T = 0, its tint w B. t = 0 and 1 give their
  endpoints exactly."""
  subsurface = wp.vec3(
    table[row, wp.static(int(LeafOptic.SUBSURFACE_R))],
    table[row, wp.static(int(LeafOptic.SUBSURFACE_G))],
    table[row, wp.static(int(LeafOptic.SUBSURFACE_B))],
  )
  d = _lerp3(base_color, subsurface, table[row, wp.static(int(LeafOptic.SUBSURFACE_WEIGHT))])
  o = d
  through = wp.vec3(0.0)
  unit = tint
  if (int(table[row, wp.static(int(LeafOptic.FLAGS))]) & wp.static(LEAF_BASE_TINT)) != 0:
    o = _lerp3(d, base_color, t)
    unit = base_color
  elif t >= 1.0:
    o = wp.vec3(0.0)
    through = tint
  elif t > 0.0:
    o = d * (1.0 - t)
    through = tint * t
  w = table[row, wp.static(int(LeafOptic.BASE_WEIGHT))]
  if w == 1.0:
    return o, through, unit
  return o * w, through * w, unit * w


@wp.func
def row_tint(
  # Model:
  tables: GraphTables,
  # In:
  worldid: int,
  row: int,
) -> wp.vec3:
  """The OpenPBR surface tint of material row `row` in world `worldid`: a live one
  (`GraphTables.surface_tint`), else the row's own (`LeafOptic.TINT_*`: white where a medium
  colors the light inside)."""
  if row < tables.surface_tint.shape[1]:
    return batched(tables.surface_tint, worldid, row)
  return wp.vec3(
    tables.optics[row, wp.static(int(LeafOptic.TINT_R))],
    tables.optics[row, wp.static(int(LeafOptic.TINT_G))],
    tables.optics[row, wp.static(int(LeafOptic.TINT_B))],
  )


@wp.func
def leaf_cover(
  # Model:
  table: wp.array2d[wp.float32],
  # In:
  row: int,
  alpha: float,
  dynamic: bool,
) -> float:
  """The continuous coverage factor of material row `row` of the underived optics `table` (a
  MASK tests it once a hit's factors multiplied it: `make_leaf_hit`): a `dynamic` `alpha` (bound,
  or a world's raw alpha: `resolve_optics`) whatever the alpha mode; else the row's own opacity
  under its alpha mode (`derive.materials._alpha`: OPAQUE covers, MASK and BLEND are the
  opacity)."""
  if dynamic:
    return wp.clamp(alpha, 0.0, 1.0)
  if int(table[row, wp.static(int(LeafOptic.ALPHA_MODE))]) == wp.static(int(AlphaMode.OPAQUE)):
    return 1.0
  return table[row, wp.static(int(LeafOptic.OPACITY))]


@wp.func
def see_through(
  # In:
  cover: float,
  t: float,
) -> float:
  """The opacity a surface of coverage `cover` and transmission weight `t` composites with:
  cover x max(1 - t, floor) where t > 0 (`derive.materials._alpha`)."""
  return cover * wp.where(t > 0.0, wp.max(1.0 - t, wp.static(_SEE_THROUGH_FLOOR)), 1.0)


@wp.func
def leaf_base_color(tables: GraphTables, worldid: int, row: int, inputs: BoundInputs, flags: int) -> wp.vec3:
  if (inputs.bound & wp.static(BOUND_BASE_COLOR)) != 0:
    return inputs.base_color
  if (flags & wp.static(LEAF_RAW_BASE)) != 0 and row < tables.raw_base_color.shape[1]:
    raw = batched(tables.raw_base_color, worldid, row)
    return wp.vec3(raw[0], raw[1], raw[2])
  table = tables.optics
  return wp.vec3(
    table[row, wp.static(int(LeafOptic.BASE_R))],
    table[row, wp.static(int(LeafOptic.BASE_G))],
    table[row, wp.static(int(LeafOptic.BASE_B))],
  )


@wp.func
def resolve_optics(
  # Model:
  tables: GraphTables,
  # In:
  worldid: int,
  row: int,
  inputs: BoundInputs,
) -> Optics:
  """The `Optics` of material row `row` in world `worldid` before a hit's factors: the row's
  underived optics (`GraphTables.optics`, `LeafOptic` columns) under the world's raw inputs (the
  raw base color of a `LEAF_RAW_BASE` row, its alpha a coverage under `raw_coverage`; the
  `specular_ior`, `specular_weight`, `coat_weight`, `coat_ior` tables, the surface tint
  `row_tint`, the MASK cutoff), each replaced by the value `inputs` binds where its bit is set (a
  bound index over the world's, a bound alpha over the raw one), in the upload's order: the color
  shares (`leaf_shares`), the continuous coverage (`leaf_cover`) and its opacity under the
  transmission (`see_through`; a MASK's once tested: `make_leaf_hit`), the reflectance of the
  index, under a coupled coat (an OpenPBR coat of weight > 0) its base index."""
  table = tables.optics
  flags = int(table[row, wp.static(int(LeafOptic.FLAGS))])
  base_color = leaf_base_color(tables, worldid, row, inputs, flags)
  alpha = float(0.0)
  dynamic = False
  if (flags & wp.static(LEAF_RAW_BASE)) != 0 and row < tables.raw_base_color.shape[1] and raw_coverage(tables):
    alpha = batched(tables.raw_base_color, worldid, row)[3]
    dynamic = True
  if (inputs.bound & wp.static(BOUND_ALPHA)) != 0:
    alpha = inputs.alpha
    dynamic = True
  t = wp.clamp(table[row, wp.static(int(LeafOptic.TRANSMISSION))], 0.0, 1.0)
  if (inputs.bound & wp.static(BOUND_TRANSMISSION)) != 0:
    t = wp.clamp(inputs.transmission, 0.0, 1.0)
  opaque, through, unit = leaf_shares(table, row, base_color, row_tint(tables, worldid, row), t)
  o = Optics()
  o.opaque = opaque
  o.through = through
  o.color = opaque + through
  o.tint = unit
  o.cover = leaf_cover(table, row, alpha, dynamic)
  o.mask = int(table[row, wp.static(int(LeafOptic.ALPHA_MODE))]) == wp.static(int(AlphaMode.MASK))
  o.cutoff = _raw_input(tables.raw_alpha_cutoff, worldid, row, table[row, wp.static(int(LeafOptic.ALPHA_CUTOFF))])
  o.transmission = t
  o.opacity = see_through(o.cover, t)
  eta = _raw_input(tables.specular_ior, worldid, row, table[row, wp.static(int(LeafOptic.IOR))])
  if (inputs.bound & wp.static(BOUND_IOR)) != 0:
    eta = inputs.ior
  o.ior = eta
  o.thin = table[row, wp.static(int(LeafOptic.THIN))] != 0.0
  coat = _raw_input(tables.coat_weight, worldid, row, table[row, wp.static(int(LeafOptic.COAT_WEIGHT))])
  if (inputs.bound & wp.static(BOUND_COAT)) != 0:
    coat = wp.clamp(inputs.coat, 0.0, 1.0)
  # The reflectance at the base index (`derive.materials._ior_scale`, `thin_wall_scale`).
  eta_s = eta
  if (flags & wp.static(LEAF_COUPLED_COAT)) != 0 and coat > 0.0:
    ratio = eta / _raw_input(tables.coat_ior, worldid, row, table[row, wp.static(int(LeafOptic.COAT_IOR))])
    ratio = wp.where(ratio < 1.0, 1.0 / ratio, ratio)
    eta_s = eta + (ratio - eta) * coat
  scale = 5.0 * wp.abs(eta_s - 1.0) / (eta_s + 1.0)
  q = scale / 5.0
  f0 = q * q
  scale = scale * wp.sqrt(1.0 + wp.where(o.thin, t, 0.0) * (1.0 - f0) / (1.0 + f0))
  weight = _raw_input(tables.specular_weight, worldid, row, table[row, wp.static(int(LeafOptic.SPECULAR_WEIGHT))])
  o.reflectance = wp.min(wp.sqrt(weight / 4.0) * scale, wp.static(_MAX_REFLECTANCE))
  return o


@wp.func
def _coat_roughened(
  # In:
  roughness: float,
  coat: float,
  coat_roughness: float,
) -> float:
  """OpenPBR's roughening of `roughness` under a coat of weight `coat` and roughness
  `coat_roughness`: r + (min(1, 2 c^4 + r^4)^(1/4) - r) x coat
  (`derive.kernels.roughen_under_coat`)."""
  r4 = roughness * roughness * roughness * roughness
  c4 = coat_roughness * coat_roughness * coat_roughness * coat_roughness
  under = wp.pow(wp.min(1.0, 2.0 * c4 + r4), 0.25)
  return roughness + (under - roughness) * coat


@wp.func
def _leaf_roughness(
  # Model:
  tables: GraphTables,
  # In:
  worldid: int,
  row: int,
  inputs: BoundInputs,
  coat: float,
  surface: Surface,
) -> Surface:
  """`surface` with the specular roughness of a graph leaf of base row `row` under its effective
  coat weight `coat`: a bound roughness (unroughened) roughened under a coupled coat (an OpenPBR
  coat of weight > 0), else with a bound coat weight or roughness and the roughness before a coat
  (`GraphTables.base_roughness`) the row's roughened anew (not a textured one,
  `LEAF_ROUGHNESS_MAP`), else the world's final one as it is (declared, or derived under the
  world's coat once: `derive_roughness`)."""
  flags = int(tables.optics[row, wp.static(int(LeafOptic.FLAGS))])
  coupled = (flags & wp.static(LEAF_COUPLED_COAT)) != 0 and coat > 0.0
  coat_roughness = _raw_input(tables.coat_roughness, worldid, row, 0.0)
  if (inputs.bound & wp.static(BOUND_COAT_ROUGHNESS)) != 0:
    coat_roughness = inputs.coat_roughness
  if (inputs.bound & wp.static(BOUND_ROUGHNESS)) != 0:
    r = inputs.roughness
    if coupled:
      r = _coat_roughened(r, coat, coat_roughness)
    surface.perceptual_roughness = r
  elif (inputs.bound & wp.static(BOUND_COAT | BOUND_COAT_ROUGHNESS)) != 0 and row < tables.base_roughness.shape[1]:
    r = batched(tables.base_roughness, worldid, row)
    if coupled and (flags & wp.static(LEAF_ROUGHNESS_MAP)) == 0:
      r = _coat_roughened(r, coat, coat_roughness)
    surface.perceptual_roughness = r
  return surface


@specialize
def make_leaf_hit(  # noqa: C901, PLR0915 (the hit's maps, colors and test)
  f: Features, *, native_coverage: bool = False, cycles_tint: bool = False
):
  """leaf_hit(geo, mats, worldid, hit, point, direction, footprint, base, inputs) -> Optics: the
  optics of a graph leaf of base material row `base` binding `inputs` at a hit (`mats`: a
  `LayeredMaterials`, its `graph`): `resolve_optics`' values times the hit's factors once, the
  MASK test last. The color texel P (RGB, else RGBA; a C row's map as the texture gives it,
  `GraphTables.leaf_affine`; the material's hue rotation once; none where a base color is bound)
  multiplies the opaque share, a glTF tint too; its alpha and the OPACITY texel (an M row's map
  likewise, its mip's coverage kept at distance as the alpha test keeps it,
  `cutout.mip_alpha_rejected`) the coverage unless an alpha is bound. The instance's color
  (`ColorRule`: TINT multiplies the color, the tint and the coverage; MuJoCo's non-default rgba
  replaces the color under the texel and the coverage) and the base row's vertex colors
  (`ShadingFlag.VERTEX_COLOR`: RGB the color and tint, A the coverage) apply once. A MASK passes
  (cover 1) where the coverage reaches its cutoff, else fails (0).

  With `native_coverage`, a fully transmissive native row without raw or bound inputs takes its
  unit tint from the world's derived color, including any folded texture and base weight.
  With `cycles_tint`, use the evaluated BSDF base color rather than the legacy transmission
  color. Absorption remains a separate segment term.
  Specialised on the shape types and texture features of `f`.
  """
  instance_types = f.shape_types
  has_mesh = _MESH in instance_types or _SDF in instance_types
  has_primitive = any(t not in (_MESH, _SDF, _FLEX) for t in instance_types)
  pose = instance_pose(compact=f.compact_poses, bound=f.bound)
  uv_frame = make_uv_frame(f, has_mesh=has_mesh, has_primitive=has_primitive)
  most = toggles.TAPS_CAPACITY if toggles.reads(f, toggles.ANISOTROPY) else f.anisotropy
  footprint_of = maps.make_footprint(most)
  fetch = maps.make_fetch(most)
  taps = make_taps(f)
  color_map = f.textures and f.base_color_map
  opacity_map = f.textures and f.opacity_map
  vertex_colors = f.vertex_colors and has_mesh
  gate = toggles.bound_on(f.bound)  # the map and material class bits
  field = toggles.bound_on(f.bound, high=True)  # the opacity map's and vertex colors' field bits

  @wp.func
  @device_generic
  def leaf_hit[G: GeometryFields](  # noqa: C901, PLR0915 (the hit's maps, colors and test)
    # Model:
    geo: G,
    mats: LayeredMaterials,
    # In:
    worldid: wp.int32,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: wp.float32,
    base: wp.int32,
    inputs: BoundInputs,
  ) -> Optics:
    """The leaf's optics at the hit (see `make_leaf_hit`)."""
    tables = mats.graph
    o = resolve_optics(tables, worldid, base, inputs)
    texel = wp.vec4(1.0)
    base_sampled = False
    opacity = float(1.0)
    instance_id = hit.instance_id
    if wp.static(color_map or opacity_map):
      if instance_id >= 0:
        gtype = geo.instance_type[instance_id]
        gpos, frame = pose(geo, worldid, instance_id)
        gmat, gmat_t, scale, nonorthogonal = shape_frame(frame)
        local_dir, local_normal, _side = facing_in_frame(gmat, gmat_t, nonorthogonal, direction, hit.normal)
        is_mesh = gtype == _MESH or gtype == _SDF
        has_uv, uv, tangent, bitangent, uv_per_length = uv_frame(
          geo,
          mats,
          worldid,
          hit,
          gtype,
          is_mesh,
          base,
          point,
          gmat_t,
          scale,
          gmat_t @ (point - gpos),
          local_normal,
          batched(mats.material_tex_repeat, worldid, base),
          batched(mats.material_tex_uniform, worldid, base),
        )
        variation = batched(mats.material_tex_variation, worldid, base)
        uv_cone = float(1.0e30)
        if has_uv:
          uv, tangent, bitangent = maps.vary_uv(variation, uv, tangent, bitangent)
          uv_cone = texture.surface_cone(footprint, local_normal, local_dir)
        else:
          uv = wp.vec2(0.5)
          uv_per_length = 1.0
        fp = footprint_of(uv_cone, footprint, local_dir, local_normal, tangent, bitangent)
        fp.taps = taps(geo, mats)
        mat_world = table_row(worldid, mats.material_texture.shape[0])
        affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
        slot = wp.vec2i(-1, -1)
        if base < tables.leaf_affine_slot.shape[0]:
          slot = tables.leaf_affine_slot[base]
        leaf_world = table_row(worldid, tables.leaf_affine.shape[0])
        if wp.static(color_map):
          if gate(mats.bits, wp.static(toggles.CLASS_BASE_MAP)):
            role = wp.static(_ROLE_RGB)
            tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, base, wp.static(_ROLE_RGB))
            if tex_id < 0:
              role = wp.static(_ROLE_RGBA)
              tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, base, wp.static(_ROLE_RGBA))
            if tex_id >= 0:
              affine = mats.material_tex_affine[affine_world, base, role]
              if slot[0] >= 0:
                affine = tables.leaf_affine[leaf_world, slot[0] + role - wp.static(_ROLE_RGB)]
              texel = maps.color_texel_map(affine, variation[3], fetch(mats, tex_id, uv, fp, uv_per_length))
              if wp.static(native_coverage):
                base_sampled = True
        if wp.static(opacity_map):
          if gate(mats.bits, wp.static(toggles.CLASS_MAPS)) and field(geo.bits2, wp.static(toggles.MAP_OPACITY)):
            tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, base, wp.static(_ROLE_OPACITY))
            if tex_id >= 0:
              affine = mats.material_tex_affine[affine_world, base, wp.static(_ROLE_OPACITY)]
              if slot[1] >= 0:
                affine = tables.leaf_affine[leaf_world, slot[1]]
              if o.mask:
                opacity = _mask_coverage(mats, tex_id, uv, hit.dist, affine)
              else:
                opacity = maps.data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]
    rgb = wp.vec3(texel[0], texel[1], texel[2])
    if (inputs.bound & wp.static(BOUND_BASE_COLOR)) != 0:
      rgb = wp.vec3(1.0)
    color = wp.cw_mul(o.opaque, rgb) + o.through
    unit = o.tint
    flags = int(tables.optics[base, wp.static(int(LeafOptic.FLAGS))])
    if wp.static(cycles_tint):
      unit = wp.cw_mul(leaf_base_color(tables, worldid, base, inputs, flags), rgb)
    else:
      if wp.static(native_coverage):
        if inputs.bound == 0 and (flags & wp.static(LEAF_RAW_BASE)) == 0 and o.transmission == 1.0 and not o.thin:
          derived = batched(geo.material_base_color, worldid, base)
          unit = wp.vec3(derived[0], derived[1], derived[2])
          if not base_sampled and mats.material_tex_variation.shape[0] > 0 and mats.material_tex_affine.shape[0] > 0:
            hue = batched(mats.material_tex_variation, worldid, base)[3]
            affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
            if hue != 0.0 and mats.material_tex_affine[affine_world, base, wp.static(_ROLE_RGB)][1][3] != 0.0:
              unit = maps.rotate_hue(unit, hue)
      if (flags & wp.static(LEAF_BASE_TINT)) != 0:
        unit = wp.cw_mul(unit, rgb)
    cover = o.cover
    if (inputs.bound & wp.static(BOUND_ALPHA)) == 0:
      cover = cover * texel[3] * opacity
    if instance_id >= 0:
      shown = finite_rgba(batched(geo.instance_color, worldid, instance_id))
      tint = wp.vec3(shown[0], shown[1], shown[2])
      if geo.color_rule == wp.static(int(ColorRule.TINT)):
        color = wp.cw_mul(color, tint)
        unit = wp.cw_mul(unit, tint)
        cover = cover * shown[3]
      elif not (shown[0] == 0.5 and shown[1] == 0.5 and shown[2] == 0.5 and shown[3] == 1.0):
        # MuJoCo: a geom's own rgba replaces the material's color, its texture still applies.
        color = wp.cw_mul(tint, rgb)
        if wp.static(cycles_tint):
          unit = color
        cover = shown[3] * wp.where((inputs.bound & wp.static(BOUND_ALPHA)) == 0, texel[3] * opacity, 1.0)
      if wp.static(vertex_colors):
        if gate(mats.bits, wp.static(toggles.CLASS_MATERIALS)) and field(geo.bits2, wp.static(toggles.MAT_VERTEX_COLORS)):
          on_triangle = hit.mesh_id >= 0 and hit.face_id >= 0 and geo.instance_type[instance_id] != wp.static(_FLEX)
          bits = wp.int32(0)
          if base >= 0 and base < mats.material_shading.shape[0]:
            bits = mats.material_shading[base]
          if on_triangle and (bits & wp.static(int(ShadingFlag.VERTEX_COLOR))) != 0:
            vc = vertex_rgba(mats, hit)
            vertex = wp.vec3(vc[0], vc[1], vc[2])
            color = wp.cw_mul(color, vertex)
            unit = wp.cw_mul(unit, vertex)
            cover = cover * vc[3]
    if o.mask:
      cover = wp.where(cover >= o.cutoff, 1.0, 0.0)
    o.color = color
    o.tint = unit
    o.cover = cover
    o.opacity = see_through(cover, o.transmission)
    return o

  return leaf_hit


@specialize
def make_native_shadow_tint(f: Features):
  """The unit tint at a real entry to a native shell, for either ordered shadow walk."""
  leaf_hit = make_leaf_hit(f, native_coverage=True)

  @wp.func
  @device_generic
  def tint_at[G: GeometryFields](
    geo: G,
    mats: LayeredMaterials,
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    row: int,
  ) -> wp.vec3:
    """A pure volume boundary only affects the medium stack, not the surface tint."""
    optics = leaf_hit(geo, mats, worldid, hit, point, direction, footprint, row, BoundInputs())
    if optics.transmission <= 0.0:
      return wp.vec3(1.0)
    t = optics.tint
    return wp.vec3(wp.clamp(t[0], 0.0, 1.0), wp.clamp(t[1], 0.0, 1.0), wp.clamp(t[2], 0.0, 1.0))

  return tint_at


@wp.func
def _mask_coverage(
  # Model:
  mats: LayeredMaterials,
  # In:
  tex_id: int,
  uv: wp.vec2,
  dist: float,
  affine: tex_affine,
) -> float:
  """The mapped OPACITY texel of a MASK at distance `dist`, its coverage kept as the alpha test
  keeps it (`cutout.mip_alpha_rejected`: a distance mip, boosted by 1 + lod / 4 past one texel)."""
  lod = float(0.0)
  if mats.mip_coverage > 0.0 and dist * mats.mip_coverage > 1.0:
    lod = wp.clamp(wp.log2(dist * mats.mip_coverage), 0.0, 6.0)
  raw = texture.sample_layout(mats.textures[tex_id], mats.tex_layout[tex_id], uv, lod)[0]
  a = wp.clamp(raw * affine[0][0] + affine[1][0], 0.0, 1.0)
  return wp.min(a * (1.0 + 0.25 * lod), 1.0)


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
def shape_frame(frame: wp.mat33) -> tuple[wp.mat33, wp.mat33, float, bool]:
  """Shape frame with one uniform factor removed, its inverse, that factor, and shear/stretch flag."""
  scale = frame_scale(frame)
  if scale <= 1.0e-12:
    eye = wp.identity(n=3, dtype=float)
    return eye, eye, 1.0, False
  basis = frame * (1.0 / scale)
  affine = frame_affine(frame)
  if affine:
    return basis, wp.inverse(basis), scale, True
  return basis, wp.transpose(basis), scale, False


@wp.func
def facing_in_frame(
  basis: wp.mat33, inverse: wp.mat33, affine: bool, direction: wp.vec3, normal: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.float32]:
  """Direction and normal are dual under a non-orthogonal basis."""
  if not affine:
    return facing(inverse, direction, normal)
  local_dir = wp.normalize(inverse @ direction)
  local_normal = wp.normalize(wp.transpose(basis) @ normal)
  side = wp.where(wp.dot(normal, direction) > 0.0, -1.0, 1.0)
  return local_dir, local_normal * side, side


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
    the instance's own material, its shading bits, `shading_bits`, and its cut-out)."""
    if emission > 0.0:
      surface.emissive = scalar_emission(mats, worldid, mat_id, surface.base_color, emission)

    if wp.static(alpha_cutout):
      # A cut-out surface that passed the alpha test (cutout.py) is opaque: the instance's own
      # material (a graph leaf's MASK is tested at its hit, `make_leaf_hit`).
      if own and mat_id >= 0:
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
def make_surface_at(  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
  f: Features, *, surface_ext: bool = True, graph_inputs: bool = False, authored_normals: bool = False,
):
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
  if authored_normals:
    shape_normal = make_path_shape_normal(f, has_mesh=has_mesh, has_primitive=has_primitive)
  else:
    shape_normal = make_shape_normal(f, has_mesh=has_mesh, has_primitive=has_primitive, explicit=True)
  # The maps but the channels a graph leaf takes from its optics or bound inputs.
  apply_maps = make_apply_maps(f, has_mesh=has_mesh, has_primitive=has_primitive, leaf=True)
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
  setting = toggles.setting_on(f)  # translucent layers: a tier build reads them at run time
  # A leaf's own transmission switches its translucent layer (`finish_surface` reads the row's).
  leaf_transmission = graph_inputs and f.transmissive
  leaf_hit = make_leaf_hit(f)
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
    optics = Optics()
    leaf = False
    coat = float(0.0)
    if wp.static(graph_inputs):
      # A graph leaf (not an instance's own material): its optics at the hit from the world's raw
      # inputs and the values it binds (`make_leaf_hit`), its color and opacity set after the maps
      # (their color and opacity texels are its factors), its reflectance and coat weight now.
      leaf = not own and mat_id >= 0 and mat_id < mats.graph.optics.shape[0]
      if leaf:
        optics = leaf_hit(geo, mats, worldid, hit, point, direction, footprint, mat_id, inputs)
        surface.reflectance = optics.reflectance
        coat = _raw_input(
          mats.graph.coat_weight, worldid, mat_id, mats.graph.optics[mat_id, wp.static(int(LeafOptic.COAT_WEIGHT))]
        )
        if (inputs.bound & wp.static(BOUND_COAT)) != 0:
          coat = wp.clamp(inputs.coat, 0.0, 1.0)
        surface = _leaf_roughness(mats.graph, worldid, mat_id, inputs, coat, surface)
      elif (inputs.bound & wp.static(BOUND_ROUGHNESS)) != 0:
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
        if wp.static(graph_inputs):
          # A leaf's substrate is eligible by its transmission at the hit, not its row's.
          if leaf and mats.material_diffuse_roughness.shape[1] > 0:
            sss = mats.graph.optics[mat_id, wp.static(int(LeafOptic.SUBSURFACE_WEIGHT))]
            diffuse_values = substrate_diffuse(mats, worldid, mat_id, optics.transmission <= 0.0 and sss <= 0.0)
        surface.diffuse_roughness = diffuse_values[0]
        surface.diffuse_base_weight = diffuse_values[1]
    layered_on = False
    if wp.static(layered or coat_frame):
      layered_on = gate(surface.bits, wp.static(toggles.CLASS_LAYERS))
    if wp.static(f.clearcoat):
      if wp.static(graph_inputs):
        # A leaf's coat is its effective weight (bound, else the world's), as float: a weight > 0
        # coats a base row without one, 0 takes the row's off.
        if leaf:
          surface.bits = wp.where(
            coat > 0.0, surface.bits | wp.static(toggles.CLASS_COAT), surface.bits & wp.static(~toggles.CLASS_COAT)
          )
      # Load clearcoat weight and roughness before `apply_maps` so coat normal-map Toksvig AA
      # (`uv_maps.make_layer_normals`) widens the authored coat roughness instead of being lost.
      if gate(surface.bits, wp.static(toggles.CLASS_COAT)):
        coat_bits = shading_bits(mats, worldid, instance_id, mat_id, own)
        surface.clearcoat = wp.float32((coat_bits >> wp.static(COAT_WEIGHT_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        surface.clearcoat_roughness = wp.float32((coat_bits >> wp.static(COAT_ROUGHNESS_SHIFT)) & 255) * wp.static(1.0 / 255.0)
        if wp.static(graph_inputs):
          if leaf:
            surface.clearcoat = coat
            surface.clearcoat_roughness = _raw_input(
              mats.graph.coat_roughness, worldid, mat_id, surface.clearcoat_roughness
            )
            if (inputs.bound & wp.static(BOUND_COAT_ROUGHNESS)) != 0:
              surface.clearcoat_roughness = inputs.coat_roughness
    if wp.static(layered):
      if layered_on:
        surface = layer_inputs(mats, worldid, mat_id, surface)

    gtype = geo.instance_type[instance_id]
    gpos, frame = pose(geo, worldid, instance_id)
    gmat, gmat_t, scale, nonorthogonal = shape_frame(frame)
    normal_to_world = wp.transpose(gmat_t)
    local_dir, local_normal, side = facing_in_frame(gmat, gmat_t, nonorthogonal, direction, hit.normal)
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
        skip = int(0)
        if wp.static(graph_inputs):
          # A leaf's color and opacity texels are its optics' (`make_leaf_hit`); a bound
          # roughness, metalness or normal replaces its texture channel.
          if leaf:
            skip = wp.static(maps.SKIP_COLOR | maps.SKIP_OPACITY)
          if (inputs.bound & wp.static(BOUND_ROUGHNESS)) != 0:
            skip = skip | wp.static(maps.SKIP_ROUGHNESS)
          if (inputs.bound & wp.static(BOUND_METALNESS)) != 0:
            skip = skip | wp.static(maps.SKIP_METALNESS)
          if (inputs.bound & wp.static(BOUND_NORMAL)) != 0:
            skip = skip | wp.static(maps.SKIP_NORMAL)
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
          skip,
        )
        did_maps = True
    if not did_maps and mat_id >= 0 and mats.material_tex_variation.shape[0] > 0:
      hue = batched(mats.material_tex_variation, worldid, mat_id)[3]
      if hue != 0.0 and mats.material_tex_affine.shape[0] > 0:
        affine_world = table_row(worldid, mats.material_tex_affine.shape[0])
        if mats.material_tex_affine[affine_world, mat_id, wp.static(int(TexRole.RGB))][1][3] != 0.0:
          surface.base_color = maps.rotate_hue(surface.base_color, hue)
    if wp.static(graph_inputs):
      if leaf:
        surface.base_color = optics.color
        surface.alpha = optics.opacity
      if (inputs.bound & wp.static(BOUND_EMISSION)) != 0:
        surface.emissive = inputs.emission
        emission = 0.0  # `finish_surface` keeps it
      if (inputs.bound & wp.static(BOUND_NORMAL)) != 0:
        bound_normal = wp.transpose(gmat) @ inputs.normal
        if wp.length_sq(bound_normal) > 0.0:
          shading = wp.normalize(bound_normal)

    # Interpolated and mapped normals can face away from the viewer near silhouettes.
    shading = face_viewer(shading, -local_dir)
    normal = wp.normalize(normal_to_world @ shading)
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
    if wp.static(leaf_transmission):
      # The leaf's transmission, not its row's static bit, makes its layer transmissive.
      if leaf:
        surface.specular_only = (
          optics.transmission > 0.0
          and surface.alpha < wp.static(OPAQUE)
          and field(surface.bits2, wp.static(toggles.SURF_TRANSMISSIVE))
          and setting(geo.rt.flags, geo.bits2, wp.static(toggles.TRANSPARENCY))
        )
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
    surface.outward = wp.normalize(normal_to_world @ local_normal)
    ray_eps = ray_offset(point, offset_floor(geo, instance_id))
    surface.origin = point + gmat @ lift + surface.outward * ray_eps
    surface.back_origin = point - surface.outward * ray_eps
    surface.ambient_normal = ambient_normal(wp.normalize(normal_to_world @ face_viewer(unmapped, -local_dir)), normal)
    if wp.static(coat_frame):
      if layered_on:
        if wp.static(graph_inputs):
          if (inputs.bound & wp.static(BOUND_COAT_NORMAL)) != 0:
            surface.coat_normal_local = gmat_t @ inputs.coat_normal
        surface = coat_frame_of(mats, mat_id, unmapped, shading, local_dir, gmat, normal, direction, surface)
    if wp.static(layered):
      if layered_on:
        nov = wp.max(wp.dot(normal, -direction), 1.0e-4)
        surface = layer_frame(geo, mats, worldid, hit, gtype, is_mesh, local, local_normal, gmat, normal, nov, surface)
    return surface, normal

  return surface_at
