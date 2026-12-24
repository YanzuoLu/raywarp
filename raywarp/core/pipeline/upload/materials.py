"""Host materials -> core material tables, textures and the instances' material tables.

The device values come from `derive.derive` (the OpenPBR inputs -> base color, opacity,
roughness, reflectance, coat, emission: the one place they are converted); this module packs the
textures and texel maps around them. Texture slots become core textures
(`pool.TexturePool`): base color -> RGB (mips weighted by the opacity map for cut-out /
blended materials), metalness / roughness / occlusion -> one packed ORM texture, normal ->
NORMAL, emission color -> EMISSIVE (a constant emission color reads a 1 x 1 white texture),
opacity -> OPACITY. The core textures hold only selected channels (normal-map green inverted:
images are flipped vertically; an opacity of negative scale inverted); every per-material factor
is the material's texel map per role (`material.tex_affine`: UsdUVTexture scale / bias, occlusion
strength, a normal map's per-axis strength / flip (`normal_rows`), the emission color as a tint),
applied where the texture is sampled, so materials sharing an image share its core texture.
A material samples every slot with one UV set and transform (`uv_plans.py`): a scale is its
`material.tex_repeat`, the rest of a transform and a second UV set are its mesh instances'
(`MeshInstances`). Emission stays physical [nits] (`Capabilities.physical_emission`).
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Final, NamedTuple

import numpy as np
import warp as wp

from raywarp._base.types import (
  LEAF_BASE_TINT,
  LEAF_COUPLED_COAT,
  LEAF_OPTIC_COLUMNS,
  LEAF_RAW_BASE,
  LEAF_ROUGHNESS_MAP,
  NLAYERED_TEXROLE,
  NOPENPBR_TEXROLE,
  NTEXROLE,
  TEX_IDENTITY,
  LayerFlag,
  LeafOptic,
  TexRole,
  tex_affine,
)
from raywarp.core.pipeline.derive.materials import (
  LAYERED_INPUTS,
  MAPPED_INPUTS,
  Alpha,
  DerivedMaterials,
  base_shares,
  couplable_coat,
  derive,
  material_values,
)
from raywarp.core.pipeline.textures.formats import DEFAULT_STORAGE, TextureStorage
from raywarp.core.pipeline.textures.pool import (
  ONE,
  Channel,
  Coverage,
  Recipe,
  TexturePool,
  constant_image_texel,
  converted_view,
)
from raywarp.core.pipeline.upload.optics import (
  InstanceOptics,
  MaterialOptics,
  OpticsInputs,
  compose,
  leaf_affine_slots,
  leaf_rows,
  material_optics,
  optics_inputs,
  solid_leaves,
)
from raywarp.core.post.grading.color import srgb_to_linear
from raywarp.scene.images import colorspace
from raywarp.scene.images.colorspace import ColorSpace, stored_as_is
from raywarp.scene.model.graph_inputs import GATES, resolve_inputs
from raywarp.scene.model.material import INPUTS
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.shader_graph import (
  BINDING_SEMANTIC,
  BINDING_TEXTURE,
  CODE_OP,
  LEAF_COLUMNS,
  ROOT_LEAF,
  ROOT_NLEAF,
  Binding,
  GraphProgram,
  Op,
)
from raywarp.scene.model.tables import MaterialExtras, Materials
from raywarp.scene.model.types import (
  AlphaMode,
  Column,
  InstanceFlags,
  Json,
  MaterialFlags,
  PixelType,
  Rows,
  Slot,
  Texels,
  TextureId,
  Wrap,
)
from raywarp.scene.model.unsupported import MaterialUse

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

  from raywarp.core.shade.materials.material import SurfaceExt

# Texel maps (`types.tex_affine`) of materials x slots: (m, NTEXROLE, 2, 4).
type TexAffines[NRoles: IntVar] = np.ndarray[[int, NRoles, 2, 4], np.dtype[np.float32]]
# One material's texel maps per slot: (NTEXROLE, 2, 4).
type RoleAffines[NRoles: IntVar] = np.ndarray[[NRoles, 2, 4], np.dtype[np.float32]]
# Texel map entries this close to a unit / flip map's (float32 rounding) are those.
_UNIT_TOL: Final = 1e-6
# An alpha-test cutoff no texel in [0, 1] passes.
NEVER_PASSES: Final = 2.0
# Condition number of a UV transform's linear part above which it has no usable inverse (a zero
# scale): float32 UVs keep ~7 digits, so larger ratios lose the inverse's precision entirely.
_SINGULAR: Final = 1e7
# Max component distance from tangent-space (0, 0, 1) treated as a flat normal map: covers float
# (0, 0, 1) and 8-bit (127..128, 127..128, 255) whose decode error is 1/255 = 0.00392.
_FLAT_NORMAL_TOL: Final = 5.0e-3
# Constant ORM textures with occlusion >= this fold roughness/metalness into scalar fields.
_FLAT_OCCLUSION_MIN: Final = 0.999


class _ConstantFolder:
  """Detects constant non-BORDER host textures before mip/BC generation and evaluates their
  linear 4-channel texel value so flat normal maps and constant RGB/ORM maps fold directly into
  scalar material fields (`texid = -1`)."""

  def __init__(self, scene: Scene, report: LoadReport) -> None:
    self._scene = scene
    self._report = report
    self._image_const: dict[int, Texels | None] = {}
    self._converted: dict[tuple[int, ColorSpace, bool], tuple[Texels, ColorSpace]] = {}
    self.folded: int = 0

  def _source_linear(self, texture: TextureId, *, color: bool, hdr: bool) -> np.ndarray[[4], np.dtype[np.float64]] | None:
    """Linear float64 RGBA value of constant non-BORDER host `texture`, or None."""
    textures = self._scene.textures
    wrap = textures.wrap[texture]
    if int(wrap[0]) == int(Wrap.BLACK) or int(wrap[1]) == int(Wrap.BLACK):
      return None
    image = int(textures.image[texture])
    px = constant_image_texel(self._scene, image, self._image_const)
    if px is None:
      return None
    space = colorspace.from_code(int(textures.colorspace[texture]))
    if color:
      pixel = int(self._scene.images.pixel[image])
      if not stored_as_is(space, float_texels=pixel != PixelType.U8):
        key = (image, space, hdr)
        cached = self._converted.get(key)
        if cached is None:
          done = converted_view(px, space, hdr=hdr)
          cached = (done.texels, done.space)
          self._converted[key] = cached
          where = f"texture {texture}"
          self._report.approx(f"gpu.texture.colorspace:{space.value}(converted to Rec.709 at upload)", where)
          if done.negative:
            self._report.approx("gpu.texture.colorspace.gamut_clamped", where)
          if done.clipped:
            self._report.approx("gpu.texture.colorspace.gamut_clamped(above 1 clipped)", where)
        px, space = cached
      if px.dtype == np.uint8:
        f = px[0, 0].astype(np.float64) / 255.0
      else:
        f = px[0, 0].astype(np.float64)
      if space == ColorSpace.SRGB_REC709:
        f[:3] = srgb_to_linear(f[:3].astype(np.float32)).astype(np.float64)
      return f if np.all(np.isfinite(f)) else None
    f = px[0, 0].astype(np.float64) / 255.0 if px.dtype == np.uint8 else px[0, 0].astype(np.float64)
    return f if np.all(np.isfinite(f)) else None

  def recipe_value(self, recipe: Recipe, *, color: bool, hdr: bool = False) -> np.ndarray[[4], np.dtype[np.float64]] | None:
    """Linear float64 4-channel value of `recipe` when every bound source is constant and
    non-BORDER, else None."""
    out = np.ones(4, np.float64)
    per_tex: dict[TextureId, np.ndarray[[4], np.dtype[np.float64]]] = {}
    for k, (t, ch, invert) in enumerate(recipe):
      if t < 0:
        continue
      vals = per_tex.get(t)
      if vals is None:
        vals = self._source_linear(t, color=color, hdr=hdr)
        if vals is None:
          return None
        per_tex[t] = vals
      v = float(vals[ch])
      out[k] = 1.0 - v if invert else v
    return out

  @staticmethod
  def is_flat_normal(val: np.ndarray[[4], np.dtype[np.float64]], rows: np.ndarray[[2, 4], np.dtype[np.float32]]) -> bool:
    """Whether constant normal texel `val` through `normal_rows` `rows` decodes within
    `_FLAT_NORMAL_TOL` of tangent-space `(0, 0, 1)`."""
    mapped = rows[0, :3].astype(np.float64) * val[:3] + rows[1, :3].astype(np.float64)
    nts = 2.0 * mapped - 1.0
    return (
      abs(float(nts[0])) <= _FLAT_NORMAL_TOL
      and abs(float(nts[1])) <= _FLAT_NORMAL_TOL
      and abs(float(nts[2]) - 1.0) <= _FLAT_NORMAL_TOL
    )


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class MaterialTables[NRoles: IntVar]:
  """Core material tables of the host materials.

  Attributes:
    derived: the device values of the materials (`derive.derive`): base color and opacity
      (`derived.base`), metalness, roughness, reflectance, emission, coat, flags.
    pool: their core textures.
    texid: (m, NTEXROLE) core texture id per slot (-1: none).
    tex_affine: (m, NTEXROLE, 2, 4) texel map per slot ([scale, bias] rows, `types.tex_affine`).
    uniform: (m,) world-space (texuniform) UVs.
    alpha_map: (m,) an opacity map with texels below 1 (not a cut-out).
    see_alpha: (m,) the opacity factor of blended materials' see-through part (`_see_alpha`;
      -1: not blended): their shadow transmittance before the surface's Fresnel is
      `optics.see_through` of it and their base color.
    optics: the materials' optics (`optics.py`: refraction, volume absorption).
    cutoff: (m,) alpha-test cutoff on the opacity texture's texel (before its texel map; 0: none).
    layer_flags: (m,) LayerFlag bits (`derive.Layers.flags` and the bound layered maps).
    graph_image_slots: the core texture of each IMAGE binding row of `Scene.graph`, by row
      (`graph_image_slots`).
    leaf_slots: (m, 2) each row's slots in `leaf_affine` (`optics.leaf_affine_slots`).
    leaf_affine: (K, 2, 4) the texel maps graph leaves read as the textures give them: a C row's
      RGB and RGBA maps before the base color's split folds them (`_fold_base_maps`), an M row's
      OPACITY map before the alpha test rewrites it (`_cutoff`).
  """

  derived: DerivedMaterials
  pool: TexturePool
  texid: Rows[np.int32, NRoles]
  tex_affine: TexAffines[NRoles]
  uniform: Column[np.bool_]
  alpha_map: Column[np.bool_]
  see_alpha: Column[np.float32]
  optics: MaterialOptics
  cutoff: Column[np.float32]
  layer_flags: Column[np.int32]
  surface_ext: wp.array[SurfaceExt, [int, int]] | None = None
  graph_image_slots: dict[int, int] = dataclasses.field(default_factory=dict)
  leaf_slots: Rows[np.int32, 2] = dataclasses.field(default_factory=lambda: np.zeros((0, 2), np.int32))
  leaf_affine: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 2, 4), np.float32))

  def scaled_normal_maps(self) -> Column[np.bool_]:
    """The normal-map mask with this table's matched texture/affine role width."""
    return scaled_normal_maps(self.texid, self.tex_affine)


type PreparedMaterials = MaterialTables[10] | MaterialTables[11] | MaterialTables[15]


class _Mapped(NamedTuple):
  """A slot component: its recipe channel and the texel map scale * texel + bias applied to it."""

  channel: Channel
  scale: float
  bias: float


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Bindings:
  """The texture bindings of host material `i`: its slots (`Materials.tex*` row i, bound to one of
  the `ntex` host textures) and its extra inputs' maps (`extra`, `_extra_maps`)."""

  mats: Materials
  ntex: int
  i: int
  extra: dict[str, _Extra]

  def texture(self, slot: Slot) -> TextureId | None:
    """The host texture bound to `slot`, or None."""
    t = TextureId(int(self.mats.tex[self.i, slot]))
    return t if 0 <= t < self.ntex else None

  def channel(self, slot: Slot, ch: int) -> _Mapped | None:
    """Slot `slot`'s component `ch` (UsdUVTexture scale / bias), or None if unbound."""
    t = self.texture(slot)
    if t is None:
      return None
    mats, i = self.mats, self.i
    c = int(mats.tex_channel[i, slot])
    s, o = float(mats.tex_scale[i, slot, min(ch, 3)]), float(mats.tex_bias[i, slot, min(ch, 3)])
    return _Mapped(Channel(t, ch if c < 0 else c), s, o)

  def rgb(self, slot: Slot) -> tuple[_Mapped, _Mapped, _Mapped] | None:
    """Slot `slot`'s three rgb components when the slot is bound, else None."""
    r, g, b = (self.channel(slot, k) for k in range(3))
    return None if r is None or g is None or b is None else (r, g, b)

  def opacity(self) -> _Mapped | None:
    """The opacity component with a non-negative scale (a negative one inverts the channel:
    s t + o = -s (1 - t) + s + o), so the alpha test is a threshold on the texel (`_cutoff`)."""
    m = self.channel(Slot.GEOMETRY_OPACITY, 0)
    if m is None or m.scale >= 0.0:
      return m
    return _Mapped(m.channel._replace(invert=True), -m.scale, m.bias + m.scale)


def _cutoff(alpha: Alpha, opacity: _Mapped | None) -> float | None:
  """The alpha-test cutoff on the opacity texel t, passing where scale * t + bias >= the cutoff
  (0: no test; None: every texel passes, the surface is opaque).
  """
  if alpha.cutoff <= 0.0 or opacity is None:
    return alpha.cutoff
  if opacity.scale <= 0.0:  # a constant opacity: it passes everywhere or nowhere
    return None if opacity.bias >= alpha.cutoff else NEVER_PASSES
  cut = (alpha.cutoff - opacity.bias) / opacity.scale
  return cut if cut > 0.0 else None


def _normal_recipe(texture: TextureId) -> Recipe:
  """The recipe of a normal map: its rgb channels, green inverted (`normal_rows`)."""
  return (Channel(texture, 0), Channel(texture, 1, invert=True), Channel(texture, 2), ONE)


def _mapped_rows(
  mapped: Sequence[_Mapped | None], scale: float = 1.0, bias: float = 0.0
) -> np.ndarray[[2, 4], np.dtype[np.float32]]:
  """The texel map (2, 4) of up to four slot components, each then scaled by `scale` and offset by
  `bias` (unbound components and the rest: identity).
  """
  rows = TEX_IDENTITY.copy()
  for k, m in enumerate(mapped):
    if m is not None:
      rows[:, k] = (scale * m.scale, scale * m.bias + bias)
  return rows


def _register_rgb(
  pool: TexturePool,
  bound: _Bindings,
  *,
  blended: bool,
  opacity: _Mapped | None,
  folder: _ConstantFolder | None,
  derived: DerivedMaterials,
  opaque_share: np.ndarray[[3], np.dtype[np.float64]],
  transmitted_share: np.ndarray[[3], np.dtype[np.float64]],
) -> tuple[int, np.ndarray[[2, 4], np.dtype[np.float32]]]:
  """Registers `TexRole.RGB`, or folds constant RGB into `derived.base` with `texid = -1`."""
  rgb = bound.rgb(Slot.BASE_COLOR)
  if rgb is None:
    return -1, TEX_IDENTITY.copy()
  rgb_recipe: Recipe = (rgb[0].channel, rgb[1].channel, rgb[2].channel, ONE)
  rgb_rows = _mapped_rows(rgb)
  rgb_val = None if folder is None else folder.recipe_value(rgb_recipe, color=True)
  if rgb_val is not None:
    i = bound.i
    c = rgb_rows[0, :3].astype(np.float64) * rgb_val[:3] + rgb_rows[1, :3].astype(np.float64)
    if np.any(transmitted_share > 0.0):
      total = opaque_share + transmitted_share
      derived.base[i, :3] = np.where(total > 0.0, opaque_share * c + transmitted_share, 0.0).astype(np.float32)
    else:
      derived.base[i, :3] = (derived.base[i, :3].astype(np.float64) * c).astype(np.float32)
    # Sentinel in affine[RGB, 1, 3] marks folded RGB for per-world `tex_variation` hue rotation.
    folded_rows = TEX_IDENTITY.copy()
    folded_rows[1, 3] = 1.0
    assert folder is not None
    folder.folded += 1
    return -1, folded_rows
  coverage = Coverage(*opacity) if blended and opacity is not None else None
  return pool.get(rgb_recipe, color=True, coverage=coverage), rgb_rows


def _register_orm(
  pool: TexturePool,
  bound: _Bindings,
  *,
  folder: _ConstantFolder | None,
  derived: DerivedMaterials,
) -> tuple[int, np.ndarray[[2, 4], np.dtype[np.float32]]]:
  """Registers `TexRole.ORM`, or folds constant ORM (`O >= _FLAT_OCCLUSION_MIN`) into scalars."""
  orm = [bound.channel(s, 0) for s in (Slot.OCCLUSION, Slot.SPECULAR_ROUGHNESS, Slot.BASE_METALNESS)]
  if not any(m is not None for m in orm):
    return -1, TEX_IDENTITY.copy()
  chans = [ONE if m is None else m.channel for m in orm]
  orm_recipe: Recipe = (chans[0], chans[1], chans[2], ONE)
  strength = float(bound.mats.ext_occlusion_strength[bound.i])
  orm_rows = _mapped_rows(orm)
  orm_rows[:, 0] = _mapped_rows(orm[:1], strength, 1.0 - strength)[:, 0]
  orm_val = None if folder is None else folder.recipe_value(orm_recipe, color=False)
  if orm_val is not None:
    mapped_orm = np.clip(orm_rows[0, :3].astype(np.float64) * orm_val[:3] + orm_rows[1, :3].astype(np.float64), 0.0, 1.0)
    if float(mapped_orm[0]) >= _FLAT_OCCLUSION_MIN:
      i = bound.i
      r_eff = float(derived.specular_roughness[i]) * float(mapped_orm[1])
      # If SPECULAR_ROUGHNESS was bound as a constant texture under a coupled OpenPBR coat,
      # `derive` skipped coat roughening expecting a textured lookup; apply it on the folded scalar.
      if (
        int(bound.mats.tex[i, Slot.SPECULAR_ROUGHNESS]) >= 0
        and float(bound.mats.coat_weight[i]) > 0.0
        and (int(bound.mats.ext_flags[i]) & int(MaterialFlags.COAT_GLTF | MaterialFlags.PRINCIPLED_BSDF)) == 0
      ):
        c_r = float(bound.mats.coat_roughness[i])
        under = min(1.0, 2.0 * c_r**4 + r_eff**4) ** 0.25
        r_eff = r_eff + (under - r_eff) * float(bound.mats.coat_weight[i])
      derived.specular_roughness[i] = r_eff
      derived.base_metalness[i] = float(derived.base_metalness[i]) * float(mapped_orm[2])
      # Sentinel in affine[ORM, 1, 3] marks folded ORM; [1, 1] / [1, 2] preserve mapped roughness /
      # metallic provenance for live scalar writers (`integrations/isaaclab/scalars.py`).
      folded_rows = TEX_IDENTITY.copy()
      folded_rows[1, 3] = 1.0
      folded_rows[1, 1] = 1.0 if orm[1] is not None else 0.0
      folded_rows[1, 2] = 1.0 if orm[2] is not None else 0.0
      assert folder is not None
      folder.folded += 1
      return -1, folded_rows
  return pool.get(orm_recipe, color=False), orm_rows


def _register_textures[NRoles: IntVar](
  pool: TexturePool,
  bound: _Bindings,
  *,
  nroles: Int[NRoles],
  opacity: _Mapped | None,
  tint: np.ndarray[[3], np.dtype[np.float32]] | None,
  folder: _ConstantFolder | None,
  derived: DerivedMaterials,
  opaque_share: np.ndarray[[3], np.dtype[np.float64]],
  transmitted_share: np.ndarray[[3], np.dtype[np.float64]],
) -> tuple[np.ndarray[[NRoles], np.dtype[np.int32]], RoleAffines[NRoles]]:
  """(core texture id per slot, texel map per slot) of a material's `bound` textures, registered
  in `pool`; `opacity`: its opacity channel (`_Bindings.opacity`); `tint`: its derived emission
  tint (None: it emits nothing). When `folder` is provided, flat normal maps and constant
  RGB/ORM maps fold directly into `derived` with `texid = -1`."""
  mats, i, extra = bound.mats, bound.i, bound.extra
  texid = np.full(nroles, -1, np.int32)
  affine = np.tile(TEX_IDENTITY, (nroles, 1, 1))
  blended = int(mats.ext_alpha_mode[i]) != AlphaMode.OPAQUE
  texid[TexRole.RGB], affine[TexRole.RGB] = _register_rgb(
    pool,
    bound,
    blended=blended,
    opacity=opacity,
    folder=folder,
    derived=derived,
    opaque_share=opaque_share,
    transmitted_share=transmitted_share,
  )
  texid[TexRole.ORM], affine[TexRole.ORM] = _register_orm(pool, bound, folder=folder, derived=derived)
  # Normal map (green inverted: `normal_rows`), its binding's scale / bias in the texel map.
  nrm = bound.texture(Slot.GEOMETRY_NORMAL)
  if nrm is not None:
    nrm_recipe = _normal_recipe(nrm)
    nrm_rows = normal_rows(mats.tex_scale[i, Slot.GEOMETRY_NORMAL], mats.tex_bias[i, Slot.GEOMETRY_NORMAL])
    nrm_val = None if folder is None else folder.recipe_value(nrm_recipe, color=False)
    if nrm_val is not None and _ConstantFolder.is_flat_normal(nrm_val, nrm_rows):
      # Keep the unpacked normal affine row (`texid = -1` skips sampling and `scaled_normal_maps`).
      affine[TexRole.NORMAL] = nrm_rows
      assert folder is not None
      folder.folded += 1
    else:
      texid[TexRole.NORMAL] = pool.get(nrm_recipe, color=False, normal=True)
      affine[TexRole.NORMAL] = nrm_rows
  if tint is not None:
    texid[TexRole.EMISSIVE], affine[TexRole.EMISSIVE] = _register_emission(pool, bound, tint=tint)
  # Opacity (blend / mask only).
  if blended and opacity is not None:
    texid[TexRole.OPACITY] = pool.get((opacity.channel, ONE, ONE, ONE), color=False, red_range=True)
    affine[TexRole.OPACITY] = _mapped_rows([opacity])
  diffuse = extra.get("base_diffuse_roughness")
  if diffuse is not None:
    texid[TexRole.DIFFUSE_ROUGHNESS] = pool.get((diffuse.channel(0), ONE, ONE, ONE), color=False)
    affine[TexRole.DIFFUSE_ROUGHNESS] = _mapped_rows([diffuse.mapped(0)])
  if nroles >= NLAYERED_TEXROLE:
    _register_layers(pool, extra, texid, affine, folder=folder)
  return texid, affine


def _register_layers(
  pool: TexturePool,
  extra: dict[str, _Extra],
  texid: np.ndarray[[int], np.dtype[np.int32]],
  affine: RoleAffines[int],
  *,
  folder: _ConstantFolder | None = None,
) -> None:
  """The layered roles of one material (`texid` / `affine` filled in place): the anisotropy
  strength (x), the fuzz color (rgb, sRGB-decoded) and roughness (a), the coat and detail normal
  maps (green inverted, their bindings' strengths in the texel map: `normal_rows`)."""
  aniso = extra.get("specular_roughness_anisotropy")
  if aniso is not None:
    texid[TexRole.ANISOTROPY] = pool.get((aniso.channel(0), ONE, ONE, ONE), color=False)
    affine[TexRole.ANISOTROPY] = _mapped_rows([aniso.mapped(0)])
  color, rough = extra.get("fuzz_color"), extra.get("fuzz_roughness")
  if color is not None or rough is not None:
    r, g, b = (ONE, ONE, ONE) if color is None else (color.channel(0), color.channel(1), color.channel(2))
    texid[TexRole.FUZZ] = pool.get((r, g, b, ONE if rough is None else rough.channel(0)), color=color is not None)
    rows = _mapped_rows([None if color is None else color.mapped(k) for k in range(3)])
    if rough is not None:
      rows[:, 3] = _mapped_rows([rough.mapped(0)])[:, 0]
    affine[TexRole.FUZZ] = rows
  coat_normal = extra.get("geometry_coat_normal")
  if coat_normal is not None:
    nrm_recipe = _normal_recipe(coat_normal.texture)
    nrm_rows = normal_rows(coat_normal.scale, coat_normal.bias)
    nrm_val = None if folder is None else folder.recipe_value(nrm_recipe, color=False)
    if nrm_val is not None and _ConstantFolder.is_flat_normal(nrm_val, nrm_rows):
      assert folder is not None
      folder.folded += 1
    else:
      texid[TexRole.COAT_NORMAL] = pool.get(nrm_recipe, color=False, normal=True)
      affine[TexRole.COAT_NORMAL] = nrm_rows
  spec_color = extra.get("specular_color")
  if spec_color is not None:
    texid[TexRole.SPECULAR_COLOR] = pool.get(
      (spec_color.channel(0), spec_color.channel(1), spec_color.channel(2), ONE), color=True
    )
    affine[TexRole.SPECULAR_COLOR] = _mapped_rows([spec_color.mapped(k) for k in range(3)])


def normal_rows(
  scale: np.ndarray[[4], np.dtype[np.float32]], bias: np.ndarray[[4], np.dtype[np.float32]]
) -> np.ndarray[[2, 4], np.dtype[np.float32]]:
  """The texel map (2, 4) of a normal-map binding whose tangent-space normal is n = scale x
  texel + bias per component (scene/model/normal_map.py: any per-axis strength or flip, exactly).

  The device decodes a mapped texel v as 2 v - 1 along (T, -B, N) (`maps.normal_map`: its
  bitangent runs along -dp/dv, MuJoCo's top-left UVs), and host images are flipped vertically, so
  the core texture's green is inverted (t' = 1 - t): v = (s t + b + 1) / 2 for x and z, and
  2 v - 1 = -(s (1 - t') + b) for y. The plain unpack (scale 2, bias -1) gives the identity map
  and the green inversion; a strength k (scale 2 k, bias -k) gives k t + (1 - k) / 2.
  """
  s, b = scale.astype(np.float64), bias.astype(np.float64)
  rows = TEX_IDENTITY.astype(np.float64)
  rows[0, :3] = 0.5 * s[:3]
  rows[1, 0], rows[1, 2] = 0.5 * (b[0] + 1.0), 0.5 * (b[2] + 1.0)
  rows[1, 1] = 0.5 * (1.0 - (s[1] + b[1]))
  return rows.astype(np.float32)


def scaled_normal_maps[NRoles: IntVar](texid: Rows[np.int32, NRoles], tex_affine: TexAffines[NRoles]) -> Column[np.bool_]:
  """(m,) materials (`MaterialTables.texid` / `tex_affine`) whose normal texel map changes the
  decoded length: a per-axis strength or offset (the plain unpack and its flips map each
  component's texel by (1, 0) or (-1, 1) and keep the length). `Features.scaled_normal_map`
  compiles their decode in: Toksvig on the fetched texel, the texel map unclamped."""
  rows = tex_affine[:, TexRole.NORMAL, :, :3].astype(np.float64)
  unit = (np.abs(rows[:, 0] - 1.0) < _UNIT_TOL) & (np.abs(rows[:, 1]) < _UNIT_TOL)
  flip = (np.abs(rows[:, 0] + 1.0) < _UNIT_TOL) & (np.abs(rows[:, 1] - 1.0) < _UNIT_TOL)
  return ~np.all(unit | flip, axis=1) & (texid[:, TexRole.NORMAL] >= 0)


def _register_emission(
  pool: TexturePool, bound: _Bindings, *, tint: np.ndarray[[3], np.dtype[np.float32]]
) -> tuple[int, np.ndarray[[2, 4], np.dtype[np.float32]]]:
  """(core texture id, texel map) of a material's emission: its emissive texture tinted by `tint`
  (emitted color / peak), or `(-1, scalar_tint_rows)` when untextured (`affine[1, 3] = 1.0`
  sentinel read by `material.scalar_emission`, avoiding a dummy 1x1 GPU texture)."""
  emissive = bound.rgb(Slot.EMISSION_COLOR)
  if emissive is None:
    rows = TEX_IDENTITY.copy()
    rows[0, :3] = tint
    rows[1, 3] = 1.0
    return -1, rows
  texture = pool.get((emissive[0].channel, emissive[1].channel, emissive[2].channel, ONE), color=True, hdr=True)
  rows = _mapped_rows(emissive)
  rows[:, :3] *= tint
  return texture, rows


def material_tables(
  scene: Scene,
  report: LoadReport,
  *,
  device: wp.Device,
  storage: TextureStorage = DEFAULT_STORAGE,
  fold_constant: bool = True,
) -> PreparedMaterials:
  """The core material tables of `scene` on `device` (`MaterialTables`): `NTEXROLE` texture roles
  wide, `NOPENPBR_TEXROLE` when a diffuse-roughness map is bound, `NLAYERED_TEXROLE` when a
  layered map is bound (`LAYERED_INPUTS`)."""
  mapped = _extra_maps(scene.material_extras, ntexture=len(scene.textures))
  inputs = {name for maps in mapped.values() for name in maps}
  table = functools.partial(
    _material_tables, scene, report, device=device, storage=storage, mapped=mapped, fold_constant=fold_constant
  )
  if inputs & set(LAYERED_INPUTS):
    return table(nroles=NLAYERED_TEXROLE)
  if "base_diffuse_roughness" in inputs:
    return table(nroles=NOPENPBR_TEXROLE)
  return table(nroles=NTEXROLE)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Extra:
  """A texture bound to an extra OpenPBR input (one `MaterialExtras` texture row).

  Attributes:
    texture: its texture id.
    selected: its channel (-1: CHANNEL_RGB, the components in order).
    scale, bias: per-component texel map (UsdUVTexture scale / bias).
    uv_xform: its UV transform (2, 3).
  """

  texture: TextureId
  selected: int
  scale: np.ndarray[[4], np.dtype[np.float32]]
  bias: np.ndarray[[4], np.dtype[np.float32]]
  uv_xform: np.ndarray[[2, 3], np.dtype[np.float32]]

  def channel(self, k: int) -> Channel:
    """Recipe channel of component k (the selected channel broadcast, else channel k)."""
    return Channel(self.texture, k if self.selected < 0 else self.selected)

  def mapped(self, k: int) -> _Mapped:
    """Component k with its texel map."""
    return _Mapped(self.channel(k), float(self.scale[min(k, 3)]), float(self.bias[min(k, 3)]))


def _extra_maps(extras: MaterialExtras, *, ntexture: int) -> dict[int, dict[str, _Extra]]:
  """Material -> extra input -> its bound texture, for the extra inputs with a texture role."""
  out: dict[int, dict[str, _Extra]] = {}
  for i in range(len(extras.tex_input)):
    name = INPUTS[int(extras.tex_input[i])]
    if name not in MAPPED_INPUTS or not 0 <= int(extras.tex[i]) < ntexture:
      continue
    out.setdefault(int(extras.tex_material[i]), {})[name] = _Extra(
      texture=TextureId(int(extras.tex[i])),
      selected=int(extras.tex_channel[i]),
      scale=np.asarray(extras.tex_scale[i], np.float32),
      bias=np.asarray(extras.tex_bias[i], np.float32),
      uv_xform=np.asarray(extras.uv_xform[i], np.float32),
    )
  return out


def _fold_base_maps(affine: TexAffines[int], opaque: Rows[np.float64, 3], transmitted: Rows[np.float64, 3]) -> None:
  """Folds the base color's split (`derive.base_shares`) into the base-color texel maps of
  `affine` (in place): the device multiplies the base color S = opaque + transmitted by the
  texel, so a texel map tex -> (opaque tex + transmitted) / S makes the texture reach only the
  opaque share (OpenPBR's translucent base: at full transmission the texel is white and
  `transmission_color` alone tints). No device cost: the fold is in the existing texel map. A
  zero channel of S keeps its map (the product is 0 either way); opaque materials keep theirs
  (ratio 1, bias 0)."""
  total = opaque + transmitted
  folded = np.any(transmitted > 0.0, axis=1)
  safe = total > 0.0
  ratio = np.where(safe, opaque / np.where(safe, total, 1.0), 1.0)[folded]
  offset = np.where(safe, transmitted / np.where(safe, total, 1.0), 0.0)[folded]
  for role in (TexRole.RGB, TexRole.RGBA):
    scale, bias = affine[folded, role, 0, :3].astype(np.float64), affine[folded, role, 1, :3].astype(np.float64)
    affine[folded, role, 0, :3] = ratio * scale
    affine[folded, role, 1, :3] = ratio * bias + offset


def _material_tables[NRoles: IntVar](
  scene: Scene,
  report: LoadReport,
  *,
  device: wp.Device,
  storage: TextureStorage,
  nroles: Int[NRoles],
  mapped: dict[int, dict[str, _Extra]],
  fold_constant: bool = True,
) -> MaterialTables[NRoles]:
  """The core material tables and textures on `device` of the host materials (`MaterialTables`;
  `storage`: how the textures are stored)."""
  mats = scene.materials
  m = len(mats)
  ntex = len(scene.textures)
  optics = material_optics(scene)
  derived = derive(mats, scene.material_extras, report, volume=optics.volume)
  if fold_constant and m:
    # Ensure writable copies before in-place constant-texture folding into scalar material fields.
    derived = dataclasses.replace(
      derived,
      base=derived.base.copy(),
      specular_roughness=derived.specular_roughness.copy(),
      base_metalness=derived.base_metalness.copy(),
    )
  opaque_shares, transmitted_shares = base_shares(mats, scene.material_extras, optics.volume)
  folder = _ConstantFolder(scene, report) if (fold_constant and ntex > 0) else None
  pool = TexturePool(scene, report, storage, device=device)
  texid = np.full((m, nroles), -1, np.int32)
  affine = np.tile(TEX_IDENTITY, (m, nroles, 1, 1))
  cutoff = np.zeros(m, np.float32)
  # Graph leaves' base rows keep their textures (no constant folded into their values) and the
  # texel maps leaves read before the fold and the alpha test rewrite them.
  rows = leaf_rows(scene, white_tint(scene, optics.volume))
  leaf_slots, k = leaf_affine_slots(rows)
  leaf_affine = np.tile(TEX_IDENTITY, (k, 1, 1))
  for i in range(m):
    bound = _Bindings(mats=mats, ntex=ntex, i=i, extra=mapped.get(i, {}))
    opacity = bound.opacity()
    tint = derived.emission_tint[i] if derived.emission[i] > 0.0 else None
    texid[i], affine[i] = _register_textures(
      pool,
      bound,
      nroles=nroles,
      opacity=opacity,
      tint=tint,
      folder=None if rows.surface[i] else folder,
      derived=derived,
      opaque_share=opaque_shares[i],
      transmitted_share=transmitted_shares[i],
    )
    if rows.raw[i]:
      leaf_affine[leaf_slots[i, 0]] = affine[i, TexRole.RGB]
      leaf_affine[leaf_slots[i, 0] + 1] = affine[i, TexRole.RGBA]
    if rows.mask[i]:
      leaf_affine[leaf_slots[i, 1]] = affine[i, TexRole.OPACITY]
    cut = _cutoff(derived.alpha[i], opacity)
    if cut is None:  # every texel passes: an opaque surface
      affine[i, TexRole.OPACITY, :2] = [[0.0] * 4, [1.0] * 4]
    cutoff[i] = cut or 0.0
  # Pre-register textured area/spot light maps before `pool.finish()` so the pool runs once.
  if len(scene.lights):
    for h_tid in np.asarray(scene.lights.texture, np.int64).tolist():
      if 0 <= h_tid < ntex:
        tid = TextureId(int(h_tid))
        pool.get((Channel(tid, 0), Channel(tid, 1), Channel(tid, 2), ONE), color=True, hdr=True)
  image_slots = graph_image_slots(scene, pool)
  pool.finish()
  if folder is not None and folder.folded:
    report.count("gpu.textures_folded", folder.folded)
  _fold_base_maps(affine, opaque_shares, transmitted_shares)
  min_alpha = _min_alpha(pool, texid, affine)
  layer_flags = _layer_flags(derived, texid)
  surface_ext = _build_surface_ext(scene, texid, device=device)
  return MaterialTables(
    derived=derived,
    pool=pool,
    texid=texid,
    tex_affine=affine,
    uniform=(np.asarray(mats.ext_flags, np.int64) & int(MaterialFlags.UV_WORLD)) != 0,
    alpha_map=(texid[:, TexRole.OPACITY] >= 0) & (min_alpha < 1.0) & (cutoff <= 0.0),
    see_alpha=_see_alpha(derived, min_alpha),
    optics=optics,
    cutoff=cutoff,
    layer_flags=layer_flags,
    surface_ext=surface_ext,
    graph_image_slots=image_slots,
    leaf_slots=leaf_slots,
    leaf_affine=leaf_affine,
  )


def material_use(scene: Scene, instances: Sequence[str], instance_material: Iterable[int]) -> MaterialUse:
  """Which materials set inputs the core does not render, shown by the named `instances` through
  `instance_material` (`scene.model.unsupported.MaterialUse`): a material with a graph by the
  inputs its reachable leaves and volume make active (`graph_inputs.resolve_inputs`, each leaf's
  gates from its own bindings or its base row's float32 value > 0), the others by their fields."""
  use = MaterialUse.of(scene.materials, scene.material_extras, instances, instance_material)
  if scene.graph is None:
    return use
  gate_on = {g: material_values(scene.materials, scene.material_extras, g).astype(np.float32) > 0.0 for g in GATES}
  return resolve_inputs(use, scene.graph, gate_on)


def graph_image_slots(scene: Scene, pool: TexturePool) -> dict[int, int]:
  """The core texture of each IMAGE binding row of the scene's graphs (`Scene.graph`), by row: its
  texture's four stored channels (linear alpha, not the material recipes' constant 1), a color
  recipe unless the texture holds data (`ColorSpace.DATA`). Requested before `pool.finish`."""
  graph = scene.graph
  if graph is None:
    return {}
  slots: dict[int, int] = {}
  for b, (semantic, _, texture, _) in enumerate(graph.bindings.tolist()):
    if semantic != Binding.IMAGE:
      continue
    t = TextureId(texture)
    space = colorspace.from_code(int(scene.textures.colorspace[t]))
    slots[b] = pool.get(tuple(Channel(t, c) for c in range(4)), color=space != ColorSpace.DATA)
  return slots


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class GraphArrays:
  """A scene's graph tables on the device (`shade/materials/graph.py`, `material.GraphTables`).

  Attributes:
    code, args, params, roots, leaves, weights: `Scene.graph`'s tables as they are (params as
      vec4 rows).
    bindings: a device copy of its bindings, each IMAGE row naming its core texture
      (`graph_image_slots`); the host program is not changed.
    leaf_root: (max(L, 1),) each leaf's root row.
    registers: the largest per-material register count R (the scratch pages' depth).
    leaves_max: the largest leaf count of one material.
    has_bump: whether a material's graph can bump (`GraphProgram.has_bump`), any material being
      one an instance may be given.
    optics: (m, LEAF_OPTIC_COLUMNS) the material rows' underived optics (`leaf_optics`; no rows
      without graphs).
    leaf_affine_slot: (m,) each row's slots in `leaf_affine` (`optics.leaf_affine_slots`).
    leaf_affine: (1, K) the texel maps graph leaves read as the textures give them
      (`MaterialTables.leaf_affine`).
    colored: whether a row has color maps in `leaf_affine` (a C row).
    masked: whether a row has an opacity map in `leaf_affine` (an M row).
    program: the host program they were made from (unchanged).
  """

  code: wp.array[int, [int, int]]
  args: wp.array[int, [int]]
  params: wp.array[wp.vec4, [int]]
  roots: wp.array[int, [int, int]]
  leaves: wp.array[int, [int, int]]
  weights: wp.array[int, [int, int]]
  bindings: wp.array[int, [int, int]]
  leaf_root: wp.array[int, [int]]
  registers: int
  leaves_max: int
  has_bump: bool
  value_bump: bool
  optics: wp.array[float, [int, int]]
  leaf_affine_slot: wp.array[wp.vec2i, [int]]
  leaf_affine: wp.array[tex_affine, [int, int]]
  colored: bool
  masked: bool
  program: GraphProgram

  def binds(self, semantic: Binding) -> bool:
    """Whether a leaf of the program binds `semantic`."""
    return bool(np.any(self.program.bindings[:, BINDING_SEMANTIC] == int(semantic)))


def white_tint(scene: Scene, volume: Column[np.bool_]) -> Column[np.bool_]:
  """(m,) the rows whose transmitted tint is white, the medium inside coloring the light
  (`derive.materials._tint`): a `volume` material (`MaterialOptics.volume`), and a row of
  `transmission_depth` > 0 a graph leaf can enter as a solid (`optics.solid_leaves`)."""
  candidates, _ = solid_leaves(scene)
  depth = material_values(scene.materials, scene.material_extras, "transmission_depth") > 0.0
  return volume | (candidates & depth)


def leaf_optics(scene: Scene, volume: Column[np.bool_]) -> Rows[np.float32, LEAF_OPTIC_COLUMNS]:
  """(m, LEAF_OPTIC_COLUMNS) each material row's underived optics (`LeafOptic`), the inputs the
  upload derives its color, opacity and reflectance from (`derive.materials`): a graph leaf over
  the row resolves them again with the values it binds (`evaluate.resolve_optics`). The tint is
  white where the row's medium colors the light inside (`derive.materials._tint`): a `volume`
  material and a row of depth > 0 a graph leaf can enter as a solid (`white_tint`). The flags
  mark an OpenPBR coat (it couples the index while the coat weight a hit reads is > 0, a per-world
  or bound one too), the rows whose raw base color graph leaves read (`optics.leaf_rows`) and the
  rows with a specular roughness texture."""
  mats, extras = scene.materials, scene.material_extras
  m = len(mats)
  thin = np.asarray(mats.geometry_thin_walled) != 0
  volume = white_tint(scene, volume)
  flags = np.asarray(mats.ext_flags)
  bits = np.where(couplable_coat(mats), LEAF_COUPLED_COAT, 0)
  bits |= np.where((flags & int(MaterialFlags.TRANSMISSION_TINT)) != 0, LEAF_BASE_TINT, 0)
  bits |= np.where(leaf_rows(scene, volume).raw, LEAF_RAW_BASE, 0)
  bits |= np.where(np.asarray(mats.tex[:, Slot.SPECULAR_ROUGHNESS]) >= 0, LEAF_ROUGHNESS_MAP, 0)
  out = np.zeros((m, LEAF_OPTIC_COLUMNS), np.float32)
  out[:, LeafOptic.BASE_R : LeafOptic.BASE_B + 1] = np.asarray(mats.base_color, np.float64)
  out[:, LeafOptic.BASE_WEIGHT] = np.asarray(mats.base_weight, np.float64)
  out[:, LeafOptic.SUBSURFACE_R : LeafOptic.SUBSURFACE_B + 1] = material_values(mats, extras, "subsurface_color")
  out[:, LeafOptic.SUBSURFACE_WEIGHT] = np.where(thin, 0.0, material_values(mats, extras, "subsurface_weight"))
  out[:, LeafOptic.TINT_R : LeafOptic.TINT_B + 1] = np.where(
    volume[:, None], 1.0, np.asarray(mats.transmission_color, np.float64)
  )
  out[:, LeafOptic.TRANSMISSION] = np.asarray(mats.transmission_weight, np.float64)
  out[:, LeafOptic.OPACITY] = np.asarray(mats.geometry_opacity, np.float64)
  out[:, LeafOptic.ALPHA_MODE] = np.asarray(mats.ext_alpha_mode, np.float64)
  out[:, LeafOptic.ALPHA_CUTOFF] = np.asarray(mats.ext_alpha_cutoff, np.float64)
  out[:, LeafOptic.THIN] = thin
  out[:, LeafOptic.SPECULAR_WEIGHT] = np.asarray(mats.specular_weight, np.float64)
  out[:, LeafOptic.IOR] = np.asarray(mats.specular_ior, np.float64)
  out[:, LeafOptic.COAT_WEIGHT] = np.asarray(mats.coat_weight, np.float64)
  out[:, LeafOptic.COAT_IOR] = np.asarray(mats.coat_ior, np.float64)
  out[:, LeafOptic.FLAGS] = bits
  return out


def graph_arrays(
  program: GraphProgram,
  slots: Mapping[int, int],
  *,
  device: wp.Device,
  optics: Rows[np.float32, LEAF_OPTIC_COLUMNS] | None = None,
  leaf_slots: Rows[np.int32, 2] | None = None,
  leaf_affine: np.ndarray | None = None,
) -> GraphArrays:
  """`program`'s tables on `device`, its IMAGE rows naming the core textures `slots` gives, with the
  material rows' `optics` (`leaf_optics`; None: none) and the leaves' texel maps `leaf_affine` by
  row `leaf_slots` (`MaterialTables`; None: none)."""
  bindings = program.bindings.copy()
  slot_rows = np.zeros((0, 2), np.int32) if leaf_slots is None else np.asarray(leaf_slots, np.int32).reshape(-1, 2)
  for b, slot in slots.items():
    bindings[b, BINDING_TEXTURE] = slot
  leaf_root = np.zeros(max(len(program.leaves), 1), np.int32)
  for m, root in enumerate(program.roots.tolist()):
    leaf_root[root[ROOT_LEAF] : root[ROOT_LEAF] + root[ROOT_NLEAF]] = m

  def table(a: np.ndarray, width: int) -> wp.array:
    """A (rows, width) int table on the device."""
    return wp.array(np.ascontiguousarray(a, np.int32).reshape(-1, width), dtype=int, device=device)

  return GraphArrays(
    code=table(program.code, 8),
    args=wp.array(np.ascontiguousarray(program.args, np.int32), dtype=int, device=device),
    params=wp.array(np.ascontiguousarray(program.params, np.float32), dtype=wp.vec4, device=device),
    roots=table(program.roots, 8),
    leaves=table(program.leaves, LEAF_COLUMNS),
    weights=table(program.weights, 4),
    bindings=table(bindings, 4),
    leaf_root=wp.array(leaf_root, dtype=int, device=device),
    registers=program.max_registers,
    leaves_max=program.max_leaves,
    has_bump=any(program.has_bump(m) for m in range(program.nmaterial)),
    value_bump=bool(np.any(program.code[:, CODE_OP] == Op.BUMP_NORMAL)),
    optics=wp.array(np.zeros((0, LEAF_OPTIC_COLUMNS), np.float32) if optics is None else optics, dtype=float, device=device),
    leaf_affine_slot=wp.array(np.ascontiguousarray(slot_rows), dtype=wp.vec2i, device=device),
    leaf_affine=wp.array(
      np.zeros((1, 0, 2, 4), np.float32) if leaf_affine is None else np.ascontiguousarray(leaf_affine, np.float32)[None],
      dtype=tex_affine,
      device=device,
    ),
    colored=bool(np.any(slot_rows[:, 0] >= 0)),
    masked=bool(np.any(slot_rows[:, 1] >= 0)),
    program=program,
  )


def _surface_ext_meta_rows(scene: Scene, m: int) -> dict[int, Mapping[str, Json]]:
  """Extracts optional per-material `SurfaceExt` overrides from `scene.meta.get('surface_ext')`."""
  raw = scene.meta.get("surface_ext")
  if not raw:
    return {}
  out: dict[int, Mapping[str, Json]] = {}
  if isinstance(raw, list):
    for i, entry in enumerate(raw):
      if i < m and isinstance(entry, dict) and entry:
        out[i] = entry
  elif isinstance(raw, dict):
    names = scene.materials.names.tolist()
    by_name = {name: i for i, name in enumerate(names) if name}
    for key, entry in raw.items():
      if not isinstance(entry, dict) or not entry:
        continue
      if isinstance(key, str):
        if key.isdigit() and 0 <= int(key) < m:
          out[int(key)] = entry
        elif key in by_name:
          out[by_name[key]] = entry
  return out


def _as_vec3(val: Json, default: tuple[float, float, float]) -> wp.vec3:
  """Converts a 3-element numeric JSON list into `wp.vec3` (`default` if malformed)."""
  if isinstance(val, list) and len(val) == 3 and all(isinstance(v, (int, float)) for v in val):
    return wp.vec3(float(val[0]), float(val[1]), float(val[2]))  # pyrefly: ignore[bad-argument-type]
  return wp.vec3(*default)


def _as_float(val: Json, default: float = 0.0) -> float:
  """Converts a JSON number into float (`default` if not numeric)."""
  return float(val) if isinstance(val, (int, float)) and not isinstance(val, bool) else default


def _as_int(val: Json, default: int = 0) -> int:
  """Converts a JSON integer into int (`default` if not an int)."""
  return val if isinstance(val, int) and not isinstance(val, bool) else default


_UNWIRED_SURFACE_EXT_KEYS: Final = frozenset(
  {
    "role_uv_bits",
    "triplanar_mode",
    "triplanar_scale",
    "triplanar_sharpness",
    "hex_tiling",
    "dirt_amount",
    "dirt_color",
    "edge_wear",
    "edge_wear_color",
    "wetness",
  }
)


def _apply_surface_ext_override(ext: SurfaceExt, ov: Mapping[str, Json], flags: int) -> int:
  """Applies optional `scene.meta['surface_ext']` keys onto `ext`, returning updated `LayerFlag`."""
  for bad_key in _UNWIRED_SURFACE_EXT_KEYS:
    if bad_key in ov:
      raise ValueError(f"surface_ext override {bad_key!r} is unsupported and not wired into the renderer")
  if "specular_color" in ov:
    ext.specular_color = _as_vec3(ov["specular_color"], (1.0, 1.0, 1.0))
    flags |= int(LayerFlag.SPECULAR_COLOR)
  if "subsurface_weight" in ov:
    ext.subsurface_weight = _as_float(ov["subsurface_weight"])
    if ext.subsurface_weight > 0.0:
      flags |= int(LayerFlag.SUBSURFACE)
  if "subsurface_color" in ov:
    ext.subsurface_color = _as_vec3(ov["subsurface_color"], (0.8, 0.8, 0.8))
  if "subsurface_radius" in ov:
    ext.subsurface_radius = _as_vec3(ov["subsurface_radius"], (0.0, 0.0, 0.0))
  if ov.get("thin_walled"):
    flags |= int(LayerFlag.THIN_WALLED)
  if "medium_priority" in ov:
    ext.medium_priority = _as_int(ov["medium_priority"])
  return flags


def _build_surface_ext[NRoles: IntVar](
  scene: Scene,
  texid: Rows[np.int32, NRoles],
  *,
  device: wp.Device,
) -> wp.array[SurfaceExt, [int, int]] | None:
  """Builds a `(1, m)` device `SurfaceExt` table from uploaded `Material` properties when any
  material uses F82/tinted `specular_color` (scalar or textured), subsurface / thin-walled
  translucency, or nested dielectric `medium_priority`; returns `None` when all materials are
  default (zero memory and zero kernel/import overhead)."""
  mats, extras = scene.materials, scene.material_extras
  m = len(mats)
  if m == 0:
    return None
  spec_color = np.asarray(mats.specular_color, np.float32).reshape(m, 3)
  has_spec_scalar = np.any(np.abs(spec_color - 1.0) > 1.0e-6, axis=1)
  has_spec_tex = (
    np.asarray(texid[:, TexRole.SPECULAR_COLOR]) >= 0
    if texid.shape[1] > int(TexRole.SPECULAR_COLOR)
    else np.zeros(m, dtype=np.bool_)
  )
  has_spec = has_spec_scalar | has_spec_tex
  # Read authored subsurface_weight directly (thin-walled foliage zeroes `derived.subsurface_weight`
  # to exclude screen-space Burley SSS, but still needs `SurfaceExt` for back-lit translucency).
  sss_w = np.asarray(material_values(mats, extras, "subsurface_weight"), np.float32).reshape(m)
  has_sss = sss_w > 0.0
  thin_walled = np.asarray(mats.geometry_thin_walled, np.uint8).reshape(m) != 0
  meta_rows = _surface_ext_meta_rows(scene, m)
  if not (bool(has_spec.any()) or bool(has_sss.any()) or meta_rows):
    return None

  # Lazy import: avoids pulling Warp shading modules into `import raywarp` when unused.
  from raywarp.core.shade.materials.material import SurfaceExt, default_surface_ext  # noqa: PLC0415

  sss_color = np.asarray(material_values(mats, extras, "subsurface_color"), np.float32).reshape(m, 3)
  sss_radius = (
    np.asarray(material_values(mats, extras, "subsurface_radius"), np.float32).reshape(m, 1)
    * np.asarray(material_values(mats, extras, "subsurface_radius_scale"), np.float32).reshape(m, 3)
  )
  rows: list[SurfaceExt] = []
  for i in range(m):
    ext = default_surface_ext()
    flags = 0
    if bool(has_spec[i]):
      sc = spec_color[i]
      ext.specular_color = wp.vec3(float(sc[0]), float(sc[1]), float(sc[2]))
      flags |= int(LayerFlag.SPECULAR_COLOR)
    if bool(has_sss[i]):
      ext.subsurface_weight = float(sss_w[i])
      sc_s, sr = sss_color[i], sss_radius[i]
      ext.subsurface_color = wp.vec3(float(sc_s[0]), float(sc_s[1]), float(sc_s[2]))
      ext.subsurface_radius = wp.vec3(float(sr[0]), float(sr[1]), float(sr[2]))
      flags |= int(LayerFlag.SUBSURFACE)
    if bool(thin_walled[i]):
      flags |= int(LayerFlag.THIN_WALLED)
    ov = meta_rows.get(i)
    if ov is not None:
      flags = _apply_surface_ext_override(ext, ov, flags)
    ext.flags = flags
    rows.append(ext)
  return wp.array(rows, dtype=SurfaceExt, device=device).reshape((1, m))


def _min_alpha[NRoles: IntVar](
  pool: TexturePool, texid: Rows[np.int32, NRoles], affine: TexAffines[NRoles]
) -> Column[np.float32]:
  """(m,) each material's smallest opacity texel through its texel map (scale >= 0), 1 without an
  opacity map; `pool` finished."""
  opacity_mapped = texid[:, TexRole.OPACITY] >= 0
  min_alpha = np.ones(len(texid), np.float32)
  low = np.array([pool.red_range.get(int(t), (0.0, 1.0))[0] for t in texid[opacity_mapped, TexRole.OPACITY]], np.float32)
  rows = affine[opacity_mapped, TexRole.OPACITY]
  min_alpha[opacity_mapped] = np.clip(rows[:, 0, 0] * low + rows[:, 1, 0], 0.0, 1.0)
  return min_alpha


def _see_alpha(derived: DerivedMaterials, min_alpha: Column[np.float32]) -> Column[np.float32]:
  """(m,) the opacity factor of blended (blend-mode or transmissive) materials: the opacity map's
  minimum `min_alpha` (the see-through part of an atlas, e.g. a window's glass next to its frame),
  -1 for the others. Their shadow transmittance before the surface's Fresnel is base color x
  (1 - opacity x it) (`optics.see_through`); the derived base color is the tint of colored glass
  (OpenPBR `transmission_color`). A transmissive material also reflects part of the light at its
  surface: shadow rays pass 1 - E_F(ior) of it (`optics.compose`; the hemispherical average
  Fresnel, as camera rays pass 1 - E_spec(NoV), `layer.composite_transmissive`)."""
  translucent = np.array([a.translucent for a in derived.alpha], bool)
  return np.where(translucent, min_alpha, -1.0).astype(np.float32)


def _layer_flags[NRoles: IntVar](derived: DerivedMaterials, texid: Rows[np.int32, NRoles]) -> Column[np.int32]:
  """(m,) LayerFlag bits: the derived ones and the bound coat normal map (layered tables only)."""
  flags = derived.layers.flags
  if texid.shape[1] >= NLAYERED_TEXROLE:
    flags = flags | np.where(texid[:, TexRole.COAT_NORMAL] >= 0, int(LayerFlag.COAT_NORMAL_MAP), 0)
  return flags.astype(np.int32)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class InstanceMaterials:
  """The instances' material tables.

  Attributes:
    material: (n,) material id (-1: none).
    rgba: (n, 4) instance color, the tint of the material's color (`ColorRule.TINT`: the kernels
      multiply it by the live material table, so `material.base_color` overrides apply).
    alpha: (n,) effective alpha.
    shading: (n,) ShadingFlag bits (clearcoat bytes, transmissive, unlit, vertex color).
    transmissive: (n,) the material transmits light (ShadingFlag.TRANSMISSIVE).
    coat: (n,) clearcoat weight.
    optics: their shadow transmittance, optics rows and two-sided bits (`optics.compose`).
    inputs: what those are composed of (a per-world material choice recomposes them).
  """

  material: Column[np.int32]
  rgba: Rows[np.float32, 4]
  alpha: Column[np.float32]
  shading: Column[np.int32]
  transmissive: Column[np.bool_]
  coat: Column[np.float64]
  optics: InstanceOptics
  inputs: OpticsInputs


def instance_materials(scene: Scene, tables: PreparedMaterials) -> InstanceMaterials:
  """The instances' material tables (`InstanceMaterials`) from their materials and colors."""
  inst, derived = scene.instances, tables.derived
  m = len(scene.materials)
  matid = np.asarray(inst.material, np.int32)
  matid = np.where((matid >= 0) & (matid < m), matid, -1)
  has_mat = matid >= 0
  mid = np.maximum(matid, 0)
  color = np.asarray(inst.color, np.float32).reshape(-1, 4)
  # The color each instance shows (`ColorRule.TINT`, as the kernels compute it).
  shown = color.copy()
  shown[has_mat] = color[has_mat] * derived.base[matid[has_mat]]

  def per_material[T: np.generic](values: Column[T], default: float) -> Column[np.float64]:
    """The instances' material values (`default` without a material)."""
    return np.where(has_mat, np.asarray(values, np.float64)[mid] if m else 0.0, default)

  transmissive = has_mat & (per_material(derived.transmissive, 0.0) != 0.0)
  coat = per_material(derived.coat, 0.0)
  canonical_shading = derived.shading(np.asarray(scene.materials.ext_flags, np.int32))
  shading = np.where(has_mat, canonical_shading[mid] if m else 0, 0).astype(np.int32)
  doubled = (np.asarray(inst.flags, np.int64) & int(InstanceFlags.DOUBLE_SIDED)) != 0
  transmissive_mat = np.asarray(derived.transmissive, bool)
  inputs = optics_inputs(
    scene, tables.optics, see_alpha=tables.see_alpha, transmissive=transmissive_mat, base=derived.base, doubled=doubled
  )
  ior = np.asarray(scene.materials.specular_ior, np.float32)
  return InstanceMaterials(
    material=matid,
    rgba=color,
    alpha=shown[:, 3],
    shading=shading,
    transmissive=transmissive,
    coat=coat,
    optics=compose(inputs, matid, ior),
    inputs=inputs,
  )
