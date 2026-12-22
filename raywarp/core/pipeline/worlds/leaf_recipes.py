"""The declared per-world texel maps and alpha cutoffs of the material rows graph leaves read raw,
and the plain surfaces' tables derived from them (`LeafRecipes`).

A graph leaf reads the color maps of its C rows (RGB, RGBA) and the opacity map of its M rows
(OPACITY) as the texture gives them, before the upload folds the row's base color shares into
them or turns a constant pass into an opaque one (`upload.optics.leaf_rows`: the scene's
`GraphTables.leaf_affine` at `leaf_affine_slot`), and an M row's cutoff on its coverage
(`LeafOptic.ALPHA_CUTOFF`). A declared "material.tex_affine" holds those raw maps on those roles,
starting at the scene's, every other entry as before; a declared "material.alpha_cutoff" holds an
M row's cutoff on its coverage, starting at its own, every other row's on its opacity texel as
before. The frame reads the leaves' maps gathered from the declared table ("material.leaf_affine",
(nworld, K)), the declared cutoffs as "material.raw_alpha_cutoff", and for the plain surfaces
private tables derived on the device every frame from the frame's tables:

- "material.tex_affine" (with C rows: a declared table, a split base color, `RawBaseColors`, or a
  live surface tint; with M rows: a declared table): a C row's color maps folded with its world's
  opaque and transmitted shares O and T as the upload folds them (`upload.materials
  ._fold_base_maps`: per channel S = O + T > 0, (s, b) -> (s O / S, b O / S + T / S)), an M row's
  opacity map one where its cutoff is 0, every other entry as it is;
- "material.alpha_cutoff" and "material.mask_affine" (with M rows: a declared table, cutoff or
  texture table, or a split base color with `PerWorld.alpha`): where its world maps an M row's
  opacity, the cutoff c / p on the texel the alpha test maps with the row's opacity map ((scale,
  bias): `trace.accel.cutout.mip_alpha_rejected`), for its coverage p (`RawBaseColors`), that
  passes nowhere (`NEVER_PASSES`) where p is 0 or c > p, 0 (no test) where c is 0; elsewhere no
  test (`RawBaseColors` passes or drops the surface whole); every other row's cutoff as it is, its
  texel unmapped (1, 0).

Memory: (nworld, K) maps with a declared map table; (nworld, nmat, roles) maps, (nworld, nmat)
cutoffs and (nworld, nmat) vec2 maps where derived as above.
"""

from __future__ import annotations

from typing import Final, final

import warp as wp

from raywarp._base.types import LeafOptic, TexRole, tex_affine
from raywarp.core.kernels.abi.tables import batched, table_row
from raywarp.core.pipeline.platform.launches import CachedLaunch
from raywarp.core.pipeline.upload.materials import NEVER_PASSES
from raywarp.core.pipeline.worlds.raw_base import mask_cutoff, mask_mapped
from raywarp.core.shade.materials.evaluate import leaf_cover, leaf_shares

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_ROLE_RGB: Final = int(TexRole.RGB)
_ROLE_RGBA: Final = int(TexRole.RGBA)
_ROLE_OPACITY: Final = int(TexRole.OPACITY)


@wp.kernel
def _start_recipes(
  # Model:
  slots: wp.array1d[wp.vec2i],
  recipes: wp.array2d[tex_affine],
  # Data out:
  table: wp.array3d[tex_affine],
) -> None:
  """table[w, m] of a C or M row: its raw color maps or opacity map (`recipes`: the scene's
  `GraphTables.leaf_affine`, at `slots`); every other entry as it is."""
  w, m = wp.tid()
  if m >= slots.shape[0]:
    return
  s = slots[m]
  if s[0] >= 0:
    table[w, m, wp.static(_ROLE_RGB)] = recipes[0, s[0]]
    table[w, m, wp.static(_ROLE_RGBA)] = recipes[0, s[0] + 1]
  if s[1] >= 0:
    table[w, m, wp.static(_ROLE_OPACITY)] = recipes[0, s[1]]


@wp.kernel
def _start_cutoffs(
  # Model:
  optics: wp.array2d[wp.float32],
  slots: wp.array1d[wp.vec2i],
  # Data out:
  table: wp.array2d[wp.float32],
) -> None:
  """table[w, m] of an M row: its cutoff on its coverage (`LeafOptic.ALPHA_CUTOFF`); every other
  entry as it is."""
  w, m = wp.tid()
  if m < slots.shape[0] and slots[m][1] >= 0:
    table[w, m] = optics[m, wp.static(int(LeafOptic.ALPHA_CUTOFF))]


@wp.kernel
def _gather(
  # Model:
  slots: wp.array1d[wp.vec2i],
  # In:
  table: wp.array3d[tex_affine],
  # Out:
  recipes: wp.array2d[tex_affine],
) -> None:
  """recipes[w] at `slots`: world w's maps of the C and M rows (`table`: the declared one)."""
  w, m = wp.tid()
  if m >= slots.shape[0]:
    return
  s = slots[m]
  row = table_row(w, table.shape[0])
  if s[0] >= 0:
    recipes[w, s[0]] = table[row, m, wp.static(_ROLE_RGB)]
    recipes[w, s[0] + 1] = table[row, m, wp.static(_ROLE_RGBA)]
  if s[1] >= 0:
    recipes[w, s[1]] = table[row, m, wp.static(_ROLE_OPACITY)]


@wp.func
def _fold(
  # In:
  recipe: tex_affine,
  opaque: wp.vec3,
  through: wp.vec3,
) -> tex_affine:
  """`recipe` with its color channels folded with the shares O, T (`upload.materials
  ._fold_base_maps`: S = O + T > 0, (s, b) -> (s O / S, b O / S + T / S); S = 0 kept), its
  fourth as it is."""
  out = recipe
  for c in range(3):
    s = opaque[c] + through[c]
    if s > 0.0:
      out[0, c] = recipe[0, c] * opaque[c] / s
      out[1, c] = recipe[1, c] * opaque[c] / s + through[c] / s
  return out


@wp.func
def _opaque_map() -> tex_affine:
  """The opacity map of a surface every texel of which passes: 0 x texel + 1."""
  out = tex_affine()
  for c in range(4):
    out[1, c] = 1.0
  return out


@wp.kernel
def _plain(
  # Model:
  optics: wp.array2d[wp.float32],
  slots: wp.array1d[wp.vec2i],
  # In:
  maps: wp.array3d[tex_affine],
  recipes: wp.array2d[tex_affine],
  colors: wp.array2d[wp.vec4],
  tint: wp.array2d[wp.vec3],
  alpha: bool,
  textures: wp.array3d[int],
  ntexture: int,
  cutoffs: wp.array2d[wp.float32],
  raw_cutoffs: wp.array2d[wp.float32],
  # Out:
  out_maps: wp.array3d[tex_affine],
  out_cutoffs: wp.array2d[wp.float32],
  out_masks: wp.array2d[wp.vec2],
) -> None:
  """The plain surfaces' tables of world w, row m (the module docstring): `out_maps` ((1, 0, 0):
  none) from the frame's `maps` and the C and M rows' `recipes`, the raw base `colors` ((1, 0):
  the rows' own; a raw row's alpha its coverage with `alpha`) and live surface `tint` ((1, 0):
  the rows' own); `out_cutoffs` and `out_masks` ((1, 0): none) from the frame's `textures` (of
  `ntexture` scene textures), its `cutoffs` and the M rows' declared `raw_cutoffs` ((1, 0): their
  own)."""
  w, m = wp.tid()
  s = wp.vec2i(-1, -1)
  if m < slots.shape[0]:
    s = slots[m]
  rrow = table_row(w, recipes.shape[0])
  if m < out_maps.shape[1] and m < maps.shape[1]:
    row = table_row(w, maps.shape[0])
    for h in range(out_maps.shape[2]):
      out_maps[w, m, h] = maps[row, m, h]
    if s[0] >= 0:
      t = wp.clamp(optics[m, wp.static(int(LeafOptic.TRANSMISSION))], 0.0, 1.0)
      color = wp.vec3(
        optics[m, wp.static(int(LeafOptic.BASE_R))],
        optics[m, wp.static(int(LeafOptic.BASE_G))],
        optics[m, wp.static(int(LeafOptic.BASE_B))],
      )
      if m < colors.shape[1]:
        v = batched(colors, w, m)
        color = wp.vec3(v[0], v[1], v[2])
      surface_tint = wp.vec3(
        optics[m, wp.static(int(LeafOptic.TINT_R))],
        optics[m, wp.static(int(LeafOptic.TINT_G))],
        optics[m, wp.static(int(LeafOptic.TINT_B))],
      )
      if m < tint.shape[1]:
        surface_tint = batched(tint, w, m)
      opaque, through, _unit = leaf_shares(optics, m, color, surface_tint, t)
      out_maps[w, m, wp.static(_ROLE_RGB)] = _fold(recipes[rrow, s[0]], opaque, through)
      out_maps[w, m, wp.static(_ROLE_RGBA)] = _fold(recipes[rrow, s[0] + 1], opaque, through)
  if m >= out_cutoffs.shape[1]:
    return
  cut = batched(cutoffs, w, m)
  mask = wp.vec2(1.0, 0.0)
  if s[1] >= 0:
    cut = 0.0
    if mask_mapped(textures, ntexture, w, m):
      c = mask_cutoff(optics, raw_cutoffs, w, m)
      raw_alpha = alpha and m < colors.shape[1]
      a = float(1.0)
      if raw_alpha:
        a = batched(colors, w, m)[3]
      p = leaf_cover(optics, m, a, raw_alpha)
      recipe = recipes[rrow, s[1]]
      if c <= 0.0:
        # Every texel passes: an opaque surface (`upload.materials._cutoff`).
        if m < out_maps.shape[1]:
          out_maps[w, m, wp.static(_ROLE_OPACITY)] = _opaque_map()
      elif p <= 0.0 or c > p:
        cut = wp.static(NEVER_PASSES)
      else:
        cut = c / p
        mask = wp.vec2(recipe[0, 0], recipe[1, 0])
  out_cutoffs[w, m] = cut
  out_masks[w, m] = mask


@final
class LeafRecipes:
  """The declared raw maps and cutoffs and the plain surfaces' derived tables (the module
  docstring) of a renderer.

  Attributes:
    recipes: the (nworld, K) maps gathered from the declared table (None: none declared).
    maps: the plain surfaces' (nworld, nmat, roles) maps (None: not derived).
    cutoffs: the plain surfaces' (nworld, nmat) cutoffs (None: not derived).
    masks: the alpha test's (nworld, nmat) texel maps (None: not derived).
  """

  def __init__(  # noqa: PLR0913  # keyword-only: what is derived
    self,
    optics: wp.array2d[wp.float32],
    slots: wp.array1d[wp.vec2i],
    static: wp.array2d[tex_affine],
    *,
    nworld: int,
    nmat: int,
    roles: int,
    alpha: bool,
    gather: bool,
    fold: bool,
    test: bool,
  ) -> None:
    """The tables of `nworld` worlds of `nmat` rows (`optics`, `slots`, `static`: the scene's
    `GraphTables.optics`, `leaf_affine_slot` and `leaf_affine`; `roles`: the map tables' width;
    `alpha`: `PerWorld.alpha`): the gathered maps (`gather`), the plain maps (`fold`), the plain
    cutoffs and the test's maps (`test`)."""
    device = optics.device
    self._optics = optics
    self._slots = slots
    self._static = static
    self._alpha = alpha
    self.recipes = wp.empty((nworld, static.shape[1]), dtype=tex_affine, device=device) if gather else None
    self.maps = wp.empty((nworld, nmat, roles), dtype=tex_affine, device=device) if fold else None
    self.cutoffs = wp.empty((nworld, nmat), dtype=wp.float32, device=device) if test else None
    self.masks = wp.empty((nworld, nmat), dtype=wp.vec2, device=device) if test else None
    self._no_maps = wp.empty((1, 0, 0), dtype=tex_affine, device=device)
    self._no_cutoffs = wp.empty((1, 0), dtype=wp.float32, device=device)
    self._no_masks = wp.empty((1, 0), dtype=wp.vec2, device=device)
    self._nmat = nmat
    self._gather = CachedLaunch()
    self._plain = CachedLaunch()

  def start_maps(self, table: wp.array3d[tex_affine]) -> None:
    """Starts the C and M rows of the new declared map table `table` at their raw maps."""
    wp.launch(_start_recipes, dim=table.shape[:2], inputs=[self._slots, self._static], outputs=[table], device=table.device)

  def start_cutoffs(self, table: wp.array2d[wp.float32]) -> None:
    """Starts the M rows of the new declared cutoff table `table` at their cutoffs on their
    coverage."""
    wp.launch(_start_cutoffs, dim=table.shape, inputs=[self._optics, self._slots], outputs=[table], device=table.device)

  def derive(  # noqa: PLR0913  # the frame's tables
    self,
    *,
    maps: wp.array3d[tex_affine],
    colors: wp.array2d[wp.vec4],
    tint: wp.array2d[wp.vec3],
    textures: wp.array3d[int],
    ntexture: int,
    cutoffs: wp.array2d[wp.float32],
    raw_cutoffs: wp.array2d[wp.float32],
  ) -> None:
    """Writes the derived tables from the frame's `maps`, `textures` (of `ntexture` scene
    textures) and `cutoffs`, the raw base `colors` and surface `tint` ((1, 0): the rows' own)
    and the declared M cutoffs `raw_cutoffs` ((1, 0): none; device work only)."""
    recipes = self._static
    if self.recipes is not None:
      self._gather.launch(
        _gather, (self.recipes.shape[0], maps.shape[1]), inputs=[self._slots, maps], outputs=[self.recipes], device=maps.device
      )
      recipes = self.recipes
    if self.maps is None and self.cutoffs is None:
      return
    out_maps = self.maps if self.maps is not None else self._no_maps
    out_cutoffs = self.cutoffs if self.cutoffs is not None else self._no_cutoffs
    out_masks = self.masks if self.masks is not None else self._no_masks
    nworld = max(out_maps.shape[0], out_cutoffs.shape[0])
    self._plain.launch(
      _plain,
      (nworld, self._nmat),
      inputs=[
        self._optics,
        self._slots,
        maps,
        recipes,
        colors,
        tint,
        self._alpha,
        textures,
        ntexture,
        cutoffs,
        raw_cutoffs,
      ],
      outputs=[out_maps, out_cutoffs, out_masks],
      device=self._optics.device,
    )
