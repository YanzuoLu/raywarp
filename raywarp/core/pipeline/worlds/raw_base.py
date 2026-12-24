"""The base colors of the material rows graph leaves read raw, and the plain surfaces' base colors
derived from them (`RawBaseColors`).

A declared "material.base_color" holds each world's derived base color
(`derive.materials._base_rgb`, its alpha the derived opacity) except on the rows whose raw base
color a graph leaf reads (`upload.optics.leaf_rows`: `LeafOptic` flag `LEAF_RAW_BASE`). There
it holds the linear raw base color, starting at the row's own, and with `PerWorld.alpha` its alpha
is the geometric opacity before the transmission, starting at the row's opacity; without it the
alpha keeps the scene's derived value, which graph leaves do not read. The frame reads that table,
the one the user writes, as "material.raw_base_color" (`GraphTables.raw_base_color`), and a
private table derived from it on the device every frame as "material.base_color": the raw rows
derived as the upload derives them (`evaluate.leaf_shares`, `leaf_cover`, `see_through`), the
other rows copied. A scene without such rows, or a renderer not declaring the base color, reads the
table as it is.

The opacity of a plain surface of a graph leaf's MASK row (`upload.optics.leaf_rows`: its
`GraphTables.leaf_affine_slot` y) follows its world's cutoff on its coverage and whether its world
maps its opacity (`worlds.leaf_recipes`): where it does, 1 (the alpha test passes or cuts it,
`LeafRecipes`); where it does not, the whole surface passes (its coverage p reaches the cutoff c, or
c is 0) or vanishes (`derive.materials._alpha`). p is a raw row's alpha with `PerWorld.alpha`, else
the row's own opacity. While those cutoffs or maps vary per world (`masks`), the private table
exists without a declared base color too, copied from the frame's base colors.

Memory: the private (nworld, nmat) vec4 table, only with such rows and the declaration, or the
varying masks.
"""

from __future__ import annotations

from typing import final

import numpy as np
import warp as wp

from raywarp._base.types import LEAF_RAW_BASE, LeafOptic, TexRole
from raywarp.core.kernels.abi.tables import batched, texture_id
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.platform.launches import CachedLaunch
from raywarp.core.shade.materials.evaluate import leaf_cover, leaf_shares, see_through
from raywarp.scene.model.types import AlphaMode

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func
def _raw_row(
  # Model:
  optics: wp.array2d[wp.float32],
  # In:
  m: int,
) -> bool:
  """Whether material row `m` holds its raw base color (`LEAF_RAW_BASE`)."""
  return m < optics.shape[0] and (int(optics[m, wp.static(int(LeafOptic.FLAGS))]) & wp.static(LEAF_RAW_BASE)) != 0


@wp.func
def mask_row(
  # Model:
  slots: wp.array1d[wp.vec2i],
  # In:
  m: int,
) -> bool:
  """Whether material row `m` is a graph leaf's MASK row (`GraphTables.leaf_affine_slot` y)."""
  return m < slots.shape[0] and slots[m][1] >= 0


@wp.func
def mask_cutoff(
  # Model:
  optics: wp.array2d[wp.float32],
  # In:
  cutoffs: wp.array2d[wp.float32],
  w: int,
  m: int,
) -> float:
  """World `w`'s cutoff on the coverage of MASK row `m`: the declared one (`cutoffs`; (1, 0): none),
  else the row's own."""
  if m < cutoffs.shape[1]:
    return batched(cutoffs, w, m)
  return optics[m, wp.static(int(LeafOptic.ALPHA_CUTOFF))]


@wp.func
def mask_mapped(
  # In:
  textures: wp.array3d[int],
  ntexture: int,
  w: int,
  m: int,
) -> bool:
  """Whether world `w` maps the opacity of material row `m` (`textures`: the frame's
  "material.texture")."""
  return m < textures.shape[1] and texture_id(textures, ntexture, w, m, wp.static(int(TexRole.OPACITY))) >= 0


@wp.kernel
def _start_raw(
  # Model:
  optics: wp.array2d[wp.float32],
  # In:
  alpha: bool,
  # Data out:
  table: wp.array2d[wp.vec4],
) -> None:
  """table[w, m] of a raw row: its own raw base color, its alpha the row's opacity with `alpha`
  (else the derived one it holds)."""
  w, m = wp.tid()
  if not _raw_row(optics, m):
    return
  a = table[w, m][3]
  if alpha:
    a = optics[m, wp.static(int(LeafOptic.OPACITY))]
  table[w, m] = wp.vec4(
    optics[m, wp.static(int(LeafOptic.BASE_R))],
    optics[m, wp.static(int(LeafOptic.BASE_G))],
    optics[m, wp.static(int(LeafOptic.BASE_B))],
    a,
  )


@wp.kernel
def _derive(
  # Model:
  optics: wp.array2d[wp.float32],
  slots: wp.array1d[wp.vec2i],
  scene: wp.array2d[wp.vec4],
  # In:
  source: wp.array2d[wp.vec4],
  raw: bool,
  tint: wp.array2d[wp.vec3],
  alpha: bool,
  masks: bool,
  textures: wp.array3d[int],
  ntexture: int,
  cutoffs: wp.array2d[wp.float32],
  # Out:
  derived: wp.array2d[wp.vec4],
) -> None:
  """derived[w, m]: with `raw` (`source` holds raw rows) a raw row's derived base color
  (`evaluate.leaf_shares`: its opaque and transmitted shares, the surface `tint` where live, (1,
  0): the row's own) and opacity (with `alpha` its raw alpha's coverage, else the scene's derived
  opacity, `scene`); a MASK row's opacity by its world's cutoff and maps (the module docstring:
  a raw row's, and with `masks` any other's); any other value as it is."""
  w, m = wp.tid()
  v = batched(source, w, m)
  raw_row = raw and _raw_row(optics, m)
  if raw_row or (masks and mask_row(slots, m)):
    t = wp.clamp(optics[m, wp.static(int(LeafOptic.TRANSMISSION))], 0.0, 1.0)
    a = v[3]
    if raw_row:
      surface_tint = wp.vec3(
        optics[m, wp.static(int(LeafOptic.TINT_R))],
        optics[m, wp.static(int(LeafOptic.TINT_G))],
        optics[m, wp.static(int(LeafOptic.TINT_B))],
      )
      if m < tint.shape[1]:
        surface_tint = batched(tint, w, m)
      opaque, through, _unit = leaf_shares(optics, m, wp.vec3(v[0], v[1], v[2]), surface_tint, t)
      color = opaque + through
      v = wp.vec4(color[0], color[1], color[2], v[3])
      a = batched(scene, w, m)[3]
      if alpha:
        a = see_through(leaf_cover(optics, m, v[3], True), t)
    if mask_row(slots, m) and int(optics[m, wp.static(int(LeafOptic.ALPHA_MODE))]) == wp.static(int(AlphaMode.MASK)):
      p = leaf_cover(optics, m, v[3], raw_row and alpha)
      c = mask_cutoff(optics, cutoffs, w, m)
      if mask_mapped(textures, ntexture, w, m):
        a = 1.0
      elif c <= 0.0 or p >= c:
        a = see_through(1.0, t)
      else:
        a = 0.0
    v = wp.vec4(v[0], v[1], v[2], a)
  derived[w, m] = v


@final
class RawBaseColors:
  """The derived base colors of the module docstring.

  Attributes:
    user: the declared (nworld, nmat) table, the frame's "material.raw_base_color" (None: no
      declared base color, the frame's base colors derived as they are).
    derived: the private (nworld, nmat) table derived from it, the frame's "material.base_color".
  """

  def __init__(  # noqa: PLR0913  # keyword-only: the tables it reads
    self,
    optics: wp.array2d[wp.float32],
    slots: wp.array1d[wp.vec2i],
    scene: wp.array2d[wp.vec4],
    user: wp.array2d[wp.vec4] | None,
    *,
    nworld: int,
    alpha: bool,
    masks: bool,
  ) -> None:
    """The derived colors of `nworld` worlds of the declared table `user` (a new copy of the
    scene's derived colors `scene`, its raw rows started at their raw values; None: none) or the
    frame's colors (`optics`, `slots`: the scene's `GraphTables.optics` and `leaf_affine_slot`;
    `alpha`: `PerWorld.alpha`; `masks`: whether MASK rows' cutoffs or maps vary per world)."""
    self._optics = optics
    self._slots = slots
    self._scene = scene
    self._alpha = alpha
    self._masks = masks
    self.user = user
    self.derived = wp.empty((nworld, scene.shape[1]), dtype=wp.vec4, device=scene.device)
    self._launch = CachedLaunch()
    if user is not None:
      wp.launch(_start_raw, dim=user.shape, inputs=[optics, alpha], outputs=[user], device=user.device)

  @staticmethod
  def splits(optics: wp.array2d[wp.float32]) -> bool:
    """Whether a declared base color splits under the scene's graph optics `optics` (a row has
    `LEAF_RAW_BASE`; read once, at the declaration)."""
    if optics.shape[0] == 0:
      return False
    flags = host_copy(optics)[:, int(LeafOptic.FLAGS)].astype(np.int64)
    return bool(np.any(flags & LEAF_RAW_BASE))

  def bind(self, user: wp.array2d[wp.vec4]) -> None:
    """Reads the caller's table `user` from now on (its raw rows hold raw values)."""
    self.user = user

  def derive(
    self,
    source: wp.array2d[wp.vec4],
    tint: wp.array2d[wp.vec3],
    textures: wp.array3d[int],
    ntexture: int,
    cutoffs: wp.array2d[wp.float32],
  ) -> None:
    """Writes `derived` from `user`, else the frame's colors `source`, the live surface `tint`,
    the frame's `textures` (of `ntexture` scene textures) and the declared MASK `cutoffs` ((1, 0):
    none; device work only)."""
    table = self.user if self.user is not None else source
    self._launch.launch(
      _derive,
      self.derived.shape,
      inputs=[
        self._optics,
        self._slots,
        self._scene,
        table,
        self.user is not None,
        tint,
        self._alpha,
        self._masks,
        textures,
        ntexture,
        cutoffs,
      ],
      outputs=[self.derived],
      device=self.derived.device,
    )
