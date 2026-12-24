"""Writable meshes: one frame of an asset's geometry (`MeshUpdate`) and the sizes declared for it
(`MeshCapacity` per asset, `MeshPeak` over every asset).

A writable (dynamic) mesh is declared once (`SceneBuilder.add_dynamic_mesh`, or
`Renderer.register_mesh` for an asset the scene did not declare) and rewritten frame by frame
(`Renderer.update_meshes`): positions, and optionally new triangles, their materials and corner
attributes. Its triangles are split by material into one mesh per declared material (a sub-slot),
each with its own BLAS; the sub-slots of an asset share its vertex range.

Layout of an update (C-contiguous, little-endian):

* positions: (V, 3) float32, in the object's local frame [m];
* triangles: (T, 3) int32 vertex indices, local (from 0), counter-clockwise front faces;
* material: (T,) int32 material row of each triangle, one of the asset's declared materials;
* normals: (T, 3, 3) float32, one per triangle corner, in the triangles' order;
* uv0, uv1: (T, 3, 2) float32 corner UVs of the first and second UV set;
* colors: (T, 3, 4) float32 linear RGBA corner colors ((T, 3, 3) RGB: alpha 1);
* tangents, tangents1: (T, 3, 4) object-space tangents and bitangent signs for UV sets 0 and 1;
* object_normals, undisplaced_normals: (T, 3, 3) original object-space and pre-displacement normals;
* generated: (V, 3) float32 mesh texture coordinates of the source points in positions order,
  dimensionless and not restricted to [0, 1].

Leaving `triangles` out keeps the previous triangles (and, without `material`, their grouping);
leaving a corner attribute out keeps its previous values. New triangles come with every
attribute the asset declared (its initial update's), and their materials unless the asset has a
single material. An empty frame is V = T = 0 with explicit empty triangles. Declare Generated
with the initial update, including an explicit (0, 3) layer for an empty mesh. An update can omit
the layer only when its values and vertex order stay the same and it keeps the previous triangles.
"""

from __future__ import annotations

import base64
import dataclasses
import zlib
from collections.abc import Sequence
from typing import Final, final

import numpy as np
import numpy.typing as npt

# The corner attributes of an update, in their declaration order: (name, values per corner).
CORNER_ATTRIBUTES: Final = (
  ("normals", 3), ("uv0", 2), ("uv1", 2), ("colors", 4),
  ("tangents", 4), ("tangents1", 4), ("object_normals", 3), ("undisplaced_normals", 3),
)
# Host count-column stems of the layers in a dynamic asset's attributes declaration.
DYNAMIC_CORNER_COLUMNS: Final = {
  "normals": "normal", "uv0": "uv", "uv1": "uv1", "colors": "color",
  "tangents": "tangent", "tangents1": "tangent1",
  "object_normals": "object_normal", "undisplaced_normals": "undisplaced_normal",
}
# Corner colors given as RGB get alpha 1.
_RGB: Final = 3
_INT32_MAX: Final = np.iinfo(np.int32).max


def _floats(name: str, values: npt.ArrayLike, shape: tuple[int | None, ...]) -> np.ndarray:
  """`values` as a C-contiguous little-endian float32 array of `shape` (None: any length), finite.

  Raises:
    ValueError: for another shape or a NaN / inf value.
  """
  a = np.ascontiguousarray(values, dtype="<f4")
  if a.ndim != len(shape) or any(n is not None and n != m for n, m in zip(shape, a.shape, strict=True)):
    raise ValueError(f"MeshUpdate.{name}: expected shape {shape}, got {a.shape}")
  if a.size and not (np.isfinite(a.min()) and np.isfinite(a.max())):
    raise ValueError(f"MeshUpdate.{name}: NaN / inf values")
  return a


def generated_values(values: npt.ArrayLike, vertices: int) -> np.ndarray:
  """Checks and packs a finite Generated row for every vertex, in the given point order."""
  return _floats("generated", values, (vertices, 3))


def _ints(name: str, values: npt.ArrayLike, shape: tuple[int | None, ...]) -> np.ndarray:
  """`values` as a C-contiguous little-endian int32 array of `shape` (None: any length).

  Raises:
    ValueError: for another shape, non-integer values or values beyond int32.
  """
  a = np.asarray(values)
  if a.size and a.dtype.kind not in "iu":
    raise ValueError(f"MeshUpdate.{name}: integers expected, got {a.dtype}")
  if a.size and (int(a.min()) < -_INT32_MAX - 1 or int(a.max()) > _INT32_MAX):
    raise ValueError(f"MeshUpdate.{name}: values beyond int32")
  a = np.ascontiguousarray(a, dtype="<i4")
  if a.ndim != len(shape) or any(n is not None and n != m for n, m in zip(shape, a.shape, strict=True)):
    raise ValueError(f"MeshUpdate.{name}: expected shape {shape}, got {a.shape}")
  return a


def check_tangent_signs(name: str, values: np.ndarray) -> None:
  """An original tangent has hand +1 or -1, or is all zero when absent."""
  rows = values.reshape(-1, 4)
  bad = (np.abs(rows[:, 3]) != 1.0) & np.any(rows != 0.0, axis=1)
  if bad.any():
    i = int(np.flatnonzero(bad)[0])
    raise ValueError(f"{name}: bitangent signs must be +1 or -1 (an all-zero row: none), row {i} is {rows[i]}")


@final
@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class MeshUpdate:
  """One frame of a writable mesh asset (see the module docstring for the layout).

  Attributes:
    asset: the asset's id (`SceneBuilder.add_dynamic_mesh`).
    positions: (V, 3) float32 local positions.
    triangles: (T, 3) int32 triangles, or None: the previous ones.
    material: (T,) int32 material rows, or None: the previous grouping (a single-material asset:
      its material).
    normals, uv0, uv1, colors, tangents, tangents1, object_normals, undisplaced_normals:
      (T, 3, k) float32 corner attributes, or None: keep the previous values.
    generated: (V, 3) float32 Generated of the undeformed source points, or None.

  Raises:
    ValueError: for an array of another shape or dtype, a NaN / inf, a negative asset id, a
      triangle index outside [0, V) or a negative material row.
  """

  asset: int
  positions: np.ndarray
  _: dataclasses.KW_ONLY
  triangles: np.ndarray | None = None
  material: np.ndarray | None = None
  normals: np.ndarray | None = None
  uv0: np.ndarray | None = None
  uv1: np.ndarray | None = None
  colors: np.ndarray | None = None
  tangents: np.ndarray | None = None
  tangents1: np.ndarray | None = None
  object_normals: np.ndarray | None = None
  undisplaced_normals: np.ndarray | None = None
  generated: np.ndarray | None = None

  def __post_init__(self) -> None:
    """Converts and checks every array (the layout of the module docstring)."""
    if isinstance(self.asset, bool) or not isinstance(self.asset, int | np.integer) or int(self.asset) < 0:
      raise ValueError(f"MeshUpdate.asset: a nonnegative integer, got {self.asset!r}")
    set_ = object.__setattr__
    set_(self, "asset", int(self.asset))
    positions = _floats("positions", self.positions, (None, 3))
    set_(self, "positions", positions)
    if self.generated is not None:
      set_(self, "generated", generated_values(self.generated, len(positions)))
    ntri: int | None = None
    if self.triangles is not None:
      tris = _ints("triangles", self.triangles, (None, 3))
      if tris.size and (int(tris.min()) < 0 or int(tris.max()) >= len(positions)):
        raise ValueError(f"MeshUpdate.triangles: indices must be in [0, {len(positions)}), got {tris.min()}..{tris.max()}")
      set_(self, "triangles", tris)
      ntri = len(tris)
    if self.material is not None:
      mat = _ints("material", self.material, (ntri,))
      if mat.size and int(mat.min()) < 0:
        raise ValueError("MeshUpdate.material: material rows are nonnegative")
      set_(self, "material", mat)
      ntri = len(mat)
    for name, width in CORNER_ATTRIBUTES:
      values = getattr(self, name)
      if values is None:
        continue
      if name == "colors" and np.shape(values)[-1:] == (_RGB,):
        rgb = _floats(name, values, (ntri, 3, _RGB))
        values = np.concatenate([rgb, np.ones((*rgb.shape[:2], 1), "<f4")], axis=2)
      a = _floats(name, values, (ntri, 3, width))
      if name in ("tangents", "tangents1"):
        check_tangent_signs(f"MeshUpdate.{name}", a)
      set_(self, name, a)
      ntri = len(a)

  @property
  def ntriangle(self) -> int | None:
    """The triangle count the update gives (its triangles', material's or corner attributes'),
    None when it gives none of them."""
    for name in ("triangles", "material", *(n for n, _ in CORNER_ATTRIBUTES)):
      values = getattr(self, name)
      if values is not None:
        return len(values)
    return None

  def attributes(self) -> frozenset[str]:
    """The corner attributes the update gives."""
    return frozenset(name for name, _ in CORNER_ATTRIBUTES if getattr(self, name) is not None)


@final
@dataclasses.dataclass(frozen=True, slots=True)
class MeshCapacity:
  """The largest geometry an asset reaches over every frame and sub-sample: its writable slots
  are sized for it once (no growth; an update beyond it fails before writing).

  Attributes:
    vertices: the largest vertex count.
    triangles: the largest triangle count of each declared material, in the order of the
      asset's `materials`.

  Raises:
    ValueError: for a negative count.
  """

  vertices: int
  triangles: tuple[int, ...]

  def __post_init__(self) -> None:
    """Checks the counts."""
    counts = (self.vertices, *self.triangles)
    if any(isinstance(n, bool) or not isinstance(n, int | np.integer) or int(n) < 0 for n in counts):
      raise ValueError(f"MeshCapacity: nonnegative integer counts, got {self}")
    object.__setattr__(self, "vertices", int(self.vertices))
    object.__setattr__(self, "triangles", tuple(int(n) for n in self.triangles))


@final
@dataclasses.dataclass(frozen=True, slots=True)
class MeshPeak:
  """The most writable geometry alive at once over every frame and sub-sample, per pool (element
  counts, not bytes): each column the maximum over every instant of that instant's sum over the
  writable slots, the columns' maxima taken independently (they may come from different
  instants). Vertices count each writable vertex range once (one per distinct stretch copy),
  triangles each sub-slot's, corners 3 T of the triangles of the assets carrying that attribute.
  A tangent frame using undeclared `object_normals` reads a copy of `normals` before the copy's
  rest stretch. That layer counts toward `object_normal_corners` too. Generated counts each
  independent writable source's vertex range once, shared across its sub-slots and stretch copies.

  Read when the declared or initial segments exceed the dynamic mesh budget: the slots then share
  pools of these sizes, laid out again every frame. Unused source-corner layers need no device pool.

  Raises:
    ValueError: for a negative count.
  """

  vertices: int
  triangles: int
  normal_corners: int
  uv0_corners: int
  uv1_corners: int
  color_corners: int
  tangent0_corners: int = 0
  tangent1_corners: int = 0
  object_normal_corners: int = 0
  undisplaced_normal_corners: int = 0
  generated_vertices: int = 0

  def __post_init__(self) -> None:
    """Checks the counts."""
    for f in dataclasses.fields(self):
      n = getattr(self, f.name)
      if isinstance(n, bool) or not isinstance(n, int | np.integer) or int(n) < 0:
        raise ValueError(f"MeshPeak.{f.name}: a nonnegative integer count, got {n!r}")
      object.__setattr__(self, f.name, int(n))


def dynamic_parts(update: MeshUpdate, materials: Sequence[int], *, where: str) -> np.ndarray:
  """(T,) int32 the sub-slot (index in `materials`) of each triangle of `update`, which gives its
  triangles: its material rows' positions in `materials`, all 0 for a single material without
  rows.

  Raises:
    ValueError: for an update without material rows for several materials, or a row outside
      `materials`.
  """
  ntri = 0 if update.triangles is None else len(update.triangles)
  if update.material is None:
    if len(materials) != 1:
      raise ValueError(
        f"{where}: asset {update.asset} has materials {list(materials)}: new triangles come with their material rows"
      )
    return np.zeros(ntri, np.int32)
  lookup = {int(m): k for k, m in enumerate(materials)}
  rows, inverse = np.unique(update.material, return_inverse=True)
  missing = [int(r) for r in rows if int(r) not in lookup]
  if missing:
    raise ValueError(f"{where}: asset {update.asset}: material rows {missing} are not among its declared {list(materials)}")
  return np.asarray([lookup[int(r)] for r in rows], np.int32)[inverse.reshape(-1)] if len(rows) else np.zeros(0, np.int32)


def declared_attributes(asset: int, names: Sequence[str]) -> frozenset[str]:
  """The layers this version can restore from a dynamic mesh declaration."""
  fields = frozenset(names)
  missing = fields - {name for name, _ in CORNER_ATTRIBUTES}
  if missing:
    raise ValueError(f"dynamic mesh asset {asset}: unsupported corner layers {sorted(missing)}")
  return fields


def encode_parts(part: np.ndarray) -> str:
  """A sub-slot column ((T,) int32, `dynamic_parts`) as text for scene metadata (zlib, base64)."""
  return base64.b64encode(zlib.compress(np.ascontiguousarray(part, "<i4").tobytes())).decode("ascii")


def decode_parts(text: str) -> np.ndarray:
  """The (T,) int32 sub-slot column `encode_parts` wrote."""
  return np.frombuffer(zlib.decompress(base64.b64decode(text)), "<i4").astype(np.int32)


def materials_of(materials: Sequence[int]) -> tuple[int, ...]:
  """The declared material rows (distinct, nonnegative).

  Raises:
    ValueError: for an empty list, a repeated or negative row.
  """
  rows = tuple(int(m) for m in materials)
  if not rows or len(set(rows)) != len(rows) or min(rows) < 0:
    raise ValueError(f"materials: distinct nonnegative material rows, at least one, got {list(materials)}")
  return rows
