"""Writable meshes on the host: what an asset declares (`WritableAsset`), its current geometry
(`Geometry`) and the geometry of each of its copies as the device pools hold it (`bake`).

An asset (`SceneBuilder.add_dynamic_mesh`) has one mesh row (a sub-slot) per declared material,
and one copy of these rows per distinct rest stretch of its instances (`WritableCopy.shape`; the
asset's own rows: the identity), as `upload/meshes.bake_stretches` copies a static mesh. A copy
holds the positions with the rest baked in (`shape @ p`), the normals transformed by its inverse
transpose and, for a mirror, the triangles' winding and corners reversed; a singular rest
flattens the positions, and a normal it zeroes is the baked triangle's own. Each sub-slot holds
the asset's triangles of its material in the asset's order (`Geometry.order`), their corner
attributes in the same order: corner k of the sub-slot's triangle t is corner 3 t + k of its corner
segments (`dynamic_meshes`: the identity corner rows). An asset swept along strands carries their
attributes (`StrandAttributes`): a copy's vertices their tangents and curve normals transformed by
its rest and its radii by the rest's area scale across the curve (`bake_strands`), each sub-slot
its triangles' strand and segment rows in its triangle order.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np

from raywarp.scene.model.mesh_update import CORNER_ATTRIBUTES, MeshCapacity, MeshUpdate, StrandAttributes, dynamic_parts

if TYPE_CHECKING:
  from raywarp.scene.model.scene import Scene

# A rest stretch of |det| below this is singular: positions flattened, normals by its adjugate.
_SINGULAR_DET: Final = 1.0e-30
# The smallest length a transformed normal is divided by (shorter: the face normal).
_MIN_NORMAL_LENGTH: Final = 1.0e-30
# Corner order of a mirrored copy's triangles (winding reversed).
_MIRROR: Final = (0, 2, 1)
# The shortest transformed strand tangent or curve normal kept (shorter: a singular rest's).
_MIN_DIRECTION_LENGTH: Final = 1.0e-30


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class WritableCopy:
  """One copy of a writable asset's sub-slots.

  Attributes:
    shape: (3, 3) float64 the rest stretch baked into the copy (identity: the asset's own rows).
    rows: the mesh row of each sub-slot, in the order of the asset's materials (-1: a sub-slot no
      instance shows, not uploaded).
  """

  shape: np.ndarray
  rows: tuple[int, ...]

  @property
  def mirrored(self) -> bool:
    """Whether the copy mirrors the asset (its triangles' winding reversed)."""
    return bool(np.linalg.det(self.shape) < 0.0)


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class WritableAsset:
  """A writable mesh asset as declared (`SceneBuilder.add_dynamic_mesh`).

  Attributes:
    asset: its id; owner: the owner it was declared with (`Renderer.register_mesh`; else its id).
    materials: its material rows, one sub-slot each.
    attributes: the corner attributes it carries (`mesh_update.CORNER_ATTRIBUTES` names).
    capacity: its declared largest geometry (None: its slots grow with the updates).
    initial: its first frame, complete (triangles, material rows of several materials, every
      attribute, the strand attributes of an asset swept along strands), triangles in their
      declared order.
    copies: its copies, the first one its own rows.
  """

  asset: int
  owner: int
  materials: tuple[int, ...]
  attributes: frozenset[str]
  capacity: MeshCapacity | None
  initial: MeshUpdate
  copies: tuple[WritableCopy, ...]

  @property
  def strands(self) -> bool:
    """Whether the asset carries strand attributes (`MeshUpdate.strands`, its initial update's)."""
    return self.initial.strands is not None

  def slot_sizes(self) -> tuple[int, tuple[int, ...]]:
    """(vertices, triangles of each sub-slot) a copy's segments hold when sized for the asset
    alone: its declared capacity, else its initial geometry, at least 1 each."""
    if self.capacity is not None:
      return max(1, self.capacity.vertices), tuple(max(1, n) for n in self.capacity.triangles)
    geo = Geometry.of(self.initial, self.materials)
    return max(1, geo.nvert), tuple(max(1, n) for n in geo.counts)


@final
@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Geometry:
  """The current geometry of a writable asset, in its declared triangle order.

  Attributes:
    positions: (V, 3) float32 local positions.
    triangles: (T, 3) int32 triangles.
    part: (T,) int32 the sub-slot of each triangle (its material's index in the asset's materials).
    corners: corner attribute name -> (T, 3, k) float32 values (the asset's attributes).
    nparts: the number of sub-slots.
    strands: its strand attributes (None: an asset without them).
    grouping: `counts` and `order` once computed, shared by the geometries of one `part` array
      (an update that keeps the grouping keeps the array).
  """

  positions: np.ndarray
  triangles: np.ndarray
  part: np.ndarray
  corners: dict[str, np.ndarray]
  nparts: int
  strands: StrandAttributes | None = None
  grouping: dict[str, object] = dataclasses.field(default_factory=dict)

  @staticmethod
  def of(update: MeshUpdate, materials: Sequence[int]) -> Geometry:
    """The geometry of a complete update (triangles and every attribute given)."""
    if update.triangles is None:
      raise ValueError(f"asset {update.asset}: a first frame gives its triangles")
    part = dynamic_parts(update, materials, where="MeshUpdate")
    corners = {name: values for name, _ in CORNER_ATTRIBUTES if (values := getattr(update, name)) is not None}
    return Geometry(update.positions, update.triangles, part, corners, len(materials), update.strands)

  @property
  def nvert(self) -> int:
    """Vertex count."""
    return len(self.positions)

  @property
  def ntri(self) -> int:
    """Triangle count."""
    return len(self.triangles)

  @property
  def counts(self) -> tuple[int, ...]:
    """Triangles of each sub-slot."""
    if "counts" not in self.grouping:
      self.grouping["counts"] = tuple(int(n) for n in np.bincount(self.part, minlength=self.nparts))
    return self.grouping["counts"]  # type: ignore[return-value]

  def order(self) -> np.ndarray:
    """(T,) int64 the triangles sorted by sub-slot (stable: each sub-slot keeps their order)."""
    if "order" not in self.grouping:
      self.grouping["order"] = np.argsort(self.part, kind="stable")
    return self.grouping["order"]  # type: ignore[return-value]

  def as_update(self, asset: int, materials: Sequence[int]) -> MeshUpdate:
    """This geometry as asset `asset`'s complete update (`materials`: its material rows)."""
    material = np.asarray(materials, np.int32)[self.part] if len(materials) > 1 else None
    return MeshUpdate(asset, self.positions, triangles=self.triangles, material=material, strands=self.strands, **self.corners)

  def updated(self, update: MeshUpdate, materials: Sequence[int], attributes: frozenset[str]) -> tuple[Geometry, Change]:
    """This geometry rewritten by `update` (its asset's next frame), and what changed.

    Raises:
      ValueError: for triangles beyond the positions, new triangles without the asset's
        attributes (`attributes`) or material rows, an attribute the asset does not carry, corner
        values of another triangle count, or strand attributes an asset does not carry, missing
        for new triangles or a new vertex count, or of other counts.
    """
    where = f"update_meshes: asset {update.asset}"
    extra = update.attributes() - attributes
    if extra:
      raise ValueError(f"{where}: carries {sorted(attributes)}, the update gives {sorted(extra)}")
    triangles, part = self.triangles, self.part
    topology = update.triangles is not None
    if topology:
      triangles = update.triangles
      missing = attributes - update.attributes()
      if missing and len(triangles):
        raise ValueError(f"{where}: new triangles come with every attribute the asset carries, missing {sorted(missing)}")
      part = dynamic_parts(update, materials, where=where)
    elif update.material is not None:
      part = dynamic_parts(dataclasses.replace(update, triangles=triangles), materials, where=where)
    elif int(triangles.max(initial=-1)) >= len(update.positions):
      raise ValueError(f"{where}: {len(update.positions)} positions, the previous triangles index up to {int(triangles.max())}")
    ntri = len(triangles)
    if (n := update.ntriangle) is not None and n != ntri:
      raise ValueError(f"{where}: {ntri} triangles, the update's corner values or material rows give {n}")
    corners = dict(self.corners)
    for name in update.attributes():
      corners[name] = getattr(update, name)
    if topology and not len(triangles):
      corners = {name: np.zeros((0, 3, width), np.float32) for name, width in CORNER_ATTRIBUTES if name in attributes}
    strands = self._strands_of(update, triangles, where=where)
    regrouped = not np.array_equal(part, self.part)
    retriangled = regrouped or not np.array_equal(triangles, self.triangles)
    rewritten = frozenset(name for name in update.attributes() if not np.array_equal(corners[name], self.corners.get(name)))
    change = Change(
      points=not np.array_equal(update.positions, self.positions),
      triangles=retriangled,
      corners=rewritten | (attributes if regrouped else frozenset()),
      strands=strands is not self.strands and (regrouped or not _same_strands(strands, self.strands)),
    )
    if regrouped:
      return Geometry(update.positions, triangles, part, corners, self.nparts, strands), change
    return Geometry(update.positions, triangles, self.part, corners, self.nparts, strands, self.grouping), change

  def _strands_of(self, update: MeshUpdate, triangles: np.ndarray, *, where: str) -> StrandAttributes | None:
    """The strand attributes after `update` (`triangles`: its triangles): its own, the previous
    ones, or none for an empty frame.

    Raises:
      ValueError: as `updated`.
    """
    if self.strands is None:
      if update.strands is not None:
        raise ValueError(f"{where}: the asset carries no strand attributes (its initial update gives none)")
      return None
    nvert = len(update.positions)
    if update.strands is not None:
      strands = update.strands
    elif nvert == 0 and not len(triangles):
      strands = StrandAttributes(np.zeros((0, 2), np.int32), np.zeros((0, 4), np.float32), np.zeros((0, 3), np.float32))
    elif (update.triangles is not None and len(triangles)) or nvert != self.nvert:
      raise ValueError(f"{where}: new triangles or a new vertex count come with the asset's strand attributes")
    else:
      strands = self.strands
    if strands.ntri != len(triangles) or strands.nvert != nvert:
      raise ValueError(
        f"{where}: strand attributes of {strands.ntri} triangles and {strands.nvert} vertices, the geometry has "
        f"{len(triangles)} and {nvert}"
      )
    return strands


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Change:
  """What an update changed in an asset.

  Attributes:
    points: its positions.
    triangles: its triangles or their grouping by material (the sub-slots' triangles).
    corners: the corner attributes to rewrite.
    strands: its strand attributes (or their grouping by material) to rewrite.
  """

  points: bool
  triangles: bool
  corners: frozenset[str]
  strands: bool = False


def _same_strands(a: StrandAttributes | None, b: StrandAttributes | None) -> bool:
  """Whether two strand attributes hold the same rows."""
  if a is None or b is None:
    return a is b
  return all(np.array_equal(getattr(a, n), getattr(b, n)) for n in ("strand_segment", "tangent_radius", "axis"))


@final
@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class BakedPart:
  """One sub-slot of a copy as its segments hold it.

  Attributes:
    triangles: (T, 3) int32 its triangles (winding reversed for a mirror).
    corners: attribute -> (T, 3, k) float32 values in the triangles' corner order (normals
      transformed and unit).
  """

  triangles: np.ndarray
  corners: dict[str, np.ndarray]


def bake(geo: Geometry, shape: np.ndarray) -> tuple[np.ndarray, list[BakedPart]]:
  """((V, 3) float32 positions, one `BakedPart` per sub-slot) of `geo` in the copy of rest
  stretch `shape` (the module docstring)."""
  positions = bake_positions(geo, shape)
  return positions, bake_parts(geo, shape, positions)


def bake_positions(geo: Geometry, shape: np.ndarray) -> np.ndarray:
  """(V, 3) float32 positions of `geo` in the copy of rest stretch `shape`."""
  if np.array_equal(shape, np.eye(3)):
    return geo.positions
  return (geo.positions.astype(np.float64) @ shape.T).astype(np.float32)


def bake_parts(geo: Geometry, shape: np.ndarray, positions: np.ndarray) -> list[BakedPart]:
  """One `BakedPart` per sub-slot of `geo` in the copy of rest stretch `shape` (`positions`: its
  `bake_positions`)."""
  identity = bool(np.array_equal(shape, np.eye(3)))
  order = geo.order()
  ends = np.cumsum(geo.counts)
  mirrored = not identity and np.linalg.det(shape) < 0.0
  corner_order = list(_MIRROR) if mirrored else [0, 1, 2]
  parts: list[BakedPart] = []
  start = 0
  for end in ends.tolist():
    sel = order[start:end]
    start = end
    tris = np.ascontiguousarray(geo.triangles[sel][:, corner_order], np.int32)
    corners = {name: np.ascontiguousarray(values[sel][:, corner_order], np.float32) for name, values in geo.corners.items()}
    if "normals" in corners and not identity:
      corners["normals"] = _bake_normals(corners["normals"], shape, positions, tris)
    parts.append(BakedPart(tris, corners))
  return parts


def bake_strands(geo: Geometry, shape: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
  """The strand attributes of `geo` (which carries them) in the copy of rest stretch `shape`:
  ((V, 4) float32 tangents and radii, (V, 3) float32 curve normals, one (T_j, 2) int32 strand and
  segment table per sub-slot in its triangle order). The rest S turns a tangent t into S t and a
  normal a into S a made normal to it, both unit (a singular rest: the untransformed ones where it
  zeroes them), and scales a radius by sqrt(|S a x S (t x a)|), the cross-section's area scale."""
  strands = geo.strands
  if strands is None:
    raise ValueError("bake_strands: the geometry carries no strand attributes")
  order = geo.order()
  ends = np.cumsum(geo.counts)
  segments = [strands.strand_segment[order[end - n : end]] for end, n in zip(ends.tolist(), geo.counts, strict=True)]
  if np.array_equal(shape, np.eye(3)):
    return strands.tangent_radius, strands.axis, segments
  t = strands.tangent_radius[:, :3].astype(np.float64)
  a = strands.axis.astype(np.float64)
  st, sa, sb = t @ shape.T, a @ shape.T, np.cross(t, a) @ shape.T
  tangent = _unit(st, t)
  axis = _unit(sa - tangent * np.einsum("ij,ij->i", sa, tangent)[:, None], a)
  scale = np.sqrt(np.linalg.norm(np.cross(sa, sb), axis=1))
  out = np.concatenate([tangent, (strands.tangent_radius[:, 3] * scale)[:, None]], axis=1)
  return out.astype(np.float32), axis.astype(np.float32), segments


def _unit(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
  """Rows of `v` made unit, `fallback`'s where `v` has none."""
  length = np.linalg.norm(v, axis=1, keepdims=True)
  return np.where(length > _MIN_DIRECTION_LENGTH, v / np.maximum(length, _MIN_DIRECTION_LENGTH), fallback)


def _bake_normals(normals: np.ndarray, shape: np.ndarray, positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
  """(T, 3, 3) corner normals of a copy: `normals` by the inverse transpose of `shape` (its
  adjugate when singular), unit; one the transform zeroes: its triangle's normal."""
  det = float(np.linalg.det(shape))
  if abs(det) > _SINGULAR_DET:
    m = np.linalg.inv(shape)
  else:
    m = np.array(
      [[np.linalg.det(np.delete(np.delete(shape, i, 0), j, 1)) * (-1) ** (i + j) for i in range(3)] for j in range(3)]
    )
  n = normals.astype(np.float64) @ m
  length = np.linalg.norm(n, axis=2, keepdims=True)
  zero = length[..., 0] <= _MIN_NORMAL_LENGTH
  out = n / np.maximum(length, _MIN_NORMAL_LENGTH)
  if np.any(zero):
    p = positions.astype(np.float64)[tris]
    face = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), _MIN_NORMAL_LENGTH)
    out = np.where(zero[..., None], face[:, None, :], out)
  return out.astype(np.float32)


# The pool each corner attribute's values live in (`Layout.corner`; on the device `Meshes.normal`,
# `texcoord` for both UV sets, `color`).
CORNER_POOLS: Final = {"normals": "normal", "uv0": "uv", "uv1": "uv", "colors": "color"}


@final
@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Layout:
  """Where the writable segments sit in the mesh pools: after the static meshes' rows (`tail`), in
  the order of the assets, their copies and the copies' sub-slots (both UV sets of a sub-slot
  together, the first first).

  Attributes:
    vert: (ncopy,) the first vertex of each copy's vertex segment; `vcap` its rows.
    face: (nslot,) the first triangle of each sub-slot's face segment (in `Meshes.face` and the
      corner tables aligned with it); `fcap` its rows.
    corner: attribute -> (nslot,) the first value of each sub-slot's segment of it (3 `fcap`
      rows; -1: the asset does not carry it), in its pool (`CORNER_POOLS`).
    strand_vert: (ncopy,) the first row of each copy's segment of the strand vertex pools
      (`vcap` rows; -1: an asset without strand attributes); strand_face: (nslot,) each sub-slot's
      in the strand triangle pool (`fcap` rows).
    size: pool ("vert", "face", "normal", "uv", "color", and the strand pools "strand_vert",
      "strand_face", which hold the strand assets' segments only) -> its rows (static and writable).
  """

  vert: np.ndarray
  vcap: np.ndarray
  face: np.ndarray
  fcap: np.ndarray
  corner: dict[str, np.ndarray]
  strand_vert: np.ndarray
  strand_face: np.ndarray
  size: dict[str, int]


def layout(assets: Sequence[WritableAsset], vcap: Sequence[int], fcap: Sequence[int], tail: dict[str, int]) -> Layout:
  """The `Layout` of segments of `vcap` vertices per copy and `fcap` triangles per sub-slot (in
  the order of `Layout`), after `tail` static rows of each pool."""
  size = {**tail, "strand_vert": 0, "strand_face": 0}
  vert = np.zeros(len(vcap), np.int64)
  face = np.zeros(len(fcap), np.int64)
  corner = {name: np.full(len(fcap), -1, np.int64) for name, _ in CORNER_ATTRIBUTES}
  strand_vert = np.full(len(vcap), -1, np.int64)
  strand_face = np.full(len(fcap), -1, np.int64)
  q = k = 0
  for asset in assets:
    for _copy in asset.copies:
      vert[q] = size["vert"]
      size["vert"] += int(vcap[q])
      if asset.strands:
        strand_vert[q] = size["strand_vert"]
        size["strand_vert"] += int(vcap[q])
      q += 1
      for _part in asset.materials:
        face[k] = size["face"]
        size["face"] += int(fcap[k])
        for name, _ in CORNER_ATTRIBUTES:
          if name in asset.attributes:
            pool = CORNER_POOLS[name]
            corner[name][k] = size[pool]
            size[pool] += 3 * int(fcap[k])
        if asset.strands:
          strand_face[k] = size["strand_face"]
          size["strand_face"] += int(fcap[k])
        k += 1
  return Layout(
    vert=vert,
    vcap=np.asarray(vcap, np.int64),
    face=face,
    fcap=np.asarray(fcap, np.int64),
    corner=corner,
    strand_vert=strand_vert,
    strand_face=strand_face,
    size=size,
  )


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class WritableMeshes:
  """The writable meshes of an uploaded scene (`Meshes.writable`).

  Attributes:
    assets: the assets; their copies' rows are core mesh ids (-1: a sub-slot no instance shows).
    tail: device pool ("vert", "face", "normal", "uv", "color") -> its static rows, before the
      writable segments (laid out by `layout` with every asset's `slot_sizes`).
    second_set: the second UV set's corner rows follow the first set's in `Meshes.facetexcoord`
      (row NFace + the triangle's row).
  """

  assets: tuple[WritableAsset, ...]
  tail: dict[str, int]
  second_set: bool

  def slot_sizes(self) -> tuple[list[int], list[int]]:
    """(vertices per copy, triangles per sub-slot) of the segments sized for each asset alone."""
    vcap: list[int] = []
    fcap: list[int] = []
    for asset in self.assets:
      nvert, ntri = asset.slot_sizes()
      for _copy in asset.copies:
        vcap.append(nvert)
        fcap.extend(ntri)
    return vcap, fcap


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class WritableSource:
  """What a scene with writable meshes was uploaded from (`GpuScene.source`), uploaded again with
  an asset added (`Renderer.register_mesh`).

  Attributes:
    scene: the host scene; binding, options: the `upload` arguments.
  """

  scene: Scene
  binding: object | None
  options: object
