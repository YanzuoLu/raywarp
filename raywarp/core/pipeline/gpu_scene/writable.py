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
segments (`dynamic_meshes`: the identity corner rows).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np

from raywarp.scene.model.mesh_update import CORNER_ATTRIBUTES, MeshCapacity, MeshUpdate, dynamic_parts

if TYPE_CHECKING:
  from raywarp.scene.model.scene import Scene

# A rest stretch of |det| below this is singular: positions flattened, normals by its adjugate.
_SINGULAR_DET: Final = 1.0e-30
# The smallest length a transformed normal is divided by (shorter: the face normal).
_MIN_NORMAL_LENGTH: Final = 1.0e-30
# Corner order of a mirrored copy's triangles (winding reversed).
_MIRROR: Final = (0, 2, 1)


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
      attribute), triangles in their declared order.
    copies: its copies, the first one its own rows.
  """

  asset: int
  owner: int
  materials: tuple[int, ...]
  attributes: frozenset[str]
  capacity: MeshCapacity | None
  initial: MeshUpdate
  copies: tuple[WritableCopy, ...]

  def slot_sizes(self) -> tuple[int, tuple[int, ...]]:
    """(vertices, triangles of each sub-slot) a copy's segments hold when sized for the asset
    alone: its declared capacity, else its initial geometry, at least 1 each."""
    if self.capacity is not None:
      return max(1, self.capacity.vertices), tuple(max(1, n) for n in self.capacity.triangles)
    geo = Geometry.of(self.initial, self.materials, borrow=True)
    return max(1, geo.nvert), tuple(max(1, n) for n in geo.counts)


@final
@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Geometry:
  """The current geometry of a writable asset, in its declared triangle order.

  Attributes:
    positions: (V, 3) float32 local positions. Live geometries own read-only copies of their
      submitted arrays; transient layout geometries can borrow the arrays.
    triangles: (T, 3) int32 triangles.
    part: (T,) int32 the sub-slot of each triangle (its material's index in the asset's materials).
    corners: corner attribute name -> (T, 3, k) float32 values (the asset's attributes).
    nparts: the number of sub-slots.
    generated: the source texture coordinates, None if the asset did not declare them.
    grouping: `counts` and `order` once computed, shared by the geometries of one `part` array
      (an update that keeps the grouping keeps the array).
  """

  positions: np.ndarray
  triangles: np.ndarray
  part: np.ndarray
  corners: dict[str, np.ndarray]
  nparts: int
  generated: np.ndarray | None = None
  grouping: dict[str, object] = dataclasses.field(default_factory=dict)

  @staticmethod
  def of(update: MeshUpdate, materials: Sequence[int], *, borrow: bool = False) -> Geometry:
    """The geometry of a complete update. Read-only layout and upload work may borrow its values."""
    if update.triangles is None:
      raise ValueError(f"asset {update.asset}: a first frame gives its triangles")
    part = dynamic_parts(update, materials, where="MeshUpdate")
    part.setflags(write=False)
    corners = {name: values for name, _ in CORNER_ATTRIBUTES if (values := getattr(update, name)) is not None}
    geo = Geometry(update.positions, update.triangles, part, corners, len(materials), generated=update.generated)
    return geo if borrow else geo.snapshot()

  def snapshot(self, previous: Geometry | None = None) -> Geometry:
    """Owns the borrowed columns, sharing any that the candidate kept from `previous`.

    A candidate has already selected columns by value. Identity here only tells which buffers
    belong to the previous snapshot, never whether the caller changed a value.
    """
    def own(values: np.ndarray, prior: np.ndarray | None) -> np.ndarray:
      if values is prior:
        return values
      owned = values.copy(order="C")
      owned.setflags(write=False)
      return owned

    return dataclasses.replace(
      self,
      positions=own(self.positions, previous.positions if previous else None),
      triangles=own(self.triangles, previous.triangles if previous else None),
      corners={name: own(a, previous.corners[name] if previous else None) for name, a in self.corners.items()},
      generated=None if self.generated is None else own(self.generated, previous.generated if previous else None),
    )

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

  def as_update(self, asset: int, materials: Sequence[int], *, borrow: bool = False) -> MeshUpdate:
    """This geometry as a complete update. Only internal restore borrows the committed values."""
    def export(values: np.ndarray) -> np.ndarray:
      return values if borrow else values.copy()

    material = np.asarray(materials, np.int32)[self.part] if len(materials) > 1 else None
    return MeshUpdate(
      asset, export(self.positions), triangles=export(self.triangles), material=material,
      generated=None if self.generated is None else export(self.generated),
      **{name: export(a) for name, a in self.corners.items()},
    )

  def _topology(
    self, update: MeshUpdate, materials: Sequence[int], attributes: frozenset[str], given: frozenset[str], where: str,
  ) -> tuple[np.ndarray, np.ndarray]:
    """Validates the next triangles and their grouping in the original order."""
    triangles, part = self.triangles, self.part
    if update.triangles is not None:
      triangles = update.triangles
      missing = attributes - given
      if missing and len(triangles):
        raise ValueError(f"{where}: new triangles come with every attribute the asset carries, missing {sorted(missing)}")
      part = dynamic_parts(update, materials, where=where)
    elif update.material is not None:
      part = dynamic_parts(dataclasses.replace(update, triangles=triangles), materials, where=where)
    elif int(triangles.max(initial=-1)) >= len(update.positions):
      raise ValueError(f"{where}: {len(update.positions)} positions, the previous triangles index up to {int(triangles.max())}")
    if (n := update.ntriangle) is not None and n != len(triangles):
      raise ValueError(f"{where}: {len(triangles)} triangles, the update's corner values or material rows give {n}")
    return triangles, part

  def _generated_changed(self, update: MeshUpdate, where: str) -> bool:
    """Validates and checks for a new Generated source in positions order."""
    if self.generated is None:
      if update.generated is not None:
        raise ValueError(f"{where}: generated must be declared by the initial MeshUpdate")
    elif update.generated is not None:
      return not _same_values(update.generated, self.generated)
    elif update.triangles is not None or len(update.positions) != self.nvert:
      raise ValueError(f"{where}: new triangles or vertex count need the full generated layer in positions order")
    return False

  def updated(
    self, update: MeshUpdate, materials: Sequence[int], attributes: frozenset[str], *, where: str = "update_meshes",
    borrow: bool = False, reuse_snapshots: bool = False,
  ) -> tuple[Geometry, Change]:
    """The next frame and what changed. A batch can borrow new values until it passes validation.

    Only internal restore reuses the committed source of a complete update. Ordinary updates
    keep the previous arrays for omitted or equal values.

    Raises:
      ValueError: for triangles beyond the positions, new triangles without the asset's
        attributes (`attributes`) or material rows, an attribute the asset does not carry, or
        corner values of another triangle count or an invalid Generated update.
    """
    where = f"{where}: asset {update.asset}"
    given = update.attributes()
    extra = given - attributes
    if extra:
      raise ValueError(f"{where}: carries {sorted(attributes)}, the update gives {sorted(extra)}")
    source_changed = self._generated_changed(update, where)
    triangles, part = self._topology(update, materials, attributes, given, where)
    regrouped = (update.triangles is not None or update.material is not None) and not _same_values(part, self.part)
    retriangled = update.triangles is not None and not _same_values(triangles, self.triangles)
    moved = not _same_values(update.positions, self.positions)
    corners = dict(self.corners)
    rewritten = set()
    for name, old in self.corners.items():
      new = getattr(update, name)
      if new is None and update.triangles is not None and not len(triangles):
        new = old[:0]
      if new is not None:
        changed = not _same_values(new, old)
        if changed or reuse_snapshots:
          corners[name] = new
        if changed:
          rewritten.add(name)
    if regrouped:
      part.setflags(write=False)  # dynamic_parts returned a private table
    change = Change(moved, retriangled or regrouped, attributes if regrouped else frozenset(rewritten), source_changed)
    if not (reuse_snapshots or moved or retriangled or regrouped or rewritten or source_changed):
      return self, change
    geo = Geometry(
      update.positions if moved or reuse_snapshots else self.positions,
      triangles if retriangled or reuse_snapshots else self.triangles,
      part if regrouped else self.part, corners, self.nparts,
      generated=update.generated if source_changed or (reuse_snapshots and update.generated is not None) else self.generated,
      grouping={} if regrouped else self.grouping,
    )
    return (geo if borrow or reuse_snapshots else geo.snapshot(self)), change


def _same_values(one: np.ndarray, other: np.ndarray) -> bool:
  """Same shape and bit pattern for normalized float32 columns, exact values for integers."""
  if one.dtype.kind == "f":
    return bool(np.array_equal(one.view("<u4"), other.view("<u4")))
  return bool(np.array_equal(one, other))


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Change:
  """What an update changed in an asset.

  Attributes:
    points: its positions.
    triangles: its triangles or their grouping by material (the sub-slots' triangles).
    corners: the corner attributes to rewrite.
    generated: the supplied source texture coordinates changed.
  """

  points: bool
  triangles: bool
  corners: frozenset[str]
  generated: bool = False


# The corner attributes a sub-slot's corner tangents are baked from (with its points and triangles).
TANGENT_INPUTS: Final = frozenset({"normals", "uv0"})


def corner_plan(
  change: Change, *, whole: bool, transformed: bool, attributes: frozenset[str], has_tangents: bool
) -> tuple[frozenset[str], frozenset[str], bool]:
  """What an update rewrites of one sub-slot's corner values: (write, read, tangent).

  Args:
    change: what the update changed in the sub-slot's asset.
    whole: the sub-slot is written whole (its first write, its segments placed again, the pools
      laid out again).
    transformed: its copy's rest stretch is not the identity.
    attributes: the corner attributes of its asset.
    has_tangents: the corner tangents are kept (`DynamicMeshes.bind_tangents`).

  Returns:
    write: the attributes whose values it writes: every one when whole, else the changed ones,
      and a transformed copy's normals when the points or triangles changed (a normal its
      stretch zeroes is its triangle's, `bake_parts`).
    read: the attributes it bakes (`bake_parts`): `write`, and `TANGENT_INPUTS` for the tangents.
    tangent: whether it writes the tangents of an asset with `TANGENT_INPUTS`: when whole, when
      the points or triangles changed, or when it writes one of `TANGENT_INPUTS`.
  """
  write = attributes if whole else (change.corners & attributes)
  if transformed and "normals" in attributes and (change.points or change.triangles):
    write = write | {"normals"}
  tangent = (
    has_tangents
    and TANGENT_INPUTS <= attributes
    and (whole or change.points or change.triangles or bool(write & TANGENT_INPUTS))
  )
  return write, write | TANGENT_INPUTS if tangent else write, tangent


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
    return geo.positions.view()
  return (geo.positions.astype(np.float64) @ shape.T).astype(np.float32)


def bake_parts(
  geo: Geometry, shape: np.ndarray, positions: np.ndarray, *, read_by_part: Sequence[frozenset[str]] | None = None
) -> list[BakedPart]:
  """One `BakedPart` per sub-slot of `geo` in the copy of rest stretch `shape` (`positions`: its
  `bake_positions`): its triangles, and its values of the attributes `read_by_part` names for it
  (None: every attribute of `geo`)."""
  identity = bool(np.array_equal(shape, np.eye(3)))
  order = geo.order()
  ends = np.cumsum(geo.counts)
  mirrored = not identity and np.linalg.det(shape) < 0.0
  parts: list[BakedPart] = []
  start = 0
  for j, end in enumerate(ends.tolist()):
    sel = order[start:end]
    start = end
    read = geo.corners.keys() if read_by_part is None else read_by_part[j]
    tris = geo.triangles[sel]
    corners = {name: values[sel] for name, values in geo.corners.items() if name in read}
    if "object_normals" in read and "object_normals" not in geo.corners:
      corners["object_normals"] = geo.corners["normals"][sel]
    if mirrored:
      tris = tris[:, list(_MIRROR)]
      corners = {name: values[:, list(_MIRROR)] for name, values in corners.items()}
    tris = np.ascontiguousarray(tris, np.int32)
    corners = {name: np.ascontiguousarray(values, np.float32) for name, values in corners.items()}
    if "normals" in corners and not identity:
      corners["normals"] = _bake_normals(corners["normals"], shape, positions, tris)
    parts.append(BakedPart(tris, corners))
  return parts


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
SOURCE_CORNER_POOLS: Final = {
  "tangents": "tangent", "tangents1": "tangent",
  "object_normals": "object_normal", "undisplaced_normals": "undisplaced",
}
CORNER_POOLS: Final = {"normals": "normal", "uv0": "uv", "uv1": "uv", "colors": "color", **SOURCE_CORNER_POOLS}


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
    generated: (nasset,) the start of each writable source span, relative to the static prefix.
    size: pool ("vert", "face", "normal", "uv", "color") -> its rows (static and writable).
  """

  vert: np.ndarray
  vcap: np.ndarray
  face: np.ndarray
  fcap: np.ndarray
  corner: dict[str, np.ndarray]
  generated: np.ndarray
  size: dict[str, int]


def layout(
  assets: Sequence[WritableAsset], vcap: Sequence[int], fcap: Sequence[int], tail: dict[str, int],
  *, attributes: Sequence[frozenset[str]] | None = None, generated_assets: frozenset[int] = frozenset(),
) -> Layout:
  """The `Layout` after the static prefix. `attributes` can select the layers an asset actually
  stores on this device; the host uses the declarations verbatim.
  """
  size = dict(tail)
  for pool in SOURCE_CORNER_POOLS.values():
    size.setdefault(pool, 0)
  size["generated"] = 0
  generated = np.full(len(assets), -1, np.int64) if generated_assets else np.empty(0, np.int64)
  vert = np.zeros(len(vcap), np.int64)
  face = np.zeros(len(fcap), np.int64)
  corner = {name: np.full(len(fcap), -1, np.int64) for name, _ in CORNER_ATTRIBUTES}
  q = k = 0
  fields = [asset.attributes for asset in assets] if attributes is None else attributes
  for i, (asset, layers) in enumerate(zip(assets, fields, strict=True)):
    if i in generated_assets:
      generated[i] = size["generated"]
      size["generated"] += int(vcap[q])
    for _copy in asset.copies:
      vert[q] = size["vert"]
      size["vert"] += int(vcap[q])
      q += 1
      for _part in asset.materials:
        face[k] = size["face"]
        size["face"] += int(fcap[k])
        for name, _ in CORNER_ATTRIBUTES:
          if name in layers:
            pool = CORNER_POOLS[name]
            corner[name][k] = size[pool]
            size[pool] += 3 * int(fcap[k])
        k += 1
  return Layout(
    vert=vert, vcap=np.asarray(vcap, np.int64), face=face, fcap=np.asarray(fcap, np.int64),
    corner=corner, generated=generated, size=size,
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
  tangent_sets: frozenset[int] = frozenset()
  original_sets: frozenset[int] = frozenset()

  def device_attributes(self, asset: WritableAsset) -> frozenset[str]:
    """Layers that can be consumed on the device, including the original-normal fallback."""
    fields = set(asset.attributes) - SOURCE_CORNER_POOLS.keys()
    have = {k for k, name in enumerate(("tangents", "tangents1")) if name in asset.attributes}
    tangents = have & self.tangent_sets
    fields.update("tangents1" if k else "tangents" for k in tangents)
    if tangents and asset.attributes & {"object_normals", "normals"}:
      fields.add("object_normals")
    if tangents & self.original_sets and "undisplaced_normals" in asset.attributes:
      fields.add("undisplaced_normals")
    return frozenset(fields)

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
