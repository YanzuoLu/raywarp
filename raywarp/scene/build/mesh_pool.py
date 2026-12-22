"""The mesh pools of a `SceneBuilder`: meshes deduplicated by content, chunks joined at build."""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Final, TypedDict, final

import numpy as np
import numpy.typing as npt

from raywarp.scene.model.mesh_update import MeshUpdate, check_tangent_signs, generated_values
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.tables import ORIGINAL_NORMALS, Meshes
from raywarp.scene.model.types import NO_MESH, Array, Column, MeshId, Rows

# Rows an int32 pool address reaches (`Meshes` *_adr columns, the kernels' int indices).
_INT32_MAX: Final = 2**31 - 1
# Vertex colors given as RGB get alpha 1.
_RGB: Final = 3


class MeshAttributes(TypedDict, total=False):
  """Optional attributes of a mesh: corner pools and per-vertex Generated coordinates.

  A pool given without its index must be per vertex (one value per point, indexed like `tris`).

  Attributes:
    normals: (N, 3) normal pool.
    normal_idx: (T, 3) corner indices into `normals`.
    uvs: (U, 2) UV pool.
    uv_idx: (T, 3) corner indices into `uvs`.
    uvs1: (U1, 2) second UV set (TextureRef.uv_set 1).
    uv1_idx: (T, 3) corner indices into `uvs1`.
    colors: (C, 3 | 4) linear vertex colors (alpha 1 if absent).
    color_idx: (T, 3) corner indices into `colors`.
    tangents: (K, 4) tangent pool of UV set 0: the tangent (x, y, z, in the mesh's own coordinates)
      and the bitangent sign (w, +1 or -1) of each corner, as Blender's `calc_tangents` gives them
      (MikkTSpace); an all-zero row is a corner without a tangent.
    tangent_idx: (T, 3) corner indices into `tangents`.
    tangents1: (K1, 4) tangent pool of UV set 1, as `tangents`.
    tangent1_idx: (T, 3) corner indices into `tangents1`.
    object_normals: (T, 3, 3) original object-space normals, in face and corner order.
    undisplaced_normals: (T, 3, 3) original object-space normals before displacement, in the
      same order. Both original layers are independent of the ordinary shading normals.
    generated: (V, 3) dimensionless source texture coordinates, one per point in the mesh's order.
  """

  normals: npt.ArrayLike | None
  normal_idx: npt.ArrayLike | None
  uvs: npt.ArrayLike | None
  uv_idx: npt.ArrayLike | None
  uvs1: npt.ArrayLike | None
  uv1_idx: npt.ArrayLike | None
  colors: npt.ArrayLike | None
  color_idx: npt.ArrayLike | None
  tangents: npt.ArrayLike | None
  tangent_idx: npt.ArrayLike | None
  tangents1: npt.ArrayLike | None
  tangent1_idx: npt.ArrayLike | None
  object_normals: npt.ArrayLike | None
  undisplaced_normals: npt.ArrayLike | None
  generated: npt.ArrayLike | None


ORIGINAL_NORMAL_ATTRIBUTES: Final = frozenset(f"{name}s" for name in ORIGINAL_NORMALS)
# Each value pool of `MeshAttributes`, its corner index and its row width.
CORNER_POOLS: Final = (
  ("normals", "normal_idx", 3),
  ("uvs", "uv_idx", 2),
  ("uvs1", "uv1_idx", 2),
  ("colors", "color_idx", 4),
  ("tangents", "tangent_idx", 4),
  ("tangents1", "tangent1_idx", 4),
  *((f"{name}s", f"{name}_idx", 3) for name in ORIGINAL_NORMALS),
)
# The tangent pools of `MeshAttributes`.
_TANGENTS: Final = frozenset({"tangents", "tangents1"})
# The joined pools of `Meshes` (the second UV set's values join the uvs pool, the second tangent
# set's the tangents pool): (name, width, dtype).
_COLUMNS: Final = (
  ("points", 3, np.float32),
  ("tris", 3, np.int32),
  ("normals", 3, np.float32),
  ("normal_idx", 3, np.int32),
  ("uvs", 2, np.float32),
  ("uv_idx", 3, np.int32),
  ("uv1_idx", 3, np.int32),
  ("colors", 4, np.float32),
  ("color_idx", 3, np.int32),
  ("tangents", 4, np.float32),
  ("tangent_idx", 3, np.int32),
  ("tangent1_idx", 3, np.int32),
  *((f"{name}s", 3, np.float32) for name in ORIGINAL_NORMALS),
  *((f"{name}_idx", 3, np.int32) for name in ORIGINAL_NORMALS),
  ("generated", 3, np.dtype("<f4")),
)


def _all_finite(values: Array) -> bool:
  """Whether every element of `values` is finite, without allocating a full boolean temporary."""
  if values.size == 0:
    return True
  return bool(np.isfinite(values.min()) and np.isfinite(values.max()))


def finite_attributes(attributes: MeshAttributes, report: LoadReport, where: object, *, source: str = "Mesh") -> MeshAttributes:
  """`attributes` without the value pools holding NaN / inf (each dropped with its index and
  reported as `<source>.<pool>.non_finite` at `where`): an adapter's way to keep a mesh whose
  authored normals, UVs, colors or tangents are broken (flat normals, no UVs, no colors, no
  tangents) where `SceneBuilder.add_mesh` rejects them."""
  out = MeshAttributes(**attributes)
  for pool, index, _width in CORNER_POOLS:
    values = out.get(pool)
    if values is not None:
      arr = np.asarray(values)
      if arr.dtype.kind not in "f":
        arr = arr.astype(np.float32)
      if not _all_finite(arr):
        report.drop(f"{source}.{pool}.non_finite", where)
        out[pool] = None
        if pool not in ORIGINAL_NORMAL_ATTRIBUTES:
          out[index] = None
  return out


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class MeshRow:
  """The address / count columns of one `Meshes` row."""

  vert_adr: int
  vert_num: int
  tri_adr: int
  tri_num: int
  normal_adr: int
  normal_num: int
  uv_adr: int
  uv_num: int
  uv1_adr: int
  uv1_num: int
  color_adr: int
  color_num: int
  tangent_adr: int
  tangent_num: int
  tangent1_adr: int
  tangent1_num: int
  object_normal_adr: int
  object_normal_num: int
  undisplaced_normal_adr: int
  undisplaced_normal_num: int
  generated_adr: int
  generated_displaced: bool


# A corner attribute: (values (n, width) float32, corner indices (T, 3) int32), both None if absent.
type Corner = tuple[np.ndarray[[int, int], np.dtype[np.float32]] | None, Rows[np.int32, 3] | None]


@final
@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Mesh:
  """A validated mesh, triangles grouped by part: points, tris and its corner attributes."""

  points: Rows[np.float32, 3]
  tris: Rows[np.int32, 3]
  normals: Corner
  uvs: Corner
  uvs1: Corner
  colors: Corner
  tangents: Corner
  tangents1: Corner
  counts: Column[np.int64]  # triangles per part
  object_normals: Corner = (None, None)
  undisplaced_normals: Corner = (None, None)
  generated: Rows[np.float32, 3] | None = None
  generated_displaced: bool = False

  def key(self) -> bytes:
    """Content hash (dedup key)."""
    h = hashlib.blake2b(digest_size=20)
    h.update(bytes((self.generated_displaced,)))
    pools = (
      self.normals, self.uvs, self.uvs1, self.colors, self.tangents, self.tangents1,
      self.object_normals, self.undisplaced_normals,
    )
    for a in (self.points, self.tris, *(x for pair in pools for x in pair), self.counts, self.generated):
      if a is None:
        h.update(b"-")
      else:
        h.update(np.asarray(a.shape, np.int64).tobytes())
        h.update(a)  # validated pools are C-contiguous: hash their buffer without a payload copy
    return h.digest()


def _check_rows(values: Array, *, name: str, width: int) -> None:
  """Checks that `values` are rows of `width` values: (n, width), or flat with a multiple of
  `width` values (a (n, 2) array of 6 values must not read as (2, 3)).

  Raises:
    ValueError: for another last dimension or a flat size that is not a multiple of `width`.
  """
  if (values.ndim > 1 and values.shape[-1] != width) or values.size % width:
    raise ValueError(f"mesh {name}: rows of {width} values, got shape {values.shape}")


def _indices(values: npt.ArrayLike, *, name: str, count: int) -> Column[np.int32]:
  """Nonnegative pool indices, validated before narrowing to the stored int32 format."""
  indices = np.asarray(values)
  if indices.size:
    if indices.dtype.kind not in "iu":
      raise ValueError(f"mesh {name}: indices must be integers, got {indices.dtype}")
    low, high = indices.min(), indices.max()
    if low < 0 or high >= count or high > _INT32_MAX:
      raise ValueError(f"mesh {name} index out of range [0, {min(count, _INT32_MAX + 1)}): {low}..{high}")
  return np.ascontiguousarray(indices, dtype=np.int32).reshape(-1)


def original_corner(name: str, values: npt.ArrayLike | None, ntri: int) -> Corner:
  """A finite original-normal layer, packed without transforming or normalizing its corners."""
  if values is None:
    return None, None
  a = np.ascontiguousarray(values, dtype=np.float32)
  if a.shape != (ntri, 3, 3):
    raise ValueError(f"mesh {name}: expected per-corner shape ({ntri}, 3, 3), got {a.shape}")
  if not _all_finite(a):
    raise ValueError(f"mesh {name}: NaN / inf values")
  idx = np.arange(3 * ntri, dtype=np.int32).reshape(ntri, 3)
  return a.reshape(-1, 3), idx


def _corner(  # noqa: PLR0913  # named pool and index, then keyword-only shape/context
  name: str, values: npt.ArrayLike | None, index: npt.ArrayLike | None, *, width: int, tris: Rows[np.int32, 3], npoint: int
) -> Corner:
  """A validated corner attribute (`MeshAttributes`): values reshaped to `width`, indices
  checked."""
  if values is None:
    return None, None
  v = np.asarray(values, dtype=np.float32)
  if v.ndim > 1 and v.shape[-1] != width and not (name == "colors" and v.shape[-1] == _RGB):
    raise ValueError(f"mesh {name}: rows of {width} values, got shape {v.shape}")
  v = v.reshape(-1, v.shape[-1] if v.ndim > 1 else width)
  if name == "colors" and v.shape[1] == _RGB:
    v = np.concatenate([v, np.ones((len(v), 1), np.float32)], axis=1)
  v = np.ascontiguousarray(v.reshape(-1, width))
  if not _all_finite(v):
    raise ValueError(f"mesh {name}: NaN / inf values")
  if name in _TANGENTS:
    check_tangent_signs(f"mesh {name}", v)
  i = tris if index is None else _indices(index, name=name, count=len(v)).reshape(-1, 3)
  if index is None and len(v) != npoint:
    raise ValueError(f"{name} without an index must be per vertex: {len(v)} values for {npoint} points")
  if i.shape != tris.shape:
    raise ValueError(f"mesh {name}: corner indices must have shape {tris.shape}, got {i.shape}")
  return v, i


def _mesh(
  points: npt.ArrayLike, tris: npt.ArrayLike, attributes: MeshAttributes, *, tri_part: npt.ArrayLike | None, nparts: int
) -> _Mesh:
  """Validates a mesh and sorts its triangles by part (stable)."""
  p = np.ascontiguousarray(points, dtype=np.float32)
  _check_rows(p, name="points", width=3)
  p = p.reshape(-1, 3)
  if not _all_finite(p):
    raise ValueError("mesh points: NaN / inf values")
  t = np.asarray(tris)
  _check_rows(t, name="triangle", width=3)
  t = _indices(t, name="triangle", count=len(p)).reshape(-1, 3)
  a = attributes
  for pool, index, _width in CORNER_POOLS:
    if pool in _TANGENTS and a.get(pool) is None and a.get(index) is not None:
      raise ValueError(f"mesh {index} without {pool}")
  c = {
    pool: original_corner(pool, a.get(pool), len(t)) if pool in ORIGINAL_NORMAL_ATTRIBUTES
    else _corner(pool, a.get(pool), a.get(index), width=w, tris=t, npoint=len(p))
    for pool, index, w in CORNER_POOLS
  }
  generated = None if (values := a.get("generated")) is None else generated_values(values, len(p))
  part = None if tri_part is None else _indices(tri_part, name="tri_part", count=nparts)
  if part is not None and len(part) != len(t):
    raise ValueError(f"tri_part must give each of the {len(t)} triangles a part in [0, {nparts})")
  if part is None or nparts == 1:
    counts = np.zeros(nparts, np.int64)
    counts[0] = len(t)
    return _Mesh(points=p, tris=t, counts=counts, generated=generated, **c)
  order = np.argsort(part, kind="stable")

  def sort(corner: Corner) -> Corner:
    """The corner attribute with its indices in part order."""
    return corner[0], None if corner[1] is None else corner[1][order]

  counts = np.bincount(part, minlength=nparts).astype(np.int64)
  return _Mesh(
    points=p, tris=t[order], counts=counts, generated=generated, **{pool: sort(corner) for pool, corner in c.items()},
  )


@final
class MeshPool:
  """Meshes being built: pools of chunks (joined by `table`), one row per mesh part."""

  def __init__(self) -> None:
    """An empty pool."""
    self._chunks: dict[str, list[Array]] = {name: [] for name, _, _ in _COLUMNS}
    self._sizes = dict.fromkeys(
      ("points", "tris", "normals", "uvs", "colors", "tangents", *ORIGINAL_NORMAL_ATTRIBUTES, "generated"), 0
    )
    self._rows: list[MeshRow] = []
    self._aabb: list[Rows[np.float32, 3]] = []
    self._keys: dict[bytes, tuple[MeshId, ...]] = {}

  def __len__(self) -> int:
    """Number of meshes (parts)."""
    return len(self._rows)

  def add(  # noqa: PLR0913  # mesh pools, then keyword-only report and part layout
    self,
    points: npt.ArrayLike,
    tris: npt.ArrayLike,
    attributes: MeshAttributes,
    *,
    report: LoadReport,
    tri_part: npt.ArrayLike | None = None,
    nparts: int = 1,
    generated_displaced: bool = False,
  ) -> list[MeshId]:
    """Adds a mesh split into `nparts` parts by `tri_part`; one mesh id per part (NO_MESH: empty).

    A mesh equal to one added before (same content and parts) returns that one's ids.
    """
    mesh = _mesh(points, tris, attributes, tri_part=tri_part, nparts=nparts)
    if generated_displaced:
      mesh = dataclasses.replace(mesh, generated_displaced=True)
    key = mesh.key()
    if key in self._keys:
      report.count("meshes.deduplicated")
      return list(self._keys[key])
    ids = self._append(mesh)
    self._keys[key] = tuple(ids)
    return ids

  def add_dynamic(self, update: MeshUpdate, part: Column[np.int32], nparts: int) -> list[MeshId]:
    """Adds the first frame of a writable mesh (`mesh_update`): one row per part, an empty part
    included, never deduplicated (another asset of equal content keeps its own rows).

    `part`: (T,) the part of each triangle. The parts share the vertex range and the corner pools
    (in the update's triangle order); each part's triangles keep that order. A corner attribute the
    update gives for no triangle still gets one pool row, so the attribute counts as present.
    The builder owns its chunks until `table` joins them.
    """
    order = np.argsort(part, kind="stable")
    tris = np.ascontiguousarray(update.triangles if update.triangles is not None else np.zeros((0, 3), np.int32))
    corners = np.arange(3 * len(tris), dtype=np.int32).reshape(-1, 3)[order]
    fills = {"colors": 1.0}

    def corner(name: str, width: int) -> Corner:
      """The attribute's pool (one placeholder row without corners) and its corner indices."""
      values = getattr(update, name)
      if values is None:
        return None, None
      rows = values.reshape(-1, width).copy()
      return (rows if len(rows) else np.full((1, width), fills.get(name, 0.0), np.float32)), corners

    counts = np.bincount(part, minlength=nparts).astype(np.int64)
    mesh = _Mesh(
      points=update.positions.copy(),
      tris=tris[order],
      normals=corner("normals", 3),
      uvs=corner("uv0", 2),
      uvs1=corner("uv1", 2),
      colors=corner("colors", 4),
      tangents=corner("tangents", 4),
      tangents1=corner("tangents1", 4),
      object_normals=corner("object_normals", 3),
      undisplaced_normals=corner("undisplaced_normals", 3),
      generated=None if update.generated is None else update.generated.copy(),
      counts=counts,
    )
    return self._append(mesh, keep_empty=True)

  def _append(self, mesh: _Mesh, *, keep_empty: bool = False) -> list[MeshId]:
    """Appends a new mesh's pools and one row per non-empty part (`keep_empty`: per part); returns
    the part ids."""
    sizes, chunks = self._sizes, self._chunks
    v0, t0, n0, c0, u0 = sizes["points"], sizes["tris"], sizes["normals"], sizes["colors"], sizes["uvs"]
    g0 = sizes["tangents"]
    o0, d0 = sizes["object_normals"], sizes["undisplaced_normals"]
    generated_adr = -1
    if mesh.generated is not None and len(mesh.generated):
      generated_adr = sizes["generated"]
      chunks["generated"].append(mesh.generated)
      sizes["generated"] += len(mesh.generated)
    (o, oi), (d, di) = mesh.object_normals, mesh.undisplaced_normals
    (n, ni), (u, ui), (u1, u1i), (c, ci) = mesh.normals, mesh.uvs, mesh.uvs1, mesh.colors
    (g, gi), (g1, g1i) = mesh.tangents, mesh.tangents1
    u10 = u0 + (0 if u is None else len(u))  # the second UV set follows the first in the uvs pool
    g10 = g0 + (0 if g is None else len(g))  # the second tangent set follows the first
    chunks["points"].append(mesh.points)
    chunks["tris"].append(mesh.tris)
    indices = (
      ("normal_idx", ni), ("uv_idx", ui), ("uv1_idx", u1i), ("color_idx", ci), ("tangent_idx", gi), ("tangent1_idx", g1i),
      ("object_normal_idx", oi), ("undisplaced_normal_idx", di),
    )
    for name, idx in indices:
      chunks[name].append(idx if idx is not None else np.broadcast_to(np.int32(-1), mesh.tris.shape))
    for name, values in (
      ("normals", n), ("uvs", u), ("uvs", u1), ("colors", c), ("tangents", g), ("tangents", g1),
      ("object_normals", o), ("undisplaced_normals", d),
    ):
      if values is not None:
        chunks[name].append(values)
        sizes[name] += len(values)
    sizes["points"] += len(mesh.points)
    sizes["tris"] += len(mesh.tris)
    p = mesh.points
    aabb = np.stack([p.min(axis=0), p.max(axis=0)]) if len(p) else np.zeros((2, 3), np.float32)

    def num(a: Array | None) -> int:
      """Rows of an optional pool (0: absent)."""
      return 0 if a is None else len(a)

    # Parts share the vertex and attribute ranges; each has its own triangle range.
    ids: list[MeshId] = []
    start = t0
    for count in mesh.counts.tolist():
      if count == 0 and not keep_empty:
        ids.append(NO_MESH)
        continue
      ids.append(MeshId(len(self._rows)))
      self._rows.append(
        MeshRow(
          vert_adr=v0,
          vert_num=len(p),
          tri_adr=start,
          tri_num=count,
          normal_adr=n0,
          normal_num=num(n),
          uv_adr=u0,
          uv_num=num(u),
          uv1_adr=u10,
          uv1_num=num(u1),
          color_adr=c0,
          color_num=num(c),
          tangent_adr=g0,
          tangent_num=num(g),
          tangent1_adr=g10,
          tangent1_num=num(g1),
          object_normal_adr=o0,
          object_normal_num=num(o),
          undisplaced_normal_adr=d0,
          undisplaced_normal_num=num(d),
          generated_adr=generated_adr,
          generated_displaced=mesh.generated_displaced,
        )
      )
      self._aabb.append(aabb)
      start += count
    return ids

  def table(self) -> Meshes:
    """The `Meshes` table of every mesh added.

    Raises:
      ValueError: when a pool holds more rows than its int32 addresses reach (2^31 - 1; the
        second UV and tangent sets share the first's pools).
    """
    over = {name: n for name, n in self._sizes.items() if n > _INT32_MAX}
    if over:
      raise ValueError(f"mesh pools beyond int32 addresses ({_INT32_MAX} rows): {over}")
    names = [f.name for f in dataclasses.fields(MeshRow)]
    rows = np.asarray([dataclasses.astuple(r) for r in self._rows], dtype=np.int32).reshape(-1, len(names))
    def joined(name: str, width: int, dtype: npt.DTypeLike) -> Array:
      """Joins a pool, leaving a wholly absent original index layer as a sentinel view."""
      if name.endswith("_idx"):
        values = f"{name.removesuffix('_idx')}s"
        if values in ORIGINAL_NORMAL_ATTRIBUTES and not self._sizes[values]:
          return np.broadcast_to(np.int32(-1), (self._sizes["tris"], width))
      return np.concatenate(self._chunks[name]) if self._chunks[name] else np.zeros((0, width), dtype)

    return Meshes.from_columns(
      {
        **{name: rows[:, i] for i, name in enumerate(names)},
        "aabb": np.asarray(self._aabb, np.float32).reshape(-1, 2, 3),
        **{name: joined(name, width, dtype) for name, width, dtype in _COLUMNS},
      }
    )
