"""Host-side scene description: its tables (`tables.py`, `lights.py`), a load report and metadata.

Nothing here knows the source format; adapters fill a `SceneBuilder`, the `.rayw` cache stores
the arrays as they are, and a load memory-maps them back without any per-object work.
`raywarp.core.pipeline.upload` turns a Scene into a GpuScene.
"""

from __future__ import annotations

import dataclasses
import os
import struct
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, final, override

import numpy as np

from raywarp.scene.model import rayw
from raywarp.scene.model.lights import Cameras, Environments, Lights
from raywarp.scene.model.material import INPUTS
from raywarp.scene.model.mesh_update import DYNAMIC_CORNER_COLUMNS, declared_attributes
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.shader_graph import GraphProgram, check_leaf_materials
from raywarp.scene.model.table import I32, Table
from raywarp.scene.model.tables import (
  ORIGINAL_NORMALS,
  SPARSE_ROWS,
  Images,
  Instances,
  MaterialExtras,
  Materials,
  Meshes,
  Textures,
  _rows_with,
)
from raywarp.scene.model.types import PIXEL_DTYPES, Array, Camera, Json, PixelType, pixel_itemsize

if TYPE_CHECKING:
  from raywarp.scene.lighting.rig import Lighting

# The `.rayw` array prefix of the graph tables (`Scene.graph`).
GRAPH_PREFIX: Final = "graph."

# The tables of a Scene, by attribute name (the `.rayw` array prefix).
# Final[...]: typed as the base class (the inferred type is a union of the nine).
TABLES: Final[Mapping[str, type[Table]]] = {
  "meshes": Meshes,
  "instances": Instances,
  "materials": Materials,
  "material_extras": MaterialExtras,
  "textures": Textures,
  "images": Images,
  "lights": Lights,
  "environments": Environments,
  "cameras": Cameras,
}


@final
@dataclasses.dataclass
class Scene:
  """Format-neutral host scene: the tables an adapter produced, plus its load report.

  Build one with `SceneBuilder` (or an adapter such as `raywarp.formats.usd.scene`), cache it with
  `save`, and reload it with `Scene.load` (memory-mapped, no per-object work).

  Attributes:
    material_extras: the `OpenPbrExtras` rows of `materials` (`Materials.extras` indexes them).
    graph: the materials' node graphs, one root row per material (`shader_graph.GraphProgram`;
      None: no material has one). Its IMAGE bindings name `textures` rows.
    meta: JSON metadata (source, adapter options, the cache record of `rayw.record`).
  """

  meshes: Meshes
  instances: Instances
  materials: Materials
  material_extras: MaterialExtras
  textures: Textures
  images: Images
  lights: Lights
  environments: Environments
  cameras: Cameras
  graph: GraphProgram | None = None
  report: LoadReport = dataclasses.field(default_factory=LoadReport)
  meta: dict[str, Json] = dataclasses.field(default_factory=dict)

  @property
  def nmesh(self) -> int:
    """Number of meshes."""
    return len(self.meshes)

  @property
  def ninstance(self) -> int:
    """Number of instances."""
    return len(self.instances)

  @property
  def nmaterial(self) -> int:
    """Number of materials."""
    return len(self.materials)

  @property
  def ntexture(self) -> int:
    """Number of textures."""
    return len(self.textures)

  @property
  def nimage(self) -> int:
    """Number of images."""
    return len(self.images)

  @property
  def nlight(self) -> int:
    """Number of lights."""
    return len(self.lights)

  @property
  def nenv(self) -> int:
    """Number of environments."""
    return len(self.environments)

  @property
  def ncamera(self) -> int:
    """Number of cameras."""
    return len(self.cameras)

  def camera(self, name: str) -> Camera:
    """Camera named `name`.

    Raises:
      KeyError: for a name no camera has (listing the cameras).
    """
    names = self.cameras.names.tolist()
    if name not in names:
      raise KeyError(f"no camera {name!r} in the scene (cameras: {names})")
    return self.cameras.get(names.index(name))

  def tables(self) -> dict[str, Table]:
    """Every table, by name (`TABLES` order)."""
    fields = vars(self)
    return {name: fields[name] for name in TABLES}

  def arrays(self) -> dict[str, Array]:
    """Every array of the scene, keyed `table.column` (the graph's `graph.<table>`)."""
    arrays = {f"{t}.{name}": a for t, table in self.tables().items() for name, a in table.arrays().items()}
    if self.graph is not None:
      arrays |= self.graph.arrays(GRAPH_PREFIX)
    return arrays

  @staticmethod
  def from_arrays(arrays: Mapping[str, Array], report: LoadReport | None = None, meta: dict[str, Json] | None = None) -> Scene:
    """Scene viewing `arrays` (keys as `arrays()`; no copy)."""

    def table[T: Table](name: str, cls: type[T]) -> T:
      """Table `name` of `arrays` (keys `<name>.<column>`)."""
      prefix = name + "."
      return cls.from_arrays({k[len(prefix) :]: v for k, v in arrays.items() if k.startswith(prefix)})

    scene = Scene(
      meshes=table("meshes", Meshes),
      instances=table("instances", Instances),
      materials=table("materials", Materials),
      material_extras=table("material_extras", MaterialExtras),
      textures=table("textures", Textures),
      images=table("images", Images),
      lights=table("lights", Lights),
      environments=table("environments", Environments),
      cameras=table("cameras", Cameras),
      graph=GraphProgram.from_arrays(arrays, GRAPH_PREFIX) if any(k.startswith(GRAPH_PREFIX) for k in arrays) else None,
      report=LoadReport() if report is None else report,
      meta={} if meta is None else meta,
    )
    _validate_scene(scene)
    return scene

  def with_lighting(self, lighting: Lighting) -> Scene:
    """This scene with `lighting`'s lights, ambient, environments and headlight added (a new
    Scene; `raywarp.scene.lighting.rig.with_lighting`): light a dark scene before `rw.upload`."""
    # Imported here: rig.py builds scenes with SceneBuilder, which imports this module.
    from raywarp.scene.lighting.rig import with_lighting  # noqa: PLC0415 (the import cycle)

    return with_lighting(self, lighting)

  def save(
    self,
    path: str | os.PathLike[str],
    write: Mapping[str, Callable[[rayw.Writer], None]] | None = None,
    *,
    compress: bool | rayw.Compression = False,
    block_size: int = rayw.BLOCK_SIZE,
    threads: int | None = None,
  ) -> None:
    """Writes the scene as a `.rayw` file (see `raywarp.scene.model.rayw`).

    `write`: arrays the caller writes itself, name -> `fn(writer)` (e.g. the texel blob, decoded
    straight into the file); the scene holds them as placeholders of their final dtype and shape.
    `compress`: False (default, zero-copy mmap) or True / "auto" / "lz4" / "zlib" for independent
    `block_size`-byte compressed blocks.
    """
    arrays = self.arrays() | {f"meshes.{name}": rows for name, rows in self.meshes.stored_rows().items()}
    rayw.save(
      path,
      arrays,
      lambda: {"report": self.report.to_dict(), "meta": self.meta},
      write=write,
      compress=compress,
      block_size=block_size,
      threads=threads,
    )

  @staticmethod
  def load(path: str | os.PathLike[str]) -> Scene:
    """Memory-maps a `.rayw` file (one mmap, one view per array; no pxr / format code)."""
    return Scene._of(*rayw.load(path))

  @staticmethod
  def load_fresh(path: str | os.PathLike[str], key: rayw.CacheKey, *, verify: rayw.Verify = "files") -> Scene | None:
    """`load` of a `.rayw` file fresh for `key` (`rayw.fresh`, `verify`), else None."""
    try:
      found = rayw.load_fresh(path, key, verify=verify)
      return None if found is None else Scene._of(*found)
    except (OSError, ValueError, KeyError, struct.error):
      return None

  @staticmethod
  def _of(arrays: Mapping[str, Array], header: Mapping[str, Json]) -> Scene:
    """Scene of a loaded `.rayw` file's arrays and header (its report and metadata)."""
    report, meta = header.get("report"), header.get("meta")
    mesh_arrays = {k.removeprefix("meshes."): v for k, v in arrays.items() if k.startswith("meshes.")}
    _check_sparse_meshes(mesh_arrays)
    meshes = Meshes.expanded_rows(mesh_arrays)
    return Scene.from_arrays(
      {**arrays, **{f"meshes.{k}": v for k, v in meshes.items()}},
      LoadReport.from_dict(report if isinstance(report, dict) else {}),
      meta if isinstance(meta, dict) else {},
    )

  def nbytes(self) -> dict[str, int]:
    """Bytes per table."""
    return {name: sum(a.nbytes for a in table.arrays().values()) for name, table in self.tables().items()}

  @override
  def __repr__(self) -> str:
    """Counts of every table."""
    return (
      f"Scene(meshes={self.nmesh}, triangles={len(self.meshes.tris)}, instances={self.ninstance}, "
      f"materials={self.nmaterial}, textures={self.ntexture}, images={self.nimage}, lights={self.nlight}, "
      f"environments={self.nenv}, cameras={self.ncamera})"
    )


# Validation -----------------------------------------------------------------------------------

_MESH_ROW_COLS: Final = (
  "vert_adr",
  "vert_num",
  "tri_adr",
  "tri_num",
  "normal_adr",
  "normal_num",
  "uv_adr",
  "uv_num",
  "uv1_adr",
  "uv1_num",
  "color_adr",
  "color_num",
  "tangent_adr",
  "tangent_num",
  "tangent1_adr",
  "tangent1_num",
  *(f"{n}_{ending}" for n in ORIGINAL_NORMALS for ending in ("adr", "num")),
  "generated_adr",
  "generated_displaced",
  "aabb",
)
_MESH_TRI_COLS: Final = ("tris", "normal_idx", "uv_idx", *SPARSE_ROWS)
_EXTRA_POOL_COLS: Final = ("tex_input", "tex_material", "tex", "tex_channel", "tex_scale", "tex_bias", "uv_xform", "uv_set")
_VALID_CHANNELS: Final = frozenset({1, 2, 4})
_VALID_PIXELS: Final = frozenset(int(p) for p in PIXEL_DTYPES)


def _check_sparse_meshes(mesh_arrays: Mapping[str, Array]) -> None:
  """Validates the mesh columns `Meshes.expanded_rows` reads before expanding sparse corner
  tables."""
  for col, shape in (
    ("tris", (3,)),
    ("tri_adr", ()),
    ("tri_num", ()),
    *((count, ()) for count in SPARSE_ROWS.values()),
    *((name, (3,)) for name in SPARSE_ROWS),
  ):
    if col not in mesh_arrays:
      raise ValueError(f"Meshes: missing column {col!r}")
    a = mesh_arrays[col]
    if a.dtype != I32 or a.ndim != 1 + len(shape) or tuple(a.shape[1:]) != shape:
      raise ValueError(f"Meshes.{col}: expected int32 (n, *{shape}), got {a.dtype} {a.shape}")
  tri_adr, tri_num = mesh_arrays["tri_adr"], mesh_arrays["tri_num"]
  nmesh = len(tri_adr)
  ntri = len(mesh_arrays["tris"])
  for col in ("tri_num", *SPARSE_ROWS.values()):
    if len(mesh_arrays[col]) != nmesh:
      raise ValueError(f"Meshes.{col}: row count {len(mesh_arrays[col])} != {nmesh}")
  _check_range("Meshes.tri", tri_adr, tri_num, ntri)
  for name, count_col in SPARSE_ROWS.items():
    stored = mesh_arrays[name]
    if len(stored) not in (0, ntri):
      # Check that the sparse rows fit the meshes with count > 0 (and don't overflow).
      mask = np.asarray(mesh_arrays[count_col]) > 0
      starts = np.asarray(tri_adr, np.int64)[mask]
      ends = starts + np.asarray(tri_num, np.int64)[mask]
      edges = np.zeros(ntri + 1, np.int64)
      np.add.at(edges, starts, 1)
      np.add.at(edges, ends, -1)
      expected = int((np.cumsum(edges[:-1]) > 0).sum())
      if len(stored) != expected:
        raise ValueError(f"Meshes.{name}: sparse row count {len(stored)} != expected {expected}")


def _check_equal_lengths(table_name: str, lengths: Mapping[str, int]) -> None:
  """Raises ValueError if any column's length in `lengths` differs from the first."""
  items = list(lengths.items())
  if not items:
    return
  first_name, expected = items[0]
  for name, count in items[1:]:
    if count != expected:
      raise ValueError(f"{table_name}.{name}: row count {count} != {first_name}'s {expected}")


def _check_range(where: str, adr: Array, num: Array, limit: int) -> None:
  """Raises ValueError if any [adr, adr + num) slice falls outside [0, limit]."""
  if not len(adr):
    return
  a = np.asarray(adr, np.int64)
  n = np.asarray(num, np.int64)
  if bool(np.any(a < 0)) or bool(np.any(n < 0)) or bool(np.any(a + n > limit)):
    raise ValueError(f"{where}: address/count range out of bounds for pool size {limit}")


def _check_fk(where: str, ids: Array, limit: int) -> None:
  """Raises ValueError if any index in `ids` falls outside [-1, limit)."""
  if not len(ids):
    return
  if bool(np.any((ids < -1) | (ids >= limit))):
    raise ValueError(f"{where}: foreign key out of bounds [-1, {limit})")


def validate_dynamic_declaration(meshes: Meshes, entry: Mapping[str, Json]) -> frozenset[str]:
  """Checks a writable asset's authored Generated and corner layers, returning its corner names."""
  asset = int(entry["asset"])  # type: ignore[arg-type]
  rows = np.asarray(entry["meshes"], np.int64)
  attrs = declared_attributes(asset, entry.get("attributes", []))  # type: ignore[arg-type]
  count = max(3 * int(np.asarray(meshes.tri_num)[rows].sum()), 1)
  for name, stem in DYNAMIC_CORNER_COLUMNS.items():
    nums = np.asarray(getattr(meshes, f"{stem}_num"))[rows]
    need = count if name in attrs else 0
    if np.any(nums != need):
      raise ValueError(f"dynamic mesh asset {asset}: {name} has counts {nums.tolist()}, expected {need} from its declaration")
  generated = entry.get("generated", False)
  if not isinstance(generated, bool):
    raise ValueError(f"dynamic mesh asset {asset}: generated declaration must be a bool")
  adr = np.asarray(meshes.generated_adr)[rows]
  vertices = np.asarray(meshes.vert_num)[rows]
  if np.any((adr >= 0) != (generated & (vertices > 0))):
    raise ValueError(f"dynamic mesh asset {asset}: generated does not match its declared source vertex range")
  # A content cache can rebuild the material sub-slots from separate blobs. The
  # declaration still describes a single point sequence for the entire asset.
  if generated and len(adr) and np.any(adr != adr[0]):
    values = meshes.generated.view("<u4")
    if any(not np.array_equal(values[a : a + n], values[adr[0] : adr[0] + vertices[0]])
           for a, n in zip(adr, vertices, strict=True)):
      raise ValueError(f"dynamic mesh asset {asset}: its material rows disagree on generated")
  return attrs


def _check_original_corners(meshes: Meshes) -> None:
  """Checks original value slices and local indices before upload can gather a malformed file."""
  for name in ORIGINAL_NORMALS:
    values = getattr(meshes, f"{name}s")
    adr, counts = getattr(meshes, f"{name}_adr"), getattr(meshes, f"{name}_num")
    _check_range(f"Meshes.{name}", adr, counts, len(values))
    if len(values) and not (np.isfinite(values.min()) and np.isfinite(values.max())):
      raise ValueError(f"Meshes.{name}s: NaN / inf values")
    idx = np.asarray(getattr(meshes, f"{name}_idx"))
    if not idx.size or (not len(values) and idx.strides[0] == 0 and np.all(idx[0] == -1)):
      continue
    # Full optional-index columns from files must obey the same sentinel rule as sparse columns.
    present = _rows_with(meshes.tri_adr, meshes.tri_num, counts, len(idx))
    if np.any(idx[~present] != -1):
      raise ValueError(f"Meshes.{name}_idx: rows without the attribute must be -1")
    for i in np.flatnonzero((np.asarray(counts) > 0) & (np.asarray(meshes.tri_num) > 0)).tolist():
      start = int(meshes.tri_adr[i])
      corners = idx[start : start + int(meshes.tri_num[i])]
      n = int(counts[i])
      if corners.min() < 0 or corners.max() >= n:
        raise ValueError(f"Meshes.{name}_idx: mesh {i} has a local corner index outside [0, {n})")


def _validate_meshes(m: Meshes) -> None:
  """Checks the row layout and pool bounds of the mesh table."""
  _check_equal_lengths("Meshes", {c: len(getattr(m, c)) for c in _MESH_ROW_COLS})
  _check_equal_lengths("Meshes(tris)", {c: len(getattr(m, c)) for c in _MESH_TRI_COLS})
  _check_range("Meshes.vert", m.vert_adr, m.vert_num, len(m.points))
  _check_range("Meshes.tri", m.tri_adr, m.tri_num, len(m.tris))
  _check_range("Meshes.normal", m.normal_adr, m.normal_num, len(m.normals))
  _check_range("Meshes.uv", m.uv_adr, m.uv_num, len(m.uvs))
  _check_range("Meshes.uv1", m.uv1_adr, m.uv1_num, len(m.uvs))
  _check_range("Meshes.color", m.color_adr, m.color_num, len(m.colors))
  _check_range("Meshes.tangent", m.tangent_adr, m.tangent_num, len(m.tangents))
  _check_range("Meshes.tangent1", m.tangent1_adr, m.tangent1_num, len(m.tangents))
  _check_original_corners(m)
  adr, vertices = np.asarray(m.generated_adr, np.int64), np.asarray(m.vert_num, np.int64)
  bad = (adr < -1) | ((adr >= 0) & ((vertices == 0) | (adr + vertices > len(m.generated))))
  if bad.any():
    i = int(np.flatnonzero(bad)[0])
    raise ValueError(f"Meshes.generated_adr: mesh {i} has an invalid generated range ({adr[i]}, {vertices[i]})")
  flags = np.asarray(m.generated_displaced)
  if np.any((flags > 1) | ((flags != 0) & (adr >= 0))):
    raise ValueError("Meshes.generated_displaced: expected a missing source only on rows without generated")
  values = m.generated
  if len(values) and not (np.isfinite(values.min()) and np.isfinite(values.max())):
    raise ValueError("Meshes.generated: NaN / inf values")


def _validate_scene(scene: Scene) -> None:
  """Validates row-count agreement and key foreign-key / pool bounds across a loaded `Scene`."""
  m = scene.meshes
  _validate_meshes(m)
  for entry in scene.meta.get("dynamic_meshes") or []:  # type: ignore[union-attr]
    validate_dynamic_declaration(m, entry)

  inst = scene.instances
  _check_equal_lengths("Instances", {c: len(getattr(inst, c)) for c in Instances.SCHEMA})
  _check_fk("Instances.mesh", inst.mesh, len(m))
  _check_fk("Instances.material", inst.material, len(scene.materials))
  _check_fk("Instances.prim", inst.prim, len(inst.paths))
  _check_fk("Instances.body", inst.body, len(inst.bodies))
  _check_fk("Instances.label", inst.label, len(inst.labels))

  mats = scene.materials
  _check_equal_lengths("Materials", {**{c: len(getattr(mats, c)) for c in Materials.SCHEMA}, "names": len(mats.names)})
  _check_fk("Materials.extras", mats.extras, len(scene.material_extras))
  tex = scene.textures
  _check_fk("Materials.tex", mats.tex, len(tex))

  extras = scene.material_extras
  extra_rows = [c for c in MaterialExtras.SCHEMA if c not in _EXTRA_POOL_COLS]
  _check_equal_lengths("MaterialExtras", {c: len(getattr(extras, c)) for c in extra_rows})
  _check_equal_lengths("MaterialExtras(tex)", {c: len(getattr(extras, c)) for c in _EXTRA_POOL_COLS})
  _check_fk("MaterialExtras.tex", extras.tex, len(tex))
  if len(extras.tex_material) and bool(np.any((extras.tex_material < 0) | (extras.tex_material >= len(mats)))):
    raise ValueError(f"MaterialExtras.tex_material: foreign key out of bounds [0, {len(mats)})")
  if len(extras.tex_input) and bool(np.any((extras.tex_input < 0) | (extras.tex_input >= len(INPUTS)))):
    raise ValueError(f"MaterialExtras.tex_input: input index out of bounds [0, {len(INPUTS)})")

  _check_equal_lengths("Textures", {c: len(getattr(tex, c)) for c in Textures.SCHEMA})
  _check_fk("Textures.image", tex.image, len(scene.images))

  imgs = scene.images
  img_rows = [c for c in Images.SCHEMA if c != "data"]
  _check_equal_lengths("Images", {**{c: len(getattr(imgs, c)) for c in img_rows}, "paths": len(imgs.paths)})
  blob_size = imgs.blob_size
  for i in range(len(imgs)):
    w, h, c = int(imgs.width[i]), int(imgs.height[i]), int(imgs.channels[i])
    px, lv, off = int(imgs.pixel[i]), int(imgs.levels[i]), int(imgs.offset[i])
    if w < 1 or h < 1 or c not in _VALID_CHANNELS or px not in _VALID_PIXELS or not 1 <= lv <= max(w, h).bit_length():
      raise ValueError(f"Images[{i}]: invalid image metadata (w={w}, h={h}, c={c}, pixel={px}, levels={lv})")
    item_size = pixel_itemsize(PixelType(px))
    nbytes = sum(max(1, h >> lvl) * max(1, w >> lvl) * c for lvl in range(lv)) * item_size
    if off < 0 or off % item_size != 0 or off + nbytes > blob_size:
      msg = f"Images[{i}]: byte range [{off}, {off + nbytes}) invalid for itemsize {item_size} / blob size {blob_size}"
      raise ValueError(msg)

  lights = scene.lights
  _check_equal_lengths(
    "Lights",
    {**{c: len(getattr(lights, c)) for c in Lights.SCHEMA}, "paths": len(lights.paths), "ies": len(lights.ies)},
  )
  _check_fk("Lights.body", lights.body, len(inst.bodies))
  _check_fk("Lights.instance", lights.instance, len(inst))
  _check_fk("Lights.texture", lights.texture, len(tex))

  envs = scene.environments
  _check_equal_lengths(
    "Environments", {**{c: len(getattr(envs, c)) for c in Environments.SCHEMA}, "paths": len(envs.paths)}
  )
  _check_fk("Environments.texture", envs.texture, len(tex))

  cams = scene.cameras
  _check_equal_lengths("Cameras", {**{c: len(getattr(cams, c)) for c in Cameras.SCHEMA}, "names": len(cams.names)})

  if scene.graph is not None:
    _check_graph(scene.graph, mats.names.tolist(), len(tex))


def _check_graph(graph: GraphProgram, names: list[str], ntexture: int) -> None:
  """Validates the graph tables against the scene: one root row per material, leaves of materials
  without a graph, IMAGE bindings of existing textures."""
  if graph.nmaterial != len(names):
    raise ValueError(f"graph: {graph.nmaterial} root rows for {len(names)} materials")
  check_leaf_materials(graph, names)
  for m, name in enumerate(names):
    for b in graph.segment(m):
      semantic, _, texture, _ = graph.bindings[b].tolist()
      if texture >= ntexture:
        raise ValueError(f"graph of material {name!r}: binding {b} (semantic {semantic}) names texture {texture} of {ntexture}")
