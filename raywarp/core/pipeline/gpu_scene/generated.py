"""Host provenance and the Renderer-owned vertex pool a surface graph reads for Generated."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import warp as wp

from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.worlds import sharing
from raywarp.scene.model.mesh_update import generated_values
from raywarp.scene.model.unsupported import MATERIAL_SELECTORS, UnsupportedInputError

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence, Set

  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.gpu_scene.writable import Geometry, Layout, WritableMeshes
  from raywarp.scene.model.scene import Scene
  from raywarp.scene.model.tables import Meshes


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class StaticSource:
  """One explicit span, or a native span with its original source box."""

  address: int
  values: np.ndarray
  box: np.ndarray | None

  def key(self) -> tuple[int, int, bytes | None]:
    """Pool identity includes the source range, its order and the native texture space."""
    return self.address, len(self.values), None if self.box is None else self.box.tobytes()

  def coordinates(self) -> np.ndarray:
    """The authored layer, or Generated of the complete native source's local positions."""
    if self.box is None:
      return self.values
    lo, hi = self.box
    # The native source box is finite float32, even when the distance between
    # its extrema is too large to form in float32 before halving.
    lo, hi = lo.astype(np.float64), hi.astype(np.float64)
    half = ((hi - lo) * 0.5).astype(np.float32)
    half = np.where(half == 0, np.float32(1), np.maximum(np.float32(1e-5), half))
    scale = np.float32(0.5) / half
    centre = ((lo + hi) * 0.5).astype(np.float32)
    return generated_values(self.values * scale - (centre * scale - np.float32(0.5)), len(self.values))


@dataclasses.dataclass(frozen=True, slots=True, eq=False)
class Sources:
  """Source candidates before any Renderer has chosen its material and mesh bindings.

  `rows` maps device mesh rows to host source rows; `instance_mesh` uses device rows.
  A writable row names one independent asset and the part determining whether it is empty.
  """

  rows: np.ndarray
  instance_mesh: np.ndarray
  static: dict[int, StaticSource]
  writable: dict[int, tuple[int, int]]
  lost: dict[int, tuple[str, str]]

  @staticmethod
  def of(
    meshes: Meshes,
    source: np.ndarray,
    instance_mesh: np.ndarray,
    boxes: np.ndarray,
    writable: WritableMeshes | None,
    lost: dict[int, tuple[str, str]],
  ) -> Sources:
    """Keeps host slices only; it does not normalize points or allocate any device tables."""
    changing: dict[int, tuple[int, int]] = {}
    if writable is not None:
      for a, asset in enumerate(writable.assets):
        for copy in asset.copies:
          changing.update({mesh: (a, part) for part, mesh in enumerate(copy.rows) if mesh >= 0})
    rows: dict[int, StaticSource] = {}
    lost_rows: dict[int, tuple[str, str]] = {}
    for row, h in enumerate(source.tolist()):
      if row in changing:
        continue
      if h in lost:
        lost_rows[row] = lost[h]
        continue
      n, adr = int(meshes.vert_num[h]), int(meshes.generated_adr[h])
      if adr >= 0:
        rows[row] = StaticSource(adr, meshes.generated[adr : adr + n], None)
      elif h < len(boxes):
        a = int(meshes.vert_adr[h])
        rows[row] = StaticSource(a, meshes.points[a : a + n], boxes[h])
    return Sources(source, instance_mesh, rows, changing, lost_rows)


def source_error(path: str, material: str, material_id: int, source: int, reason: str, fix: str) -> UnsupportedInputError:
  """Names the input and the consumer before any geometry is published."""
  return UnsupportedInputError(
    instance=path,
    material=material,
    field="generated",
    message=(f"{path}: source mesh {source}, material {material_id} ({material!r}), node GENERATED: {reason}. Fix: {fix}"),
  )


LOD_FIX = "set mesh_lod.ratio=1 or supply a mesh reduced with reliable generated coordinates"
SOURCE_FIX = "provide generated in source vertex order from CD_ORCO or a verified undeformed point mapping"
DISPLACE_FIX = "supply the pre-displacement generated layer in add_mesh or add_mesh_parts"
MERGE_FIX = "prepare material swaps at upload or disable static mesh merging"


def refuse_current(scene: Scene, paths: list[str], lost: dict[int, tuple[str, str]]) -> None:
  """Refuses a fixed consumer of a discarded source before uploading the processed meshes."""
  graph = scene.graph
  if not lost or graph is None:
    return
  for i, (row, m) in enumerate(zip(scene.instances.mesh.tolist(), scene.instances.material.tolist(), strict=True)):
    if row in lost and 0 <= m < graph.nmaterial and graph.reads_generated(m):
      reason, fix = lost[row]
      raise source_error(paths[i], scene.materials.names[m], m, row, reason, fix)


@dataclasses.dataclass(frozen=True, slots=True)
class GeneratedPlan:
  """The union of source rows this Renderer may read, before allocating its pool."""

  nmesh: int
  static: dict[int, StaticSource]
  writable: dict[int, dict[int, int]]  # asset index -> (device mesh row -> material part)

  @staticmethod
  def of(scene: GpuScene, per_world: sharing.PerWorld | None, dynamic: Set[str]) -> GeneratedPlan | None:
    """Follows all allowed materials and meshes, including hidden and initially empty rows."""
    source = scene.meshes.generated_source
    if scene.graph is None or source is None:
      return None
    program = scene.graph.program
    roots = frozenset(m for m in range(program.nmaterial) if program.reads_generated(m))
    if not roots:
      return None
    selected_root = min(roots) if MATERIAL_SELECTORS & dynamic else None
    geometry = {} if per_world is None else per_world.geometry()
    paths = sharing.instance_names(scene)
    switched_meshes = sharing.match(paths, geometry.get("mesh", ()), "PerWorld.mesh")
    mapped = sharing.match(paths, geometry.get("object_to_baked", ()), "PerWorld.object_to_baked")
    static: dict[int, StaticSource] = {}
    changing: dict[int, dict[int, int]] = {}
    writable = scene.meshes.writable
    all_meshes = "instance.mesh" in dynamic
    checked: set[tuple[int, bool]] = set()
    # Check each selected mesh for each kind of provenance. A second instance of
    # the same row can still require an explicit layer when it declares a baking map.
    for i, mesh in enumerate(source.instance_mesh.tolist()):
      if mesh < 0:
        continue  # Analytic shapes have their own coordinate contract.
      mat = selected_root if selected_root is not None else int(scene.material_use.instance_material[i])
      if mat not in roots:
        continue
      requires_explicit = bool(mapped[i])
      for row in range(len(source.rows)) if all_meshes or switched_meshes[i] else (mesh,):
        key = row, requires_explicit
        if key in checked:
          continue
        checked.add(key)
        if row in source.lost:
          reason, fix = source.lost[row]
          raise source_error(paths[i], scene.material_use.materials[mat], mat, int(source.rows[row]), reason, fix)
        if row in source.writable:
          assert writable is not None
          a, part = source.writable[row]
          if writable.assets[a].initial.generated is not None:
            changing.setdefault(a, {})[row] = part
            continue
          why = f"writable asset {writable.assets[a].asset} is missing its declared generated layer"
        elif row in source.static:
          src = source.static[row]
          if src.box is None or not requires_explicit:
            static[row] = src
            continue
          why = "a baked mesh (PerWorld.object_to_baked) is missing explicit generated"
        else:
          why = "no complete source mesh or generated layer was retained"
        raise source_error(paths[i], scene.material_use.materials[mat], mat, int(source.rows[row]), why, SOURCE_FIX)
    return GeneratedPlan(len(source.rows), static, changing) if static or changing else None

  def pack_static(self) -> tuple[np.ndarray, np.ndarray]:
    """Packs each live static source span once, keyed by its source and texture space."""
    addresses = np.full(self.nmesh, -1, np.int32)
    offsets: dict[tuple[int, int, bytes | None], int] = {}
    chunks = []
    end = 0
    for row, source in self.static.items():
      if not len(source.values):
        continue
      key = source.key()
      if key not in offsets:
        offsets[key] = end
        chunks.append(source.coordinates())
        end += len(source.values)
      addresses[row] = offsets[key]
    return addresses, np.concatenate(chunks) if chunks else np.empty((0, 3), "<f4")


class GeneratedPool:
  """A static prefix and one writable segment per independent asset, on the current stream."""

  def __init__(self, plan: GeneratedPlan, device: wp.Device, capacity: int = 0) -> None:
    """Allocates only this Renderer's reachable rows and points."""
    self.plan, self.device = plan, device
    self.host, static = plan.pack_static()
    self.static = len(static)
    self.static_digest = bake_cache.array_digest(static)
    self.current: dict[int, tuple[int, np.ndarray]] = {}
    self.digests: dict[int, str] = {}
    self.adr = wp.array(self.host, dtype=wp.int32, device=device)
    self.values = wp.empty(self.static + capacity, dtype=wp.vec3, device=device)
    if self.static:
      wp.copy(self.values, wp.array(static, dtype=wp.vec3, device="cpu"), count=self.static)
    self._key()
    bake_cache.register_array(self.adr, bake_cache.array_digest(self.host))

  def resize(self, capacity: int) -> tuple[wp.array, ...]:
    """Returns the displaced generation, to be retired after the current stream finishes."""
    if len(self.values) == self.static + capacity:
      return ()
    previous = self.adr, self.values
    self.adr = wp.array(self.host, dtype=wp.int32, device=self.device)
    self.values = wp.empty(self.static + capacity, dtype=wp.vec3, device=self.device)
    if self.static:
      wp.copy(self.values, previous[1], count=self.static)
    self.current.clear()
    self.digests.clear()
    bake_cache.register_array(self.adr, bake_cache.array_digest(self.host))
    return previous

  def _key(self) -> None:
    """Registers content without reading device memory or hashing an untouched asset again."""
    ordered = tuple((a, self.current[a][0], d) for a, d in sorted(self.digests.items()))
    digest = bake_cache.array_digest(np.frombuffer(repr((self.static_digest, ordered)).encode(), dtype=np.uint8))
    bake_cache.register_array(self.values, digest)

  def write(
    self,
    geometry: Sequence[Geometry],
    lay: Layout,
    dirty: set[int] | None,
    send: Callable[[wp.array, int, np.ndarray], None],
  ) -> tuple[int, int]:
    """Writes changed or moved point spans and addresses, returning their separate byte counts."""
    touched = []
    uploaded = 0
    changed = False
    for a, rows in self.plan.writable.items():
      geo = geometry[a]
      values = geo.generated
      assert values is not None
      offset = self.static + int(lay.generated[a])
      old = self.current.get(a)
      moved = old is None or offset != old[0]
      differs = (
        old is None
        or (dirty is not None and a in dirty)
        or (dirty is None and values is not old[1] and not np.array_equal(values.view("<u4"), old[1].view("<u4")))
      )
      if moved or differs:
        if len(values):
          send(self.values, offset, values)
          uploaded += values.nbytes
        self.digests[a] = bake_cache.array_digest(values) if differs else self.digests[a]
        changed = True
      self.current[a] = offset, values
      for row, part in rows.items():
        adr = offset if len(values) and geo.counts[part] else -1
        if int(self.host[row]) != adr:
          self.host[row] = adr
          touched.append(row)
    if changed:
      self._key()
    if touched:
      start, end = min(touched), max(touched) + 1
      send(self.adr, start, self.host[start:end].copy())
      bake_cache.register_array(self.adr, bake_cache.array_digest(self.host))
      return uploaded, (end - start) * self.host.itemsize
    return uploaded, 0
