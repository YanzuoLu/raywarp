"""The writable meshes of a Renderer (`Renderer.update_meshes`): their slots in the scene's mesh
pools, their BLASes and the tables that address them.

Every sub-slot of every copy of a writable asset (`gpu_scene/writable.py`) is a mesh row whose
segments sit after the static meshes' rows in `Meshes.vert`, `face`, `normal`, `texcoord`,
`color` and the corner tables aligned with `face` (`writable.layout`; its corner rows the identity).
One Renderer holds them (`Meshes.acquire_writer`: a second one fails) and rewrites them in place,
on the device's current stream, before a render and outside a capture:

1. validate the updates (shapes, declared capacities and peaks) before any device write;
2. write the positions and corner values of the changed copies (host copies baked by their rest
   stretch, `writable.bake`);
3. refit the BLAS of a sub-slot whose triangles are unchanged (its positions changed), build
   one with the static BLASes' builder (`tuning.MESH_BVH`, leaf size 2) for a new or emptied
   sub-slot, a changed vertex count, triangle count, triangle or material grouping; an empty
   sub-slot reads a placeholder never hit;
4. repack its private `PackedNodes` (`trace.accel.packed`: they copy the triangles' points);
5. write its local box (empty: a point at its origin) and its rows of the tables at fixed
   addresses: `Meshes.adr` and address columns, the BLAS-id and packed-node tables of every
   `Meshes.bvhs` table (`adopt`), `Meshes.local_boxes`, the instances' own-UV rows, and the
   per-slot `owner` and `active` columns.

An asset swept along strands (`MeshUpdate.strands`) also writes its strand attributes to pools
that hold the strand assets' segments only (`StrandPools`): each copy's vertex rows (tangent and
radius, curve normal, `writable.bake_strands`) and each sub-slot's triangle rows (strand and
segment, in the sub-slot's triangle order), addressed per slot by tables at fixed addresses.

The world BVH refits to the new boxes with the poses (the writable meshes' instances are per world).
A BLAS, packed buffer or array an update replaces lives until the frames enqueued before it end (an
event per update; past one generation pending, the update waits for the oldest).

Capacity. A copy's vertex segment and each sub-slot's face and corner segments hold its asset's
declared capacity (`MeshCapacity`, at least 1); an asset without one starts at its initial size and
grows by 1.5 times (`max(n, ceil(1.5 old))`) when an update exceeds it, the pools then laid out
again (`relayout`: every BLAS over the old pools built again, the Renderer's graphs recorded again).
When the declared segments exceed `budget` bytes the segments are packed every update at their
current sizes in pools sized by the scene's `MeshPeak` (compact mode: a moved sub-slot's BLAS is
built again, the pools stay). An update beyond a declared capacity or peak fails before writing.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp._base.records import record_field
from raywarp._base.types import UV_MESH
from raywarp.core.kernels.abi.rays import RAY_OFFSET_VERTEX
from raywarp.core.pipeline.gpu_scene.writable import (
  BakedPart,
  Change,
  Geometry,
  Layout,
  WritableAsset,
  WritableMeshes,
  bake,
  bake_parts,
  bake_positions,
  bake_strands,
  layout,
)
from raywarp.core.pipeline.platform import bake_cache, tuning
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.shade.materials import octahedral
from raywarp.core.trace.accel import packed as packed_lib
from raywarp.scene.model.mesh_update import CORNER_ATTRIBUTES, MeshPeak, MeshUpdate

if TYPE_CHECKING:
  from raywarp.core.pipeline.gpu_scene.gpu_scene import MaterialUvTables, Meshes, MeshInstances

# Growth of a segment an update outgrows (assets without a declared capacity).
GROWTH: Final = 1.5
# Device bytes per element of each pool row: a vertex (vec3), a triangle and its corner rows
# (face, normal, two UV sets, color: vec3i each), a corner normal (octahedral uint32, its tangent),
# a corner UV (vec2s), a corner color (vec4).
VERT_BYTES: Final = 12
FACE_BYTES: Final = 12 * 5
NORMAL_BYTES: Final = 4 + 4
UV_BYTES: Final = 4
COLOR_BYTES: Final = 16
# Bytes per triangle of a writable BLAS (`tuning.MESH_BVH`, two triangles per leaf: nodes, item
# bounds and indices; 68 measured with cuBQL from 1k to 1M triangles) and of its packed nodes
# (64 bytes per node, one node per triangle, and 48 per triangle), each twice for the generation
# an update replaces while frames read it.
BLAS_BYTES: Final = 2 * 68
PACKED_BYTES: Final = 2 * 112
# Device bytes per row of the strand pools: a vertex's tangent and radius (vec4) and curve normal
# (vec3); a triangle's strand and segment (vec2i).
STRAND_VERT_BYTES: Final = 16 + 12
STRAND_FACE_BYTES: Final = 8
# What an update leaves of an asset it does not name.
_UNCHANGED: Final = Change(points=False, triangles=False, corners=frozenset())
# Bytes per writable slot of the tables (`MeshAdr`, address columns, BLAS id, packed address, box,
# owner and active columns).
SLOT_BYTES: Final = 128


@final
@dataclasses.dataclass(frozen=True, slots=True)
class SlotInfo:
  """One writable sub-slot (`DynamicMeshes.manifest`).

  Attributes:
    asset: its asset; copy: its copy of the asset (0: the asset's own rows).
    material: its material row.
    mesh: its mesh id (-1: not uploaded, no instance shows it).
    owner: the owner the asset was declared with (its id for a scene's assets).
    inverse: (T,) int32 the asset's triangle index of each of the slot's triangles.
  """

  asset: int
  copy: int
  material: int
  mesh: int
  owner: int
  inverse: np.ndarray


@final
@dataclasses.dataclass(frozen=True, slots=True)
class Manifest:
  """The writable slots as the last update left them.

  Attributes:
    version: bumped by every update.
    slots: the sub-slots, in their table order (`DynamicMeshes.owner` / `active` rows).
  """

  version: int
  slots: tuple[SlotInfo, ...]


@final
@dataclasses.dataclass(slots=True, eq=False)
class StrandPools:
  """The strand attributes of the writable meshes swept along strands, on the device.

  Attributes:
    segment: (F,) vec2i each triangle's strand and segment, at the slot's `face_adr` + its
      triangle index in the slot.
    tangent_radius: (V,) vec4 each vertex's curve tangent and cross-section radius, at the slot's
      `vert_adr` + its vertex index (the slot's triangles' indices).
    axis: (V,) vec3 each vertex's curve normal, addressed like `tangent_radius`.
    face_adr, vert_adr: (S,) int32 each sub-slot's first rows (-1: a slot without strand
      attributes; `DynamicMeshes.owner` order), at fixed addresses.
  """

  segment: wp.array
  tangent_radius: wp.array
  axis: wp.array
  face_adr: wp.array
  vert_adr: wp.array


@final
@dataclasses.dataclass(slots=True, eq=False)
class _Copy:
  """A copy of an asset (its `index`-th): its rest stretch, sub-slots and current vertex count."""

  asset: int
  index: int
  shape: np.ndarray
  slots: list[int]
  nvert: int = -1


@final
@dataclasses.dataclass(slots=True, eq=False)
class _Slot:
  """A sub-slot: its mesh row, current triangles, BLAS and packed nodes."""

  copy: int
  part: int
  row: int
  material: int
  owner: int
  triangles: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros((0, 3), np.int32))
  inverse: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, np.int32))
  mesh: wp.Mesh | None = None
  packed: packed_lib.PackedNodes | None = None
  generation: int = 0
  uv_range: np.ndarray = dataclasses.field(default_factory=lambda: np.asarray(octahedral.DEFAULT_UV_RANGE, np.float32))
  uv1_range: np.ndarray = dataclasses.field(default_factory=lambda: np.asarray(octahedral.DEFAULT_UV_RANGE, np.float32))


@final
class _Mirror:
  """A device table and its host copy: rows written on the host, sent as one copy per flush."""

  def __init__(self, array: wp.array) -> None:
    """Copies `array` to the host."""
    self.array = array
    self.host = host_copy(array).copy()
    self._lo, self._hi = len(self.host), 0

  def touch(self, row: int) -> None:
    """Marks `row` written."""
    self._lo, self._hi = min(self._lo, row), max(self._hi, row + 1)

  def flush(self) -> int:
    """Sends the rows written since the last flush (one span); returns its bytes."""
    sent = 0
    if self._hi > self._lo:
      rows = self.host[self._lo : self._hi]
      wp.copy(self.array, wp.array(rows, dtype=self.array.dtype, device="cpu"), dest_offset=self._lo, count=self._hi - self._lo)
      sent = rows.nbytes
    self._lo, self._hi = len(self.host), 0
    return sent


def _head(array: wp.array, rows: int) -> np.ndarray:
  """Host copy of the first `rows` rows of `array` (Warp does not slice an empty range: none,
  an empty host array)."""
  return host_copy(array[:rows]) if rows else np.zeros(0)


def _write(dest: wp.array, offset: int, values: np.ndarray) -> int:
  """Writes host `values` (rows of `dest`'s dtype) at row `offset` of `dest`; returns the bytes."""
  if not len(values):
    return 0
  wp.copy(dest, wp.array(np.ascontiguousarray(values), dtype=dest.dtype, device="cpu"), dest_offset=offset, count=len(values))
  return values.nbytes


@final
class DynamicMeshes:
  """The writable meshes of one Renderer (the module docstring).

  Attributes:
    meshes: the scene's meshes; declared: their declaration (`Meshes.writable`).
    owner: (S,) int32 the owner of each sub-slot; active: (S,) int32 1 for a sub-slot with
      triangles (device tables at fixed addresses, `manifest` order).
    strands: the strand attributes' pools (None: no asset carries them).
    mode: "fixed" (declared capacities), "grow" (an asset without one) or "compact" (`MeshPeak`).
    version: bumped by every update.
  """

  def __init__(
    self,
    meshes: Meshes,
    *,
    mesh_instances: MeshInstances,
    material_uv: MaterialUvTables | None,
    instance_mesh: np.ndarray,
    budget: int | None,
    peak: MeshPeak | None,
  ) -> None:
    """Takes the scene's writable meshes (`Meshes.acquire_writer`) and writes their initial
    geometry (`WritableMeshes.assets`), its BLASes and packed nodes. `instance_mesh`: (n,) the
    mesh of each instance (their own UV rows follow the slots).

    Raises:
      ValueError: when another Renderer holds them, or the declared segments exceed `budget`
        without a `peak` or with one whose pools exceed it too (the bytes needed and available,
        and the peak).
    """
    if meshes.writable is None:
      raise ValueError("DynamicMeshes: the scene has no writable meshes")
    self.meshes = meshes
    self.declared: WritableMeshes = meshes.writable
    self.device = meshes.vert.device
    self.budget = budget
    self.peak = peak
    self.version = 0
    self._copies: list[_Copy] = []
    self._slots: list[_Slot] = []
    self._geometry: list[Geometry] = []
    assets = self.declared.assets
    for a, asset in enumerate(assets):
      self._geometry.append(Geometry.of(asset.initial, asset.materials))
      for c, copy in enumerate(asset.copies):
        q = len(self._copies)
        self._copies.append(_Copy(asset=a, index=c, shape=copy.shape, slots=[]))
        for j, (row, material) in enumerate(zip(copy.rows, asset.materials, strict=True)):
          self._copies[q].slots.append(len(self._slots))
          self._slots.append(_Slot(copy=q, part=j, row=row, material=material, owner=asset.owner))
    self._instance_mesh = np.asarray(instance_mesh)
    vcap, fcap = self.declared.slot_sizes()
    self._layout = layout(assets, vcap, fcap, self.declared.tail)
    self.mode = "grow" if any(asset.capacity is None for asset in assets) else "fixed"
    if self.mode == "fixed" and budget is not None and (need := self.bytes_of(self._layout)) > budget:
      self._compact_or_fail(need, budget)
    self._placeholder = wp.Mesh(
      points=wp.zeros(3, dtype=wp.vec3, device=self.device),
      indices=wp.array([0, 1, 2], dtype=wp.int32, device=self.device),
      bvh_constructor=tuning.MESH_BVH,
      bvh_leaf_size=2,
    )
    self._pending: list[tuple[wp.Event | None, list[object]]] = []
    self._retired: list[object] = []
    self._ids: list[_Mirror] = []
    self._addresses: list[_Mirror] = []
    self._mesh_instances = mesh_instances
    self._material_uv = material_uv
    self._tangents: wp.array | None = None
    self._floors: tuple[_Mirror, np.ndarray] | None = None
    # Counts of the work done since the registry was made (`stats`).
    self.stats = dict.fromkeys(("updates", "refits", "builds", "relayouts", "upload_bytes"), 0)
    self.owner = wp.array(np.array([s.owner for s in self._slots] or [0], np.int32), dtype=wp.int32, device=self.device)
    self.active = wp.zeros(max(len(self._slots), 1), dtype=wp.int32, device=self.device)
    self.strands: StrandPools | None = None
    if any(asset.strands for asset in assets):
      nslot = max(len(self._slots), 1)
      vert_rows, face_rows = self._strand_rows(self._layout)
      self.strands = StrandPools(
        segment=_alloc("strand_segment", face_rows, self.device),
        tangent_radius=_alloc("strand_tangent_radius", vert_rows, self.device),
        axis=_alloc("strand_axis", vert_rows, self.device),
        face_adr=wp.full(nslot, -1, dtype=wp.int32, device=self.device),
        vert_adr=wp.full(nslot, -1, dtype=wp.int32, device=self.device),
      )
    self._mirror_tables()
    # Instances with their own UVs on a slot: their rows follow its segments (`_write_rows`).
    texcoord = record_field(self._instances.host, "texcoord")
    self._own = {
      s.row: [
        (int(i), bool(texcoord[i, 1] >= self.nface))
        for i in np.flatnonzero(self._instance_mesh == s.row)
        if texcoord[i, 0] != UV_MESH
      ]
      for s in self._slots
      if s.row >= 0
    }
    meshes.acquire_writer(self)
    try:
      if self.mode == "compact":
        self._relayout(self._compact_layout(self._geometry))
      else:
        self._write_all()
    except BaseException:
      meshes.release_writer(self)
      raise

  def _mirror_tables(self) -> None:
    """Host copies of the tables the slots' rows live in (after a relayout too)."""
    meshes = self.meshes
    centre, half = meshes.local_boxes()
    self._centre, self._half = _Mirror(centre), _Mirror(half)
    self._adr = _Mirror(meshes.adr)
    self._columns = {
      name: _Mirror(getattr(meshes, name)) for name in ("vertadr", "faceadr", "normaladr", "texcoord_adr", "coloradr")
    }
    self._instances = _Mirror(self._mesh_instances.table)
    self._second = None if self._material_uv is None else _Mirror(self._material_uv.mesh_second)
    self._active = _Mirror(self.active)
    self._strand_adr = None if self.strands is None else (_Mirror(self.strands.face_adr), _Mirror(self.strands.vert_adr))

  @property
  def nface(self) -> int:
    """Rows of the face pool (the second UV set's corner rows start there)."""
    return self.meshes.face.shape[0]

  # Budget ----------------------------------------------------------------------------------------

  def bytes_of(self, lay: Layout) -> int:
    """Device bytes of the writable segments of `lay`, their BLASes, packed nodes, strand rows and
    tables."""
    corners = {name: int(3 * lay.fcap[lay.corner[name] >= 0].sum()) for name, _ in CORNER_ATTRIBUTES}
    return self._bytes(int(lay.vcap.sum()), int(lay.fcap.sum()), corners, strands=self._strand_rows(lay))

  def _bytes(self, nvert: int, ntri: int, corners: dict[str, int], *, strands: tuple[int, int]) -> int:
    """Device bytes of `nvert` vertices, `ntri` triangles, `corners` values per attribute and
    `strands` (vertex, triangle) rows of the strand pools."""
    return (
      nvert * VERT_BYTES
      + ntri * (FACE_BYTES + BLAS_BYTES + PACKED_BYTES)
      + corners["normals"] * NORMAL_BYTES
      + (corners["uv0"] + corners["uv1"]) * UV_BYTES
      + corners["colors"] * COLOR_BYTES
      + strands[0] * STRAND_VERT_BYTES
      + strands[1] * STRAND_FACE_BYTES
      + len(self._slots) * SLOT_BYTES
    )

  def _peak_bytes(self, peak: MeshPeak) -> int:
    """Device bytes of compact pools sized by `peak`."""
    corners = {"normals": peak.normal_corners, "uv0": peak.uv0_corners, "uv1": peak.uv1_corners, "colors": peak.color_corners}
    return self._bytes(peak.vertices, peak.triangles, corners, strands=self._peak_strand_rows(peak))

  def _strand_rows(self, lay: Layout) -> tuple[int, int]:
    """(vertex, triangle) rows of the strand pools for `lay`'s segments."""
    return lay.size["strand_vert"], lay.size["strand_face"]

  def _peak_strand_rows(self, peak: MeshPeak) -> tuple[int, int]:
    """(vertex, triangle) rows of compact strand pools: `peak`'s vertices and triangles, which
    bound the strand assets' share (none without strand assets)."""
    if not any(asset.strands for asset in self.declared.assets):
      return 0, 0
    return peak.vertices, peak.triangles

  def _compact_or_fail(self, need: int, budget: int) -> None:
    """Switches to compact mode, or fails reporting the bytes (the module docstring)."""
    if self.peak is None:
      raise ValueError(
        f"writable meshes: their declared capacities need {need} bytes, the budget is {budget} "
        "(dynamic_mesh_budget_bytes): pass the scene's dynamic_mesh_peak (MeshPeak) to pack them"
      )
    compact = self._peak_bytes(self.peak)
    if compact > budget:
      raise ValueError(
        f"writable meshes: their declared capacities need {need} bytes and compact pools for {self.peak} "
        f"{compact} bytes, the budget is {budget} (dynamic_mesh_budget_bytes)"
      )
    self.mode = "compact"

  def _peak_of(self, geometry: Sequence[Geometry]) -> dict[str, int]:
    """The `MeshPeak` fields of `geometry` (one instant: every copy counted)."""
    out = dict.fromkeys(("vertices", "triangles", "normal_corners", "uv0_corners", "uv1_corners", "color_corners"), 0)
    for copy in self._copies:
      geo = geometry[copy.asset]
      out["vertices"] += geo.nvert
      out["triangles"] += geo.ntri
      for name in self.declared.assets[copy.asset].attributes:
        out[f"{name.removesuffix('s')}_corners"] += 3 * geo.ntri
    return out

  # Layouts ----------------------------------------------------------------------------------------

  def _compact_layout(self, geometry: Sequence[Geometry]) -> Layout:
    """Segments at the current sizes, packed (compact mode)."""
    vcap = [geometry[c.asset].nvert for c in self._copies]
    fcap = [geometry[self._copies[s.copy].asset].counts[s.part] for s in self._slots]
    return layout(self.declared.assets, vcap, fcap, self.declared.tail)

  def _grown_layout(self, geometry: Sequence[Geometry], frame: int, sample: int) -> Layout | None:
    """The layout with every outgrown segment grown (`GROWTH`), or without any room to spare
    when that exceeds the budget; None when every segment holds `geometry`.

    Raises:
      ValueError: when the geometry itself exceeds the budget.
    """
    lay = self._layout
    vcap, fcap = lay.vcap.copy(), lay.fcap.copy()
    for q, copy in enumerate(self._copies):
      if (n := geometry[copy.asset].nvert) > vcap[q]:
        vcap[q] = max(n, math.ceil(GROWTH * vcap[q]))
    for k, slot in enumerate(self._slots):
      if (n := geometry[self._copies[slot.copy].asset].counts[slot.part]) > fcap[k]:
        fcap[k] = max(n, math.ceil(GROWTH * fcap[k]))
    if np.array_equal(vcap, lay.vcap) and np.array_equal(fcap, lay.fcap):
      return None
    grown = layout(self.declared.assets, vcap.tolist(), fcap.tolist(), self.declared.tail)
    if self.budget is None or self.bytes_of(grown) <= self.budget:
      return grown
    tight = self._compact_layout(geometry)
    tight = layout(
      self.declared.assets, np.maximum(tight.vcap, 1).tolist(), np.maximum(tight.fcap, 1).tolist(), self.declared.tail
    )
    if (need := self.bytes_of(tight)) > self.budget:
      raise ValueError(
        f"update_meshes: frame {frame}, sample {sample}: the writable meshes need {need} bytes, the budget is "
        f"{self.budget} (dynamic_mesh_budget_bytes)"
      )
    return tight

  # Lease and lifetime ----------------------------------------------------------------------------

  def _send(self, dest: wp.array, offset: int, values: np.ndarray) -> None:
    """Writes host `values` at row `offset` of `dest` (counted in `stats`)."""
    self.stats["upload_bytes"] += _write(dest, offset, values)

  def close(self) -> None:
    """Ends the hold on the writable meshes (`Meshes.release_writer`) after the enqueued frames."""
    wp.synchronize_device(self.device)
    self._pending.clear()
    self.meshes.release_writer(self)

  # Tables ----------------------------------------------------------------------------------------

  def adopt(self, ids: wp.array) -> None:
    """Takes a BLAS-id table of `Meshes.bvhs`: writes the writable rows' BLAS ids into it and
    registers its packed nodes (`packed.packed_nodes`): the static rows' packed once, the
    writable rows' those of their slots, rewritten by every update."""
    table = _Mirror(ids)
    static = table.host.copy()
    static[[s.row for s in self._slots if s.row >= 0]] = 0
    packed = packed_lib.PackedNodes(wp.array(static, dtype=wp.uint64, device=self.device), meshes=True)
    packed_lib.adopt(ids, packed.addresses, packed.halves)
    addresses = _Mirror(packed.addresses)
    self._ids.append(table)
    self._addresses.append(addresses)
    for k, slot in enumerate(self._slots):
      if slot.row >= 0:
        self._bind(k)
    table.flush()
    addresses.flush()

  def _bind(self, k: int) -> None:
    """Writes slot k's BLAS id and packed address into every adopted table (host copies)."""
    slot = self._slots[k]
    mesh = slot.mesh if slot.mesh is not None else self._placeholder
    address = 0 if slot.packed is None else int(slot.packed.host_addresses[0])
    for table in self._ids:
      table.host[slot.row] = mesh.id
      table.touch(slot.row)
    for table in self._addresses:
      table.host[slot.row] = address
      table.touch(slot.row)

  def bind_tangents(self, tangents: wp.array) -> wp.array:
    """The vertex-tangent table of the layered lobes (`LayerTables.mesh_tangent`, addressed like the
    normals) every update writes the writable rows of: `tangents`, or a copy of its static rows
    sized for the normal pool after a relayout."""
    if tangents is self._tangents:
      return tangents
    rows = self.meshes.normal.shape[0]
    if tangents.shape[0] != rows:
      sized = wp.zeros(rows, dtype=wp.uint32, device=self.device)
      self._send(sized, 0, _head(tangents, self.declared.tail["normal"]))
      tangents = sized
    self._tangents = tangents
    for q, copy in enumerate(self._copies):
      self._write_tangents(q, *bake(self._geometry[copy.asset], copy.shape))
    return tangents

  def current_updates(self) -> list[MeshUpdate]:
    """Each asset's current geometry as a complete update (`Renderer.register_mesh`)."""
    return [
      geo.as_update(asset.asset, asset.materials) for asset, geo in zip(self.declared.assets, self._geometry, strict=True)
    ]

  def bind_ray_floor(self, ray_floor: wp.array, scale: np.ndarray) -> None:
    """Takes the instances' ray-offset floors (`RendererTables.ray_floor`, `rays.ray_floors`):
    every update writes those of the writable meshes' instances (`scale`: (n,) their poses' uniform
    scales) for their copies' current largest vertex magnitude."""
    self._floors = (_Mirror(ray_floor), np.asarray(scale, np.float64))
    for q in range(len(self._copies)):
      self._write_floors(q, bake_positions(self._geometry[self._copies[q].asset], self._copies[q].shape))
    self._floors[0].flush()

  def _write_floors(self, q: int, positions: np.ndarray) -> None:
    """Writes the ray-offset floors of copy q's instances (host copy)."""
    if self._floors is None:
      return
    table, scale = self._floors
    radius = float(np.sqrt((positions.astype(np.float64) ** 2).sum(axis=1).max())) if len(positions) else 0.0
    scene = float(table.host[-1])
    for k in self._copies[q].slots:
      for i in np.flatnonzero(self._instance_mesh == self._slots[k].row).tolist() if self._slots[k].row >= 0 else ():
        table.host[i] = max(RAY_OFFSET_VERTEX * radius * float(scale[i]), scene)
        table.touch(i)

  def manifest(self) -> Manifest:
    """The sub-slots as the last update left them."""
    assets = self.declared.assets
    return Manifest(
      self.version,
      tuple(
        SlotInfo(
          asset=assets[self._copies[s.copy].asset].asset,
          copy=self._copies[s.copy].index,
          material=s.material,
          mesh=s.row,
          owner=s.owner,
          inverse=s.inverse.copy(),
        )
        for s in self._slots
      ),
    )

  # Updates ---------------------------------------------------------------------------------------

  def update(self, updates: Sequence[MeshUpdate], *, frame: int, sample: int) -> tuple[bool, bool]:
    """Rewrites the assets of `updates` (one each); returns (whether the pools were allocated
    again: the Renderer's structures and graphs read them, built again; whether any geometry
    changed).

    Raises:
      TypeError: for an update that is not a `MeshUpdate`.
      ValueError: for an asset not declared or given twice, an invalid update (`Geometry.updated`),
        or one beyond its asset's declared capacity or the declared peak (frame, sample, field,
        declared and actual value), before any write.
    """
    index = {asset.asset: a for a, asset in enumerate(self.declared.assets)}
    geometry = list(self._geometry)
    changes: dict[int, Change] = {}
    for update in updates:
      if not isinstance(update, MeshUpdate):
        raise TypeError(f"update_meshes: MeshUpdate expected, got {type(update).__name__}")
      a = index.get(update.asset)
      if a is None:
        raise ValueError(
          f"update_meshes: asset {update.asset} is not a writable mesh of the scene (Renderer.register_mesh adds one)"
        )
      if a in changes:
        raise ValueError(f"update_meshes: asset {update.asset} given twice in one call")
      asset = self.declared.assets[a]
      geometry[a], changes[a] = geometry[a].updated(update, asset.materials, asset.attributes)
      self._check_capacity(asset, geometry[a], frame, sample)
    if self.mode == "compact":
      self._check_peak(geometry, frame, sample)
      lay: Layout | None = self._compact_layout(geometry)
    elif self.mode == "grow":
      lay = self._grown_layout(geometry, frame, sample)
    else:
      lay = None
    self._geometry = geometry
    self.version += 1
    dirty = any(c.points or c.triangles or c.corners for c in changes.values())
    if lay is not None and self.mode == "grow":
      self._relayout(lay)
      return True, True
    self._collect()
    moved: set[int] = set()
    vmoved: set[int] = set()
    if lay is not None:
      vmoved = {
        q
        for q in range(len(self._copies))
        if lay.vert[q] != self._layout.vert[q] or lay.strand_vert[q] != self._layout.strand_vert[q]
      }
      moved = {
        k
        for k in range(len(self._slots))
        if lay.face[k] != self._layout.face[k]
        or lay.strand_face[k] != self._layout.strand_face[k]
        or any(lay.corner[n][k] != self._layout.corner[n][k] for n, _ in CORNER_ATTRIBUTES)
      }
      self._layout = lay
    built: list[int] = []
    for q, copy in enumerate(self._copies):
      if copy.asset in changes or q in vmoved or moved.intersection(copy.slots):
        built += self._write_copy(q, changes.get(copy.asset, _UNCHANGED), moved=moved, vert_moved=q in vmoved)
    self._finish(built)
    return False, dirty

  def _check_capacity(self, asset: WritableAsset, geo: Geometry, frame: int, sample: int) -> None:
    """Fails for `geo` beyond the asset's declared capacity."""
    cap = asset.capacity
    if cap is None:
      return
    fields = [("vertices", cap.vertices, geo.nvert)]
    fields += [(f"triangles of material {m}", n, t) for m, n, t in zip(asset.materials, cap.triangles, geo.counts, strict=True)]
    for name, declared, actual in fields:
      if actual > declared:
        raise ValueError(
          f"update_meshes: frame {frame}, sample {sample}: asset {asset.asset} {name}: declared capacity {declared}, "
          f"the update gives {actual}"
        )

  def _check_peak(self, geometry: Sequence[Geometry], frame: int, sample: int) -> None:
    """Fails for `geometry` beyond the declared peak (compact mode)."""
    if self.peak is None:
      return
    for name, actual in self._peak_of(geometry).items():
      declared = getattr(self.peak, name)
      if actual > declared:
        raise ValueError(
          f"update_meshes: frame {frame}, sample {sample}: MeshPeak.{name}: declared {declared}, the writable "
          f"meshes hold {actual}"
        )

  # Writes ----------------------------------------------------------------------------------------

  def _write_all(self) -> None:
    """Writes every slot (its segments, identity corner rows, BLAS, packed nodes, table rows)."""
    self._collect()
    every = set(range(len(self._slots)))
    built: list[int] = []
    for q in range(len(self._copies)):
      built += self._write_copy(q, None, moved=every, vert_moved=True)
    self._finish(built)

  def _write_copy(self, q: int, change: Change | None, *, moved: set[int], vert_moved: bool) -> list[int]:
    """Writes copy q of its asset's current geometry (`change` None: everything; `moved`: slots to
    write whole, their segments placed again); returns the slots whose BLAS was built (their
    packed nodes follow in `_finish`)."""
    copy = self._copies[q]
    geo = self._geometry[copy.asset]
    asset = self.declared.assets[copy.asset]
    lay = self._layout
    meshes = self.meshes
    positions = bake_positions(geo, copy.shape)
    vb = int(lay.vert[q])
    if change is None or change.points or vert_moved:
      self._send(meshes.vert, vb, positions)
    resized = len(positions) != copy.nvert
    copy.nvert = len(positions)
    singular = abs(np.linalg.det(copy.shape)) <= 1.0e-30
    whole_copy = change is None or bool(moved.intersection(copy.slots))
    rewritten = whole_copy or change.points or change.corners & {"normals", "uv0"}
    tangents = self._tangents is not None and bool(rewritten)
    # The sub-slots' triangles and corner values, baked when written (moving points alone keeps
    # them, but for a singular stretch's normals and the tangents).
    renormal = change is not None and change.points and singular and "normals" in asset.attributes
    parts = (
      bake_parts(geo, copy.shape, positions)
      if whole_copy or change.triangles or change.corners or renormal or tangents
      else None
    )
    box = (positions.min(axis=0), positions.max(axis=0)) if len(positions) else None
    order, ends = geo.order(), np.cumsum(geo.counts)
    strand_rows = asset.strands and (change is None or whole_copy or vert_moved or change.strands)
    segments = self._write_strand_vertices(q, geo) if strand_rows else None
    built: list[int] = []
    for j, k in enumerate(copy.slots):
      slot = self._slots[k]
      if slot.row < 0:
        continue
      triangles = slot.triangles if parts is None else parts[j].triangles
      fb, t = int(lay.face[k]), len(triangles)
      whole = change is None or k in moved
      new_triangles = whole or (change.triangles and not np.array_equal(triangles, slot.triangles))
      if new_triangles:
        self._send(meshes.face, fb, triangles)
        slot.triangles = triangles
      if change is None or change.triangles:
        slot.inverse = order[ends[j] - t : ends[j]].astype(np.int32)
      if k in moved:
        self._write_corner_rows(k)
      for name, _ in CORNER_ATTRIBUTES:
        if name in asset.attributes and (whole or name in change.corners or (name == "normals" and renormal)):
          self._write_corners(k, name, parts[j].corners[name])  # type: ignore[index]
      if segments is not None and (whole or change.strands or change.triangles):
        self._send(self.strands.segment, int(lay.strand_face[k]), segments[j])  # type: ignore[union-attr]
      rebuild = new_triangles or resized or vert_moved or slot.mesh is None
      if self._blas(k, vb, len(positions), t, rebuild=rebuild, refit=change is not None and change.points):
        built.append(k)
      if whole or vert_moved or change.points or change.triangles or change.corners or change.strands:
        self._write_rows(k, positions, triangles, box)
    if tangents:
      self._write_tangents(q, positions, parts)  # type: ignore[arg-type]
    if change is None or change.points:
      self._write_floors(q, positions)
    return built

  def _write_strand_vertices(self, q: int, geo: Geometry) -> list[np.ndarray]:
    """Writes copy q's strand vertex rows (`writable.bake_strands`); returns its sub-slots' strand
    and segment rows."""
    tangent_radius, axis, segments = bake_strands(geo, self._copies[q].shape)
    base = int(self._layout.strand_vert[q])
    pools = self.strands
    if pools is None or base < 0:
      raise RuntimeError("_write_strand_vertices: a copy without strand rows")
    self._send(pools.tangent_radius, base, tangent_radius)
    self._send(pools.axis, base, axis)
    return segments

  def _blas(self, k: int, vb: int, nvert: int, ntri: int, *, rebuild: bool, refit: bool) -> bool:
    """Builds (`rebuild`) or refits (`refit`) slot k's BLAS over its `ntri` triangles and its copy's
    `nvert` vertices from `vb`; none (the placeholder) without triangles. Returns whether it built
    one (its packed nodes follow in `_finish`; a refit repacks them now)."""
    slot = self._slots[k]
    old = (slot.mesh, slot.packed)
    built = False
    if ntri == 0 or nvert == 0:
      slot.mesh, slot.packed = None, None
    elif rebuild:
      fb = int(self._layout.face[k])
      tris = self.meshes.face[fb : fb + ntri]
      slot.mesh = wp.Mesh(
        points=self.meshes.vert[vb : vb + nvert],
        indices=wp.array(ptr=tris.ptr, dtype=wp.int32, shape=(3 * ntri,), device=self.device),
        bvh_constructor=tuning.MESH_BVH,
        bvh_leaf_size=2,
      )
      slot.packed = None
      built = True
    elif refit and slot.mesh is not None:
      slot.mesh.refit()
      self.stats["refits"] += 1
      if slot.packed is not None:
        slot.packed.refresh()
    if slot.mesh is not old[0]:
      slot.generation += 1
      self._retired.extend(o for o in old if o is not None)
    return built

  def _write_corner_rows(self, k: int) -> None:
    """Writes slot k's identity corner rows (`writable.layout`) in every corner table."""
    meshes, lay = self.meshes, self._layout
    fb, cap = int(lay.face[k]), int(lay.fcap[k])
    rows = np.arange(3 * cap, dtype=np.int32).reshape(cap, 3)
    for name, table in (("normals", meshes.facenormal), ("uv0", meshes.facetexcoord), ("colors", meshes.facecolor)):
      if lay.corner[name][k] >= 0:
        self._send(table, fb, rows)
    if lay.corner["uv1"][k] >= 0 and self.declared.second_set:
      self._send(meshes.facetexcoord, self.nface + fb, rows)

  def _write_corners(self, k: int, name: str, values: np.ndarray) -> None:
    """Writes slot k's corner values of attribute `name` ((T, 3, width) float32)."""
    meshes, slot = self.meshes, self._slots[k]
    base = int(self._layout.corner[name][k])
    flat = values.reshape(-1, values.shape[-1])
    if name == "normals":
      self._send(meshes.normal, base, octahedral.pack_normals_host(flat))
    elif name == "colors":
      self._send(meshes.color, base, flat)
    elif len(flat):
      packed, ranges = octahedral.pack_uvs_host(flat, [(0, len(flat))])
      self._send(meshes.texcoord, base, packed)
      if name == "uv0":
        slot.uv_range = ranges[0]
      else:
        slot.uv1_range = ranges[0]

  def _write_tangents(self, q: int, positions: np.ndarray, parts: Sequence[BakedPart]) -> None:
    """Writes copy q's corner tangents (`writable.corner_tangents`; `positions` and `parts`: its
    baked geometry) where its sub-slots carry normals and first-set UVs."""
    if self._tangents is None:
      return
    for k, part in zip(self._copies[q].slots, parts, strict=True):
      base = int(self._layout.corner["normals"][k])
      if base >= 0 and self._slots[k].row >= 0 and "uv0" in part.corners:
        self._send(self._tangents, base, octahedral.pack_tangents_host(corner_tangents(positions, part)))

  def _write_rows(
    self, k: int, positions: np.ndarray, triangles: np.ndarray, box: tuple[np.ndarray, np.ndarray] | None
  ) -> None:
    """Writes slot k's rows of the host tables: addresses, UV ranges, box (`box`: its copy's
    vertices' bounds, as a static mesh part is bounded by all its points; without triangles a
    point at the origin), own-UV rows, active."""
    slot, lay = self._slots[k], self._layout
    row = slot.row
    vb, fb = int(lay.vert[slot.copy]), int(lay.face[k])
    corner = {name: int(lay.corner[name][k]) for name, _ in CORNER_ATTRIBUTES}
    adr = self._adr.host
    for field, value in (
      ("vert", vb),
      ("face", fb),
      ("normal", corner["normals"]),
      ("color", corner["colors"]),
      ("texcoord", corner["uv0"]),
    ):
      record_field(adr, field)[row] = value
    record_field(adr, "uv_range")[row] = slot.uv_range
    record_field(adr, "uv1_range")[row] = slot.uv1_range
    self._adr.touch(row)
    for name, value in (
      ("vertadr", vb),
      ("faceadr", fb),
      ("normaladr", corner["normals"]),
      ("texcoord_adr", corner["uv0"]),
      ("coloradr", corner["colors"]),
    ):
      self._columns[name].host[row] = value
      self._columns[name].touch(row)
    if len(triangles) and box is not None:
      lo, hi = box
    else:
      lo = hi = np.zeros(3, np.float32)
    self._centre.host[row], self._half.host[row] = 0.5 * (lo + hi), 0.5 * (hi - lo)
    self._centre.touch(row)
    self._half.touch(row)
    nface = self.nface
    texcoord = record_field(self._instances.host, "texcoord")
    for i, second in self._own.get(row, ()):
      texcoord[i] = (corner["uv1"], nface + fb) if second else (corner["uv0"], fb)
      self._instances.touch(i)
    if self._second is not None:
      self._second.host[row] = (corner["uv1"] if corner["uv1"] >= 0 else UV_MESH, nface + fb)
      self._second.touch(row)
    self._active.host[k] = int(len(triangles) > 0)
    self._active.touch(k)
    if self._strand_adr is not None:
      face_adr, vert_adr = self._strand_adr
      face_adr.host[k], vert_adr.host[k] = int(lay.strand_face[k]), int(lay.strand_vert[slot.copy])
      face_adr.touch(k)
      vert_adr.touch(k)
    self.meshes.points[row] = positions
    self.meshes.faces[row] = triangles

  def _finish(self, built: list[int]) -> None:
    """Packs the BLASes built by this update (one metadata pass), binds every slot's BLAS and
    packed nodes in the adopted tables, sends the host tables and retires the replaced objects."""
    if built:
      ids = wp.array(np.array([self._slots[k].mesh.id for k in built], np.uint64), dtype=wp.uint64, device=self.device)  # type: ignore[union-attr]
      meta = packed_lib.mesh_meta(ids)
      for n, k in enumerate(built):
        one = wp.array([self._slots[k].mesh.id], dtype=wp.uint64, device=self.device)  # type: ignore[union-attr]
        self._slots[k].packed = packed_lib.PackedNodes(one, meshes=True, meta=meta[n : n + 1])
    for k, slot in enumerate(self._slots):
      if slot.row >= 0:
        self._bind(k)
    mirrors = [
      *self._ids,
      *self._addresses,
      self._adr,
      *self._columns.values(),
      self._centre,
      self._half,
      self._instances,
      self._active,
    ]
    if self._second is not None:
      mirrors.append(self._second)
    if self._floors is not None:
      mirrors.append(self._floors[0])
    if self._strand_adr is not None:
      mirrors.extend(self._strand_adr)
    for mirror in mirrors:
      self.stats["upload_bytes"] += mirror.flush()
    self.stats["builds"] += len(built)
    self.stats["updates"] += 1
    self._retire()

  # Retirement ------------------------------------------------------------------------------------

  def _collect(self) -> None:
    """Frees the generations whose frames ended; past one pending, waits for the oldest."""
    while self._pending and (self._pending[0][0] is None or self._pending[0][0].is_complete):
      self._pending.pop(0)
    while len(self._pending) > 1:
      event = self._pending[0][0]
      if event is not None:
        wp.synchronize_event(event)
      self._pending.pop(0)

  def _retire(self) -> None:
    """Keeps the objects this update replaced until the frames enqueued before it end."""
    if not self._retired:
      return
    event = wp.record_event() if self.device.is_cuda else None
    self._pending.append((event, self._retired))
    self._retired = []

  # Relayout --------------------------------------------------------------------------------------

  def _relayout(self, lay: Layout) -> None:
    """Allocates the pools again for `lay`: waits for the enqueued frames, keeps the static rows
    on the host, frees every BLAS over the old pools (the static ones `Meshes.bvhs` builds again)
    and the old pools, allocates the new ones, writes the static rows back and every slot. The
    tables keep their addresses; the static second-UV-set corner rows move with the face pool."""
    meshes = self.meshes
    tail = self.declared.tail
    self.stats["relayouts"] += 1
    wp.synchronize_device(self.device)
    self._pending.clear()
    self._retired.clear()
    for slot in self._slots:
      slot.mesh = slot.packed = None
    self._ids.clear()
    self._addresses.clear()
    meshes.drop_bvhs()
    second = self.declared.second_set
    nface_old = self.nface
    size = dict(lay.size)
    if self.mode == "compact" and self.peak is not None:
      size = {
        "vert": tail["vert"] + self.peak.vertices,
        "face": tail["face"] + self.peak.triangles,
        "normal": tail["normal"] + self.peak.normal_corners,
        "uv": tail["uv"] + self.peak.uv0_corners + self.peak.uv1_corners,
        "color": tail["color"] + self.peak.color_corners,
      }
    pools = {
      "vert": (tail["vert"], size["vert"]),
      "face": (tail["face"], size["face"]),
      "facenormal": (tail["face"], size["face"]),
      "facecolor": (tail["face"], size["face"]),
      "normal": (tail["normal"], size["normal"] + 1),
      "texcoord": (tail["uv"], size["uv"] + 1),
      "color": (tail["color"], size["color"] + 1 if meshes.color.shape[0] > 1 else 1),
    }
    heads = {name: _head(getattr(meshes, name), keep) for name, (keep, _) in pools.items()}
    heads["facetexcoord"] = host_copy(meshes.facetexcoord)
    digests = {name: bake_cache.registered(getattr(meshes, name)) for name in (*pools, "facetexcoord")}
    for name, (_, rows) in pools.items():
      array = getattr(meshes, name)
      setattr(meshes, name, None)
      del array
      new = _alloc(name, rows, self.device)
      self._send(new, 0, heads[name])
      setattr(meshes, name, new)
    rows = size["face"] * (2 if second else 1)
    facetexcoord = _alloc("facetexcoord", rows, self.device)
    self._send(facetexcoord, 0, heads["facetexcoord"][: tail["face"]])
    if second:
      self._send(facetexcoord, size["face"], heads["facetexcoord"][nface_old : nface_old + tail["face"]])
    meshes.facetexcoord = facetexcoord
    for name, digest in digests.items():
      if digest is not None:
        bake_cache.register_array(getattr(meshes, name), digest)
    shift = meshes.face.shape[0] - nface_old
    texcoord = record_field(self._instances.host, "texcoord")
    static_second = (texcoord[:, 0] != UV_MESH) & (texcoord[:, 1] >= nface_old)
    texcoord[static_second, 1] += shift
    for i in np.flatnonzero(static_second).tolist():
      self._instances.touch(i)
    if self._second is not None:
      self._second.host[:, 1] += shift
      self._second.touch(0)
      self._second.touch(len(self._second.host) - 1)
    if self._tangents is not None:
      head = _head(self._tangents, tail["normal"])
      self._tangents = None
      self._tangents = wp.zeros(size["normal"] + 1, dtype=wp.uint32, device=self.device)
      self._send(self._tangents, 0, head)
    if self.strands is not None:
      vert_rows, face_rows = (
        self._peak_strand_rows(self.peak) if self.mode == "compact" and self.peak is not None else self._strand_rows(lay)
      )
      self.strands.segment = self.strands.tangent_radius = self.strands.axis = None  # type: ignore[assignment]
      self.strands.segment = _alloc("strand_segment", face_rows, self.device)
      self.strands.tangent_radius = _alloc("strand_tangent_radius", vert_rows, self.device)
      self.strands.axis = _alloc("strand_axis", vert_rows, self.device)
    self._layout = lay
    for copy in self._copies:
      copy.nvert = -1
    self._mirror_tables()
    self._write_all()


def _alloc(name: str, rows: int, device: wp.Device) -> wp.array:
  """A zeroed device pool `name` of `rows` rows (`Meshes` dtypes; the strand pools': at least one
  row)."""
  dtypes = {
    "vert": wp.vec3,
    "face": wp.vec3i,
    "facenormal": wp.vec3i,
    "facetexcoord": wp.vec3i,
    "facecolor": wp.vec3i,
    "normal": wp.uint32,
    "texcoord": wp.vec2s,
    "color": wp.vec4,
    "strand_segment": wp.vec2i,
    "strand_tangent_radius": wp.vec4,
    "strand_axis": wp.vec3,
  }
  if name.startswith("strand_"):
    rows = max(rows, 1)
  return wp.zeros(rows, dtype=dtypes[name], device=device)


def corner_tangents(positions: np.ndarray, part: BakedPart) -> np.ndarray:
  """(3 T, 4) the corner tangents of a sub-slot (`upload/meshes.vertex_tangents` per corner: its
  triangle's dp/du orthogonalised to the corner normal, handedness sign((n x t) . dp/dv))."""
  tris = part.triangles
  if not len(tris):
    return np.zeros((0, 4), np.float32)
  p = positions.astype(np.float64)[tris]
  uv = part.corners["uv0"].astype(np.float64)
  n = part.corners["normals"].astype(np.float64).reshape(-1, 3)
  e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
  d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
  det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
  ok = np.abs(det) > 1.0e-14
  inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
  t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv
  b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv
  sign = np.sign(np.einsum("ij,ij->i", np.cross(np.cross(e1, e2), t), b))
  t = np.repeat(t, 3, axis=0)
  t -= n * np.einsum("ij,ij->i", n, t)[:, None]
  length = np.linalg.norm(t, axis=1)
  out = np.zeros((len(t), 4), np.float32)
  good = length > 1.0e-12
  out[good, :3] = t[good] / length[good, None]
  out[:, 3] = np.where(np.repeat(sign, 3) < 0.0, -1.0, 1.0)
  return out
