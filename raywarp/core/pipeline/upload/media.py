"""The scene's media at upload: a medium row per material and the world's, and the closed shells
that bound them (`core/kernels/medium.py`).

A material bounds a medium when it is a solid: fully transmissive and not thin-walled
(`optics.solid_materials`). Its medium is the OpenPBR transmission volume (`scene.model.medium.
openpbr_medium`: clear at `transmission_depth` 0), of refraction index `specular_ior` and nesting
priority `medium_priority` (`meta["surface_ext"]`, 0 by default); a medium set on the material
(`meta["material_media"]`, `SceneBuilder.set_material_medium`) replaces the OpenPBR volume. A
material with a shader graph bounds the media of the live leaves that can be solids
(`optics.solid_leaves`: not thin-walled and transmitting, through their base row or a
TRANSMISSION binding): a path enters through one leaf and takes that leaf's base row
(`kernels/transport.py`), which holds its medium even when the row's own instances are no solid;
the graph's own row holds its first such leaf's medium, which the walks that do not run the graph
read (a camera's start inside). A graph's volume (`optics.graph_volumes`, per-metre constants) is
the medium of the graph's own row instead, which its solid leaves enter with their own index (a
graph without leaves through its own solid surface). A row that no path can travel in has
refraction index 0. The
world's row is `meta["world_medium"]` (`SceneBuilder.set_world_medium`; vacuum by default),
refraction index 1.

Shells: the faces of one source object (its instances, split by material, share `prim`; an
instance without one is its own object) form connected components by shared edges (vertices
welded by world position). A component holding a medium material's face is a shell when it is
closed and consistently wound: every edge joins exactly two of its faces, in opposite directions.
Its signed volume orients it (negative: wound inward, `Shells.flip`); a component enclosing no
volume bounds no medium (its faces pass rays straight). An open, branching or inconsistently
wound component of a medium material, or one whose faces bound different media, is an error
naming the object and material. A primitive is one closed shell (a plane bounds nothing: an
error under a medium material).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import Final

import numpy as np
import warp as wp

from raywarp.core.kernels.medium import MediumTable, Shells
from raywarp.core.pipeline.derive.materials import material_values
from raywarp.core.pipeline.gpu_scene.writable import Geometry, WritableAsset, bake_parts, bake_positions
from raywarp.core.pipeline.upload.optics import graph_volumes, solid_leaves, solid_materials
from raywarp.scene.model.medium import Medium, openpbr_medium
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.shader_graph import ROOT_VOLUME, Binding, GraphProgram
from raywarp.scene.model.types import Column, InstanceKind, Rows

# Welding tolerance of shell vertices, relative to the object's extent.
_WELD_REL: Final = 1.0e-6
# A component whose |signed volume| is below this share of its (area / 6)^1.5 encloses nothing.
_FLAT_VOLUME_REL: Final = 1.0e-9


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class HostMedia:
  """Medium rows (module doc): materials then the world's.

  Attributes:
    sigma_a: (m + 1, 3) absorption [1/m].
    sigma_s: (m + 1, 3) scattering [1/m].
    emission: (m + 1, 3) emitted radiance per metre.
    g: (m + 1,) Henyey-Greenstein asymmetry.
    ior: (m + 1,) refraction index (0 for a material bounding no medium, 1 for the world).
    priority: (m + 1,) nesting priority.
    bounds: (m,) materials that bound a medium (solids, and materials with a graph whose live
      leaves can be solids).
  """

  sigma_a: Rows[np.float32, 3]
  sigma_s: Rows[np.float32, 3]
  emission: Rows[np.float32, 3]
  g: Column[np.float32]
  ior: Column[np.float32]
  priority: Column[np.int32]
  bounds: Column[np.bool_]

  @property
  def world(self) -> int:
    """The world medium's row."""
    return len(self.g) - 1

  @property
  def scatters(self) -> bool:
    """Whether a medium the scene can render scatters light (the world's, or a solid's)."""
    rows = np.append(self.bounds, True)
    return bool(np.any(self.sigma_s[rows] > 0.0))

  @property
  def vacuum(self) -> bool:
    """Whether the world's medium neither absorbs, scatters nor emits."""
    w = self.world
    return not (np.any(self.sigma_a[w] > 0.0) or np.any(self.sigma_s[w] > 0.0) or np.any(self.emission[w] > 0.0))

  @property
  def active(self) -> bool:
    """Whether the world is not vacuum or a material bounds a medium."""
    return not self.vacuum or bool(np.any(self.bounds))

  def same(self, a: int, b: int) -> bool:
    """Whether rows `a` and `b` hold the same medium (coefficients, index and priority)."""
    return bool(
      np.array_equal(self.sigma_a[a], self.sigma_a[b])
      and np.array_equal(self.sigma_s[a], self.sigma_s[b])
      and np.array_equal(self.emission[a], self.emission[b])
      and self.g[a] == self.g[b]
      and self.ior[a] == self.ior[b]
      and self.priority[a] == self.priority[b]
    )


def world_medium(scene: Scene) -> Medium:
  """The world medium of `scene` (`meta["world_medium"]`, vacuum without)."""
  raw = scene.meta.get("world_medium")
  return Medium() if not isinstance(raw, dict) else Medium.from_json(raw)


def priorities(scene: Scene) -> Column[np.int32]:
  """(m,) each material's `medium_priority` (`meta["surface_ext"]`, by index or material name)."""
  from raywarp.core.pipeline.upload.materials import _surface_ext_meta_rows  # noqa: PLC0415 (one reader)

  m = len(scene.materials)
  out = np.zeros(m, np.int32)
  for i, entry in _surface_ext_meta_rows(scene, m).items():
    value = entry.get("medium_priority")
    if isinstance(value, int) and not isinstance(value, bool):
      out[i] = value
  return out


def material_media(scene: Scene) -> dict[int, Medium]:
  """The media set on materials (`meta["material_media"]`) by material row."""
  raw = scene.meta.get("material_media")
  if not isinstance(raw, dict):
    return {}
  return {int(k): Medium.from_json(v) for k, v in raw.items()}  # pyrefly: ignore[bad-argument-type]


def host_media(scene: Scene) -> HostMedia:
  """The medium rows of `scene` (module doc).

  Raises:
    ValueError: a solid's transmission volume out of range, e.g. a scatter color at depth 0, or
      a medium set on a material that is no solid.
  """
  mats, extras = scene.materials, scene.material_extras
  m = len(mats)
  bounds = solid_materials(mats, extras)
  candidates, first = solid_leaves(scene)
  solids = bounds | candidates  # the rows a path can travel in
  names = mats.names.tolist()
  color = material_values(mats, extras, "transmission_color")
  depth = material_values(mats, extras, "transmission_depth")
  scatter = material_values(mats, extras, "transmission_scatter")
  aniso = material_values(mats, extras, "transmission_scatter_anisotropy")
  tw = material_values(mats, extras, "transmission_weight")
  sigma_a = np.zeros((m + 1, 3), np.float64)
  sigma_s = np.zeros((m + 1, 3), np.float64)
  emission = np.zeros((m + 1, 3), np.float64)
  g = np.zeros(m + 1, np.float64)
  for i in range(m):
    if tw[i] <= 0.0 and not solids[i]:
      continue
    medium = openpbr_medium(
      transmission_color=tuple(float(c) for c in color[i]),  # pyrefly: ignore[bad-argument-type]
      transmission_depth=float(depth[i]),
      transmission_scatter=tuple(float(c) for c in scatter[i]),  # pyrefly: ignore[bad-argument-type]
      transmission_scatter_anisotropy=float(aniso[i]),
      where=f"material {i} {names[i]!r}" if names[i] else f"material {i}",
    )
    if medium is None:
      continue
    if solids[i]:
      sigma_a[i], sigma_s[i], g[i] = medium.sigma_a, medium.sigma_s, medium.g
    elif medium.scatters:
      where = f"material {i} {names[i]!r}" if names[i] else f"material {i}"
      raise ValueError(
        f"{where}: transmission_scatter needs a solid volume (transmission_weight 1, not thin-walled) to scatter in"
      )
  for i, medium in material_media(scene).items():
    if not 0 <= i < m or not solids[i]:
      where = f"material {i} {names[i]!r}" if 0 <= i < m and names[i] else f"material {i}"
      raise ValueError(f"{where}: a medium needs a solid material (transmission_weight 1, not thin-walled)")
    sigma_a[i], sigma_s[i], emission[i], g[i] = medium.sigma_a, medium.sigma_s, medium.emission, medium.g
  world = world_medium(scene)
  sigma_a[m], sigma_s[m], emission[m], g[m] = world.sigma_a, world.sigma_s, world.emission, world.g
  own_ior = material_values(mats, extras, "specular_ior")
  volumes_only = bool(scene.meta.get("participating_media_only"))
  if volumes_only:
    # A path-traced surface takes its relative IOR from its closure. It does not need a closed
    # volume just to refract, which also lets an open remesh retain its authored solid closure.
    participating = np.any((sigma_a[:m] + sigma_s[:m] + emission[:m]) > 0.0, axis=1)
    leaves, first = solid_leaves(scene, participating)
    bounds &= participating
    solids = bounds | leaves
  ior = np.ones(m + 1, np.float64)
  ior[:m] = np.where(solids, own_ior, 0.0)
  prio = np.zeros(m + 1, np.int32)
  prio[:m] = priorities(scene)
  # A material with a graph of leaves bounds its leaves' media: its row is its first solid's.
  for r, leaf in first.items():
    bounds[r] = leaf >= 0
    if leaf >= 0:
      sigma_a[r], sigma_s[r], emission[r], g[r] = sigma_a[leaf], sigma_s[leaf], emission[leaf], g[leaf]
      ior[r], prio[r] = ior[leaf], prio[leaf]
    else:
      sigma_a[r], sigma_s[r], emission[r], g[r], ior[r] = 0.0, 0.0, 0.0, 0.0, 0.0
  # A graph's volume is the medium inside its instances, entered through its solid leaves (each
  # with its own index; the row's index is its first's, else the material's own).
  for r, medium in graph_volumes(scene).items():
    sigma_a[r], sigma_s[r], emission[r], g[r] = medium.sigma_a, medium.sigma_s, medium.emission, medium.g
    if volumes_only and not np.any(sigma_a[r] + sigma_s[r] + emission[r] > 0.0):
      bounds[r] = False
      ior[r] = 0.0
      continue
    if not bounds[r]:
      bounds[r] = True
      ior[r] = own_ior[r]
  return HostMedia(
    sigma_a=sigma_a.astype(np.float32),
    sigma_s=sigma_s.astype(np.float32),
    emission=emission.astype(np.float32),
    g=g.astype(np.float32),
    ior=ior.astype(np.float32),
    priority=prio,
    bounds=bounds,
  )


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class HostShells:
  """The scene's shells (`Shells`, module doc).

  Attributes:
    instance_shell: (n,) first shell id of an instance's object (-1: none).
    instance_faces: (n,) start of an instance's face components in `face_component` (-1: one).
    face_component: per face, its shell's offset from the object's first (-1: no shell).
    flip: (S,) -1 for a shell wound inward.
    owner: (S,) the first instance of each shell's object.
    entry_pairs: (P, 2) sorted (shell, instance) pairs other than the shell's owner.
    crossings: H, the boundary crossings a straight line can make: the shells' triangles and two
      per primitive (each is convex).
  """

  instance_shell: Column[np.int32]
  instance_faces: Column[np.int32]
  face_component: Column[np.int32]
  flip: Column[np.int32]
  owner: Column[np.int32]
  entry_pairs: Rows[np.int32, 2]
  crossings: int = 0

  @property
  def count(self) -> int:
    """S, the number of shells."""
    return len(self.flip)


def _objects(scene: Scene, candidates: Column[np.bool_]) -> list[list[int]]:
  """Object groups with a candidate, in instance order. `medium_shell_groups` maps distinct prim
  paths of one authored object to a shared shell identity without changing its instance names.
  """
  authored = scene.meta.get("medium_shell_groups")
  authored = authored if isinstance(authored, dict) else {}
  paths = scene.instances.paths.tolist()
  groups: dict[tuple[str, int], list[int]] = {}
  for i, p in enumerate(scene.instances.prim.tolist()):
    group = authored.get(paths[p]) if p >= 0 else None
    key = ("shell", group) if isinstance(group, int) else ("prim", p if p >= 0 else -1 - i)
    groups.setdefault(key, []).append(i)
  return [ids for ids in groups.values() if np.any(candidates[ids])]


type MeshGeometry = tuple[Rows[np.float32, 3], Rows[np.int32, 3]]


def _mesh_triangles(
  scene: Scene, ids: Sequence[int], current: Mapping[int, MeshGeometry],
) -> tuple[Rows[np.float64, 3], Rows[np.int64, 3], list[tuple[int, int]]]:
  """World-space corner positions (k, 3, 3 flattened to 3k, 3), welded triangles (k, 3) and each
  mesh instance's (instance, first triangle) of the mesh instances `ids`."""
  inst = scene.instances
  corners: list[np.ndarray] = []
  spans: list[tuple[int, int]] = []
  start = 0
  for i in ids:
    if int(inst.kind[i]) != int(InstanceKind.MESH) or int(inst.mesh[i]) < 0:
      continue
    row = int(inst.mesh[i])
    if row in current:
      points, triangles = current[row]
    else:
      view = scene.meshes.get(row)
      points, triangles = view.points, view.tris
    if not len(triangles):
      continue
    xf = np.asarray(inst.xform[i], np.float64)
    p = np.asarray(points, np.float64).reshape(-1, 3) @ xf[:, :3].T + xf[:, 3]
    t = np.asarray(triangles, np.int64).reshape(-1, 3)
    corners.append(p[t].reshape(-1, 3))
    spans.append((i, start))
    start += len(t)
  if not corners:
    return np.zeros((0, 3)), np.zeros((0, 3), np.int64), spans
  pts = np.concatenate(corners)
  extent = float(np.max(np.ptp(pts, axis=0))) if len(pts) else 0.0
  tol = max(extent, 1.0e-30) * _WELD_REL
  _, weld = np.unique(np.round(pts / tol), axis=0, return_inverse=True)
  return pts, weld.reshape(-1, 3).astype(np.int64), spans


def _components(pts: Rows[np.float64, 3], tris: Rows[np.int64, 3]) -> tuple[Column[np.int64], list[tuple[bool, bool, float]]]:
  """(component of each triangle, per component (closed, oriented, signed volume)) of welded
  triangles `tris` over corner positions `pts` (3 per triangle)."""
  k = len(tris)
  directed = np.stack([tris, np.roll(tris, -1, axis=1)], axis=-1).reshape(-1, 2)
  face = np.repeat(np.arange(k), 3)
  undirected = np.sort(directed, axis=1)
  keys, inverse, counts = np.unique(undirected, axis=0, return_inverse=True, return_counts=True)
  inverse = inverse.reshape(-1)
  # Faces sharing an edge share a label: min-label propagation with pointer jumping.
  order = np.argsort(inverse, kind="stable")
  group_first = np.r_[True, inverse[order][1:] != inverse[order][:-1]]
  head = face[order][np.maximum.accumulate(np.where(group_first, np.arange(len(order)), 0))]
  a_f, b_f = head, face[order]
  label = np.arange(k)
  while True:
    low = np.minimum(label[a_f], label[b_f])
    nxt = label.copy()
    np.minimum.at(nxt, a_f, low)
    np.minimum.at(nxt, b_f, low)
    nxt = nxt[nxt]
    if np.array_equal(nxt, label):
      break
    label = nxt
  _, comp = np.unique(label, return_inverse=True)
  comp = comp.reshape(-1)
  ncomp = int(comp.max()) + 1 if k else 0
  # Closed: every edge of the component joins exactly two faces; oriented: in opposite directions.
  edge_comp = comp[face]
  bad_count = counts[inverse] != 2
  forward = directed[:, 0] < directed[:, 1]
  same_dir = np.zeros(len(keys), np.int64)
  np.add.at(same_dir, inverse, np.where(forward, 1, -1))
  misoriented = same_dir[inverse] != 0
  a, b, c = pts[0::3], pts[1::3], pts[2::3]
  vol = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6.0
  area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
  out: list[tuple[bool, bool, float]] = []
  for j in range(ncomp):
    edges = edge_comp == j
    v = float(vol[comp == j].sum())
    s = float(area[comp == j].sum())
    flat = abs(v) <= _FLAT_VOLUME_REL * (s / 6.0) ** 1.5
    out.append((not bool(np.any(bad_count[edges])), not bool(np.any(misoriented[edges])), 0.0 if flat else v))
  return comp, out


def _where(scene: Scene, i: int, material: int) -> str:
  """An instance and material for an error message."""
  paths = scene.instances.paths.tolist()
  prim = int(scene.instances.prim[i])
  path = paths[prim] if 0 <= prim < len(paths) and paths[prim] else f"instance {i}"
  names = scene.materials.names.tolist()
  name = names[material] if 0 <= material < len(names) and names[material] else f"material {material}"
  return f"{path!r} (material {name!r})"


def _check_component(
  scene: Scene, media: HostMedia, material: Column[np.int64], faces: Column[np.int64], info: tuple[bool, bool, float]
) -> None:
  """Raises when the component of instance-per-face `faces` (its medium faces) is open, branching
  or inconsistently wound, or bounds two media."""
  closed, oriented, _volume = info
  mats_here = np.unique(material[faces])
  bad = int(faces[0])
  if not closed or not oriented:
    what = "open or branching (an edge not joining exactly two faces)" if not closed else "inconsistently wound"
    raise ValueError(
      f"{_where(scene, bad, int(material[bad]))}: the surface bounding its medium is {what}; close the mesh "
      "and wind it consistently, or make the material thin-walled"
    )
  for other in mats_here[1:]:
    if not media.same(int(mats_here[0]), int(other)):
      raise ValueError(
        f"{_where(scene, bad, int(other))}: one closed surface bounds two different media "
        f"(materials {int(mats_here[0])} and {int(other)}); give its parts one medium"
      )


def _mesh_shells(
  scene: Scene, media: HostMedia, material: Column[np.int64], medium_inst: Column[np.bool_], meshed: list[int],
  current: Mapping[int, MeshGeometry],
) -> tuple[list[int], list[int], list[tuple[int, Column[np.int64]]]]:
  """The shells of the mesh instances `meshed` of one object: per shell its flip and owner, and per
  instance with a shell face its faces' shell offset from the object's first mesh shell (-1:
  none)."""
  pts, tris, spans = _mesh_triangles(scene, meshed, current)
  if not len(tris):
    return [], [], []
  comp, info = _components(pts, tris)
  ends = [s for _, s in spans[1:]] + [len(tris)]
  tri_inst = np.repeat([i for i, _ in spans], np.diff([s for _, s in spans] + [len(tris)]))
  medium_tri = medium_inst[tri_inst]
  shell_of = np.full(len(info), -1, np.int64)
  flip: list[int] = []
  owner: list[int] = []
  for j, (closed, oriented, volume) in enumerate(info):
    members = comp == j
    faces = tri_inst[members & medium_tri]
    if len(faces) == 0:
      continue
    _check_component(scene, media, material, faces, (closed, oriented, volume))
    if volume == 0.0:
      continue
    shell_of[j] = len(flip)
    flip.append(1 if volume > 0.0 else -1)
    owner.append(int(tri_inst[np.flatnonzero(members)[0]]))
  local = [(i, shell_of[comp[s:e]]) for (i, s), e in zip(spans, ends, strict=True)]
  return flip, owner, [(i, c) for i, c in local if np.any(c >= 0)]


def _medium_instances(scene: Scene, media: HostMedia) -> tuple[Column[np.int64], Column[np.bool_]]:
  """Instance material rows and which of them can bound a medium."""
  material = np.asarray(scene.instances.material, np.int64)
  has = (material >= 0) & (material < len(media.bounds))
  medium_inst = np.zeros(len(material), bool)
  medium_inst[has] = media.bounds[material[has]]
  return material, medium_inst


def host_shells(scene: Scene, media: HostMedia, current: Mapping[int, MeshGeometry] | None = None) -> HostShells:
  """The shells of `scene` bounding the media `media`, with current geometry for writable rows.

  Raises:
    ValueError: an open, branching or inconsistently wound component of a medium material, a
      plane under one, a shell whose faces bound different media, or too many shell entrances.
  """
  inst = scene.instances
  n = len(inst)
  material, medium_inst = _medium_instances(scene, media)
  current = {} if current is None else current
  instance_shell = np.full(n, -1, np.int32)
  instance_faces = np.full(n, -1, np.int32)
  face_component: list[np.ndarray] = []
  face_start = 0
  flip: list[int] = []
  owner: list[int] = []
  entries: set[tuple[int, int]] = set()
  max_entries = int(np.iinfo(np.int32).max) + 1
  crossings = 0
  mesh = int(InstanceKind.MESH)
  for ids in _objects(scene, medium_inst):
    first = len(flip)
    for i in ids:
      if int(inst.kind[i]) == mesh or not medium_inst[i]:
        continue
      if int(inst.kind[i]) == int(InstanceKind.PLANE):
        raise ValueError(
          f"{_where(scene, i, int(material[i]))}: a plane encloses no volume for its medium; make the material thin-walled"
        )
      if len(flip) + len(entries) == max_entries:
        raise ValueError(
          f"{_where(scene, i, int(material[i]))}: needs {max_entries + 1} shell entries; at most {max_entries} fit"
        )
      instance_shell[i] = len(flip)
      flip.append(1)
      owner.append(i)
      crossings += 2
    meshed = [i for i in ids if int(inst.kind[i]) == mesh]
    if not any(medium_inst[i] for i in meshed):
      continue
    base = len(flip) - first
    m_flip, m_owner, faces = _mesh_shells(scene, media, material, medium_inst, meshed, current)
    flip += m_flip
    owner += m_owner
    for i, local in faces:
      crossings += int(np.count_nonzero(local >= 0))
      for component in np.unique(local):
        s = int(component)
        if s >= 0 and m_owner[s] != i:
          entries.add((first + base + s, i))
      needed = len(flip) + len(entries)
      if needed > max_entries:
        raise ValueError(f"{_where(scene, i, int(material[i]))}: needs {needed} shell entries; at most {max_entries} fit")
      instance_shell[i] = first
      offset = np.where(local >= 0, local + base, -1)
      if np.all(offset == 0):
        continue
      instance_faces[i] = face_start
      face_component.append(offset.astype(np.int32))
      face_start += len(offset)
  return HostShells(
    instance_shell=instance_shell,
    instance_faces=instance_faces,
    face_component=np.concatenate(face_component) if face_component else np.zeros(0, np.int32),
    flip=np.asarray(flip, np.int32),
    owner=np.asarray(owner, np.int32),
    entry_pairs=np.asarray(sorted(entries), np.int32).reshape(-1, 2),
    crossings=crossings,
  )


@dataclasses.dataclass(frozen=True, slots=True)
class WritableShells:
  """The uploaded scene and writable assets that contribute faces to its candidate shells."""

  scene: Scene
  assets: tuple[tuple[int, WritableAsset], ...]

  @staticmethod
  def of(scene: Scene, media: HostMedia, assets: Sequence[WritableAsset]) -> WritableShells | None:
    """Keep the final host instance layout only if a writable row can affect a shell."""
    if not assets:
      return None
    _, candidates = _medium_instances(scene, media)
    rows = {int(scene.instances.mesh[i]) for ids in _objects(scene, candidates) for i in ids}
    tracked = tuple((i, a) for i, a in enumerate(assets) if any(rows.intersection(c.rows) for c in a.copies))
    return WritableShells(scene, tracked) if tracked else None

  def geometry(self, geometries: Sequence[Geometry]) -> dict[int, MeshGeometry]:
    """Bake the same per-material face numbering and winding as the writable BLASes."""
    out: dict[int, MeshGeometry] = {}
    for i, asset in self.assets:
      geo = geometries[i]
      for copy in asset.copies:
        positions = bake_positions(geo, copy.shape)
        parts = bake_parts(geo, copy.shape, positions, read_by_part=[frozenset()] * len(copy.rows))
        out.update((row, (positions, part.triangles)) for row, part in zip(copy.rows, parts, strict=True))
    return out


@dataclasses.dataclass(frozen=True, kw_only=True)
class SceneMedia:
  """An uploaded scene's media (module doc): its medium rows and shells, on the host and the
  device (`MediumTable`, `Shells`)."""

  rows: HostMedia
  shells: HostShells
  table: MediumTable
  shell_table: Shells
  writable: WritableShells | None = None

  def updated(self, geometry: Sequence[Geometry], changed: Collection[int], device: wp.DeviceLike) -> SceneMedia:
    """Rebuilds shell ids and limits for updated geometry. Keeps captured tables if unchanged."""
    writable = self.writable
    if writable is None or not any(i in changed for i, _ in writable.assets):
      return self
    shells = host_shells(writable.scene, self.rows, writable.geometry(geometry))
    if all(np.array_equal(getattr(shells, f.name), getattr(self.shells, f.name)) for f in dataclasses.fields(shells)):
      return self
    return dataclasses.replace(self, shells=shells, shell_table=device_shells(shells, device))

  def write_graph_volumes(self, graph: GraphProgram, params: Rows[np.float32, 4]) -> None:
    """Gives the volumes of `graph` that change between frames their coefficients in `params`, the
    param rows of a frame."""
    rows, table = self.rows, self.table
    columns = {
      Binding.SIGMA_A: (rows.sigma_a, table.sigma_a),
      Binding.SIGMA_S: (rows.sigma_s, table.sigma_s),
      Binding.G: (rows.g, table.g),
      Binding.VOLUME_EMISSION: (rows.emission, table.emission),
    }
    written = set()
    for material in np.flatnonzero(graph.roots[:, ROOT_VOLUME] >= 0):
      for semantic, (row, varies) in graph.volume_rows(int(material)).items():
        if varies:
          host = columns[semantic][0]
          host[material] = params[row, :3] if host.ndim == 2 else params[row, 0]
          written.add(semantic)
    for semantic in written:
      host, device = columns[semantic]
      device.assign(host)


def scene_media(scene: Scene, device: wp.DeviceLike, assets: Sequence[WritableAsset] = ()) -> SceneMedia | None:
  """The media of the uploaded `scene` (its final instance order; None: vacuum and no solid).

  Raises:
    ValueError: as `host_media` and `host_shells`.
  """
  rows = host_media(scene)
  if not rows.active:
    return None
  shells = host_shells(scene, rows)
  return SceneMedia(
    rows=rows, shells=shells, table=device_media(rows, device), shell_table=device_shells(shells, device),
    writable=WritableShells.of(scene, rows, assets),
  )


def vacuum_media(device: wp.DeviceLike) -> SceneMedia:
  """Media of a vacuum world and no shells on `device`: what the transport travels through in a
  frame it runs without media (`dispatch.needs_transport`: material graphs alone)."""
  rows = HostMedia(
    sigma_a=np.zeros((1, 3), np.float32),
    sigma_s=np.zeros((1, 3), np.float32),
    emission=np.zeros((1, 3), np.float32),
    g=np.zeros(1, np.float32),
    ior=np.ones(1, np.float32),
    priority=np.zeros(1, np.int32),
    bounds=np.zeros(0, bool),
  )
  empty = np.zeros(0, np.int32)
  shells = HostShells(
    instance_shell=empty,
    instance_faces=empty,
    face_component=empty,
    flip=empty,
    owner=empty,
    entry_pairs=np.zeros((0, 2), np.int32),
  )
  return SceneMedia(rows=rows, shells=shells, table=device_media(rows, device), shell_table=device_shells(shells, device))


def device_media(media: HostMedia, device: wp.DeviceLike) -> MediumTable:
  """The `MediumTable` of `media` on `device`."""
  t = MediumTable()
  t.sigma_a = wp.array(media.sigma_a, dtype=wp.vec3, device=device)
  t.sigma_s = wp.array(media.sigma_s, dtype=wp.vec3, device=device)
  t.emission = wp.array(media.emission, dtype=wp.vec3, device=device)
  t.g = wp.array(media.g, dtype=wp.float32, device=device)
  t.ior = wp.array(media.ior, dtype=wp.float32, device=device)
  t.priority = wp.array(media.priority, dtype=wp.int32, device=device)
  t.world = media.world
  t.specular_ior = wp.empty((1, 0), dtype=wp.float32, device=device)
  return t


def device_shells(shells: HostShells, device: wp.DeviceLike) -> Shells:
  """The `Shells` of `shells` on `device` (one-element arrays where a table is empty)."""

  def arr(a: np.ndarray) -> wp.array[wp.int32, [int]]:
    return wp.array(a if len(a) else np.full(1, -1, np.int32), dtype=wp.int32, device=device)

  s = Shells()
  s.instance_shell = arr(shells.instance_shell)
  s.instance_faces = arr(shells.instance_faces)
  s.face_component = arr(shells.face_component)
  s.flip = arr(shells.flip)
  s.owner = arr(shells.owner)
  s.entry_pairs = wp.array(shells.entry_pairs, dtype=wp.int32, device=device)
  s.count = shells.count
  return s
