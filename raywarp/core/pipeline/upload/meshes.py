"""Host instances' shapes -> core poses, shape types and sizes, `Meshes` and `MeshInstances`.

An instance transform A = R S (polar decomposition, `scene.model.xform.polar`) gives the rigid pose
(rotation R) and a stretch S. A primitive folds S into its sizes (a non-uniformly scaled sphere
becomes an ellipsoid). A mesh instance keeps the uniform part s = |det S|^(1/3) of its stretch in
its pose, s R (`instance_poses`: the kernels map rays and scale what they read from the mesh by
it, `kernels/abi/rays.py`), and reads its mesh as it is when the rest S / s is the identity:
scattered copies of a mesh at random sizes share one mesh, one BLAS / GAS. Only the rest of a
non-uniform, sheared or mirrored stretch is baked into a copy of the mesh, one per distinct (mesh, S
/ s) pair (`bake_stretches`). A binding that writes rigid rotations (`Binding.scaled_poses` False:
Newton) gets every stretch baked. Its material's UV set and UV transform are the instance's
(`MeshInstances.texcoord` / `uv_xform`): no mesh copy per UV variant.

Core meshes are the host meshes some instance uses, in host order; their positions, triangles,
corner-indexed normals / UVs / colors are the host pools as they are (`vertadr` / `faceadr` /
`normaladr` / `texcoord_adr` / `coloradr` point into them). Meshes without normals point at one
zero normal (flat shading); meshes without UVs have no texcoord address (constant texel, as
Hydra's fallback st). With a second UV set in use, its corner rows follow the first set's in
`facetexcoord`. Everything here is vectorised over instances; the Python loops run over
meshes or distinct (mesh, stretch) pairs.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import hashlib
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp._base.records import record_field
from raywarp._base.types import UV_IDENTITY, UV_MESH, MaterialUvMapping, ShapeType
from raywarp.core.pipeline.gpu_scene.binding import InstancePoses
from raywarp.core.pipeline.gpu_scene.gpu_scene import CornerFrames, MaterialUvTables, Meshes, MeshInstances, pack_mesh_adr
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.upload.reporting import report_mask
from raywarp.core.shade.materials import octahedral
from raywarp.scene.model import geometry
from raywarp.scene.model.geometry import MORTON_MIN_TRIS as MORTON_MIN_TRIS
from raywarp.scene.model.lights import Lights as HostLights
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.tables import ORIGINAL_NORMALS, SPARSE_ROWS
from raywarp.scene.model.tables import Instances as HostInstances
from raywarp.scene.model.tables import Meshes as HostMeshes
from raywarp.scene.model.types import AlphaMode, Array, Column, InstanceFlags, InstanceKind, Json, MaterialFlags, Matrices, Rows
from raywarp.scene.model.xform import Mat3, polar

if TYPE_CHECKING:
  from raywarp.core.pipeline.upload.uv_plans import UvPlans

# Host InstanceKind (values 0, 1, ...) -> the core ShapeType of the same name.
_SHAPE_TYPES: Final = np.array([int(ShapeType[kind.name]) for kind in InstanceKind], np.int32)
# A stretch within this of the identity (`np.allclose` tolerances) is none.
_STRETCH_TOL: Final = 1e-5
# A stretch determinant below this flattens the mesh (it is left unscaled, reported).
_DEGENERATE_DET: Final = 1.0e-30
# A stretch whose largest entry is below this is a zero-scale (hidden) node kept at scale 0.
_ZERO_SCALE_TOL: Final = 1.0e-12
# Decimals the baked rest of a stretch (S / s, entries of order 1) is rounded to before mesh
# copies are shared: float32 transforms carry ~7 significant digits, so equal authored stretches
# land on one key whatever their rounding.
_STRETCH_DECIMALS: Final = 6
# Bound radius of an infinite plane (light grid extent).
_PLANE_RADIUS: Final = 1.0e6
# The smallest length a stretched normal is divided by.
_MIN_NORMAL_LENGTH: Final = 1e-30
# A smooth tangent shorter than this is none (zero).
_MIN_TANGENT_LENGTH: Final = 1.0e-12
# Maximum triangles or vertices per merged static mesh chunk (bounds single-GAS build memory).
_MAX_MERGED_TRIS: Final = 500_000

type Paths = list[str]


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class Transforms:
  """The instances' transforms split into rigid poses and stretches.

  Attributes:
    pos: (n, 3) positions.
    rot: (n, 3, 3) rotations (det +1).
    stretch: (n, 3, 3) stretches S (A = R S; reflections included), exactly the identity within
      `_STRETCH_TOL` of it.
  """

  pos: Rows[np.float64, 3]
  rot: Matrices[np.float64, 3, 3]
  stretch: Matrices[np.float64, 3, 3]


def split_transforms(xform: Matrices[np.float32, 3, 4]) -> Transforms:
  """The rigid poses and stretches of (n, 3, 4) instance transforms (`Transforms`)."""
  a = np.asarray(xform, np.float64).reshape(-1, 3, 4)
  if not len(a):
    empty = np.zeros((0, 3, 3))
    return Transforms(pos=np.zeros((0, 3)), rot=empty, stretch=empty)
  rot, stretch = polar(a[:, :, :3])
  eye = np.eye(3)
  near = np.all(np.abs(stretch - eye) <= _STRETCH_TOL + _STRETCH_TOL * eye, axis=(1, 2))
  stretch[near] = eye
  return Transforms(pos=a[:, :, 3], rot=rot, stretch=stretch)


# The per-mesh columns of a host mesh table (the rest are its pools).
_MESH_COLUMNS: Final = tuple(name for name in HostMeshes.SCHEMA if name.endswith(("_adr", "_num")) or name == "aabb")
# The per-triangle pools of a host mesh table ("tris" first: `tri_adr` addresses them all).
_PER_TRIANGLE: Final = ("tris", "normal_idx", "uv_idx", *SPARSE_ROWS)


# Rows a host mesh pool may hold: its addresses (`vert_adr`, `normal_adr`, ...) and the core's are
# int32.
_MAX_POOL_ROWS: Final = np.iinfo(np.int32).max


@dataclasses.dataclass(slots=True, frozen=True)
class _Pools:
  """A host mesh table's columns grown to their final size for `bake_stretches`' copies (allocated
  once: no per-copy parts joined after), and the rows written so far."""

  arrays: dict[str, Array]
  sizes: dict[str, int]

  @staticmethod
  def grown(arrays: dict[str, Array], extra: dict[str, int]) -> _Pools:
    """The columns `arrays` with room for `extra` more rows each (the given rows copied in).

    Raises:
      ValueError: a column past `_MAX_POOL_ROWS` rows (its int32 addresses would overflow).
    """
    over = {name: len(arrays[name]) + n for name, n in extra.items() if len(arrays[name]) + n > _MAX_POOL_ROWS}
    if over:
      raise ValueError(
        f"the mesh copies of the scene's stretched instances need {over} rows, past {_MAX_POOL_ROWS} (int32 mesh "
        "addresses): too many non-uniformly scaled, sheared or mirrored mesh instances"
      )
    out: dict[str, Array] = {}
    for name, a in arrays.items():
      add = extra.get(name, 0)
      if add == 0:
        # Zero-copy preserve untouched pools (e.g. mmap'd uvs/colors/tris) without faulting pages.
        out[name] = a
        continue
      grown = np.empty((len(a) + add, *a.shape[1:]), a.dtype)
      grown[: len(a)] = a
      out[name] = grown
    return _Pools(out, {name: len(a) for name, a in arrays.items()})

  def append(self, name: str, rows: Array) -> int:
    """Writes `rows` after column `name`'s rows; returns their first row's address."""
    start = self.sizes[name]
    self.arrays[name][start : start + len(rows)] = rows
    self.sizes[name] = start + len(rows)
    return start

  def table(self) -> HostMeshes:
    """The extended mesh table (every column filled)."""
    return HostMeshes.from_columns(self.arrays)


def _uniform_scales(stretch: Matrices[np.float64, 3, 3]) -> tuple[Column[np.float64], Column[np.bool_]]:
  """((n,) uniform part |det S|^(1/3) of each stretch S (0 for a zero-scale hidden node, 1 for
  another degenerate stretch), (n,) the degenerate ones: |det S| below `_DEGENERATE_DET`)."""
  det = np.abs(np.linalg.det(stretch))
  flat = det < _DEGENERATE_DET
  zero = flat & (np.max(np.abs(stretch), axis=(1, 2)) < _ZERO_SCALE_TOL)
  return np.where(zero, 0.0, np.where(flat, 1.0, np.cbrt(det))), flat


def _is_mesh(scene: Scene) -> Column[np.bool_]:
  """(n,) the instances that read a mesh."""
  inst = scene.instances
  return (np.asarray(inst.kind) == int(InstanceKind.MESH)) & (np.asarray(inst.mesh, np.int64) >= 0)


def pose_scales(scene: Scene, xf: Transforms) -> Column[np.float64]:
  """(n,) the uniform scale s each instance's pose carries (`instance_poses`; `xf`: the scene's
  `split_transforms`): a mesh instance's |det S|^(1/3) (1 within `_STRETCH_TOL` of it, or for a
  degenerate stretch), 1 for the others."""
  uniform, _flat = _uniform_scales(xf.stretch)
  return np.where(_is_mesh(scene) & (np.abs(uniform - 1.0) > _STRETCH_TOL), uniform, 1.0)


def instance_poses(scene: Scene, xf: Transforms | None = None) -> InstancePoses:
  """The instances' poses (float32): positions and rotations R, a mesh instance's scaled by the
  uniform part s of its stretch, s R (`pose_scales`; `bake_stretches` bakes only the rest).
  `xf`: the scene's `split_transforms` (None: computed)."""
  xf = split_transforms(scene.instances.xform) if xf is None else xf
  scale = pose_scales(scene, xf)
  return InstancePoses(xf.pos.astype(np.float32), (xf.rot * scale[:, None, None]).astype(np.float32))


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class BakedStretches:
  """What `bake_stretches_with_transforms` baked into mesh copies.

  Attributes:
    source: (nmesh,) each mesh row's source: the row whose unstretched normals it reads (a copy's,
      in the same pool layout; itself for the others: `corner_frames`).
    stretch: (ninstance, 3, 3) the linear map each instance's mesh copy applies to its source
      mesh (the rest of the stretch its copy's geometry was written with, its rounded pair's
      representative; the identity without a copy).
    unscaled: instances whose nonzero degenerate stretch could not be expressed by the pose
      and was not baked into a mesh copy.
  """

  source: Column[np.int64]
  stretch: Matrices[np.float32, 3, 3]
  unscaled: tuple[int, ...] = ()


def bake_stretches_with_transforms(
  scene: Scene, *, scaled: bool, report: LoadReport, paths: Paths
) -> tuple[Scene, Transforms, BakedStretches]:
  """`bake_stretches`, also returning the post-bake `Transforms` so `_shapes` reuses the single
  SVD decomposition instead of running `split_transforms` a second time, and what it baked."""
  inst, hm = scene.instances, scene.meshes
  xf = split_transforms(inst.xform)
  source = np.arange(len(hm), dtype=np.int64)
  stretch = np.broadcast_to(np.eye(3, dtype=np.float32), (len(inst), 3, 3)).copy()
  if not len(inst):
    return scene, xf, BakedStretches(source=source, stretch=stretch)
  mesh = np.asarray(inst.mesh, np.int64)
  stretched = _is_mesh(scene) & ~np.all(xf.stretch == np.eye(3), axis=(1, 2))
  if not np.any(stretched):
    return scene, xf, BakedStretches(source=source, stretch=stretch)
  uniform, flat = _uniform_scales(xf.stretch)
  flat &= stretched
  zero = flat & (uniform == 0.0)
  unscaled = tuple(np.flatnonzero(flat & ~zero).tolist())
  report_mask(report.approx, "gpu.instance.degenerate_mesh_scale(unscaled)", flat & ~zero, example=paths.__getitem__)
  scale = np.where(zero, 0.0, np.where(scaled & stretched & ~flat & (np.abs(uniform - 1.0) > _STRETCH_TOL), uniform, 1.0))
  denom = np.where(flat, 1.0, uniform)
  shape = np.rint(xf.stretch / denom[:, None, None] * 10.0**_STRETCH_DECIMALS) / 10.0**_STRETCH_DECIMALS
  shape[np.all(np.abs(shape - np.eye(3)) <= _STRETCH_TOL, axis=(1, 2))] = np.eye(3)
  rest = stretched & ~flat & (~np.all(shape == np.eye(3), axis=(1, 2)) if scaled else True)
  baked = np.flatnonzero(rest)
  xform = np.array(inst.xform, np.float32)
  xform[stretched, :, :3] = xf.rot[stretched] * scale[stretched, None, None]
  instances = dataclasses.replace(inst, xform=xform)
  stretch_out = xf.stretch.copy()
  s_out = scale[stretched]
  s_out = np.where(np.abs(s_out - 1.0) <= _STRETCH_TOL, 1.0, s_out)
  stretch_out[stretched] = s_out[:, None, None] * np.eye(3)
  xf_out = Transforms(pos=xf.pos, rot=xf.rot, stretch=stretch_out)
  if not len(baked):
    return dataclasses.replace(scene, instances=instances), xf_out, BakedStretches(
      source=source, stretch=stretch, unscaled=unscaled
    )
  size = np.zeros(len(inst)) if scaled else uniform.astype(np.float32).astype(np.float64)
  key = np.concatenate([mesh[baked, None].astype(np.float64), shape[baked].reshape(-1, 9), size[baked, None]], axis=1)
  pairs, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
  sources = baked[first]
  source = np.concatenate([source, mesh[sources]])  # the copies follow the table's rows, in `sources` order
  # The map each copy's geometry was written with (its pair's representative: `_append_stretched`).
  stretch[baked] = (xf.stretch[sources] / scale[sources, None, None])[inverse.reshape(-1)]
  arrays = {name: np.asarray(a) for name, a in hm.arrays().items()}
  extra_rows = _copy_rows(arrays, mesh[sources], np.linalg.det(xf.stretch[sources]) < 0.0)
  pools = _Pools.grown(arrays, extra_rows)
  for i in sources.tolist():
    _append_stretched(pools, arrays, int(mesh[i]), xf.stretch[i] / scale[i])
  meshes = pools.table()
  mesh[baked] = len(hm) + inverse.reshape(-1)
  report.count("gpu.meshes_baked_stretch", len(pairs))
  raw_digests = scene.meta.get("mesh_digests")
  if isinstance(raw_digests, dict):
    updated_digests = dict(raw_digests)
    for key_name, pool_name, dtype in (("points", "points", np.float32), ("tris", "tris", np.int32)):
      old_d = updated_digests.get(key_name)
      added_n = extra_rows.get(pool_name, 0)
      if isinstance(old_d, str) and added_n > 0:
        full_arr = np.ascontiguousarray(pools.arrays[pool_name], dtype).reshape(-1, 3)
        tail = np.ascontiguousarray(full_arr[len(arrays[pool_name]) :])
        h = hashlib.blake2b(digest_size=16)
        h.update(f"stretched:{old_d}:{full_arr.shape}".encode())
        h.update(tail.data)
        updated_digests[key_name] = h.hexdigest()
    new_meta = {**scene.meta, "mesh_digests": updated_digests}
  else:
    new_meta = scene.meta
  updated_inst = dataclasses.replace(instances, mesh=mesh.astype(np.int32))
  baked_stretches = BakedStretches(source=source, stretch=stretch, unscaled=unscaled)
  return dataclasses.replace(scene, meshes=meshes, instances=updated_inst, meta=new_meta), xf_out, baked_stretches


def bake_stretches(scene: Scene, *, scaled: bool, report: LoadReport, paths: Paths) -> Scene:
  """`scene` with every mesh instance's stretch baked into a mesh but, with `scaled`
  (`Binding.scaled_poses`), its uniform part: an instance whose transform A = R S keeps s R
  (s = |det S|^(1/3), `instance_poses`; without `scaled` R) and reads the copy of its mesh for
  the rest S / s (S) when that is not the identity: one copy per distinct (mesh, shape S / s,
  and without `scaled` s), the shape rounded to `_STRETCH_DECIMALS` and s to float32, so equal
  authored stretches share one. A copy holds points S p / s, normals (S / s)^-T n normalised, its
  triangles' winding reversed for a mirror (det S < 0), so that faces keep the side their normals
  face; UVs, colors and tangents shared. A degenerate S (|det| below `_DEGENERATE_DET`) is dropped,
  reported. The kernels read every mesh as it is, in its instance's frame (s R)."""
  return bake_stretches_with_transforms(scene, scaled=scaled, report=report, paths=paths)[0]


def _copy_rows(arrays: dict[str, Array], meshes: Column[np.int64], mirrored: Column[np.bool_]) -> dict[str, int]:
  """Rows each column of a host mesh table (`arrays`) grows by for copies of host meshes `meshes`
  (`_append_stretched`; `mirrored`: copies whose triangles are reversed)."""
  extra = dict.fromkeys(_MESH_COLUMNS, len(meshes))
  extra["points"] = int(np.asarray(arrays["vert_num"], np.int64)[meshes].sum())
  extra["normals"] = int(np.maximum(np.asarray(arrays["normal_num"], np.int64)[meshes], 0).sum())
  tris = int(np.asarray(arrays["tri_num"], np.int64)[meshes][mirrored].sum())
  extra.update(dict.fromkeys(_PER_TRIANGLE, tris))
  return extra


def _append_stretched(pools: _Pools, arrays: dict[str, Array], h: int, stretch: Mat3) -> None:
  """Appends to `pools` the copy of host mesh h (columns `arrays`) stretched by `stretch`: its
  points and normals, its triangles (winding reversed for a mirror) and its per-mesh row."""
  row = {name: arrays[name][h : h + 1].copy() for name in _MESH_COLUMNS}
  va, nv = int(arrays["vert_adr"][h]), int(arrays["vert_num"][h])
  points = np.asarray(arrays["points"][va : va + nv], np.float64) @ stretch.T
  row["vert_adr"][:] = pools.append("points", points.astype(np.float32))
  na, nn = int(arrays["normal_adr"][h]), int(arrays["normal_num"][h])
  if nn > 0:
    n = np.asarray(arrays["normals"][na : na + nn], np.float64) @ np.linalg.inv(stretch)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), _MIN_NORMAL_LENGTH)
    row["normal_adr"][:] = pools.append("normals", n.astype(np.float32))
  if np.linalg.det(stretch) < 0.0:
    ta, nt = int(arrays["tri_adr"][h]), int(arrays["tri_num"][h])
    row["tri_adr"][:] = pools.sizes["tris"]
    for name in _PER_TRIANGLE:
      pools.append(name, arrays[name][ta : ta + nt][:, [0, 2, 1]])
  row["aabb"][:] = np.stack([points.min(axis=0), points.max(axis=0)]) if nv else 0.0
  for name, value in row.items():
    pools.append(name, value)


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class PrimitiveSizes:
  """Core shape types, sizes and bound radii of the instances (stretches folded into primitives).

  Attributes:
    types: (n,) ShapeType (mesh instances: MESH).
    sizes: (n, 3) core sizes (0 for meshes).
    radius: (n,) bound radius (meshes: 0, set by `mesh_radii`).
  """

  types: Column[np.int32]
  sizes: Rows[np.float32, 3]
  radius: Column[np.float32]


def primitive_sizes(
  kind: Column[np.uint8], size: Rows[np.float32, 3], stretch: Matrices[np.float64, 3, 3], *, report: LoadReport, paths: Paths
) -> PrimitiveSizes:
  """The instances' core shape types, sizes and radii (`PrimitiveSizes`), vectorised.

  A primitive's stretch scales its sizes along its axes: a non-uniform sphere becomes an
  ellipsoid; sheared primitives and elliptic capsules / cylinders are approximated (reported).
  """
  kind = np.asarray(kind, np.int64)
  n = len(kind)
  types = _SHAPE_TYPES[kind]
  s = np.abs(np.diagonal(stretch, axis1=1, axis2=2))
  off = np.abs(stretch - s[:, :, None] * np.eye(3)).max(axis=(1, 2))
  sized = np.asarray(size, np.float64).copy()
  radius = np.zeros(n)
  primitive = kind != int(InstanceKind.MESH)
  report_mask(
    report.approx,
    "gpu.instance.sheared_primitive(axis scale)",
    primitive & (off > _STRETCH_TOL * np.maximum(s.max(axis=1), 1.0)),
    example=paths.__getitem__,
  )
  # Spheres: an ellipsoid when the scales differ.
  sphere = kind == int(InstanceKind.SPHERE)
  oval = sphere & (np.ptp(s, axis=1) > _STRETCH_TOL * s.max(axis=1))
  types[oval] = int(ShapeType.ELLIPSOID)
  sized[oval] = size[oval, :1] * s[oval]
  round_ = sphere & ~oval
  sized[round_, 0] = size[round_, 0] * s[round_, 0]
  radius[oval] = sized[oval].max(axis=1)
  radius[round_] = sized[round_, 0]
  # Capsules and cylinders: the mean radius of an elliptic section (reported).
  tube = (kind == int(InstanceKind.CAPSULE)) | (kind == int(InstanceKind.CYLINDER))
  elliptic = tube & (np.abs(s[:, 0] - s[:, 1]) > _STRETCH_TOL * np.maximum(s[:, 0], s[:, 1]))
  report_mask(report.approx, "gpu.instance.elliptic_capsule_or_cylinder(mean radius)", elliptic, example=paths.__getitem__)
  sized[tube, 0] = size[tube, 0] * 0.5 * (s[tube, 0] + s[tube, 1])
  sized[tube, 1] = size[tube, 1] * s[tube, 2]
  capsule = kind == int(InstanceKind.CAPSULE)
  radius[capsule] = sized[capsule, 0] + sized[capsule, 1]
  cylinder = kind == int(InstanceKind.CYLINDER)
  radius[cylinder] = np.hypot(sized[cylinder, 0], sized[cylinder, 1])
  # Boxes and ellipsoids: scaled half sizes / radii.
  box = kind == int(InstanceKind.BOX)
  ellipsoid = kind == int(InstanceKind.ELLIPSOID)
  sized[box | ellipsoid] = size[box | ellipsoid] * s[box | ellipsoid]
  radius[box] = np.linalg.norm(sized[box], axis=1)
  radius[ellipsoid] = sized[ellipsoid].max(axis=1)
  # Planes: half extents; infinite (a size of 0) ones bound everything.
  plane = kind == int(InstanceKind.PLANE)
  sized[plane, :2] = size[plane, :2] * s[plane, :2]
  finite = plane & (sized[:, 0] > 0.0) & (sized[:, 1] > 0.0)
  radius[finite] = np.hypot(sized[finite, 0], sized[finite, 1])
  radius[plane & ~finite] = _PLANE_RADIUS
  sized[~primitive] = 0.0
  return PrimitiveSizes(types=types.astype(np.int32), sizes=sized.astype(np.float32), radius=radius.astype(np.float32))


def _corner_rows(
  hm: HostMeshes, face: Rows[np.int32, 3], *, second_set: bool
) -> tuple[Rows[np.int32, 3], Rows[np.int32, 3], Rows[np.int32, 3]]:
  """The core's (normal, UV, color) corner-index tables: -1 entries -> 0, and the rows of meshes
  without the attribute -> the face rows (so a table equal to `face` is stored once,
  `_index_table`); with `second_set` the second UV set's rows follow the first's."""
  tri_adr, tri_num = np.asarray(hm.tri_adr, np.int64), np.asarray(hm.tri_num, np.int64)
  ntri = len(face)
  full_cover = int(tri_num.sum()) == ntri

  def rows_of(table: Rows[np.int32, 3], num: Column[np.int32]) -> Rows[np.int32, 3]:
    """One attribute's table (`num`: its per-mesh count), vectorised via prefix sums."""
    counts = np.asarray(num)
    if full_cover and not np.any(counts > 0):
      return face
    out = np.where(table < 0, 0, table).astype(np.int32)
    none = (counts <= 0) & (tri_num > 0)
    if not np.any(none):
      return out
    starts = tri_adr[none]
    ends = starts + tri_num[none]
    diff = np.zeros(ntri + 1, np.int64)
    np.add.at(diff, starts, 1)
    np.add.at(diff, ends, -1)
    mask = np.cumsum(diff[:-1]) > 0
    out[mask] = face[mask]
    return out

  texcoord = rows_of(hm.uv_idx, hm.uv_num)
  if second_set:
    texcoord = np.concatenate([texcoord, rows_of(hm.uv1_idx, hm.uv1_num)])
  return rows_of(hm.normal_idx, hm.normal_num), texcoord, rows_of(hm.color_idx, hm.color_num)


def _index_table(
  index: Rows[np.int32, 3],
  face: Rows[np.int32, 3],
  face_wp: wp.array[wp.vec3i, [int]],
  uploaded: Uploaded,
  *,
  share: bool = True,
) -> wp.array[wp.vec3i, [int]]:
  """Device table of a per-corner index (normals, UVs, colors): `face_wp` itself when equal to
  `face` and `share` (`uploaded`: the (host, device) pairs of the new tables).

  One index buffer serves every attribute in glTF and USD meshes, usually (a table of a second UV
  set is longer than `face`: always its own; with writable meshes, whose triangles change, too).
  """
  if share and np.array_equal(index, face):
    return face_wp
  table: wp.array[wp.vec3i, [int]] = wp.array(index, dtype=wp.vec3i, device=face_wp.device)
  uploaded.append((index, table, None))
  return table


def _padded(pool: Array, width: int, value: float) -> np.ndarray[[int, int], np.dtype[np.float32]]:
  """(n + 1, width) float32 rows of a host pool with one row of `value` after them, written in
  place into one array (no float64 temporary: a pool of millions of rows is GBs)."""
  rows = np.asarray(pool).reshape(-1, width)
  out = np.empty((len(rows) + 1, width), np.float32)
  out[:-1] = rows
  out[-1] = value
  return out


# Threads of `mesh_radii` (array operations that release the GIL).
_RADIUS_THREADS: Final = 16


# (host array, its device copy, optional precomputed digest) of the mesh tables an upload makes.
type Uploaded = list[tuple[np.ndarray, wp.array, str | None]]


def register_digests(uploaded: Uploaded) -> None:
  """Registers each device table's content digest (`bake_cache.register_array`, from its host
  array or precomputed `.rayw` digest) for the bake keys: the tables are never written after the
  upload. Hashing releases the GIL: it runs on a thread while the upload goes on."""
  for host, device, precomputed in uploaded:
    bake_cache.register_array(device, precomputed if precomputed is not None else bake_cache.array_digest(host))


def _corner_values(
  pool: Array, adr: Column[np.int64], index: Rows[np.int32, 3], tri_adr: Column[np.int64], tri_num: Column[np.int64]
) -> Array:
  """(3 sum(tri_num), width) the rows of `pool` each corner of the given meshes reads (a mesh's
  rows at `adr`, its triangles' corner indices `index[tri_adr : tri_adr + tri_num]`), meshes after
  one another in face order."""
  ntri = np.asarray(tri_num, np.int64)
  starts = np.repeat(np.asarray(tri_adr, np.int64) - np.cumsum(ntri) + ntri, ntri)
  rows = starts + np.arange(int(ntri.sum()), dtype=np.int64)
  return np.asarray(pool)[(np.asarray(index)[rows] + np.repeat(np.asarray(adr, np.int64), ntri)[:, None]).reshape(-1)]


def corner_frames(
  hm: HostMeshes, used: Column[np.int64], *, sets: frozenset[int], normal_source: Column[np.int64], uploaded: Uploaded, device: wp.Device,
  original_sets: frozenset[int] = frozenset(), writable_rows: frozenset[int] = frozenset(),
) -> CornerFrames | None:
  """The `CornerFrames` of host meshes `used` (core mesh k = host mesh used[k]) for a tangent space
  of the UV sets `sets` (None: no set read): the tangents of those sets the meshes have and, with
  any set, their normals as authored (the host mesh `normal_source[h]` has them, unstretched, in
  mesh h's normal pool layout: `bake_stretches_with_transforms`), expanded to their corners in
  face order (`uploaded`: where the new tables are recorded for `register_digests`)."""
  if not sets:
    return None
  ta, tn = np.asarray(hm.tri_adr, np.int64)[used], np.asarray(hm.tri_num, np.int64)[used]
  occupied = (tn > 0) & ~np.isin(used, sorted(writable_rows))
  tangent_adr = np.full((len(used), 2), -1, np.int32)
  rows: list[Array] = []
  start = 0
  for k, (adr, num, index) in enumerate(
    ((hm.tangent_adr, hm.tangent_num, hm.tangent_idx), (hm.tangent1_adr, hm.tangent1_num, hm.tangent1_idx))
  ):
    has = (np.asarray(num)[used] > 0) & occupied
    if k not in sets or not has.any():
      continue
    tangent_adr[has, k] = start + 3 * (np.cumsum(tn[has]) - tn[has])
    start += 3 * int(tn[has].sum())
    rows.append(_corner_values(hm.tangents, np.asarray(adr, np.int64)[used][has], index, ta[has], tn[has]))
  if not rows:
    return None
  normal_adr = np.full(len(used), -1, np.int32)
  read_normal = occupied & (tangent_adr >= 0).any(axis=1)
  explicit = (np.asarray(hm.object_normal_num)[used] > 0) & read_normal
  fallback = ~explicit & (np.asarray(hm.normal_num)[used] > 0) & read_normal
  source = np.asarray(hm.normal_adr, np.int64)[np.asarray(normal_source, np.int64)[used]]
  layers = (
    (explicit, hm.object_normals, np.asarray(hm.object_normal_adr, np.int64)[used], hm.object_normal_idx),
    (fallback, hm.normals, source, hm.normal_idx),
  )
  normal_rows: list[Array] = []
  start = 0
  for has, pool, address, index in layers:
    if has.any():
      corners = _corner_values(pool, address[has], index, ta[has], tn[has])
      normal_adr[has] = start + 3 * (np.cumsum(tn[has]) - tn[has])
      start += len(corners)
      normal_rows.append(corners)
  normals = np.concatenate(normal_rows) if normal_rows else np.zeros((0, 3), np.float32)
  tangents = np.concatenate(rows) if rows else np.zeros((0, 4), np.float32)

  def table[T](host: Array, dtype: type[T]) -> wp.array[T, [int]]:
    """The device copy of a corner table (recorded in `uploaded`)."""
    host = np.ascontiguousarray(host)
    out = wp.array(host, dtype=dtype, device=device)
    uploaded.append((host, out, None))
    return out

  base_adr = base = None
  if original_sets:
    has = (np.asarray(hm.undisplaced_normal_num)[used] > 0) & (tangent_adr[:, sorted(original_sets)] >= 0).any(axis=1)
    if has.any():
      indices = np.full(len(used), -1, np.int32)
      indices[has] = 3 * (np.cumsum(tn[has]) - tn[has])
      original = _corner_values(
        hm.undisplaced_normals, np.asarray(hm.undisplaced_normal_adr)[used][has], hm.undisplaced_normal_idx, ta[has], tn[has]
      )
      base_adr, base = table(indices, int), table(original, wp.vec3)
  return CornerFrames(
    tangent_adr=table(tangent_adr, wp.vec2i),
    tangent=table(np.asarray(tangents, np.float32), wp.vec4),
    object_normal_adr=table(normal_adr, int),
    object_normal=table(np.asarray(normals, np.float32).reshape(-1, 3), wp.vec3),
    undisplaced_adr=base_adr,
    undisplaced=base,
  )


def original_base_masks(hm: HostMeshes, used: Column[np.int64]) -> np.ndarray | None:
  """The UV layers that can use uploaded meshes' undisplaced bases, as bits 0 and 1."""
  present = np.flatnonzero(
    (np.asarray(hm.undisplaced_normal_num)[used] > 0)
    & (np.asarray(hm.normal_num)[used] > 0)
    & (np.asarray(hm.tri_num)[used] > 0)
  )
  if not len(present):
    return None
  masks = np.zeros(len(used), np.uint8)
  for k, stem in enumerate(("tangent", "tangent1")):
    counts = getattr(hm, f"{stem}_num")
    for i in present[np.asarray(counts)[used[present]] > 0].tolist():
      m = int(used[i])
      start, n = int(hm.tri_adr[m]), int(hm.tri_num[m])
      adr = int(getattr(hm, f"{stem}_adr")[m])
      if np.any(hm.tangents[getattr(hm, f"{stem}_idx")[start : start + n] + adr]):
        masks[i] |= 1 << k
  return masks if masks.any() else None


def texture_spaces(
  hm: HostMeshes, used: Column[np.int64], *, source: Column[np.int64], uploaded: Uploaded, device: wp.Device
) -> tuple[wp.array[wp.vec3, [int]], wp.array[wp.vec3, [int]]]:
  """((k,) centres, (k,) half extents) of the boxes core meshes `used` (host rows) normalize their
  Generated coordinates by (`Meshes.texture_space`): each one's source row's own box in host table
  `hm` (`source`: the row a stretched instance's mesh copy was made of; the coordinates are its
  source object's, `graph.object_linear`), recorded in `uploaded`."""
  box = np.asarray(hm.aabb, np.float64).reshape(-1, 2, 3)[source[used]]
  lo, hi = box[:, 0], box[:, 1]
  out = []
  for values in (0.5 * (lo + hi), 0.5 * (hi - lo)):
    host = np.ascontiguousarray(values.reshape(-1, 3), np.float32)
    out.append(wp.array(host, dtype=wp.vec3, device=device))
    uploaded.append((host, out[-1], None))
  return out[0], out[1]


def core_meshes(  # noqa: PLR0913  # the meshes, then keyword-only layout and context
  scene: Scene,
  used: Column[np.int64],
  *,
  second_set: bool,
  report: LoadReport,
  device: wp.Device,
  writable: bool = False,
  tangent_sets: frozenset[int] = frozenset(),
  original_sets: frozenset[int] = frozenset(),
  writable_rows: frozenset[int] = frozenset(),
  normal_source: Column[np.int64] | None = None,
  generated: bool = False,
) -> tuple[Meshes, Uploaded]:
  """(core `Meshes` of host meshes `used` (core mesh k = host mesh used[k]) over the host pools,
  the (host, device, digest) tuples of its vertex and corner tables for `register_digests`).

  `second_set`: an instance reads a second UV set: its corner rows follow the first set's.
  `writable`: the scene has writable meshes (`upload/writable.py`): every corner table is its own
  (a write of their triangles leaves the corner rows). The registered digests then identify the
  static meshes' content: what the bakes read (they leave the writable meshes' instances out).
  `tangent_sets`: the UV sets whose tangents a node graph reads (`corner_frames`, with each mesh
  row's unstretched normals in host row `normal_source`'s: None, every row its own).
  `generated`: a node graph reads Generated coordinates (`texture_spaces`, of the same sources).
  """
  hm = scene.meshes
  raw_digests = scene.meta.get("mesh_digests")
  precomputed = raw_digests if isinstance(raw_digests, dict) else {}
  face = np.ascontiguousarray(hm.tris, np.int32).reshape(-1, 3)
  tri_adr, tri_num = np.asarray(hm.tri_adr, np.int64), np.asarray(hm.tri_num, np.int64)
  facenormal, facetexcoord, facecolor = _corner_rows(hm, face, second_set=second_set)
  source = np.arange(len(hm), dtype=np.int64) if normal_source is None else normal_source
  va, vn = np.asarray(hm.vert_adr, np.int64)[used], np.asarray(hm.vert_num, np.int64)[used]
  points = [hm.points[a : a + k] for a, k in zip(va.tolist(), vn.tolist(), strict=True)]
  faces = [face[a : a + k] for a, k in zip(tri_adr[used].tolist(), tri_num[used].tolist(), strict=True)]
  normaladr = np.where(np.asarray(hm.normal_num)[used] > 0, np.asarray(hm.normal_adr)[used], -1)
  texcoord_adr = np.where(np.asarray(hm.uv_num)[used] > 0, np.asarray(hm.uv_adr)[used], -1)
  coloradr = np.where(np.asarray(hm.color_num)[used] > 0, np.asarray(hm.color_adr)[used], -1)
  if np.any(texcoord_adr < 0):
    report.count("gpu.meshes_without_uv", int(np.sum(texcoord_adr < 0)))
  report.count("gpu.meshes", len(used))
  colored = bool(np.any(coloradr >= 0))
  colors = _padded(hm.colors, 4, 1.0)
  uploaded: Uploaded = []

  def table[T](host: np.ndarray, dtype: type[T], digest_key: str | None = None) -> wp.array[T, [int]]:
    """The device copy of a vertex / corner table (recorded in `uploaded`)."""
    host = np.ascontiguousarray(host)
    out = wp.array(host, dtype=dtype, device=device)
    cached = precomputed.get(digest_key) if digest_key is not None else None
    uploaded.append((host, out, cached if isinstance(cached, str) else None))
    return out

  face_wp = table(face, wp.vec3i, "tris")

  def column(values: Column[np.integer]) -> wp.array[int, [int]]:
    """A per-core-mesh int column on the device (registered for zero-D2H bake keys)."""
    host_col = np.ascontiguousarray(values, np.int32)
    out = wp.array(host_col, dtype=int, device=device)
    uploaded.append((host_col, out, None))
    return out

  # Pack normals into uint32 octahedral (4 B/vert) and UVs into affine int16 vec2s (4 B/vert).
  packed_normals = octahedral.pack_normals_host(_padded(hm.normals, 3, 0.0))
  uv_raw = _padded(hm.uvs, 2, 0.0)
  n_used = len(used)
  uv0_slices = [(int(hm.uv_adr[h]), int(hm.uv_num[h])) for h in used.tolist()]
  uv1_slices = [(int(hm.uv1_adr[h]), int(hm.uv1_num[h])) for h in used.tolist()]
  packed_uvs, all_ranges = octahedral.pack_uvs_host(uv_raw, [*uv0_slices, *uv1_slices])
  uv_range = all_ranges[:n_used]
  uv1_range = all_ranges[n_used:]

  faceadr = tri_adr[used]
  adr = pack_mesh_adr(
    va,
    faceadr,
    normaladr,
    coloradr,
    texcoord_adr,
    uv_range=uv_range,
    uv1_range=uv1_range,
    device=device,
  )
  return Meshes(
    vertadr=column(va),
    faceadr=column(faceadr),
    normaladr=column(normaladr),
    vert=table(np.ascontiguousarray(hm.points, np.float32).reshape(-1, 3), wp.vec3, "points"),
    normal=table(packed_normals, wp.uint32),
    face=face_wp,
    facenormal=_index_table(facenormal, face, face_wp, uploaded, share=not writable),
    facetexcoord=_index_table(facetexcoord, face, face_wp, uploaded, share=not writable),
    texcoord=table(packed_uvs, wp.vec2s),
    texcoord_adr=column(texcoord_adr),
    points=points,
    faces=faces,
    uv_range=uv_range,
    uv1_range=uv1_range,
    hfield_bvh_id=wp.zeros(0, dtype=wp.uint64, device=device),
    hfield_bounds_size=wp.zeros(0, dtype=wp.vec3, device=device),
    coloradr=column(coloradr),
    facecolor=_index_table(facecolor, face, face_wp, uploaded, share=not writable),
    color=table(colors if colored else colors[-1:], wp.vec4),
    corners=corner_frames(
      hm, used, sets=tangent_sets, normal_source=source, uploaded=uploaded, device=device,
      original_sets=original_sets, writable_rows=writable_rows,
    ),
    texture_space=texture_spaces(hm, used, source=source, uploaded=uploaded, device=device) if generated else None,
    init_adr=adr,
  ), uploaded


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class MeshPlan:
  """How the instances read their meshes, on the host (`mesh_instances` uploads it).

  Attributes:
    core: (n,) core mesh of each instance (-1: a primitive, or no mesh).
    used: (k,) host mesh of each core mesh.
    own_uvs: (n,) the instance reads its own UVs (another UV set or a UV transform).
    second_set: (n,) it reads its mesh's second UV set.
    vertex_colors: (n,) its material multiplies its mesh's vertex colors in (the scene's
      capability, `pipeline/upload/capabilities.py`; the kernels read the material's
      `ShadingFlag.VERTEX_COLOR`, the mesh's color address).
  """

  core: Column[np.int32]
  used: Column[np.int64]
  own_uvs: Column[np.bool_]
  second_set: Column[np.bool_]
  vertex_colors: Column[np.bool_]


def mesh_plan(scene: Scene, plans: UvPlans, *, report: LoadReport) -> MeshPlan:
  """The instances' core meshes and what each reads of its mesh (`MeshPlan`), vectorised."""
  inst, hm, mats = scene.instances, scene.meshes, scene.materials
  n, m = len(inst), len(mats)
  host = np.where(np.asarray(inst.kind) == int(InstanceKind.MESH), np.asarray(inst.mesh, np.int64), -1)
  is_mesh = host >= 0
  used = np.unique(host[is_mesh])
  core_of_host = np.full(len(hm) + 1, -1, np.int32)  # [-1]: no mesh
  core_of_host[used] = np.arange(len(used)).astype(np.int32)
  core = core_of_host[host]
  mat = np.asarray(inst.material, np.int64)
  valid = (mat >= 0) & (mat < m)
  mid = np.where(valid, mat, 0)
  # The material's UV set (set 1 without one on the mesh: set 0, reported) and transform.
  set1 = is_mesh & valid & (plans.uv_set[mid] == 1) if m else np.zeros(n, bool)
  missing = set1 & (np.asarray(hm.uv1_num)[np.maximum(host, 0)] == 0) if len(hm) else set1

  def material_name(i: int) -> str:
    """The name of instance i's material (the reports' example)."""
    return mats.names[int(mid[i])]

  report_mask(report.drop, "gpu.mesh.uv_set1_missing(set 0 used)", missing, example=material_name)
  set1 &= ~missing
  transformed = valid & plans.transformed[mid] if m else np.zeros(n, bool)
  own = is_mesh & (set1 | transformed)
  # Analytic primitive UVs keep the scale of a transform only (its repeat).
  primitive_uvs = ~is_mesh & transformed
  report_mask(report.approx, "gpu.material.uv_transform(primitive UVs: scale only)", primitive_uvs, example=material_name)
  vc_flag = (np.asarray(mats.ext_flags, np.int64)[mid] & int(MaterialFlags.VERTEX_COLOR)) != 0 if m else np.zeros(n, bool)
  colored = is_mesh & valid & vc_flag & (np.asarray(hm.color_num)[np.maximum(host, 0)] > 0) if len(hm) else np.zeros(n, bool)
  return MeshPlan(core=core, used=used, own_uvs=own, second_set=set1, vertex_colors=colored)


def mesh_instances(scene: Scene, plan: MeshPlan, *, plans: UvPlans, report: LoadReport, device: wp.Device) -> MeshInstances:
  """The device `MeshInstances` (on `device`) of a `MeshPlan`: UV addresses and transforms."""
  inst, hm = scene.instances, scene.meshes
  n = len(inst)
  if not n:
    return MeshInstances.plain(0, device)
  host = np.where(plan.core >= 0, plan.used[np.maximum(plan.core, 0)] if len(plan.used) else 0, 0)
  ntri = len(hm.tris)
  # Own UVs: (texcoord address of the set, its corner rows); the set's absence: no UVs (-1).
  adr = np.where(plan.second_set, np.asarray(hm.uv1_adr)[host], np.asarray(hm.uv_adr)[host]) if len(hm) else np.zeros(n)
  num = np.where(plan.second_set, np.asarray(hm.uv1_num)[host], np.asarray(hm.uv_num)[host]) if len(hm) else np.zeros(n)
  row = np.asarray(hm.tri_adr)[host] + np.where(plan.second_set, ntri, 0) if len(hm) else np.zeros(n)
  texcoord = np.stack([np.where(num > 0, adr, -1), row], axis=1)
  texcoord[~plan.own_uvs] = (UV_MESH, 0)
  mat = np.asarray(inst.material, np.int64)
  m = len(scene.materials)
  xform = np.tile(UV_IDENTITY, (n, 1, 1))
  if m:
    with_xform = plan.own_uvs & (mat >= 0) & (mat < m)
    xform[with_xform] = plans.xform[mat[with_xform]]
  if np.any(plan.own_uvs):
    report.count("gpu.instances.own_uvs", int(plan.own_uvs.sum()))
  return MeshInstances.build(texcoord=texcoord.astype(np.int32), uv=xform, device=device)


def mesh_radii(scene: Scene, plan: MeshPlan, scale: Column[np.float64]) -> Column[np.float32]:
  """(n,) bound radius of each mesh instance about its origin (max |p| over its mesh's points,
  times its pose's uniform `scale`), 0 for others; one computation per core mesh (reuses
  precomputed `.rayw` `meta["mesh_radii"]` in O(1) when present)."""
  radius = np.zeros(len(plan.core), np.float32)
  if not len(plan.used):
    return radius
  hm = scene.meshes
  raw_radii = scene.meta.get("mesh_radii")
  stored = (
    [float(x) for x in raw_radii if isinstance(x, (int, float))]
    if isinstance(raw_radii, list) and all(isinstance(x, (int, float)) for x in raw_radii)
    else []
  )
  n_stored = len(stored)
  used_list = plan.used.tolist()
  if n_stored and all(h < n_stored for h in used_list):
    per_mesh = np.asarray([stored[h] for h in used_list], np.float32)
  else:

    def of(h: int) -> float:
      """The radius of host mesh h."""
      if h < n_stored:
        return stored[h]
      a, n = int(hm.vert_adr[h]), int(hm.vert_num[h])
      if not n:
        return 0.0
      p = np.asarray(hm.points[a : a + n], np.float32)
      r2 = float(np.einsum("ij,ij->i", p, p).max())
      if np.isfinite(r2):
        return float(np.sqrt(r2))
      p64 = p.astype(np.float64)
      return float(np.sqrt((p64 * p64).sum(axis=1).max()))

    missing = [h for h in used_list if h >= n_stored]
    if len(missing) >= 4:
      with concurrent.futures.ThreadPoolExecutor(min(_RADIUS_THREADS, len(missing))) as pool:
        per_mesh = np.asarray(list(pool.map(of, used_list)), np.float32)
    else:
      per_mesh = np.asarray([of(h) for h in used_list], np.float32)
  meshes = plan.core >= 0
  radius[meshes] = per_mesh[plan.core[meshes]] * scale[meshes]
  return radius


def material_uv_tables(
  scene: Scene, plan: MeshPlan, plans: UvPlans, *, graph_uv1: bool = False, device: wp.Device
) -> MaterialUvTables | None:
  """The materials' UV mappings (`MaterialUvMapping`: UV set, transform) and each used mesh's
  second-UV-set addresses (`MaterialUvTables`); None when no material transforms its UVs or reads
  set 1, its textures or its node graph (`graph_uv1`)."""
  if not (np.any(plans.transformed | (plans.uv_set == 1)) or graph_uv1):
    return None
  records = wp.zeros(len(scene.materials), dtype=MaterialUvMapping, device="cpu").numpy()
  record_field(records, "uv_set")[...] = plans.uv_set
  record_field(records, "xform")[...] = plans.xform
  hm = scene.meshes
  used = plan.used
  # A mesh without a second set reads its first (UV_MESH; `mesh_plan` reported it); a second set's
  # corner rows follow the first set's (`core_meshes`, `second_set`).
  second = np.stack(
    [
      np.where(np.asarray(hm.uv1_num)[used] > 0, np.asarray(hm.uv1_adr)[used], UV_MESH),
      np.asarray(hm.tri_adr)[used] + len(hm.tris),
    ],
    axis=1,
  ).astype(np.int32)
  mat_wp = bake_cache.register_array(
    wp.array(records, dtype=MaterialUvMapping, device=device), bake_cache.array_digest(records)
  )
  sec_wp = bake_cache.register_array(wp.array(second, dtype=wp.vec2i, device=device), bake_cache.array_digest(second))
  return MaterialUvTables(
    material=mat_wp,
    mesh_second=sec_wp,
    missing_second=tuple(int(i) for i in np.flatnonzero(second[:, 0] == UV_MESH)) if np.any(plans.uv_set == 1) else (),
  )


# A UV triangle of |det| below this has no tangent (degenerate or unmapped).
_UV_DET_EPS: Final = 1.0e-14


def vertex_tangents(scene: Scene, plan: MeshPlan) -> np.ndarray[[int], np.dtype[np.uint32]]:
  """(nnormal + 1,) packed uint32 octahedral smooth UV tangents + 1-bit handedness of the meshes
  `plan` uses, addressed like the core's normals (`MeshAdr.normal` + the face's normal corners;
  the last row: zero sentinel): each triangle's dp/du (first UV set) normalised and area-weighted
  onto its corner normals, then made orthogonal to them (Gram-Schmidt); handedness
  sign(dot(n x t, dp/dv))."""
  hm = scene.meshes
  face = np.ascontiguousarray(hm.tris, np.int32).reshape(-1, 3)
  facenormal, facetexcoord, _ = _corner_rows(hm, face, second_set=False)
  normals = np.asarray(hm.normals, np.float64).reshape(-1, 3)
  points = np.asarray(hm.points, np.float64).reshape(-1, 3)
  uvs = np.asarray(hm.uvs, np.float64).reshape(-1, 2)
  acc = np.zeros((len(normals) + 1, 3))
  hand = np.zeros(len(normals) + 1)
  for k in np.unique(plan.used).tolist():
    if int(hm.normal_num[k]) <= 0 or int(hm.uv_num[k]) <= 0:
      continue
    a, n = int(hm.tri_adr[k]), int(hm.tri_num[k])
    if n <= 0:
      continue
    p = points[int(hm.vert_adr[k]) + face[a : a + n]]
    uv = uvs[int(hm.uv_adr[k]) + facetexcoord[a : a + n]]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    d1, d2 = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    ok = np.abs(det) > _UV_DET_EPS
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)[:, None]
    t = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) * inv
    b = (e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) * inv
    area = 0.5 * np.linalg.norm(np.cross(e1, e2), axis=1)
    length = np.linalg.norm(t, axis=1)
    weight = np.where(ok & (length > 0.0), area / np.where(length > 0.0, length, 1.0), 0.0)[:, None]
    local_corners = facenormal[a : a + n]
    na = int(hm.normal_adr[k])
    nn_local = int(local_corners.max()) + 1
    sign = np.sign(np.einsum("ij,ij->i", np.cross(np.cross(e1, e2), t), b))
    tw = t * weight
    sa = sign * area
    for c in range(3):
      cc = local_corners[:, c]
      for axis in range(3):
        acc[na : na + nn_local, axis] += np.bincount(cc, weights=tw[:, axis], minlength=nn_local)
      hand[na : na + nn_local] += np.bincount(cc, weights=sa, minlength=nn_local)
  nrm = np.concatenate([normals, np.zeros((1, 3))])
  acc -= nrm * np.einsum("ij,ij->i", nrm, acc)[:, None]
  length = np.linalg.norm(acc, axis=1)
  out = np.zeros((len(acc), 4), np.float32)
  good = length > _MIN_TANGENT_LENGTH
  out[good, :3] = acc[good] / length[good, None]
  out[:, 3] = np.where(hand < 0.0, -1.0, 1.0)
  return octahedral.pack_tangents_host(out)


def _uv_bucket(uvs: np.ndarray, adr: int, num: int) -> tuple[int, int]:
  """Coarse scale/offset bucket of a mesh's UV slice to keep affine int16 precision."""
  if num <= 0:
    return (-1, -1)
  u = np.asarray(uvs[adr : adr + num], np.float64)
  span = float(max(np.ptp(u[:, 0]), np.ptp(u[:, 1])))
  center = float(max(np.abs(u[:, 0].mean()), np.abs(u[:, 1].mean())))
  if span <= 4.0 and center <= 4.0:
    return (0, 0)
  return (int(np.floor(np.log2(max(span, 1.0)))), int(np.floor(np.log2(max(center, 1.0)))))


def morton_reorder_meshes(
  scene: Scene, *, min_tris: int = MORTON_MIN_TRIS, report: LoadReport, skip: frozenset[int] = frozenset()
) -> Scene:
  """Bit-exact 30-bit Morton Z-order triangle and first-use vertex reordering for static meshes
  with at least `min_tris` triangles but the meshes `skip` (writable meshes keep their order).

  Preserves exact geometry, winding, vertex counts, per-mesh pool addresses, and 1:1 attribute
  index sharing (`_index_table`), improving L1/L2 cache locality during BVH/GAS build and shading.
  """
  reordered, count = geometry.morton_reorder_table(scene.meshes, min_tris=min_tris, skip=skip)
  if not count:
    return scene
  report.count("gpu.meshes_morton_reordered", count)
  new_meta = {k: v for k, v in scene.meta.items() if k != "mesh_digests"}
  new_meta["morton_reordered"] = True
  return dataclasses.replace(scene, meshes=reordered, meta=new_meta)


def _light_link_lists(scene: Scene) -> tuple[list[Json] | None, list[Json] | None]:
  """Optional `(inst_light_link, inst_shadow_link)` lists from `scene.meta['light_linking']`."""
  ll_meta = scene.meta.get("light_linking")
  if not isinstance(ll_meta, dict) or not ll_meta:
    return None, None
  raw_ll, raw_sl = ll_meta.get("inst_light_link"), ll_meta.get("inst_shadow_link")
  return (raw_ll if isinstance(raw_ll, list) else None), (raw_sl if isinstance(raw_sl, list) else None)


def _merge_groups(
  scene: Scene,
  inst_ll: list[Json] | None,
  inst_sl: list[Json] | None,
  keep: frozenset[int],
  *,
  prepare_material_swaps: bool,
) -> list[list[int]]:
  """Partitions eligible static rigid mesh instances (not of the meshes `keep`) into mergeable
  chunks of size >= 2. With `prepare_material_swaps`, all roots may be selected by each row."""
  inst, hm, mats = scene.instances, scene.meshes, scene.materials
  n, nmat = len(inst), len(mats)
  kind = np.asarray(inst.kind, np.int64)
  mesh_col = np.asarray(inst.mesh, np.int64)
  mat_col = np.asarray(inst.material, np.int64)
  flags_col = np.asarray(inst.flags, np.int64)
  label_col = np.asarray(inst.label, np.int64)
  prim_col = np.asarray(inst.prim, np.int64)
  segment_col = np.asarray(inst.segment, np.int64)
  body_col = np.asarray(inst.body, np.int64)
  color_col = np.asarray(inst.color, np.float32).reshape(n, 4)
  xform_col = np.asarray(inst.xform, np.float64).reshape(n, 3, 4)
  panel_instances = {int(x) for x in np.asarray(scene.lights.instance, np.int64).tolist() if x >= 0}
  alpha_mode = np.asarray(mats.ext_alpha_mode, np.int64) if nmat else np.zeros(0, np.int64)
  trans_w = np.asarray(mats.transmission_weight, np.float64) if nmat else np.zeros(0, np.float64)
  tri_num, vert_num = np.asarray(hm.tri_num, np.int64), np.asarray(hm.vert_num, np.int64)
  # These source attributes belong to the mesh's object space, not a world-space merge.
  original = (
    (np.asarray(hm.tangent_num) > 0) | (np.asarray(hm.tangent1_num) > 0)
    | (np.asarray(hm.object_normal_num) > 0) | (np.asarray(hm.undisplaced_normal_num) > 0)
  )
  # Instances whose material's graph reads their source object's frame (`reads_source_frame`):
  # their own transform carries it.
  graph = scene.graph
  source_frame = [graph is not None and m < graph.nmaterial and graph.reads_source_frame(m) for m in range(nmat)]
  if prepare_material_swaps and any(source_frame):
    return []
  uv_bucket_cache: dict[int, tuple[tuple[int, int], tuple[int, int]]] = {}
  groups: dict[tuple[object, ...], list[int]] = {}
  for i in range(n):
    m = int(mesh_col[i])
    if kind[i] != int(InstanceKind.MESH) or not (0 <= m < len(hm)) or tri_num[m] <= 0 or vert_num[m] <= 0 or m in keep:
      continue
    if original[m] or (0 <= int(mat_col[i]) < nmat and source_frame[int(mat_col[i])]):
      continue
    if (flags_col[i] & int(InstanceFlags.VISIBLE)) == 0 or i in panel_instances:
      continue
    mid = int(mat_col[i])
    if 0 <= mid < nmat and (alpha_mode[mid] == int(AlphaMode.BLEND) or trans_w[mid] > 0.0):
      continue
    if abs(float(np.linalg.det(xform_col[i, :, :3]))) < _DEGENERATE_DET:
      continue
    buckets = uv_bucket_cache.get(m)
    if buckets is None:
      buckets = (
        _uv_bucket(hm.uvs, int(hm.uv_adr[m]), int(hm.uv_num[m])),
        _uv_bucket(hm.uvs, int(hm.uv1_adr[m]), int(hm.uv1_num[m])),
      )
      uv_bucket_cache[m] = buckets
    key = (
      mid,
      color_col[i].tobytes(),
      int(flags_col[i]),
      int(label_col[i]),
      # The source object and segment id: a merged instance keeps its first member's.
      int(prim_col[i]),
      int(segment_col[i]),
      int(body_col[i]),
      inst_ll[i] if (inst_ll is not None and i < len(inst_ll)) else None,
      inst_sl[i] if (inst_sl is not None and i < len(inst_sl)) else None,
      bool(hm.normal_num[m] > 0),
      bool(hm.uv_num[m] > 0),
      bool(hm.uv1_num[m] > 0),
      bool(hm.color_num[m] > 0),
      buckets[0],
      buckets[1],
    )
    groups.setdefault(key, []).append(i)
  chunks: list[list[int]] = []
  for members in groups.values():
    if len(members) < 2:
      continue
    cur: list[int] = []
    cur_t = cur_v = 0
    for i in members:
      m = int(mesh_col[i])
      nt, nv = int(tri_num[m]), int(vert_num[m])
      if cur and (cur_t + nt > _MAX_MERGED_TRIS or cur_v + nv > _MAX_MERGED_TRIS):
        if len(cur) >= 2:
          chunks.append(cur)
        cur, cur_t, cur_v = [i], nt, nv
      else:
        cur.append(i)
        cur_t += nt
        cur_v += nv
    if len(cur) >= 2:
      chunks.append(cur)
  return chunks


def _append_mesh_row(pools: _Pools, row: tuple[int, ...], aabb: np.ndarray) -> int:
  """Appends one per-mesh header row to `pools`; returns the new mesh index."""
  mid_out = pools.sizes["vert_adr"]
  names = (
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
    *(f"{name}_{ending}" for name in ORIGINAL_NORMALS for ending in ("adr", "num")),
  )
  for col_name, val in zip(names, row, strict=True):
    pools.append(col_name, np.array([val], np.int32))
  pools.append("aabb", aabb.reshape(1, 2, 3).astype(np.float32))
  return mid_out


def _copy_kept_meshes(pools: _Pools, hm: HostMeshes, kept_mesh_ids: list[int]) -> dict[int, int]:
  """Copies unmerged live meshes into compacted `pools`; returns `old_mesh_id -> new_mesh_id`."""
  mapping: dict[int, int] = {}
  for m in kept_mesh_ids:
    va0, vn = int(hm.vert_adr[m]), int(hm.vert_num[m])
    ta0, tn = int(hm.tri_adr[m]), int(hm.tri_num[m])
    na0, nn = int(hm.normal_adr[m]), int(hm.normal_num[m])
    ua0, un = int(hm.uv_adr[m]), int(hm.uv_num[m])
    u1a0, u1n = int(hm.uv1_adr[m]), int(hm.uv1_num[m])
    ca0, cn = int(hm.color_adr[m]), int(hm.color_num[m])
    va = pools.append("points", hm.points[va0 : va0 + vn])
    ta = pools.append("tris", hm.tris[ta0 : ta0 + tn])
    na = pools.append("normals", hm.normals[na0 : na0 + nn]) if nn > 0 else 0
    pools.append("normal_idx", hm.normal_idx[ta0 : ta0 + tn])
    ua = pools.append("uvs", hm.uvs[ua0 : ua0 + un]) if un > 0 else 0
    pools.append("uv_idx", hm.uv_idx[ta0 : ta0 + tn])
    u1a = pools.append("uvs", hm.uvs[u1a0 : u1a0 + u1n]) if u1n > 0 else 0
    pools.append("uv1_idx", hm.uv1_idx[ta0 : ta0 + tn])
    ca = pools.append("colors", hm.colors[ca0 : ca0 + cn]) if cn > 0 else 0
    pools.append("color_idx", hm.color_idx[ta0 : ta0 + tn])
    ga0, gn = int(hm.tangent_adr[m]), int(hm.tangent_num[m])
    g1a0, g1n = int(hm.tangent1_adr[m]), int(hm.tangent1_num[m])
    ga = pools.append("tangents", hm.tangents[ga0 : ga0 + gn]) if gn > 0 else 0
    pools.append("tangent_idx", hm.tangent_idx[ta0 : ta0 + tn])
    g1a = pools.append("tangents", hm.tangents[g1a0 : g1a0 + g1n]) if g1n > 0 else 0
    pools.append("tangent1_idx", hm.tangent1_idx[ta0 : ta0 + tn])
    original: list[int] = []
    for name in ORIGINAL_NORMALS:
      aaa, count = int(getattr(hm, f"{name}_adr")[m]), int(getattr(hm, f"{name}_num")[m])
      dst = pools.append(f"{name}s", getattr(hm, f"{name}s")[aaa : aaa + count]) if count else 0
      pools.append(f"{name}_idx", getattr(hm, f"{name}_idx")[ta0 : ta0 + tn])
      original.extend((dst, count))
    row = (va, vn, ta, tn, na, nn, ua, un, u1a, u1n, ca, cn, ga, gn, g1a, g1n, *original)
    mapping[m] = _append_mesh_row(pools, row, np.asarray(hm.aabb[m]))
  return mapping


def _bake_merged_chunk(
  pools: _Pools,
  hm: HostMeshes,
  chunk: list[int],
  mesh_col: Column[np.int64],
  xform_col: Matrices[np.float64, 3, 4],
) -> int:
  """Bakes one mergeable instance chunk into world-space triangles in `pools`."""
  first_m = int(mesh_col[chunk[0]])
  has_n, has_u0, has_u1, has_c = (
    int(hm.normal_num[first_m]) > 0,
    int(hm.uv_num[first_m]) > 0,
    int(hm.uv1_num[first_m]) > 0,
    int(hm.color_num[first_m]) > 0,
  )
  va_base, ta_base = pools.sizes["points"], pools.sizes["tris"]
  na_base = pools.sizes["normals"] if has_n else 0
  ua_base = pools.sizes["uvs"] if has_u0 else 0
  ca_base = pools.sizes["colors"] if has_c else 0
  v_off = n_off = u0_off = u1_off = c_off = 0
  u1_chunks: list[np.ndarray] = []
  bb_min, bb_max = np.full(3, np.inf, np.float64), np.full(3, -np.inf, np.float64)
  for i in chunk:
    m = int(mesh_col[i])
    va0, vn = int(hm.vert_adr[m]), int(hm.vert_num[m])
    ta0, tn = int(hm.tri_adr[m]), int(hm.tri_num[m])
    a_mat, t_vec = xform_col[i, :, :3], xform_col[i, :, 3]
    pts_w = np.asarray(hm.points[va0 : va0 + vn], np.float64) @ a_mat.T + t_vec
    bb_min, bb_max = np.minimum(bb_min, pts_w.min(axis=0)), np.maximum(bb_max, pts_w.max(axis=0))
    pools.append("points", pts_w.astype(np.float32))
    winding = [0, 2, 1] if float(np.linalg.det(a_mat)) < 0.0 else [0, 1, 2]
    pools.append("tris", np.asarray(hm.tris[ta0 : ta0 + tn], np.int32)[:, winding] + v_off)
    v_off += vn
    if has_n:
      na0, nn = int(hm.normal_adr[m]), int(hm.normal_num[m])
      n_w = np.asarray(hm.normals[na0 : na0 + nn], np.float64) @ np.linalg.inv(a_mat)
      n_w /= np.maximum(np.linalg.norm(n_w, axis=1, keepdims=True), _MIN_NORMAL_LENGTH)
      pools.append("normals", n_w.astype(np.float32))
      pools.append("normal_idx", np.asarray(hm.normal_idx[ta0 : ta0 + tn], np.int32)[:, winding] + n_off)
      n_off += nn
    else:
      pools.append("normal_idx", np.full((tn, 3), -1, np.int32))
    if has_u0:
      ua0, un = int(hm.uv_adr[m]), int(hm.uv_num[m])
      pools.append("uvs", hm.uvs[ua0 : ua0 + un])
      pools.append("uv_idx", np.asarray(hm.uv_idx[ta0 : ta0 + tn], np.int32)[:, winding] + u0_off)
      u0_off += un
    else:
      pools.append("uv_idx", np.full((tn, 3), -1, np.int32))
    if has_u1:
      u1a0, u1n = int(hm.uv1_adr[m]), int(hm.uv1_num[m])
      u1_chunks.append(np.asarray(hm.uvs[u1a0 : u1a0 + u1n], np.float32))
      pools.append("uv1_idx", np.asarray(hm.uv1_idx[ta0 : ta0 + tn], np.int32)[:, winding] + u1_off)
      u1_off += u1n
    else:
      pools.append("uv1_idx", np.full((tn, 3), -1, np.int32))
    if has_c:
      ca0, cn = int(hm.color_adr[m]), int(hm.color_num[m])
      pools.append("colors", hm.colors[ca0 : ca0 + cn])
      pools.append("color_idx", np.asarray(hm.color_idx[ta0 : ta0 + tn], np.int32)[:, winding] + c_off)
      c_off += cn
    else:
      pools.append("color_idx", np.full((tn, 3), -1, np.int32))
    pools.append("tangent_idx", np.full((tn, 3), -1, np.int32))
    pools.append("tangent1_idx", np.full((tn, 3), -1, np.int32))
    for name in ORIGINAL_NORMALS:
      pools.append(f"{name}_idx", np.full((tn, 3), -1, np.int32))
  u1a_base = pools.sizes["uvs"] if has_u1 else 0
  for u1_part in u1_chunks:
    pools.append("uvs", u1_part)
  row = (
    va_base,
    v_off,
    ta_base,
    pools.sizes["tris"] - ta_base,
    na_base,
    n_off,
    ua_base,
    u0_off,
    u1a_base,
    u1_off,
    ca_base,
    c_off,
    0,
    0,
    0,
    0,
    *(0 for _ in range(2 * len(ORIGINAL_NORMALS))),
  )
  return _append_mesh_row(pools, row, np.stack([bb_min, bb_max]))


def _compact_instances(
  scene: Scene,
  kept_insts: list[int],
  chunks: list[list[int]],
  old_mesh_to_new: dict[int, int],
  chunk_mesh_ids: list[int],
  inst_ll: list[Json] | None,
  inst_sl: list[Json] | None,
) -> tuple[HostInstances, HostLights, dict[str, Json]]:
  """Builds compacted `Instances` plus remapped `Lights` and `meta`."""
  inst = scene.instances
  n = len(inst)
  n_new = len(kept_insts) + len(chunks)
  old_to_new = np.full(n, -1, np.int32)
  for dst, src in enumerate(kept_insts):
    old_to_new[src] = dst
  for c_idx, ch in enumerate(chunks):
    old_to_new[ch] = len(kept_insts) + c_idx

  inst_arrays = {name: np.asarray(a) for name, a in inst.arrays().items()}
  kept_arr = np.array(kept_insts, np.int64)
  reps = np.array([ch[0] for ch in chunks], np.int64)
  new_cols: dict[str, Array] = {}
  for col_name in HostInstances.SCHEMA:
    src_col = inst_arrays[col_name]
    out_col = np.empty((n_new, *src_col.shape[1:]), src_col.dtype)
    if len(kept_arr):
      out_col[: len(kept_arr)] = src_col[kept_arr]
    out_col[len(kept_arr) :] = src_col[reps]
    new_cols[col_name] = out_col

  kind = np.asarray(inst.kind, np.int64)
  mesh_col = np.asarray(inst.mesh, np.int64)
  for dst, src in enumerate(kept_insts):
    if kind[src] == int(InstanceKind.MESH) and int(mesh_col[src]) in old_mesh_to_new:
      new_cols["mesh"][dst] = old_mesh_to_new[int(mesh_col[src])]
  ident = np.c_[np.eye(3, dtype=np.float32), np.zeros(3, dtype=np.float32)]
  for c_idx, mid_new in enumerate(chunk_mesh_ids):
    dst = len(kept_arr) + c_idx
    new_cols["mesh"][dst] = mid_new
    new_cols["xform"][dst] = ident
    new_cols["source"][dst] = -1
  new_instances = dataclasses.replace(inst, **new_cols)

  new_lights = scene.lights
  light_inst = np.asarray(scene.lights.instance, np.int32)
  if np.any(light_inst >= 0):
    remapped = np.where(light_inst >= 0, old_to_new[np.maximum(light_inst, 0)], -1).astype(np.int32)
    new_lights = dataclasses.replace(scene.lights, instance=remapped)
  new_meta = scene.meta
  ll_meta = scene.meta.get("light_linking")
  if isinstance(ll_meta, dict) and ll_meta and (inst_ll is not None or inst_sl is not None):
    ll_copy: dict[str, Json] = dict(ll_meta)
    default_mask: Json = 0xFFFFFFFFFFFFFFFF
    for key_name, raw_list in (("inst_light_link", inst_ll), ("inst_shadow_link", inst_sl)):
      if raw_list is not None:
        remapped_ll: list[Json] = [raw_list[i] if i < len(raw_list) else default_mask for i in kept_insts]
        remapped_ll.extend(raw_list[ch[0]] if ch[0] < len(raw_list) else default_mask for ch in chunks)
        ll_copy[key_name] = remapped_ll
    new_meta = {**scene.meta, "light_linking": ll_copy}
  return new_instances, new_lights, new_meta


def merge_static_meshes(
  scene: Scene, *, report: LoadReport, keep: frozenset[int] = frozenset(), prepare_material_swaps: bool = False
) -> Scene:
  """Bit-exact Tier A static rigid mesh merging at upload time (`SceneOptions.merge_static_meshes`).

  Groups visible, non-panel, opaque/mask non-transmissive static rigid triangle-mesh instances (of
  meshes without a tangent layer, of materials whose graph reads no source object frame,
  `GraphProgram.reads_source_frame`: their tangent spaces, Object coordinates and object-space
  normals stand in their own object space) that
  share identical `(material, color, flags, label, prim, segment, body, light_linking,
  attribute_presence, uv_bucket)` (the parts of one source object with one segment id: a merge keeps
  every object's identity), bakes each group's transforms into world-space triangles/normals
  (reversing winding for mirrors), and compacts the host mesh pools so zero dead geometry is
  uploaded. Unmerged instances (primitives, hidden, blended/transmissive, panel lights, singletons)
  stay untouched and `Lights.instance` / `meta["light_linking"]` indices are remapped cleanly.
  The meshes `keep` (writable meshes) are neither merged nor dropped: their rows are renumbered
  like every kept mesh's, in `meta["dynamic_meshes"]` too. With `prepare_material_swaps`, any
  available source-frame reader rules out merging, even if not yet selected.
  """
  return merge_static_meshes_with_rows(scene, report=report, keep=keep, prepare_material_swaps=prepare_material_swaps)[0]


def merge_static_meshes_with_rows(
  scene: Scene, *, report: LoadReport, keep: frozenset[int], prepare_material_swaps: bool
) -> tuple[Scene, int | None]:
  """`merge_static_meshes` and the first resulting merged instance row (None if none merged)."""
  inst, hm = scene.instances, scene.meshes
  n = len(inst)
  if n < 2 or len(hm) == 0:
    return scene, None
  inst_ll, inst_sl = _light_link_lists(scene)
  chunks = _merge_groups(scene, inst_ll, inst_sl, keep, prepare_material_swaps=prepare_material_swaps)
  if not chunks:
    return scene, None

  merged_set = {i for ch in chunks for i in ch}
  kind = np.asarray(inst.kind, np.int64)
  mesh_col = np.asarray(inst.mesh, np.int64)
  xform_col = np.asarray(inst.xform, np.float64).reshape(n, 3, 4)
  kept_insts = [i for i in range(n) if i not in merged_set]
  kept_mesh_ids = sorted(
    {int(mesh_col[i]) for i in kept_insts if kind[i] == int(InstanceKind.MESH) and 0 <= mesh_col[i] < len(hm)} | keep
  )

  # Pre-compute exact output pool sizes and check int32 bounds before allocating.
  all_m = [*kept_mesh_ids, *(int(mesh_col[i]) for ch in chunks for i in ch)]
  total_v = sum(int(hm.vert_num[m]) for m in all_m)
  total_t = sum(int(hm.tri_num[m]) for m in all_m)
  total_n = sum(int(hm.normal_num[m]) for m in all_m)
  total_u = sum(int(hm.uv_num[m]) + int(hm.uv1_num[m]) for m in all_m)
  total_c = sum(int(hm.color_num[m]) for m in all_m)
  total_g = sum(int(hm.tangent_num[m]) + int(hm.tangent1_num[m]) for m in kept_mesh_ids)
  original_rows = {f"{name}s": sum(int(getattr(hm, f"{name}_num")[m]) for m in kept_mesh_ids) for name in ORIGINAL_NORMALS}
  if max(total_v, total_t, total_n, total_u, total_c, total_g, *original_rows.values()) > _MAX_POOL_ROWS:
    return scene, None

  empty_hm: dict[str, Array] = {
    name: np.empty((0, *np.asarray(a).shape[1:]), np.asarray(a).dtype) for name, a in hm.arrays().items()
  }
  pools = _Pools.grown(
    empty_hm,
    {
      **dict.fromkeys(_MESH_COLUMNS, len(kept_mesh_ids) + len(chunks)),
      "points": total_v,
      "tris": total_t,
      "normals": total_n,
      "normal_idx": total_t,
      "uvs": total_u,
      "uv_idx": total_t,
      "uv1_idx": total_t,
      "colors": total_c,
      "color_idx": total_t,
      "tangents": total_g,
      "tangent_idx": total_t,
      "tangent1_idx": total_t,
      **original_rows,
      **{f"{name}_idx": total_t for name in ORIGINAL_NORMALS},
    },
  )
  old_mesh_to_new = _copy_kept_meshes(pools, hm, kept_mesh_ids)
  chunk_mesh_ids = [_bake_merged_chunk(pools, hm, ch, mesh_col, xform_col) for ch in chunks]
  new_instances, new_lights, new_meta = _compact_instances(
    scene, kept_insts, chunks, old_mesh_to_new, chunk_mesh_ids, inst_ll, inst_sl
  )
  new_meta = {k: v for k, v in new_meta.items() if k not in ("morton_reordered", "mesh_digests", "mesh_radii")}
  if keep:
    new_meta["dynamic_meshes"] = [
      {**d, "meshes": [old_mesh_to_new[int(m)] for m in d["meshes"]]}  # type: ignore[index, union-attr]
      for d in scene.meta["dynamic_meshes"]  # type: ignore[union-attr]
    ]
  report.count("gpu.instances_merged", len(merged_set) - len(chunks))
  report.count("gpu.meshes_merged", len(chunks))
  return dataclasses.replace(
    scene,
    meshes=pools.table(),
    instances=new_instances,
    lights=new_lights,
    meta=new_meta,
  ), len(kept_insts)
