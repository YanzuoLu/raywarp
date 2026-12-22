"""Writable meshes in the upload (`SceneBuilder.add_dynamic_mesh`, `scene.meta["dynamic_meshes"]`).

The upload keeps a writable mesh as declared: no merge, Morton reorder, LOD or panel-light fit
touches its rows (`writable_rows`), and a stretched instance reads a copy of its asset's sub-slots
with the rest of its stretch baked in, one copy per distinct (asset, rest), as
`meshes.bake_stretches` copies a static mesh (`bake_stretches`; the copies get every update of the
asset). `place` then moves the
writable rows' data behind the static meshes' at the end of every host pool, each copy with
segments sized for its asset (`WritableAsset.slot_sizes`), its corner rows the identity
(`gpu_scene/writable.py`): the core pools hold the slots the Renderer rewrites
(`gpu_scene/dynamic_meshes.py`).
"""

from __future__ import annotations

import dataclasses
from typing import Final

import numpy as np

from raywarp.core.pipeline.gpu_scene.writable import (
  CORNER_POOLS,
  Geometry,
  WritableAsset,
  WritableCopy,
  WritableMeshes,
  bake,
  layout,
)
from raywarp.core.pipeline.upload.meshes import split_transforms
from raywarp.scene.build.mesh_pool import MeshPool
from raywarp.scene.model.mesh_update import (
  CORNER_ATTRIBUTES,
  DYNAMIC_CORNER_COLUMNS,
  MeshCapacity,
  MeshUpdate,
  decode_parts,
  dynamic_parts,
  encode_parts,
)
from raywarp.scene.model.scene import Scene, validate_dynamic_declaration
from raywarp.scene.model.tables import ORIGINAL_NORMALS, SPARSE_ROWS
from raywarp.scene.model.tables import Meshes as HostMeshes
from raywarp.scene.model.types import InstanceFlags, InstanceKind

# A stretch within this of the identity is none (`meshes._STRETCH_TOL`).
_STRETCH_TOL: Final = 1e-5
# Decimals a baked rest is rounded to before copies are shared (`meshes._STRETCH_DECIMALS`).
_STRETCH_DECIMALS: Final = 6
# A stretch whose largest entry is below this hides its instance (`meshes._ZERO_SCALE_TOL`).
_ZERO_SCALE_TOL: Final = 1.0e-12
# A stretch determinant below this is singular (`meshes._DEGENERATE_DET`).
_DEGENERATE_DET: Final = 1.0e-30
# Host pool of each corner attribute, and the per-triangle corner index column of it.
_POOLS: Final = {
  "normals": ("normals", "normal_idx"),
  "uv0": ("uvs", "uv_idx"),
  "uv1": ("uvs", "uv1_idx"),
  "colors": ("colors", "color_idx"),
  "tangents": ("tangents", "tangent_idx"),
  "tangents1": ("tangents", "tangent1_idx"),
  **{f"{name}s": (f"{name}s", f"{name}_idx") for name in ORIGINAL_NORMALS},
}
# The per-mesh (address, count) columns of each corner attribute.
_COLUMNS: Final = {name: (f"{stem}_adr", f"{stem}_num") for name, stem in DYNAMIC_CORNER_COLUMNS.items()}
# Value of a pool row nothing wrote yet (others: 0).
_FILL: Final = {"colors": 1.0}
# The per-triangle corner index columns of the host mesh table.
_FACE_COLUMNS: Final = ("normal_idx", "uv_idx", *SPARSE_ROWS)
# The host pool of each device pool (`gpu_scene.writable.Layout.size`).
_HOST_POOLS: Final = {"vert": "points", "face": "tris", **{CORNER_POOLS[name]: pool for name, (pool, _) in _POOLS.items()}}


def writable_rows(scene: Scene) -> frozenset[int]:
  """The host mesh rows of the scene's writable meshes (none without a declaration)."""
  entries = scene.meta.get("dynamic_meshes") or []
  return frozenset(int(m) for d in entries for m in d["meshes"])  # type: ignore[index, union-attr]


def declared(scene: Scene) -> tuple[WritableAsset, ...]:
  """The scene's writable assets (`scene.meta["dynamic_meshes"]` and their rows' data), each with
  its own rows as its only copy."""
  hm = scene.meshes
  out: list[WritableAsset] = []
  for d in scene.meta.get("dynamic_meshes") or []:  # type: ignore[union-attr]
    materials = tuple(int(m) for m in d["materials"])  # type: ignore[index, union-attr]
    meshes = tuple(int(m) for m in d["meshes"])  # type: ignore[index, union-attr]
    attributes = validate_dynamic_declaration(hm, d)
    part = decode_parts(str(d["parts"]))  # type: ignore[index]
    cap = d.get("capacity")  # type: ignore[union-attr]
    capacity = None if cap is None else MeshCapacity(int(cap["vertices"]), tuple(int(n) for n in cap["triangles"]))  # type: ignore[index]
    first = meshes[0]
    va, nv = int(hm.vert_adr[first]), int(hm.vert_num[first])
    positions = np.asarray(hm.points[va : va + nv], np.float32)
    generated_adr = int(hm.generated_adr[first])
    generated = hm.generated[max(generated_adr, 0) : max(generated_adr, 0) + nv] if d.get("generated") else None
    sorted_tris = np.concatenate(
      [
        np.asarray(hm.tris[int(hm.tri_adr[m]) : int(hm.tri_adr[m]) + int(hm.tri_num[m])], np.int32).reshape(-1, 3)
        for m in meshes
      ]
    )
    order = np.argsort(part, kind="stable")
    triangles = np.empty_like(sorted_tris)
    triangles[order] = sorted_tris
    ntri = len(triangles)
    corners: dict[str, np.ndarray] = {}
    for name, width in CORNER_ATTRIBUTES:
      if name not in attributes:
        continue
      pool = _POOLS[name][0]
      adr = int(getattr(hm, _COLUMNS[name][0])[first])
      corners[name] = np.asarray(getattr(hm, pool)[adr : adr + 3 * ntri], np.float32).reshape(ntri, 3, width)
    initial = MeshUpdate(
      int(d["asset"]),  # type: ignore[index, arg-type]
      positions,
      triangles=triangles,
      material=np.asarray(materials, np.int32)[part] if len(materials) > 1 else None,
      generated=generated,
      **corners,
    )
    out.append(
      WritableAsset(
        asset=initial.asset,
        owner=int(d.get("owner", initial.asset)),  # type: ignore[union-attr, arg-type]
        materials=materials,
        attributes=attributes,
        capacity=capacity,
        initial=initial,
        copies=(WritableCopy(shape=np.eye(3), rows=meshes),),
      )
    )
  return tuple(out)


def bake_stretches(scene: Scene, assets: tuple[WritableAsset, ...], *, scaled: bool) -> tuple[Scene, tuple[WritableAsset, ...]]:
  """`scene` with each instance of a writable mesh whose stretch S has a rest S / s (`scaled`:
  `Binding.scaled_poses`; without it, S itself, as in `meshes.bake_stretches`) reading the copy
  of its asset for that rest, its transform s R (without `scaled`: R). A singular stretch is
  baked as it is (flattening the copy), a zero one left to `meshes.bake_stretches` (a hidden
  instance). The copies are new host mesh rows without data (`place` writes it); returns the
  assets with their copies."""
  inst = scene.instances
  if not assets or not len(inst):
    return scene, assets
  sub_slot = {m: (k, j) for k, asset in enumerate(assets) for j, m in enumerate(asset.copies[0].rows)}
  mesh = np.asarray(inst.mesh, np.int64).copy()
  kind = np.asarray(inst.kind, np.int64)
  xf = split_transforms(inst.xform)
  xform = np.array(inst.xform, np.float32)
  shapes: list[dict[tuple[float, ...], np.ndarray]] = [{} for _ in assets]
  reads: list[tuple[int, int, tuple[float, ...], int]] = []  # (instance, asset, rest key, sub-slot)
  for i in np.flatnonzero((kind == int(InstanceKind.MESH)) & np.isin(mesh, list(sub_slot))).tolist():
    stretch = xf.stretch[i]
    if np.max(np.abs(stretch)) < _ZERO_SCALE_TOL:
      continue
    det = abs(float(np.linalg.det(stretch)))
    s = 1.0 if det < _DEGENERATE_DET or not scaled else float(np.cbrt(det))
    shape = np.rint(stretch / s * 10.0**_STRETCH_DECIMALS) / 10.0**_STRETCH_DECIMALS
    if np.all(np.abs(shape - np.eye(3)) <= _STRETCH_TOL):
      continue
    xform[i, :, :3] = xf.rot[i] * (s if abs(s - 1.0) > _STRETCH_TOL else 1.0)
    k, j = sub_slot[int(mesh[i])]
    key = tuple(shape.reshape(-1).tolist())
    shapes[k].setdefault(key, shape)
    reads.append((i, k, key, j))
  if not reads:
    return scene, assets
  hm = scene.meshes
  base = len(hm)
  out: list[WritableAsset] = []
  row_of: dict[tuple[int, tuple[float, ...]], tuple[int, ...]] = {}
  for k, asset in enumerate(assets):
    added: list[WritableCopy] = []
    for key, shape in shapes[k].items():
      row_ids = tuple(range(base, base + len(asset.materials)))
      base += len(asset.materials)
      row_of[(k, key)] = row_ids
      added.append(WritableCopy(shape=shape, rows=row_ids))
    out.append(dataclasses.replace(asset, copies=(*asset.copies, *added)))
  for i, k, key, j in reads:
    mesh[i] = row_of[(k, key)][j]
  arrays = {name: np.asarray(a) for name, a in hm.arrays().items()}
  for name, a in arrays.items():
    if name.endswith(("_adr", "_num")) or name in ("aabb", "generated_displaced"):
      arrays[name] = np.concatenate([a, np.full((base - len(hm), *a.shape[1:]), -1 if name == "generated_adr" else 0, a.dtype)])
  instances = dataclasses.replace(inst, mesh=mesh.astype(np.int32), xform=xform)
  return dataclasses.replace(scene, meshes=HostMeshes.from_columns(arrays), instances=instances), tuple(out)


def place(scene: Scene, assets: tuple[WritableAsset, ...]) -> Scene:
  """`scene` with the writable rows' data at the end of every host pool, behind the other rows'
  (whose addresses shift down by the writable data removed before them), in segments sized by
  each asset's `slot_sizes` (`gpu_scene.writable.layout`) holding its initial geometry
  (`writable.bake`): a copy's vertices, a sub-slot's triangles, the identity corner rows of every
  attribute the asset carries (the others -1) and its corner values (a sub-slot without triangles:
  one row, the attribute still present). Rows past the geometry are zeros (colors: ones)."""
  hm = scene.meshes
  arrays = {name: np.asarray(a) for name, a in hm.arrays().items()}
  writable = [m for asset in assets for copy in asset.copies for m in copy.rows]
  drop = {pool: np.zeros(len(arrays[pool]), bool) for pool in _HOST_POOLS.values()}
  for m in writable:
    for pool, (adr, num) in (
      ("points", ("vert_adr", "vert_num")),
      ("tris", ("tri_adr", "tri_num")),
      *((_POOLS[a][0], _COLUMNS[a]) for a in _POOLS),
    ):
      a, n = int(arrays[adr][m]), int(arrays[num][m])
      drop[pool][a : a + n] = True
  static = np.ones(len(hm), bool)
  static[writable] = False
  out = {
    name: a.copy() for name, a in arrays.items() if name.endswith(("_adr", "_num")) or name in ("aabb", "generated_displaced")
  }
  shift = {pool: np.concatenate([[0], np.cumsum(mask)]) for pool, mask in drop.items()}
  for adr, pool in (
    ("vert_adr", "points"), ("tri_adr", "tris"),
    *((_COLUMNS[name][0], pool) for name, (pool, _) in _POOLS.items()),
  ):
    col = out[adr].astype(np.int64)
    col[static] -= shift[pool][np.clip(col[static], 0, len(drop[pool]))]
    out[adr] = col.astype(np.int32)
  vcap: list[int] = []
  fcap: list[int] = []
  for asset in assets:
    nvert, ntri = asset.slot_sizes()
    vcap += [nvert] * len(asset.copies)
    fcap += list(ntri) * len(asset.copies)
  tail = {key: int((~drop[pool]).sum()) for key, pool in _HOST_POOLS.items()}
  lay = layout(assets, vcap, fcap, tail)
  pools = {
    pool: np.full((lay.size[key], *arrays[pool].shape[1:]), _FILL.get(pool, 0), arrays[pool].dtype)
    for key, pool in _HOST_POOLS.items()
  }
  for column in _FACE_COLUMNS:
    pools[column] = np.full((lay.size["face"], 3), -1, np.int32)
  for key, pool in _HOST_POOLS.items():
    pools[pool][: tail[key]] = arrays[pool][~drop[pool]]
  for column in _FACE_COLUMNS:
    pools[column][: tail["face"]] = arrays[column][~drop["tris"]]
  pools["tris"][tail["face"] :] = 0
  q = k = 0
  for asset in assets:
    geo = Geometry.of(asset.initial, asset.materials, copy_generated=False)
    generated_adr = out["generated_adr"][asset.copies[0].rows[0]]
    for copy in asset.copies:
      positions, parts = bake(geo, copy.shape)
      vb = int(lay.vert[q])
      q += 1
      pools["points"][vb : vb + len(positions)] = positions
      lo, hi = (positions.min(axis=0), positions.max(axis=0)) if len(positions) else (np.zeros(3), np.zeros(3))
      for m, part in zip(copy.rows, parts, strict=True):
        fb, cap, t = int(lay.face[k]), int(lay.fcap[k]), len(part.triangles)
        out["vert_adr"][m], out["vert_num"][m] = vb, len(positions)
        out["generated_adr"][m] = generated_adr
        out["tri_adr"][m], out["tri_num"][m] = fb, t
        out["aabb"][m] = np.stack([lo, hi])
        pools["tris"][fb : fb + t] = part.triangles
        for name, width in CORNER_ATTRIBUTES:
          pool, column = _POOLS[name]
          adr, num = _COLUMNS[name]
          base = int(lay.corner[name][k])
          if base < 0:
            out[adr][m], out[num][m] = 0, 0
            continue
          pools[column][fb : fb + cap] = np.arange(3 * cap, dtype=np.int32).reshape(cap, 3)
          values = part.corners[name].reshape(-1, width)
          pools[pool][base : base + len(values)] = values
          out[adr][m], out[num][m] = base, max(len(values), 1)
        k += 1
  meta = {k: v for k, v in scene.meta.items() if k not in ("mesh_digests", "mesh_radii")}
  return dataclasses.replace(scene, meshes=HostMeshes.from_columns({**out, **pools, "generated": hm.generated}), meta=meta)


def tail_rows(scene: Scene, assets: tuple[WritableAsset, ...]) -> dict[str, int]:
  """The static rows of each device pool of a `place`d scene ("vert", "face", "normal", "uv",
  "color"): the first writable segment's address, or the pool's rows."""
  hm = scene.meshes
  first = {key: len(getattr(hm, pool)) for key, pool in _HOST_POOLS.items()}
  for asset in assets:
    for copy in asset.copies:
      for m in copy.rows:
        first["vert"] = min(first["vert"], int(hm.vert_adr[m]))
        first["face"] = min(first["face"], int(hm.tri_adr[m]))
        for name in asset.attributes:
          key = CORNER_POOLS[name]
          first[key] = min(first[key], int(getattr(hm, _COLUMNS[name][0])[m]))
  return first


def core_declaration(
  scene: Scene, assets: tuple[WritableAsset, ...], used: np.ndarray, *, second_set: bool,
  corner_rows: dict[str, int], tangent_sets: frozenset[int], original_sets: frozenset[int],
) -> WritableMeshes:
  """`Meshes.writable` with the final core rows and the expanded static corner prefix."""
  core = {int(h): k for k, h in enumerate(np.asarray(used).tolist())}
  out = tuple(
    dataclasses.replace(
      asset, copies=tuple(dataclasses.replace(c, rows=tuple(core.get(m, -1) for m in c.rows)) for c in asset.copies)
    )
    for asset in assets
  )
  return WritableMeshes(
    assets=out, tail=tail_rows(scene, assets) | corner_rows, second_set=second_set,
    tangent_sets=tangent_sets, original_sets=original_sets,
  )


def append_asset(
  scene: Scene, initial: MeshUpdate, *, materials: tuple[int, ...], owner: int, xform: np.ndarray
) -> tuple[Scene, dict[int, int]]:
  """`scene` with writable asset `initial.asset` added as `SceneBuilder.add_dynamic_mesh` declares
  one (no capacity: its slots grow), its `owner`, and one instance per sub-slot at `xform` ((3, 4))
  named `d<owner>_m<material>` (`Renderer.register_mesh`); returns the scene and material row ->
  mesh id.

  Raises:
    ValueError: for an asset the scene declares, a material row beyond its materials, or an
      update `add_dynamic_mesh` refuses.
  """
  entries = list(scene.meta.get("dynamic_meshes") or [])  # type: ignore[arg-type]
  if any(int(d["asset"]) == initial.asset for d in entries):  # type: ignore[index, arg-type]
    raise ValueError(f"register_mesh: asset {initial.asset} is a writable mesh of the scene already")
  if initial.triangles is None:
    raise ValueError("register_mesh: the initial MeshUpdate gives its triangles (an empty (0, 3) array: none)")
  if max(materials) >= len(scene.materials):
    raise ValueError(f"register_mesh: material rows {list(materials)}, the scene has {len(scene.materials)}")
  part = dynamic_parts(initial, materials, where="register_mesh")
  pool = MeshPool()
  added = pool.add_dynamic(initial, part, len(materials))
  extra = pool.table().arrays()
  hm = scene.meshes
  base = len(hm)
  for adr, pool_name in (
    ("vert_adr", "points"), ("tri_adr", "tris"),
    *((_COLUMNS[name][0], pool) for name, (pool, _) in _POOLS.items()),
  ):
    extra[adr] = np.asarray(extra[adr], np.int64) + len(getattr(hm, pool_name))
  address = np.asarray(extra["generated_adr"], np.int64)
  extra["generated_adr"] = np.where(address >= 0, address + len(hm.generated), -1)
  meshes = hm.concat(HostMeshes.from_columns(extra))
  inst = scene.instances
  n, k = len(inst), len(materials)
  rows = {
    "kind": np.full(k, int(InstanceKind.MESH), np.uint8),
    "mesh": np.asarray([base + int(m) for m in added], np.int32),
    "material": np.asarray(materials, np.int32),
    "size": np.zeros((k, 3), np.float32),
    "xform": np.repeat(np.asarray(xform, np.float32)[None], k, axis=0),
    "color": np.ones((k, 4), np.float32),
    "flags": np.full(k, int(InstanceFlags.DEFAULT), np.uint32),
    "segment": np.arange(n, n + k, dtype=np.int32),
    "source": np.full(k, -1, np.int32),
    "prim": np.arange(len(inst.strings("paths")), len(inst.strings("paths")) + k, dtype=np.int32),
    "body": np.full(k, -1, np.int32),
    "label": np.full(k, -1, np.int32),
  }
  strings = {"paths": [f"d{owner}_m{m}" for m in materials], "bodies": [], "labels": []}
  instances = inst.concat(type(inst).from_columns(rows, strings))
  ids = [base + int(m) for m in added]
  entries.append(
    {
      "asset": initial.asset,
      "owner": int(owner),
      "materials": list(materials),
      "meshes": ids,
      "attributes": sorted(initial.attributes()),
      "generated": initial.generated is not None,
      "parts": encode_parts(part),
      "capacity": None,
    }
  )
  meta = {key: v for key, v in scene.meta.items() if key not in ("morton_reordered", "mesh_digests", "mesh_radii")}
  meta["dynamic_meshes"] = entries
  return dataclasses.replace(scene, meshes=meshes, instances=instances, meta=meta), dict(zip(materials, ids, strict=True))
