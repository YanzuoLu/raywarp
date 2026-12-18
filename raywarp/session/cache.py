"""Content-hashed per-object, per-mesh, and per-texture cache for persistent rendering sessions.

Computes fast per-mesh, per-image, per-texture, per-material, and per-instance content digests so
an iterative daemon can:

* classify every incoming host `Scene` against the live GPU `Renderer` as `reused` (identical),
  `updated` (in-place pose / size / visibility / material scalar writes with zero upload or BLAS
  rebuild), `relit` (in-place light / spare-slot / environment scalar writes), or `rebuilt`
  (structural mesh / texture / topology change);
* reuse resident GPU textures (`wp.Texture2D`) and mesh BLASes (`wp.Mesh`) across structural
  rebuilds so changing 1 object or 1 texture out of N only uploads/rebuilds the 1 changed asset;
* transfer only changed mesh/image blobs over the Unix socket via content-addressed digests.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
from collections.abc import Generator, Mapping
from typing import TYPE_CHECKING, Final, Literal, final

import numpy as np

from raywarp.scene.model.lights import Lights
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.tables import Images, Meshes
from raywarp.scene.model.types import Array, InstanceFlags, InstanceKind, LightKind

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.pipeline.textures.uploader import CoreTexture

type ReuseKind = Literal["reused", "updated", "relit", "rebuilt"]

# Material columns that can be updated in place on a live Renderer via `PerWorld` without
# changing shader capabilities, texture bindings, or opacity/transmission topology.
_MUTABLE_MAT_COLS: Final = (
  "base_color",
  "base_metalness",
  "specular_weight",
  "specular_roughness",
  "specular_ior",
  "coat_weight",
  "coat_roughness",
  "coat_ior",
  "emission_luminance",
  "ext_alpha_cutoff",
  "ext_mirror",
)
# Material columns that affect shader capabilities, texture slots, or optics topology.
_TOPOLOGY_MAT_COLS: Final = (
  "base_weight",
  "specular_color",
  "transmission_weight",
  "transmission_color",
  "emission_color",
  "geometry_opacity",
  "geometry_thin_walled",
  "ext_alpha_mode",
  "ext_occlusion_strength",
  "ext_flags",
  "ext_anisotropy_rotation",
  "ext_wrap",
  "extras",
  "tex",
  "tex_channel",
  "tex_scale",
  "tex_bias",
  "uv_xform",
  "uv_set",
)
# Mesh row/pool columns kept per cached mesh blob.
_MESH_BLOB_KEYS: Final = (
  "points",
  "tris",
  "normals",
  "normal_idx",
  "uvs",
  "uv_idx",
  "uvs1",
  "uv1_idx",
  "colors",
  "color_idx",
  "aabb",
)


def _hash_arrays(*arrays: Array) -> bytes:
  """16-byte blake2b digest over one or more NumPy arrays (shape, dtype, raw bytes)."""
  h = hashlib.blake2b(digest_size=16)
  for arr in arrays:
    c = np.ascontiguousarray(arr)
    h.update(f"{c.shape}:{c.dtype.str};".encode())
    if c.nbytes:
      h.update(memoryview(c).cast("B"))
  return h.digest()


def _hash_mesh_row(meshes: Meshes, i: int) -> bytes:
  """16-byte content digest of mesh row `i` covering geometry and all per-corner attributes."""
  v = meshes.get(i)
  return _hash_arrays(
    v.points,
    v.tris,
    v.normals,
    v.normal_idx,
    v.uvs,
    v.uv_idx,
    v.uvs1,
    v.uv1_idx,
    v.colors,
    v.color_idx,
    meshes.aabb[i],
  )


def mesh_digests(scene: Scene) -> tuple[bytes, ...]:
  """Per-mesh 16-byte content digests (reuses `scene.meta['mesh_digests']` when available)."""
  n = scene.nmesh
  if n == 0:
    return ()
  meta_digests = scene.meta.get("mesh_digests")
  if isinstance(meta_digests, list) and len(meta_digests) == n:
    strs = [d for d in meta_digests if isinstance(d, str)]
    if len(strs) == n:
      return tuple(bytes.fromhex(d)[:16] for d in strs)
  meshes = scene.meshes
  return tuple(_hash_mesh_row(meshes, i) for i in range(n))


def image_digests(scene: Scene) -> tuple[bytes, ...]:
  """Per-image 16-byte content digests (reads `Images.digest` in O(1) without touching texels)."""
  n = scene.nimage
  if n == 0:
    return ()
  imgs = scene.images
  digests = np.asarray(imgs.digest)
  out: list[bytes] = []
  for i in range(n):
    row = digests[i]
    if row.any():
      out.append(row.tobytes()[:16])
    else:
      out.append(_hash_arrays(imgs.level(i, 0)))
  return tuple(out)


def texture_digests(scene: Scene, img_digests: tuple[bytes, ...]) -> tuple[bytes, ...]:
  """Per-texture 16-byte digests combining image content digest, colorspace, and wrap modes."""
  n = scene.ntexture
  if n == 0:
    return ()
  tex = scene.textures
  out: list[bytes] = []
  for i in range(n):
    img_id = int(tex.image[i])
    img_d = img_digests[img_id] if 0 <= img_id < len(img_digests) else b""
    h = hashlib.blake2b(digest_size=16)
    h.update(img_d)
    h.update(bytes((int(tex.colorspace[i]), int(tex.wrap[i, 0]), int(tex.wrap[i, 1]))))
    out.append(h.digest())
  return tuple(out)


def _material_topology_digest(scene: Scene, tex_digests: tuple[bytes, ...]) -> bytes:
  """Digest of all material shader-topology columns, extras, and bound texture content digests."""
  h = hashlib.blake2b(digest_size=16)
  mats = scene.materials
  h.update(f"nmat={len(mats)}:".encode())
  for col in _TOPOLOGY_MAT_COLS:
    arr = np.ascontiguousarray(getattr(mats, col))
    if arr.nbytes:
      h.update(memoryview(arr).cast("B"))
  for arr in scene.material_extras.arrays().values():
    c = np.ascontiguousarray(arr)
    if c.nbytes:
      h.update(memoryview(c).cast("B"))
  tex_ids = np.asarray(mats.tex, np.int32).reshape(-1)
  for tid in tex_ids.tolist():
    h.update(tex_digests[tid] if 0 <= tid < len(tex_digests) else b"\x00")
  extra_tids = np.asarray(scene.material_extras.tex, np.int32).reshape(-1)
  for tid in extra_tids.tolist():
    h.update(tex_digests[tid] if 0 <= tid < len(tex_digests) else b"\x00")
  return h.digest()


def _material_scalar_digest(scene: Scene) -> bytes:
  """Digest of all in-place mutable OpenPBR scalar material columns."""
  mats = scene.materials
  return _hash_arrays(*(getattr(mats, col) for col in _MUTABLE_MAT_COLS))


def _instance_topology_digest(scene: Scene, m_digests: tuple[bytes, ...]) -> bytes:
  """Digest of instance count, prim paths, kinds, materials, mesh digests, and non-visible flags."""
  inst = scene.instances
  h = hashlib.blake2b(digest_size=16)
  non_vis_flags = (np.asarray(inst.flags, np.int64) & ~int(InstanceFlags.VISIBLE)).astype(np.uint32)
  h.update(_hash_arrays(inst.kind, inst.material, inst.segment, inst.prim, inst.paths_blob, non_vis_flags))
  mesh_ids = np.asarray(inst.mesh, np.int32).tolist()
  for mid in mesh_ids:
    h.update(m_digests[mid] if 0 <= mid < len(m_digests) else b"\xff")
  return h.digest()


def _light_digest(scene: Scene) -> bytes:
  """Digest of all host light parameters."""
  lights = scene.lights
  return _hash_arrays(*lights.arrays().values())


def _env_digests(scene: Scene, tex_digests: tuple[bytes, ...]) -> tuple[bytes, bytes]:
  """(env_map_topology_digest, env_scalar_digest) for the scene's environments."""
  env = scene.environments
  h_top = hashlib.blake2b(digest_size=16)
  h_top.update(f"nenv={len(env)}:".encode())
  for tid in np.asarray(env.texture, np.int32).tolist():
    h_top.update(tex_digests[tid] if 0 <= tid < len(tex_digests) else b"\x00")
  h_top.update(_hash_arrays(env.format, env.color, env.enable_color_temperature, env.color_temperature, env.illuminance))
  scalar = _hash_arrays(env.intensity, env.exposure, env.rotation)
  return h_top.digest(), scalar


def _light_capabilities(scene: Scene) -> tuple[bool, bool, bool]:
  """(has_spot, has_area, has_distant_disc) capability requirements of `scene.lights`."""
  lights = scene.lights
  if not len(lights):
    return False, False, False
  kinds = np.asarray(lights.kind, np.int64)
  shaped = np.asarray(lights.shaping, bool)
  has_spot = bool(np.any(shaped & (np.asarray(lights.cone_angle, np.float64) < 179.9)))
  has_area = bool(
    np.any((kinds == int(LightKind.RECT)) | (kinds == int(LightKind.DISK)) | (kinds == int(LightKind.CYLINDER)))
  )
  has_disc = bool(np.any((kinds == int(LightKind.DISTANT)) & (np.asarray(lights.angle, np.float64) > 0.0)))
  return has_spot, has_area, has_disc


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SceneFingerprint:
  """Compact content-hashed descriptor of a host `Scene` for O(1) change classification."""

  nmesh: int
  ninstance: int
  nmaterial: int
  ntexture: int
  nimage: int
  nlight: int
  nenv: int
  mesh_digests: tuple[bytes, ...]
  image_digests: tuple[bytes, ...]
  texture_digests: tuple[bytes, ...]
  material_topology: bytes
  material_scalars: bytes
  instance_topology: bytes
  instance_poses: bytes
  instance_sizes: bytes
  instance_visible: bytes
  instance_colors: bytes
  lights: bytes
  env_topology: bytes
  env_scalars: bytes
  env_nonzero: bool
  meta_digest: bytes
  light_caps: tuple[bool, bool, bool]
  has_stretched_mesh: bool

  @staticmethod
  def of(scene: Scene) -> SceneFingerprint:
    """Computes a `SceneFingerprint` for `scene`."""
    m_digests = mesh_digests(scene)
    i_digests = image_digests(scene)
    t_digests = texture_digests(scene, i_digests)
    inst = scene.instances
    vis = (np.asarray(inst.flags, np.int64) & int(InstanceFlags.VISIBLE)) != 0
    env_top, env_scl = _env_digests(scene, t_digests)
    envs = scene.environments
    env_nonzero = bool(len(envs) == 0 or (float(envs.intensity[0]) * (2.0 ** float(envs.exposure[0]))) > 0.0)
    meta_clean = {k: v for k, v in scene.meta.items() if k != "mesh_digests"}
    meta_bytes = json.dumps(meta_clean, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    meta_digest = hashlib.blake2b(meta_bytes, digest_size=16).digest()
    return SceneFingerprint(
      nmesh=scene.nmesh,
      ninstance=scene.ninstance,
      nmaterial=scene.nmaterial,
      ntexture=scene.ntexture,
      nimage=scene.nimage,
      nlight=scene.nlight,
      nenv=scene.nenv,
      mesh_digests=m_digests,
      image_digests=i_digests,
      texture_digests=t_digests,
      material_topology=_material_topology_digest(scene, t_digests),
      material_scalars=_material_scalar_digest(scene),
      instance_topology=_instance_topology_digest(scene, m_digests),
      instance_poses=_hash_arrays(inst.xform),
      instance_sizes=_hash_arrays(inst.size),
      instance_visible=_hash_arrays(vis),
      instance_colors=_hash_arrays(inst.color),
      lights=_light_digest(scene),
      env_topology=env_top,
      env_scalars=env_scl,
      env_nonzero=env_nonzero,
      meta_digest=meta_digest,
      light_caps=_light_capabilities(scene),
      has_stretched_mesh=_has_non_uniform_mesh_scale(scene),
    )


def _has_non_uniform_mesh_scale(scene: Scene) -> bool:
  """Whether any mesh instance carries non-uniform / sheared / mirrored scale (baked at upload)."""
  inst = scene.instances
  if not len(inst):
    return False
  is_mesh = (np.asarray(inst.kind, np.int64) == int(InstanceKind.MESH)) & (np.asarray(inst.mesh, np.int64) >= 0)
  if not np.any(is_mesh):
    return False
  lin = np.asarray(inst.xform, np.float64)[is_mesh, :, :3]
  gram = np.einsum("nij,nkj->nik", lin, lin)
  diag = np.diagonal(gram, axis1=1, axis2=2)
  scale2 = np.mean(diag, axis=1, keepdims=True)
  eye_scaled = scale2[:, :, None] * np.eye(3)[None, :, :]
  non_uniform = np.any(np.abs(gram - eye_scaled) > 1e-4 * np.maximum(scale2[:, :, None], 1.0))
  mirrored = bool(np.any(np.linalg.det(lin) < 0.0))
  return bool(non_uniform or mirrored)


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SceneDiff:
  """Classification of changes between two `SceneFingerprint` instances."""

  reuse: ReuseKind
  poses_changed: bool = False
  sizes_changed: bool = False
  visible_changed: bool = False
  colors_changed: bool = False
  materials_changed: bool = False
  lights_changed: bool = False
  env_changed: bool = False
  reused_meshes: int = 0
  changed_meshes: int = 0
  reused_textures: int = 0
  changed_textures: int = 0
  reason: str = ""


def _asset_overlap(prev: SceneFingerprint, curr: SceneFingerprint) -> tuple[int, int, int, int]:
  """(reused_meshes, changed_meshes, reused_textures, changed_textures) by content digest."""
  prev_m = set(prev.mesh_digests)
  reused_m = sum(1 for d in curr.mesh_digests if d in prev_m)
  prev_t = set(prev.texture_digests)
  reused_t = sum(1 for d in curr.texture_digests if d in prev_t)
  return reused_m, curr.nmesh - reused_m, reused_t, curr.ntexture - reused_t


def _rebuild_reason(
  prev: SceneFingerprint,
  curr: SceneFingerprint,
  *,
  light_capacity: int,
  compiled_caps: tuple[bool, bool, bool],
) -> str | None:
  """Returns why a structural rebuild is required, or None if changes can be patched in place."""
  if prev.instance_topology != curr.instance_topology:
    return "instance_topology"
  if prev.material_topology != curr.material_topology:
    return "material_topology"
  if prev.env_topology != curr.env_topology:
    return "env_topology"
  if not prev.env_nonzero and curr.env_nonzero:
    return "env_zero_to_nonzero"
  if prev.meta_digest != curr.meta_digest:
    return "scene_meta"
  if curr.has_stretched_mesh or prev.has_stretched_mesh:
    if prev.instance_poses != curr.instance_poses:
      return "stretched_mesh_xform"
  if curr.nlight > light_capacity:
    return "light_capacity"
  if curr.lights != prev.lights:
    for need, have, label in zip(curr.light_caps, compiled_caps, ("spot", "area", "sun_disc"), strict=True):
      if need and not have:
        return f"light_cap:{label}"
  return None


def diff_fingerprints(
  prev: SceneFingerprint | None,
  curr: SceneFingerprint,
  *,
  light_capacity: int,
  compiled_caps: tuple[bool, bool, bool] = (False, False, False),
) -> SceneDiff:
  """Classifies how `curr` differs from `prev` (minimal GPU work to update the live Renderer)."""
  if prev is None:
    return SceneDiff(
      reuse="rebuilt",
      changed_meshes=curr.nmesh,
      changed_textures=curr.ntexture,
      reason="initial",
    )
  reused_m, changed_m, reused_t, changed_t = _asset_overlap(prev, curr)
  reason = _rebuild_reason(prev, curr, light_capacity=light_capacity, compiled_caps=compiled_caps)
  if reason is not None:
    return SceneDiff(
      reuse="rebuilt",
      reused_meshes=reused_m,
      changed_meshes=changed_m,
      reused_textures=reused_t,
      changed_textures=changed_t,
      reason=reason,
    )
  poses_ch = prev.instance_poses != curr.instance_poses
  sizes_ch = prev.instance_sizes != curr.instance_sizes
  vis_ch = prev.instance_visible != curr.instance_visible
  col_ch = prev.instance_colors != curr.instance_colors
  mat_ch = prev.material_scalars != curr.material_scalars
  light_ch = prev.lights != curr.lights
  env_ch = prev.env_scalars != curr.env_scalars
  if light_ch or env_ch:
    reuse: ReuseKind = "relit"
  elif poses_ch or sizes_ch or vis_ch or col_ch or mat_ch:
    reuse = "updated"
  else:
    reuse = "reused"
  return SceneDiff(
    reuse=reuse,
    poses_changed=poses_ch,
    sizes_changed=sizes_ch,
    visible_changed=vis_ch,
    colors_changed=col_ch,
    materials_changed=mat_ch,
    lights_changed=light_ch,
    env_changed=env_ch,
    reused_meshes=reused_m,
    changed_meshes=changed_m,
    reused_textures=reused_t,
    changed_textures=changed_t,
  )


def pad_spare_lights(scene: Scene, spare_lights: int) -> tuple[Scene, int]:
  """Appends `spare_lights` disabled placeholder lights so adding lights later needs zero rebuild.

  Returns:
    `(padded_scene, real_light_count)`.
  """
  real_count = scene.nlight
  if spare_lights <= 0:
    return scene, real_count
  from raywarp.scene.model.lights import Light  # noqa: PLC0415

  xform = np.zeros((3, 4), np.float32)
  xform[:, :3] = np.eye(3, dtype=np.float32)
  xform[:, 3] = (0.0, 0.0, 100.0)
  dummies = [
    Light(
      kind=LightKind.SPHERE,
      intensity=0.0,
      radius=0.05,
      xform=xform,
      path=f"__session_spare_light_{i}",
    )
    for i in range(spare_lights)
  ]
  extra = Lights.from_records(dummies, bodies=[-1] * len(dummies))
  if real_count == 0:
    return dataclasses.replace(scene, lights=extra), 0
  merged_lights = _concat_lights(scene.lights, extra)
  return dataclasses.replace(scene, lights=merged_lights), real_count


def _concat_lights(a: Lights, b: Lights) -> Lights:
  """Concatenates two `Lights` tables (including `paths` and `ies` string columns)."""
  cols: dict[str, Array] = {}
  for name in Lights.SCHEMA:
    cols[name] = np.concatenate([np.asarray(getattr(a, name)), np.asarray(getattr(b, name))], axis=0)
  strings = {
    "paths": a.paths.tolist() + b.paths.tolist(),
    "ies": a.ies.tolist() + b.ies.tolist(),
  }
  return Lights.from_columns(cols, strings)


# Content-addressed blob serialization (zero-copy delta IPC for meshes & images) -----------------


def extract_mesh_blob(scene: Scene, index: int) -> dict[str, Array]:
  """Extracts a standalone per-mesh dictionary of NumPy arrays for content-addressed caching."""
  v = scene.meshes.get(index)
  return {
    "points": np.ascontiguousarray(v.points, np.float32),
    "tris": np.ascontiguousarray(v.tris, np.int32),
    "normals": np.ascontiguousarray(v.normals, np.float32),
    "normal_idx": np.ascontiguousarray(v.normal_idx, np.int32),
    "uvs": np.ascontiguousarray(v.uvs, np.float32),
    "uv_idx": np.ascontiguousarray(v.uv_idx, np.int32),
    "uvs1": np.ascontiguousarray(v.uvs1, np.float32),
    "uv1_idx": np.ascontiguousarray(v.uv1_idx, np.int32),
    "colors": np.ascontiguousarray(v.colors, np.float32),
    "color_idx": np.ascontiguousarray(v.color_idx, np.int32),
    "aabb": np.ascontiguousarray(scene.meshes.aabb[index], np.float32),
  }


def extract_image_blob(scene: Scene, index: int) -> dict[str, Array]:
  """Extracts a standalone per-image dictionary of NumPy arrays for content-addressed caching."""
  imgs = scene.images
  n_levels = int(imgs.levels[index])
  chunks = [np.ascontiguousarray(imgs.level(index, lv)).view(np.uint8).reshape(-1) for lv in range(n_levels)]
  return {
    "width": np.array([int(imgs.width[index])], np.int32),
    "height": np.array([int(imgs.height[index])], np.int32),
    "channels": np.array([int(imgs.channels[index])], np.uint8),
    "pixel": np.array([int(imgs.pixel[index])], np.uint8),
    "levels": np.array([n_levels], np.uint8),
    "digest": np.ascontiguousarray(imgs.digest[index], np.uint8),
    "data": np.concatenate(chunks) if chunks else np.zeros(0, np.uint8),
  }


def assemble_meshes(digests: list[bytes], blob_store: Mapping[bytes, Mapping[str, Array]]) -> Meshes:
  """Rebuilds a packed host `Meshes` table from content-addressed per-mesh blobs."""
  if not digests:
    return Meshes.from_columns({})
  blobs = [blob_store[d] for d in digests]
  n = len(blobs)
  vert_adr = np.zeros(n, np.int32)
  vert_num = np.zeros(n, np.int32)
  tri_adr = np.zeros(n, np.int32)
  tri_num = np.zeros(n, np.int32)
  normal_adr = np.zeros(n, np.int32)
  normal_num = np.zeros(n, np.int32)
  uv_adr = np.zeros(n, np.int32)
  uv_num = np.zeros(n, np.int32)
  uv1_adr = np.zeros(n, np.int32)
  uv1_num = np.zeros(n, np.int32)
  color_adr = np.zeros(n, np.int32)
  color_num = np.zeros(n, np.int32)
  aabb = np.zeros((n, 2, 3), np.float32)

  pts_l, tris_l, nrm_l, nidx_l = [], [], [], []
  uv_l, uidx_l, u1idx_l, col_l, cidx_l = [], [], [], [], []
  v_off = t_off = n_off = u_off = c_off = 0
  for i, b in enumerate(blobs):
    p, tr = b["points"], b["tris"]
    nr, ni = b["normals"], b["normal_idx"]
    u0, ui0, u1, ui1 = b["uvs"], b["uv_idx"], b["uvs1"], b["uv1_idx"]
    co, ci = b["colors"], b["color_idx"]
    vert_adr[i], vert_num[i] = v_off, len(p)
    tri_adr[i], tri_num[i] = t_off, len(tr)
    normal_adr[i], normal_num[i] = n_off, len(nr)
    uv_adr[i], uv_num[i] = u_off, len(u0)
    u_off += len(u0)
    uv1_adr[i], uv1_num[i] = u_off, len(u1)
    u_off += len(u1)
    color_adr[i], color_num[i] = c_off, len(co)
    aabb[i] = b["aabb"]
    v_off += len(p)
    t_off += len(tr)
    n_off += len(nr)
    c_off += len(co)
    pts_l.append(p)
    tris_l.append(tr)
    if len(nr):
      nrm_l.append(nr)
    nidx_l.append(ni)
    if len(u0):
      uv_l.append(u0)
    if len(u1):
      uv_l.append(u1)
    uidx_l.append(ui0)
    u1idx_l.append(ui1)
    if len(co):
      col_l.append(co)
    cidx_l.append(ci)

  return Meshes.from_columns({
    "vert_adr": vert_adr,
    "vert_num": vert_num,
    "tri_adr": tri_adr,
    "tri_num": tri_num,
    "normal_adr": normal_adr,
    "normal_num": normal_num,
    "uv_adr": uv_adr,
    "uv_num": uv_num,
    "uv1_adr": uv1_adr,
    "uv1_num": uv1_num,
    "color_adr": color_adr,
    "color_num": color_num,
    "aabb": aabb,
    "points": np.concatenate(pts_l, axis=0) if pts_l else np.zeros((0, 3), np.float32),
    "tris": np.concatenate(tris_l, axis=0) if tris_l else np.zeros((0, 3), np.int32),
    "normals": np.concatenate(nrm_l, axis=0) if nrm_l else np.zeros((0, 3), np.float32),
    "normal_idx": np.concatenate(nidx_l, axis=0) if nidx_l else np.zeros((0, 3), np.int32),
    "uvs": np.concatenate(uv_l, axis=0) if uv_l else np.zeros((0, 2), np.float32),
    "uv_idx": np.concatenate(uidx_l, axis=0) if uidx_l else np.zeros((0, 3), np.int32),
    "uv1_idx": np.concatenate(u1idx_l, axis=0) if u1idx_l else np.zeros((0, 3), np.int32),
    "colors": np.concatenate(col_l, axis=0) if col_l else np.zeros((0, 4), np.float32),
    "color_idx": np.concatenate(cidx_l, axis=0) if cidx_l else np.zeros((0, 3), np.int32),
  })


def assemble_images(digests: list[bytes], blob_store: Mapping[bytes, Mapping[str, Array]]) -> Images:
  """Rebuilds a packed host `Images` table from content-addressed per-image blobs."""
  if not digests:
    return Images.from_columns({})
  blobs = [blob_store[d] for d in digests]
  n = len(blobs)
  width = np.array([int(b["width"][0]) for b in blobs], np.int32)
  height = np.array([int(b["height"][0]) for b in blobs], np.int32)
  channels = np.array([int(b["channels"][0]) for b in blobs], np.uint8)
  pixel = np.array([int(b["pixel"][0]) for b in blobs], np.uint8)
  levels = np.array([int(b["levels"][0]) for b in blobs], np.uint8)
  digest = np.stack([np.asarray(b["digest"], np.uint8) for b in blobs], axis=0)
  offsets = np.zeros(n, np.int64)
  chunks: list[Array] = []
  d_off = 0
  for i, b in enumerate(blobs):
    pad = (-d_off) & 63
    if pad:
      chunks.append(np.zeros(pad, np.uint8))
      d_off += pad
    offsets[i] = d_off
    raw = np.asarray(b["data"], np.uint8)
    chunks.append(raw)
    d_off += len(raw)
  return Images.from_columns(
    {
      "width": width,
      "height": height,
      "channels": channels,
      "pixel": pixel,
      "levels": levels,
      "offset": offsets,
      "digest": digest,
      "data": np.concatenate(chunks) if chunks else np.zeros(0, np.uint8),
    },
    {"paths": [""] * n},
  )


@final
class SessionAssetCache:
  """Daemon-owned cache of GPU textures, mesh BLASes, and content-addressed host blobs."""

  def __init__(self) -> None:
    """Creates an empty session cache."""
    self.gpu_textures: dict[str, tuple[CoreTexture, object]] = {}
    self.gpu_blases: dict[tuple[str, bool, bytes], wp.Mesh] = {}
    self.mesh_blobs: dict[bytes, dict[str, Array]] = {}
    self.image_blobs: dict[bytes, dict[str, Array]] = {}
    self.stats: dict[str, int] = {
      "texture_hits": 0,
      "texture_misses": 0,
      "blas_hits": 0,
      "blas_misses": 0,
      "ipc_mesh_hits": 0,
      "ipc_mesh_misses": 0,
      "ipc_image_hits": 0,
      "ipc_image_misses": 0,
    }

  @contextlib.contextmanager
  def activate(self, device: wp.DeviceLike) -> Generator[dict[str, int]]:
    """Activates GPU texture & mesh BLAS reuse on `device` for the duration of an upload/build."""
    from raywarp.core.pipeline.gpu_scene.gpu_scene import use_blas_cache  # noqa: PLC0415
    from raywarp.core.pipeline.textures.pool import use_texture_memory_cache  # noqa: PLC0415

    call_stats: dict[str, int] = {
      "texture_hits": 0,
      "texture_misses": 0,
      "blas_hits": 0,
      "blas_misses": 0,
    }
    with use_texture_memory_cache(device, self.gpu_textures, call_stats), use_blas_cache(device, self.gpu_blases, call_stats):
      yield call_stats
    for key, val in call_stats.items():
      self.stats[key] = self.stats.get(key, 0) + val

  def missing_digests(
    self,
    mesh_keys: list[bytes],
    image_keys: list[bytes],
  ) -> tuple[list[int], list[int]]:
    """Indices of meshes and images not yet cached in the daemon's host blob store."""
    miss_m = [i for i, d in enumerate(mesh_keys) if d not in self.mesh_blobs]
    miss_i = [i for i, d in enumerate(image_keys) if d not in self.image_blobs]
    self.stats["ipc_mesh_hits"] += len(mesh_keys) - len(miss_m)
    self.stats["ipc_mesh_misses"] += len(miss_m)
    self.stats["ipc_image_hits"] += len(image_keys) - len(miss_i)
    self.stats["ipc_image_misses"] += len(miss_i)
    return miss_m, miss_i

  def summary(self) -> dict[str, int]:
    """Compact summary of cached asset counts and cumulative hit/miss stats."""
    return {
      "cached_gpu_textures": len(self.gpu_textures),
      "cached_gpu_blases": len(self.gpu_blases),
      "cached_mesh_blobs": len(self.mesh_blobs),
      "cached_image_blobs": len(self.image_blobs),
      **self.stats,
    }

  def clear(self) -> None:
    """Releases all cached GPU textures, BLASes, and host blobs immediately."""
    self.gpu_textures.clear()
    self.gpu_blases.clear()
    self.mesh_blobs.clear()
    self.image_blobs.clear()
