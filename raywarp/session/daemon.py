"""Persistent headless rendering daemon listening on a local Unix domain socket.

Holds one warm Warp / OptiX device context, one live `GpuScene` + `Renderer`, pre-allocated
spare light slots, and a `SessionAssetCache` (content-hashed GPU textures, mesh BLASes, and
host asset blobs). Serves iterative Python clients with minimal GPU work (`reused`, `updated`,
`relit`, or incremental `rebuilt`).
"""

from __future__ import annotations

import collections
import dataclasses
import fcntl
import hashlib
import math
import os
import selectors
import signal
import socket
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Final, final

import numpy as np
import warp as wp

from raywarp.core.pipeline.derive import materials as derive_materials
from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.pipeline.upload import build as upload_build
from raywarp.core.pipeline.upload import lights as light_upload
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.pipeline.upload import optics as optics_upload
from raywarp.core.pipeline.upload.options import SceneOptions
from raywarp.core.pipeline.worlds.sharing import PerWorld
from raywarp.scene.model import rayw
from raywarp.scene.model.lights import Cameras, Environments, Lights
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.tables import Instances, MaterialExtras, Materials, Textures
from raywarp.scene.model.types import Array, InstanceFlags, Json
from raywarp.session.cache import (
  DEFAULT_MAX_GPU_BYTES,
  DEFAULT_MAX_HOST_BYTES,
  ReuseKind,
  SceneDiff,
  SceneFingerprint,
  SessionAssetCache,
  assemble_images,
  assemble_meshes,
  diff_fingerprints,
  pad_spare_lights,
)
from raywarp.session.oracle import oracle as compute_oracle
from raywarp.session.protocol import (
  DEFAULT_DAEMON_TIMEOUT,
  pack_array,
  pack_array_dict,
  recv_frame,
  send_frame,
  socket_path,
  unpack_array,
  unpack_array_dict,
)
from raywarp.settings import (
  ColorOutput,
  DepthOutput,
  FloatOutput,
  IdOutput,
  LuminanceOutput,
  MotionOutput,
  NormalOutput,
  RenderSettings,
  ShadowOutput,
)

# Output spec classes by name for lossless JSON deserialization of `RenderSettings.outputs`.
_OUTPUT_SPECS: Final[dict[str, type]] = {
  "ColorOutput": ColorOutput,
  "DepthOutput": DepthOutput,
  "FloatOutput": FloatOutput,
  "IdOutput": IdOutput,
  "LuminanceOutput": LuminanceOutput,
  "MotionOutput": MotionOutput,
  "NormalOutput": NormalOutput,
  "ShadowOutput": ShadowOutput,
}
# Material slots that are texture-derived or derived per-frame from other fields.
_SKIP_MAT_SLOTS: Final = frozenset({
  "material.texture",
  "material.tex_affine",
  "material.tex_uniform",
  "material.reflectance",
  "material.emission",
  "material.coat_eta",
})
# Non-heavy scene table names transferred in every manifest.
_MANIFEST_TABLES: Final = ("instances", "materials", "material_extras", "textures", "lights", "environments", "cameras")
# Maximum distinct file paths retained in `SessionDaemon._file_cache` (LRU).
_MAX_FILE_CACHE: Final = 8


def serialize_settings(settings: RenderSettings | None) -> dict[str, object]:
  """Serializes non-default fields of `settings` into a compact JSON-safe dictionary."""
  if settings is None:
    return {}
  diff = RenderSettings().diff(settings)
  out: dict[str, object] = {}
  for key, val in diff.items():
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
      fields = {f.name: getattr(val, f.name) for f in dataclasses.fields(val) if f.init}
      out[key] = {"__spec__": type(val).__name__, **{k: list(v) if isinstance(v, tuple) else v for k, v in fields.items()}}
    elif isinstance(val, tuple):
      out[key] = list(val)
    else:
      out[key] = val
  return out


def deserialize_settings(payload: object) -> RenderSettings:
  """Reconstructs a `RenderSettings` from `serialize_settings` output."""
  base = RenderSettings()
  if not isinstance(payload, dict) or not payload:
    return base
  changes: dict[str, object] = {}
  for key, val in payload.items():
    if isinstance(val, dict) and "__spec__" in val:
      cls = _OUTPUT_SPECS[str(val["__spec__"])]
      init_names = {f.name for f in dataclasses.fields(cls) if f.init}
      kwargs = {k: tuple(v) if isinstance(v, list) else v for k, v in val.items() if k in init_names}
      changes[str(key)] = cls(**kwargs)
    elif isinstance(val, list):
      changes[str(key)] = tuple(val)
    else:
      changes[str(key)] = val
  return base.replace(changes)


def _camera_spec_from_dict(spec: Mapping[str, object]) -> CameraSpec:
  """Reconstructs a `CameraSpec` from a JSON dictionary."""
  intr = spec.get("intrinsics")
  sensor = spec.get("sensor_size")
  res = spec.get("resolution")
  dist = spec.get("distortion")
  outs = spec.get("outputs")
  return CameraSpec(
    fovy=float(spec.get("fovy", 60.0)),  # pyrefly: ignore[bad-argument-type]
    intrinsics=tuple(float(x) for x in intr) if isinstance(intr, list) else None,  # pyrefly: ignore[bad-argument-type]
    sensor_size=(float(sensor[0]), float(sensor[1])) if isinstance(sensor, list) else None,
    conform=str(spec.get("conform", "crop")),  # pyrefly: ignore[bad-argument-type]
    projection=str(spec.get("projection", "perspective")),  # pyrefly: ignore[bad-argument-type]
    znear=float(spec["znear"]) if spec.get("znear") is not None else None,  # pyrefly: ignore[bad-argument-type]
    zfar=float(spec["zfar"]) if spec.get("zfar") is not None else None,  # pyrefly: ignore[bad-argument-type]
    mount=str(spec["mount"]) if spec.get("mount") is not None else None,
    resolution=(int(res[0]), int(res[1])) if isinstance(res, list) else None,
    exposure=float(spec.get("exposure", 0.0)),  # pyrefly: ignore[bad-argument-type]
    distortion=tuple(float(x) for x in dist) if isinstance(dist, list) else None,
    outputs=tuple(str(x) for x in outs) if isinstance(outs, list) else None,  # pyrefly: ignore[bad-argument-type]
  )


def _session_per_world(gpu: GpuScene[None]) -> PerWorld:
  """Builds the `PerWorld` declaration exposing all available mutable tables on `gpu`."""
  mat_fields = [k.removeprefix("material.") for k in gpu.tables if k.startswith("material.") and k not in _SKIP_MAT_SLOTS]
  if gpu.nmaterial > 0:
    for extra in ("specular_weight", "specular_ior", "emission_luminance"):
      if extra not in mat_fields:
        mat_fields.append(extra)
  if "instance.color" in gpu.tables and "color" not in mat_fields:
    mat_fields.append("color")
  light_fields = [k.removeprefix("light.") for k in gpu.tables if k.startswith("light.")]
  env_fields = ["intensity", "yaw"] if gpu.environment.has_maps else []
  all_inst = ("*",) if gpu.ninstance > 0 else ()
  return PerWorld(
    pose=all_inst,
    size=all_inst,
    visible=all_inst,
    material=mat_fields,
    light=light_fields,
    camera=("fovy",),
    env=env_fields,
  )


def _load_scene_file(path: Path) -> Scene:
  """Loads a `.rayw`, USD, glTF, or `.blend` scene file onto the host."""
  suffix = path.suffix.lower()
  if suffix == ".rayw":
    return Scene.load(path)
  if suffix in (".usd", ".usda", ".usdc", ".usdz"):
    import raywarp.formats.usd as usd_fmt  # noqa: PLC0415

    return usd_fmt.load(path, cache=True)
  if suffix in (".gltf", ".glb"):
    import raywarp.formats.gltf as gltf_fmt  # noqa: PLC0415

    return gltf_fmt.load(path, cache=True)
  if suffix == ".blend":
    import raywarp.formats.blend as blend_fmt  # noqa: PLC0415

    return blend_fmt.load(path, cache=True)
  raise ValueError(f"unsupported scene file suffix {suffix!r}: {path}")


def _scene_file_deps(path: Path, scene: Scene) -> tuple[rayw.Dependency, ...]:
  """Snapshots `(mtime_ns, size)` of `path` and every recorded external dependency (sublayers,
  `.bin` buffers, sidecar textures) so `_handle_sync_path` never serves stale scenes."""
  dep_paths: list[str] = [str(path)]
  seen: set[str] = {str(path)}
  for dep in rayw.recorded_dependencies(scene.meta, path.parent):
    norm = os.path.normpath(dep.path)
    if norm not in seen:
      seen.add(norm)
      dep_paths.append(norm)
  for raw_img_path in scene.images.paths.tolist():
    if not raw_img_path:
      continue
    p = Path(raw_img_path)
    resolved = os.path.normpath(str(p if p.is_absolute() else (path.parent / p)))
    if resolved not in seen and os.path.isfile(resolved):
      seen.add(resolved)
      dep_paths.append(resolved)
  return tuple(rayw.list_files(dep_paths))


def _save_image_fast(rgb_buf: object, out_path: Path, quality: int, *, planar: bool | None = None) -> None:
  """Saves an RGB(A) output buffer (interleaved HWC, packed uint32, or planar CHW) quickly."""
  from PIL import Image  # noqa: PLC0415

  arr = rgb_buf if isinstance(rgb_buf, np.ndarray) else host_copy(rgb_buf)  # pyrefly: ignore[bad-argument-type]
  is_chw = planar is True
  if arr.ndim == 5:
    frame = arr[0, 0]
  elif arr.ndim == 4:
    if arr.dtype == np.uint32:
      frame = arr[0, 0]
    elif planar is True:
      frame = arr[0]
      is_chw = True
    elif planar is False:
      frame = arr[0]
    elif arr.shape[1] in (3, 4) and arr.shape[3] not in (3, 4):
      frame = arr[0]
      is_chw = True
    elif arr.shape[3] in (3, 4) and arr.shape[1] not in (3, 4):
      frame = arr[0]
    elif arr.shape[1] == 3:
      frame = arr[0]
      is_chw = True
    else:
      frame = arr[0, 0]
  else:
    frame = arr

  if frame.ndim == 3 and (is_chw or (planar is None and frame.shape[0] in (3, 4) and frame.shape[2] not in (3, 4))):
    frame = np.transpose(frame[:3], (1, 2, 0))

  if frame.dtype == np.uint32 and frame.ndim == 2:
    rgba = frame.view(np.uint8).reshape(frame.shape[0], frame.shape[1], 4)
    u8 = np.ascontiguousarray(rgba[..., :3])
  elif frame.dtype == np.uint8:
    u8 = np.ascontiguousarray(frame[..., :3])
  else:
    u8 = np.clip(np.rint(np.asarray(frame, np.float32)[..., :3] * 255.0), 0.0, 255.0).astype(np.uint8)
  if u8.ndim != 3 or u8.shape[2] != 3:
    raise ValueError(f"cannot save RGB image with normalized shape {u8.shape} (from {arr.shape} {arr.dtype})")
  out_path.parent.mkdir(parents=True, exist_ok=True)
  img = Image.fromarray(u8, mode="RGB")
  suffix = out_path.suffix.lower()
  if suffix in (".jpg", ".jpeg"):
    img.save(out_path, format="JPEG", quality=quality, subsampling=0)
  else:
    img.save(out_path, format="PNG", compress_level=1)


def _manifest_content_digest(m_keys: list[bytes], i_keys: list[bytes], blobs: list[bytearray]) -> bytes:
  """Fast 16-byte blake2b over a manifest's mesh digests, image digests, and table blobs."""
  h = hashlib.blake2b(digest_size=16)
  h.update(f"{len(m_keys)}:{len(i_keys)}:{len(blobs)};".encode())
  for k in m_keys:
    h.update(k)
  for k in i_keys:
    h.update(k)
  for b in blobs:
    h.update(b)
  return h.digest()


def _replace_light_tables(base: Scene, tables_raw: Mapping[str, Array], meta: dict[str, Json]) -> Scene:
  """Rebuilds lightweight tables of `base`, reusing already-validated `meshes` and `images`."""

  def _sub(prefix: str) -> dict[str, Array]:
    p = prefix + "."
    return {k[len(p) :]: v for k, v in tables_raw.items() if k.startswith(p)}

  return dataclasses.replace(
    base,
    instances=Instances.from_arrays(_sub("instances")),
    materials=Materials.from_arrays(_sub("materials")),
    material_extras=MaterialExtras.from_arrays(_sub("material_extras")),
    textures=Textures.from_arrays(_sub("textures")),
    lights=Lights.from_arrays(_sub("lights")),
    environments=Environments.from_arrays(_sub("environments")),
    cameras=Cameras.from_arrays(_sub("cameras")),
    meta=meta,
  )


def _env_scale_and_yaw(scene: Scene) -> tuple[float, float]:
  """Extracts `(intensity * 2**exposure, yaw_rad)` of the first environment map."""
  envs = scene.environments
  if not len(envs):
    return 1.0, 0.0
  scale = float(envs.intensity[0]) * (2.0 ** float(envs.exposure[0]))
  rot = np.asarray(envs.rotation[0], np.float64)
  yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
  return scale, yaw


@final
class SessionDaemon:
  """Stateful persistent headless rendering engine serving local Unix-socket clients."""

  def __init__(
    self,
    *,
    device: str = "cuda:0",
    spare_lights: int = 8,
    max_host_bytes: int = DEFAULT_MAX_HOST_BYTES,
    max_gpu_bytes: int = DEFAULT_MAX_GPU_BYTES,
    client_timeout: float = DEFAULT_DAEMON_TIMEOUT,
  ) -> None:
    """Initializes the Warp device and empty persistent session cache."""
    self.device: wp.Device = wp.get_device(device)
    self.spare_lights: int = max(spare_lights, 0)
    self.client_timeout: float = max(float(client_timeout), 0.05)
    self.cache: SessionAssetCache = SessionAssetCache(max_host_bytes=max_host_bytes, max_gpu_bytes=max_gpu_bytes)
    self.started_at: float = time.time()
    self.revision: int = 0
    self.renders: int = 0

    self._host_scene: Scene | None = None
    self._fingerprint: SceneFingerprint | None = None
    self._gpu_scene: GpuScene[None] | None = None
    self._renderer: Renderer[None] | None = None
    self._light_capacity: int = 0
    self._compiled_light_caps: tuple[bool, bool, bool] = (False, False, False)
    self._base_env_scale: float = 1.0
    self._renderer_key: tuple[object, ...] | None = None
    self._pending_diff: SceneDiff | None = None
    self._pending_scene: Scene | None = None
    self._last_manifest_digest: bytes | None = None
    self._last_mesh_keys: tuple[bytes, ...] = ()
    self._last_image_keys: tuple[bytes, ...] = ()
    self._file_cache: collections.OrderedDict[str, tuple[tuple[rayw.Dependency, ...], Scene, SceneFingerprint]] = (
      collections.OrderedDict()
    )
    self._per_world_baselines: dict[str, Array] = {}
    self._running: bool = True

  def close(self) -> None:
    """Closes the live `Renderer` and frees all cached GPU resources."""
    if self._renderer is not None:
      self._renderer.close()
      self._renderer = None
    self._gpu_scene = None
    self._host_scene = None
    self._pending_scene = None
    self._fingerprint = None
    self._last_manifest_digest = None
    self._last_mesh_keys = ()
    self._last_image_keys = ()
    self._file_cache.clear()
    self._per_world_baselines.clear()
    self.cache.clear()

  def status(self) -> dict[str, object]:
    """Returns a compact JSON-serializable status snapshot."""
    scene_info: dict[str, object] | None = None
    if self._fingerprint is not None:
      fp = self._fingerprint
      scene_info = {
        "nmesh": fp.nmesh,
        "ninstance": fp.ninstance,
        "nmaterial": fp.nmaterial,
        "ntexture": fp.ntexture,
        "nlight": fp.nlight,
        "light_capacity": self._light_capacity,
      }
    return {
      "ok": True,
      "pid": os.getpid(),
      "device": str(self.device),
      "spare_lights": self.spare_lights,
      "uptime_s": round(time.time() - self.started_at, 2),
      "revision": self.revision,
      "renders": self.renders,
      "scene": scene_info,
      "cache": self.cache.summary(),
    }

  # Scene synchronization & incremental GPU patching -------------------------------------------

  def _stage_scene(self, scene: Scene, fp: SceneFingerprint | None = None) -> tuple[SceneDiff, float]:
    """Diffs `scene` against the live scene and stages it for the next render (or rebuild)."""
    t0 = time.perf_counter()
    next_fp = SceneFingerprint.of(scene) if fp is None else fp
    diff = diff_fingerprints(
      self._fingerprint,
      next_fp,
      light_capacity=self._light_capacity,
      compiled_caps=self._compiled_light_caps,
    )
    self._pending_scene = scene
    self._pending_diff = diff
    self._fingerprint = next_fp
    if diff.reuse != "reused":
      self.revision += 1
    return diff, (time.perf_counter() - t0) * 1000.0

  def _apply_in_place(self, r: Renderer[None], scene: Scene, diff: SceneDiff) -> None:
    """Applies `diff` directly into the live `Renderer`'s `PerWorld` GPU tables."""
    if diff.poses_changed and r.poses is not None:
      poses = mesh_upload.instance_poses(scene)
      cols = np.asarray(r.layout.columns, np.int32)
      r.poses.pos.assign(np.ascontiguousarray(poses.pos[cols])[None])
      r.poses.rot.assign(np.ascontiguousarray(poses.rot[cols])[None])
    if diff.sizes_changed and "instance.size" in r.per_world:
      xf = mesh_upload.split_transforms(scene.instances.xform)
      sizes = mesh_upload.primitive_sizes(
        scene.instances.kind, scene.instances.size, xf.stretch, report=scene.report, paths=[""] * scene.ninstance
      )
      r.per_world["instance.size"].assign(np.ascontiguousarray(sizes.sizes)[None])
    if diff.visible_changed and "instance.visible" in r.per_world:
      vis = ((np.asarray(scene.instances.flags, np.int64) & int(InstanceFlags.VISIBLE)) != 0).astype(np.int32)
      slots = np.asarray(r.layout.visible_slot, np.int32)
      table = np.ones(int(slots.max()) + 1, np.int32) if len(slots) and int(slots.max()) >= 0 else np.ones(0, np.int32)
      for inst_i, slot_i in enumerate(slots.tolist()):
        if slot_i >= 0:
          table[slot_i] = vis[inst_i]
      if len(table):
        r.per_world["instance.visible"].assign(table[None])
    if diff.colors_changed and "instance.color" in r.per_world:
      r.per_world["instance.color"].assign(np.ascontiguousarray(scene.instances.color, np.float32)[None])
    if diff.materials_changed:
      self._patch_materials(r, scene)
    if diff.lights_changed:
      self._patch_lights(r, scene)
    if diff.env_changed:
      self._patch_env(r, scene)
    geom_changed = diff.poses_changed or diff.sizes_changed or diff.visible_changed
    if diff.reuse == "relit":
      r.rebuild_light_grid()
      if geom_changed:
        r.update_gi()
      else:
        r.request_gi_relight(wp.ones(1, dtype=wp.bool, device=self.device))
      r.reset_history()
    elif diff.reuse == "updated":
      if geom_changed and r.settings.gi.enabled:
        r.update_gi()
      r.reset_history()

  def _patch_materials(self, r: Renderer[None], scene: Scene) -> None:
    """Patches mutable OpenPBR scalar material tables in place on `r`."""
    mats = scene.materials
    vol = optics_upload.material_optics(scene).volume
    derived = derive_materials.derive(mats, scene.material_extras, scene.report, volume=vol)
    updates: dict[str, Array] = {
      "material.base_color": np.ascontiguousarray(derived.base, np.float32)[None],
      "material.base_metalness": np.ascontiguousarray(derived.base_metalness, np.float32)[None],
      "material.specular_roughness": np.ascontiguousarray(derived.specular_roughness, np.float32)[None],
      "material.specular_weight": np.ascontiguousarray(mats.specular_weight, np.float32)[None],
      "material.specular_ior": np.ascontiguousarray(mats.specular_ior, np.float32)[None],
      "material.emission_luminance": np.ascontiguousarray(mats.emission_luminance, np.float32)[None],
      "material.mirror": np.ascontiguousarray(derived.mirror, np.float32)[None],
      "material.alpha_cutoff": np.ascontiguousarray(mats.ext_alpha_cutoff, np.float32)[None],
      "material.coat_weight": np.ascontiguousarray(mats.coat_weight, np.float32)[None],
      "material.coat_roughness": np.ascontiguousarray(mats.coat_roughness, np.float32)[None],
      "material.coat_ior": np.ascontiguousarray(mats.coat_ior, np.float32)[None],
    }
    for field, arr in updates.items():
      if field in r.per_world:
        r.per_world[field].assign(arr)

  def _patch_lights(self, r: Renderer[None], scene: Scene) -> None:
    """Patches live light tables (and spare disabled slots) in place on `r`."""
    pad_n = max(self._light_capacity - scene.nlight, 0)
    padded, real_n = pad_spare_lights(scene, pad_n)
    derived = light_upload.derive_lights(padded.lights)
    tables, _info = light_upload.light_arrays(derived)
    active = np.asarray(tables["light.active"], bool).copy()
    strength = np.asarray(tables["light.strength"], np.float32).copy()
    if real_n < active.shape[1]:
      active[:, real_n:] = False
      strength[:, real_n:] = 0.0
    tables["light.active"] = active
    tables["light.strength"] = strength
    for slot, arr in tables.items():
      if slot in r.per_world:
        r.per_world[slot].assign(np.ascontiguousarray(arr))

  def _patch_env(self, r: Renderer[None], scene: Scene) -> None:
    """Patches environment intensity scale and yaw in place on `r`."""
    scale, yaw = _env_scale_and_yaw(scene)
    if "env.intensity" in r.per_world and self._base_env_scale > 0.0:
      r.per_world["env.intensity"].assign(np.array([scale / self._base_env_scale], np.float32))
    if "env.yaw" in r.per_world:
      r.per_world["env.yaw"].assign(np.array([yaw], np.float32))

  def _rebuild_renderer(
    self,
    scene: Scene,
    cameras: list[CameraSpec],
    resolution: tuple[int, int],
    settings: RenderSettings,
  ) -> dict[str, int]:
    """Uploads `scene` (with spare lights and GPU texture/BLAS caching) and creates a `Renderer`."""
    if self._renderer is not None:
      self._renderer.close()
      self._renderer = None
    self.cache.unpin_gpu()
    padded, real_n = pad_spare_lights(scene, self.spare_lights)
    opts = SceneOptions(merge_static_meshes=False)
    with self.cache.activate(self.device) as cache_stats:
      gpu = upload_build.upload(padded, self.device, options=opts)
      pw = _session_per_world(gpu)
      r = Renderer(gpu, nworld=1, cameras=cameras, resolution=resolution, settings=settings, per_world=pw)
      # Deactivate spare light slots immediately so they contribute zero radiance until used.
      if real_n < gpu.nlight and "light.active" in r.per_world:
        act_tbl = r.per_world["light.active"]
        if isinstance(act_tbl, wp.array):
          act = host_copy(act_tbl).copy()
          act[:, real_n:] = False
          act_tbl.assign(act)
      self._gpu_scene = gpu
      self._renderer = r
      self._host_scene = scene
      self._light_capacity = gpu.nlight
      self._compiled_light_caps = (
        gpu.capabilities.has_spot,
        gpu.capabilities.has_area_lights,
        gpu.capabilities.sun_disc,
      )
      self._base_env_scale, _ = _env_scale_and_yaw(scene)
      self._per_world_baselines.clear()
    return cache_stats

  def _restore_per_world_baselines(self, r: Renderer[None], *, keep: set[str] | None = None) -> bool:
    """Restores any live `per_world` fields dirtied by a previous render's DR overrides."""
    if not self._per_world_baselines:
      return False
    restored = False
    for field in list(self._per_world_baselines):
      if keep is not None and field in keep:
        continue
      baseline = self._per_world_baselines.pop(field)
      if field in r.per_world:
        r.per_world[field].assign(baseline)
        restored = True
    return restored

  def _ensure_ready(
    self,
    cameras: list[CameraSpec],
    resolution: tuple[int, int],
    settings: RenderSettings,
  ) -> tuple[ReuseKind, float, dict[str, int]]:
    """Ensures the live `Renderer` reflects the latest staged scene, cameras, and settings."""
    t0 = time.perf_counter()
    scene = self._pending_scene if self._pending_scene is not None else self._host_scene
    if scene is None:
      raise ValueError("no scene synced to session daemon")
    diff = self._pending_diff
    cam_key = (
      tuple(
        (
          c.projection,
          c.conform,
          c.mount,
          c.resolution,
          c.intrinsics,
          c.sensor_size,
          c.znear,
          c.zfar,
          c.distortion,
          c.exposure,
          c.outputs,
        )
        for c in cameras
      ),
      resolution,
    )
    need_rebuild = (
      self._renderer is None
      or self._renderer_key != cam_key
      or (diff is not None and diff.reuse == "rebuilt")
    )
    cache_stats: dict[str, int] = {}
    if need_rebuild:
      cache_stats = self._rebuild_renderer(scene, cameras, resolution, settings)
      self._renderer_key = cam_key
      reuse: ReuseKind = "rebuilt"
    else:
      assert self._renderer is not None
      r = self._renderer
      reuse = "reused"
      if self._restore_per_world_baselines(r):
        reuse = "updated"
      if diff is not None and diff.reuse != "reused":
        self._apply_in_place(r, scene, diff)
        self._host_scene = scene
        reuse = diff.reuse
      if "camera.fovy" in r.per_world:
        fovys = np.array([[float(c.fovy) for c in cameras]], np.float32)
        r.per_world["camera.fovy"].assign(fovys)
      if r.settings != settings:
        r.update_settings(**r.settings.diff(settings))
        if reuse == "reused":
          reuse = "updated"
    self._pending_diff = None
    self._pending_scene = None
    return reuse, (time.perf_counter() - t0) * 1000.0, cache_stats

  # RPC handlers -------------------------------------------------------------------------------

  def _handle_sync_path(self, header: Mapping[str, object]) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Loads a scene file on disk (verifying root + sidecar dependencies) and stages its diff."""
    t0 = time.perf_counter()
    path = Path(str(header["path"])).expanduser().resolve()
    path.stat()
    key = str(path)
    force = bool(header.get("force", False))
    cached = None if force else self._file_cache.get(key)
    file_hit = False
    scene: Scene | None = None
    fp: SceneFingerprint | None = None
    if cached is not None:
      deps_snapshot, cached_scene, cached_fp = cached
      if tuple(rayw.list_files(d.path for d in deps_snapshot)) == deps_snapshot:
        scene, fp = cached_scene, cached_fp
        self._file_cache.move_to_end(key)
        file_hit = True
    if scene is None or fp is None:
      scene = _load_scene_file(path)
      fp = SceneFingerprint.of(scene)
      deps_snapshot = _scene_file_deps(path, scene)
      self._file_cache[key] = (deps_snapshot, scene, fp)
      self._file_cache.move_to_end(key)
      while len(self._file_cache) > _MAX_FILE_CACHE:
        self._file_cache.popitem(last=False)
    diff, diff_ms = self._stage_scene(scene, fp)
    return (
      {
        "ok": True,
        "status": "ready",
        "revision": self.revision,
        "reuse": diff.reuse,
        "file_cache_hit": file_hit,
        "reused_meshes": diff.reused_meshes,
        "changed_meshes": diff.changed_meshes,
        "reused_textures": diff.reused_textures,
        "changed_textures": diff.changed_textures,
        "diff_ms": round(diff_ms, 3),
        "sync_ms": round((time.perf_counter() - t0) * 1000.0, 3),
      },
      [],
    )

  def _handle_sync_manifest(
    self, header: Mapping[str, object], blobs: list[bytearray]
  ) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Checks content-addressed mesh/image digests and stages the reconstructed `Scene`."""
    t0 = time.perf_counter()
    m_keys = [bytes.fromhex(str(h)) for h in header.get("mesh_digests", [])]  # pyrefly: ignore[not-iterable]
    i_keys = [bytes.fromhex(str(h)) for h in header.get("image_digests", [])]  # pyrefly: ignore[not-iterable]
    miss_m, miss_i = self.cache.missing_digests(m_keys, i_keys)
    if miss_m or miss_i:
      return (
        {
          "ok": True,
          "status": "need_blobs",
          "missing_meshes": miss_m,
          "missing_images": miss_i,
        },
        [],
      )
    manifest_digest = _manifest_content_digest(m_keys, i_keys, blobs)
    if manifest_digest == self._last_manifest_digest and self._host_scene is not None and self._fingerprint is not None:
      fp = self._fingerprint
      self._pending_scene = self._host_scene
      self._pending_diff = SceneDiff(reuse="reused", reused_meshes=fp.nmesh, reused_textures=fp.ntexture)
      return (
        {
          "ok": True,
          "status": "ready",
          "revision": self.revision,
          "reuse": "reused",
          "reused_meshes": fp.nmesh,
          "changed_meshes": 0,
          "reused_textures": fp.ntexture,
          "changed_textures": 0,
          "diff_ms": 0.0,
          "sync_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        },
        [],
      )
    tables_raw = unpack_array_dict(header["tables"], blobs)
    m_tuple, i_tuple = tuple(m_keys), tuple(i_keys)
    meta_raw = header.get("meta")
    meta: dict[str, Json] = dict(meta_raw) if isinstance(meta_raw, dict) else {}
    if m_keys:
      meta["mesh_digests"] = [d.hex() for d in m_keys]
    reuse_heavy = (
      self._host_scene is not None and m_tuple == self._last_mesh_keys and i_tuple == self._last_image_keys
    )
    if reuse_heavy and self._host_scene is not None:
      scene = _replace_light_tables(self._host_scene, tables_raw, meta)
    else:
      meshes = (
        self._host_scene.meshes
        if (self._host_scene is not None and m_tuple == self._last_mesh_keys)
        else assemble_meshes(m_keys, self.cache.mesh_blobs)
      )
      images = (
        self._host_scene.images
        if (self._host_scene is not None and i_tuple == self._last_image_keys)
        else assemble_images(i_keys, self.cache.image_blobs)
      )
      all_arrays: dict[str, Array] = dict(tables_raw)
      for col, arr in meshes.arrays().items():
        all_arrays[f"meshes.{col}"] = arr
      for col, arr in images.arrays().items():
        all_arrays[f"images.{col}"] = arr
      scene = Scene.from_arrays(all_arrays, meta=meta)
    diff, diff_ms = self._stage_scene(scene)
    self.cache.pin_host(m_keys, i_keys)
    self._last_manifest_digest = manifest_digest
    self._last_mesh_keys = m_tuple
    self._last_image_keys = i_tuple
    return (
      {
        "ok": True,
        "status": "ready",
        "revision": self.revision,
        "reuse": diff.reuse,
        "reused_meshes": diff.reused_meshes,
        "changed_meshes": diff.changed_meshes,
        "reused_textures": diff.reused_textures,
        "changed_textures": diff.changed_textures,
        "diff_ms": round(diff_ms, 3),
        "sync_ms": round((time.perf_counter() - t0) * 1000.0, 3),
      },
      [],
    )

  def _handle_put_blobs(
    self, header: Mapping[str, object], blobs: list[bytearray]
  ) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Stores newly uploaded content-addressed mesh and image blobs in `self.cache`."""
    meshes_desc = header.get("meshes", {})
    if isinstance(meshes_desc, dict):
      for hex_digest, cols_desc in meshes_desc.items():
        self.cache.put_host_mesh(bytes.fromhex(str(hex_digest)), unpack_array_dict(cols_desc, blobs))
    images_desc = header.get("images", {})
    if isinstance(images_desc, dict):
      for hex_digest, cols_desc in images_desc.items():
        self.cache.put_host_image(bytes.fromhex(str(hex_digest)), unpack_array_dict(cols_desc, blobs))
    return {"ok": True}, []

  def _handle_render(
    self, header: Mapping[str, object], blobs: list[bytearray]
  ) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Applies pending scene/settings/camera updates, renders, and returns outputs/oracle."""
    t_start = time.perf_counter()
    cam_dicts = header.get("cameras", [{"fovy": 60.0}])
    cameras = [_camera_spec_from_dict(c) for c in cam_dicts]  # pyrefly: ignore[not-iterable]
    res_raw = header["resolution"]
    resolution = (int(res_raw[0]), int(res_raw[1]))  # pyrefly: ignore[bad-index]
    settings = deserialize_settings(header.get("settings"))

    reuse, apply_ms, cache_stats = self._ensure_ready(cameras, resolution, settings)
    assert self._renderer is not None
    r = self._renderer

    if "camera_pose" in header and header["camera_pose"] is not None:
      pose = unpack_array(header["camera_pose"], blobs)
      r.camera_pose.assign(np.ascontiguousarray(pose, np.float32))
    pw_desc = header.get("per_world")
    if isinstance(pw_desc, dict):
      for field, desc in pw_desc.items():
        key = str(field)
        if key in r.per_world:
          tbl = r.per_world[key]
          if key not in self._per_world_baselines and isinstance(tbl, wp.array):
            self._per_world_baselines[key] = host_copy(tbl).copy()
          tbl.assign(unpack_array(desc, blobs))
      if reuse == "reused":
        reuse = "updated"

    frames = max(int(header.get("frames", 1)), 1)  # pyrefly: ignore[bad-argument-type]
    t_ren = time.perf_counter()
    with self.cache.activate(self.device) as blas_stats:
      for _ in range(frames):
        r.render()
      wp.synchronize_device(self.device)
    render_ms = (time.perf_counter() - t_ren) * 1000.0
    self.renders += frames
    for k, v in blas_stats.items():
      cache_stats[k] = cache_stats.get(k, 0) + v

    encode_ms = 0.0
    out_path = header.get("out")
    rgb_buf = r.outputs.rgb if r.outputs.rgb is not None else (r.outputs.cameras[0].rgb if r.outputs.cameras else None)
    if isinstance(out_path, str) and out_path and rgb_buf is not None:
      t_enc = time.perf_counter()
      rgb_spec = r.settings.outputs.rgb
      _save_image_fast(
        rgb_buf,
        Path(out_path),
        int(header.get("quality", 90)),  # pyrefly: ignore[bad-argument-type]
        planar=rgb_spec.planar if rgb_spec is not None else None,
      )
      encode_ms = (time.perf_counter() - t_enc) * 1000.0

    oracle_ms = 0.0
    oracle_res: object = None
    oracle_req = header.get("oracle")
    if oracle_req:
      t_ora = time.perf_counter()
      if isinstance(oracle_req, dict):
        tgt = oracle_req.get("target_object")
        oracle_res = compute_oracle(
          r,
          target_object=tgt if isinstance(tgt, (str, int)) else None,
          top_k=int(oracle_req.get("top_k", 5)),
        )
      else:
        oracle_res = compute_oracle(r)
      oracle_ms = (time.perf_counter() - t_ora) * 1000.0

    out_blobs: list[bytes | memoryview] = []
    out_descs: dict[str, dict[str, object]] = {}
    ret_names = header.get("return_outputs", [])
    if isinstance(ret_names, list):
      for name in ret_names:
        buf = getattr(r.outputs, str(name), None)
        if buf is not None:
          out_descs[str(name)] = pack_array(host_copy(buf), out_blobs)

    total_ms = (time.perf_counter() - t_start) * 1000.0
    return (
      {
        "ok": True,
        "revision": self.revision,
        "reuse": reuse,
        "apply_ms": round(apply_ms, 3),
        "render_ms": round(render_ms, 3),
        "encode_ms": round(encode_ms, 3),
        "oracle_ms": round(oracle_ms, 3),
        "total_ms": round(total_ms, 3),
        "cache_stats": cache_stats,
        "oracle": oracle_res,
        "outputs": out_descs,
        "instance_names": list(r.scene.instance_names),
      },
      out_blobs,
    )

  def _handle_oracle(self, header: Mapping[str, object]) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Evaluates the ~100-token Render Oracle directly on the daemon's live output buffers."""
    if self._renderer is None:
      raise RuntimeError("no rendered frame available yet")
    res = compute_oracle(
      self._renderer,
      target_object=header.get("target_object"),  # pyrefly: ignore[bad-argument-type]
      top_k=int(header.get("top_k", 5)),  # pyrefly: ignore[bad-argument-type]
      world=int(header.get("world", 0)),  # pyrefly: ignore[bad-argument-type]
      camera=int(header.get("camera", 0)),  # pyrefly: ignore[bad-argument-type]
    )
    return {"ok": True, "oracle": res}, []

  def _handle_pick_pixel(
    self, header: Mapping[str, object], blobs: list[bytearray]
  ) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Runs `Renderer.pick_pixel` on the live renderer."""
    if self._renderer is None:
      raise RuntimeError("no renderer active yet")
    r = self._renderer
    if "camera_pose" in header and header["camera_pose"] is not None:
      r.camera_pose.assign(np.ascontiguousarray(unpack_array(header["camera_pose"], blobs), np.float32))
    px = unpack_array(header["px"], blobs)
    py = unpack_array(header["py"], blobs)
    hits = r.pick_pixel(px, py, camera=int(header.get("camera", 0)))  # pyrefly: ignore[bad-argument-type]
    out_blobs: list[bytes | memoryview] = []
    arrays = {
      "hit": host_copy(hits.hit),
      "instance_id": host_copy(hits.instance_id),
      "dist": host_copy(hits.dist),
      "position": host_copy(hits.position),
      "normal": host_copy(hits.normal),
      "face_id": host_copy(hits.face_id),
    }
    return (
      {"ok": True, "hits": pack_array_dict(arrays, out_blobs), "instance_names": list(r.scene.instance_names)},
      out_blobs,
    )

  def _handle_probe_rays(
    self, header: Mapping[str, object], blobs: list[bytearray]
  ) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Runs `Renderer.probe_rays` on the live renderer."""
    if self._renderer is None:
      raise RuntimeError("no renderer active yet")
    r = self._renderer
    origins = unpack_array(header["origins"], blobs)
    directions = unpack_array(header["directions"], blobs)
    hits = r.probe_rays(
      origins,
      directions,
      max_dist=float(header.get("max_dist", 1.0e6)),  # pyrefly: ignore[bad-argument-type]
      cull=bool(header.get("cull", True)),
    )
    out_blobs: list[bytes | memoryview] = []
    arrays = {
      "hit": host_copy(hits.hit),
      "instance_id": host_copy(hits.instance_id),
      "dist": host_copy(hits.dist),
      "position": host_copy(hits.position),
      "normal": host_copy(hits.normal),
      "face_id": host_copy(hits.face_id),
    }
    return (
      {"ok": True, "hits": pack_array_dict(arrays, out_blobs), "instance_names": list(r.scene.instance_names)},
      out_blobs,
    )

  def _handle_bounding_boxes(self, header: Mapping[str, object]) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Runs `Renderer.bounding_boxes` on the live renderer."""
    if self._renderer is None:
      raise RuntimeError("no renderer active yet")
    r = self._renderer
    boxes = r.bounding_boxes(
      source=str(header.get("source", "seg")),  # pyrefly: ignore[bad-argument-type]
      occlusion=str(header.get("occlusion", "projected_box")),  # pyrefly: ignore[bad-argument-type]
    )
    out_blobs: list[bytes | memoryview] = []
    arrays = {
      "bbox_2d_tight": host_copy(boxes.bbox_2d_tight),
      "bbox_2d_loose": host_copy(boxes.bbox_2d_loose),
      "visible_pixels": host_copy(boxes.visible_pixels),
      "truncation": host_copy(boxes.truncation),
      "occlusion": host_copy(boxes.occlusion),
    }
    return (
      {
        "ok": True,
        "boxes": pack_array_dict(arrays, out_blobs),
        "object_ids": list(boxes.object_ids),
        "group_names": list(boxes.group_names) if boxes.group_names is not None else None,
      },
      out_blobs,
    )

  def dispatch(
    self, header: Mapping[str, object], blobs: list[bytearray]
  ) -> tuple[dict[str, object], list[bytes | memoryview]]:
    """Dispatches one decoded RPC request and returns `(response_header, response_blobs)`."""
    op = str(header.get("op", ""))
    try:
      if op in ("ping", "status"):
        return self.status(), []
      if op == "shutdown":
        self._running = False
        return {"ok": True, "stopped": True}, []
      if op == "sync_path":
        return self._handle_sync_path(header)
      if op == "sync_manifest":
        return self._handle_sync_manifest(header, blobs)
      if op == "put_blobs":
        return self._handle_put_blobs(header, blobs)
      if op == "render":
        return self._handle_render(header, blobs)
      if op == "oracle":
        return self._handle_oracle(header)
      if op == "pick_pixel":
        return self._handle_pick_pixel(header, blobs)
      if op == "probe_rays":
        return self._handle_probe_rays(header, blobs)
      if op == "bounding_boxes":
        return self._handle_bounding_boxes(header)
      return {"ok": False, "error": f"unknown op {op!r}"}, []
    except Exception as exc:  # noqa: BLE001  # RPC boundary reports errors cleanly to client
      return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}, []

  @staticmethod
  def _bind_locked_socket(path: Path) -> tuple[int, socket.socket]:
    """Acquires an exclusive flock on `path.lock`, probes any stale socket, and binds `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_path = path.with_name(path.name + ".lock")
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
      fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
      os.close(lock_fd)
      raise RuntimeError(f"session daemon already running on {path}") from exc
    try:
      if path.exists():
        probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
          probe.settimeout(0.25)
          probe.connect(str(path))
        except OSError:
          path.unlink(missing_ok=True)
        else:
          raise RuntimeError(f"live session daemon already listening on {path}")
        finally:
          probe.close()
      sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
      sock.bind(str(path))
      sock.listen(32)
      sock.setblocking(False)
      return lock_fd, sock
    except BaseException:
      os.close(lock_fd)
      raise

  def serve(self, path: Path) -> None:
    """Binds Unix socket `path` and multiplexes concurrent clients on one GPU thread."""
    lock_fd, sock = self._bind_locked_socket(path)
    sel = selectors.DefaultSelector()
    sel.register(sock, selectors.EVENT_READ, data=None)
    clients: set[socket.socket] = set()
    in_main = threading.current_thread() is threading.main_thread()

    def _stop(_signum: int, _frame: object) -> None:
      self._running = False

    prev_term = signal.signal(signal.SIGTERM, _stop) if in_main else None
    prev_int = signal.signal(signal.SIGINT, _stop) if in_main else None
    try:
      while self._running:
        for key, _mask in sel.select(timeout=0.1):
          if key.data is None:
            conn, _ = sock.accept()
            conn.settimeout(self.client_timeout)
            clients.add(conn)
            sel.register(conn, selectors.EVENT_READ, data=conn)
          else:
            conn = key.data
            try:
              req_head, req_blobs = recv_frame(conn)
            except (EOFError, ConnectionResetError, BrokenPipeError, TimeoutError, ValueError, OSError):
              sel.unregister(conn)
              clients.discard(conn)
              conn.close()
              continue
            resp_head, resp_blobs = self.dispatch(req_head, req_blobs)
            try:
              send_frame(conn, resp_head, resp_blobs)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
              sel.unregister(conn)
              clients.discard(conn)
              conn.close()
    finally:
      if in_main and prev_term is not None and prev_int is not None:
        signal.signal(signal.SIGTERM, prev_term)
        signal.signal(signal.SIGINT, prev_int)
      for conn in list(clients):
        sel.unregister(conn)
        conn.close()
      sel.close()
      sock.close()
      self.close()
      if path.exists():
        path.unlink(missing_ok=True)
      os.close(lock_fd)


def run_daemon(*, name: str = "default", device: str = "cuda:0", spare_lights: int = 8) -> int:
  """Entry point for running a persistent session daemon in the current process."""
  daemon = SessionDaemon(device=device, spare_lights=spare_lights)
  daemon.serve(socket_path(name))
  return 0
