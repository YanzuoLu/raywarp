"""Zero-Warp Unix-socket client and transparent Raywarp SDK session hooks.

Importing and using this module never imports `warp` or initializes CUDA in the client process:
standard Raywarp Python scripts (`SceneBuilder`, `upload`, `Renderer`, `oracle`) run against a
warm persistent daemon whenever `RAYWARP_SESSION` is set or inside `with rw.session.use(...)`.
"""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import os
import socket
import sys
import threading
import time
from collections.abc import Generator, Mapping, Sequence
from pathlib import Path
from typing import Final, Literal, Self, TypedDict, Unpack, cast, final

import numpy as np

from raywarp.scene.model.mesh_update import MeshPeak
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.types import Array, Json
from raywarp.session.cache import (
  extract_image_blob,
  extract_mesh_blob,
  image_digests,
  mesh_digests,
)
from raywarp.session.oracle import OracleReport
from raywarp.session.protocol import (
  ENV_SESSION,
  MAX_BLOBS,
  MAX_FRAME_BYTES,
  pack_array,
  pack_array_dict,
  recv_frame,
  send_frame,
  socket_path,
  unpack_array,
  unpack_array_dict,
)
from raywarp.settings import RenderSettings

# Non-heavy tables transferred in every scene manifest (meshes and images stay content-addressed).
_MANIFEST_TABLES: Final = ("instances", "materials", "material_extras", "textures", "lights", "environments", "cameras")
# Safe per-batch cap for `put_blobs` (stays strictly below protocol `MAX_BLOBS` and frame cap).
_PUT_BATCH_MAX_BLOBS: Final = MAX_BLOBS - 32
_PUT_BATCH_MAX_BYTES: Final = MAX_FRAME_BYTES // 4

# Scoped active session name (`rw.session.use(...)`), overriding `RAYWARP_SESSION`.
_ACTIVE_SESSION: Final[contextvars.ContextVar[str | None]] = contextvars.ContextVar("raywarp_active_session", default=None)
_DISPATCH_LOCK: Final = threading.Lock()
_DISPATCH_INSTALLED: bool = False


def active_session() -> str | None:
  """Active session name from `rw.session.use(...)` or `RAYWARP_SESSION`, else None."""
  scoped = _ACTIVE_SESSION.get()
  if scoped is not None:
    return scoped
  env = os.environ.get(ENV_SESSION, "").strip()
  return env or None


@contextlib.contextmanager
def use(name: str = "default") -> Generator[str]:
  """Activates transparent session daemon acceleration for standard Raywarp SDK calls.

  Dispatch stays strictly on the `ContextVar` (`_ACTIVE_SESSION`) without mutating global module
  state on enter/exit, making nested, multi-threaded, and async usage completely race-free.
  """
  token = _ACTIVE_SESSION.set(name)
  try:
    yield name
  finally:
    _ACTIVE_SESSION.reset(token)


def session_upload(
  scene: Scene | str | os.PathLike[str],
  device: object = None,
  *,
  binding: object = None,
  options: object = None,
) -> object:
  """Routes `rw.upload(scene)` to `RemoteGpuScene` when a session is active, else local upload."""
  name = active_session()
  if name is not None and binding is None and isinstance(scene, (Scene, str, os.PathLike)):
    src: Scene | Path = scene if isinstance(scene, Scene) else Path(scene)
    return RemoteGpuScene(scene=src, session_name=name, device=str(device or "session"))
  from raywarp.core.pipeline.upload.build import upload as local_upload  # noqa: PLC0415

  if not isinstance(scene, Scene):
    raise TypeError(f"local rw.upload requires a host Scene, got {type(scene).__name__}")
  if options is None:
    return local_upload(scene, device, binding=binding)  # pyrefly: ignore[no-matching-overload]
  return local_upload(scene, device, binding=binding, options=options)  # pyrefly: ignore[no-matching-overload]


class _LocalRendererOptions(TypedDict, total=False):
  """Renderer options that do not cross the session protocol."""

  dynamic_mesh_budget_bytes: int | None
  dynamic_mesh_peak: MeshPeak | None


def session_renderer(  # noqa: PLR0913  # mirrors Renderer.__init__ signature
  scene: object,
  *,
  nworld: int = 1,
  cameras: Sequence[object] | object | None = None,
  resolution: tuple[int, int],
  settings: RenderSettings | None = None,
  output_arrays: object = None,
  per_world: object = None,
  **local_options: Unpack[_LocalRendererOptions],
) -> object:
  """Routes `rw.Renderer(gpu, ...)` to `RemoteRenderer` for a `RemoteGpuScene`, else local."""
  unexpected = local_options.keys() - _LocalRendererOptions.__annotations__.keys()
  if unexpected:
    raise TypeError(f"session_renderer() got an unexpected keyword argument {min(unexpected)!r}")
  if isinstance(scene, RemoteGpuScene):
    if local_options:
      raise TypeError(f"remote Renderer does not support {', '.join(local_options)}")
    return RemoteRenderer(
      scene,
      nworld=nworld,
      cameras=cameras,
      resolution=resolution,
      settings=settings,
      output_arrays=output_arrays,
      per_world=per_world,
    )
  from raywarp.core.pipeline.renderer import Renderer as LocalRenderer  # noqa: PLC0415

  return LocalRenderer(
    scene,  # pyrefly: ignore[bad-argument-type]
    nworld=nworld,
    cameras=cameras,  # pyrefly: ignore[bad-argument-type]
    resolution=resolution,
    settings=settings,
    output_arrays=output_arrays,  # pyrefly: ignore[bad-argument-type]
    per_world=per_world,  # pyrefly: ignore[bad-argument-type]
    **local_options,
  )


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class SessionCameraSpec:
  """Warp-free mirror of `raywarp.CameraSpec` used by session clients without importing Warp."""

  fovy: float = 60.0
  intrinsics: tuple[float, float, float, float] | None = None
  sensor_size: tuple[float, float] | None = None
  conform: Literal["crop", "fit"] = "crop"
  projection: Literal["perspective", "orthographic", "fisheye", "ftheta", "double_sphere"] = "perspective"
  znear: float | None = None
  zfar: float | None = None
  mount: str | None = None
  resolution: tuple[int, int] | None = None
  exposure: float = 0.0
  distortion: tuple[float, ...] | None = None
  outputs: tuple[str, ...] | None = None


def session_camera_spec(**kwargs: object) -> object:
  """Routes `rw.CameraSpec(...)` to `SessionCameraSpec` when a session is active, else local."""
  if active_session() is not None:
    return SessionCameraSpec(**kwargs)  # pyrefly: ignore[bad-argument-type]
  from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec as LocalCameraSpec  # noqa: PLC0415

  return LocalCameraSpec(**kwargs)  # pyrefly: ignore[bad-argument-type]


class _SessionRendererMeta(type):
  """ContextVar-safe callable proxy for `rw.Renderer` supporting `isinstance` and classmethods."""

  def __call__(cls, *args: object, **kwargs: object) -> object:
    return session_renderer(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  def __getattr__(cls, name: str) -> object:
    from raywarp.core.pipeline.renderer import Renderer as LocalRenderer  # noqa: PLC0415

    return getattr(LocalRenderer, name)

  def __instancecheck__(cls, instance: object) -> bool:
    if isinstance(instance, RemoteRenderer):
      return True
    mod = sys.modules.get("raywarp.core.pipeline.renderer")
    local_cls = getattr(mod, "Renderer", None) if mod is not None else None
    return isinstance(instance, local_cls) if isinstance(local_cls, type) else False


class _SessionRenderer(metaclass=_SessionRendererMeta):
  """Stateless ContextVar-dispatching facade for `raywarp.Renderer`."""


class _SessionCameraSpecMeta(type):
  """ContextVar-safe callable proxy for `rw.CameraSpec` supporting `isinstance` and attributes."""

  def __call__(cls, **kwargs: object) -> object:
    return session_camera_spec(**kwargs)

  def __getattr__(cls, name: str) -> object:
    from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec as LocalCameraSpec  # noqa: PLC0415

    return getattr(LocalCameraSpec, name)

  def __instancecheck__(cls, instance: object) -> bool:
    if isinstance(instance, SessionCameraSpec):
      return True
    mod = sys.modules.get("raywarp.core.pipeline.gpu_scene.gpu_scene")
    local_cls = getattr(mod, "CameraSpec", None) if mod is not None else None
    return isinstance(instance, local_cls) if isinstance(local_cls, type) else False


class _SessionCameraSpec(metaclass=_SessionCameraSpecMeta):
  """Stateless ContextVar-dispatching facade for `raywarp.CameraSpec`."""


def _install_session_dispatch() -> None:
  """One-time, idempotent binding of ContextVar-dispatching wrappers on the `raywarp` module."""
  global _DISPATCH_INSTALLED
  if _DISPATCH_INSTALLED:
    return
  with _DISPATCH_LOCK:
    if _DISPATCH_INSTALLED:
      return
    rw = sys.modules.get("raywarp")
    if rw is not None:
      rw.__dict__["upload"] = session_upload
      rw.__dict__["Renderer"] = _SessionRenderer
      rw.__dict__["CameraSpec"] = _SessionCameraSpec
    _DISPATCH_INSTALLED = True


def _serialize_camera(cam: object) -> dict[str, object]:
  """Converts a `CameraSpec` or `SessionCameraSpec` into a JSON-safe dictionary."""
  out: dict[str, object] = {
    "fovy": float(getattr(cam, "fovy", 60.0)),
    "conform": str(getattr(cam, "conform", "crop")),
    "projection": str(getattr(cam, "projection", "perspective")),
    "exposure": float(getattr(cam, "exposure", 0.0)),
  }
  for field in ("intrinsics", "sensor_size", "znear", "zfar", "mount", "resolution", "distortion", "outputs"):
    val = getattr(cam, field, None)
    if val is not None:
      out[field] = list(val) if isinstance(val, tuple) else val
  return out


def serialize_settings(settings: RenderSettings | None) -> dict[str, object]:
  """Serializes non-default fields of `settings` into a JSON-safe dict without importing Warp."""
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


_serialize_settings = serialize_settings


def _enabled_output_names(settings: RenderSettings) -> list[str]:
  """Names of enabled outputs on `settings.outputs`."""
  outs = settings.outputs
  return [f.name for f in dataclasses.fields(outs) if getattr(outs, f.name) is not None]


class RenderReceipt(TypedDict, total=False):
  """Structured receipt returned by `SessionClient.render` and `RemoteRenderer.render`."""

  ok: bool
  revision: int
  reuse: str
  apply_ms: float
  render_ms: float
  encode_ms: float
  oracle_ms: float
  total_ms: float
  client_ms: float
  cache_stats: dict[str, int]
  oracle: OracleReport | None
  outputs: dict[str, Array]
  instance_names: list[str]
  sync: dict[str, object]


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RemoteRayHits:
  """Host NumPy ray-query results returned by `SessionClient.pick_pixel` / `probe_rays`."""

  hit: Array
  instance_id: Array
  dist: Array
  position: Array
  normal: Array
  face_id: Array
  instance_names: tuple[str, ...] = ()


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RemoteBoundingBoxes:
  """Host NumPy bounding-box results returned by `SessionClient.bounding_boxes`."""

  object_ids: tuple[int, ...]
  group_names: tuple[str, ...] | None
  bbox_2d_tight: Array
  bbox_2d_loose: Array
  visible_pixels: Array
  truncation: Array
  occlusion: Array


@final
class SessionClient:
  """Persistent Unix-socket connection to a running `raywarp session` daemon (zero Warp import)."""

  def __init__(self, name: str = "default", *, timeout: float = 60.0) -> None:
    """Connects to the session daemon socket for `name`."""
    self.name = name
    self.path = socket_path(name)
    self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    self._sock.settimeout(timeout)
    try:
      self._sock.connect(str(self.path))
    except OSError as exc:
      self._sock.close()
      raise ConnectionError(
        f"cannot connect to raywarp session {name!r} at {self.path} (start it with: raywarp session start --name {name})"
      ) from exc
    self._closed = False

  def __enter__(self) -> Self:
    """Returns `self` for use in a `with` statement."""
    return self

  def __exit__(self, *exc: object) -> None:
    """Closes the client socket (leaves the daemon running)."""
    del exc
    self.close()

  def close(self) -> None:
    """Closes the client socket without stopping the daemon."""
    if not self._closed:
      self._closed = True
      self._sock.close()

  def _call(
    self, header: Mapping[str, object], blobs: list[bytes | memoryview] | None = None
  ) -> tuple[dict[str, object], list[bytearray]]:
    """Sends one RPC request and raises `RuntimeError` if the daemon reports an error."""
    send_frame(self._sock, header, blobs)
    resp, resp_blobs = recv_frame(self._sock)
    if not resp.get("ok"):
      raise RuntimeError(f"raywarp session error: {resp.get('error', 'unknown error')}")
    return resp, resp_blobs

  def status(self) -> dict[str, object]:
    """Queries daemon health, PID, device, active scene, and cache statistics."""
    resp, _ = self._call({"op": "status"})
    return resp

  def shutdown(self) -> dict[str, object]:
    """Asks the daemon to cleanly release GPU resources and exit."""
    resp, _ = self._call({"op": "shutdown"})
    self.close()
    return resp

  def sync(self, scene: Scene | str | os.PathLike[str], *, force: bool = False) -> dict[str, object]:
    """Syncs a host `Scene` or scene file path to the daemon using content-addressed delta IPC."""
    if isinstance(scene, (str, os.PathLike)):
      req: dict[str, object] = {"op": "sync_path", "path": str(Path(scene).expanduser().resolve())}
      if force:
        req["force"] = True
      resp, _ = self._call(req)
      return resp
    return self._sync_host_scene(scene)

  def _sync_host_scene(self, scene: Scene) -> dict[str, object]:
    """Transfers only lightweight scene tables + missing mesh/image blobs by content digest."""
    m_digests = mesh_digests(scene)
    i_digests = image_digests(scene)
    m_hex = [d.hex() for d in m_digests]
    i_hex = [d.hex() for d in i_digests]
    tables_dict: dict[str, Array] = {}
    all_tables = scene.tables()
    for tname in _MANIFEST_TABLES:
      for col, arr in all_tables[tname].arrays().items():
        tables_dict[f"{tname}.{col}"] = arr
    manifest_blobs: list[bytes | memoryview] = []
    tables_desc = pack_array_dict(tables_dict, manifest_blobs)
    safe_meta: dict[str, Json] = {k: v for k, v in scene.meta.items() if k != "mesh_digests"}
    req: dict[str, object] = {
      "op": "sync_manifest",
      "mesh_digests": m_hex,
      "image_digests": i_hex,
      "tables": tables_desc,
      "meta": safe_meta,
    }
    resp, _ = self._call(req, manifest_blobs)
    if resp.get("status") != "need_blobs":
      return resp

    miss_m = [int(i) for i in resp.get("missing_meshes", [])]  # pyrefly: ignore[not-iterable]
    miss_i = [int(i) for i in resp.get("missing_images", [])]  # pyrefly: ignore[not-iterable]
    self._upload_missing_blobs(scene, m_hex, i_hex, miss_m, miss_i)
    resp2, _ = self._call(req, manifest_blobs)
    return resp2

  def _upload_missing_blobs(
    self,
    scene: Scene,
    m_hex: list[str],
    i_hex: list[str],
    miss_m: list[int],
    miss_i: list[int],
  ) -> None:
    """Uploads missing mesh and image blobs in protocol-bounded `put_blobs` batches."""
    put_blobs: list[bytes | memoryview] = []
    batch_bytes = 0
    meshes_payload: dict[str, dict[str, dict[str, object]]] = {}
    images_payload: dict[str, dict[str, dict[str, object]]] = {}
    sent_meshes: set[str] = set()
    sent_images: set[str] = set()

    def _flush() -> None:
      nonlocal batch_bytes
      if not meshes_payload and not images_payload:
        return
      self._call({"op": "put_blobs", "meshes": meshes_payload, "images": images_payload}, put_blobs)
      put_blobs.clear()
      meshes_payload.clear()
      images_payload.clear()
      batch_bytes = 0

    for idx in miss_m:
      h = m_hex[idx]
      if h in sent_meshes:
        continue
      sent_meshes.add(h)
      blob = extract_mesh_blob(scene, idx)
      item_bytes = sum(a.nbytes for a in blob.values())
      if put_blobs and (len(put_blobs) + len(blob) > _PUT_BATCH_MAX_BLOBS or batch_bytes + item_bytes > _PUT_BATCH_MAX_BYTES):
        _flush()
      meshes_payload[h] = pack_array_dict(blob, put_blobs)
      batch_bytes += item_bytes

    for idx in miss_i:
      h = i_hex[idx]
      if h in sent_images:
        continue
      sent_images.add(h)
      blob = extract_image_blob(scene, idx)
      item_bytes = sum(a.nbytes for a in blob.values())
      if put_blobs and (len(put_blobs) + len(blob) > _PUT_BATCH_MAX_BLOBS or batch_bytes + item_bytes > _PUT_BATCH_MAX_BYTES):
        _flush()
      images_payload[h] = pack_array_dict(blob, put_blobs)
      batch_bytes += item_bytes

    _flush()

  def render(  # noqa: PLR0913  # keyword-only options of one render call
    self,
    scene: Scene | str | os.PathLike[str] | None = None,
    *,
    cameras: Sequence[object] | None = None,
    fovy: float = 60.0,
    resolution: tuple[int, int] = (512, 512),
    settings: RenderSettings | None = None,
    camera_pose: Array | Sequence[object] | None = None,
    per_world: Mapping[str, Array] | None = None,
    frames: int = 1,
    out: str | os.PathLike[str] | None = None,
    quality: int = 90,
    oracle: bool | Mapping[str, object] = False,
    return_outputs: Sequence[str] | None = None,
  ) -> RenderReceipt:
    """Optionally syncs `scene` and renders on the warm daemon, returning receipt + outputs."""
    t0 = time.perf_counter()
    sync_receipt: dict[str, object] | None = None
    if scene is not None:
      sync_receipt = self.sync(scene)
    cam_list = [_serialize_camera(c) for c in cameras] if cameras is not None else [{"fovy": float(fovy)}]
    blobs: list[bytes | memoryview] = []
    req: dict[str, object] = {
      "op": "render",
      "cameras": cam_list,
      "resolution": [resolution[0], resolution[1]],
      "settings": _serialize_settings(settings),
      "frames": frames,
      "quality": quality,
      "oracle": dict(oracle) if isinstance(oracle, Mapping) else oracle,
      "return_outputs": list(return_outputs) if return_outputs is not None else [],
    }
    if out is not None:
      req["out"] = str(Path(out).expanduser().resolve())
    if camera_pose is not None:
      req["camera_pose"] = pack_array(np.asarray(camera_pose, np.float32), blobs)
    if per_world:
      req["per_world"] = {k: pack_array(np.asarray(v), blobs) for k, v in per_world.items()}
    resp, resp_blobs = self._call(req, blobs)
    outputs_raw = resp.get("outputs", {})
    unpacked: dict[str, Array] = {}
    if isinstance(outputs_raw, dict):
      for k, desc in outputs_raw.items():
        unpacked[str(k)] = unpack_array(desc, resp_blobs)
    resp["outputs"] = unpacked
    if sync_receipt is not None:
      resp["sync"] = sync_receipt
    resp["client_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return cast("RenderReceipt", resp)

  def oracle(
    self,
    *,
    target_object: str | int | None = None,
    top_k: int = 5,
    world: int = 0,
    camera: int = 0,
  ) -> OracleReport:
    """Evaluates the ~100-token Render Oracle on the daemon's last rendered frame."""
    resp, _ = self._call(
      {
        "op": "oracle",
        "target_object": target_object,
        "top_k": top_k,
        "world": world,
        "camera": camera,
      }
    )
    out = resp["oracle"]
    if not isinstance(out, dict):
      raise RuntimeError("malformed oracle response from session daemon")
    return cast("OracleReport", out)

  def pick_pixel(
    self,
    px: int | Array | Sequence[int],
    py: int | Array | Sequence[int],
    *,
    camera: int = 0,
    camera_pose: Array | Sequence[object] | None = None,
  ) -> RemoteRayHits:
    """Runs `Renderer.pick_pixel` on the daemon's warm ray tracer."""
    blobs: list[bytes | memoryview] = []
    req: dict[str, object] = {
      "op": "pick_pixel",
      "px": pack_array(np.atleast_1d(np.asarray(px, np.int32)), blobs),
      "py": pack_array(np.atleast_1d(np.asarray(py, np.int32)), blobs),
      "camera": camera,
    }
    if camera_pose is not None:
      req["camera_pose"] = pack_array(np.asarray(camera_pose, np.float32), blobs)
    resp, resp_blobs = self._call(req, blobs)
    arrs = unpack_array_dict(resp["hits"], resp_blobs)
    names = tuple(str(n) for n in resp.get("instance_names", []))  # pyrefly: ignore[not-iterable]
    return RemoteRayHits(
      hit=arrs["hit"],
      instance_id=arrs["instance_id"],
      dist=arrs["dist"],
      position=arrs["position"],
      normal=arrs["normal"],
      face_id=arrs["face_id"],
      instance_names=names,
    )

  def probe_rays(
    self,
    origins: Array | Sequence[Sequence[float]] | Sequence[float],
    directions: Array | Sequence[Sequence[float]] | Sequence[float],
    *,
    max_dist: float = 1.0e6,
    cull: bool = True,
  ) -> RemoteRayHits:
    """Runs `Renderer.probe_rays` on the daemon's warm ray tracer."""
    blobs: list[bytes | memoryview] = []
    req: dict[str, object] = {
      "op": "probe_rays",
      "origins": pack_array(np.atleast_2d(np.asarray(origins, np.float32)), blobs),
      "directions": pack_array(np.atleast_2d(np.asarray(directions, np.float32)), blobs),
      "max_dist": float(max_dist),
      "cull": cull,
    }
    resp, resp_blobs = self._call(req, blobs)
    arrs = unpack_array_dict(resp["hits"], resp_blobs)
    names = tuple(str(n) for n in resp.get("instance_names", []))  # pyrefly: ignore[not-iterable]
    return RemoteRayHits(
      hit=arrs["hit"],
      instance_id=arrs["instance_id"],
      dist=arrs["dist"],
      position=arrs["position"],
      normal=arrs["normal"],
      face_id=arrs["face_id"],
      instance_names=names,
    )

  def bounding_boxes(
    self,
    *,
    source: Literal["seg", "semantic"] = "seg",
    occlusion: Literal["projected_box", "exact"] = "projected_box",
  ) -> RemoteBoundingBoxes:
    """Runs `Renderer.bounding_boxes` on the daemon's last rendered frame."""
    resp, resp_blobs = self._call({"op": "bounding_boxes", "source": source, "occlusion": occlusion})
    arrs = unpack_array_dict(resp["boxes"], resp_blobs)
    obj_ids = tuple(int(x) for x in resp.get("object_ids", []))  # pyrefly: ignore[not-iterable]
    raw_groups = resp.get("group_names")
    group_names = tuple(str(x) for x in raw_groups) if isinstance(raw_groups, list) else None
    return RemoteBoundingBoxes(
      object_ids=obj_ids,
      group_names=group_names,
      bbox_2d_tight=arrs["bbox_2d_tight"],
      bbox_2d_loose=arrs["bbox_2d_loose"],
      visible_pixels=arrs["visible_pixels"],
      truncation=arrs["truncation"],
      occlusion=arrs["occlusion"],
    )


# Transparent drop-in proxies for normal Raywarp SDK scripts -----------------------------------


@final
@dataclasses.dataclass(frozen=True, slots=True)
class RemoteGpuScene:
  """Lightweight Warp-free handle returned by `rw.upload(scene)` when a session is active."""

  scene: Scene | Path
  session_name: str
  device: str = "session"


@final
class _RemoteBuffer:
  """Writable buffer handle supporting `.assign(array)` like a Warp array."""

  def __init__(self, on_assign: object) -> None:
    """Creates a handle invoking `on_assign(value)` on `.assign(value)`."""
    self._on_assign = on_assign
    self.value: Array | None = None

  def assign(self, value: object) -> None:
    """Records `value` as a float32/typed NumPy array for the next daemon call."""
    arr = np.asarray(value)
    self.value = arr
    if callable(self._on_assign):
      self._on_assign(arr)


@final
class _RemotePerWorld:
  """Dictionary-like per-world table proxy supporting `r.per_world[field].assign(...)`."""

  def __init__(self) -> None:
    """Creates an empty override recorder."""
    self.overrides: dict[str, Array] = {}

  def __getitem__(self, field: str) -> _RemoteBuffer:
    """Returns a writable buffer handle for `field`."""
    return _RemoteBuffer(lambda arr: self.overrides.__setitem__(field, arr))


@final
class _RemoteOutputs:
  """Container exposing unpacked NumPy output arrays (`rgb`, `depth`, `seg`, `hdr`, ...)."""

  def __init__(self) -> None:
    """Initializes empty output attributes."""
    self.rgb: Array | None = None
    self.depth: Array | None = None
    self.seg: Array | None = None
    self.hdr: Array | None = None
    self.normal: Array | None = None
    self.albedo: Array | None = None
    self.semantic: Array | None = None

  def update(self, arrays: Mapping[str, Array]) -> None:
    """Updates output attributes from daemon response arrays."""
    for name, arr in arrays.items():
      setattr(self, name, arr)


@final
class RemoteRenderer:
  """Drop-in Warp-free `Renderer` proxy backed by a persistent `raywarp session` daemon."""

  def __init__(  # noqa: PLR0913  # mirrors Renderer.__init__ signature
    self,
    scene: RemoteGpuScene,
    *,
    nworld: int = 1,
    cameras: Sequence[object] | object | None = None,
    resolution: tuple[int, int],
    settings: RenderSettings | None = None,
    output_arrays: object = None,
    per_world: object = None,
  ) -> None:
    """Connects to the active session daemon and syncs `scene`."""
    del output_arrays, per_world
    if nworld != 1:
      raise ValueError(f"RemoteRenderer supports nworld=1 (got {nworld})")
    self.scene = scene
    self.nworld = 1
    self.width, self.height = resolution[0], resolution[1]
    self.settings: RenderSettings = settings if settings is not None else RenderSettings()
    if cameras is None:
      self.cameras: list[object] = [SessionCameraSpec(fovy=60.0)]
    elif isinstance(cameras, Sequence) and not isinstance(cameras, (str, bytes)):
      self.cameras = list(cameras)
    else:
      self.cameras = [cameras]
    self.ncam = len(self.cameras)
    self._pose: Array | None = None
    self.camera_pose = _RemoteBuffer(self._set_pose)
    self.per_world = _RemotePerWorld()
    self.outputs = _RemoteOutputs()
    self.last_receipt: RenderReceipt = {}
    self._client = SessionClient(scene.session_name)
    self._sync_receipt = self._client.sync(scene.scene)
    self._synced = True

  def _set_pose(self, arr: Array) -> None:
    """Stores the camera pose array for the next daemon call."""
    self._pose = np.asarray(arr, np.float32)

  def __enter__(self) -> Self:
    """Returns `self` for `with rw.Renderer(...) as r:`."""
    return self

  def __exit__(self, *exc: object) -> None:
    """Closes the client socket (keeping the daemon warm)."""
    del exc
    self.close()

  def close(self) -> None:
    """Closes the client connection (daemon stays warm for the next script run)."""
    self._client.close()

  def update_settings(self, **changes: object) -> None:
    """Updates `self.settings` (sent to the daemon on the next `render`)."""
    self.settings = self.settings.replace(**changes)

  def render(
    self,
    sim: object = None,
    *,
    out: str | os.PathLike[str] | None = None,
    quality: int = 90,
    frames: int = 1,
    oracle: bool | Mapping[str, object] = False,
    fetch_outputs: bool | None = None,
  ) -> RenderReceipt:
    """Renders on the warm daemon and populates `self.outputs` and `self.last_receipt`."""
    del sim
    want_fetch = (out is None) if fetch_outputs is None else fetch_outputs
    ret_names = _enabled_output_names(self.settings) if want_fetch else []
    resp = self._client.render(
      cameras=self.cameras,
      resolution=(self.width, self.height),
      settings=self.settings,
      camera_pose=self._pose,
      per_world=self.per_world.overrides or None,
      frames=frames,
      out=out,
      quality=quality,
      oracle=oracle,
      return_outputs=ret_names,
    )
    self.per_world.overrides.clear()
    outs = resp.get("outputs")
    if isinstance(outs, dict):
      self.outputs.update(outs)
    self.last_receipt = resp
    return resp

  def save(self, path: str | os.PathLike[str], *, quality: int = 90, oracle: bool = False) -> RenderReceipt:
    """Renders and writes `path` directly on the daemon (zero pixel IPC)."""
    return self.render(out=path, quality=quality, oracle=oracle, fetch_outputs=False)

  def _remote_oracle(
    self,
    *,
    target_object: str | int | None = None,
    top_k: int = 5,
    world: int = 0,
    camera: int = 0,
  ) -> OracleReport:
    """Evaluates `rw.oracle(r)` on the daemon's live output buffers without transferring pixels."""
    return self._client.oracle(target_object=target_object, top_k=top_k, world=world, camera=camera)

  def pick_pixel(
    self,
    px: int | Array | Sequence[int],
    py: int | Array | Sequence[int],
    *,
    camera: int = 0,
  ) -> RemoteRayHits:
    """Runs `pick_pixel` on the daemon's warm ray tracer."""
    return self._client.pick_pixel(px, py, camera=camera, camera_pose=self._pose)

  def probe_rays(
    self,
    origins: Array | Sequence[Sequence[float]] | Sequence[float],
    directions: Array | Sequence[Sequence[float]] | Sequence[float],
    *,
    max_dist: float = 1.0e6,
    cull: bool = True,
  ) -> RemoteRayHits:
    """Runs `probe_rays` on the daemon's warm ray tracer."""
    return self._client.probe_rays(origins, directions, max_dist=max_dist, cull=cull)

  def bounding_boxes(
    self,
    *,
    source: Literal["seg", "semantic"] = "seg",
    occlusion: Literal["projected_box", "exact"] = "projected_box",
  ) -> RemoteBoundingBoxes:
    """Runs `bounding_boxes` on the daemon's last rendered frame."""
    return self._client.bounding_boxes(source=source, occlusion=occlusion)


def connect(name: str | None = None, *, timeout: float = 60.0) -> SessionClient:
  """Connects to the running session daemon `name` (defaults to active session or `'default'`)."""
  resolved = name if name is not None else (active_session() or "default")
  return SessionClient(resolved, timeout=timeout)


def status(name: str = "default") -> dict[str, object]:
  """Queries status of the session daemon `name`."""
  with SessionClient(name, timeout=5.0) as client:
    return client.status()


def stop(name: str = "default") -> dict[str, object]:
  """Stops the running session daemon `name`."""
  with SessionClient(name, timeout=10.0) as client:
    return client.shutdown()


_install_session_dispatch()
