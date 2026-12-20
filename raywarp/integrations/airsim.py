"""Zero-dependency AirSim-compatible client on Raywarp (`RaywarpAirSimClient`)."""

from __future__ import annotations

import dataclasses
import io
import math
import time
from collections.abc import Sequence
from enum import IntEnum
from typing import final

import numpy as np
import numpy.typing as npt

from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.sensors.lidar import LidarConfig, LidarSensor
from raywarp.settings import ColorOutput, DepthOutput, IdOutput, NormalOutput, Outputs, RenderSettings

_NED_SIGN = np.array([1.0, -1.0, -1.0], dtype=np.float64)
_Q_NED_SIGN = np.array([1.0, -1.0, -1.0, 1.0], dtype=np.float64)
_Q_FLU2OPENGL = np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float64)


@dataclasses.dataclass
class Vector3r:
  """AirSim 3D vector in NED coordinates."""

  x_val: float = 0.0
  y_val: float = 0.0
  z_val: float = 0.0


@dataclasses.dataclass
class Quaternionr:
  """AirSim XYZW quaternion in NED coordinates."""

  x_val: float = 0.0
  y_val: float = 0.0
  z_val: float = 0.0
  w_val: float = 1.0


@dataclasses.dataclass
class Pose:
  """AirSim rigid pose (`position` + `orientation`) in NED coordinates."""

  position: Vector3r = dataclasses.field(default_factory=Vector3r)
  orientation: Quaternionr = dataclasses.field(default_factory=Quaternionr)


class ImageType(IntEnum):
  """AirSim camera image types."""

  Scene = 0
  DepthPlanar = 1
  DepthPerspective = 2
  Segmentation = 5
  SurfaceNormals = 6


@dataclasses.dataclass
class ImageRequest:
  """AirSim image capture request."""

  camera_name: str = "0"
  image_type: ImageType = ImageType.Scene
  pixels_as_float: bool = False
  compress: bool = True


@dataclasses.dataclass
class ImageResponse:
  """AirSim image capture response."""

  image_data_uint8: bytes = b""
  image_data_float: list[float] = dataclasses.field(default_factory=list)
  camera_position: Vector3r = dataclasses.field(default_factory=Vector3r)
  camera_orientation: Quaternionr = dataclasses.field(default_factory=Quaternionr)
  time_stamp: int = 0
  message: str = ""
  pixels_as_float: bool = False
  compress: bool = True
  width: int = 0
  height: int = 0
  image_type: ImageType = ImageType.Scene


@dataclasses.dataclass
class CameraInfo:
  """AirSim camera pose and horizontal field of view [degrees]."""

  pose: Pose = dataclasses.field(default_factory=Pose)
  fov: float = 90.0


@dataclasses.dataclass
class LidarData:
  """AirSim LiDAR point cloud (`point_cloud`: flat `[x0, y0, z0, ...]` in NED)."""

  point_cloud: list[float] = dataclasses.field(default_factory=list)
  time_stamp: int = 0
  pose: Pose = dataclasses.field(default_factory=Pose)
  segmentation: list[int] = dataclasses.field(default_factory=list)


def _qmul(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
  """Vectorized Hamilton product of XYZW quaternions."""
  ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
  bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
  return np.stack([
    aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz,
  ], axis=-1)


def _qrot(q: npt.NDArray[np.float64], v: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
  """Rotates 3D vector(s) `v` by unit XYZW quaternion(s) `q`."""
  qn = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
  t = 2.0 * np.cross(qn[..., :3], v)
  return v + qn[..., 3:4] * t + np.cross(qn[..., :3], t)


def _encode_rgb(rgb: npt.NDArray[np.uint8], compress: bool) -> bytes:
  """Encodes `(H, W, 3)` uint8 RGB as PNG bytes (`compress=True`) or raw BGR bytes."""
  if not compress:
    return np.ascontiguousarray(rgb[:, :, ::-1]).tobytes()
  from PIL import Image  # noqa: PLC0415  # optional dependency, only needed when compress=True

  buf = io.BytesIO()
  Image.fromarray(rgb, mode="RGB").save(buf, format="PNG")
  return buf.getvalue()


def _pose_arr(p: Pose) -> npt.NDArray[np.float64]:
  """Packs `Pose` into `[x, y, z, qx, qy, qz, qw]`."""
  return np.array(
    [p.position.x_val, p.position.y_val, p.position.z_val, p.orientation.x_val, p.orientation.y_val, p.orientation.z_val,
     p.orientation.w_val],
    dtype=np.float64,
  )


def _normalize_poses(arr: npt.NDArray[np.float64], name: str) -> npt.NDArray[np.float64]:
  """Validates finiteness of `(..., 7)` `[x, y, z, qx, qy, qz, qw]` pose(s) and normalizes
  quaternions (defaulting zero-norm quaternions to identity `(0, 0, 0, 1)`)."""
  if not np.all(np.isfinite(arr)):
    raise ValueError(f"{name} contains non-finite values")
  out = arr.copy()
  q = out[..., 3:7]
  norm = np.linalg.norm(q, axis=-1, keepdims=True)
  ident = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
  out[..., 3:7] = np.where(norm < 1e-12, ident, q / np.where(norm < 1e-12, 1.0, norm))
  return out


def _arr_pose(a: npt.NDArray[np.float64]) -> Pose:
  """Unpacks `[x, y, z, qx, qy, qz, qw]` into `Pose`."""
  return Pose(Vector3r(float(a[0]), float(a[1]), float(a[2])), Quaternionr(float(a[3]), float(a[4]), float(a[5]), float(a[6])))


@final
class RaywarpAirSimClient[S]:
  """Drop-in AirSim client backed by a batched Raywarp `Renderer` and optional `LidarSensor`."""

  def __init__(
    self, scene: GpuScene[S], *, vehicles: Sequence[str] = ("",), cameras: Sequence[str] | None = None,
    resolution: tuple[int, int] = (640, 480), fov: float = 90.0, lidar: LidarConfig | None = None,
    settings: RenderSettings | None = None,
  ) -> None:
    """Initializes batched camera rendering and optional LiDAR for `vehicles` x `cameras`.
    `fov` is AirSim's horizontal field of view in degrees (converted to vertical `fovy` for
    Raywarp's `CameraSpec`)."""
    if not (math.isfinite(fov) and 0.0 < fov < 180.0):
      raise ValueError(f"fov must be in (0, 180) degrees, got {fov}")
    if (
      len(resolution) != 2
      or isinstance(resolution[0], bool)
      or isinstance(resolution[1], bool)
      or not isinstance(resolution[0], int)
      or not isinstance(resolution[1], int)
      or resolution[0] <= 0
      or resolution[1] <= 0
    ):
      raise ValueError(f"resolution must be positive (width, height) integers, got {resolution!r}")
    self._vehicles: tuple[str, ...] = tuple(vehicles) or ("",)
    self._cameras: tuple[str, ...] = tuple(cameras) if cameras else ("0",)
    self._vmap: dict[str, int] = {name: i for i, name in enumerate(self._vehicles)}
    self._cmap: dict[str, int] = {name: i for i, name in enumerate(self._cameras)}
    self._width, self._height = resolution[0], resolution[1]
    tx = math.tan(0.5 * math.radians(fov))
    ty = tx * (self._height / self._width)
    self._fov = float(fov)
    self._fovy = math.degrees(2.0 * math.atan(ty))
    nworld, ncam = len(self._vehicles), len(self._cameras)
    # Start with RGB only; depth / normal / seg are enabled lazily on first request.
    outputs = Outputs(rgb=ColorOutput(channels=3))
    base = RenderSettings() if settings is None else settings
    self.renderer: Renderer[S] = Renderer(
      scene, nworld=nworld, cameras=[CameraSpec(fovy=self._fovy) for _ in range(ncam)],
      resolution=resolution, settings=base.replace(outputs=outputs),
    )
    self._enabled_types: set[ImageType] = {ImageType.Scene}
    lidar_cfg = dataclasses.replace(lidar, world_points=True) if lidar is not None else None
    self.lidar: LidarSensor[S] | None = LidarSensor(scene, lidar_cfg, nworld=nworld, settings=settings) if lidar_cfg else None
    self._veh_poses: npt.NDArray[np.float64] = np.zeros((nworld, 7), dtype=np.float64)
    self._veh_poses[:, 6] = 1.0
    self._cam_local: npt.NDArray[np.float64] = np.zeros((nworld, ncam, 7), dtype=np.float64)
    self._cam_local[:, :, 6] = 1.0
    self._api_control: list[bool] = [False] * nworld
    self._armed: list[bool] = [False] * nworld
    self._dirty = self._lidar_dirty = True
    xs = ((np.arange(self._width).astype(np.float64) + 0.5) / self._width * 2.0 - 1.0) * tx
    ys = (1.0 - (np.arange(self._height).astype(np.float64) + 0.5) / self._height * 2.0) * ty
    self._persp_scale: npt.NDArray[np.float32] = np.sqrt(1.0 + xs[None, :] ** 2 + ys[:, None] ** 2).astype(np.float32)

  def _vid(self, name: str) -> int:
    """Resolves `name` to its world index (empty string defaults to vehicle 0)."""
    if name == "" and "" not in self._vmap:
      return 0
    if name not in self._vmap:
      raise KeyError(f"unknown vehicle {name!r}; available: {self._vehicles}")
    return self._vmap[name]

  def _cid(self, name: str) -> int:
    """Resolves `name` to its camera index."""
    if name not in self._cmap:
      raise KeyError(f"unknown camera {name!r}; available: {self._cameras}")
    return self._cmap[name]

  def _world_cam_ned(self) -> npt.NDArray[np.float64]:
    """`(nworld, ncam, 7)` world NED camera poses combining vehicle poses and local offsets."""
    vp, vq = self._veh_poses[:, None, :3], self._veh_poses[:, None, 3:]
    return np.concatenate([vp + _qrot(vq, self._cam_local[:, :, :3]), _qmul(vq, self._cam_local[:, :, 3:])], axis=-1)

  def _ensure_outputs(self, types: Sequence[ImageType]) -> None:
    """Lazily enables only the Raywarp outputs needed for `types` (zero 4-AOV cost for RGB)."""
    cur = self.renderer.settings.outputs
    rgb, depth, normal, seg = cur.rgb, cur.depth, cur.normal, cur.seg
    changed = False
    for t in types:
      if t == ImageType.Scene and rgb is None:
        rgb = ColorOutput(channels=3)
        changed = True
      elif t in (ImageType.DepthPlanar, ImageType.DepthPerspective) and depth is None:
        depth = DepthOutput(convention="planar", miss="inf")
        changed = True
      elif t == ImageType.SurfaceNormals and normal is None:
        normal = NormalOutput()
        changed = True
      elif t == ImageType.Segmentation and seg is None:
        seg = IdOutput()
        changed = True
    if changed:
      self.renderer.update_settings(outputs=Outputs(rgb=rgb, depth=depth, normal=normal, seg=seg))
      self._dirty = True

  def _sync_render(self, sim: S | None = None) -> None:
    """Converts NED camera poses to Raywarp OpenGL poses and renders if dirty or `sim` given."""
    if not self._dirty and sim is None:
      return
    ned = self._world_cam_ned()
    cam_rw = np.concatenate([ned[..., :3] * _NED_SIGN, _qmul(ned[..., 3:] * _Q_NED_SIGN, _Q_FLU2OPENGL)], axis=-1)
    self.renderer.camera_pose.assign(cam_rw.astype(np.float32))
    self.renderer.render(sim)
    self._dirty = False

  def _sync_lidar(self, sim: S | None = None) -> None:
    """Converts NED vehicle poses to Raywarp FLU poses and scans LiDAR if dirty or `sim` given."""
    if self.lidar is None:
      raise RuntimeError("LiDAR is not configured; pass lidar=LidarConfig(...) to RaywarpAirSimClient")
    if not self._lidar_dirty and sim is None:
      return
    flu_rw = np.concatenate([self._veh_poses[:, :3] * _NED_SIGN, self._veh_poses[:, 3:] * _Q_NED_SIGN], axis=-1)
    self.lidar.pose.assign(flu_rw[:, None, :].astype(np.float32))
    self.lidar.scan(sim)
    self._lidar_dirty = False

  def ping(self) -> bool:
    """Returns `True` (client is always connected in-process)."""
    return True

  def confirmConnection(self) -> None:
    """No-op AirSim connection check."""

  def enableApiControl(self, is_enabled: bool, vehicle_name: str = "") -> None:
    """Toggles API control state for `vehicle_name`."""
    self._api_control[self._vid(vehicle_name)] = is_enabled

  def armDisarm(self, arm: bool, vehicle_name: str = "") -> bool:
    """Arms or disarms `vehicle_name` and returns the new state."""
    self._armed[self._vid(vehicle_name)] = arm
    return arm

  def simSetVehiclePose(self, pose: Pose, ignore_collision: bool = True, vehicle_name: str = "") -> None:
    """Sets `vehicle_name` pose in AirSim NED coordinates."""
    del ignore_collision
    self._veh_poses[self._vid(vehicle_name)] = _normalize_poses(_pose_arr(pose), "pose")
    self._dirty = self._lidar_dirty = True

  def simGetVehiclePose(self, vehicle_name: str = "") -> Pose:
    """Returns `vehicle_name` pose in AirSim NED coordinates."""
    return _arr_pose(self._veh_poses[self._vid(vehicle_name)])

  def simSetVehiclePoses(self, poses_ned_n7: npt.ArrayLike) -> None:
    """Sets all vehicle NED poses `(N, 7)` `[x, y, z, qx, qy, qz, qw]` in one batch."""
    arr = np.asarray(poses_ned_n7, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 7 or arr.shape[0] > len(self._vehicles):
      raise ValueError(f"poses_ned_n7 must have shape (N<={len(self._vehicles)}, 7), got {arr.shape}")
    self._veh_poses[: arr.shape[0]] = _normalize_poses(arr, "poses_ned_n7")
    self._dirty = self._lidar_dirty = True

  def simSetCameraPose(self, camera_name: str, pose: Pose, vehicle_name: str = "") -> None:
    """Sets local NED pose offset of `camera_name` relative to `vehicle_name`."""
    self._cam_local[self._vid(vehicle_name), self._cid(camera_name)] = _normalize_poses(_pose_arr(pose), "pose")
    self._dirty = True

  def simGetCameraInfo(self, camera_name: str, vehicle_name: str = "") -> CameraInfo:
    """Returns world NED pose and horizontal FOV of `camera_name` on `vehicle_name`."""
    return CameraInfo(pose=_arr_pose(self._world_cam_ned()[self._vid(vehicle_name), self._cid(camera_name)]), fov=self._fov)

  def _extract_single(self, vid: int, cid: int, t: ImageType) -> np.ndarray:
    """Downloads only `[vid, cid]` on device before `host_copy` (`Scene` RGB, others NED/SI)."""
    outs = self.renderer.outputs
    if t == ImageType.Scene:
      assert outs.rgb is not None
      return np.ascontiguousarray(host_copy(outs.rgb[vid, cid]), dtype=np.uint8)
    if t in (ImageType.DepthPlanar, ImageType.DepthPerspective):
      assert outs.depth is not None
      d = np.asarray(host_copy(outs.depth[vid, cid]), dtype=np.float32)
      return np.ascontiguousarray(d * self._persp_scale if t == ImageType.DepthPerspective else d)
    if t == ImageType.SurfaceNormals:
      assert outs.normal is not None
      nrm = np.asarray(host_copy(outs.normal[vid, cid]), dtype=np.float32)
      return np.ascontiguousarray((nrm * _NED_SIGN).astype(np.float32))
    assert outs.seg is not None
    return np.ascontiguousarray(host_copy(outs.seg[vid, cid]), dtype=np.int32)

  def _extract_batch(self, cid: int, t: ImageType) -> np.ndarray:
    """Downloads only camera `cid` across all vehicles (`Scene` in RGB, others in NED/SI units)."""
    outs = self.renderer.outputs
    if t == ImageType.Scene:
      assert outs.rgb is not None
      return np.ascontiguousarray(host_copy(outs.rgb[:, cid]), dtype=np.uint8)
    if t in (ImageType.DepthPlanar, ImageType.DepthPerspective):
      assert outs.depth is not None
      d = np.asarray(host_copy(outs.depth[:, cid]), dtype=np.float32)
      return np.ascontiguousarray(d * self._persp_scale[None] if t == ImageType.DepthPerspective else d)
    if t == ImageType.SurfaceNormals:
      assert outs.normal is not None
      nrm = np.asarray(host_copy(outs.normal[:, cid]), dtype=np.float32)
      return np.ascontiguousarray((nrm * _NED_SIGN).astype(np.float32))
    assert outs.seg is not None
    return np.ascontiguousarray(host_copy(outs.seg[:, cid]), dtype=np.int32)

  def simGetImages(
    self, requests: Sequence[ImageRequest], vehicle_name: str = "", *, sim: S | None = None
  ) -> list[ImageResponse]:
    """Renders (if dirty or `sim` given) and returns `ImageResponse` for each `ImageRequest`."""
    self._ensure_outputs([ImageType(req.image_type) for req in requests])
    self._sync_render(sim)
    vid = self._vid(vehicle_name)
    ts, cam_ned = time.time_ns(), self._world_cam_ned()[vid]
    # Cache per-(cid, image_type) downloads within one call (e.g. raw + PNG for the same camera).
    downloaded: dict[tuple[int, ImageType], np.ndarray] = {}
    responses: list[ImageResponse] = []
    for req in requests:
      cid, t = self._cid(req.camera_name), ImageType(req.image_type)
      key = (cid, t)
      if key not in downloaded:
        if t == ImageType.DepthPerspective and (cid, ImageType.DepthPlanar) in downloaded:
          downloaded[key] = np.ascontiguousarray(downloaded[(cid, ImageType.DepthPlanar)] * self._persp_scale)
        else:
          downloaded[key] = self._extract_single(vid, cid, t)
      arr = downloaded[key]
      u8, flt = b"", []
      if t == ImageType.Scene:
        u8 = _encode_rgb(arr, req.compress)
      elif req.pixels_as_float:
        flt = arr.astype(np.float32).ravel().tolist()
      elif t in (ImageType.DepthPlanar, ImageType.DepthPerspective):
        g = np.repeat(np.clip(arr * (255.0 / 100.0), 0.0, 255.0).astype(np.uint8)[..., None], 3, axis=-1)
        u8 = _encode_rgb(g, req.compress)
      elif t == ImageType.SurfaceNormals:
        u8 = _encode_rgb(np.clip((arr * 0.5 + 0.5) * 255.0, 0.0, 255.0).astype(np.uint8), req.compress)
      else:
        s = (arr + 1).astype(np.uint32)
        u8 = _encode_rgb(np.stack([(s * 67) & 255, (s * 131) & 255, (s * 197) & 255], axis=-1).astype(np.uint8), req.compress)
      pose = _arr_pose(cam_ned[cid])
      responses.append(
        ImageResponse(
          image_data_uint8=u8, image_data_float=flt, camera_position=pose.position, camera_orientation=pose.orientation,
          time_stamp=ts, pixels_as_float=req.pixels_as_float, compress=req.compress,
          width=self._width, height=self._height, image_type=t,
        )
      )
    return responses

  def simGetImagesBatched(
    self, camera_name: str = "0", image_type: ImageType = ImageType.Scene, *, sim: S | None = None
  ) -> np.ndarray:
    """Renders all vehicles in one GPU call and returns `(N, H, W, ...)` (`Scene` as BGR uint8)."""
    t = ImageType(image_type)
    self._ensure_outputs([t])
    self._sync_render(sim)
    arr = self._extract_batch(self._cid(camera_name), t)
    return np.ascontiguousarray(arr[:, :, :, ::-1], dtype=np.uint8) if t == ImageType.Scene else arr

  def getLidarData(self, lidar_name: str = "", vehicle_name: str = "", *, sim: S | None = None) -> LidarData:
    """Returns valid world-NED LiDAR hits for `vehicle_name` as an AirSim `LidarData`."""
    del lidar_name
    self._sync_lidar(sim)
    assert self.lidar is not None and self.lidar.outputs.world_points is not None
    vid = self._vid(vehicle_name)
    mask = np.asarray(host_copy(self.lidar.outputs.hit_mask[vid]), dtype=np.bool_)
    wpts = np.asarray(host_copy(self.lidar.outputs.world_points[vid]), dtype=np.float32)
    pts_ned = (wpts[mask] * _NED_SIGN).astype(np.float32)
    seg_arr = self.lidar.outputs.seg
    seg = np.asarray(host_copy(seg_arr[vid]), dtype=np.int32)[mask].tolist() if seg_arr is not None else []
    return LidarData(
      point_cloud=pts_ned.ravel().tolist(),
      time_stamp=time.time_ns(),
      pose=self.simGetVehiclePose(vehicle_name),
      segmentation=seg,
    )

  def getLidarBatch(self, *, sim: S | None = None) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.bool_]]:
    """Scans all vehicles in one GPU call -> `(points_ned (N, H, W, 3), hit_mask (N, H, W))`."""
    self._sync_lidar(sim)
    assert self.lidar is not None and self.lidar.outputs.world_points is not None
    pts_ned = (np.asarray(host_copy(self.lidar.outputs.world_points), dtype=np.float32) * _NED_SIGN).astype(np.float32)
    return np.ascontiguousarray(pts_ned), np.ascontiguousarray(host_copy(self.lidar.outputs.hit_mask), dtype=np.bool_)

  def close(self) -> None:
    """Closes the underlying renderer and optional LiDAR sensor."""
    self.renderer.close()
    if self.lidar is not None:
      self.lidar.close()

  def __enter__(self) -> RaywarpAirSimClient[S]:
    """Context manager entry."""
    return self

  def __exit__(self, *_: object) -> None:
    """Closes resources on context exit."""
    self.close()
