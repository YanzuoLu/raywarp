"""Zero-dependency OpenFlyV2 bridge on Raywarp (`RaywarpOpenFlyBridge`)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import SupportsFloat, SupportsIndex, final

import numpy as np
import numpy.typing as npt
import warp as wp

from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.sensors.lidar import LidarConfig, LidarSensor
from raywarp.settings import ColorOutput, DepthOutput, IdOutput, Outputs, RenderSettings

_Q_FLU2OPENGL = np.array([0.5, -0.5, -0.5, 0.5], dtype=np.float64)


def _qmul(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
  """Vectorized Hamilton product of XYZW quaternions."""
  ax, ay, az, aw = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
  bx, by, bz, bw = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
  return np.stack([
    aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
    aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz,
  ], axis=-1)


def _pyr_to_poses(poses_n6: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
  """Converts `(N, 6)` `[x, y, z, pitch, yaw, roll]` (deg, FLU) to camera and FLU `(N, 7)` poses."""
  p, y, r = np.deg2rad(poses_n6[:, 3]), np.deg2rad(poses_n6[:, 4]), np.deg2rad(poses_n6[:, 5])
  z = np.zeros(poses_n6.shape[0], dtype=np.float64)
  qz = np.stack([z, z, np.sin(0.5 * y), np.cos(0.5 * y)], axis=-1)
  qy = np.stack([z, np.sin(-0.5 * p), z, np.cos(-0.5 * p)], axis=-1)
  qx = np.stack([np.sin(0.5 * r), z, z, np.cos(0.5 * r)], axis=-1)
  q_flu = _qmul(_qmul(qz, qy), qx)
  pos = poses_n6[:, :3]
  return (
    np.concatenate([pos, _qmul(q_flu, _Q_FLU2OPENGL)], axis=-1).astype(np.float32),
    np.concatenate([pos, q_flu], axis=-1).astype(np.float32),
  )


def _num(val: object) -> float:
  """Extracts an optional numeric value as float (None -> 0.0)."""
  if val is None:
    return 0.0
  if isinstance(val, SupportsFloat | SupportsIndex):
    return float(val)
  raise TypeError(f"expected numeric angle, got {type(val).__name__}")


@final
class RaywarpOpenFlyBridge[S]:
  """Drop-in OpenFlyV2 camera + LiDAR bridge backed by a batched Raywarp `Renderer`."""

  def __init__(
    self, scene: GpuScene[S], *, resolution: tuple[int, int] = (896, 896), fov: float = 90.0,
    nworld: int = 1, lidar: LidarConfig | None = None, settings: RenderSettings | None = None,
  ) -> None:
    """Initializes the camera renderer and optional LiDAR sensor for `nworld` parallel views.
    `fov` is the horizontal field of view in degrees (converted to vertical `fovy` for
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
    self.camera_width, self.camera_height, self.camera_fov, self.nworld = resolution[0], resolution[1], float(fov), nworld
    tx = math.tan(0.5 * math.radians(fov))
    fovy = math.degrees(2.0 * math.atan(tx * (self.camera_height / self.camera_width)))
    # Start with RGB only; depth and seg are enabled lazily when requested.
    outputs = Outputs(rgb=ColorOutput(channels=3))
    base = RenderSettings() if settings is None else settings
    self.renderer: Renderer[S] = Renderer(
      scene, nworld=nworld, cameras=[CameraSpec(fovy=fovy)], resolution=resolution, settings=base.replace(outputs=outputs)
    )
    self.lidar: LidarSensor[S] | None = LidarSensor(scene, lidar, nworld=nworld, settings=settings) if lidar else None
    cam0, flu0 = _pyr_to_poses(np.zeros((nworld, 6), dtype=np.float64))
    self._cam_poses: npt.NDArray[np.float32] = cam0[:, None, :].copy()
    self._lidar_poses: npt.NDArray[np.float32] = flu0[:, None, :].copy()
    self._active_worlds: wp.array[int, [int]] = wp.array(
      np.arange(nworld).astype(np.int32), dtype=int, device=self.renderer.device
    )
    self._dirty = self._lidar_dirty = True

  def _check_world(self, world: int) -> int:
    """Validates `0 <= world < self.nworld` (rejects negative wrap-around indexing)."""
    if not 0 <= world < self.nworld:
      raise ValueError(f"world index {world} out of range [0, {self.nworld})")
    return world

  def set_camera_pose(
    self, x: float, y: float, z: float, pitch: float, yaw: float, roll: float = 0.0, *, world: int = 0
  ) -> None:
    """Sets camera and LiDAR pose from OpenFlyV2 FLU coords and `(pitch, yaw, roll)` in degrees."""
    w = self._check_world(world)
    pose = np.array([[x, y, z, pitch, yaw, roll]], dtype=np.float64)
    if not np.all(np.isfinite(pose)):
      raise ValueError("set_camera_pose: pose contains non-finite values")
    cam, flu = _pyr_to_poses(pose)
    self._cam_poses[w, 0], self._lidar_poses[w, 0] = cam[0], flu[0]
    self._dirty = self._lidar_dirty = True

  def _ensure_output(self, camera_type: str) -> None:
    """Lazily enables depth or seg outputs on first request."""
    cur = self.renderer.settings.outputs
    rgb, depth, seg = cur.rgb, cur.depth, cur.seg
    changed = False
    if camera_type == "depth" and depth is None:
      depth = DepthOutput(convention="planar", miss="inf")
      changed = True
    elif camera_type == "object_mask" and seg is None:
      seg = IdOutput()
      changed = True
    elif camera_type not in ("color", "lit", "depth", "object_mask"):
      raise ValueError(f"unsupported camera_type {camera_type!r}")
    if changed:
      self.renderer.update_settings(outputs=Outputs(rgb=rgb, depth=depth, seg=seg))
      self._dirty = True

  def get_camera_data(self, camera_type: str = "color", *, world: int = 0, sim: S | None = None) -> np.ndarray:
    """Returns BGR uint8 (`color`/`lit`), float32 depth (`depth`), or int32 seg (`object_mask`)."""
    w = self._check_world(world)
    self._ensure_output(camera_type)
    if self._dirty or sim is not None:
      self.renderer.camera_pose.assign(self._cam_poses)
      self.renderer.render(sim)
      self._dirty = False
    outs = self.renderer.outputs
    if camera_type in ("color", "lit"):
      assert outs.rgb is not None
      return np.ascontiguousarray(host_copy(outs.rgb[w, 0])[:, :, ::-1], dtype=np.uint8)
    if camera_type == "depth":
      assert outs.depth is not None
      return np.ascontiguousarray(host_copy(outs.depth[w, 0]), dtype=np.float32)
    if camera_type == "object_mask":
      assert outs.seg is not None
      return np.ascontiguousarray(host_copy(outs.seg[w, 0]), dtype=np.int32)
    raise ValueError(f"unsupported camera_type {camera_type!r}")

  def get_lidar_data(self, *, world: int = 0, sim: S | None = None) -> npt.NDArray[np.float32]:
    """Returns `(M, 3)` float32 valid LiDAR hit points in the sensor FLU frame."""
    w = self._check_world(world)
    if self.lidar is None:
      raise RuntimeError("LiDAR is not configured; pass lidar=LidarConfig(...) to RaywarpOpenFlyBridge")
    if self._lidar_dirty or sim is not None:
      self.lidar.pose.assign(self._lidar_poses)
      self.lidar.scan(sim)
      self._lidar_dirty = False
    pts = np.asarray(host_copy(self.lidar.outputs.points[w]), dtype=np.float32)
    mask = np.asarray(host_copy(self.lidar.outputs.hit_mask[w]), dtype=np.bool_)
    return np.ascontiguousarray(pts[mask], dtype=np.float32)

  def render_batch(self, poses_n6: npt.ArrayLike, *, sim: S | None = None) -> npt.NDArray[np.uint8]:
    """Renders `N <= nworld` `[x,y,z,pitch,yaw,roll]` views in one GPU call -> `(N,H,W,3)` BGR."""
    arr = np.asarray(poses_n6, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] > self.nworld:
      raise ValueError(f"poses_n6 must have shape (N<={self.nworld}, 6), got {arr.shape}")
    if (n := arr.shape[0]) == 0:
      return np.empty((0, self.camera_height, self.camera_width, 3), dtype=np.uint8)
    if not np.all(np.isfinite(arr)):
      raise ValueError("poses_n6 contains non-finite values")
    cam, flu = _pyr_to_poses(arr)
    self._cam_poses[:n, 0], self._lidar_poses[:n, 0] = cam, flu
    self.renderer.camera_pose.assign(self._cam_poses)
    active = self._active_worlds[:n] if n < self.nworld else None
    self.renderer.render(sim, active=active)
    self._dirty, self._lidar_dirty = n < self.nworld, True
    assert self.renderer.outputs.rgb is not None
    return np.ascontiguousarray(host_copy(self.renderer.outputs.rgb[:n, 0])[:, :, :, ::-1], dtype=np.uint8)

  def render_trajectory(
    self, actions: Sequence[Mapping[str, object]], *, yaw_in_radians: bool = False, sim: S | None = None
  ) -> npt.NDArray[np.uint8]:
    """Renders OpenFlyV2 `actions` (`[{"pos": [x,y,z], "yaw": ...}, ...]`) -> `(T, H, W, 3)` BGR.

    `pitch` and `roll` are in degrees; set `yaw_in_radians=True` when `yaw` is in radians.
    """
    if not actions:
      return np.empty((0, self.camera_height, self.camera_width, 3), dtype=np.uint8)
    yaw_scale = 180.0 / math.pi if yaw_in_radians else 1.0
    poses = np.array(
      [[*np.asarray(a["pos"], dtype=np.float64)[:3], _num(a.get("pitch")), _num(a.get("yaw")) * yaw_scale, _num(a.get("roll"))]
       for a in actions],
      dtype=np.float64,
    )
    return np.concatenate(
      [self.render_batch(poses[i : i + self.nworld], sim=sim) for i in range(0, len(actions), self.nworld)], axis=0
    )

  def stop(self) -> None:
    """Closes the underlying renderer and optional LiDAR sensor."""
    self.renderer.close()
    if self.lidar is not None:
      self.lidar.close()

  def __enter__(self) -> RaywarpOpenFlyBridge[S]:
    """Context manager entry."""
    return self

  def __exit__(self, *_: object) -> None:
    """Closes resources on context exit."""
    self.stop()
