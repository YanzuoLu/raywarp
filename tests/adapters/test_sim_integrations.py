"""Unit and CPU render tests for RoboLab, OpenFlyV2, and AirSim integrations."""

from __future__ import annotations

import dataclasses
import io
import math
import sys
from collections.abc import Iterator
from types import ModuleType

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp.core.sensors import LidarConfig, LidarPattern
from raywarp.integrations import robolab
from raywarp.integrations.airsim import (
  ImageRequest,
  ImageType,
  Pose,
  Quaternionr,
  RaywarpAirSimClient,
  Vector3r,
)
from raywarp.integrations.openfly import RaywarpOpenFlyBridge
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import InstanceKind


def _fake_configclass(cls: type) -> type:
  """Minimal stand-in for `isaaclab.utils.configclass` turning mutable defaults into factories."""
  for name, val in list(vars(cls).items()):
    if not name.startswith("_") and isinstance(val, dict | list | set):
      setattr(cls, name, dataclasses.field(default_factory=val.copy))
  return dataclasses.dataclass(cls)


@pytest.fixture
def fake_isaaclab(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
  """Installs minimal `isaaclab` stubs so `RaywarpRendererCfg` loads without Isaac Lab installed."""
  @dataclasses.dataclass
  class _RendererCfg:
    class_type: type | str = ""
    renderer_type: str = ""

  defs: dict[str, dict[str, object]] = {
    "isaaclab": {},
    "isaaclab.renderers": {"RenderBufferKind": str, "RenderBufferSpec": lambda c, d: (c, d)},
    "isaaclab.renderers.renderer_cfg": {"RendererCfg": _RendererCfg},
    "isaaclab.utils": {"configclass": _fake_configclass},
  }
  with monkeypatch.context() as patch:
    for mod_name in list(sys.modules):
      if mod_name == "raywarp.integrations.isaaclab.cfg" or mod_name.startswith("isaaclab"):
        patch.delitem(sys.modules, mod_name, raising=False)
    for name, attrs in defs.items():
      mod = ModuleType(name)
      mod.__dict__.update(attrs)
      patch.setitem(sys.modules, name, mod)
    yield


def _colored_targets_scene(*, z_center: float = 0.0, green_y: float = 3.0) -> rw.GpuScene[None]:
  """Lit scene with red box at (+3, 0, z_center) and green box at (0, green_y, z_center)."""
  sb = SceneBuilder()
  mat_red = sb.add_material(Material(base_color=(0.95, 0.02, 0.02), specular_roughness=0.9))
  mat_green = sb.add_material(Material(base_color=(0.02, 0.95, 0.02), specular_roughness=0.9))
  mat_floor = sb.add_material(Material(base_color=(0.4, 0.4, 0.4), specular_roughness=0.9))

  red_xf = np.eye(4, dtype=np.float32)
  red_xf[:3, 3] = [3.0, 0.0, z_center]
  sb.add_instance(InstanceKind.BOX, material=mat_red, size=(0.5, 1.5, 1.5), xform=red_xf, path="/World/red_box")

  green_xf = np.eye(4, dtype=np.float32)
  green_xf[:3, 3] = [0.0, green_y, z_center]
  sb.add_instance(InstanceKind.BOX, material=mat_green, size=(1.5, 0.5, 1.5), xform=green_xf, path="/World/green_box")

  floor_xf = np.eye(4, dtype=np.float32)
  floor_xf[:3, 3] = [0.0, 0.0, -0.05]
  sb.add_instance(InstanceKind.BOX, material=mat_floor, size=(12.0, 12.0, 0.05), xform=floor_xf, path="/World/floor")

  scene = sb.build().with_lighting(
    rw.Lighting(ambient=(0.8, 0.8, 0.8), headlight=rw.Headlight(ambient=(0.2, 0.2, 0.2), diffuse=(0.8, 0.8, 0.8)))
  )
  return rw.upload(scene, device="cpu")


def test_robolab_zero_import_and_patching(fake_isaaclab: None) -> None:
  del fake_isaaclab
  # Importing robolab itself never imports isaaclab.cfg eagerly
  assert "raywarp.integrations.isaaclab.cfg" not in sys.modules

  @dataclasses.dataclass
  class CameraCfg:
    width: int = 640
    height: int = 480
    renderer_cfg: object = None

  @dataclasses.dataclass
  class DroidCfg:
    name: str = "droid"
    wrist_cam: CameraCfg = dataclasses.field(default_factory=lambda: CameraCfg(width=320, height=240))

  @dataclasses.dataclass
  class SceneCfg:
    num_envs: int = 4
    over_shoulder_left: CameraCfg = dataclasses.field(default_factory=CameraCfg)
    robot: DroidCfg = dataclasses.field(default_factory=DroidCfg)

  @dataclasses.dataclass
  class EnvCfg:
    decimation: int = 2
    scene: SceneCfg = dataclasses.field(default_factory=SceneCfg)

  # 1. with_raywarp on camera class does not mutate original
  PatchedCam = robolab.with_raywarp(CameraCfg, fast=True, use_cuda_graph=False)
  orig_cam = CameraCfg()
  new_cam = PatchedCam(width=800)
  assert orig_cam.renderer_cfg is None
  assert new_cam.width == 800 and new_cam.height == 480
  assert getattr(new_cam.renderer_cfg, "renderer_type", None) == "raywarp"
  assert getattr(new_cam.renderer_cfg, "use_cuda_graph", None) is False
  assert getattr(new_cam.renderer_cfg, "settings", {})["reflections.enabled"] is False

  # 2. with_raywarp on nested robot config class (DroidCfg.wrist_cam)
  PatchedDroid = robolab.with_raywarp(DroidCfg, settings={"shadows.enabled": False})
  assert DroidCfg().wrist_cam.renderer_cfg is None
  droid = PatchedDroid()
  assert droid.name == "droid" and droid.wrist_cam.width == 320
  assert getattr(droid.wrist_cam.renderer_cfg, "renderer_type", None) == "raywarp"
  assert getattr(droid.wrist_cam.renderer_cfg, "settings", {}) == {"shadows.enabled": False}

  # 3. with_raywarp on instance clones without mutating original
  inst = CameraCfg(width=128)
  cloned = robolab.with_raywarp(inst)
  assert inst.renderer_cfg is None
  assert cloned.width == 128 and getattr(cloned.renderer_cfg, "renderer_type", None) == "raywarp"

  # 4. patch_env_cfg patches top-level and nested robot cameras in place
  env_cfg = EnvCfg()
  returned = robolab.patch_env_cfg(env_cfg, fast=True)
  assert returned is env_cfg
  assert env_cfg.decimation == 2 and env_cfg.scene.num_envs == 4 and env_cfg.scene.robot.name == "droid"
  assert getattr(env_cfg.scene.over_shoulder_left.renderer_cfg, "renderer_type", None) == "raywarp"
  assert getattr(env_cfg.scene.robot.wrist_cam.renderer_cfg, "renderer_type", None) == "raywarp"
  assert env_cfg.scene.over_shoulder_left.renderer_cfg is not env_cfg.scene.robot.wrist_cam.renderer_cfg


def test_openfly_bridge_pose_outputs_lidar_and_batch() -> None:
  gpu = _colored_targets_scene(z_center=0.0, green_y=3.0)
  lidar_cfg = LidarConfig(pattern=LidarPattern.grid(5, 3, h_fov_deg=20.0, v_fov_deg=(-5.0, 5.0)), max_range=20.0)
  res = (32, 32)
  cy, cx = res[1] // 2, res[0] // 2

  with RaywarpOpenFlyBridge(gpu, resolution=res, fov=90.0, nworld=2, lidar=lidar_cfg) as bridge:
    assert (bridge.camera_width, bridge.camera_height, bridge.camera_fov) == (32, 32, 90.0)

    # Looking +X (yaw=0, pitch=0) -> red box at (+3, 0, 0), front face at x = 2.5
    bridge.set_camera_pose(0.0, 0.0, 0.0, pitch=0.0, yaw=0.0, roll=0.0)
    bgr_red = bridge.get_camera_data("color")
    lit_red = bridge.get_camera_data("lit")
    depth_red = bridge.get_camera_data("depth")
    seg_red = bridge.get_camera_data("object_mask")

    assert bgr_red.shape == (32, 32, 3) and bgr_red.dtype == np.uint8
    np.testing.assert_array_equal(bgr_red, lit_red)
    # BGR channel 2 is R; channels 0 (B) and 1 (G) are low
    assert int(bgr_red[cy, cx, 2]) > 150
    assert int(bgr_red[cy, cx, 1]) < 80 and int(bgr_red[cy, cx, 0]) < 80
    assert depth_red.shape == (32, 32) and depth_red.dtype == np.float32
    np.testing.assert_allclose(depth_red[cy, cx], 2.5, atol=1e-2)
    assert seg_red.shape == (32, 32) and seg_red.dtype == np.int32
    red_seg_id = int(seg_red[cy, cx])
    assert red_seg_id >= 0

    # LiDAR at origin looking +X hits red box at x ~= 2.5 in FLU
    pts = bridge.get_lidar_data()
    assert pts.ndim == 2 and pts.shape[1] == 3 and pts.shape[0] > 0
    np.testing.assert_allclose(np.median(pts[:, 0]), 2.5, atol=0.1)

    # Yaw +90 deg -> looking +Y (green box at (0, +3, 0), front face at y = 2.5)
    bridge.set_camera_pose(0.0, 0.0, 0.0, pitch=0.0, yaw=90.0, roll=0.0)
    bgr_green = bridge.get_camera_data("color")
    depth_green = bridge.get_camera_data("depth")
    seg_green = bridge.get_camera_data("object_mask")
    assert int(bgr_green[cy, cx, 1]) > 150
    assert int(bgr_green[cy, cx, 2]) < 80 and int(bgr_green[cy, cx, 0]) < 80
    np.testing.assert_allclose(depth_green[cy, cx], 2.5, atol=1e-2)
    assert int(seg_green[cy, cx]) >= 0 and int(seg_green[cy, cx]) != red_seg_id

    # Pitch down (-26.5 deg) from z = +1.5 sees red box at (+3, 0, 0) above the floor
    bridge.set_camera_pose(0.0, 0.0, 1.5, pitch=-26.5, yaw=0.0, roll=0.0)
    bgr_down = bridge.get_camera_data("color")
    assert int(bgr_down[cy, cx, 2]) > 150 and int(bgr_down[cy, cx, 1]) < 80

    # Batched rendering of 2 distinct views in one GPU call
    batch = bridge.render_batch(np.array([[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 90, 0]], dtype=np.float32))
    assert batch.shape == (2, 32, 32, 3) and batch.dtype == np.uint8
    assert int(batch[0, cy, cx, 2]) > 150 and int(batch[0, cy, cx, 1]) < 80
    assert int(batch[1, cy, cx, 1]) > 150 and int(batch[1, cy, cx, 2]) < 80

    # Trajectory helper with OpenFlyV2 actions (3 frames chunked across nworld=2, yaw in radians)
    traj = bridge.render_trajectory(
      [{"pos": [0.0, 0.0, 0.0], "yaw": 0.0}, {"pos": [0.0, 0.0, 0.0], "yaw": math.pi / 2}, {"pos": [0.0, 0.0, 0.0], "yaw": 0.0}],
      yaw_in_radians=True,
    )
    assert traj.shape == (3, 32, 32, 3)
    assert int(traj[0, cy, cx, 2]) > 150
    assert int(traj[1, cy, cx, 1]) > 150
    assert int(traj[2, cy, cx, 2]) > 150


def test_airsim_client_ned_images_lidar_and_multidrone_batch() -> None:
  # Red target at Raywarp (+3, 0, +1) = NED (+3, 0, -1) [North, 1 m above ground]
  # Green target at Raywarp (0, -3, +1) = NED (0, +3, -1) [East, 1 m above ground]
  gpu = _colored_targets_scene(z_center=1.0, green_y=-3.0)
  lidar_cfg = LidarConfig(pattern=LidarPattern.grid(5, 3, h_fov_deg=20.0, v_fov_deg=(-5.0, 5.0)), max_range=20.0)
  res = (32, 24)
  cy, cx = res[1] // 2, res[0] // 2
  q_north = Quaternionr(0.0, 0.0, 0.0, 1.0)
  q_east = Quaternionr(0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))  # +90 deg NED yaw -> East (+Y_ned)

  with RaywarpAirSimClient(gpu, vehicles=("drone0", "drone1"), resolution=res, fov=90.0, lidar=lidar_cfg) as client:
    assert client.ping() is True
    client.confirmConnection()
    client.enableApiControl(True, "drone0")
    assert client.armDisarm(True, "drone0") is True

    # Place drone0 at NED (0, 0, -1) (= Raywarp z = +1) looking North (+X)
    pose_north = Pose(Vector3r(0.0, 0.0, -1.0), q_north)
    client.simSetVehiclePose(pose_north, vehicle_name="drone0")
    got_pose = client.simGetVehiclePose("drone0")
    np.testing.assert_allclose([got_pose.position.x_val, got_pose.position.y_val, got_pose.position.z_val], [0.0, 0.0, -1.0])
    cam_info = client.simGetCameraInfo("0", "drone0")
    assert cam_info.fov == 90.0 and cam_info.pose.position.z_val == -1.0
    expected_fovy = math.degrees(2.0 * math.atan(math.tan(math.radians(45.0)) * (res[1] / res[0])))
    assert client.renderer.cameras[0].fovy == pytest.approx(expected_fovy, rel=1e-6)

    # Request Scene (raw BGR + PNG), DepthPlanar, DepthPerspective, SurfaceNormals, Segmentation
    reqs = [
      ImageRequest("0", ImageType.Scene, pixels_as_float=False, compress=False),
      ImageRequest("0", ImageType.Scene, pixels_as_float=False, compress=True),
      ImageRequest("0", ImageType.DepthPlanar, pixels_as_float=True, compress=False),
      ImageRequest("0", ImageType.DepthPerspective, pixels_as_float=True, compress=False),
      ImageRequest("0", ImageType.SurfaceNormals, pixels_as_float=True, compress=False),
      ImageRequest("0", ImageType.Segmentation, pixels_as_float=True, compress=False),
    ]
    resps = client.simGetImages(reqs, vehicle_name="drone0")
    assert len(resps) == 6

    # Scene raw BGR sees red box at (+3, 0, +1) -> channel 2 high
    bgr = np.frombuffer(resps[0].image_data_uint8, dtype=np.uint8).reshape(res[1], res[0], 3)
    assert int(bgr[cy, cx, 2]) > 150 and int(bgr[cy, cx, 1]) < 80 and int(bgr[cy, cx, 0]) < 80

    # Scene PNG decodes identically (RGB)
    assert resps[1].image_data_uint8.startswith(b"\x89PNG")
    png_rgb = np.asarray(Image.open(io.BytesIO(resps[1].image_data_uint8)))
    np.testing.assert_array_equal(png_rgb, bgr[:, :, ::-1])

    # DepthPlanar and DepthPerspective at center match 2.5 m; off-center perspective > planar
    d_planar = np.asarray(resps[2].image_data_float, dtype=np.float32).reshape(res[1], res[0])
    d_persp = np.asarray(resps[3].image_data_float, dtype=np.float32).reshape(res[1], res[0])
    np.testing.assert_allclose(d_planar[cy, cx], 2.5, atol=1e-2)
    np.testing.assert_allclose(d_persp[cy, cx], 2.5, atol=5e-2)
    assert float(d_persp[cy, cx + 6]) > float(d_planar[cy, cx + 6])

    # SurfaceNormals: front face of red box faces -X (both NWU and NED)
    normals = np.asarray(resps[4].image_data_float, dtype=np.float32).reshape(res[1], res[0], 3)
    np.testing.assert_allclose(normals[cy, cx], [-1.0, 0.0, 0.0], atol=1e-2)

    # Segmentation hits red box segment
    seg = np.asarray(resps[5].image_data_float, dtype=np.float32).reshape(res[1], res[0])
    assert seg[cy, cx] >= 0.0

    # SurfaceNormals & Segmentation with compress=False raw uint8 bytes
    raw_ns = client.simGetImages(
      [
        ImageRequest("0", ImageType.SurfaceNormals, pixels_as_float=False, compress=False),
        ImageRequest("0", ImageType.Segmentation, pixels_as_float=False, compress=False),
      ],
      vehicle_name="drone0",
    )
    assert len(raw_ns[0].image_data_uint8) == res[0] * res[1] * 3
    assert len(raw_ns[1].image_data_uint8) == res[0] * res[1] * 3

    # LiDAR returns valid NED point cloud: points above ground have z < 0 (~ -1.0) and x ~= 2.5
    lidar_data = client.getLidarData(vehicle_name="drone0")
    assert len(lidar_data.point_cloud) > 0 and len(lidar_data.point_cloud) % 3 == 0
    pts_ned = np.asarray(lidar_data.point_cloud, dtype=np.float32).reshape(-1, 3)
    np.testing.assert_allclose(np.median(pts_ned[:, 0]), 2.5, atol=0.1)
    assert float(np.median(pts_ned[:, 2])) < -0.5

    # Turn drone0 East (+90 deg NED yaw) -> sees green box at NED (0, +3, -1)
    client.simSetVehiclePose(Pose(Vector3r(0.0, 0.0, -1.0), q_east), vehicle_name="drone0")
    east_resp = client.simGetImages([ImageRequest("0", ImageType.Scene, False, False)], vehicle_name="drone0")[0]
    east_bgr = np.frombuffer(east_resp.image_data_uint8, dtype=np.uint8).reshape(res[1], res[0], 3)
    assert int(east_bgr[cy, cx, 1]) > 150 and int(east_bgr[cy, cx, 2]) < 80

    # Local camera offset: North-facing drone with East-pointing camera also sees green box
    client.simSetVehiclePose(pose_north, vehicle_name="drone0")
    client.simSetCameraPose("0", Pose(Vector3r(), q_east), vehicle_name="drone0")
    cam_east = client.simGetImages([ImageRequest("0", ImageType.Scene, False, False)], vehicle_name="drone0")[0]
    cam_east_bgr = np.frombuffer(cam_east.image_data_uint8, dtype=np.uint8).reshape(res[1], res[0], 3)
    assert int(cam_east_bgr[cy, cx, 1]) > 150 and int(cam_east_bgr[cy, cx, 2]) < 80
    client.simSetCameraPose("0", Pose(), vehicle_name="drone0")

    # Batched multi-drone (nworld=2): drone0 looking North (red), drone1 looking East (green)
    poses_ned = np.array(
      [
        [0.0, 0.0, -1.0, q_north.x_val, q_north.y_val, q_north.z_val, q_north.w_val],
        [0.0, 0.0, -1.0, q_east.x_val, q_east.y_val, q_east.z_val, q_east.w_val],
      ],
      dtype=np.float64,
    )
    client.simSetVehiclePoses(poses_ned)
    batch_bgr = client.simGetImagesBatched("0", ImageType.Scene)
    assert batch_bgr.shape == (2, res[1], res[0], 3) and batch_bgr.dtype == np.uint8
    assert int(batch_bgr[0, cy, cx, 2]) > 150 and int(batch_bgr[0, cy, cx, 1]) < 80
    assert int(batch_bgr[1, cy, cx, 1]) > 150 and int(batch_bgr[1, cy, cx, 2]) < 80

    # Batched LiDAR: drone0 hits North (+X_ned ~= 2.5, z < 0), drone1 hits East (+Y_ned ~= 2.5)
    batch_pts, batch_mask = client.getLidarBatch()
    assert batch_pts.shape == (2, 3, 5, 3) and batch_mask.shape == (2, 3, 5)
    d0_pts = batch_pts[0][batch_mask[0]]
    d1_pts = batch_pts[1][batch_mask[1]]
    np.testing.assert_allclose(np.median(d0_pts[:, 0]), 2.5, atol=0.1)
    assert float(np.median(d0_pts[:, 2])) < -0.5
    np.testing.assert_allclose(np.median(d1_pts[:, 1]), 2.5, atol=0.1)
    assert float(np.median(d1_pts[:, 2])) < -0.5
