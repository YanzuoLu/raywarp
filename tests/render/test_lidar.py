"""CPU render tests for batched GPU LiDAR sensor (`LidarPattern`, `LidarSensor`)."""

from __future__ import annotations

import numpy as np

import raywarp as rw
from raywarp.core.sensors import LidarConfig, LidarNoise, LidarPattern, LidarSensor
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import InstanceKind


def _box_room_scene() -> rw.GpuScene[None]:
  """Simple scene with a wall box at x = +3.0 m (front face at x = +2.5 m) and ground plane."""
  sb = SceneBuilder()
  mat_wall = sb.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.5))
  mat_floor = sb.add_material(Material(base_color=(0.3, 0.3, 0.3), specular_roughness=0.8))
  wall_xf = np.eye(4, dtype=np.float32)
  wall_xf[:3, 3] = [3.0, 0.0, 0.0]
  sb.add_instance(InstanceKind.BOX, material=mat_wall, size=(0.5, 4.0, 4.0), xform=wall_xf, path="/World/wall")
  floor_xf = np.eye(4, dtype=np.float32)
  floor_xf[:3, 3] = [0.0, 0.0, -1.0]
  sb.add_instance(InstanceKind.BOX, material=mat_floor, size=(10.0, 10.0, 0.1), xform=floor_xf, path="/World/floor")
  return rw.upload(sb.build(), device="cpu")


def test_lidar_pattern_presets() -> None:
  for pat, expected in (
    (LidarPattern.ouster_os0(channels=32, horizontal=64), (32, 64)),
    (LidarPattern.ouster_os1(channels=16, horizontal=32), (16, 32)),
    (LidarPattern.velodyne_vlp16(horizontal=40), (16, 40)),
    (LidarPattern.hesai_xt32(horizontal=40), (32, 40)),
    (LidarPattern.livox_mid360(n_lines=8, samples_per_line=20), (8, 20)),
    (LidarPattern.grid(16, 8, h_fov_deg=90.0, v_fov_deg=(-10.0, 10.0)), (8, 16)),
  ):
    assert pat.shape == expected
    norms = np.linalg.norm(pat.directions, axis=-1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    assert pat.timestamps.min() >= 0.0 and pat.timestamps.max() <= 1.0


def test_lidar_sensor_ranges_points_intensity_and_geometry_only() -> None:
  gpu = _box_room_scene()
  # Forward-looking 3x5 grid centered along +x
  pat = LidarPattern.grid(5, 3, h_fov_deg=20.0, v_fov_deg=(-5.0, 5.0))
  cfg = LidarConfig(pattern=pat, min_range=0.2, max_range=20.0, intensity=True, world_points=True, segmentation=True)

  with LidarSensor(gpu, cfg, nworld=2) as sensor:
    # Underlying renderer MUST be geometry-only (no shading compiled)
    assert not sensor.renderer.features.any_rgb
    # World 0 at origin, World 1 shifted 0.5 m closer to wall (x = +0.5)
    poses = np.array(
      [
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        [[0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
      ],
      dtype=np.float32,
    )
    sensor.pose.assign(poses)
    out = sensor.scan()

    ranges = out.ranges.numpy()
    mask = out.hit_mask.numpy()
    pts = out.points.numpy()
    assert out.world_points is not None and out.intensity is not None and out.seg is not None
    wpts = out.world_points.numpy()
    inten = out.intensity.numpy()
    seg = out.seg.numpy()

    assert ranges.shape == (2, 3, 5)
    assert mask[0, 1, 2] and mask[1, 1, 2]
    # Center beam points straight along +X: wall front face is at x = 2.5 m
    np.testing.assert_allclose(ranges[0, 1, 2], 2.5, atol=1e-3)
    np.testing.assert_allclose(ranges[1, 1, 2], 2.0, atol=1e-3)
    np.testing.assert_allclose(pts[0, 1, 2], [2.5, 0.0, 0.0], atol=1e-3)
    np.testing.assert_allclose(wpts[1, 1, 2], [2.5, 0.0, 0.0], atol=1e-3)
    assert 0.0 < inten[0, 1, 2] <= 1.0
    assert seg[0, 1, 2] == 0


def test_lidar_noise_and_dropout_deterministic() -> None:
  gpu = _box_room_scene()
  pat = LidarPattern.grid(16, 8, h_fov_deg=30.0, v_fov_deg=(-10.0, 10.0))
  noise = LidarNoise(range_std=0.05, range_rel_std=0.01, dropout_prob=0.25, grazing_dropout_cos=0.1, seed=42)
  cfg = LidarConfig(pattern=pat, min_range=0.2, max_range=20.0, noise=noise, intensity=False)

  with LidarSensor(gpu, cfg, nworld=1) as sensor:
    out_a = sensor.scan(frame_seed=7)
    r_a = out_a.ranges.numpy().copy()
    m_a = out_a.hit_mask.numpy().copy()

    out_b = sensor.scan(frame_seed=7)
    np.testing.assert_array_equal(out_b.ranges.numpy(), r_a)
    np.testing.assert_array_equal(out_b.hit_mask.numpy(), m_a)

    # Dropout dropped some returns, and noise perturbed valid returns around 2.5 m
    assert 0 < int(m_a.sum()) < pat.n_rays
    valid_r = r_a[m_a]
    assert float(valid_r.tolist()[0]) > 0.0
    assert max(valid_r.tolist()) - min(valid_r.tolist()) > 0.05


def test_lidar_per_world_rolling_shutter() -> None:
  gpu = _box_room_scene()
  pat = LidarPattern.grid(9, 1, h_fov_deg=20.0, v_fov_deg=(0.0, 0.0))
  cfg = LidarConfig(pattern=pat, min_range=0.2, max_range=20.0, rolling_shutter=True, intensity=False)

  with LidarSensor(gpu, cfg, nworld=2) as sensor:
    assert sensor._ray_world_stride == pat.n_rays
    # World 0 is stationary; World 1 translates +1.0 m toward the wall during scan_dt=1.0
    sensor.linear_vel.assign(np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32))
    out = sensor.scan(scan_dt=1.0)
    r = out.ranges.numpy()
    # At tau=0 (col 0) both worlds start at same distance; at tau=1 (col -1) world 1 is ~1 m closer!
    np.testing.assert_allclose(r[0, 0, 0], r[1, 0, 0], atol=1e-3)
    assert r[0, 0, -1] - r[1, 0, -1] > 0.8

    # Also test end-pose interpolation mode (world 1 ends at x = +0.8)
    sensor.end_pose.assign(
      np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], [0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32)
    )
    out2 = sensor.scan(use_end_pose=True)
    r2 = out2.ranges.numpy()
    np.testing.assert_allclose(r2[0, 0, 0], r2[1, 0, 0], atol=1e-3)
    assert r2[0, 0, -1] - r2[1, 0, -1] > 0.65


def test_lidar_min_range_zero_sky_miss_active_worlds_and_mounted_rolling_shutter() -> None:
  import warp as wp

  from raywarp.scene.model.types import Camera

  sb = SceneBuilder()
  mat_wall = sb.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.5))
  wall_xf = np.eye(4, dtype=np.float32)
  wall_xf[:3, 3] = [3.0, 0.0, 0.0]
  sb.add_instance(InstanceKind.BOX, material=mat_wall, size=(0.5, 1.0, 1.0), xform=wall_xf, path="/World/wall")
  # Authored scene camera at x = +1.0 looking along +X (for mounted rolling-shutter test).
  cam_xf = np.eye(4, dtype=np.float32)
  cam_xf[:3, 3] = [1.0, 0.0, 0.0]
  sb.add_camera("rig_cam", Camera(xform=cam_xf[:3]))
  gpu = rw.upload(sb.build(), device="cpu")

  # 1) min_range == 0.0: beams pointing backward (-X, sky) MUST NOT be marked as hits!
  pat_360 = LidarPattern.grid(8, 1, h_fov_deg=360.0, v_fov_deg=(0.0, 0.0))
  cfg0 = LidarConfig(pattern=pat_360, min_range=0.0, max_range=20.0, intensity=False)
  with LidarSensor(gpu, cfg0, nworld=2) as sensor0:
    out0 = sensor0.scan()
    mask0 = out0.hit_mask.numpy()
    ranges0 = out0.ranges.numpy()
    # Azimuth 0 (+X) hits the wall at 2.5 m; azimuth 180 deg (col 4, -X) is sky -> miss!
    assert mask0[0, 0, 0]
    np.testing.assert_allclose(ranges0[0, 0, 0], 2.5, atol=1e-3)
    assert not mask0[0, 0, 4]
    assert ranges0[0, 0, 4] == 0.0

    # 2) active= skips world 1 without mutating its outputs!
    sensor0.pose.assign(
      np.array(
        [[[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]]],
        dtype=np.float32,
      )
    )
    active_w0 = wp.array([0], dtype=wp.int32, device="cpu")
    out_active = sensor0.scan(active=active_w0)
    # World 1 was skipped, so its range stays 2.5 (NOT updated to 1.5)!
    np.testing.assert_allclose(out_active.ranges.numpy()[1, 0, 0], 2.5, atol=1e-3)

  # 3) Mounted rolling-shutter use_end_pose=True uses the resolved mount pose (x=1.0), NOT identity!
  pat_fwd = LidarPattern.grid(5, 1, h_fov_deg=10.0, v_fov_deg=(0.0, 0.0))
  cfg_m = LidarConfig(pattern=pat_fwd, min_range=0.1, max_range=20.0, rolling_shutter=True, intensity=False, mount="rig_cam")
  with LidarSensor(gpu, cfg_m, nworld=1) as sensor_m:
    # End pose equals the mount pose (x=1.0, identity) -> zero motion -> range stays 1.5 m.
    sensor_m.end_pose.assign(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    out_m = sensor_m.scan(use_end_pose=True)
    r_m = out_m.ranges.numpy()[0, 0]
    np.testing.assert_allclose(r_m[0], 1.5, atol=0.05)
    np.testing.assert_allclose(r_m[-1], 1.5, atol=0.05)
