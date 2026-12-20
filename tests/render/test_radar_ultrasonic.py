"""CPU render tests for batched GPU Ultrasonic and 77 GHz FMCW Radar sensors."""

from __future__ import annotations

import math

import numpy as np

import raywarp as rw
from raywarp.core.sensors.radar import RadarConfig, RadarSensor
from raywarp.core.sensors.ultrasonic import UltrasonicConfig, UltrasonicSensor
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import InstanceKind


def _flat_wall_scene(
  front_x: float = 1.5,
  *,
  metalness: float = 0.0,
  roughness: float = 0.8,
  tilt_deg: float = 0.0,
) -> rw.GpuScene[None]:
  """Builds a single-wall scene perpendicular to +X (or tilted around +Z by `tilt_deg`)."""
  sb = SceneBuilder()
  mat = sb.add_material(Material(base_color=(0.7, 0.7, 0.7), base_metalness=metalness, specular_roughness=roughness))
  xf = np.eye(4, dtype=np.float32)
  if tilt_deg == 0.0:
    half_t = 0.5
    xf[:3, 3] = [front_x + half_t, 0.0, 0.0]
    size = (half_t, 4.0, 4.0)
  else:
    rad = math.radians(tilt_deg)
    c, s = math.cos(rad), math.sin(rad)
    xf[0, 0], xf[0, 1] = c, -s
    xf[1, 0], xf[1, 1] = s, c
    xf[:3, 3] = [front_x, 0.0, 0.0]
    size = (0.005, 6.0, 4.0)
  sb.add_instance(InstanceKind.BOX, material=mat, size=size, xform=xf, path="/World/wall")
  return rw.upload(sb.build(), device="cpu")


def test_ultrasonic_flat_wall_range_and_geometry_only() -> None:
  gpu = _flat_wall_scene(front_x=1.5)
  cfg = UltrasonicConfig(fov_deg=30.0, nrays=128, min_range=0.02, max_range=4.5, max_incidence_deg=65.0, range_noise_std=0.005)
  with UltrasonicSensor(gpu, cfg, nworld=1) as sensor:
    assert not sensor.renderer.features.any_rgb
    out = sensor.scan(seed=0)
    rng = out.range_m.numpy()
    mask = out.hit_mask.numpy()
    echo = out.echo_strength.numpy()
    inc_cos = out.min_incidence_cos.numpy()

    assert rng.shape == (1,)
    assert bool(mask[0])
    assert abs(float(rng[0]) - 1.5) < 0.02
    assert 0.0 < float(echo[0]) <= 1.0
    assert float(inc_cos[0]) > 0.99


def test_ultrasonic_grazing_tilt_specular_rejection() -> None:
  gpu = _flat_wall_scene(front_x=1.5, tilt_deg=80.0)
  cfg_reject = UltrasonicConfig(fov_deg=30.0, nrays=128, max_range=4.5, max_incidence_deg=65.0, range_noise_std=0.0)
  with UltrasonicSensor(gpu, cfg_reject, nworld=1) as sensor:
    out = sensor.scan(seed=0)
    assert not bool(out.hit_mask.numpy()[0])
    np.testing.assert_allclose(out.range_m.numpy()[0], cfg_reject.max_range, atol=1e-5)
    assert float(out.echo_strength.numpy()[0]) == 0.0
    assert float(out.min_incidence_cos.numpy()[0]) == 0.0

  # Sanity check: relaxing max_incidence_deg above 80 deg recovers the geometric hit.
  cfg_accept = UltrasonicConfig(fov_deg=30.0, nrays=128, max_range=4.5, max_incidence_deg=85.0, range_noise_std=0.0)
  with UltrasonicSensor(gpu, cfg_accept, nworld=1) as sensor_ok:
    out_ok = sensor_ok.scan(seed=0)
    assert bool(out_ok.hit_mask.numpy()[0])
    assert float(out_ok.range_m.numpy()[0]) < cfg_accept.max_range


def test_ultrasonic_batched_nworld_two_distances() -> None:
  gpu = _flat_wall_scene(front_x=3.0)
  cfg = UltrasonicConfig(fov_deg=30.0, nrays=128, max_range=4.5, range_noise_std=0.0)
  with UltrasonicSensor(gpu, cfg, nworld=2) as sensor:
    poses = np.array(
      [
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],  # 3.0 m from wall
        [[1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],  # 1.5 m from wall
      ],
      dtype=np.float32,
    )
    sensor.pose.assign(poses)
    out = sensor.scan(seed=0)
    rng = out.range_m.numpy()
    mask = out.hit_mask.numpy()

    assert bool(mask[0]) and bool(mask[1])
    np.testing.assert_allclose(rng[0], 3.0, atol=1e-3)
    np.testing.assert_allclose(rng[1], 1.5, atol=1e-3)


def test_radar_presets_and_geometry_only() -> None:
  auto = RadarConfig.automotive_77ghz()
  robo = RadarConfig.robotics_short_range()
  assert auto.frequency_ghz == 77.0 and auto.max_range > robo.max_range
  assert robo.h_fov_deg >= auto.h_fov_deg

  gpu = _flat_wall_scene(front_x=5.0, metalness=1.0, roughness=0.1)
  with RadarSensor(gpu, robo, nworld=1) as sensor:
    assert not sensor.renderer.features.any_rgb
    out = sensor.scan(seed=0)
    assert out.ranges.numpy().shape == (1, robo.n_elevation, robo.n_azimuth)
    assert out.points.numpy().shape == (1, robo.n_elevation, robo.n_azimuth, 3)


def test_radar_metal_vs_dielectric_rcs_and_snr() -> None:
  gpu_metal = _flat_wall_scene(front_x=5.0, metalness=1.0, roughness=0.1)
  gpu_matte = _flat_wall_scene(front_x=5.0, metalness=0.0, roughness=0.9)
  cfg = RadarConfig(
    h_fov_deg=20.0,
    v_fov_deg=10.0,
    n_azimuth=9,
    n_elevation=5,
    range_noise_std=0.0,
    doppler_noise_std=0.0,
  )
  with RadarSensor(gpu_metal, cfg) as s_metal, RadarSensor(gpu_matte, cfg) as s_matte:
    out_m = s_metal.scan(seed=0)
    out_d = s_matte.scan(seed=0)
    # Center beam (el=2, az=4) points straight along +X at both identical walls.
    assert bool(out_m.hit_mask.numpy()[0, 2, 4]) and bool(out_d.hit_mask.numpy()[0, 2, 4])
    rcs_m = float(out_m.rcs_dbsm.numpy()[0, 2, 4])
    rcs_d = float(out_d.rcs_dbsm.numpy()[0, 2, 4])
    snr_m = float(out_m.snr_db.numpy()[0, 2, 4])
    snr_d = float(out_d.snr_db.numpy()[0, 2, 4])

    assert rcs_m - rcs_d > 10.0
    assert snr_m - snr_d > 10.0
    np.testing.assert_allclose(snr_m - snr_d, rcs_m - rcs_d, atol=1e-4)


def test_radar_range_r4_snr_dropoff_and_batched_worlds() -> None:
  gpu = _flat_wall_scene(front_x=10.0, metalness=0.8, roughness=0.2)
  cfg = RadarConfig(
    h_fov_deg=20.0,
    v_fov_deg=10.0,
    n_azimuth=9,
    n_elevation=5,
    max_range=80.0,
    range_noise_std=0.0,
    doppler_noise_std=0.0,
  )
  with RadarSensor(gpu, cfg, nworld=2) as sensor:
    # World 0 at x=5.0 -> 5 m from wall; World 1 at x=0.0 -> 10 m from wall (2x farther).
    poses = np.array(
      [
        [[5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
      ],
      dtype=np.float32,
    )
    sensor.pose.assign(poses)
    out = sensor.scan(seed=0)
    r0 = float(out.ranges.numpy()[0, 2, 4])
    r1 = float(out.ranges.numpy()[1, 2, 4])
    snr0 = float(out.snr_db.numpy()[0, 2, 4])
    snr1 = float(out.snr_db.numpy()[1, 2, 4])

    np.testing.assert_allclose(r0, 5.0, atol=1e-3)
    np.testing.assert_allclose(r1, 10.0, atol=1e-3)
    # 1 / r^4 drop-off when doubling distance: exact 40 * log10(2) ~= 12.0412 dB.
    expected_drop = 40.0 * math.log10(2.0)
    np.testing.assert_allclose(snr0 - snr1, expected_drop, atol=1e-3)


def test_radar_doppler_sensor_and_target_velocity() -> None:
  gpu = _flat_wall_scene(front_x=10.0, metalness=1.0, roughness=0.2)
  cfg = RadarConfig(
    h_fov_deg=20.0,
    v_fov_deg=10.0,
    n_azimuth=9,
    n_elevation=5,
    range_noise_std=0.0,
    doppler_noise_std=0.0,
  )
  with RadarSensor(gpu, cfg, nworld=2) as sensor:
    # Moving sensor (+5 m/s along +X) toward static wall at +X -> closing Doppler -5.0 m/s.
    out = sensor.scan(seed=0, sensor_vel=(5.0, 0.0, 0.0))
    vr_center = float(out.doppler_vr.numpy()[0, 2, 4])
    np.testing.assert_allclose(vr_center, -5.0, atol=1e-4)

    # Target moving away at +3 m/s while sensor moves at +5 m/s in world 0, 0 m/s in world 1.
    out2 = sensor.scan(
      seed=0,
      sensor_vel=np.array([[5.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
      target_vel=np.array([[[3.0, 0.0, 0.0]], [[3.0, 0.0, 0.0]]], dtype=np.float32),
    )
    np.testing.assert_allclose(out2.doppler_vr.numpy()[0, 2, 4], -2.0, atol=1e-4)
    np.testing.assert_allclose(out2.doppler_vr.numpy()[1, 2, 4], 3.0, atol=1e-4)


def test_radar_detections_snr_threshold_filtering() -> None:
  # Matte dielectric wall at x=50 m: near world has high SNR, far world falls below threshold.
  gpu_matte_far = _flat_wall_scene(front_x=50.0, metalness=0.0, roughness=0.9)
  cfg = RadarConfig(
    h_fov_deg=10.0,
    v_fov_deg=6.0,
    n_azimuth=5,
    n_elevation=3,
    max_range=80.0,
    snr_threshold_db=10.0,
    range_noise_std=0.0,
    doppler_noise_std=0.0,
    max_detections=4,
  )
  with RadarSensor(gpu_matte_far, cfg, nworld=2) as sensor:
    # World 0 at x=45 m (5 m -> SNR > 10 dB); World 1 at x=0 m (50 m -> SNR < 10 dB).
    poses = np.array(
      [
        [[45.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
      ],
      dtype=np.float32,
    )
    sensor.pose.assign(poses)
    out = sensor.scan(seed=0, sensor_vel=(2.0, 0.0, 0.0))

    # Both worlds hit geometrically, but world 1 is below snr_threshold_db=10 dB.
    assert bool(out.hit_mask.numpy()[0, 1, 2])
    assert bool(out.hit_mask.numpy()[1, 1, 2])
    assert float(out.snr_db.numpy()[0, 1, 2]) > cfg.snr_threshold_db
    assert float(out.snr_db.numpy()[1, 1, 2]) < cfg.snr_threshold_db

    det_near = out.detections(world=0)
    det_far = out.detections(world=1)
    assert det_near.shape == (4, 6)  # capped by max_detections=4
    assert det_far.shape == (0, 6)  # filtered out below snr_threshold_db
    np.testing.assert_allclose(det_near[0, 3], 5.0, atol=0.1)
    np.testing.assert_allclose(det_near[0, 4], -2.0, atol=0.1)
