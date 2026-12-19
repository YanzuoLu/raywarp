"""Batched GPU LiDAR sensor built on raywarp's geometry-only ray-bundle pipeline.

`LidarSensor` wraps a geometry-only `Renderer` (`CameraModel.BUNDLE`, radial depth, optional
geometric normal / material / seg, zero shading) plus a single graph-capturable post-processing
kernel computing:
  - radial range gated to `[min_range, max_range]` with deterministic additive + relative noise
  - boolean hit mask with random and grazing-angle dropout
  - sensor-frame and optional world-frame 3D point clouds
  - geometric + material reflectance intensity in `[0, 1]`
  - optional per-world rolling-shutter distortion via `Cameras.ray_world_stride`

Sensor coordinate frame: `+x` forward, `+y` left, `+z` up (standard ROS / Ouster / Velodyne
convention; azimuth 0 points along `+x`, elevation tilts toward `+z`). All `scan()` calls perform
zero host synchronisation and zero allocations after construction.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.tables import batched
from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.pipeline.worlds.sharing import PerWorld
from raywarp.core.trace.rays import seeds
from raywarp.settings import AntiAliasing, DepthOutput, IdOutput, NormalOutput, Outputs, RenderSettings, Sensor

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

  from raywarp._base.dims import Floats

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_TWO_PI: Final = 2.0 * math.pi
_PATTERN_NDIM: Final = 3
_TIME_NDIM: Final = 2


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class LidarPattern[H: IntVar, W: IntVar]:
  """Per-beam LiDAR scan pattern in the sensor frame (`+x` forward, `+y` left, `+z` up).

  Attributes:
    directions: `(H, W, 3)` float32 unit directions per beam (zero vector marks an inactive beam).
    origins: `(H, W, 3)` float32 per-beam origin offsets [m] in the sensor frame.
    timestamps: `(H, W)` float32 normalized firing times in `[0, 1]` within one scan (used by
      rolling-shutter motion distortion).
    name: human-readable preset name.
  """

  directions: np.ndarray[[H, W, 3], np.dtype[np.float32]]
  origins: np.ndarray[[H, W, 3], np.dtype[np.float32]]
  timestamps: np.ndarray[[H, W], np.dtype[np.float32]]
  name: str = "custom"

  def __post_init__(self) -> None:
    """Validates array shapes and finiteness."""
    dirs = np.ascontiguousarray(self.directions, dtype=np.float32)
    orgs = np.ascontiguousarray(self.origins, dtype=np.float32)
    times = np.ascontiguousarray(self.timestamps, dtype=np.float32)
    if dirs.ndim != _PATTERN_NDIM or dirs.shape[2] != 3 or dirs.shape[0] < 1 or dirs.shape[1] < 1:
      raise ValueError(f"LidarPattern.directions must have shape (H>=1, W>=1, 3), got {dirs.shape}")
    if orgs.shape != dirs.shape:
      raise ValueError(f"LidarPattern.origins must match directions shape {dirs.shape}, got {orgs.shape}")
    if times.ndim != _TIME_NDIM or times.shape != dirs.shape[:2]:
      raise ValueError(f"LidarPattern.timestamps must have shape {dirs.shape[:2]}, got {times.shape}")
    if not (np.isfinite(dirs).all() and np.isfinite(orgs).all() and np.isfinite(times).all()):
      raise ValueError("LidarPattern arrays must contain only finite values")
    object.__setattr__(self, "directions", dirs)
    object.__setattr__(self, "origins", orgs)
    object.__setattr__(self, "timestamps", times)

  @property
  def height(self) -> int:
    """Number of vertical channels / scan rows."""
    return int(self.directions.shape[0])

  @property
  def width(self) -> int:
    """Number of horizontal samples / scan columns."""
    return int(self.directions.shape[1])

  @property
  def shape(self) -> tuple[int, int]:
    """`(height, width)` of the scan grid."""
    return (self.height, self.width)

  @property
  def n_rays(self) -> int:
    """Total rays per scan (`height * width`)."""
    return self.height * self.width

  def to_ray_image(self) -> np.ndarray[[H, W, 2, 3], np.dtype[np.float32]]:
    """Packs `(origins, directions)` into the `(H, W, 2, 3)` array accepted by `CameraSpec.rays`."""
    h, w = self.directions.shape[0], self.directions.shape[1]
    out = np.empty((h, w, 2, 3), dtype=np.float32)
    out[:, :, 0, :] = self.origins
    out[:, :, 1, :] = self.directions
    return out

  @staticmethod
  def grid[HGrid: IntVar, WGrid: IntVar](  # noqa: PLR0913  # grid pattern geometry parameters
    horizontal: Int[WGrid],
    vertical: Int[HGrid],
    *,
    h_fov_deg: float = 360.0,
    v_fov_deg: tuple[float, float] = (-15.0, 15.0),
    elevation_deg: Sequence[float] | None = None,
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
    name: str = "grid",
  ) -> LidarPattern[HGrid, WGrid]:
    """Uniform spherical `(vertical, horizontal)` beam grid (`+x` forward, `+y` left, `+z` up).

    Args:
      horizontal: azimuth samples per scan line.
      vertical: elevation channels (ignored if `elevation_deg` is given, checked to match).
      h_fov_deg: horizontal field of view [deg] (360° spans `[0°, 360°)` without duplicate).
      v_fov_deg: `(min_el_deg, max_el_deg)` elevation range [deg], ordered top-to-bottom.
      elevation_deg: explicit per-channel elevation angles [deg] (overrides `v_fov_deg`).
      origin: constant `(x, y, z)` beam origin offset [m] in sensor frame.
      name: preset identifier.
    """
    if horizontal < 1 or vertical < 1:
      raise ValueError(f"grid resolution must be >= 1, got ({horizontal}, {vertical})")
    if not (math.isfinite(h_fov_deg) and 0.0 < h_fov_deg <= 360.0):
      raise ValueError(f"LidarPattern.grid requires 0 < h_fov_deg <= 360, got {h_fov_deg}")
    if elevation_deg is not None:
      el = np.deg2rad(np.asarray(elevation_deg, dtype=np.float64))
      if el.ndim != 1 or len(el) != vertical:
        raise ValueError(f"elevation_deg must have length {vertical}, got {el.shape}")
      if not np.isfinite(el).all():
        raise ValueError("elevation_deg must contain only finite values")
    else:
      v_min, v_max = v_fov_deg
      if not (math.isfinite(v_min) and math.isfinite(v_max)):
        raise ValueError(f"v_fov_deg must be finite, got {v_fov_deg}")
      if v_min > v_max or v_min < -90.0 or v_max > 90.0:
        raise ValueError(f"v_fov_deg must satisfy -90 <= min_el <= max_el <= 90, got {v_fov_deg}")
      el = np.deg2rad(np.linspace(v_max, v_min, vertical, dtype=np.float64))
    full_circle = abs(h_fov_deg - 360.0) < 1e-5
    if full_circle:
      az = np.linspace(0.0, _TWO_PI, horizontal, endpoint=False, dtype=np.float64)
    else:
      half = 0.5 * math.radians(h_fov_deg)
      az = np.linspace(half, -half, horizontal, dtype=np.float64)
    el_grid, az_grid = np.meshgrid(el, az, indexing="ij")
    cos_el = np.cos(el_grid)
    dirs = np.stack([cos_el * np.cos(az_grid), cos_el * np.sin(az_grid), np.sin(el_grid)], axis=-1).astype(np.float32)
    orgs = np.broadcast_to(np.asarray(origin, dtype=np.float32), (vertical, horizontal, 3)).copy()
    col_t = np.linspace(0.0, 1.0, horizontal, endpoint=not full_circle, dtype=np.float32)
    times = np.broadcast_to(col_t[None, :], (vertical, horizontal)).copy()
    return LidarPattern(directions=dirs, origins=orgs, timestamps=times, name=name)

  @staticmethod
  def ouster_os0(channels: int = 64, horizontal: int = 1024) -> LidarPattern[int, int]:
    """Ouster OS0 ultra-wide-FoV spinning LiDAR (360° × 90°, `-45°` to `+45°`)."""
    return LidarPattern.grid(horizontal, channels, h_fov_deg=360.0, v_fov_deg=(-45.0, 45.0), name=f"ouster_os0_{channels}")

  @staticmethod
  def ouster_os1(channels: int = 64, horizontal: int = 1024) -> LidarPattern[int, int]:
    """Ouster OS1 mid-range spinning LiDAR (360° × 45°, `-22.5°` to `+22.5°`)."""
    return LidarPattern.grid(horizontal, channels, h_fov_deg=360.0, v_fov_deg=(-22.5, 22.5), name=f"ouster_os1_{channels}")

  @staticmethod
  def velodyne_vlp16(horizontal: int = 1800) -> LidarPattern[16, int]:
    """Velodyne VLP-16 Puck (16 channels at 2° spacing, `-15°` to `+15°`, 360°)."""
    return LidarPattern.grid(horizontal, 16, h_fov_deg=360.0, v_fov_deg=(-15.0, 15.0), name="velodyne_vlp16")

  @staticmethod
  def hesai_xt32(horizontal: int = 1024) -> LidarPattern[32, int]:
    """Hesai PandarXT-32 (32 channels at 1° spacing, `-16°` to `+15°`, 360°)."""
    return LidarPattern.grid(horizontal, 32, h_fov_deg=360.0, v_fov_deg=(-16.0, 15.0), name="hesai_xt32")

  @staticmethod
  def livox_mid360(n_lines: int = 40, samples_per_line: int = 100) -> LidarPattern[int, int]:
    """Livox Mid-360 non-repetitive dome scan pattern (360° azimuth, `-7°` to `+52°` elevation)."""
    if n_lines < 1 or samples_per_line < 1:
      raise ValueError(f"livox_mid360 dimensions must be >= 1, got ({n_lines}, {samples_per_line})")
    total = n_lines * samples_per_line
    t = np.linspace(0.0, 1.0, total, endpoint=False, dtype=np.float64)
    # Dual-prism non-repetitive rosette sweep across [-7 deg, +52 deg] and full 360 deg azimuth.
    el_min, el_max = math.radians(-7.0), math.radians(52.0)
    el_mid, el_amp = 0.5 * (el_min + el_max), 0.5 * (el_max - el_min)
    az = (t * _TWO_PI * 7.0 + 0.35 * np.sin(t * _TWO_PI * 29.0)) % _TWO_PI
    el = el_mid + el_amp * np.sin(t * _TWO_PI * 19.0 + 0.5 * np.cos(t * _TWO_PI * 5.0))
    cos_el = np.cos(el)
    dirs = (
      np.stack([cos_el * np.cos(az), cos_el * np.sin(az), np.sin(el)], axis=-1)
      .reshape(n_lines, samples_per_line, 3)
      .astype(np.float32)
    )
    orgs = np.zeros((n_lines, samples_per_line, 3), dtype=np.float32)
    times = t.reshape(n_lines, samples_per_line).astype(np.float32)
    return LidarPattern(directions=dirs, origins=orgs, timestamps=times, name="livox_mid360")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class LidarNoise:
  """Stochastic range noise and return-dropout model (`LidarConfig.noise`).

  Attributes:
    range_std: additive Gaussian range standard deviation [m].
    range_rel_std: distance-proportional range std (`sigma = sqrt(std^2 + (rel * r)^2)`).
    dropout_prob: base random dropout probability in `[0, 1)`.
    grazing_dropout_cos: cosine incidence threshold below which grazing returns smoothly drop out
      (0 disables grazing dropout).
    seed: deterministic RNG seed.
  """

  range_std: float = 0.0
  range_rel_std: float = 0.0
  dropout_prob: float = 0.0
  grazing_dropout_cos: float = 0.0
  seed: int = 0

  def __post_init__(self) -> None:
    """Validates noise parameters."""
    if not (math.isfinite(self.range_std) and math.isfinite(self.range_rel_std)) or (
      self.range_std < 0.0 or self.range_rel_std < 0.0
    ):
      raise ValueError("LidarNoise range_std and range_rel_std must be finite and >= 0")
    if not (math.isfinite(self.dropout_prob) and 0.0 <= self.dropout_prob < 1.0):
      raise ValueError(f"LidarNoise dropout_prob must be in [0, 1), got {self.dropout_prob}")
    if not (math.isfinite(self.grazing_dropout_cos) and 0.0 <= self.grazing_dropout_cos <= 1.0):
      raise ValueError(f"LidarNoise grazing_dropout_cos must be in [0, 1], got {self.grazing_dropout_cos}")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class LidarConfig:
  """Configuration of one `LidarSensor`.

  Attributes:
    pattern: beam directions, origins and normalized timestamps (`LidarPattern`).
    min_range: minimum valid return distance [m].
    max_range: maximum valid return distance [m] (also the camera ray `zfar`).
    noise: range noise and dropout parameters (`LidarNoise`).
    intensity: compute per-return geometric + material reflectance intensity in `[0, 1]`.
    world_points: also write world-frame 3D points (`LidarOutputs.world_points`).
    segmentation: also write hit segment ids (`LidarOutputs.seg`).
    rolling_shutter: allocate per-world ray bundles (`Cameras.ray_world_stride > 0`) and distort
      beams by per-world sensor motion over the scan interval.
    mount: optional scene camera mount name (None: free pose written in `LidarSensor.pose`).
    local: optional `(pos, rot)` offset from `mount`.
  """

  pattern: LidarPattern[int, int]
  min_range: float = 0.1
  max_range: float = 100.0
  noise: LidarNoise = LidarNoise()
  intensity: bool = True
  world_points: bool = False
  segmentation: bool = False
  rolling_shutter: bool = False
  mount: str | None = None
  local: tuple[Floats[[3]], Floats[[3, 3]]] | None = None

  def __post_init__(self) -> None:
    """Validates range bounds."""
    if not (math.isfinite(self.min_range) and math.isfinite(self.max_range)) or (
      self.min_range < 0.0 or self.max_range <= self.min_range
    ):
      raise ValueError(f"LidarConfig requires finite 0 <= min_range < max_range, got ({self.min_range}, {self.max_range})")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class LidarOutputs[NWorld: IntVar, H: IntVar, W: IntVar]:
  """Device output buffers written in place by `LidarSensor.scan()`.

  All buffers have shape `(nworld, H, W)` where `(H, W) = config.pattern.shape`.
  """

  ranges: wp.array[float, [NWorld, H, W]]
  hit_mask: wp.array[bool, [NWorld, H, W]]
  points: wp.array[wp.vec3, [NWorld, H, W]]
  world_points: wp.array[wp.vec3, [NWorld, H, W]] | None = None
  intensity: wp.array[float, [NWorld, H, W]] | None = None
  seg: wp.array[int, [NWorld, H, W]] | None = None


@wp.func
def _rotvec_to_quat(rotvec: wp.vec3) -> wp.quat:
  """Exponential map `so(3) -> SO(3)` as a unit quaternion."""
  angle = wp.length(rotvec)
  if angle < 1.0e-7:
    half = 0.5 * rotvec
    return wp.normalize(wp.quat(half[0], half[1], half[2], 1.0))
  axis = rotvec / angle
  half_a = 0.5 * angle
  s = wp.sin(half_a)
  return wp.quat(axis[0] * s, axis[1] * s, axis[2] * s, wp.cos(half_a))


@wp.kernel
def _distort_rays_pose(  # noqa: PLR0913  # rolling-shutter pose interpolation inputs
  # In:
  base_origins: wp.array2d[wp.vec3],
  base_dirs: wp.array2d[wp.vec3],
  timestamps: wp.array2d[wp.float32],
  start_pos: wp.array2d[wp.vec3],
  start_rot: wp.array2d[wp.mat33],
  end_pose: wp.array1d[wp.transformf],
  worlds: wp.array1d[int],
  world_stride: wp.int32,
  # Out:
  out_origins: wp.array1d[wp.vec3],
  out_dirs: wp.array1d[wp.vec3],
) -> None:
  """Rolling-shutter distortion interpolating each world's start -> end sensor pose in the
  start-pose frame (so `CameraRig` applies `start_pose` to every beam consistently)."""
  unit, y, x = wp.tid()
  w = unit if worlds.shape[0] == 0 else worlds[unit]
  if w < 0 or w >= start_pos.shape[0]:
    return
  width = base_dirs.shape[1]
  idx = w * world_stride + y * width + x
  d = base_dirs[y, x]
  if wp.length_sq(d) == 0.0:
    out_origins[idx] = wp.vec3(0.0)
    out_dirs[idx] = wp.vec3(0.0)
    return
  tau = timestamps[y, x]
  p0 = start_pos[w, 0]
  r0 = start_rot[w, 0]
  q0 = wp.normalize(wp.quat_from_matrix(r0))
  t1 = end_pose[w]
  p1 = wp.transform_get_translation(t1)
  q1 = wp.normalize(wp.transform_get_rotation(t1))
  # Relative transform T0^-1 * T1 in start-pose coordinates.
  dp_local = wp.transpose(r0) @ (p1 - p0)
  dq = wp.quat_inverse(q0) * q1
  if dq[3] < 0.0:
    dq = wp.quat(-dq[0], -dq[1], -dq[2], -dq[3])
  q_rel = wp.quat_slerp(wp.quat_identity(), dq, tau)
  p_rel = dp_local * tau
  out_origins[idx] = p_rel + wp.quat_rotate(q_rel, base_origins[y, x])
  out_dirs[idx] = wp.quat_rotate(q_rel, d)


@wp.kernel
def _distort_rays_twist(  # noqa: PLR0913  # rolling-shutter twist integration inputs
  # In:
  base_origins: wp.array2d[wp.vec3],
  base_dirs: wp.array2d[wp.vec3],
  timestamps: wp.array2d[wp.float32],
  lin_vel: wp.array1d[wp.vec3],
  ang_vel: wp.array1d[wp.vec3],
  scan_dt: wp.float32,
  worlds: wp.array1d[int],
  world_stride: wp.int32,
  # Out:
  out_origins: wp.array1d[wp.vec3],
  out_dirs: wp.array1d[wp.vec3],
) -> None:
  """Rolling-shutter distortion from per-world sensor-frame linear and angular velocities."""
  unit, y, x = wp.tid()
  w = unit if worlds.shape[0] == 0 else worlds[unit]
  if w < 0 or w >= lin_vel.shape[0]:
    return
  width = base_dirs.shape[1]
  idx = w * world_stride + y * width + x
  d = base_dirs[y, x]
  if wp.length_sq(d) == 0.0:
    out_origins[idx] = wp.vec3(0.0)
    out_dirs[idx] = wp.vec3(0.0)
    return
  dt = timestamps[y, x] * scan_dt
  p_rel = lin_vel[w] * dt
  q_rel = _rotvec_to_quat(ang_vel[w] * dt)
  out_origins[idx] = p_rel + wp.quat_rotate(q_rel, base_origins[y, x])
  out_dirs[idx] = wp.quat_rotate(q_rel, d)


@wp.func
def _return_intensity(
  w: wp.int32,
  r: wp.float32,
  cos_inc: wp.float32,
  mat_id: wp.int32,
  has_mat: wp.int32,
  mat_color: wp.array2d[wp.vec4],
  mat_rough: wp.array2d[wp.float32],
) -> wp.float32:
  """Lambertian geometric + material reflectance intensity in `[0, 1]`."""
  refl = wp.float32(0.5)
  if has_mat != 0 and mat_id >= 0 and mat_id < mat_color.shape[1]:
    c = batched(mat_color, w, mat_id)
    lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    rough = batched(mat_rough, w, mat_id) if mat_rough.shape[1] > mat_id else wp.float32(0.5)
    refl = wp.clamp(lum * (0.65 + 0.35 * (1.0 - rough)), 0.05, 1.0)
  atten = wp.float32(1.0) / (1.0 + 0.002 * r * r)
  return wp.clamp(refl * cos_inc * atten, 0.0, 1.0)


@wp.func
def _sample_range_and_dropout(  # noqa: PLR0913  # stochastic range noise and dropout parameters
  r: wp.float32,
  cos_inc: wp.float32,
  min_range: wp.float32,
  max_range: wp.float32,
  range_std: wp.float32,
  range_rel_std: wp.float32,
  dropout_prob: wp.float32,
  grazing_cos: wp.float32,
  state: wp.uint32,
) -> tuple[wp.float32, bool]:
  """Applies random/grazing dropout and Gaussian range noise to a valid hit range."""
  if dropout_prob > 0.0 or grazing_cos > 0.0:
    p_drop = dropout_prob
    if grazing_cos > 0.0 and cos_inc < grazing_cos:
      grazing_p = 1.0 - cos_inc / wp.max(grazing_cos, 1.0e-6)
      p_drop = 1.0 - (1.0 - p_drop) * (1.0 - grazing_p)
    if p_drop > 0.0 and wp.randf(state) < p_drop:
      return r, False
  if range_std > 0.0 or range_rel_std > 0.0:
    sigma = wp.sqrt(range_std * range_std + (range_rel_std * r) * (range_rel_std * r))
    r = r + sigma * wp.randn(state)
    if r < min_range or r > max_range:
      return r, False
  return r, True


@wp.kernel
def _lidar_post(  # noqa: PLR0913  # single fused post-processing kernel over all LiDAR outputs
  # In:
  depth: wp.array4d[wp.float32],
  normal: wp.array4d[wp.vec3],
  has_normal: wp.int32,
  mat_id: wp.array4d[wp.int32],
  has_mat: wp.int32,
  mat_color: wp.array2d[wp.vec4],
  mat_rough: wp.array2d[wp.float32],
  seg_in: wp.array4d[wp.int32],
  has_seg: wp.int32,
  ray_origins: wp.array1d[wp.vec3],
  ray_dirs: wp.array1d[wp.vec3],
  ray_world_stride: wp.int32,
  cam_pos: wp.array2d[wp.vec3],
  cam_rot: wp.array2d[wp.mat33],
  min_range: wp.float32,
  max_range: wp.float32,
  range_std: wp.float32,
  range_rel_std: wp.float32,
  dropout_prob: wp.float32,
  grazing_cos: wp.float32,
  seed: wp.int32,
  use_seed_override: wp.int32,
  frame_dev: wp.array1d[wp.int32],
  want_world: wp.int32,
  want_intensity: wp.int32,
  skip: wp.array1d[bool],
  # Out:
  ranges_out: wp.array3d[wp.float32],
  hit_mask_out: wp.array3d[wp.bool],
  points_out: wp.array3d[wp.vec3],
  world_points_out: wp.array3d[wp.vec3],
  intensity_out: wp.array3d[wp.float32],
  seg_out: wp.array3d[wp.int32],
) -> None:
  """Converts raw radial depth / geometric normal / material id into LiDAR outputs."""
  w, y, x = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  width = depth.shape[3]
  ray_idx = w * ray_world_stride + y * width + x
  org_s = ray_origins[ray_idx]
  dir_s = ray_dirs[ray_idx]
  dir_len = wp.length(dir_s)
  if dir_len > 0.0:
    dir_s = dir_s / dir_len

  r = depth[w, 0, y, x]
  hit = wp.isfinite(r) and r >= min_range and r <= max_range and dir_len > 0.0
  cos_inc = wp.float32(1.0)
  if hit and has_normal != 0:
    n_w = normal[w, 0, y, x]
    d_w = cam_rot[w, 0] @ dir_s
    cos_inc = wp.abs(wp.dot(n_w, d_w))

  # Deterministic RNG state per (seed, world, pixel) without int32 index overflow.
  eff_seed = seed if use_seed_override != 0 else (seed + frame_dev[0])
  state = wp.rand_init(seeds.pixel_seed(eff_seed, w, y * width + x), 0)
  if hit:
    r, hit = _sample_range_and_dropout(
      r, cos_inc, min_range, max_range, range_std, range_rel_std, dropout_prob, grazing_cos, state
    )

  if not hit:
    ranges_out[w, y, x] = wp.float32(0.0)
    hit_mask_out[w, y, x] = False
    points_out[w, y, x] = wp.vec3(0.0)
    if want_world != 0:
      world_points_out[w, y, x] = wp.vec3(0.0)
    if want_intensity != 0:
      intensity_out[w, y, x] = wp.float32(0.0)
    if has_seg != 0:
      seg_out[w, y, x] = -1
    return

  pt_s = org_s + dir_s * r
  ranges_out[w, y, x] = r
  hit_mask_out[w, y, x] = True
  points_out[w, y, x] = pt_s
  if want_world != 0:
    world_points_out[w, y, x] = cam_pos[w, 0] + cam_rot[w, 0] @ pt_s
  if want_intensity != 0:
    m = mat_id[w, 0, y, x] if has_mat != 0 else -1
    intensity_out[w, y, x] = _return_intensity(w, r, cos_inc, m, has_mat, mat_color, mat_rough)
  if has_seg != 0:
    seg_out[w, y, x] = seg_in[w, 0, y, x]


@wp.kernel
def _bump_lidar_frame(frame: wp.array1d[wp.int32]) -> None:
  """Advances the device RNG frame counter (CUDA-graph safe)."""
  frame[0] = frame[0] + wp.int32(1)


@final
class LidarSensor[S]:
  """Batched GPU LiDAR sensor over a `GpuScene[S]`.

  Wraps a geometry-only `Renderer[S]` (`CameraModel.BUNDLE`, radial depth, no shading) and one
  graph-capturable post-processing kernel. Supports both OptiX and Software backends.
  """

  def __init__(
    self,
    scene: GpuScene[S],
    config: LidarConfig,
    *,
    nworld: int = 1,
    per_world: PerWorld | None = None,
    settings: RenderSettings | None = None,
  ) -> None:
    """Builds the geometry-only LiDAR renderer and allocates reusable device output buffers."""
    if nworld < 1:
      raise ValueError(f"LidarSensor nworld must be >= 1, got {nworld}")
    self.scene: GpuScene[S] = scene
    self.config: LidarConfig = config
    self.nworld: int = nworld
    self.device: wp.Device = wp.get_device(scene.device)
    pat = config.pattern

    need_normal = config.intensity or config.noise.grazing_dropout_cos > 0.0
    outputs = Outputs(
      depth=DepthOutput(convention="radial", miss="inf"),
      normal=NormalOutput(frame="geometric") if need_normal else None,
      material=IdOutput() if config.intensity else None,
      seg=IdOutput() if config.segmentation else None,
    )
    base = RenderSettings() if settings is None else settings
    lidar_settings = base.replace(
      {"outputs": outputs, "sensor": Sensor(), "aa": AntiAliasing(), "post.dof_aperture": 0.0}
    )
    cam_spec = CameraSpec(
      rays=pat.to_ray_image(),
      znear=0.0,
      zfar=config.max_range,
      mount=config.mount,
      local=config.local,
      resolution=(pat.width, pat.height),
    )
    self.renderer: Renderer[S] = Renderer(
      scene,
      nworld=nworld,
      cameras=[cam_spec],
      resolution=(pat.width, pat.height),
      settings=lidar_settings,
      per_world=per_world,
    )

    # Base sensor-frame beam tables (used by rolling-shutter kernels).
    self._base_origins: wp.array[wp.vec3, [int, int]] = wp.array(pat.origins, dtype=wp.vec3, device=self.device)
    self._base_dirs: wp.array[wp.vec3, [int, int]] = wp.array(pat.directions, dtype=wp.vec3, device=self.device)
    self._timestamps: wp.array[wp.float32, [int, int]] = wp.array(pat.timestamps, dtype=wp.float32, device=self.device)

    self._batched_origins: wp.array[wp.vec3, [int]] | None = None
    self._batched_dirs: wp.array[wp.vec3, [int]] | None = None
    self._ray_world_stride: int = 0
    self.end_pose: wp.array[wp.transformf, [int]] = wp.zeros(nworld, dtype=wp.transformf, device=self.device)
    self.end_pose.fill_(wp.transform_identity())
    self.linear_vel: wp.array[wp.vec3, [int]] = wp.zeros(nworld, dtype=wp.vec3, device=self.device)
    self.angular_vel: wp.array[wp.vec3, [int]] = wp.zeros(nworld, dtype=wp.vec3, device=self.device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=self.device)

    if config.rolling_shutter:
      b_org, b_dir, stride = self.renderer.enable_batched_camera_rays()
      self._batched_origins = b_org
      self._batched_dirs = b_dir
      self._ray_world_stride = stride
      # Populate initial static rays across all worlds so undistorted scans work immediately.
      wp.launch(
        _distort_rays_twist,
        dim=(nworld, pat.height, pat.width),
        inputs=[
          self._base_origins,
          self._base_dirs,
          self._timestamps,
          self.linear_vel,
          self.angular_vel,
          0.0,
          self._no_worlds,
          stride,
        ],
        outputs=[b_org, b_dir],
        device=self.device,
      )

    # Pre-allocated LiDAR outputs (written in place on every scan).
    shape = (nworld, pat.height, pat.width)
    self._dummy_vec3: wp.array[wp.vec3, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.vec3, device=self.device)
    self._dummy_vec3_4d: wp.array[wp.vec3, [int, int, int, int]] = wp.zeros((1, 1, 1, 1), dtype=wp.vec3, device=self.device)
    self._dummy_f32: wp.array[wp.float32, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.float32, device=self.device)
    self._dummy_i32: wp.array[wp.int32, [int, int, int]] = wp.zeros((1, 1, 1), dtype=wp.int32, device=self.device)
    self._dummy_i32_4d: wp.array[wp.int32, [int, int, int, int]] = wp.zeros((1, 1, 1, 1), dtype=wp.int32, device=self.device)
    self._dummy_mat_color: wp.array[wp.vec4, [int, int]] = wp.zeros((1, 0), dtype=wp.vec4, device=self.device)
    self._dummy_mat_rough: wp.array[wp.float32, [int, int]] = wp.zeros((1, 0), dtype=wp.float32, device=self.device)

    self.outputs: LidarOutputs[int, int, int] = LidarOutputs(
      ranges=wp.zeros(shape, dtype=float, device=self.device),
      hit_mask=wp.zeros(shape, dtype=bool, device=self.device),
      points=wp.zeros(shape, dtype=wp.vec3, device=self.device),
      world_points=wp.zeros(shape, dtype=wp.vec3, device=self.device) if config.world_points else None,
      intensity=wp.zeros(shape, dtype=float, device=self.device) if config.intensity else None,
      seg=wp.zeros(shape, dtype=int, device=self.device) if config.segmentation else None,
    )
    self._frame_count: int = 0
    self._frame_dev: wp.array[wp.int32, [1]] = wp.zeros(1, dtype=wp.int32, device=self.device)

  @property
  def pose(self) -> wp.array[wp.transformf, [int, 1]]:
    """`(nworld, 1)` sensor start-of-scan transforms in world space, writable in place."""
    return self.renderer.camera_pose.reshape((-1, 1))

  def _material_tables(self, sim: S | None = None) -> tuple[wp.array[wp.vec4, [int, int]], wp.array[wp.float32, [int, int]]]:
    """Optional `(material.base_color, material.specular_roughness)` tables for intensity
    (respects `PerWorld(material=...)` overrides, derived fields, and simulator bindings)."""
    frame = self.renderer._frame(sim)  # noqa: SLF001
    color = frame.material_base_color
    rough = frame.material_specular_roughness
    c_arr = color if isinstance(color, wp.array) and color.dtype == wp.vec4 and color.ndim == 2 else self._dummy_mat_color
    r_arr = rough if isinstance(rough, wp.array) and rough.dtype == wp.float32 and rough.ndim == 2 else self._dummy_mat_rough
    return c_arr, r_arr

  def scan(
    self,
    sim: S | None = None,
    *,
    frame_seed: int | None = None,
    scan_dt: float = 0.0,
    use_end_pose: bool = False,
    active: wp.array[int, [int]] | None = None,
  ) -> LidarOutputs[int, int, int]:
    """Runs one batched GPU LiDAR scan (zero host sync, zero allocation, CUDA-graph capturable).

    Args:
      sim: simulator state passed through to `Renderer.render(sim)`.
      frame_seed: explicit deterministic RNG seed (defaults to `config.noise.seed + frame_count`).
      scan_dt: scan duration [s] when using `linear_vel` / `angular_vel` rolling shutter.
      use_end_pose: when `rolling_shutter=True`, interpolate `pose -> end_pose` instead of
        integrating `(linear_vel, angular_vel, scan_dt)`.
      active: optional subset of worlds to update (`Renderer.render(active=...)`).
    """
    pat = self.config.pattern
    if self.config.rolling_shutter and self._batched_origins is not None and self._batched_dirs is not None:
      self.renderer._check_open("render")  # noqa: SLF001
      self.renderer._check_sim(sim)  # noqa: SLF001
      self.renderer._use_active(active)  # noqa: SLF001
      w_arr = self._no_worlds if active is None else active
      nunit = self.nworld if active is None else active.shape[0]
      if use_end_pose:
        if self.config.mount is not None and getattr(self.scene.binding, "_ncam_usd", 0) > 0:
          self.scene.binding.write_tables(sim)
        slots = self.renderer._scene_slots(sim)  # noqa: SLF001
        self.renderer._rig.resolve_poses(slots.get("camera.pos"), slots.get("camera.rot"))  # noqa: SLF001
        wp.launch(
          _distort_rays_pose,
          dim=(nunit, pat.height, pat.width),
          inputs=[
            self._base_origins,
            self._base_dirs,
            self._timestamps,
            self.renderer._rig.pos,  # noqa: SLF001
            self.renderer._rig.rot,  # noqa: SLF001
            self.end_pose,
            w_arr,
            self._ray_world_stride,
          ],
          outputs=[self._batched_origins, self._batched_dirs],
          device=self.device,
        )
      else:
        wp.launch(
          _distort_rays_twist,
          dim=(nunit, pat.height, pat.width),
          inputs=[
            self._base_origins,
            self._base_dirs,
            self._timestamps,
            self.linear_vel,
            self.angular_vel,
            float(scan_dt),
            w_arr,
            self._ray_world_stride,
          ],
          outputs=[self._batched_origins, self._batched_dirs],
          device=self.device,
        )

    self.renderer.render(sim, active=active)
    ren_out = self.renderer.outputs
    depth = ren_out.depth
    if depth is None:
      raise RuntimeError("LidarSensor underlying renderer is missing its depth buffer")
    rays = self.renderer.camera_rays
    if rays is None:
      raise RuntimeError("LidarSensor underlying renderer is missing its ray bundle buffers")

    normal = ren_out.normal
    mat_id = ren_out.material
    seg_in = ren_out.seg
    mat_color, mat_rough = self._material_tables(sim)
    seed = self.config.noise.seed if frame_seed is None else frame_seed
    use_override = 0 if frame_seed is None else 1
    self._frame_count += 1

    wp.launch(
      _lidar_post,
      dim=(self.nworld, pat.height, pat.width),
      inputs=[
        depth,
        normal if normal is not None else self._dummy_vec3_4d,
        int(normal is not None),
        mat_id if mat_id is not None else self._dummy_i32_4d,
        int(mat_id is not None),
        mat_color,
        mat_rough,
        seg_in if seg_in is not None else self._dummy_i32_4d,
        int(seg_in is not None and self.outputs.seg is not None),
        rays[0],
        rays[1],
        self._ray_world_stride,
        self.renderer._rig.pos,  # noqa: SLF001  # resolved world-space sensor poses of the frame
        self.renderer._rig.rot,  # noqa: SLF001
        float(self.config.min_range),
        float(self.config.max_range),
        float(self.config.noise.range_std),
        float(self.config.noise.range_rel_std),
        float(self.config.noise.dropout_prob),
        float(self.config.noise.grazing_dropout_cos),
        seed,
        use_override,
        self._frame_dev,
        int(self.outputs.world_points is not None),
        int(self.outputs.intensity is not None),
        self.renderer._tables.world_skip,  # noqa: SLF001
      ],
      outputs=[
        self.outputs.ranges,
        self.outputs.hit_mask,
        self.outputs.points,
        self.outputs.world_points if self.outputs.world_points is not None else self._dummy_vec3,
        self.outputs.intensity if self.outputs.intensity is not None else self._dummy_f32,
        self.outputs.seg if self.outputs.seg is not None else self._dummy_i32,
      ],
      device=self.device,
    )
    if frame_seed is None:
      wp.launch(_bump_lidar_frame, dim=1, inputs=[self._frame_dev], device=self.device)
    return self.outputs

  def close(self) -> None:
    """Releases the underlying `Renderer`."""
    self.renderer.close()

  def __enter__(self) -> LidarSensor[S]:
    """Context manager entry."""
    return self

  def __exit__(self, *_: object) -> None:
    """Closes the underlying `Renderer` on context exit."""
    self.close()
