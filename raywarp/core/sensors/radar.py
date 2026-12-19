"""Batched GPU 77 GHz FMCW radar sensor built on raywarp's geometry-only ray-bundle pipeline.

`RadarSensor` casts a spherical `(n_elevation, n_azimuth)` ray bundle around `+X` (ROS FLU
forward) through a geometry-only `Renderer` (`CameraModel.BUNDLE`, radial depth, geometric normal,
material id, optional segment id — zero shading) and runs one CUDA-graph-capturable Warp kernel:
  - material- and incidence-dependent radar cross section (`rcs_dbsm`) from `base_metalness` and
    `specular_roughness` with retro-reflective lobe `|dot(d_world, n)|^p`
  - radar range equation `1 / r^4` signal-to-noise ratio (`snr_db`)
  - exact radial Doppler velocity `v_r = dot(v_target - v_sensor_point, ray_dir_world)`
  - deterministic Gaussian range / Doppler noise and compact CFAR-style `.detections(world)` export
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
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.pipeline.worlds.sharing import PerWorld
from raywarp.core.trace.rays import seeds
from raywarp.settings import AntiAliasing, DepthOutput, IdOutput, NormalOutput, Outputs, RenderSettings, Sensor

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp._base.dims import Floats

  type _VelInput = wp.array[wp.vec3, [int]] | Floats[[3]] | Floats[[int, 3]] | Sequence[float] | Sequence[Sequence[float]]
  type _TargetVelInput = wp.array[wp.vec3, [int, int]] | Floats[[int, int, 3]] | Floats[[int, 3]]

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_REF_FREQ_GHZ: Final = 77.0
_SNR_REF_DB_77GHZ: Final = 80.0
_MISS_DB: Final = -100.0


@final
@dataclasses.dataclass(frozen=True)
class RadarConfig:
  """Configuration of one `RadarSensor` (77 GHz FMCW by default).

  Attributes:
    h_fov_deg: horizontal azimuth field of view [deg] centered on `+X`.
    v_fov_deg: vertical elevation field of view [deg] centered on `+X`.
    n_azimuth: horizontal beam columns (`W`).
    n_elevation: vertical beam rows (`H`).
    min_range: minimum valid return range [m].
    max_range: maximum valid return range [m].
    frequency_ghz: carrier frequency [GHz] (default `77.0`).
    snr_threshold_db: SNR threshold [dB] used by `RadarOutputs.detections()`.
    range_noise_std: additive Gaussian range noise std [m].
    doppler_noise_std: additive Gaussian radial velocity noise std [m/s].
    max_detections: maximum detections returned by `RadarOutputs.detections()`.
    mount: optional scene camera mount name (None: free pose written in `RadarSensor.pose`).
    local: optional `(pos, rot)` offset from `mount`.
  """

  h_fov_deg: float = 120.0
  v_fov_deg: float = 30.0
  n_azimuth: int = 64
  n_elevation: int = 16
  min_range: float = 0.2
  max_range: float = 80.0
  frequency_ghz: float = 77.0
  snr_threshold_db: float = 10.0
  range_noise_std: float = 0.05
  doppler_noise_std: float = 0.05
  max_detections: int = 256
  mount: str | None = None
  local: tuple[Floats[[3]], Floats[[3, 3]]] | None = None

  def __post_init__(self) -> None:
    """Validates radar configuration bounds."""
    if not (math.isfinite(self.h_fov_deg) and 0.0 < self.h_fov_deg <= 360.0) or not (
      math.isfinite(self.v_fov_deg) and 0.0 < self.v_fov_deg <= 180.0
    ):
      raise ValueError(f"RadarConfig FoV out of bounds: h={self.h_fov_deg}, v={self.v_fov_deg}")
    if self.n_azimuth < 1 or self.n_elevation < 1:
      raise ValueError(f"RadarConfig grid must be >= 1, got ({self.n_elevation}, {self.n_azimuth})")
    if not (math.isfinite(self.min_range) and math.isfinite(self.max_range)) or (
      self.min_range < 0.0 or self.max_range <= self.min_range
    ):
      raise ValueError(f"RadarConfig requires finite 0 <= min_range < max_range, got ({self.min_range}, {self.max_range})")
    if not (math.isfinite(self.frequency_ghz) and self.frequency_ghz > 0.0):
      raise ValueError(f"RadarConfig.frequency_ghz must be finite and > 0, got {self.frequency_ghz}")
    if not math.isfinite(self.snr_threshold_db):
      raise ValueError(f"RadarConfig.snr_threshold_db must be finite, got {self.snr_threshold_db}")
    if not (math.isfinite(self.range_noise_std) and math.isfinite(self.doppler_noise_std)) or (
      self.range_noise_std < 0.0 or self.doppler_noise_std < 0.0
    ):
      raise ValueError("RadarConfig noise stds must be finite and >= 0")
    if self.max_detections < 1:
      raise ValueError(f"RadarConfig.max_detections must be >= 1, got {self.max_detections}")

  @staticmethod
  def automotive_77ghz() -> RadarConfig:
    """Long-range 77 GHz automotive FMCW radar preset (120° × 20°, 150 m)."""
    return RadarConfig(
      h_fov_deg=120.0,
      v_fov_deg=20.0,
      n_azimuth=64,
      n_elevation=16,
      min_range=0.5,
      max_range=150.0,
      frequency_ghz=77.0,
      snr_threshold_db=10.0,
      range_noise_std=0.05,
      doppler_noise_std=0.05,
      max_detections=256,
    )

  @staticmethod
  def robotics_short_range() -> RadarConfig:
    """Short-range wide-FoV 77 GHz robotics / AMR radar preset (140° × 45°, 25 m)."""
    return RadarConfig(
      h_fov_deg=140.0,
      v_fov_deg=45.0,
      n_azimuth=64,
      n_elevation=16,
      min_range=0.1,
      max_range=25.0,
      frequency_ghz=77.0,
      snr_threshold_db=8.0,
      range_noise_std=0.02,
      doppler_noise_std=0.03,
      max_detections=256,
    )


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class RadarOutputs[NWorld: IntVar, H: IntVar, W: IntVar]:
  """Dense `(nworld, H, W)` radar return buffers written in place by `RadarSensor.scan()`."""

  ranges: wp.array[float, [NWorld, H, W]]
  doppler_vr: wp.array[float, [NWorld, H, W]]
  rcs_dbsm: wp.array[float, [NWorld, H, W]]
  snr_db: wp.array[float, [NWorld, H, W]]
  hit_mask: wp.array[bool, [NWorld, H, W]]
  points: wp.array[wp.vec3, [NWorld, H, W]]
  snr_threshold_db: float = 10.0
  max_detections: int = 256

  def detections(
    self,
    world: int = 0,
    *,
    snr_threshold_db: float | None = None,
    max_detections: int | None = None,
  ) -> np.ndarray[[int, 6], np.dtype[np.float32]]:
    """Compact `(K, 6)` `[x, y, z, range_m, doppler_vr, rcs_dbsm]` returns above SNR threshold."""
    nworld = self.hit_mask.shape[0]
    if isinstance(world, bool) or not 0 <= world < nworld:
      raise IndexError(f"world index {world} out of range [0, {nworld})")
    thresh = self.snr_threshold_db if snr_threshold_db is None else snr_threshold_db
    limit = self.max_detections if max_detections is None else max_detections
    mask = host_copy(self.hit_mask[world])
    snr = host_copy(self.snr_db[world])
    valid = mask & (snr >= thresh)
    if not np.any(valid):
      return np.empty((0, 6), dtype=np.float32)
    pts = host_copy(self.points[world])[valid]
    rng = host_copy(self.ranges[world])[valid]
    vr = host_copy(self.doppler_vr[world])[valid]
    rcs = host_copy(self.rcs_dbsm[world])[valid]
    det = np.column_stack((pts[:, 0], pts[:, 1], pts[:, 2], rng, vr, rcs)).astype(np.float32, copy=False)
    if det.shape[0] > limit:
      top = np.argsort(snr[valid])[::-1][:limit]
      det = det[top]
    return det


def _radar_grid_rays(
  n_elevation: int, n_azimuth: int, h_fov_deg: float, v_fov_deg: float
) -> np.ndarray[[int, int, 2, 3], np.dtype[np.float32]]:
  """Builds a `(H, W, 2, 3)` spherical ray bundle around `+X` (ROS FLU)."""
  el = (
    np.array([0.0], dtype=np.float64)
    if n_elevation == 1
    else np.deg2rad(np.linspace(0.5 * v_fov_deg, -0.5 * v_fov_deg, n_elevation, dtype=np.float64))
  )
  az = (
    np.array([0.0], dtype=np.float64)
    if n_azimuth == 1
    else np.deg2rad(np.linspace(0.5 * h_fov_deg, -0.5 * h_fov_deg, n_azimuth, dtype=np.float64))
  )
  el_g, az_g = np.meshgrid(el, az, indexing="ij")
  cos_el = np.cos(el_g)
  rays = np.zeros((n_elevation, n_azimuth, 2, 3), dtype=np.float32)
  rays[:, :, 1, 0] = (cos_el * np.cos(az_g)).astype(np.float32)
  rays[:, :, 1, 1] = (cos_el * np.sin(az_g)).astype(np.float32)
  rays[:, :, 1, 2] = np.sin(el_g).astype(np.float32)
  return rays


@wp.func
def _radar_rcs_dbsm(
  w: wp.int32,
  cos_inc: wp.float32,
  mat_id: wp.int32,
  has_mat: wp.int32,
  mat_metal: wp.array2d[wp.float32],
  mat_rough: wp.array2d[wp.float32],
) -> wp.float32:
  """Material- and incidence-dependent retro-reflective RCS in dBsm."""
  metal = wp.float32(0.0)
  rough = wp.float32(0.5)
  if has_mat != 0 and mat_id >= 0:
    if mat_metal.shape[1] > mat_id:
      metal = wp.clamp(batched(mat_metal, w, mat_id), 0.0, 1.0)
    if mat_rough.shape[1] > mat_id:
      rough = wp.clamp(batched(mat_rough, w, mat_id), 0.0, 1.0)
  smooth = 1.0 - rough
  refl = 0.05 + 0.95 * metal
  peak_gain = 1.0 + 4.0 * smooth * (0.3 + 0.7 * metal)
  lobe_exp = 1.5 + 10.5 * smooth * smooth
  sigma = 2.0 * refl * peak_gain * wp.pow(wp.max(cos_inc, 1.0e-4), lobe_exp)
  return 10.0 * wp.log10(wp.max(sigma, 1.0e-6))


@wp.kernel
def _bump_radar_frame(frame: wp.array1d[wp.int32]) -> None:
  """Advances the device RNG frame counter (CUDA-graph safe)."""
  frame[0] = frame[0] + wp.int32(1)


@wp.kernel
def _radar_post(  # noqa: PLR0913  # single fused GPU radar return & Doppler kernel
  # In:
  depth: wp.array4d[wp.float32],
  normal: wp.array4d[wp.vec3],
  mat_id: wp.array4d[wp.int32],
  has_mat: wp.int32,
  mat_metal: wp.array2d[wp.float32],
  mat_rough: wp.array2d[wp.float32],
  seg_in: wp.array4d[wp.int32],
  has_seg: wp.int32,
  seg_to_inst: wp.array1d[wp.int32],
  ray_origins: wp.array1d[wp.vec3],
  ray_dirs: wp.array1d[wp.vec3],
  cam_rot: wp.array2d[wp.mat33],
  lever_arm: wp.vec3,
  sensor_lin_vel: wp.array1d[wp.vec3],
  sensor_ang_vel: wp.array1d[wp.vec3],
  target_vel: wp.array2d[wp.vec3],
  min_range: wp.float32,
  max_range: wp.float32,
  snr_ref_db: wp.float32,
  range_noise_std: wp.float32,
  doppler_noise_std: wp.float32,
  seed: wp.int32,
  use_seed_override: wp.int32,
  frame_dev: wp.array1d[wp.int32],
  skip: wp.array1d[bool],
  # Out:
  ranges_out: wp.array3d[wp.float32],
  doppler_out: wp.array3d[wp.float32],
  rcs_out: wp.array3d[wp.float32],
  snr_out: wp.array3d[wp.float32],
  hit_mask_out: wp.array3d[wp.bool],
  points_out: wp.array3d[wp.vec3],
) -> None:
  """Computes per-beam range, radial Doppler velocity, RCS [dBsm], SNR [dB], and sensor XYZ."""
  w, y, x = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  width = depth.shape[3]
  ray_idx = y * width + x
  org_s = ray_origins[ray_idx]
  dir_s = ray_dirs[ray_idx]
  r = depth[w, 0, y, x]
  hit = wp.isfinite(r) and r >= min_range and r <= max_range

  eff_seed = seed if use_seed_override != 0 else frame_dev[0]
  state = wp.rand_init(seeds.pixel_seed(eff_seed, w, ray_idx), 0)
  if hit and range_noise_std > 0.0:
    r = r + range_noise_std * wp.randn(state)
    if r < min_range or r > max_range:
      hit = False

  if not hit:
    ranges_out[w, y, x] = wp.float32(0.0)
    doppler_out[w, y, x] = wp.float32(0.0)
    rcs_out[w, y, x] = wp.float32(_MISS_DB)
    snr_out[w, y, x] = wp.float32(_MISS_DB)
    hit_mask_out[w, y, x] = False
    points_out[w, y, x] = wp.vec3(0.0)
    return

  rot = cam_rot[w, 0]
  d_w = rot @ dir_s
  n_w = normal[w, 0, y, x]
  cos_inc = wp.abs(wp.dot(d_w, n_w))
  m = mat_id[w, 0, y, x] if has_mat != 0 else -1
  rcs_db = _radar_rcs_dbsm(w, cos_inc, m, has_mat, mat_metal, mat_rough)
  snr = snr_ref_db + rcs_db - 40.0 * wp.log10(wp.max(r, 0.05))

  v_tgt = wp.vec3(0.0)
  if has_seg != 0:
    s = seg_in[w, 0, y, x]
    inst = int(-1)
    if seg_to_inst.shape[0] > 0:
      if s >= 0 and s < seg_to_inst.shape[0]:
        inst = seg_to_inst[s]
    else:
      inst = s
    if inst >= 0 and inst < target_vel.shape[1]:
      v_tgt = batched(target_vel, w, inst)
  v_sensor_pt = sensor_lin_vel[w] + wp.cross(sensor_ang_vel[w], rot @ (org_s + lever_arm))
  vr = wp.dot(v_tgt - v_sensor_pt, d_w)
  if doppler_noise_std > 0.0:
    vr = vr + doppler_noise_std * wp.randn(state)

  ranges_out[w, y, x] = r
  doppler_out[w, y, x] = vr
  rcs_out[w, y, x] = rcs_db
  snr_out[w, y, x] = snr
  hit_mask_out[w, y, x] = True
  points_out[w, y, x] = org_s + dir_s * r


_DEFAULT_CONFIG: Final = RadarConfig()


@final
class RadarSensor[S]:
  """Batched GPU 77 GHz FMCW radar sensor over a `GpuScene[S]`.

  Wraps a geometry-only `Renderer[S]` (`CameraModel.BUNDLE`, radial depth + geometric normal +
  material id + seg) and one CUDA-graph-capturable post-processing kernel.
  """

  def __init__(
    self,
    scene: GpuScene[S],
    config: RadarConfig = _DEFAULT_CONFIG,
    *,
    nworld: int = 1,
    per_world: PerWorld | None = None,
    settings: RenderSettings | None = None,
  ) -> None:
    """Builds the geometry-only radar renderer and allocates reusable device buffers."""
    if nworld < 1:
      raise ValueError(f"RadarSensor nworld must be >= 1, got {nworld}")
    self.scene: GpuScene[S] = scene
    self.config: RadarConfig = config
    self.nworld: int = nworld
    self.device: wp.Device = wp.get_device(scene.device)

    outputs = Outputs(
      depth=DepthOutput(convention="radial", miss="inf"),
      normal=NormalOutput(frame="geometric"),
      material=IdOutput(),
      seg=IdOutput(),
    )
    base = RenderSettings() if settings is None else settings
    cam_spec = CameraSpec(
      rays=_radar_grid_rays(config.n_elevation, config.n_azimuth, config.h_fov_deg, config.v_fov_deg),
      znear=0.0,
      zfar=config.max_range,
      mount=config.mount,
      local=config.local,
      resolution=(config.n_azimuth, config.n_elevation),
    )
    self.renderer: Renderer[S] = Renderer(
      scene,
      nworld=nworld,
      cameras=[cam_spec],
      resolution=(config.n_azimuth, config.n_elevation),
      settings=base.replace({"outputs": outputs, "sensor": Sensor(), "aa": AntiAliasing(), "post.dof_aperture": 0.0}),
      per_world=per_world,
    )
    if config.local is not None and config.mount is not None:
      lpos = np.asarray(config.local[0], dtype=np.float32).reshape(3)
      lrot = np.asarray(config.local[1], dtype=np.float32).reshape(3, 3)
      arm = lrot.T @ lpos
      self._lever_arm: wp.vec3 = wp.vec3(float(arm[0]), float(arm[1]), float(arm[2]))
    else:
      self._lever_arm = wp.vec3(0.0, 0.0, 0.0)
    self._snr_ref_db: float = _SNR_REF_DB_77GHZ + 20.0 * math.log10(config.frequency_ghz / _REF_FREQ_GHZ)
    self._dummy_f32_2d: wp.array[wp.float32, [int, int]] = wp.zeros((1, 0), dtype=wp.float32, device=self.device)
    self._dummy_i32_4d: wp.array[wp.int32, [int, int, int, int]] = wp.zeros((1, 1, 1, 1), dtype=wp.int32, device=self.device)
    self._empty_seg_to_inst: wp.array[wp.int32, [int]] = wp.zeros(0, dtype=wp.int32, device=self.device)
    self._seg_to_inst_cache: tuple[object, wp.array[wp.int32, [int]]] | None = None
    self._frame_dev: wp.array[wp.int32, [1]] = wp.zeros(1, dtype=wp.int32, device=self.device)

    # Pre-allocated world-space velocity buffers (writable in place for zero-sync / CUDA graphs).
    self.sensor_linear_vel: wp.array[wp.vec3, [int]] = wp.zeros(nworld, dtype=wp.vec3, device=self.device)
    self.sensor_angular_vel: wp.array[wp.vec3, [int]] = wp.zeros(nworld, dtype=wp.vec3, device=self.device)
    self.target_vel: wp.array[wp.vec3, [int, int]] = wp.zeros(
      (nworld, max(scene.ninstance, 1)), dtype=wp.vec3, device=self.device
    )

    shape = (nworld, config.n_elevation, config.n_azimuth)
    self.outputs: RadarOutputs[int, int, int] = RadarOutputs(
      ranges=wp.zeros(shape, dtype=float, device=self.device),
      doppler_vr=wp.zeros(shape, dtype=float, device=self.device),
      rcs_dbsm=wp.zeros(shape, dtype=float, device=self.device),
      snr_db=wp.zeros(shape, dtype=float, device=self.device),
      hit_mask=wp.zeros(shape, dtype=bool, device=self.device),
      points=wp.zeros(shape, dtype=wp.vec3, device=self.device),
      snr_threshold_db=config.snr_threshold_db,
      max_detections=config.max_detections,
    )
    self._frame_count: int = 0

  @property
  def pose(self) -> wp.array[wp.transformf, [int, 1]]:
    """`(nworld, 1)` sensor transforms in world space, writable in place."""
    return self.renderer.camera_pose.reshape((-1, 1))

  def _material_tables(self, sim: S | None = None) -> tuple[wp.array[wp.float32, [int, int]], wp.array[wp.float32, [int, int]]]:
    """Optional `(material.base_metalness, material.specular_roughness)` device tables
    (respects `PerWorld(material=...)` overrides, derived fields, and simulator bindings)."""
    frame = self.renderer._frame(sim)  # noqa: SLF001
    metal = frame.material_base_metalness
    rough = frame.material_specular_roughness
    m_arr = metal if isinstance(metal, wp.array) and metal.dtype == wp.float32 and metal.ndim == 2 else self._dummy_f32_2d
    r_arr = rough if isinstance(rough, wp.array) and rough.dtype == wp.float32 and rough.ndim == 2 else self._dummy_f32_2d
    return m_arr, r_arr

  def _resolve_sensor_vel(
    self, value: _VelInput | None, buf: wp.array[wp.vec3, [int]], *, name: str
  ) -> wp.array[wp.vec3, [int]]:
    """Accepts a device `(nworld,)` vec3 array or host `(3,)` / `(nworld, 3)` velocity."""
    if value is None:
      return buf
    if isinstance(value, wp.array):
      if value.ndim != 1 or value.shape != (self.nworld,):
        raise ValueError(f"{name} must have shape ({self.nworld},), got {value.shape}")
      if not wp.types.types_equal(value.dtype, wp.vec3):
        raise ValueError(f"{name} must have dtype vec3, got {wp.types.type_repr(value.dtype)}")
      if wp.get_device(value.device) != self.device:
        raise ValueError(f"{name} is on {value.device}, expected {self.device}")
      return value
    arr = np.broadcast_to(np.asarray(value, dtype=np.float32), (self.nworld, 3)).copy()
    buf.assign(arr)
    return buf

  def _resolve_target_vel(self, value: _TargetVelInput | None) -> wp.array[wp.vec3, [int, int]]:
    """Accepts a device `(1 or nworld, ninstance)` vec3 array or host float array."""
    if value is None:
      return self.target_vel
    valid_cols = (self.scene.ninstance, self.target_vel.shape[1])
    if isinstance(value, wp.array):
      if value.ndim != 2 or value.shape[0] not in (1, self.nworld) or value.shape[1] not in valid_cols:
        raise ValueError(f"target_vel must have shape (1 or {self.nworld}, {self.scene.ninstance}), got {value.shape}")
      if not wp.types.types_equal(value.dtype, wp.vec3):
        raise ValueError(f"target_vel must have dtype vec3, got {wp.types.type_repr(value.dtype)}")
      if wp.get_device(value.device) != self.device:
        raise ValueError(f"target_vel is on {value.device}, expected {self.device}")
      return value
    raw = np.asarray(value, dtype=np.float32)
    if self.scene.ninstance == 0:
      if (raw.ndim == 2 and raw.shape == (0, 3)) or (
        raw.ndim == 3 and raw.shape[0] in (1, self.nworld) and raw.shape[1:] == (0, 3)
      ):
        return self.target_vel
    ninst = self.target_vel.shape[1]
    arr = np.broadcast_to(raw, (self.nworld, ninst, 3)).copy()
    self.target_vel.assign(arr)
    return self.target_vel

  def scan(
    self,
    sim: S | None = None,
    *,
    seed: int | None = None,
    sensor_vel: _VelInput | None = None,
    sensor_ang_vel: _VelInput | None = None,
    target_vel: _TargetVelInput | None = None,
    active: wp.array[int, [int]] | None = None,
  ) -> RadarOutputs[int, int, int]:
    """Runs one batched GPU radar scan (zero host sync when velocities live on device)."""
    self.renderer.render(sim, active=active)
    ren_out = self.renderer.outputs
    depth = ren_out.depth
    normal = ren_out.normal
    rays = self.renderer.camera_rays
    if depth is None or normal is None or rays is None:
      raise RuntimeError("RadarSensor underlying renderer is missing required geometry buffers")

    mat_id = ren_out.material
    seg_in = ren_out.seg
    mat_metal, mat_rough = self._material_tables(sim)
    lin_v = self._resolve_sensor_vel(sensor_vel, self.sensor_linear_vel, name="sensor_vel")
    ang_v = self._resolve_sensor_vel(sensor_ang_vel, self.sensor_angular_vel, name="sensor_ang_vel")
    tgt_v = self._resolve_target_vel(target_vel)
    run_seed = 0 if seed is None else seed
    use_override = 0 if seed is None else 1
    self._frame_count += 1
    seg_to_inst = self._resolve_seg_to_inst()

    wp.launch(
      _radar_post,
      dim=(self.nworld, self.config.n_elevation, self.config.n_azimuth),
      inputs=[
        depth,
        normal,
        mat_id if mat_id is not None else self._dummy_i32_4d,
        int(mat_id is not None),
        mat_metal,
        mat_rough,
        seg_in if seg_in is not None else self._dummy_i32_4d,
        int(seg_in is not None),
        seg_to_inst,
        rays[0],
        rays[1],
        self.renderer._rig.rot,  # noqa: SLF001
        self._lever_arm,
        lin_v,
        ang_v,
        tgt_v,
        float(self.config.min_range),
        float(self.config.max_range),
        self._snr_ref_db,
        float(self.config.range_noise_std),
        float(self.config.doppler_noise_std),
        run_seed,
        use_override,
        self._frame_dev,
        self.renderer._tables.world_skip,  # noqa: SLF001
      ],
      outputs=[
        self.outputs.ranges,
        self.outputs.doppler_vr,
        self.outputs.rcs_dbsm,
        self.outputs.snr_db,
        self.outputs.hit_mask,
        self.outputs.points,
      ],
      device=self.device,
    )
    if seed is None:
      wp.launch(_bump_radar_frame, dim=1, inputs=[self._frame_dev], device=self.device)
    return self.outputs

  def _resolve_seg_to_inst(self) -> wp.array[wp.int32, [int]]:
    """Maps `segment_id -> instance_id` when the scene has a segment table (empty: identity)."""
    table = self.renderer._tables.segment_id  # noqa: SLF001
    if self.scene.segment_id is None or table is None or table.shape[0] != 1:
      return self._empty_seg_to_inst
    if self._seg_to_inst_cache is not None and self._seg_to_inst_cache[0] is table:
      return self._seg_to_inst_cache[1]
    ids = np.asarray(host_copy(table)[0], dtype=np.int32)
    valid = ids >= 0
    if not np.any(valid):
      lut = wp.full(1, -1, dtype=wp.int32, device=self.device)
    else:
      arr = np.full(int(ids[valid].max()) + 1, -1, dtype=np.int32)
      for idx in np.flatnonzero(valid):
        sid = int(ids[idx])
        if arr[sid] < 0:
          arr[sid] = int(idx)
      lut = wp.array(arr, dtype=wp.int32, device=self.device)
    self._seg_to_inst_cache = (table, lut)
    return lut

  def close(self) -> None:
    """Releases the underlying `Renderer`."""
    self.renderer.close()

  def __enter__(self) -> RadarSensor[S]:
    """Context manager entry."""
    return self

  def __exit__(self, *_: object) -> None:
    """Closes the underlying `Renderer` on context exit."""
    self.close()
