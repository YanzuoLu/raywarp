"""Batched GPU ultrasonic rangefinder sensor built on raywarp's geometry-only ray-bundle pipeline.

`UltrasonicSensor` casts a deterministic Fibonacci-spiral cone of rays around `+X` (ROS FLU
forward) through a geometry-only `Renderer` (`CameraModel.BUNDLE`, radial depth + geometric
normals, zero shading) and reduces each world's cone in one CUDA-graph-capturable Warp kernel:
  - grazing-angle specular acoustic echo rejection (`|dot(d_world, n)| >= cos(max_incidence_deg)`)
  - shortest valid echo selection in `[min_range, max_range]` (or `max_range` on miss)
  - transducer beam-weighted echo strength and optional Gaussian range noise / dropout
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene
from raywarp.core.pipeline.renderer import Renderer
from raywarp.core.pipeline.worlds.sharing import PerWorld
from raywarp.core.trace.rays import seeds
from raywarp.settings import AntiAliasing, DepthOutput, NormalOutput, Outputs, RenderSettings, Sensor

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp._base.dims import Floats

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_GOLDEN_ANGLE: Final = math.pi * (3.0 - math.sqrt(5.0))
_HALF_PI: Final = 0.5 * math.pi


@final
@dataclasses.dataclass(frozen=True)
class UltrasonicConfig:
  """Configuration of one `UltrasonicSensor` cone transducer.

  Attributes:
    fov_deg: full cone angle [deg] around `+X` (ROS FLU forward).
    nrays: number of deterministic Fibonacci-spiral rays sampling the cone.
    min_range: minimum detectable echo distance [m].
    max_range: maximum detectable echo distance [m] (reported on miss).
    max_incidence_deg: maximum surface incidence angle [deg] before specular acoustic rejection.
    range_noise_std: additive Gaussian range standard deviation [m].
    dropout_prob: random echo dropout probability in `[0, 1)`.
    mount: optional scene camera mount name (None: free pose written in `UltrasonicSensor.pose`).
    local: optional `(pos, rot)` offset from `mount`.
  """

  fov_deg: float = 30.0
  nrays: int = 128
  min_range: float = 0.02
  max_range: float = 4.5
  max_incidence_deg: float = 65.0
  range_noise_std: float = 0.005
  dropout_prob: float = 0.0
  mount: str | None = None
  local: tuple[Floats[[3]], Floats[[3, 3]]] | None = None

  def __post_init__(self) -> None:
    """Validates ultrasonic transducer parameters."""
    if not (math.isfinite(self.fov_deg) and 0.0 < self.fov_deg < 180.0):
      raise ValueError(f"UltrasonicConfig.fov_deg must be in (0, 180), got {self.fov_deg}")
    if self.nrays < 1:
      raise ValueError(f"UltrasonicConfig.nrays must be >= 1, got {self.nrays}")
    if not (math.isfinite(self.min_range) and math.isfinite(self.max_range)) or (
      self.min_range < 0.0 or self.max_range <= self.min_range
    ):
      raise ValueError(
        f"UltrasonicConfig requires finite 0 <= min_range < max_range, got ({self.min_range}, {self.max_range})"
      )
    if not (math.isfinite(self.max_incidence_deg) and 0.0 <= self.max_incidence_deg <= 90.0):
      raise ValueError(f"UltrasonicConfig.max_incidence_deg must be in [0, 90], got {self.max_incidence_deg}")
    if not (math.isfinite(self.range_noise_std) and self.range_noise_std >= 0.0):
      raise ValueError(f"UltrasonicConfig.range_noise_std must be finite and >= 0, got {self.range_noise_std}")
    if not (math.isfinite(self.dropout_prob) and 0.0 <= self.dropout_prob < 1.0):
      raise ValueError(f"UltrasonicConfig.dropout_prob must be in [0, 1), got {self.dropout_prob}")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class UltrasonicOutputs[NWorld: IntVar]:
  """Device output buffers written in place by `UltrasonicSensor.scan()`.

  All buffers have shape `(nworld,)`. On miss, `range_m` holds `config.max_range`, `hit_mask` is
  `False`, and `echo_strength` / `min_incidence_cos` are `0.0`.
  """

  range_m: wp.array[float, [NWorld]]
  hit_mask: wp.array[bool, [NWorld]]
  echo_strength: wp.array[float, [NWorld]]
  min_incidence_cos: wp.array[float, [NWorld]]


def _fibonacci_cone_rays(nrays: int, fov_deg: float) -> np.ndarray[[1, int, 2, 3], np.dtype[np.float32]]:
  """Builds a `(1, nrays, 2, 3)` Fibonacci-spiral unit ray cone around `+X` (FLU)."""
  idx = np.arange(nrays).astype(np.float64)
  cos_max = math.cos(0.5 * math.radians(fov_deg))
  # u in [0, (nrays-1)/nrays): ray 0 is boresight +X; all rays stay strictly inside the cone.
  cos_theta = 1.0 - (idx / float(nrays)) * (1.0 - cos_max)
  sin_theta = np.sqrt(np.maximum(0.0, 1.0 - cos_theta * cos_theta))
  phi = idx * _GOLDEN_ANGLE
  rays = np.zeros((1, nrays, 2, 3), dtype=np.float32)
  rays[0, :, 1, 0] = cos_theta.astype(np.float32)
  rays[0, :, 1, 1] = (sin_theta * np.cos(phi)).astype(np.float32)
  rays[0, :, 1, 2] = (sin_theta * np.sin(phi)).astype(np.float32)
  return rays


@wp.kernel
def _bump_ultrasonic_frame(frame: wp.array1d[wp.int32]) -> None:
  """Advances the device RNG frame counter (CUDA-graph safe)."""
  frame[0] = frame[0] + wp.int32(1)


@wp.kernel
def _ultrasonic_reduce(  # noqa: PLR0913  # single fused cone reduction kernel
  # In:
  depth: wp.array4d[wp.float32],
  normal: wp.array4d[wp.vec3],
  ray_dirs: wp.array1d[wp.vec3],
  beam_gain: wp.array1d[wp.float32],
  cam_rot: wp.array2d[wp.mat33],
  min_range: wp.float32,
  max_range: wp.float32,
  min_cos_inc: wp.float32,
  range_noise_std: wp.float32,
  dropout_prob: wp.float32,
  seed: wp.int32,
  use_seed_override: wp.int32,
  frame_dev: wp.array1d[wp.int32],
  skip: wp.array1d[bool],
  # Out:
  range_out: wp.array1d[wp.float32],
  hit_mask_out: wp.array1d[wp.bool],
  echo_strength_out: wp.array1d[wp.float32],
  min_inc_cos_out: wp.array1d[wp.float32],
) -> None:
  """Reduces each world's cone rays to the shortest valid non-grazing acoustic echo."""
  w = wp.tid()
  if skip[wp.min(w, skip.shape[0] - 1)]:
    return
  rot = cam_rot[w, 0]
  nrays = depth.shape[3]
  best_r = max_range
  best_cos = wp.float32(0.0)
  best_echo = wp.float32(0.0)
  found = wp.int32(0)

  for i in range(nrays):
    r = depth[w, 0, 0, i]
    if wp.isfinite(r) and r >= min_range and r <= max_range:
      d_s = ray_dirs[i]
      d_w = rot @ d_s
      n_w = normal[w, 0, 0, i]
      cos_inc = wp.abs(wp.dot(d_w, n_w))
      if cos_inc >= min_cos_inc:
        echo = cos_inc * (0.25 + 0.75 * beam_gain[i]) / (1.0 + 0.5 * r * r)
        if found == 0 or r < best_r:
          best_r = r
          best_cos = cos_inc
          best_echo = echo
          found = 1

  eff_seed = seed if use_seed_override != 0 else frame_dev[0]
  state = wp.rand_init(seeds.pixel_seed(eff_seed, w, 0), 0)
  if found != 0 and dropout_prob > 0.0 and wp.randf(state) < dropout_prob:
    found = 0
  if found != 0:
    if range_noise_std > 0.0:
      best_r = wp.clamp(best_r + range_noise_std * wp.randn(state), min_range, max_range)
    range_out[w] = best_r
    hit_mask_out[w] = True
    echo_strength_out[w] = wp.clamp(best_echo, 0.0, 1.0)
    min_inc_cos_out[w] = best_cos
  else:
    range_out[w] = max_range
    hit_mask_out[w] = False
    echo_strength_out[w] = wp.float32(0.0)
    min_inc_cos_out[w] = wp.float32(0.0)


_DEFAULT_CONFIG: Final = UltrasonicConfig()


@final
class UltrasonicSensor[S]:
  """Batched GPU ultrasonic rangefinder over a `GpuScene[S]`.

  Wraps a geometry-only `Renderer[S]` (`CameraModel.BUNDLE`, radial depth + geometric normal) and
  one CUDA-graph-capturable reduction kernel.
  """

  def __init__(
    self,
    scene: GpuScene[S],
    config: UltrasonicConfig = _DEFAULT_CONFIG,
    *,
    nworld: int = 1,
    per_world: PerWorld | None = None,
    settings: RenderSettings | None = None,
  ) -> None:
    """Builds the geometry-only cone renderer and allocates reusable device output buffers."""
    if nworld < 1:
      raise ValueError(f"UltrasonicSensor nworld must be >= 1, got {nworld}")
    self.scene: GpuScene[S] = scene
    self.config: UltrasonicConfig = config
    self.nworld: int = nworld
    self.device: wp.Device = wp.get_device(scene.device)

    outputs = Outputs(
      depth=DepthOutput(convention="radial", miss="inf"),
      normal=NormalOutput(frame="geometric"),
    )
    base = RenderSettings() if settings is None else settings
    rays_np = _fibonacci_cone_rays(config.nrays, config.fov_deg)
    cam_spec = CameraSpec(
      rays=rays_np,
      znear=0.0,
      zfar=config.max_range,
      mount=config.mount,
      local=config.local,
      resolution=(config.nrays, 1),
    )
    self.renderer: Renderer[S] = Renderer(
      scene,
      nworld=nworld,
      cameras=[cam_spec],
      resolution=(config.nrays, 1),
      settings=base.replace({"outputs": outputs, "sensor": Sensor(), "aa": AntiAliasing(), "post.dof_aperture": 0.0}),
      per_world=per_world,
    )
    self._min_cos_inc: float = math.cos(math.radians(config.max_incidence_deg))
    half_fov_rad = max(0.5 * math.radians(config.fov_deg), 1.0e-5)
    theta = np.arccos(np.clip(rays_np[0, :, 1, 0].astype(np.float64), 0.0, 1.0))
    beam_gain_np = np.cos(np.minimum(theta / half_fov_rad, 1.0) * _HALF_PI).astype(np.float32)
    self._beam_gain: wp.array[wp.float32, [int]] = wp.array(beam_gain_np, dtype=wp.float32, device=self.device)
    self.outputs: UltrasonicOutputs[int] = UltrasonicOutputs(
      range_m=wp.zeros(nworld, dtype=float, device=self.device),
      hit_mask=wp.zeros(nworld, dtype=bool, device=self.device),
      echo_strength=wp.zeros(nworld, dtype=float, device=self.device),
      min_incidence_cos=wp.zeros(nworld, dtype=float, device=self.device),
    )
    self._frame_count: int = 0
    self._frame_dev: wp.array[wp.int32, [1]] = wp.zeros(1, dtype=wp.int32, device=self.device)

  @property
  def pose(self) -> wp.array[wp.transformf, [int, 1]]:
    """`(nworld, 1)` sensor transforms in world space, writable in place."""
    return self.renderer.camera_pose.reshape((-1, 1))

  def scan(
    self,
    sim: S | None = None,
    *,
    seed: int | None = None,
    active: wp.array[int, [int]] | None = None,
  ) -> UltrasonicOutputs[int]:
    """Runs one batched GPU ultrasonic scan (zero host sync, zero allocation, graph-capturable)."""
    self.renderer.render(sim, active=active)
    ren_out = self.renderer.outputs
    depth = ren_out.depth
    normal = ren_out.normal
    rays = self.renderer.camera_rays
    if depth is None or normal is None or rays is None:
      raise RuntimeError("UltrasonicSensor underlying renderer is missing required geometry buffers")
    run_seed = 0 if seed is None else seed
    use_override = 0 if seed is None else 1
    self._frame_count += 1

    wp.launch(
      _ultrasonic_reduce,
      dim=self.nworld,
      inputs=[
        depth,
        normal,
        rays[1],
        self._beam_gain,
        self.renderer._rig.rot,  # noqa: SLF001
        float(self.config.min_range),
        float(self.config.max_range),
        self._min_cos_inc,
        float(self.config.range_noise_std),
        float(self.config.dropout_prob),
        run_seed,
        use_override,
        self._frame_dev,
        self.renderer._tables.world_skip,  # noqa: SLF001
      ],
      outputs=[
        self.outputs.range_m,
        self.outputs.hit_mask,
        self.outputs.echo_strength,
        self.outputs.min_incidence_cos,
      ],
      device=self.device,
    )
    if seed is None:
      wp.launch(_bump_ultrasonic_frame, dim=1, inputs=[self._frame_dev], device=self.device)
    return self.outputs

  def close(self) -> None:
    """Releases the underlying `Renderer`."""
    self.renderer.close()

  def __enter__(self) -> UltrasonicSensor[S]:
    """Context manager entry."""
    return self

  def __exit__(self, *_: object) -> None:
    """Closes the underlying `Renderer` on context exit."""
    self.close()
