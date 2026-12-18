"""Lateral chromatic aberration of the deferred display (`settings.Sensor.aberration`).

`principal_point`: the camera's optical centre (cx, cy) in pixel coordinates from its intrinsics.
`channel_positions`: lateral colour fringing, the red image magnified by 1 + a and the blue one by
1 - a around the optical centre (the shift grows linearly with the radius, `a` the per-world
strength): the display samples each channel of the HDR at its own position.
"""

from __future__ import annotations

import warp as wp

from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi.structs import Lens
from raywarp.core.trace.rays.projection import camera_window

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})


@wp.func
def principal_point(
  # In:
  lens: Lens,
  intrinsics: wp.vec4,
  width: int,
  height: int,
) -> wp.vec2:
  """The camera's optical centre (cx, cy) [pixels, pixel centres at i + 0.5] for radial lens
  effects: the projection of the optical axis through `camera_window`, or (W/2, H/2) without
  intrinsics or for orthographic cameras."""
  if (
    lens.projection == wp.static(int(ProjectionType.ORTHOGRAPHIC))
    or lens.sensorsize[1] == 0.0
    or intrinsics[0] == 0.0
    or intrinsics[1] == 0.0
  ):
    return wp.vec2(0.5 * float(width), 0.5 * float(height))
  window = camera_window(
    wp.static(int(ProjectionType.PERSPECTIVE)),
    0.0,
    lens.sensorsize,
    intrinsics,
    width,
    height,
    1.0,
  )
  u = -window[0] / (window[1] - window[0])
  v = -window[2] / (window[3] - window[2])
  return wp.vec2(u * float(width), v * float(height))


@wp.func
def channel_positions(
  # In:
  x: int,
  y: int,
  center: wp.vec2,
  aberration: float,
) -> wp.mat22:
  """Rows: the red and blue images' sample positions (pixel units) of pixel (x, y) around the
  camera's optical centre `center` (`principal_point`)."""
  d = wp.vec2(float(x) + 0.5, float(y) + 0.5) - center
  a = wp.where(wp.isfinite(aberration), wp.clamp(aberration, -0.5, 0.5), 0.0)
  # The red image magnified by 1 + a: its pixel at d shows the scene at d / (1 + a).
  r = center + d / (1.0 + a)
  b = center + d / (1.0 - a)
  return wp.mat22(r[0], r[1], b[0], b[1])
