"""Shared inline device helpers for post-processing kernels (`display`, `aa`, `denoise`)."""

from __future__ import annotations

import math

import warp as wp

from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi.output_layout import OUT_HDR, OUT_HDR_SQRT
from raywarp.core.kernels.abi.structs import Lens, OutputArrays, f16s, f32s, vec3hs, vec3s
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.trace.rays.projection import camera_window

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func(inline=True)
def unit_world(
  # In:
  worlds: wp.array1d[int],
  unit: int,
) -> int:
  """The world of launch unit `unit` (-1: a hole in the active list; empty: `unit`)."""
  if worlds.shape[0] == 0:
    return unit
  return worlds[unit]


@wp.func(inline=True)
def read_vec3(
  # In:
  out: OutputArrays,
  half_bit: int,
  full_ptr: wp.uint64,
  half_ptr: wp.uint64,
  w: int,
  adr: int,
) -> wp.vec3:
  """Reads a float32 or float16 vec3 buffer from `out`."""
  if out_half(out.half, half_bit):
    return wp.vec3(vec3hs(out, half_ptr)[w, adr])
  return vec3s(out, full_ptr)[w, adr]


@wp.func(inline=True)
def read_scalar(
  # In:
  out: OutputArrays,
  half_bit: int,
  full_ptr: wp.uint64,
  half_ptr: wp.uint64,
  w: int,
  adr: int,
) -> float:
  """Reads a float32 or float16 scalar buffer from `out`."""
  if out_half(out.half, half_bit):
    return float(f16s(out, half_ptr, 1)[w, adr])
  return f32s(out, full_ptr)[w, adr]


@wp.func(inline=True)
def read_hdr(
  # In:
  out: OutputArrays,
  w: int,
  adr: int,
) -> wp.vec3:
  """Reads linear HDR radiance from `out` (float32, float16, or sqrt16)."""
  if out_on(out.bits, wp.static(OUT_HDR_SQRT)):
    s = wp.vec3(vec3hs(out, out.table.hdr16)[w, adr])
    return wp.cw_mul(s, s)
  if out_half(out.half, wp.static(OUT_HDR)):
    return wp.vec3(vec3hs(out, out.table.hdr16)[w, adr])
  return vec3s(out, out.table.hdr)[w, adr]


@wp.func(inline=True)
def focal_length_y_px(
  # In:
  lens: Lens,
  intrinsics: wp.vec4,
  fovy_deg: float,
  width: int,
  height: int,
) -> float:
  """Vertical focal length [px] from custom `intrinsics` (`camera_window`) or `fovy_deg`."""
  if lens.sensorsize[1] != 0.0 and intrinsics[0] > 0.0 and intrinsics[1] > 0.0:
    window = camera_window(
      wp.static(int(ProjectionType.PERSPECTIVE)),
      fovy_deg,
      lens.sensorsize,
      intrinsics,
      width,
      height,
      1.0,
    )
    return float(height) / wp.max(wp.abs(window[2] - window[3]), 1.0e-5)
  half_rad = wp.clamp(fovy_deg, 1.0, 179.0) * wp.static(0.5 * math.pi / 180.0)
  return 0.5 * float(height) / wp.max(wp.tan(half_rad), 1.0e-4)
