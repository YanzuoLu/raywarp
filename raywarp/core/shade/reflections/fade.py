"""Smooth reflection-roughness and grazing-horizon fade ramps for traced glossy reflections.

Blends traced reflections smoothly into prefiltered IBL / GI over the upper roughness band
(preventing jagged binary reflection islands on textured wet/epoxy floors) and fades grazing
normal-mapped reflections continuously to zero as `dot(reflected_dir, outward)` approaches 0.
"""

from __future__ import annotations

from typing import Final

import warp as wp

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Minimum width of the smooth fade-out band below `max_roughness` when `fade_roughness` is close
# to (or equal to) `max_roughness`.
ROUGHNESS_FADE_BAND: Final = 0.10
# Geometric-horizon fade width on `dot(reflected_dir, outward)` so normal-mapped grazing floors
# never snap discontinuously from full reflection to zero at `dot(d, outward) == 0`.
HORIZON_FADE_WIDTH: Final = 0.08
# Post-fade minimum traced reflection weight (matching `reflections.MIN_WEIGHT`): below this
# threshold, near-zero fade-tail rays (e.g. VNDF at `r = 0.49` where `smoothstep(0.04) = 0.0047`)
# fold smoothly into ambient specular over `[cutoff, 2 * cutoff]` and cull before ray queuing.
MIN_TRACE_WEIGHT: Final = 0.005


@wp.func(inline=True)
def smoothstep01(t: float) -> float:
  """C1 Hermite smoothstep on `[0, 1]`."""
  c = wp.clamp(t, 0.0, 1.0)
  return c * c * (3.0 - 2.0 * c)


@wp.func(inline=True)
def roughness_fade_weight(
  # In:
  perceptual_roughness: float,
  max_roughness: float,
  fade_roughness: float,
) -> float:
  """C1 smoothstep roughness weight in `[0, 1]`: 1 below the fade start, 0 at/above `max_roughness`,
  with a fade band of at least `min(ROUGHNESS_FADE_BAND, max_roughness)`."""
  if max_roughness <= 0.0 or perceptual_roughness >= max_roughness:
    return 0.0
  r0 = wp.min(fade_roughness, wp.max(max_roughness - wp.static(ROUGHNESS_FADE_BAND), 0.0))
  span = max_roughness - r0
  if span <= 1.0e-6:
    return 1.0
  return smoothstep01((max_roughness - perceptual_roughness) / span)


@wp.func(inline=True)
def horizon_smooth_weight(
  # In:
  dir_dot_outward: float,
) -> float:
  """Smooth `[0, 1]` fade as a reflected direction approaches the geometric surface plane."""
  if dir_dot_outward <= 0.0:
    return 0.0
  return smoothstep01(dir_dot_outward / wp.static(HORIZON_FADE_WIDTH))


@wp.func(inline=True)
def smooth_reflection_weight(
  # In:
  linear_weight: float,
  perceptual_roughness: float,
  max_roughness: float,
  fade_roughness: float,
  dir_dot_outward: float,
) -> float:
  """Refines an already-linearly-faded reflection weight `linear_weight` (`reflections.trace_weight`
  * `core_share`) into a C1 smoothstep roughness ramp and smooth geometric-horizon fade, without
  division by zero or double attenuation."""
  if linear_weight <= 0.0 or max_roughness <= 0.0 or perceptual_roughness >= max_roughness:
    return 0.0
  h = horizon_smooth_weight(dir_dot_outward)
  if h <= 0.0:
    return 0.0
  r0 = wp.min(fade_roughness, wp.max(max_roughness - wp.static(ROUGHNESS_FADE_BAND), 0.0))
  span_new = max_roughness - r0
  if span_new <= 1.0e-6:
    return wp.clamp(linear_weight * h, 0.0, 1.0)
  t_new = wp.clamp((max_roughness - perceptual_roughness) / span_new, 0.0, 1.0)
  span_old = max_roughness - fade_roughness
  if span_old <= 0.0 or perceptual_roughness <= fade_roughness:
    # Linear ramp had weight 1.0 here: apply the smoothstep band directly.
    factor = t_new * t_new * (3.0 - 2.0 * t_new)
  else:
    # Algebraic cancellation of linear t_old = (max_r - r) / span_old:
    # smoothstep(t_new) / t_old = (span_old / span_new) * t_new * (3 - 2 * t_new).
    factor = (span_old / span_new) * t_new * (3.0 - 2.0 * t_new)
  return wp.clamp(linear_weight * factor * h, 0.0, 1.0)


@wp.func(inline=True)
def cull_low_weight(
  # In:
  weight: float,
  spec_lum: float,
  min_weight: float,
) -> float:
  """C1 smoothstep post-fade gate culling near-zero reflection weights before ray queuing.

  Returns `0.0` when `weight * min(spec_lum, 1.0) <= cutoff` (with `cutoff = max(min_weight,
  MIN_TRACE_WEIGHT)`), ramps C1-smoothly back to `weight` over `[cutoff, 2 * cutoff]`, and leaves
  `weight` unchanged above `2 * cutoff` or when `min_weight <= 0`."""
  if weight <= 0.0:
    return 0.0
  if min_weight <= 0.0:
    return weight
  cutoff = wp.max(min_weight, wp.static(MIN_TRACE_WEIGHT))
  eff = weight * wp.min(spec_lum, 1.0)
  if eff <= cutoff:
    return 0.0
  if eff >= 2.0 * cutoff:
    return weight
  t = (eff - cutoff) / cutoff
  return weight * t * t * (3.0 - 2.0 * t)
