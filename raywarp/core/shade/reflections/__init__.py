"""Reflection fade helpers (`raywarp.core.shade.reflections`)."""

from __future__ import annotations

from raywarp.core.shade.reflections.fade import (
  HORIZON_FADE_WIDTH,
  MIN_TRACE_WEIGHT,
  ROUGHNESS_FADE_BAND,
  cull_low_weight,
  horizon_smooth_weight,
  roughness_fade_weight,
  smooth_reflection_weight,
  smoothstep01,
)

__all__ = [
  "HORIZON_FADE_WIDTH",
  "MIN_TRACE_WEIGHT",
  "ROUGHNESS_FADE_BAND",
  "cull_low_weight",
  "horizon_smooth_weight",
  "roughness_fade_weight",
  "smooth_reflection_weight",
  "smoothstep01",
]
