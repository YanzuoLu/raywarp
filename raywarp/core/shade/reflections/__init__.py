"""Reflection fade helpers (`raywarp.core.shade.reflections`)."""

from __future__ import annotations

from raywarp.core.shade.reflections.fade import (
  HORIZON_FADE_WIDTH,
  ROUGHNESS_FADE_BAND,
  horizon_smooth_weight,
  roughness_fade_weight,
  smooth_reflection_weight,
  smoothstep01,
)

__all__ = [
  "HORIZON_FADE_WIDTH",
  "ROUGHNESS_FADE_BAND",
  "horizon_smooth_weight",
  "roughness_fade_weight",
  "smooth_reflection_weight",
  "smoothstep01",
]
