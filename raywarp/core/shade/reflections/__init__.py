"""Local box-projected reflection probes (`raywarp.core.shade.reflections`)."""

from __future__ import annotations

from raywarp.core.shade.reflections.fade import (
  HORIZON_FADE_WIDTH,
  ROUGHNESS_FADE_BAND,
  horizon_smooth_weight,
  roughness_fade_weight,
  smooth_reflection_weight,
  smoothstep01,
)
from raywarp.core.shade.reflections.local_probes import (
  LOCAL_PROBE_HEIGHT,
  LOCAL_PROBE_WIDTH,
  LocalProbe,
  LocalProbeSet,
  LocalProbeSpec,
  LocalProbeTable,
  auto_place_probes,
  box_blend_weight,
  no_local_probes,
  parallax_box_direction,
  sample_local_probes,
)

__all__ = [
  "HORIZON_FADE_WIDTH",
  "LOCAL_PROBE_HEIGHT",
  "LOCAL_PROBE_WIDTH",
  "ROUGHNESS_FADE_BAND",
  "LocalProbe",
  "LocalProbeSet",
  "LocalProbeSpec",
  "LocalProbeTable",
  "auto_place_probes",
  "box_blend_weight",
  "horizon_smooth_weight",
  "no_local_probes",
  "parallax_box_direction",
  "roughness_fade_weight",
  "sample_local_probes",
  "smooth_reflection_weight",
  "smoothstep01",
]
