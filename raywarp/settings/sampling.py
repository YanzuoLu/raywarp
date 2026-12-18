"""The `aa` settings group: how many samples a pixel takes (anti-aliasing)."""

from __future__ import annotations

import dataclasses
from typing import Literal, final

from raywarp.settings.fields import AAMode, TsrMode, runtime_field, validate


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class AntiAliasing:
  """Sampling of the pixel.

  Attributes:
    spp: stratified sub-pixel samples per axis, spp x spp per pixel (R).
    mode: post/temporal anti-aliasing mode: "none" (default), "fxaa" (FXAA 3.11 quality filter on
      geometric edges using `outputs.depth` + `outputs.rgb` or `outputs.luminance`), or "taa"
      (1-spp temporal anti-aliasing with 16-tap Halton(2, 3) sub-pixel jitter and Catmull-Rom +
      YCoCg variance clipping on linear HDR) (R).
    scale: internal render-scale factor in `(0, 1]` for opt-in Temporal Super-Resolution (`1.0`
      default native 1:1) (R).
    tsr: opt-in Temporal Super-Resolution reconstruction variant: `"off"` (default, uses native
      1:1 TAA untouched), `"analytic"` (`0 B` V0 gold-standard analytic TSR), or `"neural"`
      (`2,384 B` FP16 Arm-NSS-Lite half-LR recurrent TSR) (R).

  Specular anti-aliasing (roughness widened by the normal variance across the pixel footprint)
  is always on.
  """

  spp: int = runtime_field(1, ge=1)
  mode: AAMode = runtime_field("none")  # noqa: RUF009  # a dataclasses.field
  scale: float = runtime_field(1.0, gt=0.0, le=1.0)
  tsr: TsrMode = runtime_field("off")  # noqa: RUF009  # a dataclasses.field

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "aa")

  def fxaa_enabled(self) -> bool:
    """Whether FXAA post anti-aliasing runs."""
    return self.mode == "fxaa"

  def taa_enabled(self) -> bool:
    """Whether 1-spp temporal anti-aliasing (TAA) runs."""
    return self.mode == "taa"

  def tsr_enabled(self) -> bool:
    """Whether opt-in Temporal Super-Resolution (`aa.tsr != 'off'` or `aa.scale < 1.0`) is on."""
    return self.tsr != "off" or self.scale < 1.0

  def tsr_variant(self) -> Literal["v0", "v2"] | None:
    """Resolved TSR kernel variant (`'v0'` analytic, `'v2'` neural), or `None` when disabled."""
    if not self.tsr_enabled():
      return None
    return "v2" if self.tsr == "neural" else "v0"
