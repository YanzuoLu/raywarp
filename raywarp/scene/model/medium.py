"""Homogeneous participating media: the volume inside a closed solid, or the one filling the world.

A `Medium` holds per-metre linear Rec.709 RGB coefficients: absorption `sigma_a`, scattering
`sigma_s` (extinction sigma_t = sigma_a + sigma_s), the asymmetry `g` of its Henyey-Greenstein phase
function, and `emission`, the radiance a ray gains per metre travelled through it before its own
extinction (an emitting medium of extinction sigma_t seen through a depth d adds
emission (1 - exp(-sigma_t d)) / sigma_t).

Conversions, one rule per source:

* OpenPBR 1.1 (`openpbr_medium`): a solid's `transmission_color` is reached at `transmission_depth`
  d > 0, so sigma_t = -ln(color) / d, sigma_s = `transmission_scatter` / d and
  sigma_a = sigma_t - sigma_s; a negative absorption is shifted up by its most negative component
  and sigma_t recomputed (the specification's rule). A zero color channel is the limit: an
  infinite absorption. d = 0 is surface transmittance (no volume): a scatter color there is a
  parameter error.
* Blender Volume Absorption, Volume Scatter and Principled Volume (`blender_absorption`,
  `blender_scatter`, `blender_principled`) give per-metre coefficients directly (a density times
  a color); `Medium.added` sums the closures of an Add Shader once.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Final

from raywarp.scene.model.material import Color

# The asymmetry beyond which a Henyey-Greenstein lobe is a direction delta (forward / backward).
MAX_ASYMMETRY: Final = 1.0
# The phase functions a medium renders (Blender's Volume Scatter offers others).
PHASES: Final = ("henyey_greenstein",)


@dataclasses.dataclass(frozen=True, kw_only=True, slots=True)
class Medium:
  """A homogeneous medium (module doc): per-metre coefficients, linear Rec.709.

  Attributes:
    sigma_a: absorption [1/m], >= 0 (inf: a channel absorbed at once).
    sigma_s: scattering [1/m], >= 0 and finite.
    g: Henyey-Greenstein asymmetry in [-1, 1] (+-1: forward / backward delta).
    emission: emitted radiance per metre, >= 0 and finite.
  """

  sigma_a: Color = (0.0, 0.0, 0.0)
  sigma_s: Color = (0.0, 0.0, 0.0)
  g: float = 0.0
  emission: Color = (0.0, 0.0, 0.0)

  def __post_init__(self) -> None:
    """Validates the coefficients (ValueError naming the field)."""
    for name in ("sigma_a", "sigma_s", "emission"):
      v = getattr(self, name)
      if len(v) != 3 or any(math.isnan(x) or x < 0.0 for x in v):
        raise ValueError(f"Medium.{name} must be three non-negative numbers, got {v!r}")
    if any(math.isinf(x) for x in (*self.sigma_s, *self.emission)):
      raise ValueError(f"Medium sigma_s and emission must be finite, got {self.sigma_s!r}, {self.emission!r}")
    if not -MAX_ASYMMETRY <= self.g <= MAX_ASYMMETRY:
      raise ValueError(f"Medium.g must lie in [-1, 1], got {self.g!r}")

  @property
  def sigma_t(self) -> Color:
    """The extinction sigma_a + sigma_s [1/m]."""
    a, s = self.sigma_a, self.sigma_s
    return a[0] + s[0], a[1] + s[1], a[2] + s[2]

  @property
  def scatters(self) -> bool:
    """Whether light scatters inside (a scattering coefficient)."""
    return any(x > 0.0 for x in self.sigma_s)

  @property
  def empty(self) -> bool:
    """Whether the medium neither absorbs, scatters nor emits (a clear solid's)."""
    return not any(x > 0.0 for x in (*self.sigma_a, *self.sigma_s, *self.emission))

  def added(self, other: Medium) -> Medium:
    """The medium of two closures added (an Add Shader): coefficients summed. Two scattering
    closures of different asymmetry are no single Henyey-Greenstein lobe (ValueError)."""
    if self.scatters and other.scatters and self.g != other.g:
      raise ValueError(
        f"adding scattering volumes of asymmetry {self.g} and {other.g}: their sum is no Henyey-Greenstein "
        "lobe; give both the same anisotropy"
      )
    g = self.g if self.scatters else other.g
    return Medium(
      sigma_a=_sum(self.sigma_a, other.sigma_a),
      sigma_s=_sum(self.sigma_s, other.sigma_s),
      g=g,
      emission=_sum(self.emission, other.emission),
    )

  def as_json(self) -> dict[str, list[float] | float]:
    """The medium as JSON values (`from_json`; inf absorption kept as the string "inf")."""
    return {
      "sigma_a": [x if math.isfinite(x) else "inf" for x in self.sigma_a],  # pyrefly: ignore[bad-return]
      "sigma_s": list(self.sigma_s),
      "g": self.g,
      "emission": list(self.emission),
    }

  @staticmethod
  def from_json(value: Mapping[str, object]) -> Medium:
    """The medium `as_json` wrote."""
    a = value.get("sigma_a", (0.0, 0.0, 0.0))
    s = value.get("sigma_s", (0.0, 0.0, 0.0))
    e = value.get("emission", (0.0, 0.0, 0.0))
    g = value.get("g", 0.0)
    assert isinstance(a, (list, tuple)) and isinstance(s, (list, tuple)) and isinstance(e, (list, tuple))
    assert isinstance(g, (int, float))
    return Medium(sigma_a=_color(a), sigma_s=_color(s), g=float(g), emission=_color(e))


def _color(v: list[object] | tuple[object, ...]) -> Color:
  """Three floats of a JSON list ("inf" read as infinity)."""
  r, g, b = (float(x) for x in v)  # pyrefly: ignore[bad-argument-type]
  return r, g, b


def _sum(a: Color, b: Color) -> Color:
  """Component sum."""
  return a[0] + b[0], a[1] + b[1], a[2] + b[2]


def openpbr_medium(
  *,
  transmission_color: Color,
  transmission_depth: float,
  transmission_scatter: Color = (0.0, 0.0, 0.0),
  transmission_scatter_anisotropy: float = 0.0,
  where: str = "",
) -> Medium | None:
  """The volume of an OpenPBR solid (module doc), or None for depth 0 (surface transmittance).

  Raises:
    ValueError: a scatter color at depth 0, or a depth or color out of range (`where` names
      the material).
  """
  at = f" ({where})" if where else ""
  if not transmission_depth >= 0.0 or math.isinf(transmission_depth):
    raise ValueError(f"transmission_depth must be finite and >= 0, got {transmission_depth!r}{at}")
  if any(not 0.0 <= c <= 1.0 for c in transmission_color):
    raise ValueError(f"transmission_color must lie in [0, 1], got {transmission_color!r}{at}")
  if any(not s >= 0.0 or math.isinf(s) for s in transmission_scatter):
    raise ValueError(f"transmission_scatter must be finite and >= 0, got {transmission_scatter!r}{at}")
  if transmission_depth == 0.0:
    if any(s > 0.0 for s in transmission_scatter):
      raise ValueError(
        f"transmission_scatter {transmission_scatter!r} needs transmission_depth > 0: at depth 0 the transmission "
        f"is a surface transmittance without a volume to scatter in{at}"
      )
    return None
  d = transmission_depth
  sigma_t = [math.inf if c == 0.0 else -math.log(c) / d for c in transmission_color]
  sigma_s = [s / d for s in transmission_scatter]
  sigma_a = [t - s for t, s in zip(sigma_t, sigma_s, strict=True)]
  shift = min(0.0, *sigma_a)
  sigma_a = [a - shift for a in sigma_a]
  return Medium(
    sigma_a=(sigma_a[0], sigma_a[1], sigma_a[2]),
    sigma_s=(sigma_s[0], sigma_s[1], sigma_s[2]),
    g=float(transmission_scatter_anisotropy),
  )


def blender_absorption(*, color: Color, density: float) -> Medium:
  """Blender's Volume Absorption: sigma_a = density (1 - clamp(color, 0, 1)) per metre."""
  d = max(float(density), 0.0)
  r, g, b = (d * (1.0 - min(max(c, 0.0), 1.0)) for c in color)
  return Medium(sigma_a=(r, g, b))


def blender_scatter(*, color: Color, density: float, anisotropy: float = 0.0, phase: str = "henyey_greenstein") -> Medium:
  """Blender's Volume Scatter: sigma_s = density color per metre, a Henyey-Greenstein lobe of
  asymmetry `anisotropy` (other phase functions: ValueError)."""
  if phase not in PHASES:
    raise ValueError(f"Volume Scatter phase {phase!r} is not rendered; use the Henyey-Greenstein phase")
  d = max(float(density), 0.0)
  r, g, b = (d * max(c, 0.0) for c in color)
  return Medium(sigma_s=(r, g, b), g=float(anisotropy))


def blender_principled(
  *,
  color: Color,
  density: float,
  anisotropy: float = 0.0,
  absorption_color: Color = (0.0, 0.0, 0.0),
  emission_strength: float = 0.0,
  emission_color: Color = (1.0, 1.0, 1.0),
  blackbody_intensity: float = 0.0,
) -> Medium:
  """Blender's Principled Volume of constant inputs: sigma_s = density color and
  sigma_a = density max(1 - color, 0) max(1 - sqrt(absorption_color), 0) per metre, a
  Henyey-Greenstein lobe of asymmetry `anisotropy`, and emission_strength emission_color emitted
  per metre. Blackbody emission is not rendered (ValueError when active)."""
  if blackbody_intensity > 0.0:
    raise ValueError(f"Principled Volume blackbody_intensity {blackbody_intensity} is not rendered; set it to 0")
  d = max(float(density), 0.0)
  scatter = [max(c, 0.0) for c in color]
  absorb = [max(1.0 - s, 0.0) * max(1.0 - math.sqrt(max(a, 0.0)), 0.0) for s, a in zip(scatter, absorption_color, strict=True)]
  strength = max(float(emission_strength), 0.0)
  emit = [strength * max(c, 0.0) for c in emission_color]
  return Medium(
    sigma_a=(d * absorb[0], d * absorb[1], d * absorb[2]),
    sigma_s=(d * scatter[0], d * scatter[1], d * scatter[2]),
    g=float(anisotropy),
    emission=(emit[0], emit[1], emit[2]),
  )
