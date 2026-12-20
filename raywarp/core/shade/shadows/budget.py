"""Shadow-budget estimator helpers used by the Wavefront shading kernels (`wf_common`,
`wf_secondary`): tracks the strongest untraced caster (`keep_untraced`), blends the traced/untraced
ratio estimate (`ratio_estimate`), and computes the luminance visibility share (`visible_share`) for
the light-grid far field.
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.post.grading import color

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# "ratio": the untraced casters' visibility is FLOOR + (1 - FLOOR) x the traced ones' (luminance
# weighted). The traced casters are the strongest, usually the nearest and highest: when an object
# blocks them all (a desk, a rack) the far, low untraced ones mostly still reach the point, and
# the plain ratio (FLOOR 0) turned those points pitch black with the shadow edges of K lights.
BUDGET_REMAINDER_FLOOR: Final = 0.5


@wp.func(inline=True)
def ratio_estimate(
  # In:
  total: wp.vec3,
  casters: wp.vec3,
  traced: wp.vec3,
  lit_traced: wp.vec3,
) -> wp.vec3:
  """The remainder: the untraced casters take BUDGET_REMAINDER_FLOOR + (1 - FLOOR) x the
  traced ones' luminance-weighted visibility (never darker than FLOOR x their unshadowed light)."""
  weight = color.luminance(traced)
  ratio = wp.where(weight > 0.0, color.luminance(lit_traced) / wp.max(weight, 1.0e-30), 1.0)
  visible = wp.static(BUDGET_REMAINDER_FLOOR) + wp.static(1.0 - BUDGET_REMAINDER_FLOOR) * ratio
  return total - casters + lit_traced + (casters - traced) * visible


@wp.func(inline=True)
def keep_untraced(
  # In:
  li: int,
  y: float,
  c: wp.vec3,
  next_li: int,
  next_y: float,
  next_c: wp.vec3,
) -> tuple[int, float, wp.vec3]:
  """The strongest untraced caster `(next_li, next_y, next_c)` with caster `li` (luminance `y`,
  radiance `c`) offered."""
  if y > next_y:
    next_li = li
    next_y = y
    next_c = c
  return next_li, next_y, next_c


@wp.func
def visible_share(
  # In:
  shaded: wp.vec3,
  unshadowed: wp.vec3,
) -> float:
  """Luminance share of the evaluated lights' light that reaches the point (1 without any): the
  visibility an uncapped loop's light-grid far field takes, as the ratio estimator's untraced
  casters do."""
  y = color.luminance(unshadowed)
  return wp.where(y > 0.0, wp.clamp(color.luminance(shaded) / wp.max(y, 1.0e-30), 0.0, 1.0), 1.0)
