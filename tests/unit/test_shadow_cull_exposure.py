"""The inline rich tier's shadow-ray culling is relative to the displayed exposure (B2: under
automatic exposure it used the world's reference exposure, culled the sun's shadows of a scene in
physical units and metered ~1.8 EV darker than the Wavefront tier)."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.kernels import ambient
from raywarp.core.kernels.abi.structs import EnvironmentArrays
from raywarp.core.shade.shadows import budget as shadow_budget

CPU = wp.get_device("cpu")
# The reference exposure of a scene in physical units (EV100 ~14.7) and the metered one (EV ~2).
REFERENCE = 3.125e-5
METERED = 0.24


@wp.kernel
def _culled(
  # In:
  env: EnvironmentArrays,
  c: wp.array1d[wp.vec3],
  # Out:
  out: wp.array1d[wp.int32],
):
  i = wp.tid()
  if shadow_budget.imperceptible(c[i], ambient.display_exposure(env, 0)):
    out[i] = 1


def _cull(view: list[float], c: list[tuple[float, float, float]]) -> list[int]:
  env = EnvironmentArrays()
  env.exposure = wp.array([REFERENCE], dtype=float, device=CPU)
  env.view_exposure = wp.array(view, dtype=float, device=CPU)
  out = wp.zeros(len(c), dtype=wp.int32, device=CPU)
  wp.launch(_culled, dim=len(c), inputs=[env, wp.array(c, dtype=wp.vec3, device=CPU)], outputs=[out], device=CPU)
  return out.numpy().tolist()


SUN = (2.0, 1.8, 1.5)  # a sunlit surface's unshadowed light in physical units
DIM = (1.0e-4, 1.0e-4, 1.0e-4)  # a far dim light, invisible at the metered exposure


def test_auto_exposure_culls_against_the_metered_exposure() -> None:
  # The sun's shadow ray is traced (at the reference exposure it showed below the threshold).
  assert float(np.dot(SUN, (0.2126, 0.7152, 0.0722))) * REFERENCE < shadow_budget.CULL_DISPLAY_LUMINANCE
  assert _cull([METERED], [SUN, DIM]) == [0, 1]


def test_unmetered_world_culls_nothing() -> None:
  # Before the first metering (view exposure 0) every shadow ray is traced: the metered frame
  # sees the shadows.
  assert _cull([0.0], [SUN, DIM]) == [0, 0]


def test_manual_exposure_culls_against_the_world_exposure() -> None:
  env_less: list[float] = []  # no automatic exposure: an empty view-exposure table
  assert _cull(env_less, [SUN, (1.0, 1.0, 1.0)]) == [1, 1]
  assert _cull(env_less, [(10.0, 10.0, 10.0)]) == [0]
