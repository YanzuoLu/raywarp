"""Closest-hit search and selection for the software traversals.

The smallest geometric distance sets the tie window. The reported hit can be farther than that
minimum when its identity takes precedence. Neither distance changes the ray's exclusive limit.
"""

from __future__ import annotations

from collections.abc import Callable

import warp as wp

from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit, Ray, SoftwareFields, no_hit
from raywarp.core.kernels.generic import compiled_out, device_generic, specialize
from raywarp.core.trace.accel.primitives import RAY_TOL_REL

wp.set_module_options({"enable_backward": False})


@wp.struct
class Nearest:
  """Geometric minimum, whether the winner needs revisiting, and its software face or edge key."""

  distance: float
  retry: bool
  element: int


@wp.func(inline=True)
def start_nearest(limit: float) -> Nearest:
  """An empty search bounded by `limit`."""
  nearest = Nearest()
  nearest.distance = limit
  return nearest


@wp.func(inline=True)
def search_bound(nearest: float, limit: float) -> float:
  """An exclusive bound with rounding room over the tie window (see OptiX `tie_cutoff`)."""
  return wp.min(limit, nearest * (1.0 + 3.0 * RAY_TOL_REL) + 2.0 * RAY_TOL_REL)


@wp.func(inline=True)
def in_nearest_window(distance: float, nearest: float) -> bool:
  """Whether a candidate at `distance` ties the true nearest candidate."""
  return wp.abs(distance - nearest) <= RAY_TOL_REL * wp.max(nearest, 1.0)


@wp.func(inline=True)
def takes_precedence(
  # Out:
  nearest: wp.ref[Nearest],
  # In:
  limit: float,
  best: float,
  distance: float,
  preferred: bool,
) -> bool:
  """Update the nearest distance and decide whether to keep the candidate in place of `best`.

  If the former nearest distance still ties but the winner does not, an earlier loser may now
  outrank the current candidate. A second walk at the final minimum can recover that loser.
  """
  if not (distance >= 0.0 and distance < limit):
    return False
  if distance < nearest.distance:
    previous = nearest.distance
    nearest.distance = distance
    if best == limit or not in_nearest_window(previous, distance):
      # No previous candidate can take part in the new window.
      nearest.retry = False
      return True
    if not in_nearest_window(best, distance):
      nearest.retry = True
      return True
  return in_nearest_window(distance, nearest.distance) and (best == limit or preferred)


@wp.func(inline=True)
def nearer_element(best: float, best_element: int, distance: float, element: int) -> bool:
  """Minimize the actual distance within a slot, using the original index for an exact tie."""
  return best < 0.0 or distance < best or (distance == best and element < best_element)


@wp.func(inline=True)
def consider_hit(
  # Out:
  nearest: wp.ref[Nearest],
  best: wp.ref[Hit],
  # In:
  hit: Hit,
  limit: float,
  element: int = -1,
):
  """Prioritize non-flex instances, then larger instance or flex ids within the nearest window.

  In the same slot the actual distance takes priority over the original face or edge id.
  """
  preferred = hit.instance_id > best.instance_id
  if hit.instance_id == best.instance_id:
    if hit.instance_id == wp.static(FLEX_HIT) and hit.mesh_id != best.mesh_id:
      preferred = hit.mesh_id > best.mesh_id
    else:
      preferred = nearer_element(best.dist, nearest.element, hit.dist, element)
  if takes_precedence(nearest, limit, best.dist, hit.dist, preferred):
    best = hit
    nearest.element = element


# Update one competition with the candidates from a set of planes or trees.
type ClosestWalk = Callable[[SoftwareFields, int, Ray, Nearest, Hit], tuple[Nearest, Hit]]


@specialize
def make_nearest_cast(walk: ClosestWalk, planes: ClosestWalk | None):
  """One closest query across planes and both scene trees, with a recheck only if needed."""
  has_planes = planes is not None
  visit_planes = planes if planes is not None else compiled_out

  @wp.func
  @device_generic
  def closest[G: SoftwareFields](geo: G, worldid: int, ray: Ray) -> Hit:
    """Select a hit before `ray.max_dist` without using a tie winner as the search distance."""
    nearest = start_nearest(ray.max_dist)
    best = no_hit(ray.max_dist)
    while True:
      if wp.static(has_planes):
        nearest, best = visit_planes(geo, worldid, ray, nearest, best)
      nearest, best = walk(geo, worldid, ray, nearest, best)
      if not nearest.retry:
        break
      # The next walk starts at the final minimum. Its window cannot shrink again.
      nearest.retry = False
    return best

  return closest
