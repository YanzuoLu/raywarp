"""Capacity planning for the software camera, reflection, and area queues."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Final, Literal

DEFAULT_LEGACY_LANES: Final = 65_536
DEFAULT_LEGACY_ARENA_BYTES: Final = 128 << 20
_WORK_ALIGN: Final = 256
# The most rows (and threads of one launch) a device table indexes with a signed 32-bit integer.
MAX_DEVICE_ROWS: Final = (1 << 31) - 1
_MAX_GRAPH_BYTES: Final = 32 << 20

type Axis = Literal[
  "fixed", "root", "pixel", "world_pixels", "reflection", "budget", "budget_route", "producer", "item", "shadow"
]


@dataclass(frozen=True, slots=True)
class ScratchTable:
  """One allocation, or one view of storage shared with other tables.

  `scale` multiplies the axis extent (for example two budget visibility rows per budget item).
  An allocation is live over `[begin, end)`. Use the *allocation's* lifetime, not the span of a
  kernel that happens to use it. Aliases name the same storage, not just allocations of equal size.
  """

  name: str
  axis: Axis
  stride: int
  scale: int = 1
  minimum: int = 0
  retained: int = 0
  align: int = _WORK_ALIGN
  begin: int = 0
  end: int = 1
  alias: str | None = None
  window_only: bool = False
  ray_window_only: bool = False
  outside_arena: bool = False


def soa_tables(
  prefix: str, axis: Axis, columns: dict[str, int], *, scale: int = 1, minimum: int = 0, window_only: bool = False,
  ray_window_only: bool = False,
) -> tuple[ScratchTable, ...]:
  """Describe individually aligned columns of a structure-of-arrays allocation."""
  return tuple(
    ScratchTable(f"{prefix}.{name}", axis, stride, scale=scale, minimum=minimum, window_only=window_only,
                 ray_window_only=ray_window_only)
    for name, stride in columns.items()
  )


@dataclass(frozen=True, slots=True)
class ScratchLayout:
  """Construction-time bounds and simultaneous tables for one path and frame shape.

  `shadows_per_root` is the worst simultaneously live batch (not the sum of successive layers).
  `producers_per_root` sizes its independent chain heads, whether they target HDR, a budget
  item, or a pixel AOV. Area batches instead specify `items_per_root` and `shadows_per_item`.
  """

  path: str
  phase: str
  remaining: int
  requested: int
  tables: tuple[ScratchTable, ...]
  samples_per_pixel: int = 1
  pixels_per_world: int = 0
  reflections_per_root: int = 0
  budgets_per_root: int = 0
  producers_per_root: int = 0
  center_producer: bool = False
  shadows_per_root: int = 0
  items_per_root: int = 0
  shadows_per_item: int = 0
  graph_registers: int = 0


@dataclass(frozen=True, slots=True)
class ScratchPlan:
  """Root width, ordered window shape, and physical allocation/peak sizes in bytes."""

  roots: int
  shadow_width: int
  windows_per_launch: int
  shadow_rounds: int
  item_width: int
  capacities: dict[str, int]
  table_bytes: dict[str, int]
  arena_peak: int
  simultaneous_peak: int


def _ceil_div(x: int, y: int) -> int:
  return (x + y - 1) // y


def _max_fitting(high: int, fits: Callable[[int], bool]) -> int:
  """Largest feasible integer in [1, high], or zero when the first does not fit."""
  low = 0
  while low < high:
    mid = (low + high + 1) // 2
    if fits(mid):
      low = mid
    else:
      high = mid - 1
  return low


def plan_legacy_scratch(  # noqa: C901 (whole batch, whole items, then ordered windows)
  layout: ScratchLayout, *, lane_cap: int, arena_bytes: int, available_bytes: int | None, whole: bool = False
) -> ScratchPlan:
  """Plan a whole batch first, then ordered shadow windows if one root cannot fit.

  `arena_bytes` is a work-area target; `available_bytes` is a hard process remainder (None
  leaves it unconstrained). A single root's minimal working set may exceed the soft target.
  A partial width is aligned down to 256 roots; with `whole`, a width covering every remaining
  root is kept as it is (no extra block for an unaligned tail).
  All arithmetic is wide on the host; device counts and indices remain signed 32-bit.
  """
  max_width = min(layout.remaining, layout.requested, lane_cap)
  if max_width <= 0:
    return ScratchPlan(0, 0, 0, 0, 0, {}, {}, 0, 0)
  if available_bytes is not None and available_bytes < 0:
    raise ValueError("available bytes must be nonnegative")

  times = {t.begin for t in layout.tables} | {t.end for t in layout.tables}
  tables_by_time = [[t for t in layout.tables if t.begin <= time < t.end] for time in sorted(times)]
  items_total = layout.items_per_root
  area = items_total > 0
  full_upper = items_total * layout.shadows_per_item if area else layout.shadows_per_root

  def measure(q: int, w: int, g: int, items: int, resumable: bool) -> ScratchPlan:
    upper = layout.shadows_per_item * items if area else full_upper
    shadow_rows = min(upper, w * g)
    graph_bytes = 32 * q * layout.graph_registers
    pixels = _ceil_div(q, layout.samples_per_pixel)
    world_pixels = layout.pixels_per_world * max(1, pixels // max(layout.pixels_per_world, 1))
    extents: dict[Axis, int] = {
      "fixed": 1,
      "root": q,
      "pixel": pixels,
      "world_pixels": world_pixels,
      "reflection": q * layout.reflections_per_root,
      "budget": q * layout.budgets_per_root,
      "budget_route": q * 2 * layout.budgets_per_root,
      "producer": max(q * layout.producers_per_root, q + pixels if layout.center_producer else 0),
      "item": q * items,
      "shadow": q * shadow_rows,
    }
    caps: dict[str, int] = {}
    sizes: dict[str, int] = {}
    for t in layout.tables:
      if (not t.window_only or resumable) and (not t.ray_window_only or shadow_rows < upper):
        cap = max(t.minimum, t.retained, extents[t.axis] * t.scale)
        caps[t.name] = cap
        sizes[t.name] = _ceil_div(cap * t.stride, t.align) * t.align
    arena_peak = 0
    peak = graph_bytes
    for simultaneous in tables_by_time:
      shared: dict[tuple[bool, str], int] = {}
      for t in simultaneous:
        k = (t.outside_arena, t.alias or t.name)
        shared[k] = max(shared.get(k, 0), sizes.get(t.name, 0))
      arena_peak = max(arena_peak, sum(v for (external, _), v in shared.items() if not external))
      peak = max(peak, graph_bytes + sum(shared.values()))
    return ScratchPlan(q, w, g, _ceil_div(upper, shadow_rows) if shadow_rows else 0, items, caps, sizes, arena_peak, peak)

  def admissible(plan: ScratchPlan, *, soft: bool = True) -> bool:
    return (
      (not soft or plan.arena_peak <= arena_bytes)
      and (available_bytes is None or plan.simultaneous_peak <= available_bytes)
      and 32 * plan.roots * layout.graph_registers <= _MAX_GRAPH_BYTES
      and max(plan.capacities.values(), default=0) <= MAX_DEVICE_ROWS
    )

  def pick_width(w: int, g: int, items: int, resumable: bool) -> int:
    q = _max_fitting(max_width, lambda q: admissible(measure(q, w, g, items, resumable)))
    if q >= _WORK_ALIGN and not (whole and q >= layout.remaining):
      q -= q % _WORK_ALIGN
    return q

  q = pick_width(full_upper, int(full_upper > 0), items_total, False)
  if q:
    return measure(q, full_upper, int(full_upper > 0), items_total, False)

  # Keep whole area items before splitting a single item's shadow samples.
  if area and items_total > 1:
    items = _max_fitting(
      items_total - 1,
      lambda n: admissible(measure(1, n * layout.shadows_per_item, 1, n, True)),
    )
    if items:
      w = items * layout.shadows_per_item
      return measure(pick_width(w, 1, items, True), w, 1, items, True)

  items = int(area)
  upper = layout.shadows_per_item if area else full_upper
  for width in (8, 4, 2, 1):
    if not upper or width >= upper:
      continue
    q = pick_width(width, 1, items, True)
    if q:
      groups = _max_fitting(_ceil_div(upper, width), lambda g, q=q, w=width: admissible(measure(q, w, g, items, True)))
      return measure(q, width, groups, items, True)

  # The one-root soft exception retains the smallest feasible working set, never a hard overrun.
  full = measure(1, full_upper, int(full_upper > 0), items_total, False)
  minimum = measure(1, int(upper > 0), int(upper > 0), items, True)
  soft_exceptions = [full, minimum]
  if area:
    soft_exceptions.append(measure(1, upper, 1, 1, True))
  candidate = min(soft_exceptions, key=lambda p: (not admissible(p, soft=False), p.simultaneous_peak))
  if admissible(candidate, soft=False):
    return candidate
  available = available_bytes if available_bytes is not None else arena_bytes
  raise ValueError(
    f"{layout.path} {layout.phase}: one root needs {candidate.simultaneous_peak} bytes, "
    f"{available} available (device row and graph limits also apply)"
  )
