"""The software scratch planner uses actual byte limits, not active queue counts."""

import pytest
import warp as wp

from raywarp.core.trace.optix.device.thin_programs import thin_shadow_batch_from
from raywarp.core.trace.optix.gi_rays import _GiScratch
from raywarp.core.trace.optix.legacy_scratch import ScratchLayout, ScratchTable, plan_legacy_scratch
from raywarp.core.trace.optix.thin_fast_software import _inline_block, _inline_scratch_plan


def test_complete_batches_use_aligned_capacity_and_keep_small_tails() -> None:
  layout = ScratchLayout("camera", "primary", 800, 800, (ScratchTable("samples", "root", 12),))
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=4700, available_bytes=None)
  assert p.roots == 256
  assert p.capacities == {"samples": 256}
  assert p.simultaneous_peak == 3072
  tail = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=2048, available_bytes=None)
  assert tail.roots == 170
  assert tail.simultaneous_peak == 2048


@pytest.mark.parametrize("width", [8, 4, 2, 1])
def test_single_root_selects_first_feasible_window(width: int) -> None:
  layout = ScratchLayout(
    "camera", "shadows", 4, 4,
    (ScratchTable("rays", "shadow", 256), ScratchTable("events", "root", 256, window_only=True)),
    shadows_per_root=27,
  )
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=128 << 20, available_bytes=256 * (1 + width))
  assert (p.roots, p.shadow_width, p.windows_per_launch) == (1, width, 1)
  assert p.shadow_rounds == (27 + width - 1) // width
  assert p.capacities == {"rays": width, "events": 1}


def test_joins_consecutive_windows_without_changing_the_root_width() -> None:
  layout = ScratchLayout("camera", "shadow", 1, 1, (ScratchTable("rays", "shadow", 256),), shadows_per_root=21)
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=4096, available_bytes=None)
  assert (p.roots, p.shadow_width, p.windows_per_launch, p.shadow_rounds) == (1, 8, 2, 2)
  assert p.capacities["rays"] == 16


def test_respects_the_hard_limit_for_a_single_root() -> None:
  layout = ScratchLayout("camera", "shadow", 64, 64, (ScratchTable("rays", "shadow", 40),), shadows_per_root=64)
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=128, available_bytes=256)
  assert (p.roots, p.shadow_width, p.arena_peak) == (1, 1, 256)
  with pytest.raises(ValueError, match="shadow: one root needs 256 bytes, 255 available"):
    plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=4096, available_bytes=255)


def test_area_preserves_complete_items_when_they_fit() -> None:
  layout = ScratchLayout(
    "area", "shadows", 7, 7, (ScratchTable("rays", "shadow", 256),), items_per_root=7, shadows_per_item=9
  )
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=18 * 256, available_bytes=None)
  assert (p.item_width, p.shadow_width, p.shadow_rounds) == (2, 18, 1)
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=8 * 256, available_bytes=None)
  assert (p.item_width, p.shadow_width, p.shadow_rounds) == (1, 8, 2)


def test_a_requested_width_cannot_exceed_the_lane_or_device_limit() -> None:
  rows = (ScratchTable("samples", "root", 16),)
  layout = ScratchLayout("camera", "primary", 80_000, 80_000, rows)
  p = plan_legacy_scratch(layout, lane_cap=65_536, arena_bytes=128 << 20, available_bytes=None)
  assert p.roots == 65_536
  invalid = ScratchLayout(
    "camera", "reflection", 1, 1, (ScratchTable("rows", "reflection", 4),), reflections_per_root=1 << 31
  )
  with pytest.raises(ValueError, match="device row and graph limits"):
    plan_legacy_scratch(invalid, lane_cap=65_536, arena_bytes=16 << 30, available_bytes=None)


def test_accounts_for_aliases_retained_capacity_and_graph_pages() -> None:
  layout = ScratchLayout(
    "camera", "shadows", 4, 4,
    (
      ScratchTable("first_use", "root", 64, retained=8, alias="arena", begin=0, end=1),
      ScratchTable("second_use", "root", 32, alias="arena", begin=1, end=2),
      ScratchTable("other_view", "root", 128, alias="arena", begin=1, end=2),
      ScratchTable("other_allocation", "fixed", 32, begin=0, end=2, outside_arena=True),
    ),
    graph_registers=2,
  )
  p = plan_legacy_scratch(layout, lane_cap=65536, arena_bytes=512, available_bytes=1024)
  assert p.roots == 4
  assert p.capacities["first_use"] == 8
  assert (p.arena_peak, p.simultaneous_peak) == (512, 1024)


def test_one_slot_area_view_does_not_enable_ordered_grid_or_optix_writes() -> None:
  gs = _GiScratch(wp.get_device("cpu"))
  normal = gs.sq
  area = gs.ensure_area(1, 1, 1, ordered=True)
  assert area.ordered == 1
  assert (area.first.shape[0], area.next.shape[0]) == (1, 1)
  assert gs.sq is normal and normal.ordered == 0
  assert area.weight.ptr != normal.weight.ptr
  gs.ensure(2, 3, need_probe=True)
  assert gs.sq.ordered == 0
  thin = thin_shadow_batch_from(gs.sq)
  assert thin.weight.ptr == gs.sq.weight.ptr
  assert not hasattr(thin, "ordered")
  assert gs.ensure_area(1, 1, 1, ordered=True) is area


def test_a_whole_request_that_fits_keeps_its_unaligned_tail_only_when_asked() -> None:
  layout = ScratchLayout("inline", "samples", 1000, 1000, (ScratchTable("samples", "root", 16),))
  assert plan_legacy_scratch(layout, lane_cap=1 << 20, arena_bytes=1 << 20, available_bytes=None).roots == 768
  assert plan_legacy_scratch(layout, lane_cap=1 << 20, arena_bytes=1 << 20, available_bytes=None, whole=True).roots == 1000
  # A partial width stays aligned.
  assert plan_legacy_scratch(layout, lane_cap=1 << 20, arena_bytes=900 * 16, available_bytes=None, whole=True).roots == 768


@pytest.mark.parametrize(
  ("total", "rows", "resolve", "widest", "chunk"),
  [
    # One sample per pixel at 1280x720 and 640x480: plain reflections fit whole; nine and five
    # glass rows per root are byte-bound and split into the fewest equal blocks.
    (921_600, 1, False, 921_600, 921_600),
    (307_200, 9, True, 151_808, 102_400),
    (921_600, 5, True, 268_288, 230_400),
  ],
)
def test_inline_blocks_are_as_few_then_as_narrow_as_the_bytes_allow(
  total: int, rows: int, resolve: bool, widest: int, chunk: int
) -> None:
  plan = _inline_scratch_plan(total, 1, rows, resolve=resolve, coat=False, panels=False, available=None)
  assert plan.roots == widest
  assert plan.arena_peak <= 128 << 20
  assert _inline_block(total, 1, 32, plan.roots) == (chunk, 0)


def test_inline_block_keeps_partial_groups_and_pixels() -> None:
  # Nine samples a pixel, one camera: groups of 288 samples, blocks of lcm(288, 256) = 2304.
  assert _inline_block(9000, 9, 288, 9000) == (9000, 0)
  assert _inline_block(9000, 9, 288, 5000) == (4608, 0)
  assert _inline_block(9000, 9, 288, 2000) == (1728, 0)
  # Below one group the samples run linearly in whole pixels.
  assert _inline_block(9000, 9, 288, 100) == (99, 1)
