"""The bounded shadow batch of the transport (`kernels/wf_common.BoundedShadowBatch`): each lane's
emissions numbered in order, its current window's written to its own slots with their exact
direction and light row, the side effects taken in its first window only."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.kernels import wf_common as c

DEVICE = "cpu"


@wp.kernel
def _emit(sq: c.BoundedShadowBatch, bq: c.BudgetQueue, count: int, rows: wp.array1d[wp.int32]):
  """Lane `tid` emits `count` shadow rays (light row 100 + k, direction along x tilted by k) and
  asks for a budget row."""
  lane = wp.tid()
  b = sq
  b.lane = lane
  for k in range(count):
    d = wp.normalize(wp.vec3(1.0, float(k) * 0.01, 0.0))
    c._push_shadow_ray_li_bounded(b, rows, wp.vec3(0.0), d, 1.0, wp.vec3(float(k)), 0, 0, lane, 100 + k)
  rows[lane] = c._alloc_budget_row_bounded(b, bq)
  c._add_direct_radiance_bounded(b, lane, wp.vec3(1.0), 0)


class _Pool:
  """A word pool holding `lanes` event rows from word 3 and their slots' extras after them (the
  words before, between and after stay untouched)."""

  def __init__(self, lanes: int, width: int) -> None:
    self.lanes, self.width = lanes, width
    self.ev_base = 3
    self.extra_base = self.ev_base + c.EVENT_COLUMNS * lanes + 2
    self.words = wp.zeros(self.extra_base + c.SLOT_WORDS * lanes * width + 5, dtype=wp.int32, device=DEVICE)

  def batch(self) -> c.BoundedShadowBatch:
    n = self.lanes * self.width
    sq = c.BoundedShadowBatch()
    sq.ray0 = wp.zeros(n, dtype=wp.vec4, device=DEVICE)
    sq.weight = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
    sq.meta = wp.zeros(n, dtype=wp.vec3i, device=DEVICE)
    sq.accum_hdr = wp.zeros(self.lanes, dtype=wp.vec3, device=DEVICE)
    sq.soft_pix_dst = wp.zeros(0, dtype=wp.int32, device=DEVICE)
    sq.budget_vis = wp.ones(2 * self.lanes, dtype=wp.vec3, device=DEVICE)
    sq.words, sq.reals = self.words, self.words.view(wp.float32)
    sq.ev_base, sq.extra_base = self.ev_base, self.extra_base
    sq.lanes, sq.width = self.lanes, self.width
    return sq

  def events(self) -> np.ndarray:
    """(lanes, EVENT_COLUMNS)."""
    w = self.words.numpy()
    return w[self.ev_base : self.ev_base + c.EVENT_COLUMNS * self.lanes].reshape(c.EVENT_COLUMNS, self.lanes).T

  def set_events(self, ev: np.ndarray) -> None:
    w = self.words.numpy()
    w[self.ev_base : self.ev_base + c.EVENT_COLUMNS * self.lanes] = ev.T.ravel()
    self.words.assign(w)

  def extras(self) -> tuple[np.ndarray, np.ndarray]:
    """(lanes, width, 3) directions and (lanes, width) light rows."""
    w = self.words.numpy()[self.extra_base : self.extra_base + c.SLOT_WORDS * self.lanes * self.width]
    w = w.reshape(self.lanes, self.width, c.SLOT_WORDS)
    return w[..., :3].view(np.float32), w[..., c.SLOT_LI]

  def untouched(self) -> bool:
    w = self.words.numpy()
    gap = w[self.ev_base + c.EVENT_COLUMNS * self.lanes : self.extra_base]
    return not w[: self.ev_base].any() and not gap.any() and not w[-5:].any()


def _budget(rows: int) -> c.BudgetQueue:
  bq = c.BudgetQueue()
  bq.count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
  bq.capacity = rows
  return bq


def test_windows_number_emissions_and_take_side_effects_once():
  """11 emissions in windows of 4: the first window fills slots 0..3 and counts 11, takes the lane's
  own budget row (marked taken, its traced visibility cleared) and the immediate light; the window
  from 8 fills 3 slots with the same rays as a single pass would, keeps the row and its visibility
  and adds no light."""
  lanes, width, count = 2, 4, 11
  pool, bq = _Pool(lanes, width), _budget(8)
  sq = pool.batch()
  rows = wp.zeros(lanes, dtype=wp.int32, device=DEVICE)
  wp.launch(_emit, dim=lanes, inputs=[sq, bq, count, rows], device=DEVICE)
  ev = pool.events()
  assert ev[:, c.EV_TOTAL].tolist() == [count] * lanes
  assert ev[:, c.EV_VALID].tolist() == [width] * lanes
  _, li = pool.extras()
  assert li.tolist() == [[100, 101, 102, 103]] * lanes
  first_rows = rows.numpy().copy()
  assert first_rows.tolist() == [0, 1]
  assert ev[:, c.EV_BUDGET].tolist() == [1] * lanes
  np.testing.assert_array_equal(sq.budget_vis.numpy(), 0.0)
  np.testing.assert_allclose(sq.accum_hdr.numpy(), 1.0)
  sq.budget_vis.fill_(1.0)

  ev = ev.copy()
  ev[:, c.EV_BASE] = 8
  ev[:, c.EV_TOTAL] = 0
  ev[:, c.EV_VALID] = 0
  pool.set_events(ev)
  wp.launch(_emit, dim=lanes, inputs=[sq, bq, count, rows], device=DEVICE)
  ev = pool.events()
  assert ev[:, c.EV_VALID].tolist() == [3] * lanes
  d, li = pool.extras()
  assert li[:, :3].tolist() == [[108, 109, 110]] * lanes
  weight = sq.weight.numpy().reshape(lanes, width, 3)
  np.testing.assert_allclose(weight[:, :3, 0], [[8.0, 9.0, 10.0]] * lanes)
  expect = np.array([1.0, 0.08, 0.0]) / np.linalg.norm([1.0, 0.08, 0.0])
  np.testing.assert_allclose(d[0, 0], expect, rtol=1e-6)
  assert rows.numpy().tolist() == first_rows.tolist()
  assert ev[:, c.EV_BUDGET].tolist() == [1] * lanes
  np.testing.assert_array_equal(sq.budget_vis.numpy(), 1.0)
  np.testing.assert_allclose(sq.accum_hdr.numpy(), 1.0)
  assert pool.untouched()
