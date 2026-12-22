"""The transport pool (`kernels/transport.py`): the bytes of a lane and the lanes of a block against
the worked examples of the design, the pending parents and the stable compaction of the queue; the
order a medium point draws lights in."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import LightType
from raywarp.core.kernels import medium, transport
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.trace.optix import transport_run

MIB = 1 << 20


@pytest.mark.parametrize(
  ("shells", "depth", "lanes"),
  [(12, 0, 65536), (12, 4, 27648), (12, 8, 17152), (1, 4, 50176)],
)
def test_pool_lanes_match_the_worked_examples(shells: int, depth: int, lanes: int):
  """A = 1 MiB, B = 64 MiB, W = 8, no other limit."""
  assert transport.lane_bytes(shells, depth, 8) == 384 + 32 * shells + depth * (176 + 16 * shells) + 128
  assert transport.pool_lanes(64 * MIB, MIB, shells, depth, 8) == lanes


def test_pool_lanes_take_the_tightest_limit():
  """The graphs' scratch, the backend's width and the joint memory each bound Q; below 256 lanes
  the count is not aligned."""
  assert transport.pool_lanes(64 * MIB, MIB, 1, 0, 8, graph_registers=64) == (32 * MIB) // (32 * 64)
  assert transport.pool_lanes(64 * MIB, MIB, 1, 0, 8, backend=1000) == 768
  b = transport.lane_bytes(1, 0, 8)
  assert transport.pool_lanes(64 * MIB, MIB, 1, 0, 8, joint=(MIB + 100 * (b + 64), 64)) == 100
  assert transport.pool_lanes(64 * MIB, MIB, 1, 0, 8, graph_registers=2, joint=(MIB + 100 * (b + 32 * 2), 0)) == 100
  assert transport.pool_lanes(MIB + 255 * b, MIB, 1, 0, 8) == 255


def test_fit_pool_narrows_the_window_then_the_depth():
  """A budget too small for one lane with W = 8 narrows the window first; one too small with
  W = 1 keeps the deepest pending stack that fits; nothing fits: MemoryError."""
  b1 = transport.lane_bytes(2, 4, 1)
  shape = transport.fit_pool(b1, 0, 2, 4, 8)
  assert (shape.lanes, shape.depth, shape.width) == (1, 4, 1)
  shape = transport.fit_pool(transport.lane_bytes(2, 4, 4), 0, 2, 4, 8)
  assert (shape.depth, shape.width) == (4, 4)
  shape = transport.fit_pool(transport.lane_bytes(2, 2, 1), 0, 2, 8, 8)
  assert (shape.lanes, shape.depth, shape.width) == (1, 2, 1)
  with pytest.raises(MemoryError, match="bytes"):
    transport.fit_pool(transport.lane_bytes(2, 0, 1) - 1, 0, 2, 4, 8)


DEVICE = "cpu"


def _pool(lanes: int, shells: int, depth: int, width: int) -> tuple[wp.array, wp.array]:
  words = wp.zeros(transport.pool_words(lanes, shells, depth, width), dtype=wp.int32, device=DEVICE)
  ctl = np.zeros(transport.CTL_WORDS, np.int32)
  ctl[[transport.CTL_LANES, transport.CTL_DEPTH, transport.CTL_WIDTH, transport.CTL_SLOTS]] = lanes, depth, width, shells
  return words, wp.array(ctl, dtype=wp.int32, device=DEVICE)


@wp.kernel
def _fill(words: wp.array1d[wp.int32], reals: wp.array1d[wp.float32], ctl: wp.array1d[wp.int32]):
  """Input slot i: lane i, origin x = i, stack size 2 with entries (10 i + k, k, -1, 1.5 + k); the
  lane's hit words 100 i + k."""
  i = wp.tid()
  lay = transport.layout_of(words, reals, ctl)
  transport.set_i(lay, lay.in_base, transport.S_LANE, i, i)
  transport.set_v(lay, lay.in_base, transport.S_ORIGIN, i, wp.vec3(float(i), 1.0, 2.0))
  transport.set_i(lay, lay.in_base, transport.S_STACK, i, 2)
  st = transport.lane_stack(lay)
  for k in range(2):
    e = st.base + medium.ENTRY_WORDS * (k * lay.q + i)
    words[e] = 10 * i + k
    words[e + 1] = k
    words[e + 2] = -1
    reals[e + 3] = 1.5 + float(k)
  for k in range(4):
    transport.set_i(lay, lay.event_base, transport.EV_HIT + k, i, 100 * i + k)


@wp.kernel
def _push_clobber_pop(
  words: wp.array1d[wp.int32], reals: wp.array1d[wp.float32], ctl: wp.array1d[wp.int32], ok: wp.array1d[wp.int32]
):
  """Pushes slot i at depth 1, overwrites its state, hit and stack, pops it into the output."""
  i = wp.tid()
  lay = transport.layout_of(words, reals, ctl)
  ok[i] = wp.where(transport.push_parent(lay, i, i, 1, transport.PHASE_NEXT, 3), 1, 0)
  ok[i + lay.q] = wp.where(transport.push_parent(lay, i, i, lay.d, transport.PHASE_NEXT, 3), 1, 0)
  transport.set_v(lay, lay.in_base, transport.S_ORIGIN, i, wp.vec3(-1.0))
  transport.set_i(lay, lay.in_base, transport.S_STACK, i, 0)
  st = transport.lane_stack(lay)
  words[st.base + medium.ENTRY_WORDS * i] = -7
  transport.set_i(lay, lay.event_base, transport.EV_HIT, i, -9)
  phase = transport.pop_parent(lay, i, 1, lay.out_base, i)
  ok[i + 2 * lay.q] = phase


def test_parents_restore_state_hit_and_stack():
  """A pushed parent comes back with its state (float bits included), hit and stack; a depth past
  D refuses the push."""
  lanes, shells, depth = 3, 2, 2
  words, ctl = _pool(lanes, shells, depth, 8)
  reals = words.view(wp.float32)
  wp.launch(_fill, dim=lanes, inputs=[words, reals, ctl], device=DEVICE)
  ok = wp.zeros(3 * lanes, dtype=wp.int32, device=DEVICE)
  wp.launch(_push_clobber_pop, dim=lanes, inputs=[words, reals, ctl, ok], device=DEVICE)
  res = ok.numpy()
  assert res[:lanes].tolist() == [1] * lanes
  assert res[lanes : 2 * lanes].tolist() == [0] * lanes
  assert res[2 * lanes :].tolist() == [transport.PHASE_NEXT] * lanes
  w = words.numpy()
  r = w.view(np.float32)
  q = lanes
  out = 32 * q
  for i in range(lanes):
    assert r[out + transport.S_ORIGIN * q + i] == float(i)
    assert w[out + transport.S_LANE * q + i] == i
    assert w[out + transport.S_STACK * q + i] == 2
  ev = 2 * 32 * q + transport.ROOT_WORDS * q
  stack = ev + transport.EVENT_WORDS * q
  for i in range(lanes):
    assert [w[ev + (transport.EV_HIT + k) * q + i] for k in range(4)] == [100 * i + k for k in range(4)]
    e0 = stack + 4 * i
    e1 = stack + 4 * (q + i)
    assert w[e0 : e0 + 3].tolist() == [10 * i, 0, -1] and r[e0 + 3] == 1.5
    assert w[e1 : e1 + 3].tolist() == [10 * i + 1, 1, -1] and r[e1 + 3] == 2.5


@wp.kernel
def _outputs(words: wp.array1d[wp.int32], reals: wp.array1d[wp.float32], ctl: wp.array1d[wp.int32], live: wp.array1d[wp.int32]):
  """Output slot i: lane 7 i (its sample 100 + i) when live[i], else lane -1."""
  i = wp.tid()
  lay = transport.layout_of(words, reals, ctl)
  transport.set_i(lay, lay.out_base, transport.S_LANE, i, wp.where(live[i] != 0, 7 * i, -1))
  transport.set_i(lay, lay.out_base, transport.S_SAMPLE, i, 100 + i)


def _pattern(name: str, n: int) -> np.ndarray:
  """Live output slots of a compaction case: none, all, every other one, a sparse random tenth."""
  if name == "zeros":
    return np.zeros(n, np.int32)
  if name == "ones":
    return np.ones(n, np.int32)
  if name == "alternate":
    return (np.arange(n) % 2).astype(np.int32)
  return (np.random.default_rng(n).random(n) < 0.1).astype(np.int32)


@pytest.mark.parametrize("pattern", ["zeros", "ones", "alternate", "sparse"])
@pytest.mark.parametrize("n", [0, 1, 255, 256, 257, 65535, 65536])
def test_compaction_is_stable(n: int, pattern: str):
  """The live outputs of the active slots move, in slot order, to the first input slots: the
  queue, its lanes and its count against NumPy's flatnonzero; the slots past the active ones hold
  live-looking states (poison) that stay out."""
  lanes = max(n, 1)
  words, ctl = _pool(lanes, 1, 0, 1)
  live_np = np.zeros(lanes, np.int32)
  live_np[:n] = _pattern(pattern, n)
  active = n - n // 7
  live_np[active:] = 1
  _set(ctl, transport.CTL_ACTIVE, active)
  reals = words.view(wp.float32)
  wp.launch(_outputs, dim=lanes, inputs=[words, reals, ctl, wp.array(live_np, device=DEVICE)], device=DEVICE)
  compact = transport_run.LaneCompaction(n, wp.get_device(DEVICE))
  compact(words, reals, ctl)
  kept = np.flatnonzero(live_np[:active])
  count = int(ctl.numpy()[transport.CTL_ACTIVE])
  assert count == len(kept)
  np.testing.assert_array_equal(np.flatnonzero(compact.flags.numpy()), kept)
  w = words.numpy()
  np.testing.assert_array_equal(w[transport.S_LANE * lanes : transport.S_LANE * lanes + count], 7 * kept)
  np.testing.assert_array_equal(w[transport.S_SAMPLE * lanes : transport.S_SAMPLE * lanes + count], 100 + kept)


def test_compaction_keeps_its_slots_for_a_smaller_block():
  """A block re-run with a doubled D has fewer lanes in the same pool: the compaction keeps its n
  slots, and those past the block's Q, live in the last pass, count as none."""
  n, q = 1000, 300
  words, ctl = _pool(n, 1, 0, 1)
  reals = words.view(wp.float32)
  compact = transport_run.LaneCompaction(n, wp.get_device(DEVICE))
  _set(ctl, transport.CTL_ACTIVE, n)
  wp.launch(_outputs, dim=n, inputs=[words, reals, ctl, wp.ones(n, dtype=wp.int32, device=DEVICE)], device=DEVICE)
  compact(words, reals, ctl)
  assert int(ctl.numpy()[transport.CTL_ACTIVE]) == n
  slots = (compact.flags.ptr, compact.index.ptr)
  c = ctl.numpy()
  c[transport.CTL_LANES], c[transport.CTL_DEPTH], c[transport.CTL_ACTIVE] = q, 4, q
  ctl.assign(c)
  wp.launch(_outputs, dim=q, inputs=[words, reals, ctl, wp.ones(q, dtype=wp.int32, device=DEVICE)], device=DEVICE)
  compact(words, reals, ctl)
  assert (compact.flags.ptr, compact.index.ptr) == slots
  assert int(ctl.numpy()[transport.CTL_ACTIVE]) == q
  np.testing.assert_array_equal(np.flatnonzero(compact.flags.numpy()), np.arange(q))


def test_compaction_replays_from_a_graph_without_allocating():
  """Recorded with the device's memory pool off (an allocation inside the capture raises) and
  replayed three times: each replay compacts as an eager call does."""
  dev = wp.get_device(DEVICE)
  if not dev.is_cuda:
    pytest.skip("graph capture needs a CUDA device")
  n = 4096
  words, ctl = _pool(n, 1, 0, 1)
  reals = words.view(wp.float32)
  live_np = _pattern("sparse", n)
  live = wp.array(live_np, device=dev)
  compact = transport_run.LaneCompaction(n, dev)
  _set(ctl, transport.CTL_ACTIVE, n)
  wp.launch(_outputs, dim=n, inputs=[words, reals, ctl, live], device=dev)
  compact(words, reals, ctl)
  pooled = wp.is_mempool_enabled(dev)
  wp.set_mempool_enabled(dev, False)
  try:
    with wp.ScopedCapture(device=dev, force_module_load=False) as capture:
      wp.launch(_outputs, dim=n, inputs=[words, reals, ctl, live], device=dev)
      compact(words, reals, ctl)
  finally:
    wp.set_mempool_enabled(dev, pooled)
  kept = np.flatnonzero(live_np)
  for _ in range(3):
    _set(ctl, transport.CTL_ACTIVE, n)
    words.fill_(0)
    wp.capture_launch(capture.graph)
    assert int(ctl.numpy()[transport.CTL_ACTIVE]) == len(kept)
    w = words.numpy()
    np.testing.assert_array_equal(w[transport.S_LANE * n : transport.S_LANE * n + len(kept)], 7 * kept)


def _ladder_ctl() -> tuple[list[transport.PoolShape], wp.array]:
  shapes = transport.ladder(64 * MIB, MIB, 2, 4, 8, backend=256)
  return shapes, wp.array(transport.control_words(shapes, 2), dtype=wp.int32, device=DEVICE)


def _advance(ctl: wp.array, error: wp.array, start: int) -> np.ndarray:
  wp.launch(transport.advance_block, dim=1, inputs=[error, start], outputs=[ctl], device=DEVICE)
  return ctl.numpy()


def _set(ctl: wp.array, word: int, value: int) -> None:
  c = ctl.numpy()
  c[word] = value
  ctl.assign(c)


def test_ladder_doubles_the_depth_in_the_same_pool():
  """Each next shape doubles D with fewer lanes; the ladder ends where one lane holds no deeper
  stack."""
  shapes = transport.ladder(64 * MIB, MIB, 2, 4, 8)
  assert [s.depth for s in shapes[:3]] == [4, 8, 16]
  assert all(a.lanes >= b.lanes for a, b in itertools.pairwise(shapes))
  assert all(transport.pool_words(s.lanes, 2, s.depth, s.width) * 4 <= 63 * MIB for s in shapes)
  small = transport.ladder(transport.lane_bytes(2, 8, 8), 0, 2, 4, 8)
  assert [(s.lanes, s.depth) for s in small] == [(1, 4), (1, 8)]


def test_blocks_advance_through_the_chunk():
  """Blocks of Q roots cover the chunk; the loop ends after the last without an empty pass."""
  shapes, ctl = _ladder_ctl()
  error = wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=DEVICE)
  q = shapes[0].lanes
  assert q == 256
  wp.launch(transport.begin_chunk, dim=1, inputs=[600], outputs=[ctl], device=DEVICE)
  starts = []
  for _ in range(3):
    c = _advance(ctl, error, 1)
    assert c[transport.CTL_INIT] == 1 and c[transport.CTL_RUN] == 1
    starts.append((int(c[transport.CTL_START]), int(c[transport.CTL_ROOTS])))
    assert c[transport.CTL_ACTIVE] == c[transport.CTL_ROOTS]
    c = _advance(ctl, error, 0)
    assert c[transport.CTL_RUN] == 1
    _set(ctl, transport.CTL_ACTIVE, 0)
    if len(starts) < 3:
      assert _advance(ctl, error, 0)[transport.CTL_RUN] == 1
  assert starts == [(0, 256), (256, 256), (512, 88)]
  assert _advance(ctl, error, 0)[transport.CTL_RUN] == 0
  c = _advance(ctl, error, 1)
  assert c[transport.CTL_RUN] == 0 and c[transport.CTL_INIT] == 0


def test_an_overflowing_block_runs_again_deeper():
  """A block whose tree needed more than D parents starts again from its first root in the next
  shape; the next chunk keeps it. A reported failure ends the loop."""
  shapes, ctl = _ladder_ctl()
  error = wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=DEVICE)
  wp.launch(transport.begin_chunk, dim=1, inputs=[600], outputs=[ctl], device=DEVICE)
  _advance(ctl, error, 1)
  _set(ctl, transport.CTL_ACTIVE, 0)
  _advance(ctl, error, 1)
  _set(ctl, transport.CTL_OVERFLOW, 5)
  assert _advance(ctl, error, 0)[transport.CTL_RUN] == 1
  c = _advance(ctl, error, 1)
  assert c[transport.CTL_STEP] == 1 and c[transport.CTL_INIT] == 1 and c[transport.CTL_OVERFLOW] == 0
  assert c[transport.CTL_START] == 256
  assert (c[transport.CTL_LANES], c[transport.CTL_DEPTH], c[transport.CTL_WIDTH]) == tuple(
    getattr(shapes[1], f) for f in ("lanes", "depth", "width")
  )
  assert c[transport.CTL_ROOTS] == min(shapes[1].lanes, 600 - 256)
  wp.launch(transport.begin_chunk, dim=1, inputs=[10], outputs=[ctl], device=DEVICE)
  c = _advance(ctl, error, 1)
  assert c[transport.CTL_STEP] == 1 and c[transport.CTL_START] == 0 and c[transport.CTL_ROOTS] == 10
  error.assign(np.array([medium.ERROR_PATH_EVENTS, 0, 0, 0, 0, 0, 0, 0], np.int32))
  assert _advance(ctl, error, 1)[transport.CTL_RUN] == 0


@wp.kernel
def _light_rows(extras: wp.array1d[bvh_lib.LightExtras], out: wp.array1d[wp.int32]):
  slot = wp.tid()
  out[slot] = transport.light_row(extras, slot)


@pytest.mark.parametrize("tree", [False, True], ids=["rows", "tree"])
def test_light_rows_group_the_directional_then_the_local_lights(tree: bool):
  """The lights a medium point draws over budget (`transport.light_row`): every row once; with the
  light tree its directional lights first, then its local lights in tree order; without one the
  rows in order."""
  dev = wp.get_device("cpu")
  types = np.array(
    [
      LightType.SPOT,
      LightType.DIRECTIONAL,
      LightType.POINT,
      LightType.DIRECTIONAL,
      LightType.POINT,
      LightType.POINT,
      LightType.DIRECTIONAL,
      LightType.SPOT,
    ],
    np.int32,
  )
  n = len(types)
  pos = np.random.default_rng(3).uniform(-2.0, 2.0, (n, 3)).astype(np.float32)
  direction = np.tile(np.array([0.0, 0.0, -1.0], np.float32), (n, 1))
  bvh = bvh_lib.LightBVH(pos, direction, np.ones(n, np.float32), np.full(n, -2.0, np.float32), light_types=types, device=dev)
  extras = bvh_lib.build_light_extras(device=dev, bvh=bvh if tree else None)
  out = wp.zeros(n, dtype=wp.int32, device=dev)
  wp.launch(_light_rows, dim=n, inputs=[extras], outputs=[out], device=dev)
  got = out.numpy().tolist()
  assert sorted(got) == list(range(n))
  if tree:
    directional = np.flatnonzero(types == LightType.DIRECTIONAL).tolist()
    assert sorted(got[: len(directional)]) == directional
    assert got[len(directional) :] == bvh.order.numpy().tolist()
  else:
    assert got == list(range(n))
