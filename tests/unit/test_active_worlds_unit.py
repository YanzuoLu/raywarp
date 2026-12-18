"""Regression tests for `ActiveWorlds` and `Renderer._use_active` (CPU-runnable)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import DeviceCaps
from raywarp.core.pipeline.worlds.active import ActiveWorlds


def _tiny_scene() -> rw.Scene:
  """Minimal scene with one camera and one box for fast CPU Renderer tests."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7)))
  b.add_instance("box", material=mat, size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  return b.build()


def test_active_worlds_rejects_negative_ids_other_than_minus_one() -> None:
  """Only `-1` is a valid hole in `ActiveWorlds`; any `w < -1`, `w >= nworld`, or duplicate sets
  `invalid[0] = 1`."""
  dev = wp.get_device("cpu")
  none = wp.zeros(1, dtype=bool, device=dev)
  active = ActiveWorlds(3, none)

  # -1 is a valid hole.
  valid = wp.array([-1, 0, 2], dtype=wp.int32, device=dev)
  active.use(valid)
  active.update()
  assert int(active.invalid.numpy()[0]) == 0
  assert sorted(w for w in active.units.numpy().tolist() if w >= 0) == [0, 2]
  assert active.skip.numpy().tolist() == [False, True, False]

  # w < -1 must flag invalid[0] = 1 (not be silently ignored as a hole).
  neg = wp.array([-2, 0], dtype=wp.int32, device=dev)
  active.use(neg)
  active.update()
  assert int(active.invalid.numpy()[0]) == 1
  assert active.units.numpy().tolist() == [0, -1]

  # w >= nworld must flag invalid[0] = 1.
  active.invalid.zero_()
  high = wp.array([3, 1], dtype=wp.int32, device=dev)
  active.use(high)
  active.update()
  assert int(active.invalid.numpy()[0]) == 1

  # Duplicate valid id must flag invalid[0] = 1.
  active.invalid.zero_()
  dup = wp.array([1, 1], dtype=wp.int32, device=dev)
  active.use(dup)
  active.update()
  assert int(active.invalid.numpy()[0]) == 1


def test_active_worlds_rejects_shape_change_during_capture(monkeypatch: pytest.MonkeyPatch) -> None:
  """Changing the active list length or toggling active on/off during CUDA graph capture raises
  loudly instead of allocating inside capture; keeping the same shape succeeds."""
  dev = wp.get_device("cpu")
  none = wp.zeros(1, dtype=bool, device=dev)
  active = ActiveWorlds(4, none)
  two_a = wp.array([0, 1], dtype=wp.int32, device=dev)
  two_b = wp.array([2, 3], dtype=wp.int32, device=dev)
  three = wp.array([0, 1, 2], dtype=wp.int32, device=dev)
  active.use(two_a)

  monkeypatch.setattr(DeviceCaps, "capturing", lambda self: True)
  # Same length while already active: no allocation, allowed during capture.
  assert active.use(two_b) is False
  assert active.ids is two_b

  # Changing length during capture: raises RuntimeError without mutating state.
  with pytest.raises(RuntimeError, match="CUDA graph capture"):
    active.use(three)
  assert active.ids is two_b
  assert active.units.shape == (2,)

  # Toggling back to None during capture: raises RuntimeError without mutating state.
  with pytest.raises(RuntimeError, match="CUDA graph capture"):
    active.use(None)
  assert active.ids is two_b
  assert active.units.shape == (2,)


def test_renderer_switching_active_to_none_drains_and_clears_invalid(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """When `active` switches back to `None` before validation polls `a.invalid` (e.g. with
  `validate_every > 1`), `_use_active` drains and raises the pending invalid-id error and clears
  `a.invalid` so subsequent valid `active` renders do not suffer a stale false positive."""
  monkeypatch.setattr(tuning, "current", lambda: tuning.Tuning(validate_every=4))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_tiny_scene())
    r = rw.Renderer(gpu, nworld=2, resolution=(4, 4), settings=rw.RenderSettings(outputs=rw.Outputs.of("depth")))
    try:
      # Frame 0 (validated): warm start with all worlds.
      r.render()
      # Frame 1 (skipped by validate_every=4): invalid active id -2 sets a.invalid[0] = 1.
      bad = wp.array([-2, 0], dtype=wp.int32, device="cpu")
      r.render(active=bad)
      assert int(r._active.invalid.numpy()[0]) == 1  # noqa: SLF001
      # Switching back to active=None must drain, clear, and raise the pending error.
      with pytest.raises(ValueError, match="render\\(active=\\.\\.\\.\\)"):
        r.render(active=None)
      assert int(r._active.invalid.numpy()[0]) == 0  # noqa: SLF001
      # Subsequent renders with active=None and valid active ids must succeed cleanly.
      r.render(active=None)
      good = wp.array([0, 1], dtype=wp.int32, device="cpu")
      r.render(active=good)
      r.render(active=good)
    finally:
      r.close()
