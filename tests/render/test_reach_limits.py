"""`Renderer.set_reach_limits`: the limits under which every traversal of a renderer draws its
per-world instances (`trace.accel.reach`), written in place."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.accel import reach

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]

# The crate's distance from the anchor: beyond the default near radius, within four times it.
_FAR = 1.5 * reach.NEAR_RADIUS
_DEFAULT = (reach.NEAR_RADIUS, reach.CELL_LIMIT, reach.MEDIAN_RESOLUTION)


def _renderer(device: str) -> rw.Renderer:
  """An anchor box at the origin and a crate `_FAR` along x, both posed per world, and a camera
  looking down at the crate."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8)))
  for name, x in (("anchor", 0.0), ("crate", 1.0)):
    b.add_instance("box", material=grey, size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [x, 0.0, 0.0]], path=name)
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("depth", "seg"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    gi=rw.settings.GI(enabled=False),
  )
  r = rw.Renderer(
    rw.upload(b.build(), device),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 16),
    settings=settings,
    per_world=rw.PerWorld(pose=["anchor", "crate"]),
  )
  r.per_world.columns("instance.pos", "crate").assign(np.array([[[_FAR, 0.0, 0.0]]], np.float32))
  r.camera_pose.assign(np.array([[[_FAR, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
  return r


def _sees_crate(r: rw.Renderer) -> bool:
  """Whether the render shows the crate."""
  seg = r.render().seg
  assert seg is not None
  return bool(np.any(seg.numpy() == r.scene.instance_names.index("crate")))


@pytest.mark.parametrize("device", _DEVICES)
def test_wider_limits_draw_a_crate_beyond_the_default_reach(device):
  r = _renderer(device)
  try:
    limits = r.context().tables.reach_limits
    np.testing.assert_array_equal(limits.numpy()[0], _DEFAULT)  # a metre-scale scene
    software = r.context().software.bvh
    assert software is not None and software._reach_limits is limits  # one array for every traversal
    for _ in range(3):  # eager, then recorded and replayed where the device records graphs
      assert not _sees_crate(r)  # beyond the near radius of the anchor's reference
    version = r._graph_version
    r.set_reach_limits((4.0 * _FAR, reach.CELL_LIMIT, 4.0))
    assert _sees_crate(r)
    np.testing.assert_array_equal(limits.numpy()[0], [4.0 * _FAR, reach.CELL_LIMIT, 4.0])
    r.set_reach_limits(_DEFAULT)
    assert not _sees_crate(r)
    assert r._graph_version == version  # read in place: the graphs are kept
  finally:
    r.close()


@pytest.mark.parametrize(
  "limits",
  [(1.0, 2.0), (0.0, 1.0e5, 1.0), (1.0e3, float("nan"), 1.0), (1.0e3, 1.0e39, 1.0), (True, 1.0e5, 1.0), "far"],
)
def test_limits_that_are_not_three_positive_floats_raise(limits):
  r = _renderer("cpu")
  try:
    with pytest.raises(ValueError, match="limits must be"):
      r.set_reach_limits(limits)
    np.testing.assert_array_equal(r.context().tables.reach_limits.numpy()[0], _DEFAULT)
  finally:
    r.close()
  with pytest.raises(RuntimeError, match="after close"):
    r.set_reach_limits(_DEFAULT)
