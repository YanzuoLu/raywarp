"""Failures of transport frames (`transport_run.TransportRunner`, `Renderer.poll_transport`): a
path past its boundary guard latches the frame's first record on the device, and the renderer
raises it (`TransportError`) before it publishes anything after.

Each test lowers the path guard to 0, so the first shell crossing of a frame fails, and points the
camera at an absorbing box (a bad frame) or past it (a good one). A consumer follows the
documented protocol: it reads a frame back on the renderer's stream, then calls `poll_transport`,
and publishes the frame only when that returns. Eager frames (the CPU, a frame before its graph)
raise at the pass that fails; a replay without conditional graph nodes raises at the boundary of
its segments; a replay with them ends without the host and publishes the failure word for the
next submission's check, `poll_transport` and `close`."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.optix import transport_run

DEVICE = "cpu"
IDENT = (0.0, 0.0, 0.0, 1.0)
RES = 16
BACKGROUND = 0.5
# Camera poses: the box fills the view, or the view misses it (no ray crosses a shell).
BAD = (0.0, 0.0, 3.0, *IDENT)
GOOD = (5.0, 0.0, 3.0, *IDENT)


def _settings(**over: object) -> rw.RenderSettings:
  return rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False, background_color=(BACKGROUND,) * 3),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False),
  ).replace(**over)


def _scene(
  *, half: float = 0.5, centre: tuple[float, float, float] = (0.0, 0.0, 0.0), media: bool = True, light: bool = False
) -> rw.Scene:
  """An absorbing cube (refraction index 1) of half side `half` at `centre`; without `media`, an
  opaque one; with `light`, a point light beside it (frames trace shadow rays)."""
  b = rw.SceneBuilder()
  if light:
    b.add_light(
      rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, treat_as_point=True, xform=np.c_[np.eye(3), [1.5, 0.0, 1.0]])
    )
  if media:
    mat = b.add_material(rw.Material(transmission_weight=1.0, specular_ior=1.0, specular_roughness=0.0))
    b.set_material_medium(mat, rw.Medium(sigma_a=(50.0, 50.0, 50.0)))
  else:
    mat = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0))
  b.add_instance("box", size=(half, half, half), material=mat, xform=np.c_[np.eye(3), centre])
  return b.build()


def _renderer(scene: rw.Scene) -> rw.Renderer:
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  r = rw.Renderer(rw.upload(scene, DEVICE), nworld=1, cameras=[cam], resolution=(RES, RES), settings=_settings())
  r.camera_pose.assign(np.array([[BAD]], np.float32))
  return r


def _fail_at_shells(monkeypatch: pytest.MonkeyPatch) -> None:
  """Frames built from now on fail at a path's first shell crossing (`ERROR_PATH_EVENTS`)."""
  monkeypatch.setattr(transport_run, "_guards", lambda _ctx: (0, 1 << 20))


def _pose(r: rw.Renderer, pose: tuple[float, ...]) -> None:
  """Writes the camera pose in place (graphs keep replaying)."""
  r.camera_pose.assign(np.array([[pose]], np.float32))


def _cuda() -> None:
  if not wp.get_device(DEVICE).is_cuda:
    pytest.skip("graphs need a CUDA device")


def _conditional() -> bool:
  """Replays end without the host (conditional graph nodes); else they stop at segment
  boundaries."""
  return wp.is_conditional_graph_supported()


class Consumer:
  """Publishes a frame only after reading it back and a clean `poll_transport`."""

  def __init__(self, r: rw.Renderer) -> None:
    self.r = r
    self.published: list[int] = []

  def take(self, frame: int) -> None:
    np.asarray(self.r.outputs.hdr.numpy())
    self.r.poll_transport()
    self.published.append(frame)


def _check_record(err: transport_run.TransportError, sequence: int, pixels: set[int] | None = None) -> None:
  """The original fields of a shell crossing's failure in submission `sequence`."""
  assert (err.sequence, err.name, err.world, err.shell, err.count) == (sequence, "path_events", 0, 0, 1)
  assert err.sample == 0 and err.lane >= 0 and err.remaining > 0.0
  assert (0 <= err.pixel < RES * RES) if pixels is None else err.pixel in pixels


def _raised(call: Callable[[], object]) -> transport_run.TransportError | None:
  try:
    call()
  except transport_run.TransportError as e:
    return e
  return None


def test_the_last_block_of_a_frame_reports_its_failure(monkeypatch: pytest.MonkeyPatch):
  """Blocks of 32 lanes over 256 samples; a small cube seen only by samples of the last block:
  the frame raises the failure of one of its pixels."""
  from raywarp.core.kernels import transport  # noqa: PLC0415

  lane = transport.lane_bytes(1, transport.BRANCH_DEPTH, transport.SHADOW_WINDOW)
  monkeypatch.setattr(transport_run, "BUDGET_BYTES", transport_run.OVERHEAD_BYTES + 32 * lane)
  scene = _scene(half=0.1, centre=(0.0, -0.9, 0.0))
  r = _renderer(scene)
  try:
    r.render()
    hdr = np.asarray(r.outputs.hdr.numpy()).reshape(RES * RES, -1)[:, 0]
    lanes = r._backend._wavefront.transport.shapes[0].lanes  # noqa: SLF001
  finally:
    r.close()
  seen = {int(p) for p in np.flatnonzero(hdr < 0.5 * BACKGROUND)}
  assert lanes == 32 and seen and min(seen) >= RES * RES - lanes, (lanes, seen)
  _fail_at_shells(monkeypatch)
  r = _renderer(scene)
  try:
    err = _raised(r.render)
    assert err is not None and not err.repeated
    _check_record(err, 1, seen)
  finally:
    r.close()


def test_a_bad_frame_before_a_good_one_keeps_its_record(monkeypatch: pytest.MonkeyPatch):
  """Auto graphs: two good frames, then a bad and a good one submitted back to back. Without
  conditional nodes the bad replay raises at a segment boundary; with them both replays run and
  the good frame's submission check or the poll after it raises the bad frame's record (a good
  frame never overwrites it). Only the good frames before it are published."""
  _cuda()
  _fail_at_shells(monkeypatch)
  r = _renderer(_scene())
  try:
    consumer = Consumer(r)
    _pose(r, GOOD)
    for frame in (1, 2):
      r.render()
      consumer.take(frame)
    _pose(r, BAD)
    err = _raised(r.render)
    if _conditional():
      assert err is None
      _pose(r, GOOD)
      err = _raised(r.render) or _raised(lambda: consumer.take(4))
    assert err is not None
    _check_record(err, 3)
    assert consumer.published == [1, 2]
    again = _raised(r.poll_transport)
    assert again is not None and again.repeated and again.sequence == 3
  finally:
    r.close()


@pytest.mark.parametrize("close_only", [False, True], ids=["poll", "close"])
def test_the_last_sub_sample_of_the_last_frame_is_checked(monkeypatch: pytest.MonkeyPatch, close_only: bool):
  """Two frames of five sub-sample renders each, only the very last one bad: no later submission
  checks it. Read back and polled, it raises (eager and segment boundaries raise in the render
  itself); closed instead of polled, `close` raises it once all is released."""
  _fail_at_shells(monkeypatch)
  r = _renderer(_scene())
  consumer = Consumer(r)
  last = 10
  try:
    _pose(r, GOOD)
    for i in range(1, last):
      r.render()
      if i % 5 == 0:
        consumer.take(i)
    _pose(r, BAD)
    err = _raised(r.render)
    if wp.get_device(DEVICE).is_cuda and _conditional():
      assert err is None
      if close_only:
        err = _raised(r.close)
      else:
        err = _raised(lambda: consumer.take(last))
    assert err is not None and not err.repeated
    _check_record(err, last)
    assert consumer.published == [5]
  finally:
    r.close()


def test_an_explicit_graph_raises_its_first_record(monkeypatch: pytest.MonkeyPatch):
  """`capture` (one eager warmup frame), then launches: good, bad, good. The bad launch raises at a
  segment boundary, or the next launch's check or the poll after it raises its record."""
  _cuda()
  _fail_at_shells(monkeypatch)
  r = _renderer(_scene())
  try:
    consumer = Consumer(r)
    _pose(r, GOOD)
    g = r.capture()
    g.launch()
    consumer.take(2)
    _pose(r, BAD)
    err = _raised(g.launch)
    if _conditional():
      assert err is None
      _pose(r, GOOD)
      err = _raised(g.launch) or _raised(lambda: consumer.take(4))
    assert err is not None
    _check_record(err, 3)
    assert consumer.published == [2]
  finally:
    r.close()


def test_a_reconfiguration_drains_and_raises(monkeypatch: pytest.MonkeyPatch):
  """A bad replay, then settings that change the transport's pool (shadows off: no shadow windows):
  the next render drains the old frames and raises the bad frame's record, not a later one."""
  _cuda()
  _fail_at_shells(monkeypatch)
  r = _renderer(_scene(light=True))
  try:
    _pose(r, GOOD)
    for _ in range(2):
      r.render()
    np.asarray(r.outputs.hdr.numpy())
    _pose(r, BAD)
    err = _raised(r.render)
    if _conditional():
      assert err is None
      r.update_settings(shadows=rw.settings.Shadows(enabled=False))
      err = _raised(r.render)
    assert err is not None
    _check_record(err, 3)
  finally:
    r.close()


def test_frames_without_media_build_no_transport(monkeypatch: pytest.MonkeyPatch):
  """A scene without media under the same guard: no transport state, frames and polls succeed."""
  _fail_at_shells(monkeypatch)
  r = _renderer(_scene(media=False))
  try:
    for pose in (BAD, GOOD, BAD):
      _pose(r, pose)
      r.render()
      np.asarray(r.outputs.hdr.numpy())
      r.poll_transport()
    assert r._backend._wavefront.transport is None  # noqa: SLF001
  finally:
    r.close()
