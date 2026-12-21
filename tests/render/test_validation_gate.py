"""The cadenced validation (`tuning.validate_every` > 1) of frames captured without conditional
graph nodes (a driver older than CUDA 12.4): `Watch.end` hands the cadence's gate to
`Validator.check`, whose checks run apart and are committed on the gate's frames only, leaving the
word, with any flag the host has not read yet, and the active list's invalid flag unchanged on the
frames off the cadence.
"""

from collections.abc import Generator

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.platform import device as device_mod
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.worlds import validator_kernels as checks
from raywarp.core.pipeline.worlds.validator import Range
from raywarp.core.pipeline.worlds.validator_kernels import Word

_CUDA = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs need a GPU")


def _host_renderer(per_world: rw.PerWorld, *, device: str = "cpu", **settings: object) -> rw.Renderer[None]:
  """Two worlds of a host scene on `device`: a floor, a box, a point light."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  b.add_instance("box", material=grey, size=(0.2, 0.2, 0.2), xform=np.c_[np.eye(3), [0.0, 0.0, 0.2]], path="box")
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=10.0, radius=0.05, xform=np.c_[np.eye(3), [0, 0, 2.0]]))
  base = rw.RenderSettings.fast().replace(**{"performance.traversal": "software", "outputs": rw.Outputs.of("rgb")})
  r = rw.Renderer(
    rw.upload(b.build(), device=device),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 12),
    settings=base.replace(**settings),
    per_world=per_world,
  )
  pose = np.array([0.0, -3.0, 1.0, np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)], np.float32)
  r.camera_pose.assign(np.tile(pose, (2, 1, 1)))
  return r


@pytest.fixture
def exposure_renderer() -> Generator[rw.Renderer[None]]:
  """A host renderer validating a per-world exposure, after one frame."""
  with _host_renderer(rw.PerWorld(env=["exposure"])) as r:
    r.render()
    yield r


def _check(r: rw.Renderer[None], due: wp.array) -> None:
  """The validator's check of the current frame under the gate `due`."""
  v = r._watch.validator
  frame = r.debug.frame(None)
  v.check(r._watch.source(None), frame, features=r.features, instance_type=r.scene.instance_type, due=due)


@pytest.mark.parametrize("block", [True, False])
def test_a_closed_gate_keeps_an_unread_error_word(
  exposure_renderer: rw.Renderer[None], monkeypatch: pytest.MonkeyPatch, block: bool
) -> None:
  """A check under a closed gate checks nothing and leaves the word as it was: an error found on
  the last open frame and not read yet is still reported (single-block and per-entry kernels)."""
  r = exposure_renderer
  if not block:
    monkeypatch.setattr(checks, "VALIDATE_BLOCK_MAX_ITEMS", 0)
  v = r._watch.validator
  closed, opened = wp.zeros(1, dtype=int, device="cpu"), wp.ones(1, dtype=int, device="cpu")
  table = r.per_world["exposure"]
  table.assign(np.array([1.0, 0.0], np.float32))  # world 1: invalid
  _check(r, closed)
  assert not v.poll().any()  # nothing checked yet
  _check(r, opened)
  word = int(v.flags.numpy()[0])
  assert word & Word.EXPOSURE
  table.assign(np.array([1.0, 1.0], np.float32))
  _check(r, closed)  # not on the cadence: the unread error stays
  assert int(v.flags.numpy()[0]) == word
  assert v.poll().exposure
  _check(r, opened)
  assert not v.poll().any()


def test_a_closed_gate_keeps_the_invalid_active_flag(exposure_renderer: rw.Renderer[None]) -> None:
  """The active list's invalid flag is consumed by a check on the cadence only."""
  r = exposure_renderer
  v = r._watch.validator
  invalid = wp.ones(1, dtype=wp.int32, device="cpu")
  v.set_world_ids(invalid)
  _check(r, wp.zeros(1, dtype=int, device="cpu"))
  assert int(invalid.numpy()[0]) == 1 and not v.poll().any()
  _check(r, wp.ones(1, dtype=int, device="cpu"))
  assert int(invalid.numpy()[0]) == 0 and v.poll().world_ids


@wp.kernel
def _raise_compiled_out(flags: wp.array1d[wp.int32]):
  """A feature check that always flags (`FeatureCheck`)."""
  checks.raise_flag(wp.int32(Word.COMPILED_OUT), flags)


class _AlwaysFlags:
  """A binding's feature check that flags every frame."""

  def enqueue(self, features: object, frame: object, flags: wp.array) -> None:
    wp.launch(_raise_compiled_out, dim=1, outputs=[flags], device=flags.device)

  def explain(self, features: object) -> str:
    return "compiled out"


def test_extra_checks_flag_on_the_cadence_only(exposure_renderer: rw.Renderer[None]) -> None:
  """A binding's feature check (no gate of its own) and a per-world range check flag the word on
  an open gate only."""
  r = exposure_renderer
  v = r._watch.validator
  v.checks = (_AlwaysFlags(),)
  values = wp.array(np.array([[0.5], [2.0]], np.float32), dtype=float, device="cpu")
  v.set_ranges([Range("material.base_metalness", values, 0.0, 1.0)])
  closed, opened = wp.zeros(1, dtype=int, device="cpu"), wp.ones(1, dtype=int, device="cpu")
  before = int(v.flags.numpy()[0])
  _check(r, closed)
  assert not v.poll().any() and int(v.flags.numpy()[0]) == before
  _check(r, opened)
  flags = v.poll()
  assert flags.compiled_out and flags.derived


def test_cadenced_validation_without_conditional_nodes_passes_the_gate(
  exposure_renderer: rw.Renderer[None], monkeypatch: pytest.MonkeyPatch
) -> None:
  """`Watch.end` of a captured frame with `every > 1` hands the cadence's gate to the checks when
  the device has no conditional nodes (no `wp.capture_if`): 2 checked frames in 6."""
  r = exposure_renderer
  watch = r._watch
  frame = r.debug.frame(None)
  gates: list[wp.array | None] = []
  monkeypatch.setattr(watch.validator, "check", lambda *_, due=None, **__: gates.append(due))
  monkeypatch.setattr(wp, "capture_if", lambda *_, **__: pytest.fail("capture_if without conditional nodes"))
  for _ in range(6):
    watch.end(None, frame, r.features, every=3, capturing=True)
    gates[-1] = int(gates[-1].numpy()[0])
  assert gates == [0, 0, 1, 0, 0, 1]


def _raise_frame(every: int) -> int:
  """The frame whose render reports an exposure made invalid before frame 6 (synchronised after
  every frame, so the word's copy lands before the next poll)."""
  with tuning.override(validate_every=every), wp.ScopedDevice("cuda:0"):
    r = _host_renderer(rw.PerWorld(pose=["box"], env=["exposure"]), device="cuda:0")
    for frame in range(6 + 2 * every):
      if frame == 6:
        r.per_world["exposure"].assign(np.array([1.0, -1.0], np.float32))
      try:
        r.render()
      except ValueError as e:
        assert "exposure" in str(e)
        return frame
      wp.synchronize()
  return -1


@_CUDA
@pytest.mark.parametrize("every", [2, 3])
def test_cadenced_validation_replays_raise_like_conditional_ones(monkeypatch: pytest.MonkeyPatch, every: int) -> None:
  """With `validate_every` > 1, replays of a frame recorded without conditional nodes report an
  invalid value on the frame `wp.capture_if` replays do (where the driver has them), and within
  `every` frames of it otherwise."""
  device_mod._resolve.cache_clear()
  conditional = _raise_frame(every) if device_mod.device_caps("cuda:0").conditional_graphs else None
  monkeypatch.setattr(wp, "is_conditional_graph_supported", lambda: False)
  device_mod._resolve.cache_clear()
  try:
    gated = _raise_frame(every)
  finally:
    device_mod._resolve.cache_clear()
  assert 6 < gated <= 7 + every
  if conditional is not None:
    assert gated == conditional
