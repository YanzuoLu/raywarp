"""A frame recorded into a CUDA graph loads no Warp module between the capture's begin and end:
`Segments` begins each capture without Warp's preload of every imported module, and what the
recorded frame launches was loaded before (the eager frames, `Validator.prepare`,
`LightBVH.prepare_refit`). A driver older than CUDA 12.3 cannot load a module while a stream
captures; newer ones can, so the test counts the loads instead of relying on an error."""

from collections.abc import Generator

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.platform import tuning

pytestmark = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs need a GPU")


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> Generator[list[tuple[str, bool]]]:
  """(module, inside a capture) of every module load that builds or loads a module executable
  (not a lookup of a loaded one); inside: from `wp.capture_begin` (its preload included) to
  `wp.capture_end`."""
  module_type = type(wp.get_module(__name__))
  load, begin, end = module_type.load, wp.capture_begin, wp.capture_end
  seen: list[tuple[str, bool]] = []
  inside = [False]

  def counted(self, device, block_dim=None, *args, **kwargs):
    dev = wp.get_device(device)
    key = (dev.context, block_dim if block_dim is not None else self.options["block_dim"])
    before = self.execs.get(key)
    out = load(self, device, block_dim, *args, **kwargs)
    if out is not before:
      seen.append((self.name, inside[0]))
    return out

  def begin_counted(*args, **kwargs):
    inside[0] = True
    return begin(*args, **kwargs)

  def end_counted(*args, **kwargs):
    try:
      return end(*args, **kwargs)
    finally:
      inside[0] = False

  monkeypatch.setattr(module_type, "load", counted)
  monkeypatch.setattr(wp, "capture_begin", begin_counted)
  monkeypatch.setattr(wp, "capture_end", end_counted)
  return seen


def _renderer(nlight: int, **settings: object) -> rw.Renderer[None]:
  """Two worlds of a host scene on the GPU: a floor, four spheres moving per world, `nlight`
  point lights."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  for k in range(4):
    b.add_instance("sphere", material=grey, size=(0.2, 0, 0), xform=np.c_[np.eye(3), [0.5 * k - 0.75, 0, 0.2]], path=f"m{k}")
  for k in range(nlight):
    xform = np.c_[np.eye(3), [0.02 * k - 1.0, 0.0, 2.0]]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=10.0 / nlight, radius=0.05, xform=xform))
  base = rw.RenderSettings.fast().replace(**{"performance.traversal": "software", "outputs": rw.Outputs.of("rgb")})
  r = rw.Renderer(
    rw.upload(b.build(), device="cuda:0"),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(32, 24),
    settings=base.replace(**settings),
    per_world=rw.PerWorld(pose=["m*"]),
  )
  pose = np.array([0.0, -3.0, 1.0, np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)], np.float32)
  r.camera_pose.assign(np.tile(pose, (2, 1, 1)))
  return r


@pytest.mark.parametrize(
  ("nlight", "settings", "every"),
  [
    (1, {}, 1),
    (1, {"lighting.light_bvh": True}, 1),
    (130, {}, 1),
    (1, {"performance.rebuild_every": 1}, 3),
  ],
)
def test_recorded_frames_load_no_module(
  loads: list[tuple[str, bool]], nlight: int, settings: dict[str, object], every: int
) -> None:
  """`render` records its second frame and `capture` its step: neither loads a module inside the
  capture (moving instances, the Light BVH forced or above its threshold, cadenced validation)."""
  with tuning.override(validate_every=every), wp.ScopedDevice("cuda:0"), _renderer(nlight, **settings) as r:
    for _ in range(4):
      r.render()
    graph = r.capture()
    for _ in range(4):
      graph.launch()
    wp.synchronize()
  assert [name for name, inside in loads if inside] == []
