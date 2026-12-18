"""GI of replicated Newton worlds (Warp CPU device): the scenery every world holds alike is shared,
so the GI probes see it and world 0 renders the same with 1 or 4 worlds.

A room (white floor, ceiling and back wall, a red and a green side wall, a ceiling lamp) as the
static scenery of a USD stage (`load_usd`) or as static shapes of the replicated Newton builder
(`load`), and a body's cube per world. The probes trace the static scenery only: counted as per
world, the room was hidden from them and GI added nothing with more than one world.
"""

from pathlib import Path

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")

import raywarp as rw
import raywarp.integrations.newton as rw_newton
from raywarp.integrations.newton.binding import NewtonBinding

_SIZE = 16
# (centre, half sizes) of the room's slabs [m]: floor, ceiling, back, left, right.
_ROOM: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
  ((0.0, 0.0, -0.05), (1.0, 1.0, 0.05)),
  ((0.0, 0.0, 2.05), (1.0, 1.0, 0.05)),
  ((0.0, 1.05, 1.0), (1.0, 0.05, 1.0)),
  ((-1.05, 0.0, 1.0), (0.05, 1.0, 1.0)),
  ((1.05, 0.0, 1.0), (0.05, 1.0, 1.0)),
)
_COLORS: tuple[tuple[float, float, float], ...] = ((0.8, 0.8, 0.8),) * 3 + ((0.9, 0.05, 0.05), (0.05, 0.9, 0.05))
_BODY = (0.3, 0.2, 0.15)


def _stage(path: Path) -> str:
  """The room's stage: static slabs, a sphere light, and the body's cube under a rigid body."""
  pxr = pytest.importorskip("pxr")
  from pxr import UsdGeom, UsdLux, UsdPhysics

  stage = pxr.Usd.Stage.CreateNew(str(path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  for k, ((centre, half), color) in enumerate(zip(_ROOM, _COLORS, strict=True)):
    slab = UsdGeom.Cube.Define(stage, f"/World/Slab{k}")
    slab.CreateSizeAttr(2.0)
    UsdGeom.XformCommonAPI(slab).SetTranslate(centre)
    UsdGeom.XformCommonAPI(slab).SetScale(half)
    slab.CreateDisplayColorAttr([color])
  body = UsdGeom.Xform.Define(stage, "/World/Body")
  UsdGeom.XformCommonAPI(body).SetTranslate(_BODY)
  UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
  UsdGeom.Cube.Define(stage, "/World/Body/Visual").CreateSizeAttr(0.3)
  lamp = UsdLux.SphereLight.Define(stage, "/World/Lamp")
  lamp.CreateRadiusAttr(0.05)
  lamp.CreateIntensityAttr(2000.0)
  UsdGeom.XformCommonAPI(lamp).SetTranslate((0.0, 0.0, 1.8))
  stage.GetRootLayer().Save()
  return str(path)


def _model(nworld: int, *, room: bool) -> newton.Model:
  """`nworld` replicas of the body's cube (labelled with its prim path), with the room's slabs as
  static shapes of each world when `room`."""
  item = newton.ModelBuilder()
  if room:
    for (centre, half), color in zip(_ROOM, _COLORS, strict=True):
      at = wp.transform(centre, wp.quat_identity())
      item.add_shape_box(-1, xform=at, hx=half[0], hy=half[1], hz=half[2], color=color)
  body = item.add_body(xform=wp.transform(_BODY, wp.quat_identity()), label="/World/Body")
  item.add_shape_box(body, hx=0.15, hy=0.15, hz=0.15, label="/World/Body/Visual")
  builder = newton.ModelBuilder()
  builder.replicate(item, nworld, spacing=(0.0, 0.0, 0.0))
  return builder.finalize(device="cpu")


def _scene(model: newton.Model, stage: str | None) -> rw.GpuScene:
  """The model's scene: the stage's visuals (`load_usd`), else its shapes and the lamp (`load`)."""
  if stage is not None:
    host = rw_newton.load_usd(model, stage)
    return rw.upload(host, device="cpu", binding=rw_newton.binding(host, model, stage=stage))
  lamp = rw.Light.point((0.0, 0.0, 1.8))
  host = rw_newton.load(model, lighting=rw.Lighting([lamp]))
  return rw.upload(host, device="cpu", binding=rw_newton.binding(host, model))


def _world0(nworld: int, stage: str | None) -> tuple[np.ndarray, int]:
  """(world 0's HDR with GI on, the shared instance count) of `nworld` replicated worlds."""
  model = _model(nworld, room=stage is None)
  scene = _scene(model, stage)
  settings = rw.RenderSettings().replace(
    **{
      "outputs": rw.Outputs.of("hdr"),
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.spacing": 0.5,
      "gi.rays": 32,
      "gi.bake_updates": 4,
      "reflections.enabled": False,
      "shadows.samples": 1,
    }
  )
  with rw.Renderer(scene, nworld=nworld, cameras=[rw.CameraSpec(fovy=80.0)], resolution=(_SIZE, _SIZE), settings=settings) as r:
    rot = (np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4))  # x by +90 deg: looking along +y
    r.camera_pose.assign(np.tile(np.array([0.0, -0.95, 0.9, *rot], np.float32), (nworld, 1, 1)))
    hdr = r.render(model.state()).hdr
    assert hdr is not None
    image = hdr.numpy().reshape(nworld, _SIZE, _SIZE, -1)[..., :3]
    np.testing.assert_array_equal(image, np.broadcast_to(image[:1], image.shape))  # the worlds are alike
    return image[0], r.layout.nshared


@pytest.mark.parametrize("source", ["usd", "shapes"])
def test_world_0_gi_is_the_same_with_one_or_four_worlds(tmp_path: Path, source: str) -> None:
  """The room is shared (one instance for every world) and world 0's GI image does not depend on
  the world count; the red wall bleeds onto the floor's left half (GI is on)."""
  stage = _stage(tmp_path / "room.usda") if source == "usd" else None
  one, shared_one = _world0(1, stage)
  four, shared_four = _world0(4, stage)
  np.testing.assert_array_equal(four, one)
  assert shared_one == shared_four == len(_ROOM)
  floor = one[3 * _SIZE // 4 :]
  left, right = floor[:, : _SIZE // 2].mean((0, 1)), floor[:, _SIZE // 2 :].mean((0, 1))
  assert left[0] / left[1] > right[0] / right[1]


def test_world_offsets_need_moving_world_instances() -> None:
  """The replicated worlds' shared static shapes cannot take `StateView.world_offsets`: raises."""
  model = _model(2, room=True)
  scene = _scene(model, None)
  binding = scene.binding
  assert isinstance(binding, NewtonBinding)
  assert not binding.dynamic(scene.ninstance)[: len(_ROOM)].any()
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"), gi=rw.settings.GI(enabled=False))
  with rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings) as r:
    offsets = wp.array([(0.0, 0.0, 0.0), (5.0, 0.0, 0.0)], dtype=wp.vec3, device="cpu")
    with pytest.raises(ValueError, match="world_offsets"):
      r.render(rw_newton.StateView(model.state(), world_offsets=offsets))
