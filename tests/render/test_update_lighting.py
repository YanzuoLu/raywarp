"""`Renderer.update_lighting(lights=...)`: a renderer whose explicit lights are replaced renders
what a renderer of an upload of the same lights renders, keeps the scene it was given for the
renderers that share it, writes lights of the same layout in place (its graphs stay valid) and
carries the declared per-world light columns over by path."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.scene.model.lights import Light
from raywarp.scene.model.types import LightKind, TextureId

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
DOWN = (0.0, 0.0, -1.0)
_SETTINGS = rw.RenderSettings(
  outputs=rw.Outputs.of("hdr"),
  performance=rw.settings.Performance(traversal="software"),
  environment=rw.settings.Environment(enabled=False),
  gi=rw.settings.GI(enabled=False),
)


def _named(light: Light, path: str) -> Light:
  return Light(**{**vars(light), "path": path})


def _sun(path: str, lux: float = 3.0) -> Light:
  return _named(Light.sun((0.3, -0.2, -1.0), illuminance=lux), path)


def _point(path: str, x: float, watts: float = 40.0) -> Light:
  return _named(Light.point((x, 0.0, 1.5), intensity=watts), path)


def _spot(path: str) -> Light:
  return _named(Light.spot((0.0, 0.5, 1.5), DOWN, intensity=30.0, cone_angle=25.0), path)


def _rect(path: str) -> Light:
  frame = np.c_[np.eye(3), [0.0, -0.6, 1.8]]
  return Light(kind=LightKind.RECT, width=0.5, height=0.25, intensity=5.0, xform=frame, path=path)


def _host(*lights: Light) -> rw.Scene:
  """A floor and a box, a headlight and `lights`."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(3.0, 3.0, 0.05), path="floor")
  b.add_instance("box", material=grey, size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.2, 0.1, 0.35]], path="box")
  for light in lights:
    b.add_light(light)
  b.add_light(Light(kind=LightKind.CAMERA, color=(0.05, 0.05, 0.05), shadow_enable=False, path="headlight"))
  return b.build()


def _renderer(scene: rw.GpuScene, per_world: rw.PerWorld | None = None, nworld: int = 1) -> rw.Renderer:
  r = rw.Renderer(
    scene, nworld=nworld, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(24, 16), settings=_SETTINGS, per_world=per_world
  )
  r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0], np.float32), (nworld, 1, 1)))
  return r


def _image(r: rw.Renderer) -> np.ndarray:
  hdr = r.render().hdr
  assert hdr is not None
  return hdr.numpy()


def _fresh(lights: tuple[Light, ...], device: str) -> np.ndarray:
  """What a renderer of an upload of `lights` renders."""
  with _renderer(rw.upload(_host(*lights), device)) as r:
    return _image(r)


@pytest.mark.parametrize("device", _DEVICES)
def test_new_lights_render_as_an_upload_of_them(device):
  steps = [
    (),
    (_sun("sun"),),
    (_point("a", 0.0), _spot("b"), _rect("c"), _sun("sun")),
    (_point("a", 0.4, 60.0), _spot("b"), _rect("c"), _sun("sun", 5.0)),  # values only: in place
    (_point("a", 0.0),),
    (),
  ]
  scene = rw.upload(_host(_point("old", 1.0)), device)
  with _renderer(scene) as r:
    _image(r)
    for k, lights in enumerate(steps):
      version = r._graph_version()
      r.update_lighting(lights=lights)
      if k == 3:
        assert r._graph_version() == version  # the same layout: written in place
      np.testing.assert_array_equal(_image(r), _fresh(lights, device), err_msg=f"step {k}")
      assert r.scene.nlight == len(lights)


@pytest.mark.parametrize("device", _DEVICES)
def test_a_renderer_sharing_the_scene_keeps_its_lights(device):
  scene = rw.upload(_host(_point("a", 0.0), _sun("sun")), device)
  with _renderer(scene) as first, _renderer(scene) as second:
    before = _image(second)
    first.update_lighting(lights=(_spot("b"),))
    assert first.scene is not scene and second.scene is scene
    np.testing.assert_array_equal(_image(second), before)
    np.testing.assert_array_equal(_image(first), _fresh((_spot("b"),), device))


def test_declared_light_columns_follow_their_lights():
  scene = rw.upload(_host(_point("a", 0.0), _point("b", 1.0), _sun("sun")), "cpu")
  with _renderer(scene, per_world=rw.PerWorld(light=["strength"], dynamic_lights=[1]), nworld=2) as r:
    strength = r.per_world["light.strength"]
    strength.assign(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], np.float32))
    r.update_lighting(lights=(_point("c", 0.5, 80.0), _sun("sun"), _point("b", 1.0)))
    values = r.per_world["light.strength"].numpy()
    fresh = rw.upload(_host(_point("c", 0.5, 80.0)), "cpu").tables["light.strength"].numpy()[0, 0]
    np.testing.assert_array_equal(values[:, 0], [fresh, fresh])  # a new light: its record
    np.testing.assert_array_equal(values[:, 1:], [[3.0, 2.0], [6.0, 5.0]])  # sun and b: their worlds' values
    assert r._dynamic_lights == (2,)  # b, the dynamic light, moved to column 2


def test_invalid_lights_change_nothing():
  scene = rw.upload(_host(_point("a", 0.0)), "cpu")
  with _renderer(scene) as r:
    with pytest.raises(ValueError, match="path of its own"):
      r.update_lighting(lights=(_point("x", 0.0), _point("x", 1.0)))
    assert r.scene is scene
    r.update_lighting(lights=None)
    assert r.scene is scene


def _lamp(texture: int) -> Light:
  """A rect light reading host texture `texture`."""
  return Light(**{**vars(_rect("lamp")), "texture": TextureId(texture)})


# An HDR light texture (values above 1), 4 x 2 texels.
_RAMP = np.linspace(0.5, 4.0, 8, dtype=np.float32).reshape(2, 4, 1)
_TEXELS = np.concatenate([_RAMP, 0.5 * _RAMP, 0.25 * _RAMP, np.ones_like(_RAMP)], axis=2)


def _textured_host(*lights: Light) -> tuple[rw.Scene, int]:
  """`_host` with a texture of `_TEXELS` (returned) that no light reads."""
  b = rw.SceneBuilder()
  texture = b.add_texture(_TEXELS[..., :3], colorspace="lin_rec709_scene")
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(3.0, 3.0, 0.05), path="floor")
  for light in lights:
    b.add_light(light)
  return b.build(), int(texture)


@pytest.mark.parametrize("device", _DEVICES)
def test_a_bank_texture_lights_like_an_uploaded_light_texture(device):
  host, texture = _textured_host(_sun("sun"))
  gpu = rw.upload(host, device)
  with _renderer(gpu) as r:
    message = f"update_lighting: light 'lamp' texture {texture} has no light RGB slot"
    with pytest.raises(ValueError, match=message):
      r.update_lighting(lights=(_lamp(texture),))  # only a host texture no light read: no slot
    bank = rw.DynamicTextureBank(gpu)
    slot, dyn = bank.add("lamp", 4, 2, dtype="float32")
    dyn.update(wp.array(_TEXELS, dtype=float, device=device), flip_y=True)
    lamp = _lamp(bank.bind_light_texture("lamp", texture_id=texture))  # the host texture's id: now its pixels
    r.update_lighting(lights=(lamp,))
    assert r.scene.light_tex_id[0] == slot and gpu.texture_array is r.scene.texture_array
    want_host, _ = _textured_host(_lamp(texture))
    with _renderer(rw.upload(want_host, device)) as want:
      np.testing.assert_allclose(_image(r), _image(want), rtol=2e-3, atol=1e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_bound_light_tables_keep_their_count_and_columns(device):
  scene = rw.upload(_host(_point("a", 0.0), _point("b", 1.0)), device)
  pos = wp.array(scene.tables["light.pos"].numpy(), dtype=wp.vec3, device=device)

  class LampPoses(type(scene.binding)):
    """The scene's poses and light positions supplied by the binding (a simulator's light poses)."""

    def slots(self, sim):
      return {**super().slots(sim), "light.pos": pos}

  bound = dataclasses.replace(scene, binding=LampPoses(scene.init_pose))
  with _renderer(bound) as r:
    assert bound.binding.light_slots() == {"light.pos"}
    r.update_lighting(lights=(_point("b", 1.0), _point("c", -1.0)))  # b keeps its column, c takes a's
    assert list(r.scene.host_lighting.lights.paths)[:2] == ["c", "b"]
    with pytest.raises(ValueError, match=r"binding supplies light\.pos for 2 source lights, but the replacement has 3"):
      r.update_lighting(lights=(_point("a", 0.0), _point("b", 1.0), _point("c", -1.0)))
    _image(r)
    pos = wp.zeros((1, 3), dtype=wp.vec3, device=device)
    with pytest.raises(ValueError, match=r"light\.pos holds 3 lights, the scene 2 source lights"):
      _image(r)
