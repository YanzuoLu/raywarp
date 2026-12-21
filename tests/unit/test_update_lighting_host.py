"""The host side of `Renderer.update_lighting` (`upload/relight.py`): a scene whose explicit lights
are replaced holds what an upload of the same lights holds (light tables, display lights, visible
lights, panels, capabilities), keeps its other rows, continues each light that stays and leaves the
scene it was made from as it was."""

from __future__ import annotations

import re

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.upload import relight
from raywarp.scene.model.lights import Light
from raywarp.scene.model.types import LightKind, TextureId

DOWN = (0.0, 0.0, -1.0)


def _sun(path: str, lux: float = 3.0) -> Light:
  return Light(**{**vars(Light.sun(DOWN, illuminance=lux, angle=0.5)), "path": path})


def _point(path: str, x: float, *, watts: float = 40.0) -> Light:
  light = Light.point((x, 0.0, 2.0), intensity=watts)
  return Light(**{**vars(light), "path": path})


def _spot(path: str) -> Light:
  light = Light.spot((0.0, 1.0, 2.0), DOWN, intensity=30.0, cone_angle=25.0)
  return Light(**{**vars(light), "path": path})


def _rect(path: str) -> Light:
  frame = np.c_[np.eye(3), [0.0, -1.0, 2.5]]
  return Light(kind=LightKind.RECT, width=0.5, height=0.25, intensity=5.0, xform=frame, path=path, visible_in_primary_ray=True)


def _host(*lights: Light) -> rw.Scene:
  """A floor, an emissive panel (an emissive instance's light), a headlight, the ambient and
  `lights`."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  glow = b.add_material(rw.Material(emission_luminance=200.0))
  b.add_instance("box", material=grey, size=(4.0, 4.0, 0.05), path="floor")
  quad = b.add_mesh([[-0.4, -0.4, 0.0], [0.4, -0.4, 0.0], [0.4, 0.4, 0.0], [-0.4, 0.4, 0.0]], [[0, 2, 1], [0, 3, 2]])
  b.add_instance("mesh", mesh=quad, material=glow, xform=np.c_[np.eye(3), [1.5, 1.5, 3.0]], path="panel")
  for light in lights:
    b.add_light(light)
  b.add_light(Light(kind=LightKind.CAMERA, color=(0.2, 0.2, 0.2), shadow_enable=False, path="headlight"))
  b.add_light(Light(kind=LightKind.AMBIENT, color=(0.01, 0.01, 0.01), shadow_enable=False, path="ambient"))
  return b.build()


def _light_tables(scene: rw.GpuScene) -> dict[str, np.ndarray]:
  return {k: host_copy(v) for k, v in scene.tables.items() if k.startswith("light.")}


def _assert_same_lights(got: rw.GpuScene, want: rw.GpuScene) -> None:
  """`got` holds the lights of `want` (an upload of the same lights)."""
  assert got.nlight == want.nlight
  a, b = _light_tables(got), _light_tables(want)
  assert a.keys() == b.keys()
  for k in a:
    np.testing.assert_array_equal(a[k], b[k], err_msg=k)
  np.testing.assert_array_equal(got.light_instance, want.light_instance)
  np.testing.assert_array_equal(got.light_visible, want.light_visible)
  np.testing.assert_array_equal(got.ies.light_profile, want.ies.light_profile)
  assert got.headlight == want.headlight
  assert got.environment.ambient == want.environment.ambient
  assert got.capabilities == want.capabilities
  np.testing.assert_array_equal(got.light_tex_id, want.light_tex_id)


@pytest.mark.parametrize(
  "lights",
  [
    (),
    (_sun("sun"),),
    (_point("a", 0.0), _spot("b"), _rect("c"), _sun("sun")),
  ],
)
def test_new_lights_hold_what_an_upload_of_them_holds(lights):
  before = rw.upload(_host(_point("old", 1.0), _sun("sky", 9.0)), "cpu")
  tables = _light_tables(before)
  relit = relight.with_lights(before, lights)
  _assert_same_lights(relit.scene, rw.upload(_host(*lights), "cpu"))
  # The scene given is not changed: other renderers can share it.
  for k, v in _light_tables(before).items():
    np.testing.assert_array_equal(v, tables[k])
  assert before.nlight == 3  # two lights and the panel
  assert relit.scene.meshes is before.meshes and relit.scene.texture_array is before.texture_array


def test_lights_that_stay_continue_their_old_light():
  before = rw.upload(_host(_point("a", 0.0), _sun("sun"), _point("b", 1.0)), "cpu")
  panel = int(np.flatnonzero(before.light_instance >= 0)[0])
  relit = relight.with_lights(before, (_point("c", 2.0), _point("b", 3.0), _sun("sun", 5.0)))
  # New explicit lights first (c new, b and sun by path), then the kept rows (the panel).
  np.testing.assert_array_equal(relit.source, [-1, 2, 1, panel])
  assert relit.scene.light_instance[3] == before.light_instance[panel]
  assert list(relit.scene.host_lighting.lights.paths)[:3] == ["c", "b", "sun"]


def test_layout_is_the_same_when_only_values_change():
  before = rw.upload(_host(_point("a", 0.0), _sun("sun")), "cpu")
  moved = relight.with_lights(before, (_point("a", 0.5, watts=80.0), _sun("sun", 7.0))).scene
  assert relight.same_layout(before, moved)
  spot = relight.with_lights(before, (_spot("a"), _sun("sun"))).scene
  assert not relight.same_layout(before, spot)  # a spot: other capabilities and tables
  more = relight.with_lights(before, (_point("a", 0.0), _point("b", 1.0), _sun("sun"))).scene
  assert not relight.same_layout(before, more)


def test_with_bound_light_tables_lights_keep_their_columns():
  before = rw.upload(_host(_point("a", 0.0), _sun("sun"), _point("b", 1.0)), "cpu")
  panel = int(np.flatnonzero(before.light_instance >= 0)[0])
  relit = relight.with_lights(before, (_point("c", 2.0), _point("b", 3.0), _sun("sun", 5.0)), bound=frozenset({"light.pos"}))
  # The same count: b and the sun keep their columns, c takes a's.
  np.testing.assert_array_equal(relit.source, [-1, 1, 2, panel])
  assert list(relit.scene.host_lighting.lights.paths)[:3] == ["c", "sun", "b"]
  _assert_same_lights(relit.scene, rw.upload(_host(_point("c", 2.0), _sun("sun", 5.0), _point("b", 3.0)), "cpu"))
  message = (
    "update_lighting: binding supplies light.dir, light.pos for 4 source lights, but the replacement has 3. "
    "Keep the source-light count fixed or rebuild the scene and binding together."
  )
  with pytest.raises(ValueError, match=re.escape(message)):
    relight.with_lights(before, (_point("c", 2.0), _sun("sun")), bound=frozenset({"light.pos", "light.dir"}))


def test_light_textures_need_a_light_slot():
  before = rw.upload(_host(_point("a", 0.0)), "cpu")
  textured = Light(**{**vars(_rect("r")), "texture": TextureId(5)})
  message = (
    "update_lighting: light 'r' texture 5 has no light RGB slot. Register its pixels and use the TextureId "
    "returned by bank.bind_light_texture(name)."
  )
  with pytest.raises(ValueError, match=re.escape(message)):
    relight.with_lights(before, (textured,))
  bank = rw.DynamicTextureBank(before)
  slot, _ = bank.add("panel", 4, 2, dtype="float32")
  texture = bank.bind_light_texture("panel")
  assert texture == before.host_lighting.ntexture  # the first id after the upload's textures
  assert bank.bind_light_texture("panel") == texture  # the same slot: the same id
  relit = relight.with_lights(before, (Light(**{**vars(_rect("r")), "texture": texture}),))
  assert relit.scene.light_tex_id[0] == slot
  assert relit.scene.capabilities.has_textured_lights


def test_invalid_lights_raise_before_any_change():
  before = rw.upload(_host(_point("a", 0.0)), "cpu")
  with pytest.raises(ValueError, match="path of its own"):
    relight.with_lights(before, (_point("x", 0.0), _point("x", 1.0)))
  with pytest.raises(ValueError, match="explicit physical lights"):
    relight.with_lights(before, (Light(kind=LightKind.AMBIENT, color=(0.1, 0.1, 0.1), path="amb"),))
  with pytest.raises(ValueError, match="rect light needs a positive width"):
    relight.with_lights(before, (Light(kind=LightKind.RECT, width=0.0, path="r"),))
  with pytest.raises(TypeError, match="Light records"):
    relight.with_lights(before, ("a",))  # type: ignore[arg-type]
