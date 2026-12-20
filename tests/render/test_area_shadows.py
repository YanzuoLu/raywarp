"""The soft area shadows' pass (`shadows.area_rays`, `shade/shadows/area.py`): off (the default)
it adds no output and no work; on, it softens the hard umbra of a large near light and leaves the
open floor as it is, deterministically, and it needs the settings it is defined for."""

import numpy as np
import pytest

import raywarp as rw

# A large bulb (radius 0.25 m, a sphere area light with LTC lights) 0.5 m above a small box on a
# matte floor: the centre ray's umbra is a sharp, magnified square.
XML = """
<mujoco>
  <visual><headlight active="0" ambient="0 0 0"/></visual>
  <worldbody>
    <light type="point" pos="0 0 0.55" intensity="4" range="10" bulbradius="0.25" castshadow="true"/>
    <geom type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom type="box" pos="0 0 0.08" size="0.06 0.06 0.08" rgba="0.8 0.8 0.8 1"/>
    <camera name="cam" pos="0 -0.9 0.9" xyaxes="1 0 0 0 0.7 0.7"/>
  </worldbody>
</mujoco>
"""
_OPTS = {"cam_res": (64, 64), "outputs": rw.Outputs.of("hdr", "seg"), "lighting.area_lights": "ltc"}


def test_off_adds_no_output_and_no_pass(scene) -> None:
  """Off (the default): the written outputs are the requested ones and the renderer has no pass."""
  s = scene(XML, **_OPTS)
  assert s.r.settings.area_rays() == 0
  assert s.r.settings.written_outputs() == s.r.settings.outputs
  assert s.r._area is None  # the pass' state is private


@pytest.mark.parametrize(
  ("changes", "needs"),
  [
    ({"lighting.area_lights": "point"}, "area_lights"),
    ({"aa.spp": 2}, "aa.spp"),
    ({"outputs": rw.Outputs(rgb=rw.settings.ColorOutput(), position=rw.settings.FloatOutput(dtype="float16"))}, "position"),
  ],
)
def test_needs_its_settings(changes: dict[str, object], needs: str) -> None:
  """On, it raises for the settings it is not defined for, naming the one missing."""
  with pytest.raises(ValueError, match=needs):
    rw.RenderSettings().replace(**{"shadows.area_rays": 8, **changes}).check()


def test_on_writes_its_inputs() -> None:
  """On, the render also writes the position (float32) and normal it reads (the requested ones
  kept as requested), through the deferred display."""
  s = rw.RenderSettings().replace(**{"shadows.area_rays": 8, "exposure.mode": "manual"})
  written = s.written_outputs()
  assert {"position", "normal", "hdr"} <= written.kinds
  assert "albedo" not in written.kinds
  assert written.position is not None and written.position.dtype == "float32"
  assert s.deferred_display()
  geometric = rw.Outputs(rgb=rw.settings.ColorOutput(), normal=rw.settings.NormalOutput(frame="shading"))
  assert s.replace(outputs=geometric).written_outputs().normal == geometric.normal


def test_softens_the_umbra_only(scene) -> None:
  """On, the floor under the box (the centre ray's umbra) gets the light it partly sees; the open
  floor and the box's top are as before; two frames are identical; turning it off again renders
  the image without it."""
  s = scene(XML, **_OPTS)
  base = s.render().hdr().copy()
  seg = s.seg().copy()
  floor = seg == seg[0, 4, 32]  # the floor's segment id (a pixel of the image's top edge)
  umbra = floor & (base.max(axis=-1) < 0.02 * base[floor].max())
  assert umbra.sum() > 20
  s.r.update_settings(**{"shadows.area_rays": 8})
  soft = s.render().hdr().copy()
  np.testing.assert_array_equal(soft, s.render().hdr())
  assert np.isfinite(soft).all()
  # The umbra gets a large share of the light the open floor beside it gets.
  assert soft[umbra].mean() > 0.2 * base[floor & ~umbra].mean()
  # The open floor far from the box: as before (within the half-float images' rounding).
  far = floor.copy()
  far[..., 16:48, 16:48] = False
  np.testing.assert_allclose(soft[far], base[far], rtol=0.02, atol=1e-6)
  s.r.update_settings(**{"shadows.area_rays": 0})
  np.testing.assert_array_equal(s.render().hdr(), base)


def test_replaces_the_render_s_own_soft_shadow(scene) -> None:
  """With `shadows.samples` > 1 the render's own term of the light is its soft estimate, not the
  centre ray's: the pass takes it away and puts its filtered one in its place, so the image is
  the one of a hard-shadow render (no dark speckles where the two differed, clamped at 0)."""
  s = scene(XML, **_OPTS, **{"shadows.area_rays": 8})
  hard = s.render().hdr().copy()
  s.r.update_settings(**{"shadows.samples": 4})
  soft = s.render().hdr().copy()
  lit = hard.max(axis=-1) > 0.0
  np.testing.assert_allclose(soft[lit], hard[lit], rtol=0.05, atol=0.02 * hard.max())


# A strong sun beside the bulb, and three faint ones: more lights than the small loop's (every light
# exact, `features.SMALL_LIGHTS_MAX`), so that `lighting.max_exact` applies.
_SUNS = "".join(
  f'<light type="directional" dir="{d} 0 -1" intensity="{i}" castshadow="false"/>\n    '
  for d, i in ((0.2, 200), (0.4, 1), (-0.4, 1), (0.0, 1))
)
SUN_XML = XML.replace('<geom type="plane"', _SUNS + '<geom type="plane"')


def test_leaves_the_lights_the_render_approximates(scene) -> None:
  """A light the render does not shade exactly (`lighting.max_exact` 1 of 5 lights: a strong sun
  takes the one exact slot, the bulb goes to the unshadowed remainder) has no shadow ray of the
  render's to replace: the pass changes nothing (it used to subtract a term the render never
  added: dark, hue-shifted patches)."""
  s = scene(SUN_XML, **_OPTS, **{"lighting.max_exact": 1})
  base = s.render().hdr().copy()
  s.r.update_settings(**{"shadows.area_rays": 8})
  np.testing.assert_allclose(s.render().hdr(), base, rtol=1e-3, atol=1e-6)


def test_area_shadows_preserve_rgb_tinted_penumbra() -> None:
  """`shadows.area_rays` preserves RGB colored penumbras through tinted translucent casters."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=0.0, specular_roughness=1.0))
  red_glass = b.add_material(
    rw.Material(
      base_color=(1.0, 0.05, 0.05),
      specular_roughness=0.1,
      geometry_opacity=0.2,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]])
  b.add_instance("box", size=(2.0, 2.0, 0.01), material=red_glass, xform=np.c_[np.eye(3), [0.0, 0.0, 0.35]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0, radius=0.25, xform=np.c_[np.eye(3), [0.0, 0.0, 0.8]])
  )
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    lighting=rw.settings.Lights(camera_light=False, area_lights="ltc"),
    shadows=rw.settings.Shadows(area_rays=8, translucent="transmittance"),
    performance=rw.settings.Performance(traversal="software"),
  )
  r = rw.Renderer(rw.upload(b.build(), "cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=30.0)], resolution=(16, 16), settings=cfg)
  try:
    r.camera_pose.assign(np.array([[[0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    assert r.outputs.hdr is not None
    rgb = r.outputs.hdr.numpy()[0, 0, 4:12, 4:12, :3].reshape(-1, 3).mean(0)
  finally:
    r.close()
  assert rgb[0] > 3.0 * rgb[1] and rgb[0] > 3.0 * rgb[2], rgb


def test_area_shadows_support_orthographic_camera(scene) -> None:
  """`shadows.area_rays` uses the actual camera projection (not hardcoded pinhole `tan(fovy/2)`),
  so an orthographic camera softens the box's umbra cleanly."""
  cam = rw.CameraSpec(projection="orthographic", fovy=1.0)
  s = scene(XML, cameras=[cam], **_OPTS)
  s.r.camera_pose.assign(np.array([[[0.0, -0.8, 0.8, 0.3826834, 0.0, 0.0, 0.9238795]]], np.float32))
  base = s.render().hdr().copy()
  seg = s.seg().copy()
  floor = seg == seg[0, 2, 32]
  umbra = floor & (base.max(axis=-1) < 0.02 * base[floor].max())
  assert umbra.sum() > 20
  s.r.update_settings(**{"shadows.area_rays": 8})
  soft = s.render().hdr().copy()
  assert np.isfinite(soft).all()
  assert soft[umbra].mean() > 0.2 * base[floor & ~umbra].mean()
