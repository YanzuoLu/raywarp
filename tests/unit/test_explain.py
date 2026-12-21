"""`Renderer.explain()`: the cost class of every recipe and the reasons of "auto" choices, read
from the resolved Features."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import MakeScene, recipe

import raywarp as rw
from raywarp.core.build.variants.explain import Explanation

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>
    <geom type="box" size="0.3 0.3 0.3" pos="0 0 0.3" rgba="1 0 0 1"/>
    <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
  </worldbody>
</mujoco>
"""

# Recipe (`conftest.recipe`) -> its cost class on a scene with one point light (no area light: the
# default's class comes from its reflection rays).
_COST = {
  "unlit_fast": "unlit",
  "fast": "fast",
  "default": "default",
  "quality": "quality",
  "reference": "quality",
  "rtx_look": "default",
}


def _explain(scene: MakeScene, settings: rw.RenderSettings) -> Explanation:
  s = scene(XML, cam_res=(8, 8))
  r = rw.Renderer(s.scene, nworld=1, cameras=[s.scene.cameras["cam"]], resolution=(8, 8), settings=settings)
  try:
    return r.explain()
  finally:
    r.close()


@pytest.mark.parametrize("name", list(_COST))
def test_every_recipe_has_its_cost_class(scene: MakeScene, name: str) -> None:
  e = _explain(scene, recipe(name).replace(gi={"enabled": False}))
  assert e.cost == _COST[name], str(e)
  assert e.cost_why and str(e).startswith(f"cost: {e.cost}")


def test_geometry_outputs_compile_no_shading(scene: MakeScene) -> None:
  e = _explain(scene, recipe("default").replace(outputs=rw.Outputs.of("depth", "seg"), gi={"enabled": False}))
  assert e.cost == "geometry" and e.row("shading").resolved == "off"


def test_auto_choices_say_why(scene: MakeScene) -> None:
  """The scene has no texture, no area light and one light: textures "auto" is off for that
  reason, the light grid stays off below 8 lights, the cap does not bind."""
  e = _explain(scene, recipe("default").replace(gi={"enabled": False}))
  textures = e.row("textures")
  assert textures.resolved == "off" and textures.why.startswith("not:")
  assert e.row("light grid").resolved == "off"
  assert e.row("lights").resolved == "1 exact"
  assert e.row("area lights").resolved == "off" and e.row("area lights").why == "no area light"
  assert e.row("shadows").resolved == "1 ray(s), every caster"
  assert e.row("display").resolved == "deferred"


def test_unlit_and_lightless_rows_name_their_cause(scene: MakeScene) -> None:
  """Unlit shading turns shadows and reflections off for that reason (the rows said "no light" and
  "no shaded output"); a lit scene without lights traces no shadow ray (the row said "on")."""
  e = _explain(scene, recipe("default").replace(surfaces={"shading": "unlit"}, gi={"enabled": False}))
  assert e.row("shadows").why == e.row("reflections").why == 'surfaces.shading="unlit"'
  dark = scene(XML.replace('<light pos="0 0 3" dir="0 0 -1"/>', ""), cam_res=(8, 8))
  r = rw.Renderer(dark.scene, nworld=1, cameras=[dark.scene.cameras["cam"]], resolution=(8, 8), settings=recipe("default"))
  try:
    row = r.explain().row("shadows")
  finally:
    r.close()
  assert (row.resolved, row.why) == ("off", "no light")


def _many_lights(nlight: int, **settings: object) -> Explanation:
  """The explanation of a host scene of `nlight` point lights over a floor (`settings` replaced
  in the balanced recipe)."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("box", size=(3.0, 3.0, 0.05), material=grey, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  for k in range(nlight):
    b.add_light(rw.Light.point((0.02 * k - 1.0, 0.0, 1.0), intensity=0.1))
  base = rw.RenderSettings.balanced().replace(**{"performance.traversal": "software", "gi.enabled": False})
  r = rw.Renderer(
    rw.upload(b.build(), device="cpu"),
    nworld=1,
    cameras=[rw.CameraSpec()],
    resolution=(8, 8),
    settings=base.replace(**settings),
  )
  try:
    return r.explain()
  finally:
    r.close()


def test_uncapped_light_tree_reports_every_light_exact() -> None:
  """Above `LIGHT_BVH_MIN_LIGHTS` "auto" lights through the tree, which replaces the grid; uncapped,
  every light is exact and nothing is left to the remainder."""
  e = _many_lights(130, **{"lighting.max_exact": None, "reflections.max_exact": None})
  assert (e.row("light tree").resolved, e.row("light tree").why) == ("on", "more than 128 lights")
  assert (e.row("light grid").resolved, e.row("light grid").why) == ("off", "the light tree replaces it")
  assert (e.row("lights").resolved, e.row("lights").why) == ("130 exact", "no cap: every light of the light tree")
  assert (e.row("remainder").resolved, e.row("remainder").why) == ("none", "every light exact")
  assert e.row("reflections").why.endswith("every light exact at hits")


def test_capped_light_tree_reports_its_cut_and_remainder() -> None:
  """A cap through the tree: the cap's count exact, the rest of the cut unshadowed."""
  e = _many_lights(130, **{"lighting.max_exact": 4, "reflections.max_exact": 2})
  assert e.row("lights").resolved == "4 of 130 exact"
  assert e.row("lights").why == "the strongest by the light tree's cut, the rest diffusely"
  assert e.row("remainder").resolved == "unshadowed"
  assert e.row("remainder").why == "the cut's other lights and clusters"
  assert "2 of 130 lights exact at hits" in e.row("reflections").why


def test_uncapped_grid_reports_its_far_field() -> None:
  """Below the tree's threshold "auto" builds the grid: every light of the point's cell exact, the
  cell's far field unshadowed; a forced tree replaces it."""
  e = _many_lights(20, **{"lighting.max_exact": None})
  assert (e.row("light tree").resolved, e.row("light tree").why) == ("off", "not: more than 128 lights")
  assert e.row("light grid").resolved == "on"
  assert e.row("lights").why == "no cap: every light of the point's grid cell"
  assert (e.row("remainder").resolved, e.row("remainder").why) == ("unshadowed", "the grid cell's far field")
  forced = _many_lights(20, **{"lighting.max_exact": None, "lighting.light_bvh": True})
  assert (forced.row("light tree").resolved, forced.row("light tree").why) == ("on", "")
  assert forced.row("light grid").why == "the light tree replaces it"
  assert forced.row("lights").why == "no cap: every light of the light tree"
