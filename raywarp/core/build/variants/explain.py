"""What a settings object resolves to on a scene (`Renderer.explain()`): every feature the
kernels run with the setting that asked for it and why it is on or off ("auto" choices, settings
the scene or the other settings make moot), the frame's cost class and the kernel tier serving it
(`core/build/variants/tiers.py`).

It reads the resolved `Features` (`core/build/variants/resolve.py`) and whether the light tree
serves the scene (the bake's own rule, `pipeline.baked.light_tree_on`): what it reports is what
compiles and runs, never a second derivation of the rules.
"""

from __future__ import annotations

import dataclasses
from typing import Final, final

from raywarp.core.kernels.abi.features import Features
from raywarp.core.shade.lights.bvh import LIGHT_BVH_MIN_LIGHTS
from raywarp.settings import RenderSettings
from raywarp.settings.fields import REFLECTION_SHADOWS

_REFLECTION_SHADOW_NAMES: Final = {v: k for k, v in REFLECTION_SHADOWS.items()}


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Row:
  """One feature of an `Explanation`.

  Attributes:
    feature: what runs ("shadows", "gi", ...).
    setting: the setting(s) that ask for it, with their values.
    resolved: what runs ("off", "on", a mode or a count).
    why: the reason (the setting itself, the scene's data, or another setting that makes it
      moot); "" when the setting says it all.
  """

  feature: str
  setting: str
  resolved: str
  why: str = ""


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Explanation:
  """What a Renderer's settings resolve to (`explain`; `str()` is a table).

  Attributes:
    cost: the cost class, cheapest first "geometry", "unlit", "fast", "default" or "quality"
      (`cost_class`).
    cost_why: the features that put the frame in that class.
    rows: every feature, in pipeline order.
    kernels: the kernel pipeline serving the settings ("geometry (fixed kernels)" or
      "wavefront (fixed kernels)").
  """

  cost: str
  cost_why: str
  rows: tuple[Row, ...]
  kernels: str = ""

  def row(self, feature: str) -> Row:
    """The row of `feature` (KeyError for an unknown one)."""
    for r in self.rows:
      if r.feature == feature:
        return r
    raise KeyError(feature)

  def __str__(self) -> str:
    """A plain-text table: the cost class, then one line per feature."""
    width = max(len(r.feature) for r in self.rows)
    lines = [f"cost: {self.cost} ({self.cost_why})"]
    if self.kernels:
      lines.append(f"kernels: {self.kernels}")
    for r in self.rows:
      why = f"  -- {r.why}" if r.why else ""
      lines.append(f"  {r.feature:<{width}}  {r.resolved:<12} [{r.setting}]{why}")
    return "\n".join(lines)


def explain(settings: RenderSettings, f: Features, *, light_tree: bool) -> Explanation:
  """The explanation of `settings` resolved to `f` (`Renderer.features`); `light_tree`: the scene's
  lights go through the light tree (`pipeline.baked.light_tree_on`)."""
  cost, why = cost_class(f, settings)
  kernels = "geometry (fixed kernels)" if not f.any_rgb else "wavefront (fixed kernels)"
  return Explanation(cost=cost, cost_why=why, rows=_rows(settings, f, light_tree), kernels=kernels)


def cost_class(f: Features, settings: RenderSettings | None = None) -> tuple[str, str]:
  """(class, reason): "geometry" (no shaded output: no shading is compiled), "unlit" (base colors
  only), "quality" (several samples per pixel or per shadowed light), "default" (traced
  reflections or area-light shading, as `RenderSettings()`), else "fast" (as `FAST`)."""
  if not f.any_rgb:
    return "geometry", "only geometry outputs: no shading"
  if f.unlit:
    return "unlit", 'surfaces.shading="unlit": base colors, no light'
  spp = settings.aa.spp if settings is not None else f.spp
  heavy = [n for n, on in (("aa.spp", spp > 1), ("shadows.samples", f.shadows and f.shadow_samples > 1)) if on]
  if heavy:
    return "quality", " and ".join(f"{n} > 1" for n in heavy)
  medium = [n for n, on in (("reflection rays", f.glossy != 0), ("LTC area lights", f.area_lights)) if on]
  if medium:
    return "default", " and ".join(medium)
  return "fast", "point lights, no reflection ray, one sample"


def _rows(s: RenderSettings, f: Features, tree: bool) -> tuple[Row, ...]:
  """Every feature's row (see `explain`; `tree`: the light tree serves the scene)."""
  if not f.any_rgb:
    moot = "no shaded output: shading is not compiled"
    return (
      Row(feature="traversal", setting=f"performance.traversal={s.performance.traversal!r}", resolved=f.traversal),
      Row(feature="shading", setting=f"outputs={sorted(s.outputs.kinds)}", resolved="off", why=moot),
    )
  return (
    Row(feature="traversal", setting=f"performance.traversal={s.performance.traversal!r}", resolved=f.traversal),
    _auto("textures", "surfaces.textures", s.surfaces.textures, f.textures, "the scene binds a texture"),
    _auto("transparency", "transparency.enabled", s.transparency.enabled, f.transparency, "translucent data in the scene"),
    _lights(s, f, tree),
    _light_tree(s, f, tree),
    _light_grid(s, f, tree),
    _remainder(f, tree),
    _auto("headlight", "lighting.camera_light", s.lighting.camera_light, f.headlight, "the scene authors one"),
    _area_lights(s, f),
    _shadows(s, f),
    _auto("environment", "environment.enabled", s.environment.enabled, f.env_lit, "the scene has a lighting map"),
    _reflections(s, f, tree),
    _gi(s, f),
    _sampling(s, f),
    Row(
      feature="display",
      setting=f"exposure.mode={s.exposure.mode!r}",
      resolved="deferred" if s.deferred_display() else "in kernel",
      why="automatic exposure meters every image" if s.auto_exposure() else "",
    ),
  )


def _auto(feature: str, name: str, value: object, on: bool, reason: str) -> Row:
  """The row of a True / False / "auto" setting resolved to `on`."""
  why = (reason if on else f"not: {reason}") if value == "auto" else ""
  if value is True and not on:
    why = "nothing in the scene uses it"
  return Row(feature=feature, setting=f"{name}={value!r}", resolved="on" if on else "off", why=why)


def _lights(s: RenderSettings, f: Features, tree: bool) -> Row:
  """The light loop: the light count and the per-point cap (`tree`: the light tree serves the
  scene)."""
  setting = f"lighting.max_exact={s.lighting.max_exact!r}"
  if not f.nlight:
    return Row(feature="lights", setting=setting, resolved="0", why="the scene has no light")
  if f.light_cap:
    pick = "the strongest by the light tree's cut" if tree else "the strongest by an unshadowed estimate"
    resolved = f"{f.light_cap} of {f.nlight} exact"
    return Row(feature="lights", setting=setting, resolved=resolved, why=f"{pick}, the rest diffusely")
  why = "no cap" if s.lighting.max_exact is None else "the cap is not below the light count"
  every = "every light of the light tree" if tree else "every light of the point's grid cell" if f.culling else "every light"
  return Row(feature="lights", setting=setting, resolved=f"{f.nlight} exact", why=f"{why}: {every}")


def _light_tree(s: RenderSettings, f: Features, tree: bool) -> Row:
  """The light tree (`lighting.light_bvh`): on, and why."""
  value = s.lighting.light_bvh
  setting = f"lighting.light_bvh={value!r}"
  if tree:
    why = f"more than {LIGHT_BVH_MIN_LIGHTS} lights" if value == "auto" else ""
    return Row(feature="light tree", setting=setting, resolved="on", why=why)
  if value == "auto":
    many = f.nlight > LIGHT_BVH_MIN_LIGHTS
    why = "light footprint fields declared per world" if many else f"not: more than {LIGHT_BVH_MIN_LIGHTS} lights"
    return Row(feature="light tree", setting=setting, resolved="off", why=why)
  return Row(feature="light tree", setting=setting, resolved="off", why="the scene has no light" if value is True else "")


def _light_grid(s: RenderSettings, f: Features, tree: bool) -> Row:
  """The light grid: off where the light tree replaces it, else its "auto" choice."""
  if tree:
    setting = f"lighting.light_grid={s.lighting.light_grid!r}"
    return Row(feature="light grid", setting=setting, resolved="off", why="the light tree replaces it")
  return _auto("light grid", "lighting.light_grid", s.lighting.light_grid, f.culling, "17 lights or more")


def _remainder(f: Features, tree: bool) -> Row:
  """What the light loop adds unshadowed beyond its exact lights: the lights past the cap and the
  grid cell's far field, through the diffuse lobe and the specular albedo
  (`sources.lobe_remainder`)."""
  setting = "lighting.max_exact, lighting.light_grid"
  if not f.nlight:
    return Row(feature="remainder", setting=setting, resolved="none", why="the scene has no light")
  if f.light_cap:
    rest = "the cut's other lights and clusters" if tree else "the lights past the cap"
    if f.culling:
      rest += " and the grid cell's far field"
    return Row(feature="remainder", setting=setting, resolved="unshadowed", why=rest)
  if f.culling:
    return Row(feature="remainder", setting=setting, resolved="unshadowed", why="the grid cell's far field")
  return Row(feature="remainder", setting=setting, resolved="none", why="every light exact")


def _area_lights(s: RenderSettings, f: Features) -> Row:
  """LTC area lights: asked for, and present in the scene."""
  setting = f"lighting.area_lights={s.lighting.area_lights!r}"
  if s.lighting.area_lights == "point":
    return Row(feature="area lights", setting=setting, resolved="point form")
  return Row(
    feature="area lights",
    setting=setting,
    resolved="ltc" if f.area_lights else "off",
    why="" if f.area_lights else "no area light",
  )


def _shadows(s: RenderSettings, f: Features) -> Row:
  """Shadow rays: on, the caster budget, the samples and their targets."""
  sh = s.shadows
  setting = f"shadows.enabled={sh.enabled}, samples={sh.samples}, max_casters={sh.max_casters!r}"
  if not f.shadows or not f.nlight:
    return Row(feature="shadows", setting=setting, resolved="off", why="" if not sh.enabled else _no_light(f))
  parts = [f"{f.shadow_samples} ray(s)"]
  parts.append(f"{f.budget} casters" if f.budget else "every caster")
  targets = "fixed light targets (per frame)" if f.area_lights or f.sun_disc else ""
  why = "the cap covers every potential caster" if sh.max_casters is not None and not f.budget else ""
  return Row(feature="shadows", setting=setting, resolved=", ".join(parts), why="; ".join(w for w in (targets, why) if w))


def _no_light(f: Features) -> str:
  """Why a lit build traces no shadow ray: unlit shading, or a scene without lights."""
  return 'surfaces.shading="unlit"' if f.unlit else "no light"


def _reflections(s: RenderSettings, f: Features, tree: bool) -> Row:
  """Traced reflections, their shadows and the lights of their hits (`reflections.max_exact`)."""
  r = s.reflections
  setting = f"reflections.enabled={r.enabled}, max_exact={r.max_exact!r}"
  if not f.glossy:
    why = "" if not r.enabled else 'surfaces.shading="unlit"' if s.surfaces.shading == "unlit" else "no shaded output"
    return Row(feature="reflections", setting=setting, resolved="off", why=why)
  shadows = _REFLECTION_SHADOW_NAMES[f.reflection_shadows]
  if f.hit_light_cap:
    pick = ", rough or faint hits by the light tree's cluster estimate" if tree else ""
    lights = f"{f.hit_light_cap} of {f.nlight} lights exact at hits{pick}, the rest diffusely"
  else:
    lights = "every light exact at hits" if f.nlight else "no light"
  return Row(feature="reflections", setting=setting, resolved=r.mode, why=f"shadows {shadows}; {lights}")


def _gi(s: RenderSettings, f: Features) -> Row:
  """Probe GI."""
  setting = f"gi.enabled={s.gi.enabled}"
  return Row(feature="gi", setting=setting, resolved="probes" if f.gi else "off")


def _sampling(s: RenderSettings, f: Features) -> Row:
  """Anti-aliasing samples."""
  n = s.aa.spp if f.any_rgb else 1
  return Row(feature="sampling", setting=f"aa.spp={s.aa.spp}", resolved=f"{n}x{n} spp")
