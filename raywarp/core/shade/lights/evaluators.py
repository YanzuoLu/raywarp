"""The per-light evaluators of the light loops (`loop.Evaluators`): punctual lights and LTC
area lights, their unshadowed radiance and their shadow rays."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, NamedTuple, cast, final

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import GeometryFields
from raywarp.core.kernels.generic import compiled_out, concrete, device_generic, specialize
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import ies as ies_lib
from raywarp.core.shade.lights import ltc
from raywarp.core.shade.lights import punctual as lights
from raywarp.core.shade.lights.punctual import Light, Lights, Visibility
from raywarp.core.shade.materials import brdf
from raywarp.core.shade.materials.material import Lobes
from raywarp.core.shade.materials.texture import tex2d_f4

if TYPE_CHECKING:
  from raywarp.core.kernels.lighting import BsdfEval, BsdfEvalSplit

# fmt: off
type Context[C] = Callable[[Lights, Lobes, wp.vec3, wp.vec3, float], C]
type Unshadowed[C] = Callable[[Lights, Light, Lobes, C, wp.vec3, wp.vec3, wp.vec3, float], tuple[wp.vec3, bool]]
type PreparedTerm[C] = Callable[[Lights, Light, Lobes, C, wp.vec3, wp.vec3, wp.vec3, float],
  tuple[wp.vec3, bool, wp.vec3, float]]
type LightVisibility[V] = Callable[[GeometryFields, int, Light, wp.vec3, wp.vec3, wp.vec3, float, int, int, int, int], V]
type LightVisibilityAt = Callable[[GeometryFields, Lights, int, Light, int, wp.vec3, wp.vec3, wp.vec3,
  int, int], Visibility]
type ShadowPass = Callable[[GeometryFields, int, wp.vec3, wp.vec3, float], Visibility]
type _AreaVisibility = Callable[
  [GeometryFields, int, area_lights.AreaLight, wp.vec3, wp.vec3, int, int, int, int], Visibility
]
# fmt: on


@final
class Prepared[C](NamedTuple):
  """A punctual evaluator's prepared term: `term` -> (unshadowed radiance, casts shadows, direction
  to the light, distance), and `visibility`, the shading's shadow rays taking that direction and
  distance."""

  term: PreparedTerm[C]
  visibility: LightVisibility[Visibility]


@final
class Evaluators[C](NamedTuple):
  """Per-light evaluators, their per-point context, and (punctual lights) the prepared term."""

  context: Context[C]
  unshadowed: Unshadowed[C]
  visibility: LightVisibilityAt
  context_type: type[C]
  prepared: Prepared[C] | None = None

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


@wp.func
def _punctual_context(
  # Model:
  _lit: Lights,
  # In:
  _lobes: Lobes,
  _normal: wp.vec3,
  _view: wp.vec3,
  _nov: float,
) -> int:
  """No per-point state (punctual lights)."""
  return 0


@wp.func
def source_widening(
  # In:
  light: Light,
  dist: float,
) -> float:
  """The roughness a light's size adds to the specular lobes of its punctual form (`bsdf_eval`'s
  `widen`, added in quadrature: alpha' = sqrt(alpha^2 + widen^2)): half its angular radius, the GGX
  normal spread that reflects its whole disc (the roughness-widening approximation of sphere
  lights, Karis 2013 "Real Shading in Unreal Engine 4"; in quadrature a lobe much wider than the
  source keeps its peak, as the LTC integral of a small rect shows):
  a mirror shows a lamp, a sun or an emissive panel shaded in point form as a soft spot of its
  size, not a dot, at the same reflected energy. `light.radius`: the emitter's radius [m] (a rect
  or disk: the disc of the same area, `upload/lights`), a directional light's angular radius
  [rad]. A punctual light
  (`shape` NONE: a point or spot, a `treatAsPoint` sphere, a MuJoCo bulb) adds none: its radius
  softens its shadows only."""
  if light.radius <= 0.0:
    return 0.0
  if light.type == wp.static(lights.LIGHT_DIRECTIONAL):
    return 0.5 * light.radius
  if light.shape == wp.static(area_lights.SHAPE_NONE):
    return 0.0
  return 0.5 * light.radius / wp.max(dist, 1.0e-6)


@wp.func(inline=True)
def _gobo_factor(
  # Model:
  lit: Lights,
  # In:
  light: Light,
  l: wp.vec3,
) -> wp.vec3:
  """SpotLight gobo projection texture sample (`light.tex_id >= 0`, `light.type == LIGHT_SPOT`):
  projects outgoing ray `-l` onto `(axis_x, axis_y)` scaled by `tan(outer_angle)`."""
  if light.tex_id < 0 or light.type != wp.static(lights.LIGHT_SPOT) or lit.extras.shape[0] <= 0:
    return wp.vec3(1.0)
  textures = lit.extras[0].textures
  if light.tex_id >= textures.shape[0]:
    return wp.vec3(1.0)
  d_out = -l
  cos_a = wp.dot(d_out, light.dir)
  if cos_a <= 1.0e-5:
    return wp.vec3(0.0)
  cos_o = wp.clamp(light.cos_outer, 1.0e-4, 0.99999)
  tan_o = wp.sqrt(wp.max(1.0 - cos_o * cos_o, 1.0e-6)) / cos_o
  denom = wp.max(cos_a * tan_o, 1.0e-6)
  u = 0.5 + 0.5 * (wp.dot(d_out, light.axis_x) / denom)
  v = 0.5 + 0.5 * (wp.dot(d_out, light.axis_y) / denom)
  if u < 0.0 or u > 1.0 or v < 0.0 or v > 1.0:
    return wp.vec3(0.0)
  c = tex2d_f4(textures[light.tex_id], u, v)
  return wp.vec3(c[0], c[1], c[2])


@specialize
def _make_punctual_split(
  *,
  has_spot: bool,
  bsdf_split: Callable,
  light_visibility: LightVisibility[Visibility],
  visibility: Callable,
  wrapped: bool,
  ies: bool,
  textured_lights: bool,
  light_linking: bool,
  bound: int,
) -> Evaluators[int]:
  """Diffuse/specular split evaluators of `make_punctual`."""
  gate = toggles.bound_on(bound)
  eval_split = cast("BsdfEvalSplit", bsdf_split)

  @wp.func(inline=True)
  def split_term(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    lobes: Lobes,
    _ctx: int,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, wp.vec3, bool, wp.vec3, float]:
    """`(diffuse, specular, casts_shadows, l, dist)` of punctual `light`."""
    if not light.active:
      return wp.vec3(0.0), wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    if wp.static(light_linking):
      if lit.extras.shape[0] > 0 and not bvh_lib.light_linked(lit.extras[0], light.index, lobes.instance_id):
        return wp.vec3(0.0), wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    spotted = False
    if wp.static(has_spot):
      spotted = gate(lit.bits, wp.static(toggles.SCENE_SPOT))
    l, dist, scale = lights.eval_light(light, spotted, point, lit.falloff_floor)
    if wp.static(ies):
      if gate(lit.bits, wp.static(toggles.CLASS_IES)):
        scale = scale * ies_lib.factor(lit.ies, light, l)
    if wp.static(textured_lights):
      if light.tex_id >= 0 and light.type == wp.static(lights.LIGHT_SPOT):
        scale = wp.cw_mul(scale, _gobo_factor(lit, light, l))
    nol = wp.dot(normal, l)
    if wp.length_sq(scale) == 0.0:
      return wp.vec3(0.0), wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    # Thin-walled foliage / leaf translucency: back-lit diffuse `(-nol)/pi * sss_color * base`.
    if lobes.thin_walled and lobes.subsurface_weight > 0.0 and nol < 0.0:
      base_diff = wp.where(wp.length_sq(lobes.thin_walled_diffuse) > 0.0, lobes.thin_walled_diffuse, lobes.diffuse_color)
      trans = brdf.thin_walled_translucency(base_diff, lobes.subsurface_color, lobes.subsurface_weight, nol)
      return wp.cw_mul(trans, scale), wp.vec3(0.0), light.cast_shadow, l, dist
    lit_from = float(0.0)
    if wp.static(wrapped):
      lit_from = -lobes.wrap
    if nol <= lit_from:
      return wp.vec3(0.0), wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    widen = source_widening(light, dist)
    cd, cs = eval_split(lobes, normal, view, nov, l, nol, scale, widen)
    return cd, cs, light.cast_shadow, l, dist

  @wp.func(inline=True)
  def split_unshadowed(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    lobes: Lobes,
    ctx: int,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, wp.vec3, bool]:
    """`(diffuse, specular, casts_shadows)` of punctual `light`."""
    cd, cs, caster, _direction, _distance = split_term(lit, light, lobes, ctx, point, normal, view, nov)
    return cd, cs, caster

  return Evaluators(
    _punctual_context,
    cast("Callable", split_unshadowed),
    visibility,
    int,
    Prepared(cast("Callable", split_term), light_visibility),
  )


@specialize
def make_punctual(  # noqa: C901  # compile-time branches for IES, gobos, and light/shadow linking
  *,
  has_spot: bool,
  bsdf_eval: BsdfEval,
  light_visibility: LightVisibility[Visibility],
  wrapped: bool = False,
  ies: bool = False,
  textured_lights: bool = False,
  light_linking: bool = False,
  bound: int = 0,
  split: bool = False,
):
  """The evaluators of punctual lights (point, spot, directional, cosine, tube point forms; no
  per-point context): the light loop's, and the area-light evaluators' for their punctual lights.

  `bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen)`: the shading's BSDF times
  NoL (`kernels/lighting.make_bsdf_eval`); with `split`, returns `(diffuse, specular)` separately.
  `light_visibility(geo, worldid, light, origin, normal, l, dist, seed, stream, nlight, li)`:
  the shading's shadow rays of a `lights.Light`; `has_spot` as Features; `wrapped`
  (Features.fuzz): a cloth's wrapped diffuse lights it up to NoL = -w (`Lobes.wrap`); `ies`
  (Features.ies): the radiance scale times the light's profile (`shade/lights/ies.py`; the table is
  read only in a profiled light's term: no per-point context). `bound`
  (Features.bound): the IES profiles and the spot cones read the build word's bits
  (`toggles.CLASS_IES`, `SCENE_SPOT`; `toggles.bound_on`).
  """
  gate = toggles.bound_on(bound)
  bsdf_split = cast("BsdfEvalSplit", bsdf_eval)

  @wp.func
  @device_generic
  def visibility[G: GeometryFields](
    # Model:
    geo: G,
    lit: Lights,
    # In:
    worldid: int,
    light: Light,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    seed: int,
    stream: int,
  ):
    """Visibility of punctual `light` from `point` (the shading's shadow rays, from `origin`)."""
    spotted = False
    if wp.static(has_spot):
      spotted = gate(lit.bits, wp.static(toggles.SCENE_SPOT))
    l, dist, _scale = lights.eval_light(light, spotted, point, lit.falloff_floor)
    shadow_origin = origin
    shadow_normal = normal
    if wp.dot(normal, l) < 0.0:
      # Back-side shadow ray offset `-geo_normal * eps` for direct visibility callers on
      # thin-walled surfaces (light loops pass `lobes.back_origin` and `-normal`).
      shadow_origin = 2.0 * point - origin
      shadow_normal = -normal
    if light.type != wp.static(lights.LIGHT_DIRECTIONAL):
      # Target `light.pos` from the lifted `shadow_origin` so shadow rays cannot overshoot past
      # the light into its fixture housing.
      to_light = light.pos - shadow_origin
      d_sh = wp.length(to_light)
      if d_sh > 1.0e-6:
        l = to_light / d_sh
        dist = d_sh
      else:
        dist = 0.0
    return light_visibility(geo, worldid, light, shadow_origin, shadow_normal, l, dist, seed, stream, lit.nlight, li)

  if split:
    return _make_punctual_split(
      has_spot=has_spot,
      bsdf_split=bsdf_split,
      light_visibility=light_visibility,
      visibility=visibility,
      wrapped=wrapped,
      ies=ies,
      textured_lights=textured_lights,
      light_linking=light_linking,
      bound=bound,
    )

  @wp.func(inline=True)
  def term(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    lobes: Lobes,
    _ctx: int,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, bool, wp.vec3, float]:
    """(unshadowed radiance, casts shadows, direction to the light, distance) of `light`: the
    prepared term (`loop.Prepared`), its direction and distance reused by the shadow rays."""
    if not light.active:
      return wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    if wp.static(light_linking):
      if lit.extras.shape[0] > 0 and not bvh_lib.light_linked(lit.extras[0], light.index, lobes.instance_id):
        return wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    spotted = False
    if wp.static(has_spot):
      spotted = gate(lit.bits, wp.static(toggles.SCENE_SPOT))
    l, dist, scale = lights.eval_light(light, spotted, point, lit.falloff_floor)
    if wp.static(ies):
      if gate(lit.bits, wp.static(toggles.CLASS_IES)):
        scale = scale * ies_lib.factor(lit.ies, light, l)
    if wp.static(textured_lights):
      if light.tex_id >= 0 and light.type == wp.static(lights.LIGHT_SPOT):
        scale = wp.cw_mul(scale, _gobo_factor(lit, light, l))
    nol = wp.dot(normal, l)
    if wp.length_sq(scale) == 0.0:
      return wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    # Thin-walled foliage / leaf translucency: back-lit diffuse `(-nol)/pi * sss_color * base`.
    if lobes.thin_walled and lobes.subsurface_weight > 0.0 and nol < 0.0:
      base_diff = wp.where(wp.length_sq(lobes.thin_walled_diffuse) > 0.0, lobes.thin_walled_diffuse, lobes.diffuse_color)
      trans = brdf.thin_walled_translucency(base_diff, lobes.subsurface_color, lobes.subsurface_weight, nol)
      return wp.cw_mul(trans, scale), light.cast_shadow, l, dist
    lit_from = float(0.0)
    if wp.static(wrapped):
      lit_from = -lobes.wrap
    # Behind the surface, or out of the light's range / cone / profile: no light.
    if nol <= lit_from:
      return wp.vec3(0.0), False, wp.vec3(0.0), 0.0
    # The light's size widens its specular lobes (`source_widening`): a sized light is no
    # dot in a mirror.
    widen = source_widening(light, dist)
    return bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen), light.cast_shadow, l, dist

  @wp.func(inline=True)
  def unshadowed(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    lobes: Lobes,
    ctx: int,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, bool]:
    """(unshadowed radiance, casts shadows) of `light`: `term` without its direction and distance
    (the capped and budgeted loops keep no per-slot geometry)."""
    c, caster, _direction, _distance = term(lit, light, lobes, ctx, point, normal, view, nov)
    return c, caster

  return Evaluators(
    _punctual_context,
    unshadowed,
    visibility,
    int,
    Prepared(term, light_visibility),
  )


@specialize
def _make_ies_weight(*, ies: bool, bound: int):
  """ies_weight(lit, light, point) -> IES profile attenuation factor for an area light."""
  gate = toggles.bound_on(bound)

  @wp.func
  def ies_weight(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    point: wp.vec3,
  ) -> float:
    """IES profile attenuation factor for area light `light` at `point` (1 when disabled)."""
    if wp.static(ies):
      if gate(lit.bits, wp.static(toggles.CLASS_IES)) and light.ies != 0:
        target = light.pos
        if light.shape == wp.static(area_lights.SHAPE_TUBE):
          t_proj = wp.clamp(wp.dot(point - light.pos, light.axis_x), -light.half[0], light.half[0])
          target = light.pos + light.axis_x * t_proj
        to_l = target - point
        l_rep = to_l / wp.max(wp.length(to_l), 1.0e-9)
        return ies_lib.factor(lit.ies, light, l_rep)
    return 1.0

  return ies_weight


@specialize
def _make_area_unshadowed_split(
  is_area: Callable,
  ies_weight: Callable,
  punctual_unshadowed: Callable,
  eval_area_plain_split: Callable,
  eval_area_tex_split: Callable,
  *,
  textured_lights: bool,
  light_linking: bool,
):
  """Diffuse/specular split unshadowed evaluator for `make_area_evaluators`."""
  punctual_split = cast("Callable[..., tuple[wp.vec3, wp.vec3, bool]]", punctual_unshadowed)

  @wp.func
  def unshadowed_split(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    lobes: Lobes,
    fr: ltc.Frame,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, wp.vec3, bool]:
    """`(diffuse, specular, casts_shadows)` of `light`."""
    if not is_area(lit, light):
      return punctual_split(lit, light, lobes, 0, point, normal, view, nov)
    if not light.active:
      return wp.vec3(0.0), wp.vec3(0.0), False
    if wp.static(light_linking):
      if lit.extras.shape[0] > 0 and not bvh_lib.light_linked(lit.extras[0], light.index, lobes.instance_id):
        return wp.vec3(0.0), wp.vec3(0.0), False
    ies_w = ies_weight(lit, light, point)
    if ies_w <= 0.0:
      return wp.vec3(0.0), wp.vec3(0.0), False
    a = area_lights.area_of(light)
    if wp.static(textured_lights):
      cd, cs = eval_area_tex_split(lit.extras, a, fr, lobes, point)
    else:
      cd, cs = eval_area_plain_split(a, fr, lobes, point)
    cd = cd * ies_w
    cs = cs * ies_w
    return cd, cs, a.cast_shadow and wp.length_sq(cd + cs) > 0.0

  return unshadowed_split


@specialize
def make_area_evaluators(  # noqa: C901  # compile-time branches for LTC, IES, textures, and linking
  *,
  punctual: Evaluators[int],
  ies: bool,
  shadow_samples: int,
  shadow_pass: ShadowPass,
  tinted: bool,
  clearcoat: bool,
  specular_weight: bool = False,
  layers: tuple[bool, bool, bool, bool] = (False, False, False, False),
  textured_lights: bool = False,
  light_linking: bool = False,
  bound: int = 0,
  switches: int = 0,
  split: bool = False,
):
  """LTC area radiance/visibility with shared punctual evaluators and an LTC-frame context (`ies`:
  Features.ies, a profiled light takes the punctual evaluators). `bound` (Features.bound): the
  area lights and the IES profiles read the build word's bits (`toggles.CLASS_AREA` / `CLASS_IES`):
  with the area bit off every light takes the punctual evaluators and no LTC frame is set up.

  `punctual`: `make_punctual`'s evaluators; `shadow_samples`, `shadow_pass`: the area shadow rays
  (`make_area_visibility`); `tinted`: the visibility is an RGB transmittance (tinted shadows,
  `lights.visibility_ops`); `clearcoat`, `specular_weight` and `layers`
  (Features specular_anisotropy, fuzz, coat_normal, coat_layer): the lobes of the LTC frame and
  integrals (`ltc.make_frame_func`, `area_lights.make_eval_area_light`). A profiled area light is
  shaded in its point form (the punctual evaluators). `switches`: the build's run-time switches
  (the soft shadows' sampling, `make_area_visibility`); `lighting.area_lights="point"` packs the
  lights without their shape (`pack`), so they take the punctual evaluators. `split`: return
  `(diffuse, specular, casts_shadows)` from `unshadowed`."""
  anisotropy, fuzz, coat_normal, coat_layer = layers
  gate = toggles.bound_on(bound)  # the area and IES class bits (`bound`: Features.bound)
  # The material class bits (`bound`) of the area lights' lobes read the word's material copy
  # (`Lobes.bits`).
  ltc_frame = ltc.make_frame_func(
    clearcoat=clearcoat,
    specular_weight=specular_weight,
    anisotropy=anisotropy,
    coat_normal=coat_normal,
    coat_layer=coat_layer,
    fuzz=fuzz,
    bound=bound,
  )
  eval_area = area_lights.make_eval_area_light(
    clearcoat=clearcoat,
    anisotropy=anisotropy,
    fuzz=fuzz,
    coat_normal=coat_normal,
    coat_layer=coat_layer,
    bound=bound,
    split=split,
  )
  eval_area_tex = (
    area_lights.make_eval_area_light_textured(
      clearcoat=clearcoat,
      anisotropy=anisotropy,
      fuzz=fuzz,
      coat_normal=coat_normal,
      coat_layer=coat_layer,
      bound=bound,
      split=split,
    )
    if textured_lights
    else compiled_out
  )
  eval_area_split = cast("area_lights.EvalAreaLightSplit", eval_area)
  eval_area_plain = cast("area_lights.EvalAreaLight", eval_area)
  eval_area_tex_split = cast(
    "Callable[[wp.array1d[lights.LightExtras], area_lights.AreaLight, ltc.Frame, Lobes, wp.vec3], tuple[wp.vec3, wp.vec3]]",
    eval_area_tex,
  )
  eval_area_tex_plain = cast(
    "Callable[[wp.array1d[lights.LightExtras], area_lights.AreaLight, ltc.Frame, Lobes, wp.vec3], wp.vec3]", eval_area_tex
  )
  area_visibility = make_area_visibility(shadow_pass, shadow_samples=shadow_samples, tinted=tinted, soft=(switches, bound))
  VisT, _vis_of = lights.visibility_ops(tinted)
  punctual_unshadowed, punctual_visibility = punctual.unshadowed, punctual.visibility

  @wp.func
  def frame_of(
    # Model:
    lit: Lights,
    # In:
    lobes: Lobes,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> ltc.Frame:
    """The LTC frame of the point (none with the area class bit off)."""
    if gate(lit.bits, wp.static(toggles.CLASS_AREA)):
      return ltc_frame(lit, lobes, normal, view, nov)
    return ltc.Frame()

  @wp.func(inline=True)
  def is_area(
    # Model:
    lit: Lights,
    # In:
    light: Light,
  ) -> bool:
    """Whether `light` takes the LTC terms: an area shape with the area class bit on (IES area
    lights keep LTC evaluation modulated by their IES profile)."""
    area = gate(lit.bits, wp.static(toggles.CLASS_AREA))
    if area:
      area = light.shape != wp.static(area_lights.SHAPE_NONE)
    return area

  ies_weight = _make_ies_weight(ies=ies, bound=bound)

  @wp.func
  @concrete(**{"return": VisT})
  @device_generic
  def visibility[G: GeometryFields](
    # Model:
    geo: G,
    lit: Lights,
    # In:
    worldid: int,
    light: Light,
    li: int,
    point: wp.vec3,
    normal: wp.vec3,
    origin: wp.vec3,
    seed: int,
    stream: int,
  ) -> Visibility:
    """Visibility of `light` (area: sampled points preserving RGB transmittance; punctual: the
    megakernel's rays)."""
    if not is_area(lit, light):
      return punctual_visibility(geo, lit, worldid, light, li, point, normal, origin, seed, stream)
    al = area_lights.area_of(light)
    shadow_origin = origin
    shadow_normal = normal
    if wp.dot(normal, al.center - point) < 0.0 and not area_lights.above_horizon(al, point, normal):
      shadow_origin = 2.0 * point - origin
      shadow_normal = -normal
    return area_visibility(geo, worldid, al, shadow_origin, shadow_normal, seed, stream, lit.nlight, li)

  punctual_prepared = punctual.prepared

  if split:
    unshadowed_split = _make_area_unshadowed_split(
      is_area,
      ies_weight,
      punctual_unshadowed,
      eval_area_split,
      eval_area_tex_split,
      textured_lights=textured_lights,
      light_linking=light_linking,
    )
    if punctual_prepared is not None:
      punctual_split_term = cast("Callable", punctual_prepared.term)

      @wp.func(inline=True)
      def area_term_split(
        # Model:
        lit: Lights,
        # In:
        light: Light,
        lobes: Lobes,
        fr: ltc.Frame,
        point: wp.vec3,
        normal: wp.vec3,
        view: wp.vec3,
        nov: float,
      ) -> tuple[wp.vec3, wp.vec3, bool, wp.vec3, float]:
        """`(diffuse, specular, casts_shadows, l_dir, dist)` reusing punctual `(l_dir, dist)`."""
        if not is_area(lit, light):
          return punctual_split_term(lit, light, lobes, 0, point, normal, view, nov)
        cd, cs, caster = unshadowed_split(lit, light, lobes, fr, point, normal, view, nov)
        return cd, cs, caster, wp.vec3(0.0), 0.0

      return Evaluators(
        frame_of,
        cast("Callable", unshadowed_split),
        visibility,
        ltc.Frame,
        Prepared(cast("Callable", area_term_split), punctual_prepared.visibility),
      )
    return Evaluators(frame_of, cast("Callable", unshadowed_split), visibility, ltc.Frame)

  @wp.func
  def unshadowed(
    # Model:
    lit: Lights,
    # In:
    light: Light,
    lobes: Lobes,
    fr: ltc.Frame,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
  ) -> tuple[wp.vec3, bool]:
    """(unshadowed radiance of `light`, whether it casts shadows)."""
    if not is_area(lit, light):
      return punctual_unshadowed(lit, light, lobes, 0, point, normal, view, nov)
    if not light.active:
      return wp.vec3(0.0), False
    if wp.static(light_linking):
      if lit.extras.shape[0] > 0 and not bvh_lib.light_linked(lit.extras[0], light.index, lobes.instance_id):
        return wp.vec3(0.0), False
    ies_w = ies_weight(lit, light, point)
    if ies_w <= 0.0:
      return wp.vec3(0.0), False
    a = area_lights.area_of(light)
    if wp.static(textured_lights):
      c = eval_area_tex_plain(lit.extras, a, fr, lobes, point) * ies_w
    else:
      c = eval_area_plain(a, fr, lobes, point) * ies_w
    # A light that does not reach the point is no caster: the shadow budget would trace it.
    return c, a.cast_shadow and wp.length_sq(c) > 0.0

  if punctual_prepared is not None:
    punctual_term = punctual_prepared.term

    @wp.func(inline=True)
    def area_term(
      # Model:
      lit: Lights,
      # In:
      light: Light,
      lobes: Lobes,
      fr: ltc.Frame,
      point: wp.vec3,
      normal: wp.vec3,
      view: wp.vec3,
      nov: float,
    ) -> tuple[wp.vec3, bool, wp.vec3, float]:
      """`(radiance, casts_shadows, l_dir, dist)` reusing punctual `(l_dir, dist)` to avoid a
      redundant `punctual.eval_light` at shadow-emission time."""
      if not is_area(lit, light):
        return punctual_term(lit, light, lobes, 0, point, normal, view, nov)
      c, caster = unshadowed(lit, light, lobes, fr, point, normal, view, nov)
      return c, caster, wp.vec3(0.0), 0.0

    return Evaluators(frame_of, unshadowed, visibility, ltc.Frame, Prepared(area_term, punctual_prepared.visibility))

  return Evaluators(frame_of, unshadowed, visibility, ltc.Frame)


@wp.func(inline=True)
def disk_ray(
  # Model:
  light: area_lights.AreaLight,
  # In:
  normal: wp.vec3,
  direction: wp.vec3,
  d: float,
  d2_ref: float,
) -> float:
  """Weight of a shadow ray toward an area-uniform point of a disk (`area_lights.curved_weight`:
  the receiver cosine at `normal` times the point's solid-angle density); rays below the
  receiver's horizon weigh 0."""
  return area_lights.curved_weight(light, wp.max(wp.dot(direction, normal), 0.0), direction, d * d, d2_ref)


def make_area_visibility(
  shadow_pass: ShadowPass,
  *,
  shadow_samples: int,
  tinted: bool = False,
  soft: tuple[int, int] = (0, 0),
):
  """area_visibility(geo, worldid, light, origin, seed, stream, nlight, li) -> visibility (float
  fraction, or RGB transmittance when `tinted` is True).

  `shadow_samples` rays from `origin` (the shading point's `Surface.origin`) to points of the light
  (`area_lights.sample_rect` / `sample_curved`): the fixed pattern (`area_lights.pattern_of`,
  per pixel; one sample: the centre), averaged (a disk's weighted by `disk_ray`, the plain mean
  where every weight is 0); `shadow_pass`: one shadow ray's transmitted visibility
  (`shadows.visibility.make_shadow_pass`: through translucent casters with translucent shadows).
  `soft`: the build's (switches, bound bits): a tier build reading the soft shadows at run time
  (`toggles.SOFT_SHADOWS`) takes the run-time sampling where they are on
  (`_make_switched_area_visibility`).
  """
  compiled = _make_area_visibility(shadow_pass, shadow_samples=shadow_samples, tinted=tinted)
  switches, bound = soft
  if not (switches & toggles.SOFT_SHADOWS or bound & toggles.high(toggles.SOFT_SHADOWS)):
    return compiled
  runtime = _make_runtime_area_visibility(shadow_pass, tinted=tinted)
  return _make_switched_area_visibility(compiled, runtime, toggles.setting(switches, bound), tinted=tinted)


@specialize
def _make_area_visibility(shadow_pass: ShadowPass, *, shadow_samples: int, tinted: bool):
  """`make_area_visibility`'s compiled sampling: `shadow_samples` rays to the fixed pattern."""
  VisT, vis_of = lights.visibility_ops(tinted)

  @wp.func(inline=True)
  def sample(
    # Model:
    light: area_lights.AreaLight,
    # In:
    is_rect: bool,
    rect: area_lights.SphericalRect,
    origin: wp.vec3,
    u: wp.vec2,
  ) -> wp.vec3:
    """Point `u` of the light (a rect through its shared setup `rect`)."""
    if is_rect:
      return area_lights.sample_rect(rect, u)
    return area_lights.sample_curved(light, origin, u)

  @wp.func
  @concrete(**{"return": VisT})
  @device_generic
  def area_visibility[G: GeometryFields](
    # Model:
    geo: G,
    # In:
    worldid: int,
    light: area_lights.AreaLight,
    origin: wp.vec3,
    normal: wp.vec3,
    seed: int,
    stream: int,
    nlight: int,
    li: int,
  ) -> Visibility:
    """Visible fraction / RGB transmittance of area light `li` from a shading point."""
    visible = vis_of(0.0)
    # A disk's rays weighted by their points' solid-angle density (`disk_ray`).
    weighted = vis_of(0.0)
    wsum = float(0.0)
    is_disk = light.shape == wp.static(area_lights.SHAPE_DISK)
    to_c = light.center - origin
    d2_ref = wp.max(wp.dot(to_c, to_c), 1.0e-8)
    pattern = wp.vec3i(0)
    # A rect's solid-angle setup is shared by its samples (one shading point).
    is_rect = light.shape == wp.static(area_lights.SHAPE_RECT)
    rect = area_lights.SphericalRect()
    # One sample: a constant trip count (the loop folds away); more: a run-time one, so that the
    # loop keeps one sampling and shadow-ray site (a constant count is unrolled, a site per sample).
    if wp.static(shadow_samples == 1):
      count = wp.static(shadow_samples)
    else:
      count = int(wp.static(shadow_samples))  # pyrefly: ignore[unnecessary-type-conversion]  # a run-time count: Warp unrolls a constant one
    if wp.static(shadow_samples > 1):
      if is_rect:
        rect = area_lights.rect_of(light, origin)
      pattern = area_lights.pattern_of(seed, stream, nlight, li, count)
    for k in range(count):
      if wp.static(shadow_samples == 1):
        to_target = light.center - origin
        d = wp.length(to_target)
        if d > 0.0 and wp.dot(to_target, normal) <= 0.0:
          to_target = area_lights.horizon_fallback_point(light, normal) - origin
          d = wp.length(to_target)
      else:
        to_target = sample(light, is_rect, rect, origin, area_lights.pattern_point(pattern, k)) - origin
        d = wp.length(to_target)
      # A target at the shading point is reached (no room for an occluder).
      if d <= 0.0 or (wp.static(shadow_samples == 1) and wp.dot(to_target, normal) <= 0.0):
        visible += vis_of(1.0)  # pyrefly: ignore[unsupported-operation]  # both use `tinted`
      else:
        seen = shadow_pass(geo, worldid, origin, to_target / d, d * wp.static(area_lights.SHADOW_END))
        visible += seen  # pyrefly: ignore[unsupported-operation]  # both use `tinted`
        if wp.static(shadow_samples > 1):
          if is_disk:
            w = disk_ray(light, normal, to_target / d, d, d2_ref)
            weighted += seen * w  # pyrefly: ignore[unsupported-operation]  # both use `tinted`
            wsum += w
    if wsum > 0.0:
      return weighted * (1.0 / wsum)
    return visible * (1.0 / float(count))

  return area_visibility


@specialize
def _make_switched_area_visibility(
  compiled: _AreaVisibility, runtime: _AreaVisibility, setting: Callable[[int, int, int], bool], *, tinted: bool
):
  """area_visibility of a tier build reading the soft shadows at run time: the run-time sampling
  (`runtime`) where its `toggles.SOFT_SHADOWS` setting is on, its own compiled
  sampling (`compiled`) elsewhere."""
  VisT, _vis_of = lights.visibility_ops(tinted)

  @wp.func
  @concrete(**{"return": VisT})
  @device_generic
  def area_visibility[G: GeometryFields](
    # Model:
    geo: G,
    # In:
    worldid: int,
    light: area_lights.AreaLight,
    origin: wp.vec3,
    normal: wp.vec3,
    seed: int,
    stream: int,
    nlight: int,
    li: int,
  ) -> Visibility:
    """Visible fraction / RGB transmittance of area light `li` (switched sampling)."""
    if setting(geo.rt.flags, geo.bits2, wp.static(toggles.SOFT_SHADOWS)):
      return runtime(geo, worldid, light, origin, normal, seed, stream, nlight, li)
    return compiled(geo, worldid, light, origin, normal, seed, stream, nlight, li)

  return area_visibility


@specialize
def _make_runtime_area_visibility(shadow_pass: ShadowPass, *, tinted: bool):
  """`make_area_visibility`'s run-time sampling: `Toggles.shadow_samples` rays to the fixed pattern
  (one sample: the centre)."""
  VisT, vis_of = lights.visibility_ops(tinted)

  @wp.func
  @concrete(**{"return": VisT})
  @device_generic
  def area_visibility[G: GeometryFields](
    # Model:
    geo: G,
    # In:
    worldid: int,
    light: area_lights.AreaLight,
    origin: wp.vec3,
    normal: wp.vec3,
    seed: int,
    stream: int,
    nlight: int,
    li: int,
  ) -> Visibility:
    """Visible fraction / RGB transmittance of area light `li` from a shading point."""
    count = geo.rt.shadow_samples
    centre = count == 1
    visible = vis_of(0.0)
    # A disk's rays weighted by their points' solid-angle density (`disk_ray`).
    weighted = vis_of(0.0)
    wsum = float(0.0)
    is_disk = light.shape == wp.static(area_lights.SHAPE_DISK)
    to_c = light.center - origin
    d2_ref = wp.max(wp.dot(to_c, to_c), 1.0e-8)
    pattern = wp.vec3i(0)
    is_rect = light.shape == wp.static(area_lights.SHAPE_RECT)
    rect = area_lights.SphericalRect()
    if not centre and is_rect:
      rect = area_lights.rect_of(light, origin)
    if not centre:
      pattern = area_lights.pattern_of(seed, stream, nlight, li, count)
    for k in range(count):
      to_target = light.center - origin
      if not centre:
        u = area_lights.pattern_point(pattern, k)
        if is_rect:
          to_target = area_lights.sample_rect(rect, u) - origin
        else:
          to_target = area_lights.sample_curved(light, origin, u) - origin
      d = wp.length(to_target)
      if centre and d > 0.0 and wp.dot(to_target, normal) <= 0.0:
        to_target = area_lights.horizon_fallback_point(light, normal) - origin
        d = wp.length(to_target)
      if d <= 0.0 or (centre and wp.dot(to_target, normal) <= 0.0):
        visible += vis_of(1.0)  # pyrefly: ignore[unsupported-operation]  # both use `tinted`
      else:
        seen = shadow_pass(geo, worldid, origin, to_target / d, d * wp.static(area_lights.SHADOW_END))
        visible += seen  # pyrefly: ignore[unsupported-operation]  # both use `tinted`
        if is_disk and not centre:
          w = disk_ray(light, normal, to_target / d, d, d2_ref)
          weighted += seen * w  # pyrefly: ignore[unsupported-operation]  # both use `tinted`
          wsum += w
    if wsum > 0.0:
      return weighted * (1.0 / wsum)
    return visible * (1.0 / float(count))

  return area_visibility
