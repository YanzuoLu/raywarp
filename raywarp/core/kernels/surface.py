"""How a surface a camera ray hits is colored: the light it reflects from the environment (split-
sum IBL, GI probes, the traced glossy reflection) and the lights (direct lights,
headlight), plus its own emission.

  env_radiance                  the environment seen by a ray (backgrounds, probe rays)
  make_indirect                 the occluded split-sum ambient radiance with the traced glossy
                                reflection, under the coat and fuzz (`kernels/ambient.py`)
  make_shade_surface            the outgoing radiance of a shaded hit (`shade_surface`)
  shade_unlit                   the same for `surfaces.shading="unlit"`
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels import ambient, reflections
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import GeometryFields
from raywarp.core.kernels.abi.structs import EnvFields, EnvironmentArrays, Params, ParamsFields
from raywarp.core.kernels.abi.tables import batched1d, exposure_at
from raywarp.core.kernels.ambient import horizon_fade
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.post.grading import color
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.material import Lobes, MaterialTables, Surface
from raywarp.core.shade.reflections import fade as refl_fade
from raywarp.scene.model.shader_graph import RAY_DIFFUSE, RAY_REFLECTION

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Floor of the environment background's mip level argument (log2 of a texel count).
_MIN_TEXELS: Final = 1.0e-8


@wp.func(inline=True)
def env_lod(
  # Model:
  radiance: wp.Texture2D,
  # In:
  spread: float,
) -> float:
  """Mip level of environment radiance map `radiance` whose texels match a ray cone of angular
  `spread` (uses this map's width rather than the max width across a per-world bank)."""
  return wp.log2(wp.max(spread * float(radiance.width) * wp.static(1.0 / (2.0 * wp.pi)), wp.static(_MIN_TEXELS)))


@wp.func
@device_generic
def world_env_radiance[E: EnvFields](env: E, worldid: int, direction: wp.vec3, spread: float, ray_kind: int) -> wp.vec3:
  """World graph radiance: sum its static and sampled animated terms for one ray query."""
  yaw = batched1d(env.env_yaw, worldid)
  value = wp.vec3(0.0)
  for basis in range(env.world_ray_maps.shape[0]):
    e, scale = kernel_structs.env_ray_term(env, worldid, ray_kind, basis)
    if e >= 0 and scale > 0.0:
      rad = env.env_radiance[e]
      value += envmap.sample_radiance(rad, direction, yaw, env_lod(rad, spread)) * scale
  return value


@wp.func
@device_generic
def env_radiance[E: EnvFields, P: ParamsFields](
  # Model:
  env: E,
  _p: P,
  # In:
  worldid: int,
  direction: wp.vec3,
  spread: float,
) -> wp.vec3:
  """Environment radiance seen along `direction` by a ray cone of angular `spread` (the mip
  level whose texels match the cone) for diffuse and probe rays."""
  if env.world_ray_maps.shape[0] > 0:
    return world_env_radiance(env, worldid, direction, spread, wp.static(RAY_DIFFUSE | RAY_REFLECTION))
  e, yaw, scale = kernel_structs.env_lookup(env, worldid)
  rad = env.env_radiance[e]
  return envmap.sample_radiance(rad, direction, yaw, env_lod(rad, spread)) * scale


@wp.func(inline=True)
def _wrapped_diffuse_albedo(lobes: Lobes, nov: float) -> wp.vec3:
  """Effective diffuse albedo modulated by cloth wrap tint when `lobes.wrap > 0`."""
  if lobes.wrap <= 0.0:
    return lobes.diffuse_color
  tint = lobes.wrap_tint + wp.vec3(nov)
  tint = wp.vec3(wp.clamp(tint[0], 0.0, 1.0), wp.clamp(tint[1], 0.0, 1.0), wp.clamp(tint[2], 0.0, 1.0))
  return wp.cw_mul(lobes.diffuse_color, tint)


@specialize
def make_deferred_indirect(f: Features, *, traced: bool):  # noqa: C901, PLR0915 (deferred indirect + reflection setup)
  """Trace-free indirect shading plus deferred reflection ray setup (for trace-last and wavefront).

  Returns deferred_indirect(env, p, worldid, lobes, surface, point, normal, view, nov, spread,
  seed, stream) ->
  (indirect_env, base_w, base_dir, base_spread, base_unoccluded, base_weight,
   coat_w, coat_dir, coat_normal, coat_spread, coat_unoccluded, coat_weight,
   diff_irrad, diff_albedo).
  """
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  lobe_ambient = ambient.make_lobe_ambient(f)
  base_ambient = ambient.make_base_ambient(f)
  deferred_layered = ambient.make_deferred_layered_ambient(f)
  prepare_dominant = reflections.make_prepare_dominant_ray(anisotropy=f.specular_anisotropy, bound=f.bound)
  layered = f.clearcoat or f.fuzz
  layered_coat = f.coat_layer or f.coat_normal
  clearcoat = f.clearcoat
  anisotropy = f.specular_anisotropy
  wrapped = f.fuzz
  horizon = f.horizon_fade
  gate = toggles.bound_on(f.bound)
  field = toggles.bound_on(f.bound, high=True)

  @wp.func
  def deferred_indirect(  # noqa: C901  # deferred indirect + smooth reflection fade setup
    # Model:
    env: EnvironmentArrays,
    p: Params,
    # In:
    worldid: int,
    lobes: Lobes,
    surface: Surface,
    point: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    spread: float,
    seed: int,
    stream: int,
  ) -> tuple[
    wp.vec3,
    float,
    wp.vec3,
    float,
    wp.vec3,
    wp.vec3,
    float,
    wp.vec3,
    wp.vec3,
    float,
    wp.vec3,
    wp.vec3,
    wp.vec3,
    wp.vec3,
  ]:
    """Non-traced ambient radiance, deferred base/coat reflection rays, and SVGF diffuse terms."""
    ao_micro = surface.occlusion
    mbao = (p.lighting_flags & wp.static(kernel_structs.FLAG_MULTI_BOUNCE_AO)) != 0 and ao_micro < 0.9999
    ao_in = wp.where(mbao, 1.0, ao_micro)
    fill, irradiance, probes, _sky_seen = diffuse_ambient(
      env, worldid, point, surface.ambient_normal, surface.outward, ao_in
    )
    if mbao:
      irradiance = wp.cw_mul(irradiance, ambient.multi_bounce_ao(ao_micro, lobes.diffuse_color))
    spec_normal = normal
    if wp.static(anisotropy):
      if gate(lobes.bits, wp.static(toggles.CLASS_LAYERS)) and field(lobes.bits2, wp.static(toggles.LAYER_ANISOTROPY)):
        spec_normal = material.bent_normal(lobes, normal, view)
    specular, unoccluded = lobe_ambient(
      env,
      worldid,
      point,
      spec_normal,
      surface.outward,
      view,
      nov,
      lobes.alpha,
      lobes.perceptual_roughness,
      fill,
      probes,
      ao_micro,
      spread,
    )
    base_w = float(0.0)
    base_dir = wp.vec3(0.0)
    base_spread = spread
    base_shown = float(0.0)
    if wp.static(traced):
      base_w, base_dir, base_spread = prepare_dominant(p, lobes, surface.outward, normal, view, spread, seed, stream)
      if base_w > 0.0:
        base_w = refl_fade.smooth_reflection_weight(
          base_w,
          lobes.perceptual_roughness,
          p.reflection_max_roughness,
          p.reflection_fade_roughness,
          wp.dot(base_dir, surface.outward),
        )
        if base_w > 0.0:
          base_w = refl_fade.cull_low_weight(
            base_w,
            color.luminance(wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)),
            p.reflection_min_weight,
          )
      if base_w > 0.0:
        base_shown = ambient.specular_occlusion(nov, ao_micro, lobes.alpha) * base_w
        specular = specular * (1.0 - base_w)
    h_base = float(1.0)
    if wp.static(horizon):
      if gate(lobes.bits, wp.static(toggles.SCENE_HORIZON_FADE)):
        h_base = horizon_fade(view, normal, surface.outward)
        specular = specular * h_base
    diff_albedo = _wrapped_diffuse_albedo(lobes, nov) if wp.static(wrapped) else lobes.diffuse_color
    base = base_ambient(lobes, nov, irradiance, specular)
    if lobes.thin_walled and lobes.subsurface_weight > 0.0:
      _bfill, back_irr, _bprobes, _bsky = diffuse_ambient(
        env, worldid, point, -surface.ambient_normal, -surface.outward, ao_micro
      )
      trans_coupling = wp.where(
        wp.length_sq(lobes.thin_walled_diffuse) > 0.0, lobes.thin_walled_diffuse, wp.vec3(1.0 - lobes.metallic)
      )
      trans_tint = wp.cw_mul(trans_coupling, lobes.subsurface_color) * wp.clamp(lobes.subsurface_weight, 0.0, 1.0)
      base = base + wp.cw_mul(back_irr, trans_tint)
    base_spec_gain = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp) * (base_shown * h_base)

    coat_w = float(0.0)
    coat_dir = wp.vec3(0.0)
    coat_normal = normal
    coat_spread = spread
    coat_unoccluded = wp.vec3(0.0)
    coat_weight = wp.vec3(0.0)
    radiance = base
    base_weight = base_spec_gain
    if wp.static(layered):
      if gate(lobes.bits, wp.static(toggles.CLASS_COAT | toggles.CLASS_LAYERS)):
        if wp.static(traced and clearcoat):
          if gate(lobes.bits, wp.static(toggles.CLASS_COAT)) and lobes.coat > 0.0:
            if wp.static(layered_coat):
              if gate(lobes.bits, wp.static(toggles.CLASS_LAYERS)):
                coat_normal = lobes.coat_normal
            coat_w, coat_dir, coat_spread = reflections.prepare_coat_ray(p, lobes, surface.outward, coat_normal, view, spread)
            if coat_w > 0.0:
              coat_w = refl_fade.smooth_reflection_weight(
                coat_w,
                lobes.coat_roughness,
                p.reflection_max_roughness,
                p.reflection_fade_roughness,
                wp.dot(coat_dir, surface.outward),
              )
              if coat_w > 0.0:
                coat_w = refl_fade.cull_low_weight(coat_w, lobes.coat_albedo, p.reflection_min_weight)
        radiance, base_weight, coat_unoccluded, coat_weight = deferred_layered(
          env, worldid, lobes, surface, point, normal, view, nov, fill, probes, spread, base, base_spec_gain, coat_w
        )
    return (
      radiance,
      base_w,
      base_dir,
      base_spread,
      unoccluded,
      base_weight,
      coat_w,
      coat_dir,
      coat_normal,
      coat_spread,
      coat_unoccluded,
      coat_weight,
      irradiance,
      diff_albedo,
    )

  return deferred_indirect


@wp.func
def coat_emission(
  # In:
  lobes: Lobes,
  emissive: wp.vec3,
) -> wp.vec3:
  """Emission under an OpenPBR coat: lerp(1, T_coat, C) E (OpenPBR 1.1; T along the view twice:
  the emitted light crosses the coat once, T^(1 / mu_o') with T² = coat_color)."""
  if lobes.coat > 0.0 and lobes.coat_openpbr:
    t2 = material.coat_transmittance(lobes.coat_color, lobes.coat_ior, lobes.coat_nov, lobes.coat_nov)
    single = wp.vec3(wp.sqrt(t2[0]), wp.sqrt(t2[1]), wp.sqrt(t2[2]))  # T^(1 / mu_o')
    return wp.cw_mul(emissive, wp.vec3(1.0 - lobes.coat) + single * lobes.coat)
  return emissive


@wp.func
@device_generic
def shade_unlit[G: GeometryFields, M: MaterialTables](
  # Model:
  _geo: G,
  _lit: Lights,
  env: EnvironmentArrays,
  p: Params,
  # In:
  worldid: int,
  _mats: M,
  surface: Surface,
  _point: wp.vec3,
  _normal: wp.vec3,
  _view: wp.vec3,
  _footprint: float,
  _spread: float,
  _headlight_dir: wp.vec3,
  _seed: int,
  _stream: int,
) -> wp.vec3:
  """shade_surface(...) of `surfaces.shading="unlit"` (`make_shade_surface`'s signature): the
  surface's base color as display-relative radiance, plus its emission as a lit render shows it
  (lamps and emissive panels stay visible to a policy; `Params.relative_emission`). No light,
  shadow, environment, GI or reflection term (`canonical.canonical` collapses their Features); the
  other arguments are unused."""
  exposure = exposure_at(env.exposure, worldid)
  if p.relative_emission != 0:
    return (surface.base_color + surface.emissive) / exposure
  return surface.base_color / exposure + surface.emissive

