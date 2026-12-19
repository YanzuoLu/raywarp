"""Traced glossy reflections (`reflections.enabled`): smooth surfaces
reflect what one traced ray sees instead of the prefiltered environment.

The split-sum specular term of a shading point is `L_spec x spec_albedo x energy_comp`, with
`L_spec` the occluded prefiltered environment along the GGX dominant direction. Where the surface
is smooth enough, `L_spec` is replaced by the radiance of one traced ray:

  w_r    = saturate((r_max - r) / (r_max - r_fade))     r: perceptual roughness
  w_r   *= c^2 / (alpha^2 + c^2)                         "dominant" only: the lobe's core share
  faded specular weight s = w_r * lum(spec_albedo * energy_comp)
  w_r *= smoothstep(min_weight / 2, min_weight, s)   (unless min_weight is zero)
  L_spec = mix(L_env, L_ray x spec_ao, w_r)          spec_ao: of the material's AO only

so the result keeps the DFG specular albedo (energy-consistent with direct lights and the DFG
LUT) and fades continuously to the environment term between `r_fade` and `r_max`.

* "dominant": the ray follows the dominant direction normalize(mix(r, n, alpha^2)) (Filament); the
  hit's textures are read through a ray cone widened by the lobe, spread + 2 alpha (Akenine-Moller
  ray cones), so they blur with roughness. One ray has no blur of the geometry it sees, so it
  stands for the lobe's sharp core only: w_r is scaled by the core's share of the GGX NDF,
  c^2 / (alpha^2 + c^2) (its slope CDF at slope c = `CORE_SLOPE`), and the rest of the lobe keeps
  the blurred environment term (a sharp core over a blurred tail, as GGX's own long-tailed
  shape). Deterministic.

Emissive panels that are also active lights (`Materials.instance_emitter_light`, the map GI probe
rays use too; compiled in with area lights as `light_panels`): the shading point's LTC term
already integrates the panel over the whole specular lobe, so a reflection ray that hits the panel
takes no emission from it (it would count the panel twice).

The reflection hit is shaded cheaply (`make_glossy`): emission, direct lights (unshadowed unless
`reflections.shadows`, then with the scene's shadow rays and budget), the headlight, and the
camera hits' ambient terms (`kernels/ambient.make_hit_ambient`: the diffuse irradiance, the
specular lobes' prefiltered environment about the hit's normal, the coat and fuzz); no further
reflection, no translucency (a translucent hit blends the environment by its opacity). Rays that
leave the scene see the unoccluded environment (by definition they saw the sky).

Directional lights at a hit without sun shadow rays (reflections.shadows "off") take the hit's
sky visibility as theirs (`sun_visibility`: the GI's cosine-weighted sky
fraction about the hit's normal, no ray): unshadowed, the sun lit every indoor wall a reflection
saw (steel table legs glowed in a room with a sunlit window). Outdoors the fraction about a
normal above the horizon is at least 1/2 (an open ground hides at most the lower half of the
hemisphere), so twice it, capped at 1, leaves open surfaces fully sunlit; a sunlit patch indoors
keeps only the share of sky its window shows (dimmer than a shadow ray would leave it).
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels import lighting
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import GeometryFields
from raywarp.core.kernels.abi.structs import ReflectParamsFields
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.post.grading import color
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import brdf, material
from raywarp.core.shade.materials.material import Lobes, MaterialTables
from raywarp.core.trace.rays import seeds

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Faded specular albedo luminance below which a traced reflection fades out (to zero at half of
# it, skipping its ray): kept low (0.005) so dielectric puddles (F0 ~ 0.04) fade smoothly into
# prefiltered IBL/GI without a hard binary cutout cliff while truly invisible rays still skip.
MIN_WEIGHT: Final = 0.005
# Golden-ratio uint32 stream mixer for VNDF Cranley-Patterson rotation (avoids int32 overflow).
_GOLDEN_U32: Final = wp.constant(wp.uint32(0x9E3779B9))
# The half-vector slope (tan theta_h) out to which the dominant ray stands for a GGX lobe: its
# sharp core (`core_share`). The NDF holds half its projected mass within slope alpha, so a lobe
# of alpha 0.026 (perceptual roughness 0.16) is half core, half the blurred environment term: a
# chrome mirror (0.05) stays a 99.1 % mirror and wet puddles (0.08-0.10) keep 87-94 %, while honed
# floors / brushed steel (0.20-0.30) blend smoothly into prefiltered IBL/GI (30 %, 15 %, 8 %)
# instead of showing razor-sharp mirror cutouts. `alpha` includes specular anti-aliasing widening
# (`shade/materials/evaluate._specular_aa`), so small curved mirrors far from the camera blur too.
CORE_SLOPE: Final = 0.026
# Reflected directions closer to the tangent plane than this are left to the environment term.
_MIN_NOL: Final = 1.0e-4
# A hit's sun visibility per unit of its sky fraction seen (`sun_visibility`): the inverse of the
# least sky fraction a normal above the horizon sees over an open ground, (1 + sin(elevation)) / 2.
SKY_TO_SUN: Final = 2.0
# Runtime `Params.rt.glossy` code for 1-spp GGX VNDF spherical-cap sampling (`resolve.GLOSSY_VNDF`).
GLOSSY_VNDF: Final = 2
# Display-relative luminance ceiling for 1-spp VNDF indirect reflection firefly soft-clamp.
VNDF_CLAMP_LUM: Final = 10.0


@wp.func(inline=True)
def soft_clamp_vndf(
  # In:
  radiance: wp.vec3,
  exposure: float,
) -> wp.vec3:
  """Hue-preserving C1 luminance soft-clamp (`lum_max = VNDF_CLAMP_LUM` display-relative) for
  1-spp VNDF indirect reflections: identity below `0.5 * lum_max`, smoothly compresses extreme
  specular fireflies toward `lum_max` while preserving average energy."""
  lum = color.luminance(radiance)
  lum_max = wp.static(VNDF_CLAMP_LUM) / wp.max(exposure, 1.0e-6)
  knee = 0.5 * lum_max
  if lum <= knee:
    return radiance
  excess = lum - knee
  clamped = knee + (knee * excess) / (knee + excess)
  return radiance * (clamped / lum)


@wp.func
@device_generic
def trace_weight[P: ReflectParamsFields](
  # In:
  p: P,
  perceptual_roughness: float,
) -> float:
  """w_r: 1 below the fade roughness, 0 above the maximum, linear in between."""
  span = p.reflection_max_roughness - p.reflection_fade_roughness
  if span <= 0.0:
    return wp.where(perceptual_roughness < p.reflection_max_roughness, 1.0, 0.0)
  return wp.clamp((p.reflection_max_roughness - perceptual_roughness) / span, 0.0, 1.0)


@wp.func(inline=True)
def core_share(
  # In:
  alpha: float,
) -> float:
  """The share of a GGX lobe of roughness `alpha` that one ray along its dominant direction
  stands for: the NDF's projected mass within half-vector slope `CORE_SLOPE` of the normal,
  CORE_SLOPE^2 / (alpha^2 + CORE_SLOPE^2) (the GGX slope CDF; module doc)."""
  core = wp.static(CORE_SLOPE * CORE_SLOPE)
  return core / (alpha * alpha + core)


@wp.func(inline=True)
@device_generic
def shown_weight[P: ReflectParamsFields](
  # In:
  p: P,
  lobes: Lobes,
  share: float,
) -> float:
  """Roughness blend with a continuous low-contribution transition to the environment; `share`
  scales the traced ray's part of it (`core_share` for the dominant ray, 1 for a lobe sample).

  Above `MIN_WEIGHT` retain the full blend. Below it, introduce weaker rays smoothly down
  to half the threshold; a hard cutoff here turns textured roughness into binary patches. This
  adds rays but never attenuates a contribution that the previous hard cutoff traced.
  """
  if p.rt.glossy == 0:
    return 0.0  # reflections off at run time (a tier build compiles them)
  w = trace_weight(p, lobes.perceptual_roughness) * share
  if w <= 0.0:
    return 0.0
  contribution = w * color.luminance(wp.cw_mul(lobes.spec_albedo, lobes.energy_comp))
  if contribution <= 0.0:
    return 0.0
  threshold = p.reflection_min_weight
  if threshold > 0.0 and contribution < threshold:
    blend = wp.clamp(2.0 * contribution / threshold - 1.0, 0.0, 1.0)
    w *= blend * blend * (3.0 - 2.0 * blend)
  return w


@wp.func(inline=True)
@device_generic
def coat_shown_weight[P: ReflectParamsFields](
  # In:
  p: P,
  lobes: Lobes,
  share: float,
) -> float:
  """Traced reflection weight of the clearcoat lobe (`shown_weight` using `coat_roughness` and
  `coat_albedo`; zero when reflections are off or `coat <= 0`)."""
  if p.rt.glossy == 0 or lobes.coat <= 0.0:
    return 0.0
  w = trace_weight(p, lobes.coat_roughness) * share
  if w <= 0.0:
    return 0.0
  contribution = w * lobes.coat_albedo
  if contribution <= 0.0:
    return 0.0
  threshold = p.reflection_min_weight
  if threshold > 0.0 and contribution < threshold:
    blend = wp.clamp(2.0 * contribution / threshold - 1.0, 0.0, 1.0)
    w *= blend * blend * (3.0 - 2.0 * blend)
  return w


@wp.func(inline=True)
@device_generic
def prepare_coat_ray[P: ReflectParamsFields](
  # In:
  p: P,
  lobes: Lobes,
  outward: wp.vec3,
  coat_normal: wp.vec3,
  view: wp.vec3,
  spread: float,
) -> tuple[float, wp.vec3, float]:
  """(weight, ray direction, widened cone spread) for a clearcoat reflection ray (0: skip)."""
  alpha = lobes.coat_alpha
  w = coat_shown_weight(p, lobes, core_share(alpha))
  if w <= 0.0:
    return 0.0, wp.vec3(0.0), spread
  d = brdf.dominant_direction(view, coat_normal, alpha)
  if wp.dot(d, coat_normal) <= wp.static(_MIN_NOL) or wp.dot(d, outward) <= 0.0:
    return 0.0, wp.vec3(0.0), spread
  return w, d, spread + 2.0 * alpha


@specialize
def make_prepare_dominant_ray(*, anisotropy: bool, bound: int):
  """prepare_dominant_ray(p, lobes, outward, normal, view, spread, seed, stream) -> (weight,
  direction, widened cone spread) for a base glossy reflection ray (dominant or 1-spp VNDF;
  weight 0: skip)."""
  gate = toggles.bound_on(bound)
  field = toggles.bound_on(bound, high=True)

  @wp.func(inline=True)
  @device_generic
  def prepare_dominant_ray[P: ReflectParamsFields](
    # In:
    p: P,
    lobes: Lobes,
    outward: wp.vec3,
    normal: wp.vec3,
    view: wp.vec3,
    spread: float,
    seed: int,
    stream: int,
  ) -> tuple[float, wp.vec3, float]:
    """(weight, ray direction, widened cone spread) for a base glossy reflection ray."""
    alpha = lobes.alpha
    vndf = p.rt.glossy == wp.static(GLOSSY_VNDF)
    share = wp.where(vndf, 1.0, core_share(alpha))
    w = shown_weight(p, lobes, share)
    if w <= 0.0:
      return 0.0, wp.vec3(0.0), spread
    d = wp.vec3(0.0)
    cone_spread = spread + 2.0 * alpha
    if vndf:
      ax = alpha
      ay = alpha
      t = wp.vec3(0.0)
      b = wp.vec3(0.0)
      aniso_active = False
      if wp.static(anisotropy):
        aniso_active = (
          gate(lobes.bits, wp.static(toggles.CLASS_LAYERS))
          and field(lobes.bits2, wp.static(toggles.LAYER_ANISOTROPY))
          and lobes.anisotropy > 0.0
        )
      if aniso_active:
        t = lobes.tangent
        b = lobes.bitangent
        ax = lobes.alpha_t
        ay = lobes.alpha_b
      else:
        t, b = brdf.orthonormal_basis(normal)
      frame_idx = seeds.stream_frame(stream)
      pixel_hash = wp.uint32(seed) ^ (wp.uint32(stream & wp.static(seeds.SUB_MASK)) * _GOLDEN_U32)
      u = brdf.r2_sample_2d(pixel_hash, frame_idx)
      d = brdf.sample_ggx_vndf_world(view, normal, t, b, ax, ay, u[0], u[1])
      cone_spread = spread + 0.5 * alpha
    else:
      spec_normal = normal
      if wp.static(anisotropy):
        if gate(lobes.bits, wp.static(toggles.CLASS_LAYERS)) and field(lobes.bits2, wp.static(toggles.LAYER_ANISOTROPY)):
          spec_normal = material.bent_normal(lobes, normal, view)
      d = brdf.dominant_direction(view, spec_normal, alpha)
    if wp.dot(d, normal) <= wp.static(_MIN_NOL) or wp.dot(d, outward) <= 0.0:
      return 0.0, wp.vec3(0.0), spread
    return w, d, cone_spread

  return prepare_dominant_ray


@wp.func(inline=True)
def sun_visibility(
  # In:
  sky_seen: float,
) -> float:
  """The directional lights' visibility at a reflection hit that traces no ray for them, from its
  cosine-weighted sky fraction seen `sky_seen` (module doc; 1 without GI)."""
  return wp.min(sky_seen * wp.static(SKY_TO_SUN), 1.0)


@wp.func(inline=True)
@device_generic
def panel_light[M: MaterialTables](
  # Model:
  mats: M,
  lit: Lights,
  # In:
  worldid: int,
  instance_id: int,
) -> bool:
  """Whether instance `instance_id` (< 0: none) is an emissive panel standing in for a light active
  in world `worldid` (its emission then comes from the light: module doc)."""
  if instance_id >= 0:
    li = mats.instance_emitter_light[instance_id]
    if li >= 0:
      return punctual.fetch(lit, worldid, li).active
  return False


@wp.func(inline=True)
def _blend_translucent_hit(
  # In:
  radiance: wp.vec3,
  unoccluded: wp.vec3,
  probe_irrad: wp.vec3,
  sky_seen: float,
  lobes: Lobes,
  surface_alpha: float,
  surface_base: wp.vec3,
  specular_only: bool,
  transmissive: bool,
) -> wp.vec3:
  """Blends a translucent reflection hit with the background behind it without leaking outdoor
  skybox indoors: weights sky by the hit's GI sky visibility and indoor background by GI probe
  irradiance."""
  opacity = wp.clamp(surface_alpha, 0.0, 1.0)
  if opacity >= 1.0:
    return radiance
  behind = unoccluded * sky_seen + probe_irrad * (1.0 - sky_seen)
  if transmissive and specular_only:
    reflected = wp.clamp((lobes.spec_albedo[0] + lobes.spec_albedo[1] + lobes.spec_albedo[2]) * wp.static(1.0 / 3.0), 0.0, 1.0)
    tint = wp.vec3(
      wp.clamp(surface_base[0], 0.0, 1.0),
      wp.clamp(surface_base[1], 0.0, 1.0),
      wp.clamp(surface_base[2], 0.0, 1.0),
    )
    return radiance + wp.cw_mul(behind, tint) * ((1.0 - opacity) * (1.0 - reflected))
  return radiance * opacity + behind * (1.0 - opacity)


@specialize
def _make_panel_emissive(f: Features):
  """panel_emissive(geo, mats, lit, worldid, instance_id, origin, normal, emissive) -> emissive
  zeroed when `instance_id` is an active panel light already integrated by the camera ray's LTC
  term."""
  light_panels = f.light_panels
  on = toggles.on(f)
  area = toggles.bound_on(f.bound)
  exact_light = lighting.make_exact_test(f)

  @wp.func(inline=True)
  @device_generic
  def panel_emissive[G: GeometryFields, M: MaterialTables](
    # Model:
    geo: G,
    mats: M,
    lit: Lights,
    # In:
    worldid: int,
    instance_id: int,
    origin: wp.vec3,
    normal: wp.vec3,
    emissive: wp.vec3,
  ) -> wp.vec3:
    """Zeroes `emissive` if `instance_id` is an active area panel light exact at `origin`."""
    if wp.static(light_panels):
      if area(lit.bits, wp.static(toggles.CLASS_AREA)):
        if emissive[0] + emissive[1] + emissive[2] > 0.0 and instance_id >= 0:
          if on(geo.rt.flags, wp.static(toggles.LIGHT_PANELS)):
            li = mats.instance_emitter_light[instance_id]
            if li >= 0:
              panel = punctual.fetch(lit, worldid, li)
              planar = panel.shape == wp.static(area_lights.SHAPE_RECT) or panel.shape == wp.static(
                area_lights.SHAPE_DISK
              )
              if panel.active and ((not planar) or wp.dot(origin - panel.pos, panel.dir) > 0.0):
                if exact_light(geo, lit, worldid, li, origin, normal):
                  return wp.vec3(0.0)
    return emissive

  return panel_emissive

