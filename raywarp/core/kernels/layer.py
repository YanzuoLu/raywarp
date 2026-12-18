"""The color of one surface a camera ray meets, and how translucent layers stack up front to back.

Translucent and solid-dielectric layer coverage (`make_coverage`, `exit_solid_coverage`), nested
dielectric media (`MediumStack`), and front-to-back compositing (`composite`). A MuJoCo
`reflectance` is the specular lobe's F0 (`evaluate.mirror_reflectance`): its reflection is the
glossy reflection of every specular lobe (`kernels/reflections.py`)."""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp._base.types import CLOSED_PANE, DEFAULT_MATERIAL_PARAMS, MEDIUM_IOR, ROW_MEDIUM
from raywarp.core.kernels.abi import rays, toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.rays import GeometryFields
from raywarp.core.kernels.abi.structs import EnvironmentArrays
from raywarp.core.kernels.abi.tables import instance_rgba, material_value
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.environment import ibl
from raywarp.core.shade.materials import brdf
from raywarp.core.shade.materials.material import COAT_F0, Surface

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Stop compositing translucent layers once the remaining weight cannot change an 8-bit pixel.
MIN_THROUGHPUT: Final = 1.0 / 255.0
# The cone widening per unit alpha of a rough thin-walled transmissive layer: both interfaces of a
# wall of IOR 1.5, (1 - 1 / 1.5) entering + (1.5 - 1) leaving (`transmit_step`).
_THIN_WALL_SPREAD: Final = 5.0 / 6.0
_NO_ROUGHNESS: Final = DEFAULT_MATERIAL_PARAMS[1]


@wp.func(inline=True)
def throughput_below_min(
  # In:
  throughput: float,
  tint: wp.vec3,
) -> bool:
  """Whether tinted throughput `max(tint) * throughput` cannot change an 8-bit pixel."""
  return wp.max(tint[0], wp.max(tint[1], tint[2])) * throughput < wp.static(MIN_THROUGHPUT)


@wp.func(inline=True)
def composite(
  # In:
  radiance: wp.vec3,
  throughput: float,
  shaded: wp.vec3,
  opacity: float,
) -> tuple[wp.vec3, float]:
  """(radiance, throughput) after a layer of `opacity` shaded `shaded` (front-to-back "over")."""
  return radiance + shaded * (throughput * opacity), throughput * (1.0 - opacity)


@wp.func
def leaves_solid(
  # Model:
  instance_optics: wp.array2d[wp.vec4],
  # In:
  instance_id: int,
  normal: wp.vec3,
  direction: wp.vec3,
) -> bool:
  """Whether a ray along `direction` hitting instance `instance_id` (geometric normal `normal`)
  leaves a solid there: a back face of a refraction index > 0 (`pipeline/upload/optics.py`)."""
  return instance_optics[instance_id, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)] > 0.0 and wp.dot(normal, direction) >= 0.0


@wp.func
def absorb_exit(
  # Model:
  instance_optics: wp.array2d[wp.vec4],
  # In:
  instance_id: int,
  normal: wp.vec3,
  direction: wp.vec3,
  dist: float,
  tint: wp.vec3,
  shaded: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """(`tint`, `shaded`) at a transmissive layer of instance `instance_id` (geometric normal
  `normal`) reached after `dist`. Leaving a solid (a back face of a refraction index > 0): the ray
  crossed `dist` of its medium, Beer-Lambert absorbed by its optics row's extinction
  (`pipeline/upload/optics.py`), and the face adds no light of its own (its shading would reflect
  the lights outside the solid off the inside of the interface: a thin glass box would show its
  highlight twice). No medium state is carried between layers: the camera ray's layer loop keeps
  nothing live across its traces for it."""
  if not leaves_solid(instance_optics, instance_id, normal, direction):
    return tint, shaded
  row = instance_optics[instance_id, wp.static(ROW_MEDIUM)]
  return wp.cw_mul(tint, wp.vec3(wp.exp(-row[0] * dist), wp.exp(-row[1] * dist), wp.exp(-row[2] * dist))), wp.vec3(0.0)


@wp.func
def transmit_step(
  # Model:
  instance_optics: wp.array2d[wp.vec4],
  # In:
  instance_id: int,
  normal: wp.vec3,
  roughness: float,
  direction: wp.vec3,
  spread: float,
) -> tuple[wp.vec3, float]:
  """(direction, cone spread) of a camera ray past a transmissive layer of instance `instance_id`
  with geometric normal `normal` and perceptual roughness `roughness` (`pipeline/upload/optics.py`'s
  rows).

  * a solid (refraction index > 0) bends the ray by Snell's law, 1 / ior entering (`normal`
    facing the ray), ior leaving; past the critical angle it reflects and stays inside (its
    medium's absorption: `absorb_exit` at the face it leaves through).
  * a thin-walled one (index 0) keeps the ray straight.
  * a rough one (frosted glass) widens the ray's cone by what a microfacet tilted by alpha
    (= roughness^2) turns the refracted ray, |1 - eta| alpha (eta = n_in / n_out: 1 / ior entering,
    ior leaving), not a reflection's 2 alpha: glass of IOR 1.5 blurs 1/3 alpha entering, 1/2
    alpha leaving. A thin wall crosses both interfaces at once, `_THIN_WALL_SPREAD` alpha. What
    is behind is read through blurrier texture and environment mips. Cheap: the geometry behind
    stays sharp.
  """
  ior = instance_optics[instance_id, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)]
  alpha = roughness * roughness
  if ior <= 0.0:
    return direction, spread + wp.static(_THIN_WALL_SPREAD) * alpha
  entering = wp.dot(normal, direction) < 0.0
  n = wp.where(entering, normal, -normal)
  eta = wp.where(entering, 1.0 / ior, ior)
  cosi = -wp.dot(n, direction)
  k = 1.0 - eta * eta * (1.0 - cosi * cosi)
  if k < 0.0:  # total internal reflection: the ray stays in the medium
    return wp.normalize(direction + 2.0 * cosi * n), spread + 2.0 * alpha
  spread = spread + wp.abs(1.0 - eta) * alpha
  return wp.normalize(eta * direction + (eta * cosi - wp.sqrt(k)) * n), spread


@wp.struct
class MediumStack:
  """Register-only 2-slot priority stack for nested dielectric media (e.g. water-in-glass-in-air).

  Zero bytes in `LaunchParams` and zero global memory: kept strictly in per-thread registers
  across the layer loop (`pixel.py`). An empty slot has `inst = -1`, `ior = 1.0`, `prio = -1`
  (air). When two media overlap, the higher `prio` value wins as the active medium.
  """

  inst0: wp.int32
  ior0: wp.float32
  sigma0: wp.vec3
  prio0: wp.int32
  inst1: wp.int32
  ior1: wp.float32
  sigma1: wp.vec3
  prio1: wp.int32


@wp.func(inline=True)
def empty_medium_stack() -> MediumStack:
  """Returns an empty 2-slot medium stack representing air (`ior = 1.0`, `sigma = 0`)."""
  s = MediumStack()
  s.inst0 = -1
  s.ior0 = 1.0
  s.sigma0 = wp.vec3(0.0)
  s.prio0 = -1
  s.inst1 = -1
  s.ior1 = 1.0
  s.sigma1 = wp.vec3(0.0)
  s.prio1 = -1
  return s


@wp.func(inline=True)
def active_medium(
  # In:
  stack: MediumStack,
) -> tuple[float, wp.vec3, int, int]:
  """Returns `(ior, sigma, priority, instance_id)` of the active medium in `stack` (slot 0 is
  kept highest-priority, earliest-entered on tie; air `(1.0, vec3(0), -1, -1)` when empty)."""
  if stack.inst0 >= 0:
    return stack.ior0, stack.sigma0, stack.prio0, stack.inst0
  return 1.0, wp.vec3(0.0), -1, -1


@wp.func(inline=True)
def _push_medium(
  # In:
  stack: MediumStack,
  inst: int,
  ior: float,
  sigma: wp.vec3,
  prio: int,
) -> MediumStack:
  """Inserts `(inst, ior, sigma, prio)` while keeping slot 0 as the active medium (strictly higher
  priority displaces slot 0 into slot 1; equal or lower priority enters slot 1)."""
  out = stack
  if out.inst0 == inst:
    out.ior0 = ior
    out.sigma0 = sigma
    out.prio0 = prio
    return out
  if out.inst1 == inst:
    if prio > out.prio0:
      out.inst1 = out.inst0
      out.ior1 = out.ior0
      out.sigma1 = out.sigma0
      out.prio1 = out.prio0
      out.inst0 = inst
      out.ior0 = ior
      out.sigma0 = sigma
      out.prio0 = prio
    else:
      out.ior1 = ior
      out.sigma1 = sigma
      out.prio1 = prio
    return out
  if out.inst0 < 0:
    out.inst0 = inst
    out.ior0 = ior
    out.sigma0 = sigma
    out.prio0 = prio
    return out
  if prio > out.prio0:
    out.inst1 = out.inst0
    out.ior1 = out.ior0
    out.sigma1 = out.sigma0
    out.prio1 = out.prio0
    out.inst0 = inst
    out.ior0 = ior
    out.sigma0 = sigma
    out.prio0 = prio
    return out
  if out.inst1 < 0 or prio >= out.prio1:
    out.inst1 = inst
    out.ior1 = ior
    out.sigma1 = sigma
    out.prio1 = prio
  return out


@wp.func(inline=True)
def _remove_medium(
  # In:
  stack: MediumStack,
  inst: int,
) -> tuple[MediumStack, bool]:
  """Removes `inst` from `stack` if present, promoting slot 1 into slot 0 when slot 0 leaves."""
  out = stack
  if out.inst0 == inst:
    out.inst0 = out.inst1
    out.ior0 = out.ior1
    out.sigma0 = out.sigma1
    out.prio0 = out.prio1
    out.inst1 = -1
    out.ior1 = 1.0
    out.sigma1 = wp.vec3(0.0)
    out.prio1 = -1
    return out, True
  if out.inst1 == inst:
    out.inst1 = -1
    out.ior1 = 1.0
    out.sigma1 = wp.vec3(0.0)
    out.prio1 = -1
    return out, True
  return out, False


@wp.func(inline=True)
def exit_medium_ior(
  # In:
  stack: MediumStack,
  inst: int,
) -> float:
  """Returns the refractive index `n_out` outside `inst` when exiting it from `stack` (`1.0` for
  air)."""
  after, _found = _remove_medium(stack, inst)
  n_out, _s, _p, _i = active_medium(after)
  return n_out


@wp.func(inline=True)
def medium_absorb(
  # In:
  stack: MediumStack,
  dist: float,
  tint: wp.vec3,
) -> wp.vec3:
  """Applies Beer-Lambert absorption of the active medium in `stack` along distance `dist`."""
  _ior, sigma, _prio, inst = active_medium(stack)
  if inst < 0 or dist <= 0.0:
    return tint
  return wp.cw_mul(tint, wp.vec3(wp.exp(-sigma[0] * dist), wp.exp(-sigma[1] * dist), wp.exp(-sigma[2] * dist)))


@wp.func
def nested_dielectric_step_tir(
  # In:
  stack: MediumStack,
  instance_id: int,
  ior_hit: float,
  sigma_hit: wp.vec3,
  prio_hit: int,
  normal: wp.vec3,
  roughness: float,
  direction: wp.vec3,
  spread: float,
) -> tuple[MediumStack, wp.vec3, float, bool, bool]:
  """Advances a ray across a nested dielectric interface using a 2-slot priority stack.

  Returns `(new_stack, new_direction, new_spread, is_real_interface, is_tir)`. On a false interface
  (entering or exiting a lower-priority medium wholly inside a higher-priority medium), the stack
  is updated without bending the ray (`is_real_interface = False`). On total internal reflection,
  the ray reflects with `is_tir = True` and `stack` is left unchanged.
  """
  alpha = roughness * roughness
  if ior_hit <= 0.0:
    return stack, direction, spread + wp.static(_THIN_WALL_SPREAD) * alpha, True, False
  entering = wp.dot(normal, direction) < 0.0
  n_in, _s_in, p_in, active_inst = active_medium(stack)
  if entering:
    pushed = _push_medium(stack, instance_id, ior_hit, sigma_hit, prio_hit)
    if active_inst >= 0 and prio_hit <= p_in:
      return pushed, direction, spread, False, False
    eta = n_in / ior_hit
    cosi = -wp.dot(normal, direction)
    k = 1.0 - eta * eta * (1.0 - cosi * cosi)
    if k < 0.0:
      return stack, wp.normalize(direction + 2.0 * cosi * normal), spread + 2.0 * alpha, True, True
    out_dir = wp.normalize(eta * direction + (eta * cosi - wp.sqrt(k)) * normal)
    return pushed, out_dir, spread + wp.abs(1.0 - eta) * alpha, True, False
  after, found = _remove_medium(stack, instance_id)
  if found and active_inst != instance_id:
    return after, direction, spread, False, False
  n_out, _s_out, _p_out, _i_out = active_medium(after)
  eta = wp.where(found, n_in / n_out, ior_hit / n_in)
  n = -normal
  cosi = -wp.dot(n, direction)
  k = 1.0 - eta * eta * (1.0 - cosi * cosi)
  if k < 0.0:
    return stack, wp.normalize(direction + 2.0 * cosi * n), spread + 2.0 * alpha, True, True
  out_dir = wp.normalize(eta * direction + (eta * cosi - wp.sqrt(k)) * n)
  return after, out_dir, spread + wp.abs(1.0 - eta) * alpha, True, False


@wp.func
def nested_dielectric_step(
  # In:
  stack: MediumStack,
  instance_id: int,
  ior_hit: float,
  sigma_hit: wp.vec3,
  prio_hit: int,
  normal: wp.vec3,
  roughness: float,
  direction: wp.vec3,
  spread: float,
) -> tuple[MediumStack, wp.vec3, float, bool]:
  """Advances a ray across a nested dielectric interface using a 2-slot priority stack.

  Returns `(new_stack, new_direction, new_spread, is_real_interface)`.
  """
  new_stack, out_dir, new_spread, is_real, _is_tir = nested_dielectric_step_tir(
    stack, instance_id, ior_hit, sigma_hit, prio_hit, normal, roughness, direction, spread
  )
  return new_stack, out_dir, new_spread, is_real


@wp.struct
class Coverage:
  """What compositing a translucent layer over the ones behind reads of its surface
  (`make_shade_layer`: evaluated before the shading's shadow and reflection rays, so that only
  these values, not the `Surface`, are live across them).

  Attributes:
    opacity: the layer's coverage in [0, 1] (a closed see-through pane's both faces, `_folded`).
    reflected: a transmissive layer's specular albedo E_spec(NoV), its RGB mean in [0, 1].
    color: a transmissive layer's base color clamped to [0, 1] (the transmission tint).
    specular_only: a translucent layer of a transmissive material.
    roughness: its perceptual roughness (the frosted glass's cone widening, `transmit_step`).
    base_color: the surface's base color (the first surface's guide, `pixel.make_trace_pixel`).
  """

  opacity: float
  reflected: float
  color: wp.vec3
  specular_only: bool
  roughness: float
  base_color: wp.vec3


@wp.func
@device_generic
def _folded[G: GeometryFields](
  # Model:
  geo: G,
  # In:
  instance_id: int,
  alpha: float,
  specular_only: bool,
) -> float:
  """The coverage of a layer of coverage `alpha` on instance `instance_id`: a closed see-through
  pane's (`CLOSED_PANE`, set at upload; its back faces culled) covers for both its faces,
  1 - (1 - alpha)^2; other layers `alpha`. An opaque or glass (`specular_only`: never a pane)
  layer reads no flag."""
  if alpha >= 1.0 or specular_only or instance_id < 0:
    return alpha
  if (geo.instance_twosided[instance_id] & wp.static(CLOSED_PANE)) != 0:
    a = wp.clamp(alpha, 0.0, 1.0)
    return a * (2.0 - a)
  return alpha


@specialize
def make_coverage(f: Features, *, fold: bool):
  """coverage(geo, env, surface, normal, direction, hit) -> the `Coverage` of the layer `surface`
  at `hit` seen along `direction` (shading normal `normal`): Features.transmissive's
  transmission terms; `fold`: closed panes folded (`_folded`: camera rays, their back faces
  culled, where a tier build's culling switch is on; probe rays meet both faces)."""
  transmissive = f.transparency and f.transmissive
  fold_panes = fold
  specular_curve = f.specular_curve
  specular_weight = f.specular_weight
  clearcoat = f.clearcoat
  layered_coat = f.coat_layer or f.coat_normal
  gate = toggles.bound_on(f.bound)
  field = toggles.bound_on(f.bound, high=True)
  setting = toggles.setting_on(f)  # culling: a tier build reads it at run time

  @wp.func(inline=True)
  @device_generic
  def coverage[G: GeometryFields](
    # Model:
    geo: G,
    env: EnvironmentArrays,
    # In:
    surface: Surface,
    normal: wp.vec3,
    direction: wp.vec3,
    hit: rays.Hit,
  ) -> Coverage:
    """The layer's coverage terms (`Coverage`)."""
    c = Coverage()
    alpha = surface.alpha
    if wp.static(fold_panes):
      if setting(geo.rt.flags, geo.bits2, wp.static(toggles.BACKFACE_CULLING)):
        alpha = _folded(geo, hit.instance_id, alpha, surface.specular_only)
    c.opacity = wp.clamp(alpha, 0.0, 1.0)
    c.specular_only = surface.specular_only
    c.roughness = surface.perceptual_roughness
    c.base_color = surface.base_color
    if wp.static(transmissive):
      if surface.specular_only:
        nov = wp.max(wp.dot(normal, -direction), 1.0e-4)
        pr, _alpha = brdf.roughness_to_alpha(surface.perceptual_roughness)
        dfg_ms = ibl.sample_dfg_ms(env.dfg_lut, nov, pr)
        dfg = wp.vec2(dfg_ms[0], dfg_ms[1])
        f0 = brdf.surface_f0(surface.base_color, surface.metallic, surface.reflectance)
        f90 = wp.vec3(1.0)
        if wp.static(specular_curve):
          if gate(surface.bits, wp.static(toggles.SCENE_SPECULAR_CURVE)):
            f90 = surface.f90
        comp = brdf.energy_compensation_openpbr(f0, f90, dfg_ms, brdf.specular_albedo_rgb(f0, f90, dfg))
        if wp.static(specular_weight):
          weighted = gate(surface.bits, wp.static(toggles.CLASS_MATERIALS)) and field(
            surface.bits2, wp.static(toggles.MAT_SPECULAR_WEIGHT)
          )
          if weighted and not surface.preserve_specular_coefficients:
            f0, f90 = brdf.weighted_fresnel(surface.base_color, surface.metallic, surface.reflectance, surface.specular_weight)
        e = wp.cw_mul(brdf.specular_albedo_rgb(f0, f90, dfg), comp)
        if wp.static(clearcoat):
          if gate(surface.bits, wp.static(toggles.CLASS_COAT)) and surface.clearcoat > 0.0:
            pr_c, _alpha_c = brdf.roughness_to_alpha(surface.clearcoat_roughness)
            cnov = nov
            coat_f0 = wp.static(COAT_F0)
            if wp.static(layered_coat):
              if gate(surface.bits, wp.static(toggles.CLASS_LAYERS)):
                cnov = surface.coat_nov
                if surface.coat_openpbr:
                  coat_f0 = brdf.dielectric_f0(surface.coat_ior)
            dfg_c = ibl.sample_dfg(env.dfg_lut, cnov, pr_c)
            coat_e = surface.clearcoat * (dfg_c[0] * (1.0 - coat_f0) + dfg_c[1] * coat_f0)
            e = e * (1.0 - coat_e) + wp.vec3(coat_e)
        c.reflected = wp.clamp((e[0] + e[1] + e[2]) * wp.static(1.0 / 3.0), 0.0, 1.0)
        b = surface.base_color
        c.color = wp.vec3(wp.clamp(b[0], 0.0, 1.0), wp.clamp(b[1], 0.0, 1.0), wp.clamp(b[2], 0.0, 1.0))
    return c

  return coverage


@wp.func(inline=True)
@device_generic
def exit_solid_coverage[G: GeometryFields](
  # Model:
  geo: G,
  material_specular_roughness: wp.array2d[wp.float32],
  instance_optics: wp.array2d[wp.vec4],
  # In:
  worldid: int,
  gi: int,
  opt_inst: int,
  normal: wp.vec3,
  direction: wp.vec3,
  n_out: float = 1.0,
) -> Coverage:
  """Fast `Coverage` for a ray exiting a solid dielectric (`leaves_solid` is True).

  Skips full surface/texture/ORM/normal shading and 2x `ibl.sample_dfg` LUT fetches: exit faces
  never add direct/indirect lighting (`layer_scale == 0`), so only scalar opacity/color/roughness
  and internal Schlick Fresnel against `n_out` (air `1.0` or outer nested medium IOR) are needed
  for Snell + Beer-Lambert continuation.
  """
  c = Coverage()
  rgba, mat_id = instance_rgba(
    geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, worldid, gi
  )
  c.opacity = wp.clamp(rgba[3], 0.0, 1.0)
  c.specular_only = True
  c.roughness = material_value(material_specular_roughness, worldid, mat_id, wp.static(_NO_ROUGHNESS))
  col = wp.vec3(wp.clamp(rgba[0], 0.0, 1.0), wp.clamp(rgba[1], 0.0, 1.0), wp.clamp(rgba[2], 0.0, 1.0))
  c.color = col
  c.base_color = col
  ior = instance_optics[opt_inst, wp.static(ROW_MEDIUM)][wp.static(MEDIUM_IOR)]
  n_ext = wp.max(n_out, 1.0e-4)
  eta = ior / n_ext
  r0 = (ior - n_ext) / wp.max(ior + n_ext, 1.0e-4)
  r0 = r0 * r0
  cosi = wp.clamp(wp.dot(normal, direction), 0.0, 1.0)
  # Internal exit (eta = ior / n_out > 1.0): Schlick Fresnel uses the refracted cosine cos_t so
  # reflectance rises smoothly to 1.0 at the TIR critical angle instead of snapping at TIR.
  cos_f = cosi
  if eta > 1.0:
    cos_f = wp.sqrt(wp.max(1.0 - eta * eta * (1.0 - cosi * cosi), 0.0))
  om = 1.0 - cos_f
  c.reflected = wp.clamp(r0 + (1.0 - r0) * (om * om * om * om * om), 0.0, 1.0)
  return c


@wp.func
def composite_transmissive(
  # In:
  radiance: wp.vec3,
  throughput: float,
  tint: wp.vec3,
  shaded: wp.vec3,
  cover: Coverage,
) -> tuple[wp.vec3, float, wp.vec3]:
  """(radiance, throughput, tint) after a layer of coverage `cover`, with transmission semantics.

  Features.transmissive; `tint`: the color of the transmissive layers in front, which the light
  behind them is seen through:

  * a translucent layer of a transmissive material (`Coverage.specular_only`: physical
    transmission, Filament's TRANSPARENT blending, document §5.5.1; opacity 1 - t, the diffuse
    lobe already weighted by it) adds its shading unscaled by the opacity (a clear pane's
    reflection stays though it is invisible) and transmits (1 - opacity) of the light behind it
    that its Fresnel lets through, 1 - E_spec(NoV) (energy: reflection + diffuse + transmission
    <= 1; clear glass passes 1 - E_spec, OpenPBR's thin-walled interface), tinted by its base
    color (the derived `transmission_color`);
  * any other layer (coverage: OpenPBR `geometry_opacity`, glTF BLEND, MuJoCo rgba alpha;
    Filament's FADE) scales all its light by its opacity (`composite`).
  """
  if not cover.specular_only:
    out, through = composite(radiance, throughput, wp.cw_mul(shaded, tint), cover.opacity)
    return out, through, tint
  return (
    radiance + wp.cw_mul(shaded, tint) * throughput,
    throughput * (1.0 - cover.opacity) * (1.0 - cover.reflected),
    wp.cw_mul(tint, cover.color),
  )
