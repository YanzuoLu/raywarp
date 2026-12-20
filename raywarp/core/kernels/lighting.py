"""BSDF evaluation (`make_bsdf_eval`) and light-cap exactness predicate (`make_exact_test`)
shared across Wavefront shading and reflection kernels.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal, cast, overload

import warp as wp

from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features, small_form
from raywarp.core.kernels.generic import concrete, specialize
from raywarp.core.shade.lights import sources
from raywarp.core.shade.materials import brdf, material, openpbr_lobes
from raywarp.core.shade.materials.material import COAT_F0, Lobes

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen) -> unshadowed radiance
# (`make_bsdf_eval`).
type BsdfEval = Callable[[Lobes, wp.vec3, wp.vec3, float, wp.vec3, float, wp.vec3, float], wp.vec3]
# Split -> `(diffuse, specular)` (`make_bsdf_eval(..., split=True)`).
type BsdfEvalSplit = Callable[[Lobes, wp.vec3, wp.vec3, float, wp.vec3, float, wp.vec3, float], tuple[wp.vec3, wp.vec3]]


@wp.func
def _aniso_specular_core(
  # In:
  f0: wp.vec3,
  f90: wp.vec3,
  f82_tint: wp.vec3,
  has_f82_tint: bool,
  energy_comp: wp.vec3,
  alpha_t: float,
  alpha_b: float,
  t: wp.vec3,
  b: wp.vec3,
  view: wp.vec3,
  nov: float,
  l: wp.vec3,
  nol: float,
  h: wp.vec3,
  noh: float,
  loh: float,
  widen: float,
) -> wp.vec3:
  """Out-of-line anisotropic GGX specular lobe (compact args: avoids copying `Lobes`)."""
  at = alpha_t
  ab = alpha_b
  if widen > 0.0:
    w2 = widen * widen
    at = wp.min(wp.sqrt(at * at + w2), wp.max(at, 1.0))
    ab = wp.min(wp.sqrt(ab * ab + w2), wp.max(ab, 1.0))
  d = brdf.d_ggx_anisotropic(at, ab, wp.dot(t, h), wp.dot(b, h), noh)
  v = brdf.v_smith_ggx_correlated_anisotropic(at, ab, wp.dot(t, view), wp.dot(b, view), wp.dot(t, l), wp.dot(b, l), nov, nol)
  fresnel = wp.where(
    has_f82_tint,
    brdf.f_schlick_f82(f0, f90, f82_tint, loh),
    brdf.f_schlick_rgb(f0, f90, loh),
  )
  return wp.cw_mul(fresnel * (d * v), energy_comp)


@wp.func
def specular_term(
  # In:
  lobes: Lobes,
  view: wp.vec3,
  nov: float,
  l: wp.vec3,
  nol: float,
  h: wp.vec3,
  noh: float,
  loh: float,
  widen: float,
) -> wp.vec3:
  """The compensated base specular D V F (no cosine): anisotropic GGX in the lobes' tangent frame
  where `Lobes.anisotropy` > 0 (Filament `anisotropicLobe`), else isotropic; angular `widen` is
  added in quadrature to both axes."""
  if lobes.anisotropy > 0.0:
    return _aniso_specular_core(
      lobes.f0,
      lobes.f90,
      lobes.f82_tint,
      lobes.has_f82_tint,
      lobes.energy_comp,
      lobes.alpha_t,
      lobes.alpha_b,
      lobes.tangent,
      lobes.bitangent,
      view,
      nov,
      l,
      nol,
      h,
      noh,
      loh,
      widen,
    )
  alpha = lobes.alpha
  if widen > 0.0:
    alpha = wp.min(wp.sqrt(alpha * alpha + widen * widen), 1.0)
  if lobes.has_f82_tint:
    return wp.cw_mul(brdf.specular_lobe_f82(lobes.f0, lobes.f90, lobes.f82_tint, alpha, noh, nov, nol, loh), lobes.energy_comp)
  return wp.cw_mul(brdf.specular_lobe_rgb(lobes.f0, lobes.f90, alpha, noh, nov, nol, loh), lobes.energy_comp)


@wp.func
def cloth_diffuse(
  # In:
  lobes: Lobes,
  nol: float,
) -> wp.vec3:
  """Filament's cloth diffuse with NoL: the wrapped cosine (`brdf.wrap_diffuse`), tinted
  saturate(tint + NoL), in place of Lambert's NoL."""
  tint = lobes.wrap_tint + wp.vec3(nol)
  tint = wp.vec3(wp.clamp(tint[0], 0.0, 1.0), wp.clamp(tint[1], 0.0, 1.0), wp.clamp(tint[2], 0.0, 1.0))
  return wp.cw_mul(lobes.diffuse_color, tint) * (brdf.diffuse_lambert() * brdf.wrap_diffuse(nol, lobes.wrap))


@specialize
def _make_specular(
  f: Features,
):
  """specular(lobes, view, nov, l, nol, h, noh, loh, widen) -> `make_bsdf_eval`'s base
  specular lobe."""
  anisotropy = f.specular_anisotropy
  gate = toggles.bound_on(f.bound)  # the layers class bit (`Lobes.bits`)
  field = toggles.bound_on(f.bound, high=True)  # the layered lobes' field bits (`toggles.LAYER_*`)

  @wp.func
  def specular(
    # In:
    lobes: Lobes,
    view: wp.vec3,
    nov: float,
    l: wp.vec3,
    nol: float,
    h: wp.vec3,
    noh: float,
    loh: float,
    widen: float,
  ) -> wp.vec3:
    """The base specular lobe D V F x compensation (no cosine), its roughness widened by `widen`
    (`light_evaluators.source_widening`; the anisotropic lobe keeps its own)."""
    fr = wp.vec3(0.0)
    anisotropic = bool(False)
    if wp.static(anisotropy):
      anisotropic = (
        gate(lobes.bits, wp.static(toggles.CLASS_LAYERS))
        and field(lobes.bits2, wp.static(toggles.LAYER_ANISOTROPY))
        and lobes.anisotropy > 0.0
      )
    if anisotropic:
      fr = specular_term(lobes, view, nov, l, nol, h, noh, loh, widen)
    else:
      # Isotropic (whether or not the anisotropic lobe is compiled in: one expression).
      alpha = lobes.alpha
      if widen > 0.0:
        alpha = wp.min(wp.sqrt(alpha * alpha + widen * widen), 1.0)
      if lobes.has_f82_tint:
        spec = brdf.specular_lobe_f82(lobes.f0, lobes.f90, lobes.f82_tint, alpha, noh, nov, nol, loh)
        fr = wp.cw_mul(spec, lobes.energy_comp)
      else:
        fr = wp.cw_mul(brdf.specular_lobe_rgb(lobes.f0, lobes.f90, alpha, noh, nov, nol, loh), lobes.energy_comp)
    return fr

  return specular


@specialize
def _make_coat_term(
  f: Features,
):
  """coat_term(lobes, normal, nov, l, nol, h, noh, loh, scale, widen) -> `make_bsdf_eval`'s
  coat lobe."""
  layered_coat = f.coat_layer or f.coat_normal
  gate = toggles.bound_on(f.bound)  # the layers class bit (`Lobes.bits`)

  @wp.func
  def coat_term(
    # In:
    lobes: Lobes,
    normal: wp.vec3,
    nov: float,
    l: wp.vec3,
    nol: float,
    h: wp.vec3,
    noh: float,
    loh: float,
    scale: wp.vec3,
    widen: float,
  ) -> tuple[wp.vec3, float]:
    """(the coat lobe's radiance, its NoL floored for `coat_base_scale`): its GGX lobe about its
    own normal, NoV and F0 (the base's for a glTF coat)."""
    cn = normal
    cnov = nov
    f0 = wp.static(COAT_F0)
    cnol = nol
    cnoh = noh
    layered = False
    if wp.static(layered_coat):
      layered = gate(lobes.bits, wp.static(toggles.CLASS_LAYERS))
    if layered:
      cn = lobes.coat_normal
      cnov = lobes.coat_nov
      f0 = lobes.coat_f0
      cnol = wp.dot(cn, l)
      cnoh = wp.max(wp.dot(cn, h), 0.0)
    coat = wp.vec3(0.0)
    if cnol > 0.0:
      coat_alpha = lobes.coat_alpha
      if widen > 0.0:
        coat_alpha = wp.min(wp.sqrt(coat_alpha * coat_alpha + widen * widen), 1.0)
      frc = brdf.coat_lobe(f0, coat_alpha, cnoh, cnov, cnol, loh)
      coat = scale * (lobes.coat * frc * cnol)
    return coat, wp.max(cnol, 1.0e-4)

  return coat_term


@overload
def make_bsdf_eval(f: Features, *, split: Literal[False] = False) -> BsdfEval: ...


@overload
def make_bsdf_eval(f: Features, *, split: Literal[True]) -> BsdfEvalSplit: ...


@overload
def make_bsdf_eval(f: Features, *, split: bool) -> BsdfEval | BsdfEvalSplit: ...


@specialize
def make_bsdf_eval(f: Features, *, split: bool = False) -> BsdfEval | BsdfEvalSplit:
  """bsdf_eval(lobes, normal, view, nov, l, nol, scale, widen) -> unshadowed radiance of
  one light from `l` (NoL > 0; a wrapped cloth, Features.fuzz: NoL > -w) of radiance scale `scale`:
  the one BSDF of every punctual light (camera, reflection and probe hits, the headlight). With
  `split`, returns `(diffuse, specular)` separately (their sum equals the unsplit radiance).

  The base lobes (GGX specular, anisotropic with Features.specular_anisotropy; Lambert, EON with
  Features.diffuse_roughness, the cloth's wrapped diffuse with Features.fuzz) under the coat and
  fuzz layers (`material.make_layers`: the law the area and image-based terms share). The diffuse
  lobe already carries the (1 - E_spec) coupling (`brdf.coupled_diffuse`). `widen`: the
  roughness the light's size adds to the specular and coat lobes
  (`light_evaluators.source_widening`; 0: none).
  """
  wrapped = f.fuzz
  clearcoat = f.clearcoat
  rough = f.diffuse_roughness
  layers = material.layers_of(f)
  specular = _make_specular(f)
  coat_term = _make_coat_term(f)
  gate = toggles.bound_on(f.bound)  # the layers, coat and materials class bits (`Lobes.bits`)
  field = toggles.bound_on(f.bound, high=True)  # the fuzz and EON fields (`Lobes.bits2`)

  @wp.func
  @concrete(**{"return": tuple[wp.vec3, wp.vec3] if split else wp.vec3})
  def bsdf_eval(
    # In:
    lobes: Lobes,
    normal: wp.vec3,
    view: wp.vec3,
    nov: float,
    l: wp.vec3,
    nol: float,
    scale: wp.vec3,
    widen: float,
  ) -> wp.vec3 | tuple[wp.vec3, wp.vec3]:
    """Unshadowed radiance of a light arriving from `l` (`make_bsdf_eval`)."""
    hv = l + view
    h_len = wp.length(hv)
    h = wp.where(h_len > 1.0e-12, hv / wp.max(h_len, 1.0e-12), normal)
    noh = wp.max(wp.dot(normal, h), 0.0)
    loh = wp.max(wp.dot(l, h), 0.0)
    lit = nol
    fr = wp.vec3(0.0)
    cloth = False
    if wp.static(wrapped):
      cloth = gate(lobes.bits, wp.static(toggles.CLASS_LAYERS)) and field(lobes.bits2, wp.static(toggles.LAYER_FUZZ))
    if cloth:
      lit = wp.max(nol, 0.0)  # a cloth wrapped past the terminator: its diffuse only
      if nol > 0.0:
        fr = specular(lobes, view, nov, l, nol, h, noh, loh, widen)
    else:
      fr = specular(lobes, view, nov, l, nol, h, noh, loh, widen)
    fd = lobes.diffuse_color * brdf.diffuse_lambert()
    if wp.static(rough):
      eon = gate(lobes.bits, wp.static(toggles.CLASS_MATERIALS)) and field(
        lobes.bits2, wp.static(toggles.MAT_DIFFUSE_ROUGHNESS)
      )
      if eon and lobes.diffuse_roughness > 0.0 and not (cloth and lobes.wrap > 0.0):
        fd = openpbr_lobes.eon_eval_split(
          lobes.diffuse_single, lobes.diffuse_multi, lobes.diffuse_roughness, nol, nov, wp.dot(l, view)
        )
    diff_base = fd * lit
    spec_base = fr * lit
    if cloth:
      if lobes.wrap > 0.0:
        diff_base = cloth_diffuse(lobes, nol)
    coat = wp.vec3(0.0)
    coat_nol = nol
    if wp.static(clearcoat):
      if gate(lobes.bits, wp.static(toggles.CLASS_COAT)) and lobes.coat > 0.0:
        coat, coat_nol = coat_term(lobes, normal, nov, l, nol, h, noh, loh, scale, widen)
    sheen = wp.vec3(0.0)
    if cloth:
      if lobes.fuzz_weight > 0.0 and lit > 0.0:
        d = brdf.d_charlie(lobes.fuzz_alpha, noh)
        sheen = wp.cw_mul(lobes.fuzz_color, scale) * (lobes.fuzz_weight * lobes.fuzz_norm * d * brdf.v_neubelt(nov, nol) * nol)
    if wp.static(split):
      diff_out = layers(lobes, wp.cw_mul(diff_base, scale), wp.vec3(0.0), coat_nol, wp.vec3(0.0))
      spec_out = layers(lobes, wp.cw_mul(spec_base, scale), coat, coat_nol, sheen)
      return diff_out, spec_out
    else:
      return layers(lobes, wp.cw_mul(diff_base + spec_base, scale), coat, coat_nol, sheen)

  return cast(BsdfEvalSplit, bsdf_eval) if split else cast(BsdfEval, bsdf_eval)


def make_exact_test(f: Features):
  """exact(geo, lit, worldid, li, point, normal): whether the light loop of `f` shades light `li`
  exactly at the point (`sources.make_exact_test`; the small table's loop: every light)."""
  if small_form(f.light_forms):
    return sources.make_exact_test(nlight=f.nlight, culling=False, cap=0, has_spot=f.has_spot, ies=f.ies, bound=f.bound)
  return sources.make_exact_test(
    nlight=f.nlight,
    culling=f.culling,
    cap=f.light_cap,
    has_spot=f.has_spot,
    ies=f.ies,
    bound=f.bound,
    counts=sources.counts_of(f, sources.CAMERA_CAP),
  )
