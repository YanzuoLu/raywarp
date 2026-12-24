# SPDX-License-Identifier: Apache-2.0
"""Directional path closures. Eval is BSDF times cosine and PDF is in solid angle."""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels import medium
from raywarp.core.kernels import path_tables as lut
from raywarp.core.shade.materials import brdf, evaluate, material

DIFFUSE: Final = 0
DIELECTRIC: Final = 1
METAL: Final = 2
GLASS: Final = 3
COAT: Final = 4
TRANSPARENT: Final = 5
SHEEN: Final = 6
CLOSURES: Final = 7

# Source leaf IDs in GraphTables.surface_kind, independent of the internal lobe IDs above.
SOURCE_PRINCIPLED: Final = 0
SOURCE_DIFFUSE: Final = 1
SOURCE_GLOSSY: Final = 2
SOURCE_GLASS: Final = 3
SOURCE_REFRACTION: Final = 4
SOURCE_TRANSLUCENT: Final = 5
SOURCE_TRANSPARENT: Final = 6


@wp.struct
class Closure:
  kind: wp.int32
  n: wp.vec3
  x: wp.vec3
  y: wp.vec3
  weight: wp.vec3
  tint: wp.vec3
  f0: wp.vec3
  ax: float
  ay: float
  roughness: float
  eta: float
  selection: float
  allow_reflect: bool
  allow_transmit: bool
  source_kind: int
  sheen_a: float
  sheen_b: float
  albedo: wp.vec3


@wp.struct
class DirectionSample:
  direction: wp.vec3
  value: wp.vec3
  probability: float
  delta: bool
  crosses: bool


@wp.func
def mean(v: wp.vec3) -> float:
  return (v[0] + v[1] + v[2]) * wp.static(1.0 / 3.0)


@wp.func
def max_component(v: wp.vec3) -> float:
  return wp.max(v[0], wp.max(v[1], v[2]))


@wp.func
def saturated(v: wp.vec3) -> wp.vec3:
  return wp.vec3(wp.clamp(v[0], 0.0, 1.0), wp.clamp(v[1], 0.0, 1.0), wp.clamp(v[2], 0.0, 1.0))


@wp.func
def valid_reflection_normal(ng: wp.vec3, wi: wp.vec3, n: wp.vec3) -> wp.vec3:
  """Cycles' shading-normal correction for a specular direction below the true geometry."""
  iz = wp.max(0.0, wp.dot(wi, ng))
  threshold = wp.min(0.9 * iz, 0.01)
  if wp.dot(ng, 2.0 * wp.dot(n, wi) * n - wi) >= threshold:
    return n
  x = n - ng * wp.dot(n, ng)
  if wp.length_sq(x) < 1.0e-12:
    return ng
  x = wp.normalize(x)
  ix = wp.dot(wi, x)
  a = ix * ix + iz * iz
  if a <= 0.0:
    return ng
  b = 2.0 * (a + iz * threshold)
  c = (threshold + iz) * (threshold + iz)
  delta = wp.sqrt(wp.max(0.0, b * b - 4.0 * a * c))
  z2 = wp.clamp((b + wp.where(ix < 0.0, delta, -delta)) / (4.0 * a), 0.0, 1.0)
  return wp.sqrt(1.0 - z2) * x + wp.sqrt(z2) * ng


@wp.func
def ior_f0(eta: float) -> float:
  f = (eta - 1.0) / (eta + 1.0)
  return f * f


@wp.func
def dielectric(cosine: float, eta: float) -> float:
  if wp.abs(eta - 1.0) < 1.0e-7:
    return 0.0
  return medium.fresnel_dielectric(cosine, 1.0, eta)


@wp.func
def generalized(cosine: float, eta: float, f0: wp.vec3) -> wp.vec3:
  """Negative-exponent generalized Schlick uses normalized dielectric Fresnel (Cycles fresnel.h)."""
  f = ior_f0(eta)
  t = wp.max((dielectric(cosine, eta) - f) / (1.0 - f), 0.0)
  return wp.lerp(f0, wp.vec3(1.0), t)


@wp.func
def microfacet_fresnel(c: Closure, cosine: float) -> tuple[wp.vec3, wp.vec3]:
  r = wp.vec3(0.0)
  t = wp.vec3(0.0)
  if c.kind == wp.static(METAL):
    z = 1.0 - wp.clamp(cosine, 0.0, 1.0)
    z5 = z * z * z * z * z
    r = saturated(wp.lerp(c.f0, wp.vec3(1.0), z5) - c.tint * (cosine * z5 * z))
  elif c.source_kind == wp.static(SOURCE_REFRACTION):
    if dielectric(cosine, c.eta) < 1.0:
      t = c.tint
  else:
    r = generalized(cosine, c.eta, c.f0)
    if c.kind == wp.static(GLASS):
      t = wp.cw_mul(wp.vec3(1.0) - r, c.tint)
      if c.source_kind == wp.static(SOURCE_GLASS):
        r = wp.cw_mul(r, c.tint)
  if not c.allow_reflect:
    r = wp.vec3(0.0)
  if not c.allow_transmit:
    t = wp.vec3(0.0)
  return r, t


@wp.func
def albedo_estimate(table: wp.array1d[float], rough: float, mu: float, eta: float, f0: wp.vec3) -> wp.vec3:
  t = lut.lookup3(table, rough, mu, wp.sqrt(wp.abs((eta - 1.0) / (eta + 1.0))), wp.static(lut.SCHLICK_IOR), 16)
  return wp.lerp(f0, wp.vec3(1.0), t)


@wp.func
def average_dielectric(eta: float) -> float:
  if eta < 1.0:
    return 0.997118 + eta * (0.1014 - eta * (0.965241 + eta * 0.130607))
  return (eta - 1.0) / (4.08567 + 1.00071 * eta)


@wp.func
def average_generalized_dielectric(eta: float, f0: wp.vec3) -> wp.vec3:
  f0_eta = ior_f0(eta)
  s = wp.clamp((average_dielectric(eta) - f0_eta) / (1.0 - f0_eta), 0.0, 1.0)
  return wp.lerp(f0, wp.vec3(1.0), s)


@wp.func
def energy(table: wp.array1d[float], c: Closure, rough: float, mu: float, fss: wp.vec3) -> wp.vec3:
  # Cycles bsdf_microfacet.h: Smith single-scattering albedo and Kulla–Conty energy scale.
  e = float(1.0)
  avg = float(1.0)
  if c.kind == wp.static(GLASS):
    z = wp.sqrt(wp.abs((c.eta - 1.0) / (c.eta + 1.0)))
    eoff = wp.where(c.eta < 1.0, wp.static(lut.GLASS_INV_E), wp.static(lut.GLASS_E))
    aoff = wp.where(c.eta < 1.0, wp.static(lut.GLASS_INV_EAVG), wp.static(lut.GLASS_EAVG))
    e = lut.lookup3(table, rough, mu, z, eoff, 16)
    avg = lut.lookup2(table, rough, z, aoff, 16)
  else:
    e = lut.lookup2(table, rough, mu, wp.static(lut.GGX_E), 32)
    avg = lut.lookup1(table, rough, wp.static(lut.GGX_EAVG), 32)
  fms = wp.cw_div(fss * avg, wp.vec3(1.0) - fss * (1.0 - avg))
  return wp.vec3(1.0) + fms * ((1.0 - e) / wp.max(e, 1.0e-5))


@wp.func
def closure(
  kind: int,
  s: material.Surface,
  o: evaluate.Optics,
  n: wp.vec3,
  wi: wp.vec3,
  mix: float,
  backside: bool,
  reflect: bool,
  refract: bool,
  min_alpha: float,
  table: wp.array1d[float],
  source_kind: int,
  multiscatter: bool = True,
) -> Closure:
  c = Closure()
  c.kind = kind
  c.source_kind = source_kind
  c.n = n
  c.allow_reflect = reflect
  c.allow_transmit = refract
  coverage = wp.clamp(o.cover, 0.0, 1.0)
  if kind == wp.static(TRANSPARENT):
    c.weight = wp.vec3(mix * (1.0 - coverage))
    if source_kind == wp.static(SOURCE_TRANSPARENT):
      c.weight = o.opaque * mix
    c.selection = mean(c.weight)
    return c
  if s.unlit or source_kind > wp.static(SOURCE_TRANSLUCENT):
    return c
  authored = source_kind != wp.static(SOURCE_PRINCIPLED)
  if authored:
    if (source_kind == wp.static(SOURCE_DIFFUSE) or source_kind == wp.static(SOURCE_TRANSLUCENT)) and kind != wp.static(
      DIFFUSE
    ):
      return c
    if source_kind == wp.static(SOURCE_GLOSSY) and kind != wp.static(DIELECTRIC):
      return c
    if (source_kind == wp.static(SOURCE_GLASS) or source_kind == wp.static(SOURCE_REFRACTION)) and kind != wp.static(GLASS):
      return c
  mu = wp.max(wp.dot(wi, n), 0.0)
  sheen = wp.vec3(0.0)
  sheen_rough = wp.clamp(s.fuzz_alpha, 1.0e-3, 1.0)
  if s.fuzz_weight > 0.0:
    sheen = s.fuzz_color * (s.fuzz_weight * lut.lookup2(table, mu, sheen_rough, wp.static(lut.SHEEN + 2048), 32))
  if kind == wp.static(SHEEN):
    c.weight = sheen * (mix * coverage)
    c.albedo = c.weight
    c.selection = mean(c.weight)
    if c.selection > 0.0:
      c.sheen_a = lut.lookup2(table, mu, sheen_rough, wp.static(lut.SHEEN), 32)
      c.sheen_b = lut.lookup2(table, mu, sheen_rough, wp.static(lut.SHEEN + 1024), 32)
      x, y = brdf.orthonormal_basis(n)
      v = wi - n * mu
      if wp.length_sq(v) > 1.0e-12:
        x = wp.normalize(v)
        y = wp.cross(n, x)
      c.x = x
      c.y = y
      if wp.abs(c.sheen_a) < 1.0e-5:
        c.selection = 0.0
    return c
  eta = wp.max(o.ior, 1.0e-5)
  base_f0 = wp.clamp(0.16 * s.reflectance * s.reflectance, 0.0, 0.999)
  specular = wp.vec3(1.0)
  if s.has_specular_color:
    specular = s.specular_color
  # Dielectric layering attenuates the diffuse branch, not the transmission branch.
  f0 = wp.vec3(base_f0)
  base_eta = (1.0 + wp.sqrt(base_f0)) / (1.0 - wp.sqrt(base_f0))
  coated = wp.clamp(s.clearcoat, 0.0, 1.0)
  coat_n = s.coat_normal
  if wp.length_sq(coat_n) == 0.0 or wp.dot(wi, coat_n) <= 0.0:
    coat_n = n
  coat_eta = wp.where(s.coat_ior > 0.0, s.coat_ior, 1.5)
  coat_f = albedo_estimate(table, s.clearcoat_roughness, wp.dot(wi, coat_n), coat_eta, wp.vec3(ior_f0(coat_eta)))
  sheen_scale = 1.0 - max_component(sheen)
  base_scale = (1.0 - coated * max_component(coat_f)) * sheen_scale
  opaque = (1.0 - s.metallic) * (1.0 - o.transmission)
  weight = mix * coverage * base_scale
  rough = s.perceptual_roughness
  c.eta = base_eta
  c.f0 = wp.cw_mul(f0, specular)
  if kind == wp.static(DIFFUSE):
    specular_albedo = albedo_estimate(table, rough, mu, base_eta, c.f0)
    if multiscatter and not authored:
      # Cycles layers under the closure's darkened weight, not its evaluation energy_scale.
      e = lut.lookup2(table, rough, mu, wp.static(lut.GGX_E), 32)
      fss = average_generalized_dielectric(base_eta, c.f0)
      specular_albedo = wp.cw_mul(specular_albedo, energy(table, c, rough, mu, fss)) * e
    scale = 1.0 - max_component(specular_albedo)
    base = o.opaque
    if o.transmission < 1.0:
      base = base / (1.0 - o.transmission)
    c.weight = base * (weight * opaque * scale)
    if authored:
      c.weight = o.opaque * (mix * coverage)
      if source_kind == wp.static(SOURCE_TRANSLUCENT):
        c.n = -n
    c.selection = mean(c.weight)
    c.albedo = c.weight
    c.tint = saturated(base)
    c.roughness = s.diffuse_roughness
    return c
  if kind == wp.static(DIELECTRIC):
    c.weight = wp.vec3(weight * opaque)
    if source_kind == wp.static(SOURCE_GLOSSY):
      c.f0 = wp.vec3(1.0)
      c.weight = s.base_color * (mix * coverage)
  elif kind == wp.static(METAL):
    c.weight = wp.vec3(weight * s.metallic)
    c.f0 = saturated(s.base_color)
    c.tint = wp.cw_mul(
      wp.lerp(c.f0, wp.vec3(1.0), wp.static((6.0 / 7.0) ** 5)), wp.vec3(1.0) - saturated(specular)
    ) * wp.static(7.0 / (6.0 / 7.0) ** 6)
  elif kind == wp.static(GLASS):
    c.weight = wp.vec3(weight * (1.0 - s.metallic) * o.transmission)
    c.eta = wp.where(backside, 1.0 / eta, eta)
    c.f0 = saturated(specular * ior_f0(eta))
    transmittance = saturated(o.tint)
    c.tint = wp.vec3(wp.sqrt(transmittance[0]), wp.sqrt(transmittance[1]), wp.sqrt(transmittance[2]))
    if authored:
      c.tint = transmittance
      c.f0 = wp.vec3(ior_f0(eta))
  else:
    c.weight = wp.vec3(mix * coverage * coated * sheen_scale)
    c.n = coat_n
    c.eta = coat_eta
    c.f0 = wp.vec3(ior_f0(coat_eta))
    rough = s.clearcoat_roughness
  if mean(c.weight) <= 0.0 or (not reflect and (kind != wp.static(GLASS) or not refract)):
    return c
  c.ax = wp.max(rough * rough, min_alpha)
  c.ay = c.ax
  x, y = brdf.orthonormal_basis(c.n)
  c.x = x
  c.y = y
  if (kind == wp.static(DIELECTRIC) or kind == wp.static(METAL)) and s.anisotropy > 0.0:
    tangent = s.tangent - c.n * wp.dot(c.n, s.tangent)
    if wp.length_sq(tangent) > 1.0e-8:
      c.x = wp.normalize(tangent)
      c.y = wp.cross(c.n, c.x)
      aspect = wp.sqrt(1.0 - s.anisotropy * 0.9)
      c.ax /= aspect
      c.ay *= aspect
  cosine = wp.max(wp.dot(wi, c.n), 0.0)
  rough = wp.sqrt(wp.sqrt(c.ax * c.ay))
  albedo = albedo_estimate(table, rough, cosine, c.eta, c.f0)
  fss = average_generalized_dielectric(c.eta, c.f0)
  if kind == wp.static(METAL):
    a = lut.lookup3(table, rough, cosine, 0.5, wp.static(lut.SCHLICK), 16)
    albedo = wp.lerp(c.f0, wp.vec3(1.0), a)
    fss = wp.lerp(c.f0, wp.vec3(1.0), 1.0 / 21.0) - c.tint * (1.0 / 126.0)
  elif kind == wp.static(GLASS):
    if source_kind == wp.static(SOURCE_REFRACTION):
      albedo = c.tint
    elif source_kind == wp.static(SOURCE_GLASS):
      albedo = c.tint
    else:
      albedo = albedo * wp.where(reflect, 1.0, 0.0) + wp.cw_mul(wp.vec3(1.0) - albedo, c.tint) * wp.where(refract, 1.0, 0.0)
    fss = c.tint
  c.albedo = wp.cw_mul(c.weight, albedo)
  c.selection = mean(c.albedo)
  if multiscatter or kind == wp.static(COAT):
    c.weight = wp.cw_mul(c.weight, energy(table, c, rough, cosine, fss))
  return c


@wp.func
def diffuse_g(mu: float) -> float:
  if mu < 1.0e-6:
    return wp.static(0.5 * wp.pi - 2.0 / 3.0) - mu
  s = wp.sqrt(wp.max(0.0, 1.0 - mu * mu))
  return s * (wp.acos(wp.min(mu, 1.0)) - 2.0 / 3.0 - s * mu) + (2.0 / 3.0) * (s / mu) * (1.0 - s * s * s)


@wp.func
def diffuse_value(c: Closure, co: float, ci: float, io: float) -> wp.vec3:
  if c.roughness < 1.0e-5:
    return c.weight * (co / wp.pi)
  # Fujii Oren–Nayar with energy compensation, as in Cycles bsdf_oren_nayar.h.
  a = 1.0 / (wp.pi + c.roughness * wp.static(0.5 * wp.pi - 2.0 / 3.0))
  b = c.roughness * a
  t = io - co * ci
  if t > 0.0:
    t /= wp.max(ci, co)
  eavg = wp.pi * a + wp.static((2.0 * wp.pi - 5.6) / 3.0) * b
  ei = wp.pi * a + b * diffuse_g(ci)
  eo = wp.pi * a + b * diffuse_g(co)
  f = wp.cw_div(wp.cw_mul(c.tint, c.tint), wp.vec3(1.0) - c.tint * (1.0 - eavg))
  f *= (eavg * (1.0 - ei) * (1.0 - eo)) / (wp.pi * (1.0 - eavg))
  return wp.cw_mul(c.weight, wp.vec3(a + b * t) + f) * co


@wp.func
def singular(c: Closure) -> bool:
  return c.ax * c.ay <= 1.0e-7


@wp.func
def smith(c: Closure, w: wp.vec3, cos_n: float) -> float:
  x = wp.dot(w, c.x) * c.ax
  y = wp.dot(w, c.y) * c.ay
  return (wp.sqrt(1.0 + (x * x + y * y) / (cos_n * cos_n)) - 1.0) * 0.5


@wp.func
def eval_pdf(c: Closure, wi: wp.vec3, wo: wp.vec3) -> tuple[wp.vec3, float]:
  """Single-scatter GGX with the Smith G2 / G1 split and transmission Jacobian of Cycles."""
  ci = wp.dot(c.n, wi)
  co = wp.dot(c.n, wo)
  zero = wp.vec3(0.0)
  if c.selection <= 0.0 or c.kind == wp.static(TRANSPARENT):
    return zero, 0.0
  if c.kind == wp.static(SHEEN):
    if co <= 0.0:
      return zero, 0.0
    x = c.sheen_a * wp.dot(c.x, wo) + c.sheen_b * co
    y = c.sheen_a * wp.dot(c.y, wo)
    a = c.sheen_a / (x * x + y * y + co * co)
    p = co * a * a / wp.pi
    return c.weight * p, p
  if c.kind == wp.static(DIFFUSE):
    if co <= 0.0:
      return zero, 0.0
    if c.source_kind == wp.static(SOURCE_TRANSLUCENT):
      return c.weight * (co / wp.pi), co / wp.pi
    return diffuse_value(c, co, wp.max(ci, 0.0), wp.dot(wi, wo)), co / wp.pi
  if ci <= 0.0 or singular(c) or co == 0.0:
    return zero, 0.0
  transmit = co < 0.0
  if transmit and (c.kind != wp.static(GLASS) or wp.abs(c.eta - 1.0) < 1.0e-4):
    return zero, 0.0
  h = wi + wo
  if transmit:
    h = -(wi + c.eta * wo)
  len = wp.length(h)
  if len <= 0.0:
    return zero, 0.0
  h /= len
  if wp.dot(h, wi) < 0.0:
    h = -h
  nh = wp.dot(c.n, h)
  ih = wp.dot(wi, h)
  if nh <= 0.0 or ih <= 0.0:
    return zero, 0.0
  r, t = microfacet_fresnel(c, ih)
  covered = mean(r + t)
  if covered <= 0.0:
    return zero, 0.0
  p_r = mean(r) / covered
  x = wp.dot(c.x, h) / c.ax
  y = wp.dot(c.y, h) / c.ay
  scale = x * x + y * y + nh * nh
  d = 1.0 / (wp.pi * c.ax * c.ay * scale * scale)
  li = smith(c, wi, ci)
  lo = smith(c, wo, co)
  jac = float(0.25)
  f = r
  branch = p_r
  if transmit:
    jac = wp.abs(ih * wp.dot(h, wo)) * (c.eta / len) * (c.eta / len)
    f = t
    branch = 1.0 - p_r
  common = d * jac / ci
  return wp.cw_mul(c.weight, f) * (common / (1.0 + li + lo)), common * branch / (1.0 + li)


@wp.func
def sample(c: Closure, wi: wp.vec3, ng: wp.vec3, u: float, v: float, branch: float) -> DirectionSample:
  s = DirectionSample()
  if c.selection <= 0.0:
    return s
  if c.kind == wp.static(TRANSPARENT):
    s.direction = -wi
    s.value = c.weight
    s.probability = 1.0
    s.delta = True
    return s
  if c.kind == wp.static(DIFFUSE) or c.kind == wp.static(SHEEN):
    a = 2.0 * wp.pi * u
    radius = wp.sqrt(v)
    x = radius * wp.cos(a)
    y = radius * wp.sin(a)
    z = wp.sqrt(1.0 - v)
    if c.kind == wp.static(SHEEN):
      s.direction = wp.normalize((x - z * c.sheen_b) * c.x + y * c.y + z * c.sheen_a * c.n)
    else:
      t, b = brdf.orthonormal_basis(c.n)
      s.direction = x * t + y * b + z * c.n
    s.crosses = c.source_kind == wp.static(SOURCE_TRANSLUCENT)
    if (wp.dot(ng, s.direction) < 0.0) == s.crosses:
      value, pdf = eval_pdf(c, wi, s.direction)
      s.value = value
      s.probability = pdf
    return s
  ci = wp.dot(c.n, wi)
  if ci <= 0.0:
    return s
  h = c.n
  s.delta = singular(c)
  if not s.delta:
    local = brdf.sample_ggx_vndf_cap(wp.vec3(wp.dot(wi, c.x), wp.dot(wi, c.y), ci), c.ax, c.ay, u, v)
    h = local[0] * c.x + local[1] * c.y + local[2] * c.n
  ih = wp.dot(h, wi)
  r, t = microfacet_fresnel(c, ih)
  weight = mean(r + t)
  if weight <= 0.0:
    return s
  pr = mean(r) / weight
  s.crosses = branch >= pr
  if s.crosses:
    inv = 1.0 / c.eta
    ct2 = 1.0 - inv * inv * (1.0 - ih * ih)
    if ct2 <= 0.0:
      return s
    s.direction = wp.normalize((ih * inv - wp.sqrt(ct2)) * h - inv * wi)
    s.delta = s.delta or wp.abs(c.eta - 1.0) < 1.0e-4
  else:
    s.direction = 2.0 * ih * h - wi
  if (wp.dot(ng, s.direction) < 0.0) != s.crosses or (wp.dot(c.n, s.direction) < 0.0) != s.crosses:
    return s
  if s.delta:
    s.value = wp.cw_mul(c.weight, wp.where(s.crosses, t, r))
    s.probability = wp.where(s.crosses, 1.0 - pr, pr)
  else:
    value, pdf = eval_pdf(c, wi, s.direction)
    s.value = value
    s.probability = pdf
  return s
