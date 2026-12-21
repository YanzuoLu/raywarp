"""Area lights (lighting.area_lights="ltc"): LTC shading and solid-angle shadow sampling.

Shapes (`LightShape`): rect, disk (an ellipse of semi-axes `half` = (a, b) along its axes: a
circle when equal), sphere, tube, of uniform surface radiance `color * intensity / projected area`
(the intensity is the point-light equivalent [cd]; a disk's area is pi a b).

Unshadowed radiance: linearly transformed cosines (Heitz, Dupuy, Hill, Neubelt 2016) fitted to the
renderer's GGX (`raywarp/data/ltc_ggx.npz`, tools/fit_ltc.py), specular = LTC(M^-1) x (F0
norm + (1 - F0) fresnel) x the multiscatter compensation, diffuse = LTC(identity) x diffuse color
(the exact Lambert form factor; a rough EON lobe's color is its directional albedo, the analytic
albedo ratio over Lambert: `material.make_shading_lobes`), under the coat and fuzz layers
(`material.make_layers`):

* rect: the polygon integral of the transformed corners, clipped to the horizon (exact clip);
* disk: the transformed ellipse (its two semi-axis vectors, `semi_axes`, need not stay orthogonal):
  wholly above the horizon, the elliptical cone's form factor (Heitz & Hill 2017, ltc_code
  `ltc_disk`); crossing it, the visible part between the polygons inscribed in and circumscribed
  about its arc above the horizon (`ltc.disk_integral`);
* sphere: the disk facing the shading point that subtends the same cone, horizon clipping by the
  equivalent sphere (Snyder's closed form instead of the course's table);
* tube: the rect facing the shading point that covers the cylinder's silhouette (2 r x l; the end
  caps are omitted).

Shadows: L = L_LTC x V, V = the fraction of `shadow_samples` rays reaching points on the light,
uniform in solid angle for rects (spherical rectangle sampling, Urena et al. 2013 / pbrt-v4) and
spheres (cone sampling), uniform in area for disks (the unit disk's points mapped onto the
ellipse: pdf_A = 1 / (pi a b)) and tubes; a disk's rays are weighted by the solid-angle density of
their points (`curved_weight`), so V is the visible share of the light's irradiance (the LTC
term), not of its area. The targets: the light's centre
for one sample (a hard shadow, noise-free), else points of a (0, 2)-sequence, digitally shifted
per screen tile and light, each pixel taking the run of its rank in its tile (`pattern_of`;
deterministic per pixel and seed): stratified per pixel, and neighbouring pixels sample
complementary parts of the light (the error is screen-space blue noise).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final, Literal, cast, overload

import numpy as np
import warp as wp

from raywarp._base.types import LightShape
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.generic import concrete, specialize
from raywarp.core.shade.lights import ltc, punctual
from raywarp.core.shade.lights.ltc import Frame, disk_integral, ellipse_integral, quad_integral, to_local
from raywarp.core.shade.materials import brdf, material, texture
from raywarp.core.shade.materials.material import Lobes
from raywarp.core.trace.rays import seeds

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

SHAPE_NONE: Final = int(LightShape.NONE)
SHAPE_RECT: Final = int(LightShape.RECT)
SHAPE_DISK: Final = int(LightShape.DISK)
SHAPE_SPHERE: Final = int(LightShape.SPHERE)
SHAPE_TUBE: Final = int(LightShape.TUBE)
# Shadow rays towards a point on a light end at this fraction of its distance (2^-10 short of it:
# the light's own emitter geometry is not an occluder), at any scene scale (an absolute gap of
# 1 mm cut most of the ray in a millimetre-scale scene).
SHADOW_END: Final = 1.0 - 2.0**-10


@wp.struct
class AreaLight:
  """One area light of one world (world-space frame; `axis_y` = normal x axis_x)."""

  shape: int
  cast_shadow: bool
  center: wp.vec3
  normal: wp.vec3  # emission direction (rect, disk)
  axis_x: wp.vec3  # rect width / disk semi-axis a / tube axis
  axis_y: wp.vec3
  half: wp.vec2  # rect half extents; disk semi-axes (a, b); tube (half length, -)
  radius: float  # sphere, tube (a disk's: a)
  radiance: wp.vec3
  range: float
  tex_id: int


# Degenerate zero-radius / zero-area guards for area-light packing and LTC evaluation: small enough
# to preserve micro-scale lights down to 1e-6 m while keeping float32 divisions finite.
MIN_AREA_RADIUS: Final = 1.0e-7
MIN_AREA: Final = 1.0e-20


@wp.func
def area_of(
  # In:
  light: punctual.Light,
) -> AreaLight:
  """The area form of a packed light (`punctual.Light`, shape != SHAPE_NONE)."""
  a = AreaLight()
  a.shape = light.shape
  a.cast_shadow = light.cast_shadow
  a.center = light.pos
  a.normal = light.dir
  a.axis_x = light.axis_x
  a.axis_y = light.axis_y
  a.half = light.half
  a.radius = wp.max(light.radius, wp.static(MIN_AREA_RADIUS))
  a.range = light.range
  a.radiance = light.radiance
  a.tex_id = light.tex_id
  return a


@wp.func
def semi_axes(
  # Model:
  light: AreaLight,
) -> tuple[wp.vec3, wp.vec3]:
  """A rect's half extents or a disk's semi-axes as vectors along its axes (`half`)."""
  return light.axis_x * light.half[0], light.axis_y * light.half[1]


@wp.func
def bound_radius(
  # In:
  shape: int,
  radius: float,
  half: wp.vec2,
) -> float:
  """The radius of a sphere about the centre that holds a packed light's emitter (`punctual.Light`
  shape, radius, half): a disk's larger semi-axis, a rect's half diagonal, else the larger of the
  radius and the half extents' length."""
  if shape == wp.static(SHAPE_DISK):
    return wp.max(half[0], half[1])
  return wp.max(radius, wp.length(half))


def bound_radii(
  shape: np.ndarray[[int], np.dtype[np.int32]],
  radius: np.ndarray[[int], np.dtype[np.float32]],
  half: np.ndarray[[int, 2], np.dtype[np.float32]],
) -> np.ndarray[[int], np.dtype[np.float32]]:
  """Host `bound_radius` of packed lights (their `shape`, `radius`, `half` fields, any leading
  dimensions)."""
  generic = np.maximum(radius, np.linalg.norm(half, axis=-1))
  return np.where(shape == SHAPE_DISK, half.max(axis=-1), generic).astype(np.float32)


@wp.func
def inside_planar(
  # In:
  shape: int,
  half: wp.vec2,
  x: float,
  y: float,
) -> bool:
  """Whether the point (x, y) of a rect's or disk's plane (along its axes, from its centre) is on
  its emitting surface: |x| <= a, |y| <= b, or (x / a)^2 + (y / b)^2 <= 1."""
  if shape == wp.static(SHAPE_DISK):
    u = x / wp.max(half[0], wp.static(MIN_AREA_RADIUS))
    v = y / wp.max(half[1], wp.static(MIN_AREA_RADIUS))
    return u * u + v * v <= 1.0
  return wp.abs(x) <= half[0] and wp.abs(y) <= half[1]


@wp.func
def facing_axes(
  # Model:
  light: AreaLight,
  # In:
  point: wp.vec3,
) -> tuple[wp.vec3, wp.vec3, wp.vec3]:
  """(centre, axis u, axis v) of the disk (sphere) or rect (tube) facing `point`."""
  w = light.center - point
  if light.shape == wp.static(SHAPE_SPHERE):
    d2 = wp.length_sq(w)
    if d2 <= 1.0e-20:
      return light.center, light.axis_x * light.radius, light.axis_y * light.radius
    r2 = light.radius * light.radius
    # The disk at the centre that subtends the sphere's cone: r d / sqrt(d^2 - r^2).
    rd = light.radius * wp.sqrt(d2 / wp.max(d2 - r2, 1.0e-4 * d2))
    u, v = texture.orthonormal_basis(w / wp.sqrt(d2))
    return light.center, u * rd, v * rd
  # Tube: the silhouette rect, across = perpendicular to the axis and the view of the axis.
  across = wp.cross(light.axis_x, w)
  if wp.length_sq(across) < 1.0e-20:
    t1, _t2 = texture.orthonormal_basis(light.axis_x)
    across = t1
  return light.center, light.axis_x * light.half[0], wp.normalize(across) * light.radius


@wp.struct
class LocalShape:
  """An area light's shape in an LTC frame, relative to the shading point (`local_shape`): a quad's
  four corners (rect, tube), else an ellipse's centre and two axes (`p0`, `p1`, `p2`): a disk light
  (`disk`) or a sphere's facing disk."""

  quad: bool
  disk: bool
  p0: wp.vec3
  p1: wp.vec3
  p2: wp.vec3
  p3: wp.vec3


@wp.func
def local_shape(
  # Model:
  light: AreaLight,
  # In:
  point: wp.vec3,
  fr: Frame,
) -> LocalShape:
  """The light's shape seen from `point`, in the frame `fr` (shared by the LTC integrals)."""
  s = LocalShape()
  if light.shape == wp.static(SHAPE_RECT) or light.shape == wp.static(SHAPE_TUBE):
    c = light.center
    u, v = semi_axes(light)
    if light.shape == wp.static(SHAPE_TUBE):
      c, u, v = facing_axes(light, point)
    q = c - point
    s.quad = True
    s.p0 = to_local(fr, q - u - v)
    s.p1 = to_local(fr, q + u - v)
    s.p2 = to_local(fr, q + u + v)
    s.p3 = to_local(fr, q - u + v)
    return s
  c = light.center
  u, v = semi_axes(light)
  if light.shape == wp.static(SHAPE_SPHERE):
    c, u, v = facing_axes(light, point)
  s.quad = False
  s.disk = light.shape == wp.static(SHAPE_DISK)
  s.p0 = to_local(fr, c - point)
  s.p1 = to_local(fr, u)
  s.p2 = to_local(fr, v)
  return s


@wp.func
def shape_integral(
  # In:
  s: LocalShape,
  m: wp.mat33,
) -> float:
  """Clamped-cosine integral of a local shape through the LTC M^-1 `m`: a quad's, a disk's or a
  sphere's facing disk's (horizon clipped as the sphere)."""
  if s.quad:
    return quad_integral(m @ s.p0, m @ s.p1, m @ s.p2, m @ s.p3)
  if s.disk:
    return disk_integral(m @ s.p0, m @ s.p1, m @ s.p2)
  return ellipse_integral(m @ s.p0, m @ s.p1, m @ s.p2)


@wp.func(inline=True)
def above_horizon(
  # Model:
  light: AreaLight,
  # In:
  point: wp.vec3,
  normal: wp.vec3,
) -> bool:
  """Whether any point of the emitter is above the shading point's horizon (plane of `normal`).

  The LTC transform shears the cosine's horizon, so clipping the transformed shape alone can light
  a receiver from an emitter wholly below its own horizon. The shape's support along `normal`
  (its extent from the centre; the light's axes are an orthonormal frame: a disk's is
  sqrt((a x)^2 + (b y)^2)) rejects only emitters wholly below or tangent to it: one crossing the
  horizon keeps its LTC integral.
  """
  x = wp.dot(light.axis_x, normal)
  y = wp.dot(light.axis_y, normal)
  extent = light.radius * wp.length(normal)
  if light.shape == wp.static(SHAPE_RECT):
    extent = wp.abs(x) * light.half[0] + wp.abs(y) * light.half[1]
  elif light.shape == wp.static(SHAPE_DISK):
    ax = light.half[0] * x
    by = light.half[1] * y
    extent = wp.sqrt(ax * ax + by * by)
  elif light.shape == wp.static(SHAPE_TUBE):
    radial = normal - light.axis_x * x
    extent = wp.abs(x) * light.half[0] + light.radius * wp.length(radial)
  return wp.dot(light.center - point, normal) + extent > 0.0


@wp.func(inline=True)
def _emitter_range_window(
  # Model:
  light: AreaLight,
  # In:
  point: wp.vec3,
) -> float:
  """Emitter-side front-face and range window at `point` (no receiver horizon check)."""
  if light.shape == wp.static(SHAPE_RECT) or light.shape == wp.static(SHAPE_DISK):
    if wp.dot(point - light.center, light.normal) <= 0.0:
      return 0.0
  if light.range <= 0.0:
    return 1.0  # range 0: no window (unbounded reach), as a punctual light (`punctual.eval_light`)
  d2 = wp.length_sq(light.center - point)
  factor = d2 / (light.range * light.range)
  window = wp.clamp(1.0 - factor * factor, 0.0, 1.0)
  return window * window


@wp.func(inline=True)
def range_window(
  # Model:
  light: AreaLight,
  # In:
  point: wp.vec3,
  normal: wp.vec3,
) -> float:
  """The squared range window of the light at `point` (the punctual lights' window at the distance
  to the centre: light-grid consistent; range 0: 1, unbounded); 0 behind a one-sided emitter
  (rect, disk) or when the whole emitter is below the receiver's shading horizon."""
  if not above_horizon(light, point, normal):
    return 0.0
  return _emitter_range_window(light, point)


@wp.func(inline=True)
def _back_translucency(
  # Model:
  light: AreaLight,
  # In:
  fr: Frame,
  lobes: Lobes,
  point: wp.vec3,
) -> wp.vec3:
  """Thin-walled back-lit diffuse translucency form factor times tint for area light `light`."""
  back_shape = local_shape(light, point, ltc.with_axes(fr, fr.t1, -fr.t2, -fr.n))
  back_ff = shape_integral(back_shape, wp.identity(3, dtype=float))
  base_diff = wp.where(wp.length_sq(lobes.thin_walled_diffuse) > 0.0, lobes.thin_walled_diffuse, lobes.diffuse_color)
  trans_tint = wp.cw_mul(base_diff, lobes.subsurface_color) * wp.clamp(lobes.subsurface_weight, 0.0, 1.0)
  return trans_tint * back_ff


@wp.func
def sample_rect_texture(
  # Model:
  light: AreaLight,
  textures: wp.array1d[wp.Texture2D],
  # In:
  point: wp.vec3,
  ray_dir: wp.vec3,
  roughness: float,
) -> wp.vec3:
  """Heitz-Hill LTC mip-filtered texture lookup for a textured RectLight (`light.tex_id >= 0`):
  intersects `(point, ray_dir)` with the rect plane to locate the dominant texture UV and picks a
  mip level matching the cone footprint on the rectangle."""
  if light.tex_id < 0 or light.tex_id >= textures.shape[0]:
    return wp.vec3(1.0)
  denom = wp.dot(ray_dir, light.normal)
  # Intersect with the rect plane; if parallel/away, fall back to ray toward rect center.
  d = ray_dir
  if denom >= -1.0e-5:
    to_c = light.center - point
    dlen = wp.length(to_c)
    d = wp.where(dlen > 1.0e-6, to_c / wp.max(dlen, 1.0e-6), -light.normal)
    denom = wp.dot(d, light.normal)
  t = wp.max(wp.dot(light.center - point, light.normal) / wp.min(denom, -1.0e-5), 0.0)
  hit_p = point + d * t - light.center
  u = wp.clamp(0.5 + wp.dot(hit_p, light.axis_x) / wp.max(2.0 * light.half[0], 1.0e-5), 0.0, 1.0)
  v = wp.clamp(0.5 + wp.dot(hit_p, light.axis_y) / wp.max(2.0 * light.half[1], 1.0e-5), 0.0, 1.0)
  min_side = wp.max(wp.min(2.0 * light.half[0], 2.0 * light.half[1]), 1.0e-4)
  tex = textures[light.tex_id]
  tex_dim = wp.max(float(wp.max(tex.width, tex.height)), 1.0)
  footprint = wp.max(t * roughness * roughness, 1.0e-4) / min_side
  lod = wp.clamp(wp.log2(wp.max(footprint * tex_dim, 1.0)), 0.0, wp.log2(tex_dim))
  c = texture.tex2d_lod_f4(tex, u, v, lod)
  return wp.vec3(c[0], c[1], c[2])


type EvalAreaLight = Callable[[AreaLight, Frame, Lobes, wp.vec3], wp.vec3]
type EvalAreaLightSplit = Callable[[AreaLight, Frame, Lobes, wp.vec3], tuple[wp.vec3, wp.vec3]]


@overload
def make_eval_area_light(
  *,
  clearcoat: bool,
  anisotropy: bool = False,
  fuzz: bool = False,
  coat_normal: bool = False,
  coat_layer: bool = False,
  bound: int = 0,
  split: Literal[False] = False,
) -> EvalAreaLight: ...


@overload
def make_eval_area_light(
  *,
  clearcoat: bool,
  anisotropy: bool = False,
  fuzz: bool = False,
  coat_normal: bool = False,
  coat_layer: bool = False,
  bound: int = 0,
  split: Literal[True],
) -> EvalAreaLightSplit: ...


@overload
def make_eval_area_light(
  *,
  clearcoat: bool,
  anisotropy: bool = False,
  fuzz: bool = False,
  coat_normal: bool = False,
  coat_layer: bool = False,
  bound: int = 0,
  split: bool,
) -> EvalAreaLight | EvalAreaLightSplit: ...


@specialize
def make_eval_area_light(  # noqa: C901  # layered + split LTC area light shading
  *,
  clearcoat: bool,
  anisotropy: bool = False,
  fuzz: bool = False,
  coat_normal: bool = False,
  coat_layer: bool = False,
  bound: int = 0,
  split: bool = False,
) -> EvalAreaLight | EvalAreaLightSplit:
  """eval_area_light(light, fr, lobes, point) -> unshadowed radiance of an area light at `point`
  towards the frame's view: the base lobes' LTC integrals (specular, diffuse) under the coat's LTC
  integral and the fuzz lobe (`material.make_layers`: the layering law of every light). With
  `split`, returns `(diffuse, specular)` separately (their sum equals the unsplit radiance).

  The flags are their Features (each lobe compiled in only with its flag). Approximations of LTC
  integrals fitted to isotropic GGX: the anisotropic specular lobe's isotropic LTC (alpha,
  OpenPBR's mean roughness) about its bent normal (`ltc.make_frame_func`), the coat's LTC about
  its own normal (the base under it scaled at the view: `material.coat_base_scale` at the coat's
  NoV), the fuzz lobe evaluated toward the light's centre times its cosine form factor (pi FF L:
  exact for small lights; the Charlie lobe is broad). `bound` (Features.bound): the coat and layers
  class bits read the build word's material copy (`Lobes.bits`).
  """
  layers = material.make_layers(clearcoat=clearcoat, layered_coat=coat_normal or coat_layer, fuzz=fuzz, bound=bound)
  gate = toggles.bound_on(bound)
  field = toggles.bound_on(bound, high=True)

  @wp.func
  @concrete(**{"return": tuple[wp.vec3, wp.vec3] if split else wp.vec3})
  def eval_area_light(  # noqa: C901  # layered + split + thin-walled LTC area light shading
    # Model:
    light: AreaLight,
    # In:
    fr: Frame,
    lobes: Lobes,
    point: wp.vec3,
  ) -> wp.vec3 | tuple[wp.vec3, wp.vec3]:
    """Unshadowed radiance of an area light at `point` towards the frame's view."""
    window = _emitter_range_window(light, point)
    if window <= 0.0:
      if wp.static(split):
        return wp.vec3(0.0), wp.vec3(0.0)
      else:
        return wp.vec3(0.0)
    front_ok = above_horizon(light, point, fr.n)
    back_ok = lobes.thin_walled and lobes.subsurface_weight > 0.0 and above_horizon(light, point, -fr.n)
    if not front_ok and not back_ok:
      if wp.static(split):
        return wp.vec3(0.0), wp.vec3(0.0)
      else:
        return wp.vec3(0.0)
    layered = False
    if wp.static(anisotropy or fuzz or coat_normal):
      layered = gate(lobes.bits, wp.static(toggles.CLASS_LAYERS))
    radiance = light.radiance * window
    spec_part = wp.vec3(0.0)
    diff_part = wp.vec3(0.0)
    coat = wp.vec3(0.0)
    sheen = wp.vec3(0.0)
    if front_ok:
      shape = local_shape(light, point, fr)
      spec_shape = shape
      if wp.static(anisotropy):
        if layered and field(lobes.bits2, wp.static(toggles.LAYER_ANISOTROPY)) and lobes.anisotropy > 0.0:
          spec_shape = local_shape(light, point, ltc.with_axes(fr, fr.spec_t1, fr.spec_t2, fr.spec_n))
      spec_part = fr.spec * shape_integral(spec_shape, fr.minv)
      diffuse_ff = float(0.0)
      if wp.length_sq(lobes.diffuse_color) > 0.0 or (wp.static(fuzz) and layered):
        diffuse_ff = shape_integral(shape, wp.identity(3, dtype=float))
        diff_part = lobes.diffuse_color * diffuse_ff
      if wp.static(clearcoat):
        if gate(lobes.bits, wp.static(toggles.CLASS_COAT)) and lobes.coat > 0.0:
          coat_shape = shape
          if wp.static(coat_normal):
            if layered:
              coat_shape = local_shape(light, point, ltc.with_axes(fr, fr.coat_t1, fr.coat_t2, fr.coat_n))
          coat = radiance * (fr.coat_spec * shape_integral(coat_shape, fr.coat_minv))
      if wp.static(fuzz):
        if layered and lobes.fuzz_weight > 0.0:
          to_l = light.center - point
          l2 = wp.length_sq(to_l)
          if l2 > 1.0e-12:
            sheen = wp.cw_mul(fuzz_toward(lobes, fr, to_l / wp.sqrt(l2)), radiance) * (wp.pi * diffuse_ff)
    if back_ok:
      diff_part = diff_part + _back_translucency(light, fr, lobes, point)
    if wp.static(split):
      diff_out = layers(lobes, wp.cw_mul(diff_part, radiance), wp.vec3(0.0), lobes.coat_nov, wp.vec3(0.0))
      spec_out = layers(lobes, wp.cw_mul(spec_part, radiance), coat, lobes.coat_nov, sheen)
      return diff_out, spec_out
    else:
      return layers(lobes, wp.cw_mul(diff_part + spec_part, radiance), coat, lobes.coat_nov, sheen)

  return cast(EvalAreaLightSplit, eval_area_light) if split else cast(EvalAreaLight, eval_area_light)


@specialize
def make_eval_area_light_textured(  # noqa: C901, PLR0915  # layered + textured LTC area light shading
  *,
  clearcoat: bool,
  anisotropy: bool = False,
  fuzz: bool = False,
  coat_normal: bool = False,
  coat_layer: bool = False,
  bound: int = 0,
  split: bool = False,
):
  """eval_area_light_textured(lit, light, fr, lobes, point) -> unshadowed radiance of an area
  light with Heitz-Hill LTC mip-filtered lookup for textured RectLights (`light.tex_id >= 0`). With
  `split`, returns `(diffuse, specular)` separately."""
  layers = material.make_layers(clearcoat=clearcoat, layered_coat=coat_normal or coat_layer, fuzz=fuzz, bound=bound)
  gate = toggles.bound_on(bound)
  field = toggles.bound_on(bound, high=True)

  @wp.func
  @concrete(**{"return": tuple[wp.vec3, wp.vec3] if split else wp.vec3})
  def eval_area_light_textured(  # noqa: C901, PLR0915  # layered + split + textured + thin-walled LTC
    # Model:
    extras: wp.array1d[punctual.LightExtras],
    light: AreaLight,
    # In:
    fr: Frame,
    lobes: Lobes,
    point: wp.vec3,
  ) -> wp.vec3 | tuple[wp.vec3, wp.vec3]:
    """Unshadowed radiance of a (possibly textured) area light at `point`."""
    window = _emitter_range_window(light, point)
    if window <= 0.0:
      if wp.static(split):
        return wp.vec3(0.0), wp.vec3(0.0)
      else:
        return wp.vec3(0.0)
    front_ok = above_horizon(light, point, fr.n)
    back_ok = lobes.thin_walled and lobes.subsurface_weight > 0.0 and above_horizon(light, point, -fr.n)
    if not front_ok and not back_ok:
      if wp.static(split):
        return wp.vec3(0.0), wp.vec3(0.0)
      else:
        return wp.vec3(0.0)
    layered = False
    if wp.static(anisotropy or fuzz or coat_normal):
      layered = gate(lobes.bits, wp.static(toggles.CLASS_LAYERS))
    has_tex = light.shape == wp.static(SHAPE_RECT) and light.tex_id >= 0 and extras.shape[0] > 0
    radiance = light.radiance * window
    spec_term = wp.vec3(0.0)
    diff_term = wp.vec3(0.0)
    coat = wp.vec3(0.0)
    sheen = wp.vec3(0.0)
    if front_ok:
      shape = local_shape(light, point, fr)
      spec_shape = shape
      spec_n = fr.n
      if wp.static(anisotropy):
        if layered and field(lobes.bits2, wp.static(toggles.LAYER_ANISOTROPY)) and lobes.anisotropy > 0.0:
          spec_shape = local_shape(light, point, ltc.with_axes(fr, fr.spec_t1, fr.spec_t2, fr.spec_n))
          spec_n = fr.spec_n
      spec_term = fr.spec * shape_integral(spec_shape, fr.minv)
      if has_tex:
        dom = brdf.dominant_direction(fr.view, spec_n, lobes.alpha)
        spec_tex = sample_rect_texture(light, extras[0].textures, point, dom, lobes.perceptual_roughness)
        spec_term = wp.cw_mul(spec_term, spec_tex)
      diffuse_ff = float(0.0)
      if wp.length_sq(lobes.diffuse_color) > 0.0 or (wp.static(fuzz) and layered):
        diffuse_ff = shape_integral(shape, wp.identity(3, dtype=float))
        diff_term = lobes.diffuse_color * diffuse_ff
        if has_tex:
          to_c = light.center - point
          d_vec = wp.normalize(to_c / wp.max(wp.length(to_c), 1.0e-6) + fr.n * 0.25)
          diff_tex = sample_rect_texture(light, extras[0].textures, point, d_vec, 0.85)
          diff_term = wp.cw_mul(diff_term, diff_tex)
      if wp.static(clearcoat):
        if gate(lobes.bits, wp.static(toggles.CLASS_COAT)) and lobes.coat > 0.0:
          coat_shape = shape
          if wp.static(coat_normal):
            if layered:
              coat_shape = local_shape(light, point, ltc.with_axes(fr, fr.coat_t1, fr.coat_t2, fr.coat_n))
          coat_s = fr.coat_spec * shape_integral(coat_shape, fr.coat_minv)
          if has_tex:
            c_n = fr.n
            if wp.static(coat_normal):
              if layered:
                c_n = fr.coat_n
            c_dom = brdf.dominant_direction(fr.view, c_n, lobes.coat_alpha)
            coat = wp.cw_mul(
              radiance, sample_rect_texture(light, extras[0].textures, point, c_dom, lobes.coat_roughness) * coat_s
            )
          else:
            coat = radiance * coat_s
      if wp.static(fuzz):
        if layered and lobes.fuzz_weight > 0.0:
          to_l = light.center - point
          l2 = wp.length_sq(to_l)
          if l2 > 1.0e-12:
            sheen = wp.cw_mul(fuzz_toward(lobes, fr, to_l / wp.sqrt(l2)), radiance) * (wp.pi * diffuse_ff)
    if back_ok:
      back_diff = _back_translucency(light, fr, lobes, point)
      if has_tex:
        to_c = light.center - point
        d_vec = wp.normalize(to_c / wp.max(wp.length(to_c), 1.0e-6) - fr.n * 0.25)
        back_diff = wp.cw_mul(back_diff, sample_rect_texture(light, extras[0].textures, point, d_vec, 0.85))
      diff_term = diff_term + back_diff
    if wp.static(split):
      zero = wp.vec3(0.0)
      diff_out = layers(lobes, wp.cw_mul(diff_term, radiance), zero, lobes.coat_nov, zero)
      spec_out = layers(lobes, wp.cw_mul(spec_term, radiance), coat, lobes.coat_nov, sheen)
      return diff_out, spec_out
    else:
      return layers(lobes, wp.cw_mul(diff_term + spec_term, radiance), coat, lobes.coat_nov, sheen)

  return eval_area_light_textured


@wp.func
def fuzz_toward(
  # In:
  lobes: Lobes,
  fr: Frame,
  l: wp.vec3,
) -> wp.vec3:
  """The fuzz lobe F color f_charlie(l, v) (normalised: `Lobes.fuzz_norm`; no cosine) for light
  from `l` and the frame's view (`Frame.view`)."""
  nol = wp.dot(fr.n, l)
  if nol <= 0.0:
    return wp.vec3(0.0)
  nov = wp.max(wp.dot(fr.n, fr.view), 1.0e-4)
  hv = l + fr.view
  h_len = wp.length(hv)
  h = wp.where(h_len > 1.0e-12, hv / wp.max(h_len, 1.0e-12), fr.n)
  d = brdf.d_charlie(lobes.fuzz_alpha, wp.max(wp.dot(fr.n, h), 0.0))
  return lobes.fuzz_color * (lobes.fuzz_weight * lobes.fuzz_norm * d * brdf.v_neubelt(nov, nol))


# Shadow sampling -------------------------------------------------------------------------------


@wp.func
def _angle_between(
  # In:
  a: wp.vec3,
  b: wp.vec3,
) -> float:
  """Angle between unit vectors a and b (stable near 0 and pi)."""
  if wp.dot(a, b) < 0.0:
    return wp.pi - 2.0 * wp.asin(wp.min(wp.length(a + b) * 0.5, 1.0))
  return 2.0 * wp.asin(wp.min(wp.length(b - a) * 0.5, 1.0))


@wp.struct
class SphericalRect:
  """A rect s + [0, 1] ex + [0, 1] ey seen from a point p, set up for solid-angle sampling
  (`spherical_rect`; pbrt-v4's SphericalRectangle): the per-point part shared by its samples."""

  p: wp.vec3
  s: wp.vec3
  ex: wp.vec3
  ey: wp.vec3
  rx: wp.vec3
  ry: wp.vec3
  rz: wp.vec3
  x0: float
  x1: float
  y0: float
  y1: float
  z0: float
  b0: float
  b1: float
  g01: float  # g0 + g1 - 2 pi
  g23: float  # g2 + g3
  tiny: bool  # solid angle < 1e-3: sampled uniformly in area


@wp.func
def spherical_rect(
  # In:
  p: wp.vec3,
  s: wp.vec3,
  ex: wp.vec3,
  ey: wp.vec3,
) -> SphericalRect:
  """The sampling setup of the rect s + [0, 1] ex + [0, 1] ey seen from p."""
  r = SphericalRect()
  r.p = p
  r.s = s
  r.ex = ex
  r.ey = ey
  exl = wp.length(ex)
  eyl = wp.length(ey)
  if exl <= 0.0 or eyl <= 0.0:
    r.tiny = True
    return r
  rx = ex / exl
  ry = ey / eyl
  rz = wp.cross(rx, ry)
  dl = s - p
  x0 = wp.dot(dl, rx)
  y0 = wp.dot(dl, ry)
  z0 = wp.dot(dl, rz)
  if z0 > 0.0:
    rz = -rz
    z0 = -z0
  x1 = x0 + exl
  y1 = y0 + eyl
  v00 = wp.vec3(x0, y0, z0)
  v01 = wp.vec3(x0, y1, z0)
  v10 = wp.vec3(x1, y0, z0)
  v11 = wp.vec3(x1, y1, z0)
  n0 = wp.normalize(wp.cross(v00, v10))
  n1 = wp.normalize(wp.cross(v10, v11))
  n2 = wp.normalize(wp.cross(v11, v01))
  n3 = wp.normalize(wp.cross(v01, v00))
  g0 = _angle_between(-n0, n1)
  g1 = _angle_between(-n1, n2)
  g2 = _angle_between(-n2, n3)
  g3 = _angle_between(-n3, n0)
  solid_angle = g0 + g1 + g2 + g3 - 2.0 * wp.pi
  r.tiny = solid_angle < 1.0e-3
  r.rx = rx
  r.ry = ry
  r.rz = rz
  r.x0 = x0
  r.x1 = x1
  r.y0 = y0
  r.y1 = y1
  r.z0 = z0
  r.b0 = n0[2]
  r.b1 = n2[2]
  r.g01 = g0 + g1 - 2.0 * wp.pi
  r.g23 = g2 + g3
  return r


@wp.func
def sample_rect(
  # In:
  r: SphericalRect,
  u: wp.vec2,
) -> wp.vec3:
  """Point `u` of a set-up rect, uniform in solid angle seen from its point (pbrt-v4)."""
  if r.tiny:
    return r.s + r.ex * u[0] + r.ey * u[1]
  b0 = r.b0
  b1 = r.b1
  z0 = r.z0
  au = u[0] * r.g01 + (u[0] - 1.0) * r.g23
  sa = wp.sin(au)
  num = wp.cos(au) * b0 - b1
  # Multiply numerator and denominator by |sin(au)| so `au = -pi` (`sin(au) == 0`, e.g. u[0] = 0.5
  # on centered symmetric rects) evaluates cleanly to `cu = 0` without 0/0 or inf NaN.
  cu = (
    wp.where(num * sa >= 0.0, 1.0, -1.0)
    * wp.abs(sa)
    / wp.sqrt(wp.max(num * num + (b0 * sa) * (b0 * sa), 1.0e-30))
  )
  cu = wp.clamp(cu, -0.99999994, 0.99999994)
  xu = -(cu * z0) / wp.sqrt(wp.max(1.0 - cu * cu, 0.0))
  xu = wp.clamp(xu, r.x0, r.x1)
  dd = wp.sqrt(xu * xu + z0 * z0)
  h0 = r.y0 / wp.sqrt(dd * dd + r.y0 * r.y0)
  h1 = r.y1 / wp.sqrt(dd * dd + r.y1 * r.y1)
  hv = h0 + u[1] * (h1 - h0)
  hvsq = hv * hv
  yv = wp.where(hvsq < 1.0 - 1.0e-6, (hv * dd) / wp.sqrt(wp.max(1.0 - hvsq, 1.0e-12)), r.y1)
  return r.p + r.rx * xu + r.ry * yv + r.rz * z0


@wp.func
def rect_of(
  # Model:
  light: AreaLight,
  # In:
  origin: wp.vec3,
) -> SphericalRect:
  """The sampling setup of a rect light seen from `origin` (`sample_rect`; shared by the samples of
  one shading point)."""
  ex = light.axis_x * light.half[0]
  ey = light.axis_y * light.half[1]
  return spherical_rect(origin, light.center - ex - ey, ex * 2.0, ey * 2.0)


@wp.func
def sample_curved(
  # Model:
  light: AreaLight,
  # In:
  origin: wp.vec3,
  u: wp.vec2,
) -> wp.vec3:
  """A point of a sphere, disk or tube light for a shadow ray from `origin` (a rect's:
  `sample_rect`): uniform in a sphere's cone, in a disk's area (pdf_A = 1 / (pi a b)) and in the
  tube's facing rect."""
  if light.shape == wp.static(SHAPE_SPHERE):
    w = light.center - origin
    d2 = wp.length_sq(w)
    r2 = light.radius * light.radius
    if d2 <= r2:
      return light.center
    d = wp.sqrt(d2)
    w = w / d
    # Uniform in the cone of the sphere, then the near intersection with it.
    cos_max = wp.sqrt(wp.max(1.0 - r2 / d2, 0.0))
    cos_t = 1.0 - u[0] * (1.0 - cos_max)
    sin_t = wp.sqrt(wp.max(1.0 - cos_t * cos_t, 0.0))
    phi = wp.static(2.0 * np.pi) * u[1]
    t1, t2 = texture.orthonormal_basis(w)
    dirn = w * cos_t + (t1 * wp.cos(phi) + t2 * wp.sin(phi)) * sin_t
    proj = d * cos_t
    t = proj - wp.sqrt(wp.max(r2 - d2 + proj * proj, 0.0))
    return origin + dirn * t
  if light.shape == wp.static(SHAPE_DISK):
    # Uniform in the unit disk, mapped affinely onto the ellipse (uniform in its area).
    r = wp.sqrt(u[0])
    phi = wp.static(2.0 * np.pi) * u[1]
    return light.center + light.axis_x * (light.half[0] * r * wp.cos(phi)) + light.axis_y * (light.half[1] * r * wp.sin(phi))
  c, ax, ay = facing_axes(light, origin)
  return c + ax * (2.0 * u[0] - 1.0) + ay * (2.0 * u[1] - 1.0)


@wp.func
def curved_weight(
  # Model:
  light: AreaLight,
  # In:
  cos_r: float,
  direction: wp.vec3,
  d2: float,
  d2_ref: float,
) -> float:
  """Relative weight of a shadow ray toward a point of `sample_curved` (unit `direction` from the
  receiver, at squared distance `d2`; `cos_r` its clamped receiver cosine) in the visible share
  V = sum(w x visibility) / sum(w) of the light's irradiance.

  A disk's points are uniform in its area (pdf_A = 1 / area): w = cos_r x max(-n_l . wi, 0) /
  (d^2 pdf_A), the receiver cosine times the area-to-solid-angle Jacobian; the area and the centre's
  squared distance `d2_ref` (which keeps the weights O(1) at any scale) are common factors that
  the ratio drops. Spheres (uniform in solid angle) and tubes keep the receiver cosine.
  """
  if light.shape == wp.static(SHAPE_DISK):
    return cos_r * wp.max(-wp.dot(light.normal, direction), 0.0) * (d2_ref / wp.max(d2, 1.0e-30))
  return cos_r


# The shadow points' sequence: the (0, 2)-sequence in base 2 (van der Corput and Sobol's second
# dimension, Kollig & Keller 2002) under a random digital shift (XOR), its points as 32-bit
# fractions; 2^-24 maps their top 24 bits into [0, 1). The pixels' ranks in their tiles take a
# hash-based Owen scramble (Burley 2020: the Laine-Karras permutation of the bit-reversed value).
# An Owen scramble of the points as well renders the same penumbra fixture (error vs 256 rays, 2 x
# 2 block means 0.035 both) for two more scrambles per ray.
_TOP_BIT = wp.constant(wp.uint32(1 << 31))
_LK0 = wp.constant(wp.uint32(0x6C50B47C))
_LK1 = wp.constant(wp.uint32(0xB82F1E52))
_LK2 = wp.constant(wp.uint32(0xC7AFE638))
_LK3 = wp.constant(wp.uint32(0x8D22F6E6))
_BITS1 = wp.constant(wp.uint32(0x55555555))
_BITS2 = wp.constant(wp.uint32(0x33333333))
_BITS4 = wp.constant(wp.uint32(0x0F0F0F0F))
_BITS8 = wp.constant(wp.uint32(0x00FF00FF))
_TO_UNIT: Final = 2.0**-24


@wp.func
def reverse_bits(
  # In:
  x: wp.uint32,
) -> wp.uint32:
  """`x` with its 32 bits in reverse order."""
  x = ((x >> wp.uint32(1)) & _BITS1) | ((x & _BITS1) << wp.uint32(1))
  x = ((x >> wp.uint32(2)) & _BITS2) | ((x & _BITS2) << wp.uint32(2))
  x = ((x >> wp.uint32(4)) & _BITS4) | ((x & _BITS4) << wp.uint32(4))
  x = ((x >> wp.uint32(8)) & _BITS8) | ((x & _BITS8) << wp.uint32(8))
  return (x >> wp.uint32(16)) | (x << wp.uint32(16))


@wp.func
def owen_scramble(
  # In:
  x: wp.uint32,
  seed: wp.uint32,
) -> wp.uint32:
  """A nested uniform (Owen) scramble of the binary fraction `x` keyed by `seed` (Burley 2020):
  each bit flips by a hash of the bits above it, so aligned runs keep their structure (a net stays
  a net, an aligned block of indices maps onto one) and every value is uniform over the keys."""
  x = reverse_bits(x)
  x = x + seed
  x = x ^ (x * _LK0)
  x = x ^ (x * _LK1)
  x = x ^ (x * _LK2)
  x = x ^ (x * _LK3)
  return reverse_bits(x)


@wp.func
def sequence_point(
  # In:
  j: int,
  pattern: wp.vec3i,
) -> wp.vec2:
  """Point j of the shadow sequence under the digital shift of `pattern` (`pattern_of`: its y and
  z, XOR-ed into the bits): every point is uniform in the unit square, and every run of 2^m points
  starting at a multiple of 2^m stays a (0, m, 2)-net (one point in each of the 2^m elementary
  boxes of every shape)."""
  i = wp.uint32(j)
  x = wp.uint32(0)
  y = wp.uint32(0)
  b = _TOP_BIT
  v = _TOP_BIT
  while i != wp.uint32(0):
    if (i & wp.uint32(1)) != wp.uint32(0):
      x = x ^ b
      y = y ^ v
    i = i >> wp.uint32(1)
    b = b >> wp.uint32(1)
    v = v ^ (v >> wp.uint32(1))
  x = x ^ wp.uint32(pattern[1])
  y = y ^ wp.uint32(pattern[2])
  return wp.vec2(float(x >> wp.uint32(8)) * wp.static(_TO_UNIT), float(y >> wp.uint32(8)) * wp.static(_TO_UNIT))


@wp.func
def pattern_point(
  # In:
  pattern: wp.vec3i,
  k: int,
) -> wp.vec2:
  """Point k of a shading's shadow pattern (`pattern_of`): sequence point pattern.x + k."""
  return sequence_point(pattern[0] + k, pattern)


@wp.func
def pattern_of(
  # In:
  seed: int,
  stream: int,
  nlight: int,
  li: int,
  count: int,
) -> wp.vec3i:
  """Light `li`'s shadow pattern of `count` points for a shading of (`seed`, `stream`): (first
  sequence index, x shift, y shift) of its points `pattern_point(pattern, k)`, k < count.

  A camera sample's (`seeds.PIXEL_KEY`): points rank x count .. of the sequence under its tile's
  random shift, the rank the pixel's Morton index in its tile (`seeds.shading_seed`)
  Owen-scrambled per tile, light and stream (the tile's quadrants permuted at random, level by
  level and node by node). Every aligned 2^m x 2^m block of a tile holds consecutive ranks: with a
  power-of-two count, its pixels together sample one (0, 2m + log2 count, 2)-net, so neighbouring
  pixels see complementary parts of the light and the error turns into high-frequency noise that
  the eye and a downsample average out (screen-space blue noise by a scrambled hierarchical pixel
  order: Ahmed & Wonka 2020; Heitz & Belcour 2019). Each pixel's own points are a shifted net:
  unbiased. Other shadings: the first `count` points under a counter-based random shift
  (stratified per pixel, white noise across pixels)."""
  if (stream & wp.static(seeds.PIXEL_KEY)) == 0:
    state = wp.rand_init(seed, (stream * nlight + li) * 2)
    return wp.vec3i(0, wp.randi(state), wp.randi(state))
  frame = seeds.stream_frame(stream)
  state = wp.rand_init(seed >> wp.static(seeds.RANK_BITS), (stream & wp.static(seeds.SUB_MASK)) * nlight + li)
  x = wp.randi(state)
  y = wp.randi(state)
  # The rank as the top RANK_BITS of a binary fraction, Owen-scrambled.
  top = wp.uint32(32 - wp.static(seeds.RANK_BITS))
  rank = owen_scramble(wp.uint32(seed & wp.static(seeds.RANK_MASK)) << top, wp.uint32(wp.randi(state))) >> top
  if frame != 0:
    # XORing the tile rank by `frame & RANK_MASK` preserves every aligned 2^m x 2^m spatial block's
    # (0, 2m + log2 count, 2)-net on every frame while sweeping each pixel over an aligned
    # (0, t + log2 count, 2)-net across 2^t consecutive TAA frames. Beyond 64 frames, XOR a
    # per-cycle digital shift so long rollouts keep advancing without repeating.
    rank = rank ^ wp.uint32(frame & wp.static(seeds.RANK_MASK))
    cycle = frame >> wp.static(seeds.RANK_BITS)
    if cycle != 0:
      cstate = wp.rand_init(seed >> wp.static(seeds.RANK_BITS), (cycle * nlight + li) * 2 + 1)
      x = x ^ wp.randi(cstate)
      y = y ^ wp.randi(cstate)
  return wp.vec3i(int(rank) * count, x, y)


@wp.func
def shape_points(
  # Model:
  a: AreaLight,
  # In:
  k: int,
) -> wp.vec3:
  """Point k (0-4) of a light for light-grid visibility: the centre, then four extremes."""
  if k == 0 or a.shape == wp.static(SHAPE_NONE):
    return a.center
  sx = wp.where(k == 1 or k == 4, 1.0, -1.0)
  sy = wp.where(k == 1 or k == 2, 1.0, -1.0)
  if a.shape == wp.static(SHAPE_RECT):
    return a.center + a.axis_x * (sx * a.half[0]) + a.axis_y * (sy * a.half[1])
  if a.shape == wp.static(SHAPE_TUBE):
    return a.center + a.axis_x * (sx * a.half[0])
  # Disk: the four ends of its two axes; sphere: +-x, +-z.
  sign = wp.where(k % 2 == 1, 1.0, -1.0)
  if a.shape == wp.static(SHAPE_DISK):
    return a.center + wp.where(k <= 2, a.axis_x * a.half[0], a.axis_y * a.half[1]) * sign
  return a.center + wp.where(k <= 2, wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0)) * (sign * a.radius)


@wp.func
def horizon_fallback_point(
  # Model:
  a: AreaLight,
  # In:
  normal: wp.vec3,
) -> wp.vec3:
  """Extreme point on `a` maximizing `dot(p, normal)` for grazing-horizon shadow fallback when
  every stochastic shadow sample lands behind the receiver's tangent plane despite LTC > 0."""
  if a.shape == wp.static(SHAPE_RECT):
    sx = wp.where(wp.dot(a.axis_x, normal) >= 0.0, 1.0, -1.0)
    sy = wp.where(wp.dot(a.axis_y, normal) >= 0.0, 1.0, -1.0)
    return a.center + a.axis_x * (sx * a.half[0]) + a.axis_y * (sy * a.half[1])
  if a.shape == wp.static(SHAPE_TUBE):
    ax_dot = wp.dot(a.axis_x, normal)
    sx = wp.where(ax_dot >= 0.0, 1.0, -1.0)
    radial = normal - a.axis_x * ax_dot
    r2 = wp.length_sq(radial)
    r_off = wp.where(r2 > 1.0e-12, radial * (a.radius / wp.sqrt(wp.max(r2, 1.0e-12))), wp.vec3(0.0))
    return a.center + a.axis_x * (sx * a.half[0]) + r_off
  if a.shape == wp.static(SHAPE_DISK):
    # The ellipse's support point: c + (a^2 nx axis_x + b^2 ny axis_y) / sqrt(a^2 nx^2 + b^2 ny^2).
    nx = wp.dot(normal, a.axis_x)
    ny = wp.dot(normal, a.axis_y)
    if nx * nx + ny * ny > 1.0e-12:
      x = a.half[0] * nx
      y = a.half[1] * ny
      return a.center + (a.axis_x * (a.half[0] * x) + a.axis_y * (a.half[1] * y)) / wp.sqrt(x * x + y * y)
    return a.center
  return a.center + normal * wp.max(a.radius, 0.0)
