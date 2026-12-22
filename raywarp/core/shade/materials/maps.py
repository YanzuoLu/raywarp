"""Material texture maps at a hit: the texture footprint, the texel fetch and the sampled maps.

  make_footprint    the ray cone's footprint in UV space (`Footprint`)
  make_fetch        a texel averaged over the footprint (isotropic, or anisotropic taps)
  make_sample_maps  base color, ORM / occlusion / roughness / metallic, diffuse roughness, the
                    layered roles, opacity, emissive (each texel through its role's texel map)
(the texture frame: `uv_frame.py`; the normal maps and all maps at a hit's texture frame:
`uv_maps.py`). Texels are read at the mip level of the hit's ray cone (`texture.texture_lod`).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final

import warp as wp

from raywarp._base.types import TexRole, tex_affine
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.tables import texture_id
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials import texture
from raywarp.core.shade.materials.material import MaterialTables, Surface
from raywarp.scene.images.colorspace import REC709_Y

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

_ROLE_RGB: Final = int(TexRole.RGB)
_ROLE_RGBA: Final = int(TexRole.RGBA)
_ROLE_ORM: Final = int(TexRole.ORM)
_ROLE_OCCLUSION: Final = int(TexRole.OCCLUSION)
_ROLE_ROUGHNESS: Final = int(TexRole.ROUGHNESS)
_ROLE_METALLIC: Final = int(TexRole.METALLIC)
_ROLE_EMISSIVE: Final = int(TexRole.EMISSIVE)
_ROLE_OPACITY: Final = int(TexRole.OPACITY)
_ROLE_DIFFUSE_ROUGHNESS: Final = int(TexRole.DIFFUSE_ROUGHNESS)
_ROLE_ANISOTROPY: Final = int(TexRole.ANISOTROPY)
_ROLE_FUZZ: Final = int(TexRole.FUZZ)
_ROLE_SPECULAR_COLOR: Final = int(TexRole.SPECULAR_COLOR)

# The map channels a graph leaf takes from its own optics or bound inputs (`make_sample_maps`'s
# `skip`, `uv_maps.make_uv_maps(leaf=True)`): its color roles (RGB, RGBA) and opacity, the
# roughness and metalness channels (ORM G / B, ROUGHNESS, METALLIC), the base normal map.
SKIP_COLOR: Final = 1
SKIP_OPACITY: Final = 2
SKIP_ROUGHNESS: Final = 4
SKIP_METALNESS: Final = 8
SKIP_NORMAL: Final = 16


@wp.struct
class Footprint:
  """A hit's texture footprint: the ray cone on the surface (an ellipse) in UV space.

  Attributes:
    cone: isotropic width (anisotropy 1: sets the mip level, `texture.texture_lod`).
    major: UV vector of the ellipse's major axis (its full length; anisotropic filtering).
    minor: UV vector of its minor axis (its full length); zero when the frame is degenerate (the
      isotropic tap then).
    taps: the most taps along the major axis (1: the isotropic tap; `make_fetch`).
  """

  cone: float
  major: wp.vec2
  minor: wp.vec2
  taps: int


type FetchTexel = Callable[[MaterialTables, int, wp.vec2, Footprint, float], wp.vec4]


@wp.func
def surface_to_uv(
  # In:
  d: wp.vec3,
  tangent: wp.vec3,
  bitangent: wp.vec3,
) -> wp.vec2:
  """UV offset of the surface step `d`: d = T du + B dv in the least-squares sense (zero for a
  degenerate frame)."""
  tt = wp.dot(tangent, tangent)
  tb = wp.dot(tangent, bitangent)
  bb = wp.dot(bitangent, bitangent)
  det = tt * bb - tb * tb
  if det <= 1.0e-20 or not wp.isfinite(det):
    return wp.vec2(0.0)
  rt = wp.dot(tangent, d)
  rb = wp.dot(bitangent, d)
  return wp.vec2(bb * rt - tb * rb, tt * rb - tb * rt) / det


@specialize
def make_footprint(anisotropy: int):
  """footprint(cone, width, local_dir, local_normal, tangent, bitangent) -> Footprint."""

  @wp.func
  def footprint(
    # In:
    cone: float,
    width: float,
    local_dir: wp.vec3,
    local_normal: wp.vec3,
    tangent: wp.vec3,
    bitangent: wp.vec3,
  ) -> Footprint:
    """The footprint of a ray cone of `width` hitting the surface along `local_dir`.

    Isotropic (anisotropy 1): one tap of `cone`, the geometric mean of the footprint's axes
    (width across the view, width / |n.d| along it). Anisotropic: the ellipse's axes in UV
    space through the dual basis of (tangent, bitangent) = (dp/du, dp/dv); `make_fetch` spreads
    its taps along the axis that is longer in texels.
    """
    fp = Footprint()
    fp.taps = wp.static(anisotropy)
    fp.cone = cone
    fp.major = wp.vec2(0.0)
    fp.minor = wp.vec2(0.0)
    if wp.static(anisotropy > 1):
      nod = wp.max(wp.abs(wp.dot(local_normal, local_dir)), wp.static(texture.MIN_NOD))
      along = local_dir - local_normal * wp.dot(local_dir, local_normal)
      if wp.length_sq(along) <= 1.0e-12:  # seen head-on: a circle, any in-plane axes
        along = tangent - local_normal * wp.dot(tangent, local_normal)
      if wp.length_sq(along) > 1.0e-12:
        a = wp.normalize(along)
        fp.major = surface_to_uv(a * (width / nod), tangent, bitangent)
        fp.minor = surface_to_uv(wp.cross(local_normal, a) * width, tangent, bitangent)
    return fp

  return footprint


@wp.func
def vary_uv(
  # In:
  v: wp.vec4,
  uv: wp.vec2,
  tangent: wp.vec3,
  bitangent: wp.vec3,
) -> tuple[wp.vec2, wp.vec3, wp.vec3]:
  """`uv` and its frame (tangent, bitangent) = (dp/du, dp/dv) through a material's texture
  variation `v` (`material.tex_variation`: offset, then rotation about the texture's centre);
  unchanged without one.

  The varied coordinates are w = R (uv - c) + c, so their frame is dp/dw = (dp/du) R^T: the
  footprint (`surface_to_uv`) and the normal map's tangent frame follow the rotation (a UV
  rotation by +theta shows the texture, and its relief, turned by -theta).
  """
  uv = uv + wp.vec2(v[0], v[1])
  if v[2] != 0.0:
    c = wp.cos(v[2])
    s = wp.sin(v[2])
    uv = _rotate(uv - wp.vec2(0.5), c, s) + wp.vec2(0.5)
    t = tangent * c - bitangent * s
    bitangent = tangent * s + bitangent * c
    tangent = t
  return uv, tangent, bitangent


@wp.func
def _hex_hash(
  # In:
  v: wp.vec2i,
) -> wp.vec2:
  """Deterministic 2D hash in `[0, 1)^2` for a triangular simplex lattice vertex `v`."""
  h1 = wp.uint32(v[0]) * wp.uint32(374761393) + wp.uint32(v[1]) * wp.uint32(668265263)
  h1 = (h1 ^ (h1 >> wp.uint32(13))) * wp.uint32(1274126177)
  h1 = h1 ^ (h1 >> wp.uint32(16))
  h2 = wp.uint32(v[0]) * wp.uint32(1597334677) + wp.uint32(v[1]) * wp.uint32(1836311903)
  h2 = (h2 ^ (h2 >> wp.uint32(13))) * wp.uint32(1274126177)
  h2 = h2 ^ (h2 >> wp.uint32(16))
  return wp.vec2(
    float(h1 & wp.uint32(0xFFFFFF)) * wp.static(1.0 / 16777216.0),
    float(h2 & wp.uint32(0xFFFFFF)) * wp.static(1.0 / 16777216.0),
  )


@wp.func
def hex_tile_sample(
  # Model:
  tex: wp.Texture2D,
  # In:
  layout: int,
  uv: wp.vec2,
  lod: float,
  contrast: float,
) -> wp.vec4:
  """Hex-Tiling anti-tiling texture sample (Heitz & Neyret 2018 / Mikkelsen 2022): partitions
  UV space into a hexagonal dual of an equilateral triangle lattice, fetches three hash-offset
  tiles at the input `lod` (preserving mip continuity), and blends them with contrast-preserving
  barycentric weights `w^p / sum(w^p)` to break repetition without seams."""
  # Skew UV into equilateral triangle lattice (scale = 2 * sqrt(3)).
  s = uv * wp.static(3.4641016151377544)
  skew_x = s[0] - wp.static(0.5773502691896258) * s[1]
  skew_y = wp.static(1.1547005383792517) * s[1]
  ix = int(wp.floor(skew_x))
  iy = int(wp.floor(skew_y))
  fx = skew_x - float(ix)
  fy = skew_y - float(iy)
  # Select upper or lower triangle in the rhombus and compute exact barycentric weights.
  v1 = wp.vec2i(ix, iy)
  v2 = wp.vec2i(ix + 1, iy + 1)
  v3 = wp.vec2i(ix + 1, iy)
  w1 = float(0.0)
  w2 = float(0.0)
  w3 = float(0.0)
  if fx > fy:
    v3 = wp.vec2i(ix + 1, iy)
    w1 = 1.0 - fx
    w2 = fy
    w3 = fx - fy
  else:
    v3 = wp.vec2i(ix, iy + 1)
    w1 = 1.0 - fy
    w2 = fx
    w3 = fy - fx
  # Contrast-preserving blend exponent (p >= 1; higher preserves sharp texel features).
  p = wp.clamp(contrast, 1.0, 8.0)
  pw1 = wp.pow(wp.max(w1, 1.0e-5), p)
  pw2 = wp.pow(wp.max(w2, 1.0e-5), p)
  pw3 = wp.pow(wp.max(w3, 1.0e-5), p)
  inv_w = 1.0 / wp.max(pw1 + pw2 + pw3, 1.0e-8)
  c1 = texture.sample_layout(tex, layout, uv + _hex_hash(v1), lod)
  c2 = texture.sample_layout(tex, layout, uv + _hex_hash(v2), lod)
  c3 = texture.sample_layout(tex, layout, uv + _hex_hash(v3), lod)
  return (c1 * pw1 + c2 * pw2 + c3 * pw3) * inv_w


@wp.func
def _rotate(
  # In:
  p: wp.vec2,
  c: float,
  s: float,
) -> wp.vec2:
  """`p` rotated by the angle of cosine `c` and sine `s`."""
  return wp.vec2(c * p[0] - s * p[1], s * p[0] + c * p[1])


@wp.func
def ellipse_axes(
  # In:
  major: wp.vec2,
  minor: wp.vec2,
  size: wp.vec2,
) -> tuple[wp.vec2, float, float]:
  """Principal UV axis and texel lengths of an ellipse spanned by `major` / `minor`.

  UV transforms and non-square textures need not preserve perpendicular axes. Eigenvectors of
  A A^T, A = [size * major, size * minor], describe the same ellipse in texture space. Computing
  the short length from |det A| / long avoids cancellation for highly elongated footprints.
  """
  a = wp.cw_mul(major, size)
  b = wp.cw_mul(minor, size)
  if wp.dot(a, b) == 0.0:  # Perpendicular axes are already principal: their lengths directly.
    la = wp.length(a)
    lb = wp.length(b)
    return wp.where(la >= lb, major, minor), wp.max(la, lb), wp.min(la, lb)
  # Covariance squares lengths, and its discriminant squares them again. Scale first so
  # finite large footprints do not overflow.
  scale = wp.max(wp.max(wp.abs(a[0]), wp.abs(a[1])), wp.max(wp.abs(b[0]), wp.abs(b[1])))
  a = a / scale
  b = b / scale
  xx = a[0] * a[0] + b[0] * b[0]
  yy = a[1] * a[1] + b[1] * b[1]
  xy = a[0] * a[1] + b[0] * b[1]
  delta = wp.sqrt((xx - yy) * (xx - yy) + 4.0 * xy * xy)
  longest = 0.5 * (xx + yy + delta)
  if longest <= 0.0:
    return wp.vec2(0.0), 0.0, 0.0
  if delta == 0.0:  # A circle has no preferred axis; the one-tap path only needs its size.
    return major, wp.sqrt(longest) * scale, wp.sqrt(longest) * scale
  direction = wp.vec2(longest - yy, xy)
  if yy > xx:
    direction = wp.vec2(xy, longest - xx)
  longer = wp.sqrt(longest)
  axis = wp.cw_div(wp.normalize(direction) * (longer * scale), size)
  shorter = wp.abs(a[0] * b[1] - a[1] * b[0]) / longer
  return axis, longer * scale, shorter * scale


@specialize
def make_fetch(anisotropy: int):
  """fetch(mats, tex_id, uv, fp, uv_per_length) -> texel averaged over the footprint's taps
  (`anisotropy`: the most compiled in, `Footprint.taps` the settings' up to it, 1 the isotropic
  tap)."""

  @wp.func
  @device_generic
  def fetch[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    tex_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
  ) -> wp.vec4:
    """Texel of texture `tex_id` around `uv` over the footprint (`uv` / `fp` already varied:
    `vary_uv`).

    Isotropic: one tap at the mip level of `fp.cone`. Anisotropic (the hardware scheme, in this
    texture's texels): the ellipse's principal axes measured in texels (a non-square texture or
    UV mapping can also shear the spanning axes), up to `anisotropy` taps along the longer one,
    each at the mip level of the longer axis / taps (at least the shorter axis); a footprint
    less than 2:1 in texels takes one tap at the axes' geometric mean.
    """
    size = mats.tex_size[tex_id]
    layout = mats.tex_layout[tex_id]
    taps = fp.taps
    if wp.static(anisotropy > 1):
      if taps > 1:
        axis, longer, shorter = ellipse_axes(fp.major, fp.minor, size)
        if longer > 0.0 and shorter > 0.0:
          if longer <= 2.0 * shorter:
            # Nearly round: one tap at the axes' geometric mean (the isotropic filter's size).
            return texture.sample_layout(mats.textures[tex_id], layout, uv, wp.log2(wp.max(wp.sqrt(longer * shorter), 1.0e-8)))
          # The ratio is capped before the int conversion (a needle footprint's can exceed the int
          # range); the int min keeps the loop's trip count bounded by `taps` for the compiler.
          ntap = wp.min(int(wp.ceil(wp.min(longer / shorter, float(taps)))), taps)
          lod = wp.log2(wp.max(wp.max(longer / float(ntap), shorter), 1.0e-8))
          texel = wp.vec4(0.0)
          step = axis / float(ntap)
          centre = 0.5 * float(ntap - 1)
          for k in range(ntap):
            texel += texture.sample_layout(mats.textures[tex_id], layout, uv + step * (float(k) - centre), lod)
          return texel / float(ntap)
    lod = texture.texture_lod(fp.cone, uv_per_length, size)
    return texture.sample_layout(mats.textures[tex_id], layout, uv, lod)

  return fetch


@wp.func
def texel_map(
  # In:
  affine: tex_affine,
  texel: wp.vec4,
) -> wp.vec4:
  """`texel` through a material's texel map of its role: scale * texel + bias."""
  return wp.cw_mul(affine[0], texel) + affine[1]


@wp.func
def _cbrt_pos(
  # In:
  x: float,
) -> float:
  """Cube root for non-negative x (0 at x <= 0)."""
  if x <= 0.0:
    return 0.0
  return wp.pow(x, wp.static(1.0 / 3.0))


@wp.func
def rotate_hue(
  # In:
  rgb_in: wp.vec3,
  hue: float,
) -> wp.vec3:
  """Luminance-preserving Oklab/OKLCH hue rotation of linear RGB `rgb_in` by `hue` [rad], with
  luminance-preserving gamut mapping."""
  if hue == 0.0:
    return rgb_in
  v = wp.max(rgb_in, wp.vec3(0.0))
  # Linear Rec.709 / sRGB -> LMS -> cube root -> Oklab (Ottosson 2020).
  l_ = _cbrt_pos(0.4122214708 * v[0] + 0.5363325363 * v[1] + 0.0514459929 * v[2])
  m_ = _cbrt_pos(0.2119034982 * v[0] + 0.6806995451 * v[1] + 0.1073969566 * v[2])
  s_ = _cbrt_pos(0.0883024619 * v[0] + 0.2817188376 * v[1] + 0.6299787005 * v[2])
  ok_l = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
  ok_a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
  ok_b = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_
  # Rotate (a, b) in the OKLCH plane at constant perceptual lightness L and chroma C.
  c = wp.cos(hue)
  sn = wp.sin(hue)
  a2 = ok_a * c - ok_b * sn
  b2 = ok_a * sn + ok_b * c
  # Oklab -> LMS' -> cube -> linear Rec.709 / sRGB.
  l2_ = ok_l + 0.3963377774 * a2 + 0.2158037573 * b2
  m2_ = ok_l - 0.1055613458 * a2 - 0.0638541728 * b2
  s2_ = ok_l - 0.0894841775 * a2 - 1.2914855480 * b2
  l2 = l2_ * l2_ * l2_
  m2 = m2_ * m2_ * m2_
  s2 = s2_ * s2_ * s2_
  rgb = wp.vec3(
    4.0767416621 * l2 - 3.3077115913 * m2 + 0.2309699292 * s2,
    -1.2684380046 * l2 + 2.6097574011 * m2 - 0.3413193965 * s2,
    -0.0041960863 * l2 - 0.7034186147 * m2 + 1.7076147010 * s2,
  )
  # Pull out-of-gamut channels toward achromatic grey along constant Rec.709 luminance (no hard
  # channel clipping that boosts brightness or creates albedos > 1).
  y = wp.max(wp.dot(rgb, wp.static(wp.vec3(*REC709_Y))), 0.0)
  min_c = wp.min(rgb[0], wp.min(rgb[1], rgb[2]))
  max_c = wp.max(rgb[0], wp.max(rgb[1], rgb[2]))
  alpha = float(1.0)
  if min_c < 0.0 and y > 0.0:
    alpha = wp.min(alpha, y / (y - min_c))
  in_unit = wp.max(v[0], wp.max(v[1], v[2])) <= 1.0
  if in_unit and max_c > 1.0:
    if y < 1.0:
      alpha = wp.min(alpha, (1.0 - y) / (max_c - y))
    else:
      alpha = 0.0
  r = wp.max(wp.vec3(y) + (rgb - wp.vec3(y)) * alpha, wp.vec3(0.0))
  if in_unit:
    r = wp.min(r, wp.vec3(1.0))
  return r


@wp.func
def color_texel_map(
  # In:
  affine: tex_affine,
  hue: float,
  texel: wp.vec4,
) -> wp.vec4:
  """`texel_map` of a color texel, then its luminance-preserving Oklab/OKLCH hue rotation by
  `hue` [rad] (the material's `tex_variation`), with luminance-preserving gamut mapping."""
  t = texel_map(affine, texel)
  if hue == 0.0:
    return t
  r = rotate_hue(wp.vec3(t[0], t[1], t[2]), hue)
  return wp.vec4(r[0], r[1], r[2], t[3])


@wp.func
def data_texel_map(
  # In:
  affine: tex_affine,
  texel: wp.vec4,
) -> wp.vec4:
  """`texel_map` of a data texel (ORM, normal, opacity), saturated to [0, 1] like its texels."""
  t = texel_map(affine, texel)
  return wp.vec4(wp.clamp(t[0], 0.0, 1.0), wp.clamp(t[1], 0.0, 1.0), wp.clamp(t[2], 0.0, 1.0), wp.clamp(t[3], 0.0, 1.0))


@wp.func
def widen_roughness(
  # In:
  perceptual_roughness: float,
  alpha2_extra: float,
) -> float:
  """Perceptual roughness whose GGX α² is increased by `alpha2_extra` (capped at 1)."""
  pr = wp.clamp(perceptual_roughness, 0.0, 1.0)
  a2 = wp.min(pr * pr * pr * pr + alpha2_extra, 1.0)
  return wp.sqrt(wp.sqrt(a2))


@wp.func
@device_generic
def optional_texture[M: MaterialTables](
  # Model:
  mats: M,
  # In:
  mat_world: int,
  mat_id: int,
  role: int,
) -> int:
  """Texture id of an optional role (-1: unbound, or the prepared table is narrower)."""
  if mats.material_texture.shape[2] <= role:
    return -1
  return texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, role)


@specialize
def make_diffuse_map(fetch: FetchTexel):
  """diffuse_map(mats, mat_world, affine_world, mat_id, uv, fp, uv_per_length, roughness) -> the EON
  roughness times the material's diffuse-roughness map (TexRole.DIFFUSE_ROUGHNESS, an optional role
  of the shared texture and texel-map tables)."""

  @wp.func
  @device_generic
  def diffuse_map[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    mat_world: int,
    affine_world: int,
    mat_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
    roughness: float,
  ) -> float:
    """EON roughness `roughness` times material `mat_id`'s diffuse-roughness map (unchanged for a
    smooth lobe, an unbound role or a prepared table without the role)."""
    if roughness <= 0.0 or mats.material_texture.shape[2] <= wp.static(_ROLE_DIFFUSE_ROUGHNESS):
      return roughness
    tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_DIFFUSE_ROUGHNESS)
    if tex_id < 0:
      return roughness
    affine = tex_affine(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    if mats.material_tex_affine.shape[2] > wp.static(_ROLE_DIFFUSE_ROUGHNESS):
      affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_DIFFUSE_ROUGHNESS]
    return roughness * data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]

  return diffuse_map


@specialize
def make_layer_maps(f: Features, fetch: FetchTexel):
  """layer_maps(...) -> `surface` with the layered roles' maps (Features.layered_maps): the
  anisotropy strength (x) and the fuzz color (rgb, hue-varied) and roughness (a) factors."""
  anisotropy = f.specular_anisotropy
  fuzz = f.fuzz

  @wp.func
  @device_generic
  def layer_maps[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    mat_world: int,
    affine_world: int,
    mat_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
    hue: float,
    surface: Surface,
  ) -> Surface:
    """`surface` with the anisotropy / fuzz maps of material `mat_id` (as `sample_maps`)."""
    if wp.static(anisotropy):
      if surface.anisotropy != 0.0:
        tex_id = optional_texture(mats, mat_world, mat_id, _ROLE_ANISOTROPY)
        if tex_id >= 0:
          affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_ANISOTROPY]
          surface.anisotropy = surface.anisotropy * data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]
    if wp.static(fuzz):
      if surface.fuzz_weight > 0.0:
        tex_id = optional_texture(mats, mat_world, mat_id, _ROLE_FUZZ)
        if tex_id >= 0:
          affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_FUZZ]
          texel = color_texel_map(affine, hue, fetch(mats, tex_id, uv, fp, uv_per_length))
          surface.fuzz_color = wp.cw_mul(surface.fuzz_color, wp.vec3(texel[0], texel[1], texel[2]))
          surface.fuzz_alpha = surface.fuzz_alpha * wp.clamp(texel[3], 0.0, 1.0)
    return surface

  return layer_maps


@specialize
def make_spec_color_map(fetch: FetchTexel):
  """spec_color_map(mats, mat_world, affine_world, mat_id, uv, fp, uv_per_length, hue, surface) ->
  `surface` with the optional `TexRole.SPECULAR_COLOR` map applied."""

  @wp.func
  @device_generic
  def spec_color_map[M: MaterialTables](
    # Model:
    mats: M,
    # In:
    mat_world: int,
    affine_world: int,
    mat_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
    hue: float,
    surface: Surface,
  ) -> Surface:
    """Applies the optional `TexRole.SPECULAR_COLOR` map to `surface`."""
    spec_tex = optional_texture(mats, mat_world, mat_id, wp.static(_ROLE_SPECULAR_COLOR))
    if spec_tex < 0:
      return surface
    affine = tex_affine(1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    if mats.material_tex_affine.shape[2] > wp.static(_ROLE_SPECULAR_COLOR):
      affine = mats.material_tex_affine[affine_world, mat_id, wp.static(_ROLE_SPECULAR_COLOR)]
    texel = color_texel_map(affine, hue, fetch(mats, spec_tex, uv, fp, uv_per_length))
    if not surface.has_specular_color:
      surface.specular_color = wp.vec3(1.0)
      surface.has_specular_color = True
    surface.specular_color = wp.cw_mul(surface.specular_color, wp.vec3(texel[0], texel[1], texel[2]))
    return surface

  return spec_color_map


@specialize
def make_sample_maps(f: Features, fetch: FetchTexel):  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
  """sample_maps(...) -> (surface, emission) with the material's color / ORM / opacity /
  emissive maps applied (each compiled in with its `Features` flag), but the channels in `skip`
  (`SKIP_*`)."""
  base_color_map = f.base_color_map
  orm_map = f.orm_map
  opacity_map = f.opacity_map
  diffuse_map = make_diffuse_map(fetch)
  emissive_map = f.emissive_map
  layer_maps = make_layer_maps(f, fetch)
  spec_color_map = make_spec_color_map(fetch)
  gate = toggles.bound_on(f.bound)  # the base-map, maps and layer-maps class bits
  field = toggles.bound_on(f.bound, high=True)  # each map slot's field bit (`toggles.MAP_*`)

  @wp.func
  @device_generic
  def sample_maps[M: MaterialTables](  # noqa: C901, PLR0915 (one static branch and class gate per lobe / role)
    # Model:
    mats: M,
    # In:
    mat_world: int,
    affine_world: int,
    mat_id: int,
    uv: wp.vec2,
    fp: Footprint,
    uv_per_length: float,
    hue: float,
    skip: int,
    surface: Surface,
    emission: float,
  ) -> tuple[Surface, float]:
    """`surface` (and its emission strength, 0 once an emissive map took it) with the maps.

    `mat_world` / `affine_world`: the rows of the texture and texel-map tables of the hit's world;
    `uv` / `fp`: varied (`vary_uv`); `hue`: the color roles' hue rotation; `skip`: the channels
    left as they are (`SKIP_*`, 0 none).
    """
    color = (skip & wp.static(SKIP_COLOR)) == 0
    rough = (skip & wp.static(SKIP_ROUGHNESS)) == 0
    metal = (skip & wp.static(SKIP_METALNESS)) == 0
    other_maps = False
    if wp.static(orm_map or opacity_map or emissive_map or f.diffuse_roughness_map):
      other_maps = gate(surface.bits, wp.static(toggles.CLASS_MAPS))
    base_sampled = False
    if wp.static(base_color_map):
      if color and gate(surface.bits, wp.static(toggles.CLASS_BASE_MAP)):
        role = _ROLE_RGB
        tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_RGB)
        if tex_id < 0:
          role = _ROLE_RGBA
          tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_RGBA)
        if tex_id >= 0:
          affine = mats.material_tex_affine[affine_world, mat_id, role]
          texel = color_texel_map(affine, hue, fetch(mats, tex_id, uv, fp, uv_per_length))
          surface.base_color = wp.cw_mul(surface.base_color, wp.vec3(texel[0], texel[1], texel[2]))
          surface.alpha = surface.alpha * texel[3]
          base_sampled = True
    if color and not base_sampled and hue != 0.0:
      if mats.material_tex_affine[affine_world, mat_id, _ROLE_RGB][1][3] != 0.0:
        surface.base_color = rotate_hue(surface.base_color, hue)

    if wp.static(orm_map):
      if other_maps and field(surface.bits2, wp.static(toggles.MAP_ORM)):
        tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_ORM)
        if tex_id >= 0:
          affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_ORM]
          texel = data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))
          surface.occlusion = texel[0]
          if rough:
            surface.perceptual_roughness = surface.perceptual_roughness * texel[1]
          if metal:
            surface.metallic = surface.metallic * texel[2]
        else:
          tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_OCCLUSION)
          if tex_id >= 0:
            affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_OCCLUSION]
            surface.occlusion = data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]
          tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_ROUGHNESS)
          if rough and tex_id >= 0:
            affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_ROUGHNESS]
            surface.perceptual_roughness = (
              surface.perceptual_roughness * data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]
            )
          tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_METALLIC)
          if metal and tex_id >= 0:
            affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_METALLIC]
            surface.metallic = surface.metallic * data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]

    if wp.static(f.diffuse_roughness_map):
      if other_maps and field(surface.bits2, wp.static(toggles.MAP_DIFFUSE_ROUGHNESS)):
        surface.diffuse_roughness = diffuse_map(
          mats, mat_world, affine_world, mat_id, uv, fp, uv_per_length, surface.diffuse_roughness
        )

    if wp.static(f.layered_maps):
      if gate(surface.bits, wp.static(toggles.CLASS_LAYER_MAPS)):
        surface = layer_maps(mats, mat_world, affine_world, mat_id, uv, fp, uv_per_length, hue, surface)

    if wp.static(opacity_map):
      if other_maps and field(surface.bits2, wp.static(toggles.MAP_OPACITY)) and (skip & wp.static(SKIP_OPACITY)) == 0:
        tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_OPACITY)
        if tex_id >= 0:
          affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_OPACITY]
          surface.alpha = surface.alpha * data_texel_map(affine, fetch(mats, tex_id, uv, fp, uv_per_length))[0]

    if wp.static(emissive_map):
      if other_maps and field(surface.bits2, wp.static(toggles.MAP_EMISSIVE)):
        tex_id = texture_id(mats.material_texture, mats.textures.shape[0], mat_world, mat_id, _ROLE_EMISSIVE)
        if tex_id >= 0:
          affine = mats.material_tex_affine[affine_world, mat_id, _ROLE_EMISSIVE]
          texel = color_texel_map(affine, hue, fetch(mats, tex_id, uv, fp, uv_per_length))
          surface.emissive = wp.vec3(texel[0], texel[1], texel[2]) * emission
          emission = 0.0

    # Gate `spec_color_map` on register-only table/flag checks so scenes without a specular_color
    # texture skip the per-pixel global `material_texture` load entirely (`FastCoatMaterials`
    # omits `surface_ext`, and `spec_color_map` only reads `material_texture`).
    if (
      mats.material_texture.shape[2] > wp.static(_ROLE_SPECULAR_COLOR)
      and field(surface.bits2, wp.static(toggles.SURF_SPECULAR_COLOR))
    ):
      surface = spec_color_map(mats, mat_world, affine_world, mat_id, uv, fp, uv_per_length, hue, surface)
    return surface, emission

  return sample_maps
