"""UsdShade.Material -> core material: the surface shader the render contexts pick (USD's rule,
`Options.material_contexts`), converted by `preview.py` (UsdPreviewSurface) or the context's
`MaterialBaker` (MaterialX and MDL), cached per material in the `ShadeContext` (`context.py`).
A shader's id is UsdShade's: `info:id` only when `info:implementationSource` is "id"
(`GetShaderId`); a "sourceAsset" shader is its asset (Isaac Sim's collected assets author an MDL
asset and a stale `info:id = "UsdPreviewSurface"` on the same shader).
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Final

from pxr import Sdf, UsdShade

from raywarp.formats.usd import util
from raywarp.formats.usd.materials import mtlx_direct
from raywarp.formats.usd.materials.context import (
  DISPLAY_EMISSION_ATTR,
  FALLBACK,
  MTLX_UNLIT,
  UNLIT_ATTR,
  UV_PRIMVARS,
  VERTEX_COLOR_ATTR,
  MeshNeeds,
  ShadeContext,
  with_flags,
)
from raywarp.formats.usd.materials.preview import preview_surface
from raywarp.scene.model.material import Material, RaywarpExt, TextureRef
from raywarp.scene.model.types import NO_TEXTURE, AlphaMode, MaterialFlags, MaterialId, Slot

# Sentinel name returned by `mdl.baker.ERROR` when MDL/MaterialX compilation fails.
_MDL_ERROR_NAME: Final = "<mdl error>"
# Authored MDL input names checked when falling back from a failed MDL shader without a preview.
_MDL_BASE_COLOR_INPUTS: Final = (
  "diffuse_color_constant",
  "diffuse_reflection_color",
  "base_color",
  "albedo_color",
  "diffuse_tint",
  "base_color_constant",
  "diffuseColor",
  "specular_reflection_color",
  "specular_color",
  "reflection_color",
  "tint_color",
  "color",
  "tint",
)
_MDL_GLASS_COLOR_INPUTS: Final = (
  "glass_color",
  "absorption_color",
  "transmission_color",
  "specular_transmission_color",
)
_MDL_BASE_TEX_INPUTS: Final = (
  "diffuse_texture",
  "diffuse_reflection_color_image",
  "base_color_texture",
  "albedo_texture",
  "diffuse_color_texture",
  "glass_color_texture",
  "transmission_color_texture",
  "color_texture",
  "tint_texture",
)
_MDL_ROUGHNESS_INPUTS: Final = (
  "reflection_roughness_constant",
  "specular_reflection_roughness",
  "frosting_roughness",
  "specular_roughness",
  "roughness_constant",
  "roughness",
  "diffuse_reflection_roughness",
)
_MDL_METALLIC_INPUTS: Final = ("metallic_constant", "metalness", "metallic")
_MDL_OPACITY_INPUTS: Final = ("opacity_constant", "opacity", "geometry_opacity")
_MDL_TRANSMISSION_INPUTS: Final = ("specular_transmission_weight", "transmission_weight", "transmission")
_MDL_IOR_INPUTS: Final = ("glass_ior", "specular_reflection_ior", "ior", "specular_ior")
_MDL_THIN_WALLED_INPUTS: Final = ("thin_walled", "geometry_thin_walled")
_MDL_EMISSIVE_INPUTS: Final = ("emissive_color", "emission_color", "emissiveColor")
_MDL_EMISSIVE_INTENSITY_INPUTS: Final = ("emissive_intensity", "emission_intensity", "emission_luminance", "emission")
_MDL_ENABLE_EMISSION_INPUTS: Final = ("enable_emission",)


def _is_mdl(shader: UsdShade.Shader) -> bool:
  """Whether a shader is an MDL material the MDL baker converts: its implementation is a `.mdl`
  source asset (`info:mdl:sourceAsset`, or a universal `info:sourceAsset`, which USD returns for
  every source type: an OSL or GLSL file there is not MDL)."""
  if shader.GetImplementationSource() != "sourceAsset":
    return False
  asset = shader.GetSourceAsset("mdl")
  return asset is not None and asset.path.lower().endswith(".mdl")


_WARNED_NO_MATERIALX: list[bool] = [False]


def _materialx_mode(shader: UsdShade.Shader) -> str:
  """MaterialX handling for `shader`: `'sdk'` (MaterialX package installed and recognises the
  nodedef), `'direct'` (MaterialX package absent, handled by `mtlx_direct`), or `'none'`."""
  if not str(shader.GetShaderId() or "").startswith("ND_"):
    return "none"
  try:
    from raywarp.formats.usd.materials.materialx import is_surface  # noqa: PLC0415  # MaterialX only for MaterialX networks
  except ModuleNotFoundError as exc:
    if exc.name is None or exc.name.split(".")[0] != "MaterialX":
      raise
    if mtlx_direct.is_direct_surface(shader):
      return "direct"
    if not _WARNED_NO_MATERIALX[0]:
      _WARNED_NO_MATERIALX[0] = True
      warnings.warn(
        "raywarp: MaterialX package not installed; falling back to sibling UsdPreviewSurface/MDL shaders",
        RuntimeWarning,
        stacklevel=2,
      )
    return "none"
  return "sdk" if is_surface(shader) else "none"


def is_materialx(shader: UsdShade.Shader) -> bool:
  """Whether `shader` is a MaterialX surface shader (`materialx.is_surface` when `MaterialX` is
  installed, else `mtlx_direct.is_direct_surface`; `MaterialX` is imported only for `ND_` ids)."""
  return _materialx_mode(shader) != "none"


def _maps(shader: UsdShade.Shader, context: str, contexts: tuple[str, ...]) -> bool:
  """Whether the converters map `shader`, connected to the surface output of render context
  `context` ("": universal): "mtlx" a MaterialX surface shader, "mdl" an MDL material; universal
  a UsdPreviewSurface, a MaterialX surface shader, or an MDL material when `contexts` names
  "mdl"."""
  if context == "mtlx":
    return is_materialx(shader)
  if context == "mdl":
    return _is_mdl(shader)
  preview = shader.GetShaderId() == "UsdPreviewSurface"
  return preview or is_materialx(shader) or ("mdl" in contexts and _is_mdl(shader))


def material(ctx: ShadeContext, material: UsdShade.Material) -> tuple[MaterialId, MeshNeeds]:
  """(material id, mesh attributes it reads) of a bound UsdShade.Material, cached by path."""
  key = str(material.GetPath())
  if key not in ctx.materials:
    ctx.report.count("formats.usd.materials.select")
    mat, needs = _convert(ctx, material)
    if mat.displacement is not None:
      terminal = material.GetDisplacementOutput()
      if not terminal or not terminal.HasConnectedSource():
        ctx.report.approx("UsdPreviewSurface.displacement.no_terminal", material.GetPrim())
    attr = material.GetPrim().GetAttribute(VERTEX_COLOR_ATTR)
    primvar = attr.Get() if attr and attr.HasAuthoredValue() else None
    if primvar:
      mat = with_flags(mat, MaterialFlags.VERTEX_COLOR)
      needs = dataclasses.replace(needs, color=str(primvar))
    for name, flag in ((UNLIT_ATTR, MaterialFlags.UNLIT), (DISPLAY_EMISSION_ATTR, MaterialFlags.DISPLAY_EMISSION)):
      attr = material.GetPrim().GetAttribute(name)
      if attr and attr.HasAuthoredValue() and bool(attr.Get()):
        mat = with_flags(mat, flag)
    ctx.materials[key] = (ctx.builder.add_material(mat), needs)
  return ctx.materials[key]


def _surface(material: UsdShade.Material, context: str) -> UsdShade.Shader | None:
  """The shader whose output feeds the material's surface output of render context `context`,
  through any NodeGraph outputs between them (USD's value-producing attribute)."""
  output = material.GetSurfaceOutput(context)
  if not (output and output.HasConnectedSource()):
    return None
  producers = UsdShade.Utils.GetValueProducingAttributes(output)
  prim = producers[0].GetPrim() if producers else None
  return UsdShade.Shader(prim) if prim is not None and prim.IsA(UsdShade.Shader) else None


def _candidates(ctx: ShadeContext, material: UsdShade.Material) -> list[UsdShade.Shader]:
  """Mapped surface shaders of `material` in USD render-context priority order (deduplicated by
  prim path): connected outputs of `(*ctx.contexts, "")`, then mapped shader children."""
  out: list[UsdShade.Shader] = []
  seen: set[Sdf.Path] = set()
  for context in (*ctx.contexts, ""):
    shader = _surface(material, context)
    if shader is not None and _maps(shader, context, ctx.contexts):
      path = shader.GetPrim().GetPath()
      if path not in seen:
        seen.add(path)
        out.append(shader)
  for child in material.GetPrim().GetChildren():
    if child.IsA(UsdShade.Shader):
      shader = UsdShade.Shader(child)
      path = child.GetPath()
      if path not in seen and _maps(shader, "", ctx.contexts):
        seen.add(path)
        out.append(shader)
  return out


def _pick(ctx: ShadeContext, material: UsdShade.Material) -> UsdShade.Shader | None:
  """The surface shader converted, by USD's render-context rule: the first of `contexts`
  whose surface output connects a shader it maps (`_maps`), else the universal output's.
  Without one: the first connected surface shader (converted as unknown: reported), else the
  first shader child that is a surface the universal context maps (never a texture or
  primvar reader), else None."""
  connected = [(c, _surface(material, c)) for c in (*ctx.contexts, "")]
  for context, shader in connected:
    if shader is not None and _maps(shader, context, ctx.contexts):
      return shader
  unknown = next((shader for _, shader in connected if shader is not None), None)
  if unknown is not None:
    return unknown
  children = (UsdShade.Shader(c) for c in material.GetPrim().GetChildren() if c.IsA(UsdShade.Shader))
  return next((c for c in children if _maps(c, "", ctx.contexts)), None)


def _first_rgb(
  shader: UsdShade.Shader, names: tuple[str, ...], *, clamp_hi: float | None = 1.0
) -> tuple[float, float, float] | None:
  """First authored 3-float color input among `names` on `shader`."""
  for name in names:
    inp = shader.GetInput(name)
    if not inp:
      continue
    val, _ = util.producing(inp)
    if val is None:
      continue
    try:
      rgb = util.floats(val)
    except (TypeError, ValueError):
      continue
    if len(rgb) >= 3:
      hi = clamp_hi
      return (
        max(0.0, min(hi, rgb[0]) if hi is not None else rgb[0]),
        max(0.0, min(hi, rgb[1]) if hi is not None else rgb[1]),
        max(0.0, min(hi, rgb[2]) if hi is not None else rgb[2]),
      )
  return None


def _first_float(shader: UsdShade.Shader, names: tuple[str, ...], lo: float, hi: float) -> float | None:
  """First authored scalar input among `names` on `shader` clamped to `[lo, hi]`, or None."""
  for name in names:
    inp = shader.GetInput(name)
    if not inp:
      continue
    val, _ = util.producing(inp)
    if val is None:
      continue
    try:
      return max(lo, min(hi, util.floats(val)[0]))
    except (TypeError, ValueError, IndexError):
      continue
  return None


def _first_bool(shader: UsdShade.Shader, names: tuple[str, ...]) -> bool | None:
  """First authored boolean input among `names` on `shader`, or None."""
  for name in names:
    inp = shader.GetInput(name)
    if not inp:
      continue
    val, _ = util.producing(inp)
    if isinstance(val, (bool, int)):
      return bool(val)
  return None


def _mdl_fallback_inputs(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds] | None:
  """Best-effort OpenPBR material extracted from a failed MDL shader's authored surface inputs
  (diffuse/glass/tint color or texture, roughness, metallic, opacity, transmission, IOR, emissive);
  None when no recognized surface input is authored (preserving `baker.ERROR` for empty/unauthored
  broken shaders)."""
  base_color = _first_rgb(shader, _MDL_BASE_COLOR_INPUTS, clamp_hi=1.0)
  glass_color = _first_rgb(shader, _MDL_GLASS_COLOR_INPUTS, clamp_hi=1.0)
  base_tex = NO_TEXTURE
  for name in _MDL_BASE_TEX_INPUTS:
    inp = shader.GetInput(name)
    if inp:
      val, attr = util.producing(inp)
      if isinstance(val, Sdf.AssetPath) and val.resolvedPath:
        space = util.colorspace_of(attr, report=ctx.report, where=shader.GetPrim()) if attr is not None else None
        base_tex = ctx.texture(val.resolvedPath, Slot.BASE_COLOR, space)
        if base_tex != NO_TEXTURE:
          break
  roughness = _first_float(shader, _MDL_ROUGHNESS_INPUTS, 0.0, 1.0)
  metallic = _first_float(shader, _MDL_METALLIC_INPUTS, 0.0, 1.0)
  opacity = _first_float(shader, _MDL_OPACITY_INPUTS, 0.0, 1.0)
  transmission = _first_float(shader, _MDL_TRANSMISSION_INPUTS, 0.0, 1.0)
  ior = _first_float(shader, _MDL_IOR_INPUTS, 1.0, 4.0)
  thin_walled = _first_bool(shader, _MDL_THIN_WALLED_INPUTS)
  emissive = _first_rgb(shader, _MDL_EMISSIVE_INPUTS, clamp_hi=None)
  enable_emission = _first_bool(shader, _MDL_ENABLE_EMISSION_INPUTS)
  emissive_intensity = _first_float(shader, _MDL_EMISSIVE_INTENSITY_INPUTS, 0.0, 1.0e9)
  if enable_emission is False or (emissive_intensity is not None and emissive_intensity <= 0.0):
    emissive = None
  if emissive is not None and max(emissive) <= 0.0:
    emissive = None
  emit_color = (0.0, 0.0, 0.0)
  emit_lum = 0.0
  if emissive is not None:
    peak = max(emissive)
    scale = emissive_intensity if emissive_intensity is not None else 1.0
    emit_color = (emissive[0] / peak, emissive[1] / peak, emissive[2] / peak)
    emit_lum = peak * scale
  if (
    base_color is None
    and glass_color is None
    and base_tex == NO_TEXTURE
    and roughness is None
    and metallic is None
    and opacity is None
    and transmission is None
    and ior is None
    and emissive is None
  ):
    return None
  is_glass = (
    glass_color is not None
    or (transmission is not None and transmission > 0.0)
    or (ior is not None and base_color is None and metallic is None)
  )
  textures = ((Slot.BASE_COLOR, TextureRef(texture=base_tex)),) if base_tex != NO_TEXTURE else ()
  needs = MeshNeeds(uv=(UV_PRIMVARS[0],)) if base_tex != NO_TEXTURE else MeshNeeds()
  op = opacity if opacity is not None else 1.0
  ext = RaywarpExt(alpha_mode=AlphaMode.BLEND) if op < 1.0 else RaywarpExt()
  if is_glass:
    trans_color = glass_color if glass_color is not None else (base_color if base_color is not None else (0.95, 0.98, 1.0))
    mat = Material(
      base_color=base_color if base_color is not None else trans_color,
      base_metalness=metallic if metallic is not None else 0.0,
      specular_roughness=roughness if roughness is not None else 0.05,
      specular_ior=ior if ior is not None else 1.5,
      transmission_weight=transmission if transmission is not None else 1.0,
      transmission_color=trans_color,
      geometry_opacity=op,
      geometry_thin_walled=thin_walled if thin_walled is not None else False,
      emission_color=emit_color,
      emission_luminance=emit_lum,
      textures=textures,
      ext=ext,
    )
    return mat, needs
  color = base_color if base_color is not None else ((1.0, 1.0, 1.0) if base_tex != NO_TEXTURE else (0.8, 0.8, 0.8))
  mat = Material(
    base_color=color,
    base_metalness=metallic if metallic is not None else 0.0,
    specular_roughness=roughness if roughness is not None else 0.5,
    specular_ior=ior if ior is not None else 1.5,
    geometry_opacity=op,
    emission_color=emit_color,
    emission_luminance=emit_lum,
    textures=textures,
    ext=ext,
  )
  return mat, needs


def _convert_shader(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds]:
  """Converts a single surface shader."""
  if shader.GetShaderId() == "UsdPreviewSurface":
    return preview_surface(ctx, shader)
  mtlx_mode = _materialx_mode(shader)
  if mtlx_mode == "direct":
    direct = mtlx_direct.convert(ctx, shader)
    if direct is not None:
      return direct
    return dataclasses.replace(FALLBACK, name=_MDL_ERROR_NAME), MeshNeeds()
  if mtlx_mode == "sdk":
    from raywarp.formats.usd.materials.materialx import extensions  # noqa: PLC0415  # MaterialX only for MaterialX networks

    mat, needs = ctx.baker.convert(ctx, shader)
    if mat.name != _MDL_ERROR_NAME:
      mat = extensions(ctx, shader, mat)
      if str(shader.GetShaderId() or "").startswith(MTLX_UNLIT):
        # Unlit: the distilled emission is its color, nothing else shows (no base to light).
        mat = with_flags(dataclasses.replace(mat, base_color=(0.0, 0.0, 0.0)), MaterialFlags.UNLIT)
    return mat, needs
  if "mdl" in ctx.contexts and _is_mdl(shader):
    return ctx.baker.convert(ctx, shader)
  kind = shader.GetShaderId() or "/".join(shader.GetSourceTypes()) or "?"
  ctx.report.drop(f"material.unknown_shader:{kind}", shader.GetPrim())
  return FALLBACK, MeshNeeds()


def baked_surface(ctx: ShadeContext, material: UsdShade.Material) -> UsdShade.Shader | None:
  """The shader `_convert` hands the MDL baker for `material`: a MaterialX surface shader (when
  compiled through the MaterialX/MDL pipeline) or an MDL shader (None: another surface wins)."""
  shader = _pick(ctx, material)
  if shader is None or shader.GetShaderId() == "UsdPreviewSurface":
    return None
  return shader if _materialx_mode(shader) == "sdk" or ("mdl" in ctx.contexts and _is_mdl(shader)) else None


def _convert(ctx: ShadeContext, material: UsdShade.Material) -> tuple[Material, MeshNeeds]:
  """Material of a UsdShade.Material: UsdPreviewSurface, else a MaterialX surface or an MDL
  shader (`ShadeContext.baker`), falling back to direct MaterialX reading, another mapped surface
  (e.g. UsdPreviewSurface) or authored MDL surface inputs when MDL/MaterialX compilation fails."""
  name = str(material.GetPath())
  shader = _pick(ctx, material)
  if shader is None:
    ctx.report.drop("material.no_surface", material.GetPrim())
    return dataclasses.replace(FALLBACK, name=name), MeshNeeds()
  mat, needs = _convert_shader(ctx, shader)
  if mat.name == _MDL_ERROR_NAME:
    if _materialx_mode(shader) == "sdk" and mtlx_direct.is_direct_surface(shader):
      direct = mtlx_direct.convert(ctx, shader)
      if direct is not None:
        from raywarp.formats.usd.materials.materialx import extensions  # noqa: PLC0415

        ctx.report.approx("material.mtlx_direct_fallback", material.GetPrim())
        return dataclasses.replace(extensions(ctx, shader, direct[0]), name=name), direct[1]
    primary_path = shader.GetPrim().GetPath()
    for alt in _candidates(ctx, material):
      if alt.GetPrim().GetPath() == primary_path:
        continue
      alt_mat, alt_needs = _convert_shader(ctx, alt)
      if alt_mat.name != _MDL_ERROR_NAME:
        ctx.report.approx("material.mdl_fallback_surface", material.GetPrim())
        return dataclasses.replace(alt_mat, name=name), alt_needs
    if _is_mdl(shader):
      approx_inputs = _mdl_fallback_inputs(ctx, shader)
      if approx_inputs is not None:
        ctx.report.approx("material.mdl_fallback_inputs", shader.GetPrim())
        return dataclasses.replace(approx_inputs[0], name=name), approx_inputs[1]
  return dataclasses.replace(mat, name=name), needs
