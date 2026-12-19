"""UsdShade.Material -> core material: the surface shader the render contexts pick (USD's rule,
`Options.material_contexts`), converted by `preview.py` (UsdPreviewSurface) or the context's
`MaterialBaker` (MaterialX and MDL), cached per material in the `ShadeContext` (`context.py`).
A shader's id is UsdShade's: `info:id` only when `info:implementationSource` is "id"
(`GetShaderId`); a "sourceAsset" shader is its asset (Isaac Sim's collected assets author an MDL
asset and a stale `info:id = "UsdPreviewSurface"` on the same shader).
"""

from __future__ import annotations

import dataclasses
from typing import Final

from pxr import UsdShade

from raywarp.formats.usd.materials import mtlx_direct
from raywarp.formats.usd.materials.context import (
  DISPLAY_EMISSION_ATTR,
  FALLBACK,
  MTLX_UNLIT,
  UNLIT_ATTR,
  VERTEX_COLOR_ATTR,
  MeshNeeds,
  ShadeContext,
  with_flags,
)
from raywarp.formats.usd.materials.preview import preview_surface
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import MaterialFlags, MaterialId

# Sentinel name returned by `mdl.baker.ERROR` when MDL/MaterialX compilation fails.
_MDL_ERROR_NAME: Final = "<mdl error>"


def _is_mdl(shader: UsdShade.Shader) -> bool:
  """Whether a shader is an MDL material the MDL baker converts: its implementation is a `.mdl`
  source asset (`info:mdl:sourceAsset`, or a universal `info:sourceAsset`, which USD returns for
  every source type: an OSL or GLSL file there is not MDL)."""
  if shader.GetImplementationSource() != "sourceAsset":
    return False
  asset = shader.GetSourceAsset("mdl")
  return asset is not None and asset.path.lower().endswith(".mdl")


def _materialx_mode(shader: UsdShade.Shader) -> str:
  """MaterialX handling for `shader`: `'direct'` (supported OpenPBR / Standard Surface / Unlit
  graph converted directly by `mtlx_direct`, preserving native OpenPBR 1.1 coat / normal semantics
  without MDL distillation loss), `'sdk'` (custom/procedural MaterialX graph compiled via the
  MaterialX package + MDL SDK), or `'none'`.

  Raises:
    ImportError: when `shader` is a MaterialX (`ND_*`) shader not handled by `mtlx_direct` and the
      `MaterialX` package is not installed.
  """
  node_id = str(shader.GetShaderId() or "")
  if not node_id.startswith("ND_"):
    return "none"
  if mtlx_direct.can_convert(shader):
    return "direct"
  try:
    from raywarp.formats.usd.materials.materialx import is_surface  # noqa: PLC0415  # MaterialX only for MaterialX networks
  except ModuleNotFoundError as exc:
    if exc.name is None or exc.name.split(".")[0] != "MaterialX":
      raise
    raise ImportError(f"MaterialX shader {node_id} requires 'materialx' (install raywarp[usd])") from exc
  return "sdk" if is_surface(shader) else "none"


def is_materialx(shader: UsdShade.Shader) -> bool:
  """Whether `shader` is a MaterialX surface shader (`mtlx_direct.can_convert`, else
  `materialx.is_surface`; `MaterialX` is imported only for `ND_` ids not handled directly)."""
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


def _convert_shader(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds]:
  """Converts a single surface shader."""
  if shader.GetShaderId() == "UsdPreviewSurface":
    return preview_surface(ctx, shader)
  mtlx_mode = _materialx_mode(shader)
  if mtlx_mode == "direct":
    direct = mtlx_direct.convert(ctx, shader)
    if direct is not None:
      return mtlx_direct.extensions(ctx, shader, direct[0]), direct[1]
    ctx.report.drop("mtlx.direct_failed", shader.GetPrim())
    return Material(base_color=(1.0, 0.0, 1.0), name=_MDL_ERROR_NAME), MeshNeeds()
  if mtlx_mode == "sdk":
    mat, needs = ctx.baker.convert(ctx, shader)
    if mat.name != _MDL_ERROR_NAME:
      mat = mtlx_direct.extensions(ctx, shader, mat)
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
  shader (`ShadeContext.baker`). Failed MDL/MaterialX compiles visibly return `baker.ERROR`."""
  name = str(material.GetPath())
  shader = _pick(ctx, material)
  if shader is None:
    ctx.report.drop("material.no_surface", material.GetPrim())
    return dataclasses.replace(FALLBACK, name=name), MeshNeeds()
  mat, needs = _convert_shader(ctx, shader)
  return dataclasses.replace(mat, name=name), needs
