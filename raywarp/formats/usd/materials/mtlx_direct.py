"""Direct pxr-only reader for MaterialX `open_pbr_surface`, `standard_surface`, and `surface_unlit`.

Converts supported MaterialX USD shader networks (constants, image / tiledimage textures, UDIMs,
normal maps, UV primvar / texcoord / place2d transforms, channel splits, and affine scale/bias)
directly to canonical OpenPBR `Material` without requiring the `MaterialX` Python package or the
MDL SDK. Soundness invariant: `can_convert(shader)` returns `True` only when every authored input
and upstream node is handled without silent drops; otherwise it returns `False` so the full
`materialx.py` + MDL SDK pipeline handles or validates the shader.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Final, final

import numpy as np
from pxr import Sdf, Usd, UsdShade

from raywarp.formats.usd import util
from raywarp.formats.usd.materials import udim
from raywarp.formats.usd.materials.context import (
  MTLX_UNLIT,
  MeshNeeds,
  ShadeContext,
  UvMatrix,
  compose_uv,
  set_ext,
  uv_matrix,
  uv_primvar_set,
  uv_rows,
  with_flags,
)
from raywarp.scene.images import colorspace
from raywarp.scene.images import decode as imaging
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.images.decode import UdimSet
from raywarp.scene.model import normal_map, openpbr
from raywarp.scene.model.material import Material, OpenPbrExtras
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import (
  CHANNEL_RGB,
  NO_TEXTURE,
  AlphaMode,
  MaterialFlags,
  Slot,
  TextureRef,
  Wrap,
)

# raywarp's extension inputs on a MaterialX surface shader prim (applied after conversion).
EXT_INPUTS: Final = ("ext:wrap", "ext:anisotropy_rotation")
DETAIL_NORMAL: Final = "geometry_detail_normal"
# Marker UdimSet used during read-only `can_convert` probing without touching disk.
_PROBE_UDIM: Final = UdimSet(template="<probe>", tiles=(((0, 0), "<probe>"),), fill=(0.0, 0.0, 0.0, 1.0))

# MaterialX surface shader prefixes handled directly by this reader.
_OPEN_PBR_PREFIX: Final = "ND_open_pbr_surface_surfaceshader"
_STANDARD_SURFACE_PREFIX: Final = "ND_standard_surface_surfaceshader"
_SURFACE_PREFIXES: Final = (_OPEN_PBR_PREFIX, _STANDARD_SURFACE_PREFIX, MTLX_UNLIT)

# MaterialX address mode tokens -> core Wrap.
_WRAPS: Final = {
  "periodic": Wrap.REPEAT,
  "clamp": Wrap.CLAMP,
  "mirror": Wrap.MIRROR,
  "constant": Wrap.BLACK,
}
_IDENTITY_UV: Final = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_MAX_DEPTH: Final = 16
# Channel suffixes on `separate3`/`separate4`/`swizzle` outputs.
_OUT_CHANNELS: Final = {
  "outr": 0,
  "outg": 1,
  "outb": 2,
  "outa": 3,
  "outx": 0,
  "outy": 1,
  "outz": 2,
  "outw": 3,
  "r": 0,
  "g": 1,
  "b": 2,
  "a": 3,
  "x": 0,
  "y": 1,
  "z": 2,
  "w": 3,
}

# MaterialX Standard Surface defaults that differ from OpenPBR Material defaults.
_STANDARD_SURFACE_DEFAULT: Final = Material(
  base_weight=1.0,
  base_color=(0.8, 0.8, 0.8),
  base_metalness=0.0,
  specular_weight=1.0,
  specular_color=(1.0, 1.0, 1.0),
  specular_roughness=0.2,
  specular_ior=1.5,
  coat_weight=0.0,
  coat_roughness=0.1,
  coat_ior=1.5,
  emission_color=(1.0, 1.0, 1.0),
  emission_luminance=0.0,
  extras=OpenPbrExtras(
    subsurface_color=(1.0, 1.0, 1.0),
    subsurface_radius=1.0,
    subsurface_radius_scale=(1.0, 1.0, 1.0),
    fuzz_roughness=0.3**0.4,
    coat_darkening=0.0,
  ),
)

type Vec4 = tuple[float, float, float, float]


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _MtlxTex:
  """One sampled MaterialX image/tiledimage texture with channel, affine scale/bias and UV."""

  path: str
  channel: int
  scale: Vec4
  bias: Vec4
  wrap: tuple[int, int]
  colorspace: ColorSpace | None
  uv: UvMatrix
  uv_set: int
  uv_name: str | None
  tiles: UdimSet | None = None


@final
@dataclasses.dataclass(frozen=True, slots=True)
class _Eval:
  """Evaluated MaterialX input: either a constant tuple, a texture, or unsupported (`ok=False`)."""

  ok: bool = True
  const: tuple[float, ...] | None = None
  tex: _MtlxTex | None = None


def is_direct_surface(shader: UsdShade.Shader) -> bool:
  """Whether `shader` is a MaterialX surface shader supported by the direct pxr reader."""
  node_id = str(shader.GetShaderId() or "")
  return node_id.startswith(_SURFACE_PREFIXES)


def _pad4(vals: tuple[float, ...], fill: float = 1.0) -> Vec4:
  """Pads or slices `vals` to 4 floats (repeating a 1-tuple across RGB/all channels)."""
  if not vals:
    return (fill, fill, fill, fill)
  if len(vals) == 1:
    v = vals[0]
    return (v, v, v, v)
  a = vals[0]
  b = vals[1] if len(vals) > 1 else a
  c = vals[2] if len(vals) > 2 else b
  d = vals[3] if len(vals) > 3 else fill
  return (a, b, c, d)


def _to_linear_color(
  vals: tuple[float, ...], attr: Usd.Attribute | None, ctx: ShadeContext | None, where: Usd.Prim
) -> tuple[float, ...]:
  """Converts a color constant from its authored USD colorSpace to linear Rec.709."""
  space_name = util.colorspace_name(attr)
  if not space_name or space_name in ("lin_rec709", "linear") or len(vals) < 3:
    return vals
  report = ctx.report if ctx is not None else LoadReport()
  space = util.colorspace_named(space_name, report=report, where=where)
  if space is None:
    return vals
  r, g, b = colorspace.to_lin_rec709((vals[0], vals[1], vals[2]), space)
  return (r, g, b, *vals[3:])


def _has_connected_input(ins: dict[str, UsdShade.Input], *names: str) -> bool:
  """Whether any input in `names` is connected to a shader output."""
  return any(k in ins and util.connected_output(ins[k]) is not None for k in names)


def _read_uv(prim: Usd.Prim, depth: int) -> tuple[UvMatrix, int, str | None] | None:
  """Walks `texcoord` / `place2d` / `geompropvalue` upstream of an image node.
  Returns `None` on exceeded depth, unrecognized UV nodes, `texcoord` index >= 2, unrecognized
  `geompropvalue`, dynamic `place2d` parameters, or `place2d` `operationorder != 0`, deferring
  to full MaterialX."""
  if depth > _MAX_DEPTH:
    return None
  node_id = str(UsdShade.Shader(prim).GetShaderId() or "")
  ins = util.shader_inputs(prim)
  if node_id.startswith("ND_geompropvalue"):
    if _has_connected_input(ins, "geomprop"):
      return None
    prop = util.input_value(ins, "geomprop")
    name = str(prop) if prop is not None else ""
    idx = uv_primvar_set(name)
    if idx is None:
      return None
    return _IDENTITY_UV, idx, name
  if node_id.startswith("ND_texcoord"):
    if _has_connected_input(ins, "index"):
      return None
    raw_idx = util.input_value(ins, "index")
    idx = int(util.as_float(raw_idx)) if raw_idx is not None else 0
    if idx not in (0, 1):
      return None
    return _IDENTITY_UV, idx, None
  if node_id.startswith("ND_place2d"):
    if _has_connected_input(ins, "operationorder", "scale", "rotate", "offset", "pivot"):
      return None
    op_order = util.input_value(ins, "operationorder")
    if op_order is not None and int(util.as_float(op_order)) != 0:
      return None
    uv, uv_set, uv_name = _IDENTITY_UV, 0, None
    if "texcoord" in ins:
      src = util.connected_output(ins["texcoord"])
      if src is not None:
        upstream = _read_uv(src.GetPrim(), depth + 1)
        if upstream is None:
          return None
        uv, uv_set, uv_name = upstream
    scale = util.input_floats(ins, "scale", (1.0, 1.0))
    sx = 1.0 / scale[0] if len(scale) >= 1 and abs(scale[0]) > 1e-12 else 1.0
    sy = 1.0 / scale[1] if len(scale) >= 2 and abs(scale[1]) > 1e-12 else sx
    rot = -util.input_floats(ins, "rotate", (0.0,))[0]
    offset = util.input_floats(ins, "offset", (0.0, 0.0))
    ox, oy = (-offset[0], -offset[1]) if len(offset) >= 2 else (0.0, 0.0)
    pivot = util.input_floats(ins, "pivot", (0.0, 0.0))
    px, py = (pivot[0], pivot[1]) if len(pivot) >= 2 else (0.0, 0.0)
    xf = uv_matrix((sx, sy), rot, (ox, oy))
    if px != 0.0 or py != 0.0:
      xf = compose_uv(uv_matrix((1.0, 1.0), 0.0, (px, py)), compose_uv(xf, uv_matrix((1.0, 1.0), 0.0, (-px, -py))))
    return compose_uv(xf, uv), uv_set, uv_name
  return None


def _resolve_udim(ctx: ShadeContext, prim: Usd.Prim, template: str, attr: Usd.Attribute) -> UdimSet | None:
  """Resolves a UDIM template once per stage read through `udim.py`."""
  layer = udim.template_layer(attr)
  if layer is None:
    ctx.report.drop("mtlx.image.udim.no_tile", prim)
    return None
  key = (layer.identifier, template)
  if key not in ctx.udims:
    ctx.udims[key] = udim.tile_set(template, layer, (0.0, 0.0, 0.0, 1.0))
  tiles = ctx.udims[key]
  if tiles is None:
    ctx.report.drop("mtlx.image.udim.no_tile", prim)
    return None
  ctx.udim_sets[tiles.template] = tiles
  ctx.report.count("mtlx.image.udim")
  return tiles


def _image_wrap(ins: dict[str, UsdShade.Input]) -> tuple[int, int] | None:
  """Reads `uaddressmode`/`vaddressmode`; returns `None` for any unrecognized or dynamic mode."""
  if _has_connected_input(ins, "uaddressmode", "vaddressmode"):
    return None
  u_raw = util.input_value(ins, "uaddressmode")
  v_raw = util.input_value(ins, "vaddressmode")
  u_mode = str(u_raw) if u_raw is not None else ""
  v_mode = str(v_raw) if v_raw is not None else ""
  if (u_mode and u_mode not in _WRAPS) or (v_mode and v_mode not in _WRAPS):
    return None
  return (_WRAPS[u_mode] if u_mode else Wrap.REPEAT, _WRAPS[v_mode] if v_mode else Wrap.REPEAT)


def _tiledimage_uv(ins: dict[str, UsdShade.Input], uv: UvMatrix) -> UvMatrix | None:
  """Applies `ND_tiledimage_*` `uvtiling` / `uvoffset` to `uv`; returns `None` on dynamic inputs
  or non-default `realworldimagesize` / `realworldtilesize`."""
  if _has_connected_input(ins, "uvtiling", "uvoffset", "realworldimagesize", "realworldtilesize"):
    return None
  for rw_key in ("realworldimagesize", "realworldtilesize"):
    rw_val = util.input_value(ins, rw_key)
    if rw_val is not None and util.floats(rw_val) != (1.0, 1.0):
      return None
  tile = util.input_floats(ins, "uvtiling", (1.0, 1.0))
  offset = util.input_floats(ins, "uvoffset", (0.0, 0.0))
  tx, ty = (tile[0], tile[1]) if len(tile) >= 2 else (tile[0], tile[0])
  ox, oy = (-offset[0], -offset[1]) if len(offset) >= 2 else (0.0, 0.0)
  return compose_uv(uv_matrix((tx, ty), 0.0, (ox, oy)), uv)


def _eval_image(ctx: ShadeContext | None, prim: Usd.Prim, node_id: str, *, color: bool) -> _Eval:
  """Reads an `ND_image_*` or `ND_tiledimage_*` node into a `_MtlxTex`."""
  ins = util.shader_inputs(prim)
  if _has_connected_input(ins, "layer") or str(util.input_value(ins, "layer") or ""):
    return _Eval(ok=False)
  path, tiles, file_attr = "", None, None
  if "file" in ins:
    v, file_attr = util.producing(ins["file"])
    path = util.asset_path(v)
    if isinstance(v, Sdf.AssetPath) and file_attr is not None and udim.is_template(v.path):
      if ctx is None:
        tiles = _PROBE_UDIM
        path = v.path
      else:
        tiles = _resolve_udim(ctx, prim, v.path, file_attr)
        path = tiles.template if tiles is not None else ""
    elif isinstance(v, Sdf.AssetPath) and v.path and not path:
      if ctx is not None:
        ctx.report.drop("mtlx.image.missing", prim)
  if not path:
    default = util.input_floats(ins, "default", (0.0,))
    return _Eval(const=default)
  uv, uv_set, uv_name = _IDENTITY_UV, 0, None
  if "texcoord" in ins:
    src = util.connected_output(ins["texcoord"])
    if src is not None:
      uv_res = _read_uv(src.GetPrim(), 1)
      if uv_res is None:
        return _Eval(ok=False)
      uv, uv_set, uv_name = uv_res
  if node_id.startswith("ND_tiledimage"):
    tiled_uv = _tiledimage_uv(ins, uv)
    if tiled_uv is None:
      return _Eval(ok=False)
    uv = tiled_uv
  if tiles is not None:
    cols, rows = tiles.grid
    uv = compose_uv(uv_matrix((1.0 / cols, 1.0 / rows)), uv)
  wrap = _image_wrap(ins)
  if wrap is None:
    return _Eval(ok=False)
  is_color_node = color and ("color3" in node_id or "color4" in node_id)
  report = ctx.report if ctx is not None else LoadReport()
  space = util.colorspace_of(file_attr, report=report, where=prim) if is_color_node else ColorSpace.LIN_REC709
  channel = 0 if node_id.endswith("_float") else CHANNEL_RGB
  return _Eval(
    tex=_MtlxTex(
      path=path,
      channel=channel,
      scale=(1.0, 1.0, 1.0, 1.0),
      bias=(0.0, 0.0, 0.0, 0.0),
      wrap=wrap,
      colorspace=space,
      uv=uv,
      uv_set=uv_set,
      uv_name=uv_name,
      tiles=tiles,
    )
  )


def _scale_tex(tex: _MtlxTex, factor: tuple[float, ...]) -> _MtlxTex:
  """Multiplies `_MtlxTex` scale and bias by constant `factor`."""
  f = _pad4(factor, 1.0)
  return dataclasses.replace(
    tex,
    scale=(tex.scale[0] * f[0], tex.scale[1] * f[1], tex.scale[2] * f[2], tex.scale[3] * f[3]),
    bias=(tex.bias[0] * f[0], tex.bias[1] * f[1], tex.bias[2] * f[2], tex.bias[3] * f[3]),
  )


def _bias_tex(tex: _MtlxTex, offset: tuple[float, ...]) -> _MtlxTex:
  """Adds constant `offset` to `_MtlxTex` bias."""
  o = _pad4(offset, 0.0)
  return dataclasses.replace(
    tex,
    bias=(tex.bias[0] + o[0], tex.bias[1] + o[1], tex.bias[2] + o[2], tex.bias[3] + o[3]),
  )


def _eval_binary(ctx: ShadeContext | None, ins: dict[str, UsdShade.Input], *, op: str, color: bool, depth: int) -> _Eval:
  """Evaluates `multiply` or `add` when at least one side is constant."""
  a = _eval_input(ctx, ins.get("in1"), color=color, depth=depth + 1)
  b = _eval_input(ctx, ins.get("in2"), color=color, depth=depth + 1)
  if not (a.ok and b.ok):
    return _Eval(ok=False)
  if a.const is not None and b.const is not None:
    n = max(len(a.const), len(b.const))
    av, bv = _pad4(a.const, 1.0 if op == "mul" else 0.0), _pad4(b.const, 1.0 if op == "mul" else 0.0)
    out = tuple(av[i] * bv[i] if op == "mul" else av[i] + bv[i] for i in range(n))
    return _Eval(const=out)
  if a.tex is not None and b.const is not None:
    return _Eval(tex=_scale_tex(a.tex, b.const) if op == "mul" else _bias_tex(a.tex, b.const))
  if b.tex is not None and a.const is not None:
    return _Eval(tex=_scale_tex(b.tex, a.const) if op == "mul" else _bias_tex(b.tex, a.const))
  return _Eval(ok=False)


def _eval_channel(ctx: ShadeContext | None, ins: dict[str, UsdShade.Input], ch: int, depth: int) -> _Eval:
  """Extracts channel `ch` from a constant or `_MtlxTex` input."""
  inner = _eval_input(ctx, ins.get("in"), color=False, depth=depth + 1)
  if not inner.ok:
    return _Eval(ok=False)
  if inner.const is not None:
    return _Eval(const=(inner.const[ch] if 0 <= ch < len(inner.const) else 0.0,))
  if inner.tex is not None and 0 <= ch <= 3:
    s, b = inner.tex.scale[ch], inner.tex.bias[ch]
    return _Eval(tex=dataclasses.replace(inner.tex, channel=ch, scale=(s, s, s, s), bias=(b, b, b, b)))
  return _Eval(ok=False)


def _eval_atan2(ctx: ShadeContext | None, ins: dict[str, UsdShade.Input], depth: int) -> _Eval:
  """Evaluates `ND_atan2_*`, supporting both MaterialX 1.39 (`iny`/`inx`) and 1.38 (`in1`/`in2`)."""
  y_inp = ins.get("iny") if "iny" in ins else ins.get("in1")
  x_inp = ins.get("inx") if "inx" in ins else ins.get("in2")
  y = _eval_input(ctx, y_inp, color=False, depth=depth + 1)
  x = _eval_input(ctx, x_inp, color=False, depth=depth + 1)
  if not (y.ok and x.ok) or y.tex is not None or x.tex is not None:
    return _Eval(ok=False)
  yc = y.const if y.const is not None else (0.0,)
  xc = x.const if x.const is not None else (1.0,)
  n = max(len(yc), len(xc))
  yv, xv = _pad4(yc, 0.0), _pad4(xc, 1.0)
  return _Eval(const=tuple(math.atan2(yv[i], xv[i]) for i in range(n)))


def _eval_swizzle(ctx: ShadeContext | None, ins: dict[str, UsdShade.Input], *, color: bool, depth: int) -> _Eval:
  """Evaluates MaterialX 1.38 `ND_swizzle_*` on constants or single-channel / identity textures."""
  raw_ch = util.input_value(ins, "channels")
  ch_str = str(raw_ch).strip().lower() if raw_ch is not None else ""
  if not ch_str or any(c not in "rgba01xyzw" for c in ch_str):
    return _Eval(ok=False)
  inner = _eval_input(ctx, ins.get("in"), color=color, depth=depth + 1)
  if not inner.ok:
    return _Eval(ok=False)
  if inner.const is not None:
    out: list[float] = []
    for c in ch_str:
      if c == "0":
        out.append(0.0)
      elif c == "1":
        out.append(1.0)
      else:
        idx = _OUT_CHANNELS[c]
        out.append(inner.const[idx] if idx < len(inner.const) else (1.0 if idx == 3 else 0.0))
    return _Eval(const=tuple(out))
  if inner.tex is not None:
    if all(c in ("0", "1") for c in ch_str):
      return _Eval(const=tuple(0.0 if c == "0" else 1.0 for c in ch_str))
    if len(ch_str) == 1:
      idx = _OUT_CHANNELS[ch_str]
      s, b = inner.tex.scale[idx], inner.tex.bias[idx]
      return _Eval(tex=dataclasses.replace(inner.tex, channel=idx, scale=(s, s, s, s), bias=(b, b, b, b)))
    non_const = {c for c in ch_str if c not in ("0", "1")}
    if len(non_const) == 1:
      only = next(iter(non_const))
      if len(ch_str) in (2, 3) and all(c == only for c in ch_str):
        idx = _OUT_CHANNELS[only]
        s, b = inner.tex.scale[idx], inner.tex.bias[idx]
        return _Eval(tex=dataclasses.replace(inner.tex, channel=idx, scale=(s, s, s, s), bias=(b, b, b, b)))
      if len(ch_str) == 4 and all(c == only for c in ch_str[:3]) and ch_str[3] in (only, "0", "1"):
        idx = _OUT_CHANNELS[only]
        s, b = inner.tex.scale[idx], inner.tex.bias[idx]
        s3 = s if ch_str[3] == only else 0.0
        b3 = b if ch_str[3] == only else (1.0 if ch_str[3] == "1" else 0.0)
        return _Eval(tex=dataclasses.replace(inner.tex, channel=idx, scale=(s, s, s, s3), bias=(b, b, b, b3)))
    if ch_str in ("rgb", "xyz", "rgba", "xyzw"):
      return _Eval(tex=dataclasses.replace(inner.tex, channel=CHANNEL_RGB))
    if ch_str in ("rgb1", "xyz1", "rgb0", "xyz0"):
      b3 = 1.0 if ch_str[3] == "1" else 0.0
      s, b = inner.tex.scale, inner.tex.bias
      return _Eval(
        tex=dataclasses.replace(inner.tex, channel=CHANNEL_RGB, scale=(s[0], s[1], s[2], 0.0), bias=(b[0], b[1], b[2], b3))
      )
  return _Eval(ok=False)


def _eval_normalmap(ctx: ShadeContext | None, ins: dict[str, UsdShade.Input], depth: int) -> _Eval:
  """Evaluates a tangent-space `ND_normalmap*` node, composing with any upstream texture affine."""
  if _has_connected_input(ins, "space", "scale", "normal", "tangent"):
    return _Eval(ok=False)
  if str(util.input_value(ins, "space") or "tangent") != "tangent":
    return _Eval(ok=False)
  inner = _eval_input(ctx, ins.get("in"), color=False, depth=depth + 1)
  if not inner.ok or inner.tex is None or inner.tex.channel != CHANNEL_RGB:
    return _Eval(ok=False)
  scale = util.input_floats(ins, "scale", (1.0,))
  sx, sy = (scale[0], scale[0]) if len(scale) == 1 else (scale[0], scale[1])
  s4, b4 = normal_map.unpack((sx, sy))
  in_s, in_b = inner.tex.scale, inner.tex.bias
  comp_s = (s4[0] * in_s[0], s4[1] * in_s[1], s4[2] * in_s[2], s4[3] * in_s[3])
  comp_b = (
    s4[0] * in_b[0] + b4[0],
    s4[1] * in_b[1] + b4[1],
    s4[2] * in_b[2] + b4[2],
    s4[3] * in_b[3] + b4[3],
  )
  return _Eval(tex=dataclasses.replace(inner.tex, channel=CHANNEL_RGB, scale=comp_s, bias=comp_b))


def _eval_abs(ctx: ShadeContext | None, ins: dict[str, UsdShade.Input], *, color: bool, depth: int) -> _Eval:
  """Evaluates `ND_absval_*` (1.38) or `ND_abs_*` (1.39) on constants."""
  inner = _eval_input(ctx, ins.get("in"), color=color, depth=depth + 1)
  if not inner.ok or inner.const is None:
    return _Eval(ok=False)
  return _Eval(const=tuple(abs(v) for v in inner.const))


def _eval_node(ctx: ShadeContext | None, attr: Usd.Attribute, *, color: bool, depth: int) -> _Eval:
  """Evaluates a MaterialX shader output attribute."""
  if depth > _MAX_DEPTH:
    return _Eval(ok=False)
  prim = attr.GetPrim()
  node_id = str(UsdShade.Shader(prim).GetShaderId() or "")
  ins = util.shader_inputs(prim)
  if node_id.startswith(("ND_image_", "ND_tiledimage_")):
    return _eval_image(ctx, prim, node_id, color=color)
  if node_id.startswith("ND_normalmap"):
    return _eval_normalmap(ctx, ins, depth)
  if node_id.startswith(("ND_separate3_", "ND_separate4_")):
    ch = _OUT_CHANNELS.get(attr.GetBaseName())
    if ch is None:
      return _Eval(ok=False)
    return _eval_channel(ctx, ins, ch, depth)
  if node_id.startswith("ND_extract_"):
    idx_val = util.input_value(ins, "index")
    ch = int(util.as_float(idx_val)) if idx_val is not None else 0
    return _eval_channel(ctx, ins, ch, depth)
  if node_id.startswith("ND_swizzle_"):
    return _eval_swizzle(ctx, ins, color=color, depth=depth)
  if node_id.startswith(("ND_convert_", "ND_dot_")):
    return _eval_input(ctx, ins.get("in"), color=color, depth=depth + 1)
  if node_id.startswith("ND_constant_"):
    return _eval_input(ctx, ins.get("value"), color=color, depth=depth + 1)
  if node_id.startswith(("ND_absval_", "ND_abs_")):
    return _eval_abs(ctx, ins, color=color, depth=depth)
  if node_id.startswith("ND_atan2_"):
    return _eval_atan2(ctx, ins, depth)
  if node_id.startswith("ND_multiply_"):
    return _eval_binary(ctx, ins, op="mul", color=color, depth=depth)
  if node_id.startswith("ND_add_"):
    return _eval_binary(ctx, ins, op="add", color=color, depth=depth)
  return _Eval(ok=False)


def _eval_input(ctx: ShadeContext | None, inp: UsdShade.Input | None, *, color: bool, depth: int = 0) -> _Eval:
  """Evaluates a UsdShade.Input (constant or connected MaterialX graph)."""
  if inp is None:
    return _Eval()
  val, attr = util.producing(inp)
  if attr is not None and attr.GetName().startswith("outputs:"):
    return _eval_node(ctx, attr, color=color, depth=depth)
  if val is None:
    return _Eval()
  if isinstance(val, bool):
    return _Eval(const=(1.0 if val else 0.0,))
  nums = util.floats(val)
  if color:
    nums = _to_linear_color(nums, attr, ctx, inp.GetPrim())
  return _Eval(const=nums)


@final
class _Builder:
  """Accumulates an OpenPBR `Material` from a direct MaterialX surface shader."""

  def __init__(self, ctx: ShadeContext | None, shader: UsdShade.Shader, base: Material) -> None:
    """Starts from `base` defaults."""
    self.ctx = ctx
    self.shader = shader
    self.prim = shader.GetPrim()
    self.inputs = util.shader_inputs(self.prim)
    self.mat = base
    self.uv0: str | None = None
    self.uv1: str | None = None
    self.used_uv1 = False
    self.ok = True
    # Defer `ctx.texture(...)` / derived-image registration until `self.ok` is confirmed so failed
    # direct conversions leave zero orphan images/textures in `ctx.builder`.
    self._pending_tex: list[tuple[Slot, _MtlxTex, str | None, float | None]] = []

  def _record_uv(self, tex: _MtlxTex) -> None:
    """Records mesh UV primvar requirements from `tex`."""
    if tex.uv_set == 1:
      self.used_uv1 = True
      if tex.uv_name and self.uv1 is None:
        self.uv1 = tex.uv_name
    elif tex.uv_name and self.uv0 is None:
      self.uv0 = tex.uv_name

  def has_texture(self, slot: Slot, *, extra: str | None = None) -> bool:
    """Whether `slot` (or extra input `extra`) has a bound or pending texture."""
    if any(s == slot and ex == extra for s, _t, ex, _p in self._pending_tex):
      return True
    if extra is None:
      return self.mat.texture(slot) is not None
    return self.mat.extras is not None and any(k == extra for k, _ in self.mat.extras.textures)

  def _bind(self, slot: Slot, tex: _MtlxTex, *, extra: str | None = None, power: float | None = None) -> bool:
    """Queues `tex` for registration on `slot` (or `OpenPbrExtras.textures[extra]`) upon commit."""
    if not tex.path:
      return False
    self._pending_tex.append((slot, tex, extra, power))
    return True

  def commit_textures(self) -> None:
    """Materializes queued texture bindings into `ctx.builder` and attaches them to `self.mat`."""
    ctx = self.ctx
    assert ctx is not None
    for slot, tex, extra, power in self._pending_tex:
      if power is not None:
        if tex.tiles is not None:
          self.ok = False
          return
        ch = tex.channel if tex.channel >= 0 else 0
        sc = tex.scale[ch] if ch < len(tex.scale) else 1.0
        bi = tex.bias[ch] if ch < len(tex.bias) else 0.0
        src = imaging.ImageSource(path=tex.path, max_size=ctx.max_texture_size, transfer="linear")

        def _pow_fn(
          inputs: list[np.ndarray], *, _ch: int = ch, _sc: float = sc, _bi: float = bi, _p: float = power
        ) -> np.ndarray:
          arr = inputs[0]
          c = min(_ch, arr.shape[2] - 1) if arr.ndim == 3 else 0
          plane = arr[..., c] if arr.ndim == 3 else arr
          return np.power(np.clip(plane.astype(np.float32) * _sc + _bi, 0.0, 1.0), _p).astype(np.float32)[..., None]

        img_id = ctx.builder.add_derived_image(
          imaging.Derived(
            sources=(src,),
            fn=_pow_fn,
            channels=1,
            encoding="linear",
            key=("mtlx_pow", tex.path, ch, sc, bi, power, ctx.max_texture_size),
          )
        )
        if img_id < 0:
          continue
        tex_id = ctx.builder.add_texture(img_id, colorspace=ColorSpace.LIN_REC709, wrap=tex.wrap)
        self._record_uv(tex)
        ref = TextureRef(
          tex_id,
          channel=0,
          scale=(1.0, 1.0, 1.0, 1.0),
          bias=(0.0, 0.0, 0.0, 0.0),
          uv_xform=uv_rows(tex.uv),
          uv_set=tex.uv_set,
        )
      else:
        tex_id = ctx.texture(tex.path, slot, tex.colorspace, tex.wrap, image=tex.tiles)
        if tex_id == NO_TEXTURE:
          continue
        self._record_uv(tex)
        ref = TextureRef(
          tex_id, channel=tex.channel, scale=tex.scale, bias=tex.bias, uv_xform=uv_rows(tex.uv), uv_set=tex.uv_set
        )
      if extra is None:
        self.mat = self.mat.with_texture(slot, ref)
      else:
        extras = self.mat.extras or OpenPbrExtras()
        items = (*(t for t in extras.textures if t[0] != extra), (extra, ref))
        self.mat = dataclasses.replace(self.mat, extras=dataclasses.replace(extras, textures=tuple(sorted(items))))
    self._pending_tex.clear()

  def _set(self, **fields: float | bool | tuple[float, float, float]) -> None:
    """Updates fields on `self.mat`."""
    self.mat = dataclasses.replace(self.mat, **fields)  # pyrefly: ignore[bad-argument-type]

  def _set_extra(self, **fields: float | tuple[float, float, float]) -> None:
    """Updates fields on `self.mat.extras`."""
    extras = dataclasses.replace(self.mat.extras or OpenPbrExtras(), **fields)  # pyrefly: ignore[bad-argument-type]
    self.mat = dataclasses.replace(self.mat, extras=extras)

  def color(
    self, name: str, field: str, slot: Slot | None = None, *, extra_field: bool = False, extra_tex: str | None = None
  ) -> None:
    """Reads a color3 input into `field` (or `extras.<field>`) and optional texture slot."""
    ev = _eval_input(self.ctx, self.inputs.get(name), color=True)
    if not ev.ok:
      self.ok = False
      return
    if ev.tex is not None and slot is not None:
      if self._bind(slot, ev.tex, extra=extra_tex):
        rgb = (1.0, 1.0, 1.0)
        if extra_field:
          self._set_extra(**{field: rgb})
        else:
          self._set(**{field: rgb})
      return
    if ev.tex is not None:
      self.ok = False
      return
    if ev.const is not None:
      c = _pad4(ev.const, 1.0)[:3]
      if extra_field:
        self._set_extra(**{field: c})
      else:
        self._set(**{field: c})

  def scalar(
    self,
    name: str,
    field: str,
    slot: Slot | None = None,
    *,
    extra_field: bool = False,
    extra_tex: str | None = None,
    scale: float = 1.0,
  ) -> None:
    """Reads a float input into `field` (or `extras.<field>`) and optional texture slot."""
    ev = _eval_input(self.ctx, self.inputs.get(name), color=False)
    if not ev.ok:
      self.ok = False
      return
    if ev.tex is not None and slot is not None:
      if self._bind(slot, ev.tex, extra=extra_tex):
        if extra_field:
          self._set_extra(**{field: scale})
        else:
          self._set(**{field: scale})
      return
    if ev.tex is not None:
      self.ok = False
      return
    if ev.const is not None:
      v = ev.const[0] * scale
      if extra_field:
        self._set_extra(**{field: v})
      else:
        self._set(**{field: v})

  def normal(self, name: str, *, extra: str | None = None) -> None:
    """Reads a tangent-space normal map input."""
    ev = _eval_input(self.ctx, self.inputs.get(name), color=False)
    if not ev.ok:
      self.ok = False
      return
    if ev.tex is not None:
      if normal_map.outward(ev.tex.scale, ev.tex.bias):
        self._bind(Slot.GEOMETRY_NORMAL, ev.tex, extra=extra)
      else:
        self.ok = False
    elif ev.const is not None:
      self.ok = False

  def opacity(self, name: str) -> None:
    """Reads scalar or color3 opacity and sets `AlphaMode.BLEND` when `< 1` or textured."""
    ev = _eval_input(self.ctx, self.inputs.get(name), color=False)
    if not ev.ok:
      self.ok = False
      return
    if ev.tex is not None:
      if self._bind(Slot.GEOMETRY_OPACITY, ev.tex):
        self._set(geometry_opacity=1.0)
        self.mat = set_ext(self.mat, alpha_mode=AlphaMode.BLEND)
      return
    if ev.const is not None:
      op = float(sum(ev.const[:3]) / len(ev.const[:3])) if len(ev.const) >= 3 else float(ev.const[0])
      self._set(geometry_opacity=op)
      if op < 1.0:
        self.mat = set_ext(self.mat, alpha_mode=AlphaMode.BLEND)

  def flag_bool(self, name: str, field: str) -> None:
    """Reads a boolean input."""
    ev = _eval_input(self.ctx, self.inputs.get(name), color=False)
    if not ev.ok:
      self.ok = False
      return
    if ev.const is not None:
      self._set(**{field: bool(ev.const[0])})

  def needs(self) -> MeshNeeds:
    """UV primvars read by bound textures."""
    uv0 = self.uv0 or "st"
    if self.used_uv1:
      return MeshNeeds((uv0, self.uv1 or "st1"))
    return MeshNeeds((uv0,))


def _read_open_pbr(b: _Builder) -> None:
  """Populates `_Builder` from `ND_open_pbr_surface_surfaceshader` inputs."""
  b.scalar("base_weight", "base_weight")
  b.color("base_color", "base_color", Slot.BASE_COLOR)
  b.scalar(
    "base_diffuse_roughness",
    "base_diffuse_roughness",
    Slot.SPECULAR_ROUGHNESS,
    extra_field=True,
    extra_tex="base_diffuse_roughness",
  )
  b.scalar("base_metalness", "base_metalness", Slot.BASE_METALNESS)
  b.scalar("specular_weight", "specular_weight", Slot.SPECULAR_WEIGHT)
  b.color("specular_color", "specular_color", Slot.BASE_COLOR, extra_tex="specular_color")
  b.scalar("specular_roughness", "specular_roughness", Slot.SPECULAR_ROUGHNESS)
  b.scalar("specular_ior", "specular_ior")
  b.scalar(
    "specular_roughness_anisotropy",
    "specular_roughness_anisotropy",
    Slot.SPECULAR_ROUGHNESS,
    extra_field=True,
    extra_tex="specular_roughness_anisotropy",
  )
  b.scalar("transmission_weight", "transmission_weight", Slot.TRANSMISSION_WEIGHT)
  b.color("transmission_color", "transmission_color")
  b.scalar("transmission_depth", "transmission_depth", extra_field=True)
  b.color("transmission_scatter", "transmission_scatter", extra_field=True)
  b.scalar("transmission_scatter_anisotropy", "transmission_scatter_anisotropy", extra_field=True)
  b.scalar("transmission_dispersion_scale", "transmission_dispersion_scale", extra_field=True)
  b.scalar("transmission_dispersion_abbe_number", "transmission_dispersion_abbe_number", extra_field=True)
  b.scalar("subsurface_weight", "subsurface_weight", extra_field=True)
  b.color("subsurface_color", "subsurface_color", extra_field=True)
  b.scalar("subsurface_radius", "subsurface_radius", extra_field=True)
  b.color("subsurface_radius_scale", "subsurface_radius_scale", extra_field=True)
  b.scalar("subsurface_scatter_anisotropy", "subsurface_scatter_anisotropy", extra_field=True)
  b.scalar("coat_weight", "coat_weight")
  b.color("coat_color", "coat_color", extra_field=True)
  b.scalar("coat_roughness", "coat_roughness")
  b.scalar("coat_ior", "coat_ior")
  b.scalar("coat_darkening", "coat_darkening", extra_field=True)
  b.scalar("thin_film_weight", "thin_film_weight", extra_field=True)
  b.scalar("thin_film_thickness", "thin_film_thickness", extra_field=True)
  b.scalar("thin_film_ior", "thin_film_ior", extra_field=True)
  b.scalar("fuzz_weight", "fuzz_weight", extra_field=True)
  b.color("fuzz_color", "fuzz_color", Slot.BASE_COLOR, extra_field=True, extra_tex="fuzz_color")
  b.scalar("fuzz_roughness", "fuzz_roughness", Slot.SPECULAR_ROUGHNESS, extra_field=True, extra_tex="fuzz_roughness")
  b.color("emission_color", "emission_color", Slot.EMISSION_COLOR)
  b.scalar("emission_luminance", "emission_luminance")
  b.opacity("geometry_opacity")
  b.flag_bool("geometry_thin_walled", "geometry_thin_walled")
  b.normal("geometry_normal")
  b.normal("geometry_coat_normal", extra="geometry_coat_normal")


def _read_standard_surface_layers(b: _Builder) -> None:
  """Reads Standard Surface coat, metallic coat-tint folding, thin-film, and sheen/fuzz inputs."""
  b.scalar("coat", "coat_weight")
  b.color("coat_color", "coat_color", extra_field=True)
  b.scalar("coat_roughness", "coat_roughness")
  b.scalar("coat_IOR", "coat_ior")
  b.scalar("coat_affect_color", "coat_darkening", extra_field=True)
  # Preserve `coat_weight` and `coat_color` on coated metals: OpenPBR's physical coat layer renders
  # both the dielectric clearcoat specular lobe and Beer-Lambert `coat_color` absorption over metal.
  # ASWF MaterialX 1.39.4 thin-film conversion: `thin_film_thickness` nm -> um (`* 0.001`),
  # `thin_film_weight = 1.0` when thickness > 0 else `0.0`, and `thin_film_IOR` (default 1.5).
  tf_t = _eval_input(b.ctx, b.inputs.get("thin_film_thickness"), color=False)
  if not tf_t.ok or tf_t.tex is not None:
    b.ok = False
  elif tf_t.const is not None:
    t_um = max(tf_t.const[0], 0.0) * 0.001
    b._set_extra(thin_film_weight=1.0 if t_um > 0.0 else 0.0, thin_film_thickness=t_um)  # noqa: SLF001
  tf_ior = _eval_input(b.ctx, b.inputs.get("thin_film_IOR"), color=False)
  if not tf_ior.ok or tf_ior.tex is not None:
    b.ok = False
  elif tf_ior.const is not None:
    b._set_extra(thin_film_ior=tf_ior.const[0])  # noqa: SLF001
  elif tf_t.const is not None and tf_t.const[0] > 0.0:
    b._set_extra(thin_film_ior=1.5)  # noqa: SLF001
  b.scalar("sheen", "fuzz_weight", extra_field=True)
  b.color("sheen_color", "fuzz_color", Slot.BASE_COLOR, extra_field=True, extra_tex="fuzz_color")
  # ASWF MaterialX 1.39.4 sheen -> fuzz roughness: `pow(sheen_roughness, 0.4)`.
  sr = _eval_input(b.ctx, b.inputs.get("sheen_roughness"), color=False)
  if not sr.ok:
    b.ok = False
  elif sr.tex is not None:
    if sr.tex.tiles is not None:
      b.ok = False
    elif b._bind(Slot.SPECULAR_ROUGHNESS, sr.tex, extra="fuzz_roughness", power=0.4):  # noqa: SLF001
      b._set_extra(fuzz_roughness=1.0)  # noqa: SLF001
  elif sr.const is not None:
    b._set_extra(fuzz_roughness=max(sr.const[0], 0.0) ** 0.4)  # noqa: SLF001


def _read_standard_surface(b: _Builder) -> None:
  """Populates `_Builder` from `ND_standard_surface_surfaceshader` inputs."""
  b.scalar("base", "base_weight")
  b.color("base_color", "base_color", Slot.BASE_COLOR)
  b.scalar(
    "diffuse_roughness",
    "base_diffuse_roughness",
    Slot.SPECULAR_ROUGHNESS,
    extra_field=True,
    extra_tex="base_diffuse_roughness",
  )
  b.scalar("metalness", "base_metalness", Slot.BASE_METALNESS)
  # In Standard Surface `specular` does not scale pure metals; only force `specular_weight=1.0`
  # when untextured `base_metalness >= 0.999` so dielectric mask pixels keep `specular`.
  if b.mat.base_metalness >= 0.999 and not b.has_texture(Slot.BASE_METALNESS):
    b._set(specular_weight=1.0)  # noqa: SLF001
  else:
    b.scalar("specular", "specular_weight", Slot.SPECULAR_WEIGHT)
  b.color("specular_color", "specular_color", Slot.BASE_COLOR, extra_tex="specular_color")
  b.scalar("specular_roughness", "specular_roughness", Slot.SPECULAR_ROUGHNESS)
  b.scalar("specular_IOR", "specular_ior")
  b.scalar(
    "specular_anisotropy",
    "specular_roughness_anisotropy",
    Slot.SPECULAR_ROUGHNESS,
    extra_field=True,
    extra_tex="specular_roughness_anisotropy",
  )
  rot = _eval_input(b.ctx, b.inputs.get("specular_rotation"), color=False)
  if not rot.ok or rot.tex is not None:
    b.ok = False
  elif rot.const is not None and rot.const[0] != 0.0:
    b.mat = set_ext(b.mat, anisotropy_rotation=rot.const[0] * 2.0 * math.pi)
  b.scalar("transmission", "transmission_weight", Slot.TRANSMISSION_WEIGHT)
  b.color("transmission_color", "transmission_color")
  b.scalar("transmission_depth", "transmission_depth", extra_field=True)
  b.color("transmission_scatter", "transmission_scatter", extra_field=True)
  b.scalar("transmission_scatter_anisotropy", "transmission_scatter_anisotropy", extra_field=True)
  disp = _eval_input(b.ctx, b.inputs.get("transmission_dispersion"), color=False)
  if not disp.ok or disp.tex is not None:
    b.ok = False
  elif disp.const is not None and disp.const[0] > 0.0:
    b._set_extra(transmission_dispersion_scale=1.0, transmission_dispersion_abbe_number=disp.const[0])  # noqa: SLF001
  b.scalar("subsurface", "subsurface_weight", extra_field=True)
  b.color("subsurface_color", "subsurface_color", extra_field=True)
  b.scalar("subsurface_scale", "subsurface_radius", extra_field=True)
  b.color("subsurface_radius", "subsurface_radius_scale", extra_field=True)
  b.scalar("subsurface_anisotropy", "subsurface_scatter_anisotropy", extra_field=True)
  _read_standard_surface_layers(b)
  b.color("emission_color", "emission_color", Slot.EMISSION_COLOR)
  b.scalar("emission", "emission_luminance")
  b.opacity("opacity")
  b.flag_bool("thin_walled", "geometry_thin_walled")
  b.normal("normal")
  b.normal("coat_normal", extra="geometry_coat_normal")


def _read_unlit(b: _Builder) -> None:
  """Populates `_Builder` from `ND_surface_unlit` inputs."""
  b._set(base_color=(0.0, 0.0, 0.0), emission_luminance=1.0)  # noqa: SLF001
  b.color("emission_color", "emission_color", Slot.EMISSION_COLOR)
  b.scalar("emission", "emission_luminance")
  b.opacity("opacity")
  b.mat = with_flags(b.mat, MaterialFlags.UNLIT)


# Exact MaterialX inputs handled by each direct surface reader (any other authored/connected
# non-`ext:` / non-`DETAIL_NORMAL` input causes `can_convert` to return `False` so `materialx.py`
# handles or validates & reports it with zero silent ignores).
_OPEN_PBR_HANDLED: Final = frozenset({
  "base_weight",
  "base_color",
  "base_diffuse_roughness",
  "base_metalness",
  "specular_weight",
  "specular_color",
  "specular_roughness",
  "specular_ior",
  "specular_roughness_anisotropy",
  "transmission_weight",
  "transmission_color",
  "transmission_depth",
  "transmission_scatter",
  "transmission_scatter_anisotropy",
  "transmission_dispersion_scale",
  "transmission_dispersion_abbe_number",
  "subsurface_weight",
  "subsurface_color",
  "subsurface_radius",
  "subsurface_radius_scale",
  "subsurface_scatter_anisotropy",
  "coat_weight",
  "coat_color",
  "coat_roughness",
  "coat_ior",
  "coat_darkening",
  "thin_film_weight",
  "thin_film_thickness",
  "thin_film_ior",
  "fuzz_weight",
  "fuzz_color",
  "fuzz_roughness",
  "emission_color",
  "emission_luminance",
  "geometry_opacity",
  "geometry_thin_walled",
  "geometry_normal",
  "geometry_coat_normal",
})

_STANDARD_SURFACE_HANDLED: Final = frozenset({
  "base",
  "base_color",
  "diffuse_roughness",
  "metalness",
  "specular",
  "specular_color",
  "specular_roughness",
  "specular_IOR",
  "specular_anisotropy",
  "specular_rotation",
  "transmission",
  "transmission_color",
  "transmission_depth",
  "transmission_scatter",
  "transmission_scatter_anisotropy",
  "transmission_dispersion",
  "subsurface",
  "subsurface_color",
  "subsurface_scale",
  "subsurface_radius",
  "subsurface_anisotropy",
  "coat",
  "coat_color",
  "coat_roughness",
  "coat_IOR",
  "coat_affect_color",
  "thin_film_thickness",
  "thin_film_IOR",
  "sheen",
  "sheen_color",
  "sheen_roughness",
  "emission_color",
  "emission",
  "opacity",
  "thin_walled",
  "normal",
  "coat_normal",
})

_UNLIT_HANDLED: Final = frozenset({
  "emission_color",
  "emission",
  "opacity",
})


def _has_unhandled_inputs(inputs: dict[str, UsdShade.Input], handled: frozenset[str]) -> bool:
  """Whether `inputs` contains any authored/connected MaterialX input outside `handled` and
  raywarp's `ext:*` / `DETAIL_NORMAL` extension inputs."""
  for name, inp in inputs.items():
    if name in handled or name == DETAIL_NORMAL or name.startswith("ext:"):
      continue
    if inp.GetAttr().HasAuthoredValue() or inp.HasConnectedSource():
      return True
  return False


def _populate(ctx: ShadeContext | None, shader: UsdShade.Shader) -> _Builder | None:
  """Builds an uncommitted `_Builder` for `shader`, or `None` when not directly convertible."""
  node_id = str(shader.GetShaderId() or "")
  if node_id.startswith(_OPEN_PBR_PREFIX):
    b = _Builder(ctx, shader, Material())
    if _has_unhandled_inputs(b.inputs, _OPEN_PBR_HANDLED):
      return None
    _read_open_pbr(b)
  elif node_id.startswith(_STANDARD_SURFACE_PREFIX):
    b = _Builder(ctx, shader, _STANDARD_SURFACE_DEFAULT)
    if _has_unhandled_inputs(b.inputs, _STANDARD_SURFACE_HANDLED):
      return None
    _read_standard_surface(b)
  elif node_id.startswith(MTLX_UNLIT):
    b = _Builder(ctx, shader, Material())
    if _has_unhandled_inputs(b.inputs, _UNLIT_HANDLED):
      return None
    _read_unlit(b)
  else:
    return None
  return b if b.ok else None


def can_convert(shader: UsdShade.Shader) -> bool:
  """Whether `shader` and its upstream MaterialX graph can be converted directly without MDL
  compilation (pure read-only probe, zero mutations or disk I/O)."""
  return is_direct_surface(shader) and _populate(None, shader) is not None


def convert(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds] | None:
  """Directly converts a supported MaterialX surface shader to `(Material, MeshNeeds)`, or `None`
  if the shader or an upstream node requires the full MaterialX/MDL compiler."""
  b = _populate(ctx, shader)
  if b is None:
    return None
  b.commit_textures()
  if not b.ok:
    return None
  ctx.report.count("mtlx.direct")
  mat = openpbr.clamp_material(b.mat, report=ctx.report, where=b.prim)
  return mat, b.needs()


# raywarp's extension inputs (pxr-only: shared by direct and SDK MaterialX paths) -----------------


def extensions(ctx: ShadeContext, shader: UsdShade.Shader, mat: Material) -> Material:
  """`mat` (a MaterialX surface's conversion) with raywarp's extension inputs of the surface
  prim: `ext:wrap` / `ext:anisotropy_rotation` constants (RaywarpExt), and `geometry_detail_normal`
  when it is a normal map of one image (`ND_normalmap*` over `ND_image_vector3` /
  `ND_tiledimage_vector3`: the core's detail normal, combined by RNM); another graph is reported."""
  inputs = {i.GetBaseName(): i for i in shader.GetInputs()}
  for key in EXT_INPUTS:
    value = util.producing(inputs[key])[0] if key in inputs else None
    if value is not None:
      field = key.removeprefix("ext:")
      x = util.as_float(value)
      mat = set_ext(mat, **{field: min(max(x, 0.0), 1.0) if field == "wrap" else x})
  if DETAIL_NORMAL in inputs:
    ref = _detail_normal(ctx, inputs[DETAIL_NORMAL])
    if ref is None:
      ctx.report.drop("mtlx.geometry_detail_normal(not a normal map of one image)", shader.GetPrim())
    else:
      extras = mat.extras or OpenPbrExtras()
      items = (*(t for t in extras.textures if t[0] != DETAIL_NORMAL), (DETAIL_NORMAL, ref))
      textures = tuple(sorted(items, key=lambda t: t[0]))
      mat = dataclasses.replace(mat, extras=dataclasses.replace(extras, textures=textures))
  return mat


def _report_unread_detail(ctx: ShadeContext, prim: Usd.Prim, inputs: dict[str, UsdShade.Input], read: set[str]) -> None:
  """Reports the authored inputs of a detail-normal node that are not read (the map is sampled
  with REPEAT wrapping, UV set 0 and a tangent-space unpack): `mtlx.detail_normal.<node>.<name>`."""
  node = str(UsdShade.Shader(prim).GetShaderId() or prim.GetName())
  for name, inp in inputs.items():
    if name not in read and (inp.GetAttr().HasAuthoredValue() or inp.HasConnectedSource()):
      ctx.report.drop(f"mtlx.detail_normal.{node}.{name}", prim)


def _detail_normal(ctx: ShadeContext, inp: UsdShade.Input) -> TextureRef | None:
  """The detail normal map of a `normalmap` over one (tiled) image (None: another graph); the
  inputs it does not read are reported (`_report_unread_detail`)."""
  attr = util.connected_output(inp)
  if attr is None or not str(UsdShade.Shader(attr.GetPrim()).GetShaderId() or "").startswith("ND_normalmap"):
    return None
  nm = util.shader_inputs(attr.GetPrim())
  image = util.connected_output(nm["in"]) if "in" in nm else None
  node_id = str(UsdShade.Shader(image.GetPrim()).GetShaderId() or "") if image is not None else ""
  if image is None or node_id not in ("ND_image_vector3", "ND_tiledimage_vector3"):
    return None
  ins = util.shader_inputs(image.GetPrim())
  path = util.asset_path(util.input_value(ins, "file"))
  texture = ctx.texture(path, Slot.GEOMETRY_NORMAL, ColorSpace.LIN_REC709, (Wrap.REPEAT, Wrap.REPEAT)) if path else NO_TEXTURE
  if texture == NO_TEXTURE:
    return None
  read = {"file", "uvtiling", "uvoffset"} if node_id.startswith("ND_tiled") else {"file"}
  _report_unread_detail(ctx, image.GetPrim(), ins, read)
  _report_unread_detail(ctx, attr.GetPrim(), nm, {"in", "scale"})
  scale = util.input_floats(nm, "scale", (1.0,))
  sx, sy = (scale[0], scale[0]) if len(scale) == 1 else (scale[0], scale[1])
  bias_scale = normal_map.unpack((sx, sy))
  tile = util.input_floats(ins, "uvtiling", (1.0, 1.0)) if node_id.startswith("ND_tiled") else (1.0, 1.0)
  offset = util.input_floats(ins, "uvoffset", (0.0, 0.0)) if node_id.startswith("ND_tiled") else (0.0, 0.0)
  xform = ((tile[0], 0.0, -offset[0]), (0.0, tile[1], -offset[1]))
  return TextureRef(texture, scale=bias_scale[0], bias=bias_scale[1], uv_xform=xform)
