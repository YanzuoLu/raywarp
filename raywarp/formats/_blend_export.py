"""Self-contained Blender headless exporter for Raywarp (zero external dependencies)."""

import json
import math
import os
import pathlib
import sys

import bpy  # pyrefly: ignore[missing-import]
import mathutils  # pyrefly: ignore[missing-import]
import numpy as np


def _argv_after_dash():
  """Parses `<out_dir>` and optional `<options_json>` arguments following `--`."""
  if "--" not in sys.argv:
    raise RuntimeError("Missing '-- <out_dir> <options_json>' arguments")
  idx = sys.argv.index("--")
  args = sys.argv[idx + 1 :]
  if len(args) < 1:
    raise RuntimeError("Missing <out_dir> argument")
  out_dir = pathlib.Path(args[0])
  opts = json.loads(args[1]) if len(args) > 1 else {}
  return out_dir, opts


def _mat4_list(m):
  """Converts a Blender 4x4 matrix into a JSON-serializable nested float list."""
  return [[float(m[r][c]) for c in range(4)] for r in range(4)]


def _save_image_file(image, tex_dir, exported_images):
  """Exports a Blender image datablock (or returns its existing disk path) once per datablock."""
  if image is None:
    return None
  key = image.as_pointer()
  if key in exported_images:
    return exported_images[key]
  if not image.packed_file and image.filepath:
    abs_path = bpy.path.abspath(image.filepath)
    if os.path.isfile(abs_path):
      exported_images[key] = abs_path
      return abs_path
  tex_dir.mkdir(parents=True, exist_ok=True)
  is_hdr = bool(getattr(image, "is_float", False))
  ext = ".exr" if is_hdr else ".png"
  out_path = tex_dir / f"tex_{len(exported_images):04d}{ext}"
  prev_raw = image.filepath_raw
  prev_fmt = image.file_format
  try:
    image.filepath_raw = str(out_path)
    image.file_format = "OPEN_EXR" if is_hdr else "PNG"
    image.save()
  finally:
    image.filepath_raw = prev_raw
    image.file_format = prev_fmt
  rel = os.path.relpath(out_path, tex_dir.parent)
  exported_images[key] = rel
  return rel


def _uv_xform_from_mapping(node):
  """Extracts a 2x3 affine UV transform matrix from a Cycles `MAPPING` node (respecting
  `vector_type`: `POINT`, `TEXTURE`, `VECTOR`, `NORMAL`)."""
  if node is None or node.type != "MAPPING":
    return [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
  vtype = str(getattr(node, "vector_type", "POINT")).upper()
  loc = node.inputs.get("Location")
  rot = node.inputs.get("Rotation")
  scl = node.inputs.get("Scale")
  tx, ty = (float(loc.default_value[0]), float(loc.default_value[1])) if loc else (0.0, 0.0)
  rz = float(rot.default_value[2]) if rot else 0.0
  sx, sy = (float(scl.default_value[0]), float(scl.default_value[1])) if scl else (1.0, 1.0)
  c, s = math.cos(rz), math.sin(rz)
  if vtype == "VECTOR":
    return [[sx * c, -sy * s, 0.0], [sx * s, sy * c, 0.0]]
  if vtype == "NORMAL":
    isx = (1.0 / sx) if abs(sx) > 1e-12 else 0.0
    isy = (1.0 / sy) if abs(sy) > 1e-12 else 0.0
    return [[isx * c, -isy * s, 0.0], [isx * s, isy * c, 0.0]]
  if vtype == "TEXTURE":
    isx = (1.0 / sx) if abs(sx) > 1e-12 else 0.0
    isy = (1.0 / sy) if abs(sy) > 1e-12 else 0.0
    return [
      [isx * c, isx * s, -isx * (c * tx + s * ty)],
      [-isy * s, isy * c, -isy * (-s * tx + c * ty)],
    ]
  return [[sx * c, -sy * s, tx], [sx * s, sy * c, ty]]


def _record_drop(diag, key, where):
  """Appends a dropped feature entry to `diag['dropped']` when `diag` is active."""
  if diag is not None:
    diag["dropped"].append({"key": key, "where": where})


def _record_approx(diag, key, where):
  """Appends an approximated feature entry to `diag['approximated']` when `diag` is active."""
  if diag is not None:
    diag["approximated"].append({"key": key, "where": where})


def _compose_tex_affine(tex, mul_s, add_b):
  """Composes scalar affine `x' = mul_s * x + add_b` onto texture dict `tex`'s `scale`/`bias`."""
  out = dict(tex)
  old_s = list(out.get("scale", [1.0, 1.0, 1.0, 1.0]))
  old_b = list(out.get("bias", [0.0, 0.0, 0.0, 0.0]))
  out["scale"] = [float(s) * mul_s for s in old_s]
  out["bias"] = [float(b) * mul_s + add_b for b in old_b]
  return out


def _trace_separate_color(node, link, tex_dir, exported_images, depth, diag=None, where=""):
  """Extracts channel index from Cycles `SEPARATE_COLOR` / `SEPARATE_RGB` (ORM packed maps)."""
  sock = node.inputs.get("Color") or node.inputs.get("Image") or (node.inputs[0] if len(node.inputs) > 0 else None)
  val, tex = _trace_socket(sock, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  out_name = str(getattr(link.from_socket, "name", "Red")).lower()
  ch_map = {"red": 0, "r": 0, "green": 1, "g": 1, "blue": 2, "b": 2, "alpha": 3, "a": 3}
  ch = ch_map.get(out_name, 0)
  if tex is not None:
    out_tex = dict(tex)
    out_tex["channel"] = ch
    return None, out_tex
  if isinstance(val, list) and ch < len(val):
    return float(val[ch]), None
  return val, None


def _trace_invert(node, tex_dir, exported_images, depth, diag=None, where=""):
  """Evaluates or composes affine scale/bias for a Cycles `INVERT` node (`lerp(x, 1-x, fac)`)."""
  fac_v, _ = _trace_socket(node.inputs.get("Fac"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
  fac = float(fac_v) if isinstance(fac_v, (int, float)) else 1.0
  col_in = node.inputs.get("Color") or (node.inputs[1] if len(node.inputs) > 1 else None)
  val, tex = _trace_socket(col_in, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  mul_s = 1.0 - 2.0 * fac
  add_b = fac
  if tex is not None:
    return None, _compose_tex_affine(tex, mul_s, add_b)
  if isinstance(val, list):
    return [float(c) * mul_s + add_b for c in val], None
  if isinstance(val, (int, float)):
    return float(val) * mul_s + add_b, None
  return None, None


def _trace_map_range(node, tex_dir, exported_images, depth, diag=None, where=""):
  """Evaluates or composes affine scale/bias for a Cycles `MAP_RANGE` node."""
  val, tex = _trace_socket(node.inputs.get("Value"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
  f0, _ = _trace_socket(node.inputs.get("From Min"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
  f1, _ = _trace_socket(node.inputs.get("From Max"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
  t0, _ = _trace_socket(node.inputs.get("To Min"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
  t1, _ = _trace_socket(node.inputs.get("To Max"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
  from_min = float(f0) if isinstance(f0, (int, float)) else 0.0
  from_max = float(f1) if isinstance(f1, (int, float)) else 1.0
  to_min = float(t0) if isinstance(t0, (int, float)) else 0.0
  to_max = float(t1) if isinstance(t1, (int, float)) else 1.0
  span = from_max - from_min
  if abs(span) <= 1e-12:
    return to_min, None
  slope = (to_max - to_min) / span
  intercept = to_min - from_min * slope
  if tex is not None:
    return None, _compose_tex_affine(tex, slope, intercept)
  if isinstance(val, (int, float)):
    res = float(val) * slope + intercept
    if getattr(node, "clamp", False):
      lo, hi = (to_min, to_max) if to_min <= to_max else (to_max, to_min)
      res = max(lo, min(hi, res))
    return res, None
  return None, None


def _trace_tex_image(node, link, tex_dir, exported_images, diag=None, where=""):
  """Extracts texture metadata from a Cycles `TEX_IMAGE` node."""
  path = _save_image_file(node.image, tex_dir, exported_images)
  if path is None:
    return None, None
  cs_raw = str(getattr(getattr(node.image, "colorspace_settings", None), "name", "sRGB")).lower()
  cs = "linear" if ("non-color" in cs_raw or "linear" in cs_raw or "raw" in cs_raw) else "srgb"
  ext = str(getattr(node, "extension", "REPEAT"))
  uv_xform = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
  vec_in = node.inputs.get("Vector")
  if vec_in and vec_in.is_linked:
    uv_node = vec_in.links[0].from_node
    if uv_node.type == "MAPPING":
      uv_xform = _uv_xform_from_mapping(uv_node)
    elif uv_node.type not in ("TEX_COORD", "UVMAP", "REROUTE"):
      _record_drop(diag, f"blend.uv_node.{uv_node.type}", where)
  from_sock = getattr(link.from_socket, "name", "Color")
  return None, {
    "path": path,
    "colorspace": cs,
    "wrap_s": ext,
    "wrap_t": ext,
    "uv_xform": uv_xform,
    "from_socket": from_sock,
  }


def _trace_mix(node, tex_dir, exported_images, depth, diag=None, where=""):
  """Constant-folds or passes through a Cycles `MIX` / `MIX_RGB` node."""
  a_sock = node.inputs.get("A") or node.inputs.get("Color1") or (node.inputs[6] if len(node.inputs) > 6 else None)
  b_sock = node.inputs.get("B") or node.inputs.get("Color2") or (node.inputs[7] if len(node.inputs) > 7 else None)
  f_sock = node.inputs.get("Factor") or node.inputs.get("Fac") or (node.inputs[0] if len(node.inputs) > 0 else None)
  va, ta = _trace_socket(a_sock, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  vb, tb = _trace_socket(b_sock, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  if ta is not None:
    _record_approx(diag, f"blend.node.{node.type}(texture_passthrough)", where)
    return va, ta
  if tb is not None:
    _record_approx(diag, f"blend.node.{node.type}(texture_passthrough)", where)
    return vb, tb
  fac, _ = _trace_socket(f_sock, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  fac = float(fac) if isinstance(fac, (int, float)) else 0.5
  if isinstance(va, list) and isinstance(vb, list) and len(va) == len(vb):
    return [a * (1.0 - fac) + b * fac for a, b in zip(va, vb, strict=True)], None
  if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
    return float(va) * (1.0 - fac) + float(vb) * fac, None
  return va if va is not None else vb, None


def _trace_hue_sat(node, tex_dir, exported_images, depth, diag=None, where=""):
  """Evaluates Value scaling on a Cycles `HUE_SAT` node."""
  col_in = node.inputs.get("Color")
  val, tex = _trace_socket(col_in, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  if tex is not None:
    _record_approx(diag, "blend.node.HUE_SAT(texture_passthrough)", where)
    return val, tex
  if isinstance(val, list) and len(val) >= 3:
    v_fac = float(node.inputs["Value"].default_value) if "Value" in node.inputs else 1.0
    return [val[0] * v_fac, val[1] * v_fac, val[2] * v_fac], None
  return val, None


def _trace_group(node, link, tex_dir, exported_images, depth, diag=None, where=""):
  """Follows a Cycles `GROUP` output back into its internal `GROUP_OUTPUT` socket."""
  out_name = link.from_socket.name
  for inner in node.node_tree.nodes:
    if inner.type == "GROUP_OUTPUT":
      sock = inner.inputs.get(out_name)
      if sock is not None:
        return _trace_socket(sock, tex_dir, exported_images, depth + 1, diag=diag, where=where)
  return None, None


def _trace_bump(node, tex_dir, exported_images, depth, diag=None, where=""):
  """Extracts a chained `NORMAL_MAP` or `Height` bump texture from a Cycles `BUMP` node."""
  norm_in = node.inputs.get("Normal")
  if norm_in is not None and norm_in.is_linked:
    _, ntex = _trace_socket(norm_in, tex_dir, exported_images, depth + 1, diag=diag, where=where)
    if ntex is not None:
      return None, ntex
  height_in = node.inputs.get("Height")
  if height_in is not None and height_in.is_linked:
    _, htex = _trace_socket(height_in, tex_dir, exported_images, depth + 1, diag=diag, where=where)
    if htex is not None:
      s_val, _ = _trace_socket(node.inputs.get("Strength"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
      d_val, _ = _trace_socket(node.inputs.get("Distance"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
      out_tex = dict(htex)
      out_tex["bump"] = True
      out_tex["strength"] = float(s_val) if isinstance(s_val, (int, float)) else 1.0
      out_tex["distance"] = float(d_val) if isinstance(d_val, (int, float)) else 1.0
      out_tex["invert"] = bool(getattr(node, "invert", False))
      return None, out_tex
  return None, None


def _uses_vertex_color(socket, depth=0):
  """Returns True if `socket` depends on a Cycles `VERTEX_COLOR` or `ATTRIBUTE` node."""
  if socket is None or depth > 16 or not socket.is_linked:
    return False
  link = socket.links[0]
  node = link.from_node
  ntype = node.type
  if ntype in ("VERTEX_COLOR", "ATTRIBUTE"):
    return True
  if ntype == "REROUTE":
    return _uses_vertex_color(node.inputs[0], depth + 1)
  if ntype in ("MIX", "MIX_RGB"):
    a_sock = node.inputs.get("A") or node.inputs.get("Color1") or (node.inputs[6] if len(node.inputs) > 6 else None)
    b_sock = node.inputs.get("B") or node.inputs.get("Color2") or (node.inputs[7] if len(node.inputs) > 7 else None)
    return _uses_vertex_color(a_sock, depth + 1) or _uses_vertex_color(b_sock, depth + 1)
  if ntype in ("HUE_SAT", "INVERT"):
    col_in = node.inputs.get("Color") or (node.inputs[1] if len(node.inputs) > 1 else None)
    return _uses_vertex_color(col_in, depth + 1)
  if ntype == "GROUP" and getattr(node, "node_tree", None) is not None:
    out_name = link.from_socket.name
    for inner in node.node_tree.nodes:
      if inner.type == "GROUP_OUTPUT":
        sock = inner.inputs.get(out_name)
        if sock is not None:
          return _uses_vertex_color(sock, depth + 1)
  return False


def _trace_socket(socket, tex_dir, exported_images, depth=0, diag=None, where=""):  # noqa: C901  # Cycles node dispatch
  """Walks upstream Cycles nodes (Reroute, Group, ColorRamp, Mix, HueSat, TexImage, Bump)."""
  if socket is None:
    return None, None
  if depth > 16:
    _record_drop(diag, "blend.node.max_depth", where)
    return None, None
  if not socket.is_linked:
    val = socket.default_value
    return ([float(x) for x in val], None) if hasattr(val, "__len__") else (float(val), None)
  link = socket.links[0]
  node = link.from_node
  ntype = node.type
  if ntype == "REROUTE":
    return _trace_socket(node.inputs[0], tex_dir, exported_images, depth + 1, diag=diag, where=where)
  if ntype == "TEX_IMAGE":
    return _trace_tex_image(node, link, tex_dir, exported_images, diag=diag, where=where)
  if ntype in ("VERTEX_COLOR", "ATTRIBUTE"):
    return [1.0, 1.0, 1.0, 1.0], None
  if ntype == "VALTORGB":
    elems = list(node.color_ramp.elements)
    if elems:
      _record_approx(diag, "blend.node.VALTORGB(midpoint_constant)", where)
      mid = elems[len(elems) // 2].color
      return [float(mid[0]), float(mid[1]), float(mid[2]), float(mid[3])], None
    _record_drop(diag, "blend.node.VALTORGB(empty)", where)
    return None, None
  if ntype in ("MIX", "MIX_RGB"):
    return _trace_mix(node, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype == "HUE_SAT":
    return _trace_hue_sat(node, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype in ("SEPARATE_COLOR", "SEPARATE_RGB"):
    return _trace_separate_color(node, link, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype == "INVERT":
    return _trace_invert(node, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype == "MAP_RANGE":
    return _trace_map_range(node, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype == "NORMAL_MAP":
    _, tex = _trace_socket(node.inputs.get("Color"), tex_dir, exported_images, depth + 1, diag=diag, where=where)
    if tex is not None:
      s_in = node.inputs.get("Strength")
      tex["strength"] = float(s_in.default_value) if s_in else 1.0
    return None, tex
  if ntype == "BUMP":
    return _trace_bump(node, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype == "GROUP" and getattr(node, "node_tree", None) is not None:
    return _trace_group(node, link, tex_dir, exported_images, depth, diag=diag, where=where)
  if ntype == "VALUE":
    return float(node.outputs[0].default_value), None
  if ntype == "RGB":
    c = node.outputs[0].default_value
    return [float(c[0]), float(c[1]), float(c[2]), float(c[3])], None
  _record_drop(diag, f"blend.node.{ntype}", where)
  return None, None


def _get_input(node, *names):
  """Returns the first existing input socket matching any name in `names`, else None."""
  for n in names:
    if n in node.inputs:
      return node.inputs[n]
  return None


def _find_surface_node(node_tree):
  """Finds the active `OUTPUT_MATERIAL` surface shader node (falling back to Principled BSDF)."""
  for n in node_tree.nodes:
    if n.type == "OUTPUT_MATERIAL" and getattr(n, "is_active_output", True):
      s_in = n.inputs.get("Surface")
      if s_in and s_in.is_linked:
        return s_in.links[0].from_node
  for n in node_tree.nodes:
    if n.type == "BSDF_PRINCIPLED":
      return n
  return None


def _extract_alpha_math(mnode, out, tex_dir, exported_images, diag=None, where=""):
  """Extracts `GREATER_THAN` / `LESS_THAN` / `ROUND` Cycles Math nodes wired to BSDF Alpha."""
  op = getattr(mnode, "operation", "")
  if op not in ("GREATER_THAN", "LESS_THAN", "ROUND"):
    return None
  out["alpha_mode"] = "MASK"
  if op == "ROUND":
    out["alpha_cutoff"] = 0.5
    val, tex = _trace_socket(mnode.inputs[0], tex_dir, exported_images, diag=diag, where=where)
    if tex is None and isinstance(val, (int, float)):
      val = 1.0 if float(val) >= 0.5 else 0.0
    return val, tex
  in0 = mnode.inputs[0]
  in1 = mnode.inputs[1] if len(mnode.inputs) > 1 else None
  swapped = (not in0.is_linked) and (in1 is not None and in1.is_linked)
  tex_sock = in1 if swapped else in0
  thresh_sock = in0 if swapped else in1
  threshold = float(thresh_sock.default_value) if (thresh_sock is not None and not thresh_sock.is_linked) else 0.5
  invert = (op == "LESS_THAN" and not swapped) or (op == "GREATER_THAN" and swapped)
  val, tex = _trace_socket(tex_sock, tex_dir, exported_images, diag=diag, where=where)
  if invert:
    out["alpha_cutoff"] = max(1e-4, min(1.0, 1.0 - threshold))
    if tex is not None:
      tex = _compose_tex_affine(tex, -1.0, 1.0)
    elif isinstance(val, (int, float)):
      val = 1.0 if float(val) < threshold else 0.0
  else:
    out["alpha_cutoff"] = max(1e-4, min(1.0, threshold))
    if tex is None and isinstance(val, (int, float)):
      val = 1.0 if float(val) > threshold else 0.0
  return val, tex


_SCALAR_BSDF_FIELDS = (
  ("metallic", ("Metallic",)),
  ("roughness", ("Roughness",)),
  ("ior", ("IOR",)),
  ("specular_ior_level", ("Specular IOR Level", "Specular")),
  ("transmission", ("Transmission Weight", "Transmission")),
  ("coat_weight", ("Coat Weight", "Clearcoat")),
  ("coat_roughness", ("Coat Roughness", "Clearcoat Roughness")),
  ("coat_ior", ("Coat IOR",)),
  ("emission_strength", ("Emission Strength",)),
  ("alpha", ("Alpha",)),
  ("subsurface_weight", ("Subsurface Weight", "Subsurface")),
  ("sheen_weight", ("Sheen Weight", "Sheen")),
  ("sheen_roughness", ("Sheen Roughness",)),
  ("anisotropic", ("Anisotropic",)),
  ("anisotropic_rotation", ("Anisotropic Rotation",)),
)

_COLOR_BSDF_FIELDS = (
  ("base_color", ("Base Color",)),
  ("emission_color", ("Emission Color", "Emission")),
  ("sheen_tint", ("Sheen Tint",)),
)


_SCALAR_TEX_FIELDS = frozenset({
  "metallic",
  "roughness",
  "alpha",
  "transmission",
  "coat_weight",
  "coat_roughness",
  "subsurface_weight",
  "sheen_weight",
  "sheen_roughness",
  "anisotropic",
})

_COLOR_TEX_FIELDS = {
  "base_color": "base_color",
  "emission_color": "emission",
  "sheen_tint": "sheen_tint",
}


def _extract_bsdf_scalar(sock, field, out, tex_dir, exported_images, diag=None):
  """Extracts one scalar BSDF input (`field`) and any supported texture binding into `out`."""
  where = f"{out.get('name', '?')}.{field}"
  math_res = (
    _extract_alpha_math(sock.links[0].from_node, out, tex_dir, exported_images, diag=diag, where=where)
    if (field == "alpha" and sock.is_linked and sock.links[0].from_node.type == "MATH")
    else None
  )
  val, tex = math_res if math_res is not None else _trace_socket(sock, tex_dir, exported_images, diag=diag, where=where)
  if isinstance(val, (int, float)):
    out[field] = float(val)
    return
  if tex is None:
    return
  if field in _SCALAR_TEX_FIELDS:
    out[field] = 1.0
    if field == "alpha" and "channel" not in tex:
      tex = dict(tex)
      tex["channel"] = 3 if tex.get("from_socket") == "Alpha" else 0
    out["textures"][field] = tex
    return
  _record_drop(diag, f"blend.material.texture_unsupported:{field}", where)
  default = getattr(sock, "default_value", None)
  if isinstance(default, (int, float)):
    out[field] = float(default)


def _extract_principled_bsdf(surf_node, out, tex_dir, exported_images, diag=None):
  """Populates `out` from a Cycles `BSDF_PRINCIPLED` shader node."""
  mat_name = out.get("name", "?")
  for field, names in _SCALAR_BSDF_FIELDS:
    sock = _get_input(surf_node, *names)
    if sock is not None:
      _extract_bsdf_scalar(sock, field, out, tex_dir, exported_images, diag=diag)

  for field, names in _COLOR_BSDF_FIELDS:
    sock = _get_input(surf_node, *names)
    if sock is None:
      continue
    if field == "base_color" and _uses_vertex_color(sock):
      out["use_vertex_color"] = True
    val, tex = _trace_socket(sock, tex_dir, exported_images, diag=diag, where=f"{mat_name}.{field}")
    if isinstance(val, list) and len(val) >= 3:
      out[field] = val[:3]
    elif tex is not None:
      tex_key = _COLOR_TEX_FIELDS.get(field)
      if tex_key is not None:
        out[field] = [1.0, 1.0, 1.0]
        out["textures"][tex_key] = tex

  norm_sock = surf_node.inputs.get("Normal")
  if norm_sock is not None and norm_sock.is_linked:
    _, tex = _trace_socket(norm_sock, tex_dir, exported_images, diag=diag, where=f"{mat_name}.normal")
    if tex is not None:
      out["textures"]["normal"] = tex


def _extract_material(mat, tex_dir, exported_images, diag=None):
  """Extracts a Blender material (Principled BSDF, Emission, or basic shader) into a dict."""
  local_diag = diag if diag is not None else {"dropped": [], "approximated": []}
  bm = getattr(mat, "blend_method", None)
  srm = getattr(mat, "surface_render_method", None)
  alpha_mode_init = "MASK" if bm == "CLIP" else ("BLEND" if (bm == "BLEND" or srm == "BLENDED") else "OPAQUE")
  out = {
    "name": mat.name,
    "base_color": [float(mat.diffuse_color[0]), float(mat.diffuse_color[1]), float(mat.diffuse_color[2])],
    "metallic": float(getattr(mat, "metallic", 0.0)),
    "roughness": float(getattr(mat, "roughness", 0.5)),
    "ior": 1.5,
    "specular_ior_level": 0.5,
    "transmission": 0.0,
    "coat_weight": 0.0,
    "coat_roughness": 0.03,
    "coat_ior": 1.5,
    "emission_color": [0.0, 0.0, 0.0],
    "emission_strength": 0.0,
    "alpha": 1.0,
    "alpha_mode": alpha_mode_init,
    "alpha_cutoff": float(getattr(mat, "alpha_threshold", 0.5)),
    "double_sided": not bool(getattr(mat, "use_backface_culling", False)),
    "textures": {},
  }

  def _finish():
    if diag is None:
      if local_diag["dropped"]:
        out["dropped"] = local_diag["dropped"]
      if local_diag["approximated"]:
        out["approximated"] = local_diag["approximated"]
    return out

  if not mat.use_nodes or mat.node_tree is None:
    return _finish()
  surf_node = _find_surface_node(mat.node_tree)
  if surf_node is None:
    return _finish()
  if surf_node.type == "EMISSION":
    val, tex = _trace_socket(
      surf_node.inputs.get("Color"), tex_dir, exported_images, diag=local_diag, where=f"{mat.name}.emission_color"
    )
    if isinstance(val, list) and len(val) >= 3:
      out["emission_color"] = val[:3]
    elif tex is not None:
      out["emission_color"] = [1.0, 1.0, 1.0]
    if tex:
      out["textures"]["emission"] = tex
    sv, _ = _trace_socket(
      surf_node.inputs.get("Strength"), tex_dir, exported_images, diag=local_diag, where=f"{mat.name}.emission_strength"
    )
    out["emission_strength"] = float(sv) if isinstance(sv, (int, float)) else 1.0
    out["base_color"] = [0.0, 0.0, 0.0]
    return _finish()
  if surf_node.type != "BSDF_PRINCIPLED":
    _record_drop(local_diag, f"blend.shader.{surf_node.type}", mat.name)
    val, tex = _trace_socket(
      surf_node.inputs.get("Color"), tex_dir, exported_images, diag=local_diag, where=f"{mat.name}.Color"
    )
    if isinstance(val, list) and len(val) >= 3:
      out["base_color"] = val[:3]
    elif tex is not None:
      out["base_color"] = [1.0, 1.0, 1.0]
    if tex:
      out["textures"]["base_color"] = tex
    return _finish()
  _extract_principled_bsdf(surf_node, out, tex_dir, exported_images, diag=local_diag)
  return _finish()


def _write_pfm(path, img_rgb):
  """Writes a top-down `(H, W, 3)` linear float32 RGB image to little-endian `.pfm`."""
  arr = np.ascontiguousarray(img_rgb, dtype=np.float32)
  h, w = int(arr.shape[0]), int(arr.shape[1])
  header = f"PF\n{w} {h}\n-1.0\n".encode("ascii")
  pixels = np.ascontiguousarray(arr[::-1], dtype="<f4").tobytes()
  pathlib.Path(path).write_bytes(header + pixels)


def _bake_procedural_world(world, out_dir, opts):
  """Bakes a procedural Blender world to an equirectangular EXR or PFM via Cycles CPU."""
  width = int(opts.get("world_bake_width", 1024))
  height = int(opts.get("world_bake_height", 512))
  samples = int(opts.get("world_bake_samples", 64))
  fmt = str(opts.get("world_bake_format", "exr")).lower()
  tmp_scene = bpy.data.scenes.new("__raywarp_world_bake")
  cam_data = bpy.data.cameras.new("__raywarp_world_cam")
  cam_obj = bpy.data.objects.new("__raywarp_world_cam", cam_data)
  try:
    tmp_scene.collection.objects.link(cam_obj)
    tmp_scene.camera = cam_obj
    tmp_scene.world = world
    cam_data.type = "PANO"
    if hasattr(cam_data, "panorama_type"):
      cam_data.panorama_type = "EQUIRECTANGULAR"
    if hasattr(cam_data, "cycles") and hasattr(cam_data.cycles, "panorama_type"):
      cam_data.cycles.panorama_type = "EQUIRECTANGULAR"
    # Align equirectangular center column with +X and row 0 with +Z (Raywarp LATLONG).
    cam_obj.rotation_euler = mathutils.Euler((math.pi * 0.5, 0.0, -math.pi * 0.5), "XYZ")
    tmp_scene.render.engine = "CYCLES"
    tmp_scene.cycles.device = "CPU"
    tmp_scene.cycles.samples = samples
    tmp_scene.cycles.use_denoising = False
    tmp_scene.render.resolution_x = width
    tmp_scene.render.resolution_y = height
    tmp_scene.render.resolution_percentage = 100
    tmp_scene.render.image_settings.file_format = "OPEN_EXR"
    tmp_scene.render.image_settings.color_depth = "32"
    tmp_scene.render.image_settings.color_mode = "RGB"
    exr_path = out_dir / "world_env.exr"
    tmp_scene.render.filepath = str(exr_path)
    bpy.ops.render.render(write_still=True, scene=tmp_scene.name)
    if fmt == "pfm":
      img = bpy.data.images.load(str(exr_path))
      try:
        px = np.empty(width * height * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        rgb = px.reshape(height, width, 4)[::-1, :, :3]
      finally:
        bpy.data.images.remove(img)
      pfm_path = out_dir / "world_env.pfm"
      _write_pfm(pfm_path, rgb)
      exr_path.unlink(missing_ok=True)
      return {"mode": "baked", "name": world.name, "path": pfm_path.name, "strength": 1.0, "color": [1.0, 1.0, 1.0]}
    return {"mode": "baked", "name": world.name, "path": exr_path.name, "strength": 1.0, "color": [1.0, 1.0, 1.0]}
  finally:
    bpy.data.scenes.remove(tmp_scene, do_unlink=True)
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    bpy.data.cameras.remove(cam_data, do_unlink=True)


def _extract_world(scene, out_dir, tex_dir, exported_images, opts):
  """Extracts the active Blender world as constant, image HDR, or baked equirectangular HDR."""
  world = scene.world
  if world is None:
    return None
  if not world.use_nodes or world.node_tree is None:
    c = list(world.color)
    return {"mode": "constant", "name": world.name, "color": [float(c[0]), float(c[1]), float(c[2])], "strength": 1.0}
  bg_node = None
  for n in world.node_tree.nodes:
    if n.type == "OUTPUT_WORLD" and getattr(n, "is_active_output", True):
      s_in = n.inputs.get("Surface")
      if s_in and s_in.is_linked:
        bg_node = s_in.links[0].from_node
        break
  if bg_node is None:
    return None
  if bg_node.type == "BACKGROUND":
    col_in = bg_node.inputs.get("Color")
    str_in = bg_node.inputs.get("Strength")
    strength = float(str_in.default_value) if (str_in and not str_in.is_linked) else 1.0
    if col_in is not None and not col_in.is_linked and (str_in is None or not str_in.is_linked):
      c = col_in.default_value
      return {
        "mode": "constant",
        "name": world.name,
        "color": [float(c[0]), float(c[1]), float(c[2])],
        "strength": strength,
      }
    if col_in is not None and col_in.is_linked and col_in.links[0].from_node.type == "TEX_ENVIRONMENT":
      env_node = col_in.links[0].from_node
      path = _save_image_file(env_node.image, tex_dir, exported_images)
      if path is not None and (str_in is None or not str_in.is_linked):
        rot_z = 0.0
        vec_in = env_node.inputs.get("Vector")
        if vec_in and vec_in.is_linked and vec_in.links[0].from_node.type == "MAPPING":
          rot = vec_in.links[0].from_node.inputs.get("Rotation")
          if rot is not None:
            rot_z = float(rot.default_value[2])
        return {"mode": "image", "name": world.name, "path": path, "strength": strength, "rotation_z": rot_z}
  return _bake_procedural_world(world, out_dir, opts)


def _export_mesh_npz(mesh, npz_path):
  """Exports triangulated mesh geometry and corner attributes to a `.npz` archive."""
  mesh.calc_loop_triangles()
  n_verts = len(mesh.vertices)
  n_tris = len(mesh.loop_triangles)
  if n_verts == 0 or n_tris == 0:
    return False
  pts = np.empty(n_verts * 3, dtype=np.float32)
  mesh.vertices.foreach_get("co", pts)
  pts = pts.reshape(n_verts, 3)

  tris = np.empty(n_tris * 3, dtype=np.int32)
  mesh.loop_triangles.foreach_get("vertices", tris)
  tris = tris.reshape(n_tris, 3)

  loops = np.empty(n_tris * 3, dtype=np.int32)
  mesh.loop_triangles.foreach_get("loops", loops)
  loops = loops.reshape(n_tris, 3)

  tri_part = np.empty(n_tris, dtype=np.int32)
  mesh.loop_triangles.foreach_get("material_index", tri_part)

  payload: dict[str, np.ndarray] = {"points": pts, "tris": tris, "tri_part": tri_part}
  split_n = np.empty(n_tris * 9, dtype=np.float32)
  mesh.loop_triangles.foreach_get("split_normals", split_n)
  payload["normals"] = split_n.reshape(n_tris * 3, 3)
  payload["normal_idx"] = np.arange(n_tris * 3).astype(np.int32).reshape(n_tris, 3)

  uv_layers = list(mesh.uv_layers)
  if uv_layers:
    uv0 = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layers[0].data.foreach_get("uv", uv0)
    payload["uvs"] = uv0.reshape(-1, 2)
    payload["uv_idx"] = loops
  if len(uv_layers) > 1:
    uv1 = np.empty(len(mesh.loops) * 2, dtype=np.float32)
    uv_layers[1].data.foreach_get("uv", uv1)
    payload["uvs1"] = uv1.reshape(-1, 2)
    payload["uv1_idx"] = loops

  color_attrs = getattr(mesh, "color_attributes", None)
  if color_attrs and color_attrs.active_color is not None:
    ca = color_attrs.active_color
    if ca.domain == "CORNER" and len(ca.data) == len(mesh.loops):
      col = np.empty(len(mesh.loops) * 4, dtype=np.float32)
      ca.data.foreach_get("color", col)
      payload["colors"] = col.reshape(-1, 4)
      payload["color_idx"] = loops
    elif ca.domain == "POINT" and len(ca.data) == n_verts:
      col = np.empty(n_verts * 4, dtype=np.float32)
      ca.data.foreach_get("color", col)
      payload["colors"] = col.reshape(-1, 4)
      payload["color_idx"] = tris

  npz_path.parent.mkdir(parents=True, exist_ok=True)
  np.savez(npz_path, allow_pickle=False, **payload)
  return True


def _light_entry(obj, inst):
  """Serializes one Blender `LIGHT` object instance into a manifest dictionary."""
  ld = obj.data
  return {
    "name": obj.name,
    "type": ld.type,
    "xform": _mat4_list(inst.matrix_world),
    "color": [float(ld.color[0]), float(ld.color[1]), float(ld.color[2])],
    "energy": float(ld.energy),
    "exposure": float(getattr(ld, "exposure", 0.0)),
    "normalize": bool(getattr(ld, "normalize", True)),
    "shadow_soft_size": float(getattr(ld, "shadow_soft_size", 0.0)),
    "angle": float(getattr(ld, "angle", 0.00918)),
    "spot_size": float(getattr(ld, "spot_size", math.radians(45.0))),
    "spot_blend": float(getattr(ld, "spot_blend", 0.15)),
    "shape": str(getattr(ld, "shape", "SQUARE")),
    "size": float(getattr(ld, "size", 1.0)),
    "size_y": float(getattr(ld, "size_y", getattr(ld, "size", 1.0))),
    "use_shadow": bool(getattr(ld, "use_shadow", True)),
  }


def _camera_entry(obj, inst, active_cam, scene=None):
  """Serializes one Blender `CAMERA` object into a manifest dictionary."""
  cd = obj.data
  dof = getattr(cd, "dof", None)
  entry = {
    "name": obj.name,
    "type": cd.type,
    "xform": _mat4_list(inst.matrix_world),
    "lens": float(cd.lens),
    "sensor_width": float(cd.sensor_width),
    "sensor_height": float(cd.sensor_height),
    "sensor_fit": str(getattr(cd, "sensor_fit", "AUTO")),
    "ortho_scale": float(cd.ortho_scale),
    "shift_x": float(cd.shift_x),
    "shift_y": float(cd.shift_y),
    "clip_start": float(cd.clip_start),
    "clip_end": float(cd.clip_end),
    "use_dof": bool(dof.use_dof) if dof else False,
    "aperture_fstop": float(dof.aperture_fstop) if dof else 0.0,
    "focus_distance": float(dof.focus_distance) if dof else 10.0,
    "is_active": bool(active_cam is not None and obj.original == active_cam),
  }
  if scene is not None and getattr(scene, "render", None) is not None:
    entry["res_x"] = int(scene.render.resolution_x)
    entry["res_y"] = int(scene.render.resolution_y)
  return entry


def main():
  """Exports the evaluated Blender depsgraph, materials, lights, cameras, and world."""
  out_dir, opts = _argv_after_dash()
  out_dir.mkdir(parents=True, exist_ok=True)
  tex_dir = out_dir / "textures"
  scene = bpy.context.scene
  depsgraph = bpy.context.evaluated_depsgraph_get()

  exported_images = {}
  mat_index_by_ptr = {}
  materials_out = []
  diag = {"dropped": [], "approximated": []}

  def _reg_material(mat):
    if mat is None:
      return -1
    ptr = mat.as_pointer()
    if ptr not in mat_index_by_ptr:
      mat_index_by_ptr[ptr] = len(materials_out)
      materials_out.append(_extract_material(mat, tex_dir, exported_images, diag=diag))
    return mat_index_by_ptr[ptr]

  mesh_id_by_key = {}
  meshes_out = []
  instances_out = []
  lights_out = []
  cameras_out = []
  active_cam = scene.camera

  for inst in depsgraph.object_instances:
    obj = inst.instance_object if inst.is_instance else inst.object
    if obj is None:
      continue
    if obj.type in ("MESH", "CURVE", "SURFACE", "META", "FONT"):
      mat_slots = [_reg_material(slot.material) for slot in obj.material_slots]
      data_ptr = obj.data.as_pointer() if obj.data is not None else obj.as_pointer()
      key = (data_ptr, tuple(mat_slots))
      if key not in mesh_id_by_key:
        eval_mesh = obj.to_mesh(preserve_all_data_layers=True, depsgraph=depsgraph)
        try:
          if eval_mesh is None:
            mesh_id_by_key[key] = -1
          else:
            mid = len(meshes_out)
            rel_file = f"meshes/mesh_{mid:05d}.npz"
            ok = _export_mesh_npz(eval_mesh, out_dir / rel_file)
            if ok:
              mesh_id_by_key[key] = mid
              meshes_out.append({"id": mid, "file": rel_file, "materials": mat_slots})
            else:
              mesh_id_by_key[key] = -1
        finally:
          obj.to_mesh_clear()
      mid = mesh_id_by_key[key]
      if mid >= 0:
        instances_out.append({"name": obj.name, "mesh_id": mid, "xform": _mat4_list(inst.matrix_world)})
    elif obj.type == "LIGHT":
      lights_out.append(_light_entry(obj, inst))
    elif obj.type == "CAMERA" and not inst.is_instance:
      cameras_out.append(_camera_entry(obj, inst, active_cam, scene))

  world_out = _extract_world(scene, out_dir, tex_dir, exported_images, opts)
  manifest = {
    "format": "raywarp-blend-v1",
    "blender_version": ".".join(str(v) for v in bpy.app.version),
    "materials": materials_out,
    "meshes": meshes_out,
    "instances": instances_out,
    "lights": lights_out,
    "cameras": cameras_out,
    "world": world_out,
    "dropped": diag["dropped"],
    "approximated": diag["approximated"],
  }
  (out_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")


if __name__ == "__main__":
  main()
