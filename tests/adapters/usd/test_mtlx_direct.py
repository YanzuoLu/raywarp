"""Direct pxr-only MaterialX reader (`formats/usd/materials/mtlx_direct.py`): ASWF MaterialX
1.39.4 `standard_surface -> open_pbr_surface` semantic mappings and 1.38 -> 1.39 utility nodes."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from rw_helpers import new_stage, write_png

import raywarp as rw
from raywarp.formats.usd.materials import mtlx_direct
from raywarp.formats.usd.materials.context import MeshNeeds, ShadeContext, StageFrame
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import Slot

pytest.importorskip("pxr")

from pxr import Sdf, Usd, UsdShade  # after the skip


class _NoBaker:
  """Stub `MaterialBaker` verifying `mtlx_direct` never invokes MDL."""

  def convert(self, ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[rw.Material, MeshNeeds]:
    raise AssertionError("mtlx_direct should not call MaterialBaker")

  def dependencies(self) -> list[str]:
    return []


def _ctx() -> ShadeContext:
  return ShadeContext(
    builder=rw.SceneBuilder(),
    report=LoadReport(),
    max_texture_size=None,
    time=Usd.TimeCode.Default(),
    baker=_NoBaker(),
    frame=StageFrame(meters_per_unit=1.0, stage_from_scene=np.eye(3, dtype=np.float64)),
    contexts=("mtlx",),
  )


def _std_surface(tmp_path: Path, **inputs: tuple[Sdf.ValueTypeName, object]) -> tuple[UsdShade.Shader, object]:
  """Defines a stage with one `ND_standard_surface_surfaceshader` shader and authored `inputs`."""
  tmp_path.mkdir(parents=True, exist_ok=True)
  stage = new_stage(tmp_path)
  shader = UsdShade.Shader.Define(stage, "/Looks/M/S")
  shader.CreateIdAttr("ND_standard_surface_surfaceshader")
  for name, (vtype, val) in inputs.items():
    shader.CreateInput(name, vtype).Set(val)
  return shader, stage


def test_standard_surface_metal_forces_specular_weight_to_one(tmp_path: Path) -> None:
  """ASWF 1.39.4: `specular` does not attenuate metals (`metalness > 0 -> specular_weight = 1.0`),
  while dielectrics (`metalness == 0`) keep their authored `specular`."""
  metal_s, _ = _std_surface(
    tmp_path,
    base_color=(Sdf.ValueTypeNames.Color3f, (0.9, 0.7, 0.3)),
    metalness=(Sdf.ValueTypeNames.Float, 1.0),
    specular=(Sdf.ValueTypeNames.Float, 0.15),
  )
  res_m = mtlx_direct.convert(_ctx(), metal_s)
  assert res_m is not None
  mat_m, _ = res_m
  assert mat_m.base_metalness == pytest.approx(1.0)
  assert mat_m.specular_weight == pytest.approx(1.0)

  # Partial metal preserves authored `specular` for its dielectric share (only pure untextured
  # `metalness >= 0.999` forces `specular_weight = 1.0`).
  partial_s, _ = _std_surface(
    tmp_path / "p",
    metalness=(Sdf.ValueTypeNames.Float, 0.5),
    specular=(Sdf.ValueTypeNames.Float, 0.2),
  )
  res_p = mtlx_direct.convert(_ctx(), partial_s)
  assert res_p is not None and res_p[0].specular_weight == pytest.approx(0.2)

  # Pure dielectric preserves authored `specular`.
  diel_s, _ = _std_surface(
    tmp_path / "d",
    metalness=(Sdf.ValueTypeNames.Float, 0.0),
    specular=(Sdf.ValueTypeNames.Float, 0.25),
  )
  res_d = mtlx_direct.convert(_ctx(), diel_s)
  assert res_d is not None and res_d[0].specular_weight == pytest.approx(0.25)


@pytest.mark.parametrize(
  ("sheen_r", "expected"),
  [(None, 0.3**0.4), (0.0, 0.0), (0.25, 0.25**0.4), (0.5, 0.5**0.4), (1.0, 1.0)],
)
def test_standard_surface_sheen_roughness_maps_with_power_0_4(
  tmp_path: Path, sheen_r: float | None, expected: float
) -> None:
  """ASWF 1.39.4: `fuzz_roughness = pow(sheen_roughness, 0.4)` (default 0.3 -> 0.3^0.4)."""
  inputs: dict[str, tuple[Sdf.ValueTypeName, object]] = {"sheen": (Sdf.ValueTypeNames.Float, 1.0)}
  if sheen_r is not None:
    inputs["sheen_roughness"] = (Sdf.ValueTypeNames.Float, sheen_r)
  shader, _ = _std_surface(tmp_path, **inputs)
  res = mtlx_direct.convert(_ctx(), shader)
  assert res is not None
  mat, _ = res
  assert mat.extras is not None
  assert mat.extras.fuzz_roughness == pytest.approx(expected, rel=1e-5)


def test_standard_surface_metallic_coat_preserves_clearcoat_lobe(tmp_path: Path) -> None:
  """Coated metals (e.g. metallic car paint / lacquered brass) preserve both `coat_weight`
  (clearcoat specular lobe) and `coat_color` (OpenPBR physical Beer-Lambert coat transmittance)."""
  shader, _ = _std_surface(
    tmp_path,
    base_color=(Sdf.ValueTypeNames.Color3f, (0.8, 0.8, 0.8)),
    metalness=(Sdf.ValueTypeNames.Float, 1.0),
    coat=(Sdf.ValueTypeNames.Float, 0.5),
    coat_color=(Sdf.ValueTypeNames.Color3f, (0.2, 0.4, 0.8)),
  )
  res = mtlx_direct.convert(_ctx(), shader)
  assert res is not None
  mat, _ = res
  assert mat.coat_weight == pytest.approx(0.5)
  assert mat.extras is not None and mat.extras.coat_color == pytest.approx((0.2, 0.4, 0.8), rel=1e-5)
  assert mat.base_color == pytest.approx((0.8, 0.8, 0.8), rel=1e-5)

  # Textured metal/dielectric mask preserves authored `specular` for dielectric pixels.
  tex_path = write_png(tmp_path / "mask.png", np.full((4, 4, 3), 200, np.uint8))
  shader_t, stage_t = _std_surface(
    tmp_path / "tex",
    specular=(Sdf.ValueTypeNames.Float, 0.25),
    coat=(Sdf.ValueTypeNames.Float, 1.0),
    coat_color=(Sdf.ValueTypeNames.Color3f, (0.5, 0.25, 0.75)),
  )
  img = UsdShade.Shader.Define(stage_t, "/Looks/M/Img")
  img.CreateIdAttr("ND_image_float")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path))
  shader_t.CreateInput("metalness", Sdf.ValueTypeNames.Float).ConnectToSource(
    img.CreateOutput("out", Sdf.ValueTypeNames.Float)
  )
  res_t = mtlx_direct.convert(_ctx(), shader_t)
  assert res_t is not None
  mat_t, _ = res_t
  assert mat_t.texture(Slot.BASE_METALNESS) is not None
  assert mat_t.specular_weight == pytest.approx(0.25)
  assert mat_t.coat_weight == pytest.approx(1.0)

  # Dielectric carpaint (`metalness == 0`) keeps `coat_weight` and untinted `base_color`.
  diel, _ = _std_surface(
    tmp_path / "diel",
    base_color=(Sdf.ValueTypeNames.Color3f, (0.8, 0.2, 0.1)),
    metalness=(Sdf.ValueTypeNames.Float, 0.0),
    coat=(Sdf.ValueTypeNames.Float, 0.8),
    coat_color=(Sdf.ValueTypeNames.Color3f, (0.9, 0.8, 0.7)),
  )
  res_d = mtlx_direct.convert(_ctx(), diel)
  assert res_d is not None
  mat_d, _ = res_d
  assert mat_d.coat_weight == pytest.approx(0.8)
  assert mat_d.base_color == pytest.approx((0.8, 0.2, 0.1), rel=1e-5)


def test_standard_surface_and_openpbr_thin_film_mapping(tmp_path: Path) -> None:
  """Standard Surface maps `thin_film_thickness` (nm -> um * 0.001), `thin_film_weight = 1` when
  `thickness > 0`, and `thin_film_IOR` (default 1.5); OpenPBR preserves authored `thin_film_*`."""
  shader, _ = _std_surface(
    tmp_path,
    thin_film_thickness=(Sdf.ValueTypeNames.Float, 550.0),
    thin_film_IOR=(Sdf.ValueTypeNames.Float, 1.65),
  )
  res = mtlx_direct.convert(_ctx(), shader)
  assert res is not None
  ex = res[0].extras
  assert ex is not None
  assert ex.thin_film_weight == pytest.approx(1.0)
  assert ex.thin_film_thickness == pytest.approx(0.55)
  assert ex.thin_film_ior == pytest.approx(1.65)

  # Unauthored `thin_film_IOR` defaults to Standard Surface's 1.5 when thickness > 0.
  shader_def, _ = _std_surface(tmp_path / "def", thin_film_thickness=(Sdf.ValueTypeNames.Float, 400.0))
  res_def = mtlx_direct.convert(_ctx(), shader_def)
  assert res_def is not None and res_def[0].extras is not None
  assert res_def[0].extras.thin_film_weight == pytest.approx(1.0)
  assert res_def[0].extras.thin_film_thickness == pytest.approx(0.4)
  assert res_def[0].extras.thin_film_ior == pytest.approx(1.5)

  # Zero thickness -> thin_film_weight == 0.0.
  shader_zero, _ = _std_surface(tmp_path / "z", thin_film_thickness=(Sdf.ValueTypeNames.Float, 0.0))
  res_zero = mtlx_direct.convert(_ctx(), shader_zero)
  assert res_zero is not None and res_zero[0].extras is not None
  assert res_zero[0].extras.thin_film_weight == pytest.approx(0.0)

  # OpenPBR surface reads `thin_film_*` directly.
  opbr_dir = tmp_path / "opbr"
  opbr_dir.mkdir(parents=True, exist_ok=True)
  stage = new_stage(opbr_dir)
  op = UsdShade.Shader.Define(stage, "/Looks/M/O")
  op.CreateIdAttr("ND_open_pbr_surface_surfaceshader")
  op.CreateInput("thin_film_weight", Sdf.ValueTypeNames.Float).Set(0.75)
  op.CreateInput("thin_film_thickness", Sdf.ValueTypeNames.Float).Set(0.32)
  op.CreateInput("thin_film_ior", Sdf.ValueTypeNames.Float).Set(1.33)
  res_op = mtlx_direct.convert(_ctx(), op)
  assert res_op is not None and res_op[0].extras is not None
  assert res_op[0].extras.thin_film_weight == pytest.approx(0.75)
  assert res_op[0].extras.thin_film_thickness == pytest.approx(0.32)
  assert res_op[0].extras.thin_film_ior == pytest.approx(1.33)


def test_mtlx_138_to_139_utility_nodes_absval_atan2_swizzle_dot(tmp_path: Path) -> None:
  """`mtlx_direct` evaluates MaterialX 1.38 -> 1.39 utility nodes cleanly: `absval`/`abs`,
  `atan2` (`in1/in2` and `iny/inx`), `swizzle` (constant and texture), and `dot`."""
  stage = new_stage(tmp_path)
  tex_path = write_png(tmp_path / "orm.png", np.full((4, 4, 3), 180, np.uint8))

  surf = UsdShade.Shader.Define(stage, "/Looks/M/S")
  surf.CreateIdAttr("ND_open_pbr_surface_surfaceshader")

  # 1. ND_absval_float (1.38) -> base_weight
  abs_node = UsdShade.Shader.Define(stage, "/Looks/M/Abs")
  abs_node.CreateIdAttr("ND_absval_float")
  abs_node.CreateInput("in", Sdf.ValueTypeNames.Float).Set(-0.65)
  dot_node = UsdShade.Shader.Define(stage, "/Looks/M/Dot")
  dot_node.CreateIdAttr("ND_dot_float")
  dot_node.CreateInput("in", Sdf.ValueTypeNames.Float).ConnectToSource(abs_node.CreateOutput("out", Sdf.ValueTypeNames.Float))
  surf.CreateInput("base_weight", Sdf.ValueTypeNames.Float).ConnectToSource(
    dot_node.CreateOutput("out", Sdf.ValueTypeNames.Float)
  )

  # 2. ND_atan2_float (1.38 `in1/in2`) -> specular_weight = atan2(0.5, 1.0)
  at138 = UsdShade.Shader.Define(stage, "/Looks/M/Atan138")
  at138.CreateIdAttr("ND_atan2_float")
  at138.CreateInput("in1", Sdf.ValueTypeNames.Float).Set(0.5)
  at138.CreateInput("in2", Sdf.ValueTypeNames.Float).Set(1.0)
  surf.CreateInput("specular_weight", Sdf.ValueTypeNames.Float).ConnectToSource(
    at138.CreateOutput("out", Sdf.ValueTypeNames.Float)
  )

  # 3. ND_atan2_float (1.39 `iny/inx`) -> coat_weight = atan2(0.25, 1.0)
  at139 = UsdShade.Shader.Define(stage, "/Looks/M/Atan139")
  at139.CreateIdAttr("ND_atan2_float")
  at139.CreateInput("iny", Sdf.ValueTypeNames.Float).Set(0.25)
  at139.CreateInput("inx", Sdf.ValueTypeNames.Float).Set(1.0)
  surf.CreateInput("coat_weight", Sdf.ValueTypeNames.Float).ConnectToSource(
    at139.CreateOutput("out", Sdf.ValueTypeNames.Float)
  )

  # 4. ND_swizzle_color3_color3 on constant ("bg0") -> base_color
  sw_const = UsdShade.Shader.Define(stage, "/Looks/M/SwConst")
  sw_const.CreateIdAttr("ND_swizzle_color3_color3")
  sw_const.CreateInput("in", Sdf.ValueTypeNames.Color3f).Set((0.1, 0.4, 0.9))
  sw_const.CreateInput("channels", Sdf.ValueTypeNames.String).Set("bg0")
  surf.CreateInput("base_color", Sdf.ValueTypeNames.Color3f).ConnectToSource(
    sw_const.CreateOutput("out", Sdf.ValueTypeNames.Color3f)
  )

  # 5. ND_swizzle_color3_float on texture ("g") -> specular_roughness (channel 1)
  img = UsdShade.Shader.Define(stage, "/Looks/M/OrmImg")
  img.CreateIdAttr("ND_image_color3")
  img.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(str(tex_path))
  sw_tex = UsdShade.Shader.Define(stage, "/Looks/M/SwTex")
  sw_tex.CreateIdAttr("ND_swizzle_color3_float")
  sw_tex.CreateInput("in", Sdf.ValueTypeNames.Color3f).ConnectToSource(img.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
  sw_tex.CreateInput("channels", Sdf.ValueTypeNames.String).Set("g")
  surf.CreateInput("specular_roughness", Sdf.ValueTypeNames.Float).ConnectToSource(
    sw_tex.CreateOutput("out", Sdf.ValueTypeNames.Float)
  )

  res = mtlx_direct.convert(_ctx(), surf)
  assert res is not None
  mat, _ = res
  assert mat.base_weight == pytest.approx(0.65, rel=1e-5)
  assert mat.specular_weight == pytest.approx(math.atan2(0.5, 1.0), rel=1e-5)
  assert mat.coat_weight == pytest.approx(math.atan2(0.25, 1.0), rel=1e-5)
  assert mat.base_color == pytest.approx((0.9, 0.4, 0.0), rel=1e-5)
  ref = mat.texture(Slot.SPECULAR_ROUGHNESS)
  assert ref is not None and ref.channel == 1

  # 6. Arbitrary channel permutation ("bgr") cleanly returns None to defer to full MaterialX.
  sw_perm = UsdShade.Shader.Define(stage, "/Looks/M/SwPerm")
  sw_perm.CreateIdAttr("ND_swizzle_color3_color3")
  sw_perm.CreateInput("in", Sdf.ValueTypeNames.Color3f).ConnectToSource(img.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
  sw_perm.CreateInput("channels", Sdf.ValueTypeNames.String).Set("bgr")
  surf.GetInput("base_color").ConnectToSource(sw_perm.CreateOutput("out", Sdf.ValueTypeNames.Color3f))
  assert mtlx_direct.convert(_ctx(), surf) is None
