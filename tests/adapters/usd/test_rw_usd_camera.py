"""USD camera ingestion: Omniverse `OmniLensDistortion*` schemas, honest attribute reporting,
time-sampled exposure and mirrored camera transforms."""

from __future__ import annotations

import numpy as np
import pytest
from rw_helpers import new_stage

pytest.importorskip("pxr")

from pxr import Gf, Sdf, UsdGeom

import raywarp as rw
import raywarp.formats.usd
from raywarp.formats.usd.stage.camera import CAMERA_LENS_META, camera_spec, read_camera


def test_opencv_pinhole_schema_maps_to_camera_spec_and_survives_rayw(tmp_path):
  """`OmniLensDistortionOpenCvPinholeAPI` reads intrinsics, imageSize and all 12 OpenCV
  distortion coefficients into `CameraSpec` and preserves them across `.rayw` save/load."""
  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/World/Cam")
  prim = cam.GetPrim()
  prim.AddAppliedSchema("OmniLensDistortionOpenCvPinholeAPI")
  prefix = "omni:lensdistortion:opencvPinhole:"
  prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("opencvPinhole")
  prim.CreateAttribute(f"{prefix}fx", Sdf.ValueTypeNames.Float).Set(640.0)
  prim.CreateAttribute(f"{prefix}fy", Sdf.ValueTypeNames.Float).Set(642.0)
  prim.CreateAttribute(f"{prefix}cx", Sdf.ValueTypeNames.Float).Set(319.5)
  prim.CreateAttribute(f"{prefix}cy", Sdf.ValueTypeNames.Float).Set(239.5)
  prim.CreateAttribute(f"{prefix}imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(640, 480))
  authored = {
    "k1": -0.1,
    "k2": 0.02,
    "p1": 0.001,
    "p2": -0.002,
    "k3": -0.003,
    "k4": 0.004,
    "k5": -0.005,
    "k6": 0.006,
    "s1": 0.0001,
    "s2": -0.0002,
    "s3": 0.0003,
    "s4": -0.0004,
  }
  for name, val in authored.items():
    prim.CreateAttribute(f"{prefix}{name}", Sdf.ValueTypeNames.Float).Set(val)

  s = rw.formats.usd.read(stage).build()
  assert not s.report.dropped
  assert CAMERA_LENS_META in s.meta

  out = tmp_path / "cam.rayw"
  s.save(out)
  loaded = rw.Scene.load(out)
  spec = camera_spec(loaded, "/World/Cam")
  assert spec.projection == "perspective"
  assert spec.resolution == (640, 480)
  assert spec.sensor_size == (640.0, 480.0)
  assert spec.intrinsics is not None
  np.testing.assert_allclose(spec.intrinsics, (640.0, 642.0, 0.0, 0.0), atol=1e-5)
  assert spec.distortion is not None
  expected = tuple(authored[k] for k in ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4"))
  np.testing.assert_allclose(spec.distortion, expected, atol=1e-6)


def test_opencv_fisheye_and_kannala_brandt_k3_schemas(tmp_path):
  """`OmniLensDistortionOpenCvFisheyeAPI` and `OmniLensDistortionKannalaBrandtK3API` both produce
  fisheye `CameraSpec`s with exact Kannala-Brandt coefficients."""
  stage = new_stage(tmp_path)

  fe = UsdGeom.Camera.Define(stage, "/World/Fisheye").GetPrim()
  fe.AddAppliedSchema("OmniLensDistortionOpenCvFisheyeAPI")
  fe_p = "omni:lensdistortion:opencvFisheye:"
  fe.CreateAttribute(f"{fe_p}fx", Sdf.ValueTypeNames.Float).Set(300.0)
  fe.CreateAttribute(f"{fe_p}fy", Sdf.ValueTypeNames.Float).Set(300.0)
  fe.CreateAttribute(f"{fe_p}cx", Sdf.ValueTypeNames.Float).Set(320.0)
  fe.CreateAttribute(f"{fe_p}cy", Sdf.ValueTypeNames.Float).Set(240.0)
  fe.CreateAttribute(f"{fe_p}imageSize", Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(640, 480))
  for i, val in enumerate((0.05, -0.01, 0.002, -0.0003), start=1):
    fe.CreateAttribute(f"{fe_p}k{i}", Sdf.ValueTypeNames.Float).Set(val)

  kb = UsdGeom.Camera.Define(stage, "/World/KB3").GetPrim()
  kb.AddAppliedSchema("OmniLensDistortionKannalaBrandtK3API")
  kb_p = "omni:lensdistortion:kannalaBrandtK3:"
  kb.CreateAttribute(f"{kb_p}nominalWidth", Sdf.ValueTypeNames.Float).Set(1280.0)
  kb.CreateAttribute(f"{kb_p}nominalHeight", Sdf.ValueTypeNames.Float).Set(720.0)
  kb.CreateAttribute(f"{kb_p}opticalCenter", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(640.0, 360.0))
  kb.CreateAttribute(f"{kb_p}focalLength", Sdf.ValueTypeNames.Float).Set(400.0)
  kb.CreateAttribute(f"{kb_p}k0", Sdf.ValueTypeNames.Float).Set(2.0)
  kb.CreateAttribute(f"{kb_p}k1", Sdf.ValueTypeNames.Float).Set(0.2)
  kb.CreateAttribute(f"{kb_p}k2", Sdf.ValueTypeNames.Float).Set(-0.04)
  kb.CreateAttribute(f"{kb_p}k3", Sdf.ValueTypeNames.Float).Set(0.01)
  kb.CreateAttribute(f"{kb_p}maxFov", Sdf.ValueTypeNames.Float).Set(190.0)

  s = rw.formats.usd.read(stage).build()
  assert not s.report.dropped
  assert s.report.approximated["Camera.omni:lensdistortion:kannalaBrandtK3:maxFov(ignored)"] == 1

  fe_spec = camera_spec(s, "/World/Fisheye")
  assert fe_spec.projection == "fisheye"
  assert fe_spec.resolution == (640, 480)
  assert fe_spec.distortion is not None
  np.testing.assert_allclose(fe_spec.distortion, (0.05, -0.01, 0.002, -0.0003), atol=1e-6)

  kb_spec = camera_spec(s, "/World/KB3")
  assert kb_spec.projection == "fisheye"
  assert kb_spec.resolution == (1280, 720)
  assert kb_spec.intrinsics is not None
  # k0 = 2.0 scales focal length (400 -> 800) and divides higher-order coeffs by k0.
  np.testing.assert_allclose(kb_spec.intrinsics[:2], (800.0, 800.0), atol=1e-5)
  assert kb_spec.distortion is not None
  np.testing.assert_allclose(kb_spec.distortion, (0.1, -0.02, 0.005, 0.0), atol=1e-6)


def test_rad_tan_thin_prism_schema(tmp_path):
  """`OmniLensDistortionRadTanThinPrismAPI` maps 0-based radial/tangential/thin-prism coefficients
  to OpenCV's 12-coefficient distortion vector."""
  stage = new_stage(tmp_path)
  prim = UsdGeom.Camera.Define(stage, "/World/RadTan").GetPrim()
  prim.AddAppliedSchema("OmniLensDistortionRadTanThinPrismAPI")
  prefix = "omni:lensdistortion:radTanThinPrism:"
  prim.CreateAttribute(f"{prefix}nominalWidth", Sdf.ValueTypeNames.Float).Set(800.0)
  prim.CreateAttribute(f"{prefix}nominalHeight", Sdf.ValueTypeNames.Float).Set(600.0)
  prim.CreateAttribute(f"{prefix}opticalCenter", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(400.0, 300.0))
  prim.CreateAttribute(f"{prefix}focalLength", Sdf.ValueTypeNames.Float).Set(500.0)
  for k, v in (
    ("k0", 0.1),
    ("k1", -0.02),
    ("p0", 0.001),
    ("p1", -0.001),
    ("k2", 0.003),
    ("k3", 0.004),
    ("k4", -0.005),
    ("k5", 0.006),
    ("s0", 0.0001),
    ("s1", 0.0002),
    ("s2", 0.0003),
    ("s3", 0.0004),
  ):
    prim.CreateAttribute(f"{prefix}{k}", Sdf.ValueTypeNames.Float).Set(v)

  s = rw.formats.usd.read(stage).build()
  assert not s.report.dropped
  spec = camera_spec(s, "/World/RadTan")
  assert spec.projection == "perspective"
  assert spec.resolution == (800, 600)
  assert spec.distortion is not None
  np.testing.assert_allclose(
    spec.distortion,
    (0.1, -0.02, 0.001, -0.001, 0.003, 0.004, -0.005, 0.006, 0.0001, 0.0002, 0.0003, 0.0004),
    atol=1e-6,
  )


def test_unsupported_camera_and_lens_attributes_are_reported_honestly(tmp_path):
  """`stereoRole`, `shutter:open`, `shutter:close`, `ftheta` and `lut` attributes are reported in
  `LoadReport.dropped` instead of silently ignored."""
  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/World/Cam")
  cam.CreateStereoRoleAttr(UsdGeom.Tokens.left)
  cam.CreateShutterOpenAttr(-0.25)
  cam.CreateShutterCloseAttr(0.25)
  prim = cam.GetPrim()
  prim.CreateAttribute("omni:lensdistortion:model", Sdf.ValueTypeNames.Token).Set("ftheta")
  prim.CreateAttribute("omni:lensdistortion:ftheta:k0", Sdf.ValueTypeNames.Float).Set(0.1)
  prim.CreateAttribute("omni:lensdistortion:lut:rayDirMap", Sdf.ValueTypeNames.Asset).Set("lut.exr")

  s = rw.formats.usd.read(stage).build()
  dropped = s.report.dropped
  for key in (
    "Camera.stereoRole",
    "Camera.shutter:open",
    "Camera.shutter:close",
    "Camera.omni:lensdistortion:model:ftheta",
    "Camera.omni:lensdistortion:ftheta:k0",
    "Camera.omni:lensdistortion:lut:rayDirMap",
  ):
    assert dropped.get(key) == 1, f"missing drop report for {key}: {dropped}"


def test_time_sampled_exposure_is_evaluated_at_read_time(tmp_path):
  """`read_camera` passes `time` to `ComputeLinearExposureScale(time)` so time-sampled exposure
  attributes evaluate at the requested read time."""
  from pxr import Usd

  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/World/Cam")
  cam.CreateExposureAttr().Set(1.0, Usd.TimeCode(0.0))
  cam.CreateExposureAttr().Set(4.0, Usd.TimeCode(10.0))

  s0 = rw.formats.usd.read(stage, adapter=rw.formats.usd.Options(time=0.0)).build()
  s10 = rw.formats.usd.read(stage, adapter=rw.formats.usd.Options(time=10.0)).build()
  assert s0.cameras.exposure[0] == pytest.approx(1.0)
  assert s10.cameras.exposure[0] == pytest.approx(4.0)
  # Direct read_camera check as well.
  spec = read_camera(s10.report, cam.GetPrim(), Usd.TimeCode(10.0))
  assert spec.exposure == pytest.approx(4.0)


def test_mirrored_camera_transform_is_reported_and_right_handed(tmp_path):
  """A mirrored camera transform (det < 0) is reported and corrected to det +1 (preserving -Z view
  and +Y up)."""
  stage = new_stage(tmp_path)
  cam = UsdGeom.Camera.Define(stage, "/World/Mirrored")
  cam.AddScaleOp().Set(Gf.Vec3f(-1.0, 1.0, 1.0))

  s = rw.formats.usd.read(stage).build()
  assert s.report.approximated["Camera.xform.mirrored(image not mirrored)"] == 1
  rot = s.cameras.xform[0, :, :3]
  assert float(np.linalg.det(rot)) == pytest.approx(1.0, abs=1e-5)
  # View axis (-Z) and up axis (+Y) stay unchanged.
  np.testing.assert_allclose(rot[:, 1], [0.0, 1.0, 0.0], atol=1e-5)
  np.testing.assert_allclose(rot[:, 2], [0.0, 0.0, 1.0], atol=1e-5)
