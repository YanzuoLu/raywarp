"""UsdGeom.Camera -> core camera (pinhole intrinsics, clipping, focus; -Z forward, +Y up), plus
Omniverse `OmniLensDistortion*` lens distortion schemas (`OpenCvPinhole`, `OpenCvFisheye`,
`KannalaBrandtK3`, `RadTanThinPrism`).

Focal length and apertures keep their authored units (tenths of a scene unit by convention):
only their ratio matters for a perspective camera. Orthographic apertures and the clipping /
focus distances are converted to metres. A camera prim is read once (`read_camera`) and placed
under each of its instancing transforms (`emit_camera`). Authored values out of UsdGeom's ranges
are replaced and reported, unsupported camera and lens-distortion attributes are reported, and a
camera that cannot be placed is dropped and reported: neither aborts the stage.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping
from typing import Final, Literal, final

import numpy as np
from pxr import Gf, Usd, UsdGeom

from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec
from raywarp.formats.usd.stage import mesh as usd_mesh
from raywarp.formats.usd.util import Matrix4, Time, as_float, floats, valued_attributes
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.types import Camera, Json, Projection
from raywarp.scene.model.xform import orthonormalize

# `Scene.meta` key storing parsed `OmniLensDistortion*` parameters by camera name (in `.rayw`).
CAMERA_LENS_META: Final = "usd.camera_lens"

_LENS_PREFIX: Final = "omni:lensdistortion:"
_LENS_MODEL_ATTR: Final = f"{_LENS_PREFIX}model"
# Standard UsdGeom.Camera / Imageable / Xformable attributes consumed by `read_camera`.
# Excluded so `report_attributes` reports them: `stereoRole`, `shutter:open`, `shutter:close`.
_CAMERA_ATTRS: Final = frozenset({
  "projection",
  "focalLength",
  "horizontalAperture",
  "verticalAperture",
  "horizontalApertureOffset",
  "verticalApertureOffset",
  "clippingRange",
  "clippingPlanes",
  "fStop",
  "focusDistance",
  "exposure",
  "exposure:iso",
  "exposure:time",
  "exposure:fStop",
  "exposure:responsivity",
  "visibility",
  "purpose",
  "proxyPrim",
  "xformOpOrder",
  "kind",
})
# Applied schema name -> `omni:lensdistortion:<key>:` namespace key.
_APPLIED_SCHEMAS: Final = (
  ("OmniLensDistortionOpenCvPinholeAPI", "opencvPinhole"),
  ("OmniLensDistortionOpenCvFisheyeAPI", "opencvFisheye"),
  ("OmniLensDistortionKannalaBrandtK3API", "kannalaBrandtK3"),
  ("OmniLensDistortionRadTanThinPrismAPI", "radTanThinPrism"),
)
_SUPPORTED_MODELS: Final = frozenset({"opencvPinhole", "opencvFisheye", "kannalaBrandtK3", "radTanThinPrism"})
_NO_DISTORTION_MODELS: Final = frozenset({"", "none", "pinhole"})


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class LensDistortion:
  """Parsed Omniverse lens distortion parameters mapped to Raywarp's OpenCV / fisheye models."""

  model: Literal["opencv_pinhole", "opencv_fisheye"]
  fx: float
  fy: float
  cx: float
  cy: float
  resolution: tuple[int, int]
  coefficients: tuple[float, ...]

  def to_camera_spec(
    self,
    *,
    mount: str | None = None,
    znear: float | None = None,
    zfar: float | None = None,
    exposure: float = 0.0,
  ) -> CameraSpec:
    """Converts these lens parameters to a `CameraSpec` with OpenCV intrinsics and distortion."""
    k = ((self.fx, 0.0, self.cx), (0.0, self.fy, self.cy), (0.0, 0.0, 1.0))
    if self.model == "opencv_fisheye":
      return CameraSpec.from_opencv_fisheye(
        k, self.resolution, d=self.coefficients, mount=mount, znear=znear, zfar=zfar, exposure=exposure
      )
    return CameraSpec.from_opencv(
      k, self.resolution, distortion=self.coefficients, mount=mount, znear=znear, zfar=zfar, exposure=exposure
    )

  def to_json(self) -> dict[str, Json]:
    """JSON representation stored under `Scene.meta[CAMERA_LENS_META]`."""
    return {
      "model": self.model,
      "fx": self.fx,
      "fy": self.fy,
      "cx": self.cx,
      "cy": self.cy,
      "resolution": [self.resolution[0], self.resolution[1]],
      "coefficients": [float(c) for c in self.coefficients],
    }

  @staticmethod
  def from_json(data: Mapping[str, Json]) -> LensDistortion:
    """Reconstructs `LensDistortion` from `Scene.meta[CAMERA_LENS_META]`."""
    model = data.get("model")
    if model not in ("opencv_pinhole", "opencv_fisheye"):
      raise ValueError(f"unknown lens distortion model {model!r}")
    res = data.get("resolution")
    coeffs = data.get("coefficients")
    if not isinstance(res, list) or len(res) != 2:
      raise ValueError(f"invalid lens distortion resolution {res!r}")
    raw_w, raw_h = res
    if not isinstance(raw_w, int) or isinstance(raw_w, bool) or not isinstance(raw_h, int) or isinstance(raw_h, bool):
      raise ValueError(f"invalid lens distortion resolution {res!r}")
    if not isinstance(coeffs, list) or not all(isinstance(v, (int, float)) for v in coeffs):
      raise ValueError(f"invalid lens distortion coefficients {coeffs!r}")
    fx, fy, cx, cy = data.get("fx"), data.get("fy"), data.get("cx"), data.get("cy")
    if (
      not isinstance(fx, (int, float))
      or not isinstance(fy, (int, float))
      or not isinstance(cx, (int, float))
      or not isinstance(cy, (int, float))
    ):
      raise ValueError("invalid lens distortion intrinsics")
    return LensDistortion(
      model=model,
      fx=float(fx),
      fy=float(fy),
      cx=float(cx),
      cy=float(cy),
      resolution=(raw_w, raw_h),
      coefficients=tuple(float(v) for v in coeffs if isinstance(v, (int, float))),
    )


@final
@dataclasses.dataclass(frozen=True)
class StageCamera:
  """A camera read once: intrinsics in authored units, distances in local units."""

  orthographic: bool
  focal_length: float
  aperture: tuple[float, float]  # horizontal, vertical
  offset: tuple[float, float]  # horizontal, vertical
  clip: tuple[float, float]  # near, far
  fstop: float
  focus_distance: float
  exposure: float  # stops
  lens: LensDistortion | None = None

  def to_camera_spec(self, *, mount: str | None = None, scale: float = 1.0) -> CameraSpec:
    """Builds a `CameraSpec` from this camera (OpenCV / fisheye distortion when authored)."""
    znear = self.clip[0] * scale
    zfar = self.clip[1] * scale if math.isfinite(self.clip[1]) else 0.0
    if self.lens is not None:
      return self.lens.to_camera_spec(mount=mount, znear=znear, zfar=zfar, exposure=self.exposure)
    if self.orthographic:
      aperture_scale = 0.1 * scale
      return CameraSpec(
        fovy=self.aperture[1] * aperture_scale,
        sensor_size=(self.aperture[0] * aperture_scale, self.aperture[1] * aperture_scale),
        conform="fit",
        projection="orthographic",
        znear=znear,
        zfar=zfar,
        mount=mount,
        exposure=self.exposure,
      )
    f = self.focal_length
    has_offset = self.offset[0] != 0.0 or self.offset[1] != 0.0
    intrinsics = (f, f, self.offset[0], -self.offset[1]) if has_offset else None
    fovy = float(np.degrees(2.0 * np.arctan2(0.5 * self.aperture[1], f)))
    return CameraSpec(
      fovy=fovy,
      intrinsics=intrinsics,
      sensor_size=self.aperture,
      conform="fit",
      projection="perspective",
      znear=znear,
      zfar=zfar,
      mount=mount,
      exposure=self.exposure,
    )


# Authored-value defaults (UsdGeom.Camera's own: tenths of a scene unit, the clipping range in
# scene units) that replace an invalid value.
_FOCAL_LENGTH: Final = 50.0
_APERTURE: Final = (20.955, 15.2908)
_NEAR: Final = 1.0


def _valid(report: LoadReport, prim: Usd.Prim, attr: str, value: float, *, ok: bool, default: float) -> float:
  """`value` when `ok`, else `default`, the replacement reported (`Camera.<attr>.clamped`)."""
  if ok:
    return value
  report.approx(f"Camera.{attr}.clamped", f"{prim.GetPath()}: {value} (read as {default})")
  return default


def _positive(report: LoadReport, prim: Usd.Prim, attr: str, value: float, default: float) -> float:
  """A finite positive value, else `default` (reported)."""
  return _valid(report, prim, attr, value, ok=math.isfinite(value) and value > 0.0, default=default)


def _non_negative(report: LoadReport, prim: Usd.Prim, attr: str, value: float) -> float:
  """A finite value >= 0, else 0 (reported)."""
  return _valid(report, prim, attr, value, ok=math.isfinite(value) and value >= 0.0, default=0.0)


def _finite(report: LoadReport, prim: Usd.Prim, attr: str, value: float) -> float:
  """A finite value, else 0 (reported)."""
  return _valid(report, prim, attr, value, ok=math.isfinite(value), default=0.0)


def _clip(report: LoadReport, prim: Usd.Prim, cam: Gf.Camera) -> tuple[float, float]:
  """(near, far) of the clipping range: near finite and >= 0 (else 1), far beyond it (else
  unbounded), the replacements reported."""
  near = float(cam.clippingRange.min)
  near = _valid(report, prim, "clippingRange.near", near, ok=math.isfinite(near) and near >= 0.0, default=_NEAR)
  far = float(cam.clippingRange.max)
  return near, _valid(report, prim, "clippingRange.far", far, ok=far > near, default=math.inf)


def _exposure(report: LoadReport, prim: Usd.Prim, schema: UsdGeom.Camera, time: Time) -> float:
  """USD's camera exposure at `time` as stops (exposure, exposure:iso / time / fStop /
  responsivity); a non-positive or non-finite linear scale reads as 0 stops (reported)."""
  scale = float(schema.ComputeLinearExposureScale(time))
  if math.isfinite(scale) and scale > 0.0:
    return float(np.log2(scale))
  report.approx("Camera.exposure.clamped", f"{prim.GetPath()}: linear scale {scale} (read as 0 stops)")
  return 0.0


def _focal_length(report: LoadReport, prim: Usd.Prim, cam: Gf.Camera) -> float:
  """The focal length: validated for a perspective camera; an orthographic one does not use it
  (an invalid value becomes the default silently: the core camera still needs one > 0)."""
  value = float(cam.focalLength)
  if cam.projection == Gf.Camera.Orthographic:
    return value if math.isfinite(value) and value > 0.0 else _FOCAL_LENGTH
  return _positive(report, prim, "focalLength", value, _FOCAL_LENGTH)


def _attr_value(prim: Usd.Prim, name: str, time: Time) -> object:
  """Authored value of `name` on `prim` at `time`, or None when unauthored."""
  attr = prim.GetAttribute(name)
  if attr and attr.HasAuthoredValue():
    return attr.Get(time)
  return None


def _detect_lens_model(prim: Usd.Prim, time: Time, report: LoadReport) -> tuple[str | None, set[str]]:
  """Identifies the Omniverse lens distortion model on `prim`, returning `(model_key, consumed)`."""
  consumed: set[str] = set()
  raw_model = _attr_value(prim, _LENS_MODEL_ATTR, time)
  if raw_model is not None:
    model = str(raw_model)
    if model in _NO_DISTORTION_MODELS:
      consumed.add(_LENS_MODEL_ATTR)
      return None, consumed
    if model in _SUPPORTED_MODELS:
      consumed.add(_LENS_MODEL_ATTR)
      return model, consumed
    report.drop(f"Camera.omni:lensdistortion:model:{model}", prim)
    consumed.add(_LENS_MODEL_ATTR)
    return None, consumed
  applied = set(prim.GetAppliedSchemas())
  for api_name, key in _APPLIED_SCHEMAS:
    if api_name in applied:
      return key, consumed
  names = {a.GetName() for a in valued_attributes(prim)}
  for _, key in _APPLIED_SCHEMAS:
    prefix = f"{_LENS_PREFIX}{key}:"
    if any(n.startswith(prefix) for n in names):
      return key, consumed
  return None, consumed


def _read_image_size(prim: Usd.Prim, prefix: str, time: Time, consumed: set[str]) -> tuple[int, int] | None:
  """Reads `(width, height)` from `imageSize` or `(nominalWidth, nominalHeight)` under `prefix`."""
  size_val = _attr_value(prim, f"{prefix}imageSize", time)
  if size_val is not None:
    consumed.add(f"{prefix}imageSize")
    pair = floats(size_val)
    if len(pair) >= 2 and all(math.isfinite(v) for v in pair[:2]):
      w, h = round(pair[0]), round(pair[1])
      return (w, h) if w >= 1 and h >= 1 else None
    return None
  nw = _attr_value(prim, f"{prefix}nominalWidth", time)
  nh = _attr_value(prim, f"{prefix}nominalHeight", time)
  if nw is not None:
    consumed.add(f"{prefix}nominalWidth")
  if nh is not None:
    consumed.add(f"{prefix}nominalHeight")
  if nw is None or nh is None:
    return None
  wf, hf = as_float(nw), as_float(nh)
  if not (math.isfinite(wf) and math.isfinite(hf)):
    return None
  w, h = round(wf), round(hf)
  return (w, h) if w >= 1 and h >= 1 else None


def _read_focal_xy(prim: Usd.Prim, prefix: str, time: Time, consumed: set[str]) -> tuple[float, float] | None:
  """Reads `(fx, fy)` from `fx`/`fy` or `focalLength` under `prefix`."""
  fx_val = _attr_value(prim, f"{prefix}fx", time)
  fy_val = _attr_value(prim, f"{prefix}fy", time)
  fl_val = _attr_value(prim, f"{prefix}focalLength", time)
  for suffix, val in (("fx", fx_val), ("fy", fy_val), ("focalLength", fl_val)):
    if val is not None:
      consumed.add(f"{prefix}{suffix}")
  if fx_val is not None or fy_val is not None:
    fx = as_float(fx_val) if fx_val is not None else as_float(fy_val)
    fy = as_float(fy_val) if fy_val is not None else fx
  elif fl_val is not None:
    fl_pair = floats(fl_val)
    fx, fy = fl_pair[0], fl_pair[1] if len(fl_pair) >= 2 else fl_pair[0]
  else:
    return None
  return (fx, fy) if math.isfinite(fx) and math.isfinite(fy) and fx > 0.0 and fy > 0.0 else None


def _read_principal_point(
  prim: Usd.Prim, prefix: str, time: Time, consumed: set[str], size: tuple[int, int]
) -> tuple[float, float] | None:
  """Reads `(cx, cy)` from `cx`/`cy` or `opticalCenter` (defaults to image centre)."""
  cx_val = _attr_value(prim, f"{prefix}cx", time)
  cy_val = _attr_value(prim, f"{prefix}cy", time)
  oc_val = _attr_value(prim, f"{prefix}opticalCenter", time)
  for suffix, val in (("cx", cx_val), ("cy", cy_val), ("opticalCenter", oc_val)):
    if val is not None:
      consumed.add(f"{prefix}{suffix}")
  if cx_val is not None or cy_val is not None:
    cx = as_float(cx_val) if cx_val is not None else 0.5 * size[0]
    cy = as_float(cy_val) if cy_val is not None else 0.5 * size[1]
  elif oc_val is not None:
    oc = floats(oc_val)
    if len(oc) < 2:
      return None
    cx, cy = oc[0], oc[1]
  else:
    cx, cy = 0.5 * size[0], 0.5 * size[1]
  return (cx, cy) if math.isfinite(cx) and math.isfinite(cy) else None


def _read_intrinsics(
  prim: Usd.Prim, prefix: str, time: Time, consumed: set[str]
) -> tuple[float, float, float, float, tuple[int, int]] | None:
  """Reads `(fx, fy, cx, cy, (width, height))` from either OpenCV (`fx/fy/cx/cy/imageSize`) or
  Omniverse (`focalLength/opticalCenter/nominalWidth/nominalHeight`) attributes under `prefix`."""
  size = _read_image_size(prim, prefix, time, consumed)
  if size is None:
    return None
  focal = _read_focal_xy(prim, prefix, time, consumed)
  if focal is None:
    return None
  center = _read_principal_point(prim, prefix, time, consumed, size)
  if center is None:
    return None
  return focal[0], focal[1], center[0], center[1], size


def _read_coeff(prim: Usd.Prim, prefix: str, name: str, time: Time, consumed: set[str], default: float = 0.0) -> float:
  """Reads a scalar distortion coefficient under `prefix`, marking it consumed when authored."""
  full = f"{prefix}{name}"
  val = _attr_value(prim, full, time)
  if val is None:
    return default
  consumed.add(full)
  return as_float(val)


def _read_max_fov(prim: Usd.Prim, prefix: str, key: str, time: Time, consumed: set[str], report: LoadReport) -> None:
  """Consumes an optional `maxFov` attribute, reporting when it clips below 360 deg."""
  full = f"{prefix}maxFov"
  val = _attr_value(prim, full, time)
  if val is None:
    return
  consumed.add(full)
  fov = as_float(val)
  if math.isfinite(fov) and 0.0 < fov < 360.0:
    report.approx(f"Camera.omni:lensdistortion:{key}:maxFov(ignored)", prim)


def _read_lens_distortion(report: LoadReport, prim: Usd.Prim, time: Time) -> tuple[LensDistortion | None, set[str]]:
  """Reads supported Omniverse `OmniLensDistortion*` schemas from `prim`."""
  key, consumed = _detect_lens_model(prim, time, report)
  if key is None:
    return None, consumed
  prefix = f"{_LENS_PREFIX}{key}:"
  intrinsics = _read_intrinsics(prim, prefix, time, consumed)
  if intrinsics is None:
    report.drop(f"Camera.omni:lensdistortion:{key}.invalid", prim)
    return None, consumed
  fx, fy, cx, cy, resolution = intrinsics

  if key == "opencvPinhole":
    names = ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")
    coeffs = tuple(_read_coeff(prim, prefix, n, time, consumed) for n in names)
    if not all(math.isfinite(c) for c in coeffs):
      report.drop(f"Camera.omni:lensdistortion:{key}.invalid", prim)
      return None, consumed
    return LensDistortion(
      model="opencv_pinhole", fx=fx, fy=fy, cx=cx, cy=cy, resolution=resolution, coefficients=coeffs
    ), consumed

  if key == "radTanThinPrism":
    _read_max_fov(prim, prefix, key, time, consumed, report)
    # Omniverse RadTanThinPrismAPI uses 0-based (k0..k5, p0..p1, s0..s3); also accept 1-based.
    zero_based = any(_attr_value(prim, f"{prefix}{n}", time) is not None for n in ("k0", "p0", "s0"))
    names = (
      ("k0", "k1", "p0", "p1", "k2", "k3", "k4", "k5", "s0", "s1", "s2", "s3")
      if zero_based
      else ("k1", "k2", "p1", "p2", "k3", "k4", "k5", "k6", "s1", "s2", "s3", "s4")
    )
    coeffs = tuple(_read_coeff(prim, prefix, n, time, consumed) for n in names)
    if not all(math.isfinite(c) for c in coeffs):
      report.drop(f"Camera.omni:lensdistortion:{key}.invalid", prim)
      return None, consumed
    return LensDistortion(
      model="opencv_pinhole", fx=fx, fy=fy, cx=cx, cy=cy, resolution=resolution, coefficients=coeffs
    ), consumed

  if key == "opencvFisheye":
    coeffs = tuple(_read_coeff(prim, prefix, n, time, consumed) for n in ("k1", "k2", "k3", "k4"))
    if not all(math.isfinite(c) for c in coeffs):
      report.drop(f"Camera.omni:lensdistortion:{key}.invalid", prim)
      return None, consumed
    return LensDistortion(
      model="opencv_fisheye", fx=fx, fy=fy, cx=cx, cy=cy, resolution=resolution, coefficients=coeffs
    ), consumed

  # kannalaBrandtK3: r(theta) = k0*theta + k1*theta^3 + k2*theta^5 + k3*theta^7, or 1-based k1..k4.
  _read_max_fov(prim, prefix, key, time, consumed, report)
  has_k0 = _attr_value(prim, f"{prefix}k0", time) is not None
  has_k4 = _attr_value(prim, f"{prefix}k4", time) is not None
  if has_k4 and not has_k0:
    coeffs = tuple(_read_coeff(prim, prefix, n, time, consumed) for n in ("k1", "k2", "k3", "k4"))
    if not all(math.isfinite(c) for c in coeffs):
      report.drop(f"Camera.omni:lensdistortion:{key}.invalid", prim)
      return None, consumed
    return LensDistortion(
      model="opencv_fisheye", fx=fx, fy=fy, cx=cx, cy=cy, resolution=resolution, coefficients=coeffs
    ), consumed
  k0 = _read_coeff(prim, prefix, "k0", time, consumed, default=1.0)
  k1 = _read_coeff(prim, prefix, "k1", time, consumed)
  k2 = _read_coeff(prim, prefix, "k2", time, consumed)
  k3 = _read_coeff(prim, prefix, "k3", time, consumed)
  if not (all(math.isfinite(c) for c in (k0, k1, k2, k3)) and k0 > 0.0):
    report.drop(f"Camera.omni:lensdistortion:{key}.invalid", prim)
    return None, consumed
  return LensDistortion(
    model="opencv_fisheye",
    fx=fx * k0,
    fy=fy * k0,
    cx=cx,
    cy=cy,
    resolution=resolution,
    coefficients=(k1 / k0, k2 / k0, k3 / k0, 0.0),
  ), consumed


def _report_unconsumed_lens_attrs(prim: Usd.Prim, consumed: set[str], report: LoadReport) -> None:
  """Reports authored `omni:lensdistortion:*` attributes not consumed by a supported schema
  (`report_attributes` ignores the `omni:` prefix globally)."""
  for attr in valued_attributes(prim):
    name = attr.GetName()
    if name.startswith(_LENS_PREFIX) and name not in consumed:
      report.drop(f"Camera.{name}", prim)


def read_camera(report: LoadReport, prim: Usd.Prim, time: Time) -> StageCamera:
  """The camera of a UsdGeom.Camera prim (unsupported inputs reported once).

  Authored nonsense does not abort the stage: an invalid value (UsdGeom's ranges: focal length
  and apertures > 0, fStop and focusDistance >= 0, 0 <= near < far, all finite) is replaced by
  its default and reported (`Camera.<attr>.clamped`; the focal length of an orthographic camera
  is unused, not validated). A negative fStop is "no depth of field", as fStop 0 (UsdGeom: fStop
  <= 0 disables it), and is still reported.
  """
  schema = UsdGeom.Camera(prim)
  cam = schema.GetCamera(time)
  fstop = _non_negative(report, prim, "fStop", float(cam.fStop))
  if fstop > 0.0:
    report.approx("Camera.fStop(pinhole)", prim)
  if schema.GetClippingPlanesAttr().HasAuthoredValue() and len(cam.clippingPlanes):
    report.drop("Camera.clippingPlanes", prim)
  lens, consumed_lens = _read_lens_distortion(report, prim, time)
  usd_mesh.report_attributes(prim, set(_CAMERA_ATTRS) | consumed_lens, report)
  _report_unconsumed_lens_attrs(prim, consumed_lens, report)
  return StageCamera(
    orthographic=cam.projection == Gf.Camera.Orthographic,
    focal_length=_focal_length(report, prim, cam),
    aperture=(
      _positive(report, prim, "horizontalAperture", float(cam.horizontalAperture), _APERTURE[0]),
      _positive(report, prim, "verticalAperture", float(cam.verticalAperture), _APERTURE[1]),
    ),
    offset=(
      _finite(report, prim, "horizontalApertureOffset", float(cam.horizontalApertureOffset)),
      _finite(report, prim, "verticalApertureOffset", float(cam.verticalApertureOffset)),
    ),
    clip=_clip(report, prim, cam),
    fstop=fstop,
    focus_distance=_non_negative(report, prim, "focusDistance", float(cam.focusDistance)),
    exposure=_exposure(report, prim, schema, time),
    lens=lens,
  )


def _core_camera(report: LoadReport, spec: StageCamera, world: Matrix4, name: str) -> Camera:
  """The core camera of `spec` at `world` (4, 4), which includes the stage's metersPerUnit scale.

  Raises:
    ValueError: for a non-finite `world` (numpy's LinAlgError).
  """
  xform, scales = orthonormalize(world)
  if float(np.linalg.det(xform[:, :3])) < 0.0:
    report.approx("Camera.xform.mirrored(image not mirrored)", name)
    xform[:, 0] *= -1.0
  scale = float(np.cbrt(np.prod(scales))) or 1.0
  # Orthographic apertures are tenths of a scene unit; perspective ones only form a ratio.
  aperture_scale = 0.1 * scale if spec.orthographic else 1.0
  return Camera(
    xform=xform.astype(np.float32),
    projection=Projection.ORTHOGRAPHIC if spec.orthographic else Projection.PERSPECTIVE,
    focal_length=spec.focal_length,
    horizontal_aperture=spec.aperture[0] * aperture_scale,
    vertical_aperture=spec.aperture[1] * aperture_scale,
    horizontal_offset=spec.offset[0] * aperture_scale,
    vertical_offset=spec.offset[1] * aperture_scale,
    near=spec.clip[0] * scale,
    far=spec.clip[1] * scale if math.isfinite(spec.clip[1]) else 0.0,  # 0: unbounded
    fstop=spec.fstop,
    focus_distance=spec.focus_distance * scale,
    exposure=spec.exposure,
  )


def emit_camera(builder: SceneBuilder, report: LoadReport, spec: StageCamera, world: Matrix4, name: str) -> None:
  """Adds camera `name` at `world` (4, 4); a camera that cannot be placed or that the builder
  rejects (a non-finite transform, a degenerate scale, ...) is dropped and reported
  (`camera.invalid`): the stage still loads."""
  try:
    core = _core_camera(report, spec, world, name)
    builder.add_camera(name, core)
  except ValueError as e:  # numpy's LinAlgError is a ValueError
    report.drop("camera.invalid", f"{name}: {e}")
    return
  if spec.lens is not None:
    existing = builder.meta.get(CAMERA_LENS_META)
    lenses: dict[str, Json] = dict(existing) if isinstance(existing, dict) else {}
    lenses[name] = spec.lens.to_json()
    builder.meta[CAMERA_LENS_META] = lenses
  report.count("cameras")


def camera_spec(scene: Scene, name: str) -> CameraSpec:
  """Builds a `CameraSpec` for USD camera `name` in `scene`, applying any parsed
  `OmniLensDistortion*` parameters preserved in `scene.meta[CAMERA_LENS_META]`."""
  cam = scene.camera(name)
  raw_lenses = scene.meta.get(CAMERA_LENS_META)
  if isinstance(raw_lenses, dict):
    entry = raw_lenses.get(name)
    if isinstance(entry, dict):
      return LensDistortion.from_json(entry).to_camera_spec(
        mount=name, znear=float(cam.near), zfar=float(cam.far), exposure=float(cam.exposure)
      )
  ortho = cam.projection == int(Projection.ORTHOGRAPHIC)
  has_offset = cam.horizontal_offset != 0.0 or cam.vertical_offset != 0.0
  intrinsics = (
    (float(cam.focal_length), float(cam.focal_length), float(cam.horizontal_offset), -float(cam.vertical_offset))
    if has_offset and not ortho
    else None
  )
  return CameraSpec(
    fovy=float(cam.vertical_aperture) if ortho else cam.fovy,
    intrinsics=intrinsics,
    sensor_size=(float(cam.horizontal_aperture), float(cam.vertical_aperture)),
    conform="fit",
    projection="orthographic" if ortho else "perspective",
    znear=float(cam.near),
    zfar=float(cam.far),
    mount=name,
    exposure=float(cam.exposure),
  )
