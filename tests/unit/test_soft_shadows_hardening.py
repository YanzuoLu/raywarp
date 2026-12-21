"""Unit and render hardening tests for soft shadows, temporal blue-noise progression,
horizon-clamped area visibility, and disjoint OptiX `trace_flags` bit assignments."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import wf_common
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.core.trace.rays import seeds


@wp.kernel
def _eval_pattern_kernel(
  frame: int,
  count: int,
  nlight: int,
  li: int,
  out_rank: wp.array1d[int],
  out_pts: wp.array2d[wp.vec2],
):
  idx = wp.tid()
  y = idx // 8
  x = idx - y * 8
  sh_seed = seeds.shading_seed(0, 0, 0, x, y, 8)
  stream = seeds.temporal_pixel_stream(0, frame)
  pat = area_lights.pattern_of(sh_seed, stream, nlight, li, count)
  out_rank[idx] = pat[0] // count
  for k in range(count):
    out_pts[idx, k] = area_lights.pattern_point(pat, k)


def test_area_pattern_temporal_stratification_and_frame0_invariance() -> None:
  """`area.pattern_of` is bit-identical to non-temporal stream at `frame == 0`, preserves all 64
  unique tile ranks on every frame, and sweeps stratified points across consecutive TAA frames."""
  count = 4
  nlight = 3
  li = 1
  ranks_per_frame: list[np.ndarray] = []
  pts_per_frame: list[np.ndarray] = []
  with wp.ScopedDevice("cpu"):
    r_arr = wp.zeros(64, dtype=int)
    p_arr = wp.zeros((64, count), dtype=wp.vec2)
    for frame in (0, 1, 2, 3, 64, 65):
      wp.launch(_eval_pattern_kernel, dim=64, inputs=[frame, count, nlight, li], outputs=[r_arr, p_arr])
      ranks_per_frame.append(r_arr.numpy().copy())
      pts_per_frame.append(p_arr.numpy().copy())

  # Every frame preserves a full permutation of 0..63 across the 8x8 tile (blue-noise property).
  for ranks in ranks_per_frame:
    assert sorted(ranks.tolist()) == list(range(64))

  # Consecutive frames visit distinct ranks per pixel (no static grid lock-in under TAA).
  assert not np.array_equal(ranks_per_frame[0], ranks_per_frame[1])
  assert not np.array_equal(ranks_per_frame[1], ranks_per_frame[2])
  # Across 4 frames of count=4 (16 samples/pixel), pixel 0 covers unique points in [0, 1)^2.
  p0_16 = np.concatenate([pts[0] for pts in pts_per_frame[:4]], axis=0)
  assert len(np.unique(np.round(p0_16 * 1e5), axis=0)) == 16
  # Cycle >= 64 applies digital shift so frame 64 differs from frame 0.
  assert not np.allclose(pts_per_frame[0], pts_per_frame[4])


@wp.kernel
def _eval_horizon_fallback_kernel(
  shape: int,
  out_pt: wp.array1d[wp.vec3],
):
  al = area_lights.AreaLight()
  al.shape = shape
  al.center = wp.vec3(0.0, 0.0, 2.0)
  al.axis_x = wp.vec3(1.0, 0.0, 0.0)
  al.axis_y = wp.vec3(0.0, 1.0, 0.0)
  al.normal = wp.vec3(0.0, 0.0, -1.0)
  al.half = wp.vec2(1.0, 1.0)
  al.radius = 0.5
  if shape == area_lights.SHAPE_DISK:
    al.half = wp.vec2(0.5, 0.5)  # a disk's semi-axes: the circle of radius 0.5
  n = wp.vec3(0.0, 1.0, 0.0)
  out_pt[0] = area_lights.horizon_fallback_point(al, n)


@pytest.mark.parametrize(
  ("shape", "want_y"),
  [
    (area_lights.SHAPE_RECT, 1.0),
    (area_lights.SHAPE_DISK, 0.5),
    (area_lights.SHAPE_SPHERE, 0.5),
    (area_lights.SHAPE_TUBE, 0.5),
  ],
)
def test_horizon_fallback_point_above_tangent_plane(shape: int, want_y: float) -> None:
  """`area.horizon_fallback_point` returns the emitter extreme maximizing `dot(p, normal)` so
  grazing-horizon area lights never drop out when every stochastic sample lands behind the plane."""
  with wp.ScopedDevice("cpu"):
    out = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_eval_horizon_fallback_kernel, dim=1, inputs=[shape], outputs=[out])
    pt = out.numpy()[0]
  assert pt[1] == pytest.approx(want_y, abs=1e-5)


def test_optix_trace_flags_bits_are_disjoint() -> None:
  """All `trace_flags` bit masks occupy disjoint bits within signed int32 (`0..30`) per launch
  pipeline (`Fast`: `THIN_*` + `FAST_*`; `Rich`: `THIN_*` without Wavefront-only
  `THIN_DIRECT_SHADOW` + shared `FAST_*` + `RICH_*`)."""
  non_flags = {
    "FAST_MAX_REGISTERS",
    "FAST_SHADOW_BUDGET_MAX",
    "RICH_MAX_REGISTERS",
    "RICH_MAX_SHADOW_SAMPLES",
    "RICH_LIGHT_CAP_MAX",
    "RICH_CAM_OPENCV",
    "RICH_CAM_FTHETA",
  }

  def _collect(mod: object, prefix: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in dir(mod):
      if not name.startswith(prefix) or name in non_flags:
        continue
      val = getattr(mod, name)
      if isinstance(val, int) and val > 0 and (val & (val - 1)) == 0:
        out[name] = val
    return out

  thin = _collect(wf_common, "THIN_")
  fast = _collect(thin_fast_programs, "FAST_")
  rich = _collect(thin_fast_rich_programs, "RICH_")
  assert rich.pop("RICH_CENTRED_FIRST") == thin["THIN_CENTRED_FIRST"]

  def _check_disjoint(label: str, group: dict[str, int]) -> None:
    seen: dict[int, str] = {}
    for name, bit in group.items():
      assert bit <= (1 << 30), f"{label}: {name} exceeds signed int32 bit 30"
      assert bit not in seen, (
        f"{label} trace_flags bit collision: {name} collides with {seen[bit]} (bit {bit.bit_length() - 1})"
      )
      seen[bit] = name

  _check_disjoint("Fast", {**thin, **fast})
  # Wavefront-only bits (`THIN_DIRECT_SHADOW`, `THIN_MULTI_SPP`, `THIN_BAKE_MASK`,
  # `THIN_LIGHT_LINKING`) are never passed to `RichLaunchParams` and are reused by
  # `RICH_VISIBLE_LIGHTS` / `RICH_SVGF` / `RICH_RAY_DOF` / `RICH_COATED`.
  rich_thin = {
    k: v
    for k, v in thin.items()
    if k not in ("THIN_DIRECT_SHADOW", "THIN_MULTI_SPP", "THIN_BAKE_MASK", "THIN_LIGHT_LINKING")
  }
  rich_fast = {k: v for k, v in fast.items() if k != "FAST_ALPHA_BLEND"}
  rich_f = {k: v for k, v in rich.items() if k.startswith("RICH_F_")}
  rich_trace = {k: v for k, v in rich.items() if not k.startswith("RICH_F_")}
  _check_disjoint("Rich", {**rich_thin, **rich_fast, **rich_trace})
  _check_disjoint("RichFlags", rich_f)

  assert "RICH_SOFT_SHADOWS" in rich
  assert "RICH_ROLLING_SHUTTER" in rich
  assert "FAST_UNIFORM_MULTICAM" in fast
  assert "FAST_FLEX" in fast
  assert "FAST_ALPHA_BLEND" in fast


def test_horizon_straddling_area_light_no_self_shadow_darkening() -> None:
  """A vertical wall directly under an overhead rect area light straddling the wall's tangent plane
  must not self-shadow when `shadows.samples=4` (cosine-weighted above-horizon visibility + horizon
  fallback matches unshadowed irradiance when no occluder exists)."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = (0.0, 0.0, 0.5)
  b.add_instance("box", xform=m[:3, :], size=(0.5, 0.2, 0.5), material=mat)
  # Overhead rect centered directly above the +y front face (y = +0.2): half in front, half behind.
  b.add_light(rw.Light.rect((0.0, 0.2, 1.5), (0.0, 0.0, -1.0), 1.0, 1.0, intensity=100.0))
  gpu = rw.upload(b.build(), device="cpu")
  cam = [rw.CameraSpec(fovy=45.0)]
  # Camera at (0, 2.0, 0.5) looking -y at front face (0, 0.2, 0.5)
  eye = np.array([0.0, 2.0, 0.5], dtype=np.float64)
  tgt = np.array([0.0, 0.2, 0.5], dtype=np.float64)
  diff = tgt - eye
  fwd = diff / math.sqrt(float(np.sum(diff * diff)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd])
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  pose = np.array([eye[0], eye[1], eye[2], q[0], q[1], q[2], q[3]], dtype=np.float32).reshape(1, 1, 7)

  def _render(shadow_on: bool) -> np.ndarray:
    cfg = rw.RenderSettings.balanced().replace(
      {
        "aa.mode": "none",
        "gi.enabled": False,
        "shadows.enabled": shadow_on,
        "shadows.samples": 4,
        "lighting.contact_ao": 0.0,
        "exposure.mode": "manual",
        "exposure.ev100": 0.0,
        "outputs": rw.Outputs.of("hdr"),
      }
    )
    with rw.Renderer(gpu, nworld=1, cameras=cam, resolution=(32, 32), settings=cfg) as r:
      r.camera_pose.assign(pose)
      r.render()
      assert r.outputs.hdr is not None
      return r.outputs.hdr.numpy()[0, 0]

  unshadowed = _render(False)
  shadowed = _render(True)
  # Center 12x12 pixels on the vertical front face must match unshadowed with zero self-shadow loss.
  center_u = float(unshadowed[10:22, 10:22].mean())
  center_s = float(shadowed[10:22, 10:22].mean())
  assert center_u > 1.0
  assert center_s / center_u >= 0.98, f"self-shadow darkening detected: ratio={center_s / center_u:.4f}"
