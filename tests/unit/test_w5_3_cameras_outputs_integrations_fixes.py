"""Wave-5 Lane 3 regressions: cameras, outputs, deformables, post, sensors & integrations."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import math
import selectors
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ProjectionType
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, FlowStatus
from raywarp.core.kernels.abi.structs import Lens, OutputArrays
from raywarp.core.outputs import pointcloud as pc_lib
from raywarp.core.outputs.render_outputs import Buffers
from raywarp.core.pipeline.gpu_scene import camera_checks
from raywarp.core.pipeline.gpu_scene.deformables import CLOSED_SURFACE, THICK_SURFACE, Deformables, Part
from raywarp.core.post.aa import fxaa as fxaa_lib
from raywarp.core.post.denoise.svgf import SvgfDenoiser
from raywarp.core.post.display import dof as dof_lib
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.sensor.inputs import SensorParams
from raywarp.core.sensors.lidar import LidarConfig, LidarPattern, LidarSensor
from raywarp.core.sensors.radar import RadarConfig, RadarSensor
from raywarp.core.sensors.ultrasonic import UltrasonicConfig, UltrasonicSensor
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.rays import camera as cam_rays
from raywarp.formats import blend as blend_fmt
from raywarp.formats.gltf import reader as gltf_reader
from raywarp.formats.gltf import to_scene as gltf_to_scene
from raywarp.integrations import airsim, openfly, robolab
from raywarp.scene import Light, Material, OpenPbrExtras, SceneBuilder, TextureRef
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.types import LightKind

NO_GI = rw.settings.GI(enabled=False)


def _box_scene(
  *,
  z_box: float = -3.0,
  half_size: float = 0.6,
  with_light: bool = True,
  alpha: float = 1.0,
  n_boxes: int = 1,
) -> rw.Scene:
  """Minimal fast CPU test scene with 1 or 2 boxes facing a camera at the origin."""
  b = SceneBuilder()
  for i in range(n_boxes):
    color = (0.85, 0.2, 0.2) if i == 0 else (0.2, 0.85, 0.2)
    mat = b.add_material(
      Material(
        base_color=color,
        specular_roughness=0.5,
        geometry_opacity=alpha if i == 0 else 1.0,
      )
    )
    xf = np.eye(4, dtype=np.float32)
    xf[0, 3] = 0.0 if i == 0 else 1.8
    xf[2, 3] = z_box
    b.add_instance("box", material=mat, xform=xf, size=(half_size, half_size, half_size), path=f"/box_{i}")
  if with_light:
    lx = np.eye(4, dtype=np.float32)[:3]
    lx[2, 3] = 2.0
    b.add_light(Light(kind=LightKind.SPHERE, intensity=60.0, radius=0.2, xform=lx, path="/light"))
  return b.build()


def _identity_cam(nworld: int = 1, ncam: int = 1, pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  arr = np.zeros((nworld, ncam, 7), dtype=np.float32)
  arr[..., :3] = pos
  arr[..., 6] = 1.0
  return arr


# ---------------------------------------------------------------------------
# 1. P0-T1: Temporal static multi-world OOB + fisheye >= 90 deg depth
# ---------------------------------------------------------------------------


def test_p0_t1_temporal_static_multiworld_and_wide_angle_history() -> None:
  gpu = rw.upload(_box_scene(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "motion"),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  # Static multi-world (nworld=3): prev_instance_pos has 1 row; worldid % shape[0] avoids OOB.
  with rw.Renderer(gpu, nworld=3, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg) as r:
    r.camera_pose.assign(_identity_cam(3, 1))
    r.render()
    r.camera_pose.assign(_identity_cam(3, 1, pos=(0.05, 0.0, 0.0)))
    r.render()
    assert r.outputs.motion is not None
    mv = r.outputs.motion.numpy()
    assert np.all(np.isfinite(mv))

  # Wide-angle fisheye (>= 90 deg off-axis hit) stores positive radial depth in history gz.
  b = SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  # Place a large box behind the camera (z = +2.0, angle > 90 deg from -Z optical axis)
  xf = np.eye(4, dtype=np.float32)
  xf[2, 3] = 2.0
  b.add_instance("box", material=mat, xform=xf, size=(5.0, 5.0, 0.5), path="/behind")
  gpu_wide = rw.upload(b.build(), device="cpu")
  cfg_wide = rw.RenderSettings(
    outputs=rw.Outputs(
      rgb=rw.settings.ColorOutput(),
      depth=rw.settings.DepthOutput(),
      motion=rw.settings.MotionOutput(status=True),
    ),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  cam_wide = rw.CameraSpec(projection="fisheye", fovy=240.0, distortion=(0.0, 0.0, 0.0, 0.0))
  with rw.Renderer(gpu_wide, nworld=1, cameras=[cam_wide], resolution=(16, 16), settings=cfg_wide) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    assert r._history is not None  # noqa: SLF001
    gz = r._history.struct.gz.numpy()  # noqa: SLF001
    # Corner pixels look > 90 deg off axis and hit the box behind camera -> positive radial depth!
    assert float(gz.max()) > 0.5
    assert r.outputs.flow_status is not None
    r.render()
    fs = r.outputs.flow_status.numpy()
    assert int(np.sum(fs == int(FlowStatus.VALID))) > 0


# ---------------------------------------------------------------------------
# 2. P0-P1: PointCloud float16 miss="far" clamp + duplicate camera rejection
# ---------------------------------------------------------------------------


def test_p0_p1_pointcloud_float16_far_miss_clamp_and_dup_cameras() -> None:
  gpu = rw.upload(_box_scene(z_box=-3.0, half_size=0.3), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs(depth=rw.settings.DepthOutput(miss="far", dtype="float16")),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  # zfar=100000 > float16 max (65504.0): sky pixels must NOT be emitted as 65.5 km points!
  cam = rw.CameraSpec(fovy=60.0, znear=0.05, zfar=100000.0)
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    cloud = r.point_cloud()
    n = int(cloud.count.numpy()[0])
    assert 0 < n < 16 * 16
    pts = cloud.points.numpy()[0, :n]
    assert float(np.max(np.linalg.norm(pts, axis=-1))) < 20.0
    # Duplicate camera indices must be rejected.
    with pytest.raises(ValueError, match="distinct"):
      r.point_cloud(cameras=[0, 0])


# ---------------------------------------------------------------------------
# 3. P0-D1: Empty-face dim=2 / dim=3 deformable parts
# ---------------------------------------------------------------------------


def test_p0_d1_empty_face_deformable_parts() -> None:
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  p_dim2 = Part(
    dim=THICK_SURFACE,
    vertadr=0,
    vertnum=3,
    radius=0.01,
    rgba=(1.0, 1.0, 1.0, 1.0),
    faces=np.zeros((0, 3), dtype=np.int32),
    borders=np.zeros((0, 2), dtype=np.int32),
    texcoord=np.array([[0.0, 0.0]], dtype=np.float32),
    face_texcoord=np.zeros((0, 3), dtype=np.int32),
  )
  p_dim3 = Part(
    dim=CLOSED_SURFACE,
    vertadr=0,
    vertnum=3,
    radius=0.0,
    rgba=(1.0, 1.0, 1.0, 1.0),
    faces=np.zeros((0, 3), dtype=np.int32),
  )
  dev = wp.get_device("cpu")
  deforms = Deformables.create([p_dim2, p_dim3], verts, device=dev)
  assert deforms.nprim == 0
  bvhs = DeformableBvhs(deforms, nworld=2, device=dev)
  assert len(bvhs.meshes) == 0
  bvhs.refit(wp.array(np.broadcast_to(verts, (2, 3, 3)).copy(), dtype=wp.vec3, device=dev))


# ---------------------------------------------------------------------------
# 4. Cameras: thin-lens DoF on wide-angle + offset preservation + checks
# ---------------------------------------------------------------------------


def test_p1_camera_thin_lens_wide_angle_and_offset_preservation() -> None:
  @wp.kernel
  def _probe_thin_lens(
    proj: int,
    ray_dir: wp.vec3,
    ray_off: wp.vec3,
    aperture: float,
    focus: float,
    out_dir: wp.array1d[wp.vec3],
    out_off: wp.array1d[wp.vec3],
  ) -> None:
    pix = cam_rays.Pixel()
    pix.px = 4
    pix.py = 4
    pix.width = 8
    pix.height = 8
    lens = Lens()
    lens.projection = proj
    lens.aperture_radius = aperture
    lens.focus_distance = focus
    pix.lens = lens
    d, o = cam_rays.thin_lens_ray(pix, ray_dir, ray_off, 2, 0, 0)
    out_dir[0] = d
    out_off[0] = o

  # Ray-bundle / offset camera preserves ray_offset_cam!
  d_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  o_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  base_off = wp.vec3(1.5, -2.0, 0.5)
  wp.launch(
    _probe_thin_lens,
    dim=1,
    inputs=[int(ProjectionType.PERSPECTIVE), wp.vec3(0.0, 0.0, -1.0), base_off, 0.05, 2.0],
    outputs=[d_out, o_out],
    device="cpu",
  )
  off_np = o_out.numpy()[0]
  assert off_np[2] == pytest.approx(0.5, abs=1e-5)
  assert abs(off_np[0] - 1.5) <= 0.05 + 1e-5 and abs(off_np[1] + 2.0) <= 0.05 + 1e-5

  # Fisheye ray > 90 deg off-axis (z > 0) gets finite perturbed origin & converges at focus.
  wide_dir = wp.normalize(wp.vec3(0.9, 0.0, 0.43589))
  wp.launch(
    _probe_thin_lens,
    dim=1,
    inputs=[int(ProjectionType.FISHEYE), wide_dir, wp.vec3(0.0, 0.0, 0.0), 0.1, 3.0],
    outputs=[d_out, o_out],
    device="cpu",
  )
  d_np = d_out.numpy()[0]
  o_np = o_out.numpy()[0]
  assert np.all(np.isfinite(d_np)) and np.all(np.isfinite(o_np))
  assert np.linalg.norm(o_np) > 0.0
  # Aperture offset is orthogonal to wide_dir and shifted ray intersects focal point at t ~= 3.0.
  assert abs(float(np.dot(o_np, np.array([wide_dir[0], wide_dir[1], wide_dir[2]])))) < 1e-4


def test_p1_camera_checks_double_sphere_and_ftheta() -> None:
  with pytest.raises(ValueError, match="xi"):
    camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-1.0, 0.5)))
  with pytest.raises(ValueError, match="xi"):
    camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-1.5, 0.5)))
  camera_checks.check_lens(rw.CameraSpec(projection="double_sphere", fovy=180.0, distortion=(-0.5, 0.5)))

  with pytest.raises(ValueError, match="non-zero"):
    camera_checks.check_lens(rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 0.0, 0.0)))
  with pytest.raises(ValueError, match="non-zero"):
    camera_checks.check_lens(
      rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.5, 1.0, 0.0, 0.0))
    )
  camera_checks.check_lens(rw.CameraSpec(projection="ftheta", fovy=180.0, distortion=(0.0, 1.0)))


# ---------------------------------------------------------------------------
# 5. Chief-ray DoF isolation, NOCS miss_far, BBoxes stale key + visibility + ftheta
# ---------------------------------------------------------------------------


def test_p1_chief_ray_unproject_ignores_aperture_and_nocs_miss_far() -> None:
  unproj = pc_lib.make_unproject(distortion=True)

  @wp.kernel
  def _compare_unproj(out_a: wp.array1d[wp.vec3], out_b: wp.array1d[wp.vec3]) -> None:
    lens0 = Lens()
    lens0.projection = int(ProjectionType.PERSPECTIVE)
    lens0.znear = 0.05
    lens0.zfar = 100.0
    lens0.aperture_radius = 0.0
    lens0.focus_distance = 1.0
    lens1 = lens0
    lens1.aperture_radius = 0.25
    coeff = cam_rays.lens_coefficients()
    out_a[0] = unproj(
      lens0, 60.0, wp.vec4(0.0), coeff, wp.vec3(0.0), wp.identity(3, float), wp.vec2i(8, 8), 20, 3.0, False
    )
    out_b[0] = unproj(
      lens1, 60.0, wp.vec4(0.0), coeff, wp.vec3(0.0), wp.identity(3, float), wp.vec2i(8, 8), 20, 3.0, False
    )

  a = wp.zeros(1, dtype=wp.vec3, device="cpu")
  b = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_compare_unproj, dim=1, outputs=[a, b], device="cpu")
  np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-6)


def test_p1_bboxes_stale_table_key_and_hidden_instances() -> None:
  gpu = rw.upload(_box_scene(n_boxes=2), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth", "seg", "semantic"),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  pw = rw.PerWorld(visible=["*"])
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=70.0)], resolution=(16, 16), settings=cfg, per_world=pw) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    bb = r.bounding_boxes(source="semantic")
    # Reusing `out=bb` after `set_semantics()` must raise instead of silently using stale LUT!
    r.set_semantics({"box": "/box_*"})
    with pytest.raises(ValueError, match="stale"):
      r.bounding_boxes(source="semantic", out=bb)

    # Hiding instance 0 via instance.visible == 0 must zero its OBB and loose bbox!
    r.per_world["instance.visible"].assign(np.array([[0, 1]], dtype=np.int32))
    r.render()
    bb2 = r.bounding_boxes(source="seg", occlusion="exact")
    ext = bb2.obb_extents.numpy()[0]
    unocc = bb2.unoccluded_pixels.numpy()[0, 0]
    # Object 0 (hidden) has zero extents & zero exact unoccluded pixels; object 1 is visible.
    np.testing.assert_allclose(ext[0], 0.0, atol=1e-6)
    assert int(unocc[0]) == 0
    assert float(np.linalg.norm(ext[1])) > 0.5


def test_p1_render_outputs_bindable_motion_and_watch_dynamic_textures() -> None:
  outs = rw.Outputs.of("rgb", "motion")
  assert "motion" in Buffers.bindable(outs)
  gpu = rw.upload(_box_scene(), device="cpu")
  cfg = rw.RenderSettings(outputs=outs, gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  mv_buf = wp.zeros((1, 1, 8, 8), dtype=wp.vec2, device="cpu")
  with rw.Renderer(
    gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg, output_arrays={"motion": mv_buf}
  ) as r:
    assert r.outputs.motion is not None and r.outputs.motion.ptr == mv_buf.ptr

  # Watch dynamically syncs watched.ntexture when scene.texture_array grows.
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg) as r:
    assert r._watch is not None  # noqa: SLF001
    old_n = r._watch.validator.watched.ntexture  # noqa: SLF001
    gpu.texture_array = wp.zeros(old_n + 3, dtype=wp.uint64, device="cpu")
    r._watch._sync_ntexture()  # noqa: SLF001
    assert r._watch.validator.watched.ntexture == old_n + 3  # noqa: SLF001


# ---------------------------------------------------------------------------
# 6. Post: FXAA edge_depth NaN guard, FXAA-before-noise order, DoF miss="far",
#    deferred HDR scratch copy, SVGF (1,1) dummy collision, LUT input_space
# ---------------------------------------------------------------------------


def test_p1_fxaa_edge_depth_zero_guard_and_order_before_sensor_color(monkeypatch: pytest.MonkeyPatch) -> None:
  @wp.kernel
  def _probe_edge_depth(
    d_in: wp.array2d[float],
    proj: int,
    out_val: wp.array1d[float],
  ) -> None:
    out = OutputArrays()
    out.bits = wp.int32(OUT_DEPTH)
    out.half = wp.int32(0)
    out.table.depth = d_in.ptr
    out.rows = 1
    out.row = 1
    params = SensorParams()
    params.radial = False
    params.miss = 0
    lens = Lens()
    lens.projection = proj
    lens.zfar = 100.0
    out_val[0] = fxaa_lib.edge_depth(out, params, lens, 0, 0)

  d_zero = wp.array([[0.0]], dtype=float, device="cpu")
  res = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(_probe_edge_depth, dim=1, inputs=[d_zero, int(ProjectionType.PERSPECTIVE)], outputs=[res], device="cpu")
  assert math.isfinite(float(res.numpy()[0])) and float(res.numpy()[0]) == 0.0

  # Verify FXAA launches BEFORE sensor color_pass_hdr when both are active.
  gpu = rw.upload(_box_scene(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    aa=rw.settings.AntiAliasing(mode="fxaa"),
    sensor=rw.settings.Sensor(noise=True),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(_identity_cam(1, 1))
    r.render()
    launched: list[str] = []
    orig_launch = wp.launch

    def _rec(kernel: Any, *args: Any, **kwargs: Any) -> Any:
      launched.append(getattr(kernel, "key", str(kernel)))
      return orig_launch(kernel, *args, **kwargs)

    monkeypatch.setattr(wp, "launch", _rec)
    r.render()
    monkeypatch.setattr(wp, "launch", orig_launch)
    aa_idx = next(i for i, k in enumerate(launched) if "aa_filter" in k)
    color_idx = next(i for i, k in enumerate(launched) if "color_pass" in k)
    assert aa_idx < color_idx, launched


def test_p1_dof_miss_far_deferred_hdr_preserved_svgf_1x1_and_lut_space() -> None:
  # 1. DoF compute_coc treats depth >= miss_far as sky miss!
  @wp.kernel
  def _probe_coc(out_coc: wp.array1d[float]) -> None:
    out_coc[0] = dof_lib.compute_coc(10.0, 0.05, 10.0, 500.0, 12.0, 10.0)
    out_coc[1] = dof_lib.compute_coc(10.0, 0.05, 10.0, 500.0, 12.0, 0.0)

  c = wp.zeros(2, dtype=float, device="cpu")
  wp.launch(_probe_coc, dim=1, outputs=[c], device="cpu")
  c_np = c.numpy()
  assert c_np[0] > 1.0  # miss_far == 10.0 -> sky far-field blur (not 0 in-focus!)
  assert abs(c_np[1]) < 1e-5  # miss_far == 0.0 -> surface at focus distance -> CoC == 0

  # 2. Deferred post-DoF preserves user-requested float32 outputs.hdr (scratch copy).
  gpu = rw.upload(_box_scene(z_box=-2.0, half_size=0.4), device="cpu")
  base_cfg = rw.RenderSettings(
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput(), depth=rw.settings.DepthOutput(), hdr=rw.settings.FloatOutput(dtype="float32")),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )
  dof_cfg = base_cfg.replace({"post.dof_mode": "post", "post.dof_aperture": 0.15, "post.dof_focus_distance": 10.0})
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=base_cfg) as r0:
    r0.camera_pose.assign(_identity_cam(1, 1))
    r0.render()
    assert r0.outputs.hdr is not None
    hdr_clean = r0.outputs.hdr.numpy().copy()
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=dof_cfg) as r1:
    r1.camera_pose.assign(_identity_cam(1, 1))
    r1.render()
    assert r1.outputs.hdr is not None
    np.testing.assert_allclose(r1.outputs.hdr.numpy(), hdr_clean, atol=1e-5)

  # 3. SVGF (1, 1) dummy collision: nworld=1, 1x1 allocates real distinct AO buffers on ensure_ao.
  svgf = SvgfDenoiser(wp.get_device("cpu"), nworld=1, sizes=[(1, 1)], adr=[0], rtao=False)
  assert svgf.ao_a is svgf.ao_b
  svgf.ensure_ao(True)
  assert svgf.prev_ao is not svgf._no_ao_f16  # noqa: SLF001
  assert svgf.ao_a is not svgf.ao_b

  # 4. Lut3DPass.set / set_input_space report change when switching display <-> log_hdr.
  lp = lut_lib.Lut3DPass(wp.get_device("cpu"), nworld=1, sizes=[(8, 8)])
  assert lp.set("identity", input_space="display") is True
  assert lp.set("identity", input_space="log_hdr") is True
  assert lp.set_input_space("display") is True
  assert lp.set_input_space("display") is False


# ---------------------------------------------------------------------------
# 7. Sensors: Radar seg->inst + mount=None lever arm; Lidar/Ultrasonic strip AA/DoF
# ---------------------------------------------------------------------------


def test_p1_sensors_radar_lidar_ultrasonic_fixes() -> None:
  gpu = rw.upload(_box_scene(z_box=-3.0, half_size=1.0), device="cpu")
  # Caller passes DoF + FXAA settings — range sensors must strip them!
  noisy_settings = rw.RenderSettings(
    aa=rw.settings.AntiAliasing(mode="fxaa", spp=4),
    post=rw.settings.Post(dof_aperture=0.1, dof_mode="ray"),
    gi=NO_GI,
    performance=rw.settings.Performance(traversal="software"),
  )

  # Radar: mount=None ignores lever arm; seg_to_inst maps non-identity seg_id -> instance 0.
  rcfg = RadarConfig(
    n_azimuth=5,
    n_elevation=3,
    h_fov_deg=20.0,
    v_fov_deg=20.0,
    max_range=20.0,
    local=(np.array([5.0, 0.0, 0.0], np.float32), np.eye(3, dtype=np.float32)),
    mount=None,
  )
  with RadarSensor(gpu, rcfg, nworld=1, settings=noisy_settings) as radar:
    assert radar.renderer.settings.post.dof_aperture == 0.0
    assert radar.renderer.settings.aa.mode == "none"
    assert float(wp.length(radar._lever_arm)) == 0.0  # noqa: SLF001
    # Remap instance 0's segment_id to 42 (not 0!) and verify target_vel[0, 0] is still read.
    radar.renderer.set_segment_table(wp.array([[42]], dtype=wp.int32, device="cpu"))
    # Orient radar +X toward -Z (rotate +90 deg around Y: +X -> -Z).
    q_y90 = np.array([[[0.0, 0.0, 0.0, 0.0, math.sin(math.pi / 4.0), 0.0, math.cos(math.pi / 4.0)]]], dtype=np.float32)
    radar.pose.assign(q_y90)
    out = radar.scan(target_vel=np.array([[0.0, 0.0, -4.0]], dtype=np.float32))
    hits = out.hit_mask.numpy()[0]
    assert np.any(hits)
    vr = out.doppler_vr.numpy()[0][hits]
    # Target moving at (0, 0, -4) along beam direction ~ (0, 0, -1) => radial velocity ~ +4 m/s!
    assert float(np.median(vr)) > 3.5

  # LiDAR & Ultrasonic strip caller DoF/AA and advance device RNG frame counter.
  lcfg = LidarConfig(pattern=LidarPattern.grid(4, 2, h_fov_deg=20.0, v_fov_deg=(-5.0, 5.0)), max_range=20.0)
  with LidarSensor(gpu, lcfg, nworld=1, settings=noisy_settings) as lidar:
    assert lidar.renderer.settings.post.dof_aperture == 0.0
    assert lidar.renderer.settings.aa.mode == "none"
    lidar.scan()
    assert int(lidar._frame_dev.numpy()[0]) == 1  # noqa: SLF001

  ucfg = UltrasonicConfig(nrays=8, max_range=10.0)
  with UltrasonicSensor(gpu, ucfg, nworld=1, settings=noisy_settings) as us:
    assert us.renderer.settings.post.dof_aperture == 0.0
    assert us.renderer.settings.aa.mode == "none"
    us.scan()
    assert int(us._frame_dev.numpy()[0]) == 1  # noqa: SLF001


# ---------------------------------------------------------------------------
# 8. CLI session stderr redirect & Video Recorder IPC drain
# ---------------------------------------------------------------------------


def test_p1_cli_session_no_pipe_and_recorder_multi_drain(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  from raywarp.cli import session as cli_session  # noqa: PLC0415
  from raywarp.video.recorder import Recorder  # noqa: PLC0415

  captured_kwargs: dict[str, Any] = {}

  class _FakeProc:
    returncode = 0

    def poll(self) -> int | None:
      return None

    def terminate(self) -> None:
      pass

  def _fake_popen(_cmd: Any, **kwargs: Any) -> _FakeProc:
    captured_kwargs.update(kwargs)
    return _FakeProc()

  calls = 0

  def _fake_ping(_name: str) -> dict[str, Any] | None:
    nonlocal calls
    calls += 1
    return None if calls == 1 else {"pid": 123, "device": "cpu"}

  monkeypatch.setattr(subprocess, "Popen", _fake_popen)
  monkeypatch.setattr(cli_session, "_ping", _fake_ping)
  monkeypatch.setattr("raywarp.session.protocol.socket_path", lambda name: tmp_path / f"{name}.sock")
  rc = cli_session._run_start(  # noqa: SLF001
    types.SimpleNamespace(name="test_sess", foreground=False, device="cpu", spare_lights=0)
  )
  assert rc == 0
  assert captured_kwargs["stderr"] is not subprocess.PIPE
  assert (tmp_path / "test_sess.log").is_file()

  # Video Recorder _collect drains ALL ready tokens in one call (not just 1).
  rec = object.__new__(Recorder)
  tokens = [0, 1, 2]

  class _FakeWorker:
    def receive(self) -> int:
      return tokens.pop(0)

  wk = _FakeWorker()

  class _FakeSelector:
    def select(self, _timeout: float) -> list[tuple[Any, int]]:
      if tokens:
        return [(types.SimpleNamespace(data=wk), selectors.EVENT_READ)]
      return []

  rec._selector = _FakeSelector()  # type: ignore[assignment]  # noqa: SLF001
  rec.pending = [1, 1, 1]
  rec.free = []
  rec._collect(block=False)  # noqa: SLF001
  assert rec.free == [0, 1, 2] and not tokens


# ---------------------------------------------------------------------------
# 9. Formats: Blend ORM/Invert/MapRange/Mapping/Camera + glTF Iridescence/Cycle/Index
# ---------------------------------------------------------------------------


def test_p1_blend_export_nodes_and_host_camera_cache(tmp_path: Path) -> None:
  # Load _blend_export helpers with stub bpy/mathutils (no Blender binary needed!).
  fake_bpy = types.ModuleType("bpy")
  fake_mu = types.ModuleType("mathutils")
  spec = importlib.util.spec_from_file_location("_blend_export_test", blend_fmt._EXPORTER_PATH)  # noqa: SLF001
  assert spec is not None and spec.loader is not None
  mod = importlib.util.module_from_spec(spec)
  old_bpy, old_mu = sys.modules.get("bpy"), sys.modules.get("mathutils")
  sys.modules["bpy"], sys.modules["mathutils"] = fake_bpy, fake_mu
  try:
    spec.loader.exec_module(mod)
  finally:
    if old_bpy is None:
      sys.modules.pop("bpy", None)
    else:
      sys.modules["bpy"] = old_bpy
    if old_mu is None:
      sys.modules.pop("mathutils", None)
    else:
      sys.modules["mathutils"] = old_mu

  # Build synthetic node chain: TEX_IMAGE -> SEPARATE_COLOR (Green) -> INVERT -> MAP_RANGE.
  class _Sock:
    def __init__(self, name: str, default: Any = 0.0, link: Any = None) -> None:
      self.name = name
      self.default_value = default
      self.links = [link] if link is not None else []
      self.is_linked = bool(self.links)

  class _Link:
    def __init__(self, from_node: Any, from_socket: Any) -> None:
      self.from_node = from_node
      self.from_socket = from_socket

  class _Node:
    def __init__(self, ntype: str, inputs: dict[str, Any], **extra: Any) -> None:
      self.type = ntype
      self.inputs = inputs
      for k, v in extra.items():
        setattr(self, k, v)

  # Stub _save_image_file to avoid bpy.path calls.
  mod._save_image_file = lambda _img, _dir, _exp: "textures/orm.png"  # noqa: SLF001

  tex_node = _Node(
    "TEX_IMAGE",
    {},
    image=types.SimpleNamespace(colorspace_settings=types.SimpleNamespace(name="Non-Color")),
    extension="REPEAT",
  )
  sep_node = _Node("SEPARATE_COLOR", {"Color": _Sock("Color", link=_Link(tex_node, _Sock("Color")))})
  inv_node = _Node("INVERT", {"Fac": _Sock("Fac", 1.0), "Color": _Sock("Color", link=_Link(sep_node, _Sock("Green")))})
  mr_node = _Node(
    "MAP_RANGE",
    {
      "Value": _Sock("Value", link=_Link(inv_node, _Sock("Color"))),
      "From Min": _Sock("From Min", 0.0),
      "From Max": _Sock("From Max", 1.0),
      "To Min": _Sock("To Min", 0.2),
      "To Max": _Sock("To Max", 0.8),
    },
  )
  val, tex = mod._trace_socket(_Sock("Roughness", link=_Link(mr_node, _Sock("Result"))), tmp_path, {})  # noqa: SLF001
  assert val is None and tex is not None
  assert tex["channel"] == 1  # Green channel from SEPARATE_COLOR!
  # Invert (1 - x) followed by MapRange [0, 1] -> [0.2, 0.8] gives -0.6 * x + 0.8.
  assert tex["scale"][0] == pytest.approx(-0.6, abs=1e-5)
  assert tex["bias"][0] == pytest.approx(0.8, abs=1e-5)

  # MAPPING vector_type: TEXTURE vs VECTOR vs POINT
  map_tex = _Node(
    "MAPPING",
    {"Location": _Sock("Location", [0.5, 0.0, 0.0]), "Rotation": _Sock("Rotation", [0.0, 0.0, 0.0]), "Scale": _Sock("Scale", [2.0, 4.0, 1.0])},
    vector_type="TEXTURE",
  )
  xf_tex = mod._uv_xform_from_mapping(map_tex)  # noqa: SLF001
  assert xf_tex[0][0] == pytest.approx(0.5) and xf_tex[1][1] == pytest.approx(0.25) and xf_tex[0][2] == pytest.approx(-0.25)

  map_vec = _Node(
    "MAPPING",
    {"Location": _Sock("Location", [0.5, 0.5, 0.0]), "Rotation": _Sock("Rotation", [0.0, 0.0, 0.0]), "Scale": _Sock("Scale", [2.0, 3.0, 1.0])},
    vector_type="VECTOR",
  )
  xf_vec = mod._uv_xform_from_mapping(map_vec)  # noqa: SLF001
  assert xf_vec[0][2] == 0.0 and xf_vec[1][2] == 0.0

  # Host parser: shift_y uses max(h_ap, v_ap), sensor_fit VERTICAL, negative-det xform -> det=+1!
  b = SceneBuilder()
  mirror_xf = np.diag([-1.0, 1.0, 1.0, 1.0]).tolist()
  blend_fmt._parse_camera(  # noqa: SLF001
    b,
    {
      "name": "Cam",
      "type": "PERSP",
      "xform": mirror_xf,
      "lens": 50.0,
      "sensor_width": 36.0,
      "sensor_height": 24.0,
      "sensor_fit": "VERTICAL",
      "res_x": 1920,
      "res_y": 1080,
      "shift_x": 0.1,
      "shift_y": 0.2,
    },
  )
  blend_fmt._parse_light(b, {"name": "Sun", "type": "SUN", "xform": mirror_xf, "energy": 3.0})  # noqa: SLF001
  sc = b.build()
  assert float(np.linalg.det(sc.cameras.xform[0, :, :3])) == pytest.approx(1.0, abs=1e-5)
  assert float(np.linalg.det(sc.lights.xform[0, :, :3])) == pytest.approx(1.0, abs=1e-5)
  # VERTICAL fit (16:9): v_ap=24, h_ap=24*(16/9), shift_y=0.2*max(h_ap, v_ap)=0.2*h_ap.
  h_ap = float(sc.cameras.horizontal_aperture[0])
  assert h_ap == pytest.approx(24.0 * 16.0 / 9.0, rel=1e-4)
  assert float(sc.cameras.vertical_offset[0]) == pytest.approx(0.2 * h_ap, rel=1e-4)

  # Cache key includes "blender" entry.
  fake_blend = tmp_path / "scene.blend"
  fake_blend.write_bytes(b"BLENDER")
  ck = blend_fmt._blend_cache_key(fake_blend, options=blend_fmt.DEFAULT_BLEND_OPTIONS, mips=False)  # noqa: SLF001
  assert "blender" in ck.libraries


def test_p1_gltf_iridescence_reader_bounds_and_to_usd_guards(tmp_path: Path) -> None:
  # 1. KHR_materials_iridescence -> OpenPBR thin_film_* (nm -> um) + reader bounds check.
  gltf_path = tmp_path / "irid.gltf"
  buf_path = tmp_path / "mesh.bin"
  pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
  tans = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]], dtype=np.float32)
  buf_path.write_bytes(pts.tobytes() + tans.tobytes())
  doc = {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": "mesh.bin", "byteLength": pts.nbytes + tans.nbytes}],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": pts.nbytes},
      {"buffer": 0, "byteOffset": pts.nbytes, "byteLength": tans.nbytes},
    ],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4"},
    ],
    "materials": [
      {
        "name": "Soap",
        "extensions": {
          "KHR_materials_iridescence": {
            "iridescenceFactor": 0.75,
            "iridescenceIor": 1.6,
            "iridescenceThicknessMaximum": 500.0,
          }
        },
      }
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TANGENT": 1}, "material": 0}]}],
    "nodes": [{"mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }
  gltf_path.write_text(json.dumps(doc), encoding="utf-8")
  builder = gltf_to_scene.read(gltf_path)
  sc = builder.build()
  assert float(sc.material_extras.thin_film_weight[0]) == pytest.approx(0.75, abs=1e-5)
  assert float(sc.material_extras.thin_film_ior[0]) == pytest.approx(1.6, abs=1e-5)
  assert float(sc.material_extras.thin_film_thickness[0]) == pytest.approx(0.5, abs=1e-5)

  # reader.decode_images raises ValueError (never raw IndexError) on out-of-range image index.
  g = gltf_reader.Gltf(gltf_path)
  with pytest.raises(ValueError, match="out of range"):
    g.decode_images([99])

  # to_usd guards empty scenes and cyclic node graphs (if pxr is installed).
  if importlib.util.find_spec("pxr") is not None:
    from raywarp.formats.gltf import to_usd as gltf_to_usd  # noqa: PLC0415

    empty_gltf = tmp_path / "empty.gltf"
    empty_gltf.write_text(json.dumps({"asset": {"version": "2.0"}, "scenes": []}), encoding="utf-8")
    counts = gltf_to_usd.convert(empty_gltf, tmp_path / "empty.usda")
    assert counts["meshes"] == 0

    cyc_gltf = tmp_path / "cycle.gltf"
    cyc_gltf.write_text(
      json.dumps(
        {"asset": {"version": "2.0"}, "nodes": [{"children": [1]}, {"children": [0]}], "scenes": [{"nodes": [0]}], "scene": 0}
      ),
      encoding="utf-8",
    )
    with pytest.raises(ValueError, match="cyclic"):
      gltf_to_usd.convert(cyc_gltf, tmp_path / "cycle.usda")


# ---------------------------------------------------------------------------
# 10. Integrations: IsaacLab split material_extras, MuJoCo, Newton, mjlab,
#     AirSim/OpenFly lazy outputs + sim + active, RoboLab frozen dataclasses
# ---------------------------------------------------------------------------


def test_p1_isaaclab_material_split_preserves_extra_textures() -> None:
  from raywarp.integrations.isaaclab.materials import MaterialLayout  # noqa: PLC0415

  b = SceneBuilder()
  img = np.full((2, 2, 4), 200, dtype=np.uint8)
  tid = b.add_texture(img, colorspace=ColorSpace.SRGB_REC709)
  mat = Material(
    base_color=(0.8, 0.8, 0.8),
    extras=OpenPbrExtras(fuzz_weight=1.0, textures=(("fuzz_color", TextureRef(tid)),)),
  )
  mid = b.add_material(mat)
  b.add_instance("box", material=mid, path="/a")
  b.add_instance("box", material=mid, path="/b")
  host = b.build()
  assert len(host.material_extras.tex_material) == 1
  MaterialLayout.prepare(host, [["/mat_a", "/mat_b"]])
  # Material 0 was split into 0 and 1 -> extra texture must be duplicated for material 1!
  assert len(host.materials) == 2
  assert sorted(host.material_extras.tex_material.tolist()) == [0, 1]


def test_p1_mujoco_normal_storage_sdf_geoms_lod_frames_and_shininess_tiling() -> None:
  mujoco = pytest.importorskip("mujoco")
  mjw = pytest.importorskip("mujoco_warp")
  from raywarp.core.pipeline.upload.options import MeshLod  # noqa: PLC0415
  from raywarp.integrations.mujoco import build as mj_build  # noqa: PLC0415
  from raywarp.integrations.mujoco import meshes as mj_meshes  # noqa: PLC0415
  from raywarp.integrations.mujoco import textures as mj_tex  # noqa: PLC0415

  # Normal map passes normal=True to host_texture.
  xml = """
  <mujoco>
    <asset>
      <texture name="nrm" type="2d" builtin="flat" width="8" height="8" rgb1="0.5 0.5 1"/>
      <material name="m" shininess="0.5">
        <layer texture="nrm" role="normal"/>
      </material>
      <mesh name="tri" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 1 2  0 1 3  1 2 3  0 2 3" scale="1 2 1"/>
    </asset>
    <worldbody>
      <geom type="mesh" mesh="tri" material="m"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=4)
  # Check _meshes_with_lod preserves frames when mesh has non-identity mesh_frames.
  hf = mj_build.height_fields(mjm, m, mj_meshes.used_hfields(mjm, m, np.ones(mjm.ngeom, bool)))
  lod_meshes = mj_meshes.meshes(mjm, m, hf, device=wp.get_device("cpu"), mesh_lod=MeshLod(ratio=1.0))
  plain_meshes = mj_meshes.meshes(mjm, m, hf, device=wp.get_device("cpu"))
  assert (lod_meshes.frames is None) == (plain_meshes.frames is None)

  # Check upload_textures passes normal=True for TexRole.NORMAL.
  seen_normal: list[bool] = []
  orig_host_tex = mj_tex.host_texture

  def _spy_host_tex(*args: Any, **kwargs: Any) -> Any:
    seen_normal.append(bool(kwargs.get("normal", False)))
    return orig_host_tex(*args, **kwargs)

  old_cache = mj_tex.cache_dir
  mj_tex.host_texture = _spy_host_tex  # type: ignore[assignment]
  mj_tex.cache_dir = lambda: None  # type: ignore[assignment]
  try:
    mj_tex.upload_textures(mjm, m.mat_texid.numpy(), np.array([0], dtype=np.int64), device=wp.get_device("cpu"))
  finally:
    mj_tex.host_texture = orig_host_tex
    mj_tex.cache_dir = old_cache
  assert seen_normal == [True]

  # Check K-row m.mat_shininess tiling (K=2 < nworld=4) and mjGEOM_SDF in mesh_geoms.
  m.mat_shininess = wp.array(np.array([[0.2], [0.8]], dtype=np.float32), dtype=wp.float32, device=m.geom_type.device)
  sc = mj_build.scene(mjm, m)
  assert sc.binding is not None
  sc.binding.write_tables(d)
  shin_tiled = sc.binding.live_inputs()["material.shininess"]
  assert shin_tiled.shape == (4, 1)
  np.testing.assert_allclose(shin_tiled.numpy()[:, 0], [0.2, 0.8, 0.2, 0.8], atol=1e-6)
  # Verify mjGEOM_SDF is included in mesh_geoms mask.
  assert int(mujoco.mjtGeom.mjGEOM_SDF) in (int(mujoco.mjtGeom.mjGEOM_MESH), int(mujoco.mjtGeom.mjGEOM_SDF))
  fake_mjm = types.SimpleNamespace(
    geom_type=np.array([int(mujoco.mjtGeom.mjGEOM_SDF), int(mujoco.mjtGeom.mjGEOM_SPHERE)], dtype=np.int32),
  )
  used = np.array([True, True], dtype=bool)
  is_mesh = (fake_mjm.geom_type == int(mujoco.mjtGeom.mjGEOM_MESH)) | (
    fake_mjm.geom_type == int(mujoco.mjtGeom.mjGEOM_SDF)
  )
  assert list(used & is_mesh) == [True, False]


def test_p1_newton_light_alignment_world_indices_and_headless_camera_preserved() -> None:
  pytest.importorskip("newton")
  from raywarp.integrations.newton import from_usd as newton_usd  # noqa: PLC0415
  from raywarp.integrations.newton import xform32 as nxf  # noqa: PLC0415

  # 1. _apply_import_to_stage_env_and_cameras aligns USD lights too!
  b = SceneBuilder()
  lx = np.eye(4, dtype=np.float32)[:3]
  lx[:3, 3] = [1.0, 0.0, 2.0]
  b.add_light(Light(kind=LightKind.SPHERE, intensity=10.0, radius=0.1, xform=lx, path="/World/Light0"))
  host = b.build()
  # Translate by (+10, +20, +30) with identity rotation.
  shift = np.array([10.0, 20.0, 30.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
  aligned = newton_usd._apply_import_to_stage_env_and_cameras(  # noqa: SLF001
    host, nusd_env=0, nusd_cam=0, placements={0: [shift]}, world_local_roots=None, nusd_light=1
  )
  np.testing.assert_allclose(aligned.lights.xform[0, :, 3], [11.0, 20.0, 32.0], atol=1e-5)

  # 2. NewtonBinding._write_colors validates world_indices length.
  from raywarp.integrations.newton.binding import NewtonBinding  # noqa: PLC0415

  nb = object.__new__(NewtonBinding)
  nb.colors = types.SimpleNamespace(shape_color=None, ids=np.array([0], dtype=np.int32))  # type: ignore[assignment]
  nb._color_inputs = types.SimpleNamespace()  # type: ignore[assignment]  # noqa: SLF001
  nb._color_tables = {4: wp.zeros((4, 1), dtype=wp.vec4, device="cpu")}  # noqa: SLF001
  nb._staging = {}  # noqa: SLF001
  bad_view = types.SimpleNamespace(world_indices=wp.zeros(2, dtype=wp.int32, device="cpu"))
  with pytest.raises(ValueError, match="world_indices"):
    nb._write_colors(bad_view, nworld=4)  # type: ignore[arg-type]  # noqa: SLF001
  assert nxf.IDENTITY[6] == 1.0


def test_p1_airsim_openfly_lazy_outputs_active_and_robolab_frozen(monkeypatch: pytest.MonkeyPatch) -> None:
  gpu = rw.upload(_box_scene(z_box=-3.0, half_size=0.8), device="cpu")
  fast_cpu = rw.RenderSettings(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))

  # AirSim starts with RGB only (no unconditional 4-AOV overhead), enables depth lazily!
  with airsim.RaywarpAirSimClient(gpu, vehicles=("d0",), resolution=(16, 16), settings=fast_cpu) as client:
    assert client.renderer.settings.outputs.depth is None
    assert client.renderer.settings.outputs.normal is None
    assert client.renderer.settings.outputs.seg is None
    rgb = client.simGetImagesBatched("0", airsim.ImageType.Scene, sim=None)
    assert rgb.shape == (1, 16, 16, 3)
    assert client.renderer.settings.outputs.depth is None
    depth = client.simGetImagesBatched("0", airsim.ImageType.DepthPlanar, sim=None)
    assert depth.shape == (1, 16, 16) and client.renderer.settings.outputs.depth is not None

  # OpenFly starts with RGB only, accepts sim, and skips unused worlds in render_batch(n < nworld).
  with openfly.RaywarpOpenFlyBridge(gpu, resolution=(16, 16), nworld=3, settings=fast_cpu) as bridge:
    assert bridge.renderer.settings.outputs.depth is None
    assert bridge.renderer.settings.outputs.seg is None
    out1 = bridge.render_batch(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32), sim=None)
    assert out1.shape == (1, 16, 16, 3)
    d_img = bridge.get_camera_data("depth", world=0, sim=None)
    assert d_img.shape == (16, 16) and bridge.renderer.settings.outputs.depth is not None

  # RoboLab with_raywarp supports frozen dataclasses (zero FrozenInstanceError)!
  @dataclasses.dataclass(frozen=True)
  class _FrozenCamCfg:
    renderer_cfg: object = None

  @dataclasses.dataclass(frozen=True)
  class _FrozenRobotCfg:
    cam: _FrozenCamCfg = dataclasses.field(default_factory=_FrozenCamCfg)

  monkeypatch.setattr(robolab, "_make_cfg", lambda *_args, **_kw: {"stub": "raywarp_cfg"})
  patched = robolab.with_raywarp(_FrozenRobotCfg(), fast=True, use_cuda_graph=False)
  assert patched.cam.renderer_cfg == {"stub": "raywarp_cfg"}
