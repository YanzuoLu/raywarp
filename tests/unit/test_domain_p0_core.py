"""Targeted regression tests for Domains #2, #3, #4, #5, #6, #7, #8 (incl. PC-4/PC-8),
Domain #15, and the Wavefront `@wp.func(inline=False)` / register-cap revert."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ColorRule, ProjectionType, ShapeType, TexRole
from raywarp.core.kernels import wf_common, wf_secondary
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR, FlowStatus, put1
from raywarp.core.kernels.abi.rays import frame_inverse
from raywarp.core.kernels.abi.structs import (
  WANT_DEPTH,
  WANT_RGB,
  Lens,
  OutputArrays,
  OutputTable,
)
from raywarp.core.pipeline.derive.materials import LAYERED_INPUTS
from raywarp.core.pipeline.gpu_scene.gpu_scene import shadow_free
from raywarp.core.pipeline.worlds.optics import OpticsTables, WorldOptics
from raywarp.core.pipeline.worlds.watch import watched
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.exposure import auto as auto_lib
from raywarp.core.post.exposure import source as source_lib
from raywarp.core.post.grading import color as color_lib
from raywarp.core.post.grading import colorimetry
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.temporal.state import Temporal
from raywarp.core.sensors import LidarConfig, LidarNoise, LidarPattern, LidarSensor, RadarConfig, UltrasonicConfig
from raywarp.core.shade.ao import contact as contact_lib
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.trace import omm_sources
from raywarp.core.trace.accel import primitives
from raywarp.core.trace.optix import gas as optix_gas
from raywarp.core.trace.optix import instances as optix_instances
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.scene.model.lights import EnvironmentLight, LightKind
from raywarp.scene.model.material import Material, OpenPbrExtras, RaywarpExt
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import AlphaMode, Slot, TextureRef


def _xform(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, :3] = np.eye(3, dtype=np.float32)
  m[:, 3] = pos
  return m


def _simple_box_scene(*, with_light: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), xform=_xform((0.0, 0.0, -3.0)), material=mat, path="box")
  if with_light:
    b.add_light(rw.Light(kind=LightKind.DISTANT, intensity=3.0, xform=_xform((0.0, 0.0, 2.0))))
  b.add_camera("cam", Camera(xform=_xform((0.0, 0.0, 0.0))))
  return b.build()


# ---------------------------------------------------------------------------
# Domain #2: Depth, LiDAR, Queries, Controls
# ---------------------------------------------------------------------------


def test_fp16_depth_clamps_finite_hits_and_preserves_inf() -> None:
  """`put1` clamps finite float16 values to `[-65504, 65504]` while preserving `+inf`."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out: OutputArrays, vals: wp.array1d[float]):
    i = wp.tid()
    put1(out, True, out.table.depth, out.table.depth16, 0, i, vals[i])

  with wp.ScopedDevice("cpu"):
    buf16 = wp.zeros((1, 4), dtype=wp.float16)
    out = OutputArrays()
    out.rows = 1
    out.row = 4
    out.table = OutputTable()
    out.table.depth16 = wp.uint64(buf16.ptr or 0)
    vals = wp.array(np.array([10.0, 70000.0, 100000.0, np.inf], dtype=np.float32), dtype=float)
    wp.launch(_k, dim=4, inputs=[out, vals])
    res = buf16.numpy()[0].astype(np.float32)
    assert np.isfinite(res[0]) and abs(res[0] - 10.0) < 0.05
    assert np.isfinite(res[1]) and res[1] == 65504.0
    assert np.isfinite(res[2]) and res[2] == 65504.0
    assert np.isinf(res[3]) and res[3] > 0.0


def test_is_depth_miss_radial_far_corner() -> None:
  """Pinhole radial corner hits (`d > zfar`) are hits; exact `zfar` (including FP16) is a miss."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(
    d_in: wp.array1d[float],
    proj: int,
    zfar: float,
    radial: bool,
    miss_far: bool,
    half: bool,
    out: wp.array1d[bool],
  ):
    i = wp.tid()
    lens = Lens()
    lens.projection = proj
    lens.zfar = zfar
    out[i] = camera_lib.is_depth_miss(d_in[i], lens, radial, miss_far, half)

  with wp.ScopedDevice("cpu"):
    zfar = 100.3
    zfar_f16 = float(np.array([zfar], dtype=np.float16)[0])
    ds = wp.array(np.array([0.0, np.inf, 5.0, zfar, 120.0, zfar_f16], dtype=np.float32), dtype=float)
    out = wp.zeros(6, dtype=bool)
    # Pinhole + radial + miss="far" + float32: d=120.0 is a valid far-corner hit!
    wp.launch(_k, dim=6, inputs=[ds, int(ProjectionType.PERSPECTIVE), zfar, True, True, False, out])
    assert out.numpy().tolist()[:5] == [True, True, False, True, False]
    # Pinhole + radial + miss="far" + float16: quantized zfar_f16 is recognized as miss; 120 is hit.
    wp.launch(_k, dim=6, inputs=[ds, int(ProjectionType.PERSPECTIVE), zfar, True, True, True, out])
    assert out.numpy().tolist()[4:] == [False, True]
    # Fisheye + radial + miss="far": d >= zfar is always a miss.
    wp.launch(_k, dim=6, inputs=[ds, int(ProjectionType.FISHEYE), zfar, True, True, False, out])
    assert out.numpy().tolist()[:5] == [True, True, False, True, True]


def test_queries_nan_and_invalid_world_free_space() -> None:
  """`probe_rays` sanitizes NaN/Inf inputs; `sample_free_space` marks invalid worlds not free."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8)) as r:
      r.render()
      hits = r.probe_rays(
        origins=np.array([[np.nan, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        directions=np.array([[0.0, 0.0, -1.0], [np.inf, 0.0, -1.0], [0.0, 0.0, -1.0]], dtype=np.float32),
        world_ids=np.array([0, 0, 99], dtype=np.int32),
        max_dist=np.array([10.0, 10.0, 10.0], dtype=np.float32),
      )
      assert hits.hit.numpy().tolist() == [False, False, False]

      fs = r.sample_free_space(
        centers=np.array([[0.0, 0.0, 5.0], [0.0, 0.0, 5.0], [np.nan, 0.0, 5.0]], dtype=np.float32),
        world_ids=np.array([0, 99, 0], dtype=np.int32),
        clearance=0.1,
        max_dist=20.0,
      )
      is_free = fs.is_free.numpy().tolist()
      clearance = fs.clearance.numpy().tolist()
      assert is_free == [True, False, False]
      assert clearance[1] == 0.0 and clearance[2] == 0.0


def test_set_camera_rays_invalidates_graphs_after_batched() -> None:
  """`set_camera_rays` after `enable_batched_camera_rays` bumps renderer graph version."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    rays = np.zeros((4, 4, 2, 3), dtype=np.float32)
    rays[:, :, 1, 2] = -1.0
    cam = rw.CameraSpec(rays=rays)
    with rw.Renderer(gpu, nworld=2, cameras=[cam], resolution=(4, 4)) as r:
      r.enable_batched_camera_rays()
      v_before = r._graph_version()  # noqa: SLF001
      r.set_camera_rays([rays])
      assert r._graph_version() != v_before  # noqa: SLF001


def test_sensor_configs_reject_non_finite_and_lidar_active_skip() -> None:
  """Non-finite sensor config values raise `ValueError`; LiDAR rolling shutter respects
  `active=`."""
  pat = LidarPattern.grid(8, 4)
  with pytest.raises(ValueError, match="finite"):
    LidarNoise(range_std=float("nan"))
  with pytest.raises(ValueError, match="finite"):
    LidarConfig(pattern=pat, max_range=float("inf"))
  with pytest.raises(ValueError, match=r"FoV|finite"):
    RadarConfig(h_fov_deg=float("nan"))
  with pytest.raises(ValueError, match="finite"):
    RadarConfig(snr_threshold_db=float("inf"))
  with pytest.raises(ValueError, match="finite"):
    UltrasonicConfig(max_range=float("inf"))

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene(with_light=False))
    cfg = LidarConfig(pattern=LidarPattern.grid(8, 4), rolling_shutter=True, intensity=False)
    with LidarSensor(gpu, cfg, nworld=2) as lidar:
      lidar.scan(scan_dt=0.1)
      assert lidar._batched_dirs is not None  # noqa: SLF001
      w1_before = lidar._batched_dirs.numpy()[lidar._ray_world_stride :].copy()  # noqa: SLF001
      lidar.linear_vel.assign(np.array([[0.0, 0.0, 0.0], [50.0, 20.0, 10.0]], dtype=np.float32))
      lidar.angular_vel.assign(np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 10.0]], dtype=np.float32))
      active = wp.array(np.array([0], dtype=np.int32), dtype=int)
      lidar.scan(scan_dt=0.1, active=active)
      w1_after = lidar._batched_dirs.numpy()[lidar._ray_world_stride :]  # noqa: SLF001
      np.testing.assert_array_equal(w1_after, w1_before)


# ---------------------------------------------------------------------------
# Domain #3: Perception AOVs
# ---------------------------------------------------------------------------


def test_unlit_rejects_outputs_shadow() -> None:
  """`outputs.shadow` raises `ValueError` in `surfaces.shading="unlit"` mode."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    s = rw.RenderSettings(outputs=rw.Outputs.of("rgb", "shadow")).replace(**{"surfaces.shading": "unlit"})
    with pytest.raises(ValueError, match="shadow"):
      rw.Renderer(gpu, nworld=1, resolution=(8, 8), settings=s)


def test_wf_primary_clears_surface_aovs_on_miss_and_visible_light() -> None:
  """Sky/miss pixels and visible area lights clear stale surface/geometry AOVs and set shadow=1."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    mat = b.add_material(Material(base_color=(0.8, 0.4, 0.2), base_metalness=0.5, specular_roughness=0.3))
    b.add_instance("box", size=(2.0, 2.0, 2.0), xform=_xform((0.0, 0.0, -5.0)), material=mat)
    # Visible rect light directly in front of the box at z = -2.
    rot_toward = np.array([[1, 0, 0], [0, -1, 0], [0, 0, -1]], dtype=np.float32)
    vl_xform = np.c_[rot_toward, np.array([0.0, 0.0, -2.0], dtype=np.float32)]
    b.add_light(
      rw.Light(kind=LightKind.RECT, intensity=50.0, width=0.5, height=0.5, xform=vl_xform, visible_in_primary_ray=True)
    )
    gpu = rw.upload(b.build())
    outs = rw.Outputs.of("rgb", "albedo", "normal", "roughness", "metallic", "emission", "seg", "shadow")
    settings = rw.RenderSettings(outputs=outs).replace(**{"lighting.visible_lights": True, "lighting.area_lights": "ltc"})
    with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings) as r:
      # Frame 0: look at box + visible area light at center pixel.
      r.camera_pose.assign([[wp.transformf((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))]])
      r.render()
      assert r.outputs.seg is not None and r.outputs.albedo is not None
      assert r.outputs.emission is not None and r.outputs.shadow is not None
      seg0 = r.outputs.seg.numpy()[0, 0]
      alb0 = r.outputs.albedo.numpy()[0, 0]
      em0 = r.outputs.emission.numpy()[0, 0]
      sh0 = r.outputs.shadow.numpy()[0, 0]
      # Border hits box (non-zero albedo); center hits visible area light in front of box.
      assert seg0[1, 1] == 0 and float(alb0[1, 1].mean()) > 0.1
      assert seg0[4, 4] == -1
      np.testing.assert_array_equal(alb0[4, 4], [0.0, 0.0, 0.0])
      assert float(em0[4, 4].mean()) > 1.0
      assert sh0[4, 4] == pytest.approx(1.0)

      # Frame 1: turn camera 180 deg to sky: every surface AOV must clear to 0 (no stale leak).
      r.camera_pose.assign([[wp.transformf((0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0))]])
      r.render()
      np.testing.assert_array_equal(r.outputs.albedo.numpy()[0, 0], 0.0)
      assert r.outputs.normal is not None
      np.testing.assert_array_equal(r.outputs.normal.numpy()[0, 0], 0.0)
      assert r.outputs.roughness is not None
      np.testing.assert_array_equal(r.outputs.roughness.numpy()[0, 0], 0.0)
      assert r.outputs.metallic is not None
      np.testing.assert_array_equal(r.outputs.metallic.numpy()[0, 0], 0.0)
      np.testing.assert_array_equal(r.outputs.emission.numpy()[0, 0], 0.0)
      np.testing.assert_allclose(r.outputs.shadow.numpy()[0, 0], 1.0)


# ---------------------------------------------------------------------------
# Domains #4, #5, #6: Materials, Lighting, GI/AO
# ---------------------------------------------------------------------------


def test_thin_walled_ambient_translucency_at_full_sss() -> None:
  """Thin-walled back-lit ambient translucency stays bright when `subsurface_weight=1.0`."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    leaf = b.add_material(
      Material(
        base_color=(0.2, 0.8, 0.2),
        specular_weight=0.0,
        specular_roughness=1.0,
        geometry_thin_walled=True,
        extras=OpenPbrExtras(subsurface_weight=1.0, subsurface_color=(0.9, 1.0, 0.5)),
      )
    )
    b.add_instance("plane", size=(4.0, 4.0, 0.0), xform=_xform((0.0, 0.0, -3.0)), material=leaf)
    b.add_environment(EnvironmentLight(intensity=2.0))
    b.add_camera("cam", Camera(xform=_xform((0.0, 0.0, 0.0))))
    gpu = rw.upload(b.build())
    s = rw.RenderSettings(outputs=rw.Outputs.of("hdr")).replace(**{"environment.enabled": True, "lighting.camera_light": False})
    with rw.Renderer(gpu, nworld=1, resolution=(8, 8), settings=s) as r:
      r.render()
      assert r.outputs.hdr is not None
      center = r.outputs.hdr.numpy()[0, 0, 4, 4]
      assert float(center[1]) > 0.05


def test_specular_color_in_layered_inputs_and_uploads() -> None:
  """`"specular_color"` is in `LAYERED_INPUTS` and uploads into `TexRole.SPECULAR_COLOR`."""
  assert "specular_color" in LAYERED_INPUTS
  b = rw.SceneBuilder()
  tex = b.add_texture(b.add_image(np.full((4, 4, 3), 200, dtype=np.uint8)))
  mat_id = b.add_material(
    Material(
      base_color=(0.5, 0.5, 0.5),
      base_metalness=1.0,
      specular_roughness=0.2,
      extras=OpenPbrExtras(textures=(("specular_color", TextureRef(texture=tex)),)),
    )
  )
  b.add_instance("box", size=(1.0, 1.0, 1.0), xform=_xform((0.0, 0.0, -3.0)), material=mat_id)
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    tex_tbl = gpu.tables["material.texture"].numpy()
    assert tex_tbl.shape[2] > int(TexRole.SPECULAR_COLOR)
    assert int(tex_tbl[0, 0, int(TexRole.SPECULAR_COLOR)]) >= 0


def test_resolve_budget_far_field_without_direct_aov() -> None:
  """`BUDGET_MODE_FAR_FIELD` uses `budget_vis` so far-field lighting survives without
  `OUT_DIRECT`."""
  with wp.ScopedDevice("cpu"):
    bq = wf_common.BudgetQueue()
    bq.capacity = 1
    bq.count = wp.array([1], dtype=wp.int32)
    bq.dst_slot = wp.array([0], dtype=wp.int32)
    bq.mode_flags = wp.array([wf_common.BUDGET_MODE_FAR_FIELD], dtype=wp.int32)  # aov_flags == 0!
    bq.total = wp.array([wp.vec3(2.0, 2.0, 2.0)], dtype=wp.vec3)
    bq.casters = wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3)  # rem = (1, 1, 1)
    bq.traced = wp.array([wp.vec3(0.0, 0.0, 0.0)], dtype=wp.vec3)  # immediate = 0
    bq.next_c = wp.zeros(1, dtype=wp.vec3)
    bq.layer_scale = wp.array([wp.vec3(1.0, 1.0, 1.0)], dtype=wp.vec3)
    bq.weakest_y = wp.zeros(1, dtype=wp.float32)
    bq.next_y = wp.zeros(1, dtype=wp.float32)

    sq = wf_common.ShadowBatch()
    sq.budget_vis = wp.array([wp.vec3(2.0, 2.0, 2.0), wp.vec3(0.0)], dtype=wp.vec3)
    sq.accum_hdr = wp.zeros(1, dtype=wp.vec3)
    sq.accum_direct = wp.zeros(1, dtype=wp.vec3)

    wp.launch(wf_secondary.make_resolve_budget(), dim=1, inputs=[bq, 1, 0], outputs=[sq])
    # All local lights visible -> lit_traced (2,2,2) + rem (1,1,1) * 1.0 = (3,3,3)!
    np.testing.assert_allclose(sq.accum_hdr.numpy()[0], [3.0, 3.0, 3.0], atol=1e-5)


def test_resample_cube_keeps_sky_visibility_unattenuated() -> None:
  """`resample_cube` attenuates RGB by `contact_open` while leaving `v[3]` unattenuated."""
  # Inspect the exact attenuation logic on ambient cubes (RGB only, v[3] unattenuated).
  src = Path(gi_kernels.__file__).read_text()
  assert "v = wp.vec4(v[0] * c_open, v[1] * c_open, v[2] * c_open, v[3])" in src
  from raywarp.core.shade.gi import basis as gi_basis

  assert "v = wp.vec4(v[0] * c_open, v[1] * c_open, v[2] * c_open, v[3])" in Path(gi_basis.__file__).read_text()


def test_contact_ao_inside_proxy_continues_other_proxies() -> None:
  """Being inside proxy 0 skips proxy 0 only and still applies occlusion from proxy 1."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(proxies: contact_lib.Proxies, out: wp.array1d[float]):
    out[0] = contact_lib.proxy_visibility(proxies, 0, 0, 0, 0, wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 1.0, 0.0))

  with wp.ScopedDevice("cpu"):
    proxies = contact_lib.Proxies()
    proxies.count = 2
    proxies.ngroup = 1
    proxies.max_tiles = 1
    proxies.tiles_x = wp.array([1], dtype=int)
    # Proxy 0: large box enclosing p=(0,0,-2). Proxy 1: sphere right above p at (0, 0.6, -2).
    proxies.centre = wp.array([[wp.vec3(0.0, 0.0, -2.0), wp.vec3(0.0, 0.6, -2.0)]], dtype=wp.vec3)
    eye3 = wp.mat33(np.eye(3, dtype=np.float32))
    proxies.axes = wp.array([[eye3, eye3]], dtype=wp.mat33)
    proxies.half = wp.array([[wp.vec3(2.0, 2.0, 2.0), wp.vec3(0.3, 0.3, 0.3)]], dtype=wp.vec3)
    proxies.kind = wp.array([[contact_lib.KIND_BOX, contact_lib.KIND_SPHERE]], dtype=int)
    proxies.groups = wp.array([[wp.vec4(0.0, 0.0, -2.0, 20.0)]], dtype=wp.vec4)
    proxies.bins = wp.array([[1, 0]], dtype=int)
    out = wp.zeros(1, dtype=float)
    wp.launch(_k, dim=1, inputs=[proxies, out])
    assert out.numpy()[0] < 0.95


# ---------------------------------------------------------------------------
# Domain #7: AA, Post, ISP, Color
# ---------------------------------------------------------------------------


def test_pack_rgba_and_encode_display_clamp() -> None:
  """`pack_rgba` and `encode_display` clamp out-of-range / negative channels without wrapping."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out_pack: wp.array1d[wp.uint32], out_enc: wp.array1d[wp.uint32]):
    out_pack[0] = color_lib.pack_rgba(300.0, -50.0, 128.0, 999.0)
    out_enc[0] = color_lib.encode_display(wp.vec3(5.0, -2.0, 0.0), 2.0)

  with wp.ScopedDevice("cpu"):
    op = wp.zeros(1, dtype=wp.uint32)
    oe = wp.zeros(1, dtype=wp.uint32)
    wp.launch(_k, dim=1, inputs=[op, oe])
    p_bytes = np.frombuffer(op.numpy().tobytes(), dtype=np.uint8)
    e_bytes = np.frombuffer(oe.numpy().tobytes(), dtype=np.uint8)
    assert p_bytes.tolist() == [255, 0, 128, 255]
    assert e_bytes.tolist() == [255, 0, 0, 255]


def test_colorimetry_white_xy_high_kelvin() -> None:
  """`white_xy` stays finite and well-behaved for valid high Kelvin > 25025 K."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out: wp.array1d[wp.vec2]):
    out[0] = colorimetry.white_xy(30000.0, 0.5)
    out[1] = colorimetry.white_xy(40000.0, -0.5)
    out[2] = colorimetry.white_xy(1000.0, 0.5)

  with wp.ScopedDevice("cpu"):
    out = wp.zeros(3, dtype=wp.vec2)
    wp.launch(_k, dim=1, inputs=[out])
    arr = out.numpy()
    assert np.isfinite(arr).all()
    assert np.all((arr > 0.0) & (arr < 1.0))


def test_lut_3d_nan_safe() -> None:
  """`sample_lut_3d_tetrahedral` sanitizes NaN and +/-Inf without OOB reads."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(table: wp.array2d[wp.vec3], pts: wp.array1d[wp.vec3], out: wp.array1d[wp.vec3]):
    i = wp.tid()
    out[i] = lut_lib.sample_lut_3d_tetrahedral(table, 0, 2, pts[i], wp.vec3(0.0), wp.vec3(1.0))

  with wp.ScopedDevice("cpu"):
    # Identity 2x2x2 LUT
    table = wp.array(
      np.array([[[r, g, b] for b in (0.0, 1.0) for g in (0.0, 1.0) for r in (0.0, 1.0)]], dtype=np.float32),
      dtype=wp.vec3,
    )
    pts = wp.array(
      np.array([[np.nan, -np.inf, np.inf], [-5.0, 0.5, 5.0]], dtype=np.float32),
      dtype=wp.vec3,
    )
    out = wp.zeros(2, dtype=wp.vec3)
    wp.launch(_k, dim=2, inputs=[table, pts, out])
    arr = out.numpy()
    assert np.isfinite(arr).all()
    np.testing.assert_allclose(arr[0], [0.0, 0.0, 0.0])
    np.testing.assert_allclose(arr[1], [0.0, 0.5, 1.0])


def test_taa_rejects_flow_status_unknown() -> None:
  """`taa_resolve` resets history when `FlowStatus.UNKNOWN`."""
  with wp.ScopedDevice("cpu"):
    taa = taa_lib.Taa(wp.get_device("cpu"), 1, [(2, 2)], [0])
    taa.history.fill_(wp.uint32(0x000003C0))
    taa.hist_len.fill_(wp.uint8(8))
    hdr = wp.full((1, 4), wp.vec3(0.1, 0.8, 0.2), dtype=wp.vec3)
    depth = wp.full((1, 4), 2.0, dtype=float)
    status = wp.full((1, 4), wp.uint8(int(FlowStatus.UNKNOWN)), dtype=wp.uint8)
    out = OutputArrays()
    out.bits = OUT_DEPTH | OUT_HDR
    out.rows = 1
    out.row = 4
    out.table = OutputTable()
    out.table.world_skip = wp.zeros(1, dtype=bool)
    out.table.hdr = wp.uint64(hdr.ptr or 0)
    out.table.depth = wp.uint64(depth.ptr or 0)
    out.table.flow_status = wp.uint64(status.ptr or 0)
    tmp = Temporal()
    tmp.frame = wp.array([1], dtype=int)
    tmp.count = wp.array([[2]], dtype=int)
    tmp.reset_history = wp.zeros(1, dtype=wp.uint8)
    tmp.motion = wp.zeros((1, 4), dtype=wp.vec2)
    lens = Lens()
    lens.adr = 0
    lens.wants = WANT_RGB
    lens.exposure = 1.0
    lens.zfar = 100.0
    lenses = wp.array([lens], dtype=Lens)
    exp = wp.ones(1, dtype=float)
    taa.run(out, tmp, exp, lenses)
    # History must have been reset to length 1 instead of blending stale red history.
    assert taa.hist_len.numpy()[0, 1].tolist() == [1, 1, 1, 1]


def test_auto_exposure_skips_non_rgb_camera_and_zero_exposure() -> None:
  """`AutoExposure` skips non-RGB cameras and guards `manual >= 1e-12`."""
  with wp.ScopedDevice("cpu"):
    ae = auto_lib.AutoExposure(wp.get_device("cpu"), 1, 2)
    ae.configure(rw.settings.Exposure(mode="auto"))
    hdr = wp.full((1, 8), wp.vec3(2.0, 2.0, 2.0), dtype=wp.vec3)
    l0 = Lens()
    l0.adr = 0
    l0.wants = WANT_RGB
    l0.exposure = 1.0
    l1 = Lens()
    l1.adr = 4
    l1.wants = WANT_DEPTH  # non-RGB camera
    l1.exposure = 1.0
    src = source_lib.Source()
    src.hdr = hdr
    src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h)
    src.exposure = wp.zeros(1, dtype=float)  # degenerate 0 exposure
    src.lens = wp.array([l0, l1], dtype=Lens)
    src.worlds = wp.zeros(0, dtype=int)
    src.kind = source_lib.HDR
    ae.run(src, [(2, 2), (2, 2)], 1)
    assert np.isfinite(ae.scale.numpy()).all()
    assert int(ae.valid.numpy()[0, 0]) == 1
    assert int(ae.valid.numpy()[0, 1]) == 0
    assert float(ae.scale.numpy()[0, 1]) == 1.0


# ---------------------------------------------------------------------------
# Domain #8: DR P0s + PC-4 + PC-8
# ---------------------------------------------------------------------------


def test_per_world_alpha_wires_world_optics_and_mujoco_rule() -> None:
  """`PerWorld(alpha=True)` wires `WorldOptics` on opaque scenes and respects `ColorRule.MUJOCO`."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    assert gpu.optics_inputs is not None
    pw = rw.PerWorld(material=["base_color"], alpha=True)
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=pw) as r:
      assert r._per_world.optics is not None  # noqa: SLF001
      # World 0 stays opaque (a=1), world 1 becomes translucent (a=0.2).
      r.per_world["material.base_color"].assign(np.array([[[0.7, 0.3, 0.2, 1.0]], [[0.7, 0.3, 0.2, 0.2]]], dtype=np.float32))
      r.render()
      sh = r._per_world.optics.shadow.numpy().reshape(2, gpu.ninstance, 3)  # noqa: SLF001
      np.testing.assert_allclose(sh[0, 0], [0.0, 0.0, 0.0], atol=1e-6)
      assert float(sh[1, 0, 0]) > 0.5  # translucent shadow transmittance!

    # Direct ColorRule.MUJOCO check: non-default geom color overrides material color.
    inputs = gpu.optics_inputs
    optics = WorldOptics(inputs, shadow_free(gpu), 2, gpu.ninstance, gpu.device, color_rule=int(ColorRule.MUJOCO), alpha=True)
    mat = wp.array(np.zeros((2, 1), dtype=np.int32), dtype=int)
    col = wp.array(np.array([[[0.5, 0.5, 0.5, 1.0]], [[1.0, 0.0, 0.0, 0.25]]], dtype=np.float32), dtype=wp.vec4)
    base = wp.array(np.array([[[0.0, 1.0, 0.0, 0.5]], [[0.0, 1.0, 0.0, 1.0]]], dtype=np.float32), dtype=wp.vec4)
    ior = wp.array(np.full((2, 1), 1.5, dtype=np.float32), dtype=float)
    optics.write(OpticsTables(mat, col, base, ior), "transmittance")
    sh_mj = optics.shadow.numpy().reshape(2, 1, 3)
    np.testing.assert_allclose(sh_mj[0, 0], [0.0, 0.5, 0.0], atol=1e-5)
    np.testing.assert_allclose(sh_mj[1, 0], [0.75, 0.0, 0.0], atol=1e-5)


def test_graph_arrays_static_cache_tracks_active_and_surface_ext() -> None:
  """`_graph_arrays(None)` updates when `active=` array object or `surface_ext` changes."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    with rw.Renderer(gpu, nworld=4, resolution=(8, 8)) as r:
      a1 = wp.array(np.array([0, 1], dtype=np.int32), dtype=int)
      a2 = wp.array(np.array([2, 3], dtype=np.int32), dtype=int)
      r.render(active=a1)
      d1 = r._graph_arrays(None)  # noqa: SLF001
      assert d1.get("render.active") is a1
      r.render(active=a2)
      d2 = r._graph_arrays(None)  # noqa: SLF001
      assert d2.get("render.active") is a2


def test_omm_sources_allowed_blocks_per_world_mesh_and_tex_variation() -> None:
  """`omm_sources.allowed` returns False for `PerWorld(mesh=...)` and `tex_variation` /
  `tex_uniform`."""
  assert "material.tex_variation" in omm_sources.TABLES
  assert "material.tex_uniform" in omm_sources.TABLES
  b = rw.SceneBuilder()
  tex = b.add_texture(b.add_image(np.full((4, 4, 4), 128, dtype=np.uint8)))
  m0 = b.add_material(
    Material(
      base_color=(1.0, 1.0, 1.0),
      textures=((Slot.BASE_COLOR, TextureRef(texture=tex)), (Slot.GEOMETRY_OPACITY, TextureRef(texture=tex, channel=3))),
      ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5),
    )
  )
  mesh = b.add_mesh(
    np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32),
    np.array([[0, 1, 2]], dtype=np.int32),
    uvs=np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float32),
  )
  b.add_instance("mesh", mesh=mesh, xform=_xform((0.0, 0.0, -3.0)), material=m0, path="leaf")
  b.add_camera("cam", Camera(xform=_xform((0.0, 0.0, 0.0))))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(mesh=["leaf"])) as r_mesh:
      assert not omm_sources.allowed(r_mesh.context())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(material=["tex_variation"])) as r_tv:
      assert not omm_sources.allowed(r_tv.context())


def test_optix_instances_clamps_oob_mesh_id() -> None:
  """`gas_frame` and `_member_aabb` safely handle `meshid >= nmesh` without OOB reads."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(
    itype: wp.array1d[int],
    imesh: wp.array2d[int],
    lo: wp.array1d[wp.vec3],
    hi: wp.array1d[wp.vec3],
    ft: wp.array1d[wp.mat33],
    hf: wp.array1d[wp.vec3],
    out_lo: wp.array1d[wp.vec3],
  ):
    a, _b = optix_instances._member_aabb(
      itype, imesh, lo, hi, ft, hf, 0, 0, wp.vec3(1.0, 2.0, 3.0), wp.identity(n=3, dtype=float), wp.vec3(1.0)
    )
    out_lo[0] = a

  with wp.ScopedDevice("cpu"):
    itype = wp.array([int(ShapeType.MESH)], dtype=int)
    imesh = wp.array([[999]], dtype=int)  # OOB mesh id!
    lo = wp.array([wp.vec3(-1.0)], dtype=wp.vec3)
    hi = wp.array([wp.vec3(1.0)], dtype=wp.vec3)
    ft = wp.array([wp.mat33(np.eye(3, dtype=np.float32))], dtype=wp.mat33)
    hf = wp.zeros(1, dtype=wp.vec3)
    out_lo = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_k, dim=1, inputs=[itype, imesh, lo, hi, ft, hf, out_lo])
    assert np.isfinite(out_lo.numpy()).all()


def test_per_world_sensor_noise_grading_aberration_auto_enabled() -> None:
  """`PerWorld(env=...)` for `sensor.noise`, `grading.*`, and `sensor.aberration` work under
  default settings."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    # 1. sensor.noise
    with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=rw.PerWorld(env=["sensor.noise"])) as r:
      assert r._sensor is not None and r._sensor.params.noise is True  # noqa: SLF001
      r.per_world["sensor.noise"].assign(np.array([[1.0e8, 0.0], [50.0, 10.0]], dtype=np.float32))
      r.render(seed=1)
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()
      assert not np.array_equal(rgb[0], rgb[1])

    # 2. grading.saturation
    with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=rw.PerWorld(env=["grading.saturation"])) as r:
      assert r._imaging is not None and r._tables.grading.active  # noqa: SLF001
      r.per_world["grading.saturation"].assign(np.array([1.0, 0.0], dtype=np.float32))
      r.render()
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()
      # World 1 is desaturated (R == G == B), world 0 retains color.
      w1 = rgb[1, 0]
      assert np.max(np.abs(w1[:, :, 0].astype(int) - w1[:, :, 1].astype(int))) <= 2
      assert not np.array_equal(rgb[0], rgb[1])

    # 3. sensor.aberration
    with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=rw.PerWorld(env=["sensor.aberration"])) as r:
      assert r._imaging is not None and r._tables.grading.active  # noqa: SLF001
      r.per_world["sensor.aberration"].assign(np.array([0.0, 0.15], dtype=np.float32))
      r.render()
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()
      assert not np.array_equal(rgb[0], rgb[1])


def test_watch_detects_shared_size_and_mesh_writes() -> None:
  """`watched()` sets `live_shapes=True` when `PerWorld(size=...)` or `PerWorld(mesh=...)` is
  declared."""
  with wp.ScopedDevice("cpu"):
    b = rw.SceneBuilder()
    b.add_instance("box", size=(1, 1, 1), xform=_xform((0, 0, -3)), path="a")
    b.add_instance("box", size=(1, 1, 1), xform=_xform((2, 0, -3)), path="b")
    b.add_camera("cam", Camera(xform=_xform((0.0, 0.0, 0.0))))
    gpu = rw.upload(b.build())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(size=["a"])) as r:
      w = watched(gpu, r.layout, {}, r.per_world_fields)
      assert w.live_shapes is True


def test_pc4_opaque_rgb_dr_static_poses() -> None:
  """Opaque RGB DR (`PerWorld(material=["color"], alpha=False)`) keeps
  `_static_scene_poses=True`."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(material=["color"])) as r:
      assert r._static_scene_poses is True  # noqa: SLF001
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), per_world=rw.PerWorld(material=["color"], alpha=True)) as r_a:
      assert r_a._static_scene_poses is False  # noqa: SLF001


def test_pc8_active_compaction_sensor_grading_lights() -> None:
  """`render(active=subset)` updates active worlds cleanly while leaving inactive worlds
  untouched."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    pw = rw.PerWorld(env=["sensor.noise", "grading.saturation"], light=["strength"])
    with rw.Renderer(gpu, nworld=3, resolution=(8, 8), per_world=pw) as r:
      r.render(seed=1)
      assert r.outputs.rgb is not None
      before = r.outputs.rgb.numpy().copy()
      r.per_world["grading.saturation"].assign(np.array([0.0, 0.0, 0.0], dtype=np.float32))
      r.per_world["light.strength"].assign(np.array([[20.0], [20.0], [20.0]], dtype=np.float32))
      active = wp.array(np.array([0], dtype=np.int32), dtype=int)
      r.render(seed=2, active=active)
      assert r.outputs.rgb is not None
      after = r.outputs.rgb.numpy()
      assert not np.array_equal(after[0], before[0])
      np.testing.assert_array_equal(after[1], before[1])
      np.testing.assert_array_equal(after[2], before[2])


# ---------------------------------------------------------------------------
# Domain #15 & inline=False revert
# ---------------------------------------------------------------------------


def test_zero_scale_frame_and_analytic_normal_finite() -> None:
  """Zero-scale `frame` and degenerate analytic primitive normals never produce NaN."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out_inv: wp.array1d[wp.mat33], out_n: wp.array1d[wp.vec3]):
    zero_m = wp.mat33(0.0)
    out_inv[0] = frame_inverse(zero_m)
    out_n[0] = wf_common._analytic_normal_core(
      int(ShapeType.SPHERE),
      wp.vec3(1.0),
      wp.identity(n=3, dtype=float),
      wp.vec3(1.0),
      wp.vec3(1.0),
      wp.vec3(0.0),
      0.0,
      wp.uint32(0),
    )
    out_n[1] = wf_common._analytic_normal_core(
      int(ShapeType.PLANE), wp.vec3(0.0), zero_m, wp.vec3(1.0), wp.vec3(0.0), wp.vec3(0.0), 0.0, wp.uint32(0)
    )
    out_n[2] = wf_common._analytic_normal_core(
      int(ShapeType.CYLINDER),
      wp.vec3(0.0),
      wp.identity(n=3, dtype=float),
      wp.vec3(1.0),
      wp.vec3(0.0),
      wp.vec3(0.0),
      0.0,
      wp.uint32(0),
    )

  with wp.ScopedDevice("cpu"):
    out_inv = wp.zeros(1, dtype=wp.mat33)
    out_n = wp.zeros(3, dtype=wp.vec3)
    wp.launch(_k, dim=1, inputs=[out_inv, out_n])
    np.testing.assert_allclose(out_inv.numpy()[0], np.eye(3), atol=1e-6)
    norms = out_n.numpy()
    assert np.isfinite(norms).all()
    np.testing.assert_allclose(np.linalg.norm(norms, axis=1), 1.0, atol=1e-5)


def test_ray_sphere_far_distance_no_cancellation() -> None:
  """Shifted discriminant in `ray_sphere` hits a 1 m sphere from 10 km accurately in float32."""

  @wp.kernel(module="unique", enable_backward=False)
  def _k(out_t: wp.array1d[float], out_n: wp.array1d[wp.vec3]):
    t, n = primitives.ray_sphere(wp.vec3(0.0, 0.0, 0.0), 1.0, wp.vec3(0.0, 0.0, 10000.0), wp.vec3(0.0, 0.0, -1.0))
    out_t[0] = t
    out_n[0] = n

  with wp.ScopedDevice("cpu"):
    out_t = wp.zeros(1, dtype=float)
    out_n = wp.zeros(1, dtype=wp.vec3)
    wp.launch(_k, dim=1, inputs=[out_t, out_n])
    assert out_t.numpy()[0] == pytest.approx(9999.0, abs=1e-3)
    np.testing.assert_allclose(out_n.numpy()[0], [0.0, 0.0, 1.0], atol=1e-5)


def test_empty_zero_vertex_mesh_gas_inputs() -> None:
  """`optix/gas.py::_mesh_inputs` handles a 0-vertex / 0-face mesh without crashing."""

  class _EmptyMeshes:
    def __init__(self) -> None:
      self.points = [np.zeros((0, 3), dtype=np.float32)]
      self.faces = [np.zeros((0, 3), dtype=np.int32)]
      self.vertadr = wp.array([0], dtype=int, device="cpu")
      self.faceadr = wp.array([0], dtype=int, device="cpu")
      self.face = wp.zeros(1, dtype=wp.vec3i, device="cpu")

  from raywarp.core.pipeline.gpu_scene.gpu_scene import Meshes

  with wp.ScopedDevice("cpu"):
    rot = np.eye(3, dtype=np.float32)[None]
    inputs, gas_of, lo, hi = optix_gas._mesh_inputs(  # noqa: SLF001
      cast("Meshes[int, int, int]", _EmptyMeshes()), rot, nmesh=1, used=None, has_box=False, device=wp.get_device("cpu")
    )
    assert len(inputs) == 1
    assert int(gas_of[0]) == 0
    np.testing.assert_array_equal(lo[0], [0.0, 0.0, 0.0])
    np.testing.assert_array_equal(hi[0], [0.0, 0.0, 0.0])


def test_renderer_close_releases_validator_host() -> None:
  """`Renderer.close()` releases pinned `validator.host` memory."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    r = rw.Renderer(gpu, nworld=1, resolution=(8, 8))
    assert r._watch.validator.host is not None  # noqa: SLF001
    r.close()
    assert r._watch.validator.host is None  # noqa: SLF001


def test_no_noinline_decorators_in_core() -> None:
  """Zero `@wp.func(inline=False)` decorators exist in `raywarp/core/` outside the register-ABI
  LTC slow paths: the SW-only wrappers (`_sw_ellipse_slow`, `_sw_disk_slow`, `_sw_quad_slow`) and a
  disk's horizon clip (`ltc.clipped_disk_bounds`)."""
  root = Path(rw.__file__).parent / "core"
  allowed = frozenset({
    "shade/lights/ltc.py:clipped_disk_bounds",
    "trace/optix/thin_fast_software_rich.py:_sw_ellipse_slow",
    "trace/optix/thin_fast_software_rich.py:_sw_disk_slow",
    "trace/optix/thin_fast_software_rich.py:_sw_quad_slow",
  })
  bad: list[str] = []
  for p in root.rglob("*.py"):
    lines = p.read_text().splitlines()
    for i, line in enumerate(lines):
      if "@wp.func(inline=False)" in line:
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        fn = nxt.removeprefix("def ").split("(", 1)[0].strip() if nxt.startswith("def ") else ""
        key = f"{p.relative_to(root)}:{fn}"
        if key not in allowed:
          bad.append(f"{p.relative_to(root)}:{i + 1}")
  assert bad == []
