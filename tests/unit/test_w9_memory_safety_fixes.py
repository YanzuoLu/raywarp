"""Regression tests for W9 memory-safety, UAF, OOB, int32 overflow, and crash fixes (P0 & P1)."""

from __future__ import annotations

import subprocess
import sys
import types
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.kernels import native
from raywarp.core.kernels.abi.structs import Lens, OutputArrays
from raywarp.core.kernels.abi.tables import in_table
from raywarp.core.outputs import bboxes, ground_truth
from raywarp.core.pipeline.textures.compressed import _prepare_u8_device_flat, encode_bc4_gpu, encode_bc7_gpu
from raywarp.core.pipeline.worlds import optics
from raywarp.core.pipeline.worlds import tables as world_tables
from raywarp.core.post.decals import Decal, DecalPass
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.trace.accel import meshes as accel_meshes
from raywarp.core.trace.accel import nodes as accel_nodes
from raywarp.core.trace.rays import camera
from raywarp.formats.usd.materials.mdl import bake as mdl_bake
from raywarp.formats.usd.materials.mdl import baker as mdl_baker
from raywarp.formats.usd.materials.mdl import dag as mdl_dag
from raywarp.formats.usd.materials.mdl import load as mdl_load
from raywarp.formats.usd.materials.mdl import sdk as mdl_sdk
from raywarp.integrations.isaaclab import session as isaac_session
from raywarp.integrations.newton.binding import BindingTables, NewtonBinding, StateView, WorldColors
from raywarp.integrations.newton.deformables import ParticleMeshes, ParticleRows
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder
from raywarp.scene.images.mips import _encode_color, linear_to_srgb_u8
from raywarp.settings import Outputs

wp.init()
CPU = wp.get_device("cpu")


def _simple_scene() -> rw.GpuScene:
  """Minimal 1-sphere scene with 1 light and 1 camera on CPU."""
  b = SceneBuilder()
  m0 = b.add_material(Material(base_color=(0.7, 0.3, 0.2)))
  b.add_instance(InstanceKind.SPHERE, size=(0.3, 0.3, 0.3), material=m0)
  b.add_light(Light.sun((0.2, 0.3, -0.9), illuminance=3.0))
  cam_m = np.eye(4, dtype=np.float32)[:3]
  cam_m[:, 3] = (0.0, 0.0, 2.0)
  b.add_camera("cam0", Camera(xform=cam_m, focal_length=28.0))
  return rw.upload(b.build(), device="cpu")


# ---------------------------------------------------------------------------
# P0-1: compressed.py _prepare_u8_device_flat lifetime / UAF
# ---------------------------------------------------------------------------


def test_p0_1_compressed_prepare_u8_device_flat_pins_lifetime() -> None:
  """`_prepare_u8_device_flat` keeps the contiguous buffer alive so subsequent allocations cannot
  reuse its memory while async BC encoders read it."""
  img = wp.full((4, 4, 4), 42, dtype=wp.uint8, device="cpu")
  sliced = img[:, :2, :]  # non-contiguous -> allocates temporary contiguous copy
  flat, h, w, c, dev = _prepare_u8_device_flat(sliced, 3, device="cpu")
  assert (h, w, c) == (4, 2, 4)
  assert dev == CPU
  assert flat._ref is not None  # noqa: SLF001

  clobber = wp.full((32,), 99, dtype=wp.uint8, device="cpu")
  assert flat.ptr != clobber.ptr
  np.testing.assert_array_equal(flat.numpy(), np.full(32, 42, dtype=np.uint8))

  # End-to-end encode on non-contiguous views produces valid packed blocks.
  bc4 = encode_bc4_gpu(sliced[:, :, 0], device="cpu")
  bc7 = encode_bc7_gpu(sliced, device="cpu")
  assert bc4.shape == (1, 2)
  assert bc7.shape == (1, 4)


# ---------------------------------------------------------------------------
# P0-2: sensor/effects.py vec2h + vec2f motion support (TAA/SVGF + Sensor)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  ("sensor_cfg", "outs"),
  [
    (rw.settings.Sensor(noise=True), Outputs.of("rgb")),
    (rw.settings.Sensor(vignette=(-0.5, 0.0, 0.0)), Outputs.of("rgb")),
    (rw.settings.Sensor(motion_blur=0.5), Outputs.of("rgb", "motion")),
    (rw.settings.Sensor(rolling_shutter=0.3), Outputs.of("rgb", "motion")),
    (rw.settings.Sensor(noise=True, motion_blur=0.4), Outputs.of("rgb", "motion")),
  ],
)
def test_p0_2_taa_plus_sensor_with_vec2h_motion(sensor_cfg: rw.settings.Sensor, outs: Outputs) -> None:
  """TAA (internal `vec2h` motion when user omits `outputs.motion`, `vec2f` when requested) + any
  Sensor pixel/motion effect renders cleanly without dtype mismatch crashes."""
  gpu = _simple_scene()
  cfg = rw.RenderSettings.balanced().replace(
    {
      "outputs": outs,
      "aa.mode": "taa",
      "sensor": sensor_cfg,
      "performance.traversal": "software",
      "gi.enabled": False,
    }
  )
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(16, 16), settings=cfg) as r:
    assert r._buffers.motion is not None  # noqa: SLF001
    if outs.motion is None:
      assert wp.types.types_equal(r._buffers.motion.dtype, wp.vec2h)  # noqa: SLF001
    out1 = r.render()
    out2 = r.render()
    assert out1.rgb is not None and out2.rgb is not None
    arr = out2.rgb.numpy()
    assert arr.shape[:4] == (1, 1, 16, 16)
    assert arr.shape[4] in (3, 4)


def test_p0_2_sensor_motion_blur_accepts_vec2h_motion_directly() -> None:
  """`Sensor.run` with `reads_motion=True` (`motion_blur > 0`) handles FP16 `wp.vec2h` motion
  buffers directly without dtype errors."""
  gpu = _simple_scene()
  cfg = rw.RenderSettings.balanced().replace(
    {
      "outputs": Outputs.of("rgb"),
      "aa.mode": "taa",
      "performance.traversal": "software",
      "gi.enabled": False,
    }
  )
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(16, 16), settings=cfg) as r:
    r.render()
    motion_h = r._buffers.motion  # noqa: SLF001
    assert motion_h is not None and wp.types.types_equal(motion_h.dtype, wp.vec2h)
    sn = sensor_effects.Sensor(CPU, nworld=1, sizes=[(16, 16)])
    mb_cfg = rw.RenderSettings.balanced().replace(
      {"outputs": Outputs.of("rgb", "motion"), "sensor": rw.settings.Sensor(motion_blur=0.5)}
    )
    sn.configure(mb_cfg, per_world=False)
    ctx = r.context(full_res=True)
    frame = r._frame(None)  # noqa: SLF001
    sn.run(
      r._buffers.struct(ctx.output_tables()),  # noqa: SLF001
      ctx.camera_struct(frame),
      seed=wp.zeros(1, dtype=wp.int32, device=CPU),
      motion=motion_h,
      world={name: r._per_world.renderer_field(name) for name in sensor_effects.PER_WORLD_FIELDS},  # noqa: SLF001
      skip=r._tables.world_skip,  # noqa: SLF001
    )


def test_p0_2_svgf_plus_sensor_noise() -> None:
  """SVGF (internal `vec2h` motion) + `Sensor(noise=True)` renders cleanly."""
  gpu = _simple_scene()
  cfg = rw.RenderSettings.balanced().replace(
    {
      "outputs": Outputs.of("rgb"),
      "post.denoiser": "svgf",
      "sensor": rw.settings.Sensor(noise=True),
      "performance.traversal": "software",
      "gi.enabled": False,
    }
  )
  with rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(16, 16), settings=cfg) as r:
    out = r.render()
    assert out.rgb is not None


def test_p0_2_sensor_reads_motion_requires_motion_buffer() -> None:
  """`Sensor.run(..., motion=None)` raises `ValueError` when motion effects are enabled."""
  sn = sensor_effects.Sensor(CPU, nworld=1, sizes=[(8, 8)])
  cfg = rw.RenderSettings.balanced().replace({"sensor": rw.settings.Sensor(motion_blur=0.5)})
  sn.configure(cfg, per_world=False)
  assert sn.reads_motion is True
  with pytest.raises(ValueError, match="motion buffer"):
    sn.run(
      OutputArrays(),
      cast("sensor_effects.Cameras", None),
      seed=wp.zeros(1, dtype=wp.int32, device=CPU),
      motion=None,
      world={},
      skip=wp.zeros(1, dtype=bool, device=CPU),
    )


# ---------------------------------------------------------------------------
# P0-3 & P1-8: decals.py multi-cam intrinsics OOB + % 0 / validation guards
# ---------------------------------------------------------------------------


def test_p0_3_decals_batched_ncam2_no_intrinsics_warp_debug() -> None:
  """`DecalPass.apply_batched_flat` with `ncam=2`, `cam_intrinsics=None`, `conservative_flags=0`
  must pass under `wp.config.mode='debug'` (previously aborted with axis-1 OOB in array.h:458)."""
  code = r"""
import numpy as np
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.post.decals import Decal, DecalPass

dev = wp.get_device("cpu")
nworld, ncam, w, h = 2, 2, 16, 16
dp = DecalPass(dev, nworld * ncam, w, h)
d = Decal()
d.center = wp.vec3(0.0, 0.0, 0.0)
d.axis_x = wp.vec3(0.5, 0.0, 0.0)
d.axis_y = wp.vec3(0.0, 0.5, 0.0)
d.axis_z = wp.vec3(0.0, 0.0, 0.5)
d.color = wp.vec4(1.0, 0.0, 0.0, 1.0)
d.roughness = -1.0
decals = wp.array([d], dtype=Decal, device=dev).reshape((1, 1))
cam_pos = wp.array([[[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]], dtype=wp.vec3, device=dev)
cam_rot = wp.array([[np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)]], dtype=wp.mat33, device=dev)
cam_fovy = wp.array([[45.0, 45.0]], dtype=float, device=dev)
lenses = []
for ci in range(ncam):
  ln = Lens()
  ln.adr = ci * w * h
  ln.wants = WANT_RGB
  lenses.append(ln)
lens_arr = wp.array(lenses, dtype=Lens, device=dev)
sensor_sizes = wp.zeros(ncam, dtype=wp.vec2, device=dev)
conservative = wp.zeros(ncam, dtype=int, device=dev)
pos = wp.zeros((nworld, ncam * w * h), dtype=wp.vec3, device=dev)
nrm = wp.full((nworld, ncam * w * h), wp.vec3(0.0, 0.0, 1.0), dtype=wp.vec3, device=dev)
col = wp.zeros((nworld, ncam * w * h), dtype=wp.vec3, device=dev)
dp.apply_batched_flat(
  decals,
  cam_pos=cam_pos,
  cam_rot=cam_rot,
  cam_fovy_deg=cam_fovy,
  lens=lens_arr,
  sensor_sizes=sensor_sizes,
  conservative_flags=conservative,
  ncam=ncam,
  position=pos,
  normal=nrm,
  color_buf=col,
  cam_intrinsics=None,
)
assert float(col.numpy().max()) > 0.5
print("DECAL_DEBUG_OK")
"""
  res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "DECAL_DEBUG_OK" in res.stdout


def test_p1_8_decals_empty_and_bounds_validation() -> None:
  """Empty 0-row decals, 0-element `world_skip`, invalid `ncam`, and oversized `worlds` do not
  trap on `% 0` or write OOB."""
  dp = DecalPass(CPU, 2, 8, 8)
  pos = wp.zeros((2, 8, 8), dtype=wp.vec3, device=CPU)
  nrm = wp.zeros((2, 8, 8), dtype=wp.vec3, device=CPU)
  col = wp.zeros((2, 8, 8), dtype=wp.vec3, device=CPU)
  cam_pos = wp.zeros((1,), dtype=wp.vec3, device=CPU)
  cam_rot = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device=CPU)
  cam_fovy = wp.array([45.0], dtype=float, device=CPU)

  # 0-row decals: early-return no-op (never `% 0`).
  empty_decals = wp.zeros((0, 1), dtype=Decal, device=CPU)
  dp.apply(empty_decals, cam_pos=cam_pos, cam_rot=cam_rot, cam_fovy_deg=cam_fovy, position=pos, normal=nrm, color_buf=col)

  # 0-element world_skip: safely treated as disabled (never `% 0`).
  d = Decal()
  d.color = wp.vec4(1.0, 0.0, 0.0, 1.0)
  one_decal = wp.array([d], dtype=Decal, device=CPU).reshape((1, 1))
  dp.apply(
    one_decal,
    cam_pos=cam_pos,
    cam_rot=cam_rot,
    cam_fovy_deg=cam_fovy,
    position=pos,
    normal=nrm,
    color_buf=col,
    world_skip=wp.zeros(0, dtype=wp.bool, device=CPU),
  )

  # Invalid nunit > self.nworld raises ValueError.
  with pytest.raises(ValueError, match="out of range"):
    dp.apply(
      one_decal,
      cam_pos=cam_pos,
      cam_rot=cam_rot,
      cam_fovy_deg=cam_fovy,
      position=pos,
      normal=nrm,
      color_buf=col,
      worlds=wp.zeros(4, dtype=int, device=CPU),
    )

  # Invalid ncam < 1 in apply_batched_flat raises ValueError.
  with pytest.raises(ValueError, match="ncam must be >= 1"):
    dp.apply_batched_flat(
      one_decal,
      cam_pos=wp.zeros((1, 1), dtype=wp.vec3, device=CPU),
      cam_rot=wp.zeros((1, 1), dtype=wp.mat33, device=CPU),
      cam_fovy_deg=wp.zeros((1, 1), dtype=float, device=CPU),
      lens=wp.zeros(1, dtype=Lens, device=CPU),
      sensor_sizes=wp.zeros(1, dtype=wp.vec2, device=CPU),
      conservative_flags=wp.zeros(1, dtype=int, device=CPU),
      ncam=0,
      position=wp.zeros((2, 64), dtype=wp.vec3, device=CPU),
      normal=wp.zeros((2, 64), dtype=wp.vec3, device=CPU),
      color_buf=wp.zeros((2, 64), dtype=wp.vec3, device=CPU),
    )


# ---------------------------------------------------------------------------
# P0-4: optics.py 0-material NULL deref guard
# ---------------------------------------------------------------------------


def test_p0_4_optics_zero_material_scene_no_null_deref() -> None:
  """`compose_optics` on a 0-material scene (`specular_ior`/`material_base_color` shape `(1, 0)`,
  `ptr=None`) with `instance_material = 0` must not dereference NULL."""
  medium = wp.zeros(1, dtype=wp.vec4, device=CPU)
  volume = wp.zeros(1, dtype=wp.int32, device=CPU)
  see_alpha = wp.full(1, -1.0, dtype=float, device=CPU)
  transmissive = wp.zeros(1, dtype=wp.int32, device=CPU)
  doubled = wp.zeros(2, dtype=wp.int32, device=CPU)
  closed = wp.zeros(2, dtype=wp.int32, device=CPU)
  chord = wp.zeros(2, dtype=float, device=CPU)
  no_shadow = wp.zeros(2, dtype=wp.int32, device=CPU)

  inst_mat = wp.array([[0, -1]], dtype=int, device=CPU)
  inst_col = wp.full((1, 2), wp.vec4(0.5, 0.5, 0.5, 1.0), dtype=wp.vec4, device=CPU)
  base_col = wp.zeros((1, 0), dtype=wp.vec4, device=CPU)
  spec_ior = wp.zeros((1, 0), dtype=float, device=CPU)
  assert base_col.ptr is None and spec_ior.ptr is None

  shadow_out = wp.zeros(2, dtype=wp.vec3, device=CPU)
  optics_out = wp.zeros((2, 3), dtype=wp.vec4, device=CPU)
  twosided_out = wp.zeros(2, dtype=int, device=CPU)

  wp.launch(
    optics.compose_optics,
    dim=(1, 2),
    inputs=[
      medium,
      volume,
      see_alpha,
      transmissive,
      doubled,
      closed,
      chord,
      no_shadow,
      inst_mat,
      inst_col,
      base_col,
      spec_ior,
      0,
      0,
      1,
    ],
    outputs=[shadow_out, optics_out, twosided_out],
    device=CPU,
  )
  np.testing.assert_allclose(shadow_out.numpy(), 0.0)


# ---------------------------------------------------------------------------
# P0-5: in_table edge cases & mesh_get(0) / mesh_query_ray(0) guards
# ---------------------------------------------------------------------------


def test_p0_5_in_table_and_null_mesh_handle_guards() -> None:
  """`in_table(0, 0) == -1`, `in_table(-1, 5) == -1`, and NULL mesh handle `0` returns clean miss
  in `nodes`, `meshes`, `ground_truth`, and `bboxes`."""

  @wp.kernel(module="unique", module_options={"extra_build_options": accel_nodes.BUILD_OPTIONS})
  def _probe(
    mesh_ids: wp.array1d[wp.uint64],
    mesh_nodes: wp.array1d[wp.uint64],
    out_i: wp.array1d[int],
    out_f: wp.array1d[float],
  ):
    out_i[0] = in_table(0, 0)
    out_i[1] = in_table(-1, 5)
    out_i[2] = in_table(2, 5)
    out_i[3] = in_table(9, 5)
    d, _n, _u, _v, _f, _m = accel_meshes.ray_mesh_with_bvh(
      mesh_ids,
      mesh_nodes,
      0,
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
      False,
      wp.uint64(0),
    )
    out_f[0] = d
    any_hit = accel_meshes.ray_mesh_with_bvh_anyhit(
      mesh_ids,
      mesh_nodes,
      0,
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
      wp.uint64(0),
    )
    out_i[4] = 1 if any_hit else 0
    q = native.mesh_closest(
      wp.uint64(0), wp.uint64(0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, -1.0), 10.0, -1, False, wp.uint64(0)
    )
    out_f[1] = q.t
    out_i[5] = (
      1
      if native.mesh_any(
        wp.uint64(0), wp.uint64(0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.0, 0.0, -1.0), 10.0, -1, wp.uint64(0)
      )
      else 0
    )

  mesh_ids = wp.zeros(1, dtype=wp.uint64, device=CPU)
  mesh_nodes = wp.zeros(1, dtype=wp.uint64, device=CPU)
  out_i = wp.zeros(6, dtype=int, device=CPU)
  out_f = wp.zeros(2, dtype=float, device=CPU)
  wp.launch(_probe, dim=1, inputs=[mesh_ids, mesh_nodes], outputs=[out_i, out_f], device=CPU)
  vals_i = out_i.numpy().tolist()
  vals_f = out_f.numpy().tolist()
  assert vals_i == [-1, -1, 2, 4, 0, 0]
  assert vals_f == [-1.0, -1.0]

  # Verify ground_truth._local_box with empty mesh_half and bboxes._hit_prepared_instance (bvh=0).
  @wp.kernel(module="unique")
  def _probe_gt_bbox(
    inst: ground_truth.Instances,
    blas: bboxes._BlasTable,
    out_ok: wp.array1d[int],
  ):
    lo, hi = ground_truth._local_box(inst, 0, 0)
    hit_mesh = bboxes._hit_prepared_instance(
      wp.static(int(ShapeType.MESH)),
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.identity(3, dtype=float),
      1.0,
      wp.vec3(1.0),
      0,
      blas,
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
    )
    hit_hf = bboxes._hit_prepared_instance(
      wp.static(int(ShapeType.HFIELD)),
      wp.vec3(0.0),
      wp.identity(3, dtype=float),
      wp.identity(3, dtype=float),
      1.0,
      wp.vec3(1.0),
      0,
      blas,
      wp.vec3(0.0, 0.0, 1.0),
      wp.vec3(0.0, 0.0, -1.0),
      10.0,
    )
    out_ok[0] = 1 if (lo == wp.vec3(0.0) and hi == wp.vec3(0.0) and not hit_mesh and not hit_hf) else 0

  inst = ground_truth.Instances()
  inst.shape = wp.array([int(ShapeType.MESH)], dtype=int, device=CPU)
  inst.size = wp.ones((1, 1), dtype=wp.vec3, device=CPU)
  inst.mesh = wp.zeros((1, 1), dtype=int, device=CPU)
  inst.mesh_centre = wp.zeros(0, dtype=wp.vec3, device=CPU)
  inst.mesh_half = wp.zeros(0, dtype=wp.vec3, device=CPU)
  inst.hfield_half = wp.zeros(0, dtype=wp.vec3, device=CPU)
  inst.pose_slot = wp.zeros(1, dtype=int, device=CPU)
  inst.pos = wp.zeros((1, 1), dtype=wp.vec3, device=CPU)
  inst.rot = wp.zeros((1, 1), dtype=wp.mat33, device=CPU)
  inst.shared_pos = wp.zeros(1, dtype=wp.vec3, device=CPU)
  inst.shared_rot = wp.zeros(1, dtype=wp.mat33, device=CPU)
  inst.compact = False

  blas = bboxes._BlasTable()
  blas.mesh_bvh = wp.zeros(1, dtype=wp.uint64, device=CPU)
  blas.hfield_bvh = wp.zeros(1, dtype=wp.uint64, device=CPU)

  out_ok = wp.zeros(1, dtype=int, device=CPU)
  wp.launch(_probe_gt_bbox, dim=1, inputs=[inst, blas], outputs=[out_ok], device=CPU)
  assert int(out_ok.numpy()[0]) == 1


# ---------------------------------------------------------------------------
# P0-6: Renderer.close() synchronizes CUDA device before teardown
# ---------------------------------------------------------------------------


def test_p0_6_renderer_close_syncs_cuda_before_destroying_resources(monkeypatch: pytest.MonkeyPatch) -> None:
  """`Renderer.close()` calls `wp.synchronize_device(self.device)` BEFORE destroying CUDA graphs
  and backend buffers when `device.is_cuda` is True."""
  gpu = _simple_scene()
  cfg = rw.RenderSettings.balanced().replace({"performance.traversal": "software", "gi.enabled": False})
  r = rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(8, 8), settings=cfg)

  events: list[str] = []

  class _FakeCudaDevice:
    is_cuda = True

  fake_dev = _FakeCudaDevice()
  r.device = fake_dev  # pyrefly: ignore[bad-assignment]

  class _SpyGraphs:
    def clear(self) -> None:
      events.append("graphs.clear")

  r._graphs = _SpyGraphs()  # noqa: SLF001  # pyrefly: ignore[bad-assignment]

  orig_backend_close = r._backend.close  # noqa: SLF001

  def _spy_backend_close() -> None:
    events.append("backend.close")
    orig_backend_close()

  monkeypatch.setattr(r._backend, "close", _spy_backend_close)  # noqa: SLF001
  monkeypatch.setattr(wp, "synchronize_device", lambda dev: events.append(f"sync:{dev is fake_dev}"))

  r.close()
  assert events[:3] == ["sync:True", "graphs.clear", "backend.close"]


# ---------------------------------------------------------------------------
# P0-7 & P0-8: MDL NULL SWIG handle guards & sdk.LOCK in SdkBaker.__exit__
# ---------------------------------------------------------------------------


def test_p0_7_mdl_null_swig_handle_guards() -> None:
  """`mdl/bake._bake`, `mdl/dag.Dag.bake_uniform`, and `mdl/load.compile_material` fail cleanly
  when SWIG returns NULL / invalid handles instead of dereferencing NULL."""

  class _BadTile:
    def is_valid_interface(self) -> bool:
      return True

    def get_data_numpy(self) -> None:
      return None

  class _BadCanvas:
    def is_valid_interface(self) -> bool:
      return True

    def get_tile(self) -> _BadTile:
      return _BadTile()

  class _FakeBaker:
    def is_valid_interface(self) -> bool:
      return True

    def get_pixel_type(self) -> str:
      return "Color"

    def bake_texture(self, *_args: object) -> int:
      return 0

  api_null_canvas = types.SimpleNamespace(
    images=types.SimpleNamespace(create_canvas=lambda *_a: None),
    distiller=types.SimpleNamespace(create_baker=lambda *_a: _FakeBaker()),
    bake_on_cpu=None,
  )
  assert (
    mdl_bake._bake(api_null_canvas, _FakeBaker(), (0.0, 1.0, 0.0, 1.0), 4)  # noqa: SLF001  # pyrefly: ignore[bad-argument-type]
    is None
  )

  api_null_view = types.SimpleNamespace(
    images=types.SimpleNamespace(create_canvas=lambda *_a: _BadCanvas()),
    distiller=types.SimpleNamespace(create_baker=lambda *_a: _FakeBaker()),
    bake_on_cpu=None,
  )
  assert (
    mdl_bake._bake(api_null_view, _FakeBaker(), (0.0, 1.0, 0.0, 1.0), 4)  # noqa: SLF001  # pyrefly: ignore[bad-argument-type]
    is None
  )

  dag = object.__new__(mdl_dag.Dag)
  dag.api = api_null_view  # pyrefly: ignore[bad-assignment]
  dag.material = None  # pyrefly: ignore[bad-assignment]
  assert dag.bake_uniform("surface") is None

  # compile_material with NULL execution context or NULL IMaterial_instance
  class _ValidCall:
    def is_valid_interface(self) -> bool:
      return True

    def get_interface(self, _iface: object) -> None:
      return None

  class _ValidCtx:
    def is_valid_interface(self) -> bool:
      return True

    def set_option(self, *_a: object) -> int:
      return 0

  class _Rc:
    value = 0

  fn = types.SimpleNamespace(create_function_call=lambda _args, _rc: _ValidCall())
  session_null_ctx = types.SimpleNamespace(
    api=types.SimpleNamespace(
      bindings=types.SimpleNamespace(ReturnCode=_Rc, IMaterial_instance=object),
      factory=types.SimpleNamespace(create_execution_context=lambda: None),
      instance_compilation=0,
    )
  )
  err_ctx = mdl_load.compile_material(session_null_ctx, fn, None, 1.0)  # pyrefly: ignore[bad-argument-type]
  assert isinstance(err_ctx, str) and "execution context" in err_ctx

  session_null_inst = types.SimpleNamespace(
    api=types.SimpleNamespace(
      bindings=types.SimpleNamespace(ReturnCode=_Rc, IMaterial_instance=object),
      factory=types.SimpleNamespace(create_execution_context=lambda: _ValidCtx()),
      instance_compilation=0,
    )
  )
  err_inst = mdl_load.compile_material(session_null_inst, fn, None, 1.0)  # pyrefly: ignore[bad-argument-type]
  assert isinstance(err_inst, str) and "IMaterial_instance" in err_inst


def test_p0_8_sdk_baker_exit_releases_handles_under_sdk_lock(monkeypatch: pytest.MonkeyPatch) -> None:
  """`SdkBaker.__exit__` clears `conversions` and `bakes.jobs` strictly inside `sdk.LOCK`."""
  held = [False]
  clear_states: list[bool] = []

  class _SpyLock:
    def __enter__(self) -> None:
      held[0] = True

    def __exit__(self, *_a: object) -> None:
      held[0] = False

  class _SpyDict(dict):
    def clear(self) -> None:
      clear_states.append(held[0])
      super().clear()

  monkeypatch.setattr(mdl_sdk, "LOCK", _SpyLock())
  baker = mdl_baker.SdkBaker()
  baker.conversions = _SpyDict({("k",): object()})
  baker.bakes.jobs = _SpyDict({("j",): object()})
  baker.__exit__(None, None, None)
  assert clear_states == [True, True]


# ---------------------------------------------------------------------------
# P0-9: Newton binding & deformables host/device validation
# ---------------------------------------------------------------------------


def test_p0_9_newton_binding_validates_body_q_shape_color_and_particles() -> None:
  """`NewtonBinding` raises `ValueError` for missing/short `body_q`, `shape_color`, or
  `shape_transform`, and `ParticleMeshes.gather` validates `ParticleRows` and `vert` width."""
  body = np.array([[0, 2]], dtype=np.int32)
  local = np.zeros((1, 2, 7), dtype=np.float32)
  local[..., 6] = 1.0
  shape = np.array([[0, 3]], dtype=np.int32)
  world = np.array([[0, 0]], dtype=np.int32)
  tables = BindingTables(body=body, local=local, shape=shape, world=world)
  colors = WorldColors(
    shape_color=wp.zeros(2, dtype=wp.vec3, device=CPU),  # too short for shape index 3!
    ids=np.array([0, 1], dtype=np.int32),
    tint=np.array([True, True], dtype=bool),
    base=np.ones((2, 4), dtype=np.float32),
  )
  binding = NewtonBinding(tables, nsource=1, device=CPU, shape_transform=None, share=False, colors=colors)
  poses = binding.allocate(1, np.array([0, 1], dtype=np.int64), device=CPU)

  # 1. body_q=None with dynamic body index 2 -> ValueError (must NOT pass 1-element _no_bodies)
  state_none = types.SimpleNamespace(body_q=None, particle_q=None)
  with pytest.raises(ValueError, match="body_q is None"):
    binding.write(poses, StateView(state_none))  # pyrefly: ignore[bad-argument-type]

  # 2. body_q shorter than max_body (2 entries for body index 2) -> ValueError
  state_short = types.SimpleNamespace(body_q=wp.zeros(2, dtype=wp.transformf, device=CPU), particle_q=None)
  with pytest.raises(ValueError, match="has 2 bodies"):
    binding.write(poses, StateView(state_short))  # pyrefly: ignore[bad-argument-type]

  # 3. Valid body_q (3 entries), but shape_color too short (2 entries for shape 3) -> ValueError
  state_ok_body = types.SimpleNamespace(body_q=wp.zeros(3, dtype=wp.transformf, device=CPU), particle_q=None)
  with pytest.raises(ValueError, match="shape_color has 2 entries"):
    binding.write(poses, StateView(state_ok_body))  # pyrefly: ignore[bad-argument-type]

  # 4. ParticleMeshes.gather validates vert width & negative ParticleRows
  pm = ParticleMeshes(parts=(), init_vert=np.zeros((4, 3), dtype=np.float32), rows=ParticleRows(0, 4, 4, 1))
  with pytest.raises(ValueError, match="vert width"):
    pm.gather(
      wp.zeros(4, dtype=wp.vec3, device=CPU),
      wp.zeros((1, 2), dtype=wp.vec3, device=CPU),
      world_indices=None,
      world_offsets=None,
      root=wp.transform_identity(),
      empty_ids=wp.zeros(1, dtype=wp.int32, device=CPU),
      empty_offsets=wp.zeros(1, dtype=wp.vec3, device=CPU),
    )


# ---------------------------------------------------------------------------
# P1-5: Contact AO multi-world broadcast pose OOB
# ---------------------------------------------------------------------------


def test_p1_5_contact_ao_broadcast_pose_multiworld_warp_debug() -> None:
  """`contact.gather_kernel`, `score_proxies_kernel`, and `gather_compact_kernel` wrap axis-0 of
  broadcast `(1, N)` poses and cameras cleanly under `wp.config.mode='debug'`."""
  code = r"""
import numpy as np
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp._base.types import ColorRule, ShapeType
from raywarp.core.shade.ao import contact

dev = wp.get_device("cpu")
nworld, ncam, ninst = 4, 2, 2
inst_type = wp.array([int(ShapeType.SPHERE), int(ShapeType.BOX)], dtype=int, device=dev)
inst_mesh = wp.full((1, ninst), -1, dtype=int, device=dev)
inst_size = wp.full((1, ninst), wp.vec3(0.3, 0.3, 0.3), dtype=wp.vec3, device=dev)
inst_mat = wp.full((1, ninst), -1, dtype=int, device=dev)
inst_col = wp.full((1, ninst), wp.vec4(1.0, 1.0, 1.0, 1.0), dtype=wp.vec4, device=dev)
mat_base = wp.full((1, 1), wp.vec4(1.0, 1.0, 1.0, 1.0), dtype=wp.vec4, device=dev)
vis_slot = wp.zeros(ninst, dtype=int, device=dev)
inst_vis = wp.ones((1, ninst), dtype=int, device=dev)
mesh_c = wp.zeros(1, dtype=wp.vec3, device=dev)
mesh_h = wp.zeros(1, dtype=wp.vec3, device=dev)
mesh_r = wp.zeros(1, dtype=int, device=dev)
kinds = wp.array([contact.KIND_SPHERE, contact.KIND_BOX], dtype=int, device=dev)

# Broadcast (1, N) poses & (1, 1) cameras with nworld=4, ncam=2!
inst_pos = wp.array([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=wp.vec3, device=dev)
inst_rot = wp.array([[np.eye(3, dtype=np.float32), np.eye(3, dtype=np.float32)]], dtype=wp.mat33, device=dev)
cam_pos = wp.array([[[0.0, 0.0, 3.0]]], dtype=wp.vec3, device=dev)
cam_rot = wp.array([[np.eye(3, dtype=np.float32)]], dtype=wp.mat33, device=dev)
ids = wp.array([0, 1], dtype=int, device=dev)
cols = wp.array([0, 1], dtype=int, device=dev)
ref = wp.zeros(nworld, dtype=wp.vec3, device=dev)
reach_lim = wp.array([wp.vec3(1.0e9, 1.0e9, 0.0)], dtype=wp.vec3, device=dev)

centre = wp.zeros((nworld, ncam * ninst), dtype=wp.vec3, device=dev)
cr2 = wp.zeros((nworld, ncam * ninst), dtype=wp.vec4, device=dev)
axes = wp.zeros((nworld, ncam * ninst), dtype=wp.mat33, device=dev)
half = wp.zeros((nworld, ncam * ninst), dtype=wp.vec3, device=dev)
er = wp.zeros((nworld, ncam * ninst), dtype=float, device=dev)
kind_out = wp.zeros((nworld, ncam * ninst), dtype=int, device=dev)

wp.launch(
  contact.gather_kernel,
  dim=(nworld, ncam, ninst),
  inputs=[
    int(ColorRule.TINT), inst_type, inst_mesh, inst_size, inst_mat, inst_col, mat_base,
    vis_slot, mesh_c, mesh_h, mesh_r, kinds, inst_vis, inst_pos, inst_rot, cam_pos, cam_rot,
    0, ids, cols, ninst, ref, reach_lim,
  ],
  outputs=[centre, cr2, axes, half, er, kind_out],
  device=dev,
)
hist = wp.zeros((nworld, ncam, contact._SCORE_BUCKETS), dtype=wp.int32, device=dev)
wp.launch(
  contact.score_proxies_kernel,
  dim=(nworld, ncam, ninst),
  inputs=[
    int(ColorRule.TINT), inst_type, inst_mesh, inst_size, inst_mat, inst_col, mat_base,
    vis_slot, mesh_c, mesh_h, mesh_r, inst_vis, inst_pos, inst_rot, cam_pos, cam_rot,
    0, ids, cols, ref, reach_lim,
  ],
  outputs=[hist],
  device=dev,
)
cutoff = wp.zeros((nworld, ncam), dtype=wp.vec2i, device=dev)
write_idx = wp.zeros((nworld, ncam), dtype=wp.int32, device=dev)
wp.launch(
  contact.gather_compact_kernel,
  dim=(nworld, ncam, ninst),
  inputs=[
    int(ColorRule.TINT), inst_type, inst_mesh, inst_size, inst_mat, inst_col, mat_base,
    vis_slot, mesh_c, mesh_h, mesh_r, kinds, inst_vis, inst_pos, inst_rot, cam_pos, cam_rot,
    0, ids, cols, ninst, cutoff, ref, reach_lim,
  ],
  outputs=[write_idx, centre, cr2, axes, half, er, kind_out],
  device=dev,
)
assert int(write_idx.numpy().min()) == ninst
print("CONTACT_AO_DEBUG_OK")
"""
  res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "CONTACT_AO_DEBUG_OK" in res.stdout


# ---------------------------------------------------------------------------
# P1-7: tsr.py dynamic_mask broadcast axis-0 OOB
# ---------------------------------------------------------------------------


def test_p1_7_tsr_dynamic_mask_broadcast_warp_debug() -> None:
  """`tsr_analysis_lr` with `nworld=3` and a `(1, 1)` placeholder `tmp.dynamic_mask` must not
  OOB on axis 0 under `wp.config.mode='debug'`."""
  code = r"""
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR
from raywarp.core.kernels.abi.structs import WANT_RGB, Lens, OutputArrays
from raywarp.core.post.aa import tsr
from raywarp.core.post.temporal.state import Temporal

dev = wp.get_device("cpu")
nworld, rw, rh = 3, 4, 4
npix = rw * rh

hdr = wp.zeros((nworld, npix), dtype=wp.vec3, device=dev)
depth = wp.ones((nworld, npix), dtype=float, device=dev)
flow_st = wp.zeros((nworld, npix), dtype=wp.uint8, device=dev)

lr_out = OutputArrays()
tbl = lr_out.table
tbl.world_skip = wp.zeros(1, dtype=bool, device=dev)
tbl.hdr = wp.uint64(hdr.ptr or 0)
tbl.depth = wp.uint64(depth.ptr or 0)
tbl.flow_status = wp.uint64(flow_st.ptr or 0)
lr_out.table = tbl
lr_out.bits = OUT_HDR | OUT_DEPTH
lr_out.rows = nworld
lr_out.row = npix

ln = Lens()
ln.adr = 0
ln.wants = WANT_RGB
ln.exposure = 1.0
lens = wp.array([ln], dtype=Lens, device=dev)
worlds = wp.zeros(0, dtype=int, device=dev)
exp = wp.ones(1, dtype=float, device=dev)
auto_scale = wp.ones((1, 1), dtype=float, device=dev)

tmp = Temporal()
tmp.frame = wp.zeros(nworld, dtype=int, device=dev)
tmp.count = wp.zeros((nworld, 1), dtype=int, device=dev)
tmp.gz = wp.zeros((1, 1, 1), dtype=wp.float16, device=dev)
tmp.motion = wp.zeros((nworld, npix), dtype=wp.vec2, device=dev)
tmp.motion16 = wp.zeros((1, 1), dtype=wp.vec2h, device=dev)
tmp.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=dev)
tmp.dynamic_mask = wp.ones((1, 1), dtype=wp.uint8, device=dev)  # (1, 1) placeholder!
tmp.flags = 0

lr_instab = wp.zeros((nworld, 2, npix), dtype=wp.vec4h, device=dev)
lr_mu = wp.zeros((nworld, npix), dtype=wp.vec3h, device=dev)
lr_sigma = wp.zeros((nworld, npix), dtype=wp.vec3h, device=dev)
lr_mv_dil = wp.zeros((nworld, npix), dtype=wp.vec2h, device=dev)
lr_struct = wp.zeros((nworld, npix), dtype=wp.vec4h, device=dev)
lr_flags = wp.zeros((nworld, npix), dtype=wp.vec4h, device=dev)

wp.launch(
  tsr.tsr_analysis_lr,
  dim=(nworld, npix),
  inputs=[lr_out, tmp, exp, auto_scale, lens, worlds, 0, 0, 0, rw, rh],
  outputs=[lr_instab, lr_mu, lr_sigma, lr_mv_dil, lr_struct, lr_flags],
  device=dev,
)
assert float(lr_flags.numpy()[2, 0, 3]) > 0.5  # world 2 read dynamic_mask[2 % 1, 0] == 1 cleanly!
print("TSR_DYNMASK_DEBUG_OK")
"""
  res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "TSR_DYNMASK_DEBUG_OK" in res.stdout


# ---------------------------------------------------------------------------
# P1-14: mips.py NaN / Inf sanitization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_p1_14_linear_to_srgb_u8_sanitizes_nan_and_inf(dtype: type[np.floating]) -> None:
  """`linear_to_srgb_u8` and `_encode_color` sanitize NaN/+Inf/-Inf instead of raising
  `IndexError: index -2147483648 is out of bounds`."""
  vals = np.array([np.nan, -np.inf, -0.5, 0.0, 0.5, 1.0, 2.0, np.inf], dtype=dtype)
  out = linear_to_srgb_u8(vals)
  assert out.dtype == np.uint8
  assert out[0] == 0
  assert out[1] == 0
  assert out[2] == 0
  assert out[3] == 0
  assert 180 <= int(out[4]) <= 190
  assert out[5] == 255
  assert out[6] == 255
  assert out[7] == 255

  enc_lin = _encode_color(vals.astype(np.float32), "linear")
  assert enc_lin.dtype == np.uint8
  assert enc_lin[0] == 0 and enc_lin[7] == 255


# ---------------------------------------------------------------------------
# P1-4: camera.thread_ids int64 arithmetic (no int32 overflow at large nray)
# ---------------------------------------------------------------------------


def test_p1_4_camera_thread_ids_no_int32_overflow() -> None:
  """`camera.thread_ids` computes `(i - first) * nray + j` in int64 so `nray = 100_000_000`
  with `i = 25` (`25 * 100M > 2^31`) does not wrap negative."""

  @wp.kernel(module="unique")
  def _probe(order: wp.int32, out: wp.array1d[wp.int32]):
    w, r = camera.thread_ids(order, wp.int32(32), wp.int32(100_000_000), wp.int32(25), wp.int32(12345))
    out[0] = w
    out[1] = r

  out = wp.zeros(2, dtype=wp.int32, device=CPU)
  wp.launch(_probe, dim=1, inputs=[int(camera.RenderOrder.WORLD)], outputs=[out], device=CPU)
  w, r = out.numpy().tolist()
  expected_flat = 25 * 100_000_000 + 12345
  assert r == expected_flat // 32
  assert w == expected_flat % 32


# ---------------------------------------------------------------------------
# P1-13: raw-ptr views pin `_ref`
# ---------------------------------------------------------------------------


def test_p1_13_raw_ptr_views_retain_owner_reference() -> None:
  """`worlds/tables._components` and `isaaclab/session.flat`/`column` attach `_ref` to keep the
  parent allocation alive."""
  src = wp.ones((2, 4), dtype=wp.vec3, device=CPU)
  comp = world_tables._components(src)  # noqa: SLF001
  assert comp._ref is src  # noqa: SLF001

  arr = wp.ones((2, 2, 4, 4), dtype=wp.vec3, device=CPU)
  f = isaac_session.flat(arr, wp.vec3, 4)
  assert f._ref is arr  # noqa: SLF001
  col = isaac_session.column(arr, wp.vec3, 2, 2, 1)
  assert col._ref is arr  # noqa: SLF001


# ---------------------------------------------------------------------------
# P1-15: device.py launch_bands serialized in wp.config.mode='debug' (no SIGSEGV)
# ---------------------------------------------------------------------------


def test_p1_15_launch_bands_debug_mode_no_segfault(tmp_path) -> None:
  """`launch_bands` serializes CPU launches when `wp.config.mode == 'debug'` so debug-mode
  bounds-checking tests never SIGSEGV inside Warp's `hooks.forward`."""
  code = r"""
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp.core.pipeline.platform.device import launch_bands

@wp.kernel
def _fill(offset: int, out: wp.array1d[int]):
  i = wp.tid()
  out[offset + i] = offset + i

dev = wp.get_device("cpu")
n = 16384
out = wp.zeros(n, dtype=int, device=dev)
calls = []

def _band(a: int, b: int) -> None:
  calls.append((a, b))
  wp.launch(_fill, dim=b - a, inputs=[a], outputs=[out], device=dev)

launch_bands(_fill.module, device=dev, n=n, launch=_band, min_band=64, per_core=4)
assert calls == [(0, n)], f"expected single serialized band in debug mode, got {calls}"
assert int(out.numpy()[-1]) == n - 1
print("LAUNCH_BANDS_DEBUG_OK")
"""
  # A file, not `python -c`: Warp reads kernel source via `inspect` (3.12 keeps no `-c` source).
  script = tmp_path / "launch_bands_debug.py"
  script.write_text(code)
  res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "LAUNCH_BANDS_DEBUG_OK" in res.stdout
