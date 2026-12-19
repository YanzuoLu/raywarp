"""Targeted regression tests for Wavefront/OptiX/Non-RTX codegen, CUDA-graph safety,
thread-safety, startup warmup, resolve, and profiler hardening."""

from __future__ import annotations

from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import ShapeType
from raywarp.core.build.variants import resolve
from raywarp.core.trace.accel import bounds, nodes, ordered
from raywarp.core.trace.accel.packed import PackedNodes
from raywarp.core.trace.optix import accel as optix_accel
from raywarp.core.trace.optix import thin_optix, wavefront
from raywarp.core.trace.optix.context import DeviceContext, OptixObject
from raywarp.core.trace.optix.device.thin_programs import ThinLaunchParams
from raywarp.core.trace.rays import camera as cam_rays
from raywarp.core.trace.software_backend import SoftwareBackend

# ---------------------------------------------------------------------------
# 1. Constant-index Shepperd quaternion parity vs wp.quat_from_matrix
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _test_quat_parity_kernel(
  mats: wp.array1d[wp.mat33],
  q_fast: wp.array1d[wp.quat],
  q_ref: wp.array1d[wp.quat],
):
  i = wp.tid()
  m = mats[i]
  q_fast[i] = cam_rays._quat_from_mat33(m)
  q_ref[i] = wp.quat_from_matrix(m)


@wp.kernel(module="unique", enable_backward=False)
def _test_slerp_pose_kernel(
  p0: wp.array1d[wp.vec3],
  r0: wp.array1d[wp.mat33],
  p1: wp.array1d[wp.vec3],
  r1: wp.array1d[wp.mat33],
  ts: wp.array1d[wp.float32],
  out_p: wp.array1d[wp.vec3],
  out_r: wp.array1d[wp.mat33],
):
  i = wp.tid()
  pos, rot = cam_rays.slerp_camera_pose(p0[i], r0[i], p1[i], r1[i], ts[i])
  out_p[i] = pos
  out_r[i] = rot


def _rot_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
  a = np.asarray(axis, np.float64)
  a = a / float(np.sqrt(np.sum(a * a)))
  c, s = np.cos(angle), np.sin(angle)
  x, y, z = a
  return np.array(
    [
      [c + x * x * (1 - c), x * y * (1 - c) - z * s, x * z * (1 - c) + y * s],
      [y * x * (1 - c) + z * s, c + y * y * (1 - c), y * z * (1 - c) - x * s],
      [z * x * (1 - c) - y * s, z * y * (1 - c) + x * s, c + z * z * (1 - c)],
    ],
    dtype=np.float32,
  )


def _xform_look_at(pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  eye = np.asarray(pos, np.float64)
  fwd = np.asarray(target, np.float64) - eye
  fwd = fwd / float(np.sqrt(np.sum(fwd * fwd)))
  up = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
  right = np.cross(fwd, up)
  right = right / float(np.sqrt(np.sum(right * right)))
  cam_up = np.cross(right, fwd)
  rot = np.column_stack([right, cam_up, -fwd]).astype(np.float32)
  return np.c_[rot, np.asarray(pos, np.float32)]


def test_quat_from_mat33_and_slerp_parity() -> None:
  """Constant-index Shepperd helper matches `wp.quat_from_matrix` across all 4 branches."""
  rng = np.random.default_rng(42)
  # Exercise all 4 Shepperd branches: tr >= 0, m00 max, m11 max, m22 max, plus random SO(3).
  rot_list = [
    np.eye(3, dtype=np.float32),
    _rot_axis_angle(np.array([1.0, 0.0, 0.0]), np.pi),
    _rot_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi),
    _rot_axis_angle(np.array([0.0, 0.0, 1.0]), np.pi),
    _rot_axis_angle(np.array([1.0, 0.2, -0.1]), np.pi - 0.05),
    _rot_axis_angle(np.array([-0.1, 1.0, 0.2]), np.pi - 0.05),
    _rot_axis_angle(np.array([0.2, -0.1, 1.0]), np.pi - 0.05),
  ]
  for _ in range(48):
    axis = rng.normal(size=3)
    angle = float(rng.uniform(0.0, np.pi))
    rot_list.append(_rot_axis_angle(axis, angle))
  mats = np.stack(rot_list, axis=0)
  n = len(rot_list)

  d_mats = wp.array(mats, dtype=wp.mat33, device="cpu")
  d_fast = wp.zeros(n, dtype=wp.quat, device="cpu")
  d_ref = wp.zeros(n, dtype=wp.quat, device="cpu")
  wp.launch(_test_quat_parity_kernel, dim=n, inputs=[d_mats], outputs=[d_fast, d_ref], device="cpu")

  qf = d_fast.numpy()
  qr = d_ref.numpy()
  dots = np.abs(np.sum(qf * qr, axis=1))
  assert np.all(dots > 1.0 - 1.0e-5), f"min |dot| = {dots.min()}"

  # Also verify slerp_camera_pose endpoints and midpoint orthonormality.
  p0 = wp.array(np.zeros((3, 3), np.float32), dtype=wp.vec3, device="cpu")
  p1 = wp.array(np.tile(np.array([[2.0, -4.0, 6.0]], np.float32), (3, 1)), dtype=wp.vec3, device="cpu")
  r0 = wp.array(np.tile(np.eye(3, dtype=np.float32), (3, 1, 1)), dtype=wp.mat33, device="cpu")
  r_end = _rot_axis_angle(np.array([0.0, 1.0, 0.0]), np.pi * 0.75)
  r1 = wp.array(np.tile(r_end, (3, 1, 1)), dtype=wp.mat33, device="cpu")
  ts = wp.array(np.array([0.0, 0.5, 1.0], np.float32), dtype=wp.float32, device="cpu")
  out_p = wp.zeros(3, dtype=wp.vec3, device="cpu")
  out_r = wp.zeros(3, dtype=wp.mat33, device="cpu")
  wp.launch(_test_slerp_pose_kernel, dim=3, inputs=[p0, r0, p1, r1, ts], outputs=[out_p, out_r], device="cpu")

  op = out_p.numpy()
  or_ = out_r.numpy()
  np.testing.assert_allclose(op[0], [0.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(op[1], [1.0, -2.0, 3.0], atol=1e-6)
  np.testing.assert_allclose(op[2], [2.0, -4.0, 6.0], atol=1e-6)
  np.testing.assert_allclose(or_[0], np.eye(3), atol=1e-5)
  np.testing.assert_allclose(or_[2], r_end, atol=1e-5)
  np.testing.assert_allclose(or_[1] @ or_[1].T, np.eye(3), atol=1e-5)


# ---------------------------------------------------------------------------
# 2. bounds.world_aabb negative size safety
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False)
def _test_bounds_kernel(
  gtypes: wp.array1d[int],
  pos: wp.array1d[wp.vec3],
  rot: wp.array1d[wp.mat33],
  size: wp.array1d[wp.vec3],
  lo_out: wp.array1d[wp.vec3],
  hi_out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  lo, hi = bounds.world_aabb(gtypes[i], pos[i], rot[i], size[i])
  lo_out[i] = lo
  hi_out[i] = hi


def test_world_aabb_negative_size_never_inverts() -> None:
  """Negative per-world `instance.size` never produces inverted (`lower > upper`) AABBs, while
  `ShapeType.PLANE` preserves its `size <= 0 -> INFINITE_PLANE` rule."""
  shapes = [
    int(ShapeType.SPHERE),
    int(ShapeType.CAPSULE),
    int(ShapeType.PLANE),
    int(ShapeType.ELLIPSOID),
    int(ShapeType.CYLINDER),
    int(ShapeType.HFIELD),
    int(ShapeType.BOX),
    int(ShapeType.MESH),
    int(ShapeType.SDF),
  ]
  n = len(shapes)
  rot = _rot_axis_angle(np.array([1.0, 2.0, 3.0]), 0.9)
  d_types = wp.array(np.array(shapes, np.int32), dtype=int, device="cpu")
  d_pos = wp.array(np.tile(np.array([[1.0, -2.0, 3.0]], np.float32), (n, 1)), dtype=wp.vec3, device="cpu")
  d_rot = wp.array(np.tile(rot, (n, 1, 1)), dtype=wp.mat33, device="cpu")
  d_size = wp.array(np.tile(np.array([[-0.5, -1.2, -0.8]], np.float32), (n, 1)), dtype=wp.vec3, device="cpu")
  d_lo = wp.zeros(n, dtype=wp.vec3, device="cpu")
  d_hi = wp.zeros(n, dtype=wp.vec3, device="cpu")
  wp.launch(_test_bounds_kernel, dim=n, inputs=[d_types, d_pos, d_rot, d_size], outputs=[d_lo, d_hi], device="cpu")

  lo = d_lo.numpy()
  hi = d_hi.numpy()
  assert np.all(lo <= hi), f"inverted AABBs found: lo={lo}, hi={hi}"
  for i, s in enumerate(shapes):
    ext = hi[i] - lo[i]
    assert np.all(ext > 0.0), f"shape {s} had non-positive extent {ext}"
  plane_idx = shapes.index(int(ShapeType.PLANE))
  assert np.max(hi[plane_idx] - lo[plane_idx]) >= bounds.INFINITE_PLANE


# ---------------------------------------------------------------------------
# 3. 32-bit ordered BVH stack handles inline & indirect (>16-prim) leaves
# ---------------------------------------------------------------------------


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _test_ordered_ref_roundtrip(
  halves: wp.uint64,
  lefts: wp.array1d[int],
  rights: wp.array1d[int],
  leaves: wp.array1d[int],
  slots: wp.array1d[int],
  out_left: wp.array1d[int],
  out_right: wp.array1d[int],
  out_leaf: wp.array1d[int],
):
  i = wp.tid()
  ref = nodes.pack_ordered_ref(lefts[i], rights[i], leaves[i], slots[i])
  out_left[i] = nodes.ordered_ref_left(halves, ref)
  out_right[i] = nodes.ordered_ref_right(halves, ref)
  out_leaf[i] = nodes.ordered_ref_leaf(ref)


@wp.kernel(module="unique", enable_backward=False, module_options={"extra_build_options": nodes.BUILD_OPTIONS})
def _walk_all_ordered(tree_id: wp.uint64, h_ptr: wp.uint64, counts: wp.array1d[int]):
  c = ordered.Cursor()
  s = ordered.NearStack()
  org = wp.vec3(-10.0, 0.5, 0.5)
  rcp = nodes.reciprocal(wp.vec3(1.0, 0.0, 0.0))
  ordered.start_ordered(c, tree_id, h_ptr, 0, org, rcp, 100.0)
  p = ordered.next_ordered(c, s, org, rcp, 100.0)
  while p >= 0:
    counts[p] += 1
    p = ordered.next_ordered(c, s, org, rcp, 100.0)


def test_ordered_32bit_ref_inline_and_indirect_leaves() -> None:
  """32-bit `pack_ordered_ref` round-trips inner nodes, 1..16-prim inline leaves, and >16-prim
  indirect leaves through `ordered_ref_left/right/leaf`."""
  lo = np.zeros((40, 3), dtype=np.float32)
  hi = np.ones((40, 3), dtype=np.float32)
  lo[0] = [-5.0, 0.0, 0.0]
  hi[0] = [-4.0, 1.0, 1.0]
  bvh = wp.Bvh(wp.array(lo, dtype=wp.vec3, device="cpu"), wp.array(hi, dtype=wp.vec3, device="cpu"), constructor="sah")
  packed = PackedNodes(wp.array([bvh.id], dtype=wp.uint64, device="cpu"), meshes=False)
  halves_ptr = wp.uint64(int(packed.host_addresses[0]))

  lefts = wp.array(np.array([12345, 7, 100], np.int32), dtype=int, device="cpu")
  rights = wp.array(np.array([0, 8, 116], np.int32), dtype=int, device="cpu")
  leaves = wp.array(np.array([0, 1, 1], np.int32), dtype=int, device="cpu")
  slots = wp.array(np.array([0, 0, 0], np.int32), dtype=int, device="cpu")
  ol = wp.zeros(3, dtype=int, device="cpu")
  orr = wp.zeros(3, dtype=int, device="cpu")
  oleaf = wp.zeros(3, dtype=int, device="cpu")
  wp.launch(
    _test_ordered_ref_roundtrip,
    dim=3,
    inputs=[halves_ptr, lefts, rights, leaves, slots],
    outputs=[ol, orr, oleaf],
    device="cpu",
  )
  np.testing.assert_array_equal(ol.numpy(), [12345, 7, 100])
  np.testing.assert_array_equal(orr.numpy(), [0, 8, 116])
  np.testing.assert_array_equal(oleaf.numpy(), [0, 1, 1])

  counts = wp.zeros(40, dtype=int, device="cpu")
  wp.launch(_walk_all_ordered, dim=1, inputs=[bvh.id, halves_ptr], outputs=[counts], device="cpu")
  np.testing.assert_array_equal(counts.numpy(), np.ones(40, dtype=np.int32))


# ---------------------------------------------------------------------------
# 4. Clearcoat 64x64 reflection queue zero overflow
# ---------------------------------------------------------------------------


def test_clearcoat_64x64_reflection_queue_zero_overflow(monkeypatch: pytest.MonkeyPatch) -> None:
  """Full-screen 64x64 clearcoat + glossy surface sizes `reflect_queue` for >= 2*p_batch so
  neither top nor bottom half reflections are dropped."""
  # Force Wavefront so this Wavefront-specific reflection queue test exercises `reflect_queue`
  # rather than the SW BALANCED inline fast tier (`sw_fast_pbr_refl`).
  monkeypatch.setattr(wavefront, "can_use_sw_inline_fast", lambda *_a, **_kw: False)
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=_xform_look_at((0.0, -3.0, 0.0), (0.0, 0.0, 0.0))))
  # Full-screen clearcoat metallic wall facing the camera, plus a bright red wall behind camera.
  m_coat = b.add_material(
    rw.Material(
      base_color=(0.6, 0.6, 0.7),
      base_metalness=0.9,
      specular_roughness=0.05,
      coat_weight=1.0,
      coat_roughness=0.05,
    )
  )
  m_ref = b.add_material(
    rw.Material(base_color=(1.0, 0.1, 0.1), emission_color=(1.0, 0.1, 0.1), emission_luminance=3.0)
  )
  b.add_instance("box", material=m_coat, size=(5.0, 0.1, 5.0), xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]])
  b.add_instance(
    "box", material=m_ref, size=(8.0, 0.1, 8.0), xform=np.c_[np.eye(3, dtype=np.float32), [0.0, -6.0, 0.0]]
  )
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=_xform_look_at((0.0, -2.0, 2.0), (0.0, 0.0, 0.0)))
  )

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build())
  settings = rw.RenderSettings().replace(**{"performance.traversal": "software"})
  with rw.Renderer(scene, nworld=1, resolution=(64, 64), settings=settings) as r:
    out = r.render()
    assert out.rgb is not None
    rgb = out.rgb.numpy()[0, 0].astype(np.float32) / 255.0
    backend = cast(SoftwareBackend, r._backend)  # noqa: SLF001
    wf = backend._wavefront  # noqa: SLF001
    assert wf is not None
    assert wf.scratch.rq_cap >= 2 * 64 * 64
    queued = int(wf.scratch.reflect_queue.count.numpy()[0])
    assert queued > 64 * 64, f"expected > 1 reflection/pixel for clearcoat, got {queued}"
    assert queued <= wf.scratch.reflect_queue.capacity
    top_r = float(rgb[:32, :, 0].mean())
    bot_r = float(rgb[32:, :, 0].mean())
    assert top_r > 0.25 and bot_r > 0.25
    assert abs(top_r - bot_r) < 0.05


# ---------------------------------------------------------------------------
# 5. resolve: DynamicTextureBank auto-textures & switched tinted_shadows
# ---------------------------------------------------------------------------


def test_resolve_auto_textures_with_declared_material_texture() -> None:
  """Declaring per-world `material.texture` under `surfaces.textures='auto'` enables textures and
  all 5 base map roles even when the uploaded scene has zero initial textures."""
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=_xform_look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("sphere", material=m, size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 3.0]])
  )
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  s = rw.RenderSettings()
  f_plain = resolve._surfaces(s, gpu, frozenset(), frozenset(), alpha=False)  # noqa: SLF001
  assert f_plain["textures"] is False
  assert f_plain["base_color_map"] is False

  f_dyn = resolve._surfaces(s, gpu, frozenset({"material.texture"}), frozenset(), alpha=False)  # noqa: SLF001
  assert f_dyn["textures"] is True
  assert f_dyn["base_color_map"] is True
  assert f_dyn["normal_map"] is True
  assert f_dyn["orm_map"] is True
  assert f_dyn["emissive_map"] is True
  # PC-2: opaque scenes with PerWorld(material=["texture"]) must NOT force opacity_map=True.
  assert f_dyn["opacity_map"] is False

  f_dyn_alpha = resolve._surfaces(s, gpu, frozenset({"material.texture"}), frozenset(), alpha=True)  # noqa: SLF001
  assert f_dyn_alpha["opacity_map"] is True


def test_resolve_tinted_shadows_for_switched_transmissive_material() -> None:
  """Declaring per-world `instance.material` enables `tinted_shadows` when an unused scene
  material has tinted transmittance."""
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=_xform_look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m_opaque = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_material(
    rw.Material(
      base_color=(1.0, 0.1, 0.1),
      transmission_weight=1.0,
      transmission_color=(1.0, 0.1, 0.1),
      specular_ior=1.5,
    )
  )
  b.add_instance("sphere", material=m_opaque, size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 3.0]])
  )
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  s = rw.RenderSettings().replace(**{"shadows.translucent": "transmittance"})
  f_static = resolve._shadows(s, gpu, frozenset(), frozenset(), casters=1, glossy=0)  # noqa: SLF001
  assert f_static["tinted_shadows"] is False

  f_switched = resolve._shadows(s, gpu, frozenset({"instance.material"}), frozenset(), casters=1, glossy=0)  # noqa: SLF001
  assert f_switched["translucent_shadows"] is True
  assert f_switched["tinted_shadows"] is True


# ---------------------------------------------------------------------------
# 6. OptixThinPipeline capture slot pre-alloc, _build cleanup, job non-poisoning
# ---------------------------------------------------------------------------


def test_optix_thin_pipeline_preallocates_capture_slot_and_cleans_up_on_build_error(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """Eager `launch()` pre-allocates `(program, len(chunks), -1, -1)` so first capture never
  calls `wp.zeros`; `_build` failure destroys already-owned handles; failed PTX job is popped."""
  pipe = object.__new__(thin_optix.OptixThinPipeline)
  pipe.device = wp.get_device("cpu")
  pipe._destroyed = False
  pipe._owned = []
  pipe.pipelines = {"__raygen__primary_pinhole": cast(OptixObject, SimpleNamespace(handle=1))}
  pipe.sbts = {}
  pipe._raygen_records = {}
  pipe._params_size = thin_optix.thin_programs.thin_params_size()
  pipe._params_buf = {}
  pipe._stored = {}
  pipe._eager_slot = None
  traced: list[tuple[str, int, tuple[str, int, int, int]]] = []
  monkeypatch.setattr(
    pipe,
    "_trace_slot",
    lambda _stream, prog, cnt, slot: traced.append((prog, cnt, slot)),
  )
  monkeypatch.setattr(thin_optix.params_lib, "store_inputs", lambda _p: (wp.vec2ui(0, 0), 4, -1))
  monkeypatch.setattr(thin_optix, "struct_bytes", lambda _p: b"\x00" * 16)
  monkeypatch.setattr(wp, "launch", lambda *_a, **_k: None)
  monkeypatch.setattr(wp, "get_stream", lambda _d: None)

  cap_flag = [False]
  monkeypatch.setattr(
    thin_optix,
    "device_caps",
    lambda _d: SimpleNamespace(capturing=lambda: cap_flag[0]),
  )
  params = ThinLaunchParams()
  params.world_offset = 0
  params.ray_offset = 0

  pipe.launch("__raygen__primary_pinhole", params, 100)
  cap_slot = ("__raygen__primary_pinhole", 1, -1, -1)
  assert cap_slot in pipe._params_buf
  pre_buf = pipe._params_buf[cap_slot]

  cap_flag[0] = True
  orig_zeros = wp.zeros

  def _forbid_zeros(*_a: object, **_k: object) -> object:
    raise AssertionError("wp.zeros must not be called mid-capture")

  monkeypatch.setattr(wp, "zeros", _forbid_zeros)
  cut_calls: list[tuple[str, int]] = []
  pipe.launch("__raygen__primary_pinhole", params, 100, cut_fn=lambda _p, prog, cnt: cut_calls.append((prog, cnt)))
  monkeypatch.setattr(wp, "zeros", orig_zeros)
  assert pipe._params_buf[cap_slot] is pre_buf
  assert cut_calls == [("__raygen__primary_pinhole", 100)]

  destroyed_ids: list[int] = []

  class _FakeObj:
    def __init__(self, hid: int) -> None:
      self.handle = hid

    def destroy(self) -> None:
      destroyed_ids.append(self.handle)
      self.handle = 0

  with monkeypatch.context() as mp:
    mp.setattr(
      thin_optix,
      "_get_thin_ptx_and_module",
      lambda _ctx, _dev, **_kw: (b"ptx", cast(OptixObject, _FakeObj(999))),
    )

    def _failing_build(
      self_p: thin_optix.OptixThinPipeline, _ctx: DeviceContext, _scene: optix_accel.OptixScene
    ) -> None:
      self_p._owned.append(cast(OptixObject, _FakeObj(101)))
      self_p._owned.append(cast(OptixObject, _FakeObj(102)))
      raise RuntimeError("boom during build")

    mp.setattr(thin_optix.OptixThinPipeline, "_build", _failing_build)
    with pytest.raises(RuntimeError, match="boom during build"):
      thin_optix.OptixThinPipeline(cast(optix_accel.OptixScene, SimpleNamespace(ctx=object())), wp.get_device("cpu"))
    assert destroyed_ids == [102, 101]

  arch = 9999

  class _FailJob:
    def result(self) -> bytes:
      raise RuntimeError("nvrtc transient failure")

  monkeypatch.setattr(thin_optix, "ptx_arch", lambda _d: arch)
  monkeypatch.setattr(thin_optix, "PtxCompile", lambda *_a, **_k: _FailJob())
  fake_dev = cast(wp.Device, SimpleNamespace(arch=86))
  with pytest.raises(RuntimeError, match="nvrtc transient failure"):
    thin_optix._get_thin_ptx_and_module(cast(DeviceContext, object()), fake_dev)
  assert arch not in thin_optix._THIN_PTX_JOBS


# ---------------------------------------------------------------------------
# 7. WavefrontScratch trim/release/vram_bytes & persistent area queues
# ---------------------------------------------------------------------------


def test_wavefront_scratch_trim_release_and_area_persistence() -> None:
  """`WavefrontScratch` grows with `refl_mult`, reports all buffers in `vram_bytes()`, trims
  disabled feature buffers outside capture, and `release()` frees VRAM; `_GiScratch.ensure_area`
  persists buffers across frames."""
  dev = wp.get_device("cpu")
  sc = wavefront.WavefrontScratch(dev)
  base_bytes = sc.vram_bytes()
  sc.ensure(
    p_batch=2048,
    pix_1x=2048,
    need_reflect=True,
    need_layers=True,
    need_budget=True,
    need_direct=True,
    need_indirect=True,
    need_shadow_aov=True,
    need_center=True,
    need_svgf=True,
    need_linking=True,
    shadow_mult=2,
    refl_mult=3,
  )
  assert sc.rq_cap >= 3 * 2048
  full_bytes = sc.vram_bytes()
  assert full_bytes > base_bytes + 200_000

  sc.ensure(
    p_batch=2048,
    pix_1x=2048,
    need_reflect=False,
    need_layers=False,
    need_budget=False,
    need_direct=False,
    need_indirect=False,
    need_shadow_aov=False,
    need_center=False,
    need_svgf=False,
    need_linking=False,
    shadow_mult=1,
    refl_mult=1,
  )
  trimmed_bytes = sc.vram_bytes()
  assert trimmed_bytes < full_bytes * 0.5
  assert sc.rq_cap == 0 and sc.link_cap == 0

  sc.release()
  assert sc.vram_bytes() == base_bytes

  gs = wavefront._GiScratch(dev)
  gs.ensure_area(128, 256, 1024)
  pq0, cb0, iq0 = gs.area_pq, gs.area_cb, gs.area_iq
  gs.ensure_area(64, 128, 512)
  assert gs.area_pq is pq0 and gs.area_cb is cb0 and gs.area_iq is iq0


# ---------------------------------------------------------------------------
# 8. Profiler executes GI/decals/LUT & accounts for their memory
# ---------------------------------------------------------------------------


def test_profiler_tracks_gi_and_lut_memory_and_execution() -> None:
  """`Renderer.profile()` executes GI + LUT + local probes + decals and counts their buffers."""
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=_xform_look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m = b.add_material(rw.Material(base_color=(0.6, 0.5, 0.4)))
  b.add_instance("sphere", material=m, size=(0.6, 0.6, 0.6), xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=np.c_[np.eye(3, dtype=np.float32), [0.3, 1.0, 2.0]])
  )
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  g = np.linspace(0.0, 1.0, 4, dtype=np.float32)
  lut = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1)
  s = rw.RenderSettings().replace(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.rays": 16,
      "gi.bake_updates": 1,
    }
  )
  with rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=s) as r:
    r.set_lut(lut, strength=1.0)
    prof = r.profile(warmup=0, repeats=1)
    assert len(prof.passes) == 13
    assert prof.memory.gi_bakes_bytes > 0
    assert prof.memory.textures_bytes > 0
    assert prof.stage("gi_bakes").launches > 0
    # With default auto-exposure, the 3D LUT fuses directly into `deferred_display` (zero extra
    # `sensor_post` launch).
    assert prof.stage("imaging_display").launches > 0
    assert prof.stage("sensor_post").launches == 0


# ---------------------------------------------------------------------------
# 9. DR resolve fixes: P0-1 (alpha), PC-5 (coat), PC-6 (no glossy => no traced reflections)
# ---------------------------------------------------------------------------


def test_dr_resolve_p0_1_pc_5_pc_6_fixes() -> None:
  """Verifies DR handoff fixes in `resolve.py`:
  - P0-1: `PerWorld(material=["alpha"])` plumbs `alpha=True` to `world_optics` & shadows.
  - PC-5: `PerWorld(material=["coat"])` does NOT force `specular_weight=True`.
  - PC-6: `reflections.enabled=False` clears traced-reflection features (`glossy`,
    `hit_light_cap`, `reflection_shadows`, `light_panels`) while preserving `MAT_REFLECTION`
    direct specular F0 (`W7-4 P1-2`) when `PerWorld(material=["mirror"])` is declared.
  """
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=_xform_look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.05, base_metalness=1.0))
  # Unused translucent material populates `gpu.optics_inputs` while the rendered instance is opaque.
  b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), transmission_weight=1.0, specular_ior=1.5))
  b.add_instance("sphere", material=m, size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 0.0]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=np.c_[np.eye(3, dtype=np.float32), [0.0, 0.0, 3.0]])
  )
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    s_auto = rw.RenderSettings(performance=rw.settings.Performance(traversal="software"))

    # P0-1: PerWorld(alpha=True) plumbs alpha=True into world_optics and translucent_shadows.
    with rw.Renderer(
      gpu, nworld=2, resolution=(8, 8), settings=s_auto, per_world=rw.PerWorld(material=["base_color"], alpha=False)
    ) as r_opaque:
      assert r_opaque.features.world_optics is False
      assert r_opaque.features.reflection is False
    with rw.Renderer(
      gpu, nworld=2, resolution=(8, 8), settings=s_auto, per_world=rw.PerWorld(material=["base_color"], alpha=True)
    ) as r_alpha:
      assert r_alpha.features.world_optics is True
      assert r_alpha.features.translucent_shadows is True

    # PC-5: PerWorld(material=["coat_weight"]) does NOT force specular_weight on default scene.
    with rw.Renderer(
      gpu, nworld=2, resolution=(8, 8), settings=s_auto, per_world=rw.PerWorld(material=["coat_weight"])
    ) as r_coat:
      assert r_coat.features.clearcoat is True
      assert r_coat.features.specular_weight is False

    # PC-6: reflections.enabled=False clears all traced-reflection features (`glossy`,
    # `hit_light_cap`, `reflection_shadows`, `light_panels`) even with
    # `PerWorld(material=["mirror"])`, while keeping `reflection` (`MAT_REFLECTION`) enabled so
    # `mirror_reflectance` still boosts direct specular F0 (W7-4 P1-2).
    s_no_refl = s_auto.replace(**{"reflections.enabled": False})
    with rw.Renderer(
      gpu, nworld=2, resolution=(8, 8), settings=s_no_refl, per_world=rw.PerWorld(material=["mirror"])
    ) as r_no_refl:
      assert r_no_refl.features.glossy == 0
      assert r_no_refl.features.hit_light_cap == 0
      assert r_no_refl.features.reflection_shadows == 0
      assert r_no_refl.features.light_panels is False
      assert r_no_refl.features.reflection is True
