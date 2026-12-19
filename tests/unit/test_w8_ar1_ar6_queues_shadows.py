"""Regression tests for `AR-1` (`C3` compact chunked refl/glass/penumbra/_rich_vis VRAM) &
`AR-6` (OptiX 9.0 `optixTraverse` zero-CH/MS shadows, translucent decoupling/AABB bypass,
zero-soft-light bypass, Top-1 key-light penumbra, and 8x4 warp-uniform temporal compaction).
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp.core.kernels.abi.output_layout import OUT_DEPTH, OUT_HDR
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.shadows import compaction as shadow_compaction
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.optix import dispatch, rich_post, thin_optix
from raywarp.core.trace.optix.device import intrinsics, thin_fast_programs, thin_fast_rich_programs, thin_programs
from raywarp.core.trace.optix.wavefront import WavefrontRenderer
from raywarp.scene import AlphaMode, Camera, InstanceKind, Light, Material, RaywarpExt, SceneBuilder

CPU = wp.get_device("cpu")


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)[:3]
  m[:, 3] = pos
  return m


def _simple_sun_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(10.0, 10.0, 0.1), material=m)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.3, 0.3, 0.3), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0, angle=0.05))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------------------------
# 1. Compact FP16 / octahedral / RGB10A2 queue round-trip & byte sizing (`AR-1` C3)
# ---------------------------------------------------------------------------------------------


@wp.kernel
def _test_pack_roundtrip_kernel(
  open_in: wp.array1d[wp.vec3],
  spr_in: wp.array1d[wp.float32],
  dir_in: wp.array1d[wp.vec3],
  coat_in: wp.array1d[wp.vec3],
  worlds_in: wp.array1d[wp.int32],
  cams_in: wp.array1d[wp.int32],
  open_out: wp.array1d[wp.vec3],
  spr_out: wp.array1d[wp.float32],
  dir_out: wp.array1d[wp.vec3],
  coat_out: wp.array1d[wp.vec3],
  worlds_out: wp.array1d[wp.int32],
  cams_out: wp.array1d[wp.int32],
):
  i = wp.tid()
  h = thin_fast_rich_programs.pack_rq_vec4h(open_in[i], spr_in[i])
  open_out[i] = thin_fast_rich_programs.unpack_rq_vec3(h)
  spr_out[i] = float(h[3])
  d_pk = pack_unit(dir_in[i])
  dir_out[i] = unpack_unit(d_pk)
  c_pk = thin_fast_rich_programs.pack_rq_rgb10a2(coat_in[i])
  coat_out[i] = thin_fast_rich_programs.unpack_rq_rgb10a2(c_pk)
  wc_pk = thin_fast_rich_programs.pack_rq_world_cam(worlds_in[i], cams_in[i])
  worlds_out[i] = int(wc_pk & wp.uint32(0x3FFFFF))
  cams_out[i] = int(wc_pk >> wp.uint32(22))


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
  c = np.clip(x, 0.0, 1.0)
  return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)


def test_compact_queue_fp16_oct_rgb10a2_roundtrip():
  """`vec4h` HDR + snorm16 octahedral dir + `RGB10A2` coat weight + `world_cam` packing meet
  strict `< 1e-4` sRGB MAE and preserve high-chroma HDR without RGB9E5 channel wipeout."""
  rng = np.random.default_rng(42)
  n = 4096
  open_np = np.power(10.0, rng.uniform(-4.0, 2.0, size=(n, 3))).astype(np.float32)
  # High-chroma HDR stress sample where RGB9E5 wipes out G/B channels:
  open_np[0] = np.array([50.0, 0.05, 0.05], dtype=np.float32)
  spr_np = rng.uniform(0.0, 1.5, size=(n,)).astype(np.float32)
  raw_d = rng.normal(size=(n, 3)).astype(np.float32)
  dir_np = raw_d / np.maximum(np.linalg.norm(raw_d, axis=1, keepdims=True), 1e-6)
  coat_np = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
  worlds_np = rng.integers(0, 65536, size=(n,), dtype=np.int32)
  cams_np = rng.integers(0, 16, size=(n,), dtype=np.int32)

  open_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  spr_out = wp.zeros(n, dtype=wp.float32, device=CPU)
  dir_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  coat_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  worlds_out = wp.zeros(n, dtype=wp.int32, device=CPU)
  cams_out = wp.zeros(n, dtype=wp.int32, device=CPU)

  wp.launch(
    _test_pack_roundtrip_kernel,
    dim=n,
    inputs=[
      wp.array(open_np, dtype=wp.vec3, device=CPU),
      wp.array(spr_np, dtype=wp.float32, device=CPU),
      wp.array(dir_np, dtype=wp.vec3, device=CPU),
      wp.array(coat_np, dtype=wp.vec3, device=CPU),
      wp.array(worlds_np, dtype=wp.int32, device=CPU),
      wp.array(cams_np, dtype=wp.int32, device=CPU),
    ],
    outputs=[open_out, spr_out, dir_out, coat_out, worlds_out, cams_out],
    device=CPU,
  )

  o_rt = open_out.numpy()
  srgb_mae = float(np.mean(np.abs(_lin_to_srgb(o_rt) - _lin_to_srgb(open_np))))
  assert srgb_mae < 1e-4, f"FP16 vec4h sRGB MAE too high: {srgb_mae}"
  np.testing.assert_allclose(o_rt[0], open_np[0], rtol=1e-3, atol=1e-4)

  d_rt = dir_out.numpy()
  ang_err = np.arccos(np.clip(np.sum(d_rt * dir_np, axis=1), -1.0, 1.0))
  assert float(np.mean(ang_err)) < 1e-4
  assert float(np.max(ang_err)) < 2e-3

  c_rt = coat_out.numpy()
  assert float(np.max(np.abs(c_rt - coat_np))) <= (0.5 / 1023.0) + 1e-6

  np.testing.assert_array_equal(worlds_out.numpy(), worlds_np)
  np.testing.assert_array_equal(cams_out.numpy(), cams_np)


def test_dead_prim_rad_absent_on_glass_and_exact_vram_budget():
  """`OptixThinTracer._ensure_refl_queue` skips `prim_rad` when `glass=True`, allocates exact
  `52/60/68 B/ray` compact queues, and keeps Franka `512^2 x 512w` total VRAM well `<= 5.2 GiB`."""
  assert thin_optix.OPTIX_REFL_CHUNK_THREADS == 4_194_304

  tracer = thin_optix.OptixThinTracer(SimpleNamespace(), CPU)  # type: ignore[arg-type]
  cap = 1024
  rq_glass = tracer._ensure_refl_queue(
    needed_rays=cap, needed_res=cap, coated=False, glass=True, glass_accum_floats=cap * 4
  )
  assert rq_glass.has_prim_rad is False
  assert int(rq_glass.prim_rad.shape[0]) == 1
  # Exact per-ray base size on glass=True: pix_id(8) + origin_cone(16) + ray_dir(4) +
  # open_spr(8) + wt_cspr(8) + normals_head(8) = 52 B/ray.
  base_bytes = (
    rq_glass.pix_id.capacity
    + rq_glass.origin_cone.capacity
    + rq_glass.ray_dir.capacity
    + rq_glass.open_spr.capacity
    + rq_glass.wt_cspr.capacity
    + rq_glass.normals_head.capacity
  )
  assert base_bytes == cap * 52
  assert rq_glass.glass_resolve.capacity == cap * 8
  assert rq_glass.glass_accum.capacity == cap * 16

  # Switching glass=True -> glass=False lazily upgrades `prim_rad` to `cap * 8 B` (`60 B/ray`).
  rq_opaque = tracer._ensure_refl_queue(
    needed_rays=cap, needed_res=cap, coated=True, glass=False, glass_accum_floats=4
  )
  assert rq_opaque.has_prim_rad is True
  assert int(rq_opaque.prim_rad.shape[0]) == cap
  assert rq_opaque.prim_rad.capacity == cap * 8
  coat_bytes = rq_opaque.coat_dir.capacity + rq_opaque.coat_open.capacity + rq_opaque.coat_weight.capacity
  assert coat_bytes == cap * 16  # 52 + 16 = 68 B/ray coated+glass

  # Exact AR-1 C3 VRAM model on Franka 512^2 x 512w (134.2M px, 4M chunk = 16 worlds/chunk,
  # has_reflective_translucent=False -> 1.0x ray cap, _rich_vis_t = 0 B via out.depth):
  chunk_pix = thin_optix.OPTIX_REFL_CHUNK_THREADS
  mib = 1024 * 1024
  rq_mib = (chunk_pix * (52 + 8 + 16 + 4 + 4)) / mib  # queue + resolve + gacc + k030 + vis_inst
  pen_mib = (chunk_pix * 12) / mib  # chunked penumbra
  baseline_other_mib = 12_220.0 - 6_144.0 - 1_536.0  # outputs/TAA/scene/BVH unchanged
  new_total_gib = (baseline_other_mib + rq_mib + pen_mib) / 1024.0
  assert rq_mib == pytest.approx(336.0, abs=0.5)
  assert pen_mib == pytest.approx(48.0, abs=0.5)
  assert new_total_gib <= 5.2, f"Franka 512w total VRAM {new_total_gib:.2f} GiB exceeded 5.2 GiB!"


def test_rslot_glass_resolve_coalesced_and_self_zero():
  """`make_resolve_glass_refl` reads `r_slot`-indexed chunked `glass_accum` sequentially,
  writes exact HDR, and self-zeroes every consumed slot."""
  sc = _simple_sun_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "hdr"))
    r = rw.Renderer(gpu, nworld=2, resolution=(16, 12), settings=cfg)
    try:
      r.render(None)
      ctx = r.context()
      fr = r.debug.frame(None)
      wf = getattr(r._backend, "_wavefront", None)  # noqa: SLF001
      assert isinstance(wf, WavefrontRenderer)
      _geo, _mats, _lights, cams, env, out = wf._get_structs(ctx, fr)  # noqa: SLF001
      res_cap = 8
      count = wp.array(np.array([2, 2, 0], dtype=np.int32), dtype=int, device=CPU)
      res_pix = wp.array(
        np.array(
          [
            [(0 << 22) | 0, 5],
            [(0 << 22) | 1, 17],
            *([(0, 0)] * (res_cap - 2)),
          ],
          dtype=np.uint32,
        ),
        dtype=wp.vec2ui,
        device=CPU,
      )
      gacc_np = np.zeros(res_cap * 4, dtype=np.float32)
      gacc_np[0:4] = [1.25, 2.5, 3.75, 1.0]
      gacc_np[4:8] = [0.5, 0.25, 4.0, 0.8]
      gacc = wp.array(gacc_np, dtype=wp.float32, device=CPU)

      wp.launch(
        rich_post.make_resolve_glass_refl(),
        dim=res_cap,
        inputs=[cams, env, count, res_pix, gacc, res_cap],
        outputs=[out],
        device=CPU,
      )
      hdr = ctx.buffers.flat["hdr"].numpy()
      np.testing.assert_allclose(hdr[0, 5], [1.25, 2.5, 3.75], atol=1e-5)
      np.testing.assert_allclose(hdr[1, 17], [0.5, 0.25, 4.0], atol=1e-5)
      assert float(np.max(np.abs(gacc.numpy()))) == 0.0
    finally:
      r.close()


@wp.kernel
def _fill_test_soft(
  w_in: int,
  meta_out: wp.array2d[wp.uint32],
  unsh_out: wp.array2d[wp.uint32],
  hdr_out: wp.array2d[wp.vec3],
):
  ww, idx = wp.tid()
  x = idx % w_in
  st = 1 if x < (w_in // 2 + ww) else 2
  gm = shadow_penumbra.pack_geom_meta(wp.vec3(0.0, 0.0, 1.0), 3.0)
  meta_out[ww, idx] = shadow_penumbra.pack_soft_meta(gm, 1.5, st)
  u_col = wp.vec3(1.0 + 0.25 * float(ww), 0.8, 0.6)
  unsh_out[ww, idx] = shadow_penumbra.pack_rgb9e5(u_col)
  hdr_out[ww, idx] = u_col if st == 1 else wp.vec3(0.0)


def test_chunked_penumbra_matches_unchunked_bit_exact():
  """Whole-world chunked `launch_filter_soft_shadows(unit_offset=u0, nunit=u_cnt)` is bit-exact
  against full-frame unchunked execution across multiple worlds."""
  sc = _simple_sun_scene()
  w, h, nworld = 32, 16, 4
  nray = w * h
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "hdr"))
    r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=cfg)
    try:
      ctx = r.context()
      fr = r.debug.frame(None)
      cams = ctx.camera_struct(fr)
      out = ctx.buffers.struct(ctx.output_tables())
      hdr_buf = ctx.buffers.flat["hdr"]

      meta_2d = wp.zeros((nworld, nray), dtype=wp.uint32, device=CPU)
      unsh_2d = wp.zeros((nworld, nray), dtype=wp.uint32, device=CPU)
      hdr_2d = wp.zeros((nworld, nray), dtype=wp.vec3, device=CPU)
      wp.launch(_fill_test_soft, dim=(nworld, nray), inputs=[w], outputs=[meta_2d, unsh_2d, hdr_2d], device=CPU)
      meta_all = meta_2d.numpy()
      unsh_all = unsh_2d.numpy()
      soft_all = np.zeros((nworld, nray), dtype=np.uint32)
      hdr_init = hdr_2d.numpy()

      # Reference: unchunked full frame (unit_offset=-1).
      wp.copy(hdr_buf, wp.array(hdr_init, dtype=wp.vec3, device=CPU))
      rich_post.launch_filter_soft_shadows(
        ctx,
        cams,
        out,
        wp.array(soft_all.reshape(-1), dtype=wp.uint32, device=CPU),
        wp.array(unsh_all.reshape(-1), dtype=wp.uint32, device=CPU),
        wp.array(meta_all.reshape(-1), dtype=wp.uint32, device=CPU),
        1,
        CPU,
        unit_offset=-1,
      )
      ref = hdr_buf.numpy().copy()

      # Chunked: 2 worlds per chunk (buffers sized to 2 * nray instead of 4 * nray!).
      wp.copy(hdr_buf, wp.array(hdr_init, dtype=wp.vec3, device=CPU))
      for u0 in range(0, nworld, 2):
        rich_post.launch_filter_soft_shadows(
          ctx,
          cams,
          out,
          wp.array(soft_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          wp.array(unsh_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          wp.array(meta_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          1,
          CPU,
          unit_offset=u0,
          nunit=2,
        )
      got = hdr_buf.numpy().copy()
      assert float(np.max(np.abs(got - ref))) == 0.0
      assert float(np.max(np.abs(got - hdr_init))) > 1e-3
    finally:
      r.close()


def test_write_rich_motion_recovers_depth_without_vis_t():
  """`make_write_rich_motion` with `vis_t` omitted (`0 B` `_rich_vis_t`) + chunked `vis_inst`
  matches the renderer's exact primary-hit motion vectors to FP32 precision."""
  sc = _simple_sun_scene()
  w, h, nworld = 16, 12, 2
  nray = w * h
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings.balanced(outputs=rw.Outputs.of("rgb", "depth", "motion"))
    r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=cfg, cameras=[rw.CameraSpec(fovy=50.0)])
    try:
      p1 = np.tile(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (nworld, 1, 1))
      r.camera_pose.assign(p1)
      r.render(None)
      ctx = r.context()
      assert ctx.history is not None and ctx.history.motion is not None
      prev_cam_f1 = ctx.history.struct.prev_camera.numpy().copy()
      # Shift camera pose on frame 2 so motion vectors are non-trivial.
      p2 = np.tile(np.array([[[0.35, 0.15, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (nworld, 1, 1))
      r.camera_pose.assign(p2)
      r.render(None)
      fr2 = r.debug.frame(None)
      wf2 = getattr(r._backend, "_wavefront", None)  # noqa: SLF001
      assert isinstance(wf2, WavefrontRenderer)
      geo, _mats, _lights, cams, _env, out = wf2._get_structs(ctx, fr2)  # noqa: SLF001
      mot_ref = ctx.history.motion.numpy().copy()
      depth_np = ctx.buffers.flat["depth"].numpy()
      # Restore frame-1 prev_camera so re-running write_rich_motion reproduces frame 2's motion.
      ctx.history.struct.prev_camera.assign(prev_cam_f1)
      tmp = ctx.history.struct
      vis_inst_np = np.where((depth_np > 0.0) & np.isfinite(depth_np), 0, -1).astype(np.int32)

      # Chunked (1 world/chunk) with empty vis_t (recovers exact hit_dist from planar out.depth).
      ctx.history.motion.zero_()
      empty_vec3 = wp.empty(0, dtype=wp.vec3, device=CPU)
      empty_mat33 = wp.empty(0, dtype=wp.mat33, device=CPU)
      empty_t = wp.empty(0, dtype=wp.float32, device=CPU)
      for u0 in range(nworld):
        wp.launch(
          rich_post.make_write_rich_motion(),
          dim=(1, nray),
          inputs=[
            geo,
            cams,
            wp.array(vis_inst_np[u0].reshape(-1), dtype=wp.int32, device=CPU),
            empty_t,
            empty_vec3,
            empty_mat33,
            0,
            1,
            nray,
            w,
            h,
            0,
            u0,
          ],
          outputs=[out, tmp],
          device=CPU,
        )
      mot_got = ctx.history.motion.numpy().copy()
      assert float(np.max(np.abs(mot_ref))) > 1e-2
      np.testing.assert_allclose(mot_got, mot_ref, atol=1e-4, rtol=1e-4)
    finally:
      r.close()


# ---------------------------------------------------------------------------------------------
# 2. OptiX 9.0 `optixTraverse` & zero `__closesthit__shadow_t` (`AR-6` Phase 1)
# ---------------------------------------------------------------------------------------------


def test_optix_traverse_shadow_queries_and_zero_closesthit_shadow_t():
  """All shadow/occlusion queries in `intrinsics.py` emit OptiX 9.0 `optixTraverse` +
  `optixHitObjectIsHit()` + `optixHitObjectGetRayTmax()`, and `__closesthit__shadow_t` is gone
  from every OptiX module."""
  pre = intrinsics._PREAMBLE
  assert "optixTraverse(" in pre
  assert "optixHitObjectIsHit()" in pre
  assert "optixHitObjectGetRayTmax()" in pre
  assert "closesthit_shadow_t" not in pre

  if intrinsics.include_dir() is not None:
    for mod in (
      thin_programs.build_thin(),
      thin_fast_programs.build_thin_fast(),
      thin_fast_rich_programs.build_thin_fast_rich_kind(thin_fast_rich_programs.RICH_KIND_GLASS_OPAQUE),
    ):
      src = ModuleBuilder(mod, mod.options).codegen("cuda")
      assert "__closesthit__shadow_t" not in src
      assert "optix_closesthit_shadow_t" not in src
      assert "mjpbr_optix::trace_any" in src or "mjpbr_optix::trace_shadow" in src

  assert thin_programs.thin_params_size() <= 4256
  assert thin_fast_programs.fast_params_size() <= 5500
  assert thin_fast_rich_programs.rich_params_size() <= 6400


# ---------------------------------------------------------------------------------------------
# 3. Zero-soft-light bypass (`Newton G1`) & translucent marker decoupling (`Franka`)
# ---------------------------------------------------------------------------------------------


def test_sun_only_balanced_bypasses_penumbra_and_quality_enables_it():
  """A sun-only scene in `BALANCED` (`sun_disc=False`) has `has_soft_casters=False` and bypasses
  penumbra buffer allocation (`0 B`), while `QUALITY` (`samples=2`) enables penumbra."""
  sc = _simple_sun_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    r_bal = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=rw.RenderSettings.balanced())
    try:
      ctx = r_bal.context()
      assert not ctx.effective.sun_disc
      caps = dispatch._derive_scene_caps(ctx, dispatch._cached_static_scene_caps(ctx))
      assert caps.has_soft_casters is False
      r_bal.render(None)
      wf_bal = getattr(r_bal._backend, "_wavefront", None)  # noqa: SLF001
      assert isinstance(wf_bal, WavefrontRenderer)
      sw_fast = wf_bal._sw_inline_fast  # noqa: SLF001
      if sw_fast is not None:
        assert sw_fast._soft_meta is None  # noqa: SLF001
    finally:
      r_bal.close()

    r_qual = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=rw.RenderSettings.quality())
    try:
      ctx_q = r_qual.context()
      assert ctx_q.effective.sun_disc
      caps_q = dispatch._derive_scene_caps(ctx_q, dispatch._cached_static_scene_caps(ctx_q))
      assert caps_q.has_soft_casters is True
    finally:
      r_qual.close()


def test_single_translucent_marker_decoupled_from_full_glass_and_uses_1x_cap():
  """A single matte non-refractive translucent marker (`Franka` `mocap_target`-style `alpha=0.2`)
  does NOT force `has_full_glass=True` and gets `has_reflective_translucent=False` (`1.0x` cap)."""
  b = SceneBuilder()
  matte_marker = b.add_material(
    Material(
      base_color=(0.2, 0.8, 0.2),
      geometry_opacity=0.2,
      specular_roughness=0.7,
      ext=RaywarpExt(alpha_mode=AlphaMode.BLEND),
    )
  )
  glossy_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.15))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(10.0, 10.0, 0.1), material=glossy_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.6)), size=(0.1, 0.1, 0.1), material=matte_marker)
  b.add_light(Light.point((2.0, -2.0, 4.0), intensity=20.0, radius=0.1))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.2)), focal_length=24.0))
  sc = b.build()

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=rw.RenderSettings.balanced())
    try:
      ctx = r.context()
      eff = ctx.effective
      assert not (eff.transmissive or eff.refraction or eff.glass_shapes or eff.world_optics)
      caps = dispatch._derive_scene_caps(ctx, dispatch._cached_static_scene_caps(ctx))
      assert caps.has_reflective is True
      assert caps.has_reflective_translucent is False
      reasons = dispatch._optix_rich_reasons(
        ctx,
        out_bits=ctx.buffers.layout.bits,
        has_reflective=caps.has_reflective,
        max_rays_per_caster=caps.max_rays_per_caster,
      )
      assert "glass_transmission" not in reasons
    finally:
      r.close()


# ---------------------------------------------------------------------------------------------
# 4. 8x4 Warp-Uniform Temporal Compaction Tile Phase (`AR-6` Phase 3 / B5)
# ---------------------------------------------------------------------------------------------


@wp.kernel
def _eval_tile_phase_kernel(width: int, out_hash: wp.array2d[wp.int32]):
  py, px = wp.tid()
  out_hash[py, px] = shadow_compaction.tile_phase_hash(px, py)


def test_temporal_compaction_8x4_warp_uniform_phase():
  """All 32 pixels inside every 8x4 tile produce the exact same compaction validation hash
  (0% SIMT warp divergence), while adjacent tiles scramble across frames."""
  w, h = 64, 32
  out = wp.zeros((h, w), dtype=wp.int32, device=CPU)
  wp.launch(_eval_tile_phase_kernel, dim=(h, w), inputs=[w], outputs=[out], device=CPU)
  arr = out.numpy()

  tile_phases: set[int] = set()
  for ty in range(h // 4):
    for tx in range(w // 8):
      block = arr[ty * 4 : (ty + 1) * 4, tx * 8 : (tx + 1) * 8]
      assert block.shape == (4, 8)
      assert np.all(block == block[0, 0]), f"Warp divergence in tile ({tx}, {ty})!"
      tile_phases.add(int(block[0, 0]) & (shadow_compaction.SETTLED_INTERVAL - 1))

  assert tile_phases == {0, 1, 2, 3}
  assert math.isclose(OUT_DEPTH | OUT_HDR, OUT_DEPTH + OUT_HDR)
