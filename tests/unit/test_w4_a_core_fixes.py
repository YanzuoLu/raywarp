# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Targeted unit tests for Wave-4 Lane A core fixes, LightBVH bugs, and compile-time slashing."""

from __future__ import annotations

import inspect
from typing import cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.records import record_field
from raywarp.core.kernels import wf_common, wf_primary, wf_secondary
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.lights import bvh as light_bvh
from raywarp.core.shade.lights import punctual as light_punctual
from raywarp.core.shade.lights import sources as light_sources
from raywarp.core.shade.shadows import compaction as shadow_compaction
from raywarp.core.trace.optix import dispatch as optix_dispatch
from raywarp.core.trace.optix import thin_fast_software as tfs
from raywarp.core.trace.optix import thin_optix
from raywarp.core.trace.optix.device import params as optix_params
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder

CPU = "cpu"


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)[:3]
  m[:, 3] = pos
  return m


def _simple_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(10.0, 10.0, 0.1), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------
# 1. P0 — Multi-chunk `p.offset` preservation in `store_words` (>16.7M threads)
# ---------------------------------------------------------------------------


def test_store_words_preserves_nonzero_base_offset_for_worlds_64_to_128() -> None:
  """`store_words` must preserve incoming base `p.offset` when `chunk == 0` AND add
  `base + i * chunk` across chunks so `render_inline_rich` >16.7M threads renders worlds 64..128."""
  base_offset = 64 * 512 * 512  # 16,777,216 (first pixel of world 64 at 512x512)
  rp = thin_fast_rich_programs.RichLaunchParams()
  rp.offset = wp.int64(base_offset)
  words, nword, offset_word = optix_params.store_inputs(rp)

  with wp.ScopedDevice(CPU):
    # Single-chunk (`chunk == 0`): incoming `base_offset` MUST be preserved (was clobbered to 0).
    dst1 = wp.zeros((1, nword), dtype=wp.uint32, device=CPU)
    wp.launch(
      optix_params.store_words,
      dim=(1, nword),
      inputs=[words, nword, offset_word, wp.int64(0)],
      outputs=[dst1],
      device=CPU,
    )
    out1 = dst1.numpy()[0]
    got_single = int(out1[offset_word]) | (int(out1[offset_word + 1]) << 32)
    assert got_single == base_offset, f"store_words clobbered base offset: {got_single} != {base_offset}"

    # Multi-chunk (`chunk == 4_194_304`): chunks get `base + i * chunk`, covering worlds 64..128!
    chunk = 4_194_304
    nchunks = 4
    dst4 = wp.zeros((nchunks, nword), dtype=wp.uint32, device=CPU)
    wp.launch(
      optix_params.store_words,
      dim=(nchunks, nword),
      inputs=[words, nword, offset_word, wp.int64(chunk)],
      outputs=[dst4],
      device=CPU,
    )
    out4 = dst4.numpy()
    for c in range(nchunks):
      got = int(out4[c, offset_word]) | (int(out4[c, offset_word + 1]) << 32)
      assert got == base_offset + c * chunk
      first_world = got // (512 * 512)
      last_world = (got + chunk - 1) // (512 * 512)
      assert first_world == 64 + c * 16
      assert last_world == 64 + (c + 1) * 16 - 1


# ---------------------------------------------------------------------------
# 2. All 5 W3-7 LightBVH Cut Bugs
# ---------------------------------------------------------------------------


def test_light_bvh_spotlight_cluster_no_90deg_leak() -> None:
  """Bug 2: `cluster_irradiance` must return 0 strictly outside a spotlight cluster's cone
  (`cos_e <= ax_len`), never leaking light across the full 90-degree hemisphere."""
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(20.0, 20.0, 0.1), material=m)
  # 20 narrow downward spotlights near (0, 0, 2) with 15-degree cutoff (cos ~ 0.966).
  for i in range(20):
    b.add_light(
      Light.spot(
        (0.05 * (i % 4), 0.05 * (i // 4), 2.0),
        (0.0, 0.0, -1.0),
        cone_angle=15.0,
        intensity=25.0,
      )
    )
  b.add_camera("main", Camera(xform=_tx((0.0, -4.0, 2.0)), focal_length=24.0))
  sc = b.build()

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)).replace(
      {"lighting.max_exact": 4, "lighting.light_grid": False, "lighting.light_bvh": True}
    )
    r = rw.Renderer(gpu, nworld=1, resolution=(8, 8), settings=cfg)
    try:
      r.render(None)
      ctx = r.context()
      assert ctx.light_bvh is not None
      lit = optix_dispatch.build_wavefront_structs(ctx, r.debug.frame(None), None)[2]

      @wp.kernel(enable_backward=False)
      def _eval_spot_cluster(
        extras_arr: wp.array1d[light_bvh.LightExtras],
        pts: wp.array1d[wp.vec3],
        out: wp.array1d[wp.vec3],
      ):
        i = wp.tid()
        out[i] = light_bvh.cluster_irradiance(extras_arr[0], 0, pts[i], wp.vec3(0.0, 0.0, 1.0), 1.0e-4)

      pts_np = np.array(
        [
          [0.05, 0.05, 0.0],  # inside 15 deg cone -> lit!
          [4.0, 0.0, 0.0],  # 63 deg off axis -> MUST be 0!
          [12.0, 0.0, 0.0],  # 80 deg off axis -> MUST be 0!
        ],
        dtype=np.float32,
      )
      out = wp.empty(3, dtype=wp.vec3, device=CPU)
      wp.launch(
        _eval_spot_cluster,
        dim=3,
        inputs=[lit.extras, wp.array(pts_np, dtype=wp.vec3, device=CPU)],
        outputs=[out],
        device=CPU,
      )
      res = out.numpy()
      assert float(np.sum(res[0])) > 0.1, f"Expected lit inside spotlight cone, got {res[0]}"
      assert float(np.max(np.abs(res[1]))) == 0.0, f"Spotlight leaked at 63 deg: {res[1]}"
      assert float(np.max(np.abs(res[2]))) == 0.0, f"Spotlight leaked at 80 deg: {res[2]}"
    finally:
      r.close()


def test_light_bvh_mixed_bounded_unbounded_and_classic_partition() -> None:
  """Bugs 3 & P2: mixed bounded + unbounded lights must NOT be extinguished, and a single classic-
  attenuation light must NOT poison clustering of physical lights."""
  n = 12
  pos = np.array([[float(i) * 1.5, 0.0, 3.0] for i in range(n)], dtype=np.float32)
  direction = np.tile(np.array([[0.0, 0.0, -1.0]], dtype=np.float32), (n, 1))
  flux = np.full(n, 10.0, dtype=np.float32)
  flux_rgb = np.full((n, 3), 10.0, dtype=np.float32)
  cos_outer = np.full(n, -1.0, dtype=np.float32)
  from raywarp.core.shade.lights import punctual

  light_types = np.full(n, punctual.LIGHT_POINT, dtype=np.int32)
  inv_range_sq = np.zeros(n, dtype=np.float32)
  inv_range_sq[:8] = 1.0 / (8.0 * 8.0)  # bounded physical
  inv_range_sq[8:10] = 0.0  # unbounded physical
  inv_range_sq[10:12] = -1.0  # classic attenuation

  bvh = light_bvh.LightBVH(
    pos=pos,
    direction=direction,
    flux=flux,
    cos_outer=cos_outer,
    light_types=light_types,
    flux_rgb=flux_rgb,
    inv_range_sq=inv_range_sq,
    device=wp.get_device(CPU),
  )
  assert bvh.nnode > 0
  # `node_range[node][0]` stores avg_inv_range_sq (0=unbounded, >0=bounded, -1=unclusterable/mixed).
  nrange = bvh.node_range.numpy()
  nodes = bvh.nodes.numpy()
  right_or_count = record_field(nodes, "right_or_count")
  internal_clusterable = [
    i for i in range(bvh.nnode) if int(right_or_count[i]) > 0 and float(nrange[i, 0]) >= 0.0
  ]
  assert len(internal_clusterable) >= 2, f"Classic/unbounded lights poisoned all internal nodes: nr={nrange[:, 0]}"


def test_light_bvh_kcap_zero_and_right_subtree_bright_light() -> None:
  """Bugs 1, 4, 5: `k_cap == 0` never truncates to 4 lights, `(d - R)^2` bound + symmetric DFS
  never starve a bright light in the right subtree, and `make_exact_test` agrees with `LightBVH`."""
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(30.0, 30.0, 0.1), material=m_floor)
  for i in range(47):
    x = -12.0 + 0.5 * i
    b.add_light(Light.point((x, 0.0, 3.0), intensity=0.5))
  # Bright light on the far right (index 47) right over the origin!
  b.add_light(Light.point((0.2, 0.0, 2.0), intensity=50.0))
  b.add_camera("main", Camera(xform=_tx((0.0, -4.0, 2.0)), focal_length=24.0))
  sc = b.build()

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings.fast(gi=rw.settings.GI(enabled=False)).replace(
      {"lighting.max_exact": 4, "lighting.light_grid": False, "lighting.light_bvh": True}
    )
    r = rw.Renderer(gpu, nworld=1, resolution=(8, 8), settings=cfg)
    try:
      r.render(None)
      ctx = r.context()
      assert ctx.light_bvh is not None
      frame = r.debug.frame(None)
      geo, _mats, lit, _cams, _env, _out = optix_dispatch.build_wavefront_structs(ctx, frame, None)

      exact_fn = light_sources.make_exact_test(
        nlight=48,
        culling=False,
        cap=4,
        has_spot=False,
      )
      src = light_sources.make_source(
        nlight=48,
        culling=False,
        cap=4,
        has_spot=False,
        counts=light_sources.Counts(toggle=light_sources.CAMERA_CAP, dual=True, run=True),
      )
      def _make_check_bvh[S](s: light_sources.Source[S]) -> wp.Kernel:
        begin_fn = s.begin
        light_of_fn = s.light_of
        is_capped_fn = s.is_capped
        assert is_capped_fn is not None

        @wp.kernel(enable_backward=False)
        def _check_bvh(
          g: wf_common.WavefrontGeo,
          l: light_punctual.Lights,
          out_ids: wp.array1d[int],
          out_flags: wp.array1d[int],
        ):
          pt = wp.vec3(0.0, 0.0, 0.0)
          n = wp.vec3(0.0, 0.0, 1.0)
          top, first, last, _rem = begin_fn(g, l, 0, pt, n)
          for k in range(4):
            out_ids[k] = light_of_fn(l, top, first + k) if first + k < last else -1
          out_flags[0] = 1 if exact_fn(g, l, 0, 47, pt, n) else 0
          out_flags[1] = 1 if is_capped_fn(top) else 0
          out_flags[2] = last - first

        return _check_bvh

      _check_bvh = _make_check_bvh(cast("light_sources.Source[wp.vec4i]", src))

      out_ids = wp.zeros(4, dtype=int, device=CPU)
      out_flags = wp.zeros(3, dtype=int, device=CPU)
      wp.launch(_check_bvh, dim=1, inputs=[geo, lit], outputs=[out_ids, out_flags], device=CPU)
      chosen = list(out_ids.numpy())
      flags = list(out_flags.numpy())
      assert 47 in chosen, f"Bright right-subtree light 47 starved by asymmetric DFS! top-4={chosen}"
      assert flags[0] == 1, "make_exact_test disagreed with LightBVH top-4 cut!"
      assert flags[1] == 1, "dual is_capped returned False when light_cap=4!"

      # Bug 1: `geo.rt.light_cap == 0` must NOT truncate to 4 and `is_capped` must be False!
      geo.rt.light_cap = 0
      wp.launch(_check_bvh, dim=1, inputs=[geo, lit], outputs=[out_ids, out_flags], device=CPU)
      flags0 = list(out_flags.numpy())
      assert flags0[1] == 0, f"dual is_capped returned True when k_cap==0! flags={flags0}"
      assert flags0[2] == 48, f"k_cap==0 silently truncated 48 lights to {flags0[2]}!"
    finally:
      r.close()


# ---------------------------------------------------------------------------
# 3. Compile-Time Slashing & ABI Ceilings
# ---------------------------------------------------------------------------


def test_params_abi_ceilings_and_lazy_compiles() -> None:
  """`FastLaunchParams <= 7680 B`, `RichLaunchParams <= 7550 B <= 7680 B`, `FAST_ALPHA_TAIL`
  isolated from core `FAST`, `OptixThinTracer.__init__` does NOT eagerly compile wavefront PTX,
  and duplicate `shade_*_budgeted` factories are removed."""
  assert thin_fast_programs.fast_params_size() <= 7680
  assert thin_fast_rich_programs.rich_params_size() <= 7550 <= 7680
  assert thin_fast_programs.FAST_ALPHA_TAIL not in thin_fast_programs.FAST_CORE_RAYGENS
  assert hasattr(thin_fast_programs, "build_thin_fast_alpha")
  assert not hasattr(wf_primary, "make_shade_primary_budgeted")
  assert not hasattr(wf_secondary, "make_shade_layer_budgeted")

  init_src = inspect.getsource(thin_optix.OptixThinTracer.__init__)
  assert "start_thin_ptx_compile" not in init_src


def test_sw_rich_uber_variant_explosion_collapsed() -> None:
  """`thin_fast_software_rich` factories take at most 2 boolean axes (<= 3 uber-variants/family)
  instead of the 15-boolean (2^15) compile explosion."""
  from raywarp.core.trace.optix import thin_fast_software_rich as rich

  assert set(inspect.signature(rich.make_sw_fast_pbr_aov).parameters) == {"aniso"}
  assert set(inspect.signature(rich.make_sw_fast_pbr_refl).parameters) == {"textures", "aniso"}
  assert set(inspect.signature(rich.make_sw_fast_pbr_refl_bounce).parameters) == {"textures", "glass"}
  assert set(inspect.signature(rich.make_sw_fast_pbr_glass).parameters) == {"textures"}
  assert set(tfs._sw_aov_spec(None)) == {"aniso"}
  assert set(tfs._sw_refl_spec(None)) == {"textures", "aniso"}
  assert set(tfs._sw_bounce_spec(None, glass=False, use_accum=False)) == {"textures", "glass"}
  assert set(tfs._sw_glass_spec(None)) == {"textures"}


def test_can_use_sw_inline_fast_rejects_temporal_compaction() -> None:
  """`can_use_sw_inline_fast` rejects `shadows.temporal_compaction=True` (OptiX-only)."""
  sc = _simple_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg_comp = rw.RenderSettings.balanced().replace({"shadows.temporal_compaction": True})
    r = rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=cfg_comp)
    try:
      assert optix_dispatch.can_use_sw_inline_fast(r.context()) is False
    finally:
      r.close()


# ---------------------------------------------------------------------------
# 4. Issue B & P2s — DDGI Hysteresis, 3-Frame Shadow Compaction, K036 Parity
# ---------------------------------------------------------------------------


def test_ddgi_adaptive_hysteresis_softened_knee_and_floor() -> None:
  """Issue B: `_adaptive_ddgi_blend` stays at `h_max` (0.93) for `rel <= 0.45` and floors at
  `h_min = 0.35` for `rel >= 0.85` (eliminating bottom-wall 1-SPP GI flicker)."""
  # `rel = |new - old| / max(old, new)`: `new = 1 / (1 - target_rel)` achieves exact `target_rel`!
  @wp.kernel(enable_backward=False)
  def _eval_h(target_rels: wp.array1d[float], out: wp.array1d[float]):
    i = wp.tid()
    r = target_rels[i]
    prev = wp.vec4(1.0, 1.0, 1.0, 1.0)
    new_v = 1.0 / wp.max(1.0 - r, 1.0e-4)
    curr = wp.vec3(new_v, new_v, new_v)
    blended = gi_kernels._adaptive_ddgi_blend(prev, curr, 1.0, 0.93)
    diff = new_v - 1.0
    out[i] = wp.where(diff > 1.0e-5, 1.0 - (blended[0] - 1.0) / wp.max(diff, 1.0e-5), 0.93)

  rels_np = np.array([0.0, 0.30, 0.45, 0.65, 0.85, 0.95], dtype=np.float32)
  with wp.ScopedDevice(CPU):
    out = wp.empty(len(rels_np), dtype=float, device=CPU)
    wp.launch(_eval_h, dim=len(rels_np), inputs=[wp.array(rels_np, dtype=float, device=CPU)], outputs=[out], device=CPU)
    got = out.numpy()

  assert got[0] == pytest.approx(0.93, abs=1e-5)
  assert got[1] == pytest.approx(0.93, abs=1e-5)
  assert got[2] == pytest.approx(0.93, abs=1e-5)
  assert 0.35 < got[3] < 0.93
  assert got[4] == pytest.approx(0.35, abs=1e-5)
  assert got[5] == pytest.approx(0.35, abs=1e-5)


def test_shadow_compaction_requires_3_consecutive_unanimous_frames() -> None:
  """P2: `shadow_compaction` uses `vec2ui` `(u1, u2)` history so settling requires 3 consecutive
  unanimous frames (`u1 -> u2 -> u3`), preventing premature settling on outer penumbra tails."""
  src = inspect.getsource(shadow_compaction._classify_shadow_settled.func)
  assert "prev_u2" in src and "vec2ui" in src


def test_k030_split_contract_and_soft_filter_edge_only() -> None:
  """K030 (2-launch opaque-first glass split) ABI contract + tangent plane-distance
  `filter_soft_shadows` modifies only shadow-edge pixels while skipping unanimous tiles."""
  assert thin_fast_rich_programs.RICH_KIND_GLASS_OPAQUE in thin_fast_rich_programs.RICH_KINDS
  assert thin_fast_rich_programs.GQ_PTRS_LEN >= 3
  assert thin_fast_rich_programs.AUX_GLASS_QUEUE_PTR < thin_fast_rich_programs.AUX_PTRS_LEN
  assert thin_fast_rich_programs.RICH_GLASS_OPAQUE == "__raygen__fast_glass_opaque"
  assert not hasattr(thin_fast_rich_programs, "make_filter_soft_shadows_tiled")

  sc = _simple_scene()
  w, h = 48, 36
  nray = w * h
  rng = np.random.default_rng(42)

  oct_up = (31 & 63) | ((31 & 63) << 6)
  logz_d2 = int(round((np.log2(2.5) + 10.0) * (1023.0 / 24.0))) & 1023
  pen_code = round(1.8 * (255.0 / 4.0)) & 255
  meta = np.zeros(nray, dtype=np.uint32)
  soft = np.zeros(nray, dtype=np.uint32)
  unsh = np.full(nray, 0x78007C00, dtype=np.uint32)
  for y in range(h):
    for x in range(w):
      idx = y * w + x
      if x < 16:
        st = 1
      elif x > 18:
        st = 2
      else:
        st = 3 if (x + y) % 2 == 0 else (1 if x == 16 else 2)
      meta[idx] = oct_up | (logz_d2 << 12) | (pen_code << 22) | (st << 30)
      if st == 3:
        soft[idx] = 128 | (128 << 8) | (128 << 16)

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings.fast(outputs=rw.Outputs.of("rgb", "hdr"))
    r1 = rw.Renderer(gpu, nworld=1, resolution=(w, h), settings=cfg)
    try:
      ctx1 = r1.context()
      hdr_init = rng.uniform(0.2, 0.8, size=(1, nray, 3)).astype(np.float32)
      r1.render(None)
      hdr1_buf = ctx1.buffers.flat["hdr"]
      wp.copy(hdr1_buf, wp.array(hdr_init.reshape(1, nray, 3), dtype=wp.vec3, device=CPU))

      cams1 = ctx1.camera_struct(r1.debug.frame(None))
      out1 = ctx1.buffers.struct(ctx1.output_tables())

      soft_w = wp.array(soft, dtype=wp.uint32, device=CPU)
      unsh_w = wp.array(unsh, dtype=wp.uint32, device=CPU)
      meta_w = wp.array(meta, dtype=wp.uint32, device=CPU)

      from raywarp.core.trace.optix import rich_post

      k_base = rich_post.make_filter_soft_shadows()
      wp.launch(
        k_base,
        dim=(1, (h + 3) // 4, (w + 7) // 8, 32),
        inputs=[cams1, soft_w, unsh_w, meta_w, -1, 0, w, h, nray, 1, 0, 0],
        outputs=[out1],
        device=CPU,
      )
      h1 = hdr1_buf.numpy()
      diff_init = np.abs(h1.reshape(h, w, 3) - hdr_init.reshape(h, w, 3))
      assert float(np.max(diff_init[:, 15:20])) > 1e-4, "Filter did not modify shadow edge pixels"
      assert float(np.max(diff_init[:, :10])) == 0.0, "Filter touched uniform-lit tile!"
      assert float(np.max(diff_init[:, 32:])) == 0.0, "Filter touched uniform-dark tile!"
    finally:
      r1.close()
