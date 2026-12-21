"""Regression tests for Pass-4 P0/P1 bug fixes and high-impact speed cliffs."""

from __future__ import annotations

import json
import math
import struct
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.kernels import layer
from raywarp.core.kernels.abi.rays import FLEX_HIT, Hit
from raywarp.core.kernels.wf_common import _wf_blend_glass
from raywarp.core.post.display import deferred
from raywarp.core.post.exposure import auto as exposure_auto
from raywarp.core.post.exposure import source as exposure_source
from raywarp.core.shade.ao import contact
from raywarp.core.trace.optix import dispatch
from raywarp.core.trace.rays import camera as cam_rays
from raywarp.formats import blend
from raywarp.scene.model import rayw
from raywarp.scene.model.types import ALIGN
from raywarp.session.cache import SceneFingerprint, diff_fingerprints
from raywarp.session.client import SessionClient
from raywarp.session.daemon import SessionDaemon
from raywarp.session.oracle import oracle_from_arrays

# ---------------------------------------------------------------------------
# P0-3: _wf_blend_glass guards negative instance_id (FLEX_HIT = -2)
# ---------------------------------------------------------------------------


@wp.kernel
def _k_blend_flex(optics: wp.array2d[wp.vec4], out_t: wp.array[float], out_tint: wp.array[wp.vec3]) -> None:
  hit = Hit()
  hit.instance_id = FLEX_HIT
  hit.dist = 1.0
  hit.normal = wp.vec3(0.0, 0.0, 1.0)
  cover = layer.Coverage()
  cover.opacity = 0.0
  cover.reflected = 0.04
  cover.color = wp.vec3(0.5, 0.75, 1.0)
  cover.specular_only = True
  cover.roughness = 0.0
  _s, nt, ntint, _nd, _ns, _cnt, _nm = _wf_blend_glass(
    optics,
    1.0,
    wp.vec3(1.0, 1.0, 1.0),
    cover,
    wp.vec3(0.0, 0.0, -1.0),
    hit,
    0.0,
    layer.empty_medium_stack(),
    0,
    wp.vec3(0.0, 0.0, 1.0),
  )
  out_t[0] = nt
  out_tint[0] = ntint


def test_p0_3_wf_blend_glass_guards_flex_hit() -> None:
  """`_wf_blend_glass` never OOB-reads `optics[-2]` for `FLEX_HIT` deformables."""
  optics = wp.zeros((1, 2), dtype=wp.vec4, device="cpu")
  out_t = wp.zeros(1, dtype=float, device="cpu")
  out_tint = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_k_blend_flex, dim=1, inputs=[optics], outputs=[out_t, out_tint], device="cpu")
  assert float(out_t.numpy()[0]) == pytest.approx(0.96, abs=1e-5)
  np.testing.assert_allclose(out_tint.numpy()[0], [0.5, 0.75, 1.0], atol=1e-5)


# ---------------------------------------------------------------------------
# P0-2: SW glass transparent AlphaMode.BLEND AOV pass-through
# ---------------------------------------------------------------------------


def test_p0_2_sw_glass_blend_transparent_aov_passthrough() -> None:
  """In `sw_fast_pbr_glass`, a transparent `AlphaMode.BLEND` plane (`opacity == 0`) passes depth
  and seg through to the opaque wall behind it."""
  b = rw.SceneBuilder()
  clear_mat = b.add_material(
    rw.Material(
      base_color=(1.0, 0.0, 0.0),
      geometry_opacity=0.0,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  wall_mat = b.add_material(rw.Material(base_color=(0.2, 0.6, 0.8), specular_roughness=0.8))
  b.add_instance("box", size=(2.0, 2.0, 0.01), material=clear_mat, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=wall_mat, xform=np.c_[np.eye(3), [0.0, 0.0, -1.5]])
  b.add_light(rw.Light.sun((0.0, 0.0, -1.0), illuminance=50.0))
  gpu = rw.upload(b.build(), device="cpu")
  cfg = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False, background=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    performance=rw.settings.Performance(traversal="software"),
    outputs=rw.Outputs.of("rgb", "depth", "seg"),
  )
  pose = np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg) as r:
    r.camera_pose.assign(pose)
    r.render()
    assert r.outputs.seg is not None and r.outputs.depth is not None
    seg = int(r.outputs.seg.numpy()[0, 0, 8, 8])
    dep = float(r.outputs.depth.numpy()[0, 0, 8, 8])
  assert seg == 1, f"expected opaque wall behind transparent blend plane (seg=1), got {seg}"
  assert dep == pytest.approx(3.45, abs=0.1)


# ---------------------------------------------------------------------------
# P1-1: TAA + Ray DoF mixes temporal jitter into _lens_sample_uv
# ---------------------------------------------------------------------------


@wp.kernel
def _k_dof_ray(jitter: wp.vec2, out_dir: wp.array[wp.vec3]) -> None:
  pix = cam_rays.Pixel()
  pix.px = 8
  pix.py = 8
  pix.width = 16
  pix.height = 16
  pix.jitter = jitter
  pix.lens.projection = 0
  pix.lens.aperture_radius = 0.05
  pix.lens.focus_distance = 2.0
  d, _o = cam_rays.thin_lens_ray(pix, wp.vec3(0.0, 0.0, -1.0), wp.vec3(0.0), 1, 0, 0)
  out_dir[0] = d


def test_p1_1_taa_dof_lens_sample_varies_across_jitter_frames() -> None:
  """`thin_lens_ray` produces distinct aperture rays across TAA Halton jitter offsets while
  staying deterministic when jitter is `(0, 0)`."""
  out0 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out1 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out2 = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(0.0, -1.0 / 6.0)], outputs=[out0], device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(-0.25, 1.0 / 6.0)], outputs=[out1], device="cpu")
  wp.launch(_k_dof_ray, dim=1, inputs=[wp.vec2(0.0, -1.0 / 6.0)], outputs=[out2], device="cpu")
  assert not np.allclose(out0.numpy()[0], out1.numpy()[0], atol=1e-4)
  np.testing.assert_array_equal(out0.numpy()[0], out2.numpy()[0])


# ---------------------------------------------------------------------------
# P1-2 & H6: AutoExposure all-black frame 0 re-meters on next lit frame
# ---------------------------------------------------------------------------


def test_p1_2_locked_auto_exposure_remeters_after_black_frame_0() -> None:
  """Locked auto-exposure on an all-black frame 0 (`valid == 2`) re-meters once frame 1 is lit,
  then locks (`valid == 1`) on subsequent frames."""
  dev = wp.get_device("cpu")
  ae = exposure_auto.AutoExposure(dev, nworld=1, ncam=1)
  ae.configure(rw.settings.Exposure(mode="auto", adaptation="locked"))
  from raywarp.core.kernels.abi.structs import WANT_RGB, Lens

  lens = Lens()
  lens.wants = WANT_RGB
  lens_arr = wp.array([lens], dtype=Lens, device=dev)
  hdr_black = wp.zeros((1, 64), dtype=wp.vec3, device=dev)
  hdr_lit = wp.full((1, 64), wp.vec3(10.0, 10.0, 10.0), dtype=wp.vec3, device=dev)
  src = exposure_source.Source()
  src.kind = exposure_source.HDR
  src.hdr = hdr_black
  src.hdr16 = wp.zeros((1, 1), dtype=wp.vec3h, device=dev)
  src.exposure = wp.ones(1, dtype=float, device=dev)
  src.lens = lens_arr
  src.worlds = wp.zeros(0, dtype=int, device=dev)

  # Frame 0: all black -> valid == 2 (attempted but unlit).
  ae.run(src, [(8, 8)], 1)
  assert int(ae.valid.numpy()[0, 0]) == 2

  # Frame 1: lights turn on -> re-meters and transitions to valid == 1.
  src.hdr = hdr_lit
  ae.run(src, [(8, 8)], 1)
  assert int(ae.valid.numpy()[0, 0]) == 1
  ev_lit = float(ae.ev.numpy()[0, 0])
  assert ev_lit > 4.0

  # Frame 2: much brighter scene -> stays locked at ev_lit.
  src.hdr = wp.full((1, 64), wp.vec3(500.0, 500.0, 500.0), dtype=wp.vec3, device=dev)
  ae.run(src, [(8, 8)], 1)
  assert float(ae.ev.numpy()[0, 0]) == pytest.approx(ev_lit, abs=1e-5)


# ---------------------------------------------------------------------------
# P0-4..P0-8, P1-4, P1-5: Session daemon, cache & oracle fixes
# ---------------------------------------------------------------------------


def test_p0_8_p1_4_oracle_handles_flex_seg_and_inf_depth() -> None:
  """Oracle handles deformable `FLEX_HIT = -2` seg IDs without crashing `np.bincount` and treats
  `DepthOutput(miss='inf')` `+inf` pixels as valid misses rather than NaNs."""
  rgb = np.full((16, 16, 4), [120, 120, 120, 255], dtype=np.uint8)
  seg = np.full((16, 16), -1, dtype=np.int32)
  seg[2:6, 2:6] = FLEX_HIT
  seg[8:12, 8:12] = 0
  depth = np.full((16, 16), np.inf, dtype=np.float32)
  depth[8:12, 8:12] = 2.5
  rep = oracle_from_arrays(rgb=rgb, depth=depth, seg=seg, instance_names=["/World/Cube"])
  assert rep["nan_count"] == 0
  assert "nan" not in rep["warnings"]
  assert len(rep["top_objects"]) == 1 and rep["top_objects"][0]["name"] == "/World/Cube"


def test_p0_5_p0_6_p1_5_session_per_world_restore_flock_and_meta(tmp_path: Path) -> None:
  """Session daemon restores `per_world` DR overrides on subsequent renders, rejects a second
  daemon binding the same locked socket, and detects `scene.meta` changes in `SceneFingerprint`."""
  b1 = rw.SceneBuilder()
  mat = b1.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_roughness=0.6))
  b1.add_instance("box", size=(0.5, 0.5, 0.5), material=mat, path="/Box")
  b1.add_light(rw.Light.sun((0.0, 0.0, -1.0), illuminance=30.0))
  s1 = b1.build()
  s2 = rw.Scene.from_arrays(s1.arrays(), meta={**s1.meta, "tag": "changed"})
  fp1, fp2 = SceneFingerprint.of(s1), SceneFingerprint.of(s2)
  assert diff_fingerprints(fp1, fp2, light_capacity=8).reuse == "rebuilt"

  sock = tmp_path / "sess.sock"
  daemon = SessionDaemon(device="cpu", spare_lights=4)
  t = threading.Thread(target=daemon.serve, args=(sock,), daemon=True)
  t.start()
  for _ in range(50):
    if sock.exists():
      break
    time.sleep(0.02)
  try:
    # Second daemon cannot hijack the locked live socket.
    with pytest.raises(RuntimeError, match="already"):
      SessionDaemon(device="cpu").serve(sock)

    client = SessionClient(str(sock))
    client.sync(s1)
    pose = np.array([[[0.0, 0.0, 2.5, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32)
    cfg = rw.RenderSettings(
      gi=rw.settings.GI(enabled=False),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
      outputs=rw.Outputs.of("rgb"),
    )
    r0 = client.render(camera_pose=pose, resolution=(16, 16), settings=cfg, return_outputs=("rgb",))
    base_rgb = r0["outputs"]["rgb"].copy()
    # Apply a one-shot DR per_world override (bright blue color).
    blue = np.array([[[0.0, 0.0, 1.0, 1.0]]], dtype=np.float32)
    r1 = client.render(
      camera_pose=pose,
      resolution=(16, 16),
      settings=cfg,
      per_world={"material.base_color": blue},
      return_outputs=("rgb",),
    )
    assert not np.array_equal(r1["outputs"]["rgb"], base_rgb)
    # Next render without per_world must restore baseline (no stale blue contamination!).
    r2 = client.render(camera_pose=pose, resolution=(16, 16), settings=cfg, return_outputs=("rgb",))
    np.testing.assert_array_equal(r2["outputs"]["rgb"], base_rgb)
    client.shutdown()
  finally:
    t.join(timeout=5.0)


# ---------------------------------------------------------------------------
# P0-11, P0-12, P1-7, P1-8: blend.py & rayw.py fixes
# ---------------------------------------------------------------------------


def test_p0_11_p1_7_blend_textured_defaults_and_blender42_lights(tmp_path: Path) -> None:
  """`blend._parse_material` defaults omitted textured multipliers to 1.0/(1,1,1), and
  `_parse_light` applies Blender 4.2 `exposure`, `normalize`, and `ELLIPSE size_y`."""
  from PIL import Image

  tex_dir = tmp_path / "textures"
  tex_dir.mkdir()
  Image.fromarray(np.full((4, 4, 4), 255, dtype=np.uint8), mode="RGBA").save(tex_dir / "m.png")
  b = rw.SceneBuilder()
  mid = blend._parse_material(
    b,
    {
      "name": "TexturedMetal",
      "textures": {
        "base_color": {"path": "textures/m.png"},
        "metallic": {"path": "textures/m.png"},
        "roughness": {"path": "textures/m.png"},
        "emission": {"path": "textures/m.png"},
      },
    },
    tmp_path,
    max_size=None,
  )
  blend._parse_light(
    b,
    {
      "name": "Ellipse",
      "type": "AREA",
      "shape": "ELLIPSE",
      "energy": 10.0,
      "exposure": 2.0,
      "normalize": False,
      "size": 2.0,
      "size_y": 8.0,
      "xform": np.eye(4).tolist(),
    },
  )
  scene = b.build()
  m_idx = int(mid)
  np.testing.assert_allclose(scene.materials.base_color[m_idx], [1.0, 1.0, 1.0])
  assert float(scene.materials.base_metalness[m_idx]) == pytest.approx(1.0)
  assert float(scene.materials.specular_roughness[m_idx]) == pytest.approx(1.0)
  np.testing.assert_allclose(scene.materials.emission_color[m_idx], [1.0, 1.0, 1.0])
  # Ellipse semi-axes size / 2 = 1.0 and size_y / 2 = 4.0; exposure +2 -> 4x energy; normalize=False -> 40 / pi.
  assert (float(scene.lights.radius[0]), float(scene.lights.radius_y[0])) == pytest.approx((1.0, 4.0))
  assert float(scene.lights.intensity[0]) == pytest.approx(40.0 / math.pi, rel=1e-5)


def test_p0_12_p1_8_rayw_corrupt_block_load_fresh_and_size_guard(tmp_path: Path) -> None:
  """`rayw.load_fresh` returns None on corrupt compressed blocks (never leaks `zlib.error`), and
  `_parse_compressed` rejects absurdly oversized decompressed block headers."""
  path = tmp_path / "corrupt.rayw"
  arr = np.repeat(np.arange(1024).astype(np.float32), 64)
  key = rayw.CacheKey(adapter="test", source=str(path), options={}, code="1")
  rayw.save(
    path,
    {"a": arr},
    lambda: {"meta": {"cache": {"key": key.to_json(), "dependencies": []}}},
    compress="zlib",
    block_size=65536,
  )
  # Flip bytes inside the first compressed block payload.
  raw = bytearray(path.read_bytes())
  raw[ALIGN + 4] ^= 0xFF
  raw[ALIGN + 5] ^= 0xAA
  path.write_bytes(bytes(raw))
  with pytest.raises(ValueError, match="corrupt zlib"):
    rayw.load(path)
  assert rayw.load_fresh(path, key, verify="source") is None

  # Malicious oversized header claims 100 GiB from a tiny file -> rejected before allocation.
  bomb = tmp_path / "bomb.rayw"
  hdr = {
    "version": rayw.VERSION,
    "arrays": {},
    "compressed": {
      "x": {
        "dtype": "u1",
        "shape": [100 << 30],
        "codec": rayw.CODEC_ZLIB,
        "blocks": [[ALIGN, 16, 100 << 30, 1]],
      }
    },
  }
  hb = json.dumps(hdr).encode()
  data_end = ALIGN + 16
  payload = (
    rayw.MAGIC
    + struct.pack("<I", rayw.VERSION)
    + bytes(ALIGN - 8)
    + bytes(16)
    + hb
    + rayw._TRAILER.pack(data_end, len(hb), rayw.END)
  )
  bomb.write_bytes(payload)
  with pytest.raises(ValueError, match="exceeds safety limit"):
    rayw.load(bomb)


# ---------------------------------------------------------------------------
# P1-9 & H1/H5/H7/H8: abba_gate, dispatch, contact AO, resolve, deferred
# ---------------------------------------------------------------------------


def test_p1_9_abba_gate_linear_drift_empty_side() -> None:
  """`_linear_drift_slope` returns 0.0 instead of ZeroDivisionError if one side is empty."""
  abba_gate = pytest.importorskip("internal.benchmarks.abba_gate")
  only_a = [
    abba_gate.TrialSample(slot=abba_gate.TrialSlot(0, 0, "ABBA", 0, "baseline", "A"), ms=1.0),
    abba_gate.TrialSample(slot=abba_gate.TrialSlot(1, 0, "ABBA", 1, "baseline", "A"), ms=1.2),
  ]
  assert abba_gate._linear_drift_slope(only_a) == 0.0


def test_h1_h7_h8_speed_cliff_guards() -> None:
  """H1: `visible_lights=True` stays on OptiX `"rich"`; H7: `surfaces.textures=True` keeps
  `opacity_map=False` on opaque scenes; H8: `deferred.first_frame_kernels` is empty on `FAST`."""
  assert deferred.first_frame_kernels(rw.RenderSettings().replace(**rw.FAST, **{"exposure.mode": "manual"})) == []

  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), material=mat)
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.RECT,
      intensity=10.0,
      width=1.0,
      height=1.0,
      visible_in_primary_ray=True,
      xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]],
    )
  )
  gpu = rw.upload(b.build(), device="cpu")
  # H7: explicit `surfaces.textures=True` does NOT force `opacity_map=True` on opaque scenes.
  cfg_tex = rw.RenderSettings(
    surfaces=rw.settings.Surfaces(textures=True),
    gi=rw.settings.GI(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=45.0)], resolution=(16, 16), settings=cfg_tex) as r:
    assert r.context().effective.opacity_map is False
    # H1: `visible_lights=True` qualifies for OptiX `"rich"` instead of falling back to `"none"`.
    ctx = r.context()
    tier = dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits, has_optix_tracer=True)
    assert tier == "rich"
  # H5: `contact.group_rect_kernel` is registered in deferred reachable kernels.
  assert contact.group_rect_kernel in set(deferred.reachable_kernels())
