"""Unit tests for the lean HDR bloom pass (`post/display/bloom.py`, `settings.Post.bloom_*`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.post.display.bloom import Bloom, mip_sizes, soft_threshold


def test_bloom_soft_threshold_and_knee() -> None:
  """Soft-knee extraction is 0 below threshold*(1-knee), smooth in the knee, slope 1 above."""

  @wp.kernel
  def eval_thresh(
    inp: wp.array1d[wp.vec3],
    threshold: float,
    knee: float,
    out: wp.array1d[wp.vec3],
  ) -> None:
    i = wp.tid()
    out[i] = soft_threshold(inp[i], threshold, knee)

  vals = np.array([0.0, 0.49, 0.5, 0.75, 1.0, 1.5, 3.0, 10.0], dtype=np.float32)
  inp = wp.array(np.stack([vals, vals, vals], axis=-1), dtype=wp.vec3, device="cpu")
  out = wp.zeros(len(vals), dtype=wp.vec3, device="cpu")
  wp.launch(eval_thresh, dim=len(vals), inputs=[inp, 1.0, 0.5], outputs=[out], device="cpu")
  y = out.numpy()[:, 0]
  assert np.isfinite(y).all()
  np.testing.assert_allclose(y[:3], 0.0, atol=1e-6)  # <= threshold*(1-knee) = 0.5
  assert 0.0 < y[3] < y[4] < y[5]  # strictly monotonic across knee
  np.testing.assert_allclose(y[4], 0.125, atol=1e-4)  # knee / 4 at br == threshold
  np.testing.assert_allclose(y[5:], vals[5:] - 1.0, atol=1e-4)  # exact unit slope above knee

  # Hard threshold (knee == 0.0).
  wp.launch(eval_thresh, dim=len(vals), inputs=[inp, 1.0, 0.0], outputs=[out], device="cpu")
  yh = out.numpy()[:, 0]
  np.testing.assert_allclose(yh[:5], 0.0, atol=1e-6)
  np.testing.assert_allclose(yh[5:], vals[5:] - 1.0, atol=1e-4)


def test_bloom_zero_strength_is_exact_noop() -> None:
  """`strength == 0.0` performs zero launches and leaves both `hdr` and mip buffers untouched."""
  bloom = Bloom("cpu", nworld=2, width=32, height=32)
  rng = np.random.default_rng(0)
  data = rng.uniform(0.0, 10.0, size=(2, 32, 32, 3)).astype(np.float32)
  hdr = wp.array(data, dtype=wp.vec3, device="cpu")
  bloom.apply(hdr, strength=0.0, threshold=1.0, knee=0.5)
  np.testing.assert_array_equal(hdr.numpy(), data)
  assert all(np.all(m.numpy() == 0.0) for m in bloom.mips)


def test_bloom_energy_response_uniform_and_impulse() -> None:
  """Uniform image below threshold gains nothing; above threshold gains
  `(br - threshold) * strength`; a central impulse produces a symmetric decaying glow."""
  w, h = 64, 64
  bloom = Bloom("cpu", nworld=2, width=w, height=h)

  # World 0: uniform below threshold (0.4); World 1: uniform bright (5.0).
  src = np.empty((2, h, w, 3), dtype=np.float32)
  src[0] = 0.4
  src[1] = 5.0
  hdr = wp.array(src, dtype=wp.vec3, device="cpu")
  bloom.apply(hdr, strength=0.25, threshold=1.0, knee=0.5)
  res = hdr.numpy()
  assert np.isfinite(res).all()
  np.testing.assert_allclose(res[0], 0.4, atol=1e-6)
  # Extracted = 5.0 - 1.0 = 4.0; normalized pyramid adds extracted * strength = 1.0 -> total 6.0.
  np.testing.assert_allclose(res[1], 6.0, rtol=1e-3)

  # Central bright impulse: symmetric halo spreading outward, decaying with radius.
  imp = np.zeros((2, h, w, 3), dtype=np.float32)
  imp[:, h // 2 - 1 : h // 2 + 1, w // 2 - 1 : w // 2 + 1] = 20.0
  hdr_imp = wp.array(imp, dtype=wp.vec3, device="cpu")
  bloom.apply(hdr_imp, strength=0.5, threshold=1.0, knee=0.5, karis=False)
  halo = hdr_imp.numpy()[0, :, :, 0]
  assert np.isfinite(halo).all() and (halo >= 0.0).all()
  # Glow spreads outside the 2x2 impulse core and decays monotonically with distance.
  c = h // 2
  assert halo[c, c + 2] > halo[c, c + 6] > halo[c, c + 14] > 0.0
  # Left/right and top/bottom symmetry.
  np.testing.assert_allclose(halo[c, c + 4], halo[c, c - 5], rtol=1e-4)
  np.testing.assert_allclose(halo[c + 4, c], halo[c - 5, c], rtol=1e-4)


def test_bloom_flat_matches_3d_at_offset() -> None:
  """`apply_flat` at a non-zero camera buffer offset matches `apply` on a 3D buffer bit-for-bit."""
  w, h, nworld, adr = 32, 24, 2, 17
  rng = np.random.default_rng(7)
  img = rng.uniform(0.0, 6.0, size=(nworld, h, w, 3)).astype(np.float32)
  hdr3d = wp.array(img, dtype=wp.vec3, device="cpu")
  flat_np = np.zeros((nworld, adr + h * w + 11, 3), dtype=np.float32)
  flat_np[:, adr : adr + h * w] = img.reshape(nworld, h * w, 3)
  hdr2d = wp.array(flat_np, dtype=wp.vec3, device="cpu")

  Bloom("cpu", nworld=nworld, width=w, height=h).apply(hdr3d, strength=0.3, threshold=1.0, knee=0.5)
  Bloom("cpu", nworld=nworld, width=w, height=h).apply_flat(hdr2d, adr, strength=0.3, threshold=1.0, knee=0.5)
  got = hdr2d.numpy()[:, adr : adr + h * w].reshape(nworld, h, w, 3)
  np.testing.assert_allclose(got, hdr3d.numpy(), atol=1e-6)
  # Padding before/after the camera slice is untouched.
  np.testing.assert_array_equal(hdr2d.numpy()[:, :adr], 0.0)
  np.testing.assert_array_equal(hdr2d.numpy()[:, adr + h * w :], 0.0)


def test_bloom_settings_and_mip_sizes() -> None:
  """Bloom is off by default and activates `deferred_display()` when `bloom_strength > 0`."""
  assert mip_sizes(64, 64, max_levels=5) == [(32, 32), (16, 16), (8, 8), (4, 4), (2, 2)]
  base = rw.RenderSettings(exposure=rw.settings.Exposure(mode="manual"))
  assert base.post.bloom_strength == 0.0
  assert not base.deferred_display()
  with_bloom = base.replace(**{"post.bloom_strength": 0.2})
  assert with_bloom.deferred_display()


def test_bloom_renderer_end_to_end_halo(scene) -> None:
  """`Renderer` runs Bloom in deferred display and creates a halo around an emissive sphere."""
  xml = """
  <mujoco>
    <visual><headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/></visual>
    <asset>
      <material name="emissive" rgba="1 0.9 0.7 1" emission="25"/>
      <material name="dark" rgba="0.02 0.02 0.02 1" roughness="1"/>
    </asset>
    <worldbody>
      <geom type="sphere" pos="0 0 0" size="0.18" material="emissive"/>
      <geom type="box" pos="0 0 -0.5" size="2 2 0.05" material="dark"/>
      <camera name="cam" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  kw = {"cam_res": (64, 64), "exposure.mode": "manual", "gi.enabled": False}
  img_off = scene(xml, **kw).render().rgb()[0].astype(np.float32)
  img_on = scene(xml, **kw, **{"post.bloom_strength": 0.4, "post.bloom_threshold": 1.0}).render().rgb()[0].astype(
    np.float32
  )

  assert np.isfinite(img_on).all()
  # Outside the small central sphere (dark background ring), bloom raises luminance.
  ring_off = float(img_off[18:46, 18:24, :].mean())
  ring_on = float(img_on[18:46, 18:24, :].mean())
  assert ring_on > ring_off + 0.01, f"expected bloom halo outside sphere: off={ring_off:.4f}, on={ring_on:.4f}"


def test_bloom_odd_size_captures_border_pixel() -> None:
  """Odd-resolution images include the right/bottom border pixels in bloom extraction."""
  w, h = 33, 33
  bloom = Bloom("cpu", nworld=1, width=w, height=h)
  img = np.zeros((1, h, w, 3), dtype=np.float32)
  img[0, h - 1, w - 1] = 20.0
  hdr = wp.array(img, dtype=wp.vec3, device="cpu")
  bloom.apply(hdr, strength=0.5, threshold=1.0, knee=0.5, karis=False)
  res = hdr.numpy()[0, :, :, 0]
  assert np.isfinite(res).all()
  assert res[h - 1, w - 2] > 0.05 and res[h - 2, w - 1] > 0.05


def test_bloom_exposed_hdr_non_mutating_all_kinds_and_active_worlds(scene) -> None:
  """Deferred bloom thresholds exposed HDR, preserves `outputs.hdr` unmutated, works across
  HDR / HDR16 / HDR_SQRT16 sources, and respects `render(active=...)`."""
  from raywarp.core.post.display import bloom as bloom_lib
  from raywarp.core.post.display import deferred

  xml = """
  <mujoco>
    <visual><headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/></visual>
    <asset>
      <material name="emissive" rgba="1 0.9 0.7 1" emission="25"/>
      <material name="dark" rgba="0.02 0.02 0.02 1" roughness="1"/>
    </asset>
    <worldbody>
      <geom type="sphere" pos="0 0 0" size="0.18" material="emissive"/>
      <geom type="box" pos="0 0 -0.5" size="2 2 0.05" material="dark"/>
      <camera name="cam" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  # Kernel registration in deferred.first_frame_kernels and deferred.reachable_kernels.
  s_bloom = rw.RenderSettings(post=rw.settings.Post(bloom_strength=0.3))
  ff = set(deferred.first_frame_kernels(s_bloom))
  rc = set(deferred.reachable_kernels())
  assert bloom_lib.extract_source in ff
  assert bloom_lib.extract_source in rc
  for k in bloom_lib.PYRAMID_KERNELS:
    assert k in ff and k in rc

  # Unmutated HDR output and identical bloom halo across float32, float16, and sqrt-float16 HDR.
  # Use ev100=0 and dark sky so emission=25 fits in float16 without clipping the dark floor.
  kw = {
    "cam_res": (32, 32),
    "exposure.mode": "manual",
    "exposure.ev100": 0.0,
    "environment.enabled": False,
    "lighting.camera_light": False,
    "lighting.emissive_lights": False,
    "lighting.fill": 0.0,
    "gi.enabled": False,
  }
  ref = scene(
    xml, **kw, outputs=rw.Outputs(rgb=rw.settings.ColorOutput(), hdr=rw.settings.FloatOutput(dtype="float32"))
  ).render()
  ref_hdr = ref.r.outputs.hdr.numpy().copy()
  ref_ring = float(ref.rgb()[0, 8:24, 8:12, :].mean())

  run = scene(
    xml,
    **kw,
    outputs=rw.Outputs(rgb=rw.settings.ColorOutput(), hdr=rw.settings.FloatOutput(dtype="float32")),
    **{"post.bloom_strength": 0.4, "post.bloom_threshold": 1.0},
  ).render()
  ring = float(run.rgb()[0, 8:24, 8:12, :].mean())
  assert ring > ref_ring + 0.01, f"expected bloom halo for float32 HDR: off={ref_ring:.4f}, on={ring:.4f}"
  # Raw outputs.hdr must NOT be mutated in-place by bloom.
  np.testing.assert_allclose(run.r.outputs.hdr.numpy(), ref_hdr, rtol=1e-5, atol=1e-6)

  from raywarp.settings.outputs import internal_sqrt_hdr

  for half_hdr in (
    rw.settings.FloatOutput(dtype="float16"),
    internal_sqrt_hdr(),
  ):
    run_h = scene(
      xml,
      **kw,
      outputs=rw.Outputs(rgb=rw.settings.ColorOutput(), hdr=half_hdr),
      **{"post.bloom_strength": 0.4, "post.bloom_threshold": 1.0},
    ).render()
    ring_h = float(run_h.rgb()[0, 8:24, 8:12, :].mean())
    assert ring_h == pytest.approx(ring, rel=0.05, abs=0.01)

  # SSS and post DoF still require float32 linear HDR.
  with pytest.raises(ValueError, match="float32 linear"):
    rw.RenderSettings(
      outputs=rw.Outputs(rgb=rw.settings.ColorOutput(), hdr=rw.settings.FloatOutput(dtype="float16")),
      post=rw.settings.Post(sss_strength=0.5),
    ).check()

  # Active-worlds mask: skipped world 1 keeps its previous RGB buffer untouched.
  batch = scene(
    xml,
    nworld=2,
    **kw,
    **{"post.bloom_strength": 0.4, "post.bloom_threshold": 1.0},
  )
  batch.render()
  raw_w1 = batch.r.outputs.rgb.numpy()[1].copy()
  buf = np.zeros_like(batch.r.outputs.rgb.numpy())
  buf[1] = raw_w1
  batch.r.outputs.rgb.assign(buf)
  batch.r.render(batch.d, active=wp.array([0], dtype=wp.int32, device=batch.r.device))
  np.testing.assert_array_equal(batch.r.outputs.rgb.numpy()[1], raw_w1)
