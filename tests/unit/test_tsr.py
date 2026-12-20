"""Targeted unit tests for pure-Warp Temporal Super-Resolution (`v0` analytic + `v2` neural)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp.core.post.aa.tsr import (
  V2_HID,
  V2_IN,
  V2_OUT,
  Tsr,
  default_tsr_weights,
  zero_init_tsr_weights,
)
from raywarp.core.post.aa.tsr_weights import load_v2_half_lr_weights
from raywarp.core.post.temporal.state import TEMPORAL_TAA, TEMPORAL_TSR
from raywarp.settings import AntiAliasing, RenderSettings


def _make_inputs(
  nworld: int,
  rw: int,
  rh: int,
  *,
  frame: int,
  reset: bool = False,
  exp: float = 1.0,
  hdr_spike: bool = False,
  device: str = "cpu",
) -> dict[str, wp.array]:
  """Builds deterministic LR inputs with moving edges, dynamic masks, and sub-pixel jitter."""
  rng = np.random.default_rng(1000 + frame)
  yy, xx = np.meshgrid(np.arange(rh).astype(np.float32), np.arange(rw).astype(np.float32), indexing="ij")
  shift_x = 0.65 * frame
  shift_y = -0.35 * frame
  stripe = 0.5 + 0.5 * np.sin(0.8 * (xx - shift_x) + 0.5 * (yy - shift_y))
  wire = (np.abs((xx - shift_x) - 0.5 * rw) < 0.75).astype(np.float32)

  hdr = np.zeros((nworld, rh * rw, 3), dtype=np.float32)
  depth = np.full((nworld, rh * rw), 3.0, dtype=np.float32)
  motion = np.zeros((nworld, rh * rw, 2), dtype=np.float32)
  flow_status = np.zeros((nworld, rh * rw), dtype=np.uint8)
  prev_gz = np.zeros((nworld, 2, rh * rw), dtype=np.float16)
  dynamic = np.zeros((nworld, rh * rw), dtype=np.uint8)

  for w in range(nworld):
    base = np.stack([0.15 + 0.65 * stripe, 0.1 + 0.5 * (1.0 - stripe), 0.2 + 0.6 * wire], axis=-1)
    base += (0.04 * (w + 1)) * rng.uniform(0.0, 1.0, size=base.shape).astype(np.float32)
    if hdr_spike:
      base[rh // 2, rw // 2, :] = np.array([1.0e5, 2.5e4, 5.0e4], dtype=np.float32)
    hdr[w] = base.reshape(-1, 3)
    d = 2.0 + 3.0 * (1.0 - wire)
    depth[w] = d.reshape(-1)
    prev_gz[w, 0] = d.reshape(-1).astype(np.float16)
    prev_gz[w, 1] = d.reshape(-1).astype(np.float16)
    motion[w, :, 0] = -0.65 / float(rw)
    motion[w, :, 1] = 0.35 / float(rh)
    dynamic[w] = (wire > 0.5).astype(np.uint8).reshape(-1)
    if frame == 2:
      flow_status[w, :rw] = 2  # disoccluded strip

  jx = ((frame % 4) - 1.5) * 0.25
  jy = (((frame // 2) % 4) - 1.5) * 0.25
  return {
    "lr_hdr": wp.array(hdr, dtype=wp.vec3, device=device),
    "lr_depth": wp.array(depth, dtype=float, device=device),
    "lr_motion": wp.array(motion, dtype=wp.vec2, device=device),
    "lr_flow_status": wp.array(flow_status, dtype=wp.uint8, device=device),
    "lr_prev_gz": wp.array(prev_gz, dtype=wp.float16, device=device),
    "lr_dynamic": wp.array(dynamic, dtype=wp.uint8, device=device),
    "jitter": wp.array(np.full((nworld, 2), [jx, jy], dtype=np.float32), dtype=wp.vec2, device=device),
    "frame_idx": wp.array(np.full(nworld, frame, dtype=np.int32), dtype=int, device=device),
    "reset_flag": wp.array(np.full(nworld, 1 if reset else 0, dtype=np.uint8), dtype=wp.uint8, device=device),
    "exp_scale": wp.array(np.full(nworld, exp, dtype=np.float32), dtype=float, device=device),
  }


def test_tsr_settings_defaults_and_validation() -> None:
  """Default 1:1 TAA leaves TSR off; invalid combinations fail loudly."""
  default_s = RenderSettings()
  assert default_s.aa.scale == 1.0
  assert default_s.aa.tsr == "off"
  assert not default_s.tsr_enabled()
  assert default_s.aa.tsr_variant() is None

  taa_default = RenderSettings(aa=AntiAliasing(mode="taa"))
  assert taa_default.taa_enabled()
  assert not taa_default.tsr_enabled()

  analytic_s = RenderSettings(aa=AntiAliasing(mode="taa", scale=0.5, tsr="analytic"))
  analytic_s.check()
  assert analytic_s.tsr_enabled()
  assert analytic_s.aa.tsr_variant() == "v0"

  neural_s = RenderSettings(aa=AntiAliasing(mode="taa", scale=0.67, tsr="neural"))
  neural_s.check()
  assert neural_s.tsr_enabled()
  assert neural_s.aa.tsr_variant() == "v2"

  # scale < 1.0 implies analytic TSR unless explicitly set to neural.
  scale_only = RenderSettings(aa=AntiAliasing(mode="taa", scale=0.5))
  scale_only.check()
  assert scale_only.tsr_enabled()
  assert scale_only.aa.tsr_variant() == "v0"

  with pytest.raises(ValueError, match=r'aa\.mode="taa"'):
    RenderSettings(aa=AntiAliasing(mode="none", tsr="neural")).check()
  with pytest.raises(ValueError, match=r"aa\.spp=1"):
    RenderSettings(aa=AntiAliasing(mode="taa", spp=4, scale=0.5)).check()
  with pytest.raises(ValueError, match=r"scale"):
    AntiAliasing(mode="taa", scale=0.0)
  with pytest.raises(ValueError, match=r"scale"):
    AntiAliasing(mode="taa", scale=1.5)


def test_embedded_v2_weights_shape_and_footprint() -> None:
  """Embedded Apache-2.0 scratch-trained weights unpack to exact 1,192 params (2,384 B FP16)."""
  w1, b1, w2, b2 = load_v2_half_lr_weights()
  assert w1.shape == (V2_HID, V2_IN)
  assert b1.shape == (V2_HID,)
  assert w2.shape == (V2_OUT, V2_HID)
  assert b2.shape == (V2_OUT,)
  for arr in (w1, b1, w2, b2):
    assert np.all(np.isfinite(arr))
  assert float(np.sqrt(np.sum(w2 * w2))) > 0.1

  packed = default_tsr_weights(device="cpu")
  assert packed.param_count == 1192
  assert packed.fp16_bytes == 2384
  assert TEMPORAL_TSR != TEMPORAL_TAA and (TEMPORAL_TSR & TEMPORAL_TAA) == 0


def test_zero_init_v2_matches_v0_bit_exact() -> None:
  """Zero-init residual `v2` weights (`w2 = 0, b2 = 0`) match `v0` analytic bit-exact."""
  lr, hr = (16, 12), (32, 24)
  tsr_v0 = Tsr("cpu", 1, [lr], [hr], variant="v0")
  tsr_v2z = Tsr("cpu", 1, [lr], [hr], variant="v2", half_lr=True, weights=zero_init_tsr_weights(device="cpu"))

  for f in range(4):
    inp = _make_inputs(1, lr[0], lr[1], frame=f, reset=(f == 0), exp=(1.0 if f < 2 else 2.2))
    out0 = tsr_v0.step(**inp).numpy()
    out2 = tsr_v2z.step(**inp).numpy()
    assert np.all(np.isfinite(out0))
    assert float(np.max(np.abs(out0 - out2))) < 1.0e-6


@pytest.mark.parametrize(
  ("lr", "hr", "variant", "half_lr"),
  [
    ((16, 12), (32, 24), "v0", False),
    ((16, 12), (32, 24), "v2", True),
    ((22, 16), (32, 24), "v2", True),
    ((24, 18), (24, 18), "v2", True),
    ((16, 12), (32, 24), "v2", False),
  ],
)
def test_tsr_multiscale_hdr_stability(
  lr: tuple[int, int],
  hr: tuple[int, int],
  variant: str,
  half_lr: bool,
) -> None:
  """All TSR scale ratios stay finite and non-negative under 1e5-nit spikes and exposure jumps."""
  tsr = Tsr("cpu", 2, [lr], [hr], variant=variant, half_lr=half_lr)  # type: ignore[arg-type]
  assert tsr.vram_bytes() > 0

  for f in range(4):
    inp = _make_inputs(
      2,
      lr[0],
      lr[1],
      frame=f,
      reset=(f == 0 or f == 3),
      exp=(0.25 if f == 1 else 4.0 if f == 2 else 1.0),
      hdr_spike=(f == 1),
    )
    out = tsr.step(**inp).numpy()
    assert out.shape == (2, hr[0] * hr[1], 3)
    assert np.all(np.isfinite(out))
    assert float(np.min(out)) >= 0.0


def test_tsr_per_world_reset_isolation() -> None:
  """Resetting world 0 clears world 0's history/recurrent state and leaves world 1 untouched."""
  lr, hr = (16, 12), (32, 24)
  tsr = Tsr("cpu", 2, [lr], [hr], variant="v2", half_lr=True)

  for f in range(3):
    tsr.step(**_make_inputs(2, lr[0], lr[1], frame=f, reset=(f == 0)))

  w1_hist_before = tsr.history.numpy()[1].copy()
  w1_len_before = tsr.hist_len.numpy()[1].copy()
  w1_fb_before = tsr.lr_feedback.numpy()[1].copy()
  assert float(np.max(np.abs(tsr.history.numpy()[0]))) > 0.0
  assert int(np.max(tsr.hist_len.numpy()[0])) > 0

  mask = wp.array([True, False], dtype=bool, device="cpu")
  tsr.reset(mask)

  assert float(np.max(np.abs(tsr.history.numpy()[0]))) == 0.0
  assert int(np.max(tsr.hist_len.numpy()[0])) == 0
  assert float(np.max(np.abs(tsr.lr_instab.numpy()[0]))) == 0.0
  assert float(np.max(np.abs(tsr.lr_feedback.numpy()[0]))) == 0.0

  assert np.array_equal(tsr.history.numpy()[1], w1_hist_before)
  assert np.array_equal(tsr.hist_len.numpy()[1], w1_len_before)
  assert np.array_equal(tsr.lr_feedback.numpy()[1], w1_fb_before)
