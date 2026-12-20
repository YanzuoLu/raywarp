"""AgX tone mapper (`core/post/grading/color.py`, `ToneMapper.AGX`, `post.tone_mapper="agx"`)."""

from __future__ import annotations

import numpy as np
from fixtures.display_helpers import apply_display_transform

import raywarp as rw
from raywarp._base.types import ToneMapper
from raywarp.core.post.grading import color


def test_agx_is_opt_in_and_default_stays_pbr_neutral() -> None:
  """`pbr_neutral` remains the default tone mapper; `agx` is a first-class runtime option."""
  assert rw.settings.Post().tone_mapper == "pbr_neutral"
  s = rw.RenderSettings().replace(**{"post.tone_mapper": "agx"})
  assert s.post.tone_mapper == "agx"


def test_agx_highlight_monotonicity_and_finite() -> None:
  """AgX is strictly non-decreasing on highlights, bounded in [0, 1], and finite for extreme HDR."""
  vals = np.array([0.0, 1e-6, 1e-3, 0.05, 0.18, 0.5, 1.0, 2.0, 5.0, 15.0, 100.0, 1e6, 1e20], dtype=np.float32)
  greys = np.stack([vals, vals, vals], axis=-1)
  out = apply_display_transform(greys, int(ToneMapper.AGX))
  assert np.isfinite(out).all()
  assert (out >= 0.0).all() and (out <= 1.0).all()
  assert np.all(np.diff(out, axis=0) >= -1e-6)
  # Black maps to black; bright highlights compress smoothly toward 1.
  np.testing.assert_allclose(out[0], 0.0, atol=1e-6)
  assert 0.15 < out[4, 0] < 0.30  # middle grey (0.18) stays near midtones
  assert out[-1, 0] > 0.99


def test_agx_preserves_blue_hue_without_aces_purple_skew() -> None:
  """Saturated blue under AgX desaturates cleanly toward white (R ~ G) without ACES's purple
  skew (R >> G); red and green primaries also preserve their dominant channel."""
  blues = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 5.0], [0.0, 0.0, 20.0]], dtype=np.float32)
  agx_b = apply_display_transform(blues, int(ToneMapper.AGX))
  aces_b = apply_display_transform(blues, int(ToneMapper.ACES))
  assert np.isfinite(agx_b).all()
  # Blue stays dominant and R/G remain balanced (no purple shift).
  assert np.all(agx_b[:, 2] > agx_b[:, 0]) and np.all(agx_b[:, 2] > agx_b[:, 1])
  assert np.all(np.abs(agx_b[:, 0] - agx_b[:, 1]) < 0.02)
  # ACES exhibits significantly larger R - G purple skew on saturated blue than AgX.
  assert (aces_b[1, 0] - aces_b[1, 1]) > (agx_b[1, 0] - agx_b[1, 1]) + 0.02
  # Highlight desaturation increases with intensity.
  assert agx_b[2, 0] > agx_b[1, 0] > agx_b[0, 0]

  # Red and green primaries keep their dominant channel and stay finite.
  primaries = np.array([[10.0, 0.0, 0.0], [0.0, 10.0, 0.0]], dtype=np.float32)
  out_rg = apply_display_transform(primaries, int(ToneMapper.AGX))
  assert np.isfinite(out_rg).all()
  assert out_rg[0, 0] > out_rg[0, 1] and out_rg[0, 0] > out_rg[0, 2]
  assert out_rg[1, 1] > out_rg[1, 0] and out_rg[1, 1] > out_rg[1, 2]


def test_agx_inverse_display_transform_roundtrip() -> None:
  """Damped Newton inversion of `ToneMapper.AGX` recovers reachable display colors accurately."""
  samples = np.array(
    [[0.0, 0.0, 0.0], [0.18, 0.18, 0.18], [0.5, 0.2, 0.1], [0.1, 0.4, 0.8], [0.9, 0.9, 0.9]],
    dtype=np.float32,
  )
  display = apply_display_transform(samples, int(ToneMapper.AGX))
  recovered = color.inverse_display_transform(display, int(ToneMapper.AGX))
  back = apply_display_transform(recovered.astype(np.float32), int(ToneMapper.AGX))
  np.testing.assert_allclose(back, display, atol=1e-4)


def test_agx_render_end_to_end(scene) -> None:
  """Rendering with `post.tone_mapper="agx"` gives finite, non-purple highlights on blue lamps."""
  xml = """
  <mujoco>
    <asset><material name="blue_lamp" rgba="0 0 1 1" emission="8"/></asset>
    <worldbody>
      <geom type="box" pos="0 0 0" size="5 5 0.01" material="blue_lamp"/>
      <camera name="cam" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="40"/>
    </worldbody>
  </mujoco>
  """
  kw = {"cam_res": (16, 16), "surfaces.shading": "unlit", "exposure.mode": "manual"}
  rgb_agx = scene(xml, **kw, **{"post.tone_mapper": "agx"}).render().rgb()[0]
  assert np.isfinite(rgb_agx).all()
  mean = rgb_agx.mean(axis=(0, 1))
  assert mean[2] > mean[0] and abs(float(mean[0] - mean[1])) < 0.03
