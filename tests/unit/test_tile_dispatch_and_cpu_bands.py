"""Unit tests for non-RTX GPU & multi-core CPU software BVH optimizations:
1. Zero-idiv 8x4 warp-coherent primary pixel-tile dispatch (`thin_software.py`)
2. Multi-core CPU `launch_bands` parity for Wavefront shading & post (`wavefront.py`, `bloom.py`,
   `bloom.py`)
"""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.post.display import bloom as bloom_mod
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.trace.optix import thin_software, wavefront
from tests.unit.test_wavefront import _opaque_flat_scene, _rich_scene


@wp.kernel(module="unique", enable_backward=False)
def _check_u32_div(
  vals: wp.array1d[int],
  mul: wp.uint32,
  shift: int,
  out: wp.array1d[int],
):
  i = wp.tid()
  out[i] = thin_software._u32_div(vals[i], mul, shift)


def test_fast_div_params_exact_across_divisors() -> None:
  """Precomputed reciprocal multiply-shift `_u32_div` matches exact integer floor division."""
  divisors = (1, 2, 3, 5, 7, 8, 13, 19, 32, 64, 127, 255, 1024, 4096, 65535)
  samples = np.array(
    [0, 1, 2, 3, 7, 8, 15, 16, 31, 32, 100, 1023, 1024, 65535, 1_000_000, 10_000_000, (1 << 30) - 1],
    dtype=np.int32,
  )
  vals = wp.array(samples, dtype=int, device="cpu")
  out = wp.zeros(len(samples), dtype=int, device="cpu")
  for d in divisors:
    mul, shift = thin_software._fast_div_params(d)
    wp.launch(_check_u32_div, dim=len(samples), inputs=[vals, wp.uint32(mul), shift], outputs=[out], device="cpu")
    np.testing.assert_array_equal(out.numpy(), samples // d, err_msg=f"mismatch for divisor={d}")


@pytest.mark.parametrize("order", ["tiled", "mixed", "world"])
@pytest.mark.parametrize("spp", [1, 2])
def test_tile_dispatch_8x4_matches_linear_on_odd_resolution(
  monkeypatch: pytest.MonkeyPatch, order: str, spp: int
) -> None:
  """8x4 warp-coherent tile dispatch matches linear fallback bit-for-bit on non-tile-multiple
  resolutions `(27, 19)` across `RenderOrder` and `aa.spp`."""
  monkeypatch.setattr(wavefront, "can_use_sw_inline_fast", lambda *_a, **_k: False)
  gpu = rw.upload(_opaque_flat_scene(), device="cpu")
  settings = rw.RenderSettings(
    performance=rw.settings.Performance(traversal="software", render_order=order),  # type: ignore[arg-type]
    gi=rw.settings.GI(enabled=False),
    aa=rw.settings.AntiAliasing(spp=spp),
    outputs=rw.Outputs.of("rgb", "depth"),
  )
  with rw.Renderer(gpu, nworld=2, resolution=(27, 19), settings=settings) as r_tiled:
    f_tiled = r_tiled.render()
    assert f_tiled.rgb is not None and f_tiled.depth is not None
    rgb_tiled = f_tiled.rgb.numpy().copy()
    depth_tiled = f_tiled.depth.numpy().copy()

  # Force linear fallback by returning width=0 from _make_tile_dispatch.
  monkeypatch.setattr(thin_software, "_make_tile_dispatch", lambda w, h, n: (thin_software.TileDispatch(), w * h))
  with rw.Renderer(gpu, nworld=2, resolution=(27, 19), settings=settings) as r_lin:
    f_lin = r_lin.render()
    assert f_lin.rgb is not None and f_lin.depth is not None
    rgb_lin = f_lin.rgb.numpy().copy()
    depth_lin = f_lin.depth.numpy().copy()

  np.testing.assert_array_equal(rgb_tiled, rgb_lin)
  np.testing.assert_array_equal(depth_tiled, depth_lin)


def test_cpu_banded_wavefront_shading_and_post_parity(monkeypatch: pytest.MonkeyPatch) -> None:
  """Multi-core CPU banded Wavefront shading, bloom, and sensor effects match single-band
  execution."""
  monkeypatch.setattr(wavefront, "can_use_sw_inline_fast", lambda *_a, **_k: False)
  gpu = rw.upload(_rich_scene(), device="cpu")
  settings = rw.RenderSettings(
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=False),
    sensor=rw.settings.Sensor(vignette=(-0.2, 0.0, 0.0)),
    post=rw.settings.Post(bloom_strength=0.2),
    outputs=rw.Outputs.of("rgb", "depth"),
  )
  # Multi-band (forces multiple CPU bands on 64x64)
  with monkeypatch.context() as mp:
    mp.setattr(wavefront, "_WF_CPU_BAND", 256)
    mp.setattr(thin_software, "_SW_CPU_BAND", 256)
    mp.setattr(sensor_effects, "_SENSOR_BAND", 256)
    mp.setattr(bloom_mod, "_BLOOM_ROW_BAND", 4)
    with rw.Renderer(gpu, nworld=1, resolution=(64, 64), settings=settings) as r_multi:
      f_multi = r_multi.render()
      assert f_multi.rgb is not None and f_multi.depth is not None
      rgb_multi = f_multi.rgb.numpy().copy()
      depth_multi = f_multi.depth.numpy().copy()

  # Single-band reference
  with monkeypatch.context() as mp:
    mp.setattr(wavefront, "_WF_CPU_BAND", 1_000_000)
    mp.setattr(thin_software, "_SW_CPU_BAND", 1_000_000)
    mp.setattr(sensor_effects, "_SENSOR_BAND", 1_000_000)
    mp.setattr(bloom_mod, "_BLOOM_ROW_BAND", 1_000_000)
    with rw.Renderer(gpu, nworld=1, resolution=(64, 64), settings=settings) as r_single:
      f_single = r_single.render()
      assert f_single.rgb is not None and f_single.depth is not None
      rgb_single = f_single.rgb.numpy().copy()
      depth_single = f_single.depth.numpy().copy()

  np.testing.assert_array_equal(depth_multi, depth_single)
  # Float atomic accumulation order across bands may differ by <= 1 uint8 LSB on bright highlights.
  max_diff = int(np.max(np.abs(rgb_multi.astype(np.int32) - rgb_single.astype(np.int32))))
  assert max_diff <= 1
