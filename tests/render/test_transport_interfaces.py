"""Throughput and stack crossings of real and lower-priority medium interfaces."""

from __future__ import annotations

import math

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.trace.optix.dispatch import needs_transport
from raywarp.scene.model.shader_graph import GraphBuilder

DEVICE = "cpu"
_HIGH_COLOR = (0.9, 0.6, 0.4)
_LOW_COLOR = (0.3, 0.7, 0.8)
_HIGH_IOR = 1.5
_LOW_IOR = 1.2
_GLASS_SHARE = 0.65
_EYE = (0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0)


def _box(b: rw.SceneBuilder, mat: int, size: tuple[float, float, float], center: tuple[float, float, float], name: str) -> None:
  b.add_instance("box", size=size, material=mat, xform=np.c_[np.eye(3), center], path=name)


def _glass(b: rw.SceneBuilder, tint: tuple[float, float, float], ior: float) -> int:
  return b.add_material(rw.Material(transmission_weight=1.0, transmission_color=tint, specular_ior=ior, specular_roughness=0.0))


def _scene(
  *,
  high: tuple[float, float] = (-1.0, 1.0),
  low: tuple[float, float] | None = None,
  leaf: str = "native",
  side_wall: bool = False,
) -> rw.Scene:
  """Two independently placed closed boxes with zero-depth tint and a white emitter behind them."""
  b = rw.SceneBuilder()
  hi = _glass(b, _HIGH_COLOR, _HIGH_IOR)
  b.meta["surface_ext"] = {str(hi): {"medium_priority": 2}}
  _box(b, hi, (2.0, 1.0, (high[1] - high[0]) / 2), (0.0, 0.0, sum(high) / 2), "/high")
  if low is not None:
    lo = _glass(b, _LOW_COLOR, _LOW_IOR)
    if leaf != "native":
      g = GraphBuilder()
      surface = g.leaf(lo)
      if leaf == "mix":
        black = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0))
        surface = g.mix(g.const(1.0 - _GLASS_SHARE), surface, g.leaf(black))
      lo = b.add_material(rw.Material())
      b.set_material_graph(lo, g.build(surface))
    _box(b, lo, (0.6, 0.6, (low[1] - low[0]) / 2), (0.0, 0.0, sum(low) / 2), "/low")
  wall = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), emission_luminance=10.0, specular_weight=0.0))
  if side_wall:
    _box(b, wall, (0.01, 5.0, 5.0), (4.0, 0.0, 0.0), "/wall")
  else:
    _box(b, wall, (5.0, 5.0, 0.01), (0.0, 0.0, -3.0), "/wall")
  return b.build()


def _render(scene: rw.Scene, pose: tuple[float, ...] = _EYE) -> np.ndarray:
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    lighting=rw.settings.Lights(camera_light=False, emissive_lights=False),
    shadows=rw.settings.Shadows(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    transparency=rw.settings.Transparency(max_layers=1),
  )
  camera = rw.CameraSpec(fovy=0.02, projection="orthographic")
  with rw.Renderer(rw.upload(scene, DEVICE), nworld=1, cameras=[camera], resolution=(1, 1), settings=settings) as r:
    assert needs_transport(r.context())
    r.camera_pose.assign(np.array([[pose]], np.float32))
    hdr = r.render(seed=0).hdr
    assert hdr is not None
    return hdr.numpy().reshape(-1)[:3].astype(np.float64)


def _pass(n_in: float, n_out: float, cos_in: float = 1.0) -> float:
  """Unpolarized Fresnel transmission between two lossless indices, from Snell's law."""
  cos_out = math.sqrt(1.0 - (n_in / n_out) ** 2 * (1.0 - cos_in**2))
  s = (n_in * cos_in - n_out * cos_out) / (n_in * cos_in + n_out * cos_out)
  p = (n_out * cos_in - n_in * cos_out) / (n_out * cos_in + n_in * cos_out)
  return 1.0 - (s**2 + p**2) / 2.0


def _wall(pose: tuple[float, ...] = _EYE, *, side_wall: bool = False) -> np.ndarray:
  # The off-ray box keeps the reference on the same transport path.
  rgb = _render(_scene(high=(4.0, 5.0), side_wall=side_wall), pose)
  assert np.isfinite(rgb).all() and np.all(rgb > 0.0), rgb
  return rgb


@pytest.mark.parametrize("leaf", ["native", "single", "mix"])
def test_a_nested_lower_priority_shell_passes_the_selected_leaf(leaf: str) -> None:
  """The inner box is crossed twice but cannot tint, turn, or terminate the light it passes."""
  ref = _render(_scene())
  np.testing.assert_allclose(ref / _wall(), np.array(_HIGH_COLOR) * _pass(1.0, _HIGH_IOR) ** 2, rtol=2e-5, atol=2e-6)
  got = _render(_scene(low=(-0.5, 0.5), leaf=leaf))
  share = _GLASS_SHARE if leaf == "mix" else 1.0
  np.testing.assert_allclose(got, share * ref, rtol=2e-5, atol=2e-6)


def test_a_lower_priority_shell_can_leave_inside_the_higher_priority_shell() -> None:
  """Both entries are real, but the lower-priority box's exit changes only the stack."""
  got = _render(_scene(low=(0.0, 2.0)))
  tint = np.multiply(_LOW_COLOR, _HIGH_COLOR)
  through = _pass(1.0, _LOW_IOR) * _pass(_LOW_IOR, _HIGH_IOR) * _pass(_HIGH_IOR, 1.0)
  np.testing.assert_allclose(got / _wall(), tint * through, rtol=2e-5, atol=2e-6)


def test_disjoint_shells_tint_once_each() -> None:
  got = _render(_scene(high=(-1.4, -0.4), low=(0.4, 1.4)))
  tint = np.multiply(_LOW_COLOR, _HIGH_COLOR)
  through = (_pass(1.0, _LOW_IOR) * _pass(1.0, _HIGH_IOR)) ** 2
  np.testing.assert_allclose(got / _wall(), tint * through, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("tir", [False, True], ids=["direct", "after-tir"])
def test_a_camera_inside_a_shell_does_not_pay_an_entry_tint(tir: bool) -> None:
  if tir:
    # 60 degrees to the top face causes TIR; the right face is then met at 30 degrees.
    cos_exit = math.sqrt(3) / 2
    pose = (0.0, 0.0, 0.5, 0.0, -cos_exit, 0.0, 0.5)
  else:
    cos_exit = 1.0
    pose = (0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 1.0)
  got = _render(_scene(side_wall=tir), pose)
  np.testing.assert_allclose(got / _wall(pose, side_wall=tir), _pass(_HIGH_IOR, 1.0, cos_exit), rtol=2e-5, atol=2e-6)
