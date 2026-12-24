"""Homogeneous media of a scene (`scene/model/medium.py`): the OpenPBR and Blender conversions to
per-metre coefficients."""

from __future__ import annotations

import math

import numpy as np
import pytest

from raywarp.scene.model.medium import Medium, blender_absorption, blender_principled, blender_scatter, openpbr_medium


def test_openpbr_medium_follows_the_specification():
  """sigma_t = -ln(color) / d, sigma_s = scatter / d, the absorption shifted up by its most negative
  component; a zero channel absorbs at once; depth 0 has no volume and rejects a scatter color."""
  m = openpbr_medium(transmission_color=(0.5, 0.2, 0.0), transmission_depth=2.0, transmission_scatter=(0.9, 0.1, 0.0))
  assert m is not None
  t = -math.log(0.5) / 2.0
  shift = t - 0.45
  np.testing.assert_allclose(m.sigma_s, (0.45, 0.05, 0.0))
  np.testing.assert_allclose(m.sigma_a[:2], (0.0, -math.log(0.2) / 2.0 - 0.05 - shift))
  assert m.sigma_a[2] == math.inf
  plain = openpbr_medium(transmission_color=(0.25, 0.5, 1.0), transmission_depth=0.5)
  assert plain is not None
  np.testing.assert_allclose(plain.sigma_t, (-math.log(0.25) / 0.5, -math.log(0.5) / 0.5, 0.0))
  assert openpbr_medium(transmission_color=(0.5, 0.5, 0.5), transmission_depth=0.0) is None
  with pytest.raises(ValueError, match="needs transmission_depth > 0"):
    openpbr_medium(transmission_color=(0.5, 0.5, 0.5), transmission_depth=0.0, transmission_scatter=(0.1, 0.0, 0.0))


def test_blender_volumes_convert_per_metre():
  """Volume Absorption: density (1 - color); Volume Scatter: density color; Principled Volume:
  density color scattering, density (1 - color)(1 - sqrt(absorption)) absorption, its emission;
  added closures sum once; unrendered options raise."""
  a = blender_absorption(color=(0.2, 0.5, 1.0), density=2.0)
  np.testing.assert_allclose(a.sigma_a, (1.6, 1.0, 0.0))
  s = blender_scatter(color=(0.5, 0.5, 0.25), density=4.0, anisotropy=0.3)
  np.testing.assert_allclose(s.sigma_s, (2.0, 2.0, 1.0))
  both = a.added(s)
  np.testing.assert_allclose(both.sigma_t, (3.6, 3.0, 1.0))
  assert both.g == pytest.approx(0.3)
  p = blender_principled(color=(0.5, 0.5, 0.5), density=2.0, absorption_color=(0.25, 0.0, 1.0), emission_strength=3.0)
  np.testing.assert_allclose(p.sigma_s, (1.0, 1.0, 1.0))
  np.testing.assert_allclose(p.sigma_a, (0.5, 1.0, 0.0))
  np.testing.assert_allclose(p.emission, (3.0, 3.0, 3.0))
  with pytest.raises(ValueError, match="Henyey-Greenstein"):
    blender_scatter(color=(1.0, 1.0, 1.0), density=1.0, phase="rayleigh")
  with pytest.raises(ValueError, match="blackbody"):
    blender_principled(color=(1.0, 1.0, 1.0), density=1.0, blackbody_intensity=1.0)
  with pytest.raises(ValueError, match="asymmetry"):
    s.added(blender_scatter(color=(1.0, 1.0, 1.0), density=1.0, anisotropy=-0.3))
  assert Medium.from_json(p.as_json()) == p
