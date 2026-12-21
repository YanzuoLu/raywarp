"""The upload's dropped / approximated report keys of small synthetic scenes, each with what it
means: a key the upload starts or stops reporting fails here with the object that hit it, so a
change that renders an input, or that drops one, updates the expectation with its meaning."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

import raywarp as rw
from raywarp.scene.model.types import InstanceFlags

E = rw.scene.OpenPbrExtras
SHADOW_ONLY = InstanceFlags.VISIBLE | InstanceFlags.CAST_SHADOW


def _ball(material: rw.Material, *, unused: rw.Material | None = None, flags: int = InstanceFlags.DEFAULT) -> rw.Scene:
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(name="floor"))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="/World/floor")
  m = b.add_material(material)
  b.add_instance(
    "sphere", size=(0.4, 0.0, 0.0), material=m, xform=np.c_[np.eye(3), [0.0, 0.0, 0.4]], flags=flags, path="/World/ball"
  )
  if unused is not None:
    b.add_material(unused)
  return b.build()


# scene -> (builder, {dropped key: (count, meaning)}, {approximated key: (count, meaning)}).
CASES: dict[str, tuple[Callable[[], rw.Scene], dict[str, tuple[int, str]], dict[str, tuple[int, str]]]] = {
  "opaque": (lambda: _ball(rw.Material(name="ball")), {}, {}),
  "glass": (
    lambda: _ball(rw.Material(transmission_weight=1.0, name="ball")),
    {},
    {"gpu.material.transmission(alpha)": (1, "see-through layer of opacity 1 - transmission")},
  ),
  "subsurface": (
    lambda: _ball(rw.Material(extras=E(subsurface_weight=0.5), name="ball")),
    {},
    {"gpu.material.subsurface_weight(subsurface_color as the diffuse color)": (1, "subsurface as a diffuse color blend")},
  ),
  "inactive inputs": (
    lambda: _ball(
      rw.Material(
        extras=E(
          thin_film_thickness=0.9,
          thin_film_ior=2.0,
          transmission_scatter=(0.5, 0.5, 0.5),
          coat_roughness_anisotropy=0.5,
          subsurface_scatter_anisotropy=0.5,
        ),
        name="ball",
      )
    ),
    {},
    {},
  ),
  "scattering direction without scattering": (
    lambda: _ball(rw.Material(transmission_weight=1.0, extras=E(transmission_scatter_anisotropy=0.6), name="ball")),
    {"gpu.material.transmission_scatter_anisotropy": (1, "a direction for scattering that is off: no effect")},
    {"gpu.material.transmission(alpha)": (1, "see-through layer of opacity 1 - transmission")},
  ),
  "unused thin film": (
    lambda: _ball(rw.Material(name="ball"), unused=rw.Material(extras=E(thin_film_weight=1.0), name="unused")),
    {"gpu.material.thin_film_weight": (1, "a film on a material no instance shows")},
    {},
  ),
  "camera-invisible instance": (
    lambda: _ball(rw.Material(name="ball"), flags=SHADOW_ONLY),
    {"gpu.instance.not_primary_visible": (1, "camera rays still see an instance meant for shadows only")},
    {},
  ),
}


def _diff(kind: str, got: dict[str, int], want: dict[str, tuple[int, str]], examples: dict[str, str]) -> list[str]:
  """Each key whose count differs from `want`, with the object that hit it."""
  keys = sorted(set(got) | set(want))
  return [
    f"{kind} {k}: got {got.get(k, 0)}, want {want[k][0] if k in want else 0}"
    + (f" ({want[k][1]})" if k in want else f" (new, first hit by {examples.get(k, '?')})")
    for k in keys
    if got.get(k, 0) != (want[k][0] if k in want else 0)
  ]


@pytest.mark.parametrize("name", list(CASES))
def test_report_keys(name):
  build, dropped, approximated = CASES[name]
  report = rw.upload(build(), "cpu").report
  problems = _diff("dropped", dict(report.dropped), dropped, report.examples)
  problems += _diff("approximated", dict(report.approximated), approximated, report.examples)
  assert not problems, "\n".join(problems)
