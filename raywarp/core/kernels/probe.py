"""GI probe constants and feature projections (`probe_features`, `relight_features`).

Shared by Wavefront GI shading (`wf_gi.py`), GI bake-cache keys (`bake_keys.py`), and build
resolution (`resolve.relight_build`).
"""

from __future__ import annotations

import dataclasses
from typing import Final

from raywarp._base.types import ShapeType
from raywarp.core.build.variants import tiers
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import PLANES_SOME, Features

# Hits a probe ray follows per camera-ray layer (it also meets the back faces camera rays cull).
_PROBE_LAYERS: Final = 3
# Opacity from which a hit is the probe ray's first solid surface (its returned distance).
_SOLID: Final = 0.5
# The share of a probe hit's diffuse bounce kept (its weight on the volume's irradiance there):
# damps volume-to-volume feedback over multi-bounce bakes (median 0.87 vs Mitsuba reference).
BOUNCE_ENERGY: Final = 0.87

# Features fields the probe rays never read (camera-ray sampling, culling, headlight, glossy
# reflections, outputs, launch options): `probe_features` resets them, so that changing one
# never re-bakes the probes (`bake_keys.probe_key`).
CAMERA_ONLY: Final = frozenset(
  {
    "anisotropy",
    "any_rgb",
    "backface_culling",
    "block_dim",
    "budget",
    "env_background",
    "fog",
    "glossy",
    "headlight",
    "hit_light_cap",
    "light_cap",
    "max_registers",
    "motion",
    "out_word",
    "reflection_shadows",
    "spp",
    "traversal",
    "two_sided",
    "unlit",
  }
)


def probe_features(f: Features) -> Features:
  """`f` with its `CAMERA_ONLY` fields reset (False / 0 / "") and their build-word bits cleared."""
  values = vars(f)
  bound = sum(tiers.word_bit(name) for name in CAMERA_ONLY) | toggles.high(toggles.ANISOTROPY)
  return dataclasses.replace(
    f,
    **{name: type(values[name])() for name in CAMERA_ONLY},
    bound=f.bound & ~bound,
    word=f.word & ~bound,
  )


# Scene axes of the scene-free relight build (`relight_features`).
_RELIGHT_AXES: Final = {
  "world_tree": True,
  "shared": True,
  "compact_poses": True,
  "visibility": True,
  "planes": PLANES_SOME,
  "flex_materials": True,
  "ordered_traversal": False,
  "mesh_frames": False,
}


def relight_features(f: Features) -> Features:
  """Scene-free relight Features projection from `f` (`resolve.relight_build`)."""
  types = tuple(int(t) for t in ShapeType)
  axes = dataclasses.replace(f, shape_types=types, **_RELIGHT_AXES, traversal=f.traversal, scene_free=True, word=0)
  return probe_features(tiers.with_switches(axes))
