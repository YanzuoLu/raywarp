"""Build-word bit packing (`word`, `word_bit`, `with_switches`) for Wavefront, Inline Fast, and
GI relight builds (`kernels/abi/toggles.py`)."""

from __future__ import annotations

import dataclasses
import functools
import operator
from typing import Final

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import SMALL_LIGHTS_MAX, Features

# Compile-time settings packed into the build word's high half (`toggles.setting`).
SETTING_FIELDS: Final = {
  "shadows": toggles.SHADOWS,
  "reflection_shadows": toggles.REFLECTION_SHADOWS,
  "fog": toggles.FOG,
  "backface_culling": toggles.BACKFACE_CULLING,
  "transparency": toggles.TRANSPARENCY,
}
_SETTING_BITS: Final = {name: toggles.high(bit) for name, bit in SETTING_FIELDS.items()}

# Switches read at runtime through `Toggles.flags`.
SWITCHES: Final = {
  "env_background": toggles.ENV_BACKGROUND,
  "translucent_shadows": toggles.TRANSLUCENT_SHADOWS,
  "light_panels": toggles.LIGHT_PANELS,
  **SETTING_FIELDS,
}

# Features fields read from the build word's low half (`toggles.SETTING_*`, `SCENE_*`).
BOUND_FIELDS: Final = {
  "gi": toggles.SETTING_GI,
  "env_lit": toggles.SETTING_ENV_LIT,
  "visible_lights": toggles.SCENE_VISIBLE_LIGHTS,
  "has_spot": toggles.SCENE_SPOT,
  "two_sided": toggles.SCENE_TWO_SIDED,
  "specular_curve": toggles.SCENE_SPECULAR_CURVE,
  "horizon_fade": toggles.SCENE_HORIZON_FADE,
}

# Per-field bits inside the bound classes (high half of the build word).
FIELD_BITS: Final = {
  "reflection": toggles.high(toggles.MAT_REFLECTION),
  "diffuse_roughness": toggles.high(toggles.MAT_DIFFUSE_ROUGHNESS),
  "specular_weight": toggles.high(toggles.MAT_SPECULAR_WEIGHT),
  "vertex_colors": toggles.high(toggles.MAT_VERTEX_COLORS),
  "unlit_emission": toggles.high(toggles.MAT_UNLIT),
  "normal_map": toggles.high(toggles.MAP_NORMAL),
  "orm_map": toggles.high(toggles.MAP_ORM),
  "emissive_map": toggles.high(toggles.MAP_EMISSIVE),
  "opacity_map": toggles.high(toggles.MAP_OPACITY),
  "diffuse_roughness_map": toggles.high(toggles.MAP_DIFFUSE_ROUGHNESS),
  "uv_maps": toggles.high(toggles.MAP_UV_SETS),
  "world_uv": toggles.high(toggles.MAP_WORLD_UV),
  "live_material_uv": toggles.high(toggles.MAP_LIVE_UV),
  "specular_anisotropy": toggles.high(toggles.LAYER_ANISOTROPY),
  "fuzz": toggles.high(toggles.LAYER_FUZZ),
  "transmissive": toggles.high(toggles.SURF_TRANSMISSIVE),
  "glass_shapes": toggles.high(toggles.GLASS_SHAPES),
}

# Scene-derived fields resolved scene-free by the GI relight build (`resolve.relight_build`).
SCENE_FREE: frozenset[str] = frozenset({
  "nlight",
  "light_cap",
  "hit_light_cap",
  "budget",
  "has_spot",
  "ies",
  "area_lights",
  "sun_disc",
  "env_lit",
  "env_background",
  "headlight",
  "translucent_shadows",
  "textures",
  "maps",
  "layer_maps",
  "scaled_normal_map",
  "uv_maps",
  "world_uv",
  "reflection",
  "diffuse_roughness",
  "specular_weight",
  "specular_curve",
  "vertex_colors",
  "unlit_emission",
  "light_panels",
  "visible_lights",
  "shape_types",
  "transparency",
  "alpha_cutout",
  "transmissive",
  "clearcoat",
  "layers",
  "refraction",
  "glass_shapes",
  "two_sided",
})  # fmt: skip

# Geometry / structure fields bound in OptiX / Wavefront builds.
BOUND_FREE: Final = frozenset({
  "planes",
  "shared",
  "world_tree",
  "compact_poses",
  "visibility",
  "culling",
  "flex",
  "flex_materials",
  "gi",
  "live_material_uv",
})  # fmt: skip

# Feature classes mapped to build-word class bits (`toggles.CLASS_BITS`).
CLASSES: Final = {
  "surface": ("transparency", "alpha_cutout", "transmissive", "translucent_shadows"),
  "coat": ("clearcoat",),
  "layers": ("layers",),
  "layer_maps": ("layer_maps",),
  "base_map": ("textures",),
  "maps": ("maps", "scaled_normal_map", "uv_maps", "world_uv"),
  "materials": ("reflection", "diffuse_roughness", "specular_weight", "vertex_colors", "unlit_emission"),
  "glass": ("refraction", "glass_shapes"),
  "env": ("env_lit", "env_background"),
  "headlight": ("headlight",),
  "primitives": ("shape_types",),
  "ies": ("ies",),
  "area": ("area_lights", "light_panels"),
}

PRIMITIVE_TYPES: Final = frozenset(
  int(t) for t in (ShapeType.BOX, ShapeType.SPHERE, ShapeType.CAPSULE, ShapeType.ELLIPSOID, ShapeType.CYLINDER)
)
_INLINED_KINDS: Final = frozenset({int(ShapeType.PLANE), int(ShapeType.HFIELD), int(ShapeType.SDF)})
CLASS_MASKS: Final = {**toggles.CLASS_BITS, "primitives": toggles.SHAPE_ALL}
BOUND_CLASSES: Final = frozenset(CLASSES) & frozenset(CLASS_MASKS)
_WORD_FIELDS: Final = {**BOUND_FIELDS, **FIELD_BITS, "culling": toggles.CLASS_CULLING, **_SETTING_BITS}
_CAPS: Final = ("light_cap", "hit_light_cap")


def geometry_kinds(
  types: tuple[int, ...], backend_types: tuple[int, ...], *, every: bool, flex: bool, inlined: bool
) -> tuple[int, ...]:
  """Shape types compiled for a scene-free build (e.g. `resolve.relight_build`)."""
  primitives = every or bool(PRIMITIVE_TYPES & set(types))
  deformables = (int(ShapeType.FLEX),) if flex or int(ShapeType.FLEX) in types else ()
  scene_kinds = _INLINED_KINDS if inlined else frozenset()
  kept = (t for t in backend_types if (primitives or t not in PRIMITIVE_TYPES) and (t in types or t not in scene_kinds))
  return (*kept, *deformables)


def _uses(f: Features, name: str) -> bool:
  """Whether `f` enables class field `name`."""
  if name == "layers":
    return f.layered
  if name == "shape_types":
    return bool(PRIMITIVE_TYPES & set(f.shape_types))
  if name == "maps":
    return f.normal_map or f.orm_map or f.emissive_map or f.opacity_map or f.diffuse_roughness_map
  if name == "layer_maps":
    return f.coat_normal_map or f.detail_normal or f.layered_maps
  if name == "textures":
    return f.base_color_map
  return bool(getattr(f, name))


def small_loop(light_forms: int) -> bool:
  """Whether `light_forms` uses the small unrolled light loop."""
  return 0 < light_forms <= SMALL_LIGHTS_MAX


def used_classes(own: Features) -> frozenset[str]:
  """Feature classes enabled by `own`."""
  small = small_loop(own.light_forms)
  return frozenset(n for n, fields in CLASSES.items() if (n == "headlight" and small) or any(_uses(own, f) for f in fields))


def word_bit(name: str) -> int:
  """Build-word bit for Features field `name` (0 if none)."""
  return _WORD_FIELDS.get(name, 0)


def soft(build: Features, own: Features) -> bool:
  """Whether `own` samples shadows differently than `build`."""
  if not (build.shadows and own.shadows):
    return False
  return own.shadow_samples != build.shadow_samples or (own.sun_disc and not build.sun_disc)


def aniso(build: Features, own: Features) -> bool:
  """Whether `own` uses a different anisotropic tap count than `build`."""
  return own.textures and build.textures and own.anisotropy != build.anisotropy


def below(build: Features, own: Features) -> bool:
  """Whether `own` uses lower runtime light/shadow/tap counts than `build`."""
  taps = own.textures and own.anisotropy < build.anisotropy
  fewer = taps or any(0 < getattr(own, n) < getattr(build, n) for n in ("budget", *_CAPS))
  return fewer and bool(toggles.count_bits(build))


def run_flags(build: Features, own: Features) -> int:
  """Runtime sampling and count bits (`toggles.SOFT_SHADOWS`, `ANISOTROPY`, `RUN_COUNTS`)."""
  sampling = (toggles.SOFT_SHADOWS if soft(build, own) else 0) | (toggles.ANISOTROPY if aniso(build, own) else 0)
  return sampling | (toggles.RUN_COUNTS if below(build, own) else 0)


def _bits_of(f: Features, table: dict[str, int]) -> int:
  """OR of `table` bits for fields set on `f`."""
  return functools.reduce(operator.or_, (bit for name, bit in table.items() if getattr(f, name)), 0)


def _field_bits(f: Features) -> int:
  return _bits_of(f, BOUND_FIELDS)


def _flex_bits(f: Features) -> int:
  flex = toggles.FLEX if int(ShapeType.FLEX) in f.shape_types else 0
  return flex | (toggles.FLEX_MATERIALS if f.flex_materials else 0)


def _settings(f: Features) -> int:
  return _bits_of(f, _SETTING_BITS)


def _class_bits(classes: frozenset[str]) -> int:
  return sum(CLASS_MASKS[c] for c in classes)


def _shape_bits(f: Features) -> int:
  return functools.reduce(operator.or_, (bit for t, bit in toggles.SHAPE_BITS.items() if t in f.shape_types), 0)


def with_switches(f: Features) -> Features:
  """Populates `switches` and `bound` bits for a scene-free build (`probe.relight_features`)."""
  optix = f.traversal == "optix"
  words = set(SETTING_FIELDS) if optix else set()
  switches = sum(bit for name, bit in SWITCHES.items() if getattr(f, name) and name not in words)
  switches |= 0 if optix else toggles.sampling_bits(f) | toggles.count_bits(f)
  return dataclasses.replace(f, switches=switches, bound=_bound(f))


def _bound(f: Features) -> int:
  settings = _field_bits(f) & ~(0 if f.traversal == "optix" and f.scene_free else toggles.SETTING_GI)
  if f.traversal != "optix":
    bits = (_class_bits(used_classes(f) & (BOUND_CLASSES - {"primitives"})) if f.scene_free else 0) | settings
    bits |= toggles.high(toggles.GLASS_SHAPES) if f.scene_free and f.glass_shapes else 0
    return bits | toggles.DEFINED if bits else 0
  bound = _class_bits(used_classes(f) & BOUND_CLASSES) | (toggles.CLASS_CULLING if f.culling else 0) | settings
  bound |= _bits_of(f, FIELD_BITS) | _settings(f) | toggles.high(toggles.sampling_bits(f) | toggles.count_bits(f))
  if f.scene_free:
    bound |= toggles.GEO_ALL | _flex_bits(f)
  return bound & ~toggles.CLASS_HEADLIGHT if small_loop(f.light_forms) and not f.transparency else bound


def word(build: Features, own: Features) -> int:
  """Value of `build`'s toggle word for effective features `own` (excluding OptiX `GEO_*` bits)."""
  classes = used_classes(own)
  if build.traversal == "optix" and not own.headlight:
    classes = classes - {"headlight"}
  bits = _class_bits(classes & BOUND_CLASSES - {"primitives"}) | _shape_bits(own)
  bits |= (toggles.CLASS_CULLING if own.culling else 0) | _flex_bits(own) | _bits_of(own, FIELD_BITS)
  bits |= _settings(own) | toggles.high(run_flags(build, own))
  return (bits | _field_bits(own)) & build.bound & toggles.BOUND_ALL
