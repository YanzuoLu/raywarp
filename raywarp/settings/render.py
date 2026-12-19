"""The complete configuration of a render, `RenderSettings`: one frozen group per subsystem, with
the runtime "group.field" addressing (`replace`, `flat`, `diff`, `fields_table`), and `FAST`, the
field set for maximum training throughput.

The default (`RenderSettings()`, every group at its own defaults), measured choices:
- LTC area lights and the light grid;
- one fixed center shadow ray for each of the 4 strongest casters, tinted sun shadows through
  glass;
- glossy reflections along the GGX dominant direction;
- 4 translucent layers, anisotropic texture filtering (8 taps at grazing angles: +2-5 % on L4);
- light caps: the 4 strongest lights of a point shaded exactly, the others' irradiance diffusely
  (a large interior, L4 16 x 256^2: -44 %; an open-plan interior's FLIP 0.06 vs every light
  exact); 2 at reflection hits, unshadowed (the sun then lights every indoor wall a reflection
  sees, e.g. steel table legs glow in a room with a sunlit window; reflections.shadows "sun"
  removes it for +10-49 % frame time on RTX);
- probe GI resampled into the ambient cube (0.5 m / 256 rays / 8 updates, `settings.GI`: 16 or 32
  updates matched the references no better; vs Mitsuba at 512 px mean FLIP: window-lit room 0.70
  -> 0.12, closed workcell 0.55 -> 0.14, sunlit tabletop 0.071 -> 0.038);
- automatic exposure (`exposure.mode` "auto": each camera image metered, `settings.Exposure`),
  locked after the first metered frame per world and camera (a reset world meters its next frame;
  `exposure.adaptation="per_frame"` is strictly per frame);
- PBR Neutral as the tone mapper (RTX's ACES approximation, "aces_rtx", turned HDRI-lit tabletops
  milky, +0.3..+0.9 EV, FLIP 0.39-0.48);
- the environment's sun a shadowed directional light (`SceneOptions.env_sun`, an upload option).
Single-field opt-ins served by the prebuilt kernels (`core/build/variants/tiers.py`, no compile):
`aa.spp=2`, `shadows.samples`, `reflections.shadows="sun"`, the light caps and the caster budget
up to 16; `reflections.enabled=False` (run time: -29 % frame time on a
large office interior, RTX PRO 6000 512^2 x 512 worlds).
"""

from __future__ import annotations

import dataclasses
import functools
import types
from collections.abc import Mapping
from typing import Final, final, get_args

from raywarp._base.named import field_value, replace_named
from raywarp.settings.atmosphere import Atmosphere
from raywarp.settings.effects import GI, Reflections, Transparency
from raywarp.settings.fields import Rebuild
from raywarp.settings.imaging import Exposure, Grading, deferred
from raywarp.settings.lighting import Environment, Lights, Shadows
from raywarp.settings.openpbr import OpenPBR
from raywarp.settings.outputs import (
  ColorOutput,
  DepthOutput,
  FloatOutput,
  IdOutput,
  MotionOutput,
  NormalOutput,
  Outputs,
  internal_half_motion,
  internal_sqrt_hdr,
)
from raywarp.settings.performance import Performance
from raywarp.settings.sampling import AntiAliasing
from raywarp.settings.sensor import Sensor
from raywarp.settings.surfaces import Post, Surfaces

type SettingsGroup = (
  Outputs
  | AntiAliasing
  | Shadows
  | Lights
  | Environment
  | Reflections
  | Transparency
  | GI
  | Surfaces
  | Post
  | Atmosphere
  | Exposure
  | Grading
  | Sensor
  | Performance
  | OpenPBR
)
# The group classes, for `isinstance` (the members of `SettingsGroup`).
# Final[...]: `get_args` is typed as returning `Any`s.
_GROUP_TYPES: Final[tuple[type[SettingsGroup], ...]] = get_args(SettingsGroup.__value__)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class FieldInfo:
  """One row of `RenderSettings.fields_table()`.

  Attributes:
    name: "group.field".
    runtime: R (True: never recompiles) or C (False: part of `Features`).
    rebuild: what a change rebuilds besides the kernels (None: nothing).
    default: the default value.
  """

  name: str
  runtime: bool
  rebuild: Rebuild | None
  default: object


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class RenderSettings:
  """Feature switches of a `Renderer`, one frozen group per subsystem (see the module docstring).
  `RenderSettings()` is the one default configuration, each group at its own defaults; `FAST` is
  the documented field set for maximum training throughput (`RenderSettings().replace(FAST)`).

  Attributes:
    outputs: what is written (`Outputs`).
    aa: anti-aliasing (`AntiAliasing`).
    shadows: shadow rays (`Shadows`).
    lighting: light shading (`Lights`).
    environment: image-based lighting and background (`Environment`).
    reflections: traced reflections (`Reflections`).
    transparency: translucent layers (`Transparency`).
    gi: probe GI (`GI`).
    openpbr: local OpenPBR lobes and their angular integration (`OpenPBR`).
    surfaces: textures, normals, culling (`Surfaces`).
    post: the tone mapper (`Post`).
    atmosphere: distance fog and haze (`Atmosphere`).
    exposure: automatic or manual exposure (`Exposure`).
    grading: white balance and colour grading (`Grading`).
    sensor: camera and depth sensor effects (chromatic aberration among them), runtime and off by
      default (`Sensor`).
    performance: kernel build, traversal and rebuild choices that never change pixels
      (`Performance`).
  """

  outputs: Outputs = dataclasses.field(default=Outputs(rgb=ColorOutput()))
  aa: AntiAliasing = dataclasses.field(default=AntiAliasing())
  shadows: Shadows = dataclasses.field(default=Shadows())
  lighting: Lights = dataclasses.field(default=Lights())
  environment: Environment = dataclasses.field(default=Environment())
  reflections: Reflections = dataclasses.field(default=Reflections())
  transparency: Transparency = dataclasses.field(default=Transparency())
  gi: GI = dataclasses.field(default=GI())
  openpbr: OpenPBR = dataclasses.field(default=OpenPBR())
  surfaces: Surfaces = dataclasses.field(default=Surfaces())
  post: Post = dataclasses.field(default=Post())
  atmosphere: Atmosphere = dataclasses.field(default=Atmosphere())
  exposure: Exposure = dataclasses.field(default=Exposure())
  grading: Grading = dataclasses.field(default=Grading())
  sensor: Sensor = dataclasses.field(default=Sensor())
  performance: Performance = dataclasses.field(default=Performance())

  def __post_init__(self) -> None:
    """Checks that every group is an instance of its class (TypeError). The checks across groups
    wait for `check` (the `Renderer` runs it), so that a chain of `replace` calls may request an
    effect's output after the effect."""
    for f in dataclasses.fields(self):
      want = type(f.default)
      value = field_value(self, f.name)
      if not isinstance(value, want):
        raise TypeError(f"{f.name} must be a {want.__name__}, got {type(value).__name__}")

  def check(self) -> None:
    """Raises ValueError for groups that do not fit together: the sensor's effects and the post
    anti-aliasing without their outputs (`Sensor.check_outputs`), the soft area shadows' needs,
    the contact AO on a depth output that is not planar. `Renderer` runs it on construction and on
    `update_settings`."""
    self.sensor.check_outputs(self.outputs)
    if self.aa.fxaa_enabled() and self.outputs.rgb is None and self.outputs.luminance is None:
      raise ValueError("aa.mode='fxaa' filters the display color: request outputs.rgb or outputs.luminance")
    if self.aa.fxaa_enabled() and self.outputs.depth is None:
      raise ValueError("aa.mode='fxaa' finds the geometric edges in the depth: request outputs.depth")
    if self.aa.taa_enabled() and not self.outputs.shaded:
      raise ValueError('aa.mode="taa" filters a shaded image: request outputs.rgb, outputs.hdr or outputs.luminance')
    if self.aa.taa_enabled() and self.aa.spp != 1:
      raise ValueError('aa.mode="taa" is a 1-spp temporal anti-aliasing pass and needs aa.spp=1')
    if self.aa.tsr_enabled() and not self.aa.taa_enabled():
      raise ValueError('aa.tsr / aa.scale < 1.0 requires aa.mode="taa" and aa.spp=1')
    self._check_area_rays()
    if self.lighting.contact_ao and self.outputs.depth is not None and self.outputs.depth.convention != "planar":
      # The contact AO places points from planar depth (`shade/ao/contact.py`).
      raise ValueError('lighting.contact_ao > 0 needs a planar depth output (outputs.depth.convention="planar")')
    post_dof = self.post.dof_aperture > 0.0 and self.post.dof_mode == "post"
    if self.aa.scale < 1.0:
      unsupported = self.outputs.kinds - {"rgb", "hdr", "luminance"}
      if unsupported:
        raise ValueError(
          f"aa.scale < 1.0 only supports rgb, hdr, and luminance outputs (got {sorted(unsupported)}); "
          'use aa.scale=1.0 with aa.tsr="analytic"|"neural" for native-resolution AOVs'
        )
      if self.post.sss_strength > 0.0 or post_dof:
        raise ValueError("aa.scale < 1.0 does not support screen-space SSS or post DoF (use aa.scale=1.0)")
    if (self.post.sss_strength > 0.0 or post_dof) and self.outputs.hdr is not None:
      if self.outputs.hdr.dtype != "float32" or self.outputs.hdr.sqrt:
        raise ValueError("linear-HDR post effects (sss, post dof) need a float32 linear outputs.hdr")
    if (
      (self.post.sss_strength > 0.0 or post_dof)
      and self.outputs.depth is not None
      and (self.outputs.depth.convention != "planar" or self.outputs.depth.dtype != "float32")
    ):
      raise ValueError(
        "post.sss_strength > 0 and post DoF need a float32 planar depth output "
        '(outputs.depth.convention="planar", outputs.depth.dtype="float32")'
      )

  def _check_area_rays(self) -> None:
    """The soft area shadows' pass (`shadows.area_rays`) needs LTC area lights, one sample per
    pixel and a float32 position output if one is requested (ValueError)."""
    if not self.shadows.area_rays:
      return
    needs = {
      'lighting.area_lights="ltc"': self.lighting.area_lights == "ltc",
      "aa.spp=1": self.aa.spp == 1,
      'a float32 "position" output': self.outputs.position is None or self.outputs.position.dtype == "float32",
    }
    missing = [name for name, ok in needs.items() if not ok]
    if missing:
      raise ValueError(f"shadows.area_rays > 0 needs {', '.join(missing)}")

  def replace(self, changes: Mapping[str, object] | None = None, /, **groups: object) -> RenderSettings:
    """A copy with changes, each group validated (across groups: `check`): dotted fields in a
    mapping (`replace({"shadows.samples": 4})`) and / or groups by keyword, each a whole group
    (`shadows=Shadows(samples=4)`) or a mapping of its fields (`shadows={"samples": 4}`, over
    the current group); dotted keywords (`**{"shadows.samples": 4}`) work too. Dotted fields
    apply over a group given whole.

    Raises:
      ValueError: for an unknown group or field, or an invalid value.
      TypeError: for a group that is not an instance of its class.
    """
    merged = {**(changes or {}), **groups}
    expanded: dict[str, object] = {}
    for key, value in merged.items():
      if key in _GROUPS and isinstance(value, Mapping):
        for name, v in value.items():
          dotted_key = f"{key}.{name}"
          if dotted_key not in merged:
            expanded[dotted_key] = v
      else:
        expanded[key] = value
    changes = expanded
    whole: dict[str, object] = {}
    fields: dict[str, dict[str, object]] = {}
    for key, value in changes.items():
      group, dotted, name = key.partition(".")
      if group not in _GROUPS:
        raise ValueError(f"unknown setting {key!r}: groups are {sorted(_GROUPS)} (or 'group.field')")
      if dotted:
        if name not in _GROUPS[group]:
          raise ValueError(f"unknown setting {key!r}: {group} has {sorted(_GROUPS[group])}")
        fields.setdefault(group, {})[name] = value
      else:
        whole[group] = value
    for group, values in fields.items():
      base = whole.get(group, self.group(group))
      if not isinstance(base, _GROUP_TYPES):
        raise TypeError(f"{group} must be a settings group, got {type(base).__name__}")
      whole[group] = replace_named(base, values)
    return replace_named(self, whole)

  def _need_vndf_temporal(self) -> bool:
    """Whether 1-spp VNDF reflections need temporal frame progression."""
    return (
      self.outputs.lit
      and self.surfaces.shading != "unlit"
      and self.reflections.enabled
      and self.reflections.mode == "vndf"
      and self.aa.spp == 1
    )

  def _temporal_aux_outputs(self, kinds: frozenset[str], *, svgf: bool, rtao: bool, taa: bool) -> dict[str, object]:
    """Internal G-buffer and motion outputs required by SVGF, RTAO, TAA or VNDF."""
    added: dict[str, object] = {}
    if svgf or rtao or taa:
      if self.outputs.motion is None:
        added["motion"] = internal_half_motion(status=True)
      elif not self.outputs.motion.status:
        added["motion"] = MotionOutput(status=True)
    elif self._need_vndf_temporal() and self.outputs.motion is None:
      added["motion"] = internal_half_motion(status=False)
    if svgf or rtao:
      for name, spec in (
        ("position", FloatOutput()),
        ("normal", NormalOutput(frame="shading", dtype="float16")),
        ("seg", IdOutput()),
        ("roughness", FloatOutput(dtype="float16")),
      ):
        if name not in kinds:
          added[name] = spec
    if rtao:
      for name, spec in (
        ("direct", FloatOutput()),
        ("indirect", FloatOutput()),
        ("metallic", FloatOutput(dtype="float16")),
      ):
        if name not in kinds:
          added[name] = spec
    return added

  def written_outputs(self) -> Outputs:
    """The outputs the render writes: `outputs` plus internal buffers required by deferred display,
    SVGF denoising, RTAO, TAA, contact AO, soft area shadows, or VNDF temporal seeding."""
    svgf, rtao, taa = self.svgf_enabled(), self.rtao_enabled(), self.taa_enabled()
    if not (self.deferred_display() or self._need_vndf_temporal()):
      return self.outputs
    kinds = self.outputs.kinds
    added = self._temporal_aux_outputs(kinds, svgf=svgf, rtao=rtao, taa=taa)
    post_dof = self.post.dof_aperture > 0.0 and self.post.dof_mode == "post"
    if self.deferred_display() and "hdr" not in kinds:
      need_f32 = self.post.sss_strength > 0.0 or post_dof or svgf or rtao
      added["hdr"] = FloatOutput() if need_f32 else internal_sqrt_hdr()
    if (
      self.contact_ao() or self.post.sss_strength > 0.0 or post_dof or svgf or rtao or taa
    ) and "depth" not in kinds:
      added["depth"] = DepthOutput()
    if self.post.sss_strength > 0.0 and "seg" not in kinds and "seg" not in added:
      added["seg"] = IdOutput()  # Burley SSS bilateral stop on instance segment id
    if self.area_rays():  # the soft area shadows' inputs (`shade/shadows/area.py`)
      if "position" not in kinds and "position" not in added:
        added["position"] = FloatOutput()
      if "normal" not in kinds and "normal" not in added:
        added["normal"] = NormalOutput(frame="geometric", dtype="float16")
    return replace_named(self.outputs, added) if added else self.outputs

  def svgf_enabled(self) -> bool:
    """Whether the SVGF temporal-spatial denoiser runs (`post.denoiser == 'svgf'`)."""
    return self.post.denoiser == "svgf" and self.outputs.has_color and self.surfaces.shading != "unlit"

  def rtao_enabled(self) -> bool:
    """Whether the 1-spp RTAO pass runs (`lighting.rtao` on lit color renders)."""
    return (
      self.lighting.rtao
      and self.lighting.rtao_strength > 0.0
      and self.outputs.has_color
      and self.surfaces.shading != "unlit"
    )

  def taa_enabled(self) -> bool:
    """Whether the 1-spp TAA pass runs (`aa.mode == 'taa'` on color renders)."""
    return self.aa.taa_enabled() and self.outputs.has_color

  def tsr_enabled(self) -> bool:
    """Whether opt-in Temporal Super-Resolution runs (`aa.tsr != 'off'` or `aa.scale < 1.0`)."""
    return self.aa.tsr_enabled() and self.taa_enabled()

  def soft_shadow_filter(self) -> bool:
    """Whether 1- or 2-ray blue-noise blocker-distance penumbra filtering runs (`penumbra` mode)."""
    return (
      self.shadows.filter == "penumbra"
      and self.shadows.enabled
      and self.shadows.samples in (1, 2)
      and self.aa.spp == 1
      and self.outputs.has_color
      and self.surfaces.shading != "unlit"
    )

  def shadow_temporal_compaction(self) -> bool:
    """Whether `iso-native` shadow-edge temporal compaction (`AWAY / EDGE / SETTLED`) runs."""
    return (
      self.shadows.temporal_compaction
      and self.shadows.enabled
      and self.aa.spp == 1
      and self.taa_enabled()
      and self.outputs.has_color
      and self.surfaces.shading != "unlit"
    )

  def deferred_without_auto(self) -> bool:
    """Whether deferred display is required for a reason other than automatic exposure."""
    post_dof = self.post.dof_aperture if self.post.dof_mode == "post" else 0.0
    return self.outputs.has_color and deferred(
      auto_exposure=False,
      aberration=self.sensor.aberration,
      grading=self.grading,
      contact_ao=self.contact_ao(),
      area_rays=self.area_rays(),
      bloom=self.post.bloom_strength,
      sss=self.post.sss_strength,
      dof=post_dof,
      denoiser=self.svgf_enabled(),
      rtao=self.rtao_enabled(),
      taa=self.taa_enabled(),
      soft_filter=self.soft_shadow_filter(),
    )

  def deferred_display(self) -> bool:
    """Whether the display is written by the deferred display pass from the frame's HDR image
    (`core/post/display/deferred.py`): automatic exposure, chromatic aberration, grading, contact
    AO, area shadows, bloom, screen-space SSS, post linear-HDR DoF, SVGF, RTAO or TAA with a
    color output."""
    return self.auto_exposure() or self.deferred_without_auto()

  def area_rays(self) -> int:
    """The soft area shadows' rays per light and pixel (`shadows.area_rays`; 0 unlit, without
    shadows or without a color output)."""
    lit = self.outputs.has_color and self.surfaces.shading != "unlit" and self.shadows.enabled
    return self.shadows.area_rays if lit else 0

  def contact_ao(self) -> float:
    """The contact AO's strength (`lighting.contact_ao`; 0 unlit or without a color output)."""
    return self.lighting.contact_ao if self.outputs.has_color and self.surfaces.shading != "unlit" else 0.0

  def depth_with_rgb(self) -> bool:
    """Whether every camera writing the color writes its depth too (`CameraSpec.outputs` leaving
    it out): the input of contact AO, screen-space SSS, post DoF, FXAA, SVGF, RTAO and TAA."""
    post_dof = self.post.dof_aperture > 0.0 and self.post.dof_mode == "post"
    return (
      self.contact_ao() > 0.0
      or self.aa.fxaa_enabled()
      or self.post.sss_strength > 0.0
      or post_dof
      or self.svgf_enabled()
      or self.rtao_enabled()
      or self.taa_enabled()
    )

  def seg_with_rgb(self) -> bool:
    """Whether every camera writing the color writes its segmentation id too (Burley SSS, SVGF
    and RTAO edge-stopping)."""
    return self.post.sss_strength > 0.0 or self.svgf_enabled() or self.rtao_enabled()

  def auto_exposure(self) -> bool:
    """Whether every camera image is metered (`exposure.mode` "auto"): a color output of lit
    shading ("unlit" shows the base colors as they are)."""
    return self.exposure.mode == "auto" and self.outputs.has_color and self.surfaces.shading != "unlit"

  def group(self, name: str) -> SettingsGroup:
    """The settings group `name` (a name known only at runtime: "shadows", ...)."""
    value = field_value(self, name)
    if not isinstance(value, _GROUP_TYPES):  # `__post_init__` checked every group's type
      raise TypeError(f"{name} is not a settings group")
    return value

  def flat(self) -> dict[str, object]:
    """The "group.field" -> value table of every field."""
    return {
      f"{group}.{f.name}": field_value(self.group(group), f.name)
      for group in _GROUPS
      for f in dataclasses.fields(self.group(group))
    }

  def diff(self, other: RenderSettings) -> dict[str, object]:
    """The "group.field" values of `other` that differ from this one's (`self.replace(**d) ==
    other`)."""
    mine = self.flat()
    return {k: v for k, v in other.flat().items() if mine[k] != v}

  @classmethod
  def fields_table(cls) -> list[FieldInfo]:
    """Every field, walked from the groups' metadata: name, runtime, rebuild, default (the value
    in `RenderSettings()`: e.g. `outputs.rgb` is a `ColorOutput()` there, None in `Outputs()`)."""
    defaults = cls()
    return [
      FieldInfo(
        name=f"{group}.{f.name}",
        runtime=bool(f.metadata.get("runtime")),
        rebuild=f.metadata.get("rebuild"),
        default=field_value(defaults.group(group), f.name),
      )
      for group in _GROUPS
      for f in dataclasses.fields(defaults.group(group))
    ]

  def rebuild_inputs(self, rebuild: Rebuild) -> tuple[object, ...]:
    """The values of the fields whose change rebuilds `rebuild` (part of that structure's key:
    `core/pipeline/baked.py`)."""
    return tuple(field_value(self.group(group), name) for group, name in _rebuild_fields(rebuild))

  @classmethod
  def fast(cls, **overrides: object) -> RenderSettings:
    """Maximum-throughput RL preset (`FAST`) with optional dotted or group overrides."""
    base = cls().replace(FAST)
    return base.replace(**overrides) if overrides else base

  @classmethod
  def balanced(cls, **overrides: object) -> RenderSettings:
    """Balanced default preset (`BALANCED`) with optional dotted or group overrides."""
    base = cls().replace(BALANCED)
    return base.replace(**overrides) if overrides else base

  @classmethod
  def quality(cls, **overrides: object) -> RenderSettings:
    """Noise-free lookdev / synthetic-data preset (`QUALITY`) with optional overrides."""
    base = cls().replace(QUALITY)
    return base.replace(**overrides) if overrides else base


@functools.cache
def _rebuild_fields(rebuild: Rebuild) -> tuple[tuple[str, str], ...]:
  """The (group, field) names whose metadata names `rebuild`."""
  rows = RenderSettings.fields_table()
  return tuple((g, n) for g, _, n in (f.name.partition(".") for f in rows if f.rebuild == rebuild))


# Group name -> its field names.
_GROUPS: Final = {
  g.name: frozenset(f.name for f in dataclasses.fields(RenderSettings().group(g.name)))
  for g in dataclasses.fields(RenderSettings)
}


# Maximum training throughput, still PBR (`RenderSettings().replace(FAST)`; the prebuilt kernels
# hold its own build, `core/build/variants/tiers.py` "fast"): every light point-form and exact, no
# cap (the capped light loop's ranking and slots cost more than the lights they skip: a cap of 16
# made Intel Sponza's 10003 candles -31 % slower at 512^2 x 512 worlds, 443 vs 339 ms, and a
# 5-light robot lab whose moving light re-lights GI every frame +23 %; it pays only at one world,
# where Sponza's longest cells set the frame: 6.3 vs 10.9 ms, RTX PRO 6000), shadow rays for the 2
# strongest casters only, no reflection rays (a MuJoCo `reflectance` stays a specular F0; its ray:
# +50 % GPU), opaque shadows, 2 translucent layers and isotropic texture filtering. Against the
# default (RTX PRO 6000, 512^2 x 512 worlds): a large office interior -58 % frame time (70.7 vs
# 169.7 ms), other interiors -63..-67 %, a feature-dense room -38 %, an open courtyard -29 %, robot
# / HDRI tabletops about -20 %. Its tier's OptiX register caps are lower
# (`core/build/variants/registers.OPTIX_REGISTERS`).
FAST: Final[Mapping[str, object]] = types.MappingProxyType(
  {
    "lighting.area_lights": "point",
    "lighting.max_exact": None,
    "lighting.visible_lights": False,
    "lighting.contact_ao": 0.0,
    "shadows.samples": 1,
    "shadows.max_casters": 2,
    "shadows.translucent": "off",
    "reflections.enabled": False,
    "reflections.max_exact": None,
    "transparency.max_layers": 2,
    "surfaces.anisotropy": 1,
    "aa.spp": 1,
    "aa.mode": "none",
  }
)

# Balanced preset (`RenderSettings().replace(BALANCED)`): full PBR lighting/reflections, 2-ray
# temporally stratified soft shadows, analytic dynamic contact AO, and 1-spp temporal anti-aliasing
# (`aa.mode="taa"`, `aa.spp=1`) for crisp rollout / video sequences.
BALANCED: Final[Mapping[str, object]] = types.MappingProxyType(
  {
    "lighting.area_lights": "ltc",
    "lighting.max_exact": 4,
    "lighting.visible_lights": True,
    "lighting.contact_ao": 0.35,
    "shadows.samples": 1,
    "shadows.filter": "penumbra",
    "shadows.max_casters": 4,
    "shadows.translucent": "transmittance",
    "reflections.enabled": True,
    "reflections.shadows": "off",
    "reflections.max_exact": 2,
    "transparency.max_layers": 4,
    "surfaces.anisotropy": 8,
    "aa.spp": 1,
    "aa.mode": "taa",
    "post.tone_mapper": "pbr_neutral",
    "post.bloom_strength": 0.0,
  }
)

# Noise-free lookdev / synthetic-data preset (`RenderSettings().replace(QUALITY)`): AgX tone
# mapping, 1-spp TAA, 2-ray blue-noise blocker-distance penumbra soft shadows, sun-shadowed
# reflections, 8 shadow casters / exact lights, analytic contact AO and subtle HDR bloom.
QUALITY: Final[Mapping[str, object]] = types.MappingProxyType(
  {
    "post.tone_mapper": "agx",
    "aa.spp": 1,
    "aa.mode": "taa",
    "reflections.shadows": "sun",
    "shadows.samples": 2,
    "shadows.filter": "penumbra",
    "shadows.max_casters": 8,
    "lighting.max_exact": 8,
    "lighting.contact_ao": 0.5,
    "post.bloom_strength": 0.08,
  }
)


def mapped(
  base: RenderSettings, fields: Mapping[str, object | None], overrides: Mapping[str, object] | None = None
) -> RenderSettings:
  """How a foreign render config becomes `RenderSettings`, one rule for every adapter (MuJoCo
  Warp's `create_render_context`, Newton's `RenderConfig`, Isaac Lab's `RaywarpRendererCfg`,
  mjlab's sensor flags): `base` (the default, `RenderSettings()`, unless the caller gives its
  own), then the config's mapped `fields` ("group.field" keys; None: the config leaves it unset,
  `base`'s kept), then the user's dotted `overrides` (their keys win)."""
  given = {key: value for key, value in fields.items() if value is not None}
  return base.replace(**given).replace(**dict(overrides or {}))
