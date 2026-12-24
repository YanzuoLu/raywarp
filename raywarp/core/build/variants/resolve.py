"""Turns the user's settings into what the render kernels are compiled for: `resolve_features`
maps settings x scene capabilities x per-world declaration x device to the kernel
specialization (`Features`) and the runtime parameters (`Params`), made canonical
(`core/build/variants/canonical.py`: the fields a kernel cannot see collapsed, so equal code means
one cached kernel).

A pure function (host values only, nothing allocated on a device): the Renderer calls it when
its settings change, and anything that needs to know what a configuration compiles (the OptiX
backend's build key, the Newton adapters) reads its result instead of the Renderer's state.
"auto" settings resolve against what the scene uses (`GpuScene.capabilities`) and what the
`PerWorld` declaration randomizes (a per-world `material.coat_weight` compiles clearcoat in, ...):
per-world fields come only from that declaration, so writing a per-world table never
reconfigures.
"""

from __future__ import annotations

import dataclasses
import weakref
from typing import TYPE_CHECKING, Final, NamedTuple, final

import numpy as np
import warp as wp

from raywarp._base.types import MESH_LIKE, ROW_MEDIUM, TWO_SIDED, ShadingFlag, ShapeType, TexRole
from raywarp.core.build.variants import tiers
from raywarp.core.kernels import reflections
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import (
  LIGHT_FORM_GENERAL,
  PLANES_SOME,
  RUNTIME_LIGHTS,
  SMALL_LIGHTS_MAX,
  Features,
  LayerFeatures,
  LightFeatures,
  MaterialFeatures,
  ShadowFeatures,
  SurfaceFeatures,
  TuningFeatures,
  plane_form,
  small_form,
)
from raywarp.core.kernels.abi.output_layout import check_outputs, layout_of
from raywarp.core.pipeline.derive.fields import COAT_FIELDS
from raywarp.core.pipeline.gpu_scene.gpu_scene import shadow_free, shadow_transmit
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.upload.optics import OpticsInputs
from raywarp.core.pipeline.worlds import optics as world_optics
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.lights.bvh import LIGHT_BVH_MIN_LIGHTS
from raywarp.core.trace import backend as trace_backend
from raywarp.core.trace.rays import primary
from raywarp.settings import RenderSettings
from raywarp.settings import fields as settings_fields
from raywarp.settings.outputs import Outputs

if TYPE_CHECKING:
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene, PreparedMaterialCapabilities
  from raywarp.core.pipeline.platform.device import DeviceCaps
  from raywarp.core.pipeline.worlds.sharing import Layout, PerWorld

# Measured tuning defaults (per-architecture tuning sweeps).
DEFAULT_MAX_REGISTERS: Final = 96
# The optics inputs of no material choice (`_switched_optics`).
_NO_OPTICS: Final = OpticsInputs(
  medium=np.zeros((0, 4), np.float32),
  volume=np.zeros(0, bool),
  see=np.zeros((0, 3), np.float32),
  see_alpha=np.zeros(0, np.float32),
  transmissive=np.zeros(0, bool),
  base=np.zeros((0, 4), np.float32),
  color=np.zeros((0, 4), np.float32),
  doubled=np.zeros(0, bool),
  closed=np.zeros(0, bool),
  chord=np.zeros(0, np.float32),
  material=np.zeros(0, np.int32),
)
# Light count from which lighting.light_grid="auto" builds the light grid: below it the grid's
# cell lookup and dynamic light loop cost more than iterating lights inline (up to 16 lights fit
# inline without Light Grid setup or wavefront fallback).
GRID_MIN_LIGHTS: Final = 17
# `Features.glossy` / `Toggles.glossy` values for traced reflections (`reflections.enabled` /
# `reflections.mode`): 0 off, 1 GGX dominant direction, 2 1-spp GGX VNDF spherical-cap sampling.
GLOSSY_DOMINANT: Final = 1
GLOSSY_VNDF: Final = 2
# Spread of a caster's RGB transmittance above which it tints shadows (else gray).
_TINT_SPREAD: Final = 1e-6


@final
@dataclasses.dataclass(frozen=True)
class RenderCaps:
  """What one Renderer offers the feature resolution, fixed at its construction.

  Attributes:
    scene: the GpuScene (its capabilities, environment, lights and tables).
    layout: the shared-scenery layout (`sharing.decide`).
    ncam: cameras.
    bundle: the cameras trace ray bundles (`CameraSpec.rays`).
    distortion: a camera has a lens model (a fisheye, `CameraSpec.distortion`).
    The last two choose the camera model (`camera_model`), never what a build compiles.
    uniform: every camera has the same resolution (the motion output needs it).
    nworld: number of worlds (for `tuning.small_workload_software_max_pixels`).
    npix: total camera pixels per world (for `tuning.small_workload_software_max_pixels`).
  """

  scene: GpuScene
  layout: Layout
  ncam: int
  bundle: bool
  distortion: bool
  uniform: bool
  nworld: int = 1
  npix: int = 0


@final
class Resolution(NamedTuple):
  """What `resolve_features` resolves.

  Attributes:
    features: effective `Features` (what the host and kernels inspect).
    params: runtime parameters (`Params`, with `Toggles` of the effective Features).
    effective: same as `features` (kept as explicit field for callers).
    relight: the GI relight kernel's build (`relight_build`; None without GI).
    camera: the cameras' model (`camera_model`): the ray-generation program launched.
  """

  features: Features
  params: kernel_structs.Params
  effective: Features
  relight: Features | None
  camera: primary.CameraModel


def resolve_features(
  settings: RenderSettings,
  caps: RenderCaps,
  per_world_decl: PerWorld | None,
  device: DeviceCaps,
  *,
  casters: int,
) -> Resolution:
  """The features and runtime parameters of `settings` for `caps` on `device` (ValueError for
  settings the scene or backend cannot honor: environment=True without maps, motion with
  per-camera resolutions, a graph reading occlusion without path tracing). `casters`: `shadow_casters` of the call's slots."""
  graph = caps.scene.graph
  if graph is not None and graph.program.reads_occlusion() and not settings.path.samples:
    raise ValueError("a material graph reads ambient occlusion, which only path tracing computes (path.samples > 0)")
  effective = _resolve(settings, caps, per_world_decl, device, casters=casters)
  params = _params(settings, caps)
  params.rt = toggles.of(effective)
  if effective.glossy and settings.reflections.mode == "vndf":
    params.rt.glossy = GLOSSY_VNDF
  relight = relight_build(settings, caps, per_world_decl, device, casters=casters) if effective.gi else None
  declared = frozenset(per_world_decl.fields()) if per_world_decl is not None else frozenset()
  model = camera_model(caps, declared)
  return Resolution(effective, params, effective, relight, model)


def camera_model(caps: RenderCaps, declared: frozenset[str]) -> primary.CameraModel:
  """The camera model of a renderer's cameras (`primary.CameraModel`): ray bundles (every camera has
  one or none); a lens model (a fisheye, OpenCV distortion, or per-world "camera.distortion");
  else the pinhole."""
  if caps.bundle:
    return primary.BUNDLE
  if caps.distortion or "camera.distortion" in declared:
    return primary.DISTORTION
  return primary.PINHOLE


def relight_build(
  settings: RenderSettings, caps: RenderCaps, per_world_decl: PerWorld | None, device: DeviceCaps, *, casters: int
) -> Features:
  """The GI relight kernel's build of `settings` (`kernels/probe.relight_features`): resolved
  without the scene in every field a tier build can take from it (`tiers.SCENE_FREE`,
  `tiers.BOUND_FREE`: every class, structure and light), the general light loop; the same for
  every scene, so that the relight kernel is one per probe-relevant settings (the prebuilt
  bundle's: one per tier). The translucent layers are compiled in whatever the settings say, read
  from the relight word (`tiers.SETTING_FIELDS`). The live material UV mappings stay the scene's:
  the relight launches the software geometry struct of the frame, whose layout they select
  (`frame_structs.geometry`)."""
  from raywarp.core.kernels import probe  # noqa: PLC0415  # import cycle: probe -> features.gi -> ... -> resolve

  free = (tiers.SCENE_FREE | tiers.BOUND_FREE) - {"live_material_uv"}
  layered = settings.replace(**{"transparency.enabled": "auto"})
  f = _resolve(layered, caps, per_world_decl, device, casters=casters, free=free, general=True)
  return probe.relight_features(f)


# The analytic primitives whose solid glass `Features.glass_shapes` is on for.
_GLASS_SHAPE_TYPES: Final = tuple(
  int(t) for t in (ShapeType.SPHERE, ShapeType.BOX, ShapeType.CAPSULE, ShapeType.ELLIPSOID, ShapeType.CYLINDER)
)
_GLASS_SHAPE_SET: Final = frozenset(_GLASS_SHAPE_TYPES)
# Per-GpuScene weak caches (keyed by `id(scene)` since `GpuScene` is an unhashable dataclass) for
# immutable device arrays so repeated `resolve_features` / `relight_build` / `settings.replace`
# calls never stall on redundant GPU->CPU `host_copy` syncs.
_INSTANCE_TYPE_CACHE: Final[dict[int, tuple[weakref.ref[object], np.ndarray]]] = {}
_FOLDED_RGB_CACHE: Final[dict[int, tuple[weakref.ref[object], bool]]] = {}


def _cache_get[T](table: dict[int, tuple[weakref.ref[object], T]], scene: object) -> T | None:
  found = table.get(id(scene))
  if found is not None and found[0]() is scene:
    return found[1]
  return None


def _cache_put[T](table: dict[int, tuple[weakref.ref[object], T]], scene: object, value: T) -> T:
  key = id(scene)

  def _forget(ref: weakref.ref[object]) -> None:
    if table.get(key, (None,))[0] is ref:
      table.pop(key, None)

  try:
    ref = weakref.ref(scene, _forget)
  except TypeError:
    return value
  table[key] = (ref, value)
  return value


def _instance_types_host(scene: GpuScene) -> np.ndarray:
  """Cached host view of immutable `scene.instance_type` (at most one D2H per GpuScene)."""
  cached = _cache_get(_INSTANCE_TYPE_CACHE, scene)
  if cached is None:
    cached = _cache_put(_INSTANCE_TYPE_CACHE, scene, np.asarray(host_copy(scene.instance_type)))
  return cached


def _has_folded_rgb(scene: GpuScene) -> bool:
  """Cached check for folded constant-RGB texture sentinel (`tex_affine[RGB, 1, 3] != 0.0`)."""
  cached = _cache_get(_FOLDED_RGB_CACHE, scene)
  if cached is not None:
    return cached
  affine_rows = scene.tables.get("material.tex_affine")
  result = (
    affine_rows is not None
    and affine_rows.shape[2] > int(TexRole.RGB)
    and bool(np.any(host_copy(affine_rows)[:1, :, int(TexRole.RGB), 1, 3] != 0.0))
  )
  return _cache_put(_FOLDED_RGB_CACHE, scene, result)
# The layered lobes off (unlit and unshaded renders read none of them).
NO_LAYERS: Final[LayerFeatures] = {
  "specular_anisotropy": False,
  "fuzz": False,
  "coat_layer": False,
  "coat_normal": False,
  "coat_normal_map": False,
  "layered_maps": False,
  "horizon_fade": False,
}


def _canonical_surfaces(f: Features) -> Features:
  """Surface, transparency, and geometry moot-field collapses for `canonical`."""
  if not f.transparency:
    f = dataclasses.replace(f, transmissive=False)
  if not (f.transparency and f.transmissive):
    f = dataclasses.replace(f, refraction=False)
  if not f.refraction:
    f = dataclasses.replace(f, glass_shapes=False)
  if not f.glossy:
    f = dataclasses.replace(f, hit_light_cap=0)
  if not f.normal_map:
    f = dataclasses.replace(f, scaled_normal_map=False, horizon_fade=False)
  if not f.clearcoat:
    f = dataclasses.replace(f, coat_layer=False, coat_normal=False, coat_normal_map=False)
  if not f.textures:
    f = dataclasses.replace(f, coat_normal_map=False, layered_maps=False)
  if not (f.specular_anisotropy or f.fuzz):
    f = dataclasses.replace(f, layered_maps=False)
  if not {int(ShapeType.MESH), int(ShapeType.SDF)} & set(f.shape_types):
    f = dataclasses.replace(f, mesh_frames=False, vertex_normals=False, vertex_colors=False)
  return f


def canonical(f: Features) -> Features:
  """`f` with unreachable/moot fields collapsed (idempotent)."""
  if f.unlit:
    f = _unlit(f)
  if not f.any_rgb:
    f = _unshaded(f)
  if not f.diffuse_roughness:
    f = dataclasses.replace(f, diffuse_roughness_map=False)
  if not f.shadows:
    f = dataclasses.replace(f, shadow_samples=1, budget=0)
  elif not 0 < f.budget < (f.light_cap or (f.nlight if f.nlight != RUNTIME_LIGHTS else f.budget + 1)):
    f = dataclasses.replace(f, budget=0)
  if small_form(f.light_forms):
    f = dataclasses.replace(f, budget=0, light_cap=0)
  if not f.nlight:
    f = dataclasses.replace(f, culling=False, textured_lights=False, light_linking=False)
  return _canonical_surfaces(f)


def _no_lights(f: Features) -> Features:
  return dataclasses.replace(
    f,
    nlight=0,
    has_spot=False,
    ies=False,
    textured_lights=False,
    light_linking=False,
    shadows=False,
    culling=False,
    light_cap=0,
    hit_light_cap=0,
    area_lights=False,
    headlight=False,
    visible_lights=False,
  )


def _unlit(f: Features) -> Features:
  return dataclasses.replace(
    _no_lights(f),
    env_lit=False,
    normal_map=False,
    orm_map=False,
    specular_aa=False,
    vertex_normals=False,
    light_panels=False,
    gi=False,
    glossy=0,
    reflection_shadows=0,
    translucent_shadows=False,
    tinted_shadows=False,
    sun_disc=False,
    diffuse_roughness=False,
    clearcoat=False,
    specular_weight=False,
    unlit_emission=False,
    **NO_LAYERS,
  )


def _unshaded(f: Features) -> Features:
  textures = f.alpha_cutout
  return dataclasses.replace(
    _no_lights(f),
    env_lit=False,
    env_background=False,
    textures=f.textures and textures,
    base_color_map=False,
    normal_map=False,
    orm_map=False,
    emissive_map=False,
    opacity_map=f.opacity_map and textures,
    diffuse_roughness_map=False,
    specular_weight=False,
    **NO_LAYERS,
    anisotropy=1,
    specular_aa=False,
    vertex_normals=False,
    transparency=False,
    light_panels=False,
    transmissive=False,
    refraction=False,
    glass_shapes=False,
    flex_materials=False,
    spp=1,
  )


def _surface_aovs_only(f: Features, out: Outputs) -> Features:
  """Collapses lighting, shadows, GI, reflections, transparency, refraction, fog, and lighting-only
  BRDF/layer lobes for surface-AOV-only renders (`Outputs.shaded and not Outputs.lit`), keeping
  exact material evaluation for `albedo`, shading `normal`, `roughness`, `metallic`, and `emission`
  (including `visible_lights` and clearcoat attenuation when `emission` is requested)."""
  want_emission = out.emission is not None
  return dataclasses.replace(
    _no_lights(f),
    visible_lights=f.visible_lights if want_emission else False,
    fog=False,
    env_lit=False,
    env_background=False,
    gi=False,
    glossy=0,
    reflection_shadows=0,
    light_panels=False,
    translucent_shadows=False,
    tinted_shadows=False,
    sun_disc=False,
    transparency=False,
    transmissive=False,
    refraction=False,
    glass_shapes=False,
    diffuse_roughness=False,
    diffuse_roughness_map=False,
    specular_weight=False,
    clearcoat=f.clearcoat if want_emission else False,
    unlit_emission=f.unlit_emission if want_emission else False,
    specular_anisotropy=False,
    fuzz=False,
    coat_layer=f.coat_layer if want_emission else False,
    coat_normal=False,
    coat_normal_map=False,
    layered_maps=False,
    horizon_fade=False,
  )


def _resolve(
  settings: RenderSettings,
  caps: RenderCaps,
  per_world_decl: PerWorld | None,
  device: DeviceCaps,
  *,
  casters: int,
  free: frozenset[str] = frozenset(),
  general: bool = False,
) -> Features:
  """The Features of `settings` (`resolve_features`); `free`: fields resolved without the scene
  (used by `relight_build`); `general`: force the general light loop."""
  s, scene, layout = settings, caps.scene, caps.layout
  declared = frozenset(per_world_decl.fields()) if per_world_decl is not None else frozenset()
  small_max = tuning.current().small_workload_software_max_pixels
  traversal = s.performance.traversal
  if traversal == "auto" and small_max > 0 and caps.npix > 0 and caps.nworld * caps.npix <= small_max:
    traversal = "software"
  backend = trace_backend.select(traversal, scene, device, layout)
  shaded, sc, nflexprim = s.outputs.shaded, scene.capabilities, scene.deformables.nprim
  grid = _grid(s, scene.nlight)
  lights, glossy = _lights(s, scene, declared, free, grid=grid), _glossy(s)
  check_outputs(s, scene)
  alpha = per_world_decl is not None and per_world_decl.alpha
  surfaces = _surfaces(s, scene, declared, free, alpha=alpha)
  types = tuple(sc.shape_types)
  motion = _motion(s, uniform=caps.uniform)
  if free:
    # A scene-free relight build's shape types.
    inlined = backend.name != "optix"
    types = tiers.geometry_kinds(types, backend.shape_types, every="shape_types" in free, flex="flex" in free, inlined=inlined)
  features = Features(
    shape_types=types,
    traversal=backend.name,
    **_tuning(types, device, shaded=shaded, nflexprim=0 if "flex" in free else nflexprim),
    spp=1,
    any_rgb=shaded,
    fog=shaded and ("fog" in free or s.atmosphere.fog or "fog.range" in declared),
    unlit=shaded and s.surfaces.shading == "unlit",
    **lights,
    **_shadows(s, scene, layout, declared, free, casters=casters, glossy=glossy, alpha=alpha),
    **surfaces,
    **(_layers(scene, declared, free, shaded=shaded, surfaces=surfaces) if s.openpbr.layers is not False else NO_LAYERS),
    specular_aa=shaded,  # always on (no setting): `canonical` turns it off where unread
    **_materials(s, scene, declared, free, glossy=glossy, area_lights=lights["area_lights"], alpha=alpha),
    mesh_frames=("mesh_frames" in free or sc.mesh_frames) and backend.mesh_frames,
    motion=motion,
    gi=(s.gi.enabled or "gi" in free) and shaded,
    glossy=glossy,
    visible_lights=shaded and ("visible_lights" in free or (sc.visible_lights and s.lighting.visible_lights)),
    shared="shared" in free or layout.nshared > 0,
    world_tree="world_tree" in free or len(scene.rendered) - layout.nshared - len(layout.planes) + nflexprim > 0,
    compact_poses="compact_poses" in free or layout.compact,
    visibility="visibility" in free or layout.nvisible > 0,
    planes=PLANES_SOME if "planes" in free else plane_form(backend.analytic_planes(scene, layout)),
    run_sampling=False,
    switches=0,
    scene_free=bool(free),
    out_word=0 if backend.name == "optix" else layout_of(s.written_outputs()).word,
  )
  surface_only = shaded and not s.outputs.lit and not free
  if surface_only:
    features = _surface_aovs_only(features, s.outputs)
  nlight_for_loop = 0 if surface_only else scene.nlight
  formed = dataclasses.replace(features, light_forms=_light_forms(features, nlight_for_loop, grid=grid or general))
  return canonical(dataclasses.replace(formed, nlight=_light_count(formed, nlight_for_loop)))


def _grid(s: RenderSettings, nlight: int) -> bool:
  """Whether the settings `s` build the light grid for a scene of `nlight` lights (skipped when
  the Light BVH handles the scene: `light_bvh=True` or `"auto"` above `LIGHT_BVH_MIN_LIGHTS`)."""
  bvh_opt = s.lighting.light_bvh
  if bvh_opt is True or (bvh_opt == "auto" and nlight > LIGHT_BVH_MIN_LIGHTS):
    return False
  grid = s.lighting.light_grid
  return nlight >= GRID_MIN_LIGHTS if grid == "auto" else grid


def _light_forms(f: Features, nlight: int, *, grid: bool) -> int:
  """Features.light_forms of `f` for a scene of `nlight` lights (also in a tier build:
  `tiers.LOOP_FORM`): none without the camera rays' shadowed loop, else the small form when the
  table fits it (SMALL_LIGHTS_MAX lights, whatever the budget and the cap: a lower count never
  leaves it) and the scene builds no light grid (`grid`; an OptiX tier build compiles the grid's
  lookup in and binds it, `tiers.BOUND_FREE`), the general one when not. The small form has
  `nlight` entries, also in a tier build (each entry compiled in unused costs its light term and
  shadow-ray site: a 2-light fast raygen +9.6 % SASS with one more; the count bound within a
  larger form left +0.40-0.95 %), but with soft shadows (`Features.shadow_samples` > 1, the
  sampled variants: their few small-light scenes do not pay for their own builds) the largest.
  IES builds follow the same rule: an interior with IES profiles and 4 lights ran default 3.3x
  slower in the general form than in its small form (RTX PRO 6000, 512 worlds at 512^2)."""
  if not (f.any_rgb and f.shadows and not f.unlit):
    return 0
  size = SMALL_LIGHTS_MAX
  if not 0 < nlight <= size or grid:
    return LIGHT_FORM_GENERAL
  return size if f.nlight == RUNTIME_LIGHTS and f.shadow_samples > 1 else nlight


def _light_count(f: Features, nlight: int) -> int:
  """Features.nlight of `f` with light-loop form `f.light_forms` for a scene of `nlight` lights:
  a tier build's run-time count (RUNTIME_LIGHTS) is the scene's where its small form has exactly
  that many entries (one build per count either way; a constant bound: a 2-light fast raygen
  -7.1 % SASS)."""
  return nlight if f.nlight == RUNTIME_LIGHTS and 0 < small_form(f.light_forms) == nlight else f.nlight


def _env_lit(s: RenderSettings, scene: GpuScene) -> bool:
  """Whether the environment maps light the scene ("auto": as the scene says)."""
  env = scene.environment
  if s.environment.enabled == "auto":
    return env.lit
  if s.environment.enabled and not env.lit:
    raise ValueError(
      "environment.enabled=True needs a scene with a lighting environment map (this scene has none, or only a"
      " background map such as a MuJoCo skybox: pass envmap= to light it)"
    )
  return s.environment.enabled


def _tuning(shape_types: tuple[int, ...], device: DeviceCaps, *, shaded: bool, nflexprim: int) -> TuningFeatures:
  """block_dim, max_registers, ordered_traversal of a build for `shape_types`: `tuning.current()`,
  None = measured default."""
  perf = tuning.current()
  types = set(shape_types)
  has_meshes = bool(set(MESH_LIKE) & types) or int(ShapeType.FLEX) in types
  block_dim = perf.block_dim
  if block_dim is None:
    block_dim = device.default_block_dim(has_meshes=has_meshes)
  ordered = perf.ordered_traversal
  if ordered is None:
    ordered = shaded and (has_meshes or not device.blackwell_rtx)
  return {
    "block_dim": block_dim,
    # A CUDA register cap (no meaning on the CPU: one CPU kernel for every cap).
    "max_registers": 0 if device.kind == "cpu" else DEFAULT_MAX_REGISTERS if perf.max_registers is None else perf.max_registers,
    # Deformables keep the unordered traversal: the ordered one gives the same pixels but is no
    # faster on CPU (cloth_mannequin 4 x 128^2: +1 %) and 7-17 % slower on the RTX PRO 6000
    # (4096 x 64^2, local memory +224 B).
    "ordered_traversal": ordered and nflexprim == 0,
  }


def _lights(s: RenderSettings, scene: GpuScene, declared: frozenset[str], free: frozenset[str], *, grid: bool) -> LightFeatures:
  """The light loop's Features: light caps, the light grid (`grid`: the scene's lights take it),
  area lights, headlight, environment (`free`: the fields resolved without the scene,
  `tiers.SCENE_FREE`)."""
  lit, n = s.lighting, scene.nlight
  some = n > 0 or "nlight" in free
  return {
    "nlight": RUNTIME_LIGHTS if "nlight" in free else n,
    "has_spot": "has_spot" in free or scene.capabilities.has_spot or "light.type" in declared,
    # IES profiles: a fixed per-light assignment (no per-world slot), so the scene's alone.
    "ies": some and ("ies" in free or scene.capabilities.has_ies),
    # Textured RectLights / SpotLight gobos and UsdLux light/shadow linking: compiled only for
    # scenes that use them (zero cost on normal scenes).
    "textured_lights": some and ("textured_lights" not in free) and scene.capabilities.has_textured_lights,
    "light_linking": some and ("light_linking" not in free) and scene.capabilities.has_light_linking,
    # "auto" builds the light grid from GRID_MIN_LIGHTS lights: with fewer, its lookup and the
    # cell's dynamic light loop cost shading time for little or nothing (a single sun is listed in
    # every cell: 15 % of fast on an L4). Scene-free: the lookup is compiled wherever a grid may be
    # built; a scene without one binds the one-cell placeholder.
    "culling": (lit.light_grid is not False) if "culling" in free else grid,
    "light_cap": (lit.max_exact or 0) if "light_cap" in free else _cap(lit.max_exact, n),
    "hit_light_cap": (s.reflections.max_exact or 0) if "hit_light_cap" in free else _cap(s.reflections.max_exact, n),
    "area_lights": _area_lights(s, scene, declared, free),
    # Scene-free: compiled in, its intensity data (0 when off: `_params`).
    "headlight": True if "headlight" in free else (scene.headlight.active if lit.camera_light == "auto" else lit.camera_light),
    # Scene-free: compiled wherever the settings allow it, switched at run time (`tiers.SWITCHES`).
    "env_lit": (s.environment.enabled is not False) if "env_lit" in free else _env_lit(s, scene),
    "env_background": s.environment.background and ("env_background" in free or scene.environment.has_maps),
  }


def _cap(cap: int | None, n: int) -> int:
  """A per-point light cap's Features value: 0 (none) when None or not below the `n` lights."""
  return cap if cap is not None and cap < n else 0


def _glossy(s: RenderSettings) -> int:
  """Features.glossy: the glossy reflection rays (`GLOSSY_DOMINANT`; 0 without reflections)."""
  return GLOSSY_DOMINANT if s.outputs.shaded and s.reflections.enabled else 0


def _area_lights(s: RenderSettings, scene: GpuScene, declared: frozenset[str], free: frozenset[str]) -> bool:
  """Features.area_lights: LTC area lights, when the scene has some or declares their shape (or
  resolved without the scene)."""
  return s.lighting.area_lights == "ltc" and (
    "area_lights" in free or scene.capabilities.has_area_lights or "light.shape" in declared
  )


def _prepared(scene: GpuScene, declared: frozenset[str]) -> PreparedMaterialCapabilities | None:
  """What every prepared material uses when the per-world declaration selects materials
  ("instance.material": any of them can be rendered), else None (the rendered ones count)."""
  return scene.capabilities.prepared_materials if "instance.material" in declared else None


def _switched_optics(scene: GpuScene, declared: frozenset[str], *, alpha: bool = False) -> OpticsInputs:
  """The optics inputs a per-world material choice or alpha variation composes per world
  (`world_optics.py`), empty without one: what can turn on refraction, translucent casters or
  two-sided instances."""
  inputs = world_optics.switched(scene, declared, alpha=alpha)
  return inputs if inputs is not None else _NO_OPTICS


def _glass_shapes(scene: GpuScene, declared: frozenset[str], *, alpha: bool = False) -> bool:
  """Whether a rendered analytic primitive can be solid glass (`Features.glass_shapes`): one has
  a medium row, or a per-world material choice composes one (`_switched_optics`) on a scene with
  primitives. Fast-paths mesh-only and switched-all scenes with zero GPU->CPU sync."""
  if not (_GLASS_SHAPE_SET & set(scene.capabilities.shape_types)):
    return False
  solid = np.any(scene.instance_optics[scene.rendered, ROW_MEDIUM] != 0.0, axis=-1)
  if np.any(_switched_optics(scene, declared, alpha=alpha).medium != 0.0):
    return True
  if not solid.any():
    return False
  if solid.all():
    return True
  shapes = np.isin(_instance_types_host(scene)[scene.rendered], _GLASS_SHAPE_TYPES)
  return bool(np.any(shapes & solid))


def _materials(
  s: RenderSettings,
  scene: GpuScene,
  declared: frozenset[str],
  free: frozenset[str],
  *,
  glossy: int,
  area_lights: bool,
  alpha: bool = False,
) -> MaterialFeatures:
  """The material capabilities a build compiles: what the rendered (or, with declared material
  selection, the prepared) materials use, or a declared per-world field that can turn them on;
  resolved without the scene, every field in `free` (`glossy`, `area_lights`: the build's)."""
  sc, shaded = scene.capabilities, s.outputs.shaded
  prepared = _prepared(scene, declared)
  live_shading = "instance.shading" in declared
  return {
    "uv_maps": "uv_maps" in free or sc.uv_maps,
    # An OptiX tier build compiles the live UV address in, read from its word (`tiers.BOUND_FREE`).
    "live_material_uv": "live_material_uv" in free or (scene.material_uv is not None and "instance.material" in declared),
    "world_uv": "world_uv" in free
    or sc.world_uv
    or (prepared is not None and prepared.world_uv)
    or "material.uv_world" in declared,
    "scaled_normal_map": "scaled_normal_map" in free
    or (prepared.textures.scaled_normal if prepared is not None else sc.textures.scaled_normal)
    or "material.tex_affine" in declared,
    "diffuse_roughness": shaded and _diffuse_roughness(s, scene, declared, free),
    "clearcoat": shaded
    and (
      "clearcoat" in free
      or sc.clearcoat
      or (prepared is not None and prepared.clearcoat)
      or live_shading
      or bool(declared & set(COAT_FIELDS))
    ),
    "specular_weight": shaded
    and ("specular_weight" in free or _specular_weight(scene, declared) or live_shading),
    "transmissive": shaded
    and s.transparency.enabled
    and ("transmissive" in free or sc.transmissive or (prepared is not None and prepared.transmissive) or live_shading),
    "refraction": shaded
    and s.transparency.enabled
    and (
      "refraction" in free
      or bool(np.any(scene.instance_optics[scene.rendered, ROW_MEDIUM] != 0.0))
      or bool(np.any(_switched_optics(scene, declared, alpha=alpha).medium != 0.0))
    ),
    "glass_shapes": (
      shaded and s.transparency.enabled and ("glass_shapes" in free or _glass_shapes(scene, declared, alpha=alpha))
    ),
    "light_panels": bool(glossy and area_lights and ("light_panels" in free or sc.light_panels) and s.lighting.emissive_lights),
    "vertex_colors": shaded
    and ("vertex_colors" in free or sc.vertex_colors or (prepared is not None and prepared.vertex_colors)),
    # Unlit materials (`ShadingFlag.UNLIT`, per instance; a declared shading table can set it).
    "unlit_emission": shaded
    and ("unlit_emission" in free or sc.unlit_emission or (prepared is not None and prepared.unlit_emission) or live_shading),
    "flex_materials": shaded and ("flex_materials" in free or scene.deformables.has_material),
  }


def _diffuse_roughness(s: RenderSettings, scene: GpuScene, declared: frozenset[str], free: frozenset[str]) -> bool:
  """Features.diffuse_roughness (of a shaded build): forced by the setting, else used by a
  material or texture of the scene, or settable per world (a declared roughness field, or a
  material selection over prepared roughness rows)."""
  setting, sc = s.openpbr.diffuse_roughness, scene.capabilities
  if setting is False:
    return False
  rows = scene.tables.get("material.base_diffuse_roughness")
  mutable = bool(declared & {"instance.material", "instance.visible"}) and rows is not None and rows.shape[1] > 0
  return (
    setting is True
    or "diffuse_roughness" in free
    or sc.diffuse_roughness
    or sc.textures.diffuse_roughness
    or mutable
    or "material.base_diffuse_roughness" in declared
  )


def _specular_weight(scene: GpuScene, declared: frozenset[str]) -> bool:
  """Whether a material of the canonical specular law (no specular curve, no dielectric level) has
  a specular weight other than 1 or a zero IOR scale, or can get one per world (a declared
  specular weight or IOR field)."""
  inputs = scene.derive_inputs
  canonical_specular = (inputs.shading & int(ShadingFlag.DIELECTRIC_SPECULAR_LEVEL)) == 0
  return (
    bool(np.any(canonical_specular & (inputs.values["material.specular_weight"] != 1.0)))
    or bool(np.any(canonical_specular & (inputs.ior_scale == 0.0)))
    or (bool(np.any(canonical_specular)) and bool(declared & {"material.specular_weight", "material.specular_ior"}))
  )


def _shadows(
  s: RenderSettings,
  scene: GpuScene,
  layout: Layout,
  declared: frozenset[str],
  free: frozenset[str],
  *,
  casters: int,
  glossy: int,
  alpha: bool = False,
) -> ShadowFeatures:
  """The shadow Features: samples, budget (none when it covers every potential caster:
  `shadow_casters`; resolved without the scene: the setting, which traces every caster when they
  fit), sun discs, translucent casters (`glossy`: the build's; an instance the shadow rays pass by
  its flags still casts when `layout` declares its ray visibility, which can turn them on)."""
  sh = s.shadows
  budget = (sh.max_casters or 0) if "budget" in free else _cap(sh.max_casters, casters)
  shaded = s.outputs.shaded
  transmit = shadow_transmit(scene)
  free_sh = shadow_free(scene) & (np.asarray(layout.ray_visibility_slot) < 0)
  if len(free_sh) and len(transmit) >= len(free_sh):
    transmit = transmit.copy()
    transmit[: len(free_sh)][free_sh] = 0.0
  switched = _switched_optics(scene, declared, alpha=alpha)
  see = bool(np.any(transmit > 0.0)) or bool(np.any(switched.see > 0.0) or np.any(switched.base[:, 3] < 1.0))
  # A graph whose leaves can be uncovered or transmit passes light (`transport.make_graph_shadow`).
  graphs = any(
    u.leaf_count > 0 and (u.has_coverage or u.has_transmission or u.has_medium or u.graph_opacity)
    for u in scene._graph_uses  # noqa: SLF001 (the upload's host metadata)
  )
  # Media absorb shadow rays per channel (`query.make_ordered_shadow`).
  media = scene.media is not None
  translucent = (
    sh.translucent != "off"
    and sh.enabled
    and ("translucent_shadows" in free or see or graphs or media or bool(np.any(switched.color[:, 3] < 1.0)) or alpha)
  )
  # Soft sun shadows (the disc of a directional light's angular radius): a fixed pattern like the
  # area shadows' (one fixed sample is the hard shadow: off).
  discs = "sun_disc" in free or scene.capabilities.sun_disc or "light.radius" in declared
  sun_disc = shaded and sh.enabled and discs and sh.samples > 1
  return {
    "shadows": sh.enabled,
    "shadow_samples": sh.samples,
    "budget": budget,
    "reflection_shadows": settings_fields.REFLECTION_SHADOWS[s.reflections.shadows] if glossy and sh.enabled else 0,
    "translucent_shadows": translucent,
    "tinted_shadows": bool(
      translucent
      and sh.translucent == "transmittance"
      and (
        "translucent_shadows" in free
        or graphs
        or media
        or np.any(np.ptp(transmit, axis=1) > _TINT_SPREAD)
        or np.any(np.ptp(switched.see, axis=1) > _TINT_SPREAD)
      )
    ),
    "sun_disc": sun_disc,
  }


def _surfaces(
  s: RenderSettings, scene: GpuScene, declared: frozenset[str], free: frozenset[str], *, alpha: bool
) -> SurfaceFeatures:
  """Culling, normals, texture slots, translucency, cut-outs (`alpha`: per world; `free`: the
  fields resolved without the scene, "textures": the base color slot, "maps": every other slot
  "auto" compiles, each read only where a material binds a texture)."""
  sc = scene.capabilities
  auto = s.surfaces.textures == "auto"
  prepared = _prepared(scene, declared)
  t = prepared.textures if prepared is not None else sc.textures
  if "textures" in free:
    t = dataclasses.replace(t, base_color=True)
  if "maps" in free:
    t = dataclasses.replace(t, normal=True, orm=True, emissive=True, opacity=True, diffuse_roughness=True)
  texture_rows = scene.tables.get("material.texture")
  # Folded constant RGB textures keep `texid = -1` and mark `tex_affine[RGB, 1, 3] = 1.0` so
  # per-world `tex_variation` hue rotation still applies when declared (short-circuited when
  # `t.base_color` is already on and cached per immutable `GpuScene` to avoid GPU->CPU syncs).
  folded_rgb = (not t.base_color) and ("material.tex_variation" in declared) and _has_folded_rgb(scene)
  prepared_diffuse = texture_rows is not None and texture_rows.shape[2] > int(TexRole.DIFFUSE_ROUGHNESS)
  declared_diffuse = "material.base_diffuse_roughness" in declared and bool(
    declared & {"material.texture", "material.tex_affine"}
  )
  diffuse = s.openpbr.diffuse_roughness is not False and (
    t.diffuse_roughness or declared_diffuse or (prepared_diffuse and bool(declared & {"instance.material", "instance.visible"}))
  )
  layered = t.layered or t.coat_normal
  declared_textures = "material.texture" in declared
  on = (
    (
      t.base_color
      or folded_rgb
      or t.normal
      or t.orm
      or t.emissive
      or t.opacity
      or diffuse
      or layered
      or declared_textures
    )
    if auto
    else bool(s.surfaces.textures)
  )
  # A texture slot is compiled in when textures are on and ("auto") the scene binds it (or declares
  # per-world `material.texture`, e.g. `DynamicTextureBank`). Opaque scenes declaring
  # `material.texture` without alpha/cutout keep `opacity_map` off for fast opaque paths.
  opacity_possible = alpha or sc.has_alpha or sc.alpha_map or _cutouts(scene, declared, free)
  opacity_bound = t.opacity or (declared_textures and opacity_possible) or "opacity_map" in free
  bound = (
    (
      t.base_color or folded_rgb or declared_textures,
      t.normal or declared_textures,
      t.orm or declared_textures,
      t.emissive or declared_textures,
      opacity_bound,
    )
    if auto
    else (True, True, True, True, opacity_bound)
  )
  base_color, normal, orm, emissive, opacity = (on and b for b in bound)
  auto_transparency = "transparency" in free or sc.has_alpha or (sc.alpha_map and on) or alpha
  if prepared is not None:
    auto_transparency |= prepared.has_alpha or (prepared.alpha_map and on)
  transparency = auto_transparency if s.transparency.enabled == "auto" else s.transparency.enabled
  culling = s.surfaces.backface_culling
  per_world_optics = world_optics.switched(scene, declared, alpha=alpha) is not None
  return {
    "backface_culling": culling,
    "two_sided": bool(
      culling and ("two_sided" in free or np.any(scene.instance_twosided[scene.rendered] & TWO_SIDED) or per_world_optics)
    ),
    "world_optics": per_world_optics,
    "vertex_normals": s.outputs.shaded,  # always on (no setting): `canonical` turns it off where unread
    "textures": on,
    "anisotropy": s.surfaces.anisotropy if on else 1,
    "base_color_map": base_color,
    "normal_map": normal,
    "orm_map": orm,
    "emissive_map": emissive,
    "opacity_map": opacity,
    "diffuse_roughness_map": on and diffuse,
    "transparency": transparency,
    "alpha_cutout": _cutouts(scene, declared, free) and opacity,
  }


def _cutouts(scene: GpuScene, declared: frozenset[str], free: frozenset[str]) -> bool:
  """Whether a material of the scene can be cut out (its alpha cutoff; with declared material
  selection a prepared one; a declared per-world cutoff, or a graph leaf's MASK row's map, texture
  or coverage, which move its test, `worlds.leaf_recipes`; resolved without the scene: `free`)."""
  prepared = _prepared(scene, declared)
  sc = scene.capabilities
  masked = scene.graph is not None and scene.graph.masked
  return (
    "alpha_cutout" in free
    or sc.alpha_cutout
    or (prepared is not None and prepared.alpha_cutout)
    or "material.alpha_cutoff" in declared
    or (masked and bool(declared & {"material.texture", "material.tex_affine", "material.base_color"}))
  )


def _layers(
  scene: GpuScene, declared: frozenset[str], free: frozenset[str], *, shaded: bool, surfaces: SurfaceFeatures
) -> LayerFeatures:
  """The layered lobes' Features (`Features.layered`): what the rendered (or, with declared
  material selection, the prepared) materials use, or a declared per-world layer field; resolved
  without the scene, every lobe (`free` "layers") and every layered map (`free` "layer_maps"), each
  read per material."""
  sc = scene.capabilities
  prepared = _prepared(scene, declared)
  layers = sc.layers if prepared is None else sc.layers.union(prepared.layers)
  t = prepared.textures if prepared is not None else sc.textures
  if "layers" in free:
    layers = dataclasses.replace(layers, anisotropy=True, fuzz=True, coat=True, coat_own_normal=True)
  if "layer_maps" in free:
    t = dataclasses.replace(t, coat_normal=True, layered=True)
  maps = surfaces["textures"]
  coated = (
    "layers" in free
    or sc.clearcoat
    or (prepared is not None and prepared.clearcoat)
    or "instance.shading" in declared
    or bool(declared & set(COAT_FIELDS))
  )
  coat_map = shaded and coated and maps and t.coat_normal
  return {
    "specular_anisotropy": shaded and (layers.anisotropy or "material.specular_anisotropy" in declared),
    "fuzz": shaded and (layers.fuzz or bool(declared & {"material.fuzz", "material.fuzz_color"})),
    # A per-world coat weight on a material without a coat makes it an OpenPBR coat (COAT_GLTF:
    # glTF's law, from its layer flags).
    "coat_layer": shaded
    and coated
    and (layers.coat or bool(declared & {"material.coat_weight", "material.coat_color", "material.coat_ior"})),
    # The coat's normal differs from the base's: its own map, or a mapped base it does not share
    # (outside the "layers" class, a base the scene maps: the "maps" class compiling the normal map
    # in must not turn a scene's own-normal coat into a layered one).
    "coat_normal": coat_map
    or (shaded and coated and layers.coat_bound_normal)
    or (shaded and coated and surfaces["normal_map"] and layers.coat_own_normal and ("layers" in free or t.normal)),
    "coat_normal_map": coat_map,
    "layered_maps": shaded and maps and t.layered,
    "horizon_fade": shaded and surfaces["normal_map"],
  }


def _motion(s: RenderSettings, *, uniform: bool) -> bool:
  """`Features.motion`: the motion history.

  Raises:
    ValueError: for motion with per-camera resolutions (`uniform` False: one history image size).
  """
  motion = s.written_outputs().motion is not None
  if not uniform and motion:
    raise ValueError("motion needs every camera at the same resolution (CameraSpec.resolution)")
  return motion


def _params(s: RenderSettings, caps: RenderCaps) -> kernel_structs.Params:
  """The runtime parameters of the kernels (`Params`)."""
  scene = caps.scene
  p = kernel_structs.Params()
  p.headlight_color = wp.vec3(*scene.headlight.color)
  # Data, not a switch: 0 when off (the scene's or the settings'), so a build with the headlight
  # compiled in adds nothing (`tiers.SWITCHES`).
  lit = s.lighting.camera_light
  on = s.outputs.lit and (scene.headlight.active if lit == "auto" else lit)
  p.headlight_intensity = float(scene.headlight.intensity) if on else 0.0
  p.ambient = wp.vec3(*(float(c) * float(s.lighting.fill) for c in s.lighting.fill_color))
  env = scene.environment
  p.inv_texel_angle = 1.0 / float(envmap.texel_angle(env.maps.width))
  p.background_map = env.background
  p.background_scale = float(env.background_intensity * env.maps.maps[env.background].scale) if env.background >= 0 else 0.0
  p.tone_mapper = settings_fields.TONE_MAPPERS[s.post.tone_mapper]
  r = s.reflections
  p.reflection_max_roughness = float(r.max_roughness)
  p.reflection_fade_roughness = 0.5 * float(r.max_roughness)
  p.reflection_min_weight = reflections.MIN_WEIGHT
  p.max_layers = s.transparency.max_layers
  p.spp = s.aa.spp
  # Material emission as radiance [nits] (host scenes) or display-relative (MuJoCo: divided by the
  # world's exposure): a run-time value, not a kernel key.
  p.relative_emission = int(not scene.capabilities.physical_emission)
  p.fog_height_falloff = float(s.atmosphere.height_falloff)
  p.fog_base_height = float(s.atmosphere.base_height)
  p.skip_display = int(s.deferred_display())
  flags = 0
  if s.lighting.multi_bounce_ao:
    flags |= kernel_structs.FLAG_MULTI_BOUNCE_AO
  if s.lighting.directional_specular_ao:
    flags |= kernel_structs.FLAG_DIR_SPEC_AO
  p.lighting_flags = flags
  return p
