"""`Renderer`: the public entry point that renders nworld worlds x ncam cameras of a GpuScene.

`render(sim)` resolves the scene's slots for the call (binding + per-world overrides), poses the
cameras, refits the scene BVH (or the OptiX structures) and launches the render kernels specialised
on the resolved `Features` (process-global kernel cache). It never synchronises the host. Its
parts: `cameras.CameraRig`, `tables.PerWorldTables`, `baked.Baked` (light grid, GI, sky),
`validator.Validator` (the per-frame checks), `graph` (CUDA graphs) and the trace backend
(`trace_backend.TraceBackend`), which reads the renderer's state as a `context.FrameContext`.
"""

from __future__ import annotations

import dataclasses
import functools
import math
import sys
from collections.abc import Callable, Collection, Mapping, Sequence
from typing import TYPE_CHECKING, Final, Self, cast

import numpy as np
import numpy.typing as npt
import warp as wp

from raywarp._base import arguments
from raywarp._base.types import CameraSlot, RenderOrder
from raywarp.core.build.kernel_cache import module_hash
from raywarp.core.build.variants.resolve import RenderCaps, resolve_features
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi.output_layout import OUT_RGBA, OutputLayout, layout_of
from raywarp.core.outputs import first_image
from raywarp.core.outputs.render_outputs import Buffers, RenderOutputs, camera_view, shadow_light
from raywarp.core.pipeline import bake_keys, graph, profiler
from raywarp.core.pipeline import warm as warming
from raywarp.core.pipeline.baked import Baked, source_gi_fields
from raywarp.core.pipeline.cameras import CameraRig, camera_specs, conformed
from raywarp.core.pipeline.controls import RendererControls
from raywarp.core.pipeline.debug import RendererDebug
from raywarp.core.pipeline.derive import fields as derived_fields
from raywarp.core.pipeline.frame import Frame
from raywarp.core.pipeline.gpu_scene import binding as bind
from raywarp.core.pipeline.gpu_scene.binding import SLOTS, Slots
from raywarp.core.pipeline.gpu_scene.dynamic_meshes import DynamicMeshes, Manifest, _AppendPlan, check_append_budget
from raywarp.core.pipeline.gpu_scene.generated import GeneratedPlan, GeneratedPool
from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene, shadow_casters
from raywarp.core.pipeline.gpu_scene.writable import Geometry
from raywarp.core.pipeline.platform import tuning
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.pipeline.upload import build as upload_lib
from raywarp.core.pipeline.upload import writable as writable_upload
from raywarp.core.pipeline.warmup import CompileStatus
from raywarp.core.pipeline.worlds import sharing, source_frames
from raywarp.core.pipeline.worlds.active import ActiveWorlds
from raywarp.core.pipeline.worlds.optics import switched_instances
from raywarp.core.pipeline.worlds.source_validator import SourceValidator
from raywarp.core.pipeline.worlds.tables import Defaults, PerWorldTables, absent_slots
from raywarp.core.pipeline.worlds.watch import Watch, watched
from raywarp.core.post import decals as decals_lib
from raywarp.core.post.aa import taa as taa_lib
from raywarp.core.post.aa import tsr as tsr_lib
from raywarp.core.post.denoise import svgf as svgf_lib
from raywarp.core.post.display import deferred
from raywarp.core.post.grading import color, transform
from raywarp.core.post.grading import lut as lut_lib
from raywarp.core.post.sensor import effects as sensor_pass
from raywarp.core.post.temporal import history as history_lib
from raywarp.core.post.temporal.source_history import SourceHistory
from raywarp.core.shade import gi as gi_lib
from raywarp.core.shade.ao import contact
from raywarp.core.shade.shadows import area as area_shadows
from raywarp.core.trace import backend as trace_backend
from raywarp.core.trace import frame_structs, queries
from raywarp.core.trace.context import FrameContext, RendererTables, SoftwareScene
from raywarp.core.trace.optix.dispatch import refuse_gi_transport
from raywarp.core.trace.optix.transport_run import TransportError
from raywarp.core.trace.rays import camera as camera_lib
from raywarp.core.trace.software_backend import SoftwareBackend
from raywarp.scene.model.graph_inputs import refuse_graph_deformables
from raywarp.scene.model.mesh_update import MeshPeak, MeshUpdate, materials_of
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.shader_graph import Binding
from raywarp.scene.model.types import MeshId
from raywarp.scene.model.unsupported import MATERIAL_SELECTORS, UnsupportedInputError
from raywarp.settings import FloatOutput, NormalOutput, Outputs, RenderSettings
from raywarp.settings.fields import RENDER_ORDERS, exposure_from_ev100
from raywarp.settings.outputs import internal_sqrt_hdr

if TYPE_CHECKING:
  import concurrent.futures
  from pathlib import Path

  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.post.exposure.auto import AutoExposure
  from raywarp.core.trace.backend import TraceBackend
  from raywarp.core.trace.optix.wavefront import WavefrontRenderer

# Display-relative colours kept per renderer (`_display_linear`: background and fog colours by
# tone mapper): a dataset generator cycling a few dozen keeps every one; 12 B each.
DISPLAY_COLORS: Final = 256
# Per-world fields whose in-place writes can alter OptiX per-world acceleration-structure inputs.
_WORLD_ACCEL_FIELDS: Final = frozenset({
  "instance.pos",
  "instance.rot",
  "instance.size",
  "instance.mesh",
  "instance.visible",
  "instance.material",
  "material.alpha_cutoff",
})
_COLOR_ACCEL_FIELDS: Final = frozenset({"instance.color", "material.base_color"})
# Light table slots mapped to their `Frame` attributes (`Renderer._lights_are_static`).
_LIGHT_SLOT_ATTRS: Final = (
  ("light.type", "light_type"),
  ("light.cast_shadow", "light_cast_shadow"),
  ("light.active", "light_active"),
  ("light.color", "light_color"),
  ("light.cutoff", "light_cutoff"),
  ("light.cone_inner", "light_cone_inner"),
  ("light.strength", "light_strength"),
  ("light.range", "light_range"),
  ("light.attenuation", "light_attenuation"),
  ("light.radius", "light_radius"),
  ("light.pos", "light_pos"),
  ("light.dir", "light_dir"),
  ("light.shape", "light_shape"),
  ("light.axis", "light_axis"),
  ("light.size", "light_size"),
)
# Purely in-place GPU-buffer runtime scalar fields (skip `_configure()` and `_changed()`).
_INPLACE_BUFFER_FIELDS: Final = frozenset({
  "exposure.ev100",
  "grading.lut_strength",
  "atmosphere.start",
  "atmosphere.end",
  "atmosphere.haze",
  "grading.kelvin",
  "grading.tint",
  "grading.lift",
  "grading.gamma",
  "grading.gain",
  "grading.saturation",
  "sensor.aberration",
})
# Purely runtime `Params`-struct scalar fields (skip `_configure()`, bump `_changed()` for graphs).
_INPLACE_PARAMS_FIELDS: Final = frozenset({
  "lighting.fill",
  "lighting.fill_color",
})
# The ray DoF aperture's shape: rewritten in the cameras' lens rows (`CameraRig.set_lens_optics`),
# which captured graphs read in place (skip `_configure()`, graphs stay valid).
_INPLACE_LENS_FIELDS: Final = frozenset({
  "post.dof_blades",
  "post.dof_blade_rotation",
  "post.dof_aperture_ratio",
})
# Maximum per-sim `_graph_arrays` dicts cached (matches `graph.CAPACITY`).
_SIM_ARRAYS_CAP: Final = graph.CAPACITY
# Every module the renderers load hashes each shared function once per process.
module_hash.install()


def _carry_textures(old: GpuScene, new: GpuScene) -> None:
  """Makes `new` (`old` uploaded again with an asset added: the same materials) read `old`'s
  textures: its texture tables (dynamic slots included) and dynamic texture bank, attached to
  `new`; the textures uploaded again are dropped.

  Raises:
    RuntimeError: when `new` holds more textures than `old` (not the same materials).
  """
  if len(new.textures) > len(old.textures):
    raise RuntimeError(f"register_mesh: the scene uploaded again has {len(new.textures)} textures, the old {len(old.textures)}")
  new.textures, new.texture_array, new.tex_size, new.tex_layout = old.textures, old.texture_array, old.tex_size, old.tex_layout
  new.texture_version = old.texture_version
  bank = old.dynamic_textures
  if bank is not None:
    bank._scene = new  # noqa: SLF001  # the bank writes the scene's texture tables: now `new`'s
    new.dynamic_textures = bank


def _check_scene_inputs(scene: GpuScene, per_world: sharing.PerWorld | None) -> GeneratedPlan | None:
  """Checks fixed inputs before allocating a renderer or replacing an existing one."""
  flex = scene.deformables
  flex_materials = host_copy(flex.material).tolist() if flex.has_material else []
  dynamic = {*(per_world.fields() if per_world is not None else ()), *scene.binding.slots(None)}
  selects_material = bool(MATERIAL_SELECTORS & dynamic)
  scene.material_use.check(dynamic=dynamic, deformables=flex_materials)
  refuse_graph_deformables(scene.material_use, flex_materials)
  source_frames.refuse_merged(scene, selects_material=selects_material)
  generated = GeneratedPlan.of(scene, per_world, dynamic)
  source_frames.refuse_fixed(scene, per_world, selects_material=selects_material)
  return generated


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _KeptState:
  """What `Renderer.register_mesh` carries over to the renderer built again (host copies).

  Attributes:
    geometry: the writable assets' committed snapshots; version: updates so far.
    camera_pose: the free cameras' poses (None: no free camera).
    overrides: declared per-world field -> its table.
    outputs: the output arrays (bound again).
    masks: declared per-world column field ("instance.visible", "instance.ray_visibility",
      "instance.object_to_baked", "instance.object_to_baked_offset") -> (each instance's column,
      -1: none; the table).
  """

  geometry: list[MeshUpdate]
  version: int
  camera_pose: np.ndarray | None
  overrides: dict[str, np.ndarray]
  outputs: dict[str, AnyDeviceArray]
  masks: dict[str, tuple[np.ndarray, np.ndarray]]


class Renderer[S](RendererControls[S]):
  """Renders nworld worlds x ncam cameras of a GpuScene.

  Args:
    scene: the GpuScene (shared by any number of renderers).
    nworld: number of worlds.
    cameras: CameraSpecs or scene camera names / indices (one of them: that camera alone); None
      renders every scene camera.
    resolution: (width, height) of the cameras in pixels (a `CameraSpec.resolution` overrides it).
    settings: RenderSettings (None: the defaults, `RenderSettings()`).
    output_arrays: caller arrays the kernels write instead of allocated buffers (`bind_outputs`).
    per_world: what is randomised per world (`sharing.PerWorld`): geometry fields make the matched
      instances per world (the rest of the static scenery is shared by every world, stored and
      traced once), appearance fields get per-world tables (`per_world[field]`). Only declared
      fields can be written per world, and the declaration (not the writes) decides what is
      compiled in (`resolve.resolve_features`).

  Attributes:
    outputs: the requested outputs, dense (nworld, ncam, H, W) arrays written by every render.
    camera_pose: (nworld, ncam) transforms of the free cameras (mount None), written in place.
    cameras: the CameraSpecs, one per camera.
    layout: which instances are shared and where poses live (`sharing.Layout`).
    per_world_fields: the per-world appearance fields declared (qualified names).
    features: what the settings resolve to (`resolve.Resolution.effective`; the kernels compile
      their tier's build, `context().features`: `explain()` names the tier).

  A context manager: `with Renderer(...) as r:` closes it on exit (`close`). One thread at a time:
  a Renderer is not thread-safe (its own background compiles are). Several Renderers on several
  threads are: each is built, rendered and closed on any thread, beside the others and the
  caller's own Warp work. Its device work goes to the device's current stream (Warp's), which
  raywarp never changes (no `wp.ScopedStream`, no `array.numpy()`: `device.host_copy`), and a
  Warp module loads on one thread at a time (`module_lock`).
  """

  _lut: lut_lib.Lut3DPass | None = None
  _settings_lut: str | None = None
  _settings_lut_strength: float = 1.0
  _settings_lut_input_space: lut_lib.LutInputSpace = "display"
  _lut_fused: bool = False
  _decal_passes: list[decals_lib.DecalPass] | None = None
  _decal_batched: decals_lib.DecalPass | None = None
  _decal_sensor_sizes: wp.array[wp.vec2, [int]] | None = None
  _decal_conservative: wp.array[int, [int]] | None = None
  _decals: wp.array[decals_lib.Decal, [int, int]] | None = None

  def __init__(  # noqa: PLR0913  # keyword-only: the public constructor
    self,
    scene: GpuScene[S],
    *,
    nworld: int,
    cameras: Sequence[CameraSpec | str | int] | CameraSpec | str | int | None = None,
    resolution: tuple[int, int],
    settings: RenderSettings | None = None,
    output_arrays: Mapping[str, AnyDeviceArray] | None = None,
    per_world: sharing.PerWorld | None = None,
    dynamic_mesh_budget_bytes: int | None = None,
    dynamic_mesh_peak: MeshPeak | None = None,
  ) -> None:
    """Builds the renderer's tables, resolves its Features once and starts compiling its kernels.

    A scene with writable meshes (`SceneBuilder.add_dynamic_mesh`) is rewritten by this renderer
    alone (`update_meshes`; another open renderer of the scene fails): its slots take at most
    `dynamic_mesh_budget_bytes` device bytes (None: no bound), packed in pools of
    `dynamic_mesh_peak` when the declared capacities exceed it (`gpu_scene/dynamic_meshes.py`).

    Raises:
      ValueError: for nworld or a resolution that is not an integer >= 1 (a bool, a float), a
        deformable material outside the scene's, invalid cameras, settings whose groups do not fit
        together (`RenderSettings.check`) or settings the scene or device cannot render
        (`resolve.resolve_features`).
      TypeError: for a scene that is not a GpuScene (a host `Scene`: `rw.upload` it first),
        settings that are not a RenderSettings or per_world not a PerWorld.
      UnsupportedInputError: for an input the core does not render, active on a material an
        instance or a deformable can show: the instances' own, or any material when `per_world` or
        the binding chooses materials, with the gates their tables can switch on
        (`scene.model.unsupported`), or a deformable's material with a shader graph
        (`graph_inputs.refuse_graph_deformables`), or a Generated reader whose mesh cannot supply
        source coordinates (`gpu_scene.generated.GeneratedPlan`). Also where a selectable material
        needs a source transform discarded by static merging or an inverse of a source map that
        cannot be recovered. Before any allocation or compile.
    """
    self._initialize(
      scene, nworld=nworld, cameras=cameras, resolution=resolution, settings=settings,
      output_arrays=output_arrays, per_world=per_world, dynamic_mesh_budget_bytes=dynamic_mesh_budget_bytes,
      dynamic_mesh_peak=dynamic_mesh_peak,
    )

  def _initialize(  # noqa: PLR0913, PLR0915  # the public arguments plus an optional prechecked append
    self,
    scene: GpuScene[S],
    *,
    nworld: int,
    cameras: Sequence[CameraSpec | str | int] | CameraSpec | str | int | None,
    resolution: tuple[int, int],
    settings: RenderSettings | None,
    output_arrays: Mapping[str, AnyDeviceArray] | None,
    per_world: sharing.PerWorld | None,
    dynamic_mesh_budget_bytes: int | None,
    dynamic_mesh_peak: MeshPeak | None,
    append: _AppendPlan | None = None,
  ) -> None:
    """Builds and configures this renderer over the geometry it will first render."""
    if not isinstance(scene, GpuScene):
      hint = ": upload it first (rw.upload(scene))" if isinstance(scene, Scene) else ""
      raise TypeError(f"scene must be a GpuScene, got {type(scene).__name__}{hint}")
    if scene.meshes.writer() is not None:
      raise ValueError(
        "the scene's writable meshes are rewritten by another open Renderer: close it, or give this "
        "Renderer a scene of its own (upload the host scene again)"
      )
    if dynamic_mesh_budget_bytes is not None:
      dynamic_mesh_budget_bytes = arguments.check_int("dynamic_mesh_budget_bytes", dynamic_mesh_budget_bytes, low=0)
    if dynamic_mesh_peak is not None and not isinstance(dynamic_mesh_peak, MeshPeak):
      raise TypeError(f"dynamic_mesh_peak must be a MeshPeak, got {type(dynamic_mesh_peak).__name__}")
    nworld = arguments.check_int("nworld", nworld, low=1)
    width, height = arguments.check_resolution("resolution", resolution)
    if settings is not None and not isinstance(settings, RenderSettings):
      raise TypeError(f"settings must be a RenderSettings, got {type(settings).__name__}")
    if per_world is not None and not isinstance(per_world, sharing.PerWorld):
      raise TypeError(f"per_world must be a PerWorld, got {type(per_world).__name__}")
    generated = _check_scene_inputs(scene, per_world) if append is None else append.generated
    self.scene = scene
    self.device = wp.get_device(scene.device)
    self.nworld = nworld
    self.width, self.height = width, height
    self.settings = settings if settings is not None else RenderSettings()
    self.settings.check()
    self.per_world_fields = frozenset(per_world.fields()) if per_world is not None else frozenset()
    self._has_per_world_gi = any(gi_lib.gi_slot(name) for name in self.per_world_fields)
    self._dynamic_lights = per_world.light_ids(scene.source_lights) if per_world is not None else ()
    self._per_world_decl = per_world
    self._backend: TraceBackend = SoftwareBackend()
    self._closed = False
    # The writable meshes this renderer rewrites (`update_meshes`; None: the scene has none), and
    # the last centre frame they were updated for.
    self._writable: DynamicMeshes | None = None
    self._mesh_budget, self._mesh_peak = dynamic_mesh_budget_bytes, dynamic_mesh_peak
    self._mesh_frame: int | None = None
    # What `register_mesh` constructs the renderer again with.
    self._construction = {"nworld": nworld, "resolution": resolution, "per_world": per_world}
    self._first_image_checked = False  # `first_image.check` ran (the first render outside a capture)
    self._baked = Baked()
    self._history: history_lib.History | None = None
    self._source_history: SourceHistory | None = None
    self._imaging: deferred.Imaging | None = None
    self._exposure_locked = False
    self._exposure_locked_gen = -1
    self._auto_locked = False
    self._auto_locked_gen = -1
    self._exposure_reset_unlocks = 0
    self._free_camera_epoch = 0
    self._last_render_camera_epoch = -1
    self._free_camera_static = False
    self._frame_static_lights = False
    self._imaging_env_cache: tuple[tuple[object, ...], kernel_structs.EnvironmentArrays] | None = None
    self._imaging_src_cache: tuple[tuple[object, ...], deferred.Source] | None = None
    self._imaging_meter_src_cache: tuple[tuple[object, ...], deferred.Source] | None = None
    self._capture_disable_exposure_lock = False
    self._svgf_displayed = False
    self._in_capture = False
    self._capture_reset_seen = False
    self._reset_id_mask: wp.array[bool, [int]] | None = None
    self._handoff: deferred.DeferredHandoff | None = None
    self._area: area_shadows.AreaShadows | None = None
    self._svgf: svgf_lib.SvgfDenoiser | None = None
    self._taa: taa_lib.Taa | None = None
    self._tsr: tsr_lib.Tsr | None = None
    self._lr_rig: CameraRig | None = None
    self._lr_buffers: Buffers | None = None
    self._lr_sizes_wp: wp.array[wp.vec2i, [int]] | None = None
    self._proxies: contact.ProxySet | None = None
    self._proxies_sizes: list[tuple[int, int]] | None = None
    self._sensor: sensor_pass.Sensor | None = None
    self._cut_dist: float = self._compute_cut_dist(scene)
    self._frame_static_poses = False
    self._cached_static_arrays: tuple[int, int, dict[str, AnyDeviceArray]] | None = None
    self._cached_sim_arrays: dict[int, tuple[int, int, dict[str, AnyDeviceArray]]] = {}
    # `render`'s CUDA graphs (none on a device without graph capture: every frame eager).
    self._graphs: graph.FrameGraphs[S] | None = graph.FrameGraphs() if device_caps(self.device).graphs else None
    self.cameras = camera_specs(scene, cameras)
    self.ncam = len(self.cameras)
    self._has_free_cameras = any(c.mount is None for c in self.cameras)
    self._setup(output_arrays, per_world)
    rig = self._rig
    # `_configure`'s host-read results kept across `update_settings` (no read, no allocation when
    # what they depend on is unchanged): the potential shadow casters, the display-relative
    # colours by (sRGB, tone mapper), the shadow transmittance's mode.
    self._casters: np.ndarray[[int], np.dtype[np.bool_]] | None = None
    self._display: dict[tuple[tuple[float, float, float], int], wp.vec3] = {}
    self._transmit_mode: str | None = None
    self._caps = RenderCaps(
      scene=scene,
      layout=self.layout,
      ncam=self.ncam,
      bundle=rig.rays is not None,
      distortion=rig.distortion,
      uniform=rig.uniform,
      nworld=self.nworld,
      npix=rig.nray,
    )
    alpha_decl = per_world is not None and per_world.alpha
    accel_fields = _WORLD_ACCEL_FIELDS | (_COLOR_ACCEL_FIELDS if alpha_decl else frozenset())
    poses = self._per_world.poses
    self._static_scene_poses = (
      (poses is None or poses.pos.shape[1] == 0)
      and not (self.per_world_fields & accel_fields)
      and not any(self.layout.groups[g].any() for g in ("pose", "size", "mesh", "visible", "deform"))
      and not self.scene.binding.slots(None)
    )
    self._per_world_lights_or_env = any(f.startswith("light.") for f in self.per_world_fields) or (
      self._tables.light_pack.has_suns and bool(self.per_world_fields & {"env.id", "env.intensity", "env.yaw"})
    )
    self._static_light_ids: dict[str, frozenset[int]] = {
      attr: frozenset(
        id(a)
        for a in (
          scene.tables.get(slot),
          self._absent.get(slot),
          self._per_world.panels_off if slot == "light.active" else None,
        )
        if a is not None
      )
      for slot, attr in _LIGHT_SLOT_ATTRS
    }
    try:
      if scene.meshes.writable is not None:
        if append is not None and scene.media is not None:
          scene.media = scene.media.updated(append.geometry, range(len(append.geometry)), self.device)
        self._writable = DynamicMeshes(
          scene.meshes,
          mesh_instances=scene.mesh_instances,
          material_uv=scene.material_uv,
          instance_mesh=np.asarray(host_copy(scene.tables["instance.mesh"])).reshape(-1)[: scene.ninstance],
          budget=dynamic_mesh_budget_bytes,
          peak=dynamic_mesh_peak,
          generated=generated,
          append=append,
        )
        rot = np.asarray(scene.init_pose.rot, np.float64).reshape(-1, 3, 3)
        self._writable.bind_ray_floor(self._tables.ray_floor, np.cbrt(np.abs(np.linalg.det(rot))))
        self._tables.generated = self._writable.generated
      elif generated is not None:
        self._tables.generated = GeneratedPool(generated, self.device)
      self._configure()
      self._declare_per_world()
      self._start_compiles()
    except BaseException as error:
      # Nothing else can release what was made (a backend's compiles): no Renderer
      # is returned, and the garbage collector releases no native OptiX object.
      try:
        self.close()
      except Exception as cleanup:  # noqa: BLE001  # the construction's error is the one raised
        error.add_note(f"releasing the partly built renderer failed too: {cleanup!r}")
      raise

  def _declare_per_world(self) -> None:
    """The declared per-world tables (their first values need the resolved ambient source) and
    the validation of their ranges, the camera rays and poses."""
    geometry = [f"instance.{g}" for g in ("size", "mesh") if self.layout.groups[g].any()]
    scene_slots = self._scene_slots(None)
    for field in sorted(self.per_world_fields) + geometry:
      self._per_world.declare(field, scene_slots=scene_slots, env_lit=self.features.env_lit)
    self._per_world.declare_live(scene_slots)
    self._watch.validator.ranges = self._per_world.ranges()
    if self._rig.rays is not None:
      self._watch.validator.invalid_rays = self._rig.invalid_rays
    self._watch.validator.camera_poses = (self._rig.pos, self._rig.rot)
    self._watch.validator.prepare()

  @staticmethod
  def warm(  # noqa: PLR0913  # the constructor's keyword-only arguments
    scene: GpuScene[S],
    *,
    nworld: int,
    cameras: Sequence[CameraSpec | str | int] | None = None,
    resolution: tuple[int, int],
    settings: RenderSettings | None = None,
    per_world: sharing.PerWorld | None = None,
    sim: S | None = None,
  ) -> concurrent.futures.Future[warming.Warmed]:
    """Prepares the renderer `Renderer(scene, ...)` of the same arguments ahead, in the
    background: its Warp and OptiX modules (compiled, created and loaded), its bakes and
    structures, one frame of `sim` (the state the run's first frame renders; None: a host
    scene). Everything lands in the caches: a renderer of this configuration then starts at once,
    in this process or a later one. Returns at once (`raywarp/core/pipeline/warm.py`); many warms
    run together, an identical one still running is shared. `.result()`: the steps' seconds and the
    cache entries they added (`Warmed`); it raises what the constructor or the frame raised.
    Warms take turns on the device with each other only: start them before the run's own
    device work, or wait for them.
    """
    config = warming.Config(
      renderer=Renderer,
      nworld=nworld,
      resolution=resolution,
      cameras=cameras,
      settings=settings,
      per_world=per_world,
      sim=sim,
    )
    return warming.warm(scene, config)

  def __enter__(self) -> Self:
    """The renderer (`close` on exit)."""
    return self

  def __exit__(self, _type: object, exc: BaseException | None, _tb: object) -> None:
    """Closes the renderer without masking an exception already being propagated."""
    self._close(propagating=exc is not None)

  def _setup(self, output_arrays: Mapping[str, AnyDeviceArray] | None, per_world: sharing.PerWorld | None) -> None:
    """The device tables of the constructor: cameras, outputs, layout, pose buffers, validation."""
    scene = self.scene
    binding = scene.binding
    self._rig = CameraRig(scene, self.cameras, nworld=self.nworld, width=self.width, height=self.height)
    bound = dict(output_arrays) if output_arrays is not None else None
    self._buffers = self._new_buffers(self._hr_outputs(self.settings), bound)
    scene.deformables.check_materials(scene.nmaterial)
    self._names = sharing.instance_names(scene)
    binding_slots = binding.slots(None)
    alpha = per_world is not None and per_world.alpha
    self.layout = layout = sharing.decide(
      scene,
      binding,
      spec=per_world,
      slots={**scene.tables, **binding_slots},
      optics=switched_instances(scene, self.per_world_fields, alpha=alpha),
    )
    self._source_gi_fields = source_gi_fields(scene, layout, self.per_world_fields)
    self._has_per_world_gi |= bool(self._source_gi_fields)
    if per_world is not None and per_world.mesh:
      scene.meshes.use_all()  # per-world meshes may show any mesh: every mesh gets its BLAS
    self._tables = RendererTables.build(scene, layout, self.nworld)  # (its `mesh_used` after use_all)
    if scene.surface_ext is not None:
      self._tables.surface_ext = scene.surface_ext
    self._active = ActiveWorlds(self.nworld, self._tables.world_skip)
    self._active_reenable: wp.array[bool, [int]] | None = None
    self._emission_varies = bake_keys.emission_varies(scene, self.per_world_fields)
    self._seed = wp.zeros(1, dtype=wp.int32, device=self.device)
    self._seed_value = 0
    mesh_bvh_id = wp.zeros(max(scene.meshes.nmesh, 1), dtype=wp.uint64, device=self.device)
    self._software = SoftwareScene(bvh=None, mesh_bvh_id=mesh_bvh_id)
    defaults = Defaults.of(scene, self._rig, ev100=self.settings.exposure.render_ev100())
    self._per_world = PerWorldTables.build(
      scene,
      nworld=self.nworld,
      layout=layout,
      names=self._names,
      declared=self.per_world_fields,
      defaults=defaults,
      mount=self._live_mounts(),
      alpha=alpha,
    )
    self._absent = absent_slots(
      nworld=self.nworld, nlight=scene.source_lights, ninstance=scene.ninstance, nmaterial=scene.nmaterial, device=self.device
    )
    self._watch = Watch(scene, layout, self._names, watched(scene, layout, binding_slots, self.per_world_fields))
    source_check = SourceValidator.of(scene, layout, per_world, self.nworld)
    self._watch.validator.source = self._tables.source_check = source_check
    if source_check is not None:
      self._tables.launch_worlds = source_check.all_worlds

  @staticmethod
  def _compute_cut_dist(scene: GpuScene) -> float:
    """Scale-aware single-frame camera translation teleport threshold [m] (host-only, once)."""
    if len(scene.rendered) == 0:
      return 5.0
    pos = np.asarray(scene.init_pose.pos, dtype=np.float64)[scene.rendered]
    rad = np.asarray(scene.bound_radius, dtype=np.float64)[scene.rendered]
    valid = np.all(np.isfinite(pos), axis=1) & np.isfinite(rad) & (rad > 0.0) & (rad < 1.0e4)
    if not np.any(valid):
      return 5.0
    p = pos[valid]
    r = rad[valid]
    lo = (p - r[:, None]).min(axis=0)
    hi = (p + r[:, None]).max(axis=0)
    span = math.sqrt(float(np.sum((hi - lo) ** 2)))
    return min(max(2.5, 0.25 * span), 6.0)

  def _trace_rig(self) -> CameraRig:
    """Active trace rig: LR rig when `aa.scale < 1.0`, else HR `self._rig`."""
    return self._lr_rig if self._lr_rig is not None else self._rig

  def _trace_buffers(self) -> Buffers:
    """Active trace buffers: LR buffers when `aa.scale < 1.0`, else HR `self._buffers`."""
    return self._lr_buffers if self._lr_buffers is not None else self._buffers

  def _touch_free_camera(self) -> None:
    """Marks free-camera poses as potentially modified and unlocks K065 auto-exposure skip so
    camera moves and cuts immediately run `_detect_camera_cuts` + `AutoExposure`."""
    self._free_camera_epoch += 1
    if self._auto_locked and self._has_free_cameras:
      self._auto_locked = False
      self._changed()

  def _static_cameras_for_frame(self) -> bool:
    """Whether camera poses and projections cannot change on GPU this frame (safe to skip
    camera-cut detection and locked auto-exposure launches with zero host syncs)."""
    return (
      self._frame_static_poses
      and all(c.mount is not None for c in self.cameras)
      and not bool(self.per_world_fields & {"camera.fovy", "camera.pos", "camera.rot"})
    )

  def set_clip(
    self,
    *,
    znear: float | None = None,
    zfar: float | None = None,
    camera: CameraSlot | None = None,
  ) -> None:
    """Changes camera clip planes (mirroring to LR TSR rig when active)."""
    super().set_clip(znear=znear, zfar=zfar, camera=camera)
    if self._lr_rig is not None:
      self._lr_rig.set_clip(znear, zfar, camera)

  def _live_mounts(self) -> np.ndarray[[int], np.dtype[np.int32]]:
    """(ncam,) the scene camera whose live lens tables (`Binding.cameras`) each rig camera reads:
    a camera that is its scene camera as authored (by name); -1 for free cameras and for specs of
    their own (another projection, field of view or lens on a mounted pose keeps its values; ray
    bundles and mount offsets, which no authored camera has, are compared first: arrays have no
    truth value)."""
    names, authored = self.scene.camera_names, self.scene.cameras

    def live_mount(c: CameraSpec) -> int:
      """The index of `c`'s scene camera when `c` is it as authored, else -1."""
      if c.mount is None or c.rays is not None or c.local is not None or authored.get(c.mount) != c:
        return -1
      return names.index(c.mount)

    return np.array([live_mount(c) for c in self.cameras], np.int32)

  def _new_buffers(self, outputs: Outputs, arrays: Mapping[str, AnyDeviceArray] | None) -> Buffers:
    """The output buffers of `outputs` (bound to `arrays` where given; `Buffers`); sets the shadow
    light."""
    self._shadow_light = shadow_light(self.scene, outputs.shadow)
    self._rig.set_outputs(
      self.settings.outputs, depth_with_rgb=self.settings.depth_with_rgb(), seg_with_rgb=self.settings.seg_with_rgb()
    )
    return Buffers(outputs, nworld=self.nworld, sizes=self._rig.sizes, device=self.device, arrays=arrays)

  def _start_compiles(self) -> None:
    """Starts compiling the first frame's kernels in the background (the OptiX programs too).

    The first render waits for them; until then the caller's own work (scene setup, simulation)
    overlaps the compile.
    """
    self._backend.prepare(self.context(), wait=False)

  # Settings --------------------------------------------------------------------------------------

  def update_settings(self, **changes: object) -> None:
    """Changes settings (`RenderSettings.replace`: whole groups or "group.field" keys, validated).

    Compile-time fields switch to the matching cached kernel; the baked structures rebuild on the
    next render when what they were built for changed (`bake_keys.grid_key` / `probe_key`: their
    Features and the fields whose metadata names them). Changing `outputs` reallocates the output
    buffers (a new `outputs` object); `exposure.mode` / `exposure.ev100` reset the default exposure
    (not a per-world override). Captured graphs become stale (a call that changes nothing does
    nothing). No device read but for a background / fog colour or tone mapper not seen before (one
    solve each, kept): the potential shadow casters are counted again only when
    `lighting.emissive_lights` changes (the validation catches a new one). A change that fails to
    configure (e.g. a feature the scene cannot render) raises and leaves the renderer on its
    previous settings.

    Raises:
      ValueError: for an unknown or invalid setting, groups that do not fit together
        (`RenderSettings.check`), or a setting the scene or device cannot render.
      TypeError: for a group that is not an instance of its class.
      RuntimeError: after `close`.
    """
    self._check_open("update_settings")
    old, buffers = self.settings, self._buffers
    new = old.replace(**changes)
    if new == old:
      return  # nothing changed: no reconfiguration (captured graphs stay valid)
    new.check()
    self._drain_source_frames()
    if self._try_inplace_scalar_update(old, new):
      return
    if new.lighting.emissive_lights != old.lighting.emissive_lights:
      self._casters = None  # the scene's light slots change (its emissive lights): counted again
    try:
      self._apply_settings(old, new)
    except Exception:
      # Back to the settings that configured (and their buffers): no half-applied state.
      self._apply_settings(new, old, buffers=buffers)
      raise

  def _try_inplace_scalar_update(self, old: RenderSettings, new: RenderSettings) -> bool:
    """Fast-paths pure scalar runtime updates in place without re-running `_configure()` (and
    without bumping `_changed()` for GPU-buffer-backed fields so captured graphs stay valid)."""
    diff = old.diff(new)
    if not diff:
      return True
    keys = diff.keys()
    if (
      not keys <= (_INPLACE_BUFFER_FIELDS | _INPLACE_PARAMS_FIELDS | _INPLACE_LENS_FIELDS)
      or new.atmosphere.fog != old.atmosphere.fog
      or (new.sensor.aberration > 0.0) != (old.sensor.aberration > 0.0)
      or new.deferred_without_auto() != old.deferred_without_auto()
      or new.grading.enabled != old.grading.enabled
      or (self._exposure_locked and (new.deferred_without_auto() or new.grading.enabled))
      or self._written_outputs(new) != self._written_outputs(old)
      or self._hr_outputs(new) != self._hr_outputs(old)
    ):
      return False
    self.settings = new
    if self._imaging is not None:
      self._imaging.settings = new
    if new.exposure.render_ev100() != old.exposure.render_ev100():
      self._per_world.defaults.exposure.assign([exposure_from_ev100(new.exposure.render_ev100())])
      if self._auto_locked:
        self._auto_locked = False
        self._changed()
    if "grading.lut_strength" in keys:
      if self._lut is not None:
        self._lut.set_strength(new.grading.lut_strength)
      self._settings_lut_strength = new.grading.lut_strength
    if keys & {"atmosphere.start", "atmosphere.end", "atmosphere.haze"}:
      fog = new.atmosphere
      self._per_world.defaults.fog_range.assign([wp.vec3(fog.start, fog.end, fog.haze)])
    if keys & {
      "grading.kelvin",
      "grading.tint",
      "grading.lift",
      "grading.gamma",
      "grading.gain",
      "grading.saturation",
      "sensor.aberration",
    }:
      for name, value in transform.defaults(new).items():
        self._per_world.renderer_default(name).assign([value])
      self._tables.grading.update_static(new)
    if keys & _INPLACE_LENS_FIELDS:
      self._write_lens_optics()
    if keys & _INPLACE_PARAMS_FIELDS:
      self._params.ambient = wp.vec3(*(float(c) * float(new.lighting.fill) for c in new.lighting.fill_color))
      # `Params.ambient` is passed by value in captured graphs: bump version only when it changes.
      self._changed()
    return True

  def _apply_settings(self, old: RenderSettings, new: RenderSettings, *, buffers: Buffers | None = None) -> None:
    """Switches from settings `old` to `new`: their output buffers (`buffers` when given, else new
    ones keeping the bindings of the buffers that stay on), the default exposure, the Features."""
    self.settings = new
    kinds = self._hr_outputs(new)
    if new.outputs != old.outputs or kinds != self._hr_outputs(old):
      if buffers is None:
        on = Buffers.bindable(kinds)
        buffers = self._new_buffers(kinds, {k: a for k, a in self._buffers.bound.items() if k in on})
      else:
        self._shadow_light = shadow_light(self.scene, kinds.shadow)
      self._buffers = buffers
    # Also when only the contact AO, SVGF or TAA changed: depth/seg ride on RGB cameras.
    self._rig.set_outputs(new.outputs, depth_with_rgb=new.depth_with_rgb(), seg_with_rgb=new.seg_with_rgb())
    if new.exposure.render_ev100() != old.exposure.render_ev100():
      # Written in place (the default exposure row keeps its identity: no new Frame field).
      self._per_world.defaults.exposure.assign([exposure_from_ev100(new.exposure.render_ev100())])
    self._configure()
    # Changing reflection sampling mode or toggling GI/environment alters radiance discontinuously:
    # clear surviving temporal history and locked auto-exposure so the old mode does not ghost.
    if (
      new.reflections.mode != old.reflections.mode
      or new.gi.enabled != old.gi.enabled
      or new.environment.enabled != old.environment.enabled
    ):
      if self._history is not None:
        self._history.reset(None)
      if self._taa is not None:
        self._taa.reset(None)
      if self._tsr is not None:
        self._tsr.reset(None)
      if self._svgf is not None:
        self._svgf.reset(None)
    if new.gi.enabled != old.gi.enabled or new.environment.enabled != old.environment.enabled:
      if self._imaging is not None:
        self._imaging.reset(None)
      if self._exposure_locked:
        self._exposure_locked = False
        self._sync_skip_display()
      self._auto_locked = False

  def compile_status(self) -> CompileStatus:
    """What the renderer's kernels are doing: the modules still compiling in the background (the
    next render waits for them), how many its kernels need and the seconds since they started.
    A host read: no device work."""
    warm = self._backend.warm
    pending, modules, elapsed = warm.status() if warm is not None else ((), 0, 0.0)
    return CompileStatus(
      pending=pending,
      modules=modules,
      elapsed_s=elapsed,
    )

  def wait_compiles(self) -> None:
    """Waits, without device work, for what the constructor started in the background: the
    first frame's Warp modules and the OptiX modules its first frame binds (`compile_status`).
    The first `render` then starts at once; compile failures are raised by it. Another thread
    may use the device meanwhile (`raywarp.warm` waits so between its device steps)."""
    self._check_open("wait_compiles")
    self._backend.join_background()

  def update_gi(self, sim: S | None = None, *, updates: int = 1) -> None:
    """Runs `updates` GI probe updates now (periodic hysteresis), e.g. after changing the lights.

    A no-op without GI (gi.enabled). The volume is baked first if it does not exist yet. The
    probes trace `sim`'s poses: the scene structures are refit to them first, as a render does
    (it counts as a frame of `performance.rebuild_every`).

    Raises:
      ValueError: for `updates` that is not an integer >= 1, or sim's world count not nworld.
      RuntimeError: after `close`.
    """
    self._check_open("update_gi")
    updates = arguments.check_int("updates", updates, low=1)
    if not self.settings.gi.enabled:
      return
    self._check_sim(sim)
    self._backend.prepare(self.context())  # after the background compiles
    if not self.features.gi:
      return
    if not device_caps(self.device).capturing():
      self._poll_trace_failures()
      source = self._watch.validator.source
      if source is not None:
        source.submission_stream()
    self._device_writes(sim)
    frame = self._frame(sim)
    self._check_source_frames(frame, None, probes=True)
    self._pack_lights(frame)
    ctx = self.context()
    self._backend.refit(ctx, frame)  # the probes' rays meet the frame's poses
    baked = self._baked.generation
    self._baked.probes(ctx, frame, self._backend, force=updates)
    if self._baked.generation != baked:
      self._changed()  # a new volume: captured graphs read the old one

  def _device_writes(self, sim: S | None) -> None:
    """The device writes before a frame's slots are read: the binding's tables (`write_tables`)
    and poses, its live camera tables (`LiveCameras`), the per-world colors with its hiding
    (`write_colors`), the derived per-world fields (`derived_fields.py`), the derived base colors
    of the declared raw ones (`PerWorldTables.derive_base`) and the per-world optics."""
    self._frame_static_poses = sim is None and self._static_scene_poses
    t = self._per_world
    self.scene.binding.write_tables(sim)
    if t.poses is not None:
      self.scene.binding.write(t.poses, sim)
    if t.live_cameras is not None:
      t.live_cameras.write(self.scene.binding.cameras(sim))
    t.write_colors(self.scene, sim)
    t.derived.derive(lambda: t.instance_material(self.scene, sim))
    t.derive_base(self.scene, self._scene_slots(sim))
    t.write_optics(self.scene, sim, self.settings.shadows.translucent)

  def _check_sim(self, sim: S | None) -> None:
    """Raises ValueError when `sim` has another world count than the renderer."""
    nworld = self.scene.binding.nworld(sim)
    if nworld is not None and nworld != self.nworld:
      raise ValueError(f"the simulator state has {nworld} worlds, the renderer {self.nworld}")

  def _display_linear(self, srgb: tuple[float, float, float]) -> wp.vec3:
    """Linear radiance x exposure that the display transform shows as the sRGB color `srgb` (one
    device solve and host read per new (color, tone mapper); kept for the renderer's life, at most
    DISPLAY_COLORS of them)."""
    key = (srgb, self._params.tone_mapper)
    found = self._display.get(key)
    if found is None:
      linear = color.inverse_display_transform(
        color.srgb_to_linear(np.asarray(srgb, dtype=np.float64)), self._params.tone_mapper
      )
      if len(self._display) >= DISPLAY_COLORS:
        self._display.pop(next(iter(self._display)))
      found = self._display[key] = wp.vec3(*linear)
    return found

  def _configure_tsr(self) -> None:
    """(Re)builds the dual LR trace rig/buffers and `Tsr` pass when `aa.tsr` / `aa.scale < 1.0` is
    active; drops LR allocations completely (`0` overhead) when TSR is off."""
    s = self.settings
    if not s.tsr_enabled():
      self._tsr = None
      self._lr_rig = None
      self._lr_buffers = None
      self._lr_sizes_wp = None
      self._caps = dataclasses.replace(self._caps, npix=self._rig.nray)
      return
    scale = float(s.aa.scale)
    if scale < 1.0:
      if self._rig.rays is not None:
        raise ValueError("aa.scale < 1.0 is not supported with ray-bundle cameras")
      lr_sizes = [(max(1, round(w * scale)), max(1, round(h * scale))) for w, h in self._rig.sizes]
      if self._lr_rig is None or self._lr_rig.sizes != lr_sizes:
        lr_specs = [dataclasses.replace(sp, resolution=sz) for sp, sz in zip(self.cameras, lr_sizes, strict=True)]
        lr_rig = CameraRig(self.scene, lr_specs, nworld=self.nworld, width=lr_sizes[0][0], height=lr_sizes[0][1])
        # Share pose & render-order device buffers so HR `self._rig.pose(...)` drives LR for free.
        lr_rig.free_pose = self._rig.free_pose
        lr_rig.pos = self._rig.pos
        lr_rig.rot = self._rig.rot
        lr_rig.order = self._rig.order
        lr_rig.clips = list(self._rig.clips)
        lr_rig.set_outputs(s.outputs, depth_with_rgb=s.depth_with_rgb(), seg_with_rgb=s.seg_with_rgb())
        lr_rig._write_lens()  # noqa: SLF001
        self._lr_rig = lr_rig
        self._lr_sizes_wp = wp.array([wp.vec2i(w, h) for w, h in lr_sizes], dtype=wp.vec2i, device=self.device)
        self._lr_buffers = None
      else:
        self._lr_rig.set_outputs(s.outputs, depth_with_rgb=s.depth_with_rgb(), seg_with_rgb=s.seg_with_rgb())
      lr_kinds = self._lr_outputs(s)
      lr_skip_rgb = lr_kinds.rgb is None
      lr_layout = layout_of(lr_kinds)
      if lr_skip_rgb:
        lr_layout = OutputLayout(bits=lr_layout.bits & ~OUT_RGBA, half=lr_layout.half)
      if self._lr_buffers is None or self._lr_buffers.layout != lr_layout or self._lr_buffers.sizes != lr_sizes:
        self._lr_buffers = Buffers(lr_kinds, nworld=self.nworld, sizes=lr_sizes, device=self.device, skip_rgb=lr_skip_rgb)
    else:
      self._lr_rig = None
      self._lr_buffers = None
      self._lr_sizes_wp = None
    trace_sizes = self._trace_rig().sizes
    variant = s.aa.tsr_variant()
    assert variant is not None
    if (
      self._tsr is None
      or self._tsr.variant != variant
      or self._tsr.lr_sizes != trace_sizes
      or self._tsr.hr_sizes != self._rig.sizes
    ):
      self._tsr = tsr_lib.Tsr(self.device, self.nworld, trace_sizes, self._rig.sizes, variant=variant)
    self._caps = dataclasses.replace(self._caps, npix=self._trace_rig().nray)

  def _write_lens_optics(self) -> None:
    """Writes the settings' thin lens (`post.dof_*`, ray mode) and ray rolling shutter into the
    lens rows of the main and the low-resolution camera rigs, in place."""
    post, sensor = self.settings.post, self.settings.sensor
    for rig in (self._rig, self._lr_rig):
      if rig is not None:
        rig.set_lens_optics(
          aperture_radius=post.dof_aperture if post.dof_mode == "ray" else 0.0,
          focus_distance=post.dof_focus_distance,
          rolling_shutter=sensor.rolling_shutter if sensor.ray_rolling_shutter else 0.0,
          blades=post.dof_blades,
          blade_rotation=post.dof_blade_rotation,
          aperture_ratio=post.dof_aperture_ratio,
        )

  def _configure(self) -> None:
    """Resolves Features and Params from the settings (`resolve_features`, host only) and
    reconfigures the backend, the history and the shadow transmittance."""
    self._changed()
    self._auto_locked = False
    self._configure_tsr()
    self._tables.light_pack.invalidate()
    dev = device_caps(self.device)
    if self._casters is None:
      self._casters = shadow_casters(self._scene_slots(None), self.per_world_fields)
    casters = self._casters
    resolved = resolve_features(
      self.settings,
      self._caps,
      self._per_world_decl,
      dev,
      casters=int(casters.sum()) + len(self.scene.environment.suns),  # the suns cast shadows
    )
    self.features, self._params, self._build = resolved.effective, resolved.params, resolved.features
    if self._decals_active() and self._build.out_word != 0:
      self._build = dataclasses.replace(self._build, out_word=self._buffers.layout.word)
    self._relight = resolved.relight
    self._camera_model = resolved.camera
    self._arm_casters(casters)
    self._configure_order()
    # The tables the kernels read: the build's.
    # The relight build's carrier (`resolve.relight_build`: every material lobe) reads them too.
    carrier = self._build if self._relight is None else self._relight
    self._tables.prepare_diffuse(self.scene, enabled=self._build.diffuse_roughness or carrier.diffuse_roughness)
    self._tables.prepare_layers(self.scene, enabled=self._build.layered or carrier.layered)
    self._bind_tangents()
    self._per_world.derived.specular_weight = self._build.specular_weight
    self._configure_raw_inputs()
    self._report_material_limits()
    backend = trace_backend.named(self.features.traversal)
    if type(self._backend) is not backend:
      self._backend.close()
      self._backend = backend()
    self._background = self._display_linear(self.settings.environment.background_color)
    self._configure_lut()
    self._configure_sensor()
    self._configure_imaging()
    self._configure_area()
    self._configure_svgf()
    self._configure_taa()
    self._write_lens_optics()
    optics = self._per_world.optics
    if optics is None:
      if self._transmit_mode != self.settings.shadows.translucent:
        self._tables.shadow_transmit = RendererTables.transmittance(self.scene, self.settings.shadows.translucent)
        self._transmit_mode = self.settings.shadows.translucent
    else:
      # Per-world optics (`worlds/optics.py`): written every frame, `shadows.translucent` applied.
      self._tables.shadow_transmit, self._tables.optics, self._tables.twosided = optics.shadow, optics.optics, optics.twosided
    self._configure_history()
    self._configure_source_history()
    if not self.features.gi and self._baked.gi is not None:
      self._baked.drop_probes(gi_lib.Reason.SETTINGS)
      self._baked.generation += 1
    if self._exposure_locked and not self._inline_locked_auto_eligible():
      self._exposure_locked = False
    self._sync_skip_display()
    ctx = self.context()
    refuse_gi_transport(ctx)  # before the backend prepares anything the GI bakes with
    self._backend.configure(ctx)

  def _report_material_limits(self) -> None:
    """Records in the scene's load report (once per entry) what the resolved configuration drops
    or approximates of the scene's materials."""
    f, scene, report = self.features, self.scene, self.scene.report
    if f.live_material_uv and scene.material_uv is not None:
      missing = scene.material_uv.missing_second
      key = "gpu.material.swap_uv_set1_missing(set 0 used)"
      if missing and key not in report.dropped:
        report.drop(key, f"core mesh {missing[0]}", len(missing))
    if f.diffuse_roughness and "material.base_diffuse_roughness" in self.per_world_fields:
      mixed = np.flatnonzero(scene.derive_inputs.diffuse_source[:, 1] == 0.0)
      key = "gpu.material.base_diffuse_roughness(declared on subsurface/transmission fallback)"
      if len(mixed) and key not in report.dropped:
        report.drop(key, f"material row {int(mixed[0])}", len(mixed))
    key = "gpu.material.base_diffuse_roughness(probe GI retains Lambert convolution)"
    if f.diffuse_roughness and f.gi and key not in report.approximated:
      report.approx(key)
    key = "gpu.material.base_diffuse_roughness(disabled by settings)"
    if scene.capabilities.diffuse_roughness and self.settings.openpbr.diffuse_roughness is False and key not in report.dropped:
      report.drop(key)

  def _deferred_active(self) -> bool:
    """Whether deferred display runs for the current settings, per-world look fields, active
    decals, or a `log_hdr` 3D LUT."""
    s = self.settings
    want_display = s.outputs.rgb is not None or s.outputs.luminance is not None
    has_look_pw = bool(self.per_world_fields & transform.PER_WORLD_FIELDS.keys())
    lut_needs_hdr = self._lut is not None and self._lut.enabled and self._lut.input_space == "log_hdr"
    return (
      s.deferred_display()
      or (has_look_pw and want_display)
      or (self._decals_active() and want_display)
      or (lut_needs_hdr and want_display)
    )

  def _configure_imaging(self) -> None:
    """Writes the fog and look defaults (per-world tables start from them), turns the look rows
    on or off, and (re)builds the deferred display when the settings need it
    (`core/post/display/deferred.py`)."""
    fog, d = self.settings.atmosphere, self._per_world.defaults
    d.fog_color.assign([self._display_linear(fog.color)])
    d.fog_range.assign([wp.vec3(fog.start, fog.end, fog.haze)])
    for name, value in transform.defaults(self.settings).items():
      self._per_world.renderer_default(name).assign([value])
    has_look_per_world = bool(self.per_world_fields & transform.PER_WORLD_FIELDS.keys())
    self._tables.grading.configure(self.settings, per_world=has_look_per_world)
    if not self._deferred_active():
      self._imaging = self._proxies = self._handoff = None
      self._refresh_round()
      return
    if self._imaging is None:
      self._imaging = deferred.Imaging(self.device, self.nworld, list(self._rig.sizes))
    prev_auto = self._imaging.auto
    prev_locked_params = (
      (
        prev_auto.metering.mode,
        prev_auto.metering.key,
        prev_auto.metering.compensation,
        prev_auto.metering.min_ev,
        prev_auto.metering.max_ev,
      )
      if prev_auto is not None
      else None
    )
    need_exposed = self._sensor is not None and self._sensor.pixel_color_on
    self._imaging.configure(self.settings, need_exposed=need_exposed)
    cur_auto = self._imaging.auto
    if (self._exposure_locked or self._auto_locked) and cur_auto is not None and prev_locked_params is not None:
      cur_locked_params = (
        cur_auto.metering.mode,
        cur_auto.metering.key,
        cur_auto.metering.compensation,
        cur_auto.metering.min_ev,
        cur_auto.metering.max_ev,
      )
      if cur_locked_params != prev_locked_params:
        self._exposure_locked = False
        self._auto_locked = False
    if self.settings.contact_ao() <= 0.0:
      self._proxies = None
      self._proxies_sizes = None
    else:
      ao_sizes = list(self._trace_rig().sizes)
      if self._proxies is None or self._proxies_sizes != ao_sizes:
        self._proxies = contact.ProxySet(self.scene, self.layout, self.nworld, ao_sizes)
        self._proxies_sizes = ao_sizes
    self._refresh_round()

  def _configure_lut(self) -> None:
    """Syncs `settings.grading.lut`, `lut_strength`, and `lut_input_space` into the persistent
    3D LUT pass without clobbering a live LUT installed via `set_lut`."""
    g = self.settings.grading
    if self._lut is None:
      if g.lut is None:
        self._settings_lut = None
        self._settings_lut_strength = g.lut_strength
        self._settings_lut_input_space = g.lut_input_space
        return
      lut_pass = lut_lib.Lut3DPass(
        self.device,
        self.nworld,
        list(self._rig.sizes),
        strength=g.lut_strength,
        input_space=g.lut_input_space,
      )
      lut_pass.set(g.lut, strength=g.lut_strength, input_space=g.lut_input_space)
      self._lut = lut_pass
      self._settings_lut = g.lut
      self._settings_lut_strength = g.lut_strength
      self._settings_lut_input_space = g.lut_input_space
      return
    if g.lut != self._settings_lut:
      self._lut.set(g.lut, strength=g.lut_strength, input_space=g.lut_input_space)
      self._settings_lut = g.lut
      self._settings_lut_strength = g.lut_strength
      self._settings_lut_input_space = g.lut_input_space
    else:
      if g.lut_strength != self._settings_lut_strength:
        self._lut.set_strength(g.lut_strength)
        self._settings_lut_strength = g.lut_strength
      if g.lut_input_space != self._settings_lut_input_space:
        self._lut.set_input_space(g.lut_input_space)
        self._settings_lut_input_space = g.lut_input_space

  def set_lut(
    self,
    lut: str | Path | lut_lib.CubeLUT | np.ndarray | AnyDeviceArray | None,
    *,
    strength: float | None = None,
    domain_min: tuple[float, float, float] | None = None,
    domain_max: tuple[float, float, float] | None = None,
    world_indices: Sequence[int] | np.ndarray | AnyDeviceArray | None = None,
    input_space: lut_lib.LutInputSpace | None = None,
  ) -> None:
    """Installs, swaps, or clears the post-display / fused 3D color-grading LUT on the fly.

    Zero kernel recompilation. Swapping a LUT with matching `(M, N)` while active copies in place
    on the GPU with zero CUDA-graph invalidation; toggling on/off or changing `(M, N)` reallocates
    and bumps the renderer generation cleanly.

    Args:
      lut: preset name (`"identity"`, `"filmic"`, `"warm"`, `"cool"`, `"high_contrast"`,
        `"vintage"`, `"bleach_bypass"`, `"robotics_night"`), `.cube` file path, `CubeLUT`,
        `(N, N, N, 3)` single LUT or `(M, N, N, N, 3)` multi-world LUT bank (`np.ndarray` or
        contiguous Warp `vec3` array indexed as `[b, g, r]`), or `None` to disable.
      strength: blend factor in `[0, 1]` (None keeps the current LUT strength).
      domain_min: optional `(r, g, b)` input domain lower bound override.
      domain_max: optional `(r, g, b)` input domain upper bound override.
      world_indices: optional `(nworld,)` int32 per-world LUT index map (None uses `world % M`).
      input_space: `"display"` (sRGB display RGB, default) or `"log_hdr"` (log2-encoded
        scene-linear HDR fused into `deferred_display`).

    Raises:
      RuntimeError: after `close`.
      ValueError, TypeError, FileNotFoundError: for invalid LUT inputs, paths or parameters.
    """
    self._check_open("set_lut")
    effective_space = (
      input_space
      if input_space is not None
      else (self._lut.input_space if self._lut is not None else self.settings.grading.lut_input_space)
    )
    if effective_space == "log_hdr" and lut is not None and not self._trace_buffers().layout.has("hdr"):
      raise ValueError(
        "log_hdr LUT input_space requires an HDR render pass "
        "(e.g. Grading(lut=..., lut_input_space='log_hdr'), auto exposure, grading.enabled=True, or Outputs including 'hdr')"
      )
    if self._lut is None:
      self._lut = lut_lib.Lut3DPass(
        self.device,
        self.nworld,
        list(self._rig.sizes),
        strength=self.settings.grading.lut_strength,
        input_space=self.settings.grading.lut_input_space,
      )
    changed = self._lut.set(
      lut,
      strength=strength,
      domain_min=domain_min,
      domain_max=domain_max,
      world_indices=world_indices,
      input_space=input_space,
    )
    had_imaging = self._imaging is not None
    need_imaging = self._deferred_active()
    if had_imaging != need_imaging:
      self._configure_sensor()
      self._configure_imaging()
      self._sync_skip_display()
      changed = True
    elif self._sensor is not None and self._sensor.deferred_on != need_imaging:
      self._configure_sensor()
      self._sync_skip_display()
      changed = True
    if changed:
      if self._exposure_locked and not self._inline_locked_auto_eligible():
        self._exposure_locked = False
      if self._auto_locked and not self._auto_skip_eligible():
        self._auto_locked = False
      self._sync_skip_display()
      self._changed()

  def _configure_area(self) -> None:
    """(Re)builds the soft area shadows' pass while `shadows.area_rays` > 0
    (`core/shade/shadows/area.py`; nothing otherwise)."""
    if not self.settings.area_rays():
      self._area = None
      return
    rig = self._trace_rig()
    if self._area is None or [sz for _, sz in self._area.cameras] != rig.sizes:
      self._area = area_shadows.AreaShadows(self.device, self.nworld, rig.sizes, rig.adr)

  def _configure_svgf(self) -> None:
    """(Re)builds the batched SVGF denoiser while `post.denoiser == 'svgf'`."""
    if not self.settings.svgf_enabled():
      self._svgf = None
      return
    rig = self._trace_rig()
    if self._svgf is None or [sz for _, sz in self._svgf.cameras] != rig.sizes:
      self._svgf = svgf_lib.SvgfDenoiser(self.device, self.nworld, rig.sizes, rig.adr)

  def _configure_taa(self) -> None:
    """(Re)builds the 1-spp TAA pass while `aa.mode == 'taa'` and TSR is off."""
    if not self.settings.taa_enabled() or self.settings.tsr_enabled():
      self._taa = None
    elif self._taa is None:
      self._taa = taa_lib.Taa(self.device, self.nworld, self._rig.sizes, self._rig.adr)

  def _configure_sensor(self) -> None:
    """Writes the sensor's per-world defaults and (re)configures its pass while an effect is on
    (`core/post/sensor/effects.py`; none otherwise)."""
    s = self.settings
    # A rectified pinhole pair: no ray bundle, orthographic, fisheye or distorted camera.
    pinhole = self._rig.rays is None and not self._rig.distortion and "camera.distortion" not in self.per_world_fields
    pinhole = pinhole and all(c.projection == "perspective" for c in self.cameras)
    sensor_pass.check_cameras(s, perspective=pinhole)
    declared = bool(self.per_world_fields & sensor_pass.PER_WORLD_FIELDS.keys())
    if declared and s.outputs.rgb is None and s.outputs.luminance is None:
      raise ValueError("per-world sensor fields act on the color: request outputs.rgb or outputs.luminance")
    for name, value in sensor_pass.defaults(s).items():
      self._per_world.renderer_default(name).assign([value])
    if not (s.sensor.color() or declared or s.sensor.depth != "off"):
      self._sensor = None
      return
    if self._sensor is None:
      self._sensor = sensor_pass.Sensor(self.device, self.nworld, self._rig.sizes)
    self._sensor.configure(
      s,
      per_world=declared,
      noise_per_world="sensor.noise" in self.per_world_fields,
      deferred_on=self._deferred_active(),
    )

  def _configure_history(self) -> None:
    """(Re)allocates the motion output's state when its layout changed (a new one starts empty)."""
    if not (f := self._build).history:
      self._history = None
      return
    # One image size for every camera with history (`resolve._temporal`); a kept history has it.
    rig, bufs = self._trace_rig(), self._trace_buffers()
    size, motion, h = rig.sizes[0], bufs.motion, self._history
    status = bufs.layout.has("flow_status")
    svgf = self.settings.svgf_enabled()
    tsr = self.settings.tsr_enabled()
    if h is not None and h.adopt(f, motion, status=status, resolution=size, svgf=svgf, tsr=tsr):
      return
    self._history = history_lib.History(
      f,
      nworld=self.nworld,
      ncam=self.ncam,
      resolution=size,
      motion=motion,
      status=status,
      device=self.device,
      svgf=svgf,
      tsr=tsr,
    )

  def _configure_source_history(self) -> None:
    """A source-map snapshot is needed only while a color pass accumulates samples."""
    h = self._history
    if h is None or self._taa is self._tsr is self._svgf is None:
      self._source_history = None
    elif self._source_history is None:
      self._source_history = SourceHistory.of(self.scene, self.layout, self.nworld, self.per_world_fields)
    if h is not None:
      source = self._source_history
      h.struct.reset_color = None if source is None else source.snapshot.reset

  def _check_source_history(self, frame: Frame) -> None:
    """Compares source maps before resolving this frame, without resetting poses or jitter."""
    source = self._source_history
    if source is not None:
      tables = self._tables
      source.update(frame, tables.visible_slot, tables.pose_slot, tables.world_skip)

  def reset_history(self, worlds: wp.array[bool, [int]] | None = None) -> None:
    """Restarts the temporal history of the masked worlds (bool (nworld,) array; None: all).

    The previous poses and cameras of the motion output, the metered exposure and the sensor
    noise sequence restart, so a reset world renders as on its first frame (no motion). Call it
    on episode resets, camera cuts and teleports. Graph-capturable (device work only).

    Raises:
      ValueError: for a mask that is not a bool (nworld,) array on the renderer's device.
      RuntimeError: after `close`.
    """
    self._check_open("reset_history")
    if worlds is not None:
      if not isinstance(worlds, wp.array):
        raise TypeError(f"reset_history(worlds): expected a Warp bool ({self.nworld},) array, got {type(worlds).__name__}")
      if not worlds.is_contiguous:
        raise ValueError("reset_history(worlds): array must be contiguous")
      if worlds.dtype != wp.bool or worlds.shape != (self.nworld,) or wp.get_device(worlds.device) != self.device:
        raise ValueError(
          f"reset_history(worlds): a bool ({self.nworld},) array on {self.device}, "
          f"not {wp.types.type_repr(worlds.dtype)} {worlds.shape} on {worlds.device}"
        )
    if self._history is not None:
      self._backend.prepare(self.context())  # after the background compiles
    self._reset_worlds(worlds)

  def update_meshes(self, updates: Sequence[MeshUpdate], *, frame: int, sample: int = 0) -> None:
    """Rewrites writable meshes (`scene.model.mesh_update`: one `MeshUpdate` per asset) for the
    render of `frame` (`sample`: its sub-sample, 0: the frame itself) on the current stream, before
    that render and outside a graph capture; an update of a repeated frame is applied as given.

    The renders that follow see the new geometry in every world (`gpu_scene/dynamic_meshes.py`).
    Changed geometry, a sub-sample or a frame that does not follow the last updated one restarts
    the temporal history (`reset_history`): writable meshes report no motion.

    Raises:
      ValueError: for a scene without writable meshes, an asset not declared or given twice,
        an invalid update, or one beyond a declared capacity or peak (before any write).
      RuntimeError: after `close` or inside a graph capture.
    """
    self._check_open("update_meshes")
    if self._writable is None:
      raise ValueError("update_meshes: the scene has no writable meshes (SceneBuilder.add_dynamic_mesh)")
    if self._in_capture or device_caps(self.device).capturing():
      raise RuntimeError("update_meshes: call it before render, outside a graph capture")
    frame = arguments.check_int("frame", frame, low=-(2**62))
    sample = arguments.check_int("sample", sample, low=0)
    self._poll_trace_failures()
    before_relayout = self._drain_source_frames if self._watch.validator.source is not None else None
    media = self.scene.media

    def prepare_geometry(geometry: Sequence[Geometry], changed: Collection[int]) -> None:
      nonlocal media
      if media is not None:
        media = media.updated(geometry, changed, self.device)

    relaid, dirty = self._writable.update(
      updates, frame=frame, sample=sample, before_relayout=before_relayout,
      prepare_geometry=prepare_geometry if media is not None and media.writable is not None else None,
    )
    shell_changed = media is not self.scene.media
    if shell_changed:
      if self.device.is_cuda:
        wp.synchronize_stream(wp.get_stream(self.device))
      self.scene.media = media
    if relaid or shell_changed:
      # Rebuild structs and graphs reading replaced mesh or shell tables.
      self._changed()
      if relaid:
        self._bind_tangents()
      self._backend.configure(self.context())
    self._refresh_round()
    follows = sample == 0 and self._mesh_frame is not None and frame == self._mesh_frame + 1
    if sample == 0:
      self._mesh_frame = frame
    if dirty or not follows:
      self.reset_history()

  def register_mesh(
    self, initial: MeshUpdate, *, materials: Sequence[int], owner: int, pose: npt.ArrayLike
  ) -> dict[int, MeshId]:
    """Adds writable asset `initial.asset`, which the scene did not declare, outside any graph:
    its sub-slots (one per row of `materials`, as `SceneBuilder.add_dynamic_mesh` declares them;
    no capacity: they grow), one instance per sub-slot at `pose` ((4, 4) float32, named
    `d<owner>_m<material>`, `owner` its owner in `mesh_manifest`); returns material row -> mesh
    id, then rewritten by `update_meshes` like a declared asset.

    The renderer is built again over the scene uploaded again with the asset (`GpuScene.source`):
    after the enqueued frames end, it keeps the writable meshes' geometry, the free camera poses,
    the declared per-world columns (each follows its instance; new instances start at their
    defaults), the settings, the output arrays and the scene's textures (its dynamic texture bank,
    attached to the new scene); its graphs are recorded
    again and its temporal history restarts. `self.scene` is the new scene.

    Raises:
      ValueError: for a scene without writable meshes (none to add to), an asset declared
        already, a material row beyond the scene's, an invalid update or a combined scene that
        exceeds the writable budget or peak.
      UnsupportedInputError: for a fixed input the new instances cannot shade. The existing
        renderer and its tables are not replaced.
      RuntimeError: after `close` or inside a graph capture.
    """
    self._check_open("register_mesh")
    if self._writable is None or self.scene.source is None:
      raise ValueError("register_mesh: a scene with writable meshes (SceneBuilder.add_dynamic_mesh) takes new ones")
    if self._in_capture or device_caps(self.device).capturing():
      raise RuntimeError("register_mesh: call it outside a graph capture")
    if not isinstance(initial, MeshUpdate):
      raise TypeError(f"register_mesh: initial must be a MeshUpdate, got {type(initial).__name__}")
    matrix = np.asarray(pose, np.float32)
    if matrix.shape != (4, 4) or not np.allclose(matrix[3], (0.0, 0.0, 0.0, 1.0)) or not np.isfinite(matrix).all():
      raise ValueError(f"register_mesh: pose is a finite (4, 4) transform with last row (0, 0, 0, 1), got {matrix.tolist()}")
    rows = materials_of(materials)
    source = self.scene.source
    host, ids = writable_upload.append_asset(source.scene, initial, materials=rows, owner=int(owner), xform=matrix[:3])
    wp.synchronize_device(self.device)
    self._poll_trace_failures()
    kept = self._kept_state()
    construction = {
      **self._construction,
      "cameras": list(self.cameras),
      "settings": self.settings,
      "output_arrays": kept.outputs,
      "dynamic_mesh_budget_bytes": self._mesh_budget,
      "dynamic_mesh_peak": self._mesh_peak,
    }
    frame = self._mesh_frame
    old = self.scene
    scene = upload_lib.upload(host, self.device, binding=source.binding, options=source.options)  # type: ignore[arg-type]
    generated = _check_scene_inputs(scene, self._per_world_decl)
    append = check_append_budget(
      scene.meshes, kept.geometry, self._mesh_budget, self._mesh_peak, generated, version=kept.version,
    )
    old_first, new_first = old._first_merged_instance, scene._first_merged_instance  # noqa: SLF001
    instances = np.arange(old.ninstance)
    if old_first is not None and new_first is not None:
      # Merged rows follow the unmerged rows, including the newly appended writable sub-slots.
      instances[old_first:] += new_first - old_first
    self.close()
    _carry_textures(old, scene)
    self._initialize(scene, append=append, **construction)  # type: ignore[arg-type]
    self._restore_state(kept, instances)
    self._mesh_frame = frame
    return {m: MeshId(i) for m, i in ids.items()}

  def _kept_state(self) -> _KeptState:
    """Host copies of what `register_mesh` carries over (after the enqueued frames)."""
    writable = self._writable
    if writable is None:
      raise RuntimeError("_kept_state: the scene has no writable meshes")
    outputs = {
      f.name: value for f in dataclasses.fields(self.outputs) if isinstance(value := getattr(self.outputs, f.name), wp.array)
    }
    return _KeptState(
      geometry=writable._committed_updates(),  # noqa: SLF001  # only append borrows these snapshots
      version=writable.version,
      camera_pose=host_copy(self._rig.free_pose) if self._rig.free_pose is not None else None,
      overrides={field: host_copy(table) for field, table in self._per_world.overrides.items()},
      outputs=outputs,
      masks={field: (slot, host_copy(table)) for field, slot, table in self._mask_tables() if table is not None},
    )

  def _mask_tables(self) -> list[tuple[str, np.ndarray, AnyDeviceArray | None]]:
    """The per-world columns of declared instances: (field, each instance's column, the table;
    None: not declared)."""
    t, layout = self._per_world, self.layout
    return [
      ("instance.visible", np.asarray(layout.visible_slot), t.visible),
      ("instance.ray_visibility", np.asarray(layout.ray_visibility_slot), t.ray_visibility),
      ("instance.object_to_baked", np.asarray(layout.object_to_baked_slot), t.object_to_baked),
      ("instance.object_to_baked_offset", np.asarray(layout.object_to_baked_slot), t.object_to_baked_offset),
    ]

  def _restore_state(self, kept: _KeptState, instances: np.ndarray) -> None:
    """Restores cameras and per-world columns after constructing the final mesh registry."""
    self._refresh_round()
    if kept.camera_pose is not None and self._rig.free_pose is not None:
      self._rig.free_pose.assign(kept.camera_pose)
    for field, values in kept.overrides.items():
      table = self._per_world.overrides.get(field)
      if table is None:
        continue
      if field.startswith("instance."):
        new = host_copy(table)
        new[:, instances] = values[:, : len(instances)]
        table.assign(new)
      else:
        table.assign(values)
    for field, slot, table in self._mask_tables():
      if table is None or field not in kept.masks:
        continue
      old_slot, values = kept.masks[field]
      new_slot = slot[instances]
      both = (old_slot >= 0) & (new_slot >= 0)
      if both.any():
        new = host_copy(table)
        new[:, new_slot[both]] = values[:, old_slot[both]]
        table.assign(new)
    self.reset_history()

  def mesh_manifest(self) -> Manifest:
    """The writable sub-slots as the last `update_meshes` left them: the update count, and per
    sub-slot its asset, copy, material, mesh id, owner and the asset's triangle index of each of
    its triangles (`dynamic_meshes.Manifest`).

    Raises:
      ValueError: for a scene without writable meshes.
    """
    if self._writable is None:
      raise ValueError("mesh_manifest: the scene has no writable meshes")
    return self._writable.manifest()

  def _bind_tangents(self) -> None:
    """Gives the writable meshes the vertex-tangent table of the layered lobes (when uploaded)."""
    layers = self._tables.layers
    if self._writable is not None and layers is not None:
      tangents = self._writable.bind_tangents(layers[1])
      if tangents is not layers[1]:
        self._tables.layers = (layers[0], tangents, layers[2])

  def _refresh_round(self) -> None:
    """Keeps the contact AO's round flags of the writable meshes' rows (`ProxySet.refresh_meshes`),
    outside a graph; without a proxy set they log no shape changes."""
    if self._writable is None:
      return
    if self._proxies is None:
      self._writable.stop_shapes()
    else:
      self._proxies.refresh_meshes(self._writable)

  def _upload_reset_mask(self, host_mask: np.ndarray[[int], np.dtype[np.bool_]]) -> wp.array[bool, [int]]:
    """Uploads a host `(nworld,)` bool mask into the reusable device reset mask buffer."""
    if self._reset_id_mask is None:
      self._reset_id_mask = wp.zeros(self.nworld, dtype=bool, device=self.device)
    self._reset_id_mask.assign(host_mask)
    return self._reset_id_mask

  def _coerce_reset_warp(self, worlds: wp.array) -> wp.array[bool, [int]]:
    """Validates a Warp bool mask or 1D int32/int64 world-id array into a `(nworld,)` bool mask."""
    if not worlds.is_contiguous:
      raise ValueError("reset_worlds(worlds): Warp array must be contiguous")
    if wp.get_device(worlds.device) != self.device:
      raise ValueError(f"reset_worlds(worlds): array must be on {self.device}, got {worlds.device}")
    if worlds.dtype == wp.bool:
      if worlds.shape != (self.nworld,):
        raise ValueError(f"reset_worlds(worlds): bool mask must have shape ({self.nworld},), got {worlds.shape}")
      return cast("wp.array[bool, [int]]", worlds)
    if worlds.dtype in (wp.int32, wp.int64):
      if worlds.ndim != 1:
        raise ValueError(f"reset_worlds(worlds): integer id array must be 1D, got shape {worlds.shape}")
      if self._reset_id_mask is None:
        self._reset_id_mask = wp.zeros(self.nworld, dtype=bool, device=self.device)
      history_lib.scatter_world_ids(
        cast("wp.array[wp.int32, [int]] | wp.array[wp.int64, [int]]", worlds),
        self._reset_id_mask,
      )
      return self._reset_id_mask
    raise ValueError(
      f"reset_worlds(worlds): expected bool, int32 or int64 Warp array, got {wp.types.type_repr(worlds.dtype)}"
    )

  def _coerce_reset_host(self, worlds: np.ndarray | Sequence[int]) -> wp.array[bool, [int]]:
    """Validates a NumPy bool/int array or int sequence into a `(nworld,)` device bool mask."""
    if isinstance(worlds, np.ndarray):
      if worlds.dtype == np.bool_:
        if worlds.shape != (self.nworld,):
          raise ValueError(f"reset_worlds(worlds): bool mask must have shape ({self.nworld},), got {worlds.shape}")
        return self._upload_reset_mask(np.ascontiguousarray(worlds, dtype=np.bool_))
      if not np.issubdtype(worlds.dtype, np.integer):
        raise ValueError(f"reset_worlds(worlds): expected bool or integer NumPy array, got {worlds.dtype}")
      if worlds.ndim != 1:
        raise ValueError(f"reset_worlds(worlds): integer id array must be 1D, got shape {worlds.shape}")
      if worlds.size and (int(worlds.min()) < 0 or int(worlds.max()) >= self.nworld):
        raise ValueError(f"reset_worlds(worlds): world ids must be in [0, {self.nworld})")
      host_mask = np.zeros(self.nworld, dtype=np.bool_)
      host_mask[worlds] = True
      return self._upload_reset_mask(host_mask)
    host_mask = np.zeros(self.nworld, dtype=np.bool_)
    for idx in worlds:
      if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
        raise TypeError(f"reset_worlds(worlds): sequence entries must be int, got {type(idx).__name__}")
      w = idx.__index__()
      if w < 0 or w >= self.nworld:
        raise ValueError(f"reset_worlds(worlds): world id {w} out of [0, {self.nworld})")
      host_mask[w] = True
    return self._upload_reset_mask(host_mask)

  def reset_worlds(
    self,
    worlds: wp.array[bool, [int]]
    | wp.array[wp.int32, [int]]
    | wp.array[wp.int64, [int]]
    | np.ndarray
    | Sequence[int]
    | None = None,
  ) -> None:
    """Ergonomic per-world episode reset and DR invalidation hook.

    Accepts `None` (all worlds), a contiguous `(nworld,)` Warp `bool` mask, a 1D Warp `int32` or
    `int64` world-id array (zero host sync, CUDA-graph capturable), a NumPy bool mask or integer
    id array, or a Python sequence of integer world ids (e.g. `[0, 5, 11]`). Resets motion
    history, TAA, SVGF, auto-exposure, sensor noise sequence, and GI relight state for only
    the selected worlds.

    Raises:
      TypeError, ValueError: for unsupported types, bad shapes/dtypes/devices, or out-of-range ids.
      RuntimeError: after `close`.
    """
    self._check_open("reset_worlds")
    if worlds is None:
      mask = None
    elif isinstance(worlds, wp.array):
      if worlds.dtype in (wp.int32, wp.int64) and worlds.ndim == 1 and worlds.size == 0:
        if wp.get_device(worlds.device) != self.device:
          raise ValueError(f"reset_worlds(worlds): array must be on {self.device}, got {worlds.device}")
        return
      mask = self._coerce_reset_warp(worlds)
    elif isinstance(worlds, np.ndarray):
      if worlds.dtype == np.bool_:
        if worlds.shape != (self.nworld,):
          raise ValueError(f"reset_worlds(worlds): bool mask must have shape ({self.nworld},), got {worlds.shape}")
        if not np.any(worlds):
          return
      elif np.issubdtype(worlds.dtype, np.integer) and worlds.ndim == 1 and worlds.size == 0:
        return
      mask = self._coerce_reset_host(worlds)
    elif isinstance(worlds, Sequence) and not isinstance(worlds, (str, bytes)):
      if len(worlds) == 0:
        return
      mask = self._coerce_reset_host(worlds)
    else:
      raise TypeError(
        "reset_worlds(worlds): expected None, Warp bool/int32/int64 array, NumPy array, or int sequence, "
        f"got {type(worlds).__name__}"
      )
    if self._history is not None:
      self._backend.prepare(self.context())
    self._reset_worlds(mask)

  def _unlock_exposure_on_reset(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Unlocks host-cached exposure on reset and suppresses re-lock thrashing after repeated or
    partial multi-world resets so `FrameGraphs` stays valid across RL reset loops."""
    if not (self._exposure_locked or self._auto_locked):
      return
    self._exposure_reset_unlocks += 1
    if worlds is not None and self.nworld > 1:
      self._exposure_reset_unlocks = max(self._exposure_reset_unlocks, 2)
    if self._exposure_locked:
      self._exposure_locked = False
      self._sync_skip_display()
    else:
      self._auto_locked = False
    self._changed()

  def _reset_worlds(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Restarts the masked worlds' temporal state (None: all): history, SVGF moments/hist_len,
    TAA/TSR history, metered exposure, GI relight, and sensor noise sequence (device work only,
    graph-capturable)."""
    if self._in_capture:
      self._capture_reset_seen = True
    if self._history is not None:
      self._history.reset(worlds)
    if self._svgf is not None:
      self._svgf.reset(worlds)
    if self._taa is not None:
      self._taa.reset(worlds)
    if self._tsr is not None:
      self._tsr.reset(worlds)
    if self._imaging is not None:
      self._imaging.reset(worlds)
    capturing = device_caps(self.device).capturing()
    if self._baked.gi is not None:
      if self._baked.gi.relight is not None:
        self._baked.gi.relight.request(worlds)
      if not capturing:
        self._baked.mark_reset()
    if not capturing:
      self._unlock_exposure_on_reset(worlds)
    if self._sensor is not None:
      self._sensor.reset(worlds)

  # Frame -----------------------------------------------------------------------------------------

  @property
  def debug(self) -> RendererDebug[S]:
    """The read-only views of the renderer's internal state (`debug.RendererDebug`: one
    frame's kernel-field arrays, history length, GI volume and re-bake log, graph version)."""
    return RendererDebug(self)

  def _frame(self, sim: S | None = None) -> Frame:
    """The kernel-field arrays of a call for `sim` (what `render(sim)` reads), without rendering
    (`RendererDebug.frame`)."""
    return self._per_world.frame(self._scene_slots(sim), absent=self._absent, env_lit=self.features.env_lit)

  def _scene_slots(self, sim: S | None) -> Slots:
    """The slots of the call without the per-world overrides (`PerWorldTables.scene_slots`)."""
    return self._per_world.scene_slots(self.scene, sim, emissive_lights=self.settings.lighting.emissive_lights)

  def _lights_are_static(self, frame: Frame) -> bool:
    """Whether every light and sun-env table read by `LightPack.pack` is immutable."""
    if self._per_world_lights_or_env:
      return False
    for attr, allowed in self._static_light_ids.items():
      if id(getattr(frame, attr)) not in allowed:
        return False
    if self._tables.light_pack.has_suns:
      d = self._per_world.defaults
      if frame.env_id is not d.env_id or frame.env_intensity is not d.env_intensity or frame.env_yaw is not d.env_yaw:
        return False
    return True

  def _pack_lights(self, frame: Frame) -> None:
    """Packs the frame's lights (`shade/lights/pack.py`) before anything reads them."""
    static = self._lights_are_static(frame)
    self._frame_static_lights = static
    if self._tables.light_pack.pack(
      frame,
      len(self.scene.environment.maps.scale),
      env_lit=self.features.env_lit,
      static=static,
      worlds=self._tables.launch_worlds,
    ):
      self._changed()  # a new packed table (rows changed): kernel structs and graphs are stale

  def _configure_raw_inputs(self) -> None:
    """The raw inputs the frame passes on (`DerivedTables.material_inputs`): graph leaves
    recompute their optics from them (the coat roughness where a coat can be reached, the
    roughness before a coat where a leaf binds one and the final one is not declared), media take
    their index from them."""
    derived = self._per_world.derived
    graph = self.scene.graph
    if graph is not None and graph.leaves_max > 0:
      derived.raw_inputs = derived_fields.RAW_INPUTS + (("material.coat_roughness",) if self.features.clearcoat else ())
      roughened = graph.binds(Binding.COAT) or graph.binds(Binding.COAT_ROUGHNESS)
      derived.base_roughness = roughened and "material.specular_roughness" not in self.per_world_fields
    else:
      derived.raw_inputs = ("material.specular_ior",) if self.scene.media is not None else ()
      derived.base_roughness = False

  def _configure_order(self) -> None:
    """The render order and TILED's band height of the resolved Features."""
    f = self.features
    order = RenderOrder(RENDER_ORDERS[self.settings.performance.render_order])
    rows = camera_lib.tile_rows(store_bound=not f.any_rgb or f.unlit)
    self._rig.set_order(order, rows)
    if self._lr_rig is not None:
      self._lr_rig.set_order(order, rows)

  def _arm_casters(self, casters: np.ndarray[[int], np.dtype[np.bool_]]) -> None:
    """Checks the frames' lights against the potential `casters` while one more would turn the
    shadow budget on (`validator_kernels.Word.CASTERS`), else not."""
    cap, f = self.settings.shadows.max_casters or 0, self.features
    armed = f.shadows and (
      (f.budget == 0 and 0 < cap < len(casters) and not casters.all())
      or (len(casters) > 0 and not casters.any())
    )
    v = self._watch.validator
    v.casters = wp.array(casters, dtype=bool, device=self.device) if armed else None

  def _poll_validation(self, sim: S | None) -> None:
    """Acts on an earlier frame's validation word: re-resolves the Features for a new shadow
    caster (`watch.Watch.poll` raises for the errors)."""
    self._watch.poll(sim, lambda: self._frame(sim), self.features)
    if self._watch.new_casters:
      self._watch.new_casters = False
      self._casters = None  # counted again from the frame's tables
      self._configure()  # the budget follows the casters (graphs are stale if it changed)
      self._backend.prepare(self.context())

  def context(self, *, full_res: bool = False) -> FrameContext[S]:
    """The renderer's state as its trace backend and the struct builders read it (`full_res=True`:
    always use the HR camera rig & output buffers, e.g. for `pick_pixel` / sensor / LUT)."""
    b = self._baked
    return FrameContext(
      scene=self.scene,
      layout=self.layout,
      settings=self.settings,
      features=self._build,
      params=self._params,
      effective=self.features,
      relight=self._relight,
      camera_model=self._camera_model,
      nworld=self.nworld,
      cameras=self._rig if full_res else self._trace_rig(),
      buffers=self._buffers if full_res else self._trace_buffers(),
      history=self._history,
      software=self._software,
      tables=self._tables,
      light_grid=b.grid,
      light_bvh=b.light_bvh,
      gi=b.gi,
      background=self._background,
      per_world_fields=self.per_world_fields,
      dynamic_lights=self._dynamic_lights,
      generation=(self._generation, b.generation),
      shadow_light=self._shadow_light,
      reference_exposure=self._per_world.defaults.exposure,
      emission_varies=self._emission_varies,
      view_exposure=self._imaging.auto.view if self._imaging is not None and self._imaging.auto is not None else None,
      static_poses=self._frame_static_poses,
      per_world_alpha=self._per_world_decl is not None and self._per_world_decl.alpha,
      source_gi_fields=self._source_gi_fields,
    )

  def poll_transport(self) -> None:
    """Reports device submission errors before publishing a frame, including the last.

    Call outside graph capture after readback on the rendering stream. Transport and source-frame
    failures latch. The ordinary validation word is consumed once. A change of shadow casters is
    applied before the next render.
    """
    self._check_open("poll_transport")
    self._poll_trace_failures()
    sim = self._last_sim
    self._watch.poll(sim, lambda: self._frame(sim), self.features)

  def _poll_trace_failures(self) -> None:
    """Checks pending transport and source-frame submissions without consuming the validation word."""
    self._backend.poll_transport()
    source = self._watch.validator.source
    if source is not None:
      source.poll()

  def _drain_source_frames(self) -> None:
    """Checks pending validation before replacing storage or settings."""
    source = self._watch.validator.source
    if source is not None and not device_caps(self.device).capturing():
      source.drain()
      source.poll()

  def _check_source_frames(self, frame: Frame, resumed: wp.array | None, *, probes: bool = False) -> None:
    """Checks live source maps after device writes, before the frame can shade or accumulate."""
    tables = self._tables
    source = tables.source_check
    if source is None:
      return
    if source.stream is None:
      source.submission_stream()
    source.enqueue(
      frame, frame_structs.graph_tables(self.context(), frame), tables.visible_slot, tables.pose_slot,
      tables.world_skip, tables.launch_worlds,
      listed=None if probes or self.features.gi else self._active.listed,
      resumed=resumed,
    )

  def render(
    self,
    sim: S | None = None,
    *,
    seed: int | wp.array[wp.int32, [1]] = 0,
    active: wp.array[wp.int32, [int]] | None = None,
  ) -> RenderOutputs:
    """Renders the current frame of `sim` (e.g. mujoco_warp.Data) into `outputs`.

    On a CUDA device the frame's GPU work is a CUDA graph (`graph.FrameGraphs`): the second frame
    whose inputs repeat (the arrays it reads, `_graph_arrays`: the simulator's and the per-world
    tables; the seed array; no setting or table replaced since) is recorded, and every later frame
    with those inputs replays it. Other frames run eagerly: the first one, and after a change.
    Arrays written in place (simulator state, `camera_pose`, per-world tables) keep the graph;
    swapping a few simulator buffers keeps one graph per buffer. `capture` records a whole loop
    step instead (simulation + render + policy).

    The first render of every world outside a graph capture reads back up to 16 worlds of the
    display color once and warns for a camera whose image is blown out or black (`first_image`);
    no other render synchronizes with the host.

    Args:
      sim: the simulator state the scene's binding reads (MuJoCo: the mjw.Data).
      seed: random seed of stochastic effects: a signed int32 or a one-element int32 array
        on this renderer's device. Array contents are read by the rendering kernels and can be
        updated by captured device work. The caller owns ordering of those writes.
      active: the worlds to render, a (k,) int32 device array of distinct world ids (1 <= k <=
        nworld; -1 entries are holes); None renders every world. The launch covers k units, the
        listed worlds packed first: a short list launches fewer threads, and a fixed (nworld,)
        array written in place (e.g. `where(done, -1, arange(nworld))`, also inside a captured
        graph) renders only the listed worlds with no host round trip or recompile. Worlds not
        listed are skipped: their outputs keep their values (a dense (nworld, ...) output, its
        rows of skipped worlds untouched) and their per-world post passes and temporal state
        pause; a world listed again after a skip restarts its temporal state (`reset_history`).
        An id out of [0, nworld) is not rendered and a repeated id is rendered once; either makes
        the next validated render raise (`tuning.validate_every`).

    Returns:
      `outputs`. CUDA outputs remain pending until the caller waits for the stream and calls
      `poll_transport`; don't publish them before that check.

    Raises:
      UnsupportedInputError: a consumed source-object frame cannot be inverted.
      ValueError: when sim's world count differs from the renderer's, for a seed outside the
        32-bit range (it would wrap: two seeds, one image), an `active` array of another dtype,
        shape or device, or for an error the previous frame's validation found
        (`worlds/validator.py`).
      TypeError: for an `active` that is not a Warp array.
      RuntimeError: after `close`.
    """
    self._check_open("render")
    seed_array = self._seed_array(seed)
    self._check_sim(sim)
    if sim is not None:
      self._last_sim = sim
    self._use_active(active)
    graphs = self._graphs
    capturing = device_caps(self.device).capturing()
    if not capturing:
      if self._baked.needs_dynamic_shared_reset():
        self._changed()
      elif self._baked.needs_reset_check(has_per_world_gi=self._has_per_world_gi) and self._baked.check_reset_overflow(
        self._frame(sim), self.device
      ):
        self._changed()
    if graphs is None or capturing:
      self.eager_frame(sim, seed_array, polled=False)
    else:
      graphs.render(self, sim, seed_array)
    if not capturing:
      self._renders += 1  # a recorded frame counts at its replays (`graph.RenderGraph.launch`)
    if not self._first_image_checked and not capturing and active is None:
      self._first_image_checked = True
      if self._watch.validator.source is None:
        first_image.check(self.outputs, self.nworld)
      else:
        first_image.check(self.outputs, self.nworld, after_read=self.poll_transport)
    return self.outputs

  def profile(
    self,
    sim: S | None = None,
    *,
    seed: int | wp.array[wp.int32, [1]] = 0,
    active: wp.array[wp.int32, [int]] | None = None,
    warmup: int = 0,
    repeats: int = 1,
    attribute: bool = False,
    attribution: profiler.AttributionMode | None = None,
    utilization: bool | None = None,
    ptx: bool = False,
    graph: bool = False,
  ) -> profiler.RenderProfile:
    """Profiles per-pass frame timings, dispatch tier, utilization, feature attribution, VRAM, and
    PTX spills.

    Executes `warmup` unmeasured frames followed by `repeats` measured eager frames, timing each
    pipeline stage via CUDA events on GPU or wall-clock `perf_counter` on CPU. Normal `render()`
    calls incur zero profiling overhead.

    Args:
      sim: simulator state passed to each frame (None for static scenes).
      seed: render seed (int32 or one-element int32 array on the renderer's device).
      active: optional active world id list (as in `render`).
      warmup: number of unmeasured warmup frames (>= 0).
      repeats: number of measured frames averaged into the returned profile (>= 1).
      attribute: shorthand for `attribution="ablation"` (runs a controlled incremental feature
        ablation ladder and restores exact caller settings/outputs afterwards).
      attribution: `"passes"` (zero extra renders, default), `"ablation"`, or `"none"`.
      utilization: when True, collects raw scene & per-pixel utilization counts (`sky`, `opaque`,
        `reflective`, `translucent`, scene caps, lights). Defaults to True when `attribute=True`,
        False otherwise.
      ptx: when True, audits OptiX PTX `.local` stack spills, `vprintf`, `call.uni`, and
        `LaunchParams` struct sizes.
      graph: when True on CUDA, captures and times a CUDA Graph replay to measure host launch
        overhead (`eager_wall_ms - graph_ms`). Gracefully ignored (`None`) on CPU.

    Returns:
      `profiler.RenderProfile` with per-pass timings, launch counts, execution tier & fallback
      reasons, optional pixel utilization telemetry, deduplicated 10-category VRAM breakdown,
      feature attribution, optional PTX audit, `.summary()`, `.to_dict()`, `.to_json()`,
      `.to_chrome_trace()`, and `.diff()`.
    """
    return profiler.profile_renderer(
      self,
      sim,
      seed=seed,
      active=active,
      warmup=warmup,
      repeats=repeats,
      attribute=attribute,
      attribution=attribution,
      utilization=utilization,
      ptx=ptx,
      graph=graph,
    )

  @staticmethod
  def profile_ptx(*, include_disk_cache: bool = True) -> profiler.PtxAudit:
    """Audits loaded/cached OptiX PTX `.local` spills, `vprintf`, `call.uni`, and `LaunchParams`
    constant-memory struct budgets (gracefully reports CPU / unavailable status)."""
    return profiler.profile_ptx(include_disk_cache=include_disk_cache)

  def _replayed(self) -> None:
    """Counts a frame of a `capture` graph's replay (`graph.Replayable`; `camera_info`'s frame
    index)."""
    self._renders += 1

  def _use_active(self, active: wp.array[wp.int32, [int]] | None) -> None:
    """Takes the render's active worlds (`ActiveWorlds.use`): a new list length or skip table
    rebuilds the kernel structs (and graphs); back to every world, the skipped ones restart their
    temporal state and any pending invalid-id flag is drained and checked before detaching."""
    a = self._active
    before = a.skip
    if not a.use(active):
      return
    source = self._tables.source_check
    self._tables.world_skip = a.skip
    self._tables.launch_worlds = source.all_worlds if active is None and source is not None else a.units
    self._watch.validator.set_world_ids(a.invalid if active is not None else None)
    if active is not None and self._exposure_locked:
      self._exposure_locked = False
      self._sync_skip_display()
    if active is not None:
      self._auto_locked = False
    self._changed()
    if active is None:
      bad = 0
      if not device_caps(self.device).capturing():
        bad = int(host_copy(a.invalid)[0])
      a.invalid.zero_()
      if source is None:
        self._reset_worlds(before)
      else:
        self._active_reenable = before
      if bad:
        raise ValueError(
          "render(active=...) ids must be distinct world ids in [0, nworld) or -1 (a hole); "
          "an invalid or repeated id is not rendered meanwhile"
        )

  def _update_active_worlds(self) -> wp.array[bool, [int]] | None:
    if self._active.ids is not None:
      self._active.update()
      return self._active.resumed
    resuming = self._active_reenable
    self._active_reenable = None
    return resuming

  def eager_frame(self, sim: S | None, seed: wp.array[wp.int32, [1]], *, polled: bool) -> None:
    """Enqueues the frame's work (recorded when the device's stream is capturing); `polled`: the
    host checks of `_before_replay` already ran for it (`graph.FrameGraphs`)."""
    if sim is not None:
      self._last_sim = sim
    self._free_camera_static = self._free_camera_epoch == self._last_render_camera_epoch
    backend = self._backend
    # Builds / compiles what the frame needs, after the constructor's background compiles: no
    # launch before them (a launch would wait for its module's load anyway: `module_lock`).
    backend.prepare(self.context())
    if not polled and not device_caps(self.device).capturing():
      self._before_replay(sim)
    resumed = self._update_active_worlds()
    self._device_writes(sim)
    slots = self._scene_slots(sim)
    frame = self._per_world.frame(slots, absent=self._absent, env_lit=self.features.env_lit)
    self._check_source_frames(frame, resumed)
    if resumed is not None:
      self._reset_worlds(resumed)
    self._pack_lights(frame)
    look = {name: self._per_world.renderer_field(name) for name in transform.PER_WORLD_FIELDS}
    self._tables.grading.prepare(look, worlds=self._tables.launch_worlds)
    self._rig.pose(
      slots.get("camera.pos"),
      slots.get("camera.rot"),
      frame.camera_fovy,
      frame.camera_intrinsics,
      frame.camera_distortion,
      self._tables.launch_worlds,
    )
    history = self._history
    if history is not None:
      self._check_source_history(frame)
      auto = self._imaging.auto if self._imaging is not None else None
      history.begin(
        frame,
        self._rig.pos,
        self._rig.rot,
        taa=self.settings.taa_enabled(),
        svgf=self.settings.svgf_enabled(),
        tsr=self.settings.tsr_enabled(),
        auto_valid=auto.valid if auto is not None else None,
        auto_view=auto.view if auto is not None else None,
        world_skip=self._tables.world_skip,
        cut_dist=self._cut_dist,
        static_cameras=self._static_cameras_for_frame(),
      )
    ctx = self.context()  # after the validation's refits
    backend.refit(ctx, frame)
    ctx = self._bake(ctx, frame)
    backend.launch(ctx, frame, seed)
    self._run_area(ctx, frame, seed)
    self._run_svgf(ctx, frame)
    self._run_decals(frame)
    self._run_imaging(frame, ctx=ctx)
    self._last_render_camera_epoch = self._free_camera_epoch
    self._end_frame(frame)
    self._run_sensor(frame, seed)
    self._run_lut()
    capturing = device_caps(self.device).capturing()
    every = tuning.current().validate_every
    self._watch.end(sim, frame, self.features, every=every, capturing=capturing)

  def _bake(self, ctx: FrameContext[S], frame: Frame) -> FrameContext[S]:
    """The frame's probe work and light grid (`baked.Baked`); the context with the structures
    rebuilt this frame (a replacement makes captured graphs stale)."""
    baked = self._baked.generation
    self._baked.probes(ctx, frame, self._backend)
    self._baked.grid_for(self._baked.current(ctx), frame, self._backend)
    if self._baked.generation == baked:
      return ctx
    self._changed()
    return self.context()

  # Batched GPU ray queries (zero recompile; reuses WavefrontRenderer thin tracer) -----------------

  def _prepare_query_frame(self, call: str, sim: S | None) -> tuple[WavefrontRenderer, FrameContext[S], Frame]:
    """Prepares poses, camera rig, and acceleration structures for a batched ray query without
    recompiling any kernels."""
    self._check_open(call)
    self._check_sim(sim)
    if not device_caps(self.device).capturing():
      self._poll_trace_failures()
    self._backend.prepare(self.context())
    self._device_writes(sim)
    slots = self._scene_slots(sim)
    frame = self._per_world.frame(slots, absent=self._absent, env_lit=self.features.env_lit)
    self._rig.pose(
      slots.get("camera.pos"),
      slots.get("camera.rot"),
      frame.camera_fovy,
      frame.camera_intrinsics,
      frame.camera_distortion,
      self._tables.launch_worlds,
    )
    ctx = self.context(full_res=True)
    self._backend.refit(ctx, frame)
    wf = self._backend.wavefront_renderer(ctx, frame)
    return wf, ctx, frame

  def probe_rays(
    self,
    origins: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    directions: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float],
    *,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    max_dist: float | AnyDeviceArray | np.ndarray | Sequence[float] = queries.DEFAULT_MAX_DIST,
    cull: bool = True,
    sim: S | None = None,
  ) -> queries.RayHits:
    """Traces a batch of arbitrary `(origin, direction)` rays against the current scene using the
    active Wavefront thin tracer (OptiX hardware or Software BVH) with zero recompiles."""
    wf, ctx, frame = self._prepare_query_frame("probe_rays", sim)
    return queries.probe_rays_batched(
      wf,
      ctx,
      frame,
      origins,
      directions,
      world_ids=world_ids,
      max_dist=max_dist,
      cull=cull,
    )

  def pick_pixel(
    self,
    px: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int],
    py: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int],
    *,
    camera: int | str | AnyDeviceArray | np.ndarray | Sequence[int] = 0,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    sim: S | None = None,
  ) -> queries.RayHits:
    """Traces batched primary camera picking rays for pixel coordinates `(px, py)` using the active
    Wavefront thin tracer with zero recompiles."""
    wf, ctx, frame = self._prepare_query_frame("pick_pixel", sim)
    cam_names = tuple(c.mount or "" for c in self.cameras)
    return queries.pick_pixel_batched(
      wf,
      ctx,
      frame,
      px,
      py,
      camera=camera,
      world_ids=world_ids,
      camera_names=cam_names,
    )

  def nearest_owners(  # noqa: PLR0913 (the query's tables and filters)
    self,
    ident: AnyDeviceArray,
    role: AnyDeviceArray,
    rank: AnyDeviceArray,
    *,
    excluded: int = 0,
    required: int | None = None,
    camera: int = 0,
    world: int = 0,
    max_dist: float = queries.DEFAULT_MAX_DIST,
    sim: S | None = None,
  ) -> queries.OwnerHits:
    """Per pixel of camera `camera` in world `world`, the nearest geometry the camera sees, as the
    caller names it: one ray through each pixel centre (no jitter, depth of field or rolling
    shutter), both faces hit, no alpha test, the hidden instances and those unseen by the camera
    (`InstanceFlags` without `PRIMARY_VISIBLE`, or the world's "instance.ray_visibility" without
    `RayVisibility.CAMERA`) passed, the hits beyond `max_dist` from the eye
    ignored. The frame's geometry is refit first; no image is rendered and the sampling state is
    unchanged.

    `ident`, `role`, `rank`: contiguous int32 device arrays, one entry per instance of the scene
    (`GpuScene.ninstance`, active or not), then one per deformable (`flex` id order): the id the
    results report, a role filtered on, and the order of equidistant hits (within the traversal's
    tie window the lower rank wins, then the lower entry). The front pass keeps the geometry with
    `role & excluded == 0`; with `required`, a second pass the geometry with
    `role & required == required` (the mover). Software traversal only.

    Raises:
      ValueError: a table of another length, type, layout or device; a camera or world out of
        range; max_dist not positive and finite; another traversal than the software one.
    """
    if self._backend.name != "software":
      raise ValueError(
        f'nearest_owners runs on the software traversal, this renderer uses "{self._backend.name}": '
        'set performance.traversal="software"'
      )
    wf, ctx, frame = self._prepare_query_frame("nearest_owners", sim)
    return queries.nearest_owners_batched(
      wf,
      ctx,
      frame,
      ident,
      role,
      rank,
      excluded=excluded,
      required=required,
      camera=camera,
      world=world,
      max_dist=max_dist,
    )

  def sample_free_space(
    self,
    centers: AnyDeviceArray | np.ndarray | Sequence[Sequence[float]] | Sequence[float] | None = None,
    *,
    bounds: tuple[Sequence[float], Sequence[float]] | None = None,
    count: int | None = None,
    seed: int = 0,
    world_ids: int | np.integer | AnyDeviceArray | np.ndarray | Sequence[int] | None = None,
    n_directions: int = 26,
    clearance: float | AnyDeviceArray | np.ndarray | Sequence[float] = 0.0,
    max_dist: float = queries.DEFAULT_MAX_DIST,
    sim: S | None = None,
  ) -> queries.FreeSpaceSamples:
    """Evaluates batched robotics free-space clearance and inside-geometry status at candidate 3D
    points using unculled Fibonacci-sphere ray fans with zero recompiles."""
    wf, ctx, frame = self._prepare_query_frame("sample_free_space", sim)
    return queries.sample_free_space_batched(
      wf,
      ctx,
      frame,
      centers,
      bounds=bounds,
      count=count,
      seed=seed,
      world_ids=world_ids,
      n_directions=n_directions,
      clearance=clearance,
      max_dist=max_dist,
    )

  @property
  def free_space(self) -> queries.FreeSpace:
    """Returns a `FreeSpace` sampler bound to this renderer (`r.free_space.sample(...)`)."""
    return queries.FreeSpace(self)

  def _seed_array(self, seed: int | wp.array[wp.int32, [1]]) -> wp.array[wp.int32, [1]]:
    """The seed array of a render: a validated device seed, or the renderer's reusable one-element
    array holding integer `seed`."""
    if isinstance(seed, wp.array):
      if seed.dtype != wp.int32 or seed.shape != (1,) or seed.device != self.device:
        raise ValueError(f"seed must be an int32 array of shape (1,) on {self.device}")
      return seed
    value = arguments.check_int("seed", seed, low=arguments.SEED_MIN, high=arguments.SEED_MAX)
    if value != self._seed_value:
      self._seed.fill_(value)
      self._seed_value = value
    return self._seed

  def _end_frame(self, frame: Frame) -> None:
    """History bookkeeping of the motion output (poses for the next frame, frame index)."""
    if self._history is not None:
      self._history.end(frame, self._rig.pos, self._rig.rot, world_skip=self._tables.world_skip)

  def _decals_active(self) -> bool:
    """Whether projected screen-space decals are currently installed."""
    return self._decals is not None and self._decals.shape[1] > 0

  def _hr_outputs(self, settings: RenderSettings) -> Outputs:
    """Outputs allocated at HR in `self._buffers`. When `aa.scale < 1.0` (TSR upsampling), tracing
    writes internal G-buffers (`hdr`, `depth`, `motion`, `flow_status`) into `self._lr_buffers`, so
    HR `self._buffers` allocates ONLY user-requested outputs (saving ~2.4 GiB dead VRAM at 512w)
    unless an HR effect (`sss`, post-DoF, decals, motion blur) requires HR internal G-buffers."""
    if (
      settings.tsr_enabled()
      and float(settings.aa.scale) < 1.0
      and not self._decals_active()
      and settings.post.sss_strength <= 0.0
      and not (settings.post.dof_aperture > 0.0 and settings.post.dof_mode == "post")
      and settings.sensor.motion_blur <= 0.0
    ):
      return settings.outputs
    return self._written_outputs(settings)

  def _lr_outputs(self, settings: RenderSettings) -> Outputs:
    """Outputs allocated at LR in `self._lr_buffers` when `aa.scale < 1.0`: skips dead LR `rgb`
    and `luminance` buffers when deferred display writes HR display outputs directly (and coverage
    alpha is not needed during LR tracing)."""
    written = self._written_outputs(settings)
    if settings.deferred_display() and (settings.outputs.rgb is None or not settings.outputs.rgb.alpha):
      return dataclasses.replace(written, rgb=None, luminance=None)
    return written

  def _written_outputs(self, settings: RenderSettings) -> Outputs:
    """Outputs written by the render kernels: `settings.written_outputs()` plus internal HDR for
    per-world grading/aberration and linear float32 `hdr`, `position`, and `normal` while
    projected decals are active."""
    out = settings.written_outputs()
    if (
      bool(self.per_world_fields & transform.PER_WORLD_FIELDS.keys())
      and settings.outputs.has_color
      and out.hdr is None
    ):
      out = dataclasses.replace(out, hdr=internal_sqrt_hdr())
    if not self._decals_active():
      return out
    req = settings.outputs
    if req.hdr is not None and (req.hdr.dtype != "float32" or req.hdr.sqrt):
      raise ValueError("decals require a float32 linear outputs.hdr")
    if req.position is not None and req.position.dtype != "float32":
      raise ValueError("decals require a float32 outputs.position")
    if req.normal is not None and req.normal.dtype != "float32":
      raise ValueError("decals require a float32 outputs.normal")
    hdr = FloatOutput() if (out.hdr is None or out.hdr.dtype != "float32" or out.hdr.sqrt) else out.hdr
    pos = FloatOutput() if out.position is None else out.position
    nrm = NormalOutput(frame="shading") if (out.normal is None or out.normal.dtype != "float32") else out.normal
    if hdr == out.hdr and pos == out.position and nrm == out.normal:
      return out
    return dataclasses.replace(out, hdr=hdr, position=pos, normal=nrm)

  def _parse_decals_seq(
    self,
    decals: Sequence[decals_lib.Decal] | Sequence[Sequence[decals_lib.Decal]],
  ) -> tuple[int, int, wp.array[decals_lib.Decal, [int, int]] | None]:
    """Converts a 1D or 2D Python sequence of `Decal` structs into `(m, k, host_2d)`."""
    if len(decals) == 0:
      return 0, 0, None
    first = decals[0]
    if getattr(first, "_cls", None) is decals_lib.Decal:
      items = list(decals)
      if not all(getattr(d, "_cls", None) is decals_lib.Decal for d in items):
        raise TypeError("every entry of decals must be a Decal struct")
      m, k = 1, len(items)
      src = wp.array(items, dtype=decals_lib.Decal, device="cpu").reshape((m, k))
      return m, k, cast("wp.array[decals_lib.Decal, [int, int]]", src)
    seq_rows: list[Sequence[decals_lib.Decal]] = []
    for r in decals:
      if not isinstance(r, Sequence) or isinstance(r, (str, bytes)):
        raise TypeError("decals must be a Decal sequence, (M, K) Decal sequence, ndarray, or Warp array")
      seq_rows.append(r)
    m = len(seq_rows)
    if m not in (1, self.nworld):
      raise ValueError(f"per-world decals must have 1 or nworld ({self.nworld}) rows, got {m}")
    k = len(seq_rows[0])
    if any(len(r) != k for r in seq_rows):
      raise ValueError("every per-world decal row must have the same length")
    if k == 0:
      return 0, 0, None
    flat = [d for r in seq_rows for d in r]
    if not all(getattr(d, "_cls", None) is decals_lib.Decal for d in flat):
      raise TypeError("every entry of decals must be a Decal struct")
    src = wp.array(flat, dtype=decals_lib.Decal, device="cpu").reshape((m, k))
    return m, k, cast("wp.array[decals_lib.Decal, [int, int]]", src)

  def _parse_decals(
    self,
    decals: Sequence[decals_lib.Decal] | Sequence[Sequence[decals_lib.Decal]] | np.ndarray | AnyDeviceArray | None,
  ) -> tuple[int, int, wp.array[decals_lib.Decal, [int, int]] | None]:
    """Validates and normalizes `set_decals` input to `(m, k, src_2d)` (`src_2d is None`: off)."""
    if decals is None:
      return 0, 0, None
    if isinstance(decals, wp.array):
      if not wp.types.types_equal(decals.dtype, decals_lib.Decal):
        raise TypeError(f"decals Warp array must have dtype Decal, got {wp.types.type_repr(decals.dtype)}")
      if decals.ndim not in (1, 2):
        raise ValueError(f"decals array must be 1D or 2D, got {decals.ndim}D")
      arr2 = decals.reshape((1, int(decals.shape[0]))) if decals.ndim == 1 else decals
      m, k = int(arr2.shape[0]), int(arr2.shape[1])
      if m not in (1, self.nworld):
        raise ValueError(f"decals first axis must be 1 or nworld ({self.nworld}), got {m}")
      return (0, 0, None) if k == 0 else (m, k, cast("wp.array[decals_lib.Decal, [int, int]]", arr2))
    if isinstance(decals, np.ndarray):
      if decals.ndim not in (1, 2):
        raise ValueError(f"decals array must be 1D or 2D, got {decals.ndim}D")
      arr2 = decals.reshape(1, decals.shape[0]) if decals.ndim == 1 else decals
      m, k = int(arr2.shape[0]), int(arr2.shape[1])
      if m not in (1, self.nworld):
        raise ValueError(f"decals first axis must be 1 or nworld ({self.nworld}), got {m}")
      if k == 0:
        return 0, 0, None
      src = wp.array(np.ascontiguousarray(arr2), dtype=decals_lib.Decal, device="cpu")
      return m, k, cast("wp.array[decals_lib.Decal, [int, int]]", src)
    if isinstance(decals, Sequence) and not isinstance(decals, (str, bytes)):
      return self._parse_decals_seq(decals)
    raise TypeError(f"decals must be None, a sequence of Decal, ndarray, or Warp array, got {type(decals).__name__}")

  def set_decals(
    self,
    decals: Sequence[decals_lib.Decal] | Sequence[Sequence[decals_lib.Decal]] | np.ndarray | AnyDeviceArray | None,
  ) -> None:
    """Installs, updates, or clears projected OBB screen-space decals (`core/post/decals.py`).

    Zero cost when disabled (`None` or empty). Updating decals with the same `(M, K)` shape while
    active copies in place on the device with zero CUDA-graph invalidation; toggling on/off or
    changing `(M, K)` updates the pass cleanly.

    Args:
      decals: `None` or empty sequence to disable; a 1D sequence / array of `K` `Decal` structs
        (shared across all worlds); or a 2D `(M, K)` sequence / host array / Warp `Decal` array
        with `M in (1, nworld)`.

    Raises:
      RuntimeError: after `close`.
      TypeError, ValueError: for invalid decal inputs or incompatible float16/sqrt output specs.
    """
    self._check_open("set_decals")
    m, k, src = self._parse_decals(decals)
    was_active = self._decals_active()
    old_written = self._written_outputs(self.settings)

    if src is None:
      if self._decal_passes is not None:
        self._decal_passes.clear()
        self._decal_passes = None
      self._decal_batched = None
      self._decal_sensor_sizes = None
      self._decal_conservative = None
      if not was_active:
        return
      self._decals = None
      self._reconfigure_decals(old_written)
      return

    # Validate output compatibility before mutating state.
    req = self.settings.outputs
    if req.hdr is not None and (req.hdr.dtype != "float32" or req.hdr.sqrt):
      raise ValueError("decals require a float32 linear outputs.hdr")
    if req.position is not None and req.position.dtype != "float32":
      raise ValueError("decals require a float32 outputs.position")
    if req.normal is not None and req.normal.dtype != "float32":
      raise ValueError("decals require a float32 outputs.normal")

    ncam = len(self._rig.sizes)
    uniform_cams = ncam >= 2 and all(sz == self._rig.sizes[0] for sz in self._rig.sizes)
    if uniform_cams:
      if self._decal_batched is None:
        w0, h0 = self._rig.sizes[0]
        self._decal_batched = decals_lib.DecalPass(self.device, self.nworld * ncam, w0, h0)
      ss_list: list[tuple[float, float]] = []
      cons_list: list[int] = []
      for spec, sz in zip(self._rig.specs, self._rig.sizes, strict=True):
        _, cs = conformed(spec, sz)
        ss_list.append((float(cs[0]), float(cs[1])))
        cons_list.append(
          1
          if (
            spec.projection != "perspective"
            or spec.distortion is not None
            or "camera.distortion" in self.per_world_fields
            or self._rig.rays is not None
          )
          else 0
        )
      self._decal_sensor_sizes = wp.array(ss_list, dtype=wp.vec2, device=self.device)
      self._decal_conservative = wp.array(cons_list, dtype=int, device=self.device)
    elif not self._decal_passes:
      self._decal_passes = [decals_lib.DecalPass(self.device, self.nworld, w, h) for w, h in self._rig.sizes]

    shape_changed = self._decals is None or tuple(self._decals.shape) != (m, k)
    if shape_changed:
      self._decals = wp.empty((m, k), dtype=decals_lib.Decal, device=self.device)
    assert self._decals is not None
    wp.copy(self._decals, src)

    if not was_active:
      self._reconfigure_decals(old_written)
    elif shape_changed:
      self._changed()

  def _reconfigure_decals(self, old_written: Outputs) -> None:
    """Rebuilds output buffers (if needed) and reconfigures imaging/backend when decals toggle."""
    new_written = self._hr_outputs(self.settings)
    if new_written != old_written:
      on = Buffers.bindable(new_written)
      self._buffers = self._new_buffers(new_written, {k: a for k, a in self._buffers.bound.items() if k in on})
    self._configure()

  def _run_decals(self, frame: Frame) -> None:
    """Projects active OBB decals onto linear HDR (and optional roughness) before display."""
    decals = self._decals
    passes = self._decal_passes
    batched = self._decal_batched
    if decals is None or (passes is None and batched is None) or decals.shape[1] <= 0:
      return
    hdr_flat = self._buffers.flat.get("hdr")
    pos_flat = self._buffers.flat.get("position")
    nrm_flat = self._buffers.flat.get("normal")
    if hdr_flat is None or pos_flat is None or nrm_flat is None:
      return
    if hdr_flat.dtype != wp.vec3 or pos_flat.dtype != wp.vec3 or nrm_flat.dtype != wp.vec3:
      return
    rgh_flat = self._buffers.flat.get("roughness")
    rgh_ok = rgh_flat is not None and rgh_flat.dtype == wp.float32
    hdr_v = cast("wp.array[wp.vec3, [int, int]]", hdr_flat)
    pos_v = cast("wp.array[wp.vec3, [int, int]]", pos_flat)
    nrm_v = cast("wp.array[wp.vec3, [int, int]]", nrm_flat)
    rgh_v = cast("wp.array[float, [int, int]]", rgh_flat) if rgh_ok and rgh_flat is not None else None
    if (
      batched is not None
      and self._decal_sensor_sizes is not None
      and self._decal_conservative is not None
    ):
      batched.apply_batched_flat(
        decals,
        cam_pos=self._rig.pos,
        cam_rot=self._rig.rot,
        cam_fovy_deg=frame.camera_fovy,
        lens=self._rig.lens,
        sensor_sizes=self._decal_sensor_sizes,
        conservative_flags=self._decal_conservative,
        ncam=len(self._rig.sizes),
        position=pos_v,
        normal=nrm_v,
        color_buf=hdr_v,
        roughness_buf=rgh_v,
        cam_intrinsics=frame.camera_intrinsics,
        world_skip=self._active.skip,
        worlds=self._tables.launch_worlds,
      )
      return
    assert passes is not None
    for cam, (spec, (width, height), adr, dpass) in enumerate(
      zip(self._rig.specs, self._rig.sizes, self._rig.adr, passes, strict=True)
    ):
      if (self._rig.wants[cam] & kernel_structs.WANT_RGB) == 0:
        continue
      hdr_3d = camera_view(hdr_v, adr=adr, width=width, height=height)[:, 0]
      pos_3d = camera_view(pos_v, adr=adr, width=width, height=height)[:, 0]
      nrm_3d = camera_view(nrm_v, adr=adr, width=width, height=height)[:, 0]
      rgh_3d = camera_view(rgh_v, adr=adr, width=width, height=height)[:, 0] if rgh_v is not None else None
      _, conformed_sensor = conformed(spec, (width, height))
      conservative_full = (
        spec.projection != "perspective"
        or spec.distortion is not None
        or "camera.distortion" in self.per_world_fields
        or self._rig.rays is not None
      )
      dpass.apply(
        decals,
        cam_pos=self._rig.pos[:, cam],
        cam_rot=self._rig.rot[:, cam],
        cam_fovy_deg=frame.camera_fovy[:, cam],
        position=pos_3d,
        normal=nrm_3d,
        color_buf=hdr_3d,
        roughness_buf=rgh_3d,
        cam_intrinsics=frame.camera_intrinsics[:, cam],
        sensor_size=conformed_sensor,
        conservative_full=conservative_full,
        world_skip=self._active.skip,
        worlds=self._tables.launch_worlds,
      )

  def _run_area(self, ctx: FrameContext[S], frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """The soft area shadows' pass over the frame's HDR image of render seed `seed`
    (`shade/shadows/area.py`; none when off)."""
    area = self._area
    if area is None:
      return
    out = self._trace_buffers().struct(ctx.output_tables())
    casters = self.settings.shadows.max_casters or 0
    area.run(self.settings.area_rays(), casters, functools.partial(self._backend.area_shadows, ctx, frame), out, seed)

  def _can_fuse_svgf_display(self) -> bool:
    """K004: whether final SVGF a-trous pass can fuse exposure + tone-map + `write_display`
    directly into `out.rgb` (skipping `out.hdr` write+read and `deferred_display`)."""
    s = self.settings
    im = self._imaging
    return (
      im is not None
      and self._svgf is not None
      and s.svgf_enabled()
      and s.post.svgf_passes >= 2
      and not s.tsr_enabled()
      and not s.taa_enabled()
      and s.outputs.hdr is None
      and (s.outputs.rgb is not None or s.outputs.luminance is not None)
      and s.contact_ao() <= 0.0
      and s.post.bloom_strength <= 0.0
      and s.post.sss_strength <= 0.0
      and not (s.post.dof_aperture > 0.0 and s.post.dof_mode == "post")
      and s.sensor.aberration <= 0.0
      and "sensor.aberration" not in self.per_world_fields
      and not self._decals_active()
      and (self._sensor is None or not self._sensor.pixel_color_on)
      and (self._lut is None or not self._lut.enabled)
      and (not s.auto_exposure() or (self._auto_locked and self._auto_skip_eligible()))
    )

  def _run_svgf(self, ctx: FrameContext[S], frame: Frame) -> None:
    """The batched SVGF temporal-spatial denoiser (`core/post/denoise/svgf.py`)."""
    self._svgf_displayed = False
    svgf = self._svgf
    if svgf is None or self._history is None:
      return
    out = self._trace_buffers().struct(ctx.output_tables())
    cams = ctx.camera_struct(frame)
    display = None
    if self._can_fuse_svgf_display():
      im = self._imaging
      assert im is not None
      env = frame_structs.environment(ctx, frame)
      auto_scale = im.auto.scale if im.auto is not None else im.ones
      graded_flag = int(
        self.settings.grading.enabled or bool(self.per_world_fields & transform.PER_WORLD_FIELDS.keys())
      )
      display = (env, frame.exposure, auto_scale, graded_flag)
      self._svgf_displayed = True
    svgf.run(
      out,
      self._history.struct,
      cams,
      passes=self.settings.post.svgf_passes,
      alpha=self.settings.post.svgf_alpha,
      display=display,
    )

  def _run_taa(
    self,
    ctx: FrameContext[S],
    frame: Frame,
    *,
    write_back: bool = True,
    ao: tuple[float, contact.Proxies] | None = None,
  ) -> deferred.Source | None:
    """The 1-spp TAA pass on linear HDR (`core/post/aa/taa.py`) with optional pre-TAA contact AO.
    When `write_back=False`, returns an `HDR_TAA_SQRT16` `Source` pointing directly at `taa.history`
    so deferred display and bloom read resolved HDR without a full-frame `taa_write_back` copy."""
    taa = self._taa
    if taa is None or self._history is None:
      return None
    if ao is not None and self._imaging is not None:
      contact.bin_proxies(ao[1], self._rig.lens, self._imaging._sizes, self.device)  # noqa: SLF001
    out = self._buffers.struct(ctx.output_tables())
    auto_scale = self._imaging.auto.scale if self._imaging is not None and self._imaging.auto is not None else None
    taa.run(
      out,
      self._history.struct,
      frame.exposure,
      self._rig.lens,
      auto_scale=auto_scale,
      worlds=self._tables.launch_worlds,
      write_back=write_back,
      ao=ao,
    )
    if write_back or self._imaging is None:
      return None
    return deferred.source(
      kind=deferred.exposure_source.HDR_TAA_SQRT16,
      flat=None,
      exposure=frame.exposure,
      lens_table=self._rig.lens,
      worlds=self._tables.launch_worlds,
      world_skip=self._tables.world_skip,
      placeholders=self._imaging.placeholders,
      taa_history=taa.history,
      taa_frame=self._history.struct.frame,
    )

  def _run_tsr(
    self,
    lr_out: kernel_structs.OutputArrays,
    hr_out: kernel_structs.OutputArrays,
    frame: Frame,
    *,
    ao: tuple[float, contact.Proxies] | None = None,
    write_hr_hdr: bool = False,
  ) -> deferred.Source | None:
    """Runs optional pre-TSR jitter-matched contact AO on LR HDR followed by `Tsr.run(...)`,
    returning an HR `HDR_TAA_SQRT16` `Source` pointing directly at `tsr.history`."""
    tsr = self._tsr
    im = self._imaging
    if tsr is None or self._history is None or im is None:
      return None
    trace_rig = self._trace_rig()
    tmp = self._history.struct
    auto_scale = im.auto.scale if im.auto is not None else im.ones
    nunit = self._tables.launch_worlds.shape[0] or self.nworld
    if ao is not None:
      sizes_wp = self._lr_sizes_wp if self._lr_sizes_wp is not None else im._sizes  # noqa: SLF001
      contact.bin_proxies(ao[1], trace_rig.lens, sizes_wp, self.device)
      contact.apply_hdr(
        lr_out,
        tmp,
        ao[1],
        trace_rig.lens,
        trace_rig.sizes,
        trace_rig.adr,
        frame.exposure,
        auto_scale,
        ao[0],
        self._tables.launch_worlds,
        nunit,
        self.device,
      )
    tsr.run(
      lr_out,
      tmp,
      frame.exposure,
      trace_rig.lens,
      self._rig.lens,
      hr_out=hr_out,
      auto_scale=auto_scale,
      worlds=self._tables.launch_worlds,
      write_hr_hdr=write_hr_hdr,
    )
    return deferred.source(
      kind=deferred.exposure_source.HDR_TAA_SQRT16,
      flat=None,
      exposure=frame.exposure,
      lens_table=self._rig.lens,
      worlds=self._tables.launch_worlds,
      world_skip=self._tables.world_skip,
      placeholders=im.placeholders,
      taa_history=tsr.history,
      taa_frame=tmp.frame,
    )

  def _run_tsr_display(
    self,
    lr_out: kernel_structs.OutputArrays,
    hr_out: kernel_structs.OutputArrays,
    frame: Frame,
    env: kernel_structs.EnvironmentArrays,
    lut_table: wp.array[wp.vec3, [int, int]],
    lut_indices: wp.array[int, [int]],
    lut_params: wp.array[lut_lib.Lut3DParams, [1]],
    graded_flag: int,
    *,
    ao: tuple[float, contact.Proxies] | None = None,
    write_hr_hdr: bool = False,
  ) -> None:
    """Runs optional pre-TSR Contact AO + 32-world L2-chunked `Tsr.run(..., display=...)`, fusing
    grading/tonemap/LUT/display directly into `tsr_resolve_hr_display` (`-1.35 ms`)."""
    tsr = self._tsr
    im = self._imaging
    if tsr is None or self._history is None or im is None:
      return
    trace_rig = self._trace_rig()
    tmp = self._history.struct
    auto_scale = im.auto.scale if im.auto is not None else im.ones
    nunit = self._tables.launch_worlds.shape[0] or self.nworld
    if ao is not None:
      sizes_wp = self._lr_sizes_wp if self._lr_sizes_wp is not None else im._sizes  # noqa: SLF001
      contact.bin_proxies(ao[1], trace_rig.lens, sizes_wp, self.device)
      contact.apply_hdr(
        lr_out,
        tmp,
        ao[1],
        trace_rig.lens,
        trace_rig.sizes,
        trace_rig.adr,
        frame.exposure,
        auto_scale,
        ao[0],
        self._tables.launch_worlds,
        nunit,
        self.device,
      )
    tsr.run(
      lr_out,
      tmp,
      frame.exposure,
      trace_rig.lens,
      self._rig.lens,
      hr_out=hr_out,
      auto_scale=auto_scale,
      worlds=self._tables.launch_worlds,
      write_hr_hdr=write_hr_hdr,
      display=(env, lut_table, lut_indices, lut_params, graded_flag),
    )

  def _sss_mask(self) -> wp.array[wp.uint8, [int, int]] | None:
    """Compact per-pixel uint8 SSS mask written by the active Wavefront backend (None when off)."""
    wf = getattr(self._backend, "_wavefront", None)
    if wf is None:
      optix_r = getattr(self._backend, "optix", None)
      wf = getattr(optix_r, "wavefront", None) if optix_r is not None else None
    return wf.sss_mask if wf is not None else None

  def _inline_locked_auto_eligible(self) -> bool:
    """Whether locked auto-exposure is the sole reason for deferred display, allowing locked
    frames to bypass internal HDR writes, `AutoExposure`, and `deferred_display` via
    `Params.skip_display = 2` (disabled when `_history` is active so GPU camera cuts can always
    re-meter cleanly without leaving `view_exposure == 0`)."""
    s = self.settings
    return (
      s.auto_exposure()
      and s.exposure.adaptation == "locked"
      and not s.deferred_without_auto()
      and not self._capture_disable_exposure_lock
      and self._history is None
      and s.outputs.hdr is None
      and not bool(self.per_world_fields & transform.PER_WORLD_FIELDS.keys())
      and not self._decals_active()
      and (self._sensor is None or not self._sensor.color_on)
      and (self._lut is None or not self._lut.enabled)
      and self._active.ids is None
      and self._imaging is not None
      and self._imaging.auto is not None
    )

  def _auto_skip_eligible(self) -> bool:
    """K065: whether steady-state locked `AutoExposure` meter+solve launches can be skipped safely
    (zero host syncs; allows static mounted cameras and static `mount=None` free cameras whose
    pose, scene, and lights are unchanged)."""
    s = self.settings
    if not (
      s.auto_exposure()
      and s.exposure.adaptation == "locked"
      and not self._capture_disable_exposure_lock
      and self._frame_static_poses
      and not bool(self.per_world_fields & {"camera.fovy", "camera.pos", "camera.rot", "exposure", "exposure.ev100"})
      and self._active.ids is None
      and not self._capture_reset_seen
      and self._imaging is not None
      and self._imaging.auto is not None
    ):
      return False
    if not self._has_free_cameras:
      return True
    return self._free_camera_static and self._frame_static_lights and not self._per_world_lights_or_env

  def _unlocked_skip_display(self) -> int:
    """The `Params.skip_display` value when display is not inlined via locked auto-exposure."""
    return int(self._deferred_active())

  def _sync_skip_display(self) -> None:
    """Keeps `Params.skip_display` in sync with `self._exposure_locked`."""
    want = 2 if self._exposure_locked else self._unlocked_skip_display()
    if self._params.skip_display != want:
      self._params.skip_display = want

  def _all_rgb_views_locked(self, auto: AutoExposure) -> bool:
    """Whether every camera writing RGB has metered and locked across all worlds (`valid == 1`;
    `valid == 2` is an empty/black fallback that must keep metering on subsequent frames)."""
    rgb_cams = [c for c, w in enumerate(self._rig.wants) if w & kernel_structs.WANT_RGB]
    if not rgb_cams:
      return False
    return bool((host_copy(auto.valid)[:, rgb_cams] == 1).all())

  def _sync_exposure_lock(self) -> None:
    """Drops locked auto-exposure fast paths if `AutoExposure.reset` ran directly."""
    im = self._imaging
    if self._exposure_locked and (im is None or im.auto is None or im.auto.generation != self._exposure_locked_gen):
      self._exposure_locked = False
      self._sync_skip_display()
      self._changed()
    if self._auto_locked and (im is None or im.auto is None or im.auto.generation != self._auto_locked_gen):
      self._auto_locked = False
      self._changed()

  def _cached_imaging_env(self, ctx: FrameContext[S], frame: Frame) -> kernel_structs.EnvironmentArrays:
    """Caches `frame_structs.environment(ctx, frame)` across unchanged frames in `_run_imaging`."""
    key: tuple[object, ...] = (
      ctx.generation,
      ctx.scene.texture_version,
      id(frame.exposure),
      id(frame.ambient),
      id(frame.env_id),
      id(frame.env_intensity),
      id(frame.env_yaw),
      id(frame.fog_color),
      id(frame.fog_range),
      id(ctx.tables.grading.look),
      id(ctx.view_exposure),
      id(ctx.gi),
      id(ctx.background),
    )
    cached = self._imaging_env_cache
    if cached is not None and cached[0] == key:
      return cached[1]
    env = frame_structs.environment(ctx, frame)
    self._imaging_env_cache = (key, env)
    return env

  def _cached_imaging_source(
    self,
    *,
    meter: bool,
    kind: int,
    buffers: Buffers,
    frame: Frame,
    lens_table: wp.array[kernel_structs.Lens, [int]],
    placeholders: deferred.Placeholders,
  ) -> deferred.Source:
    """Caches `deferred.source(...)` across unchanged frames in `_run_imaging`."""
    hdr_arr = buffers.flat.get("hdr")
    key: tuple[object, ...] = (
      kind,
      id(hdr_arr),
      id(frame.exposure),
      id(lens_table),
      id(self._tables.launch_worlds),
      id(self._tables.world_skip),
      id(placeholders),
    )
    cached = self._imaging_meter_src_cache if meter else self._imaging_src_cache
    if cached is not None and cached[0] == key:
      return cached[1]
    src = deferred.source(
      kind=kind,
      flat=buffers.flat,
      exposure=frame.exposure,
      lens_table=lens_table,
      worlds=self._tables.launch_worlds,
      world_skip=self._tables.world_skip,
      placeholders=placeholders,
    )
    if meter:
      self._imaging_meter_src_cache = (key, src)
    else:
      self._imaging_src_cache = (key, src)
    return src

  def _run_imaging(self, frame: Frame, *, ctx: FrameContext[S] | None = None) -> None:  # noqa: PLR0915 (deferred imaging orchestrator)
    """The deferred display over the frame's HDR image (`core/post/display/deferred.py`; none
    when off). When locked auto-exposure is the sole deferred stage, frame 0 meters and locks
    then flips `Params.skip_display = 2` so later frames write display RGB inline with zero
    internal HDR writes and zero deferred/auto-exposure launches."""
    im = self._imaging
    if im is None or self._exposure_locked or self._svgf_displayed:
      self._handoff = None
      self._lut_fused = False
      return
    sensor_pixel_on = self._sensor is not None and self._sensor.pixel_color_on
    sensor_handles_lut = (
      sensor_pixel_on
      and self._lut is not None
      and self._lut.enabled
      and self._lut.input_space == "log_hdr"
    )
    fuse_lut = self._lut is not None and self._lut.enabled and not sensor_pixel_on
    self._lut_fused = fuse_lut
    hr_buffers = self._buffers
    trace_buffers = self._trace_buffers()
    trace_rig = self._trace_rig()
    if ctx is None:
      ctx = self.context()
    out_tables = ctx.output_tables()
    hr_out = hr_buffers.struct(out_tables)
    lr_out = hr_out if trace_buffers is hr_buffers else trace_buffers.struct(out_tables)
    kind = deferred.source_kind(hr_buffers.layout)
    src = self._cached_imaging_source(
      meter=False,
      kind=kind,
      buffers=hr_buffers,
      frame=frame,
      lens_table=self._rig.lens,
      placeholders=im.placeholders,
    )
    if trace_buffers is hr_buffers:
      meter_src: deferred.Source | None = None
      meter_sizes: list[tuple[int, int]] | None = None
    else:
      meter_src = self._cached_imaging_source(
        meter=True,
        kind=deferred.source_kind(trace_buffers.layout),
        buffers=trace_buffers,
        frame=frame,
        lens_table=trace_rig.lens,
        placeholders=im.placeholders,
      )
      meter_sizes = trace_rig.sizes
    env = self._cached_imaging_env(ctx, frame)
    depth_flat = hr_buffers.flat.get("depth")
    seg_flat = hr_buffers.flat.get("seg")
    depth_f32 = depth_flat if depth_flat is not None and depth_flat.dtype == wp.float32 else None
    seg_i32 = seg_flat if seg_flat is not None and seg_flat.dtype == wp.int32 else None
    ao = self._contact_ao(frame)
    s = self.settings
    need_taa_wb = (
      s.outputs.hdr is not None
      or s.post.sss_strength > 0.0
      or (s.post.dof_aperture > 0.0 and s.post.dof_mode == "post")
      or sensor_pixel_on
    )
    can_fuse_taa = deferred.can_fuse_taa(
      s,
      has_taa=self._taa is not None,
      has_history=self._history is not None,
      sensor_pixel_on=sensor_pixel_on,
      per_world_aberration="sensor.aberration" in self.per_world_fields,
    )
    can_fuse_tsr = deferred.can_fuse_tsr(
      s,
      has_tsr=self._tsr is not None,
      has_history=self._history is not None,
      sensor_pixel_on=sensor_pixel_on,
      per_world_aberration="sensor.aberration" in self.per_world_fields,
    )
    pre_display: Callable[[], deferred.Source | None] | None = None
    pre_display_applied_ao = False
    fused_taa: tuple[taa_lib.Taa, history_lib.Temporal] | None = None
    fused_tsr: (
      Callable[
        [
          kernel_structs.EnvironmentArrays,
          wp.array[wp.vec3, [int, int]],
          wp.array[int, [int]],
          wp.array[lut_lib.Lut3DParams, [1]],
          int,
        ],
        None,
      ]
      | None
    ) = None
    if self._tsr is not None and self._history is not None:
      if can_fuse_tsr:
        fused_tsr = functools.partial(
          self._run_tsr_display, lr_out, hr_out, frame, ao=ao, write_hr_hdr=(s.outputs.hdr is not None)
        )
      else:
        pre_display = functools.partial(
          self._run_tsr, lr_out, hr_out, frame, ao=ao, write_hr_hdr=(s.outputs.hdr is not None)
        )
      pre_display_applied_ao = ao is not None
    elif can_fuse_taa and self._taa is not None and self._history is not None:
      fused_taa = (self._taa, self._history.struct)
    elif self._taa is not None:
      pre_display = functools.partial(self._run_taa, ctx, frame, write_back=need_taa_wb, ao=ao)
      pre_display_applied_ao = ao is not None
    has_grading_pw = bool(self.per_world_fields & (transform.PER_WORLD_FIELDS.keys() - {"sensor.aberration"}))
    skip_auto = self._auto_locked and self._auto_skip_eligible()
    self._handoff = im.run(
      src,
      kind,
      env,
      hr_out,
      frame.camera_fovy,
      ao,
      intrinsics=frame.camera_intrinsics,
      depth=depth_f32,
      seg=seg_i32,
      sss_mask=self._sss_mask(),
      pre_display=pre_display,
      pre_display_applied_ao=pre_display_applied_ao,
      fused_taa=fused_taa,
      fused_tsr=fused_tsr,
      lut=self._lut if fuse_lut else None,
      handoff_lut=self._lut if sensor_handles_lut else None,
      force_graded=has_grading_pw,
      meter_src=meter_src,
      meter_sizes=meter_sizes,
      skip_auto=skip_auto,
    )
    capturing = device_caps(self.device).capturing()
    can_relock = self._exposure_reset_unlocks < 2
    if (
      im.auto is not None
      and not capturing
      and not self._capture_reset_seen
      and can_relock
      and self._inline_locked_auto_eligible()
      and self._all_rgb_views_locked(im.auto)
    ):
      self._exposure_locked = True
      self._exposure_locked_gen = im.auto.generation
      self._sync_skip_display()
      self._changed()
    elif (
      im.auto is not None
      and not capturing
      and not self._auto_locked
      and can_relock
      and self._auto_skip_eligible()
      and self._all_rgb_views_locked(im.auto)
    ):
      self._auto_locked = True
      self._auto_locked_gen = im.auto.generation
      self._changed()

  def _contact_ao(self, frame: Frame) -> tuple[float, contact.Proxies] | None:
    """The contact AO's (strength, the frame's proxies in each camera's view) (`core/shade/ao/
    contact.py`; None off: no host work, no launch)."""
    strength, proxies = self.settings.contact_ao(), self._proxies
    if strength <= 0.0 or proxies is None or not proxies.count:
      return None
    return float(strength), proxies.gather(frame, self._rig.pos, self._rig.rot)

  def _run_sensor(self, frame: Frame, seed: wp.array[wp.int32, [1]]) -> None:
    """The sensor pass over the frame's final outputs (`core/post/sensor/effects.py`; none when
    off)."""
    sn = self._sensor
    if sn is None:
      return
    ctx = self.context(full_res=True)
    sn.run(
      self._buffers.struct(ctx.output_tables()),
      ctx.camera_struct(frame),
      seed=seed,
      motion=self._buffers.motion,
      world={name: self._per_world.renderer_field(name) for name in sensor_pass.PER_WORLD_FIELDS},
      skip=self._tables.world_skip,
      handoff=self._handoff,
      exposure=frame.exposure,
    )
    if sn.lut_fused:
      self._lut_fused = True

  def _run_lut(self) -> None:
    """Applies the post-display tetrahedral 3D LUT pass in place on display outputs (skipped when
    already fused into `deferred_display`)."""
    if self._lut_fused:
      return
    lut = self._lut
    if lut is None or not lut.enabled:
      return
    if self.settings.outputs.rgb is None and self.settings.outputs.luminance is None:
      return
    ctx = self.context(full_res=True)
    lut.run(self._buffers.struct(ctx.output_tables()), self._rig.lens, self._tables.launch_worlds)

  # Graphs ----------------------------------------------------------------------------------------

  def _graph_arrays_extra(self, out: dict[str, AnyDeviceArray]) -> None:
    """Populates non-slot renderer/scene arrays tracked by captured CUDA graphs."""
    out["scene.texture_array"] = self.scene.texture_array
    out["scene.tex_size"] = self.scene.tex_size
    out["scene.tex_layout"] = self.scene.tex_layout
    if self._tables.surface_ext is not None:
      out["material.surface_ext"] = self._tables.surface_ext
    if self._active.ids is not None:
      out["render.active"] = self._active.ids
    if self._lut is not None and self._lut.enabled and self._lut.table is not None:
      out["grading.lut_table"] = self._lut.table
      out["grading.lut_params"] = self._lut.params
      out["grading.lut_indices"] = self._lut.world_indices
    if self._decals_active() and self._decals is not None:
      out["post.decals"] = self._decals

  def _sim_graph_arrays_match(
    self,
    prev: dict[str, AnyDeviceArray],
    slots: Slots,
    sources: Mapping[str, AnyDeviceArray],
  ) -> bool:
    """Whether `prev` holds the exact same array objects as `(slots, sources)` and extras."""
    if (
      prev.get("scene.texture_array") is not self.scene.texture_array
      or prev.get("scene.tex_size") is not self.scene.tex_size
      or prev.get("scene.tex_layout") is not self.scene.tex_layout
      or prev.get("material.surface_ext") is not self._tables.surface_ext
      or prev.get("render.active") is not self._active.ids
    ):
      return False
    n_expected = 3 + (self._tables.surface_ext is not None) + (self._active.ids is not None)
    if self._lut is not None and self._lut.enabled and self._lut.table is not None:
      if (
        prev.get("grading.lut_table") is not self._lut.table
        or prev.get("grading.lut_params") is not self._lut.params
        or prev.get("grading.lut_indices") is not self._lut.world_indices
      ):
        return False
      n_expected += 3
    if self._decals_active() and self._decals is not None:
      if prev.get("post.decals") is not self._decals:
        return False
      n_expected += 1
    for name in SLOTS:
      if name in sources:
        continue
      a = bind.slot(slots, name)
      if a is not None:
        if prev.get(name) is not a:
          return False
        n_expected += 1
    for name, a in sources.items():
      if prev.get(name) is not a:
        return False
      n_expected += 1
    return len(prev) == n_expected

  def _graph_arrays(self, sim: S | None) -> dict[str, AnyDeviceArray]:
    """Slot / binding source name -> array of a call: what a captured graph must find unchanged.

    Reuses the returned dict object per `id(sim)` while every tracked array keeps the same object
    identity so `FrameGraphs._fast` hits in O(1) for MuJoCo, Newton, and Isaac Lab steady states."""
    version = self._graph_version()
    tex_ver = self.scene.texture_version
    if sim is None and self._static_scene_poses and not self.scene.binding.sources(None):
      cached = self._cached_static_arrays
      if (
        cached is not None
        and cached[0] == version
        and cached[1] == tex_ver
        and cached[2].get("scene.texture_array") is self.scene.texture_array
        and cached[2].get("scene.tex_size") is self.scene.tex_size
        and cached[2].get("scene.tex_layout") is self.scene.tex_layout
        and cached[2].get("material.surface_ext") is self._tables.surface_ext
        and cached[2].get("render.active") is self._active.ids
        and cached[2].get("grading.lut_table")
        is (self._lut.table if self._lut is not None and self._lut.enabled else None)
        and cached[2].get("grading.lut_params")
        is (self._lut.params if self._lut is not None and self._lut.enabled and self._lut.table is not None else None)
        and cached[2].get("grading.lut_indices")
        is (
          self._lut.world_indices if self._lut is not None and self._lut.enabled and self._lut.table is not None else None
        )
        and cached[2].get("post.decals") is (self._decals if self._decals_active() else None)
      ):
        return cached[2]
      slots = bind.merged(self._scene_slots(None), self._per_world.overrides)
      out = {name: a for name in SLOTS if (a := bind.slot(slots, name)) is not None}
      self._graph_arrays_extra(out)
      self._cached_static_arrays = (version, tex_ver, out)
      return out
    slots = bind.merged(self._scene_slots(sim), self._per_world.overrides)
    sources = self.scene.binding.sources(sim)
    sim_key = id(sim)
    sim_cached = self._cached_sim_arrays.get(sim_key)
    if (
      sim_cached is not None
      and sim_cached[0] == version
      and sim_cached[1] == tex_ver
      and self._sim_graph_arrays_match(sim_cached[2], slots, sources)
    ):
      return sim_cached[2]
    out = {name: a for name in SLOTS if (a := bind.slot(slots, name)) is not None}
    out.update(sources)
    self._graph_arrays_extra(out)
    if len(self._cached_sim_arrays) >= _SIM_ARRAYS_CAP and sim_key not in self._cached_sim_arrays:
      self._cached_sim_arrays.pop(next(iter(self._cached_sim_arrays)))
    self._cached_sim_arrays[sim_key] = (version, tex_ver, out)
    return out

  def _before_replay(self, sim: S | None) -> None:
    """Polls prior device work and stages host inputs before a graph replay."""
    self._poll_trace_failures()
    source = self._watch.validator.source
    if source is not None:
      source.submission_stream()
    self._sync_exposure_lock()
    self._poll_validation(sim)
    self.scene.binding.stage(sim)
    if sim is not None:
      self._last_sim = sim
    if self._baked.overflowed():
      self._changed()

  def capture(
    self,
    step: Callable[[], None] | None = None,
    sim: S | None = None,
    *,
    seed: int | wp.array[wp.int32, [1]] = 0,
    active: wp.array[wp.int32, [int]] | None = None,
    after: Callable[[], None] | None = None,
    arrays: graph.ArraySource | None = None,
  ) -> graph.RenderGraph[S]:
    """Captures `step()` + `render(sim)` + optional `after()` after one eager run.

    `render` alone already replays its own graph (see `render`): capture fuses the caller's
    simulation and policy work into the same graph, one launch per loop step.

    With traversal="optix" the graph is cut around the OptiX calls, which stream capture cannot
    record (`core/trace/optix/graph.py`); `step` may render other renderers too.
    A device `seed` is read on every replay; `step` may write it. An integer initializes a
    graph-owned scalar, independent of subsequent eager renders. The default remains fixed 0;
    no hidden random-number advance occurs. `graph.seed` exposes the captured scalar.
    `active` (`render`'s) is read on every replay: `step` or the caller may write its ids in place.

    `after` can consume this iteration's image and write actions for the next simulator step.
    Use the application's shared Warp/Torch CUDA stream and preallocated capture-safe operations.
    `arrays` returns named external arrays used by the callbacks (policy inputs, weights, actions,
    simulator scratch). The graph retains their owners and checks names, addresses, shapes,
    strides, dtype and device on replay. Return current bindings, not a permanently cached map
    after replacing storage. Unlisted external resources remain the caller's responsibility.
    Capture preparation executes work; restore simulation, controls and history before comparing
    eager and replayed trajectories. The graph retains both callback closures until released.

    Raises:
      RuntimeError: on a device without graph capture (CPU), or after `close`.
    """
    self._check_open("capture")
    seed_array = self._seed_array(seed)
    if not isinstance(seed, wp.array):
      seed_array = wp.clone(seed_array)

    def work() -> None:
      """One frame: simulation, current observation, then policy/actions."""
      if step is not None:
        step()
      self.render(sim, seed=seed_array, active=active)
      if after is not None:
        after()

    owners: dict[str, object] | None = None
    recorded: dict[str, graph.Fingerprint] | None = None

    # Keep AutoExposure + deferred display inside captured graphs so `reset_history()` /
    # `reset_worlds()` re-meters on device without flipping `_exposure_locked` (`StaleBinding`),
    # and switch tracked per-world GI into device-gated continuous relighting / dynamic shared
    # updates so in-place `PerWorld` material/light writes never overflow groups during replay.
    self._capture_disable_exposure_lock = True
    pre_changed = False
    if getattr(self, "_exposure_locked", False):
      self._exposure_locked = False
      self._sync_skip_display()
      pre_changed = True
    if getattr(self, "_auto_locked", False):
      self._auto_locked = False
      pre_changed = True
    baked = getattr(self, "_baked", None)
    if baked is not None and self.settings.gi.enabled:
      if baked.prepare_for_capture(
        nworld=self.nworld,
        per_world_fields=self.per_world_fields,
        gi_basis=self.settings.gi.basis,
        source_maps=bool(self._source_gi_fields),
      ):
        pre_changed = True
    if pre_changed:
      self._changed()

    def before_record() -> None:
      """External storage owned and fingerprinted after warmup, before recording can refer to it."""
      nonlocal owners, recorded
      self._poll_trace_failures()
      if self._capture_reset_seen and getattr(self, "_exposure_locked", False):
        self._exposure_locked = False
        self._sync_skip_display()
      if self._capture_reset_seen and getattr(self, "_auto_locked", False):
        self._auto_locked = False
      if arrays is not None:
        owners = dict(arrays())
        recorded = {name: graph.fingerprint(array) for name, array in owners.items()}

    self._in_capture = True
    self._capture_reset_seen = False
    try:
      segments = graph.capture(self.device, work, before_record=before_record)
    finally:
      self._in_capture = False
      self._capture_reset_seen = False
    if arrays is not None and recorded is not None:
      graph.check_arrays(arrays(), recorded, "caller during capture")
    return graph.RenderGraph(self, segments, sim, seed=seed_array, arrays=arrays, work=work, owners=owners)

  def close(self) -> None:
    """Invalidates captured graphs and releases the backend and GPU sub-objects; the renderer
    cannot render afterwards. Idempotent. Reports a previously unraised transport or source-frame
    failure after releasing resources, unless an exception is being handled."""
    self._close(propagating=sys.exc_info()[1] is not None)

  def _close(self, *, propagating: bool) -> None:  # noqa: PLR0915 (every sub-object of the renderer)
    """Drains the last submission and releases its owners even if the submission failed."""
    if self._closed:
      return
    self._closed = True
    failure: TransportError | UnsupportedInputError | None = None
    if self.device.is_cuda:
      wp.synchronize_device(self.device)
    try:
      self._backend.poll_transport()
    except TransportError as e:
      if not e.repeated:
        failure = e
    source = self._watch.validator.source
    if source is not None:
      try:
        source.poll(repeat=False)
      except UnsupportedInputError as e:
        failure = failure or e
    if self._writable is not None:
      self._writable.close()
    self._changed()
    if self._graphs is not None:
      self._graphs.clear()
    try:
      self._backend.close()
    except TransportError as e:
      if not e.repeated:
        failure = failure or e
    self._watch.close()
    self._baked.drop_probes()
    self._baked.drop_grid()
    if self._decal_passes is not None:
      self._decal_passes.clear()
      self._decal_passes = None
    self._decal_batched = None
    self._decal_sensor_sizes = None
    self._decal_conservative = None
    self._decals = None
    self._imaging = None
    self._exposure_locked = False
    self._exposure_locked_gen = -1
    self._auto_locked = False
    self._auto_locked_gen = -1
    self._exposure_reset_unlocks = 0
    self._imaging_env_cache = None
    self._imaging_src_cache = None
    self._imaging_meter_src_cache = None
    self._capture_disable_exposure_lock = False
    self._svgf_displayed = False
    self._reset_id_mask = None
    self._handoff = None
    self._proxies = None
    self._proxies_sizes = None
    self._sensor = None
    self._svgf = None
    self._taa = None
    self._tsr = None
    self._lr_rig = None
    self._lr_buffers = None
    self._lr_sizes_wp = None
    self._last_sim = None
    self._area = None
    self._lut = None
    self._history = None
    self._source_history = None
    self._cached_static_arrays = None
    self._cached_sim_arrays.clear()
    self._closed_semantic_labels = self._tables.semantics.labels if self._tables is not None else ()
    self._buffers = cast("Buffers", None)
    self._per_world = cast("PerWorldTables", None)
    self._tables = cast("RendererTables", None)
    self._rig = cast("CameraRig", None)
    self._software = cast("SoftwareScene", None)
    self._absent = cast("Slots", None)
    self._active = cast("ActiveWorlds", None)
    self._seed = cast("wp.array[wp.int32, [1]]", None)
    if failure is not None and not propagating:
      raise failure
