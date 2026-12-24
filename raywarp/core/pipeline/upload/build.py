"""Host scene (`raywarp.scene.Scene`) -> GpuScene: `upload` (`rw.upload`).

Field mapping (everything the kernels support today; the rest is counted in the scene's
`LoadReport` under `gpu.*`):

* Instances -> the instance tables, index i = host instance i (`rendered`: the VISIBLE ones);
  shapes, meshes and stretches in `meshes.py`. `segment` -> `segment_id`; prim paths ->
  `instance_names`. The poses (rotations; a mesh instance's carries its uniform scale, s R) are
  the scene's one pose store (`GpuScene.init_pose`) and,
  unless the caller passes its own binding (Newton), the binding (`StaticPoses`: nothing moves
  them, so a Renderer shares every instance it is not told to randomise, see
  `core/pipeline/worlds/sharing.py`).
* Materials -> "material.*", textures and the per-instance shading tables (`materials.py`): the
  device values derived from the OpenPBR inputs (`derive.py`).
* Lights -> "light.*" (`lights.py`): the punctual and the area-light representations; emissive
  panels become rect lights here (`scene.lighting.emissive`, active with
  `lighting.emissive_lights`); their poses are (1, nlight) tables. The environment's suns
  (`SceneOptions.env_sun`) are shaded after them, outside the tables (`GpuEnvironment.suns`).
  CAMERA / AMBIENT rows are the headlight (`GpuScene.headlight`) and the constant ambient
  (`GpuEnvironment.ambient`).
* Environments -> environment maps; cameras -> `cameras` (`environment.py`).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import functools
from collections.abc import Callable
from typing import TYPE_CHECKING, overload

import numpy as np
import warp as wp

from raywarp import _native as native
from raywarp._base.types import NO_CAMERA, NO_SHADOW, ShapeType, TexRole, tex_affine, uv_xform
from raywarp.core.pipeline.derive.fields import DeriveInputs
from raywarp.core.pipeline.gpu_scene import generated
from raywarp.core.pipeline.gpu_scene.binding import Binding, InstancePoses, Slots, StaticPoses, merged
from raywarp.core.pipeline.gpu_scene.gpu_scene import (
  Capabilities,
  GpuEnvironment,
  GpuHeadlight,
  GpuScene,
  LayerTables,
  Meshes,
  MeshInstances,
)
from raywarp.core.pipeline.gpu_scene.writable import WritableAsset, WritableSource
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.textures.pool import ONE, Channel
from raywarp.core.pipeline.upload import environment as env_upload
from raywarp.core.pipeline.upload import lights as light_upload
from raywarp.core.pipeline.upload import mesh_lod as mesh_lod_upload
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.pipeline.upload import writable as writable_upload
from raywarp.core.pipeline.upload.capabilities import capabilities, graph_uses
from raywarp.core.pipeline.upload.materials import (
  InstanceMaterials,
  PreparedMaterials,
  graph_arrays,
  instance_materials,
  leaf_optics,
  material_tables,
  material_use,
)
from raywarp.core.pipeline.upload.media import scene_media
from raywarp.core.pipeline.upload.options import DEFAULT_SCENE_OPTIONS, SceneOptions
from raywarp.core.pipeline.upload.reporting import report_mask
from raywarp.core.pipeline.upload.uv_plans import UvPlans, uv_plans
from raywarp.core.pipeline.worlds.source_frames import SourceFrames
from raywarp.core.shade.lights.ies import IesLights
from raywarp.core.shade.lights.portals import HostPortals
from raywarp.scene.lighting import emissive
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.types import Column, InstanceFlags, InstanceKind, LightKind, Rows, TextureId

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray


@overload
def upload(
  scene: Scene, device: wp.DeviceLike = None, *, binding: None = None, options: SceneOptions = ...
) -> GpuScene[None]: ...


@overload
def upload[S](
  scene: Scene, device: wp.DeviceLike = None, *, binding: Binding[S], options: SceneOptions = ...
) -> GpuScene[S]: ...


def upload[S](
  scene: Scene,
  device: wp.DeviceLike = None,
  *,
  binding: Binding[S] | None = None,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
) -> GpuScene[S] | GpuScene[None]:
  """GpuScene of a host scene (see the module docstring), on `device` (default: the current one).

  Field mapping and approximations: the module docstring (counted in `scene.model.report` under
  `gpu.*`). An input the core does not render, active on a material an instance references, stops
  it before any upload work (`scene.model.unsupported`).

  Args:
    scene: the host scene.
    device: Warp device.
    binding: what poses the instances (default: `StaticPoses`, the host scene's poses; the
      Newton adapter passes its `NewtonBinding`).
    options: texture storage, emissive panel lights and the environment sun (`SceneOptions`).

  Raises:
    UnsupportedInputError: for an active input the core does not render
      (`scene.model.unsupported.UNSUPPORTED`, or one a material's graph drives:
      `scene.model.graph_inputs`) on a material an instance references.
  """
  if options.affine_mesh_poses and binding is not None:
    raise ValueError("Affine mesh poses require the host scene's pose binding")
  material_use(scene, _names(scene), scene.instances.material.tolist()).check()
  report = scene.report
  dev = wp.get_device(device)
  writable = writable_upload.writable_rows(scene)
  source = WritableSource(scene=scene, binding=binding, options=options) if writable else None
  if options.fit_emissive:
    with report.timer("gpu.emissive_lights"):
      scene = emissive.add_panel_lights(scene, skip=writable)
  with report.timer("gpu.upload"):
    if binding is None:
      out = _upload(
        scene, report, dev, options=options, binding_of=StaticPoses, scaled=StaticPoses.scaled_poses, allow_merge=True
      )
    else:
      bound = binding
      out = _upload(scene, report, dev, options=options, binding_of=lambda _poses: bound, scaled=bound.scaled_poses)
  out.source = source
  return out


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Shapes:
  """The instances' shapes on the GPU side (`_shapes`).

  Attributes:
    poses: the poses (the one pose store; s R for a scaled mesh instance).
    types: (n,) core ShapeType.
    sizes: (n, 3) core sizes.
    mesh: (n,) core mesh id (-1: none).
    radius: (n,) bound radius.
    meshes: the core meshes.
    instances: how each instance reads its mesh.
    plan: the host-side plan of `instances`.
    uploaded: the meshes' (host, device) tables (`meshes.register_digests`).
  """

  poses: InstancePoses
  types: Column[np.int32]
  sizes: Rows[np.float32, 3]
  mesh: Column[np.int32]
  radius: Column[np.float32]
  meshes: Meshes
  instances: MeshInstances
  plan: mesh_upload.MeshPlan
  uploaded: mesh_upload.Uploaded


def _names(scene: Scene) -> list[str]:
  """Each instance's prim path ("" without one): `GpuScene.instance_names`."""
  inst = scene.instances
  paths = inst.paths.tolist()
  return [paths[p] if 0 <= p < len(paths) else "" for p in np.asarray(inst.prim).tolist()]


def _graph_reads_uv1(scene: Scene) -> bool:
  """Whether a material's node graph reads the meshes' second UV set."""
  return scene.graph is not None and scene.graph.reads_uv(1)


def _instance_stretch(
  scene: Scene, baked: mesh_upload.BakedStretches, assets: tuple[WritableAsset, ...]
) -> np.ndarray | None:
  """(ninstance,) the linear map each instance's mesh copy applies to its source mesh when a
  material graph reads its instance's source object frame (`GraphProgram.reads_source_frame` of
  any material: an instance may be given any; None otherwise): a static copy's
  (`BakedStretches.stretch`) after a writable copy's rest stretch (`WritableCopy.shape` of the copy
  its sub-slot is in, baked first: `writable.bake_stretches`)."""
  graph = scene.graph
  if graph is None or not graph.reads_source_frame():
    return None
  stretch = np.asarray(baked.stretch, np.float64).copy()
  rest = {m: copy.shape for asset in assets for copy in asset.copies for m in copy.rows if m >= 0}
  if rest:
    mesh = np.asarray(scene.instances.mesh, np.int64)
    kind = np.asarray(scene.instances.kind, np.int64)
    for i in np.flatnonzero((kind == int(InstanceKind.MESH)) & np.isin(mesh, list(rest))).tolist():
      stretch[i] = stretch[i] @ rest[int(mesh[i])]
  return np.ascontiguousarray(stretch, np.float32)


def _report_missing_tangents(scene: Scene, report: LoadReport, paths: list[str]) -> None:
  """Records, per material and UV set, the mesh instances whose material's graph reads that set's
  tangents (`GraphProgram.tangent_sets`) where their mesh has none: the Normal Map keeps the
  shading normal there (no other set stands in)."""
  graph = scene.graph
  if graph is None:
    return
  inst, hm = scene.instances, scene.meshes
  mesh = np.asarray(inst.mesh, np.int64)
  material = np.asarray(inst.material, np.int64)
  on_mesh = (np.asarray(inst.kind) == int(InstanceKind.MESH)) & (mesh >= 0)
  names = scene.materials.names.tolist()
  for m in range(min(graph.nmaterial, len(names))):
    for k in sorted(graph.tangent_sets(m)):
      num = np.asarray(hm.tangent_num if k == 0 else hm.tangent1_num)
      lacking = on_mesh & (material == m) & (num[np.where(on_mesh, mesh, 0)] == 0) if len(num) else on_mesh & (material == m)
      report_mask(report.approx, f"graph.normal_map.no_tangents(uv{k})", lacking, example=lambda i, m=m: f"{names[m]}: {paths[i]}")


def _shapes(
  scene: Scene,
  report: LoadReport,
  plans: UvPlans,
  *,
  paths: list[str],
  device: wp.Device,
  xf: mesh_upload.Transforms | None = None,
  assets: tuple[WritableAsset, ...] = (),
  normal_source: Column[np.int64] | None = None,
  affine: bool = False,
) -> _Shapes:
  """Poses, shape types, sizes and meshes after baking stretches and placing writable assets.

  `normal_source` selects each mesh's unstretched normals (None: each mesh supplies its own).
  """
  inst = scene.instances
  if xf is None:
    xf = mesh_upload.split_transforms(inst.xform)
  if affine:
    poses, radius_scale = mesh_upload.affine_poses(scene, xf)
  else:
    poses, radius_scale = mesh_upload.instance_poses(scene, xf), mesh_upload.pose_scales(scene, xf)
  plan = mesh_upload.mesh_plan(scene, plans, report=report)
  sizes = mesh_upload.primitive_sizes(inst.kind, inst.size, xf.stretch, report=report, paths=paths)
  tangent_sets = scene.graph.tangent_sets() if scene.graph is not None else frozenset()
  original_sets = scene.graph.original_base_sets() if scene.graph is not None else frozenset()
  writable = frozenset(m for asset in assets for copy in asset.copies for m in copy.rows)
  meshes, uploaded = mesh_upload.core_meshes(
    scene,
    plan.used,
    second_set=bool(
      (np.any(plans.uv_set == 1) or _graph_reads_uv1(scene)) and np.any(np.asarray(scene.meshes.uv1_num)[plan.used] > 0)
    ),
    report=report,
    device=device,
    writable=bool(assets),
    tangent_sets=tangent_sets,
    original_sets=original_sets,
    writable_rows=writable,
    normal_source=normal_source,
  )
  if assets:
    corners = meshes.corners
    corner_rows = {
      "tangent": len(corners.tangent) if corners is not None else 0,
      "object_normal": len(corners.object_normal) if corners is not None else 0,
      "undisplaced": len(corners.undisplaced) if corners is not None and corners.undisplaced is not None else 0,
    }
    meshes.writable = writable_upload.core_declaration(
      scene, assets, plan.used, second_set=meshes.facetexcoord.shape[0] > meshes.face.shape[0],
      corner_rows=corner_rows, tangent_sets=tangent_sets, original_sets=original_sets,
    )
  _report_missing_tangents(scene, report, paths)
  is_mesh = plan.core >= 0
  radius = np.where(is_mesh, mesh_upload.mesh_radii(scene, plan, radius_scale), sizes.radius)
  types = np.where(is_mesh, int(ShapeType.MESH), sizes.types).astype(np.int32)
  instances = mesh_upload.mesh_instances(scene, plan, plans=plans, report=report, device=device)
  return _Shapes(
    poses=poses,
    types=types,
    sizes=sizes.sizes,
    mesh=plan.core,
    radius=radius.astype(np.float32),
    meshes=meshes,
    instances=instances,
    plan=plan,
    uploaded=uploaded,
  )


def _visible_instances(scene: Scene) -> Column[np.bool_]:
  """(n,) the VISIBLE instances."""
  return (np.asarray(scene.instances.flags, np.int64) & int(InstanceFlags.VISIBLE)) != 0


def _instance_bits(scene: Scene, bits: Column[np.int32]) -> Column[np.int32]:
  """The instances' `GpuScene.instance_twosided` bits: `bits` (two-sided, closed pane),
  `NO_SHADOW` where an instance lacks `InstanceFlags.CAST_SHADOW` (USD
  `primvars:doNotCastShadows`) and `NO_CAMERA` where it lacks `InstanceFlags.PRIMARY_VISIBLE`
  (camera rays pass it)."""
  flags = np.asarray(scene.instances.flags, np.int64)
  free = (flags & int(InstanceFlags.CAST_SHADOW)) == 0
  unseen = (flags & int(InstanceFlags.PRIMARY_VISIBLE)) == 0
  return (np.asarray(bits, np.int32) | np.where(free, NO_SHADOW, 0) | np.where(unseen, NO_CAMERA, 0)).astype(np.int32)


def _row[T: np.generic, D](
  values: Column[T] | np.ndarray[[int, int], np.dtype[T]] | np.ndarray[[int, int, int], np.dtype[T]],
  dtype: type[D],
  shape: tuple[int, ...] = (),
  *,
  device: wp.Device,
) -> wp.array[D, [int, int]]:
  """The (1, n, ...) table of per-row `values` (one row shared by every world), registered with
  its host content digest for zero-D2H bake keys."""
  host = np.ascontiguousarray(np.asarray(values).reshape(1, -1, *shape))
  out = wp.array(host, dtype=dtype, device=device)
  return bake_cache.register_array(out, bake_cache.array_digest(host))


def _tables(
  shapes: _Shapes,
  tables: PreparedMaterials,
  inst: InstanceMaterials,
  *,
  plans: UvPlans,
  device: wp.Device,
) -> Slots:
  """The instance and material slots ("instance.*", "material.*"; core texture ids, -1 none)."""
  row = functools.partial(_row, device=device)
  derived = tables.derived
  m = len(tables.texid)
  tex_host = np.ascontiguousarray(tables.texid.reshape(1, m, tables.texid.shape[1]))
  aff_host = np.ascontiguousarray(tables.tex_affine.reshape(1, m, tables.texid.shape[1], 2, 4))
  return {
    "instance.mesh": row(shapes.mesh, int),
    "instance.material": row(inst.material, int),
    "instance.size": row(shapes.sizes, wp.vec3, (3,)),
    "instance.color": row(inst.rgba, wp.vec4, (4,)),
    "instance.shading": row(inst.shading, int),
    "material.base_color": row(derived.base, wp.vec4, (4,)),
    "material.emission": row(derived.emission, float),
    "material.texture": bake_cache.register_array(
      wp.array(tex_host, dtype=int, device=device), bake_cache.array_digest(tex_host)
    ),
    "material.tex_affine": bake_cache.register_array(
      wp.array(aff_host, dtype=tex_affine, device=device), bake_cache.array_digest(aff_host)
    ),
    "material.tex_variation": row(np.zeros((m, 4), np.float32), wp.vec4, (4,)),
    "material.tex_repeat": row(plans.repeat, wp.vec2, (2,)),
    "material.uv_world": row(plans.world, uv_xform, (2, 3)),
    "material.tex_uniform": row(tables.uniform, bool),
    "material.alpha_cutoff": row(tables.cutoff, float),
    "material.base_diffuse_roughness": (
      row(derived.base_diffuse_roughness, float)
      if np.any(derived.base_diffuse_roughness > 0.0)
      else wp.empty((1, 0), dtype=float, device=device)
    ),
    "material.base_metalness": row(derived.base_metalness, float),
    "material.specular_roughness": row(derived.specular_roughness, float),
    "material.reflectance": row(derived.reflectance, float),
    "material.specular_anisotropy": row(derived.layers.anisotropy, wp.vec2, (2,)),
    "material.fuzz": row(derived.layers.fuzz, wp.vec2, (2,)),
    "material.fuzz_color": row(derived.layers.fuzz_color, wp.vec3, (3,)),
    "material.coat_color": row(derived.layers.coat_color, wp.vec3, (3,)),
    "material.coat_eta": row(derived.layers.coat_ior, float),
  }


def _layer_tables(scene: Scene, tables: PreparedMaterials, shapes: _Shapes, caps: Capabilities) -> LayerTables:
  """The layered lobes' static tables; the meshes' vertex tangents only for anisotropy."""
  layers = tables.derived.layers
  anisotropic = caps.layers.anisotropy or (caps.prepared_materials is not None and caps.prepared_materials.layers.anisotropy)
  return LayerTables(
    coat_darkening=layers.coat_darkening,
    wrap=layers.wrap,
    wrap_tint=layers.wrap_tint,
    flags=tables.layer_flags,
    mesh_tangent=mesh_upload.vertex_tangents(scene, shapes.plan) if anisotropic else None,
  )


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _SceneLights:
  """The lights of a host scene on the GPU side, and its environment (`_scene_lights`).

  Attributes:
    environment: the environment maps and the constant ambient.
    headlight: the camera headlight.
    nlight: the lights shaded: the emitters (the tables' columns), then the environment suns.
    slots: the "light.*" tables.
    info: what the lights use (`Capabilities` fields).
    panel_of: (nemitter,) instance of each emitter's panel (-1: none).
    visible: (k, 2) (light, LightShape) of the lights camera rays see
      (`light_upload.visible_lights`).
    is_panel: (ninstance,) the instances some light stands for.
    ies: the lights' IES profiles.
  """

  environment: GpuEnvironment
  headlight: GpuHeadlight
  nlight: int
  slots: dict[str, AnyDeviceArray]
  info: light_upload.LightInfo
  panel_of: Column[np.int32]
  visible: Rows[np.int32, 2]
  is_panel: Column[np.bool_]
  ies: IesLights
  portals: HostPortals
  host_tex_ids: Column[np.int32]
  emitter_indices: Column[np.int32]


def _scene_lights(
  scene: Scene, report: LoadReport, *, ninstance: int, options: SceneOptions, device: wp.Device
) -> _SceneLights:
  """The environment (with its suns, shaded after the emitters), the display lights and the
  light tables of `scene` (`lights.py`, `environment.py`)."""
  environment = env_upload.environment(scene, report, env_sun=options.env_sun, env_lobes=options.env_lobes, device=device)
  derived = light_upload.derive_lights(scene.lights)
  kind = np.asarray(derived.kind, np.int64)
  emitter_mask = (
    (kind != int(LightKind.CAMERA)) & (kind != int(LightKind.AMBIENT)) & (kind != int(LightKind.PORTAL))
  )
  emitter_indices = np.flatnonzero(emitter_mask).astype(np.int32)
  emitters, display = light_upload.split_display(derived)
  environment = dataclasses.replace(environment, ambient=display.ambient)
  arrays, info = light_upload.light_arrays(emitters)
  light_upload.report_lights(emitters, report)
  nlight = len(emitters) + len(environment.suns)
  own = np.asarray(emitters.instance)
  panel_of = np.where((own >= 0) & (own < ninstance), own, -1).astype(np.int32)
  is_panel = np.zeros(ninstance, bool)
  is_panel[panel_of[panel_of >= 0]] = True
  slots: dict[str, AnyDeviceArray] = {}
  for k, v in arrays.items():
    host_v = np.ascontiguousarray(v)
    slots[k] = bake_cache.register_array(
      wp.array(host_v, dtype=light_upload.DTYPES[k], device=device), bake_cache.array_digest(host_v)
    )
  return _SceneLights(
    environment=environment,
    headlight=display.headlight,
    nlight=nlight,
    slots=slots,
    info=light_upload.with_suns(info, environment.suns),
    panel_of=panel_of,
    visible=light_upload.visible_lights(emitters),
    is_panel=is_panel,
    ies=light_upload.ies_lights(emitters),
    portals=display.portals,
    host_tex_ids=np.asarray(emitters.texture, np.int32),
    emitter_indices=emitter_indices,
  )


def _camera_slots(cams: env_upload.SceneCameras, device: wp.Device) -> dict[str, AnyDeviceArray]:
  """The (1, ncamera) camera pose tables ("camera.pos", "camera.rot")."""
  return {
    "camera.pos": _row(cams.pos, wp.vec3, (3,), device=device),
    "camera.rot": _row(cams.rot, wp.mat33, (3, 3), device=device),
  }


def _optix_context(device: wp.Device) -> None:
  """Acquires `device`'s CUDA context, then creates its OptiX context
  (`trace.optix.context.device_context`, ~0.1 s), before the upload's threads start. Warp acquires a
  device's primary context on its first use and makes the context's stream after: a second thread
  using the device in between finds the context without a stream (a texture creation of the
  material thread failed on it where OptiX cannot load). An OptiX Renderer finds its context made:
  `optixDeviceContextCreate` on a worker thread beside the texture creation and allocations of the
  others crashed the process (3 of ~220 scene loads, RTX PRO 6000). Nothing on the CPU; no OptiX
  context on a software-only install (`raywarp._native.NATIVE`) or where OptiX cannot load
  (`trace.optix.api.unavailable_reason`: the Renderer reports it when OptiX is asked for)."""
  if not device.is_cuda:
    return
  _ = device.context
  if not native.NATIVE:
    return
  from raywarp.core.trace.optix import api as optix_api  # noqa: PLC0415 (only loaded with CUDA)
  from raywarp.core.trace.optix.context import device_context  # noqa: PLC0415

  if optix_api.unavailable_reason() is None:
    device_context(device)


def _material_tables(scene: Scene, report: LoadReport, *, options: SceneOptions, device: wp.Device) -> PreparedMaterials:
  """The material tables and textures (`material_tables`), timed as "gpu.materials" in `report`.

  Runs on its own thread (`_upload_parts`) with its own `report`: the texture copies go on the
  device's stream while the calling thread uploads the rest, and every later use of the textures
  is ordered after them on that stream.
  """
  with report.timer("gpu.materials"):
    return material_tables(
      scene, report, device=device, storage=options.textures, fold_constant=options.fold_constant_textures
    )


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Parts:
  """The parts of a scene's upload made side by side (`_upload_parts`).

  Attributes:
    plans: the materials' UV plans.
    shapes: the instances' shapes.
    rendered: (k,) the VISIBLE instances.
    lights: the lights and the environment.
    tables: the material tables and textures.
  """

  plans: UvPlans
  shapes: _Shapes
  rendered: Column[np.int32]
  lights: _SceneLights
  tables: PreparedMaterials


def _upload_parts(
  scene: Scene,
  report: LoadReport,
  *,
  paths: list[str],
  options: SceneOptions,
  device: wp.Device,
  xf: mesh_upload.Transforms | None = None,
  assets: tuple[WritableAsset, ...] = (),
  normal_source: Column[np.int64] | None = None,
) -> _Parts:
  """The meshes, lights and materials of `scene` (its stretches baked but the mesh instances'
  uniform scales: `bake_stretches`).

  On threads of their own while this one uploads the meshes and lights: the materials and their
  textures (file reads and texel copies), the mesh tables' digests (the OptiX context is made
  first, on this thread: `_optix_context`). Each part is timed on its own
  (`report.timings["gpu.<part>"]`; "gpu.materials" overlaps the others, "gpu.materials_wait" is
  what this thread waited for the threads).
  """
  textured = LoadReport(source=report.source, describe=report.describe)
  with report.timer("gpu.optix_context"):
    _optix_context(device)
  with concurrent.futures.ThreadPoolExecutor(2) as worker:
    pending = worker.submit(_material_tables, scene, textured, options=options, device=device)
    with report.timer("gpu.meshes"):
      plans = uv_plans(scene, report)
      shapes = _shapes(scene, report, plans, paths=paths, device=device, xf=xf, assets=assets,
                       normal_source=normal_source, affine=options.affine_mesh_poses)
      rendered = np.flatnonzero(_visible_instances(scene)).astype(np.int32)
    digests = worker.submit(mesh_upload.register_digests, shapes.uploaded)
    with report.timer("gpu.lights"):
      lights = _scene_lights(scene, report, ninstance=len(scene.instances), options=options, device=device)
    with report.timer("gpu.materials_wait"):
      tables = pending.result()
      digests.result()
  report.merge(textured)
  report.timings["gpu.materials"] = report.timings.get("gpu.materials", 0.0) + textured.timings["gpu.materials"]
  return _Parts(plans=plans, shapes=shapes, rendered=rendered, lights=lights, tables=tables)


def _extract_light_linking(
  scene: Scene, lit: _SceneLights, ninstance: int
) -> tuple[
  bool,
  np.ndarray[[int], np.dtype[np.uint64]] | None,
  np.ndarray[[int], np.dtype[np.uint64]] | None,
  np.ndarray[[int], np.dtype[np.uint64]] | None,
  np.ndarray[[int], np.dtype[np.uint64]] | None,
]:
  """Extracts optional 64-bit `lightLink` / `shadowLink` arrays from `scene.meta`."""
  ll_meta = scene.meta.get("light_linking")
  if not isinstance(ll_meta, dict) or not ll_meta:
    return False, None, None, None, None
  default_u64 = 0xFFFFFFFFFFFFFFFF
  nl = max(lit.nlight, 1)
  emit_idx = lit.emitter_indices.tolist()

  def _parse_ints(key: str) -> list[int] | None:
    vals = ll_meta.get(key)
    if not isinstance(vals, list):
      return None
    return [int(v) & default_u64 if isinstance(v, (int, float, str)) else default_u64 for v in vals]

  def _light_arr(key: str) -> np.ndarray[[int], np.dtype[np.uint64]] | None:
    raw = _parse_ints(key)
    if raw is None:
      return None
    out = [default_u64] * nl
    for dst, src in enumerate(emit_idx):
      if dst < nl and src < len(raw):
        out[dst] = raw[src]
    return np.array(out, dtype=np.uint64)

  def _inst_arr(key: str) -> np.ndarray[[int], np.dtype[np.uint64]] | None:
    raw = _parse_ints(key)
    if raw is None:
      return None
    m = max(ninstance, 1)
    out = [default_u64] * m
    for i in range(min(len(raw), m)):
      out[i] = raw[i]
    return np.array(out, dtype=np.uint64)

  return (
    True,
    _light_arr("light_link"),
    _light_arr("shadow_link"),
    _inst_arr("inst_light_link"),
    _inst_arr("inst_shadow_link"),
  )


def _upload[S](  # noqa: PLR0915  # assembles the upload's host and device tables
  scene: Scene,
  report: LoadReport,
  device: wp.Device,
  *,
  options: SceneOptions,
  binding_of: Callable[[InstancePoses], Binding[S]],
  scaled: bool,
  allow_merge: bool = False,
) -> GpuScene[S]:
  """The upload of `upload` on `device` with its `options`; `binding_of(poses)` makes the binding of
  the poses, which carry a mesh instance's uniform scale with `scaled` (`Binding.scaled_poses`)."""
  writable = writable_upload.writable_rows(scene)
  first_merged = None
  if options.merge_static_meshes and allow_merge:
    scene, first_merged = mesh_upload.merge_static_meshes_with_rows(
      scene, report=report, keep=writable, prepare_material_swaps=options.prepare_material_swaps
    )
    writable = writable_upload.writable_rows(scene)
  if options.morton_reorder and not scene.meta.get("morton_reordered"):
    scene = mesh_upload.morton_reorder_meshes(scene, report=report, skip=writable)
  names = _names(scene)
  paths = [name or f"instance {i}" for i, name in enumerate(names)]  # report examples
  needs_generated = scene.graph is not None and scene.graph.reads_generated()
  boxes = np.asarray(scene.meshes.aabb) if needs_generated else None
  losses: dict[int, tuple[str, str]] = {}
  if options.mesh_lod is not None:
    with report.timer("gpu.mesh_lod"):
      optimized = mesh_lod_upload.apply_mesh_lod(scene, options.mesh_lod, report, skip=writable)
    scene = optimized.scene
    losses.update({row: (f"mesh LOD: {reason}", generated.LOD_FIX) for row, reason in optimized.generated_loss.items()})
  if needs_generated:
    for row in np.flatnonzero(scene.meshes.generated_displaced).tolist():
      losses[row] = ("a displaced mesh is missing its pre-displacement generated layer", generated.DISPLACE_FIX)
    if first_merged is not None:
      for row in scene.instances.mesh[first_merged:].tolist():
        losses[row] = ("static merging discarded separate source texture spaces", generated.MERGE_FIX)
    generated.refuse_current(scene, paths, losses)
  assets = writable_upload.declared(scene)
  before_bake = np.asarray(scene.instances.xform)[:, :, :3]
  scene, assets = writable_upload.bake_stretches(scene, assets, scaled=scaled)
  scene, xf, baked = mesh_upload.bake_stretches_with_transforms(
    scene, scaled=scaled, report=report, paths=paths, affine=options.affine_mesh_poses,
  )
  if assets:
    scene = writable_upload.place(scene, assets)
  inst = scene.instances
  n, m = len(inst), len(scene.materials)
  parts = _upload_parts(scene, report, paths=paths, options=options, device=device, xf=xf, assets=assets,
                        normal_source=baked.source)
  shapes, tables, lit, plans, rendered = parts.shapes, parts.tables, parts.lights, parts.plans, parts.rendered
  if boxes is not None:
    shapes.meshes.generated_source = generated.Sources.of(
      scene.meshes, baked.source[shapes.plan.used], shapes.mesh, boxes, shapes.meshes.writable, losses,
    )
  inst_mats = instance_materials(scene, tables)
  cams = env_upload.cameras(scene, report)
  pool = tables.pool
  light_tex_id = np.full(max(lit.nlight, 1), -1, np.int32)
  need_pool_finish = False
  for i, h_tid in enumerate(lit.host_tex_ids.tolist()):
    if h_tid >= 0:
      tid = TextureId(int(h_tid))
      light_tex_id[i] = pool.get((Channel(tid, 0), Channel(tid, 1), Channel(tid, 2), ONE), color=True, hdr=True)
      need_pool_finish = True
  if need_pool_finish:
    pool.finish()

  has_light_linking, light_link_mask, shadow_link_mask, inst_light_link_mask, inst_shadow_link_mask = _extract_light_linking(
    scene, lit, n
  )

  caps = capabilities(
    scene,
    tables,
    types=shapes.types,
    plan=shapes.plan,
    plans=plans,
    inst=inst_mats,
    rendered=rendered,
    info=lit.info,
    panel=lit.is_panel,
    has_light_linking=has_light_linking,
  )
  cameras = _camera_slots(cams, device)
  slots = merged(_tables(shapes, tables, inst_mats, plans=plans, device=device), {**lit.slots, **cameras})
  multiscatter = scene.materials.ext_specular_multiscatter
  if not np.all(multiscatter):
    slots["material.specular_multiscatter"] = wp.array(multiscatter, dtype=wp.uint8, device=device)
  report.count("gpu.textures", len({id(t) for t in pool.textures[1:]}))  # distinct GPU textures
  binding = binding_of(shapes.poses)
  segments = np.asarray(inst.segment, np.int32)[None]
  flex = binding.deformables(device)
  if flex.nprim:
    caps = dataclasses.replace(caps, shape_types=tuple(sorted({*caps.shape_types, int(ShapeType.FLEX)})))
  inst_types_host = np.ascontiguousarray(shapes.types, np.int32)
  tex_size_host = np.ascontiguousarray(np.asarray(pool.sizes, np.float32))
  tex_layout_host = np.ascontiguousarray(np.asarray(pool.layouts, np.int32))
  stretch = _instance_stretch(scene, baked, assets)
  source_frames = None
  if stretch is not None and scene.graph is not None and scene.graph.source_inverse_ops():
    source_frames = SourceFrames.of(shapes.mesh, stretch, before_bake, baked.unscaled)
  media = scene_media(scene, device, assets)
  return GpuScene(
    device=device,
    deformables=flex,
    flex_segment=n,
    ninstance=n,
    nmaterial=m,
    nlight=lit.nlight,
    tables=slots,
    derive_inputs=DeriveInputs.of(scene.materials, tables.derived, tables.texid[:, TexRole.EMISSIVE]),
    instance_type=bake_cache.register_array(
      wp.array(inst_types_host, dtype=int, device=device), bake_cache.array_digest(inst_types_host)
    ),
    rendered=rendered,
    init_pose=shapes.poses,
    bound_radius=shapes.radius,
    meshes=shapes.meshes,
    mesh_instances=shapes.instances,
    material_uv=mesh_upload.material_uv_tables(scene, shapes.plan, plans, graph_uv1=_graph_reads_uv1(scene), device=device),
    textures=pool.textures,
    _texture_slots_by_source=pool.slots_by_source(),
    texture_array=bake_cache.register_texture_array(
      wp.array(pool.textures, dtype=wp.Texture2D, device=device), pool.textures
    ),
    tex_size=bake_cache.register_array(
      wp.array(tex_size_host, dtype=wp.vec2, device=device), bake_cache.array_digest(tex_size_host)
    ),
    tex_layout=bake_cache.register_array(
      wp.array(tex_layout_host, dtype=int, device=device), bake_cache.array_digest(tex_layout_host)
    ),
    environment=lit.environment,
    headlight=lit.headlight,
    cameras=cams.specs,
    clip=cams.clip,
    capabilities=caps,
    binding=binding,
    color_rule=binding.color_rule,
    segment_id=None if binding.instance_segments else wp.array(segments, dtype=int, device=device),
    light_instance=lit.panel_of,
    light_visible=lit.visible,
    ies=lit.ies,
    instance_shadow_transmit=inst_mats.optics.shadow,
    instance_optics=inst_mats.optics.rows,
    instance_twosided=_instance_bits(scene, inst_mats.optics.twosided),
    optics_inputs=inst_mats.inputs,
    instance_names=names,
    instance_labels=inst.label_of() if np.any(np.asarray(inst.label) >= 0) else [],
    material_use=material_use(scene, names, inst.material.tolist()),
    report=report,
    layers=_layer_tables(scene, tables, shapes, caps),
    portals=lit.portals,
    light_tex_id=light_tex_id,
    light_link_mask=light_link_mask,
    shadow_link_mask=shadow_link_mask,
    inst_light_link_mask=inst_light_link_mask,
    inst_shadow_link_mask=inst_shadow_link_mask,
    media=media,
    shadow_optics=wp.array(leaf_optics(scene, tables.optics.volume), dtype=wp.float32, device=device)
    if scene.graph is None
    else None,
    graph=None
    if scene.graph is None
    else graph_arrays(
      scene.graph,
      tables.graph_image_slots,
      device=device,
      optics=leaf_optics(scene, tables.optics.volume),
      leaf_slots=tables.leaf_slots,
      leaf_affine=tables.leaf_affine,
    ),
    graph_world_origin=tuple(map(float, scene.meta.get("graph_world_origin", (0.0, 0.0, 0.0)))),
    graph_surface_kind=wp.array(scene.meta["graph_surface_kind"], dtype=wp.int32, device=device)
    if "graph_surface_kind" in scene.meta
    else None,
    graph_name_seed=wp.array(
      [scene.meta["graph_name_seed"].get(name, 0) for name in names], dtype=wp.uint32, device=device,
    ) if "graph_name_seed" in scene.meta else None,
    instance_stretch=None if stretch is None else wp.array(stretch, dtype=wp.mat33, device=device),
    _source_frames=source_frames,
    _first_merged_instance=first_merged,
    _graph_image_slots=dict(tables.graph_image_slots),
    _graph_uses=graph_uses(scene, tables, plan=shapes.plan, inst=inst_mats),
    _graph_camera_rows=frozenset()
    if scene.graph is None
    else frozenset(m for m in range(scene.graph.nmaterial) if scene.graph.reads_camera(m)),
  )
