"""Usd.Stage -> SceneBuilder: traversal, instancing, transforms, units.

The stage is walked once without instance proxies. Each native prototype (and each
PointInstancer prototype) is converted once into a list of items (`items.Item`: shapes with their
transform relative to the prototype root, nested instances, lights, cameras); instances then emit
those items with one batched matrix product per (prototype, item), so the per-instance Python
work is a few array operations. Lights and cameras are read once per prim and placed K times.
Purpose (guide / proxy by default), invisible and render-invisible subtrees are pruned. The
stage root transform converts to metres and Z-up (metersPerUnit, upAxis Y -> +90 deg about X).
"""

from __future__ import annotations

import dataclasses
import itertools
import os
from typing import Final, final

import numpy as np
from pxr import Usd, UsdGeom, UsdLux, UsdPhysics, UsdRender

from raywarp.formats.usd import util
from raywarp.formats.usd.materials import context
from raywarp.formats.usd.options import Options
from raywarp.formats.usd.stage import camera as usd_camera
from raywarp.formats.usd.stage import lux, semantics
from raywarp.formats.usd.stage.gprims import PRIMITIVES, Gprims
from raywarp.formats.usd.stage.items import INHERIT, CameraItem, Instance, Item, PointInstancer, Shape, StageLight
from raywarp.formats.usd.stage.physical import PhotometricLight
from raywarp.formats.usd.util import Matrices4, Matrix4
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.build.displacement import DisplacementOptions
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import MaterialId

_CONTAINERS: Final = {"", "Xform", "Scope", "SkelRoot"}
# Prim types that can resolve a material binding (batch-resolved when collection bindings exist).
_BINDABLE_TYPES: Final = frozenset({"Mesh", "GeomSubset", "PointInstancer", *PRIMITIVES})
# Subtrees never walked (shading networks, subsets, skeleton data).
_SKIP_SUBTREE: Final = {"Material", "Shader", "NodeGraph", "GeomSubset", "Skeleton", "SkelAnimation", "BlendShape"}
# Prim types skipped without a report entry: physics scene data, and the UsdRender prims
# (`rw.formats.usd.settings` reads them on request; a load never applies render settings). Joints
# (every UsdPhysics.Joint type) are skipped likewise (`_item`).
_SILENT: Final = {
  "PhysicsScene",
  "PhysicsMaterial",
  "PhysicsCollisionGroup",
  "RenderSettings",
  "RenderProduct",
  "RenderVar",
  "RenderPass",
}

# A binding passed down to prototype items: (material, the mesh attributes it reads,
# strongerThanDescendants).
type Binding = tuple[MaterialId, context.MeshNeeds, bool]


@final
@dataclasses.dataclass(frozen=True, slots=True)
class _InstMeta:
  """Inherited binding strength, purpose and renderVisibility captured at an Instance /
  PointInstancer prim."""

  strong: bool = False
  purpose: str = "default"
  render_invisible: bool = False


_DEFAULT_META: Final = _InstMeta()


def _resolve_binding(inherited: Binding, material: MaterialId, needs: context.MeshNeeds, *, strong: bool) -> Binding:
  """Effective binding inside an Instance / PointInstancer: a strong ancestor binding wins over
  every descendant binding; otherwise the item's own binding takes over unless INHERIT."""
  inh_mat, _, inh_strong = inherited
  if inh_strong and inh_mat >= 0:
    return inherited
  if material == INHERIT:
    return inherited
  return (material, needs, strong)


def stage_root(stage: Usd.Stage) -> Matrix4:
  """(4, 4) map from stage coordinates to the scene's (metres, Z-up)."""
  root = np.eye(4)
  root[:3, :3] *= float(UsdGeom.GetStageMetersPerUnit(stage))
  if UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
    root = np.array([[1.0, 0, 0, 0], [0, 0, -1.0, 0], [0, 1.0, 0, 0], [0, 0, 0, 1.0]]) @ root
  return root


def prim_transforms(stage: str | os.PathLike[str] | Usd.Stage, paths: list[str], time: float | None = None) -> Matrices4:
  """(n, 4, 4) world transforms of prims in the scene's frame (identity for a missing prim)."""
  if not isinstance(stage, Usd.Stage):
    stage = util.open_stage(stage)
  t = Usd.TimeCode.EarliestTime() if time is None else Usd.TimeCode(time)
  cache = UsdGeom.XformCache(t)
  root = stage_root(stage)
  out = np.tile(np.eye(4), (len(paths), 1, 1))
  for i, path in enumerate(paths):
    prim = stage.GetPrimAtPath(path)
    if prim and prim.IsValid():
      out[i] = root @ util.matrix(cache.GetLocalToWorldTransform(prim))
  return out


@final
@dataclasses.dataclass
class _Walk:
  """State of one subtree walk (`StageReader.collect`)."""

  items: list[Item]
  base_prim: Usd.Prim | None  # subtree root prim for relative transforms (None: world transform)
  prefix_len: int  # prim-path prefix removed from the item suffixes
  # Walking a prototype: what the binding its unbound gprims inherit from the instance reads
  # (None: not a prototype), and whether that binding is strongerThanDescendants.
  inherited: context.MeshNeeds | None
  strong_inherited: bool = False


def displacement_options(options: Options) -> DisplacementOptions:
  """The scene builder's displacement preparation policy of USD `options`."""
  return DisplacementOptions(
    mode="true" if options.displacement else "off",
    max_level=options.displacement_max_level,
    max_triangles=options.displacement_max_triangles,
  )


def builder_options(builder: SceneBuilder) -> Options:
  """The default USD options with `builder`'s displacement preparation policy."""
  d = builder.displacement_options
  return dataclasses.replace(
    Options(), displacement=d.mode == "true", displacement_max_level=d.max_level, displacement_max_triangles=d.max_triangles
  )


def report_mtlx_layers(stage: Usd.Stage, report: LoadReport) -> None:
  """Reports every `.mtlx` document a layer of `stage` sublayers, references or loads as a payload
  (`usd.mtlx_layer`, dropped: usd-core cannot open them, their materials are not read; MaterialX
  networks authored in the stage are)."""
  for layer in stage.GetUsedLayers():
    for asset in layer.GetCompositionAssetDependencies():
      if asset.lower().endswith(".mtlx"):
        report.drop("usd.mtlx_layer", f"{layer.identifier}: {asset}")


def _layer_face_culling(stage: Usd.Stage) -> bool:
  """Whether the root layer's customLayerData enables RTX face culling."""
  return bool(stage.GetRootLayer().customLayerData.get("renderSettings", {}).get("rtx:hydra:faceCulling:enabled", False))


@final
class StageReader:
  """Reads one stage into a SceneBuilder (`read`)."""

  def __init__(
    self,
    stage: Usd.Stage,
    options: Options,
    baker: context.MaterialBaker,
    builder: SceneBuilder | None = None,
    *,
    max_texture_size: int | None,
  ) -> None:
    """A reader of `stage` with `options` into `builder` (a new one by default); MDL by `baker`;
    images decoded at most `max_texture_size` (None: no cap)."""
    self.stage = stage
    self.options = options
    preparation = displacement_options(options)
    if builder is not None and builder.displacement_options != preparation:
      raise ValueError("USD displacement options conflict with the supplied SceneBuilder preparation policy")
    self.builder = SceneBuilder(displacement_options=preparation) if builder is None else builder
    self.report: LoadReport = self.builder.report
    self.time = Usd.TimeCode.EarliestTime() if options.time is None else Usd.TimeCode(options.time)
    self.xcache = UsdGeom.XformCache(self.time)
    self.mpu = float(UsdGeom.GetStageMetersPerUnit(stage))
    self.up_z = UsdGeom.GetStageUpAxis(stage) == UsdGeom.Tokens.z
    self.root = stage_root(stage)
    frame = context.StageFrame(self.mpu, np.linalg.inv(self.root[:3, :3]))
    report_mtlx_layers(stage, self.report)
    self.shade = context.ShadeContext(
      builder=self.builder,
      report=self.report,
      max_texture_size=max_texture_size,
      time=self.time,
      baker=baker,
      frame=frame,
      contexts=options.material_contexts,
    )
    self.gprims = Gprims(
      builder=self.builder,
      report=self.report,
      shade=self.shade,
      time=self.time,
      xcache=self.xcache,
      double_sided=options.double_sided if options.double_sided is not None else not _layer_face_culling(stage),
      double_sided_explicit=options.double_sided,
    )
    # Prototype items by (prototype path, inherited mesh needs, strong, purpose, render_invisible):
    # instances binding materials that read other mesh attributes or with different inherited
    # purpose / renderVisibility get their own read of the prototype.
    self.prototypes: dict[tuple[str, context.MeshNeeds, bool, str, bool], list[Item]] = {}
    self.pi_prototypes: set[str] = set()
    # Non-default metadata of Instance / PointInstancer items (keyed by id while StageReader lives).
    self._meta: dict[int, _InstMeta] = {}
    self._other_purposes = bool(set(options.purposes) - {"default", "render"})
    # Semantic labels (UsdSemantics / Isaac SemanticsAPI): propagated top-down in `_visit()` and
    # `emit()`, avoiding per-instance ancestor walks.
    self._has_semantics = False
    self._light_source_paths: list[str] = []
    self._has_collection_bindings = False

  def read(self) -> SceneBuilder:
    """Reads the stage into the builder."""
    report = self.report
    with util.at_time(self.time):
      with report.timer("usd.traverse"):
        self._scan()
        items = self.collect(self.stage.GetPseudoRoot(), None, inherited=None)
      with report.timer("usd.emit"):
        self.emit(items, self.root[None], [""], (INHERIT, context.MeshNeeds(), False), None)
        lux.resolve_light_linking(self.stage, self.builder, source_paths=self._light_source_paths)
    report.count("usd.prototypes", len(self.prototypes))
    report.count("instances", self.builder.ninstance)
    report.count("meshes", self.builder.nmesh)
    return self.builder

  def _scan_prim(self, prim: Usd.Prim, bindable: list[Usd.Prim]) -> None:
    """Collects bound materials, PointInstancer prototypes, bindable prims and semantics."""
    for name in context.BINDINGS:  # the materials the read binds (the MDL baker prefetches them)
      rel = prim.GetRelationship(name)
      if rel:
        self.shade.bound.update(dict.fromkeys(rel.GetTargets()[:1]))
    for name in prim.GetAuthoredPropertyNames():
      if name.startswith("material:binding:collection"):
        self._has_collection_bindings = True
        rel = prim.GetRelationship(name)
        if rel:
          for target in rel.GetTargets():
            if target.IsPrimPath():
              self.shade.bound.setdefault(target, None)
    type_name = prim.GetTypeName()
    if type_name in _BINDABLE_TYPES or prim.IsInstance():
      bindable.append(prim)
    if type_name == "PointInstancer":
      for target in UsdGeom.PointInstancer(prim).GetPrototypesRel().GetTargets():
        self.pi_prototypes.add(str(target))
    if not self._has_semantics and semantics.applies(prim):
      self._has_semantics = True

  def _scan(self) -> None:
    """Finds the PointInstancer prototypes (walked only through their instancer), whether any
    prim is labelled, RenderSettings face culling (when `options.double_sided` is None) and the
    materials prims bind, on the stage and inside its native prototypes (which `Traverse` skips)."""
    face_culling = _layer_face_culling(self.stage) if self.options.double_sided is None else None
    bindable: list[Usd.Prim] = []
    for prim in self.stage.Traverse():
      self._scan_prim(prim, bindable)
      if face_culling is not None and (prim.IsA(UsdRender.Settings) or prim.IsA(UsdRender.Product)):
        attr = prim.GetAttribute("omni:rtx:hydra:faceCulling:enabled")
        if attr and attr.HasAuthoredValue() and (value := attr.Get()) is not None:
          face_culling = bool(value)
    if face_culling is not None:
      self.gprims.double_sided = not face_culling
    for prim in itertools.chain.from_iterable(Usd.PrimRange(p) for p in self.stage.GetPrototypes()):
      self._scan_prim(prim, bindable)
    self.gprims.has_collection_bindings = self._has_collection_bindings
    if self._has_collection_bindings and bindable:
      self.gprims.precompute_bindings(bindable)

  def _world(self, prim: Usd.Prim) -> Matrix4:
    """World transform of `prim` (stage units)."""
    return util.matrix(self.xcache.GetLocalToWorldTransform(prim))

  # Traversal ------------------------------------------------------------------------------------

  def collect(  # noqa: PLR0913  # root, base prim, and prototype-inheritance flags
    self,
    root: Usd.Prim,
    base_prim: Usd.Prim | None,
    *,
    inherited: context.MeshNeeds | None,
    strong_inherited: bool = False,
    purpose: str = "default",
    render_invisible: bool = False,
  ) -> list[Item]:
    """Items of the subtree under `root`, with transforms relative to `base_prim` (None = world);
    `inherited` / `strong_inherited` as `_Walk`, `purpose` / `render_invisible` inherited from the
    placing instance."""
    walk = _Walk(
      [],
      base_prim,
      0 if root.IsPseudoRoot() else len(str(root.GetPath())),
      inherited,
      strong_inherited,
    )
    if root.IsPseudoRoot():
      for child in root.GetChildren():
        self._visit(walk, child, "default", None, is_root=False, render_invisible=False, label="")
    else:
      self._visit(walk, root, purpose, None, is_root=True, render_invisible=render_invisible, label="")
    return walk.items

  def _rel(self, walk: _Walk, prim: Usd.Prim) -> Matrix4:
    """Transform of `prim` relative to the walk's root."""
    if walk.base_prim is None:
      return self._world(prim)
    return util.matrix(self.xcache.ComputeRelativeTransform(prim, walk.base_prim)[0])

  def _invisible(self, walk: _Walk, prim: Usd.Prim, body: str | None) -> bool:
    """Whether `prim` is invisible (its subtree pruned; its lights kept on request)."""
    attr = prim.GetAttribute("visibility")
    if not (attr and attr.Get(self.time) == UsdGeom.Tokens.invisible):
      return False
    self.report.count("pruned.invisible")
    for light in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):  # lights inside instances too
      if light.HasAPI(UsdLux.LightAPI) and not light.HasAPI(UsdLux.MeshLightAPI):
        if self.options.invisible_lights:
          self._light(walk, light, body)
        else:
          self.report.drop("UsdLux.invisible_light(off)", light)
    return True

  def _visit(  # noqa: PLR0913  # walk state, prim, inherited purpose/body/label and flags
    self,
    walk: _Walk,
    prim: Usd.Prim,
    purpose: str,
    body: str | None,
    *,
    is_root: bool,
    render_invisible: bool,
    label: str,
  ) -> None:
    """Adds the items of `prim`'s subtree to the walk."""
    path = str(prim.GetPath())
    type_name = prim.GetTypeName()
    if (not is_root and path in self.pi_prototypes) or type_name in _SKIP_SUBTREE:
      return
    if self._invisible(walk, prim, body):
      return
    # UsdGeom.Imageable.ComputePurpose inheritance: a non-default ancestor purpose wins.
    attr = prim.GetAttribute("purpose")
    if purpose == "default" and attr and attr.HasAuthoredValue():
      purpose = str(attr.Get())
    if purpose not in self.options.purposes:
      self.report.count(f"pruned.purpose.{purpose}")
      return
    # UsdGeomVisibilityAPI: renderVisibility = invisible hides default- and render-purpose geometry
    # for final renders (pruning the whole subtree unless proxy/guide purposes may appear beneath).
    attr = prim.GetAttribute("renderVisibility")
    if attr and attr.HasAuthoredValue():
      vis = attr.Get(self.time)
      if vis == UsdGeom.Tokens.invisible:
        render_invisible = True
      elif vis == UsdGeom.Tokens.visible:
        render_invisible = False
    if render_invisible and purpose in ("default", "render") and (purpose == "render" or not self._other_purposes):
      self.report.count("pruned.render_visibility")
      return
    self._report_animation(prim)
    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
      body = path
    label = self._prim_label(prim, label)
    if prim.IsInstance() and not is_root:
      material, needs, strong = self.gprims.binding(prim, inside=True)
      local = self._rel(walk, prim)
      suffix = path[walk.prefix_len :]
      item = Instance(
        prototype=prim.GetPrototype(), local=local, suffix=suffix, material=material, needs=needs, body=body, label=label
      )
      if strong or purpose != "default" or render_invisible:
        self._meta[id(item)] = _InstMeta(strong=strong, purpose=purpose, render_invisible=render_invisible)
      walk.items.append(item)
      self.report.count("usd.instances")
      return
    if render_invisible and purpose == "default" and type_name not in _CONTAINERS and type_name != "PointInstancer":
      self.report.count("pruned.render_visibility")
      return
    if not self._item(walk, prim, type_name, body, purpose=purpose, render_invisible=render_invisible, label=label):
      return
    for child in prim.GetChildren():
      self._visit(walk, child, purpose, body, is_root=False, render_invisible=render_invisible, label=label)

  def _prim_label(self, prim: Usd.Prim, inherited: str) -> str:
    """`prim`'s own semantic label if authored (when the stage uses semantics), else `inherited`."""
    return (semantics.prim_label(prim) or inherited) if self._has_semantics else inherited

  def _report_animation(self, prim: Usd.Prim) -> None:
    """Reports a prim whose transform or visibility is time-sampled: the read is one time's
    (`Options.time`), animation is not played back."""
    xformable = UsdGeom.Xformable(prim)
    if xformable and xformable.TransformMightBeTimeVarying():
      self.report.approx("usd.time_samples.xform(one time read)", prim)
    attr = prim.GetAttribute("visibility")
    if attr and attr.ValueMightBeTimeVarying():
      self.report.approx("usd.time_samples.visibility(one time read)", prim)

  def _item(  # noqa: PLR0913  # walk state, prim, and inherited purpose/renderVisibility/label
    self,
    walk: _Walk,
    prim: Usd.Prim,
    type_name: str,
    body: str | None,
    *,
    purpose: str,
    render_invisible: bool,
    label: str,
  ) -> bool:
    """Adds the item of `prim` itself; False when its children are not walked."""
    suffix = str(prim.GetPath())[walk.prefix_len :]
    if type_name == "Mesh":
      walk.items.extend(
        self.gprims.mesh(
          prim,
          self._rel(walk, prim),
          suffix,
          body,
          inherited=walk.inherited,
          strong_inherited=walk.strong_inherited,
          label=label,
        )
      )
    elif type_name in PRIMITIVES:
      inside = walk.inherited is not None
      shape = self.gprims.primitive(prim, self._rel(walk, prim), suffix, body, inside=inside, label=label)
      if shape is not None:
        walk.items.append(shape)
    elif type_name == "PointInstancer":
      pi_bound = self.gprims.point_instancer(self.stage, prim, self._rel(walk, prim), suffix, body, label=label)
      if pi_bound is not None:
        pi, strong = pi_bound
        if strong or purpose != "default" or render_invisible:
          self._meta[id(pi)] = _InstMeta(strong=strong, purpose=purpose, render_invisible=render_invisible)
        walk.items.append(pi)
      return False
    elif type_name in lux.LIGHT_TYPES or type_name in lux.DOME_TYPES or prim.HasAPI(UsdLux.LightAPI):
      self._light(walk, prim, body)
    elif type_name == "Camera":
      spec = usd_camera.read_camera(self.report, prim, self.time)
      walk.items.append(CameraItem(spec=spec, local=self._rel(walk, prim), suffix=suffix))
    elif type_name in _SILENT or prim.IsA(UsdPhysics.Joint):
      return False
    elif type_name not in _CONTAINERS:
      self.report.drop(f"prim.{type_name}", prim)  # an unknown type: its children are still read
    return True

  def _light(self, walk: _Walk, prim: Usd.Prim, body: str | None) -> None:
    """Adds the light of a UsdLux prim (read once, here)."""
    self.report.count(f"lights.{prim.GetTypeName()}")
    spec = lux.read_light(
      self.builder,
      self.report,
      prim,
      time=self.time,
      up_z=self.up_z,
      mpu=self.mpu,
      lux_dialect=self.options.lux_dialect,
    )
    if spec is not None:
      suffix = str(prim.GetPath())[walk.prefix_len :]
      walk.items.append(StageLight(spec=spec, local=self._rel(walk, prim), suffix=suffix, body=body))

  def _prototype(  # noqa: PLR0913  # prototype root plus inherited binding/purpose/visibility state
    self,
    prim: Usd.Prim,
    needs: context.MeshNeeds,
    *,
    pi_root: bool,
    strong: bool,
    purpose: str,
    render_invisible: bool,
  ) -> list[Item]:
    """Items of a native prototype (relative to its root) or PointInstancer prototype (cached),
    its meshes read for an inherited binding that reads `needs`."""
    key = (str(prim.GetPath()), needs, strong, purpose, render_invisible)
    if key not in self.prototypes:
      if prim.IsInstance():
        # An instanceable PointInstancer prototype: its own transform is in the instance xforms.
        vis_attr = prim.GetAttribute("visibility")
        if vis_attr and vis_attr.Get(self.time) == UsdGeom.Tokens.invisible:
          self.report.count("pruned.invisible")
          walk = _Walk([], prim if pi_root else None, len(str(prim.GetPath())), needs, strong)
          for light in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()):
            if light.HasAPI(UsdLux.LightAPI) and not light.HasAPI(UsdLux.MeshLightAPI):
              if self.options.invisible_lights:
                self._light(walk, light, None)
              else:
                self.report.drop("UsdLux.invisible_light(off)", light)
          self.prototypes[key] = walk.items
          return self.prototypes[key]
        proto_purpose = purpose
        attr = prim.GetAttribute("purpose")
        if proto_purpose == "default" and attr and attr.HasAuthoredValue():
          proto_purpose = str(attr.Get())
        proto_render_inv = render_invisible
        attr = prim.GetAttribute("renderVisibility")
        if attr and attr.HasAuthoredValue():
          vis = attr.Get(self.time)
          if vis == UsdGeom.Tokens.invisible:
            proto_render_inv = True
          elif vis == UsdGeom.Tokens.visible:
            proto_render_inv = False
        if proto_purpose not in self.options.purposes:
          self.report.count(f"pruned.purpose.{proto_purpose}")
          self.prototypes[key] = []
        elif (
          proto_render_inv
          and proto_purpose in ("default", "render")
          and (proto_purpose == "render" or not self._other_purposes)
        ):
          self.report.count("pruned.render_visibility")
          self.prototypes[key] = []
        else:
          material, own, own_strong = self.gprims.binding(prim, inside=True)
          instance = Instance(
            prototype=prim.GetPrototype(), local=np.eye(4), suffix="", material=material, needs=own, body=None
          )
          if own_strong or proto_purpose != "default" or proto_render_inv:
            self._meta[id(instance)] = _InstMeta(strong=own_strong, purpose=proto_purpose, render_invisible=proto_render_inv)
          self.prototypes[key] = [instance]
      else:
        self.prototypes[key] = self.collect(
          prim,
          prim if pi_root else None,
          inherited=needs,
          strong_inherited=strong,
          purpose=purpose,
          render_invisible=render_invisible,
        )
    return self.prototypes[key]

  # Emission -------------------------------------------------------------------------------------

  def emit(  # noqa: PLR0913  # recursive emission state plus semantic label inheritance
    self,
    items: list[Item],
    parents: Matrices4,
    paths: list[str],
    inherited: Binding,
    body: str | None,
    *,
    label: str = "",
    force_label: bool = False,
  ) -> None:
    """Emits `items` under each of the (K, 4, 4) `parents` (whose prim paths are `paths`);
    `inherited`: the binding unbound items take (or every descendant when strong); `label`: the
    nearest labelled ancestor's semantic class (`force_label`: inside a PointInstancer prototype,
    where prototype-authored labels are ignored)."""
    for item in items:
      match item:
        case Shape():
          self._emit_shape(item, parents, paths, inherited, body, label=label, force_label=force_label)
        case Instance():
          meta = self._meta.get(id(item), _DEFAULT_META)
          binding = _resolve_binding(inherited, item.material, item.needs, strong=meta.strong)
          sub_paths = [p + item.suffix for p in paths]
          prototype = self._prototype(
            item.prototype,
            binding[1],
            pi_root=False,
            strong=binding[2],
            purpose=meta.purpose,
            render_invisible=meta.render_invisible,
          )
          next_label = label if force_label else (item.label or label)
          self.emit(
            prototype, parents @ item.local, sub_paths, binding, item.body or body, label=next_label, force_label=force_label
          )
        case PointInstancer():
          self._emit_point_instancer(item, parents, paths, inherited, body, label=label, force_label=force_label)
        case StageLight():
          source_path = item.spec.light.path if isinstance(item.spec, PhotometricLight) else item.spec.path
          for parent, path in zip(parents, paths, strict=True):
            before = len(self.builder._lights)  # noqa: SLF001  # track emitted lights for light linking
            lux.emit_light(
              self.builder, self.report, item.spec, world=parent @ item.local, path=path + item.suffix, body=item.body or body
            )
            if len(self.builder._lights) > before:  # noqa: SLF001
              self._light_source_paths.append(source_path)
        case CameraItem():
          for parent, path in zip(parents, paths, strict=True):
            usd_camera.emit_camera(self.builder, self.report, item.spec, parent @ item.local, path + item.suffix)

  def _emit_shape(  # noqa: PLR0913  # shape emission plus semantic label inheritance
    self,
    item: Shape,
    parents: Matrices4,
    paths: list[str],
    inherited: Binding,
    body: str | None,
    *,
    label: str = "",
    force_label: bool = False,
  ) -> None:
    """Adds the K instances of a shape."""
    inh_mat, _, inh_strong = inherited
    material = inh_mat if (inh_strong and inh_mat >= 0) or item.material == INHERIT else item.material
    if material < 0:
      material = self.shade.fallback(item.display)
    effective_label = label if force_label else (item.label or label)
    self.builder.add_instances(
      item.kind,
      xforms=parents @ item.local,
      mesh=item.mesh,
      material=material,
      size=item.size,
      flags=item.flags,
      paths=[p + item.suffix for p in paths],
      body=item.body or body,
      labels=None if not self._has_semantics else [effective_label] * len(paths),
    )

  def _emit_point_instancer(  # noqa: PLR0913  # instancer emission plus semantic label inheritance
    self,
    item: PointInstancer,
    parents: Matrices4,
    paths: list[str],
    inherited: Binding,
    body: str | None,
    *,
    label: str = "",
    force_label: bool = False,
  ) -> None:
    """Emits each prototype of a PointInstancer under the K x n instance transforms."""
    meta = self._meta.get(id(item), _DEFAULT_META)
    binding = _resolve_binding(inherited, item.material, item.needs, strong=meta.strong)
    base = parents @ item.local  # (K, 4, 4)
    pi_label = label if force_label else (item.label or label)
    for j, proto in enumerate(item.prototypes):
      sel = np.nonzero(item.indices == j)[0]
      if not len(sel):
        continue
      worlds = (base[:, None] @ item.xforms[sel][None]).reshape(-1, 4, 4)
      sub_paths = [f"{p}{item.suffix}[{int(item.ids[k])}]" for p in paths for k in sel]
      prototype = self._prototype(
        proto,
        binding[1],
        pi_root=True,
        strong=binding[2],
        purpose=meta.purpose,
        render_invisible=meta.render_invisible,
      )
      self.emit(prototype, worlds, sub_paths, binding, item.body or body, label=pi_label, force_label=True)
