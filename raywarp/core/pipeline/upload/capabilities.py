"""What a GpuScene's content uses (`Capabilities`), from its upload's parts (`gpu_scene.upload`):
the Features a Renderer compiles for the rendered instances, and those a material edit can turn
on (`PreparedMaterialCapabilities`); what each material's shader graph leaves can do
(`graph_uses`)."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Iterable

import numpy as np

from raywarp._base.types import MEDIUM_IOR, ROW_MEDIUM, LayerFlag, ShadingFlag, TexRole
from raywarp.core.pipeline.derive.materials import material_values
from raywarp.core.pipeline.gpu_scene.gpu_scene import (
  Capabilities,
  LayerUse,
  PreparedMaterialCapabilities,
  TextureSlots,
  _set_pending_surface_ext,
)
from raywarp.core.pipeline.upload.lights import LightInfo
from raywarp.core.pipeline.upload.materials import InstanceMaterials, PreparedMaterials
from raywarp.core.pipeline.upload.meshes import MeshPlan
from raywarp.core.pipeline.upload.uv_plans import UvPlans
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.shader_graph import (
  LEAF_MATERIAL,
  ROOT_NLEAF,
  ROOT_VOLUME,
  VOLUME_SEMANTICS,
  Binding,
  GraphProgram,
  GraphUse,
  may_be_nonzero,
)
from raywarp.scene.model.types import Column, MaterialFlags


def capabilities(  # noqa: PLR0913  # the upload's parts, keyword-only
  scene: Scene,
  tables: PreparedMaterials,
  *,
  types: Column[np.int32],
  plan: MeshPlan,
  plans: UvPlans,
  inst: InstanceMaterials,
  rendered: Column[np.int32],
  info: LightInfo,
  panel: Column[np.bool_],
  has_light_linking: bool = False,
) -> Capabilities:
  """What the `rendered` instances, their materials and the lights use (`Capabilities`).

  Args:
    scene: the host scene (stretches baked).
    tables: its material tables.
    types: (n,) each instance's core ShapeType.
    plan: how the instances read their meshes.
    plans: the materials' UV plans.
    inst: the instances' material tables.
    rendered: (k,) the rendered instances.
    info: what the lights use.
    panel: (n,) the instances some light stands for.
    has_light_linking: whether the scene authors 64-bit light/shadow linking masks.
  """
  matid = inst.material[rendered]
  rendered_mats = np.unique(matid[matid >= 0]).astype(np.int64)
  # The rows the rendered materials' graph leaves shade with (`_graph_bases`) compile in as theirs.
  bases, coats = _graph_bases(scene.graph, rendered_mats.tolist())
  reached = np.union1d(rendered_mats, bases)
  _set_pending_surface_ext(tables.layer_flags, tables.surface_ext)
  colored_instances = rendered[plan.vertex_colors[rendered]]
  colored = bool(len(colored_instances))
  vertex_alpha = colored and _translucent_colors(scene, plan, colored_instances)
  alpha = inst.alpha[rendered]
  covered = (tables.derived.base[:, 3] < 1.0) | np.asarray(tables.alpha_map, bool) | (tables.cutoff > 0.0)
  graph_cover, graph_transmit = _graph_translucency(scene.graph, rendered_mats.tolist(), covered, tables.derived.transmissive)
  return Capabilities(
    shape_types=tuple(sorted({int(t) for t in types[rendered]})),
    textures=_texture_slots(tables, reached),
    prepared_materials=_prepared_capabilities(scene, tables, plan=plan, plans=plans, rendered=rendered),
    has_alpha=bool(np.any((alpha > 0.0) & (alpha < 1.0))) or vertex_alpha or graph_cover,
    alpha_map=bool(np.any(tables.alpha_map[rendered_mats])),
    has_spot=info.has_spot,
    has_area_lights=info.has_area_lights,
    visible_lights=info.visible_lights,
    uv_maps=bool(np.any(plan.own_uvs[rendered])),
    world_uv=bool(np.any(plans.world[rendered_mats])),
    physical_emission=True,
    transmissive=bool(np.any(inst.transmissive[rendered])) or graph_transmit,
    diffuse_roughness=bool(np.any(tables.derived.base_diffuse_roughness[reached] > 0.0)),
    clearcoat=bool(np.any(inst.coat[rendered] > 0.0)) or bool(np.any(tables.derived.coat[bases] > 0.0)) or len(coats.weight) > 0,
    sun_disc=info.sun_disc,
    has_ies=info.has_ies,
    has_textured_lights=info.has_textured_lights,
    has_light_linking=has_light_linking,
    light_panels=bool(np.any(panel[rendered])),
    alpha_cutout=bool(np.any(tables.cutoff[rendered_mats] > 0.0)),
    vertex_colors=colored,
    unlit_emission=bool(np.any(inst.shading[rendered] & int(ShadingFlag.UNLIT | ShadingFlag.DISPLAY_EMISSION))),
    layers=_layer_use(tables, reached, coats),
  )


@dataclasses.dataclass(slots=True, frozen=True)
class _GraphCoats:
  """The base rows whose coat a live graph leaf changes, each sorted and distinct.

  Attributes:
    weight: a leaf binds a coat weight that may be above 0 (`Binding.COAT` coats its base row,
      which may have no coat of its own).
    normal: a leaf binds the coat's normal.
    base_normal: a leaf binds the base's normal or its bump.
  """

  weight: Column[np.int64]
  normal: Column[np.int64]
  base_normal: Column[np.int64]


def _graph_bases(graph: GraphProgram | None, materials: Iterable[int]) -> tuple[Column[np.int64], _GraphCoats]:
  """(the base rows of the live leaves of the graphs of `materials`, sorted and distinct, those of
  them whose coat a leaf changes)."""
  bases: set[int] = set()
  coated: set[int] = set()
  normals: set[int] = set()
  base_normals: set[int] = set()
  if graph is not None:
    for m in materials:
      if not graph.has_graph(m):
        continue
      known = graph.known_values(m)
      for _ordinal, leaf in graph.live_leaves(m, known):
        base = int(graph.leaves[leaf, LEAF_MATERIAL])
        if base < 0:
          continue
        bases.add(base)
        bound = graph.leaf_bindings(leaf)
        row = bound.get(Binding.COAT)
        if row is not None and may_be_nonzero(graph.binding_value(known, row)):
          coated.add(base)
        if Binding.COAT_NORMAL in bound:
          normals.add(base)
        if Binding.NORMAL in bound or Binding.HEIGHT in bound:
          base_normals.add(base)
  rows, *coats = (np.array(sorted(ids), np.int64) for ids in (bases, coated, normals, base_normals))
  return rows, _GraphCoats(*coats)


def _graph_translucency(
  graph: GraphProgram | None, materials: Iterable[int], coverage: Column[np.bool_], transmissive: Column[np.bool_]
) -> tuple[bool, bool]:
  """(whether a live leaf of the graph of one of `materials` can be partly covered, whether one can
  transmit): its ALPHA binding may be below 1 or its TRANSMISSION binding above 0 (a transmitting
  surface is partly see-through), else its base row is `coverage` or `transmissive`. The leaf's
  surface then shades with the translucency an instance's own material compiles in."""
  covers = transmits = False
  if graph is None:
    return covers, transmits
  for m in materials:
    if not graph.has_graph(m):
      continue
    known = graph.known_values(m)
    for _ordinal, leaf in graph.live_leaves(m, known):
      bound = graph.leaf_bindings(leaf)
      base = int(graph.leaves[leaf, LEAF_MATERIAL])
      if Binding.TRANSMISSION in bound:
        leaf_trans = may_be_nonzero(graph.binding_value(known, bound[Binding.TRANSMISSION]))
      else:
        leaf_trans = bool(transmissive[base])
      if Binding.ALPHA in bound:
        alpha = graph.binding_value(known, bound[Binding.ALPHA])
        leaf_cov = alpha is None or bool(alpha[0] < 1.0)
      else:
        leaf_cov = bool(coverage[base])
      covers, transmits = covers or leaf_cov or leaf_trans, transmits or leaf_trans
  return covers, transmits


def graph_uses(scene: Scene, tables: PreparedMaterials, *, plan: MeshPlan, inst: InstanceMaterials) -> tuple[GraphUse, ...]:
  """What each material row's reachable leaves can do (`shader_graph.GraphUse`, the inputs of
  `continuation_mode`; empty for a scene without graphs).

  A material with a graph: the leaves that can shade (`GraphProgram.live_leaves`: no known zero
  weight), each its base row's values under what its bindings drive (a known value as it is, any
  other as possibly anything: ALPHA below 1 is coverage, TRANSMISSION above 0 transmission and on
  a base that is not thin-walled a medium, DISPERSION_SCALE above 0 on a transmitting leaf
  dispersion; a transmitting base that is not thin-walled bounds a medium too, whatever its
  weight, `optics.solid_leaves`), a leaf binding ALPHA or TRANSMISSION at all (`graph_opacity`),
  and a volume that is not a vacuum (a medium); without leaves, its own row. A material without a
  graph: 0 leaves and its own row. Both add what the instances showing the material bring (their
  alpha below 1, their translucent vertex colors, their transmissive shading bit).
  """
  graph = scene.graph
  if graph is None:
    return ()
  mats, extras = scene.materials, scene.material_extras
  m = len(mats)
  derived = tables.derived
  medium = (tables.optics.rows[:, ROW_MEDIUM, MEDIUM_IOR] > 0.0) | tables.optics.volume
  thin = np.asarray(mats.geometry_thin_walled) != 0
  transmission = np.asarray(derived.transmissive, bool) | thin | medium
  coverage = (derived.base[:, 3] < 1.0) | np.asarray(tables.alpha_map, bool) | (tables.cutoff > 0.0)
  dispersion = transmission & (material_values(mats, extras, "transmission_dispersion_scale") > 0.0)
  # What the instances showing a material bring to it.
  shown = np.asarray(inst.material, np.int64)
  valid = (shown >= 0) & (shown < m)
  see_through = inst.alpha < 1.0
  colored = np.flatnonzero(plan.vertex_colors).astype(np.int32)
  if len(colored):
    see_through = see_through.copy()
    see_through[colored] |= [_translucent_colors(scene, plan, colored[k : k + 1]) for k in range(len(colored))]
  inst_coverage = np.zeros(m, bool)
  inst_transmission = np.zeros(m, bool)
  np.logical_or.at(inst_coverage, shown[valid], see_through[valid])
  np.logical_or.at(inst_transmission, shown[valid], np.asarray(inst.transmissive, bool)[valid])

  def below_one(value: np.ndarray | None) -> bool:
    return value is None or bool(value[0] < 1.0)

  uses = []
  for k in range(m):
    cov, trans, med, disp = bool(inst_coverage[k]), bool(inst_transmission[k]), False, False
    opacity = False
    if not graph.has_graph(k) or graph.roots[k, ROOT_NLEAF] == 0:
      cov |= bool(coverage[k])
      trans |= bool(transmission[k])
      med |= bool(medium[k])
      disp |= bool(dispersion[k])
    if not graph.has_graph(k):
      uses.append(GraphUse(0, cov, trans, med, disp))
      continue
    known = graph.known_values(k)
    leaves = graph.live_leaves(k, known)
    for _, j in leaves:
      base = int(graph.leaves[j, LEAF_MATERIAL])
      bound = graph.leaf_bindings(j)
      value = functools.partial(graph.binding_value, known)
      leaf_cov = below_one(value(bound[Binding.ALPHA])) if Binding.ALPHA in bound else bool(coverage[base])
      if Binding.TRANSMISSION in bound:
        on = value(bound[Binding.TRANSMISSION])
        leaf_trans = on is None or bool(on[0] > 0.0)
        leaf_med = leaf_trans and not bool(thin[base])
      else:
        leaf_trans = bool(transmission[base])
        leaf_med = bool(medium[base]) or (bool(derived.transmissive[base]) and not bool(thin[base]))
      opacity |= Binding.ALPHA in bound or Binding.TRANSMISSION in bound
      if Binding.DISPERSION_SCALE in bound:
        scale = value(bound[Binding.DISPERSION_SCALE])
        leaf_disp = leaf_trans and may_be_nonzero(scale)
      else:
        leaf_disp = leaf_trans and bool(dispersion[base])
      cov, trans, med, disp = cov | leaf_cov, trans | leaf_trans, med | leaf_med, disp | leaf_disp
    vol = int(graph.roots[k, ROOT_VOLUME])
    if vol >= 0:
      for offset, semantic in enumerate(VOLUME_SEMANTICS):
        if semantic != Binding.G and may_be_nonzero(graph.binding_value(known, vol + offset)):
          med = True
    uses.append(GraphUse(len(leaves), cov, trans, med, disp, graph_opacity=opacity))
  return tuple(uses)


def _prepared_capabilities(
  scene: Scene, tables: PreparedMaterials, *, plan: MeshPlan, plans: UvPlans, rendered: Column[np.int32]
) -> PreparedMaterialCapabilities:
  """What every material of the scene uses (`PreparedMaterialCapabilities`: what a material edit
  can turn on for the rendered instances)."""
  every_mat = np.arange(len(scene.materials)).astype(np.int64)
  derived = tables.derived
  colored, vertex_alpha = _prepared_vertex_colors(scene, plan, rendered)
  covered = (derived.base[:, 3] < 1.0) | np.asarray(tables.alpha_map, bool) | (tables.cutoff > 0.0)
  graph_cover, graph_transmit = _graph_translucency(scene.graph, every_mat.tolist(), covered, derived.transmissive)
  _bases, coats = _graph_bases(scene.graph, every_mat.tolist())
  return PreparedMaterialCapabilities(
    textures=_texture_slots(tables, every_mat),
    world_uv=bool(np.any(plans.world)),
    alpha_cutout=bool(np.any(tables.cutoff > 0.0)),
    alpha_map=bool(np.any(tables.alpha_map)),
    has_alpha=bool(np.any((derived.base[:, 3] > 0.0) & (derived.base[:, 3] < 1.0))) or vertex_alpha or graph_cover,
    clearcoat=bool(np.any(derived.coat > 0.0)) or len(coats.weight) > 0,
    transmissive=bool(np.any(derived.transmissive)) or graph_transmit,
    vertex_colors=colored,
    layers=_layer_use(tables, every_mat, coats),
    unlit_emission=bool(
      np.any(np.asarray(scene.materials.ext_flags) & int(MaterialFlags.UNLIT | MaterialFlags.DISPLAY_EMISSION))
    ),
  )


def _prepared_vertex_colors(scene: Scene, plan: MeshPlan, rendered: Column[np.int32]) -> tuple[bool, bool]:
  """(the rendered meshes have vertex colors and a material reads vertex colors, one of those
  meshes' vertex colors has an alpha below 1): what a material edit can turn on."""
  color_counts = np.asarray(scene.meshes.color_num)[_host_meshes(plan, rendered)]
  colored = bool(np.any(color_counts > 0)) and bool(
    np.any(np.asarray(scene.materials.ext_flags) & int(MaterialFlags.VERTEX_COLOR))
  )
  return colored, colored and _translucent_colors(scene, plan, rendered)


def _host_meshes(plan: MeshPlan, instances: Column[np.int32]) -> Column[np.int64]:
  """The distinct host meshes the mesh instances among `instances` read."""
  core = plan.core[instances]
  return plan.used[np.unique(core[core >= 0])]


def _translucent_colors(scene: Scene, plan: MeshPlan, instances: Column[np.int32]) -> bool:
  """Whether a vertex color of the meshes of `instances` has an alpha below 1."""
  meshes = _host_meshes(plan, instances)
  colors = scene.meshes.colors
  return any(
    bool(np.any(colors[adr : adr + count, 3] < 1.0))
    for adr, count in zip(
      np.asarray(scene.meshes.color_adr)[meshes].tolist(), np.asarray(scene.meshes.color_num)[meshes].tolist(), strict=True
    )
  )


def _texture_slots(tables: PreparedMaterials, ids: Column[np.int64]) -> TextureSlots:
  """Texture roles of exactly the prepared material rows `ids`."""
  used = tables.texid[ids]

  def has(*roles: TexRole) -> bool:
    """Whether one of these rows binds a texture to one of `roles`."""
    return bool(np.any(used[:, [int(r) for r in roles]] >= 0))

  return TextureSlots(
    base_color=has(TexRole.RGB, TexRole.RGBA),
    normal=has(TexRole.NORMAL),
    orm=has(TexRole.ORM),
    emissive=has(TexRole.EMISSIVE),
    opacity=has(TexRole.OPACITY),
    diffuse_roughness=used.shape[1] > int(TexRole.DIFFUSE_ROUGHNESS) and has(TexRole.DIFFUSE_ROUGHNESS),
    layered=used.shape[1] > int(TexRole.FUZZ) and has(TexRole.ANISOTROPY, TexRole.FUZZ),
    coat_normal=used.shape[1] > int(TexRole.COAT_NORMAL) and has(TexRole.COAT_NORMAL),
    specular_color=used.shape[1] > int(TexRole.SPECULAR_COLOR) and has(TexRole.SPECULAR_COLOR),
    scaled_normal=bool(np.any(tables.scaled_normal_maps()[ids])),
  )


def _layer_use(tables: PreparedMaterials, ids: Column[np.int64], coats: _GraphCoats) -> LayerUse:
  """The layered lobes of exactly the material rows `ids`, with what graph leaves change on their
  `coats`."""
  layers = tables.derived.layers
  flags = tables.layer_flags[ids]
  own = (flags & int(LayerFlag.COAT_BASE_NORMAL)) == 0
  coated = (tables.derived.coat[ids] > 0.0) | np.isin(ids, coats.weight)
  mapped = tables.texid.shape[1] > int(TexRole.ANISOTROPY) and bool(np.any(tables.texid[ids, TexRole.ANISOTROPY] >= 0))
  has_base_nmap = tables.texid[ids, int(TexRole.NORMAL)] >= 0
  return LayerUse(
    anisotropy=bool(np.any(layers.anisotropy[ids, 0] != 0.0)) or mapped,
    fuzz=bool(np.any(layers.fuzz[ids, 0] > 0.0)),
    coat=bool(np.any(coated & ((flags & int(LayerFlag.COAT_OPENPBR)) != 0))),
    coat_own_normal=bool(np.any(coated & own & has_base_nmap)),
    coat_bound_normal=bool(np.any(coated & (np.isin(ids, coats.normal) | (own & np.isin(ids, coats.base_normal))))),
  )
