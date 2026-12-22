"""The inputs a material's shader graph makes active, resolved leaf by leaf for the check of the
inputs the core does not render (`scene.model.unsupported`).

`BINDING_RULES` names, for every `Binding`, the input it drives and whether the renderer reads it
from a graph: read (no rule), not yet (its `Unsupported` rule: the native one of the same OpenPBR
input, or a graph-only one), or only shaping a main binding (`parent`). `resolve_inputs` replaces
the native check of every material with a graph by the ordered `InputUse` records of its reachable
leaves and volume: what `MaterialUse.check` refuses from, with the native inputs of materials
without a graph checked as before.

A graph is read statically (`GraphProgram.known_values`): a register's value is known where its
last definition in its root's code is a CONST instruction (the compiler folds constants), anything
else (an image, a spatial input, an unknown value) may be anything. A leaf whose path weight is a
known zero never shades (`GraphProgram.live_leaves`, the reading `capabilities.graph_uses` takes
for the dispatch too).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Final

import numpy as np

from raywarp.scene.model.shader_graph import (
  LEAF_MATERIAL,
  ROOT_NLEAF,
  ROOT_VOLUME,
  VOLUME_SEMANTICS,
  Binding,
  GraphProgram,
  may_be_nonzero,
)
from raywarp.scene.model.unsupported import (
  GATE_WRITERS,
  UNSUPPORTED,
  InputUse,
  MaterialUse,
  Unsupported,
  UnsupportedInputError,
)


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class BindingRule:
  """What a binding drives and whether the renderer reads it from a graph.

  Attributes:
    field: the input it drives (the OpenPBR input, or a graph-only name).
    rule: why it is refused while the renderer does not read it (None: read, or `parent`).
    parent: the binding it only shapes: refused with that one, never on its own.
  """

  field: str
  rule: Unsupported | None
  parent: Binding | None = None

  def __post_init__(self) -> None:
    """Refuses a binding that has both a rule and a parent."""
    if self.rule is not None and self.parent is not None:
      raise ValueError(f"{self.field}: a binding is refused on its own or follows a parent, not both")


def _native(field: str) -> Unsupported:
  """The native rule of OpenPBR input `field` (`unsupported.UNSUPPORTED`)."""
  return next(u for u in UNSUPPORTED if u.field == field)


def _graph_only(field: str, reason: str, fix: str, gates: tuple[str, ...] = ()) -> Unsupported:
  return Unsupported(field=field, gates=gates, reason=reason, fix=fix)


_BUMP_FIX: Final = "disconnect the Bump node (or the Normal Map into it) from the shader's Normal input"
_VOLUME_FIX: Final = "disconnect the material's Volume output, or set its density and emission to 0"

# Every Binding (by its number), what it drives and whether a graph may drive it today.
BINDING_RULES: Final[Mapping[Binding, BindingRule]] = {
  Binding.BASE_COLOR: BindingRule(field="base_color", rule=None),
  Binding.ROUGHNESS: BindingRule(field="specular_roughness", rule=None),
  Binding.METALNESS: BindingRule(field="base_metalness", rule=None),
  Binding.ALPHA: BindingRule(
    field="geometry_opacity",
    rule=_graph_only(
      "geometry_opacity",
      "a graph does not drive the opacity yet",
      "disconnect the link into the shader's Alpha (the base material's opacity applies)",
    ),
  ),
  Binding.TRANSMISSION: BindingRule(
    field="transmission_weight",
    rule=_graph_only(
      "transmission_weight",
      "a graph does not drive the transmission yet",
      "disconnect the link into the shader's Transmission Weight (the base material's applies)",
    ),
  ),
  Binding.EMISSION: BindingRule(field="emission_color", rule=None),
  Binding.IOR: BindingRule(
    field="specular_ior",
    rule=_graph_only(
      "specular_ior",
      "a graph does not drive the index of refraction yet",
      "disconnect the link into the shader's IOR (the base material's applies)",
    ),
  ),
  Binding.NORMAL: BindingRule(field="geometry_normal", rule=None),
  Binding.COAT: BindingRule(field="coat_weight", rule=None),
  Binding.TANGENT: BindingRule(field="geometry_tangent", rule=_native("geometry_tangent")),
  Binding.HEIGHT: BindingRule(
    field="bump.height", rule=_graph_only("bump.height", "no bump mapping from a graph height yet", _BUMP_FIX)
  ),
  Binding.STRENGTH: BindingRule(
    field="bump.strength", rule=_graph_only("bump.strength", "no bump mapping from a graph height yet", _BUMP_FIX)
  ),
  Binding.DISTANCE: BindingRule(
    field="bump.distance", rule=_graph_only("bump.distance", "no bump mapping from a graph height yet", _BUMP_FIX)
  ),
  Binding.FILTER_WIDTH: BindingRule(
    field="bump.filter_width",
    rule=_graph_only("bump.filter_width", "no bump mapping from a graph height yet", _BUMP_FIX),
  ),
  Binding.INVERT: BindingRule(
    field="bump.invert", rule=_graph_only("bump.invert", "no bump mapping from a graph height yet", _BUMP_FIX)
  ),
  Binding.OBJECT_SPACE: BindingRule(
    field="bump.object_space",
    rule=_graph_only("bump.object_space", "no bump mapping from a graph height yet", _BUMP_FIX),
  ),
  Binding.INPUT_NORMAL: BindingRule(
    field="bump.input_normal",
    rule=_graph_only("bump.input_normal", "a bump's input normal from a graph is not read yet", _BUMP_FIX),
  ),
  Binding.FILM_WEIGHT: BindingRule(field="thin_film_weight", rule=_native("thin_film_weight")),
  Binding.FILM_THICKNESS_UM: BindingRule(field="thin_film_thickness", rule=None, parent=Binding.FILM_WEIGHT),
  Binding.FILM_IOR: BindingRule(field="thin_film_ior", rule=None, parent=Binding.FILM_WEIGHT),
  Binding.COAT_TANGENT: BindingRule(field="geometry_coat_tangent", rule=_native("geometry_coat_tangent")),
  Binding.COAT_ANISOTROPY: BindingRule(field="coat_roughness_anisotropy", rule=_native("coat_roughness_anisotropy")),
  Binding.DISPERSION_SCALE: BindingRule(field="transmission_dispersion_scale", rule=_native("transmission_dispersion_scale")),
  Binding.ABBE: BindingRule(field="transmission_dispersion_abbe_number", rule=None, parent=Binding.DISPERSION_SCALE),
  Binding.SUBSURFACE_G: BindingRule(field="subsurface_scatter_anisotropy", rule=_native("subsurface_scatter_anisotropy")),
  Binding.SUBSURFACE_RADIUS_M: BindingRule(
    field="subsurface_radius",
    rule=_graph_only(
      "subsurface_radius",
      "a graph does not drive the subsurface radius yet",
      "disconnect the link into the shader's Subsurface Radius",
      ("subsurface_weight",),
    ),
  ),
  Binding.SUBSURFACE_COLOR: BindingRule(
    field="subsurface_color",
    rule=_graph_only(
      "subsurface_color",
      "a graph does not drive the subsurface color yet",
      "disconnect the link into the shader's Subsurface color",
      ("subsurface_weight",),
    ),
  ),
  Binding.SIGMA_A: BindingRule(
    field="volume.sigma_a", rule=_graph_only("volume.sigma_a", "no volume absorption from a graph yet", _VOLUME_FIX)
  ),
  Binding.SIGMA_S: BindingRule(
    field="volume.sigma_s", rule=_graph_only("volume.sigma_s", "no volume scattering from a graph yet", _VOLUME_FIX)
  ),
  Binding.G: BindingRule(field="volume.g", rule=None, parent=Binding.SIGMA_S),
  Binding.VOLUME_EMISSION: BindingRule(
    field="volume.emission", rule=_graph_only("volume.emission", "no volume emission from a graph yet", _VOLUME_FIX)
  ),
  Binding.IMAGE: BindingRule(field="image", rule=None),
}
# The bindings that drive a native rule's input (`UNSUPPORTED`), by that input.
_OVERRIDES: Final = {r.rule.field: b for b, r in BINDING_RULES.items() if r.rule is not None and r.rule in UNSUPPORTED}
# Gate input -> the leaf binding that replaces it (a gate without one reads the base row).
_GATE_BINDINGS: Final = {"transmission_weight": Binding.TRANSMISSION, "coat_weight": Binding.COAT}
# The bump's height path (10-15): off with a known zero strength or distance; 16 stands alone.
_BUMP_HEIGHT: Final = (
  Binding.HEIGHT,
  Binding.STRENGTH,
  Binding.DISTANCE,
  Binding.FILTER_WIDTH,
  Binding.INVERT,
  Binding.OBJECT_SPACE,
)
# The inputs a texture alone sets (no constant: `unsupported._sets`).
_BOUND_ONLY: Final = frozenset({"geometry_tangent", "geometry_coat_tangent"})
# Gates: the inputs whose value > 0 switches a rule's lobe on.
GATES: Final = ("transmission_weight", "coat_weight", "subsurface_weight")


@dataclasses.dataclass(frozen=True, slots=True)
class _Leaf:
  """A surface leaf being resolved: its ordinal (-1: the root's own surface), base row, bindings."""

  ordinal: int
  base: int
  bindings: Mapping[Binding, int]


def resolve_inputs(use: MaterialUse, graph: GraphProgram, gate_on: Mapping[str, np.ndarray]) -> MaterialUse:
  """`use` with every material that has a graph resolved from its reachable leaves and volume
  (`MaterialUse.resolved`: the ordered `InputUse` records that replace its native check; empty:
  nothing to refuse). Materials without a graph keep their native check.

  Args:
    use: the native record (`MaterialUse.of`) of the scene's materials.
    graph: the scene's graph program (`Scene.graph`).
    gate_on: gate input (`GATES`) -> (m,) the materials whose value is > 0.
  """
  names = use.materials
  resolved: dict[int, tuple[InputUse, ...]] = {}
  for k in range(graph.nmaterial):
    if not graph.has_graph(k):
      continue
    known = graph.known_values(k)
    root = graph.roots[k]
    leaves = [_Leaf(o, int(graph.leaves[j, LEAF_MATERIAL]), graph.leaf_bindings(j)) for o, j in graph.live_leaves(k, known)]
    if root[ROOT_NLEAF] == 0:
      leaves = [_Leaf(-1, k, {})]  # no surface leaves: the root's own surface (`graph_leaf`'s (-1, k, 1))
    items: list[tuple[tuple[int, int, int, int], InputUse]] = []
    where = f"root {names[k]!r} (row {k})"
    for leaf in leaves:
      items += _leaf_items(use, graph, known, gate_on, leaf, where)
    if root[ROOT_VOLUME] >= 0:
      for offset, semantic in enumerate(VOLUME_SEMANTICS):
        rule = BINDING_RULES[semantic].rule
        row = int(root[ROOT_VOLUME]) + offset
        if rule is not None and may_be_nonzero(graph.binding_value(known, row)):
          detail = f"{where}, volume, {semantic.name} (binding row {row}): disconnect or replace that link"
          items.append(((1, int(semantic), -1, row), InputUse(rule=rule, detail=detail)))
    resolved[k] = tuple(u for _, u in sorted(items, key=lambda item: item[0]))
  return dataclasses.replace(use, resolved=resolved)


def refuse_graph_deformables(use: MaterialUse, deformables: Sequence[int]) -> None:
  """Raises for the first deformable whose material has a node graph (a key of `use.resolved`,
  `resolve_inputs`): a deformable shades with its material's own inputs.

  Raises:
    UnsupportedInputError: naming the deformable and its material.
  """
  for i, k in enumerate(deformables):
    if k in use.resolved:
      name = use.materials[k]
      raise UnsupportedInputError(
        instance=f"deformable {i}",
        material=name,
        field="shader graph",
        message=(
          f"deformable {i}: material {name!r} has a shader graph; raywarp shades a deformable with its "
          "material's own inputs only. Fix: give the deformable a material without a shader graph"
        ),
      )


def refuse_lost_generated(use: MaterialUse, graph: GraphProgram | None, lost: Mapping[int, str], *, any_material: bool) -> None:
  """Raises for the first instance of `lost` (instance -> what its mesh is) that can show a
  material whose graph reads Generated coordinates (`GraphProgram.reads_generated`): its own
  material, any with `any_material` (a per-world or binding table chooses materials). Generated
  reads the source mesh's coordinates in its texture space; a mesh baked from its source object by
  a declared map or deformed in place keeps neither, so it needs its own generated values, which no
  box of the mesh rendered stands in for.

  Raises:
    UnsupportedInputError: naming the instance, its material and the missing generated values.
  """
  if graph is None or not lost:
    return
  reads = [m < graph.nmaterial and graph.reads_generated(m) for m in range(len(use.materials))]
  for i, missing in sorted(lost.items()):
    own = int(use.instance_material[i]) if i < len(use.instance_material) else -1
    shown = [m for m, r in enumerate(reads) if r] if any_material else ([own] if own >= 0 and reads[own] else [])
    if shown:
      name = use.materials[shown[0]]
      instance = use.instances[i]
      raise UnsupportedInputError(
        instance=instance,
        material=name,
        field="generated",
        message=(
          f"{instance}: material {name!r} reads Generated coordinates, and the instance shows {missing}: it needs "
          "its mesh's generated values (the source mesh's texture-space coordinates of each point), which raywarp "
          "takes no input for yet. Fix: read Object or UV coordinates instead"
        ),
      )


def _leaf_items(
  use: MaterialUse,
  graph: GraphProgram,
  known: Mapping[int, np.ndarray],
  gate_on: Mapping[str, np.ndarray],
  leaf: _Leaf,
  where: str,
) -> list[tuple[tuple[int, int, int, int], InputUse]]:
  """The (order key, record) of every input leaf `leaf` makes active: the native rules in
  `UNSUPPORTED` order (a graph binding of the input in place of the base row's value), then the
  graph-only bindings it links."""
  names = use.materials
  base = leaf.base
  at = f"{where}, " + (f"leaf {leaf.ordinal}, base {names[base]!r} (row {base})" if leaf.ordinal >= 0 else "its own surface")
  items = []

  def gates(rule: Unsupported) -> tuple[bool, tuple[str, ...], str]:
    """(generated, pending gates, note) of `rule`'s gates on this leaf."""
    pending: list[str] = []
    notes = []
    for gate in rule.gates:
      over = _GATE_BINDINGS.get(gate)
      if over is not None and over in leaf.bindings:
        row = leaf.bindings[over]
        if not may_be_nonzero(graph.binding_value(known, row)):
          return False, (), ""  # a known zero overrides every per-world value
        notes.append(f"gate {gate} driven by {over.name} (binding row {row})")
      elif not bool(gate_on[gate][base]):
        if gate not in GATE_WRITERS:
          return False, (), ""
        pending.append(gate)
    return True, tuple(pending), "".join(f", {n}" for n in notes)

  for order, rule in enumerate(UNSUPPORTED):
    semantic = _OVERRIDES.get(rule.field)
    if semantic is not None and semantic in leaf.bindings:
      row = leaf.bindings[semantic]
      active = rule.field in _BOUND_ONLY or may_be_nonzero(graph.binding_value(known, row))
      source = f"{semantic.name} (binding row {row})"
      fix = f"disconnect or replace the link into {rule.field} ({semantic.name})"
    else:
      row = -1
      sets = use.sets.get(rule.field)
      active = sets is not None and bool(sets[base])
      source = f"{rule.field} set on the base material"
      fix = rule.fix
    if not active:
      continue
    on, pending, note = gates(rule)
    if on:
      shown = rule if fix == rule.fix else dataclasses.replace(rule, fix=fix)
      items.append(((0, order, leaf.ordinal, row), InputUse(rule=shown, pending=pending, detail=f"{at}, {source}{note}")))
  bump_off = graph.bump_off(known, leaf.bindings)
  for semantic, row in sorted(leaf.bindings.items()):
    rule = BINDING_RULES[semantic].rule
    if rule is None or rule in UNSUPPORTED or (bump_off and semantic in _BUMP_HEIGHT):
      continue
    on, pending, note = gates(rule)
    if on:
      detail = f"{at}, {semantic.name} (binding row {row}){note}: disconnect or replace that link"
      items.append(((1, int(semantic), leaf.ordinal, row), InputUse(rule=rule, pending=pending, detail=detail)))
  return items
