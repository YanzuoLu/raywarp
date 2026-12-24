"""The inputs a material's shader graph makes active (`scene.model.graph_inputs`), checked at upload
with the native ones (`upload.materials.material_use`): per reachable leaf, its base row's native
inputs unless a binding overrides them, the graph-only bindings it links, gates read on the same
leaf, and the root's volume; leaves of a known zero weight and the root row's own unused surface are
not checked. At upload a deformable with a graph is refused, a coat binding turns the coat on and
a read of UV set 1 uploads that set."""

from __future__ import annotations

from collections.abc import Callable, Collection

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.upload.materials import material_use
from raywarp.core.pipeline.upload.media import scene_media
from raywarp.scene.model.graph_inputs import BINDING_RULES, BindingRule, refuse_graph_deformables
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, GraphProgram, Op, Value
from raywarp.scene.model.types import MaterialFlags
from raywarp.scene.model.unsupported import UNSUPPORTED, MaterialUse, UnsupportedInputError

E = rw.scene.OpenPbrExtras
_PATH = "/World/ball"
_FILM = rw.Material(extras=E(thin_film_weight=1.0, thin_film_thickness=0.4), name="film")
_PLAIN = rw.Material(name="plain")

Graph = Callable[[GraphBuilder, list[int]], GraphProgram]


def _scene(graph: Graph, *leaves: rw.Material, root: rw.Material | None = None, plain: rw.Material | None = None) -> rw.Scene:
  """One ball showing material "root", shaded by `graph(builder, ids of leaves)`; `plain`, when
  given, on a second ball without a graph."""
  b = rw.SceneBuilder()
  rid = b.add_material(root or rw.Material(name="root"))
  ids = [b.add_material(m) for m in leaves]
  b.set_material_graph(rid, graph(GraphBuilder(), ids))
  b.add_instance("sphere", size=(0.4, 0.0, 0.0), material=rid, xform=np.c_[np.eye(3), [0.0, 0.0, 0.4]], path=_PATH)
  if plain is not None:
    pid = b.add_material(plain)
    b.add_instance("sphere", size=(0.4, 0.0, 0.0), material=pid, xform=np.c_[np.eye(3), [0.0, 0.0, 1.4]], path="/World/other")
  return b.build()


def _use(scene: rw.Scene) -> MaterialUse:
  paths = [_PATH, "/World/other"][: len(scene.instances)]
  return material_use(scene, paths, scene.instances.material.tolist())


def _refused(scene: rw.Scene, dynamic: Collection[str] = ()) -> UnsupportedInputError:
  with pytest.raises(UnsupportedInputError) as caught:
    _use(scene).check(dynamic=dynamic)
  return caught.value


def _varying(b: GraphBuilder) -> Value:
  """A scalar the compiler cannot fold (the window x)."""
  return b.node(Op.SEPARATE, [b.node(Op.WINDOW, [])], output=0)


def _mix(*bindings: dict[Binding, Callable[[GraphBuilder], Value]], fac: float | None = None) -> Graph:
  """A Mix Shader of one leaf per entry (base: the leaf material of the same index), by a varying
  factor or the constant `fac`; three or more leaves chain on the second input."""

  def graph(b: GraphBuilder, ids: list[int]) -> GraphProgram:
    leaves = [b.leaf(ids[i], {s: v(b) for s, v in d.items()}) for i, d in enumerate(bindings)]
    tree = leaves[-1]
    for leaf in reversed(leaves[:-1]):
      tree = b.mix(b.const(fac) if fac is not None else _varying(b), leaf, tree)
    return b.build(tree)

  return graph


def _const(value: float | tuple[float, ...]) -> Callable[[GraphBuilder], Value]:
  return lambda b: b.const(value)


# The table ---------------------------------------------------------------------------------------


def test_every_binding_has_one_rule_and_native_rows_reference_the_native_rule() -> None:
  assert list(BINDING_RULES) == list(Binding)
  native = {u.field: u for u in UNSUPPORTED}
  for semantic, entry in BINDING_RULES.items():
    assert entry.rule is None or entry.parent is None, semantic
    if entry.rule is not None and entry.rule.field in native:
      assert entry.rule is native[entry.rule.field], semantic
    if entry.parent is not None:
      assert BINDING_RULES[entry.parent].rule is not None, semantic
  read = {s for s, e in BINDING_RULES.items() if e.rule is None and e.parent is None}
  assert read == {
    Binding.BASE_COLOR,
    Binding.ROUGHNESS,
    Binding.METALNESS,
    Binding.EMISSION,
    Binding.HEIGHT,
    Binding.STRENGTH,
    Binding.DISTANCE,
    Binding.FILTER_WIDTH,
    Binding.INVERT,
    Binding.OBJECT_SPACE,
    Binding.INPUT_NORMAL,
    Binding.NORMAL,
    Binding.COAT,
    Binding.COAT_NORMAL,
    Binding.COAT_ROUGHNESS,
    Binding.IMAGE,
  }
  with pytest.raises(ValueError, match="not both"):
    BindingRule(field="x", rule=UNSUPPORTED[0], parent=Binding.FILM_WEIGHT)


# Leaves ------------------------------------------------------------------------------------------


def test_a_leaf_refuses_its_base_rows_native_input_naming_root_leaf_and_base() -> None:
  e = _refused(_scene(_mix({}, {}), _PLAIN, _FILM))
  assert (e.instance, e.material, e.field) == (_PATH, "root", "thin_film_weight")
  assert "[root 'root' (row 0), leaf 1, base 'film' (row 2), thin_film_weight set on the base material]" in str(e)
  assert "Fix:" in str(e)


def test_the_root_rows_own_surface_is_checked_only_without_surface_leaves() -> None:
  root = rw.Material(extras=E(thin_film_weight=1.0), name="root")
  _use(_scene(_mix({}, {}), _PLAIN, _PLAIN, root=root)).check()
  vacuum = {s: _const((0.0, 0.0, 0.0)) for s in (Binding.SIGMA_A, Binding.SIGMA_S, Binding.VOLUME_EMISSION)}

  def volume_only(b: GraphBuilder, _ids: list[int]) -> GraphProgram:
    return b.build(None, volume={**{s: v(b) for s, v in vacuum.items()}, Binding.G: b.const(0.0)})

  e = _refused(_scene(volume_only, root=root))
  assert e.field == "thin_film_weight" and "its own surface" in str(e)


def test_a_leaf_of_a_known_zero_weight_is_not_checked_and_both_sides_of_add_are() -> None:
  _use(_scene(_mix({}, {}, fac=0.0), _PLAIN, _FILM)).check()
  assert _refused(_scene(_mix({}, {}, fac=0.5), _PLAIN, _FILM)).field == "thin_film_weight"

  def add(b: GraphBuilder, ids: list[int]) -> GraphProgram:
    return b.build(b.add(b.leaf(ids[0]), b.leaf(ids[1])))

  assert _refused(_scene(add, _PLAIN, _FILM)).field == "thin_film_weight"


def test_a_graph_override_replaces_the_base_value() -> None:
  # A constant zero hides the base row's film; a varying one sets a film the base row lacks.
  _use(_scene(_mix({Binding.FILM_WEIGHT: _const(0.0)}, {}), _FILM, _PLAIN)).check()
  e = _refused(_scene(_mix({Binding.FILM_WEIGHT: _varying}, {}), _PLAIN, _PLAIN))
  assert e.field == "thin_film_weight" and "FILM_WEIGHT (binding row" in str(e)
  assert "Fix: disconnect or replace the link into thin_film_weight (FILM_WEIGHT)" in str(e)
  # A film's shape alone follows the film: never refused on its own.
  _use(_scene(_mix({Binding.FILM_THICKNESS_UM: _varying, Binding.FILM_IOR: _varying}, {}), _PLAIN, _PLAIN)).check()


def test_graph_only_bindings_are_refused_while_linked_even_to_a_constant() -> None:
  for semantic, field in (
    (Binding.ALPHA, "geometry_opacity"),
    (Binding.TRANSMISSION, "transmission_weight"),
  ):
    e = _refused(_scene(_mix({semantic: _const(0.0)}, {}), _PLAIN, _PLAIN))
    assert e.field == field and f"leaf 0, base 'plain' (row 1), {semantic.name} (binding row" in str(e)


def test_a_bound_index_is_refused_only_where_the_surface_transmits() -> None:
  ior = {Binding.IOR: _const(1.8)}
  _use(_scene(_mix(ior, {}), _PLAIN, _PLAIN)).check()
  glass = rw.Material(transmission_weight=1.0, name="glass")
  assert _refused(_scene(_mix(ior, {}), glass, _PLAIN)).field == "specular_ior"


# Gates -------------------------------------------------------------------------------------------


def test_gates_are_read_on_the_same_leaf() -> None:
  anisotropic = rw.Material(extras=E(coat_roughness_anisotropy=0.5), name="anisotropic")
  coated = rw.Material(coat_weight=1.0, name="coated")
  # One leaf sets the input, the other opens the gate: nothing is active.
  _use(_scene(_mix({}, {}), anisotropic, coated)).check()
  # A per-world coat weight could open it.
  e = _refused(_scene(_mix({}, {}), anisotropic, coated), dynamic={"material.coat_weight"})
  assert e.field == "coat_roughness_anisotropy" and "coat_weight written per world" in str(e)


def test_a_bound_gate_decides_for_its_leaf() -> None:
  anisotropic = rw.Material(coat_weight=1.0, extras=E(coat_roughness_anisotropy=0.5), name="anisotropic")
  # COAT bound to a constant zero closes the gate whatever is written per world.
  _use(_scene(_mix({Binding.COAT: _const(0.0)}, {}), anisotropic, _PLAIN)).check(dynamic={"material.coat_weight"})
  # COAT driven by the graph opens it on a base whose coat weight is 0.
  closed = rw.Material(extras=E(coat_roughness_anisotropy=0.5), name="closed")
  e = _refused(_scene(_mix({Binding.COAT: _varying}, {}), closed, _PLAIN))
  assert e.field == "coat_roughness_anisotropy" and "gate coat_weight driven by COAT" in str(e)
  # A constant zero TRANSMISSION closes dispersion yet is refused itself.
  glass = rw.Material(transmission_weight=1.0, extras=E(transmission_dispersion_scale=1.0), name="glass")
  assert _refused(_scene(_mix({Binding.TRANSMISSION: _const(0.0)}, {}), glass, _PLAIN)).field == "transmission_weight"


def test_subsurface_bindings_follow_the_base_rows_subsurface_weight() -> None:
  color = {Binding.SUBSURFACE_COLOR: _const((0.8, 0.2, 0.2))}
  _use(_scene(_mix(color, {}), _PLAIN, _PLAIN)).check(dynamic={"material.coat_weight", "instance.shading"})
  skin = rw.Material(extras=E(subsurface_weight=1.0), name="skin")
  assert _refused(_scene(_mix(color, {}), skin, _PLAIN)).field == "subsurface_color"


# Bump and volume ---------------------------------------------------------------------------------


def test_bump_can_bind_all_inputs() -> None:
  values = {Binding.HEIGHT: _varying, Binding.INPUT_NORMAL: lambda b: b.node(Op.NORMAL, []),
            Binding.STRENGTH: _const(0.7), Binding.DISTANCE: _const(0.1), Binding.FILTER_WIDTH: _const(0.2),
            Binding.INVERT: _const(1.0), Binding.OBJECT_SPACE: _const(1.0)}
  _use(_scene(_mix(values, {}), _PLAIN, _PLAIN)).check()


@pytest.mark.parametrize(
  ("bindings", "fac", "on"),
  [
    ({}, None, False),
    ({Binding.HEIGHT: _varying}, None, True),
    ({Binding.HEIGHT: _varying, Binding.STRENGTH: _const(0.0)}, None, False),
    ({Binding.HEIGHT: _varying, Binding.DISTANCE: _const(0.0)}, None, False),
    ({Binding.HEIGHT: _varying}, 1.0, False),  # the bumping leaf weighs a known 0
  ],
)
def test_a_live_height_whose_bump_is_not_off_bumps(bindings: dict, fac: float | None, on: bool) -> None:
  assert _mix(bindings, {}, fac=fac)(GraphBuilder(), [1, 2]).has_bump(0) is on


def test_a_graph_that_can_bump_sets_the_run_time_bit_on_a_material_no_instance_shows_yet() -> None:
  for bindings, on in (({}, False), ({Binding.HEIGHT: _varying}, True)):
    b = rw.SceneBuilder()
    rid = b.add_material(rw.Material(name="root"))
    ids = [b.add_material(_PLAIN), b.add_material(_PLAIN)]
    b.set_material_graph(rid, _mix(bindings, {})(GraphBuilder(), ids))
    b.add_instance("sphere", size=(0.4, 0.0, 0.0), material=ids[0], path=_PATH)
    gpu = rw.upload(b.build(), "cpu")
    assert gpu.graph is not None and gpu.graph.has_bump is on


def _volume(**values: float | tuple[float, ...] | Callable[[GraphBuilder], Value]) -> Graph:
  coefficients = {Binding.SIGMA_A: (0.0,) * 3, Binding.SIGMA_S: (0.0,) * 3, Binding.G: 0.0, Binding.VOLUME_EMISSION: (0.0,) * 3}
  coefficients.update({Binding[k]: v for k, v in values.items()})

  def graph(b: GraphBuilder, ids: list[int]) -> GraphProgram:
    return b.build(b.leaf(ids[0]), volume={s: v(b) if callable(v) else b.const(v) for s, v in coefficients.items()})

  return graph


def test_a_volume_of_constant_coefficients_passes_and_one_that_varies_is_refused() -> None:
  _use(_scene(_volume(), _PLAIN)).check()
  _use(_scene(_volume(SIGMA_A=(0.5, 0.5, 0.5), SIGMA_S=(0.1, 0.2, 0.3), G=0.6, VOLUME_EMISSION=(1.0, 0.0, 0.0)), _PLAIN)).check()
  e = _refused(_scene(_volume(SIGMA_A=_varying), _PLAIN))
  assert e.field == "volume.sigma_a" and "root 'root' (row 0), volume, SIGMA_A (binding row" in str(e)
  assert _refused(_scene(_volume(VOLUME_EMISSION=_varying), _PLAIN)).field == "volume.emission"
  _use(_scene(_volume(G=_varying), _PLAIN)).check()  # an anisotropy follows the scattering
  assert _refused(_scene(_volume(SIGMA_S=(0.1, 0.1, 0.1), G=_varying), _PLAIN)).field == "volume.sigma_s"


def test_a_volume_that_changes_between_frames_passes_and_takes_the_params_of_a_frame() -> None:
  """Its coefficients hold everywhere in it at any one frame. An empty first frame still bounds a medium."""
  scene = _scene(_volume(SIGMA_A=lambda b: b.variable("density", b.const((0.0, 0.0, 0.0))), SIGMA_S=(0.1, 0.2, 0.3)), rw.Material(transmission_weight=1.0))
  _use(scene).check()
  graph = scene.graph
  assert graph is not None
  rows = graph.volume_rows(0)
  assert {s for s, (_, varies) in rows.items() if varies} == {Binding.SIGMA_A}
  media = scene_media(scene, "cpu")
  assert media is not None and media.rows.bounds[0]
  params = graph.params.copy()
  params[rows[Binding.SIGMA_A][0], :3] = 1.0, 2.0, 3.0
  media.write_graph_volumes(graph, params)
  assert media.table.sigma_a.numpy()[0].tolist() == [1.0, 2.0, 3.0]
  np.testing.assert_allclose(media.table.sigma_s.numpy()[0], (0.1, 0.2, 0.3), rtol=1e-6)


# Order and wiring --------------------------------------------------------------------------------


def test_native_inputs_come_first_then_graph_only_ones_by_semantic() -> None:
  assert _refused(_scene(_mix({Binding.ALPHA: _varying}, {}), _FILM, _PLAIN)).field == "thin_film_weight"
  # Leaf 0 links IOR (6), leaf 1 ALPHA (3): ALPHA first.
  assert _refused(_scene(_mix({Binding.IOR: _varying}, {Binding.ALPHA: _varying}), _PLAIN, _PLAIN)).field == "geometry_opacity"


def test_materials_without_a_graph_keep_their_native_check() -> None:
  e = _refused(_scene(_mix({}, {}), _PLAIN, _PLAIN, plain=rw.Material(extras=E(thin_film_weight=1.0), name="other")))
  assert (e.instance, e.material) == ("/World/other", "other") and "[" not in str(e)


def test_the_upload_refuses_before_any_upload_work_and_keeps_the_resolution() -> None:
  scene = _scene(_mix({Binding.ALPHA: _varying}, {}), _PLAIN, _PLAIN)
  with pytest.raises(UnsupportedInputError, match="geometry_opacity"):
    rw.upload(scene, "cpu")
  assert "gpu.upload" not in scene.report.timings
  shell = rw.Material(extras=E(thin_film_weight=1.0), name="root")
  gpu = rw.upload(_scene(_mix({Binding.ROUGHNESS: _varying}, {}), _PLAIN, _PLAIN, root=shell), "cpu")
  assert gpu.material_use.resolved == {0: ()}
  gpu.material_use.check()


# Upload ------------------------------------------------------------------------------------------


def test_a_deformable_with_a_graph_material_is_refused() -> None:
  use = _use(_scene(_mix({}, {}), _PLAIN, _PLAIN))
  refuse_graph_deformables(use, [1, 2])
  with pytest.raises(UnsupportedInputError) as caught:
    refuse_graph_deformables(use, [1, 0])
  e = caught.value
  assert (e.instance, e.material, e.field) == ("deformable 1", "root", "shader graph")


@pytest.mark.parametrize(("coat", "on"), [(None, False), (_const(0.0), False), (_const(0.5), True), (_varying, True)])
def test_a_coat_binding_turns_on_the_coat_of_a_base_without_one(coat: Callable[[GraphBuilder], Value] | None, on: bool) -> None:
  bindings = {} if coat is None else {Binding.COAT: coat}
  gpu = rw.upload(_scene(_mix(bindings, {}), _PLAIN, _PLAIN), "cpu")
  assert gpu.capabilities.clearcoat is on


@pytest.mark.parametrize(
  ("semantic", "shared", "on"),
  [
    (None, False, False),
    (Binding.NORMAL, False, True),
    (Binding.HEIGHT, False, True),
    (Binding.NORMAL, True, False),
    (Binding.COAT_NORMAL, True, True),
  ],
)
def test_a_graph_normal_gives_a_coat_its_own_frame(semantic: Binding | None, shared: bool, on: bool) -> None:
  flags = int(MaterialFlags.COAT_BASE_NORMAL) if shared else 0
  coated = rw.Material(coat_weight=1.0, ext=rw.scene.RaywarpExt(flags=flags), name="coated")
  value = _varying if semantic == Binding.HEIGHT else lambda b: b.node(Op.NORMAL, [])
  bindings = {} if semantic is None else {semantic: value}
  gpu = rw.upload(_scene(_mix(bindings, {}), coated, _PLAIN), "cpu")
  assert gpu.capabilities.layers.coat_bound_normal is on


@pytest.mark.parametrize("uv_set", [0, 1])
def test_a_graph_reading_the_second_uv_set_uploads_it(uv_set: int) -> None:
  b = rw.SceneBuilder()
  rid = b.add_material(rw.Material(name="root"))
  leaf = b.add_material(_PLAIN)
  g = GraphBuilder()
  b.set_material_graph(rid, g.build(g.leaf(leaf, {Binding.BASE_COLOR: g.node(Op.UV, [], sub=uv_set)})))
  points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
  uvs = np.array([[0, 0], [1, 0], [0, 1]], np.float32)
  mesh = b.add_mesh(points, np.array([[0, 1, 2]], np.int32), uvs=uvs, uvs1=uvs[::-1].copy())
  b.add_instance("mesh", mesh=mesh, material=rid, path=_PATH)
  gpu = rw.upload(b.build(), "cpu")
  if uv_set == 0:
    assert gpu.material_uv is None
  else:
    assert gpu.material_uv is not None and gpu.material_uv.mesh_second.numpy()[0, 0] >= 0
