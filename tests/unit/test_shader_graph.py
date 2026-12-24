"""Unit tests for the material node-graph tables (`raywarp.scene.model.shader_graph`): the enum
tables, the compiler, validation, relocation of IMAGE bindings, the `.rayw` round trip and the
compiler loaded from its file alone."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
from raywarp.scene.model import shader_graph as sg
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, GraphError, GraphProgram, Op

_MATH = "math.operation"


def _math(b: GraphBuilder, name: str, a: sg.Value, c: sg.Value, d: sg.Value | None = None) -> sg.Value:
  return b.node(Op.MATH, [a, c, d if d is not None else b.const(0.0)], sub=sg.enum_value(_MATH, name))


def _same(a: GraphProgram, b: GraphProgram) -> None:
  for name in sg.TABLES:
    x, y = getattr(a, name), getattr(b, name)
    assert x.dtype == y.dtype and x.shape == y.shape and x.tobytes() == y.tobytes(), name


def _image_program(texture: int, *, material: int = 1, scale: float = 2.0) -> GraphProgram:
  """A material whose base color and height read one image (Color and Alpha read separately, two
  UV sets), with a color ramp and constants before it (non-zero param offsets)."""
  b = GraphBuilder()
  uv0 = b.node(Op.UV, [], sub=0)
  uv1 = b.node(Op.UV, [], sub=1)
  loc, rot = b.const((0.0, 0.0, 0.0)), b.const((0.0, 0.0, 0.0))
  mapped = b.node(Op.MAPPING, [uv0, loc, rot, b.const((scale, scale, 1.0))], sub=0)
  color = b.image(mapped, texture=texture, uv_set=0, output=0)
  alpha = b.image(mapped, texture=texture, uv_set=0, output=1)
  other = b.image(uv1, texture=texture, uv_set=1, output=0)
  fac = b.node(Op.COLOR_TO_SCALAR, [other], sub=1, params=[(0.2126, 0.7152, 0.0722, 0.0)])
  ramp = b.node(
    Op.RAMP,
    [fac],
    sub=0,
    enums=(0, 0),
    params=[(0.2, 0, 0, 0), (1.0, 0.0, 0.0, 1.0), (0.8, 0, 0, 0), (0.0, 0.0, 1.0, 1.0)],
  )
  base = b.node(Op.MIX_COLOR, [alpha, color, ramp], sub=0, enums=(2, 0), flags=(True, False))
  leaf = b.leaf(material, {Binding.BASE_COLOR: base, Binding.HEIGHT: alpha, Binding.ROUGHNESS: fac})
  return b.build(leaf)


# Enums --------------------------------------------------------------------------------------------


def test_enum_tables_round_trip_and_are_unique() -> None:
  for table, values in sg.ENUMS.items():
    assert len(set(values.values())) == len(values), table
    for name, value in values.items():
      assert sg.enum_value(table, name) == value
      assert sg.enum_name(table, value) == name
  # Spot checks of Blender 5.2 DNA values.
  assert sg.enum_value(_MATH, "ADD") == 0
  assert sg.enum_value(_MATH, "FLOORED_MODULO") == 40
  assert sg.enum_value("mix.blend_type", "LINEAR_LIGHT") == 17
  assert sg.enum_value("noise.noise_type", "FBM") == 1
  with pytest.raises(GraphError, match="unknown value"):
    sg.enum_name(_MATH, 41)


# The op codes of the table in value order. Later ops take values of their own, so these are pinned
# by name rather than by the enum being contiguous.
_FROZEN_OPS = (
  "CONST POSITION OBJECT GENERATED UV NORMAL CAMERA WINDOW REFLECTION INCOMING MAPPING MATH VECTOR_MATH SEPARATE "
  "COMBINE RAMP MIX_COLOR IMAGE NOISE WAVE CHECKER GRADIENT VORONOI LAYER_WEIGHT FRESNEL DOT COLOR_TO_SCALAR SPLAT "
  "TANGENT CLAMP01 ONE_MINUS MUL RAY_KIND"
).split()


def test_op_codes_are_frozen() -> None:
  assert [Op[name] for name in _FROZEN_OPS] == list(range(33))
  assert len(Op.__members__) == len(Op), "two op names share a value"
  assert Op.FRESNEL == 24 and Op.DOT == 25 and Op.RAY_KIND == 32
  assert Binding.TANGENT == 9 and Binding.INPUT_NORMAL == 16 and Binding.FILM_IOR == 22
  assert Binding.SUBSURFACE_COLOR == 29 and Binding.VOLUME_EMISSION == 33 and Binding.IMAGE == 40


def test_mode_packs_sub_output_option() -> None:
  word = sg.mode(0xBEEF, 3, sg.OPTION_CLAMP)
  assert sg.mode_fields(word) == (0xBEEF, 3, sg.OPTION_CLAMP)


# Compiler -----------------------------------------------------------------------------------------


def test_constant_inputs_fold_and_equal_nodes_merge() -> None:
  b = GraphBuilder()
  six = _math(b, "MULTIPLY", b.const(2.0), b.const(3.0))
  pos = b.node(Op.POSITION, [])
  x1 = b.node(Op.SEPARATE, [pos], output=0)
  x2 = b.node(Op.SEPARATE, [pos], output=0)
  assert x1 == x2
  value = _math(b, "ADD", x1, six)
  prog = b.build(b.leaf(0, {Binding.ROUGHNESS: value}))
  ops = prog.code[:, sg.CODE_OP].tolist()
  assert ops.count(Op.POSITION) == 1 and ops.count(Op.SEPARATE) == 1 and ops.count(Op.MATH) == 1
  consts = [prog.params[r[sg.CODE_PARAM], 0] for r in prog.code if r[sg.CODE_OP] == Op.CONST]
  assert 6.0 in consts and 2.0 not in consts


def test_disconnected_nodes_are_not_compiled() -> None:
  b = GraphBuilder()
  live = b.node(Op.GENERATED, [])
  dead = b.node(Op.NOISE, [b.node(Op.POSITION, [])] + [b.const(1.0)] * 8, sub=1, enums=(3,), flags=(True,))
  _ = _math(b, "SINE", dead, b.const(0.0))
  prog = b.build(b.leaf(0, {Binding.BASE_COLOR: live}))
  assert prog.code[:, sg.CODE_OP].tolist() == [Op.GENERATED]


def test_registers_are_reused_after_their_last_read() -> None:
  b = GraphBuilder()
  v = b.node(Op.POSITION, [])
  for _ in range(6):
    v = b.node(Op.VECTOR_MATH, [v, b.node(Op.NORMAL, []), b.const((0.0, 0.0, 0.0)), b.const(1.0)], sub=0)
  prog = b.build(b.leaf(0, {Binding.BASE_COLOR: v}))
  assert prog.roots[0, sg.ROOT_REGISTERS] < len(prog.code)
  # The bound value survives to the end: no later instruction writes its register.
  reg = prog.bindings[0, sg.BINDING_REGISTER]
  last = [i for i, r in enumerate(prog.code) if r[sg.CODE_DST] == reg][-1]
  assert last == len(prog.code) - 1


def test_mix_and_add_expand_per_path_with_product_weights() -> None:
  b = GraphBuilder()
  fac = _math(b, "MULTIPLY", b.node(Op.SEPARATE, [b.node(Op.WINDOW, [])], output=0), b.const(1.0))
  a, c, d = b.leaf(1), b.leaf(2), b.leaf(3)
  inner = b.mix(fac, a, c)
  prog = b.build(b.add(inner, b.mix(b.const(0.25), d, a)))
  assert prog.leaves[:, sg.LEAF_MATERIAL].tolist() == [1, 2, 3, 1]
  assert prog.weights[-1, sg.WEIGHT_KIND] == sg.WeightKind.ADD
  kinds = prog.weights[:, sg.WEIGHT_KIND].tolist()
  assert kinds.count(sg.WeightKind.LEAF) == 4 and kinds.count(sg.WeightKind.MIX) == 2
  # Constant factors fold: the second Mix's leaves weigh 0.75 and 0.25 (CONST registers).
  w = {int(r[sg.CODE_DST]): float(prog.params[r[sg.CODE_PARAM], 0]) for r in prog.code if r[sg.CODE_OP] == Op.CONST}
  assert w[int(prog.leaves[2, sg.LEAF_WEIGHT])] == 0.75
  assert w[int(prog.leaves[3, sg.LEAF_WEIGHT])] == 0.25


def test_a_single_leaf_has_weight_one_and_no_code() -> None:
  b = GraphBuilder()
  prog = b.build(b.leaf(4))
  assert len(prog.code) == 0 and prog.leaves.tolist() == [[4, 0, 0, -1]]
  assert prog.roots.tolist() == [[0, 0, 0, 0, 1, 0, 1, -1]]


def test_volume_binds_a_contiguous_run() -> None:
  b = GraphBuilder()
  sigma = b.node(Op.SPLAT, [b.node(Op.SEPARATE, [b.node(Op.OBJECT, [])], output=2)])
  vol = {
    Binding.SIGMA_A: sigma,
    Binding.SIGMA_S: b.const((0.5, 0.5, 0.5)),
    Binding.G: b.const(0.2),
    Binding.VOLUME_EMISSION: b.const((0.0, 0.0, 0.0)),
  }
  prog = b.build(b.leaf(0), volume=vol)
  row = int(prog.roots[0, sg.ROOT_VOLUME])
  assert prog.bindings[row : row + 4, sg.BINDING_SEMANTIC].tolist() == [30, 31, 32, 33]
  with pytest.raises(GraphError, match="all of"):
    b.build(b.leaf(0), volume={Binding.SIGMA_A: sigma})


def test_several_leaves_stay_at_the_hit_only_while_none_continues_a_ray() -> None:
  mode = sg.continuation_mode
  keys = ("traced_reflection", "has_coverage", "has_transmission", "has_medium", "has_dispersion")
  off = dict.fromkeys(keys, False)
  assert mode(0, **off) == mode(1, **off) == sg.Continuation.SINGLE
  assert mode(2, **off) == sg.Continuation.LOCAL
  assert mode(1, **{**off, "traced_reflection": True}) == sg.Continuation.SINGLE
  assert mode(3, **{**off, "traced_reflection": True}) == sg.Continuation.TRANSPORT
  # A leaf that covers or transmits continues through the transport, one leaf or several.
  for key in ("has_coverage", "has_transmission"):
    assert mode(0, **{**off, key: True}) == sg.Continuation.SINGLE
    assert mode(1, **{**off, key: True}) == mode(3, **{**off, key: True}) == sg.Continuation.TRANSPORT
  for key in keys[3:]:
    assert mode(0, **{**off, key: True}) == mode(2, **{**off, key: True}) == sg.Continuation.TRANSPORT
  assert mode(0, **off, graph_opacity=True) == mode(1, **off, graph_opacity=True) == sg.Continuation.TRANSPORT


def test_camera_and_uv_reads_are_found_per_root_and_per_set() -> None:
  b = GraphBuilder()
  window = b.node(Op.SEPARATE, [b.node(Op.WINDOW, [])], output=0)
  camera = b.build(b.leaf(1, {Binding.ROUGHNESS: window}))
  assert camera.reads_camera(0) and not camera.reads_uv(0) and not camera.reads_uv(1)
  b = GraphBuilder()
  plain = b.build(b.leaf(1, {Binding.BASE_COLOR: b.node(Op.UV, [], sub=0)}))
  assert not plain.reads_camera(0) and plain.reads_uv(0) and not plain.reads_uv(1)
  images = _image_program(2)
  assert images.reads_uv(0) and images.reads_uv(1)
  scene = sg.concatenate_rows([(plain, 0), (camera, 0)])
  assert not scene.reads_camera(0) and scene.reads_camera(1)


def test_camera_reads_rank_the_window_over_the_camera_s_pose() -> None:
  """What a root reads of the render camera: nothing (Incoming), its pose (Camera) or its
  projection too (Window, here in a leaf's normal)."""
  rows = []
  for bindings in (
    lambda b: {Binding.BASE_COLOR: b.node(Op.INCOMING, [])},
    lambda b: {Binding.ROUGHNESS: b.node(Op.SEPARATE, [b.node(Op.CAMERA, [])], output=2)},
    lambda b: {
      Binding.ROUGHNESS: b.node(Op.SEPARATE, [b.node(Op.CAMERA, [])], output=2),
      Binding.NORMAL: b.node(Op.WINDOW, []),
    },
  ):
    b = GraphBuilder()
    rows.append((b.build(b.leaf(0, bindings(b))), 0))
  scene = sg.concatenate_rows(rows)
  assert [scene.camera_reads(m) for m in range(3)] == [0, 1, 2]


# Validation ---------------------------------------------------------------------------------------


def _program(**tables: np.ndarray) -> GraphProgram:
  base = GraphBuilder()
  pos = base.node(Op.POSITION, [])
  prog = base.build(base.leaf(0, {Binding.BASE_COLOR: base.node(Op.SEPARATE, [pos], output=1)}))
  arrays = {k: v.copy() for k, v in prog.tables().items()}
  arrays.update(tables)
  return GraphProgram(**arrays)


def test_rejects_reads_before_writes_cycles_and_wrong_sockets() -> None:
  good = _program()
  code = good.code.copy()
  args = good.args.copy()
  args[code[1, sg.CODE_ARG]] = code[1, sg.CODE_DST] + 1  # reads a register nothing wrote
  with pytest.raises(GraphError, match="before any instruction writes it"):
    _program(args=args)
  code = good.code.copy()
  code[1, sg.CODE_MODE] = sg.mode(0, 3)
  with pytest.raises(GraphError, match="no output socket 3"):
    _program(code=code)
  code = good.code.copy()
  code[0, sg.CODE_OP] = 99
  with pytest.raises(GraphError, match="unknown op 99"):
    _program(code=code)
  code = good.code.copy()
  code[1, sg.CODE_MODE] = sg.mode(7)
  with pytest.raises(GraphError, match=r"combsep\.mode: unknown value 7"):
    _program(code=code)


def test_rejects_bad_layout() -> None:
  good = _program()
  with pytest.raises(GraphError, match="expected"):
    _program(code=good.code.astype(np.int64))
  with pytest.raises(GraphError, match="C-contiguous"):
    _program(params=np.asfortranarray(np.zeros((2, 4), np.float32))[:, :4][::2])


def test_value_graph_cycles_are_reported() -> None:
  b = GraphBuilder()
  x = b.node(Op.POSITION, [])
  y = b.node(Op.VECTOR_MATH, [x, x, x, b.const(1.0)], sub=0)
  b._nodes[x.node].inputs = (y.node,)  # a cycle a translator could produce from a bad link
  with pytest.raises(GraphError, match="cycle"):
    b.build(b.leaf(0, {Binding.BASE_COLOR: y}))


def test_leaf_and_volume_semantics_are_checked() -> None:
  b = GraphBuilder()
  with pytest.raises(GraphError, match="not a surface input"):
    b.leaf(0, {Binding.SIGMA_A: b.const(1.0)})
  with pytest.raises(GraphError, match="takes inputs"):
    b.node(Op.MATH, [b.const(1.0)], sub=0)
  with pytest.raises(GraphError, match="use FLAT or BOX"):
    b.image(b.node(Op.UV, []), texture=0, uv_set=0, projection=2)


# IMAGE bindings and relocation --------------------------------------------------------------------


def test_image_binding_rows_follow_the_contract() -> None:
  prog = _image_program(5)
  images = [r for r in prog.code if r[sg.CODE_OP] == Op.IMAGE]
  assert len(images) == 3
  # One row per IMAGE instruction, first in the segment, in instruction order.
  assert [int(r[sg.CODE_PARAM]) for r in images] == [0, 1, 2]
  for r in images:
    assert r[sg.CODE_NPARAM] == 0
    sem, dst, tex, _uv = prog.bindings[r[sg.CODE_PARAM]].tolist()
    assert (sem, dst, tex) == (Binding.IMAGE, r[sg.CODE_DST], 5)
  assert sorted(prog.bindings[:3, sg.BINDING_EXTRA].tolist()) == [0, 0, 1]
  # Color and Alpha are separate instructions and rows; the leaf's own rows follow.
  assert {sg.mode_fields(int(r[sg.CODE_MODE]))[1] for r in images} == {0, 1}
  assert prog.leaves[0, sg.LEAF_BINDING] == 3


def _two_images_one_destination(t0: int, t1: int) -> GraphProgram:
  """Two IMAGE instructions writing the same register: the second's coordinates depend on the first
  sample, which is dead by then."""
  b = GraphBuilder()
  luma = [(0.2126, 0.7152, 0.0722, 0.0)]
  uv = b.node(Op.UV, [])
  first = b.node(Op.COLOR_TO_SCALAR, [b.image(uv, texture=t0, uv_set=0)], sub=0, params=luma)
  moved = b.node(Op.VECTOR_MATH, [uv, b.node(Op.SPLAT, [first]), b.const((0.0, 0.0, 0.0)), b.const(1.0)], sub=0)
  second = b.node(Op.COLOR_TO_SCALAR, [b.image(moved, texture=t1, uv_set=0)], sub=0, params=luma)
  return b.build(b.leaf(2, {Binding.BASE_COLOR: uv, Binding.ROUGHNESS: _math(b, "ADD", second, b.const(0.5))}))


def test_two_images_reuse_one_destination() -> None:
  prog = _two_images_one_destination(0, 1)
  images = [r for r in prog.code if r[sg.CODE_OP] == Op.IMAGE]
  assert len(images) == 2 and images[0][sg.CODE_DST] == images[1][sg.CODE_DST]
  rows = [int(r[sg.CODE_PARAM]) for r in images]
  assert rows == [0, 1] and prog.bindings[rows, sg.BINDING_TEXTURE].tolist() == [0, 1]
  # Concatenated after another material, each IMAGE still names its own row.
  scene = sg.concatenate({0: _image_program(2, material=2), 1: prog}, 3)
  start, count = scene.roots[1, :2].tolist()
  rows = [int(r[sg.CODE_PARAM]) for r in scene.code[start : start + count] if r[sg.CODE_OP] == Op.IMAGE]
  assert scene.bindings[rows, sg.BINDING_TEXTURE].tolist() == [0, 1]
  _same(scene.material(1), prog)


def test_reverse_concatenation_splits_back_byte_equal() -> None:
  a, c = _image_program(0, material=2), _image_program(1, material=3, scale=4.0)
  scene = sg.concatenate({1: a, 0: c}, 4)
  assert scene.nmaterial == 4 and not scene.has_graph(2) and not scene.has_graph(3)
  # Material 0's segment comes first although its program was given second.
  assert scene.segment(0) == list(range(len(c.bindings)))
  assert scene.segment(1) == list(range(len(c.bindings), len(c.bindings) + len(a.bindings)))
  # IMAGE rows moved with the bindings base only (the params base differs).
  for r in scene.code[scene.roots[1, 0] : scene.roots[1, 0] + scene.roots[1, 1]]:
    if r[sg.CODE_OP] == Op.IMAGE:
      assert scene.bindings[r[sg.CODE_PARAM], sg.BINDING_REGISTER] == r[sg.CODE_DST]
      assert r[sg.CODE_PARAM] >= len(c.bindings)
  assert scene.params.shape[0] == len(a.params) + len(c.params) > 0
  _same(scene.material(1), a)
  _same(scene.material(0), c)


def test_image_pointing_into_another_material_is_rejected() -> None:
  scene = sg.concatenate({0: _image_program(0, material=2), 1: _image_program(1, material=3)}, 4)
  code = scene.code.copy()
  start, count = scene.roots[1, :2].tolist()
  mine = next(i for i in range(start, start + count) if code[i, sg.CODE_OP] == Op.IMAGE)
  theirs = next(
    i for i in range(count) if scene.code[i, sg.CODE_OP] == Op.IMAGE and scene.code[i, sg.CODE_DST] == code[mine, sg.CODE_DST]
  )
  code[mine, sg.CODE_PARAM] = scene.code[theirs, sg.CODE_PARAM]  # same dst, other material's row
  with pytest.raises(GraphError, match="binding rows"):
    GraphProgram(**{**scene.tables(), "code": code})


def test_image_rows_must_be_unique_and_not_dangling() -> None:
  prog = _image_program(0)
  code = prog.code.copy()
  images = [i for i, r in enumerate(code) if r[sg.CODE_OP] == Op.IMAGE]
  code[images[1], sg.CODE_PARAM] = code[images[0], sg.CODE_PARAM]
  with pytest.raises(GraphError):
    GraphProgram(**{**prog.tables(), "code": code})
  extra = np.concatenate([prog.bindings, [[Binding.IMAGE, 0, 0, 0]]]).astype(np.int32)
  with pytest.raises(GraphError, match="belong to no material"):
    GraphProgram(**{**prog.tables(), "bindings": extra})
  code = prog.code.copy()
  code[images[0], sg.CODE_NPARAM] = 1
  with pytest.raises(GraphError, match="param rows 0"):
    GraphProgram(**{**prog.tables(), "code": code})


def test_leaf_materials_must_not_have_graphs() -> None:
  b = GraphBuilder()
  inner = b.build(b.leaf(1))
  with pytest.raises(GraphError, match="has a graph itself"):
    sg.concatenate({0: inner, 1: inner}, 2)


# Scene --------------------------------------------------------------------------------------------


def _scene_builder() -> tuple[rw.SceneBuilder, GraphProgram]:
  b = rw.SceneBuilder()
  texels = np.zeros((4, 4, 4), np.uint8)
  texels[..., 0] = np.arange(16, dtype=np.uint8).reshape(4, 4) * 16
  texels[..., 3] = 255
  tex = b.add_texture(texels)
  graph_mat = b.add_material(rw.Material(name="mixed"))
  red = b.add_material(rw.Material(base_color=(1.0, 0.0, 0.0), name="red"))
  blue = b.add_material(rw.Material(base_color=(0.0, 0.0, 1.0), name="blue"))
  g = GraphBuilder()
  color = g.image(g.node(Op.UV, []), texture=tex, uv_set=0)
  fac = g.node(Op.LAYER_WEIGHT, [g.const(0.3), g.node(Op.NORMAL, [])], output=1)
  program = g.build(g.mix(fac, g.leaf(red, {Binding.BASE_COLOR: color}), g.leaf(blue)))
  b.set_material_graph(graph_mat, program)
  mesh = b.add_mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=mesh, material=graph_mat, path="/Tri")
  return b, program


def test_scene_round_trip_keeps_the_graph_byte_equal(tmp_path: Path) -> None:
  b, program = _scene_builder()
  built = b.build(tmp_path / "graph.rayw")
  assert built.graph is not None
  loaded = Scene.load(tmp_path / "graph.rayw")
  assert loaded.graph is not None
  _same(loaded.graph, built.graph)
  _same(loaded.graph.material(0), program)
  assert not loaded.graph.has_graph(1)


def test_scene_without_graphs_has_none(tmp_path: Path) -> None:
  b = rw.SceneBuilder()
  b.add_material(rw.Material(name="plain"))
  scene = b.build(tmp_path / "plain.rayw")
  assert scene.graph is None and Scene.load(tmp_path / "plain.rayw").graph is None


def test_builder_rejects_graphs_naming_missing_rows() -> None:
  b, program = _scene_builder()
  with pytest.raises(ValueError, match="not one of the 3"):
    b.set_material_graph(7, program)
  g = GraphBuilder()
  with pytest.raises(ValueError, match="leaf material 9"):
    b.set_material_graph(0, g.build(g.leaf(9)))
  g = GraphBuilder()
  img = g.image(g.node(Op.UV, []), texture=4, uv_set=0)
  with pytest.raises(ValueError, match="texture 4 not added"):
    b.set_material_graph(0, g.build(g.leaf(1, {Binding.BASE_COLOR: img})))


# Loads the module by its file in an interpreter that refuses Warp and the raywarp package, then
# compiles a graph (what an exporter running inside a DCC's own Python does).
_STANDALONE = """
import importlib.abc, importlib.util, sys

class Refuse(importlib.abc.MetaPathFinder):
  def find_spec(self, name, path=None, target=None):
    if name.split(".")[0] in ("warp", "raywarp"):
      raise ImportError(name + " imported")
    return None

sys.meta_path.insert(0, Refuse())
spec = importlib.util.spec_from_file_location("graph_tables", sys.argv[1])
sg = importlib.util.module_from_spec(spec)
sys.modules["graph_tables"] = sg
spec.loader.exec_module(sg)
g = sg.GraphBuilder()
fac = g.node(sg.Op.SEPARATE, [g.node(sg.Op.WINDOW, [])], output=0)
p = g.build(g.mix(fac, g.leaf(0), g.leaf(1, {sg.Binding.BASE_COLOR: g.const((0.2, 0.3, 0.4, 1.0))})))
print(" ".join(sorted(p.tables())), len(p.leaves), len(p.bindings))
"""


def test_the_compiler_loads_from_its_file_with_only_the_standard_library_and_numpy() -> None:
  run = subprocess.run([sys.executable, "-I", "-c", _STANDALONE, sg.__file__], capture_output=True, text=True, check=False)
  assert run.returncode == 0, run.stderr
  assert run.stdout.split() == [*sorted(sg.TABLES), "2", "1"]
