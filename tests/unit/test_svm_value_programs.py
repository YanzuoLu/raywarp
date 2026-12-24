"""Additional Cycles value programs keep their opcode shapes across relocations."""

import numpy as np
import pytest
import warp as wp

from raywarp.scene.model import shader_graph as sg
from tests.fixtures import graph_device


@pytest.mark.parametrize(
  ("op", "sub", "output", "params"),
  [
    (sg.Op.MAP_RANGE, 1, 0, ()),
    (sg.Op.MAP_RANGE, 3, 1, ()),
    (sg.Op.WHITE_NOISE, 4, 1, ()),
    (sg.Op.BRICK, 0, 0, ((.5, 2, 1., 2),)),
    (sg.Op.VECTOR_ROTATE, 4, 0, ()),
    (sg.Op.CAMERA_DATA, 0, 1, ()),
    (sg.Op.BACKFACING, 0, 0, ()),
    (sg.Op.OBJECT_RANDOM, 0, 0, ()),
    (sg.Op.ATTRIBUTE, 3, 2, ((0, 0, 0, 0),)),
    (sg.Op.RAMP_TABLE, 0, 1, ((.5, .5, .5, .8),) * 257),
    (sg.Op.OCCLUSION, 0, 0, ((.5, 16, 0, 0),)),
    (sg.Op.AFFINE, 0, 0, ((1, 0, 0, 2), (0, 1, 0, 3), (0, 0, 1, 4))),
  ],
)
def test_svm_value_program_can_be_relocated(op, sub, output, params):
  signature = sg.SIGNATURES[op]
  graph = sg.GraphBuilder()
  args = [graph.const(.5 if width == 1 else (.5,) * width) for _, width in signature.inputs]
  value = graph.node(op, args, sub=sub, output=output, params=params, flags=[True] * len(signature.flags))
  program = graph.build(graph.leaf(0, {sg.Binding.BASE_COLOR: value}))
  joined = sg.concatenate_rows([(program, 0), (program, 0)])
  assert value.width == signature.outputs[output][1]
  assert np.count_nonzero(joined.code[:, sg.CODE_OP] == op) == 2
  back = sg.concatenate_rows([(joined, 1)])
  for name in sg.TABLES:
    np.testing.assert_array_equal(getattr(back, name), getattr(program, name))
  assert joined.reads_camera(1) is (op == sg.Op.CAMERA_DATA)


def test_sampler_values_follow_the_svm_arithmetic():
  graph = sg.GraphBuilder()
  remapped = graph.node(sg.Op.MAP_RANGE, [graph.const(x) for x in (.25, 1., 0., 2., 7., 4.)], sub=2, flags=[True])
  z = graph.node(sg.Op.CAMERA_DATA, [], output=1)
  back = graph.node(sg.Op.BACKFACING, [])
  attr = graph.node(sg.Op.ATTRIBUTE, [], sub=3, output=2, params=[[0, 0, 0, 0]])
  vec = graph.node(sg.Op.VECTOR_ROTATE, [graph.const(x) for x in ((3, 1, 0), (2, 1, 0), (0, 0, 0), np.pi/2, (0, 0, 0))],
                   sub=3, flags=[True])
  white = graph.node(sg.Op.WHITE_NOISE, [graph.const((.5, .25, .75)), graph.const(.125)], sub=4)
  white_color = graph.node(sg.Op.WHITE_NOISE, [graph.const((.5, .25, .75)), graph.const(.125)], sub=4, output=1)
  leaves = dict(zip((sg.Binding.BASE_COLOR, sg.Binding.ROUGHNESS, sg.Binding.METALNESS, sg.Binding.EMISSION,
                     sg.Binding.NORMAL, sg.Binding.HEIGHT, sg.Binding.INPUT_NORMAL),
                    (remapped, z, back, attr, vec, white, white_color), strict=True))
  program = graph.build(graph.leaf(0, leaves))
  p = graph_device.point(camera=(0, 0, 4), incoming=(0, 0, -1))
  p.attribute = wp.vec4(.2, .4, .7, .3)
  regs = graph_device.run(program, [p])[0]
  by_semantic = {int(semantic): regs[int(reg)] for semantic, reg, *_ in program.bindings}
  np.testing.assert_allclose(by_semantic[sg.Binding.BASE_COLOR][0], 6.21875, atol=1e-6)
  np.testing.assert_allclose(by_semantic[sg.Binding.ROUGHNESS][0], 4., atol=1e-6)
  np.testing.assert_allclose(by_semantic[sg.Binding.METALNESS][0], 1., atol=1e-6)
  np.testing.assert_allclose(by_semantic[sg.Binding.EMISSION][0], 1.3/3, atol=1e-6)
  np.testing.assert_allclose(by_semantic[sg.Binding.NORMAL][:3], (2., 0., 0.), atol=1e-6)
  value = by_semantic[sg.Binding.HEIGHT][0]
  assert 0. <= value <= 1. and value == by_semantic[sg.Binding.INPUT_NORMAL][0]


def test_each_occlusion_of_a_material_reads_its_own_value():
  graph = sg.GraphBuilder()
  near, far, again = (graph.node(sg.Op.OCCLUSION, [], params=[(d, 16, 0, 0)]) for d in (.1, 1., .1))
  assert again == near
  program = graph.build(graph.leaf(0, {sg.Binding.ROUGHNESS: near, sg.Binding.METALNESS: far}))
  program.check()
  assert program.reads_occlusion()
  p = graph_device.point()
  p.occlusion = wp.vec4(.25, .75, 0., 0.)
  regs = graph_device.run(program, [p])[0]
  read = {int(semantic): regs[int(reg), 0] for semantic, reg, *_ in program.bindings}
  first = {int(row[sg.CODE_DST]): row[sg.CODE_MODE] & 0xFFFF for row in program.code}
  slots = [first[int(reg)] for _, reg, *_ in program.bindings]
  assert sorted(slots) == [0, 1]
  assert [read[int(s)] for s, *_ in program.bindings] == [(.25, .75)[slot] for slot in slots]
  values = [graph.node(sg.Op.OCCLUSION, [], params=[(d, 8, 0, 0)]) for d in range(1, 6)]
  total = values[0]
  for value in values[1:]:
    total = graph.node(sg.Op.MUL, [total, value])
  with pytest.raises(sg.GraphError, match="occlusion values"):
    graph.build(graph.leaf(0, {sg.Binding.ROUGHNESS: total}))


def test_bump_value_can_feed_the_input_normal_of_another_bump():
  graph = sg.GraphBuilder()
  p = graph.node(sg.Op.POSITION, [])
  width = .1
  n = graph.node(sg.Op.NORMAL, [])
  for axis, distance, strength in ((0, .3, 1.), (1, .45, .7)):
    h = graph.node(sg.Op.SEPARATE, [p], output=axis)
    hx = graph.offset_sample(h, width, 0.)
    hy = graph.offset_sample(h, 0., width)
    n = graph.node(sg.Op.BUMP_NORMAL, [h, hx, hy, n, graph.const(strength), graph.const(distance), graph.const(width)],
                   flags=[False, False])
  program = graph.build(graph.leaf(0, {sg.Binding.NORMAL: n}))
  p = graph_device.point((.2, .4, 0.))
  dx, dy = np.array([.01, 0., 0.]), np.array([0., .02, 0.])
  p.bump_dx = wp.vec3(*dx)
  p.bump_dy = wp.vec3(*dy)
  out = graph_device.run(program, [p])[0, program.bindings[0, sg.BINDING_REGISTER], :3]
  normal = np.array([0., 0., 1.])
  for axis, distance, strength in ((0, .3, 1.), (1, .45, .7)):
    rx, ry = np.cross(dy, normal), np.cross(normal, dx)
    det = np.dot(dx, rx)
    grad = width * (dx[axis] * rx + dy[axis] * ry)
    bumped = width * abs(det) * normal - distance * np.sign(det) * grad
    normal = (1. - strength) * normal + strength * bumped / np.linalg.norm(bumped)
    normal /= np.linalg.norm(normal)
  np.testing.assert_allclose(out, normal, atol=1e-4)


def _values(graph, values, points, **options):
  """Each value of `graph` at each point: (values, points, 4)."""
  leaves = [graph.leaf(0, {sg.Binding.BASE_COLOR if v.width > 1 else sg.Binding.ROUGHNESS: v}) for v in values]
  root = leaves[0]
  for leaf in leaves[1:]:
    root = graph.add(root, leaf)
  program = graph.build(root)
  regs = graph_device.run(program, points, **options)
  rows = [program.bindings[int(leaf[sg.LEAF_BINDING]), sg.BINDING_REGISTER] for leaf in program.leaves]
  return np.stack([regs[:, int(row)] for row in rows]), program


def test_attributes_share_the_four_channels_of_a_corner():
  graph = sg.GraphBuilder()
  kinds = sg.ENUMS["attribute.kind"]
  value = graph.node(sg.Op.ATTRIBUTE, [], sub=kinds["FLOAT"], output=2, params=[[3, 0, 0, 0]])
  color = graph.node(sg.Op.ATTRIBUTE, [], sub=kinds["FLOAT"], output=0, params=[[3, 0, 0, 0]])
  pair = graph.node(sg.Op.ATTRIBUTE, [], sub=kinds["FLOAT2"], output=1, params=[[1, 0, 0, 0]])
  vector = graph.node(sg.Op.ATTRIBUTE, [], sub=kinds["FLOAT3"], output=2, params=[[0, 0, 0, 0]])
  alpha = graph.node(sg.Op.ATTRIBUTE, [], sub=kinds["FLOAT4"], output=3, params=[[3, 0, 0, 0]])
  shifted = graph.offset_sample(value, 1., 0.)
  p = graph_device.point()
  p.attribute = wp.vec4(.2, .4, .7, .3)
  p.bump_attribute_dx = wp.vec4(0., 0., 0., .1)
  out, _ = _values(graph, [value, color, pair, vector, alpha, shifted], [p])
  np.testing.assert_allclose(out[0, 0, 0], .3, atol=1e-6)
  np.testing.assert_allclose(out[1, 0], (.3, .3, .3, 1.), atol=1e-6)
  np.testing.assert_allclose(out[2, 0, :3], (.4, .7, 0.), atol=1e-6)
  np.testing.assert_allclose(out[3, 0, 0], 1.3 / 3, atol=1e-6)
  np.testing.assert_allclose(out[4, 0, 0], .3, atol=1e-6)
  np.testing.assert_allclose(out[5, 0, 0], .4, atol=1e-6)


def test_a_still_value_does_not_move_with_a_bump():
  graph = sg.GraphBuilder()
  moving = graph.node(sg.Op.ATTRIBUTE, [], sub=sg.ENUMS["attribute.kind"]["FLOAT"], output=2, params=[[3, 0, 0, 0]])
  still = graph.still(moving)
  total = graph.node(sg.Op.MATH, [moving, still, graph.const(0.0)], sub=sg.enum_value("math.operation", "ADD"))
  assert graph.reads_still(total) and not graph.reads_still(moving)
  p = graph_device.point()
  p.attribute = wp.vec4(0., 0., 0., .3)
  p.bump_attribute_dx = wp.vec4(0., 0., 0., .1)
  out, _ = _values(graph, [graph.offset_sample(v, 1., 0.) for v in (moving, still, total)], [p])
  np.testing.assert_allclose(out[:, 0, 0], (.4, .3, .7), atol=1e-6)


def test_affine_places_a_point_in_the_space_of_another_object():
  graph = sg.GraphBuilder()
  matrix = np.array([[0., 2., 0., 1.], [-1., 0., 0., 3.], [0., 0., .5, -2.]])
  value = graph.node(sg.Op.AFFINE, [graph.node(sg.Op.POSITION, [])], params=matrix)
  out, _ = _values(graph, [value], [graph_device.point((1., 2., 3.))])
  np.testing.assert_allclose(out[0, 0, :3], matrix[:, :3] @ (1., 2., 3.) + matrix[:, 3], atol=1e-6)


def _frame(linear, offset):
  m = np.eye(4)
  m[:3, :3], m[:3, 3] = linear, offset
  return m


def test_vectors_turn_between_world_object_and_camera():
  linear = np.array([[1., .5, 0.], [0., 2., 0.], [.25, 0., .5]])
  turn = np.array([[0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])  # orthonormal, with a mirrored axis
  place = {"WORLD": np.eye(4), "OBJECT": _frame(linear, (1., 2., 3.)), "CAMERA": np.linalg.inv(_frame(turn, (.5, -1., 2.)))}
  p = graph_device.point()
  p.object_to_world = wp.mat44(*place["OBJECT"].ravel())
  p.world_to_object = wp.mat44(*np.linalg.inv(place["OBJECT"]).ravel())
  p.world_to_camera = wp.mat44(*np.linalg.inv(place["CAMERA"]).ravel())
  graph, v = sg.GraphBuilder(), np.array([.3, -.8, .6])
  spaces, kinds = sg.ENUMS["vector_transform.space"], sg.ENUMS["vector_transform.vector_type"]
  values, expected = [], []
  for source in spaces:
    for target in spaces:
      if source == target:
        continue
      m = np.linalg.inv(place[target]) @ place[source]
      for kind in kinds:
        values.append(graph.node(sg.Op.VECTOR_TRANSFORM, [graph.const(v)], sub=kinds[kind],
                                 enums=[spaces[source], spaces[target]]))
        if kind == "NORMAL":
          n = np.linalg.inv(m[:3, :3]).T @ v
          expected.append(n / np.linalg.norm(n))
        else:
          expected.append(m[:3, :3] @ v + (m[:3, 3] if kind == "POINT" else 0.))
  out, program = _values(graph, values, [p])
  np.testing.assert_allclose(out[:, 0, :3], expected, atol=1e-5)
  assert program.reads_camera(0) and program.reads_source_frame(0) and sg.Op.VECTOR_TRANSFORM in program.source_inverse_ops(0)


def _box(n, blend, co, sample):
  """Cycles' `svm_node_tex_image_box`."""
  signed, n = n, np.abs(n) / np.abs(n).sum()
  x, y, z = n
  limit = .5 * (1. + blend)
  w = np.zeros(3)
  if x > limit * (x + y) and x > limit * (x + z):
    w[0] = 1.
  elif y > limit * (x + y) and y > limit * (y + z):
    w[1] = 1.
  elif z > limit * (x + z) and z > limit * (y + z):
    w[2] = 1.
  elif z < (1. - limit) * (y + x):
    w[0] = np.clip((x / (x + y) - .5 * (1. - blend)) / blend, 0., 1.)
    w[1] = 1. - w[0]
  elif x < (1. - limit) * (y + z):
    w[1] = np.clip((y / (y + z) - .5 * (1. - blend)) / blend, 0., 1.)
    w[2] = 1. - w[1]
  elif y < (1. - limit) * (x + z):
    w[0] = np.clip((x / (x + z) - .5 * (1. - blend)) / blend, 0., 1.)
    w[2] = 1. - w[0]
  else:
    w = ((2. - limit) * n + (limit - 1.)) / (2. * limit - 1.)
  uv = ((1. - co[1] if signed[0] < 0. else co[1], co[2]), (1. - co[0] if signed[1] > 0. else co[0], co[2]),
        (1. - co[1] if signed[2] > 0. else co[1], co[0]))
  return sum(k * sample(*at) for k, at in zip(w, uv, strict=True) if k > 0.)


def test_box_projection_blends_the_faces_around_the_object_normal():
  size, co, blend = 64, np.array([.3, .6, .45]), .4
  u, v = np.meshgrid((np.arange(size) + .5) / size, (np.arange(size) + .5) / size)
  texture = wp.Texture2D(np.stack([u, v, u * 0. + .25, np.ones_like(u)], axis=-1).astype(np.float32),
                         filter_mode=wp.TextureFilterMode.LINEAR, address_mode=wp.TextureAddressMode.WRAP,
                         normalized_coords=True, device="cpu")
  graph = sg.GraphBuilder()
  image = graph.image(graph.const(co), texture=0, uv_set=0, projection=1, blend=blend)
  normals = [(1, 0, 0), (-1, .1, 0), (0, 1, 0), (0, -1, .1), (0, 0, 1), (.1, 0, -1), (1, .9, 0), (0, -1, 1.1), (1, 0, -1),
             (1, 1, 1), (-1, .9, -1.1)]
  points = [graph_device.point(n=np.array(n) / np.linalg.norm(n)) for n in normals]
  out, program = _values(graph, [image], points, textures=[texture])
  expected = [_box(np.array(n, float), blend, co, lambda a, b: np.array([a, b, .25, 1.])) for n in normals]
  np.testing.assert_allclose(out[0], expected, atol=1e-4)
  assert program.reads_source_frame(0)


def test_a_variable_keeps_its_own_param_rows():
  graph = sg.GraphBuilder()
  first = graph.variable("first", graph.const(.5))
  second = graph.variable("second", graph.const(.5))
  same = graph.variable("first", graph.const(.5))
  constant = graph.const(.5)
  assert same == first and len({v.node for v in (first, second, constant)}) == 3
  ops = sg.ENUMS["math.operation"]
  total = graph.node(sg.Op.MATH, [first, second, constant], sub=ops["MULTIPLY_ADD"])
  matrix = graph.variable("moving", graph.node(sg.Op.AFFINE, [graph.node(sg.Op.POSITION, [])], params=np.eye(3, 4)))
  program = graph.build(graph.leaf(0, {sg.Binding.ROUGHNESS: total, sg.Binding.BASE_COLOR: matrix}))
  rows = dict(graph.variables)
  assert set(rows) == {"first", "second", "moving"}
  assert len(rows["moving"]) == 3 and len(rows["first"]) == len(rows["second"]) == 1
  known = program.known_values(0)
  bound = {int(b[sg.BINDING_SEMANTIC]): int(b[sg.BINDING_REGISTER]) for b in program.bindings}
  assert bound[sg.Binding.ROUGHNESS] not in known
  program.params[rows["first"].start, 0] = 3.
  program.params[rows["moving"].start, 3] = 7.
  out = graph_device.run(program, [graph_device.point((1., 2., 3.))])[0]
  np.testing.assert_allclose(out[bound[sg.Binding.ROUGHNESS], 0], 2., atol=1e-6)
  np.testing.assert_allclose(out[bound[sg.Binding.BASE_COLOR], :3], (8., 2., 3.), atol=1e-6)
  joined = sg.concatenate_rows([(program, 0), (program, 0)])
  assert joined.param_rows(1) == range(len(program.params), 2 * len(program.params))
