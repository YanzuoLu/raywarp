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
    (sg.Op.ATTRIBUTE, 3, 2, ()),
    (sg.Op.RAMP_TABLE, 0, 1, ((.5, .5, .5, .8),) * 256),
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
  attr = graph.node(sg.Op.ATTRIBUTE, [], sub=3, output=2)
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
