"""Source-frame arithmetic and sticky first-error recording on the device."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp._base.records import record_field
from raywarp._base.types import ColorRule, ShapeType
from raywarp.core.pipeline.worlds import source_validator as v
from raywarp.core.shade.materials.material import GraphTables

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_I = np.eye(3, dtype=np.float32)
_A_FLAT = np.array([[1, 0, 1], [0, 1, 2], [0, 0, 0]], np.float32)
_P_TURN = np.array([[1, 2, 2], [2, 1, -2], [-2, 2, -1]], np.float32) / np.float32(3)


@wp.kernel
def _threshold(out: wp.array1d[bool]):
  one = wp.float64(1.0)
  equal = wp.float64(1.0e-12)
  out[0] = v._relative_reject(equal, one)
  out[1] = v._relative_reject(-equal, one)
  out[2] = v._relative_reject(wp.float64(1.001e-12), one)


@pytest.mark.parametrize("device", _DEVICES)
def test_relative_threshold_includes_equality_at_both_signs(device: str) -> None:
  out = wp.empty(3, dtype=bool, device=device)
  wp.launch(_threshold, 1, outputs=[out], device=device)
  np.testing.assert_array_equal(out.numpy(), [True, True, False])


def _fixture(device: str):
  geo = v._Geometry()
  graph = GraphTables()
  gate = v._Gate()
  geo.instance_type = wp.array([int(ShapeType.MESH)], dtype=int, device=device)
  geo.instance_mesh = wp.array([[0]], dtype=int, device=device)
  geo.instance_material = wp.array([[0], [0]], dtype=int, device=device)
  geo.color_rule = int(ColorRule.TINT)
  geo.instance_color = geo.material_base_color = wp.array([[[1.0, 1.0, 1.0, 1.0]]], dtype=wp.vec4, device=device)
  geo.mesh_half = wp.array([[1.0, 1.0, 0.0]], dtype=wp.vec3, device=device)  # nonzero area, one flat axis
  geo.instance_pos = wp.zeros((2, 1), dtype=wp.vec3, device=device)
  geo.instance_rot = wp.array(np.tile(_I, (2, 1, 1, 1)), dtype=wp.mat33, device=device)
  geo.visible_slot = wp.array([-1], dtype=int, device=device)
  graph.compact_slot = wp.array([0], dtype=int, device=device)
  graph.instance_stretch = wp.array(_I[None], dtype=wp.mat33, device=device)
  graph.object_to_baked = wp.array(np.tile(_I, (2, 1, 1, 1)), dtype=wp.mat33, device=device)
  graph.object_to_baked_offset = wp.zeros((2, 1), dtype=wp.vec3, device=device)
  gate.sequence = wp.zeros(1, dtype=wp.int64, device=device)
  gate.rejected = wp.zeros(1, dtype=int, device=device)
  gate.record = wp.empty(1, dtype=v._Failure, device=device)
  gate.ready = wp.zeros(1, dtype=int, device="cpu", pinned=device != "cpu")
  gate.skip = wp.zeros(2, dtype=bool, device=device)
  gate.worlds = wp.array([0, 1], dtype=int, device=device)
  gate.resumed = wp.array([False, True], dtype=bool, device=device)
  rows = wp.array([[0, 1]], dtype=wp.vec2i, device=device)
  roots = wp.array([[1, 1], [0, 0]], dtype=wp.vec2i, device=device)
  listed = wp.array([1, 1], dtype=int, device=device)
  return geo, graph, gate, rows, roots, listed


def _launch(device: str, geo, graph, gate, rows, roots, listed) -> None:
  wp.launch(v._begin, dim=1, inputs=[gate], device=device)
  wp.launch(v._check, dim=(2, 1), inputs=[geo, graph, rows, roots, listed, gate], device=device)


def _record(gate, name: str):
  return record_field(gate.record.numpy(), name)[0]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize(
  ("case", "matrix", "pose", "offset", "field", "reason"),
  [
    ("small", _I * np.float32(1e-11), _I, (0, 0, 0), 0, 0),
    ("mirror", np.diag([1.0, 0.5, -3.0]), _I, (0, 0, 0), 0, 0),
    ("zero", np.zeros((3, 3)), _I, (0, 0, 0), v._A, v._RELATIVE),
    ("zero_axis", np.diag([1.0, 1.0, 0.0]), _I, (0, 0, 0), v._A, v._RELATIVE),
    ("rank_lost_then_rounded", _A_FLAT, _P_TURN, (0, 0, 0), v._A, v._RELATIVE),
    ("below_relative", [[1, 0, 1], [0, 1, 0], [0, 0, 0.9e-12]], _I, (0, 0, 0), v._A, v._RELATIVE),
    ("above_relative", [[1, 0, 1], [0, 1, 0], [0, 0, 1.1e-12]], _I, (0, 0, 0), 0, 0),
    ("inf_a", np.diag([1, 1, np.inf]), _I, (0, 0, 0), v._A, v._NONFINITE),
    ("nan_b", _I, _I, (0, np.nan, 0), v._B_OFFSET, v._NONFINITE),
    ("bad_pose", _I, np.diag([1.0, 1.0, 0.0]), (0, 0, 0), v._ROT, v._RELATIVE),
    ("f32_det", _I * np.float32(1e22), _I * np.float32(1e16), (0, 0, 0), v._LINEAR, v._F32_DET),
    ("f32_rank", np.diag([1e-25, 1e-25, 1e30]), _I, (0, 0, 0), v._LINEAR, v._F32_INVERSE),
    ("f32_shift", _I * np.float32(1e-11), _I, (0, 1e30, 0), v._ORIGIN, v._F32_TRANSLATION),
  ],
  ids=lambda a: a if isinstance(a, str) else None,
)
def test_source_validation_uses_the_actual_factor_and_inverse_precision(device, case, matrix, pose, offset, field, reason) -> None:
  geo, graph, gate, rows, roots, listed = _fixture(device)
  matrices = np.stack([_I, np.asarray(matrix, np.float32)])[:, None]
  graph.object_to_baked.assign(matrices)
  graph.object_to_baked_offset.assign(np.array([[(0, 0, 0)], [offset]], np.float32))
  geo.instance_rot.assign(np.stack([_I, np.asarray(pose, np.float32)])[:, None])
  if case == "rank_lost_then_rounded":
    product = (_P_TURN @ _A_FLAT).astype(np.float64)
    np.testing.assert_array_less(1e-12, abs(np.linalg.det(product)) / np.linalg.norm(product, axis=0).prod())
  _launch(device, geo, graph, gate, rows, roots, listed)
  wp.synchronize_device(device)
  assert bool(gate.ready.numpy()[0]) == bool(reason)
  if not reason:
    np.testing.assert_array_equal(gate.worlds.numpy(), [0, 1])
    return
  assert (_record(gate, "sequence"), _record(gate, "world"), _record(gate, "column")) == (1, 1, 0)
  assert (_record(gate, "field"), _record(gate, "reason")) == (field, reason)
  np.testing.assert_array_equal(gate.worlds.numpy(), [-1, -1])
  assert gate.skip.numpy().all() and not gate.resumed.numpy().any()
  if field == v._A:
    np.testing.assert_array_equal(_record(gate, "matrix"), matrices[1, 0])
  graph.object_to_baked.assign(np.tile(_I, (2, 1, 1, 1)))
  graph.object_to_baked_offset.zero_()
  geo.instance_rot.assign(np.tile(_I, (2, 1, 1, 1)))
  _launch(device, geo, graph, gate, rows, roots, listed)
  wp.synchronize_device(device)
  assert (_record(gate, "sequence"), _record(gate, "field"), _record(gate, "reason")) == (1, field, reason)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("hidden", ["empty", "skipped", "nonreader", "zero_pose"])
def test_only_current_consumers_require_an_inverse(device: str, hidden: str) -> None:
  geo, graph, gate, rows, roots, listed = _fixture(device)
  graph.object_to_baked.assign(np.stack([_I, _A_FLAT])[:, None])
  if hidden == "empty":
    geo.mesh_half.zero_()
  elif hidden == "skipped":
    listed.assign([1, 0])
  elif hidden == "nonreader":
    geo.instance_material.assign([[0], [1]])
  else:
    geo.instance_rot.assign(np.stack([_I, np.zeros_like(_I)])[:, None])
  _launch(device, geo, graph, gate, rows, roots, listed)
  wp.synchronize_device(device)
  assert gate.ready.numpy()[0] == 0
  geo.mesh_half.assign([[1.0, 1.0, 0.0]])
  listed.assign([1, 1])
  geo.instance_material.assign([[0], [0]])
  geo.instance_rot.assign(np.tile(_I, (2, 1, 1, 1)))
  _launch(device, geo, graph, gate, rows, roots, listed)
  wp.synchronize_device(device)
  assert gate.ready.numpy()[0] == 1
  assert (_record(gate, "sequence"), _record(gate, "world"), _record(gate, "reason")) == (2, 1, v._RELATIVE)
