"""Source-map changes mark only the color history of worlds that consume them."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp._base.types import ColorRule, ShapeType
from raywarp.core.post.temporal import source_history as sh

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]


@pytest.mark.parametrize("device", _DEVICES)
def test_snapshot_compares_only_the_active_worlds_and_the_materials_fields(device: str) -> None:
  source, history = sh._Inputs(), sh._Snapshot()
  source.color_rule = int(ColorRule.TINT)
  source.types = wp.array([int(ShapeType.MESH)], dtype=int, device=device)
  source.mesh = wp.array([[0]], dtype=int, device=device)
  source.mesh_half = wp.array([[1.0, 1.0, 0.0]], dtype=wp.vec3, device=device)
  source.material = wp.array([[0], [1]], dtype=int, device=device)
  source.colors = wp.array([[[1.0, 1.0, 1.0, 1.0]]], dtype=wp.vec4, device=device)
  source.base_colors = wp.array(np.ones((1, 3, 4), np.float32), dtype=wp.vec4, device=device)
  source.visible_slot = wp.array([-1], dtype=int, device=device)
  ident = np.tile(np.eye(3, dtype=np.float32), (2, 1, 1, 1))
  source.pose = wp.array(ident, dtype=wp.mat33, device=device)
  source.a = wp.array(ident, dtype=wp.mat33, device=device)
  source.b = wp.zeros((2, 1), dtype=wp.vec3, device=device)
  source.skip = wp.zeros(2, dtype=bool, device=device)
  history.used = wp.zeros((2, 1), dtype=wp.uint8, device=device)
  history.a = wp.empty((2, 1), dtype=wp.mat33, device=device)
  history.b = wp.empty((2, 1), dtype=wp.vec3, device=device)
  history.reset = wp.zeros(2, dtype=int, device=device)
  rows = wp.array([[0, 0]], dtype=wp.vec2i, device=device)
  roots = wp.array([sh._A | sh._B, sh._A, 0], dtype=int, device=device)

  def check(want: list[int]) -> None:
    history.reset.zero_()
    wp.launch(sh._compare_and_save, dim=(2, 1), inputs=[source, rows, roots, history], device=device)
    np.testing.assert_array_equal(history.reset.numpy(), want)

  check([1, 1])
  check([0, 0])
  source.b.assign(np.ones((2, 1, 3), np.float32))
  check([1, 0])  # world 1 reads directions, not b
  check([0, 0])
  a = ident.copy()
  a[1, 0, 0, 0] = 0.5
  source.a.assign(a)
  source.skip.assign([False, True])
  check([0, 0])
  np.testing.assert_array_equal(history.a.numpy(), ident)
  source.skip.zero_()
  check([0, 1])
  np.testing.assert_array_equal(history.a.numpy(), a)
  source.material.assign([[0], [0]])
  check([0, 1])  # first use of b after selecting a coordinate reader
  source.material.assign([[0], [2]])
  check([0, 0])
  source.material.assign([[0], [0]])
  check([0, 1])
  check([0, 0])
