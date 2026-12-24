from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline.gpu_scene.writable import Geometry
from raywarp.core.pipeline.upload.writable import declared
from raywarp.scene.model.mesh_update import CORNER_ATTRIBUTES, MeshUpdate

_POINTS = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype="<f4")
_TRI = np.array([[0, 1, 2], [0, 2, 3]], dtype="<i4")
_FIELDS = ("positions", "triangles", "generated", *(name for name, _ in CORNER_ATTRIBUTES))


def _complete(materials=(0, 1)) -> MeshUpdate:
  corners = {name: np.ones((2, 3, width), dtype="<f4") for name, width in CORNER_ATTRIBUTES}
  return MeshUpdate(
    0, _POINTS.copy(), triangles=_TRI.copy(), material=np.array(materials, dtype="<i4"),
    generated=_POINTS.copy(), **corners,
  )


def _column(geo: Geometry, name: str) -> np.ndarray:
  return geo.corners[name] if name in geo.corners else getattr(geo, name)


@pytest.mark.parametrize("name", _FIELDS)
@pytest.mark.parametrize("submit", [lambda a: a, np.ndarray.view, np.ndarray.copy], ids=["same", "view", "copy"])
def test_each_geometry_column_keeps_the_last_submitted_values(name, submit) -> None:
  request = _complete()
  previous = Geometry.of(request, (0, 1))
  values, held = getattr(request, name), _column(previous, name)
  assert values.flags.writeable and held.flags.c_contiguous and not held.flags.writeable
  assert not np.shares_memory(values, held)
  baseline, equal = values.copy(), values.copy()
  same, change = previous.updated(dataclasses.replace(request, **{name: equal}), (0, 1), request.attributes())
  assert not (change.points or change.triangles or change.corners or change.generated)
  assert _column(same, name) is held
  if name == "triangles":
    equal[...] = [[0, 1, 3], [1, 2, 3]]
  elif name in ("tangents", "tangents1"):
    equal[..., 3] = -1
  else:
    equal.flat[0] += 0.25
  values[...] = equal
  omitted, _ = same.updated(MeshUpdate(0, held if name == "positions" else request.positions), (0, 1), request.attributes())
  assert _column(omitted, name) is held
  committed, change = omitted.updated(dataclasses.replace(request, **{name: submit(values)}), (0, 1), request.attributes())
  assert change.points == (name == "positions")
  assert change.triangles == (name == "triangles")
  assert change.generated == (name == "generated")
  assert change.corners == {name} & request.attributes()
  now = _column(committed, name)
  assert not np.shares_memory(now, values)
  np.testing.assert_array_equal(now, equal)
  np.testing.assert_array_equal(_column(previous, name), baseline)


def test_positions_compare_signed_zero_and_restore_reuses_owned_columns() -> None:
  request = _complete()
  previous = Geometry.of(request, (0, 1))
  request.positions[0, 0] = -0.0
  chosen, change = previous.updated(MeshUpdate(0, request.positions), (0, 1), request.attributes())
  assert change.points and chosen.positions.view("<u4")[0, 0] == 0x80000000
  restored, delta = previous.updated(chosen.as_update(0, (0, 1), borrow=True), (0, 1), request.attributes(), reuse_snapshots=True)
  assert delta == change
  for name in _FIELDS:
    assert np.shares_memory(_column(chosen, name), _column(restored, name))
    assert not _column(restored, name).flags.writeable
  exported = restored.as_update(0, (0, 1))
  for name in _FIELDS:
    row = getattr(exported, name)
    assert not np.shares_memory(row, _column(restored, name))
    row[...] = 0
  np.testing.assert_array_equal(restored.triangles, _TRI)


def test_material_partition_is_owned_and_an_unchanged_partition_stays_put() -> None:
  request = _complete()
  previous = Geometry.of(request, (0, 1))
  assert not np.shares_memory(previous.part, request.material)
  np.testing.assert_array_equal(previous.part, [0, 1])
  request.material[...] = (1, 0)
  omitted, change = previous.updated(MeshUpdate(0, request.positions), (0, 1), request.attributes())
  assert omitted.part is previous.part and not change.triangles
  regrouped, change = omitted.updated(MeshUpdate(0, request.positions, material=request.material), (0, 1), request.attributes())
  assert change.triangles and change.corners == request.attributes()
  assert regrouped.triangles is previous.triangles
  assert not np.shares_memory(regrouped.part, request.material)
  assert all(regrouped.corners[name] is previous.corners[name] for name in request.attributes())
  np.testing.assert_array_equal(regrouped.part, [1, 0])


def test_dynamic_declaration_accepts_reused_arrays_before_build() -> None:
  b = rw.SceneBuilder()
  materials = [b.add_material(rw.Material(name=f"material {i}")) for i in range(2)]
  initial = _complete(materials)
  wanted = {name: getattr(initial, name).copy() for name in (*_FIELDS, "material")}
  b.add_dynamic_mesh(0, initial, materials=materials)
  for name in wanted:
    getattr(initial, name)[...] = 0
  declared_initial = declared(b.build())[0].initial
  for name, values in wanted.items():
    np.testing.assert_array_equal(getattr(declared_initial, name), values)
