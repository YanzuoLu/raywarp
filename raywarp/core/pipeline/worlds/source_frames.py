"""Source-object frame validation. Only a root that reads the inverse coordinates needs an
invertible map. Retaining source directions for a cofactor or transpose does not require one.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp.core.pipeline.gpu_scene.binding import StaticPoses
from raywarp.core.pipeline.worlds import sharing
from raywarp.scene.model.unsupported import UnsupportedInputError

if TYPE_CHECKING:
  from collections.abc import Sequence

  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.scene.model.shader_graph import Op


RELATIVE_DET: Final = 1.0e-12


def matrix_stats(value: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """D = x·(y×z) and S = |x||y||z| of the stored columns, evaluated in float64."""
  x, y, z = np.moveaxis(np.asarray(value, np.float64), -1, 0)
  with np.errstate(invalid="ignore"):
    det = np.sum(x * np.cross(y, z), axis=-1)
    scale = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1) * np.linalg.norm(z, axis=-1)
  return det, scale


def matrix_failure(value: np.ndarray) -> str | None:
  """Why the stored matrix cannot reliably be inverted, or None."""
  if not np.isfinite(value).all():
    return f"non-finite component at {tuple(np.argwhere(~np.isfinite(value))[0].tolist())}"
  det, scale = matrix_stats(value)
  if scale == 0 or abs(det) <= RELATIVE_DET * scale:
    why = "singular" if det == 0 else "numerically unrecoverable"
    return f"{why} (D={det:.17g}, S={scale:.17g}, |D| <= {RELATIVE_DET:g} S)"
  return None


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class SourceFrames:
  """The fixed source maps before any pose or caller table is read, kept on the host for
  construction without reading back the device copy. `lost` records the original linear maps
  rejected before baking, or the stretches left unscaled by the static upload.
  """

  mesh: np.ndarray
  stretch: np.ndarray
  lost: dict[int, tuple[np.ndarray, str]]

  @staticmethod
  def of(mesh: np.ndarray, stretch: np.ndarray, before: np.ndarray, unscaled: Sequence[int]) -> SourceFrames:
    """Retains failures a rounded representative or an unscaled pose can hide."""
    det, scale = matrix_stats(before)
    lost = {
      i: (before[i].copy(), f"the static upload left the degenerate stretch unscaled (D={det[i]:.17g}, S={scale[i]:.17g})")
      for i in unscaled
    }
    # A zero scale hidden by the upload keeps its original mesh. The current pose is checked
    # when the instance can shade again, not the former zero scale.
    can_have_lost = (mesh >= 0) & np.any(before != 0, axis=(1, 2))
    bad = can_have_lost & (~np.isfinite(before).all(axis=(1, 2)) | (scale == 0) | (np.abs(det) <= RELATIVE_DET * scale))
    for i in np.flatnonzero(bad).tolist():
      detail = matrix_failure(before[i])
      explanation = f"before baking: {detail}"
      if i in lost:
        explanation = f"{lost[i][1]}; {explanation}"
      lost[i] = (before[i].copy(), explanation)
    return SourceFrames(mesh=mesh, stretch=stretch, lost=lost)


def refuse_merged(scene: GpuScene, *, selects_material: bool) -> None:
  """A merged row has no separate transforms for its source pieces. Reject only when a real
  material selector can put a source reader on a row where that merge actually happened."""
  row = scene._first_merged_instance  # noqa: SLF001
  if not selects_material or row is None or scene.graph is None:
    return
  graph = scene.graph.program
  root = next((m for m in range(graph.nmaterial) if graph.reads_source_frame(m)), None)
  if root is None:
    return
  name, material = sharing.instance_names(scene)[row], scene.material_use.materials[root]
  raise UnsupportedInputError(
    instance=name,
    material=material,
    field="instance.material",
    message=(
      f"{name}: construction, merged instance row {row} can select root {root} ({material!r}), which reads its source "
      "object frame. Static merging discarded the separate transforms of its pieces. Fix: upload with "
      "SceneOptions(prepare_material_swaps=True) or disable static mesh merging."
    ),
  )


def inverse_roots(scene: GpuScene, *, mesh: bool = False) -> tuple[tuple[Op, ...], ...]:
  """The inverse consumers by actual material root, independent of which instances may show it."""
  if scene.graph is None:
    return ()
  graph = scene.graph.program
  return tuple(graph.source_inverse_ops(m, mesh=mesh) for m in range(graph.nmaterial))


def variable_poses(scene: GpuScene, per_world: sharing.PerWorld | None) -> np.ndarray:
  """The poses that can vary after upload. Bindings may serve poses, including shared poses,
  independently of the host's initial pose store."""
  if not isinstance(scene.binding, StaticPoses):
    return np.ones(scene.ninstance, bool)
  patterns = () if per_world is None else per_world.geometry()["pose"]
  return sharing.match(sharing.instance_names(scene), patterns)


def source_slot(scene: GpuScene, per_world: sharing.PerWorld | None) -> np.ndarray:
  """The host object-to-baked columns in instance order (-1 unless declared)."""
  patterns = () if per_world is None else per_world.geometry()["object_to_baked"]
  matched = sharing.match(sharing.instance_names(scene), patterns, "PerWorld.object_to_baked")
  return np.where(matched, np.cumsum(matched) - 1, -1)


def source_error(
  scene: GpuScene,
  *,
  instance: int,
  material: int,
  mesh: int,
  column: int,
  ops: Sequence[Op],
  field: str,
  value: np.ndarray,
  detail: str,
  submission: int | None = None,
  world: int | None = None,
) -> UnsupportedInputError:
  """The same input error at construction or from a submission's retained values."""
  path = sharing.instance_names(scene)[instance]
  root = scene.material_use.materials[material]
  stage = "construction (no submission or world)" if submission is None else f"submission {submission}, world {world}"
  at = "undeclared" if column < 0 else str(column)
  nodes = ", ".join(op.name for op in ops)
  return UnsupportedInputError(
    instance=path,
    material=root,
    field=field,
    message=(
      f"{path}: {stage}, instance {instance}, column {at}, mesh/sub-slot {mesh}, material {material} ({root!r}), "
      f"{nodes} needs an inverse source frame. {field} = {value.tolist()}: {detail}. "
      "Fix: restore nonzero independent coordinate axes or correct the baking map."
    ),
  )


def _inverse_failure(linear: wp.mat33, origin: np.ndarray) -> tuple[str, np.ndarray, str] | None:
  """Checks the same float32 determinant, inverse and affine translation as shading. The actual
  inverse must still have rank three once stored, even if the input passed the relative test."""
  mat = np.asarray(linear, np.float32).reshape(3, 3)
  fail = matrix_failure(mat)
  if fail is not None:
    return "object_linear", mat, fail
  det = wp.determinant(linear)
  if det == 0 or not np.isfinite(det):
    return "object_linear", mat, f"determinant {det:g} in float32 inverse arithmetic"
  inv = wp.inverse(linear)
  got = np.asarray(inv, np.float32).reshape(3, 3)
  if not np.isfinite(got).all() or matrix_stats(got)[0] == 0:
    return "object_linear", mat, f"unrepresentable float32 inverse {got.tolist()}, determinant {det:g}"
  shift = np.asarray(inv @ wp.vec3(*origin.tolist()), np.float32)
  if not np.isfinite(shift).all():
    return "object_origin", origin, f"non-finite float32 inverse translation {(-shift).tolist()}"
  return None


def refuse_fixed(scene: GpuScene, per_world: sharing.PerWorld | None, *, selects_material: bool) -> None:
  """Refuses lost fixed source frames before allocating a Renderer. Fixed factors are checked
  even if another factor is live. Fixed poses hidden at zero scale never consume the frame.
  """
  roots_by_shape = inverse_roots(scene), inverse_roots(scene, mesh=True)
  first = tuple(next((m for m, ops in enumerate(roots) if ops), -1) for roots in roots_by_shape)
  if first[0] < 0 and first[1] < 0:
    return
  facts = scene._source_frames  # noqa: SLF001
  assert facts is not None
  movable = variable_poses(scene, per_world)
  slots = source_slot(scene, per_world)
  poses = scene.init_pose
  for i in scene.rendered.tolist():
    mesh = int(facts.mesh[i])
    kind = int(mesh >= 0)
    roots = roots_by_shape[kind]
    mat = first[kind] if selects_material else int(scene.material_use.instance_material[i])
    if mat < 0 or mat >= len(roots) or not roots[mat]:
      continue
    p, t = poses.rot[i], poses.pos[i]
    if not movable[i] and not np.any(p):
      continue
    b = facts.stretch[i]
    failure = None
    if i in facts.lost:
      value, reason = facts.lost[i]
      failure = "instance_stretch", value, reason
    elif (reason := matrix_failure(b)) is not None:
      failure = "instance_stretch", b, reason
    elif not movable[i]:
      if (reason := matrix_failure(p)) is not None:
        failure = "instance.rot", p, reason
      elif not np.isfinite(t).all():
        failure = "instance.pos", t, "non-finite position component"
      elif slots[i] < 0:
        linear = wp.mat33(*p.flatten().tolist()) @ wp.mat33(*b.flatten().tolist())
        failure = _inverse_failure(linear, t)
    if failure is not None:
      field, value, detail = failure
      raise source_error(
        scene,
        instance=i,
        material=mat,
        mesh=int(facts.mesh[i]),
        column=int(slots[i]),
        ops=roots[mat],
        field=field,
        value=value,
        detail=detail,
      )
