"""History of source-object maps that contributed to the last shaded color in each world.
A changed map invalidates color accumulation only, not previous poses, motion or jitter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.tables import batched, instance_rgba
from raywarp.core.pipeline.platform.launches import CachedLaunch
from raywarp.scene.model.unsupported import MATERIAL_SELECTORS

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.worlds.sharing import Layout

wp.set_module_options({"enable_backward": False})

_A: Final = 1
_B: Final = 2


@wp.struct
class _Inputs:
  color_rule: int
  types: wp.array1d[int]
  mesh: wp.array2d[int]
  mesh_half: wp.array1d[wp.vec3]
  material: wp.array2d[int]
  colors: wp.array2d[wp.vec4]
  base_colors: wp.array2d[wp.vec4]
  visibility: wp.array2d[int]
  visible_slot: wp.array1d[int]
  pose_slot: wp.array1d[int]
  pose: wp.array2d[wp.mat33]
  shared_pose: wp.array1d[wp.mat33]
  compact: bool
  a: wp.array2d[wp.mat33]
  b: wp.array2d[wp.vec3]
  skip: wp.array1d[bool]


@wp.struct
class _Snapshot:
  used: wp.array2d[wp.uint8]
  a: wp.array2d[wp.mat33]
  b: wp.array2d[wp.vec3]
  reset: wp.array1d[int]


@wp.func
def _dependencies(source: _Inputs, roots: wp.array1d[int], w: int, i: int) -> int:
  rgba, material = instance_rgba(source.color_rule, source.material, source.colors, source.base_colors, w, i)
  if material < 0 or material >= roots.shape[0] or rgba[3] == 0.0:
    return 0
  s = source.visible_slot[i]
  if s >= 0 and batched(source.visibility, w, s) == 0:
    return 0
  if source.types[i] == wp.static(int(ShapeType.MESH)):
    mesh = batched(source.mesh, w, i)
    if mesh < 0 or mesh >= source.mesh_half.shape[0] or source.mesh_half[mesh] == wp.vec3(0.0):
      return 0
  if roots[material] != 0:
    column = source.pose_slot[i] if source.compact else i
    pose = wp.mat33()
    if column < 0:
      pose = source.shared_pose[-1 - column]
    else:
      pose = source.pose[w, column]
    if pose == wp.mat33(0.0):
      return 0
  return roots[material]


@wp.kernel
def _compare_and_save(source: _Inputs, rows: wp.array1d[wp.vec2i], roots: wp.array1d[int], prev: _Snapshot):
  w, k = wp.tid()
  if source.skip[w % source.skip.shape[0]]:
    return
  row = rows[k]
  uses = _dependencies(source, roots, w, row[0])
  if uses == 0:
    prev.used[w, k] = wp.uint8(0)
    return
  was = int(prev.used[w, k])
  a = batched(source.a, w, row[1])
  changed = (was & wp.static(_A)) == 0 or not (a == prev.a[w, k])
  prev.a[w, k] = a
  if (uses & wp.static(_B)) != 0:
    b = batched(source.b, w, row[1])
    changed = changed or (was & wp.static(_B)) == 0 or not (b == prev.b[w, k])
    prev.b[w, k] = b
  prev.used[w, k] = wp.uint8(uses)
  if changed:
    wp.atomic_max(prev.reset, w, 1)


class SourceHistory:
  """One compact snapshot of the maps read by a Renderer with color accumulation."""

  def __init__(self, scene: GpuScene, layout: Layout, nworld: int, rows: np.ndarray, roots: list[int]) -> None:
    """Reserves 36 bytes per candidate and world for A, plus b only when a root reads it."""
    self.scene, self.layout, self.nworld = scene, layout, nworld
    self.device = device = wp.get_device(scene.device)
    self.rows = wp.array(rows, dtype=wp.vec2i, device=device)
    self.roots = wp.array(roots, dtype=int, device=device)
    shape = (nworld, len(rows))
    self.snapshot = _Snapshot()
    self.snapshot.used = wp.zeros(shape, dtype=wp.uint8, device=device)
    self.snapshot.a = wp.empty(shape, dtype=wp.mat33, device=device)
    self.snapshot.b = wp.empty(shape if any(r & _B for r in roots) else (0, 0), dtype=wp.vec3, device=device)
    self.snapshot.reset = wp.zeros(nworld, dtype=int, device=device)
    self.launch = CachedLaunch()
    scene.meshes.local_boxes()
    wp.load_module(_compare_and_save.module, device=device)

  @staticmethod
  def of(scene: GpuScene, layout: Layout, nworld: int, fields: frozenset[str]) -> SourceHistory | None:
    """No snapshot when no possible color reader has a mutable source column."""
    if scene.graph is None or not layout.nbaked:
      return None
    graph = scene.graph.program
    roots = [(_A | _B) if graph.source_inverse_ops(m) else _A if graph.reads_source_frame(m) else 0
             for m in range(graph.nmaterial)]
    if not any(roots):
      return None
    selects = bool(MATERIAL_SELECTORS & (fields | scene.binding.slots(None).keys()))
    slots = layout.object_to_baked_slot
    materials = scene.material_use.instance_material
    rows = [
      (i, slots[i]) for i in scene.rendered.tolist()
      if slots[i] >= 0 and (selects or (0 <= materials[i] < len(roots) and roots[materials[i]]))
    ]
    if not rows:
      return None
    if not selects:
      shown = {int(materials[i]) for i, _ in rows}
      roots = [r if m in shown else 0 for m, r in enumerate(roots)]
    return SourceHistory(scene, layout, nworld, np.asarray(rows, np.int32), roots)

  def update(self, frame: Frame, visible_slot: wp.array, pose_slot: wp.array, skip: wp.array) -> None:
    """Compares and commits in stream order for the current shading submission, skipping worlds
    that are paused or whose validation failed. Does not read device data back.
    """
    source = _Inputs()
    source.color_rule = int(self.scene.color_rule)
    source.types = self.scene.instance_type
    source.mesh = frame.instance_mesh
    source.mesh_half = self.scene.meshes.local_boxes()[1]
    source.material = frame.instance_material
    source.colors = frame.instance_color
    source.base_colors = frame.material_base_color
    source.visibility = frame.instance_visible
    source.visible_slot = visible_slot
    source.pose_slot = pose_slot
    source.compact = self.layout.compact
    source.pose = frame.instance_rot
    source.shared_pose = frame.shared_poses(self.layout)[1]
    source.a = frame.instance_object_to_baked
    source.b = frame.instance_object_to_baked_offset
    source.skip = skip
    self.snapshot.reset.zero_()
    self.launch.launch(
      _compare_and_save, (self.nworld, self.rows.shape[0]),
      inputs=[source, self.rows, self.roots, self.snapshot], device=self.device,
    )
