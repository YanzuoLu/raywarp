"""The mandatory pre-shading source-frame check, separate from the sampled validation word.
The first rejected submission keeps its device record for the lifetime of the Renderer. A mapped
pinned word is written only on failure, after the record and the output gates are ready.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp._base.records import record_field
from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi.tables import batched, instance_rgba, material_id
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.platform.launches import CachedLaunch
from raywarp.core.pipeline.worlds import source_frames
from raywarp.core.shade.materials.graph import object_linear, object_origin
from raywarp.core.shade.materials.material import GraphTables
from raywarp.scene.model.unsupported import MATERIAL_SELECTORS, UnsupportedInputError

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.core.pipeline.worlds.sharing import Layout, PerWorld
  from raywarp.scene.model.shader_graph import Op


wp.set_module_options({"enable_backward": False})

_A: Final = 1
_B_OFFSET: Final = 2
_ROT: Final = 3
_POS: Final = 4
_LINEAR: Final = 5
_ORIGIN: Final = 6
_FIELDS = (
  "", "instance.object_to_baked", "instance.object_to_baked_offset", "instance.rot", "instance.pos",
  "object_linear", "object_origin",
)
_NONFINITE: Final = 1
_RELATIVE: Final = 2
_F32_DET: Final = 3
_F32_INVERSE: Final = 4
_F32_TRANSLATION: Final = 5
_RELATIVE_DET = wp.constant(wp.float64(source_frames.RELATIVE_DET))


@wp.struct
class _Geometry:
  instance_type: wp.array1d[int]
  instance_mesh: wp.array2d[int]
  instance_material: wp.array2d[int]
  instance_color: wp.array2d[wp.vec4]
  material_base_color: wp.array2d[wp.vec4]
  color_rule: int
  mesh_half: wp.array1d[wp.vec3]
  instance_pos: wp.array2d[wp.vec3]
  instance_rot: wp.array2d[wp.mat33]
  shared_pos: wp.array1d[wp.vec3]
  shared_rot: wp.array1d[wp.mat33]
  pose_slot: wp.array1d[int]
  visible_slot: wp.array1d[int]
  instance_visible: wp.array2d[int]
  compact: bool


@wp.struct
class _Failure:
  sequence: wp.int64
  world: int
  instance: int
  column: int
  mesh: int
  material: int
  field: int
  reason: int
  matrix: wp.mat33
  offset: wp.vec3
  result: wp.vec3
  det: wp.float64
  scale: wp.float64
  det_f32: float


@wp.struct
class _Gate:
  sequence: wp.array1d[wp.int64]
  rejected: wp.array1d[int]
  record: wp.array1d[_Failure]
  ready: wp.array1d[int]
  skip: wp.array1d[bool]
  worlds: wp.array1d[int]
  resumed: wp.array1d[bool]


@wp.func
def _suppress(gate: _Gate):
  """A rejected submission neither produces outputs nor advances per-world history."""
  for k in range(gate.skip.shape[0]):
    gate.skip[k] = True
  for k in range(gate.worlds.shape[0]):
    gate.worlds[k] = -1
  for k in range(gate.resumed.shape[0]):
    gate.resumed[k] = False


@wp.kernel
def _begin(gate: _Gate):
  gate.sequence[0] += wp.int64(1)
  if gate.rejected[0] != 0:
    _suppress(gate)


@wp.func_native("""
#if defined(__CUDA_ARCH__)
  __threadfence_system();
#endif
""")
def _publish_record():
  """Publishes the device record before the CPU can observe its notification word."""
  ...


@wp.func
def _report(gate: _Gate, failure: _Failure):
  if wp.atomic_cas(gate.rejected, 0, 0, 1) == 0:
    gate.record[0] = failure
    _suppress(gate)
    _publish_record()
    gate.ready[0] = 1


@wp.func
def _measures(m: wp.mat33) -> tuple[wp.float64, wp.float64]:
  x = wp.vec3d(wp.float64(m[0, 0]), wp.float64(m[1, 0]), wp.float64(m[2, 0]))
  y = wp.vec3d(wp.float64(m[0, 1]), wp.float64(m[1, 1]), wp.float64(m[2, 1]))
  z = wp.vec3d(wp.float64(m[0, 2]), wp.float64(m[1, 2]), wp.float64(m[2, 2]))
  return wp.dot(x, wp.cross(y, z)), wp.length(x) * wp.length(y) * wp.length(z)


@wp.func
def _relative_reject(det: wp.float64, scale: wp.float64) -> bool:
  return scale == wp.float64(0.0) or wp.abs(det) <= _RELATIVE_DET * scale


@wp.func
def _matrix(failure: _Failure, field: int, value: wp.mat33) -> _Failure:
  out = failure
  out.field = field
  out.matrix = value
  if not wp.isfinite(value):
    out.reason = wp.static(_NONFINITE)
  else:
    d, s = _measures(value)
    out.det = d
    out.scale = s
    if _relative_reject(d, s):
      out.reason = wp.static(_RELATIVE)
  return out


@wp.func
def _offset(failure: _Failure, field: int, value: wp.vec3) -> _Failure:
  out = failure
  out.field = field
  out.offset = value
  if not wp.isfinite(value):
    out.reason = wp.static(_NONFINITE)
  return out


@wp.func
def _composition(failure: _Failure, tables: GraphTables, w: int, i: int, pos: wp.vec3, pose: wp.mat33) -> _Failure:
  linear = object_linear(tables, w, i, pose)
  out = _matrix(failure, wp.static(_LINEAR), linear)
  if out.reason != 0:
    return out
  d32 = wp.determinant(linear)
  out.det_f32 = d32
  if not wp.isfinite(d32) or d32 == 0.0:
    out.reason = wp.static(_F32_DET)
    return out
  inv = wp.inverse(linear)
  if not wp.isfinite(inv):
    out.reason = wp.static(_F32_INVERSE)
    return out
  inv_d, _ = _measures(inv)
  if inv_d == wp.float64(0.0):
    out.reason = wp.static(_F32_INVERSE)
    return out
  origin = object_origin(tables, w, i, pos, pose)
  out = _offset(out, wp.static(_ORIGIN), origin)
  if out.reason == 0:
    translation = -(inv @ origin)
    if not wp.isfinite(translation):
      out.reason = wp.static(_F32_TRANSLATION)
      out.result = translation
  return out


@wp.kernel
def _check(  # noqa: C901  # fixed launch, with distinct visibility, pose and input-field gates
  geo: _Geometry,
  tables: GraphTables,
  rows: wp.array1d[wp.vec2i],
  reads_inverse: wp.array1d[wp.vec2i],
  listed: wp.array1d[int],
  gate: _Gate,
):
  w, k = wp.tid()
  if listed.shape[0] != 0 and listed[w] == 0:
    return
  row = rows[k]
  i = row[0]
  root = material_id(geo.instance_material, reads_inverse.shape[0], w, i)
  mesh_shape = geo.instance_type[i] == wp.static(int(ShapeType.MESH))
  if root < 0 or reads_inverse[root][int(mesh_shape)] == 0:
    return
  vis = geo.visible_slot[i]
  if vis >= 0 and batched(geo.instance_visible, w, vis) == 0:
    return
  color, _material = instance_rgba(geo.color_rule, geo.instance_material, geo.instance_color, geo.material_base_color, w, i)
  if color[3] == 0.0:
    return
  mesh = batched(geo.instance_mesh, w, i)
  if mesh_shape:
    if mesh < 0 or mesh >= geo.mesh_half.shape[0]:
      return
    if geo.mesh_half[mesh] == wp.vec3(0.0):  # an empty sub-slot, or no separated points
      return
  # Same compact/shared addressing as rays.instance_pose. World rows of authored slots may
  # broadcast; compact pose arrays use the actual world row.
  j = geo.pose_slot[i] if geo.compact else i
  pos, pose = wp.vec3(), wp.mat33()
  if j < 0:
    pos = geo.shared_pos[-1 - j]
    pose = geo.shared_rot[-1 - j]
  else:
    pos = geo.instance_pos[w, j]
    pose = geo.instance_rot[w, j]
  if pose == wp.mat33(0.0):  # zero pose scale hides the instance; zero A does not
    return
  column = tables.compact_slot[i]
  fail = _Failure()
  fail.sequence = gate.sequence[0]
  fail.world = w
  fail.instance = i
  fail.column = column
  fail.mesh = mesh
  fail.material = root
  if column >= 0:
    fail = _matrix(fail, wp.static(_A), batched(tables.object_to_baked, w, column))
    if fail.reason == 0:
      fail = _offset(fail, wp.static(_B_OFFSET), batched(tables.object_to_baked_offset, w, column))
  if fail.reason == 0 and row[1] != 0:
    fail = _matrix(fail, wp.static(_ROT), pose)
    if fail.reason == 0:
      fail = _offset(fail, wp.static(_POS), pos)
  if fail.reason == 0:
    fail = _composition(fail, tables, w, i, pos, pose)
  if fail.reason != 0:
    _report(gate, fail)


class SourceValidator:
  """A single renderer's compact candidate plan and sticky failure record."""

  def __init__(
    self, scene: GpuScene, layout: Layout, nworld: int, rows: np.ndarray,
    roots: tuple[tuple[tuple[Op, ...], ...], tuple[tuple[Op, ...], ...]],
  ) -> None:
    """Reserves the candidate, output gate and first-error buffers once."""
    self.scene, self.layout, self.nworld, self.roots = scene, layout, nworld, roots
    self.device = device = wp.get_device(scene.device)
    self.rows = wp.array(rows, dtype=wp.vec2i, device=device)
    self.reads_inverse = wp.array(np.column_stack([[bool(r) for r in kind] for kind in roots]).astype(np.int32),
                                  dtype=wp.vec2i, device=device)
    self.all_worlds = wp.array(np.arange(nworld, dtype=np.int32), dtype=int, device=device)
    self.sequence = wp.zeros(1, dtype=wp.int64, device=device)
    self.rejected = wp.zeros(1, dtype=int, device=device)
    self.record = wp.empty(1, dtype=_Failure, device=device)
    self.ready = wp.zeros(1, dtype=int, device="cpu", pinned=device.is_cuda)
    self._ready_view = self.ready.numpy()
    self.no_list = wp.empty(0, dtype=int, device=device)
    self.no_resume = wp.empty(0, dtype=bool, device=device)
    self.stream: wp.Stream | None = None
    self.error: UnsupportedInputError | None = None
    self._begin = CachedLaunch()
    self._check = CachedLaunch()

  @staticmethod
  def of(scene: GpuScene, layout: Layout, per_world: PerWorld | None, nworld: int) -> SourceValidator | None:
    """No device state is required without a possible inverse reader of a mutable map."""
    roots = source_frames.inverse_roots(scene), source_frames.inverse_roots(scene, mesh=True)
    first = tuple(any(kind) for kind in roots)
    if not any(first):
      return None
    variable = source_frames.variable_poses(scene, per_world)
    mapped = np.asarray(layout.object_to_baked_slot) >= 0
    dynamic = {*(per_world.fields() if per_world is not None else ()), *scene.binding.slots(None)}
    chosen = scene.material_use.instance_material
    selector = bool(MATERIAL_SELECTORS & dynamic)
    facts = scene._source_frames  # noqa: SLF001  # upload's source map in host instance order
    assert facts is not None
    candidates = []
    for i in scene.rendered.tolist():
      k, m = int(facts.mesh[i] >= 0), int(chosen[i])
      if (mapped[i] or variable[i]) and (first[k] if selector else (0 <= m < len(roots[k]) and bool(roots[k][m]))):
        candidates.append(i)
    if not candidates:
      return None
    rows = np.column_stack((candidates, variable[candidates])).astype(np.int32)
    return SourceValidator(scene, layout, nworld, rows, roots)

  def prepare(self) -> None:
    """Makes the box table and loads the check's module outside graph capture."""
    self.scene.meshes.local_boxes()
    wp.load_module(_check.module, device=self.device)

  def enqueue(
    self,
    frame: Frame,
    tables: GraphTables,
    visible_slot: wp.array,
    pose_slot: wp.array,
    skip: wp.array,
    worlds: wp.array,
    *,
    listed: wp.array | None,
    resumed: wp.array | None,
  ) -> None:
    """Reads the same frame arrays as shading. Captured launches read the current contents."""
    geo = _Geometry()
    geo.instance_type = self.scene.instance_type
    geo.instance_mesh, geo.instance_material = frame.instance_mesh, frame.instance_material
    geo.instance_color, geo.material_base_color = frame.instance_color, frame.material_base_color
    geo.color_rule = int(self.scene.color_rule)
    geo.mesh_half = self.scene.meshes.local_boxes()[1]
    geo.instance_pos, geo.instance_rot = frame.instance_pos, frame.instance_rot
    geo.shared_pos, geo.shared_rot = frame.shared_poses(self.layout)
    geo.pose_slot, geo.compact = pose_slot, self.layout.compact
    geo.visible_slot, geo.instance_visible = visible_slot, frame.instance_visible
    gate = _Gate()
    gate.sequence, gate.rejected, gate.record, gate.ready = self.sequence, self.rejected, self.record, self.ready
    gate.skip, gate.worlds, gate.resumed = skip, worlds, self.no_resume if resumed is None else resumed
    inputs = [geo, tables, self.rows, self.reads_inverse, self.no_list if listed is None else listed, gate]
    self._begin.launch(_begin, (1,), inputs=[gate], device=self.device)
    self._check.launch(_check, (self.nworld, self.rows.shape[0]), inputs=inputs, device=self.device)
    if not self.device.is_cuda:
      self.poll()

  def submission_stream(self) -> None:
    """Remembers the producing stream before eager work or a captured replay is submitted."""
    if self.device.is_cuda:
      self.stream = wp.get_stream(self.device)

  def drain(self) -> None:
    """Waits for the producing stream before reporting a failure or releasing its inputs."""
    if self.stream is not None:
      wp.synchronize_stream(self.stream)

  def poll(self, *, repeat: bool = True) -> None:
    """Returns without waiting unless the independent notification says the frame failed."""
    if self.error is not None:
      if repeat:
        raise self.error
      return
    if self._ready_view[0] == 0:
      return
    self.drain()
    # Only on failure; the producer is drained, and the retained record is never reused.
    rec = host_copy(self.record)

    def get(field: str):
      return record_field(rec, field)[0]

    i, root, field, why = int(get("instance")), int(get("material")), int(get("field")), int(get("reason"))
    value = get("offset") if field in (_B_OFFSET, _POS, _ORIGIN) else get("matrix")
    d, s = float(get("det")), float(get("scale"))
    stats = f"D={d:.17g}, S={s:.17g}, relative threshold={source_frames.RELATIVE_DET:g}"
    if why == _NONFINITE:
      detail = f"non-finite component at {tuple(np.argwhere(~np.isfinite(value))[0].tolist())}"
    elif why == _RELATIVE:
      detail = ("singular" if d == 0.0 else "numerically unrecoverable") + f" ({stats})"
    elif why == _F32_DET:
      detail = f"float32 determinant {float(get('det_f32')):g} cannot be inverted ({stats})"
    elif why == _F32_INVERSE:
      detail = f"the inverse is not finite and full rank in float32 ({stats})"
    else:
      detail = f"non-finite inverse translation in float32: {get('result').tolist()} ({stats})"
    mesh = int(get("mesh"))
    self.error = source_frames.source_error(
      self.scene, instance=i, material=root, field=_FIELDS[field], mesh=mesh, column=int(get("column")),
      ops=self.roots[int(mesh >= 0)][root], value=value, detail=detail,
      submission=int(get("sequence")), world=int(get("world")),
    )
    raise self.error
