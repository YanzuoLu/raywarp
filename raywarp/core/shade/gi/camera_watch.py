"""The probes' dependence on the render camera through node graphs.

A material's node graph that reads Camera or Window coordinates shades a probe ray's hit in render
camera 0 of the hit's world (`shade/materials/graph.py`, `begin_hit`): the probes' light then
changes with that camera. A `CameraWatch` holds one device snapshot per world of the camera fields
those coordinates read (Camera: the pose; Window: the pose, the projection, the sensor, the field of
view, the intrinsics, the lens coefficients and the resolution), compares the frame's cameras with
it field by field (`compare`: exact equality, a world without a snapshot differs) into a gate
flag, and writes the frame's cameras into it once the gated re-bake ran (`commit`): the probes are
re-baked on the frame the camera changes, with no host read. A volume of one page per world
(`groups.Groups.fixed_worlds`) compares each world on its own (`compare_rows`) and takes the cameras
of the worlds whose page was baked (`commit_rows`).
"""

from __future__ import annotations

from typing import Final

import warp as wp

from raywarp.core.kernels.abi.structs import Cameras, lens_coefficients
from raywarp.core.kernels.abi.tables import batched
from raywarp.core.shade.gi import kernels

wp.set_module_options({"enable_backward": False})

# What the probes read of the camera (`bake_keys.camera_dependence`, the values of
# `GraphProgram.camera_reads`).
NONE: Final = 0
POSE: Final = 1  # Camera coordinates: its pose
PROJECTION: Final = 2  # Window coordinates: its pose, projection, lens and resolution


@wp.struct
class CameraState:
  """The fields of a world's render camera 0 that Camera and Window coordinates read."""

  pos: wp.vec3
  rot: wp.mat33
  projection: wp.int32
  sensorsize: wp.vec2
  znear: wp.float32
  scale: wp.int32
  fovy: wp.float32
  intrinsics: wp.vec4
  distortion: lens_coefficients
  res: wp.vec2i


@wp.func
def camera_state(
  # Model:
  cams: Cameras,
  # In:
  worldid: wp.int32,
) -> CameraState:
  """World `worldid`'s render camera 0 as `camera.pixel_at` resolves it."""
  s = CameraState()
  s.pos = cams.camera_pos[worldid, 0]
  s.rot = cams.camera_rot[worldid, 0]
  lens = cams.lens[0]
  s.projection = lens.projection
  s.sensorsize = lens.sensorsize
  s.znear = lens.znear
  s.scale = lens.scale
  s.fovy = batched(cams.camera_fovy, worldid, 0)
  s.intrinsics = batched(cams.camera_intrinsics, worldid, 0)
  s.distortion = batched(cams.camera_distortion, worldid, 0)
  s.res = cams.camera_res[0]
  return s


@wp.func
def _pose_differs(a: CameraState, b: CameraState) -> bool:
  """Whether the poses of `a` and `b` differ in any component."""
  out = False
  for i in range(3):
    if a.pos[i] != b.pos[i]:
      out = True
    for j in range(3):
      if a.rot[i, j] != b.rot[i, j]:
        out = True
  return out


@wp.func
def _lens_differs(a: CameraState, b: CameraState) -> bool:
  """Whether the projection, sensor, field of view, intrinsics, lens coefficients or resolution
  of `a` and `b` differ in any component."""
  out = a.projection != b.projection or a.znear != b.znear or a.scale != b.scale or a.fovy != b.fovy
  for i in range(2):
    if a.sensorsize[i] != b.sensorsize[i] or a.res[i] != b.res[i]:
      out = True
  for i in range(4):
    if a.intrinsics[i] != b.intrinsics[i]:
      out = True
  for i in range(12):
    if a.distortion[i] != b.distortion[i]:
      out = True
  return out


@wp.func
def _changed(
  # Model:
  cams: Cameras,
  # In:
  level: int,
  states: wp.array1d[CameraState],
  valid: wp.array1d[wp.int32],
  w: int,
) -> bool:
  """Whether world w's render camera 0 differs from its snapshot in the fields `level` reads, or
  it has none."""
  now = camera_state(cams, w)
  old = states[w]
  changed = valid[w] == 0 or _pose_differs(now, old)
  if level == PROJECTION and _lens_differs(now, old):
    changed = True
  return changed


@wp.kernel
def compare(
  # Model:
  cams: Cameras,
  # In:
  level: int,
  states: wp.array1d[CameraState],
  valid: wp.array1d[wp.int32],
  # Out:
  dirty: wp.array1d[int],
):
  """Sets `dirty[0]` when world w's render camera 0 differs from its snapshot in the fields
  `level` reads (`POSE`, `PROJECTION`), or it has none (`dirty` zeroed before)."""
  w = wp.tid()
  if _changed(cams, level, states, valid, w):
    dirty[0] = 1


@wp.kernel
def commit(
  # Model:
  cams: Cameras,
  # In:
  dirty: wp.array1d[int],
  force: int,
  # Out:
  states: wp.array1d[CameraState],
  valid: wp.array1d[wp.int32],
):
  """Writes world w's render camera 0 into its snapshot when `dirty[0]` or `force` is set."""
  w = wp.tid()
  if dirty[0] != 0 or force != 0:
    states[w] = camera_state(cams, w)
    valid[w] = 1


@wp.kernel
def compare_rows(
  # Model:
  cams: Cameras,
  # In:
  level: int,
  states: wp.array1d[CameraState],
  valid: wp.array1d[wp.int32],
  # Out:
  changed: wp.array1d[wp.int32],
):
  """changed[w]: world w's render camera 0 differs from its snapshot (`compare`'s test)."""
  w = wp.tid()
  changed[w] = wp.where(_changed(cams, level, states, valid, w), 1, 0)


@wp.kernel
def commit_rows(
  # Model:
  cams: Cameras,
  # In:
  gates: wp.array1d[int],
  # Out:
  states: wp.array1d[CameraState],
  valid: wp.array1d[wp.int32],
):
  """Writes world w's render camera 0 into its snapshot when gates[w] is set (its page baked)."""
  w = wp.tid()
  if gates[w] != 0:
    states[w] = camera_state(cams, w)
    valid[w] = 1


class CameraWatch:
  """The per-world camera snapshots of a probe volume whose light reads the render camera, and the
  gate flag of this frame's comparison (`dirty`: a `volume.Gate`).

  Args:
    nworld: worlds (one snapshot each).
    device: the device.
  """

  def __init__(self, nworld: int, device: wp.Device) -> None:
    """No snapshot yet: the first comparison sets the gate."""
    self.nworld = nworld
    self.device = device
    self.states = wp.zeros(nworld, dtype=CameraState, device=device)
    self.valid = wp.zeros(nworld, dtype=wp.int32, device=device)
    self.dirty = wp.zeros(1, dtype=int, device=device)
    # Per world: the last `compare_rows`.
    self.changed = wp.zeros(nworld, dtype=wp.int32, device=device)
    # Cold re-bakes the gate ran (one per changed frame; read by tests).
    self.rebakes = wp.zeros(1, dtype=int, device=device)

  def compare(self, cams: Cameras, level: int) -> wp.array[int, [1]]:
    """Sets the gate flag when a world's render camera 0 differs from its snapshot in what
    `level` reads; returns the gate."""
    self.dirty.zero_()
    wp.launch(compare, dim=self.nworld, inputs=[cams, level, self.states, self.valid], outputs=[self.dirty], device=self.device)
    wp.launch(kernels.advance, dim=1, inputs=[self.dirty, 1], outputs=[self.rebakes], device=self.device)
    return self.dirty

  def commit(self, cams: Cameras, *, force: bool = False) -> None:
    """Writes the frame's cameras into the snapshots the gate (or `force`: a bake of this frame)
    re-baked for."""
    wp.launch(
      commit, dim=self.nworld, inputs=[cams, self.dirty, int(force)], outputs=[self.states, self.valid], device=self.device
    )

  def compare_rows(self, cams: Cameras, level: int) -> wp.array[wp.int32, [int]]:
    """Per world (nworld,): 1 when its render camera 0 differs from its snapshot in what `level`
    reads (`compare_rows`); the array is the watch's own, rewritten by the next call."""
    wp.launch(
      compare_rows, dim=self.nworld, inputs=[cams, level, self.states, self.valid], outputs=[self.changed], device=self.device
    )
    return self.changed

  def commit_rows(self, cams: Cameras, gates: wp.array[int, [int]]) -> None:
    """Writes the frame's cameras into the snapshots of the worlds whose gate (nworld,) is set."""
    wp.launch(commit_rows, dim=self.nworld, inputs=[cams, gates], outputs=[self.states, self.valid], device=self.device)
