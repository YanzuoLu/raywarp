"""Sticky first-fault record for software rendering queues."""

from __future__ import annotations

from typing import Final

import warp as wp

STAGE_INLINE: Final = 1
STAGE_PRIMARY: Final = 2
STAGE_LAYER: Final = 3
STAGE_REFLECTION: Final = 4
STAGE_AREA: Final = 5
STAGE_INLINE_BOUNCE: Final = 6
STAGE_SHARED_SHADOW: Final = 7

FAULT_REFLECTION: Final = 1
FAULT_SHADOW: Final = 2
FAULT_BUDGET: Final = 3
FAULT_CONTINUATION: Final = 4
FAULT_AREA: Final = 5
FAULT_CHAIN: Final = 6
FAULT_REEMISSION: Final = 7
FAULT_SHADOW_WORLD: Final = 8
FAULT_SHADOW_PRIMITIVE: Final = 9
FAULT_SHADOW_INSTANCE: Final = 10
FAULT_SHADOW_OPTICS: Final = 11
FAULT_SHADOW_WALK: Final = 12
FAULT_SHADOW_COUNT: Final = 13
FAULT_SHADOW_REPEAT: Final = 14
FAULT_SHADOW_FACTOR: Final = 15
FAULT_SHADOW_PRODUCT: Final = 16

_STAGES: Final = {1: "inline", 2: "primary", 3: "layer", 4: "reflection", 5: "area", 6: "inline bounce", 7: "shared batch"}
_KINDS: Final = {1: "reflection", 2: "shadow", 3: "budget", 4: "continuation", 5: "area item", 6: "chain", 7: "re-emission"}
# The transmittance faults of one shadow ray (`latch_shadow_fault`); the last two carry a
# component's float bits.
_SHADOW_KINDS: Final = {
  FAULT_SHADOW_WORLD: "world index",
  FAULT_SHADOW_PRIMITIVE: "BVH primitive",
  FAULT_SHADOW_INSTANCE: "original instance index",
  FAULT_SHADOW_OPTICS: "transmittance entry",
  FAULT_SHADOW_WALK: "dropped BVH children",
  FAULT_SHADOW_COUNT: "instances left above the cursor",
  FAULT_SHADOW_REPEAT: "instance met twice in one scan",
  FAULT_SHADOW_FACTOR: "non-finite transmittance factor",
  FAULT_SHADOW_PRODUCT: "non-finite transmittance product",
}
_SHADOW_BITS: Final = frozenset((FAULT_SHADOW_FACTOR, FAULT_SHADOW_PRODUCT))


@wp.struct
class QueueFault:
  """Device record and an aligned CPU-visible flag written only by the winning fault reporter."""

  data: wp.array1d[wp.int64]
  ready: wp.array1d[wp.int32]
  serial: wp.array1d[wp.int64]
  enabled: int
  stage: int
  pixel_offset: int
  rays_in_chunk: int
  spp2: int
  sample_start: int


@wp.func(inline=True)
def begin_queue_frame(fault: QueueFault):
  """Advance the submission serial without clearing any earlier fault."""
  if fault.enabled != 0:
    fault.serial[0] = fault.serial[0] + wp.int64(1)


@wp.func
def _latch_fault(
  fault: QueueFault, kind: int, world: int, position: wp.int64, sample: int, producer: int, window: wp.int64,
  requested: wp.int64, capacity: wp.int64,
):
  """Write the record once, from the first reporter (the stage is the view's)."""
  if fault.enabled == 0 or wp.atomic_cas(fault.data, 0, wp.int64(0), wp.int64(1)) != wp.int64(0):
    return
  fault.data[1] = fault.serial[0]
  fault.data[2] = wp.int64(fault.stage)
  fault.data[3] = wp.int64(kind)
  fault.data[4] = wp.int64(world)
  fault.data[5] = position
  fault.data[6] = wp.int64(sample)
  fault.data[7] = wp.int64(producer)
  fault.data[8] = window
  fault.data[9] = requested
  fault.data[10] = capacity
  fault.ready[0] = 1


@wp.func
def latch_queue_fault(
  fault: QueueFault, kind: int, world: int, root: int, producer: int, window: wp.int64,
  requested: wp.int64, capacity: wp.int64,
):
  """Record the first out-of-contract write or invalid link before any address is used."""
  spp2 = wp.max(fault.spp2, 1)
  pixel = root // spp2
  if fault.rays_in_chunk > 0:
    pixel = pixel % fault.rays_in_chunk
  _latch_fault(fault, kind, world, wp.int64(fault.pixel_offset + pixel), root % spp2 + fault.sample_start,
               producer, window, requested, capacity)


@wp.func
def latch_shadow_fault(
  fault: QueueFault, kind: int, world: int, ray: wp.int64, scan: int, cursor: int, instance: int,
  value: wp.int64, limit: wp.int64,
):
  """Record the first fault of a shadow ray's transmittance: its own ray number, the scan of its
  trees (0: the first), the last instance consumed, the original instance and the offending value
  with its bound (or, for a non-finite value, its float bits and component)."""
  _latch_fault(fault, kind, world, ray, scan, instance, wp.int64(cursor), value, limit)


class SoftwareQueueFault:
  """Own a fault buffer for the renderer's lifetime, including all its recorded graphs."""

  def __init__(self, device: wp.Device) -> None:
    """Allocate a sticky first-fault record and a pinned publication flag on CUDA."""
    self._host_flag = wp.zeros(1, dtype=wp.int32, device="cpu", pinned=device.is_cuda)
    self._flag = (
      wp.array(ptr=self._host_flag.ptr, dtype=wp.int32, shape=(1,), device=device)
      if device.is_cuda else self._host_flag
    )
    self._data = wp.zeros(11, dtype=wp.int64, device=device)
    self._serial = wp.zeros(1, dtype=wp.int64, device=device)

  def view(self, stage: int, *, offset: int = 0, nray: int = 0, spp2: int = 1, sample_start: int = 0) -> QueueFault:
    """Bind a stage and logical sample coordinates to the shared first-fault record."""
    out = QueueFault()
    out.data, out.ready, out.serial = self._data, self._flag, self._serial
    out.enabled, out.stage = 1, stage
    out.pixel_offset, out.rays_in_chunk, out.spp2, out.sample_start = offset, nray, spp2, sample_start
    return out

  def error(self) -> RuntimeError | None:
    """Check after the caller's normal output wait; download details only when a fault exists."""
    if int(self._host_flag.numpy()[0]) == 0:
      return None
    _, serial, stage, kind, world, pixel, sample, producer, start, requested, capacity = self._data.numpy().tolist()
    if kind in _SHADOW_KINDS:
      detail = (
        f"component {capacity}, bits 0x{requested & 0xFFFFFFFF:08x}" if kind in _SHADOW_BITS
        else f"value {requested}, limit {capacity}"
      )
      return RuntimeError(
        f"Software frame {serial} discarded: {_STAGES[stage]} shadow transmittance, {_SHADOW_KINDS[kind]}, "
        f"world {world}, ray {pixel}, scan {sample}, cursor {start}, instance {producer}, {detail}"
      )
    return RuntimeError(
      f"Software frame {serial} discarded: {_STAGES[stage]} {_KINDS[kind]} queue, world {world}, pixel {pixel}, "
      f"sample {sample}, producer {producer}, window {start}, requested {requested}, capacity {capacity}"
    )
