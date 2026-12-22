"""A software queue fault remains visible through later frames and graph replay."""

import pytest
import warp as wp

from raywarp.core.kernels.queue_fault import (
  FAULT_SHADOW,
  FAULT_SHADOW_FACTOR,
  STAGE_LAYER,
  STAGE_SHARED_SHADOW,
  QueueFault,
  SoftwareQueueFault,
  begin_queue_frame,
  latch_queue_fault,
  latch_shadow_fault,
)


@wp.kernel(enable_backward=False, module="unique")
def _step(fault: QueueFault, bad: int):
  begin_queue_frame(fault)
  if bad != 0:
    latch_queue_fault(fault, wp.static(FAULT_SHADOW), 1, 3, 3, wp.int64(8), wp.int64(17), wp.int64(16))


@pytest.mark.parametrize("device", ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])])
def test_queue_fault_survives_the_next_good_frame(device: str) -> None:
  fault = SoftwareQueueFault(wp.get_device(device))
  view = fault.view(STAGE_LAYER, offset=32, nray=16, spp2=4)
  wp.launch(_step, 1, inputs=[view, 0], device=device)
  wp.synchronize_device(device)
  assert fault.error() is None

  if wp.get_device(device).is_cuda:
    with wp.ScopedCapture(device=device) as record:
      wp.launch(_step, 1, inputs=[view, 1], device=device)
      wp.launch(_step, 1, inputs=[view, 0], device=device)
    wp.capture_launch(record.graph)
    wp.capture_launch(record.graph)
  else:
    wp.launch(_step, 1, inputs=[view, 1], device=device)
    wp.launch(_step, 1, inputs=[view, 0], device=device)
  wp.synchronize_device(device)

  assert str(fault.error()) == (
    "Software frame 2 discarded: layer shadow queue, world 1, pixel 32, "
    "sample 3, producer 3, window 8, requested 17, capacity 16"
  )


@wp.kernel(enable_backward=False, module="unique")
def _shadow_step(fault: QueueFault):
  latch_shadow_fault(fault, wp.static(FAULT_SHADOW_FACTOR), 2, wp.int64(41), 3, 17, 18, wp.int64(-4194304), wp.int64(1))


def test_queue_and_shadow_records_keep_their_fields() -> None:
  # The queue record's eleven fields are unchanged by the shadow query's record beside it.
  fault = SoftwareQueueFault(wp.get_device("cpu"))
  wp.launch(_step, 1, inputs=[fault.view(STAGE_LAYER, offset=32, nray=16, spp2=4), 1], device="cpu")
  assert fault._data.numpy().tolist() == [1, 1, STAGE_LAYER, FAULT_SHADOW, 1, 32, 3, 3, 8, 17, 16]  # noqa: SLF001

  fault = SoftwareQueueFault(wp.get_device("cpu"))
  wp.launch(_shadow_step, 1, inputs=[fault.view(STAGE_SHARED_SHADOW)], device="cpu")
  record = [1, 0, STAGE_SHARED_SHADOW, FAULT_SHADOW_FACTOR, 2, 41, 3, 18, 17, -4194304, 1]
  assert fault._data.numpy().tolist() == record  # noqa: SLF001
  assert str(fault.error()) == (
    "Software frame 0 discarded: shared batch shadow transmittance, non-finite transmittance factor, "
    "world 2, ray 41, scan 3, cursor 17, instance 18, component 1, bits 0xffc00000"
  )
