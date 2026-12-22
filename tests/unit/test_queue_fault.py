"""A software queue fault remains visible through later frames and graph replay."""

import pytest
import warp as wp

from raywarp.core.kernels.queue_fault import (
  FAULT_SHADOW,
  STAGE_LAYER,
  QueueFault,
  SoftwareQueueFault,
  begin_queue_frame,
  latch_queue_fault,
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
