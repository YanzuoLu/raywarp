"""The ray kind fields of the wavefront queues (`wf_common.kind_flags`, `wf_common.flags_kind`): a
layer ray's kind reaches the closest-batch ray it is traced as, which passes the instances of that
kind (`rays.ray_skip`). The fields hold indices, which share bits (the diffuse and transmission
indices include the camera's bit): every kind reads back as itself, none other as the camera's."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp import RayVisibility
from raywarp.core.kernels import wf_common
from raywarp.core.kernels.abi import rays

# The device the kernel runs on (a module global: a GPU run of these checks sets it).
DEVICE = "cpu"
# A raw query, then every kind (an IntFlag iterates its single bits).
KINDS = [0, *(int(k) for k in RayVisibility)]


@wp.kernel
def _trace_flags(
  kinds: wp.array[int],
  layer_out: wp.array[int],
  cl_out: wp.array[int],
  kind_out: wp.array[int],
  skip_out: wp.array[int],
  back_out: wp.array[int],
):
  """A layer ray of each kind (`_push_layer_ray`), its closest-batch ray's flags and how the
  software traversal reads them (`sw_trace_closest_batch`)."""
  i = wp.tid()
  layer = wf_common.kind_flags(kinds[i], wp.static(wf_common.LAYER_KIND_SHIFT)) | wp.static(wf_common.LAYER_FLAG_WRITE_OBS)
  kind = wf_common.flags_kind(layer, wp.static(wf_common.LAYER_KIND_SHIFT))
  cl = wf_common.kind_flags(kind, wp.static(wf_common.CL_KIND_SHIFT)) | wp.static(wf_common.CL_FLAG_UNCULLED)
  layer_out[i] = layer
  cl_out[i] = cl
  kind_out[i] = wf_common.flags_kind(cl, wp.static(wf_common.CL_KIND_SHIFT))
  skip_out[i] = rays.ray_skip(kind_out[i])
  back_out[i] = rays.ray_kind(skip_out[i])


def test_every_kind_reaches_the_closest_batch_as_itself():
  n = len(KINDS)
  out = [wp.zeros(n, dtype=int, device=DEVICE) for _ in range(5)]
  wp.launch(_trace_flags, dim=n, inputs=[wp.array(KINDS, dtype=int, device=DEVICE)], outputs=out, device=DEVICE)
  layer, cl, kind, skip, back = (a.numpy() for a in out)
  np.testing.assert_array_equal(kind, KINDS)
  np.testing.assert_array_equal(back, KINDS)
  want = [
    0,
    rays.CAMERA_RAY,
    rays.SHADOW_RAY,
    rays.DIFFUSE_RAY,
    rays.GLOSSY_RAY,
    rays.TRANSMISSION_RAY,
    rays.VOLUME_SCATTER_RAY,
  ]
  np.testing.assert_array_equal(skip, want)
  # The flags fit their 8 bits above the world index.
  assert layer.max() < 1 << (32 - wf_common.FLAG_SHIFT) and cl.max() < 1 << (32 - wf_common.FLAG_SHIFT)
  # The named closest-batch kinds are these fields; diffuse and transmission share the camera's bit.
  fields = dict(zip(KINDS, cl & ~wf_common.CL_FLAG_UNCULLED, strict=True))
  assert fields[RayVisibility.CAMERA] == wf_common.CL_FLAG_CAMERA
  assert fields[RayVisibility.SHADOW] == wf_common.CL_FLAG_SHADOW
  assert fields[RayVisibility.DIFFUSE] == wf_common.CL_FLAG_DIFFUSE
  assert fields[RayVisibility.GLOSSY] == wf_common.CL_FLAG_GLOSSY
  for k in (RayVisibility.DIFFUSE, RayVisibility.TRANSMISSION):
    assert fields[k] & wf_common.CL_FLAG_CAMERA
