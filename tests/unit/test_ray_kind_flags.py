"""The ray kind fields of the wavefront queues (`wf_common.kind_flags`, `wf_common.flags_kind`): a
layer ray's kind reaches the closest-batch ray it is traced as, which passes the instances of that
kind (`rays.ray_skip`). The fields hold indices, which share bits (the diffuse and transmission
indices include the camera's bit): every kind reads back as itself, none other as the camera's,
next to the world index and the other flags. A layer's continuation gets its kind from the event
(`layer.continuation_kind`)."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp import RayVisibility
from raywarp.core.kernels import layer, wf_common
from raywarp.core.kernels.abi import rays
from raywarp.core.shade.materials import graph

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


# World indices at the low 24 bits' edges.
WORLDS = [0, 1, wf_common.WORLD_MASK]


@wp.kernel
def _queue_words(
  worlds: wp.array[int],
  kinds: wp.array[int],
  layer_out: wp.array3d[int],
  cl_out: wp.array3d[int],
):
  """Cross each layer's low three flags with both closest-batch culling states."""
  w, i, options = wp.tid()
  flags = wf_common.kind_flags(kinds[i], wp.static(wf_common.LAYER_KIND_SHIFT)) | (options & 7)
  word = wf_common._pack_wf(worlds[w], flags)
  layer_out[w, i, options] = word
  read = (word >> wp.static(wf_common.FLAG_SHIFT)) & 0xFF
  kind = wf_common.flags_kind(read, wp.static(wf_common.LAYER_KIND_SHIFT))
  cl = wf_common.kind_flags(kind, wp.static(wf_common.CL_KIND_SHIFT)) | (options >> 3)
  cl_out[w, i, options] = wf_common._pack_wf(word & wp.static(wf_common.WORLD_MASK), cl)


def test_queue_words_keep_the_world_and_the_kind():
  shape = (len(WORLDS), len(KINDS), 16)
  layer_word, cl_word = (wp.zeros(shape, dtype=int, device=DEVICE) for _ in range(2))
  wp.launch(
    _queue_words,
    dim=shape,
    inputs=[wp.array(WORLDS, dtype=int, device=DEVICE), wp.array(KINDS, dtype=int, device=DEVICE)],
    outputs=[layer_word, cl_word],
    device=DEVICE,
  )
  for words, shift, others in (
    (layer_word.numpy(), wf_common.LAYER_KIND_SHIFT, np.arange(16) & 7),
    (cl_word.numpy(), wf_common.CL_KIND_SHIFT, np.arange(16) >> 3),
  ):
    u = words.astype(np.int64) & 0xFFFFFFFF
    np.testing.assert_array_equal(u & wf_common.WORLD_MASK, np.broadcast_to(np.array(WORLDS)[:, None, None], shape))
    flags = u >> wf_common.FLAG_SHIFT
    index = (flags >> shift) & wf_common.KIND_MASK
    expected = np.array([int(k).bit_length() for k in KINDS])
    np.testing.assert_array_equal(index, np.broadcast_to(expected[None, :, None], shape))
    np.testing.assert_array_equal(flags & ((1 << shift) - 1), np.broadcast_to(others, shape))
    assert np.all(flags >> (shift + wf_common.KIND_BITS) == 0)
    camera = index == 1
    np.testing.assert_array_equal(camera, np.broadcast_to((np.array(KINDS) == RayVisibility.CAMERA)[None, :, None], shape))


# A layer of each coverage: a coverage layer (alpha-blended, cut-out, pane), a transmissive one.
EVENTS = [
  # (specular_only, direction, next direction, normal, the continuation's kind; None: the ray's own)
  (False, (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), None),
  (True, (0.0, 0.0, -1.0), (0.0, 0.0, -1.0), (0.0, 0.0, 1.0), RayVisibility.TRANSMISSION),
  (True, (0.6, 0.0, -0.8), (0.4, 0.0, -0.9165), (0.0, 0.0, 1.0), RayVisibility.TRANSMISSION),
  (True, (0.8, 0.0, 0.6), (0.8, 0.0, -0.6), (0.0, 0.0, 1.0), RayVisibility.GLOSSY),
]


@wp.kernel
def _continuations(
  specular_only: wp.array[int],
  direction: wp.array[wp.vec3],
  next_direction: wp.array[wp.vec3],
  normal: wp.array[wp.vec3],
  kinds: wp.array[int],
  out: wp.array2d[int],
):
  """The kind of the continuation of a ray of each kind past each event's layer."""
  e, i = wp.tid()
  cover = layer.Coverage()
  cover.specular_only = specular_only[e] != 0
  out[e, i] = layer.continuation_kind(kinds[i], cover, direction[e], next_direction[e], normal[e])


def test_continuations_take_their_kind_from_the_event():
  """Through a coverage layer a ray keeps its kind; a transmissive layer passes transmission,
  straight or refracted, and turns total internal reflection into a glossy ray, whatever the ray
  came as."""
  kinds = KINDS[1:]
  cols = list(zip(*EVENTS, strict=True))
  out = wp.zeros((len(EVENTS), len(kinds)), dtype=int, device=DEVICE)
  wp.launch(
    _continuations,
    dim=out.shape,
    inputs=[
      wp.array([int(c) for c in cols[0]], dtype=int, device=DEVICE),
      *(wp.array(np.array(c, np.float32), dtype=wp.vec3, device=DEVICE) for c in cols[1:4]),
      wp.array(kinds, dtype=int, device=DEVICE),
    ],
    outputs=[out],
    device=DEVICE,
  )
  want = [[k if e[4] is None else int(e[4]) for k in kinds] for e in EVENTS]
  np.testing.assert_array_equal(out.numpy(), want)


@wp.kernel(module="unique")
def _light_path_chain(events: wp.array1d[int], roughness: wp.array1d[float], out: wp.array2d[int]):
  flags = wf_common.kind_flags(wp.static(int(RayVisibility.CAMERA)), wp.static(wf_common.LAYER_KIND_SHIFT))
  direction = wp.vec3(0.0, 0.0, -1.0)
  normal = -direction
  for i in range(events.shape[0]):
    incoming = wf_common.flags_kind(flags, wp.static(wf_common.LAYER_KIND_SHIFT))
    cover = layer.Coverage()
    cover.specular_only = events[i] != 0
    next_dir = wp.where(events[i] == 2, -direction, direction)
    kind = layer.continuation_kind(incoming, cover, direction, next_dir, normal)
    flags = wf_common.layer_kind_flags(flags, cover.specular_only, kind, roughness[i]) | wf_common.kind_flags(
      kind, wp.static(wf_common.LAYER_KIND_SHIFT)
    )
    out[i, 0] = flags
    out[i, 1] = wf_common.layer_ray_kind(flags)
    out[i, 2] = wf_common.kind_flags(kind, wp.static(wf_common.CL_KIND_SHIFT))


def test_coverage_preserves_the_last_interface_for_geometry_and_light_path():
  events = [0, 0, 1, 0, 2, 0, 1, 1, 2]
  roughness = [0.4, 0.0, 0.5, 0.0, 0.0, 0.7, 0.3, 0.0, 0.2]
  c = graph.RAY_CAMERA
  t = graph.RAY_TRANSMISSION
  r = graph.RAY_REFLECTION
  g = graph.RAY_GLOSSY
  s = graph.RAY_SINGULAR
  out = wp.empty((len(events), 3), dtype=int, device=DEVICE)
  wp.launch(
    _light_path_chain,
    dim=1,
    inputs=[wp.array(events, dtype=int, device=DEVICE), wp.array(roughness, dtype=float, device=DEVICE)],
    outputs=[out],
    device=DEVICE,
  )
  np.testing.assert_array_equal(
    out.numpy(),
    [
      (0x08, c, 2),
      (0x08, c, 2),
      (0x2E, t | g, 10),
      (0x2E, t | g, 10),
      (0x20, r | s, 8),
      (0x20, r | s, 8),
      (0x2E, t | g, 10),
      (0x2A, t | s, 10),
      (0x24, r | g, 8),
    ],
  )
