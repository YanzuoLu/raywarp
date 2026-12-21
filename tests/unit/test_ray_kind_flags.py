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
  layer_out: wp.array2d[int],
  cl_out: wp.array2d[int],
):
  """World w's layer word of a ray of each kind that writes the observation AOVs, and the word of
  the closest-batch ray it is traced as (`_push_layer_ray`)."""
  w, i = wp.tid()
  flags = wf_common.kind_flags(kinds[i], wp.static(wf_common.LAYER_KIND_SHIFT)) | wp.static(wf_common.LAYER_FLAG_WRITE_OBS)
  word = wf_common._pack_wf(worlds[w], flags)
  layer_out[w, i] = word
  read = (word >> wp.static(wf_common.FLAG_SHIFT)) & 0xFF
  kind = wf_common.flags_kind(read, wp.static(wf_common.LAYER_KIND_SHIFT))
  cl = wf_common.kind_flags(kind, wp.static(wf_common.CL_KIND_SHIFT)) | wp.static(wf_common.CL_FLAG_UNCULLED)
  cl_out[w, i] = wf_common._pack_wf(word & wp.static(wf_common.WORLD_MASK), cl)


def test_queue_words_keep_the_world_and_the_kind():
  shape = (len(WORLDS), len(KINDS))
  layer_word, cl_word = (wp.zeros(shape, dtype=int, device=DEVICE) for _ in range(2))
  wp.launch(
    _queue_words,
    dim=shape,
    inputs=[wp.array(WORLDS, dtype=int, device=DEVICE), wp.array(KINDS, dtype=int, device=DEVICE)],
    outputs=[layer_word, cl_word],
    device=DEVICE,
  )
  for words, shift, others in (
    (layer_word.numpy(), wf_common.LAYER_KIND_SHIFT, wf_common.LAYER_FLAG_WRITE_OBS),
    (cl_word.numpy(), wf_common.CL_KIND_SHIFT, wf_common.CL_FLAG_UNCULLED),
  ):
    u = words.astype(np.int64) & 0xFFFFFFFF
    np.testing.assert_array_equal(u & wf_common.WORLD_MASK, np.repeat(np.array(WORLDS)[:, None], len(KINDS), axis=1))
    flags = u >> wf_common.FLAG_SHIFT
    index = (flags >> shift) & wf_common.KIND_MASK
    np.testing.assert_array_equal(index, np.tile([int(k).bit_length() for k in KINDS], (len(WORLDS), 1)))
    assert np.all(flags & others), "the flags beside the kind stay set"
    # Nothing above the kind field: the layer's bits 6 and 7, the batch's 4 to 7, stay zero.
    assert np.all(flags >> (shift + wf_common.KIND_BITS) == 0)
    camera = index == 1
    np.testing.assert_array_equal(camera, np.tile(np.array(KINDS) == RayVisibility.CAMERA, (len(WORLDS), 1)))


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
