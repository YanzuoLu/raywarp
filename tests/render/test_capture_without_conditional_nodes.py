"""Frames captured without conditional graph nodes (a driver older than CUDA 12.4:
`DeviceCaps.conditional_graphs` False) record the periodic BVH rebuild (`trace.accel.lbvh`) as
eager frames enqueue it: each kernel reads the cadence's gate, and the tree is written on the
gate's frames only.

The gate's semantics run on every device (the launches a replay enqueues, launched directly); the
captures need a GPU, where the old driver is simulated by resolving the device's capabilities
with `wp.is_conditional_graph_supported` reporting False.
"""

from collections.abc import Generator

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.platform import device as device_mod
from raywarp.core.trace.accel import lbvh

_DEVICES = ["cpu", *(["cuda:0"] if wp.is_cuda_available() else [])]
_CUDA = pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graphs need a GPU")


@wp.func_native(
  """
  const wp::BVH bvh = wp::bvh_get(bvh_id);
  const wp::BVHPackedNodeHalf lo = bvh.node_lowers[i];
  const wp::BVHPackedNodeHalf hi = bvh.node_uppers[i];
  words[i * 6 + 0] = (int)lo.i;
  words[i * 6 + 1] = (int)lo.b;
  words[i * 6 + 2] = (int)hi.i;
  words[i * 6 + 3] = bvh.node_parents[i];
  words[i * 6 + 4] = i < bvh.num_items ? bvh.primitive_indices[i] : -1;
  words[i * 6 + 5] = i == 0 ? *bvh.root : 0;
  """
)
def _node_words(bvh_id: wp.uint64, i: int, words: wp.array1d[int]): ...


@wp.kernel
def _dump(bvh_id: wp.uint64, words: wp.array1d[int]):
  """Node i's child / leaf words, its parent, primitive slot i and the root (topology only)."""
  _node_words(bvh_id, wp.tid(), words)


def _topology(bvh: wp.Bvh, n: int) -> np.ndarray:
  """The tree's topology words (`_node_words` of its 2 n - 1 nodes)."""
  words = wp.zeros((2 * n - 1) * 6, dtype=int, device=bvh.device)
  wp.launch(_dump, dim=2 * n - 1, inputs=[bvh.id], outputs=[words], device=bvh.device)
  return words.numpy()


def _grouped_tree(device: str, nworld: int = 3, group: int = 16) -> tuple[wp.Bvh, lbvh.Rebuild, np.ndarray]:
  """A grouped SAH tree of random boxes, its rebuild scratch and the box centres."""
  centres = np.random.default_rng(3).uniform(-2, 2, (nworld * group, 3)).astype(np.float32)
  with wp.ScopedDevice(device):
    groups = wp.array(np.repeat(np.arange(nworld), group).astype(np.int32), dtype=int)
    bvh = wp.Bvh(
      wp.array(centres - 0.1, dtype=wp.vec3), wp.array(centres + 0.1, dtype=wp.vec3), groups=groups, constructor="sah"
    )
    return bvh, lbvh.Rebuild(bvh, nworld, group), centres


@pytest.mark.parametrize("device", _DEVICES)
def test_a_closed_gate_writes_no_tree_buffer(device: str) -> None:
  """The launches a replay without conditional nodes enqueues on a frame without a rebuild (the
  gated kernels and the ungated radix sort, on zeroed and on stale keys) leave every topology
  word of the tree and the group roots unchanged; an open gate then rebuilds as `rebuild_now`."""
  nworld, group = 3, 16
  bvh, rebuild, centres = _grouped_tree(device, nworld, group)
  n = nworld * group
  with wp.ScopedDevice(device):
    lower = wp.array(centres[::-1] - 0.1, dtype=wp.vec3)
    upper = wp.array(centres[::-1] + 0.1, dtype=wp.vec3)
    roots = wp.full(nworld, -7, dtype=int)
    closed, opened = wp.zeros(1, dtype=int), wp.ones(1, dtype=int)
    before = _topology(bvh, n)
    rebuild._launch(closed, lower, upper, roots)  # zeroed keys: no rebuild yet
    np.testing.assert_array_equal(_topology(bvh, n), before)
    assert (roots.numpy() == -7).all()
    rebuild._launch(opened, lower, upper, roots)
    rebuilt, rebuilt_roots = _topology(bvh, n), roots.numpy().copy()
    assert not np.array_equal(rebuilt, before)
    rebuild._launch(closed, upper, lower, roots)  # stale keys of the last rebuild, other boxes
    np.testing.assert_array_equal(_topology(bvh, n), rebuilt)
    np.testing.assert_array_equal(roots.numpy(), rebuilt_roots)
  other, other_rebuild, _ = _grouped_tree(device, nworld, group)
  with wp.ScopedDevice(device):
    other_roots = wp.full(nworld, -7, dtype=int)
    other_rebuild.rebuild_now(lower, upper, other_roots)
    np.testing.assert_array_equal(_topology(other, n), rebuilt)
    np.testing.assert_array_equal(other_roots.numpy(), rebuilt_roots)


@pytest.mark.parametrize("conditional", [False, True])
def test_a_captured_rebuild_uses_capture_if_only_with_conditional_nodes(
  monkeypatch: pytest.MonkeyPatch, conditional: bool
) -> None:
  """Under capture `Rebuild.rebuild` records a `wp.capture_if` body with conditional nodes, and
  without them the gated launches themselves (no host read of the gate)."""
  _, rebuild, centres = _grouped_tree("cpu")
  caps = device_mod.device_caps("cpu")

  class Capturing:
    """`caps` of a CUDA device recording a graph."""

    conditional_graphs = conditional
    parallel_launch = True

    def capturing(self) -> bool:
      return True

  bodies: list[wp.array] = []
  monkeypatch.setattr(lbvh, "device_caps", lambda _: Capturing())
  monkeypatch.setattr(wp, "capture_if", lambda due, *, on_true: bodies.append(due))
  monkeypatch.setattr(lbvh, "host_copy", lambda _: pytest.fail("a captured rebuild read its gate on the host"))
  launched: list[wp.array] = []
  monkeypatch.setattr(rebuild, "_launch", lambda due, *_: launched.append(due))
  with wp.ScopedDevice("cpu"):
    due = wp.ones(1, dtype=int)
    lower = wp.array(centres - 0.1, dtype=wp.vec3)
    rebuild.rebuild(due, lower, lower, wp.zeros(3, dtype=int))
  assert caps.conditional_graphs is False
  assert (bodies, launched) == (([due], []) if conditional else ([], [due]))


@pytest.fixture
def old_driver(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
  """Device capabilities resolved as on a driver without conditional graph nodes."""
  device_mod._resolve.cache_clear()
  monkeypatch.setattr(wp, "is_conditional_graph_supported", lambda: False)
  yield
  device_mod._resolve.cache_clear()


def _mover(nworld: int, **settings: object) -> rw.Renderer[None]:
  """`nworld` worlds of a host scene with one moving sphere (declared per world) on the GPU."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  red = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.1)))
  b.add_instance("box", material=grey, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  for k in range(4):
    b.add_instance("sphere", material=red, size=(0.2, 0, 0), xform=np.c_[np.eye(3), [0.5 * k - 0.75, 0, 0.2]], path=f"m{k}")
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=10.0, radius=0.05, xform=np.c_[np.eye(3), [0, 0, 2.0]]))
  base = rw.RenderSettings.fast().replace(
    **{"performance.traversal": "software", "outputs": rw.Outputs.of("rgb", "depth", "seg")}
  )
  r = rw.Renderer(
    rw.upload(b.build(), device="cuda:0"),
    nworld=nworld,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(32, 24),
    settings=base.replace(**settings),
    per_world=rw.PerWorld(pose=["m*"]),
  )
  pose = np.array([0.0, -3.0, 1.0, np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)], np.float32)
  r.camera_pose.assign(np.tile(pose, (nworld, 1, 1)))
  return r


def _move(r: rw.Renderer[None], frame: int) -> None:
  """The spheres of frame `frame` (drifting, so that rebuilds change the topology)."""
  cols = r.per_world.columns("instance.pos", "m*")
  nworld = r.nworld
  k = np.arange(4, dtype=np.float32)
  pos = np.stack([np.sin(0.7 * frame + k + w) * 0.8 for w in range(nworld)])
  out = np.zeros((nworld, 4, 3), np.float32)
  out[..., 0], out[..., 1], out[..., 2] = pos, np.cos(0.3 * frame + k) * 0.5, 0.2
  cols.assign(out)


@_CUDA
@pytest.mark.usefixtures("old_driver")
@pytest.mark.parametrize("nworld", [1, 2])
@pytest.mark.parametrize("rebuild_every", [1, 2, 3])
def test_replays_without_conditional_nodes_equal_eager_frames(nworld: int, rebuild_every: int) -> None:
  """Frames replayed from a graph recorded without conditional nodes equal eager frames, the
  rebuild gate opening on the same refits."""
  assert not device_mod.device_caps("cuda:0").conditional_graphs
  with wp.ScopedDevice("cuda:0"):
    graphed, eager = (_mover(nworld, **{"performance.rebuild_every": rebuild_every}) for _ in range(2))
    eager._graphs = None  # every frame eager
    for frame in range(10):
      for r in (graphed, eager):
        _move(r, frame)
        r.render()
      wp.synchronize()
      for name in ("rgb", "depth", "seg"):
        np.testing.assert_array_equal(
          getattr(graphed.outputs, name).numpy(), getattr(eager.outputs, name).numpy(), err_msg=f"{name} {frame}"
        )
      gates = [int(r._software.bvh._cadence.frames.numpy()[0]) for r in (graphed, eager)]
      assert gates[0] == gates[1], frame
    assert graphed._graphs is not None and graphed._graphs._graphs
