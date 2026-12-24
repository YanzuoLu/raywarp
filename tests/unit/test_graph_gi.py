"""Node-graph materials in the GI bake (`core/kernels/wf_gi.py`, `core/trace/optix/gi_rays.py`): a
probe, basis or relight ray that hits a root of several live leaves (`Continuation.LOCAL`) gets
their light summed by weight, each leaf shaded with its own normal, emission and shadow rays on the
layer's one trace; a ray that misses gets the sky once; a bake whose rays reach several leaves
traces its later bounces again (`GiRays.retraces_bounces`).

Each check is per leaf and per bounce: the same volume state (`ProbeVolume.state`) restored in a
renderer whose root is one leaf, the rays traced again there, weighted and summed (with a black
leaf's rays, what the rays not on the graph see, making up a total weight other than 1)."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade import gi
from raywarp.core.shade.gi import basis as gi_basis
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.gi.probes import MISS_DISTANCE
from raywarp.core.trace.optix import gi_rays
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op, Shader, Value, enum_value

_A = rw.Material(base_color=(0.8, 0.3, 0.1), specular_weight=0.0, specular_roughness=1.0, name="a")
_B = rw.Material(base_color=(0.1, 0.4, 0.8), specular_weight=0.0, specular_roughness=1.0, name="b")
_WALL = rw.Material(base_color=(0.7, 0.7, 0.7), specular_weight=0.0, specular_roughness=1.0, name="wall")
_GLOW = rw.Material(base_color=(1.0, 1.0, 1.0), specular_roughness=1.0, emission_luminance=100.0, name="glow")
_BLACK = rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, specular_roughness=1.0, name="black")

# A root over leaves a, b and a black one: (graph, weights of a and b, several leaves at the hit).
Root = Callable[[GraphBuilder, Shader, Shader, Shader], Shader]


def _unit(v: tuple[float, float, float]) -> tuple[float, ...]:
  return tuple(float(x) for x in np.asarray(v) / np.linalg.norm(v))


def _zero(g: GraphBuilder) -> Value:
  """A Mix factor 0 the compiler cannot fold (x * 0): both leaves reach the hit, one weighs 0."""
  x = g.node(Op.SEPARATE, [g.node(Op.POSITION, [])], output=0)
  return g.node(Op.MATH, [x, g.const(0.0), g.const(0.0)], sub=enum_value("math.operation", "MULTIPLY"))


_ROOTS: dict[str, tuple[Root, tuple[float, float], bool]] = {
  "mix_end_a": (lambda g, a, b, _: g.mix(g.const(0.0), a, b), (1.0, 0.0), False),
  "mix_end_b": (lambda g, a, b, _: g.mix(g.const(1.0), a, b), (0.0, 1.0), False),
  "mix_mid": (lambda g, a, b, _: g.mix(g.const(0.35), a, b), (0.65, 0.35), True),
  "add": (lambda g, a, b, _: g.add(a, b), (1.0, 1.0), True),
  "zero_weight": (lambda g, a, b, _: g.mix(_zero(g), a, b), (1.0, 0.0), True),
}


def _only_a(g: GraphBuilder, a: Shader, b: Shader, black: Shader) -> Shader:
  return a


def _only_b(g: GraphBuilder, a: Shader, b: Shader, black: Shader) -> Shader:
  return b


def _only_black(g: GraphBuilder, a: Shader, b: Shader, black: Shader) -> Shader:
  return black


def _leaf_roots(weights: tuple[float, float]) -> tuple[Root, ...]:
  """The one-leaf roots the reference sums: a, b, and the black leaf when the weights do not add
  up to 1."""
  return (_only_a, _only_b) if sum(weights) == 1.0 else (_only_a, _only_b, _only_black)


def _scene(root: Root, *, window: bool) -> rw.Scene:
  """A closed 2 x 2 x 2 m room (walls 0.1 m) lit by an emissive ceiling panel and a small sphere
  light, a block on its floor casting shadows; the floor shows `root` over leaves a and b, whose
  normals tilt apart (b also emits), or a black leaf; `window`: a hole in the +y wall under a
  constant sky."""
  b = rw.SceneBuilder()
  a_id, b_id, black_id = b.add_material(_A), b.add_material(_B), b.add_material(_BLACK)
  wall, glow = b.add_material(_WALL), b.add_material(_GLOW)
  floor = b.add_material(rw.Material(name="floor"))
  g = GraphBuilder()
  leaf_a = g.leaf(a_id, {Binding.NORMAL: g.const(_unit((0.4, 0.0, 1.0)))})
  leaf_b = g.leaf(b_id, {Binding.NORMAL: g.const(_unit((-0.3, 0.3, 1.0))), Binding.EMISSION: g.const((0.3, 0.3, 0.3))})
  b.set_material_graph(floor, g.build(root(g, leaf_a, leaf_b, g.leaf(black_id))))
  b.add_instance("box", size=(1.1, 1.1, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor)
  b.add_instance("box", size=(0.2, 0.2, 0.3), xform=np.c_[np.eye(3), [0.3, -0.2, 0.3]], material=wall)
  b.add_instance("box", size=(0.3, 0.3, 0.01), xform=np.c_[np.eye(3), [0.0, 0.0, 1.98]], material=glow)
  boxes = [((-1.1, -1.1, 2.0), (1.1, 1.1, 2.1)), ((-1.1, -1.0, 0.0), (-1.0, 1.0, 2.0)), ((1.0, -1.0, 0.0), (1.1, 1.0, 2.0))]
  boxes += [((-1.1, -1.1, 0.0), (1.1, -1.0, 2.0))]
  if window:
    boxes += [((-1.1, 1.0, 0.0), (-0.4, 1.1, 2.0)), ((0.4, 1.0, 0.0), (1.1, 1.1, 2.0)), ((-0.4, 1.0, 0.0), (0.4, 1.1, 0.8))]
    boxes += [((-0.4, 1.0, 1.6), (0.4, 1.1, 2.0))]
    b.add_environment(rw.scene.EnvironmentLight(intensity=50.0))
  else:
    boxes += [((-1.1, 1.0, 0.0), (1.1, 1.1, 2.0))]
  for lo, hi in boxes:
    lo, hi = np.asarray(lo), np.asarray(hi)
    b.add_instance("box", size=tuple((hi - lo) / 2), xform=np.c_[np.eye(3), (lo + hi) / 2], material=wall)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=30.0, radius=0.05, xform=np.c_[np.eye(3), [-0.4, 0.3, 1.2]]))
  return b.build()


def _renderer(
  root: Root, monkeypatch: pytest.MonkeyPatch, *, window: bool = True, nworld: int = 1, **gi_kw: object
) -> tuple[rw.Renderer[None], dict[str, object]]:
  """A rendered renderer of `_scene(root, window=window)` with GI (no reflection rays: several
  leaves stay at the hit) and what its bakes were given: the probe inputs (`Schedule.bake`), the
  basis bake's (`BasisVolume.bake`) and the relight's (`Relight.bake`). With several worlds,
  world 1's material colors are halved (a relit volume)."""
  captured: dict[str, object] = {}
  probe_bake, basis_bake, relight_bake = gi.Schedule.bake, gi_basis.BasisVolume.bake, gi_relight.Relight.bake

  def probe(self: gi.Schedule, inputs: gi.ProbeInputs) -> None:
    captured["probe"] = inputs
    probe_bake(self, inputs)

  def basis(self: gi_basis.BasisVolume, vol: gi.ProbeVolume, inputs: gi.ProbeInputs, updates: int, **kw: object) -> None:
    captured["basis"] = (self, inputs, kw["trace_fn"], kw["bounce_fn"])
    basis_bake(self, vol, inputs, updates, **kw)  # pyrefly: ignore[bad-argument-type]

  def relight(self: gi_relight.Relight, inputs: gi.ProbeInputs, **kw: object) -> None:
    captured["relight"] = inputs
    relight_bake(self, inputs, **kw)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(gi.Schedule, "bake", probe)
  monkeypatch.setattr(gi_basis.BasisVolume, "bake", basis)
  monkeypatch.setattr(gi_relight.Relight, "bake", relight)
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=64, rays=32, bake_updates=3, update_every=1),
    lighting=rw.settings.Lights(emissive_lights=False),
  ).replace(**{"reflections.enabled": False, **{f"gi.{k}": v for k, v in gi_kw.items()}})
  per_world = rw.PerWorld(material=["base_color"]) if nworld > 1 else None
  r = rw.Renderer(
    rw.upload(_scene(root, window=window), "cpu"),
    nworld=nworld,
    cameras=[rw.CameraSpec(fovy=90.0)],
    resolution=(12, 12),
    settings=settings,
    per_world=per_world,
  )
  r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], np.float32), (nworld, 1, 1)))
  if nworld > 1:
    colors = r.per_world["material.base_color"].numpy()
    colors[1, :, :3] *= 0.5
    r.per_world["material.base_color"].assign(colors)
  r.render()
  return r, captured


# The miss distance as the float32 ray buffers hold it (float32(1e27) < 1e27).
_MISS = float(np.float32(MISS_DISTANCE))


def _probe_rays(vol: gi.ProbeVolume, inputs: gi.ProbeInputs) -> np.ndarray:
  """The probe rays of every group traced again over `vol`'s state: (probe, ray, rgb + distance)."""
  n = min(vol.chunk, vol.ngroup)
  assert n == vol.ngroup
  vol.directions(vol.always)
  vol._trace_chunk(inputs, inputs.lights(), vol.always, 0, n, vol.no_hits)
  ray_radiance, _ = vol.ray_buffers()
  return ray_radiance.numpy()[: n * vol.nprobe].astype(np.float64)


def _weighted(leaves: list[np.ndarray], weights: tuple[float, float]) -> np.ndarray:
  """The light of leaves a and b by weight, and of the black leaf (`_leaf_roots`) by what makes the
  weights add up to 1: the rays that do not hit the graph (the sky, other surfaces) count once."""
  a, b = leaves[:2]
  out = weights[0] * a + weights[1] * b
  return out if len(leaves) == 2 else out + (1.0 - sum(weights)) * leaves[2]


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch: pytest.MonkeyPatch) -> None:
  """Each renderer bakes (the bakes' inputs are captured)."""
  monkeypatch.setattr(bake_cache, "cache_dir", lambda: None)


@pytest.mark.slow  # five scenes, three GI bakes each on the CPU
@pytest.mark.parametrize("name", list(_ROOTS))
def test_probe_rays_of_a_root_are_its_leaves_weighted(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
  root, weights, several = _ROOTS[name]
  r, captured = _renderer(root, monkeypatch)
  with r:
    inputs = captured["probe"]
    assert isinstance(inputs, gi.ProbeInputs) and inputs.retrace is several
    vol = r.debug.gi_volume
    assert vol is not None
    state = vol.state()
    got = _probe_rays(vol, inputs)
  leaves = []
  for only in _leaf_roots(weights):
    rx, cx = _renderer(only, monkeypatch)
    with rx:
      vx = rx.debug.gi_volume
      assert vx is not None and vx.nprobe == len(state["active"])
      vx.restore(state)
      leaves.append(_probe_rays(vx, cx["probe"]))  # pyrefly: ignore[bad-argument-type]
  a = leaves[0]
  miss = a[..., 3] >= _MISS
  lit = ~miss & (np.abs(a[..., :3]).sum(-1) > 0.0)
  assert miss.any() and lit.sum() > 0.25 * a[..., 0].size, (miss.sum(), lit.sum())
  np.testing.assert_allclose(got[..., 3], a[..., 3], rtol=1e-6)
  want = _weighted([x[..., :3] for x in leaves], weights)
  np.testing.assert_allclose(got[..., :3], want, rtol=2e-3, atol=1e-5 * float(want.max()))


def _basis_launch(basis: gi_basis.BasisVolume, vol: gi.ProbeVolume, dirs: wp.array) -> gi_basis.BasisTraceLaunch:
  """A basis trace launch of every probe over `dirs`, outputs zeroed (`BasisVolume.bake`)."""
  dev = vol.device
  q = gi_basis.BasisTraceLaunch()
  q.dirs, q.group_of, q.group_is_unit = dirs, basis.group_of, basis.group_is_unit
  q.nbasis, q.sky_group, q.nray = basis.nbasis, basis.sky_group, vol.rays
  q.spread, q.first, q.nprobe = math.sqrt(4.0 * math.pi / vol.rays), 0, vol.nprobe
  q.gate = vol.always
  q.basis_fixed = wp.zeros((basis.nbasis, vol.nprobe, vol.rays), dtype=wp.vec3, device=dev)
  q.ray_dist = wp.full((vol.nprobe, vol.rays), MISS_DISTANCE, dtype=float, device=dev)
  q.ray_sky = wp.zeros((vol.nprobe, vol.rays), dtype=float, device=dev)
  q.hits = vol._hits(vol.nprobe)
  return q


def _basis_rays(
  r: rw.Renderer[None], captured: dict[str, object], cube: object, scale: float, dirs: wp.array
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """(traced light per group, ray distances, a bounce traced again over basis cubes `cube`) of the
  basis bake `captured` of renderer `r`, along `dirs`."""
  basis, inputs, trace_fn, bounce_fn = captured["basis"]  # pyrefly: ignore[bad-unpacking]
  vol = r.debug.gi_volume
  assert vol is not None and callable(bounce_fn)
  q = _basis_launch(basis, vol, dirs)
  trace_fn(q, inputs, inputs.lights())
  indirect = wp.zeros_like(q.basis_fixed)
  bounce_fn(q, inputs, cube, scale, indirect)
  return q.basis_fixed.numpy().astype(np.float64), q.ray_dist.numpy(), indirect.numpy().astype(np.float64)


@pytest.mark.slow  # three scenes, three GI bakes each on the CPU
@pytest.mark.parametrize("name", ["mix_mid", "add", "zero_weight"])
def test_basis_rays_and_bounces_of_a_root_are_its_leaves_weighted(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """The basis bake's traced light per group and a bounce traced again over the same basis cubes."""
  root, weights, _ = _ROOTS[name]
  # Every scene traces its bounces again (one leaf: the same as lighting its hits).
  monkeypatch.setattr(gi_rays.WavefrontGiRays, "retraces_bounces", property(lambda self: True))
  r0, c0 = _renderer(root, monkeypatch, basis=True)
  with r0:
    basis0 = c0["basis"][0]  # pyrefly: ignore[bad-index]
    vol0 = r0.debug.gi_volume
    assert vol0 is not None
    cube, scale, dirs = basis0.cube.struct, float(vol0.struct.scale), vol0.dirs
    results = [_basis_rays(r0, c0, cube, scale, dirs)]
    for only in _leaf_roots(weights):
      r, captured = _renderer(only, monkeypatch, basis=True)
      with r:
        results.append(_basis_rays(r, captured, cube, scale, dirs))
  fixed, dist, indirect = results[0]
  da = results[1][1]
  miss = da >= _MISS
  assert miss.any() and (~miss).any()
  np.testing.assert_allclose(dist, da, rtol=1e-6)
  want = _weighted([x[0] for x in results[1:]], weights)
  np.testing.assert_allclose(fixed, want, rtol=2e-3, atol=1e-5 * float(want.max()))
  want = _weighted([x[2] for x in results[1:]], weights)
  assert want.max() > 0.0
  np.testing.assert_allclose(indirect, want, rtol=2e-3, atol=1e-5 * float(want.max()))


@pytest.mark.slow  # two scenes, three GI bakes each on the CPU
@pytest.mark.parametrize("name", ["mix_mid", "add"])
def test_relight_rays_of_a_root_are_its_leaves_weighted(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """World 0's relight sums with the volume's irradiance cleared (its direct light and emission:
  several leaves shade from the shared hits per leaf, one leaf on the shared shadow rays)."""
  root, weights, _ = _ROOTS[name]
  sums = []
  for only in (root, *_leaf_roots(weights)):
    r, captured = _renderer(only, monkeypatch, window=False, nworld=2)
    with r:
      vol = r.debug.gi_volume
      assert vol is not None and vol.relight is not None
      inputs = captured["relight"]
      assert isinstance(inputs, gi.ProbeInputs)
      vol.reset_irradiance()
      out = wp.zeros_like(vol.relight.sums)
      vol.relight._trace(inputs, inputs.lights(), vol.relight.always, rows=1, fixed_world=0, out=out[0:1])
      sums.append(out.numpy()[0].astype(np.float64))
  got = sums[0]
  want = _weighted(sums[1:], weights)
  assert want.max() > 0.0
  np.testing.assert_allclose(got, want, rtol=2e-3, atol=1e-5 * float(want.max()))
