"""The GI bakes' rays in the transport (`dispatch.gi_transport`, `TransportRunner.trace_gi`,
`WavefrontGiRays`): a probe or relight ray is a root of the transport from its first hit, its
light shaded as the probe kernels shade a hit and written to the bake's outputs once its block
ended whole, never to a camera output.

Rays of chosen origins and directions run through the bake's own root entry
(`WavefrontGiRays._trace_roots`) and are checked against closed forms computed here in double
precision: an absorbing sphere of index 1 (its chord's transmittance), a glass sphere (Fresnel at
both interfaces and its one internal reflection), an emitting fog in a closed black room, walls of
coverage 0.49 / 0.5 / 0.51, a ray inside an opaque box; the same rays in other block shapes
(W 1, D 1) bit for bit alike; a path past its guard failing with the bake's target named and
nothing written; the bake itself (probes, relight, basis) on such scenes finite and equal to its
retraced outputs."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import MAXVAL
from raywarp.core.kernels import transport
from raywarp.core.kernels.wf_common import CL_FLAG_UNCULLED, ClosestBatch, VisBuffer, _pack_wf
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.shade import gi
from raywarp.core.shade.gi import basis as gi_basis
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.probes import MISS_DISTANCE
from raywarp.core.trace.optix import dispatch, gi_rays, transport_run
from raywarp.core.trace.optix.dispatch import build_wavefront_structs

DEVICE = "cpu"
MISS = float(np.float32(MISS_DISTANCE))
IOR = 1.5
RADIUS = 0.5
_GI = rw.settings.GI(enabled=True, spacing=0.75, max_probes=64, rays=32, bake_updates=1, update_every=1)
pytestmark = pytest.mark.slow  # every test bakes a GI volume (its probe kernels and the transport's) on the CPU


@pytest.fixture(autouse=True)
def _no_disk_cache(monkeypatch: pytest.MonkeyPatch) -> None:
  """Each renderer bakes."""
  monkeypatch.setattr(bake_cache, "cache_dir", lambda: None)


def _settings(**over: object) -> rw.RenderSettings:
  return rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    gi=_GI,
    lighting=rw.settings.Lights(camera_light=False, emissive_lights=False),
  ).replace(**{"reflections.enabled": False, **over})


def _renderer(scene: rw.Scene, settings: rw.RenderSettings | None = None) -> rw.Renderer:
  r = rw.Renderer(
    rw.upload(scene, DEVICE), nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings or _settings()
  )
  r.camera_pose.assign(np.array([[(0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0)]], np.float32))
  r.render()
  return r


def _sphere(material: rw.Material, *, sky: bool = True, center: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> rw.Scene:
  """A sphere of RADIUS showing `material` under a constant sky (`sky`)."""
  b = rw.SceneBuilder()
  m = b.add_material(material)
  b.add_instance("sphere", size=(RADIUS, RADIUS, RADIUS), material=m, xform=np.c_[np.eye(3), center], path="/sphere")
  if sky:
    b.add_environment(rw.scene.EnvironmentLight(intensity=2.0))
  return b.build()


_GLASS = rw.Material(transmission_weight=1.0, specular_ior=IOR, specular_roughness=0.0, name="glass")
SIGMA = np.array([0.4, 1.1, 2.3])


def _absorber() -> rw.Material:
  """Index 1, sigma_a SIGMA per metre (OpenPBR: color exp(-sigma_a depth) at depth 1)."""
  return rw.Material(
    transmission_weight=1.0,
    transmission_color=tuple(float(c) for c in np.exp(-SIGMA)),
    specular_ior=1.0,
    specular_roughness=0.0,
    extras=rw.scene.OpenPbrExtras(transmission_depth=1.0),
    name="absorber",
  )


def _gi_rays(r: rw.Renderer, origins: np.ndarray, dirs: np.ndarray, *, spread: float = 0.05) -> dict[str, np.ndarray]:
  """Probe rays from `origins` along `dirs` (unit) through the bake's root entry and the transport,
  each written to its own unit: light, fixed light, wall and sky (float64)."""
  ctx, frame = r.context(), r._frame()  # noqa: SLF001 (the bake's frame)
  wf = r._backend.wavefront_renderer(ctx, frame)  # noqa: SLF001
  rays = wf.gi_tracer(ctx, frame)
  assert rays._transport and rays.retraces_bounces  # noqa: SLF001
  geo, mats, lit, cams, env, out = build_wavefront_structs(ctx, frame, wf.scene)
  n = len(origins)
  first = ClosestBatch()
  first.ray0 = wp.array([(*o, MAXVAL) for o in origins], dtype=wp.vec4, device=DEVICE)
  first.direction = wp.array(dirs, dtype=wp.vec3, device=DEVICE)
  first.meta = wp.array([(_pack_wf(0, CL_FLAG_UNCULLED), -1)] * n, dtype=wp.vec2i, device=DEVICE)
  first.count = wp.zeros(1, dtype=wp.int32, device=DEVICE)
  first.capacity = n
  first.vis = VisBuffer()
  first.vis.data = wp.zeros(n, dtype=wp.vec4ui, device=DEVICE)
  runner = wf.transport_runner()
  roots = runner.gi_roots(
    first, wp.array([(7, 3 * u, 0) for u in range(n)], dtype=wp.vec3i, device=DEVICE), spread, env.gi.cube
  )
  roots.record = 1
  roots.total = wp.full(n, wp.vec3(-1.0), dtype=wp.vec3, device=DEVICE)
  roots.fixed = wp.full(n, wp.vec3(-1.0), dtype=wp.vec3, device=DEVICE)
  roots.dist = wp.full(n, -1.0, dtype=wp.float32, device=DEVICE)
  roots.sky = wp.full(n, -1.0, dtype=wp.float32, device=DEVICE)
  roots.weight = wp.zeros(n, dtype=wp.vec3, device=DEVICE)
  roots.at = wp.zeros(n, dtype=wp.float32, device=DEVICE)
  roots.normals = wp.zeros(n, dtype=wp.vec2ui, device=DEVICE)
  try:
    rays._trace_roots(frame, (geo, mats, lit, cams, env, out), rays._gi_chunk(), transport.GOAL_PROBE, roots, n)  # noqa: SLF001
  finally:
    runner.end_frame()
  return {
    "total": roots.total.numpy().astype(np.float64),
    "fixed": roots.fixed.numpy().astype(np.float64),
    "dist": roots.dist.numpy().astype(np.float64),
    "sky": roots.sky.numpy().astype(np.float64),
    "at": roots.at.numpy().astype(np.float64),
  }


def _fresnel(cos_i: np.ndarray, n1: float, n2: float) -> np.ndarray:
  """Unpolarized dielectric Fresnel reflectance (1 past the critical angle)."""
  c = np.clip(np.abs(cos_i), 0.0, 1.0)
  sin_t2 = (n1 / n2) ** 2 * (1.0 - c * c)
  out = np.ones_like(c)
  ok = sin_t2 < 1.0
  cos_t = np.sqrt(1.0 - sin_t2[ok])
  rs = (n1 * c[ok] - n2 * cos_t) / (n1 * c[ok] + n2 * cos_t)
  rp = (n2 * c[ok] - n1 * cos_t) / (n2 * c[ok] + n1 * cos_t)
  out[ok] = 0.5 * (rs * rs + rp * rp)
  return out


def _hits(
  origins: np.ndarray, dirs: np.ndarray, center: np.ndarray, radius: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  """(near, far, hit) along each ray of the sphere (far only for an origin inside)."""
  oc = origins - center
  b = np.sum(dirs * oc, -1)
  c = np.sum(oc * oc, -1) - radius * radius
  disc = b * b - c
  root = np.sqrt(np.maximum(disc, 0.0))
  near, far = -b - root, -b + root
  return near, far, (disc > 0.0) & (far > 0.0)


def _fan(origin: tuple[float, float, float], targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  o = np.broadcast_to(np.asarray(origin, np.float64), targets.shape).copy()
  d = targets - o
  return o, d / np.linalg.norm(d, axis=-1, keepdims=True)


def _miss_light(r: rw.Renderer) -> np.ndarray:
  """The light of a ray that meets nothing: the ambient light and the sky, once."""
  got = _gi_rays(r, np.array([[0.0, 0.0, 3.0]]), np.array([[0.0, 0.0, 1.0]]))
  assert got["dist"][0] == MISS and got["sky"][0] == 1.0
  np.testing.assert_array_equal(got["total"][0], got["fixed"][0])
  return got["total"][0]


def _close(got: np.ndarray, want: np.ndarray, rtol: float = 2e-5) -> None:
  np.testing.assert_allclose(got, want, rtol=rtol, atol=1e-5 * max(1.0, float(np.abs(want).max())))


def _cosine(o: np.ndarray, d: np.ndarray, center: np.ndarray, radius: float) -> np.ndarray:
  """The cosine between each ray and the sphere's normal where the ray first crosses it (1 for a
  miss)."""
  near, far, hit = _hits(o, d, center, radius)
  point = o + d * np.where(near >= 0.0, near, far)[:, None]
  return np.where(hit, np.abs(np.sum(d * (point - center), -1)) / radius, 1.0)


# A surface's continuation leaves it from a point offset along its normal (`rays.ray_offset`,
# 1e-4 m), so an oblique ray's chord through a sphere is off by about 2 b 1e-4 sin / sqrt(R^2 -
# b^2) (b its distance to the centre, sin = b / R): a ray crossing a sphere at a cosine from STEEP
# on (b <= 0.1 R) is held to the stable tolerance, any other to OBLIQUE_RTOL.
STEEP = 0.995
OBLIQUE_RTOL = 1e-2


def _close_by_incidence(got: np.ndarray, want: np.ndarray, cosine: np.ndarray, *, steep_rays: int = 2) -> None:
  steep = cosine >= STEEP
  assert steep.sum() >= steep_rays
  _close(got[steep], want[steep])
  _close(got, want, rtol=OBLIQUE_RTOL)


def test_an_absorbing_sphere_keeps_the_sky_by_its_chord():
  """Index 1: no interface, no wall; outside, through or from the centre a ray keeps the sky's
  light and its sky share times exp(-sigma chord)."""
  with _renderer(_sphere(_absorber())) as r:
    m = _miss_light(r)
    xs = np.linspace(-0.62, 0.62, 13)
    o, d = _fan((0.0, 0.0, 3.0), np.stack([xs, 0.2 * xs, np.zeros_like(xs)], -1))
    o = np.r_[o, np.zeros((6, 3))]
    d = np.r_[d, np.eye(3), -np.eye(3)]
    got = _gi_rays(r, o, d)
  near, far, hit = _hits(o, d, np.zeros(3), RADIUS)
  chord = np.where(hit, far - np.maximum(near, 0.0), 0.0)
  keep = np.exp(-SIGMA[None, :] * chord[:, None])
  cosine = _cosine(o, d, np.zeros(3), RADIUS)
  assert hit.sum() >= 12 and (~hit).sum() >= 2
  _close_by_incidence(got["total"], keep * m, cosine)
  _close_by_incidence(got["fixed"], keep * m, cosine)
  _close_by_incidence(got["sky"], keep.mean(-1), cosine)
  assert (got["dist"] == MISS).all()


def test_a_glass_sphere_refracts_through_its_two_interfaces():
  """Index 1.5, reflections off: the transmitted path keeps T^2 = (1 - F)^2 (the same angle at
  both interfaces) as sky, its one internal reflection T F T more light, not sky; the wall is the
  entry. From the centre: T (1 + F0) light, T sky, the wall at the radius."""
  with _renderer(_sphere(_GLASS)) as r:
    m = _miss_light(r)
    xs = np.linspace(-0.6, 0.6, 15)
    o, d = _fan((0.0, 0.0, 3.0), np.stack([xs, -0.3 * xs, np.zeros_like(xs)], -1))
    o = np.r_[o, np.zeros((2, 3))]
    d = np.r_[d, [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]]
    got = _gi_rays(r, o, d)
  near, far, hit = _hits(o, d, np.zeros(3), RADIUS)
  inside = near < 0.0
  point = o + d * np.where(inside, far, near)[:, None]
  cos_i = -np.sum(d * point / RADIUS, -1)
  f = _fresnel(cos_i, 1.0, IOR)
  t = 1.0 - f
  light = np.where(hit, np.where(inside, t * (1.0 + f), t * t * (1.0 + f)), 1.0)
  sky = np.where(hit, np.where(inside, t, t * t), 1.0)
  wall = np.where(hit, np.where(inside, far, near), MISS)
  assert (hit & ~inside).sum() >= 10 and inside.sum() == 2 and (~hit).sum() >= 2
  cosine = _cosine(o, d, np.zeros(3), RADIUS)
  _close_by_incidence(got["total"], light[:, None] * m[None, :], cosine)
  _close_by_incidence(got["sky"], sky, cosine)
  np.testing.assert_allclose(got["dist"], wall, rtol=1e-5)
  assert (got["at"] == -1.0).all()


def _room(fog: rw.Medium | None, *, glass: bool = False) -> rw.Scene:
  """A closed black room [-2, 2]^3 (walls 0.1 m), `fog` the world's medium; `glass`: a glass
  sphere at (1.5, 1.5, 1.5) (a shell: the transport)."""
  b = rw.SceneBuilder()
  black = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), specular_weight=0.0, name="black"))
  for axis in range(3):
    for side in (-1.0, 1.0):
      size = [2.1, 2.1, 2.1]
      size[axis] = 0.05
      pos = [0.0, 0.0, 0.0]
      pos[axis] = side * 2.05
      b.add_instance("box", size=tuple(size), material=black, xform=np.c_[np.eye(3), pos])
  if glass:
    g = b.add_material(_GLASS)
    b.add_instance("sphere", size=(0.2, 0.2, 0.2), material=g, xform=np.c_[np.eye(3), [1.5, 1.5, 1.5]])
  if fog is not None:
    b.set_world_medium(fog)
  return b.build()


def test_an_emitting_fog_adds_its_light_up_to_the_wall():
  """A world medium of sigma_a = ln 2 / 2 per metre emitting j: 2 m to a black wall keep half and
  add j (1 - 1/2) / sigma_a; any length d adds j (1 - exp(-sigma d)) / sigma. The walls are the
  walls, no sky."""
  sigma = math.log(2.0) / 2.0
  j = np.array([0.3, 0.2, 0.1])
  with _renderer(_room(rw.Medium(sigma_a=(sigma,) * 3, emission=tuple(j)))) as r:
    d = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [0.6, 0.8, 0.0], [0.48, -0.6, 0.64]])
    got = _gi_rays(r, np.zeros((len(d), 3)), d)
  wall = 2.0 / np.max(np.abs(d), -1)
  _close(got["total"], j[None, :] * (1.0 - np.exp(-sigma * wall))[:, None] / sigma)
  np.testing.assert_allclose(got["total"][0], j * 0.5 / sigma, rtol=2e-5)
  np.testing.assert_allclose(got["dist"], wall, rtol=1e-5)
  assert (got["sky"] == 0.0).all()


def _veils() -> rw.Scene:
  """Three veils at z = 1 of coverage 0.49, 0.5 and 0.51 (BLEND) at x = -1, 0, 1 before an
  opaque wall at z = 2, a glass sphere out of the way (the transport)."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), name="wall"))
  b.add_instance("box", size=(3.0, 1.0, 0.05), material=wall, xform=np.c_[np.eye(3), [0.0, 0.0, 2.05]])
  for x, a in ((-1.0, 0.49), (0.0, 0.5), (1.0, 0.51)):
    veil = b.add_material(
      rw.Material(base_color=(0.6, 0.6, 0.6), geometry_opacity=a, ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND))
    )
    b.add_instance("box", size=(0.4, 0.4, 0.005), material=veil, xform=np.c_[np.eye(3), [x, 0.0, 1.0]])
  g = b.add_material(_GLASS)
  b.add_instance("sphere", size=(0.2, 0.2, 0.2), material=g, xform=np.c_[np.eye(3), [0.0, 3.0, 0.0]])
  return b.build()


def test_a_wall_is_the_first_surface_covering_half_the_ray():
  """Coverage 0.49 lets the wall be found behind it; 0.5 and 0.51 are the wall."""
  with _renderer(_veils()) as r:
    o = np.array([[-1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    got = _gi_rays(r, o, np.tile([0.0, 0.0, 1.0], (3, 1)))
  np.testing.assert_allclose(got["dist"], [2.0, 1.0 - 0.005, 1.0 - 0.005], rtol=1e-5)


def test_a_ray_inside_an_opaque_solid_is_its_back_face_alone():
  """From inside a box every first wall is a fully covering back face: no light, no sky, the wall
  BACKFACE_DISTANCE times its distance; from outside the box the same rays see its front."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), name="grey"))
  b.add_instance("box", size=(0.5, 0.5, 0.5), material=grey)
  g = b.add_material(_GLASS)
  b.add_instance("sphere", size=(0.2, 0.2, 0.2), material=g, xform=np.c_[np.eye(3), [0.0, 3.0, 0.0]])
  b.add_environment(rw.scene.EnvironmentLight(intensity=2.0))
  with _renderer(b.build()) as r:
    d = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.6, 0.0, 0.8]])
    inside = _gi_rays(r, np.zeros((3, 3)), d)
    outside = _gi_rays(r, -2.0 * d, d)
  wall = 0.5 / np.max(np.abs(d), -1)
  np.testing.assert_allclose(inside["dist"], gi_kernels.BACKFACE_DISTANCE * wall, rtol=1e-5)
  assert (inside["total"] == 0.0).all() and (inside["fixed"] == 0.0).all() and (inside["sky"] == 0.0).all()
  np.testing.assert_allclose(outside["dist"], 2.0 - wall, rtol=1e-5)
  assert (outside["total"] > 0.0).all() and (outside["sky"] == 0.0).all()


def _lit_glass() -> rw.Scene:
  """A glass sphere on a grey floor lit by two sphere lights and a sky."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), name="grey"))
  b.add_instance("box", size=(3.0, 3.0, 0.05), material=grey, xform=np.c_[np.eye(3), [0.0, 0.0, -RADIUS - 0.05]])
  g = b.add_material(_GLASS)
  b.add_instance("sphere", size=(RADIUS,) * 3, material=g)
  for pos in ((1.0, 0.5, 2.0), (-1.5, -0.5, 1.5)):
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0, radius=0.05, xform=np.c_[np.eye(3), pos]))
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
  return b.build()


def _lit_rays() -> tuple[np.ndarray, np.ndarray]:
  rng = np.random.default_rng(3)
  d = rng.normal(size=(96, 3))
  d /= np.linalg.norm(d, axis=-1, keepdims=True)
  o = np.tile([0.3, -1.2, 0.4], (96, 1))
  return o, d


def test_other_block_shapes_give_the_same_bits(monkeypatch: pytest.MonkeyPatch):
  """One shadow slot a window and one pending parent (blocks run again deeper) give the light,
  walls and skies of the default shapes bit for bit."""
  o, d = _lit_rays()
  with _renderer(_lit_glass()) as r:
    want = _gi_rays(r, o, d)
    assert (want["total"] > 0.0).all() and np.isfinite(want["total"]).all()
    ctx, frame = r.context(), r._frame()  # noqa: SLF001
    wf = r._backend.wavefront_renderer(ctx, frame)  # noqa: SLF001
    wf.transport.release()
    wf.transport = None
    monkeypatch.setattr(transport, "SHADOW_WINDOW", 1)
    monkeypatch.setattr(transport, "BRANCH_DEPTH", 1)
    got = _gi_rays(r, o, d)
    assert wf.transport.shapes[0].width == 1 and wf.transport.shapes[0].depth == 1
  for name in want:
    np.testing.assert_array_equal(got[name], want[name], err_msg=name)


def test_a_path_past_its_guard_fails_naming_the_bake_and_writes_nothing(monkeypatch: pytest.MonkeyPatch):
  """From the glass sphere's centre the internal reflection meets a second boundary: with a guard
  of one event the block fails, the error names the probe ray, and no unit of it is written."""
  with _renderer(_sphere(_GLASS)) as r:
    monkeypatch.setattr(transport_run, "_guards", lambda ctx: (1, 65536))
    with pytest.raises(transport_run.TransportError) as raised:
      _gi_rays(r, np.zeros((2, 3)), np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    err = raised.value
    assert err.target == "probe" and err.name == "path_events" and err.world == 0
    assert err.pixel in (0, 1) and "probe ray" in str(err)
    with pytest.raises(transport_run.TransportError):
      r.poll_transport()


def test_the_bakes_run_in_the_transport_and_leave_the_camera_outputs(monkeypatch: pytest.MonkeyPatch):
  """The probe, basis and relight bakes of a glass scene trace their rays in the transport
  (finite, the bounces traced again); a probe batch written by the transport leaves every camera
  output's bytes as they were."""
  calls: list[int] = []
  trace_gi = transport_run.TransportRunner.trace_gi

  def counted(self: transport_run.TransportRunner, *args: object, **kw: object) -> None:
    calls.append(int(args[5]))  # pyrefly: ignore[bad-argument-type]
    trace_gi(self, *args, **kw)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(transport_run.TransportRunner, "trace_gi", counted)
  settings = _settings(outputs=rw.Outputs.of("hdr", "depth", "direct", "indirect")).replace(**{"gi.basis": True})
  with _renderer(_lit_glass(), settings) as r:
    assert dispatch.gi_transport(r.context()) and dispatch.needs_transport(r.context())
    assert {transport.GOAL_PROBE, transport.GOAL_BASIS} <= set(calls)
    vol = r.debug.gi_volume
    assert vol is not None
    ray_radiance, ray_sky = vol.ray_buffers()
    assert np.isfinite(ray_radiance.numpy()).all() and np.isfinite(ray_sky.numpy()).all()
    before = {k: np.array(getattr(r.outputs, k).numpy(), copy=True) for k in ("hdr", "depth", "direct", "indirect")}
    o, d = _lit_rays()
    _gi_rays(r, o, d)
    for k, v in before.items():
      np.testing.assert_array_equal(getattr(r.outputs, k).numpy(), v, err_msg=k)


def _captured(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
  """What the bakes are given: the probe inputs (`Schedule.bake`) and the basis bake's
  (`BasisVolume.bake`: the volume, its inputs and its trace and bounce functions)."""
  captured: dict[str, object] = {}
  probe_bake, basis_bake = gi.Schedule.bake, gi_basis.BasisVolume.bake

  def probe(self: gi.Schedule, inputs: gi.ProbeInputs) -> None:
    captured["probe"] = inputs
    probe_bake(self, inputs)

  def basis(self: gi_basis.BasisVolume, vol: gi.ProbeVolume, inputs: gi.ProbeInputs, updates: int, **kw: object) -> None:
    captured["basis"] = (self, inputs, kw["trace_fn"], kw["bounce_fn"])
    basis_bake(self, vol, inputs, updates, **kw)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(gi.Schedule, "bake", probe)
  monkeypatch.setattr(gi_basis.BasisVolume, "bake", basis)
  return captured


def _first_rays(r: rw.Renderer, n: int) -> tuple[np.ndarray, np.ndarray]:
  """The origins and directions of the last GI batch's first `n` rays (the bake's own roots
  kernel wrote them: `wf_gi.make_*_roots`), their length -1 where no root."""
  ctx, frame = r.context(), r._frame()  # noqa: SLF001
  gs = r._backend.wavefront_renderer(ctx, frame)._gi_scratch()  # noqa: SLF001
  ray0 = gs.cb_fwd.ray0.numpy()[:n].astype(np.float64)
  return ray0, gs.cb_fwd.direction.numpy()[:n].astype(np.float64)


_AXES = np.array(
  [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1], [0.6, 0.0, 0.8], [0.0, -0.8, 0.6]], np.float64
)


def _six(light: np.ndarray, dirs: np.ndarray) -> np.ndarray:
  """A sample's six sums: each ray's light times its direction's positive part along +x, -x, +y,
  -y, +z and -z."""
  faces = np.concatenate([np.maximum(dirs, 0.0), np.maximum(-dirs, 0.0)], -1)[:, [0, 3, 1, 4, 2, 5]]
  return np.einsum("rf,rc->fc", faces, light)


def _relight(r: rw.Renderer, inputs: gi.ProbeInputs, probes: list[int]) -> np.ndarray:
  """World 0's relight sums of samples `probes` (one cell) along _AXES through the bake's relight
  entry (`WavefrontGiRays.relight_tracer`): (sample, face, rgb)."""
  ctx, frame = r.context(), r._frame()  # noqa: SLF001
  rays = r._backend.wavefront_renderer(ctx, frame).gi_tracer(ctx, frame)  # noqa: SLF001
  q = gi_kernels.RelightLaunch()
  q.dirs = wp.array(_AXES / np.linalg.norm(_AXES, axis=-1, keepdims=True), dtype=wp.vec3, device=DEVICE)
  q.samples = wp.array([probes], dtype=wp.int32, device=DEVICE)
  q.gate = wp.array([1], dtype=int, device=DEVICE)
  q.changed = wp.zeros(1, dtype=wp.int32, device=DEVICE)
  q.fixed_world, q.spread, q.ncell, q.nsample = 0, 0.1, 1, len(probes)
  q.sums = wp.full((1, 1, 6 * len(probes)), wp.vec3(-1.0), dtype=wp.vec3, device=DEVICE)
  q.any_active = q.world_ids = q.dirty_count = wp.empty(0, dtype=wp.int32, device=DEVICE)
  rays.relight_tracer(source=frame, colors=frame.instance_color)(q, inputs, inputs.lights(), 1)
  r.poll_transport()
  return q.sums.numpy()[0, 0].reshape(len(probes), 6, 3).astype(np.float64)


def test_a_relight_sample_sums_its_rays_by_their_directions(monkeypatch: pytest.MonkeyPatch):
  """Component: one world's relight entry (no shared relight in one world) traces each sample's
  rays in the transport and sums their light, exp(-sigma chord) of the sky through the absorbing
  sphere, by each ray's direction into its six faces."""
  captured = _captured(monkeypatch)
  with _renderer(_sphere(_absorber())) as r:
    m = _miss_light(r)
    inputs = captured["probe"]
    assert isinstance(inputs, gi.ProbeInputs)
    vol = r.debug.gi_volume
    assert vol is not None
    active = np.flatnonzero(vol.struct.active.numpy())[:2].tolist()
    got = _relight(r, inputs, active)
    ray0, dirs = _first_rays(r, len(active) * len(_AXES))
  for s in range(len(active)):
    o, d = ray0[s * len(_AXES) : (s + 1) * len(_AXES), :3], dirs[s * len(_AXES) : (s + 1) * len(_AXES)]
    near, far, hit = _hits(o, d, np.zeros(3), RADIUS)
    chord = np.where(hit, far - np.maximum(near, 0.0), 0.0)
    light = np.exp(-SIGMA[None, :] * chord[:, None]) * m[None, :]
    rtol = 2e-5 if (_cosine(o, d, np.zeros(3), RADIUS) >= STEEP).all() else OBLIQUE_RTOL
    _close(got[s], _six(light, d), rtol=rtol)


def test_a_relight_slot_of_lights_takes_no_emission(monkeypatch: pytest.MonkeyPatch):
  """The emitting fog's light is the constant slot's (`ProbeInputs.glow`): a slot of lights or
  the sky (glow off) sums none of it."""
  captured = _captured(monkeypatch)
  sigma = math.log(2.0) / 2.0
  j = np.array([0.3, 0.2, 0.1])
  with _renderer(_room(rw.Medium(sigma_a=(sigma,) * 3, emission=tuple(j)))) as r:
    inputs = captured["probe"]
    assert isinstance(inputs, gi.ProbeInputs)
    vol = r.debug.gi_volume
    assert vol is not None
    active = np.flatnonzero(vol.struct.active.numpy()).tolist()
    lit = _relight(r, inputs, active)
    ray0, dirs = _first_rays(r, len(active) * len(_AXES))
    dark = _relight(r, inputs._replace(glow=False), active)
  n = len(_AXES)
  inside = [s for s in range(len(active)) if (np.abs(ray0[s * n, :3]) < 1.9).all() and (ray0[s * n : (s + 1) * n, 3] > 0).all()]
  assert inside
  for s in inside:
    o, d = ray0[s * n : (s + 1) * n, :3], dirs[s * n : (s + 1) * n]
    wall = np.min(np.where(d != 0.0, (2.0 - np.sign(d) * o) / np.abs(np.where(d != 0.0, d, 1.0)), np.inf), -1)
    light = j[None, :] * (1.0 - np.exp(-sigma * wall))[:, None] / sigma
    _close(lit[s], _six(light, d))
  assert (dark == 0.0).all()


def test_the_basis_groups_its_sky_and_ambient_light_and_bounces_again(monkeypatch: pytest.MonkeyPatch):
  """The basis bake of the absorbing sphere under a sky without lights (two groups: the sky and
  the ambient light): each ray's groups keep their light times exp(-sigma chord), no wall, its sky
  share, no bounce hit; a bounce traced again finds no diffuse surface (zero)."""
  captured = _captured(monkeypatch)
  with _renderer(_sphere(_absorber()), _settings().replace(**{"gi.basis": True})) as r:
    basis, inputs, trace_fn, bounce_fn = captured["basis"]  # pyrefly: ignore[bad-unpacking]
    assert callable(bounce_fn) and basis.nbasis == 2 and basis.sky_group == 0
    vol = r.debug.gi_volume
    assert vol is not None
    q = gi_basis.BasisTraceLaunch()
    q.dirs, q.group_of, q.group_is_unit = vol.dirs, basis.group_of, basis.group_is_unit
    q.nbasis, q.sky_group, q.nray = basis.nbasis, basis.sky_group, vol.rays
    q.spread, q.first, q.nprobe = math.sqrt(4.0 * math.pi / vol.rays), 0, vol.nprobe
    q.gate = vol.always
    q.basis_fixed = wp.full((basis.nbasis, vol.nprobe, vol.rays), wp.vec3(-1.0), dtype=wp.vec3, device=DEVICE)
    q.ray_dist = wp.full((vol.nprobe, vol.rays), -1.0, dtype=float, device=DEVICE)
    q.ray_sky = wp.full((vol.nprobe, vol.rays), -1.0, dtype=float, device=DEVICE)
    q.hits = vol._hits(vol.nprobe)  # noqa: SLF001
    trace_fn(q, inputs, inputs.lights())
    r.poll_transport()
    ray0, dirs = _first_rays(r, vol.nprobe * vol.rays)
    indirect = wp.full_like(q.basis_fixed, wp.vec3(-1.0))
    bounce_fn(q, inputs, basis.cube.struct, float(vol.struct.scale), indirect)
    r.poll_transport()
    fixed = q.basis_fixed.numpy().astype(np.float64)
    dist, sky, at = q.ray_dist.numpy(), q.ray_sky.numpy(), q.hits.at.numpy()
    active = vol.struct.active.numpy() != 0
  # unit = r nprobe + probe
  o = ray0[:, :3].reshape(vol.rays, vol.nprobe, 3).transpose(1, 0, 2)
  d = dirs.reshape(vol.rays, vol.nprobe, 3).transpose(1, 0, 2)
  near, far, hit = _hits(o.reshape(-1, 3), d.reshape(-1, 3), np.zeros(3), RADIUS)
  chord = np.where(hit, far - np.maximum(near, 0.0), 0.0).reshape(vol.nprobe, vol.rays)
  keep = np.exp(-SIGMA[None, None, :] * chord[..., None])
  misses = active[:, None] & (chord == 0.0)
  assert misses.any() and (active[:, None] & (chord > 0.0)).any()
  sky_light = fixed[0][misses][0]
  ambient = fixed[1][misses][0]
  cosine = _cosine(o.reshape(-1, 3), d.reshape(-1, 3), np.zeros(3), RADIUS).reshape(vol.nprobe, vol.rays)
  rays = np.broadcast_to(active[:, None], chord.shape)
  _close_by_incidence(fixed[0][rays], (keep * sky_light)[rays], cosine[rays], steep_rays=0)
  _close_by_incidence(fixed[1][rays], (keep * ambient)[rays], cosine[rays], steep_rays=0)
  assert (fixed[:, ~active] == 0.0).all() and (dist[~active] == MISS).all()
  assert (dist[active] == MISS).all() and (at == -1.0).all()
  _close_by_incidence(sky[rays], keep.mean(-1)[rays], cosine[rays], steep_rays=0)
  assert (indirect.numpy() == 0.0).all()


def _grey_room(hidden: rw.Material) -> rw.Scene:
  """A closed grey room [-1, 1]^3 lit by a sphere light, a block on its floor, and a closed box in
  a corner around a small sphere showing `hidden` that no probe ray reaches."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5), specular_weight=0.0, specular_roughness=1.0, name="wall"))
  for axis in range(3):
    for side in (-1.0, 1.0):
      size = [1.1, 1.1, 1.1]
      size[axis] = 0.05
      pos = [0.0, 0.0, 0.0]
      pos[axis] = side * 1.05
      b.add_instance("box", size=tuple(size), material=wall, xform=np.c_[np.eye(3), pos])
  b.add_instance("box", size=(0.2, 0.2, 0.3), material=wall, xform=np.c_[np.eye(3), [0.3, -0.2, -0.7]])
  b.add_instance("box", size=(0.15, 0.15, 0.15), material=wall, xform=np.c_[np.eye(3), [-0.8, -0.8, -0.8]])
  h = b.add_material(hidden)
  b.add_instance("sphere", size=(0.05, 0.05, 0.05), material=h, xform=np.c_[np.eye(3), [-0.8, -0.8, -0.8]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=30.0, radius=0.05, xform=np.c_[np.eye(3), [-0.3, 0.3, 0.6]]))
  return b.build()


def _probe_rays(vol: gi.ProbeVolume, inputs: gi.ProbeInputs) -> tuple[np.ndarray, np.ndarray]:
  """Every group's probe rays traced again over `vol`'s state: (probe, ray, rgb + distance) and
  (probe, ray) skies."""
  n = vol.ngroup
  assert n <= vol.chunk
  vol.directions(vol.always)
  vol._trace_chunk(inputs, inputs.lights(), vol.always, 0, n, vol.no_hits)  # noqa: SLF001
  ray_radiance, ray_sky = vol.ray_buffers()
  return ray_radiance.numpy()[: n * vol.nprobe].astype(np.float64), ray_sky.numpy()[: n * vol.nprobe].astype(np.float64)


def _room_rays(
  r: rw.Renderer, captured: dict[str, object], state: dict[str, object], cube: object, scale: float
) -> tuple[np.ndarray, ...]:
  """Renderer `r`'s probe rays (light and wall, sky) and basis rays (each group's light, wall, and
  a bounce traced again over `cube` in `scale`) over volume state `state`."""
  vol = r.debug.gi_volume
  assert vol is not None and vol.nprobe == len(state["active"])  # pyrefly: ignore[bad-argument-type]
  vol.restore(state)
  rad, sky = _probe_rays(vol, captured["probe"])  # pyrefly: ignore[bad-argument-type]
  basis, inputs, trace_fn, bounce_fn = captured["basis"]  # pyrefly: ignore[bad-unpacking]
  q = gi_basis.BasisTraceLaunch()
  q.dirs, q.group_of, q.group_is_unit = vol.dirs, basis.group_of, basis.group_is_unit
  q.nbasis, q.sky_group, q.nray = basis.nbasis, basis.sky_group, vol.rays
  q.spread, q.first, q.nprobe = math.sqrt(4.0 * math.pi / vol.rays), 0, vol.nprobe
  q.gate = vol.always
  q.basis_fixed = wp.zeros((basis.nbasis, vol.nprobe, vol.rays), dtype=wp.vec3, device=DEVICE)
  q.ray_dist = wp.full((vol.nprobe, vol.rays), MISS_DISTANCE, dtype=float, device=DEVICE)
  q.ray_sky = wp.zeros((vol.nprobe, vol.rays), dtype=float, device=DEVICE)
  q.hits = vol._hits(vol.nprobe)  # noqa: SLF001
  trace_fn(q, inputs, inputs.lights())
  indirect = wp.zeros_like(q.basis_fixed)
  bounce_fn(q, inputs, cube, scale, indirect)
  r.poll_transport()
  return rad, sky, q.basis_fixed.numpy().astype(np.float64), q.ray_dist.numpy(), indirect.numpy().astype(np.float64)


def test_an_opaque_room_bakes_in_the_transport_as_through_the_layers(monkeypatch: pytest.MonkeyPatch):
  """A room whose rays meet only opaque surfaces: its probe rays (light, wall, sky) and its basis
  rays (each group's light, wall, a bounce traced again over the same cubes) in the transport (a
  glass sphere hidden in a closed box) and through the probe kernels' layers (the sphere opaque)
  over the same volume state agree."""
  monkeypatch.setattr(gi_rays.WavefrontGiRays, "retraces_bounces", property(lambda self: True))
  settings = _settings().replace(**{"gi.basis": True})
  ca = _captured(monkeypatch)
  with _renderer(_grey_room(_GLASS), settings) as ra:
    assert dispatch.gi_transport(ra.context())
    vol = ra.debug.gi_volume
    assert vol is not None
    state = vol.state()
    basis = ca["basis"][0]  # pyrefly: ignore[bad-index]
    cube, scale = basis.cube.struct, float(vol.struct.scale)
    a = _room_rays(ra, ca, state, cube, scale)
    cb = _captured(monkeypatch)
    with _renderer(_grey_room(rw.Material(base_color=(0.7, 0.6, 0.5), name="opaque")), settings) as rb:
      assert not dispatch.gi_transport(rb.context())
      b = _room_rays(rb, cb, state, cube, scale)
  lit = np.abs(b[0][..., :3]).sum(-1) > 0.0
  assert lit.sum() >= 64 and b[4].max() > 0.0 and (b[0][..., 3] < MISS).sum() >= 64
  for got, want, name in zip(a, b, ("probe light", "probe sky", "basis light", "basis wall", "basis bounce"), strict=True):
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6 * float(np.abs(want).max()), err_msg=name)


def test_captured_gi_updates_replay_as_eager_frames():
  """The periodic probe updates of a glass scene in a captured graph (conditional nodes, or the
  recording cut at the transport's loop where the driver has none) give the eager frames' rays
  and image bit for bit."""
  if not wp.get_device(DEVICE).is_cuda:
    pytest.skip("graphs need a CUDA device")
  settings = _settings().replace(**{"gi.update_every": 1})
  outs = []
  for captured in (False, True):
    with _renderer(_lit_glass(), settings) as r:
      if captured:
        g = r.capture()
        for _ in range(2):
          g.launch()
      else:
        for _ in range(3):
          r.render()
      wp.synchronize_device(DEVICE)
      r.poll_transport()
      vol = r.debug.gi_volume
      assert vol is not None
      rad, sky = vol.ray_buffers()
      outs.append((rad.numpy().copy(), sky.numpy().copy(), r.outputs.hdr.numpy().copy()))
  for got, want in zip(outs[1], outs[0], strict=True):
    np.testing.assert_array_equal(got, want)
