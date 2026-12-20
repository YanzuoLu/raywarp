"""Contact AO of the dynamic objects (`shade/ao/contact.py`): box / sphere proxies of the
per-world instances darken the static scenery's indirect light around them, deterministically; the
dynamic objects themselves and a scene without per-world instances are left as they are."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.shade.ao import contact

_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.6 0.6 0.6 1"/>
    {body}
    <camera name="cam" pos="0 -0.9 0.7" xyaxes="1 0 0 0 0.6 0.8" fovy="40"/>
  </worldbody>
</mujoco>
"""
_CUBE = (
  '<body name="cube" pos="0 0 0.1"><freejoint/><geom name="cube" type="box" size="0.1 0.1 0.1" rgba="0.8 0.2 0.2 1"/></body>'
)
_STATIC = '<geom name="cube" type="box" size="0.1 0.1 0.1" pos="0 0 0.1" rgba="0.8 0.2 0.2 1"/>'
# A capsule lying on the floor: its own surface is inside its round proxy, never darkened by it.
_CAPSULE = '<body name="cube" pos="0 0 0.08" euler="0 90 20"><freejoint/><geom type="capsule" size="0.08 0.15"/></body>'
_SIZE = 64


def _render(body: str, ao: float, *, hidden: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """(rgb, segmentation) of the floor and a cube under a uniform grey environment (indirect
  light only), at contact AO strength `ao`; `hidden`: the cube hidden in the world
  (`PerWorld.visible`)."""
  return _render_xml(_XML.format(body=body), ao, hidden=hidden)


def _render_xml(xml: str, ao: float, *, hidden: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """`_render` of a whole MJCF model."""
  mjm = mujoco.MjModel.from_xml_string(xml)
  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=1)
  mjw.forward(m, d)
  sky = np.full((32, 64, 3), 0.18, np.float32)
  scene = rw.integrations.mujoco.scene(mjm, m, d, lighting=rw.Lighting(envmap=sky, replace=True))
  settings = rw.RenderSettings().replace(outputs=rw.Outputs.of("rgb", "seg"), **{"lighting.contact_ao": ao})
  per_world = rw.PerWorld(visible=["cube"]) if hidden else None
  with rw.Renderer(scene, nworld=1, cameras="cam", resolution=(_SIZE, _SIZE), settings=settings, per_world=per_world) as r:
    if hidden:
      r.per_world.columns("instance.visible", "cube").assign(np.zeros((1, 1), np.int32))
    r.render(d)
    assert r.outputs.rgb is not None and r.outputs.seg is not None
    return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float64), r.outputs.seg.numpy()[0, 0]


@pytest.fixture(scope="module")
def cube() -> dict[float, tuple[np.ndarray, np.ndarray]]:
  with wp.ScopedDevice("cpu"):
    return {ao: _render(_CUBE, ao) for ao in (0.0, 1.0)}


def test_floor_darkens_around_a_dynamic_cube_and_the_cube_is_left_as_it_is(cube):
  (off, seg), (on, _) = cube[0.0], cube[1.0]
  cube_id = int(seg[_SIZE // 2, _SIZE // 2])
  is_cube = seg == cube_id
  np.testing.assert_array_equal(on[is_cube], off[is_cube])
  floor = ~is_cube
  ratio = on.sum(axis=2)[floor] / np.maximum(off.sum(axis=2)[floor], 1e-6)
  assert ratio.max() <= 1.0 + 1e-9
  # Next to the cube the floor loses a good part of its indirect light, far away nothing.
  rows, cols = np.nonzero(is_cube)
  below = (rows.max() + 2, int(cols.mean()))
  assert on[below].sum() < 0.85 * off[below].sum()
  np.testing.assert_allclose(on[0, 0], off[0, 0], atol=1.0)


def test_contact_ao_is_deterministic(cube):
  with wp.ScopedDevice("cpu"):
    again, _ = _render(_CUBE, 1.0)
  np.testing.assert_array_equal(again, cube[1.0][0])


def test_static_scenery_gets_no_proxy_occlusion():
  """A cube that is not per world (shared, static) has no proxy: the GI's occlusion is its."""
  with wp.ScopedDevice("cpu"):
    off, _ = _render(_STATIC, 0.0)
    on, _ = _render(_STATIC, 1.0)
  np.testing.assert_array_equal(on, off)


def test_a_round_proxy_leaves_its_own_surface_alone():
  """A capsule's surface lies inside its round proxy (the true shape, not the area-equal box the
  form factor uses): it is not darkened, the floor next to it is."""
  with wp.ScopedDevice("cpu"):
    off, seg = _render(_CAPSULE, 0.0)
    on, _ = _render(_CAPSULE, 1.0)
  capsule = seg == int(seg[_SIZE // 2, _SIZE // 2])
  np.testing.assert_array_equal(on[capsule], off[capsule])
  assert on[~capsule].sum() < off[~capsule].sum()


def test_a_hidden_instance_casts_no_occlusion():
  with wp.ScopedDevice("cpu"):
    off, _ = _render(_CUBE, 0.0, hidden=True)
    on, _ = _render(_CUBE, 1.0, hidden=True)
  np.testing.assert_array_equal(on, off)


def _sphere_points(n: int = 400) -> np.ndarray:
  """(n, 3) points of the unit sphere (spherical Fibonacci)."""
  i = np.arange(n) + 0.5
  z = 1.0 - 2.0 * i / n
  phi = np.pi * (3.0 - np.sqrt(5.0)) * i
  r = np.sqrt(1.0 - z * z)
  return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def test_round_meshes_tell_round_shapes_from_boxes():
  cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * np.array((0.3, 0.1, 0.2))
  angle = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
  rim = np.stack([np.cos(angle), np.sin(angle)], -1)
  cylinder = np.concatenate([np.c_[rim, np.full(48, z)] for z in (-1.0, 1.0)])
  flat = np.c_[rim, np.zeros(48)]
  flags = contact.round_meshes([_sphere_points() * np.array((0.05, 0.08, 0.03)), cube, cylinder, flat, np.zeros((0, 3))])
  np.testing.assert_array_equal(flags, [1, 0, 1, 0, 0])


def test_a_round_mesh_occludes_a_disc_not_its_box():
  """A sphere mesh resting on the floor, seen from above: the floor's occlusion is the same at
  every azimuth (its proxy is the inscribed ellipsoid). A box proxy would leave the floor under its
  corners unoccluded (inside the box) and darken it along the axes: a rectangle."""
  points = " ".join(f"{v:.5f}" for v in (_sphere_points() * 0.1).ravel())
  xml = _XML.replace("<worldbody>", f'<asset><mesh name="ball" vertex="{points}"/></asset><worldbody>').replace(
    'pos="0 -0.9 0.7" xyaxes="1 0 0 0 0.6 0.8"', 'pos="0 0 0.8" xyaxes="1 0 0 0 1 0"'
  )
  body = '<body name="ball" pos="0 0 0.1"><freejoint/><geom name="cube" type="mesh" mesh="ball"/></body>'
  with wp.ScopedDevice("cpu"):
    off, seg = _render_xml(xml.format(body=body), 0.0)
    on, _ = _render_xml(xml.format(body=body), 1.0)
  ratio = on.sum(axis=2) / np.maximum(off.sum(axis=2), 1e-6)
  # Floor pixels at 1.2 radii from the centre (outside the ball's silhouette, inside its box's
  # corners on the diagonals): along the axes and along the diagonals.
  c, px = (_SIZE - 1) / 2.0, _SIZE / (2.0 * 0.8 * np.tan(np.radians(20.0)))  # pixels per metre at the floor
  r = 1.2 * 0.1 * px
  axes = [ratio[round(c + dy * r), round(c + dx * r)] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
  diag = [
    ratio[round(c + dy * r / np.sqrt(2)), round(c + dx * r / np.sqrt(2))] for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1))
  ]
  assert max(axes) < 0.97 and max(diag) < 0.97  # darkened all round
  assert abs(float(np.mean(np.asarray(axes))) - float(np.mean(np.asarray(diag)))) < 0.03
  assert seg is not None


def test_box_occlusion_clips_below_tangent_plane():
  """`contact.box_occlusion` clips box faces to the upper hemisphere (`z >= 0` tangent plane) so a
  box straddling the horizon matches Monte Carlo hemisphere integration instead of over- or
  under-occluding."""

  @wp.kernel
  def _eval_box(out: wp.array[float]):
    # Box centered at origin with half=(0.15, 0.25, 0.2), seen from p=(-0.35, 0, 0) (so the box
    # straddles the z = 0 tangent plane half above and half below).
    out[0] = contact.box_occlusion(wp.vec3(-0.35, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.15, 0.25, 0.2))

  out = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(_eval_box, dim=1, inputs=[], outputs=[out], device="cpu")
  got = float(out.numpy()[0])

  # Independent cosine-weighted hemisphere Monte Carlo ground truth for the exact same box.
  rng = np.random.default_rng(42)
  u1, u2 = rng.random(200_000), rng.random(200_000)
  r = np.sqrt(u1)
  phi = 2.0 * np.pi * u2
  d = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(0.0, 1.0 - u1))], axis=-1)
  bmin, bmax = np.array([0.2, -0.25, -0.2]), np.array([0.5, 0.25, 0.2])
  inv = np.where(np.abs(d) > 1e-12, 1.0 / np.where(np.abs(d) > 1e-12, d, 1.0), np.inf)
  t0, t1 = bmin * inv, bmax * inv
  tmin = np.maximum(np.minimum(t0, t1).max(axis=-1), 0.0)
  tmax = np.minimum(np.maximum(t0, t1).min(axis=-1), np.inf)
  mc = float(np.mean((tmax > tmin) & (tmax > 0.0)))
  assert abs(got - mc) < 0.01, (got, mc)


def test_contact_ao_respects_no_shadow_and_orthographic_camera():
  """Contact AO skips `NO_SHADOW` instances and works under orthographic projection (using actual
  camera projection instead of hardcoded pinhole `tan(fovy/2)`)."""

  def _run(*, cast_shadow: bool, ortho: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = rw.SceneBuilder()
    floor_m = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_weight=0.0, specular_roughness=1.0))
    cube_m = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_weight=0.0, specular_roughness=1.0))
    b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_m)
    flags = int(rw.scene.InstanceFlags.DEFAULT) if cast_shadow else 0
    b.add_instance("box", size=(0.1, 0.1, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.1]], material=cube_m, path="dyn", flags=flags)
    b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
    cam = rw.CameraSpec(projection="orthographic", fovy=0.8) if ortho else rw.CameraSpec(fovy=40.0)
    pose = np.array([[[0.0, -0.9, 0.7, 0.42261826, 0.0, 0.0, 0.90630779]]], np.float32)
    imgs = []
    seg_out = np.zeros((1, 1), np.int32)
    for ao in (0.0, 1.0):
      cfg = rw.RenderSettings(
        outputs=rw.Outputs.of("rgb", "seg"),
        gi=rw.settings.GI(enabled=False),
        lighting=rw.settings.Lights(camera_light=False, contact_ao=ao),
        performance=rw.settings.Performance(traversal="software"),
      )
      r = rw.Renderer(
        rw.upload(b.build(), "cpu"),
        nworld=1,
        cameras=[cam],
        resolution=(48, 48),
        settings=cfg,
        per_world=rw.PerWorld(pose=["dyn"]),
      )
      try:
        r.camera_pose.assign(pose)
        r.render()
        assert r.outputs.rgb is not None and r.outputs.seg is not None
        imgs.append(r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float64))
        seg_out = r.outputs.seg.numpy()[0, 0].copy()
      finally:
        r.close()
    return imgs[0], imgs[1], seg_out

  # NO_SHADOW dynamic instance casts zero contact AO.
  off_ns, on_ns, _ = _run(cast_shadow=False, ortho=False)
  np.testing.assert_array_equal(on_ns, off_ns)

  # Orthographic camera properly darkens the floor next to the dynamic cube.
  off_o, on_o, seg_o = _run(cast_shadow=True, ortho=True)
  is_cube = seg_o == int(seg_o[24, 24])
  np.testing.assert_array_equal(on_o[is_cube], off_o[is_cube])
  rows, cols = np.nonzero(is_cube)
  below = (int(rows.max()) + 2, int(cols.mean()))
  assert on_o[below].sum() < 0.88 * off_o[below].sum()


def test_contact_ao_indirect_attenuation_with_direct_sun():
  """With `direct` and `indirect` buffers available, contact AO scales only the indirect share so
  a dark-albedo floor in bright direct sunlight is not over-darkened."""
  b = rw.SceneBuilder()
  dark_floor = b.add_material(rw.Material(base_color=(0.05, 0.05, 0.05), specular_weight=0.0, specular_roughness=1.0))
  cube_m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_weight=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=dark_floor)
  b.add_instance("box", size=(0.1, 0.1, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.1]], material=cube_m, path="dyn")
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=20.0, angle=0.5, shadow_enable=False))
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.2))
  pose = np.array([[[0.0, -0.9, 0.7, 0.42261826, 0.0, 0.0, 0.90630779]]], np.float32)

  def _eval(ao: float) -> tuple[np.ndarray, np.ndarray]:
    cfg = rw.RenderSettings(
      outputs=rw.Outputs.of("rgb", "seg", "direct", "indirect"),
      gi=rw.settings.GI(enabled=False),
      lighting=rw.settings.Lights(camera_light=False, contact_ao=ao),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
      performance=rw.settings.Performance(traversal="software"),
    )
    r = rw.Renderer(
      rw.upload(b.build(), "cpu"),
      nworld=1,
      cameras=[rw.CameraSpec(fovy=40.0)],
      resolution=(48, 48),
      settings=cfg,
      per_world=rw.PerWorld(pose=["dyn"]),
    )
    try:
      r.camera_pose.assign(pose)
      r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float64), r.outputs.seg.numpy()[0, 0].copy()
    finally:
      r.close()

  off, seg = _eval(0.0)
  on, _ = _eval(1.0)
  is_cube = seg == int(seg[24, 24])
  rows, cols = np.nonzero(is_cube)
  below = (int(rows.max()) + 2, int(cols.mean()))
  # Direct light dominates (~99 % of irradiance), so contact AO must barely darken the sunlit floor.
  assert on[below].sum() > 0.95 * off[below].sum()
