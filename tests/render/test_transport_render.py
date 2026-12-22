"""The software wavefront's transport through the whole pipeline (`dispatch.needs_transport`,
`WavefrontRenderer._render_transport_chunk`): an absorbing slab against Beer-Lambert, opaque
surfaces seen past a medium against the ordinary wavefront, a solid glass sphere's refraction,
the dispatch reason, the soft area shadows against the pass, single scattering (in a solid and
in the world's medium) against the integral, K of N lights drawn against every light, an area
light's stratified points against one, a white furnace, a medium's emission, its asymmetry without
scattering, and the same input rendering bit for bit alike."""

from __future__ import annotations

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.trace.optix.dispatch import explain_dispatch, needs_transport
from raywarp.scene.model.shader_graph import GraphBuilder

DEVICE = "cpu"
IDENT = (0.0, 0.0, 0.0, 1.0)
RES = 16
TINT = (0.4, 0.7, 0.9)
DEPTH = 0.3
THICKNESS = 0.2


def _settings(**over: object) -> rw.RenderSettings:
  return rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False),
  ).replace(**over)


def _render_outputs(
  scene: rw.Scene, pose: tuple[float, ...], settings: rw.RenderSettings, camera: rw.CameraSpec
) -> dict[str, np.ndarray]:
  """Every requested output of one frame, (RES, RES, channels) float64."""
  r = rw.Renderer(rw.upload(scene, DEVICE), nworld=1, cameras=[camera], resolution=(RES, RES), settings=settings)
  try:
    r.camera_pose.assign(np.array([[pose]], np.float32))
    r.render()
    got = {}
    for name in settings.outputs.kinds:
      arr = getattr(r.outputs, name)
      assert arr is not None
      got[name] = np.asarray(arr.numpy()).reshape(RES, RES, -1)[..., :3].astype(np.float64)
    return got
  finally:
    r.close()


def _render(scene: rw.Scene, pose: tuple[float, ...], settings: rw.RenderSettings, camera: rw.CameraSpec) -> np.ndarray:
  return _render_outputs(scene, pose, settings, camera)["hdr"]


def _slab_scene() -> rw.Scene:
  """An emissive wall at z = -1 behind an absorbing slab (IOR 1: no interface reflects) of
  THICKNESS along z covering the image's middle."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), emission_luminance=10.0, specular_weight=0.0))
  slab = b.add_material(
    rw.Material(
      transmission_weight=1.0,
      transmission_color=TINT,
      specular_ior=1.0,
      specular_roughness=0.0,
      extras=rw.scene.OpenPbrExtras(transmission_depth=DEPTH),
    )
  )
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=wall, xform=np.c_[np.eye(3), [0.0, 0.0, -1.0]])
  b.add_instance("box", size=(0.5, 2.0, THICKNESS / 2), material=slab)
  return b.build()


def test_an_absorbing_slab_follows_beer_lambert():
  """Seen through the slab the wall keeps exp(-sigma_a L) = TINT^(L / depth) of its radiance."""
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  img = _render(_slab_scene(), (0.0, 0.0, 3.0, *IDENT), _settings(shadows=rw.settings.Shadows(enabled=False)), cam)
  outside = img[RES // 2, 0]
  inside = img[RES // 2, RES // 2]
  assert np.all(outside > 0.0)
  np.testing.assert_allclose(inside / outside, np.asarray(TINT) ** (THICKNESS / DEPTH), rtol=1e-4)


def _opaque_scene(*, hidden_glass: bool, lights: int = 2) -> rw.Scene:
  """A lit floor, a rough metal sphere and a coated box, and a thin-walled pane under the floor
  (both frames take the full shading of translucent scenes); with `hidden_glass`, a solid glass
  sphere under the floor too (the frame then needs the transport). No camera or shadow ray
  reaches either."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.55), specular_roughness=0.4))
  metal = b.add_material(rw.Material(base_color=(0.9, 0.8, 0.6), base_metalness=1.0, specular_roughness=0.2))
  coat = b.add_material(rw.Material(base_color=(0.2, 0.3, 0.8), coat_weight=1.0, coat_roughness=0.05))
  pane = b.add_material(rw.Material(transmission_weight=1.0, geometry_thin_walled=True))
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]])
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), material=metal, xform=np.c_[np.eye(3), [0.4, 0.3, 0.3]])
  b.add_instance("box", size=(0.25, 0.25, 0.25), material=coat, xform=np.c_[np.eye(3), [-0.4, -0.2, 0.25]])
  b.add_instance("box", size=(0.2, 0.2, 0.01), material=pane, xform=np.c_[np.eye(3), [0.5, 0.0, -5.0]])
  if hidden_glass:
    glass = b.add_material(rw.Material(transmission_weight=1.0, specular_roughness=0.0))
    b.add_instance("sphere", size=(0.2, 0.0, 0.0), material=glass, xform=np.c_[np.eye(3), [0.0, 0.0, -5.0]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=300.0, radius=0.05, xform=np.c_[np.eye(3), [1.0, -1.5, 2.0]]))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=120.0, radius=0.05, xform=np.c_[np.eye(3), [-1.5, 0.5, 1.5]]))
  for j in range(lights - 2):
    a = j * 2.0 * np.pi / max(lights - 2, 1)
    xform = np.c_[np.eye(3), [1.8 * np.cos(a), 1.8 * np.sin(a), 1.2 + 0.1 * j]]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, color=(1.0, 0.7, 0.5), radius=0.05, xform=xform))
  return b.build()


@pytest.mark.parametrize(
  ("lights", "over"),
  [
    (2, {}),
    (6, {"shadows": rw.settings.Shadows(max_casters=2)}),
    (12, {"lighting": rw.settings.Lights(camera_light=False, max_exact=4)}),
  ],
  ids=["exact", "budget", "far_field"],
)
def test_opaque_surfaces_match_the_wavefront(lights: int, over: dict[str, object]):
  """Surfaces, their shadows (a shadow budget's ratio, a far field's visible share) and traced
  reflections shade alike from the transport and from the ordinary wavefront when no ray meets
  the medium, in the color and in the direct and indirect AOVs."""
  cam = rw.CameraSpec(fovy=55.0)
  pose = (0.0, -3.2, 1.6, 0.5257311, 0.0, 0.0, 0.8506508)
  settings = _settings(outputs=rw.Outputs.of("hdr", "direct", "indirect"), **over)
  ref = _render_outputs(_opaque_scene(hidden_glass=False, lights=lights), pose, settings, cam)
  got = _render_outputs(_opaque_scene(hidden_glass=True, lights=lights), pose, settings, cam)
  for name, want in ref.items():
    assert want.max() > 0.0, name
    np.testing.assert_allclose(got[name], want, rtol=1e-4, atol=1e-6 * want.max(), err_msg=name)


def test_solid_glass_refracts_the_floor():
  """A solid glass sphere over a checker of two floor colors shows the floor inverted through it:
  finite, and unlike the same view without the sphere."""
  b = rw.SceneBuilder()
  red = b.add_material(rw.Material(base_color=(0.8, 0.1, 0.1), emission_luminance=5.0, emission_color=(0.8, 0.1, 0.1)))
  blue = b.add_material(rw.Material(base_color=(0.1, 0.1, 0.8), emission_luminance=5.0, emission_color=(0.1, 0.1, 0.8)))
  b.add_instance("box", size=(2.0, 1.0, 0.05), material=red, xform=np.c_[np.eye(3), [0.0, 1.0, -1.0]])
  b.add_instance("box", size=(2.0, 1.0, 0.05), material=blue, xform=np.c_[np.eye(3), [0.0, -1.0, -1.0]])
  glass = b.add_material(rw.Material(transmission_weight=1.0, specular_roughness=0.0, specular_ior=1.5))
  b.add_instance("sphere", size=(0.6, 0.0, 0.0), material=glass)
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  img = _render(b.build(), (0.0, 0.0, 3.0, *IDENT), _settings(shadows=rw.settings.Shadows(enabled=False)), cam)
  assert np.all(np.isfinite(img))
  top, bottom = img[RES // 2 - 3, RES // 2], img[RES // 2 + 3, RES // 2]
  # Without the sphere the upper rows see red, the lower blue; the sphere swaps them.
  assert top[2] > top[0] and bottom[0] > bottom[2]


@pytest.mark.parametrize("hidden_glass", [False, True])
def test_dispatch_names_the_transport(hidden_glass: bool):
  """The software dispatch takes the transport exactly when the scene has a medium, and says so."""
  r = rw.Renderer(
    rw.upload(_opaque_scene(hidden_glass=hidden_glass), DEVICE),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=55.0)],
    resolution=(RES, RES),
    settings=_settings(),
  )
  try:
    ctx = r.context()
    assert needs_transport(ctx) is hidden_glass
    assert ("software_transport" in explain_dispatch(ctx).fallback_reasons) is hidden_glass
  finally:
    r.close()


def _area_scene(*, hidden_glass: bool) -> rw.Scene:
  """A box 0.32 m high on a rough floor under a sphere light of radius 0.25 m 0.6 m above it (its
  centre ray casts a hard, magnified umbra) and, with `hidden_glass`, a solid glass box behind
  the camera (the frame then needs the transport; no camera or shadow ray reaches it)."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.8))
  box = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5), specular_roughness=0.5))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]])
  b.add_instance("box", size=(0.12, 0.12, 0.16), material=box, xform=np.c_[np.eye(3), [0.0, 0.0, 0.16]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0, radius=0.25, xform=np.c_[np.eye(3), [0.0, 0.0, 0.6]]))
  if hidden_glass:
    glass = b.add_material(rw.Material(transmission_weight=1.0, specular_roughness=0.0))
    b.add_instance("box", size=(0.05, 0.05, 0.05), material=glass, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]])
  return b.build()


def test_a_transport_frame_softens_area_shadows_as_the_pass_does():
  """The soft area shadows (`shadows.area_rays`) of a frame the transport renders sum their soft
  and hard terms at each sample's first surface: the image matches the pass over the same view
  rendered without the transport, which softens the centre ray's umbra."""
  cam = rw.CameraSpec(fovy=60.0)
  pose = (0.0, -0.9, 0.9, 0.3826834, 0.0, 0.0, 0.9238795)

  def view(hidden_glass: bool, rays: int) -> np.ndarray:
    settings = _settings(
      lighting=rw.settings.Lights(camera_light=False, area_lights="ltc"),
      shadows=rw.settings.Shadows(area_rays=rays),
      exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
    )
    return _render(_area_scene(hidden_glass=hidden_glass), pose, settings, cam)

  want = view(False, 8)
  hard = view(True, 0)
  assert np.abs(want - hard).max() > 0.05 * want.max()
  np.testing.assert_allclose(view(True, 8), want, rtol=1e-4, atol=1e-6 * want.max())


def _medium_box(medium: rw.Medium, half: float = 0.5) -> tuple[rw.SceneBuilder, int]:
  """A builder with a cube of `medium` (half side `half`, refraction index 1: its faces neither
  reflect nor bend) at the origin; the cube's material."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(transmission_weight=1.0, specular_ior=1.0, specular_roughness=0.0))
  b.set_material_medium(mat, medium)
  b.add_instance("box", size=(half, half, half), material=mat)
  return b, mat


def _single_scattering(
  x: float, y: float, sigma_a: float, sigma_s: float, g: float, light: np.ndarray, scale: np.ndarray, inv_range_sq: float
) -> np.ndarray:
  """The light a point light at `light` (radiance scale `scale` over the squared distance in its
  range window, `punctual.eval_light`) scatters once into the ray down -z through the unit cube
  at (x, y): midpoint rule over the chord of exp(-sigma_t t) sigma_s HG(g) the light's radiance
  exp(-sigma_t l), l its path in the cube."""
  steps = 4000
  t = (np.arange(steps) + 0.5) / steps
  p = np.stack([np.full(steps, x), np.full(steps, y), 0.5 - t], axis=-1)
  v = light - p
  d2 = np.sum(v * v, axis=-1)
  l = v / np.sqrt(d2)[:, None]
  with np.errstate(divide="ignore", invalid="ignore"):
    exits = np.where(l > 0.0, (0.5 - p) / l, np.where(l < 0.0, (-0.5 - p) / l, np.inf))
  inside = exits.min(axis=-1)
  sigma_t = sigma_a + sigma_s
  cos = -l[:, 2]
  phase = (1.0 - g * g) / (4.0 * np.pi * (1.0 + g * g - 2.0 * g * cos) ** 1.5)
  window = np.clip(1.0 - (d2 * inv_range_sq) ** 2, 0.0, 1.0) ** 2 if inv_range_sq >= 0.0 else d2
  f = np.exp(-sigma_t * t) * sigma_s * phase * np.exp(-sigma_t * inside) * window / d2
  return scale * float(f.mean())


@pytest.mark.parametrize("g", [0.0, 0.6, -0.6])
def test_single_scattering_matches_the_integral(g: float):
  """A thin scattering cube (albedo 0.01: what scatters twice stays below 1 %) lit from the side by
  a point light: the strata's single scattering over the cube's middle (24 x 24 pixels, the strata
  noise of their mean well below 1 %) within 2 % of the integral along each pixel's ray."""
  sigma_a, sigma_s = 0.99, 0.01
  b, _mat = _medium_box(rw.Medium(sigma_a=(sigma_a,) * 3, sigma_s=(sigma_s,) * 3, g=g))
  light = np.array([1.5, 0.0, 0.0])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2.0e4, treat_as_point=True, xform=np.c_[np.eye(3), light]))
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  settings = _settings(exposure=rw.settings.Exposure(mode="manual", ev100=0.0))
  res = 64
  r = rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[cam], resolution=(res, res), settings=settings)
  try:
    r.camera_pose.assign(np.array([[(0.0, 0.0, 3.0, *IDENT)]], np.float32))
    r.render()
    hdr = np.asarray(r.outputs.hdr.numpy()).reshape(res, res, -1)[..., :3].astype(np.float64)
    packed = r._tables.light_pack.lights.numpy()[0, 0]  # noqa: SLF001
    scale = np.asarray(packed["color_intensity"], np.float64)
    inv_range_sq = float(packed["inv_range_sq"])
    np.testing.assert_array_equal(packed["attenuation"], [1.0, 0.0, 0.0])
  finally:
    r.close()
  roi = slice(20, 44)
  centres = [(c + 0.5) / res * 2.0 - 1.0 for c in range(roi.start, roi.stop)]
  want = np.mean(
    [_single_scattering(x, y, sigma_a, sigma_s, g, light, scale, inv_range_sq) for x in centres for y in centres], axis=0
  )
  got = hdr[roi, roi].reshape(-1, 3).mean(axis=0)
  np.testing.assert_allclose(got, want, rtol=0.02)


def _thin_cube_mean(
  scene: rw.Scene, pose: tuple[float, ...], settings: rw.RenderSettings, res: int
) -> tuple[np.ndarray, float]:
  """The mean HDR over the middle (3/8 of its side) of a `res` x `res` orthographic view of
  `scene` (the thin cube's single scattering) and its noise: the mean absolute difference of
  horizontally neighbouring pixels there."""
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  r = rw.Renderer(rw.upload(scene, DEVICE), nworld=1, cameras=[cam], resolution=(res, res), settings=settings)
  try:
    r.camera_pose.assign(np.array([[pose]], np.float32))
    r.render()
    hdr = np.asarray(r.outputs.hdr.numpy()).reshape(res, res, -1)[..., :3].astype(np.float64)
  finally:
    r.close()
  lo, hi = res * 10 // 32, res * 22 // 32
  roi = hdr[lo:hi, lo:hi]
  return roi.reshape(-1, 3).mean(axis=0), float(np.abs(np.diff(roi, axis=1)).mean())


@pytest.mark.parametrize("tree", [False, True], ids=["rows", "tree"])
def test_a_light_budget_keeps_the_single_scattering(tree: bool):
  """Six lights around a thin scattering cube (albedo 0.01; four points and two directional
  lights): a medium point drawing two of them (`lighting.max_exact` 2; with the light tree, its
  directional and its local lights grouped as it holds them) renders the cube's mean within 3 %
  of summing all six (over 36 x 36 pixels: the noise of their difference about 0.5 %)."""
  b, _mat = _medium_box(rw.Medium(sigma_a=(0.99,) * 3, sigma_s=(0.01,) * 3, g=0.3))
  for j in range(4):
    a = j * np.pi / 2.0 + 0.3
    at = np.c_[np.eye(3), [1.5 * np.cos(a), 1.5 * np.sin(a), 0.2 * j]]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2.0e4, treat_as_point=True, xform=at))
  for tilt in (0.5, -0.8):
    c, s_ = np.cos(tilt), np.sin(tilt)
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.DISTANT,
        intensity=5.0e3,
        xform=np.c_[[[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]], np.zeros(3)],
      )
    )
  scene = b.build()
  pose = (0.0, 0.0, 3.0, *IDENT)
  exposure = rw.settings.Exposure(mode="manual", ev100=0.0)
  every, _ = _thin_cube_mean(
    scene, pose, _settings(exposure=exposure, lighting=rw.settings.Lights(camera_light=False, light_bvh=tree)), 96
  )
  drawn, _ = _thin_cube_mean(
    scene, pose, _settings(exposure=exposure, lighting=rw.settings.Lights(camera_light=False, light_bvh=tree, max_exact=2)), 96
  )
  assert np.all(every > 0.0)
  np.testing.assert_allclose(drawn, every, rtol=0.03)


def test_area_rays_stratify_an_area_light_s_points():
  """A thin cube scattering forward (g 0.8) beside a wide rect light, so that most of its noise is
  the light's point: `shadows.area_rays` 8 points per draw, stratified on the light, keep the
  cube's mean (within 5 % over 96 x 96 pixels: the noise of the difference, one point per draw
  being the noisier, about 0.9 %) and at least halve its pixel-to-pixel noise."""
  b, _mat = _medium_box(rw.Medium(sigma_a=(0.198,) * 3, sigma_s=(0.002,) * 3, g=0.8))
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.RECT, intensity=2.0e4, width=2.0, height=2.0, xform=np.c_[np.eye(3), [0.0, 0.0, 0.7]])
  )
  q = (np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4))  # looking along +y
  pose = (0.0, -3.0, 0.0, *q)
  exposure = rw.settings.Exposure(mode="manual", ev100=0.0)
  one, one_noise = _thin_cube_mean(b.build(), pose, _settings(exposure=exposure), 256)
  eight, eight_noise = _thin_cube_mean(
    b.build(), pose, _settings(exposure=exposure, shadows=rw.settings.Shadows(area_rays=8)), 256
  )
  assert np.all(one > 0.0)
  np.testing.assert_allclose(eight, one, rtol=0.05)
  assert eight_noise < 0.5 * one_noise


def test_a_white_furnace_keeps_the_background():
  """A sphere that scatters and absorbs nothing in a uniform background without lights: every
  path leaves it with its radiance, so it vanishes into the background (the mean over the
  sphere's pixels within 2 %; repeated scattering and survival draws do not lose or gain light)."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(transmission_weight=1.0, specular_ior=1.0, specular_roughness=0.0))
  b.set_material_medium(mat, rw.Medium(sigma_s=(2.0, 2.0, 2.0), g=0.3))
  b.add_instance("sphere", size=(0.5, 0.0, 0.0), material=mat)
  cam = rw.CameraSpec(fovy=1.4, projection="orthographic")
  settings = _settings(
    environment=rw.settings.Environment(enabled=False, background_color=(0.5, 0.5, 0.5)),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
  )
  res = 48
  r = rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[cam], resolution=(res, res), settings=settings)
  try:
    r.camera_pose.assign(np.array([[(0.0, 0.0, 3.0, *IDENT)]], np.float32))
    r.render()
    hdr = np.asarray(r.outputs.hdr.numpy()).reshape(res, res, -1)[..., :3].astype(np.float64)
  finally:
    r.close()
  c = (np.arange(res) + 0.5) / res * 1.4 - 0.7
  inside = (c[:, None] ** 2 + c[None, :] ** 2) < 0.45**2
  background = hdr[0, 0]
  assert np.all(background > 0.0)
  np.testing.assert_allclose(hdr[inside].mean(axis=0), background, rtol=0.02)


def _world_single_scattering(
  x: float,
  y: float,
  z0: float,
  sigma_t: float,
  sigma_s: float,
  g: float,
  light: np.ndarray,
  scale: np.ndarray,
  inv_range_sq: float,
) -> np.ndarray:
  """The light a point light at `light` (as `_single_scattering`) scatters once into the ray down -z
  from (x, y, z0) through a world medium (sigma_t, sigma_s, g) filling all space: midpoint rule
  over 40 m of the ray (exp(-40 sigma_t) of it left) of exp(-sigma_t t) sigma_s HG(g) the light's
  radiance exp(-sigma_t d), d its distance."""
  steps = 40000
  t = (np.arange(steps) + 0.5) * (40.0 / steps)
  p = np.stack([np.full(steps, x), np.full(steps, y), z0 - t], axis=-1)
  v = light - p
  d2 = np.sum(v * v, axis=-1)
  cos = -v[:, 2] / np.sqrt(d2)
  phase = (1.0 - g * g) / (4.0 * np.pi * (1.0 + g * g - 2.0 * g * cos) ** 1.5)
  window = np.clip(1.0 - (d2 * inv_range_sq) ** 2, 0.0, 1.0) ** 2 if inv_range_sq >= 0.0 else d2
  f = np.exp(-sigma_t * t) * sigma_s * phase * np.exp(-sigma_t * np.sqrt(d2)) * window / d2
  return scale * float(f.sum() * (40.0 / steps))


def test_a_world_medium_scatters_a_light_s_glow():
  """A camera inside a world medium (albedo 0.001: what scatters twice stays near 0.1 %) looking
  down at a point light below it: every pixel finite, and the glow the strata integrate over a ring
  around the light (0.3 to 0.8 m off its axis, 28300 pixels: the noise of their mean about 0.4 %)
  within 2 % of the integral along each pixel's ray, which starts at the near plane (a function of
  the pixel's distance off the axis alone)."""
  sigma_a, sigma_s, g = 0.999, 0.001, 0.5
  b = rw.SceneBuilder()
  b.set_world_medium(rw.Medium(sigma_a=(sigma_a,) * 3, sigma_s=(sigma_s,) * 3, g=g))
  light = np.zeros(3)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2.0e4, treat_as_point=True, xform=np.c_[np.eye(3), light]))
  gpu = rw.upload(b.build(), DEVICE)
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  settings = _settings(exposure=rw.settings.Exposure(mode="manual", ev100=0.0))
  res = 256
  r = rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(res, res), settings=settings)
  try:
    r.camera_pose.assign(np.array([[(0.0, 0.0, 3.0, *IDENT)]], np.float32))
    r.render()
    hdr = np.asarray(r.outputs.hdr.numpy()).reshape(res, res, -1)[..., :3].astype(np.float64)
    packed = r._tables.light_pack.lights.numpy()[0, 0]  # noqa: SLF001
    scale = np.asarray(packed["color_intensity"], np.float64)
    inv_range_sq = float(packed["inv_range_sq"])
  finally:
    r.close()
  assert np.isfinite(hdr).all()
  z0 = 3.0 - gpu.clip[0]
  c = (np.arange(res) + 0.5) / res * 2.0 - 1.0
  off = np.hypot(c[:, None], c[None, :])
  ring = (off >= 0.3) & (off <= 0.8)
  radii, which = np.unique(np.round(off[ring], 9), return_inverse=True)
  glow = np.array(
    [_world_single_scattering(rho, 0.0, z0, sigma_a + sigma_s, sigma_s, g, light, scale, inv_range_sq) for rho in radii]
  )
  np.testing.assert_allclose(hdr[ring].mean(axis=0), glow[which].mean(axis=0), rtol=0.02)


def test_an_emitting_medium_adds_its_length():
  """A cube that only emits (refraction index 1) against a black background: seen through it, its
  emission times the 1 m it crosses."""
  emission = np.array([0.3, 0.5, 0.7])
  b, _mat = _medium_box(rw.Medium(emission=tuple(emission)))
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  img = _render(b.build(), (0.0, 0.0, 3.0, *IDENT), _settings(exposure=rw.settings.Exposure(mode="manual", ev100=0.0)), cam)
  np.testing.assert_allclose(img[RES // 2, RES // 2], emission, rtol=1e-5)
  np.testing.assert_array_equal(img[0, 0], 0.0)


def test_the_phase_asymmetry_of_a_medium_that_does_not_scatter_changes_nothing():
  """An absorbing cube lit from the side: its asymmetry g alone (no scattering) leaves the image bit
  for bit."""

  def view(g: float) -> np.ndarray:
    b, _mat = _medium_box(rw.Medium(sigma_a=(0.4, 0.6, 0.8), g=g), half=0.3)
    floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_weight=0.0))
    b.add_instance("box", size=(2.0, 2.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.4]])
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, radius=0.1, xform=np.c_[np.eye(3), [1.0, 0.3, 1.2]]))
    cam = rw.CameraSpec(fovy=2.4, projection="orthographic")
    return _render(b.build(), (0.0, 0.0, 3.0, *IDENT), _settings(), cam)

  plain = view(0.0)
  assert plain.max() > 0.0
  np.testing.assert_array_equal(view(0.7), plain)


def test_a_colored_medium_tints_the_shadow_it_casts():
  """A floor lit from above through an absorbing cube (refraction index 1) of colored absorption:
  seen through the cube, the floor under it keeps exp(-sigma_a (L + L / cos)) of its light per
  channel (L the cube's height crossed by the camera ray, L / cos by the shadow ray to the light),
  against the same cube absorbing nothing."""
  sigma_a, half = np.array([0.2, 0.9, 2.0]), 0.25

  def scene(sigma: np.ndarray) -> rw.Scene:
    b, _mat = _medium_box(rw.Medium(sigma_a=tuple(float(c) for c in sigma)), half=half)
    floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_weight=0.0))
    b.add_instance("box", size=(2.0, 2.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.6]])
    b.add_light(
      rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=50.0, treat_as_point=True, xform=np.c_[np.eye(3), [0.0, 0.0, 1.5]])
    )
    return b.build()

  cam = rw.CameraSpec(fovy=3.0, projection="orthographic")
  pose = (0.0, 0.0, 3.0, *IDENT)
  # The floor at the image's centre is seen through the cube too: the corner sees it beside.
  clear = _render(scene(np.zeros(3)), pose, _settings(), cam)
  tinted = _render(scene(sigma_a), pose, _settings(), cam)
  centre = RES // 2
  assert np.all(clear[centre, centre] > 0.0)
  # The floor point the pixel sees (its top at z = -0.55) and the shadow ray's cosine to the light.
  offset = ((centre + 0.5) / RES - 0.5) * 3.0
  cos = 2.05 / np.sqrt(2.0 * offset**2 + 2.05**2)
  path = 2.0 * half * (1.0 + 1.0 / cos)
  np.testing.assert_allclose(tinted[centre, centre] / clear[centre, centre], np.exp(-sigma_a * path), rtol=1e-4)


def test_the_same_input_renders_bit_identically():
  """Two renderers of one input through the transport, a lit floor under a solid glass sphere, a
  graph box covering 0.4 of what lies behind, a thin pane and a scattering cube: the same raw HDR
  bit for bit."""
  b, _mat = _medium_box(rw.Medium(sigma_a=(0.2, 0.3, 0.4), sigma_s=(1.0, 0.8, 0.6), g=0.4), half=0.2)
  floor = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.55), specular_roughness=0.4))
  glass = b.add_material(rw.Material(transmission_weight=1.0, transmission_color=(0.7, 0.8, 0.9), specular_roughness=0.0))
  pane = b.add_material(rw.Material(transmission_weight=1.0, transmission_color=(0.9, 0.6, 0.3), geometry_thin_walled=True))
  blend = rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND)
  leaf = b.add_material(rw.Material(base_color=(0.2, 0.5, 0.3), geometry_opacity=0.4, ext=blend))
  root = b.add_material(rw.Material(name="root"))
  g = GraphBuilder()
  b.set_material_graph(root, g.build(g.leaf(leaf)))
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=floor, xform=np.c_[np.eye(3), [0.0, 0.0, -0.25]])
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), material=glass, xform=np.c_[np.eye(3), [0.5, 0.3, 0.1]])
  b.add_instance("box", size=(0.25, 0.25, 0.25), material=root, xform=np.c_[np.eye(3), [-0.5, -0.3, 0.05]])
  b.add_instance("box", size=(0.3, 0.01, 0.3), material=pane, xform=np.c_[np.eye(3), [0.0, -0.6, 0.1]])
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=300.0, radius=0.05, xform=np.c_[np.eye(3), [1.0, -1.5, 2.0]]))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=120.0, radius=0.05, xform=np.c_[np.eye(3), [-1.5, 0.5, 1.5]]))
  scene = b.build()
  cam = rw.CameraSpec(fovy=55.0)
  pose = (0.0, -3.2, 1.6, 0.5257311, 0.0, 0.0, 0.8506508)
  first = _render(scene, pose, _settings(), cam)
  assert np.all(np.isfinite(first)) and first.max() > 0.0
  np.testing.assert_array_equal(_render(scene, pose, _settings(), cam), first)


def test_the_block_width_does_not_change_the_image(monkeypatch: pytest.MonkeyPatch):
  """The same frame (a glass sphere, its paths branching into pending parents, over a scattering
  cube) from one block of every sample and from blocks of 32 lanes: each sample's random draws
  and sums are its own, bit for bit."""
  from raywarp.core.kernels import transport  # noqa: PLC0415
  from raywarp.core.trace.optix import transport_run  # noqa: PLC0415

  b, _mat = _medium_box(rw.Medium(sigma_a=(0.2, 0.3, 0.4), sigma_s=(1.0, 0.8, 0.6), g=0.4))
  glass = b.add_material(rw.Material(transmission_weight=1.0, specular_roughness=0.0))
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), material=glass, xform=np.c_[np.eye(3), [0.4, 0.4, 0.6]])
  b.add_light(
    rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=500.0, treat_as_point=True, xform=np.c_[np.eye(3), [1.2, 0.3, 0.8]])
  )
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  pose = (0.0, 0.0, 3.0, *IDENT)
  wide = _render(b.build(), pose, _settings(), cam)
  shells = 2
  lane = transport.lane_bytes(shells, transport.BRANCH_DEPTH, transport.SHADOW_WINDOW)
  monkeypatch.setattr(transport_run, "BUDGET_BYTES", transport_run.OVERHEAD_BYTES + 32 * lane)
  narrow = _render(b.build(), pose, _settings(), cam)
  assert wide.max() > 0.0
  np.testing.assert_array_equal(narrow, wide)


def test_a_transport_failure_raises_its_first_record(monkeypatch: pytest.MonkeyPatch):
  """A path past its boundary guard fails the frame with its record (the first submission, the
  failure's name, a pixel); the record stays: the next frame raises it again, repeated, and
  closing the renderer does not raise it a third time."""
  from raywarp.core.trace.optix import transport_run  # noqa: PLC0415

  monkeypatch.setattr(transport_run, "_guards", lambda _ctx: (0, 0))
  b, _mat = _medium_box(rw.Medium(sigma_a=(0.5, 0.5, 0.5)))
  cam = rw.CameraSpec(fovy=2.0, projection="orthographic")
  r = rw.Renderer(rw.upload(b.build(), DEVICE), nworld=1, cameras=[cam], resolution=(RES, RES), settings=_settings())
  try:
    r.camera_pose.assign(np.array([[(0.0, 0.0, 3.0, *IDENT)]], np.float32))
    with pytest.raises(transport_run.TransportError) as first:
      r.render()
    assert (first.value.sequence, first.value.name, first.value.repeated) == (1, "path_events", False)
    assert 0 <= first.value.pixel < RES * RES and first.value.shell == 0
    with pytest.raises(transport_run.TransportError) as again:
      r.render()
    assert (again.value.sequence, again.value.pixel, again.value.repeated) == (1, first.value.pixel, True)
    with pytest.raises(transport_run.TransportError):
      r.poll_transport()
  finally:
    r.close()
