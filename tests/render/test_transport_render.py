"""The software wavefront's transport through the whole pipeline (`dispatch.needs_transport`,
`WavefrontRenderer._render_transport_chunk`): an absorbing slab against Beer-Lambert, opaque
surfaces seen past a medium against the ordinary wavefront, a solid glass sphere's refraction,
the dispatch reason, the soft area shadows against the pass, a medium that scatters refused, and
the same input rendering bit for bit alike."""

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


@pytest.mark.parametrize("where", ["world", "solid"])
def test_a_medium_that_scatters_is_refused(where: str):
  """A frame the transport renders in a scene whose medium scatters (the world's, or a solid's)
  raises before anything renders, naming the world or the instance and the material and
  sigma_s; without a color output (no transport) the same scene is accepted."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(name="floor", base_color=(0.6, 0.6, 0.55)))
  b.add_instance("box", size=(1.0, 1.0, 0.05), material=floor, path="/floor")
  fog = rw.Medium(sigma_a=(0.1, 0.1, 0.1), sigma_s=(0.5, 0.4, 0.3), g=0.2)
  if where == "world":
    b.set_world_medium(fog)
    want = ("world", "world medium")
  else:
    box = b.add_material(rw.Material(name="fog", transmission_weight=1.0, specular_ior=1.0))
    b.set_material_medium(box, fog)
    b.add_instance("box", size=(0.3, 0.3, 0.3), material=box, path="/fog", xform=np.c_[np.eye(3), [0.0, 0.0, 0.4]])
    want = ("/fog", "fog")
  gpu = rw.upload(b.build(), DEVICE)
  with pytest.raises(rw.scene.UnsupportedInputError, match=r"sigma_s \(0\.5, 0\.4, 0\.3\)") as err:
    rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(RES, RES), settings=_settings())
  assert (err.value.instance, err.value.material, err.value.field) == (*want, "sigma_s")
  depth = rw.Renderer(
    gpu, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(RES, RES), settings=_settings(outputs=rw.Outputs.of("depth"))
  )
  depth.close()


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
  graph box covering 0.4 of what lies behind, a thin pane and an absorbing, emitting cube: the
  same raw HDR bit for bit."""
  b, _mat = _medium_box(rw.Medium(sigma_a=(0.2, 0.3, 0.4), emission=(0.4, 0.3, 0.2)), half=0.2)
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
  """The same frame (a glass sphere, its paths branching into pending parents, over an absorbing,
  emitting cube) from one block of every sample and from blocks of 32 lanes: each sample's sums
  are its own, bit for bit."""
  from raywarp.core.kernels import transport  # noqa: PLC0415
  from raywarp.core.trace.optix import transport_run  # noqa: PLC0415

  b, _mat = _medium_box(rw.Medium(sigma_a=(0.2, 0.3, 0.4), emission=(0.4, 0.3, 0.2)))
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
