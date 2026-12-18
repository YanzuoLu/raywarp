"""Local EON contracts; these do not claim renderer integration or image acceptance."""

import math

import numpy as np
import numpy.typing as npt
import pytest
import warp as wp
from conftest import DOWN, render_host, required, whole_table

import raywarp as rw
from raywarp.core.kernels.abi import toggles as abi_toggles
from raywarp.core.shade.environment import ibl
from raywarp.core.shade.materials.material import Materials, RoughDiffuseMaterials, Surface, make_shading_lobes, material_type
from raywarp.core.shade.materials.openpbr_lobes import eon_albedo, eon_eval_split, eon_split
from raywarp.settings.openpbr import OpenPBR


@wp.func
def eon_eval(
  # In:
  rho: wp.vec3,
  roughness: float,
  wi: wp.vec3,
  wo: wp.vec3,
) -> wp.vec3:
  """EON BRDF without the incident cosine in the +Z frame, composed as the renderer does
  (`eon_split` once per view, `eon_eval_split` per light); zero roughness is Lambert's."""
  if roughness == 0.0:
    if wi[2] <= 0.0 or wo[2] <= 0.0:
      return wp.vec3(0.0)
    return rho * wp.static(1.0 / wp.pi)
  single, multi = eon_split(rho, roughness, wo[2])
  return eon_eval_split(single, multi, roughness, wi[2], wo[2], wp.dot(wi, wo))


@wp.kernel
def _evaluate(
  # In:
  directions: wp.array1d[wp.vec3],
  view: wp.vec3,
  color: wp.vec3,
  roughness: float,
  # Out:
  values: wp.array1d[wp.vec3],
  reverse: wp.array1d[wp.vec3],
):
  i = wp.tid()
  values[i] = eon_eval(color, roughness, directions[i], view)
  reverse[i] = eon_eval(color, roughness, view, directions[i])


def _integrate(color: tuple[float, float, float], roughness: float, mu: float) -> npt.NDArray[np.float64]:
  """Independent hemisphere quadrature, not the analytic albedo expression."""
  nodes, weights = np.polynomial.legendre.leggauss(64)
  z = (nodes + 1.0) / 2.0
  phi = (np.arange(128) + 0.5) * (2.0 * np.pi / 128)
  radius = np.sqrt(1.0 - z * z)
  directions = np.stack(
    (radius[:, None] * np.cos(phi), radius[:, None] * np.sin(phi), np.broadcast_to(z[:, None], (64, 128))), axis=-1
  ).reshape(-1, 3)
  incoming = wp.array(directions, dtype=wp.vec3, device="cpu")
  values = wp.empty(len(directions), dtype=wp.vec3, device="cpu")
  reverse = wp.empty_like(values)
  wp.launch(
    _evaluate,
    dim=len(directions),
    inputs=[incoming, wp.vec3(math.sqrt(1.0 - mu * mu), 0.0, mu), wp.vec3(*color), roughness],
    outputs=[values, reverse],
    device="cpu",
  )
  actual = values.numpy()
  np.testing.assert_allclose(actual, reverse.numpy(), rtol=2e-6, atol=2e-7)
  assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
  return np.sum(actual.reshape(64, 128, 3) * (weights * z)[:, None, None], axis=(0, 1)) * (np.pi / 128)


@pytest.mark.parametrize("roughness,mu", [(0.0, 1.0), (1e-7, 0.01), (0.4, 0.3), (1.0, 0.02), (1.0, 1.0)])
def test_eon_white_furnace_and_reciprocity(roughness: float, mu: float):
  np.testing.assert_allclose(_integrate((1.0, 1.0, 1.0), roughness, mu), 1.0, atol=3e-4)


@pytest.mark.parametrize("mu", [0.02, 0.3, 1.0])
def test_colored_directional_albedo_matches_quadrature(mu: float):
  color = (0.05, 0.4, 0.9)
  integrated = _integrate(color, 0.8, mu)
  analytic = eon_albedo(wp.vec3(*color), 0.8, mu)
  np.testing.assert_allclose(integrated, np.asarray(analytic), atol=2e-4)
  assert np.all(integrated <= np.array(color) + 1e-5)


def test_eon_zero_roughness_and_dark_side():
  color = wp.vec3(0.1, 0.4, 0.9)
  view = wp.vec3(0.0, 0.0, 1.0)
  np.testing.assert_array_equal(np.asarray(eon_eval(color, 0.0, view, view)), np.asarray(color * (1.0 / wp.pi)))
  assert eon_eval(color, 1.0, -view, view) == wp.vec3(0.0)
  assert np.all(np.isfinite(np.asarray(eon_albedo(color, 1.0, 0.0))))


# ---------------------------------------------------------------------------------------------
# Focused end-to-end EON activation, weighting and inactive-carrier checks.


def _scene(roughness: float, weight: float) -> rw.Scene:
  builder = rw.SceneBuilder()
  material = builder.add_material(
    rw.Material(
      base_color=(0.1, 0.4, 0.8),
      base_weight=weight,
      specular_weight=0.0,
      extras=rw.scene.OpenPbrExtras(base_diffuse_roughness=roughness),
    )
  )
  builder.add_instance("box", size=(2.0, 2.0, 0.1), material=material)
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, angle=0.0))
  return builder.build()


def _render(roughness: float, weight: float, mode: OpenPBR) -> rw.Renderer[None]:
  return render_host(
    _scene(roughness, weight),
    (0.0, 0.0, 2.0),
    fovy=0.1,
    res=2,
    settings={"openpbr": mode, "shadows.enabled": False, "lighting.camera_light": False},
  )


def test_inactive_carrier_and_forced_neutral_pixels():
  assert material_type(diffuse_roughness=False) is Materials
  assert material_type(diffuse_roughness=True) is RoughDiffuseMaterials
  off = _render(0.0, 1.0, OpenPBR(diffuse_roughness=False))
  forced = _render(0.0, 1.0, OpenPBR(diffuse_roughness=True))
  assert off.context().tables.diffuse_source is None
  assert forced.features.diffuse_roughness
  np.testing.assert_array_equal(required(off.outputs.hdr).numpy(), required(forced.outputs.hdr).numpy())


def test_diffuse_layer_weight_is_outside_nonlinear_eon():
  full = _render(1.0, 1.0, OpenPBR())
  half = _render(1.0, 0.5, OpenPBR())
  assert full.features.diffuse_roughness and half.features.diffuse_roughness
  np.testing.assert_allclose(
    required(half.outputs.hdr).numpy()[..., :3], required(full.outputs.hdr).numpy()[..., :3] * 0.5, rtol=2e-5, atol=1e-6
  )


def test_declared_zero_to_rough_change_is_world_local():
  settings = rw.RenderSettings(
    outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
    lighting=rw.settings.Lights(camera_light=False),
    shadows=rw.settings.Shadows(enabled=False),
  )
  renderer = rw.Renderer(
    rw.upload(_scene(0.0, 1.0), "cpu"),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=0.1)],
    resolution=(2, 2),
    settings=settings,
    per_world=rw.PerWorld(material=["base_diffuse_roughness"]),
  )
  renderer.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, *DOWN]]] * 2, np.float32))
  renderer.render()
  before = required(renderer.outputs.hdr).numpy().copy()
  values = renderer.per_world["material.base_diffuse_roughness"]
  values.assign(np.array([[0.0], [1.0]], np.float32))
  renderer.render()
  after = required(renderer.outputs.hdr).numpy()
  np.testing.assert_array_equal(after[0], before[0])
  assert np.max(np.abs(after[1, ..., :3] - before[1, ..., :3])) > 0.05


def test_mixed_substrate_omission_is_explicit():
  builder = rw.SceneBuilder()
  material = builder.add_material(
    rw.Material(
      extras=rw.scene.OpenPbrExtras(base_diffuse_roughness=1.0, subsurface_weight=0.5),
    )
  )
  builder.add_instance("box", size=(1.0, 1.0, 0.1), material=material)
  uploaded = rw.upload(builder.build(), "cpu")
  assert uploaded.report.dropped["gpu.material.base_diffuse_roughness(subsurface/transmission fallback)"] == 1
  assert uploaded.derive_inputs.diffuse_source[0, 1] == 0.0


def test_declared_roughness_reports_initially_smooth_mixed_substrate():
  builder = rw.SceneBuilder()
  material = builder.add_material(rw.Material(extras=rw.scene.OpenPbrExtras(subsurface_weight=0.5)))
  builder.add_instance("box", size=(2.0, 2.0, 0.1), material=material)
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, angle=0.0))
  renderer = rw.Renderer(
    rw.upload(builder.build(), "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=0.1)],
    resolution=(2, 2),
    settings=rw.RenderSettings(
      outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
      lighting=rw.settings.Lights(camera_light=False),
      shadows=rw.settings.Shadows(enabled=False),
    ),
    per_world=rw.PerWorld(material=["base_diffuse_roughness"]),
  )
  key = "gpu.material.base_diffuse_roughness(declared on subsurface/transmission fallback)"
  assert renderer.scene.report.dropped[key] == 1
  renderer.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, *DOWN]]], np.float32))
  renderer.render()
  before = required(renderer.outputs.hdr).numpy().copy()
  whole_table(renderer.per_world["material.base_diffuse_roughness"]).fill_(1.0)
  renderer.render()
  np.testing.assert_array_equal(required(renderer.outputs.hdr).numpy(), before)
  assert renderer.scene.report.dropped[key] == 1
  renderer.close()


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph replay")
@pytest.mark.parametrize("backend", ["software", "optix"])
def test_live_roughness_replays_without_rebinding(backend):
  from raywarp.core.pipeline.platform.device import device_caps

  if backend == "optix" and not device_caps("cuda:0").optix.available:
    pytest.skip("OptiX backend unavailable")
  renderer = rw.Renderer(
    rw.upload(_scene(0.0, 1.0), "cuda:0"),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=0.1)],
    resolution=(8, 8),
    settings=rw.RenderSettings(
      outputs=rw.Outputs(hdr=rw.settings.FloatOutput()),
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal=backend),
      lighting=rw.settings.Lights(camera_light=False),
      shadows=rw.settings.Shadows(enabled=False),
    ),
    per_world=rw.PerWorld(material=["base_diffuse_roughness"]),
  )
  try:
    renderer.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, *DOWN]]] * 2, np.float32))
    captured = renderer.capture(seed=31)
    before = required(renderer.outputs.hdr).numpy().copy()
    values = whole_table(renderer.per_world["material.base_diffuse_roughness"])
    pointer = values.ptr
    values.assign(np.array([[0.0], [1.0]], np.float32))
    captured.launch()
    replay = required(renderer.outputs.hdr).numpy().copy()
    assert values.ptr == pointer
    np.testing.assert_array_equal(replay[0], before[0])
    assert np.max(np.abs(replay[1, ..., :3] - before[1, ..., :3])) > 0.05
    renderer.render(seed=31)
    np.testing.assert_array_equal(required(renderer.outputs.hdr).numpy(), replay)
  finally:
    renderer.close()


_diffuse_lobes = make_shading_lobes(specular_curve=False, clearcoat=False, specular_layers=True, diffuse_roughness=True)


@wp.kernel
def _no_diffuse_substrate(
  # Model:
  dfg: wp.Texture2D,
  # In:
  metallic: float,
  specular_only: bool,
  # Out:
  result: wp.array1d[wp.vec4],
):
  surface = Surface()
  surface.base_color = wp.vec3(0.5)
  surface.perceptual_roughness = 0.5
  surface.reflectance = 0.5
  surface.metallic = metallic
  surface.specular_only = specular_only
  surface.alpha = 0.0  # opacity 1 - t of a fully transmissive layer
  surface.diffuse_roughness = 1.0
  surface.diffuse_base_weight = 1.0
  lobes = _diffuse_lobes(dfg, surface, 0.5)
  w = lobes.diffuse_single + lobes.diffuse_multi
  result[0] = wp.vec4(w[0], w[1], w[2], lobes.diffuse_roughness)


@pytest.mark.parametrize(("metallic", "specular_only", "roughness"), [(1.0, False, 0.0), (0.0, True, 1.0)])
def test_no_diffuse_substrate_has_no_eon_lobe(metallic, specular_only, roughness):
  # A metal has no EON lobe; a fully transmissive layer (opacity 0) keeps its lobe weighted by its
  # opacity 1 - t (OpenPBR's diffuse / transmission mix): zero weight.
  device = wp.get_device("cpu")
  result = wp.empty(1, dtype=wp.vec4, device=device)
  wp.launch(
    _no_diffuse_substrate,
    dim=1,
    inputs=[ibl.dfg_texture(device), metallic, specular_only],
    outputs=[result],
    device=device,
  )
  np.testing.assert_array_equal(result.numpy(), np.array([[0.0, 0.0, 0.0, roughness]], np.float32))


_full_lobes = make_shading_lobes(
  specular_curve=True,
  clearcoat=True,
  specular_layers=True,
  specular_weight=True,
  fuzz=True,
  specular_anisotropy=True,
  coat_layer=True,
  diffuse_roughness=False,
)


@wp.kernel
def _probe_metal_mix(
  dfg: wp.Texture2D,
  metallics: wp.array[float],
  spec_weight: float,
  reflectance: float,
  has_curve: bool,
  out_diffuse: wp.array[wp.vec3],
  out_f0: wp.array[wp.vec3],
  out_f90: wp.array[wp.vec3],
  out_ec: wp.array[wp.vec3],
  out_spec: wp.array[wp.vec3],
):
  i = wp.tid()
  s = Surface()
  s.bits = (
    abi_toggles.CLASS_MATERIALS
    | abi_toggles.CLASS_COAT
    | abi_toggles.CLASS_LAYERS
    | (abi_toggles.SCENE_SPECULAR_CURVE if has_curve else 0)
  )
  s.bits2 = abi_toggles.MAT_SPECULAR_WEIGHT
  s.base_color = wp.vec3(0.95, 0.75, 0.35)
  s.perceptual_roughness = 0.5
  s.reflectance = reflectance
  s.specular_weight = spec_weight
  s.metallic = metallics[i]
  s.has_specular_curve = has_curve
  s.f90 = wp.vec3(1.0)
  s.alpha = 1.0
  s.diffuse_base_weight = 1.0
  s.coat_nov = 0.2
  lobes = _full_lobes(dfg, s, 0.2)
  out_diffuse[i] = lobes.diffuse_color
  out_f0[i] = lobes.f0
  out_f90[i] = lobes.f90
  out_ec[i] = lobes.energy_comp
  out_spec[i] = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)


@pytest.mark.parametrize("spec_weight", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("has_curve", [False, True])
def test_metal_mix_fresnel_energy_conservation_and_continuity(spec_weight: float, has_curve: bool):
  """`_metal_mix` computes dielectric albedo with its own `f90_d` (no metallic grazing leak) and
  passes unweighted metal `f0_m` to `energy_compensation`, so `metallic -> 1` is continuous and
  compensated specular albedo scales linearly with `specular_weight` on pure metals."""
  device = wp.get_device("cpu")
  ms = wp.array([0.0, 0.5, 0.999, 1.0], dtype=float, device=device)
  diff = wp.empty(4, dtype=wp.vec3, device=device)
  f0 = wp.empty(4, dtype=wp.vec3, device=device)
  f90 = wp.empty(4, dtype=wp.vec3, device=device)
  ec = wp.empty(4, dtype=wp.vec3, device=device)
  spec = wp.empty(4, dtype=wp.vec3, device=device)
  reflectance = 0.5 * math.sqrt(spec_weight)
  wp.launch(
    _probe_metal_mix,
    dim=4,
    inputs=[ibl.dfg_texture(device), ms, spec_weight, reflectance, has_curve],
    outputs=[diff, f0, f90, ec, spec],
    device=device,
  )
  diff_np, f0_np, f90_np, ec_np, spec_np = diff.numpy(), f0.numpy(), f90.numpy(), ec.numpy(), spec.numpy()
  base = np.array([0.95, 0.75, 0.35], np.float32)
  # Continuity as metallic -> 1.0 across diffuse, f0, f90, and compensated specular albedo.
  np.testing.assert_allclose(diff_np[2], diff_np[3], atol=2e-3)
  np.testing.assert_allclose(f0_np[2], f0_np[3], atol=2e-3)
  np.testing.assert_allclose(f90_np[2], f90_np[3], atol=2e-3)
  np.testing.assert_allclose(spec_np[2], spec_np[3], atol=2e-3)
  if spec_weight > 0.0:
    np.testing.assert_allclose(ec_np[2], ec_np[3], atol=2e-3)
  # Pure metal: zero diffuse, f0 = base_color * spec_weight, energy_comp >= 1.
  np.testing.assert_allclose(diff_np[3], 0.0, atol=1e-6)
  np.testing.assert_allclose(f0_np[3], base * spec_weight, atol=1e-6)
  assert (ec_np[3] >= 1.0).all()
  # At spec_weight = 0 (index match), dielectric Fresnel is 0 -> diffuse = 0.5 * base.
  if spec_weight == 0.0:
    np.testing.assert_allclose(diff_np[1], 0.5 * base, atol=1e-5)
    np.testing.assert_allclose(spec_np, 0.0, atol=1e-6)


def test_material_lighting_and_layer_bugfixes():
  """Regression checks for: uncoupled `wrap`, coat darkening `coat_nov`, anisotropic
  `source_widening`, antiparallel half-vector guards, `lobe_remainder` coat/fuzz attenuation,
  and `layer.make_coverage`."""
  import dataclasses

  from raywarp.core.kernels import layer, lighting
  from raywarp.core.kernels.abi import rays, toggles
  from raywarp.core.kernels.abi.structs import EnvironmentArrays
  from raywarp.core.shade.lights import area as area_lights
  from raywarp.core.shade.lights import sources as light_sources
  from raywarp.core.shade.materials.material import Lobes

  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), coat_weight=1.0, coat_roughness=0.2))
  b.add_instance("box", size=(1.0, 1.0, 0.1), material=m)
  r = rw.Renderer(
    rw.upload(b.build(), "cpu"),
    nworld=1,
    cameras=[rw.CameraSpec()],
    resolution=(4, 4),
    settings=rw.RenderSettings(performance=rw.settings.Performance(traversal="software")),
  )
  f_aniso = dataclasses.replace(
    r.features,
    specular_anisotropy=True,
    clearcoat=True,
    specular_curve=True,
    specular_weight=True,
    fuzz=True,
    coat_layer=True,
    transparency=True,
    transmissive=True,
  )
  r.close()
  spec_eval = lighting._make_specular(f_aniso)
  bsdf_eval = lighting.make_bsdf_eval(f_aniso)
  cov_fn = layer.make_coverage(f_aniso, fold=False)

  @wp.kernel(module="unique")
  def _check(geo: rays.SoftwareGeometry, env: EnvironmentArrays, out: wp.array[float]):
    dfg = env.dfg_lut
    # 1. Uncoupled wrap (fuzz_weight == 0.0 still keeps wrap and wrap_tint).
    s = Surface()
    s.bits = toggles.CLASS_MATERIALS | toggles.CLASS_COAT | toggles.CLASS_LAYERS
    s.bits2 = toggles.MAT_SPECULAR_WEIGHT | toggles.LAYER_FUZZ
    s.base_color = wp.vec3(0.8)
    s.perceptual_roughness = 0.4
    s.reflectance = 0.5
    s.specular_weight = 1.0
    s.alpha = 1.0
    s.diffuse_base_weight = 1.0
    s.fuzz_weight = 0.0
    s.wrap = 0.6
    s.wrap_tint = wp.vec3(0.9, 0.3, 0.1)
    s.coat_nov = 0.8
    lobes_wrap = _full_lobes(dfg, s, 0.8)
    out[0] = lobes_wrap.wrap
    out[1] = lobes_wrap.wrap_tint[0]

    # 2. Coat darkening uses coat_nov (not base nov).
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.2
    s.coat_ior = 1.5
    s.coat_darkening = 1.0
    s.coat_openpbr = True
    s.coat_nov = 0.9
    lobes_front = _full_lobes(dfg, s, 0.15)
    s.coat_nov = 0.15
    lobes_graze = _full_lobes(dfg, s, 0.15)
    out[2] = lobes_front.coat_darkening[0]
    out[3] = lobes_graze.coat_darkening[0]

    # 3. Anisotropic direct source_widening lowers on-axis specular peak.
    an = Lobes()
    an.bits = toggles.CLASS_LAYERS
    an.bits2 = toggles.LAYER_ANISOTROPY
    an.f0 = wp.vec3(0.5)
    an.f90 = wp.vec3(1.0)
    an.energy_comp = wp.vec3(1.0)
    an.alpha = 0.1
    an.alpha_t = 0.05
    an.alpha_b = 0.2
    an.anisotropy = 0.75
    n = wp.vec3(0.0, 0.0, 1.0)
    an.tangent = wp.vec3(1.0, 0.0, 0.0)
    an.bitangent = wp.vec3(0.0, 1.0, 0.0)
    v = n
    narrow = spec_eval(an, v, 1.0, n, 1.0, n, 1.0, 1.0, 0.0)
    wide = spec_eval(an, v, 1.0, n, 1.0, n, 1.0, 1.0, 0.25)
    out[4] = narrow[0]
    out[5] = wide[0]

    # 4. Antiparallel half-vector guard (l == -v) stays finite in bsdf_eval and fuzz_toward.
    ap = bsdf_eval(an, n, v, 1.0, -v, 0.0, wp.vec3(1.0), 0.0)
    an.fuzz_weight = 1.0
    an.fuzz_alpha = 0.25
    an.fuzz_color = wp.vec3(1.0)
    an.fuzz_norm = 1.0
    fr = area_lights.Frame()
    fr.n = n
    fr.view = wp.vec3(1.0, 0.0, 0.0)
    # l = -fr.view with positive nol on grazing horizon? No, test exact antiparallel grazing:
    # nol > 0 with l + fr.view == 0 is impossible on upper hemisphere, so test near-antiparallel
    # (fr.view = (sqrt(1-e^2), 0, -e) or l = -fr.view in bsdf_eval + fuzz_toward).
    fz = area_lights.fuzz_toward(an, fr, wp.vec3(-1.0, 0.0, 1.0e-7))
    out[6] = wp.where(wp.isfinite(ap[0]) and wp.isfinite(fz[0]), 1.0, 0.0)

    # 5. lobe_remainder attenuates by coat_base_scale and under_fuzz.
    base_l = Lobes()
    base_l.diffuse_color = wp.vec3(0.8)
    base_l.spec_albedo = wp.vec3(0.05)
    base_l.energy_comp = wp.vec3(1.0)
    base_l.coat = 0.0
    base_l.coat_nov = 0.5
    base_l.coat_ior = 1.5
    base_l.coat_openpbr = True
    base_l.fuzz_weight = 0.0
    r_plain = light_sources.lobe_remainder(wp.vec3(1.0), base_l)
    coat_l = base_l
    coat_l.coat = 1.0
    coat_l.coat_albedo = 0.05
    coat_l.coat_color = wp.vec3(0.4, 0.4, 0.4)
    r_coat = light_sources.lobe_remainder(wp.vec3(1.0), coat_l)
    out[7] = r_plain[0]
    out[8] = r_coat[0]

    # 6. make_coverage includes specular_weight and clearcoat in reflected coverage.
    s_hi = Surface()
    s_hi.bits = toggles.CLASS_MATERIALS | toggles.CLASS_COAT | toggles.CLASS_LAYERS | toggles.SCENE_SPECULAR_CURVE
    s_hi.bits2 = toggles.MAT_SPECULAR_WEIGHT
    s_hi.base_color = wp.vec3(0.5)
    s_hi.perceptual_roughness = 0.2
    s_hi.reflectance = 0.5
    s_hi.specular_weight = 1.0
    s_hi.f90 = wp.vec3(1.0)
    s_hi.alpha = 0.0
    s_hi.specular_only = True
    s_hi.clearcoat = 1.0
    s_hi.clearcoat_roughness = 0.1
    s_hi.coat_ior = 1.5
    s_hi.coat_openpbr = True
    s_hi.coat_nov = 0.5
    s_lo = s_hi
    s_lo.specular_weight = 0.0
    s_lo.clearcoat = 0.0
    hit = rays.Hit()
    direction = wp.vec3(0.0, 0.8660254, -0.5)
    out[9] = cov_fn(geo, env, s_hi, n, direction, hit).reflected
    out[10] = cov_fn(geo, env, s_lo, n, direction, hit).reflected

  device = wp.get_device("cpu")
  geo = rays.SoftwareGeometry()
  env = EnvironmentArrays()
  env.dfg_lut = ibl.dfg_texture(device)
  out = wp.zeros(11, dtype=float, device=device)
  wp.launch(_check, dim=1, inputs=[geo, env], outputs=[out], device=device)
  v = out.numpy()
  assert v[0] == pytest.approx(0.6) and v[1] == pytest.approx(0.9)
  assert v[2] != pytest.approx(v[3])  # coat darkening depends on coat_nov
  assert v[4] > 0.0 and v[5] < v[4]  # anisotropic source_widening lowers peak
  assert v[6] == 1.0  # antiparallel half-vector finite
  assert v[8] < v[7]  # coat_base_scale attenuates remainder
  assert v[9] > v[10] + 0.05  # make_coverage accounts for specular_weight + clearcoat


def test_flex_layered_lobes_render():
  """Deformable cloth (`materials/flex.py`) evaluates layered clearcoat, fuzz, wrap, and
  anisotropy inputs."""
  import dataclasses

  from raywarp.core.kernels.abi import rays
  from raywarp.core.kernels.generic import concrete
  from raywarp.core.pipeline.gpu_scene.deformables import Deformables, Part
  from raywarp.core.shade.materials.flex import make_flex_surface
  from raywarp.core.shade.materials.material import LayeredMaterials
  from raywarp.core.trace import frame_structs
  from raywarp.scene.model.types import MaterialId

  b = rw.SceneBuilder()
  mat = rw.Material(
    base_color=(0.3, 0.4, 0.5),
    specular_weight=0.5,
    coat_weight=0.8,
    coat_roughness=0.2,
    coat_ior=1.5,
    extras=rw.scene.OpenPbrExtras(
      fuzz_weight=0.7,
      fuzz_color=(0.9, 0.8, 0.7),
      fuzz_roughness=0.4,
      specular_roughness_anisotropy=0.6,
    ),
    ext=rw.scene.RaywarpExt(wrap=0.45),
  )
  b.add_material(mat)
  b.add_instance("box", size=(0.1, 0.1, 0.1), xform=np.c_[np.eye(3), [10.0, 10.0, -10.0]], material=MaterialId(0))
  scene = rw.upload(b.build(), "cpu")
  verts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]], np.float32)
  faces = np.array([[0, 1, 2]], np.int32)
  part = Part(dim=2, vertadr=0, vertnum=3, radius=0.0, rgba=(1.0, 1.0, 1.0, 1.0), material=MaterialId(0), faces=faces)
  scene = dataclasses.replace(scene, deformables=Deformables.create([part], verts, device=wp.get_device("cpu")))
  r = rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=20.0)],
    resolution=(4, 4),
    settings=rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False),
      shadows=rw.settings.Shadows(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    ),
  )
  try:
    ctx = r.context()
    f = dataclasses.replace(r.features, flex_materials=True, textures=False)
    flex_fn = make_flex_surface(f)

    @wp.kernel(module="unique")
    @concrete(geo=rays.software_geometry_type(live_uv=False), mats=LayeredMaterials)
    def _eval_flex(geo: rays.SoftwareFields, mats: LayeredMaterials, out: wp.array[float]):
      hit = rays.Hit()
      hit.mesh_id = 0
      hit.normal = wp.vec3(0.0, 0.0, 1.0)
      surface, _n = flex_fn(geo, mats, 0, hit, wp.vec3(0.0), wp.vec3(0.0, 0.0, -1.0), 0.0)
      out[0] = surface.clearcoat
      out[1] = surface.clearcoat_roughness
      out[2] = surface.fuzz_weight
      out[3] = surface.wrap
      out[4] = surface.anisotropy

    frame = r.debug.frame()
    geo = frame_structs.geometry(ctx, frame)
    fp = rays.FlexPart()
    fp.rgba, fp.material, fp.uvadr = wp.vec4(1.0, 1.0, 1.0, 1.0), 0, -1
    geo.flex_part = wp.array([fp], dtype=rays.FlexPart, device="cpu")
    out = wp.zeros(5, dtype=float, device="cpu")
    wp.launch(_eval_flex, dim=1, inputs=[geo, frame_structs.materials(ctx, frame)], outputs=[out], device="cpu")
    v = out.numpy()
  finally:
    r.close()
  assert v[0] == pytest.approx(0.8, abs=0.01)
  assert v[1] == pytest.approx(0.2, abs=0.01)
  assert v[2] == pytest.approx(0.7, abs=0.01)
  assert v[3] == pytest.approx(0.45, abs=0.01)
  assert v[4] == pytest.approx(0.6, abs=0.01)
