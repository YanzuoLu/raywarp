"""Targeted regression tests for critical bugs fixed in Part 1 of the codebase sweep."""

from __future__ import annotations

import numpy as np
import warp as wp
from conftest import whole_table

import raywarp as rw
from raywarp._base.types import uv_xform
from raywarp.core.post.display import deferred
from raywarp.core.post.grading import color
from raywarp.core.post.sensor import effects as sensor_effects
from raywarp.core.shade.ao import contact
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import flood as light_flood
from raywarp.core.shade.lights import grid as light_grid
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.materials import maps, material, octahedral, texture, uv_maps
from raywarp.core.trace.accel import meshes as accel_meshes
from raywarp.core.trace.rays import camera


def test_degenerate_uv_jacobian_and_triangle_frame_are_finite() -> None:
  """Collinear / degenerate UVs return zero tangent/bitangent and finite UV offsets, never NaN."""

  @wp.kernel
  def run(
    t_out: wp.array1d[wp.vec3],
    b_out: wp.array1d[wp.vec3],
    uv_out: wp.array1d[wp.vec2],
  ) -> None:
    t0, b0, _ = texture.frame_from_uv_jacobian(
      wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 1.0, 0.0), wp.vec2(1.0, 1.0), wp.vec2(1.0, 1.0)
    )
    _uv, t1, b1, _ = texture.triangle_frame(
      wp.vec3(1.0, 0.0, 0.0),
      wp.vec3(0.0, 1.0, 0.0),
      0.3,
      0.3,
      wp.vec2(0.5, 0.5),
      wp.vec2(0.5, 0.5),
      wp.vec2(0.5, 0.5),
      wp.vec2(1.0, 1.0),
    )
    t_out[0] = t0
    b_out[0] = b0
    t_out[1] = t1
    b_out[1] = b1
    # Collinear & huge tangents in surface_to_uv must return finite zero.
    uv_out[0] = maps.surface_to_uv(wp.vec3(1.0, 0.0, 0.0), t0, b0)
    uv_out[1] = maps.surface_to_uv(wp.vec3(1.0, 0.0, 0.0), wp.vec3(1.0e20, 0.0, 0.0), wp.vec3(1.0e20, 0.0, 0.0))

  t_out = wp.zeros(2, dtype=wp.vec3, device="cpu")
  b_out = wp.zeros(2, dtype=wp.vec3, device="cpu")
  uv_out = wp.zeros(2, dtype=wp.vec2, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[t_out, b_out, uv_out], device="cpu")
  assert np.isfinite(t_out.numpy()).all() and np.isfinite(b_out.numpy()).all()
  assert np.isfinite(uv_out.numpy()).all()
  np.testing.assert_array_equal(t_out.numpy(), 0.0)
  np.testing.assert_array_equal(b_out.numpy(), 0.0)
  np.testing.assert_array_equal(uv_out.numpy(), 0.0)


def test_light_grid_bounds_keep_floor_under_ceiling_lights() -> None:
  """Positional ceiling lights at z=3.8 m do not clip a floor at z=0 m out of the light grid,
  while still clipping a distant 500 m backdrop."""
  # Room instances spanning [-5, 5] x [-5, 5] x [0, 4] plus a far backdrop at x=500.
  pos = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4.0], [500.0, 0.0, 0.0]], dtype=np.float32)
  radius = np.array([5.0, 5.0, 10.0], dtype=np.float32)
  boxes = light_flood.Boxes(
    active=np.ones(1, bool),
    directional=np.zeros(1, bool),
    centre=np.array([[0.0, 0.0, 3.8]], np.float64),
    extent=np.array([0.2], np.float64),
    reach=np.array([20.0], np.float64),
  )
  lo, hi = light_grid._bounds(pos, radius, boxes, cell=0.5)
  assert lo[2] <= 0.0 and hi[2] >= 4.0
  # Distant backdrop at x=500 is clipped by the light's 20 m reach.
  assert hi[0] < 30.0


def test_relight_store_linear_preserves_traced_delta_when_authored_nonzero() -> None:
  """`store_linear` on a `TRACED` world scales `traced_delta` by total power ratio when all
  authored channels are non-zero instead of zeroing `traced_delta`."""
  field = gi_relight.RelightField()
  field.counts = wp.vec3i(1, 1, 1)
  field.tiles = gi_relight.FACES
  field.origin = wp.vec3(0.0)
  field.inv_cell = wp.vec3(1.0)
  n = gi_relight.FACES  # 1 cell * 6 faces
  ratio = wp.ones((1, n), dtype=wp.vec3, device="cpu")
  traced_delta = wp.full((1, n), wp.vec3(0.5, 1.0, 0.25), dtype=wp.vec3, device="cpu")
  # Authored power is non-zero in all channels; world power doubled (2x) from base_power.
  authored_power = wp.array([[[10.0, 10.0, 10.0]]], dtype=wp.vec3, device="cpu")
  base_power = wp.array([[[10.0, 10.0, 10.0]]], dtype=wp.vec3, device="cpu")
  power = wp.array([[[20.0, 20.0, 20.0]]], dtype=wp.vec3, device="cpu")
  linear = wp.array([gi_relight.TRACED], dtype=wp.int32, device="cpu")
  gate = wp.zeros(1, dtype=int, device="cpu")
  ref_e = wp.zeros(n, dtype=wp.vec3, device="cpu")
  texels = wp.zeros((n, 1, 1, 4), dtype=wp.float16, device="cpu")
  delta_texels = wp.zeros((n, 1, 1, 4), dtype=wp.float16, device="cpu")
  wp.launch(
    gi_relight.store_linear,
    dim=(1, n),
    inputs=[field, ratio, ref_e, traced_delta, power, base_power, authored_power, linear, gate, 1.0],
    outputs=[texels, delta_texels],
    device="cpu",
  )
  got = delta_texels.numpy().astype(np.float32)
  # 2x power ratio doubles traced_delta (0.5, 1.0, 0.25) -> (1.0, 2.0, 0.5).
  for f in range(gi_relight.FACES):
    np.testing.assert_allclose(got[f, 0, 0, :3], [1.0, 2.0, 0.5], rtol=1e-2)


def test_sensor_per_world_exposure_and_no_global_handoffs(scene) -> None:
  """Non-deferred HDR sensor honors `PerWorld(env=['exposure'])`, deferred display allocates
  `Imaging.exposed` for `PerWorld(sensor=...)`, and no global `_HANDOFFS` dict exists."""
  assert not hasattr(deferred, "_HANDOFFS")
  xml = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <geom type="plane" size="5 5 0.1" rgba="0.5 0.5 0.5 1"/>
      <camera name="cam" pos="0 0 2" xyaxes="1 0 0 0 1 0" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  # 1. Non-deferred HDR sensor with PerWorld(env=["exposure"]): world 1 has 8x world 0's exposure.
  s = scene(
    xml,
    nworld=2,
    cam_res=(16, 16),
    per_world=rw.PerWorld(env=["exposure"]),
    outputs=rw.Outputs.of("rgb", "hdr"),
    **{"exposure.mode": "manual", "gi.enabled": False, "sensor.vignette": (-0.1, 0.0, 0.0)},
  )
  base_exp = float(whole_table(s.r.per_world["exposure"]).numpy()[0])
  whole_table(s.r.per_world["exposure"]).assign(np.array([0.25 * base_exp, 2.0 * base_exp], dtype=np.float32))
  s.render()
  rgb = s.rgb().astype(np.float32)
  assert rgb[1].mean() > rgb[0].mean() + 0.15, (
    f"per-world exposure ignored in HDR sensor: {rgb[0].mean()} vs {rgb[1].mean()}"
  )

  # 2. Deferred display with ONLY PerWorld(env=["sensor.vignette"]) (base sensor.color() is False).
  s2 = scene(
    xml,
    nworld=2,
    cam_res=(16, 16),
    per_world=rw.PerWorld(env=["sensor.vignette"]),
    outputs=rw.Outputs.of("rgb", "hdr"),
    **{"exposure.mode": "auto", "gi.enabled": False},
  )
  assert s2.r._imaging is not None
  assert s2.r._imaging.exposed.shape == (2, 16 * 16)


def test_coat_transmittance_zero_ior_is_finite() -> None:
  """`coat_transmittance` with `coat_ior == 0.0` clamps eta and never produces NaN."""

  @wp.kernel
  def run(out: wp.array1d[wp.vec3]) -> None:
    out[0] = material.coat_transmittance(wp.vec3(0.5, 0.8, 0.2), 0.0, 0.7, 0.5)

  out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[out], device="cpu")
  assert np.isfinite(out.numpy()).all()


def test_tube_distance_hits_far_inner_wall_through_open_end() -> None:
  """A ray entering an open cylinder end whose near root falls outside `[-half, half]` hits the
  far inner cylinder wall `t1` instead of missing."""

  @wp.kernel
  def run(out: wp.array1d[float]) -> None:
    light = punctual.Light()
    light.pos = wp.vec3(0.0, 0.0, 0.0)
    light.axis_x = wp.vec3(0.0, 0.0, 1.0)
    light.radius = 1.0
    light.half = wp.vec2(1.0, 0.0)
    # Start outside the +z open cap at (0.5, 0, 2.0), aimed obliquely through the opening toward
    # the far inner wall at (-1, 0, 0): near root has z > 1, far root lands inside [-1, 1].
    origin = wp.vec3(0.5, 0.0, 2.0)
    direction = wp.normalize(wp.vec3(-1.5, 0.0, -2.0))
    out[0] = visible_lights._tube_distance(light, origin, direction)

  out = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[out], device="cpu")
  assert float(out.numpy()[0]) > 0.0


def test_quat_z2vec_mujoco_wxyz_convention() -> None:
  """`quat_z2vec` returns `(w, x, y, z)` so `quat_to_mat(quat_z2vec(v)) @ (0, 0, 1) == v / |v|`
  for `+z`, `-z`, zero, and arbitrary directions."""

  @wp.kernel
  def run(vecs: wp.array1d[wp.vec3], quats: wp.array1d[wp.quat], mapped: wp.array1d[wp.vec3]) -> None:
    i = wp.tid()
    q = accel_meshes.quat_z2vec(vecs[i])
    quats[i] = q
    mapped[i] = accel_meshes.quat_to_mat(q) @ wp.vec3(0.0, 0.0, 1.0)

  vecs = wp.array([(0, 0, 1), (0, 0, -1), (0, 0, 0), (1, 0, 0), (0, 1, -1)], dtype=wp.vec3, device="cpu")
  quats = wp.zeros(5, dtype=wp.quat, device="cpu")
  mapped = wp.zeros(5, dtype=wp.vec3, device="cpu")
  wp.launch(run, dim=5, inputs=[vecs], outputs=[quats, mapped], device="cpu")
  q_np, m_np = quats.numpy(), mapped.numpy()
  np.testing.assert_allclose(q_np[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(q_np[1], [0.0, 1.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(m_np[0], [0.0, 0.0, 1.0], atol=1e-6)
  np.testing.assert_allclose(m_np[1], [0.0, 0.0, -1.0], atol=1e-6)
  np.testing.assert_allclose(m_np[2], [0.0, 0.0, 1.0], atol=1e-6)
  np.testing.assert_allclose(m_np[3], [1.0, 0.0, 0.0], atol=1e-6)
  np.testing.assert_allclose(m_np[4], [0.0, np.sqrt(0.5), -np.sqrt(0.5)], atol=1e-6)


def test_detail_normal_transform_rotates_and_reflects_without_scaling() -> None:
  """`_transform_detail_normal` transforms detail `(x, y)` under rotation and mirror while keeping
  uniform tiling scale invariant."""

  @wp.kernel
  def run(out: wp.array1d[wp.vec3]) -> None:
    d = wp.vec3(0.6, 0.2, 0.7745967)
    # 0: uniform 8x tiling -> unchanged
    out[0] = uv_maps._transform_detail_normal(uv_xform(8.0, 0.0, 0.0, 0.0, 8.0, 0.0), d)
    # 1: 90 deg rotation u'=-v, v'=u -> (-d_y, d_x, d_z)
    out[1] = uv_maps._transform_detail_normal(uv_xform(0.0, -1.0, 0.0, 1.0, 0.0, 0.0), d)
    # 2: horizontal mirror u'=-u, v'=v -> (-d_x, d_y, d_z)
    out[2] = uv_maps._transform_detail_normal(uv_xform(-1.0, 0.0, 0.0, 0.0, 1.0, 0.0), d)
    # 3: singular transform -> unchanged, finite
    out[3] = uv_maps._transform_detail_normal(uv_xform(0.0, 0.0, 0.0, 0.0, 0.0, 0.0), d)

  out = wp.zeros(4, dtype=wp.vec3, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[out], device="cpu")
  got = out.numpy()
  assert np.isfinite(got).all()
  np.testing.assert_allclose(got[0], [0.6, 0.2, 0.7745967], atol=1e-6)
  np.testing.assert_allclose(got[1], [-0.2, 0.6, 0.7745967], atol=1e-6)
  np.testing.assert_allclose(got[2], [-0.6, 0.2, 0.7745967], atol=1e-6)
  np.testing.assert_allclose(got[3], [0.6, 0.2, 0.7745967], atol=1e-6)


def test_degenerate_ellipsoid_distort_spherical_rect_and_oct_encode() -> None:
  """Zero-axis ellipsoid AO, zero radial denominator in `camera.distort`, degenerate rect light in
  `spherical_rect`, and zero-vector `oct_encode` all stay finite with zero NaN."""

  @wp.kernel
  def run(
    ao_out: wp.array1d[float],
    inside_out: wp.array1d[int],
    dist_out: wp.array1d[wp.vec2],
    rect_out: wp.array1d[wp.vec3],
    oct_out: wp.array1d[wp.vec2],
  ) -> None:
    ao_out[0] = contact.ellipsoid_occlusion(wp.vec3(1.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.5, 0.0, 0.5))
    inside_out[0] = int(contact._inside(wp.static(contact.KIND_ELLIPSOID), wp.vec3(0.1, 0.0, 0.0), wp.vec3(0.5, 0.0, 0.5)))
    k = camera.lens_coefficients(0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    dist_out[0] = camera.distort(k, 1.0, 0.0)
    sr = area_lights.spherical_rect(wp.vec3(0.0, 0.0, 0.0), wp.vec3(0.0, 0.0, 2.0), wp.vec3(0.0), wp.vec3(0.0, 1.0, 0.0))
    rect_out[0] = area_lights.sample_rect(sr, wp.vec2(0.5, 0.5))
    oct_out[0] = octahedral.oct_encode(wp.vec3(0.0, 0.0, 0.0))

  ao_out = wp.zeros(1, dtype=float, device="cpu")
  inside_out = wp.zeros(1, dtype=int, device="cpu")
  dist_out = wp.zeros(1, dtype=wp.vec2, device="cpu")
  rect_out = wp.zeros(1, dtype=wp.vec3, device="cpu")
  oct_out = wp.zeros(1, dtype=wp.vec2, device="cpu")
  wp.launch(run, dim=1, inputs=[], outputs=[ao_out, inside_out, dist_out, rect_out, oct_out], device="cpu")
  assert float(ao_out.numpy()[0]) == 0.0
  assert int(inside_out.numpy()[0]) == 0
  assert np.isfinite(dist_out.numpy()).all()
  assert np.isfinite(rect_out.numpy()).all()
  np.testing.assert_array_equal(oct_out.numpy()[0], [0.0, 0.0])


def test_extreme_and_inf_hdr_tonemaps_and_sensor_noise_stay_bright_finite() -> None:
  """`+inf` and `1e30` HDR inputs map cleanly to bright white (not NaN/black) across all tone
  mappers and `shot_read_noise_hdr`."""

  @wp.kernel
  def run(
    inp: wp.array1d[wp.vec3],
    aces_out: wp.array1d[wp.vec3],
    rtx_out: wp.array1d[wp.vec3],
    pbr_out: wp.array1d[wp.vec3],
    agx_out: wp.array1d[wp.vec3],
    noise_out: wp.array1d[float],
  ) -> None:
    i = wp.tid()
    c = inp[i]
    aces_out[i] = color.display_transform(c, wp.static(int(color.ToneMapper.ACES)))
    rtx_out[i] = color.display_transform(c, wp.static(int(color.ToneMapper.ACES_RTX)))
    pbr_out[i] = color.display_transform(c, wp.static(int(color.ToneMapper.PBR_NEUTRAL)))
    agx_out[i] = color.display_transform(c, wp.static(int(color.ToneMapper.AGX)))
    v, _s = sensor_effects.shot_read_noise_hdr(c[0], wp.vec2(10000.0, 2.0), -1.0, wp.uint32(12345))
    noise_out[i] = v

  vals = np.array([[np.inf, np.inf, np.inf], [1.0e30, 1.0e30, 1.0e30]], dtype=np.float32)
  inp = wp.array(vals, dtype=wp.vec3, device="cpu")
  outs = [wp.zeros(2, dtype=wp.vec3, device="cpu") for _ in range(4)]
  noise_out = wp.zeros(2, dtype=float, device="cpu")
  wp.launch(run, dim=2, inputs=[inp], outputs=[*outs, noise_out], device="cpu")
  for arr in outs:
    got = arr.numpy()
    assert np.isfinite(got).all()
    assert (got > 0.9).all(), f"extreme/inf HDR turned dark: {got}"
  n_got = noise_out.numpy()
  assert np.isfinite(n_got).all() and (n_got > 1.0e10).all()


def test_flex_surface_decouples_clearcoat_and_unlit_from_specular_weight() -> None:
  """`Materials` carries `material_shading` on all carriers so flex materials evaluate clearcoat,
  specular curve, and unlit emission even when `Features.specular_weight` is False."""
  for cls in (
    material.Materials,
    material.RoughDiffuseMaterials,
    material.WeightedMaterials,
    material.RoughWeightedMaterials,
    material.LayeredMaterials,
  ):
    assert hasattr(cls(), "material_shading")
