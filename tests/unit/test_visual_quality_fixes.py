"""Regression tests for the 7 visual-quality, GI, optics, and deformable shading fixes."""

from __future__ import annotations

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.kernels import reflections
from raywarp.core.kernels.abi.structs import lens_coefficients
from raywarp.core.pipeline.gpu_scene.deformables import Deformables, Part
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.lights import ltc
from raywarp.core.shade.materials import brdf, evaluate, material, uv
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.trace.accel.deformable_bvh import DeformableBvhs
from raywarp.core.trace.rays import camera
from raywarp.scene import Camera
from raywarp.scene.liquid import LiquidMesher, LiquidMesherConfig


@wp.kernel
def _test_clamp_axis_kernel(
  walls: wp.vec4,
  cell_a: float,
  axis: int,
  q_s: float,
  q_b: float,
  out: wp.array[float],
):
  out[0] = gi_cube._clamp_axis(walls, cell_a, axis, q_s, q_b)


def test_gi_clamp_axis_never_backs_behind_q_s() -> None:
  """`_clamp_axis` step 2 must never teleport `q_out` backwards past `q_s` into solid interior."""
  # Encode d_back = 0.2 (low byte for +sign) and d_fwd = 1.0 (high byte = 255) on axis 2.
  raw_z = (255 << 8) | int(round(0.2 * gi_cube.WALL_STEPS))
  walls = wp.vec4(1.0, 1.0, float(raw_z) / 65535.0, 0.0)
  out = wp.zeros(1, dtype=float, device="cpu")
  # Sloped sofa / curtain geometry: q_s = 17.17 -> q_b = 18.14, cell_a = 17.5 -> wall_pos = 17.3.
  wp.launch(_test_clamp_axis_kernel, dim=1, inputs=[walls, 17.5, 2, 17.17, 18.14], outputs=[out], device="cpu")
  q_out = float(out.numpy()[0])
  assert q_out >= 17.17, f"_clamp_axis pushed backwards past q_s=17.17: got {q_out}"
  assert q_out < 17.3, f"_clamp_axis failed to stop before wall_pos=17.3: got {q_out}"
  assert gi_kernels.MIN_FRONT == 0.30


@wp.kernel
def _test_ao_trilinear_kernel(
  ao_vol: wp.array4d[wp.uint8],
  c: gi_cube.Cube,
  q: wp.vec3,
  direction: wp.vec3,
  out: wp.array[float],
):
  out[0] = gi_cube.directional_ao_at(ao_vol, c, q, direction)


def test_gi_directional_ao_trilinear() -> None:
  """`directional_ao_at` smoothly interpolates across surrounding `ao_vol` texels."""
  ao_np = np.zeros((2, 2, 2, 6), dtype=np.uint8)
  ao_np[:, :, 1, 0] = 255  # +X face bright on i=1, dark on i=0
  ao_vol = wp.array(ao_np, dtype=wp.uint8, device="cpu")
  c = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 1, wp.get_device("cpu")).struct
  out = wp.zeros(1, dtype=float, device="cpu")
  # Halfway between texel centres i=0 (0.5) and i=1 (1.5) -> q.x = 1.0 -> exact 0.5 average.
  wp.launch(
    _test_ao_trilinear_kernel,
    dim=1,
    inputs=[ao_vol, c, wp.vec3(1.0, 0.5, 0.5), wp.vec3(1.0, 0.0, 0.0)],
    outputs=[out],
    device="cpu",
  )
  np.testing.assert_allclose(float(out.numpy()[0]), 0.5, atol=1e-4)


@wp.kernel
def _test_ltc_ellipse_kernel(
  centers: wp.array[wp.vec3],
  v1s: wp.array[wp.vec3],
  v2s: wp.array[wp.vec3],
  out: wp.array[float],
):
  i = wp.tid()
  out[i] = ltc.ellipse_integral(centers[i], v1s[i], v2s[i])


def test_ltc_jacobi_near_circular_no_cancellation_spike() -> None:
  """Branchless 2x2 Jacobi SVD in `ellipse_integral` stays bounded near circularity."""
  # Near-circular tilted ellipses where `d11 ≈ d22` and `d12` is small (~1e-4 .. 1e-2):
  # old `tr - 2*det` eigensolver cancelled in float32 and spiked form_factor 100x.
  epsilons = [0.0, 1e-7, 1e-5, 2e-4, 1e-3, 5e-3, 2e-2]
  centers = [wp.vec3(0.0, 0.0, 2.0) for _ in epsilons]
  v1s = [wp.vec3(0.5, 0.0, 0.0) for _ in epsilons]
  v2s = [wp.vec3(e, 0.5, 0.0) for e in epsilons]
  out = wp.zeros(len(epsilons), dtype=float, device="cpu")
  wp.launch(
    _test_ltc_ellipse_kernel,
    dim=len(epsilons),
    inputs=[
      wp.array(centers, dtype=wp.vec3, device="cpu"),
      wp.array(v1s, dtype=wp.vec3, device="cpu"),
      wp.array(v2s, dtype=wp.vec3, device="cpu"),
    ],
    outputs=[out],
    device="cpu",
  )
  vals = out.numpy()
  assert np.all(np.isfinite(vals))
  # Exact disk on axis at z=2, r=0.5 has form factor r^2 / (r^2 + z^2) = 0.25 / 4.25 ≈ 0.05882.
  np.testing.assert_allclose(vals, 0.25 / 4.25, rtol=1e-2, atol=1e-3)


@wp.kernel
def _test_undistort_valid_kernel(
  k: lens_coefficients,
  pts: wp.array[wp.vec2],
  out_u: wp.array[wp.vec2],
  out_ok: wp.array[wp.int32],
):
  i = wp.tid()
  u, ok = camera.undistort_valid(k, pts[i][0], pts[i][1])
  out_u[i] = u
  out_ok[i] = 1 if ok else 0


@wp.kernel
def _test_cmj_lens_kernel(subdiv: wp.int32, out: wp.array[wp.vec2]):
  i = wp.tid()
  sx = i % subdiv
  sy = i // subdiv
  out[i] = camera._lens_sample_uv(17, 29, subdiv, sx, sy, wp.uint32(0))


def test_opencv_undistort_valid_rejects_fold_and_cmj_lens_stratified() -> None:
  """`undistort_valid` rejects folded corners (`dr_camera_distortion_16w`) and accepts inner points;
  `_lens_sample_uv` covers all `subdiv x subdiv` 2D strata once."""
  # Strong barrel distortion from `dr_camera_distortion_16w`: k1=-0.42, k2=0.09, k3=-0.018.
  k = lens_coefficients(-0.42, 0.09, 0.0, 0.0, -0.018, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
  pts = wp.array([wp.vec2(0.15, 0.10), wp.vec2(0.625, 0.625)], dtype=wp.vec2, device="cpu")
  out_u = wp.zeros(2, dtype=wp.vec2, device="cpu")
  out_ok = wp.zeros(2, dtype=wp.int32, device="cpu")
  wp.launch(_test_undistort_valid_kernel, dim=2, inputs=[k, pts], outputs=[out_u, out_ok], device="cpu")
  assert int(out_ok.numpy()[0]) == 1
  assert int(out_ok.numpy()[1]) == 0

  # CMJ stratified aperture check for 4x4 = 16 samples.
  subdiv = 4
  samples = wp.zeros(subdiv * subdiv, dtype=wp.vec2, device="cpu")
  wp.launch(_test_cmj_lens_kernel, dim=subdiv * subdiv, inputs=[subdiv], outputs=[samples], device="cpu")
  uvs = samples.numpy()
  assert np.all((uvs >= 0.0) & (uvs < 1.0))
  cells = np.floor(uvs * subdiv).astype(np.int32)
  unique_cells = {(int(c[0]), int(c[1])) for c in cells}
  assert len(unique_cells) == subdiv * subdiv


def test_liquid_mesher_taubin_and_tir_fallback() -> None:
  """`LiquidMesher` Taubin + Newton iso-projection yields smooth unit normals and a glass sphere
  never drops grazing TIR rays to black."""
  rng = np.random.default_rng(7)
  pts = rng.normal(0.0, 0.12, size=(120, 3)).astype(np.float32)
  pts /= np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1.0)
  mesher = LiquidMesher(
    LiquidMesherConfig(
      grid_min=(-0.35, -0.35, -0.35),
      grid_max=(0.35, 0.35, 0.35),
      voxel_size=0.04,
      particle_radius=0.06,
    ),
    device="cpu",
  )
  mesh = mesher.update(pts)
  verts, tris, norms = mesh.to_numpy()
  assert len(verts) > 20 and len(tris) > 20
  norm_lens = np.linalg.norm(norms, axis=1)
  np.testing.assert_allclose(norm_lens, 1.0, atol=1e-4)
  assert np.all(np.isfinite(verts))

  # High-IOR solid glass sphere with `max_layers=2` under bright background: TIR fallback prevents
  # pure-black trapped pixels inside the silhouette.
  b = rw.SceneBuilder()
  glass = b.add_material(rw.Material(base_color=(1.0, 1.0, 1.0), transmission_weight=1.0, specular_ior=2.0))
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), xform=np.eye(4, dtype=np.float32), material=glass)
  # Camera at (0, -1.5, 0) looking along +Y toward the origin (+X right, +Z up, -Z_cam = +Y).
  cam_xform = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, -1.5], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
  b.add_camera("cam", Camera(focal_length=35.0, xform=cam_xform))
  gpu = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    # Requesting split AOVs exercises Wavefront `shade_primary` + `shade_layer` (`is_last_iter`).
    outputs=rw.Outputs.of("hdr", "direct", "indirect"),
    performance=rw.settings.Performance(traversal="software"),
    transparency=rw.settings.Transparency(enabled=True, max_layers=2),
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False, background_color=(0.8, 0.8, 0.8)),
    exposure=rw.settings.Exposure(mode="manual", ev100=0.0),
  )
  with rw.Renderer(gpu, nworld=1, resolution=(24, 24), settings=settings) as r:
    r.render()
    hdr_out = r.outputs.hdr
    assert hdr_out is not None
    hdr = hdr_out.numpy()[0]
    assert float(hdr.min()) > 0.05, f"Trapped TIR dropped glass pixels to black: min={hdr.min()}"


@wp.kernel
def _unpack_one(arr: wp.array[wp.uint32], idx: int, out: wp.array[wp.vec3]):
  out[0] = unpack_unit(arr[idx])


def test_deformable_smooth_normals_dim2_and_dim3() -> None:
  """`DeformableBvhs` generates smooth packed octahedral corner normals for both dim=2 and dim=3."""
  sheet_v = np.array(
    [
      [-0.5, -0.5, 0.0],
      [0.0, -0.5, 0.25],
      [0.5, -0.5, 0.0],
      [-0.5, 0.5, 0.0],
      [0.0, 0.5, 0.25],
      [0.5, 0.5, 0.0],
    ],
    dtype=np.float32,
  )
  sheet_f = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4]], dtype=np.int32)
  sheet_b = np.array([[0, 1], [1, 2], [2, 5], [5, 4], [4, 3], [3, 0]], dtype=np.int32)
  oct_v = np.array(
    [[0, 0, 1], [1, 0, 0], [0, 1, 0], [-1, 0, 0], [0, -1, 0], [0, 0, -1]],
    dtype=np.float32,
  ) * 0.3 + np.array([1.2, 0.0, 0.0], dtype=np.float32)
  oct_f = np.array(
    [
      [0, 1, 2],
      [0, 2, 3],
      [0, 3, 4],
      [0, 4, 1],
      [5, 2, 1],
      [5, 3, 2],
      [5, 4, 3],
      [5, 1, 4],
    ],
    dtype=np.int32,
  )
  verts = np.concatenate([sheet_v, oct_v])
  parts_spec = [
    Part(dim=2, vertadr=0, vertnum=len(sheet_v), radius=0.02, rgba=(0.8, 0.3, 0.2, 1.0), faces=sheet_f, borders=sheet_b),
    Part(dim=3, vertadr=len(sheet_v), vertnum=len(oct_v), radius=0.0, rgba=(0.2, 0.6, 0.8, 1.0), faces=oct_f),
  ]
  dev = wp.get_device("cpu")
  deforms = Deformables.create(parts_spec, verts, device=dev)
  bvhs = DeformableBvhs(deforms, 1, device=dev)
  parts = bvhs.parts.numpy()
  assert int(parts[0]["normaladr"]) == 0
  assert int(parts[1]["normaladr"]) > 0
  packed = bvhs.normals.numpy()
  # Unpack corner normal of dim=3 octahedron apex (vertex 0): smooth normal should be (0, 0, 1).
  oct_adr = int(parts[1]["normaladr"])
  tmp = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_unpack_one, dim=1, inputs=[bvhs.normals, oct_adr], outputs=[tmp], device=dev)
  np.testing.assert_allclose(tmp.numpy()[0], [0.0, 0.0, 1.0], atol=1e-2)
  assert len(packed) >= oct_adr + len(oct_f) * 3


@wp.kernel
def _test_aniso_aa_and_bent_kernel(
  out_alpha: wp.array[wp.vec2],
  out_bent: wp.array[wp.vec3],
  out_clamp: wp.array[wp.vec3],
  out_vn: wp.array[wp.vec3],
):
  # 1. Anisotropic specular AA applied after split preserves narrow axis variance.
  s = material.Surface()
  s.perceptual_roughness = 0.2
  s.anisotropy = 0.88
  s.tangent = wp.vec3(1.0, 0.0, 0.0)
  s.bitangent = wp.vec3(0.0, 1.0, 0.0)
  s = evaluate._specular_aa(s, 0.5, False)
  lobes = material.Lobes()
  lobes.alpha = s.perceptual_roughness * s.perceptual_roughness
  lobes.perceptual_roughness = s.perceptual_roughness
  lobes = material._anisotropic_lobe(s, lobes)
  out_alpha[0] = wp.vec2(lobes.alpha_t, lobes.alpha_b)
  # 2. Normalized bent normal is unit-length even at oblique view.
  out_bent[0] = brdf.anisotropic_bent_normal(
    wp.normalize(wp.vec3(0.1, 0.99, 0.1)),
    wp.vec3(0.0, 0.0, 1.0),
    wp.vec3(1.0, 0.0, 0.0),
    wp.vec3(0.0, 1.0, 0.0),
    0.8,
    0.3,
  )
  # 3. VNDF soft clamp: identity at lum=2.0, soft-clamped below lum=10.0 at firefly lum=1000.0.
  out_clamp[0] = reflections.soft_clamp_vndf(wp.vec3(2.0, 2.0, 2.0), 1.0)
  out_clamp[1] = reflections.soft_clamp_vndf(wp.vec3(1000.0, 500.0, 250.0), 1.0)
  # 4. Relaxed uv.vertex_normal preserves 60-deg smooth normal (dot=0.5 > 0.1).
  out_vn[0] = uv.vertex_normal(wp.vec3(0.8660254, 0.0, 0.5), wp.vec3(0.0, 0.0, 1.0))


def test_anisotropic_aa_after_split_bent_normal_and_vndf_clamp() -> None:
  """Anisotropic AA widens `(alpha_t, alpha_b)` in quadrature after split; `bent` is unit length;
  VNDF soft-clamp is identity below knee and caps fireflies below 10.0."""
  out_alpha = wp.zeros(1, dtype=wp.vec2, device="cpu")
  out_bent = wp.zeros(1, dtype=wp.vec3, device="cpu")
  out_clamp = wp.zeros(2, dtype=wp.vec3, device="cpu")
  out_vn = wp.zeros(1, dtype=wp.vec3, device="cpu")
  wp.launch(_test_aniso_aa_and_bent_kernel, dim=1, inputs=[], outputs=[out_alpha, out_bent, out_clamp, out_vn], device="cpu")
  at, ab = out_alpha.numpy()[0]
  # Geometric variance k2 = 2 * 0.15 * 0.25 = 0.075 -> sqrt(k2) ≈ 0.2738 > 0.25 on BOTH axes!
  assert ab > 0.25, f"Narrow anisotropic axis AA was crushed: alpha_b={ab}"
  assert at >= ab
  np.testing.assert_allclose(np.linalg.norm(out_bent.numpy()[0]), 1.0, atol=1e-5)
  np.testing.assert_allclose(out_clamp.numpy()[0], [2.0, 2.0, 2.0], atol=1e-5)
  firefly = out_clamp.numpy()[1]
  lum = 0.2126 * firefly[0] + 0.7152 * firefly[1] + 0.0722 * firefly[2]
  assert 5.0 < lum < 10.0, f"VNDF firefly luminance out of expected soft-clamp range: {lum}"
  np.testing.assert_allclose(out_vn.numpy()[0], [0.8660254, 0.0, 0.5], atol=1e-5)
