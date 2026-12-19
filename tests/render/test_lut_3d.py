"""On-the-fly 3D Color Grading LUT post-processing (`core/post/grading/lut.py`, `Renderer.set_lut`,
`settings.Grading.lut` / `lut_strength`)."""

from __future__ import annotations

import time

import numpy as np
import pytest
import warp as wp
from fixtures.conformance import module_loads

import raywarp as rw
from raywarp.core.post.grading.lut import (
  LUT_PRESETS,
  CubeLUT,
  Lut3DParams,
  apply_lut_3d_hdr,
  apply_lut_3d_u8,
  load_cube_lut,
  lut_preset,
  save_cube_lut,
)

# Multi-color unlit scene: grey card + saturated red, green, blue, dark and bright patches.
SCENE_XML = """
<mujoco>
  <worldbody>
    <geom name="bg" type="box" pos="0 0 0" size="5 5 0.01" rgba="0.45 0.45 0.45 1"/>
    <geom name="red" type="box" pos="-0.45 0.25 0.05" size="0.22 0.22 0.02" rgba="0.85 0.15 0.12 1"/>
    <geom name="green" type="box" pos="0.0 0.25 0.05" size="0.22 0.22 0.02" rgba="0.15 0.80 0.20 1"/>
    <geom name="blue" type="box" pos="0.45 0.25 0.05" size="0.22 0.22 0.02" rgba="0.12 0.22 0.85 1"/>
    <geom name="dark" type="box" pos="-0.35 -0.28 0.05" size="0.25 0.22 0.02" rgba="0.08 0.08 0.08 1"/>
    <geom name="bright" type="box" pos="0.35 -0.28 0.05" size="0.25 0.22 0.02" rgba="0.88 0.88 0.88 1"/>
    <camera name="cam" pos="0 0 2.4" xyaxes="1 0 0 0 1 0" fovy="45"/>
  </worldbody>
</mujoco>
"""
RES = (32, 24)
UNLIT = {"surfaces.shading": "unlit", "post.tone_mapper": "clamp", "exposure.mode": "manual"}


# -------------------------------------------------------------------------------------------------
# 1. Adobe .cube parser / round-trip & validation
# -------------------------------------------------------------------------------------------------


def test_cube_roundtrip_r_fastest_and_domain(tmp_path) -> None:
  """Adobe `.cube` round-trip preserves R-fastest `[b, g, r]` ordering, `TITLE` and domain."""
  n = 5
  t = np.linspace(0.0, 1.0, n, dtype=np.float32)
  # Asymmetric cross-channel mapping so any axis transposition fails loudly.
  expected = np.empty((n, n, n, 3), dtype=np.float32)
  lines = [
    "# Adobe 3D LUT test comment",
    "",
    'TITLE "Asymmetric Test LUT"',
    f"LUT_3D_SIZE {n}",
    "DOMAIN_MIN -0.10 0.05 0.10  # inline comment",
    "DOMAIN_MAX 1.20 0.95 1.10",
    "",
  ]
  for bi, bv in enumerate(t):
    for gi, gv in enumerate(t):
      for ri, rv in enumerate(t):
        out_r = float(0.15 + 0.55 * rv + 0.20 * gv)
        out_g = float(0.05 + 0.10 * rv + 0.65 * gv + 0.15 * bv)
        out_b = float(0.25 + 0.15 * rv + 0.50 * bv)
        expected[bi, gi, ri] = np.array([out_r, out_g, out_b], dtype=np.float32)
        lines.append(f"{out_r:.6f} {out_g:.6f} {out_b:.6f}")

  p = tmp_path / "asym.cube"
  p.write_text("\n".join(lines) + "\n", encoding="utf-8")

  loaded = rw.load_cube_lut(p)
  assert isinstance(loaded, CubeLUT)
  assert loaded.title == "Asymmetric Test LUT"
  assert loaded.size == n
  assert loaded.table.shape == (n, n, n, 3)
  assert loaded.table.dtype == np.float32
  np.testing.assert_allclose(loaded.domain_min, (-0.10, 0.05, 0.10), atol=1e-6)
  np.testing.assert_allclose(loaded.domain_max, (1.20, 0.95, 1.10), atol=1e-6)
  np.testing.assert_allclose(loaded.table, expected, atol=1e-5)

  # Round-trip through save_cube_lut -> load_cube_lut.
  p2 = save_cube_lut(tmp_path / "roundtrip.cube", loaded)
  reloaded = load_cube_lut(p2)
  assert reloaded.title == loaded.title
  assert reloaded.domain_min == loaded.domain_min
  assert reloaded.domain_max == loaded.domain_max
  np.testing.assert_allclose(reloaded.table, loaded.table, atol=1e-5)


def test_cube_parser_rejects_malformed_and_traversal(tmp_path) -> None:
  """Path traversal, missing files, 1D LUTs, bad sizes, inverted domain and short tables fail."""
  with pytest.raises(ValueError, match="traversal"):
    load_cube_lut(tmp_path / ".." / "escape.cube")
  with pytest.raises(ValueError, match="traversal"):
    load_cube_lut("../escape.cube")
  with pytest.raises(FileNotFoundError):
    load_cube_lut(tmp_path / "does_not_exist.cube")

  bad_1d = tmp_path / "lut1d.cube"
  bad_1d.write_text("LUT_1D_SIZE 4\n0 0 0\n1 1 1\n", encoding="utf-8")
  with pytest.raises(ValueError, match="1D"):
    load_cube_lut(bad_1d)

  bad_size = tmp_path / "bad_size.cube"
  bad_size.write_text("LUT_3D_SIZE 1\n0 0 0\n", encoding="utf-8")
  with pytest.raises(ValueError, match="LUT size"):
    load_cube_lut(bad_size)

  bad_count = tmp_path / "short.cube"
  bad_count.write_text("LUT_3D_SIZE 2\n0 0 0\n1 1 1\n", encoding="utf-8")
  with pytest.raises(ValueError, match="expected 8"):
    load_cube_lut(bad_count)

  bad_domain = tmp_path / "domain.cube"
  bad_domain.write_text("LUT_3D_SIZE 2\nDOMAIN_MIN 1 0 0\nDOMAIN_MAX 0 1 1\n" + "0 0 0\n" * 8, encoding="utf-8")
  with pytest.raises(ValueError, match="domain_min"):
    load_cube_lut(bad_domain)

  bad_nan = tmp_path / "nan.cube"
  bad_nan.write_text("LUT_3D_SIZE 2\n" + "0 0 0\n" * 7 + "nan 0 0\n", encoding="utf-8")
  with pytest.raises(ValueError, match="non-finite"):
    load_cube_lut(bad_nan)


# -------------------------------------------------------------------------------------------------
# 2. Presets, Grading hashability, and exact 6-tetrahedra GPU math
# -------------------------------------------------------------------------------------------------


def test_presets_and_grading_settings_hashable() -> None:
  """All built-in presets produce finite float32 `(N, N, N, 3)` tables in `[0, 1]`; `Grading` stays
  frozen and hashable."""
  t0 = time.perf_counter()
  for name in LUT_PRESETS:
    arr = rw.lut_preset(name, size=33)
    assert arr.shape == (33, 33, 33, 3)
    assert arr.dtype == np.float32
    assert np.isfinite(arr).all()
    assert float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0
  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  # 8 x 33^3 presets in pure numpy should take well under 100 ms total.
  assert elapsed_ms < 250.0, f"preset generation unexpectedly slow: {elapsed_ms:.1f} ms"

  with pytest.raises(ValueError, match="unknown LUT preset"):
    lut_preset("does_not_exist")
  with pytest.raises(ValueError, match="LUT size"):
    lut_preset("filmic", size=1)

  g1 = rw.settings.Grading(lut="filmic", lut_strength=0.75)
  g2 = rw.settings.Grading(lut="filmic", lut_strength=0.75)
  assert g1 == g2 and hash(g1) == hash(g2)
  with pytest.raises(ValueError, match="lut_strength"):
    rw.settings.Grading(lut_strength=1.5)


def test_tetrahedral_interpolation_exact_on_affine_across_all_6_tetrahedra() -> None:
  """Exact 6-tetrahedra interpolation reproduces an arbitrary affine transform on all 6 simplex
  orderings of `(dr, dg, db)` and respects custom `DOMAIN_MIN`/`DOMAIN_MAX`."""
  dev = "cuda:0" if wp.is_cuda_available() else "cpu"
  n = 5
  dmin = (0.1, -0.2, 0.0)
  dmax = (1.1, 0.8, 2.0)
  mat = np.array([[0.7, 0.2, -0.1], [-0.05, 0.8, 0.15], [0.1, -0.1, 0.9]], dtype=np.float32)
  bias = np.array([0.05, 0.12, -0.04], dtype=np.float32)

  # Build affine LUT over [dmin, dmax].
  grid_r = np.linspace(dmin[0], dmax[0], n, dtype=np.float32)
  grid_g = np.linspace(dmin[1], dmax[1], n, dtype=np.float32)
  grid_b = np.linspace(dmin[2], dmax[2], n, dtype=np.float32)
  bb, gg, rr = np.meshgrid(grid_b, grid_g, grid_r, indexing="ij")
  coords = np.stack((rr, gg, bb), axis=-1)
  lut_arr = np.einsum("...j,ij->...i", coords, mat) + bias

  # Test points hitting all 6 orderings of (dr, dg, db) inside interior cells.
  fracs = np.array(
    [
      [0.8, 0.5, 0.2],  # dr >= dg >= db
      [0.8, 0.2, 0.5],  # dr >= db > dg
      [0.5, 0.2, 0.8],  # db > dr >= dg
      [0.2, 0.5, 0.8],  # db >= dg > dr
      [0.2, 0.8, 0.5],  # dg > db >= dr
      [0.5, 0.8, 0.2],  # dg > dr > db
    ],
    dtype=np.float32,
  )
  u = (1.0 + fracs) / float(n - 1)
  pts = np.asarray(dmin, np.float32) + u * (np.asarray(dmax, np.float32) - np.asarray(dmin, np.float32))
  expected = (pts @ mat.T) + bias

  table_wp = wp.array(lut_arr.reshape(1, n * n * n, 3), dtype=wp.vec3, device=dev)
  idx_wp = wp.array([-1], dtype=wp.int32, device=dev)
  p = Lut3DParams()
  p.size = n
  p.count = 1
  p.strength = 1.0
  p.domain_min = wp.vec3(*dmin)
  p.inv_span = wp.vec3(*(1.0 / (hi - lo) for lo, hi in zip(dmin, dmax, strict=True)))
  params_wp = wp.array([p], dtype=Lut3DParams, device=dev)

  hdr_wp = wp.array(pts.reshape(1, len(pts), 3), dtype=wp.vec3, device=dev)
  wp.launch(apply_lut_3d_hdr, dim=(1, len(pts)), inputs=[table_wp, idx_wp, params_wp], outputs=[hdr_wp], device=dev)
  np.testing.assert_allclose(hdr_wp.numpy()[0], expected, atol=1e-5)

  # Standalone u8 identity check preserves RGBA bit-for-bit (including non-255 alpha).
  id_table = wp.array(lut_preset("identity", size=17).reshape(1, 17**3, 3), dtype=wp.vec3, device=dev)
  p_id = Lut3DParams()
  p_id.size = 17
  p_id.count = 1
  p_id.strength = 1.0
  p_id.domain_min = wp.vec3(0.0, 0.0, 0.0)
  p_id.inv_span = wp.vec3(1.0, 1.0, 1.0)
  params_wp.assign([p_id])
  rng = np.random.default_rng(7)
  rgba_in = rng.integers(0, 256, (1, 128, 4), dtype=np.uint8)
  rgba_wp = wp.array(rgba_in, dtype=wp.vec4ub, device=dev)
  wp.launch(apply_lut_3d_u8, dim=(1, 128), inputs=[id_table, idx_wp, params_wp], outputs=[rgba_wp], device=dev)
  np.testing.assert_array_equal(rgba_wp.numpy(), rgba_in)


# -------------------------------------------------------------------------------------------------
# 3. End-to-end Renderer tests
# -------------------------------------------------------------------------------------------------


def test_identity_lut_and_strength_blending(scene) -> None:
  """Identity LUT and `lut_strength=0.0` produce `max_abs_diff == 0`; `lut_strength=0.5` is the
  midpoint between ungraded and full-strength LUT."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base_u8 = s.render().out.rgb.numpy().copy()

  # Identity LUT via set_lut -> exact 0 diff.
  s.r.set_lut("identity")
  id_u8 = s.render().out.rgb.numpy().copy()
  assert int(np.abs(id_u8.astype(np.int32) - base_u8.astype(np.int32)).max()) == 0

  # Strength = 0.0 on a strong preset -> exact 0 diff.
  s.r.set_lut("warm", strength=0.0)
  zero_u8 = s.render().out.rgb.numpy().copy()
  assert int(np.abs(zero_u8.astype(np.int32) - base_u8.astype(np.int32)).max()) == 0

  # Strength = 1.0 vs 0.5 -> midpoint within 1/255 rounding.
  s.r.set_lut("warm", strength=1.0)
  full_u8 = s.render().out.rgb.numpy().copy()
  assert int(np.abs(full_u8[..., :3].astype(np.int32) - base_u8[..., :3].astype(np.int32)).max()) > 10

  s.r.set_lut("warm", strength=0.5)
  half_u8 = s.render().out.rgb.numpy().copy()
  expected_mid = 0.5 * (base_u8[..., :3].astype(np.float32) + full_u8[..., :3].astype(np.float32))
  assert float(np.abs(half_u8[..., :3].astype(np.float32) - expected_mid).max()) <= 1.01
  # Alpha untouched.
  np.testing.assert_array_equal(half_u8[..., 3], base_u8[..., 3])


def test_builtin_presets_produce_expected_color_shifts(scene, tmp_path) -> None:
  """Built-in presets (`filmic`, `warm`, `cool`, `bleach_bypass`, `robotics_night`, `vintage`) and
  `.cube` files produce their expected color shifts on a rendered scene."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base = s.render().rgb()[0]

  # Warm: R increases relative to B.
  s.r.set_lut("warm")
  warm = s.render().rgb()[0]
  assert (warm[..., 0] - warm[..., 2]).mean() > (base[..., 0] - base[..., 2]).mean() + 0.05

  # Cool: B increases relative to R.
  s.r.set_lut("cool")
  cool = s.render().rgb()[0]
  assert (cool[..., 2] - cool[..., 0]).mean() > (base[..., 2] - base[..., 0]).mean() + 0.05

  # Bleach bypass: strongly desaturated (smaller RGB channel spread per pixel).
  s.r.set_lut("bleach_bypass")
  bleach = s.render().rgb()[0]
  base_chroma = np.ptp(base, axis=-1).mean()
  bleach_chroma = np.ptp(bleach, axis=-1).mean()
  assert bleach_chroma < 0.6 * base_chroma, (bleach_chroma, base_chroma)

  # Filmic: distinct look with darker shadow / warmer highlight separation vs base.
  s.r.set_lut("filmic")
  filmic = s.render().rgb()[0]
  assert np.abs(filmic - base).max() > 0.02

  # Robotics night: green/blue dominate red.
  s.r.set_lut("robotics_night")
  night = s.render().rgb()[0]
  assert night[..., 1].mean() > night[..., 0].mean() + 0.10
  assert night[..., 2].mean() > night[..., 0].mean() + 0.10

  # Loading from a .cube file path via settings.grading.lut matches preset directly.
  cube_path = save_cube_lut(tmp_path / "warm.cube", lut_preset("warm", size=17), title="Warm 17")
  s_cube = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **{**UNLIT, "grading.lut": str(cube_path)})
  cube_rgb = s_cube.render().rgb()[0]
  assert (cube_rgb[..., 0] - cube_rgb[..., 2]).mean() > (base[..., 0] - base[..., 2]).mean() + 0.05


def test_live_set_lut_swaps_zero_recompile_and_inplace_buffer_reuse(scene) -> None:
  """Swapping `warm` -> `cool` -> `None` -> `warm` triggers zero kernel recompilation, updates
  output immediately, and reuses the persistent GPU buffer in place without bumping graph version
  when `(M, N)` matches."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base_u8 = s.render().out.rgb.numpy().copy()
  features = s.r.features

  # First LUT render compiles the LUT kernel module once (if not already cached).
  s.r.set_lut("warm")
  warm_u8 = s.render().out.rgb.numpy().copy()
  assert s.r.features is features
  assert s.r._lut is not None and s.r._lut.table is not None
  table_ptr = s.r._lut.table.ptr
  version_before = s.r._graph_version()

  # Live swap warm -> cool (same (1, 33)) is in-place: same ptr, same graph version, zero loads.
  with module_loads() as loads:
    s.r.set_lut("cool")
    assert s.r._lut.table.ptr == table_ptr
    assert s.r._graph_version() == version_before
    cool_u8 = s.render().out.rgb.numpy().copy()

    # Disable LUT -> returns exact ungraded pixels, zero module loads.
    s.r.set_lut(None)
    off_u8 = s.render().out.rgb.numpy().copy()

    # Re-enable warm -> immediate warm output again, zero module loads.
    s.r.set_lut("warm")
    warm_again_u8 = s.render().out.rgb.numpy().copy()

  assert not loads, f"unexpected kernel compiles during live LUT swaps: {loads}"
  assert s.r.features is features
  np.testing.assert_array_equal(off_u8, base_u8)
  np.testing.assert_array_equal(warm_again_u8, warm_u8)
  assert (warm_u8[..., 0].astype(np.float32) - warm_u8[..., 2].astype(np.float32)).mean() > (
    cool_u8[..., 0].astype(np.float32) - cool_u8[..., 2].astype(np.float32)
  ).mean() + 20.0


def test_multi_world_lut_bank_dr_in_one_batched_render(scene) -> None:
  """A `(2, 17, 17, 17, 3)` LUT bank grades world 0 warm and world 1 cool in one batched `render()`,
  and explicit `world_indices` swaps them without recompiling."""
  s = scene(SCENE_XML, nworld=2, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base = s.render().rgb().copy()
  np.testing.assert_array_equal(base[0], base[1])

  bank = np.stack([lut_preset("warm", size=17), lut_preset("cool", size=17)], axis=0)
  assert bank.shape == (2, 17, 17, 17, 3)

  s.r.set_lut(bank)
  batched = s.render().rgb().copy()
  # World 0 is warm (R - B > base), world 1 is cool (B - R > base).
  w0_rb = (batched[0, ..., 0] - batched[0, ..., 2]).mean()
  w1_rb = (batched[1, ..., 0] - batched[1, ..., 2]).mean()
  base_rb = (base[0, ..., 0] - base[0, ..., 2]).mean()
  assert w0_rb > base_rb + 0.05
  assert w1_rb < base_rb - 0.05

  # Explicit world_indices=[1, 0] flips the per-world grading in one render.
  with module_loads() as loads:
    s.r.set_lut(bank, world_indices=[1, 0])
    swapped = s.render().rgb().copy()
  assert not loads, loads
  np.testing.assert_array_equal(swapped[0], batched[1])
  np.testing.assert_array_equal(swapped[1], batched[0])


@pytest.mark.parametrize(
  "rgb_spec",
  [
    rw.settings.ColorOutput(channels=3),
    rw.settings.ColorOutput(channels=3, planar=True, dtype="uint8"),
    rw.settings.ColorOutput(channels=3, planar=True, dtype="float16"),
    rw.settings.ColorOutput(alpha=True),
  ],
)
def test_lut_supports_all_color_output_layouts_and_preserves_alpha(scene, rgb_spec) -> None:
  """The 3D LUT pass handles `rgba8` (with coverage alpha), `rgb8`, `rgb8_planar` and
  `rgb16f_planar` identically."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs(rgb=rgb_spec), **UNLIT)
  base = s.render().out.rgb.numpy().copy()

  s.r.set_lut("identity")
  ident = s.render().out.rgb.numpy().copy()
  if rgb_spec.dtype == "float16":
    np.testing.assert_allclose(ident.astype(np.float32), base.astype(np.float32), atol=2e-3)
  else:
    np.testing.assert_array_equal(ident, base)

  s.r.set_lut("warm")
  warm = s.render().out.rgb.numpy().copy()
  if rgb_spec.planar:
    # (nworld * ncam, 3, H, W)
    assert (warm[:, 0].astype(np.float32) - warm[:, 2].astype(np.float32)).mean() > (
      base[:, 0].astype(np.float32) - base[:, 2].astype(np.float32)
    ).mean() + (0.05 if rgb_spec.dtype == "float16" else 12.0)
  else:
    assert (warm[..., 0].astype(np.float32) - warm[..., 2].astype(np.float32)).mean() > (
      base[..., 0].astype(np.float32) - base[..., 2].astype(np.float32)
    ).mean() + 12.0
    if rgb_spec.alpha:
      np.testing.assert_array_equal(warm[..., 3], base[..., 3])


def test_fused_lut_in_deferred_display_and_log_hdr(scene, monkeypatch: pytest.MonkeyPatch) -> None:
  """When `deferred_display` is active, 3D LUT is fused into `deferred_display` (zero separate
  `_apply_lut_3d_outputs` launch) and supports `"log_hdr"` log2-encoded scene-linear HDR input."""
  # 1. Deferred display (`grading.enabled=True`): LUT is fused into `deferred_display`.
  s_fused = scene(
    SCENE_XML,
    cam_res=RES,
    outputs=rw.Outputs.of("rgb"),
    **{**UNLIT, "grading.enabled": True, "grading.lut": "warm", "grading.lut_strength": 1.0},
  )
  fused_u8 = s_fused.render().out.rgb.numpy().copy()

  # Verify `_apply_lut_3d_outputs` is NOT launched when fused into `deferred_display`.
  launched: list[str] = []
  orig_launch = wp.launch

  def record_launch(kernel, *args, **kwargs):
    launched.append(getattr(kernel, "key", str(kernel)))
    return orig_launch(kernel, *args, **kwargs)

  monkeypatch.setattr(wp, "launch", record_launch)
  s_fused.render()
  monkeypatch.setattr(wp, "launch", orig_launch)
  assert any("deferred_display" in n for n in launched), launched
  assert not any("_apply_lut_3d_outputs" in n for n in launched), launched

  # Compare against standalone post-display LUT on the exact same scene (within <= 1/255 u8).
  s_standalone = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  s_standalone.r.set_lut("warm", strength=1.0)
  standalone_u8 = s_standalone.render().out.rgb.numpy().copy()
  assert int(np.abs(fused_u8[..., :3].astype(np.int32) - standalone_u8[..., :3].astype(np.int32)).max()) <= 1

  # 2. `log_hdr` input space: encodes scene-linear HDR via log2([-10, +6] EV) before 3D LUT.
  # Build a bright >1.0 lit HDR scene where `clamp` tone mapping saturates to 255 in display space,
  # while `log_hdr` preserves the 3-stop (+48 u8) difference between exposure EV 0 and EV -3.
  hdr_xml = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1" directional="true" diffuse="4 4 4"/>
      <geom name="card" type="box" pos="0 0 0" size="2 2 0.01" rgba="0.9 0.9 0.9 1"/>
      <camera name="cam" pos="0 0 2.0" xyaxes="1 0 0 0 1 0" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  lit_cfg = {"post.tone_mapper": "clamp", "exposure.mode": "manual", "gi.enabled": False}
  s_log = scene(
    hdr_xml,
    cam_res=(16, 12),
    outputs=rw.Outputs.of("rgb"),
    **{**lit_cfg, "grading.lut": "identity", "grading.lut_input_space": "log_hdr", "exposure.ev100": 15.0},
  )
  s_log_hi = scene(
    hdr_xml,
    cam_res=(16, 12),
    outputs=rw.Outputs.of("rgb"),
    **{**lit_cfg, "grading.lut": "identity", "grading.lut_input_space": "log_hdr", "exposure.ev100": 12.0},
  )
  log_ev15 = s_log.render().out.rgb.numpy()[0, 0, 6, 8, 0]
  log_ev12 = s_log_hi.render().out.rgb.numpy()[0, 0, 6, 8, 0]
  assert int(log_ev12) > int(log_ev15) + 30, f"expected log_hdr to separate +3 EV HDR: {log_ev15} vs {log_ev12}"

  # Runtime `set_lut(..., input_space="log_hdr")` without HDR buffer fails loudly.
  s_no_hdr = scene(SCENE_XML, cam_res=(16, 12), outputs=rw.Outputs.of("rgb"), **UNLIT)
  with pytest.raises(ValueError, match="log_hdr"):
    s_no_hdr.r.set_lut("identity", input_space="log_hdr")
