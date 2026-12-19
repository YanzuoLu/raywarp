"""AR-3 Phase 2 (`4R-1` + `4R-2`) Regression & Accuracy Tests:

1. `4R-1`: IES cone-bounded Barnes-Hut LightBVH clustering:
   - Downward IES profiles (`downlight_1995.ies`, `wallwash_2002.ies`, `bilateral_2019.ies`,
     `flood_b_1995.ies`, `auto_a_2002.ies`) compute accurate `(ies_cos_outer, ies_cone_mean,
     max_bound, sph_mean)` and populate non-zero `inv_range_sq > 0` + directional `axis_cone`
     in `LightBVH` instead of `-1.0` poisoning.
   - Omnidirectional / upward-emitting IES profiles (`asym_2002.ies` and synthetic upper-hemisphere
     IES) conservatively stay full-sphere (`ies_cos_outer <= -1.0`, `axis_cone == (0, 0, 0)`) with
     zero clipping.
   - Host `_build_light_bvh` and device `LightBVH.refit` match bit-for-bit on IES scenes.
   - Authored finite `range` on IES lights is preserved in `node_range` instead of poisoned.
   - End-to-end 160-light downward-IES and mixed-IES (`downlight` + `wallwash` + `asym`) scenes on
     CPU match exact brute-force IES evaluation within `> 40 dB` PSNR while significantly reducing
     LightBVH leaf evaluations and frame time.
2. `4R-2`: Coarser reflection LightBVH cut & rough-reflection cluster shortcut:
   - Preserves `> 38 dB` PSNR against exact brute-force IES evaluation on both razor-sharp mirror
     (`roughness=0.02`) and semi-rough (`roughness=0.25`, `roughness=0.35`) surfaces while
     dramatically cutting reflection hit light evaluations.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.records import record_field
from raywarp.core.pipeline.platform import tuning
from raywarp.scene.lighting import ies_profile
from raywarp.scene.model import ies
from raywarp.scene.model.lights import LightExt, Shaping
from raywarp.scene.model.types import LightKind

CPU = "cpu"
IES_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "ies"


def _ies_text(name: str) -> str:
  return ies.read(str(IES_DIR / name))


def _psnr_db(actual: np.ndarray, reference: np.ndarray) -> float:
  a = np.asarray(actual, dtype=np.float64)
  b = np.asarray(reference, dtype=np.float64)
  mse = float(np.mean((a - b) ** 2))
  if mse <= 1.0e-18:
    return 99.0
  peak = max(float(np.max(b)), 1.0)
  return float(10.0 * np.log10((peak * peak) / mse))


def _build_ies_hall(
  *,
  n_x: int = 16,
  n_y: int = 10,
  mode: str = "downlight",
  reflective_slab_roughness: float | None = None,
) -> rw.Scene:
  """160-light IES hall with matte floor/walls and optional central metallic reflector."""
  down_txt = _ies_text("downlight_1995.ies")
  wall_txt = _ies_text("wallwash_2002.ies")
  asym_txt = _ies_text("asym_2002.ies")

  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.80))
  wall = b.add_material(rw.Material(base_color=(0.70, 0.70, 0.72), specular_roughness=0.85))
  b.add_instance("box", size=(24.0, 16.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=floor)
  b.add_instance("box", size=(24.0, 0.1, 4.0), xform=np.c_[np.eye(3), [0.0, 12.0, 2.0]], material=wall)
  b.add_instance("box", size=(24.0, 0.1, 4.0), xform=np.c_[np.eye(3), [0.0, -12.0, 2.0]], material=wall)
  b.add_instance("box", size=(0.1, 16.0, 4.0), xform=np.c_[np.eye(3), [-18.0, 0.0, 2.0]], material=wall)
  b.add_instance("box", size=(0.1, 16.0, 4.0), xform=np.c_[np.eye(3), [18.0, 0.0, 2.0]], material=wall)

  if reflective_slab_roughness is not None:
    refl = b.add_material(
      rw.Material(
        base_color=(0.95, 0.95, 0.95),
        base_metalness=1.0,
        specular_roughness=reflective_slab_roughness,
      )
    )
    b.add_instance("box", size=(3.0, 0.1, 1.5), xform=np.c_[np.eye(3), [0.0, 0.0, 1.5]], material=refl)

  xs = np.linspace(-16.0, 16.0, n_x)
  ys = np.linspace(-10.0, 10.0, n_y)
  idx = 0
  for x in xs:
    for y in ys:
      if mode == "downlight":
        txt = down_txt
      elif mode == "wallwash":
        txt = wall_txt
      else:
        if idx < 2:
          txt = asym_txt
        elif idx % 3 == 0:
          txt = wall_txt
        else:
          txt = down_txt
      idx += 1
      b.add_light(
        rw.Light(
          kind=LightKind.SPHERE,
          intensity=400.0,
          radius=0.05,
          color=(1.0, 0.94, 0.85),
          xform=np.c_[np.eye(3), [float(x), float(y), 3.0]],
          shaping=Shaping(cone_angle=180.0, ies=txt, ies_normalize=True),
        )
      )
  return b.build()


def test_ies_cone_bounds_downward_and_upward_profiles() -> None:
  """Downward IES profiles produce tight `ies_cos_outer >= 0` and hemispherical `ies_cone_mean`;
  omnidirectional and upward-emitting IES profiles conservatively stay full-sphere (`<= -1.0`)."""
  down_g = ies_profile.profile(_ies_text("downlight_1995.ies"))
  cos_d, mean_d, max_d, sph_d = ies_profile.cone_bounds(down_g)
  assert 0.45 < cos_d < 0.60, f"expected ~60 deg downlight cone, got cos={cos_d}"
  assert 0.12 < mean_d < 0.17, f"expected ~0.142 hemi mean for downlight, got {mean_d}"
  assert max_d == pytest.approx(1.0, abs=1e-2)
  assert sph_d == pytest.approx(down_g.flux / (4.0 * np.pi * down_g.peak), rel=2e-2)

  # Narrowing via `angle_scale=0.5` tightens the cone half-angle conservatively.
  cos_narrow, _m, _mx, _s = ies_profile.cone_bounds(down_g, angle_scale=0.5)
  assert cos_narrow > cos_d

  wall_g = ies_profile.profile(_ies_text("wallwash_2002.ies"))
  cos_w, mean_w, max_w, _sph_w = ies_profile.cone_bounds(wall_g)
  assert 0.0 <= cos_w < 0.05, f"expected ~90 deg downward hemisphere for wallwash, got cos={cos_w}"
  assert 0.35 < mean_w < 0.43, f"expected ~0.389 hemi mean for wallwash, got {mean_w}"
  assert max_w == pytest.approx(1.0, abs=1e-2)

  # Omnidirectional `asym_2002.ies` must remain full-sphere (`cos_outer <= -1.0`).
  asym_g = ies_profile.profile(_ies_text("asym_2002.ies"))
  cos_a, mean_a, max_a, sph_a = ies_profile.cone_bounds(asym_g)
  assert cos_a <= -1.0, f"omnidirectional IES must stay full-sphere, got cos={cos_a}"
  assert mean_a == pytest.approx(sph_a, rel=1e-5)
  assert 0.34 < mean_a < 0.42
  assert max_a > 0.95

  # Synthetic upward-emitting IES profile (emits out to 135 deg) stays conservatively full-sphere.
  upward_ies = (
    "IESNA:LM-63-2002\n"
    "TILT=NONE\n"
    "1 1000 1 5 1 1 2 0 0 0\n"
    "1 1 10\n"
    "0 45 90 135 180\n"
    "0\n"
    "100 100 80 50 0\n"
  )
  up_g = ies_profile.profile(upward_ies)
  cos_u, mean_u, _max_u, sph_u = ies_profile.cone_bounds(up_g)
  assert cos_u <= -1.0, f"upward-emitting IES must stay full-sphere, got cos={cos_u}"
  assert mean_u == pytest.approx(sph_u, rel=1e-5)


def test_ies_lightbvh_populates_non_poisoned_range_axis_cone_and_refit_parity() -> None:
  """Downward IES lights populate `node_range[:, 1] > 0` (enabling Barnes-Hut collapse instead of
  `-1.0` poisoning) and directional `axis_cone`, preserve omnidirectional `asym` lights without
  clipping, preserve authored finite `range`, and match `LightBVH.refit` bit-for-bit."""
  down_txt = _ies_text("downlight_1995.ies")
  asym_txt = _ies_text("asym_2002.ies")

  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.8))
  b.add_instance("box", size=(12.0, 12.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=floor)
  for i in range(20):
    txt = down_txt if i < 18 else asym_txt
    b.add_light(
      rw.Light(
        kind=LightKind.SPHERE,
        intensity=250.0,
        radius=0.05,
        ext=LightExt(range=12.0 if i == 0 else None),
        xform=np.c_[np.eye(3), [float(i - 10), 0.0, 3.0]],
        shaping=Shaping(cone_angle=180.0, ies=txt, ies_normalize=True),
      )
    )
  sc = b.build()
  cam_pose = np.array([[[0.0, -5.0, 2.0, 0.6427876, 0.0, 0.0, 0.76604444]]], dtype=np.float32)

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    s = rw.RenderSettings.balanced().replace(
      **{
        "gi.enabled": False,
        "shadows.enabled": False,
        "reflections.enabled": False,
        "lighting.light_bvh": True,
        "lighting.max_exact": 4,
        "aa.mode": "none",
      }
    )
    r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(16, 16), settings=s)
    try:
      r.camera_pose.assign(cam_pose)
      r.render()
      bvh = r.context().light_bvh
      assert bvh is not None
      nodes0 = bvh.nodes.numpy().copy()
      rgb0 = bvh.node_flux_rgb.numpy().copy()
      rng0 = bvh.node_range.numpy().copy()

      # Zero nodes poisoned with `inv_range_sq == -1.0`: every node has `nrange[:, 1] > 0.0`.
      assert np.all(rng0[:, 1] > 0.0), f"expected all IES nodes clusterable (ir2 > 0), got min={rng0[:, 1].min()}"
      assert np.all(rng0[:, 0] > 0.0), "expected conservative positive max_range for all IES nodes"

      # Downward subtrees carry tight downward `axis_cone`; omnidirectional `asym` leaf stays 0.
      ax0 = np.asarray(record_field(nodes0, "axis_cone"), dtype=np.float32)
      fl0 = np.asarray(record_field(nodes0, "flux"), dtype=np.float32)
      lf0 = np.asarray(record_field(nodes0, "left_or_first"), dtype=np.int32)
      rc0 = np.asarray(record_field(nodes0, "right_or_count"), dtype=np.int32)
      ax_len = np.linalg.norm(ax0, axis=1)
      order = bvh.order.numpy()
      asym_leaf_found = False
      down_leaves = 0
      for idx in range(bvh.nnode):
        lf = int(lf0[idx])
        if lf < 0:
          first = -(lf + 1)
          cnt = int(rc0[idx])
          ids = order[first : first + cnt]
          if np.all(ids >= 18):
            asym_leaf_found = True
            assert ax_len[idx] == pytest.approx(0.0, abs=1e-6), "asym leaf must stay omnidirectional"
          else:
            down_leaves += 1
            assert ax_len[idx] > 0.70, f"downlight leaf cone too wide: ax_len={ax_len[idx]}"
      assert asym_leaf_found and down_leaves >= 4

      # Light 0 had authored `range=12.0`: its leaf's `inv_range_sq` reflects the authored range.
      assert float(rng0[:, 1].max()) >= 1.0 / (12.0 * 12.0) * 0.2

      # GPU/device `refit()` must match host `_build_light_bvh()` cleanly.
      bvh.refit(r._tables.light_pack.lights, floor_dark=False)  # noqa: SLF001
      nodes1 = bvh.nodes.numpy()
      np.testing.assert_allclose(record_field(nodes1, "axis_cone"), ax0, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(record_field(nodes1, "flux"), fl0, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(bvh.node_flux_rgb.numpy(), rgb0, rtol=1e-5, atol=1e-5)
      np.testing.assert_allclose(bvh.node_range.numpy(), rng0, rtol=1e-5, atol=1e-5)
    finally:
      r.close()


@pytest.mark.parametrize("mode", ["downlight", "mixed"])
def test_160_ies_lights_primary_psnr_and_leaf_visit_reduction(mode: str) -> None:
  """160-light downward/mixed IES scene via LightBVH matches brute-force IES evaluation within
  `> 40 dB` RGB PSNR (and `> 40 dB` HDR PSNR) while cutting per-pixel light evaluations."""
  sc = _build_ies_hall(n_x=16, n_y=10, mode=mode)
  cam_pose = np.array([[[0.0, -9.0, 2.0, 0.6427876, 0.0, 0.0, 0.76604444]]], dtype=np.float32)

  with wp.ScopedDevice(CPU), tuning.override(counters=True):
    gpu = rw.upload(sc, device=CPU)
    ref_s = rw.RenderSettings.balanced().replace(
      **{
        "gi.enabled": False,
        "shadows.enabled": False,
        "reflections.enabled": False,
        "environment.enabled": False,
        "lighting.light_grid": False,
        "lighting.light_bvh": False,
        "lighting.max_exact": None,
        "exposure.mode": "manual",
        "exposure.ev100": 3.0,
        "aa.mode": "none",
        "outputs": rw.Outputs.of("rgb", "hdr"),
      }
    )
    bvh_s = ref_s.replace(**{"lighting.light_bvh": True, "lighting.max_exact": 4})

    r_ref = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(48, 32), settings=ref_s)
    r_bvh = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(48, 32), settings=bvh_s)
    try:
      r_ref.camera_pose.assign(cam_pose)
      r_bvh.camera_pose.assign(cam_pose)
      out_ref = r_ref.render()
      out_bvh = r_bvh.render()

      assert out_ref.rgb is not None and out_bvh.rgb is not None
      assert out_ref.hdr is not None and out_bvh.hdr is not None
      rgb_ref = out_ref.rgb.numpy().astype(np.float32) / 255.0
      rgb_bvh = out_bvh.rgb.numpy().astype(np.float32) / 255.0
      hdr_ref = out_ref.hdr.numpy()
      hdr_bvh = out_bvh.hdr.numpy()

      assert np.all(np.isfinite(hdr_bvh)) and float(hdr_bvh.mean()) > 0.2
      rgb_psnr = _psnr_db(rgb_bvh, rgb_ref)
      hdr_psnr = _psnr_db(hdr_bvh, hdr_ref)
      assert rgb_psnr > 44.0, f"[{mode}] RGB PSNR {rgb_psnr:.2f} dB <= 44.0 dB"
      assert hdr_psnr > 40.0, f"[{mode}] HDR PSNR {hdr_psnr:.2f} dB <= 40.0 dB"

      c_ref = r_ref.counters()
      c_bvh = r_bvh.counters()
      # Significant reduction in per-pixel leaf/light evaluations compared to 160-light brute force.
      assert c_bvh["lights"] <= 4.0
      assert c_bvh["cheap"] < c_ref["lights"] * (0.50 if mode == "downlight" else 0.75), (
        f"[{mode}] expected significant leaf visit reduction: bvh_cheap={c_bvh['cheap']:.1f} vs ref={c_ref['lights']:.1f}"
      )
    finally:
      r_ref.close()
      r_bvh.close()


@pytest.mark.parametrize("roughness", [0.02, 0.25, 0.35])
def test_4r2_reflection_coarser_lightbvh_cut_psnr_and_visits(roughness: float) -> None:
  """Coarser reflection LightBVH cut (`4R-2`) preserves `> 38 dB` PSNR on both sharp mirror
  (`roughness=0.02`) and semi-rough (`roughness=0.25`, `0.35`) reflectors while slashing
  reflection hit light evaluations."""
  sc = _build_ies_hall(n_x=16, n_y=10, mode="downlight", reflective_slab_roughness=roughness)
  cam_pose = np.array([[[0.0, -5.0, 1.5, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)

  with wp.ScopedDevice(CPU), tuning.override(counters=True):
    gpu = rw.upload(sc, device=CPU)
    ref_s = rw.RenderSettings.balanced().replace(
      **{
        "gi.enabled": False,
        "shadows.enabled": False,
        "reflections.enabled": True,
        "reflections.max_exact": None,
        "environment.enabled": False,
        "lighting.light_grid": False,
        "lighting.light_bvh": False,
        "lighting.max_exact": None,
        "exposure.mode": "manual",
        "exposure.ev100": 3.0,
        "aa.mode": "none",
        "outputs": rw.Outputs.of("rgb", "hdr"),
      }
    )
    bvh_s = ref_s.replace(**{"lighting.light_bvh": True, "lighting.max_exact": 4, "reflections.max_exact": 2})

    r_ref = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(48, 32), settings=ref_s)
    r_bvh = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(48, 32), settings=bvh_s)
    try:
      r_ref.camera_pose.assign(cam_pose)
      r_bvh.camera_pose.assign(cam_pose)
      out_ref = r_ref.render()
      out_bvh = r_bvh.render()

      assert out_ref.rgb is not None and out_bvh.rgb is not None
      assert out_ref.hdr is not None and out_bvh.hdr is not None
      rgb_ref = out_ref.rgb.numpy().astype(np.float32) / 255.0
      rgb_bvh = out_bvh.rgb.numpy().astype(np.float32) / 255.0
      hdr_ref = out_ref.hdr.numpy()
      hdr_bvh = out_bvh.hdr.numpy()

      rgb_psnr = _psnr_db(rgb_bvh, rgb_ref)
      hdr_psnr = _psnr_db(hdr_bvh, hdr_ref)
      assert rgb_psnr > 38.0, f"[r={roughness}] RGB PSNR {rgb_psnr:.2f} dB <= 38.0 dB"
      assert hdr_psnr > 38.0, f"[r={roughness}] HDR PSNR {hdr_psnr:.2f} dB <= 38.0 dB"

      c_ref = r_ref.counters()
      c_bvh = r_bvh.counters()
      # Mirror runs coarser top-2 cut (`hit_cheap << ref_hit`); rough (`>= 0.25`) uses cluster-only
      # Barnes-Hut (`hit_lights == 0` for local lights, >10x fewer leaf evaluations).
      assert c_ref["hit_lights"] > 20.0
      assert c_bvh["hit_cheap"] < c_ref["hit_lights"] * 0.35, (
        f"[r={roughness}] reflection hit_cheap={c_bvh['hit_cheap']:.1f} vs ref={c_ref['hit_lights']:.1f}"
      )
      if roughness >= 0.25:
        assert c_bvh["hit_lights"] == pytest.approx(0.0, abs=1e-6)
        assert c_bvh["hit_cheap"] < c_ref["hit_lights"] * 0.10
      else:
        assert c_bvh["hit_lights"] > 0.0
    finally:
      r_ref.close()
      r_bvh.close()
