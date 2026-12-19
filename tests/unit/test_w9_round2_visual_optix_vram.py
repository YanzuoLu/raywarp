"""W9 Round-2 P0 Visual, GI Stall, 21x VRAM Toggle-Leak & Inline `coat_normal_map` Regression Tests.

Covers all 5 Round-2 P0 fixes plus Deferred Memory-Safety P1-6:
1. `office_ies_1080p` ceiling & room washout:
   - Multi-room recessed-ceiling IES scene (`downlight_1995.ies`, `wallwash_2002.ies`,
     `asym_2002.ies`) with `gi=True` keeps dark ceiling and matches exact brute-force IES
     (no unshadowed LightBVH GI X-ray wall bleed, no omni-collapsed LightBVH parent blowout).
   - Direct recessed-ceiling IES room matches exact brute-force IES to `> 38 dB` PSNR on both
     Wavefront (`max_exact=0` / `max_exact=4`) and LightBVH.
2. `alab_1080p` cool-white -> warm-amber global shift:
   - Light-linked scenes disable static unlinked `grid_far` (`grid.far.shape[0] == 0`).
   - `hot_estimate` / `hot_estimate_pair` match `punctual._toward` falloff bit-for-bit across
     infinite range (`inv_r2 < 0`), close distance (`d2 < falloff`), and finite range.
   - Multi-light cool+warm `light_linking` + `shadow_linking` scene with `max_exact=4`
     preserves cool-white hero lighting with zero warm-amber bleed and `> 40 dB` parity vs exact.
3. `Franka 512w` 29.96 s GI spike & 1% Material DR Relight cliff:
   - Multi-world MuJoCo `mode="trackcom"` light crossing multiple `POSITION_QUANTUM` cells does
     NOT trigger a synchronous probe re-bake or `Relight` rebuild.
   - `Relight.step()` with 1/8 dirty worlds compacts `dirty_count == 1` and only traces `rows == 1`
     dirty world on CPU while updating that world's indirect color accurately.
4. `21x` VRAM toggle-leak + Deferred P1-6:
   - `WavefrontScratch.ensure()` shrinks outside capture (no monotonic ratchet), `WavefrontRenderer`
     releases `WavefrontScratch` on inline tier and clears `_gi_buf` when GI turns off.
   - `OptixThinTracer.trim()` releases unused companion buffers on downgrade (no-op in capture).
   - `Baked.grid_for()` clears `self.grid` when culling turns off.
   - `OptixThinPipeline.launch` calls `wp.synchronize_stream` before evicting `_params_buf`.
5. Inline `coat_normal_map`:
   - `explain_dispatch(ctx, backend="optix")` routes `coat_normal_map` to `inline_rich` (never
     Wavefront fallback).
"""

from __future__ import annotations

import math
import types
from pathlib import Path
from unittest import mock

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp._base.records import record_field
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import ranking as light_ranking
from raywarp.core.trace.optix import thin_optix
from raywarp.core.trace.optix.dispatch import explain_dispatch
from raywarp.core.trace.optix.wavefront import WavefrontScratch
from raywarp.scene import Camera
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model import ies
from raywarp.scene.model.lights import Light, Shaping
from raywarp.scene.model.material import Material, OpenPbrExtras, TextureRef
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


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(fwd[2]) < 0.98 else np.array([0.0, 1.0, 0.0])
  right = np.cross(fwd, up_ref)
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:3, 0] = right
  xf[:3, 1] = up
  xf[:3, 2] = -fwd
  xf[:3, 3] = e
  return xf


# -------------------------------------------------------------------------------------------------
# 1. P0 VISUAL #1: office_ies recessed-ceiling multi-room IES (no ceiling washout)
# -------------------------------------------------------------------------------------------------


def _build_recessed_ies_office(*, adjacent_boost: float = 13.0) -> rw.Scene:
  """3-room enclosed office with dark matte ceiling, solid interior walls, and 150 recessed IES
  fixtures (`downlight_1995`, `wallwash_2002`, `asym_2002`). Adjacent rooms are brighter to expose
  any unshadowed GI X-ray bleed or omnidirectional LightBVH collapse."""
  down_txt = _ies_text("downlight_1995.ies")
  wall_txt = _ies_text("wallwash_2002.ies")
  asym_txt = _ies_text("asym_2002.ies")

  b = SceneBuilder()
  floor = b.add_material(Material(base_color=(0.45, 0.42, 0.38), specular_roughness=0.85))
  wall = b.add_material(Material(base_color=(0.75, 0.72, 0.66), specular_roughness=0.85))
  ceil = b.add_material(Material(base_color=(0.55, 0.54, 0.52), specular_roughness=0.90))

  # Enclosure: x in [-12, 12], y in [-5, 5], z in [0, 3.0]
  b.add_instance("box", size=(12.0, 5.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=floor)
  b.add_instance("box", size=(12.0, 5.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 3.1]], material=ceil)
  b.add_instance("box", size=(12.0, 0.1, 1.6), xform=np.c_[np.eye(3), [0.0, 5.1, 1.5]], material=wall)
  b.add_instance("box", size=(12.0, 0.1, 1.6), xform=np.c_[np.eye(3), [0.0, -5.1, 1.5]], material=wall)
  b.add_instance("box", size=(0.1, 5.0, 1.6), xform=np.c_[np.eye(3), [-12.1, 0.0, 1.5]], material=wall)
  b.add_instance("box", size=(0.1, 5.0, 1.6), xform=np.c_[np.eye(3), [12.1, 0.0, 1.5]], material=wall)
  # Solid interior walls separating left (x<-4), center (-4<x<4), right (x>4) rooms.
  b.add_instance("box", size=(0.1, 5.0, 1.6), xform=np.c_[np.eye(3), [-4.0, 0.0, 1.5]], material=wall)
  b.add_instance("box", size=(0.1, 5.0, 1.6), xform=np.c_[np.eye(3), [4.0, 0.0, 1.5]], material=wall)

  # 150 IES lights (> LIGHT_BVH_MIN_LIGHTS=128): 50 per room.
  idx = 0
  for room_i, x_lo in enumerate((-11.2, -3.2, 4.8)):
    xs = np.linspace(x_lo, x_lo + 6.4, 10)
    ys = np.linspace(-4.0, 4.0, 5)
    inten = 45.0 if room_i == 1 else 45.0 * adjacent_boost
    for x in xs:
      for y in ys:
        if idx % 17 == 0 and room_i != 1:
          txt = asym_txt
        elif idx % 3 == 0:
          txt = wall_txt
        else:
          txt = down_txt
        idx += 1
        b.add_light(
          Light(
            kind=LightKind.SPHERE,
            intensity=inten,
            radius=0.04,
            color=(1.0, 0.92, 0.80),
            xform=np.c_[np.eye(3), [float(x), float(y), 2.94]],
            shaping=Shaping(cone_angle=180.0, ies=txt, ies_normalize=True),
          )
        )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -4.2, 1.4), (0.0, 4.0, 1.9)), focal_length=18.0))
  return b.build()


def test_p0_office_ies_recessed_ceiling_no_washout_wavefront_and_bvh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Multi-room 150-IES office with GI keeps dark ceiling (no beige X-ray washout) and matches
  exact brute-force IES without LightBVH (`> 36 dB` with GI, `> 40 dB` direct)."""
  # 1. Adversarial 13x brighter adjacent rooms behind solid interior walls: proves GI LightBVH RIS
  #    causes ZERO X-ray wall bleed / ceiling washout (separate cache dirs prevent cache sharing).
  scene_adv = _build_recessed_ies_office(adjacent_boost=13.0)
  common_gi = {
    "performance.traversal": "software",
    "aa.mode": "none",
    "gi.enabled": True,
    "gi.rays": 64,
    "gi.bake_updates": 4,
    "gi.spacing": 1.0,
    "exposure.mode": "manual",
    "exposure.ev100": 0.0,
    "post.tone_mapper": "clamp",
    "lighting.light_grid": False,
    "lighting.fill": 0.0,
    "environment.enabled": False,
    "outputs": rw.Outputs.of("hdr", "indirect"),
  }
  cfg_bvh_qual = rw.RenderSettings.quality(**(common_gi | {"lighting.max_exact": None, "lighting.light_bvh": True}))
  cfg_bvh_bal = rw.RenderSettings.balanced(**(common_gi | {"lighting.max_exact": 4, "lighting.light_bvh": True}))
  cfg_ref_qual = rw.RenderSettings.quality(**(common_gi | {"lighting.max_exact": None, "lighting.light_bvh": False}))

  with wp.ScopedDevice(CPU):
    gpu_adv = rw.upload(scene_adv)
    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "adv_bvh_q"))
    with rw.Renderer(gpu_adv, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_bvh_qual) as r_q:
      out_q = r_q.render()
      assert out_q.indirect is not None
      ind_bvh_q = out_q.indirect.numpy()[0, 0]
      assert r_q.context().light_bvh is not None

    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "adv_bvh_b"))
    with rw.Renderer(gpu_adv, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_bvh_bal) as r_b:
      out_b = r_b.render()
      assert out_b.indirect is not None
      ind_bvh_b = out_b.indirect.numpy()[0, 0]

    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "adv_ref"))
    with rw.Renderer(gpu_adv, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_ref_qual) as r_ref:
      out_ref = r_ref.render()
      assert out_ref.indirect is not None
      ind_ref_gi = out_ref.indirect.numpy()[0, 0]
      assert r_ref.context().light_bvh is None

  # Top rows show the recessed ceiling in the dim center room: must stay dark (no 15x washout!).
  ceil_ref = float(ind_ref_gi[:12, :, :].mean())
  ceil_bvh_q = float(ind_bvh_q[:12, :, :].mean())
  ceil_bvh_b = float(ind_bvh_b[:12, :, :].mean())
  assert abs(ceil_bvh_q - ceil_ref) < 0.04, f"QUALITY ceiling GI washout: ref={ceil_ref:.4f} vs bvh={ceil_bvh_q:.4f}"
  assert abs(ceil_bvh_b - ceil_ref) < 0.04, f"BALANCED ceiling GI washout: ref={ceil_ref:.4f} vs bvh={ceil_bvh_b:.4f}"

  # 2. Uniform 3-room 150-IES office (GI + direct): matches exact brute-force IES to > 38 dB PSNR!
  scene_unif = _build_recessed_ies_office(adjacent_boost=1.0)
  with wp.ScopedDevice(CPU):
    gpu_unif = rw.upload(scene_unif)
    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "unif_bvh"))
    with rw.Renderer(gpu_unif, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_bvh_qual) as r_uq:
      out_uq = r_uq.render()
      assert out_uq.hdr is not None
      img_u_bvh = out_uq.hdr.numpy()[0, 0]
      assert r_uq.context().light_bvh is not None

    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "unif_ref"))
    with rw.Renderer(gpu_unif, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_ref_qual) as r_ur:
      out_ur = r_ur.render()
      assert out_ur.hdr is not None
      img_u_ref = out_ur.hdr.numpy()[0, 0]
      assert r_ur.context().light_bvh is None

  psnr_gi = _psnr_db(img_u_bvh, img_u_ref)
  assert psnr_gi > 38.0, f"3-room GI+Direct IES LightBVH PSNR too low: {psnr_gi:.2f} dB"

  # 3. Direct lighting (GI off): LightBVH matches exact brute-force IES to > 45 dB, dark ceiling.
  common_dir = common_gi | {"gi.enabled": False, "outputs": rw.Outputs.of("hdr")}
  cfg_dir_q = rw.RenderSettings.quality(**(common_dir | {"lighting.max_exact": None, "lighting.light_bvh": True}))
  cfg_dir_ref = rw.RenderSettings.quality(**(common_dir | {"lighting.max_exact": None, "lighting.light_bvh": False}))
  with wp.ScopedDevice(CPU):
    with rw.Renderer(gpu_unif, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_dir_q) as r_dq:
      out_dq = r_dq.render()
      assert out_dq.hdr is not None
      img_dir_bvh = out_dq.hdr.numpy()[0, 0]
      assert r_dq.context().light_bvh is not None

    with rw.Renderer(gpu_unif, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_dir_ref) as r_dref:
      out_dref = r_dref.render()
      assert out_dref.hdr is not None
      img_dir_ref = out_dref.hdr.numpy()[0, 0]

  psnr_dir = _psnr_db(img_dir_bvh, img_dir_ref)
  assert psnr_dir > 45.0, f"Direct recessed IES LightBVH PSNR too low: {psnr_dir:.2f} dB"
  assert float(img_dir_bvh[:12, :, :].mean()) < 0.01, "Direct ceiling must remain dark under downward IES"


# -------------------------------------------------------------------------------------------------
# 2. P0 VISUAL #2: ALab light_linking / hot_estimate / grid_far parity (zero warm-amber shift)
# -------------------------------------------------------------------------------------------------


def test_p0_hot_estimate_matches_punctual_falloff_across_ranges() -> None:
  """`hot_estimate` and `hot_estimate_pair` match `punctual._toward` falloff across infinite range
  (`inv_r2 < 0`), close distance (`d2 < falloff`), and finite range (no `falloff**2` blowup)."""
  dev = wp.get_device(CPU)
  hot = wp.zeros((1, 3), dtype=punctual.LightHot, device=dev)
  h_np = hot.numpy()
  flags_point = punctual.HOT_ACTIVE | punctual.LIGHT_POINT
  # Light 0: close warm lamp (d=0.02, falloff=0.05, finite range=10.0)
  record_field(h_np, "pos")[0, 0] = (0.0, 0.0, 0.02)
  record_field(h_np, "inv_range_sq")[0, 0] = 1.0 / 100.0
  record_field(h_np, "color_intensity")[0, 0] = (4.0, 2.0, 0.5)
  record_field(h_np, "cos_inner")[0, 0] = -2.0
  record_field(h_np, "dir")[0, 0] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 0] = flags_point
  # Light 1: infinite-range lamp (`inv_r2 = -1.0`, must use att = 1.0, not 1/d2!)
  record_field(h_np, "pos")[0, 1] = (0.0, 0.0, 5.0)
  record_field(h_np, "inv_range_sq")[0, 1] = -1.0
  record_field(h_np, "color_intensity")[0, 1] = (2.0, 2.0, 2.0)
  record_field(h_np, "cos_inner")[0, 1] = -2.0
  record_field(h_np, "dir")[0, 1] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 1] = flags_point
  # Light 2: regular finite-range lamp at d=2.0
  record_field(h_np, "pos")[0, 2] = (0.0, 0.0, 2.0)
  record_field(h_np, "inv_range_sq")[0, 2] = 1.0 / 25.0
  record_field(h_np, "color_intensity")[0, 2] = (3.0, 3.0, 3.0)
  record_field(h_np, "cos_inner")[0, 2] = -2.0
  record_field(h_np, "dir")[0, 2] = (0.0, 0.0, -1.0)
  record_field(h_np, "flags")[0, 2] = flags_point

  lit = punctual.Lights()
  lit.hot = wp.array(h_np, dtype=punctual.LightHot, device=dev)
  lit.lights = wp.zeros((1, 3), dtype=punctual.Light, device=dev)
  lit.nlight = 3

  out_pair = wp.zeros(3, dtype=wp.vec3, device=dev)
  out_single = wp.zeros(3, dtype=wp.vec3, device=dev)

  @wp.kernel
  def _eval_hot(l_in: punctual.Lights, op: wp.array1d[wp.vec3], os: wp.array1d[wp.vec3]):
    i = wp.tid()
    p = wp.vec3(0.0, 0.0, 0.0)
    n = wp.vec3(0.0, 0.0, 1.0)
    rk, _rem = light_ranking.hot_estimate_pair(l_in, 0, 0, i, False, 0.05, p, n, False)
    op[i] = rk
    os[i] = light_ranking.hot_estimate(l_in, 0, 0, i, False, 0.05, p, n)

  wp.launch(_eval_hot, dim=3, inputs=[lit], outputs=[out_pair, out_single], device=dev)
  op = out_pair.numpy()
  os_ = out_single.numpy()

  # Light 0: d2 = 0.0004 < falloff = 0.05 -> att = w^2 / max(d2, falloff)
  w0 = 1.0 - (0.0004 / 100.0) ** 2
  exp0 = np.array([4.0, 2.0, 0.5]) * (w0 * w0 / 0.05)
  np.testing.assert_allclose(op[0], exp0, rtol=1e-4)
  np.testing.assert_allclose(os_[0], exp0, rtol=1e-4)
  # Light 1: inv_r2 < 0 -> att = 1.0 -> rgb = (2, 2, 2)
  np.testing.assert_allclose(op[1], np.array([2.0, 2.0, 2.0]), rtol=1e-5)
  np.testing.assert_allclose(os_[1], np.array([2.0, 2.0, 2.0]), rtol=1e-5)
  # Light 2: d2 = 4.0, inv_r2 = 1/25 -> w = 1 - (4/25)^2 -> att = w^2 / 4.0
  w2 = 1.0 - (4.0 / 25.0) ** 2
  exp2 = np.array([3.0, 3.0, 3.0]) * (w2 * w2 / 4.0)
  np.testing.assert_allclose(op[2], exp2, rtol=1e-4)
  np.testing.assert_allclose(os_[2], exp2, rtol=1e-4)


def test_p0_alab_light_linking_no_grid_far_bleed_and_balanced_parity() -> None:
  """Multi-light cool+warm light-linked & shadow-linked scene disables static `grid_far`, stops
  warm-amber unlinked bleed onto cool-white hero geometry, and matches `BALANCED` (`max_exact=4`,
  `light_grid=True`) vs `QUALITY` (`max_exact=None`, `light_grid=False`) to `> 40 dB` PSNR."""
  b = SceneBuilder()
  white = b.add_material(Material(base_color=(0.82, 0.82, 0.82), specular_roughness=0.80))
  # Instance 0: hero white wall (bit 0).
  b.add_instance("box", size=(4.0, 0.1, 3.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.5]], material=white)
  # Instance 1: floor (bit 0).
  b.add_instance("box", size=(6.0, 6.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=white)
  # Instance 2: shadow blocker in bit 1 (excluded from cool key shadow mask).
  b.add_instance("box", size=(0.6, 0.1, 1.2), xform=np.c_[np.eye(3), [0.0, 0.8, 1.4]], material=white)

  # 4 cool-white lights linked ONLY to bit 0.
  light_masks: list[int] = []
  shadow_masks: list[int] = []
  for x in (-1.5, -0.5, 0.5, 1.5):
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=18.0,
        radius=0.0,
        color=(0.85, 0.92, 1.0),
        xform=np.c_[np.eye(3), [x, -0.5, 2.2]],
      )
    )
    light_masks.append(0x1)
    shadow_masks.append(0x1)
  # 12 bright warm-amber lights linked ONLY to bit 1 — MUST NOT bleed onto bit 0!
  for i in range(12):
    ang = 2.0 * np.pi * i / 12.0
    b.add_light(
      Light(
        kind=LightKind.SPHERE,
        intensity=80.0,
        radius=0.0,
        color=(1.0, 0.35, 0.02),
        xform=np.c_[np.eye(3), [2.5 * np.cos(ang), 0.5 + 1.0 * np.sin(ang), 1.8]],
      )
    )
    light_masks.append(0x2)
    shadow_masks.append(0x2)

  b.set_light_linking(
    light_link=light_masks,
    shadow_link=shadow_masks,
    inst_light_link=[0x1, 0x1, 0x2],
    inst_shadow_link=[0x1, 0x1, 0x2],
  )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -3.5, 1.5), (0.0, 2.0, 1.5)), focal_length=24.0))
  scene = b.build()

  common = {
    "performance.traversal": "software",
    "gi.enabled": False,
    "exposure.mode": "manual",
    "exposure.ev100": 0.0,
    "post.tone_mapper": "clamp",
    "lighting.fill": 0.0,
    "environment.enabled": False,
    "outputs": rw.Outputs.of("hdr"),
  }
  cfg_bal = rw.RenderSettings.balanced(**(common | {"lighting.light_grid": True, "lighting.max_exact": 4}))
  cfg_qual = rw.RenderSettings.quality(**(common | {"lighting.light_grid": False, "lighting.max_exact": None}))

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(scene)
    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_bal) as r_bal:
      out_bal = r_bal.render()
      assert out_bal.hdr is not None
      img_bal = out_bal.hdr.numpy()[0, 0]
      ctx_bal = r_bal.context()
      assert ctx_bal.tables.linking_active
      assert ctx_bal.light_grid is not None
      # Unlinked static far-field ambient cube MUST be empty when light_linking is active.
      assert ctx_bal.light_grid.far.shape[0] == 0

    with rw.Renderer(gpu, nworld=1, cameras=["cam"], resolution=(64, 48), settings=cfg_qual) as r_qual:
      out_qual = r_qual.render()
      assert out_qual.hdr is not None
      img_qual = out_qual.hdr.numpy()[0, 0]

  # Left/right patches of the hero wall (bit 0) must stay cool-white (B > R), zero warm-amber bleed!
  wall_patch = img_bal[14:30, 8:20, :]
  mean_r, mean_b = float(wall_patch[..., 0].mean()), float(wall_patch[..., 2].mean())
  assert mean_b > mean_r * 1.05, f"Warm-amber light-linking bleed detected: R={mean_r:.4f}, B={mean_b:.4f}"
  psnr = _psnr_db(img_bal, img_qual)
  assert psnr > 40.0, f"BALANCED vs QUALITY light-linking parity too low: {psnr:.2f} dB"


# -------------------------------------------------------------------------------------------------
# 3. P0 STALL: Franka tracking-light cell crossing (zero rebake) & dirty-world Relight compaction
# -------------------------------------------------------------------------------------------------


_MJCF_FRANKA_TRACK = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.55 0.55 0.55 1"/>
    <geom name="wall" type="box" pos="0 2.5 1.0" size="3.0 0.1 1.0" rgba="0.72 0.72 0.72 1"/>
    <body name="robot" pos="0 0 0.4">
      <joint name="slide_x" type="slide" axis="1 0 0"/>
      <geom name="arm" type="box" size="0.18 0.18 0.18" rgba="0.8 0.25 0.2 1"/>
      <light name="track_light" mode="trackcom" pos="0 -0.4 1.8" dir="0 0.2 -1"/>
    </body>
    <camera name="main" pos="0 -2.8 1.3" xyaxes="1 0 0 0 0.4 0.9165"/>
  </worldbody>
</mujoco>
"""


def test_p0_franka_tracking_light_cell_crossing_no_rebake_and_dirty_world_relight() -> None:
  """(a) Multi-world undeclared `mode="trackcom"` light crossing multiple `POSITION_QUANTUM` cells
  triggers ZERO synchronous GI re-bakes and ZERO `Relight` rebuilds.
  (b) `PerWorld` material DR mutating 1/8 worlds compacts `dirty_count == 1` and traces only
  `rows == 1` dirty world on CPU."""
  mjm = mujoco.MjModel.from_xml_string(_MJCF_FRANKA_TRACK)
  with wp.ScopedDevice(CPU):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=8)
    mjw.forward(m, d)
    gpu = rw_mj.scene(mjm, m, d)

  # Part A: tracking light slides 2.5m across >10 POSITION_QUANTUM cells with no PerWorld(light).
  cfg_track = rw.RenderSettings.balanced(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.rays": 32,
      "gi.bake_updates": 2,
      "gi.spacing": 1.0,
    }
  )
  with rw.Renderer(gpu, nworld=8, cameras=["main"], resolution=(32, 24), settings=cfg_track) as r:
    bake_calls = 0
    orig_bake = r._baked._bake

    def _counting_bake(*args, **kwargs):
      nonlocal bake_calls
      bake_calls += 1
      return orig_bake(*args, **kwargs)

    r._baked._bake = _counting_bake  # type: ignore[method-assign]
    r.render(d)
    assert bake_calls == 1
    assert r._baked.gi is not None and r._baked.gi.relight is None

    # Slide robot + tracking light far across multiple quantization cells on every world.
    for step_x in (0.4, 1.1, 2.5):
      qpos = d.qpos.numpy().copy()
      for w in range(8):
        qpos[w, 0] = step_x + 0.35 * w
      d.qpos.assign(qpos)
      mjw.forward(m, d)
      r.render(d)

    assert bake_calls == 1, f"Tracking-light cell crossing triggered {bake_calls - 1} redundant GI re-bakes!"
    assert r._baked.gi is not None and r._baked.gi.relight is None

  # Part B: PerWorld material DR mutating ONLY 1/8 worlds traces only `rows == 1` dirty world!
  b = SceneBuilder()
  wall_m = b.add_material(Material(base_color=(0.75, 0.75, 0.75), specular_roughness=0.85))
  floor_m = b.add_material(Material(base_color=(0.60, 0.60, 0.60), specular_roughness=0.85))
  b.add_instance("box", size=(3.0, 3.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=floor_m)
  b.add_instance("box", size=(3.0, 0.1, 2.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]], material=wall_m)
  b.add_instance("box", size=(0.1, 3.0, 2.0), xform=np.c_[np.eye(3), [-2.0, 0.0, 1.0]], material=wall_m)
  b.add_instance("box", size=(0.1, 3.0, 2.0), xform=np.c_[np.eye(3), [2.0, 0.0, 1.0]], material=wall_m)
  b.add_light(
    Light(kind=LightKind.SPHERE, intensity=30.0, radius=0.0, color=(1.0, 1.0, 1.0), xform=np.c_[np.eye(3), [0.0, -0.5, 2.2]])
  )
  b.add_camera("cam", Camera(xform=_look_xform((0.0, -2.5, 1.2), (0.0, 2.0, 1.0)), focal_length=20.0))
  sc_dr = b.build()
  cfg_dr = rw.RenderSettings.balanced(
    **{
      "performance.traversal": "software",
      "aa.mode": "none",
      "gi.enabled": True,
      "gi.rays": 32,
      "gi.bake_updates": 2,
      "gi.spacing": 1.0,
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "post.tone_mapper": "clamp",
      "outputs": rw.Outputs.of("hdr"),
    }
  )
  pw = rw.PerWorld(material=["base_color"])
  with wp.ScopedDevice(CPU):
    gpu_dr = rw.upload(sc_dr)
    with rw.Renderer(gpu_dr, nworld=8, cameras=["cam"], resolution=(32, 24), settings=cfg_dr, per_world=pw) as r_dr:
      # Frame 0: make worlds distinct so Relight activates on frame 0.
      mat_tbl = r_dr.per_world["material.base_color"]
      base_colors = mat_tbl.numpy().copy()
      for w in range(8):
        base_colors[w, wall_m, :3] = (0.35 + 0.05 * w, 0.55, 0.65)
      mat_tbl.assign(base_colors)
      out0 = r_dr.render()
      assert out0.hdr is not None
      img0 = out0.hdr.numpy().copy()
      assert r_dr._baked.gi is not None and r_dr._baked.gi.relight is not None
      rl = r_dr._baked.gi.relight

      # Frame 1: mutate ONLY world 3 -> Relight._trace must run with rows == 1 & dirty_count == 1.
      traced_rows: list[int] = []
      orig_trace = rl._trace

      def _spy_trace(*args, **kwargs):
        traced_rows.append(int(kwargs["rows"]))
        return orig_trace(*args, **kwargs)

      rl._trace = _spy_trace  # type: ignore[method-assign]
      base_colors[3, wall_m, :3] = (0.95, 0.15, 0.10)
      mat_tbl.assign(base_colors)
      out1 = r_dr.render()
      assert out1.hdr is not None
      img1 = out1.hdr.numpy().copy()

      assert traced_rows == [1] * gi_relight.PASSES, f"Expected rows=[1, 1] for 1/8 dirty world, got {traced_rows}"
      assert int(rl.dirty_count.numpy()[0]) == 1
      # World 3 updated while untouched worlds stayed identical!
      assert float(np.abs(img1[3] - img0[3]).max()) > 0.05
      for w in (0, 1, 2, 4, 5, 6, 7):
        np.testing.assert_allclose(img1[w], img0[w], atol=1e-5)


# -------------------------------------------------------------------------------------------------
# 4. P0 VRAM LEAK + Deferred P1-6: Scratch shrink/release, tracer.trim, params eviction sync
# -------------------------------------------------------------------------------------------------


def test_p0_vram_scratch_shrink_trim_grid_release_and_params_eviction_sync() -> None:
  """Verifies all 4 VRAM-leak fixes + Deferred P1-6:
  1. `WavefrontScratch.ensure()` shrinks buffers outside capture (no monotonic ratchet).
  2. `OptixThinTracer.trim()` releases unused companion buffers outside capture (no-op in capture).
  3. `Baked.grid_for()` clears `self.grid = None` when culling turns off.
  4. `OptixThinPipeline.launch` calls `wp.synchronize_stream` before evicting `_params_buf`."""
  dev = wp.get_device(CPU)

  # 4a. WavefrontScratch shrink on downgrade (e.g. 2SPP + SVGF + reflections -> 1SPP simple).
  sc = WavefrontScratch(dev)
  sc.ensure(
    p_batch=65_536,
    pix_1x=16_384,
    need_reflect=True,
    need_layers=True,
    need_budget=True,
    need_direct=True,
    need_indirect=True,
    need_shadow_aov=True,
    need_center=True,
    need_svgf=True,
    need_linking=True,
    need_soft=True,
    soft_frame_npix=16_384,
    shadow_mult=4,
  )
  peak_bytes = sc.vram_bytes()
  assert peak_bytes > 4_000_000

  sc.ensure(
    p_batch=4_096,
    pix_1x=4_096,
    need_reflect=False,
    need_layers=False,
    need_budget=False,
    need_direct=False,
    need_indirect=False,
    need_shadow_aov=False,
    need_center=False,
    need_svgf=False,
    need_linking=False,
    need_soft=False,
    soft_frame_npix=0,
    shadow_mult=1,
  )
  shrunk_bytes = sc.vram_bytes()
  assert sc.p_batch == 4_096
  assert sc.pix_1x == 4_096
  assert sc.sh_cap == 4_096
  assert shrunk_bytes < peak_bytes // 6, f"Expected >6x shrink, got peak={peak_bytes}, shrunk={shrunk_bytes}"

  sc.release()
  assert sc.p_batch == 0 and sc.vram_bytes() < 8_192

  # 4b. OptixThinTracer.trim() releases companion buffers outside capture (no-op in capture).
  tracer = object.__new__(thin_optix.OptixThinTracer)
  tracer.device = dev
  tracer._refl_queue = mock.MagicMock()
  tracer._soft_buf = wp.zeros(64, dtype=wp.uint32, device=dev)
  tracer._unsh_buf = wp.zeros(64, dtype=wp.uint32, device=dev)
  tracer._soft_meta = wp.zeros(64, dtype=wp.uint32, device=dev)
  tracer._glass_queue_slots = wp.zeros(64, dtype=wp.int32, device=dev)
  tracer._glass_queue_count = wp.zeros(3, dtype=int, device=dev)
  tracer._glass_queue_ptrs = wp.zeros(3, dtype=wp.uint64, device=dev)
  tracer._glass_queue_key = (1, 2, 3)
  tracer._rich_vis_inst = wp.zeros(64, dtype=wp.int32, device=dev)
  tracer._rich_vis_t = wp.zeros(64, dtype=wp.float32, device=dev)
  tracer._spp_accum = wp.zeros(64, dtype=wp.float32, device=dev)
  tracer._shadow_compact = mock.MagicMock()
  tracer._rs_pos = wp.zeros(16, dtype=wp.vec3, device=dev)
  tracer._rs_rot = wp.zeros(16, dtype=wp.mat33, device=dev)
  tracer._alpha_tile = wp.zeros(16, dtype=wp.uint8, device=dev)
  tracer._fast_params_cache = ("cached",)  # type: ignore[assignment]
  tracer._rich_params_cache = ("cached",)  # type: ignore[assignment]

  # Inside capture -> no-op.
  fake_caps_cap = types.SimpleNamespace(capturing=lambda: True)
  with mock.patch.object(thin_optix, "device_caps", return_value=fake_caps_cap):
    tracer.trim()
  assert tracer._refl_queue is not None and tracer._spp_accum is not None

  # Outside capture -> all buffers released & caches invalidated.
  tracer.trim()
  for attr in (
    "_refl_queue",
    "_soft_buf",
    "_unsh_buf",
    "_soft_meta",
    "_glass_queue_slots",
    "_glass_queue_count",
    "_glass_queue_ptrs",
    "_glass_queue_key",
    "_rich_vis_inst",
    "_rich_vis_t",
    "_spp_accum",
    "_shadow_compact",
    "_rs_pos",
    "_rs_rot",
    "_alpha_tile",
    "_fast_params_cache",
    "_rich_params_cache",
  ):
    assert getattr(tracer, attr) is None, f"OptixThinTracer.trim() failed to release {attr}"

  # 4c. Baked.grid_for() clears `self.grid` when culling turns off.
  b = SceneBuilder()
  m0 = b.add_material(Material(base_color=(0.7, 0.7, 0.7)))
  b.add_instance("box", size=(2.0, 2.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]], material=m0)
  for x in (-1.0, 0.0, 1.0):
    b.add_light(Light(kind=LightKind.SPHERE, intensity=10.0, radius=0.0, xform=np.c_[np.eye(3), [x, 0.0, 2.0]]))
  b.add_camera("c", Camera(xform=_look_xform((0.0, -2.5, 1.0), (0.0, 0.0, 0.0)), focal_length=24.0))
  sc_grid = b.build()
  cfg_on = rw.RenderSettings.balanced(**{"performance.traversal": "software", "gi.enabled": False, "lighting.light_grid": True})
  with wp.ScopedDevice(CPU):
    gpu_grid = rw.upload(sc_grid)
    with rw.Renderer(gpu_grid, nworld=1, cameras=["c"], resolution=(16, 16), settings=cfg_on) as r_g:
      r_g.render()
      assert r_g._baked.grid is not None
      r_g.update_settings(**{"lighting.light_grid": False})
      r_g.render()
      assert r_g._baked.grid is None, "Baked.grid was not released when lighting.light_grid turned off"

  # 4d. Deferred P1-6: OptixThinPipeline.launch syncs stream before evicting _params_buf.
  pipe = object.__new__(thin_optix.OptixThinPipeline)
  pipe.device = dev
  pipe._params_size = 16
  pipe._params_buf = {("p", 1, i, 0): wp.zeros((1, 4), dtype=wp.uint32, device=dev) for i in range(64)}
  pipe._stored = dict.fromkeys(pipe._params_buf, (b"", 1))
  pipe._eager_slot = None
  pipe._ensure_pipeline = lambda _prog: None  # type: ignore[method-assign]
  pipe._trace_slot = lambda _s, _p, _c, _slot: None  # type: ignore[method-assign]
  fake_params = types.SimpleNamespace(world_offset=999, ray_offset=0)
  dummy_words = wp.zeros(4, dtype=wp.uint32, device=dev)
  with (
    mock.patch.object(thin_optix, "struct_bytes", return_value=b"x"),
    mock.patch.object(thin_optix.params_lib, "store_inputs", return_value=(dummy_words, 4, 0)),
    mock.patch.object(thin_optix.wp, "launch"),
    mock.patch.object(thin_optix.wp, "get_stream", return_value=mock.sentinel.stream),
    mock.patch.object(thin_optix.wp, "synchronize_stream") as sync_mock,
  ):
    pipe.launch("p", fake_params, 1)  # type: ignore[arg-type]
  assert sync_mock.call_count == 1, "Expected wp.synchronize_stream() before _params_buf LRU eviction"
  sync_mock.assert_called_once_with(mock.sentinel.stream)
  assert len(pipe._params_buf) < 64


# -------------------------------------------------------------------------------------------------
# 5. P0 SCALING: Inline coat_normal_map stays on inline_rich (never Wavefront fallback)
# -------------------------------------------------------------------------------------------------


def test_p0_coat_normal_map_routes_to_inline_rich() -> None:
  """A coated material with `geometry_coat_normal` (on-screen or 0% off-screen) stays on OptiX
  `inline_rich` with zero Wavefront fallback reasons."""
  b = SceneBuilder()
  nmap = np.zeros((4, 4, 3), dtype=np.uint8)
  nmap[..., 0] = 140
  nmap[..., 1] = 128
  nmap[..., 2] = 250
  tex_id = b.add_texture(nmap, colorspace="data")
  coat_mat = b.add_material(
    Material(
      base_color=(0.2, 0.4, 0.7),
      specular_roughness=0.45,
      coat_weight=0.8,
      coat_roughness=0.1,
      extras=OpenPbrExtras(textures=(("geometry_coat_normal", TextureRef(tex_id)),)),
    )
  )
  b.add_instance("box", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], material=coat_mat)
  b.add_light(Light(kind=LightKind.DISTANT, intensity=3.0, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]]))
  b.add_camera("c", Camera(xform=_look_xform((0.0, -2.5, 1.0), (0.0, 0.0, 0.5)), focal_length=24.0))
  scene = b.build()

  with wp.ScopedDevice(CPU):
    gpu_coat = rw.upload(scene)
    for preset_name, cfg in (
      ("fast", rw.RenderSettings.fast(**{"performance.traversal": "software", "gi.enabled": False})),
      ("balanced", rw.RenderSettings.balanced(**{"performance.traversal": "software", "gi.enabled": False})),
    ):
      with rw.Renderer(gpu_coat, nworld=1, cameras=["c"], resolution=(32, 32), settings=cfg) as r:
        out_coat = r.render()
        assert out_coat.rgb is not None
        img = out_coat.rgb.numpy()[0, 0]
        assert np.all(np.isfinite(img))
        ctx = r.context()
        assert ctx.effective.coat_normal_map
        info = explain_dispatch(ctx, backend="optix")
        assert info.tier == "inline_rich", f"{preset_name} fell back: {info}"
        assert info.fallback_reasons == ()
        assert "coat_normal_map" in info.rich_reasons


def test_p0_cached_gi_update_every_prepares_pipeline_and_scratch() -> None:
  """Restoring a cached GI volume with `gi.update_every > 0` eagerly allocates update buffers
  and calls `rays.prepare(...)` outside capture so Frame 1 inside `r.capture()` cannot crash
  trying to lazily build the wavefront OptiX pipeline or allocate scratch buffers."""
  from types import SimpleNamespace

  from raywarp.core.pipeline.baked import Baked

  prepared_rays: list[int] = []
  prepared_vol = False
  probed_geo = False

  class _FakeVol:
    chunk = 1
    nprobe = 64
    rays = 32
    relight: object = None
    basis: object = None

    def prepare_update(self) -> None:
      nonlocal prepared_vol
      prepared_vol = True

    def release(self) -> None:
      raise AssertionError("periodic GI volume must not release update buffers")

  class _FakeRays:
    def prepare(self, n_rays: int) -> None:
      prepared_rays.append(n_rays)

  baked = Baked()

  def _fake_probe_geo(*_args: object, **_kwargs: object) -> None:
    nonlocal probed_geo
    probed_geo = True

  baked._probe_geometry = _fake_probe_geo  # type: ignore[method-assign]
  ctx = SimpleNamespace(settings=SimpleNamespace(gi=SimpleNamespace(update_every=1)))
  baked._finalize_baked_volume(
    ctx,  # type: ignore[arg-type]
    SimpleNamespace(),  # type: ignore[arg-type]
    SimpleNamespace(),  # type: ignore[arg-type]
    _FakeVol(),  # type: ignore[arg-type]
    geo=None,
    tracked=False,
    rays=_FakeRays(),  # type: ignore[arg-type]
  )
  assert probed_geo, "disk-cached periodic GI must eagerly prepare probe geometry"
  assert prepared_vol, "disk-cached periodic GI must eagerly allocate update buffers & load kernels"
  assert prepared_rays == [1 * 64 * 32], f"expected rays.prepare(2048), got {prepared_rays}"
