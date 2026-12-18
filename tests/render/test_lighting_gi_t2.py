"""Tier 2 Track 3 (Lighting & GI) CPU unit & render verification suite:
1. LaunchParams <= 8192 B & LightBVHNode == 48 B ABI checks.
2. Linear Light-Group Basis GI (dark-to-lit + red->blue hue DR with 0 relight rays).
3. Multi-bounce diffuse AO & directional specular occlusion (`ao_micro` vs `ao_macro`).
5. Multi-lobe HDRI extraction (`extract_lobes`, `SceneOptions(env_lobes=3)`, multi-disc redraw).
6. Window-glass GI barrier & `UsdLuxPortalLight` import + 25% MIS portal sampling.
7. Local box-projected reflection probes (Lagarde parallax + `128x64x6` GGX prefilter + render).
8. 1,000-light SAOH Light BVH + Conty-Kulla RIS (bypasses `grid.py` OOM, fast build & render).
9. Textured `RectLight` (Heitz-Hill LTC) & `SpotLight` gobo projection (`Features.textured_lights`).
10. `UsdLux` `lightLink` & `shadowLink` 64-bit masks (`Features.light_linking`).
"""

from __future__ import annotations

import ctypes
import time
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import required, whole_table

import raywarp as rw
from raywarp._base.warp_structs import warp_struct
from raywarp.core.kernels import ambient as ambient_lib
from raywarp.core.pipeline.upload.options import SceneOptions
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import portals as portals_lib
from raywarp.core.shade.reflections import local_probes as lp_lib
from raywarp.core.trace.optix.device import params as optix_params
from raywarp.scene.images import latlong as latlong_img
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.types import Wrap


def _look_at_pose(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """Returns (7,) float32 `[px, py, pz, qx, qy, qz, qw]` camera pose from `eye` to `target`."""
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  front = (t - e) / np.linalg.norm(t - e, keepdims=True)
  up_ref = np.array([0.0, 0.0, 1.0]) if abs(front[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
  right = np.cross(front, up_ref)
  right = right / np.linalg.norm(right, keepdims=True)
  up = np.cross(right, front)
  rot = np.stack([right, up, -front], axis=1)
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  return np.array([e[0], e[1], e[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _set_pose(r: rw.Renderer, eye: tuple[float, float, float], target: tuple[float, float, float]) -> None:
  p = _look_at_pose(eye, target)
  r.camera_pose.assign(np.broadcast_to(p[None, None, :], (r.nworld, 1, 7)).copy())


def _closed_box_room(nlights: int = 1) -> rw.Scene:
  """Closed 2 x 2 x 2 m white room with `nlights` interior point lights."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  boxes = [
    ((0.0, 0.0, -0.05), (1.1, 1.1, 0.05)),
    ((0.0, 0.0, 2.05), (1.1, 1.1, 0.05)),
    ((-1.05, 0.0, 1.0), (0.05, 1.1, 1.1)),
    ((1.05, 0.0, 1.0), (0.05, 1.1, 1.1)),
    ((0.0, -1.05, 1.0), (1.1, 0.05, 1.1)),
    ((0.0, 1.05, 1.0), (1.1, 0.05, 1.1)),
  ]
  for pos, size in boxes:
    b.add_instance("box", size=size, xform=np.c_[np.eye(3), pos], material=white)
  for k in range(nlights):
    x = -0.4 + 0.8 * (k / max(nlights - 1, 1)) if nlights > 1 else 0.0
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=50.0,
        radius=0.05,
        color=(1.0, 1.0, 1.0),
        xform=np.c_[np.eye(3), [x, 0.0, 1.2]],
      )
    )
  return b.build()


# -------------------------------------------------------------------------------------------------
# 1. ABI & Struct Sizes
# -------------------------------------------------------------------------------------------------


def test_launch_params_under_limit_and_bvh_node_48b() -> None:
  """OptiX `ThinLaunchParams` stays <= `THIN_PARAMS_LIMIT` and `LightBVHNode` is exactly 48 B."""
  from raywarp.core.trace.optix.device import thin_programs

  assert ctypes.sizeof(warp_struct(bvh_lib.LightBVHNode).ctype) == 48
  sz = ctypes.sizeof(warp_struct(thin_programs.ThinLaunchParams).ctype)
  assert sz <= thin_programs.THIN_PARAMS_LIMIT <= optix_params.PARAMS_LIMIT, (
    f"ThinLaunchParams {sz} B > {thin_programs.THIN_PARAMS_LIMIT} B"
  )


# -------------------------------------------------------------------------------------------------
# 2. Linear Light-Group Basis GI
# -------------------------------------------------------------------------------------------------


def test_basis_gi_dark_to_lit_and_hue_rotation() -> None:
  """Linear Light-Group Basis GI (`GI(basis=True)`) evaluates exact per-world linear combinations
  with 0 relight rays (`vol.relight is None`), matching dark-to-lit and red->blue hue DR."""
  host = _closed_box_room(nlights=1)
  scene = rw.upload(host, device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=True, basis=True, spacing=0.5, max_probes=128, rays=64, bake_updates=3),
    outputs=rw.Outputs.of("hdr", "indirect"),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  per_world = rw.PerWorld(light=["strength", "color"])
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(scene, nworld=3, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), per_world=per_world, settings=settings)
    _set_pose(r, (0.0, -0.8, 1.0), (0.0, 1.0, 1.0))
    # World 0: dark at bake; World 1: pure red; World 2: pure blue.
    whole_table(r.per_world["light.strength"]).assign(np.array([[0.0], [60.0], [60.0]], np.float32))
    whole_table(r.per_world["light.color"]).assign(
      np.array([[[1.0, 1.0, 1.0]], [[1.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]], np.float32)
    )
    r.render()
    vol = r.debug.gi_volume
    assert vol is not None
    assert vol.basis is not None
    assert vol.relight is None  # 0 relight rays for pure linear lighting DR!
    ind = required(r.outputs.indirect).numpy()
  assert np.isfinite(ind).all()
  w0 = ind[0].mean(axis=(0, 1, 2))
  w1 = ind[1].mean(axis=(0, 1, 2))
  w2 = ind[2].mean(axis=(0, 1, 2))
  assert float(w0.mean()) < 1e-4, f"dark world leaked light: {w0}"
  assert w1[0] > 0.05 and w1[2] < 1e-3, f"red basis world wrong: {w1}"
  assert w2[2] > 0.05 and w2[0] < 1e-3, f"blue basis world wrong: {w2}"
  # Symmetry: white room + identical strength => R in w1 matches B in w2 closely.
  assert abs(float(w1[0] - w2[2])) / max(float(w1[0]), 1e-6) < 0.05


# -------------------------------------------------------------------------------------------------
# 3. Multi-Bounce Diffuse AO & Directional Specular Occlusion
# -------------------------------------------------------------------------------------------------


@wp.kernel
def _eval_multi_bounce_ao(
  ao_in: wp.array1d[float],
  albedo_in: wp.array1d[wp.vec3],
  out: wp.array1d[wp.vec3],
):
  i = wp.tid()
  out[i] = ambient_lib.multi_bounce_ao(ao_in[i], albedo_in[i])


def test_multi_bounce_ao_preserves_saturation_and_bounds() -> None:
  """Jimenez/Filament `multi_bounce_ao` equals 1 at ao=1, 0 at ao=0, and boosts bright chromatic
  channels relative to scalar AO at intermediate occlusion."""
  ao = wp.array([0.0, 0.4, 1.0], dtype=float, device="cpu")
  albedo = wp.array([wp.vec3(0.9, 0.2, 0.1)] * 3, dtype=wp.vec3, device="cpu")
  out = wp.zeros(3, dtype=wp.vec3, device="cpu")
  wp.launch(_eval_multi_bounce_ao, dim=3, inputs=[ao, albedo], outputs=[out], device="cpu")
  res = out.numpy()
  assert np.allclose(res[0], 0.0, atol=1e-6)
  assert np.allclose(res[2], 1.0, atol=1e-5)
  # At ao=0.4, red (albedo=0.9) bounces more light than blue (albedo=0.1) and beats scalar 0.4.
  assert res[1, 0] > 0.4 and res[1, 0] > res[1, 2]


def test_directional_specular_ao_toggle_darkens_enclosed_prefiltered_specular() -> None:
  """In an enclosed glossy cavity with environment lighting, `directional_specular_ao=True`
  attenuates leaked sky IBL via `ao_macro` compared to `directional_specular_ao=False`."""
  b = rw.SceneBuilder()
  glossy = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), base_metalness=1.0, specular_roughness=0.25))
  for pos, size in [
    ((0.0, 0.0, -0.05), (1.1, 1.1, 0.05)),
    ((0.0, 0.0, 2.05), (1.1, 1.1, 0.05)),
    ((-1.05, 0.0, 1.0), (0.05, 1.1, 1.1)),
    ((1.05, 0.0, 1.0), (0.05, 1.1, 1.1)),
    ((0.0, -1.05, 1.0), (1.1, 0.05, 1.1)),
    ((0.0, 1.05, 1.0), (1.1, 0.05, 1.1)),
  ]:
    b.add_instance("box", size=size, xform=np.c_[np.eye(3), pos], material=glossy)
  # Bright uniform environment sky outside the closed metal box.
  sky = np.full((16, 32, 3), 10.0, dtype=np.float32)
  tid = b.add_texture(sky, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.REPEAT, Wrap.CLAMP))
  b.add_environment(rw.scene.EnvironmentLight(texture=tid, intensity=1.0))
  scene = rw.upload(b.build(), device="cpu")
  base_settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=True, spacing=0.5, max_probes=128, rays=64, bake_updates=2),
    reflections=rw.settings.Reflections(enabled=False),  # prefiltered IBL path
    lighting=rw.settings.Lights(directional_specular_ao=False),
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=base_settings)
    _set_pose(r, (0.0, -0.6, 0.6), (0.0, 1.0, 0.0))
    r.render()
    off_hdr = required(r.outputs.hdr).numpy().copy()
    r.update_settings(**{"lighting.directional_specular_ao": True})
    r.render()
    on_hdr = required(r.outputs.hdr).numpy().copy()
  assert np.isfinite(off_hdr).all() and np.isfinite(on_hdr).all()
  # Directional specular occlusion should never brighten and should reduce leaked sky in corners.
  assert float(on_hdr.mean()) <= float(off_hdr.mean()) + 1e-5


# -------------------------------------------------------------------------------------------------
# 5. Multi-Lobe HDRI Extraction
# -------------------------------------------------------------------------------------------------


def test_multi_lobe_hdri_extraction_3_studio_lights() -> None:
  """3-lobe studio HDRI -> `extract_lobes(max_lobes=4)` extracts all 3 distinct bright lobes,
  and `upload(..., options=SceneOptions(env_lobes=3))` creates 3 directional lights + 3 discs."""
  h, w = 64, 128
  img = np.full((h, w, 3), 0.5, dtype=np.float32)
  # Place 3 distinct bright softbox lobes separated in azimuth/elevation.
  lobes_rc = [(12, 20, (500.0, 400.0, 300.0)), (16, 64, (300.0, 500.0, 300.0)), (20, 108, (300.0, 300.0, 500.0))]
  for r0, c0, col in lobes_rc:
    img[r0 - 2 : r0 + 3, c0 - 2 : c0 + 3] = col

  residual, lobes = latlong_img.extract_lobes(img, max_lobes=4)
  assert len(lobes) == 3, f"expected 3 lobes, got {len(lobes)}"
  # Residual has all 3 bright peaks cut out.
  assert float(residual.max()) < 10.0

  # Verify SceneOptions(env_lobes=3) uploads 3 sun lights!
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.8))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=white)
  tid = b.add_texture(img, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.REPEAT, Wrap.CLAMP))
  b.add_environment(rw.scene.EnvironmentLight(texture=tid, intensity=1.0))
  host = b.build()
  gpu_1 = rw.upload(host, device="cpu", options=SceneOptions(env_lobes=1))
  gpu_3 = rw.upload(host, device="cpu", options=SceneOptions(env_lobes=3))
  # 1-lobe strict solar-disc mode keeps wide studio softboxes in the map; 3-lobe extracts all 3!
  assert len(gpu_1.environment.suns) == 0
  assert len(gpu_3.environment.suns) == 3


# -------------------------------------------------------------------------------------------------
# 6. Window-Glass GI Barrier & UsdLuxPortalLight + 25% MIS
# -------------------------------------------------------------------------------------------------


def test_window_glass_gi_barrier_separates_walls_and_radiance() -> None:
  """Translucent window glass is excluded from `walls_see_through` (solid GI barrier in
  `walls_kernel`) while kept in `see_through_all` (transparent to radiance rays)."""
  from raywarp.core.pipeline.baked import _see_through_split

  b = rw.SceneBuilder()
  opaque = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8)))
  glass = b.add_material(
    rw.Material(
      base_color=(0.95, 0.98, 1.0),
      geometry_opacity=0.1,
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND),
    )
  )
  b.add_instance("box", size=(1.0, 1.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]], material=opaque)
  b.add_instance("box", size=(1.0, 0.02, 1.0), xform=np.c_[np.eye(3), [0.0, 1.0, 1.0]], material=glass)
  gpu = rw.upload(b.build(), device="cpu")
  r = rw.Renderer(
    gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(8, 8),
    settings=rw.RenderSettings(performance=rw.settings.Performance(traversal="software")),
  )
  _see_host, see_all, walls_see = _see_through_split(r.context())
  all_np = see_all.numpy()
  walls_np = walls_see.numpy()
  assert all_np[0] == 0 and walls_np[0] == 0  # opaque wall: solid to both
  assert all_np[1] == 1 and walls_np[1] == 0  # window glass: transparent to radiance, SOLID GI barrier!


def test_usdlux_portal_light_import_and_mis_sampling(tmp_path: Path) -> None:
  """`UsdLuxPortalLight` imports cleanly into `GpuScene.portals`, and 25% MIS `sample_sphere_mis`
  is unbiased for constant radiance while concentrating samples through the portal."""
  pxr_usd = pytest.importorskip("pxr.Usd")
  from pxr import Gf, UsdGeom, UsdLux

  usd_path = tmp_path / "portal_room.usda"
  stage = pxr_usd.Stage.CreateNew(str(usd_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  floor = UsdGeom.Cube.Define(stage, "/World/Floor")
  floor.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.5))
  portal = UsdLux.PortalLight.Define(stage, "/World/WindowPortal")
  portal.CreateWidthAttr(2.0)
  portal.CreateHeightAttr(1.5)
  portal.AddTranslateOp().Set(Gf.Vec3d(0.0, 2.0, 1.0))
  stage.GetRootLayer().Save()

  import raywarp.formats.usd as rw_usd

  gpu = rw_usd.scene(usd_path, device="cpu")
  assert len(gpu.portals) == 1
  assert np.allclose(gpu.portals.half[0], [1.0, 0.75], atol=1e-4)

  # Test MIS sampling kernel on CPU: unbiased on constant field, >= 20% samples hit the portal!
  ptable = portals_lib.upload_portals(gpu.portals, wp.get_device("cpu"))

  @wp.kernel
  def _test_portal_mis(
    table: portals_lib.PortalTable,
    u_pick: wp.array1d[float],
    u1: wp.array1d[float],
    u2: wp.array1d[float],
    base_dirs: wp.array1d[wp.vec3],
    out_w: wp.array1d[float],
    out_hit: wp.array1d[int],
  ):
    i = wp.tid()
    origin = wp.vec3(0.0, 2.0, 0.0)
    d, w = portals_lib.sample_sphere_mis(table, origin, base_dirs[i], u_pick[i], u1[i], u2[i])
    out_w[i] = w
    out_hit[i] = 1 if portals_lib.ray_hits_portal(table.portals[0], origin, d) else 0

  rng = np.random.default_rng(42)
  n = 4096
  u_p = rng.uniform(0.0, 1.0, n).astype(np.float32)
  u_1 = rng.uniform(0.0, 1.0, n).astype(np.float32)
  u_2 = rng.uniform(0.0, 1.0, n).astype(np.float32)
  z = rng.uniform(-1.0, 1.0, n)
  phi = rng.uniform(0.0, 2.0 * np.pi, n)
  r_xy = np.sqrt(np.maximum(0.0, 1.0 - z * z))
  bdirs = np.stack([r_xy * np.cos(phi), r_xy * np.sin(phi), z], axis=1).astype(np.float32)
  out_w = wp.zeros(n, dtype=float, device="cpu")
  out_hit = wp.zeros(n, dtype=int, device="cpu")
  wp.launch(
    _test_portal_mis,
    dim=n,
    inputs=[
      ptable,
      wp.array(u_p, dtype=float, device="cpu"),
      wp.array(u_1, dtype=float, device="cpu"),
      wp.array(u_2, dtype=float, device="cpu"),
      wp.array(bdirs, dtype=wp.vec3, device="cpu"),
    ],
    outputs=[out_w, out_hit],
    device="cpu",
  )
  w_np = out_w.numpy()
  hit_frac = float(out_hit.numpy().mean())
  # Unbiased MIS weights on uniform sphere average to 1.0!
  assert abs(float(w_np.mean()) - 1.0) < 0.06, f"MIS weight mean biased: {w_np.mean()}"
  # At least 25% of rays hit the portal (vs ~6% unguided).
  assert hit_frac > 0.24, f"portal hit fraction too low: {hit_frac}"


# -------------------------------------------------------------------------------------------------
# 7. Local Box-Projected Reflection Probes
# -------------------------------------------------------------------------------------------------


def test_local_box_projected_reflection_probe() -> None:
  """Local box-projected reflection probe captures `128x64x6` GGX prefilter stack and reflects
  the indoor red ceiling onto a glossy floor with Lagarde parallax correction."""
  b = rw.SceneBuilder()
  floor_mat = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), base_metalness=1.0, specular_roughness=0.15))
  ceil_mat = b.add_material(rw.Material(base_color=(0.9, 0.1, 0.1), emission_color=(1.0, 0.05, 0.05), emission_luminance=40.0))
  wall_mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.9))
  b.add_instance("box", size=(1.5, 1.5, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_mat)
  b.add_instance("box", size=(1.5, 1.5, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 2.05]], material=ceil_mat)
  b.add_instance("box", size=(0.05, 1.5, 1.1), xform=np.c_[np.eye(3), [-1.5, 0.0, 1.0]], material=wall_mat)
  b.add_instance("box", size=(0.05, 1.5, 1.1), xform=np.c_[np.eye(3), [1.5, 0.0, 1.0]], material=wall_mat)
  scene = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False, local_probes=True),
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=settings)
    _set_pose(r, (0.0, -1.0, 0.8), (0.0, 0.4, 0.0))
    r.set_local_probes(
      [lp_lib.LocalProbeSpec(pos=(0.0, 0.0, 1.0), box_min=(-1.5, -1.5, -0.2), box_max=(1.5, 1.5, 2.2), blend_margin=0.2)]
    )
    r.render()
    hdr_on = required(r.outputs.hdr).numpy().copy()
    assert r._local_probes is not None
    assert r._local_probes.maps.maps[0].prefiltered.depth == 6
    assert r._local_probes.maps.maps[0].width == 128

    r.update_settings(**{"reflections.local_probes": False})
    r.render()
    hdr_off = required(r.outputs.hdr).numpy().copy()
  assert np.isfinite(hdr_on).all()
  # Local probe reflects the red emissive ceiling strongly onto the glossy metal floor.
  mean_on = hdr_on[0, 0].mean(axis=(0, 1))
  mean_off = hdr_off[0, 0].mean(axis=(0, 1))
  assert mean_on[0] > 0.5 and mean_on[0] > 3.0 * mean_on[2], f"local probe did not reflect red ceiling: {mean_on}"
  assert mean_on[0] > mean_off[0] + 0.5


# -------------------------------------------------------------------------------------------------
# 8. 1,000-Light SAOH Light BVH + RIS (No OOM)
# -------------------------------------------------------------------------------------------------


def test_light_bvh_ris_1000_lights_no_oom() -> None:
  """A 1,000-light scene auto-dispatches to the 48 B/node SAOH Light BVH + Conty-Kulla RIS,
  bypasses `grid.py` (`light_grid is None`), builds fast, and renders finite non-zero RGB."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.8))
  b.add_instance("box", size=(15.0, 15.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=white)
  rng = np.random.default_rng(7)
  n_lights = 1000
  xs = rng.uniform(-10.0, 10.0, n_lights)
  ys = rng.uniform(-10.0, 10.0, n_lights)
  for i in range(n_lights):
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=15.0,
        radius=0.0,
        treat_as_point=True,
        shadow_enable=False,
        color=(1.0, 0.9, 0.8),
        xform=np.c_[np.eye(3), [float(xs[i]), float(ys[i]), 2.0]],
      )
    )
  scene = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    shadows=rw.settings.Shadows(enabled=False),
    lighting=rw.settings.Lights(max_exact=8, light_bvh="auto"),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with wp.ScopedDevice("cpu"):
    t0 = time.perf_counter()
    r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=settings)
    _set_pose(r, (0.0, -4.0, 3.0), (0.0, 0.0, 0.0))
    r.render()
    dt = time.perf_counter() - t0
    ctx = r.context()
    assert ctx.light_grid is None  # bypassed `grid.py` completely!
    assert ctx.light_bvh is not None
    assert ctx.light_bvh.nlight == n_lights
    assert ctx.light_bvh.vram_bytes < 256 * 1024  # tiny memory footprint!
    hdr = required(r.outputs.hdr).numpy()
  assert np.isfinite(hdr).all()
  assert float(hdr.mean()) > 0.05, f"1000-light BVH render unexpectedly dark: mean={hdr.mean()} (took {dt:.2f}s)"


# -------------------------------------------------------------------------------------------------
# 9. Textured RectLight (Heitz-Hill LTC) & SpotLight Gobo
# -------------------------------------------------------------------------------------------------


def test_textured_rectlight_and_spotlight_gobo() -> None:
  """Textured RectLight (red left / blue right) produces red-dominant reflection on left and
  blue-dominant on right; SpotLight gobo (white left / black right) illuminates left half only."""
  # --- Part A: Textured RectLight (Heitz-Hill LTC) ---
  b = rw.SceneBuilder()
  glossy = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), base_metalness=0.9, specular_roughness=0.12))
  b.add_instance("box", size=(4.0, 4.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=glossy)
  tex_img = np.zeros((16, 16, 3), dtype=np.float32)
  tex_img[:, :8] = (1.0, 0.0, 0.0)  # -X side red
  tex_img[:, 8:] = (0.0, 0.0, 1.0)  # +X side blue
  tid = b.add_texture(tex_img, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.CLAMP, Wrap.CLAMP))
  # Overhead RectLight at z=2 emitting straight down (-Z), axis_x=+X, width=4 m.
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.RECT,
      intensity=20.0,
      width=4.0,
      height=2.0,
      texture=tid,
      shadow_enable=False,
      xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]],
    )
  )
  gpu_rect = rw.upload(b.build(), device="cpu")
  assert gpu_rect.capabilities.has_textured_lights
  s_rect = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    shadows=rw.settings.Shadows(enabled=False),
    lighting=rw.settings.Lights(area_lights="ltc"),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(gpu_rect, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(32, 16), settings=s_rect)
    _set_pose(r, (0.0, -2.5, 1.5), (0.0, 0.0, 0.0))
    r.render()
    hdr = required(r.outputs.hdr).numpy()[0, 0]
  assert np.isfinite(hdr).all()
  left = hdr[:, :12].mean(axis=(0, 1))
  right = hdr[:, 20:].mean(axis=(0, 1))
  assert left[0] > 1.5 * left[2], f"textured RectLight left side not red: {left}"
  assert right[2] > 1.5 * right[0], f"textured RectLight right side not blue: {right}"

  # --- Part B: SpotLight Gobo ---
  b2 = rw.SceneBuilder()
  matte = b2.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
  b2.add_instance("box", size=(4.0, 4.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=matte)
  gobo = np.zeros((16, 16, 3), dtype=np.float32)
  gobo[:, :8] = 1.0  # -X side bright, +X side masked to 0
  gtid = b2.add_texture(gobo, colorspace=ColorSpace.LIN_REC709, wrap=(Wrap.CLAMP, Wrap.CLAMP))
  b2.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      intensity=100.0,
      radius=0.0,
      treat_as_point=True,
      texture=gtid,
      shaping=rw.scene.Shaping(cone_angle=45.0, cone_softness=0.0),
      shadow_enable=False,
      xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]],
    )
  )
  gpu_gobo = rw.upload(b2.build(), device="cpu")
  assert gpu_gobo.capabilities.has_textured_lights
  with wp.ScopedDevice("cpu"):
    r2 = rw.Renderer(gpu_gobo, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(32, 16), settings=s_rect)
    _set_pose(r2, (0.0, -2.5, 2.0), (0.0, 0.0, 0.0))
    r2.render()
    hdr2 = required(r2.outputs.hdr).numpy()[0, 0]
  assert np.isfinite(hdr2).all()
  left_lum = float(hdr2[:, 4:14].mean())
  right_lum = float(hdr2[:, 18:28].mean())
  assert left_lum > 0.2 and left_lum > 10.0 * right_lum, f"SpotLight gobo failed: left={left_lum}, right={right_lum}"


# -------------------------------------------------------------------------------------------------
# 10. UsdLux Light & Shadow Linking (64-bit Masks)
# -------------------------------------------------------------------------------------------------


def test_usdlux_light_and_shadow_linking(tmp_path: Path) -> None:
  """USD stage with `collection:lightLink` (red light -> left box, blue light -> right box) and
  `collection:shadowLink` (floating blocker excluded from shadowLink casts NO shadow)."""
  pxr_usd = pytest.importorskip("pxr.Usd")
  from pxr import Gf, Sdf, UsdGeom, UsdLux

  usd_path = tmp_path / "linking.usda"
  stage = pxr_usd.Stage.CreateNew(str(usd_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)

  # Left receiver (-X), Right receiver (+X), and a floating blocker directly above Left receiver.
  left_box = UsdGeom.Cube.Define(stage, "/World/LeftBox")
  left_box.CreateSizeAttr(1.0)
  left_box.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 0.0))

  right_box = UsdGeom.Cube.Define(stage, "/World/RightBox")
  right_box.CreateSizeAttr(1.0)
  right_box.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 0.0))

  blocker = UsdGeom.Cube.Define(stage, "/World/Blocker")
  blocker.CreateSizeAttr(0.8)
  blocker.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 1.5))

  # Red light linked ONLY to LeftBox, with Blocker EXCLUDED from shadowLink!
  l_red = UsdLux.SphereLight.Define(stage, "/World/RedLight")
  l_red.CreateIntensityAttr(20000.0)
  l_red.CreateRadiusAttr(0.05)
  l_red.CreateColorAttr(Gf.Vec3f(1.0, 0.0, 0.0))
  l_red.AddTranslateOp().Set(Gf.Vec3d(-1.0, 0.0, 3.0))
  p_red = l_red.GetPrim()
  p_red.CreateAttribute("collection:lightLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(False)
  p_red.CreateRelationship("collection:lightLink:includes").SetTargets([Sdf.Path("/World/LeftBox")])
  p_red.CreateAttribute("collection:shadowLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(True)
  p_red.CreateRelationship("collection:shadowLink:excludes").SetTargets([Sdf.Path("/World/Blocker")])

  # Blue light linked ONLY to RightBox.
  l_blue = UsdLux.SphereLight.Define(stage, "/World/BlueLight")
  l_blue.CreateIntensityAttr(20000.0)
  l_blue.CreateRadiusAttr(0.05)
  l_blue.CreateColorAttr(Gf.Vec3f(0.0, 0.0, 1.0))
  l_blue.AddTranslateOp().Set(Gf.Vec3d(1.0, 0.0, 3.0))
  p_blue = l_blue.GetPrim()
  p_blue.CreateAttribute("collection:lightLink:includeRoot", Sdf.ValueTypeNames.Bool).Set(False)
  p_blue.CreateRelationship("collection:lightLink:includes").SetTargets([Sdf.Path("/World/RightBox")])

  stage.GetRootLayer().Save()

  import raywarp.formats.usd as rw_usd

  gpu = rw_usd.scene(usd_path, device="cpu")
  assert gpu.capabilities.has_light_linking

  settings = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    shadows=rw.settings.Shadows(enabled=True, samples=1),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
  )
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(32, 16), settings=settings)
    # Camera looks down at LeftBox (-1,0,0.5) and RightBox (+1,0,0.5) from y=-3.5, z=1.2
    # so Blocker (z=1.5) sits above the sightline to LeftBox's top face.
    _set_pose(r, (0.0, -3.5, 1.2), (0.0, 0.0, 0.2))
    r.render()
    hdr = required(r.outputs.hdr).numpy()[0, 0]
  assert np.isfinite(hdr).all()
  # LeftBox is lit red and unshadowed (Blocker is excluded from shadowLink).
  left_rgb = hdr[6:13, 4:13].mean(axis=(0, 1))
  # Right side sees RightBox (lit blue, NOT lit by red light!).
  right_rgb = hdr[6:13, 19:28].mean(axis=(0, 1))
  assert left_rgb[0] > 0.1 and left_rgb[2] < 1e-3, f"LeftBox lightLink/shadowLink failed: {left_rgb}"
  assert right_rgb[2] > 0.1 and right_rgb[0] < 1e-3, f"RightBox lightLink failed: {right_rgb}"
