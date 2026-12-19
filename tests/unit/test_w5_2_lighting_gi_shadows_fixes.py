"""Wave-5 Lane 2 (`W5-2`) regression tests: Lighting, IES, Dynamic Lights, GI, Shadows,
Reflections, Local Probes & AO fixes."""

from __future__ import annotations

import dataclasses
import inspect
import math
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.records import record_field
from raywarp._base.types import ROW_MEDIUM, LayerFlag, LightShape, LightType
from raywarp._base.warp_structs import warp_struct
from raywarp.core.kernels import layer, lighting, probe, reflections, wf_common, wf_gi, wf_primary, wf_secondary
from raywarp.core.kernels.abi import structs as kernel_structs
from raywarp.core.kernels.abi.output_layout import (
  OUT_HDR,
  OUT_INDIRECT,
  OUT_METALLIC,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_ROUGHNESS,
)
from raywarp.core.kernels.abi.rays import Hit
from raywarp.core.pipeline import bake_keys
from raywarp.core.pipeline.worlds import tables as world_tables
from raywarp.core.shade.ao import rtao as rtao_lib
from raywarp.core.shade.gi import atlas as gi_atlas
from raywarp.core.shade.gi import basis as gi_basis
from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi import probes as gi_probes
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.gi import schedule as gi_schedule
from raywarp.core.shade.gi import volume as gi_volume
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import evaluators as light_evals
from raywarp.core.shade.lights import grid as light_grid
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import sources as light_sources
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.materials.material import SurfaceExt
from raywarp.core.shade.shadows import compaction as sh_compaction


def _box_room_builder(*, nlight: int = 1, wall_color: tuple[float, float, float] = (0.7, 0.7, 0.7)) -> rw.SceneBuilder:
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=wall_color, specular_roughness=0.85, specular_weight=0.1))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=m)
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 2.05]], material=m)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]], material=m)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=np.c_[np.eye(3), [0.0, -2.0, 1.0]], material=m)
  b.add_instance("box", size=(0.05, 2.0, 1.0), xform=np.c_[np.eye(3), [2.0, 0.0, 1.0]], material=m)
  b.add_instance("box", size=(0.05, 2.0, 1.0), xform=np.c_[np.eye(3), [-2.0, 0.0, 1.0]], material=m)
  for i in range(nlight):
    x = -0.8 + 1.6 * (i / max(nlight - 1, 1)) if nlight > 1 else 0.0
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=5000.0,
        color=(1.0, 1.0, 1.0),
        radius=0.05,
        xform=np.c_[np.eye(3), [x, 0.0, 1.6]],
      )
    )
  return b


@pytest.mark.slow  # ~8.5s full CPU Basis GI bake + nonlinear rebake + update_gi render
def test_p0_l1_basis_gi_tracks_nonlinear_changes_and_update_gi() -> None:
  """P0-L1: `gi.basis=True` tracks non-linear shared changes (light.pos, wall albedo) and
  honors `update_gi()` instead of returning early before `groups.track`."""
  with wp.ScopedDevice("cpu"):
    b = _box_room_builder(nlight=1, wall_color=(0.8, 0.2, 0.2))
    scene = rw.upload(b.build())
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr", "indirect"),
      performance=rw.settings.Performance(traversal="software"),
      environment=rw.settings.Environment(enabled=False),
      exposure=rw.settings.Exposure(mode="manual", ev100=4.0),
      gi=rw.settings.GI(enabled=True, basis=True, spacing=0.6, max_probes=64, rays=32, bake_updates=2),
    )
    pw = rw.PerWorld(material=["base_color"])
    with rw.Renderer(
      scene, nworld=1, cameras=[rw.CameraSpec(fovy=70.0)], resolution=(8, 8), settings=settings, per_world=pw
    ) as r:
      r.camera_pose.assign(np.array([[[0.0, -1.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], np.float32))
      r.render()
      assert r.debug.gi_volume is not None and r.debug.gi_volume.basis is not None
      bakes_0 = len(r.debug.gi_rebakes().bakes)
      assert r.outputs.indirect is not None
      ind_red = r.outputs.indirect.numpy()[0, 0].copy()
      assert ind_red[..., 0].mean() > ind_red[..., 2].mean()

      # Non-linear wall albedo change (red -> blue) must invalidate & rebake basis GI cleanly.
      r.per_world["material.base_color"].assign(np.array([[[0.2, 0.2, 0.8, 1.0]]], np.float32))
      r.render()
      assert len(r.debug.gi_rebakes().bakes) > bakes_0
      ind_blue = r.outputs.indirect.numpy()[0, 0].copy()
      assert ind_blue[..., 2].mean() > ind_blue[..., 0].mean()

      # Explicit `update_gi()` must be serviced for `gi.basis=True`.
      updates_before = r.debug.gi_rebakes().updates
      r.update_gi(updates=1)
      r.render()
      assert r.debug.gi_rebakes().updates == updates_before + 1


def test_p0_l1_basis_reference_lights_no_cross_leak_and_cube_budget() -> None:
  """P0-L1: `nlight > 7` aggregated group never activates dark sibling lights when world 0 is
  already lit (zero cross-light leakage), unit basis clears stale auto-range, and `CubeTexture`
  enforces `budget` on `shared_walls` / `ProbeVolume(basis=True)`."""
  dev = wp.get_device("cpu")
  power = np.array([100, 90, 80, 70, 60, 50, 40, 0, 0], dtype=np.float32)
  vol = gi_volume.ProbeVolume(
    np.array([-1.0, -1.0, 0.0]),
    np.array([1.0, 1.0, 2.0]),
    spacing=1.0,
    cell=0.5,
    settings=rw.settings.GI(enabled=True, basis=True, max_probes=16, rays=16),
    scale=1.0,
    device=dev,
    basis_groups=9,
  )
  basis = gi_basis.BasisVolume(vol, nworld=2, nlight=9, power=power)

  light_dtype = np.dtype(warp_struct(punctual.Light).ctype)
  packed_np = np.zeros((2, 9), dtype=light_dtype)
  record_field(packed_np, "active")[:, :7] = True
  record_field(packed_np, "color")[:, :7] = (1.0, 1.0, 1.0)
  record_field(packed_np, "intensity")[:, :7] = power[:7]
  record_field(packed_np, "color_intensity")[:, :7] = power[:7, None]
  record_field(packed_np, "active")[1, 7] = True
  record_field(packed_np, "color")[1, 7] = (0.0, 1.0, 0.0)
  record_field(packed_np, "intensity")[1, 7] = 20.0
  record_field(packed_np, "color_intensity")[1, 7] = (0.0, 20.0, 0.0)
  all_lights = wp.array(packed_np, dtype=punctual.Light, device=dev)

  lit = punctual.Lights()
  lit.nlight = 9
  lit.lights = wp.array(packed_np[:1], dtype=punctual.Light, device=dev)
  basis._prepare_reference_lights(lit, all_lights)
  ref_act = np.asarray(record_field(lit.lights.numpy(), "active")[0], dtype=bool)
  assert ref_act[6] and (not ref_act[7]) and (not ref_act[8]), f"Dark lights leaked into lit group 6: {ref_act}"

  # When ALL lights in group 6 are dark in world 0 and only light 7 is on in world 1, copy world 1
  # without activating dark light 8.
  record_field(packed_np, "active")[:, 6] = False
  record_field(packed_np, "intensity")[:, 6] = 0.0
  all_lights2 = wp.array(packed_np, dtype=punctual.Light, device=dev)
  lit2 = punctual.Lights()
  lit2.nlight = 9
  lit2.lights = wp.array(packed_np[:1], dtype=punctual.Light, device=dev)
  basis._prepare_reference_lights(lit2, all_lights2)
  ref_act2 = np.asarray(record_field(lit2.lights.numpy(), "active")[0], dtype=bool)
  assert (not ref_act2[6]) and ref_act2[7] and (not ref_act2[8]), f"Unexpected ref states: {ref_act2}"

  # Verify wf_gi clears stale auto-range on unit basis slabs.
  wf_gi_src = inspect.getsource(wf_gi.make_basis_shade_step)
  assert "light.range = 0.0" in wf_gi_src and "light.inv_range_sq = 0.0" in wf_gi_src

  # Verify CubeTexture enforces `budget` on `shared_walls` instead of exploding VRAM.
  try:
    gi_cube.CubeTexture(
      (0.0, 0.0, 0.0),
      (1.0, 1.0, 1.0),
      vol.counts,
      gi_cube.FACES * 9,
      dev,
      budget=10,
      shared_walls=vol.cube.struct,
    )
    raise AssertionError("Expected CubeTexture to reject shared_walls exceeding budget")
  except ValueError:
    pass


def test_p0_l2_light_bvh_gpu_refit_cones_and_no_generation_churn() -> None:
  """P0-L2 & P1-3: `LightBVH.refit()` updates bounds/flux/RGB/cones in place on device with zero
  rebuilds or `generation` churn, and 90 deg spots / RectLights block back-side cluster leak."""
  dev = wp.get_device("cpu")
  n = 20
  light_dtype = np.dtype(warp_struct(punctual.Light).ctype)
  packed_np = np.zeros((1, n), dtype=light_dtype)
  pos_host = np.array([[float(i % 5) * 0.5, float(i // 5) * 0.5, 2.0] for i in range(n)], np.float32)
  record_field(packed_np, "type")[0, :] = int(LightType.SPOT)
  record_field(packed_np, "shape")[0, :] = int(LightShape.RECT)
  record_field(packed_np, "active")[0, :] = True
  record_field(packed_np, "pos")[0, :] = pos_host
  record_field(packed_np, "dir")[0, :] = (0.0, 0.0, -1.0)
  record_field(packed_np, "color")[0, :] = (1.0, 0.5, 0.25)
  record_field(packed_np, "intensity")[0, :] = 10.0
  record_field(packed_np, "color_intensity")[0, :] = (10.0, 5.0, 2.5)
  record_field(packed_np, "cos_outer")[0, :] = 0.0  # exact 90 deg spot / planar rect
  record_field(packed_np, "attenuation")[0, :] = (1.0, 0.0, 0.0)
  record_field(packed_np, "inv_range_sq")[0, :] = 0.01
  record_field(packed_np, "half")[0, :] = (0.1, 0.1)

  pos = np.asarray(record_field(packed_np[0], "pos"), np.float32)
  direction = np.asarray(record_field(packed_np[0], "dir"), np.float32)
  flux = np.full(n, 6.0, np.float32)
  cos_outer = np.zeros(n, np.float32)
  bvh = bvh_lib.LightBVH(
    pos,
    direction,
    flux,
    cos_outer,
    flux_rgb=np.asarray(record_field(packed_np[0], "color_intensity"), np.float32),
    inv_range_sq=np.full(n, 0.01, np.float32),
    device=dev,
  )
  root_ax = np.asarray(record_field(bvh.nodes.numpy(), "axis_cone")[0], np.float32)
  assert float(np.sqrt(np.sum(root_ax * root_ax))) > 0.45 and root_ax[2] < -0.45, f"90 deg cone leaked: {root_ax}"

  extras = bvh_lib.build_light_extras(device=dev, bvh=bvh)

  @wp.kernel
  def _eval_cluster(
    ex: wp.array1d[bvh_lib.LightExtras],
    pts: wp.array1d[wp.vec3],
    ns: wp.array1d[wp.vec3],
    out: wp.array1d[wp.vec3],
  ):
    i = wp.tid()
    out[i] = bvh_lib.cluster_irradiance(ex[0], 0, pts[i], ns[i], 1.0e-4)

  pts = wp.array([[1.0, 1.0, 5.0], [1.0, 1.0, -2.0]], dtype=wp.vec3, device=dev)
  ns = wp.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], dtype=wp.vec3, device=dev)
  out_e = wp.zeros(2, dtype=wp.vec3, device=dev)
  wp.launch(_eval_cluster, dim=2, inputs=[extras, pts, ns], outputs=[out_e], device=dev)
  e_np = out_e.numpy()
  assert np.allclose(e_np[0], 0.0, atol=1e-7), f"Back-side leak in cluster_irradiance: {e_np[0]}"
  assert float(e_np[1].sum()) > 0.0, f"Front-side cluster_irradiance was zero: {e_np[1]}"

  # Mutate light 0 position & intensity and refit in place on device!
  record_field(packed_np, "pos")[0, 0] = (12.0, 0.0, 2.0)
  record_field(packed_np, "intensity")[0, 0] = 200.0
  record_field(packed_np, "color_intensity")[0, 0] = (200.0, 100.0, 50.0)
  packed_dev = wp.array(packed_np, dtype=punctual.Light, device=dev)
  bvh.refit(packed_dev)
  nodes_after = bvh.nodes.numpy()
  root_max = np.asarray(record_field(nodes_after, "bounds_max")[0], np.float32)
  root_rgb = bvh.node_flux_rgb.numpy()[0]
  assert root_max[0] >= 12.0, f"Refit did not expand root bounds: {root_max}"
  assert root_rgb[0] > 350.0, f"Refit did not update root RGB flux: {root_rgb}"

  # End-to-end check: changing light strength with `light_bvh=True` keeps `Baked.generation`
  # steady across eager frames (in-place refit, no CPU rebuild!).
  b = _box_room_builder(nlight=18)
  scene = rw.upload(b.build())
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    lighting=rw.settings.Lights(light_bvh=True),
  )
  pw = rw.PerWorld(light=["strength"])
  with rw.Renderer(
    scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings, per_world=pw
  ) as r:
    r.camera_pose.assign(np.array([[[0.0, -1.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], np.float32))
    r.render()
    gen0 = r._baked.generation
    bvh0 = r._baked.light_bvh
    assert bvh0 is not None
    r.per_world["light.strength"].assign(np.full((1, 18), 300.0, np.float32))
    r.render()
    assert r._baked.generation == gen0, "LightBVH refit must not bump Baked.generation"
    assert r._baked.light_bvh is bvh0, "LightBVH refit must reuse the same LightBVH instance"


def test_p0_l3_and_p0_4_tube_fallback_split_prepared_and_thin_shadows() -> None:
  """P0-L3, P0-4 & P2: `SHAPE_TUBE` `horizon_fallback_point` projects perpendicular to `axis_x`,
  `make_area_evaluators(split=True)` preserves `prepared`, and `wf_common` passes `sh_n`."""
  dev = wp.get_device("cpu")

  @wp.kernel
  def _check_tube(n_in: wp.vec3, out_p: wp.array1d[wp.vec3]):
    a = area_lights.AreaLight()
    a.shape = wp.static(area_lights.SHAPE_TUBE)
    a.center = wp.vec3(0.0, 0.0, 0.0)
    a.axis_x = wp.vec3(1.0, 0.0, 0.0)
    a.half = wp.vec2(2.0, 0.0)
    a.radius = 0.5
    out_p[0] = area_lights.horizon_fallback_point(a, n_in)

  out_p = wp.zeros(1, dtype=wp.vec3, device=dev)
  # Normal parallel to axis_x: radial component is 0, so fallback lies on endcap (x=2.0, not 2.5!).
  wp.launch(_check_tube, dim=1, inputs=[wp.vec3(1.0, 0.0, 0.0)], outputs=[out_p], device=dev)
  np.testing.assert_allclose(out_p.numpy()[0], [2.0, 0.0, 0.0], atol=1e-5)

  # Diagonal normal (cos 45, sin 45, 0): radial is (0, 1, 0), so point is (2.0, 0.5, 0.0).
  n_diag = wp.vec3(math.sqrt(0.5), math.sqrt(0.5), 0.0)
  wp.launch(_check_tube, dim=1, inputs=[n_diag], outputs=[out_p], device=dev)
  np.testing.assert_allclose(out_p.numpy()[0], [2.0, 0.5, 0.0], atol=1e-5)

  # `make_area_evaluators(..., split=True)` preserves `prepared`.
  f = dataclasses.replace(wf_common.WAVEFRONT_FEATURES, area_lights=True)
  pe = light_evals.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f, split=True),  # pyrefly: ignore[bad-argument-type]
    light_visibility=wf_common._noop_visibility,
    split=True,
  )
  ae = light_evals.make_area_evaluators(
    punctual=pe,
    ies=False,
    shadow_samples=1,
    shadow_pass=wf_common._noop_shadow_pass,
    specular_curve=False,
    tinted=False,
    clearcoat=False,
    split=True,
  )
  assert ae.prepared is not None

  # `wf_common.make_direct_shapers` passes `sh_n` to `_emit_single_direct_shadow_ld`.
  assert "sh_org, sh_n, l_dir, dist" in inspect.getsource(wf_common.make_direct_shapers)
  assert "_thin_shadow_origin_normal(" in inspect.getsource(wf_secondary.make_area_shade_emit)


def test_p1_1_and_p1_2_light_grid_far_member_and_emission_fields() -> None:
  """P1-1 & P1-2: mutating a `FAR_MEMBER` light with non-empty `grid.far` invalidates reach so
  lights never vanish, `same_reach` checks `attenuation`, and `EMISSION_FIELDS` adds active/env."""
  assert "light.active" in bake_keys.EMISSION_FIELDS
  assert "env.id" in bake_keys.EMISSION_FIELDS

  dev = wp.get_device("cpu")
  light_dtype = np.dtype(warp_struct(punctual.Light).ctype)
  packed = np.zeros((1, 2), dtype=light_dtype)
  record_field(packed, "type")[0, :] = int(LightType.POINT)
  record_field(packed, "active")[0, :] = True
  record_field(packed, "pos")[0, 0] = (0.0, 0.0, 1.0)
  record_field(packed, "pos")[0, 1] = (1.0, 0.0, 1.0)
  record_field(packed, "color")[0, :] = (1.0, 1.0, 1.0)
  record_field(packed, "intensity")[0, :] = 10.0
  record_field(packed, "attenuation")[0, :] = (1.0, 0.0, 0.0)
  snap = wp.array(packed, dtype=punctual.Light, device=dev)
  grid = light_grid.assemble(
    origin=wp.vec3(-1.0, -1.0, -1.0),
    cell=2.0,
    dims=wp.vec3i(1, 1, 1),
    start=np.array([0, 1], np.int32),
    lights=np.array([0], np.int32),
    dynamic=np.zeros(0, np.int32),
    snapshot=snap,
    far=np.ones((3, 3), np.float32),
    far_members=np.array([1], np.int32),
    nlight=2,
    unflooded=np.zeros(0, np.int32),
  )
  # Mutating FAR_MEMBER light 1 must invalidate BOTH reach valid[0] and far valid[1].
  cur = packed.copy()
  record_field(cur, "intensity")[0, 1] = 500.0
  checked = light_grid.checked(grid, wp.array(cur, dtype=punctual.Light, device=dev), 2)
  np.testing.assert_array_equal(checked.valid.numpy(), [0, 0])

  # Mutating `attenuation` on static light 0 must invalidate reach via `same_reach`.
  cur_att = packed.copy()
  record_field(cur_att, "attenuation")[0, 0] = (1.0, 0.5, 0.0)
  checked_att = light_grid.checked(grid, wp.array(cur_att, dtype=punctual.Light, device=dev), 2)
  assert checked_att.valid.numpy()[0] == 0

  # `sources.grid_free` returns True whenever `grid_far` is non-empty and far validity is 0.
  lit = punctual.Lights()
  lit.grid_valid = wp.array([1, 0], dtype=wp.int32, device=dev)
  lit.grid_far = wp.ones(3, dtype=wp.vec3, device=dev)

  @wp.kernel
  def _check_gf(lit_in: punctual.Lights, out: wp.array1d[wp.int32]):
    out[0] = 1 if light_sources.grid_free(lit_in, 0) else 0

  gf = wp.zeros(1, dtype=wp.int32, device=dev)
  wp.launch(_check_gf, dim=1, inputs=[lit], outputs=[gf], device=dev)
  assert int(gf.numpy()[0]) == 1


def test_p1_4_compaction_light_fields_caster_changes_and_per_world_spheres() -> None:
  """P1-4: shadow compaction detects `inv_range_sq`/`attenuation`/`tex_id`, visibility/size/mesh/
  opacity/flex mutations, and computes per-world max radii in `_dynamic_caster_spheres`."""
  dev = wp.get_device("cpu")
  light_dtype = np.dtype(warp_struct(punctual.Light).ctype)
  base = np.zeros((1, 4), dtype=light_dtype)
  record_field(base, "active")[0, :] = True
  record_field(base, "attenuation")[0, :] = (1.0, 0.0, 0.0)
  record_field(base, "tex_id")[0, :] = -1
  record_field(base, "inv_range_sq")[0, :] = 0.01
  record_field(base, "range")[0, :] = 10.0

  cur = base.copy()
  record_field(cur, "inv_range_sq")[0, 0] = 0.04
  record_field(cur, "range")[0, 0] = 5.0
  record_field(cur, "attenuation")[0, 1] = (1.0, 0.2, 0.0)
  record_field(cur, "tex_id")[0, 2] = 3
  dirty = wp.zeros(1, dtype=wp.uint32, device=dev)
  wp.launch(
    sh_compaction._check_lights_dirty,
    dim=(1, 4),
    inputs=[wp.array(cur, dtype=punctual.Light, device=dev), wp.array(base, dtype=punctual.Light, device=dev)],
    outputs=[dirty],
    device=dev,
  )
  mask = int(dirty.numpy()[0])
  assert mask == 0b0111, f"Expected bits 0,1,2 dirty, got {bin(mask)}"

  # Visibility & flex vertex changes invalidate `light_dirty` and `moving_count`.
  vis0 = wp.array([[1, 1]], dtype=int, device=dev)
  vis1 = wp.array([[1, 0]], dtype=int, device=dev)
  sz = wp.ones((1, 2), dtype=wp.vec3, device=dev)
  ms = wp.zeros((1, 2), dtype=int, device=dev)
  col = wp.ones((1, 2), dtype=wp.vec4, device=dev)
  dirty.zero_()
  mcnt = wp.zeros(1, dtype=wp.int32, device=dev)
  wp.launch(
    sh_compaction._check_instance_casters_dirty,
    dim=(1, 2),
    inputs=[vis1, vis0, sz, sz, ms, ms, col, col],
    outputs=[dirty, mcnt],
    device=dev,
  )
  assert int(dirty.numpy()[0]) == 0xFFFFFFFF and int(mcnt.numpy()[0]) == -1

  fv0 = wp.zeros((1, 3), dtype=wp.vec3, device=dev)
  fv1 = wp.array([[[0.0, 0.0, 0.1], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]], dtype=wp.vec3, device=dev)
  dirty.zero_()
  mcnt.zero_()
  wp.launch(sh_compaction._check_flex_dirty, dim=(1, 3), inputs=[fv1, fv0], outputs=[dirty, mcnt], device=dev)
  assert int(dirty.numpy()[0]) == 0xFFFFFFFF and int(mcnt.numpy()[0]) == -1

  # Per-world `instance_size` in `_dynamic_caster_spheres` takes max radius across worlds.
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("sphere", size=(0.2, 0.2, 0.2), xform=np.c_[np.eye(3), [0.0, 0.0, 1.0]], material=mat)
  scene = rw.upload(b.build(), device="cpu")
  layout = SimpleNamespace(
    dynamic=np.array([True]),
    groups={"pose": np.array([True]), "size": np.array([True]), "mesh": np.array([False])},
    pose_slot=np.array([0], np.int32),
  )
  frame_stub = SimpleNamespace(
    instance_size=wp.array([[[0.2, 0.2, 0.2]], [[1.5, 1.5, 1.5]]], dtype=wp.vec3, device=dev),
    instance_mesh=wp.full((2, 1), -1, dtype=int, device=dev),
  )
  _cols, _lc, lr = sh_compaction._dynamic_caster_spheres(scene, layout, frame_stub)  # pyrefly: ignore[bad-argument-type]
  assert float(lr[0]) >= 1.49, f"Expected max world radius >= 1.5, got {lr}"


@pytest.mark.slow
def test_p1_5_local_probes_invalidate_on_lighting_change() -> None:
  """P1-5: local reflection probes reuse cache when unchanged and recapture on light changes."""
  with wp.ScopedDevice("cpu"):
    b = _box_room_builder(nlight=1)
    scene = rw.upload(b.build())
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      performance=rw.settings.Performance(traversal="software"),
      environment=rw.settings.Environment(enabled=False),
      reflections=rw.settings.Reflections(enabled=True, local_probes=True),
    )
    pw = rw.PerWorld(light=["strength"])
    with rw.Renderer(
      scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings, per_world=pw
    ) as r:
      r.camera_pose.assign(np.array([[[0.0, -1.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], np.float32))
      r.render()
      p0 = r._local_probes
      assert p0 is not None
      r.render()
      assert r._local_probes is p0
      r.per_world["light.strength"].assign(np.array([[1000.0]], np.float32))
      r.render()
      assert r._local_probes is not None and r._local_probes is not p0


def test_p1_6_and_p1_7_dynamic_shared_gi_and_relight_fixes() -> None:
  """P1-6 & P1-7: `SHARED_SETTLE_FRAMES` achieves >=98% convergence at h=0.93, pointer replace
  has 0-frame lag, `sync_shared_baked` closes settle, colored lights keep `_all_linear_slots_lit`,
  and `Schedule.update`/`step` refresh `relight.shares`."""
  assert 1.0 - (0.93**gi_groups.SHARED_SETTLE_FRAMES) >= 0.98

  dev = wp.get_device("cpu")
  g = gi_groups.Groups(1, digests=None, device=dev)
  skips = gi_groups.Skips(
    instances=wp.zeros(1, dtype=wp.int32, device=dev),
    lights=wp.zeros(1, dtype=wp.int32, device=dev),
    none=wp.zeros(0, dtype=wp.int32, device=dev),
  )
  f1 = SimpleNamespace(
    light_strength=wp.array([[10.0]], dtype=float, device=dev),
    light_active=wp.array([[True]], dtype=bool, device=dev),
  )
  g.bake_shared(f1, frozenset({"light_strength"}), skips, quantum=0.1)  # pyrefly: ignore[bad-argument-type]
  f2 = SimpleNamespace(
    light_strength=wp.array([[10.0]], dtype=float, device=dev),
    light_active=wp.array([[True]], dtype=bool, device=dev),
  )
  g.track_shared_gate(f2, skips)  # pyrefly: ignore[bad-argument-type]
  assert int(g.shared_gate.numpy()[0]) == 1, "Pointer replacement suffered 1-frame lag"

  g.sync_shared_baked(f2, skips)  # pyrefly: ignore[bad-argument-type]
  assert int(g.shared_gate.numpy()[0]) == 0 and int(g.shared_settle.numpy()[0]) == 0

  assert "refresh_slots" in inspect.getsource(gi_schedule.Schedule.update)
  assert "refresh_slots" in inspect.getsource(gi_schedule.Schedule.step)
  assert "np.any(ap[:n_light_slots] > 0.0, axis=1)" in inspect.getsource(gi_relight.Relight._bake_slots)


def test_p1_8_and_p2_reflections_rtao_sss_exit_cascade_probe_tables() -> None:
  """P1-8 & P2: `visible.closest` inline, curved panels no 2x reflection, RTAO preserves sharp
  mirrors, `THIN_WALLED` SSS mask=0, smooth exit normal + solid exit opacity, cascade `beta0`,
  `probe.relight_features` preserves traversal, and `TABLE_RANGES` includes axis/attenuation."""
  assert "@wp.func(inline=True)" in inspect.getsource(visible_lights.closest)

  assert "traversal=f.traversal" in inspect.getsource(probe.relight_features)
  assert 'traversal="optix"' not in inspect.getsource(probe.relight_features)
  f_sw = dataclasses.replace(wf_common.WAVEFRONT_FEATURES, traversal="software")
  assert probe.relight_features(f_sw).scene_free is True

  assert "light.axis" in world_tables.TABLE_RANGES
  assert "light.attenuation" in world_tables.TABLE_RANGES

  dev = wp.get_device("cpu")

  # 4. RTAO preserves sharp mirrors (roughness=0, metallic=0) while darkening rough diffuse.
  hdr_arr = wp.array([[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]], dtype=wp.vec3, device=dev)
  ind_arr = wp.array([[[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]], dtype=wp.vec3, device=dev)
  pos_arr = wp.zeros((1, 2), dtype=wp.vec3, device=dev)
  rgh_arr = wp.array([[0.0, 0.8]], dtype=float, device=dev)
  met_arr = wp.array([[0.0, 0.0]], dtype=float, device=dev)
  out = kernel_structs.OutputArrays()
  out.bits = OUT_HDR | OUT_INDIRECT | OUT_POSITION | OUT_ROUGHNESS | OUT_METALLIC | OUT_NORMAL
  out.half = 0
  out.rows = 1
  out.row = 2
  out.table.hdr = wp.uint64(int(hdr_arr.ptr or 0))
  out.table.indirect = wp.uint64(int(ind_arr.ptr or 0))
  out.table.position = wp.uint64(int(pos_arr.ptr or 0))
  out.table.roughness = wp.uint64(int(rgh_arr.ptr or 0))
  out.table.metallic = wp.uint64(int(met_arr.ptr or 0))
  cam_pos = wp.array([[[0.0, 0.0, 2.0]]], dtype=wp.vec3, device=dev)

  @wp.kernel
  def _run_rtao_hdr(o: kernel_structs.OutputArrays, cp: wp.array2d[wp.vec3]):
    i = wp.tid()
    rtao_lib._apply_rtao_hdr(o, cp, 0, 0, i, wp.vec3(0.0, 0.0, 1.0), 0.1, 1.0)

  wp.launch(_run_rtao_hdr, dim=2, inputs=[out, cam_pos], device=dev)
  hdr_after = hdr_arr.numpy()[0]
  np.testing.assert_allclose(hdr_after[0], [2.0, 2.0, 2.0], atol=1e-5)
  assert hdr_after[1, 0] < 0.5, f"Rough diffuse should be darkened by RTAO, got {hdr_after[1]}"

  # 5. `_hit_sss_mask` returns 0 when `LayerFlag.THIN_WALLED` is set.
  geo = wf_common.WavefrontGeo()
  geo.instance_material = wp.zeros((1, 1), dtype=int, device=dev)
  geo.material_base_color = wp.ones((1, 1), dtype=wp.vec4, device=dev)
  ext_np = np.zeros((1, 1), dtype=np.dtype(warp_struct(SurfaceExt).ctype))
  record_field(ext_np, "subsurface_weight")[0, 0] = 0.8
  record_field(ext_np, "flags")[0, 0] = int(LayerFlag.THIN_WALLED)
  ext_arr = wp.array(ext_np, dtype=SurfaceExt, device=dev)
  mat_sss = wp.array([0.8], dtype=float, device=dev)
  out_mask = wp.zeros(1, dtype=wp.uint8, device=dev)

  @wp.kernel
  def _check_sss_mask(
    g: wf_common.WavefrontGeo,
    se: wp.array2d[SurfaceExt],
    ms: wp.array1d[float],
    res: wp.array1d[wp.uint8],
  ):
    h = Hit()
    h.instance_id = 0
    res[0] = wf_primary._hit_sss_mask(g, se, ms, 0, h)

  wp.launch(_check_sss_mask, dim=1, inputs=[geo, ext_arr, mat_sss], outputs=[out_mask], device=dev)
  assert int(out_mask.numpy()[0]) == 0, "THIN_WALLED must produce 0 SSSS mask"

  # 6. `_wf_blend_glass` solid exit does NOT double-attenuate by `(1 - cover.opacity)`.
  optics_np = np.zeros((1, 2, 4), dtype=np.float32)
  optics_np[0, ROW_MEDIUM] = (0.0, 0.0, 0.0, 1.5)
  optics = wp.array(optics_np, dtype=wp.vec4, device=dev)
  out_t = wp.zeros(1, dtype=float, device=dev)

  @wp.kernel
  def _check_exit_t(opt: wp.array2d[wp.vec4], res: wp.array1d[float]):
    cov = layer.Coverage()
    cov.opacity = 0.5
    cov.reflected = 0.04
    cov.roughness = 0.0
    cov.color = wp.vec3(1.0)
    h = Hit()
    h.instance_id = 0
    h.dist = 0.1
    h.normal = wp.vec3(0.0, 0.0, 1.0)
    med = layer.empty_medium_stack()
    med.inst0 = 0
    med.ior0 = 1.5
    _sc, nt, _ti, _nd, _ns, _cnt, _nm = wf_common._wf_blend_glass(
      opt, 1.0, wp.vec3(1.0), cov, wp.vec3(0.0, 0.0, 1.0), h, 0.0, med, 0, wp.vec3(0.0, 0.0, -1.0)
    )
    res[0] = nt

  wp.launch(_check_exit_t, dim=1, inputs=[optics], outputs=[out_t], device=dev)
  assert float(out_t.numpy()[0]) > 0.9, f"Solid exit double-attenuated opacity: {out_t.numpy()[0]}"

  # 7. `filter_irradiance_cascade` weights center probe by `8.0 * beta0` (not unscaled 8.0).
  vol = gi_probes.Volume()
  vol.counts = wp.vec3i(2, 1, 1)
  vol.nprobe = 2
  vol.origin = wp.vec3(0.0, 0.0, 0.0)
  vol.spacing = wp.vec3(1.0, 1.0, 1.0)
  vol.max_distance = 2.0
  vol.active = wp.ones(2, dtype=wp.int32, device=dev)
  vol.offset = wp.zeros(2, dtype=wp.vec3, device=dev)
  dist_buf = wp.full((2, gi_probes.DIST_TEXELS * gi_probes.DIST_TEXELS), wp.vec2h(2.0, 4.0), dtype=wp.vec2h, device=dev)
  dist_atlas = gi_atlas.Atlas(2, gi_probes.DIST_TEXELS, 2, dev)
  dist_atlas.refresh(dist_buf)
  vol.distance = dist_buf
  vol.distance_atlas = dist_atlas.texture
  vol.distance_tiles = dist_atlas.tiles
  near_buf = wp.array([[[0.0, 0.0, 0.0, 0.01]], [[0.0, 0.0, 0.0, 1.0]]], dtype=wp.vec4h, device=dev)
  far_buf = wp.array([[[1.0, 1.0, 1.0, 1.0]], [[1.4, 1.4, 1.4, 1.0]]], dtype=wp.vec4h, device=dev)
  target = wp.zeros((2, 1), dtype=wp.vec4h, device=dev)
  gate = wp.ones(1, dtype=int, device=dev)
  rep = wp.zeros(1, dtype=wp.int32, device=dev)
  wp.launch(
    gi_kernels.filter_irradiance_cascade,
    dim=(1, 2, 1),
    inputs=[vol, near_buf, far_buf, gate, rep, 1, 0, 0.0],
    outputs=[target],
    device=dev,
  )
  # Probe 0: beta0=0.01 (w0=0.08), neighbor 1 (1.4 <= FILTER_RATIO=1.5): w=4.0 -> e1_filt ~= 1.392
  # -> e_out ~= 0.0139 (vs 0.0113 if center weight were unscaled 8.0).
  e0 = float(target.numpy()[0, 0, 0])
  assert e0 > 0.013, f"Center probe weight was not scaled by beta0 (got {e0})"

  # 8. Two-sided/curved panel reflection & shadow/VNDF/budget checks.
  assert "SHAPE_RECT" in inspect.getsource(reflections._make_panel_emissive)
  assert "not planar" in inspect.getsource(reflections._make_panel_emissive)
  assert "color.luminance(tr)" in inspect.getsource(wf_secondary.make_linked_shadow_step)
  assert "soft_clamp_vndf" in inspect.getsource(wf_common.make_direct_shapers)
  assert "casters - traced_sum" in inspect.getsource(wf_common.make_direct_shapers)
  assert "wp.dot(to_target, normal) > 0.0" in inspect.getsource(wf_common._emit_light_shadows_linked_ld)
  assert "above_horizon(al, point, normal)" in inspect.getsource(wf_primary._emit_shadow_aov)
