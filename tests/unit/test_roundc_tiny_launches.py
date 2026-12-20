"""Unit tests for Round-C1 tiny-launch elimination, fused setup, and staggered LBVH rebuilds."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import RenderOrder, ShapeType
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.post.grading import colorimetry, transform
from raywarp.core.trace.accel import lbvh, reach
from raywarp.core.trace.optix import instances as ops
from raywarp.core.trace.optix.device import trace as rt_trace


def _host_scene(nworld: int = 1, *, per_world: rw.PerWorld | None = None, **settings_kw: object) -> rw.Renderer[None]:
  """Simple host scene with a box, a sphere, a point light, and a mounted camera."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  b.add_instance("sphere", material=grey, size=(0.25, 0.25, 0.25), xform=np.c_[np.eye(3), [0.0, 0.0, 0.25]], path="ball")
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=10.0, radius=0.05, xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]]))
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  defaults: dict[str, object] = {
    "gi": rw.settings.GI(enabled=False),
    "outputs": rw.Outputs.of("rgb"),
    "performance": rw.settings.Performance(traversal="software"),
  }
  defaults.update(settings_kw)
  settings = rw.RenderSettings(**defaults)  # type: ignore[arg-type]
  gpu = rw.upload(b.build(), device="cpu")
  return rw.Renderer(gpu, nworld=nworld, cameras=["cam"], resolution=(16, 12), settings=settings, per_world=per_world)


# 1. LightPack static-dirty skip -------------------------------------------------------------------


def test_light_pack_skips_unchanged_static_frames_and_repacks_on_invalidate(monkeypatch: pytest.MonkeyPatch) -> None:
  """Static 1-row lights pack once on frame 0 and skip launches on frames >= 1 until invalidated."""
  with _host_scene(nworld=4) as r:
    launches: list[int] = []
    orig = r._tables.light_pack._launch.launch

    def counted(*args: object, **kwargs: object) -> None:
      launches.append(1)
      orig(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(r._tables.light_pack._launch, "launch", counted)
    r.render()
    assert len(launches) == 1
    r.render()
    r.render()
    assert len(launches) == 1
    r._tables.light_pack.invalidate()
    r.render()
    assert len(launches) == 2
    r.render()
    assert len(launches) == 2


def test_light_pack_never_skips_per_world_lights(monkeypatch: pytest.MonkeyPatch) -> None:
  """Declared per-world lights always pack on every frame (even for nworld == 1)."""
  with _host_scene(nworld=1, per_world=rw.PerWorld(light=["strength"])) as r:
    launches: list[int] = []
    orig = r._tables.light_pack._launch.launch

    def counted(*args: object, **kwargs: object) -> None:
      launches.append(1)
      orig(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(r._tables.light_pack._launch, "launch", counted)
    r.render()
    r.render()
    r.render()
    assert len(launches) == 3


# 2. Grading static CPU skip -----------------------------------------------------------------------


def test_adaptation_matrix_host_matches_device_white_balance() -> None:
  """Pure-CPU `adaptation_matrix_host` matches GPU `colorimetry.white_balance` across the locus."""
  cases = [(1800.0, 0.0), (2856.0, 0.2), (4500.0, -0.3), (5003.0, 0.0), (6504.0, 0.0), (10000.0, 0.4)]
  _, gpu_mats = colorimetry.white_balance(cases)
  for (kelvin, tint), ref in zip(cases, gpu_mats, strict=True):
    got = np.asarray(colorimetry.adaptation_matrix_host(kelvin, tint), dtype=np.float32).reshape(3, 3)
    np.testing.assert_allclose(got, ref, rtol=2e-5, atol=1e-4)


def test_grading_static_skips_prepare_launch_and_updates_in_place(monkeypatch: pytest.MonkeyPatch) -> None:
  """Without per-world `LOOK_FIELDS`, `Grading.prepare` launches nothing and in-place scalar
  updates preserve `look.ptr` while updating values."""
  with _host_scene(nworld=4, grading=rw.settings.Grading(enabled=True, saturation=0.5)) as r:
    g = r._tables.grading
    assert g.look.shape == (1,)
    ptr0 = g.look.ptr
    launches: list[int] = []
    orig_launch = wp.launch

    def counted(kernel: object, *args: object, **kwargs: object) -> object:
      if kernel is transform._prepare:
        launches.append(1)
      return orig_launch(kernel, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(wp, "launch", counted)
    r.render()
    r.render()
    from raywarp._base.records import record_field

    assert launches == []
    assert float(record_field(g.look.numpy(), "saturation")[0]) == pytest.approx(0.5)
    r.update_settings(**{"grading.saturation": 0.25})
    assert g.look.ptr == ptr0
    assert float(record_field(g.look.numpy(), "saturation")[0]) == pytest.approx(0.25)
    r.render()
    assert launches == []


# 3. CameraRig order resolution --------------------------------------------------------------------


def test_camera_rig_static_mounted_skips_order_launch(monkeypatch: pytest.MonkeyPatch) -> None:
  """Mounted 1-row scene cameras with nworld >= 4 write MIXED once and skip both fill_ and
  `_camera_order` on subsequent frames."""
  with _host_scene(nworld=8) as r:
    order_launches: list[int] = []
    orig_tiled = r._rig._order_launch.launch_tiled

    def counted(*args: object, **kwargs: object) -> None:
      order_launches.append(1)
      orig_tiled(*args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(r._rig._order_launch, "launch_tiled", counted)
    r.render()
    r.render()
    assert order_launches == []
    assert int(r._rig.order.numpy()[0][0]) == int(RenderOrder.MIXED)


# 4. History begin/end launch reduction ------------------------------------------------------------


def test_history_skips_jitter_without_taa_and_fuses_keep_poses(monkeypatch: pytest.MonkeyPatch) -> None:
  """Without TAA, `History.begin` skips `_update_jitter`; `History.end` fuses pos+rot into 1
  `_keep_poses` launch."""
  from raywarp.core.post.temporal import history as hist_mod

  with _host_scene(nworld=2, per_world=rw.PerWorld(pose=["*"]), outputs=rw.Outputs.of("rgb", "motion")) as r:
    jitter_calls: list[int] = []
    keep_rows_calls: list[int] = []
    keep_poses_calls: list[int] = []
    orig_launch = wp.launch

    def counted(kernel: object, *args: object, **kwargs: object) -> object:
      if kernel is hist_mod._update_jitter:
        jitter_calls.append(1)
      elif kernel is hist_mod._keep_rows:
        keep_rows_calls.append(1)
      elif kernel is hist_mod._keep_poses:
        keep_poses_calls.append(1)
      return orig_launch(kernel, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(wp, "launch", counted)
    r.render()
    r.render()
    assert jitter_calls == []
    assert keep_rows_calls == []
    assert len(keep_poses_calls) == 2


# 5. Fused OptiX world setup with curves & custom primitives ---------------------------------------


@pytest.mark.parametrize("world_optics", [False, True])
def test_write_world_fused_mixed_matches_unfused_bit_exact(world_optics: bool) -> None:
  """`write_world_fused_mixed` matches the 5-launch unfused path (`world_bounds` + `update_cell` +
  `write_instances` + `write_curves` + `write_primitive_bounds`) bit-for-bit across boxes, spheres,
  capsules, ellipsoids, and cylinders (including hidden and out-of-reach instances)."""
  nworld = 3
  # 2 tris (boxes), 2 curves (sphere, capsule), 2 custom prims (ellipsoid, cylinder) -> 6 instances.
  types_list = [
    int(ShapeType.BOX),
    int(ShapeType.BOX),
    int(ShapeType.SPHERE),
    int(ShapeType.CAPSULE),
    int(ShapeType.ELLIPSOID),
    int(ShapeType.CYLINDER),
  ]
  ninst = len(types_list)
  ntri, ncurve, nprim = 2, 2, 2

  instance_type = wp.array(types_list, dtype=int, device="cpu")
  instance_mesh = wp.zeros((1, ninst), dtype=int, device="cpu")
  instance_material = wp.full((1, ninst), -1, dtype=int, device="cpu")
  instance_size = wp.array(
    [[[0.4, 0.5, 0.3], [0.2, 0.2, 0.2], [0.25, 0.0, 0.0], [0.15, 0.5, 0.0], [0.3, 0.2, 0.4], [0.2, 0.6, 0.0]]],
    dtype=wp.vec3,
    device="cpu",
  )
  # Hide instance 1 via alpha=0.
  instance_color = wp.array(
    [[[1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 0.0], *([[1.0, 1.0, 1.0, 1.0]] * 4)]],
    dtype=wp.vec4,
    device="cpu",
  )
  material_base_color = wp.ones((1, 1), dtype=wp.vec4, device="cpu")
  mask = wp.array([rt_trace.WORLD_BITS, rt_trace.NO_SHADOW_BITS, *([rt_trace.WORLD_BITS] * 4)], dtype=wp.uint32, device="cpu")

  rng = np.random.default_rng(7)
  pos_np = rng.uniform(-2.0, 2.0, size=(nworld, ninst, 3)).astype(np.float32)
  # Park one capsule in world 2 beyond reach.NEAR_RADIUS.
  pos_np[2, 3] = np.array([1.0e5, 0.0, 0.0], dtype=np.float32)
  # Orthonormal rotations via QR.
  rot_np = np.zeros((nworld, ninst, 3, 3), dtype=np.float32)
  for w in range(nworld):
    for i in range(ninst):
      q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
      if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
      rot_np[w, i] = q.astype(np.float32)

  instance_pos = wp.array(pos_np, dtype=wp.vec3, device="cpu")
  instance_rot = wp.array(rot_np, dtype=wp.mat33, device="cpu")
  shared_pos = wp.zeros(1, dtype=wp.vec3, device="cpu")
  shared_rot = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
  # Hide cylinder (inst 5) in world 1 via visibility table.
  vis_np = np.ones((nworld, ninst), dtype=np.int32)
  vis_np[1, 5] = 0
  instance_visible = wp.array(vis_np, dtype=int, device="cpu")
  visible_slot = wp.array(list(range(ninst)), dtype=int, device="cpu")

  all_ids = wp.array(list(range(ninst)), dtype=int, device="cpu")
  tri_ids = wp.array([0, 1], dtype=int, device="cpu")
  curve_ids = wp.array([2, 3], dtype=int, device="cpu")
  prim_ids = wp.array([4, 5], dtype=int, device="cpu")

  mesh_lower = wp.zeros(1, dtype=wp.vec3, device="cpu")
  mesh_upper = wp.zeros(1, dtype=wp.vec3, device="cpu")
  mesh_frame_t = wp.array([np.eye(3, dtype=np.float32)], dtype=wp.mat33, device="cpu")
  mesh_handle = wp.zeros(1, dtype=wp.uint64, device="cpu")
  hfield_handle = wp.zeros(1, dtype=wp.uint64, device="cpu")
  hfield_half = wp.zeros(1, dtype=wp.vec3, device="cpu")
  flags_len = nworld * ninst if world_optics else ninst
  flags = wp.array((np.arange(flags_len) + 1).astype(np.uint32), dtype=wp.uint32, device="cpu")
  inst_handle = wp.zeros(ninst, dtype=wp.uint64, device="cpu")
  grid = wp.vec3i(2, 2, 1)

  # Reference 5-launch unfused path:
  bounds = wp.empty(ops.BOUNDS * nworld, dtype=float, device="cpu")
  wp.launch_tiled(
    ops.world_bounds,
    dim=(nworld,),
    inputs=[
      instance_type, instance_mesh, 0, instance_material, instance_size, instance_color, material_base_color,
      mask, mesh_lower, mesh_upper, mesh_frame_t, hfield_half,
      instance_pos, instance_rot, instance_visible, visible_slot, True, all_ids, all_ids, reach.default_limits(),
    ],
    outputs=[bounds],
    block_dim=ops.BOUNDS_BLOCK,
    device="cpu",
  )
  cell_ref = wp.zeros(nworld * rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, dtype=wp.vec3, device="cpu")
  wp.launch(ops.update_cell, dim=nworld, inputs=[bounds, grid], outputs=[cell_ref], device="cpu")

  inst_ref = wp.zeros(nworld * ntri, dtype=ops.OptixInstance, device="cpu")
  wp.launch(
    ops.write_instances(shared=False, world_optics=world_optics),
    dim=(nworld, ntri),
    inputs=[
      instance_type, instance_mesh, 0, instance_material, instance_size, instance_color, material_base_color,
      mesh_handle, mesh_frame_t, wp.uint64(99), hfield_handle, flags, inst_handle, mask,
      instance_pos, instance_rot, shared_pos, shared_rot, instance_visible, visible_slot, True, tri_ids, tri_ids, cell_ref,
      reach.default_limits(),
    ],
    outputs=[inst_ref],
    device="cpu",
  )
  cvert_ref = wp.zeros(2 * nworld * ncurve, dtype=wp.vec3, device="cpu")
  cwid_ref = wp.zeros(2 * nworld * ncurve, dtype=float, device="cpu")
  wp.launch(
    ops.write_curves(shared=False),
    dim=(nworld, ncurve),
    inputs=[
      instance_type, 0, instance_material, instance_size, instance_color, material_base_color,
      instance_pos, instance_rot, shared_pos, shared_rot, instance_visible, visible_slot, True, curve_ids, curve_ids, cell_ref,
      reach.default_limits(),
    ],
    outputs=[cvert_ref, cwid_ref],
    device="cpu",
  )
  paabb_ref = wp.zeros(nworld * nprim, dtype=ops.Aabb, device="cpu")
  pcode_ref = wp.zeros((nworld, nprim), dtype=int, device="cpu")
  wp.launch(
    ops.write_primitive_bounds(shared=False),
    dim=(nworld, nprim),
    inputs=[
      instance_type, 0, instance_material, instance_size, instance_color, material_base_color,
      instance_pos, instance_rot, shared_pos, shared_rot, instance_visible, visible_slot, True, prim_ids, prim_ids, cell_ref,
      reach.default_limits(),
    ],
    outputs=[paabb_ref, pcode_ref],
    device="cpu",
  )

  # Single-launch fused mixed path:
  cell_f = wp.zeros(nworld * rt_trace.CELL_SIZE + rt_trace.SHARED_BOX, dtype=wp.vec3, device="cpu")
  inst_f = wp.zeros(nworld * ntri, dtype=ops.OptixInstance, device="cpu")
  cvert_f = wp.zeros(2 * nworld * ncurve, dtype=wp.vec3, device="cpu")
  cwid_f = wp.zeros(2 * nworld * ncurve, dtype=float, device="cpu")
  paabb_f = wp.zeros(nworld * nprim, dtype=ops.Aabb, device="cpu")
  pcode_f = wp.zeros((nworld, nprim), dtype=int, device="cpu")
  wp.launch_tiled(
    ops.write_world_fused_mixed(world_optics=world_optics),
    dim=(nworld,),
    inputs=[
      instance_type, instance_mesh, 0, instance_material, instance_size, instance_color, material_base_color,
      mesh_handle, mesh_lower, mesh_upper, mesh_frame_t, wp.uint64(99), hfield_handle, hfield_half,
      flags, inst_handle, mask,
      instance_pos, instance_rot, instance_visible, visible_slot, True,
      all_ids, all_ids, ntri, ncurve, nprim, grid, reach.default_limits(),
    ],
    outputs=[cell_f, inst_f, cvert_f, cwid_f, paabb_f, pcode_f],
    block_dim=ops.BOUNDS_BLOCK,
    device="cpu",
  )

  np.testing.assert_array_equal(host_copy(cell_f), host_copy(cell_ref))
  assert host_copy(inst_f).tobytes() == host_copy(inst_ref).tobytes()
  np.testing.assert_array_equal(host_copy(cvert_f), host_copy(cvert_ref))
  np.testing.assert_array_equal(host_copy(cwid_f), host_copy(cwid_ref))
  np.testing.assert_array_equal(host_copy(paabb_f), host_copy(paabb_ref))
  np.testing.assert_array_equal(host_copy(pcode_f), host_copy(pcode_ref))


# 6. Staggered LBVH rebuilds -----------------------------------------------------------------------


@wp.kernel(enable_backward=False)
def _query_under_root(
  bvh_id: wp.uint64,
  roots: wp.array1d[int],
  group_size: int,
  lower: wp.array1d[wp.vec3],
  upper: wp.array1d[wp.vec3],
  found_out: wp.array1d[int],
):
  """1 where item i is found under its world root (and no other world's item is returned)."""
  i = wp.tid()
  query = wp.bvh_query_aabb(bvh_id, lower[i], upper[i], roots[i // group_size])
  k = int(0)
  while wp.bvh_query_next(query, k):
    if k == i:
      found_out[i] = 1
    if k // group_size != i // group_size:
      found_out[i] = -1


@pytest.mark.parametrize(
  ("nworld", "group", "rebuild_every", "spread"),
  [
    (4, 16, 4, 1.0),
    (5, 13, 3, 1.0),
    (8, 32, 64, 1.0),
    (3, 64, 2, 0.0),  # coincident centres (deep ladder / packed leaves)
  ],
)
def test_staggered_lbvh_keeps_valid_subtrees_every_frame(
  nworld: int, group: int, rebuild_every: int, spread: float
) -> None:
  """Across a full cycle of staggered rebuilds, every world's subtree remains valid and isolated."""
  rng = np.random.default_rng(nworld * 100 + group)
  n = nworld * group
  offsets = np.repeat(np.arange(nworld)[:, None] * 100.0, group, 0)
  centres = (rng.normal(size=(n, 3)) + offsets).astype(np.float32)
  lower = wp.array(centres - 0.1, dtype=wp.vec3, device="cpu")
  upper = wp.array(centres + 0.1, dtype=wp.vec3, device="cpu")
  groups = wp.array(np.repeat(np.arange(nworld), group).astype(np.int32), dtype=int, device="cpu")
  bvh = wp.Bvh(lower, upper, groups=groups, constructor="sah")
  rebuild = lbvh.Rebuild(bvh, nworld, group)
  roots = wp.zeros(nworld, dtype=int, device="cpu")
  frames = wp.zeros(1, dtype=int, device="cpu")

  steps = min(rebuild_every + 2, 10)
  for step in range(1, steps + 1):
    moved = (rng.normal(size=(n, 3)) * 3.0 * spread + offsets).astype(np.float32)
    lower.assign(moved - 0.1)
    upper.assign(moved + 0.1)
    frames.fill_(step)
    rebuild.rebuild_staggered(frames, rebuild_every, lower, upper, roots)
    bvh.refit()
    below = wp.zeros(n, dtype=int, device="cpu")
    wp.launch(_query_under_root, dim=n, inputs=[bvh.id, roots, group, lower, upper], outputs=[below], device="cpu")
    assert (below.numpy() == 1).all(), f"failed on step {step}"


# 7. Validator single-block skips flags.zero_() ----------------------------------------------------


def test_validator_block_skips_flags_zero_and_catches_errors(monkeypatch: pytest.MonkeyPatch) -> None:
  """Small/medium workloads use `validate_block` (0 `flags.zero_()` calls) and still catch errors
  immediately on the next render."""
  with _host_scene(nworld=2, per_world=rw.PerWorld(light=["strength"])) as r:
    zeros: list[int] = []
    orig_zero = r._watch.validator.flags.zero_

    def counted_zero() -> None:
      zeros.append(1)
      orig_zero()

    monkeypatch.setattr(r._watch.validator.flags, "zero_", counted_zero)
    r.render()
    r.render()
    assert zeros == []
    # Mutate strength to NaN on frame 2 -> immediate catch on frame 3.
    tbl = r.per_world["light.strength"]
    arr = tbl.numpy().copy()
    arr[1, 0] = np.nan
    tbl.assign(arr)
    r.render()
    assert zeros == []
    with pytest.raises(ValueError, match=r"light\.strength"):
      r.render()
