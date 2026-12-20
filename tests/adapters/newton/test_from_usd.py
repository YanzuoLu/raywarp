"""Newton stage ingest: USD rigid bodies matched to Newton bodies, import transforms (host only)."""

from pathlib import Path

import numpy as np
import pytest
import warp as wp

newton = pytest.importorskip("newton")
pxr = pytest.importorskip("pxr")

from pxr import UsdGeom, UsdPhysics

import raywarp.integrations.newton as rw_newton
from raywarp.integrations.newton.from_usd import usd_tables


def _stage(path: Path, bodies: dict[str, tuple[float, float, float]]) -> str:
  """A z-up stage: one rigid body Xform with a cube visual per entry, and a static ground cube."""
  stage = pxr.Usd.Stage.CreateNew(str(path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  for prim, pos in bodies.items():
    body = UsdGeom.Xform.Define(stage, prim)
    UsdGeom.XformCommonAPI(body).SetTranslate(pos)
    UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
    UsdGeom.Cube.Define(stage, f"{prim}/Visual").CreateSizeAttr(0.2)
  ground = UsdGeom.Cube.Define(stage, "/World/Ground")
  UsdGeom.XformCommonAPI(ground).SetTranslate((0.0, 0.0, -0.05))
  stage.GetRootLayer().Save()
  return str(path)


def test_a_suffix_naming_two_bodies_of_one_world_raises(tmp_path):
  stage = _stage(tmp_path / "s.usda", {"/Robot/Link": (0.0, 0.0, 1.0)})
  builder = newton.ModelBuilder()
  for prefix in ("/a", "/b"):  # two prefixed replicas in the same (global) world
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label=f"{prefix}/Robot/Link")
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
  model = builder.finalize(device="cpu")
  with pytest.raises(ValueError, match="matches several Newton bodies of world"):
    rw_newton.load_usd(model, stage)


def test_prefixed_replicas_in_different_worlds_bind_one_body_each(tmp_path):
  stage = _stage(tmp_path / "s.usda", {"/Robot/Link": (0.0, 0.0, 1.0)})
  item = newton.ModelBuilder()
  body = item.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label="/Robot/Link")
  item.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
  builder = newton.ModelBuilder()
  for w in range(2):
    builder.begin_world()
    builder.add_builder(item, xform=wp.transform((2.0 * w, 0.0, 0.0), wp.quat_identity()), label_prefix=f"/env_{w}")
    builder.end_world()
  model = builder.finalize(device="cpu")
  host = rw_newton.load_usd(model, stage)
  tables = usd_tables(model, host, host.ninstance, stage)
  visual = host.instances.paths.tolist().index("/Robot/Link/Visual")
  assert tables.body[:, visual].tolist() == [0, 1]
  # The static ground is copied per world too: row w's copy is world w's (viewer world offsets).
  ground = host.instances.paths.tolist().index("/World/Ground")
  assert tables.world[:, ground].tolist() == [0, 1]


def test_static_placement_follows_the_import_transform_most_bodies_agree_on(tmp_path):
  bodies = {"/World/A": (0.0, 0.0, 1.0), "/World/B": (1.0, 0.0, 1.0), "/World/C": (2.0, 0.0, 1.0)}
  stage = _stage(tmp_path / "s.usda", bodies)
  offset = np.array([0.0, 0.0, 0.5])  # Newton's import transform (e.g. add_usd(xform=...))
  builder = newton.ModelBuilder()
  for prim, pos in bodies.items():
    moved = (0.0, 3.0, 0.0) if prim == "/World/A" else (0.0, 0.0, 0.0)  # A (the first) moved after import
    start = np.asarray(pos) + offset + np.asarray(moved)
    body = builder.add_body(xform=wp.transform(wp.vec3(*start), wp.quat_identity()), label=prim)
    builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
  model = builder.finalize(device="cpu")
  host = rw_newton.load_usd(model, stage)
  tables = usd_tables(model, host, host.ninstance, stage)
  ground = host.instances.paths.tolist().index("/World/Ground")
  np.testing.assert_allclose(tables.local[0, ground, :3], [0.0, 0.0, 0.45], atol=1e-6)
  assert host.report.approximated["newton.import_transform(bodies_moved_after_import)"] == 1


def test_one_row_tables_of_a_multi_world_model(tmp_path):
  """A 2-world model whose USD body matches in world 0 only (a robot added to one world): the
  tables have one row (no body replicated), `local` included (it had one row per world)."""
  stage = _stage(tmp_path / "s.usda", {"/Robot/Link": (0.0, 0.0, 1.0)})
  builder = newton.ModelBuilder()
  for w in range(2):
    builder.begin_world()
    if w == 0:
      body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label="/Robot/Link")
      builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    else:
      builder.add_shape_box(-1, hx=0.1, hy=0.1, hz=0.1)
    builder.end_world()
  model = builder.finalize(device="cpu")
  host = rw_newton.load_usd(model, stage)
  tables = usd_tables(model, host, host.ninstance, stage)
  assert tables.body.shape == tables.world.shape == tables.shape.shape == tables.local.shape[:2] == (1, host.ninstance)
  visual = host.instances.paths.tolist().index("/Robot/Link/Visual")
  assert tables.body[0, visual] == 0


def test_non_usd_procedural_shapes_merge_onto_cached_usd_stage(tmp_path):
  """Adding a procedural Newton shape (e.g. a ground plane) still loads the USD stage through its
  `.rayw` cache on warm start and appends the procedural shape cleanly."""
  import raywarp as rw

  stage = _stage(tmp_path / "s.usda", {"/Robot/Link": (0.0, 0.0, 1.0)})
  builder = newton.ModelBuilder()
  builder.add_ground_plane()
  body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()), label="/Robot/Link")
  builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, label="/Robot/Link/Visual")
  model = builder.finalize(device="cpu")

  cache = tmp_path / "cache"
  cold = rw_newton.load_usd(model, stage, cache=cache)
  assert "warm_load" not in cold.report.timings
  assert list(cache.glob("*.rayw"))
  assert cold.ninstance == 3  # 2 USD instances + 1 procedural ground plane
  assert int(cold.instances.kind[-1]) == int(rw.scene.InstanceKind.PLANE)

  warm = rw_newton.load_usd(model, stage, cache=cache)
  assert "warm_load" in warm.report.timings
  assert warm.ninstance == cold.ninstance
  assert int(warm.instances.kind[-1]) == int(rw.scene.InstanceKind.PLANE)
  np.testing.assert_array_equal(warm.instances.xform, cold.instances.xform)
  # Binding works seamlessly on the merged warm scene.
  binding = rw_newton.binding(warm, model, stage=stage)
  assert binding.ninstance == warm.ninstance


def test_world_offsets_work_with_per_world_static_instances_without_merge_worlds():
  """Replicated static shapes placed in per-world columns via `PerWorld(pose=["*"])` accept
  `StateView.world_offsets` without requiring `merge_worlds=True`."""
  import raywarp as rw

  item = newton.ModelBuilder()
  item.add_shape_box(-1, xform=wp.transform((0.0, 0.0, 0.0), wp.quat_identity()), hx=0.5, hy=0.5, hz=0.5)
  builder = newton.ModelBuilder()
  builder.replicate(item, 2, spacing=(0.0, 0.0, 0.0))
  model = builder.finalize(device="cpu")

  host = rw_newton.load(model)
  scene = rw.upload(host, device="cpu", binding=rw_newton.binding(host, model))
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"), gi=rw.settings.GI(enabled=False))
  with rw.Renderer(
    scene,
    nworld=2,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(9, 9),
    settings=settings,
    per_world=rw.PerWorld(pose=["*"]),
  ) as r:
    # Both worlds look straight down from z=5 at (0, 0, 0); world 1's box moves +2m in +z.
    r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
    offsets = wp.array([(0.0, 0.0, 0.0), (0.0, 0.0, 2.0)], dtype=wp.vec3, device="cpu")
    out = r.render(rw_newton.StateView(model.state(), world_offsets=offsets))
    assert out.depth is not None
    depth = out.depth.numpy().reshape(2, 9, 9)
    np.testing.assert_allclose(depth[:, 4, 4], [4.5, 2.5], atol=1e-3)


def test_load_usd_applies_import_transform_to_domelight_and_camera(tmp_path):
  """`load_usd` applies `T_import` (e.g. Y-up stage imported into Z-up Newton) to stage `DomeLight`
  environment rotations and stage `Camera` transforms."""
  from pxr import Gf, Usd, UsdGeom, UsdLux

  stage_path = tmp_path / "yup_env_cam.usda"
  stage = Usd.Stage.CreateNew(str(stage_path))
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, "/World")
  cube = UsdGeom.Cube.Define(stage, "/World/Box")
  cube.CreateSizeAttr(1.0)
  dome = UsdLux.DomeLight.Define(stage, "/World/Dome")
  dome.CreateIntensityAttr(1.0)
  cam = UsdGeom.Camera.Define(stage, "/World/Cam")
  UsdGeom.XformCommonAPI(cam).SetTranslate(Gf.Vec3d(0.0, 2.0, 5.0))
  stage.GetRootLayer().Save()

  builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
  builder.add_usd(str(stage_path))
  model = builder.finalize(device="cpu")

  # Load USD into Z-up Newton model with T_import applied to DomeLight and Camera.
  host = rw_newton.load_usd(model, str(stage_path))
  # Y-up (0, 2, 5) rotated +90 deg around X into Z-up becomes (0, -5, 2).
  assert host.cameras is not None and len(host.cameras.names) == 1
  cam_pos = host.cameras.xform[0, :, 3]
  np.testing.assert_allclose(cam_pos, [0.0, -5.0, 2.0], atol=1e-4)
  # DomeLight rotation must also reflect the +90 deg X up-axis rotation (not identity).
  assert host.environments is not None and len(host.environments.rotation) == 1
  rot = host.environments.rotation[0]
  assert not np.allclose(rot, np.eye(3), atol=1e-2)
