"""Tests for `raywarp.integrations.mujoco.cpu`: `feed_mjdata`, `CpuMujocoRenderer`,
`patch_robosuite`, and `patch_dm_control`."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from raywarp.integrations.mujoco import cpu

# ---------------------------------------------------------------------------
# Pure duck-typed tests (no `mujoco` / `mujoco_warp` required)
# ---------------------------------------------------------------------------


def _mock_target(nworld: int = 2, ngeom: int = 2, ncam: int = 1, nlight: int = 1) -> SimpleNamespace:
  with wp.ScopedDevice("cpu"):
    return SimpleNamespace(
      geom_xpos=wp.zeros((nworld, ngeom), dtype=wp.vec3f),
      geom_xmat=wp.zeros((nworld, ngeom), dtype=wp.mat33f),
      cam_xpos=wp.zeros((nworld, ncam), dtype=wp.vec3f),
      cam_xmat=wp.zeros((nworld, ncam), dtype=wp.mat33f),
      light_xpos=wp.zeros((nworld, nlight), dtype=wp.vec3f),
      light_xdir=wp.zeros((nworld, nlight), dtype=wp.vec3f),
      flexvert_xpos=wp.zeros((nworld, 0), dtype=wp.vec3f),
      qpos=wp.zeros((nworld, 7), dtype=wp.float32),
      site_xpos=wp.zeros((nworld, 1), dtype=wp.vec3f),
    )


def _mock_mjdata(offset: float = 0.0, *, flat_mat: bool = True) -> SimpleNamespace:
  eye = np.eye(3, dtype=np.float64)
  rot = eye.reshape(9) if flat_mat else eye
  return SimpleNamespace(
    geom_xpos=np.array([[0.0, 0.0, 0.0], [offset, 1.0, 2.0]], dtype=np.float64),
    geom_xmat=np.stack([rot, rot]),
    cam_xpos=np.array([[0.0, -2.0 + offset, 0.5]], dtype=np.float64),
    cam_xmat=np.stack([rot]),
    light_xpos=np.array([[0.0, 0.0, 3.0 + offset]], dtype=np.float64),
    light_xdir=np.array([[0.0, 0.0, -1.0]], dtype=np.float64),
    qpos=np.array([offset, 0.0, 0.5, 1.0, 0.0, 0.0, 0.0], dtype=np.float64),
    site_xpos=np.array([[offset, 0.0, 0.0]], dtype=np.float64),
  )


def test_feed_mjdata_duck_typed_single_and_batch():
  # Single world with flattened (n, 9) rotation matrices -> Warp target in-place.
  t1 = _mock_target(nworld=1)
  ptr_pos, ptr_mat = t1.geom_xpos.ptr, t1.geom_xmat.ptr
  d0 = _mock_mjdata(offset=1.5, flat_mat=True)
  cpu.feed_mjdata(t1, d0)
  assert t1.geom_xpos.ptr == ptr_pos
  assert t1.geom_xmat.ptr == ptr_mat
  np.testing.assert_allclose(t1.geom_xpos.numpy()[0, 1], [1.5, 1.0, 2.0], atol=1e-6)
  np.testing.assert_allclose(t1.geom_xmat.numpy()[0, 1], np.eye(3), atol=1e-6)
  np.testing.assert_allclose(t1.cam_xpos.numpy()[0, 0], [0.0, -0.5, 0.5], atol=1e-6)
  np.testing.assert_allclose(t1.light_xpos.numpy()[0, 0], [0.0, 0.0, 4.5], atol=1e-6)
  # Default `FIELDS` skips unused `qpos`/`site_xpos`; explicit `fields=` copies them on demand.
  np.testing.assert_allclose(t1.qpos.numpy()[0, 0], 0.0, atol=1e-6)
  cpu.feed_mjdata(t1, d0, fields=(*cpu.FIELDS, "qpos", "site_xpos"))
  np.testing.assert_allclose(t1.qpos.numpy()[0, 0], 1.5, atol=1e-6)
  np.testing.assert_allclose(t1.site_xpos.numpy()[0, 0], [1.5, 0.0, 0.0], atol=1e-6)

  # Batched N=2 list with (n, 3, 3) rotation matrices -> Warp target.
  t2 = _mock_target(nworld=2)
  cpu.feed_mjdata(t2, [_mock_mjdata(0.25, flat_mat=False), _mock_mjdata(2.75, flat_mat=False)])
  np.testing.assert_allclose(t2.geom_xpos.numpy()[:, 1, 0], [0.25, 2.75], atol=1e-6)
  np.testing.assert_allclose(t2.light_xpos.numpy()[:, 0, 2], [3.25, 5.75], atol=1e-6)

  # NumPy destination target works too.
  np_target = SimpleNamespace(
    geom_xpos=np.zeros((2, 2, 3), dtype=np.float32),
    geom_xmat=np.zeros((2, 2, 3, 3), dtype=np.float32),
  )
  cpu.feed_mjdata(np_target, [_mock_mjdata(1.0), _mock_mjdata(4.0)])
  np.testing.assert_allclose(np_target.geom_xpos[:, 1, 0], [1.0, 4.0], atol=1e-6)


def test_feed_mjdata_validation_errors():
  t2 = _mock_target(nworld=2)
  with pytest.raises(ValueError, match="empty"):
    cpu.feed_mjdata(t2, [])
  with pytest.raises(ValueError, match="input data has no geom_xpos"):
    cpu.feed_mjdata(t2, SimpleNamespace())
  with pytest.raises(ValueError, match="target_data has no geom_xpos"):
    cpu.feed_mjdata(SimpleNamespace(), _mock_mjdata())
  with pytest.raises(ValueError, match="mismatches target"):
    cpu.feed_mjdata(t2, _mock_mjdata())  # 1 unbatched item into nworld=2 target


def test_patch_helpers_duck_typed_without_mujoco(monkeypatch):
  import raywarp.integrations.mujoco as rw_mj

  assert rw_mj.feed_mjdata is cpu.feed_mjdata
  assert rw_mj.CpuMujocoRenderer is cpu.CpuMujocoRenderer
  assert rw_mj.patch_robosuite is cpu.patch_robosuite
  assert rw_mj.patch_dm_control is cpu.patch_dm_control

  calls: list[tuple[str, object]] = []

  class _FakeRenderer:
    def __init__(self, mj_model: object, *, resolution: tuple[int, int] = (256, 256), usd_stage: object = None, **_kwargs: object) -> None:
      self.model: object = mj_model
      self.resolution = resolution
      self.usd_stage: object = usd_stage
      self.camera: object = None
      calls.append(("init", (mj_model, resolution, usd_stage)))

    def update_scene(self, data, camera=None):
      self.camera = camera
      calls.append(("update", (data, camera)))

    def render(self, *, depth=None):
      w, h = self.resolution
      if depth:
        return np.full((h, w), 1.25, dtype=np.float32)
      return np.full((h, w, 3), 200, dtype=np.uint8)

    def render_rgb_depth(self):
      return self.render(depth=False), self.render(depth=True)

  monkeypatch.setattr(cpu, "CpuMujocoRenderer", _FakeRenderer)

  # robosuite env.sim with wrapped `_model` / `_data`
  raw_model, raw_data = object(), object()
  sim = SimpleNamespace(model=SimpleNamespace(_model=raw_model), data=SimpleNamespace(_data=raw_data))
  env = SimpleNamespace(sim=sim)
  assert cpu.patch_robosuite(env, resolution=(40, 30), usd_stage="scene.usd") is env
  rgb = sim.render(48, 32, camera_name="agentview", depth=False, device_id=-1)
  assert rgb.shape == (32, 48, 3) and rgb.dtype == np.uint8
  assert calls[0] == ("init", (sim.model, (48, 32), "scene.usd"))
  rgb2, dep = sim.render(48, 32, camera_name="wrist", depth=True)
  assert rgb2.shape == (32, 48, 3) and dep.shape == (32, 48) and dep.dtype == np.float32
  assert len(sim._raywarp_renderers) == 1
  assert calls[-1] == ("update", (raw_data, "wrist"))

  # dm_control Physics with `.ptr` handles
  phys = SimpleNamespace(model=SimpleNamespace(ptr=raw_model), data=SimpleNamespace(ptr=raw_data))
  assert cpu.patch_dm_control(phys, resolution=(64, 48)) is phys
  dm_rgb = phys.render(height=24, width=36, camera_id=0, overlays=())
  assert dm_rgb.shape == (24, 36, 3) and dm_rgb.dtype == np.uint8
  dm_dep = phys.render(height=24, width=36, camera_id="front", depth=True)
  assert dm_dep.shape == (24, 36) and dm_dep.dtype == np.float32
  assert calls[-1] == ("update", (raw_data, "front"))


# ---------------------------------------------------------------------------
# End-to-end real MuJoCo + Raywarp rendering tests
# ---------------------------------------------------------------------------

SCENE_XML = """
<mujoco>
  <worldbody>
    <light pos="0 -1 3" dir="0 0.2 -1"/>
    <camera name="front" pos="0 -2.0 0.5" xyaxes="1 0 0 0 0 1" fovy="45"/>
    <camera name="side" pos="2.0 0 0.5" xyaxes="0 1 0 0 0 1" fovy="45"/>
    <geom name="floor" type="plane" size="5 5 0.1" rgba="0.4 0.4 0.4 1"/>
    <body name="box_body" pos="0 0 0.5">
      <freejoint/>
      <geom name="red_box" type="box" size="0.3 0.3 0.3" rgba="0.9 0.1 0.1 1"/>
    </body>
  </worldbody>
</mujoco>
"""


def _make_scene():
  mujoco = pytest.importorskip("mujoco")
  pytest.importorskip("mujoco_warp")
  mjm = mujoco.MjModel.from_xml_string(SCENE_XML)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  return mujoco, mjm, mjd


def test_cpu_renderer_colored_box_camera_and_depth():
  mujoco, mjm, mjd = _make_scene()
  with cpu.CpuMujocoRenderer(mjm, resolution=(32, 24), device="cpu") as r:
    ptr_before = r.data.geom_xpos.ptr
    r.update_scene(mjd, camera="front")
    assert r.data.geom_xpos.ptr == ptr_before
    rgb = r.render()
    assert rgb.shape == (24, 32, 3)
    assert rgb.dtype == np.uint8
    center = rgb[12, 16]
    # Center pixel hits the red box (R clearly dominates G and B).
    assert int(center[0]) > int(center[1]) + 40
    assert int(center[0]) > int(center[2]) + 40

    # Depth rendering matches exact distance: camera at y=-2.0, box front face at y=-0.3 -> 1.7 m.
    r.enable_depth_rendering()
    depth = r.render()
    assert depth.shape == (24, 32)
    assert depth.dtype == np.float32
    np.testing.assert_allclose(depth[12, 16], 1.7, atol=2e-2)
    r.disable_depth_rendering()

    # MjvCamera fixedcamid selector works too.
    mjv_cam = mujoco.MjvCamera()
    mjv_cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
    mjv_cam.fixedcamid = 1
    r.update_scene(mjd, camera=mjv_cam)
    side_rgb = r.render()
    assert side_rgb.shape == (24, 32, 3)

    with pytest.raises(ValueError, match="Unknown camera"):
      r.update_scene(mjd, camera="missing_cam")


def test_cpu_renderer_batched_nworld2_different_poses():
  mujoco, mjm, d0 = _make_scene()
  d1 = mujoco.MjData(mjm)
  # Move world 1's box 0.6 m closer to the front camera (front face at y=-0.9, dist=1.1 m).
  d1.qpos[:3] = [0.0, -0.6, 0.5]
  mujoco.mj_forward(mjm, d1)

  with cpu.CpuMujocoRenderer(mjm, nworld=2, resolution=(24, 24), device="cpu") as r:
    rgb_batch = r.render_batch([d0, d1], camera="front")
    assert rgb_batch.shape == (2, 24, 24, 3)
    assert rgb_batch.dtype == np.uint8
    assert not np.array_equal(rgb_batch[0], rgb_batch[1])

    depth_batch = r.render_batch([d0, d1], camera="front", depth=True)
    assert depth_batch.shape == (2, 24, 24)
    assert depth_batch.dtype == np.float32
    np.testing.assert_allclose(depth_batch[:, 12, 12], [1.7, 1.1], atol=2e-2)


def test_patch_robosuite_and_dm_control_end_to_end():
  _mujoco, mjm, mjd = _make_scene()

  # Mock robosuite env.sim
  sim = SimpleNamespace(model=SimpleNamespace(_model=mjm), data=SimpleNamespace(_data=mjd))
  env = SimpleNamespace(sim=sim)
  cpu.patch_robosuite(env, device="cpu")
  try:
    rgb = sim.render(32, 24, camera_name="front", depth=False)
    assert rgb.shape == (24, 32, 3) and rgb.dtype == np.uint8
    assert int(rgb[12, 16, 0]) > int(rgb[12, 16, 1]) + 40

    rgb2, dep = sim.render(32, 24, camera_name="front", depth=True)
    assert rgb2.shape == (24, 32, 3) and dep.shape == (24, 32) and dep.dtype == np.float32
    np.testing.assert_allclose(dep[12, 16], 1.7, atol=2e-2)
  finally:
    for r in sim._raywarp_renderers.values():
      r.close()

  # Mock dm_control Physics
  phys = SimpleNamespace(model=SimpleNamespace(ptr=mjm), data=SimpleNamespace(ptr=mjd))
  cpu.patch_dm_control(phys, device="cpu")
  try:
    dm_rgb = phys.render(height=24, width=32, camera_id=0, depth=False)
    assert dm_rgb.shape == (24, 32, 3) and dm_rgb.dtype == np.uint8
    assert int(dm_rgb[12, 16, 0]) > int(dm_rgb[12, 16, 1]) + 40

    dm_dep = phys.render(height=24, width=32, camera_id="front", depth=True)
    assert dm_dep.shape == (24, 32) and dm_dep.dtype == np.float32
    np.testing.assert_allclose(dm_dep[12, 16], 1.7, atol=2e-2)
  finally:
    for r in phys._raywarp_renderers.values():
      r.close()


def test_mujoco_scene_populates_optics_inputs_for_per_world_alpha():
  """`mujoco.scene(...)` populates `GpuScene.optics_inputs` so per-world `alpha` / `material`
  derivation can compute translucent optics on MuJoCo scenes."""
  import raywarp as rw
  import raywarp.integrations.mujoco

  _mujoco, mjm, _mjd = _make_scene()
  mjw = pytest.importorskip("mujoco_warp")
  with wp.ScopedDevice("cpu"):
    gpu = rw.integrations.mujoco.scene(mjm, mjw.put_model(mjm))
  assert gpu.optics_inputs is not None
  assert gpu.optics_inputs.base.shape == (gpu.nmaterial, 4)
  assert gpu.optics_inputs.color.shape == (gpu.ninstance, 4)
  assert gpu.optics_inputs.material.shape == (gpu.ninstance,)
  with wp.ScopedDevice("cpu"):
    with rw.Renderer(
      gpu,
      nworld=2,
      resolution=(8, 8),
      settings=rw.RenderSettings(performance=rw.settings.Performance(traversal="software")),
      per_world=rw.PerWorld(material=["base_color"], alpha=True),
    ) as r:
      assert r.features.world_optics is True
      assert r.features.translucent_shadows is True
