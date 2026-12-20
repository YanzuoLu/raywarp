"""Targeted regression tests for W3-5 temporal state, episode resets, hard camera cuts,
domain randomization without motion, long-rollout precision/counters, CUDA-graph resets,
and integration reset hooks."""

from __future__ import annotations

import math

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.platform.cadence import Cadence
from raywarp.core.post.sensor.effects import _advance as sensor_advance
from raywarp.core.shade.materials import brdf
from raywarp.integrations import mujoco as mjr

_BOX_ROOM_XML = """
<mujoco>
  <option timestep="0.01"/>
  <visual>
    <headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <asset>
    <material name="wall_mat" rgba="0.85 0.12 0.10 1"/>
    <material name="box_mat" rgba="0.85 0.15 0.15 1"/>
  </asset>
  <worldbody>
    <light name="key" pos="0.0 -1.5 2.4" dir="0.0 0.5 -1.0" diffuse="2.0 2.0 2.0" specular="1.0 1.0 1.0" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.8 0.8 0.8 1"/>
    <geom name="back_wall" type="box" pos="0 1.6 1.0" size="2.0 0.05 1.2" material="wall_mat"/>
    <body name="box" pos="0.0 0.3 0.25">
      <freejoint name="box_jnt"/>
      <geom name="box_g" type="box" size="0.25 0.25 0.25" material="box_mat"/>
    </body>
    <camera name="main" pos="0 -2.4 1.1" xyaxes="1 0 0 0 0.3 0.95" fovy="55"/>
  </worldbody>
</mujoco>
"""


def _build_mj(nworld: int, device: str) -> tuple[mujoco.MjModel, mjw.Model, mjw.Data, rw.GpuScene[mjw.Data]]:
  mjm = mujoco.MjModel.from_xml_string(_BOX_ROOM_XML)
  with wp.ScopedDevice(device):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld)
    mjw.forward(m, d)
  scene = mjr.scene(mjm, m)
  return mjm, m, d, scene


def _u8(rgb: wp.array | None) -> np.ndarray:
  assert rgb is not None
  return rgb.numpy()[..., :3]


def test_r2_sample_2d_full_precision_over_long_rollout() -> None:
  """`brdf.r2_sample_2d` keeps full float32 precision past frame 65,535 with no 65,536 wrap."""

  @wp.kernel
  def _sample(frame_idx: int, out: wp.array1d[wp.vec2]):
    i = wp.tid()
    out[i] = brdf.r2_sample_2d(wp.uint32(i + 12345), frame_idx)

  u0 = wp.empty(4096, dtype=wp.vec2, device="cpu")
  u_hi = wp.empty(4096, dtype=wp.vec2, device="cpu")
  u_wrap = wp.empty(4096, dtype=wp.vec2, device="cpu")
  wp.launch(_sample, dim=4096, inputs=[0], outputs=[u0], device="cpu")
  wp.launch(_sample, dim=4096, inputs=[65535], outputs=[u_hi], device="cpu")
  wp.launch(_sample, dim=4096, inputs=[65536], outputs=[u_wrap], device="cpu")
  n0 = u0.numpy()
  nhi = u_hi.numpy()
  nwrap = u_wrap.numpy()
  assert np.all((nhi >= 0.0) & (nhi < 1.0))
  # Before the uint32 Kronecker fix, frame 65,535 collapsed to 256 quantized buckets.
  uniq0 = len(np.unique(np.round(n0[:, 0] * 65536.0)))
  uniq_hi = len(np.unique(np.round(nhi[:, 0] * 65536.0)))
  assert uniq_hi >= int(0.8 * uniq0), f"R2 precision collapsed: uniq0={uniq0}, uniq_hi={uniq_hi}"
  assert float(np.abs(nwrap - n0).max()) > 0.1, "R2 sequence wrapped back to frame 0 at 65536"


def test_sensor_and_cadence_counters_wrap_cleanly() -> None:
  """Sensor frame counter and Cadence counter wrap safely before int32 overflow."""
  skip = wp.zeros(1, dtype=bool, device="cpu")
  frame = wp.array([(1 << 30) - 1], dtype=int, device="cpu")
  wp.launch(sensor_advance, dim=1, inputs=[skip], outputs=[frame], device="cpu")
  assert int(frame.numpy()[0]) == 0

  cad = Cadence(wp.get_device("cpu"))
  cad.frames.fill_((1 << 30) - 1)
  due = cad.tick(4)
  assert int(due.numpy()[0]) == 1
  assert int(cad.frames.numpy()[0]) == 0


def test_locked_auto_exposure_metering_mode_change_remeters() -> None:
  """Changing `exposure.metering` from average to spot in locked mode invalidates and re-meters."""
  # Bright small center sphere against dark background so spot vs average EV differ strongly.
  xml = """
  <mujoco>
    <visual><headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/></visual>
    <worldbody>
      <light pos="0 -1.5 0.5" dir="0 1 -0.2" diffuse="4 4 4"/>
      <geom name="wall" type="plane" pos="0 2 0" zaxis="0 -1 0" size="6 6 0.1" rgba="0.03 0.03 0.03 1"/>
      <geom name="spot_target" type="sphere" pos="0 0.5 0.5" size="0.22" rgba="0.95 0.95 0.95 1"/>
      <camera name="main" pos="0 -1.5 0.5" xyaxes="1 0 0 0 0 1" fovy="60"/>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(xml)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=1)
    mjw.forward(m, d)
  scene = mjr.scene(mjm, m)
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb"),
    **{
      "gi.enabled": False,
      "environment.enabled": False,
      "lighting.fill": 0.0,
      "aa.mode": "none",
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
      "exposure.metering": "average",
      "performance.traversal": "software",
    },
  )
  with rw.Renderer(scene, nworld=1, cameras=["main"], resolution=(48, 36), settings=cfg) as r:
    r.render(d)
    assert r._exposure_locked  # noqa: SLF001
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    ev_avg = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    r.update_settings(**{"exposure.metering": "spot"})
    assert not r._exposure_locked  # noqa: SLF001
    r.render(d)
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    ev_spot = float(r._imaging.auto.ev.numpy()[0, 0])  # noqa: SLF001
    assert ev_spot > ev_avg + 0.5, f"locked spot metering did not re-meter: avg={ev_avg}, spot={ev_spot}"


def test_locked_auto_exposure_empty_frame0_does_not_permanently_lock() -> None:
  """A pitch-black Frame 0 (`valid == 2`) stays unlocked so Frame 1 meters cleanly."""
  _, _, d, scene = _build_mj(2, "cpu")
  pw = rw.PerWorld(light=["active"])
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb"),
    **{
      "gi.enabled": False,
      "environment.enabled": False,
      "lighting.fill": 0.0,
      "aa.mode": "none",
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
      "performance.traversal": "software",
    },
  )
  with rw.Renderer(scene, nworld=2, cameras=["main"], resolution=(32, 24), settings=cfg, per_world=pw) as r:
    la = r.per_world["light.active"].numpy().copy()
    la[1, :] = False
    r.per_world["light.active"].assign(la)
    r.render(d)
    assert r._imaging is not None and r._imaging.auto is not None  # noqa: SLF001
    valid = r._imaging.auto.valid.numpy()  # noqa: SLF001
    assert int(valid[0, 0]) == 1 and int(valid[1, 0]) == 2
    assert not r._exposure_locked  # noqa: SLF001
    # Turning lights back on in world 1 must meter world 1 identically to world 0!
    la[1, :] = True
    r.per_world["light.active"].assign(la)
    r.render(d)
    assert r._exposure_locked  # noqa: SLF001
    rgb = _u8(r.outputs.rgb)
    np.testing.assert_array_equal(rgb[1], rgb[0])


def test_hard_180_camera_cut_resets_temporal_and_exposure() -> None:
  """A 180-deg instantaneous camera flip without `reset_history()` matches a fresh cold render."""
  _, _, d, scene = _build_mj(1, "cpu")
  cam = rw.CameraSpec(fovy=55.0)
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb", "motion"),
    **{
      "gi.enabled": False,
      "aa.mode": "taa",
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
      "performance.traversal": "software",
    },
  )
  q_front = np.array([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)], np.float32)
  q_back = np.array([0.0, math.sin(math.pi / 4), math.cos(math.pi / 4), 0.0], np.float32)
  pose = np.zeros((1, 1, 7), np.float32)
  pose[0, 0, :3] = [0.0, -2.4, 1.1]
  pose[0, 0, 3:] = q_front
  with rw.Renderer(scene, nworld=1, cameras=[cam], resolution=(48, 36), settings=cfg) as r:
    r.camera_pose.assign(pose)
    for _ in range(4):
      r.render(d, seed=7)
    # Hard 180-deg cut without calling reset_history!
    pose[0, 0, :3] = [0.0, 1.0, 1.4]
    pose[0, 0, 3:] = q_back
    r.camera_pose.assign(pose)
    r.render(d, seed=7)
    got = _u8(r.outputs.rgb)[0, 0].copy()
    assert r.outputs.motion is not None
    mv = r.outputs.motion.numpy()[0, 0]
    assert float(np.abs(mv).max()) == 0.0

  _, _, d_gt, sc_gt = _build_mj(1, "cpu")
  with rw.Renderer(sc_gt, nworld=1, cameras=[cam], resolution=(48, 36), settings=cfg) as r_gt:
    r_gt.camera_pose.assign(pose)
    r_gt.render(d_gt, seed=7)
    gt = _u8(r_gt.outputs.rgb)[0, 0].copy()
  mae = float(np.abs(got.astype(np.float32) - gt.astype(np.float32)).mean())
  assert mae < 0.5, f"180-deg camera cut ghosted: MAE={mae:.2f}"


@pytest.mark.slow  # two 4-world GI bakes + relight on CPU (~3.7 s warm / >10 s cold)
def test_partial_world_reset_gi_and_temporal_zero_lag() -> None:
  """Partial world reset with GI K=1 -> Relight refreshes reset world on Frame 0 (zero lag)."""
  _, _, d, scene = _build_mj(4, "cpu")
  pw = rw.PerWorld(material=["base_color"], light=["strength"])
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb", "motion"),
    **{
      "gi.enabled": True,
      "gi.rays": 32,
      "gi.bake_updates": 2,
      "aa.mode": "taa",
      "exposure.mode": "manual",
      "exposure.ev100": 0.0,
      "performance.traversal": "software",
    },
  )
  with rw.Renderer(scene, nworld=4, cameras=["main"], resolution=(32, 24), settings=cfg, per_world=pw) as r:
    for _ in range(3):
      r.render(d, seed=3)
    # Mutate world 0 wall color red -> bright green and reset ONLY world 0!
    bc = r.per_world["material.base_color"].numpy().copy()
    bc[0, :] = [0.08, 0.92, 0.12, 1.0]
    r.per_world["material.base_color"].assign(bc)
    r.reset_worlds([0])
    r.render(d, seed=3)
    got0 = _u8(r.outputs.rgb)[0, 0].copy()
    assert r.debug.gi_volume is not None and r.debug.gi_volume.relight is not None
    hl = r.debug.history_length
    assert hl is not None
    assert int(hl.numpy()[0, 0]) == 1
    assert int(hl.numpy()[1, 0]) == 4

  # Compare against a fresh cold render of the same post-reset state.
  _, _, d_gt, sc_gt = _build_mj(4, "cpu")
  with rw.Renderer(sc_gt, nworld=4, cameras=["main"], resolution=(32, 24), settings=cfg, per_world=pw) as r_gt:
    r_gt.per_world["material.base_color"].assign(bc)
    r_gt.render(d_gt, seed=3)
    gt0 = _u8(r_gt.outputs.rgb)[0, 0].copy()
  mae = float(np.abs(got0.astype(np.float32) - gt0.astype(np.float32)).mean())
  assert mae < 3.0, f"partial world reset had stale GI lag: MAE={mae:.2f}"


def test_static_dr_material_swap_svgf_no_ghosting() -> None:
  """Static material albedo/roughness DR without motion or reset rejects stale SVGF/TAA history."""
  _, _, d, scene = _build_mj(1, "cpu")
  pw = rw.PerWorld(material=["base_color", "specular_roughness"])
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb", "motion"),
    **{
      "gi.enabled": False,
      "post.denoiser": "svgf",
      "aa.mode": "none",
      "exposure.mode": "manual",
      "exposure.ev100": 2.5,
      "performance.traversal": "software",
    },
  )
  with rw.Renderer(scene, nworld=1, cameras=["main"], resolution=(48, 36), settings=cfg, per_world=pw) as r:
    for _ in range(6):
      r.render(d, seed=11)
    # Swap box color from red to blue + roughness from matte to glossy WITHOUT reset_history!
    bc = r.per_world["material.base_color"].numpy().copy()
    rg = r.per_world["material.specular_roughness"].numpy().copy()
    bc[0, :] = [0.05, 0.2, 0.95, 1.0]
    rg[0, :] = 0.1
    r.per_world["material.base_color"].assign(bc)
    r.per_world["material.specular_roughness"].assign(rg)
    r.render(d, seed=11)
    got = _u8(r.outputs.rgb)[0, 0].copy()

  _, _, d_gt, sc_gt = _build_mj(1, "cpu")
  with rw.Renderer(sc_gt, nworld=1, cameras=["main"], resolution=(48, 36), settings=cfg, per_world=pw) as r_gt:
    r_gt.per_world["material.base_color"].assign(bc)
    r_gt.per_world["material.specular_roughness"].assign(rg)
    r_gt.render(d_gt, seed=11)
    gt = _u8(r_gt.outputs.rgb)[0, 0].copy()
  mae = float(np.abs(got.astype(np.float32) - gt.astype(np.float32)).mean())
  assert mae < 1.0, f"static material DR ghosted in SVGF: MAE={mae:.2f}"


def test_reset_worlds_api_input_types_and_mujoco_hook() -> None:
  """`Renderer.reset_worlds` accepts None, Warp bool/int32/int64, NumPy, and int sequences, and
  `mjr.reset_history` forwards cleanly."""
  mjm, m, d, scene = _build_mj(4, "cpu")
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb", "motion"),
    **{"gi.enabled": False, "aa.mode": "taa", "performance.traversal": "software"},
  )
  with rw.Renderer(scene, nworld=4, cameras=["main"], resolution=(16, 16), settings=cfg) as r:
    r.render(d)
    r.render(d)
    hl = r.debug.history_length
    assert hl is not None
    assert hl.numpy().reshape(-1).tolist() == [2, 2, 2, 2]

    # Python list of world IDs
    r.reset_worlds([0, 2])
    r.render(d)
    assert hl.numpy().reshape(-1).tolist() == [1, 3, 1, 3]

    # Warp int32 IDs (zero host sync on CUDA)
    r.reset_worlds(wp.array([1], dtype=wp.int32, device="cpu"))
    r.render(d)
    assert hl.numpy().reshape(-1).tolist() == [2, 1, 2, 4]

    # Warp int64 IDs
    r.reset_worlds(wp.array([3], dtype=wp.int64, device="cpu"))
    r.render(d)
    assert hl.numpy().reshape(-1).tolist() == [3, 2, 3, 1]

    # NumPy bool mask & int array
    r.reset_worlds(np.array([True, False, False, False], dtype=np.bool_))
    r.render(d)
    assert hl.numpy().reshape(-1).tolist() == [1, 3, 4, 2]

    # None resets all
    r.reset_worlds(None)
    r.render(d)
    assert hl.numpy().reshape(-1).tolist() == [1, 1, 1, 1]

    # Validation checks
    with pytest.raises(ValueError, match="reset_worlds"):
      r.reset_worlds([99])
    with pytest.raises(TypeError, match="reset_worlds"):
      r.reset_worlds("bad")  # type: ignore[arg-type]

  # MuJoCo RenderContext reset_history hook
  rc = mjr.create_render_context(mjm, nworld=2, cam_res=(16, 16), render_rgb=True, settings=cfg)
  mjr.reset_history(rc)  # no-op before first render
  with wp.ScopedDevice("cpu"):
    d2 = mjw.make_data(mjm, nworld=2)
    mjw.forward(m, d2)
  mjr.render(m, d2, rc)
  mjr.render(m, d2, rc)
  assert rc.renderer is not None
  mjr.reset_history(rc, [1])
  mjr.render(m, d2, rc)
  rc_hl = rc.renderer.debug.history_length
  assert rc_hl is not None
  assert rc_hl.numpy().reshape(-1).tolist() == [3, 1]
  rc.renderer.close()


def test_gi_dynamic_shared_smooth_sweep_vs_sudden_switch() -> None:
  """`nworld=1` dynamic shared GI stays rock-steady on smooth sun sweeps (high hysteresis 0.93)
  while adapting quickly on sudden light on/off switches via DDGI adaptive hysteresis."""
  _, _, d, scene = _build_mj(1, "cpu")
  pw = rw.PerWorld(light=["strength"], env=["yaw"])
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb", "indirect"),
    **{
      "gi.enabled": True,
      "gi.rays": 256,
      "gi.bake_updates": 2,
      "aa.mode": "none",
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
      "performance.traversal": "software",
    },
  )
  with rw.Renderer(scene, nworld=1, cameras=["main"], resolution=(32, 24), settings=cfg, per_world=pw) as r:
    r.render(d, seed=1)
    # Smooth small yaw sweep: frame-to-frame sRGB jitter should stay tiny (< 1.0 sRGB, no boiling).
    yaw = r.per_world["env.yaw"].numpy().copy()
    prev_rgb = _u8(r.outputs.rgb).astype(np.float32)
    sweep_deltas = []
    for k in range(1, 6):
      yaw[0] = 0.01 * k
      r.per_world["env.yaw"].assign(yaw)
      r.render(d, seed=1)
      cur_rgb = _u8(r.outputs.rgb).astype(np.float32)
      if k >= 3:
        sweep_deltas.append(float(np.abs(cur_rgb - prev_rgb).mean()))
      prev_rgb = cur_rgb
    assert max(sweep_deltas) < 1.0, f"smooth sweep GI boiled: sRGB deltas={sweep_deltas}"

    # Sudden light-off switch: adaptive hysteresis drops indirect irradiance within 3 frames!
    assert r.outputs.indirect is not None
    ind_before_off = float(r.outputs.indirect.numpy().mean())
    ls = r.per_world["light.strength"].numpy().copy()
    ls[0, 0] = 0.0
    r.per_world["light.strength"].assign(ls)
    for _ in range(4):
      r.render(d, seed=1)
    assert r.outputs.indirect is not None
    ind_after_off = float(r.outputs.indirect.numpy().mean())
    assert ind_after_off < 0.70 * ind_before_off, (
      f"adaptive hysteresis did not react to sudden light-off: before={ind_before_off:.4f}, after={ind_after_off:.4f}"
    )


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA required for graph capture")
def test_cuda_graph_capture_with_reset_history_under_locked_auto_exposure() -> None:
  """`r.capture(step_fn)` invoking `r.reset_history(done_mask)` under locked auto-exposure does
  not raise `StaleBinding` and re-meters reset worlds cleanly inside the captured graph."""
  device = "cuda:0"
  _, _, d, scene = _build_mj(4, device)
  pw = rw.PerWorld(light=["strength"])
  cfg = rw.RenderSettings().replace(
    outputs=rw.Outputs.of("rgb"),
    **{
      "gi.enabled": False,
      "aa.mode": "none",
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
    },
  )
  with rw.Renderer(scene, nworld=4, cameras=["main"], resolution=(48, 36), settings=cfg, per_world=pw) as r:
    done = wp.zeros(4, dtype=bool, device=device)
    r.render(d, seed=1)
    r.render(d, seed=1)
    assert r._exposure_locked  # noqa: SLF001

    g = r.capture(lambda: r.reset_history(done), d, seed=1)
    # Brighten world 0 by 10x and reset world 0 inside the captured graph!
    ls = r.per_world["light.strength"].numpy().copy()
    ls[0, 0] *= 10.0
    r.per_world["light.strength"].assign(ls)
    done.assign(np.array([True, False, False, False], dtype=np.bool_))
    g.launch()
    got0 = _u8(r.outputs.rgb)[0, 0].copy()

  _, _, d_gt, sc_gt = _build_mj(4, device)
  with rw.Renderer(sc_gt, nworld=4, cameras=["main"], resolution=(48, 36), settings=cfg, per_world=pw) as r_gt:
    r_gt.per_world["light.strength"].assign(ls)
    r_gt.render(d_gt, seed=1)
    gt0 = _u8(r_gt.outputs.rgb)[0, 0].copy()
  mae = float(np.abs(got0.astype(np.float32) - gt0.astype(np.float32)).mean())
  assert mae < 0.5, f"in-graph locked auto-exposure reset failed: MAE={mae:.2f}"
