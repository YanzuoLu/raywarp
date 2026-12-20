"""raywarp.integrations.mujoco.mjx: a JAX state rendered by a MuJoCo Warp scene, the outputs as JAX
arrays."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

jax = pytest.importorskip("jax")

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.integrations.mujoco import mjx

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="3 3 0.1"/>
    <body pos="0 0 0.5"><freejoint/><geom type="sphere" size="0.3"/></body>
  </worldbody>
</mujoco>
"""


class _State:
  """An MJX-like batched state: JAX arrays of the pose fields."""

  def __init__(self, d: mjw.Data) -> None:
    self.geom_xpos = jax.numpy.asarray(d.geom_xpos.numpy())
    self.geom_xmat = jax.numpy.asarray(d.geom_xmat.numpy())  # (nworld, ngeom, 3, 3)


def test_a_jax_state_renders_and_the_outputs_are_jax_views():
  """The sphere moved in a JAX state (world 1 only) shows in world 1's depth; the outputs come
  back as JAX arrays of the renderer's buffers; the renderer keeps reading the same arrays."""
  mjm = mujoco.MjModel.from_xml_string(XML)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m, d = mjw.put_model(mjm), mjw.put_data(mjm, mjd, nworld=2)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth", "rgb"))
  r = rw.Renderer(
    rw.integrations.mujoco.scene(mjm, m), nworld=2, cameras=[rw.CameraSpec(fovy=20.0)], resolution=(9, 9), settings=settings
  )
  r.camera_pose.assign(np.tile(np.array([0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0], np.float32), (2, 1, 1)))
  state = _State(d)
  state.geom_xpos = state.geom_xpos.at[1, 1, 2].set(1.5)  # world 1's sphere rises by 1 m
  pointer = d.geom_xpos.ptr
  mjx.feed(d, state)
  assert d.geom_xpos.ptr == pointer
  r.render(d)
  out = mjx.to_jax(r.outputs)
  assert set(out) == {"depth", "rgb"}
  depth = np.asarray(out["depth"]).reshape(2, 9, 9)
  np.testing.assert_allclose(depth[:, 4, 4], [3.0 - 0.8, 3.0 - 1.8], atol=1e-3)
  assert out["rgb"].dtype == jax.numpy.uint8


def test_a_state_without_geom_poses_or_of_another_size_raises():
  mjm = mujoco.MjModel.from_xml_string(XML)
  d = mjw.make_data(mjm, nworld=2)
  with pytest.raises(ValueError, match="no geom_xpos"):
    mjx.feed(d, object())
  state = _State(d)
  state.geom_xpos = state.geom_xpos[:1]
  with pytest.raises(ValueError, match="geom_xpos is"):
    mjx.feed(d, state)
  assert isinstance(d.geom_xpos, wp.array)


def test_float64_inputs_are_cast_to_float32():
  """`jax_enable_x64` float64 arrays are cast on-device to float32 instead of raising."""
  mjm = mujoco.MjModel.from_xml_string(XML)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  with wp.ScopedDevice("cpu"):
    d = mjw.put_data(mjm, mjd, nworld=2)
  state = _State(d)
  with jax.experimental.enable_x64(True):
    state.geom_xpos = jax.numpy.asarray(d.geom_xpos.numpy(), dtype=jax.numpy.float64)
    state.geom_xmat = jax.numpy.asarray(d.geom_xmat.numpy(), dtype=jax.numpy.float64)
    assert str(state.geom_xpos.dtype) == "float64"
    mjx.feed(d, state, model=mjm)
  np.testing.assert_allclose(d.geom_xpos.numpy(), np.asarray(state.geom_xpos), atol=1e-6)


def test_frozen_moving_lights_and_flex_emit_warnings():
  """Missing `light_xpos`/`light_xdir` with body-attached lights and missing `flexvert_xpos` with
  flex deformables warn explicitly instead of silently freezing."""
  import warnings

  moving_xml = """
  <mujoco>
    <worldbody>
      <body pos="0 0 1">
        <freejoint/>
        <light pos="0 0 0" dir="0 0 -1"/>
        <geom type="sphere" size="0.2"/>
      </body>
      <flexcomp name="cloth" type="grid" count="3 3 1" spacing="0.1 0.1 0.1" pos="0 0 0.5" radius="0.01" dim="2">
        <edge equality="true"/>
      </flexcomp>
    </worldbody>
  </mujoco>
  """
  mjm = mujoco.MjModel.from_xml_string(moving_xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  with wp.ScopedDevice("cpu"):
    d = mjw.put_data(mjm, mjd, nworld=1)
  state = _State(d)
  with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter("always")
    mjx.feed(d, state, model=mjm)
  msgs = [str(w.message) for w in caught]
  assert any("flexvert_xpos" in msg for msg in msgs), msgs
  assert any("light_xpos" in msg for msg in msgs), msgs

  # Static worldbody light with `model=` does NOT emit a light warning.
  static_mjm = mujoco.MjModel.from_xml_string(XML)
  static_mjd = mujoco.MjData(static_mjm)
  mujoco.mj_forward(static_mjm, static_mjd)
  with wp.ScopedDevice("cpu"):
    static_d = mjw.put_data(static_mjm, static_mjd, nworld=1)
  with warnings.catch_warnings(record=True) as static_caught:
    warnings.simplefilter("always")
    mjx.feed(static_d, _State(static_d), model=static_mjm)
  assert not static_caught, [str(w.message) for w in static_caught]
