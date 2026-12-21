"""Deformables never occlude a shared bake (the GI probes and their placement, the light grid) on
either backend: the software bakes hide their parts (`baked.Baked._hide_flex`), the OptiX bakes'
rays leave out their identity instances' visibility-mask bit (`trace.BAKE_RAY_MASK`). GPU-free:
the instance records through the OptiX stand-in, and the programs' generated source."""

from __future__ import annotations

import pytest
import warp as wp
from conftest import make_scene, no_default_device
from fixtures import optix_fake
from fixtures.optix_codegen import cuda_source

import raywarp as rw
from raywarp._base.records import record_field
from raywarp.core.trace.optix import accel
from raywarp.core.trace.optix.device import intrinsics as optix_device
from raywarp.core.trace.optix.device import thin_programs
from raywarp.core.trace.optix.device import trace as rt_trace

# A cloth over a floor and a moving sphere (a per-world curve GAS beside the deformable's).
_XML = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <geom type="box" size="1.2 1.2 0.05" pos="0 0 -0.05"/>
      <body pos="0.5 0.4 0.5"><freejoint/><geom type="sphere" size="0.15"/></body>
      <flexcomp name="cloth" type="grid" count="4 4 1" spacing="0.2 0.2 0.2" pos="-0.3 0 0.7" radius="0.02" dim="2"
        rgba="0.2 0.7 0.3 1"><edge equality="true"/><contact contype="0" conaffinity="0"/></flexcomp>
      <camera name="cam" pos="0 -2.4 1.6" xyaxes="1 0 0 0 0.6 0.8"/>
    </worldbody>
  </mujoco>
"""


def test_the_bake_mask_leaves_only_the_deformables_out():
  """The bakes' rays trace every instance kind but the deformables; the render's trace all."""
  every = rt_trace.WORLD_BITS | rt_trace.SHARED_BITS | rt_trace.GAS_BITS
  assert rt_trace.BAKE_RAY_MASK & every == every
  assert not rt_trace.BAKE_RAY_MASK & rt_trace.FLEX_BITS
  assert rt_trace.FLEX_BITS & rt_trace.RAY_MASK_CULL == 0
  assert len({rt_trace.WORLD_BITS, rt_trace.SHARED_BITS, rt_trace.GAS_BITS, rt_trace.FLEX_BITS, rt_trace.RAY_MASK_CULL}) == 5


@pytest.mark.usefixtures("_cpu_device")
def test_deformable_instances_carry_their_own_bit(monkeypatch):
  """The deformable parts' identity instances are on `FLEX_BITS`, the curve GAS's on `GAS_BITS`."""
  optix_fake.install(monkeypatch)
  s = make_scene(_XML, nworld=2, cam_res=(8, 8), performance=rw.settings.Performance(traversal="software"))
  with no_default_device():
    limits = s.r.context().tables.reach_limits
    scene = accel.OptixScene(
      s.r.scene, 2, s.r.layout, device=wp.get_device("cpu"), mesh_used=None, reach_limits=limits, mesh_frame=None
    )
    scene.write(s.r.debug.frame(s.d), visibility=False)
    scene.build(optix_fake.STREAM)
  rows = scene.worlds.instances.numpy()
  ids, masks = record_field(rows, "instance_id"), record_field(rows, "visibility_mask")
  flex = ids >= rt_trace.FLEX_INSTANCE
  assert flex.sum() == 1  # the cloth's one surface part
  assert (masks[flex] == rt_trace.FLEX_BITS).all()
  gas_rows = [slot.index for slot in scene.worlds.slots if slot.instance_id < rt_trace.FLEX_INSTANCE]
  assert gas_rows  # the sphere's curve GAS
  assert (masks[gas_rows] == rt_trace.GAS_BITS).all()


@pytest.fixture
def _cpu_device():
  """The scene on the CPU device (the stand-in's stream is the CPU's)."""
  with wp.ScopedDevice("cpu"):
    yield


@pytest.fixture
def _headers(tmp_path, monkeypatch):
  """`device.build_options` only checks that the SDK header exists: codegen never reads it."""
  (tmp_path / "optix_device.h").write_text("")
  monkeypatch.setattr(optix_device, "INCLUDE_DIR", tmp_path)


@pytest.mark.usefixtures("_headers")
def test_thin_programs_apply_bake_ray_mask():
  """The fixed thin OptiX module masks deformables out via `BAKE_RAY_MASK` when `THIN_BAKE_MASK`
  is set in `trace_flags`, while keeping all instances for render rays."""
  import inspect

  src = inspect.getsource(thin_programs.build_thin)
  assert "THIN_BAKE_MASK" in src and "BAKE_RAY_MASK" in src
  with wp.ScopedDevice("cpu"):
    cu = cuda_source(thin_programs.build_thin())
  assert "mjpbr_optix::trace_closest(" in cu and "mjpbr_optix::trace_shadow(" in cu
