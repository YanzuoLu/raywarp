"""The Light BVH refit (`lights.bvh.LightBVH.refit`), which a captured frame always enqueues
(`Baked.grid_for`), loads its module before any capture: listed by the first frame's warm-up and
loaded when the tree is built. A driver older than CUDA 12.3 cannot load a module while a stream
captures (CUDA error 900).
"""

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.pipeline import baked, warmup
from raywarp.core.shade.lights import bvh as bvh_lib


def _host_renderer(nlight: int, **settings: object) -> rw.Renderer[None]:
  """Two worlds of a host scene on the CPU: a floor, a box, `nlight` point lights."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  b.add_instance("box", material=grey, size=(0.2, 0.2, 0.2), xform=np.c_[np.eye(3), [0.0, 0.0, 0.2]], path="box")
  for k in range(nlight):
    xform = np.c_[np.eye(3), [0.1 * k, 0.0, 2.0]]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=10.0, radius=0.05, xform=xform))
  base = rw.RenderSettings.fast().replace(**{"performance.traversal": "software", "outputs": rw.Outputs.of("rgb")})
  r = rw.Renderer(
    rw.upload(b.build(), device="cpu"),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 12),
    settings=base.replace(**settings),
  )
  pose = np.array([0.0, -3.0, 1.0, np.sin(np.pi / 4), 0.0, 0.0, np.cos(np.pi / 4)], np.float32)
  r.camera_pose.assign(np.tile(pose, (2, 1, 1)))
  return r


@pytest.mark.parametrize(("nlight", "light_bvh"), [(1, True), (130, "auto")])
def test_light_bvh_refit_loads_nothing_after_the_first_frame(nlight: int, light_bvh: object) -> None:
  """With the Light BVH on (forced on one light, or above `LIGHT_BVH_MIN_LIGHTS`), the first
  frame's warm-up lists its refit kernels and building the tree loads their module: the refit a
  captured frame enqueues loads nothing (a driver before CUDA 12.3 cannot load while capturing)."""
  with _host_renderer(nlight, **{"lighting.light_bvh": light_bvh}) as r:
    ctx = r.context()
    assert baked.uses_light_bvh(ctx)
    kernels = bvh_lib.refit_kernels(ctx.tables.light_pack.lights.dtype)
    assert set(kernels) <= set(warmup.first_frame(ctx, r._backend).default)
    r.render()
    tree = r._baked.light_bvh
    assert tree is not None
    module = kernels[0].module
    loaded = dict(module.execs)
    assert loaded
    tree.refit(ctx.tables.light_pack.lights)
    assert module.execs == loaded
