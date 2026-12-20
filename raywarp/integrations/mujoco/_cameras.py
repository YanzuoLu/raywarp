"""MuJoCo camera extraction (`CameraSpec` entries in `mjm` camera-id order)."""

from __future__ import annotations

import mujoco

from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec


def mjm_cameras(mjm: mujoco.MjModel) -> dict[str, CameraSpec]:
  """The model's cameras in id order, each mounted on itself (`camera.pos` / `camera.rot` from `d`).

  An unnamed camera i is "camera<i>", suffixed with "#" until no other camera has that name:
  one entry per camera, so `GpuScene.camera_names[i]` is camera i.
  """
  names = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_CAMERA, i) or "" for i in range(mjm.ncam)]
  taken = set(names)
  cams: dict[str, CameraSpec] = {}
  for i in range(mjm.ncam):
    name = names[i]
    if not name:
      name = f"camera{i}"
      while name in taken:
        name += "#"
      taken.add(name)
    ortho = int(mjm.cam_projection[i]) == int(mujoco.mjtProjection.mjPROJ_ORTHOGRAPHIC)
    fx, fy, cx, cy = (float(v) for v in mjm.cam_intrinsic[i])
    sw, sh = (float(v) for v in mjm.cam_sensorsize[i])
    cams[name] = CameraSpec(
      fovy=float(mjm.cam_fovy[i]),
      intrinsics=(fx, fy, cx, cy),
      sensor_size=(sw, sh),
      projection="orthographic" if ortho else "perspective",
      mount=name,
    )
  return cams
