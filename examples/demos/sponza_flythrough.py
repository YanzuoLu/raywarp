"""Big-scene fly-through: Intel's New Sponza (CC BY 4.0, the `sponza` benchmark scene), the camera
gliding 5 m forward from the scene's view down the courtyard, swaying and looking around (other
scenes: along their bounds' long axis), in daylight: Intel's sun and sky, without the scene's
10,000 floating candles. Quality settings: 2 x 2 samples per pixel, soft shadows, probe GI,
glossy reflections, exposure following the camera.

  python examples/demos/sponza_flythrough.py --worlds 1 --size 1280x720 --out sponza_flythrough.mp4
"""

from __future__ import annotations

import math

import _common
import numpy as np
import warp as wp

import raywarp as rw
from raywarp.viewer.camera import bounds

# The camera glides from the shaded nave into the sunlit courtyard: exposure follows it.
# Half a stop under the metered mean keeps the sunlit stone.
QUALITY = {
  "aa.spp": 2,
  "shadows.samples": 2,
  "shadows.max_casters": 16,
  "exposure.adaptation": "continuous",
  "exposure.compensation": -0.5,
}


def path(lo: np.ndarray, hi: np.ndarray, t: float) -> tuple[np.ndarray, np.ndarray]:
  """(eye, target) at `t` in [0, 1]: along the bounds' longer horizontal axis at a quarter of its
  height, looking ahead and swaying left and right."""
  axis = 0 if hi[0] - lo[0] >= hi[1] - lo[1] else 1
  side = 1 - axis
  centre = (lo + hi) / 2
  eye = centre.copy()
  eye[axis] = lo[axis] + (0.15 + 0.7 * t) * (hi[axis] - lo[axis])
  eye[side] += 0.15 * (hi[side] - lo[side]) * math.sin(2 * math.pi * t)
  eye[2] = lo[2] + 0.22 * (hi[2] - lo[2])
  ahead = np.zeros(3)
  ahead[axis] = math.cos(0.5 * math.sin(3 * math.pi * t))
  ahead[side] = math.sin(0.5 * math.sin(3 * math.pi * t))
  ahead[2] = 0.15 + 0.1 * math.sin(2 * math.pi * t)
  return eye, eye + ahead


def glide(view: _common.View, t: float) -> tuple[np.ndarray, np.ndarray]:
  """(eye, target) at `t` in [0, 1]: from `view`'s eye 5 m forward along its horizontal heading,
  0.4 m of side sway, the heading turning +-12 degrees, the view's pitch kept."""
  eye0, target0 = np.asarray(view[0], float), np.asarray(view[1], float)
  ahead = target0 - eye0
  heading = np.array([ahead[0], ahead[1], 0.0]) / math.hypot(ahead[0], ahead[1])
  side = np.array([-heading[1], heading[0], 0.0])
  s = 0.5 - 0.5 * math.cos(math.pi * t)  # eased start and stop
  eye = eye0 + heading * 5.0 * s + side * 0.4 * math.sin(2 * math.pi * t)
  yaw = math.radians(12.0) * math.sin(2 * math.pi * t + 0.6)
  look = heading * math.cos(yaw) + side * math.sin(yaw)
  pitch = ahead[2] / math.hypot(ahead[0], ahead[1])
  return eye, eye + look + np.array([0.0, 0.0, pitch])


def without(host: rw.Scene, prefix: str) -> rw.Scene:
  """`host` without the instances and lights whose USD path starts with `prefix` (the benchmark
  Sponza's 10,000 floating candles read as white streaks in daylight)."""
  a = dict(host.arrays())

  def paths(table: str) -> list[str]:
    blob, off = bytes(a[f"{table}.paths.blob"]), np.asarray(a[f"{table}.paths.offsets"])
    return [blob[off[i] : off[i + 1]].decode() for i in range(len(off) - 1)]

  prims = paths("instances")
  hidden = np.array([prims[k].startswith(prefix) if k >= 0 else False for k in a["instances.prim"]])
  a["instances.flags"] = np.where(hidden, 0, a["instances.flags"]).astype(a["instances.flags"].dtype)
  keep = np.array([not q.startswith(prefix) for q in paths("lights")])
  n = len(keep)
  for k in [k for k in a if k.startswith("lights.") and not k.endswith((".blob", ".offsets"))]:
    if len(a[k]) == n:
      a[k] = np.ascontiguousarray(np.asarray(a[k])[keep])
  for name in ("paths", "ies"):
    blob, off = np.asarray(a[f"lights.{name}.blob"]), np.asarray(a[f"lights.{name}.offsets"])
    parts = [blob[off[i] : off[i + 1]] for i in np.flatnonzero(keep)]
    a[f"lights.{name}.blob"] = np.concatenate(parts) if parts else blob[:0]
    a[f"lights.{name}.offsets"] = np.concatenate([[0], np.cumsum([len(x) for x in parts])]).astype(off.dtype)
  return rw.Scene.from_arrays(a, meta=getattr(host, "meta", None))


def main(
  device: str = "cuda",
  worlds: int = 1,
  size: str = "1280x720",
  frames: int = 240,
  out: str = "sponza_flythrough.mp4",
  scene: str = "sponza",
) -> None:
  """Records the fly-through (every world on the same path, shifted in time)."""
  file, view = _common.scene_path(scene)
  host = _common.host_scene(file)
  if scene == "sponza":  # daylight: Intel's sun and sky, without the candles
    host = without(host, "/Candles")
    host = without(host, "/PointLightInstances")
  box = bounds(host)
  if box is None:
    raise ValueError(f"{scene}: an empty scene")
  with wp.ScopedDevice(device):
    gpu = rw.upload(host)
    resolution, cols = _common.tile(size, worlds)
    r = rw.Renderer(
      gpu,
      nworld=worlds,
      cameras=[rw.CameraSpec(fovy=65.0)],
      resolution=resolution,
      settings=rw.RenderSettings().replace(QUALITY),
    )
    with _common.record(out, _common.rgb_of(r), cols) as rec:
      for f in range(frames):
        ts = [(f / frames + w / worlds) % 1.0 for w in range(worlds)]
        poses = [_common.look_at(*(glide(view, t) if view else path(box[0], box[1], t))) for t in ts]
        r.camera_pose.assign(np.stack(poses)[:, None, :])
        r.render()
        rec.write(_common.rgb_of(r))
    print(f"{out}: {rec.stats}")


if __name__ == "__main__":
  _common.cli(main, __doc__)
