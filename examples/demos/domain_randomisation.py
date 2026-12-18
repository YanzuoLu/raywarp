"""Domain randomisation: every world its own material colours and roughness, light strength and
colour, camera position and field of view, re-drawn every `every` frames within realistic ranges
(colours half-way from the authored ones to random ones, a white between warm and cool light).
The writes go to per-world tables in place: nothing recompiles, nothing is rebuilt.

  python examples/demos/domain_randomisation.py --worlds 16 --out domain_randomisation.mp4
"""

from __future__ import annotations

import _common
import numpy as np
import warp as wp

import raywarp as rw

PER_WORLD = rw.PerWorld(
  material=["base_color", "specular_roughness", "base_metalness"],
  light=["strength", "color"],
  camera=["fovy"],
)


def randomise(r: rw.Renderer, rng: np.random.Generator, view: _common.View, authored: dict[str, np.ndarray]) -> None:
  """New looks and camera poses in every world, from the `authored` tables."""
  tint = authored["material.base_color"].copy()  # (nworld, nmaterial, 4): RGB tints
  tint[..., :3] = 0.5 * tint[..., :3] + 0.5 * rng.uniform(0.1, 0.9, tint[..., :3].shape)
  r.per_world["material.base_color"].assign(tint)
  rough = authored["material.specular_roughness"]
  r.per_world["material.specular_roughness"].assign(rng.uniform(0.25, 0.8, rough.shape).astype(np.float32))
  metal = authored["material.base_metalness"]
  r.per_world["material.base_metalness"].assign(np.clip(metal + rng.uniform(-0.1, 0.1, metal.shape), 0, 1).astype(np.float32))
  strength = authored["light.strength"]
  r.per_world["light.strength"].assign((strength * rng.uniform(0.6, 1.4, strength.shape)).astype(np.float32))
  warmth = rng.uniform(-1.0, 1.0, (*strength.shape, 1))  # warm (-1) to cool (+1) white
  white = np.concatenate([1 - 0.15 * np.clip(warmth, 0, 1), 1 - 0.05 * np.abs(warmth), 1 - 0.25 * np.clip(-warmth, 0, 1)], -1)
  r.per_world["light.color"].assign(white.astype(np.float32))
  fovy = r.per_world["camera.fovy"]
  fovy.assign((view[2] * rng.uniform(0.85, 1.15, fovy.shape)).astype(np.float32))
  eye, target = np.asarray(view[0]), np.asarray(view[1])
  shake = rng.normal(0.0, 0.03 * np.linalg.norm(eye - target), (r.nworld, 3))
  poses = [_common.look_at(eye + s, target) for s in shake]
  r.camera_pose.assign(np.stack(poses)[:, None, :])


def main(
  device: str = "cuda",
  worlds: int = 16,
  size: str = "1280x720",
  frames: int = 240,
  out: str = "domain_randomisation.mp4",
  scene: str = "franka",
  every: int = 15,
) -> None:
  """Records `worlds` worlds, re-randomised every `every` frames."""
  rng = np.random.default_rng(0)
  with wp.ScopedDevice(device):
    stage = _common.load_scene(scene, worlds)
    resolution, cols = _common.tile(size, worlds)
    r = _common.renderer(stage, worlds, resolution, per_world=PER_WORLD)
    features = r.features
    fields = ("material.base_color", "material.specular_roughness", "material.base_metalness", "light.strength")
    authored = {k: r.per_world[k].numpy().copy() for k in fields}  # the scene's own values
    with _common.record(out, _common.rgb_of(r), cols) as rec:
      for f in range(frames):
        if f % every == 0:
          randomise(r, rng, stage.view, authored)
        stage.step()
        r.render(stage.sim)
        rec.write(_common.rgb_of(r))
    assert r.features is features  # nothing recompiled
    print(f"{out}: {worlds} worlds, {rec.stats}")


if __name__ == "__main__":
  _common.cli(main, __doc__)
