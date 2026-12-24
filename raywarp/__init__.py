"""Batched physically based renderer written in NVIDIA Warp (`import raywarp as rw`).

The public surface is small: these names, three submodules and the adapters.

* Scene: `Scene`, `SceneBuilder`, `Material`, `Light` (host, format-neutral) and the lighting rig
  added to any scene (`Lighting`, `Headlight`: an adapter's `lighting=`, `Scene.with_lighting`);
  `upload` builds the `GpuScene` the kernels read, with `SceneOptions` (texture storage, emissive
  panels, environment sun). Enums, flags, texture references, IES profiles, `read_hdr` and the
  `.rayw` cache: `rw.scene`.
* Rendering: `Renderer` (`render`, `capture` -> `RenderGraph`, `explain`, ...), `RenderSettings`
  (`RenderSettings()`: the one default; `FAST`: the maximum-throughput field set,
  `RenderSettings().replace(rw.FAST)`), `Outputs` (what is written) ->
  `RenderOutputs` (world-major arrays), `CameraSpec`, `PerWorld` (per-world randomisable tables;
  `RayVisibility`: the ray kinds of its "instance.ray_visibility" table),
  `StaleBinding`; `Renderer.warm` prepares a configuration ahead, in the background (every cache
  its first frame reads). Settings
  groups and output specs: `rw.settings`. Per-world texture randomization of the material
  tables: `rw.randomize`.
* Adapters, one import each (they need their extras): `import raywarp.integrations.mujoco` then
  `rw.integrations.mujoco.scene(mjm, m)` (MuJoCo Warp, aliased); `import raywarp.formats.usd` (USD
  stages, `[usd]` extra); `import raywarp.integrations.newton` (Newton models; the drop-ins
  `raywarp.integrations.newton.sensor.SensorCamera`,
  `raywarp.integrations.newton.headless.ViewerRaywarpHeadless`); `raywarp.integrations.isaaclab`
  (Isaac Lab's camera renderer).
"""

import importlib as _importlib
import os as _os
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
  from raywarp import randomize as randomize
  from raywarp import scene as scene
  from raywarp import session as session
  from raywarp import settings as settings
  from raywarp._base.types import RayVisibility as RayVisibility
  from raywarp.core.outputs.render_outputs import RenderOutputs as RenderOutputs
  from raywarp.core.pipeline.gpu_scene.binding import StaleBinding as StaleBinding
  from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec as CameraSpec
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene as GpuScene
  from raywarp.core.pipeline.graph import RenderGraph as RenderGraph
  from raywarp.core.pipeline.renderer import Renderer as Renderer
  from raywarp.core.pipeline.textures.dynamic import DynamicTexture as DynamicTexture
  from raywarp.core.pipeline.textures.dynamic import DynamicTextureBank as DynamicTextureBank
  from raywarp.core.pipeline.upload.build import upload as upload
  from raywarp.core.pipeline.upload.options import MeshLod as MeshLod
  from raywarp.core.pipeline.upload.options import SceneOptions as SceneOptions
  from raywarp.core.pipeline.worlds.sharing import PerWorld as PerWorld
  from raywarp.core.post.decals import make_decal as make_decal
  from raywarp.core.post.grading.lut import load_cube_lut as load_cube_lut
  from raywarp.core.post.grading.lut import lut_preset as lut_preset
  from raywarp.core.sensors.lidar import LidarConfig as LidarConfig
  from raywarp.core.sensors.lidar import LidarPattern as LidarPattern
  from raywarp.core.sensors.lidar import LidarSensor as LidarSensor
  from raywarp.core.sensors.radar import RadarConfig as RadarConfig
  from raywarp.core.sensors.radar import RadarSensor as RadarSensor
  from raywarp.core.sensors.ultrasonic import UltrasonicConfig as UltrasonicConfig
  from raywarp.core.sensors.ultrasonic import UltrasonicSensor as UltrasonicSensor
  from raywarp.scene import Light as Light
  from raywarp.scene import Material as Material
  from raywarp.scene import Medium as Medium
  from raywarp.scene import Scene as Scene
  from raywarp.scene import SceneBuilder as SceneBuilder
  from raywarp.scene.lighting.rig import Headlight as Headlight
  from raywarp.scene.lighting.rig import Lighting as Lighting
  from raywarp.session.oracle import oracle as oracle
  from raywarp.settings import FAST as FAST
  from raywarp.settings import Outputs as Outputs
  from raywarp.settings import RenderSettings as RenderSettings
  from raywarp.settings.render import BALANCED as BALANCED
  from raywarp.settings.render import QUALITY as QUALITY

# Public exports imported lazily on first access (`__getattr__`, PEP 562): `import raywarp`
# and `raywarp --help` stay near-instant without eagerly loading NumPy, Warp, or GPU kernels.
_LAZY: dict[str, tuple[str, str | None]] = {
  "BALANCED": ("raywarp.settings.render", "BALANCED"),
  "CameraSpec": ("raywarp.core.pipeline.gpu_scene.gpu_scene", "CameraSpec"),
  "DynamicTexture": ("raywarp.core.pipeline.textures.dynamic", "DynamicTexture"),
  "DynamicTextureBank": ("raywarp.core.pipeline.textures.dynamic", "DynamicTextureBank"),
  "FAST": ("raywarp.settings", "FAST"),
  "GpuScene": ("raywarp.core.pipeline.gpu_scene.gpu_scene", "GpuScene"),
  "Headlight": ("raywarp.scene.lighting.rig", "Headlight"),
  "LidarConfig": ("raywarp.core.sensors.lidar", "LidarConfig"),
  "LidarPattern": ("raywarp.core.sensors.lidar", "LidarPattern"),
  "LidarSensor": ("raywarp.core.sensors.lidar", "LidarSensor"),
  "Light": ("raywarp.scene", "Light"),
  "Lighting": ("raywarp.scene.lighting.rig", "Lighting"),
  "Material": ("raywarp.scene", "Material"),
  "Medium": ("raywarp.scene", "Medium"),
  "MeshLod": ("raywarp.core.pipeline.upload.options", "MeshLod"),
  "Outputs": ("raywarp.settings", "Outputs"),
  "PerWorld": ("raywarp.core.pipeline.worlds.sharing", "PerWorld"),
  "QUALITY": ("raywarp.settings.render", "QUALITY"),
  "RadarConfig": ("raywarp.core.sensors.radar", "RadarConfig"),
  "RadarSensor": ("raywarp.core.sensors.radar", "RadarSensor"),
  "RayVisibility": ("raywarp._base.types", "RayVisibility"),
  "RenderGraph": ("raywarp.core.pipeline.graph", "RenderGraph"),
  "RenderOutputs": ("raywarp.core.outputs.render_outputs", "RenderOutputs"),
  "RenderSettings": ("raywarp.settings", "RenderSettings"),
  "Renderer": ("raywarp.core.pipeline.renderer", "Renderer"),
  "Scene": ("raywarp.scene", "Scene"),
  "SceneBuilder": ("raywarp.scene", "SceneBuilder"),
  "SceneOptions": ("raywarp.core.pipeline.upload.options", "SceneOptions"),
  "StaleBinding": ("raywarp.core.pipeline.gpu_scene.binding", "StaleBinding"),
  "UltrasonicConfig": ("raywarp.core.sensors.ultrasonic", "UltrasonicConfig"),
  "UltrasonicSensor": ("raywarp.core.sensors.ultrasonic", "UltrasonicSensor"),
  "load_cube_lut": ("raywarp.core.post.grading.lut", "load_cube_lut"),
  "lut_preset": ("raywarp.core.post.grading.lut", "lut_preset"),
  "make_decal": ("raywarp.core.post.decals", "make_decal"),
  "oracle": ("raywarp.session.oracle", "oracle"),
  "randomize": ("raywarp.randomize", None),
  "scene": ("raywarp.scene", None),
  "session": ("raywarp.session", None),
  "settings": ("raywarp.settings", None),
  "upload": ("raywarp.core.pipeline.upload.build", "upload"),
}

# Names transparently routed to the Warp-free session client when `RAYWARP_SESSION` is set.
_SESSION_HOOKS: dict[str, str] = {
  "CameraSpec": "SessionCameraSpec",
  "Renderer": "session_renderer",
  "upload": "session_upload",
}


def __getattr__(name: str) -> object:
  """The lazily imported names of `_LAZY` (module attribute access, PEP 562)."""
  if name in _SESSION_HOOKS and _os.environ.get("RAYWARP_SESSION", "").strip():
    client_mod = _importlib.import_module("raywarp.session.client")
    return getattr(client_mod, _SESSION_HOOKS[name])
  found = _LAZY.get(name)
  if found is None:
    raise AttributeError(f"module 'raywarp' has no attribute {name!r}")
  module = _importlib.import_module(found[0])
  value = module if found[1] is None else getattr(module, found[1])
  globals()[name] = value
  return value


def __dir__() -> list[str]:
  """The module's names with the lazily imported ones (`dir(rw)`, completion; PEP 562)."""
  return sorted({*globals(), *_LAZY})


# A kernel image named by `RAYWARP_KERNEL_IMAGE` is deployed as raywarp is imported, before any Warp
# module can load or Warp initializes CUDA (`raywarp.core.build.kernel_cache.deploy`).
if _os.environ.get("RAYWARP_KERNEL_IMAGE"):
  _importlib.import_module("raywarp.core")
