"""MuJoCo / MuJoCo Warp adapter: `scene(mjm, m)` -> GpuScene rendering `mjw.Data` poses, and MuJoCo
Warp's renderer API on raywarp (`create_render_context`, `render`, `get_rgb`, `get_depth`,
`get_segmentation`: the one-import switch, `render_context.py`; `bind_outputs` / `capture` for
the policy path)."""

from __future__ import annotations

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
  from raywarp.integrations.mujoco.binding import MjwBinding as MjwBinding
  from raywarp.integrations.mujoco.build import Options as Options
  from raywarp.integrations.mujoco.build import scene as scene
  from raywarp.integrations.mujoco.cpu import CpuMujocoRenderer as CpuMujocoRenderer
  from raywarp.integrations.mujoco.cpu import feed_mjdata as feed_mjdata
  from raywarp.integrations.mujoco.cpu import patch_dm_control as patch_dm_control
  from raywarp.integrations.mujoco.cpu import patch_robosuite as patch_robosuite
  from raywarp.integrations.mujoco.from_usd import MjwUsdBinding as MjwUsdBinding
  from raywarp.integrations.mujoco.from_usd import UsdBridge as UsdBridge
  from raywarp.integrations.mujoco.from_usd import from_usd as from_usd
  from raywarp.integrations.mujoco.from_usd import load_usd as load_usd
  from raywarp.integrations.mujoco.from_usd import usd_binding as usd_binding
  from raywarp.integrations.mujoco.lights import add_lights as add_lights
  from raywarp.integrations.mujoco.render_context import RenderContext as RenderContext
  from raywarp.integrations.mujoco.render_context import bind_outputs as bind_outputs
  from raywarp.integrations.mujoco.render_context import capture as capture
  from raywarp.integrations.mujoco.render_context import context_renderer as context_renderer
  from raywarp.integrations.mujoco.render_context import create_render_context as create_render_context
  from raywarp.integrations.mujoco.render_context import get_depth as get_depth
  from raywarp.integrations.mujoco.render_context import get_rgb as get_rgb
  from raywarp.integrations.mujoco.render_context import get_segmentation as get_segmentation
  from raywarp.integrations.mujoco.render_context import render as render
  from raywarp.integrations.mujoco.render_context import reset_history as reset_history

# Lazily exported so `import raywarp.integrations.mujoco` does not eagerly load `mujoco_warp`,
# `Renderer`, or `from_usd`.
_LAZY: dict[str, tuple[str, str]] = {
  "CpuMujocoRenderer": ("raywarp.integrations.mujoco.cpu", "CpuMujocoRenderer"),
  "MjwBinding": ("raywarp.integrations.mujoco.binding", "MjwBinding"),
  "MjwUsdBinding": ("raywarp.integrations.mujoco.from_usd", "MjwUsdBinding"),
  "Options": ("raywarp.integrations.mujoco.build", "Options"),
  "RenderContext": ("raywarp.integrations.mujoco.render_context", "RenderContext"),
  "UsdBridge": ("raywarp.integrations.mujoco.from_usd", "UsdBridge"),
  "add_lights": ("raywarp.integrations.mujoco.lights", "add_lights"),
  "bind_outputs": ("raywarp.integrations.mujoco.render_context", "bind_outputs"),
  "capture": ("raywarp.integrations.mujoco.render_context", "capture"),
  "context_renderer": ("raywarp.integrations.mujoco.render_context", "context_renderer"),
  "create_render_context": ("raywarp.integrations.mujoco.render_context", "create_render_context"),
  "feed_mjdata": ("raywarp.integrations.mujoco.cpu", "feed_mjdata"),
  "from_usd": ("raywarp.integrations.mujoco.from_usd", "from_usd"),
  "get_depth": ("raywarp.integrations.mujoco.render_context", "get_depth"),
  "get_rgb": ("raywarp.integrations.mujoco.render_context", "get_rgb"),
  "get_segmentation": ("raywarp.integrations.mujoco.render_context", "get_segmentation"),
  "load_usd": ("raywarp.integrations.mujoco.from_usd", "load_usd"),
  "patch_dm_control": ("raywarp.integrations.mujoco.cpu", "patch_dm_control"),
  "patch_robosuite": ("raywarp.integrations.mujoco.cpu", "patch_robosuite"),
  "render": ("raywarp.integrations.mujoco.render_context", "render"),
  "reset_history": ("raywarp.integrations.mujoco.render_context", "reset_history"),
  "scene": ("raywarp.integrations.mujoco.build", "scene"),
  "usd_binding": ("raywarp.integrations.mujoco.from_usd", "usd_binding"),
}


def __getattr__(name: str) -> object:
  """Lazily imports MuJoCo adapter symbols on first access (PEP 562)."""
  found = _LAZY.get(name)
  if found is None:
    raise AttributeError(f"module 'raywarp.integrations.mujoco' has no attribute {name!r}")
  module = _importlib.import_module(found[0])
  value = getattr(module, found[1])
  globals()[name] = value
  return value


def __dir__() -> list[str]:
  """Module names including lazily exported MuJoCo adapter symbols (PEP 562)."""
  return sorted({*globals(), *_LAZY})
