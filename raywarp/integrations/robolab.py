"""Zero-dependency RoboLab / Isaac Lab config helpers for swapping camera renderers to Raywarp."""

from __future__ import annotations

import copy
import dataclasses
import functools
from collections.abc import Callable, Mapping
from typing import cast

from raywarp.scene.lighting.rig import Lighting
from raywarp.settings import FAST

_ATTR = "renderer_cfg"
_SKIP = (int, float, str, bytes, bool, bytearray, type)
_MAX_DEPTH = 6


def _has_attr(obj: object) -> bool:
  """Whether `obj` (class or instance) exposes a `renderer_cfg` field or attribute."""
  return hasattr(obj, _ATTR) or (dataclasses.is_dataclass(obj) and any(f.name == _ATTR for f in dataclasses.fields(obj)))


def _make_cfg(
  settings: Mapping[str, object] | None, lighting: Lighting | None, fast: bool, use_cuda_graph: bool
) -> object:
  """Lazily builds `RaywarpRendererCfg` without importing Isaac Lab at module import time."""
  from raywarp.integrations.isaaclab.cfg import RaywarpRendererCfg  # noqa: PLC0415  # lazy Isaac Lab import

  merged: dict[str, object] = dict(FAST) if fast else {}
  if settings is not None:
    merged.update(settings)
  return RaywarpRendererCfg(settings=merged, lighting=lighting, use_cuda_graph=use_cuda_graph)


def _patch(
  obj: object, make: Callable[[], object], depth: int, src_cls: type | None = None, _seen: set[int] | None = None
) -> None:
  """Sets `renderer_cfg` on `obj` or its camera children (including `dict`/`list`/`tuple`
  containers) up to `depth` object nesting levels."""
  if _seen is None:
    _seen = set()
  oid = id(obj)
  if oid in _seen:
    return
  _seen.add(oid)
  if not isinstance(obj, type) and _has_attr(obj):
    object.__setattr__(obj, _ATTR, make())
    return
  if isinstance(obj, dict):
    for val in obj.values():
      if val is not None and not isinstance(val, _SKIP) and not callable(val):
        _patch(val, make, depth, None, _seen)
    return
  if isinstance(obj, list | tuple):
    for val in obj:
      if val is not None and not isinstance(val, _SKIP) and not callable(val):
        _patch(val, make, depth, None, _seen)
    return
  if depth <= 0:
    return
  names = [f.name for f in dataclasses.fields(obj)] if dataclasses.is_dataclass(obj) and not isinstance(obj, type) else []
  if hasattr(obj, "__dict__"):
    names.extend(k for k in vars(obj) if not k.startswith("_") and k not in names)
  for name in names:
    val = getattr(obj, name, None)
    if val is None or isinstance(val, _SKIP) or callable(val):
      continue
    if src_cls is not None and val is getattr(src_cls, name, None):
      val = copy.deepcopy(val)
      object.__setattr__(obj, name, val)
    _patch(val, make, depth - 1, None, _seen)


def with_raywarp[T](
  cfg_or_cls: T, *, settings: Mapping[str, object] | None = None, lighting: Lighting | None = None,
  fast: bool = False, use_cuda_graph: bool = True,
) -> T:
  """Clones a RoboLab/Isaac Lab camera, robot, or scene config (class or instance) with Raywarp."""
  make = functools.partial(_make_cfg, settings, lighting, fast, use_cuda_graph)
  if isinstance(cfg_or_cls, type):
    cls = cfg_or_cls
    ns: dict[str, object] = {"__module__": cls.__module__}
    if _has_attr(cls):
      ns[_ATTR] = make()
    else:
      for k, v in vars(cls).items():
        if not k.startswith("_") and v is not None and not isinstance(v, _SKIP) and not callable(v):
          cloned_v = copy.deepcopy(v)
          _patch(cloned_v, make, _MAX_DEPTH)
          ns[k] = cloned_v

    def _init(self: object, *args: object, **kwargs: object) -> None:
      cls.__init__(self, *args, **kwargs)
      _patch(self, make, _MAX_DEPTH, cls)

    ns["__init__"] = _init
    return cast(T, type(f"{cls.__name__}Raywarp", (cls,), ns))
  cloned = copy.deepcopy(cfg_or_cls)
  _patch(cloned, make, _MAX_DEPTH)
  return cloned


def patch_env_cfg[T](
  env_cfg: T, *, settings: Mapping[str, object] | None = None, lighting: Lighting | None = None,
  fast: bool = False, use_cuda_graph: bool = True,
) -> T:
  """Patches every top-level and nested robot camera in `env_cfg.scene` to use Raywarp in place."""
  scene = getattr(env_cfg, "scene", None)
  if scene is None:
    raise AttributeError("env_cfg has no 'scene' attribute")
  _patch(scene, functools.partial(_make_cfg, settings, lighting, fast, use_cuda_graph), _MAX_DEPTH)
  return env_cfg
