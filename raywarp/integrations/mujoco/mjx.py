"""JAX bridge (MJX, MuJoCo Playground): a JAX physics state rendered by a MuJoCo Warp scene, and
the renders as JAX arrays, without host copies.

```python
import raywarp.integrations.mujoco.mjx as rw_mjx

r = rw.Renderer(rw.integrations.mujoco.scene(mjm, m), nworld=n, ...)  # bound to the mjw.Data `d`
rw_mjx.feed(d, mjx_data)  # the poses MJX computed (batched: one row per world)
r.render(d)  # or a captured graph's replay: `d`'s arrays never change
rgb = rw_mjx.to_jax(r.outputs)["rgb"]  # (nworld, ncam, H, W, 4) uint8, a view
```

`feed` copies the pose fields the renderer reads (`binding.DATA_SLOTS`: geom poses, and the light,
camera and flex vertex poses the JAX state has; an `mjx.Data` holds no light or flex vertex poses:
those keep the `mjw.Data`'s, i.e. lights on moving bodies stay where `put_data` put them) into
the `mjw.Data` the renderer is bound to: one device copy per field (JAX arrays are immutable:
every step allocates new ones, so a renderer reading them in place would see new pointers every
frame and no captured graph could replay).
`to_jax` views the requested outputs as JAX arrays. Both cross through DLPack with its stream
exchange (`wp.from_jax` / `wp.to_jax`): Warp's stream waits for the JAX computation producing a
state, JAX's for the render writing an output; nothing synchronises the host. Needs `jax`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import warnings
import weakref
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp.core.pipeline.platform.device import host_copy

if TYPE_CHECKING:
  import jax
  import mujoco
  import mujoco_warp as mjw

  from raywarp.core.outputs.render_outputs import RenderOutputs

# The `mjw.Data` pose fields the renderer reads (`binding.DATA_SLOTS`), and the ones every state
# has.
FIELDS: Final = ("geom_xpos", "geom_xmat", "light_xpos", "light_xdir", "cam_xpos", "cam_xmat", "flexvert_xpos")
REQUIRED: Final = ("geom_xpos", "geom_xmat")


# Cached moving-light check per model id (weakref-finalized: `mjw.Model` is unhashable).
_MOVING_LIGHTS_CACHE: Final[dict[int, bool]] = {}
# Already-warned `(model_id, kind)` pairs per `mjw.Data` id (weakref-finalized).
_WARNED_DATA: Final[dict[int, set[tuple[int, str]]]] = {}


def _as_int_array(value: object) -> np.ndarray[tuple[int, ...], np.dtype[np.int64]]:
  """Reads a MuJoCo / MuJoCo Warp integer attribute as a host int64 array."""
  if isinstance(value, wp.array):
    return np.asarray(host_copy(value), np.int64)
  return np.asarray(value, np.int64)


def _has_moving_lights(model: mujoco.MjModel | mjw.Model) -> bool:
  """Whether `model` has any light attached to a moving body, tracking a target, or non-fixed
  (cached per model instance so steady-state RL steps do zero D2H host copies)."""
  mid = id(model)
  cached = _MOVING_LIGHTS_CACHE.get(mid)
  if cached is not None:
    return cached
  bodyid = getattr(model, "light_bodyid", None)
  if bodyid is not None and bool(np.any(_as_int_array(bodyid) > 0)):
    result = True
  else:
    targetid = getattr(model, "light_targetbodyid", None)
    if targetid is not None and bool(np.any(_as_int_array(targetid) > 0)):
      result = True
    else:
      mode = getattr(model, "light_mode", None)
      result = mode is not None and bool(np.any(_as_int_array(mode) != 0))
  with contextlib.suppress(TypeError):
    weakref.finalize(model, _MOVING_LIGHTS_CACHE.pop, mid, None)
    _MOVING_LIGHTS_CACHE[mid] = result
  return result


def _already_warned(d: object, key: tuple[int, str]) -> bool:
  """Records `key` as warned for `d`; returns True if already warned on an earlier step."""
  did = id(d)
  seen = _WARNED_DATA.get(did)
  if seen is None:
    try:
      weakref.finalize(d, _WARNED_DATA.pop, did, None)
    except TypeError:
      return False
    seen = set()
    _WARNED_DATA[did] = seen
  if key in seen:
    return True
  seen.add(key)
  return False


def _warn_frozen_fields(d: mjw.Data, state: object, model: mujoco.MjModel | mjw.Model | None) -> None:
  """Warns once per `(d, model)` when `d` holds flex deformables or moving/body-attached lights
  whose poses are absent from `state` (so they stay frozen at `mjw.Data`'s initial poses)."""
  model_id = id(model) if model is not None else 0
  flex = getattr(d, "flexvert_xpos", None)
  if flex is not None and flex.size > 0 and getattr(state, "flexvert_xpos", None) is None:
    if not _already_warned(d, (model_id, "flex")):
      warnings.warn(
        "mjx.feed: state has no flexvert_xpos; flex deformable vertices stay frozen at mjw.Data's initial poses",
        UserWarning,
        stacklevel=3,
      )
  lights = getattr(d, "light_xpos", None)
  missing_light = getattr(state, "light_xpos", None) is None or getattr(state, "light_xdir", None) is None
  if lights is not None and lights.size > 0 and missing_light:
    if model is None:
      if not _already_warned(d, (0, "light")):
        warnings.warn(
          "mjx.feed: state has no light_xpos/light_xdir; any body-attached or moving lights stay frozen at "
          "mjw.Data's initial poses (pass model= to suppress for static lights)",
          UserWarning,
          stacklevel=3,
        )
    elif _has_moving_lights(model) and not _already_warned(d, (model_id, "light")):
      warnings.warn(
        "mjx.feed: model has moving/body-attached lights but state has no light_xpos/light_xdir; "
        "those lights stay frozen at mjw.Data's initial poses",
        UserWarning,
        stacklevel=3,
      )


def feed(d: mjw.Data, state: object, *, model: mujoco.MjModel | mjw.Model | None = None) -> None:
  """Copies the pose fields of a JAX state (an `mjx.Data`, batched over worlds or one world: any
  object with those attributes) into `d`, on Warp's stream after JAX's (see the module doc).

  Float64 inputs (`jax_enable_x64`) are cast to float32 on-device. Emits a `UserWarning` when
  `d` has flex deformables or moving/body-attached lights whose poses are absent from `state`.

  Raises:
    ValueError: for a state without geom poses, a non-float field, or a shape mismatch with `d`.
  """
  _warn_frozen_fields(d, state, model)
  casted: list[object] = []
  sync_devices: set[wp.Device] = set()
  for name in FIELDS:
    source: jax.Array | None = getattr(state, name, None)
    if source is None:
      if name in REQUIRED:
        raise ValueError(f"mjx.feed: the state has no {name}")
      continue
    dest: wp.array = getattr(d, name)
    dtype = str(source.dtype)
    if dtype == "float64":
      source = source.astype(np.float32)
      casted.append(source)
      if dest.device.is_cuda:
        sync_devices.add(dest.device)
    elif dtype != "float32":
      raise ValueError(f"mjx.feed: {name} is {source.dtype}, expected float32 (or float64)")
    view = wp.from_jax(source, dtype=dest.dtype)
    batch = tuple(view.shape)
    if batch != tuple(dest.shape) and (dest.shape[0], *batch) != (1, *dest.shape[1:]):
      raise ValueError(f"mjx.feed: {name} is {tuple(source.shape)}, the mjw.Data's {tuple(dest.shape)} {dest.dtype}")
    wp.copy(dest, view.reshape(dest.shape))
  # Keep temporary float32 JAX casts alive until Warp's stream finishes copying them so XLA cannot
  # recycle the temporary buffer mid-copy on CUDA.
  for dev in sync_devices:
    wp.synchronize_stream(wp.get_stream(dev))
  casted.clear()


def to_jax(outputs: RenderOutputs) -> dict[str, jax.Array]:
  """The requested outputs of a render (`Renderer.outputs`) as JAX arrays (views of the
  renderer's buffers, overwritten by its next render: copy what must outlive it)."""
  out: dict[str, jax.Array] = {}
  for field in dataclasses.fields(outputs):
    value = getattr(outputs, field.name)
    if isinstance(value, wp.array):
      out[field.name] = wp.to_jax(value)
  return out
