"""CPU MuJoCo drop-in renderer and `robosuite` / `dm_control` patch helpers."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final, Protocol, Self, cast, final

import numpy as np
import warp as wp

from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.renderer import Renderer
from raywarp.settings import ColorOutput, DepthOutput, Outputs, RenderSettings

if TYPE_CHECKING:
  import mujoco
  import mujoco_warp as mjw

type ImageU8 = np.ndarray[tuple[int, ...], np.dtype[np.uint8]]
type ImageF32 = np.ndarray[tuple[int, ...], np.dtype[np.float32]]

# Fields actually consumed by `binding.DATA_SLOTS` (plus `xpos`/`xmat` for USD bindings).
FIELDS: Final = ("geom_xpos", "geom_xmat", "cam_xpos", "cam_xmat", "light_xpos", "light_xdir", "flexvert_xpos")
REQUIRED: Final = ("geom_xpos", "geom_xmat")


class _Sim(Protocol):
  """Duck type for `robosuite` `MjSim` and `dm_control` `Physics` objects."""

  model: object
  data: object
  render: object
  _raywarp_renderers: dict[tuple[int, int], CpuMujocoRenderer]


def _unwrap_mj(obj: object, attr: str) -> object:
  """Unwraps a `dm_control` (`.ptr`) or `robosuite` (`._model`/`._data`) MuJoCo handle."""
  return getattr(obj, "ptr", getattr(obj, attr, obj))


def _move_to_device(obj: object, dev: wp.Device) -> None:
  """Moves any Warp array fields of dataclass `obj` (recursively) onto `dev` without changing
  Warp's process-wide default device."""
  if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
    return
  for field in dataclasses.fields(obj):
    val = getattr(obj, field.name, None)
    if isinstance(val, wp.array):
      if val.device != dev:
        setattr(obj, field.name, val.to(dev))
    elif isinstance(val, tuple):
      moved = tuple(v.to(dev) if isinstance(v, wp.array) and v.device != dev else v for v in val)
      if any(a is not b for a, b in zip(moved, val, strict=True)):
        setattr(obj, field.name, moved)
    elif dataclasses.is_dataclass(val) and not isinstance(val, type):
      _move_to_device(val, dev)


def _target_shape(dest: object) -> tuple[int, ...] | None:
  """Target array shape for a non-empty Warp or NumPy field of `target_data`, else None."""
  if isinstance(dest, wp.array) and dest.size > 0:
    elem = tuple(int(d) for d in getattr(dest.dtype, "_shape_", ()))
    return (*tuple(int(d) for d in dest.shape), *elem)
  if isinstance(dest, np.ndarray) and dest.size > 0:
    return tuple(int(d) for d in dest.shape)
  return None


def feed_mjdata(target_data: object, mj_data_or_list: object, *, fields: Sequence[str] = FIELDS) -> None:
  """Copies pose fields consumed by `binding.DATA_SLOTS` from one CPU `MjData` (or a sequence of
  `N`) into `target_data`, skipping empty/unused tables (e.g. `flexvert_xpos` when empty)."""
  is_seq = isinstance(mj_data_or_list, Sequence) and not isinstance(mj_data_or_list, str | bytes)
  raw_items = list(mj_data_or_list) if is_seq else [mj_data_or_list]
  if not raw_items:
    raise ValueError("feed_mjdata: mj_data_or_list must not be empty")
  items = [_unwrap_mj(item, "_data") for item in raw_items]
  for name in fields:
    dest = getattr(target_data, name, None)
    if dest is None:
      if name in REQUIRED:
        raise ValueError(f"feed_mjdata: target_data has no {name}")
      continue
    shape = _target_shape(dest)
    if shape is None:
      continue
    vals = [getattr(item, name, None) for item in items]
    if any(v is None for v in vals):
      if name in REQUIRED:
        raise ValueError(f"feed_mjdata: input data has no {name}")
      continue
    if name == "flexvert_xpos" and any(np.asarray(v).size == 0 for v in vals):
      continue
    buf = np.stack([np.asarray(v, dtype=np.float32) for v in vals], axis=0)
    if not np.all(np.isfinite(buf)):
      raise ValueError(f"feed_mjdata: {name} contains non-finite values")
    if len(items) == 1 and buf.ndim > 1 and buf.shape[1] == shape[0] and buf.size == math.prod(shape):
      buf = buf[0]
    if buf.shape[0] != shape[0] or buf.size != math.prod(shape):
      raise ValueError(f"feed_mjdata: {name} shape {tuple(buf.shape)} mismatches target {shape}")
    out = np.ascontiguousarray(buf.reshape(shape))
    if isinstance(dest, wp.array):
      dest.assign(out)
    elif isinstance(dest, np.ndarray):
      np.copyto(dest, out)


@final
class CpuMujocoRenderer:
  """Drop-in CPU MuJoCo renderer backed by Raywarp (`update_scene`, `render`, `render_batch`)."""

  def __init__(  # noqa: PLR0913  # public keyword-only options
    self,
    mj_model: mujoco.MjModel,
    *,
    nworld: int = 1,
    resolution: tuple[int, int] = (256, 256),
    cameras: Sequence[CameraSpec | str | int] | CameraSpec | str | int | None = None,
    settings: RenderSettings | None = None,
    usd_stage: object | None = None,
    device: wp.Device | str | None = None,
  ) -> None:
    """Builds the Raywarp MuJoCo scene, `mjw.Data` buffer, and `Renderer` for `mj_model`."""
    import mujoco  # noqa: PLC0415  # optional mujoco extra
    import mujoco_warp as mjw  # noqa: PLC0415  # optional mujoco extra

    from raywarp.integrations.mujoco.build import scene as mujoco_scene  # noqa: PLC0415

    mjm = cast("mujoco.MjModel", _unwrap_mj(mj_model, "_model"))
    mjd0 = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd0)
    out = Outputs(rgb=ColorOutput(channels=3), depth=DepthOutput()) if settings is None else dataclasses.replace(
      settings.outputs, rgb=settings.outputs.rgb or ColorOutput(channels=3), depth=settings.outputs.depth or DepthOutput()
    )
    cfg = RenderSettings(outputs=out) if settings is None else dataclasses.replace(settings, outputs=out)
    dev = wp.get_device(device)
    self._device = dev
    m = mjw.put_model(mjm)
    self.data: mjw.Data = mjw.put_data(mjm, mjd0, nworld=nworld)
    _move_to_device(m, dev)
    _move_to_device(self.data, dev)
    gpu = mujoco_scene(mjm, m, self.data, usd_stage=usd_stage)
    cams = cameras if cameras is not None else (None if gpu.cameras else [CameraSpec(fovy=45.0)])
    self.renderer: Renderer[mjw.Data] = Renderer(gpu, nworld=nworld, cameras=cams, resolution=resolution, settings=cfg)
    if usd_stage is not None:
      self._feed_fields: tuple[str, ...] = ("xpos", "xmat", *(("cam_xpos", "cam_xmat") if mjm.ncam > 0 else ()))
    else:
      self._feed_fields = (
        "geom_xpos",
        "geom_xmat",
        *(("cam_xpos", "cam_xmat") if mjm.ncam > 0 else ()),
        *(("light_xpos", "light_xdir") if mjm.nlight > 0 else ()),
        *(("flexvert_xpos",) if mjm.nflexvert > 0 else ()),
      )
    self._cam_by_name: dict[str, int] = {c.mount: i for i, c in enumerate(self.renderer.cameras) if c.mount is not None}
    self._camera = 0
    self._depth = False

  def _resolve_camera(self, camera: object) -> int:
    """Resolves a camera name, index, `MjvCamera`, or default (`None`/`-1`) to a rig index."""
    if camera is None or camera == -1:
      return 0
    if isinstance(camera, str):
      if camera in self._cam_by_name:
        return self._cam_by_name[camera]
      raise ValueError(f"Unknown camera {camera!r}; available: {list(self._cam_by_name)}")
    if isinstance(camera, int | np.integer) and not isinstance(camera, bool | np.bool_):
      idx = int(np.asarray(camera))
      if 0 <= idx < self.renderer.ncam:
        return idx
      raise ValueError(f"Camera index {idx} out of range [0, {self.renderer.ncam})")
    fixed = getattr(camera, "fixedcamid", None)
    if isinstance(fixed, int) and fixed >= 0:
      return self._resolve_camera(fixed)
    raise ValueError(f"Unsupported camera selector: {camera!r}")

  def _rgb(self) -> ImageU8:
    """Copies rendered RGB(A) to host uint8 `(nworld, ncam, H, W, 3)`."""
    if self.renderer.outputs.rgb is None:
      raise RuntimeError("CpuMujocoRenderer rgb output is disabled")
    img = np.asarray(host_copy(self.renderer.outputs.rgb), dtype=np.uint8)
    return img[..., :3] if img.shape[-1] == 4 else img

  def _depth_arr(self) -> ImageF32:
    """Copies rendered depth to host float32 `(nworld, ncam, H, W)`."""
    if self.renderer.outputs.depth is None:
      raise RuntimeError("CpuMujocoRenderer depth output is disabled")
    return np.asarray(host_copy(self.renderer.outputs.depth), dtype=np.float32)

  def enable_depth_rendering(self) -> None:
    """Switches `render()` to return float32 depth `(H, W)` like `mujoco.Renderer`."""
    self._depth = True

  def disable_depth_rendering(self) -> None:
    """Switches `render()` back to uint8 RGB `(H, W, 3)`."""
    self._depth = False

  def update_scene(self, data: object, camera: object = None) -> None:
    """Uploads CPU `MjData` poses and selects `camera` for the next `render()`."""
    feed_mjdata(self.data, data, fields=self._feed_fields)
    self._camera = self._resolve_camera(camera)

  def render(self, *, depth: bool | None = None) -> ImageU8 | ImageF32:
    """Renders world 0 at the selected camera: `(H, W, 3)` uint8 RGB or `(H, W)` float32 depth."""
    self.renderer.render(self.data)
    return self._depth_arr()[0, self._camera] if (self._depth if depth is None else depth) else self._rgb()[0, self._camera]

  def render_rgb_depth(self) -> tuple[ImageU8, ImageF32]:
    """Renders world 0 at the selected camera once, returning `(rgb, depth)`."""
    self.renderer.render(self.data)
    return self._rgb()[0, self._camera], self._depth_arr()[0, self._camera]

  def render_batch(self, mj_data_list: Sequence[object], *, camera: object = None, depth: bool = False) -> ImageU8 | ImageF32:
    """Batched render of `N` CPU `MjData` states: `(N, H, W, 3)` uint8 or `(N, H, W)` float32."""
    feed_mjdata(self.data, mj_data_list, fields=self._feed_fields)
    cam = self._camera if camera is None else self._resolve_camera(camera)
    self.renderer.render(self.data)
    return self._depth_arr()[:, cam] if depth else self._rgb()[:, cam]

  def close(self) -> None:
    """Releases underlying renderer resources."""
    self.renderer.close()

  def __enter__(self) -> Self:
    """Context manager entry."""
    return self

  def __exit__(self, *_: object) -> None:
    """Closes the renderer on context exit."""
    self.close()


def _cached(
  cache: dict[tuple[int, int], CpuMujocoRenderer], mj_model: object, res: tuple[int, int],
  settings: RenderSettings | None, usd_stage: object | None, device: wp.Device | str | None,
) -> CpuMujocoRenderer:
  """Returns or creates a `CpuMujocoRenderer` cached by `(width, height)`."""
  if res not in cache:
    cache[res] = CpuMujocoRenderer(
      cast("mujoco.MjModel", mj_model), resolution=res, settings=settings, usd_stage=usd_stage, device=device
    )
  return cache[res]


def patch_robosuite[T](
  env_or_sim: T, *, resolution: tuple[int, int] | None = None, settings: RenderSettings | None = None,
  usd_stage: object | None = None, device: wp.Device | str | None = None,
) -> T:
  """Patches a `robosuite` env or `MjSim`-like object so `sim.render(...)` uses Raywarp."""
  sim = cast("_Sim", getattr(env_or_sim, "sim", env_or_sim))
  default_res, cache = resolution or (256, 256), {}

  def _render(
    width: int | None = None, height: int | None = None, camera_name: object = None, depth: bool = False, **_kwargs: object
  ) -> ImageU8 | tuple[ImageU8, ImageF32]:
    res = (default_res[0] if width is None else width, default_res[1] if height is None else height)
    r = _cached(cache, sim.model, res, settings, usd_stage, device)
    r.update_scene(_unwrap_mj(sim.data, "_data"), camera=camera_name)
    return r.render_rgb_depth() if depth else cast("ImageU8", r.render(depth=False))

  sim.render, sim._raywarp_renderers = _render, cache
  return env_or_sim


def patch_dm_control[T](
  physics: T, *, resolution: tuple[int, int] | None = None, settings: RenderSettings | None = None,
  usd_stage: object | None = None, device: wp.Device | str | None = None,
) -> T:
  """Patches a `dm_control.mujoco.Physics`-like object so `physics.render(...)` uses Raywarp."""
  phys = cast("_Sim", physics)
  default_res, cache = resolution or (320, 240), {}

  def _render(
    height: int | None = None, width: int | None = None, camera_id: object = -1, depth: bool = False, **_kwargs: object
  ) -> ImageU8 | ImageF32:
    res = (default_res[0] if width is None else width, default_res[1] if height is None else height)
    r = _cached(cache, phys.model, res, settings, usd_stage, device)
    r.update_scene(_unwrap_mj(phys.data, "_data"), camera=camera_id)
    return r.render(depth=depth)

  phys.render, phys._raywarp_renderers = _render, cache
  return physics
