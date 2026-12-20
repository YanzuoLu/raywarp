"""Compact (~100-token) deterministic mathematical Render Oracle.

Audits a rendered frame directly from its output buffers (`rgb`, `hdr`, `depth`, `seg`) and
optional ray queries without needing an image encoder or vision model:

* `cam_clear`: nearest surface distance in front of the camera [m].
* `clip_pct` / `black_pct`: percentage of pixels clipped white or crushed black.
* `nan_count`: non-finite pixel count in HDR / depth outputs.
* `Y_p05` / `Y_p50` / `Y_p95`: Rec.709 luminance percentiles.
* `top_objects`: up to `top_k` visible instances with screen coverage %, centroid UV, and depth.
* `occluder`: named blocker when a requested `target_object` is occluded.
"""

from __future__ import annotations

import fnmatch
import functools
import math
from collections.abc import Sequence
from typing import Protocol, TypedDict, runtime_checkable

import numpy as np

from raywarp.scene.model.types import Array


class TopObject(TypedDict):
  """Visible instance entry in `OracleReport['top_objects']`."""

  id: int
  name: str
  pct: float
  uv: list[float]
  depth: float | None


class OccluderInfo(TypedDict):
  """Blocker report in `OracleReport['occluder']`."""

  target: str
  blocked_by: str | None
  target_pct: float
  occluder_depth: float | None


class OracleReport(TypedDict):
  """Compact (~100-token) deterministic mathematical audit of a rendered frame."""

  ok: bool
  warnings: list[str]
  cam_clear: float | None
  clip_pct: float
  black_pct: float
  nan_count: int
  Y_p05: float
  Y_p50: float
  Y_p95: float
  top_objects: list[TopObject]
  occluder: OccluderInfo | None


@runtime_checkable
class _RemoteOracleTarget(Protocol):
  """Protocol satisfied by `RemoteRenderer` for zero-pixel-IPC server-side oracle evaluation."""

  def _remote_oracle(
    self,
    *,
    target_object: str | int | None = None,
    top_k: int = 5,
    world: int = 0,
    camera: int = 0,
  ) -> OracleReport: ...


def _to_host(buf: object) -> Array | None:
  """Converts a Warp or NumPy output array to a NumPy array without touching the current stream."""
  if buf is None:
    return None
  if isinstance(buf, np.ndarray):
    return buf
  from raywarp.core.pipeline.platform.device import host_copy  # noqa: PLC0415

  return np.asarray(host_copy(buf))  # pyrefly: ignore[bad-argument-type]


def _slice_frame(
  arr: Array | None,
  world: int,
  camera: int,
  *,
  ncam: int = 1,
  planar: bool | None = None,
) -> Array | None:
  """Extracts the single-frame array for `(world, camera)` from 4D/5D output buffers."""
  if arr is None:
    return None
  if arr.ndim >= 5:
    return arr[world, camera]
  if arr.ndim == 4:
    is_planar = planar is True or (
      planar is None and arr.dtype != np.uint32 and arr.shape[1] in (3, 4) and arr.shape[3] not in (3, 4)
    )
    if is_planar:
      return arr[world * ncam + camera]
    return arr[world, camera]
  return arr


def _rgb_u8(frame: Array, *, planar: bool | None = None) -> np.ndarray[[int, int, int], np.dtype[np.uint8]]:
  """Normalizes an `rgb` frame (`uint8`, packed `uint32`, or float, HWC/CHW) to `(H, W, 3)` u8."""
  if frame.dtype == np.uint32 and frame.ndim == 2:
    rgba = frame.view(np.uint8).reshape(frame.shape[0], frame.shape[1], 4)
    return rgba[..., :3]
  is_chw = frame.ndim == 3 and (
    planar is True or (planar is None and frame.shape[0] in (3, 4) and frame.shape[2] not in (3, 4))
  )
  if frame.dtype == np.uint8:
    if is_chw:
      return np.transpose(frame[:3], (1, 2, 0))
    return frame[..., :3]
  arr = np.asarray(frame, np.float32)
  if is_chw:
    arr = np.transpose(arr[:3], (1, 2, 0))
  return np.clip(np.rint(arr[..., :3] * 255.0), 0.0, 255.0).astype(np.uint8)


def _srgb_to_linear_u8(
  rgb: np.ndarray[[int, int, int], np.dtype[np.uint8]],
) -> np.ndarray[[int, int, int], np.dtype[np.float32]]:
  """Fast LUT sRGB-to-linear conversion for uint8 RGB images."""
  return _SRGB_LUT[rgb]


_SRGB_U = np.arange(256).astype(np.float32) / 255.0
_SRGB_LUT: np.ndarray[[int], np.dtype[np.float32]] = np.where(
  _SRGB_U <= 0.04045, _SRGB_U / 12.92, np.power((_SRGB_U + 0.055) / 1.055, 2.4)
).astype(np.float32)
_REC709_W = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


@functools.lru_cache(maxsize=8)
def _coord_grids(h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
  """Cached flattened `(xs, ys)` float32 pixel coordinate grids for O(N) centroid bincount."""
  xs = np.broadcast_to(np.arange(w).astype(np.float32)[None, :], (h, w)).reshape(-1).copy()
  ys = np.broadcast_to(np.arange(h).astype(np.float32)[:, None], (h, w)).reshape(-1).copy()
  return xs, ys


def _fast_percentiles(vals: np.ndarray) -> tuple[float, float, float]:
  """O(N) `np.partition` 5th / 50th / 95th percentiles without full O(N log N) sort."""
  n = len(vals)
  if n == 0:
    return 0.0, 0.0, 0.0
  step = max(n // 16384, 1)
  sample = vals[::step] if step > 1 else vals
  m = len(sample)
  k05 = min(int(0.05 * (m - 1)), m - 1)
  k50 = min(int(0.50 * (m - 1)), m - 1)
  k95 = min(int(0.95 * (m - 1)), m - 1)
  part = np.partition(sample, (k05, k50, k95))
  return round(float(part[k05]), 4), round(float(part[k50]), 4), round(float(part[k95]), 4)


def _count_true(mask: np.ndarray) -> int:
  """Counts True elements in a boolean NumPy array as a plain Python int."""
  return int(np.asarray(np.count_nonzero(mask)).item())


def _hdr_rgb(frame: np.ndarray, *, planar: bool | None = None) -> np.ndarray:
  """Extracts `(..., 3)` float32 RGB from HWC/CHW 3- or 4-channel HDR frames."""
  if frame.ndim == 3:
    is_chw = planar is True or (planar is None and frame.shape[0] in (3, 4) and frame.shape[2] not in (3, 4))
    if is_chw:
      return np.transpose(frame[:3], (1, 2, 0))
    if frame.shape[2] in (3, 4):
      return frame[..., :3]
  elif frame.ndim >= 1 and frame.shape[-1] in (3, 4):
    return frame[..., :3]
  raise ValueError(f"hdr frame must have 3 or 4 channels (HWC or CHW), got shape {frame.shape}")


def _exposure_stats(
  rgb: Array | None,
  hdr: Array | None,
  depth: Array | None,
  *,
  hdr_sqrt: bool = False,
  rgb_planar: bool | None = None,
  hdr_planar: bool | None = None,
) -> tuple[float, float, int, float, float, float]:
  """Returns `(clip_pct, black_pct, nan_count, Y_p05, Y_p50, Y_p95)`."""
  nan_count = 0
  hdr_f: np.ndarray | None = None
  if hdr is not None:
    hdr_f = np.asarray(hdr, np.float32)
    if not np.isfinite(hdr_f.sum()):
      nan_count += hdr_f.size - _count_true(np.isfinite(hdr_f))
    if hdr_sqrt:
      # `OUT_HDR_SQRT` stores float16 `sqrt(radiance)`; square in float32 to recover linear HDR.
      hdr_f = hdr_f * hdr_f
  if depth is not None:
    dep_f = np.asarray(depth, np.float32)
    # `+inf` is a valid miss sentinel under `DepthOutput(miss="inf")`; only NaN/`-inf` are bad.
    bad_depth = np.isnan(dep_f) | np.isneginf(dep_f)
    if np.any(bad_depth):
      nan_count += _count_true(bad_depth)

  clip_pct = 0.0
  black_pct = 0.0
  y_vals: np.ndarray | None = None
  if rgb is not None:
    u8 = _rgb_u8(rgb, planar=rgb_planar)
    r, g, b = u8[..., 0], u8[..., 1], u8[..., 2]
    n_px = max(r.size, 1)
    clip_pct = round(100.0 * _count_true((r >= 254) & (g >= 254) & (b >= 254)) / n_px, 2)
    black_pct = round(100.0 * _count_true((r <= 2) & (g <= 2) & (b <= 2)) / n_px, 2)
    if hdr_f is None:
      step = max(n_px // 16384, 1)
      y_vals = (
        0.2126 * _SRGB_LUT[r.reshape(-1)[::step]]
        + 0.7152 * _SRGB_LUT[g.reshape(-1)[::step]]
        + 0.0722 * _SRGB_LUT[b.reshape(-1)[::step]]
      )
  if hdr_f is not None:
    hdr_rgb = _hdr_rgb(hdr_f, planar=hdr_planar)
    y_raw = hdr_rgb.reshape(-1, 3) @ _REC709_W
    y_vals = y_raw if nan_count == 0 else y_raw[np.isfinite(y_raw)]
    if rgb is None and len(y_vals):
      clip_pct = round(100.0 * _count_true(y_vals >= 1.0) / len(y_vals), 2)
      black_pct = round(100.0 * _count_true(y_vals <= 1e-4) / len(y_vals), 2)

  if y_vals is not None and len(y_vals):
    p05, p50, p95 = _fast_percentiles(y_vals)
    return clip_pct, black_pct, nan_count, p05, p50, p95
  return clip_pct, black_pct, nan_count, 0.0, 0.0, 0.0


def _camera_clearance(depth: Array | None) -> float | None:
  """Nearest positive finite depth in the central 20% viewport window [m], or None."""
  if depth is None:
    return None
  d = np.asarray(depth, np.float32)
  if d.ndim != 2 or d.size == 0:
    return None
  h, w = d.shape
  y0, y1 = int(h * 0.4), max(int(h * 0.6), int(h * 0.4) + 1)
  x0, x1 = int(w * 0.4), max(int(w * 0.6), int(w * 0.4) + 1)
  patch = d[y0:y1, x0:x1]
  valid = patch[np.isfinite(patch) & (patch > 0.0) & (patch < 1.0e5)]
  if len(valid) == 0:
    valid = d[np.isfinite(d) & (d > 0.0) & (d < 1.0e5)]
  if len(valid) == 0:
    return None
  return round(float(valid.min()), 4)


def _object_name(seg_id: int, names: Sequence[str] | None) -> str:
  """Readable instance name for `seg_id`."""
  if names is not None and 0 <= seg_id < len(names) and names[seg_id]:
    return names[seg_id]
  return f"instance_{seg_id}"


def _top_objects(
  seg: Array | None,
  depth: Array | None,
  names: Sequence[str] | None,
  top_k: int,
) -> tuple[list[TopObject], dict[int, float]]:
  """Returns `(top_objects, id_to_pct)` from `seg` using compact `np.unique` indexing (safe for
  sparse large object IDs)."""
  if seg is None:
    return [], {}
  s = np.asarray(seg, np.int32)
  if s.ndim != 2 or s.size == 0:
    return [], {}
  h, w = s.shape
  n_px = float(h * w)
  flat = s.reshape(-1)
  valid_mask = flat >= 0
  if not np.any(valid_mask):
    return [], {}
  valid_ids = flat[valid_mask]
  unique_ids, inv, counts = np.unique(valid_ids, return_inverse=True, return_counts=True)
  order_idx = np.argsort(-counts)
  id_to_pct = {int(unique_ids[k]): round(100.0 * float(counts[k]) / n_px, 2) for k in order_idx.tolist()}
  if top_k <= 0:
    return [], id_to_pct

  # Compact centroid & depth accumulation over 0..len(unique_ids)-1 (zero sparse blowup).
  n_u = len(unique_ids)
  xs_grid, ys_grid = _coord_grids(h, w)
  sum_x = np.bincount(inv, weights=xs_grid[valid_mask], minlength=n_u)
  sum_y = np.bincount(inv, weights=ys_grid[valid_mask], minlength=n_u)
  dep = np.asarray(depth, np.float32) if depth is not None and np.asarray(depth).shape == (h, w) else None
  sum_d: np.ndarray | None = None
  if dep is not None:
    d_flat = dep.reshape(-1)[valid_mask]
    d_w = d_flat if np.isfinite(d_flat.sum()) else np.where(np.isfinite(d_flat) & (d_flat > 0.0), d_flat, 0.0)
    sum_d = np.bincount(inv, weights=d_w, minlength=n_u)

  out: list[TopObject] = []
  for k in order_idx[:top_k].tolist():
    oid = int(unique_ids[k])
    c = float(counts[k])
    u = round((float(sum_x[k]) / c + 0.5) / w, 3)
    v = round((float(sum_y[k]) / c + 0.5) / h, 3)
    obj_depth: float | None = None
    if sum_d is not None and sum_d[k] > 0.0:
      obj_depth = round(float(sum_d[k] / c), 3)
    out.append({
      "id": oid,
      "name": _object_name(oid, names),
      "pct": id_to_pct[oid],
      "uv": [u, v],
      "depth": obj_depth,
    })
  return out, id_to_pct


def _resolve_target_id(target: str | int, names: Sequence[str] | None) -> tuple[int | None, str]:
  """Resolves `target` (instance index, exact path, or glob/substring) to `(id, label)`."""
  if isinstance(target, int) and not isinstance(target, bool):
    return target, _object_name(target, names)
  if names is None:
    return None, str(target)
  for i, name in enumerate(names):
    if name == target:
      return i, name
  for i, name in enumerate(names):
    if fnmatch.fnmatchcase(name, str(target)) or str(target) in name:
      return i, name
  return None, str(target)


def _camera_world_origin(renderer: object, world: int, camera: int) -> np.ndarray[[3], np.dtype[np.float64]] | None:
  """Resolved world-space camera origin for `(world, camera)` (mounted and free cameras)."""
  rig = getattr(renderer, "_rig", None)
  rig_pos = _to_host(getattr(rig, "pos", None)) if rig is not None else None
  if rig_pos is not None and rig_pos.ndim >= 3 and world < rig_pos.shape[0] and camera < rig_pos.shape[1]:
    return np.asarray(rig_pos[world, camera, :3], np.float64)
  cam_pose = _to_host(getattr(renderer, "camera_pose", None))
  if cam_pose is not None and cam_pose.ndim >= 3 and world < cam_pose.shape[0] and camera < cam_pose.shape[1]:
    return np.asarray(cam_pose[world, camera, :3], np.float64)
  return None


def _find_occluder(
  renderer: object | None,
  target_object: str | int | None,
  names: Sequence[str] | None,
  id_to_pct: dict[int, float],
  world: int,
  camera: int,
) -> OccluderInfo | None:
  """Identifies the object blocking `target_object` along the camera-to-target sightline."""
  if target_object is None:
    return None
  tid, tname = _resolve_target_id(target_object, names)
  target_pct = id_to_pct.get(tid, 0.0) if tid is not None else 0.0
  if renderer is None or tid is None:
    if target_pct == 0.0:
      return {"target": tname, "blocked_by": None, "target_pct": 0.0, "occluder_depth": None}
    return None

  eye = _camera_world_origin(renderer, world, camera)
  if eye is None:
    return None
  target_pos = _instance_world_center(renderer, tid, world)
  if target_pos is None:
    return None
  vec = target_pos - eye
  dist = math.hypot(*(float(c) for c in vec.tolist()))
  if dist < 1e-6:
    return None
  direction = (vec / dist).astype(np.float32)
  probe = getattr(renderer, "probe_rays", None)
  if not callable(probe):
    return None
  hits = probe(eye.astype(np.float32)[None, :], direction[None, :], world_ids=world, max_dist=dist)
  hit_arr = _to_host(getattr(hits, "hit", None))
  inst_arr = _to_host(getattr(hits, "instance_id", None))
  dist_arr = _to_host(getattr(hits, "dist", None))
  if hit_arr is None or inst_arr is None or dist_arr is None or not bool(hit_arr[0]):
    return None
  blocker = int(inst_arr[0])
  if blocker == tid or blocker < 0:
    return None
  return {
    "target": tname,
    "blocked_by": _object_name(blocker, names),
    "target_pct": target_pct,
    "occluder_depth": round(float(dist_arr[0]), 3),
  }


def _instance_world_center(renderer: object, instance_id: int, world: int) -> np.ndarray[[3], np.dtype[np.float64]] | None:
  """World-space position of `instance_id` in `world` from live `Renderer` pose tables."""
  scene = getattr(renderer, "scene", None)
  poses = getattr(renderer, "poses", None)
  layout = getattr(renderer, "layout", None)
  if poses is not None and layout is not None:
    cols = np.asarray(getattr(layout, "columns", ()), np.int32)
    matches = np.flatnonzero(cols == instance_id)
    if len(matches):
      pos_arr = _to_host(poses.pos)
      if pos_arr is not None:
        return np.asarray(pos_arr[world, int(matches[0])], np.float64)
  if scene is not None:
    init_pose = getattr(scene, "init_pose", None)
    if init_pose is not None and 0 <= instance_id < len(init_pose.pos):
      return np.asarray(init_pose.pos[instance_id], np.float64)
  return None


def oracle_from_arrays(  # noqa: PLR0913  # keyword-only buffer inputs and query options
  *,
  rgb: Array | None = None,
  hdr: Array | None = None,
  depth: Array | None = None,
  seg: Array | None = None,
  instance_names: Sequence[str] | None = None,
  target_object: str | int | None = None,
  top_k: int = 5,
  renderer: object | None = None,
  world: int = 0,
  camera: int = 0,
  hdr_sqrt: bool = False,
  rgb_planar: bool | None = None,
  hdr_planar: bool | None = None,
) -> OracleReport:
  """Computes the ~100-token mathematical Render Oracle from host output arrays."""
  clip_pct, black_pct, nan_count, y05, y50, y95 = _exposure_stats(
    rgb, hdr, depth, hdr_sqrt=hdr_sqrt, rgb_planar=rgb_planar, hdr_planar=hdr_planar
  )
  cam_clear = _camera_clearance(depth)
  top_objs, id_to_pct = _top_objects(seg, depth, instance_names, top_k)
  occluder = _find_occluder(renderer, target_object, instance_names, id_to_pct, world, camera)

  warnings: list[str] = []
  if nan_count > 0:
    warnings.append("nan")
  if clip_pct >= 25.0:
    warnings.append("clipped")
  if black_pct >= 90.0:
    warnings.append("crushed_black")
  if cam_clear is not None and math.isfinite(cam_clear) and cam_clear < 0.05:
    warnings.append("cam_blocked")
  if occluder is not None:
    warnings.append("target_occluded")

  return {
    "ok": len(warnings) == 0,
    "warnings": warnings,
    "cam_clear": cam_clear,
    "clip_pct": clip_pct,
    "black_pct": black_pct,
    "nan_count": nan_count,
    "Y_p05": y05,
    "Y_p50": y50,
    "Y_p95": y95,
    "top_objects": top_objs,
    "occluder": occluder,
  }


def _renderer_output_flags(renderer: object | None) -> tuple[bool, bool | None, bool | None, int]:
  """Returns `(hdr_sqrt, rgb_planar, hdr_planar, ncam)` inferred from `renderer`."""
  if renderer is None:
    return False, None, None, 1
  settings = getattr(renderer, "settings", None)
  outs_cfg = getattr(settings, "outputs", None)
  hdr_cfg = getattr(outs_cfg, "hdr", None)
  hdr_sqrt = bool(getattr(hdr_cfg, "sqrt", False))
  hdr_planar = bool(hdr_cfg.planar) if hdr_cfg is not None and hasattr(hdr_cfg, "planar") else None
  buffers = getattr(renderer, "_buffers", None)
  layout = getattr(buffers, "layout", None)
  if layout is not None and not hdr_sqrt:
    from raywarp.core.kernels.abi.output_layout import OUT_HDR_SQRT  # noqa: PLC0415

    hdr_sqrt = bool(getattr(layout, "bits", 0) & OUT_HDR_SQRT)
  rgb_cfg = getattr(outs_cfg, "rgb", None)
  rgb_planar = bool(rgb_cfg.planar) if rgb_cfg is not None and hasattr(rgb_cfg, "planar") else None
  ncam = int(getattr(renderer, "ncam", 1) or 1)
  return hdr_sqrt, rgb_planar, hdr_planar, ncam


def _extract_output_frame(
  outputs: object,
  field: str,
  world: int,
  camera: int,
  *,
  ncam: int = 1,
  planar: bool | None = None,
) -> Array | None:
  """Extracts `(H, W, ...)` or `(3, H, W)` for `(world, camera)` from `RenderOutputs`."""
  cams = getattr(outputs, "cameras", None)
  if isinstance(cams, Sequence) and 0 <= camera < len(cams):
    cam_buf = _to_host(getattr(cams[camera], field, None))
    if cam_buf is not None:
      if cam_buf.ndim >= 5:
        return cam_buf[world, 0]
      if cam_buf.ndim == 4:
        # `camera_view` returns `(nworld, 1, H, W)` or `(nworld, 3/4, H, W)` for planar RGB/HDR.
        if planar is True or (
          planar is None and field in ("rgb", "hdr") and cam_buf.shape[1] in (3, 4) and cam_buf.shape[3] not in (3, 4)
        ):
          return cam_buf[world]
        return cam_buf[world, 0]
      return cam_buf[world] if cam_buf.ndim == 3 and field not in ("rgb", "hdr") else cam_buf
  return _slice_frame(_to_host(getattr(outputs, field, None)), world, camera, ncam=ncam, planar=planar)


def oracle(
  target: object,
  *,
  target_object: str | int | None = None,
  top_k: int = 5,
  world: int = 0,
  camera: int = 0,
) -> OracleReport:
  """Computes the ~100-token mathematical Render Oracle for a `Renderer`, `RemoteRenderer`, or
  `RenderOutputs` object.

  Args:
    target: a live `rw.Renderer`, a `RemoteRenderer` proxy, or a `RenderOutputs` instance.
    target_object: optional instance name, glob, or index to check for occlusion.
    top_k: maximum number of top visible objects to include (default 5).
    world: world index to audit (default 0).
    camera: camera index to audit (default 0).

  Returns:
    Compact deterministic JSON-serializable audit dictionary.
  """
  if isinstance(target, _RemoteOracleTarget):
    return target._remote_oracle(target_object=target_object, top_k=top_k, world=world, camera=camera)

  renderer = target if hasattr(target, "outputs") else None
  outputs = getattr(target, "outputs", target)
  scene = getattr(renderer, "scene", None) if renderer is not None else None
  names = getattr(scene, "instance_names", None) if scene is not None else None
  hdr_sqrt, rgb_planar, hdr_planar, ncam = _renderer_output_flags(renderer)
  rgb = _extract_output_frame(outputs, "rgb", world, camera, ncam=ncam, planar=rgb_planar)
  hdr = _extract_output_frame(outputs, "hdr", world, camera, ncam=ncam, planar=hdr_planar)
  depth = _extract_output_frame(outputs, "depth", world, camera, ncam=ncam)
  seg = _extract_output_frame(outputs, "seg", world, camera, ncam=ncam)
  return oracle_from_arrays(
    rgb=rgb,
    hdr=hdr,
    depth=depth,
    seg=seg,
    instance_names=names,
    target_object=target_object,
    top_k=top_k,
    renderer=renderer,
    world=world,
    camera=camera,
    hdr_sqrt=hdr_sqrt,
    rgb_planar=rgb_planar,
    hdr_planar=hdr_planar,
  )
