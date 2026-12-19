"""MuJoCo / mjlab <-> OpenUSD visual fidelity bridge (`from_usd`, `load_usd`, `usd_binding`).

Loads full OpenUSD visuals via `raywarp.formats.usd.load` (preserving MaterialX/MDL/OpenPBR,
normal maps, `emissiveColor` + panel lights, `UsdLux`, `DomeLight`, `UsdGeom.Camera`,
`UsdSemantics`, `doubleSided`, `primvars:doNotCastShadows`, and `.rayw` warm-start caching),
matches USD `RigidBodyAPI` prims / ancestor paths / geoms (supporting `mjlab` `<entity>/` prefix
stripping and `mujoco-usd` name normalization) to MuJoCo bodies, infers the consensus stage-to-
MuJoCo import transform `T_import`, and drives batched `(nworld, ncolumn)` poses, body-attached
`UsdLux` / emissive-panel lights, and merged MuJoCo + USD cameras from `mjw.Data` via one
graph-capturable Warp kernel (`_mjw_usd_poses`).
"""

from __future__ import annotations

import dataclasses
import os
import re
import weakref
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final, cast, final, override

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from raywarp._base.types import ColorRule
from raywarp.core.pipeline.gpu_scene.binding import Binding, PoseBuffers, Slots
from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec, GpuScene
from raywarp.core.pipeline.platform.device import host_copy
from raywarp.core.pipeline.upload.build import upload
from raywarp.core.pipeline.upload.options import DEFAULT_SCENE_OPTIONS, SceneOptions
from raywarp.formats.usd import api as usd_api
from raywarp.formats.usd import options as usd_options
from raywarp.integrations.mujoco.binding import moving_bodies
from raywarp.scene.lighting.rig import Lighting
from raywarp.scene.model import xform
from raywarp.scene.model.lights import Cameras, Lights
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.tables import Instances
from raywarp.scene.model.types import LightKind

if TYPE_CHECKING:
  from pxr import Usd
  from shape_extensions import Int, IntVar

  from raywarp._base.dims import AnyDeviceArray, Ids, Mask

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

type StageSource = str | os.PathLike[str] | Usd.Stage
type _Vec3d = np.ndarray[[3], np.dtype[np.float64]]
type _Quatd = np.ndarray[[4], np.dtype[np.float64]]
type _Posed = np.ndarray[[7], np.dtype[np.float64]]
type _LightOut = tuple[int, wp.array[wp.vec3, [int, int]], wp.array[wp.vec3, [int, int]], wp.array[wp.vec3, [int, int]]]
type _CamOut = tuple[int, wp.array[wp.vec3, [int, int]], wp.array[wp.mat33, [int, int]]]

# Consensus tolerances matching Newton's USD bridge (`integrations/newton/from_usd.py`).
_SAME_POSITION: Final = 1.0e-4
_SAME_ROTATION: Final = 1.0e-8
_NORM_RE: Final = re.compile(r"[^a-zA-Z0-9_]+")
_NON_SCENE_LIGHTS: Final = frozenset({int(LightKind.CAMERA), int(LightKind.AMBIENT), int(LightKind.PORTAL)})


def _normalize_usd_name(name: str) -> str:
  """Normalizes a MuJoCo or USD identifier using `mujoco-usd` conventions."""
  s = name.strip("/")
  s = _NORM_RE.sub("_", s).strip("_").lower()
  return s


def _quat_wxyz_to_xyzw(q: _Quatd) -> _Quatd:
  """Converts a MuJoCo `(w, x, y, z)` quaternion to Warp `(x, y, z, w)` order."""
  return np.array([q[1], q[2], q[3], q[0]], dtype=np.float64)


def _quat_mul(a: _Quatd, b: _Quatd) -> _Quatd:
  """Hamilton product of two `(x, y, z, w)` quaternions."""
  ax, ay, az, aw = a
  bx, by, bz, bw = b
  return np.array(
    [
      aw * bx + ax * bw + ay * bz - az * by,
      aw * by - ax * bz + ay * bw + az * bx,
      aw * bz + ax * by - ay * bx + az * bw,
      aw * bw - ax * bx - ay * by - az * bz,
    ],
    dtype=np.float64,
  )


def _quat_rotate(q: _Quatd, v: _Vec3d) -> _Vec3d:
  """Rotates 3-vector `v` by unit `(x, y, z, w)` quaternion `q`."""
  qv = q[:3]
  t = 2.0 * np.cross(qv, v)
  return v + q[3] * t + np.cross(qv, t)


def _quat_to_mat3(q: _Quatd) -> np.ndarray[[3, 3], np.dtype[np.float64]]:
  """3x3 rotation matrix of unit `(x, y, z, w)` quaternion `q`."""
  nrm = float(np.sqrt(np.dot(q, q)))
  x, y, z, w = q / max(nrm, 1.0e-12)
  return np.array(
    [
      [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
      [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
      [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ],
    dtype=np.float64,
  )


def _pose_inv(p: _Posed) -> _Posed:
  """Inverse of rigid pose `(px, py, pz, qx, qy, qz, qw)`."""
  qi = np.array([-p[3], -p[4], -p[5], p[6]], dtype=np.float64)
  return np.concatenate([-_quat_rotate(qi, p[:3]), qi])


def _pose_mul(a: _Posed, b: _Posed) -> _Posed:
  """Composition `a * b` of rigid poses `(px, py, pz, qx, qy, qz, qw)`."""
  return np.concatenate([a[:3] + _quat_rotate(a[3:], b[:3]), _quat_mul(a[3:], b[3:])])


def _pose_to_mat34(p: _Posed) -> np.ndarray[[3, 4], np.dtype[np.float64]]:
  """`(3, 4)` rigid transform `[R | t]` of pose `p`."""
  m = np.empty((3, 4), dtype=np.float64)
  m[:, :3] = _quat_to_mat3(p[3:])
  m[:, 3] = p[:3]
  return m


def _consensus(candidates: Sequence[_Posed]) -> tuple[_Posed, int]:
  """Returns `(best_pose, disagree_count)` of the largest agreeing cluster of rigid poses."""
  if not candidates:
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64), 0
  c = np.asarray(candidates, dtype=np.float64)
  near = np.linalg.norm(c[:, None, :3] - c[None, :, :3], axis=2) <= _SAME_POSITION
  aligned = 1.0 - np.abs(c[:, 3:] @ c[:, 3:].T) <= _SAME_ROTATION
  votes: list[int] = np.sum(near & aligned, axis=1).tolist()
  best = votes.index(max(votes))
  return candidates[best], len(candidates) - votes[best]


def _rigid_poses_from_stage(stage: StageSource, paths: list[str]) -> np.ndarray[[int, 7], np.dtype[np.float64]]:
  """`(n, 7)` rigid world pose of each prim in `paths` read from the USD stage."""
  if not paths:
    return np.zeros((0, 7), dtype=np.float64)
  from raywarp.formats.usd.stage.reader import prim_transforms  # noqa: PLC0415  # optional usd extra

  mats = prim_transforms(stage, paths)
  return xform.rigid(np.stack([m[:3] for m in mats]).astype(np.float64))


def _name_variants(name: str) -> list[str]:
  """Suffixes and `mjlab` `<entity>/` prefix-stripped variants of a MuJoCo name."""
  s = name.strip("/")
  if not s:
    return []
  parts = s.split("/")
  variants = ["/".join(parts[i:]) for i in range(len(parts))]
  return variants


class _BodyMatcher:
  """Matches USD prim paths to MuJoCo body ids (exact, suffix, mjlab prefix, mujoco-usd, geom)."""

  def __init__(self, mjm: mujoco.MjModel, body_map: Mapping[str, str | int] | None = None) -> None:
    """Indexes MuJoCo body and geom names (excluding world body 0 unless explicitly mapped)."""
    self.mjm = mjm
    self._explicit: dict[str, int] = {}
    self._body_exact: dict[str, int] = {}
    self._body_suffix: dict[str, list[int]] = {}
    self._body_norm: dict[str, list[int]] = {}
    self._geom_exact: dict[str, int] = {}
    self._geom_norm: dict[str, list[int]] = {}

    for b in range(1, mjm.nbody):
      name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, b) or ""
      if not name:
        continue
      self._body_exact[name] = b
      for v in _name_variants(name):
        self._body_suffix.setdefault(v, []).append(b)
        norm = _normalize_usd_name(v)
        if norm:
          self._body_norm.setdefault(norm, []).append(b)

    for g in range(mjm.ngeom):
      gb = int(mjm.geom_bodyid[g])
      if gb <= 0:
        continue
      gname = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
      if not gname:
        continue
      self._geom_exact[gname] = gb
      for v in _name_variants(gname):
        norm = _normalize_usd_name(v)
        if norm:
          self._geom_norm.setdefault(norm, []).append(gb)

    if body_map is not None:
      for usd_key, target in body_map.items():
        if isinstance(target, int) and not isinstance(target, bool):
          if not 0 <= target < mjm.nbody:
            raise ValueError(f"body_map[{usd_key!r}] body id {target} out of range [0, {mjm.nbody})")
          bid = target
        else:
          bid = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_BODY, str(target))
          if bid < 0:
            raise ValueError(f"body_map[{usd_key!r}] names unknown MuJoCo body {target!r}")
        self._explicit[usd_key] = bid
        self._explicit[usd_key.lstrip("/")] = bid

  @staticmethod
  def _unique(candidates: list[int] | None) -> int:
    """Returns the body id if all candidates name one distinct body, else -1."""
    if not candidates:
      return -1
    uniq = set(candidates)
    return next(iter(uniq)) if len(uniq) == 1 else -1

  def match_path(self, path: str) -> int:
    """Matches a single USD prim path to a MuJoCo body id (`-1` if unmatched)."""
    if not path:
      return -1
    stripped = path.lstrip("/")
    if path in self._explicit:
      return self._explicit[path]
    if stripped in self._explicit:
      return self._explicit[stripped]
    # Walk from full path down to leaf suffix (exact -> suffix -> normalized -> geom).
    variants = _name_variants(stripped)
    for v in variants:
      if v in self._body_exact:
        return self._body_exact[v]
    for v in variants:
      bid = self._unique(self._body_suffix.get(v))
      if bid >= 0:
        return bid
    for v in variants:
      bid = self._unique(self._body_norm.get(_normalize_usd_name(v)))
      if bid >= 0:
        return bid
    for v in variants:
      if v in self._geom_exact:
        return self._geom_exact[v]
      bid = self._unique(self._geom_norm.get(_normalize_usd_name(v)))
      if bid >= 0:
        return bid
    return -1

  def match_with_ancestors(self, path: str) -> tuple[int, str]:
    """Matches `path` or its nearest matching ancestor prim, returning `(body_id, matched_prim)`."""
    if not path:
      return -1, ""
    cur = path.rstrip("/")
    while cur and cur != "/":
      bid = self.match_path(cur)
      if bid >= 0:
        return bid, cur
      idx = cur.rfind("/")
      cur = cur[:idx] if idx > 0 else ""
    return -1, ""


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class UsdBridge:
  """Resolved correspondence between a USD host `Scene` and a MuJoCo `MjModel`.

  Attributes:
    import_transform: `(7,)` consensus rigid transform `(pos, quat_xyzw)` mapping USD stage world
      to MuJoCo world coordinates.
    matched_bodies: mapping `usd_prim_path -> mujoco_body_id` for every matched rigid body / prim.
    instance_body: `(ninstance,)` int32 MuJoCo body id driving each USD instance (`-1`: static).
    instance_local_pos: `(ninstance, 3)` float32 local pos in body frame (or world pos if static).
    instance_local_rot: `(ninstance, 3, 3)` float32 local rot in body frame (or world if static).
    instance_world_pos: `(ninstance, 3)` float32 `t=0` world position in MuJoCo coordinates.
    instance_world_rot: `(ninstance, 3, 3)` float32 `t=0` rigid world rotation.
    light_body: `(nsource_light,)` int32 MuJoCo body id driving each scene light (`-1`: static).
    light_local_pos: `(nsource_light, 3)` float32 local light position.
    light_local_dir: `(nsource_light, 3)` float32 local light emission direction.
    light_local_axis: `(nsource_light, 3)` float32 local light tangent axis.
    usd_camera_body: `(nusd_cam,)` int32 MuJoCo body id driving each USD camera (`-1`: static).
    usd_camera_local_pos: `(nusd_cam, 3)` float32 local USD camera position.
    usd_camera_local_rot: `(nusd_cam, 3, 3)` float32 local USD camera rotation.
  """

  import_transform: np.ndarray[[7], np.dtype[np.float64]]
  matched_bodies: dict[str, int]
  instance_body: np.ndarray[[int], np.dtype[np.int32]]
  instance_local_pos: np.ndarray[[int, 3], np.dtype[np.float32]]
  instance_local_rot: np.ndarray[[int, 3, 3], np.dtype[np.float32]]
  instance_world_pos: np.ndarray[[int, 3], np.dtype[np.float32]]
  instance_world_rot: np.ndarray[[int, 3, 3], np.dtype[np.float32]]
  light_body: np.ndarray[[int], np.dtype[np.int32]]
  light_local_pos: np.ndarray[[int, 3], np.dtype[np.float32]]
  light_local_dir: np.ndarray[[int, 3], np.dtype[np.float32]]
  light_local_axis: np.ndarray[[int, 3], np.dtype[np.float32]]
  usd_camera_body: np.ndarray[[int], np.dtype[np.int32]]
  usd_camera_local_pos: np.ndarray[[int, 3], np.dtype[np.float32]]
  usd_camera_local_rot: np.ndarray[[int, 3, 3], np.dtype[np.float32]]
  mjd0_xpos: np.ndarray[[int, 3], np.dtype[np.float64]] | None = None
  mjd0_xmat: np.ndarray[[int, 3, 3], np.dtype[np.float64]] | None = None
  mjd0_cam_xpos: np.ndarray[[int, 3], np.dtype[np.float32]] | None = None
  mjd0_cam_xmat: np.ndarray[[int, 3, 3], np.dtype[np.float32]] | None = None


def _apply_rigid_xform[N: IntVar](
  xforms: np.ndarray[[N, 3, 4], np.dtype[np.float32]],
  tf: np.ndarray[[7], np.dtype[np.float64]],
) -> np.ndarray[[N, 3, 4], np.dtype[np.float32]]:
  """Left-multiplies `(n, 3, 4)` affine matrices by rigid transform `tf` (preserving any scale)."""
  if len(xforms) == 0:
    return xforms
  r = _quat_to_mat3(tf[3:])
  t = tf[:3]
  m = xforms.astype(np.float64)
  out = np.empty_like(m)
  out[:, :, :3] = np.einsum("ij,njk->nik", r, m[:, :, :3])
  out[:, :, 3] = np.einsum("ij,nj->ni", r, m[:, :, 3]) + t[None, :]
  return out.astype(np.float32)


def _match_instances(
  host: Scene,
  matcher: _BodyMatcher,
) -> tuple[dict[str, int], list[int], list[str]]:
  """Matches every USD instance to a MuJoCo body id and its reference USD prim path."""
  inst = host.instances
  bodies = inst.bodies.tolist()
  paths = inst.paths.tolist()
  matched_bodies: dict[str, int] = {}

  # Match explicit UsdPhysics.RigidBodyAPI paths first.
  body_to_mj: dict[int, int] = {}
  for k, bpath in enumerate(bodies):
    bid = matcher.match_path(bpath)
    if bid > 0:
      body_to_mj[k] = bid
      matched_bodies[bpath] = bid

  inst_mj: list[int] = []
  inst_ref_prim: list[str] = []
  n = host.ninstance
  for i in range(n):
    k = int(inst.body[i])
    if k >= 0 and k in body_to_mj:
      inst_mj.append(body_to_mj[k])
      inst_ref_prim.append(bodies[k])
      continue
    pidx = int(inst.prim[i])
    ppath = paths[pidx] if 0 <= pidx < len(paths) else ""
    bid, ref = matcher.match_with_ancestors(ppath)
    if bid > 0:
      matched_bodies.setdefault(ref, bid)
      inst_mj.append(bid)
      inst_ref_prim.append(ref)
    else:
      inst_mj.append(-1)
      inst_ref_prim.append("")
  return matched_bodies, inst_mj, inst_ref_prim


def _infer_import_transform(
  mjd0: mujoco.MjData,
  stage: StageSource,
  matched_bodies: dict[str, int],
  host: Scene,
) -> tuple[np.ndarray[[7], np.dtype[np.float64]], dict[str, np.ndarray[[7], np.dtype[np.float64]]]]:
  """Reads stage poses of `matched_bodies` and computes the consensus `T_import`."""
  if not matched_bodies:
    return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64), {}
  ref_paths = sorted(matched_bodies)
  usd_poses = _rigid_poses_from_stage(stage, ref_paths)
  stage_pose = {p: usd_poses[i] for i, p in enumerate(ref_paths)}
  candidates: list[np.ndarray[[7], np.dtype[np.float64]]] = []
  for path in ref_paths:
    b = matched_bodies[path]
    pos_b = np.asarray(mjd0.xpos[b], dtype=np.float64)
    quat_b = _quat_wxyz_to_xyzw(np.asarray(mjd0.xquat[b], dtype=np.float64))
    p_mj = np.concatenate([pos_b, quat_b])
    candidates.append(_pose_mul(p_mj, _pose_inv(stage_pose[path])))
  t_import, disagree = _consensus(candidates)
  if disagree:
    host.report.approx("mujoco_usd.import_transform(bodies_moved_after_import)", "stage", n=disagree)
  return t_import, stage_pose


def load_usd(  # noqa: PLR0913, PLR0915  # stage ingest, matching and coordinate alignment
  mjm: mujoco.MjModel,
  stage: StageSource,
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  usd: usd_options.Options = usd_options.DEFAULT_OPTIONS,
  lighting: Lighting | None = None,
  cache: str | os.PathLike[str] | bool | None = True,
  body_map: Mapping[str, str | int] | None = None,
) -> tuple[Scene, UsdBridge]:
  """Loads an OpenUSD stage and builds a `UsdBridge` binding its visuals to `mjm`.

  The returned host `Scene` has its instance, light and camera transforms aligned to MuJoCo world
  space (at `mjm`'s initial `mj_forward` pose) so initial BVHs, light grids and static scenery
  require no coordinate conversion.
  """
  host = usd_api.load(stage, options=options, adapter=usd, lighting=lighting, cache=cache)
  mjd0 = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd0)

  matcher = _BodyMatcher(mjm, body_map=body_map)
  matched_bodies, inst_mj, inst_ref_prim = _match_instances(host, matcher)

  # Match light and camera ancestors into `matched_bodies` before querying stage poses so USD
  # lights and cameras mounted on meshless rigid bodies (e.g., wrist camera / flashlight link)
  # get stage poses and move with their body instead of freezing static.
  usd_bodies = host.instances.bodies.tolist()
  light_matches: list[tuple[int, str]] = []
  for i in range(len(host.lights)):
    if int(host.lights.kind[i]) in _NON_SCENE_LIGHTS:
      light_matches.append((-1, ""))
      continue
    lb_idx = int(host.lights.body[i])
    if 0 <= lb_idx < len(usd_bodies) and usd_bodies[lb_idx] in matched_bodies:
      ref = usd_bodies[lb_idx]
      light_matches.append((matched_bodies[ref], ref))
    else:
      lpath = host.lights.paths[i] if i < len(host.lights.paths) else ""
      b_anc, ref_anc = matcher.match_with_ancestors(lpath)
      if b_anc > 0:
        matched_bodies.setdefault(ref_anc, b_anc)
        light_matches.append((b_anc, ref_anc))
      else:
        light_matches.append((-1, ""))

  cam_matches: list[tuple[int, str]] = []
  for i in range(len(host.cameras)):
    cpath = host.cameras.names[i] if i < len(host.cameras.names) else ""
    b_anc, ref_anc = matcher.match_with_ancestors(cpath)
    if b_anc > 0:
      matched_bodies.setdefault(ref_anc, b_anc)
      cam_matches.append((b_anc, ref_anc))
    else:
      cam_matches.append((-1, ""))

  t_import, stage_pose = _infer_import_transform(mjd0, stage, matched_bodies, host)

  # Compute per-instance local poses in matched MuJoCo body frame (or T_import-aligned static pose)
  # and rewrite host.instances.xform to MuJoCo world coordinates at t=0.
  n = host.ninstance
  raw_xforms = np.asarray(host.instances.xform, dtype=np.float64).reshape(n, 3, 4)
  inst_rigid = xform.rigid(raw_xforms) if n else np.zeros((0, 7), dtype=np.float64)
  _, stretches = xform.polar(raw_xforms[:, :, :3]) if n else (np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))

  inst_body = np.asarray(inst_mj, dtype=np.int32)
  inst_lpos = np.zeros((n, 3), dtype=np.float32)
  inst_lrot = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
  inst_wpos = np.zeros((n, 3), dtype=np.float32)
  inst_wrot = np.broadcast_to(np.eye(3, dtype=np.float32), (n, 3, 3)).copy()
  aligned_xforms = np.empty_like(raw_xforms)

  for i in range(n):
    b = int(inst_body[i])
    if b > 0:
      ref = inst_ref_prim[i]
      p_local = _pose_mul(_pose_inv(stage_pose[ref]), inst_rigid[i])
      lpos = p_local[:3]
      lrot = _quat_to_mat3(p_local[3:])
      inst_lpos[i] = lpos.astype(np.float32)
      inst_lrot[i] = lrot.astype(np.float32)
      bpos = np.asarray(mjd0.xpos[b], dtype=np.float64)
      bmat = np.asarray(mjd0.xmat[b], dtype=np.float64).reshape(3, 3)
      wrot = bmat @ lrot
      wpos = bpos + bmat @ lpos
      inst_wpos[i] = wpos.astype(np.float32)
      inst_wrot[i] = wrot.astype(np.float32)
      aligned_xforms[i, :, :3] = wrot @ stretches[i]
      aligned_xforms[i, :, 3] = wpos
    else:
      p_world = _pose_mul(t_import, inst_rigid[i])
      wrot = _quat_to_mat3(p_world[3:])
      inst_lpos[i] = p_world[:3].astype(np.float32)
      inst_lrot[i] = wrot.astype(np.float32)
      inst_wpos[i] = inst_lpos[i]
      inst_wrot[i] = inst_lrot[i]
      aligned_xforms[i, :, :3] = wrot @ stretches[i]
      aligned_xforms[i, :, 3] = p_world[:3]

  # Align scene lights (excluding CAMERA / AMBIENT) and record body-attached local frames.
  nlight_all = len(host.lights)
  light_xforms = np.asarray(host.lights.xform, dtype=np.float64).reshape(nlight_all, 3, 4)
  light_rigid = xform.rigid(light_xforms) if nlight_all else np.zeros((0, 7), dtype=np.float64)
  aligned_lights = light_xforms.copy()
  src_lbody: list[int] = []
  src_lpos: list[np.ndarray[[3], np.dtype[np.float32]]] = []
  src_ldir: list[np.ndarray[[3], np.dtype[np.float32]]] = []
  src_laxis: list[np.ndarray[[3], np.dtype[np.float32]]] = []
  usd_bodies = host.instances.bodies.tolist()

  for i in range(nlight_all):
    kind = int(host.lights.kind[i])
    if kind in _NON_SCENE_LIGHTS:
      continue
    b, ref = light_matches[i]
    if b > 0 and ref not in stage_pose:
      b, ref = -1, ""
    is_tube = kind == int(LightKind.CYLINDER)
    if b > 0:
      p_loc = _pose_mul(_pose_inv(stage_pose[ref]), light_rigid[i])
      m_loc = _pose_to_mat34(p_loc)
      bpos = np.asarray(mjd0.xpos[b], dtype=np.float64)
      bmat = np.asarray(mjd0.xmat[b], dtype=np.float64).reshape(3, 3)
      aligned_lights[i, :, :3] = bmat @ m_loc[:, :3]
      aligned_lights[i, :, 3] = bpos + bmat @ m_loc[:, 3]
      src_lbody.append(b)
      src_lpos.append(m_loc[:, 3].astype(np.float32))
      src_ldir.append((m_loc[:, 0] if is_tube else -m_loc[:, 2]).astype(np.float32))
      src_laxis.append(m_loc[:, 0].astype(np.float32))
    else:
      p_w = _pose_mul(t_import, light_rigid[i])
      m_w = _pose_to_mat34(p_w)
      aligned_lights[i] = m_w
      src_lbody.append(-1)
      src_lpos.append(m_w[:, 3].astype(np.float32))
      src_ldir.append((m_w[:, 0] if is_tube else -m_w[:, 2]).astype(np.float32))
      src_laxis.append(m_w[:, 0].astype(np.float32))

  # Align USD cameras and bind any camera under a matched rigid body.
  ncam_usd = len(host.cameras)
  cam_xforms = np.asarray(host.cameras.xform, dtype=np.float64).reshape(ncam_usd, 3, 4)
  cam_rigid = xform.rigid(cam_xforms) if ncam_usd else np.zeros((0, 7), dtype=np.float64)
  aligned_cams = cam_xforms.copy()
  cam_body = np.full(ncam_usd, -1, dtype=np.int32)
  cam_lpos = np.zeros((ncam_usd, 3), dtype=np.float32)
  cam_lrot = np.broadcast_to(np.eye(3, dtype=np.float32), (ncam_usd, 3, 3)).copy()
  for i in range(ncam_usd):
    b_anc, ref_anc = cam_matches[i]
    if b_anc > 0 and ref_anc in stage_pose:
      p_loc = _pose_mul(_pose_inv(stage_pose[ref_anc]), cam_rigid[i])
      lrot = _quat_to_mat3(p_loc[3:])
      cam_body[i] = b_anc
      cam_lpos[i] = p_loc[:3].astype(np.float32)
      cam_lrot[i] = lrot.astype(np.float32)
      bpos = np.asarray(mjd0.xpos[b_anc], dtype=np.float64)
      bmat = np.asarray(mjd0.xmat[b_anc], dtype=np.float64).reshape(3, 3)
      aligned_cams[i, :, :3] = bmat @ lrot
      aligned_cams[i, :, 3] = bpos + bmat @ p_loc[:3]
    else:
      p_w = _pose_mul(t_import, cam_rigid[i])
      wrot = _quat_to_mat3(p_w[3:])
      cam_lpos[i] = p_w[:3].astype(np.float32)
      cam_lrot[i] = wrot.astype(np.float32)
      aligned_cams[i, :, :3] = wrot
      aligned_cams[i, :, 3] = p_w[:3]

  inst_arr = host.instances.arrays()
  inst_arr["xform"] = aligned_xforms.astype(np.float32)
  light_arr = host.lights.arrays()
  light_arr["xform"] = aligned_lights.astype(np.float32)
  cam_arr = host.cameras.arrays()
  cam_arr["xform"] = aligned_cams.astype(np.float32)
  aligned_host = dataclasses.replace(
    host,
    instances=Instances.from_arrays(inst_arr),
    lights=Lights.from_arrays(light_arr),
    cameras=Cameras.from_arrays(cam_arr),
  )

  n_src_l = len(src_lbody)
  bridge = UsdBridge(
    import_transform=t_import,
    matched_bodies=matched_bodies,
    instance_body=inst_body,
    instance_local_pos=inst_lpos,
    instance_local_rot=inst_lrot,
    instance_world_pos=inst_wpos,
    instance_world_rot=inst_wrot,
    light_body=np.asarray(src_lbody, dtype=np.int32),
    light_local_pos=np.asarray(src_lpos, dtype=np.float32).reshape(n_src_l, 3),
    light_local_dir=np.asarray(src_ldir, dtype=np.float32).reshape(n_src_l, 3),
    light_local_axis=np.asarray(src_laxis, dtype=np.float32).reshape(n_src_l, 3),
    usd_camera_body=cam_body,
    usd_camera_local_pos=cam_lpos,
    usd_camera_local_rot=cam_lrot,
    mjd0_xpos=np.asarray(mjd0.xpos, dtype=np.float64).copy(),
    mjd0_xmat=np.asarray(mjd0.xmat, dtype=np.float64).reshape(mjm.nbody, 3, 3).copy(),
    mjd0_cam_xpos=np.asarray(mjd0.cam_xpos, dtype=np.float32).copy() if mjm.ncam > 0 else None,
    mjd0_cam_xmat=np.asarray(mjd0.cam_xmat, dtype=np.float32).reshape(mjm.ncam, 3, 3).copy() if mjm.ncam > 0 else None,
  )
  return aligned_host, bridge


@wp.kernel
def _mjw_usd_poses(
  # Data in:
  body_xpos: wp.array2d[wp.vec3],
  body_xmat: wp.array2d[wp.mat33],
  # Model:
  columns: wp.array1d[wp.int32],
  inst_body: wp.array1d[wp.int32],
  local_pos: wp.array1d[wp.vec3],
  local_rot: wp.array1d[wp.mat33],
  # Out:
  out_pos: wp.array2d[wp.vec3],
  out_rot: wp.array2d[wp.mat33],
) -> None:
  """Writes batched `(nworld, ncolumn)` USD instance poses from MuJoCo Warp body transforms."""
  w, c = wp.tid()
  inst = columns[c]
  b = inst_body[inst]
  if b >= 0:
    bp = body_xpos[w, b]
    br = body_xmat[w, b]
    out_pos[w, c] = bp + br @ local_pos[inst]
    out_rot[w, c] = br @ local_rot[inst]
  else:
    out_pos[w, c] = local_pos[inst]
    out_rot[w, c] = local_rot[inst]


@wp.kernel
def _mjw_usd_shared_poses(
  # Data in:
  body_xpos: wp.array2d[wp.vec3],
  body_xmat: wp.array2d[wp.mat33],
  # Model:
  ids: wp.array1d[wp.int32],
  inst_body: wp.array1d[wp.int32],
  local_pos: wp.array1d[wp.vec3],
  local_rot: wp.array1d[wp.mat33],
  # Out:
  out_pos: wp.array1d[wp.vec3],
  out_rot: wp.array1d[wp.mat33],
) -> None:
  """Writes shared `(nshared,)` USD instance poses from world 0 of MuJoCo Warp body transforms."""
  k = wp.tid()
  inst = ids[k]
  b = inst_body[inst]
  if b >= 0:
    bp = body_xpos[0, b]
    br = body_xmat[0, b]
    out_pos[k] = bp + br @ local_pos[inst]
    out_rot[k] = br @ local_rot[inst]
  else:
    out_pos[k] = local_pos[inst]
    out_rot[k] = local_rot[inst]


@wp.kernel
def _mjw_usd_lights(
  # Data in:
  body_xpos: wp.array2d[wp.vec3],
  body_xmat: wp.array2d[wp.mat33],
  # Model:
  light_body: wp.array1d[wp.int32],
  local_pos: wp.array1d[wp.vec3],
  local_dir: wp.array1d[wp.vec3],
  local_axis: wp.array1d[wp.vec3],
  # Out:
  out_pos: wp.array2d[wp.vec3],
  out_dir: wp.array2d[wp.vec3],
  out_axis: wp.array2d[wp.vec3],
) -> None:
  """Updates batched `(nworld, nlight)` UsdLux light poses attached to MuJoCo bodies."""
  w, l = wp.tid()
  b = light_body[l]
  if b >= 0:
    bp = body_xpos[w, b]
    br = body_xmat[w, b]
    out_pos[w, l] = bp + br @ local_pos[l]
    out_dir[w, l] = br @ local_dir[l]
    out_axis[w, l] = br @ local_axis[l]
  else:
    out_pos[w, l] = local_pos[l]
    out_dir[w, l] = local_dir[l]
    out_axis[w, l] = local_axis[l]


@wp.kernel
def _mjw_usd_cameras(
  # Data in:
  mjm_cam_pos: wp.array2d[wp.vec3],
  mjm_cam_rot: wp.array2d[wp.mat33],
  body_xpos: wp.array2d[wp.vec3],
  body_xmat: wp.array2d[wp.mat33],
  # Model:
  ncam_mjm: wp.int32,
  usd_cam_body: wp.array1d[wp.int32],
  usd_local_pos: wp.array1d[wp.vec3],
  usd_local_rot: wp.array1d[wp.mat33],
  # Out:
  out_pos: wp.array2d[wp.vec3],
  out_rot: wp.array2d[wp.mat33],
) -> None:
  """Merges MuJoCo cameras (`0..ncam_mjm-1`) and USD cameras (`ncam_mjm..`) into one table."""
  w, c = wp.tid()
  if c < ncam_mjm:
    out_pos[w, c] = mjm_cam_pos[w, c]
    out_rot[w, c] = mjm_cam_rot[w, c]
    return
  u = c - ncam_mjm
  b = usd_cam_body[u]
  if b >= 0:
    bp = body_xpos[w, b]
    br = body_xmat[w, b]
    out_pos[w, c] = bp + br @ usd_local_pos[u]
    out_rot[w, c] = br @ usd_local_rot[u]
  else:
    out_pos[w, c] = usd_local_pos[u]
    out_rot[w, c] = usd_local_rot[u]


@final
class MjwUsdBinding(Binding[mjw.Data]):
  """`Binding[mjw.Data]` driving a USD-loaded `GpuScene` from MuJoCo Warp physics state.

  - `writes_poses = True`, `scaled_poses = False` (USD scales are baked into meshes on upload so
    all runtime transforms are pure rigid `(pos, R)`).
  - Static USD scenery (unmatched prims or world-body prims) is shared across all worlds.
  - Dynamic USD instances, body-attached `UsdLux` lights, and merged MuJoCo + USD cameras update
    on the GPU via graph-capturable Warp kernels with zero host sync per frame.
  """

  writes_poses: ClassVar[bool] = True
  scaled_poses: ClassVar[bool] = False
  color_rule: ClassVar[ColorRule] = ColorRule.TINT

  def __init__(  # noqa: PLR0915  # device binding table setup
    self,
    mjm: mujoco.MjModel,
    m: mjw.Model,
    bridge: UsdBridge,
    d: mjw.Data | None = None,
    *,
    device: wp.Device,
  ) -> None:
    """Initializes device pose/light/camera binding tables on `device`."""
    self.mjm: mujoco.MjModel = mjm
    self.m: mjw.Model = m
    self.bridge: UsdBridge = bridge
    self.device: wp.Device = device
    self._moving_body: Mask[int] = moving_bodies(mjm, m, d)
    self._ncam_mjm: int = mjm.ncam
    self._ncam_usd: int = len(bridge.usd_camera_body)

    self._inst_body = wp.array(bridge.instance_body, dtype=wp.int32, device=device)
    self._inst_lpos = wp.array(bridge.instance_local_pos, dtype=wp.vec3, device=device)
    self._inst_lrot = wp.array(bridge.instance_local_rot, dtype=wp.mat33, device=device)

    if bridge.mjd0_xpos is not None and bridge.mjd0_xmat is not None:
      self._mjd0_xpos: np.ndarray[[int, 3], np.dtype[np.float64]] = bridge.mjd0_xpos
      self._mjd0_xmat: np.ndarray[[int, 3, 3], np.dtype[np.float64]] = bridge.mjd0_xmat
      cam_xpos0 = bridge.mjd0_cam_xpos
      cam_xmat0 = bridge.mjd0_cam_xmat
    else:
      mjd0 = mujoco.MjData(mjm)
      mujoco.mj_forward(mjm, mjd0)
      self._mjd0_xpos = np.asarray(mjd0.xpos, dtype=np.float64).copy()
      self._mjd0_xmat = np.asarray(mjd0.xmat, dtype=np.float64).reshape(mjm.nbody, 3, 3).copy()
      cam_xpos0 = np.asarray(mjd0.cam_xpos, dtype=np.float32).copy() if mjm.ncam > 0 else None
      cam_xmat0 = np.asarray(mjd0.cam_xmat, dtype=np.float32).reshape(mjm.ncam, 3, 3).copy() if mjm.ncam > 0 else None

    self._light_body_host: np.ndarray[[int], np.dtype[np.int32]] = bridge.light_body
    self._moving_light_ids: tuple[int, ...] = ()
    self._has_moving_lights: bool = False
    self._light_body: wp.array[wp.int32, [int]] = wp.zeros(0, dtype=wp.int32, device=device)
    self._light_lpos: wp.array[wp.vec3, [int]] = wp.zeros(0, dtype=wp.vec3, device=device)
    self._light_ldir: wp.array[wp.vec3, [int]] = wp.zeros(0, dtype=wp.vec3, device=device)
    self._light_laxis: wp.array[wp.vec3, [int]] = wp.zeros(0, dtype=wp.vec3, device=device)
    self._light_t0_pos: wp.array[wp.vec3, [int, int]] | None = None
    self._light_t0_dir: wp.array[wp.vec3, [int, int]] | None = None
    self._light_t0_axis: wp.array[wp.vec3, [int, int]] | None = None
    self._set_lights(
      bridge.light_body,
      bridge.light_local_pos,
      bridge.light_local_dir,
      bridge.light_local_axis,
    )

    self._cam_body = wp.array(bridge.usd_camera_body, dtype=wp.int32, device=device)
    self._cam_lpos = wp.array(bridge.usd_camera_local_pos, dtype=wp.vec3, device=device)
    self._cam_lrot = wp.array(bridge.usd_camera_local_rot, dtype=wp.mat33, device=device)

    # Pre-allocated (1, 1) dummy camera buffers for mjm.ncam == 0 (0 allocs in write_tables).
    self._dummy_cam_pos: wp.array[wp.vec3, [int, int]] = wp.zeros((1, 1), dtype=wp.vec3, device=device)
    self._dummy_cam_rot: wp.array[wp.mat33, [int, int]] = wp.zeros((1, 1), dtype=wp.mat33, device=device)

    # Pre-computed t=0 merged (MuJoCo + USD) camera world poses for sim=None and gpu.tables.
    self._cam_t0_pos: wp.array[wp.vec3, [int, int]] | None = None
    self._cam_t0_rot: wp.array[wp.mat33, [int, int]] | None = None
    ncam_total = self._ncam_mjm + self._ncam_usd
    if ncam_total > 0:
      cpos0 = np.zeros((1, ncam_total, 3), dtype=np.float32)
      crot0 = np.broadcast_to(np.eye(3, dtype=np.float32), (1, ncam_total, 3, 3)).copy()
      if self._ncam_mjm > 0 and cam_xpos0 is not None and cam_xmat0 is not None:
        cpos0[0, : self._ncam_mjm] = cam_xpos0
        crot0[0, : self._ncam_mjm] = cam_xmat0
      for u in range(self._ncam_usd):
        c = self._ncam_mjm + u
        b = int(bridge.usd_camera_body[u])
        if b >= 0:
          cpos0[0, c] = (self._mjd0_xpos[b] + self._mjd0_xmat[b] @ bridge.usd_camera_local_pos[u]).astype(np.float32)
          crot0[0, c] = (self._mjd0_xmat[b] @ bridge.usd_camera_local_rot[u]).astype(np.float32)
        else:
          cpos0[0, c] = bridge.usd_camera_local_pos[u]
          crot0[0, c] = bridge.usd_camera_local_rot[u]
      self._cam_t0_pos = wp.array(cpos0, dtype=wp.vec3, device=device)
      self._cam_t0_rot = wp.array(crot0, dtype=wp.mat33, device=device)

    # Cached per-Renderer column index maps (`id(poses) -> columns`).
    self._col_arrays: dict[int, wp.array[wp.int32, [int]]] = {}
    # Cached per-nworld light and merged camera output tables (allocated once per nworld).
    self._light_out: _LightOut | None = None
    self._cam_out: _CamOut | None = None
    if d is not None:
      self._ensure_tables(d.nworld)

  def _set_lights[NLight: IntVar](
    self,
    light_body: np.ndarray[[NLight], np.dtype[np.int32]],
    light_lpos: np.ndarray[[NLight, 3], np.dtype[np.float32]],
    light_ldir: np.ndarray[[NLight, 3], np.dtype[np.float32]],
    light_laxis: np.ndarray[[NLight, 3], np.dtype[np.float32]],
    *,
    t0_pos: wp.array[wp.vec3, [int, int]] | None = None,
    t0_dir: wp.array[wp.vec3, [int, int]] | None = None,
    t0_axis: wp.array[wp.vec3, [int, int]] | None = None,
  ) -> None:
    """Uploads body-local light tables and `t=0` world light poses to `self.device`."""
    self._light_body_host = light_body
    self._moving_light_ids = tuple(i for i, b in enumerate(light_body.tolist()) if b > 0 and self._moving_body[b])
    self._has_moving_lights = len(self._moving_light_ids) > 0
    self._light_body = wp.array(light_body, dtype=wp.int32, device=self.device)
    self._light_lpos = wp.array(light_lpos, dtype=wp.vec3, device=self.device)
    self._light_ldir = wp.array(light_ldir, dtype=wp.vec3, device=self.device)
    self._light_laxis = wp.array(light_laxis, dtype=wp.vec3, device=self.device)
    nlight = len(light_body)
    if nlight == 0:
      self._light_t0_pos = self._light_t0_dir = self._light_t0_axis = None
    elif t0_pos is not None and t0_dir is not None and t0_axis is not None:
      self._light_t0_pos, self._light_t0_dir, self._light_t0_axis = t0_pos, t0_dir, t0_axis
    else:
      wpos = np.empty((1, nlight, 3), dtype=np.float32)
      wdir = np.empty((1, nlight, 3), dtype=np.float32)
      waxis = np.empty((1, nlight, 3), dtype=np.float32)
      for i in range(nlight):
        b = int(light_body[i])
        if b >= 0:
          wpos[0, i] = (self._mjd0_xpos[b] + self._mjd0_xmat[b] @ light_lpos[i]).astype(np.float32)
          wdir[0, i] = (self._mjd0_xmat[b] @ light_ldir[i]).astype(np.float32)
          waxis[0, i] = (self._mjd0_xmat[b] @ light_laxis[i]).astype(np.float32)
        else:
          wpos[0, i] = light_lpos[i]
          wdir[0, i] = light_ldir[i]
          waxis[0, i] = light_laxis[i]
      self._light_t0_pos = wp.array(wpos, dtype=wp.vec3, device=self.device)
      self._light_t0_dir = wp.array(wdir, dtype=wp.vec3, device=self.device)
      self._light_t0_axis = wp.array(waxis, dtype=wp.vec3, device=self.device)

  def _sync_gpu_scene(self, gpu: GpuScene[mjw.Data]) -> None:
    """Aligns light tables to `gpu.source_lights` (including emissive panel lights appended during
    `upload`) and keeps `gpu.tables['camera.pos'/'camera.rot']` aligned with merged cameras."""
    n_gpu = gpu.source_lights
    n_bridge = len(self._light_body_host)
    if n_gpu > 0:
      g_pos_wp = gpu.tables["light.pos"]
      g_dir_wp = gpu.tables["light.dir"]
      g_axis_wp = gpu.tables["light.axis"]
      if n_gpu != n_bridge:
        g_pos = np.asarray(host_copy(g_pos_wp)[0], dtype=np.float64).reshape(n_gpu, 3)
        g_dir = np.asarray(host_copy(g_dir_wp)[0], dtype=np.float64).reshape(n_gpu, 3)
        g_axis = np.asarray(host_copy(g_axis_wp)[0], dtype=np.float64).reshape(n_gpu, 3)
        lbody = np.full(n_gpu, -1, dtype=np.int32)
        lpos = g_pos.astype(np.float32)
        ldir = g_dir.astype(np.float32)
        laxis = g_axis.astype(np.float32)
        shared = min(n_bridge, n_gpu)
        lbody[:shared] = self._light_body_host[:shared]
        for j in range(shared, n_gpu):
          inst_id = int(gpu.light_instance[j]) if j < len(gpu.light_instance) else -1
          if 0 <= inst_id < len(self.bridge.instance_body) and self.bridge.instance_body[inst_id] > 0:
            lbody[j] = int(self.bridge.instance_body[inst_id])
        for j in range(n_gpu):
          b = int(lbody[j])
          if b > 0:
            bpos = self._mjd0_xpos[b]
            bmat_t = self._mjd0_xmat[b].T
            lpos[j] = (bmat_t @ (g_pos[j] - bpos)).astype(np.float32)
            ldir[j] = (bmat_t @ g_dir[j]).astype(np.float32)
            laxis[j] = (bmat_t @ g_axis[j]).astype(np.float32)
        self.bridge = dataclasses.replace(
          self.bridge,
          light_body=lbody,
          light_local_pos=lpos,
          light_local_dir=ldir,
          light_local_axis=laxis,
        )
        prev_nw = self._light_out[0] if self._light_out is not None else None
        self._light_out = None
        self._set_lights(lbody, lpos, ldir, laxis, t0_pos=g_pos_wp, t0_dir=g_dir_wp, t0_axis=g_axis_wp)
        if prev_nw is not None:
          self._ensure_tables(prev_nw)
      else:
        self._light_t0_pos, self._light_t0_dir, self._light_t0_axis = g_pos_wp, g_dir_wp, g_axis_wp
    gpu.cameras = _merge_cameras(self.mjm, gpu.cameras)
    if self._cam_t0_pos is not None and self._cam_t0_rot is not None:
      gpu.tables["camera.pos"] = self._cam_t0_pos
      gpu.tables["camera.rot"] = self._cam_t0_rot

  def _ensure_tables(self, nworld: int) -> None:
    """Pre-allocates per-world light and camera tables for `nworld` (once, before capture)."""
    nlight = len(self._light_body_host)
    if self._has_moving_lights and nlight > 0 and (self._light_out is None or self._light_out[0] != nworld):
      self._light_out = (
        nworld,
        wp.zeros((nworld, nlight), dtype=wp.vec3, device=self.device),
        wp.zeros((nworld, nlight), dtype=wp.vec3, device=self.device),
        wp.zeros((nworld, nlight), dtype=wp.vec3, device=self.device),
      )
    ncam_total = self._ncam_mjm + self._ncam_usd
    if self._ncam_usd > 0 and ncam_total > 0 and (self._cam_out is None or self._cam_out[0] != nworld):
      self._cam_out = (
        nworld,
        wp.zeros((nworld, ncam_total), dtype=wp.vec3, device=self.device),
        wp.zeros((nworld, ncam_total), dtype=wp.mat33, device=self.device),
      )

  @override
  def nworld(self, sim: mjw.Data | None) -> int | None:
    """World count of `sim`."""
    return None if sim is None else sim.nworld

  @override
  def dynamic(self, ninstance: int) -> Mask[int]:
    """`(ninstance,)` bool: USD instances bound to a moving MuJoCo body."""
    body = self.bridge.instance_body[:ninstance]
    valid = body > 0
    out = np.zeros(ninstance, dtype=bool)
    out[valid] = self._moving_body[body[valid]]
    return out

  @override
  def moving_lights(self) -> tuple[int, ...]:
    """USD lights attached to moving MuJoCo bodies."""
    return self._moving_light_ids

  @override
  def sources(self, sim: mjw.Data | None) -> dict[str, AnyDeviceArray]:
    """Per-call `mjw.Data` arrays read by our GPU kernels (checked by captured graphs)."""
    if sim is None:
      return {}
    out: dict[str, AnyDeviceArray] = {"xpos": sim.xpos, "xmat": sim.xmat}
    if self._ncam_mjm > 0:
      out["cam_xpos"] = sim.cam_xpos
      out["cam_xmat"] = sim.cam_xmat
    return out

  @override
  def slots(self, sim: mjw.Data | None) -> Slots:
    """Slot arrays for `sim`, or declared live `t=0` tables when `sim is None` (no device work)."""
    out: dict[str, AnyDeviceArray] = {}
    if sim is None:
      if (
        self._has_moving_lights
        and self._light_t0_pos is not None
        and self._light_t0_dir is not None
        and self._light_t0_axis is not None
      ):
        out["light.pos"] = self._light_t0_pos
        out["light.dir"] = self._light_t0_dir
        out["light.axis"] = self._light_t0_axis
      if self._cam_t0_pos is not None and self._cam_t0_rot is not None:
        out["camera.pos"] = self._cam_t0_pos
        out["camera.rot"] = self._cam_t0_rot
      return cast("Slots", out)
    self._ensure_tables(sim.nworld)
    if self._light_out is not None and self._light_out[0] == sim.nworld:
      _, lpos, ldir, laxis = self._light_out
      out["light.pos"] = lpos
      out["light.dir"] = ldir
      out["light.axis"] = laxis
    if self._ncam_usd > 0:
      if self._cam_out is not None and self._cam_out[0] == sim.nworld:
        _, cpos, crot = self._cam_out
        out["camera.pos"] = cpos
        out["camera.rot"] = crot
    elif self._ncam_mjm > 0:
      out["camera.pos"] = sim.cam_xpos
      out["camera.rot"] = sim.cam_xmat
    return cast("Slots", out)

  @override
  def allocate[NWorld: IntVar, NColumn: IntVar](
    self, nworld: Int[NWorld], columns: Ids[NColumn], *, device: wp.Device
  ) -> PoseBuffers[NWorld, NColumn]:
    """Allocates `(nworld, ncolumn)` pose buffers initialized to `t=0` world poses."""
    self._ensure_tables(int(nworld))
    cols = np.asarray(columns, dtype=np.int32)
    ncol = len(cols)
    pos = wp.zeros((nworld, ncol), dtype=wp.vec3, device=device)
    rot = wp.zeros((nworld, ncol), dtype=wp.mat33, device=device)
    if ncol > 0:
      pos.assign(np.broadcast_to(self.bridge.instance_world_pos[cols], (int(nworld), ncol, 3)).copy())
      rot.assign(np.broadcast_to(self.bridge.instance_world_rot[cols], (int(nworld), ncol, 3, 3)).copy())
    bufs = PoseBuffers(pos=pos, rot=rot)
    key = id(bufs)
    self._col_arrays[key] = wp.array(cols, dtype=wp.int32, device=device)
    weakref.finalize(bufs.pos, self._col_arrays.pop, key, None)
    return bufs

  @override
  def write_tables(self, sim: mjw.Data | None) -> None:
    """Updates body-attached `UsdLux` lights and merged cameras from `sim` on the device."""
    if sim is None:
      return
    nw = sim.nworld
    self._ensure_tables(nw)
    if self._light_out is not None and self._has_moving_lights:
      _, lpos, ldir, laxis = self._light_out
      wp.launch(
        _mjw_usd_lights,
        dim=(nw, lpos.shape[1]),
        inputs=[sim.xpos, sim.xmat, self._light_body, self._light_lpos, self._light_ldir, self._light_laxis],
        outputs=[lpos, ldir, laxis],
        device=self.device,
      )
    if self._cam_out is not None and self._ncam_usd > 0:
      _, cpos, crot = self._cam_out
      mjm_pos = sim.cam_xpos if self._ncam_mjm > 0 else self._dummy_cam_pos
      mjm_rot = sim.cam_xmat if self._ncam_mjm > 0 else self._dummy_cam_rot
      wp.launch(
        _mjw_usd_cameras,
        dim=(nw, cpos.shape[1]),
        inputs=[mjm_pos, mjm_rot, sim.xpos, sim.xmat, self._ncam_mjm, self._cam_body, self._cam_lpos, self._cam_lrot],
        outputs=[cpos, crot],
        device=self.device,
      )

  @override
  def write[NWorld: IntVar, NColumn: IntVar](self, poses: PoseBuffers[NWorld, NColumn], sim: mjw.Data | None) -> None:
    """Writes batched `(nworld, ncolumn)` poses from `sim.xpos` / `sim.xmat` in one GPU kernel."""
    if sim is None or poses.pos.shape[1] == 0:
      return
    cols = self._col_arrays.get(id(poses))
    if cols is None:
      raise RuntimeError("MjwUsdBinding.write called with PoseBuffers not created by allocate()")
    wp.launch(
      _mjw_usd_poses,
      dim=(sim.nworld, poses.pos.shape[1]),
      inputs=[sim.xpos, sim.xmat, cols, self._inst_body, self._inst_lpos, self._inst_lrot],
      outputs=[poses.pos, poses.rot],
      device=self.device,
    )

  @override
  def write_shared[NShared: IntVar](
    self, ids: Ids[NShared], *, pos: wp.array[wp.vec3, [NShared]], rot: wp.array[wp.mat33, [NShared]], sim: mjw.Data | None
  ) -> None:
    """Writes static / shared USD instances' world poses (device kernel when `sim` is given)."""
    idx = np.asarray(ids, dtype=np.int32)
    if len(idx) == 0:
      return
    if sim is not None:
      ids_dev = wp.array(idx, dtype=wp.int32, device=self.device)
      wp.launch(
        _mjw_usd_shared_poses,
        dim=len(idx),
        inputs=[sim.xpos, sim.xmat, ids_dev, self._inst_body, self._inst_lpos, self._inst_lrot],
        outputs=[pos, rot],
        device=self.device,
      )
    else:
      pos.assign(self.bridge.instance_world_pos[idx])
      rot.assign(self.bridge.instance_world_rot[idx])


def _mjm_cameras(mjm: mujoco.MjModel) -> dict[str, CameraSpec]:
  """Builds `CameraSpec` entries for MuJoCo cameras `0..mjm.ncam-1` in id order."""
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


def _merge_cameras(mjm: mujoco.MjModel, usd_cameras: Mapping[str, CameraSpec]) -> dict[str, CameraSpec]:
  """Merges MuJoCo cameras (`0..mjm.ncam-1`) with non-colliding USD cameras (suffixed if needed)."""
  merged: dict[str, CameraSpec] = _mjm_cameras(mjm)
  for name, spec in usd_cameras.items():
    key = name
    while key in merged:
      key = f"{key}#usd"
    merged[key] = dataclasses.replace(spec, mount=key)
  return merged


def usd_binding(
  mjm: mujoco.MjModel,
  m: mjw.Model,
  bridge: UsdBridge,
  d: mjw.Data | None = None,
  *,
  device: wp.Device | str | None = None,
) -> MjwUsdBinding:
  """Creates an `MjwUsdBinding` driving `bridge` from MuJoCo Warp physics state."""
  dev = wp.get_device(m.geom_type.device if device is None else device)
  return MjwUsdBinding(mjm, m, bridge, d, device=dev)


def from_usd(  # noqa: PLR0913  # model, stage, data and keyword-only options
  mjm: mujoco.MjModel,
  m: mjw.Model,
  stage: StageSource,
  d: mjw.Data | None = None,
  *,
  options: SceneOptions = DEFAULT_SCENE_OPTIONS,
  usd: usd_options.Options = usd_options.DEFAULT_OPTIONS,
  lighting: Lighting | None = None,
  cache: str | os.PathLike[str] | bool | None = True,
  body_map: Mapping[str, str | int] | None = None,
) -> GpuScene[mjw.Data]:
  """Builds a `GpuScene[mjw.Data]` with full OpenUSD visual fidelity driven by MuJoCo Warp physics.

  Merges MuJoCo cameras (indices `0..mjm.ncam-1`, compatible with `mjlab` `camera_idx`) with any
  authored `UsdGeom.Camera` prims from `stage`.
  """
  device = m.geom_type.device
  host, bridge = load_usd(mjm, stage, options=options, usd=usd, lighting=lighting, cache=cache, body_map=body_map)
  binding = usd_binding(mjm, m, bridge, d, device=device)
  gpu = upload(host, device=device, binding=binding, options=options)
  binding._sync_gpu_scene(gpu)
  return gpu
