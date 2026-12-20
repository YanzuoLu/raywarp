"""Scripted pick-and-place for the Franka Panda demos: each world's arm reaches one of the scene's
small free bodies, grasps it, lifts it, carries it to a free spot on the floor, sets it down and
returns home.

The tool centre point moves on straight lines with minimum-jerk timing (zero velocity and
acceleration at both ends); each frame's joints are damped-least-squares inverse kinematics of
that point on MuJoCo's Jacobian, the hand pointing down, warm-started from the previous frame.
While carried, a body follows the hand. An episode is planned once per (body, spot) on the host
and replayed by every world from its own start time; `PickPlace.pose(d, t)` writes the poses of
every world into MuJoCo Warp data and runs its kinematics and camera / light poses (no physics:
the motion is exact).
"""

from __future__ import annotations

import dataclasses
import math

import mujoco
import mujoco_warp as mjw
import numpy as np

FPS = 30
HOME = (0.0, -0.35, 0.0, -2.3, 0.0, 1.95, 0.785)  # a ready pose: hand forward and down, elbow up
TCP = 0.1034  # the hand body to the fingertips' centre, along the hand's z [m]
OPEN = 0.04  # finger travel, open [m]
SPEED = 0.3  # tool centre point transit speed [m/s]
CLEAR = 0.14  # approach / retreat height over the grasp [m]
VMAX = 1.6  # joint speed cap [rad/s]: an unhurried motion, below the Panda's 2.2-2.6 rad/s
SPOTS = ((0.35, -0.3), (0.3, 0.3), (0.72, -0.28), (0.75, 0.28))  # free floor spots near the base


@dataclasses.dataclass(frozen=True)
class Track:
  """One episode at FPS: robot coordinates (n, 9), the body's free-joint pose (n, 7: position,
  quaternion w x y z) and its qpos address."""

  q: np.ndarray
  body: np.ndarray
  adr: int


def _min_jerk(s: float) -> float:
  s = min(max(s, 0.0), 1.0)
  return s * s * s * (10 - 15 * s + 6 * s * s)


class _Arm:
  """The Panda's host kinematics and inverse kinematics on the scene's own model."""

  def __init__(self, mjm: mujoco.MjModel) -> None:
    self.m, self.d = mjm, mujoco.MjData(mjm)
    self.hand = mjm.body("hand").id
    self.lo, self.hi = mjm.jnt_range[:7].T
    self.jacp, self.jacr = np.zeros((3, mjm.nv)), np.zeros((3, mjm.nv))
    # The hand pointing down, its fingers' axis (y) at the home pose's yaw snapped to a box face.
    _, rot = self.fk(np.asarray(HOME))
    yaw = round(math.atan2(rot[1, 1], rot[0, 1]) / (math.pi / 2)) * math.pi / 2
    y, z = np.array([math.cos(yaw), math.sin(yaw), 0.0]), np.array([0.0, 0.0, -1.0])
    self.down = np.stack([np.cross(y, z), y, z], axis=1)

  def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(tool centre point, hand rotation) of arm joints q (7,)."""
    self.d.qpos[:7] = q
    mujoco.mj_kinematics(self.m, self.d)
    mujoco.mj_comPos(self.m, self.d)
    rot = self.d.xmat[self.hand].reshape(3, 3).copy()
    return self.d.xpos[self.hand] + rot[:, 2] * TCP, rot

  def ik(self, pos: np.ndarray, q0: np.ndarray) -> np.ndarray:
    """Joints putting the tool centre point at `pos`, the hand pointing down: damped least squares,
    a small pull towards HOME in the null space, the joint limits."""
    q = q0.copy()
    for _ in range(60):
      p, rot = self.fk(q)
      r = self.down @ rot.T
      angle = math.acos(min(max((np.trace(r) - 1) / 2, -1.0), 1.0))
      axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
      rotvec = axis * (angle / (2 * math.sin(angle))) if 1e-6 < angle < math.pi - 1e-4 else 0.5 * axis
      err = np.concatenate([pos - p, 0.5 * rotvec])
      if np.linalg.norm(err[:3]) < 2e-4 and np.linalg.norm(err[3:]) < 2e-3:
        break
      mujoco.mj_jac(self.m, self.d, self.jacp, self.jacr, p, self.hand)
      jac = np.vstack([self.jacp[:, :7], self.jacr[:, :7]])
      inv = jac.T @ np.linalg.inv(jac @ jac.T + 4e-4 * np.eye(6))
      q = np.clip(q + inv @ err + (np.eye(7) - inv @ jac) @ (0.1 * (np.asarray(HOME) - q)), self.lo, self.hi)
    return q


def _plan(arm: _Arm, centre: np.ndarray, half: float, place: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
  """(n, 9) robot coordinates and (n, 3) body centres of picking the body at `centre` (half
  width `half`) and placing it at `place`."""
  q = np.asarray(HOME, float)
  home, _ = arm.fk(q)
  grasp = centre.copy()
  put = np.array([place[0], place[1], centre[2] + 0.001])
  up = np.array([0.0, 0.0, CLEAR])
  hold = half - 0.0005
  # (tool centre point, finger travel, seconds, carried)
  steps = [
    (grasp + up, OPEN, None, False),
    (grasp, OPEN, 0.6, False),
    (grasp, hold, 0.4, False),
    (grasp + up, hold, 0.6, True),
    (put + up, hold, None, True),
    (put, hold, 0.6, True),
    (put, OPEN, 0.35, False),
    (put + up, OPEN, 0.5, False),
    (home, OPEN, None, False),
  ]
  qs, centres, pos, grip, body = [], [], home, OPEN, centre.copy()
  for target, g, seconds, carried in steps:
    n = max(1, round(FPS * (seconds or max(float(np.linalg.norm(target - pos)) / SPEED, 0.7))))
    while True:  # stretched until no joint turns faster than VMAX
      seg = [q]
      for k in range(1, n + 1):
        seg.append(arm.ik(pos + (target - pos) * _min_jerk(k / n), seg[-1]))
      speed = float(np.abs(np.diff(seg, axis=0)).max()) * FPS
      if speed <= VMAX:
        break
      n = math.ceil(n * speed / VMAX * 1.05)
    offset = body - pos
    for k, qk in enumerate(seg[1:], 1):
      if carried:
        body = arm.fk(qk)[0] + offset
      finger = grip + (g - grip) * _min_jerk(k / n)
      qs.append(np.array([*qk, finger, finger]))
      centres.append(body.copy())
    q, pos, grip = seg[-1], target, g
  return np.asarray(qs), np.asarray(centres)


class PickPlace:
  """Pick-and-place episodes of a Panda MJCF scene (a `hand` body, 7 arm joints and 2 fingers
  first in qpos) over `nworld` worlds: world w picks free body w mod (count) and puts it on a free
  spot, starting up to `spread` s after world 0."""

  def __init__(self, mjm: mujoco.MjModel, nworld: int, spread: float = 1.6, seed: int = 3) -> None:
    arm = _Arm(mjm)
    host = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, host)
    self.rest = host.qpos.copy()
    self.rest[:9] = (*HOME, OPEN, OPEN)
    bodies = []
    for j in np.flatnonzero(mjm.jnt_type == mujoco.mjtJoint.mjJNT_FREE):
      b = int(mjm.jnt_bodyid[j])
      geom = int(mjm.body_geomadr[b])
      half = float(mjm.geom_size[geom][:2].min()) if mjm.geom_type[geom] == mujoco.mjtGeom.mjGEOM_BOX else 1.0
      if half <= 0.03:  # fits between the fingers
        bodies.append((int(mjm.jnt_qposadr[j]), half))
    rng = np.random.default_rng(seed)
    plans: dict[tuple[int, int], Track] = {}
    self.worlds: list[tuple[Track, float]] = []
    for w in range(nworld):
      adr, half = bodies[w % len(bodies)]
      centre = self.rest[adr : adr + 3]
      spots = [k for k, s in enumerate(SPOTS) if math.dist(s, centre[:2]) > 0.15]
      spot = spots[0] if w == 0 else spots[int(rng.integers(len(spots)))]
      if (adr, spot) not in plans:
        q, c = _plan(arm, centre.copy(), half, SPOTS[spot])
        quat = np.tile(self.rest[adr + 3 : adr + 7], (len(c), 1))
        plans[adr, spot] = Track(q, np.hstack([c, quat]), adr)
      self.worlds.append((plans[adr, spot], 0.0 if w == 0 else float(rng.uniform(0.0, spread))))

  def pose(self, m: mjw.Model, d: mjw.Data, t: float) -> None:
    """Every world at episode time `t` [s] (before its start: home; after its end: the end)."""
    qpos = np.tile(self.rest, (len(self.worlds), 1))
    for w, (tr, start) in enumerate(self.worlds):
      k = min(max(round((t - start) * FPS), 0), len(tr.q) - 1)
      qpos[w, :9] = tr.q[k]
      qpos[w, tr.adr : tr.adr + 7] = tr.body[k]
    d.qpos.assign(qpos.astype(np.float32))
    mjw.kinematics(m, d)
    mjw.com_pos(m, d)
    mjw.camlight(m, d)  # MJCF cameras and lights (a renderer reading the model's cameras needs them)
