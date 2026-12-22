"""Per-world relighting of one shared GI volume: the GI of continuous domain randomisation.

When the worlds' radiance inputs (materials, lights, environment) are mostly distinct, one probe
volume per world would cost its maps and ambient cube per world (0.8-2.7 GB at 512 worlds) and a
full re-bake per reset world (about a frame per world). Instead every world reads the shared
volume, baked once with world 0's inputs, times its own tint (`probes.RelightField`): an RGB
ratio per coarse cell of the probe box (cells of at least CELL_PROBES probe spacings, at most
MAX_CELLS of them) and axis direction (an ambient cube of ratios, blended by the squared shading
normal), interpolated trilinearly at the shading point.

A world's ratio in a cell and direction is the sum of its radiance along SAMPLES x RAYS fixed
probe rays of the cell (SAMPLES probes at the cell's 2 x 2 x 2 sub-positions, RAYS fixed
spherical Fibonacci directions, fixed seeds), weighted by the direction's cosine lobe, over the
same sum of the shared bake's (the authored inputs: world 0's at the first GI bake, stored as the
reference). Directional: a surface facing away from a wall whose colour changed is not tinted by
it (an isotropic ratio has twice the error of no tint on a swapped-walls room). The rays are
shaded like the probe updates (direct light, emission, the environment on a miss, and the bounce
read from the shared cube times the world's own tint at the hit, so PASSES passes converge the
tint's own inter-reflection). The same rays in both sums cancel most of their noise: the ratio
carries how the world's inputs change the indirect light (its wall colours' bleed, its lights'
strengths, its sky), the shared volume the geometry (occlusion, walls, the spatial falloff). The
shared volume is baked with the authored inputs whenever it is (re-)baked
(`baked.Baked._authored_frame`), so a world back at them has ratio 1 and renders as before: no
state of earlier episodes.

Change detection: the worlds' input digests (`groups.digest`) every frame; a world whose digest
changed (a reset) gets its ratio recomputed in that frame (PASSES passes of its rays, from ratio
1: a world reset to earlier inputs renders as before), unless only its lights' colours,
intensities, activity or its environment intensity changed since the bake or since its last
re-light by rays (`slots`: a recombination, no rays). gi.relight="on_request" holds the re-lights
by rays until the world is requested (`Relight.request`, e.g. at an episode reset): the world
keeps its tint meanwhile; a request waits for its world's next change. Every launch is gated on
the device (no host read): graph-capturable.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable
from typing import TYPE_CHECKING, Final, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.tables import batched1d
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform.device import device_caps, host_copy
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.core.shade.gi import slots as slots_lib
from raywarp.core.shade.gi.cube import MAP_MAX
from raywarp.core.shade.gi.groups import (
  POSITION_QUANTUM,
  HostDigests,
  Replay,
  Skips,
  digest,
  digest_launches,
  per_world_inputs,
)
from raywarp.core.shade.gi.kernels import RelightLaunch
from raywarp.core.shade.gi.probes import DIST_TEXELS, RelightField, Volume, probe_position, relight_texel
from raywarp.core.shade.gi.rebakes import count_relights
from raywarp.core.shade.gi.slots import AUTHORED, TRACED
from raywarp.core.shade.lights.punctual import Light, LightHot
from raywarp.core.shade.materials.octahedral import oct_encode

if TYPE_CHECKING:
  from shape_extensions import IntVar

  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.gi.volume import ProbeInputs, ProbeVolume
  from raywarp.core.shade.lights.punctual import Lights

  # Optional hardware (e.g. OptiX RT-core) tracer for relight launches:
  # tracer(launch, inputs, lights, rows) -> None.
  type RelightTracer = Callable[[RelightLaunch, ProbeInputs, Lights, int], None]

wp.set_module_options({"enable_backward": False})

# Smallest cell side, in probe spacings: a cell holds the 2 x 2 x 2 sample probes.
CELL_PROBES: Final = 2
# Most cells per world: 6 x 16 B of tint (staging + texture) and 6 SAMPLES x 12 B of sums each
# (44 MB / 512 worlds at 128 cells), and SAMPLES x RAYS x PASSES rays per cell for a reset world
# (65k rays).
MAX_CELLS: Final = 128
# Sample probes per cell (its 2 x 2 x 2 sub-positions) and fixed rays per sample probe.
SAMPLES: Final = 8
RAYS: Final = 32
# Passes of a world's ratio: the first bounces the shared volume's light off the world's
# surfaces, the second its own tint once more.
PASSES: Final = 2
# Largest ratio: a cell the reference barely lights cannot multiply the shared light without bound.
RATIO_MAX: Final = 16.0
# Axis directions of the ratios (+x, -x, +y, -y, +z, -z).
FACES: Final = 6
# A reference channel below this fraction of its cell's luminance (or below `_DARK_ABS` radiance)
# blends smoothly from the multiplicative ratio into an additive GI delta (`resolve`).
_DARK_FRACTION: Final = 1.0e-4
_DARK_ABS: Final = 1.0e-7
# Wall-aware sample probe weighting: a sample probe whose static distance map hits a wall before
# reaching this fraction of the distance to its cell centre is downweighted to `_WALL_FLOOR`.
_WALL_REACH: Final = 0.9
_WALL_FLOOR: Final = 0.05


def _supports_linear_slots(
  authored_power: np.ndarray[[int, 3], np.dtype[np.float32]],
  slot_sizes: np.ndarray[[int], np.dtype[np.intp]],
  linear_names: frozenset[str],
) -> bool:
  """Whether mutable inputs can add power only in channels with an authored share."""
  nlight = len(slot_sizes)
  lit = authored_power[:nlight] > 0.0
  if "light_color" in linear_names:
    if not np.all(lit):
      return False
  elif linear_names & {"light_strength", "light_active"}:
    # Scaling a sole light with fixed color cannot introduce a channel. Scaling one
    # of several independent lights in the same slot can.
    if not np.all(np.all(lit, axis=1) | ((slot_sizes == 1) & np.any(lit, axis=1))):
      return False
  return "env_intensity" not in linear_names or bool(np.any(authored_power[nlight] > 0.0))


def cell_grid(counts: tuple[int, int, int]) -> tuple[tuple[int, int, int], int]:
  """(cells per axis, probes per cell side) over a probe grid of `counts` probes per axis:
  cells of CELL_PROBES probes, grown until at most MAX_CELLS."""
  side = CELL_PROBES
  while True:
    cells = tuple(max(1, math.ceil(c / side)) for c in counts)
    if math.prod(cells) <= MAX_CELLS:
      return (cells[0], cells[1], cells[2]), side
    side += 1


def sample_probes(
  counts: tuple[int, int, int], cells: tuple[int, int, int], side: int
) -> np.ndarray[[int, int], np.dtype[np.int32]]:
  """(ncell, SAMPLES) probe indices: per cell, the probes nearest its 2 x 2 x 2 sub-positions
  (a quarter and three quarters of the cell side), clamped to the grid without its outer layer
  where it has more than two probes: the default probe box is padded by one spacing beyond the
  scenery (`baked._probe_grid`), so that layer lies outside a room's walls, where the sun and
  the sky light the walls' outsides (a cell along a wall would take their ratio)."""
  out = np.empty((math.prod(cells), SAMPLES), np.int32)
  nx, ny, _ = counts
  lo = [1 if n > 2 else 0 for n in counts]
  hi = [n - 2 if n > 2 else n - 1 for n in counts]
  for cz in range(cells[2]):
    for cy in range(cells[1]):
      for cx in range(cells[0]):
        c = (cz * cells[1] + cy) * cells[0] + cx
        for s in range(SAMPLES):
          sub = (s & 1, (s >> 1) & 1, (s >> 2) & 1)
          x, y, z = (
            min(max(cc * side + ((2 * k + 1) * side) // 4, lo[a]), hi[a])
            for a, (cc, k) in enumerate(zip((cx, cy, cz), sub, strict=True))
          )
          out[c, s] = (z * ny + y) * nx + x
  return out


def fibonacci(n: int) -> np.ndarray[[int, 3], np.dtype[np.float32]]:
  """(n, 3) spherical Fibonacci directions (`probes.fibonacci_direction`)."""
  i = np.arange(n).astype(np.float64)
  golden = 0.6180339887498949
  phi = 2.0 * np.pi * (i * golden - np.floor(i * golden))
  cos_t = 1.0 - (2.0 * i + 1.0) / n
  sin_t = np.sqrt(np.maximum(0.0, 1.0 - cos_t * cos_t))
  return np.stack([np.cos(phi) * sin_t, np.sin(phi) * sin_t, cos_t], axis=1).astype(np.float32)


def face_cosine_weights(dirs: np.ndarray[[int, 3], np.dtype[np.float32]]) -> np.ndarray[[int], np.dtype[np.float32]]:
  """(6,) cosine-lobe weight sums over `dirs` for (+x, -x, +y, -y, +z, -z)."""
  d = np.asarray(dirs, np.float64)
  out = np.array(
    [
      np.maximum(d[:, 0], 0.0).sum(),
      np.maximum(-d[:, 0], 0.0).sum(),
      np.maximum(d[:, 1], 0.0).sum(),
      np.maximum(-d[:, 1], 0.0).sum(),
      np.maximum(d[:, 2], 0.0).sum(),
      np.maximum(-d[:, 2], 0.0).sum(),
    ],
    dtype=np.float32,
  )
  return out


@wp.kernel
def _compute_sample_weights(
  # Model:
  vol: Volume,
  field: RelightField,
  # In:
  samples: wp.array2d[wp.int32],
  # Out:
  weights: wp.array2d[float],
):
  """Wall- and activity-aware weight of sample probe s in cell c: 0 for inactive probes, 1 for
  probes with unobstructed sight to the cell centre (via `vol.distance`), `_WALL_FLOOR` when a
  wall separates the sample probe from its cell centre (suppresses cross-wall bleed)."""
  c, s = wp.tid()
  probe = samples[c, s]
  if vol.active[probe] == 0:
    weights[c, s] = 0.0
    return
  if vol.distance.shape[0] <= probe or vol.max_distance <= 0.0:
    weights[c, s] = 1.0
    return
  n = field.counts
  cx = c % n[0]
  cy = (c // n[0]) % n[1]
  cz = c // (n[0] * n[1])
  cell_pos = wp.vec3(
    field.origin[0] + (float(cx) + 0.5) / field.inv_cell[0],
    field.origin[1] + (float(cy) + 0.5) / field.inv_cell[1],
    field.origin[2] + (float(cz) + 0.5) / field.inv_cell[2],
  )
  v = cell_pos - probe_position(vol, probe)
  dist = wp.length(v)
  if dist <= 1.0e-4:
    weights[c, s] = 1.0
    return
  uv = oct_encode(v / dist)
  dn = wp.static(DIST_TEXELS)
  tx = wp.clamp(int((uv[0] + 1.0) * 0.5 * float(dn)), 0, dn - 1)
  ty = wp.clamp(int((uv[1] + 1.0) * 0.5 * float(dn)), 0, dn - 1)
  mean_d = float(vol.distance[probe, ty * dn + tx][0]) * vol.max_distance
  weights[c, s] = wp.where(mean_d >= wp.static(_WALL_REACH) * dist, 1.0, wp.static(_WALL_FLOOR))


@wp.kernel
def mark_changed_linear(
  # In:
  digests: wp.array2d[wp.uint32],
  nonlinear: wp.array2d[wp.uint32],
  authored: wp.array2d[wp.uint32],
  base_nonlinear: wp.array2d[wp.uint32],
  hold: wp.array1d[wp.int32],
  requests: wp.array1d[wp.int32],
  gate: wp.array1d[int],
  world_skip: wp.array1d[bool],
  world_digest: wp.array2d[wp.uint32],
  world_nonlinear: wp.array2d[wp.uint32],
  # Out:
  changed: wp.array1d[wp.int32],
  linear: wp.array1d[wp.int32],
):
  """Selects this frame's candidates without writing the last published digests. A shared bake
  includes all worlds. Otherwise skipped worlds and unrequested nonlinear changes stay put.
  `linear` selects an authored or traced reference for `slots.split_linear` to try."""
  w = wp.tid()
  changed[w] = 0
  linear[w] = 0
  if gate[0] == 0:
    if batched1d(world_skip, w):
      return
    if hold[0] != 0 and requests[w] == 0:
      if world_nonlinear[w, 0] != nonlinear[w, 0] or world_nonlinear[w, 1] != nonlinear[w, 1]:
        return
  if nonlinear[w, 0] == authored[0, 0] and nonlinear[w, 1] == authored[0, 1]:
    linear[w] = wp.static(AUTHORED)
  elif nonlinear[w, 0] == base_nonlinear[w, 0] and nonlinear[w, 1] == base_nonlinear[w, 1]:
    linear[w] = wp.static(TRACED)
  if world_digest[w, 0] != digests[w, 0] or world_digest[w, 1] != digests[w, 1]:
    changed[w] = 1


@wp.func
def _store(
  # Model:
  field: RelightField,
  # In:
  w: int,
  i: int,
  deviation: wp.vec3,
  # Out:
  texels: wp.array4d[wp.float16],
):
  """Writes ratio - 1 `deviation` of world w's entry i (cell i / FACES, face i % FACES) into the
  tint's staging texels."""
  c = i // wp.static(FACES)
  n = field.counts
  x = c % n[0]
  y = (c // n[0]) % n[1]
  z = c // (n[0] * n[1])
  at = relight_texel(field, w * wp.static(FACES) + i % wp.static(FACES))
  for k in range(3):
    texels[at[1] + z, at[0] + y, x, k] = wp.float16(deviation[k])


@wp.kernel
def restart(
  # Model:
  field: RelightField,
  # In:
  gate: wp.array1d[int],
  # Out:
  texels: wp.array4d[wp.float16],
  delta_texels: wp.array4d[wp.float16],
):
  """Ratio 1 and delta 0 for all worlds when updating the shared maps."""
  w, i = wp.tid()
  if gate[0] != 0:
    _store(field, w, i, wp.vec3(0.0), texels)
    _store(field, w, i, wp.vec3(0.0), delta_texels)


@wp.kernel
def _restart_dirty(
  # Model:
  field: RelightField,
  # In:
  dirty_worlds: wp.array1d[wp.int32],
  dirty_count: wp.array1d[wp.int32],
  # Out:
  texels: wp.array4d[wp.float16],
  delta_texels: wp.array4d[wp.float16],
):
  """Ratio 1 and delta 0 over only the compacted dirty worlds `[0, dirty_count[0])`."""
  row, i = wp.tid()
  if row >= dirty_count[0]:
    return
  w = dirty_worlds[row]
  _store(field, w, i, wp.vec3(0.0), texels)
  _store(field, w, i, wp.vec3(0.0), delta_texels)


@wp.func
def _resolve_world_entry(
  # Model:
  field: RelightField,
  # In:
  w: int,
  i: int,
  sums: wp.array3d[wp.vec3],
  reference: wp.array3d[wp.vec3],
  sample_weights: wp.array2d[float],
  face_weights: wp.array1d[float],
  vol_scale: float,
  gate: wp.array1d[int],
  # Out:
  texels: wp.array4d[wp.float16],
  delta_texels: wp.array4d[wp.float16],
  traced: wp.array2d[wp.vec3],
  traced_delta: wp.array2d[wp.vec3],
  ref_e: wp.array1d[wp.vec3],
):
  """Computes and stores world `w`'s ratio and additive delta for cell-face entry `i`."""
  c = i // wp.static(FACES)
  f = i % wp.static(FACES)
  mine = wp.vec3(0.0)
  ref = wp.vec3(0.0)
  w_active = float(0.0)
  for s in range(sums.shape[2] // wp.static(FACES)):
    ws = sample_weights[c, s]
    if ws > 0.0:
      mine += sums[w, c, s * wp.static(FACES) + f] * ws
      ref += reference[0, c, s * wp.static(FACES) + f] * ws
      w_active += ws
  denom = wp.max(w_active * face_weights[f], 1.0e-9)
  e_mine = mine / denom
  e_ref = ref / denom
  dark = wp.max(wp.static(_DARK_FRACTION) * (e_ref[0] + e_ref[1] + e_ref[2]) / 3.0, wp.static(_DARK_ABS))
  out_dev = wp.vec3(0.0)
  out_delta = wp.vec3(0.0)
  for k in range(3):
    if e_ref[k] > dark and e_ref[k] > 0.0:
      r = wp.clamp(e_mine[k] / e_ref[k], 0.0, wp.static(RATIO_MAX))
      out_dev[k] = r - 1.0
      if e_mine[k] > wp.static(RATIO_MAX) * e_ref[k]:
        overflow = wp.max(e_mine[k] - r * e_ref[k], 0.0)
        out_delta[k] = wp.clamp(overflow * vol_scale, 0.0, wp.static(MAP_MAX))
    else:
      m = wp.where(dark > 0.0, wp.clamp(e_ref[k] / wp.max(dark, 1.0e-12), 0.0, 1.0), 0.0)
      r_target = wp.where(e_ref[k] > 0.0, wp.clamp(e_mine[k] / wp.max(e_ref[k], 1.0e-12), 0.0, wp.static(RATIO_MAX)), 1.0)
      r = 1.0 + m * (r_target - 1.0)
      out_dev[k] = r - 1.0
      delta_e = wp.max(e_mine[k] - r * e_ref[k], 0.0)
      out_delta[k] = wp.clamp(delta_e * vol_scale, 0.0, wp.static(MAP_MAX))
  traced[w, i] = out_dev + wp.vec3(1.0)
  traced_delta[w, i] = out_delta
  if gate[0] != 0 and w == 0:
    ref_e[i] = e_ref
  _store(field, w, i, out_dev, texels)
  _store(field, w, i, out_delta, delta_texels)


@wp.kernel
def resolve(
  # Model:
  field: RelightField,
  # In:
  sums: wp.array3d[wp.vec3],
  reference: wp.array3d[wp.vec3],
  sample_weights: wp.array2d[float],
  face_weights: wp.array1d[float],
  vol_scale: float,
  gate: wp.array1d[int],
  changed: wp.array1d[wp.int32],
  # Out:
  texels: wp.array4d[wp.float16],
  delta_texels: wp.array4d[wp.float16],
  traced: wp.array2d[wp.vec3],
  traced_delta: wp.array2d[wp.vec3],
  ref_e: wp.array1d[wp.vec3],
):
  """World w's ratio and additive delta of entry i (cell i / FACES, face i % FACES): wall-weighted
  sample sums over the reference's per channel (fixed order: bit-identical for equal inputs)."""
  w, i = wp.tid()
  if gate[0] == 0 and changed[w] == 0:
    return
  _resolve_world_entry(
    field,
    w,
    i,
    sums,
    reference,
    sample_weights,
    face_weights,
    vol_scale,
    gate,
    texels,
    delta_texels,
    traced,
    traced_delta,
    ref_e,
  )


@wp.kernel
def _resolve_dirty(
  # Model:
  field: RelightField,
  # In:
  sums: wp.array3d[wp.vec3],
  reference: wp.array3d[wp.vec3],
  sample_weights: wp.array2d[float],
  face_weights: wp.array1d[float],
  vol_scale: float,
  gate: wp.array1d[int],
  dirty_worlds: wp.array1d[wp.int32],
  dirty_count: wp.array1d[wp.int32],
  # Out:
  texels: wp.array4d[wp.float16],
  delta_texels: wp.array4d[wp.float16],
  traced: wp.array2d[wp.vec3],
  traced_delta: wp.array2d[wp.vec3],
  ref_e: wp.array1d[wp.vec3],
):
  """Compacted dirty-world variant of `resolve` over `[0, dirty_count[0])`."""
  row, i = wp.tid()
  if row >= dirty_count[0]:
    return
  w = dirty_worlds[row]
  _resolve_world_entry(
    field,
    w,
    i,
    sums,
    reference,
    sample_weights,
    face_weights,
    vol_scale,
    gate,
    texels,
    delta_texels,
    traced,
    traced_delta,
    ref_e,
  )


@wp.kernel
def store_linear(
  # Model:
  field: RelightField,
  # In:
  ratio: wp.array2d[wp.vec3],
  ref_e: wp.array1d[wp.vec3],
  traced_delta: wp.array2d[wp.vec3],
  power: wp.array2d[wp.vec3],
  base_power: wp.array2d[wp.vec3],
  authored_power: wp.array2d[wp.vec3],
  linear: wp.array1d[wp.int32],
  gate: wp.array1d[int],
  vol_scale: float,
  # Out:
  texels: wp.array4d[wp.float16],
  delta_texels: wp.array4d[wp.float16],
):
  """World w's recombined ratio of entry i into the tint (the worlds `linear` only; TRACED ones
  not with the gate open: their rays were just traced against new shared maps). Spills linear ratio
  overflow (`ratio > RATIO_MAX`) into additive `delta_texels` using `ref_e` so pure linear >16x
  intensity ramps (e.g. 200x) stay 0-ray and graph-safe without clipping at 16x."""
  w, i = wp.tid()
  lin = linear[w]
  if lin == wp.static(AUTHORED):
    raw = ratio[w, i]
    er = ref_e[i]
    out_dev = wp.vec3(0.0)
    out_delta = wp.vec3(0.0)
    for ch in range(3):
      r = wp.clamp(raw[ch], 0.0, wp.static(RATIO_MAX))
      out_dev[ch] = r - 1.0
      if raw[ch] > wp.static(RATIO_MAX):
        out_delta[ch] = wp.clamp(wp.max((raw[ch] - r) * er[ch], 0.0) * vol_scale, 0.0, wp.static(MAP_MAX))
    _store(field, w, i, out_dev, texels)
    _store(field, w, i, out_delta, delta_texels)
  elif lin == wp.static(TRACED) and gate[0] == 0:
    raw = ratio[w, i]
    er = ref_e[i]
    out_dev = wp.vec3(0.0)
    overflow = wp.vec3(0.0)
    for ch in range(3):
      r = wp.clamp(raw[ch], 0.0, wp.static(RATIO_MAX))
      out_dev[ch] = r - 1.0
      if raw[ch] > wp.static(RATIO_MAX):
        overflow[ch] = wp.max((raw[ch] - r) * er[ch], 0.0) * vol_scale
    _store(field, w, i, out_dev, texels)
    now_dark = wp.vec3(0.0)
    was_dark = wp.vec3(0.0)
    now_all = wp.vec3(0.0)
    was_all = wp.vec3(0.0)
    for k in range(power.shape[1]):
      ap = authored_power[0, k]
      p = power[w, k]
      bp = base_power[w, k]
      for ch in range(3):
        now_all[ch] = now_all[ch] + p[ch]
        was_all[ch] = was_all[ch] + bp[ch]
        if ap[ch] <= 0.0:
          now_dark[ch] = now_dark[ch] + p[ch]
          was_dark[ch] = was_dark[ch] + bp[ch]
    td = traced_delta[w, i]
    scaled = wp.vec3(0.0)
    for ch in range(3):
      base_d = float(0.0)
      if was_dark[ch] > 1.0e-12:
        base_d = td[ch] * (now_dark[ch] / was_dark[ch])
      elif was_all[ch] > 1.0e-12:
        base_d = td[ch] * (now_all[ch] / was_all[ch])
      elif now_all[ch] <= 1.0e-12:
        base_d = td[ch]
      scaled[ch] = wp.clamp(base_d + overflow[ch], 0.0, wp.static(MAP_MAX))
    _store(field, w, i, scaled, delta_texels)


@wp.func
def _publish_digest(
  w: int,
  digests: wp.array2d[wp.uint32],
  nonlinear: wp.array2d[wp.uint32],
  world_digest: wp.array2d[wp.uint32],
  world_nonlinear: wp.array2d[wp.uint32],
):
  for k in range(2):
    world_digest[w, k] = digests[w, k]
    world_nonlinear[w, k] = nonlinear[w, k]


@wp.kernel
def settle(
  # In:
  dirty_worlds: wp.array1d[wp.int32],
  dirty_count: wp.array1d[wp.int32],
  digests: wp.array2d[wp.uint32],
  nonlinear: wp.array2d[wp.uint32],
  power: wp.array2d[wp.vec3],
  # Out:
  changed: wp.array1d[wp.int32],
  requests: wp.array1d[wp.int32],
  base_nonlinear: wp.array2d[wp.uint32],
  base_power: wp.array2d[wp.vec3],
  world_digest: wp.array2d[wp.uint32],
  world_nonlinear: wp.array2d[wp.uint32],
):
  """Publishes the inputs of the rows that actually traced, after resolve and texture copies.
  An unchanged row traced as part of a shared bake does not consume its pending request."""
  row = wp.tid()
  if row >= dirty_count[0]:
    return
  w = dirty_worlds[row]
  _publish_digest(w, digests, nonlinear, world_digest, world_nonlinear)
  base_nonlinear[w, 0] = nonlinear[w, 0]
  base_nonlinear[w, 1] = nonlinear[w, 1]
  for k in range(power.shape[1]):
    base_power[w, k] = power[w, k]
  if changed[w] != 0:
    requests[w] = 0
  changed[w] = 0


@wp.kernel
def _settle_linear(
  # In:
  linear: wp.array1d[wp.int32],
  gate: wp.array1d[int],
  digests: wp.array2d[wp.uint32],
  nonlinear: wp.array2d[wp.uint32],
  # Out:
  world_digest: wp.array2d[wp.uint32],
  world_nonlinear: wp.array2d[wp.uint32],
):
  """Publishes the digest of recombined rows without changing their pending requests."""
  w = wp.tid()
  mode = linear[w]
  if mode == wp.static(AUTHORED) or (mode == wp.static(TRACED) and gate[0] == 0):
    _publish_digest(w, digests, nonlinear, world_digest, world_nonlinear)


@wp.kernel
def _request(
  # In:
  worlds: wp.array1d[bool],
  # Out:
  requests: wp.array1d[wp.int32],
):
  """World w may re-light by rays on the next frame (`Relight.request`; empty mask: all)."""
  w = wp.tid()
  if worlds.shape[0] == 0 or worlds[w]:
    requests[w] = 1


@wp.kernel
def _compact_dirty(
  # In:
  gate: wp.array1d[int],
  changed: wp.array1d[wp.int32],
  linear: wp.array1d[wp.int32],
  requests: wp.array1d[wp.int32],
  # Out:
  flags: wp.array1d[wp.int32],
  dirty_worlds: wp.array1d[wp.int32],
  dirty_count: wp.array1d[wp.int32],
):
  """Summarizes `[gate_open, any_changed, any_linear, any_request]` AND compacts dirty world IDs
  into `dirty_worlds[:dirty_count[0]]` on device (zero host syncs, CUDA-graph safe)."""
  w = wp.tid()
  g_open = gate[0] != 0
  if w == 0 and g_open:
    flags[0] = 1
    dirty_count[0] = changed.shape[0]
  if g_open:
    dirty_worlds[w] = w
  elif changed[w] != 0:
    flags[1] = 1
    slot = wp.atomic_add(dirty_count, 0, 1)
    dirty_worlds[slot] = w
  if linear[w] != 0:
    flags[2] = 1
  if requests[w] != 0:
    flags[3] = 1


@wp.kernel
def _any_nonzero_i32(
  # In:
  values: wp.array1d[wp.int32],
  # Out:
  flag: wp.array1d[wp.int32],
):
  """Sets `flag[0] = 1` if any entry in `values` is non-zero."""
  if values[wp.tid()] != 0:
    flag[0] = 1


@final
class Relight:
  """The per-world tint of a shared volume and its change tracking (see the module doc).

  Args:
    vol: the shared, placed volume (its `struct.relight` is set to this tint's field).
    digests: (nworld, 2) the worlds' input digests at the bake (`groups.digest`).
    relights: (nworld,) the re-bake log's per-world counter (`rebakes.RebakeLog`), counting the
      re-lights by rays of changed worlds.
    slot_of: (nlight,) each light's slot (`slots.assign`); nslot: the light slots.
  """

  def __init__(
    self,
    vol: ProbeVolume,
    digests: HostDigests,
    relights: wp.array[wp.int32, [int]],
    slot_of: np.ndarray[[int], np.dtype[np.int32]],
    nslot: int,
  ) -> None:
    """Sizes the cells over the volume's probe box and allocates every buffer (every world
    pending: `bake` computes them)."""
    dev = vol.device
    self.device = dev
    self._vol: weakref.ReferenceType[ProbeVolume] = weakref.ref(vol)
    self.nworld = len(digests)
    counts = vol.counts
    self.cells, side = cell_grid(counts)
    self.ncell = math.prod(self.cells)
    self.samples = wp.array(sample_probes(counts, self.cells, side), dtype=wp.int32, device=dev)
    dirs_host = fibonacci(RAYS)
    self.dirs = wp.array(dirs_host, dtype=wp.vec3, device=dev)
    self.face_weights = wp.array(face_cosine_weights(dirs_host), dtype=float, device=dev)
    self.spread = math.sqrt(4.0 * math.pi / RAYS)
    field = RelightField()
    tiles, height, depth = cube_lib.layout(self.cells, self.nworld * FACES)
    self.texels = wp.zeros((depth, height, self.cells[0], 4), dtype=wp.float16, device=dev)
    self.delta_texels = wp.zeros((depth, height, self.cells[0], 4), dtype=wp.float16, device=dev)
    # Derived from the bake and the worlds' inputs (hashed as arrays by the bake keys): named by
    # its layout only.
    field.texture = bake_cache.register_texture(cube_lib.texture3d(self.texels, linear=True), f"gi-relight:{self.texels.shape}")
    field.delta = bake_cache.register_texture(
      cube_lib.texture3d(self.delta_texels, linear=True), f"gi-relight-delta:{self.delta_texels.shape}"
    )
    field.has_delta = 1
    field.rows = self.nworld
    # The cells tile the probe cells' box: probe (0, 0, 0) sits half a spacing inside the box.
    step = np.asarray(vol.spacing, np.float64)
    field.origin = wp.vec3(*vol.box[0].tolist())
    field.inv_cell = wp.vec3(*(1.0 / (step * side)).tolist())
    field.counts = wp.vec3i(*self.cells)
    field.tiles = tiles
    self.field = field
    self.sample_weights: wp.array[float, [int, int]] = wp.ones((self.ncell, SAMPLES), dtype=float, device=dev)
    wp.launch(
      _compute_sample_weights,
      dim=(self.ncell, SAMPLES),
      inputs=[vol.struct, field, self.samples],
      outputs=[self.sample_weights],
      device=dev,
    )
    # Light positions hash in cells of this size [m] (`groups.POSITION_QUANTUM`).
    self.quantum = POSITION_QUANTUM * float(np.min(step))
    vol.struct.relight = field
    self.reference = wp.zeros((1, self.ncell, SAMPLES * FACES), dtype=wp.vec3, device=dev)
    self.sums = wp.zeros((self.nworld, self.ncell, SAMPLES * FACES), dtype=wp.vec3, device=dev)
    self.world_digest = wp.array(digests, dtype=wp.uint32, device=dev)
    self.world_nonlinear = wp.zeros((self.nworld, 2), dtype=wp.uint32, device=dev)
    self.digests = wp.zeros((self.nworld, 2), dtype=wp.uint32, device=dev)
    self._world_skip = wp.zeros(1, dtype=bool, device=dev)
    self.changed = wp.ones(self.nworld, dtype=wp.int32, device=dev)
    # gi.relight: 1 = re-lights by rays wait for `request` (`set_policy`); the requested worlds.
    self.hold = wp.zeros(1, dtype=wp.int32, device=dev)
    self._held = False
    self._request_pending = False
    self._has_linear_per_world = False
    self._baked = False
    self.requests = wp.zeros(self.nworld, dtype=wp.int32, device=dev)
    self._no_mask = wp.zeros(0, dtype=bool, device=dev)
    self._step_flags = wp.zeros(4, dtype=wp.int32, device=dev)
    self._always_flags = wp.ones(4, dtype=wp.int32, device=dev)
    self._fixed_flags = wp.zeros(2, dtype=wp.int32, device=dev)
    self.dirty_worlds = wp.zeros(self.nworld, dtype=wp.int32, device=dev)
    self.dirty_count = wp.zeros(1, dtype=wp.int32, device=dev)
    self._empty_ids = wp.zeros(0, dtype=wp.int32, device=dev)
    self.relights = relights
    self.closed = wp.zeros(1, dtype=int, device=dev)
    self.always = wp.ones(1, dtype=int, device=dev)
    self._slots(slot_of, nslot)

  def _slots(self, slot_of: np.ndarray[[int], np.dtype[np.int32]], nslot: int) -> None:
    """The linear re-light's buffers (`slots`): the slot of each light, per slot a one-row tint
    field of its shares (what its own bounces read), the slots' sample sums and shares, the
    worlds' and the authored slot powers, the recombined ratios and the worlds' linear flags."""
    dev, field = self.device, self.field
    self._slot_sizes = np.bincount(slot_of[slot_of != slots_lib.NO_SLOT], minlength=nslot)
    self.slot_of = wp.array(np.asarray(slot_of if len(slot_of) else [slots_lib.NO_SLOT], np.int32), dtype=wp.int32, device=dev)
    self.nslot = nslot + 2  # + sky slot + constant emissive/ambient slot
    tiles, height, depth = cube_lib.layout(self.cells, FACES)
    self.slot_texels = [
      wp.full((depth, height, self.cells[0], 4), -1.0, dtype=wp.float16, device=dev) for _ in range(self.nslot)
    ]
    slot_zero_texels = wp.zeros((1, 1, 1, 4), dtype=wp.float16, device=dev)
    slot_zero = bake_cache.register_texture(cube_lib.texture3d(slot_zero_texels, linear=True), "gi-slot-delta:none")
    self.slot_fields: list[RelightField] = []
    for k, texels in enumerate(self.slot_texels):
      f = RelightField()
      f.texture = bake_cache.register_texture(cube_lib.texture3d(texels, linear=True), f"gi-slot{k}:{texels.shape}")
      f.delta = slot_zero
      f.has_delta = 0
      f.rows, f.origin, f.inv_cell, f.counts, f.tiles = 1, field.origin, field.inv_cell, field.counts, tiles
      self.slot_fields.append(f)
    entries = self.ncell * FACES
    self.slot_sums = wp.zeros((self.nslot, self.ncell, SAMPLES * FACES), dtype=wp.vec3, device=dev)
    self.shares = wp.zeros((self.nslot, entries), dtype=wp.vec3, device=dev)
    self.power = wp.zeros((self.nworld, self.nslot), dtype=wp.vec3, device=dev)
    self.authored_power = wp.zeros((1, self.nslot), dtype=wp.vec3, device=dev)
    self.ratio = wp.zeros((self.nworld, entries), dtype=wp.vec3, device=dev)
    self.linear = wp.zeros(self.nworld, dtype=wp.int32, device=dev)
    self.nonlinear = wp.zeros((self.nworld, 2), dtype=wp.uint32, device=dev)
    self.authored_nonlinear = wp.zeros((1, 2), dtype=wp.uint32, device=dev)
    # Each world's last re-light by rays (`remember`): its non-linear digest, slot powers and ratio.
    self.base_nonlinear = wp.zeros((self.nworld, 2), dtype=wp.uint32, device=dev)
    self.base_power = wp.zeros((self.nworld, self.nslot), dtype=wp.vec3, device=dev)
    self.traced = wp.ones((self.nworld, entries), dtype=wp.vec3, device=dev)
    self.traced_delta = wp.zeros((self.nworld, entries), dtype=wp.vec3, device=dev)
    self.ref_e = wp.zeros(entries, dtype=wp.vec3, device=dev)
    # The per-world GI tables hashed for the linear flag (`adopt`): all but LINEAR_INPUTS.
    self.nonlinear_names: frozenset[str] = frozenset()
    self._linear_names: frozenset[str] = frozenset()
    self._all_linear_slots_lit: bool = False
    self._replay = Replay()  # `track`'s recorded launches
    self._masked: tuple[wp.array[Light, [int, int]], wp.array[LightHot, [int, int]]] | None = None

  @property
  def pure_linear(self) -> bool:
    """Whether no per-world input can require rays against the current authored shares."""
    return not self.nonlinear_names and self._all_linear_slots_lit

  @property
  def nbytes(self) -> int:
    """Device memory of the tint and its buffers."""
    arrays = (
      self.texels,
      self.delta_texels,
      self.reference,
      self.sums,
      self.samples,
      self.sample_weights,
      self.dirs,
      self.face_weights,
      self.world_digest,
      self.world_nonlinear,
      self.digests,
      self.changed,
      self.slot_sums,
      self.shares,
      self.power,
      self.authored_power,
      self.ratio,
      self.linear,
      self.nonlinear,
      self.authored_nonlinear,
      self.base_nonlinear,
      self.base_power,
      self.traced,
      self.traced_delta,
      self.ref_e,
      self.hold,
      self.requests,
      self.slot_of,
      *self.slot_texels,
    )
    # Each texture (the tint's, additive delta's, and one per slot) copies its staging texels.
    textures = self.texels.capacity + self.delta_texels.capacity + sum(t.capacity for t in self.slot_texels)
    return int(sum(a.capacity for a in arrays) + textures)

  def adopt[NInstance: IntVar](self, frame: Frame, skips: Skips[NInstance], authored: Frame) -> None:
    """Takes the frame's (quantised) digests as the worlds' current ones: the bake's tint is theirs
    (the bake's host digests are exact, for the groups); and the `authored` frame's digest of the
    per-world tables but `slots.LINEAR_INPUTS` (the inputs the slots' shares were baked with)."""
    digest(frame, self.nworld, skips, self.world_digest, self.quantum)
    names = {name for name, a in per_world_inputs(frame) if a.shape[0] == self.nworld}
    self._linear_names = frozenset(names & slots_lib.LINEAR_INPUTS)
    self._has_linear_per_world = bool(self._linear_names)
    self.nonlinear_names = frozenset(names - slots_lib.LINEAR_INPUTS)
    self._replay = Replay()
    digest(authored, 1, skips, self.authored_nonlinear, self.quantum, names=self.nonlinear_names)
    # Which worlds take the recombined tint, already for the bake: else the bake's frame showed
    # their traced ratio and the next frame the recombined one (an image change without an input
    # change). Their digests are the ones just adopted: no world is marked changed.
    self.track(frame, skips, world_skip=self._world_skip)

  def track[NInstance: IntVar](
    self, frame: Frame, skips: Skips[NInstance], *, world_skip: wp.array[bool, [int]]
  ) -> None:
    """Hashes the current inputs. `step` selects worlds under the current shared bake gate."""
    self._world_skip = world_skip
    self._replay.run(frame, skips, lambda: self._launches(frame, skips))

  def _launches[NInstance: IntVar](self, frame: Frame, skips: Skips[NInstance]) -> list[wp.Launch]:
    """`track`'s digest launches of `frame` (recorded, not run)."""
    out = digest_launches(frame, self.nworld, skips, self.digests, self.quantum)
    out += digest_launches(frame, self.nworld, skips, self.nonlinear, self.quantum, names=self.nonlinear_names)
    return out

  def set_policy(self, *, on_request: bool) -> None:
    """gi.relight: re-light a world by rays when its inputs change (False), or only once it is
    requested (`request`; True). A device write when it changes (none otherwise)."""
    if on_request != self._held:
      self._held = on_request
      self.hold.fill_(int(on_request))

  def request(self, worlds: wp.array[bool, [int]] | None) -> None:
    """Lets the `worlds` (nworld,) re-light by rays at their next input change, this frame or a
    later one (`None`: all worlds; gi.relight="on_request"; device launch, no host read)."""
    if not self.device.is_cuda:
      self._request_pending = True
    mask = self._no_mask if worlds is None else worlds
    wp.launch(_request, dim=self.nworld, inputs=[mask], outputs=[self.requests], device=self.device)

  def bake(self, inputs: ProbeInputs, *, tracer: RelightTracer | None = None) -> None:
    """The reference (world 0's sums with every ratio 1), then every world's ratio (part of the
    bake: not counted as re-lights; the open gate computes every world), after the slots' shares
    (`slots`), dispatched via Wavefront `tracer` / `inputs.relight_tracer`."""
    self.changed.zero_()
    self._bake_slots(inputs, tracer=tracer)
    self.step(inputs, self.always, tracer=tracer)

  def _bake_slots(
    self,
    inputs: ProbeInputs,
    *,
    tracer: RelightTracer | None = None,
    gate: wp.array[int, [1]] | None = None,
  ) -> None:
    """The slots' shares (PASSES passes of the fixed rays per slot, world 0's authored inputs, each
    slot's bounce read through its own share field) and the authored slot powers. When `gate` is
    provided, updates are predicated on `gate[0] != 0` on device without host syncs."""
    dev = self.device
    active_gate = self.always if gate is None else gate
    gated = active_gate is not self.always
    if gated:
      # A replay can refresh the authored power without re-running the host proof.
      self._all_linear_slots_lit = False
      wp.copy(self._fixed_flags, active_gate, count=1)
    env, mats = inputs.env, inputs.mats
    zero_env = wp.zeros_like(env.env_intensity)
    zero_amb = wp.zeros_like(env.ambient_radiance)
    dark_env = _copy(env, env_intensity=zero_env, ambient_radiance=zero_amb)
    sky_env = _copy(env, ambient_radiance=zero_amb)
    const_env = _copy(env, env_intensity=zero_env)
    dark_mats = _copy(mats, material_emission=wp.zeros_like(mats.material_emission))
    sky_slot = self.nslot - 2
    const_slot = self.nslot - 1
    entries = self.ncell * FACES
    for _ in range(PASSES):
      for k in range(self.nslot):
        is_sky = k == sky_slot
        is_const = k == const_slot
        lit = self._slot_lights(inputs.lights(), slots_lib.REST if (is_sky or is_const) else k)
        e = sky_env if is_sky else (const_env if is_const else dark_env)
        e = _copy(e, gi=_copy(env.gi, relight=self.slot_fields[k]))
        slot_inputs = inputs._replace(env=e, mats=mats if is_const else dark_mats)
        self._trace(slot_inputs, lit, active_gate, rows=1, fixed_world=0, out=self.slot_sums[k : k + 1], tracer=tracer)
      if gated:
        wp.launch(
          _gated_shares_of,
          dim=(self.nslot, entries),
          inputs=[active_gate, self.slot_sums],
          outputs=[self.shares],
          device=dev,
        )
        for k, (field, texels) in enumerate(zip(self.slot_fields, self.slot_texels, strict=True)):
          wp.launch(
            _gated_store_shares,
            dim=entries,
            inputs=[active_gate, field, self.shares, k],
            outputs=[texels],
            device=dev,
          )
          field.texture.copy_from(texels)
      else:
        wp.launch(slots_lib.shares_of, dim=(self.nslot, entries), inputs=[self.slot_sums], outputs=[self.shares], device=dev)
        for k, (field, texels) in enumerate(zip(self.slot_fields, self.slot_texels, strict=True)):
          wp.launch(slots_lib.store_shares, dim=entries, inputs=[field, self.shares, k], outputs=[texels], device=dev)
          field.texture.copy_from(texels)
    lit = inputs.lights()
    if gated:
      wp.launch(
        _gated_slot_power,
        dim=1,
        inputs=[active_gate, lit.lights, self.slot_of, env.env_intensity],
        outputs=[self.authored_power],
        device=dev,
      )
      return
    wp.launch(
      slots_lib.slot_power,
      dim=1,
      inputs=[lit.lights, self.slot_of, env.env_intensity, 1],
      outputs=[self.authored_power],
      device=dev,
    )
    self._all_linear_slots_lit = _supports_linear_slots(
      host_copy(self.authored_power)[0], self._slot_sizes, self._linear_names
    )

  def refresh_slots(
    self,
    inputs: ProbeInputs,
    gate: wp.array[int, [1]],
    *,
    tracer: RelightTracer | None = None,
  ) -> None:
    """Refreshes per-slot shares and authored power after a shared probe update (`Schedule.update` /
    `Schedule.step`). Skips host reads on CUDA/capture and short-circuits CPU when `gate == 0`."""
    vol = self._vol()
    gate_is_always = (gate is self.always) or (vol is not None and gate is vol.always)
    if gate_is_always:
      self._bake_slots(inputs, tracer=tracer)
      return
    capturing = device_caps(self.device).capturing()
    if _host_skip_allowed(self.device, capturing=capturing):
      if int(host_copy(gate)[0]) == 0:
        return
      self._bake_slots(inputs, tracer=tracer)
      return
    self._bake_slots(inputs, tracer=tracer, gate=gate)

  def _slot_lights(self, lit: Lights, slot: int) -> Lights:
    """`lit` (a fresh struct, modified) with only slot `slot`'s lights on (REST: none)."""
    packed = lit.lights
    if self._masked is None or self._masked[0].shape != packed.shape:
      self._masked = (
        wp.empty(packed.shape, dtype=Light, device=self.device),
        wp.empty(packed.shape, dtype=LightHot, device=self.device),
      )
    out, hot = self._masked
    wp.launch(
      slots_lib.slot_lights, dim=packed.shape, inputs=[packed, self.slot_of, slot], outputs=[out, hot], device=self.device
    )
    lit.lights, lit.hot = out, hot
    return lit

  def restart(self, gate: wp.array[int, [1]]) -> None:
    """The shared probe update reads the shared maps untinted when `gate` opens."""
    wp.launch(
      restart,
      dim=(self.nworld, self.ncell * FACES),
      inputs=[self.field, gate],
      outputs=[self.texels, self.delta_texels],
      device=self.device,
    )
    self.field.texture.copy_from(self.texels)
    self.field.delta.copy_from(self.delta_texels)

  def step(  # noqa: PLR0915 (relight step with linear-only and on_request fast paths)
    self,
    inputs: ProbeInputs,
    gate: wp.array[int, [1]] | None = None,
    *,
    tracer: RelightTracer | None = None,
  ) -> None:
    """Recomputes the ratios and additive deltas of the changed worlds: ratio 1 / delta 0, then
    PASSES passes of their rays, each resolved into the ratios and deltas the next one bounces.
    With `gate` open (the bake, an update of the shared maps): first the reference, world 0's sums
    untinted, then every world.

    Fast paths (PC-1):
    - CPU eager frames can skip all work but linear recombination when rays wait for a request
      and there is no pending request. They also use the compacted row count to skip empty traces.
    - On CUDA the changing request and hold flags always select work on the device. Only a closed
      gate and an immutable pure-linear layout can omit the trace chain from the recording."""
    gate = self.closed if gate is None else gate
    vol = self._vol()
    gate_is_always = (gate is self.always) or (vol is not None and gate is vol.always)
    gate_known_closed = (gate is self.closed) or (not gate_is_always and vol is not None and vol.released)
    dev, n = self.device, self.nworld
    use_host_skip = _host_skip_allowed(dev, capturing=device_caps(dev).capturing())
    held_on_host = use_host_skip and self._held and not self._request_pending
    linear_only = self._baked and gate_known_closed and (self.pure_linear or held_on_host)
    if linear_only and not self._has_linear_per_world:
      return

    worlds = inputs.worlds if inputs.worlds is not None else inputs
    field, texels, delta_texels = self.field, self.texels, self.delta_texels
    vol_scale = float(inputs.env.gi.scale)
    lit = worlds.lights()
    self._mark_changed(gate)
    self._split_linear(worlds, lit, gate)
    if linear_only:
      self._recombine(gate, vol_scale)
      return

    need_gate = not gate_known_closed
    need_linear = True
    has_req = False
    # Always summarize `[gate_open, any_changed, any_linear, any_request]` AND compact dirty world
    # IDs into `dirty_worlds[:dirty_count[0]]` on device (0 host syncs on CUDA/graphs):
    # - CPU eager frames launch over `rows = n_dirty` directly;
    # - CUDA eager & captured frames exit inactive rows (`row >= dirty_count[0]`) in 1 cycle with
    #   zero D2H syncs.
    self._step_flags.zero_()
    self.dirty_count.zero_()
    wp.launch(
      _compact_dirty,
      dim=n,
      inputs=[gate, self.changed, self.linear, self.requests],
      outputs=[self._step_flags, self.dirty_worlds, self.dirty_count],
      device=dev,
    )
    rows_run = n
    if use_host_skip:
      flags = host_copy(self._step_flags)
      need_gate = int(flags[0]) != 0
      need_rays = need_gate or int(flags[1]) != 0
      need_linear = int(flags[2]) != 0
      has_req = int(flags[3]) != 0
      if not need_rays:
        if need_linear:
          self._recombine(gate, vol_scale)
        self._request_pending = has_req
        self._baked = True
        return
      rows_run = n if need_gate else int(host_copy(self.dirty_count)[0])

    wp.launch(
      _restart_dirty,
      dim=(rows_run, self.ncell * FACES),
      inputs=[field, self.dirty_worlds, self.dirty_count],
      outputs=[texels, delta_texels],
      device=dev,
    )
    field.texture.copy_from(texels)
    field.delta.copy_from(delta_texels)
    if need_gate:
      if gate is not self.always:
        wp.copy(self._fixed_flags, gate, count=1)
      self._trace(inputs, inputs.lights(), gate, rows=1, fixed_world=0, out=self.reference, tracer=tracer)
    for _ in range(PASSES):
      self._trace(worlds, lit, gate, rows=rows_run, fixed_world=-1, out=self.sums, tracer=tracer)
      wp.launch(
        _resolve_dirty,
        dim=(rows_run, self.ncell * FACES),
        inputs=[
          field,
          self.sums,
          self.reference,
          self.sample_weights,
          self.face_weights,
          vol_scale,
          gate,
          self.dirty_worlds,
          self.dirty_count,
        ],
        outputs=[texels, delta_texels, self.traced, self.traced_delta, self.ref_e],
        device=dev,
      )
      field.texture.copy_from(texels)
      field.delta.copy_from(delta_texels)
    if need_linear:
      self._recombine(gate, vol_scale)
    wp.launch(count_relights, dim=n, inputs=[self.changed], outputs=[self.relights], device=dev)
    wp.launch(
      settle,
      dim=rows_run,
      inputs=[self.dirty_worlds, self.dirty_count, self.digests, self.nonlinear, self.power],
      outputs=[self.changed, self.requests, self.base_nonlinear, self.base_power, self.world_digest, self.world_nonlinear],
      device=dev,
    )
    self._baked = True
    if use_host_skip and has_req:
      self._step_flags.zero_()
      wp.launch(_any_nonzero_i32, dim=n, inputs=[self.requests], outputs=[self._step_flags], device=dev)
      self._request_pending = int(host_copy(self._step_flags)[0]) != 0

  def _mark_changed(self, gate: wp.array[int, [1]]) -> None:
    """Selects work using the current gate and world mask, not the host state when recorded."""
    inputs = [
      self.digests,
      self.nonlinear,
      self.authored_nonlinear,
      self.base_nonlinear,
      self.hold,
      self.requests,
      gate,
      self._world_skip,
      self.world_digest,
      self.world_nonlinear,
    ]
    wp.launch(mark_changed_linear, dim=self.nworld, inputs=inputs, outputs=[self.changed, self.linear], device=self.device)

  def _split_linear(self, worlds: ProbeInputs, lit: Lights, gate: wp.array[int, [1]]) -> None:
    """The worlds' slot powers, and which of the worlds at the authored inputs but
    `slots.LINEAR_INPUTS` take the recombined tint (`slots.split_linear`): the others are re-lit by
    rays when their inputs changed."""
    dev, n = self.device, self.nworld
    wp.launch(
      slots_lib.slot_power,
      dim=n,
      inputs=[lit.lights, self.slot_of, worlds.env.env_intensity, n],
      outputs=[self.power],
      device=dev,
    )
    wp.launch(
      slots_lib.split_linear,
      dim=n,
      inputs=[self.power, self.authored_power, self.hold, self.requests, gate],
      outputs=[self.linear, self.changed],
      device=dev,
    )

  def _recombine(self, gate: wp.array[int, [1]], vol_scale: float) -> None:
    """The tint of the `linear` worlds: their slot powers over the authored ones (or their traced
    ones), weighted by the slots' shares (no rays), spilling `> RATIO_MAX` linear ramps into
    additive `delta_texels`."""
    dev, n, entries = self.device, self.nworld, self.ncell * FACES
    wp.launch(
      slots_lib.recombine,
      dim=(n, entries),
      inputs=[self.shares, self.power, self.authored_power, self.base_power, self.traced, self.linear, MAP_MAX],
      outputs=[self.ratio],
      device=dev,
    )
    inputs = [
      self.field,
      self.ratio,
      self.ref_e,
      self.traced_delta,
      self.power,
      self.base_power,
      self.authored_power,
      self.linear,
      gate,
      vol_scale,
    ]
    wp.launch(store_linear, dim=(n, entries), inputs=inputs, outputs=[self.texels, self.delta_texels], device=dev)
    self.field.texture.copy_from(self.texels)
    self.field.delta.copy_from(self.delta_texels)
    wp.launch(
      _settle_linear,
      dim=n,
      inputs=[self.linear, gate, self.digests, self.nonlinear],
      outputs=[self.world_digest, self.world_nonlinear],
      device=dev,
    )

  def _trace(
    self,
    inputs: ProbeInputs,
    lit: Lights,
    gate: wp.array[int, [1]],
    *,
    rows: int,
    fixed_world: int,
    out: wp.array[wp.vec3, [int, int, int]],
    tracer: RelightTracer | None = None,
  ) -> None:
    """One launch of the relight rays over `rows` rows via Wavefront `tracer` /
    `inputs.relight_tracer`."""
    active_tracer = tracer if tracer is not None else inputs.relight_tracer
    if active_tracer is None:
      raise RuntimeError("Relight._trace requires a Wavefront RelightTracer")
    launch = RelightLaunch()
    launch.dirs = self.dirs
    launch.samples = self.samples
    launch.gate = gate
    launch.changed = self.changed
    launch.fixed_world = fixed_world
    launch.spread = self.spread
    launch.ncell = self.ncell
    launch.nsample = SAMPLES
    launch.sums = out
    if gate is self.always:
      launch.any_active = self._always_flags
    else:
      launch.any_active = self._fixed_flags if fixed_world >= 0 else self._step_flags
    launch.world_ids = self.dirty_worlds if fixed_world < 0 else self._empty_ids
    launch.dirty_count = self.dirty_count if fixed_world < 0 else self._empty_ids
    active_tracer(launch, inputs, lit, rows)


def _host_skip_allowed(device: wp.Device, *, capturing: bool) -> bool:
  """Whether `Relight.step()` may read `_step_flags` on the host to skip unchanged frames: False on
  CUDA (always zero D2H syncs on eager and captured frames), True on CPU eager frames."""
  return (not capturing) and (not device.is_cuda)


@wp.kernel
def _gated_shares_of(
  gate: wp.array1d[int],
  sums: wp.array3d[wp.vec3],
  shares: wp.array2d[wp.vec3],
):
  """Device-gated `slots.shares_of`: leaves `shares` untouched when `gate[0] == 0`."""
  if gate[0] == 0:
    return
  k, i = wp.tid()
  nslot = sums.shape[0]
  c = i // 6
  f = i % 6
  mine = wp.vec3(0.0)
  total = wp.vec3(0.0)
  for s in range(sums.shape[2] // 6):
    mine += sums[k, c, s * 6 + f]
    for j in range(nslot):
      total += sums[j, c, s * 6 + f]
  out = wp.vec3(0.0)
  for ch in range(3):
    if total[ch] > 0.0:
      out[ch] = wp.max(mine[ch], 0.0) / total[ch]
    elif k == nslot - 1:
      out[ch] = 1.0
  shares[k, i] = out


@wp.kernel
def _gated_store_shares(
  gate: wp.array1d[int],
  field: RelightField,
  shares: wp.array2d[wp.vec3],
  slot: int,
  texels: wp.array4d[wp.float16],
):
  """Device-gated `slots.store_shares`: leaves `texels` untouched when `gate[0] == 0`."""
  if gate[0] == 0:
    return
  i = wp.tid()
  c = i // 6
  n = field.counts
  x = c % n[0]
  y = (c // n[0]) % n[1]
  z = c // (n[0] * n[1])
  at = relight_texel(field, i % 6)
  v = shares[slot, i]
  for ch in range(3):
    texels[at[1] + z, at[0] + y, x, ch] = wp.float16(v[ch] - 1.0)


@wp.kernel
def _gated_slot_power(
  gate: wp.array1d[int],
  packed: wp.array2d[Light],
  slot_of: wp.array1d[wp.int32],
  env_intensity: wp.array1d[float],
  power: wp.array2d[wp.vec3],
):
  """Device-gated row-0 `slots.slot_power`: leaves `power` untouched when `gate[0] == 0`."""
  if gate[0] == 0:
    return
  w = wp.tid()
  nslot = power.shape[1] - 2
  for k in range(nslot):
    power[w, k] = wp.vec3(0.0)
  if packed.shape[0] > 0:
    row = w % packed.shape[0]
    for li in range(slot_of.shape[0]):
      k = slot_of[li]
      if k >= 0 and li < packed.shape[1]:
        light = packed[row, li]
        if light.active:
          power[w, k] = power[w, k] + light.color * light.intensity
  e = env_intensity[w % env_intensity.shape[0]] if env_intensity.shape[0] > 0 else float(0.0)
  power[w, nslot] = wp.vec3(e)
  power[w, nslot + 1] = wp.vec3(1.0)


def _copy[S](s: S, **changes: object) -> S:
  """A shallow copy of Warp struct `s` with fields `changes` replaced."""
  out = type(s)()
  for name, value in bake_cache.fields(s).items():
    setattr(out, name, changes.get(name, value))
  return out
