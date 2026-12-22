"""The transport queue of the software wavefront: every camera sample of a block whose rays may
meet a closed medium shell, the world's medium or a branching surface is traced from its first ray
by one queue of continuation states, its pending parents and its bounded shadow windows.

Memory (one fixed word pool per renderer, `TransportLayout`): a block of Q lanes (roots), each
with an input and an output continuation state (`TransportState`, 32 words), a root record (16
words: the radiance and AOVs committed when the root's tree ends) and an event row (16 words:
`wf_common.EV_*`, the visible hit and the reflection supplement), its medium stack and its shadow
rays' stack (S entries each, `kernels/medium.py`), D pending parents (`Pending`, 44 + 4S words
each) and W shadow slots' exact direction and light row (4 words each). A lane takes
b = 384 + 32S + D(176 + 16S) + 16W bytes; Q = min(65536, floor((B - A) / b), the backend's and
the material graphs' limits) lanes fit a budget of B bytes besides A bytes of counters and scan
space (`pool_lanes`). Q, D and W are runtime values of the control words (`CTL_*`): a kernel reads
them and addresses the pool by offset, so a block re-run with a doubled D (and a smaller Q) or a
smaller W replays the same recorded CUDA graph.

The same queue traces the GI bakes' rays (`TransportWork.goal`, `GiRoots`): a probe, relight or
basis ray is a root from its first hit as a camera sample is, its light shaded as the probe
kernels shade a hit (`wf_gi.make_probe_light`), staged per lane and written to its target once its
block ends without an overflow or a failure (`gi_commit`).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from typing import TYPE_CHECKING, Final, NamedTuple

import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels import ambient, first_hit, layer, medium, reflections, surface
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.output_layout import OUT_DIRECT, OUT_INDIRECT
from raywarp.core.kernels.abi.rays import (
  GeometryFields,
  Hit,
  SoftwareFields,
  casts_shadow,
  no_hit,
  offset_floor,
  ray_offset,
)
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.abi.tables import batched, emission_radiance, exposure_at, table_row
from raywarp.core.kernels.abi.toggles import out_on
from raywarp.core.kernels.generic import concrete, device_generic, specialize
from raywarp.core.kernels.surface import env_radiance
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  EV_BASE,
  EV_BUDGET,
  EV_PHASE,
  EV_TOTAL,
  EV_VALID,
  EVENT_COLUMNS,
  FLAG_SHIFT,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_TRANSLUCENT,
  SLOT_WORDS,
  START_CAMERA,
  START_CHANNEL,
  START_COLUMNS,
  START_DEPTH,
  START_FOOTPRINT,
  START_IOR,
  START_KEY_HI,
  START_KEY_LO,
  START_LEAF,
  START_MEDIUM,
  START_NORMAL,
  START_PIXEL,
  START_SAMPLE,
  START_SHELL,
  START_SIZE,
  START_SPREAD,
  THIN_CENTRED_FIRST,
  WAVEFRONT_FEATURES,
  WAVEFRONT_GI_FEATURES,
  WORLD_MASK,
  BoundedShadowBatch,
  BudgetQueue,
  ClosestBatch,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
  _apply_jitter,
  _apply_rolling_shutter,
  _optics_hit,
  _pack_wf,
  _thin_shadow_origin_normal,
  _wf_blend_smooth,
  decode_vis_hit_raw,
  fast_div,
  load_vis_raw,
  make_camera_dispatch,
  make_direct_shapers,
  make_gi_light_evaluators,
  make_shadow_emitters,
  slot_direction,
  slot_light,
  vis_gi,
  wf_kernel_options,
  write_primary_surface_aovs,
)
from raywarp.core.kernels.wf_secondary import make_area_items, make_layer_terms, resolve_budget_row
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.gi import cube as cube_lib
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.cube import Cube
from raywarp.core.shade.gi.probes import MISS_DISTANCE, irradiance
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import evaluate, graph, material
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.shadows import area as area_lib
from raywarp.core.trace.rays import camera, primary, seeds
from raywarp.core.trace.rays.camera import Pixel
from raywarp.scene.model.shader_graph import LEAF_MATERIAL, ROOT_LEAF, ROOT_NLEAF, ROOT_VOLUME, Continuation

if TYPE_CHECKING:
  from collections.abc import Callable

  from raywarp.core.kernels.abi.features import Features
  from raywarp.core.trace.accel import query

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# The pool's per-lane records, in 4-byte words.
STATE_WORDS: Final = 32
ROOT_WORDS: Final = 16
EVENT_WORDS: Final = 16
PENDING_FIXED_WORDS: Final = STATE_WORDS + 8 + 4
# The bytes a lane takes besides its stacks, parents and shadow windows (two states, root, event).
LANE_BASE_BYTES: Final = 4 * (2 * STATE_WORDS + ROOT_WORDS + EVENT_WORDS)
# The most lanes of a block and the alignment of a block's lane count.
MAX_LANES: Final = 65536
LANE_ALIGN: Final = 256
# The pending depth preset when a block may branch, and the shadow window when it emits shadow
# rays or a shadow AOV.
BRANCH_DEPTH: Final = 4
SHADOW_WINDOW: Final = 8

assert EVENT_COLUMNS + 8 == EVENT_WORDS
assert START_COLUMNS <= STATE_WORDS
assert SLOT_WORDS == 4
assert medium.ENTRY_WORDS == 4


def lane_bytes(shells: int, depth: int, width: int) -> int:
  """b: the pool bytes of one lane with `shells` stack slots, `depth` pending parents and a shadow
  window of `width` slots."""
  return LANE_BASE_BYTES + 32 * shells + depth * (4 * PENDING_FIXED_WORDS + 16 * shells) + 16 * width


def pool_lanes(
  budget: int,
  overhead: int,
  shells: int,
  depth: int,
  width: int,
  *,
  graph_registers: int | None = None,
  backend: int | None = None,
  joint: tuple[int, int] | None = None,
) -> int:
  """Q: the lanes of a block in a pool of `budget` bytes of which `overhead` hold the counters and
  scan space (`lane_bytes(shells, depth, width)` each).

  `graph_registers`: R, the material graphs' registers per lane (None: no graph; their scratch
  takes 32 MiB / (32 max(1, R)) lanes at most). `backend`: the backend's block width. `joint`:
  (M0, h), the process's memory left for the block and the backend's bytes per lane: at most
  (M0 - overhead) / (b + 32R + h) lanes, R 0 without graphs and at least 1 with them. Aligned down
  to LANE_ALIGN from LANE_ALIGN lanes; 0 when not one lane fits.
  """
  b = lane_bytes(shells, depth, width)
  q = min(MAX_LANES, max(budget - overhead, 0) // b)
  if graph_registers is not None:
    q = min(q, (32 << 20) // (32 * max(1, graph_registers)))
  if backend is not None:
    q = min(q, backend)
  if joint is not None:
    m0, h = joint
    r = 0 if graph_registers is None else max(1, graph_registers)
    q = min(q, max(m0 - overhead, 0) // (b + 32 * r + h))
  if q >= LANE_ALIGN:
    q -= q % LANE_ALIGN
  return max(q, 0)


@dataclasses.dataclass(frozen=True)
class PoolShape:
  """A block's lanes, pending depth and shadow window (`fit_pool`)."""

  lanes: int
  depth: int
  width: int


def fit_pool(
  budget: int,
  overhead: int,
  shells: int,
  depth: int,
  width: int,
  *,
  graph_registers: int | None = None,
  backend: int | None = None,
  joint: tuple[int, int] | None = None,
) -> PoolShape:
  """The block shape for `depth` pending parents and a shadow window of up to `width` slots
  (`pool_lanes` with the same limits): the window halved (4, 2, 1) while not one lane fits, then
  the deepest pending stack one lane holds with a window of one.

  Raises:
    MemoryError: one lane does not fit without pending parents and with a window of one (the
      bytes it needs in the message).
  """

  def lanes(d: int, w: int) -> int:
    return pool_lanes(budget, overhead, shells, d, w, graph_registers=graph_registers, backend=backend, joint=joint)

  w = width
  while lanes(depth, w) <= 0 and w > 1:
    w //= 2
  d = depth
  while lanes(d, w) <= 0 and d > 0:
    d -= 1
  q = lanes(d, w)
  if q <= 0:
    raise MemoryError(
      f"one transport lane needs {lane_bytes(shells, 0, 1)} bytes ({shells} shell slots) beyond the "
      f"{max(budget - overhead, 0)} bytes of the transport budget"
    )
  return PoolShape(q, d, w)


# The control words (`ctl`): the block's lanes Q, pending depth D, shadow window W and stack slots
# S; the input states of this round (queue slots [0, CTL_ACTIVE)); the depth a tree needed past D
# (0: none); the deepest parent stack reached; the roots committed; whether the chunk has work
# left (the loop's condition, `advance_block`); the block's first chunk sample and its roots; the
# chunk's samples; the block shape in use and the shapes there are (`ladder`, from CTL_LADDER: Q,
# D and W each); whether a block starts this pass (`init` and the camera stacks run); whether the
# block's GI roots were written to their targets (`gi_commit`).
CTL_LANES: Final = 0
CTL_DEPTH: Final = 1
CTL_WIDTH: Final = 2
CTL_SLOTS: Final = 3
CTL_ACTIVE: Final = 4
CTL_OVERFLOW: Final = 5
CTL_DEEPEST: Final = 6
CTL_COMMITTED: Final = 7
CTL_RUN: Final = 8
CTL_START: Final = 9
CTL_ROOTS: Final = 10
CTL_SAMPLES: Final = 11
CTL_STEP: Final = 12
CTL_STEPS: Final = 13
CTL_INIT: Final = 14
CTL_DELIVERED: Final = 15
CTL_LADDER: Final = 16
LADDER_STEPS: Final = 16
CTL_WORDS: Final = CTL_LADDER + 3 * LADDER_STEPS


def ladder(
  budget: int,
  overhead: int,
  shells: int,
  depth: int,
  width: int,
  *,
  graph_registers: int | None = None,
  backend: int | None = None,
  joint: tuple[int, int] | None = None,
) -> list[PoolShape]:
  """The block shapes a chunk may run with, from `fit_pool(..., depth, width)` on: each next one
  for twice the pending depth (at least BRANCH_DEPTH) with the window of the last, until one lane
  holds no deeper stack or LADDER_STEPS shapes. A block whose tree needs more parents than its
  shape holds runs again with the next shape; past the last it fails (`medium.ERROR_PENDING_DEPTH`).

  Raises:
    MemoryError: as `fit_pool`.
  """

  def fit(d: int, w: int) -> PoolShape:
    return fit_pool(budget, overhead, shells, d, w, graph_registers=graph_registers, backend=backend, joint=joint)

  shapes = [fit(depth, width)]
  while len(shapes) < LADDER_STEPS:
    last = shapes[-1]
    shape = fit(max(2 * last.depth, BRANCH_DEPTH), last.width)
    if shape.depth <= last.depth:
      break
    shapes.append(shape)
  return shapes


def control_words(shapes: list[PoolShape], shells: int) -> list[int]:
  """The control words of a chunk loop over `shapes` (`ladder`) and `shells` stack slots: the
  first shape in use, no chunk started."""
  ctl = [0] * CTL_WORDS
  first = shapes[0]
  ctl[CTL_LANES], ctl[CTL_DEPTH], ctl[CTL_WIDTH], ctl[CTL_SLOTS] = first.lanes, first.depth, first.width, shells
  ctl[CTL_STEPS] = len(shapes)
  for k, shape in enumerate(shapes):
    ctl[CTL_LADDER + 3 * k : CTL_LADDER + 3 * k + 3] = shape.lanes, shape.depth, shape.width
  return ctl


# A continuation state's columns (`TransportState`, word `base + column * Q + slot`): origin,
# direction and RGB throughput beta (3 floats each), the remaining distance, the distance
# travelled from the camera, the cone spread and footprint, the density a scattering vertex drew
# the direction with (`KIND_LAYERED`; negative: a delta lobe; 0: no vertex since the last bend);
# the world, camera, pixel, sample, owning lane, ray kind, spectral channel, event cursor, ordinary
# layers counted, scattering depth, reflection depth, stack size, random counter, the 64-bit path
# key, the pending depth (unfinished branch points), the next leaf and the next event.
S_ORIGIN: Final = 0
S_DIRECTION: Final = 3
S_BETA: Final = 6
S_REMAINING: Final = 9
S_TRAVELLED: Final = 10
S_SPREAD: Final = 11
S_FOOTPRINT: Final = 12
S_PDF: Final = 13
S_WORLD: Final = 14
S_CAMERA: Final = 15
S_PIXEL: Final = 16
S_SAMPLE: Final = 17
S_LANE: Final = 18
S_KIND: Final = 19
S_CHANNEL: Final = 20
S_EVENT: Final = 21
S_LAYERS: Final = 22
S_SCATTER: Final = 23
S_REFLECT: Final = 24
S_STACK: Final = 25
S_RNG: Final = 26
S_KEY_LO: Final = 27
S_KEY_HI: Final = 28
S_SPLIT: Final = 29
S_NEXT_LEAF: Final = 30
S_NEXT_EVENT: Final = 31

# The parts of a leaf at a hit, a state's `S_NEXT_LEAF` cursor ordinal x LEAF_PARTS + part
# (`leaf_parts`): a leaf entering a solid shell splits into its covered and transmitted entry
# (a x t), its covered surface that does not transmit (a x (1 - t)) and its uncovered share
# passing on straight (1 - a); any other leaf is one layer (its coverage and transmission
# composited as the wavefront's layers composite them).
LEAF_PARTS: Final = 4
PART_ENTRY: Final = 0
PART_SURFACE: Final = 1
PART_THROUGH: Final = 2

# Ray kinds: a camera path (its first ray and every continuation through layers and media) and a
# traced reflection's path (shaded as a reflection hit, no further reflection).
KIND_CAMERA: Final = 0
KIND_REFLECTION: Final = 1
# The kind word's bits past the kind (`S_KIND & KIND_MASK`): what a graph's Light Path reads of
# the ray (`graph_ray`): KIND_TRANSMITTED, the camera path last left a surface through its
# transmission (KIND_ROUGH: a rough one), KIND_BOUNCED, by total internal reflection; KIND_AOV,
# the path's radiance counts to the indirect AOV too (a reflection of the first surface of a
# camera sample that writes it); KIND_LAYERED, the path went straight through an ordinary layer
# since its last scattering vertex; from KIND_SHELL_SHIFT on, 1 + the shell whose medium that
# vertex lies in (0: the world's).
KIND_MASK: Final = 0x0F
KIND_TRANSMITTED: Final = 1 << 4
KIND_ROUGH: Final = 1 << 5
KIND_BOUNCED: Final = 1 << 6
KIND_RAY: Final = KIND_TRANSMITTED | KIND_ROUGH | KIND_BOUNCED
KIND_AOV: Final = 1 << 8
KIND_LAYERED: Final = 1 << 9
KIND_SHELL_SHIFT: Final = 10
# A kind word's history bit, kept by every child: the path left a surface by a reflection (a base,
# coat or internal one, or a total internal reflection) since its root, so what it escapes with is
# not its root's sky (a GI root's, `GiRoots`).
KIND_DEFLECTED: Final = 1 << 7

# What a block's roots are and write (`TransportWork.goal`): camera samples (their radiance and
# AOVs to the chunk's samples); and the GI's (`GiRoots`): probe rays (their fixed light and its
# bounce, distance and sky), relight rays (their light), a basis bake's first rays (each group's
# fixed light, distance and sky) and its later bounces traced again (each group's bounce).
GOAL_CAMERA: Final = 0
GOAL_PROBE: Final = 1
GOAL_RELIGHT: Final = 2
GOAL_BASIS: Final = 3
GOAL_BOUNCE: Final = 4
GOAL_NAMES: Final = ("camera", "probe", "relight", "basis", "basis bounce")

# Spectral channel of a state: RGB until a dispersive interface splits it.
CHANNEL_RGB: Final = -1

# A root record's columns (word `root_base + column * Q + lane`): flags, the boundary events of
# the current path, the continuation events of the tree, the root's sample within its pixel, the
# distance the lane's current ray starts past the surface point it leaves, along the ray (its
# spawn offset: the segment through the medium starts at the surface, a float), the share of its
# first surface the direct and indirect AOVs divide by (`primary_scale`, a float), the root's pixel
# (its flat index in the world's output images, `camera.buffer_index`). A failure reports the pixel
# and the sample.
R_FLAGS: Final = 0
R_PATH_EVENTS: Final = 1
R_TREE_EVENTS: Final = 2
R_SAMPLE: Final = 3
R_SPAWN: Final = 4
R_PSCALE: Final = 5
R_PIXEL: Final = 6
# A GI root's (`GiRoots`): the nearest distance along its first ray of a surface that counts as
# its wall (`gi_wall`; MISS_DISTANCE: none) and its sky (the mean RGB throughput of its branches
# that escaped straight or through refractions), both floats.
R_DIST: Final = 8
R_SKY: Final = 9

# An event row's columns past `wf_common.EV_*` (word `event_base + column * Q + lane`): the
# current hit (`VisBuffer` encoding, 4 words) and the reflection supplement (the environment a
# reflection path falls back to and its source normal, packed).
EV_HIT: Final = EVENT_COLUMNS
EV_UNOCCLUDED: Final = EVENT_COLUMNS + 4
EV_SOURCE_NORMAL: Final = EVENT_COLUMNS + 7

# A pending parent's words past its state: the hit (4 words), the next spectral branch, the
# phase, the parent's queue slot, then the reflection supplement (4 words), then its stack.
P_HIT: Final = STATE_WORDS
P_BRANCH: Final = STATE_WORDS + 4
P_PHASE: Final = STATE_WORDS + 5
P_SLOT: Final = STATE_WORDS + 6
P_SUPPLEMENT: Final = STATE_WORDS + 8
P_STACK: Final = PENDING_FIXED_WORDS

# Phases of a lane's step (`EV_PHASE`).
PHASE_TRACE: Final = 0
PHASE_EVENT: Final = 1
PHASE_EMIT: Final = 2
PHASE_SHADOW: Final = 3
PHASE_RESOLVE: Final = 4
PHASE_NEXT: Final = 5
PHASE_DONE: Final = 6


@wp.struct
class TransportLayout:
  """Where a block's records lie in the pool (`layout_of`): the pool as words and as floats, Q, D,
  W, S and the word base of each region (the input and output states, roots, event rows, stacks,
  shadow stacks, pending parents and shadow slot extras), and the words of a pending parent."""

  words: wp.array1d[wp.int32]
  reals: wp.array1d[wp.float32]
  q: wp.int32
  d: wp.int32
  w: wp.int32
  s: wp.int32
  in_base: wp.int32
  out_base: wp.int32
  root_base: wp.int32
  event_base: wp.int32
  stack_base: wp.int32
  shadow_base: wp.int32
  pending_base: wp.int32
  extra_base: wp.int32
  pending_words: wp.int32


def pool_words(lanes: int, shells: int, depth: int, width: int) -> int:
  """The pool words a block of `lanes` lanes takes (`lane_bytes` / 4 each)."""
  return lanes * (lane_bytes(shells, depth, width) // 4)


@dataclasses.dataclass(frozen=True)
class Bases:
  """The word bases of a block's regions in the pool (`bases`; `layout_of` on the device)."""

  input: int
  output: int
  root: int
  event: int
  stack: int
  shadow: int
  pending: int
  extra: int
  pending_words: int


def bases(lanes: int, shells: int, depth: int) -> Bases:
  """The regions of a block of `lanes` lanes, `shells` stack slots and `depth` pending parents
  (`layout_of`; the shadow slots' extras end the pool)."""
  half = STATE_WORDS * lanes
  root = 2 * half
  event = root + ROOT_WORDS * lanes
  stack = event + EVENT_WORDS * lanes
  shadow = stack + medium.ENTRY_WORDS * shells * lanes
  pending = shadow + medium.ENTRY_WORDS * shells * lanes
  pending_words = PENDING_FIXED_WORDS + medium.ENTRY_WORDS * shells
  return Bases(0, half, root, event, stack, shadow, pending, pending + depth * pending_words * lanes, pending_words)


@wp.func
def layout_of(
  # Model:
  words: wp.array1d[wp.int32],
  reals: wp.array1d[wp.float32],
  ctl: wp.array1d[wp.int32],
) -> TransportLayout:
  """The block's layout from its control words: the input and output states, roots, event rows,
  stacks and shadow stacks (4S words a lane each), D pending parents, W slots."""
  lay = TransportLayout()
  lay.words = words
  lay.reals = reals
  q = ctl[wp.static(CTL_LANES)]
  lay.q = q
  lay.d = ctl[wp.static(CTL_DEPTH)]
  lay.w = ctl[wp.static(CTL_WIDTH)]
  lay.s = ctl[wp.static(CTL_SLOTS)]
  half = wp.static(STATE_WORDS) * q
  lay.in_base = 0
  lay.out_base = half
  lay.root_base = 2 * half
  lay.event_base = lay.root_base + wp.static(ROOT_WORDS) * q
  lay.stack_base = lay.event_base + wp.static(EVENT_WORDS) * q
  lay.shadow_base = lay.stack_base + wp.static(medium.ENTRY_WORDS) * lay.s * q
  lay.pending_base = lay.shadow_base + wp.static(medium.ENTRY_WORDS) * lay.s * q
  lay.pending_words = wp.static(PENDING_FIXED_WORDS) + wp.static(medium.ENTRY_WORDS) * lay.s
  lay.extra_base = lay.pending_base + lay.d * lay.pending_words * q
  return lay


@wp.func
def lane_stack(
  # Model:
  lay: TransportLayout,
) -> medium.MediumStack:
  """The lanes' medium stacks."""
  st = medium.MediumStack()
  st.words = lay.words
  st.reals = lay.reals
  st.base = lay.stack_base
  st.lanes = lay.q
  return st


@wp.func
def shadow_stack(
  # Model:
  lay: TransportLayout,
) -> medium.MediumStack:
  """The lanes' shadow rays' stacks."""
  st = medium.MediumStack()
  st.words = lay.words
  st.reals = lay.reals
  st.base = lay.shadow_base
  st.lanes = lay.q
  return st


@wp.func
def state_word(
  # Model:
  lay: TransportLayout,
  # In:
  base: int,
  column: int,
  slot: int,
) -> int:
  """The pool word of column `column` of the state at queue slot `slot` of the region at `base`."""
  return base + column * lay.q + slot


@wp.func
def get_i(lay: TransportLayout, base: int, column: int, slot: int) -> int:
  """An integer column of a state, root or event row (`state_word`)."""
  return lay.words[state_word(lay, base, column, slot)]


@wp.func
def get_f(lay: TransportLayout, base: int, column: int, slot: int) -> float:
  """A float column."""
  return lay.reals[state_word(lay, base, column, slot)]


@wp.func
def get_v(lay: TransportLayout, base: int, column: int, slot: int) -> wp.vec3:
  """Three float columns from `column` on."""
  return wp.vec3(get_f(lay, base, column, slot), get_f(lay, base, column + 1, slot), get_f(lay, base, column + 2, slot))


@wp.func
def set_i(lay: TransportLayout, base: int, column: int, slot: int, value: int):
  """Writes an integer column."""
  lay.words[state_word(lay, base, column, slot)] = value


@wp.func
def set_f(lay: TransportLayout, base: int, column: int, slot: int, value: float):
  """Writes a float column."""
  lay.reals[state_word(lay, base, column, slot)] = value


@wp.func
def set_v(lay: TransportLayout, base: int, column: int, slot: int, value: wp.vec3):
  """Writes three float columns from `column` on."""
  set_f(lay, base, column, slot, value[0])
  set_f(lay, base, column + 1, slot, value[1])
  set_f(lay, base, column + 2, slot, value[2])


@wp.func
def copy_state(
  # Model:
  lay: TransportLayout,
  # In:
  src_base: int,
  src_slot: int,
  dst_base: int,
  dst_slot: int,
):
  """Copies a whole state word by word (the float bits move unchanged)."""
  for c in range(wp.static(STATE_WORDS)):
    set_i(lay, dst_base, c, dst_slot, get_i(lay, src_base, c, src_slot))


@wp.func
def pending_word(
  # Model:
  lay: TransportLayout,
  # In:
  depth: int,
  lane: int,
) -> int:
  """The first pool word of lane `lane`'s pending parent at depth `depth` (0: the oldest)."""
  return lay.pending_base + (depth * lay.q + lane) * lay.pending_words


@wp.func
def push_parent(
  # Model:
  lay: TransportLayout,
  # In:
  slot: int,
  lane: int,
  depth: int,
  phase: int,
  branch: int,
) -> bool:
  """Saves the input state at queue slot `slot` (lane `lane`) as its pending parent at `depth`:
  the state, the lane's current hit, `phase`, the next spectral `branch`, the reflection
  supplement and the lane's stack (the state's size). False when `depth` is past D (the block
  re-runs with a deeper pending stack: CTL_OVERFLOW)."""
  if depth >= lay.d:
    return False
  p = pending_word(lay, depth, lane)
  for c in range(wp.static(STATE_WORDS)):
    lay.words[p + c] = get_i(lay, lay.in_base, c, slot)
  for k in range(4):
    lay.words[p + wp.static(P_HIT) + k] = get_i(lay, lay.event_base, wp.static(EV_HIT) + k, lane)
    lay.words[p + wp.static(P_SUPPLEMENT) + k] = get_i(lay, lay.event_base, wp.static(EV_UNOCCLUDED) + k, lane)
  lay.words[p + wp.static(P_BRANCH)] = branch
  lay.words[p + wp.static(P_PHASE)] = phase
  lay.words[p + wp.static(P_SLOT)] = slot
  size = get_i(lay, lay.in_base, wp.static(S_STACK), slot)
  st = lane_stack(lay)
  e = wp.static(medium.ENTRY_WORDS)
  for i in range(size):
    src = st.base + e * (i * lay.q + lane)
    for k in range(e):
      lay.words[p + wp.static(P_STACK) + i * e + k] = lay.words[src + k]
  return True


@wp.func
def pop_parent(
  # Model:
  lay: TransportLayout,
  # In:
  lane: int,
  depth: int,
  dst_base: int,
  dst_slot: int,
) -> int:
  """Restores lane `lane`'s pending parent at `depth` into the state at `dst_slot` of the region
  at `dst_base`, the lane's current hit, reflection supplement and stack; returns its phase."""
  p = pending_word(lay, depth, lane)
  for c in range(wp.static(STATE_WORDS)):
    set_i(lay, dst_base, c, dst_slot, lay.words[p + c])
  for k in range(4):
    set_i(lay, lay.event_base, wp.static(EV_HIT) + k, lane, lay.words[p + wp.static(P_HIT) + k])
    set_i(lay, lay.event_base, wp.static(EV_UNOCCLUDED) + k, lane, lay.words[p + wp.static(P_SUPPLEMENT) + k])
  size = lay.words[p + wp.static(S_STACK)]
  st = lane_stack(lay)
  e = wp.static(medium.ENTRY_WORDS)
  for i in range(size):
    dst = st.base + e * (i * lay.q + lane)
    for k in range(e):
      lay.words[dst + k] = lay.words[p + wp.static(P_STACK) + i * e + k]
  return lay.words[p + wp.static(P_PHASE)]


@wp.kernel
def compact_flags(
  # Model:
  words: wp.array1d[wp.int32],
  reals: wp.array1d[wp.float32],
  ctl: wp.array1d[wp.int32],
  # Out:
  flags: wp.array1d[wp.int32],
):
  """1 for each live output state (slot i holds the successor of input slot i, lane -1: none),
  else 0, over the whole launch (the compaction's fixed n >= Q slots)."""
  i = wp.tid()
  lay = layout_of(words, reals, ctl)
  if i >= lay.q:
    flags[i] = 0
    return
  live = i < ctl[wp.static(CTL_ACTIVE)] and get_i(lay, lay.out_base, wp.static(S_LANE), i) >= 0
  flags[i] = wp.where(live, 1, 0)


@wp.kernel
def compact_scatter(
  # Model:
  words: wp.array1d[wp.int32],
  reals: wp.array1d[wp.float32],
  ctl: wp.array1d[wp.int32],
  flags: wp.array1d[wp.int32],
  index: wp.array1d[wp.int32],
):
  """Moves each live output state to its rank among them (stable: the exclusive scan `index` of
  the flags) among the input states, the next round's input (the regions do not overlap)."""
  i = wp.tid()
  lay = layout_of(words, reals, ctl)
  if i >= lay.q or flags[i] == 0:
    return
  copy_state(lay, lay.out_base, i, lay.in_base, index[i])


@wp.kernel
def compact_count(
  # Model:
  ctl: wp.array1d[wp.int32],
  flags: wp.array1d[wp.int32],
  index: wp.array1d[wp.int32],
  n: int,
):
  """CTL_ACTIVE: the live states moved, the last of `n` ranks plus its flag (0 for none)."""
  if n == 0:
    ctl[wp.static(CTL_ACTIVE)] = 0
    return
  ctl[wp.static(CTL_ACTIVE)] = index[n - 1] + flags[n - 1]


@wp.kernel
def count_frame(
  # Out:
  error: wp.array1d[wp.int32],
):
  """A transport frame is submitted: the next submission number (`medium.ERROR_FRAME`), which a
  first failure latches."""
  error[wp.static(medium.ERROR_FRAME)] = error[wp.static(medium.ERROR_FRAME)] + 1


@wp.kernel
def begin_chunk(
  # In:
  samples: int,
  # Out:
  ctl: wp.array1d[wp.int32],
):
  """A chunk of `samples` samples: no block yet (`advance_block` starts the first), in the block
  shape the last chunk ended with."""
  ctl[wp.static(CTL_RUN)] = wp.where(samples > 0, 1, 0)
  ctl[wp.static(CTL_SAMPLES)] = samples
  ctl[wp.static(CTL_START)] = 0
  ctl[wp.static(CTL_ROOTS)] = 0
  ctl[wp.static(CTL_ACTIVE)] = 0
  ctl[wp.static(CTL_OVERFLOW)] = 0
  ctl[wp.static(CTL_INIT)] = 0
  ctl[wp.static(CTL_DELIVERED)] = 0


@wp.kernel
def advance_block(
  # In:
  error: wp.array1d[wp.int32],
  start: int,
  # Out:
  ctl: wp.array1d[wp.int32],
):
  """Between passes of the chunk loop: a recorded failure ends it; a block whose tree needed more
  parents than D runs again from its first root in the next shape of the ladder (D doubled, fewer
  lanes); a block without states left gives way to the next one, or ends the loop after the last.
  `start`: a pass begins (a block may start, CTL_INIT); else it ends (only the loop's end is
  decided, so no empty pass follows the last block)."""
  if start != 0:
    ctl[wp.static(CTL_INIT)] = 0
  if error[wp.static(medium.ERROR_CODE)] != 0:
    ctl[wp.static(CTL_RUN)] = 0
    return
  if ctl[wp.static(CTL_RUN)] == 0:
    return
  over = ctl[wp.static(CTL_OVERFLOW)] > 0
  if not over and ctl[wp.static(CTL_ACTIVE)] > 0:
    return
  first = ctl[wp.static(CTL_START)]
  if not over:
    first += ctl[wp.static(CTL_ROOTS)]
    if first >= ctl[wp.static(CTL_SAMPLES)]:
      ctl[wp.static(CTL_RUN)] = 0
      return
  if start == 0:
    return
  if over:
    step = wp.min(ctl[wp.static(CTL_STEP)] + 1, ctl[wp.static(CTL_STEPS)] - 1)
    ctl[wp.static(CTL_STEP)] = step
    row = wp.static(CTL_LADDER) + 3 * step
    ctl[wp.static(CTL_LANES)] = ctl[row]
    ctl[wp.static(CTL_DEPTH)] = ctl[row + 1]
    ctl[wp.static(CTL_WIDTH)] = ctl[row + 2]
  roots = wp.min(ctl[wp.static(CTL_LANES)], ctl[wp.static(CTL_SAMPLES)] - first)
  ctl[wp.static(CTL_START)] = first
  ctl[wp.static(CTL_ROOTS)] = roots
  ctl[wp.static(CTL_ACTIVE)] = roots
  ctl[wp.static(CTL_OVERFLOW)] = 0
  ctl[wp.static(CTL_DEEPEST)] = 0
  ctl[wp.static(CTL_COMMITTED)] = 0
  ctl[wp.static(CTL_DELIVERED)] = 0
  ctl[wp.static(CTL_INIT)] = 1


# A state's `S_NEXT_EVENT` past its children: the path ends (its parent, if any, resumes).
EVENT_END: Final = 1 << 20
# The children of a surface event, in order: the base and coat reflections, the continuation
# (transmitted, refracted or totally reflected), the internal reflection of a real interface
# left with a Fresnel share.
CHILD_BASE: Final = 0
CHILD_COAT: Final = 1
CHILD_THROUGH: Final = 2
CHILD_INTERNAL: Final = 3
CHILDREN: Final = 4
# Root flags: the camera sample writes the observation outputs (depth, segment, first hit,
# surface AOVs) at its first visible surface and has not yet; its first surface event (where it
# writes the direct and indirect AOVs and sums the soft area shadows, `TransportArea`) is ahead;
# it commits the direct and indirect AOVs.
ROOT_OBS: Final = 1
ROOT_AOV: Final = 2
ROOT_AOV_OUT: Final = 4
# A GI root's flags: its wall (R_DIST) is a fully opaque back face; its tree branched (a pending
# parent was kept: another path of it may carry light).
ROOT_BACK: Final = 8
ROOT_SPLIT: Final = 16
# The coverage from which a surface along a GI root's first ray counts as its wall
# (`probe._SOLID`).
WALL_COVER: Final = 0.5


@wp.struct
class TransportArea:
  """The soft area shadows of a frame the transport renders (`shadows.area_rays`, `area.py`; off
  while `items` is 0): at each camera sample's first surface event the area lights it softens
  (`wf_secondary.make_area_items`), lane q's items at rows [q items, + `count`[q]) (their faded
  unshadowed radiance times the event's share `c_fade`, their area rays' cosine sum `v_weight`;
  their soft and hard visibility in accumulator rows `rows` + 2 row and + 1 of the lane batch)
  and the pixel `where`[q] (world, buffer address) they light; after the event's last window
  their terms (`area.item_terms`) added to that pixel's `soft`, `hard` and `total` sums and its
  `state` (`area.state_of`), one sample per pixel (`aa.spp` 1), the pass then composing its
  launch from them (`TransportRunner.area_launch`).
  """

  rays: wp.int32
  casters: wp.int32
  items: wp.int32
  rows: wp.int32
  count: wp.array1d[wp.int32]
  c_fade: wp.array1d[wp.vec3]
  v_weight: wp.array1d[wp.float32]
  where: wp.array1d[wp.vec2i]
  soft: wp.array2d[wp.vec3]
  hard: wp.array2d[wp.vec3]
  total: wp.array2d[wp.vec3]
  state: wp.array2d[wp.int32]


@wp.struct
class GiRoots:
  """The GI roots of a block's work (`TransportWork.goal` past GOAL_CAMERA) and what they write
  (`TransportRunner.trace_gi`).

  Unit u of the batch (a root's `S_SAMPLE`) starts along `first`'s ray u (length -1: no root) from
  the hit traced there (`first.vis`: both sides of every surface), its key `key[u]` (the light
  sampling's seed and stream, and the page it lies in, -1 where its target is not written), its
  cone spreading `spread` per metre, its world the ray's. A lane stages its root's light in rows
  lane `groups` + k of the work's shadow batch (`TransportWork.sq.accum_hdr`; a probe's fixed light
  also in `accum_direct`) and its wall and sky in its root record (R_DIST, R_SKY, ROOT_BACK).

  A basis bake's lights fall in groups (`group_of` a light's, -1: none; `group_is_unit`: a single
  light's group, lit at unit white), the sky in `sky_group`, the ambient and emission in the one
  after it (or `sky_group` without one); its later bounces read each group's basis `cube` (the
  aggregated groups' in `vol_scale`). `modes`: the continuation (`shader_graph.Continuation`) of
  each material row the frame shows (0 past its rows): a GI root traces reflections at a hit that
  continues in the transport (TRANSPORT, or a shell) only. `record`: the roots' wall and sky are
  written. `glow`: surfaces and media emit (0: a relight slot of lights or the sky alone, whose
  emission the constant slot takes).

  The targets (`gi_commit`), by unit: a probe's light `total` and fixed light `fixed`, its wall
  `dist`, sky `sky` and bounce hit (`weight` 0, `at` -1, `normals` none: the bake traces its
  bounces again); a relight ray's light `total`; a basis ray's groups' light `basis[k, probe, r]`
  (of the bake's unit v = `first_unit` + u: r = v // `nprobe`, probe `first_probe` + v %
  `nprobe`), wall `basis_dist[probe, r]`, sky `basis_sky[probe, r]` and bounce hit `hits` (none).
  Arrays a target does not write are empty."""

  first: ClosestBatch
  key: wp.array1d[wp.vec3i]
  spread: wp.float32
  groups: wp.int32
  sky_group: wp.int32
  record: wp.int32
  glow: wp.int32
  group_of: wp.array1d[wp.int32]
  group_is_unit: wp.array1d[wp.int32]
  cube: Cube
  vol_scale: wp.float32
  modes: wp.array1d[wp.uint8]
  total: wp.array1d[wp.vec3]
  fixed: wp.array1d[wp.vec3]
  dist: wp.array1d[wp.float32]
  sky: wp.array1d[wp.float32]
  weight: wp.array1d[wp.vec3]
  at: wp.array1d[wp.float32]
  normals: wp.array1d[wp.vec2ui]
  basis: wp.array3d[wp.vec3]
  basis_dist: wp.array2d[wp.float32]
  basis_sky: wp.array2d[wp.float32]
  hits: gi_kernels.RayHits
  nprobe: wp.int32
  first_probe: wp.int32
  first_unit: wp.int32


@wp.struct
class TransportWork:
  """The block's buffers besides the pool (`make_advance_transport`): the control words, the trace
  batch (Q slots), the bounded shadow batch (Q W slots, its accumulators one per lane: the roots'
  radiance until committed, then two per soft area shadow item: `TransportArea`; a GI root's
  staged rows, `GiRoots`; its pool fields set per kernel), the shadow budget rows, the chunk batch
  camera roots commit to (its per-sample accumulators, read by the chunk's finalize), the media,
  the soft area shadows, the execution guards (a bent path's boundary events, a tree's
  continuation events), what the roots are (`GOAL_*`) and the GI roots' (`GiRoots`)."""

  ctl: wp.array1d[wp.int32]
  cb: ClosestBatch
  sq: BoundedShadowBatch
  bq: BudgetQueue
  target: ShadowBatch
  media: medium.MediaView
  area: TransportArea
  tree_guard: wp.int32
  goal: wp.int32
  gi: GiRoots


@wp.func
def area_resolve(
  # Model:
  sq: BoundedShadowBatch,
  # Out:
  area: TransportArea,
  # In:
  lane: int,
):
  """Adds lane `lane`'s soft area shadow items, their rays traced, to their pixel's sums and state
  (`TransportArea`) and clears them."""
  soft = wp.vec3(0.0)
  hard = wp.vec3(0.0)
  total = wp.vec3(0.0)
  state = int(0)
  base = lane * area.items
  for j in range(base, base + area.count[lane]):
    c_fade = area.c_fade[j]
    v_rgb = sq.accum_hdr[area.rows + 2 * j]
    lit_soft, lit_hard = area_lib.item_terms(c_fade, area.v_weight[j], v_rgb, sq.accum_hdr[area.rows + 2 * j + 1])
    soft += lit_soft
    hard += lit_hard
    total += c_fade
    state = area_lib.state_of(state, area.v_weight[j], v_rgb)
  at = area.where[lane]
  area.soft[at[0], at[1]] = area.soft[at[0], at[1]] + soft
  area.hard[at[0], at[1]] = area.hard[at[0], at[1]] + hard
  area.total[at[0], at[1]] = area.total[at[0], at[1]] + total
  area.state[at[0], at[1]] = wp.max(area.state[at[0], at[1]], state)
  area.count[lane] = 0


@wp.kernel
def area_compose(
  # In:
  soft: wp.array2d[wp.vec3],
  hard: wp.array2d[wp.vec3],
  total: wp.array2d[wp.vec3],
  state: wp.array2d[wp.int32],
  # Out:
  launch: area_lib.AreaLaunch,
):
  """Pixel (w, adr)'s soft area shadow sums and state (`TransportArea`) into the pass' launch."""
  w, adr = wp.tid()
  area_lib.write_sums(launch, w, adr, soft[w, adr], hard[w, adr], total[w, adr], state[w, adr])


@wp.func
def bounded_batch(
  # Model:
  work: TransportWork,
  lay: TransportLayout,
  # In:
  lane: int,
) -> BoundedShadowBatch:
  """The work's shadow batch addressing lane `lane`'s window in the pool."""
  sq = work.sq
  sq.words = lay.words
  sq.reals = lay.reals
  sq.ev_base = lay.event_base
  sq.extra_base = lay.extra_base
  sq.lanes = lay.q
  sq.width = lay.w
  sq.lane = lane
  return sq


@wp.func
def media_view(
  # Model:
  work: TransportWork,
  lay: TransportLayout,
) -> medium.MediaView:
  """The work's media with the lanes' stacks and shadow stacks in the pool."""
  view = work.media
  view.stack = lane_stack(lay)
  view.shadow = shadow_stack(lay)
  return view


@wp.func
def _load_hit(
  # Model:
  lay: TransportLayout,
  # In:
  lane: int,
) -> wp.vec4ui:
  """Lane `lane`'s current hit (`VisBuffer` words)."""
  return wp.vec4ui(
    wp.uint32(get_i(lay, lay.event_base, wp.static(EV_HIT), lane)),
    wp.uint32(get_i(lay, lay.event_base, wp.static(EV_HIT) + 1, lane)),
    wp.uint32(get_i(lay, lay.event_base, wp.static(EV_HIT) + 2, lane)),
    wp.uint32(get_i(lay, lay.event_base, wp.static(EV_HIT) + 3, lane)),
  )


@wp.func
def _store_hit(
  # Model:
  lay: TransportLayout,
  # In:
  lane: int,
  v: wp.vec4ui,
):
  """Stores lane `lane`'s current hit."""
  for k in range(4):
    set_i(lay, lay.event_base, wp.static(EV_HIT) + k, lane, wp.int32(v[k]))


@wp.func
def _phase(lay: TransportLayout, lane: int) -> int:
  """Lane `lane`'s phase."""
  return get_i(lay, lay.event_base, wp.static(EV_PHASE), lane)


@wp.func
def _set_phase(lay: TransportLayout, lane: int, phase: int):
  """Sets lane `lane`'s phase."""
  set_i(lay, lay.event_base, wp.static(EV_PHASE), lane, phase)


@wp.struct
class SegmentEnd:
  """Where a state's segment ends (`make_advance_transport`'s `segment_end`): its hit, the distance
  along its ray, and a visible light in front of a camera path (its radiance)."""

  hit: Hit
  t_end: float
  lit_end: bool
  light: wp.vec3


@wp.struct
class Child:
  """A continuation of a surface event (`make_advance_transport`'s children)."""

  valid: wp.bool
  origin: wp.vec3
  direction: wp.vec3
  beta: wp.vec3
  kind: wp.int32
  reflect: wp.int32
  spread: wp.float32
  footprint: wp.float32
  remaining: wp.float32
  layers: wp.int32
  cross: wp.bool
  unoccluded: wp.vec3
  normal: wp.vec3


@wp.struct
class SurfaceEvent:
  """What a surface event's emission and children read (`surface_event`): the hit, the leaf of
  the material it shows (`graph.begin_hit`'s root row, leaf count and shading point, the leaf's
  ordinal, row and weight), its surface and coverage, the interface or layer it makes."""

  hit: Hit
  point: wp.vec3
  cone: float
  mat_id: int
  nleaf: int
  gctx: graph.ShadingPoint
  glane: int
  ordinal: int
  cursor: int
  part: int
  hit_shell: int
  leaf: int
  w: float
  fixed: bool
  beta: wp.vec3
  surf: material.Surface
  normal: wp.vec3
  cover: layer.Coverage
  shell: int
  medium: int
  ior: float
  real: bool
  enter: bool
  n1: float
  n2: float
  scale: wp.vec3
  next_t: float
  next_tint: wp.vec3
  next_dir: wp.vec3
  next_spread: float
  counted: int
  opt_normal: wp.vec3


@wp.func
def graph_ray(kind_word: int, goal: int) -> int:
  """The `graph.RAY_*` bits of a state's ray (kind word `kind_word`) of a root of `goal`, as the
  wavefront's layers and reflections pass them: a reflection path's glossy reflection; a root's
  path past a transmission its (rough: glossy, else singular) transmission, past a total internal
  reflection its reflection, else its root's ray (a camera ray; a GI root's diffuse one)."""
  if (kind_word & wp.static(KIND_MASK)) == wp.static(KIND_REFLECTION):
    return wp.static(graph.RAY_GLOSSY | graph.RAY_REFLECTION)
  lobe = wp.where((kind_word & wp.static(KIND_ROUGH)) != 0, wp.static(graph.RAY_GLOSSY), wp.static(graph.RAY_SINGULAR))
  if (kind_word & wp.static(KIND_TRANSMITTED)) != 0:
    return wp.static(graph.RAY_TRANSMISSION) | lobe
  if (kind_word & wp.static(KIND_BOUNCED)) != 0:
    return wp.static(graph.RAY_REFLECTION) | lobe
  return wp.where(goal == wp.static(GOAL_CAMERA), wp.static(graph.RAY_CAMERA), wp.static(graph.RAY_DIFFUSE))


@wp.func
def write_start(
  # Model:
  lay: TransportLayout,
  # In:
  k: int,
  lane: int,
  shell: int,
  medium_row: int,
  leaf: int,
  ior: float,
  normal: wp.vec3,
):
  """Writes the shadow start of lane `lane` (input slot `k`; `wf_common.START_*`): its stack's size,
  the shell its shading point lies on (-1: none) with the medium row, leaf row and refraction
  index it is crossed with, the point's geometric normal, then the state's pixel, camera,
  pending depth, ray cone, channel, sample and key."""
  b = lay.in_base
  s = lay.out_base
  set_i(lay, s, wp.static(START_SIZE), lane, get_i(lay, b, wp.static(S_STACK), k))
  set_i(lay, s, wp.static(START_SHELL), lane, shell)
  set_i(lay, s, wp.static(START_MEDIUM), lane, medium_row)
  set_v(lay, s, wp.static(START_NORMAL), lane, normal)
  set_i(lay, s, wp.static(START_PIXEL), lane, get_i(lay, b, wp.static(S_PIXEL), k))
  set_i(lay, s, wp.static(START_CAMERA), lane, get_i(lay, b, wp.static(S_CAMERA), k))
  set_i(lay, s, wp.static(START_DEPTH), lane, get_i(lay, b, wp.static(S_SPLIT), k))
  set_i(lay, s, wp.static(START_LEAF), lane, leaf)
  set_f(lay, s, wp.static(START_IOR), lane, ior)
  travelled = get_f(lay, b, wp.static(S_TRAVELLED), k)
  spread = get_f(lay, b, wp.static(S_SPREAD), k)
  set_f(lay, s, wp.static(START_FOOTPRINT), lane, get_f(lay, b, wp.static(S_FOOTPRINT), k) + spread * travelled)
  set_f(lay, s, wp.static(START_SPREAD), lane, spread)
  set_i(lay, s, wp.static(START_CHANNEL), lane, get_i(lay, b, wp.static(S_CHANNEL), k))
  set_i(lay, s, wp.static(START_SAMPLE), lane, get_i(lay, b, wp.static(S_SAMPLE), k))
  set_i(lay, s, wp.static(START_KEY_LO), lane, get_i(lay, b, wp.static(S_KEY_LO), k))
  set_i(lay, s, wp.static(START_KEY_HI), lane, get_i(lay, b, wp.static(S_KEY_HI), k))


@wp.func
def entry_row(tables: graph.GraphTables, media: medium.MediumTable, mat_id: int, base: int) -> int:
  """The medium row a solid leaf of material `mat_id` (base row `base`) enters: the material's own
  when its graph has a volume (`upload.optics.graph_volumes`), else the base row's."""
  if mat_id >= 0 and mat_id < tables.roots.shape[0] and tables.roots[mat_id, wp.static(ROOT_VOLUME)] >= 0:
    if mat_id < media.world and media.ior[mat_id] > 0.0:
      return mat_id
  return base


@wp.func
def entry_ordinal(tables: graph.GraphTables, mat_id: int, leaf: int, medium_row: int) -> int:
  """The ordinal under material `mat_id` of the leaf a shell was entered through (leaf row
  `leaf`, medium row `medium_row`): that leaf's when the material holds it, else its first leaf
  of that base row, else 0 (a material without leaves is its own leaf 0)."""
  if mat_id < 0 or mat_id >= tables.roots.shape[0]:
    return 0
  n = tables.roots[mat_id, wp.static(ROOT_NLEAF)]
  first = tables.roots[mat_id, wp.static(ROOT_LEAF)]
  if n == 0:
    return 0
  if leaf >= first and leaf < first + n:
    return leaf - first
  for ordinal in range(n):
    if tables.leaves[first + ordinal, wp.static(LEAF_MATERIAL)] == medium_row:
      return ordinal
  return 0


@functools.cache
def make_advance_transport():  # noqa: C901, PLR0915 (the transport step kernels)
  """The kernels of one transport round (`WAVEFRONT_FEATURES`, `WavefrontGeo`,
  `LayeredMaterials`): `init` (the block's roots from its camera samples and their first hits),
  `prep` (the rays of the lanes to trace into the trace batch), `event` (a traced segment's
  transmittance and emission through the medium on top, a background or a visible light, else a
  surface event), `emit` (a surface event's local terms and its shadow rays into the lane's
  window: the wavefront layers' `make_layer_terms`, the bounded direct shapers, the reflection
  hits' ambient and direct terms) and `next` (the next window, the next child depth first with
  its siblings' parent pending, a pending parent resumed, or the root committed)."""
  f = WAVEFRONT_FEATURES
  begin_hit = graph.make_begin_hit(f)
  leaf_surface = graph.make_leaf_surface(f)
  leaf_events = make_leaf_events(f)
  leaf_parts = leaf_events.leaf_parts
  next_cursor = leaf_events.next_cursor
  leaf_aovs = graph.make_leaf_aovs(f)
  layer_terms = make_layer_terms()
  cover_fn = layer.make_coverage(f, fold=True)
  bg_fn = make_background(f)
  shading_lobes = material.lobes_of(f)
  hit_ambient = ambient.make_hit_ambient(f)
  relative_emission = material.make_relative_emission(f)
  panel_emissive = reflections._make_panel_emissive(f)
  write_hit = first_hit.make_write_hit(f)
  eval_primary_ray, eval_pixel_cone = make_camera_dispatch()
  shade_direct_lean, shade_direct_budgeted, shade_hit_direct = make_direct_shapers(True)
  area_items = make_area_items(True)
  options = wf_kernel_options(max_registers=None)
  # The GI roots' shading (`GiRoots`): the probe kernels' lobes, light and bounce (`wf_gi`).
  from raywarp.core.kernels import wf_gi  # noqa: PLC0415 (the GI kernels import the transport's callers)

  gi_lobes = material.lobes_of(WAVEFRONT_GI_FEATURES)
  probe_light = wf_gi.make_probe_light(True)
  probe_bounce, basis_light = wf_gi.probe_bounce, wf_gi.basis_light
  basis_eval, _basis_source = make_gi_light_evaluators()
  basis_context, basis_unshadowed = basis_eval.context, basis_eval.unshadowed
  emit_light_shadows = make_shadow_emitters(True).light_shadows

  @wp.func
  def sample_pixel(
    # Model:
    cams: Cameras,
    out: OutputArrays,
    chunk: WavefrontChunk,
    # In:
    i: int,
  ) -> tuple[int, Pixel, int, int, int, int]:
    """(world, pixel, sub-sample, column, row, chunk pixel) of chunk sample `i` (the world -1
    without one), as `shade_primary` decodes it."""
    n_aa = chunk.spp
    if n_aa == 1:
      pix_idx = i
      sub = 0
      sy = 0
      sx = 0
    else:
      pix_idx = fast_div(i, n_aa * n_aa, chunk.spp2_mul, chunk.spp2_shift)
      sub = i - pix_idx * n_aa * n_aa
      sy = fast_div(sub, n_aa, chunk.spp_mul, chunk.spp_shift)
      sx = sub - sy * n_aa
    if chunk.chunk_worlds <= 1:
      w_local = 0
      local_ray = pix_idx
    else:
      w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
      local_ray = pix_idx - w_local * chunk.chunk_nray
    worldid, rayid = camera.launch_ids(cams, chunk.nunit, chunk.world_offset + w_local, chunk.ray_offset + local_ray)
    pix = Pixel()
    pix.camid = -1
    if worldid >= 0:
      pix = camera.setup_pixel(cams, out, True, worldid, rayid)
      if pix.camid != -1:
        pix = _apply_rolling_shutter(pix, chunk.prev_camera, chunk.prev_count, worldid)
        pix = _apply_jitter(pix, chunk.jitter, worldid)
    return worldid, pix, sub, sx, sy, pix_idx

  @wp.func
  def sample_ray(
    # Model:
    cams: Cameras,
    chunk: WavefrontChunk,
    # In:
    pix: Pixel,
    sub: int,
    sx: int,
    sy: int,
  ) -> tuple[wp.vec3, wp.vec3, float, wp.vec3]:
    """(origin, direction, max distance, depth axis) of a sample's camera ray (`shade_primary`)."""
    n_aa = chunk.spp
    centred = n_aa > 1 and (chunk.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0
    if sub == 0 and (n_aa == 1 or centred or not pix.want_rgb):
      return eval_primary_ray(cams, chunk.cam_model, pix, 1, 0, 0)
    return eval_primary_ray(cams, chunk.cam_model, pix, n_aa, sx, sy)

  @wp.kernel(**options)
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def init(  # noqa: PLR0915 (a camera sample's whole root state)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    cams: Cameras,
    # In:
    seed: wp.array1d[wp.int32],
    chunk: WavefrontChunk,
    vis: VisBuffer,
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: TransportWork,
    # Out:
    out: OutputArrays,
  ):
    """When a block starts (CTL_INIT), lane `tid` < CTL_ROOTS starts chunk sample CTL_START + `tid`
    in input slot `tid`: its camera ray, unit throughput, an empty stack (`trace_camera_stacks`
    fills it) and its first hit (`vis`); the lanes past the roots are idle. A sample without a
    color camera writes its observation outputs from its first hit as `shade_primary` does and
    commits nothing."""
    lane = wp.tid()
    lay = layout_of(words, reals, work.ctl)
    if lane >= lay.q or work.ctl[wp.static(CTL_INIT)] == 0:
      return
    for c in range(wp.static(EVENT_WORDS)):
      set_i(lay, lay.event_base, c, lane, 0)
    work.sq.accum_hdr[lane] = wp.vec3(0.0)
    set_i(lay, lay.in_base, wp.static(S_LANE), lane, -1)
    area = work.area
    if area.items > 0:
      area.count[lane] = 0
    if lane >= work.ctl[wp.static(CTL_ROOTS)]:
      return
    i = work.ctl[wp.static(CTL_START)] + lane
    worldid, pix, sub, sx, sy, pix_idx = sample_pixel(cams, out, chunk, i)
    if worldid < 0 or pix.camid == -1:
      work.target.accum_hdr[i] = wp.vec3(0.0)
      return
    if area.items > 0 and sub == 0:
      # The pixel's soft area shadow sums start over (a block run again deeper too).
      adr = camera.buffer_index(pix)
      area.soft[worldid, adr] = wp.vec3(0.0)
      area.hard[worldid, adr] = wp.vec3(0.0)
      area.total[worldid, adr] = wp.vec3(0.0)
      area.state[worldid, adr] = wp.static(area_lib.NONE)
    origin, direction, max_dist, depth_axis = sample_ray(cams, chunk, pix, sub, sx, sy)
    v = load_vis_raw(vis, i)
    if not pix.want_rgb:
      if sub == 0:
        hit = decode_vis_hit_raw(geo, mats, v, worldid, origin, direction)
        primary.write_geometry(out, worldid, pix, hit, depth_axis)
        write_hit(geo, out, worldid, camera.buffer_index(pix), hit, origin, direction)
      work.target.accum_hdr[i] = wp.vec3(0.0)
      return
    pixel_spread, pixel_width = eval_pixel_cone(cams, chunk.cam_model, pix)
    n_aa = chunk.spp
    spread = pixel_spread
    width = pixel_width
    if not (n_aa > 1 and sub == 0):
      spread = pixel_spread / float(n_aa)
      width = pixel_width / float(n_aa)
    centred = n_aa > 1 and (chunk.trace_flags & wp.static(THIN_CENTRED_FIRST)) != 0
    obs_here = sub == 0 and (n_aa == 1 or centred)
    if chunk.temporal_frame.shape[0] > 0:
      stream = seeds.temporal_pixel_stream(sub, chunk.temporal_frame[worldid])
    else:
      stream = seeds.pixel_stream(2 * sub)
    b = lay.in_base
    set_v(lay, b, wp.static(S_ORIGIN), lane, origin)
    set_v(lay, b, wp.static(S_DIRECTION), lane, direction)
    set_v(lay, b, wp.static(S_BETA), lane, wp.vec3(1.0))
    set_f(lay, b, wp.static(S_REMAINING), lane, max_dist)
    set_f(lay, b, wp.static(S_TRAVELLED), lane, 0.0)
    set_f(lay, b, wp.static(S_SPREAD), lane, spread)
    set_f(lay, b, wp.static(S_FOOTPRINT), lane, width)
    set_f(lay, b, wp.static(S_PDF), lane, 0.0)
    set_i(lay, b, wp.static(S_WORLD), lane, worldid)
    set_i(lay, b, wp.static(S_CAMERA), lane, pix.camid)
    set_i(lay, b, wp.static(S_PIXEL), lane, pix_idx)
    set_i(lay, b, wp.static(S_SAMPLE), lane, i)
    set_i(lay, b, wp.static(S_LANE), lane, lane)
    set_i(lay, b, wp.static(S_KIND), lane, wp.static(KIND_CAMERA))
    set_i(lay, b, wp.static(S_CHANNEL), lane, wp.static(CHANNEL_RGB))
    set_i(lay, b, wp.static(S_EVENT), lane, 0)
    set_i(lay, b, wp.static(S_LAYERS), lane, 0)
    set_i(lay, b, wp.static(S_SCATTER), lane, 0)
    set_i(lay, b, wp.static(S_REFLECT), lane, 0)
    set_i(lay, b, wp.static(S_STACK), lane, 0)
    set_i(lay, b, wp.static(S_RNG), lane, stream)
    set_i(lay, b, wp.static(S_KEY_LO), lane, seeds.shading_seed(seed[0], worldid, pix.lens.adr, pix.px, pix.py, pix.width))
    set_i(lay, b, wp.static(S_KEY_HI), lane, i)
    set_i(lay, b, wp.static(S_SPLIT), lane, 0)
    set_i(lay, b, wp.static(S_NEXT_LEAF), lane, 0)
    set_i(lay, b, wp.static(S_NEXT_EVENT), lane, 0)
    flags = wp.where(obs_here, wp.static(ROOT_OBS), 0)
    if obs_here and (out_on(out.bits, wp.static(OUT_DIRECT)) or out_on(out.bits, wp.static(OUT_INDIRECT))):
      flags = flags | wp.static(ROOT_AOV | ROOT_AOV_OUT)
    elif obs_here and area.items > 0:
      flags = flags | wp.static(ROOT_AOV)
    set_i(lay, lay.root_base, wp.static(R_FLAGS), lane, flags)
    set_i(lay, lay.root_base, wp.static(R_PATH_EVENTS), lane, 0)
    set_i(lay, lay.root_base, wp.static(R_TREE_EVENTS), lane, 0)
    set_i(lay, lay.root_base, wp.static(R_SAMPLE), lane, sub)
    set_i(lay, lay.root_base, wp.static(R_PIXEL), lane, camera.buffer_index(pix))
    set_f(lay, lay.root_base, wp.static(R_SPAWN), lane, 0.0)
    set_f(lay, lay.root_base, wp.static(R_PSCALE), lane, 1.0)
    work.sq.accum_direct[lane] = wp.vec3(0.0)
    work.sq.accum_indirect[lane] = wp.vec3(0.0)
    _store_hit(lay, lane, v)
    _set_phase(lay, lane, wp.static(PHASE_EVENT))
    if obs_here and vis_gi(v) == -1:
      adr = camera.buffer_index(pix)
      miss = no_hit(0.0)
      primary.write_geometry(out, worldid, pix, miss, depth_axis)
      write_hit(geo, out, worldid, adr, miss, origin, direction)
      set_i(lay, lay.root_base, wp.static(R_FLAGS), lane, flags & wp.static(ROOT_AOV_OUT))

  @wp.kernel(**options)
  def prep(
    # In:
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: TransportWork,
  ):
    """Writes input slot `tid`'s ray into the trace batch when its lane traces this round (its
    remaining distance as the ray's length), an empty ray otherwise."""
    k = wp.tid()
    lay = layout_of(words, reals, work.ctl)
    active = work.ctl[wp.static(CTL_ACTIVE)]
    if k == 0:
      work.cb.count[0] = active
    if k >= active:
      return
    lane = get_i(lay, lay.in_base, wp.static(S_LANE), k)
    if lane < 0 or _phase(lay, lane) != wp.static(PHASE_TRACE):
      work.cb.ray0[k] = wp.vec4(0.0)
      return
    o = get_v(lay, lay.in_base, wp.static(S_ORIGIN), k)
    work.cb.ray0[k] = wp.vec4(o[0], o[1], o[2], get_f(lay, lay.in_base, wp.static(S_REMAINING), k))
    work.cb.direction[k] = get_v(lay, lay.in_base, wp.static(S_DIRECTION), k)
    world = get_i(lay, lay.in_base, wp.static(S_WORLD), k)
    work.cb.meta[k] = wp.vec2i(_pack_wf(world, 0), -1)

  @wp.func
  def surface_event(  # noqa: PLR0915 (the leaf, its surface and its interface or layer)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    env: EnvironmentArrays,
    view: medium.MediaView,
    lay: TransportLayout,
    # In:
    k: int,
    lane: int,
    cursor: int,
    goal: int,
  ) -> SurfaceEvent:
    """Lane `lane`'s surface event (input slot `k`; its root of `goal`) at the first live part from
    `cursor` on
    (`next_cursor`: a leaf of the material its hit shows that weighs > 0, a part of its split of
    share > 0; cursor -1 and weight 0 past the last): its graph run at the hit again
    (`graph.begin_hit`: a lane's scratch holds the graph of the last hit it ran at), the leaf's
    surface and weight (`graph.make_leaf_surface`), its coverage, and the throughput the part
    carries (the state's times the leaf's weight and the part's share, taken once). On a shell
    the lane is inside, the leaf it entered through with weight 1 (an exit is not mixed again);
    on one it is not, a leaf entering a solid (`leaf_parts`) makes an interface with the index it
    resolves, an opaque surface and a straight pass; any other leaf an ordinary layer. At an
    interface, the one the stack sees (real or not, entering or leaving, the indices on both
    sides) and the share of the throughput its surface terms take (the throughput entering a
    real interface, none leaving one or at a false one; the entry part is fully transmissive: no
    diffuse share, which the opacity floor of clear glass keeps elsewhere, `derive.materials`);
    at a layer the wavefront layers' compositing (`_wf_blend_smooth` without the 2-slot stack:
    the layer's share, the continuation's throughput, tint, direction and spread, the layer
    counted)."""
    b = lay.in_base
    ev = SurfaceEvent()
    worldid = get_i(lay, b, wp.static(S_WORLD), k)
    origin = get_v(lay, b, wp.static(S_ORIGIN), k)
    direction = get_v(lay, b, wp.static(S_DIRECTION), k)
    spread = get_f(lay, b, wp.static(S_SPREAD), k)
    size = get_i(lay, b, wp.static(S_STACK), k)
    ev.hit = decode_vis_hit_raw(geo, mats, _load_hit(lay, lane), worldid, origin, direction)
    ev.point = origin + direction * ev.hit.dist
    ev.cone = get_f(lay, b, wp.static(S_FOOTPRINT), k) + spread * get_f(lay, b, wp.static(S_TRAVELLED), k)
    ev.glane = graph.lane_of(wp.int64(lane), mats.graph_scratch)
    ray = graph_ray(get_i(lay, b, wp.static(S_KIND), k), goal)
    mat_id, nleaf, gctx = begin_hit(
      geo, mats, cams, out, worldid, ev.hit, ev.point, direction, ev.cone, get_i(lay, b, wp.static(S_CAMERA), k), ray, ev.glane
    )
    ev.mat_id = mat_id
    ev.nleaf = nleaf
    ev.gctx = gctx
    shell = medium.shell_of(view.shells, ev.hit.instance_id, ev.hit.face_id)
    slot = int(-1)
    if shell >= 0:
      slot = medium.find_shell(view.stack, size, lane, shell)
    ev.fixed = slot >= 0
    shelled = shell >= 0 and not ev.fixed
    ev.hit_shell = wp.where(shelled, shell, -1)
    entered = int(-1)
    if ev.fixed:
      entered = medium.slot_medium(view.stack, slot, lane)
      ev.ordinal = entry_ordinal(mats.graph, mat_id, medium.slot_leaf(view.stack, slot, lane), entered)
      ev.cursor = ev.ordinal * wp.static(LEAF_PARTS) + wp.static(PART_ENTRY)
    else:
      ev.cursor = next_cursor(
        geo, mats, view.table, worldid, ev.hit, ev.point, direction, ev.cone, mat_id, cursor, ev.glane, shelled
      )
      ev.ordinal = wp.where(ev.cursor >= 0, ev.cursor // wp.static(LEAF_PARTS), -1)
    ev.part = wp.where(ev.cursor >= 0, ev.cursor % wp.static(LEAF_PARTS), wp.static(PART_ENTRY))
    ordinal_at = wp.max(ev.ordinal, 0)
    leaf, base, w, surf, normal = leaf_surface(
      geo, mats, worldid, ev.hit, ev.point, direction, ev.cone, mat_id, ordinal_at, gctx, ev.glane, mats.graph_scratch
    )
    shares, solid, entry_ior = leaf_parts(
      geo, mats, view.table, worldid, ev.hit, ev.point, direction, ev.cone, mat_id, ordinal_at, ev.glane, shelled
    )
    ev.leaf = leaf
    ev.w = wp.where(ev.fixed, 1.0, wp.where(ev.ordinal >= 0, w * shares[ev.part], 0.0))
    ev.beta = get_v(lay, b, wp.static(S_BETA), k) * ev.w
    ev.normal = normal
    opt_hit = _optics_hit(geo, worldid, ev.hit)
    ev.opt_normal = opt_hit.normal
    ev.surf = surf
    ev.cover = cover_fn(geo, env, surf, normal, direction, opt_hit)
    ev.shell = -1
    ev.medium = -1
    ev.ior = 0.0
    if solid and ev.part == wp.static(PART_ENTRY):
      ev.medium = entry_row(mats.graph, view.table, mat_id, base)
      ev.ior = entry_ior
    elif ev.fixed:
      ev.medium = entered
      ev.ior = medium.slot_ior(view.stack, slot, lane)
    ev.next_dir = direction
    ev.next_spread = spread
    ev.next_tint = ev.beta
    ev.next_t = 1.0
    ev.counted = 0
    if ev.medium >= 0:
      ev.shell = shell
      # A solid is fully transmissive (`optics.solid_materials`): its interface reflects and
      # transmits, without the diffuse share the opacity floor of clear glass keeps elsewhere
      # (`derive.materials`).
      surf.alpha = 0.0
      ev.surf = surf
      it = medium.interface_at(
        view.table,
        view.shells,
        view.stack,
        size,
        lane,
        ev.shell,
        ev.medium,
        ev.ior,
        ev.hit.normal,
        direction,
      )
      ev.real = it.real
      ev.enter = it.enter
      ev.n1 = it.n1
      ev.n2 = it.n2
      ev.scale = wp.where(it.real and it.enter, ev.beta, wp.vec3(0.0))
      return ev
    if ev.part == wp.static(PART_THROUGH):
      # The uncovered share passes on straight, entering nothing (a camera ray stays one).
      ev.cover.specular_only = False
      ev.scale = wp.vec3(0.0)
      ev.next_tint = ev.beta
      ev.counted = 1
      return ev
    if ev.part == wp.static(PART_SURFACE):
      # The covered share that does not transmit: an opaque surface.
      surf.alpha = 1.0
      surf.specular_only = False
      ev.surf = surf
      ev.cover = cover_fn(geo, env, surf, normal, direction, opt_hit)
    p = env.params
    bits = mats.bits & ~wp.static(toggles.CLASS_GLASS)
    # The layer's share and continuation per unit throughput (`_wf_blend_smooth` is linear in its
    # throughput and tint), times the leaf's.
    share, next_t, next_tint, next_dir, next_spread, counted, _m = _wf_blend_smooth(
      mats.instance_optics,
      bits,
      p.rt.flags,
      geo.bits2,
      1.0,
      wp.vec3(1.0),
      ev.cover,
      direction,
      opt_hit,
      spread,
      layer.empty_medium_stack(),
      0,
      ev.normal,
    )
    ev.scale = wp.cw_mul(share, ev.beta)
    ev.next_t = next_t
    ev.next_tint = wp.cw_mul(next_tint, ev.beta)
    ev.next_dir = next_dir
    ev.next_spread = next_spread
    ev.counted = counted
    return ev

  @wp.func
  def observe(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    cams: Cameras,
    env: EnvironmentArrays,
    lay: TransportLayout,
    # In:
    chunk: WavefrontChunk,
    lane: int,
    worldid: int,
    i: int,
    ev: SurfaceEvent,
    direction: wp.vec3,
    travelled: float,
    miss: bool,
    # Out:
    out: OutputArrays,
  ):
    """Writes chunk sample `i`'s observation outputs (depth, segment, first hit, surface AOVs) at
    its surface event `ev` (reached along `direction`), `travelled` metres along its camera ray
    (`miss`: none, the ray leaves the scene), and clears its root's ROOT_OBS. The surface AOVs of a
    hit with several live leaves are theirs summed by weight (`graph.make_leaf_aovs`), as the
    wavefront's primary writes them."""
    _w, pix, sub, sx, sy, _p = sample_pixel(cams, out, chunk, i)
    o, d, _m, depth_axis = sample_ray(cams, chunk, pix, sub, sx, sy)
    adr = camera.buffer_index(pix)
    obs_hit = no_hit(0.0)
    if not miss:
      obs_hit = ev.hit
      obs_hit.dist = travelled
    primary.write_geometry(out, worldid, pix, obs_hit, depth_axis)
    write_hit(geo, out, worldid, adr, obs_hit, o, d)
    if not miss:
      p = env.params
      exposure = exposure_at(env.exposure, worldid)
      nlive, _first = graph.live_leaves(mats.graph, ev.mat_id, ev.glane, mats.graph_scratch)
      if nlive > 1:
        bc, nm, ro, me, em = leaf_aovs(
          geo,
          mats,
          worldid,
          ev.hit,
          ev.point,
          direction,
          ev.cone,
          ev.mat_id,
          ev.nleaf,
          ev.gctx,
          ev.glane,
          exposure,
          p.relative_emission,
          env.dfg_lut,
          True,
        )
        merged = ev.surf
        merged.perceptual_roughness = ro
        merged.metallic = me
        write_primary_surface_aovs(out, worldid, adr, bc, nm, merged, em)
      else:
        em = emission_radiance(ev.surf.emissive, exposure, relative_emission(p.relative_emission, ev.surf))
        write_primary_surface_aovs(out, worldid, adr, ev.cover.base_color, ev.normal, ev.surf, em)
    flags = get_i(lay, lay.root_base, wp.static(R_FLAGS), lane)
    set_i(lay, lay.root_base, wp.static(R_FLAGS), lane, flags & ~wp.static(ROOT_OBS))

  @wp.func
  def gi_glow_group(work: TransportWork) -> int:
    """The group a GI root's ambient light and emission (of surfaces and media) count in
    (`GiRoots`): a basis bake's past its sky group (the sky group without one), else 0."""
    gi = work.gi
    if work.goal != wp.static(GOAL_BASIS):
      return 0
    return wp.where(gi.sky_group + 1 < gi.groups, gi.sky_group + 1, gi.sky_group)

  @wp.func
  def gi_fixed(
    # Model:
    work: TransportWork,
    # In:
    lane: int,
    group: int,
    val: wp.vec3,
  ):
    """Adds fixed light `val` (of basis group `group`) of lane `lane`'s GI root to its staged rows
    (`GiRoots`): a probe ray's to its light and its fixed light, a relight ray's to its light, a
    basis ray's to its group's; a basis bounce takes none."""
    goal = work.goal
    if goal == wp.static(GOAL_BASIS):
      row = lane * work.gi.groups + group
      work.sq.accum_hdr[row] = work.sq.accum_hdr[row] + val
    elif goal == wp.static(GOAL_PROBE) or goal == wp.static(GOAL_RELIGHT):
      work.sq.accum_hdr[lane] = work.sq.accum_hdr[lane] + val
      if goal == wp.static(GOAL_PROBE):
        work.sq.accum_direct[lane] = work.sq.accum_direct[lane] + val

  @wp.func
  def gi_miss(
    # Model:
    env: EnvironmentArrays,
    lay: TransportLayout,
    work: TransportWork,
    # In:
    base: int,
    k: int,
    lane: int,
    beta: wp.vec3,
  ):
    """A GI root's path (the state at `k` of the region at `base`) leaves the scene with
    throughput `beta`: past its layers (no distance left) it ends dark; else it takes the ambient
    light and the environment along it (`ENV_LIT`) at its spread once (a basis ray's environment
    in its sky group, its ambient light in the next), and a path that left no surface by a
    reflection adds its mean throughput (of its spectral channel alone) to its root's sky."""
    if get_f(lay, base, wp.static(S_REMAINING), k) <= 0.0 or work.goal == wp.static(GOAL_BOUNCE):
      return
    worldid = get_i(lay, base, wp.static(S_WORLD), k)
    direction = get_v(lay, base, wp.static(S_DIRECTION), k)
    p = env.params
    amb = env.ambient_radiance[table_row(worldid, env.ambient_radiance.shape[0])]
    sky = wp.vec3(0.0)
    if (env.bits & wp.static(toggles.SETTING_ENV_LIT)) != 0 and (p.rt.flags & wp.static(toggles.ENV_LIT)) != 0:
      sky = env_radiance(env, p, worldid, direction, get_f(lay, base, wp.static(S_SPREAD), k))
    if work.goal == wp.static(GOAL_BASIS):
      gi_fixed(work, lane, gi_glow_group(work), wp.cw_mul(beta, amb))
      gi_fixed(work, lane, work.gi.sky_group, wp.cw_mul(beta, sky))
    else:
      gi_fixed(work, lane, 0, wp.cw_mul(beta, amb + sky))
    if work.gi.record != 0 and (get_i(lay, base, wp.static(S_KIND), k) & wp.static(KIND_DEFLECTED)) == 0:
      channel = get_i(lay, base, wp.static(S_CHANNEL), k)
      mean = (beta[0] + beta[1] + beta[2]) * wp.static(1.0 / 3.0)
      if channel >= 0:
        mean = beta[channel] * wp.static(1.0 / 3.0)
      set_f(lay, lay.root_base, wp.static(R_SKY), lane, get_f(lay, lay.root_base, wp.static(R_SKY), lane) + mean)

  @wp.func
  def gi_cover(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    env: EnvironmentArrays,
    view: medium.MediaView,
    lay: TransportLayout,
    # In:
    k: int,
    lane: int,
    ev: SurfaceEvent,
  ) -> float:
    """How far the hit of lane `lane`'s surface event `ev` (input slot `k`) covers the ray as a GI
    root's wall, in [0, 1]: its live leaves' sum by weight of an ordinary leaf's opacity (1 with
    transparency off; a MASK it fails, a Transparent leaf: 0) and a solid leaf's covered share
    that does not enter (a (1 - t)) plus its entering one (a t) where the interface changes the
    index; an exit through the leaf the path entered by: 1 where it changes the index (a medium's
    bound of one index on both sides covers nothing)."""
    if ev.fixed:
      return wp.where(ev.real and ev.n1 != ev.n2, 1.0, 0.0)
    b = lay.in_base
    worldid = get_i(lay, b, wp.static(S_WORLD), k)
    direction = get_v(lay, b, wp.static(S_DIRECTION), k)
    size = get_i(lay, b, wp.static(S_STACK), k)
    p = env.params
    layered = (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (env.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
    shelled = ev.hit_shell >= 0
    total = float(0.0)
    for ordinal in range(graph.leaf_count(mats.graph, ev.mat_id)):
      _leaf, base, w = graph.graph_leaf(mats.graph, ev.mat_id, ordinal, ev.glane, mats.graph_scratch)
      if w <= 0.0:
        continue
      shares, solid, entry_ior = leaf_parts(
        geo, mats, view.table, worldid, ev.hit, ev.point, direction, ev.cone, ev.mat_id, ordinal, ev.glane, shelled
      )
      value = float(1.0)
      if solid:
        row = entry_row(mats.graph, view.table, ev.mat_id, base)
        it = medium.interface_at(
          view.table, view.shells, view.stack, size, lane, ev.hit_shell, row, entry_ior, ev.hit.normal, direction
        )
        refracts = it.real and it.n1 != it.n2
        value = shares[wp.static(PART_SURFACE)] + wp.where(refracts, shares[wp.static(PART_ENTRY)], 0.0)
      elif layered:
        _l, _b, _w, surf, _n = leaf_surface(
          geo, mats, worldid, ev.hit, ev.point, direction, ev.cone, ev.mat_id, ordinal, ev.gctx, ev.glane, mats.graph_scratch
        )
        value = wp.clamp(surf.alpha, 0.0, 1.0)
      total += w * value
    return wp.clamp(total, 0.0, 1.0)

  @wp.func
  def gi_emit(  # noqa: C901, PLR0915 (a GI root's wall, its blocked branch and every target's light)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    view: medium.MediaView,
    lay: TransportLayout,
    work: TransportWork,
    # In:
    k: int,
    lane: int,
    ev: SurfaceEvent,
  ):
    """`emit` of a GI root's surface event `ev` (lane `lane`, input slot `k`). At the hit's first
    live part, before its leaves split the path (once): on the root's first ray (no bend, no
    reflection) a hit covering it from WALL_COVER on (`gi_cover`) is a candidate wall, the root's
    nearest kept (ROOT_BACK: a fully covering back face of a solid, `gi.kernels.back_face`); a
    fully covering back face (not the exit of a shell the path is inside) ends the path. Then the
    part's local share S (`SurfaceEvent.scale`): a probe or relight ray's leaf's direct light and
    emission S (`wf_gi.make_probe_light`, its shadow rays into the lane's window toward the
    staged rows) and its bounce S times the volume's irradiance there (`wf_gi.probe_bounce`); a
    basis ray's emission to its glow group and each light's of its group (`wf_gi.basis_light`);
    a basis bounce's bounce times each group's cube. The immediate terms are taken in the
    event's first window only."""
    b = lay.in_base
    goal = work.goal
    gi = work.gi
    sq = bounded_batch(work, lay, lane)
    first = get_i(lay, lay.event_base, wp.static(EV_BASE), lane) == 0
    set_i(lay, lay.event_base, wp.static(EV_TOTAL), lane, 0)
    set_i(lay, lay.event_base, wp.static(EV_VALID), lane, 0)
    worldid = get_i(lay, b, wp.static(S_WORLD), k)
    direction = get_v(lay, b, wp.static(S_DIRECTION), k)
    kind_word = get_i(lay, b, wp.static(S_KIND), k)
    leading = ev.fixed or ev.cursor == next_cursor(
      geo, mats, view.table, worldid, ev.hit, ev.point, direction, ev.cone, ev.mat_id, 0, ev.glane, ev.hit_shell >= 0
    )
    if first and leading:
      cover = gi_cover(geo, mats, env, view, lay, k, lane, ev)
      back = cover >= 1.0 and not ev.fixed and gi_kernels.back_face(geo, ev.hit, direction)
      d0 = gi.first.direction[get_i(lay, b, wp.static(S_SAMPLE), k)]
      straight = (kind_word & wp.static(KIND_MASK | KIND_DEFLECTED)) == wp.static(KIND_CAMERA)
      straight = straight and direction[0] == d0[0] and direction[1] == d0[1] and direction[2] == d0[2]
      travelled = get_f(lay, b, wp.static(S_TRAVELLED), k)
      if straight and cover >= wp.static(WALL_COVER) and travelled < get_f(lay, lay.root_base, wp.static(R_DIST), lane):
        set_f(lay, lay.root_base, wp.static(R_DIST), lane, travelled)
        flags = get_i(lay, lay.root_base, wp.static(R_FLAGS), lane)
        flags = wp.where(back, flags | wp.static(ROOT_BACK), flags & ~wp.static(ROOT_BACK))
        set_i(lay, lay.root_base, wp.static(R_FLAGS), lane, flags)
      if back:
        # A solid's back face blocks the path: nothing of it passes or lights.
        set_i(lay, b, wp.static(S_NEXT_EVENT), k, wp.static(EVENT_END))
        _set_phase(lay, lane, wp.static(PHASE_NEXT))
        return
    share = ev.scale
    if wp.length_sq(share) > 0.0:
      surf = ev.surf
      if reflections.panel_light(mats, lit, worldid, ev.hit.instance_id):
        surf.emissive = wp.vec3(0.0)
      view_dir = -direction
      normal = ev.normal
      if goal == wp.static(GOAL_BASIS) or goal == wp.static(GOAL_BOUNCE):
        if wp.dot(normal, view_dir) < 0.0:
          normal = -normal
      nov = wp.max(wp.dot(normal, view_dir), 1.0e-4)
      lobes = gi_lobes(env.dfg_lut, surf, nov)
      if goal == wp.static(GOAL_BOUNCE):
        if first:
          bounce = wp.cw_mul(probe_bounce(lobes, surf), share)
          for g in range(gi.groups):
            e = cube_lib.ambient(gi.cube, g, ev.point, surf.ambient_normal, surf.outward)
            inv = 1.0 / wp.where(gi.group_is_unit[g] != 0, 1.0, gi.vol_scale)
            row = lane * gi.groups + g
            work.sq.accum_hdr[row] = work.sq.accum_hdr[row] + wp.cw_mul(bounce, wp.vec3(e[0], e[1], e[2]) * inv)
      else:
        p = env.params
        exposure = exposure_at(env.exposure, worldid)
        emitted = wp.vec3(0.0)
        if gi.glow != 0:
          emitted = emission_radiance(surf.emissive, exposure, relative_emission(p.relative_emission, surf))
        seed = get_i(lay, b, wp.static(S_KEY_LO), k)
        if goal == wp.static(GOAL_BASIS):
          if first:
            gi_fixed(work, lane, gi_glow_group(work), wp.cw_mul(emitted, share))
          ctx = basis_context(lit, lobes, normal, view_dir, nov)
          shadowed = (geo.rt.flags & wp.static(toggles.SHADOWS)) != 0 and (geo.bits2 & wp.static(toggles.SHADOWS)) != 0
          for li in range(wp.min(lit.nlight, gi.group_of.shape[0])):
            g, light = basis_light(lit, worldid, li, gi.group_of, gi.group_is_unit, gi.groups)
            if g < 0:
              continue
            c, caster = basis_unshadowed(lit, light, lobes, ctx, ev.point, normal, view_dir, nov)
            w_c = wp.cw_mul(c, share)
            if wp.length_sq(w_c) <= 0.0:
              continue
            if shadowed and caster:
              sh_org, sh_n = _thin_shadow_origin_normal(lit, light, lobes, ev.point, normal, surf.origin)
              emit_light_shadows(
                geo, lit, sq, worldid, light, li, ev.point, sh_n, sh_org, seed, li, w_c, lane * gi.groups + g, 0
              )
            elif first:
              gi_fixed(work, lane, g, w_c)
        else:
          sh_flag = wp.where(goal == wp.static(GOAL_PROBE), wp.static(SH_FLAG_DIRECT), 0)
          stream = get_i(lay, b, wp.static(S_RNG), k)
          direct_imm = probe_light(
            geo, lit, sq, worldid, surf, lobes, ev.point, normal, view_dir, nov, share, seed, stream, lane, sh_flag
          )
          if first:
            gi_fixed(work, lane, 0, wp.cw_mul(share, direct_imm + emitted))
            e = irradiance(env.gi, worldid, ev.point, surf.ambient_normal, surf.outward)
            bounce = wp.cw_mul(wp.cw_mul(share, probe_bounce(lobes, surf)), wp.vec3(e[0], e[1], e[2]))
            work.sq.accum_hdr[lane] = work.sq.accum_hdr[lane] + bounce
    write_start(lay, k, lane, ev.shell, ev.medium, ev.leaf, ev.ior, ev.hit.normal)
    _set_phase(
      lay,
      lane,
      wp.where(get_i(lay, lay.event_base, wp.static(EV_VALID), lane) > 0, wp.static(PHASE_SHADOW), wp.static(PHASE_NEXT)),
    )

  @wp.func
  def segment_end(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    lay: TransportLayout,
    # In:
    base: int,
    k: int,
    lane: int,
    goal: int,
  ) -> SegmentEnd:
    """Where the segment of the state at `k` of the region at `base` ends: its hit (the lane's),
    else its remaining distance; for a camera sample's camera path (`goal`), a visible light in
    front."""
    end = SegmentEnd()
    worldid = get_i(lay, base, wp.static(S_WORLD), k)
    origin = get_v(lay, base, wp.static(S_ORIGIN), k)
    direction = get_v(lay, base, wp.static(S_DIRECTION), k)
    end.hit = decode_vis_hit_raw(geo, mats, _load_hit(lay, lane), worldid, origin, direction)
    end.t_end = get_f(lay, base, wp.static(S_REMAINING), k)
    if end.hit.instance_id != -1:
      end.t_end = end.hit.dist
    end.lit_end = False
    end.light = wp.vec3(0.0)
    kind = get_i(lay, base, wp.static(S_KIND), k) & wp.static(KIND_MASK)
    camera_path = kind == wp.static(KIND_CAMERA) and goal == wp.static(GOAL_CAMERA)
    if camera_path and (lit.bits & wp.static(toggles.SCENE_VISIBLE_LIGHTS)) != 0 and lit.nvisible > 0:
      s_res, _li = visible_lights.closest_textured_entry(
        lit.lights, lit.visible, lit.nvisible, lit.extras, worldid, origin, direction, end.t_end
      )
      if s_res[3] > 0.0:
        end.light = wp.vec3(s_res[0], s_res[1], s_res[2])
        end.lit_end = True
        end.t_end = s_res[3]
    return end

  @wp.func
  def finish_segment(
    # Model:
    env: EnvironmentArrays,
    lay: TransportLayout,
    work: TransportWork,
    # In:
    base: int,
    k: int,
    lane: int,
    end: SegmentEnd,
  ):
    """Ends the segment of the state at `k` of the region at `base` (input slot `k` holds it as it
    was) past its emission: the throughput times the medium's transmittance (analytic). A visible
    light then ends a camera path with its radiance, a miss with the background (a reflection
    path: the environment its parent saw); a hit becomes the lane's surface event."""
    worldid = get_i(lay, base, wp.static(S_WORLD), k)
    direction = get_v(lay, base, wp.static(S_DIRECTION), k)
    beta = get_v(lay, base, wp.static(S_BETA), k)
    kind_word = get_i(lay, base, wp.static(S_KIND), k)
    kind = kind_word & wp.static(KIND_MASK)
    travelled = get_f(lay, base, wp.static(S_TRAVELLED), k)
    view = media_view(work, lay)
    m = medium.top_medium(view.table, view.stack, get_i(lay, base, wp.static(S_STACK), k), lane)
    seg = end.t_end + get_f(lay, lay.root_base, wp.static(R_SPAWN), lane)
    if seg > 0.0:
      beta = wp.cw_mul(beta, medium.attenuation(view.table.sigma_a[m] + view.table.sigma_s[m], seg))
    set_v(lay, base, wp.static(S_BETA), k, beta)
    set_f(lay, base, wp.static(S_TRAVELLED), k, travelled + wp.min(seg, 1.0e30))
    if work.goal != wp.static(GOAL_CAMERA):
      if end.hit.instance_id == -1:
        gi_miss(env, lay, work, base, k, lane, beta)
        set_i(lay, base, wp.static(S_NEXT_EVENT), k, wp.static(EVENT_END))
        _set_phase(lay, lane, wp.static(PHASE_NEXT))
        return
      set_i(lay, base, wp.static(S_NEXT_LEAF), k, 0)
      set_i(lay, base, wp.static(S_NEXT_EVENT), k, 0)
      for c in range(wp.static(EV_BASE), wp.static(EV_BUDGET) + 1):
        set_i(lay, lay.event_base, c, lane, 0)
      _set_phase(lay, lane, wp.static(PHASE_EMIT))
      return
    acc = wp.vec3(0.0)
    if end.lit_end:
      acc = wp.cw_mul(beta, end.light)
    elif end.hit.instance_id == -1:
      if kind == wp.static(KIND_CAMERA):
        bg = bg_fn(env, env.params, worldid, direction, get_f(lay, base, wp.static(S_SPREAD), k), True)
      else:
        bg = get_v(lay, lay.event_base, wp.static(EV_UNOCCLUDED), lane)
        if env.params.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          bg = reflections.soft_clamp_vndf(bg, exposure_at(env.exposure, worldid))
      acc = wp.cw_mul(beta, bg)
    work.sq.accum_hdr[lane] = work.sq.accum_hdr[lane] + acc
    if (kind_word & wp.static(KIND_AOV)) != 0:
      work.sq.accum_indirect[lane] = work.sq.accum_indirect[lane] + acc
    if end.lit_end or end.hit.instance_id == -1:
      set_i(lay, base, wp.static(S_NEXT_EVENT), k, wp.static(EVENT_END))
      _set_phase(lay, lane, wp.static(PHASE_NEXT))
      return
    set_i(lay, base, wp.static(S_NEXT_LEAF), k, 0)
    set_i(lay, base, wp.static(S_NEXT_EVENT), k, 0)
    for c in range(wp.static(EV_BASE), wp.static(EV_BUDGET) + 1):
      set_i(lay, lay.event_base, c, lane, 0)
    _set_phase(lay, lane, wp.static(PHASE_EMIT))

  @wp.kernel(**options)
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def event(
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    # In:
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: TransportWork,
  ):
    """The segment input slot `tid` travelled this round (or its first hit), from the surface point
    it left to its end (`segment_end`): the medium on top adds its emission over the whole length
    (analytic) before the segment ends (`finish_segment`)."""
    k = wp.tid()
    lay = layout_of(words, reals, work.ctl)
    if k >= work.ctl[wp.static(CTL_ACTIVE)]:
      return
    lane = get_i(lay, lay.in_base, wp.static(S_LANE), k)
    if lane < 0:
      return
    phase = _phase(lay, lane)
    if phase == wp.static(PHASE_TRACE):
      _store_hit(lay, lane, load_vis_raw(work.cb.vis, k))
    elif phase != wp.static(PHASE_EVENT):
      return
    b = lay.in_base
    end = segment_end(geo, mats, lit, lay, b, k, lane, work.goal)
    view = media_view(work, lay)
    m = medium.top_medium(view.table, view.stack, get_i(lay, b, wp.static(S_STACK), k), lane)
    sigma_t = view.table.sigma_a[m] + view.table.sigma_s[m]
    seg = end.t_end + get_f(lay, lay.root_base, wp.static(R_SPAWN), lane)
    if seg > 0.0:
      acc = wp.cw_mul(get_v(lay, b, wp.static(S_BETA), k), medium.segment_emission(sigma_t, view.table.emission[m], seg))
      if work.goal != wp.static(GOAL_CAMERA):
        if work.gi.glow != 0:
          gi_fixed(work, lane, gi_glow_group(work), acc)
      else:
        work.sq.accum_hdr[lane] = work.sq.accum_hdr[lane] + acc
        if (get_i(lay, b, wp.static(S_KIND), k) & wp.static(KIND_AOV)) != 0:
          work.sq.accum_indirect[lane] = work.sq.accum_indirect[lane] + acc
    finish_segment(env, lay, work, b, k, lane, end)

  @wp.kernel(**options)
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def emit(  # noqa: C901, PLR0915 (a surface event's camera and reflection shading)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: TransportWork,
    # Out:
    out: OutputArrays,
  ):
    """Lane input slot `tid`'s surface event in its current shadow window: the local terms of the
    surface's share (in its first window: emission, ambient, the lights without shadow rays, the
    observation outputs of a camera sample's first visible surface), its shadow rays into the
    lane's slots, the start of the lane's shadow rays (its stack, the shell its point lies on,
    the face's normal) in the free output state of the lane. A GI root's: `gi_emit`."""
    k = wp.tid()
    lay = layout_of(words, reals, work.ctl)
    if k >= work.ctl[wp.static(CTL_ACTIVE)]:
      return
    lane = get_i(lay, lay.in_base, wp.static(S_LANE), k)
    if lane < 0 or _phase(lay, lane) != wp.static(PHASE_EMIT):
      return
    b = lay.in_base
    view = media_view(work, lay)
    ev = surface_event(geo, mats, cams, out, env, view, lay, k, lane, get_i(lay, b, wp.static(S_NEXT_LEAF), k), work.goal)
    set_i(lay, b, wp.static(S_NEXT_LEAF), k, ev.cursor)
    if work.goal != wp.static(GOAL_CAMERA):
      gi_emit(geo, mats, lit, env, view, lay, work, k, lane, ev)
      return
    i = get_i(lay, b, wp.static(S_SAMPLE), k)
    _w, pix, _sub, _sx, _sy, _pix_idx = sample_pixel(cams, out, chunk, i)
    headlight_dir = camera.headlight_dir(pix)
    sq = bounded_batch(work, lay, lane)
    first = get_i(lay, lay.event_base, wp.static(EV_BASE), lane) == 0
    set_i(lay, lay.event_base, wp.static(EV_TOTAL), lane, 0)
    set_i(lay, lay.event_base, wp.static(EV_VALID), lane, 0)
    worldid = get_i(lay, b, wp.static(S_WORLD), k)
    direction = get_v(lay, b, wp.static(S_DIRECTION), k)
    kind_word = get_i(lay, b, wp.static(S_KIND), k)
    kind = kind_word & wp.static(KIND_MASK)
    pixel_seed = get_i(lay, b, wp.static(S_KEY_LO), k)
    stream = get_i(lay, b, wp.static(S_RNG), k)
    p = env.params
    world_exp = exposure_at(env.exposure, worldid)
    flags = get_i(lay, lay.root_base, wp.static(R_FLAGS), lane)
    # The camera sample's first surface event writes the direct and indirect AOVs (its direct light
    # and its shadow rays to the direct one, its ambient to the indirect one, as its reflections),
    # every leaf of it (the first's while the root holds ROOT_AOV, the later ones' resumed from the
    # parent state `next` marked KIND_AOV).
    aov = kind == wp.static(KIND_CAMERA) and ((flags & wp.static(ROOT_AOV)) != 0 or (kind_word & wp.static(KIND_AOV)) != 0)
    direct_flags = wp.where(aov and out_on(out.bits, wp.static(OUT_DIRECT)), wp.static(SH_FLAG_DIRECT), 0)
    reflected = kind == wp.static(KIND_REFLECTION) and (kind_word & wp.static(KIND_AOV)) != 0
    reflect_flags = wp.where(reflected, wp.static(SH_FLAG_INDIRECT), 0)
    # The observation outputs at the hit's first live leaf (a transparent one passes them on).
    visible = ev.cover.specular_only or ev.cover.opacity > wp.static(AOV_TRANSPARENT_EPS)
    leading = ev.fixed or ev.cursor == next_cursor(
      geo, mats, view.table, worldid, ev.hit, ev.point, direction, ev.cone, ev.mat_id, 0, ev.glane, ev.hit_shell >= 0
    )
    observed = kind == wp.static(KIND_CAMERA) and (flags & wp.static(ROOT_OBS)) != 0
    if first and leading and observed and (visible or ev.shell >= 0):
      travelled = get_f(lay, b, wp.static(S_TRAVELLED), k)
      observe(geo, mats, cams, env, lay, chunk, lane, worldid, i, ev, direction, travelled, False, out)
    acc = wp.vec3(0.0)
    if wp.length_sq(ev.scale) > 0.0:
      if kind == wp.static(KIND_CAMERA):
        terms = layer_terms(
          geo,
          mats,
          lit,
          env,
          worldid,
          ev.surf,
          ev.normal,
          ev.point,
          direction,
          ev.cone,
          get_f(lay, b, wp.static(S_SPREAD), k),
          headlight_dir,
          pixel_seed,
          stream,
        )
        if terms.unlit:
          acc = wp.cw_mul(terms.unlit_rad, ev.scale)
        else:
          if geo.rt.budget > 0:
            direct_imm = shade_direct_budgeted(
              geo,
              lit,
              sq,
              work.bq,
              work.target.soft_pix_dst,
              worldid,
              terms.lobes,
              ev.point,
              ev.normal,
              ev.surf.origin,
              terms.view,
              terms.nov,
              pixel_seed,
              stream,
              headlight_dir,
              terms.head,
              ev.scale,
              lane,
              direct_flags,
            )
          else:
            direct_imm = shade_direct_lean(
              geo,
              lit,
              sq,
              work.bq,
              work.target.soft_pix_dst,
              worldid,
              terms.lobes,
              ev.point,
              ev.normal,
              ev.surf.origin,
              terms.view,
              terms.nov,
              pixel_seed,
              stream,
              headlight_dir,
              terms.head,
              ev.scale,
              lane,
              direct_flags,
              0,
            )
          acc = wp.cw_mul(terms.emitted + terms.indirect_env + direct_imm, ev.scale)
          if aov and work.area.items > 0:
            # The soft area shadows of the sample's first surface: its items and their rays.
            area = work.area
            adr = camera.buffer_index(pix)
            row = lane * area.items
            rng = area_items(
              geo,
              lit,
              sq,
              area.count,
              area.c_fade,
              area.v_weight,
              row,
              row + area.items,
              area.rows,
              area.rays,
              area.casters,
              worldid,
              area_lib.camera_of(cams, adr),
              pixel_seed,
              stream,
              terms.lobes,
              ev.point,
              ev.normal,
              terms.view,
              terms.nov,
              ev.surf.origin,
              ev.scale,
            )
            if first:
              area.count[lane] = wp.max(rng[1] - rng[0], 0)
              area.where[lane] = wp.vec2i(worldid, adr)
          if aov and first:
            work.sq.accum_direct[lane] = work.sq.accum_direct[lane] + wp.cw_mul(direct_imm, ev.scale)
            work.sq.accum_indirect[lane] = work.sq.accum_indirect[lane] + wp.cw_mul(terms.indirect_env, ev.scale)
            # The first surface's share, summed over its leaves (`next` commits 1 for none).
            pscale = ev.scale[0]
            if (flags & wp.static(ROOT_AOV)) == 0:
              pscale = pscale + get_f(lay, lay.root_base, wp.static(R_PSCALE), lane)
            set_f(lay, lay.root_base, wp.static(R_PSCALE), lane, pscale)
      else:
        n_hit = ev.normal
        view_dir = -direction
        nov = wp.max(wp.dot(n_hit, view_dir), 1.0e-4)
        lobes = shading_lobes(env.dfg_lut, ev.surf, nov)
        spread = get_f(lay, b, wp.static(S_SPREAD), k)
        amb_rad, sky_seen, _probe = hit_ambient(env, worldid, lobes, ev.surf, ev.point, n_hit, view_dir, nov, spread)
        head = wp.vec3(0.0)
        if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
          head = p.headlight_color * (p.headlight_intensity / world_exp)
        vndf_exp = world_exp if p.rt.glossy == wp.static(reflections.GLOSSY_VNDF) else 0.0
        direct_imm = shade_hit_direct(
          geo,
          lit,
          sq,
          work.target.soft_pix_dst,
          worldid,
          lobes,
          ev.point,
          n_hit,
          ev.surf.origin,
          view_dir,
          nov,
          pixel_seed,
          stream,
          reflections.sun_visibility(sky_seen),
          headlight_dir,
          head,
          ev.scale,
          lane,
          reflect_flags,
          vndf_exp,
          spread,
        )
        src_normal = unpack_unit(wp.uint32(get_i(lay, lay.event_base, wp.static(EV_SOURCE_NORMAL), lane)))
        emissive = panel_emissive(
          geo, mats, lit, worldid, ev.hit.instance_id, get_v(lay, b, wp.static(S_ORIGIN), k), src_normal, ev.surf.emissive
        )
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          emissive = surface.coat_emission(lobes, emissive)
        radiance = (
          direct_imm + amb_rad + emission_radiance(emissive, world_exp, relative_emission(p.relative_emission, ev.surf))
        )
        if p.rt.glossy == wp.static(reflections.GLOSSY_VNDF):
          radiance = reflections.soft_clamp_vndf(radiance, world_exp)
        acc = wp.cw_mul(radiance, ev.scale)
    if first:
      work.sq.accum_hdr[lane] = work.sq.accum_hdr[lane] + acc
      if reflect_flags != 0:
        work.sq.accum_indirect[lane] = work.sq.accum_indirect[lane] + acc
    write_start(lay, k, lane, ev.shell, ev.medium, ev.leaf, ev.ior, ev.hit.normal)
    _set_phase(
      lay,
      lane,
      wp.where(get_i(lay, lay.event_base, wp.static(EV_VALID), lane) > 0, wp.static(PHASE_SHADOW), wp.static(PHASE_NEXT)),
    )

  @wp.func
  def surface_child(  # noqa: C901, PLR0915 (every child of a surface event)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    env: EnvironmentArrays,
    lay: TransportLayout,
    # In:
    k: int,
    lane: int,
    ev: SurfaceEvent,
    e: int,
    headlight_dir: wp.vec3,
    goal: int,
    modes: wp.array1d[wp.uint8],
  ) -> Child:
    """Child `e` of lane `lane`'s surface event `ev` (`CHILD_*`; invalid when it carries nothing),
    of the throughput its leaf carries (`SurfaceEvent.beta`): a root path's base and coat
    reflections (`make_layer_terms`' rays, as `shade_layer` pushes them: weighted by the surface's
    share, the environment they fall back to and their source normal kept for their hit; a GI
    root's (`goal`) only at a shell or where its material continues in the transport, `modes`:
    the camera's reflections are not traced at the others); the
    continuation: past an ordinary layer its compositing's (below the 8-bit floor or past
    `max_layers`: background along it, as the wavefront layers), past a false interface straight
    on, past a real one refracted with the 1 - F share of the exact unpolarized Fresnel reflectance
    between the stack's indices, tinted by the face as a wavefront layer is (`Coverage.color`:
    OpenPBR's surface transmittance at depth 0, white for a volume), totally reflected inside past
    the critical angle; a root path leaving a real interface also reflects F back inside. A
    continuation through a transmission or a total internal reflection is marked so for the
    Light Path of the graphs it meets (`graph_ray`), one straight past a layer keeps its marks;
    every child keeps KIND_DEFLECTED, which a reflection or a total internal reflection sets."""
    b = lay.in_base
    ch = Child()
    ch.valid = False
    worldid = get_i(lay, b, wp.static(S_WORLD), k)
    direction = get_v(lay, b, wp.static(S_DIRECTION), k)
    beta = ev.beta
    kind_word = get_i(lay, b, wp.static(S_KIND), k)
    kind = kind_word & wp.static(KIND_MASK)
    spread = get_f(lay, b, wp.static(S_SPREAD), k)
    p = env.params
    rough = wp.where(ev.cover.roughness > 0.0, wp.static(KIND_ROUGH), 0)
    deflected = kind_word & wp.static(KIND_DEFLECTED)
    ch.kind = kind | (kind_word & wp.static(KIND_RAY)) | deflected
    ch.reflect = get_i(lay, b, wp.static(S_REFLECT), k)
    ch.footprint = get_f(lay, b, wp.static(S_FOOTPRINT), k)
    ch.spread = spread
    ch.layers = get_i(lay, b, wp.static(S_LAYERS), k)
    ch.remaining = get_f(lay, b, wp.static(S_REMAINING), k) - ev.hit.dist
    ch.cross = False
    ch.unoccluded = get_v(lay, lay.event_base, wp.static(EV_UNOCCLUDED), lane)
    ch.normal = unpack_unit(wp.uint32(get_i(lay, lay.event_base, wp.static(EV_SOURCE_NORMAL), lane)))
    if e == wp.static(CHILD_BASE) or e == wp.static(CHILD_COAT):
      if kind != wp.static(KIND_CAMERA) or wp.length_sq(ev.scale) <= 0.0 or (geo.rt.flags & wp.static(toggles.UNLIT)) != 0:
        return ch
      if goal != wp.static(GOAL_CAMERA) and ev.shell < 0:
        mode = int(0)
        if ev.mat_id >= 0 and ev.mat_id < modes.shape[0]:
          mode = int(modes[ev.mat_id])
        if mode != wp.static(int(Continuation.TRANSPORT)):
          return ch
      terms = layer_terms(
        geo,
        mats,
        lit,
        env,
        worldid,
        ev.surf,
        ev.normal,
        ev.point,
        direction,
        ev.cone,
        spread,
        headlight_dir,
        get_i(lay, b, wp.static(S_KEY_LO), k),
        get_i(lay, b, wp.static(S_RNG), k),
      )
      if e == wp.static(CHILD_BASE):
        w = wp.cw_mul(terms.base_weight, ev.scale)
        if terms.base_w <= 0.0 or wp.length_sq(w) <= 0.0:
          return ch
        ch.direction = terms.base_dir
        ch.beta = w
        ch.spread = terms.base_spread
        ch.unoccluded = terms.base_unoccluded
        ch.normal = ev.normal
      else:
        w = wp.cw_mul(terms.coat_weight, ev.scale)
        if terms.coat_w <= 0.0 or wp.length_sq(w) <= 0.0:
          return ch
        ch.direction = terms.coat_dir
        ch.beta = w
        ch.spread = terms.coat_spread
        ch.unoccluded = terms.coat_unoccluded
        ch.normal = terms.coat_normal
      ch.origin = ev.surf.origin
      ch.footprint = ev.cone
      ch.kind = wp.static(KIND_REFLECTION | KIND_DEFLECTED) | (kind_word & wp.static(KIND_AOV))
      ch.reflect = 1
      ch.remaining = wp.static(math.inf)
      ch.valid = True
      return ch
    n_geo = ev.opt_normal
    if ev.shell < 0:
      # The 8-bit floor of the wavefront layers applies to the path's own throughput, not to its
      # share of one leaf.
      if e != wp.static(CHILD_THROUGH) or layer.throughput_below_min(ev.next_t, ev.next_tint / wp.max(ev.w, 1.0e-30)):
        return ch
      ch.beta = ev.next_tint * ev.next_t
      ch.direction = ev.next_dir
      ch.spread = ev.next_spread
      ch.layers = ch.layers + ev.counted
      if ev.cover.specular_only:
        ch.kind = kind | wp.static(KIND_TRANSMITTED) | rough | deflected
      if ch.layers >= p.max_layers:
        ch.remaining = 0.0
    else:
      alpha = ev.cover.roughness * ev.cover.roughness
      # The interface normal facing the ray (smooth where it agrees with the face's side).
      n_face = wp.where(wp.dot(n_geo, direction) < 0.0, n_geo, -n_geo)
      n_smooth = wp.where(wp.dot(ev.normal, n_face) > 0.0, ev.normal, -ev.normal)
      n_if = wp.where(wp.dot(n_smooth, direction) < 0.0, n_smooth, n_face)
      cosi = -wp.dot(n_if, direction)
      eta = ev.n1 / ev.n2
      k2 = 1.0 - eta * eta * (1.0 - cosi * cosi)
      tir = ev.real and k2 < 0.0
      reflected_dir = wp.normalize(direction + 2.0 * cosi * n_if)
      if e == wp.static(CHILD_THROUGH):
        ch.direction = direction
        if ev.real:
          if tir:
            ch.direction = reflected_dir
            ch.spread = spread + 2.0 * alpha
            ch.kind = kind | wp.static(KIND_BOUNCED | KIND_DEFLECTED) | rough
          else:
            fr = medium.fresnel_dielectric(cosi, ev.n1, ev.n2)
            ch.beta = wp.cw_mul(beta, ev.cover.color) * (1.0 - fr)
            ch.direction = wp.normalize(eta * direction + (eta * cosi - wp.sqrt(k2)) * n_if)
            ch.spread = spread + wp.abs(1.0 - eta) * alpha
            ch.cross = True
            ch.kind = kind | wp.static(KIND_TRANSMITTED) | rough | deflected
        else:
          ch.cross = True
        if not ch.cross:
          ch.beta = beta
        if wp.length_sq(ch.beta) <= 0.0:
          return ch
      elif e == wp.static(CHILD_INTERNAL):
        if not ev.real or ev.enter or tir or kind != wp.static(KIND_CAMERA) or ch.reflect >= 1:
          return ch
        fr = medium.fresnel_dielectric(cosi, ev.n1, ev.n2)
        ch.beta = beta * fr
        if wp.length_sq(ch.beta) <= 0.0:
          return ch
        ch.direction = reflected_dir
        ch.spread = spread + 2.0 * alpha
        ch.kind = wp.static(KIND_REFLECTION | KIND_DEFLECTED)
        ch.reflect = 1
        ch.unoccluded = wp.vec3(0.0)
        ch.normal = -n_if
      else:
        return ch
    side = wp.where(wp.dot(ch.direction, n_geo) >= 0.0, 1.0, -1.0)
    ch.origin = ev.point + n_geo * (side * ray_offset(ev.point, offset_floor(geo, ev.hit.instance_id)))
    ch.valid = True
    return ch

  @wp.kernel(**options)
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def next(  # noqa: C901, PLR0915 (windows, children, parents and commits of a lane)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    words: wp.array1d[wp.int32],
    reals: wp.array1d[wp.float32],
    work: TransportWork,
    # Out:
    out: OutputArrays,
  ):
    """Writes output slot `tid`, the successor of input slot `tid`: the same lane at its next
    shadow window; its next child (depth first: when a later child follows, the parent is kept
    pending with its cursor past this one; a child into a shell crosses the lane's stack); its
    pending parent when the path ends (resumed here next round); none when its root's tree ends,
    a camera root's radiance committed to its chunk sample (a GI root's stays staged: `gi_commit`).
    A kept parent marks its root ROOT_SPLIT."""
    k = wp.tid()
    lay = layout_of(words, reals, work.ctl)
    if k >= work.ctl[wp.static(CTL_ACTIVE)]:
      return
    o = lay.out_base
    lane = get_i(lay, lay.in_base, wp.static(S_LANE), k)
    if lane < 0:
      set_i(lay, o, wp.static(S_LANE), k, -1)
      return
    b = lay.in_base
    phase = _phase(lay, lane)
    if phase == wp.static(PHASE_SHADOW) or phase == wp.static(PHASE_EMIT):
      total = get_i(lay, lay.event_base, wp.static(EV_TOTAL), lane)
      base = get_i(lay, lay.event_base, wp.static(EV_BASE), lane)
      set_i(lay, lay.event_base, wp.static(EV_VALID), lane, 0)
      if lay.w > 0 and total > base + lay.w:
        set_i(lay, lay.event_base, wp.static(EV_BASE), lane, base + lay.w)
        copy_state(lay, b, k, o, k)
        _set_phase(lay, lane, wp.static(PHASE_EMIT))
        return
      # The event's last window is traced: its budget row's ratio and remainder resolve now.
      if get_i(lay, lay.event_base, wp.static(EV_BUDGET), lane) != 0:
        set_i(lay, lay.event_base, wp.static(EV_BUDGET), lane, 0)
        resolve_budget_row(work.bq, lane, bounded_batch(work, lay, lane))
    if work.area.items > 0 and work.area.count[lane] > 0:
      area_resolve(work.sq, work.area, lane)
    cursor = get_i(lay, b, wp.static(S_NEXT_EVENT), k)
    view = media_view(work, lay)
    ch = Child()
    ch.valid = False
    sibling = bool(False)
    e1 = int(-1)
    later = int(-1)
    ev = SurfaceEvent()
    if cursor < wp.static(EVENT_END):
      ev = surface_event(geo, mats, cams, out, env, view, lay, k, lane, get_i(lay, b, wp.static(S_NEXT_LEAF), k), work.goal)
      root_flags = get_i(lay, lay.root_base, wp.static(R_FLAGS), lane)
      kind_word = get_i(lay, b, wp.static(S_KIND), k)
      if (kind_word & wp.static(KIND_MASK)) == wp.static(KIND_CAMERA) and (root_flags & wp.static(ROOT_AOV)) != 0:
        # The AOV event's reflections count to the indirect AOV (its state keeps the mark for the
        # siblings resumed from it).
        set_i(lay, lay.root_base, wp.static(R_FLAGS), lane, root_flags & ~wp.static(ROOT_AOV))
        set_i(lay, b, wp.static(S_KIND), k, kind_word | wp.static(KIND_AOV))
      headlight_dir = wp.vec3(0.0)
      if work.goal == wp.static(GOAL_CAMERA):
        _w, pix, _s, _x, _y, _p = sample_pixel(cams, out, chunk, get_i(lay, b, wp.static(S_SAMPLE), k))
        headlight_dir = camera.headlight_dir(pix)
      for e in range(cursor, wp.static(CHILDREN)):
        c = surface_child(geo, mats, lit, env, lay, k, lane, ev, e, headlight_dir, work.goal, work.gi.modes)
        if c.valid:
          if e1 < 0:
            e1 = e
            ch = c
          else:
            sibling = True
            break
      # The hit's next live part (none past an exit: its entry leaf alone).
      if not ev.fixed and ev.cursor >= 0:
        later = next_cursor(
          geo,
          mats,
          view.table,
          get_i(lay, b, wp.static(S_WORLD), k),
          ev.hit,
          ev.point,
          get_v(lay, b, wp.static(S_DIRECTION), k),
          ev.cone,
          ev.mat_id,
          ev.cursor + 1,
          ev.glane,
          ev.hit_shell >= 0,
        )
      if e1 < 0 and later >= 0:
        # This leaf continues nothing: the next leaf's terms, from the same state.
        copy_state(lay, b, k, o, k)
        set_i(lay, o, wp.static(S_NEXT_LEAF), k, later)
        set_i(lay, o, wp.static(S_NEXT_EVENT), k, 0)
        for col in range(wp.static(EV_BASE), wp.static(EV_BUDGET) + 1):
          set_i(lay, lay.event_base, col, lane, 0)
        _set_phase(lay, lane, wp.static(PHASE_EMIT))
        return
    depth = get_i(lay, b, wp.static(S_SPLIT), k)
    if e1 >= 0:
      tree = get_i(lay, lay.root_base, wp.static(R_TREE_EVENTS), lane) + 1
      set_i(lay, lay.root_base, wp.static(R_TREE_EVENTS), lane, tree)
      events = get_i(lay, b, wp.static(S_EVENT), k) + wp.where(ev.shell >= 0, 1, 0)
      worldid = get_i(lay, b, wp.static(S_WORLD), k)
      if events > view.guard or tree > work.tree_guard:
        code = wp.where(events > view.guard, wp.static(medium.ERROR_PATH_EVENTS), wp.static(medium.ERROR_TREE_EVENTS))
        medium.report(
          view,
          code,
          worldid,
          get_i(lay, lay.root_base, wp.static(R_PIXEL), lane),
          get_i(lay, lay.root_base, wp.static(R_SAMPLE), lane),
          get_i(lay, b, wp.static(S_NEXT_LEAF), k) // wp.static(LEAF_PARTS),
          ev.shell,
          wp.where(events > view.guard, events, tree),
          lane,
          ch.remaining,
        )
        set_i(lay, o, wp.static(S_LANE), k, -1)
        return
      child_depth = depth
      if sibling or later >= 0:
        # The parent resumes past this child: at its leaf's next child, else at the next leaf's
        # terms.
        resume = wp.static(PHASE_NEXT)
        if sibling:
          set_i(lay, b, wp.static(S_NEXT_EVENT), k, e1 + 1)
        else:
          set_i(lay, b, wp.static(S_NEXT_LEAF), k, later)
          set_i(lay, b, wp.static(S_NEXT_EVENT), k, 0)
          resume = wp.static(PHASE_EMIT)
        if not push_parent(lay, k, lane, depth, resume, 0):
          if work.ctl[wp.static(CTL_STEP)] + 1 >= work.ctl[wp.static(CTL_STEPS)]:
            medium.report(
              view,
              wp.static(medium.ERROR_PENDING_DEPTH),
              worldid,
              get_i(lay, lay.root_base, wp.static(R_PIXEL), lane),
              get_i(lay, lay.root_base, wp.static(R_SAMPLE), lane),
              get_i(lay, b, wp.static(S_NEXT_LEAF), k) // wp.static(LEAF_PARTS),
              ev.shell,
              depth + 1,
              lane,
              ch.remaining,
            )
          wp.atomic_max(work.ctl, wp.static(CTL_OVERFLOW), depth + 1)
          set_i(lay, o, wp.static(S_LANE), k, -1)
          return
        child_depth = depth + 1
        wp.atomic_max(work.ctl, wp.static(CTL_DEEPEST), child_depth)
        split = get_i(lay, lay.root_base, wp.static(R_FLAGS), lane) | wp.static(ROOT_SPLIT)
        set_i(lay, lay.root_base, wp.static(R_FLAGS), lane, split)
      copy_state(lay, b, k, o, k)
      size = get_i(lay, b, wp.static(S_STACK), k)
      if ch.cross:
        it = medium.interface_at(
          view.table,
          view.shells,
          view.stack,
          size,
          lane,
          ev.shell,
          ev.medium,
          ev.ior,
          ev.hit.normal,
          get_v(lay, b, wp.static(S_DIRECTION), k),
        )
        size = medium.cross(view.table, view.stack, size, lane, ev.shell, ev.medium, ev.leaf, ev.ior, it)
      set_v(lay, o, wp.static(S_ORIGIN), k, ch.origin)
      set_v(lay, o, wp.static(S_DIRECTION), k, ch.direction)
      set_f(lay, lay.root_base, wp.static(R_SPAWN), lane, wp.dot(ch.origin - ev.point, ch.direction))
      set_v(lay, o, wp.static(S_BETA), k, ch.beta)
      set_f(lay, o, wp.static(S_REMAINING), k, wp.max(ch.remaining, 0.0))
      set_f(lay, o, wp.static(S_SPREAD), k, ch.spread)
      set_f(lay, o, wp.static(S_FOOTPRINT), k, ch.footprint)
      set_i(lay, o, wp.static(S_KIND), k, ch.kind)
      set_i(lay, o, wp.static(S_REFLECT), k, ch.reflect)
      set_i(lay, o, wp.static(S_LAYERS), k, ch.layers)
      set_i(lay, o, wp.static(S_EVENT), k, events)
      set_i(lay, o, wp.static(S_STACK), k, size)
      set_i(lay, o, wp.static(S_SPLIT), k, child_depth)
      set_i(lay, o, wp.static(S_NEXT_LEAF), k, 0)
      set_i(lay, o, wp.static(S_NEXT_EVENT), k, 0)
      set_i(lay, o, wp.static(S_RNG), k, get_i(lay, b, wp.static(S_RNG), k) + 1 + e1)
      set_v(lay, lay.event_base, wp.static(EV_UNOCCLUDED), lane, ch.unoccluded)
      set_i(lay, lay.event_base, wp.static(EV_SOURCE_NORMAL), lane, wp.int32(pack_unit(ch.normal)))
      _set_phase(lay, lane, wp.static(PHASE_TRACE))
      return
    if depth > 0:
      resume = pop_parent(lay, lane, depth - 1, o, k)
      if resume == wp.static(PHASE_EMIT):
        for col in range(wp.static(EV_BASE), wp.static(EV_BUDGET) + 1):
          set_i(lay, lay.event_base, col, lane, 0)
      _set_phase(lay, lane, resume)
      return
    i = get_i(lay, b, wp.static(S_SAMPLE), k)
    if work.goal != wp.static(GOAL_CAMERA):
      # A GI root's light stays staged until its block ends (`gi_commit`).
      wp.atomic_add(work.ctl, wp.static(CTL_COMMITTED), 1)
      set_i(lay, o, wp.static(S_LANE), k, -1)
      return
    work.target.accum_hdr[i] = work.sq.accum_hdr[lane]
    if (get_i(lay, lay.root_base, wp.static(R_FLAGS), lane) & wp.static(ROOT_AOV_OUT)) != 0:
      if out_on(out.bits, wp.static(OUT_DIRECT)):
        work.target.accum_direct[i] = work.sq.accum_direct[lane]
      if out_on(out.bits, wp.static(OUT_INDIRECT)):
        work.target.accum_indirect[i] = work.sq.accum_indirect[lane]
      pscale = get_f(lay, lay.root_base, wp.static(R_PSCALE), lane)
      work.target.primary_scale[get_i(lay, b, wp.static(S_PIXEL), k)] = wp.where(pscale > 0.0, pscale, 1.0)
    wp.atomic_add(work.ctl, wp.static(CTL_COMMITTED), 1)
    set_i(lay, o, wp.static(S_LANE), k, -1)

  return TransportKernels(init=init, prep=prep, event=event, emit=emit, next=next)


class TransportKernels(NamedTuple):
  """The kernels of a transport round (`make_advance_transport`)."""

  init: wp.Kernel
  prep: wp.Kernel
  event: wp.Kernel
  emit: wp.Kernel
  next: wp.Kernel


# ------------------------------------------------------------------------------------------------
# GI roots.


@wp.kernel
def gi_init(
  # In:
  words: wp.array1d[wp.int32],
  reals: wp.array1d[wp.float32],
  work: TransportWork,
):
  """When a block starts (CTL_INIT), lane `tid` < CTL_ROOTS starts GI unit CTL_START + `tid` of
  the work's roots (`GiRoots`) in input slot `tid`: along its first ray with unit throughput in its
  cone, camera 0, its key's seed and stream, an empty stack (`trace_camera_stacks` fills it) and
  its first hit (no trace again), its wall none, its sky 0, its staged rows cleared; a unit
  without a root (its first ray's length -1), like the lanes past the roots, is idle."""
  lane = wp.tid()
  lay = layout_of(words, reals, work.ctl)
  if lane >= lay.q or work.ctl[wp.static(CTL_INIT)] == 0:
    return
  gi = work.gi
  for c in range(wp.static(EVENT_WORDS)):
    set_i(lay, lay.event_base, c, lane, 0)
  groups = wp.max(gi.groups, 1)
  for g in range(groups):
    work.sq.accum_hdr[lane * groups + g] = wp.vec3(0.0)
  work.sq.accum_direct[lane] = wp.vec3(0.0)
  set_i(lay, lay.in_base, wp.static(S_LANE), lane, -1)
  if lane >= work.ctl[wp.static(CTL_ROOTS)]:
    return
  unit = work.ctl[wp.static(CTL_START)] + lane
  key = gi.key[unit]
  r = lay.root_base
  set_i(lay, r, wp.static(R_FLAGS), lane, 0)
  set_i(lay, r, wp.static(R_PATH_EVENTS), lane, 0)
  set_i(lay, r, wp.static(R_TREE_EVENTS), lane, 0)
  set_i(lay, r, wp.static(R_SAMPLE), lane, key[2])
  set_i(lay, r, wp.static(R_PIXEL), lane, unit)
  set_f(lay, r, wp.static(R_SPAWN), lane, 0.0)
  set_f(lay, r, wp.static(R_PSCALE), lane, 1.0)
  set_f(lay, r, wp.static(R_DIST), lane, wp.static(MISS_DISTANCE))
  set_f(lay, r, wp.static(R_SKY), lane, 0.0)
  r0 = gi.first.ray0[unit]
  if r0[3] <= 0.0:
    return
  b = lay.in_base
  set_v(lay, b, wp.static(S_ORIGIN), lane, wp.vec3(r0[0], r0[1], r0[2]))
  set_v(lay, b, wp.static(S_DIRECTION), lane, gi.first.direction[unit])
  set_v(lay, b, wp.static(S_BETA), lane, wp.vec3(1.0))
  set_f(lay, b, wp.static(S_REMAINING), lane, r0[3])
  set_f(lay, b, wp.static(S_TRAVELLED), lane, 0.0)
  set_f(lay, b, wp.static(S_SPREAD), lane, gi.spread)
  set_f(lay, b, wp.static(S_FOOTPRINT), lane, 0.0)
  set_f(lay, b, wp.static(S_PDF), lane, 0.0)
  set_i(lay, b, wp.static(S_WORLD), lane, gi.first.meta[unit][0] & wp.static(WORLD_MASK))
  set_i(lay, b, wp.static(S_CAMERA), lane, 0)
  set_i(lay, b, wp.static(S_PIXEL), lane, unit)
  set_i(lay, b, wp.static(S_SAMPLE), lane, unit)
  set_i(lay, b, wp.static(S_LANE), lane, lane)
  set_i(lay, b, wp.static(S_KIND), lane, wp.static(KIND_CAMERA))
  set_i(lay, b, wp.static(S_CHANNEL), lane, wp.static(CHANNEL_RGB))
  set_i(lay, b, wp.static(S_EVENT), lane, 0)
  set_i(lay, b, wp.static(S_LAYERS), lane, 0)
  set_i(lay, b, wp.static(S_SCATTER), lane, 0)
  set_i(lay, b, wp.static(S_REFLECT), lane, 0)
  set_i(lay, b, wp.static(S_STACK), lane, 0)
  set_i(lay, b, wp.static(S_RNG), lane, key[1])
  set_i(lay, b, wp.static(S_KEY_LO), lane, key[0])
  set_i(lay, b, wp.static(S_KEY_HI), lane, unit)
  set_i(lay, b, wp.static(S_SPLIT), lane, 0)
  set_i(lay, b, wp.static(S_NEXT_LEAF), lane, 0)
  set_i(lay, b, wp.static(S_NEXT_EVENT), lane, 0)
  _store_hit(lay, lane, load_vis_raw(gi.first.vis, unit))
  _set_phase(lay, lane, wp.static(PHASE_EVENT))


@wp.func
def _gi_done(work: TransportWork) -> bool:
  """Whether the block's GI roots are all done and may be written: no state left (CTL_ACTIVE 0),
  none needed more pending parents (CTL_OVERFLOW 0), no failure recorded, not written yet."""
  ctl = work.ctl
  return (
    ctl[wp.static(CTL_ACTIVE)] == 0
    and ctl[wp.static(CTL_OVERFLOW)] == 0
    and ctl[wp.static(CTL_DELIVERED)] == 0
    and work.media.error[wp.static(medium.ERROR_CODE)] == 0
  )


@wp.kernel
def gi_commit(
  # In:
  words: wp.array1d[wp.int32],
  reals: wp.array1d[wp.float32],
  work: TransportWork,
):
  """After a pass's rounds, once the block's GI roots are done (`_gi_done`; before the next pass
  moves to another block), lane `tid` < CTL_ROOTS writes its unit's root to the target
  (`GiRoots`), whole: its staged light, its wall (R_DIST) and its sky. A root whose wall is a fully
  covering back face (ROOT_BACK) and whose tree never branched (ROOT_SPLIT) is inside a solid: its
  wall BACKFACE_DISTANCE times its distance, nothing else. A unit without a root writes no light,
  no wall (MISS_DISTANCE) and no sky; one whose key's page is -1 writes nothing."""
  lane = wp.tid()
  lay = layout_of(words, reals, work.ctl)
  if lane >= work.ctl[wp.static(CTL_ROOTS)] or not _gi_done(work):
    return
  gi = work.gi
  goal = work.goal
  unit = work.ctl[wp.static(CTL_START)] + lane
  if gi.key[unit][2] < 0:
    return
  rooted = gi.first.ray0[unit][3] > 0.0
  r = lay.root_base
  flags = get_i(lay, r, wp.static(R_FLAGS), lane)
  inside = rooted and (flags & wp.static(ROOT_BACK)) != 0 and (flags & wp.static(ROOT_SPLIT)) == 0
  lit = rooted and not inside
  dist = wp.static(MISS_DISTANCE)
  sky = float(0.0)
  if rooted:
    dist = get_f(lay, r, wp.static(R_DIST), lane)
    sky = get_f(lay, r, wp.static(R_SKY), lane)
  if inside:
    dist = wp.static(gi_kernels.BACKFACE_DISTANCE) * dist
    sky = 0.0
  groups = wp.max(gi.groups, 1)
  if goal == wp.static(GOAL_PROBE) or goal == wp.static(GOAL_RELIGHT):
    total = wp.vec3(0.0)
    fixed = wp.vec3(0.0)
    if lit:
      total = work.sq.accum_hdr[lane]
      fixed = work.sq.accum_direct[lane]
    gi.total[unit] = total
    if goal == wp.static(GOAL_PROBE):
      gi.fixed[unit] = fixed
      gi.dist[unit] = dist
      gi.sky[unit] = sky
      gi.weight[unit] = wp.vec3(0.0)
      gi.at[unit] = -1.0
      up = pack_unit(wp.vec3(0.0, 0.0, 1.0))
      gi.normals[unit] = wp.vec2ui(up, up)
    return
  v = gi.first_unit + unit
  r_dir = v // gi.nprobe
  probe = gi.first_probe + (v - r_dir * gi.nprobe)
  for g in range(groups):
    light = wp.vec3(0.0)
    if lit:
      light = work.sq.accum_hdr[lane * groups + g]
    gi.basis[g, probe, r_dir] = light
  if goal == wp.static(GOAL_BASIS):
    gi.basis_dist[probe, r_dir] = dist
    gi.basis_sky[probe, r_dir] = sky
    gi.hits.fixed[probe, r_dir] = wp.vec3(0.0)
    gi.hits.weight[probe, r_dir] = wp.vec3h(wp.float16(0.0), wp.float16(0.0), wp.float16(0.0))
    gi.hits.at[probe, r_dir] = -1.0
    gi.hits.normals[probe, r_dir] = wp.vec2ui(wp.uint32(0), wp.uint32(0))


@wp.kernel
def gi_delivered(
  # In:
  work: TransportWork,
):
  """After `gi_commit`: the block's GI roots are marked written (CTL_DELIVERED) once they were, so
  a later pass before the next block writes them no second time."""
  if _gi_done(work):
    work.ctl[wp.static(CTL_DELIVERED)] = 1


# ------------------------------------------------------------------------------------------------
# Shadow rays through graph surfaces.

# A pending shadow branch point's words (`push_shadow`: the first of a pending parent's
# `PENDING_FIXED_WORDS`, its shadow stack from `P_STACK` on): the graph hit's distance along the
# shadow ray, the offset past it the next query starts at, where the query that met it started
# (the hit is met again from there), the throughput before it (3 floats), the next leaf ordinal
# to branch into, the boundary events so far, the shadow ray's slot, its spectral channel and the
# shadow stack's size.
SP_T: Final = 0
SP_STEP: Final = 1
SP_QUERY: Final = 2
SP_BETA: Final = 3
SP_NEXT: Final = 6
SP_EVENTS: Final = 7
SP_J: Final = 8
SP_CHANNEL: Final = 9
SP_SIZE: Final = 10


@wp.struct
class ShadowBranch:
  """A pending shadow branch point (`push_shadow`, `pop_shadow`; the `SP_*` words)."""

  t: float
  step: float
  query: float
  beta: wp.vec3
  next: int
  events: int
  j: int
  channel: int
  size: int


@wp.func
def push_shadow(
  # Model:
  lay: TransportLayout,
  shadow: medium.MediumStack,
  # In:
  depth: int,
  lane: int,
  br: ShadowBranch,
) -> bool:
  """Saves branch point `br` of lane `lane`'s shadow ray at pending depth `depth`, with the lane's
  shadow stack (`br.size` entries). False when `depth` is past D (the block re-runs with a deeper
  pending stack: CTL_OVERFLOW)."""
  if depth >= lay.d:
    return False
  p = pending_word(lay, depth, lane)
  lay.reals[p + wp.static(SP_T)] = br.t
  lay.reals[p + wp.static(SP_STEP)] = br.step
  lay.reals[p + wp.static(SP_QUERY)] = br.query
  for c in range(3):
    lay.reals[p + wp.static(SP_BETA) + c] = br.beta[c]
  lay.words[p + wp.static(SP_NEXT)] = br.next
  lay.words[p + wp.static(SP_EVENTS)] = br.events
  lay.words[p + wp.static(SP_J)] = br.j
  lay.words[p + wp.static(SP_CHANNEL)] = br.channel
  lay.words[p + wp.static(SP_SIZE)] = br.size
  e = wp.static(medium.ENTRY_WORDS)
  for i in range(br.size):
    src = shadow.base + e * (i * shadow.lanes + lane)
    for c in range(e):
      lay.words[p + wp.static(P_STACK) + i * e + c] = lay.words[src + c]
  return True


@wp.func
def pop_shadow(
  # Model:
  lay: TransportLayout,
  shadow: medium.MediumStack,
  # In:
  depth: int,
  lane: int,
) -> ShadowBranch:
  """The branch point lane `lane` saved at pending depth `depth` (`push_shadow`), its shadow stack
  restored into the lane's."""
  p = pending_word(lay, depth, lane)
  br = ShadowBranch()
  br.t = lay.reals[p + wp.static(SP_T)]
  br.step = lay.reals[p + wp.static(SP_STEP)]
  br.query = lay.reals[p + wp.static(SP_QUERY)]
  br.beta = wp.vec3(
    lay.reals[p + wp.static(SP_BETA)], lay.reals[p + wp.static(SP_BETA) + 1], lay.reals[p + wp.static(SP_BETA) + 2]
  )
  br.next = lay.words[p + wp.static(SP_NEXT)]
  br.events = lay.words[p + wp.static(SP_EVENTS)]
  br.j = lay.words[p + wp.static(SP_J)]
  br.channel = lay.words[p + wp.static(SP_CHANNEL)]
  br.size = lay.words[p + wp.static(SP_SIZE)]
  e = wp.static(medium.ENTRY_WORDS)
  for i in range(br.size):
    dst = shadow.base + e * (i * shadow.lanes + lane)
    for c in range(e):
      lay.words[dst + c] = lay.words[p + wp.static(P_STACK) + i * e + c]
  return br


@wp.struct
class ShadowLeaf:
  """A graph leaf a shadow ray meets (`LeafEvents.shadow_leaf`): its weight, rows (the leaf's, its
  base's and the medium row it enters, `entry_row`), whether it enters a solid there, and its
  optics at the hit (`evaluate.make_leaf_hit`)."""

  w: float
  leaf: int
  base: int
  row: int
  solid: bool
  optics: evaluate.Optics


@wp.func
def _clamp01(c: wp.vec3) -> wp.vec3:
  """`c` clamped to [0, 1] per channel."""
  return wp.vec3(wp.clamp(c[0], 0.0, 1.0), wp.clamp(c[1], 0.0, 1.0), wp.clamp(c[2], 0.0, 1.0))


class LeafEvents(NamedTuple):
  """What a graph hit's leaves make of a path or a shadow ray (`make_leaf_events`), each from the
  leaf's optics at the hit (`evaluate.make_leaf_hit`, the one result its surface shades with:
  coverage, transmission, index and tint after the hit's maps, instance and vertex colors and the
  MASK test). The hit: `hit`, `point` on it, the ray's `direction`, the ray cone's width
  `footprint` there; `glane`: the scratch lane `graph.begin_hit` last ran the hit's graph in.

  Attributes:
    leaf_parts: leaf_parts(geo, mats, media, worldid, hit, point, direction, footprint, mat_id,
      ordinal, glane, shelled) -> (the shares of `LEAF_PARTS` entry, surface and through, whether
      the leaf enters a solid, the index it enters with) of leaf `ordinal` of material `mat_id` on
      a shell (`shelled`) the path is not inside. A leaf enters a solid when its base row bounds a
      medium (`media`) and its optics leave it transmitting and not thin-walled (its coverage a and
      transmission t split it); a material without leaves enters its own solid row whole, with
      the world's index (`medium.row_ior`). Any other leaf is one layer, the whole leaf its entry
      part.
    next_cursor: next_cursor(geo, mats, media, worldid, hit, point, direction, footprint, mat_id,
      start, glane, shelled) -> the first cursor (ordinal x LEAF_PARTS + part) from `start` on of
      a live part of material `mat_id` (a leaf that weighs > 0, a part of share > 0,
      `leaf_parts`), -1 past the last (and from -1).
    shadow_leaf: shadow_leaf(geo, mats, table, worldid, hit, point, direction, footprint, mat_id,
      ordinal, glane, entering) -> `ShadowLeaf` of leaf `ordinal`: a leaf whose base row bounds a
      medium (`table`) enters a solid on a shell the shadow ray is `entering` while its optics
      leave it transmitting and not thin-walled (`leaf_parts`' rule).
    next_solid: next_solid(geo, mats, table, worldid, hit, point, direction, footprint, mat_id,
      start, glane, entering) -> the first leaf ordinal from `start` on that enters a solid
      (`shadow_leaf`), -1 past the last.
    graph_pass: graph_pass(geo, mats, view, worldid, hit, point, direction, footprint, size, lane,
      mat_id, glane, entering) -> what a shadow ray keeps passing the hit straight, its stack
      unchanged, summed over the live leaves (Cycles' shadow: each leaf's weight w once): its
      uncovered share w (1 - a), and the covered transmission of a leaf entering no solid, w a t
      times its tint and the pane's transmittance (1 - F) / (1 + F) at the hit's cosine (a thin
      wall's two interfaces, `derive.materials.thin_wall_scale`) between the index on top of the
      stack (`size` entries) and the leaf's. The covered share of a leaf that does not transmit
      blocks; a leaf entering a solid (`shadow_leaf`) is a branch of its own (`graph_shadow`).
  """

  leaf_parts: Callable[..., tuple[wp.vec3, bool, float]]
  next_cursor: Callable[..., int]
  shadow_leaf: Callable[..., ShadowLeaf]
  next_solid: Callable[..., int]
  graph_pass: Callable[..., wp.vec3]


@specialize
def make_leaf_events(f: Features) -> LeafEvents:  # noqa: C901 (five events of one leaf result)
  """The `LeafEvents` of the graphs and surfaces of features `f` (`evaluate.make_leaf_hit`)."""
  leaf_hit = evaluate.make_leaf_hit(f)

  @wp.func
  @device_generic
  def leaf_parts[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    media: medium.MediumTable,
    # In:
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    ordinal: int,
    glane: int,
    shelled: bool,
  ) -> tuple[wp.vec3, bool, float]:
    """The parts of leaf `ordinal` at the hit (see `LeafEvents.leaf_parts`)."""
    tables = mats.graph
    leaf, base, _w = graph.graph_leaf(tables, mat_id, ordinal, glane, mats.graph_scratch)
    layer_only = wp.vec3(1.0, 0.0, 0.0)
    if not shelled or base < 0 or base >= media.world or media.ior[base] <= 0.0:
      return layer_only, False, 0.0
    if leaf < 0 or base >= tables.optics.shape[0]:
      return layer_only, True, medium.row_ior(media, worldid, base)
    inputs = graph.bound_inputs(tables, leaf, glane, mats.graph_scratch)
    o = leaf_hit(geo, mats, worldid, hit, point, direction, footprint, base, inputs)
    if o.thin or o.transmission <= 0.0:
      return layer_only, False, 0.0
    return wp.vec3(o.cover * o.transmission, o.cover * (1.0 - o.transmission), 1.0 - o.cover), True, o.ior

  @wp.func
  @device_generic
  def next_cursor[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    media: medium.MediumTable,
    # In:
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    start: int,
    glane: int,
    shelled: bool,
  ) -> int:
    """The first live part's cursor from `start` on (see `LeafEvents.next_cursor`)."""
    if start < 0:
      return -1
    ordinal = start // wp.static(LEAF_PARTS)
    part = start % wp.static(LEAF_PARTS)
    while ordinal < graph.leaf_count(mats.graph, mat_id):
      _leaf, _base, w = graph.graph_leaf(mats.graph, mat_id, ordinal, glane, mats.graph_scratch)
      if w > 0.0:
        shares, _solid, _ior = leaf_parts(
          geo, mats, media, worldid, hit, point, direction, footprint, mat_id, ordinal, glane, shelled
        )
        for k in range(part, 3):
          if shares[k] > 0.0:
            return ordinal * wp.static(LEAF_PARTS) + k
      ordinal += 1
      part = 0
    return -1

  @wp.func
  @device_generic
  def shadow_leaf[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    table: medium.MediumTable,
    # In:
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    ordinal: int,
    glane: int,
    entering: bool,
  ) -> ShadowLeaf:
    """Leaf `ordinal` a shadow ray meets at the hit (see `LeafEvents.shadow_leaf`)."""
    tables = mats.graph
    sl = ShadowLeaf()
    leaf, base, w = graph.graph_leaf(tables, mat_id, ordinal, glane, mats.graph_scratch)
    sl.w = w
    sl.leaf = leaf
    sl.base = base
    sl.row = entry_row(tables, table, mat_id, base)
    sl.solid = False
    if w <= 0.0 or base < 0 or base >= tables.optics.shape[0]:
      sl.w = 0.0
      return sl
    inputs = graph.bound_inputs(tables, leaf, glane, mats.graph_scratch)
    sl.optics = leaf_hit(geo, mats, worldid, hit, point, direction, footprint, base, inputs)
    o = sl.optics
    sl.solid = entering and base < table.world and table.ior[base] > 0.0 and not o.thin and o.transmission > 0.0
    return sl

  @wp.func
  @device_generic
  def next_solid[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    table: medium.MediumTable,
    # In:
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    mat_id: int,
    start: int,
    glane: int,
    entering: bool,
  ) -> int:
    """The first leaf from `start` on entering a solid (see `LeafEvents.next_solid`)."""
    for ordinal in range(start, graph.leaf_count(mats.graph, mat_id)):
      sl = shadow_leaf(geo, mats, table, worldid, hit, point, direction, footprint, mat_id, ordinal, glane, entering)
      if sl.solid:
        return ordinal
    return -1

  @wp.func
  @device_generic
  def graph_pass[G: GeometryFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    view: medium.MediaView,
    # In:
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    size: int,
    lane: int,
    mat_id: int,
    glane: int,
    entering: bool,
  ) -> wp.vec3:
    """What a shadow ray keeps passing the hit straight (see `LeafEvents.graph_pass`)."""
    passed = wp.vec3(0.0)
    n_top = medium.top_ior(view.table, view.shadow, size, lane)
    cosine = wp.abs(wp.dot(hit.normal, direction))
    for ordinal in range(graph.leaf_count(mats.graph, mat_id)):
      sl = shadow_leaf(geo, mats, view.table, worldid, hit, point, direction, footprint, mat_id, ordinal, glane, entering)
      if sl.w <= 0.0:
        continue
      o = sl.optics
      passed += wp.vec3(sl.w * (1.0 - o.cover))
      if not sl.solid and o.transmission > 0.0:
        fr = medium.fresnel_dielectric(cosine, n_top, o.ior)
        passed += _clamp01(o.tint) * (sl.w * o.cover * o.transmission * (1.0 - fr) / (1.0 + fr))
    return passed

  return LeafEvents(leaf_parts, next_cursor, shadow_leaf, next_solid, graph_pass)


@wp.struct
class ShadowStart:
  """Where a shadow ray of `make_graph_walk` starts: its world, origin, direction and length,
  whether it is opaque (no translucent casters: any casting hit blocks it) and its light row (-1:
  none), the pixel its failures name, its camera (Camera and Window nodes), the pending depth its
  own branch points stack above, its cone (footprint at the origin, spread per metre) and its
  spectral channel."""

  worldid: wp.int32
  origin: wp.vec3
  direction: wp.vec3
  max_dist: wp.float32
  opaque: wp.bool
  li: wp.int32
  pixel: wp.int32
  camid: wp.int32
  depth: wp.int32
  footprint: wp.float32
  spread: wp.float32
  channel: wp.int32


def make_graph_shadow(f: Features, walk: query.ShadowWalk):
  """graph_shadow(geo, mats, cams, out, lit, lay, work, lane, j) -> the RGB transmittance of shadow
  ray `j` of lane `lane`'s window (`bounded_batch`) toward its light (`make_graph_walk` from the
  side of its start the lane's state leaves into, `medium.start_shadow`; `f` and `walk` as
  there)."""
  graph_walk = make_graph_walk(f, walk)

  @wp.func
  @device_generic
  def graph_shadow[G: SoftwareFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    lit: Lights,
    lay: TransportLayout,
    work: TransportWork,
    # In:
    lane: int,
    j: int,
  ) -> wp.vec3:
    """The transmittance of shadow ray `j` of lane `lane` (see `make_graph_shadow`)."""
    sq = bounded_batch(work, lay, lane)
    i = lane * sq.width + j
    r0 = sq.ray0[i]
    direction = slot_direction(sq, i)
    wf = sq.meta[i][0]
    opaque = ((wf >> wp.static(FLAG_SHIFT)) & wp.static(SH_FLAG_TRANSLUCENT)) == 0
    s = lay.out_base
    n = medium.start_shadow(
      media_view(work, lay),
      get_i(lay, s, wp.static(START_SIZE), lane),
      lane,
      lane,
      get_i(lay, s, wp.static(START_SHELL), lane),
      get_i(lay, s, wp.static(START_MEDIUM), lane),
      get_i(lay, s, wp.static(START_LEAF), lane),
      get_f(lay, s, wp.static(START_IOR), lane),
      get_v(lay, s, wp.static(START_NORMAL), lane),
      direction,
    )
    start = ShadowStart()
    start.worldid = wf & wp.static(WORLD_MASK)
    start.origin = wp.vec3(r0[0], r0[1], r0[2])
    start.direction = direction
    start.max_dist = r0[3]
    start.opaque = opaque
    start.li = slot_light(sq, i)
    start.pixel = get_i(lay, s, wp.static(START_PIXEL), lane)
    start.camid = get_i(lay, s, wp.static(START_CAMERA), lane)
    start.depth = get_i(lay, s, wp.static(START_DEPTH), lane)
    start.footprint = get_f(lay, s, wp.static(START_FOOTPRINT), lane)
    start.spread = get_f(lay, s, wp.static(START_SPREAD), lane)
    start.channel = get_i(lay, s, wp.static(START_CHANNEL), lane)
    return graph_walk(geo, mats, cams, out, lit, lay, work, lane, j, start, n)

  return graph_shadow


def make_graph_walk(f: Features, walk: query.ShadowWalk):  # noqa: C901, PLR0915 (one walk: its branches, their hits and the pending stack)
  """graph_walk(geo, mats, cams, out, lit, lay, work, lane, j, start_at, size) -> the RGB
  transmittance of shadow ray `j` (`start_at`: its `ShadowStart`) of lane `lane` toward its light
  from the lane's shadow stack of `size` entries, through graph surfaces, planes and medium shells
  met in order of their true distance (`walk`: `query.make_shadow_walk`'s queries; `f`: the
  graphs' and surfaces' features, `graph.make_begin_hit`). Every other BVH caster passes as in
  `query.make_ordered_shadow` (`walk.rest`, each instance once).

  At a graph hit of a shell the ray is not inside, or of a surface on none, the graph runs again
  for the shadow ray (`graph.begin_hit`, `graph.RAY_SHADOW`, the start's camera, the cone grown
  along the ray) and its leaves split the ray: what passes straight is summed into one branch
  (`graph_pass`); each leaf entering a solid is a branch of its own, of throughput w a t times
  its tint and the real interface's 1 - F (total internal reflection ends it), the solid's
  medium on the shadow stack with the leaf's row and index (an exit leaves through that entry:
  a shell's boundaries the ray is inside are crossed as `make_ordered_shadow` crosses them).
  The branches are walked depth first: each branch point above the start's pending depth keeps
  its hit, throughput, events and shadow stack (`push_shadow`) while a later leaf may enter; the
  hit is met again from where its query started and its graph runs again before the next branch
  leaves. Every branch reaching the light adds its throughput; segments absorb by the top medium
  over their true length. More boundary events than `media.guard` fail the frame and block; a
  branch point past D raises CTL_OVERFLOW (the block re-runs deeper, nothing of this sum kept),
  or past the last ladder shape fails the frame (`medium.ERROR_PENDING_DEPTH`).
  """
  begin_hit = graph.make_begin_hit(f)
  leaf_events = make_leaf_events(f)
  shadow_leaf, next_solid, graph_pass = leaf_events.shadow_leaf, leaf_events.next_solid, leaf_events.graph_pass
  rest, closest, caster_pass = walk

  @wp.func
  @device_generic
  def graph_walk[G: SoftwareFields](  # noqa: C901, PLR0915 (the walk's branches and events)
    # Model:
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    lit: Lights,
    lay: TransportLayout,
    work: TransportWork,
    # In:
    lane: int,
    j: int,
    start_at: ShadowStart,
    size: int,
  ) -> wp.vec3:
    """The transmittance of shadow ray `j` of lane `lane` (see `make_graph_walk`)."""
    view = media_view(work, lay)
    table = view.table
    worldid = start_at.worldid
    origin = start_at.origin
    direction = start_at.direction
    max_dist = start_at.max_dist
    opaque = start_at.opaque
    li = start_at.li
    pixel = start_at.pixel
    camid = start_at.camid
    base_depth = start_at.depth
    footprint = start_at.footprint
    spread = start_at.spread
    channel = start_at.channel
    n = size
    passed_rest = wp.vec3(1.0)
    if not opaque:
      passed_rest = rest(geo, worldid, origin, direction, max_dist, view, lit.extras, li, mats.graph.roots)
      if wp.max(passed_rest[0], wp.max(passed_rest[1], passed_rest[2])) <= 0.0:
        return wp.vec3(0.0)
    roots = mats.graph.roots
    scratch = mats.graph_scratch
    glane = graph.lane_of(wp.int64(lane), scratch)
    total = wp.vec3(0.0)
    beta = wp.vec3(1.0)
    travelled = float(0.0)
    step = float(0.0)
    events = int(0)
    depth = base_depth
    while True:
      alive = bool(True)
      while alive:
        start = travelled + step
        hit = no_hit(0.0)
        if start < max_dist:
          hit = closest(geo, worldid, origin + direction * start, direction, max_dist - start)
        end = max_dist
        if hit.instance_id != -1:
          end = start + hit.dist
        beta = wp.cw_mul(
          beta, medium.segment_transmittance(table, medium.top_medium(table, view.shadow, n, lane), end - travelled)
        )
        if hit.instance_id == -1:
          total += beta
          alive = False
          continue
        travelled = end
        point = origin + direction * end
        gi = hit.instance_id
        step = ray_offset(point, offset_floor(geo, gi))
        if not casts_shadow(geo, gi):
          continue
        if li >= 0 and lit.extras.shape[0] > 0 and not bvh_lib.shadow_linked(lit.extras[0], li, gi):
          continue
        if opaque:
          return wp.vec3(0.0)
        m = int(-1)
        if gi >= 0:
          m = batched(geo.instance_material, worldid, gi)
        graphed = m >= 0 and m < roots.shape[0] and roots[m, wp.static(ROOT_NLEAF)] > 0
        if not graphed and gi >= 0 and geo.instance_type[gi] == int(ShapeType.PLANE):
          beta = wp.cw_mul(beta, caster_pass(geo, worldid, hit))
          alive = wp.max(beta[0], wp.max(beta[1], beta[2])) > 0.0
          continue
        sm = medium.shell_hit(table, view.shells, geo, worldid, gi, hit.face_id)
        shell = sm[0]
        if not graphed and shell < 0:
          continue  # an ordinary caster: `rest`
        events += 1
        if events > view.guard:
          medium.report(view, wp.static(medium.ERROR_SHADOW_EVENTS), worldid, pixel, j, -1, shell, events, lane, max_dist - end)
          return wp.vec3(0.0)
        inside = shell >= 0 and medium.find_shell(view.shadow, n, lane, shell) >= 0
        if graphed and not inside:
          cone = footprint + spread * end
          mat_id, _nleaf, _ctx = begin_hit(
            geo, mats, cams, out, worldid, hit, point, direction, cone, camid, wp.static(graph.RAY_SHADOW), glane
          )
          into = shell >= 0 and medium.entering(view.shells, shell, hit.normal, direction)
          first = next_solid(geo, mats, table, worldid, hit, point, direction, cone, mat_id, 0, glane, into)
          if first >= 0:
            br = ShadowBranch()
            br.t = end
            br.step = step
            br.query = start
            br.beta = beta
            br.next = first
            br.events = events
            br.j = j
            br.channel = channel
            br.size = n
            if not push_shadow(lay, view.shadow, depth, lane, br):
              if work.ctl[wp.static(CTL_STEP)] + 1 >= work.ctl[wp.static(CTL_STEPS)]:
                medium.report(
                  view, wp.static(medium.ERROR_PENDING_DEPTH), worldid, pixel, j, first, shell, depth + 1, lane, max_dist - end
                )
              wp.atomic_max(work.ctl, wp.static(CTL_OVERFLOW), depth + 1)
              return wp.vec3(0.0)
            depth += 1
            wp.atomic_max(work.ctl, wp.static(CTL_DEEPEST), depth)
          passed = graph_pass(geo, mats, view, worldid, hit, point, direction, cone, n, lane, mat_id, glane, into)
          beta = wp.cw_mul(beta, passed)
          alive = wp.max(beta[0], wp.max(beta[1], beta[2])) > 0.0
          continue
        # A medium boundary the ray crosses as `make_ordered_shadow` crosses it (an exit through
        # the entry its stack holds).
        row = sm[1]
        ior = medium.row_ior(table, worldid, row)
        it = medium.interface_at(table, view.shells, view.shadow, n, lane, shell, row, ior, hit.normal, direction)
        if it.real:
          fr = medium.fresnel_dielectric(wp.dot(hit.normal, direction), it.n1, it.n2)
          if fr >= 1.0:
            alive = False
            continue
          beta = beta * (1.0 - fr)
        n = medium.cross(table, view.shadow, n, lane, shell, row, -1, ior, it)
        alive = wp.max(beta[0], wp.max(beta[1], beta[2])) > 0.0
      # The branch ended: the last branch point's next leaf leaves, none left above the base.
      entered = bool(False)
      while not entered and depth > base_depth:
        depth -= 1
        br = pop_shadow(lay, view.shadow, depth, lane)
        n = br.size
        travelled = br.t
        step = br.step
        events = br.events
        hit = closest(geo, worldid, origin + direction * br.query, direction, max_dist - br.query)
        point = origin + direction * travelled
        cone = footprint + spread * travelled
        mat_id, _nleaf, _ctx = begin_hit(
          geo, mats, cams, out, worldid, hit, point, direction, cone, camid, wp.static(graph.RAY_SHADOW), glane
        )
        shell = medium.shell_of(view.shells, hit.instance_id, hit.face_id)
        into = True
        sl = shadow_leaf(geo, mats, table, worldid, hit, point, direction, cone, mat_id, br.next, glane, into)
        later = next_solid(geo, mats, table, worldid, hit, point, direction, cone, mat_id, br.next + 1, glane, into)
        if later >= 0:
          br.next = later
          push_shadow(lay, view.shadow, depth, lane, br)
          depth += 1
        o = sl.optics
        it = medium.interface_at(table, view.shells, view.shadow, n, lane, shell, sl.row, o.ior, hit.normal, direction)
        through = float(1.0)
        if it.real:
          through = 1.0 - medium.fresnel_dielectric(wp.dot(hit.normal, direction), it.n1, it.n2)
        if through > 0.0:
          n = medium.cross(table, view.shadow, n, lane, shell, sl.row, sl.leaf, o.ior, it)
          beta = wp.cw_mul(br.beta, _clamp01(o.tint)) * (sl.w * o.cover * o.transmission * through)
          entered = True
      if not entered:
        break
    return wp.cw_mul(total, passed_rest)

  return graph_walk


class InitialStack(NamedTuple):
  """The functions that rebuild the medium stack of a ray starting inside shells without a parent
  path (`make_initial_stack`): the camera's and a shadow ray's from the GI, the light grid or the
  area pass.

  `behind(geo, view, scratch, worldid, origin, direction, lane) -> (entries, events)`: walking the
  ray along `direction` backwards from `origin` to infinity, a shell crossed an odd number of times
  holds the origin, entered last at its nearest crossing; lane `lane` of the medium stack
  `scratch` holds those, the farthest first, each as (shell, medium row, 1, its distance behind
  the origin). `events` past `view.guard`: the walk stopped there (the caller reports it).

  `branches(geo, mats, cams, out, view, scratch, worldid, origin, direction, footprint, camid,
  ray_kind, glane, lane, entries) -> combinations`: crosses each of them forwards and counts its
  branches (word 2): a graph surface bounding the shell, its graph run again for the forward ray
  at the crossing (`graph.begin_hit` of `ray_kind` and camera `camid`, cone `footprint`), branches
  into each of its leaves entering the solid there (`LeafEvents.leaf_parts`) with the leaf's
  weight w and, where they leave any weight, one straight branch entering nothing; any other shell
  is one branch entering its row. Returns the product of the counts.

  `combination(geo, mats, cams, out, view, scratch, stack, worldid, origin, direction, footprint,
  camid, ray_kind, glane, lane, entries, t) -> (size, share)`: fills lane `lane` of `stack` with
  combination `t` of those branches (the crossings' choices in mixed radix, the farthest most
  significant), each entering in turn with its row, leaf and index (a plain shell with its row's
  index), and returns its size and the product of its branches' weights. The crossings' own
  losses are not counted: they lie before the origin."""

  behind: Callable[..., tuple[int, int]]
  branches: Callable[..., int]
  combination: Callable[..., tuple[int, float]]


def make_initial_stack(f: Features, closest: Callable[..., Hit], graphs: bool) -> InitialStack:  # noqa: C901, PLR0915 (the walk, its crossings and their combinations)
  """The `InitialStack` of rays traced by `closest` (a nearest-hit query keeping both sides of every
  surface) in a scene with graphs of surface leaves (`graphs`) or without (`f`: their features)."""
  begin_hit = graph.make_begin_hit(f) if graphs else None
  leaf_parts = make_leaf_events(f).leaf_parts if graphs else None

  @wp.func
  @device_generic
  def behind[G: SoftwareFields](
    # Model:
    geo: G,
    view: medium.MediaView,
    scratch: medium.MediumStack,
    # In:
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    lane: int,
  ) -> tuple[int, int]:
    """(entries, events) of the shells around `origin` (see `InitialStack.behind`)."""
    back = -direction
    n = int(0)
    travelled = float(0.0)
    step = float(0.0)
    events = int(0)
    while True:
      start = travelled + step
      hit = closest(geo, worldid, origin + back * start, back, 1.0e30)
      if hit.instance_id == -1:
        break
      travelled = start + hit.dist
      point = origin + back * travelled
      step = ray_offset(point, offset_floor(geo, hit.instance_id))
      sm = medium.shell_hit(view.table, view.shells, geo, worldid, hit.instance_id, hit.face_id)
      if sm[0] < 0:
        continue
      events += 1
      if events > view.guard:
        return n, events
      slot = medium.find_shell(scratch, n, lane, sm[0])
      if slot >= 0:
        n = medium.remove_slot(scratch, n, lane, slot)
      else:
        e = scratch.base + wp.static(medium.ENTRY_WORDS) * (n * scratch.lanes + lane)
        scratch.words[e] = sm[0]
        scratch.words[e + 1] = sm[1]
        scratch.words[e + 2] = 1
        scratch.reals[e + 3] = travelled
        n += 1
    for c in range(n):
      far = c
      for k in range(c + 1, n):
        if scratch.reals[_scratch_entry(scratch, k, lane) + 3] > scratch.reals[_scratch_entry(scratch, far, lane) + 3]:
          far = k
      if far != c:
        ec = _scratch_entry(scratch, c, lane)
        ef = _scratch_entry(scratch, far, lane)
        for w in range(wp.static(medium.ENTRY_WORDS)):
          held = scratch.words[ec + w]
          scratch.words[ec + w] = scratch.words[ef + w]
          scratch.words[ef + w] = held
    return n, events

  @wp.func
  @device_generic
  def crossing[G: SoftwareFields](  # noqa: PLR0913 (the walk's state at one crossing)
    # Model:
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    table: medium.MediumTable,
    # In:
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    dist: float,
    footprint: float,
    camid: int,
    ray_kind: int,
    glane: int,
    choice: int,
  ) -> tuple[int, int, int, float, float]:
    """(branches, medium row, leaf row, index, share) of the shell surface `dist` behind `origin`
    crossed forwards (see `InitialStack.branches`); branch `choice`'s rows, index and share. (0,
    ...): no graph surface there."""
    back = -direction
    point = origin + back * dist
    step = ray_offset(point, 0.0)
    hit = closest(geo, worldid, point + back * step, direction, 2.0 * step)
    if hit.instance_id == -1:
      return 0, -1, -1, 0.0, 0.0
    mat_id, nleaf, _ctx = begin_hit(geo, mats, cams, out, worldid, hit, point, direction, footprint, camid, ray_kind, glane)
    if nleaf == 0:
      return 0, -1, -1, 0.0, 0.0
    count = int(0)
    entered = float(0.0)
    row = int(-1)
    leaf_row = int(-1)
    ior = float(0.0)
    share = float(0.0)
    for ordinal in range(nleaf):
      leaf, base, w = graph.graph_leaf(mats.graph, mat_id, ordinal, glane, mats.graph_scratch)
      if w <= 0.0:
        continue
      _shares, solid, entry_ior = leaf_parts(
        geo, mats, table, worldid, hit, point, direction, footprint, mat_id, ordinal, glane, True
      )
      if solid:
        if count == choice:
          row = entry_row(mats.graph, table, mat_id, base)
          leaf_row = leaf
          ior = entry_ior
          share = w
        count += 1
        entered += w
    straight = 1.0 - entered
    if straight > 0.0:
      if count == choice:
        row = -1
        leaf_row = -1
        share = straight
      count += 1
    return count, row, leaf_row, ior, share

  @wp.func
  @device_generic
  def branches[G: SoftwareFields](
    # Model:
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    view: medium.MediaView,
    scratch: medium.MediumStack,
    # In:
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    camid: int,
    ray_kind: int,
    glane: int,
    lane: int,
    entries: int,
  ) -> int:
    """The combinations of the crossings' branches (see `InitialStack.branches`)."""
    total = int(1)
    if wp.static(graphs):
      for c in range(entries):
        e = _scratch_entry(scratch, c, lane)
        dist = scratch.reals[e + 3]
        count, _row, _leaf, _ior, _share = crossing(
          geo, mats, cams, out, view.table, worldid, origin, direction, dist, footprint, camid, ray_kind, glane, -1
        )
        scratch.words[e + 2] = wp.max(count, 1)
        total *= wp.max(count, 1)
    return total

  @wp.func
  @device_generic
  def combination[G: SoftwareFields](  # noqa: PLR0913 (the crossings and the stack they fill)
    # Model:
    geo: G,
    mats: LayeredMaterials,
    cams: Cameras,
    out: OutputArrays,
    view: medium.MediaView,
    scratch: medium.MediumStack,
    stack: medium.MediumStack,
    # In:
    worldid: int,
    origin: wp.vec3,
    direction: wp.vec3,
    footprint: float,
    camid: int,
    ray_kind: int,
    glane: int,
    lane: int,
    entries: int,
    t: int,
  ) -> tuple[int, float]:
    """(size, share) of combination `t` filled into lane `lane` of `stack` (see
    `InitialStack.combination`)."""
    digits = int(1)
    for c in range(entries):
      digits *= scratch.words[_scratch_entry(scratch, c, lane) + 2]
    size = int(0)
    share = float(1.0)
    rest = t
    for c in range(entries):
      e = _scratch_entry(scratch, c, lane)
      digits = digits // scratch.words[e + 2]
      choice = rest // digits
      rest = rest - choice * digits
      m = scratch.words[e + 1]
      row = m
      leaf = int(-1)
      ior = medium.row_ior(view.table, worldid, m)
      if wp.static(graphs):
        dist = scratch.reals[e + 3]
        count, branch_row, branch_leaf, branch_ior, branch_share = crossing(
          geo, mats, cams, out, view.table, worldid, origin, direction, dist, footprint, camid, ray_kind, glane, choice
        )
        if count > 0:
          row = branch_row
          leaf = branch_leaf
          ior = branch_ior
          share *= branch_share
      if row >= 0:
        size = medium.push_shell(view.table, stack, size, lane, scratch.words[e], row, leaf, ior)
    return size, share

  return InitialStack(behind, branches, combination)


@wp.func
def _scratch_entry(
  # Model:
  scratch: medium.MediumStack,
  # In:
  slot: int,
  lane: int,
) -> int:
  """The first word of entry `slot` of lane `lane` in a medium stack used as `InitialStack`'s
  scratch."""
  return scratch.base + wp.static(medium.ENTRY_WORDS) * (slot * scratch.lanes + lane)


@wp.kernel
def begin_batch(
  # In:
  sq: ShadowBatch,
  limit: int,
  direct: int,
  # Out:
  ctl: wp.array1d[wp.int32],
):
  """A chunk loop over the rays of shadow batch `sq` without parent paths (at most `limit`; with
  `direct` its slots up to its capacity, else its count), a block of lanes a slice of them, in the
  block shape the last chunk ended with (`advance_block`, `end_slice`)."""
  n = wp.min(sq.capacity, limit)
  if direct == 0:
    n = wp.min(sq.count[0], n)
  ctl[wp.static(CTL_RUN)] = wp.where(n > 0, 1, 0)
  ctl[wp.static(CTL_SAMPLES)] = n
  ctl[wp.static(CTL_START)] = 0
  ctl[wp.static(CTL_ROOTS)] = 0
  ctl[wp.static(CTL_ACTIVE)] = 0
  ctl[wp.static(CTL_OVERFLOW)] = 0
  ctl[wp.static(CTL_INIT)] = 0


@wp.kernel
def end_slice(
  # Out:
  ctl: wp.array1d[wp.int32],
):
  """A slice of a shadow batch without parent paths was walked and merged unless one of its rays
  needed more pending depth than the block's shape holds (`advance_block` then walks it again in
  the next shape)."""
  if ctl[wp.static(CTL_OVERFLOW)] == 0:
    ctl[wp.static(CTL_ACTIVE)] = 0
