"""The host side of the transport (`core/kernels/transport.py`): one fixed pool per renderer, the
chunk loop that runs a wavefront chunk's samples block by block until every root's tree has ended.

A chunk's samples run in blocks of Q roots. A block starts from its samples' first hits (the
chunk's primary visibility) and the shells around each camera; a round traces the lanes that
travel, integrates their segments, shades their surface events with their shadow windows,
traces the windows in order through the media, and writes each lane's next state, which the
round compacts. A pass of the loop is `SEGMENT` rounds between two `transport.advance_block`
steps on the device: a block whose trees needed more pending parents than D runs again from its
first root in the next shape of the ladder (D doubled, fewer lanes in the same pool, its roots
committed meanwhile written again), a finished block gives way to the next, the last one ends
the loop. With the soft area shadows on (`shadows.area_rays`) each sample's first surface sums
them (`transport.TransportArea`, planned per frame: `AreaPlan`), which the pass reads in place
of tracing the camera's first surfaces again (`area_launch`). The same pool and loop trace the
frame's shadow batches without parent paths (`trace_batch`: the light grid's and the GI's): a
block's lanes take a slice of the batch, each ray walked from the medium stack it starts in, and
a slice one of whose rays needs more pending parents than D is walked again in the next shape
before any of it is merged. The pass
reads the shape from the control words and every launch keeps the first shape's size, so one
pass serves every block and shape:
* eagerly the host reads the control and error words (pinned) after each pass;
* recorded with conditional graph nodes, `wp.capture_while` repeats the pass on the device;
* recorded without them, the recording is cut (`graph.Segments.cut`): at a replay the pass runs
  as its own graph (recorded at the first replay), the host reading the words after each.
The GI bakes' probe, relight and basis rays of a frame the transport reaches run in the same
pool and loop (`trace_gi`): a block's lanes take a slice of the bake's batch, each root from the
first hit the bake traced for it, staged until its block ends whole and then written to its
target (`transport.gi_commit`, before the loop moves on), never to a camera output.
A failure the kernels report (a path or tree past its execution guard, a tree deeper than one
lane holds) is latched on the device with the submission it came in (each frame counts one at its
first transport work, a GI bake's or its camera's: `open_frame`, `transport.count_frame`): the
first stays until the runner is dropped, so a later frame cannot cover it. Eagerly and at the
cut's pass boundaries the host raises it at once (`TransportError`); every frame ends with one
asynchronous copy of its code word to a page-locked word (`end_frame`) that `poll` reads before
the next submission, waiting for the stream that produced it only when the word holds a failure.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp.core.kernels import medium, transport
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.wf_common import (
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_CULL,
  BoundedShadowBatch,
  BudgetQueue,
  ClosestBatch,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
)
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.pipeline.upload.media import SceneMedia, vacuum_media
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.shade.gi.basis import MAX_BASIS_GROUPS
from raywarp.core.shade.gi.cube import Cube
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace.optix import graph
from raywarp.core.trace.optix.dispatch import _copy_struct, continuation_modes, gi_transport, graph_shadows

if TYPE_CHECKING:
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.shadows.area import AreaLaunch
  from raywarp.core.trace.context import FrameContext

# The transport's share of the device memory (pool, its counters and scan space) and the share
# of it counters and scan space take.
BUDGET_BYTES: Final = 64 << 20
OVERHEAD_BYTES: Final = 1 << 20
# Rounds of one pass of the chunk loop.
SEGMENT: Final = 4

type Structs = tuple[WavefrontGeo, LayeredMaterials, Lights, Cameras, EnvironmentArrays, OutputArrays]

# The failures' names (`TransportError.name`) and what they mean.
_NAMES: Final = {
  medium.ERROR_PATH_EVENTS: "path_events",
  medium.ERROR_TREE_EVENTS: "tree_events",
  medium.ERROR_SHADOW_EVENTS: "shadow_events",
  medium.ERROR_PENDING_DEPTH: "pending_depth",
}
_FAILURES: Final = {
  medium.ERROR_PATH_EVENTS: "a path crossed more medium boundaries than its execution guard",
  medium.ERROR_TREE_EVENTS: "a branching tree made more continuation events than its execution guard",
  medium.ERROR_SHADOW_EVENTS: "a shadow ray crossed more medium boundaries than its execution guard",
  medium.ERROR_PENDING_DEPTH: "a branching tree needed more pending parents than one transport lane holds",
}


def _guards(ctx: FrameContext) -> tuple[int, int]:
  """The execution guards of the frame: a bent path's boundary events max(4096, 8 (H + L + 1)),
  a tree's continuation events max(65536, 16 (H + L + 1)), H the scene's shell crossings a
  straight ray can make, L `max_layers`."""
  media = ctx.scene.media
  h = 0 if media is None else media.shells.crossings
  n = h + ctx.params.max_layers + 1
  return max(4096, 8 * n), max(65536, 16 * n)


def gi_groups(ctx: FrameContext) -> int:
  """The staged rows a lane of the transport keeps for a GI root (`transport.GiRoots`): a basis
  bake's most groups (MAX_BASIS_GROUPS), else one, while the GI bakes run in the transport
  (`gi_transport`); none otherwise. 12 bytes each, within the transport's budget."""
  if not ctx.effective.gi or not gi_transport(ctx):
    return 0
  return MAX_BASIS_GROUPS if ctx.settings.gi.basis else 1


def _frame_table(table: medium.MediumTable, frame: Frame) -> medium.MediumTable:
  """The medium table frame `frame` reads: the scene's coefficients, shared, with the frame's
  `specular_ior` table (`medium.row_ior`; the scene's own `table` is not changed)."""
  t = medium.MediumTable()
  t.sigma_a, t.sigma_s, t.emission, t.g = table.sigma_a, table.sigma_s, table.emission, table.g
  t.ior, t.priority, t.world = table.ior, table.priority, table.world
  t.specular_ior = frame.material_specular_ior
  return t


def _host(n: int, dtype: type, device: wp.Device) -> wp.array:
  """A host array of `n` zeros the device copies into (page-locked for a CUDA device)."""
  return wp.zeros(n, dtype=dtype, device="cpu", pinned=device.is_cuda)


class TransportError(RuntimeError):
  """A transport frame's first failure (`medium.report`): the submission it came in, its name, what
  the failing root was (`target`: "camera", or a GI bake's "probe", "relight", "basis" or "basis
  bounce" ray: `transport.GOAL_NAMES`) and the record's world, pixel (a camera sample's flat index
  in the world's output images, cameras in order; a GI root's ray in its bake's batch), sample (a
  camera sample's within the pixel; a GI root's page: its group or relight row), leaf, shell,
  count, queue lane and remaining distance."""

  def __init__(self, record: np.ndarray, remaining: float, detail: str, *, repeated: bool = False) -> None:
    """The failure of error record `record` (`medium.ERROR_*` words), its ray's `remaining`
    distance and the `detail` of its count; `repeated`: raised before."""
    code = int(record[medium.ERROR_CODE])
    self.repeated = repeated
    self.sequence = int(record[medium.ERROR_SEQUENCE])
    self.name = _NAMES.get(code, f"failure_{code}")
    goal = int(record[medium.ERROR_TARGET])
    self.target = transport.GOAL_NAMES[goal] if 0 <= goal < len(transport.GOAL_NAMES) else f"target_{goal}"
    self.world = int(record[medium.ERROR_WORLD])
    self.pixel = int(record[medium.ERROR_PIXEL])
    self.sample = int(record[medium.ERROR_SAMPLE])
    self.leaf = int(record[medium.ERROR_LEAF])
    self.shell = int(record[medium.ERROR_SHELL])
    self.count = int(record[medium.ERROR_COUNT])
    self.lane = int(record[medium.ERROR_LANE])
    self.remaining = remaining
    where = f"pixel {self.pixel}, sample {self.sample}"
    if goal != transport.GOAL_CAMERA:
      where = f"{self.target} ray {self.pixel} of page {self.sample}"
    super().__init__(
      f"{_FAILURES.get(code, self.name)} (submission {self.sequence}, {self.name}): world {self.world}, "
      f"{where}, leaf {self.leaf}, shell {self.shell}, {detail}, lane {self.lane}, "
      f"{remaining:.6g} m of the ray left"
    )


def overhead_bytes(lanes: int, device: wp.Device) -> int:
  """A: the transport's memory besides its pool for blocks of `lanes` lanes: the compaction's flags
  and ranks, its scan's workspace, the control words, the error record and its distance, each
  aligned to 256 bytes."""

  def aligned(n: int) -> int:
    return -(-n // 256) * 256

  scan = wp.utils.array_scan_temp_storage_size(lanes, wp.int32, device=device) if device.is_cuda else 0
  return (
    2 * aligned(4 * lanes)
    + aligned(max(1, scan))
    + aligned(4 * transport.CTL_WORDS)
    + aligned(4 * medium.ERROR_WORDS)
    + aligned(4)
  )


class LaneCompaction:
  """The stable compaction of a block's output states (`transport.compact_*`): flags, their
  exclusive scan (`wp.utils.array_scan` in a workspace allocated here, so that no capture
  allocates), the live states moved in order to the front of the input states, their count to
  CTL_ACTIVE. Its n slots are the most lanes of the pool's shapes: a shape of fewer lanes keeps
  the same arrays."""

  def __init__(self, lanes: int, device: wp.Device) -> None:
    """The flags and ranks of `lanes` output states and the scan's workspace (CUDA; none on the
    CPU), run once so that its first capture records no load."""
    self.device = device
    self.flags = wp.zeros(lanes, dtype=wp.int32, device=device)
    self.index = wp.zeros(lanes, dtype=wp.int32, device=device)
    self.temp: wp.array | None = None
    if device.is_cuda:
      size = wp.utils.array_scan_temp_storage_size(lanes, wp.int32, device=device)
      self.temp = wp.empty(max(1, size), dtype=wp.uint8, device=device)
    wp.utils.array_scan(self.flags, self.index, inclusive=False, temp_storage=self.temp)

  def __call__(self, words: wp.array, reals: wp.array, ctl: wp.array) -> None:
    """Compacts the block of the pool `words` (`reals` its float view) whose control words are
    `ctl`."""
    dev = self.device
    n = self.flags.shape[0]
    wp.launch(transport.compact_flags, dim=n, inputs=[words, reals, ctl], outputs=[self.flags], device=dev)
    wp.utils.array_scan(self.flags, self.index, inclusive=False, temp_storage=self.temp)
    wp.launch(transport.compact_scatter, dim=n, inputs=[words, reals, ctl, self.flags, self.index], device=dev)
    wp.launch(transport.compact_count, dim=1, inputs=[ctl, self.flags, self.index, n], device=dev)


@dataclasses.dataclass(frozen=True, slots=True)
class AreaPlan:
  """The soft area shadows a transport frame sums (`transport.TransportArea`; the pass' launch,
  `area.AreaShadows`): `rays` per light, at most `casters` lights a pixel (0: every one), `items`
  lights a shading point softens at most, `nworld` worlds of `npix` pixels."""

  rays: int
  casters: int
  items: int
  nworld: int
  npix: int


class TransportRunner:
  """The transport's buffers on `device` and its chunk loop (`render_chunk`)."""

  def __init__(self, device: wp.Device) -> None:
    """The error record (kept until the runner is dropped), its host copies and the published
    word; no pool until the first chunk (`render_chunk`)."""
    self.device = device
    self.words: wp.array | None = None
    self.shapes: list[transport.PoolShape] = []
    self._key: tuple[int, int, int, int | None, int] | None = None
    self.work = transport.TransportWork()
    # The GI roots' staged rows (`gi_groups` a lane) and the material rows' continuation.
    self.staged: wp.array | None = None
    self._modes: tuple[dict[int, object], wp.array] | None = None
    self._empty: transport.GiRoots | None = None
    self.compaction: LaneCompaction | None = None
    self.error = wp.zeros(medium.ERROR_WORDS, dtype=wp.int32, device=device)
    self.error_dist = wp.zeros(1, dtype=wp.float32, device=device)
    self.host_ctl = _host(transport.CTL_WORDS, wp.int32, device)
    self.host_error = _host(medium.ERROR_WORDS, wp.int32, device)
    self.host_dist = _host(1, wp.float32, device)
    self.published = _host(1, wp.int32, device)
    self.reported = False
    self._stream: wp.Stream | None = None
    self._vacuum: SceneMedia | None = None
    self._area_plan: AreaPlan | None = None
    self._area_key: tuple[int, int, int, int] | None = None
    self._area_buffers: list[wp.array] = []
    self._open = False

  def release(self) -> None:
    """Drops the pool and the block's buffers once the work using them is done (a failure it
    reported and not yet raised raises)."""
    if self.words is not None:
      self._drain()
    self.words = None
    self.shapes = []
    self._key = None
    self.work = transport.TransportWork()
    self.compaction = None
    self.staged = None
    self._modes = None
    self._area_key = None
    self._area_buffers = []

  def _ensure(self, shells: int, depth: int, width: int, registers: int | None, groups: int) -> int:  # noqa: PLR0915 (every buffer of the pool's shapes)
    """The pool and the buffers of the ladder of block shapes from `fit_pool(..., depth, width)`
    (`transport.ladder`; `registers`: the material graphs', a lane a scratch lane of theirs, None
    without graphs), all sized for its first (widest) shape: its lanes. `groups`: the GI roots'
    staged rows a lane (`gi_groups`), 12 bytes each taken from the same budget as the pool."""
    key = (shells, depth, width, registers, groups)
    if self._key == key:
      return self.shapes[0].lanes
    dev = self.device
    if self._key is not None:
      self._drain()
    overhead = OVERHEAD_BYTES
    reserved = 0
    while True:
      shapes = transport.ladder(BUDGET_BYTES - reserved, overhead, shells, depth, width, graph_registers=registers)
      need = overhead_bytes(shapes[0].lanes, dev)
      rows = 12 * groups * shapes[0].lanes
      if need <= overhead and rows <= reserved:
        break
      overhead = max(overhead, need)
      reserved = max(reserved, rows)
    pool = (BUDGET_BYTES - reserved - overhead) // 4
    self.staged = wp.zeros(max(reserved // 12, 1), dtype=wp.vec3, device=dev) if groups > 0 else None
    if self.words is None or self.words.shape[0] != pool:
      self.words = wp.zeros(pool, dtype=wp.int32, device=dev)
    q = shapes[0].lanes
    n = q * max(shapes[0].width, 1)
    work = transport.TransportWork()
    work.ctl = wp.array(transport.control_words(shapes, shells), dtype=wp.int32, device=dev)
    cb = ClosestBatch()
    cb.ray0 = wp.zeros(q, dtype=wp.vec4, device=dev)
    cb.direction = wp.zeros(q, dtype=wp.vec3, device=dev)
    cb.meta = wp.zeros(q, dtype=wp.vec2i, device=dev)
    cb.count = wp.zeros(1, dtype=wp.int32, device=dev)
    cb.capacity = q
    cb.vis = VisBuffer()
    cb.vis.data = wp.zeros(q, dtype=wp.vec4ui, device=dev)
    work.cb = cb
    sq = work.sq
    sq.ray0 = wp.zeros(n, dtype=wp.vec4, device=dev)
    sq.weight = wp.zeros(n, dtype=wp.vec3, device=dev)
    sq.meta = wp.zeros(n, dtype=wp.vec3i, device=dev)
    sq.count = wp.zeros(1, dtype=wp.int32, device=dev)
    sq.capacity = n
    sq.accum_hdr = wp.zeros(q, dtype=wp.vec3, device=dev)
    sq.accum_direct = wp.zeros(q, dtype=wp.vec3, device=dev)
    sq.accum_indirect = wp.zeros(q, dtype=wp.vec3, device=dev)
    sq.budget_vis = wp.zeros(2 * q, dtype=wp.vec3, device=dev)
    work.sq = sq
    # A budget row per lane (`wf_common._alloc_budget_row_bounded`), resolved after its event's
    # last window.
    bq = BudgetQueue()
    bq.dst_slot = wp.zeros(q, dtype=wp.int32, device=dev)
    bq.mode_flags = wp.zeros(q, dtype=wp.int32, device=dev)
    bq.total = wp.zeros(q, dtype=wp.vec3, device=dev)
    bq.casters = wp.zeros(q, dtype=wp.vec3, device=dev)
    bq.traced = wp.zeros(q, dtype=wp.vec3, device=dev)
    bq.next_c = wp.zeros(q, dtype=wp.vec3, device=dev)
    bq.layer_scale = wp.zeros(q, dtype=wp.vec3, device=dev)
    bq.weakest_y = wp.zeros(q, dtype=wp.float32, device=dev)
    bq.next_y = wp.zeros(q, dtype=wp.float32, device=dev)
    bq.count = wp.zeros(1, dtype=wp.int32, device=dev)
    bq.capacity = q
    work.bq = bq
    self.work = work
    self.compaction = LaneCompaction(q, dev)
    self.shapes = shapes
    self._key = key
    return q

  def begin_frame(self, area: AreaPlan | None = None) -> None:
    """Before a transport frame's first chunk: its submission is counted on the device unless the
    frame's earlier transport work counted it (`open_frame`: its GI bakes), and the soft area
    shadows its chunks sum planned (`area`; None: none)."""
    self.open_frame()
    self._area_plan = area

  def open_frame(self) -> None:
    """At a frame's first transport work (its GI bakes' rays, its shadow batches or its camera's
    chunks): its submission counted on the device once, until `end_frame`."""
    if not self._open:
      wp.launch(transport.count_frame, dim=1, outputs=[self.error], device=self.device)
      self._open = True

  @property
  def is_open(self) -> bool:
    """Whether a frame's transport work was submitted and its frame not ended (`end_frame`)."""
    return self._open

  def area_launch(self, launch: AreaLaunch) -> None:
    """Writes the pass' `launch` from the soft area shadows the frame's chunks summed
    (`transport.area_compose`): each pixel's sums and state, once."""
    soft, hard, total, state = self._area_buffers[4:]
    wp.launch(
      transport.area_compose, dim=soft.shape, inputs=[soft, hard, total, state], outputs=[launch], device=self.device
    )

  def end_frame(self) -> None:
    """After the frame's last transport work (its camera's last chunk, or a standalone GI
    update's last bake), outside its loops: one asynchronous copy of the record's code word to the
    published word (`poll`; the host never clears it)."""
    dev = self.device
    self._stream = wp.get_stream(dev) if dev.is_cuda else None
    wp.copy(self.published, self.error, count=1)
    self._open = False

  def poll(self) -> None:
    """Raises the first failure (`TransportError`) once an ended frame published it (no
    synchronisation while the word is 0); every later poll raises it again."""
    if int(self.published.numpy()[0]) != 0:
      self._fail()

  def _drain(self) -> None:
    """Waits for the stream of the last frame and raises its failure (`TransportError`) unless one
    was raised already."""
    if self._stream is not None:
      wp.synchronize_stream(self._stream)
    if not self.reported and int(self.error.numpy()[medium.ERROR_CODE]) != 0:
      self._fail()

  def _fail(self) -> None:
    """Raises the device's whole record once the stream that produced it is done."""
    if self._stream is not None:
      wp.synchronize_stream(self._stream)
    self._raise(self.error.numpy().copy(), float(self.error_dist.numpy()[0]))

  def render_chunk(  # noqa: PLR0913 (the chunk's frame structs)
    self,
    ctx: FrameContext,
    frame: Frame,
    tracer: object,
    chunk: WavefrontChunk,
    seed: wp.array,
    vis: VisBuffer,
    target: ShadowBatch,
    n_samples: int,
    structs: Structs,
  ) -> None:
    """Shades the chunk's `n_samples` samples from their first hits `vis` through the transport,
    each root's radiance written to its sample of `target`'s accumulators (the module doc).

    Raises:
      TransportError: a path or tree passed its execution guard, or a tree needed more pending
        parents than one lane holds (eagerly, or at a replay without conditional graph nodes).
      RuntimeError: a recording without conditional graph nodes outside a `Renderer.capture`.
      MemoryError: one lane does not fit the transport's budget.
    """
    q = self._prepare(ctx, frame)
    self._area(q)
    work = self.work
    work.target = target
    wp.launch(transport.begin_chunk, dim=1, inputs=[n_samples], outputs=[work.ctl], device=self.device)
    geo, mats, _lit, cams, _env, out = structs
    words = self.words
    assert words is not None
    reals = words.view(wp.float32)
    k = transport.make_advance_transport()

    def start() -> None:
      inputs = [geo, mats, cams, seed, chunk, vis, words, reals, work]
      wp.launch(k.init, dim=q, inputs=inputs, outputs=[out], device=self.device)

    def body() -> None:
      self._pass(ctx, frame, tracer, chunk, structs, q, work, start, None)

    self._run(body)

  def trace_gi(  # noqa: PLR0913 (the bake's batch, its target and its frame's structs)
    self,
    ctx: FrameContext,
    frame: Frame,
    tracer: object,
    chunk: WavefrontChunk,
    structs: Structs,
    goal: int,
    roots: transport.GiRoots,
    count: int,
  ) -> None:
    """Traces `count` GI roots of a bake (`goal`, `transport.GOAL_*`; `roots`: their first rays
    and hits, keys and targets, `transport.GiRoots`, its `modes` set here) through the transport
    (the module doc): a block's lanes take a slice of the batch, each from the first hit the bake
    traced for it (no second trace), shaded as the probe kernels shade a hit, and its root written
    whole once its block ended without an overflow or a failure (`transport.gi_commit`); a block
    whose trees needed more pending parents runs again deeper, nothing of it written before.

    Raises:
      TransportError: a path or tree passed its execution guard, or a tree needed more pending
        parents than one lane holds (eagerly, or at a replay without conditional graph nodes).
      RuntimeError: a recording without conditional graph nodes outside a `Renderer.capture`.
      MemoryError: one lane does not fit the transport's budget.
    """
    self.open_frame()
    q = self._prepare(ctx, frame)
    work = self._gi_work(ctx, goal, roots)
    dev = self.device
    words = self.words
    assert words is not None
    reals = words.view(wp.float32)
    wp.launch(transport.begin_chunk, dim=1, inputs=[count], outputs=[work.ctl], device=dev)

    def start() -> None:
      wp.launch(transport.gi_init, dim=q, inputs=[words, reals, work], device=dev)

    def finish() -> None:
      wp.launch(transport.gi_commit, dim=q, inputs=[words, reals, work], device=dev)
      wp.launch(transport.gi_delivered, dim=1, inputs=[work], device=dev)

    def body() -> None:
      self._pass(ctx, frame, tracer, chunk, structs, q, work, start, finish)

    self._run(body)

  def gi_roots(self, first: ClosestBatch, key: wp.array, spread: float, cube: Cube) -> transport.GiRoots:
    """GI roots (`transport.GiRoots`) of first rays and hits `first`, keys `key`, cone `spread`
    and basis cube `cube`: one group, surfaces and media emitting, nothing recorded and no target
    yet (the bake sets what it writes; the others stay empty)."""
    roots: transport.GiRoots = _copy_struct(self._targets())
    roots.first, roots.key, roots.spread, roots.cube = first, key, float(spread), cube
    roots.groups, roots.sky_group, roots.record, roots.glow = 1, 0, 0, 1
    roots.vol_scale, roots.nprobe, roots.first_probe, roots.first_unit = 1.0, 1, 0, 0
    return roots

  def _targets(self) -> transport.GiRoots:
    """GI roots whose targets and tables are empty arrays (made once)."""
    if self._empty is None:
      dev = self.device
      hits = gi_kernels.RayHits()
      hits.fixed = wp.empty((0, 0), dtype=wp.vec3, device=dev)
      hits.weight = wp.empty((0, 0), dtype=wp.vec3h, device=dev)
      hits.at = wp.empty((0, 0), dtype=wp.float32, device=dev)
      hits.normals = wp.empty((0, 0), dtype=wp.vec2ui, device=dev)
      self._empty = transport.GiRoots()
      e = self._empty
      e.group_of = e.group_is_unit = wp.empty(0, dtype=wp.int32, device=dev)
      e.total = e.fixed = e.weight = wp.empty(0, dtype=wp.vec3, device=dev)
      e.dist = e.sky = e.at = wp.empty(0, dtype=wp.float32, device=dev)
      e.normals = wp.empty(0, dtype=wp.vec2ui, device=dev)
      e.basis = wp.empty((0, 0, 0), dtype=wp.vec3, device=dev)
      e.basis_dist = e.basis_sky = wp.empty((0, 0), dtype=wp.float32, device=dev)
      e.hits = hits
      e.modes = wp.empty(0, dtype=wp.uint8, device=dev)
    return self._empty

  def _gi_work(self, ctx: FrameContext, goal: int, roots: transport.GiRoots) -> transport.TransportWork:
    """The block's work for GI roots of `goal`: the runner's (`_prepare`) with its shadow batch's
    staged rows (`staged`), no soft area shadows, the roots (`roots`, the frame's continuation
    rows set: `_rows`) and their target in its failures."""
    staged = self.staged
    assert staged is not None, "the GI's roots run in a transport prepared for them (gi_groups)"
    base = self.work
    work = transport.TransportWork()
    work.ctl, work.cb, work.bq, work.target = base.ctl, base.cb, base.bq, base.target
    sq: BoundedShadowBatch = _copy_struct(base.sq)
    sq.accum_hdr = staged
    work.sq = sq
    view: medium.MediaView = _copy_struct(base.media)
    view.target = goal
    work.media = view
    work.area = transport.TransportArea()
    work.tree_guard = base.tree_guard
    work.goal = goal
    roots.modes = self._rows(ctx)
    work.gi = roots
    return work

  def _rows(self, ctx: FrameContext) -> wp.array:
    """The continuation of each material row the frame can show (`continuation_modes`, one byte a
    row; empty without graphs), on the device, made again when the dispatch's modes change."""
    modes = continuation_modes(ctx)
    if self._modes is None or self._modes[0] is not modes:
      rows = np.zeros(max(modes, default=-1) + 1, np.uint8)
      for m, mode in modes.items():
        rows[m] = int(mode)
      self._modes = (modes, wp.array(rows, dtype=wp.uint8, device=self.device))
    return self._modes[1]

  def trace_batch(  # noqa: PLR0913 (the batch and its frame's structs)
    self,
    ctx: FrameContext,
    frame: Frame,
    tracer: object,
    chunk: WavefrontChunk,
    sq: ShadowBatch,
    limit: int,
    structs: tuple[LayeredMaterials, Lights, Cameras, OutputArrays],
    *,
    direct: bool,
  ) -> None:
    """Traces shadow batch `sq` of the frame, rays without parent paths (the GI, light grid and
    area passes'; at most `limit`, with `direct` its slots up to its capacity, else its count):
    a block's lanes take a slice of them, each ray walked from the medium stack it starts in as
    the transport's own shadow rays are and merged into its target as `trace_shadow_batch` merges
    it (`SoftwareThinTracer.trace_parentless`). A slice one of whose rays needs more pending
    depth than the block's shape holds is walked again in the next shape of the ladder, nothing
    of it merged before.

    Raises:
      TransportError: a ray passed its execution guard, or needed more pending depth than one lane
        holds (eagerly, or at a replay without conditional graph nodes).
      RuntimeError: a recording without conditional graph nodes outside a `Renderer.capture`.
      MemoryError: one lane does not fit the transport's budget.
    """
    self.open_frame()
    q = self._prepare(ctx, frame)
    work = self.work
    dev = self.device
    words = self.words
    assert words is not None
    wp.launch(transport.begin_batch, dim=1, inputs=[sq, limit, int(direct)], outputs=[work.ctl], device=dev)
    flags = chunk.trace_flags

    def body() -> None:
      wp.launch(transport.advance_block, dim=1, inputs=[self.error, 1], outputs=[work.ctl], device=dev)
      tracer.trace_parentless(  # type: ignore[attr-defined]
        ctx,
        frame,
        structs,
        sq,
        words,
        work,
        q,
        alpha_cutout=bool(flags & THIN_ALPHA_CUTOUT),
        cull=bool(flags & THIN_CULL),
        bake=bool(flags & THIN_BAKE_MASK),
        graphs=graph_shadows(ctx),
      )
      wp.launch(transport.end_slice, dim=1, outputs=[work.ctl], device=dev)
      wp.launch(transport.advance_block, dim=1, inputs=[self.error, 0], outputs=[work.ctl], device=dev)

    self._run(body)

  def prepare(self, ctx: FrameContext, frame: Frame) -> None:
    """Allocates what the frame's transport work uses (`_prepare`: the pool, its buffers and the
    GI rows; the material rows' continuation and the GI roots' empty targets), outside a capture."""
    self._prepare(ctx, frame)
    self._rows(ctx)
    self._targets()

  def _prepare(self, ctx: FrameContext, frame: Frame) -> int:
    """The pool and buffers for the frame's media, graphs and shadows (`_ensure`) and the media
    view of its tables and guards; returns the lanes of the widest block."""
    media = ctx.scene.media
    if media is None:
      if self._vacuum is None:
        self._vacuum = vacuum_media(self.device)
      media = self._vacuum
    shells = media.shells.count
    width = transport.SHADOW_WINDOW if ctx.effective.shadows else 0
    graphs = ctx.scene.graph
    registers = None if graphs is None else max(graphs.registers, 1)
    q = self._ensure(shells, transport.BRANCH_DEPTH, width, registers, gi_groups(ctx))
    path_guard, tree_guard = _guards(ctx)
    view = medium.MediaView()
    view.table, view.shells = _frame_table(media.table, frame), media.shell_table
    view.guard = path_guard
    view.error = self.error
    view.error_dist = self.error_dist
    work = self.work
    work.media = view
    work.tree_guard = tree_guard
    return q

  def _area(self, q: int) -> None:
    """The work's soft area shadows (`transport.TransportArea`) for blocks of `q` lanes: the
    frame's plan's (`begin_frame`), its items' visibility rows past the lanes' accumulators; off
    without a plan."""
    plan = self._area_plan
    area = transport.TransportArea()
    if plan is not None:
      dev = self.device
      rows = q + 2 * q * plan.items
      sq = self.work.sq
      if sq.accum_hdr.shape[0] < rows:
        sq.accum_hdr = wp.zeros(rows, dtype=wp.vec3, device=dev)
        self.work.sq = sq
      key = (q, plan.items, plan.nworld, plan.npix)
      if self._area_key != key:
        n, pixels = q * plan.items, (plan.nworld, plan.npix)
        self._area_buffers = [
          wp.zeros(q, dtype=wp.int32, device=dev),
          wp.zeros(n, dtype=wp.vec3, device=dev),
          wp.zeros(n, dtype=wp.float32, device=dev),
          wp.zeros(q, dtype=wp.vec2i, device=dev),
          wp.zeros(pixels, dtype=wp.vec3, device=dev),
          wp.zeros(pixels, dtype=wp.vec3, device=dev),
          wp.zeros(pixels, dtype=wp.vec3, device=dev),
          wp.zeros(pixels, dtype=wp.int32, device=dev),
        ]
        self._area_key = key
      area.rays = plan.rays
      area.casters = plan.casters
      area.items = plan.items
      area.rows = q
      area.count, area.c_fade, area.v_weight, area.where = self._area_buffers[:4]
      area.soft, area.hard, area.total, area.state = self._area_buffers[4:]
    self.work.area = area

  def _run(self, body: Callable[[], None]) -> None:
    """Runs the chunk loop of passes `body`: eagerly, as a conditional graph node while recording,
    or cut at the loop where conditional nodes are missing (`_cut`)."""
    dev = self.device
    if not device_caps(dev).capturing():
      self._loop(body, None, wp.get_stream(dev) if dev.is_cuda else None)
    elif wp.is_conditional_graph_supported():
      wp.capture_while(self.work.ctl[transport.CTL_RUN : transport.CTL_RUN + 1], body)
    else:
      self._cut(body)

  def _cut(self, body: Callable[[], None]) -> None:
    """Cuts the recording at the chunk loop (no conditional graph nodes): a replay runs it as
    `_loop` does, the pass as its own graph."""
    segments = graph.recording(wp.get_stream(self.device))
    if segments is None:
      raise RuntimeError("the transport is recorded only inside Renderer.capture where CUDA graphs have no conditional nodes")
    passes: list[wp.Graph] = []

    def run(stream: wp.Stream) -> None:
      if not passes:
        wp.capture_begin(stream=stream, force_module_load=False)
        try:
          body()
        finally:
          passes.append(wp.capture_end(stream=stream))
      self._loop(None, passes[0], stream)

    segments.cut(run)

  def _loop(self, body: Callable[[], None] | None, recorded: wp.Graph | None, stream: wp.Stream | None) -> None:
    """Runs passes (`body`, or the `recorded` one on `stream`) until the chunk loop ends, reading
    the control and error words after each; raises a reported failure."""
    work = self.work
    while True:
      if recorded is not None:
        wp.capture_launch(recorded, stream=stream)
      else:
        assert body is not None
        body()
      if stream is not None:
        wp.copy(self.host_ctl, work.ctl, stream=stream)
        wp.copy(self.host_error, self.error, stream=stream)
        wp.copy(self.host_dist, self.error_dist, stream=stream)
        wp.synchronize_stream(stream)
        ctl, err, dist = self.host_ctl.numpy(), self.host_error.numpy(), self.host_dist.numpy()
      else:
        ctl, err, dist = work.ctl.numpy(), self.error.numpy(), self.error_dist.numpy()
      if int(err[medium.ERROR_CODE]) != 0:
        # Published too: every later poll raises it.
        self.published.numpy()[0] = err[medium.ERROR_CODE]
        self._raise(err.copy(), float(dist[0]))
      if int(ctl[transport.CTL_RUN]) == 0:
        return

  def _pass(  # noqa: PLR0913 (one pass's kernels and their structs)
    self,
    ctx: FrameContext,
    frame: Frame,
    tracer: object,
    chunk: WavefrontChunk,
    structs: Structs,
    q: int,
    work: transport.TransportWork,
    start: Callable[[], None],
    finish: Callable[[], None] | None,
  ) -> None:
    """One pass of the chunk loop (the module doc) of `work`: the block step, a starting block's
    roots (`start`) and their medium stacks, `SEGMENT` rounds, the block's end (`finish`: GI roots
    written), the loop's end decided."""
    _geo, mats, _lit, cams, _env, out = structs
    dev = self.device
    words = self.words
    assert words is not None
    reals = words.view(wp.float32)
    alpha_cutout = bool(chunk.trace_flags & THIN_ALPHA_CUTOUT)
    cull = bool(chunk.trace_flags & THIN_CULL)
    bake = bool(chunk.trace_flags & THIN_BAKE_MASK)
    k = transport.make_advance_transport()
    wp.launch(transport.advance_block, dim=1, inputs=[self.error, 1], outputs=[work.ctl], device=dev)
    start()
    tracer.trace_camera_stacks(  # type: ignore[attr-defined]
      ctx, frame, (mats, cams, out), words, work, q, alpha_cutout=alpha_cutout, cull=cull, graphs=graph_shadows(ctx), bake=bake
    )
    for _ in range(SEGMENT):
      self._round(ctx, frame, tracer, k, structs, chunk, words, reals, q, work, alpha_cutout=alpha_cutout, cull=cull, bake=bake)
    if finish is not None:
      finish()
    wp.launch(transport.advance_block, dim=1, inputs=[self.error, 0], outputs=[work.ctl], device=dev)

  def _round(  # noqa: PLR0913 (one round's kernels and their structs)
    self,
    ctx: FrameContext,
    frame: Frame,
    tracer: object,
    k: transport.TransportKernels,
    structs: Structs,
    chunk: WavefrontChunk,
    words: wp.array,
    reals: wp.array,
    q: int,
    work: transport.TransportWork,
    *,
    alpha_cutout: bool,
    cull: bool,
    bake: bool,
  ) -> None:
    """One round of the block of `work` (the module doc)."""
    geo, mats, lit, cams, env, out = structs
    dev = self.device
    wp.launch(k.prep, dim=q, inputs=[words, reals, work], device=dev)
    tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, work.cb, max_count=q)  # type: ignore[attr-defined]
    wp.launch(k.event, dim=q, inputs=[geo, mats, lit, env, words, reals, work], device=dev)
    wp.launch(k.emit, dim=q, inputs=[geo, mats, lit, cams, env, chunk, words, reals, work], outputs=[out], device=dev)
    tracer.trace_ordered_batch(  # type: ignore[attr-defined]
      ctx,
      frame,
      (mats, lit, cams, out),
      words,
      work,
      q,
      alpha_cutout=alpha_cutout,
      cull=cull,
      graphs=graph_shadows(ctx),
      bake=bake,
    )
    wp.launch(k.next, dim=q, inputs=[geo, mats, lit, cams, env, chunk, words, reals, work], outputs=[out], device=dev)
    assert self.compaction is not None
    self.compaction(words, reals, work.ctl)

  def _raise(self, err: np.ndarray, dist: float) -> None:
    """Raises the failure of the error record `err` (`medium.report`) as `TransportError`."""
    code = int(err[medium.ERROR_CODE])
    detail = f"{int(err[medium.ERROR_COUNT])} events"
    if code == medium.ERROR_PENDING_DEPTH:
      shells, _depth, width, _registers, groups = self._key if self._key is not None else (0, 0, 0, None, 0)
      need = transport.lane_bytes(shells, int(err[medium.ERROR_COUNT]), max(width, 1)) + 12 * groups
      detail = (
        f"{int(err[medium.ERROR_COUNT])} pending parents, {need} bytes a lane beyond the "
        f"{BUDGET_BYTES - OVERHEAD_BYTES} bytes of the transport budget"
      )
    repeated, self.reported = self.reported, True
    raise TransportError(err, dist, detail, repeated=repeated)
