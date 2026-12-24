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
A failure the kernels report (a path or tree past its execution guard, a tree deeper than one
lane holds) is latched on the device with the submission it came in (each transport frame counts
one, `transport.count_frame`): the first stays until the runner is dropped, so a later frame
cannot cover it. Eagerly and at the cut's pass boundaries the host raises it at once
(`TransportError`); every frame ends with one asynchronous copy of its code word to a page-locked
word (`end_frame`) that `poll` reads before the next submission, waiting for the stream that
produced it only when the word holds a failure.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Final

import numpy as np
import warp as wp

from raywarp.core.kernels import medium, path_camera, path_rng, path_tables, path_wavefront, path_world, transport
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.wf_common import (
  THIN_ALPHA_CUTOUT,
  THIN_BAKE_MASK,
  THIN_CULL,
  BudgetQueue,
  ClosestBatch,
  ShadowBatch,
  VisBuffer,
  WavefrontChunk,
  WavefrontGeo,
)
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.pipeline.upload.media import SceneMedia, vacuum_media
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.trace.optix import graph
from raywarp.core.trace.optix.dispatch import graph_shadows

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
  medium.ERROR_ENTRY_IDENTITY: "entry_identity",
}
_FAILURES: Final = {
  medium.ERROR_PATH_EVENTS: "a path crossed more medium boundaries than its execution guard",
  medium.ERROR_TREE_EVENTS: "a branching tree made more continuation events than its execution guard",
  medium.ERROR_SHADOW_EVENTS: "a shadow ray crossed more medium boundaries than its execution guard",
  medium.ERROR_PENDING_DEPTH: "a branching tree needed more pending parents than one transport lane holds",
  medium.ERROR_ENTRY_IDENTITY: "a medium entrance is not a valid shell and instance pair",
}


def _guards(ctx: FrameContext) -> tuple[int, int]:
  """The execution guards of the frame: a bent path's boundary events max(4096, 8 (H + L + 1)),
  a tree's continuation events max(65536, 16 (H + L + 1)), H the scene's shell crossings a
  straight ray can make, L `max_layers`."""
  media = ctx.scene.media
  h = 0 if media is None else media.shells.crossings
  n = h + ctx.params.max_layers + 1
  return max(4096, 8 * n), max(65536, 16 * n)


def _bounce_limits(ctx: FrameContext) -> transport.BounceLimits:
  settings = ctx.settings.transparency
  limits = transport.BounceLimits()
  limits.total = -1 if settings.max_bounces is None else settings.max_bounces
  limits.glossy = -1 if settings.glossy_bounces is None else settings.glossy_bounces
  limits.transmission = -1 if settings.transmission_bounces is None else settings.transmission_bounces
  limits.volume = -1 if settings.volume_bounces is None else settings.volume_bounces
  return limits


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
  """A transport frame's first failure (`medium.report`): the submission it came in, its name and
  the record's world, pixel (the flat index in the world's output images, cameras in order), sample
  (within the pixel), leaf, shell, count, queue lane and remaining distance."""

  def __init__(self, record: np.ndarray, remaining: float, detail: str, *, repeated: bool = False) -> None:
    """The failure of error record `record` (`medium.ERROR_*` words), its ray's `remaining`
    distance and the `detail` of its count; `repeated`: raised before."""
    code = int(record[medium.ERROR_CODE])
    self.repeated = repeated
    self.sequence = int(record[medium.ERROR_SEQUENCE])
    self.name = _NAMES.get(code, f"failure_{code}")
    self.world = int(record[medium.ERROR_WORLD])
    self.pixel = int(record[medium.ERROR_PIXEL])
    self.sample = int(record[medium.ERROR_SAMPLE])
    self.leaf = int(record[medium.ERROR_LEAF])
    self.shell = int(record[medium.ERROR_SHELL])
    self.count = int(record[medium.ERROR_COUNT])
    self.lane = int(record[medium.ERROR_LANE])
    self.remaining = remaining
    super().__init__(
      f"{_FAILURES.get(code, self.name)} (submission {self.sequence}, {self.name}): world {self.world}, "
      f"pixel {self.pixel}, sample {self.sample}, leaf {self.leaf}, shell {self.shell}, {detail}, lane {self.lane}, "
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
    self._key: tuple[int, int, int, int | None] | None = None
    self.work = transport.TransportWork()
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
    self._path = path_wavefront.Batch()
    self._path_material_empty = wp.empty(0, dtype=wp.int32, device=device)
    self._path_multiscatter_empty = wp.empty(0, dtype=wp.uint8, device=device)
    self._path_light_empty = wp.empty((0, 0), dtype=wp.int32, device=device)
    self._path_shape: tuple[int, int, int] | None = None
    self._path_filter: tuple[str, float] | None = None
    self._path_part_shape: tuple[int, int, int, int] | None = None
    self.path_stats: wp.array | None = None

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
    self._area_key = None
    self._area_buffers = []
    self._path = path_wavefront.Batch()
    self._path_shape = None
    self._path_filter = None
    self._path_part_shape = None
    self.path_stats = None

  def _ensure(self, shells: int, depth: int, width: int, registers: int | None) -> int:
    """The pool and the buffers of the ladder of block shapes from `fit_pool(..., depth, width)`
    (`transport.ladder`; `registers`: the material graphs', a lane a scratch lane of theirs, None
    without graphs), all sized for its first (widest) shape: its lanes."""
    key = (shells, depth, width, registers)
    if self._key == key:
      return self.shapes[0].lanes
    dev = self.device
    if self._key is not None:
      self._drain()
    overhead = OVERHEAD_BYTES
    while True:
      if depth == 0:
        shapes = [transport.fit_pool(BUDGET_BYTES, overhead, shells, 0, width, graph_registers=registers)]
      else:
        shapes = transport.ladder(BUDGET_BYTES, overhead, shells, depth, width, graph_registers=registers)
      need = overhead_bytes(shapes[0].lanes, dev)
      if need <= overhead:
        break
      overhead = need
    pool = (BUDGET_BYTES - overhead) // 4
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
    """Before a transport frame's first chunk: its submission is counted on the device, and the
    soft area shadows its chunks sum planned (`area`; None: none)."""
    wp.launch(transport.count_frame, dim=1, outputs=[self.error], device=self.device)
    self._area_plan = area

  def area_launch(self, launch: AreaLaunch) -> None:
    """Writes the pass' `launch` from the soft area shadows the frame's chunks summed
    (`transport.area_compose`): each pixel's sums and state, once."""
    soft, hard, total, state = self._area_buffers[4:]
    wp.launch(
      transport.area_compose, dim=soft.shape, inputs=[soft, hard, total, state], outputs=[launch], device=self.device
    )

  def end_frame(self) -> None:
    """After the frame's last chunk, outside its loops: one asynchronous copy of the record's code
    word to the published word (`poll`; the host never clears it)."""
    dev = self.device
    self._stream = wp.get_stream(dev) if dev.is_cuda else None
    wp.copy(self.published, self.error, count=1)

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
    limits = _bounce_limits(ctx)
    wp.launch(transport.begin_chunk, dim=1, inputs=[n_samples], outputs=[work.ctl], device=self.device)

    def body() -> None:
      self._pass(ctx, frame, tracer, chunk, seed, vis, structs, q, limits)

    self._run(body)

  def begin_path(self, ctx: FrameContext) -> None:
    self.begin_frame()
    opts = ctx.settings.path
    filter_key = (opts.pixel_filter_type, opts.filter_width)
    if self._path_filter != filter_key:
      self._path_filter = filter_key
      table = wp.array(path_camera.filter_table(*filter_key), dtype=wp.float32, device=self.device)
    else:
      table = self._path.opts.filter_table
    values = path_wavefront.Options()
    for field in path_wavefront.Options.vars:
      if field not in {"filter_table", "closure_tables", "material_kind", "multiscatter", "world_distribution",
                       "light_visibility", "sampler"}:
        setattr(values, field, getattr(opts, field))
    values.filter_table = table
    values.sampler = path_rng.configuration(opts.sampling_pattern, opts.samples, str(self.device))
    values.closure_tables = path_tables.device_tables(str(self.device))
    values.material_kind = ctx.scene.tables.get("material.surface_kind", self._path_material_empty)
    values.multiscatter = ctx.scene.tables.get("material.specular_multiscatter", self._path_multiscatter_empty)
    values.world_distribution = ctx.scene.path_world if ctx.scene.path_world is not None else path_world.Distribution()
    values.light_visibility = ctx.scene.tables.get("light.ray_visibility", self._path_light_empty)
    self._path.opts = values
    if opts.statistics:
      n = opts.max_bounces + opts.transparent_max_bounces + 4
      if self.path_stats is None or len(self.path_stats) != n:
        self.path_stats = wp.zeros(n, dtype=wp.int64, device=self.device)
      else:
        self.path_stats.zero_()
    else:
      self.path_stats = None

  def render_path(
    self, ctx: FrameContext, frame: Frame, tracer: object, chunk: WavefrontChunk, structs: Structs, pixels: int,
  ) -> None:
    """Shade a chunk in bounded spatial batches and reduce once to the output views."""
    q = self._prepare(ctx, frame, path=True)
    dev = self.device
    words, compact = self.words, self.compaction
    assert words is not None and compact is not None
    work = self.work
    batch = self._path
    opts = ctx.settings.path
    capacity = min(8, opts.samples)
    shape = (q, pixels, pixels * capacity)
    if self._path_shape is None or any(a > b for a, b in zip(shape, self._path_shape, strict=True)):
      if self._path_shape is not None:
        shape = tuple(max(a, b) for a, b in zip(shape, self._path_shape, strict=True))
      lanes, plan_pixels, samples = shape
      batch.pending = wp.empty(lanes, dtype=path_wavefront.Continuation, device=dev)
      batch.roots = wp.empty(lanes, dtype=path_wavefront.Sample, device=dev)
      batch.results = wp.empty(samples, dtype=path_wavefront.Sample, device=dev)
      batch.sum = wp.empty(plan_pixels, dtype=path_wavefront.Sample, device=dev)
      batch.round_index = wp.zeros(1, dtype=wp.int32, device=dev)
      self._path_shape = shape
    if opts.light_passes:
      part_shape = (batch.roots.shape[0], batch.results.shape[0], ctx.nworld, ctx.nray)
      if self._path_part_shape != part_shape:
        batch.lane_parts = wp.empty(part_shape[0], dtype=path_wavefront.PathParts, device=dev)
        batch.result_parts = wp.empty(part_shape[1], dtype=path_wavefront.LightPasses, device=dev)
        batch.film_parts = wp.empty(part_shape[2:], dtype=path_wavefront.LightPasses, device=dev)
        self._path_part_shape = part_shape
    elif self._path_part_shape is not None:
      batch.lane_parts = wp.empty(0, dtype=path_wavefront.PathParts, device=dev)
      batch.result_parts = wp.empty(0, dtype=path_wavefront.LightPasses, device=dev)
      batch.film_parts = wp.empty((0, 0), dtype=path_wavefront.LightPasses, device=dev)
      self._path_part_shape = None
    batch.stats = self.path_stats if self.path_stats is not None else wp.empty(0, dtype=wp.int64, device=dev)
    # A deferred graph segment must keep this chunk's buffer descriptors and sample range.
    batch = path_wavefront.Batch()
    for field in path_wavefront.Batch.vars:
      setattr(batch, field, getattr(self._path, field))
    reals = words.view(wp.float32)
    geo, mats, lit, cams, env, out = structs
    k = path_wavefront.make_kernels()
    reads_occlusion = mats.graph_occlusion.shape[0] > 0

    def step(first: int, count: int) -> None:
      wp.launch(transport.advance_block, dim=1, inputs=[self.error, 1], outputs=[work.ctl], device=dev)
      wp.launch(k.init, dim=q, inputs=[cams, chunk, out, words, reals, work, batch, first, count], device=dev)
      if work.media.shells.count > 0:
        tracer.trace_camera_stacks(ctx, frame, (mats, cams, out), words, work, q,
                                   alpha_cutout=False, cull=False, graphs=graph_shadows(ctx), path=True)
      for _ in range(SEGMENT):
        wp.launch(k.prep, dim=q, inputs=[words, reals, work, batch], device=dev)
        tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, work.cb, max_count=q)
        if reads_occlusion:
          tracer.trace_path_occlusion(ctx, frame, (mats, cams, out), words, work, q, batch.opts.sampler)
        wp.launch(k.shade, dim=q, inputs=[geo, mats, lit, cams, env, out, words, reals, work, batch], device=dev)
        if ctx.settings.shadows.enabled:
          tracer.trace_path_shadow(ctx, frame, (mats, lit, cams, out), words, work, q, opts.transparent_max_bounces)
        wp.launch(k.next, dim=q, inputs=[words, reals, work, batch], device=dev)
        compact(words, reals, work.ctl)
      wp.launch(transport.advance_block, dim=1, inputs=[self.error, 0], outputs=[work.ctl], device=dev)

    for first in range(0, opts.samples, capacity):
      count = min(capacity, opts.samples - first)
      wp.launch(transport.begin_chunk, dim=1, inputs=[pixels * count], outputs=[work.ctl], device=dev)
      self._run(partial(step, first, count))
      wp.launch(k.reduce, dim=pixels, inputs=[cams, env, chunk, batch, first, count, opts.samples], outputs=[out], device=dev)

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

  def _prepare(self, ctx: FrameContext, frame: Frame, *, path: bool = False) -> int:
    """The pool and buffers for the frame's media, graphs and shadows (`_ensure`) and the media
    view of its tables and guards; returns the lanes of the widest block."""
    media = ctx.scene.media
    if media is None:
      if self._vacuum is None:
        self._vacuum = vacuum_media(self.device)
      media = self._vacuum
    shells = media.shells.count
    width = int(ctx.settings.shadows.enabled) if path else (transport.SHADOW_WINDOW if ctx.effective.shadows else 0)
    graphs = ctx.scene.graph
    depth = 0 if path else transport.BRANCH_DEPTH
    q = self._ensure(shells, depth, width, None if graphs is None else max(graphs.registers, 1))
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
    seed: wp.array,
    vis: VisBuffer,
    structs: Structs,
    q: int,
    limits: transport.BounceLimits,
  ) -> None:
    """One pass of the chunk loop (the module doc): the block step, a starting block's roots and
    camera stacks, `SEGMENT` rounds, the loop's end decided."""
    geo, mats, _lit, cams, _env, out = structs
    dev = self.device
    work = self.work
    words = self.words
    assert words is not None
    reals = words.view(wp.float32)
    alpha_cutout = bool(chunk.trace_flags & THIN_ALPHA_CUTOUT)
    cull = bool(chunk.trace_flags & THIN_CULL)
    k = transport.make_advance_transport()
    wp.launch(transport.advance_block, dim=1, inputs=[self.error, 1], outputs=[work.ctl], device=dev)
    wp.launch(k.init, dim=q, inputs=[geo, mats, cams, seed, chunk, vis, words, reals, work], outputs=[out], device=dev)
    tracer.trace_camera_stacks(  # type: ignore[attr-defined]
      ctx, frame, (mats, cams, out), words, work, q, alpha_cutout=alpha_cutout, cull=cull, graphs=graph_shadows(ctx)
    )
    for _ in range(SEGMENT):
      self._round(ctx, frame, tracer, k, structs, chunk, words, reals, q, limits, alpha_cutout=alpha_cutout, cull=cull)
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
    limits: transport.BounceLimits,
    *,
    alpha_cutout: bool,
    cull: bool,
  ) -> None:
    """One round of the block (the module doc)."""
    geo, mats, lit, cams, env, out = structs
    dev = self.device
    work = self.work
    wp.launch(k.prep, dim=q, inputs=[words, reals, work], device=dev)
    tracer.trace_closest_batch(ctx, frame, geo, cams, chunk, work.cb, max_count=q)  # type: ignore[attr-defined]
    wp.launch(k.event, dim=q, inputs=[geo, mats, lit, cams, env, chunk, words, reals, work], outputs=[out], device=dev)
    wp.launch(k.emit, dim=q, inputs=[geo, mats, lit, cams, env, chunk, words, reals, work], outputs=[out], device=dev)
    tracer.trace_ordered_batch(  # type: ignore[attr-defined]
      ctx, frame, (mats, lit, cams, out), words, work, q, alpha_cutout=alpha_cutout, cull=cull, graphs=graph_shadows(ctx)
    )
    wp.launch(k.next, dim=q, inputs=[geo, mats, lit, cams, env, chunk, words, reals, work, limits], outputs=[out], device=dev)
    assert self.compaction is not None
    self.compaction(words, reals, work.ctl)

  def _raise(self, err: np.ndarray, dist: float) -> None:
    """Raises the failure of the error record `err` (`medium.report`) as `TransportError`."""
    code = int(err[medium.ERROR_CODE])
    detail = f"{int(err[medium.ERROR_COUNT])} events"
    if code == medium.ERROR_PENDING_DEPTH:
      shells, _depth, width = self._key if self._key is not None else (0, 0, 0)
      need = transport.lane_bytes(shells, int(err[medium.ERROR_COUNT]), max(width, 1))
      detail = (
        f"{int(err[medium.ERROR_COUNT])} pending parents, {need} bytes a lane beyond the "
        f"{BUDGET_BYTES - OVERHEAD_BYTES} bytes of the transport budget"
      )
    elif code == medium.ERROR_ENTRY_IDENTITY:
      detail = f"instance or encoded entry {int(err[medium.ERROR_COUNT])}"
    repeated, self.reported = self.reported, True
    raise TransportError(err, dist, detail, repeated=repeated)
