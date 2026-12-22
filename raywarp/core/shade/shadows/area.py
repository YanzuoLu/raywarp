"""Soft area-light shadows by a pass after the render (`shadows.area_rays` > 0; off by default).

The render shades every area light with its own shadow rays (`lights.evaluators`: one to its
centre by default): a large light close to a blocker casts a hard, magnified umbra. This pass
softens those shadows without any code in the render kernels: their modules are those of the
setting off, the render only writes two more outputs (`RenderSettings.written_outputs`: position,
normal) and its HDR image goes through the deferred display.

Per pixel of the first hit (`make_pixel`):
- the camera ray to the recorded point is traced again and its surface shaded as the render shades
  it (`evaluate.make_eval_surface`, `material.lobes_of`, the light loop's evaluators
  `lighting.make_evaluators`): L, each light's unshadowed radiance towards the camera (every
  lobe and layer: diffuse, specular, coat, fuzz), and the rays' origin (`Surface.origin`);
- for each area light that the render shades exactly and traces there (its light grid cell and
  `lighting.max_exact`: `lighting.make_exact_test`; within `shadows.max_casters`: the strongest
  casters, `shadows/budget.py`), casts shadows, subtends an angular radius of at least MIN_ANGLE and
  brings at least 1 / `shadows.max_casters` of these lights' radiance there (the others keep the
  render's term; the correction fades in up to twice that angle and that share, so that no seam
  marks where a light starts to count; a pixel where no light counts traces nothing):
  - the render's own term, L times its visibility (`hard`): the same shadow rays as the render's,
    from the frame's seed (`seeds.shading_seed`);
  - `area_rays` shadow rays to points of the light, uniform in solid angle (rects; area-uniform
    for disks and tubes, `area.sample_rect` / `sample_curved`), each weighted by its
    cosine at the receiver (`soft`: the cosine-weighted visible fraction). The points are
    interleaved (Keller & Heidrich 2001): the pixels of a TILE x TILE block take consecutive runs
    of the render's shadow sequence (`area.sequence_point`, `sample_index`, scrambled per world
    and light), so every TILE x TILE window of the filter holds the whole stratified set of
    TILE^2 x `area_rays` points.
  A light the render approximates (capped out to its remainder, outside its cell, an untraced
  caster scaled by the budget) is left as the render shaded it: the pass would remove a term the
  render never added (dark, hue-shifted patches where the HDR clamps at 0) or add the light twice
  (bright streaks).

In a frame the transport renders (media, or graphs it continues: `dispatch.needs_transport`) the
same selection, pairs and rays run at each camera sample's first surface event, inside the
transport (`wf_secondary.make_area_items`, `transport.TransportArea`): each light's term is that
event's share of the path (refracted, behind a medium, a graph's leaf) and its rays start in the
media around the point, through the transport's ordered shadow walk; the pass only reads the sums
(nothing is traced again). The light scattered inside media is not softened.

Then `apply_kernel`, per camera: where a pixel's 5 x 5 window holds a partly visible light
(`noisy`), its soft sum is its unshadowed sum times the window's visible ratio (sum of soft over
sum of unshadowed over the window's pixels on the same surface: normals within FILTER_COS,
offsets within FILTER_SLOPE of its tangent plane), and the HDR radiance gains soft - hard. The
visibility is filtered, not the radiance: textures and highlights stay sharp.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Final, final

import warp as wp

from raywarp.core.kernels.abi.output_layout import OUT_HDR, OUT_HDR_SQRT, OUT_NORMAL
from raywarp.core.kernels.abi.structs import Cameras, OutputArrays, skipped, vec3hs, vec3s
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.display import sqrt16, store_hdr
from raywarp.core.pipeline.platform.device import launch_bands
from raywarp.core.shade.lights import area, punctual
from raywarp.core.trace.rays import seeds

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

# Smallest angular radius [rad] of a light (its extent over its distance) the pass softens: the
# penumbra of a blocker at height h above the receiver is about 2 x angle x h wide, so below
# 0.05 rad it is under a tenth of the blocker's height, as hard as the centre ray's.
MIN_ANGLE: Final = 0.05
# The filter: a (2 FILTER_RADIUS + 1)^2 neighbourhood; a neighbour counts where its normal is
# within acos(FILTER_COS) of the pixel's and its offset within FILTER_SLOPE (tangent of the angle)
# of the pixel's tangent plane: the same surface, never across a silhouette or crease.
FILTER_RADIUS: Final = 2
FILTER_COS: Final = 0.9
FILTER_SLOPE: Final = 0.1
# The interleaving's block side (`sample_index`): the filter's window, so that every window holds
# each pixel class once.
TILE: Final = 2 * FILTER_RADIUS + 1
# A pixel's state (`AreaLaunch.state`): no light the pass softens (NONE), each such light fully
# visible or fully hidden from its rays (EXACT), one partly visible (PARTIAL), one none of whose
# rays left above the horizon (UNKNOWN: no estimate, its neighbours' is taken). The filter runs
# at every pixel whose window holds a PARTIAL or UNKNOWN pixel: its EXACT pixels hold too few
# points for that to be exact there.
NONE: Final = 0
EXACT: Final = 1
PARTIAL: Final = 2
UNKNOWN: Final = 3
# The random stream of the lights' shifts (`light_pattern`).
_SHIFT_STREAM: Final = 0xA5EA
# The camera ray traced again ends this far past the recorded point (relative: the point's float
# rounding), so that it finds the render's surface.
_REACH: Final = 1.0 + 2.0**-10
# The render's shading stream of a pixel's one sample (`seeds.pixel_stream(0)`: aa.spp 1).
_STREAM: Final = seeds.PIXEL_KEY
# Fewest pixels per CPU band of the pass' launches (`device.launch_bands`; one launch on a GPU).
BAND: Final = 1024
# The largest shadow budget (`shadows.max_casters`' bound): the render's traced casters
# (`keep_strongest`).
MAX_CASTERS: Final = 16
_Strongest = wp.types.vector(length=MAX_CASTERS, dtype=float)


@wp.func
def keep_strongest(
  # In:
  top: _Strongest,
  k: int,
  y: float,
) -> _Strongest:
  """`top`'s first `k` entries (descending luminances) with `y` inserted (the k strongest)."""
  if y <= top[k - 1]:
    return top
  j = k - 1
  while j > 0 and top[j - 1] < y:
    top[j] = top[j - 1]
    j -= 1
  top[j] = y
  return top


@wp.struct
class AreaLaunch:
  """The pass' launch: its per-pixel sums and how many rays per light.

  Attributes:
    soft: (nworld, npix) the soft sum of the pixel's lights, L x fade x the cosine-weighted
      visible fraction, as the float16 of its square root (`display.sqrt16`: any light unit's
      radiance in range).
    hard: (nworld, npix) the hard sum, L x fade x the centre ray's visibility (square root,
      float16).
    unshadowed: (nworld, npix) the sum of L x fade (square root, float16): the filter's
      denominator.
    state: (nworld, npix) the pixel's state (NONE, EXACT, PARTIAL, UNKNOWN).
    seed: (1,) the frame's render seed (the render's shadow rays: `seeds.shading_seed`).
    rays: shadow rays per light and pixel (`shadows.area_rays`).
    casters: at most this many lights per pixel (`shadows.max_casters`; 0: every light): those
      bringing at least 1 / casters of the softened lights' radiance.
    npix: pixels per world, every camera's (`make_pixel`'s launch: nworld x npix units).
  """

  soft: wp.array2d[wp.vec3h]
  hard: wp.array2d[wp.vec3h]
  unshadowed: wp.array2d[wp.vec3h]
  state: wp.array2d[wp.uint8]
  seed: wp.array1d[wp.int32]
  rays: int
  casters: int
  npix: int


@wp.func
def camera_of(
  # Model:
  cams: Cameras,
  # In:
  adr: int,
) -> wp.vec3i:
  """(camera, column, row) of pixel `adr` (its index in the output buffers, `Lens.adr`)."""
  cam = int(0)
  for c in range(1, cams.lens.shape[0]):
    if cams.lens[c].adr <= adr:
      cam = c
  i = adr - cams.lens[cam].adr
  w = cams.camera_res[cam][0]
  y = i // w
  return wp.vec3i(cam, i - y * w, y)


@wp.func
def sample_index(
  # In:
  pixel: wp.vec3i,
  rays: int,
) -> int:
  """The index in the light's shadow sequence of the first point of `pixel` (`camera_of`): its class
  in its camera image's TILE x TILE blocks times the rays per pixel (`TILE`)."""
  return ((pixel[2] % wp.static(TILE)) * wp.static(TILE) + pixel[1] % wp.static(TILE)) * rays


@wp.func
def light_pattern(
  # In:
  worldid: int,
  li: int,
) -> wp.vec3i:
  """Light `li`'s shadow pattern in world `worldid` (`area.pattern_point`: the sequence from its
  start under a random digital shift, the same for every pixel and frame)."""
  state = wp.rand_init(wp.static(_SHIFT_STREAM) + worldid, li)
  return wp.vec3i(0, wp.randi(state), wp.randi(state))


@wp.func
def softness(
  # In:
  light: punctual.Light,
  origin: wp.vec3,
) -> float:
  """How much the pass softens `light` seen from `origin` (0: not at all): an active,
  shadow-casting area light (IES area lights included) faded in from MIN_ANGLE to twice it of
  angular radius (its radius: a rect's half diagonal, a disk's, sphere's or tube's half length),
  so that no seam marks where a light starts to count."""
  if not light.active or not light.cast_shadow or light.shape == wp.static(area.SHAPE_NONE):
    return 0.0
  size = wp.max(light.radius, 1.0e-4)
  if light.shape == wp.static(area.SHAPE_RECT):
    size = wp.length(light.half)
  elif light.shape == wp.static(area.SHAPE_TUBE):
    size = wp.max(light.half[0], light.radius)
  dist = wp.length(light.pos - origin)
  return wp.clamp(size / wp.max(wp.static(MIN_ANGLE) * dist, 1.0e-30) - 1.0, 0.0, 1.0)


@wp.func
def light_point(
  # In:
  a: area.AreaLight,
  rect: area.SphericalRect,
  origin: wp.vec3,
  u: wp.vec2,
) -> wp.vec3:
  """Point `u` of the light seen from `origin` (a rect through its set-up `rect`)."""
  if a.shape == wp.static(area.SHAPE_RECT):
    return area.sample_rect(rect, u)
  return area.sample_curved(a, origin, u)


@wp.func
def render_seed(
  # Model:
  cams: Cameras,
  # In:
  launch: AreaLaunch,
  worldid: int,
  pixel: wp.vec3i,
) -> int:
  """The render's shading seed of `pixel` (`camera_of`) in world `worldid`: its shadow rays'
  (`seeds.shading_seed`, from the frame's seed `AreaLaunch.seed`)."""
  return seeds.shading_seed(launch.seed[0], worldid, cams.lens[pixel[0]].adr, pixel[1], pixel[2], cams.camera_res[pixel[0]][0])


@wp.func
def read_normal(
  # In:
  out: OutputArrays,
  worldid: int,
  adr: int,
) -> wp.vec3:
  """The pixel's normal output (zero on a miss)."""
  if out_half(out.half, wp.static(OUT_NORMAL)):
    return wp.vec3(vec3hs(out, out.table.normal16)[worldid, adr])
  return vec3s(out, out.table.normal)[worldid, adr]


@wp.func
def write_sums(
  # Out:
  launch: AreaLaunch,
  # In:
  worldid: int,
  adr: int,
  soft: wp.vec3,
  hard: wp.vec3,
  total: wp.vec3,
  state: int,
):
  """Stores pixel `adr`'s sums (square roots, float16) and state."""
  launch.soft[worldid, adr] = sqrt16(soft)
  launch.hard[worldid, adr] = sqrt16(hard)
  launch.unshadowed[worldid, adr] = sqrt16(total)
  launch.state[worldid, adr] = wp.uint8(state)


@wp.func
def state_of(
  # In:
  state: int,
  weight: float,
  vs: wp.vec3,
) -> int:
  """A pixel's state (`NONE` ...) with one more light of cosine weight `weight` and soft RGB
  visibility `vs`."""
  if weight == 0.0:
    return wp.static(UNKNOWN)
  lo = wp.min(vs[0], wp.min(vs[1], vs[2]))
  hi = wp.max(vs[0], wp.max(vs[1], vs[2]))
  if (vs[0] > 0.0 and vs[0] < 1.0) or (vs[1] > 0.0 and vs[1] < 1.0) or (vs[2] > 0.0 and vs[2] < 1.0) or lo < hi:
    return wp.max(state, wp.static(PARTIAL))
  return wp.max(state, wp.static(EXACT))


@wp.func
def item_terms(
  # In:
  c_fade: wp.vec3,
  wsum: float,
  v_rgb: wp.vec3,
  v_hard: wp.vec3,
) -> tuple[wp.vec3, wp.vec3]:
  """(soft, hard) terms of one softened light at a pixel: `c_fade` (its unshadowed radiance times
  its fade) times its area rays' cosine-weighted RGB visibility `v_rgb` (of cosine sum `wsum`; the
  hard term where none of them left above the horizon) and times its centre rays' `v_hard`."""
  seen = wp.cw_mul(c_fade, v_hard)
  return wp.where(wsum > 0.0, wp.cw_mul(c_fade, v_rgb), seen), seen


@wp.func
def unsqrt(
  # In:
  s: wp.vec3h,
) -> wp.vec3:
  """The sum a pixel stores as the float16 of its square root (`AreaLaunch.soft`, `hard`)."""
  v = wp.vec3(s)
  return wp.cw_mul(v, v)


@wp.func
def read_hdr(
  # In:
  out: OutputArrays,
  worldid: int,
  adr: int,
) -> wp.vec3:
  """The pixel's HDR radiance as the word stores it (float32, float16 or float16 sqrt)."""
  if out_on(out.bits, wp.static(OUT_HDR_SQRT)):
    s = wp.vec3(vec3hs(out, out.table.hdr16)[worldid, adr])
    return wp.cw_mul(s, s)
  if out_half(out.half, wp.static(OUT_HDR)):
    return wp.vec3(vec3hs(out, out.table.hdr16)[worldid, adr])
  return vec3s(out, out.table.hdr)[worldid, adr]


@wp.func
def noisy(
  # In:
  launch: AreaLaunch,
  worldid: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
) -> bool:
  """Whether pixel (x, y)'s filter window holds a PARTIAL or UNKNOWN pixel (its estimate is then
  the window's)."""
  for j in range(-wp.static(FILTER_RADIUS), wp.static(FILTER_RADIUS) + 1):
    for i in range(-wp.static(FILTER_RADIUS), wp.static(FILTER_RADIUS) + 1):
      xx = x + i
      yy = y + j
      if xx >= 0 and xx < width and yy >= 0 and yy < height:
        if int(launch.state[worldid, cam_adr + yy * width + xx]) >= wp.static(PARTIAL):
          return True
  return False


@wp.func
def visible_ratio(
  # In:
  out: OutputArrays,
  launch: AreaLaunch,
  worldid: int,
  cam_adr: int,
  x: int,
  y: int,
  width: int,
  height: int,
) -> tuple[wp.vec3, bool]:
  """Per-channel RGB visible share of the softened lights over pixel (x, y)'s window (preserving
  tinted glass penumbra colors): the sum of soft RGB over unshadowed RGB across window pixels on
  the same surface with an estimate (EXACT or PARTIAL); `(vec3(0), False)` without any."""
  adr = cam_adr + y * width + x
  n = wp.normalize(read_normal(out, worldid, adr))
  positions = vec3s(out, out.table.position)
  p = positions[worldid, adr]
  # Estimate local world-space pixel spacing from immediate 4-neighbors so distant coplanar
  # surfaces cannot pass the plane-slope test across depth discontinuities.
  px_step = float(1.0e30)
  if x > 0:
    px_step = wp.min(px_step, wp.length(positions[worldid, adr - 1] - p))
  if x + 1 < width:
    px_step = wp.min(px_step, wp.length(positions[worldid, adr + 1] - p))
  if y > 0:
    px_step = wp.min(px_step, wp.length(positions[worldid, adr - width] - p))
  if y + 1 < height:
    px_step = wp.min(px_step, wp.length(positions[worldid, adr + width] - p))
  max_dist = wp.max(px_step, 1.0e-4) * wp.static(float(FILTER_RADIUS) * 5.0)
  seen = wp.vec3(0.0)
  total = wp.vec3(0.0)
  for j in range(-wp.static(FILTER_RADIUS), wp.static(FILTER_RADIUS) + 1):
    for i in range(-wp.static(FILTER_RADIUS), wp.static(FILTER_RADIUS) + 1):
      xx = x + i
      yy = y + j
      if xx >= 0 and xx < width and yy >= 0 and yy < height:
        b = cam_adr + yy * width + xx
        state = int(launch.state[worldid, b])
        if state == wp.static(EXACT) or state == wp.static(PARTIAL):
          nb = read_normal(out, worldid, b)
          offset = positions[worldid, b] - p
          off_len = wp.length(offset)
          same = wp.dot(nb, n) >= wp.static(FILTER_COS) * wp.length(nb)
          if same and off_len <= max_dist and wp.abs(wp.dot(offset, n)) <= wp.static(FILTER_SLOPE) * off_len:
            seen += unsqrt(launch.soft[worldid, b])
            total += unsqrt(launch.unshadowed[worldid, b])
  if total[0] <= 0.0 and total[1] <= 0.0 and total[2] <= 0.0:
    return wp.vec3(0.0), False
  ratio = wp.vec3(
    wp.where(total[0] > 0.0, seen[0] / wp.max(total[0], 1.0e-30), 0.0),
    wp.where(total[1] > 0.0, seen[1] / wp.max(total[1], 1.0e-30), 0.0),
    wp.where(total[2] > 0.0, seen[2] / wp.max(total[2], 1.0e-30), 0.0),
  )
  return ratio, True


@wp.kernel(module="unique", enable_backward=False)
def apply_kernel(
  # In:
  launch: AreaLaunch,
  cam_adr: int,
  width: int,
  height: int,
  first: int,
  # Out:
  out: OutputArrays,
):
  """Pixel `first` + j of the camera at `cam_adr` (width x height) of world w: its HDR radiance
  gains soft - hard, the soft sum its unshadowed sum times the window's per-channel visible ratio
  where its window is noisy (the module doc)."""
  w, j = wp.tid()
  i = first + j
  adr = cam_adr + i
  if skipped(out, w) or int(launch.state[w, adr]) == wp.static(NONE):
    return
  y = i // width
  x = i - y * width
  soft = unsqrt(launch.soft[w, adr])
  if noisy(launch, w, cam_adr, x, y, width, height):
    ratio, valid = visible_ratio(out, launch, w, cam_adr, x, y, width, height)
    if valid:
      soft = wp.cw_mul(unsqrt(launch.unshadowed[w, adr]), ratio)
  delta = soft - unsqrt(launch.hard[w, adr])
  if wp.length_sq(delta) == 0.0:
    return
  store_hdr(out, w, adr, wp.max(read_hdr(out, w, adr) + delta, wp.vec3(0.0)))


# trace(launch): the pass' tracing launch on a renderer's trace backend
# (`TraceBackend.area_shadows`).
type Trace = Callable[[AreaLaunch], None]


@final
class AreaShadows:
  """The pass of a Renderer (built while `shadows.area_rays` > 0): its per-pixel sums and the
  frame's launches (the module doc)."""

  def __init__(self, device: wp.Device, nworld: int, sizes: Sequence[tuple[int, int]], adr: Sequence[int]) -> None:
    """The sums of `nworld` worlds of cameras of `sizes` ((W, H) each) at buffer addresses
    `adr`."""
    self.device, self.nworld = device, nworld
    self.cameras = list(zip(adr, sizes, strict=True))
    npix = sum(w * h for w, h in sizes)
    self.launch = AreaLaunch()
    self.launch.soft = wp.zeros((nworld, npix), dtype=wp.vec3h, device=device)
    self.launch.hard = wp.zeros((nworld, npix), dtype=wp.vec3h, device=device)
    self.launch.unshadowed = wp.zeros((nworld, npix), dtype=wp.vec3h, device=device)
    self.launch.state = wp.zeros((nworld, npix), dtype=wp.uint8, device=device)
    self.launch.seed = wp.zeros(1, dtype=wp.int32, device=device)
    self.launch.npix = npix

  def run(self, rays: int, casters: int, trace_pass: Trace, out: OutputArrays, seed: wp.array[wp.int32, [1]]) -> None:
    """The frame's pass over the outputs `out` (the render's, of render seed `seed`): `rays` per
    light and pixel for at most `casters` lights (0: every one) traced by `trace_pass`, then each
    camera's filter and HDR update."""
    self.launch.seed = seed
    self.launch.rays = rays
    self.launch.casters = casters
    trace_pass(self.launch)
    module = apply_kernel.module
    for cam_adr, (width, height) in self.cameras:

      def band(a: int, b: int, cam_adr: int = cam_adr, width: int = width, height: int = height) -> None:
        """Pixels [a, b) of the camera at `cam_adr`."""
        inputs = [self.launch, cam_adr, width, height, a]
        wp.launch(apply_kernel, dim=(self.nworld, b - a), inputs=inputs, outputs=[out], device=self.device)

      launch_bands(module, device=self.device, n=width * height, launch=band, min_band=BAND)
