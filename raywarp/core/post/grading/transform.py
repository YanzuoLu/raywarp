"""The display transform with the grading fused in (`settings.Grading`): exposed scene-linear HDR
-> display-linear [0, 1].

`make_display(graded)` is the one display function of every pass that writes a pixel (the megakernel
bodies, the OptiX downsample, the deferred display pass). Only the deferred display pass grades
(`settings.imaging.deferred`: a look never compiles a render kernel); without the grading it is
exactly `color.display_transform` (no other code, no extra read). Order (Filament's colour grading):
white balance (Bradford), lift / gamma / gain (ASC CDL in LogC), saturation, tone mapper.

Per-world constants: one `Look` row per world (`EnvironmentArrays.look`), prepared every frame by
`Grading.prepare` (one launch of nworld threads) from the settings and the per-world fields
(`PER_WORLD_FIELDS`: white balance, saturation, lift, gamma, gain and the chromatic aberration
strength of the deferred display), so randomising them never recompiles.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Final, Literal, cast, final, overload

import warp as wp

from raywarp.core.kernels.abi.structs import EnvFields, EnvironmentArrays
from raywarp.core.kernels.abi.tables import batched1d
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.post.grading import color
from raywarp.core.post.grading import colorimetry as gc
from raywarp.core.post.grading.look import LOOK_FIELDS, Look
from raywarp.scene.images.colorspace import REC709_Y

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray
  from raywarp.settings import RenderSettings

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# Per-world fields of the look (`PerWorld(env=[...])`): name -> dtype (rows: `defaults`).
PER_WORLD_FIELDS: Final = LOOK_FIELDS

# display(env, worldid, exposed) -> display-linear color (`make_display`).
type Display = Callable[[EnvironmentArrays, int, wp.vec3], wp.vec3]


@wp.func
def grade(
  # In:
  look: Look,
  c: wp.vec3,
) -> wp.vec3:
  """The scene-referred grading of linear `c`: white balance, the ASC CDL in LogC, saturation."""
  c = wp.max(look.balance @ c, wp.vec3(0.0))
  v = gc.linear_to_logc(c)
  v = wp.cw_mul(v, look.slope) + look.offset
  for k in range(3):
    if v[k] > 0.0:
      v[k] = wp.pow(v[k], look.power[k])
  c = gc.logc_to_linear(v)
  y = wp.dot(c, wp.static(wp.vec3(*REC709_Y)))
  return wp.max(wp.vec3(y) + (c - wp.vec3(y)) * look.saturation, wp.vec3(0.0))


@wp.func
@device_generic
def display_plain[E: EnvFields](
  # Model:
  env: E,
  # In:
  _worldid: int,
  exposed: wp.vec3,
) -> wp.vec3:
  """Exposed scene-linear HDR -> display-linear [0, 1] without grading."""
  return color.display_transform(exposed, env.params.tone_mapper)


@wp.func
def _display_graded(
  # Model:
  env: EnvironmentArrays,
  # In:
  worldid: int,
  exposed: wp.vec3,
) -> wp.vec3:
  """Exposed scene-linear HDR -> display-linear [0, 1] with grading."""
  c = grade(batched1d(env.look, worldid), color.sanitize_hdr(exposed))
  return color.display_transform(c, env.params.tone_mapper)


@overload
def make_display(graded: Literal[False]) -> Callable[[EnvFields, int, wp.vec3], wp.vec3]: ...


@overload
def make_display(graded: bool) -> Display: ...


@specialize
def make_display(graded: bool) -> Callable[[EnvFields, int, wp.vec3], wp.vec3] | Display:
  """display(env, worldid, exposed) -> display-linear color, with the grading (`graded`)."""
  if not graded:
    return cast("Callable[[EnvFields, int, wp.vec3], wp.vec3]", display_plain)
  return cast("Display", _display_graded)


@wp.kernel
def _prepare(
  # In:
  base: Look,
  white_balance: wp.array1d[wp.vec2],
  saturation: wp.array1d[float],
  lift: wp.array1d[wp.vec3],
  gamma: wp.array1d[wp.vec3],
  gain: wp.array1d[wp.vec3],
  aberration: wp.array1d[float],
  worlds: wp.array1d[int],
  # Out:
  look: wp.array1d[Look],
) -> None:
  """World w's look from its per-world fields (white balance matrix, CDL, aberration)."""
  unit = wp.tid()
  w = unit if worlds.shape[0] == 0 else worlds[unit]
  if w < 0:
    return
  out = base
  wb = batched1d(white_balance, w)
  out.balance = gc.adaptation_matrix(wb[0], wb[1])
  out.saturation = batched1d(saturation, w)
  out.offset = batched1d(lift, w)
  g = batched1d(gamma, w)
  out.power = wp.vec3(1.0 / wp.max(g[0], 1.0e-6), 1.0 / wp.max(g[1], 1.0e-6), 1.0 / wp.max(g[2], 1.0e-6))
  out.slope = batched1d(gain, w)
  out.aberration = batched1d(aberration, w)
  look[w] = out


def defaults(settings: RenderSettings) -> dict[str, object]:
  """The settings' row of each per-world field (`PER_WORLD_FIELDS`)."""
  g = settings.grading
  return {
    "grading.white_balance": wp.vec2(g.kelvin, g.tint),
    "grading.saturation": float(g.saturation),
    "grading.lift": wp.vec3(*g.lift),
    "grading.gamma": wp.vec3(*g.gamma),
    "grading.gain": wp.vec3(*g.gain),
    "sensor.aberration": float(settings.sensor.aberration),
  }


def static_look(settings: RenderSettings) -> Look:
  """The 1-row `Look` computed on CPU from static `settings` (no per-world `LOOK_FIELDS`)."""
  g = settings.grading
  out = Look()
  out.balance = gc.adaptation_matrix_host(g.kelvin, g.tint)
  out.saturation = float(g.saturation)
  out.offset = wp.vec3(*g.lift)
  out.power = wp.vec3(
    1.0 / max(float(g.gamma[0]), 1.0e-6),
    1.0 / max(float(g.gamma[1]), 1.0e-6),
    1.0 / max(float(g.gamma[2]), 1.0e-6),
  )
  out.slope = wp.vec3(*g.gain)
  out.aberration = float(settings.sensor.aberration)
  return out


@final
class Grading:
  """The look of a Renderer: the per-world `Look` rows and the per-frame prepare.

  When no per-world `LOOK_FIELDS` are declared, `look` is a 1-row table computed once on CPU and
  uploaded in place on `configure()` / `update_static()`, skipping the per-frame `_prepare` GPU
  launch completely.

  Attributes:
    look: (1 or nworld,) prepared rows (`EnvironmentArrays.look`).
    active: whether anything reads the rows (`configure`).
  """

  def __init__(self, device: wp.Device, nworld: int) -> None:
    """Empty 1-row table on `device` (`configure` sizes it to `nworld` if per-world)."""
    self.device = device
    self.nworld = nworld
    self.look: wp.array[Look, [int]] = wp.zeros(1, dtype=Look, device=device)
    self._no_worlds: wp.array[int, [int]] = wp.zeros(0, dtype=int, device=device)
    self.active = False
    self._per_world = False
    self._static_key: tuple[object, ...] | None = None

  def configure(self, settings: RenderSettings, *, per_world: bool = False) -> None:
    """Whether the rows are read: the grading, or the deferred display (its aberration strength).

    With `per_world=False`, computes and uploads the 1-row `Look` on CPU when active so `prepare`
    launches nothing per frame.
    """
    self.active = settings.grading.enabled or settings.deferred_display() or per_world
    self._per_world = per_world
    if per_world:
      if self.look.shape[0] != self.nworld:
        self.look = wp.zeros(self.nworld, dtype=Look, device=self.device)
      self._static_key = None
      return
    if self.look.shape[0] != 1:
      self.look = wp.zeros(1, dtype=Look, device=self.device)
      self._static_key = None
    if self.active:
      self.update_static(settings)

  def update_static(self, settings: RenderSettings) -> None:
    """Recomputes and uploads the 1-row static `Look` in place (keeps `self.look`'s device
    pointer so captured graphs stay valid)."""
    if self._per_world or not self.active:
      return
    g = settings.grading
    key: tuple[object, ...] = (g.kelvin, g.tint, g.saturation, g.lift, g.gamma, g.gain, settings.sensor.aberration)
    if key == self._static_key:
      return
    self.look.assign([static_look(settings)])
    self._static_key = key

  def prepare(
    self,
    fields: Mapping[str, AnyDeviceArray],
    *,
    worlds: wp.array[int, [int]] | None = None,
  ) -> None:
    """Writes every active world's row from the per-world `fields` (`PER_WORLD_FIELDS`, 1 or
    nworld rows each); no launch when nothing reads them or when static 1-row look is already
    uploaded. Device work only (graph-capturable)."""
    if not self.active or not self._per_world:
      return
    w_arr = self._no_worlds if worlds is None else worlds
    nunit = w_arr.shape[0] or self.nworld
    inputs = [Look(), *(fields[name] for name in PER_WORLD_FIELDS), w_arr]
    wp.launch(_prepare, dim=nunit, inputs=inputs, outputs=[self.look], device=self.device)
