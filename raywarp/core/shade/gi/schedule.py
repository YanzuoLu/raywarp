"""The GI bake / update policy a Renderer runs on its frames (`Schedule`: gi.bake_updates,
gi.update_every): the bake on the first render, then the periodic updates, gated on the device
(`cadence.Cadence`).
"""

from __future__ import annotations

from typing import Final, final

import warp as wp

from raywarp.core.pipeline.platform.cadence import Cadence
from raywarp.core.shade.gi.volume import ProbeInputs, ProbeVolume, UpdateStep
from raywarp.settings import GI

# The weight of the previous maps in a periodic update (RTXGI's default).
HYSTERESIS: Final = 0.97


@final
class Schedule:
  """The GI bake and periodic-update policy of a Renderer (gi.* settings).

  Args:
    vol: the placed volume.
    settings: the renderer's GI settings.
  """

  def __init__(self, vol: ProbeVolume, settings: GI) -> None:
    """Keeps the policy and the device cadence (on the volume's device)."""
    self.vol = vol
    self.settings = settings
    # Periodic cadence (device): frames since the bake, and the gate of this frame's update.
    self.cadence = Cadence(vol.device)
    # The closed gate of frozen bakes (a relit volume still recomputes its changed worlds).
    self._closed = wp.zeros(1, dtype=int, device=vol.device)

  def bake(self, inputs: ProbeInputs) -> None:
    """The initial bake (first render): `bake_updates` updates of every source, each adding a
    bounce, from one update's rays (`ProbeVolume.bake`)."""
    self.vol.bake(inputs, inputs.lights(), self.settings.bake_updates)

  def update(self, inputs: ProbeInputs, count: int) -> None:
    """`count` updates now (`Renderer.update_gi`): every source at once, bounced without bound;
    a relit volume's shared maps are updated untinted (world 0's current inputs), then its
    reference and every world's tint are recomputed against them."""
    vol = self.vol
    lit = inputs.lights()
    if vol.relight is not None:
      vol.relight.restart(vol.always)
    for _ in range(count):
      vol.update(inputs, lit, step=UpdateStep(hysteresis=HYSTERESIS))
    if vol.relight is not None:
      r_in = relit_inputs(inputs)
      vol.relight.refresh_slots(r_in, vol.always)
      vol.relight.step(r_in, vol.always)

  def step(self, inputs: ProbeInputs) -> None:
    """A frame after the bake: one update every gi.update_every frames, decided on the device, and
    the tint of a relit volume's worlds whose inputs changed (`relight.Relight.track` ran on this
    frame first; after an update its reference and every world's tint)."""
    every = self.settings.update_every
    vol = self.vol
    if every <= 0 and vol.relight is None:
      return
    due = self.cadence.tick(every) if every > 0 else self._closed
    if every > 0:
      step = UpdateStep(hysteresis=HYSTERESIS)
      lit = inputs.lights()
      if vol.relight is not None:
        vol.relight.restart(due)
      vol.update(inputs, lit, step=step, gate=due, counted=False)
      vol.count(due)
    if vol.relight is not None:
      r_in = relit_inputs(inputs)
      if every > 0:
        vol.relight.refresh_slots(r_in, due)
      vol.relight.step(r_in, due)


def relit_inputs(inputs: ProbeInputs) -> ProbeInputs:
  """The relight inputs of a relit volume's frame (`ProbeInputs.relit`).

  Raises:
    RuntimeError: the frame's inputs were built without them.
  """
  if inputs.relit is None:
    raise RuntimeError("a relit GI volume needs relight inputs (ProbeInputs.relit)")
  return inputs.relit
