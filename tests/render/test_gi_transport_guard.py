"""The software GI's refusal of the frames the transport reaches that its bakes do not trace yet
(`dispatch.refuse_gi_transport`): a renderer whose software GI is on and whose frames reach a
medium (a closed shell, a world that is not vacuum) or a material whose graph continues one ray
per leaf bakes them in the transport in one world, and is refused across several worlds, at its
construction, at a settings change and at the probes' entry (`Baked.probes`), before any bake; a
medium that scatters is refused at the GI's entry whatever the cameras output. Without GI,
without a lit output, on the OptiX traversal and for a scene of plain surfaces the renderers work
as before."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.trace.optix import dispatch
from raywarp.scene.model.shader_graph import GraphBuilder
from raywarp.scene.model.unsupported import UnsupportedInputError

DEVICE = "cpu"
RES = 8
_GI = rw.settings.GI(enabled=True, spacing=0.5, max_probes=64, rays=32, bake_updates=1, update_every=1)
_OFF = rw.settings.GI(enabled=False)
_GLASS = rw.Material(transmission_weight=1.0, specular_ior=1.5, specular_roughness=0.0, name="glass")
_VEIL = rw.Material(
  base_color=(0.6, 0.6, 0.6), geometry_opacity=0.5, ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.BLEND), name="veil"
)


def _settings(gi: rw.settings.GI, outputs: tuple[str, ...] = ("hdr",)) -> rw.RenderSettings:
  return rw.RenderSettings(
    outputs=rw.Outputs.of(*outputs),
    performance=rw.settings.Performance(traversal="software"),
    gi=gi,
    lighting=rw.settings.Lights(camera_light=False),
  )


def _scene(kind: str) -> rw.Scene:
  """A lit grey wall at z = -1 and a sphere at the origin: opaque grey ("plain"), solid glass
  ("glass": a closed shell), opaque grey in a world that absorbs ("fog") or showing a graph whose
  one leaf is half covered ("graph": it continues in the transport)."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), name="grey"))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=grey, xform=np.c_[np.eye(3), [0.0, 0.0, -1.0]], path="/wall")
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=20.0, radius=0.0, xform=np.c_[np.eye(3), [0.0, 1.0, 2.0]]))
  shown = grey
  if kind == "glass":
    shown = b.add_material(_GLASS)
  elif kind == "fog":
    b.set_world_medium(rw.Medium(sigma_a=(0.05, 0.05, 0.05)))
  elif kind == "graph":
    leaf = b.add_material(_VEIL)
    shown = b.add_material(rw.Material(name="root"))
    g = GraphBuilder()
    b.set_material_graph(shown, g.build(g.leaf(leaf)))
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), material=shown, path="/sphere")
  return b.build()


def _renderer(kind: str, settings: rw.RenderSettings, nworld: int = 1) -> rw.Renderer:
  r = rw.Renderer(
    rw.upload(_scene(kind), DEVICE), nworld=nworld, cameras=[rw.CameraSpec(fovy=40.0)], resolution=(RES, RES), settings=settings
  )
  r.camera_pose.assign(np.tile(np.array([[(0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0)]], np.float32), (nworld, 1, 1)))
  return r


_REFUSED = {
  "glass": ("/sphere", "glass", "medium"),
  "fog": ("world", "world medium", "world medium"),
  "graph": ("/sphere", "root", "shader graph"),
}


@pytest.mark.parametrize("nworld", [2, 3])
@pytest.mark.parametrize("kind", list(_REFUSED))
def test_a_renderer_with_the_software_gi_is_refused_where_its_worlds_reach_the_transport(kind: str, nworld: int) -> None:
  with pytest.raises(UnsupportedInputError, match=f"software GI does not trace .* across {nworld} worlds") as raised:
    _renderer(kind, _settings(_GI), nworld)
  assert (raised.value.instance, raised.value.material, raised.value.field) == _REFUSED[kind]


@pytest.mark.parametrize("kind", list(_REFUSED))
def test_one_world_bakes_its_software_gi_in_the_transport(kind: str) -> None:
  """The probes of one world reaching the transport bake there (`dispatch.gi_transport`) and the
  frame renders; `update_gi` bakes again."""
  with _renderer(kind, _settings(_GI)) as r:
    r.render()
    assert dispatch.gi_transport(r.context()) and r.debug.gi_volume is not None
    assert np.isfinite(r.outputs.hdr.numpy()).all()
    r.update_gi()
    r.render()
    r.poll_transport()
    assert np.isfinite(r.outputs.hdr.numpy()).all()


@pytest.mark.parametrize("kind", list(_REFUSED))
def test_turning_the_software_gi_on_is_refused_and_keeps_the_settings(kind: str) -> None:
  with _renderer(kind, _settings(_OFF), 2) as r:
    with pytest.raises(UnsupportedInputError, match="software GI"):
      r.update_settings(gi=_GI)
    assert not r.settings.gi.enabled
    r.render()
    assert dispatch.needs_transport(r.context())


def test_the_probes_refuse_a_gi_frame_reaching_a_medium_before_any_bake() -> None:
  """`Baked.probes` (every render's and `update_gi`'s bake) checks the frame it is given first."""
  with _renderer("glass", _settings(_OFF), 2) as r:
    ctx = r.context()
    gi = dataclasses.replace(ctx, effective=dataclasses.replace(ctx.effective, gi=True))
    with pytest.raises(UnsupportedInputError, match="software GI"):
      r._baked.probes(gi, r._frame(), r._backend)  # noqa: SLF001 (the bake's entry)
    assert r._baked.gi is None  # noqa: SLF001
    optix = dataclasses.replace(gi, features=dataclasses.replace(gi.features, traversal="optix"))
    dispatch.refuse_gi_transport(optix)  # the OptiX traversal has no transport: not refused here


def test_the_gi_refuses_a_medium_that_scatters_whatever_the_cameras_output() -> None:
  """A world medium that scatters: a renderer without a lit output works (no camera transport),
  and a GI frame of it is refused at the GI's entry, naming the world's sigma_s."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), name="grey"))
  b.add_instance("box", size=(2.0, 2.0, 0.05), material=grey, xform=np.c_[np.eye(3), [0.0, 0.0, -1.0]])
  b.set_world_medium(rw.Medium(sigma_s=(0.1, 0.1, 0.1)))
  r = rw.Renderer(
    rw.upload(b.build(), DEVICE),
    nworld=1,
    cameras=[rw.CameraSpec(fovy=40.0)],
    resolution=(RES, RES),
    settings=_settings(_GI, outputs=("depth",)),
  )
  with r:
    r.render()
    ctx = r.context()
    gi = dataclasses.replace(ctx, effective=dataclasses.replace(ctx.effective, gi=True))
    assert dispatch.gi_transport(gi) and not dispatch.needs_transport(gi)
    with pytest.raises(UnsupportedInputError, match="does not trace volume scattering") as raised:
      r._baked.probes(gi, r._frame(), r._backend)  # noqa: SLF001 (the bake's entry)
    assert (raised.value.instance, raised.value.field) == ("world", "sigma_s")
    assert r._baked.gi is None  # noqa: SLF001


@pytest.mark.parametrize("kind", ["plain", "glass", "fog", "graph"])
def test_without_the_gi_or_a_lit_output_and_for_plain_surfaces_the_renderer_works(kind: str) -> None:
  """GI off (the transport renders the camera), GI on over plain surfaces, and GI on without a
  lit output (no GI then: depth, and the geometry queries)."""
  with _renderer(kind, _settings(_GI if kind == "plain" else _OFF)) as r:
    r.render()
    assert np.isfinite(r.outputs.hdr.numpy()).all()
    assert dispatch.needs_transport(r.context()) == (kind != "plain")
  with _renderer(kind, _settings(_GI, outputs=("depth",))) as r:
    r.render()
    hits = r.probe_rays([(0.0, 0.0, 3.0)], [(0.0, 0.0, -1.0)])
    np.testing.assert_allclose(np.asarray(hits.dist.numpy()).ravel()[0], 2.6, rtol=1e-4)
