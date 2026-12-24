"""Material graphs through the transport (`kernels/transport.py`, `dispatch.needs_transport`): a
path meets a hit's live leaves one by one, each leaf's terms and continuations weighted by its
share. On a closed shell a Mix of two glasses renders the weighted sum of each glass alone (a path
enters through one leaf, takes that leaf's medium and index and leaves through it again), and a
Mix of a glass and an opaque emitter the weighted sum of the glass and the emitter. A camera inside
mixed shells starts in each combination of their leaves' media with the product of their weights.
A MASK leaf tests its opacity times its mapped texel against its cutoff as a plain surface does,
and a leaf's COAT, base color, emission, index and coat roughness bindings shade as the same
inputs authored on its base row, its coat normal as the normal a coat flag selects."""

from __future__ import annotations

import dataclasses
import itertools

import numpy as np
import pytest

import raywarp as rw
from raywarp.core.trace.optix.dispatch import needs_transport
from raywarp.scene.model.shader_graph import Binding, GraphBuilder, Op
from raywarp.scene.model.types import MaterialFlags, Slot

DEVICE = "cpu"
RES = 24
FAC = 0.3
_GLASS_A = rw.Material(
  transmission_weight=1.0,
  transmission_color=(0.9, 0.5, 0.3),
  specular_ior=1.5,
  specular_roughness=0.0,
  extras=rw.scene.OpenPbrExtras(transmission_depth=0.5),
  name="glass_a",
)
_GLASS_B = rw.Material(
  transmission_weight=1.0,
  transmission_color=(0.3, 0.6, 0.9),
  specular_ior=1.2,
  specular_roughness=0.0,
  extras=rw.scene.OpenPbrExtras(transmission_depth=0.8),
  name="glass_b",
)
_EMITTER = rw.Material(base_color=(0.0, 0.0, 0.0), emission_color=(0.2, 1.0, 0.4), emission_luminance=4.0, name="emitter")


def _settings() -> rw.RenderSettings:
  return rw.RenderSettings(
    outputs=rw.Outputs.of("hdr"),
    performance=rw.settings.Performance(traversal="software"),
    environment=rw.settings.Environment(enabled=False),
    gi=rw.settings.GI(enabled=False),
    lighting=rw.settings.Lights(camera_light=False),
  )


def _walls(*, behind: bool = False) -> rw.SceneBuilder:
  """A builder holding a wall at z = -1 emitting red left of x = 0 and blue right of it and, if
  `behind`, a glass box behind the camera (it keeps a scene without other media in the
  transport)."""
  b = rw.SceneBuilder()
  red = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), emission_color=(1.0, 0.1, 0.1), emission_luminance=5.0))
  blue = b.add_material(rw.Material(base_color=(0.0, 0.0, 0.0), emission_color=(0.1, 0.2, 1.0), emission_luminance=5.0))
  b.add_instance("box", size=(1.0, 2.0, 0.05), material=red, xform=np.c_[np.eye(3), [-1.0, 0.0, -1.0]], path="/red")
  b.add_instance("box", size=(1.0, 2.0, 0.05), material=blue, xform=np.c_[np.eye(3), [1.0, 0.0, -1.0]], path="/blue")
  if behind:
    glass = b.add_material(_GLASS_B)
    b.add_instance("box", size=(0.2, 0.2, 0.2), material=glass, xform=np.c_[np.eye(3), [0.0, 0.0, 5.0]], path="/behind")
  return b


def _scene(shown: str, other: str) -> rw.Scene:
  """A sphere of radius 0.4 at the origin before a wall at z = -1 emitting red left of x = 0 and
  blue right of it (no light: what the sphere shows is the wall bent through it, or its own
  emission). The sphere shows `shown` (a material's name: glass_a, glass_b or emitter) or, for
  "mix", a graph mixing glass_a (1 - FAC) with `other` (FAC)."""
  b = _walls()
  rows = {m.name: b.add_material(m) for m in (_GLASS_A, _GLASS_B, _EMITTER)}
  if shown == "mix":
    root = b.add_material(rw.Material(name="root"))
    g = GraphBuilder()
    b.set_material_graph(root, g.build(g.mix(g.const(FAC), g.leaf(rows["glass_a"]), g.leaf(rows[other]))))
  else:
    root = rows[shown]
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), material=root, path="/sphere")
  return b.build()


def _render(scene: rw.Scene, z: float = 3.0) -> np.ndarray:
  """The hdr image (RES, RES, 3) of `scene` from (0, 0, `z`) through the transport."""
  cam = rw.CameraSpec(fovy=40.0)
  with rw.Renderer(rw.upload(scene, DEVICE), nworld=1, cameras=[cam], resolution=(RES, RES), settings=_settings()) as r:
    r.camera_pose.assign(np.array([[(0.0, 0.0, z, 0.0, 0.0, 0.0, 1.0)]], np.float32))
    r.render()
    assert needs_transport(r.context())
    return np.asarray(r.outputs.hdr.numpy()).reshape(RES, RES, -1)[..., :3].astype(np.float64)


@pytest.mark.parametrize("other", ["glass_b", "emitter"])
def test_a_mix_on_a_shell_renders_the_weighted_sum_of_its_leaves(other: str) -> None:
  a = _render(_scene("glass_a", other))
  b = _render(_scene(other, other))
  assert not np.allclose(a, b, rtol=1e-2)
  got = _render(_scene("mix", other))
  np.testing.assert_allclose(got, (1.0 - FAC) * a + FAC * b, rtol=1e-4, atol=1e-6)


def _shells(shown: tuple[str, ...]) -> rw.Scene:
  """The walls of `_scene` with nested spheres at the origin of radii 0.4, 0.2, ..., the i-th
  showing `shown[i]`: glass_a, glass_b or, for "mix", a graph mixing glass_a (1 - FAC) with
  glass_b (FAC). The glasses reflect nothing (`specular_weight` 0): a path from inside never
  turns back into a sphere it left, where it would pick a leaf anew."""
  b = _walls()
  rows = {m.name: b.add_material(dataclasses.replace(m, specular_weight=0.0)) for m in (_GLASS_A, _GLASS_B)}
  for i, name in enumerate(shown):
    root = rows.get(name)
    if root is None:
      root = b.add_material(rw.Material(name=f"root{i}"))
      g = GraphBuilder()
      b.set_material_graph(root, g.build(g.mix(g.const(FAC), g.leaf(rows["glass_a"]), g.leaf(rows["glass_b"]))))
    r = 0.4 / 2**i
    b.add_instance("sphere", size=(r, r, r), material=root, path=f"/sphere{i}")
  return b.build()


@pytest.mark.parametrize("nested", [1, 2])
def test_a_camera_inside_mixed_shells_renders_the_weighted_sum_of_their_leaves(nested: int) -> None:
  """A camera inside `nested` spheres each mixing two glasses starts once in every combination of
  their leaves' media, each with the product of their weights (its initial stack and pending
  parents): the weighted sum of the camera inside the same spheres showing those glasses."""
  weights = {"glass_a": 1.0 - FAC, "glass_b": FAC}
  want = np.zeros((RES, RES, 3))
  images = []
  for combo in itertools.product(weights, repeat=nested):
    images.append(_render(_shells(combo), z=0.05))
    want += np.prod([weights[n] for n in combo]) * images[-1]
  assert not np.allclose(images[0], images[-1], rtol=1e-2)
  np.testing.assert_allclose(_render(_shells(("mix",) * nested), z=0.05), want, rtol=1e-4, atol=1e-6)


def _bound(base: rw.Material | None, bindings: dict[Binding, float] | None, b: rw.SceneBuilder | None = None) -> rw.Scene:
  """The walls and sphere of `_scene` (`b`: `_walls(behind=True)` holding `base`'s textures) with
  the sphere showing `base` (None: no sphere), or with `bindings` a graph of one leaf on `base`
  binding those values; a glass box behind the camera keeps both in the transport."""
  b = _walls(behind=True) if b is None else b
  if base is None:
    return b.build()
  root = b.add_material(base)
  if bindings is not None:
    leaf, root = root, b.add_material(rw.Material(name="root"))
    g = GraphBuilder()
    b.set_material_graph(root, g.build(g.leaf(leaf, {k: g.const(v) for k, v in bindings.items()})))
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), material=root, path="/sphere")
  return b.build()


@pytest.mark.parametrize("graph", [False, True], ids=["surface", "leaf"])
@pytest.mark.parametrize(("cutoff", "passes"), [(0.25, True), (0.26, False)])
def test_a_mask_tests_its_opacity_times_the_mapped_texel_against_the_cutoff(cutoff: float, passes: bool, graph: bool) -> None:
  """A MASK sphere of opacity 0.5 whose opacity map of texel 0.5 is scaled by 0.5 and offset by
  0.25 covers 0.5 * (0.5 * 0.5 + 0.25) = 0.25: it shows as opaque against a cutoff of 0.25 (equal
  passes) and vanishes against 0.26, as a plain surface and as a graph's leaf alike."""
  b = _walls(behind=True)
  texture = b.add_texture(np.full((4, 4), 0.5, np.float32), colorspace="linear")
  opacity = rw.scene.TextureRef(texture, channel=0, scale=(0.5,) * 4, bias=(0.25,) * 4)
  ext = rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.MASK, alpha_cutoff=cutoff)
  masked = dataclasses.replace(_EMITTER, geometry_opacity=0.5, ext=ext).with_texture(Slot.GEOMETRY_OPACITY, opacity)
  got = _render(_bound(masked, {} if graph else None, b))
  want = _render(_bound(_EMITTER if passes else None, None))
  np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-6)


_COATED = dataclasses.replace(
  _EMITTER, coat_roughness=0.1, extras=rw.scene.OpenPbrExtras(coat_color=(0.4, 0.7, 1.0)), name="coated"
)


@pytest.mark.parametrize(
  ("authored", "bound"), [(0.0, 0.001), (0.0, 0.37), (0.0, 1.0), (1.0, 0.0)], ids=["faint", "partial", "full", "off"]
)
def test_a_coat_binding_shades_as_the_same_static_coat(authored: float, bound: float) -> None:
  """A leaf binding COAT to `bound` on an emitter of coat_weight `authored` (a coat tinting what
  leaves the emitter): from no coat at upload to a faint, a partial and a full one, and a full one
  bound off, it shades as the leaf without the binding on an emitter of coat_weight `bound` (the
  coat's gate and its f32 value follow the binding, not the upload; a plain surface holds its coat
  weight in a byte instead)."""
  got = _render(_bound(dataclasses.replace(_COATED, coat_weight=authored), {Binding.COAT: bound}))
  want = _render(_bound(dataclasses.replace(_COATED, coat_weight=bound), {}))
  bare = _render(_bound(dataclasses.replace(_COATED, coat_weight=0.0), {}))
  assert (bound == 0.0) == np.allclose(want, bare, rtol=1e-6, atol=0.0)
  np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)


_LIT = rw.Material(
  base_color=(0.6, 0.5, 0.4),
  specular_roughness=0.3,
  coat_roughness=0.1,
  emission_color=(0.2, 0.6, 1.0),
  emission_luminance=0.5,
  extras=rw.scene.OpenPbrExtras(coat_color=(0.4, 0.7, 1.0)),
  name="lit",
)


@pytest.mark.parametrize(
  ("authored", "bindings", "static"),
  [
    (
      {"base_color": (0.1, 0.1, 0.1)},
      {Binding.BASE_COLOR: (0.8, 0.3, 0.2), Binding.COAT: 0.37},
      {"base_color": (0.8, 0.3, 0.2), "coat_weight": 0.37},
    ),
    (
      {"emission_color": (1.0, 1.0, 1.0)},
      {Binding.EMISSION: (0.9, 0.2, 0.1)},
      {"emission_color": (0.9, 0.2, 0.1), "emission_luminance": 1.0},
    ),
    (
      {"emission_luminance": 0.0},
      {Binding.EMISSION: (0.9, 0.2, 0.1)},
      {"emission_color": (0.9, 0.2, 0.1), "emission_luminance": 1.0},
    ),
    ({}, {Binding.IOR: 1.9}, {"specular_ior": 1.9}),
    ({"coat_weight": 1.0}, {Binding.COAT_ROUGHNESS: 0.45}, {"coat_weight": 1.0, "coat_roughness": 0.45}),
  ],
  ids=["base_and_coat", "emission", "emission_from_dark", "index", "coat_roughness"],
)
def test_leaf_bindings_shade_as_the_same_static_inputs(
  authored: dict[str, object], bindings: dict[Binding, object], static: dict[str, object]
) -> None:
  """A lit leaf binding its base color and coat together, its index, its coat's roughness, or its
  emission alone (in nits: the emission color at luminance 1; on a base row that emits nothing
  too), shades as the leaf without bindings on a base row authored with those values (`static`;
  the other inputs as authored)."""

  def lit(base: rw.Material, bound: dict[Binding, object]) -> np.ndarray:
    b = _walls(behind=True)
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=30.0, radius=0.05, xform=np.c_[np.eye(3), [0.8, 0.6, 1.5]]))
    return _render(_bound(base, bound, b))

  got = lit(dataclasses.replace(_LIT, **authored), bindings)
  assert not np.allclose(got, lit(dataclasses.replace(_LIT, **authored), {}), rtol=1e-3)
  np.testing.assert_allclose(got, lit(dataclasses.replace(_LIT, **static), {}), rtol=1e-6, atol=1e-7)


def test_a_bound_coat_normal_turns_the_coat_alone() -> None:
  """Over a leaf whose graph tilts the base's normal, a coat bound to the unmapped normal shades as
  a coat with a frame of its own, one bound to the tilted normal as a coat sharing the base's
  (`MaterialFlags.COAT_BASE_NORMAL`)."""

  def lit(shared: bool, coat: str | None) -> np.ndarray:
    b = _walls(behind=True)
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=30.0, radius=0.05, xform=np.c_[np.eye(3), [0.8, 0.6, 1.5]]))
    flags = int(MaterialFlags.COAT_BASE_NORMAL) if shared else 0
    leaf = b.add_material(dataclasses.replace(_LIT, coat_weight=1.0, ext=rw.scene.RaywarpExt(flags=flags)))
    root = b.add_material(rw.Material(name="root"))
    g = GraphBuilder()
    own = g.node(Op.NORMAL, [])
    tilted = g.node(Op.VECTOR_MATH, [own, g.const((0.3, 0.2, 0.0)), own, g.const(1.0)], sub=0)
    bindings = {Binding.NORMAL: tilted}
    if coat is not None:
      bindings[Binding.COAT_NORMAL] = own if coat == "own" else tilted
    b.set_material_graph(root, g.build(g.leaf(leaf, bindings)))
    b.add_instance("sphere", size=(0.4, 0.4, 0.4), material=root, path="/sphere")
    return _render(b.build())

  own, base = lit(False, None), lit(True, None)
  assert not np.allclose(own, base, rtol=1e-2)
  np.testing.assert_allclose(lit(True, "own"), own, rtol=1e-5, atol=1e-6)
  np.testing.assert_allclose(lit(False, "tilted"), base, rtol=1e-5, atol=1e-6)
