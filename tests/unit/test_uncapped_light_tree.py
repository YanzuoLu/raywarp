"""An uncapped light loop (`lighting.max_exact` / `reflections.max_exact` None) with the light tree
on (`lighting.light_bvh`) walks every light of the tree, each once and exactly
(`sources.TREE_WALK`): no cut into the cap's slots, no remainder; a cap still ranks through the
tree's cut. The exact test (`sources.make_exact_test`) and the reflection hits' cluster estimate
(`wf_common._use_refl_bvh_cluster`) follow the same rule."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels import wf_common
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import RUNTIME_LIGHTS
from raywarp.core.shade.lights import bvh as bvh_lib
from raywarp.core.shade.lights import pack, punctual, sources
from raywarp.core.shade.lights.punctual import Light, Lights

_CPU = "cpu"
_CAP = 8  # the counted source's capacity, as the wavefront kernels' (`wf_common._BUDGET_CAP`)
_WIDTH = 160  # entries recorded per point (above every test's light count)


@wp.struct
class _Geo:
  """The geometry fields a light source reads: the run-time caps (`Toggles`) and the word."""

  rt: toggles.Toggles
  bits2: int


def _lights(nlight: int, nsun: int, rng: np.random.Generator) -> tuple[Lights, list[Light]]:
  """`nlight` lights over a floor: `nsun` suns (the first ids), then point lights above it."""
  records = []
  for i in range(nlight):
    light = Light()
    sun = i < nsun
    light.type = punctual.LIGHT_DIRECTIONAL if sun else punctual.LIGHT_POINT
    light.active = True
    light.cast_shadow = True
    light.index = i
    light.pos = wp.vec3(*rng.uniform(-3.0, 3.0, 2), float(rng.uniform(0.5, 2.0)))
    light.dir = wp.normalize(wp.vec3(*rng.uniform(-0.3, 0.3, 2), -1.0))
    light.color = wp.vec3(*rng.uniform(0.3, 1.0, 3))
    light.intensity = float(rng.uniform(0.5, 5.0))
    light.color_intensity = light.color * light.intensity
    light.range = 0.0
    light.inv_range_sq = 0.0
    light.attenuation = wp.vec3(1.0, 0.0, 0.0)
    light.cos_outer = punctual.NO_CONE
    light.cos_inner = 1.0
    light.cone_scale = 1.0
    light.tex_id = -1
    records.append(light)
  lit = Lights()
  lit.lights = wp.array(records, dtype=Light, device=_CPU).reshape((1, nlight))
  lit.hot = pack.hot_records(lit.lights)
  lit.nlight = nlight
  lit.falloff_floor = punctual.falloff_floor(1.0)
  return lit, records


# The trees of the tests' light structs: the extras' device copy points into their arrays.
_TREES: list[bvh_lib.LightBVH] = []


def _with_tree(lit: Lights, records: list[Light]) -> Lights:
  """`lit` with a light tree of its lights (`LightBVH`, `build_light_extras`; kept alive in
  `_TREES`)."""
  pos = np.array([tuple(r.pos) for r in records], np.float32)
  direction = np.array([tuple(r.dir) for r in records], np.float32)
  flux = np.array([r.intensity for r in records], np.float32)
  cos_outer = np.full(len(records), -1.0, np.float32)
  types = np.array([r.type for r in records], np.int32)
  tree = bvh_lib.LightBVH(pos, direction, flux, cos_outer, light_types=types, device=wp.get_device(_CPU))
  _TREES.append(tree)
  lit.extras = bvh_lib.build_light_extras(device=wp.get_device(_CPU), bvh=tree)
  return lit


def _without_tree(lit: Lights) -> Lights:
  """`lit` with light extras but no tree."""
  lit.extras = bvh_lib.build_light_extras(device=wp.get_device(_CPU))
  return lit


def _geo(light_cap: int, hit_light_cap: int = 0) -> _Geo:
  geo = _Geo()
  geo.rt = toggles.Toggles()
  geo.rt.light_cap = light_cap
  geo.rt.hit_light_cap = hit_light_cap
  geo.bits2 = 0
  return geo


def _walk_kernel(toggle: int) -> wp.Kernel:
  """A kernel listing, per point, the entries a counted source of the wavefront kernels' shape
  (`cap` slots, run-time cap `toggle`) gives the light loop, and the exact test of every light."""
  counts = sources.Counts(toggle=toggle, dual=True)
  source = sources.make_source(nlight=RUNTIME_LIGHTS, culling=True, cap=_CAP, has_spot=False, counts=counts)
  exact = sources.make_exact_test(nlight=RUNTIME_LIGHTS, culling=True, cap=_CAP, has_spot=False, counts=counts)
  begin, light_of, is_capped = source.begin, source.light_of, source.is_capped
  assert is_capped is not None

  @wp.kernel(enable_backward=False)
  def walk(
    geo: _Geo,
    lit: Lights,
    points: wp.array1d[wp.vec3],
    ids: wp.array2d[int],
    meta: wp.array2d[int],
    rest: wp.array1d[wp.vec3],
    exact_of: wp.array2d[int],
  ):
    p = wp.tid()
    point = points[p]
    normal = wp.vec3(0.0, 0.0, 1.0)
    slots, first, last, r = begin(geo, lit, 0, point, normal)
    n = int(0)
    for j in range(first, last):
      if n < wp.static(_WIDTH):
        ids[p, n] = light_of(lit, slots, j)
      n += 1
    meta[p, 0] = first
    meta[p, 1] = last
    meta[p, 2] = wp.where(is_capped(slots), 1, 0)
    rest[p] = r
    for li in range(lit.nlight):
      exact_of[p, li] = wp.where(exact(geo, lit, 0, li, point, normal), 1, 0)

  return walk


def _walk(lit: Lights, geo: _Geo, toggle: int, npoint: int = 9) -> dict[str, np.ndarray]:
  """The entries of `_walk_kernel` at `npoint` floor points."""
  xs = np.linspace(-2.5, 2.5, 3)
  pts = np.array([(x, y, 0.0) for x in xs for y in xs][:npoint], np.float32)
  points = wp.array(pts, dtype=wp.vec3, device=_CPU)
  ids = wp.full((npoint, _WIDTH), -1, dtype=int, device=_CPU)
  meta = wp.zeros((npoint, 3), dtype=int, device=_CPU)
  rest = wp.zeros(npoint, dtype=wp.vec3, device=_CPU)
  exact_of = wp.zeros((npoint, lit.nlight), dtype=int, device=_CPU)
  wp.launch(_walk_kernel(toggle), dim=npoint, inputs=[geo, lit, points], outputs=[ids, meta, rest, exact_of], device=_CPU)
  return {"ids": ids.numpy(), "meta": meta.numpy(), "rest": rest.numpy(), "exact": exact_of.numpy()}


@pytest.mark.parametrize(("nlight", "nsun"), [(40, 2), (130, 3), (20, 0)])
@pytest.mark.parametrize("toggle", [sources.CAMERA_CAP, sources.HIT_CAP])
def test_uncapped_loop_walks_every_light_of_the_tree(nlight: int, nsun: int, toggle: int) -> None:
  """Cap 0 with the tree, below and above `LIGHT_BVH_MIN_LIGHTS`: every light once, the suns
  first, the leaves' lights in the tree's order; nothing left to the remainder; every light
  exact."""
  lit, records = _lights(nlight, nsun, np.random.default_rng(nlight))
  lit = _with_tree(lit, records)
  tree = _TREES[-1]
  order = tree.dir_lights.numpy()[: tree.ndir].tolist() + tree.order.numpy()[: nlight - tree.ndir].tolist()
  out = _walk(lit, _geo(0), toggle)
  for p in range(out["meta"].shape[0]):
    first, last, capped = out["meta"][p]
    assert (first, last, capped) == (0, nlight, 0)
    walked = out["ids"][p, :nlight]
    assert sorted(walked.tolist()) == list(range(nlight)), "each light of the tree exactly once"
    assert walked[:nsun].tolist() == list(range(nsun)), "the directional lights first"
    assert walked.tolist() == order, "the tree's own order"
    assert (out["ids"][p, nlight:] == -1).all()
    np.testing.assert_array_equal(out["rest"][p], 0.0)
    assert out["exact"][p].all()


def test_uncapped_walk_keeps_the_tree_order_at_every_point() -> None:
  """The walk's order is the tree's: the same at every point (a fixed, stable summation order)."""
  lit, records = _lights(50, 1, np.random.default_rng(5))
  out = _walk(_with_tree(lit, records), _geo(0), sources.CAMERA_CAP)
  ids = out["ids"][:, :50]
  assert (ids == ids[0]).all()


def test_cap_still_ranks_through_the_tree_cut() -> None:
  """A run-time cap with the tree: the cut's slots (at most the cap, distinct lights)."""
  lit, records = _lights(130, 2, np.random.default_rng(11))
  out = _walk(_with_tree(lit, records), _geo(4), sources.CAMERA_CAP)
  for p in range(out["meta"].shape[0]):
    first, last, capped = out["meta"][p]
    assert capped == 1 and first == 0 and 0 < last <= 4
    chosen = out["ids"][p, :last]
    assert len(set(chosen.tolist())) == last and (chosen >= 0).all()
    assert out["rest"][p].max() > 0.0, "the other lights reach the remainder"


def test_uncapped_loop_without_tree_runs_the_table() -> None:
  """Cap 0 without a tree (and no grid): the whole table in light order, as before."""
  lit, _records = _lights(30, 2, np.random.default_rng(3))
  out = _walk(_without_tree(lit), _geo(0), sources.CAMERA_CAP)
  for p in range(out["meta"].shape[0]):
    assert tuple(out["meta"][p]) == (0, 30, 0)
    assert out["ids"][p, :30].tolist() == list(range(30))
    assert out["exact"][p].all()


@wp.kernel(enable_backward=False)
def _cluster_kernel(geo: wf_common.WavefrontGeo, lit: Lights, out: wp.array1d[int]):
  # A rough hit (any spread above both thresholds) of full weight.
  out[0] = wp.where(wf_common._use_refl_bvh_cluster(geo, lit, wp.vec3(1.0), 0.0, 10.0), 1, 0)


@pytest.mark.parametrize(("hit_cap", "clustered"), [(0, 0), (2, 1)])
def test_reflection_hits_estimate_clusters_only_under_a_cap(hit_cap: int, clustered: int) -> None:
  """A rough reflection hit with the tree: the cluster-only estimate serves a cap
  (`reflections.max_exact`); uncapped, the hit walks every light like the camera rays."""
  lit, records = _lights(130, 1, np.random.default_rng(13))
  lit = _with_tree(lit, records)
  geo = wf_common.WavefrontGeo()
  geo.rt = toggles.Toggles()
  geo.rt.hit_light_cap = hit_cap
  out = wp.zeros(1, dtype=int, device=_CPU)
  wp.launch(_cluster_kernel, dim=1, inputs=[geo, lit], outputs=[out], device=_CPU)
  assert int(out.numpy()[0]) == clustered
