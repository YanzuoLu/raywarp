"""First-hit outputs beyond depth / seg (`make_write_hit`), shared across Wavefront Stage 2 shading.

Writes semantic id, position, uv, material id, and geometric normal directly from the primary hit,
plus helpers `split_lighting` and `emission_term`.
"""

from __future__ import annotations

import warp as wp

from raywarp._base.types import ShapeType
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.output_layout import (
  OUT_GEOMETRIC,
  OUT_MATERIAL,
  OUT_NORMAL,
  OUT_POSITION,
  OUT_SEMANTIC,
  OUT_UV,
  put2,
  put3,
)
from raywarp.core.kernels.abi.rays import FLEX_HIT, GeometryFields, Hit
from raywarp.core.kernels.abi.structs import OutputRich, i32s
from raywarp.core.kernels.abi.tables import batched, emission_radiance, material_id
from raywarp.core.kernels.abi.toggles import out_half, out_on
from raywarp.core.kernels.generic import device_generic, specialize
from raywarp.core.shade.materials.flex import flex_uv
from raywarp.core.shade.materials.material import Surface
from raywarp.core.trace.accel.cutout import make_hit_uv

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})


def split_lighting(f: Features) -> bool:
  """Whether the camera rays' shading also splits direct / indirect and emission (every lit build;
  unlit has no lights)."""
  return not f.unlit


@specialize
def _make_hit_material(f: Features, *, uv: bool):
  """hit_material(geo, worldid, hit, point, direction) -> (material id, uv) of a camera-ray hit:
  -1 / 0 on a miss; flex hits read their flex's material and UVs; `uv`: else uv 0."""
  hit_uv = make_hit_uv(f.shape_types, compact=f.compact_poses, world_uv=f.world_uv, live_uv=f.live_material_uv, bound=f.bound)
  flex = int(ShapeType.FLEX) in f.shape_types  # deformables
  gate = toggles.bound_on(f.bound)  # the deformables bit

  @wp.func
  @device_generic
  def hit_material[G: GeometryFields](
    # Model:
    geo: G,
    # In:
    worldid: int,
    hit: Hit,
    point: wp.vec3,
    direction: wp.vec3,
  ) -> tuple[int, wp.vec2]:
    """The material and texture coordinate at `hit` (at `point` along `direction`)."""
    gi = hit.instance_id
    mat = int(-1)
    t = wp.vec2(0.0)
    if gi >= 0:
      mat = material_id(geo.instance_material, geo.material_base_color.shape[1], worldid, gi)
      if wp.static(uv):
        if mat >= 0:
          t, _has = hit_uv(geo, worldid, hit, point, direction, mat)
    if wp.static(flex):
      if gate(geo.bits, wp.static(toggles.FLEX)) and gi == wp.static(FLEX_HIT):
        mat = geo.flex_part[hit.mesh_id].material
        if wp.static(uv):
          t = flex_uv(geo, worldid, hit, mat)
    return mat, t

  return hit_material


@specialize
def make_write_hit(f: Features):
  """write_hit(geo, out, worldid, adr, hit, origin, direction): the hit outputs of a camera ray:
  misses write 0 (semantic, position, uv, normal) and -1 (material)."""
  hit_material = _make_hit_material(f, uv=True)

  @wp.func
  @device_generic
  def write_hit[G: GeometryFields, O: OutputRich](
    # Model:
    geo: G,
    # Out:
    out: O,
    # In:
    worldid: int,
    adr: int,
    hit: Hit,
    origin: wp.vec3,
    direction: wp.vec3,
  ):
    """Writes the hit outputs of `hit` (the ray (origin, direction)'s closest hit) the word has."""
    gi = hit.instance_id
    if out_on(out.bits, wp.static(OUT_SEMANTIC)):
      cls = int(0)
      if gi == wp.static(FLEX_HIT):
        cls = out.table.semantic_flex
      elif gi != -1:
        cls = batched(out.table.semantic_id, worldid, gi)
      i32s(out, out.table.semantic)[worldid, adr] = cls
    if out_on(out.bits, wp.static(OUT_POSITION)):
      p = wp.vec3(0.0)
      if gi != -1:
        p = origin + direction * hit.dist
      put3(out, out_half(out.half, wp.static(OUT_POSITION)), out.table.position, out.table.position16, worldid, adr, p)
    if out_on(out.bits, wp.static(OUT_UV | OUT_MATERIAL)):
      mat, uv = hit_material(geo, worldid, hit, origin + direction * hit.dist, direction)
      if out_on(out.bits, wp.static(OUT_MATERIAL)):
        i32s(out, out.table.material)[worldid, adr] = mat
      if out_on(out.bits, wp.static(OUT_UV)):
        put2(out, out_half(out.half, wp.static(OUT_UV)), out.table.uv, out.table.uv16, worldid, adr, uv)
    if out_on(out.bits, wp.static(OUT_GEOMETRIC)):
      n = wp.vec3(0.0)
      if gi != -1:
        n = wp.where(wp.dot(hit.normal, direction) > 0.0, -hit.normal, hit.normal)
      put3(out, out_half(out.half, wp.static(OUT_NORMAL)), out.table.normal, out.table.normal16, worldid, adr, n)

  return write_hit


@wp.func
def emission_term(
  # In:
  surface: Surface,
  exposure: float,
  relative: int,
) -> wp.vec3:
  """The emission a shaded surface adds to its radiance, the emission output
  (`emission_radiance`)."""
  return emission_radiance(surface.emissive, exposure, relative)
