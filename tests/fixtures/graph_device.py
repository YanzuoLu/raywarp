"""Runs material graph programs on a Warp device for tests: the tables uploaded as they are, one
lane per shading point, and every instruction's result read back."""

from __future__ import annotations

import dataclasses

import numpy as np
import warp as wp

from raywarp._base.types import LEAF_OPTIC_COLUMNS, TEX_LAYOUT_IDENTITY, tex_affine
from raywarp.core.shade.materials import graph
from raywarp.scene.model import shader_graph as sg


def tables(program: sg.GraphProgram, device: str = "cpu", textures: list[wp.Texture2D] | None = None) -> graph.GraphTables:
  """`program`'s tables on `device` (IMAGE texture rows read as indices into `textures`)."""
  t = graph.GraphTables()
  t.code = wp.array(np.ascontiguousarray(program.code), dtype=wp.int32, device=device)
  t.args = wp.array(np.ascontiguousarray(program.args), dtype=wp.int32, device=device)
  t.params = wp.array(np.ascontiguousarray(program.params), dtype=wp.vec4, device=device)
  t.roots = wp.array(np.ascontiguousarray(program.roots), dtype=wp.int32, device=device)
  t.leaves = wp.array(np.ascontiguousarray(program.leaves).reshape(-1, 4), dtype=wp.int32, device=device)
  t.weights = wp.array(np.ascontiguousarray(program.weights).reshape(-1, 4), dtype=wp.int32, device=device)
  t.bindings = wp.array(np.ascontiguousarray(program.bindings).reshape(-1, 4), dtype=wp.int32, device=device)
  owner = np.zeros(max(len(program.leaves), 1), np.int32)
  for m, root in enumerate(program.roots.tolist()):
    owner[root[sg.ROOT_LEAF] : root[sg.ROOT_LEAF] + root[sg.ROOT_NLEAF]] = m
  t.leaf_root = wp.array(owner, dtype=wp.int32, device=device)
  texs = textures or []
  t.textures = wp.array(texs, dtype=wp.Texture2D, device=device)
  t.tex_size = wp.array([wp.vec2(tx.width, tx.height) for tx in texs] or [wp.vec2(0.0)], dtype=wp.vec2, device=device)
  t.tex_layout = wp.full(max(len(texs), 1), TEX_LAYOUT_IDENTITY, dtype=wp.int32, device=device)
  t.mesh_generated_adr = wp.empty(0, dtype=wp.int32, device=device)
  t.generated = wp.empty(0, dtype=wp.vec3, device=device)
  t.has_bump = int(any(program.has_bump(material) for material in range(program.nmaterial)))
  t.name_seed = wp.empty(0, dtype=wp.uint32, device=device)
  t.mesh_tangent_adr = wp.zeros(0, dtype=wp.vec2i, device=device)
  t.corner_tangent = wp.zeros(0, dtype=wp.vec4, device=device)
  t.mesh_object_normal_adr = wp.zeros(0, dtype=wp.int32, device=device)
  t.corner_object_normal = wp.zeros(0, dtype=wp.vec3, device=device)
  t.mesh_undisplaced_adr = wp.zeros(0, dtype=wp.int32, device=device)
  t.corner_undisplaced = wp.zeros(0, dtype=wp.vec3, device=device)
  t.instance_stretch = wp.zeros(0, dtype=wp.mat33, device=device)
  t.compact_slot = wp.zeros(0, dtype=wp.int32, device=device)
  t.object_to_baked = wp.zeros((1, 0), dtype=wp.mat33, device=device)
  t.object_to_baked_offset = wp.zeros((1, 0), dtype=wp.vec3, device=device)
  t.source_rejected = wp.empty(0, dtype=wp.int32, device=device)
  t.mesh_undisplaced_adr = wp.empty(0, dtype=wp.int32, device=device)
  t.corner_undisplaced = wp.empty(0, dtype=wp.vec3, device=device)
  # No material rows: no optics, raw inputs or leaf texel maps.
  t.optics = wp.zeros((0, LEAF_OPTIC_COLUMNS), dtype=wp.float32, device=device)
  t.raw_base_color = wp.empty((1, 0), dtype=wp.vec4, device=device)
  for name in ("specular_ior", "specular_weight", "coat_weight", "coat_ior", "raw_alpha_cutoff", "coat_roughness", "base_roughness"):
    setattr(t, name, wp.empty((1, 0), dtype=wp.float32, device=device))
  t.raw_alpha = 0
  t.leaf_affine_slot = wp.empty(0, dtype=wp.vec2i, device=device)
  t.leaf_affine = wp.empty((1, 0), dtype=tex_affine, device=device)
  t.surface_tint = wp.empty((1, 0), dtype=wp.vec3, device=device)
  return t


def unique_registers(program: sg.GraphProgram) -> sg.GraphProgram:
  """`program` (one root) with instruction i writing register i: no register is reused, so every
  result stays readable after the run."""
  code = program.code.copy()
  args = program.args.copy()
  bindings = program.bindings.copy()
  writer: dict[int, int] = {}
  for i, row in enumerate(code):
    a0, na = int(row[sg.CODE_ARG]), int(row[sg.CODE_NARG])
    args[a0 : a0 + na] = [writer[int(r)] for r in program.args[a0 : a0 + na]]
    writer[int(row[sg.CODE_DST])] = i
    row[sg.CODE_DST] = i
    if row[sg.CODE_OP] == sg.Op.IMAGE:
      bindings[int(row[sg.CODE_PARAM]), sg.BINDING_REGISTER] = i
  leaves = program.leaves.copy()
  for row in leaves:
    if row[sg.LEAF_WEIGHT] >= 0:
      row[sg.LEAF_WEIGHT] = writer[int(row[sg.LEAF_WEIGHT])]
  for b, row in enumerate(bindings):
    if row[sg.BINDING_SEMANTIC] != sg.Binding.IMAGE:
      bindings[b, sg.BINDING_REGISTER] = writer[int(row[sg.BINDING_REGISTER])]
  weights = program.weights.copy()
  for row in weights:
    if row[sg.WEIGHT_FAC] >= 0:
      row[sg.WEIGHT_FAC] = writer[int(row[sg.WEIGHT_FAC])]
  roots = program.roots.copy()
  roots[0, sg.ROOT_REGISTERS] = len(code)
  return dataclasses.replace(program, code=code, args=args, bindings=bindings, leaves=leaves, weights=weights, roots=roots)


@wp.kernel
def _run(
  tables: graph.GraphTables,
  points: wp.array1d[graph.ShadingPoint],
  root: int,
  scratch: wp.array3d[wp.vec4],
  out: wp.array2d[wp.vec4],
):
  lane = wp.tid()
  graph.eval_graph(tables, root, points[lane], lane, scratch)
  for k in range(out.shape[1]):
    out[lane, k] = scratch[0, k, lane]


def run(program: sg.GraphProgram, points: list[graph.ShadingPoint], *, root: int = 0, device: str = "cpu",
        textures: list[wp.Texture2D] | None = None) -> np.ndarray:  # fmt: skip
  """Every register of root `root` after evaluating it at each point: (points, registers, 4)."""
  nreg = max(int(program.roots[root, sg.ROOT_REGISTERS]), 1)
  t = tables(program, device, textures)
  pts = wp.array(points, dtype=graph.ShadingPoint, device=device)
  scratch = wp.zeros((graph.NPAGES, nreg, len(points)), dtype=wp.vec4, device=device)
  out = wp.zeros((len(points), nreg), dtype=wp.vec4, device=device)
  wp.launch(_run, dim=len(points), inputs=[t, pts, root, scratch, out], device=device)
  return out.numpy().astype(np.float64)


def point(
  position=(0.0, 0.0, 0.0), *, object_position=None, generated=None, n=(0.0, 0.0, 1.0), ng=None, incoming=(0.0, 0.0, 1.0),
  uv0=(0.0, 0.0), uv1=(0.0, 0.0), camera=(0.0, 0.0, 1.0), window=(0.5, 0.5, 0.0), tangent=(1.0, 0.0, 0.0),
  bitangent=(0.0, 1.0, 0.0), ray_kind=1, object_normal=(0.0, 0.0, 1.0), tangent0=(0.0, 0.0, 0.0, 0.0),
  tangent1=(0.0, 0.0, 0.0, 0.0), object_linear=None,
) -> graph.ShadingPoint:  # fmt: skip
  """A shading point with identity frames (unset coordinates follow `position`; no tangents)."""
  p = graph.ShadingPoint()
  p.position = wp.vec3(*position)
  p.object_position = wp.vec3(*(position if object_position is None else object_position))
  p.generated = wp.vec3(*(position if generated is None else generated))
  p.generated_primitive = True
  p.generated_scale = wp.vec3(1.0)
  p.generated_offset = wp.vec3(0.0)
  p.n = wp.vec3(*n)
  p.ng = wp.vec3(*(n if ng is None else ng))
  p.tangent = wp.vec3(*tangent)
  p.bitangent = wp.vec3(*bitangent)
  p.incoming = wp.vec3(*incoming)
  p.camera = wp.vec3(*camera)
  p.window = wp.vec3(*window)
  p.resolution = wp.vec2(64.0, 48.0)
  p.uv0 = wp.vec2(*uv0)
  p.uv1 = wp.vec2(*uv1)
  eye = wp.mat44(*np.eye(4).ravel())
  p.object_to_world = eye
  p.world_to_object = eye
  p.world_to_camera = eye
  p.projection = eye
  p.ray_kind = ray_kind
  p.object_normal = wp.vec3(*object_normal)
  p.tangent0 = wp.vec4(*tangent0)
  p.tangent1 = wp.vec4(*tangent1)
  p.object_linear = wp.mat33(*np.ravel(np.eye(3) if object_linear is None else object_linear))
  return p
