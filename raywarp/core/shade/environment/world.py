# SPDX-License-Identifier: Apache-2.0
"""Bake a World surface with the same VM and closure weights as material graphs."""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Final

import numpy as np
import warp as wp

from raywarp._base.types import TEX_LAYOUT_IDENTITY
from raywarp.core.pipeline.upload.materials import graph_arrays
from raywarp.core.post.grading.color import srgb_to_linear
from raywarp.core.shade.environment.latlong import uv_to_direction
from raywarp.core.shade.materials import graph
from raywarp.core.shade.materials.material import GraphTables
from raywarp.scene.model.shader_graph import (
  BINDING_SEMANTIC,
  BINDING_TEXTURE,
  CODE_MODE,
  CODE_OP,
  LEAF_MATERIAL,
  RAY_MASK,
  ROOT_LEAF,
  ROOT_NLEAF,
  Binding,
  GraphProgram,
  Op,
)

wp.set_module_options({"enable_backward": False, "default_grid_stride": False})

DIFFUSE_REFLECTION: Final = graph.RAY_DIFFUSE | graph.RAY_REFLECTION
DIRECTION_INPUTS: Final = (Op.POSITION, Op.OBJECT, Op.GENERATED, Op.NORMAL, Op.REFLECTION, Op.INCOMING)


@dataclasses.dataclass(frozen=True, slots=True)
class WorldImage:
  """World Image Texture source, as in the material texture pool: top-down RGBA."""

  texels: np.ndarray
  srgb: bool
  extension: int


@dataclasses.dataclass(frozen=True, slots=True)
class WorldMaps:
  """Scene-linear latlongs and a (strength basis, Light Path mask) map-row table.

  A negative map index is a zero contribution. Each sample scales the basis images by its
  Background Strength values; static contributions have basis 0 (unit gain). `direct_rgb`
  is the Cycles direct-light query (no visibility bits, unit gains) for importance sampling.
  Map rows are north to south; longitude is +X at u=0.5 and +Y at u=0.25.
  """

  images: tuple[np.ndarray, ...]
  ray_to_map: np.ndarray
  direct_rgb: np.ndarray
  uniform: bool


@wp.kernel
def _world_map(
  tables: GraphTables,
  masks: wp.array1d[int],
  scratch: wp.array3d[wp.vec4],
  width: int,
  height: int,
  start: int,
  pixels: wp.array2d[wp.vec3],
):
  lane = wp.tid()
  pixel = start + lane
  area = width * height
  x, y = pixel % width, (pixel % area) // width
  direction = uv_to_direction(wp.vec2((float(x) + 0.5) / float(width), (float(y) + 0.5) / float(height)))
  ctx = graph.ShadingPoint()
  ctx.ray_kind = masks[pixel // area]
  ctx.position = direction
  ctx.occlusion = wp.vec4(1.0)
  ctx.object_position = direction
  ctx.generated = direction
  ctx.n = -direction
  ctx.ng = -direction
  ctx.incoming = -direction
  graph.run_code(tables, 0, ctx, lane, scratch, wp.static(graph.PAGE_MAIN))
  first = tables.roots[0, wp.static(ROOT_LEAF)]
  count = tables.roots[0, wp.static(ROOT_NLEAF)]
  for leaf in range(first, first + count):
    weight = graph.leaf_weight(tables, leaf, lane, scratch)
    if weight != 0.0:
      color = graph.read_binding(tables, leaf, wp.static(int(Binding.EMISSION)), lane, scratch)
      basis = tables.leaves[leaf, wp.static(LEAF_MATERIAL)]
      pixels[basis, pixel] += wp.vec3(color[0], color[1], color[2]) * weight


def _textures(tables: GraphTables, sources: Sequence[WorldImage], device: wp.Device) -> list[wp.Texture2D]:
  """Use the shared IMAGE sampler with linear texels; the baked environment gets its own mips."""
  wrap = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.CLAMP, wp.TextureAddressMode.BORDER,
          wp.TextureAddressMode.MIRROR)
  textures = []
  for source in sources:
    texels = source.texels.astype(np.float32, copy=source.srgb)
    if source.texels.dtype == np.uint8:
      texels *= np.float32(1.0 / 255.0)
    if source.srgb:
      texels[..., :3] = srgb_to_linear(texels[..., :3])
    mode = wrap[source.extension]
    # The packet stores rows from the top; this World IMAGE uses Blender's bottom-origin vector.
    bottom_up = np.ascontiguousarray(texels[::-1])
    textures.append(wp.Texture2D(wp.array(bottom_up, dtype=float, device=device), address_mode_u=mode,
                                 address_mode_v=mode, num_mip_levels=1, device=device))
  if textures:
    tables.textures = wp.array(textures, dtype=wp.Texture2D, device=device)
    tables.tex_size = wp.array([(tex.width, tex.height) for tex in textures], dtype=wp.vec2, device=device)
    tables.tex_layout = wp.full(len(textures), TEX_LAYOUT_IDENTITY, dtype=int, device=device)
  return textures


def bake_world(
  program: GraphProgram, *, device: wp.Device, sources: Sequence[WorldImage] = (), basis_count: int = 1,
  width: int | None = None,
) -> WorldMaps:
  """Evaluate each distinct ray query and each required direction on the device."""
  if program.nmaterial != 1 or (len(program.leaves) and program.leaves[:, LEAF_MATERIAL].max() >= basis_count):
    raise ValueError("The world graph must have one root and only reference its strength basis rows")
  ops = program.code[:, CODE_OP]
  selectors = program.code[:, CODE_MODE][ops == Op.RAY_KIND] & 0xFFFF
  relevant = sum(1 << int(flag) for flag in np.unique(selectors))
  default = DIFFUSE_REFLECTION & relevant
  keys = np.arange(RAY_MASK + 1, dtype=np.int32) & relevant
  masks = [default, *(int(k) for k in np.unique(keys) if k != default)]
  rows = {key: row for row, key in enumerate(masks)}
  image_rows = program.bindings[:, BINDING_SEMANTIC] == Binding.IMAGE
  refs = program.bindings[image_rows, BINDING_TEXTURE]
  if ((refs < 0) | (refs >= len(sources))).any():
    raise ValueError("World graph references an unavailable image")
  arrays = graph_arrays(program, {}, device=device)
  tables = GraphTables()
  tables.code, tables.args, tables.params, tables.roots = arrays.code, arrays.args, arrays.params, arrays.roots
  tables.leaves, tables.weights, tables.bindings = arrays.leaves, arrays.weights, arrays.bindings
  textures = _textures(tables, sources, device)
  if width is None:
    width = 2048 if textures else 1024 if np.isin(ops, DIRECTION_INPUTS).any() else 1
  height = max(1, width // 2)
  size = len(masks) * width * height
  lane_count = min(size, graph.lanes(program.max_registers))
  scratch = wp.empty((1, max(1, program.max_registers), lane_count), dtype=wp.vec4, device=device)
  kinds = wp.array(masks, dtype=int, device=device)
  pixels = wp.zeros((basis_count, size), dtype=wp.vec3, device=device)
  for start in range(0, size, lane_count):
    wp.launch(_world_map, min(lane_count, size - start), [tables, kinds, scratch, width, height, start, pixels], device=device)
  imgs = pixels.numpy().reshape(basis_count, len(masks), height, width, 3)
  np.maximum(imgs, 0.0, out=imgs)
  images = []
  lookup = np.full((basis_count, len(masks)), -1, np.int32)
  for i, layer in enumerate(imgs):
    for j, img in enumerate(layer):
      if img.any():
        lookup[i, j] = len(images)
        images.append(np.broadcast_to(img[0, 0], (8, 16, 3)).copy() if np.all(img == img[0, 0]) else img)
  if not images:
    images.append(np.zeros((8, 16, 3), np.float32))
  direct = imgs[:, rows[0]].sum(axis=0)
  uniform = bool(np.all(direct == direct[0, 0]))
  if uniform:
    direct = direct[:1, :1].copy()
  return WorldMaps(tuple(images), lookup[:, [rows[int(k)] for k in keys]], direct, uniform)
