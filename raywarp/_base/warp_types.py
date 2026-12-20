"""Warp-backed struct and matrix types shared across the renderer's kernels and host uploads.

Kept separate from `raywarp._base.types` so pure-Python modules (`raywarp.settings`,
`raywarp.scene`, `raywarp.cli`) can import enums and constants without triggering `import warp`.
Re-exported lazily from `raywarp._base.types` via PEP 562 `__getattr__`.
"""

from __future__ import annotations

import warp as wp

# A 2D affine map (2 x 3): texture coordinates of a mesh instance's UVs, uv' = M (u, v, 1).
uv_xform = wp.types.matrix(shape=(2, 3), dtype=wp.float32)


@wp.struct
class MeshAdr:
  """Where mesh m's rows start in the shared mesh pools (`Meshes.adr`, one entry per mesh: one
  launch-parameter array instead of five), plus per-mesh affine decode ranges for int16 UVs.

  Attributes:
    vert: its first vertex (`mesh_vert`); face: its first triangle (`mesh_face` and the corner
      tables aligned with it); normal: its first normal (`mesh_normal`, -1: none); color: its
      first vertex color (`mesh_color`, -1: none); texcoord: its first UV (`mesh_texcoord`, -1:
      none); uv_range / uv1_range: `(u_center, v_center, u_scale, v_scale)` for UV sets 0 and 1.
  """

  vert: wp.int32
  face: wp.int32
  normal: wp.int32
  color: wp.int32
  texcoord: wp.int32
  uv_range: wp.vec4
  uv1_range: wp.vec4


@wp.struct
class MaterialUvMapping:
  """Authored mesh UV set and residual affine transform of one material."""

  uv_set: int
  xform: uv_xform


# A material's texel map of one texture role (2 x 4 rows: scale, bias):
# texel' = scale * texel + bias per channel (`material.tex_affine`: tints, UsdUVTexture scale
# / bias, occlusion strength, normal scale, emissive color, contrast; the core textures hold only
# the selected channels). Texture variation without copies is one vec4 per material
# (`material.tex_variation`: u offset, v offset, UV rotation [rad] about the texture's center, hue
# rotation [rad] of the color roles), per material or per world
# (`PerWorld(material=["tex_variation"])`, `rw.randomize`).
tex_affine = wp.types.matrix(shape=(2, 4), dtype=wp.float32)
