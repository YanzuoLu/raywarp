"""`SceneOptions` and `MeshLod`: the options every adapter's scene shares (`rw.SceneOptions`)."""

from __future__ import annotations

import dataclasses
import math
from typing import Final, final

import numpy as np

from raywarp.core.pipeline.textures.formats import DEFAULT_STORAGE, TextureStorage


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class MeshLod:
  """Optional load-time mesh simplification and spatial cache reordering (`SceneOptions.mesh_lod`).

  Attributes:
    ratio: target fraction of triangles to keep in `(0, 1]` (1.0 disables decimation and applies
      only spatial/vertex-cache reordering when `reorder=True`).
    max_error: optional upper bound on vertex displacement relative to each mesh's bounding-box
      diagonal (None: no cap beyond `ratio`).
    min_triangles: meshes with fewer triangles than this threshold skip decimation (still reordered
      when `reorder=True`).
    preserve_border: preserve open boundaries and UV/normal seam edges during decimation.
    reorder: spatially reorder triangles (30-bit Morton centroid Z-order) and vertices (first-use
      order) for BVH and L2 cache locality.
  """

  ratio: float = 1.0
  max_error: float | None = None
  min_triangles: int = 256
  preserve_border: bool = True
  reorder: bool = True

  def __post_init__(self) -> None:
    """Validates every field (TypeError / ValueError naming the field)."""
    if isinstance(self.ratio, bool) or not isinstance(self.ratio, (int, float, np.integer, np.floating)):
      raise TypeError(f"MeshLod.ratio must be a float in (0, 1], got {self.ratio!r}")
    ratio = float(self.ratio)
    if not (math.isfinite(ratio) and 0.0 < ratio <= 1.0):
      raise ValueError(f"MeshLod.ratio must be finite in (0, 1], got {ratio}")
    object.__setattr__(self, "ratio", ratio)
    if self.max_error is not None:
      if isinstance(self.max_error, bool) or not isinstance(self.max_error, (int, float, np.integer, np.floating)):
        raise TypeError(f"MeshLod.max_error must be a positive float or None, got {self.max_error!r}")
      err = float(self.max_error)
      if not (math.isfinite(err) and err > 0.0):
        raise ValueError(f"MeshLod.max_error must be finite and > 0, got {err}")
      object.__setattr__(self, "max_error", err)
    if isinstance(self.min_triangles, bool) or not isinstance(self.min_triangles, (int, np.integer)):
      raise TypeError(f"MeshLod.min_triangles must be an int >= 4, got {self.min_triangles!r}")
    min_tris = int(self.min_triangles) if isinstance(self.min_triangles, np.integer) else self.min_triangles
    if min_tris < 4:
      raise ValueError(f"MeshLod.min_triangles must be >= 4, got {min_tris}")
    object.__setattr__(self, "min_triangles", min_tris)
    for name in ("preserve_border", "reorder"):
      val = getattr(self, name)
      if isinstance(val, np.bool_):
        object.__setattr__(self, name, bool(val))
      elif not isinstance(val, bool):
        raise TypeError(f"MeshLod.{name} must be a bool, got {val!r}")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class SceneOptions:
  """How a source becomes a GpuScene, the same for every adapter (`rw.<adapter>.scene`,
  `rw.upload`); what is specific to one source is that adapter's `Options`.

  Attributes:
    textures: how the material textures are stored (`TextureStorage`; the default stores 8-bit
      color as 8-bit sRGB on CUDA, `EXACT_STORAGE` keeps every texel). Its `max_size` is the one
      texture size cap: adapters that decode images (USD, Newton) decode at most that side, and
      the upload stores at most that side.
    emissive_lights: fit the panel lights of emissive surfaces (`scene.lighting.emissive`; a
      renderer switches them with `lighting.emissive_lights`). None: the source format's convention
      (`fit_emissive`): fitted for host scenes (USD, Newton: an emissive surface's radiance
      lights the scene), not for MuJoCo models, whose emission lights nothing (an explicit True
      raises there). False skips the fit: for scenes only ever rendered with
      `lighting.emissive_lights=False`, the setting then has no panels to switch.
    env_sun: cut the sun out of every lighting environment map that has one and light it as a
      directional light with shadow rays and its disc's size, on in the worlds that show its map
      (`env.id`), turned by their `env.yaw` and scaled by their `env.intensity`; the map keeps
      the rest of the light (energy conserved), the background draws the disc back over it. A
      sun is the connected region of texels above 50 x the map's median radiance around its
      brightest texel, within 5 degrees of its centre, holding at least 30 % of the irradiance
      of a surface facing it (`latlong.extract_sun`): sunny skies have one, overcast skies and
      studios with several softboxes none. Every adapter (USD DomeLight, MuJoCo image lights
      and `Lighting.envmap`, glTF and host `Environment` records). A rendering decision: the
      sun is no light of the light tables. False keeps the sun in the map (lit by the SH /
      prefiltered map and the GI, shadowed only by their occlusion), the upload-time switch (a
      run-time one would keep a second copy of every map, its prefiltered stack and SH).
    env_lobes: number of dominant HDRI sun/light lobes extracted per environment map in `[1, 4]`.
    mesh_lod: optional load-time mesh simplification & spatial cache reordering (`MeshLod`).
    prepare_material_swaps: when merging static meshes, keep each instance's own transform if
      any material reads a source object frame. Set before uploading a scene to be used with
      a per-world `instance.material` table; it does not itself declare the table.
    affine_mesh_poses: keep a mesh's entire linear transform in its pose, including shear and
      non-uniform scale. Copies share the same mesh and can take new affine poses per world.
      For host scenes on the software traversal, without static mesh merging.

  Raises:
    TypeError: for invalid option types.
  """

  textures: TextureStorage = DEFAULT_STORAGE
  emissive_lights: bool | None = None
  env_sun: bool = True
  env_lobes: int = 1
  fold_constant_textures: bool = True
  merge_static_meshes: bool = False
  morton_reorder: bool = True
  mesh_lod: MeshLod | None = None
  prepare_material_swaps: bool = False
  affine_mesh_poses: bool = False

  def __post_init__(self) -> None:
    """Checks the field types; stores a NumPy bool as the Python bool (`fit_emissive` compares
    with `is`)."""
    if not isinstance(self.textures, TextureStorage):
      raise TypeError(f"SceneOptions.textures must be a TextureStorage, got {type(self.textures).__name__}")
    for name in (
      "emissive_lights",
      "env_sun",
      "fold_constant_textures",
      "merge_static_meshes",
      "morton_reorder",
      "prepare_material_swaps",
      "affine_mesh_poses",
    ):
      value = getattr(self, name)
      if isinstance(value, np.bool_):
        object.__setattr__(self, name, bool(value))
      elif not (isinstance(value, bool) or (value is None and name == "emissive_lights")):
        raise TypeError(
          f"SceneOptions.{name} must be True or False{' or None' if name == 'emissive_lights' else ''}, got {value!r}"
        )
    if isinstance(self.env_lobes, bool) or not isinstance(self.env_lobes, (int, np.integer)):
      raise TypeError(f"SceneOptions.env_lobes must be an int in [1, 4], got {self.env_lobes!r}")
    lobes = int(self.env_lobes) if isinstance(self.env_lobes, np.integer) else self.env_lobes
    if not 1 <= lobes <= 4:
      raise ValueError(f"SceneOptions.env_lobes must be in [1, 4], got {lobes}")
    object.__setattr__(self, "env_lobes", lobes)
    if self.affine_mesh_poses and self.merge_static_meshes:
      raise ValueError("Affine mesh poses cannot be merged into static meshes")
    if self.mesh_lod is not None and not isinstance(self.mesh_lod, MeshLod):
      raise TypeError(f"SceneOptions.mesh_lod must be a MeshLod or None, got {type(self.mesh_lod).__name__}")

  @property
  def fit_emissive(self) -> bool:
    """Whether a host scene's upload fits emissive panel lights (`emissive_lights`, None: yes)."""
    return self.emissive_lights is not False

  @property
  def max_texture_size(self) -> int | None:
    """The texture size cap of image decoding (None: no cap)."""
    return self.textures.max_size or None


# The default options (a shared immutable value: argument defaults).
DEFAULT_SCENE_OPTIONS: Final = SceneOptions()
