"""Material node graphs: fixed-layout instruction tables evaluated at every shading point.

A material with a graph shades as a weighted set of leaves. Each leaf is an ordinary material row
(no graph of its own) whose inputs some graph values override (`Binding`); each leaf's weight is the
product of the Mix Shader factors on its path from the surface output (an Add Shader weighs both
sides 1). The device runs one shared interpreter over the tables (no kernel per graph, the table
sizes are run-time data), so view-dependent inputs (Camera, Window, Reflection, Incoming, Layer
Weight, Fresnel) are recomputed at every hit and nothing is baked into vertices.

`GraphProgram` holds seven tables, every one C-contiguous little-endian, offsets are row numbers:

  code      i32[N, 8]  one instruction per output socket: op, result width (1 / 3 / 4), dst
                       register, first arg, arg count, first param row, param rows, mode. Mode
                       bits 0-15: the sub-operation (Blender 5.2 DNA value), 16-23: the output
                       socket, 24-31: options (`OPTION_*`).
  args      i32[A]     the source register of each input, in the fixed Blender 5.2 input order of
                       the op (`SIGNATURES`); unlinked inputs read a CONST instruction; the enum
                       fields past the sub-operation follow as CONST inputs, in DNA field order.
  params    f32[P, 4]  constants: color RGBA, scalar x, vector xyz0, matrices by row, a color ramp
                       as alternating position / color rows. Integers (texture rows, UV sets)
                       live in `bindings` or the mode, never in float bits. The rows of an
                       instruction marked `OPTION_VARIABLE` may be written between frames.
  roots     i32[M, 8]  per material: first code row, code rows, peak registers, first leaf, leaf
                       count, first weight row, weight rows, volume binding row (-1: none). A
                       material without a graph has 0 code rows.
  leaves    i32[L, 4]  base material row (a material without a graph), first binding, binding
                       count, weight register (-1: weight 1).
  weights   i32[W, 4]  the shader tree in post-order, root last: kind (`WeightKind`), left, right,
                       factor register (-1: none). A LEAF row's left is its leaf row; MIX / ADD rows
                       name their children's rows. A shader reached twice is expanded once per
                       path (one leaf per path, in input order); its values are shared.
  bindings  i32[B, 4]  semantic (`Binding`), source register, texture row (-1), extra index (-1).
                       A volume is the contiguous run SIGMA_A, SIGMA_S, G, VOLUME_EMISSION in
                       per-metre units. Each material owns one run of rows, in root order: one
                       IMAGE row per IMAGE instruction (in instruction order), its leaves' rows (in
                       leaf order), then its volume run (`GraphProgram.segment`).

An IMAGE instruction names its texture by row: its first param column is the absolute row b of its
own IMAGE binding [IMAGE, dst, texture row, UV set] and its param row count is 0. That row only
describes the instruction (it keeps no register alive and is no leaf output). Concatenating whole
programs adds the bindings base to b; any other rearrangement maps old binding rows to new ones,
and b follows that map alone.

Units and coordinates (Blender 5.2 conventions, metres, Z up): POSITION world position; OBJECT the
instance-local position; GENERATED the mesh's original coordinates normalized by its bounding box
to [0, 1] (a flat axis reads 0.5), the default coordinate of the procedural textures; UV the
(u, v, 0) of UV set 0 or 1, origin at the image's bottom-left; NORMAL the world shading normal
(sub 1: object space, sub 2: the true geometric normal); CAMERA the camera-space position, x right,
y up, z forward (Cycles' camera space); WINDOW the (x, y, 0) normalized device coordinates of the
render camera, origin bottom-left; REFLECTION 2 (N.I) N - I; INCOMING I, the unit direction back
to the viewer; NORMAL_MAP the Normal Map node's world normal on the viewer's side (sub: the space,
its param row: tangent UV set, invert green, use original base); OCCLUSION the unoccluded share of
cosine rays around the shading normal, 1 for shadow rays and the world. Mapping rotations are XYZ
Euler radians. Colors are linear Rec.709, alpha unread by every op (an implicit vector / color conversion
is a plain copy). Emission bindings are radiance
in the units of `Material.emission_color` x `emission_luminance` [nits]; volume coefficients are
per metre; thin-film thickness is in micrometres.

`GraphBuilder` compiles a node DAG into one material's program: it merges equal nodes socket by
socket, folds the closed-form ops of constant inputs, keeps only what the bindings and weights read
(disconnected nodes never run), orders instructions in post-order and gives each result the lowest
free register, freeing a register after its last read; bindings and leaf weights stay live to the
end. `concatenate` relocates per-material programs into the scene's tables.
"""

from __future__ import annotations

import dataclasses
import enum
import math
from collections.abc import Hashable, Mapping, Sequence
from typing import Final

import numpy as np
import numpy.typing as npt

# Every table's dtype: little-endian, C-contiguous.
I32: Final = np.dtype("<i4")
F32: Final = np.dtype("<f4")

# Light Path query bits. `ray_kind.flag` below gives the corresponding bit indices.
RAY_CAMERA: Final = 1 << 0
RAY_SHADOW: Final = 1 << 1
RAY_DIFFUSE: Final = 1 << 2
RAY_GLOSSY: Final = 1 << 3
RAY_SINGULAR: Final = 1 << 4
RAY_REFLECTION: Final = 1 << 5
RAY_TRANSMISSION: Final = 1 << 6
RAY_MASK: Final = (RAY_TRANSMISSION << 1) - 1


class Op(enum.IntEnum):
  """Instruction op codes (`GraphProgram.code[:, CODE_OP]`)."""

  CONST = 0
  POSITION = 1
  OBJECT = 2
  GENERATED = 3
  UV = 4
  NORMAL = 5
  CAMERA = 6
  WINDOW = 7
  REFLECTION = 8
  INCOMING = 9
  MAPPING = 10
  MATH = 11
  VECTOR_MATH = 12
  SEPARATE = 13
  COMBINE = 14
  RAMP = 15
  MIX_COLOR = 16
  IMAGE = 17
  NOISE = 18
  WAVE = 19
  CHECKER = 20
  GRADIENT = 21
  VORONOI = 22
  LAYER_WEIGHT = 23
  FRESNEL = 24
  DOT = 25
  COLOR_TO_SCALAR = 26
  SPLAT = 27
  TANGENT = 28
  CLAMP01 = 29
  ONE_MINUS = 30
  MUL = 31
  RAY_KIND = 32
  NORMAL_MAP = 37
  MAP_RANGE = 64
  WHITE_NOISE = 65
  BRICK = 66
  VECTOR_ROTATE = 67
  CAMERA_DATA = 68
  BACKFACING = 69
  OBJECT_RANDOM = 70
  ATTRIBUTE = 71
  RAMP_TABLE = 72
  BUMP_NORMAL = 73
  OFFSET_COORD = 74
  AFFINE = 75
  VECTOR_TRANSFORM = 76
  OCCLUSION = 77


class Binding(enum.IntEnum):
  """What a binding row feeds (`GraphProgram.bindings[:, BINDING_SEMANTIC]`)."""

  BASE_COLOR = 0
  ROUGHNESS = 1
  METALNESS = 2
  ALPHA = 3
  TRANSMISSION = 4
  EMISSION = 5
  IOR = 6
  NORMAL = 7
  COAT = 8
  TANGENT = 9
  HEIGHT = 10
  STRENGTH = 11
  DISTANCE = 12
  FILTER_WIDTH = 13
  INVERT = 14
  OBJECT_SPACE = 15
  INPUT_NORMAL = 16
  COAT_NORMAL = 17
  COAT_ROUGHNESS = 18
  FILM_WEIGHT = 20
  FILM_THICKNESS_UM = 21
  FILM_IOR = 22
  COAT_TANGENT = 23
  COAT_ANISOTROPY = 24
  DISPERSION_SCALE = 25
  ABBE = 26
  SUBSURFACE_G = 27
  SUBSURFACE_RADIUS_M = 28
  SUBSURFACE_COLOR = 29
  SIGMA_A = 30
  SIGMA_S = 31
  G = 32
  VOLUME_EMISSION = 33
  IMAGE = 40


class SurfaceKind(enum.IntEnum):
  """An authored shader leaf, independent of the renderer's lobe-selection strategy."""

  PRINCIPLED = 0
  DIFFUSE = 1
  GLOSSY = 2
  GLASS = 3
  REFRACTION = 4
  TRANSLUCENT = 5
  TRANSPARENT = 6
  EMISSION = 7
  HAIR = 8


class WeightKind(enum.IntEnum):
  """Shader-tree row kinds (`GraphProgram.weights[:, WEIGHT_KIND]`)."""

  LEAF = 0
  MIX = 1
  ADD = 2


# Column indices.
CODE_OP, CODE_WIDTH, CODE_DST, CODE_ARG, CODE_NARG, CODE_PARAM, CODE_NPARAM, CODE_MODE = range(8)
ROOT_CODE, ROOT_NCODE, ROOT_REGISTERS, ROOT_LEAF, ROOT_NLEAF, ROOT_WEIGHT, ROOT_NWEIGHT, ROOT_VOLUME = range(8)
LEAF_MATERIAL, LEAF_BINDING, LEAF_NBINDING, LEAF_WEIGHT = range(4)
WEIGHT_KIND, WEIGHT_LEFT, WEIGHT_RIGHT, WEIGHT_FAC = range(4)
BINDING_SEMANTIC, BINDING_REGISTER, BINDING_TEXTURE, BINDING_EXTRA = range(4)
# Table widths.
CODE_WIDTH_COLUMNS: Final = 8
ROOT_COLUMNS: Final = 8
LEAF_COLUMNS: Final = 4
WEIGHT_COLUMNS: Final = 4
BINDING_COLUMNS: Final = 4
# The interface version of the tables (a reader refuses others).
GRAPH_VERSION: Final = 1
# The table names, in `GraphProgram` field order (`.rayw` / packet keys `graph_<name>`).
TABLES: Final = ("code", "args", "params", "roots", "leaves", "weights", "bindings")
# Mode layout.
MODE_SUB_BITS: Final = 16
MODE_OUTPUT_SHIFT: Final = 16
MODE_OPTION_SHIFT: Final = 24
# Options (mode bits 24-31): Math's "Clamp"; param rows that change between frames.
OPTION_CLAMP: Final = 1
OPTION_VARIABLE: Final = 2
# The volume binding run, in order.
VOLUME_SEMANTICS: Final = (Binding.SIGMA_A, Binding.SIGMA_S, Binding.G, Binding.VOLUME_EMISSION)
# The bindings each leaf may carry (the leaf's own surface: everything but IMAGE and the volume).
LEAF_SEMANTICS: Final = frozenset(Binding) - {Binding.IMAGE, *VOLUME_SEMANTICS}
# Result width of each binding (1: scalar, 3: vector or color).
BINDING_WIDTH: Final = {
  **dict.fromkeys(Binding, 1),
  Binding.BASE_COLOR: 3,
  Binding.EMISSION: 3,
  Binding.NORMAL: 3,
  Binding.TANGENT: 3,
  Binding.INPUT_NORMAL: 3,
  Binding.COAT_NORMAL: 3,
  Binding.COAT_TANGENT: 3,
  Binding.SUBSURFACE_RADIUS_M: 3,
  Binding.SUBSURFACE_COLOR: 3,
  Binding.SIGMA_A: 3,
  Binding.SIGMA_S: 3,
  Binding.VOLUME_EMISSION: 3,
  Binding.IMAGE: 4,
}


class GraphError(ValueError):
  """An invalid or unsupported graph program: the message names the material, the row and the
  fix."""


# The fixed name -> number tables of every enum the instructions carry: the Blender 5.2 RNA
# identifier -> its DNA value (`ENUMS["math.operation"]["ADD"] == 0`).
ENUMS: Final[Mapping[str, Mapping[str, int]]] = {
  "math.operation": {
    name: i
    for i, name in enumerate(
      (
        "ADD",
        "SUBTRACT",
        "MULTIPLY",
        "DIVIDE",
        "SINE",
        "COSINE",
        "TANGENT",
        "ARCSINE",
        "ARCCOSINE",
        "ARCTANGENT",
        "POWER",
        "LOGARITHM",
        "MINIMUM",
        "MAXIMUM",
        "ROUND",
        "LESS_THAN",
        "GREATER_THAN",
        "MODULO",
        "ABSOLUTE",
        "ARCTAN2",
        "FLOOR",
        "CEIL",
        "FRACT",
        "SQRT",
        "INVERSE_SQRT",
        "SIGN",
        "EXPONENT",
        "RADIANS",
        "DEGREES",
        "SINH",
        "COSH",
        "TANH",
        "TRUNC",
        "SNAP",
        "WRAP",
        "COMPARE",
        "MULTIPLY_ADD",
        "PINGPONG",
        "SMOOTH_MIN",
        "SMOOTH_MAX",
        "FLOORED_MODULO",
      )
    )
  },
  "vector_math.operation": {
    name: i
    for i, name in enumerate(
      (
        "ADD",
        "SUBTRACT",
        "MULTIPLY",
        "DIVIDE",
        "CROSS_PRODUCT",
        "PROJECT",
        "REFLECT",
        "DOT_PRODUCT",
        "DISTANCE",
        "LENGTH",
        "SCALE",
        "NORMALIZE",
        "SNAP",
        "FLOOR",
        "CEIL",
        "MODULO",
        "FRACTION",
        "ABSOLUTE",
        "MINIMUM",
        "MAXIMUM",
        "WRAP",
        "SINE",
        "COSINE",
        "TANGENT",
        "REFRACT",
        "FACEFORWARD",
        "MULTIPLY_ADD",
        "POWER",
        "SIGN",
        "ROUND",
      )
    )
  },
  "mapping.vector_type": {"POINT": 0, "TEXTURE": 1, "VECTOR": 2, "NORMAL": 3},
  "combsep.mode": {"RGB": 0, "HSV": 1, "HSL": 2},
  "map_range.interpolation": {"LINEAR": 0, "STEPPED": 1, "SMOOTHSTEP": 2, "SMOOTHERSTEP": 3},
  "vector_rotate.rotation_type": {"AXIS_ANGLE": 0, "X_AXIS": 1, "Y_AXIS": 2, "Z_AXIS": 3, "EULER_XYZ": 4},
  "attribute.kind": {"FLOAT": 0, "FLOAT2": 1, "FLOAT3": 2, "FLOAT4": 3},
  "vector_transform.vector_type": {"VECTOR": 0, "POINT": 1, "NORMAL": 2},
  "vector_transform.space": {"WORLD": 0, "OBJECT": 1, "CAMERA": 2},
  "color_ramp.interpolation": {"LINEAR": 0, "EASE": 1, "B_SPLINE": 2, "CARDINAL": 3, "CONSTANT": 4},
  "color_ramp.color_mode": {"RGB": 0, "HSV": 1, "HSL": 2},
  "color_ramp.hue_interpolation": {"NEAR": 0, "FAR": 1, "CW": 2, "CCW": 3},
  "mix.blend_type": {
    name: i
    for i, name in enumerate(
      (
        "MIX",
        "ADD",
        "MULTIPLY",
        "SUBTRACT",
        "SCREEN",
        "DIVIDE",
        "DIFFERENCE",
        "DARKEN",
        "LIGHTEN",
        "OVERLAY",
        "DODGE",
        "BURN",
        "HUE",
        "SATURATION",
        "VALUE",
        "COLOR",
        "SOFT_LIGHT",
        "LINEAR_LIGHT",
        "EXCLUSION",
      )
    )
  },
  "mix.data_type": {"FLOAT": 0, "VECTOR": 1, "RGBA": 2},
  "mix.factor_mode": {"UNIFORM": 0, "NON_UNIFORM": 1},
  "image.interpolation": {"Linear": 0, "Closest": 1, "Cubic": 2, "Smart": 3},
  "image.projection": {"FLAT": 0, "BOX": 1, "SPHERE": 2, "TUBE": 3},
  "image.extension": {"REPEAT": 0, "EXTEND": 1, "CLIP": 2, "MIRROR": 3},
  "noise.noise_type": {"MULTIFRACTAL": 0, "FBM": 1, "HYBRID_MULTIFRACTAL": 2, "RIDGED_MULTIFRACTAL": 3, "HETERO_TERRAIN": 4},
  "noise.noise_dimensions": {"1D": 1, "2D": 2, "3D": 3, "4D": 4},
  "wave.wave_type": {"BANDS": 0, "RINGS": 1},
  "wave.bands_direction": {"X": 0, "Y": 1, "Z": 2, "DIAGONAL": 3},
  "wave.rings_direction": {"X": 0, "Y": 1, "Z": 2, "SPHERICAL": 3},
  "wave.wave_profile": {"SIN": 0, "SAW": 1, "TRI": 2},
  "gradient.gradient_type": {
    "LINEAR": 0,
    "QUADRATIC": 1,
    "EASING": 2,
    "DIAGONAL": 3,
    "RADIAL": 4,
    "QUADRATIC_SPHERE": 5,
    "SPHERICAL": 6,
  },
  "voronoi.feature": {"F1": 0, "F2": 1, "SMOOTH_F1": 2, "DISTANCE_TO_EDGE": 3, "N_SPHERE_RADIUS": 4},
  "voronoi.voronoi_dimensions": {"1D": 1, "2D": 2, "3D": 3, "4D": 4},
  "voronoi.distance": {"EUCLIDEAN": 0, "MANHATTAN": 1, "CHEBYCHEV": 2, "MINKOWSKI": 3},
  "color_to_scalar.kind": {"COLOR": 0, "VECTOR": 1},
  "normal.space": {"WORLD": 0, "OBJECT": 1, "TRUE": 2},
  "tangent.axis": {"TANGENT": 0, "BITANGENT": 1},
  "normal_map.space": {"TANGENT": 0, "OBJECT": 1, "WORLD": 2, "BLENDER_OBJECT": 3, "BLENDER_WORLD": 4},
  "ray_kind.flag": {
    "Is Camera Ray": 0,
    "Is Shadow Ray": 1,
    "Is Diffuse Ray": 2,
    "Is Glossy Ray": 3,
    "Is Singular Ray": 4,
    "Is Reflection Ray": 5,
    "Is Transmission Ray": 6,
  },
}


@dataclasses.dataclass(frozen=True, slots=True)
class Signature:
  """The fixed operand layout of one op.

  Attributes:
    inputs: (Blender 5.2 socket identifier, width) of each input, in arg order; then `enums`.
    outputs: (socket identifier, width) of each output socket (the mode's output field).
    sub: the `ENUMS` table of the sub-operation (None: sub 0).
    enums: the `ENUMS` tables of the enum fields appended as CONST args, in DNA field order.
    flags: the boolean DNA fields appended as CONST args (0 / 1) after `enums`.
    params: param rows (-1: any count of 2-row ramp stops).
  """

  inputs: tuple[tuple[str, int], ...]
  outputs: tuple[tuple[str, int], ...]
  sub: str | None = None
  enums: tuple[str, ...] = ()
  flags: tuple[str, ...] = ()
  params: int = 0

  @property
  def nargs(self) -> int:
    """The args of every instruction of this op."""
    return len(self.inputs) + len(self.enums) + len(self.flags)


_V3: Final = (("Vector", 3),)
SIGNATURES: Final[Mapping[Op, Signature]] = {
  Op.CONST: Signature((), (("Value", 4),), params=1),
  Op.POSITION: Signature((), _V3),
  Op.OBJECT: Signature((), _V3),
  Op.GENERATED: Signature((), _V3),
  Op.UV: Signature((), _V3),  # sub: the UV set (0 / 1)
  Op.NORMAL: Signature((), _V3, sub="normal.space"),
  Op.CAMERA: Signature((), _V3),
  Op.WINDOW: Signature((), _V3),
  Op.REFLECTION: Signature((), _V3),
  Op.INCOMING: Signature((), _V3),
  Op.MAPPING: Signature((("Vector", 3), ("Location", 3), ("Rotation", 3), ("Scale", 3)), _V3, sub="mapping.vector_type"),
  Op.MATH: Signature((("Value", 1), ("Value_001", 1), ("Value_002", 1)), (("Value", 1),), sub="math.operation"),
  Op.VECTOR_MATH: Signature(
    (("Vector", 3), ("Vector_001", 3), ("Vector_002", 3), ("Scale", 1)),
    (("Vector", 3), ("Value", 1)),
    sub="vector_math.operation",
  ),
  Op.SEPARATE: Signature((("Vector", 3),), (("X", 1), ("Y", 1), ("Z", 1)), sub="combsep.mode"),
  Op.COMBINE: Signature((("X", 1), ("Y", 1), ("Z", 1)), (("Vector", 3),), sub="combsep.mode"),
  Op.RAMP: Signature(
    (("Fac", 1),),
    (("Color", 4), ("Alpha", 1)),
    sub="color_ramp.interpolation",
    enums=("color_ramp.color_mode", "color_ramp.hue_interpolation"),
    params=-1,
  ),
  Op.MIX_COLOR: Signature(
    (("Factor", 3), ("A", 4), ("B", 4)),
    (("Result", 4),),
    sub="mix.blend_type",
    enums=("mix.data_type", "mix.factor_mode"),
    flags=("clamp_factor", "clamp_result"),
  ),
  Op.IMAGE: Signature(
    (("Vector", 3), ("Blend", 1)),
    (("Color", 4), ("Alpha", 1)),
    sub="image.interpolation",
    enums=("image.projection", "image.extension"),
    flags=("unassociate_alpha", "srgb"),
  ),
  Op.NOISE: Signature(
    (
      ("Vector", 3),
      ("W", 1),
      ("Scale", 1),
      ("Detail", 1),
      ("Roughness", 1),
      ("Lacunarity", 1),
      ("Offset", 1),
      ("Gain", 1),
      ("Distortion", 1),
    ),
    (("Fac", 1), ("Color", 4)),
    sub="noise.noise_type",
    enums=("noise.noise_dimensions",),
    flags=("normalize",),
  ),
  Op.WAVE: Signature(
    (
      ("Vector", 3),
      ("Scale", 1),
      ("Distortion", 1),
      ("Detail", 1),
      ("Detail Scale", 1),
      ("Detail Roughness", 1),
      ("Phase Offset", 1),
    ),
    (("Color", 4), ("Fac", 1)),
    sub="wave.wave_type",
    enums=("wave.bands_direction", "wave.rings_direction", "wave.wave_profile"),
  ),
  Op.CHECKER: Signature((("Vector", 3), ("Color1", 4), ("Color2", 4), ("Scale", 1)), (("Color", 4), ("Fac", 1))),
  Op.GRADIENT: Signature((("Vector", 3),), (("Color", 4), ("Fac", 1)), sub="gradient.gradient_type"),
  Op.VORONOI: Signature(
    (
      ("Vector", 3),
      ("W", 1),
      ("Scale", 1),
      ("Detail", 1),
      ("Roughness", 1),
      ("Lacunarity", 1),
      ("Smoothness", 1),
      ("Exponent", 1),
      ("Randomness", 1),
    ),
    (("Distance", 1), ("Color", 4), ("Position", 3), ("W", 1), ("Radius", 1)),
    sub="voronoi.feature",
    enums=("voronoi.voronoi_dimensions", "voronoi.distance"),
    flags=("normalize",),
  ),
  Op.LAYER_WEIGHT: Signature((("Blend", 1), ("Normal", 3)), (("Fresnel", 1), ("Facing", 1))),
  Op.FRESNEL: Signature((("IOR", 1), ("Normal", 3)), (("Fac", 1),)),
  Op.DOT: Signature((("A", 3), ("B", 3)), (("Value", 1),)),
  Op.COLOR_TO_SCALAR: Signature((("Color", 4),), (("Value", 1),), sub="color_to_scalar.kind", params=1),
  Op.SPLAT: Signature((("Value", 1),), (("Vector", 4),)),
  Op.TANGENT: Signature((), _V3, sub="tangent.axis"),
  Op.CLAMP01: Signature((("Value", 4),), (("Value", 4),)),
  Op.ONE_MINUS: Signature((("Value", 4),), (("Value", 4),)),
  Op.MUL: Signature((("A", 4), ("B", 4)), (("Value", 4),)),
  Op.RAY_KIND: Signature((), (("Value", 1),), sub="ray_kind.flag"),
  # params: one row (tangent UV set, invert green, use original base, 0).
  Op.NORMAL_MAP: Signature((("Color", 4), ("Strength", 1)), (("Normal", 3),), sub="normal_map.space", params=1),
  Op.MAP_RANGE: Signature(
    (("Value", 3), ("From Min", 3), ("From Max", 3), ("To Min", 3), ("To Max", 3), ("Steps", 3)),
    (("Result", 1), ("Vector", 3)), sub="map_range.interpolation", flags=("clamp",),
  ),
  Op.WHITE_NOISE: Signature((("Vector", 3), ("W", 1)), (("Value", 1), ("Color", 4)), sub="noise.noise_dimensions"),
  Op.BRICK: Signature(
    (("Vector", 3), ("Color1", 4), ("Color2", 4), ("Mortar", 4), ("Scale", 1), ("Mortar Size", 1),
     ("Mortar Smooth", 1), ("Bias", 1), ("Brick Width", 1), ("Row Height", 1)),
    (("Color", 4), ("Fac", 1)), params=1,
  ),
  Op.VECTOR_ROTATE: Signature(
    (("Vector", 3), ("Center", 3), ("Axis", 3), ("Angle", 1), ("Rotation", 3)),
    _V3, sub="vector_rotate.rotation_type", flags=("invert",),
  ),
  Op.CAMERA_DATA: Signature((), (("View Vector", 3), ("View Z Depth", 1), ("View Distance", 1))),
  Op.BACKFACING: Signature((), (("Backfacing", 1),)),
  Op.OBJECT_RANDOM: Signature((), (("Random", 1),)),
  # params: one row (the attribute's first channel among the material's four, 0, 0, 0).
  Op.ATTRIBUTE: Signature((), (("Color", 4), ("Vector", 3), ("Fac", 1), ("Alpha", 1)), sub="attribute.kind", params=1),
  # params: the ramp at 0, 1 / 256, ..., 1.
  Op.RAMP_TABLE: Signature((("Fac", 1),), (("Color", 4), ("Alpha", 1)), flags=("interpolate",), params=257),
  Op.BUMP_NORMAL: Signature(
    (("Height", 1), ("Height X", 1), ("Height Y", 1), ("Normal", 3), ("Strength", 1), ("Distance", 1),
     ("Filter Width", 1)), (("Normal", 3),), flags=("invert", "object_space"),
  ),
  # params: (op, sub, output, first attribute channel) of the shifted input, then its x / y offset.
  Op.OFFSET_COORD: Signature((), (("Scalar", 1), ("Vector", 3), ("Color", 4)), params=2),
  # params: the three rows of a 3 x 4 matrix applied to a point.
  Op.AFFINE: Signature((("Vector", 3),), _V3, params=3),
  Op.VECTOR_TRANSFORM: Signature(
    (("Vector", 3),), _V3, sub="vector_transform.vector_type", enums=("vector_transform.space", "vector_transform.space")
  ),
  # params: one row (distance, rays, 1 below the surface or 0 above it, 0). `GraphBuilder.build` writes the
  # sub-operation: which of a material's `MAX_OCCLUSIONS` occlusion values the op reads.
  Op.OCCLUSION: Signature((), (("AO", 1),), params=1),
}
# The different occlusion values one material can read.
MAX_OCCLUSIONS: Final = 4
# The ops that read the shading point (never folded, never moved).
CONTEXT_OPS: Final = frozenset({
  Op.POSITION, Op.OBJECT, Op.GENERATED, Op.UV, Op.NORMAL, Op.CAMERA, Op.WINDOW, Op.REFLECTION, Op.INCOMING,
  Op.TANGENT, Op.RAY_KIND, Op.LAYER_WEIGHT, Op.FRESNEL, Op.IMAGE, Op.NORMAL_MAP, Op.CAMERA_DATA, Op.BACKFACING,
  Op.OBJECT_RANDOM, Op.ATTRIBUTE, Op.BUMP_NORMAL, Op.OFFSET_COORD, Op.VECTOR_TRANSFORM, Op.OCCLUSION,
})  # fmt: skip
# The procedural textures (not folded: a constant coordinate is rare and costs one evaluation).
TEXTURE_OPS: Final = frozenset({Op.NOISE, Op.WAVE, Op.CHECKER, Op.GRADIENT, Op.VORONOI, Op.WHITE_NOISE, Op.BRICK})
# The output sockets a sub-operation shows, where it hides some (Blender links only shown sockets).
SUB_OUTPUTS: Final[Mapping[Op, Mapping[int, tuple[int, ...]]]] = {
  Op.VORONOI: {0: (0, 1, 2, 3), 1: (0, 1, 2, 3), 2: (0, 1, 2, 3), 3: (0,), 4: (4,)},
}


def mode(sub: int = 0, output: int = 0, option: int = 0) -> int:
  """The packed mode word (an int32: the option byte's top bit is the sign bit)."""
  if not 0 <= sub < 1 << MODE_SUB_BITS or not 0 <= output < 256 or not 0 <= option < 256:
    raise GraphError(f"mode fields out of range: sub {sub}, output {output}, option {option}")
  word = sub | (output << MODE_OUTPUT_SHIFT) | (option << MODE_OPTION_SHIFT)
  return word - (1 << 32) if word >= 1 << 31 else word


def mode_fields(word: int) -> tuple[int, int, int]:
  """(sub, output, option) of a mode word."""
  word &= 0xFFFFFFFF
  return word & 0xFFFF, (word >> MODE_OUTPUT_SHIFT) & 0xFF, (word >> MODE_OPTION_SHIFT) & 0xFF


def enum_value(table: str, name: str) -> int:
  """The DNA value of RNA identifier `name` in enum table `table`.

  Raises:
    GraphError: for an unknown table or identifier (listing the known ones).
  """
  values = ENUMS.get(table)
  if values is None:
    raise GraphError(f"no enum table {table!r} (tables: {sorted(ENUMS)})")
  if name not in values:
    raise GraphError(f"{table}: unknown value {name!r} (known: {list(values)})")
  return values[name]


def enum_name(table: str, value: int) -> str:
  """The RNA identifier of DNA value `value` in enum table `table`.

  Raises:
    GraphError: for an unknown table or value.
  """
  values = ENUMS.get(table)
  if values is None:
    raise GraphError(f"no enum table {table!r} (tables: {sorted(ENUMS)})")
  for name, v in values.items():
    if v == value:
      return name
  raise GraphError(f"{table}: unknown value {value} (known: {sorted(values.values())})")


def _empty(shape: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
  """An empty table of `shape` (its first axis 0)."""
  return np.zeros(shape, dtype)


@dataclasses.dataclass(frozen=True, eq=False)
class GraphProgram:
  """One material's or a whole scene's graph tables (module docstring); validated on creation.

  A program from `GraphBuilder.build` has one root row (its material); `concatenate` makes the
  scene's, one root row per material. Leaf material rows are the scene's material ids.
  """

  code: np.ndarray
  args: np.ndarray
  params: np.ndarray
  roots: np.ndarray
  leaves: np.ndarray
  weights: np.ndarray
  bindings: np.ndarray

  def __post_init__(self) -> None:
    """Checks every table's dtype, shape and layout, then the cross-references (`check`)."""
    shapes = {
      "code": (I32, CODE_WIDTH_COLUMNS),
      "args": (I32, None),
      "params": (F32, 4),
      "roots": (I32, ROOT_COLUMNS),
      "leaves": (I32, LEAF_COLUMNS),
      "weights": (I32, WEIGHT_COLUMNS),
      "bindings": (I32, BINDING_COLUMNS),
    }
    for name, (dtype, width) in shapes.items():
      table = getattr(self, name)
      if not isinstance(table, np.ndarray):
        raise GraphError(f"graph_{name}: expected a numpy array, got {type(table).__name__}")
      ndim = 1 if width is None else 2
      if table.dtype != dtype or table.ndim != ndim or (width is not None and table.shape[1] != width):
        expected = f"{dtype}[n]" if width is None else f"{dtype}[n, {width}]"
        raise GraphError(f"graph_{name}: expected {expected} (little-endian), got {table.dtype}{list(table.shape)}")
      if not table.flags.c_contiguous:
        raise GraphError(f"graph_{name}: must be C-contiguous")
    self.check()

  def tables(self) -> dict[str, np.ndarray]:
    """The seven tables by name (`TABLES` order)."""
    return {name: getattr(self, name) for name in TABLES}

  def arrays(self, prefix: str = "graph_") -> dict[str, np.ndarray]:
    """The tables keyed `<prefix><name>` (the `.rayw` / packet form)."""
    return {prefix + name: table for name, table in self.tables().items()}

  @staticmethod
  def from_arrays(arrays: Mapping[str, npt.ArrayLike], prefix: str = "graph_") -> GraphProgram:
    """Program of the tables keyed `<prefix><name>` (no copy when already in the table layout).

    Raises:
      GraphError: for a missing table or one of another dtype or shape.
    """
    missing = [prefix + name for name in TABLES if prefix + name not in arrays]
    if missing:
      raise GraphError(f"missing graph tables {missing}")
    return GraphProgram(**{name: np.asarray(arrays[prefix + name]) for name in TABLES})

  @staticmethod
  def empty(nmaterial: int = 0) -> GraphProgram:
    """The tables of `nmaterial` materials without a graph."""
    roots = np.full((nmaterial, ROOT_COLUMNS), -1, I32)
    roots[:, [ROOT_CODE, ROOT_NCODE, ROOT_REGISTERS, ROOT_LEAF, ROOT_NLEAF, ROOT_WEIGHT, ROOT_NWEIGHT]] = 0
    return GraphProgram(
      code=_empty((0, CODE_WIDTH_COLUMNS), I32),
      args=_empty((0,), I32),
      params=_empty((0, 4), F32),
      roots=roots,
      leaves=_empty((0, LEAF_COLUMNS), I32),
      weights=_empty((0, WEIGHT_COLUMNS), I32),
      bindings=_empty((0, BINDING_COLUMNS), I32),
    )

  @property
  def nmaterial(self) -> int:
    """Root rows (materials)."""
    return len(self.roots)

  def has_graph(self, material: int) -> bool:
    """Whether material `material` shades through a graph (code, leaves or a volume)."""
    row = self.roots[material]
    return bool(row[ROOT_NCODE] > 0 or row[ROOT_NLEAF] > 0 or row[ROOT_VOLUME] >= 0)

  def known_values(self, material: int) -> dict[int, np.ndarray]:
    """Root `material`'s registers whose last definition in its code is a CONST instruction:
    their values (its param row). An absent register may hold anything (an image, a spatial
    input, a constant that changes between frames)."""
    return {r: self.params[row] for r, (row, varies) in self._constant_rows(material).items() if not varies}

  def _constant_rows(self, material: int) -> dict[int, tuple[int, bool]]:
    """(param row, whether it changes between frames) of root `material`'s registers whose last
    definition is a CONST instruction."""
    start, count = int(self.roots[material, ROOT_CODE]), int(self.roots[material, ROOT_NCODE])
    out: dict[int, tuple[int, bool]] = {}
    for row in self.code[start : start + count]:
      if row[CODE_OP] == Op.CONST:
        out[int(row[CODE_DST])] = int(row[CODE_PARAM]), bool(mode_fields(int(row[CODE_MODE]))[2] & OPTION_VARIABLE)
      else:
        out.pop(int(row[CODE_DST]), None)
    return out

  def volume_rows(self, material: int) -> dict[Binding, tuple[int, bool]]:
    """(param row, whether it changes between frames) of each coefficient of root `material`'s
    volume (`VOLUME_SEMANTICS`) that is the same everywhere in it."""
    volume = int(self.roots[material, ROOT_VOLUME])
    if volume < 0:
      return {}
    constants = self._constant_rows(material)
    registers = {s: int(self.bindings[volume + k, BINDING_REGISTER]) for k, s in enumerate(VOLUME_SEMANTICS)}
    return {s: constants[r] for s, r in registers.items() if r in constants}

  def param_rows(self, material: int) -> range:
    """The rows of `params` root `material`'s instructions read, one run in instruction order."""
    code = self._root_code(material)
    code = code[code[:, CODE_OP] != Op.IMAGE]
    count = int(code[:, CODE_NPARAM].sum())
    start = int(code[0, CODE_PARAM]) if count else 0
    return range(start, start + count)

  def binding_value(self, known: Mapping[int, np.ndarray], row: int) -> np.ndarray | None:
    """The value of binding row `row` among `known` (`known_values`; None: may be anything)."""
    return known.get(int(self.bindings[row, BINDING_REGISTER]))

  def live_leaves(self, material: int, known: Mapping[int, np.ndarray]) -> list[tuple[int, int]]:
    """(ordinal, leaf row) of root `material`'s leaves that can shade: all but those whose path
    weight is a known zero (`known`: `known_values`; weight register -1: 1)."""
    first, count = int(self.roots[material, ROOT_LEAF]), int(self.roots[material, ROOT_NLEAF])
    out = []
    for ordinal, j in enumerate(range(first, first + count)):
      w = int(self.leaves[j, LEAF_WEIGHT])
      if w < 0 or may_be_nonzero(known.get(w)):
        out.append((ordinal, j))
    return out

  def reads_camera(self, material: int) -> bool:
    """Whether root `material`'s code reads the render camera (Camera or Window coordinates): what
    it shows changes when the camera moves, not only with the hit."""
    return self.camera_reads(material) != 0

  def camera_reads(self, material: int) -> int:
    """What root `material`'s code reads of the render camera: 0 nothing, 1 its pose (Camera
    coordinates), 2 its pose, projection, lens and resolution too (Window coordinates)."""
    start, count = int(self.roots[material, ROOT_CODE]), int(self.roots[material, ROOT_NCODE])
    ops = self.code[start : start + count, CODE_OP]
    if np.any(ops == Op.WINDOW):
      return 2
    return int(bool(np.isin(ops, (Op.CAMERA, Op.CAMERA_DATA)).any() or self._transforms(material, "CAMERA").any()))

  def _transforms(self, material: int | None, space: str) -> npt.NDArray[np.bool_]:
    """Which instructions of root `material` turn a vector from or to `space`."""
    code = self._root_code(material)
    out = np.zeros(len(code), bool)
    known: dict[int, float] = {}
    for i, row in enumerate(code):
      if row[CODE_OP] == Op.VECTOR_TRANSFORM:
        spaces = self.args[row[CODE_ARG] + 1 : row[CODE_ARG] + row[CODE_NARG]].tolist()
        out[i] = any(known.get(r) == ENUMS["vector_transform.space"][space] for r in spaces)
      if row[CODE_OP] == Op.CONST:
        known[int(row[CODE_DST])] = float(self.params[row[CODE_PARAM], 0])
      else:
        known.pop(int(row[CODE_DST]), None)
    return out

  def reads_occlusion(self) -> bool:
    """Whether any root reads the occlusion around its shading point."""
    return bool(np.any(self.code[:, CODE_OP] == Op.OCCLUSION))

  def reads_uv(self, uv_set: int) -> bool:
    """Whether any root reads UV set `uv_set` (a UV input or an IMAGE's own coordinates)."""
    uv = self.code[:, CODE_OP] == Op.UV
    if np.any(self.code[uv, CODE_MODE] & 0xFFFF == uv_set):
      return True
    image = self.bindings[:, BINDING_SEMANTIC] == Binding.IMAGE
    return bool(np.any(self.bindings[image, BINDING_EXTRA] == uv_set))

  def reads_object_normals(self, material: int) -> bool:
    """Whether root `material`'s code turns object-space normals by its instance's transform: an
    object-space NORMAL_MAP (OBJECT or BLENDER_OBJECT)."""
    start, count = int(self.roots[material, ROOT_CODE]), int(self.roots[material, ROOT_NCODE])
    code = self.code[start : start + count]
    space = ENUMS["normal_map.space"]
    sub = code[:, CODE_MODE] & 0xFFFF
    return bool(np.any((code[:, CODE_OP] == Op.NORMAL_MAP) & ((sub == space["OBJECT"]) | (sub == space["BLENDER_OBJECT"]))))

  def _root_code(self, material: int | None) -> np.ndarray:
    """Root `material`'s instructions (None: every root's)."""
    if material is None:
      return self.code
    start, count = int(self.roots[material, ROOT_CODE]), int(self.roots[material, ROOT_NCODE])
    return self.code[start : start + count]

  def _live_ops(self, material: int | None, candidates: np.ndarray) -> tuple[Op, ...]:
    """The selected instructions read by a live binding, leaf weight or Mix factor. A register
    can be reused, so follow its most recent definition before each use, not its final value.
    `candidates` indexes the same code as `_root_code(material)`."""
    if not candidates.any():
      return ()
    if material is None:
      ops = set()
      for m, root in enumerate(self.roots):
        start, count = int(root[ROOT_CODE]), int(root[ROOT_NCODE])
        ops.update(self._live_ops(m, candidates[start : start + count]))
      return tuple(sorted(ops))
    known = self.known_values(material)
    needed = set()
    for _, leaf in self.live_leaves(material, known):
      needed.add(int(self.leaves[leaf, LEAF_WEIGHT]))
      needed.update(int(self.bindings[b, BINDING_REGISTER]) for b in self.leaf_bindings(leaf).values())
    root = self.roots[material]
    w0, nw = int(root[ROOT_WEIGHT]), int(root[ROOT_NWEIGHT])
    needed.update(int(w[3]) for w in self.weights[w0 : w0 + nw])  # factor registers; -1 for other weight nodes
    vol = int(root[ROOT_VOLUME])
    if vol >= 0:
      needed.update(int(b[BINDING_REGISTER]) for b in self.bindings[vol : vol + len(VOLUME_SEMANTICS)])
    ops = set()
    for row, selected in zip(self._root_code(material)[::-1], candidates[::-1], strict=True):
      dst = int(row[CODE_DST])
      if dst not in needed:
        continue
      needed.remove(dst)
      start, count = int(row[CODE_ARG]), int(row[CODE_NARG])
      needed.update(int(arg) for arg in self.args[start : start + count])
      if selected:
        ops.add(Op(row[CODE_OP]))
    return tuple(sorted(ops))

  def reads_generated(self, material: int | None = None) -> bool:
    """Whether root `material` (None: any root an instance may be given) reads Generated."""
    return bool(self._live_ops(material, self._root_code(material)[:, CODE_OP] == Op.GENERATED))

  def source_inverse_ops(self, material: int | None = None, *, mesh: bool = False) -> tuple[Op, ...]:
    """Live inverse readers: Object, and Generated only on an analytic primitive."""
    op = self._root_code(material)[:, CODE_OP]
    return self._live_ops(
      material, (op == Op.OBJECT) | ((op == Op.GENERATED) & (not mesh)) | self._transforms(material, "OBJECT")
    )

  def reads_source_frame(self, material: int | None = None) -> bool:
    """Whether root `material` (None: any root an instance may be given) reads the source object's
    coordinates or directions. An instance that may show such a root keeps its own transform and
    its mesh copy's stretch even when that root does not invert it."""
    code = self._root_code(material)
    op, sub = code[:, CODE_OP], code[:, CODE_MODE] & 0xFFFF
    space = ENUMS["normal_map.space"]
    world = (sub == space["WORLD"]) | (sub == space["BLENDER_WORLD"])
    return bool(
      self._live_ops(
        material,
        (op == Op.OBJECT) | (op == Op.GENERATED) | ((op == Op.NORMAL) & (sub == 1)) | ((op == Op.NORMAL_MAP) & ~world)
        | self._transforms(material, "OBJECT") | self._box_images(material),
      )
    )

  def _box_images(self, material: int | None) -> npt.NDArray[np.bool_]:
    """Which instructions of root `material` sample an image on the three faces of a box: they
    blend by the source object's normal."""
    code = self._root_code(material)
    out = np.zeros(len(code), bool)
    known: dict[int, float] = {}
    for i, row in enumerate(code):
      if row[CODE_OP] == Op.IMAGE:
        out[i] = known.get(int(self.args[row[CODE_ARG] + 2])) == ENUMS["image.projection"]["BOX"]
      if row[CODE_OP] == Op.CONST:
        known[int(row[CODE_DST])] = float(self.params[row[CODE_PARAM], 0])
      else:
        known.pop(int(row[CODE_DST]), None)
    return out

  def tangent_sets(self, material: int | None = None) -> frozenset[int]:
    """The UV sets whose corner tangents a root reads (None: any root an instance may show)."""
    return self._live_tangent_sets(material, original_base=False)

  def original_base_sets(self, material: int | None = None) -> frozenset[int]:
    """UV sets whose live tangent normal maps request the undisplaced normal base."""
    return self._live_tangent_sets(material, original_base=True)

  def _live_tangent_sets(self, material: int | None, *, original_base: bool) -> frozenset[int]:
    code = self._root_code(material)
    tangent = (code[:, CODE_OP] == Op.NORMAL_MAP) & (code[:, CODE_MODE] & 0xFFFF == ENUMS["normal_map.space"]["TANGENT"])
    rows = np.flatnonzero(tangent)
    if not len(rows):
      return frozenset()
    opts = self.params[code[rows, CODE_PARAM]]
    used = set()
    for k in range(2):
      selected = np.zeros(len(code), bool)
      selected[rows] = ((opts[:, 0] != 0.0) == bool(k)) & ((opts[:, 2] != 0.0) if original_base else True)
      if self._live_ops(material, selected):
        used.add(k)
    return frozenset(used)

  def bump_off(self, known: Mapping[int, np.ndarray], bindings: Mapping[Binding, int]) -> bool:
    """Whether the bump of a leaf with `bindings` (`leaf_bindings`) is off: a STRENGTH or DISTANCE
    of known value 0 (`known`: `known_values`)."""
    return any(
      s in bindings and not may_be_nonzero(self.binding_value(known, bindings[s])) for s in (Binding.STRENGTH, Binding.DISTANCE)
    )

  def has_bump(self, material: int) -> bool:
    """Whether a leaf of root `material` that can shade (`live_leaves`) bumps: it binds a HEIGHT
    and its bump is not off (`bump_off`)."""
    known = self.known_values(material)
    for _ordinal, leaf in self.live_leaves(material, known):
      bindings = self.leaf_bindings(leaf)
      if Binding.HEIGHT in bindings and not self.bump_off(known, bindings):
        return True
    return False

  def leaf_bindings(self, leaf: int) -> dict[Binding, int]:
    """Leaf row `leaf`'s bindings: semantic -> binding row."""
    b0, nb = int(self.leaves[leaf, LEAF_BINDING]), int(self.leaves[leaf, LEAF_NBINDING])
    return {Binding(int(self.bindings[b, BINDING_SEMANTIC])): b for b in range(b0, b0 + nb)}

  @property
  def max_registers(self) -> int:
    """The largest per-material register count (the scratch page depth R)."""
    return int(self.roots[:, ROOT_REGISTERS].max(initial=0))

  @property
  def max_leaves(self) -> int:
    """The largest leaf count of one material."""
    return int(self.roots[:, ROOT_NLEAF].max(initial=0))

  def check(self) -> None:  # noqa: C901, PLR0915 (one validation per table and op)
    """Validates every cross-reference: ranges, op codes and their sub-operations, arg counts,
    def-before-use registers, the shader tree's post-order and the bindings' semantics.

    Raises:
      GraphError: naming the material root, the row and what to fix.
    """
    ncode, nargs, nparams, nleaf, nweight, nbind = (
      len(self.code), len(self.args), len(self.params), len(self.leaves), len(self.weights), len(self.bindings)
    )  # fmt: skip
    for m, root in enumerate(self.roots.tolist()):
      start, count, nreg, leaf0, nl, w0, nw, vol = root
      where = f"graph root {m}"
      _in_range(where, "code", start, count, ncode)
      _in_range(where, "leaves", leaf0, nl, nleaf)
      _in_range(where, "weights", w0, nw, nweight)
      if nreg < 0 or (count > 0 and nreg == 0):
        raise GraphError(f"{where}: register count {nreg} for {count} instructions")
      defined = np.zeros(max(nreg, 0), bool)
      for i in range(start, start + count):
        op, width, dst, a0, na, p0, np_, word = self.code[i].tolist()
        here = f"{where}, instruction {i - start}"
        if op not in Op._value2member_map_:
          raise GraphError(f"{here}: unknown op {op}")
        sig = SIGNATURES[Op(op)]
        sub, output, _option = mode_fields(word)
        if width not in (1, 3, 4):
          raise GraphError(f"{here}: result width {width} (1, 3 or 4)")
        if not 0 <= dst < nreg:
          raise GraphError(f"{here}: destination register {dst} outside the {nreg} registers")
        if na != sig.nargs:
          raise GraphError(f"{here}: {Op(op).name} takes {sig.nargs} args, has {na}")
        _in_range(here, "args", a0, na, nargs)
        for r in self.args[a0 : a0 + na].tolist():
          if not 0 <= r < nreg or not defined[r]:
            raise GraphError(f"{here}: reads register {r} before any instruction writes it (a cycle or a broken link)")
        if output >= len(sig.outputs) or output not in SUB_OUTPUTS.get(Op(op), {}).get(sub, (output,)):
          raise GraphError(f"{here}: {Op(op).name} sub-operation {sub} has no output socket {output}")
        if sig.sub is not None:
          enum_name(sig.sub, sub)
        elif op not in (Op.UV, Op.OCCLUSION) and sub != 0:
          raise GraphError(f"{here}: {Op(op).name} takes no sub-operation, has {sub}")
        if op == Op.OCCLUSION and sub >= MAX_OCCLUSIONS:
          raise GraphError(f"{here}: occlusion value {sub} (at most {MAX_OCCLUSIONS})")
        if op == Op.UV and sub not in (0, 1):
          raise GraphError(f"{here}: UV set {sub} (0 or 1)")
        if op == Op.IMAGE:
          row = self.bindings[p0].tolist() if np_ == 0 and 0 <= p0 < nbind else None
          if row is None or row[BINDING_SEMANTIC] != Binding.IMAGE or row[BINDING_REGISTER] != dst:
            raise GraphError(f"{here}: IMAGE must name its own IMAGE binding row [40, dst, texture, UV set] (param rows 0)")
          if row[BINDING_TEXTURE] < 0 or row[BINDING_EXTRA] not in (0, 1):
            raise GraphError(f"{here}: IMAGE binding texture row {row[BINDING_TEXTURE]}, UV set {row[BINDING_EXTRA]} (0 or 1)")
        else:
          _in_range(here, "params", p0, np_, nparams)
          if sig.params >= 0 and np_ != sig.params:
            raise GraphError(f"{here}: {Op(op).name} takes {sig.params} param rows, has {np_}")
          if sig.params < 0 and (np_ < 2 or np_ % 2):
            raise GraphError(f"{here}: a color ramp takes position / color row pairs, has {np_} rows")
        defined[dst] = True
      if leaf0 >= 0 or nl:
        for j in range(leaf0, leaf0 + nl):
          mat, b0, nb, wreg = self.leaves[j].tolist()
          here = f"{where}, leaf {j - leaf0}"
          if mat < 0:
            raise GraphError(f"{here}: base material row {mat}")
          _in_range(here, "bindings", b0, nb, nbind)
          if wreg >= 0 and not (wreg < nreg and defined[wreg]):
            raise GraphError(f"{here}: weight register {wreg} is never written")
          for b in range(b0, b0 + nb):
            self._check_binding(here, b, nreg, defined, LEAF_SEMANTICS)
      if nw:
        self._check_weights(where, w0, nw, leaf0, nl, nreg, defined)
      elif nl > 1:
        raise GraphError(f"{where}: {nl} leaves without a shader tree")
      if vol >= 0:
        _in_range(where, "volume bindings", vol, len(VOLUME_SEMANTICS), nbind)
        for k, semantic in enumerate(VOLUME_SEMANTICS):
          if int(self.bindings[vol + k, BINDING_SEMANTIC]) != semantic:
            raise GraphError(f"{where}: volume binding {k} must be {semantic.name}")
          self._check_binding(where, vol + k, nreg, defined, frozenset(VOLUME_SEMANTICS))
      elif vol != -1:
        raise GraphError(f"{where}: volume binding row {vol} (-1: none)")
    # Each root's binding segment (`segment`) follows the previous one's: no row is shared between
    # materials, used twice or left dangling.
    nxt = 0
    for m in range(self.nmaterial):
      rows = self.segment(m)
      if rows != list(range(nxt, nxt + len(rows))):
        raise GraphError(
          f"graph root {m}: binding rows {rows} must be the next {len(rows)} rows from {nxt}: its IMAGE rows in "
          "instruction order, then its leaves' and its volume's, after the previous material's (one row per use)"
        )
      nxt += len(rows)
    if nxt != nbind:
      raise GraphError(f"graph bindings: rows [{nxt}, {nbind}) belong to no material")

  def segment(self, material: int) -> list[int]:
    """The binding rows material `material` uses, in segment order: its IMAGE instructions'
    rows in instruction order, its leaves' ranges in leaf order, then its volume run."""
    start, count, _, leaf0, nl, _, _, vol = self.roots[material].tolist()
    rows = [int(r[CODE_PARAM]) for r in self.code[start : start + count] if r[CODE_OP] == Op.IMAGE]
    for b0, nb in self.leaves[leaf0 : leaf0 + nl, [LEAF_BINDING, LEAF_NBINDING]].tolist():
      rows.extend(range(b0, b0 + nb))
    if vol >= 0:
      rows.extend(range(vol, vol + len(VOLUME_SEMANTICS)))
    return rows

  def _check_binding(self, where: str, row: int, nreg: int, defined: np.ndarray, allowed: frozenset[Binding]) -> None:
    """Checks binding row `row` (semantic in `allowed`, a written source register)."""
    semantic, reg, tex, extra = self.bindings[row].tolist()
    if semantic not in Binding._value2member_map_ or Binding(semantic) not in allowed:
      raise GraphError(f"{where}: binding {row} has semantic {semantic}, not one of {sorted(b.name for b in allowed)}")
    if not (0 <= reg < nreg and defined[reg]):
      raise GraphError(f"{where}: binding {Binding(semantic).name} reads register {reg}, never written")
    if tex != -1 or extra != -1:
      raise GraphError(f"{where}: binding {Binding(semantic).name} has texture {tex} / extra {extra} (-1 / -1)")

  def _check_weights(self, where: str, w0: int, nw: int, leaf0: int, nl: int, nreg: int, defined: np.ndarray) -> None:
    """Checks a shader tree: post-order (children before parents), root last, every leaf once."""
    seen_leaves: list[int] = []
    used = np.zeros(nw, bool)
    for k in range(nw):
      kind, left, right, fac = self.weights[w0 + k].tolist()
      here = f"{where}, weight row {k}"
      if kind == WeightKind.LEAF:
        if not leaf0 <= left < leaf0 + nl or right != -1:
          raise GraphError(f"{here}: a LEAF row names leaf {left} of [{leaf0}, {leaf0 + nl}) and right -1")
        seen_leaves.append(left)
      elif kind in (WeightKind.MIX, WeightKind.ADD):
        for child in (left, right):
          if not w0 <= child < w0 + k or used[child - w0]:
            raise GraphError(f"{here}: child row {child} must be an earlier unused row (post-order)")
          used[child - w0] = True
        if kind == WeightKind.MIX and not (0 <= fac < nreg and defined[fac]):
          raise GraphError(f"{here}: MIX factor register {fac} is never written")
        if kind == WeightKind.ADD and fac != -1:
          raise GraphError(f"{here}: ADD has no factor (-1), has {fac}")
      else:
        raise GraphError(f"{here}: unknown kind {kind}")
    if used[:-1].sum() != nw - 1 or used[-1]:
      raise GraphError(f"{where}: the shader tree must have one root, its last row")
    if seen_leaves != list(range(leaf0, leaf0 + nl)):
      raise GraphError(f"{where}: LEAF rows must name every leaf once, in leaf order")

  def material(self, material: int) -> GraphProgram:
    """The program of material `material` alone (its root row, tables rebased to 0)."""
    return concatenate_rows([(self, material)])


def _in_range(where: str, table: str, start: int, count: int, size: int) -> None:
  """Checks rows [start, start + count) of a `size`-row table (count 0: start may be anything
  in [-1, size])."""
  if count < 0 or (count > 0 and not (0 <= start and start + count <= size)):
    raise GraphError(f"{where}: {table} rows [{start}, {start + count}) outside the {size} rows")


def concatenate_rows(parts: Sequence[tuple[GraphProgram, int]]) -> GraphProgram:
  """One program of root `row` of each (program, row), in order, every table relocated (a
  material's code, args, params, leaves, weights and bindings copied into the new tables)."""
  code, args, params, roots, leaves, weights, bindings = [], [], [], [], [], [], []
  n = dict.fromkeys(TABLES, 0)
  for prog, m in parts:
    start, count, nreg, leaf0, nl, w0, nw, vol = prog.roots[m].tolist()
    # Bindings: the material's segment, relocated through the old row -> new row map (an IMAGE
    # instruction's row too: never shifted by the params base).
    order = prog.segment(m)
    remap = {old: n["bindings"] + k for k, old in enumerate(order)}
    bindings.append(prog.bindings[order] if order else _empty((0, BINDING_COLUMNS), I32))
    # Code with its args and params.
    c = prog.code[start : start + count].copy()
    arg_rows = [range(int(r[CODE_ARG]), int(r[CODE_ARG] + r[CODE_NARG])) for r in c]
    par_rows = [range(int(r[CODE_PARAM]), int(r[CODE_PARAM] + r[CODE_NPARAM])) for r in c]
    a_off, p_off = n["args"], n["params"]
    for i, r in enumerate(c):
      r[CODE_ARG] = a_off
      a_off += int(r[CODE_NARG])
      if r[CODE_OP] == Op.IMAGE:
        r[CODE_PARAM] = remap[int(prog.code[start + i, CODE_PARAM])]
      else:
        r[CODE_PARAM] = p_off
        p_off += int(r[CODE_NPARAM])
    args.append(np.concatenate([prog.args[list(a)] for a in arg_rows]) if arg_rows else _empty((0,), I32))
    non_image = [p for r, p in zip(c, par_rows, strict=True) if r[CODE_OP] != Op.IMAGE]
    params.append(np.concatenate([prog.params[list(p)] for p in non_image]) if non_image else _empty((0, 4), F32))
    # Leaves and weights.
    lv = prog.leaves[leaf0 : leaf0 + nl].copy()
    pos = n["bindings"] + int(np.count_nonzero(c[:, CODE_OP] == Op.IMAGE))
    for row in lv:  # the segment's leaf ranges follow its IMAGE rows (an empty one: where it would start)
      row[LEAF_BINDING] = pos
      pos += int(row[LEAF_NBINDING])
    wt = prog.weights[w0 : w0 + nw].copy()
    for row in wt:
      if row[WEIGHT_KIND] == WeightKind.LEAF:
        row[WEIGHT_LEFT] += n["leaves"] - leaf0
      else:
        row[WEIGHT_LEFT] += n["weights"] - w0
        row[WEIGHT_RIGHT] += n["weights"] - w0
    leaves.append(lv)
    weights.append(wt)
    code.append(c)
    roots.append([
      n["code"] if count else 0, count, nreg, n["leaves"] if nl else 0, nl, n["weights"] if nw else 0, nw,
      remap[vol] if vol >= 0 else -1,
    ])  # fmt: skip
    n["code"] += count
    n["args"] = a_off
    n["params"] = p_off
    n["leaves"] += nl
    n["weights"] += nw
    n["bindings"] += len(order)
  return GraphProgram(
    code=np.ascontiguousarray(np.concatenate(code) if code else _empty((0, 8), I32), I32),
    args=np.ascontiguousarray(np.concatenate(args) if args else _empty((0,), I32), I32),
    params=np.ascontiguousarray(np.concatenate(params) if params else _empty((0, 4), F32), F32),
    roots=np.ascontiguousarray(np.asarray(roots, I32).reshape(-1, ROOT_COLUMNS)),
    leaves=np.ascontiguousarray(np.concatenate(leaves) if leaves else _empty((0, 4), I32), I32),
    weights=np.ascontiguousarray(np.concatenate(weights) if weights else _empty((0, 4), I32), I32),
    bindings=np.ascontiguousarray(np.concatenate(bindings) if bindings else _empty((0, 4), I32), I32),
  )


def concatenate(programs: Mapping[int, GraphProgram], nmaterial: int) -> GraphProgram:
  """The scene's tables: one root row per material (`nmaterial`), material m's from the
  single-root `programs[m]`, the others empty. Every per-material table is relocated.

  Raises:
    GraphError: for a program of several roots or a material id outside the table, or a leaf
      whose base material has a graph itself (leaves are expanded: they never recurse).
  """
  none = GraphProgram.empty(1)
  parts: list[tuple[GraphProgram, int]] = []
  for m in range(nmaterial):
    prog = programs.get(m)
    if prog is not None and prog.nmaterial != 1:
      raise GraphError(f"material {m}: a material's program has one root row, has {prog.nmaterial}")
    parts.append((none, 0) if prog is None else (prog, 0))
  unknown = sorted(set(programs) - set(range(nmaterial)))
  if unknown:
    raise GraphError(f"graphs of materials {unknown} outside the {nmaterial} materials")
  out = concatenate_rows(parts)
  check_leaf_materials(out)
  return out


def check_leaf_materials(program: GraphProgram, names: Sequence[str] | None = None) -> None:
  """Checks that every leaf's base material is a row of the scene without a graph of its own.

  Raises:
    GraphError: naming the material and the leaf.
  """
  graphs = {m for m in range(program.nmaterial) if program.has_graph(m)}
  for m, root in enumerate(program.roots.tolist()):
    for j in range(root[ROOT_LEAF], root[ROOT_LEAF] + root[ROOT_NLEAF]):
      base = int(program.leaves[j, LEAF_MATERIAL])
      name = f"material {names[m]!r}" if names else f"material {m}"
      if not 0 <= base < program.nmaterial:
        raise GraphError(f"{name}, leaf {j - root[ROOT_LEAF]}: base material {base} outside the {program.nmaterial} rows")
      if base in graphs:
        raise GraphError(
          f"{name}, leaf {j - root[ROOT_LEAF]}: base material {base} has a graph itself; "
          "a leaf is an expanded material without a graph"
        )


def may_be_nonzero(value: np.ndarray | None) -> bool:
  """Whether a statically read value (`GraphProgram.known_values`; None: unknown) may be nonzero."""
  return value is None or bool(np.any(value != 0.0))


# ------------------------------------------------------------------------------------------------
# How a hit continues.


class Continuation(enum.IntEnum):
  """How the renderer continues a hit on a material (`continuation_mode`)."""

  SINGLE = 0  # zero or one leaf: the renderer's existing entries
  LOCAL = 1  # several leaves, local terms only: summed per leaf at the hit
  TRANSPORT = 2  # one continuation per leaf (or a medium): the transport


def continuation_mode(
  leaf_count: int,
  *,
  traced_reflection: bool,
  has_coverage: bool,
  has_transmission: bool,
  has_medium: bool,
  has_dispersion: bool,
  graph_opacity: bool = False,
) -> Continuation:
  """How a hit on a material continues: the one rule every dispatch reads.

  Several leaves stay at the hit (LOCAL) only while none of them continues a ray: a traced
  reflection, coverage or transmission of one leaf is a continuation of its own, never merged
  with another leaf's, whatever their values. A graph's leaves that can be covered or transmit
  continue in the transport even alone (TRANSPORT before SINGLE): their coverage, transmission
  and index are the bound values at the hit (`graph.resolve_optics`), which the single-material
  paths do not read.

  Args:
    leaf_count: the material's reachable leaves (`GraphUse.leaf_count`; 0: no graph).
    traced_reflection: the effective settings trace a base or coat reflection that one of its
      leaves can reach (whatever its roughness, color or current weight).
    has_coverage: a leaf can be partly covered (alpha, a cutout, a mask, vertex alpha).
    has_transmission: a leaf can transmit (thin wall, solid, transmission, refraction).
    has_medium: a leaf bounds a medium (solid glass, a volume, a subsurface medium).
    has_dispersion: a leaf can disperse.
    graph_opacity: a leaf binds its alpha or transmission (`Binding.ALPHA`, `Binding.TRANSMISSION`),
      whatever the values bound.
  """
  if has_medium or has_dispersion:
    return Continuation.TRANSPORT
  if graph_opacity or (leaf_count > 0 and (has_coverage or has_transmission)):
    return Continuation.TRANSPORT
  if leaf_count < 2:
    return Continuation.SINGLE
  if traced_reflection:
    return Continuation.TRANSPORT
  return Continuation.LOCAL


@dataclasses.dataclass(frozen=True, slots=True)
class GraphUse:
  """What a material's reachable leaves can do: `continuation_mode`'s scene inputs (host
  metadata derived from the scene's tables, one per material row; a material without a graph has
  0 leaves and its own row's values)."""

  leaf_count: int
  has_coverage: bool
  has_transmission: bool
  has_medium: bool
  has_dispersion: bool
  graph_opacity: bool = False


# ------------------------------------------------------------------------------------------------
# The compiler.


@dataclasses.dataclass(frozen=True, slots=True)
class Value:
  """A node output in a `GraphBuilder` (`width`: 1, 3 or 4)."""

  node: int
  width: int


@dataclasses.dataclass(frozen=True, slots=True)
class Shader:
  """A shader-tree node in a `GraphBuilder` (a leaf, a Mix or an Add)."""

  index: int


@dataclasses.dataclass(slots=True)
class _Node:
  op: Op
  width: int
  sub: int
  output: int
  option: int
  inputs: tuple[int, ...]
  params: np.ndarray
  image: tuple[int, int] | None  # (texture row, UV set) of an IMAGE node
  const: np.ndarray | None  # the value of a CONST node (float32 [4])
  source: Hashable = None  # what changes the param rows between frames (`GraphBuilder.variable`)
  still: bool = False  # keeps its value at the offsets of a bump (`GraphBuilder.still`)


@dataclasses.dataclass(slots=True)
class _ShaderNode:
  kind: WeightKind
  children: tuple[int, ...] = ()
  fac: int = -1  # node of a MIX factor
  material: int = -1  # a leaf's base material
  bindings: tuple[tuple[Binding, int], ...] = ()


class GraphBuilder:
  """Builds one material's `GraphProgram` from a node DAG (module docstring).

  `node`, `const`, `image` add values; `leaf`, `mix`, `add` the shader tree; `build` compiles.
  Equal nodes are one node (merged by op, mode, inputs and params), and closed-form ops of
  constant inputs fold to a CONST.
  """

  def __init__(self) -> None:
    """An empty builder."""
    self._nodes: list[_Node] = []
    self._keys: dict[tuple[object, ...], int] = {}
    self._shaders: list[_ShaderNode] = []
    self.variables: list[tuple[Hashable, range]] = []

  def _add(self, node: _Node) -> Value:
    """`node`, merged with an equal one."""
    key = (int(node.op), node.width, node.sub, node.output, node.option, node.inputs, node.params.tobytes(), node.image,
           node.source, node.still)
    index = self._keys.get(key)
    if index is None:
      index = len(self._nodes)
      self._nodes.append(node)
      self._keys[key] = index
    return Value(index, node.width)

  def const(self, value: float | Sequence[float], width: int | None = None) -> Value:
    """A constant: a scalar (width 1), a vector (3) or a color (4)."""
    v = np.atleast_1d(np.asarray(value, np.float64))
    w = len(v) if width is None else width
    if w not in (1, 3, 4) or len(v) not in (1, w) or not np.isfinite(v).all():
      raise GraphError(f"constant {value!r}: a finite scalar, 3-vector or RGBA color")
    row = np.zeros(4, np.float32)
    row[:w] = np.broadcast_to(v, (w,))
    return self._add(_Node(Op.CONST, w, 0, 0, 0, (), row.reshape(1, 4), None, row))

  def variable(self, source: Hashable, value: Value) -> Value:
    """`value`, a constant or a node with param rows, whose rows change between frames: neither
    folded nor merged with an equal node of another `source`, the caller's name for what drives
    them. After `build`, `variables` lists every (source, rows of the program's `params`)."""
    node = self._nodes[value.node]
    return self._add(dataclasses.replace(node, option=node.option | OPTION_VARIABLE, const=None, source=source))

  def node(
    self,
    op: Op,
    inputs: Sequence[Value],
    *,
    sub: int = 0,
    output: int = 0,
    option: int = 0,
    enums: Sequence[int] = (),
    flags: Sequence[bool] = (),
    params: npt.ArrayLike | None = None,
  ) -> Value:
    """Output socket `output` of an `op` node (`SIGNATURES[op]` gives the inputs' order and
    widths, the enums and flags appended as constant inputs, and the param rows).

    Raises:
      GraphError: for a wrong input count, an unknown sub-operation or enum value, or a missing
        or wrong param block.
    """
    op = Op(op)
    if op in (Op.CONST, Op.IMAGE):
      raise GraphError(f"{op.name}: use `const` / `image`")
    sig = SIGNATURES[op]
    if len(inputs) != len(sig.inputs):
      raise GraphError(f"{op.name} takes inputs {[s for s, _ in sig.inputs]}, got {len(inputs)}")
    if len(enums) != len(sig.enums) or len(flags) != len(sig.flags):
      raise GraphError(f"{op.name} takes enums {list(sig.enums)} and flags {list(sig.flags)}")
    if sig.sub is not None:
      enum_name(sig.sub, sub)
    elif op != Op.UV and sub != 0:
      raise GraphError(f"{op.name} takes no sub-operation")
    for table, v in zip(sig.enums, enums, strict=True):
      enum_name(table, int(v))
    if not 0 <= output < len(sig.outputs):
      raise GraphError(f"{op.name} has outputs {[s for s, _ in sig.outputs]}, not {output}")
    rows = (
      np.zeros((0, 4), np.float32) if params is None else np.ascontiguousarray(np.asarray(params, np.float32).reshape(-1, 4))
    )
    if sig.params >= 0 and len(rows) != sig.params:
      raise GraphError(f"{op.name} takes {sig.params} param rows, got {len(rows)}")
    if sig.params < 0 and (len(rows) < 2 or len(rows) % 2):
      raise GraphError(f"{op.name}: a color ramp takes position / color row pairs, got {len(rows)} rows")
    width = sig.outputs[output][1]
    if op in (Op.CLAMP01, Op.ONE_MINUS, Op.MUL, Op.SPLAT):
      width = max(v.width for v in inputs) if op != Op.SPLAT else 4
    if op == Op.MIX_COLOR:
      width = {0: 1, 1: 3, 2: 4}[int(enums[0])]
    if op == Op.COMBINE:
      width = 4 if sub != 0 else 3
    ins = tuple(v.node for v in inputs)
    extra = tuple(self.const(float(v)).node for v in (*enums, *(float(f) for f in flags)))
    node = _Node(op, width, sub, output, option, ins + extra, rows, None, None)
    folded = self._fold(node)
    return folded if folded is not None else self._add(node)

  def still(self, value: Value) -> Value:
    """`value`, a node, keeping its value at the offsets of a bump, as Blender's Color Attribute does."""
    return self._add(dataclasses.replace(self._nodes[value.node], still=True))

  def reads_still(self, value: Value) -> bool:
    """Whether `value` depends on a `still` node. The renderer offsets every node of a HEIGHT binding,
    so the bump of such a height is a value: `offset_sample` and a BUMP_NORMAL node."""
    seen, stack = {value.node}, [value.node]
    while stack:
      node = self._nodes[stack.pop()]
      if node.still:
        return True
      stack.extend(set(node.inputs) - seen)
      seen.update(node.inputs)
    return False

  def offset_sample(self, value: Value, dx: float, dy: float) -> Value:
    """The value at a Cycles bump offset, sharing its nodes that do not read shifted coordinates."""
    shifted = {Op.POSITION, Op.OBJECT, Op.GENERATED, Op.UV, Op.CAMERA, Op.CAMERA_DATA, Op.WINDOW, Op.ATTRIBUTE}
    seen: dict[int, Value] = {}

    def read(index: int) -> Value:
      if index in seen:
        return seen[index]
      node = self._nodes[index]
      if node.still:
        out = Value(index, node.width)
      elif node.op == Op.OFFSET_COORD:
        params = node.params.copy()
        params[1, :2] += (dx, dy)
        out = self.node(Op.OFFSET_COORD, (), output=node.output, params=params)
      elif node.op in shifted:
        out = self.node(Op.OFFSET_COORD, (), output={1: 0, 3: 1, 4: 2}[node.width],
                        params=[[int(node.op), node.sub, node.output, node.params[0, 0] if node.op == Op.ATTRIBUTE else 0.0],
                                [dx, dy, 0.0, 0.0]])
      else:
        inputs = tuple(read(i).node for i in node.inputs)
        out = Value(index, node.width) if inputs == node.inputs else self._add(dataclasses.replace(node, inputs=inputs))
      seen[index] = out
      return out

    return read(value.node)

  def image(
    self,
    vector: Value,
    *,
    texture: int,
    uv_set: int,
    output: int = 0,
    interpolation: int = 0,
    projection: int = 0,
    extension: int = 0,
    blend: float = 0.0,
    unassociate_alpha: bool = False,
    srgb: bool = False,
  ) -> Value:
    """Output `output` (0 Color, 1 Alpha) of an Image Texture node sampling scene texture
    `texture` at `vector`; `uv_set` is the UV set the coordinates come from (the IMAGE binding's
    extra index); `blend` the overlap of a BOX projection's faces. The texture's wrap modes give
    `extension`. The filtered texel's color is divided by its alpha with `unassociate_alpha`, then
    decoded from sRGB with `srgb`: such a texture holds encoded texels under a linear or data color
    space."""
    if texture < 0 or uv_set not in (0, 1):
      raise GraphError(f"image: texture row {texture}, UV set {uv_set} (0 or 1)")
    enum_name("image.interpolation", interpolation)
    enum_name("image.extension", extension)
    if projection not in (0, 1):
      raise GraphError(f"image: projection {enum_name('image.projection', projection)}; use FLAT or BOX")
    extra = tuple(self.const(float(v)).node for v in (blend, projection, extension, unassociate_alpha, srgb))
    width = 4 if output == 0 else 1
    node = _Node(
      Op.IMAGE, width, interpolation, output, 0, (vector.node, *extra), np.zeros((0, 4), np.float32), (texture, uv_set), None
    )
    return self._add(node)

  def leaf(self, material: int, bindings: Mapping[Binding, Value] | None = None) -> Shader:
    """A leaf: base material `material` (a scene material id) with `bindings` overriding its
    inputs."""
    pairs = []
    for semantic, value in sorted((bindings or {}).items()):
      semantic = Binding(semantic)
      if semantic not in LEAF_SEMANTICS:
        raise GraphError(f"leaf binding {semantic.name}: not a surface input")
      pairs.append((semantic, value.node))
    if material < 0:
      raise GraphError(f"leaf base material {material}")
    self._shaders.append(_ShaderNode(WeightKind.LEAF, material=material, bindings=tuple(pairs)))
    return Shader(len(self._shaders) - 1)

  def mix(self, fac: Value, a: Shader, b: Shader) -> Shader:
    """A Mix Shader: `a` weighted 1 - clamp(fac, 0, 1), `b` weighted clamp(fac, 0, 1)."""
    self._shaders.append(_ShaderNode(WeightKind.MIX, children=(a.index, b.index), fac=fac.node))
    return Shader(len(self._shaders) - 1)

  def add(self, a: Shader, b: Shader) -> Shader:
    """An Add Shader: both sides weighted 1."""
    self._shaders.append(_ShaderNode(WeightKind.ADD, children=(a.index, b.index)))
    return Shader(len(self._shaders) - 1)

  # Constant folding ------------------------------------------------------------------------------

  def _fold(self, node: _Node) -> Value | None:
    """The CONST `node` folds to (None: not foldable): a closed-form op of constant inputs."""
    if node.op in CONTEXT_OPS or node.op in TEXTURE_OPS:
      return None
    values = [self._nodes[i].const for i in node.inputs]
    if any(v is None for v in values):
      return None
    result = fold(node.op, node.sub, node.output, node.option, [v for v in values if v is not None], node.params)
    if result is None or not np.isfinite(result).all():
      return None
    return self.const(result[: node.width], node.width)

  # Compilation -----------------------------------------------------------------------------------

  def build(  # noqa: C901, PLR0915 (the tree walk, the leaf weights and the tables)
    self, surface: Shader | None, *, volume: Mapping[Binding, Value] | None = None
  ) -> GraphProgram:
    """The program of the shader tree under `surface` (None: no surface leaves) and the volume
    coefficients `volume` (SIGMA_A, SIGMA_S, G, VOLUME_EMISSION, all four or none).

    Raises:
      GraphError: for a partial volume or a shader-tree cycle.
    """
    # The shader tree, expanded per path: weights rows in post-order, leaves in input order.
    leaf_rows: list[tuple[int, tuple[tuple[Binding, int], ...], int]] = []  # material, bindings, weight node
    weight_rows: list[list[int]] = []  # kind, left, right, fac node
    one = None

    def expand(shader: int, weight: int | None, depth: int) -> int:
      """Rows of the subtree `shader` reached with path weight node `weight`; its row index."""
      if depth > len(self._shaders):
        raise GraphError("the shader tree has a cycle")
      s = self._shaders[shader]
      if s.kind == WeightKind.LEAF:
        leaf_rows.append((s.material, s.bindings, -1 if weight is None else weight))
        weight_rows.append([WeightKind.LEAF, len(leaf_rows) - 1, -1, -1])
        return len(weight_rows) - 1
      if s.kind == WeightKind.MIX:
        f = self.node(Op.CLAMP01, [Value(s.fac, 1)])
        g = self.node(Op.ONE_MINUS, [f])
        wl = g if weight is None else self.node(Op.MUL, [Value(weight, 1), g])
        wr = f if weight is None else self.node(Op.MUL, [Value(weight, 1), f])
        left = expand(s.children[0], wl.node, depth + 1)
        right = expand(s.children[1], wr.node, depth + 1)
        weight_rows.append([WeightKind.MIX, left, right, f.node])
      else:
        left = expand(s.children[0], weight, depth + 1)
        right = expand(s.children[1], weight, depth + 1)
        weight_rows.append([WeightKind.ADD, left, right, -1])
      return len(weight_rows) - 1

    if surface is not None:
      expand(surface.index, one, 0)
    vol_nodes: list[tuple[Binding, int]] = []
    if volume:
      if set(volume) != set(VOLUME_SEMANTICS):
        raise GraphError(f"a volume binds all of {[b.name for b in VOLUME_SEMANTICS]}, got {[Binding(b).name for b in volume]}")
      vol_nodes = [(b, volume[b].node) for b in VOLUME_SEMANTICS]
    # Live roots: every value a binding, a leaf weight or a MIX factor reads; IMAGE nodes bring
    # their own binding.
    outputs: list[int] = []
    for _mat, binds, wnode in leaf_rows:
      outputs.extend(n for _b, n in binds)
      if wnode >= 0:
        outputs.append(wnode)
    outputs.extend(row[3] for row in weight_rows if row[3] >= 0)
    outputs.extend(n for _b, n in vol_nodes)
    # Post-order over the live nodes (iterative DFS: deep graphs need no recursion).
    order: list[int] = []
    state = [0] * len(self._nodes)  # 0 new, 1 open, 2 done
    for root in outputs:
      if state[root] == 2:
        continue
      stack = [(root, 0)]
      while stack:
        n, k = stack.pop()
        if k == 0:
          if state[n] == 2:
            continue
          if state[n] == 1:
            raise GraphError("the value graph has a cycle")
          state[n] = 1
        ins = self._nodes[n].inputs
        if k < len(ins):
          stack.append((n, k + 1))
          child = ins[k]
          if state[child] == 1:
            raise GraphError("the value graph has a cycle")
          if state[child] == 0:
            stack.append((child, 0))
        else:
          state[n] = 2
          order.append(n)
    # Registers: lowest free at each instruction; freed after the last read (the outputs never).
    pinned = set(outputs)
    last_read: dict[int, int] = {}
    for pos, n in enumerate(order):
      for i in self._nodes[n].inputs:
        last_read[i] = pos
    reg: dict[int, int] = {}
    free: list[int] = []
    nreg = 0
    for pos, n in enumerate(order):
      for i in set(self._nodes[n].inputs):
        if last_read.get(i) == pos and i not in pinned:
          free.append(reg[i])
      if free:
        free.sort()
        reg[n] = free.pop(0)
      else:
        reg[n] = nreg
        nreg += 1
    # Tables.
    code = np.zeros((len(order), CODE_WIDTH_COLUMNS), I32)
    args: list[int] = []
    params: list[np.ndarray] = []
    bindings: list[list[int]] = []
    image_bind: dict[int, int] = {}
    nparam = 0
    occlusions = 0
    for pos, n in enumerate(order):
      node = self._nodes[n]
      p0, npr, sub = nparam, len(node.params), node.sub
      if node.op == Op.OCCLUSION:
        if occlusions == MAX_OCCLUSIONS:
          raise GraphError(f"a material reads at most {MAX_OCCLUSIONS} different occlusion values")
        sub, occlusions = occlusions, occlusions + 1
      if node.op == Op.IMAGE:
        assert node.image is not None
        image_bind[n] = len(bindings)
        bindings.append([Binding.IMAGE, reg[n], node.image[0], node.image[1]])
        p0, npr = image_bind[n], 0
      else:
        params.append(node.params)
        if node.option & OPTION_VARIABLE:
          self.variables.append((node.source, range(nparam, nparam + npr)))
        nparam += npr
      code[pos] = [node.op, node.width, reg[n], len(args), len(node.inputs), p0, npr, mode(sub, node.output, node.option)]
      args.extend(reg[i] for i in node.inputs)
    leaves = np.zeros((len(leaf_rows), LEAF_COLUMNS), I32)
    for j, (mat, binds, wnode) in enumerate(leaf_rows):
      leaves[j] = [mat, len(bindings), len(binds), reg[wnode] if wnode >= 0 else -1]
      for semantic, n in binds:
        bindings.append([semantic, reg[n], -1, -1])
    vol_row = -1
    if vol_nodes:
      vol_row = len(bindings)
      bindings.extend([b, reg[n], -1, -1] for b, n in vol_nodes)
    weights = np.asarray([[k, l, r, reg[f] if f >= 0 else -1] for k, l, r, f in weight_rows], I32).reshape(-1, WEIGHT_COLUMNS)
    roots = np.asarray([[0, len(order), nreg, 0, len(leaf_rows), 0, len(weight_rows), vol_row]], I32)
    return GraphProgram(
      code=code,
      args=np.asarray(args, I32),
      params=np.ascontiguousarray(np.concatenate(params) if params else np.zeros((0, 4), np.float32), F32),
      roots=roots,
      leaves=leaves,
      weights=weights,
      bindings=np.asarray(bindings, I32).reshape(-1, BINDING_COLUMNS),
    )


# ------------------------------------------------------------------------------------------------
# Host folding of the closed-form ops (float32 results, the device's precision).


def _math(op: int, a: float, b: float, c: float) -> float:
  """Blender's Math node operation `op` (DNA value) of a, b, c, with Cycles' safe variants."""
  name = enum_name("math.operation", op)
  table = {
    "ADD": lambda: a + b,
    "SUBTRACT": lambda: a - b,
    "MULTIPLY": lambda: a * b,
    "DIVIDE": lambda: _safe_divide(a, b),
    "POWER": lambda: _safe_pow(a, b),
    "LOGARITHM": lambda: 0.0 if a <= 0.0 or b <= 0.0 else _safe_divide(math.log(a), math.log(b)),
    "SQRT": lambda: math.sqrt(max(a, 0.0)),
    "INVERSE_SQRT": lambda: 1.0 / math.sqrt(a) if a > 0.0 else 0.0,
    "ABSOLUTE": lambda: abs(a),
    "RADIANS": lambda: a * (math.pi / 180.0),
    "DEGREES": lambda: a * (180.0 / math.pi),
    "MINIMUM": lambda: min(a, b),
    "MAXIMUM": lambda: max(a, b),
    "LESS_THAN": lambda: float(a < b),
    "GREATER_THAN": lambda: float(a > b),
    "ROUND": lambda: math.floor(a + 0.5),
    "FLOOR": lambda: math.floor(a),
    "CEIL": lambda: math.ceil(a),
    "FRACT": lambda: a - math.floor(a),
    "MODULO": lambda: math.fmod(a, b) if b != 0.0 else 0.0,
    "FLOORED_MODULO": lambda: a - math.floor(a / b) * b if b != 0.0 else 0.0,
    "TRUNC": lambda: math.floor(a) if a >= 0.0 else math.ceil(a),
    "SNAP": lambda: math.floor(_safe_divide(a, b)) * b,
    "WRAP": lambda: a - (b - c) * math.floor((a - c) / (b - c)) if b != c else c,
    "PINGPONG": lambda: abs(_fract((a - b) / (b * 2.0)) * b * 2.0 - b) if b != 0.0 else 0.0,
    "SINE": lambda: math.sin(a),
    "COSINE": lambda: math.cos(a),
    "TANGENT": lambda: math.tan(a),
    "SINH": lambda: math.sinh(a),
    "COSH": lambda: math.cosh(a),
    "TANH": lambda: math.tanh(a),
    "ARCSINE": lambda: math.asin(min(max(a, -1.0), 1.0)),
    "ARCCOSINE": lambda: math.acos(min(max(a, -1.0), 1.0)),
    "ARCTANGENT": lambda: math.atan(a),
    "ARCTAN2": lambda: 0.0 if a == 0.0 and b == 0.0 else math.atan2(a, b),
    "SIGN": lambda: 0.0 if a == 0.0 else math.copysign(1.0, a),
    "EXPONENT": lambda: math.exp(a) if a < 88.0 else math.inf,
    "COMPARE": lambda: float(a == b or abs(a - b) <= max(c, _FLT_EPSILON)),
    "MULTIPLY_ADD": lambda: a * b + c,
    "SMOOTH_MIN": lambda: _smoothmin(a, b, c),
    "SMOOTH_MAX": lambda: -_smoothmin(-a, -b, c),
  }
  try:
    return float(table[name]())
  except (OverflowError, ValueError):
    return math.inf


# float32's machine epsilon (Cycles' FLT_EPSILON).
_FLT_EPSILON: Final = float(np.finfo(np.float32).eps)


def _fract(x: float) -> float:
  """The fractional part x - floor(x)."""
  return x - math.floor(x)


def _safe_divide(a: float, b: float) -> float:
  """The quotient a / b, 0 where b is 0 (Cycles' safe_divide)."""
  return a / b if b != 0.0 else 0.0


def _safe_pow(a: float, b: float) -> float:
  """Cycles' safe_powf: 0 for a negative base with a non-integer exponent, x^0 = 1, 0^y = 0."""
  if a < 0.0 and b != float(math.trunc(b)):
    return 0.0
  if b == 0.0:
    return 1.0
  if a == 0.0:
    return 0.0
  return math.pow(a, b)


def _smoothmin(a: float, b: float, c: float) -> float:
  """Cycles' smoothminf (cubic, width c)."""
  if c != 0.0:
    h = max(c - abs(a - b), 0.0) / c
    return min(a, b) - h * h * h * c * (1.0 / 6.0)
  return min(a, b)


def fold(op: Op, sub: int, output: int, option: int, values: Sequence[np.ndarray], params: np.ndarray) -> np.ndarray | None:
  """The float32 [4] value of a closed-form op of constant inputs (None: not folded here)."""
  v = [np.asarray(x, np.float64) for x in values]
  out = np.zeros(4, np.float64)
  if op == Op.MATH:
    r = _math(sub, float(v[0][0]), float(v[1][0]), float(v[2][0]))
    if option & OPTION_CLAMP:
      r = min(max(r, 0.0), 1.0)
    out[0] = r
  elif op == Op.SEPARATE and sub == 0:
    out[0] = v[0][output]
  elif op == Op.COMBINE and sub == 0:
    out[:3] = [v[0][0], v[1][0], v[2][0]]
  elif op == Op.SPLAT:
    out[:] = v[0][0]
  elif op == Op.CLAMP01:
    out[:] = np.clip(v[0], 0.0, 1.0)
  elif op == Op.ONE_MINUS:
    out[:] = 1.0 - v[0]
  elif op == Op.MUL:
    out[:] = v[0] * v[1]
  elif op == Op.DOT:
    out[0] = float(np.dot(v[0][:3], v[1][:3]))
  elif op == Op.COLOR_TO_SCALAR:
    out[0] = float(np.dot(v[0][:3], params[0, :3])) if sub == 0 else float(v[0][:3].mean())
  else:
    return None
  return out.astype(np.float32)
