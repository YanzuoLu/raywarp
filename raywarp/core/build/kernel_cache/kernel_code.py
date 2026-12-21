"""The raywarp code a prebuilt OptiX program depends on: the one list of kernel-generating code.

A build's PTX is valid for the code it was generated from: an AST-normalized digest
(`program_digest` / `version`) of the kernel-code modules it depends on and the host constants
kernel code reads (`HOST_CONSTANTS`, by value). Comment, docstring, and formatting edits never
invalidate cached PTX, and editing plain Warp post-processing modules (`bloom.py`, `auto.py`,
`history.py`, `deferred.py`, `lut.py`, ...) never invalidates OptiX PTX.

The other modules that define device code (`WARP_MODULES`: structure builds, uploads, post-process
passes, sensors, the adapters' bindings) compile as plain Warp modules, which Warp's kernel cache
names by a content hash of their generated code: nothing needs an external digest.
"""

from __future__ import annotations

import ast
import enum
import functools
import hashlib
import importlib
import importlib.util
import sys
from pathlib import Path
from typing import Final, Literal

from raywarp.cache.code_digest import strip_docstrings, tree_digest
from raywarp.cache.code_version import CODE_SUFFIXES, code_digest, code_files

# Packages whose every module is OptiX-reachable kernel code (device functions, their factories
# and constants). Plain Warp post-processing modules (`bloom`, `auto`, `history`, `deferred`,
# `dof`, `sss`, `lut`) stay in `WARP_MODULES` so editing them never invalidates OptiX PTX.
PTX_PACKAGES: Final = (
  "raywarp.core.kernels",
  "raywarp.core.shade",
  "raywarp.core.trace.accel",
  "raywarp.core.trace.optix.device",
  "raywarp.core.trace.rays",
)
# Kernel-code modules outside those packages: shape/Warp types and the small shared post helpers
# imported by OptiX / shading device code.
PTX_MODULES: Final = (
  "raywarp._base.types",
  "raywarp._base.warp_types",
  "raywarp.core.post.display.helpers",
  "raywarp.core.post.grading.color",
  "raywarp.core.post.grading.colorimetry",
  "raywarp.core.post.grading.look",
  "raywarp.core.post.grading.transform",
  "raywarp.core.post.temporal.state",
)
# Modules with device code that never reach the OptiX programs: plain Warp modules, named in
# Warp's kernel cache by their generated code's hash.
WARP_MODULES: Final = frozenset({
  "raywarp.core.outputs.bboxes",
  "raywarp.core.outputs.camera_export",
  "raywarp.core.outputs.ground_truth",
  "raywarp.core.outputs.pointcloud",
  "raywarp.core.pipeline.baked",
  "raywarp.core.pipeline.cameras",
  "raywarp.core.pipeline.platform.cadence",
  "raywarp.core.pipeline.textures.compressed",
  "raywarp.core.pipeline.textures.dynamic",
  "raywarp.core.pipeline.worlds.active",
  "raywarp.core.pipeline.derive.kernels",
  "raywarp.core.pipeline.worlds.optics",
  "raywarp.core.pipeline.worlds.tables",
  "raywarp.core.pipeline.worlds.validator_kernels",
  "raywarp.core.post.aa.taa",
  "raywarp.core.post.aa.tsr",
  "raywarp.core.post.decals",
  "raywarp.core.post.denoise.svgf",
  "raywarp.core.post.display.bloom",
  "raywarp.core.post.display.deferred",
  "raywarp.core.post.display.dof",
  "raywarp.core.post.display.lens",
  "raywarp.core.post.display.sss",
  "raywarp.core.post.exposure.auto",
  "raywarp.core.post.exposure.source",
  "raywarp.core.post.grading.lut",
  "raywarp.core.post.sensor.effects",
  "raywarp.core.post.sensor.inputs",
  "raywarp.core.post.sensor.isp",
  "raywarp.core.post.temporal.history",
  "raywarp.core.sensors.lidar",
  "raywarp.core.sensors.radar",
  "raywarp.core.sensors.ultrasonic",
  "raywarp.core.trace.optix.accel",
  "raywarp.core.trace.optix.dynamic",
  "raywarp.core.trace.optix.instances",
  "raywarp.core.trace.optix.mesh_inputs",
  "raywarp.core.trace.optix.omm.kernels",
  "raywarp.core.trace.optix.rich_post",
  "raywarp.core.trace.optix.thin_fast_software_rich",
  "raywarp.core.trace.optix.thin_software",
  "raywarp.core.trace.queries",
  "raywarp.core.trace.optix.gi_rays",
  "raywarp.integrations.isaaclab.kernels",
  "raywarp.integrations.mujoco.capabilities",
  "raywarp.integrations.mujoco.from_usd",
  "raywarp.integrations.mujoco.hfield",
  "raywarp.integrations.mujoco.render_context",
  "raywarp.integrations.mujoco.skybox",
  "raywarp.integrations.newton.binding",
  "raywarp.integrations.newton.deformables",
  "raywarp.integrations.newton.headless.frames",
  "raywarp.integrations.newton.sensor.kernels",
  "raywarp.scene.liquid",
  "raywarp.video.colour",
})  # fmt: skip
# Data that kernel code reads from host modules (enum codes and classes, colour constants):
# module -> names, hashed by value (`repr`; an enum class by its members), so their modules stay
# host code.
HOST_CONSTANTS: Final = {
  "raywarp.core.trace.optix.api": ("VERSION",),
  "raywarp.scene.images.colorspace": ("REC709_Y",),
  "raywarp.scene.lighting.ies_profile": ("COARSE_KNOTS", "KIND_C"),
  "raywarp.scene.lighting.photometry": (
    "DAYLIGHT_RANGE",
    "DAYLIGHT_SPLIT",
    "DAYLIGHT_X_HIGH",
    "DAYLIGHT_X_LOW",
    "PLANCKIAN_RANGE",
    "PLANCKIAN_U",
    "PLANCKIAN_V",
  ),
  "raywarp.scene.model.shader_graph": (
    "BINDING_REGISTER",
    "BINDING_SEMANTIC",
    "BINDING_TEXTURE",
    "CODE_ARG",
    "CODE_DST",
    "CODE_MODE",
    "CODE_NPARAM",
    "CODE_OP",
    "CODE_PARAM",
    "LEAF_BINDING",
    "LEAF_MATERIAL",
    "LEAF_NBINDING",
    "LEAF_WEIGHT",
    "OPTION_CLAMP",
    "ROOT_CODE",
    "ROOT_LEAF",
    "ROOT_NCODE",
    "ROOT_NLEAF",
    "ROOT_VOLUME",
    "Binding",
    "Op",
  ),
  "raywarp.settings.fields": ("LAYOUTS", "MISS_DEPTHS"),
}
# Host objects (functions, classes, modules) that kernel-code modules import and use on the host
# only (bakes, caches, launch helpers, device queries, the settings types an output word is
# derived from: the word is run-time data, a module's bound value): module -> names ("*": the
# module itself, imported whole).
HOST_ONLY: Final = {
  "raywarp._base.records": ("record_field",),
  "raywarp._base.warp_structs": ("struct_mirror", "warp_struct"),
  "raywarp._native": ("OPTIX_INCLUDE_DIR",),
  "raywarp.core.build.kernel_cache.kernel_code": ("*",),
  "raywarp.core.build.kernel_cache.local_cache": ("ModuleRecord",),
  "raywarp.core.build.variants.tiers": ("*",),
  "raywarp.core.pipeline.cameras": ("bundle_rays_for_lens",),
  "raywarp.core.pipeline.gpu_scene.deformables": ("surface_triangles",),
  "raywarp.core.pipeline.platform.bake_cache": ("*",),
  "raywarp.core.pipeline.platform.cadence": ("Cadence",),
  "raywarp.core.pipeline.platform.device": (
    "device_caps",
    "host_copy",
    "launch_bands",
    "optix_fast_max_registers",
    "optix_rich_max_registers",
  ),
  "raywarp.core.pipeline.platform.launches": ("CachedLaunch",),
  "raywarp.core.pipeline.textures.uploader": ("MipTexture2D", "box_chain"),
  "raywarp.core.trace.optix.api": ("*",),
  "raywarp.scene.images.latlong": ("latlong_directions", "latlong_uv", "texel_solid_angles"),
  "raywarp.scene.lighting.ies_profile": ("*", "IesGrid"),
  "raywarp.settings": ("GI",),
  "raywarp.settings.outputs": (
    "DepthOutput",
    "FloatOutput",
    "LuminanceOutput",
    "NormalOutput",
    "OutputSpec",
    "Outputs",
    "ShadowOutput",
    "is_kind",
  ),
}

type OptixProgramScope = Literal["all", "thin", "fast", "rich"]

# Wavefront-only Warp kernel modules never inlined into any OptiX PTX.
_WAVEFRONT_ONLY_SUFFIXES: Final = (
  "raywarp.core.kernels/wf_primary.py",
  "raywarp.core.kernels/wf_secondary.py",
  "raywarp.core.kernels/wf_finalize.py",
  "raywarp.core.kernels/wf_gi.py",
)
# Per-OptiX-program exclusions over `sources()` so editing one OptiX program (or wavefront/post
# helpers it does not call) never invalidates unrelated OptiX PTX caches.
_SCOPE_EXCLUDES: Final[dict[OptixProgramScope, tuple[str, ...]]] = {
  "all": (),
  "thin": (
    *_WAVEFRONT_ONLY_SUFFIXES,
    "raywarp.core.trace.optix.device/thin_fast_common.py",
    "raywarp.core.trace.optix.device/thin_fast_programs.py",
    "raywarp.core.trace.optix.device/thin_fast_rich_programs.py",
    "raywarp/core/post/display/helpers.py",
    "raywarp.core.shade/ao/",
  ),
  "fast": (
    *_WAVEFRONT_ONLY_SUFFIXES,
    "raywarp.core.trace.optix.device/thin_fast_rich_programs.py",
    "raywarp/core/post/display/helpers.py",
    "raywarp.core.shade/ao/",
    "raywarp.core.shade/shadows/compaction.py",
  ),
  "rich": (
    *_WAVEFRONT_ONLY_SUFFIXES,
    "raywarp.core.shade/ao/",
  ),
}


def ptx_modules() -> tuple[str, ...]:
  """Every kernel-code module (`PTX_PACKAGES`' modules, `PTX_MODULES`): dotted names, sorted."""
  dotted = set(PTX_MODULES)
  for name, _ in code_files(*PTX_PACKAGES):
    if name.endswith(".py"):
      package, rel = name.split("/", 1)
      dotted.add(".".join((package, *rel.removesuffix(".py").split("/"))).removesuffix(".__init__"))
  return tuple(sorted(dotted))


def sources(scope: OptixProgramScope = "all") -> dict[str, Path]:
  """Kernel-code files for `scope` by name (`"<package>/<path>"` for packages, `"<module>.py"` for
  `PTX_MODULES`): its path."""
  out: dict[str, Path] = {}
  for package in PTX_PACKAGES:
    mod = sys.modules.get(package)
    roots = getattr(mod, "__path__", None) if mod is not None else None
    if not roots:
      spec = importlib.util.find_spec(package)
      roots = None if spec is None else spec.submodule_search_locations
    if not roots:
      raise ModuleNotFoundError(f"{package} (kernel_code.PTX_PACKAGES) is not a package")
    for root in map(Path, roots):
      out |= {f"{package}/{f.relative_to(root).as_posix()}": f for f in sorted(root.rglob("*")) if _code(f)}
  for name in PTX_MODULES:
    mod = sys.modules.get(name)
    origin = getattr(mod, "__file__", None) if mod is not None else None
    if origin is None:
      spec = importlib.util.find_spec(name)
      origin = None if spec is None else spec.origin
    if origin is None:
      raise ModuleNotFoundError(f"{name} (kernel_code.PTX_MODULES) is not a module")
    out[name.replace(".", "/") + ".py"] = Path(origin)
  excludes = _SCOPE_EXCLUDES[scope]
  if not excludes:
    return out
  return {k: v for k, v in out.items() if not any(k == ex or k.startswith(ex) for ex in excludes)}


def _code(file: Path) -> bool:
  """Whether `file` is a code file `code_files` reads."""
  return file.suffix in CODE_SUFFIXES and "__pycache__" not in file.parts and file.is_file()


def _files(scope: OptixProgramScope = "all") -> list[tuple[str, bytes]]:
  """(name, content) of the kernel-code files (`sources(scope)`)."""
  return [(name, path.read_bytes()) for name, path in sorted(sources(scope).items())]


def _constants() -> list[tuple[str, bytes]]:
  """("<module>:<name>", repr bytes) of every `HOST_CONSTANTS` value (an enum class: its members'
  names and values)."""
  out = []
  for module, names in HOST_CONSTANTS.items():
    for name in names:
      value = getattr(importlib.import_module(module), name)
      if isinstance(value, enum.EnumType):
        value = [(m.name, m.value) for m in value]
      out.append((f"{module}:{name}", repr(value).encode()))
  return out


@functools.cache
def _sources_digest(scope: OptixProgramScope) -> str:
  """Cached AST-normalized digest of the kernel-code sources for `scope` (comments, docstrings,
  and formatting edits never invalidate it)."""
  return code_digest(_files(scope))


def program_digest(scope: OptixProgramScope = "all") -> str:
  """AST-normalized digest of the kernel code and `HOST_CONSTANTS` values for OptiX `scope`
  (`"thin"`, `"fast"`, `"rich"`, or `"all"`)."""
  h = hashlib.blake2b(digest_size=12)
  h.update(_sources_digest(scope).encode())
  h.update(b"\0")
  for name, value in _constants():
    h.update(f"{name}\0".encode() + value + b"\0")
  return h.hexdigest()


_RICH_SRC_KEY: Final = "raywarp.core.trace.optix.device/thin_fast_rich_programs.py"


def _eval_rich_kind_guard(node: ast.expr, env: dict[str, bool]) -> bool | None:
  """Evaluates a boolean guard over known `build_thin_fast_rich_kind` kind flags, or `None`."""
  if isinstance(node, ast.Name):
    return env.get(node.id)
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
    val = _eval_rich_kind_guard(node.operand, env)
    return None if val is None else not val
  if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
    vals = [_eval_rich_kind_guard(v, env) for v in node.values]
    if any(v is None for v in vals):
      return None
    return all(vals) if isinstance(node.op, ast.And) else any(vals)
  return None


def _prune_rich_kind_ast(data: bytes, kind: str) -> str:
  """Returns canonical docstring-stripped AST digest of `thin_fast_rich_programs.py` with
  top-level branches inside `build_thin_fast_rich_kind` statically unreachable for `kind`
  stripped (editing `bounce` never invalidates `refl`/`glass`/`spp` PTX caches)."""
  is_refl = kind == "refl"
  is_glass = kind == "glass"
  is_glass_opaque = kind == "glass_opaque"
  is_spp = kind == "spp"
  is_bounce = kind == "bounce"
  is_glass_bounce = kind == "glass_bounce"
  is_any_bounce = is_bounce or is_glass_bounce
  is_any_glass = is_glass or is_glass_opaque or is_glass_bounce
  need_bounce_shader = is_spp or is_any_bounce
  env = {
    "is_refl": is_refl,
    "is_glass": is_glass,
    "is_glass_opaque": is_glass_opaque,
    "is_spp": is_spp,
    "is_bounce": is_bounce,
    "is_glass_bounce": is_glass_bounce,
    "is_any_bounce": is_any_bounce,
    "is_any_glass": is_any_glass,
    "need_bounce_shader": need_bounce_shader,
  }
  tree = strip_docstrings(data)
  for stmt in tree.body:
    if isinstance(stmt, ast.FunctionDef) and stmt.name == "build_thin_fast_rich_kind":
      new_body: list[ast.stmt] = []
      for sub in stmt.body:
        if isinstance(sub, ast.If):
          cond = _eval_rich_kind_guard(sub.test, env)
          if cond is True:
            new_body.extend(sub.body)
            continue
          if cond is False:
            new_body.extend(sub.orelse)
            continue
        new_body.append(sub)
      stmt.body = new_body or [ast.Pass()]
      break
  return tree_digest(tree)


@functools.cache
def _rich_kind_sources_digest(kind: str, ies: bool, light_bvh: bool, light_linking: bool) -> str:
  """Cached per-kind, per-feature AST-normalized digest for split rich OptiX PTX."""
  is_any_glass = kind in ("glass", "glass_opaque", "glass_bounce")
  excludes: list[str] = []
  if not ies:
    excludes.extend(("raywarp.core.shade/lights/ies.py", "raywarp.core.shade/lights/ies_table.py"))
  if not light_bvh and not light_linking:
    excludes.append("raywarp.core.shade/lights/bvh.py")
  if not is_any_glass:
    excludes.append("raywarp.core.kernels/layer.py")
  if kind not in ("refl", "glass_opaque"):
    excludes.append("raywarp.core.shade/shadows/compaction.py")
  files: list[tuple[str, bytes]] = []
  rich_part = ""
  for name, path in sorted(sources("rich").items()):
    if any(name == ex or name.startswith(ex) for ex in excludes):
      continue
    if name == _RICH_SRC_KEY:
      rich_part = _prune_rich_kind_ast(path.read_bytes(), kind)
    else:
      files.append((name, path.read_bytes()))
  h = hashlib.blake2b(digest_size=12)
  h.update(code_digest(files).encode())
  h.update(b"\0")
  h.update(rich_part.encode())
  return h.hexdigest()


def rich_program_digest(
  kind: str,
  *,
  ies: bool = False,
  light_bvh: bool = False,
  light_linking: bool = False,
) -> str:
  """Per-kind, per-feature AST-normalized digest for split rich OptiX PTX so editing one rich
  kind (e.g. `bounce`) or an unused feature (`ies`, `bvh`, `layer`) never invalidates other
  rich PTX caches."""
  h = hashlib.blake2b(digest_size=12)
  h.update(_rich_kind_sources_digest(kind, ies, light_bvh, light_linking).encode())
  h.update(b"\0")
  for name, value in _constants():
    h.update(f"{name}\0".encode() + value + b"\0")
  return h.hexdigest()


def version() -> str:
  """AST-normalized digest of all OptiX-reachable kernel code (`program_digest("all")`)."""
  return program_digest("all")
