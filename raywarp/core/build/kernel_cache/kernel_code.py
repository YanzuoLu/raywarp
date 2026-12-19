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

import functools
import hashlib
import importlib
import importlib.util
from pathlib import Path
from typing import Final, Literal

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
  "raywarp.core.post.aa.fxaa",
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
# Data that kernel code reads from host modules (enum codes, colour constants): module -> names,
# hashed by value (`repr`), so their modules stay host code.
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
    spec = importlib.util.find_spec(package)
    roots = None if spec is None else spec.submodule_search_locations
    if not roots:
      raise ModuleNotFoundError(f"{package} (kernel_code.PTX_PACKAGES) is not a package")
    for root in map(Path, roots):
      out |= {f"{package}/{f.relative_to(root).as_posix()}": f for f in sorted(root.rglob("*")) if _code(f)}
  for name in PTX_MODULES:
    spec = importlib.util.find_spec(name)
    if spec is None or spec.origin is None:
      raise ModuleNotFoundError(f"{name} (kernel_code.PTX_MODULES) is not a module")
    out[name.replace(".", "/") + ".py"] = Path(spec.origin)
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
  """("<module>:<name>", repr bytes) of every `HOST_CONSTANTS` value."""
  return [
    (f"{module}:{name}", repr(getattr(importlib.import_module(module), name)).encode())
    for module, names in HOST_CONSTANTS.items()
    for name in names
  ]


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


def version() -> str:
  """AST-normalized digest of all OptiX-reachable kernel code (`program_digest("all")`)."""
  return program_digest("all")
