"""The kernel-code list (`core/build/kernel_cache/kernel_code.py`) is whole: every module with
device code is listed (in the PTX list or as a plain Warp module), kernel code reads host modules
only through the listed constants and host-only names, and the OptiX programs' generated code comes
from the PTX list only."""

from __future__ import annotations

import ast
import enum
import importlib
import re
from pathlib import Path

import pytest
from conftest import REPO

from raywarp.cache import code_version
from raywarp.core.build.kernel_cache import kernel_code

ROOT = REPO / "raywarp"
# A device-code definition: Warp's decorators or calls, a native builtin, CUDA source in a string.
_DEVICE_CALLS = frozenset({
  "wp.func",
  "wp.kernel",
  "wp.struct",
  "wp.func_native",
  "wp.build_experimental.add_builtin",
  "_warp_build.add_builtin",
})
_CUDA = re.compile(r"#include\s*<|__device__|__forceinline__")
# Host values hashed by value when kernel code reads them (`HOST_CONSTANTS`; an enum class by its
# members).
_DATA = (bool, int, float, str, bytes, tuple, list, dict, frozenset, set, enum.Enum, enum.EnumType)


def _name(path: Path) -> str:
  """The dotted module name of a raywarp source file."""
  parts = list(path.relative_to(REPO).with_suffix("").parts)
  return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _sources() -> dict[str, ast.Module]:
  """Every raywarp module's syntax tree, by dotted name."""
  return {_name(p): ast.parse(p.read_text()) for p in sorted(ROOT.rglob("*.py")) if "__pycache__" not in p.parts}


def _callee(node: ast.expr) -> str:
  """A decorator's or call's callee as text (`wp.func(inline=False)` -> "wp.func")."""
  return ast.unparse(node.func if isinstance(node, ast.Call) else node)


def _device_code(tree: ast.Module) -> bool:
  """Whether a module defines device code."""
  for node in ast.walk(tree):
    if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and any(_callee(d) in _DEVICE_CALLS for d in node.decorator_list):
      return True
    if isinstance(node, ast.Call) and _callee(node) in _DEVICE_CALLS:
      return True
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and _CUDA.search(node.value):
      return True
  return False


def _runtime_nodes(tree: ast.Module) -> list[ast.AST]:
  """The nodes of `tree` outside `if TYPE_CHECKING:` blocks."""
  hidden: set[int] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
      hidden.update(id(n) for n in ast.walk(node))
  return [n for n in ast.walk(tree) if id(n) not in hidden]


def _host_imports(name: str, tree: ast.Module, kernel: set[str], modules: set[str]) -> list[tuple[str, str, str]]:
  """(source module, imported name or "*" for a whole module, local alias) of every raywarp
  import of kernel-code module `name` from a module outside `kernel` (any depth, but typing-only
  imports)."""
  out = []
  for node in _runtime_nodes(tree):
    if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("raywarp"):
      for alias in node.names:
        whole = f"{node.module}.{alias.name}"
        if whole in modules:
          if whole not in kernel:
            out.append((whole, "*", alias.asname or alias.name))
        elif node.module not in kernel:
          out.append((node.module, alias.name, alias.asname or alias.name))
    elif isinstance(node, ast.Import):
      out += [(a.name, "*", a.asname or a.name) for a in node.names if a.name.startswith("raywarp") and a.name not in kernel]
  return out


def _attributes(tree: ast.Module, alias: str) -> set[str]:
  """The attributes read on local name `alias` (`alias.x`)."""
  return {
    n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == alias
  }


def test_every_device_code_module_is_listed() -> None:
  """A module defining device code is kernel code (`PTX_PACKAGES` / `PTX_MODULES`) or a plain Warp
  module (`WARP_MODULES`); the lists name existing device-code modules only."""
  sources = _sources()
  kernel = set(kernel_code.ptx_modules())
  device = {name for name, tree in sources.items() if _device_code(tree)}
  assert not (kernel & kernel_code.WARP_MODULES)
  missing = sorted(device - kernel - kernel_code.WARP_MODULES)
  assert not missing, f"device code outside kernel_code's lists (PTX or WARP_MODULES): {missing}"
  assert set(kernel_code.PTX_MODULES) <= set(sources)
  stale = sorted(kernel_code.WARP_MODULES - device)
  assert not stale, f"WARP_MODULES without device code: {stale}"


def test_kernel_code_reads_host_modules_only_through_the_listed_names() -> None:
  """Every name a kernel-code module imports from host code is a listed constant (data, hashed by
  value) or a listed host-only object (no data); the tables hold no unused entry."""
  sources = _sources()
  kernel = set(kernel_code.ptx_modules())
  constants = {(m, n) for m, names in kernel_code.HOST_CONSTANTS.items() for n in names}
  host = {(m, n) for m, names in kernel_code.HOST_ONLY.items() for n in names}
  used: set[tuple[str, str]] = set()
  errors = []
  for name in sorted(kernel):
    tree = sources[name]
    for module, imported, alias in _host_imports(name, tree, kernel, set(sources)):
      source = importlib.import_module(module)
      if imported == "*":
        # A whole host module: what kernel code reads of it is host-only, or a listed constant.
        reads = {(module, a) for a in _attributes(tree, alias) if isinstance(getattr(source, a, None), _DATA)}
        errors += [f"{name}: {m}.{a} is data, not in HOST_CONSTANTS" for m, a in sorted(reads - constants)]
        used |= reads | {(module, "*")}
        entry = (module, "*")
      else:
        value = getattr(source, imported)
        entry = (module, imported)
        if isinstance(value, _DATA) and entry not in constants:
          errors.append(f"{name}: {module}.{imported} is data, not in HOST_CONSTANTS")
        if not isinstance(value, _DATA) and entry in constants:
          errors.append(f"{name}: {module}.{imported} is not data (HOST_ONLY, not HOST_CONSTANTS)")
      used.add(entry)
      if entry not in constants | host:
        errors.append(f"{name} imports {module}.{imported} from host code: list it in kernel_code (constant or host-only)")
  assert not errors, "\n".join(errors)
  stale = sorted((constants | host) - used)
  assert not stale, f"kernel_code entries no kernel-code module imports: {stale}"


def test_kernel_version_covers_kernel_code_and_constants_only(monkeypatch: pytest.MonkeyPatch) -> None:
  """The digest holds the kernel-code files and the host constants' values, no host module (the
  routing tables, resolve, upload, the adapters)."""
  names = set(kernel_code.sources())
  assert "raywarp.core.trace.optix.device/thin_programs.py" in names
  assert "raywarp.core.kernels/wf_primary.py" in names
  host = ("class_sets", "tiers", "resolve", "renderer", "upload", "mujoco", "newton", "launch.py", "pipeline.py")
  assert not [n for n in names if any(h in n for h in host)]
  before = kernel_code.version()
  fields = importlib.import_module("raywarp.settings.fields")
  monkeypatch.setattr(fields, "LAYOUTS", {**fields.LAYOUTS, "new": 9})
  assert kernel_code.version() != before


def test_a_function_edit_changes_its_own_part_only() -> None:
  """`code_units`: a top-level function's edit changes its part alone, a module-level constant's the
  module's rest alone, a comment or docstring nothing."""
  name, data = next((n, d) for n, d in kernel_code._files() if n.endswith("shade/lights/punctual.py"))
  parts = code_version.code_units([(name, data)])
  fn = next(u for u in parts if u.split(":", 1)[1])
  body = ast.parse(data).body
  node = next(n for n in body if isinstance(n, ast.FunctionDef) and f"{name}:{n.name}" == fn)
  lines = data.decode().splitlines(keepends=True)
  indent = " " * (node.body[-1].col_offset)
  edited = "".join([*lines[: node.end_lineno], f"{indent}_unused = 1\n", *lines[node.end_lineno :]]).encode()
  changed = code_version.code_units([(name, edited)])
  assert {u for u in parts if parts[u] != changed[u]} == {fn}
  constant = code_version.code_units([(name, data + b"\nX_NEW = 1\n")])
  assert {u for u in parts if parts[u] != constant[u]} == {f"{name}:"}
  assert code_version.code_units([(name, data + b"\n# a comment\n")]) == parts


def test_optix_programs_generate_code_of_the_kernel_list_only() -> None:
  """Every function and struct in the thin OptiX module's generated code is defined in a
  kernel-code module (or outside raywarp: Warp)."""
  import warp as wp

  from raywarp.core.trace.optix.device import intrinsics as device
  from raywarp.core.trace.optix.device import thin_programs

  if device.include_dir() is None:
    pytest.skip("the OptiX SDK headers are not installed")
  from warp._src.context import ModuleBuilder

  kernel = set(kernel_code.ptx_modules())
  found: set[str] = set()
  module = thin_programs.build_thin()
  options = module.resolve_options(wp.config, block_dim=256)
  builder = ModuleBuilder(module, options | {"output_arch": None, "block_dim": 256})
  builder.codegen("cuda")
  found |= {getattr(getattr(fn, "func", None), "__module__", "") or "" for fn in builder.functions}
  found |= {getattr(getattr(st, "cls", None), "__module__", "") or "" for st in builder.structs}
  ours = {m for m in found if m.startswith("raywarp")}
  assert "raywarp.core.trace.optix.device.thin_programs" in ours
  assert not ours - kernel, f"generated from modules outside kernel_code: {sorted(ours - kernel)}"


def test_scoped_program_digest_isolates_optix_programs_and_ignores_comments(monkeypatch: pytest.MonkeyPatch) -> None:
  """`kernel_code.program_digest(scope)` invalidates only the OptiX programs whose scope includes
  the edited module, and ignores comments/whitespace via AST normalization."""
  thin_srcs = kernel_code.sources("thin")
  fast_srcs = kernel_code.sources("fast")
  rich_srcs = kernel_code.sources("rich")
  assert "raywarp.core.trace.optix.device/thin_fast_rich_programs.py" in rich_srcs
  assert "raywarp.core.trace.optix.device/thin_fast_rich_programs.py" not in fast_srcs
  assert "raywarp.core.trace.optix.device/thin_fast_rich_programs.py" not in thin_srcs
  assert "raywarp.core.trace.optix.device/thin_fast_programs.py" in fast_srcs
  assert "raywarp.core.trace.optix.device/thin_fast_programs.py" not in thin_srcs
  for scope in ("thin", "fast", "rich"):
    assert "raywarp.core.kernels/wf_primary.py" not in kernel_code.sources(scope)

  orig_files = kernel_code._files
  before = {s: kernel_code.program_digest(s) for s in ("thin", "fast", "rich")}

  from typing import Literal

  def _with_edit(target_suffix: str, append: bytes):
    def _patched(scope: Literal["all", "fast", "rich", "thin"] = "all"):
      return [(n, d + append if n.endswith(target_suffix) else d) for n, d in orig_files(scope)]

    return _patched

  # Comment edit to rich_programs changes nothing in any scope.
  kernel_code._sources_digest.cache_clear()
  monkeypatch.setattr(kernel_code, "_files", _with_edit("thin_fast_rich_programs.py", b"\n# pure comment\n"))
  assert {s: kernel_code.program_digest(s) for s in ("thin", "fast", "rich")} == before

  # Semantic edit to rich_programs invalidates only "rich", not "thin" or "fast".
  kernel_code._sources_digest.cache_clear()
  monkeypatch.setattr(kernel_code, "_files", _with_edit("thin_fast_rich_programs.py", b"\n_W5_SENTINEL = 1\n"))
  after = {s: kernel_code.program_digest(s) for s in ("thin", "fast", "rich")}
  assert after["thin"] == before["thin"]
  assert after["fast"] == before["fast"]
  assert after["rich"] != before["rich"]
  kernel_code._sources_digest.cache_clear()
