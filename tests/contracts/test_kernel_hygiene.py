"""Horizontal kernel-hygiene contracts across `raywarp/`.

Guards against regressions of bug/codegen classes discovered during audits:
1. Every module defining a `@wp.kernel` disables autodiff (`enable_backward=False`) so Warp never
   generates unused backward kernels or bloats compile time / register usage.
2. No `wp.where(cond, ...)` eagerly indexes a device array using a variable guarded by `< 0`,
   `>= 0`, `!= -1`, or `< shape` (Warp evaluates both branches, causing GPU OOB reads).
"""

from __future__ import annotations

import ast

from conftest import REPO

ROOT = REPO / "raywarp"

# Wavefront factories inherit `_WF_MODULE_OPTIONS` (`enable_backward=False`) from `wf_common`.
_INHERITS_WF_MODULE_OPTIONS = frozenset({
  "raywarp/core/kernels/wf_finalize.py",
  "raywarp/core/kernels/wf_gi.py",
  "raywarp/core/kernels/wf_primary.py",
  "raywarp/core/kernels/wf_secondary.py",
})


def _kernel_files() -> list[tuple[str, str, ast.Module]]:
  out: list[tuple[str, str, ast.Module]] = []
  for p in sorted(ROOT.rglob("*.py")):
    if "__pycache__" in p.parts:
      continue
    src = p.read_text()
    tree = ast.parse(src)
    out.append((p.relative_to(REPO).as_posix(), src, tree))
  return out


def test_every_kernel_module_disables_backward() -> None:
  """Every module with `@wp.kernel` sets `enable_backward=False` (or uses `_WF_MODULE_OPTIONS`)."""
  missing: list[str] = []
  for rel, src, tree in _kernel_files():
    if rel in _INHERITS_WF_MODULE_OPTIONS:
      continue
    has_kernel = any(
      isinstance(n, ast.FunctionDef) and any("kernel" in ast.unparse(d) for d in n.decorator_list) for n in ast.walk(tree)
    )
    if has_kernel and "enable_backward" not in src:
      missing.append(rel)
  assert not missing, f"Kernel modules missing enable_backward=False: {missing}"


def test_no_eager_wp_where_bounds_guard_subscript() -> None:
  """`wp.where(idx < 0, fallback, arr[idx])` evaluates `arr[idx]` eagerly; use `if/else`."""
  offenders: list[str] = []
  for rel, _src, tree in _kernel_files():
    for n in ast.walk(tree):
      if not (isinstance(n, ast.Call) and ast.unparse(n.func) == "wp.where" and len(n.args) >= 3):
        continue
      cond = ast.unparse(n.args[0])
      # Look for simple negative/sentinel index guards like `s < 0`, `idx >= 0`, `idx != -1`.
      guarded_vars: set[str] = set()
      for cmp in ast.walk(n.args[0]):
        if isinstance(cmp, ast.Compare) and len(cmp.ops) == 1 and len(cmp.comparators) == 1:
          lhs, op, rhs = cmp.left, cmp.ops[0], cmp.comparators[0]
          rhs_src = ast.unparse(rhs)
          if isinstance(lhs, ast.Name) and (
            (isinstance(op, (ast.Lt, ast.GtE)) and rhs_src == "0")
            or (isinstance(op, (ast.NotEq, ast.Eq)) and rhs_src in ("-1", "0"))
          ):
            guarded_vars.add(lhs.id)
      if not guarded_vars:
        continue
      for branch in n.args[1:3]:
        for sub in ast.walk(branch):
          if not isinstance(sub, ast.Subscript):
            continue
          # Ignore vector component accesses like `v[0]`, `v[1]`, `v[2]`, `v[3]`.
          if isinstance(sub.slice, ast.Constant) and isinstance(sub.slice.value, int):
            continue
          slice_names = {id_node.id for id_node in ast.walk(sub.slice) if isinstance(id_node, ast.Name)}
          # Safe if wrapped in `wp.max(..., 0)` / `wp.clamp(...)`.
          slice_src = ast.unparse(sub.slice)
          if "wp.max(" in slice_src or "wp.clamp(" in slice_src:
            continue
          if slice_names & guarded_vars:
            offenders.append(f"{rel}:{n.lineno}: {ast.unparse(n)} (cond={cond})")
  assert not offenders, "Eager wp.where OOB subscript(s) found:\n" + "\n".join(offenders)
