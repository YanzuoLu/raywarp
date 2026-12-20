"""Offline PTX/CUBIN codegen regression audit for Wavefront, OptiX Thin, and Software BVH modules.

Compiles key Warp/OptiX modules offline via `wp.compile_aot_module(..., arch=89)` (zero GPU or
external CUDA CLI tools required: parses real `.cubin` ELF64 sections and `.ptx` text in pure
Python) and reports / asserts:
  - `0` `vprintf` external calls across every audited module
  - `0 B` `.local` memory across all 24 `optix_thin` entrypoints
  - per-kernel register count, static SMEM bytes, local spill / frame bytes, SASS instruction
    count, constant-parameter bytes, and offline compile time (with JSON export for CI).

Usage:
  python -m tools.ptx_audit --arch 89
  python -m tools.ptx_audit --arch 89 --suite fast --json /tmp/audit.json
  python -m tools.ptx_audit --arch 89 --targets wf_finalize_fast,optix_thin --json-stdout
"""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime
import importlib
import json
import os
import re
import struct
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, final

import warp as wp

# NVIDIA CUBIN ELF `.nv.info` attribute codes (cuda_elf.h / cuobjdump).
_EIFMT_NVAL: Final = 1
_EIFMT_BVAL: Final = 2
_EIFMT_HVAL: Final = 3
_EIFMT_SVAL: Final = 4
_EIATTR_FRAME_SIZE: Final = 0x11
_EIATTR_MIN_STACK_SIZE: Final = 0x12
_EIATTR_MAX_STACK_SIZE: Final = 0x23
_EIATTR_REGCOUNT: Final = 0x2F

# PTX type sizes in bytes for exact `.local` / `.shared` declaration accounting.
_PTX_TYPE_BYTES: Final[dict[str, int]] = {
  "b8": 1,
  "u8": 1,
  "s8": 1,
  "b16": 2,
  "u16": 2,
  "s16": 2,
  "f16": 2,
  "bf16": 2,
  "b32": 4,
  "u32": 4,
  "s32": 4,
  "f32": 4,
  "b64": 8,
  "u64": 8,
  "s64": 8,
  "f64": 8,
  "b128": 16,
  "v2": 2,
  "v4": 4,
}

_RE_VPRINTF_DECL: Final = re.compile(r"\.extern\s+\.func[^\n;]*\bvprintf\b")
_RE_VPRINTF_CALL: Final = re.compile(r"\bcall(?:\.uni)?\b[^\n;]*\bvprintf\b")
_RE_ENTRY_START: Final = re.compile(r"\.visible\s+\.entry\s+([A-Za-z0-9_.$]+)\s*\(")
_RE_MEM_DECL: Final = re.compile(
  r"^\s*\.(local|shared)\b(?:\s+\.align\s+\d+)?(?:\s+\.(v[24]))?\s+\.([a-z0-9]+)\s+[A-Za-z0-9_.$]+(?:\[(\d+)\])?\s*;"
)
_RE_REG_DECL: Final = re.compile(r"^\s*\.reg\s+\.[a-z0-9]+\s+%[a-zA-Z0-9_]+<(\d+)>\s*;")


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class CubinKernelMetrics:
  """Hardware SASS/ELF metrics extracted directly from a compiled `.cubin` binary."""

  kernel_name: str
  symbol_name: str
  registers: int
  smem_bytes: int
  local_bytes: int
  min_stack_bytes: int
  max_stack_bytes: int
  cmem_param_bytes: int
  text_bytes: int
  sass_insns: int
  vprintf_calls: int

  def to_dict(self) -> dict[str, object]:
    return dataclasses.asdict(self)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class PtxEntryMetrics:
  """Per-entrypoint static PTX metrics extracted from `.visible .entry` blocks."""

  entry_name: str
  local_bytes: int
  smem_bytes: int
  ptx_insns: int
  reg_decls: int
  vprintf_calls: int

  def to_dict(self) -> dict[str, object]:
    return dataclasses.asdict(self)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class PtxModuleMetrics:
  """Module-wide PTX metrics across all `.visible .entry` blocks and declarations."""

  ptx_bytes: int
  vprintf_calls: int
  module_local_bytes: int
  total_local_bytes: int
  entries: tuple[PtxEntryMetrics, ...]

  def to_dict(self) -> dict[str, object]:
    return {
      "ptx_bytes": self.ptx_bytes,
      "vprintf_calls": self.vprintf_calls,
      "module_local_bytes": self.module_local_bytes,
      "total_local_bytes": self.total_local_bytes,
      "entries": [e.to_dict() for e in self.entries],
    }


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class TargetSpec:
  """One auditable offline AOT compilation target."""

  name: str
  kind: Literal["cubin+ptx", "ptx_only"]
  loader: Callable[[], wp.Module]
  max_registers: int | None = None
  max_local_bytes: int | None = None
  require_zero_local: bool = False


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class ModuleAuditResult:
  """Compiled PTX/CUBIN audit output for one `TargetSpec`."""

  target: str
  module_name: str
  arch: int
  kind: Literal["cubin+ptx", "ptx_only"]
  compile_ptx_s: float
  compile_cubin_s: float
  compile_total_s: float
  vprintf_calls: int
  max_registers: int
  max_smem_bytes: int
  max_local_bytes: int
  total_sass_insns: int
  cubin_kernels: tuple[CubinKernelMetrics, ...]
  ptx: PtxModuleMetrics

  def to_dict(self) -> dict[str, object]:
    return {
      "target": self.target,
      "module_name": self.module_name,
      "arch": self.arch,
      "kind": self.kind,
      "compile_ptx_s": round(self.compile_ptx_s, 4),
      "compile_cubin_s": round(self.compile_cubin_s, 4),
      "compile_total_s": round(self.compile_total_s, 4),
      "vprintf_calls": self.vprintf_calls,
      "max_registers": self.max_registers,
      "max_smem_bytes": self.max_smem_bytes,
      "max_local_bytes": self.max_local_bytes,
      "total_sass_insns": self.total_sass_insns,
      "cubin_kernels": [k.to_dict() for k in self.cubin_kernels],
      "ptx": self.ptx.to_dict(),
    }


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class AuditReport:
  """Complete offline PTX/CUBIN regression audit report (JSON-serializable)."""

  arch: int
  warp_version: str
  timestamp: str
  elapsed_s: float
  passed: bool
  violations: tuple[str, ...]
  modules: tuple[ModuleAuditResult, ...]

  def to_dict(self) -> dict[str, object]:
    return {
      "arch": self.arch,
      "warp_version": self.warp_version,
      "timestamp": self.timestamp,
      "elapsed_s": round(self.elapsed_s, 4),
      "passed": self.passed,
      "violations": list(self.violations),
      "modules": [m.to_dict() for m in self.modules],
    }


def _short_kernel_name(sym: str) -> str:
  """Human-readable kernel name from a Warp mangled CUDA kernel symbol."""
  s = sym
  for suffix in ("_cuda_kernel_forward", "_cuda_kernel_backward"):
    if s.endswith(suffix):
      s = s[: -len(suffix)]
  if "__locals__" in s:
    s = s.split("__locals__", 1)[1]
  # Strip trailing 8-hex hash appended by Warp (`_9c6b84f3`).
  s = re.sub(r"_[0-9a-f]{8}$", "", s)
  return s


def _elf_cstr(table: bytes, offset: int) -> str:
  """Reads a NUL-terminated UTF-8 string from an ELF string table."""
  if offset < 0 or offset >= len(table):
    return ""
  end = table.find(b"\x00", offset)
  raw = table[offset:] if end == -1 else table[offset:end]
  return raw.decode("utf-8", errors="replace")


def parse_cubin(data: bytes, *, arch: int = 89) -> tuple[list[CubinKernelMetrics], int]:
  """Parses a 64-bit NVIDIA CUBIN ELF binary in pure Python.

  Returns `(kernels, module_vprintf_refs)` with exact hardware register count, SMEM bytes,
  local spill/frame bytes, stack sizes, constant parameter bytes, and SASS instruction counts.
  """
  if len(data) < 64 or data[:4] != b"\x7fELF":
    raise ValueError("input is not a valid ELF CUBIN binary")
  ei_class = data[4]
  if ei_class != 2:
    raise ValueError(f"expected 64-bit ELF CUBIN (ELFCLASS64=2), got class={ei_class}")

  e_shoff = struct.unpack_from("<Q", data, 40)[0]
  e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
  if e_shnum == 0 or e_shstrndx >= e_shnum:
    return [], 0

  shstr_hdr = e_shoff + e_shstrndx * e_shentsize
  shstr_off, shstr_sz = struct.unpack_from("<QQ", data, shstr_hdr + 24)
  shstr = data[shstr_off : shstr_off + shstr_sz]

  sections: list[tuple[str, int, int, int, int, int]] = []
  by_name: dict[str, tuple[int, int, int, int]] = {}
  for i in range(e_shnum):
    off = e_shoff + i * e_shentsize
    sh_name, sh_type, _flags, _addr, sh_offset, sh_size, sh_link, sh_info, _align, sh_entsize = struct.unpack_from(
      "<IIQQQQIIQQ", data, off
    )
    name = _elf_cstr(shstr, sh_name)
    sections.append((name, sh_type, sh_offset, sh_size, sh_info, sh_entsize))
    by_name[name] = (sh_offset, sh_size, sh_info, sh_link)

  # Scan `.symtab` / `.strtab` for external `vprintf` symbol references.
  vprintf_refs = 0
  if ".symtab" in by_name and ".strtab" in by_name:
    sym_off, sym_sz, _sinfo, _slink = by_name[".symtab"]
    str_off, str_sz, _tinfo, _tlink = by_name[".strtab"]
    strtab = data[str_off : str_off + str_sz]
    ent_sz = 24  # Elf64_Sym
    for pos in range(sym_off, sym_off + sym_sz, ent_sz):
      if pos + ent_sz > len(data):
        break
      st_name = struct.unpack_from("<I", data, pos)[0]
      sname = _elf_cstr(strtab, st_name)
      if sname == "vprintf" or sname.endswith("vprintf"):
        vprintf_refs += 1

  # Parse global `.nv.info` section for per-symbol REGCOUNT, FRAME_SIZE, MIN/MAX_STACK_SIZE.
  regcounts: dict[int, int] = {}
  frame_sizes: dict[int, int] = {}
  min_stacks: dict[int, int] = {}
  max_stacks: dict[int, int] = {}
  if ".nv.info" in by_name:
    info_off, info_sz, _iinfo, _ilink = by_name[".nv.info"]
    sec = data[info_off : info_off + info_sz]
    pos = 0
    while pos + 4 <= len(sec):
      fmt, attr = sec[pos], sec[pos + 1]
      val = struct.unpack_from("<H", sec, pos + 2)[0]
      if fmt == _EIFMT_SVAL:
        payload = sec[pos + 4 : pos + 4 + val]
        pos += 4 + val
        if len(payload) == 8:
          sym_idx, metric = struct.unpack_from("<II", payload, 0)
          if attr == _EIATTR_REGCOUNT:
            regcounts[sym_idx] = metric
          elif attr == _EIATTR_FRAME_SIZE:
            frame_sizes[sym_idx] = metric
          elif attr == _EIATTR_MIN_STACK_SIZE:
            min_stacks[sym_idx] = metric
          elif attr == _EIATTR_MAX_STACK_SIZE:
            max_stacks[sym_idx] = metric
      elif fmt in (_EIFMT_NVAL, _EIFMT_BVAL, _EIFMT_HVAL):
        pos += 4
      else:
        break

  # Each `.text.<symbol>` section is one compiled GPU kernel.
  insn_bytes = 16 if arch >= 70 else 8
  kernels: list[CubinKernelMetrics] = []
  for name, _stype, _soff, ssize, sinfo, _sentsize in sections:
    if not name.startswith(".text."):
      continue
    sym = name[len(".text.") :]
    sym_idx = sinfo & 0x00FFFFFF
    sh_regs = (sinfo >> 24) & 0xFF
    regs = regcounts.get(sym_idx, sh_regs)
    smem = by_name[f".nv.shared.{sym}"][1] if f".nv.shared.{sym}" in by_name else 0
    nv_local = by_name[f".nv.local.{sym}"][1] if f".nv.local.{sym}" in by_name else 0
    cmem0 = by_name[f".nv.constant0.{sym}"][1] if f".nv.constant0.{sym}" in by_name else 0
    frame_b = frame_sizes.get(sym_idx, 0)
    local_b = max(frame_b, nv_local)
    kernels.append(
      CubinKernelMetrics(
        kernel_name=_short_kernel_name(sym),
        symbol_name=sym,
        registers=regs,
        smem_bytes=smem,
        local_bytes=local_b,
        min_stack_bytes=min_stacks.get(sym_idx, 0),
        max_stack_bytes=max_stacks.get(sym_idx, 0),
        cmem_param_bytes=cmem0,
        text_bytes=ssize,
        sass_insns=ssize // insn_bytes,
        vprintf_calls=vprintf_refs,
      )
    )
  kernels.sort(key=lambda k: k.kernel_name)
  return kernels, vprintf_refs


def _decl_bytes(vec: str | None, ptx_type: str, count_str: str | None) -> int:
  """Computes byte size of one PTX `.local` / `.shared` declaration."""
  elem = _PTX_TYPE_BYTES.get(ptx_type, 4)
  vmult = _PTX_TYPE_BYTES.get(vec, 1) if vec else 1
  count = int(count_str) if count_str is not None else 1
  return elem * vmult * count


def parse_ptx(text: str) -> PtxModuleMetrics:
  """Parses a PTX text module for `vprintf` calls, `.local` bytes, `.shared` bytes, and entries."""
  lines = text.splitlines()
  total_vprintf = len(_RE_VPRINTF_DECL.findall(text)) + len(_RE_VPRINTF_CALL.findall(text))

  entries: list[PtxEntryMetrics] = []
  module_local = 0
  in_entry: str | None = None
  brace_depth = 0
  seen_open = False
  e_local = 0
  e_smem = 0
  e_insns = 0
  e_regs = 0
  e_vprintf = 0

  for line in lines:
    stripped = line.strip()
    if in_entry is None:
      m_entry = _RE_ENTRY_START.search(line)
      if m_entry is not None:
        in_entry = m_entry.group(1)
        brace_depth = line.count("{") - line.count("}")
        seen_open = "{" in line
        e_local = e_smem = e_insns = e_regs = e_vprintf = 0
        continue
      m_mem = _RE_MEM_DECL.match(line)
      if m_mem is not None and m_mem.group(1) == "local":
        module_local += _decl_bytes(m_mem.group(2), m_mem.group(3), m_mem.group(4))
      continue

    if not seen_open:
      if "{" in line:
        seen_open = True
        brace_depth += line.count("{") - line.count("}")
      continue

    brace_depth += line.count("{") - line.count("}")
    m_mem = _RE_MEM_DECL.match(line)
    if m_mem is not None:
      nbytes = _decl_bytes(m_mem.group(2), m_mem.group(3), m_mem.group(4))
      if m_mem.group(1) == "local":
        e_local += nbytes
      else:
        e_smem += nbytes
    else:
      m_reg = _RE_REG_DECL.match(line)
      if m_reg is not None:
        e_regs += int(m_reg.group(1))
      elif stripped and not stripped.startswith(("//", ".", "{", "}", "$", "@")):
        if stripped.endswith(";"):
          e_insns += 1
      elif stripped.startswith("@") and stripped.endswith(";"):
        e_insns += 1
    if _RE_VPRINTF_CALL.search(line):
      e_vprintf += 1

    if brace_depth <= 0:
      entries.append(
        PtxEntryMetrics(
          entry_name=in_entry,
          local_bytes=e_local,
          smem_bytes=e_smem,
          ptx_insns=e_insns,
          reg_decls=e_regs,
          vprintf_calls=e_vprintf,
        )
      )
      in_entry = None
      seen_open = False

  total_local = module_local + sum(e.local_bytes for e in entries)
  return PtxModuleMetrics(
    ptx_bytes=len(text.encode("utf-8")),
    vprintf_calls=total_vprintf,
    module_local_bytes=module_local,
    total_local_bytes=total_local,
    entries=tuple(entries),
  )


def _load_static_module(mod_name: str) -> wp.Module:
  importlib.import_module(mod_name)
  return wp.get_module(mod_name)


def default_targets(*, include_optix: bool = True) -> dict[str, TargetSpec]:
  """Returns the registry of key Wavefront + OptiX Thin + Software BVH audit targets."""
  from raywarp.core.kernels import wf_finalize, wf_primary, wf_secondary
  from raywarp.core.trace.optix import thin_software
  from raywarp.core.trace.optix.device import intrinsics, thin_programs

  targets: dict[str, TargetSpec] = {
    "wf_common": TargetSpec(
      name="wf_common",
      kind="cubin+ptx",
      loader=lambda: _load_static_module("raywarp.core.kernels.wf_common"),
    ),
    "wf_geometry_only": TargetSpec(
      name="wf_geometry_only",
      kind="cubin+ptx",
      loader=lambda: wf_primary.make_shade_geometry_only().module,
      max_registers=48,
    ),
    "wf_finalize_fast": TargetSpec(
      name="wf_finalize_fast",
      kind="cubin+ptx",
      loader=lambda: wf_finalize.make_finalize_chunk_fast().module,
      max_registers=64,
    ),
    "wf_finalize_full": TargetSpec(
      name="wf_finalize_full",
      kind="cubin+ptx",
      loader=lambda: wf_finalize.make_finalize_chunk().module,
      max_registers=64,
    ),
    "wf_primary_fast": TargetSpec(
      name="wf_primary_fast",
      kind="cubin+ptx",
      loader=lambda: wf_primary.make_shade_primary_fast().module,
      max_registers=128,
    ),
    "wf_primary_full": TargetSpec(
      name="wf_primary_full",
      kind="cubin+ptx",
      loader=lambda: wf_primary.make_shade_primary().module,
    ),
    "wf_reflect_fast": TargetSpec(
      name="wf_reflect_fast",
      kind="cubin+ptx",
      loader=lambda: wf_secondary.make_shade_reflection_fast().module,
      max_registers=128,
    ),
    "sw_primary": TargetSpec(
      name="sw_primary",
      kind="cubin+ptx",
      loader=lambda: thin_software._make_primary_kernel(False, False, False).module,
      max_registers=128,
    ),
    "sw_closest": TargetSpec(
      name="sw_closest",
      kind="cubin+ptx",
      loader=lambda: thin_software._make_closest_kernel(False, False, False).module,
      max_registers=128,
    ),
    "sw_shadow": TargetSpec(
      name="sw_shadow",
      kind="cubin+ptx",
      loader=lambda: thin_software._make_shadow_kernel(False, False, False, False).module,
      max_registers=80,
    ),
  }
  if include_optix and intrinsics.include_dir() is not None:
    targets["optix_thin"] = TargetSpec(
      name="optix_thin",
      kind="ptx_only",
      loader=thin_programs.build_thin,
      max_local_bytes=0,
      require_zero_local=True,
    )
  return targets


SUITES: Final[dict[str, tuple[str, ...]]] = {
  "fast": ("wf_common", "wf_geometry_only", "wf_finalize_fast", "optix_thin"),
  "core": (
    "wf_common",
    "wf_geometry_only",
    "wf_finalize_fast",
    "wf_primary_fast",
    "wf_reflect_fast",
    "optix_thin",
    "sw_primary",
    "sw_closest",
    "sw_shadow",
  ),
  "full": (
    "wf_common",
    "wf_geometry_only",
    "wf_finalize_fast",
    "wf_finalize_full",
    "wf_primary_fast",
    "wf_primary_full",
    "wf_reflect_fast",
    "optix_thin",
    "sw_primary",
    "sw_closest",
    "sw_shadow",
  ),
}


def audit_target(spec: TargetSpec, *, arch: int = 89) -> ModuleAuditResult:
  """Compiles `spec` offline via `wp.compile_aot_module(..., arch=arch)` and audits PTX/CUBIN."""
  mod = spec.loader()
  with tempfile.TemporaryDirectory(prefix=f"rw_audit_{spec.name}_") as tmp:
    tmp_path = Path(tmp)
    t0 = time.perf_counter()
    ptx_path = wp.compile_aot_module(mod, arch=arch, use_ptx=True, module_dir=tmp_path / "ptx")[0]
    t_ptx = time.perf_counter() - t0
    ptx_metrics = parse_ptx(ptx_path.read_text(encoding="utf-8", errors="replace"))

    cubin_kernels: list[CubinKernelMetrics] = []
    cubin_vprintf = 0
    t_cubin = 0.0
    if spec.kind == "cubin+ptx":
      t1 = time.perf_counter()
      cubin_path = wp.compile_aot_module(mod, arch=arch, use_ptx=False, module_dir=tmp_path / "cubin")[0]
      t_cubin = time.perf_counter() - t1
      cubin_kernels, cubin_vprintf = parse_cubin(cubin_path.read_bytes(), arch=arch)

  vprintf_total = max(ptx_metrics.vprintf_calls, cubin_vprintf)
  max_regs = max((k.registers for k in cubin_kernels), default=0)
  max_smem = max(
    max((k.smem_bytes for k in cubin_kernels), default=0),
    max((e.smem_bytes for e in ptx_metrics.entries), default=0),
  )
  max_local = (
    max((k.local_bytes for k in cubin_kernels), default=0)
    if cubin_kernels
    else max(ptx_metrics.total_local_bytes, max((e.local_bytes for e in ptx_metrics.entries), default=0))
  )
  total_sass = sum(k.sass_insns for k in cubin_kernels)
  return ModuleAuditResult(
    target=spec.name,
    module_name=mod.name,
    arch=arch,
    kind=spec.kind,
    compile_ptx_s=t_ptx,
    compile_cubin_s=t_cubin,
    compile_total_s=t_ptx + t_cubin,
    vprintf_calls=vprintf_total,
    max_registers=max_regs,
    max_smem_bytes=max_smem,
    max_local_bytes=max_local,
    total_sass_insns=total_sass,
    cubin_kernels=tuple(cubin_kernels),
    ptx=ptx_metrics,
  )


def check_violations(results: list[ModuleAuditResult], specs: dict[str, TargetSpec]) -> list[str]:
  """Evaluates hard codegen regression assertions across all audited modules."""
  violations: list[str] = []
  for res in results:
    spec = specs[res.target]
    if res.vprintf_calls != 0:
      violations.append(f"{res.target}: found {res.vprintf_calls} vprintf call/declaration(s) (expected 0)")
    if spec.require_zero_local:
      if res.ptx.total_local_bytes != 0:
        bad = [f"{e.entry_name}={e.local_bytes}B" for e in res.ptx.entries if e.local_bytes > 0]
        violations.append(
          f"{res.target}: PTX .local memory is {res.ptx.total_local_bytes} B (expected 0 B; entries: {', '.join(bad)})"
        )
      if res.max_local_bytes != 0:
        violations.append(f"{res.target}: max local bytes is {res.max_local_bytes} B (expected 0 B)")
    elif spec.max_local_bytes is not None and res.max_local_bytes > spec.max_local_bytes:
      violations.append(f"{res.target}: max local bytes {res.max_local_bytes} B > budget {spec.max_local_bytes} B")
    if spec.max_registers is not None and res.max_registers > spec.max_registers:
      violations.append(f"{res.target}: max registers {res.max_registers} > cap {spec.max_registers}")
  return violations


def run_audit(
  *,
  arch: int = 89,
  suite: str = "core",
  targets: list[str] | None = None,
  workers: int = 4,
  require_optix: bool = False,
) -> AuditReport:
  """Runs the offline PTX/CUBIN audit over selected targets and returns an `AuditReport`."""
  wp.init()
  t0 = time.perf_counter()
  registry = default_targets(include_optix=True)
  if targets is not None:
    chosen_names = list(targets)
  else:
    if suite not in SUITES:
      raise ValueError(f"unknown suite {suite!r} (expected one of {sorted(SUITES)})")
    chosen_names = list(SUITES[suite])

  selected: list[TargetSpec] = []
  for name in chosen_names:
    if name == "optix_thin" and name not in registry:
      if require_optix:
        raise RuntimeError("optix_thin requested but bundled OptiX SDK headers are not installed")
      continue
    if name not in registry:
      raise ValueError(f"unknown audit target {name!r} (available: {sorted(registry)})")
    selected.append(registry[name])

  # Pre-load module definitions on the main thread (Warp module registration is thread-safe,
  # while keeping NVRTC compilation parallelized across worker threads).
  for spec in selected:
    spec.loader()

  max_workers = max(1, min(workers, len(selected) or 1))
  if max_workers == 1:
    results = [audit_target(spec, arch=arch) for spec in selected]
  else:
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="rw_ptx_audit") as pool:
      futs = [pool.submit(audit_target, spec, arch=arch) for spec in selected]
      results = [f.result() for f in futs]

  violations = check_violations(results, registry)
  elapsed = time.perf_counter() - t0
  return AuditReport(
    arch=arch,
    warp_version=wp.config.version,
    timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
    elapsed_s=elapsed,
    passed=len(violations) == 0,
    violations=tuple(violations),
    modules=tuple(results),
  )


def format_table(report: AuditReport) -> str:
  """Formats `report` as a concise human-readable table."""
  lines = [
    f"Raywarp PTX/CUBIN Codegen Audit (sm_{report.arch}, Warp {report.warp_version}, {report.elapsed_s:.2f}s)",
    f"{'Target':<18} {'Kernel / Entry':<34} {'Regs':>5} {'SMEM B':>8} {'Local B':>8} {'SASS':>8} {'vprintf':>7} {'Time s':>7}",
    "-" * 102,
  ]
  for mod in report.modules:
    if mod.cubin_kernels:
      for idx, k in enumerate(mod.cubin_kernels):
        t_str = f"{mod.compile_total_s:.2f}" if idx == 0 else ""
        lines.append(
          f"{mod.target if idx == 0 else '':<18} {k.kernel_name:<34} {k.registers:>5} "
          f"{k.smem_bytes:>8} {k.local_bytes:>8} {k.sass_insns:>8} {k.vprintf_calls:>7} {t_str:>7}"
        )
    else:
      lines.append(
        f"{mod.target:<18} {f'({len(mod.ptx.entries)} PTX entries)':<34} {'n/a':>5} "
        f"{mod.max_smem_bytes:>8} {mod.ptx.total_local_bytes:>8} {'n/a':>8} {mod.vprintf_calls:>7} {mod.compile_total_s:>7.2f}"
      )
  lines.append("-" * 102)
  if report.passed:
    lines.append(f"PASS: {len(report.modules)} modules audited, 0 violations.")
  else:
    lines.append(f"FAIL: {len(report.violations)} violation(s):")
    for v in report.violations:
      lines.append(f"  - {v}")
  return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
  """CLI entrypoint for `python -m tools.ptx_audit`."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--arch", type=int, default=89, help="Target CUDA SM architecture (default: 89)")
  parser.add_argument("--suite", choices=sorted(SUITES), default="core", help="Target suite to audit (default: core)")
  parser.add_argument("--targets", type=str, default=None, help="Comma-separated target names (overrides --suite)")
  parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1), help="Parallel NVRTC worker threads")
  parser.add_argument("--json", type=Path, default=None, dest="json_path", help="Write JSON report to this path")
  parser.add_argument("--json-stdout", action="store_true", help="Print JSON report to stdout instead of table")
  parser.add_argument("--require-optix", action="store_true", help="Fail if OptiX SDK headers are missing")
  parser.add_argument("--no-assert", action="store_true", help="Report violations without non-zero exit code")
  args = parser.parse_args(argv)

  target_list = [t.strip() for t in args.targets.split(",") if t.strip()] if args.targets else None
  report = run_audit(
    arch=args.arch,
    suite=args.suite,
    targets=target_list,
    workers=args.workers,
    require_optix=args.require_optix,
  )
  payload = json.dumps(report.to_dict(), indent=2)
  if args.json_path is not None:
    args.json_path.parent.mkdir(parents=True, exist_ok=True)
    args.json_path.write_text(payload + "\n", encoding="utf-8")
  if args.json_stdout:
    print(payload)
  else:
    print(format_table(report))
  return 0 if (report.passed or args.no_assert) else 1


if __name__ == "__main__":
  raise SystemExit(main(sys.argv[1:]))
