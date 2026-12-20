"""Unit & offline AOT tests for `tools/ptx_audit.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import warp as wp

from raywarp.core.trace.optix.device import intrinsics
from tools import ptx_audit


def test_parse_ptx_vprintf_and_local_accounting() -> None:
  """`parse_ptx` accurately counts `vprintf` external calls and `.local` / `.shared` bytes."""
  clean_ptx = """
  .version 8.5
  .target sm_89
  .address_size 64
  .visible .entry __raygen__primary(
    .param .u64 p0
  )
  {
    .reg .b32 %r<32>;
    .reg .f32 %f<16>;
    mov.u32 %r1, 0;
    add.s32 %r2, %r1, 1;
    ret;
  }
  """
  m = ptx_audit.parse_ptx(clean_ptx)
  assert m.vprintf_calls == 0
  assert m.total_local_bytes == 0
  assert len(m.entries) == 1
  e = m.entries[0]
  assert e.entry_name == "__raygen__primary"
  assert e.local_bytes == 0
  assert e.reg_decls == 48
  assert e.ptx_insns == 3

  bad_ptx = """
  .extern .func (.param .b32 func_retval0) vprintf (.param .b64 vprintf_param_0, .param .b64 vprintf_param_1);
  .visible .entry leaky_kernel(.param .u64 p0)
  {
    .local .align 16 .b8 __local_depot0[128];
    .local .align 4 .b32 spill_tmp[8];
    .shared .align 8 .b8 smem_buf[1024];
    call.uni (retval0), vprintf, (param0, param1);
    ret;
  }
  """
  m2 = ptx_audit.parse_ptx(bad_ptx)
  assert m2.vprintf_calls == 2
  assert m2.total_local_bytes == 128 + 32
  assert len(m2.entries) == 1
  assert m2.entries[0].local_bytes == 160
  assert m2.entries[0].smem_bytes == 1024
  assert m2.entries[0].vprintf_calls == 1


def test_check_violations_flags_regressions() -> None:
  """`check_violations` flags non-zero `vprintf`, `.local` in `optix_thin`, and reg-cap overflow."""
  dummy_mod = wp.get_module(__name__)
  spec_optix = ptx_audit.TargetSpec(
    name="optix_thin", kind="ptx_only", loader=lambda: dummy_mod, max_local_bytes=0, require_zero_local=True
  )
  spec_wf = ptx_audit.TargetSpec(
    name="wf_finalize_fast", kind="cubin+ptx", loader=lambda: dummy_mod, max_registers=64
  )
  specs = {"optix_thin": spec_optix, "wf_finalize_fast": spec_wf}

  bad_optix = ptx_audit.ModuleAuditResult(
    target="optix_thin",
    module_name="raywarp_optix_thin",
    arch=89,
    kind="ptx_only",
    compile_ptx_s=1.0,
    compile_cubin_s=0.0,
    compile_total_s=1.0,
    vprintf_calls=1,
    max_registers=0,
    max_smem_bytes=0,
    max_local_bytes=32,
    total_sass_insns=0,
    cubin_kernels=(),
    ptx=ptx_audit.PtxModuleMetrics(
      ptx_bytes=100,
      vprintf_calls=1,
      module_local_bytes=0,
      total_local_bytes=32,
      entries=(
        ptx_audit.PtxEntryMetrics(
          entry_name="__raygen__primary", local_bytes=32, smem_bytes=0, ptx_insns=10, reg_decls=16, vprintf_calls=1
        ),
      ),
    ),
  )
  bad_wf = ptx_audit.ModuleAuditResult(
    target="wf_finalize_fast",
    module_name="wf_finalize_fast",
    arch=89,
    kind="cubin+ptx",
    compile_ptx_s=0.5,
    compile_cubin_s=0.5,
    compile_total_s=1.0,
    vprintf_calls=0,
    max_registers=72,
    max_smem_bytes=1024,
    max_local_bytes=0,
    total_sass_insns=1500,
    cubin_kernels=(),
    ptx=ptx_audit.PtxModuleMetrics(ptx_bytes=100, vprintf_calls=0, module_local_bytes=0, total_local_bytes=0, entries=()),
  )
  viols = ptx_audit.check_violations([bad_optix, bad_wf], specs)
  assert any("vprintf" in v for v in viols)
  assert any("optix_thin" in v and ".local" in v for v in viols)
  assert any("wf_finalize_fast" in v and "72 > cap 64" in v for v in viols)


@pytest.mark.slow
def test_offline_aot_audit_wf_and_optix_thin(tmp_path: Path) -> None:
  """Real offline AOT compilation (`arch=89`) audits CUBIN + PTX, asserts 0 `vprintf` and 0 B
  `.local` in `optix_thin`, and writes structured JSON output."""
  targets = ["wf_common", "wf_finalize_fast"]
  has_optix = intrinsics.include_dir() is not None
  if has_optix:
    targets.append("optix_thin")

  out_json = tmp_path / "audit.json"
  rc = ptx_audit.main(["--arch", "89", "--targets", ",".join(targets), "--workers", "1", "--json", str(out_json)])
  assert rc == 0
  assert out_json.is_file()

  data = json.loads(out_json.read_text(encoding="utf-8"))
  assert data["passed"] is True
  assert data["violations"] == []
  assert data["arch"] == 89

  by_target = {m["target"]: m for m in data["modules"]}
  fin = by_target["wf_finalize_fast"]
  assert fin["vprintf_calls"] == 0
  assert 0 < fin["max_registers"] <= 64
  assert fin["total_sass_insns"] > 0
  assert fin["compile_total_s"] > 0.0
  assert len(fin["cubin_kernels"]) == 1

  wc = by_target["wf_common"]
  assert wc["vprintf_calls"] == 0
  assert wc["total_sass_insns"] > 0
  assert len(wc["cubin_kernels"]) >= 1

  if has_optix:
    thin = by_target["optix_thin"]
    assert thin["vprintf_calls"] == 0
    assert thin["max_local_bytes"] == 0
    assert thin["ptx"]["total_local_bytes"] == 0
    assert len(thin["ptx"]["entries"]) == 24
