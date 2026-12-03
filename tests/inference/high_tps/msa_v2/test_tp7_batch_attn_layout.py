"""CPU invariants of the multi-request TP7 attention headers (no GPU, no CUDA toolkit needed).

Builds ``tp7_batch_attn_layout_check.cpp`` against the module's host-includable headers with the host C++ compiler and
runs it, once per attention op root (the kernel root and each segment copy, whose headers resolve before the shared
ones): the policy table over every token count against the shared ABI's per-call arrival counts, the unit tables and
unit -> page maps, and the deadlock freedom of the OPROJ K-split pair protocol for every token count and arbitrary unit
placements (with a negative control).
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parents[3]
_CSRC = _ROOT / "inference/high_tps/msa_v2/tp8/ia_moe_q8_tp7_batch/csrc"
# The attention op root of every instance set (the kernel root and its segment copies, each before the shared
# headers, as on its extension's include path).
_ROOTS = ("attn", "attn_b2_4", "attn_b5_8", "attn_b9_16", "attn_b17_32", "attn_b33_64")
_SOURCE = _HERE / "tp7_batch_attn_layout_check.cpp"


def _compiler() -> str | None:
    for name in ("c++", "g++", "clang++"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _cuda_include(tmp_path: Path) -> Path:
    """The toolkit's include directory, or (no toolkit on the host) the declarations the shared ABI headers need on the
    host side: the function-space qualifiers and the BF16 storage type."""

    home = os.environ.get("CUDA_HOME")
    if home and (Path(home) / "include/cuda_runtime.h").exists():
        return Path(home) / "include"
    if (nvcc := shutil.which("nvcc")) and (Path(nvcc).parents[1] / "include/cuda_runtime.h").exists():
        return Path(nvcc).parents[1] / "include"
    fake = tmp_path / "host_cuda"
    fake.mkdir()
    (fake / "cuda_runtime.h").write_text(
        "#pragma once\n#define __host__\n#define __device__\n#define __forceinline__ inline\n#define __global__\n")
    (fake / "cuda_bf16.h").write_text(
        "#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\nstruct __nv_bfloat162 { __nv_bfloat16 x, y; };\n")
    return fake


# Host checks of the whole-range attention root: the policy table (tp7_batch_attn_policy_check.cpp), the unit geometry
# and page packer (tp7_batch_attn_unit_layout_check.cpp), the OPROJ / OWNER work tables and record formats
# (tp7_batch_attn_oproj_plan_check.cpp), and the self-test of the item-numerics reference
# (tp7_batch_attn_item_ref_check.cpp, tp7_batch_attn_item_ref.h).
_HOST_CHECKS = ("policy", "unit_layout", "oproj_plan", "item_ref")


@pytest.mark.parametrize("check", _HOST_CHECKS)
def test_tp7_batch_attn_host_check(tmp_path: Path, check: str) -> None:
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no host C++ compiler")
    source, binary = _HERE / f"tp7_batch_attn_{check}_check.cpp", tmp_path / f"tp7_batch_attn_{check}_check"
    build = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         *(f"-I{_CSRC / r / 'include/sm103'}" for r in ("attn", "common")), f"-I{_HERE}",
         f"-I{_cuda_include(tmp_path)}", str(source), "-o", str(binary)],
        capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr + run.stdout


@pytest.mark.parametrize("root", _ROOTS)
def test_tp7_batch_attn_layout(tmp_path: Path, root: str) -> None:
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no host C++ compiler")
    binary = tmp_path / "tp7_batch_attn_layout_check"
    build = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         *(f"-I{_CSRC / r / 'include/sm103'}" for r in (root, "common")), f"-I{_cuda_include(tmp_path)}", str(_SOURCE),
         "-o", str(binary)],
        capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr + run.stdout


_POLICY_PROBE = r"""
#include <cstdio>

#include "ia_tp7m_policy.h"

int main() {
  for (int b = 1; b <= 64; ++b) {
    const auto p = m3ia::tp7m_policy::policy_dump(8 * b);
    std::printf("%d %d %d %d\n", b, p.item_segments, p.proj_tail_ksplits, p.oproj_group_tokens);
  }
  return 0;
}
"""


@pytest.mark.parametrize("root", _ROOTS[1:])
def test_precision_cells_cover_every_policy_form_of_the_segment(tmp_path: Path, root: str) -> None:
    """Every numerics policy form (policy_dump: item segments, PROJ tail K splits, OPROJ token groups) the segment
    copy uses over its request counts is gated by a 4K precision cell of the segment."""
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S
    from tests.inference.high_tps.msa_v2 import tp7_batch_reference as R

    cxx = _compiler()
    if cxx is None:
        pytest.skip("no host C++ compiler")
    source, binary = tmp_path / "policy_probe.cpp", tmp_path / "policy_probe"
    source.write_text(_POLICY_PROBE)
    build = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror",
         *(f"-I{_CSRC / r / 'include/sm103'}" for r in (root, "common")), f"-I{_cuda_include(tmp_path)}", str(source),
         "-o", str(binary)],
        capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    form = {int(b): tuple(rest) for b, *rest in (line.split() for line in run.stdout.splitlines())}
    seg = next(s for s in S.SEGMENTS if f"attn_{s.name}" == root)
    forms = {form[b] for b in range(seg.b_min, seg.b_max + 1)}
    gated = {form[b] for b in R.BATCHES if seg.b_min <= b <= seg.b_max}
    assert forms == gated, f"{root}: policy forms {sorted(forms - gated)} have no precision cell"
