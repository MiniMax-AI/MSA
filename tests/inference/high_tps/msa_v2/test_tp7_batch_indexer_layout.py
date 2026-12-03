"""CPU invariants of the rank-0 multi-request indexer headers (no GPU, no CUDA toolkit).

Builds ``tp7_batch_indexer_layout_check.cpp`` against the host-includable headers of every index op root (the
whole-range root and each segment copy, over the request counts of its range) with the host C++ compiler and runs
it: private-arena layout, token paths against the single-request rules, LPT order, coverage of the PROJ / SCORE /
TOPK tables under random claim interleavings, the exit reset over B sequences, the use-count rule and the policy
ranges. A section runs on every root whose headers define its tables; the rules a segment copy changes (the compact
select's bound, the rank select of short compact rows, small requests, SCORE unit widths, NORM slices) are settings of
the root taken from its headers (``_SETTINGS``).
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
_SOURCE = _HERE / "tp7_batch_indexer_layout_check.cpp"
_ROOTS = ("idx", "idx_b2_4", "idx_b5_8", "idx_b9_16", "idx_b17_32", "idx_b33_64")
# Per-root settings of the check (defaults: the whole-range root's rules), naming the root's header constants.
# TP7B_CHECK_<section>=0: the root's headers define another scheme for it (idx_b17_32 and idx_b33_64: their own PROJ
# claims; idx_b33_64: no NORM slice table). idx_b2_4 and idx_b5_8 select compact rows up to kCompactMaxBlocks (16384)
# blocks; idx_b5_8 takes the rank select (no histogram) for compact rows of at most kRankMaxBlocks blocks and SCORE
# units of 128 or 256 keys; idx_b2_4 units of 32 .. kScoreMaxWidth keys; idx_b33_64 has small requests (kPathSmall);
# idx_b17_32 has no quarter path, a small path per row (128 < C <= kSmallMaxBlocks), compact rows up to
# kCompactMaxBlocks, no SCORE histograms, the call's unit width for every request (up to kScoreMaxWidth, or
# kScore3Width), paired / doubled TOPK units and fused calls; the NORM slice rules of indexer_batch_policy.h
# (TP7B_NORM_RULE, see the check).
_SETTINGS = {
    "idx_b2_4": ("COMPACT_MAX_BLOCKS=kCompactMaxBlocks", "SCORE_MAX_WIDTH=kScoreMaxWidth", "NORM_RULE=1"),
    "idx_b5_8": ("COMPACT_MAX_BLOCKS=policy::kCompactMaxBlocks", "RANK_SELECT_MAX_BLOCKS=kRankMaxBlocks",
                 "SCORE_MIN_WIDTH=kScoreMinWidth", "SCORE_MAX_WIDTH=256", "NORM_RULE=2"),
    "idx_b17_32": ("NO_QUARTER_PATH=1", "COMPACT_MAX_BLOCKS=kCompactMaxBlocks", "SMALL_TOKEN_PATH=1",
                   "TOPK_READS_NO_HIST=1", "LONG_UNITS_128=0", "SCORE_MAX_WIDTH=policy::kScoreMaxWidth",
                   "SCORE_EXTRA_WIDTH=policy::kScore3Width", "PAIRED_UNITS=1", "CHECK_PROJ_CLAIMS=0", "NORM_RULE=3"),
    "idx_b33_64": ("SMALL_REQUESTS=1", "CHECK_PROJ_CLAIMS=0", "CHECK_NORM_SLICES=0"),
}


def _compiler() -> str | None:
    for name in ("c++", "g++", "clang++"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _cuda_include(tmp_path: Path) -> Path:
    """The toolkit's include directory, or (no toolkit on the host) the two declarations the shared ABI headers need
    on the host side: the function-space qualifiers and the BF16 storage type."""

    home = os.environ.get("CUDA_HOME")
    if home and (Path(home) / "include/cuda_runtime.h").exists():
        return Path(home) / "include"
    if (nvcc := shutil.which("nvcc")) and (Path(nvcc).parents[1] / "include/cuda_runtime.h").exists():
        return Path(nvcc).parents[1] / "include"
    fake = tmp_path / "host_cuda"
    fake.mkdir()
    (fake / "cuda_runtime.h").write_text(
        "#pragma once\n#define __host__\n#define __device__\n#define __forceinline__ inline\n#define __noinline__\n"
        "#define __global__\n")
    (fake / "cuda_bf16.h").write_text(
        "#pragma once\nstruct __nv_bfloat16 { unsigned short x; };\nstruct __nv_bfloat162 { __nv_bfloat16 x, y; };\n")
    return fake


def test_segments_cover_the_index_roots() -> None:
    from inference.high_tps.msa_v2.tp8.ia_moe_q8_tp7_batch import segments as S

    assert _ROOTS == ("idx", *(f"idx_{s.name}" for s in S.SEGMENTS)) and set(_SETTINGS) <= set(_ROOTS)


@pytest.mark.parametrize("root", _ROOTS)
def test_tp7_batch_indexer_layout(tmp_path: Path, root: str) -> None:
    cxx = _compiler()
    if cxx is None:
        pytest.skip("no host C++ compiler")
    binary = tmp_path / "tp7_batch_indexer_layout_check"
    includes = [_CSRC / root / "include/sm103", _CSRC / "common/include/sm103"]  # the root's own headers first
    sections = [f"-DTP7B_{setting}" for setting in _SETTINGS.get(root, ())]
    build = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", *sections,
         *[f"-I{d}" for d in includes], f"-I{_cuda_include(tmp_path)}", str(_SOURCE), "-o", str(binary)],
        capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=300)
    assert run.returncode == 0, run.stderr + run.stdout


_ARENA_PROBE = r"""
#include <cstdio>

#include "indexer_batch_abi.h"

int main() {
  using namespace m3idxb;
  std::printf("qk_rows %zu\nq_image %zu\nids %zu\ncoarse_hist %zu\nfine_hist %zu\ngroup_max %zu\n", priv::kQkRows,
              priv::kQImage, priv::kIds, priv::kCoarseHist, priv::kFineHist, priv::kGroupMax);
  std::printf("q_image_bytes %zu\nqk_row_bytes %zu\n", size_t(kQImageBytes), size_t(priv::kQkRowBytes));
  std::printf("img_codes %zu\nimg_scales %zu\nimg_code_bytes %u\nimg_scale_bytes %u\n", priv::kTokImgCodes,
              priv::kTokImgScales, kTokImgCodeBytes, kTokImgScaleBytes);
  const int contexts[] = {0, 4095, 4096, 131072, 1 << 20};
  for (int c : contexts)
    std::printf("group_stride_%d %d\ngroup_max_%d %zu\n", c, m3batch::group_stride(c), c,
                priv_layout(c, 0).group_max);
  return 0;
}
"""


def test_tp7_batch_indexer_arena_offsets_match_the_header(tmp_path: Path) -> None:
    """The offsets the eight-GPU index gate reads the kernel's intermediates at (tp7_batch_indexer_check.arena_offsets,
    group_stride) are the header's."""
    from tests.inference.high_tps.msa_v2 import tp7_batch_indexer_check as check

    cxx = _compiler()
    if cxx is None:
        pytest.skip("no host C++ compiler")
    source, binary = tmp_path / "arena_probe.cpp", tmp_path / "arena_probe"
    source.write_text(_ARENA_PROBE)
    build = subprocess.run(
        [cxx, "-std=c++17", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{_CSRC / 'common/include/sm103'}",
         f"-I{_cuda_include(tmp_path)}", str(source), "-o", str(binary)],
        capture_output=True, text=True, timeout=300)
    assert build.returncode == 0, build.stderr
    run = subprocess.run([str(binary)], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr
    header = {k: int(v) for k, v in (line.split() for line in run.stdout.splitlines())}
    offsets = check.arena_offsets()
    assert {k: header[k] for k in offsets} == offsets
    assert header["q_image_bytes"] == check.Q_IMAGE_BYTES and header["qk_row_bytes"] == check.QK_ROW_BYTES
    assert header["img_code_bytes"] == check.IMG_K_BLOCKS * check.ARENA_TOKENS * 128
    assert header["img_scale_bytes"] == check.IMG_PAGES * check.ARENA_TOKENS * 8
    for c in (0, 4095, 4096, 131072, 1 << 20):
        assert check.group_stride(c) == header[f"group_stride_{c}"]
        assert header[f"group_max_{c}"] == offsets["group_max"]
