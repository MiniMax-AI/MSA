#pragma once

// The weight stream of one layer kernel launch: the stages one CTA consumes, GEMM by GEMM (ATTN
// phase: qkv, o; FFN phase: gate_up, down), unit by unit, stage by stage. Each GEMM's unit count
// and stage issue come from its OP (op_gemm_ops.cuh).

#include "common/sync.cuh"

namespace dspark_draft {
namespace {

__host__ __device__ constexpr int gemm_units(int g) { return gemm_n(g) / kTallRows; }

struct StageIter {
  int gemm, last_gemm, u, st, units, nst;
  int o_first; // o_proj's first unit of the CTA (gemm_first_unit)
  bool valid;
  bool qkv_fwd = false; // qkv_forward (layout.h): qkv's units in CTA order
  __device__ void seek(int cta, int grid) {
    while (gemm <= last_gemm) {
      units = gemm_units(gemm);
      int const f = gemm == kGemmQkv && qkv_fwd ? cta : gemm_first_unit(gemm, cta, grid, o_first);
      if (f < units) {
        u = f;
        st = 0;
        nst = gemm_stage_count(gemm);
        valid = true;
        return;
      }
      ++gemm;
    }
    valid = false;
  }
  __device__ void start(int first, int last, int cta, int grid, int cta_o_first) {
    gemm = first;
    last_gemm = last;
    o_first = cta_o_first;
    seek(cta, grid);
  }
  __device__ void next(int cta, int grid) {
    if (++st < nst)
      return;
    st = 0;
    u += grid;
    if (u < units)
      return;
    ++gemm;
    seek(cta, grid);
  }
};

} // namespace
} // namespace dspark_draft
