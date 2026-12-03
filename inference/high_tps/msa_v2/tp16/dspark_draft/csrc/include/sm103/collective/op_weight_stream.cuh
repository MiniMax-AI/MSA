#pragma once

// The weight stream of one layer kernel: the stages one CTA consumes, GEMM by GEMM (ATTN kernel: qkv, o; FFN kernel: gate_up,
// down), unit by unit, stage by stage. Each GEMM's unit count and stage issue come from its OP (op_gemm_ops.cuh).

#include "common/sync.cuh"

namespace dspark_draft {
namespace {

__host__ __device__ constexpr int gemm_units(int g) { return gemm_n(g) / kTallRows; }

struct StageIter {
  int gemm, last_gemm, u, st, units, nst;
  bool valid;
  __device__ void seek(int cta, int grid) {
    while (gemm <= last_gemm) {
      units = gemm_units(gemm);
      if (first_gemm_unit(cta, grid) < units) {
        u = first_gemm_unit(cta, grid);
        st = 0;
        nst = gemm_stage_count(gemm);
        valid = true;
        return;
      }
      ++gemm;
    }
    valid = false;
  }
  __device__ void start(int first, int last, int cta, int grid) {
    gemm = first;
    last_gemm = last;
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
