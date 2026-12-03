#pragma once

// The weight stream of a layer kernel: the last warp issues every stage of the kernel's two GEMMs in consumption order. Weights
// are plan constants, so the stream starts at kernel entry, before griddepcontrol.wait (overlapping the previous kernel's tail).

#include "collective/op_gemm_ops.cuh"

namespace dspark_draft {
namespace {

__device__ int gemm_gate_word(int g, int grid) {
  return g == kGemmQkv ? GemmShape<kGemmQkv>::gate_word(grid)
         : g == kGemmO ? GemmShape<kGemmO>::gate_word(grid)
         : g == kGemmGateUp ? GemmShape<kGemmGateUp>::gate_word(grid)
                            : GemmShape<kGemmDown>::gate_word(grid);
}

// A CTA outside gate_up's last wave issues down's first stages only after the last wave's gate word is visible, so they do not
// compete for memory with the last wave's stages.
// The ATTN kernel holds o_proj's stages the same way behind qkv's last wave (its gate word in the qkv words).
// gate_up -> down is not held: the last wave's second units were pulled into L2 at kernel entry (producer), so down's stages
// stream from HBM while the last wave reads L2, and they are on chip when the SwiGLU rows land.
__device__ void hold_next_gemm(uint8_t *arena, uint32_t epoch, int layer, int gemm, int cta, int grid, int lane) {
  if (gemm != kGemmQkv || in_last_wave(cta, grid, gemm_units(gemm)))
    return;
  if (lane == 0) {
    if (gemm == kGemmGateUp) {
      // every CTA arrived on the layer's SwiGLU counter after its last gate_up unit (timing only: no data read here)
      uint32_t const *count = swi_count(arena, layer);
      uint32_t const want = epoch * uint32_t(grid);
      unsigned long long start = 0;
      for (uint32_t spin = 0; int32_t(*reinterpret_cast<uint32_t const volatile *>(count) - want) < 0; ++spin)
        if ((spin & 63u) == 0u) {
          if (start == 0)
            start = globaltimer();
          else
            check_deadline(start);
        }
    } else {
      uint64_t const *word = qkv_ll(arena, layer) + gemm_gate_word(kGemmQkv, grid);
      uint32_t const want = ll_tag(epoch);
      unsigned long long start = 0;
      for (uint32_t spin = 0; !ll_ok(ld_relaxed_sys_u64(word), want); ++spin)
        if ((spin & 63u) == 0u) {
          if (start == 0)
            start = globaltimer();
          else
            check_deadline(start);
        }
    }
  }
  __syncwarp();
}

// L2 prefetch of `bytes` (a multiple of 16) from `src`, 16 KB per instruction.
__device__ __forceinline__ void prefetch_l2_range(void const *src, uint32_t bytes) {
  uint8_t const *p = static_cast<uint8_t const *>(src);
  for (uint32_t off = 0; off < bytes; off += 16384u)
    bulk_prefetch_l2(p + off, bytes - off < 16384u ? bytes - off : 16384u);
}

__device__ void producer(Args const &a, WeightMaps const &maps, Producer stream, uint32_t epoch, int layer, int first_gemm,
                         int last_gemm, int cta, int grid, int lane) {
  uint64_t const policy = evict_first_policy();
  StageIter ld;
  ld.start(first_gemm, last_gemm, cta, grid);
  uint8_t *arena = a.arena[a.rank];
  int prev = -1;
  LayerArgs const &args = a.layer[layer];
  // Units of the kernel's first GEMM after the CTA's first one (qkv / gate_up: 160 units on fewer CTAs) reach the ring only
  // when that unit's stages leave it: pull their rows (plan constants) into L2 at entry.
  if (lane == 0 && (first_gemm == kGemmQkv || first_gemm == kGemmGateUp)) {
    for (int u = first_gemm_unit(cta, grid) + grid; u < gemm_units(first_gemm); u += grid) {
      if (first_gemm == kGemmQkv) {
        prefetch_l2_range(args.qkv + size_t(u) * kTallRows * kHidden, uint32_t(kTallRows * kHidden));
        prefetch_l2_range(args.qkv_sf + size_t(u) * kTallRows * kMaxSfRow, uint32_t(kTallRows * kMaxSfRow));
      } else {
        for (int half = 0; half < 2; ++half) {
          size_t const row = size_t(half * kInter + u * kPairRows);
          prefetch_l2_range(args.gate_up + row * kHidden, uint32_t(kPairRows * kHidden));
          prefetch_l2_range(args.gate_up_sf + row * kMaxSfRow, uint32_t(kPairRows * kMaxSfRow));
        }
      }
    }
  }
  for (; ld.valid; stream.advance()) {
    if (prev >= 0 && ld.gemm != prev)
      hold_next_gemm(arena, epoch, layer, prev, cta, grid, lane);
    prev = ld.gemm;
    uint32_t const dst = stream.acquire();
    if (lane == 0) {
      uint32_t const full = stream.full();
      switch (ld.gemm) {
      case kGemmQkv:
        GemmShape<kGemmQkv>::issue(args, maps, layer, ld.u, ld.st, dst, full, policy);
        break;
      case kGemmO:
        GemmShape<kGemmO>::issue(args, maps, layer, ld.u, ld.st, dst, full, policy);
        break;
      case kGemmGateUp:
        GemmShape<kGemmGateUp>::issue(args, maps, layer, ld.u, ld.st, dst, full, policy);
        break;
      default:
        GemmShape<kGemmDown>::issue(args, maps, layer, ld.u, ld.st, dst, full, policy);
        break;
      }
    }
    __syncwarp();
    ld.next(cta, grid);
  }
}

} // namespace
} // namespace dspark_draft
