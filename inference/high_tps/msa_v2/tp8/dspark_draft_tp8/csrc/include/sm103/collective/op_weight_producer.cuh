#pragma once

// The weight stream of a layer kernel: the last warp issues every stage of the kernel's two GEMMs
// in consumption order. Weights are plan constants, so the stream starts at kernel entry, before
// griddepcontrol.wait (overlapping the previous kernel's tail).

#include "collective/op_gemm_ops.cuh"

namespace dspark_draft {
namespace {

// L2 prefetch of `bytes` (a multiple of 16) from `src`, 16 KB per instruction.
__device__ __forceinline__ void prefetch_l2_range(void const *src, uint32_t bytes) {
  uint8_t const *p = static_cast<uint8_t const *>(src);
#pragma unroll 1 // once per call (the commit's L2 pulls): kept rolled (instruction footprint)
  for (uint32_t off = 0; off < bytes; off += 16384u)
    bulk_prefetch_l2(p + off, bytes - off < 16384u ? bytes - off : 16384u);
}

// Templated on the phase's GEMM pair (ATTN: qkv, o; FFN: gate_up, down). The later units of the
// first GEMM are not L2-prefetched at entry: they stream through the ring like the second GEMM's.
// Two pacings (timing only: same stages, same order):
// - FFN: gate_up -> down (see `pace` below);
// - ATTN: o_proj's last wave (448 = 3 x 148 + 4 units: units 444 .. 447 on four CTAs) ends the TP
//   sum's partials: a CTA outside it keeps one o_proj stage in flight once the ring's first o_proj
//   fill is issued (each later stage waits until the previous one landed), so the last wave's CTAs
//   take the larger share of HBM for their fourth unit.
// The CTA runs the most units of GEMM g (its last wave), with the unit order of gemm_first_unit
// (not o_proj: its map depends on the step's kv_len).
__device__ __forceinline__ bool in_last_wave_of(int g, int cta, int grid) {
  int const units = gemm_units(g), first = gemm_first_unit(g, cta, grid, 0);
  return first < units && (units - 1 - first) / grid == (units - 1) / grid;
}
// The context K / V rows of the CTA's attention chunks into L2 (lane 0 of the weight-stream warp;
// the first item of a chunk). Only rows below kv_len - kRows - kCommitRows: the commits of earlier
// calls wrote them (the step's own commit may still be writing the rows above).
__device__ void prefetch_attention_kv(Args const &a, int kv_len, int layer) {
  int const keys = kv_len < kWindow ? kv_len : kWindow;
  int const start = kv_len - keys;
  int const settled = kv_len - kRows - kCommitRows;
  int const items = kHeadGroups * ((keys - kRows + kChunk - 1) /
                                   kChunk); // the context keys' chunks (op_attention.cuh)
  for (int item = first_attention_item(int(blockIdx.x)); item < items; item += int(gridDim.x)) {
    if (item_group(item) != 0)
      continue;
    int const p0 = start + item_chunk(item) * kChunk;
    int const p1 = p0 + kChunk < settled ? p0 + kChunk : settled;
    if (p1 > p0) {
      bulk_prefetch_l2(a.layer[layer].k_cache + size_t(p0) * kHeadDim,
                       uint32_t(p1 - p0) * kHeadDim * 2u);
      bulk_prefetch_l2(a.layer[layer].v_cache + size_t(p0) * kHeadDim,
                       uint32_t(p1 - p0) * kHeadDim * 2u);
    }
  }
}

template <int kFirstGemm, int kLastGemm>
__device__ void producer(Args const &a, WeightMaps const &maps, Producer stream, int layer, int cta,
                         int grid, int lane) {
  constexpr int first_gemm = kFirstGemm, last_gemm = kLastGemm;
  uint64_t const policy = evict_first_policy();
  SmemMisc *misc = stream.ring.misc;
  StageIter ld;
  bool const qkv_fwd = kFirstGemm == kGemmQkv && qkv_forward(layer, a.loop);
  ld.qkv_fwd = qkv_fwd;
  ld.start(first_gemm, last_gemm, cta, grid, 0); // o_first (o_proj's unit map at the step's kv_len)
                                                 // is set with the entry data below
  // The ATTN pair needs the step's kv_len (o_proj's unit map, the K / V prefetch): taken after the
  // CTA's first qkv stage is issued (misc->entry: kernel_entry's thread 0 wrote it), before any
  // o_proj stage (every CTA has at least one qkv unit of 4 stages).
  constexpr bool kNeedsEntry = kLastGemm == kGemmO;
  bool entry_pending = kNeedsEntry;
  auto take_entry = [&]() {
    mbar_wait(smem_u32(&misc->entry), 0u);
    ld.o_first = o_first_unit(cta, grid, misc->kv_len);
    if (lane == 0)
      prefetch_attention_kv(a, misc->kv_len, layer);
    __syncwarp();
    entry_pending = false;
  };
  LayerArgs const &args = a.layer[layer];
  // kPlanAttn: the ring's last slot is also the attention slice; its first o_proj stage waits until
  // the consumers released the slice after the attention phase (the slot's earlier stages are qkv
  // stages, consumed before the attention phase starts)
  bool attn_hold = kLastGemm == kGemmO;
  // FFN: a CTA outside gate_up's last wave (and outside down's) keeps at most one of its stages in
  // flight from its second gate_up unit until its first `depth` down stages are issued; the last
  // wave's CTAs (one more gate_up unit, the SwiGLU counter waits for them) keep the full ring in
  // flight and so get the larger share of HBM
  bool pace = kFirstGemm == kGemmGateUp && !in_last_wave(cta, grid, gemm_units(kGemmGateUp)) &&
              !in_last_wave_of(kGemmDown, cta, grid);
  uint32_t paced_down = 0;
  // o_proj (ATTN): the pacing is decided at the CTA's first o_proj stage (its unit map comes with
  // the entry data); o_items counts the CTA's o_proj stages
  bool opace = false;
  uint32_t o_items = 0;
  for (; ld.valid; stream.advance()) {
    if (attn_hold && ld.gemm == kGemmO && stream.item % stream.ring.depth == uint32_t(kAttnSlot)) {
      mbar_wait(smem_u32(&stream.ring.misc->attnfree), 0u);
      attn_hold = false;
    }
    if (kLastGemm == kGemmO && ld.gemm == kGemmO) {
      if (o_items == 0)
        opace = (gemm_units(kGemmO) - 1 - ld.o_first) / grid !=
                (gemm_units(kGemmO) - 1) / grid; // outside o_proj's last wave
      if (opace && o_items >= stream.ring.depth) {
        uint32_t const landed = stream.item - 1u; // the previous o_proj stage landed: at most this
                                                  // stage in flight
        mbar_wait(stream.ring.full(landed), (landed / stream.ring.depth) & 1u);
      }
      ++o_items;
    }
    if (kFirstGemm == kGemmGateUp && pace) {
      if (ld.gemm == kLastGemm && paced_down++ == stream.ring.depth) {
        pace = false;
      } else if (stream.item >= stream.ring.depth) {
        uint32_t const landed = stream.item - 1u; // stage item - 1 landed: at most
                                                  // stage item in flight
        mbar_wait(stream.ring.full(landed), (landed / stream.ring.depth) & 1u);
      }
    }
    uint32_t const dst = stream.acquire();
    if (lane == 0) {
      uint32_t const full = stream.full();
      if (ld.gemm == kFirstGemm)
        GemmShape<kFirstGemm>::issue(args, maps, layer, ld.u, ld.st, dst, full, policy);
      else
        GemmShape<kLastGemm>::issue(args, maps, layer, ld.u, ld.st, dst, full, policy);
    }
    __syncwarp();
    if (kNeedsEntry && entry_pending)
      take_entry(); // before ld.next: the iterator reaches o_proj only after the CTA's qkv stages
    ld.next(cta, grid);
  }
}

} // namespace
} // namespace dspark_draft
