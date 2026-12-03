#pragma once

// The four GEMM OPs (M4 shapes, per rank): qkv [7, 7168] x [2560, 7168]^T (8 q heads | k | v), o_proj [7, 2048] x
// [7168, 2048]^T (TP16 partial), gate_up [7, 7168] x [2560, 7168]^T (gate 0-1279 | up 1280-2559, SwiGLU-OAI epilogue), down
// [7, 1280] x [7168, 1280]^T (TP16 partial). Schedule: units of 16 weight rows x the full K (gate_up: 8 gate + the matching 8
// up rows), stages of 16 rows x 2048 K bytes and one K-tail stage (map 1), stored as 128-byte swizzled K blocks.

#include "collective/op_gemm_common.cuh"

namespace dspark_draft {
namespace {

template <int G> struct GemmShape {
  __host__ __device__ static constexpr int units() { return gemm_n(G) / kTallRows; }
  __device__ static int stages(int) { return gemm_stage_count(G); }
  __device__ static int gate_word(int grid) {
    return G == kGemmGateUp ? swi_word(last_gemm_unit(units(), grid), 0) : last_gemm_unit(units(), grid) * (kTallRows / 2);
  }
  static uint8_t const *weight(LayerArgs const &a) {
    return G == kGemmQkv ? a.qkv : G == kGemmO ? a.o : G == kGemmGateUp ? a.gate_up : a.down;
  }
  __device__ static uint8_t const *scales(LayerArgs const &a) {
    return G == kGemmQkv ? a.qkv_sf : G == kGemmO ? a.o_sf : G == kGemmGateUp ? a.gate_up_sf : a.down_sf;
  }
  // Producer side: issue stage st of unit u (lane 0 of the weight-stream warp).
  __device__ static void issue(LayerArgs const &args, WeightMaps const &maps, int layer, int u, int st, uint32_t dst,
                               uint32_t full, uint64_t policy) {
    constexpr int k = gemm_k(G), ksf = k / kScaleBlock;
    bool const tail = st == gemm_full_stages(G);
    int const kc = tail ? gemm_tail_bytes(G) : kStageRow;
    int const map = tail ? 1 : 0;
    int const kb = st * (kStageRow / kKBlock);
    mbar_expect_tx(full, uint32_t(kTallRows * kc + kTallRows * ksf));
    uint8_t const *sf = scales(args);
    if constexpr (G == kGemmGateUp) {
      int const y0 = u * kPairRows, y1 = kInter + u * kPairRows;
      tma_load_3d(dst, &maps.map[layer][G][map], 0, y0, kb, full, policy);
      tma_load_3d(dst + kSlotW / 2, &maps.map[layer][G][map], 0, y1, kb, full, policy);
      bulk_load(dst + kSlotW, sf + size_t(y0) * ksf, uint32_t(kPairRows * ksf), full, policy);
      bulk_load(dst + kSlotW + kPairRows * ksf, sf + size_t(y1) * ksf, uint32_t(kPairRows * ksf), full, policy);
    } else {
      int const y0 = u * kTallRows;
      tma_load_3d(dst, &maps.map[layer][G][map], 0, y0, kb, full, policy);
      bulk_load(dst + kSlotW, sf + size_t(y0) * ksf, uint32_t(kTallRows * ksf), full, policy);
    }
  }
  // Host side: the full-stage and the tail-stage maps of one layer (dims (128 bytes, rows, K / 128), byte strides (K, 128),
  // 128-byte swizzle; box rows 16, gate_up 8).
  static bool encode(PFN_cuTensorMapEncodeTiled_v12000 encode, LayerArgs const &args, int layer, WeightMaps *maps) {
    constexpr int k = gemm_k(G), n = gemm_n(G);
    cuuint64_t const dims[3] = {cuuint64_t(kKBlock), cuuint64_t(n), cuuint64_t(k / kKBlock)};
    cuuint64_t const strides[2] = {cuuint64_t(k), cuuint64_t(kKBlock)};
    cuuint32_t const elements[3] = {1, 1, 1};
    cuuint32_t const rows = G == kGemmGateUp ? kPairRows : kTallRows;
    int const blocks[2] = {kStageRow / kKBlock, gemm_tail_bytes(G) / kKBlock};
    for (int m = 0; m < 2; ++m) {
      if (blocks[m] == 0)
        continue;
      cuuint32_t const box[3] = {cuuint32_t(kKBlock), rows, cuuint32_t(blocks[m])};
      if (encode(&maps->map[layer][G][m], CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint8_t *>(weight(args)), dims,
                 strides, box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    }
    return true;
  }
};
static_assert(gemm_full_stages(kGemmQkv) * kStageRow + gemm_tail_bytes(kGemmQkv) == kHidden, "qkv K stages");
static_assert(gemm_tail_bytes(kGemmO) == 0 && gemm_full_stages(kGemmDown) == 0 && gemm_tail_bytes(kGemmDown) == kInter,
              "o: one full stage; down: one 1280-byte stage");

// The unit's FP32 partial into the reduction buffer, then the GEMM's epilogue (warps 0-1).
template <int G> __device__ __forceinline__ void gemm_unit(Ctx &c, int layer, int u, int parity, ActFrags<G> const *frags) {
  float *red = reinterpret_cast<float *>(c.smem + kSmemRed) + parity * kConsumerWarps * 32 * 4;
  float2 acc01 = make_float2(0.0f, 0.0f), acc23 = make_float2(0.0f, 0.0f);
  gemm_mainloop<G>(c, acc01, acc23, red, frags);
  *reinterpret_cast<float4 *>(red + (c.warp * 32 + c.lane) * 4) = make_float4(acc01.x, acc01.y, acc23.x, acc23.y);
  consumer_sync();
  // No barrier after the epilogue: the next unit reduces into the other buffer, and the one after it writes this buffer only
  // after that unit's barrier, which follows these reads.
  if constexpr (G == kGemmQkv) {
    if (c.tid < kRows * kTallRows / 2) {
      int const t = c.tid / (kTallRows / 2), pair = c.tid % (kTallRows / 2);
      uint64_t const word = pack_bf16(tall_sum(red, t, 2 * pair), tall_sum(red, t, 2 * pair + 1));
      st_relaxed_gpu_u64(qkv_ll(c.arena, layer) + t * kQkvLLRowWords + u * (kTallRows / 2) + pair, ll_word(word, ll_tag(c.epoch)));
    }
  } else if constexpr (G == kGemmGateUp) {
    // the unit's 8 SwiGLU channels of the 7 rows, plain BF16 stores (published by the CTA's arrival after its last unit)
    if (c.tid < kRows * kPairRows) {
      int const t = c.tid / kPairRows, i = c.tid % kPairRows;
      float const gv = fminf(bf16r(tall_sum(red, t, i)), kSwigluLimit);
      float const uv = fminf(fmaxf(bf16r(tall_sum(red, t, kPairRows + i)), -kSwigluLimit), kSwigluLimit);
      float const sigmoid = 1.0f / (1.0f + expf(-gv * kSwigluAlpha));
      swi_plain(c.arena, layer)[t * kInter + u * kPairRows + i] = uint16_t(f2bf(gv * sigmoid * (uv + 1.0f)));
    }
  } else {
    // o_proj / down: this rank's TP16 partial (bf16 pairs) pushed to every rank, two words per 16-byte store.
    if (c.tid < 2 * 32) {
      int const t = c.tid / (kTallRows / 2), pair = c.tid % (kTallRows / 2);
      uint32_t const gen = sum_generation(c, G == kGemmO ? 2 * layer + 1 : 2 * layer + 2);
      uint64_t word = 0;
      if (t < kRows)
        word = uint64_t(pack_bf16(tall_sum(red, t, 2 * pair), tall_sum(red, t, 2 * pair + 1))) | (uint64_t(gen + 1u) << 32);
      uint64_t const next = __shfl_down_sync(0xffffffffu, word, 1);
      if (t < kRows && (pair & 1) == 0) {
        // reduce-scatter: the unit's columns go to their owner rank only (op_tp_norm.cuh tp_owner)
        st_ll2(ll_row(c.a.arena[u / (kOwnCols / kTallRows)], int(gen & 1u), c.a.rank, t) + u * (kTallRows / 2) + pair, word,
               next);
      }
    }
  }
}

template <int G> __device__ void gemm_phase(Ctx &c, int layer) {
  constexpr int units = GemmShape<G>::units();
  if (!gemm_prologue<G>(c, layer, units))
    return;
  ActFrags<G> frags;
  if constexpr (ActFrags<G>::kN > 0)
    load_act_frags<G>(c, frags);
  int parity = 0;
  for (int u = first_gemm_unit(c.cta, c.grid); u < units; u += c.grid, parity ^= 1)
    gemm_unit<G>(c, layer, u, parity, &frags);
  consumer_sync(); // the phase's shared memory is reused by the next phase
}

} // namespace
} // namespace dspark_draft
