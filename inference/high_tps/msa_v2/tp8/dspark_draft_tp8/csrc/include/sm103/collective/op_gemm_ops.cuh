#pragma once

// The four GEMM OPs (M4 shapes, per rank): qkv [7, 7168] x [kQkvRows, 7168]^T (this rank's q
// heads | k | v), o_proj [7, kQSize] x [7168, kQSize]^T (TP partial), gate_up [7, 7168] x [2
// kInter, 7168]^T (gate | up, SwiGLU-OAI epilogue), down [7, kInter] x [7168, kInter]^T (TP
// partial). Schedule: units of 16 weight rows x the full K (gate_up: 8 gate + the matching 8 up
// rows), stages of 16 rows x 2048 K bytes and one K-tail stage (map 1), stored as 128-byte swizzled
// K blocks.

#include "collective/op_gemm_common.cuh"

namespace dspark_draft {
namespace {

template <int G> struct GemmShape {
  __host__ __device__ static constexpr int units() { return gemm_n(G) / kTallRows; }
  __device__ static int stages(int) { return gemm_stage_count(G); }
  static uint8_t const *weight(LayerArgs const &a) {
    return G == kGemmQkv ? a.qkv : G == kGemmO ? a.o : G == kGemmGateUp ? a.gate_up : a.down;
  }
  __device__ static uint8_t const *scales(LayerArgs const &a) {
    return G == kGemmQkv      ? a.qkv_sf
           : G == kGemmO      ? a.o_sf
           : G == kGemmGateUp ? a.gate_up_sf
                              : a.down_sf;
  }
  // Producer side: issue stage st of unit u (lane 0 of the weight-stream warp).
  __device__ static void issue(LayerArgs const &args, WeightMaps const &maps, int layer, int u,
                               int st, uint32_t dst, uint32_t full, uint64_t policy) {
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
      bulk_load(dst + kSlotW + kPairRows * ksf, sf + size_t(y1) * ksf, uint32_t(kPairRows * ksf),
                full, policy);
    } else {
      int const y0 = u * kTallRows;
      tma_load_3d(dst, &maps.map[layer][G][map], 0, y0, kb, full, policy);
      bulk_load(dst + kSlotW, sf + size_t(y0) * ksf, uint32_t(kTallRows * ksf), full, policy);
    }
  }
  // Host side: the full-stage and the tail-stage maps of one layer (dims (128 bytes, rows, K /
  // 128), byte strides (K, 128), 128-byte swizzle; box rows 16, gate_up 8).
  static bool encode(PFN_cuTensorMapEncodeTiled_v12000 encode, LayerArgs const &args, int layer,
                     WeightMaps *maps) {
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
      if (encode(&maps->map[layer][G][m], CU_TENSOR_MAP_DATA_TYPE_UINT8, 3,
                 const_cast<uint8_t *>(weight(args)), dims, strides, box, elements,
                 CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
        return false;
    }
    return true;
  }
};
static_assert(gemm_full_stages(kGemmQkv) * kStageRow + gemm_tail_bytes(kGemmQkv) == kHidden,
              "qkv K stages");
static_assert(gemm_tail_bytes(kGemmO) == 0 &&
                  gemm_full_stages(kGemmDown) * kStageRow + gemm_tail_bytes(kGemmDown) == kInter,
              "o: whole 2048-byte stages; down: whole stages and a K tail of whole warp groups");

// o_proj / down: the unit's FP32 partial into the reduction buffer, then the epilogue (warps 0-1):
// this rank's TP partial (bf16 pairs) pushed to every rank, the peers first (one-shot TP sum:
// op_tp_norm.cuh norm_dist adds the kTp senders itself), two words per 16-byte store.
template <int G> __device__ __forceinline__ void gemm_unit(Ctx &c, int layer, int u, int parity) {
  static_assert(G == kGemmO || G == kGemmDown, "the TP-partial GEMMs");
  float *red = reinterpret_cast<float *>(c.smem + kSmemRed) + parity * kConsumerWarps * 32 * 4;
  float2 acc01 = make_float2(0.0f, 0.0f), acc23 = make_float2(0.0f, 0.0f);
  gemm_mainloop<G>(c, acc01, acc23, red);
  *reinterpret_cast<float4 *>(red + (c.warp * 32 + c.lane) * 4) =
      make_float4(acc01.x, acc01.y, acc23.x, acc23.y);
  consumer_sync();
  // No barrier after the epilogue: the next unit reduces into the other buffer, and the one after
  // it writes this buffer only after that unit's barrier, which follows these reads.
  if (c.tid < 2 * 32) {
    int const t = c.tid / (kTallRows / 2), pair = c.tid % (kTallRows / 2);
    uint32_t const gen = sum_generation(c, G == kGemmO ? 2 * layer + 1 : 2 * layer + 2);
    uint64_t word = 0;
    if (t < kRows)
      word = uint64_t(pack_bf16(tall_sum(red, t, 2 * pair), tall_sum(red, t, 2 * pair + 1))) |
             (uint64_t(gen + 1u) << 32);
    uint64_t const next = __shfl_down_sync(0xffffffffu, word, 1);
    if (t < kRows && (pair & 1) == 0) {
#pragma unroll
      for (int k = 1; k <= kTp; ++k)
        st_ll2(ll_row(c.a.arena[(c.a.rank + k) % kTp], int(gen & 1u), c.a.rank, t) +
                   u * (kTallRows / 2) + pair,
               word, next);
    }
  }
}

// The merged layer image (draft_layers.cu layer_body): the K = 7168 GEMM of a layer kernel launch,
// qkv (ATTN phase) or gate_up (FFN phase, `ffn`), as one code copy: the same prologue (the norm
// stage's activation), units in the same CTA order (first_gemm_unit), gemm_mainloop<kGemmQkv> with
// gate_up's row-pair slot layout selected at run time, then the phase's epilogue: the qkv LL6
// words, or the unit's 8 SwiGLU channels of the 7 rows as plain BF16 stores (published by the CTA's
// arrival after its last unit).
__device__ __forceinline__ void gemm_unit_a(Ctx &c, int layer, int u, int parity, bool ffn) {
  float *red = reinterpret_cast<float *>(c.smem + kSmemRed) + parity * kConsumerWarps * 32 * 4;
  float2 acc01 = make_float2(0.0f, 0.0f), acc23 = make_float2(0.0f, 0.0f);
  gemm_mainloop<kGemmQkv>(c, acc01, acc23, red, ffn);
  *reinterpret_cast<float4 *>(red + (c.warp * 32 + c.lane) * 4) =
      make_float4(acc01.x, acc01.y, acc23.x, acc23.y);
  consumer_sync();
  // No barrier after the epilogue (see gemm_unit).
  if (ffn) {
    if (c.tid < kRows * kPairRows) {
      int const t = c.tid / kPairRows, i = c.tid % kPairRows;
      float const gv = fminf(bf16r(tall_sum(red, t, i)), kSwigluLimit);
      float const uv =
          fminf(fmaxf(bf16r(tall_sum(red, t, kPairRows + i)), -kSwigluLimit), kSwigluLimit);
      float const sigmoid = 1.0f / (1.0f + expf(-gv * kSwigluAlpha));
      swi_plain(c.arena, layer)[t * kInter + u * kPairRows + i] =
          uint16_t(f2bf(gv * sigmoid * (uv + 1.0f)));
    }
  } else {
    if (c.tid < kRows * kTallRows / 2) {
      int const t = c.tid / (kTallRows / 2), pair = c.tid % (kTallRows / 2);
      uint64_t const word = pack_bf16(tall_sum(red, t, 2 * pair), tall_sum(red, t, 2 * pair + 1));
      st_relaxed_gpu_u64(qkv_ll(c.arena, layer) + t * kQkvLLRowWords + u * (kTallRows / 2) + pair,
                         ll_word(word, ll_tag(c.epoch)));
    }
  }
}
__device__ void gemm_phase_a(Ctx &c, int layer, bool ffn) {
  static_assert(gemm_k(kGemmQkv) == gemm_k(kGemmGateUp) &&
                    gemm_first_unit(kGemmQkv, 1, 2, 0) == gemm_first_unit(kGemmGateUp, 1, 2, 0),
                "qkv and gate_up share K, stages, scale stride and unit order");
  int const units = ffn ? GemmShape<kGemmGateUp>::units() : GemmShape<kGemmQkv>::units();
  // qkv_forward (the device-resident step's ATTN(0)): qkv's units in CTA order, as the weight
  // stream's
  int const first =
      !ffn && qkv_forward(layer, c.a.loop) ? c.cta : gemm_first_unit(kGemmQkv, c.cta, c.grid, 0);
  if (!gemm_prologue<kGemmQkv>(c, layer, units, first, ffn ? 2 * layer + 1 : 2 * layer))
    return;
  int parity = 0;
  for (int u = first; u < units; u += c.grid, parity ^= 1)
    gemm_unit_a(c, layer, u, parity, ffn);
  consumer_sync(); // the phase's shared memory is reused by the next phase
}

template <int G> __device__ void gemm_phase(Ctx &c, int layer) {
  constexpr int units = GemmShape<G>::units();
  int const first = gemm_first_unit(G, c.cta, c.grid,
                                    G == kGemmO ? o_first_unit(c.cta, c.grid, c.misc->kv_len) : 0);
  if (!gemm_prologue<G>(c, layer, units, first))
    return;
  int parity = 0;
  for (int u = first; u < units; u += c.grid, parity ^= 1)
    gemm_unit<G>(c, layer, u, parity);
  consumer_sync(); // the phase's shared memory is reused by the next phase
}

} // namespace
} // namespace dspark_draft
