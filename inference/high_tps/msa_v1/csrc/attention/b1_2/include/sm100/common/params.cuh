/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Batch-independent geometry and the kernel parameters of the MiniMax-M3.1 TP4 decode Attention
// OPs, shared by every per-batch-size instance (config.cuh) and the host API.
//
// Non-mega form: a call is a fixed chain of nine stage kernels (NORM -> PROJ -> FIN -> SCORE -> TOPK -> ATTN ->
// COMBINE -> OPROJ -> FINAL, kernel/attention_stages.cuh) chained with programmatic dependent launch; each stage
// runs the OP device code of the persistent mega kernel on the CTAs that had this role in its 148-CTA role table.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace attention_b1_2 {

// ---- launch geometry --------------------------------------------------------
constexpr int kGrid = 148;
constexpr int kConsumerWarps = 8;
constexpr int kProducerWarps = 4;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerThreads = kProducerWarps * 32;
constexpr int kBlock = kConsumerThreads + kProducerThreads;
constexpr int kConsumerRegs = 216;
constexpr int kProducerRegs = 72;

// ---- model geometry (per TP rank) -------------------------------------------
constexpr int kWorld = 4;
constexpr int kHidden = 6144;
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kHeadSlots = 20;  // 16 Q, K, V, QI, KI
constexpr int kHeadK = 16;
constexpr int kHeadV = 17;
constexpr int kHeadQi = 18;
constexpr int kHeadKi = 19;
constexpr int kProjRows = kHeadSlots * kHeadDim;  // 2560
constexpr int kAttnK = kHeads * kHeadDim;         // 2048, OProj K
constexpr int kRotaryDim = 64;
constexpr int kPage = 128;
constexpr int kTopK = 16;
constexpr int kMaxPages = 8192;
constexpr int kPageDataBytes = kPage * kHeadDim / 2;  // 8192 packed E2M1
constexpr int kPageScaleBytes = kPage * kHeadDim / 16;  // 1024 E4M3

// ---- tiles ------------------------------------------------------------------
constexpr int kTileRows = 16;
constexpr int kTileK = 2048;
constexpr int kProjTiles = kProjRows / kTileRows;  // 160
constexpr int kKSegs = kHidden / kTileK;           // 3
constexpr int kTilesPerHead = kHeadDim / kTileRows;  // 8
constexpr int kProjPartials = kTilesPerHead * kKSegs;  // 24 per head
constexpr int kWoTiles = kHidden / kTileRows;      // 384
constexpr int kGroupsPerWarp = kTileK / 32 / kConsumerWarps;  // 8 K32 groups per warp

// ---- shared-memory ring slots ----------------------------------------------------
constexpr uint32_t kSlotBytes = 32768;
constexpr int kKiPagesPerItem = 3;
constexpr uint32_t kKiPageStride = kPageDataBytes + kPageScaleBytes;  // 9216, 1024 aligned
constexpr uint32_t kKvKData = 0;
constexpr uint32_t kKvKScale = kPageDataBytes;
constexpr uint32_t kKvVData = kPageDataBytes + kPageScaleBytes;
constexpr uint32_t kKvVScale = 2 * kPageDataBytes + kPageScaleBytes;
constexpr uint32_t kKvBytes = 2 * (kPageDataBytes + kPageScaleBytes);
static_assert(kKiPagesPerItem * kKiPageStride <= kSlotBytes, "KI item fits one slot");
static_assert(kKvBytes <= kSlotBytes, "K/V page pair fits one slot");
static_assert(kTileRows * kTileK == kSlotBytes, "one weight tile fills one slot");

// ---- TP4 mailbox (shared with the mega backend; see tp4_mailbox_layout.hpp) ----
namespace mailbox {
constexpr int kGenerations = 3;
constexpr unsigned short kEmpty = 0x8000;
constexpr int kOutputTileChannels = 128;
constexpr int kOutputTiles = kHidden / kOutputTileChannels;  // 48 publish words
constexpr int kOwnersPerToken = 8;                            // consume words per token
// This extension's multi-token mailbox (placed by tp4_multi_request_layout.hpp): u32 generation words, one
// per CTA (every call increments its word once, so publisher and consumer CTAs of one call agree on
// generation = count % 3 whatever the request count), then bf16 [3 generations][4 ranks][kMtTokens][6144]
// payload (0x8000 = empty).
constexpr int kMtTokens = 64;
constexpr uint64_t kMtEpochBytes = 4096;
constexpr uint64_t kMtPayloadBytes = uint64_t(kGenerations) * 4 * kMtTokens * 6144 * 2;
}  // namespace mailbox

// ---- phases (diagnostic masks; production runs all) ------------------------------
constexpr uint32_t kPhProj = 1u << 0;   // PROJ + QKFIN
constexpr uint32_t kPhScore = 1u << 1;  // SCORE
constexpr uint32_t kPhTopk = 1u << 2;   // TOPK
constexpr uint32_t kPhAttn = 1u << 3;   // ATTN + COMBINE
constexpr uint32_t kPhOproj = 1u << 4;  // OPROJ + mailbox publish
constexpr uint32_t kPhFinal = 1u << 5;  // mailbox consume + residual + post norm
constexpr uint32_t kPhAll = 0x3fu;

// ---- kernel parameters ---------------------------------------------------------
struct alignas(64) Params {
  CUtensorMap tm_proj;  // projection weight [2560][6144] B, box 128 B x 16 rows, 128B swizzle
  CUtensorMap tm_wo;    // OProj weight [6144][2048] B, same box
  CUtensorMap tm_ki;    // KI cache data [page][64 rows][128 B], 128B swizzle
  CUtensorMap tm_k;     // K cache data, same
  // inputs
  const __nv_bfloat16 *layer_input;  // [8][6144]
  const __nv_bfloat16 *input_norm;   // [6144]
  const __nv_bfloat16 *head_norm[4];  // q, k, qi, ki gammas [128]
  const __nv_bfloat16 *post_norm;    // [6144]
  const __nv_bfloat16 *cos_sin;      // [rows][64]
  const int64_t *positions;          // [8]
  const int64_t *slot_mapping;       // [8]
  const int *kv_len;                 // device int32 [requests]
  const uint8_t *proj_sf;            // UE8M0 128x4 layout
  const uint8_t *wo_sf;
  // paged caches (byte pointers and page strides)
  uint8_t *k_data;
  uint8_t *k_scale;
  uint8_t *v_data;
  uint8_t *v_scale;
  uint8_t *ki_data;
  uint8_t *ki_scale;
  int64_t k_data_stride, k_scale_stride, v_data_stride, v_scale_stride, ki_data_stride,
      ki_scale_stride;
  const int *kv_indices;     // logical -> physical page, attention ([requests][kv_table_stride])
  const int *indexer_table;  // logical -> physical page, KI ([requests][indexer_table_stride])
  // outputs
  uint8_t *q_out;        // e4m3 [8][16][128]
  uint8_t *qi_out;       // e4m3 [8][128]
  int *kv_block_indexes;  // int32 [8][1][16]
  uint8_t *o_out;        // e4m3 [8][16][128]
  uint8_t *o_sf_out;     // u8, o_sf[head * 512 + token * 16 + group]
  __nv_bfloat16 *attention_residual;  // [8][6144]
  __nv_bfloat16 *post_attention_norm;  // [8][6144]
  // workspaces
  uint8_t *arena;
  uint8_t *tp_unicast;
  uint8_t *tp_multicast;
  uint64_t tp_payload_offset;  // mailbox payload base inside the TP workspace
  uint64_t tp_publish_offset;  // u32[48] publish generations
  uint64_t tp_consume_offset;  // u32[64] consume generations
  int tp_rank;
  // scalars
  float input_eps, head_eps, post_eps;
  float k_global, v_global, ki_global;  // NVFP4 dequant global scales
  float softmax_log2_scale;            // scale_q * scale_k * sm_scale * log2(e)
  float v_out_scale;                   // scale_v applied to partial O
  uint32_t phase_mask;
  uint64_t wait_timeout_ns;
  unsigned long long *trace;  // optional [kGrid][32] globaltimer stamps
  // multiple requests
  int64_t kv_table_stride;       // int32 elements between the kv_indices rows of two requests
  int64_t indexer_table_stride;  // the same for indexer_table
  uint64_t tp_mt_epoch_offset;   // multi-token mailbox: u32 [kGrid] generation words
  uint64_t tp_mt_payload_offset;  // multi-token mailbox payload
  // non-mega stage chain
  int stage;  // the stage kernel these parameters were launched with (set per launch; trace / deadline reports)
};

// ---- compiled kernel instances (one per request count) ------------------------------
// Arena offsets the diagnostic tests read (intermediate scores, partials and images).
struct ArenaOffsets {
  size_t scores, q8, qi8, topk_records, attn_o, attn_stats, o_payload, o_scale, xq, xq_scale, xq_rec;
};
struct KernelInstance {
  int batch;  // requests per call
  int (*init)(int device);
  cudaError_t (*launch)(const Params &params, bool diag, cudaStream_t stream);
  size_t arena_bytes;
  ArenaOffsets offsets;
};

}  // namespace attention_b1_2
