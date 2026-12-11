/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Batch-independent geometry and the kernel parameters of the MiniMax-M3.1 TP4 decode Attention
// tensor-core mega kernel (three to eight requests per call), shared by every per-request-count
// instance (config.cuh) and the host API.
#pragma once

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace mega_attention_b3_8 {

// ---- launch geometry --------------------------------------------------------
// 18 warps: four worker groups of four warps (a group's 128 threads cover the 128 TMEM lanes), the
// tensor-core issue warp and the producer warp. The OPs inherited from the mega kernel run on the
// first eight warps ("consumers", named barrier 1).
constexpr int kGrid = 148;
constexpr int kGroupWarps = 4;
constexpr int kGroups = 4;
constexpr int kWorkerWarps = kGroups * kGroupWarps; // 16
constexpr int kWorkerThreads = kWorkerWarps * 32;   // 512
constexpr int kMmaWarp = kWorkerWarps;              // 16
constexpr int kProducerWarp = kWorkerWarps + 1;     // 17
constexpr int kBlock = (kWorkerWarps + 2) * 32;     // 576
constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;

// ---- model geometry (per TP rank) -------------------------------------------
constexpr int kWorld = 4;
constexpr int kHidden = 6144;
constexpr int kHeads = 16;
constexpr int kHeadDim = 128;
constexpr int kHeadSlots = 20; // 16 Q, K, V, QI, KI
constexpr int kHeadK = 16;
constexpr int kHeadV = 17;
constexpr int kHeadQi = 18;
constexpr int kHeadKi = 19;
constexpr int kProjRows = kHeadSlots * kHeadDim; // 2560
constexpr int kAttnK = kHeads * kHeadDim;        // 2048, OProj K
constexpr int kRotaryDim = 64;
constexpr int kPage = 128;
constexpr int kTopK = 16;
constexpr int kMaxPages = 8192;
constexpr int kPageDataBytes = kPage * kHeadDim / 2;   // 8192 packed E2M1
constexpr int kPageScaleBytes = kPage * kHeadDim / 16; // 1024 E4M3

// ---- tensor-core tiles -------------------------------------------------------------
// Weights stream as K128 blocks of 128 rows (16 KB, K-major, 128B swizzle; two blocks per ring
// slot) with their 512 B UE8M0 scale atom; activations / O images are the N = kTokens operand.
constexpr int kTileM = 128;
constexpr int kBlockK = 128;
constexpr uint32_t kBlockBytes = kTileM * kBlockK; // 16384
constexpr uint32_t kSfAtomBytes = 512;             // 128 rows x 4 K32 scales
constexpr int kHiddenBlocks = kHidden / kBlockK;   // 48
constexpr int kAttnBlocks = kAttnK / kBlockK;      // 16
constexpr int kWoTiles = kHidden / kTileM;         // 48
constexpr int kXqBoxBlocks = 4;                    // K128 blocks per activation TMA box

// ---- shared-memory ring slots ----------------------------------------------------
constexpr uint32_t kSlotBytes = 32768;
constexpr int kBlocksPerSlot = kSlotBytes / kBlockBytes;             // 2
constexpr uint32_t kKiPageStride = kPageDataBytes + kPageScaleBytes; // 9216, 1024 aligned
constexpr uint32_t kKvKData = 0;
constexpr uint32_t kKvKScale = kPageDataBytes;
constexpr uint32_t kKvVData = kPageDataBytes + kPageScaleBytes;
constexpr uint32_t kKvVScale = 2 * kPageDataBytes + kPageScaleBytes;
constexpr uint32_t kKvBytes = 2 * (kPageDataBytes + kPageScaleBytes);
static_assert(kKvBytes <= kSlotBytes, "K/V page pair fits one slot");

// ---- TP4 mailbox (shared with the mega backend; see tp4_mailbox_layout.hpp) ----
namespace mailbox {
constexpr int kGenerations = 3;
constexpr unsigned short kEmpty = 0x8000;
// This extension's multi-token mailbox (placed by tp4_multi_request_layout.hpp): u32 generation
// words, one per CTA (every call increments its word once, so publisher and consumer CTAs of one
// call agree on generation = count % 3 whatever the request count), then bf16 [3 generations][4
// ranks][kMtTokens][6144] payload (0x8000 = empty).
constexpr int kMtTokens = 64;
constexpr uint64_t kMtEpochBytes = 4096;
constexpr uint64_t kMtPayloadBytes = uint64_t(kGenerations) * 4 * kMtTokens * 6144 * 2;
// This extension's peer-exchange region (tp4_multi_request_layout.hpp): control area, then payload.
constexpr uint64_t kPxCtrlBytes = 1ull << 20;
constexpr uint64_t kPxPayloadBytes = 8ull << 20;
constexpr uint64_t kPxXqBytes = 512ull << 10;
constexpr uint64_t kPxXqImageBytes = 64ull * 6144;
static_assert(kPxXqImageBytes + 48ull * 512 <= kPxXqBytes,
              "the activation image and its atoms fit the peer-exchange region's tail");
constexpr uint64_t kPxQiPartOffset = 1ull << 20;
constexpr uint64_t kPxQiPartBytes = 256ull << 10;
static_assert(6ull * 64 * 128 * 4 <= kPxQiPartBytes,
              "the QI head's partials fit their peer-exchange region slice (every request count)");
static_assert(kPxQiPartOffset + kPxQiPartBytes <= kPxPayloadBytes - kPxXqBytes,
              "the QI partials lie below the activation image");
} // namespace mailbox

// ---- kernel parameters ---------------------------------------------------------
struct alignas(64) Params {
  CUtensorMap tm_proj; // projection weight [2560][6144] B, box 128 B x 128 rows x 2 K128 blocks,
                       // 128B swizzle
  CUtensorMap tm_wo;   // OProj weight [6144][2048] B, same box
  CUtensorMap tm_ki;   // KI cache data [page][64 rows][128 B], 128B swizzle
  CUtensorMap tm_k;    // K cache data, same
  CUtensorMap tm_xq; // arena MXFP8 activation [tokens][6144] B, box 128 B x tokens x 4 K128 blocks,
                     // 128B swizzle
  CUtensorMap tm_o;  // o_out MXFP8 attention output [tokens][2048] B, the same box
  CUtensorMap tm_o8; // o_out as well, box 128 B x 8 tokens (one request) x 1 K128 block (two-pass
                     // OPROJ's pass 1)
  // inputs
  const __nv_bfloat16 *layer_input;  // [kTokens][6144]
  const __nv_bfloat16 *input_norm;   // [6144]
  const __nv_bfloat16 *head_norm[4]; // q, k, qi, ki gammas [128]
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
  const int *kv_indices;    // logical -> physical page, attention ([requests][kv_table_stride])
  const int *indexer_table; // logical -> physical page, KI ([requests][indexer_table_stride])
  // outputs
  uint8_t *q_out;                     // e4m3 [8][16][128]
  uint8_t *qi_out;                    // e4m3 [8][128]
  int *kv_block_indexes;              // int32 [8][1][16]
  uint8_t *o_out;                     // e4m3 [8][16][128]
  uint8_t *o_sf_out;                  // u8, o_sf[head * 512 + token * 16 + group]
  __nv_bfloat16 *attention_residual;  // [8][6144]
  __nv_bfloat16 *post_attention_norm; // [8][6144]
  // workspaces
  uint8_t *arena;
  uint8_t *tp_unicast;
  uint8_t *tp_multicast;
  int tp_rank;
  // scalars
  float input_eps, head_eps, post_eps;
  float k_global, v_global, ki_global; // NVFP4 dequant global scales
  float softmax_log2_scale;            // scale_q * scale_k * sm_scale * log2(e)
  float v_out_scale;                   // scale_v applied to partial O
  uint64_t wait_timeout_ns;
  // multiple requests
  int64_t kv_table_stride;       // int32 elements between the kv_indices rows of two requests
  int64_t indexer_table_stride;  // the same for indexer_table
  uint64_t tp_mt_epoch_offset;   // multi-token mailbox: u32 [kGrid] generation words
  uint64_t tp_mt_payload_offset; // multi-token mailbox payload
  // The peer-exchange region of the context-parallel indexer mode: offset, control bytes and
  // payload bytes in the TP4 workspace, all 0 on a context without peer mappings (every request is
  // then scored one index head per rank).
  uint64_t tp_px_offset, tp_px_ctrl_bytes, tp_px_payload_bytes;
  // Every rank's TP4 workspace mapped in this process (tp_peer[tp_rank] == tp_unicast), or all null
  // with tp_px_* = 0.
  uint8_t *tp_peer[4];
  // Local scratch in the context's peer-exchange payload, or this runner's arena
  // without peer mappings. Calls sharing a context are serialized. NORM publishes
  // the activation behind XqReady; PROJ publishes QI partials behind PartReady.
  uint8_t *xq_image;
  uint8_t *xq_atoms;
  float *qi_part;
};

// ---- compiled kernel instances (one per request count) ------------------------------
// Arena offsets of the scratch the host API places in the arena on a context without peer
// mappings: the activation image, its scale atoms and the PROJ partials (the QI partials at the
// QI head's slot).
struct ArenaOffsets {
  size_t xq, xq_atoms, part_rec;
};
struct KernelInstance {
  int batch; // requests per call
  int (*init)(int device);
  cudaError_t (*launch)(const Params &params, bool diag, cudaStream_t stream);
  size_t arena_bytes;
  ArenaOffsets offsets;
  int cp4_min_pages; // history pages from which a request is scored CP4 (config.cuh kCp4MinPages)
};

} // namespace mega_attention_b3_8
