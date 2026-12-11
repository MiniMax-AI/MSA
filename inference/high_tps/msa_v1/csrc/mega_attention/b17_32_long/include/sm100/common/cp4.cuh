/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The CP4 exchanges in this extension's peer-exchange region (config.cuh cp4_request): epoch-tagged
// 16-byte LL records, each written once per call by one single-access 128-bit store and read by one
// single-access 128-bit load (payload and epoch observed together), two payload generations (epoch
// & 1: a rank runs at most one call ahead of a peer, every call ends in the TP4 reduction). The
// epoch is the context-wide peer-exchange call counter of the CTA (control area, u64 per CTA, + 1
// per call of every runner of this extension that holds a CP4 request), compared in full for
// equality: a record of another call never matches.
#pragma once

#include "sync.cuh"

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::cp4 {

// Control: the per-CTA call counters (u64 [kGrid]).
__device__ __forceinline__ uint64_t *epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint64_t *>(p.tp_unicast + p.tp_px_offset) + cta;
}
// Payload: QI of the CP4 requests' tokens, [gen][head][token][16 records of 8 dims], written by the
// head's owner into the other ranks' copies; then the CP4 page scores, [gen][request][row
// pair][source slot][local page j], written by the scoring rank (source) into the index head's
// owner's copy: record {score of row 2 q, score of row 2 q + 1} of page 4 j + source. The owner's
// slot of source rank s is (s - owner - 1) & 3 (0..2); the owner's own pages stay in its arena
// (arena::kCp4Own, the same records).
constexpr int kMaxRequests = mailbox::kMtTokens / kRows; // 32
constexpr int kPairs = kRows / 2;
constexpr uint64_t kQiOff = 0;
constexpr uint64_t kScoreOff = 2ull * kWorld * mailbox::kMtTokens * 16 * 16;
constexpr uint64_t kScoreGenBytes = uint64_t(kMaxRequests) * kPairs * (kWorld - 1) * kCp4Local * 16;
constexpr uint64_t kPayloadBytes = kScoreOff + 2ull * kScoreGenBytes;
static_assert(kPayloadBytes <= mailbox::kPxPayloadBytes &&
                  uint64_t(kGrid) * 8 <= mailbox::kPxCtrlBytes,
              "the CP4 exchange fits the region");
static_assert(kBatch <= kMaxRequests, "one score block per request");
__device__ __forceinline__ uint8_t *payload(const Params &p, int rank) {
  return p.tp_peer[rank] + p.tp_px_offset + p.tp_px_ctrl_bytes;
}
__device__ __forceinline__ uint64_t qi_off(uint64_t epoch, int head, int tok, int m) {
  return kQiOff +
         ((((epoch & 1ull) * kWorld + uint64_t(head)) * mailbox::kMtTokens + uint64_t(tok)) * 16 +
          uint64_t(m)) *
             16;
}
// The score record of (request, row pair q, source slot, local page j) in an owner's copy.
__device__ __forceinline__ uint64_t score_off(uint64_t epoch, int request, int q, int slot, int j) {
  return kScoreOff + (epoch & 1ull) * kScoreGenBytes +
         ((uint64_t(request * kPairs + q) * (kWorld - 1) + uint64_t(slot)) * kCp4Local +
          uint64_t(j)) *
             16;
}
// The owner's slot of a source rank.
__host__ __device__ inline int score_slot(int source, int owner) {
  return (source - owner - 1) & (kWorld - 1);
}
// One LL record {payload, epoch}: one single-copy-atomic 128-bit system-scope access each way.
__device__ __forceinline__ void st_ll(void *a, uint64_t lo, uint64_t epoch) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(epoch)
      : "memory");
}
__device__ __forceinline__ void ld_ll(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
}

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS::cp4
