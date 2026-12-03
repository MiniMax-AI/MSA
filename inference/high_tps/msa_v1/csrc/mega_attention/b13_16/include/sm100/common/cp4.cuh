/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// CP4, the context-parallel indexer mode: the layout of this extension's peer-exchange region
// (context-wide epoch, Qi all-gather records, local top-15 candidate lists) and the epoch-tagged LL
// records that carry them.
//
// A request with at least kCp4MinPages history pages (config.cuh) is scored context-parallel on a
// context with peer mappings: rank q scores the request's pages p = q (mod 4) for all four index
// heads (its item j is page 4 j + q: one KI decode, one M128 x N32 product against the four heads'
// Qi), takes the exact local top-15 of every (row, head) and sends head h's lists to rank h, whose
// TopK CTA of the row merges the four lists of its head exactly (the union of the local top-15
// lists holds the global top-15). The selected pages, and everything after them, are those of the
// head-sharded path. The other heads' Qi rows reach a rank as records sent by the peers' QI
// finishers.
#pragma once

#include "sync.cuh"

namespace mega_attention_b13_16::MEGA_ATTENTION_NS::cp4 {

// ---- the peer-exchange region (tp4_multi_request_layout.hpp; zeroed once per context by the host
// reset) ----------- Control: u64 [kGrid] call counters, one per CTA, each advanced once by its CTA
// in every call with a CP4 request (of every runner of this extension on the context), so all CTAs
// of all four ranks hold the same count in a call (the context-wide epoch, never 0 in a call).
// Payload: two generations (epoch & 1), each Qi records [4 src][128 tokens][16] and candidate lists
// [16 requests][8 rows][4 src][16] of 16 B. A rank runs at most one call ahead of a peer (its FINAL
// consumes every peer's mailbox publish of the call), so a generation is rewritten only after every
// peer read it.
constexpr uint64_t kQiBytes = uint64_t(kWorld) * mailbox::kMtTokens * 16 * 16; // 128 KB
constexpr uint64_t kCandBytes = uint64_t(16) * kRows * kWorld * 16 * 16;       // 128 KB
constexpr uint64_t kGenBytes = kQiBytes + kCandBytes;
static_assert(2 * kGenBytes <= mailbox::kPxPayloadBytes && kGrid * 8 <= mailbox::kPxCtrlBytes,
              "exchanges fit region");
static_assert(kBatch <= 16, "one candidate-list block per request");

// CP4 needs the peer-exchange region (a context with peer mappings).
__device__ __forceinline__ bool px_on(const Params &p) { return p.tp_px_payload_bytes != 0; }
// Whether a request is scored CP4 in this call: a function of its own kv only (identical on the
// four ranks).
__device__ __forceinline__ bool request_cp4(const Params &p, int kv) {
  return px_on(p) && history_pages(kv) >= kCp4MinPages;
}
// Requests scored CP4 in this call (bit b).
__device__ __forceinline__ uint32_t request_mask(const Params &p, const int (&kv)[kBatch]) {
  uint32_t m = 0u;
  if (px_on(p))
#pragma unroll
    for (int b = 0; b < kBatch; ++b)
      m |= (history_pages(kv[b]) >= kCp4MinPages ? 1u : 0u) << b;
  return m;
}

__device__ __forceinline__ uint64_t *counter_word(const Params &p, int cta) {
  return reinterpret_cast<uint64_t *>(p.tp_unicast + p.tp_px_offset) + cta;
}
__device__ __forceinline__ uint64_t gen_offset(const Params &p, uint64_t epoch) {
  return p.tp_px_offset + p.tp_px_ctrl_bytes + (epoch & 1ull) * kGenBytes;
}
// Qi record m (dims 8 m .. 8 m + 7) of token tok, sent by rank src.
__device__ __forceinline__ uint64_t qi_offset(const Params &p, uint64_t epoch, int src, int tok,
                                              int m) {
  return gen_offset(p, epoch) +
         ((uint64_t(src) * mailbox::kMtTokens + uint64_t(tok)) * 16 + uint64_t(m)) * 16;
}
// Candidate i of the local top-15 of (request, row r, head = the destination rank) on rank src.
__device__ __forceinline__ uint64_t cand_offset(const Params &p, uint64_t epoch, int request, int r,
                                                int src, int i) {
  return gen_offset(p, epoch) + kQiBytes +
         (((uint64_t(request) * kRows + uint64_t(r)) * kWorld + uint64_t(src)) * 16 + uint64_t(i)) *
             16;
}

// LL records {payload, epoch}, the flag in the same 16 bytes as the data: one single-copy 128-bit
// store / load each (a .v4.u32 access may tear); a reader accepts a record only when its epoch
// equals this call's in full.
__device__ __forceinline__ void st_ll(void *a, uint64_t payload, uint64_t epoch) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(payload), "l"(epoch)
      : "memory");
}
__device__ __forceinline__ void ld_ll(const void *a, uint64_t &payload, uint64_t &epoch) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(payload), "=l"(epoch)
      : "l"(a)
      : "memory");
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS::cp4
