/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// CP4, the context-parallel indexer mode (calls whose history pages reach kCp4MinPages,
// config.cuh): rank r scores the pages p = r mod 4 of every request for all four index heads; the
// outputs are identical to the head-sharded path. The ranks exchange QI rows and page scores
// through this extension's peer-exchange region of the TP4 workspace (tp4_multi_request_layout.hpp;
// zeroed once per context by the host reset; shared by the one- and two-request instances), stored
// into the peers' copies through their mappings (Params::tp_peer).
// Control area: one u64 call counter per CTA. Every CP4 call increments its CTA's word once
// (head-sharded calls never touch the region) and the mode decision is the same on the four ranks,
// so all CTAs of all ranks agree on the call's epoch e >= 1. Payload: epoch-tagged LL records of 16
// bytes {8 payload bytes, e (u64)}, each one 128-bit store into the reader's copy, polled there
// with one 128-bit load until the full 64-bit epoch equals e. Two generations (e & 1) per record
// kind suffice: a rank cannot finish CP4 call e + 1 before every rank has started it (its SCORE
// polls their QI), so a peer is at most one call ahead and writes the other generation. A slot is
// written at most once per call and polled only in calls that write it.
#pragma once

#include "sync.cuh"

namespace mega_attention_b1_2::MEGA_ATTENTION_NS::cp4 {

// QI all-gather: [2 gen][4 source ranks = index heads][kTokens rows][16 records of 8 dims].
constexpr uint64_t kQi = 0;
constexpr uint64_t kQiGen = uint64_t(kWorld) * kTokens * (kHeadDim / 8) * 16;
// The local top-15 list region, [2 gen][kTokens rows][4 source ranks][16 slots]: one request's CP4
// calls write no lists (every page score goes to the head's owner). The region keeps the page
// scores above the two-request instance's QI all-gather (both generations; that instance shares
// this exchange region and its call counters), which a peer one call ahead in that instance may
// write while this rank's owner still polls this call's page scores.
constexpr uint64_t kList = 2 * kQiGen;
constexpr uint64_t kListSlots = 16;
constexpr uint64_t kListGen = uint64_t(kTokens) * kWorld * kListSlots * 16;
// Page scores: [2 gen][4 source ranks][kTokens rows][kScorePairs] records of {FP32 score of the
// source's local page 2 m, of its local page 2 m + 1} for the reader's index head, written by the
// source's SCORE CTAs.
constexpr uint64_t kScorePairs = 1024; // local pages of a source <= ceil(8191 / 4) = 2048
constexpr uint64_t kScores = kList + 2 * kListGen;
constexpr uint64_t kScoresGen = uint64_t(kWorld) * kTokens * kScorePairs * 16;
static_assert(kScores >= 2 * uint64_t(kWorld) * (2 * kRows) * (kHeadDim / 8) * 16,
              "the page scores lie above the two-request instance's QI all-gather");
static_assert(kScores + 2 * kScoresGen <= mailbox::kPxPayloadBytes,
              "the CP4 records fit the peer-exchange payload");
static_assert(uint64_t(kGrid) * 8 <= mailbox::kPxCtrlBytes,
              "the CP4 call counters fit the peer-exchange control area");

// Whether this context has the peer-exchange region and the peer mappings (uniform over the call
// and the ranks).
__device__ __forceinline__ bool available(const Params &p) { return p.tp_px_payload_bytes != 0; }
__device__ __forceinline__ uint64_t *call_word(const Params &p, int cta) {
  return reinterpret_cast<uint64_t *>(p.tp_unicast + p.tp_px_offset) + cta;
}
// Rank r's peer-exchange payload (own rank: the local unicast address).
__device__ __forceinline__ uint8_t *payload(const Params &p, int rank) {
  return p.tp_peer[rank] + p.tp_px_offset + p.tp_px_ctrl_bytes;
}

// One record {w0, w1, e}: a single 128-bit store / load (single-copy atomic: payload and epoch
// together).
__device__ __forceinline__ void st_ll(void *a, uint32_t w0, uint32_t w1, uint64_t e) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(e)
      : "memory");
}
__device__ __forceinline__ uint4 ld_ll(const void *a) {
  uint64_t lo, hi;
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
}
// A relaxed system-scope load whose value is not used: brings a (peer) exchange-region page's
// translation in early.
__device__ __forceinline__ void touch(const void *a) {
  asm volatile("{\n\t.reg .b64 t;\n\tld.relaxed.sys.global.b64 t, [%0];\n\t}" ::"l"(a) : "memory");
}
// The full 64-bit epoch of a record equals e.
__device__ __forceinline__ bool ll_ok(const uint4 &r, uint64_t e) {
  return r.z == uint32_t(e) && r.w == uint32_t(e >> 32);
}

} // namespace mega_attention_b1_2::MEGA_ATTENTION_NS::cp4
