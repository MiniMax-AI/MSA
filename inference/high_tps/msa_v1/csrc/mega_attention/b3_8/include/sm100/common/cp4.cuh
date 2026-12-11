/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// CP4, the context-parallel indexer mode, exchanges through this extension's peer-exchange region
// (params.cuh: Params.tp_px_* and tp_peer): the QI rows of a CP4 request, all-gathered from the
// four ranks' QI finishers, and the local top-15 candidate lists of a CP4 row, sent to the owner of
// their index head. Both are epoch-tagged 16-byte LL records {8 payload bytes, the 64-bit
// context-wide call counter}: one single-access .b128 store (st.relaxed.sys), one single-access
// .b128 load (ld.relaxed.sys), the epoch compared in full. Each slot is written once per call, two
// generations (epoch & 1) deep, so a rank may run one call ahead of a peer. The call counters live
// in the region's control area (one u64 per CTA index; zeroed once per context by the host reset,
// tp4_multi_request_layout.hpp reset()): every call of this extension advances every word once, so
// the four ranks' CTAs agree on the value whatever the request count.
#pragma once

#include "sync.cuh"

namespace mega_attention_b3_8::MEGA_ATTENTION_NS::cp4 {

constexpr int kGens = 2;
constexpr int kMaxRequests = 8;
constexpr int kMaxRows = kMaxRequests * kRows; // 64
constexpr int kListSlots = 16; // candidate slots per (row, source rank): 15 used, one invalid
constexpr int kQiRecsPerHead = kRows * (kHeadDim / 8); // 128 records of 8 E4M3 dims
// Payload offsets (inside the region's payload, the same on every rank).
constexpr uint64_t kQiRecs = 0; // [gen][request][head][row][m] records
constexpr uint64_t kQiRecBytes = uint64_t(kGens) * kMaxRequests * kWorld * kQiRecsPerHead * 16;
constexpr uint64_t kCandRecs = kQiRecs + kQiRecBytes; // [gen][row][source rank][slot] records
constexpr uint64_t kCandRecBytes = uint64_t(kGens) * kMaxRows * kWorld * kListSlots * 16;
static_assert(kCandRecs + kCandRecBytes <= mailbox::kPxQiPartOffset,
              "the CP4 records fit the peer-exchange region's payload below the QI partials "
              "(Params.qi_part) and the activation image (Params.xq_image)");
static_assert(uint64_t(kGrid) * 8 <= mailbox::kPxCtrlBytes,
              "the call counters fit the peer-exchange region's control area");
static_assert(kBatch <= kMaxRequests, "every request has its QI slots");

// Whether this call's context has peer mappings and the peer-exchange region (uniform over the call
// and the ranks).
__device__ __forceinline__ bool available(const Params &p) { return p.tp_px_payload_bytes != 0; }
// This CTA index's call counter (control area of the own rank).
__device__ __forceinline__ uint64_t *epoch_word(const Params &p, int cta) {
  return reinterpret_cast<uint64_t *>(p.tp_unicast + p.tp_px_offset) + cta;
}
__device__ __forceinline__ uint8_t *payload(const Params &p, int rank) {
  return p.tp_peer[rank] + p.tp_px_offset + p.tp_px_ctrl_bytes;
}
__device__ __forceinline__ const uint8_t *own_payload(const Params &p) {
  return p.tp_unicast + p.tp_px_offset + p.tp_px_ctrl_bytes;
}
__device__ __forceinline__ uint64_t qi_offset(uint64_t epoch, int request, int head, int rec) {
  return kQiRecs +
         ((((epoch & 1ull) * kMaxRequests + uint64_t(request)) * kWorld + uint64_t(head)) *
              kQiRecsPerHead +
          uint64_t(rec)) *
             16;
}
__device__ __forceinline__ uint64_t cand_offset(uint64_t epoch, int row, int src, int slot) {
  return kCandRecs +
         ((((epoch & 1ull) * kMaxRows + uint64_t(row)) * kWorld + uint64_t(src)) * kListSlots +
          uint64_t(slot)) *
             16;
}
// One LL record: 8 payload bytes and the call counter, one single-copy-atomic 128-bit store / load
// at system scope.
__device__ __forceinline__ void st_ll(void *a, uint64_t payload, uint64_t epoch) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(payload), "l"(epoch)
      : "memory");
}
__device__ __forceinline__ uint64_t ld_ll(const void *a, uint64_t &epoch) {
  uint64_t lo, hi;
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
  epoch = hi;
  return lo;
}

// A poll of one LL record with two single-access loads in flight, kPollStaggerNs apart, re-issued
// alternately: a record that lands between two loads of one wave is seen by the next load of either
// wave, on average about a quarter of a round trip earlier than with one load at a time (the CP4
// waits on the critical path: the four-head QI tile, the merge's lists). The first load whose epoch
// equals `epoch` is taken (each accepted value is one complete .b128 record of this call; the other
// wave's load then completes unread). Warp-uniform: every lane iterates until the whole warp has
// its record. check(e): the caller's deadline check with the observed epoch.
constexpr unsigned kPollStaggerNs = 192;
template <typename Check>
__device__ __forceinline__ uint64_t ld_ll_wait2(const void *a, uint64_t epoch, Check &&check) {
  uint64_t ea, eb;
  uint64_t va = ld_ll(a, ea);
  __nanosleep(kPollStaggerNs);
  uint64_t vb = ld_ll(a, eb);
  uint64_t v = va, e = ea;
  for (;;) {
    if (!__any_sync(0xffffffffu, e != epoch))
      break;
    check(e);
    if (e != epoch)
      va = ld_ll(a, ea);
    if (e != epoch) {
      v = vb;
      e = eb;
    }
    if (!__any_sync(0xffffffffu, e != epoch))
      break;
    check(e);
    if (e != epoch)
      vb = ld_ll(a, eb);
    if (e != epoch) {
      v = va;
      e = ea;
    }
  }
  return v;
}

__device__ __forceinline__ uint32_t request_mask(const Params &p, const int (&kv)[kBatch]) {
  uint32_t mask = 0u;
  if (available(p)) {
#pragma unroll 1
    for (int b = 0; b < kBatch; ++b)
      mask |= history_pages(kv[b]) >= kCp4MinPages ? 1u << b : 0u;
  }
  return mask;
}

} // namespace mega_attention_b3_8::MEGA_ATTENTION_NS::cp4
