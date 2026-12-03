/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// CP4, the context-parallel indexer mode (config.cuh): the layout of this extension's peer-exchange region (the call
// counters, the QI all-gather records and the forwarded page scores) and the epoch-tagged LL records that carry them.
#pragma once

#include "sync.cuh"

namespace mega_attention_b9_12::MEGA_ATTENTION_NS::cp4 {

// ---- the peer-exchange region (tp4_multi_request_layout.hpp; zeroed once per context by the host reset) ------------
// Control: one u64 call counter per CTA index (CTA c advances its own once per call that holds a CP4 request, of every
// runner and request count on the context: a function of the call's kv and the context, the same on every CTA and rank,
// so the value is the same on every CTA and rank of a call: the exchange's context-wide epoch). Payload: two generations
// (epoch parity; a rank runs at most one call ahead of a peer: each call's FINAL consumes every rank's mailbox publish,
// which follows every peer-exchange read of that rank's call) at offsets independent of the request count, of the QI
// all-gather records [request][head][row][16 chunks] and of the forwarded page scores of the receiving rank's own index
// head [request][row pair][page] (a row's records contiguous: its owner TOPK reads 4 lines per warp load). Every record is
// one 16 B LL record {8 payload bytes, the 64-bit epoch} written once per call by one single-access .b128 store and read
// by single-access .b128 loads, accepted only when its epoch equals this call's.
constexpr int kMaxReq = 12;  // the request counts of this extension
static_assert(kBatch <= kMaxReq, "the exchange layout covers every request");
constexpr uint64_t kQiGenBytes = uint64_t(kMaxReq) * kWorld * 8 * 16 * 16;  // [request][head][row][chunk]
constexpr uint64_t kScGenBytes = uint64_t(kMaxReq) * 4 * kMaxPages * 16;     // [request][row pair][page]
constexpr size_t kScPageStride = 16;                      // bytes between a row pair's records of consecutive pages
constexpr size_t kScPairStride = size_t(kMaxPages) * 16;  // bytes between the row pairs of one request
constexpr uint64_t kBytes = 2 * (kQiGenBytes + kScGenBytes);
static_assert(kBytes <= mailbox::kPxPayloadBytes && kGrid * 8 <= int(mailbox::kPxCtrlBytes), "the exchange fits the region");
// Whether this call's context has the peer-exchange region (and the peer mappings).
__device__ __forceinline__ bool available(const Params &p) {
  return p.tp_px_payload_bytes >= kBytes && p.tp_px_ctrl_bytes >= uint64_t(kGrid) * 8;
}
// This call's rank argument of score_work_cp4 / cp4_request: the rank on a context with the region, else -1 (every
// request head-sharded).
__device__ __forceinline__ int prank(const Params &p) { return available(p) ? p.tp_rank : -1; }
__device__ __forceinline__ uint64_t *call_word(const Params &p, int cta) {
  return reinterpret_cast<uint64_t *>(p.tp_unicast + p.tp_px_offset) + cta;
}
__device__ __forceinline__ uint8_t *payload(const Params &p, int rank) {
  return p.tp_peer[rank] + p.tp_px_offset + p.tp_px_ctrl_bytes;
}
// Rank `rank`'s record of chunk m (dims 8 m .. 8 m + 7) of row r of request b's QI of index head `head`.
__device__ __forceinline__ uint8_t *qi_rec(const Params &p, int rank, uint64_t epoch, int b, int head, int r, int m) {
  return payload(p, rank) + (epoch & 1ull) * kQiGenBytes + ((size_t(b * kWorld + head) * 8 + r) * 16 + m) * 16;
}
// Rank `rank`'s record of the scores of rows 2 q, 2 q + 1 of request b's page `page` for index head `rank`.
__device__ __forceinline__ uint8_t *sc_rec(const Params &p, int rank, uint64_t epoch, int b, int page, int q) {
  return payload(p, rank) + 2 * kQiGenBytes + (epoch & 1ull) * kScGenBytes + size_t(b) * 4 * kMaxPages * 16 +
         size_t(q) * kScPairStride + size_t(page) * kScPageStride;
}
// LL records {two payload words, epoch}, the flag in the same 16 bytes as the data: one single-copy 128-bit store / load
// each (a .v4.u32 access may tear); a reader accepts a record only when its epoch equals this call's in full.
__device__ __forceinline__ void st_ll(void *a, uint32_t w0, uint32_t w1, uint64_t epoch) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}"
               ::"l"(a), "l"(lo), "l"(epoch)
               : "memory");
}
__device__ __forceinline__ void ld_ll(const void *a, uint64_t &payload, uint64_t &epoch) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
               : "=l"(payload), "=l"(epoch)
               : "l"(a)
               : "memory");
}
// One LL record's payload word `half` (a row's forwarded score) and its 64-bit epoch: one single-access .b128 load.
__device__ __forceinline__ void ld_ll_half(const void *a, int half, uint32_t &word, uint64_t &epoch) {
  asm volatile("{\n\t.reg .b128 r;\n\t.reg .b64 lo;\n\t.reg .b32 w0, w1;\n\t.reg .pred p;\n\t"
               "ld.relaxed.sys.global.b128 r, [%3];\n\tmov.b128 {lo, %1}, r;\n\tmov.b64 {w0, w1}, lo;\n\t"
               "setp.ne.s32 p, %2, 0;\n\tselp.b32 %0, w1, w0, p;\n\t}"
               : "=r"(word), "=l"(epoch)
               : "r"(half), "l"(a)
               : "memory");
}

}  // namespace mega_attention_b9_12::MEGA_ATTENTION_NS::cp4
