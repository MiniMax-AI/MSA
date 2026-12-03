#pragma once
// Reader of the previous layer's MoE output: its all-gather packets (the hidden rows) and its
// NORM stamps (the residual rows). The readers are the attention NORM of ranks 1..7 and, on
// rank0, the index kernel's residual half rows and its NORM.
//
// Packets (moe_m3_abi.h, arena::moe_inbox2_off). The MoE OWNER of rank o publishes, for token t
// and page p of its 896-row slice (14 pages of 64 rows), kMoeAgPacketRecPerPage = 9 records of
// 16 B into every rank's MoE arena at moe_inbox2_off(epoch, o, t, 9 p + r), bank epoch & 1:
//   data r = 0..7  rows 64 p + 8 r .. + 7 as eight bf16 (words 0..3); bit 31 of word 3 carries the
//                  page's generation, the bf16 sign bit it displaces is bit r of header word 0;
//   header r = 8   word 0: the eight displaced sign bits, word 1 bit 0: the generation, word 2: 0,
//                  word 3: the epoch.
// Generation (writer): the complement of the generation in the header of the writer's own copy of
// the page (its own rank's arena), i.e. of the bank's previous use for this token. Every use writes
// the eight ranks' copies with the same value, so the writer's copy stands for all of them.
// Read rule: a data record of the call of epoch e is valid when the page header carries e and the
// record carries the header's generation. It holds for every sequence of token counts:
//   - the header's epoch is exact, so an old header (a token absent from the calls in between keeps
//     it) never passes;
//   - the header of e names the generation of e's write, the complement of the previous write's,
//     however many calls skipped the token; a record of the previous write therefore fails, and an
//     older record cannot be returned because the previous write was read on this rank by its own
//     call, which precedes this call in stream order;
//   - within a call every rank reads the same request-table words, so a reader waits only for the
//     tokens below N that the call's OWNERs publish.
// The generation is not a function of the epoch: with token counts that shrink and grow, a rule
// such as ((e + 1) >> 1) & 1 accepts a bank's old records or never accepts the new ones.
// Preconditions: the slab is zeroed once at plan time on all eight ranks alike (generation 0,
// epoch 0), and only the MoE OWNER writes the packet region afterwards (any other writer of the
// region must keep its headers and generation bits).
//
// The single-request stack (ia_moe_q8_tp7) ships a header of the same name with another packet
// format. Every consumer translation unit of this module checks kHeaderGenerationReader, which only
// this file defines, so an include path that resolves the other file does not compile.
#include "moe_m3_abi.h"

namespace m3ia {
namespace moe_input {

constexpr bool kHeaderGenerationReader = true;

constexpr int kPageRecords = m3moe::kMoeAgRecPerPage;         // 8 data records of a page
constexpr int kPacketRecords = m3moe::kMoeAgPacketRecPerPage; // + 1 header
constexpr int kPageRows = m3moe::kDownRowsPerPage;            // 64
constexpr int kOwnerPages = m3moe::kDownPagesPerSlice;        // 14 pages of an owner slice
constexpr int kRowPages = m3moe::kWorld * kOwnerPages;        // 112 pages of a hidden row
constexpr int kRowRecords = kRowPages * kPageRecords;         // 896 data records of a row
static_assert(kPageRecords == 8 && kPacketRecords == 9 && kPageRows == 8 * kPageRecords &&
                  kOwnerPages * kPageRows == m3moe::kOwnerRows && kRowRecords * 8 == m3moe::kH &&
                  m3moe::kMoeAgRecPerTok == kOwnerPages * kPacketRecords,
              "the MoE all-gather packet layout: 8 owners x 14 pages x (8 data records + header)");

// Page (owner o, slice page p) of a row is page o * 14 + p; column c lies in page c / 64, record
// (c % 64) / 8.
__host__ __device__ constexpr int page_of_column(int column) { return column / kPageRows; }
__host__ __device__ constexpr int record_of_column(int column) {
  return (column % kPageRows) / kPageRecords;
}
__host__ __device__ constexpr size_t packet_record_off(uint32_t epoch, int token, int page,
                                                       int rec) {
  return m3moe::arena::moe_inbox2_off(epoch, page / kOwnerPages, token,
                                      (page % kOwnerPages) * kPacketRecords + rec);
}
static_assert(page_of_column(m3moe::kOwnerRows) == kOwnerPages &&
                  record_of_column(kPageRows - 1) == kPageRecords - 1 &&
                  packet_record_off(0u, 0, 1, 0) - packet_record_off(0u, 0, 0, 0) ==
                      size_t(kPacketRecords) * m3moe::kRecBytes &&
                  packet_record_off(0u, 0, kOwnerPages, 0) ==
                      m3moe::arena::moe_inbox2_off(0u, 1, 0, 0),
              "packet addressing");

#ifdef __CUDACC__
// The reader's own loads, so that its memory semantics are fixed with this file.
namespace detail {
__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *a) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(a) : "memory");
  return v;
}
// A 16-B record in one single-copy-atomic load (the writers store records with
// st.relaxed.sys.global.b128).
__device__ __forceinline__ void ld_rec(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
}
__device__ __forceinline__ bool header_is(uint64_t header_hi, uint32_t expected) {
  return uint32_t(header_hi >> 32) == expected;
}
__device__ __forceinline__ bool record_is(uint64_t hi, uint64_t header_lo) {
  return uint32_t(hi >> 63) == (uint32_t(header_lo >> 32) & 1u);
}
// The eight bf16 of data record rec, the displaced sign bit restored from the header.
__device__ __forceinline__ uint4 decode(uint64_t lo, uint64_t hi, uint64_t header_lo, int rec) {
  const uint32_t last =
      (uint32_t(hi >> 32) & 0x7fffffffu) | (((uint32_t(header_lo) >> rec) & 1u) << 31);
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), last);
}
} // namespace detail

// The MoE arena's epoch word of this CTA: the epoch whose packets and stamps the call reads.
__device__ __forceinline__ uint32_t epoch(const uint8_t *arena, int cta) {
  return detail::ld_relaxed_gpu(
      reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
}

// The residual row of token `token`: the MoE NORM stamps it with its epoch once the row's store
// is complete; the acquire and the proxy fence order the caller's later reads of the row (generic
// or bulk copies) behind the stamp.
__device__ __forceinline__ void wait_residual(const uint8_t *arena, int token, uint32_t expected) {
  const uint32_t *stamp = reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kStamps) +
                          m3moe::norm_token_stamp(token);
  while (static_cast<int32_t>(detail::ld_relaxed_gpu(stamp) - expected) < 0)
    __nanosleep(32);
  asm volatile("fence.acquire.gpu;" ::: "memory");
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Eight hidden values (columns column .. column + 7, column a multiple of 8) of token `token` for
// the call of epoch `expected`; one thread, its own header load.
__device__ __forceinline__ uint4 hidden8(const uint8_t *arena, uint32_t expected, int token,
                                         int column) {
  const int page = page_of_column(column), rec = record_of_column(column);
  const uint8_t *data = arena + packet_record_off(expected, token, page, rec);
  const uint8_t *header = arena + packet_record_off(expected, token, page, kPageRecords);
  uint64_t lo, hi, hlo, hhi;
  detail::ld_rec(data, lo, hi);
  detail::ld_rec(header, hlo, hhi);
  for (;;) {
    if (!detail::header_is(hhi, expected))
      detail::ld_rec(header, hlo, hhi);
    else if (!detail::record_is(hi, hlo))
      detail::ld_rec(data, lo, hi);
    else
      break;
  }
  return detail::decode(lo, hi, hlo, rec);
}

// Eight-lane group form: the 8 lanes 8 g .. 8 g + 7 of a warp read the 8 data records of one page
// (lane l: record l % 8) and share one header load. All 32 lanes of the warp call it together (1-D
// blocks); the lanes of a group pass the same token, page and active flag; an inactive group
// takes part in the warp's shuffles only and its result is undefined.
__device__ __forceinline__ uint4 hidden8_group(const uint8_t *arena, uint32_t expected, int token,
                                               int page, bool active) {
  const int lane = int(threadIdx.x & 31u), rec = lane & 7, leader = lane & ~7;
  const uint8_t *data = arena + packet_record_off(expected, token, page, rec);
  const uint8_t *header = arena + packet_record_off(expected, token, page, kPageRecords);
  uint64_t lo = 0u, hi = 0u, hlo = 0u, hhi = 0u;
  bool pending = active;
  if (active) {
    detail::ld_rec(data, lo, hi);
    if (rec == 0)
      detail::ld_rec(header, hlo, hhi);
  }
  while (__any_sync(0xffffffffu, pending)) {
    const uint64_t gh = __shfl_sync(0xffffffffu, hhi, leader);
    const uint64_t gl = __shfl_sync(0xffffffffu, hlo, leader);
    if (pending) {
      if (!detail::header_is(gh, expected)) {
        if (rec == 0)
          detail::ld_rec(header, hlo, hhi);
      } else if (!detail::record_is(hi, gl)) {
        detail::ld_rec(data, lo, hi);
      } else {
        pending = false;
      }
    }
  }
  const uint64_t gl = __shfl_sync(0xffffffffu, hlo, leader);
  return detail::decode(lo, hi, gl, rec);
}

// The whole hidden row of token `token` into row[0 .. 2 kH) (bf16, 16-B aligned; shared or
// global), read by threads 0 .. kThreads - 1 (whole warps, tid & 31 = the lane) that all call it.
// Every thread issues its records' loads before it polls. The caller orders its later reads of
// the row behind its own barrier.
template <int kThreads>
__device__ __forceinline__ void norm_row(const uint8_t *arena, uint32_t expected, int token,
                                         uint8_t *row, int tid) {
  static_assert(kThreads % 32 == 0 && kThreads > 0, "whole warps");
  constexpr int kPer = (kRowRecords + kThreads - 1) / kThreads;
  static_assert(kPer <= 8 && kRowRecords % 8 == 0, "eight-record groups, a bounded batch");
  const int rec = tid & 7, leader = (tid & 31) & ~7;
  const uint8_t *data[kPer];
  const uint8_t *header[kPer];
  uint64_t lo[kPer], hi[kPer], hlo[kPer], hhi[kPer];
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kThreads;
    const int page = (i < kRowRecords ? i : 0) / kPageRecords;
    data[j] = arena + packet_record_off(expected, token, page, rec);
    header[j] = arena + packet_record_off(expected, token, page, kPageRecords);
    lo[j] = hi[j] = hlo[j] = hhi[j] = 0u;
    if (i < kRowRecords) {
      pending |= 1u << j;
      detail::ld_rec(data[j], lo[j], hi[j]);
      if (rec == 0)
        detail::ld_rec(header[j], hlo[j], hhi[j]);
    }
  }
  const uint32_t valid = pending;
  while (__any_sync(0xffffffffu, pending != 0u)) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const uint64_t gh = __shfl_sync(0xffffffffu, hhi[j], leader);
      const uint64_t gl = __shfl_sync(0xffffffffu, hlo[j], leader);
      if ((pending >> j) & 1u) {
        if (!detail::header_is(gh, expected)) {
          if (rec == 0)
            detail::ld_rec(header[j], hlo[j], hhi[j]);
        } else if (!detail::record_is(hi[j], gl)) {
          detail::ld_rec(data[j], lo[j], hi[j]);
        } else {
          pending &= ~(1u << j);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const uint64_t gl = __shfl_sync(0xffffffffu, hlo[j], leader);
    if ((valid >> j) & 1u)
      *reinterpret_cast<uint4 *>(row + size_t(tid + j * kThreads) * 16) =
          detail::decode(lo[j], hi[j], gl, rec);
  }
}
#endif

} // namespace moe_input
} // namespace m3ia
