#pragma once
// Batched reads of the predecessor MoE's all-gather packets for the non-lookahead NORM items
// (indexer_batch_norm.cuh): eight-lane groups as moe_input::hidden8_group (the group's lane 0 loads
// the page's header and shares it by shuffles), with moe_input's header-generation rule and its own
// loads and checks (moe_input::detail: single-copy-atomic 16-B relaxed loads; a record is accepted
// when its page header carries the call's epoch and the record carries the header's generation,
// else the stale header or record is loaded again), but every page's data and header loads issued
// before any of them is checked: one round trip for the kN pages instead of one per page
// (owner::hidden8_group_batch's form, with the lane's record of the page given per page).
#include "moe_packet_input.cuh"

namespace m3idxb {
namespace pkt {

static_assert(m3ia::moe_input::kHeaderGenerationReader, "the multi-request packet reader");

// All 32 lanes together. Lane l reads data record rec[q] (0 .. kPageRecords - 1) of page page[q]
// of token `token`; the eight lanes of a group (lanes 8 j .. 8 j + 7) name the same page[q] (the
// group's lane 0 loads its header). out[q] = the record's eight BF16 values.
template <int kN>
__device__ __forceinline__ void hidden8_rec_batch(const uint8_t *arena, uint32_t expected,
                                                  int token, const int (&page)[kN],
                                                  const int (&rec)[kN], uint4 (&out)[kN]) {
  namespace mi = m3ia::moe_input;
  namespace md = m3ia::moe_input::detail;
  static_assert(kN >= 1 && kN <= 32, "one pending bit per page");
  constexpr unsigned kFull = 0xffffffffu;
  const int lane = int(threadIdx.x & 31u), leader = lane & ~7;
  uint64_t lo[kN], hi[kN], hlo[kN], hhi[kN];
#pragma unroll
  for (int q = 0; q < kN; ++q) {
    hlo[q] = 0u;
    hhi[q] = 0u;
    md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], rec[q]), lo[q], hi[q]);
    if (lane == leader)
      md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], mi::kPageRecords), hlo[q],
                 hhi[q]);
  }
  uint32_t pending = kN == 32 ? 0xffffffffu : (1u << kN) - 1u;
  while (__any_sync(kFull, pending != 0u)) {
#pragma unroll
    for (int q = 0; q < kN; ++q) {
      const uint64_t gh = __shfl_sync(kFull, hhi[q], leader);
      const uint64_t gl = __shfl_sync(kFull, hlo[q], leader);
      if ((pending >> q) & 1u) {
        if (!md::header_is(gh, expected)) {
          if (lane == leader)
            md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], mi::kPageRecords),
                       hlo[q], hhi[q]);
        } else if (!md::record_is(hi[q], gl)) {
          md::ld_rec(arena + mi::packet_record_off(expected, token, page[q], rec[q]), lo[q], hi[q]);
        } else {
          pending &= ~(1u << q);
        }
      }
    }
  }
#pragma unroll
  for (int q = 0; q < kN; ++q) {
    const uint64_t gl = __shfl_sync(kFull, hlo[q], leader);
    out[q] = md::decode(lo[q], hi[q], gl, rec[q]);
  }
}

} // namespace pkt
} // namespace m3idxb
