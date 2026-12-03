#pragma once
// Call shape of the multi-request TP7 attention, read from the request table at kernel entry by
// every CTA (no launch parameter carries N or B): token count N = 8 B, request count B, each
// request's past and resident id, and the K row addresses of the paged cache (slot(b) =
// block_tables[rid][b / 32] x 32 + b % 32). Every per-call count of the attention (item segments,
// ticket increments, arrivals, token groups) is a function of N through ia_tp7m_policy.h, so the 8
// ranks and all CTAs agree without communicating.
#include "ia_m3_abi.h"
#include "ia_tp7m_policy.h"
#include "request_table.h"

namespace m3ia {
namespace tp7m {

using m3batch::RequestTableTp7;
constexpr int kCacheRowBytes = 256; // one E4M3 K row (V = K[64:256])
constexpr int kBlockRows = 16;

// kNMin_ / kNMax_: the instance's token range (ia_tp7m_policy.h); a call outside it traps before
// any work, inside it the compiler may fold the policy functions of N.
template <int kNMin_ = tp7m_policy::kNMin, int kNMax_ = tp7m_policy::kNMax> struct ShapeTp7R {
  static constexpr int kNMin = kNMin_, kNMax = kNMax_;
  static_assert(kNMin % 8 == 0 && kNMax % 8 == 0 && 16 <= kNMin && kNMin <= kNMax && kNMax <= 512,
                "token range");
  const RequestTableTp7 *table;
  const int32_t *block_tables;
  int table_pitch;
  int n_tokens, n_requests;

  // The table's two shape words in flight (issue), their values and checks later (finish_values,
  // check), read through the non-coherent path (ld.global.nc): every warp of every CTA reads these
  // two words at the entry; the L2-only loads of the table accessors (__ldcg) would send 12 x 148
  // requests per word to one L2 sector, while the SM's L1 merges its warps' loads of the line. The
  // table is read-only for the kernel's lifetime (the host writes it before the step, no kernel
  // writes it: request_table.h), as ld.global.nc requires.
  struct Pre {
    int n_tokens, n_requests;
  };
  __device__ __forceinline__ static Pre issue(const RequestTableTp7 *t) {
    return Pre{__ldg(&t->n_tokens), __ldg(&t->n_requests)};
  }
  // The values (finish_values) and their checks (check) in two steps, so that a caller can issue
  // loads that do not depend on the shape between them: a trap is a branch on the table's words, so
  // every load after it waits for the table's round trip.
  __device__ __forceinline__ static ShapeTp7R finish_values(const Pre &p, const RequestTableTp7 *t,
                                                            const int32_t *bt, int pitch) {
    return ShapeTp7R{t, bt, pitch, p.n_tokens, p.n_requests};
  }
  __device__ __forceinline__ void check() const {
    m3batch::check_table_shape(n_tokens, n_requests);
    if (n_tokens < kNMin || n_tokens > kNMax)
      __trap();
    __builtin_assume(n_tokens >= kNMin);
    __builtin_assume(n_tokens <= kNMax);
    __builtin_assume(n_requests >= kNMin / 8);
    __builtin_assume(n_requests <= kNMax / 8);
  }
  __device__ __forceinline__ int past(int b) const { return m3batch::table_past(table, b); }
  __device__ __forceinline__ int req_id(int b) const { return m3batch::table_req_id(table, b); }
  // Physical block slot of logical block blk of request b.
  __device__ __forceinline__ int64_t slot(int b, int blk) const {
    return int64_t(m3batch::table_page(block_tables, table_pitch, req_id(b), blk)) *
               m3batch::kPageBlocks +
           (blk % m3batch::kPageBlocks);
  }
  // The row of position pos of request b (pos < past + 8: the step's own rows are written here by
  // QKFIN).
  __device__ __forceinline__ uint8_t *k_row(uint8_t *pool, int b, int pos) const {
    return pool + (size_t(slot(b, pos / kBlockRows)) * kBlockRows + size_t(pos % kBlockRows)) *
                      kCacheRowBytes;
  }
  // Policy values of the call (ia_tp7m_policy.h).
  __device__ __forceinline__ int item_segments() const {
    return tp7m_policy::item_segments(n_tokens);
  }
};

using ShapeTp7 = ShapeTp7R<>;

} // namespace tp7m
} // namespace m3ia
