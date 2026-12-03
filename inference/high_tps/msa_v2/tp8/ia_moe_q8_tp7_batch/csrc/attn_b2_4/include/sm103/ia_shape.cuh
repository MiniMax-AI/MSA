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

  // The shape from the request table's two shape words, already read by the caller
  // (shape_words_issue; the table is not written during the call): the table shape checked, a call
  // outside the instance's token range trapped.
  __device__ __forceinline__ static ShapeTp7R load_pre(const RequestTableTp7 *t, const int32_t *bt,
                                                       int pitch, int n_tokens, int n_requests) {
    ShapeTp7R s{t, bt, pitch, n_tokens, n_requests};
    m3batch::check_table_shape(s.n_tokens, s.n_requests);
    if (s.n_tokens < kNMin || s.n_tokens > kNMax)
      __trap();
    __builtin_assume(s.n_tokens >= kNMin);
    __builtin_assume(s.n_tokens <= kNMax);
    __builtin_assume(s.n_requests >= kNMin / 8);
    __builtin_assume(s.n_requests <= kNMax / 8);
    return s;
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

// The request table's two shape words as one 8-B read-only load pinned by a volatile asm, so that
// it is the entry's first load (its round trip overlaps the early NORM row loads issued after it);
// ShapeTp7R::load_pre forms the shape from them. ld.global.nc: the request table is not written
// during the call (the host rewrites it between calls, and a kernel's non-coherent cached lines do
// not outlive the kernel), so the SM's L1 serves its twelve warps' entry reads instead of every
// warp of the grid loading the same L2 line at once. The ABI's RequestTableTp7 has alignof 4
// (int32 words), so the 8-B vector load is used only when the table's address is 8-B aligned (the
// host's words[2][132] tensor: both parities); otherwise the two words are two 4-B read-only loads
// (the same values). The branch is uniform (every thread reads the same table pointer).
__device__ __forceinline__ void shape_words_issue(const RequestTableTp7 *t, int &n_tok,
                                                  int &n_req) {
  static_assert(offsetof(RequestTableTp7, n_requests) == offsetof(RequestTableTp7, n_tokens) + 4 &&
                    offsetof(RequestTableTp7, n_tokens) == 0,
                "the shape words are the table's first two words (one 8-B load)");
  if ((reinterpret_cast<unsigned long long>(&t->n_tokens) & 7ull) == 0ull) {
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];"
                 : "=r"(n_tok), "=r"(n_req)
                 : "l"(&t->n_tokens)
                 : "memory");
  } else {
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(n_tok) : "l"(&t->n_tokens) : "memory");
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(n_req) : "l"(&t->n_requests) : "memory");
  }
}

} // namespace tp7m
} // namespace m3ia
