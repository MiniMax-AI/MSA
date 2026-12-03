#pragma once
// Call shape of the multi-request TP7 attention from the request table (no launch parameter carries
// N or B): token count N = 8 B and request count B, read by every CTA at kernel entry ahead of the
// grid wait (issue); each request's past and resident id and the block-table entries behind the K
// row addresses of the paged cache (slot(b) = block_tables[rid][b / 32] x 32 + b % 32), read on use
// (in a chained call also before its late grid wait: only the host writes the request and block
// tables, before the step that reads them). Every per-call count of the attention (item segments,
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

  // The table's N and B words as loaded, before the checks of finish (the issue / finish split, so
  // that a caller can issue the load, do work that needs neither word, and only then wait for it).
  struct Raw {
    int nt, nr;
  };
  __device__ __forceinline__ static Raw issue(const RequestTableTp7 *t) {
    // N and B (table words 0 and 1) in one 8-B L2 load when the table is 8-B aligned (each parity's
    // table of the host tensor words[2][132] starts 528 p bytes in), so that the grid's entry reads
    // of the table's first line take one request per warp instead of two; the same words as
    // table_n_tokens / table_n_requests (__ldcg)
    static_assert(offsetof(RequestTableTp7, n_tokens) == 0 &&
                      offsetof(RequestTableTp7, n_requests) == 4,
                  "N and B are the table's first two words");
    Raw r;
    if ((reinterpret_cast<uintptr_t>(t) & 7u) == 0u) {
      const int2 w = __ldcg(reinterpret_cast<const int2 *>(t));
      r.nt = w.x;
      r.nr = w.y;
    } else {
      r.nt = m3batch::table_n_tokens(t);
      r.nr = m3batch::table_n_requests(t);
    }
    return r;
  }
  // The checks of the loaded words (a table outside the instance's range traps) and the shape.
  __device__ __forceinline__ static ShapeTp7R finish(const RequestTableTp7 *t, const int32_t *bt,
                                                     int pitch, Raw r) {
    ShapeTp7R s{t, bt, pitch, r.nt, r.nr};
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

} // namespace tp7m
} // namespace m3ia
