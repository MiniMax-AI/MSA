#pragma once
// Request-count segments of the multi-request layer kernels. Every layer kernel (attention, index,
// MoE) has one instance per segment: the instance of segment s serves the calls whose request
// count B lies in [b_min, b_max] of s, with that range as a compile-time fact (the kernels may fold
// their tests of N against the layer's structural thresholds and specialize per segment). The
// segments partition B = 2 .. kMaxB, so every request count's counter set and use-count words
// have exactly one writer among the instances; the instances of all segments share the slab, the
// arena layout and the packed weight pages of a plan.
//
// An instance learns its segment from "segment.h". The module's csrc/ holds one op root per
// responsibility: common/ (host API, shared ABI headers, shared units), the kernel roots
// moe/, attn/, idx/ (each kernel's sources, built with the range of every B: common's
// segment.h), and one root per kernel and segment, <kernel>_b<min>_<max>/ (the segment's own
// copy of the kernel's sources and the segment's segment.h). A segment's extension lists its
// roots before common/ on the include path, so a translation unit or a private header that
// includes "segment.h" gets its segment's; a shared header never includes it.
#include "batch_layout.h"

namespace m3batch {
namespace seg {

struct Segment {
  int b_min, b_max; // request counts of the calls the segment's instances serve
};
constexpr Segment kSegments[] = {{2, 4}, {5, 8}, {9, 16}, {17, 32}, {33, kMaxB}};
constexpr int kSegmentCount = int(sizeof(kSegments) / sizeof(kSegments[0]));

__host__ __device__ constexpr bool segments_partition() {
  int next = 2;
  for (int i = 0; i < kSegmentCount; ++i) {
    if (kSegments[i].b_min != next || kSegments[i].b_max < kSegments[i].b_min)
      return false;
    next = kSegments[i].b_max + 1;
  }
  return next == kMaxB + 1;
}
static_assert(segments_partition(), "the segments partition B = 2 .. kMaxB in order");

// The segment of request count b (-1: none, B = 1 is the single-request stack's).
__host__ __device__ constexpr int segment_of(int b) {
  for (int i = 0; i < kSegmentCount; ++i)
    if (kSegments[i].b_min <= b && b <= kSegments[i].b_max)
      return i;
  return -1;
}
static_assert(segment_of(1) == -1 && segment_of(2) == 0 && segment_of(4) == 0 &&
                  segment_of(5) == 1 && segment_of(8) == 1 && segment_of(9) == 2 &&
                  segment_of(16) == 2 && segment_of(17) == 3 && segment_of(32) == 3 &&
                  segment_of(33) == 4 && segment_of(64) == 4 && segment_of(65) == -1,
              "segment boundaries");

// The request-count range [kBMin, kBMax] of an instance (N = 8 B).
template <int kBMin_, int kBMax_> struct Range {
  static constexpr int kBMin = kBMin_, kBMax = kBMax_;
  static constexpr int kNMin = kTokensPerRequest * kBMin, kNMax = kTokensPerRequest * kBMax;
  // Narrower than every request count of the layout: the range is a fact of every call.
  static constexpr bool kBounded = kBMin > 1 || kBMax < kMaxB;
  static_assert(1 <= kBMin && kBMin <= kBMax && kBMax <= kMaxB, "a range of the layout");
#ifdef __CUDACC__
  // A call outside the instance's range stops before any of its work (a wrong instance cannot run
  // on the call's records).
  __device__ __forceinline__ static void check_call(int n_tokens, int n_requests) {
    if constexpr (kBounded) {
      if (n_requests < kBMin || n_requests > kBMax || n_tokens != kTokensPerRequest * n_requests)
        __trap();
    }
  }
  // N and B of a call that passed check_call, with the range as an assumption for the compiler.
  __device__ __forceinline__ static int n(int n_tokens) {
    if constexpr (kBounded) {
      __builtin_assume(n_tokens >= kNMin);
      __builtin_assume(n_tokens <= kNMax);
    }
    return n_tokens;
  }
  __device__ __forceinline__ static int b(int n_requests) {
    if constexpr (kBounded) {
      __builtin_assume(n_requests >= kBMin);
      __builtin_assume(n_requests <= kBMax);
    }
    return n_requests;
  }
#endif
};
// The range of segment s.
template <int s> using SegmentRange = Range<kSegments[s].b_min, kSegments[s].b_max>;
// The range of the whole-range instances of the kernel roots moe, attn, idx: every request count
// of the layout.
using FullRange = Range<1, kMaxB>;

} // namespace seg
} // namespace m3batch
