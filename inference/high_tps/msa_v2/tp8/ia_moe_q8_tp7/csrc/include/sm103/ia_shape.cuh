#pragma once
// The batch shape of a layer call: the token count N (eight rows of one request) and the request
// count B. Every role range, task count and counter target of the layer kernels is a pure function
// of the shape. ShapeC<N> is the compile-time shape: its members are constants, so the role ranges
// fold at compile time.
#include "ia_m3_abi.h"

namespace m3ia {

template <int kN_> struct ShapeC {
  static constexpr int kN = kN_;
  static constexpr int kB = kN_ / kTokensPerRequest;
  static_assert(kN % kTokensPerRequest == 0 && 1 <= kB && kB <= kMaxB,
                "ShapeC: whole requests inside the layout");

  __host__ __device__ static void load(const MegaArgs &) {}
  __host__ __device__ static constexpr int n() { return kN; }
  __host__ __device__ static constexpr int b() { return kB; }
  // The counter set and use-count words of the calls of this shape (arena::counter_set_off /
  // epoch_b_off take B).
  __host__ __device__ static constexpr int counter_b() { return kB; }
};

// Role ranges of the attention half that scale with the token count (the CTAs of the phases with
// one task per token or per (token, slice)): the attention NORM, the COMBINE and the OWNER phases,
// and the per-call arrival counts of the counters they release.
template <class Shape>
__host__ __device__ constexpr int norm_attn_ctas(const Shape &s, int slices) {
  return s.n() * slices;
}
template <class Shape> __host__ __device__ constexpr int combine_ctas(const Shape &s) {
  return s.n() * kMaxHeads;
}
template <class Shape> __host__ __device__ constexpr int owner_ctas(const Shape &s) {
  return s.n() * kOwnerChunks;
}
// COMBINE arrivals per call on the O-ready counter of one head pair: the tokens x the two heads of
// the pair.
template <class Shape> __host__ __device__ constexpr uint32_t o_ready_per_call(const Shape &s) {
  return 2u * uint32_t(s.n());
}
// The (token, slice) of task id task of a phase with n tokens per slice (token fastest).
__host__ __device__ constexpr int tok_of_task(int task, int n) {
  return int(uint32_t(task) % uint32_t(n));
}
__host__ __device__ constexpr int slice_of_task(int task, int n) {
  return int(uint32_t(task) / uint32_t(n));
}

} // namespace m3ia
