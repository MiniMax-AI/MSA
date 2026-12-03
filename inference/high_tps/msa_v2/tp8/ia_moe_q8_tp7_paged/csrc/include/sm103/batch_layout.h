#pragma once
// The token dimension of the layer kernels. One call carries the kTokens rows of one request (the
// MTP verify rows). The arena layouts (ia_m3_abi.h, moe_m3_abi.h) are laid out for kNCap tokens
// (kMaxB requests of kTokensPerRequest rows; one request: the arenas hold exactly one call's
// records): every record region is token-major and the header keeps a counter set and use-count
// words per request count. Every per-N bound of the layout is checked for each token count 8, 16,
// ..., kNCap (for_each_n) and every per-B bound for each request count 1 .. kMaxB (for_each_b).
#include <cuda_runtime.h>

namespace m3batch {

constexpr int kTokensPerRequest = 8;             // the MTP verify rows of one request
constexpr int kTokens = kTokensPerRequest;       // rows of one call: one request
constexpr int kMaxB = 1;                         // request counts the arena layout holds
constexpr int kNCap = kTokensPerRequest * kMaxB; // tokens the arena layout holds

// pred(n) for every token count of the layout: n = 8, 16, ..., kNCap (pred: a constexpr function).
__host__ __device__ constexpr bool for_each_n(bool (*pred)(int)) {
  for (int n = kTokensPerRequest; n <= kNCap; n += kTokensPerRequest)
    if (!pred(n))
      return false;
  return true;
}
// pred(b) for every request count of the layout: b = 1 .. kMaxB.
__host__ __device__ constexpr bool for_each_b(bool (*pred)(int)) {
  for (int b = 1; b <= kMaxB; ++b)
    if (!pred(b))
      return false;
  return true;
}

} // namespace m3batch
