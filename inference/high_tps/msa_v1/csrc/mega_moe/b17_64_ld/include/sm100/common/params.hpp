#pragma once
#include <cstddef>
#include <cstdint>

namespace mega_moe_b17_64_ld::kernels {
// MiniMax-M3 decode MoE, attention DP2 x TP4 feeding MoE TP8 on one node:
// data-parallel group g (ranks 4g..4g+3, replicated inside it) holds n_g
// requests of Q = 8 tokens each. The call's tokens are group 0's requests,
// then group 1's (request-major); every rank runs the TP8 MoE over all of
// them. Hidden 6144, local intermediate 384, 128 routed experts, top-4.
// The kernel is generic in n_0, n_1 >= 1 with 8 n_g <= kMaxGroupTokens and
// 8 (n_0 + n_1) <= kMaxTokens: one to thirty-two requests per group, at most
// sixty-four in total (served calls: 17..64 requests).
constexpr int Q = 8, H = 6144, I = 384, E = 128, K = 4, WORLD = 8, GROUPS = 2;
constexpr int GROUP_RANKS = WORLD / GROUPS;
constexpr int kChunk = 8, kMinTokens = 16, kMaxTokens = 512, kMaxGroupTokens = 256;
constexpr int kMaxRoutes = kMaxTokens * K;
// Every rank's private workspace: one arena, zeroed once at creation.
constexpr size_t kArenaBytes = size_t(232) << 20;
// FC1 rows: [gate I rows, up I rows]. Scales are logical row-major arrays.
struct Args {
  // This rank's group's requests: the normalized BF16 hidden state and the
  // residual, [8 n_g, H] each. Never renormalize.
  const uint16_t *post_attention_norm, *attention_residual;
  const float *router_weight, *router_bias;
  const uint8_t *shared_fc1, *shared_fc1_sf, *shared_fc2, *shared_fc2_sf;
  const uint8_t *routed_fc1, *routed_fc1_sf, *routed_fc2, *routed_fc2_sf;
  const float *fc1_alpha, *fc2_alpha;
  // This rank's group's outputs, [8 n_g, H].
  uint16_t *out;
  // Private arenas of all eight ranks. Activation hand-offs, flags and records
  // of one call live in the arena of this rank; only the route records, the
  // packed inputs and their packed-rows flag, and the combine and result
  // records cross.
  uint8_t *arena[WORLD];
  // tokens = 8 (n_0 + n_1); split = 8 n_0, the first call token of group 1.
  int32_t rank, tokens, split;
  // Locality domain of each SM (index %smid; -1 = none), or nullptr.
  const int8_t *sm_domain;
};
} // namespace mega_moe_b17_64_ld::kernels
