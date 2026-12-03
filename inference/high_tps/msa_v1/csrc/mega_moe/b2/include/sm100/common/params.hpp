#pragma once
#include <cstddef>
#include <cstdint>

namespace mega_moe_b2 {
// MiniMax-M3 decode MoE, attention DP2 x TP4 feeding MoE TP8 for two requests:
// data-parallel group g (ranks 4g..4g+3, replicated inside it) holds request
// g's Q = 8 tokens, which are the call's tokens 8g..8g+7. Hidden 6144, local
// intermediate 384, 128 routed experts with top-4 routing.
constexpr int Q = 8, GROUPS = 2, T = GROUPS * Q, H = 6144, I = 384, E = 128, K = 4, WORLD = 8;
constexpr int GROUP_RANKS = WORLD / GROUPS;
// FC1 rows: [gate I rows, up I rows]. Scales are logical row-major arrays.
struct Args {
  // This rank's group's request: the normalized BF16 hidden state and
  // residual, [Q, H] each. Never renormalize.
  const uint16_t *post_attention_norm, *attention_residual;
  const float *router_weight, *router_bias;
  const uint8_t *shared_fc1, *shared_fc1_sf, *shared_fc2, *shared_fc2_sf;
  const uint8_t *routed_fc1, *routed_fc1_sf, *routed_fc2, *routed_fc2_sf;
  const float *fc1_alpha, *fc2_alpha;
  // Activation hand-offs inside the private arena of this rank.
  uint8_t *shared_input, *shared_input_sf, *shared_mid, *shared_mid_sf;
  // The output of this rank's group's request, [Q, H].
  uint16_t *out;
  // Private arenas of all eight ranks; the first word of each is the
  // completion generation of its rank.
  uint32_t *ready[WORLD];
  int32_t rank;
};
} // namespace mega_moe_b2
