#pragma once
#include <cstddef>
#include <cstdint>

namespace moe_b1 {
// MiniMax-M3 decode MoE, attention DP2 x TP4 feeding MoE TP8 for one request:
// all eight tokens belong to one data-parallel group (the owner group, ranks
// 4g..4g+3, replicated inside it); the other group holds no tokens. Hidden
// 6144, local intermediate 384, 128 routed experts with top-4 routing.
constexpr int T = 8, H = 6144, I = 384, E = 128, K = 4, R = T * K, WORLD = 8;
constexpr int GROUPS = 2, GROUP_RANKS = WORLD / GROUPS;
// FC1 rows: [gate I rows, up I rows]. Scales are logical row-major arrays.
struct Args {
  // Owner-group ranks supply the normalized BF16 hidden state and residual,
  // [T, H] each; they are null on the other group. Never renormalize.
  const uint16_t *post_attention_norm, *attention_residual;
  const float *router_weight, *router_bias;
  const uint8_t *shared_fc1, *shared_fc1_sf, *shared_fc2, *shared_fc2_sf;
  const uint8_t *routed_fc1, *routed_fc1_sf, *routed_fc2, *routed_fc2_sf;
  const float *fc1_alpha, *fc2_alpha;
  // Activation hand-offs inside the private arena of this rank.
  uint8_t *shared_input, *shared_input_sf, *routed_input, *routed_input_sf;
  uint8_t *shared_mid, *shared_mid_sf, *routed_mid, *routed_mid_sf;
  // Owner-group ranks receive the output, [T, H]; null on the other group.
  uint16_t *out;
  // Private arenas of all eight ranks; the first word of each is the
  // completion generation of its rank.
  uint32_t *ready[WORLD];
  int32_t rank;
  // The data-parallel group holding the tokens, fixed for a workspace.
  int32_t owner_group;
};
} // namespace moe_b1
