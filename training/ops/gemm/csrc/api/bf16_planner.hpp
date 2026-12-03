#pragma once

// Host planner of the BF16 die-aware GEMM (dgrad / wgrad) in C++.
//
// A line-by-line port of Bf16GemmPlanner._plan / kernel_items / scratch_ints in gemm_sm100.py, so
// that one call can be planned and launched without leaving C++ (no numpy, no per-call device plan
// upload: the plan travels to the kernel as a launch parameter). The Python planner stays the
// reference; tests compare both for exact equality.

#include <cstdint>
#include <string>
#include <vector>

namespace minimax::training::ops::gemm {

// Placement of one anchor operand (a 2-D tensor): the rows start at `address` and are `row_bytes`
// apart. `placed` is false when the tensor does not lie in a die-striped segment; otherwise the
// byte at address a lies on domain (((a - base) / stripe_bytes) + start_domain) & 1.
struct AnchorPlacement {
  bool placed = false;
  int64_t address = 0;
  int64_t rows = 0;
  int64_t row_bytes = 0;
  int64_t base = 0;
  int64_t stripe_bytes = 0;
  int64_t start_domain = 0;
};

// Device limits a plan depends on.
struct PlannerLimits {
  int n_sms = 0;    // SMs of the device (plan header NSMS)
  int sms_die1 = 0; // SMs of die 1 in the SM table (kernel_items)
  int max_clusters = 0;
  int64_t l2_bytes = 0;
};

// Ownership rule of a wgrad plan.
//   kWgradKSplit   split the token reduction across dies (default).
//   kWgradMOwner   assign each 256-row output tile to one die, including all its K parts.
//   kWgradAuto     choose by operand sizes, placement and plan capacity.
enum WgradOwnership : int { kWgradKSplit = 0, kWgradMOwner = 1, kWgradAuto = 2 };

struct Bf16Plan {
  std::vector<int32_t> meta; // kMetaInts entries
  int meta_used = 0;         // header + stored lists (entries [0, meta_used) are meaningful)
  int kernel_items = 0;
  int64_t scratch_ints = 0;
  int owner_mode = kWgradKSplit; // the rule the plan used (wgrad)
};

// Die (0 / 1) of each of `nblocks` blocks of `block_rows` rows of the anchor: the die of the
// block's middle row min(rows - 1, first + block_rows / 2). Returns false without placement.
bool block_domains(AnchorPlacement const &anchor, int block_rows, int nblocks,
                   std::vector<int8_t> &dies);

// Plan of C[M, N] = A[M, K] x B[K, N]. dgrad: (M, N, K) = (T, K_in, N_out), anchors {dY, out};
// wgrad: (M, N, K) = (N_out, K_in, T), anchors {dY, x}; `c_anchor` (wgrad, kWgradMOwner) is the
// placement of main_grad. Anchors are taken in ascending bytes per row (stable). Throws
// std::invalid_argument when the plan exceeds a kernel limit (same messages as the Python planner).
Bf16Plan plan_bf16(int kind, int64_t M, int64_t N, int64_t K, std::vector<AnchorPlacement> anchors,
                   AnchorPlacement const &c_anchor, PlannerLimits const &limits,
                   int wgrad_ownership, bool deterministic = false);

} // namespace minimax::training::ops::gemm
