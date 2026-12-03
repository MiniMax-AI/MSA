#pragma once
// The early item plan of the multi-request TP7 attention kernel (ranks 1..7): the registers in
// which a producer warp makes the plan of one of the CTA's items (ia_tp7m_item.cuh plan_early).
// Wide calls (N = 136 / 144): producer warp 8 + r makes item r's (r < kPlanBufs) at the end of its
// PROJ role (item_plan_early, from ia_tp7m_proj.cuh), carried in UnitState across the PROJ -> ITEM
// boundary and stored into the item's plan buffer by the same warp in producer_loop (pre path). Big
// pass (144 < N <= 256): producer warp 11 makes item 0's into its UnitState::plan and item 1's into
// g_tp7m_plan1 during the pass (item_plan_early_big); warps 11 / 8 store them into plan buffers 0 /
// 1 in phase_qkfin_item (prefill path). Host and device (no CUDA intrinsics).
namespace m3ia {
namespace tp7m_plan {

constexpr int kPerLane =
    4; // the item's kSelMax = 128 entries over the warp's 32 lanes: entry lane + 32 q
struct PlanPre {
  int count;         // the item's entry count (min(sel_count, kSelMax), warp-uniform); -1: not made
                     // (fallback)
  int past;          // the item's request past
  int blk[kPerLane]; // entry lane + 32 q: its block id (-1: an entry past count)
  int page[kPerLane]; // the block-table page of blk when blk >= 0
};

} // namespace tp7m_plan
} // namespace m3ia
