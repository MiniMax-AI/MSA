#pragma once
// Work tables of the output projection (OPROJ) and of the OWNER of the multi-request TP7 attention
// (ranks 1..7): the OPROJ units of a call, their placement on the CTAs, the order in which a CTA
// runs its units, the arrival counts of the O-image gate and of the pair line, and the OWNER tasks
// with their worker slots. Every value is a function of the call's token count N = 8 B alone (the
// same on every rank and CTA). Host and device (no CUDA intrinsics), so the host tests compile it.
// OPROJ unit (grp, tile, kh): the 128 output rows of Wo tile `tile` (< 56) over the K half kh of
// the O image (kh = 0: pages 0 .. kh0 - 1, kh = 1: pages kh0 .. 14, kh0 = ia_tp7m_oproj.cuh
// kOprojKh0Pages = 8 at every N: the packer's wo_unit halves 8 / 7; unit_pages) for the tokens
// of token group grp (kOprojGroupTokens tokens, the last group shorter).
// The two K halves of a (grp, tile) are a pair: the kh = 1 unit stores its FP32 partial (unrounded)
// into the panel buffer as tagged 16-B records (the call's epoch and rec_tag(epoch),
// ia_tp7m_oproj.cuh EpiPairRec) and arrives on the pair line (kCntOprojPair, word grp); the kh = 0
// unit polls its own partner's records (ia_tp7m_oproj.cuh PairRecPre), adds the FP32 partial to its
// FP32 accumulator before the bf16 rounding and forms the reduce-scatter records of the tile's
// owner.
//
// Order invariant (deadlock freedom): a CTA runs its units in the canonical order (group
// ascending, inside a group every kh = 1 unit before every kh = 0 unit, tile ascending). A kh = 0
// unit of group g waits only for kh = 1 units of group g; on its CTA it is preceded only by units
// of groups < g and by kh = 1 units of group g, which never wait for a pair. By induction on (g,
// kh = 1 before kh = 0) every unit completes, for any placement. The placement below is a policy
// value (numerics-neutral: a unit's result depends on its own operands only); the order is not.
#include <cstdint>

#include "ia_m3_abi.h"
#include "ia_tp7m_policy.h"
#include "ia_unit_layout.h"

#if defined(__CUDACC__)
#define M3IA_OPROJ_HD __host__ __device__
#else
#define M3IA_OPROJ_HD
#endif

namespace m3ia {
namespace tp7m_oproj {

constexpr int kGrid = tp7m_policy::kGrid;
constexpr int kTiles = unit_geom::kWoTiles;                 // 56 output tiles of 128 rows
constexpr int kKHalves = unit_geom::kWoKHalves;             // 2
constexpr int kUnitsPerGroup = unit_geom::kWoUnitsPerGroup; // 112
constexpr int kGroupTokens = tp7m_policy::kOprojGroupTokens;
constexpr int kMaxGroups = tp7m_policy::kMaxTokens / kGroupTokens;
static_assert(kTiles == 56 && kKHalves == 2 && kUnitsPerGroup == kTiles * kKHalves &&
                  kGroupTokens % 16 == 0 && kGroupTokens <= unit_geom::kPassTokens &&
                  kMaxGroups <= 32,
              "OPROJ units: 56 tiles x 2 K halves per token group; a group is one unit pass; "
              "the groups' words fit one counter line");

M3IA_OPROJ_HD constexpr int oproj_groups(int n) { return tp7m_policy::oproj_groups(n); }
M3IA_OPROJ_HD constexpr int group_tok0(int grp) { return grp * kGroupTokens; }
M3IA_OPROJ_HD constexpr int group_tokens(int n, int grp) {
  return n - grp * kGroupTokens < kGroupTokens ? n - grp * kGroupTokens : kGroupTokens;
}
M3IA_OPROJ_HD constexpr int oproj_units(int n) { return kUnitsPerGroup * oproj_groups(n); }

// Arrivals per call (the targets are these times the use count of the call's counter set):
// O-image gate (kCntOImage, word grp): one per token of the group (the writers of the O image);
// pair line (kCntOprojPair, word grp): one per kh = 1 unit of the group.
M3IA_OPROJ_HD constexpr uint32_t o_image_group_arrivals(int n, int grp) {
  return uint32_t(group_tokens(n, grp));
}
M3IA_OPROJ_HD constexpr uint32_t pair_group_arrivals() { return uint32_t(kTiles); }

// ---- units, positions and placement ----
struct OprojUnit {
  int grp, tile, kh;
};
// Unit-major index u = 112 grp + 2 tile + kh of a unit (the default placement's argument).
M3IA_OPROJ_HD constexpr int unit_index(int grp, int tile, int kh) {
  return kUnitsPerGroup * grp + kKHalves * tile + kh;
}
// Canonical position p of a unit: group-major, kh = 1 before kh = 0, tile ascending.
M3IA_OPROJ_HD constexpr int unit_position(int grp, int tile, int kh) {
  return (grp * kKHalves + (1 - kh)) * kTiles + tile;
}
M3IA_OPROJ_HD constexpr OprojUnit unit_at_position(int p) {
  return OprojUnit{p / kUnitsPerGroup, p % kTiles, 1 - (p / kTiles) % kKHalves};
}
static_assert(unit_position(0, 0, 1) == 0 && unit_position(0, 55, 1) == 55 &&
                  unit_position(0, 0, 0) == 56 && unit_position(1, 3, 1) == 115 &&
                  unit_at_position(115).grp == 1 && unit_at_position(115).tile == 3 &&
                  unit_at_position(115).kh == 1 && unit_at_position(56).kh == 0,
              "canonical positions");

// Default placement: group 0's kh = 0 unit of tile t (the longer pass, which also waits for its
// partner's records) on CTA t, its kh = 1 unit on CTA kTiles + t: static items sit on the high CTAs
// (kGrid - 1 - k), so at small N the low CTAs hold no item and their unit's first A pages enter the
// ring while the items run; later groups u = 112 grp + 2 tile + kh on CTA u mod 148. A placement is
// a callable (n, grp, tile, kh) -> CTA in [0, kGrid) with its inverse on group 0, group0_position
// (CtaUnits); every unit runs exactly once (numerics-neutral).
struct DefaultPlacement {
  M3IA_OPROJ_HD constexpr int operator()(int, int grp, int tile, int kh) const {
    return grp == 0 ? (kh == 0 ? tile : kTiles + tile) : unit_index(grp, tile, kh) % kGrid;
  }
  // The inverse on group 0: the canonical position of CTA cta's group-0 unit (kh = 0 tile t:
  // position kTiles + t on CTA t; kh = 1 tile t: position t on CTA kTiles + t), -1 when the CTA
  // holds none.
  M3IA_OPROJ_HD static constexpr int group0_position(int, int cta) {
    return cta < kTiles ? kTiles + cta : cta < 2 * kTiles ? cta - kTiles : -1;
  }
};
M3IA_OPROJ_HD constexpr bool group0_inverse_ok(int n) {
  for (int p = 0; p < 2 * kTiles; ++p) {
    const OprojUnit u = unit_at_position(p);
    if (DefaultPlacement::group0_position(n, DefaultPlacement{}(n, 0, u.tile, u.kh)) != p)
      return false;
  }
  for (int c = 0; c < kGrid; ++c) {
    const int p = DefaultPlacement::group0_position(n, c);
    if (p >= 0 && DefaultPlacement{}(n, 0, unit_at_position(p).tile, unit_at_position(p).kh) != c)
      return false;
  }
  return true;
}
static_assert(group0_inverse_ok(40) && group0_inverse_ok(64),
              "group0_position inverts the default placement on group 0");
static_assert(DefaultPlacement{}(64, 0, 55, 1) == 111 && DefaultPlacement{}(64, 0, 0, 0) == 0 &&
                  2 * kTiles <= kGrid,
              "group 0: kh = 0 units on CTAs 0..55, kh = 1 units on CTAs 56..111");

// The units of CTA cta in the canonical order: first(), then next(prev) until !valid, the same on
// the producer and the consumer side. Every call of the instance has one token group (N <=
// kGroupTokens): the placement is injective on group 0, so a CTA holds at most one unit, found by
// the placement's inverse.
static_assert(tp7m_policy::kNMax <= kGroupTokens, "one OPROJ token group per call of the instance");
template <class Place> struct CtaUnits {
  int n, cta;
  M3IA_OPROJ_HD constexpr int first() const {
    const int p = Place::group0_position(n, cta);
    return p >= 0 ? p : oproj_units(n);
  }
  M3IA_OPROJ_HD constexpr int next(int) const { return oproj_units(n); }
  M3IA_OPROJ_HD constexpr bool valid(int p) const { return p < oproj_units(n); }
};
template <class Place> M3IA_OPROJ_HD constexpr CtaUnits<Place> cta_units(int n, int cta) {
  return CtaUnits<Place>{n, cta};
}

// ---- OWNER tasks: (token, 64-row chunk) of this rank's 1024 owner rows ----
// The instance's owner geometry (ia_m3_abi.h AttnOwners): the attention ranks 1..7 own 1024 rows
// each (8 Wo tiles); rank0 owns none and receives the all-gather like every other rank.
using Owners = AttnOwners<attn_owner_count(::m3batch::seg::kThisSegment)>;
constexpr int kOwnerChunks = Owners::kChunks;  // 16
constexpr int kTilesPerOwner = Owners::kTiles; // 8 Wo tiles per owner rank
static_assert(Owners::kFirst == 1 && kOwnerChunks == 16 &&
                  kTilesPerOwner * Owners::kCount == kTiles && kTilesPerOwner * 2 == kOwnerChunks &&
                  Owners::kRows == kTilesPerOwner * 128,
              "a Wo tile is two 64-row chunks of one owner's rows; owners 1..7");
M3IA_OPROJ_HD constexpr int tile_owner(int tile) { return Owners::owner_of_tile(tile); }
M3IA_OPROJ_HD constexpr int tile_chunk0(int tile) { return Owners::chunk0_of_tile(tile); }
M3IA_OPROJ_HD constexpr int owner_tasks(int n) { return kOwnerChunks * n; }
// Worker slots of a round: every CTA runs one producer worker (128 threads, kOwnerProdTasks tasks
// per round) and one consumer worker (256 threads, kOwnerConsTasks tasks per round); worker w with
// first slot s0 takes tasks s0 + r kOwnerRoundSlots .. + G - 1 of round r. A policy value
// (numerics-neutral: a task's sum is its own). One split for every call of the segment (no N
// threshold): 2 / 5 gives 148 x 7 = 1,036 slots per round, so the 16 N <= 1,024 tasks of every N
// <= kNMax = 64 run in one round, and a call's consumer tasks spread over more consumer workers
// (the 256 consumer threads: 5 tasks, about 51 threads per task; the 128 producer threads: 2 tasks,
// 64 threads per task). Nothing in the choice depends on B, the histories or the selection.
constexpr int kOwnerProdTasks = 2;
constexpr int kOwnerConsTasks = 5;
constexpr int kOwnerRoundSlots =
    kGrid * (kOwnerProdTasks + kOwnerConsTasks); // 1,036: 16 N tasks in one round at N <= 64
static_assert(owner_tasks(tp7m_policy::kNMax) <= kOwnerRoundSlots,
              "every call's OWNER tasks in one round");
M3IA_OPROJ_HD constexpr int owner_prod_slot0(int cta) { return kOwnerProdTasks * cta; }
// Consumer workers in the order: CTAs without a group-0 OPROJ unit (112..147), then the K-half-1
// CTAs (56..111), then the K-half-0 CTAs (0..55, whose consumers reach OWNER last: the pair wait
// and the RS records); a permutation of the CTAs (owner_cons_rank_ok), so every slot of a round
// still has exactly one worker (numerics-neutral: a task's sum is its own).
M3IA_OPROJ_HD constexpr int owner_cons_rank(int cta) {
  return cta >= 2 * kTiles ? cta - 2 * kTiles
         : cta >= kTiles   ? (kGrid - 2 * kTiles) + (cta - kTiles)
                           : (kGrid - kTiles) + cta;
}
M3IA_OPROJ_HD constexpr bool owner_cons_rank_ok() { // a permutation of the CTAs
  for (int r = 0; r < kGrid; ++r) {
    int hits = 0;
    for (int c = 0; c < kGrid; ++c)
      hits += owner_cons_rank(c) == r ? 1 : 0;
    if (hits != 1)
      return false;
  }
  return true;
}
static_assert(owner_cons_rank_ok(), "the OWNER consumer slots are a permutation of the CTAs");
M3IA_OPROJ_HD constexpr int owner_cons_slot0(int cta) {
  return kOwnerProdTasks * kGrid + kOwnerConsTasks * owner_cons_rank(cta);
}

} // namespace tp7m_oproj
} // namespace m3ia
