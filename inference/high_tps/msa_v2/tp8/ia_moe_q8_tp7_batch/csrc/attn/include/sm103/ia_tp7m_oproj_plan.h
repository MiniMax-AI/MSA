#pragma once
// Work tables of the output projection (OPROJ) and of the OWNER of the multi-request TP7 attention
// (ranks 1..7): the OPROJ units of a call, their placement on the CTAs, the order in which a CTA
// runs its units, the arrival counts of the O-image gate and of the pair line, and the OWNER tasks
// with their worker slots. Every value is a function of the call's token count N = 8 B alone (the
// same on every rank and CTA). Host and device (no CUDA intrinsics), so the host tests compile it.
// OPROJ unit (grp, tile, kh): the 128 output rows of Wo tile `tile` (< 56) over the K half kh of
// the O image (kh = 0: pages 0..7, kh = 1: pages 8..14; ia_unit_layout.h wo_unit) for the tokens
// of token group grp (kOprojGroupTokens tokens, the last group shorter). The two K halves of a
// (grp, tile) are a pair: the kh = 1 unit stores its FP32 partial into the panel buffer and
// arrives on the pair line (kCntOprojPair, word grp); the kh = 0 unit waits for the group's 56
// arrivals, adds the partial before the bf16 rounding and forms the reduce-scatter records of the
// tile's owner.
//
// Order invariant (deadlock freedom): a CTA runs its units in the canonical order (group
// ascending, inside a group every kh = 1 unit before every kh = 0 unit, tile ascending). A kh = 0
// unit of group g waits only for kh = 1 units of group g; on its CTA it is preceded only by units
// of groups < g and by kh = 1 units of group g, which never wait for a pair. By induction on (g,
// kh = 1 before kh = 0) every unit completes, for any placement. The placement below is a policy
// value (numerics-neutral: a unit's result depends on its own operands only); the order is not.
#include <cstdint>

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

// Default placement: unit u = 112 grp + 2 tile + kh on CTA u mod 148. A placement
// is any callable (n, grp, tile, kh) -> CTA in [0, kGrid); every unit runs exactly once.
struct DefaultPlacement {
  M3IA_OPROJ_HD constexpr int operator()(int, int grp, int tile, int kh) const {
    return unit_index(grp, tile, kh) % kGrid;
  }
};

// The units of CTA cta in the canonical order: first(), then next(prev) until !valid. A scan of
// the call's 112 G positions (448 at most), the same on the producer and the consumer side.
template <class Place> struct CtaUnits {
  Place place;
  int n, cta;
  M3IA_OPROJ_HD constexpr int scan(int p) const {
    const int end = oproj_units(n);
    for (; p < end; ++p) {
      const OprojUnit u = unit_at_position(p);
      if (place(n, u.grp, u.tile, u.kh) == cta)
        return p;
    }
    return end;
  }
  M3IA_OPROJ_HD constexpr int first() const { return scan(0); }
  M3IA_OPROJ_HD constexpr int next(int p) const { return scan(p + 1); }
  M3IA_OPROJ_HD constexpr bool valid(int p) const { return p < oproj_units(n); }
};
template <class Place>
M3IA_OPROJ_HD constexpr CtaUnits<Place> cta_units(int n, int cta, Place place = Place{}) {
  return CtaUnits<Place>{place, n, cta};
}

// ---- OWNER tasks: (token, 64-row chunk) of this rank's 896 owner rows ----
constexpr int kOwnerChunks = unit_geom::kHidden / 8 / 64; // 14
constexpr int kTilesPerOwner = kTiles / 8;                // 7 Wo tiles per owner rank
static_assert(kOwnerChunks == 14 && kTilesPerOwner * 8 == kTiles &&
                  kTilesPerOwner * 2 == kOwnerChunks,
              "a Wo tile is two 64-row chunks of one owner's rows");
M3IA_OPROJ_HD constexpr int tile_owner(int tile) { return tile / kTilesPerOwner; }
M3IA_OPROJ_HD constexpr int tile_chunk0(int tile) { return 2 * (tile % kTilesPerOwner); }
M3IA_OPROJ_HD constexpr int owner_tasks(int n) { return kOwnerChunks * n; }
// Worker slots of a round: every CTA runs one producer worker (128 threads, kOwnerProdTasks tasks
// per round) and one consumer worker (256 threads, kOwnerConsTasks tasks per round); worker w with
// first slot s0 takes tasks s0 + r kOwnerRoundSlots .. + G - 1 of round r. A policy value
// (numerics-neutral: a task's sum is its own).
constexpr int kOwnerProdTasks = 2;
constexpr int kOwnerConsTasks = 4;
constexpr int kOwnerRoundSlots = kGrid * (kOwnerProdTasks + kOwnerConsTasks); // 888
M3IA_OPROJ_HD constexpr int owner_prod_slot0(int cta) { return kOwnerProdTasks * cta; }
M3IA_OPROJ_HD constexpr int owner_cons_slot0(int cta) {
  return kOwnerProdTasks * kGrid + kOwnerConsTasks * cta;
}

} // namespace tp7m_oproj
} // namespace m3ia
