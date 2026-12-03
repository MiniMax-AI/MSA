#pragma once
// Work tables of the output projection (OPROJ) and of the OWNER of the multi-request TP7 attention
// (ranks 1..7): the OPROJ units of a call, their placement on the CTAs, the order in which a CTA
// runs its units, the arrival counts of the O-image gate and of the pair line, and the OWNER tasks
// with their worker slots. Every value is a function of the call's token count N = 8 B alone (the
// same on every rank and CTA). Host and device (no CUDA intrinsics), so the host tests compile it.
// OPROJ unit (grp, tile, kh): the 128 output rows of Wo tile `tile` (< 56) over the K half kh of
// the O image (kh = 0: pages 0 .. k0 - 1, kh = 1: pages k0 .. L - 1, with L = wo_live_pages(ta) =
// 14 at ta = 2, 15 at ta = 3 / 4, and k0 = tp7m_policy::oproj_kh0_pages_live(N, L) = 9 at L = 14,
// 10 at L = 15; ia_tp7m_oproj.cuh unit_pages) for the tokens of token group grp
// (kOprojGroupTokens tokens, the last group shorter). The two K halves of a (grp, tile) are a
// pair: the kh = 1 unit stores its FP32 partial into the panel buffer and arrives on the pair line
// (kCntOprojPair, word grp); the kh = 0 unit waits for the group's 56 arrivals, adds the partial
// before the bf16 rounding and forms the reduce-scatter records of the tile's owner.
//
// Order invariant (deadlock freedom): a CTA runs its units in the canonical order (group
// ascending, inside a group every kh = 1 unit before every kh = 0 unit, tile ascending). A kh = 0
// unit of group g waits only for kh = 1 units of group g; on its CTA it is preceded only by units
// of groups < g and by kh = 1 units of group g, which never wait for a pair. By induction on (g,
// kh = 1 before kh = 0) every unit completes, for any placement. The placement below is a policy
// value (numerics-neutral: a unit's result depends on its own operands only); the order is not.
#include <cstdint>
#include <type_traits>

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

// Default placement: unit u = 112 grp + 2 tile + kh on CTA u mod 148. A placement is any callable
// (n, grp, tile, kh) -> CTA in [0, kGrid); every unit runs exactly once. Group 0 (N <= 128): the kh
// = 1 units from the last CTA down (CTAs 147..92; with kItemCta0 = 36 they hold items 56 .. 111 at
// B = 2 / 4, and at B = 3 CTAs 92 .. 131 hold items 56 .. 95), the kh = 0 units on CTAs 36..91
// (CTAs 0..35, which carry the longest PROJ lists and the B <= 4 mergers, stay free of units:
// their consumers reach OWNER straight from ITEM); later groups as the multi-group placement.
constexpr int kOprojKh0Cta0 = 36;
struct DefaultPlacement {
  M3IA_OPROJ_HD constexpr int operator()(int, int grp, int tile, int kh) const {
    return grp == 0 ? (kh == 1 ? kGrid - 1 - tile : kOprojKh0Cta0 + tile)
                    : unit_index(grp, tile, kh) % kGrid;
  }
};
static_assert(kOprojKh0Cta0 + kTiles <= kGrid - kTiles,
              "group 0: the kh = 0 and kh = 1 units on distinct CTAs");

// The default placement of a one-group call (N <= 128) in closed form: CTA cta's only unit position
// (CTAs 92..147: the kh = 1 unit of tile 147 - cta at position tile; CTAs 36..91: the kh = 0 unit
// of tile cta - 36 at position 56 + tile), or -1 (no unit). Equal to the scan below (static_assert
// at the end of this file).
M3IA_OPROJ_HD constexpr int default_group0_position(int cta) {
  return cta >= kGrid - kTiles ? kGrid - 1 - cta
                               : (cta >= kOprojKh0Cta0 && cta < kOprojKh0Cta0 + kTiles
                                      ? kTiles + (cta - kOprojKh0Cta0)
                                      : -1);
}
// The units of CTA cta in the canonical order: first(), then next(prev) until !valid. A scan of the
// call's 112 G positions (448 at most), the same on the producer and the consumer side; the default
// placement of a one-group call (every call of this instance) has at most one unit per CTA, found
// without the scan.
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
  M3IA_OPROJ_HD constexpr int first() const {
    if constexpr (std::is_same<Place, DefaultPlacement>::value) {
      if (oproj_groups(n) == 1) {
        const int p = default_group0_position(cta);
        return p >= 0 ? p : oproj_units(n);
      }
    }
    return scan(0);
  }
  M3IA_OPROJ_HD constexpr int next(int p) const {
    if constexpr (std::is_same<Place, DefaultPlacement>::value) {
      if (oproj_groups(n) == 1)
        return oproj_units(n);
    }
    return scan(p + 1);
  }
  M3IA_OPROJ_HD constexpr bool valid(int p) const { return p < oproj_units(n); }
};
template <class Place>
M3IA_OPROJ_HD constexpr CtaUnits<Place> cta_units(int n, int cta, Place place = Place{}) {
  return CtaUnits<Place>{place, n, cta};
}
// The closed form of the one-group default placement equals the scan, for every CTA.
constexpr bool default_group0_closed_form_ok() {
  for (int cta = 0; cta < kGrid; ++cta) {
    const CtaUnits<DefaultPlacement> u{DefaultPlacement{}, kGroupTokens, cta};
    const int p0 = u.scan(0), p1 = p0 < oproj_units(kGroupTokens) ? u.scan(p0 + 1) : p0;
    if (p0 != u.first() || p1 != oproj_units(kGroupTokens) ||
        (p0 < oproj_units(kGroupTokens) && u.next(p0) != p1))
      return false;
  }
  return true;
}
static_assert(default_group0_closed_form_ok(),
              "one-group default placement: the closed form is the scan");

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
// per round) and one consumer worker (256 threads, kOwnerConsTasks tasks per round, the consumer
// slots in the owner_cons_rank order below); worker w with first slot s0 takes tasks
// s0 + r kOwnerRoundSlots .. + G - 1 of round r. A policy value (numerics-neutral: a task's sum is
// its own).
constexpr int kOwnerProdTasks = 2;
constexpr int kOwnerConsTasks = 4;
constexpr int kOwnerRoundSlots = kGrid * (kOwnerProdTasks + kOwnerConsTasks); // 888
// Consumer workers in the order of the CTAs' freedom (owner_cons_rank), so the call's first
// consumer tasks go to workers that are free first. The consumer slots in the order of the CTAs'
// freedom after ITEM for a one-group call (the default placement: kh = 1 units on CTAs 92..147, kh
// = 0 units on 36..91): first CTAs 0..35 (no OPROJ unit), then the kh = 1 CTAs from 147 down (the
// shorter K half), the kh = 0 CTAs 36..91 last (their consumers reach OWNER after the pair epilogue
// that writes the RS records). A bijection of the CTAs onto the consumer worker positions;
// numerics-neutral (a task's sum is its own).
M3IA_OPROJ_HD constexpr int owner_cons_rank(int cta) {
  return cta < kOprojKh0Cta0 ? cta
         : cta >= kOprojKh0Cta0 + kTiles
             ? kOprojKh0Cta0 + (kGrid - 1 - cta)
             : kOprojKh0Cta0 + (kGrid - kOprojKh0Cta0 - kTiles) + (cta - kOprojKh0Cta0);
}
M3IA_OPROJ_HD constexpr bool owner_cons_rank_ok() {
  for (int p = 0; p < kGrid; ++p) {
    int hits = 0;
    for (int cta = 0; cta < kGrid; ++cta)
      hits += owner_cons_rank(cta) == p ? 1 : 0;
    if (hits != 1)
      return false;
  }
  return true;
}
static_assert(owner_cons_rank_ok() && owner_cons_rank(0) == 0 && owner_cons_rank(147) == 36 &&
                  owner_cons_rank(92) == 91 && owner_cons_rank(36) == 92 &&
                  owner_cons_rank(91) == 147,
              "OWNER consumer slots: a permutation of the CTAs, item-and-unit-free first");
// Every call of the instance (owner_kh0_last below: G = 8, B = 2, and B = 3 / 4): the OWNER task
// slots are ordered by the CTAs' OPROJ role, the CTAs without a kh = 0 unit first (owner_cons_rank
// 0 .. 91: the CTAs 0 .. 35 without an OPROJ unit, then the kh = 1 CTAs 147 .. 92): their producer
// workers' slots, then their consumer workers' slots, then the kh = 0 CTAs' producer and consumer
// slots (unused while N <= 32: 512 tasks at most against the 552 slots before them), so that no
// OWNER task waits behind its CTA's kh = 0 unit (the pair wait, the staged epilogue and the RS
// records) before its own record polls start. A worker's slots are one contiguous range of its task
// count, so owner_worker and the task -> (token, chunk) map do not depend on the order;
// numerics-neutral (a task's sum is its own).
constexpr int kOwnerEarlyCtas = kGrid - kTiles; // 92: the CTAs without a kh = 0 unit
M3IA_OPROJ_HD constexpr int owner_prod_slot0_early(int cta) {
  const int r = owner_cons_rank(cta);
  return r < kOwnerEarlyCtas ? kOwnerProdTasks * r
                             : (kOwnerProdTasks + kOwnerConsTasks) * kOwnerEarlyCtas +
                                   kOwnerProdTasks * (r - kOwnerEarlyCtas);
}
M3IA_OPROJ_HD constexpr int owner_cons_slot0_early(int cta) {
  const int r = owner_cons_rank(cta);
  return r < kOwnerEarlyCtas ? kOwnerProdTasks * kOwnerEarlyCtas + kOwnerConsTasks * r
                             : (kOwnerProdTasks + kOwnerConsTasks) * kOwnerEarlyCtas +
                                   kOwnerProdTasks * (kGrid - kOwnerEarlyCtas) +
                                   kOwnerConsTasks * (r - kOwnerEarlyCtas);
}
M3IA_OPROJ_HD constexpr bool owner_slots_ok() {
  // every worker's slot range [slot0, slot0 + tasks) disjoint from the others, together [0,
  // kOwnerRoundSlots); the CTAs with a kh = 0 unit hold the slots from (2 + 4) x 92 on only
  for (int s = 0; s < kOwnerRoundSlots; ++s) {
    int hits = 0;
    for (int cta = 0; cta < kGrid; ++cta) {
      const int p = owner_prod_slot0_early(cta), q = owner_cons_slot0_early(cta);
      hits += (s >= p && s < p + kOwnerProdTasks) ? 1 : 0;
      hits += (s >= q && s < q + kOwnerConsTasks) ? 1 : 0;
    }
    if (hits != 1)
      return false;
  }
  for (int cta = kOprojKh0Cta0; cta < kOprojKh0Cta0 + kTiles; ++cta)
    if (owner_prod_slot0_early(cta) < (kOwnerProdTasks + kOwnerConsTasks) * kOwnerEarlyCtas ||
        owner_cons_slot0_early(cta) < (kOwnerProdTasks + kOwnerConsTasks) * kOwnerEarlyCtas)
      return false;
  return true;
}
// The early order at every N of the instance: G = 8 (N = 16, B = 2), N = 24 (B = 3: 384 tasks,
// inside the 552 slots of the CTAs without a kh = 0 unit) and N = 32 (B = 4: 512 tasks, inside the
// same 552 slots). At B = 4 the mergers of tokens 0 .. 19 (CTAs 0 .. 19) are item-free: those CTAs
// reach OWNER right after their merge, and the early order keeps every B = 4 task off the kh = 0
// CTAs (which reach OWNER only after the pair wait, the staged epilogue and their RS records).
// Numerics-neutral (a task's sum is its own).
M3IA_OPROJ_HD constexpr bool owner_kh0_last(int n) {
  return tp7m_policy::item_segments(n) == 8 || n == 24 || n == 32;
}
static_assert(owner_slots_ok() && owner_tasks(tp7m_policy::kNMax) <=
                                      (kOwnerProdTasks + kOwnerConsTasks) * kOwnerEarlyCtas,
              "OWNER slots: a partition of the round's slots, the CTAs without a kh = 0 unit "
              "first, enough for every N");
static_assert(tp7m_policy::kNMin == 16 && tp7m_policy::kNMax == 32 && owner_kh0_last(16) &&
                  owner_kh0_last(24) && owner_kh0_last(32),
              "the early OWNER slot order at every N of the instance (ia_tp7m_owner.cuh)");

} // namespace tp7m_oproj
} // namespace m3ia
