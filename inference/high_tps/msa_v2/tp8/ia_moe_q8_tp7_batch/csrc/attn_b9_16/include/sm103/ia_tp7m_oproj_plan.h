#pragma once
// Work tables of the output projection (OPROJ) and of the OWNER of the multi-request TP7 attention
// (ranks 1..7): the OPROJ units of a call, their placement on the CTAs, the order in which a CTA
// runs its units, the arrival counts of the O-image gate and of the pair line, and the OWNER tasks
// with their worker slots. Every value is a function of the call's token count N = 8 B alone (the
// same on every rank and CTA). Host and device (no CUDA intrinsics), so the host tests compile it.
// OPROJ unit (grp, tile, kh): the 128 output rows of Wo tile `tile` (< 56) over the K half kh of
// the O image (kh = 0: pages 0 .. kh0 - 1, kh = 1: pages kh0 .. 14; kh0 = 9 for an even tile and 10
// for an odd one, a staggered split, and 11 for the long-split tiles; ia_tp7m_oproj.cuh
// oproj_kh0_pages / unit_pages) for the tokens of token group grp (kOprojGroupTokens tokens, the
// last group shorter). The two K halves of a (grp, tile) are a pair: the kh = 1 unit stores its
// FP32 partial into the panel buffer, sets its tile's ready flag and arrives on the
// pair line (kCntOprojPair, word grp); the kh = 0 unit waits for its own tile's ready flag
// (ia_tp7m_oproj.cuh pair_flag; the pair line keeps its 56 arrivals per call but has no waiter in
// this instance), adds the FP32 partial before the bf16 rounding and forms the reduce-scatter
// records of the tile's owner.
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

// A placement is any callable (n, grp, tile, kh) -> CTA in [0, kGrid); every unit runs exactly once
// (numerics-neutral; deadlock-free by the order invariant above).
// One token group (every N = 72 .. 128 of this instance; k1 = min(item-less CTAs, 56)): the kh = 0
// tiles 0 .. k1 - 1 on the CTAs without an ITEM item (CTAs N G .., which issue their first unit's A
// pages into the ring at the end of ITEM; the kh = 0 units are the longer ones, 9 / 10 / 11 pages,
// whose pair add and RS records the owners wait for); then, on CTAs 0, 1, .. (all item CTAs: 112 -
// k1 <= N G): the remaining kh = 0 tiles k1 .. 55 and then the kh = 1 tiles 0 .. 55. At most one
// unit per CTA.
struct DefaultPlacement {
  M3IA_OPROJ_HD static constexpr int items_of(int n) { return n * tp7m_policy::item_segments(n); }
  M3IA_OPROJ_HD static constexpr int k1_of(int n) {
    return kGrid - items_of(n) < kTiles ? (kGrid - items_of(n) > 0 ? kGrid - items_of(n) : 0)
                                        : kTiles;
  }
  // Every N of the segment is one token group (oproj_groups(kNMax) == 1, ia_tp7m_oproj.cuh), also
  // those whose item-less CTAs could hold every unit of one K half (148 - N G >= 56: N = 80, 88,
  // i.e. B10 / B11; k1 = 56: the 56 kh = 0 units on item-less CTAs N .., the kh = 1 units on CTAs
  // 0 .. 55), so the placement has no N threshold inside the segment (the group argument is 0).
  M3IA_OPROJ_HD constexpr int operator()(int n, int, int tile, int kh) const {
    const int k1 = k1_of(n);
    if (kh == 0 && tile < k1)
      return items_of(n) + tile;
    return kh == 0 ? tile - k1 : (kTiles - k1) + tile;
  }
};

template <class P> struct IsDefaultPlacement {
  static constexpr bool value = false;
};
template <> struct IsDefaultPlacement<DefaultPlacement> {
  static constexpr bool value = true;
};
// The units of CTA cta in the canonical order: first(), then next(prev) until !valid. A scan of the
// call's 112 G positions (448 at most), the same on the producer and the consumer side; with the
// default placement and one token group (N <= 128) the closed form instead: the group's 112 units
// sit on 112 distinct CTAs, so a CTA holds at most one unit: the inverse of DefaultPlacement's k1
// form (checked against the scan below).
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
  M3IA_OPROJ_HD constexpr bool closed() const { return IsDefaultPlacement<Place>::value; }
  M3IA_OPROJ_HD constexpr int first() const {
    if (closed()) { // the inverse of the one-group placement above
      const int items = DefaultPlacement::items_of(n), k1 = DefaultPlacement::k1_of(n);
      if (cta >= items)
        return cta - items < k1 ? unit_position(0, cta - items, 0) : oproj_units(n);
      if (cta < kTiles - k1)
        return unit_position(0, k1 + cta, 0);
      return cta - (kTiles - k1) < kTiles ? unit_position(0, cta - (kTiles - k1), 1)
                                          : oproj_units(n);
    }
    return scan(0);
  }
  M3IA_OPROJ_HD constexpr int next(int p) const { return closed() ? oproj_units(n) : scan(p + 1); }
  M3IA_OPROJ_HD constexpr bool valid(int p) const { return p < oproj_units(n); }
};
// The closed form equals the scan for every CTA at N = 72 .. 128 (one group; asserted below).
M3IA_OPROJ_HD constexpr bool closed_form_matches(int n) {
  for (int c = 0; c < kGrid; ++c) {
    const CtaUnits<DefaultPlacement> cu{DefaultPlacement{}, n, c};
    const int f = cu.first();
    if (f != cu.scan(0))
      return false;
    if (cu.valid(f) && cu.scan(f + 1) != oproj_units(n))
      return false;
  }
  return true;
}
static_assert(closed_form_matches(96), "the closed-form unit of a CTA is the scan's (N = 96)");
static_assert(closed_form_matches(88), "the closed-form unit of a CTA is the scan's (N = 88)");
static_assert(closed_form_matches(104), "the closed-form unit of a CTA is the scan's (N = 104)");
static_assert(closed_form_matches(112), "the closed-form unit of a CTA is the scan's (N = 112)");
static_assert(closed_form_matches(120), "the closed-form unit of a CTA is the scan's (N = 120)");
static_assert(closed_form_matches(80),
              "the closed-form unit of a CTA is the scan's (N = 80: k1 = 56)");
static_assert(DefaultPlacement{}(128, 0, 0, 0) == 128 && closed_form_matches(128) &&
                  closed_form_matches(72),
              "the closed-form unit of a CTA is the scan's (one token group)");
template <class Place>
M3IA_OPROJ_HD constexpr CtaUnits<Place> cta_units(int n, int cta, Place place = Place{}) {
  return CtaUnits<Place>{place, n, cta};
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
// Worker runs of a round: one worker per CTA (all 384 threads), whose tasks of a round are
// kOwnerRunChunks consecutive chunks of one token (ia_tp7m_owner.cuh owner_worker: half-token runs,
// 148 per round). A policy value (numerics-neutral: a task's sum is its own). Round r takes the
// tasks of the 74 tokens 74 r .. 74 r + 73 (kGrid / 2 tokens, so that a round's runs fill the
// grid): N <= 74 (B = 9) is one round of these runs; N = 80 .. 128 (which would take two rounds of
// them) runs one round of balanced runs of ceil(16 N / 148) consecutive tasks instead (rounded up
// to an even count: ia_tp7m_owner.cuh owner_run_len, owner_run_cta).
constexpr int kOwnerRunChunks = kOwnerChunks / 2;                  // 8
constexpr int kOwnerRoundTokens = kGrid / 2;                       // 74
static_assert(kOwnerChunks % kOwnerRunChunks == 0 &&
                  kOwnerRoundTokens * (kOwnerChunks / kOwnerRunChunks) <= kGrid,
              "a round's runs have a CTA each");

} // namespace tp7m_oproj
} // namespace m3ia
