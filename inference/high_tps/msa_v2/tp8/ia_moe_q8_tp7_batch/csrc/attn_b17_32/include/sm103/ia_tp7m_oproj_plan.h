#pragma once
// Work tables of the output projection (OPROJ) and of the OWNER of the multi-request TP7 attention
// (ranks 1..7): the OPROJ units of a call, their placement on the CTAs, the order in which a CTA
// runs its units, the arrival counts of the O-image gate and of the pair line, and the OWNER tasks
// with their worker slots. Every value is a function of the call's token count N = 8 B alone (the
// same on every rank and CTA). Host and device (no CUDA intrinsics), so the host tests compile it.
// OPROJ unit (grp, tile, kh): the 128 output rows of Wo tile `tile` (< 56) over the K half kh of
// the O image (kh = 0: pages 0..7, kh = 1: pages 8..14 at every N; ia_unit_layout.h wo_unit) for
// the tokens of token group grp (kOprojGroupTokens tokens, the last group shorter). The two K
// halves of a (grp, tile) are a pair: the kh = 1 unit stores its FP32 partial into the panel buffer
// and arrives on the pair line (kCntOprojPair, word grp); the kh = 0 unit waits for its own kh = 1
// partner's per-tile pair tag (the layer kernel's opb paths, ia_tp7m_oproj.cuh pair_tag_rec; the
// counter model's 56 arrivals per group on the pair line are made as well), adds the partial in
// FP32 before the one bf16 rounding and forms the reduce-scatter records of the tile's owner.
// The wide calls (N = 136 / 144: one group, one wide unit per CTA) split that epilogue: the kh = 1
// unit stores its FP32 partial of tokens 0 .. kWideSplit - 1 = 95 (96) only and arrives on the pair
// line as above; the kh = 0 unit hands its FP32 accumulator of tokens 96 .. N - 1 to the kh = 1
// unit through the pair buffer and an epoch-tagged split record, and each unit forms the RS records
// of its own token range (ia_tp7m_oproj_phase.cuh, ia_tp7m_oproj.cuh wide_split_rec).
// Order invariant (deadlock freedom): a CTA runs its units in the canonical order (group ascending,
// inside a group every kh = 1 unit before every kh = 0 unit, tile ascending). A kh = 0 unit of
// group g waits only for kh = 1 units of group g; on its CTA it is preceded only by units of groups
// < g and by kh = 1 units of group g, which never wait for a pair. By induction on (g, kh = 1
// before kh = 0) every unit completes, for any placement. The placement below is a policy value
// (numerics-neutral: a unit's result depends on its own operands only); the order is not.
// Exception, the wide calls' split epilogue (N = 136 / 144, one wide unit per CTA): there a kh = 1
// unit also waits, for its partner kh = 0 unit's split record. Each wide unit publishes before its
// only wait (kh = 1: its pair arrivals after its MMAs; kh = 0: its split record after its MMAs),
// and its MMAs need only the O-image gate, so the two waits of a tile's pair cannot block each
// other and the CTA runs no other unit (no cycle).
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

// The placement (numerics-neutral, any placement is deadlock-free by the order invariant). The
// layer's items are placed statically (item k on CTA k mod kGrid, ia_tp7m_item.cuh), so with a
// second item round (kGrid < N G <= 2 kGrid) CTAs [f0, kGrid), f0 = N G - kGrid, hold one item and
// leave ITEM a round earlier than CTAs [0, f0). A token group whose items all lie in the first
// round (its O image is complete after it) is placed on those CTAs (canonical index q = 56 (1 - kh)
// + tile inside the group: CTA f0 + q mod (kGrid - f0)); a later group spreads over the grid
// starting at them (CTA (f0 + q) mod kGrid, at most one unit of the group per CTA). Without a
// second round: the default. Dense case (the nf = kGrid - f0 one-item CTAs would hold more than
// kEarlyCap units of a first-round group, N G > 240): a first-round group's units q < kEarlyCap nf
// go to the one-item CTAs (CTA f0 + q mod nf, at most kEarlyCap each), the others (kh = 0 units,
// after every kh = 1 unit of the group) to the two-item CTAs q - kEarlyCap nf (one each, after
// their second item); a later group goes to CTA (ov + late_swap(q)) mod kGrid, ov = 112 - kEarlyCap
// nf (the two-item CTAs without a first-round unit first, then the one-item CTAs; its kh = 0 units
// first, late_swap below), so no CTA runs more than kEarlyCap + 1 units.
struct ItemRoundPlacement {
  static constexpr int kMinOneItemCtas = 38; // at most 3 units of a first-round group per CTA
  static constexpr int kEarlyCap = 2;        // dense case: first-round units per one-item CTA
  M3IA_OPROJ_HD static constexpr bool active(int n) {
    return n * tp7m_policy::item_segments(n) > kGrid &&
           n * tp7m_policy::item_segments(n) <= 2 * kGrid - kMinOneItemCtas;
  }
  M3IA_OPROJ_HD static constexpr bool early(int n, int grp) {
    const int g = tp7m_policy::item_segments(n);
    return (group_tok0(grp) + group_tokens(n, grp) - 1) * g + g - 1 < kGrid;
  }
  M3IA_OPROJ_HD static constexpr bool dense(int n) {
    return (kGrid - (n * tp7m_policy::item_segments(n) - kGrid)) * kEarlyCap < kUnitsPerGroup;
  }
  // Non-dense case: the one-item CTAs f0 .. f0 + e - 1, e = max(0, 112 - nf), hold a second unit of
  // the first-round group (q >= nf); a later group starts past them, at CTA f0 + e (at f0 those
  // CTAs would run three units, the third a later-group kh = 1 unit that every kh = 0 unit of its
  // group waits for).
  M3IA_OPROJ_HD static constexpr int late_shift(int nf) {
    return kUnitsPerGroup > nf ? kUnitsPerGroup - nf : 0;
  }
  M3IA_OPROJ_HD constexpr int operator()(int n, int grp, int tile, int kh) const {
    if (!active(n))
      return DefaultPlacement{}(n, grp, tile, kh);
    const int f0 = n * tp7m_policy::item_segments(n) - kGrid, nf = kGrid - f0;
    const int q = (kKHalves - 1 - kh) * kTiles + tile;
    if (!dense(n))
      return early(n, grp) ? f0 + q % nf : (f0 + late_shift(nf) + q) % kGrid;
    const int cap = kEarlyCap * nf, ov = kUnitsPerGroup - cap;
    if (early(n, grp))
      return q < cap ? f0 + q % nf : q - cap;
    return (ov + late_swap(q)) % kGrid;
  }
  // Dense case, later group: its kh = 0 units on the CTAs ov .. ov + 55 (two-item CTAs: they start
  // after the second item round) and its kh = 1 units after them (the one-item CTAs among them hold
  // warm Wo pages): a kh = 0 unit of a one-item CTA does not wait for a kh = 1 partner that started
  // cold. The canonical index q = 56 (1 - kh) + tile maps to the CTA slot late_swap(q) = 56
  // kh + tile (an involution on [0, 112)).
  M3IA_OPROJ_HD static constexpr int late_swap(int q) {
    return q < kTiles ? q + kTiles : q - kTiles;
  }
};
static_assert(
    ItemRoundPlacement{}(136, 1, 55, 0) == DefaultPlacement{}(136, 1, 55, 0) &&
        !ItemRoundPlacement::dense(240) && ItemRoundPlacement::dense(248) &&
        ItemRoundPlacement::dense(256) && ItemRoundPlacement{}(256, 0, 0, 1) == 108 &&
        ItemRoundPlacement{}(256, 0, 23, 0) == 108 + 79 % 40 &&
        ItemRoundPlacement{}(256, 0, 24, 0) == 0 && ItemRoundPlacement{}(256, 0, 55, 0) == 31 &&
        ItemRoundPlacement{}(256, 1, 0, 1) == 32 + 56 &&
        ItemRoundPlacement{}(256, 1, 55, 0) == 32 + 55 &&
        ItemRoundPlacement{}(232, 0, 55, 0) == 84 + 111 % 64 &&
        ItemRoundPlacement{}(232, 1, 0, 1) == 132 && ItemRoundPlacement{}(232, 1, 16, 1) == 0 &&
        ItemRoundPlacement{}(192, 0, 0, 0) == 44 + 56 && ItemRoundPlacement{}(192, 1, 0, 1) == 52 &&
        ItemRoundPlacement{}(192, 1, 55, 0) == 15 && ItemRoundPlacement{}(152, 1, 0, 1) == 4 + 0,
    "item-round placement");

// The units of CTA cta in the canonical order, enumerated directly for the two placements of the
// layer kernel (no scan over the call's 112 G positions per CTA): the CTA's canonical positions in
// ascending order; first(), then next(prev) until !valid, the same walk on the producer and the
// consumer side.
struct CtaUnitList {
  static constexpr int kMax = 8;
  int n, count;
  int pos[kMax];
  M3IA_OPROJ_HD constexpr int first() const { return count > 0 ? pos[0] : oproj_units(n); }
  M3IA_OPROJ_HD constexpr int next(int p) const {
    int r = oproj_units(n);
    for (int i = kMax - 1; i >= 0; --i)
      if (i < count && pos[i] > p)
        r = pos[i];
    return r;
  }
  M3IA_OPROJ_HD constexpr bool valid(int p) const { return p < oproj_units(n); }
};
// Default: unit u = 112 grp + r (r = 2 tile + kh) on CTA u mod 148, i.e. per group at most the r =
// (cta - 112 grp) mod 148 below 112.
M3IA_OPROJ_HD constexpr CtaUnitList cta_units(int n, int cta, DefaultPlacement) {
  CtaUnitList l{n, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
  for (int g = 0; g < oproj_groups(n); ++g) {
    const int r = ((cta - kUnitsPerGroup * g) % kGrid + kGrid) % kGrid;
    if (r < kUnitsPerGroup && l.count < CtaUnitList::kMax)
      l.pos[l.count++] = unit_position(g, r / kKHalves, r % kKHalves);
  }
  return l;
}
// Item rounds: a first-round group's canonical indices q = cta - f0 + nf i (cta >= f0), a later
// group's q = (cta - f0) mod 148, each below 112. Dense case: a first-round group's q = cta - f0 +
// nf i < kEarlyCap nf (cta >= f0) or q = kEarlyCap nf + cta (cta < f0), a later group's q =
// late_swap((cta - ov) mod 148).
M3IA_OPROJ_HD constexpr CtaUnitList cta_units(int n, int cta, ItemRoundPlacement) {
  if (!ItemRoundPlacement::active(n))
    return cta_units(n, cta, DefaultPlacement{});
  const int f0 = n * tp7m_policy::item_segments(n) - kGrid, nf = kGrid - f0;
  const bool dense = ItemRoundPlacement::dense(n);
  const int cap = dense ? ItemRoundPlacement::kEarlyCap * nf : kUnitsPerGroup;
  const int lbase = dense ? kUnitsPerGroup - cap : f0 + ItemRoundPlacement::late_shift(nf);
  CtaUnitList l{n, 0, {0, 0, 0, 0, 0, 0, 0, 0}};
  for (int g = 0; g < oproj_groups(n); ++g) {
    if (ItemRoundPlacement::early(n, g)) {
      if (cta >= f0) {
        for (int q = cta - f0; q < kUnitsPerGroup && q < cap && l.count < CtaUnitList::kMax;
             q += nf)
          l.pos[l.count++] = kUnitsPerGroup * g + q;
      } else if (dense && cap + cta < kUnitsPerGroup && l.count < CtaUnitList::kMax) {
        l.pos[l.count++] = kUnitsPerGroup * g + cap + cta;
      }
    } else {
      const int qs = ((cta - lbase) % kGrid + kGrid) % kGrid; // dense: the CTA slot of late_swap(q)
      if (qs < kUnitsPerGroup && l.count < CtaUnitList::kMax)
        l.pos[l.count++] = kUnitsPerGroup * g + (dense ? ItemRoundPlacement::late_swap(qs) : qs);
    }
  }
  return l;
}
// (The direct lists equal the lists of a scan of the canonical positions through the placement,
// unit for unit and in order, on every CTA for every N = 136 .. 256 of the segment and both
// placements: checked offline; the full constexpr proof exceeds the front end's evaluation limits.)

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
// first slot s0 takes tasks s0 + r S .. + G - 1 of round r, S and G the round stride and the tasks
// per round of its kind (ia_tp7m_owner.cuh owner_worker_range). A policy value (numerics-neutral:
// a task's sum is its own). N > 144: the producer workers take tasks 0 .. kOwnerRoundSlots - 1 =
// 1,775 (0 .. 1,183 for N > 208, owner_big_split) in rounds of kGrid kOwnerProdTasks = 592 (s0 =
// 4 c on CTA c), the consumer workers the rest in one round (G = kOwnerConsTasks = 8 each; N >
// 208: 16 each, the producer workers the tasks past that round in one more round of 592). The
// wide calls (N = 136 / 144): one round of 14 CTA-major slots per CTA (producer 4, consumer 10:
// ia_tp7m_owner.cuh kOwnerCtaSlotsW), which holds all 14 N tasks. kOwnerRoundSlots = kGrid
// kOwnerCtaSlots (148 x 12) is the N > 144 producers' range and the consumers' base.
constexpr int kOwnerProdTasks = 4; // per producer worker and round (592 tasks per round)
constexpr int kOwnerConsTasks = 8;
constexpr int kOwnerCtaSlots = kOwnerProdTasks + kOwnerConsTasks; // 12
constexpr int kOwnerRoundSlots = kGrid * kOwnerCtaSlots;          // 1,776 (148 x 12)

} // namespace tp7m_oproj
} // namespace m3ia
