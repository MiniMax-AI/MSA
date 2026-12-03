#pragma once
// Work tables of the output projection (OPROJ) and of the OWNER of the multi-request TP7 attention
// (ranks 1..7): the OPROJ units of a call, their placement on the CTAs, the order in which a CTA
// runs its units, the arrival counts of the O-image gate and of the pair line, and the OWNER tasks
// with their worker slots. Every value is a function of the call's token count N = 8 B alone (the
// same on every rank and CTA). Host and device (no CUDA intrinsics), so the host tests compile it.
// OPROJ unit: (grp, tile), the 128 output rows of Wo tile `tile` (< 56) over the whole K of the O
// image (the tile's 15 pages) for the tokens of token group grp (kOprojGroupTokens tokens, the last
// group shorter); it forms the reduce-scatter records of the tile's owner and arrives once on the
// pair line (kCntOprojPair, word grp: the ABI's 56 arrivals per group and call). No unit waits for
// another unit: a unit waits only for its group's O-image gate, so every unit completes for any
// placement and order (deadlock freedom). The placement below is a policy value (numerics-neutral:
// a unit's result depends on its own operands only).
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
constexpr int kGroupTokens = tp7m_policy::kOprojGroupTokens;
constexpr int kMaxGroups = tp7m_policy::kMaxTokens / kGroupTokens;
static_assert(kTiles == 56 && kGroupTokens % 16 == 0 && kGroupTokens <= unit_geom::kPassTokens &&
                  kMaxGroups <= 32,
              "OPROJ units: 56 tiles per token group; a group is one unit pass; the groups' words "
              "fit one counter line");

M3IA_OPROJ_HD constexpr int oproj_groups(int n) { return tp7m_policy::oproj_groups(n); }
// OPROJ units: one unit per (group, tile) over all 15 Wo pages of the tile, the whole K = 3840 in
// one unit (no K-half partial across units, no pair wait: no unit waits for another unit, so the
// units' latencies do not chain through the pair lines); every pair word gets its 56 arrivals per
// call (one per (group, tile): the ABI's oproj_pair_arrivals). Numerics: per output row two FP32
// tensor core accumulation chains over the active K32 steps (96 + 6 ta of the 120: the inactive
// tail head slots hold zero codes and are not issued, ia_tp7m_oproj.cuh unit_kspan), pages 0..7
// (64 steps) and pages 8.. (at most 56), added RN(acc0 + acc1) and rounded once to bf16 (cvt.rn)
// for the RS records.
constexpr int kGroupUnits = kTiles; // units per token group
M3IA_OPROJ_HD constexpr int group_tok0(int grp) { return grp * kGroupTokens; }
M3IA_OPROJ_HD constexpr int group_tokens(int n, int grp) {
  return n - grp * kGroupTokens < kGroupTokens ? n - grp * kGroupTokens : kGroupTokens;
}
M3IA_OPROJ_HD constexpr int oproj_units(int n) { return kGroupUnits * oproj_groups(n); }

// Arrivals per call (the targets are these times the use count of the call's counter set): O-image
// gate (kCntOImage, word grp): one per token of the group (the writers of the O image); pair line
// (kCntOprojPair, word grp): one per unit of the group (56).
M3IA_OPROJ_HD constexpr uint32_t o_image_group_arrivals(int n, int grp) {
  return uint32_t(group_tokens(n, grp));
}
M3IA_OPROJ_HD constexpr uint32_t pair_group_arrivals() { return uint32_t(kTiles); }

// ---- units, positions and placement ----
struct OprojUnit {
  int grp, tile, kh;
};

// ---- the call's unit order (the layer kernel's placement and per-CTA order; policy,
//   numerics-neutral) ----
// ITEM model (the policy's estimate, not a guarantee): the items are claimed in token order, kGrid
// at a time per round, so the K = kGrid - (N mod kGrid) CTAs with floor(N / kGrid) items leave the
// items about one item duration before the others (N mod kGrid != 0), in ITEM finish rank order
// (ranks 0 .. K - 1 first), and a token group whose tokens all lie in the complete rounds (an
// early group) has its O image before the first CTAs leave; the other groups only when the last
// items end. The unit order is the groups' units in turn, early groups first, tiles ascending
// (unit_at_order); the placement is the level water-filling below (cta_order), which gives the
// early groups' units to the CTAs that leave the items first and spreads the late ones so that
// every CTA's modelled finish is as early as the list schedule allows; at N = 264 .. 288, 304 ..
// 392 and 448 .. 512 the lists it forms are the round robin over the ITEM finish ranks (the k-th
// unit of rank r at position r + kGrid k) with the short group spread over the ranks expected to
// be free first (spot checks below). Deadlock freedom: no unit waits for another unit.
// Wo pages of a CTA's first kOprojL2PrefetchUnits units in its order, prefetched into L2 by the
// ITEM producer at the CTA's failed claim (its finish rank is then known), at most the unit's first
// kOprojL2PrefetchPagesEarly / Late pages by finish rank (ia_tp7m_item.cuh; the prefetch competes
// with the CTA's last item's K gathers, so it covers one unit and not all of its 15 pages). A
// policy value (scheduling only).
constexpr int kOprojL2PrefetchUnits = 1;
M3IA_OPROJ_HD constexpr int early_cluster(int n) {
  return n % kGrid == 0 ? kGrid : kGrid - n % kGrid;
}
// The order's units: the token groups in turn (early groups first), tiles ascending; kh = 0 stands
// for the whole K. The short last group's units take the last positions, the last batch of the
// placement's water-filling (cta_order), so each CTA runs them after its full units; the placement
// puts them on the ranks whose modelled free time is earliest (the ranks without a full unit, the
// early ranks with one, two short units on one rank where that finishes before a full unit and a
// short one).
M3IA_OPROJ_HD constexpr OprojUnit unit_at_order(int, int i) {
  return OprojUnit{i / kTiles, i % kTiles, 0};
}
// Placement of the units (position p = 56 v + tile of the identity order unit_at_order, v = the
// token group, the short last group's units last): level water-filling, a list schedule by
// earliest finish over a model of the call that depends on N alone. A policy value
// (numerics-neutral: a unit's result depends on its own operands). The model (time unit: one full
// unit = kUnitCostFull): an item lasts one full unit; claim c is token c in item
// round c / kGrid, so the E = early_cluster(N) CTAs of finish ranks 0 .. E - 1 leave the items at R
// = N / kGrid and the others at R + 1 (every CTA at R when kGrid divides N); the O-image gate of
// group g opens when the round of its last token ends; a full unit costs kUnitCostFull, a short
// unit of t tokens kUnitCostFull / 2 + t (it streams the same 15 Wo pages and t / 128 of the O
// image: about 0.5 + t / 256 of a full unit). The ranks with the same modelled free time form a
// level, a FIFO in rank order (at the start the early ranks, then the late ones). The groups' units
// are placed group after group, tiles ascending: each step takes the level whose ranks finish a
// unit of the group first (max(free, gate) + cost; ties: the earlier free time), gives its first j
// = min(units left, its size) ranks the next j tiles in FIFO order and appends them, in that order,
// to the level of their new free time. Every unit has exactly one rank and each rank's positions
// ascend (groups in order, tiles ascending inside a group; order_plan_valid), so a CTA runs its
// units in gate order; no unit waits for another unit (whole K: no pair dependency) and the gates
// depend on the items only, so every placement and order completes (deadlock freedom). At N = 296
// the short units go two per rank to the 36 ranks without a full unit; at N = 400 .. 440 no late
// rank holds more than two units. Every finish rank's list is formed once per call under PROJ (the
// PROJ-time QKFIN workers store cta_order(N, r).packed for every r < kGrid into a shared table);
// ITEM tile warp 9 reads its rank's entry at the CTA's failed claim and keeps it packed in shared
// memory (CtaOrder::packed: position k in byte k, 0xff past the last) for oproj_first_pages and
// phase_oproj (cta_order_of).
constexpr int kUnitCostFull = 256;
// levels the simulation keeps; order_plans_valid checks <= 4 for N = 264 .. 512 (order_sim holds at
// most 3 levels at once, 2 at N = 304 .. 328, 384, 424 and 512)
constexpr int kOrderLevels = 4;
constexpr int kRankUnitsMax = 4; // positions a packed order holds (checked <= 4; at most 3 per
                                 // rank, 3 only at N = 392 .. 416)
static_assert(kMaxGroups * kTiles <= 255 && kRankUnitsMax * 8 <= 32,
              "a position fits a byte of the packed order");
struct CtaOrder {
  uint32_t packed; // position k (< 224) in byte k; 0xff: none
  int units;       // the call's unit count (the invalid position)
  M3IA_OPROJ_HD constexpr int pos(int k) const {
    const uint32_t p = k < kRankUnitsMax ? (packed >> (8 * k)) & 0xffu : 0xffu;
    return p == 0xffu ? units : int(p);
  }
  M3IA_OPROJ_HD constexpr bool valid(int p) const { return p < units; }
};
// The order of a published list (CtaOrder::packed of cta_order).
M3IA_OPROJ_HD constexpr CtaOrder cta_order_of(int n, uint32_t packed) {
  return CtaOrder{packed, oproj_units(n)};
}
// The simulation for finish rank `rank` (the same steps on every CTA; only the rank's own level and
// FIFO position are followed); ok = false when it would need more levels or positions than it keeps
// (never for N = 264 .. 512). The level arrays are indexed by unrolled loop counters only
// (registers on the device).
M3IA_OPROJ_HD constexpr CtaOrder order_sim(int n, int rank, bool &ok) {
  const int rem = n % kGrid, early = rem == 0 ? kGrid : kGrid - rem, rounds = n / kGrid;
  int lt[kOrderLevels] = {}, lc[kOrderLevels] = {};
  lt[0] = rounds * kUnitCostFull;
  lc[0] = early;
  lt[1] = (rounds + 1) * kUnitCostFull;
  lc[1] = kGrid - early;
  int my_l = rank < early ? 0 : 1, my_p = rank < early ? rank : rank - early;
  uint32_t packed = 0xffffffffu;
  int cnt = 0;
  const int groups = oproj_groups(n);
  for (int g = 0; g < groups; ++g) {
    const int tok = group_tokens(n, g);
    const int gate = ((group_tok0(g) + tok - 1) / kGrid + 1) * kUnitCostFull;
    const int cost = tok == kGroupTokens ? kUnitCostFull : kUnitCostFull / 2 + tok;
    int left = kTiles, t0 = 0;
    while (left > 0) {
      // the level whose ranks finish the next unit first (ties: the earlier free time)
      int b = -1, bt = 0, bc = 0, bf = 0;
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l) {
        const int f = (lt[l] > gate ? lt[l] : gate) + cost;
        if (lc[l] > 0 && (b < 0 || f < bf || (f == bf && lt[l] < bt))) {
          b = l;
          bt = lt[l];
          bc = lc[l];
          bf = f;
        }
      }
      const int j = left < bc ? left : bc;
      // the taken ranks' new level: the level of free time bf, else an empty one other than b
      int d = -1, dc = 0;
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l)
        if (d < 0 && lc[l] > 0 && lt[l] == bf) {
          d = l;
          dc = lc[l];
        }
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l)
        if (d < 0 && lc[l] == 0 && l != b)
          d = l;
      if (b < 0 || d < 0) {
        ok = false;
        return CtaOrder{0xffffffffu, oproj_units(n)};
      }
      if (my_l == b) {
        if (my_p < j) {
          if (cnt >= kRankUnitsMax) {
            ok = false;
            return CtaOrder{0xffffffffu, oproj_units(n)};
          }
          packed =
              (packed & ~(0xffu << (8 * cnt))) | (uint32_t(g * kTiles + t0 + my_p) << (8 * cnt));
          ++cnt;
          my_l = d;
          my_p += dc;
        } else {
          my_p -= j;
        }
      }
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l) {
        if (l == b)
          lc[l] -= j;
        if (l == d) {
          lt[l] = bf;
          lc[l] += j;
        }
      }
      t0 += j;
      left -= j;
    }
  }
  return CtaOrder{packed, oproj_units(n)};
}
M3IA_OPROJ_HD constexpr CtaOrder cta_order(int n, int rank) {
  bool ok = true;
  return order_sim(n, rank, ok);
}
// order_sim split: its rank-independent level arithmetic once into a step log (order_log), then
// each rank's FIFO walk over the log (order_replay, order_sim's rank-tracking lines): == cta_order
// (order_log_valid).
struct OrderStep {
  int8_t b, d;   // the taking level, the destination level
  uint8_t g, t0; // the group and its first tile of the step
  int16_t j, dc; // the units taken, the destination level's count before the move
};
constexpr int kOrderLogSteps = 16; // (order_log uses at most 7 at N = 264 .. 512)
// The level arithmetic of order_sim for n: the steps into log[0 .. count), the count (-1 when
// order_sim would fail).
M3IA_OPROJ_HD constexpr int order_log(int n, OrderStep *log) {
  const int rem = n % kGrid, early = rem == 0 ? kGrid : kGrid - rem, rounds = n / kGrid;
  int lt[kOrderLevels] = {}, lc[kOrderLevels] = {};
  lt[0] = rounds * kUnitCostFull;
  lc[0] = early;
  lt[1] = (rounds + 1) * kUnitCostFull;
  lc[1] = kGrid - early;
  int steps = 0;
  const int groups = oproj_groups(n);
  for (int g = 0; g < groups; ++g) {
    const int tok = group_tokens(n, g);
    const int gate = ((group_tok0(g) + tok - 1) / kGrid + 1) * kUnitCostFull;
    const int cost = tok == kGroupTokens ? kUnitCostFull : kUnitCostFull / 2 + tok;
    int left = kTiles, t0 = 0;
    while (left > 0) {
      int b = -1, bt = 0, bc = 0, bf = 0;
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l) {
        const int f = (lt[l] > gate ? lt[l] : gate) + cost;
        if (lc[l] > 0 && (b < 0 || f < bf || (f == bf && lt[l] < bt))) {
          b = l;
          bt = lt[l];
          bc = lc[l];
          bf = f;
        }
      }
      const int j = left < bc ? left : bc;
      int d = -1, dc = 0;
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l)
        if (d < 0 && lc[l] > 0 && lt[l] == bf) {
          d = l;
          dc = lc[l];
        }
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l)
        if (d < 0 && lc[l] == 0 && l != b)
          d = l;
      if (b < 0 || d < 0 || steps >= kOrderLogSteps)
        return -1;
      log[steps] =
          OrderStep{int8_t(b), int8_t(d), uint8_t(g), uint8_t(t0), int16_t(j), int16_t(dc)};
      ++steps;
#pragma unroll
      for (int l = 0; l < kOrderLevels; ++l) {
        if (l == b)
          lc[l] -= j;
        if (l == d) {
          lt[l] = bf;
          lc[l] += j;
        }
      }
      t0 += j;
      left -= j;
    }
  }
  return steps;
}
// order_sim's rank-tracking lines over a log of order_log(n): rank's list (packed as order_sim's;
// 0xffffffff when the rank would take more than kRankUnitsMax positions, which order_log_valid
// excludes)
M3IA_OPROJ_HD constexpr CtaOrder order_replay(int n, int rank, const OrderStep *log, int steps) {
  const int rem = n % kGrid, early = rem == 0 ? kGrid : kGrid - rem;
  int my_l = rank < early ? 0 : 1, my_p = rank < early ? rank : rank - early;
  uint32_t packed = 0xffffffffu;
  int cnt = 0;
  for (int s = 0; s < steps; ++s) {
    const OrderStep st = log[s];
    if (my_l == st.b) {
      if (my_p < st.j) {
        if (cnt >= kRankUnitsMax)
          return CtaOrder{0xffffffffu, oproj_units(n)};
        packed = (packed & ~(0xffu << (8 * cnt))) |
                 (uint32_t(st.g * kTiles + st.t0 + my_p) << (8 * cnt));
        ++cnt;
        my_l = st.d;
        my_p += st.dc;
      } else {
        my_p -= st.j;
      }
    }
  }
  return CtaOrder{packed, oproj_units(n)};
}
M3IA_OPROJ_HD constexpr bool order_log_valid() {
  for (int n = tp7m_policy::kNMin; n <= tp7m_policy::kNMax; n += 8) {
    OrderStep log[kOrderLogSteps] = {};
    const int steps = order_log(n, log);
    if (steps < 0)
      return false;
    for (int r = 0; r < kGrid; ++r)
      if (order_replay(n, r, log, steps).packed != cta_order(n, r).packed)
        return false;
  }
  return true;
}
static_assert(order_log_valid(),
              "the logged level steps and each rank's replay give cta_order at every N and rank");
// Every unit of the call has exactly one rank, each rank's positions ascend, the simulation fits
// its arrays.
M3IA_OPROJ_HD constexpr bool order_plan_valid(int n) {
  bool hit[kMaxGroups * kTiles] = {};
  int count = 0;
  for (int r = 0; r < kGrid; ++r) {
    bool ok = true;
    const CtaOrder o = order_sim(n, r, ok);
    if (!ok)
      return false;
    int prev = -1;
    for (int k = 0; o.valid(o.pos(k)); ++k) {
      const int p = o.pos(k);
      if (p <= prev || hit[p])
        return false;
      hit[p] = true;
      prev = p;
      ++count;
    }
  }
  return count == oproj_units(n);
}
M3IA_OPROJ_HD constexpr bool order_plans_valid(int n0, int n1) {
  for (int n = n0; n <= n1; n += tp7m_policy::kTokPerReq)
    if (!order_plan_valid(n))
      return false;
  return true;
}
static_assert(order_plans_valid(tp7m_policy::kNMin,
                                (tp7m_policy::kNMin + tp7m_policy::kNMax) / 2 / 8 * 8) &&
                  order_plans_valid((tp7m_policy::kNMin + tp7m_policy::kNMax) / 2 / 8 * 8 + 8,
                                    tp7m_policy::kNMax),
              "OPROJ placement: every unit of every N of the instance runs once, each CTA's "
              "positions ascend");
// Spot checks of the placement (position = 56 v + tile): N = 264 / 384 / 392 / 512 (B = 33 / 48 /
// 49 / 64), round robin lists over the finish ranks; N = 296: no rank holds a full unit and a short
// one; N = 440: two units per rank at most.
static_assert(
    cta_order(264, 0).pos(0) == 0 && cta_order(264, 0).pos(1) == 148 &&
        cta_order(264, 19).pos(1) == 167 && cta_order(264, 20).pos(1) == oproj_units(264) &&
        cta_order(264, 112).pos(0) == 112 && cta_order(384, 0).pos(1) == 148 &&
        cta_order(384, 20).pos(1) == oproj_units(384) && cta_order(392, 20).pos(1) == 168 &&
        cta_order(392, 20).pos(2) == 200 && cta_order(392, 44).pos(1) == 192 &&
        cta_order(392, 52).pos(1) == oproj_units(392) && cta_order(512, 5).pos(1) == kGrid + 5 &&
        cta_order(512, 75).pos(1) == 223 && cta_order(512, 76).pos(1) == oproj_units(512) &&
        cta_order(296, 0).pos(1) == oproj_units(296) && cta_order(296, 112).pos(1) == 148 &&
        cta_order(296, 132).pos(1) == oproj_units(296) && cta_order(440, 4).pos(1) == 152 &&
        cta_order(440, 4).pos(2) == oproj_units(440),
    "the placement at N = 264 / 384 / 392 / 512 (round robin lists), 296 and 440");
// The unit order is a permutation of the units: every group's tiles once, kh = 0 (the placement:
// order_plans_valid).
M3IA_OPROJ_HD constexpr bool order_valid(int n) {
  const int groups = oproj_groups(n);
  int seen[kMaxGroups * 2] = {};
  for (int i = 0; i < oproj_units(n); ++i) {
    const OprojUnit u = unit_at_order(n, i);
    if (u.grp < 0 || u.grp >= groups || u.tile != i % kTiles || (u.kh != 0 && u.kh != 1))
      return false;
    if (u.kh != 0)
      return false;
    if (u.tile == 0)
      ++seen[2 * u.grp];
  }
  for (int g = 0; g < 2 * groups; ++g)
    if (seen[g] != ((g & 1) ? 0 : 1))
      return false;
  return true;
}
static_assert(order_valid(16) && order_valid(128) && order_valid(136) && order_valid(264) &&
                  order_valid(296) && order_valid(384) && order_valid(392) && order_valid(512) &&
                  early_cluster(512) == 80 && order_valid(272) && order_valid(400) &&
                  order_valid(504) && order_valid(280) && order_valid(336) && order_valid(376) &&
                  order_valid(408) && order_valid(440) && order_valid(456) && order_valid(488) &&
                  order_valid(400) && order_valid(416) && order_valid(424),
              "the OPROJ unit order: a permutation of the units");

// The Wo unit pages of a unit: the tile's 15 pages.
M3IA_OPROJ_HD constexpr unit_geom::UnitPages unit_wo_pages(const OprojUnit &u) {
  return unit_geom::UnitPages{u.tile, 0, unit_geom::kWoPages};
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
// Workers: every CTA runs one producer worker (128 threads: round 0 only, kOwnerProdTasks tasks per
// round) and then the later rounds (kOwnerConsTasks tasks per round) on all 384 threads, the
// producer threads joining after their round 0 (ia_tp7m_owner.cuh owner_run_joint). A policy value
// (numerics-neutral: a task's sum is its own). Round 0 runs as producer rounds of six tasks per CTA
// (owner_round0_rounds below), and every later round is the joint worker's alone, kOwnerConsTasks =
// 20 tasks per CTA (220 pair threads; 20 x 96 publications and 20 x 32 attn_out pairs). The full
// rounds take the worker's publication plan (PubPlan, destination-major, five publications per
// thread); the rounds per finish rank are q or q + 1 of the NR = ceil(J / kOwnerConsTasks) rounds
// (owner_joint_range, J = 14 N - owner_round_slots(N)). 24 and more tasks would need more pair
// threads than the 256 consumer threads (owner_run_joint's static_assert).
constexpr int kOwnerProdTasks = 6;       // producer worker: tasks per round at most (its slab)
constexpr int kOwnerConsTasks = 20;      // joint worker: tasks per later round
constexpr int kOwnerRound0MaxRounds = 3; // producer rounds of round 0 at most
constexpr int kOwnerRound0MaxPerCta = kOwnerRound0MaxRounds * kOwnerProdTasks; // 18
constexpr int kOwnerRoundSlotsMax = kGrid * kOwnerRound0MaxPerCta;             // 2,664
// round 0's producer rounds per CTA: one per 128-token group whose items all precede the call's
// last item round (G = 1: item = token; the last round starts at item kGrid ((N - 1) / kGrid)), at
// most kOwnerRound0MaxRounds, and none when at most one group precedes it. Round 0 covers the
// call's first tokens, whose groups' OPROJ units (and RS records) the CTAs finishing their items
// early run during the last item round; a round-0 task of a group that completes only with the last
// round makes the producer worker wait for RS records while the joint rounds cannot start. N = 264
// .. 296 (one such group: the early cluster, kGrid - N mod kGrid <= 32 CTAs at N = 264 .. 288 and
// none at N = 296, cannot run that group's 56 units before the last round ends): no round 0, the
// joint rounds take every task; N = 304 .. 440: two rounds (1,776 tasks); N = 448 .. 512: three (18
// tasks per CTA). A function of N alone.
M3IA_OPROJ_HD constexpr int owner_round0_rounds(int n) {
  const int full =
      (kGrid * ((n - 1) / kGrid)) / kGroupTokens; // the groups complete before the last item round
  return full <= 1 ? 0 : (full > kOwnerRound0MaxRounds ? kOwnerRound0MaxRounds : full);
}
M3IA_OPROJ_HD constexpr int owner_round0_per_cta(int n) {
  return kOwnerProdTasks * owner_round0_rounds(n);
}
M3IA_OPROJ_HD constexpr int owner_round_slots(int n) { return kGrid * owner_round0_per_cta(n); }
static_assert(
    owner_round0_rounds(264) == 0 && owner_round0_rounds(296) == 0 &&
        owner_round0_rounds(304) == 2 && owner_round0_rounds(384) == 2 &&
        owner_round0_rounds(392) == 2 && owner_round0_rounds(440) == 2 &&
        owner_round0_rounds(448) == 3 && owner_round0_rounds(512) == 3,
    "no round 0 at N = 264 .. 296, two producer rounds at N = 304 .. 440, three at N = 448 .. 512");
// A slot past every call's tasks: a worker's next slot after its last round (its loop ends).
constexpr int kOwnerNoSlot = 1 << 30;
// Round 0 (tasks 0 .. owner_round_slots(N) - 1: the call's first tokens, whose RS records are
// complete first) belongs to the producer workers alone: CTA c's producer worker takes tasks r c ..
// r c + r - 1 (r = owner_round0_per_cta(N): 0, 12 or 18) in rounds of six, then ends (r = 0: no
// slot, kOwnerNoSlot; the worker runs no round and its threads go on to the joint rounds). The
// producer worker starts once its warps issued the CTA's OPROJ pages, the joint worker only after
// the CTA's OPROJ units, so the first tokens' all-gather records leave during the last units' MMAs.
static_assert(kOwnerRound0MaxPerCta % kOwnerProdTasks == 0,
              "round 0: whole producer rounds per CTA");
M3IA_OPROJ_HD constexpr int owner_prod_slot0(int n, int cta) {
  return owner_round0_per_cta(n) == 0 ? kOwnerNoSlot
                                      : owner_round0_per_cta(n) * cta; // no round 0: no slot
}
M3IA_OPROJ_HD constexpr int owner_prod_next(int n, int cta, int k) {
  return k - owner_round0_per_cta(n) * cta < owner_round0_per_cta(n) - kOwnerProdTasks
             ? k + kOwnerProdTasks
             : kOwnerNoSlot;
}
M3IA_OPROJ_HD constexpr int owner_prod_size(int) { return kOwnerProdTasks; }
// The later rounds by ITEM finish rank: the tasks past round 0 ([owner_round_slots(N), 14 N), token
// order) form NR = ceil((14 N - owner_round_slots(N)) / kOwnerConsTasks) rounds of kOwnerConsTasks
// tasks (the last one short); finish rank r takes the contiguous run of rounds [b(o), b(o + 1)) of
// its OWNER order o = owner_order(N, r) (below), b(o) = o q + min(o, NR mod kGrid), q = NR /
// kGrid. Every CTA runs q or q + 1 later rounds, the extra rounds on the ranks that left the items
// first, and the earlier tokens
// (whose groups' OPROJ units, hence RS records, complete first) on the earlier ranks; the last
// ranks to leave the items (whose OPROJ units end last) take the call's last tokens. A function of
// N and the finish rank (a permutation of 0 .. kGrid - 1 over the CTAs: every CTA's planner fails
// exactly one claim).
struct OwnerRange {
  int lo, hi;
};
// The OWNER order of a finish rank: the early-cluster ranks that the OPROJ placement leaves
// without a unit after the call's last item round first, then the other ranks in rank order.
// Placement model (cta_order's): the early cluster E takes E units of the groups complete after the
// full item rounds, every later unit (the rest of those groups and the groups of the last round)
// goes to the E' = kGrid - E late ranks first and then to the early ranks in ascending order, so
// the early ranks [E - idle, E) have none, idle = E - (tail units - E') (0 when that is negative).
// They take the first runs (the first tokens) and the extra rounds of owner_range_of_order. N = 264
// / 384 / 392 / 512: idle 12 / 40 / 0 / 4.
M3IA_OPROJ_HD constexpr int owner_idle_early(int n) {
  const int e = early_cluster(n), full = kGrid * (n / kGrid);
  int ue = 0, ul = 0;
  for (int g = 0; g < oproj_groups(n); ++g)
    if (group_tok0(g) + group_tokens(n, g) - 1 < full)
      ue += kTiles;
    else
      ul += kTiles;
  const int tail = ul + (ue > e ? ue - e : 0);
  const int used = tail > kGrid - e ? tail - (kGrid - e) : 0;
  return used >= e ? 0 : e - used;
}
M3IA_OPROJ_HD constexpr int owner_order(int n, int rank) {
  const int e = early_cluster(n), idle = owner_idle_early(n);
  return rank >= e ? rank : (rank >= e - idle ? rank - (e - idle) : rank + idle);
}
static_assert(owner_idle_early(384) == 40 && owner_idle_early(512) == 4 &&
                  owner_idle_early(264) == 12 && owner_idle_early(392) == 0 &&
                  owner_order(384, 20) == 0 && owner_order(384, 0) == 40 &&
                  owner_order(384, 60) == 60 && owner_order(392, 7) == 7,
              "the OWNER order: the idle early ranks first (N = 264 / 384 / 392 / 512)");
M3IA_OPROJ_HD constexpr OwnerRange owner_range_of_order(int n, int rank);
M3IA_OPROJ_HD constexpr OwnerRange owner_joint_range(int n, int rank) {
  return owner_range_of_order(n, owner_order(n, rank));
}
M3IA_OPROJ_HD constexpr OwnerRange owner_range_of_order(int n, int rank) {
  const int slots = owner_round_slots(n), tasks = owner_tasks(n),
            j = tasks > slots ? tasks - slots : 0;
  const int nr = (j + kOwnerConsTasks - 1) / kOwnerConsTasks, q = nr / kGrid, rem = nr % kGrid;
  const int b0 = rank * q + (rank < rem ? rank : rem),
            b1 = (rank + 1) * q + (rank + 1 < rem ? rank + 1 : rem);
  const int lo = slots + kOwnerConsTasks * b0, hi = slots + kOwnerConsTasks * b1;
  return OwnerRange{lo < tasks ? lo : tasks, hi < tasks ? hi : tasks};
}
// Every task of every N of the instance in exactly one round: the producer workers' round 0 covers
// [0, owner_round_slots(N)) (0, 12 or 18 per CTA), and the finish ranks' runs tile
// [owner_round_slots(N), 14 N) in rank order.
M3IA_OPROJ_HD constexpr bool owner_slots_partition() {
  for (int n = tp7m_policy::kNMin; n <= tp7m_policy::kNMax; n += tp7m_policy::kTokPerReq) {
    const int slots = owner_round_slots(n);
    if (slots > kOwnerRoundSlotsMax || slots > owner_tasks(n))
      return false;
    int seen[kOwnerRoundSlotsMax] = {};
    for (int c = 0; c < kGrid; ++c)
      for (int k = owner_prod_slot0(n, c); k < slots; k = owner_prod_next(n, c, k))
        for (int i = 0; i < owner_prod_size(k); ++i)
          ++seen[k + i];
    for (int k = 0; k < slots; ++k)
      if (seen[k] != 1)
        return false;
  }
  for (int n = tp7m_policy::kNMin; n <= tp7m_policy::kNMax; n += tp7m_policy::kTokPerReq) {
    int next = owner_round_slots(n);
    bool hit[kGrid] = {};
    for (int r = 0; r < kGrid; ++r) {
      const int ord = owner_order(n, r);
      if (ord < 0 || ord >= kGrid || hit[ord])
        return false;
      hit[ord] = true;
    }
    for (int r = 0; r < kGrid; ++r) {
      const OwnerRange o = owner_range_of_order(n, r);
      if (o.lo != next || o.hi < o.lo ||
          o.hi - o.lo > kOwnerConsTasks * (owner_tasks(n) / (kGrid * kOwnerConsTasks) + 2))
        return false;
      next = o.hi;
    }
    if (next != owner_tasks(n))
      return false;
  }
  return true;
}
static_assert(owner_slots_partition() && kOwnerRoundSlotsMax <= kOwnerChunks * tp7m_policy::kNMin,
              "OWNER: round 0 and the finish ranks' later rounds partition every N's tasks");

} // namespace tp7m_oproj
} // namespace m3ia
