#pragma once

// Work scheduler shared by the persistent, die-aware GEMM kernels of this operator.
//
// The host planner (gemm_sm100.py / grouped_gemm_sm100.py) describes one GEMM call as a plan,
// `meta` (int32[kMetaInts], read-only on the device). Every cluster (a pair of CTAs) of a kernel
// repeatedly claims one item of the plan through counters in the workspace `ws`
// (int32[kWorkspaceInts], shared by all clusters of a launch), computes it, and stops when no item
// is left.
//
// Concepts
//   work unit      one (M tile, N unit) of the output C: 256 rows x 512 columns, computed by one
//                  cluster.
//   k-tile         64 consecutive elements of K. The k list of an item is the list of k-tiles it
//                  sums over.
//   per-die lists  ID_M = 0 (dgrad with placement): meta holds a list of M tiles per die; a unit
//                  belongs to the die of its M tile. ID_K = 0 (wgrad with placement): meta holds a
//                  list of k-tiles per die; every unit is an item of both dies, each summing over
//                  its own k list.
//   item           what one claim returns: index t in the list of die d, coded (d << 30) | t;
//                  -1 = no work left. A die's list is its units in raster order, the last NS_d of
//                  them cut into pieces.
//   tail piece     one of SPLIT parts of a unit, so that the last, partly filled wave of a die ends
//                  sooner: an N piece (256-wide half, 128-wide quarter), one of 2 N halves x
//                  SPLIT / 2 K parts (DKN), or one of SPLIT K pieces of the whole unit (KPC).
//   raster group   order of a die's units: groups of GRP M tiles, M running fastest inside a
//                  group, then N; or, with NGRP > 0, groups of NGRP N units, N running fastest,
//                  then M.
//   wave           the items of one list that are in progress together: Schedule::wv0 / wv1
//                  consecutive items, one per cluster serving the list. Consecutive waves walk
//                  their k lists in opposite order.
//
// Plan header meta[0 .. 31], written by the host planner only (details at MetaIndex); the lists
// follow it.
//    0 ID_M, 1 ID_K               1: identity M-tile list / k list; 0: per-die lists in meta
//    2 NC, 3 GRP, 22 NGRP         N units of C; raster group in M tiles (GRP) or N units (NGRP)
//    4 NS0, 5 NS1, 19 SPLIT,      tail: split units per die, pieces per unit, geometry flags
//    21 DKN, 25 KPC, 18 DET       (18 DET = 1 disables wgrad K-split tail re-cuts)
//    8 NSMS, 20 PACE              SM count of the device; 1 = paced steal
//    10 MCOUNT0, 11 MCOUNT1,      length / first meta index of each die's M-tile list
//    12 MOFF0, 13 MOFF1
//    14 KCOUNT0, 15 KCOUNT1,      length / first meta index of each die's k list
//    16 KOFF0, 17 KOFF1
//    6 B_EF, 7 A_EL, 9 C_EF,      L2 cache policies, read by the kernels only
//    23 A_EF, 24 B_EL
//    26 CLC                       1: claims beyond the first go through cluster launch control
//    27 NSOFF                     > 0: die 1's list holds the N units [NSOFF, NSOFF + NC) (die
//                                 split)
//    28 ITEM_LISTS                > 0: explicit per-die item lists (NVFP4 grouped forward kernel)
//    29 HALF_UNIT                 1: each N unit is 256 columns (TMEM double-buffered wgrad)
//    30 NFULL                     > 0: N units [NFULL, NC) are narrow units (MXFP8 forward kernel)
//    31 WGRAD_EVICT_FIRST         1: one-shot wgrad reduce-adds use L2 evict-first
//
// Workspace ws. It must be zero before the first launch; a launch leaves ws[0 .. 2] and ws[5 .. 6]
// zero again. ws[4], ws[7 .. 15] and the rest of the buffer are not accessed by the scheduler;
// ws[8 .. 10] serve the die-local dequantization of the die-split NVFP4 expert dgrad
// (nvfp4_slot_dequant_kernel in nvfp4_dequant_kernel.cuh), which leaves them zero again when it
// completes; ws[12 .. 15] belong to the in-launch scale swizzle of the NVFP4 grouped forward
// kernel.
//    ws[0], ws[1]   claim counters: next unclaimed item index of die 0's / die 1's list
//    ws[2], ws[3]   clusters that finished claiming in this launch; number of completed launches
//    ws[5], ws[6]   claim tickets of die 0 / die 1 (paced steal)
//
// Claim / steal. One thread per cluster claims: the claimer, lane 0 of warp 1 of the CTA of rank 1
// in the kernels. A claim is an atomicAdd (relaxed, GPU scope) on the counter of the claimer's die
// and, once that list is exhausted, on the other die's counter (steal). Fetch-and-add returns each
// index once, so every item is computed exactly once; nothing else is published through the
// counters, so relaxed ordering is enough.
// Publication. The claimer decodes the item and stores it with its claim index k (0, 1, 2, ... per
// cluster) as ONE 64-bit word into entry k % kMailboxEntries of a ring in the shared memory of both
// CTAs of its cluster, the mailbox. The other warps poll their CTA's copy until the entry carries
// index k. An entry of an earlier claim or launch is never taken for claim k: every CTA sets its
// entries to index 0xFFFF at kernel start, before the claimer's first store; within a launch the
// entry held claim k - kMailboxEntries before; and the host bounds k below 0xFFFF. The claimer must
// stay less than kMailboxEntries claims ahead of the slowest reader.
// End of launch. After its last claim every claimer increments ws[2] behind a fence. The one that
// completes the count zeroes the counters and tickets and increments the launch counter, so the
// next launch on the same stream starts from zero counters without host work. Launches that share
// a ws must not overlap in time.
//
// Once per launch (every thread, at kernel start): make_schedule turns the header into a Schedule:
// list geometry, wave sizes, the wgrad k-tile shift xk between the dies, the paced-steal ratio. Per
// claim (claimer only): die_claim_code, one to four atomics, and decode_item, the integer divisions
// of the raster. Per item (all other warps): unpack_item and the item_* helpers. Per load job:
// item_kp.
//
// Per-kernel differences are template parameters: kNarrowTail (the MXFP8 forward kernel's narrow N
// units), kAdaptiveSteal (the NVFP4 grouped forward kernel's adaptive pacing) and MailboxAccess
// (volatile or atomic mailbox words).

#include <cstdint>

#include "sm100/common/config.hpp"
#include "sm100/common/ptx.cuh"

namespace minimax::training::ops::gemm::sm100 {

// ---- constants

// Entries of a cluster's mailbox ring: one packed item word each, in the shared memory of both
// CTAs.
constexpr int kMailboxEntries = 16;

// Indices of the plan header. Every entry is written by the host planner; the device only reads.
//   ID_M       1: entry m of a die's M-tile list is M tile m (no list stored). 0: lists stored at
//              MOFF0 / 1.
//   ID_K       1: every item sums over all ceil(K / 64) k-tiles (KCOUNT0 / 1 and KOFF0 / 1 are not
//              used). 0: split-K by die: an item of die d sums over die d's k list, adjusted by
//              Schedule::xk.
//   NC         number of N units (512 columns each) of C.
//   GRP        M tiles per raster group of the M-grouped raster (used when NGRP = 0).
//   NS0, NS1   number of units at the end of die 0's / die 1's list that are split into tail
//              pieces.
//   NSMS       number of SMs of the device; NSMS - sms_die1 is taken as the SM count of die 0.
//   MCOUNT0 / 1, MOFF0 / 1
//              length of each die's M-tile list and the meta index of its first entry.
//   KCOUNT0 / 1, KOFF0 / 1
//              length of each die's k list and the meta index of its first entry.
//   B_EF, A_EL, A_EF, B_EL
//              L2 policy of the operand loads (evict-first / evict-last for A or B). Read by the
//              kernels, not in this file.
//   C_EF       1: the dgrad store of C uses the L2 evict-first policy. Read by the kernels.
//   SPLIT      pieces per tail unit. Without KPC: 2 = two 256-wide N halves; 4 = four 128-wide N
//              quarters, or with DKN 2 N halves x 2 K halves; 8 = with DKN, 2 N halves x 4 K
//              quarters; any other value is read as 2. With KPC: the number of K pieces, clamped to
//              2 .. kMaxKPieces.
//   PACE       1: paced steal (make_schedule, die_claim_code). 0: a die steals only when its list
//              is exhausted.
//   DKN        1, with SPLIT 4 or 8: the tail pieces are 2 N halves x SPLIT / 2 K parts; each
//              piece is a 256-wide N half summed over one contiguous part of the item's k list.
//              dgrad: the K parts of a 128 x 128 output cell park their fp32 partials in the
//              scratch buffer xbuf and are added in K-part order, ((p0 + p1) + p2) + p3, before
//              the single BF16 rounding (epilogue_dgrad_half in bf16_epilogue.cuh). wgrad: every
//              piece reduce-adds its own fp32 partial into C.
//   NGRP       > 0: N-grouped raster with NGRP N units per group. 0: M-grouped raster.
//   KPC        1, honoured for wgrad only: a tail unit becomes SPLIT items that each cover the
//              whole 256 x 512 unit and one contiguous range of its k list. Every piece reduce-adds
//              its own fp32 partial into C, so only the order of the fp32 additions differs from an
//              unsplit unit.
//   CLC        1: the grid has at least as many clusters as the launch has items. Before every
//              claim after its first, a cluster cancels one cluster of the grid that has not
//              started (clusterlaunchcontrol.try_cancel) and claims only if that succeeded;
//              otherwise it ends. Each cluster of the grid thus stands for one claim, made either
//              by itself (claim 0) or by the cluster that cancelled it, so every item is claimed. A
//              cancellation may fail; the CUDA programming guide names a higher-priority kernel
//              waiting for resources as one cause, and on B300 a cancellation was refused while
//              blocks of a higher-priority stream waited for SMs. The cluster then ends, its SMs go
//              to those blocks, and the clusters not yet started run later. The kernel honours CLC
//              only with a grid of at least one cluster per item (it checks at start); otherwise,
//              and with 0, a cluster claims until no item is left.
//   NSOFF      written only by the die-split NVFP4 expert dgrad.
//   ITEM_LISTS > 0 (NVFP4 grouped forward): the items of each die are listed explicitly in the
//              m_owner array of the launch from this offset (see nvfp4_grouped_gemm_kernel.cuh).
//   NFULL      > 0 (MXFP8 forward): N units [0, NFULL) are 384 wide, units [NFULL, NC) 256 wide
//              (half X only); every list hands out all its 384-wide units first, then the narrow
//              ones.
//   DETERMINISTIC
//              1 (wgrad): deterministic reduction; wgrad tail K-cuts and short-list re-cuts are
//              disabled, and two-die k-split partials combine in xbuf in die order before one
//              reduce-add to C.
//   HALF_UNIT  1 (non-deterministic wgrad): each N unit is 256 columns wide instead of 512, and
//              consecutive tiles alternate between accumulator halves X and Y in TMEM.
//   WGRAD_EVICT_FIRST
//              1 (non-deterministic wgrad): one-shot reduce-adds use L2 evict-first so C lines do
//              not displace resident A / B panels.
enum MetaIndex : int {
  kMetaIdentityM = 0,
  kMetaIdentityK,
  kMetaNumNUnits,
  kMetaMGroup,
  kMetaTailUnits0,
  kMetaTailUnits1,
  kMetaBEvictFirst,
  kMetaAEvictLast,
  kMetaNumSms,
  kMetaCEvictFirst,
  kMetaMCount0 = 10,
  kMetaMCount1,
  kMetaMOffset0,
  kMetaMOffset1,
  kMetaKCount0,
  kMetaKCount1,
  kMetaKOffset0,
  kMetaKOffset1,
  kMetaDeterministic = 18,        // 1: deterministic wgrad (no K-split tails; ordered k-split sum)
  kMetaSplit = 19,                // pieces per tail unit
  kMetaPace = 20,                 // paced steal on / off
  kMetaNGroup = 22,               // N units per group of the N-grouped raster, 0 = M-grouped raster
  kMetaAEvictFirst = 23,          // A k-tiles are loaded with the L2 evict-first policy
  kMetaBEvictLast = 24,           // B k-tiles are loaded with the L2 evict-last policy
  kMetaKPartTail = 21,            // tail pieces are 2 N halves x SPLIT / 2 K parts
  kMetaKPieceTail = 25,           // tail pieces are SPLIT K pieces of the whole unit (wgrad)
  kMetaClusterLaunchControl = 26, // further claims through cluster launch control
  kMetaDie1NOffset =
      27, // > 0: die split by N; the units of die 1's list are N units [NSOFF, NSOFF + NC)
  kMetaItemLists =
      28, // > 0: offset of the explicit per-die item lists in m_owner (NVFP4 grouped forward)
  kMetaHalfUnit = 29,       // 1: 256-column N units double-buffered across TMEM halves X and Y
  kMetaFullUnits = 30,      // > 0: number of full-width N units before the narrow ones (MXFP8)
  kMetaWgradEvictFirst = 31 // 1: one-shot wgrad reduce-adds use kL2EvictFirst
};
// Most K pieces per tail unit (the planner emits 2 or 3). hc - 1 has to fit the 4-bit piece field
// of the mailbox word.
constexpr int kMaxKPieces = 16;
// ws header (layout in the file header). ws[kWsTicket0 + die] is the ticket counter of that die.
constexpr int kWsCounter0 = 0, kWsCounter1 = 1, kWsDone = 2, kWsLaunches = 3;
constexpr int kWsTicket0 = 5;
// Item limit. A cluster makes at most items + 1 claims per launch (the items plus the terminal -1),
// and the size of meta does not bound the item count (it bounds the list lengths, not NC). The host
// planner therefore rejects every plan with more than kMaxItemsPerLaunch items, which keeps the
// 16-bit claim index and the 16-bit tile indices of the mailbox word exact (pack_item).
constexpr int kItemDieShift = 30; // item code = (die << 30) | t with t < 2^30

// ---- per-launch schedule
// Built by make_schedule; identical in all clusters of a launch.
struct Schedule {
  int id_m, id_k, nc, grp, ns0, ns1; // meta header (make_schedule may replace ns0 / ns1)
  int split;                         // pieces per tail unit: 2, 4, 8, or 2 .. kMaxKPieces with kpc
  int ngrp;                          // N units per group of the N-grouped raster, 0 = M-grouped
  int dkn;                           // 1: tail pieces are 2 N halves x split / 2 K parts
  int kpc;                           // 1: tail pieces are `split` K pieces of the unit (wgrad)
  int mc0, mc1, moff0, moff1;        // per-die M-tile lists: length, meta index of first entry
  int kc0, kc1, koff0, koff1;        // per-die k lists: length, meta index of first entry
  int wv0, wv1;                      // wave size in items of each die's list (K-direction rule)
  long long pnum0, pden0, pnum1, pden1; // paced steal: die d takes pnum_d / pden_d of its claims
                                        // from the other die's list (0 / 1: none)
  int xk;                               // wgrad k-tile shift. > 0: die 1's items also sum the last
                                        // xk k-tiles of die 0's k list, die 0's items leave them
                                        // out. < 0: the reverse with -xk k-tiles of die 1's list.
  int kfull0, kfull1;                   // k-tiles of an item of die 0 / 1 with per-die k lists:
                                        // kc0 - xk, kc1 + xk (precomputed for item_kfull)
  int kt_all;                           // ceil(K / 64): number of k-tiles of the whole K extent
  int clc;        // kMetaClusterLaunchControl: claims after the first need a cancelled cluster
  int nsoff;      // kMetaDie1NOffset: N-unit offset of die 1's list (0: both lists
                  // cover the N units [0, NC))
  int nfull;      // kNarrowTail: kMetaFullUnits, full-width N units before the
                  // narrow ones (0: none)
  int tail_mfast; // kNarrowTail: narrow units walked M position fastest (M-grouped
                  // raster with the A panels L2-resident: every M tile shares each
                  // narrow W panel); else with the list's raster over the narrow
                  // N range
  int half_unit;  // kMetaHalfUnit: 1 when each N unit is 256 columns wide
};

// One decoded item.
//   valid   false for the terminal claim (no work left); the other fields then carry no meaning
//   m_cl    M tile index (256 rows per tile)         n_cl   N unit index (512 columns per unit)
//   kdir    0: the k list is walked in ascending order, 1: in descending order
//   kset    die whose k list the item sums over (the die of the list the item was claimed from)
//   hc      0: a whole unit; 1 .. split: piece number of a tail unit
//   su      index of the unit within the tail region of its die's list (0 for a whole unit)
struct Item {
  bool valid;
  int m_cl, n_cl, kdir, kset, hc, su;
};

__device__ __forceinline__ int imin(int a, int b) { return a < b ? a : b; }
__device__ __forceinline__ int imax(int a, int b) { return a > b ? a : b; }

// Number of items in a die's list of mt * nc units, the last min(units, ns) of which count `split`
// items.
__device__ __forceinline__ int die_items(int mt, int nc, int ns, int split) {
  const int nu = mt * nc;
  return nu + (split - 1) * imin(nu, ns);
}

// Builds the per-launch schedule: reads and validates the plan header and derives what the claim
// and decode arithmetic needs. Called once by every thread at kernel start. A pure function of its
// arguments; it reads only header entries of meta.
//   meta          the plan (int32[kMetaInts], written by the host before the launch)
//   sms_die1      number of SMs of die 1 in the SM-to-die table; 0 without die information. p1 =
//                 sms_die1 / 2 and p0 = (NSMS - sms_die1) / 2 are used as the numbers of clusters
//                 claiming as die 1 / 0.
//   K             K extent of the GEMM in elements
//   wgrad_tails   true for wgrad, whose tail pieces each reduce-add their own partial into C:
//                 enables kMetaKPieceTail and the re-cut of short lists below. false for dgrad.
//   kNarrowTail   reads kMetaFullUnits (narrow N units of the MXFP8 forward kernel).
// All clusters of a launch must obtain the same Schedule, because they interpret the
// shared claim counters with it.
template <bool kNarrowTail = false>
__device__ __forceinline__ Schedule make_schedule(const int32_t *meta, int sms_die1, int K,
                                                  bool wgrad_tails) {
  Schedule s;
  s.id_m = meta[kMetaIdentityM];
  s.id_k = meta[kMetaIdentityK];
  s.nc = meta[kMetaNumNUnits];
  s.grp = meta[kMetaMGroup];
  s.ns0 = meta[kMetaTailUnits0];
  s.ns1 = meta[kMetaTailUnits1];
  s.ngrp = meta[kMetaNGroup] > 0 ? meta[kMetaNGroup] : 0;
  // Tail geometry. K pieces are honoured for wgrad only and take SPLIT clamped to 2 .. kMaxKPieces.
  // Otherwise SPLIT is accepted as 4 or 8 and read as 2 for any other value; DKN is honoured only
  // with split >= 4.
  s.kpc = (wgrad_tails && meta[kMetaKPieceTail] != 0) ? 1 : 0;
  s.split = s.kpc ? imin(imax(meta[kMetaSplit], 2), kMaxKPieces)
                  : ((meta[kMetaSplit] == 4 || meta[kMetaSplit] == 8) ? meta[kMetaSplit] : 2);
  s.dkn = (!s.kpc && meta[kMetaKPartTail] != 0 && s.split >= 4) ? 1 : 0;
  s.mc0 = meta[kMetaMCount0];
  s.mc1 = meta[kMetaMCount1];
  s.moff0 = meta[kMetaMOffset0];
  s.moff1 = meta[kMetaMOffset1];
  s.kc0 = meta[kMetaKCount0];
  s.kc1 = meta[kMetaKCount1];
  s.koff0 = meta[kMetaKOffset0];
  s.koff1 = meta[kMetaKOffset1];
  // Clusters per die from the SM counts of the dies: a cluster has csz = 2 CTAs, one per SM.
  const int csz = 2;
  const int p0 = (meta[kMetaNumSms] - sms_die1) / csz, p1 = sms_die1 / csz;
  // Wave of a list without pacing: one item per cluster of its die (decode_item raises 0 to 1).
  s.wv0 = p0;
  s.wv1 = p1;
  s.kt_all = (K + 63) / 64; // 64 = elements per k-tile
  s.clc = meta[kMetaClusterLaunchControl] != 0 ? 1 : 0;
  s.nsoff = meta[kMetaDie1NOffset] > 0 ? meta[kMetaDie1NOffset] : 0;
  s.half_unit = meta[kMetaHalfUnit] != 0 ? 1 : 0;
  s.nfull = 0;
  s.tail_mfast = 0;
  if constexpr (kNarrowTail) {
    s.nfull = (meta[kMetaFullUnits] > 0 && meta[kMetaFullUnits] < s.nc) ? meta[kMetaFullUnits] : 0;
    s.tail_mfast = (s.ngrp == 0 && meta[kMetaAEvictLast] != 0) ? 1 : 0;
  }
  // k-tile rate matching between the dies. It applies to split-K by die (id_k = 0) when both dies
  // have clusters, k-tiles and units. Every output unit is then an item of both dies. With
  // different numbers of clusters per die, the die with more clusters would run ahead through the
  // common unit order, and the two fp32 partials of a unit would be added to C far apart in time.
  // xk moves k-tiles from one die's k list to the other's (item_kfull, item_kp), so that both dies
  // need the same time for their lists and walk the unit order in step. Every k-tile is still
  // summed exactly once per unit; only its assignment to one of the two partials changes, i.e. the
  // order of the fp32 additions. xk is clamped to
  // [-(kc1 - 1), kc0 - 1], so each die keeps at least one k-tile.
  s.xk = 0;
  if (!meta[kMetaDeterministic] && !s.id_k && p0 > 0 && p1 > 0 && s.kc0 > 0 && s.kc1 > 0 &&
      s.mc0 > 0 && s.mc1 > 0) {
    const long long u0 = (long long)s.mc0 * s.nc, u1 = (long long)s.mc1 * s.nc;
    if (wgrad_tails && (u0 < 24LL * p0 || u1 < 24LL * p1)) {
      // Short lists (wgrad; a die has fewer than 24 units per cluster): balance the k-tile work per
      // cluster,
      //   u0 (kc0 - xk) / p0 = u1 (kc1 + xk) / p1
      //   =>   xk = (u0 kc0 p1 - u1 kc1 p0) / (u0 p1 + u1 p0),
      // rounded to the nearest integer. The tail is re-cut here and replaces the plan's NS0 / NS1,
      // SPLIT, DKN and KPC (the planner sizes its tail without the SM table): the last u_d mod p_d
      // units of die d, i.e. its partly filled last wave, become 2 N halves x 2 K halves each.
      // Every such piece is a 256-wide MMA over half of the item's k list and reduce-adds its own
      // fp32 partial into C.
      const long long num = u0 * s.kc0 * p1 - u1 * s.kc1 * p0, den = u0 * p1 + u1 * p0;
      long long x = (num >= 0) ? (2 * num + den) / (2 * den) : -((-2 * num + den) / (2 * den));
      x = x < (long long)(s.kc0 - 1) ? x : (long long)(s.kc0 - 1);
      x = x > (long long)(-(s.kc1 - 1)) ? x : (long long)(-(s.kc1 - 1));
      s.xk = (int)x;
      s.kpc = 0;
      s.split = 4;
      s.dkn = 1;
      s.ns0 = (int)(u0 % p0);
      s.ns1 = (int)(u1 % p1);
    } else {
      // Otherwise: equal time in whole waves. Die d needs w_d = ceil(u_d / p_d) waves for its
      // units, and
      //   w0 (kc0 - xk) = w1 (kc1 + xk)   =>   xk = (w0 kc0 - w1 kc1) / (w0 + w1),
      // rounded to the nearest integer. The tail split of the plan is kept.
      const int w0 = (s.mc0 * s.nc + p0 - 1) / p0, w1 = (s.mc1 * s.nc + p1 - 1) / p1;
      const int den = w0 + w1, num = w0 * s.kc0 - w1 * s.kc1;
      int x = (num >= 0) ? (num + den / 2) / den : -((-num + den / 2) / den);
      x = imin(x, s.kc0 - 1);
      x = imax(x, -(s.kc1 - 1));
      s.xk = x;
    }
  }
  // Paced steal (kMetaPace set, both dies with clusters and items). Without pacing a die works on
  // its own list until it is empty and steals only then, so the die with more clusters per item
  // finishes its list first and the two lists are at different relative positions most of the time.
  // With pacing both lists advance in proportion and end together. The planner sets PACE for dgrad,
  // whose two lists raster the same N range, so that both dies work on the same columns of B at
  // about the same time. With L_d items and P_d clusters, the common end time is T = (L0 + L1) /
  // (P0 + P1) item-times, list d has to advance by L_d / T items per item-time, and die d gives the
  //   fraction pnum_d / pden_d = (L_o (P0 + P1) - P_o (L0 + L1)) / (P_d (L0 + L1))
  // (o: the other die) of its claims to the other list. pnum_1 = -pnum_0, so at most one die paces;
  // die_claim_code applies the fraction, and the default 0 / 1 means no pacing. The wave of list d
  // becomes its advance per item-time, L_d (P0 + P1) / (L0 + L1), at least 1. Pacing changes which
  // cluster computes an item and, through the wave size, the K direction of the items; the set of
  // items and the k-tiles each one sums stay the same.
  s.pnum0 = s.pnum1 = 0;
  s.pden0 = s.pden1 = 1;
  {
    const long long l0 = die_items(s.mc0, s.nc, s.ns0, s.split),
                    l1 = die_items(s.mc1, s.nc, s.ns1, s.split);
    if (meta[kMetaPace] != 0 && p0 > 0 && p1 > 0 && l0 > 0 && l1 > 0) {
      s.pnum0 = l1 * (p0 + p1) - (long long)p1 * (l0 + l1);
      s.pden0 = (long long)p0 * (l0 + l1);
      s.pnum1 = l0 * (p0 + p1) - (long long)p0 * (l0 + l1);
      s.pden1 = (long long)p1 * (l0 + l1);
      s.wv0 = imax((int)(l0 * (p0 + p1) / (l0 + l1)), 1);
      s.wv1 = imax((int)(l1 * (p0 + p1) / (l0 + l1)), 1);
    }
  }
  // Per-die item lengths with per-die k lists, read by every warp for every item (item_kfull):
  // computed once here so that the epilogue warps do not keep the sums live across their item loop.
  s.kfull0 = s.kc0 - s.xk;
  s.kfull1 = s.kc1 + s.xk;
  return s;
}

// Item code -> item: the inverse of the list order described in the file header. Called by the
// claimer for every claim (the result reaches the other warps in the mailbox word). meta is read
// only for the M tile of a stored list (id_m = 0). Steps: die and list index t from the code; K
// direction from the wave of t; t -> (unit, piece); unit -> (position in the die's M-tile list, N
// unit) by the raster; list position -> M tile. The code -1 (no work left) yields valid = false.
// Its other fields are computed from clamped values and carry no meaning, but the arithmetic stays
// defined for every code: list length and wave size are raised to 1, the M position is clamped into
// the list and the meta index to kMetaInts - 1. This relies on GRP >= 1 and NC >= 1 (divisors of
// the M-grouped raster) and on non-negative list offsets in the plan. kNarrowTail: the narrow N
// units [nfull, nc) come after all full-width units of the list and are walked with the same raster
// over their own N range, so the A panels of an M group serve all narrow units of the group (or M
// position fastest with tail_mfast).
template <bool kNarrowTail = false>
__device__ __forceinline__ Item decode_item(int code, const Schedule &s, const int32_t *meta) {
  Item it;
  it.valid = code >= 0;
  const int cd = (code >> kItemDieShift) & 1; // die of the item's list
  int t = code & ((1 << kItemDieShift) - 1);  // item index in that list
  const int moff = cd ? s.moff1 : s.moff0;
  int mt = cd ? s.mc1 : s.mc0;
  mt = imax(mt, 1); // >= 1: an invalid code may hit an empty list
  int wv = cd ? s.wv1 : s.wv0;
  wv = imax(wv, 1);                                      // >= 1: a die without clusters has wave 0
  it.kdir = meta[kMetaDeterministic] ? 0 : (t / wv) % 2; // alternates from one wave to the next
  const int ncl = kNarrowTail ? imax(s.nc, 1) : s.nc;    // N units of the list
  const int nu = mt * ncl;                               // units of the list
  const int full_cnt =
      nu - imin(nu, cd ? s.ns1 : s.ns0);               // leading whole units; then the tail units
  const int ish = imin(imax(t - full_cnt + 1, 0), 1);  // 1 if t is a tail piece, else 0
  const int jj = (t - full_cnt) * ish;                 // piece index within the tail region
  it.hc = ish * (1 + jj % s.split);                    // 0 = whole unit, 1 .. split = piece
  it.su = ish * (jj / s.split);                        // tail unit index
  t = t * (1 - ish) + (full_cnt + jj / s.split) * ish; // t is now the unit index in the list
  int m_loc;
  int n_add = 0;     // first N unit of the raster range
  int ncr_eff = ncl; // N units of the raster range
  if constexpr (kNarrowTail) {
    ncr_eff = s.nfull > 0 ? s.nfull : ncl;
    if (s.nfull > 0 && t >= mt * s.nfull) {
      t -= mt * s.nfull;
      n_add = s.nfull;
      ncr_eff = imax(ncl - s.nfull, 1);
    }
  }
  if (kNarrowTail && n_add > 0 && s.tail_mfast) {
    m_loc = t % mt;
    it.n_cl = n_add + t / mt;
  } else if (s.ngrp == 0) {
    // M-grouped raster: group g covers grp consecutive positions of the M-tile list (the last group
    // may cover fewer) times all nc N units; inside a group the M position runs fastest, then the N
    // unit.
    const int gsz = s.grp * ncr_eff, g = t / gsz, m0 = g * s.grp;
    int w = imin(s.grp, mt - m0);
    w = imax(w, 1);            // M positions of this group, >= 1
    const int r = t - g * gsz; // unit index within the group
    m_loc = m0 + r % w;
    it.n_cl = n_add + r / w;
  } else {
    // N-grouped raster: group g covers ngrp consecutive N units (the last group may cover fewer)
    // times all mt positions of the M-tile list; inside a group the N unit runs fastest, then the M
    // position. A wave then spans the N units of one group for a few M tiles, so the same B columns
    // are used again from wave to wave while A advances.
    const int gsz = s.ngrp * mt, g = t / gsz, n0 = g * s.ngrp;
    int w = imin(s.ngrp, ncr_eff - n0);
    w = imax(w, 1);
    const int r = t - g * gsz;
    it.n_cl = n_add + imin(n0 + r % w, ncr_eff - 1);
    m_loc = r / w;
  }
  m_loc = imax(imin(m_loc, mt - 1), 0); // inside the list, also for invalid codes
  it.m_cl =
      s.id_m ? m_loc : meta[imin(moff + m_loc, kMetaInts - 1)]; // identity, or the stored list
  it.n_cl += cd * s.nsoff; // die split by N: die 1's units follow NSOFF
  it.kset = cd;            // the k list of the item's own die
  return it;
}

// ---- geometry of an item: N piece and k range
// Pure functions of the item and the Schedule; called by the TMA producer, MMA issuer and epilogue
// warps of the kernels for every item they process.

// N piece of the item: 0 = the full N extent of the unit (a whole unit, or a K piece with kpc);
// otherwise the 1-based index among item_npieces(s) equal N pieces. With dkn, piece hc is N half
// (hc - 1) & 1 and K part (hc - 1) >> 1; without dkn, hc itself is the N piece.
__device__ __forceinline__ int item_npiece(const Item &it, const Schedule &s) {
  return (it.hc == 0 || s.kpc) ? 0 : (s.dkn ? 1 + ((it.hc - 1) & 1) : it.hc);
}
__device__ __forceinline__ int item_npieces(const Schedule &s) { return s.dkn ? 2 : s.split; }

// Length of the k list that a whole unit of this die sums over: all k-tiles (id_k = 1), or the
// die's k list lengthened or shortened by the rate-matching shift xk.
__device__ __forceinline__ int item_kfull(const Item &it, const Schedule &s) {
  return s.id_k ? s.kt_all : (it.kset ? s.kfull1 : s.kfull0);
}
// K range of a tail piece inside that list, with full = item_kfull:
//   kpc   K piece j = hc - 1 covers the positions [full * j / split, full * (j + 1) / split).
//   dkn   K part kh = item_kpart, one of parts = item_kparts = split / 2, covers the positions
//         [full * kh / parts, full * (kh + 1) / parts); the shifts act on non-negative values.
// item_k0 is the first position and item_kc the number of k-tiles (0 and the whole list for every
// other item). The ranges of the K pieces of one unit tile [0, full). A range is empty (item_kc =
// 0) when the list is shorter than the number of K pieces; the kernels skip such an item in all
// their loops.
__device__ __forceinline__ int item_kparts(const Schedule &s) {
  return s.split >> 1;
} // 2 (split 4) or 4 (split 8)
__device__ __forceinline__ int item_kparts_log2(const Schedule &s) { return s.split == 8 ? 2 : 1; }
__device__ __forceinline__ int item_kpart(const Item &it) { return (it.hc - 1) >> 1; }
__device__ __forceinline__ int item_k0(const Item &it, const Schedule &s) {
  if (s.kpc && it.hc > 0)
    return item_kfull(it, s) * (it.hc - 1) / s.split;
  return (s.dkn && it.hc > 0) ? (item_kfull(it, s) * item_kpart(it)) >> item_kparts_log2(s) : 0;
}
__device__ __forceinline__ int item_kc(const Item &it, const Schedule &s) {
  const int full = item_kfull(it, s);
  if (s.kpc && it.hc > 0)
    return full * it.hc / s.split - full * (it.hc - 1) / s.split;
  if (s.dkn && it.hc > 0) {
    const int kh = item_kpart(it), sh = item_kparts_log2(s);
    return ((full * (kh + 1)) >> sh) - ((full * kh) >> sh);
  }
  return full;
}

// Physical k-tile index (K offset / 64) of the cnt-th load of an item, cnt in [0, kc) with kc =
// item_kc. Called by the TMA producer warps for every load job; reads meta only when k lists are
// stored (id_k = 0). The position in the item's k list counts up from the start of the item's range
// (kdir = 0) or down from its end (kdir = 1). With id_k = 1 the position is the k-tile. Otherwise
// the list of an item is its die's own k list followed by the k-tiles taken over from the other die
// by rate matching: die 1 takes list0[kc0 - xk, kc0) when xk > 0, die 0 takes list1[kc1 + xk, kc1)
// when xk < 0, and the die that gives k-tiles away stops its own list |xk| entries early.
__device__ __forceinline__ int item_kp(int cnt, int kc, const Item &it, const Schedule &s,
                                       const int32_t *meta) {
  const int jk =
      item_k0(it, s) + cnt + it.kdir * ((kc - 1) - 2 * cnt); // position in the whole k list
  if (s.id_k)
    return jk;
  int idx;
  if (it.kset)
    idx = (jk < s.kc1) ? s.koff1 + jk : s.koff0 + (s.kc0 - s.xk) + (jk - s.kc1);
  else
    idx = (jk < s.kc0) ? s.koff0 + jk : s.koff1 + (s.kc1 + s.xk) + (jk - s.kc0);
  return meta[imin(idx, kMetaInts - 1)]; // index clamped to the end of meta
}

// ---- mailbox word: one claimed item, decoded, with its claim index, in 64 bits
// The claimer decodes each item once (decode_item contains runtime integer divisions) and publishes
// the result, so the TMA producer, MMA issuer and epilogue warps only unpack a word at a unit
// boundary. Tag and item travel in one 64-bit store, so a reader that sees its claim index sees the
// matching item. Layout:
//   bits  0 .. 15   claim index k, the tag the readers match. k <= items < 0xFFFF by the host's
//                   item bound, so the initial value 0xFFFF of an entry matches no claim.
//   bit  16         valid
//   bit  17         kdir
//   bit  18         kset
//   bits 19 .. 23   piece field: bit 23 is set for a tail piece, bits 19 .. 22 hold hc - 1
//                   (hc <= kMaxKPieces)
//   bits 24 .. 31   su; a die's tail region may have at most 256 units
//   bits 32 .. 47   m_cl (below 2^16 by the host's item bound)
//   bits 48 .. 63   n_cl (below 2^16 by the host's item bound)
// pack_item masks every field to its width: a value beyond these bounds is truncated without
// notice.
__device__ __forceinline__ uint64_t pack_item(const Item &it, int k) {
  const uint32_t hcf =
      it.hc > 0 ? (uint32_t)(((it.hc - 1) & 15) | 16) : 0u; // (hc - 1) | piece flag
  return (uint64_t)(uint32_t)(k & 0xFFFF) | ((uint64_t)(it.valid ? 1u : 0u) << 16) |
         ((uint64_t)(it.kdir & 1) << 17) | ((uint64_t)(it.kset & 1) << 18) | ((uint64_t)hcf << 19) |
         ((uint64_t)(it.su & 255) << 24) | ((uint64_t)(it.m_cl & 0xFFFF) << 32) |
         ((uint64_t)(it.n_cl & 0xFFFF) << 48);
}
__device__ __forceinline__ Item unpack_item(uint64_t v) {
  Item it;
  it.valid = ((v >> 16) & 1u) != 0;
  it.kdir = (int)((v >> 17) & 1u);
  it.kset = (int)((v >> 18) & 1u);
  const uint32_t hcf = (uint32_t)((v >> 19) & 31u);
  it.hc = (hcf & 16u) ? (int)(hcf & 15u) + 1 : 0;
  it.su = (int)((v >> 24) & 255u);
  it.m_cl = (int)((v >> 32) & 0xFFFFu);
  it.n_cl = (int)((v >> 48) & 0xFFFFu);
  return it;
}
// True if mailbox word v carries claim index k.
__device__ __forceinline__ bool mailbox_tag_is(uint64_t v, int k) {
  return (uint32_t)(v & 0xFFFFu) == ((uint32_t)k & 0xFFFFu);
}

// ---- claim, publish, read, end-of-launch reset

// One claim: returns an item code, or -1 when both lists are exhausted.
// Caller: the claimer of a cluster only (one thread per cluster), with `die` = the die of its SM.
// `k`, the claim index, is not used here. The claimers of all clusters run this concurrently on the
// same counters.
//   own-first   t = atomicAdd(ws[die], 1). If t lies inside the own list, the item is (die, t).
//               Otherwise steal: t2 = atomicAdd(ws[1 - die], 1); the item is (1 - die, t2) if t2
//               lies inside the other list, else -1.
//   paced       (pnum > 0, see make_schedule) the claimer first draws a ticket j =
//               atomicAdd(ws[kWsTicket0 + die], 1). At the tickets where floor((j + 1) pnum / pden)
//               exceeds floor(j pnum / pden), which are pnum of every pden tickets, evenly spread,
//               it takes the next item of the OTHER list. At all other tickets, and when the other
//               list is exhausted, it claims own-first as above.
// atomicAdd is a relaxed, GPU-scope atomic. That is sufficient: the protocol needs each counter
// value to be returned exactly once and publishes nothing else through the counters. Consequences:
//   - a list index is handed out once, and a claimer gets -1 only after it has seen both counters
//     beyond their lists; so when every claimer has received -1, every item has been claimed
//     exactly once;
//   - the counters only grow: a claim beyond the end of a list still increments its counter, and a
//     claimer whose own list is exhausted spends two atomics per claim (up to four with pacing);
//   - which cluster computes an item depends on timing; the item itself does not, because
//     decode_item depends on the code only.
// Preconditions: ws[0], ws[1], ws[5] and ws[6] are zero when the launch starts, and all claimers
// use the same Schedule.
template <bool kAdaptiveSteal = false>
__device__ __forceinline__ int die_claim_code(int32_t *ws, const Schedule &s, int die) {
  const int mt_own = die ? s.mc1 : s.mc0, ns_own = die ? s.ns1 : s.ns0;
  const int o = 1 - die;
  const int n_oth = die_items(o ? s.mc1 : s.mc0, s.nc, o ? s.ns1 : s.ns0, s.split);
  int code = -1;
  if constexpr (kAdaptiveSteal) {
    // Adaptive pacing (kAdaptiveSteal): with kMetaPace and two non-empty lists, a claimer whose own
    // list is relatively further along (by more than 1/64) than the other die's list (counters read
    // without ordering; a stale value only shifts one claim) takes the next item of the other list
    // first. Both lists then end together whatever number of clusters each die actually has (e.g.
    // when a higher-priority kernel holds SMs of one die); every item is still claimed once by the
    // atomics below.
    {
      const int n_own = die_items(mt_own, s.nc, ns_own, s.split);
      if (s.pden0 > 1 && n_own > 0 &&
          n_oth > 0) { // pacing set up by make_schedule (both dies have clusters and items)
        const int c_own = *reinterpret_cast<volatile int32_t *>(ws + die);
        const int c_oth = *reinterpret_cast<volatile int32_t *>(ws + o);
        // help only when the own list leads by more than 1/64 of the lists (no ping-pong of items
        // between near-even lists)
        if (c_oth < n_oth && 64LL * ((long long)c_own * n_oth - (long long)c_oth * n_own) >
                                 (long long)n_own * n_oth) {
          const int t2 = atomicAdd(ws + o, 1);
          if (t2 < n_oth)
            return (o << kItemDieShift) | t2;
        }
        const int t = atomicAdd(ws + die, 1);
        if (t < n_own)
          return (die << kItemDieShift) | t;
        const int t2 = atomicAdd(ws + o, 1);
        return (t2 < n_oth) ? ((o << kItemDieShift) | t2) : -1;
      }
    }
  }
  // paced steal: this ticket takes the next item of the other list if floor(j pnum / pden) steps at
  // j + 1
  const long long pnum = die ? s.pnum1 : s.pnum0, pden = die ? s.pden1 : s.pden0;
  if (pnum > 0) {
    const long long j = atomicAdd(ws + kWsTicket0 + die, 1);
    if ((j + 1) * pnum / pden > j * pnum / pden) {
      const int t2 = atomicAdd(ws + o, 1);
      if (t2 < n_oth)
        code = (o << kItemDieShift) | t2;
    }
  }
  if (code < 0) {
    const int t = atomicAdd(ws + die, 1); // claim from the own list
    if (t < die_items(mt_own, s.nc, ns_own, s.split)) {
      code = (die << kItemDieShift) | t;
    } else {
      const int t2 = atomicAdd(ws + o, 1); // steal from the other list
      if (t2 < n_oth)
        code = (o << kItemDieShift) | t2;
    }
  }
  return code;
}
// How the mailbox words are written and read: one volatile 64-bit shared-memory access, or one
// 64-bit atomic (common/ptx.cuh). Both are single-copy-atomic for an aligned 64-bit word; the NVFP4
// grouped forward kernel uses the atomic form.
enum class MailboxAccess { kVolatile, kAtomic };

// Publishes mailbox word v of claim k. Claimer only. `mbox` is the shared-memory address of the
// mailbox in the claimer's CTA; the mailbox of the CTA of rank `peer` in the same cluster is at the
// same address of its own shared memory. Entry k % kMailboxEntries is written in both, each with
// one 64-bit shared-memory store. The readers rely on such a store becoming visible as a whole
// word. Nothing is written to ws.
template <MailboxAccess kAccess = MailboxAccess::kVolatile>
__device__ __forceinline__ void die_publish(uint64_t v, int k, uint32_t mbox, uint32_t peer) {
  const uint32_t a = mbox + (uint32_t)(k % kMailboxEntries) * 8u;
  if constexpr (kAccess == MailboxAccess::kAtomic) {
    mailbox_store_local_atomic(a, v);
    mailbox_store_peer_atomic(a, peer, v);
  } else {
    mailbox_store_local(a, v);
    mailbox_store_peer(a, peer, v);
  }
}
// Claim k of the calling cluster: claims an item, decodes it and publishes it. Claimer only.
// Returns the item code; for -1 the published word has valid = 0, which ends the item loops of all
// warps of the cluster.
template <bool kNarrowTail = false>
__device__ __forceinline__ int die_claim(int32_t *ws, const Schedule &s, const int32_t *meta, int k,
                                         int die, uint32_t mbox, uint32_t peer) {
  const int code = die_claim_code(ws, s, die);
  die_publish(pack_item(decode_item<kNarrowTail>(code, s, meta), k), k, mbox, peer);
  return code;
}

// Reader side of the mailbox: returns item k of the calling warp's cluster. Called with the whole
// warp converged by the TMA producer, MMA issuer and epilogue warps, each with its own claim index
// k = 0, 1, 2, ... `mbox` is the address of the mailbox in the caller's CTA. Lane 0 polls entry
// k % kMailboxEntries until its index field equals k (a busy wait without sleep); the word is then
// broadcast to the warp. Requires that the claimer is less than kMailboxEntries claims ahead of
// this reader: an entry that claim k + kMailboxEntries has overwritten before it was read never
// matches again, and the loop does not end. The entries hold index 0xFFFF until the claimer's first
// store (the kernels set them before the cluster rendezvous at every kernel start).
template <MailboxAccess kAccess = MailboxAccess::kVolatile>
__device__ __forceinline__ Item mailbox_item(uint32_t mbox, int k, int lane_id) {
  uint64_t v = 0;
  if (lane_id == 0) {
    const uint32_t a = mbox + (uint32_t)(k % kMailboxEntries) * 8u;
    for (;;) {
      if constexpr (kAccess == MailboxAccess::kAtomic) {
        v = mailbox_load_atomic(a);
      } else {
        v = mailbox_load(a);
      }
      if (mailbox_tag_is(v, k))
        break;
    }
  }
  return unpack_item(__shfl_sync(0xffffffffu, v, 0));
}

// End of a launch. Called once by the claimer of every cluster after its terminal claim (the one
// that returned -1, or the refused cancellation of kMetaClusterLaunchControl); n_clusters is the
// number of clusters of the grid. The claimers count themselves in ws[kWsDone]; with cluster launch
// control a claimer also adds 1 for every cluster it cancelled, which never runs. Each such
// addition comes before the canceller's own count, so the last addition that brings the count to
// n_clusters is still made by a claimer here. Every claimer increments kWsDone after its last
// access to the claim counters and tickets, so the claimer that brings the count to n_clusters
// knows that no thread uses them any more: it zeroes the counters, the tickets and kWsDone with
// plain stores and increments the launch counter. Other warps may still be computing their last
// items at that time; they do not use the claim counters. zero_idx >= 0: ws[zero_idx] and
// ws[zero_idx + 2] are zeroed with the counters (the in-launch swizzle task and done counters of
// the next launch of the NVFP4 grouped forward kernel). Memory ordering: fence.acq_rel.gpu followed
// by the relaxed atomicAdd acts as a release of this thread's earlier counter updates, and the
// relaxed atomicAdd followed by fence.acq_rel.gpu acts as an acquire in the last claimer (the fence
// + relaxed atomic pattern that CUTLASS uses in cutlass/barrier.h). The zeroing stores complete
// before the grid ends, so the next launch on the same stream reads zero counters. Preconditions:
// ws[kWsDone] is zero when the launch starts, and exactly n_clusters claimers call this function. A
// launch that does not run to completion leaves ws undefined; the host then has to zero it.
__device__ __forceinline__ void end_of_launch_reset(int32_t *ws, int n_clusters,
                                                    int zero_idx = -1) {
  fence_acq_rel_gpu(); // release side
  const int done = atomicAdd(ws + kWsDone, 1);
  if (done == n_clusters - 1) { // last claimer to finish
    fence_acq_rel_gpu();        // acquire side
    *reinterpret_cast<volatile int32_t *>(ws + kWsCounter0) = 0;
    *reinterpret_cast<volatile int32_t *>(ws + kWsCounter1) = 0;
    *reinterpret_cast<volatile int32_t *>(ws + kWsDone) = 0;
    *reinterpret_cast<volatile int32_t *>(ws + kWsTicket0) = 0;
    *reinterpret_cast<volatile int32_t *>(ws + kWsTicket0 + 1) = 0;
    if (zero_idx >= 0) {
      *reinterpret_cast<volatile int32_t *>(ws + zero_idx) = 0;
      *reinterpret_cast<volatile int32_t *>(ws + zero_idx + 2) = 0;
    }
    fence_acq_rel_gpu();
    atomicAdd(ws + kWsLaunches, 1); // one more completed launch
  }
}

} // namespace minimax::training::ops::gemm::sm100
