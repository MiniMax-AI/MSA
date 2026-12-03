#pragma once
// Device-side policy table of the multi-request TP7 attention: every choice that depends on the
// call's shape (token count N = 8 B) is a constexpr function of N here, evaluated at run time from
// the request table by every CTA (the same value on every rank and CTA), never a separate code
// body. Values that change the numerics (the item segments G, the PROJ tail K splits) are exported
// by policy_dump for the reference implementation; the others (placements, token group size) are
// numerics-neutral. Host and device (no CUDA intrinsics).
#include <cstdint>

#include "segment.h"

#if defined(__CUDACC__)
#define M3IA_POLICY_HD __host__ __device__
#else
#define M3IA_POLICY_HD
#endif

namespace m3ia {
namespace tp7m_policy {

constexpr int kGrid = 148;      // CTAs of the layer kernel
constexpr int kTokPerReq = 8;   // tokens of a request
constexpr int kMinTokens = 16;  // B = 2
constexpr int kMaxTokens = 512; // B = 64

// ---- compile-time token range of an instance ----
// The request-count range of the instance (segment.h: every B for the kernel root, the segment's B
// for a segment root, N = 8 B); a call's N outside the range traps at entry (ia_shape.cuh).
constexpr int kNMin =
    ::m3batch::seg::ThisRange::kNMin < kMinTokens ? kMinTokens : ::m3batch::seg::ThisRange::kNMin;
constexpr int kNMax = ::m3batch::seg::ThisRange::kNMax;
static_assert(kNMin % kTokPerReq == 0 && kNMax % kTokPerReq == 0 && kMinTokens <= kNMin &&
                  kNMin <= kNMax && kNMax <= kMaxTokens,
              "the instance's token range: whole requests inside 16 .. 512");

// ---- attention item (one item = (token, segment), 16 tiles of 128 keys at most per token) ----
// Segments per token: the largest G in {8, 4, 2, 1} whose N G items fit one round of the grid (else
// 1). Changes the merge tree (numerics): exported.
M3IA_POLICY_HD constexpr int item_segments(int n_tokens) {
  return n_tokens * 8 <= kGrid ? 8 : n_tokens * 4 <= kGrid ? 4 : n_tokens * 2 <= kGrid ? 2 : 1;
}
// Item placement (numerics-neutral: an item's values depend on its inputs only): item k of a call
// runs on the CTA whose position is k, position = (cta - kItemCta0) mod kGrid, so the items start
// on CTA 36 and reach CTAs 0..35 (a main and a tail PROJ unit each, the CTAs that leave PROJ last)
// only past 112 items.
constexpr int kItemCta0 = 36;
M3IA_POLICY_HD constexpr int item_position(int cta) { return (cta + kGrid - kItemCta0) % kGrid; }
// At G = 4 the item positions past kGrid - kItemCta0 = 112 run on CTAs 35 down to 0
// (item_position_n(cta, N) = 147 - cta for cta < 36), so that at B = 4 items 112 .. 127 run on CTAs
// 35 .. 20 instead of 0 .. 15: four of them on CTAs without a NORM task (32 .. 35), and the mergers
// of tokens 0 .. 19 (CTAs 0 .. 19) are item-free; G = 8 keeps item_position (its OPROJ weight
// sharers are the item-free CTAs 16 .. 35), and B = 3 has no position past 112. Numerics-neutral
// (an item's values depend on its inputs only). item_cta_n is the inverse (static_assert
// item_positions_ok).
M3IA_POLICY_HD constexpr bool item_wrap_reverse(int n_tokens) {
  return item_segments(n_tokens) == 4;
}
M3IA_POLICY_HD constexpr int item_position_n(int cta, int n_tokens) {
  return item_wrap_reverse(n_tokens) && cta < kItemCta0 ? kGrid - 1 - cta : item_position(cta);
}
M3IA_POLICY_HD constexpr int item_cta_n(int k, int n_tokens) {
  return k < kGrid - kItemCta0
             ? k + kItemCta0
             : (item_wrap_reverse(n_tokens) ? kGrid - 1 - k : k - (kGrid - kItemCta0));
}
// Dedicated segment mergers (scheduling only, the same merge per token, at G = 8 and G = 4): token
// tok's G segment records are merged into its O image by CTA merger_cta(tok, N), whose loading
// threads (consumer warps 0 .. 7; warps 8 .. 11 read no record and only join the merge's final
// barrier) poll the token's kCntPvIn word with acquire loads after the CTA's own item (each loading
// thread's record loads follow its own acquire); the items arrive with a non-returning release. G =
// 8 (B = 2): CTA tok (CTAs 0 .. 15: no OPROJ unit; their own items 112 .. 127 first). G = 4
// (idle_mergers below: B = 3 and B = 4): CTA tok as well (no OPROJ unit; at B = 3 no item, at B = 4
// CTAs 0 .. 19 no item and CTAs 20 .. 31 after their own items 127 .. 116); a G = 4 call without
// CTA-tok mergers would merge on the token's segment-0 item CTA, before its own OPROJ unit (none in
// this instance). A merger waits only for its token's item arrivals; an item never waits on a
// merger, and a merger's own item arrives before its poll in program order, so every merge
// completes; no merge waits on an OPROJ unit.
M3IA_POLICY_HD constexpr bool dedicated_merge(int n_tokens) { return item_segments(n_tokens) >= 4; }
// Every N of the instance merges on dedicated mergers (static_assert below): the item phase has no
// last-arrival merge.
M3IA_POLICY_HD constexpr bool dedicated_merge_all(int n0, int n1) {
  for (int n = n0; n <= n1; n += kTokPerReq)
    if (!dedicated_merge(n))
      return false;
  return true;
}
constexpr bool kDedicatedMergeAll = dedicated_merge_all(kNMin, kNMax);
static_assert(kDedicatedMergeAll,
              "every call of the instance has dedicated token mergers (G >= 4)");
// At G = 4 with N <= kItemCta0 (B = 3 and B = 4) token tok's merger is CTA tok (CTAs 0 .. 31: no
// OPROJ unit, CTAs 0 .. 35 of the one-group placement have none; at B = 3 no item either:
// positions >= N G), so that no item or OPROJ CTA waits behind a merge. Every merger's loading
// threads (consumer warps 0 .. 7) poll the token's arrival word with their own acquire loads until
// all G arrivals are in; a merger with an item (B = 4, CTAs 20 .. 31) does so after its item.
M3IA_POLICY_HD constexpr bool idle_mergers(int n_tokens) {
  return item_segments(n_tokens) == 4 && n_tokens <= kItemCta0;
}
M3IA_POLICY_HD constexpr int merger_cta(int tok, int n_tokens) {
  return item_segments(n_tokens) == 8 || idle_mergers(n_tokens)
             ? tok
             : (kItemCta0 + tok * item_segments(n_tokens)) % kGrid;
}
// The token a CTA merges (-1: none).
M3IA_POLICY_HD constexpr int merger_token(int cta, int n_tokens) {
  const int g = item_segments(n_tokens), k = item_position_n(cta, n_tokens);
  return g == 8 || idle_mergers(n_tokens) ? (cta < n_tokens && cta < kItemCta0 ? cta : -1)
                                          : (k < n_tokens * g && k % g == 0 ? k / g : -1);
}
M3IA_POLICY_HD constexpr bool mergers_ok(int n0, int n1) {
  for (int n = n0; n <= n1; n += kTokPerReq) {
    if (!dedicated_merge(n))
      return false;
    for (int tok = 0; tok < n; ++tok) {
      const int m = merger_cta(tok, n);
      if (m < 0 || m >= kGrid || merger_token(m, n) != tok)
        return false;
      if (item_segments(n) == 8 &&
          m >= kItemCta0) // the G = 8 mergers carry no OPROJ unit (CTAs 36 .. 147)
        return false;
      if (idle_mergers(n) && m >= kItemCta0) // B = 3 / 4: no OPROJ unit (B = 3: no item either)
        return false;
    }
    for (int cta = 0; cta < kGrid; ++cta)
      if (merger_token(cta, n) >= 0 && merger_cta(merger_token(cta, n), n) != cta)
        return false;
  }
  return true;
}
static_assert(mergers_ok(kNMin, kNMax),
              "the mergers: one token per merger CTA, a bijection onto the call's tokens");
M3IA_POLICY_HD constexpr bool item_positions_ok(int n0, int n1) {
  for (int n = n0; n <= n1; n += kTokPerReq)
    for (int cta = 0; cta < kGrid; ++cta) {
      const int k = item_position_n(cta, n);
      if (k < 0 || k >= kGrid || item_cta_n(k, n) != cta)
        return false;
    }
  return true;
}
static_assert(item_positions_ok(kNMin, kNMax) && item_position_n(35, 32) == 112 &&
                  item_position_n(0, 16) == 112,
              "item positions: a permutation of the CTAs per N, item_cta_n its inverse");
static_assert(!idle_mergers(16) && idle_mergers(24) && idle_mergers(32) && merger_cta(5, 24) == 5 &&
                  merger_cta(5, 32) == 5,
              "CTA-tok mergers at B = 3 / 4 (no OPROJ unit; B = 3 item-free) and B = 2 (G = 8 on "
              "CTAs 0 .. 15)");
// Item tickets added per call: the first kGrid items are placed statically, every CTA fails one
// claim.
M3IA_POLICY_HD constexpr uint32_t item_ticket_increment(int n_tokens) {
  return uint32_t(n_tokens * item_segments(n_tokens) > kGrid ? n_tokens * item_segments(n_tokens)
                                                             : kGrid);
}
// Segment arrivals per token and call (empty segments arrive too).
M3IA_POLICY_HD constexpr int item_segment_arrivals(int n_tokens) { return item_segments(n_tokens); }

// ---- NORM: (token, slice) tasks, one CTA (all its threads) per task ----
// Each task reduces the whole row, so the results do not depend on the slicing. Task k = 2 tok +
// slice on the CTA at NORM position k (norm_position below; numerics-neutral). The X-ready lines
// get one arrival per task on each replica: 2 per token (the ABI's x_ready_arrivals).
constexpr int kNormSlices = 2;
constexpr int kNormCta0 = 36;
static_assert(kNormCta0 >= 0 && kNormCta0 < kGrid, "NORM placement");
// Task k on the CTA at NORM position k: positions 0 .. 31 on CTAs 36 .. 67 (tokens 0 .. 15; one
// main PROJ unit, no tail unit each), 32 .. 63 on CTAs 0 .. 31 (B = 3 / 4: the tasks of
// tokens >= 16, which issue their row loads only after the request table read), then CTAs 68 ..
// 147, then 32 .. 35. A NORM CTA issues its PROJ ring pages only after its task, and CTAs 68 .. 99
// run QKFIN tasks at B = 3 / 4 after their PROJ boundary, while CTAs 0 .. 31 run none (token
// mergers; B = 4 CTAs 20 .. 31 with items 127 .. 116; their PROJ end has slack). Numerics-neutral.
M3IA_POLICY_HD constexpr int norm_position(int cta) {
  return cta >= kNormCta0 && cta < kNormCta0 + 32 ? cta - kNormCta0
         : cta < 32                               ? cta + 32
         : cta >= kNormCta0 + 32                  ? cta - 4
                                                  : cta + (kGrid - 36);
}
M3IA_POLICY_HD constexpr bool norm_order_ok() {
  for (int p = 0; p < kGrid; ++p) {
    int hits = 0;
    for (int cta = 0; cta < kGrid; ++cta)
      hits += norm_position(cta) == p ? 1 : 0;
    if (hits != 1)
      return false;
  }
  return true;
}
static_assert(
    norm_order_ok() && norm_position(36) == 0 && norm_position(0) == 32 &&
        norm_position(68) == 64 && norm_position(32) == 144 && 2 * kNMax <= 64,
    "NORM order: a permutation of the CTAs; every task of the instance on positions 0 .. 63");

// ---- unit B stages (PROJ and OPROJ; numerics-neutral: a result column depends on its own token
//   only) ----
// An instance whose calls have at most 32 tokens (one pass) runs every unit pass on the engine's
// eight compact B stages (ia_attn_unit.cuh: every stage of a pass, up to eight, issued at the gate,
// MMA N = the pass width rounded up to 16) instead of the two 128-token stages. A function of the
// instance's token range, so every unit phase of every call agrees on it.
constexpr int kUnitCompactTokens = 32; // eight 32-token compact B stages
constexpr bool kUnitCompact = kNMax <= kUnitCompactTokens;

// ---- PROJ placement (numerics-neutral; the K split partition below is not) ----
// Main unit u < 136 (tile u / 4, K split u % 4, 7 pages) on CTA u. Tail unit tu < 28 ta (tile tu /
// 14, K split tu % 14, 2 pages): tu < 48 on CTA 136 + tu / 4, the others on CTA tu - 48 with its
// main unit (at most 7 + 2 pages per CTA), at every N of the instance (proj_tail_cta below). A CTA
// runs its units of each 128-token pass in this order: tail units by index, then the main unit
// (tail-first). Every N of this instance: four tail units per tail-only CTA 136 .. 147 (tail units
// 0 .. 47), the rest one per CTA 0 .. (tu - 48), at most one per main CTA (proj_tail_ok).
constexpr int kProjMainUnits = 136;
constexpr int kProjTailCta0 = 136;
constexpr int kProjTailCtas = kGrid - kProjTailCta0; // 12
M3IA_POLICY_HD constexpr int proj_tail_per_cta(int) { return 4; }
M3IA_POLICY_HD constexpr int proj_tail_on_tail_ctas(int n) {
  return kProjTailCtas * proj_tail_per_cta(n);
}
M3IA_POLICY_HD constexpr int proj_tail_cta(int tu, int n) {
  return tu < proj_tail_on_tail_ctas(n) ? kProjTailCta0 + tu / proj_tail_per_cta(n)
                                        : tu - proj_tail_on_tail_ctas(n);
}
// The tail unit index of main CTA cta (one at most; the caller compares it with the call's tail
// unit count 28 ta: an index past 28 ta - 1 is no unit).
M3IA_POLICY_HD constexpr int proj_main_cta_tail(int cta, int n) {
  return proj_tail_on_tail_ctas(n) + cta;
}
// Checked over the ABI's whole domain of the tail head count, ta <= 4 (kTailMaxHeads,
// batch_layout.h): tail units 48 .. 111 (ta = 4) go one per main CTA 0 .. 63.
M3IA_POLICY_HD constexpr bool proj_tail_ok(int n0, int n1) {
  for (int n = n0; n <= n1; n += kTokPerReq)
    for (int tu = 0; tu < ::m3batch::kTailMaxHeads * 28;
         ++tu) { // 28 = 2 tiles x 14 K splits per tail head
      const int c = proj_tail_cta(tu, n);
      if (c < 0 || c >= kGrid)
        return false;
      if (c < kProjMainUnits
              ? proj_main_cta_tail(c, n) != tu
              : (tu / proj_tail_per_cta(n) + kProjTailCta0 != c || tu >= proj_tail_on_tail_ctas(n)))
        return false;
    }
  return true;
}
static_assert(kProjMainUnits == kProjTailCta0 && proj_tail_ok(kNMin, kNMax) &&
                  proj_tail_cta(47, 24) == kGrid - 1 && proj_tail_cta(48, 24) == 0 &&
                  proj_tail_cta(47, 16) == kGrid - 1 && proj_tail_cta(48, 16) == 0,
              "PROJ placement: every tail unit of ta <= 4 has a CTA, at most one per main CTA; "
              "four per tail-only CTA at every N");

// ---- PROJ ring prefill of the CTAs without a NORM task ----
// Numerics-neutral (when the weight pages are copied, not which). true = such a CTA with a single
// PROJ unit (a main unit: ia_tp7m_proj.cuh phase_proj) issues the first page of its pre-gate ring
// prefill alone and the rest of it once that page landed, so that the grid's prefill burst at the
// PROJ start is smaller while the NORM tasks' row loads, issued at the entry and HBM-latency
// critical, are in flight. True at every N of the instance (N = 16 / 24 / 32): at every N the NORM
// tasks' row loads release X-ready, which every PROJ unit's gate waits for. The staggered CTA
// copies the same pages with the same barriers and arrivals; only pages 1 .. pf - 1 are issued
// after page 0 landed.
M3IA_POLICY_HD constexpr bool proj_staggered_prefill(int n_tokens) {
  return n_tokens >= kNMin && n_tokens <= kNMax;
}
// The K head's PROJ units (main units 128 .. 135 = tiles 32 and 33 x K splits 0 .. 3 on CTAs 128 ..
// 135, one main unit each, no NORM task and no tail unit at every N of the instance: norm_position,
// proj_tail_cta) fill all kRingSlots ring slots before the X-ready gate, take no prefill stagger
// and L2-prefetch their pages from kRingSlots on as their PROJ starts (ia_tp7m_proj.cuh
// phase_proj), so that the K head's PROJ partials, whose QKFIN tasks write the K8 records every
// item injects and the step's K rows, complete earlier. Weights of this call only (when and how
// they are copied, not which: numerics-neutral).
constexpr int kProjKHeadCta0 = 2 * 16 * 4,
              kProjKHeadCtas = 2 * 4; // tiles 2 x 16, 2 x 16 + 1; 4 K splits each
M3IA_POLICY_HD constexpr bool proj_k_head_cta(int cta) {
  return cta >= kProjKHeadCta0 && cta < kProjKHeadCta0 + kProjKHeadCtas;
}
static_assert(kProjKHeadCta0 + kProjKHeadCtas == kProjMainUnits &&
                  norm_position(kProjKHeadCta0) >= 2 * kNMax &&
                  norm_position(kProjKHeadCta0 + kProjKHeadCtas - 1) >= 2 * kNMax,
              "the K head's PROJ units: the last eight main units, on CTAs without a NORM task");

// ---- QKFIN: (head, token) warp tasks, heads 0..15 main, 16 the K head, 17.. the tail heads ----
// The CTA at position k of the QKFIN order (k += kGrid) runs warp tasks m = 8 k + w on consumer
// warp w (ia_tp7m_qkfin.cuh phase_qkfin; numerics-neutral: a task's values depend on its inputs
// only). Tasks m < N are the K head's (token index m: request m % B, token row m / B), on the first
// N / 8 positions; the others m' = m - N take head position m' % (heads - 1) (qkfin_head_at below,
// never the K head: qkfin_k_last), request (m' / (heads - 1)) % B, token row (m' / (heads - 1)) /
// B. The order puts the tasks on the CTAs whose PROJ units end first (a task starts after its CTA's
// PROJ boundary): CTAs 100..135 (one main unit, no NORM task, no tail unit), then CTAs 99 down to
// 36 (one main unit; the NORM tasks of tokens 0 .. 15 sit on CTAs 36 .. 67, those of tokens 16 ..
// 31 on CTAs 0 .. 31, norm_position), then 136..147 (four tail units), then 0..35 (a main and a
// tail unit for ta = 3). B <= 4 calls use at most 4 (17 + ta) <= 84 positions (8 warp tasks each;
// ta <= 4, the ABI's kTailMaxHeads), all among the first 100.
constexpr int kQkfinCtaA = 100, kQkfinCtaB = 136, kQkfinCtaC = 36;
M3IA_POLICY_HD constexpr int qkfin_position(int cta) {
  return cta >= kQkfinCtaA && cta < kQkfinCtaB ? kQkfinCtaB - 1 - cta // 0 .. 35
         : cta >= kQkfinCtaC && cta < kQkfinCtaA
             ? (kQkfinCtaB - kQkfinCtaA) + (kQkfinCtaA - 1 - cta)         // 36 .. 99
         : cta >= kQkfinCtaB ? cta - kQkfinCtaB + kQkfinCtaB - kQkfinCtaC // 100 .. 111
                             : cta + (kGrid - kQkfinCtaC);                // 112 .. 147
}
M3IA_POLICY_HD constexpr bool qkfin_order_ok() {
  // a bijection of the CTAs onto the positions 0 .. kGrid - 1
  for (int p = 0; p < kGrid; ++p) {
    int hits = 0;
    for (int cta = 0; cta < kGrid; ++cta)
      hits += qkfin_position(cta) == p ? 1 : 0;
    if (hits != 1)
      return false;
  }
  return true;
}
static_assert(qkfin_order_ok() && qkfin_position(135) == 0 && qkfin_position(100) == 35 &&
                  qkfin_position(99) == 36 && qkfin_position(36) == 99 &&
                  qkfin_position(136) == 100 && qkfin_position(0) == 112,
              "QKFIN order: a permutation of the CTAs");

// Head at position p of a token's 17 + ta QKFIN heads (heads 0 .. 15 main, 16 the K head, 17 .. 16
// + ta the tail heads, ta <= 4): tail head t at position t floor((17 + ta) / ta), the other
// positions heads 0 .. 16 in order, so that any eight consecutive positions hold at most two tail
// heads (a tail head sums 14 K-split partials, a main head 4: a CTA's eight QKFIN warps never load
// more than two of them). Numerics-neutral (each warp's result is its own).
M3IA_POLICY_HD constexpr int qkfin_head_at(int p, int ta) {
  const int h = 17 + ta, s = ta > 0 ? h / ta : h;
  if (ta > 0 && p % s == 0 && p / s < ta)
    return 17 + p / s;
  const int before = ta > 0 ? ((p + s - 1) / s < ta ? (p + s - 1) / s : ta) : 0;
  return p - before;
}
M3IA_POLICY_HD constexpr bool qkfin_heads_ok(int ta) {
  const int h = 17 + ta;
  for (int p = 0; p < h; ++p) {
    const int x = qkfin_head_at(p, ta);
    if (x < 0 || x >= h)
      return false;
    for (int q = p + 1; q < h; ++q)
      if (qkfin_head_at(q, ta) == x)
        return false;
    int tails = 0;
    for (int w = 0; w < 8; ++w)
      tails += qkfin_head_at((p + w) % h, ta) >= 17 ? 1 : 0;
    if (tails > 2)
      return false;
  }
  return true;
}
static_assert(qkfin_heads_ok(0) && qkfin_heads_ok(1) && qkfin_heads_ok(2) && qkfin_heads_ok(3) &&
                  qkfin_heads_ok(4),
              "QKFIN head order: a permutation of the 17 + ta heads, at most two tail heads in any "
              "eight positions");
// The K head is the last position of the order (16 + ta), so positions 0 .. 15 + ta hold every
// other head once, and at most two tail heads lie in any eight cyclically consecutive positions of
// such a block.
M3IA_POLICY_HD constexpr bool qkfin_k_last(int ta) {
  const int h = 17 + ta, hq = h - 1;
  if (qkfin_head_at(hq, ta) !=
      16) // the K head (head index kMaxHeads = 16: static_assert in ia_tp7m_qkfin.cuh)
    return false;
  for (int p = 0; p < hq; ++p) {
    if (qkfin_head_at(p, ta) == 16)
      return false;
    int tails = 0;
    for (int w = 0; w < 8; ++w)
      tails += qkfin_head_at((p + w) % hq, ta) >= 17 ? 1 : 0;
    if (tails > 2)
      return false;
  }
  return true;
}
static_assert(qkfin_k_last(0) && qkfin_k_last(1) && qkfin_k_last(2) && qkfin_k_last(3) &&
                  qkfin_k_last(4),
              "QKFIN: the K head last in the head order, tail spacing kept without it");

// ---- PROJ tail (the rank's tail Q heads, 2 tiles each): K splits of the 28 pages; changes the
//   QKFIN slot sum ----
constexpr int kProjTailKSplits = 14; // 2-page units
static_assert(2 * kProjTailKSplits == 28, "28 tail units per tail head (proj_tail_ok)");
// ---- OPROJ token groups (numerics-neutral: every column depends on its own token only) ----
constexpr int kOprojGroupTokens = 128;
M3IA_POLICY_HD constexpr int oproj_groups(int n_tokens) {
  return (n_tokens + kOprojGroupTokens - 1) / kOprojGroupTokens;
}

// ---- OPROJ K split of a pair ----
// The split point changes the rounding of the two FP32 partials, not the pair protocol. The kh = 0
// unit of a (group, tile) pair takes the Wo pages 0 .. k0 - 1, the kh = 1 unit the rest of the
// rank's live Wo pages, k0 .. L - 1 (L = wo_live_pages(ta) in ia_tp7m_oproj.cuh, 14 at ta = 2, 15
// at ta = 3 / 4; k0 = oproj_kh0_pages_live(N, L) below): the kh = 1 unit, which only stores its
// partial and arrives on the pair line, gets the shorter K range, so its partial is published while
// the kh = 0 unit still runs its MMAs (the pair wait leaves the kh = 0 critical path).
// oproj_kh0_pages = 10 at every N of the instance. The kernel's OPROJ (and PROJ) passes are dual
// passes (ia_attn_unit.cuh pass_mainloop: page j into sub-accumulator j mod 2 from MMA lane j mod
// 2, the two summed with round-to-nearest), so a unit's truncating TMEM chains are its even and odd
// pages; oproj_kh0_chain2 serves oproj_chains_ok only (the bound it checks, at most 8 pages per
// chain, holds a fortiori) and does not select the kernel's chains.
M3IA_POLICY_HD constexpr int oproj_kh0_pages(int) { return 10; }
// The split of a rank whose live Wo pages are L (14 at ta = 2, 15 at ta = 3 / 4): 9 / 5 at L <= 14
// (the kh = 1 unit keeps five pages, as at ta = 3), else oproj_kh0_pages(N) (10 / 5).
M3IA_POLICY_HD constexpr int oproj_kh0_pages_live(int n_tokens, int live_pages) {
  return live_pages <= 14 ? oproj_kh0_pages(n_tokens) - 1 : oproj_kh0_pages(n_tokens);
}
M3IA_POLICY_HD constexpr int oproj_kh0_chain2(int n_tokens) {
  return oproj_kh0_pages(n_tokens) > 8 ? (oproj_kh0_pages(n_tokens) + 1) / 2 : 0;
}
M3IA_POLICY_HD constexpr bool oproj_chains_ok(int n0, int n1) {
  for (int n = n0; n <= n1; n += kTokPerReq) {
    const int k0 = oproj_kh0_pages(n), c = oproj_kh0_chain2(n);
    const int longest = c > 0 ? (c > k0 - c ? c : k0 - c) : k0;
    if (k0 < 8 || k0 >= 15 || longest > 8 || 15 - k0 > 7)
      return false;
  }
  return true;
}
static_assert(oproj_chains_ok(kNMin, kNMax),
              "OPROJ pair: every truncating TMEM chain at most 8 pages");
static_assert(oproj_kh0_pages(16) >= 8 && oproj_kh0_pages(512) < 15,
              "both K halves of an OPROJ pair keep pages");

// ---- export (host checks): the numerics-relevant policy values of a token count ----
struct PolicyDump {
  int32_t n_tokens;
  int32_t item_segments;
  int32_t proj_tail_ksplits;
  int32_t oproj_group_tokens;
  int32_t reserved[4];
};
M3IA_POLICY_HD constexpr PolicyDump policy_dump(int n_tokens) {
  return PolicyDump{
      n_tokens, item_segments(n_tokens), kProjTailKSplits, kOprojGroupTokens, {0, 0, 0, 0}};
}
// The allowed value sets of the exported policy (a changed table must stay inside them).
M3IA_POLICY_HD constexpr bool policy_allowed(const PolicyDump &p) {
  return (p.item_segments == 1 || p.item_segments == 2 || p.item_segments == 4 ||
          p.item_segments == 8) &&
         (p.proj_tail_ksplits == 2 || p.proj_tail_ksplits == 7 || p.proj_tail_ksplits == 14) &&
         p.oproj_group_tokens % 16 == 0;
}

static_assert(item_segments(16) == 8 && item_segments(64) == 2 && item_segments(72) == 2 &&
                  item_segments(128) == 1 && item_segments(136) == 1 && item_segments(512) == 1,
              "boundary values: B = 2 -> G 8, B = 8 / 9 -> G 2, B >= 16 -> G 1");

} // namespace tp7m_policy
} // namespace m3ia
