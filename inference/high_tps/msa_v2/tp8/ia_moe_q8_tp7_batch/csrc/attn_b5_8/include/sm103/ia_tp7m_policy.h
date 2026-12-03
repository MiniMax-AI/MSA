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
// Item gather depth (scheduling only: results are bitwise the same for every depth): the tiles'
// cp.async groups in flight per producer thread before the oldest is signaled (ia_tp7m_item.cuh
// producer_loop: one unsignaled tile in registers). Every tile of an item is gathered in ITEM, the
// static item's first one at ITEM's start, while WG0 / WG1 poll the item's Q8 records.
constexpr int kItemGatherDepth = 2;
// Static item placement (numerics-neutral): item k < N G on CTA kGrid - 1 - item_shift(N) -
// item_offset(G, k) (item_offset below: the items' order below the range's top). The shift moves
// the items below the PROJ tail CTAs (kProjTailCta0 .. kGrid - 1: three tail units each, i.e.
// three passes with their epilogues before QKFIN) by at most the 12 tail CTAs, and only as far as
// at least 40 CTAs below the items stay item-free (room = kGrid - N G - 40: the item-free low CTAs
// hold the OPROJ K-half-0 units and do the K-half-1 Wo prefetch): B 5 / 6: 12 (items on CTAs
// 56 .. 135 / 40 .. 135), B 7 / 8: 0 (items on 36 .. 147 / 20 .. 147). The NORM tasks run on CTAs
// kNormCta0 .. kNormCta0 + N - 1 (below), so static items share CTAs with NORM tasks at every B of
// this instance.
M3IA_POLICY_HD constexpr int item_shift(int n_tokens) {
  const int room = kGrid - n_tokens * item_segments(n_tokens) -
                   40;          // CTAs past the N G items and 40 item-free CTAs
  const int tail = kGrid - 136; // the PROJ tail CTAs
  return room <= 0 ? 0 : room < tail ? room : tail;
}
// The items' order inside that CTA range (numerics-neutral): at G = 2 item k = 2 tok + g sits at
// offset item_offset(2, k) = 4 (tok / 2) + tok % 2 + 2 (1 - g) below the range's top, i.e. in each
// block of four CTAs the segment-1 items of tokens 2 u, 2 u + 1 on the upper two and their mergers
// (segment 0) two CTAs below them, rather than each token's two segments on adjacent CTAs; every
// other G keeps offset k. A bijection of 0 .. N G - 1 onto itself for every N of the instance
// (static_assert).
M3IA_POLICY_HD constexpr int item_offset(int G, int k) {
  return G == 2 ? 4 * (k / 4) + (k / 2) % 2 + 2 * (1 - k % 2) : k;
}
M3IA_POLICY_HD constexpr int item_at_offset(int G, int o) {
  return G == 2 ? 4 * (o / 4) + 2 * (o % 2) + 1 - (o % 4) / 2 : o;
}
M3IA_POLICY_HD constexpr int static_item_cta(int n_tokens, int k) {
  return kGrid - 1 - item_shift(n_tokens) - item_offset(item_segments(n_tokens), k);
}
// the static item of CTA cta, -1 when it holds none
M3IA_POLICY_HD constexpr int static_item_of_cta(int n_tokens, int cta) {
  const int o = kGrid - 1 - item_shift(n_tokens) - cta;
  return o >= 0 && o < n_tokens * item_segments(n_tokens) &&
                 (n_tokens * item_segments(n_tokens) <= kGrid)
             ? item_at_offset(item_segments(n_tokens), o)
             : -1;
}
constexpr bool item_offsets_bijective() {
  for (int n = kNMin; n <= kNMax; n += kTokPerReq) {
    const int G = item_segments(n), m = n * G;
    if (G == 2 && m % 4 != 0)
      return false;
    for (int k = 0; k < m; ++k)
      if (item_offset(G, k) < 0 || item_offset(G, k) >= m ||
          item_at_offset(G, item_offset(G, k)) != k)
        return false;
  }
  return true;
}
static_assert(item_offsets_bijective(),
              "the static items' order is a permutation of their CTA range at every N");
// Item tickets added per call: the first kGrid items are placed statically, every CTA fails one
// claim.
M3IA_POLICY_HD constexpr uint32_t item_ticket_increment(int n_tokens) {
  return uint32_t(n_tokens * item_segments(n_tokens) > kGrid ? n_tokens * item_segments(n_tokens)
                                                             : kGrid);
}
// Segment arrivals per token and call (empty segments arrive too).
M3IA_POLICY_HD constexpr int item_segment_arrivals(int n_tokens) { return item_segments(n_tokens); }

// ---- NORM: one task per token (both slices of the row: the row is read and reduced once;
//   numerics-neutral) ----
// Token tok on CTA kNormCta0 + tok (56 .. 56 + N - 1 <= 119): a NORM CTA starts its PROJ ring loads
// only after its task, so the tasks sit on CTAs with a single 7-page main unit (48 .. 135), neither
// on the CTAs 0 .. 47 that run a main and a tail unit (9 pages; they stream their pages from the
// entry) nor on the tail CTAs 136 .. 147 (three 2-page tail units each, whose 14 K splits gate the
// tail heads' QKFIN). The start kNormCta0 = 56 is the one value for every N of the instance
// (static_assert below: every N's tasks on the single-main-unit CTAs). The task adds 2 (its two
// slices) to each X-ready replica line: 2 per token (the ABI's x_ready_arrivals, whatever the
// slicing).
constexpr int kNormSlices = 2; // slices of a row (the X-ready arrivals per token)
constexpr int kNormCta0 = 56;  // token tok on CTA kNormCta0 + tok
M3IA_POLICY_HD constexpr int norm_token_of_cta(int cta) {
  return cta - kNormCta0;
} // a task when 0 <= . < N
// A CTA that holds no NORM task at any N of the instance (outside kNormCta0 .. kNormCta0 + kNMax -
// 1): its producer warps issue the first A page of its first PROJ unit at the entry, before the
// grid wait (weights only, ia_tp7m_body.cuh).
M3IA_POLICY_HD constexpr bool proj_early_cta(int cta) {
  return cta < kNormCta0 || cta >= kNormCta0 + kNMax;
}
// the CTA's task exists in every call of the instance (N >= kNMin)
M3IA_POLICY_HD constexpr bool norm_sure_cta(int cta) {
  return norm_token_of_cta(cta) >= 0 && norm_token_of_cta(cta) < kNMin;
}
static_assert(kNormCta0 + kNMax <= kGrid && kNormCta0 + kNMax <= 136 && kNormCta0 >= 48,
              "one NORM CTA per token, on the CTAs with a single 7-page main unit (48 .. 135, "
              "below the PROJ tail CTAs) at every N");

// ---- PROJ placement (numerics-neutral; the K split partition below is not) ----
// Main unit u < 136 (tile u / 4, K split u % 4, 7 pages) on CTA u. Tail unit tu < 28 ta (tile tu /
// 14, K split tu % 14, 2 pages): tu < 36 on CTA 136 + tu / 3, the others on CTA tu - 36 after its
// main unit (at most 7 + 2 pages per CTA; a tail CTA runs 3 units, about one main unit plus one
// tail unit of time). A CTA runs its units of each 128-token pass in this order: a CTA with a main
// and a tail unit (0 .. 47) its tail unit, then its main unit (ia_tp7m_proj.cuh unit_at); every
// other CTA its one main unit or its tail units by index.
constexpr int kProjMainUnits = 136;
constexpr int kProjTailCta0 = 136;
constexpr int kProjTailPerCta = 3;
constexpr int kProjTailOnTailCtas = (kGrid - kProjTailCta0) * kProjTailPerCta; // 36
M3IA_POLICY_HD constexpr int proj_tail_cta(int tu) {
  return tu < kProjTailOnTailCtas ? kProjTailCta0 + tu / kProjTailPerCta : tu - kProjTailOnTailCtas;
}
static_assert(
    kProjMainUnits == kProjTailCta0 &&
        ::m3batch::kTailMaxHeads * 28 - kProjTailOnTailCtas <= kProjMainUnits &&
        proj_tail_cta(kProjTailOnTailCtas - 1) == kGrid - 1 &&
        proj_tail_cta(kProjTailOnTailCtas) == 0,
    "PROJ placement: every tail unit of every ta <= kTailMaxHeads (the ABI's 4) has a CTA");

// ---- QKFIN: (head, request) tasks, heads 0..15 main, 16 the K head, 17.. the tail heads ----
// Task k = (head order k / B, request k % B), head-major with the main heads 0 .. 5 last
// (ia_tp7m_qkfin.cuh qk_task_head); job (k, token j) = 8 k + j on CTA (8 k + j) mod kGrid, one warp
// per token 8 b + j (numerics-neutral).

// ---- PROJ tail (the rank's tail Q heads, 2 tiles each): K splits of the 28 pages; changes the
//   QKFIN slot sum ----
constexpr int kProjTailKSplits = 14; // 2-page units
// ---- OPROJ token groups (numerics-neutral: every column depends on its own token only) ----
constexpr int kOprojGroupTokens = 128;
M3IA_POLICY_HD constexpr int oproj_groups(int n_tokens) {
  return (n_tokens + kOprojGroupTokens - 1) / kOprojGroupTokens;
}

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

static_assert(item_shift(40) == 12 && item_shift(48) == 12 && item_shift(56) == 0 &&
                  item_shift(64) == 0 && kGrid - 1 - item_shift(40) - (40 * 2 - 1) == 56 &&
                  kGrid - 1 - item_shift(64) - (64 * 2 - 1) == 20,
              "static items: below the PROJ tail CTAs where 40 item-free CTAs stay below them");
// every item k < N G of every N of the instance on a CTA of the grid, and static_item_of_cta its
// inverse (each item is tested: item_offset does not put item N G - 1 on the range's lowest CTA)
constexpr bool static_items_fit() {
  for (int n = kNMin; n <= kNMax; n += kTokPerReq) {
    if (n * item_segments(n) > kGrid)
      return false;
    for (int k = 0; k < n * item_segments(n); ++k) {
      const int cta = static_item_cta(n, k);
      if (cta < 0 || cta >= kGrid || static_item_of_cta(n, cta) != k)
        return false;
    }
  }
  return true;
}
static_assert(static_items_fit(),
              "every call of the instance places all N G items statically (static_item_of_cta)");

} // namespace tp7m_policy
} // namespace m3ia
