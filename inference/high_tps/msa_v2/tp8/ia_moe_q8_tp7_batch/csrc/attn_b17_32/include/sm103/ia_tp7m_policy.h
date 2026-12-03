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
// Item pipeline depth (scheduling only: results are bitwise the same for every depth): gather
// groups in flight per producer thread before the oldest is signaled.
constexpr int kItemGatherDepth = 2;
// Item tickets added per call: the first kGrid items are placed statically, every CTA fails one
// claim.
M3IA_POLICY_HD constexpr uint32_t item_ticket_increment(int n_tokens) {
  return uint32_t(n_tokens * item_segments(n_tokens) > kGrid ? n_tokens * item_segments(n_tokens)
                                                             : kGrid);
}
// Segment arrivals per token and call (empty segments arrive too).
M3IA_POLICY_HD constexpr int item_segment_arrivals(int n_tokens) { return item_segments(n_tokens); }

// ---- NORM by token (ia_tp7m_norm.cuh): the token's group reduces its whole row once, so the
//   results do not depend on the slicing ----
// Token tok on CTA tok mod kGrid (slot r = tok / kGrid), coded by a group of 4 consumer warps (all
// 8 when the CTA has one token); after the stores of the CTA's tokens one batched arrival of 2 x
// (the CTA's tokens) on each X-ready replica: 2 per token in total (the ABI's x_ready_arrivals;
// numerics-neutral).
constexpr int kNormSlices = 2;
constexpr int kNormWarps = 8; // consumer warps of a CTA
static_assert(kNormSlices * kMaxTokens <= kGrid * kNormWarps,
              "every NORM task has a warp in one round");

// ---- PROJ placement (numerics-neutral; the K split partition below is not) ----
// Main unit u < 136 (tile u / 4, K split u % 4, 7 pages) on CTA u. Tail unit tu < 28 ta (tile tu /
// 14, K split tu % 14, 2 pages): tu < proj_tail_on_tail_ctas(N) on CTA 136 + tu /
// proj_tail_per_cta(N), the others on CTA 135 - (tu - proj_tail_on_tail_ctas(N)) after its main
// unit (proj_tail_cta below, checked by the static_asserts; ia_tp7m_proj.cuh cta_units forms the
// CTA's unit list by the same mapping; at most 7 + 2 pages per CTA): 2 per tail CTA and overflow
// from 24 for N <= 144 (the wide pass), 3 per tail CTA and overflow from 36 above (the big pass). A
// CTA runs its units in this order: main unit, then tail units by index; this segment (N = 136 ..
// 256) runs one pass per unit over all N tokens (wide N <= 144, big 144 < N <= 256).
constexpr int kProjMainUnits = 136;
constexpr int kProjTailCta0 = 136;
constexpr int kProjTailPerCta =
    3; // the big pass (N > 144): 3 per tail CTA; the wide pass 2 (proj_tail_per_cta)
// The tail units per tail CTA as a function of N (placement only, numerics-neutral): 2 for the wide
// PROJ pass (N <= 144), kProjTailPerCta = 3 for the big pass (N > 144); the overflow tail units run
// after the main units of CTAs kProjTailCta0 - 1, - 2, .. (the CTAs with the fewest items under the
// static item placement).
M3IA_POLICY_HD constexpr int proj_tail_per_cta(int n_tokens) {
  return n_tokens <= 144 ? 2 : kProjTailPerCta;
}
M3IA_POLICY_HD constexpr int proj_tail_on_tail_ctas(int n_tokens) {
  return (kGrid - kProjTailCta0) * proj_tail_per_cta(n_tokens);
}
M3IA_POLICY_HD constexpr int proj_tail_cta(int tu, int n_tokens) {
  return tu < proj_tail_on_tail_ctas(n_tokens)
             ? kProjTailCta0 + tu / proj_tail_per_cta(n_tokens)
             : kProjTailCta0 - 1 - (tu - proj_tail_on_tail_ctas(n_tokens));
}
static_assert(4 * 28 - proj_tail_on_tail_ctas(kMinTokens) <= kProjMainUnits &&
                  4 * 28 - proj_tail_on_tail_ctas(kMaxTokens) <= kProjMainUnits,
              "PROJ placement: every tail unit of ta <= 4 has a CTA for every N");
static_assert(kProjMainUnits == kProjTailCta0 && proj_tail_on_tail_ctas(144) == 24 &&
                  proj_tail_on_tail_ctas(152) == 36 && proj_tail_cta(23, 144) == kGrid - 1 &&
                  proj_tail_cta(24, 144) == 135 && proj_tail_cta(35, 152) == kGrid - 1 &&
                  proj_tail_cta(36, 152) == 135 &&
                  proj_tail_cta(4 * 28 - 1, 144) == kProjTailCta0 - 1 - (4 * 28 - 1 - 24) &&
                  proj_tail_cta(4 * 28 - 1, 256) == kProjTailCta0 - 1 - (4 * 28 - 1 - 36),
              "PROJ placement: every tail unit of ta <= 4 has a CTA");

// ---- QKFIN: (head, request) tasks, heads 0..15 main, 16 the K head, 17.. the tail heads ----
// Task k = request k / heads, head k % heads, on CTA (k + f0) mod kGrid with f0 = (N G) mod kGrid
// (the first CTA with the fewest items under the static item placement: ia_tp7m_qkfin.cuh
// phase_qkfin); consumer warp j handles token 8 b + j (numerics-neutral).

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

} // namespace tp7m_policy
} // namespace m3ia
