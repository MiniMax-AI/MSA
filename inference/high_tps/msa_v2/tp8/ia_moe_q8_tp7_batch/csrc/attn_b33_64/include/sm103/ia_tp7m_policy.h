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
// Item pipeline structure (scheduling only: results are bitwise the same for every setting): QK(j +
// 1) issued ahead of the softmax of tile j (the layer issuer's order, static_assert in
// ia_tp7m_item.cuh).
constexpr int kItemIssueAhead = 1;
// Item tickets added per call: the first kGrid items are placed statically, every CTA fails one
// claim.
M3IA_POLICY_HD constexpr uint32_t item_ticket_increment(int n_tokens) {
  return uint32_t(n_tokens * item_segments(n_tokens) > kGrid ? n_tokens * item_segments(n_tokens)
                                                             : kGrid);
}
// Segment arrivals per token and call (empty segments arrive too).
M3IA_POLICY_HD constexpr int item_segment_arrivals(int n_tokens) { return item_segments(n_tokens); }

// ---- NORM: (token, slice) tasks; each task reduces the whole row, so the results do not depend on
//   the slicing ----
// The CTA's NORM tokens are ncta + kGrid p < N with the NORM index ncta = norm_cta(cta) = kGrid - 1
// - cta (ia_tp7m_body.cuh; T = 1..4 of them); its eight consumer warps run them before the
// entry CTA barrier in the form chosen by T (ia_tp7m_norm.cuh phase_norm: T <= 2 quads, T = 3 pair
// + pair + quad, T = 4 pairs; numerics-neutral). The X-ready lines get one release per CTA after
// that barrier (attention_body, thread 320): 2 T on each replica, so every line gains 2 per token
// (the ABI's x_ready_arrivals).
constexpr int kNormSlices = 2;
constexpr int kNormWarps = 8; // consumer warps of a CTA
static_assert(kNormSlices * kMaxTokens <= kGrid * kNormWarps,
              "every NORM task has a warp in one round");

// ---- PROJ placement (numerics-neutral; the K split partition below is not) ----
// Main unit u < 136 (tile u / 4, K split u % 4, 7 pages) on CTA u. Tail unit tu < 28 ta (tile tu /
// 14, K split tu % 14, 2 pages): tu < 24 on CTA 136 + tu / 2, the others on CTA tu - 24 with its
// main unit (at most 7 + 2 pages and two unit passes per CTA; two 2-page units on the CTAs without
// a main unit). A CTA runs its units of each 128-token pass in this order: tail units by index,
// then its main unit.
constexpr int kProjMainUnits = 136;
constexpr int kProjTailCta0 = 136;
constexpr int kProjTailPerCta = 2; // tail units per CTA without a main unit
constexpr int kProjTailOnTailCtas = (kGrid - kProjTailCta0) * kProjTailPerCta; // 24
M3IA_POLICY_HD constexpr int proj_tail_cta(int tu) {
  return tu < kProjTailOnTailCtas ? kProjTailCta0 + tu / kProjTailPerCta : tu - kProjTailOnTailCtas;
}
static_assert(kProjMainUnits == kProjTailCta0 && 4 * 28 - kProjTailOnTailCtas <= kProjMainUnits &&
                  proj_tail_cta(kProjTailOnTailCtas - 1) == kGrid - 1 &&
                  proj_tail_cta(kProjTailOnTailCtas) == 0,
              "PROJ placement: every tail unit of ta <= 4 (the ABI's kTailMaxHeads) has a CTA");

// ---- QKFIN: (head, request) tasks, heads 0..15 main, 16 the K head, 17.. the tail heads ----
// Task k = request k / heads, head k % heads, on the CTA of task column k mod kGrid; its (task,
// token) units are claimed in pairs from the CTA's counter (ia_tp7m_qkfin.cuh qkfin_proj_worker /
// phase_qkfin_spread; numerics-neutral). The CTAs in the order they leave PROJ by the
// placement above own the task columns: the CTAs without a main unit (kProjTailCta0 ..: 2-page
// units only) columns 0 .., then the main-only CTAs, then the S = qkfin_col_shift(ta) main CTAs
// that also run a tail unit per unit pass (CTAs 0 .. S - 1: 7 + 2 pages, the last to leave PROJ)
// the last S columns, so a row of tasks reaches them last and, when the call's last row is partial
// (tasks mod kGrid < kGrid - S), they hold one task fewer. A function of the tail heads ta alone
// (the PROJ placement); every task still has exactly one CTA.
M3IA_POLICY_HD constexpr int qkfin_col_shift(int ta) {
  return 28 * ta - kProjTailOnTailCtas > 0 ? 28 * ta - kProjTailOnTailCtas : 0;
}
M3IA_POLICY_HD constexpr int qkfin_col(int cta, int ta) {
  // the CTAs without a main unit (kProjTailCta0 .. kGrid - 1: 2-page units only, the first to leave
  // PROJ) take the first columns, then the main-only CTAs, then the S CTAs with a main and a tail
  // unit
  const int s = qkfin_col_shift(ta), nt = kGrid - kProjTailCta0;
  return cta >= kProjTailCta0 ? cta - kProjTailCta0 : (cta >= s ? cta - s + nt : cta + kGrid - s);
}
M3IA_POLICY_HD constexpr bool qkfin_cols_bijective(int ta) {
  bool seen[kGrid] = {};
  for (int c = 0; c < kGrid; ++c) {
    const int q = qkfin_col(c, ta);
    if (q < 0 || q >= kGrid || seen[q])
      return false;
    seen[q] = true;
  }
  return true;
}
static_assert(qkfin_col_shift(0) == 0 && qkfin_col_shift(1) == 4 && qkfin_col_shift(2) == 32 &&
                  qkfin_col_shift(3) == 60 && qkfin_col_shift(4) == 88 &&
                  qkfin_col(kProjTailCta0, 3) == 0 && qkfin_col(60, 3) == 12 &&
                  qkfin_col(0, 3) == kGrid - 60 && qkfin_col(59, 3) == kGrid - 1 &&
                  qkfin_col(5, 0) == 17 && qkfin_cols_bijective(0) && qkfin_cols_bijective(1) &&
                  qkfin_cols_bijective(2) && qkfin_cols_bijective(3) && qkfin_cols_bijective(4),
              "QKFIN task columns: a permutation of the CTAs (every column has exactly one CTA)");

// The static first items (claims 0 .. kGrid - 1 at G = 1: tokens 0 .. kGrid - 1) by QKFIN
// column. A first-round request is late when one of its QKFIN tasks k = b heads + h (h < heads = 17
// + ta: 16 Q, the K head, ta tail Q heads) lies on one of the last qkfin_col_shift(ta) columns,
// those of the CTAs with a main and a tail PROJ unit, the last to leave PROJ (their columns c0 ..
// c0 + heads - 1 mod kGrid are contiguous: late when the last one reaches kGrid - s, a wrap
// included). The CTA of column c takes the c-th token in the order: the tokens of the requests
// without a late task, then those of the late requests, each in token order; so the CTAs that leave
// PROJ first (the low columns) start on items whose Q8 / K8 records come from CTAs that leave PROJ
// first too. A permutation of the static claims (static_assert below): placement only, every token
// still has exactly one item.
M3IA_POLICY_HD constexpr bool si_late_req(int b, int ta) {
  const int heads = 17 + ta, s = qkfin_col_shift(ta);
  return s > 0 && (b * heads) % kGrid + heads - 1 >= kGrid - s;
}
M3IA_POLICY_HD constexpr int si_claim(int c, int ta) {
  constexpr int kReqs = (kGrid + kTokPerReq - 1) / kTokPerReq;
  int early = 0;
  for (int b = 0; b < kReqs; ++b)
    if (!si_late_req(b, ta))
      early += (kGrid - kTokPerReq * b < kTokPerReq ? kGrid - kTokPerReq * b : kTokPerReq);
  const bool want_late = c >= early;
  int idx = want_late ? c - early : c;
  for (int b = 0; b < kReqs; ++b) {
    const int nt = kGrid - kTokPerReq * b < kTokPerReq ? kGrid - kTokPerReq * b : kTokPerReq;
    if (si_late_req(b, ta) == want_late) {
      if (idx < nt)
        return kTokPerReq * b + idx;
      idx -= nt;
    }
  }
  return c;
}
M3IA_POLICY_HD constexpr bool si_claims_bijective(int ta) {
  bool seen[kGrid] = {};
  for (int c = 0; c < kGrid; ++c) {
    const int k = si_claim(c, ta);
    if (k < 0 || k >= kGrid || seen[k])
      return false;
    seen[k] = true;
  }
  return true;
}
static_assert(si_claims_bijective(0) && si_claims_bijective(1) && si_claims_bijective(2) &&
                  si_claims_bijective(3) && si_claims_bijective(4) && si_claim(0, 3) == 0 &&
                  si_claim(5, 0) == 5,
              "the static first claims: a permutation of 0 .. kGrid - 1 for every tail head count");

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
