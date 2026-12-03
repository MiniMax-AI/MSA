#pragma once
// Device-side policy table of the multi-request TP7 attention: the numerics-relevant choices (and
// some numerics-neutral ones) as constexpr functions of the call's shape (token count N = 8 B),
// evaluated at run time from the request table by every CTA (the same value on every rank and CTA).
// Values that change the numerics (the item segments G, the PROJ tail K splits) are exported by
// policy_dump for the reference implementation; the others here (placements, token group size) are
// numerics-neutral (the PROJ main K splits are the table's 7-page splits at every N). Other
// N-dependent scheduling choices (numerics-neutral) live in their phase headers: the OPROJ
// placement and L2 prefetch, QKFIN's task placement (its G = 1 / G > 1 forms, through
// item_segments(N)) and the OWNER run form (ia_tp7m_owner.cuh
// owner_run_cta: N <= 74 half-token runs, N > 74 balanced runs). Host and device (no CUDA
// intrinsics).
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
// Item tickets added per call: the first kGrid items are placed statically, every CTA fails one
// claim.
M3IA_POLICY_HD constexpr uint32_t item_ticket_increment(int n_tokens) {
  return uint32_t(n_tokens * item_segments(n_tokens) > kGrid ? n_tokens * item_segments(n_tokens)
                                                             : kGrid);
}
// Segment arrivals per token and call (empty segments arrive too).
M3IA_POLICY_HD constexpr int item_segment_arrivals(int n_tokens) { return item_segments(n_tokens); }

// ---- NORM: one CTA per token (token tok on CTA tok, ia_tp7m_norm.cuh phase_norm) ----
// The token's CTA makes the ABI's 2 arrivals per token on each replica of the X-ready lines
// (x_ready_arrivals) at once. It sums the squares of the whole row in the whole-range kernel's
// order (ia_tp7m_norm.cuh rs_chain_partials / fused_rs_combine).

// ---- PROJ placement (the CTA mapping is numerics-neutral; the K split partition is not) ----
// Main unit u < 136 (tile u / 4, K split u % 4, 7 pages) on CTA u. Tail unit tu < 28 ta (tile tu /
// 14, K split tu % 14, 2 pages) on CTA kGrid - 1 - tu (CTAs 147, 146, ..: the twelve CTAs without a
// main unit first, then CTAs 135 .., which also hold a main unit), except (ia_tp7m_proj.cuh
// cta_units): the K head's main-unit CTAs 128 .. 135 hold no tail unit, their tail units 12 .. 19
// run as second units of CTAs 147 .. 140; the same at every N. At most two units per CTA and pass
// (at most 7 + 2 pages). A CTA runs its units of each 128-token pass in this
// order: its tail units, then its main unit (ia_tp7m_proj.cuh unit_at: the tail heads' partials,
// whose QKFIN sums 14 splits, are ready first).
constexpr int kProjMainUnits = 136;
// the CTA of tail unit tu by the rule above, without its exceptions (ia_tp7m_proj.cuh cta_units)
M3IA_POLICY_HD constexpr int proj_tail_cta(int tu) { return kGrid - 1 - tu; }
static_assert(proj_tail_cta(0) == kGrid - 1 && proj_tail_cta(83) == kGrid - 84 &&
                  2 * 4 * 14 <= kGrid,
              "PROJ placement: every tail unit of ta <= 4 has a CTA");
// ---- QKFIN: (request, head, token pair) warp tasks, heads 0..15 main, 16 the K head, 17.. the
//   tail heads ----
// Placed by phase_qkfin (ia_tp7m_qkfin.cuh; two tokens per warp task, one per half-warp; by the
// item policy's G; numerics-neutral). At G = 2 (N = 72 here) the first min(4 ta B, 144) tail head
// tasks run on the CTAs without a main PROJ unit (one round), the K head tasks and any remaining
// tail head tasks on the warps of the item-less CTAs, and each item CTA's consumer warps compute
// its token's 16 main heads as local tasks (rows straight into its Q^T). At G = 1 (every N >= 80
// here, one item per token) the main heads of token t are local tasks of its item CTA t's consumer
// warps, the K tasks run on the item-less CTAs with a main unit, the tail tasks on every warp of
// the CTAs without one (one round of 144; the rest on the K tasks' CTAs, ahead of their K tasks).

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
