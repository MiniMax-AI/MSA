#pragma once
// The multi-request TP7 attention kernel body (ranks 1..7): one persistent CTA per SM (kGrid = 148,
// 384 threads: 8 consumer warps + 4 producer warps), every CTA runs the phases of the layer in
// order:
//   entry   request table, epochs and use counts of the slot (main, tail, MoE arena), one TMEM
//           allocation (512 columns)
//   NORM    the CTA's tokens ncta + kGrid p (ncta = norm_cta(cta) = kGrid - 1 - cta; T = 1..4)
//           in pair / quad forms (norm_warp_form): x^ = rms(x + residual) as the xq unit image;
//           residual_out from the staged rows by producer warps 8..10 (phase_norm_residual)
//   PROJ    main units (34 tiles x 4 K splits of 7 pages: a 56-K32-step chain per split) and tail
//           units (2 ta tiles x 14 K splits of 2 pages: 16 K32 steps per split), at every N;
//           passes of at most 256 tokens (ia_tp7m_proj.cuh phase_proj; a pass covers one or two
//           128-token counter lines)
//   QKFIN   (head, request) tasks: split-order sum, BF16, norm, rope, E4M3 -> Q8 / K8 records, K8
//           rows into the pages
//   ITEM    one item per token (G = 1 at every N of the instance), ticketed; the merge warps' O
//           image rows -> line kCntOImage
//   OPROJ   units (token group, tile j) over the tile's active K span (ia_tp7m_oproj.cuh
//           unit_kspan: the Wo pages holding the 16 main and the ta active tail heads, 14 / 15 of
//           the 15 pages at ta = 2 / 3; whole-K units of 96 + 6 ta K32 steps as two chains, 64 +
//           (32 + 6 ta) steps, at every N): the staged epilogue RN(acc0 + acc1) -> RS records,
//           then one arrival on the group's kCntOprojPair word (no unit waits on it)
//   OWNER   (token, chunk) tasks: the 7 sources' RS records in source order -> attn_out, AG records
// Each phase is a function of (Ctx, phase-local state). Cross-CTA hand-offs go through an arena
// region and a counter line (ia_tp7m_regions.h); inside the CTA a few states carry over a phase
// boundary, each documented at its declaration: the deferred last PROJ epilogue (ProjFinal), the
// unit engine's counters (UnitState), the QKFIN unit table / claim counter / gate cache (static
// shared memory), the OPROJ unit list g_tp7m_oorder and the first OPROJ unit's A pages in ring
// slots 0..2 (issued by the producer warps at the end of ITEM). The phase boundary inside a CTA is
// a CTA barrier (TMEM and the op scratch / ring are otherwise phase-local; see "phase boundary"
// below).
#include "ia_attn_unit.cuh"
#include "ia_shape.cuh"
#include "moe_m3_abi.h"

#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

namespace m3ia {
namespace tp7m {

constexpr uint32_t kTmemCols = attn::kTcTmemCols; // the CTA's one allocation, entry to exit

// Everything a phase may read: the layer's arguments (main = panel 0 heads 0..15 + the K head, tail
// = panel 1), the call's shape, the CTA's slot bookkeeping, shared memory and the TMEM base.
// Read-only for the phases.
struct Ctx {
  const MegaArgs
      *ix; // main arguments (heads 0..15, the K head; main IA arena = ix->peers[ix->rank])
  const MegaArgs *ir; // tail arguments (tail heads; tail IA arena = ir->peers[ir->rank])
  ShapeTp7 shape;     // N, B, past, req_id, block-table addressing (ia_shape.cuh)
  uint32_t epoch;     // the main arena's call epoch after the entry advance (record tags)
  uint32_t use; // the use count of the call's B after the entry advance (counter targets = per call
                // x use)
  uint32_t tail_epoch, tail_use;
  uint8_t *arena;      // main IA arena of this rank
  uint8_t *tail_arena; // tail IA arena of this rank
  uint8_t *smem;       // op scratch (kOpScratchBytes), dynamic shared memory base
  uint8_t *ring;       // the ring (kRingSlots x kRingSlotBytes) after the op scratch
  uint32_t tmem;       // TMEM base of the CTA's allocation
  int cta, tid, lane, warp;
  int ncta;  // the CTA's NORM index norm_cta(cta) = kGrid - 1 - cta: its NORM tokens are
             // ncta + kGrid p < N
  int flags; // kIa* launch flags
  uint32_t oorder; // the CTA's OPROJ unit list (tp7m_oproj::CtaOrder::packed of its ITEM finish
                   // rank, the rank its failed item claim took); OWNER also reads the rank
                   // itself, g_tp7m_orank
};

// Unit-engine state shared by the PROJ and OPROJ phases of a CTA (the ring item counts and the B
// stage counts carry over between the two unit phases; the engine derives every barrier phase from
// them).
struct UnitState {
  Producer prod; // producer threads (warps 8..11)
  Consumer cons; // consumer threads (warps 0..7)
  attn::unit::UnitBState bs;
  attn::unit::UnitCState cs;
  attn::unit::BarAddrs bars;
};

// ---- phase hooks: each defined by its phase header, included by the kernel TU before this file is
//   instantiated ----
template <class Ctx_> __device__ void phase_norm(const Ctx_ &c);
// Producer warps 8..10 during NORM (ia_tp7m_norm.cuh): the residual_out rows of the CTA's NORM
// tokens from the NORM warps' staged z (one named barrier per token), before the entry CTA barrier.
template <class Ctx_> __device__ void phase_norm_residual(const Ctx_ &c);
// Warp 11 during NORM (ia_tp7m_proj.cuh proj_pages_l2): once the CTA's NORM warps finished their
// row loads (named barrier kNormLoadedBar: their bar.arrive after the loads, this warp's bar.sync),
// the pass-0 weight pages of the CTA's first PROJ unit past the ring's first ones into L2 (the
// later units' pages are not prefetched; weights only, no shared memory, no completion to wait
// for).
template <class Ctx_> __device__ void proj_pages_l2(const Ctx_ &c);
constexpr int kNormLoadedBar =
    15; // named barrier: NORM warps' bar.arrive after their row loads, warp 11's bar.sync
// The NORM form of consumer warp `warp` when its CTA has T NORM tokens (ncta + kGrid p < N, T =
// 1..4; ncta = norm_cta(cta)): its token p of the CTA, its slice of that token's row and the
// token's parts (4: quad, 2: pair). T <= 2: quads (warp / 4); T = 3: pairs for p = 0, 1 (warps
// 0..3) and a quad for p = 2 (warps 4..7); T = 4: pairs (warp / 2). phase_norm takes it from here;
// a warp with p >= T has no token. (The forms are numerics-neutral: every form makes the same
// per-element operations.)
struct NormWarpForm {
  int p, slice, parts;
};
__host__ __device__ constexpr NormWarpForm norm_warp_form(int T, int warp) {
  return T <= 2 ? NormWarpForm{warp >> 2, warp & 3, 4}
                : (T == 3 && warp >= 4 ? NormWarpForm{2, warp - 4, 4}
                                       : NormWarpForm{warp >> 1, warp & 1, 2});
}
// The consumer warps that have a NORM token (p < T): 4 T for T <= 2, else all eight; the count of
// kNormAllBar's warps and, with warp 11, of kNormLoadedBar's threads.
__host__ __device__ constexpr int norm_token_warps(int T) {
  return T <= 2 ? 4 * T : kConsumerWarps;
}
// The CTA's NORM index: its NORM tokens are norm_cta(cta) + kGrid p < N (a permutation of the CTAs,
// so every token has exactly one NORM CTA and every CTA T = 1..4 of them). Reversed, so that the
// CTAs that carry the most PROJ pages per pass (a main and a tail unit: the lowest CTAs,
// proj::cta_units) take the fewest NORM tokens: they leave NORM first and their first weight pages
// (the ring's three and proj_pages_l2's prefetch) are under way before the call's X-ready gate
// opens. A placement only: a token's loads, sums, codes and stores and its 2 X-ready arrivals do
// not depend on its NORM CTA; the barrier counts are derived from the NORM index.
__host__ __device__ constexpr int norm_cta(int cta) { return kGrid - 1 - cta; }
static_assert(norm_cta(0) == kGrid - 1 && norm_cta(kGrid - 1) == 0 && norm_cta(norm_cta(37)) == 37,
              "the NORM index is a permutation of the CTAs (an involution on 0 .. kGrid - 1)");
// Threads of that barrier: the CTA's NORM warps with a token, plus warp 11 (ncta: the CTA's NORM
// index, norm_cta).
__device__ __forceinline__ int norm_loaded_threads(int n_tokens, int ncta) {
  const int T = (n_tokens - ncta + kGrid - 1) / kGrid;
  return 32 * (norm_token_warps(T) + 1);
}
// The NORM barriers' participant counts, pinned for every T of the segment (N = 264..512: T = 1..4
// tokens per CTA; liveness): for each token p < T exactly norm_parts(T, p) warps, one per slice 0
// .. parts - 1 (barrier kNormPairBar0 + p: parts x 32 threads; kNormResBar0 + p: those plus the
// producer side's norm_parts(T, p) x 32 + 96), no warp of a token p >= T, and the warps with a
// token are exactly norm_token_warps(T) (kNormAllBar: 32 x that; kNormLoadedBar: 32 x (that + 1)).
__host__ __device__ constexpr int norm_parts_of(int T, int p) {
  return T <= 2 ? 4 : (T == 3 && p == 2 ? 4 : 2);
}
__host__ __device__ constexpr bool norm_forms_consistent() {
  for (int T = 1; T <= 4; ++T) {
    int with_token = 0;
    for (int p = 0; p < 4; ++p) {
      int slices = 0, count = 0;
      for (int w = 0; w < kConsumerWarps; ++w) {
        const NormWarpForm f = norm_warp_form(T, w);
        if (f.p != p)
          continue;
        if (f.parts != norm_parts_of(T, p) || f.slice < 0 || f.slice >= f.parts ||
            ((slices >> f.slice) & 1))
          return false;
        slices |= 1 << f.slice;
        ++count;
      }
      if (p < T && count != norm_parts_of(T, p))
        return false;
      if (p < T)
        with_token += count;
    }
    if (with_token != norm_token_warps(T))
      return false;
  }
  // T = 1..4 for every CTA and N of the instance: N >= kGrid (CTA kGrid - 1 has N / kGrid >= 1) and
  // ceil(N / kGrid) <= 4
  return tp7m_policy::kNMin >= kGrid && (tp7m_policy::kNMax + kGrid - 1) / kGrid <= 4;
}
static_assert(norm_forms_consistent(),
              "NORM forms: every token's slices once, the barrier counts of every T = 1..4");
// The CTA's last PROJ unit pass, whose epilogue consumer warps 0..3 run after the PROJ phase
// boundary (proj_final_epilogue, at the start of the QKFIN / ITEM phase) instead of before it: the
// other warps start that phase meanwhile. valid = false: no PROJ unit on the CTA, or not a warp
// 0..3.
struct ProjFinal {
  float *out;
  uint32_t *word;
  int ntok;
  uint32_t acc, q;
  bool valid;
};
// the selection records of the CTA's static first item, read under PROJ by the planner warp (one
// try per record, qkfin_proj_worker) into op scratch bytes no phase touches between that read and
// the ITEM planner's first plan: [kSelStashOff, + 16 x kSelRecPerTok) for the records, then one
// word with the call's epoch when every record carried it (else 0). kSelStashOff = 221,184: PROJ's
// 256-token passes use the dynamic shared memory below it (ia_tp7m_proj.cuh projw: B stages, scale
// preload, A slots; static_assert there); NORM's buffers end before PROJ (entry CTA barrier); ITEM
// writes these bytes (panel 4) only by its gathers, after the planner's first plan, which reads
// them first (the PROJ phase boundary's CTA barrier orders the stores before that read); OPROJ /
// OWNER come after ITEM.
constexpr uint32_t kSelStashOff = 221184u;
constexpr uint32_t kSelStashFlagOff = kSelStashOff + 16u * uint32_t(arena::kSelRecPerTok);
// the OPROJ placement's step log (tp7m_oproj::order_log, written under PROJ by worker warp 7's lane
// 0 before the workers' barrier kQkPqBar, replayed per rank by the workers into g_tp7m_otab): the
// step count at kOtbLogOff, the steps from kOtbLogOff + 16; above the first item's selection
// stash and its flag, below the dynamic shared memory's end, no NORM buffer reaches it, ITEM
// rewrites it after the PROJ boundary
constexpr uint32_t kOtbLogOff = kSelStashOff + 512u;
static_assert(kSelStashOff % 16u == 0u && kSelStashFlagOff + 16u <= kDynamicSmemBytes,
              "the first item's selection records and their flag above the 256-token PROJ buffers");
template <class Ctx_> __device__ ProjFinal phase_proj(const Ctx_ &c, UnitState &u);
template <class Ctx_>
__device__ void proj_final_epilogue(const Ctx_ &c, UnitState &u, const ProjFinal &f,
                                    uint32_t proj_epi);
// QKFIN unit inputs (rope row, K pool row) of the CTA's units into its shared unit table, by the
// PROJ-time QKFIN workers at the start of PROJ (call inputs only; ia_tp7m_qkfin.cuh qkfin_preload).
template <class Ctx_> __device__ void qkfin_preload(const Ctx_ &c, int t);
// QKFIN during PROJ (ia_tp7m_qkfin.cuh): every thread resets the CTA's claim words at entry
// (qkfin_reset); consumer warps 4..7 run qkfin_proj_worker under PROJ (the unit table, the claim
// order and the planner's L1 prefetch; no unit is claimed under PROJ at any N). Named barrier
// kQkPqBar: the unit table of qkfin_preload (warps 4..6 write it -- warp 7's threads lie past
// kQkMaxUnits --, all four then wait).
template <class Ctx_> __device__ void qkfin_reset(const Ctx_ &c);
template <class Ctx_> __device__ __noinline__ void qkfin_proj_worker(const Ctx_ c);
constexpr int kQkPqBar =
    13; // free under PROJ (NORM's residual barriers 11..14 end before the entry CTA barrier)
constexpr int kQkPqThreads = 128; // consumer warps 4..7
// QKFIN on the consumer warps, the issuer warp and the tile warps (warps 0..3 and 11 until at most
// kQkfinMergeRest units are unclaimed, tile warps 8 and 9 at most kTileWarpPairs = 1 pair each
// under the same bound before their tile loops; warps 4..7 to the end) with the ITEM producer
// warps started at once (ia_tp7m_item_phase.cuh); then ITEM. Returns with no ITEM copy in flight
// (phase_drain at its end; its bulk / TMA copies waited); the first OPROJ unit's A pages that the
// producer warps issue at its end (oproj_first_pages) may still be landing in ring slots 0..2
// (OPROJ waits them on the ring's full barriers). A CTA without OPROJ units (none for N >= 264)
// would enter OWNER right after the boundary that follows, with the consumer OWNER slab at op
// scratch [0, 5,760) (tp7m_owner::kOwnerConsSlabBytes).
template <class Ctx_>
__device__ int phase_qkfin_item(const Ctx_ &c, UnitState &u, const ProjFinal &pf,
                                uint32_t proj_epi);
// Producer warps at the end of ITEM (ia_tp7m_oproj_phase.cuh): the A pages of the CTA's first OPROJ
// unit into the ring; returns their count (the unit's prefetch depth, 0 without an OPROJ unit),
// passed to phase_oproj.
template <class Ctx_> __device__ int oproj_first_pages(const Ctx_ &c, UnitState &u, uint32_t order);
// OPROJ (ia_tp7m_oproj_phase.cuh): every thread of the CTA calls it once; the CTA's whole-K units
// in the order of its ITEM finish rank (ia_tp7m_oproj_plan.h cta_order / unit_at_order); the B gate
// of a unit of group grp is kCntOImage word grp >= tokens(grp) x use, then the operand fence. TMEM
// [0, 128) and [384, 512) (the two accumulators) and [128, 368) (the OPROJ scale preload: each
// unit's SFA / SFB banks, tp7m_oproj::consume_pass_sf_preload); op scratch [0, 87,040); the ring.
// Writes the RS records of every unit of the CTA (inbox1 of the owners) and one kCntOprojPair
// arrival per unit.
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u, int first_pf);
// OWNER (ia_tp7m_oproj_phase.cuh): every thread; (token, chunk) tasks, attn_out rows and AG
// records. Follows OPROJ without a CTA barrier: the producer worker starts once its warps issued
// the CTA's OPROJ pages; the later rounds run on all 384 threads after the CTA's OPROJ units
// (owner_run_joint: the run of rounds of the CTA's ITEM finish rank g_tp7m_orank).
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c);

// ---- entry: slot epochs and use counts ----
// Every CTA: main kEpochAttn[cta] += 1, main epoch_b(B)[cta] = use count + 1 (also written to the
// MoE arena's words, the MoE kernel of the layer reads them), tail kEpochAttn / epoch_b(B) each
// their own + 1. Thread kConsumerThreads (256) of each CTA (attention_body); the stores precede the
// CTA's PDL trigger (the ABI's PDL ordering).
__device__ __forceinline__ void advance_slot(uint8_t *main_arena, uint8_t *tail_arena,
                                             uint8_t *moe_arena, int b, int cta, uint32_t &epoch,
                                             uint32_t &use, uint32_t &tail_epoch,
                                             uint32_t &tail_use) {
  uint32_t *me = reinterpret_cast<uint32_t *>(main_arena + arena::kEpochAttn) + cta;
  uint32_t *mu = reinterpret_cast<uint32_t *>(main_arena + arena::epoch_b_off(b)) + cta;
  uint32_t *te = reinterpret_cast<uint32_t *>(tail_arena + arena::kEpochAttn) + cta;
  uint32_t *tu = reinterpret_cast<uint32_t *>(tail_arena + arena::epoch_b_off(b)) + cta;
  epoch = ld_relaxed_gpu(me) + 1u;
  use = ld_relaxed_gpu(mu) + 1u;
  tail_epoch = ld_relaxed_gpu(te) + 1u;
  tail_use = ld_relaxed_gpu(tu) + 1u;
  st_relaxed_gpu(me, epoch);
  st_relaxed_gpu(mu, use);
  st_relaxed_gpu(te, tail_epoch);
  st_relaxed_gpu(tu, tail_use);
  if (moe_arena != nullptr) {
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::kEpochMoe) + cta, epoch);
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::epoch_b_off(b)) + cta,
                   use);
  }
}

__device__ __forceinline__ void pdl_wait_grid() {
  asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void pdl_trigger() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}

// The end of a phase for the calling thread: every shared memory write it issued asynchronously has
// landed. cp.async copies are waited here; a phase that issues bulk / TMA copies waits their
// mbarriers before it returns (no copy of a phase may be in flight after it, whatever the next
// phase of the thread is), except the first OPROJ unit's A pages that the producer warps issue at
// the end of ITEM, which OPROJ consumes through the ring's full barriers (oproj_first_pages). The
// proxy fence then orders the thread's generic shared memory accesses of the phase before the next
// phase's bulk copies and MMAs on those bytes.
__device__ __forceinline__ void phase_drain() {
  asm volatile("cp.async.wait_all;" ::: "memory"); // committed to a group or not
  attn::fence_proxy_async_smem();
}

// The phase boundary inside a CTA: every thread finished the previous phase's tcgen05 work (its own
// waits), drained its asynchronous shared memory writes and ended its shared memory use; the next
// phase may reuse TMEM columns, the op scratch and the ring slots.
__device__ __forceinline__ void phase_boundary() {
  attn::tc_fence_before();
  phase_drain();
  __syncthreads();
  attn::tc_fence_after();
}

// The kernel body. Shared memory: dyn = kDynamicSmemBytes (op scratch + ring); static: the unit
// barriers, the ring barriers, the TMEM address word, the proj_epi mbarrier, the OPROJ
// list word g_tp7m_oorder, the ITEM finish rank word g_tp7m_orank, the entry's epoch words and
// the QKFIN claim counter, gate cache, claim order and unit table (ia_tp7m_qkfin.cuh).
// the ring's full barriers in [0, kRingSlots); the second half is not initialized or used
__shared__ __align__(8) uint64_t g_tp7m_ring_bars[2 * kRingSlots];
__shared__ __align__(8) attn::unit::Bars g_tp7m_unit_bars;
__shared__ uint32_t g_tp7m_tmem;
// the CTA's OPROJ unit list (tp7m_oproj::CtaOrder::packed of its finish rank), written by ITEM tile
// warp 9 after the CTA's last item (ITEM runs before OPROJ)
__shared__ uint32_t g_tp7m_oorder;
// the OPROJ unit lists of every ITEM finish rank (tp7m_oproj::cta_order(N, r).packed, r < kGrid),
// formed under PROJ by the PROJ-time QKFIN workers (qkfin_proj_worker) and read by ITEM tile warp 9
// at the CTA's failed claim (its rank's list, published as g_tp7m_oorder); the PROJ phase
// boundary's CTA barrier orders the writes before the read
__shared__ uint32_t g_tp7m_otab[kGrid];
// the CTA's ITEM finish rank (0 .. kGrid - 1, a permutation over the CTAs of the call), stored by
// the ITEM planner at its failed claim (ItemArgs::rank_out) and read after the ITEM phase boundary
// by phase_owner (the ITEM boundary orders the store before the read)
__shared__ int g_tp7m_orank;
// the CTA's static first item claim (tp7m_policy::si_claim of its QKFIN column), formed under
// PROJ by the planner warp (qkfin_proj_worker) and read by the ITEM planner after the PROJ phase
// boundary (its CTA barrier orders the store first)
__shared__ int g_tp7m_si;
// count 4, one phase per call: consumer warps 0..3 after the tensor memory loads of the last PROJ
// epilogue (proj_final_epilogue); the ITEM issuer waits it before its first MMA
__shared__ __align__(8) uint64_t g_tp7m_projepi;
// the OPROJ scale preload: count 4, one phase per OPROJ unit each: lane 0 of consumer warps 0..3
// once the unit's scale banks of pages 4 b .. 4 b + 3 are written
// (tp7m_oproj::consume_pass_sf_preload); the OPROJ issue warp waits batch b before page 4 b
__shared__ __align__(8) uint64_t g_tp7m_osp[4];

// The full layer body: every phase, in order.
__device__ __forceinline__ void attention_body(const MegaArgs &ix, const MegaArgs &ir, int flags,
                                               uint8_t *dyn) {
  const int tid = threadIdx.x, cta = blockIdx.x;
  Ctx c{};
  c.ix = &ix;
  c.ir = &ir;
  c.flags = flags;
  c.cta = cta;
  c.ncta = norm_cta(cta);
  c.tid = tid;
  c.lane = tid & 31;
  c.warp = tid >> 5;
  c.smem = dyn;
  c.ring = dyn + kOpScratchBytes;
  c.arena = ix.peers[ix.rank];
  c.tail_arena = ir.peers[ir.rank];
  // 1. predecessor data (request table, MoE AG packets, the previous layer's arena words) only
  //   after the grid wait
  pdl_wait_grid();
  // the input rows of the CTA's NORM tokens that exist in every call of the instance (token ncta +
  // kGrid p < the instance's smallest N: p = 0 always, p = 1 for ncta < kNMin - kGrid) into L2
  // while the request table is read: this call's inputs, after the grid wait (one bulk prefetch per
  // row, producer threads 288 / 289)
  static_assert(kGrid < ShapeTp7::kNMin, "token cta exists in every call of the instance");
  if (tid == kConsumerThreads + 32 || tid == kConsumerThreads + 33) {
    const int tok = c.ncta + kGrid * (tid - kConsumerThreads - 32); // the CTA's NORM tokens
    if (tok < ShapeTp7::kNMin) {
      if (ix.moe_ag == nullptr)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ix.x + size_t(tok) * kH),
                     "r"(uint32_t(kH * 2))
                     : "memory");
      asm volatile(
          "cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ix.residual + size_t(tok) * kH),
          "r"(uint32_t(kH * 2))
          : "memory");
    }
  }
  c.shape = ShapeTp7::load(ix.requests, ix.block_tables, ix.table_pitch);
  // the input rows of the CTA's other NORM tokens (ncta + kGrid p, p = 1..3, those at or past the
  // instance's smallest N and below this call's N) into L2 as soon as N is known (producer threads
  // 290..292, one token each): the pair form's second load batch of those tokens then hits L2. This
  // call's inputs, after the grid wait; an L2 prefetch only.
  if (tid >= kConsumerThreads + 34 && tid < kConsumerThreads + 37) {
    const int tok = c.ncta + kGrid * (tid - kConsumerThreads - 33); // the CTA's NORM tokens
    if (tok >= ShapeTp7::kNMin && tok < c.shape.n_tokens) {
      if (ix.moe_ag == nullptr)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ix.x + size_t(tok) * kH),
                     "r"(uint32_t(kH * 2))
                     : "memory");
      asm volatile(
          "cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(ix.residual + size_t(tok) * kH),
          "r"(uint32_t(kH * 2))
          : "memory");
    }
  }
  // 2. slot bookkeeping on the producer warps (thread kConsumerThreads: advance_slot; the unit and
  //   ring barriers on warps 9 / 10), while the consumer warps run NORM right away (NORM reads only
  //   the call's inputs and writes the z buffers and the xq image; residual_out is stored by
  //   producer warps 8..10: no epoch, use count or barrier of the entry), then the entry's CTA
  //   barrier, the PDL trigger (after every entry store of the CTA) and thread 320's X-ready
  //   release
  __shared__ uint32_t s_ep[4];
  if (tid == kConsumerThreads) {
    advance_slot(c.arena, c.tail_arena, ix.moe_arena, c.shape.n_requests, cta, s_ep[0], s_ep[1],
                 s_ep[2], s_ep[3]);
  }
  if (tid ==
      kConsumerThreads + 64) { // the unit barriers on warp 10, overlapping advance_slot's loads
    attn::unit::init_bars(&g_tp7m_unit_bars);
    mbar_init(smem_u32(&g_tp7m_projepi), 4u);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      mbar_init(smem_u32(&g_tp7m_osp[i]), 4u);
    mbar_fence_init();
  }
  ring_init_barriers(g_tp7m_ring_bars);
  qkfin_reset(c);
  // the CTA's one TMEM allocation on warp 11, whose NORM-time role (proj_pages_l2) first waits for
  // the NORM warps' row loads, so that no NORM warp allocates ahead of its loads; the same warp
  // releases it at exit
  if (c.warp == kBlock / 32 - 1)
    attn::tc_tmem_alloc(smem_u32(&g_tp7m_tmem));
  if (c.warp < kConsumerWarps)
    phase_norm(c);
  else if (c.warp < kConsumerWarps + 3)
    phase_norm_residual(c);
  if (c.warp == kBlock / 32 - 1)
    proj_pages_l2(c);
  __syncthreads();
  if (tid == kConsumerThreads)
    pdl_trigger();
  // X-ready, once per CTA: every residual_out / xq image store of the CTA's NORM tasks precedes the
  // barrier above; one asynchronous release add (red.async.release.gpu, cumulative over them) of
  // 2 x the CTA's tokens on each replica line (the NORM tokens ncta + kGrid p < N: 2 arrivals per
  // token, so every line ends at 2 N x use per call)
  if (tid == kConsumerThreads + 64) {
    const int tok_cta = (c.shape.n_tokens - c.ncta + kGrid - 1) / kGrid; // the CTA's NORM tokens
    rep_arrive(c.arena, c.shape.n_requests, 0, uint32_t(kXReadyArrivalsPerToken * tok_cta));
  }
  attn::tc_fence_after();
  c.epoch = s_ep[0];
  c.use = s_ep[1];
  c.tail_epoch = s_ep[2];
  c.tail_use = s_ep[3];
  c.tmem = *reinterpret_cast<volatile uint32_t *>(&g_tp7m_tmem);
  const Ring ring = make_ring(c.ring, g_tp7m_ring_bars);
  UnitState u{make_producer(ring),
              Consumer{ring, 0u},
              {0u},
              {0u, 0u, 0u},
              attn::unit::bar_addrs(&g_tp7m_unit_bars)};
  // the unit phases' A-page producers take a ring slot once the commit of its previous page's MMAs
  // completed on the unit engine's mma[slot] (Producer::mma_s), the B lane a B stage likewise
  // (issue_b): the MMA commit releases the slot, the ring has no empty barriers
  u.prod.mma_s = u.bars.mma(0);
  // 3. the phases
  ProjFinal proj_final{nullptr, nullptr, 0, 0u, 0u, false};
  int oproj_first_pf =
      0; // producer warps: A pages of the CTA's first OPROJ unit issued at the end of ITEM
  // (NORM ran before the entry barrier above)
  phase_boundary();
  proj_final = phase_proj(c, u);
  phase_boundary();
  oproj_first_pf = phase_qkfin_item(c, u, proj_final, smem_u32(&g_tp7m_projepi));
  phase_boundary();
  c.oorder = *reinterpret_cast<volatile uint32_t *>(&g_tp7m_oorder);
  phase_oproj(c, u, oproj_first_pf);
  phase_owner(c);
  // 4. exit: TMEM back, every predecessor waited (the ABI's grid-dependency wait: done at 1)
  phase_boundary();
  if (c.warp == kBlock / 32 - 1) // the allocating warp
    attn::tc_tmem_dealloc(c.tmem);
}

} // namespace tp7m
} // namespace m3ia
