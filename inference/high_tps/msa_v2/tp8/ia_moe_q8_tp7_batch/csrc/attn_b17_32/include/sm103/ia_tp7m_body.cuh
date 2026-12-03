#pragma once
// The multi-request TP7 attention kernel body (ranks 1..7): one persistent CTA per SM (kGrid = 148,
// 384 threads: 8 consumer warps + 4 producer warps), every CTA runs the phases of the layer in
// order:
//   entry   request table, epochs and use counts of the slot (main, tail, MoE arena), one TMEM
//           allocation (512 columns)
//   NORM    (token, slice) tasks: x^ = rms(x + residual) as the xq unit image, residual_out
//   PROJ    main units (34 tiles x 4 K splits, 7 pages) and tail units (2 ta tiles x 14 K splits, 2
//           pages); this segment (N = 136 .. 256) runs one wide (N <= 144) or big (144 < N <= 256)
//           pass per unit over all N tokens, FP32 partials (ia_tp7m_proj.cuh)
//   QKFIN   (head, request) tasks: split-order sum, BF16, norm, rope, E4M3 -> Q8 / K8 records, K8
//           rows into the pages
//   ITEM    token items (token, segment g < G), placed statically (item k on CTA k mod 148, every
//           item planned up front); at G = 1 (every N of this segment) the item writes its O
//           image directly; -> line kCntOImage
//   OPROJ   units (group, tile j, K half kh): kh 1 stores its FP32 slice + its tile's pair tag
//           (the epoch-tagged record its kh 0 partner waits) + line kCntOprojPair (counter
//           model), kh 0 adds it -> RS records; the wide calls (N = 136 / 144) split the RS records
//           of a tile: tokens 0..95 from the kh 0 unit, tokens 96..N-1 from the kh 1 unit (split at
//           kWideSplit = 96; after the kh 0 unit's FP32 accumulator hand-off and epoch-tagged split
//           record, ia_tp7m_oproj_phase.cuh oproj_opb_w)
//   OWNER   (token, chunk) tasks: the 7 sources' RS records in source order -> attn_out, AG records
// Each phase is a function of (Ctx, phase-local state); a phase hands nothing to the next one
// through registers or shared memory: every hand-off goes through an arena region and a counter
// line (ia_tp7m_regions.h), so the phase boundary inside a CTA is a CTA barrier (TMEM and the op
// scratch / ring are phase-local; see "phase boundary" below); except PROJ -> QKFIN / ITEM at N =
// 152 .. 256: phase_proj ends with its own hand-off (ia_tp7m_proj.cuh proj_end, named barrier
// kBarProjDone: the consumers arrive and go to QKFIN, the producers wait, invalidate, drain and
// fence); the wide pass's end is phase_boundary inside proj_end.
#include "ia_attn_unit.cuh"
#include "ia_shape.cuh"
#include "moe_m3_abi.h"

#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

#include "ia_tp7m_planpre.h" // the early item plan carried in UnitState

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
  int flags; // kIa* launch flags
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
  int proj_pf;    // A pages of the CTA's first PROJ unit (pass 0) the producers issued in NORM
  int oproj_pf;   // A pages of the CTA's first OPROJ unit the producers issued at the end of ITEM
  tp7m_plan::PlanPre
      plan; // producer warp 8 + r: the early plan of the CTA's item r (count -1: none); big
            // pass: producer warp 11's plan of item 0 (item 1's in g_tp7m_plan1)
};

// ---- phase hooks: each defined by its phase header, included by the kernel TU before this file is
//   instantiated ----
// NORM (ia_tp7m_norm.cuh): the consumer warps code the CTA's tokens; the producer warps issue the
// first A pages of the CTA's first PROJ unit (phase_proj_prefetch, ia_tp7m_proj.cuh) at NORM start
// (weights only: no wait for the NORM rows).
template <class Ctx_> __device__ void phase_norm(const Ctx_ &c, UnitState &u);
// thread 0 at entry, right after the shape load: the bulk copies of the CTA's NORM input rows
// (plain rows) on the token slots' mbarriers, ahead of the slot bookkeeping, the TMEM allocation
// and the entry barrier.
template <class Ctx_> __device__ void norm_issue_early(const Ctx_ &c, bool pre);
template <class Ctx_> __device__ void phase_proj_prefetch(const Ctx_ &c, UnitState &u);
template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u);
// producer warps 8 and 9 at the end of their PROJ roles in the wide pass (N = 136 / 144,
// ia_tp7m_proj.cuh), before the PROJ -> ITEM boundary: the early plan of the CTA's item 0 / 1 into
// u.plan (ia_tp7m_item_phase.cuh; never waits)
template <class Ctx_> __device__ void item_plan_early(const Ctx_ &c, UnitState &u);
// producer warp 11 during the big PROJ pass (144 < N <= 256, ia_tp7m_proj.cuh phase_proj_big, where
// the warp has no role): the early plans of the CTA's items (item 0 into its u.plan, item 1 into
// g_tp7m_plan1), polled until made or until the pass's MMA warp issued its last MMA
// (g_tp7m_proj_issued); never waits on anything else
template <class Ctx_> __device__ void item_plan_early_big(const Ctx_ &c, UnitState &u);
template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c);
// the wide pass's (N = 136 / 144) release of the CTA's last PROJ unit, made by kEntryThread after
// the CTA barrier that follows PROJ (ia_tp7m_proj.cuh; phase_qkfin_item)
template <class Ctx_> __device__ __forceinline__ void proj_release_last_w(const Ctx_ &c);
// ITEM: returns with no shared memory write in flight (phase_drain at its end; its bulk / TMA
// copies waited). A CTA without OPROJ units enters OWNER right after the boundary that follows
// ITEM, with the consumer OWNER slab at op scratch [0, 11,008) (tp7m_owner::kOwnerConsSlabBytes).
template <class Ctx_> __device__ void phase_item(const Ctx_ &c);
// QKFIN + ITEM without a CTA barrier between them (ia_tp7m_item_phase.cuh): the item setup and a
// CTA barrier, then the consumer warps run their QKFIN tasks and enter their item roles, while the
// producer group and the issuer start the items at once (QKFIN uses no shared memory and no TMEM;
// every item input QKFIN produces is a tag-validated record).
template <class Ctx_> __device__ void phase_qkfin_item(const Ctx_ &c, UnitState &u);
// the producer warps at the end of ITEM: the first A pages of the CTA's first OPROJ unit (the unit
// and count phase_oproj computes); returns the pages issued (ia_tp7m_oproj_phase.cuh).
template <class Ctx_> __device__ int oproj_first_pages(const Ctx_ &c, UnitState &u);
// OPROJ (ia_tp7m_oproj_phase.cuh): every thread of the CTA calls it once; the CTA's units in the
// canonical order of ia_tp7m_oproj_plan.h; the B gate of a unit of group grp is kCntOImage word grp
// >= tokens(grp) x use, then the operand fence. This segment runs the opb pipelines only
// (oproj_opb, N > 144: TMEM [0, 312); oproj_opb_w, N = 136 / 144: TMEM [0, 336)); op scratch up to
// 90,112 B; the ring. Writes the RS records of the CTA's kh 0 units (inbox1 of the owners); in the
// wide calls also those of its kh 1 unit (tokens 96..N-1: kWideSplit = 96).
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u);
// OWNER (ia_tp7m_oproj_phase.cuh): every thread; (token, chunk) tasks, attn_out rows and AG
// records. Follows OPROJ without a CTA barrier: the producer worker starts once its warps issued
// the CTA's OPROJ pages, the consumer worker after the CTA's OPROJ units.
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c);

// ---- entry: slot epochs and use counts ----
// Every CTA: main kEpochAttn[cta] += 1, main epoch_b_off(B)[cta] = use count + 1 (also written to
// the MoE arena's words, the MoE kernel of the layer reads them), tail kEpochAttn / epoch_b_off(B)
// each their own + 1. One thread of each CTA (kEntryThread); the stores precede the CTA's PDL
// trigger (the ABI's PDL ordering), which the same thread executes after the entry CTA barrier and
// its fence.acq_rel.gpu (attention_body).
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
// phase of the thread is). The proxy fence then orders the thread's generic shared memory accesses
// of the phase before the next phase's bulk copies and MMAs on those bytes.
__device__ __forceinline__ void phase_drain() {
  asm volatile("cp.async.wait_all;" ::: "memory"); // committed to a group or not
  attn::fence_proxy_async_smem();
}

// One warp (all lanes): every lane acquires a monotonic counter word once it reached target: every
// lane polls the word with its own acquire load (32 ns back-off between polls) until it observes
// the target.
__device__ __forceinline__ void warp_wait_counter(const uint32_t *word, uint32_t target) {
  // every lane polls with its own acquire load: one L2 round trip when the word is already at the
  // target (a relaxed poll by lane 0 followed by every lane's acquire load would take two)
  while (!counter_reached(ld_acquire_gpu(word), target))
    __nanosleep(32);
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

// The kernel body. Shared memory: dyn = kDynamicSmemBytes (op scratch + ring); static: the ring
// barriers, the unit barriers and the TMEM address word below, the NORM token-slot
// barriers (g_tp7m_norm_bars) g_tp7m_plan1 / g_tp7m_proj_issued, the opb barriers
// (g_tp7m_opb_bars), the entry's s_ep words, the big pass's barriers (ia_tp7m_proj.cuh
// g_tp7m_big_bars) and the wide pass's B sub-stage barriers (ia_attn_unit.cuh g_wide_bsub_full /
// g_wide_bsub_free).
__shared__ __align__(8) uint64_t g_tp7m_ring_bars[2 * kRingSlots];
__shared__ __align__(8) attn::unit::Bars g_tp7m_unit_bars;
__shared__ uint32_t g_tp7m_tmem;
// the warp of the CTA's TMEM allocation (at entry, no grid wait needed: attention_body) and
// release (after the exit boundary): producer warp 10, idle at entry and in NORM
constexpr int kTmemWarp = 10;
// the thread of the entry stores and the PDL trigger: warp 11 lane 0 (the ITEM issuer later; idle
// at entry and in NORM, where producer thread 0 issues the PROJ prefetch at once and the other
// producer threads have no NORM work)
constexpr int kEntryThread = kBlock - 32;
static_assert(kEntryThread >= kConsumerThreads + 32 + kRingSlots,
              "kEntryThread: not a ring barrier init thread");
// NORM: one mbarrier per token slot of the CTA (ia_tp7m_norm.cuh), initialized at entry, parity 0
// once
__shared__ __align__(8) uint64_t g_tp7m_norm_bars[2];
// the big PROJ pass's early plans (item_plan_early_big): item 1's plan of a two-item CTA ([0] its
// count, -1: not made; [1] its request past; [2 + e] entry e's block id; [2 + kSelMax + e] its
// block-table page), written by warp 11 during PROJ, read by producer warp 8 after the PROJ
// hand-off barrier kBarProjDone (every producer thread waits on it; phase_qkfin_item); and the word
// the big pass's MMA warp sets after its last MMA issue (ends warp 11's polls). Both initialized at
// entry by thread 0.
constexpr int kPlan1Words = 2 + 2 * 128;
__shared__ int g_tp7m_plan1[kPlan1Words];
__shared__ int g_tp7m_proj_issued;
// The own-pipeline OPROJ pass (ia_tp7m_oproj_phase.cuh opb: oproj_opb for N > kWRows, oproj_opb_w
// for the wide calls): three A slots and three B stages of codes, their mbarriers in static shared
// memory, initialized at entry by thread 0 (used from the end of ITEM, the first A pages, to the
// end of OPROJ; never repurposed). afull / bfull: 1 + tx (the issuing thread); no empty barriers
// (slots 3..5 and 9..11 unused: the A / B refills wait the page's mma commit, no retire lane); sf:
// 4 (lane 0 of each scale-feed warp); mma: 1 (tcgen05.commit of the page); acc_full: 1 (commit of
// the unit); acc_free: 8 (lane 0 of every consumer warp after its epilogue loads).
namespace opb {
constexpr int kNS = 3;
enum : int {
  kAFull = 0,
  kBFull = 6,
  kSf = 12,
  kMma = 15,
  kAccFull = 18,
  kAccFree = 19,
  kBars = 20
};
} // namespace opb
__shared__ __align__(8) uint64_t g_tp7m_opb_bars[opb::kBars];
__device__ __forceinline__ void opb_init_bars() {
#pragma unroll
  for (int i = 0; i < opb::kNS; ++i) {
    mbar_init(smem_u32(&g_tp7m_opb_bars[opb::kAFull + i]), 1u);
    mbar_init(smem_u32(&g_tp7m_opb_bars[opb::kBFull + i]), 1u);
    mbar_init(smem_u32(&g_tp7m_opb_bars[opb::kSf + i]), 4u);
    mbar_init(smem_u32(&g_tp7m_opb_bars[opb::kMma + i]), 1u);
  }
  mbar_init(smem_u32(&g_tp7m_opb_bars[opb::kAccFull]), 1u);
  mbar_init(smem_u32(&g_tp7m_opb_bars[opb::kAccFree]), uint32_t(kConsumerWarps));
}

__device__ __forceinline__ void attention_body(const MegaArgs &ix, const MegaArgs &ir, int flags,
                                               uint8_t *dyn) {
  const int tid = threadIdx.x, cta = blockIdx.x;
  Ctx c{};
  c.ix = &ix;
  c.ir = &ir;
  c.flags = flags;
  c.cta = cta;
  c.tid = tid;
  c.lane = tid & 31;
  c.warp = tid >> 5;
  c.smem = dyn;
  c.ring = dyn + kOpScratchBytes;
  c.arena = ix.peers[ix.rank];
  c.tail_arena = ir.peers[ir.rank];
  // 1. The grid wait. With kIaEntryWait, or without a predecessor MoE (no programmatic dependence:
  //    the wait returns at once; the plain rows of an unchained call), every thread waits here. A
  //    chained call waits only at the ITEM -> OPROJ boundary (late_wait below): the phases before
  //    it read nothing of the predecessor MoE but its epoch-tagged all-gather packets and the
  //    residual rows behind its NORM stamps (acquire), words that kernels before the predecessor
  //    wrote (the kernels before the predecessor have completed when this call launches:
  //    ia_m3_abi.h "Launch order"), the request and block tables, weights, and this grid's own
  //    records in the layer's slot; and they write only the layer's slot, its KV pages and
  //    attn_residual_out, none of which the predecessor MoE reads or writes. So a CTA that lands
  //    while the MoE drains starts its NORM and PROJ pages at once.
  const bool late_wait = (flags & kIaEntryWait) == 0 && (flags & kIaChained) != 0;
  if (!late_wait)
    pdl_wait_grid();
  // the TMEM allocation on producer warp 10 (kTmemWarp: no entry or NORM work of its own), at once
  // (no grid wait needed: every kernel's CTA holds a whole SM, ia_m3_abi.h "Launch order", so the
  // predecessor's CTA on this SM has exited, its TMEM freed), in parallel with warp 0's entry work
  // (thread 0's NORM row copies, the shape load, slot 1's copies, the mbarrier inits); ordered
  // before every TMEM use by that CTA barrier (the address word is read after it); warp 10 also
  // releases it at the exit
  if (c.warp == kTmemWarp)
    attn::tc_tmem_alloc(smem_u32(&g_tp7m_tmem));
  if (tid == 0) {
    g_tp7m_plan1[0] =
        -1; // no early plan of item 1 yet (the entry CTA barrier orders it before PROJ)
    g_tp7m_proj_issued = 0;
    mbar_init(smem_u32(&g_tp7m_norm_bars[0]), 1u);
    mbar_init(smem_u32(&g_tp7m_norm_bars[1]), 1u);
    mbar_fence_init();
    norm_issue_early(c, true); // slot 0's NORM rows before the shape load (ia_tp7m_norm.cuh)
  }
  c.shape = ShapeTp7::load(ix.requests, ix.block_tables, ix.table_pitch);
  // 2. slot bookkeeping, then the PDL trigger (the next kernel of the stream may launch)
  __shared__ uint32_t s_ep[4];
  if (tid == 0) {
    norm_issue_early(c, false); // the NORM rows' bulk copies first (ia_tp7m_norm.cuh)
    attn::unit::init_bars(&g_tp7m_unit_bars);
    opb_init_bars();
    mbar_fence_init();
  }
  // the slot bookkeeping on kEntryThread (warp 11 lane 0: no entry or NORM work of its own), in
  // parallel with thread 0's NORM copies and barrier setup; it also makes the fenced PDL trigger
  // below (the ABI's PDL ordering: the stores, the fence and the trigger in one thread's program
  // order)
  if (tid == kEntryThread)
    advance_slot(c.arena, c.tail_arena, ix.moe_arena, c.shape.n_requests, cta, s_ep[0], s_ep[1],
                 s_ep[2], s_ep[3]);
  ring_init_barriers(g_tp7m_ring_bars);
  __syncthreads();
  // The ABI's PDL ordering: kEntryThread made every entry store of the CTA (advance_slot: the main
  // / tail epoch and use-count words, the MoE arena's copies); its gpu-scope fence makes them
  // visible before its PDL trigger, so a dependent grid that reads them after the trigger (before
  // its own grid wait) observes this call's values. Only kEntryThread waits for the fence: it has
  // no bulk copy in flight (thread 0 issued the NORM copies) and no NORM work (the producer warps'
  // only NORM work is producer thread 0's PROJ prefetch); a fence on thread 0 would wait behind
  // thread 0's in-flight NORM bulk copies, on the NORM path.
  if (tid == kEntryThread) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    pdl_trigger();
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
              attn::unit::bar_addrs(&g_tp7m_unit_bars),
              0,
              0,
              tp7m_plan::PlanPre{-1, 0, {-1, -1, -1, -1}, {0, 0, 0, 0}}};
  // 3. the phases
  phase_norm(c, u);
  phase_boundary();
  phase_proj(c, u);
  // no barrier here: phase_proj ends with its own hand-off (ia_tp7m_proj.cuh proj_end: the wide
  // pass's phase_boundary; for N = 152 .. 256 the consumers go to QKFIN after their kBarProjDone
  // arrival, the producers wait on it, invalidate, drain and fence)
  phase_qkfin_item(c, u);
  phase_boundary();
  // the chained call's grid wait (every thread): the predecessor MoE has completed before the first
  // OPROJ / OWNER store (attn_out, the RS and AG records)
  if (late_wait)
    pdl_wait_grid();
  phase_oproj(c, u);
  phase_owner(c);
  // 4. exit: TMEM back, every thread executed the grid wait (the ABI's grid-dependency wait: at 1
  //    or before OPROJ). Every thread first fences its generic global stores of the call to the
  //    async proxy (writer side): the step's K rows QKFIN stored into the pages (read by later
  //    calls' TMA K gathers only)
  asm volatile("fence.proxy.async.global;" ::: "memory");
  phase_boundary();
  if (c.warp == kTmemWarp)
    attn::tc_tmem_dealloc(c.tmem);
}

} // namespace tp7m
} // namespace m3ia
