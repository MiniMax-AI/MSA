#pragma once
// The multi-request TP7 attention kernel body (ranks 1..7): one persistent CTA per SM (kGrid = 148,
// 384 threads: 8 consumer warps + 4 producer warps), every CTA runs the phases of the layer in
// order:
//   entry   request table, epochs and use counts of the slot (main, tail, MoE arena), one TMEM
//           allocation (512 columns)
//   NORM    (token, slice) tasks: x^ = rms(x + residual) as the xq unit image, residual_out
//   PROJ    main units (34 tiles x 4 K splits, 7 pages) and tail units (2 ta tiles x 14 K splits, 2
//           pages), 128-token passes
//   QKFIN   (head, request) tasks: split-order sum, BF16, norm, rope, E4M3 -> Q8 / K8 records, K8
//           rows into the pages
//   ITEM    token items (token, segment), placed statically; segment merge by the token's segment
//           0; O image rows -> line kCntOImage
//   OPROJ   units (group, tile j, K half kh): kh 1 stores its FP32 slice + line kCntOprojPair, kh 0
//           adds it -> RS records
//   OWNER   (token, chunk) tasks: the 7 sources' RS records in source order -> attn_out, AG records
// Each phase is a function of (Ctx, phase-local state); a phase hands nothing to the next one
// through registers or shared memory: every hand-off goes through an arena region and a counter
// line (ia_tp7m_regions.h), so the phase boundary inside a CTA is a CTA barrier (TMEM and the op
// scratch / ring are phase-local; see "phase boundary" below).
#include "ia_attn_unit.cuh"
#include "ia_shape.cuh"
#include "moe_m3_abi.h"

#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

namespace m3ia {
namespace tp7m {

constexpr uint32_t kTmemCols = attn::kTcTmemCols; // the CTA's one allocation, entry to exit
// The unit phases (PROJ, OPROJ) of every call of the instance run on the unit engine's four B
// stages of at most 64 tokens (ia_attn_unit.cuh): every B stage of a pass issued at the gate, MMA N
// = the pass width rounded up to 16. The stages' barriers (the compact barriers) of a unit phase
// are initialized before it (PROJ's at the entry, OPROJ's at ITEM's end: compact_bar_init_one, one
// barrier per thread) and invalidated after it; each unit phase restarts the B stage counts at 0
// (compact_phase_begin_preinit).
static_assert(tp7m_policy::kNMax <= attn::unit::kCompactTokens,
              "every call of the instance is one pass on the 64-token B stages");
// The thread of the CTA's PROJ release arrivals: consumer warp 7's lane 0, which has no role in a
// unit pass before the epilogue (thread 0 is a scale-feed warp of the CTA's next unit); the arrival
// is red.async.release.gpu (ia_m3_sync.cuh), so the thread does not block on a release fence. It is
// a consumer thread, so the consumer barrier before it orders every consumer thread's partial
// stores before its release. The same thread makes the CTA's selection ACK arrival at OPROJ's start
// (ia_tp7m_oproj_phase.cuh selection_ack_arrive), where it has no role before its unit's epilogue
// either.
constexpr int kLateReleaseTid = 7 * 32;
static_assert(
    kLateReleaseTid < kConsumerThreads && kLateReleaseTid % 32 == 0 && kLateReleaseTid / 32 >= 4,
    "the PROJ release thread is lane 0 of a consumer warp outside the scale-feed warps 0..3");
// The compact stage barriers one per thread: thread i initializes barrier kind i % 3 of stage i / 3
// (bfull: count 1 + tx, bempty: 1, sfb: 4).
__device__ __forceinline__ void compact_bar_init_one(uint32_t bstage_s, int i) {
  const uint32_t st = uint32_t(i) / 3u, kind = uint32_t(i) % 3u;
  const uint32_t bar = kind == 0u   ? attn::unit::BGeo::bfull(bstage_s, st)
                       : kind == 1u ? attn::unit::BGeo::bempty(bstage_s, st)
                                    : attn::unit::BGeo::sfb(bstage_s, st);
  mbar_init(bar, kind == 2u ? 4u : 1u);
  mbar_fence_init();
}
// PROJ's compact barriers are initialized at the entry (warp 1 lanes 0..11, one each, fenced,
// ordered by the entry CTA barrier; NORM uses the op scratch below kCBarOff only), so PROJ only
// restarts the B stage counts.
static_assert(
    attn::unit::kCBarOff >= 28928u && 3u * attn::unit::kCStages <= 32u,
    "NORM's op scratch [0, 28,928) lies below the compact barriers; one warp initializes them");
__device__ __forceinline__ void compact_phase_begin_preinit(attn::unit::UnitBState &bs,
                                                            attn::unit::UnitCState &cs) {
  bs.bitem = 0u;
  cs.bitem = 0u;
}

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

// Unit-engine state shared by the PROJ and OPROJ phases of a CTA (the ring item counts, the pass
// count and the slot parities carry over between the two unit phases, the B stage counts restart at
// 0 in each, compact_phase_begin_preinit; the engine derives every barrier phase from them).
struct UnitState {
  Producer prod; // producer threads (warps 8..11)
  Consumer cons; // consumer threads (warps 0..7)
  attn::unit::UnitBState bs;
  attn::unit::UnitCState cs;
  attn::unit::BarAddrs bars;
  int proj_early; // producer threads: A pages of the CTA's first PROJ unit issued at the entry
                  // (proj_issue_early)
};

// ---- phase hooks: each defined by its phase header, included by the kernel TU before this file is
//   instantiated ----
// NORM's early loads (registers of the calling thread): the CTA task's row records and gamma,
// issued right after the request table is read, before the entry's slot bookkeeping (inputs of the
// call only; no store).
struct NormPre {
  uint4 xv[3], rv[3];
  uint4 gam[3];
  int issued; // 1: xv, rv and gam hold this thread's loads (plain rows, the CTA has a task)
};
template <class Ctx_> __device__ void norm_issue(const Ctx_ &c, NormPre &np);
template <class Ctx_> __device__ void phase_norm(const Ctx_ &c, const NormPre &np);
template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u);
template <class Ctx_> __device__ int proj_issue_early(const Ctx_ &c, Producer &p);
// During QKFIN (producer warps 8..10): ITEM's setup (the item barriers, the Q^T padding rows).
template <class Ctx_> __device__ void phase_item_plan(const Ctx_ &c);
// At the end of PROJ (producer warps 8..10): the selection plan of the CTA's static item into the
// relocated plan region.
template <class Ctx_> __device__ void phase_item_preplan(const Ctx_ &c);
template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c);
// ITEM: returns with no cp.async in flight; the drain and the proxy fence after it are the caller's
// (the ITEM -> OPROJ phase_boundary). A CTA without OPROJ units enters OWNER right after the
// boundary that follows ITEM, with the consumer OWNER slab at op scratch [0, 6,880) (5 tasks).
template <class Ctx_> __device__ void phase_item(const Ctx_ &c);
// OPROJ (ia_tp7m_oproj_phase.cuh): every thread of the CTA calls it once; consumer thread
// kLateReleaseTid first makes the CTA's selection ACK arrival (after ITEM: every selection read of
// the CTA precedes it); the CTA's units in the canonical order of ia_tp7m_oproj_plan.h; the B gate
// of a unit of group grp is kCntOImage word grp >= tokens(grp) x use, then the operand fence. TMEM
// [0, 128) (single accumulator), the SFA banks [256, 288) and the compact SFB banks [432, 464); op
// scratch [0, 87,040); the ring. Writes the RS records of the CTA's kh 0 units (inbox1 of the
// owners).
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u);
// OWNER (ia_tp7m_oproj_phase.cuh): every thread; (token, chunk) tasks, attn_out rows and AG
// records. Follows OPROJ without a CTA barrier: the producer worker starts once its warps issued
// the CTA's OPROJ pages and the CTA's consumers ended their OPROJ units (named barrier
// kBarOprojOwner, ia_tp7m_oproj_phase.cuh phase_oproj), the consumer worker after the CTA's OPROJ
// units; both workers first wait for the rank's pair line (their RS record polls start behind it,
// ia_tp7m_owner.cuh OwnerArgs::gate_word).
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c);

// ---- entry: slot epochs and use counts ----
// Every CTA: main kEpochAttn[cta] += 1, main epoch_b_off(B)[cta] = use count + 1 (also written to
// the MoE arena's words, the MoE kernel of the layer reads them), tail kEpochAttn / epoch_b_off(B)
// each their own + 1. Thread 0 of each CTA; the stores precede the CTA's PDL trigger (the ABI's PDL
// ordering).
// The loads are issued ahead (thread 0, before the grid wait, together with the request table's
// shape words): the epoch words and the use counts of every B of the instance's range
// (slot_preload); advance_slot_pre then selects the call's B and makes the stores.
constexpr int kSlotBMin = tp7m_policy::kNMin / 8,
              kSlotBCount = tp7m_policy::kNMax / 8 - kSlotBMin + 1;
struct SlotPre {
  uint32_t me, te;
  uint32_t mu[kSlotBCount], tu[kSlotBCount];
};
__device__ __forceinline__ void slot_preload(const uint8_t *main_arena, const uint8_t *tail_arena,
                                             int cta, SlotPre &p) {
  p.me = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(main_arena + arena::kEpochAttn) + cta);
  p.te = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(tail_arena + arena::kEpochAttn) + cta);
#pragma unroll
  for (int i = 0; i < kSlotBCount; ++i) {
    p.mu[i] = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(main_arena + arena::epoch_b_off(kSlotBMin + i)) + cta);
    p.tu[i] = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(tail_arena + arena::epoch_b_off(kSlotBMin + i)) + cta);
  }
}
__device__ __forceinline__ void advance_slot_pre(const SlotPre &p, uint8_t *main_arena,
                                                 uint8_t *tail_arena, uint8_t *moe_arena, int b,
                                                 int cta, uint32_t &epoch, uint32_t &use,
                                                 uint32_t &tail_epoch, uint32_t &tail_use) {
  uint32_t mu = p.mu[0], tu = p.tu[0];
#pragma unroll
  for (int i = 1; i < kSlotBCount; ++i)
    if (b == kSlotBMin + i) {
      mu = p.mu[i];
      tu = p.tu[i];
    }
  epoch = p.me + 1u;
  use = mu + 1u;
  tail_epoch = p.te + 1u;
  tail_use = tu + 1u;
  st_relaxed_gpu(reinterpret_cast<uint32_t *>(main_arena + arena::kEpochAttn) + cta, epoch);
  st_relaxed_gpu(reinterpret_cast<uint32_t *>(main_arena + arena::epoch_b_off(b)) + cta, use);
  st_relaxed_gpu(reinterpret_cast<uint32_t *>(tail_arena + arena::kEpochAttn) + cta, tail_epoch);
  st_relaxed_gpu(reinterpret_cast<uint32_t *>(tail_arena + arena::epoch_b_off(b)) + cta, tail_use);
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
// landed. cp.async copies are waited here; a phase that issues bulk copies waits their mbarriers
// before it returns (no copy of a phase may be in flight after it, whatever the next phase of the
// thread is). The proxy fence then orders the thread's generic shared memory accesses of the phase
// before the next phase's bulk copies and MMAs on those bytes.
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

// The QKFIN -> ITEM boundary split by role: the ITEM producer group (warps 8..10), whose QKFIN work
// is ITEM's setup (item barriers, Q^T rows; fenced by each writer), arrives on named barrier
// kBarQkfinItem and starts ITEM at once (its first ITEM work: the item's gathers into the ring
// slots and the op scratch panel; a claimed item's Q^T record polls, the static item's being WG0's
// / WG1's; none of it touches what the other warps use in QKFIN, which is no shared memory besides
// the item's plan and setup bytes); every other warp finishes its QKFIN jobs, then waits at the
// barrier (bar.sync: the producers' arrivals release their setup stores, the waiters acquire them),
// as at phase_boundary.
constexpr int kBarQkfinItem = 7;
__device__ __forceinline__ void phase_boundary_item_split(int warp) {
  if (warp >= kConsumerWarps && warp < kConsumerWarps + 3) {
    attn::fence_proxy_async_smem();
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarQkfinItem), "n"(kBlock) : "memory");
    return;
  }
  attn::tc_fence_before();
  asm volatile("cp.async.wait_all;" ::: "memory");
  attn::fence_proxy_async_smem();
  named_sync(kBarQkfinItem, kBlock);
  attn::tc_fence_after();
}

// The kernel body. Shared memory: dyn = kDynamicSmemBytes (op scratch + ring); static: the unit
// barriers, the ring barriers and the TMEM address word.
__shared__ __align__(8) uint64_t g_tp7m_ring_bars[2 * kRingSlots];
__shared__ __align__(8) attn::unit::Bars g_tp7m_unit_bars;
__shared__ uint32_t g_tp7m_tmem;
// QKFIN's head-ready mbarriers (ia_tp7m_qkfin.cuh): one per PROJ head word of the pass-0 lines (bit
// h of the QKFIN jobs: main / K head h <= 16, tail head 17 + t), count 1, initialized at the entry
// (threads 32 .. 32 + kQkReadyBars - 1, i.e. warp 1 lanes 0 .. 20, each fenced, before the entry
// barrier); the CTA's QKFIN poller arrives on head h's barrier once after its acquire of that
// head's PROJ arrivals, the head's job warps wait its phase 0 (one phase per launch; never
// invalidated: these static bytes have no other use)
constexpr int kQkReadyBars = kMaxHeads + 1 + kTailMaxHeads;
__shared__ __align__(8) uint64_t g_tp7m_qk_bar[kQkReadyBars];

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
  c.smem = smem_generic(
      smem_u32(dyn)); // the same bytes, through the folded shared base (ia_m3_sync.cuh smem_u32)
  c.ring = c.smem + kOpScratchBytes;
  c.arena = ix.peers[ix.rank];
  c.tail_arena = ir.peers[ir.rank];
  // 0. before the grid wait, nothing a predecessor kernel writes: the request table's two shape
  //    words (the host writes the table before the step that reads it and no kernel writes it,
  //    request_table.h), the CTA's slot words (below) and the CTA's own shared memory barriers (the
  //    unit and ring barriers, PROJ's compact barriers, QKFIN's head barriers). The table read and
  //    the barrier setup then overlap the grid wait instead of following it, and every NORM CTA
  //    (also those of tokens >= kNMin) issues its row loads right after it. The TMEM allocation
  //    needs no grid wait: every kernel's CTA holds a whole SM (ia_m3_abi.h "Launch order"), so the
  //    predecessor's CTA on this SM has exited, its TMEM freed, before this CTA landed.
  const ShapeTp7::Pre shp = ShapeTp7::issue(ix.requests);
  // thread 0's slot-word loads (main / tail kEpochAttn and epoch_b_off of every B of the range:
  // slot_preload) with the table's words, before the grid wait. Only the receive call of this
  // slot's layer (this kernel's entry, one thread per CTA) writes these words, and ia_m3_abi.h
  // "Launch order" guarantees that the previous call on a slot has completed on this rank before
  // the next call on it starts (pool >= kPoolMin; a kernel may even read the words its direct
  // predecessor advanced before its grid wait). ptxas places thread 0's first use of the values
  // (advance_slot_pre's + 1) right behind the loads and the warp's scoreboard holds all of warp 0
  // there: placed after the grid wait, that round trip would sit before warp 0's NORM row loads;
  // here it overlaps the barrier setup and the table's round trip
  SlotPre sp;
  if (tid == 0)
    slot_preload(c.arena, c.tail_arena, cta, sp);
  if (tid == 0) {
    attn::unit::init_bars(&g_tp7m_unit_bars);
    mbar_fence_init();
  }
  if (tid >= 32 && tid < 32 + kQkReadyBars) { // warp 1 lanes 0 .. 20 (lanes 0 .. 11 also init
                                              // PROJ's compact barriers)
    mbar_init(smem_u32(&g_tp7m_qk_bar[tid - 32]), 1u);
    mbar_fence_init();
  }
  ring_init_barriers(g_tp7m_ring_bars);
  // PROJ's compact barriers (compact_phase_begin_preinit)
  if (c.warp == 1 && c.lane < int(3u * attn::unit::kCStages))
    compact_bar_init_one(smem_u32(c.smem) + attn::unit::kBStageOff, c.lane);
  // 0b. weights only, before the grid wait: the producer warps of a CTA that holds no NORM task at
  //     any N of the instance issue the first A page of the CTA's first PROJ unit into the ring
  //     (the layer's packed weight pages: no kernel writes them; the ring and its barriers are this
  //     CTA's own, initialized above by warp 9 and fenced)
  int proj_early = 0;
  if (c.warp >= kConsumerWarps && tp7m_policy::proj_early_cta(cta)) {
    producer_sync();
    Producer ep = make_producer(make_ring(c.ring, g_tp7m_ring_bars));
    proj_early = proj_issue_early(c, ep);
  }
  // 1. The grid wait. With kIaEntryWait, or without a predecessor MoE (no programmatic dependence:
  //    the wait returns at once), every thread waits here. A chained call waits only at the ITEM ->
  //    OPROJ boundary (late_wait below): the phases before it read nothing of the predecessor MoE
  //    but its epoch-tagged all-gather packets and the residual rows behind its NORM stamps
  //    (acquire), words that kernels before the predecessor wrote (the kernels before the
  //    predecessor have completed when this call launches: ia_m3_abi.h "Launch order"), the request
  //    and block tables, weights, and this grid's own records in the layer's slot; and they write
  //    only the layer's slot, its KV pages and attn_residual_out, none of which the predecessor MoE
  //    reads or writes. So a CTA that lands while the MoE drains starts its NORM and PROJ pages at
  //    once.
  const bool late_wait = (flags & kIaEntryWait) == 0 && (flags & kIaChained) != 0;
  if (!late_wait)
    pdl_wait_grid();
  // the NORM task's row loads in flight during the shape check and the slot bookkeeping below (the
  // check comes after them). A norm_sure CTA's loads do not read the shape: they read row
  // tok < kNMin, which every valid call of the instance has (N >= kNMin). The other NORM CTAs wait
  // for N, the table's first word, and issue their loads only when tok < N and N <= kNMax. So
  // before the check every row read has tok < max(kNMin, min(N, kNMax)): with a table that fails
  // the check by N < kNMin, the norm_sure CTAs read rows N .. kNMin - 1 before the check traps
  // (such a call traps in either order)
  c.shape = ShapeTp7::finish_values(shp, ix.requests, ix.block_tables, ix.table_pitch);
  NormPre np;
  norm_issue(c, np);
  c.shape.check();
  if (c.warp == 0)
    attn::tc_tmem_alloc(smem_u32(&g_tp7m_tmem));
  // 2. slot bookkeeping, then the PDL trigger (the next kernel of the stream may launch; a chained
  //    call's grid wait follows it, as the index kernel's trigger precedes its exit wait)
  __shared__ uint32_t s_ep[4];
  if (tid == 0)
    advance_slot_pre(sp, c.arena, c.tail_arena, ix.moe_arena, c.shape.n_requests, cta, s_ep[0],
                     s_ep[1], s_ep[2], s_ep[3]);
  __syncthreads();
  if (tid == 0)
    pdl_trigger();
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
  u.prod.item += uint32_t(proj_early);
  u.proj_early = proj_early;
  // 3. the phases
  phase_norm(c, np);
  phase_boundary();
  phase_proj(c, u);
  // The PROJ -> QKFIN boundary split by role: the ITEM producer group (warps 8..10), whose QKFIN
  // work (ITEM's setup) writes PROJ's op scratch, first makes its static item's plan (bytes PROJ
  // never touches), then waits at named barrier kBarProjQkfin for every warp's PROJ end (MMAs
  // completed, TMEM and smem reads done); every other warp drains and arrives there and starts its
  // QKFIN jobs at once (no shared memory, no TMEM; threads 0..11's compact-barrier inval before
  // that arrival follows every producer operation on those barriers: the producers' last B-stage
  // issue precedes the consumers' waits on it).
  constexpr int kBarProjQkfin = 8;
  if (c.warp >= kConsumerWarps && c.warp < kConsumerWarps + 3) {
    phase_item_preplan(c);
    attn::tc_fence_before();
    phase_drain();
    named_sync(kBarProjQkfin, kBlock);
    attn::tc_fence_after();
  } else {
    attn::tc_fence_before();
    phase_drain();
    // every thread passed its last operation on PROJ's compact barriers; invalidated before this
    // arrival, so the producers' bar.sync orders it before ITEM's copies into those bytes (the
    // item's last panel slot)
    if (tid < int(3u * attn::unit::kCStages))
      mbar_inval(smem_u32(c.smem) + attn::unit::kBStageOff + attn::unit::kCBarOff +
                 8u * uint32_t(tid));
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarProjQkfin), "n"(kBlock) : "memory");
    attn::tc_fence_after();
  }
  // OPROJ's compact barriers at the same bytes are initialized at ITEM's end
  // (ia_tp7m_item_phase.cuh phase_item)
  phase_qkfin(c);
  phase_boundary_item_split(c.warp);
  phase_item(c);
  phase_boundary();
  // the chained call's grid wait (every thread): the predecessor MoE has completed before the
  // first OPROJ / OWNER store (attn_out, the RS and AG records)
  if (late_wait)
    pdl_wait_grid();
  phase_oproj(c, u);
  phase_owner(c);
  // 4. exit: TMEM and OPROJ's compact barriers went back at OPROJ's end, every thread executed the
  //    grid wait (the ABI's grid-dependency wait: at 1, or before OPROJ in a chained call), no
  //    cp.async is in flight (ITEM's were drained at the ITEM -> OPROJ boundary) and no async-proxy
  //    access follows: each warp leaves after its OWNER work.
}

} // namespace tp7m
} // namespace m3ia
