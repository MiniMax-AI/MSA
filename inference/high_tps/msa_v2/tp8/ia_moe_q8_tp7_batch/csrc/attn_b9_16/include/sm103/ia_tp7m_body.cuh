#pragma once
// The multi-request TP7 attention kernel body (ranks 1..7): one persistent CTA per SM (kGrid = 148,
// 384 threads: 8 consumer warps + 4 producer warps), every CTA runs the phases of the layer in
// order:
//   entry   request table, epochs and use counts of the slot (main, tail, MoE arena), one TMEM
//           allocation (512 columns)
//   NORM    one token per CTA (the CTA form, token = CTA): x^ = rms(x + residual) as the xq unit
//           image, residual_out
//   PROJ    main units (34 tiles x 4 K splits, 7 pages at every N) and tail units (2 ta
//           tiles x 14 K splits, 2 pages), 128-token passes
//   QKFIN   (request b, head h, token pair) warp tasks (G <= 2: an item CTA's consumer warps take
//           its token's 16 main heads, rows straight into its Q^T): split-order sum, BF16, norm,
//           rope, E4M3 -> Q8 / K8 records, K8 rows into the pages
//   ITEM    token items (token, segment g < G): item k on CTA k (N G <= kGrid, at most one per CTA;
//           each CTA's failing ticket claim and its selection ACK at the start of OPROJ); G = 2:
//           the last of the token's two segment arrivals merges; G = 1: the item writes its O image
//           directly; O image rows -> line kCntOImage
//   OPROJ   units (group, tile j, K half kh): kh 1 stores its slice (FP32), its tile's ready flag +
//           line kCntOprojPair, kh 0 waits for its own tile's flag and adds the slice -> RS records
//   OWNER   (token, chunk) tasks: the 7 sources' RS records in source order -> attn_out, AG records
// Each phase is a function of (Ctx, phase-local state). A phase's results go to the next one
// through arena regions and counter lines (ia_tp7m_regions.h); the boundary inside a CTA is a CTA
// barrier (phase_boundary below), except PROJ -> QKFIN (split by role on named barriers 6 / 7,
// attention_body) and QKFIN -> ITEM (no CTA barrier: each ITEM role starts when its own warps
// finished their QKFIN tasks; the consumer warps pass bar.sync 7 there, which the producers arrive
// at before their QKFIN tasks) and OPROJ -> OWNER (a CTA barrier between tcgen05 fences, no
// phase_drain; warp kTmemWarp releases the CTA's TMEM after it, so the layer kernel's exit has no
// CTA barrier). State that crosses a boundary on purpose, each piece tracked by its own barriers:
// the unit engine's ring / B-stage counts and barrier phases (UnitState, PROJ -> OPROJ); the A
// page of the CTA's first PROJ unit issued into the ring during NORM (a CTA with a token and a
// main unit: the first page of its first unit, its tail unit's when it holds one, else its main
// unit's; phase_proj_issue_first; proj_pf: ring full / empty barriers); the first item's plan,
// written by the producer group after its PROJ pages above the unit engine's op scratch (read by
// the producer group after named barrier 6 and, for the tiles' parameters, by WG0 / WG1,
// softmax_loop / merge_loop, after named barrier 7, which the producers arrive at only after
// barrier 6), the item barriers (above the plan, initialized by the producer group right after
// it), and its first tiles' gathers into ring slots 0, 1 at the start of QKFIN (on those
// barriers); an item-less CTA's first OPROJ A pages, issued into the ring at the end of ITEM, and
// at G = 1 an item CTA's, issued by its producer warps during the O-image merge (ring full / empty
// barriers; phase_oproj continues from them).
#include "ia_attn_unit.cuh"
#include "ia_shape.cuh"
#include "moe_m3_abi.h"

#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

namespace m3ia {
namespace tp7m {

constexpr uint32_t kTmemCols =
    attn::kTcTmemCols; // the CTA's one allocation, entry to the OPROJ -> OWNER barrier
// The warp that allocates and releases the CTA's TMEM (the same warp, as tcgen05.alloc / dealloc
// require): producer warp 11.
constexpr int kTmemWarp = kBlock / 32 - 1;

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
  int proj_pf; // producer threads: A pages of the CTA's first PROJ unit (pass 0) issued during NORM
};

// ---- phase hooks: each defined by its phase header, included by the kernel TU before this file is
//   instantiated ----
template <class Ctx_>
__device__ void phase_norm(const Ctx_ &c, bool issued, UnitState &u, uint32_t nbar);
// The A pages of the CTA's first PROJ unit (pass 0) into the ring ahead of phase_proj (every
// producer thread; weights only, no gate; ia_tp7m_proj.cuh): returns the pages issued, which
// phase_proj then skips.
template <class Ctx_> __device__ int phase_proj_issue_first(const Ctx_ &c, UnitState &u);
// NORM's first row copies at entry (no predecessor MoE): issued right after the grid wait when
// has_token (the caller's knowledge that token c.cta exists: below the instance's smallest N
// always, else from the request table's N); true when issued.
template <class Ctx_>
__device__ bool phase_norm_issue(const Ctx_ &c, uint32_t nbar, bool has_token, bool gamma_pre);
template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u);
// QKFIN: true on a consumer warp that ran a local task (that warp's end of QKFIN -- named barrier
// 7 and its q_full arrival -- ran inside the phase, right after the task; ia_tp7m_qkfin.cuh).
template <class Ctx_> __device__ bool phase_qkfin(const Ctx_ &c);
// ITEM: returns with every item copy landed (phase_drain at its end; its TMA / cp.async copies
// waited); only an item-less CTA's first OPROJ A pages, issued into the ring at its end, and at G =
// 1 an item CTA's (issued during its O-image merge) may still be in flight (the ring's full
// barriers). A CTA without OPROJ units passes phase_oproj without a unit and enters OWNER after the
// CTA barrier that follows it, with the OWNER worker's one slab at op scratch [0, slab_bytes(G))
// inside the B stages (11,008 B for the half-token runs at N <= 74, 13,760 / 19,264 B for balanced
// runs of <= 10 / 14 tasks at N > 74).
template <class Ctx_> __device__ int phase_item(const Ctx_ &c, UnitState &u);
// ITEM's first item ahead of its phase (ia_tp7m_item_phase.cuh): its plan by the producer group
// after its PROJ pages (op scratch above the unit engine's), its first tiles' gathers at the start
// of QKFIN (ring slots 0, 1).
template <class Ctx_> __device__ void phase_item_preplan(const Ctx_ &c);
template <class Ctx_> __device__ void phase_item_preissue(const Ctx_ &c);
template <class Ctx_> __device__ void phase_item_setup_cons(const Ctx_ &c);
template <class Ctx_> __device__ void phase_item_setup_bars(const Ctx_ &c);
template <class Ctx_> __device__ void phase_item_qfull_arrive(const Ctx_ &c);
// OPROJ (ia_tp7m_oproj_phase.cuh): every thread of the CTA calls it once; the CTA's units in the
// canonical order of ia_tp7m_oproj_plan.h; the B gate of a unit of group grp is kCntOImage word grp
// >= tokens(grp) x use, then the operand fence. TMEM [0, 320) (two alternating accumulators [0,
// 256), the SFA banks [256, 288), the four SFB banks [288, 320)) and the second chain's accumulator
// kTmemAccX [384, 512) (OPROJ kh = 0 units); op scratch [0, 87,040); the ring. Writes the RS
// records of the CTA's kh 0 units (inbox1 of the owners).
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u, int prefetched);
// OWNER (ia_tp7m_oproj_phase.cuh): every thread; (token, chunk) tasks, attn_out rows and AG
// records. Follows OPROJ after a CTA barrier (attention_body): the CTA's one worker (all 384
// threads) starts once the CTA's OPROJ units ended.
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c);

// ---- entry: slot epochs and use counts ----
// Every CTA: main kEpochAttn[cta] += 1, main epoch_b_off(B)[cta] = use count + 1 (also written to
// the MoE arena's words, the MoE kernel of the layer reads them), tail kEpochAttn / epoch_b_off(B)
// each their own + 1. Thread 0 of each CTA; the stores precede the CTA's PDL trigger (the ABI's PDL
// ordering).
// The slot words read ahead: thread 0 loads, right after the entry grid wait (a chained call:
// before its late wait; only this slot's receive calls write the words, and the previous one has
// completed, ia_m3_abi.h "Launch order"), the main / tail kEpochAttn words of its CTA and the use
// counts of every request count of the instance's range (they do not wait for the request table's
// B, whose load was issued ahead of the grid wait; the words of the other B are only read), so that
// advance_slot_pre needs no further L2 round trip. Every word is this CTA's own (earlier calls
// wrote it; this call writes it only below).
struct SlotPre {
  static constexpr int kB0 = tp7m_policy::kNMin / 8, kBN = tp7m_policy::kNMax / 8 - kB0 + 1;
  uint32_t me, te, mu[kBN], tu[kBN];
};
__device__ __forceinline__ void slot_pre_load(const uint8_t *main_arena, const uint8_t *tail_arena,
                                              int cta, SlotPre &p) {
  p.me = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(main_arena + arena::kEpochAttn) + cta);
  p.te = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(tail_arena + arena::kEpochAttn) + cta);
#pragma unroll
  for (int i = 0; i < SlotPre::kBN; ++i) {
    p.mu[i] = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(main_arena + arena::epoch_b_off(SlotPre::kB0 + i)) +
        cta);
    p.tu[i] = ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(tail_arena + arena::epoch_b_off(SlotPre::kB0 + i)) +
        cta);
  }
}
// The slot advance above with the words read ahead.
__device__ __forceinline__ void advance_slot_pre(uint8_t *main_arena, uint8_t *tail_arena,
                                                 uint8_t *moe_arena, int b, int cta,
                                                 const SlotPre &p, uint32_t &epoch, uint32_t &use,
                                                 uint32_t &tail_epoch, uint32_t &tail_use) {
  uint32_t mu = 0u, tu = 0u;
#pragma unroll
  for (int i = 0; i < SlotPre::kBN; ++i)
    if (b == SlotPre::kB0 + i) {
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

// The end of a phase for the calling thread: every cp.async copy it issued has landed (waited
// here); a phase that issues bulk / TMA copies into the op scratch waits their mbarriers before it
// returns. The exceptions are the ring A pages a phase issues for the next unit phase (NORM: the
// first PROJ unit's; ITEM on an item-less CTA, and on an item CTA at G = 1: the first OPROJ
// unit's), which the next phase's consumers wait through the ring's full barriers. The proxy fence
// then orders the thread's generic shared memory accesses of the phase before the next phase's bulk
// copies and MMAs on those bytes.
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
// barriers, the ring barriers, the TMEM address word, the OPROJ kh = 0 unit's two barriers and the
// NORM rows' barrier (below) and the entry's s_ep words.
__shared__ __align__(8) uint64_t g_tp7m_ring_bars[2 * kRingSlots];
__shared__ __align__(8) attn::unit::Bars g_tp7m_unit_bars;
__shared__ uint32_t g_tp7m_tmem;
// the OPROJ kh = 0 unit's two barriers (ia_tp7m_oproj.cuh consume_kh0), initialized at entry with
// the other static barriers, one phase each per launch (at most one kh = 0 unit per CTA: one token
// group):
//   [0] pair: count 1 + tx, consumer warp 6's arrive.expect_tx, completed by its bulk copies of the
//       K-half-1 slice into two freed ring slots;
//   [1] slot: count 1, the retire lane's arrival right after it retired page npages - 3 of the
//       unit.
__shared__ __align__(8) uint64_t g_tp7m_pair_bars[2];
// the NORM rows' barrier (ia_tp7m_norm.cuh phase_norm_issue): count 1 + tx, thread 32's
// arrive.expect_tx of the three rows' bytes, completed by its three bulk copies of them;
// initialized by thread 32 ahead of the grid wait (CTA-local shared memory, no global data), one
// phase per launch (one token per CTA: N <= kGrid), waited at parity 0 by every thread in
// phase_norm after the entry barrier; never invalidated (static shared memory, not reused as data).
__shared__ __align__(8) uint64_t g_tp7m_norm_bar;
// Item CTA at G <= 2 (QKFIN's local tasks, ia_tp7m_qkfin.cuh task2): the main heads whose PROJ word
// consumer warp 7 observed complete (bit h): 0 from entry (thread 0, before the entry barrier), set
// by warp 7's lane 0 with st.release.cta after its fence.acquire.gpu, read by consumer warps 0 .. 6
// with ld.acquire.cta. One use per launch.
__shared__ uint32_t g_tp7m_head_mask;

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
  // 1. the request table's N and B ahead of the grid wait: request_table.h, "the host writes a
  //    parity between replays, before the step that reads it; no kernel writes the table", so no
  //    kernel of the stream (the predecessor grid included) writes these words: their round trip
  //    overlaps the wait (only data of the immediate predecessor or of concurrent grids needs the
  //    wait / an acquire). Every CTA with a token then issues its NORM rows right after the wait.
  //    The table's other words (past, req_id) and the block tables are read on use (ia_shape.cuh).
  //    The load is issued here and its words are checked (ShapeTp7::finish: a table outside the
  //    instance's range traps) only after the first CTAs' NORM rows went out, below.
  const ShapeTp7::Raw table_raw = ShapeTp7::issue(ix.requests);
  // the NORM rows' barrier, initialized and fenced ahead of the wait by the thread that arms it and
  // issues the rows' bulk copies on it after the wait (phase_norm_issue); every waiter waits after
  // the entry barrier
  if (tid == 32) {
    mbar_init(smem_u32(&g_tp7m_norm_bar), 1u);
    mbar_fence_init();
    // a CTA below kNMin (it holds a token in every call the instance accepts) without the MoE
    // packet input: the barrier armed with the three rows' bytes and the gamma row (a weight of the
    // layer: no grid writes it) issued ahead of the grid wait; x and the residual (the
    // predecessor's data) follow after it (phase_norm_issue)
    if (cta < ShapeTp7::kNMin && ix.moe_ag == nullptr) {
      constexpr uint32_t kRowBytes = 2u * uint32_t(kH);
      mbar_arrive_expect_tx(smem_u32(&g_tp7m_norm_bar), 3u * kRowBytes);
      bulk_g2s(smem_u32(dyn) + 2u * kRowBytes, ix.input_gamma, kRowBytes,
               smem_u32(&g_tp7m_norm_bar)); // norm::kStG
    }
  }
  // 2. The grid wait. With kIaEntryWait, or without a predecessor MoE (no programmatic dependence:
  //    the wait returns at once; the x / residual rows of an unchained call), every thread waits
  //    here. A chained call waits only at the ITEM -> OPROJ boundary (late_wait below): the phases
  //    before it read nothing of the predecessor MoE but its epoch-tagged all-gather packets and
  //    the residual rows behind its NORM stamps (acquire), words that kernels before the
  //    predecessor wrote (the kernels before the predecessor have completed when this call
  //    launches: ia_m3_abi.h "Launch order"), the request and block tables, weights, and this
  //    grid's own records in the layer's slot; and they write only the layer's slot, its KV pages
  //    and attn_residual_out, none of which the predecessor MoE reads or writes. So a CTA that
  //    lands while the MoE drains starts its NORM and PROJ pages at once. The TMEM allocation needs
  //    no grid wait: every kernel's CTA holds a whole SM (ia_m3_abi.h "Launch order"), so the
  //    predecessor's CTA on this SM has exited, its TMEM freed, before this CTA landed.
  const bool late_wait = (flags & kIaEntryWait) == 0 && (flags & kIaChained) != 0;
  if (!late_wait)
    pdl_wait_grid();
  SlotPre slot_pre;
  if (tid == 0) // the slot words ahead of advance_slot_pre
    slot_pre_load(c.arena, c.tail_arena, cta, slot_pre);
  // token cta's rows (op scratch: no other use before NORM), thread 32's three bulk copies on
  // g_tp7m_norm_bar. Every call the instance accepts has N >= kNMin (finish traps otherwise, before
  // any later phase), so a CTA below kNMin holds token cta: its rows go out now, without waiting
  // for the table's words (their L2 round trip was on its NORM path); the other CTAs issue theirs
  // once N is known. The same copies, barrier and bytes.
  const bool norm_early = cta < ShapeTp7::kNMin;
  bool norm_issued =
      norm_early && phase_norm_issue(c, smem_u32(&g_tp7m_norm_bar), true, ix.moe_ag == nullptr);
  c.shape = ShapeTp7::finish(ix.requests, ix.block_tables, ix.table_pitch, table_raw);
  if (!norm_early)
    norm_issued = phase_norm_issue(c, smem_u32(&g_tp7m_norm_bar), cta < c.shape.n_tokens, false);
  // 3. slot bookkeeping (the PDL trigger follows at the NORM -> PROJ boundary, below: the next
  //    kernel of the stream may launch)
  __shared__ uint32_t s_ep[4];
  if (tid == 0) {
    g_tp7m_head_mask = 0u;
    advance_slot_pre(c.arena, c.tail_arena, ix.moe_arena, c.shape.n_requests, cta, slot_pre,
                     s_ep[0], s_ep[1], s_ep[2], s_ep[3]);
    attn::unit::init_bars(&g_tp7m_unit_bars);
    mbar_init(smem_u32(&g_tp7m_pair_bars[0]), 1u);
    mbar_init(smem_u32(&g_tp7m_pair_bars[1]), 1u);
    mbar_fence_init();
  }
  ring_init_barriers(g_tp7m_ring_bars);
  if (c.warp == kTmemWarp) // warp 11, idle at entry: the allocation leaves thread 0's entry path
    attn::tc_tmem_alloc(smem_u32(&g_tp7m_tmem));
  __syncthreads();
  // thread 0's entry stores (advance_slot_pre: relaxed st.gpu of the epoch and use-count words)
  // precede the CTA's PDL trigger with a gpu-scope fence between them (the trigger follows the
  // CTA's entry stores): every CTA triggers at the NORM -> PROJ boundary below, by consumer warp
  // 6's lane 0 after a fence.acq_rel.gpu of its own (the entry stores precede it through the CTA
  // barriers since entry).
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
              0};
  int oproj_pf = 0; // A pages of the CTA's first OPROJ unit issued at the end of ITEM
  // 4. the phases
  phase_norm(c, norm_issued, u, smem_u32(&g_tp7m_norm_bar));
  phase_boundary();
  // the CTA's PDL trigger, once, by consumer warp 6's lane 0 (no role in a PROJ pass's main loop,
  // so its fence stalls no PROJ role): thread 0's entry stores precede it through the CTA
  // barriers since entry, and its fence.acq_rel.gpu (cumulative over the writes those barriers
  // ordered before it) orders them at gpu scope before the trigger.
  if (tid == 6 * 32) {
    fence_acq_rel_gpu();
    pdl_trigger();
  }
  phase_proj(c, u);
  // The PROJ -> QKFIN boundary split by role (named barriers 6 and 7, every thread of the CTA):
  // the consumer warps do not wait at a CTA barrier for the producer group's item plan (its
  // selection polls can end the PROJ phase on the slowest CTA) before their QKFIN tasks, which
  // use no TMEM and no shared memory except, at G <= 2, the item's own Q^T rows (the consumer
  // warps' local main-head tasks, ia_tp7m_qkfin.cuh; each such warp passes bar.sync 7 and arrives
  // on q_full inside phase_qkfin, right after its local task) (a late QKFIN start delays the whole
  // layer).
  //   consumers: their PROJ tcgen05 loads fenced (before_thread_sync) and their async copies
  //     drained, the flag word and the Q^T padding rows (item_setup_cons; every PROJ MMA had read
  //     the op scratch when they read the accumulator) fenced to the async proxy, then bar.arrive
  //     6, their QKFIN tasks, then bar.sync 7 (the producers' item barrier initialization) and
  //     tcgen05.fence::after_thread_sync before their ITEM roles;
  //   producers: the item plan (after their PROJ pages), then the item barriers' initialization
  //     by producer threads 0 .. 37 and its fence (the barriers lie above the plan, in op scratch
  //     that no PROJ unit uses: ItemCfg::kItemBarOff), bar.sync 6 (every consumer thread's PROJ
  //     ended: its accumulator loads, so every MMA that read a ring slot / B stage completed; and
  //     its part of the item setup, the flag word and the Q^T padding rows, written before its
  //     arrival; and, every thread of the CTA taking part, the barriers' initialization before
  //     every later arrival, wait and pre-issued TMA box on them, so no producer barrier follows
  //     it), after_thread_sync, bar.arrive 7, the pre-issue, their QKFIN tasks, their ITEM roles.
  // Liveness: bar 6 waits only for the consumers' unconditional arrival before their QKFIN tasks
  // and the producers' after their plan and barrier setup (neither waits for the other side); bar
  // 7 only for the producers' unconditional arrival after bar 6; QKFIN tasks wait for PROJ words
  // of the grid's units, which never wait for a barrier of this boundary.
  attn::tc_fence_before();
  phase_drain();
  const bool consumer = c.warp < kConsumerWarps;
  if (consumer) {
    phase_item_setup_cons(c); // the flag word and the Q^T padding rows (their PROJ MMAs
                              // completed), async-proxy fenced
    named_arrive(6, kBlock);
  } else {
    phase_item_preplan(c);
    // the item barriers (above the plan, in op scratch no PROJ unit uses) initialized and fenced
    // before named barrier 6: barrier 6 (every thread of the CTA) orders the initialization
    // before every later arrival, wait and pre-issued TMA box on them
    phase_item_setup_bars(c);
    named_sync(6, kBlock);
    attn::tc_fence_after();
    named_arrive(7, kBlock);
    phase_item_preissue(c);
  }
  const bool qfull_done = phase_qkfin(c); // one call site for every warp (code size)
  if (consumer && !qfull_done) { // (a warp with a local task passed both inside phase_qkfin)
    named_sync(7, kBlock);
    attn::tc_fence_after();
    phase_item_qfull_arrive(c); // only item-less CTAs' warps get here: returns, no arrival
  }
  oproj_pf = phase_item(c, u);
  phase_boundary();
  // the chained call's grid wait (every thread): the predecessor MoE has completed before the
  // first OPROJ / OWNER store (attn_out, the RS and AG records)
  if (late_wait)
    pdl_wait_grid();
  phase_oproj(c, u, oproj_pf);
  // the OWNER worker starts once the CTA's OPROJ units ended (one worker of all 384 threads). The
  // barrier also ends the CTA's tcgen05 use (OWNER issues none): every thread's tcgen05 work
  // (OPROJ's MMAs, observed complete through acc_full by the consumers that read their
  // accumulators; its TMEM loads, retired by tcgen05.wait::ld) is ordered before it by
  // tcgen05.fence::before_thread_sync, and the allocating warp (kTmemWarp, a producer warp)
  // releases the TMEM columns right after it, before it joins the OWNER worker
  // (tcgen05.fence::after_thread_sync, then the dealloc) instead of after an exit barrier: the
  // release leaves the OWNER tail, and the exit below needs no CTA barrier.
  attn::tc_fence_before();
  __syncthreads();
  if (c.warp == kTmemWarp) {
    attn::tc_fence_after();
    attn::tc_tmem_dealloc(c.tmem);
  }
  phase_owner(c);
  // 5. exit: TMEM released above; every thread waited its predecessor grid (the
  //    ABI's grid-dependency wait: at entry or before OPROJ) and drains its own cp.async copies
  //    (OWNER issues none); no CTA barrier
  phase_drain();
}

} // namespace tp7m
} // namespace m3ia
