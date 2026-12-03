#pragma once
// The multi-request TP7 attention kernel body (ranks 1..7): one persistent CTA per SM (kGrid = 148,
// 384 threads: 8 consumer warps + 4 producer warps), every CTA runs the phases of the layer in
// order:
//   entry   request table, epochs and use counts of the slot (main, tail, MoE arena), one TMEM
//           allocation (512 columns)
//   NORM    (token, slice) tasks: x^ = rms(x + residual) as the xq unit image, residual_out
//   PROJ    main units (34 tiles x 4 K splits, 7 pages) and tail units (2 ta tiles x 14 K splits, 2
//           pages), 128-token passes
//   QKFIN   (head, token) warp tasks: split-order sum, BF16, norm, rope, E4M3 -> Q8 / K8 records,
//           K8 rows to the pages
//   ITEM    token items (token, segment), every item placed statically (N G <= kGrid: item k on
//           the CTA at item_position_n k, the wide item of ia_tp7m_item_wide.cuh, TMEM [0, 384));
//           every CTA still makes its one (failing) ticket claim and its panel barrier arrival (the
//           selection ACK); segment merge by the token's dedicated merger CTA (G = 8 and G = 4: CTA
//           tok, tp7m_policy::merger_cta); O image rows -> line kCntOImage
//   OPROJ   units (group, tile j, K half kh): kh 1 stores its FP32 slice + line kCntOprojPair, kh 0
//           adds it -> RS records
//   OWNER   (token, chunk) tasks: the 7 sources' RS records in source order -> attn_out, AG records
// Each phase is a function of (Ctx, phase-local state); a phase hands nothing to the next one
// through registers or shared memory: every hand-off goes through an arena region and a counter
// line (ia_tp7m_regions.h), so the phase boundary inside a CTA is a CTA barrier (TMEM and the op
// scratch / ring are phase-local; see "phase boundary" below), except PROJ -> ITEM (the consumer
// warps go on to QKFIN, the producer warps meet at a named barrier: attention_body).
#include "ia_attn_unit.cuh"
#include "ia_shape.cuh"
#include "moe_m3_abi.h"

#include "ia_tp7m_policy.h"
#include "ia_tp7m_regions.h"

#include "ia_tp7m_norm_pre.cuh"

namespace m3ia {
namespace tp7m {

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
};

// ---- phase hooks: each defined by its phase header, included by the kernel TU before this file is
//   instantiated ----
// pre / preloaded: the CTA's first NORM task's loads, issued at the entry (preloaded = true) or
// not.
template <class Ctx_> __device__ void phase_norm(const Ctx_ &c, norm::Loads &pre, bool preloaded);
// Returns the CTA's last PROJ unit's counter word for its release at the split PROJ -> ITEM
// boundary (thread 224, at the end of its PROJ role; nullptr on the other threads).
template <class Ctx_> __device__ uint32_t *phase_proj(const Ctx_ &c, UnitState &u);
// The number of PROJ unit passes the CTA's consumers run (one acc_full phase each, in pass order)
template <class Ctx_> __device__ int phase_proj_passes(const Ctx_ &c);
template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c);
// ITEM (inside phase_qkfin_item): returns with no shared memory write in flight (phase_drain at its
// end; its bulk / TMA copies waited). A CTA without OPROJ units enters OWNER after the boundary
// that follows ITEM and the OPROJ -> OWNER CTA barrier, with the consumer OWNER slab at op scratch
// [0, 5,376). The item producers' selection plan of the CTA's item, decoded in registers
// (ia_tp7m_item_phase.cuh item_plan_early): producer thread pt holds entries e = pt + 96 i (i < 2):
// the block id and the K pool address, and the token's entry count. The early polls are unbounded,
// so a CTA with an item always ends its early plan decoded and the item phase reads the plan from
// these registers.
struct ItemPlanEarly {
  int count;
  int blk[2];
  const uint8_t *addr[2];
};
// The producer warps 8..10, after their PROJ ring loop, before their wait at the split PROJ -> ITEM
// boundary (no shared memory, no barrier: the thread's own record loads, polls until the records
// carry the slot epoch, and the block-table loads).
template <class Ctx_> __device__ void item_plan_early(const Ctx_ &c, ItemPlanEarly &ep);
// QKFIN + ITEM fused (ia_tp7m_item_phase.cuh): the consumer warps' QKFIN tasks overlap the item
// setup and the item producers' plan and gathers; the wide item's barriers are invalidated after a
// CTA barrier, then phase_drain. ep: the producer thread's early plan (item_plan_early; other
// threads: unused).
template <class Ctx_> __device__ void phase_qkfin_item(const Ctx_ &c, ItemPlanEarly &ep);
// OPROJ (ia_tp7m_oproj_phase.cuh): every thread of the CTA calls it once; the CTA's units in the
// canonical order of ia_tp7m_oproj_plan.h; the B gate of a unit of group grp is kCntOImage word grp
// >= tokens(grp) x use, then the operand fence. TMEM [0, 304): the unit engine's two accumulators
// [0, 128) / [128, 256) (a pass uses accumulator pass & 1 of the CTA's pass count, which continues
// from PROJ) and the scale banks [256, 304) (SFA [256, 288), the two-stage SFB [288, 304)), plus
// the compact SFB banks [432, 496); op scratch [0, 87,040); the ring. Writes the RS records of the
// CTA's kh 0 units (inbox1 of the owners). Ends with the TMEM dealloc (warp 3) and the compact B
// stage barriers' invalidation (producer warp 11 once its OPROJ copies are issued, after each used
// stage's last bempty phase).
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u);
// OWNER (ia_tp7m_oproj_phase.cuh): every thread; (token, chunk) tasks, attn_out rows and AG
// records. Follows OPROJ after a CTA barrier (attention_body below): both workers start once every
// role of the CTA ended its OPROJ units.
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c);

// ---- entry: slot epochs and use counts ----
// Every CTA: main kEpochAttn[cta] += 1, main epoch_b_off(B)[cta] = use count + 1 (also written to
// the MoE arena's words, the MoE kernel of the layer reads them), tail kEpochAttn / epoch_b_off(B)
// each their own + 1. Thread 0 of each CTA; the stores precede the CTA's PDL trigger (the ABI's PDL
// ordering). In two steps, so that the loads do not wait for the request table: the loads of the
// epoch words and of the use-count words of every B of the instance's range (one round trip, after
// the grid wait), then, once B is known, the stores.
constexpr int kSlotBMin = tp7m_policy::kNMin / kTokensPerRequest,
              kSlotBMax = tp7m_policy::kNMax / kTokensPerRequest;
constexpr int kSlotBCount = kSlotBMax - kSlotBMin + 1;
struct SlotWords {
  uint32_t me, te, mu[kSlotBCount], tu[kSlotBCount];
};
__device__ __forceinline__ void slot_words_load(uint8_t *main_arena, uint8_t *tail_arena, int cta,
                                                SlotWords &w) {
  w.me = ld_relaxed_gpu(reinterpret_cast<uint32_t *>(main_arena + arena::kEpochAttn) + cta);
  w.te = ld_relaxed_gpu(reinterpret_cast<uint32_t *>(tail_arena + arena::kEpochAttn) + cta);
#pragma unroll
  for (int i = 0; i < kSlotBCount; ++i) {
    w.mu[i] = ld_relaxed_gpu(
        reinterpret_cast<uint32_t *>(main_arena + arena::epoch_b_off(kSlotBMin + i)) + cta);
    w.tu[i] = ld_relaxed_gpu(
        reinterpret_cast<uint32_t *>(tail_arena + arena::epoch_b_off(kSlotBMin + i)) + cta);
  }
}
__device__ __forceinline__ void slot_words_store(uint8_t *main_arena, uint8_t *tail_arena,
                                                 uint8_t *moe_arena, int b, int cta,
                                                 const SlotWords &w, uint32_t &epoch, uint32_t &use,
                                                 uint32_t &tail_epoch, uint32_t &tail_use) {
  uint32_t mu = 0u, tu = 0u;
#pragma unroll
  for (int i = 0; i < kSlotBCount; ++i)
    if (b == kSlotBMin + i) {
      mu = w.mu[i];
      tu = w.tu[i];
    }
  epoch = w.me + 1u;
  use = mu + 1u;
  tail_epoch = w.te + 1u;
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
// landed. cp.async copies are waited here; a phase that issues bulk / TMA copies waits their
// mbarriers before it returns (no copy of a phase may be in flight after it, whatever the next
// phase of the thread is). The proxy fence then orders the thread's generic shared memory accesses
// of the phase before the next phase's bulk copies and MMAs on those bytes.
__device__ __forceinline__ void phase_drain() {
  asm volatile("cp.async.wait_all;" ::: "memory"); // committed to a group or not
  attn::fence_proxy_async_smem();
}

// One warp (all lanes): waits until a monotonic counter word reached target. Every lane polls the
// word with acquire loads (one request per warp load: the lanes read the same word, so they see the
// same value and leave together), so every lane's later reads of the data the arrivals published
// follow its own acquire. The pause between two polls (the QKFIN tasks: up to 76 CTAs x 8 warps
// poll the words of one PROJ line at once): fewer loads on the line's L2 slice while its releases
// arrive.
constexpr unsigned kCounterPollBackoffNs = 20;
__device__ __forceinline__ void warp_wait_counter(const uint32_t *word, uint32_t target, int lane) {
  while (!counter_reached(ld_acquire_gpu(word), target))
    __nanosleep(kCounterPollBackoffNs);
  __syncwarp();
}

// The named barrier of the split PROJ -> ITEM boundary: the producer warps only (128 threads: warp
// 11 bar.arrive, warps 8 .. 10 bar.sync; attention_body and ia_tp7m_proj.cuh phase_proj). Ids 0 ..
// 7, 9 and 11 .. 13 have other users (ia_tp7m_proj.cuh kBarProjEpi = 9, kBarRel0 = 11 .. 13; the
// item's 1 .. 7); id 15 (kBarStagger) only on the staggered PROJ prefill branch, which every call
// of the instance takes (tp7m_policy::proj_staggered_prefill, ia_tp7m_proj.cuh phase_proj: producer
// warps 8 .. 10 of a NORM-less single-unit CTA, 96 threads); 8 and 10 are unused.
constexpr int kBarProjItem = 14;
__device__ __forceinline__ void named_arrive_n(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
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
// barriers, the ring barriers and the TMEM address word.
__shared__
    __align__(8) uint64_t g_tp7m_ring_bars[3 * kRingSlots]; // full, empty, sf_full (ia_m3_ring.cuh)
__shared__ __align__(8) attn::unit::Bars g_tp7m_unit_bars;
__shared__ uint32_t g_tp7m_tmem;
// The CTA's gate flags (ia_attn_unit.cuh gate_wait): [0] the PROJ X-ready gate, [1] the OPROJ
// O-image gate; zeroed by thread 50 before the entry CTA barrier; set to 1 (st.release.cta) by
// every gate lane that sees its gate's counter reached, never cleared during the call.
__shared__ uint32_t g_tp7m_gate_flag[2];
// The CTA's OPROJ pair flag (ia_tp7m_oproj.cuh PairAdd): 0 until a pair poller of the CTA (consumer
// warp 5 or 7) saw the pair line at its target and made its acquire; then 1 (stored by one or both
// pollers) for the rest of the call; zeroed by thread 50 before the entry CTA barrier.
__shared__ uint32_t g_tp7m_pair_flag;

static_assert(!tp7m_policy::kUnitCompact ||
                  (tp7m_policy::kUnitCompactTokens == attn::unit::kCompactTokens &&
                   attn::unit::compact_call(tp7m_policy::kNMax) &&
                   attn::unit::kCBarOff + attn::unit::kCBarBytes <= unit_geom::kStagingOff &&
                   attn::unit::kCBarOff >= attn::unit::kBStageEnd),
              "compact B stages: every call of the instance is one pass of at most 32 tokens; "
              "their barriers lie "
              "between the B stages and the staging window");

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
  //   the wait returns at once), every thread waits here. A chained call waits only at the ITEM ->
  //   OPROJ boundary (late_wait below): the phases before it read nothing of the predecessor MoE
  //   but its epoch-tagged all-gather packets and the residual rows behind its NORM stamps
  //   (acquire), words that kernels before the predecessor wrote (the kernels before the
  //   predecessor have completed when this call launches: ia_m3_abi.h "Launch order"), the request
  //   and block tables, weights, and this grid's own records in the layer's slot; and they write
  //   only the layer's slot, its KV pages and attn_residual_out, none of which the predecessor MoE
  //   reads or writes. So a CTA that lands while the MoE drains starts its entry, NORM and PROJ
  //   pages at once.
  const bool late_wait = (flags & kIaEntryWait) == 0 && (flags & kIaChained) != 0;
  if (!late_wait)
    pdl_wait_grid();
  // thread 0: the slot words of every B of the instance first (their stores follow once B is read)
  SlotWords slot_w;
  if (tid == 0)
    slot_words_load(c.arena, c.tail_arena, cta, slot_w);
  // the CTA's first NORM task: its row loads go out now (call inputs, after the grid wait), so that
  // they overlap the slot bookkeeping below (without a predecessor MoE; its packet rows are read in
  // the task). A task of a token below the instance's minimum token count exists in every call (a
  // call with fewer tokens traps at the table read): its loads go out before the request table is
  // read, the others' right after it. The request table's shape words go out first (their round
  // trip overlaps the early row loads below; the late row loads of the CTAs whose task's token is
  // >= kNMin wait for them).
  int pre_n, pre_r;
  shape_words_issue(ix.requests, pre_n, pre_r); // one pinned 8-B load
  norm::Loads norm_pre;
  const int norm_k_any = norm::first_task(cta, tp7m_policy::kNMin);
  const bool norm_early = norm_k_any >= 0 && ix.moe_ag == nullptr;
  if (norm_early)
    norm::issue_loads(ix.x, ix.residual, ix.input_gamma, norm_k_any / tp7m_policy::kNormSlices,
                      norm_k_any % tp7m_policy::kNormSlices, tid, norm_pre);
  c.shape = ShapeTp7::load_pre(ix.requests, ix.block_tables, ix.table_pitch, pre_n, pre_r);
  const int norm_k0 = norm::first_task(cta, c.shape.n_tokens);
  const bool norm_preloaded = norm_k0 >= 0 && ix.moe_ag == nullptr;
  if (norm_preloaded && !norm_early)
    norm::issue_loads(ix.x, ix.residual, ix.input_gamma, norm_k0 / tp7m_policy::kNormSlices,
                      norm_k0 % tp7m_policy::kNormSlices, tid, norm_pre);
  // 2. slot bookkeeping, then the PDL trigger (the next kernel of the stream may launch)
  __shared__ uint32_t s_ep[4];
  if (tid == 0)
    slot_words_store(c.arena, c.tail_arena, ix.moe_arena, c.shape.n_requests, cta, slot_w, s_ep[0],
                     s_ep[1], s_ep[2], s_ep[3]);
  // the unit barriers (threads 32 .. 49, one each) and the compact B stage barriers (threads 64 ..
  // 95, one each), each initializing thread fencing its own initialization before the entry CTA
  // barrier. The compact B stage barriers (op scratch [kCBarOff, + 256) of the B stage base) live
  // from entry to the end of OPROJ (phase_oproj invalidates them): no phase writes those bytes
  // (NORM < 44,032, ITEM < wide::kEnd = 67,616 (static_assert in ia_tp7m_item_phase.cuh: <=
  // kCBarOff), OPROJ staging from kStagingOff, OWNER slabs [0, 5,376) and from kScratchEnd); PROJ
  // and OPROJ continue their B stage counts on them.
  static_assert(
      32 + attn::unit::kBarCount <= 50 && 64 + 4 * int(attn::unit::kCStages) <= kConsumerThreads,
      "the parallel barrier initialization: disjoint thread ranges of the consumer warps 1 and 2");
  if (tid >= 32 && tid < 32 + attn::unit::kBarCount) {
    attn::unit::init_bar_i(&g_tp7m_unit_bars, tid - 32);
    mbar_fence_init();
  }
  if (tid == 50) { // the gate flags (32 + kBarCount <= 50: static_assert below)
    g_tp7m_gate_flag[0] = 0u;
    g_tp7m_gate_flag[1] = 0u;
    g_tp7m_pair_flag = 0u; // the CTA's OPROJ pair flag of this call
  }
  if constexpr (tp7m_policy::kUnitCompact) {
    if (tid >= 64 && tid < 64 + int(4u * attn::unit::kCStages)) {
      attn::unit::init_compact_bar_i(smem_u32(dyn) + attn::unit::kBStageOff, tid - 64);
      mbar_fence_init();
    }
  }
  ring_init_barriers(g_tp7m_ring_bars);
  // the TMEM allocation by warp 3 (warp 0's thread 0 runs the slot bookkeeping meanwhile)
  if (c.warp == 3)
    attn::tc_tmem_alloc(smem_u32(&g_tp7m_tmem));
  __syncthreads();
  // the PDL trigger: after the CTA's entry stores (the slot words, thread 0, before the CTA barrier
  // above) and a gpu-scope fence (cumulative through the CTA barriers: the stores precede thread
  // 0's arrival, the fence follows the barrier's completion), so that the stores are performed
  // before the trigger (the ABI's PDL ordering). Made by consumer warp 7 lane 0 right after the
  // NORM -> PROJ boundary (it has no role there until its first PROJ epilogue), so that the fence's
  // wait and the trigger are off the entry's and NORM's critical path (thread 0 runs the entry
  // bookkeeping and NORM). It precedes the CTA's exit; a chained call's grid wait follows it
  // (late_wait, as the index kernel's trigger precedes its exit wait), otherwise the entry wait
  // precedes it.
  const auto trigger = [&]() {
    fence_acq_rel_gpu();
    pdl_trigger();
  };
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
  // 3. the phases
  ItemPlanEarly item_plan{};
  uint32_t *proj_release = nullptr; // the CTA's last PROJ unit's counter word (warp 7 lane 0),
                                    // released after the boundary
  phase_norm(c, norm_pre, norm_preloaded);
  phase_boundary();
  if (tid == kConsumerThreads - 32)
    trigger();
  proj_release = phase_proj(c, u);
  // the item producers (warps 8..10) decode their item's selection while the CTA's last PROJ MMAs
  // and epilogue run (until the records are in; the consumers do not wait for it at the split
  // boundary below)
  if (c.warp >= kConsumerWarps && c.warp < kConsumerWarps + 3)
    item_plan_early(c, item_plan);
  // The split PROJ -> ITEM boundary. Every thread ends its PROJ role as at a phase boundary
  // (tcgen05 before-sync fence, phase_drain); the consumer warps go on to their QKFIN tasks (warp
  // tasks: global loads, registers, global records; no shared memory, no TMEM) after thread 224's
  // release of the CTA's last PROJ unit; the producer warps meet at named barrier kBarProjItem
  // (14, 128 producer threads) and wait the acc_full phase of the CTA's last PROJ pass (every
  // PROJ MMA, hence every read of the B stages and ring slots, completed), then run the item
  // setup. So a CTA's QKFIN tasks start when its consumer warps end their PROJ roles, not at the
  // end of the producers' early selection plan, and its item setup when its last PROJ MMAs
  // completed. Liveness: a QKFIN task waits for PROJ lines only; every PROJ release follows its
  // unit's epilogue, never a wait on another CTA, so a QKFIN task can wait for its own CTA's
  // units; the producers' barrier needs warps 8 .. 10's plans and warp 11's waits on its own
  // CTA's earlier epilogues, and their acc_full wait the MMA lanes' commits of operands already
  // issued, none of which waits on the producers' item roles.
  attn::tc_fence_before();
  phase_drain();
  if (c.warp < kConsumerWarps) {
    // The consumer warps do not meet the producers at the boundary (they take no part in any
    // shared memory the item phase writes after the last PROJ MMAs: their last epilogue reads
    // TMEM and stores global memory); their TMEM reads reach the item's MMAs through their
    // tcgen05 before-sync fence above and their later q_full arrivals (consumer_qt), which the
    // issuers wait before their after-sync fence and first MMA. Then the CTA's last PROJ unit's
    // single release arrival (its stores precede: the unit's named barrier 9, kBarProjEpi, among
    // all eight consumer warps, which stored its half-pass chunks, then this thread's release,
    // cumulative), before this thread's QKFIN task, which may wait for this line.
    if (proj_release != nullptr)
      red_release_gpu_add(proj_release, 1u);
    phase_qkfin(c);
  } else {
    // The producer warps start the item roles once the CTA's last PROJ pass completed its MMAs
    // (its acc_full: both MMA lanes' commits, which track every earlier MMA of those lanes, so
    // every MMA read of the B stages and ring slots of the PROJ phase is done), not after the
    // consumers' last epilogue: the item setup, the plan's shared memory and the TMA K boxes
    // overlap that epilogue. The parity wait needs the barrier at most one phase behind the CTA's
    // last pass: the producer warps first meet at named barrier 14 (128 threads) after producer
    // warp 11's release loop (rel_by_w11: it waited every earlier unit's epilogue, which followed
    // that unit's acc_full), so every pass before the last completed. Warp 11 arrives there
    // inside phase_proj, right after its last such wait and before that release's fence, when the
    // CTA has units before its last; otherwise here.
    if (c.warp == kConsumerWarps + 3) {
      if (phase_proj_passes(c) <= 1)
        named_arrive_n(kBarProjItem, kProducerThreads);
    } else {
      named_sync(kBarProjItem, kProducerThreads);
    }
    const int proj_passes = phase_proj_passes(c);
    if (proj_passes > 0) {
      const uint32_t last = uint32_t(proj_passes - 1);
      attn::tc_bar_wait(u.bars.acc_full(last & 1u), (last >> 1) & 1u);
    }
  }
  attn::tc_fence_after();
  phase_qkfin_item(c, item_plan);
  phase_boundary();
  // the chained call's grid wait (every thread): the predecessor MoE has completed before the
  // first OPROJ / OWNER store (attn_out, the RS and AG records)
  if (late_wait)
    pdl_wait_grid();
  phase_oproj(c, u);
  // a CTA barrier between the CTA's OPROJ units and its OWNER workers, so that the producer
  // worker's RS record polls do not load L2 during the CTA's OPROJ passes
  __syncthreads();
  phase_owner(c);
  // 4. exit (every thread executed the grid wait: at entry or before OPROJ). TMEM and the compact
  //   B stage barriers went back after the CTA's OPROJ units (phase_oproj), so the threads leave
  //   without an exit CTA barrier.
}

} // namespace tp7m
} // namespace m3ia
