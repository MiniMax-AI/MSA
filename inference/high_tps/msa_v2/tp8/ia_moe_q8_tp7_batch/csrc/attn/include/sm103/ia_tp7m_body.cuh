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
//   ITEM    token items (token, segment), ticketed; segment merge by the last arrival; O image
//           rows -> line kCntOImage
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
template <class Ctx_> __device__ void phase_norm(const Ctx_ &c);
template <class Ctx_> __device__ void phase_proj(const Ctx_ &c, UnitState &u);
template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c);
// ITEM: returns with no shared memory write in flight (phase_drain at its end; its bulk / TMA
// copies waited). A CTA without OPROJ units enters OWNER right after the boundary that follows
// ITEM, with the consumer OWNER slab at op scratch [0, 5,504).
template <class Ctx_> __device__ void phase_item(const Ctx_ &c);
// OPROJ (ia_tp7m_oproj_phase.cuh): every thread of the CTA calls it once; the CTA's units in the
// canonical order of ia_tp7m_oproj_plan.h; the B gate of a unit of group grp is kCntOImage word grp
// >= tokens(grp) x use, then the operand fence. TMEM [0, 304) (single accumulator); op scratch [0,
// 87,040); the ring. Writes the RS records of the CTA's kh 0 units (inbox1 of the owners).
template <class Ctx_> __device__ void phase_oproj(const Ctx_ &c, UnitState &u);
// OWNER (ia_tp7m_oproj_phase.cuh): every thread; (token, chunk) tasks, attn_out rows and AG
// records. Follows OPROJ without a CTA barrier: the producer worker starts once its warps issued
// the CTA's OPROJ pages, the consumer worker after the CTA's OPROJ units.
template <class Ctx_> __device__ void phase_owner(const Ctx_ &c);

// ---- entry: slot epochs and use counts ----
// Every CTA: main kEpochAttn[cta] += 1, main epoch_b_off(B)[cta] = use count + 1 (also written to
// the MoE arena's words, the MoE kernel of the layer reads them), tail kEpochAttn / epoch_b_off(B)
// each their own + 1. Thread 0 of each CTA; the stores precede the CTA's PDL trigger (the ABI's PDL
// ordering).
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

// One warp (all lanes): every lane acquires a monotonic counter word once it reached target; lane 0
// polls with a back-off, then each lane's acquire load (normally its first) observes it.
__device__ __forceinline__ void warp_wait_counter(const uint32_t *word, uint32_t target, int lane) {
  if (lane == 0)
    while (!counter_reached(ld_relaxed_gpu(word), target))
      __nanosleep(32);
  __syncwarp();
  while (!counter_reached(ld_acquire_gpu(word), target)) {
  }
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
__shared__ __align__(8) uint64_t g_tp7m_ring_bars[2 * kRingSlots];
__shared__ __align__(8) attn::unit::Bars g_tp7m_unit_bars;
__shared__ uint32_t g_tp7m_tmem;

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
  // 1. predecessor data (request table, MoE AG packets, the previous layer's arena words) only
  //   after the grid wait
  pdl_wait_grid();
  c.shape = ShapeTp7::load(ix.requests, ix.block_tables, ix.table_pitch);
  // 2. slot bookkeeping, then the PDL trigger (the next kernel of the stream may launch)
  __shared__ uint32_t s_ep[4];
  if (tid == 0) {
    advance_slot(c.arena, c.tail_arena, ix.moe_arena, c.shape.n_requests, cta, s_ep[0], s_ep[1],
                 s_ep[2], s_ep[3]);
    attn::unit::init_bars(&g_tp7m_unit_bars);
    mbar_fence_init();
  }
  ring_init_barriers(g_tp7m_ring_bars);
  if (c.warp == 0)
    attn::tc_tmem_alloc(smem_u32(&g_tp7m_tmem));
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
  // 3. the phases
  phase_norm(c);
  phase_boundary();
  phase_proj(c, u);
  phase_boundary();
  phase_qkfin(c);
  phase_boundary();
  phase_item(c);
  phase_boundary();
  phase_oproj(c, u);
  phase_owner(c);
  // 4. exit: TMEM back, every predecessor waited (the ABI's grid-dependency wait: done at 1)
  phase_boundary();
  if (c.warp == 0)
    attn::tc_tmem_dealloc(c.tmem);
}

} // namespace tp7m
} // namespace m3ia
