#pragma once
// ITEM phase of the layer kernel (ranks 1..7): the transposed token attention items
// (ia_tp7m_item.cuh, CfgTLayer): items (token, segment g < G), G = item_segments(N)
// (ia_tp7m_policy.h); item k on CTA k mod kGrid (static placement, every item planned up front; no
// claims); the token's selection records, Q8 records of its 16 + ta heads and the request's K8
// records are polled for their tags; G = 1 at every N of this segment (single_segment below): the
// item writes its O image directly (no kPvIn segment record; an item without a tile writes an empty
// record and merges it), then adds one to kCntOImage word tok / kOprojGroupTokens. Lane 0 of warp
// 11 (ack_lane, before its converged issue loop), once the CTA's plans are read, arrives once on
// the panel barrier (the last arrival writes the selection ACK) and adds max(items of the CTA, 1)
// to kCntItemTicket. Five K panels in flight (ring slots 0..3 and one in the op scratch,
// kPanelXOff); the op scratch also holds Q^T, P^T, the coefficients, the barriers and the plans.
// TMEM [0, 480) (S^T [0, 160), the O^T halves [160, 320) and [320, 480)). The phase ends with every
// item barrier invalidated and phase_drain (no copy in flight).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item.cuh"
#include "ia_tp7m_oproj.cuh"

namespace m3ia {
namespace tp7m {

namespace item {
using C = attn::tp7m::CfgTLayer;
// The most items a CTA holds over the instance's token range (static placement k = cta + kGrid r):
// one plan buffer each.
constexpr int max_items_per_cta() {
  int m = 1;
  for (int n = tp7m_policy::kNMin; n <= tp7m_policy::kNMax; n += kTokensPerRequest) {
    const int it = (n * tp7m_policy::item_segments(n) + kGrid - 1) / kGrid;
    m = it > m ? it : m;
  }
  return m;
}
static_assert(max_items_per_cta() <= C::kPlanBufs, "every item of a CTA has its plan buffer");
// G = 1 at every N of the instance: every item is its token's only segment (ia_tp7m_item.cuh
// merge_loop's direct epilogue at the item's last tile)
constexpr bool single_segment() {
  for (int n = tp7m_policy::kNMin; n <= tp7m_policy::kNMax; n += kTokensPerRequest)
    if (tp7m_policy::item_segments(n) != 1)
      return false;
  return true;
}
static_assert(single_segment(), "one segment per token at every N of the instance");
static_assert(C::kTmEnd <= kTmemCols && C::kScratchEnd <= kOpScratchBytes &&
                  kRingSlotBytes >= attn::tp7m::kPanelBytes &&
                  kRingSlots >= C::kPanelSlots - C::kPanelXSlots &&
                  tp7m_policy::kOprojGroupTokens % kTokensPerRequest == 0,
              "the layer item fits the CTA's TMEM, op scratch and ring");

template <class Ctx_> __device__ __forceinline__ attn::tp7m::ItemArgs item_args(const Ctx_ &c) {
  const MegaArgs &am = *c.ix;
  const int n = c.shape.n_tokens, b = c.shape.n_requests;
  attn::tp7m::ItemArgs a{};
  a.n_tokens = n;
  a.n_req = b;
  a.heads = kMaxHeads + c.ir->active_heads;
  a.G = c.shape.item_segments();
  a.use = c.use;
  a.c = __fmul_rn(am.softmax_scale, 1.4426950408889634f);
  a.past = c.shape.table->past;
  a.btab = c.shape.block_tables;
  a.bt_pitch = c.shape.table_pitch;
  a.kpool = am.cache;
  a.zero16 = c.arena + arena::kZeroPanel;
  a.seg_cnt = Counter::at(c.arena, b, kCntPvIn).word; // word tok of the kCntPvIn lines
  a.ticket = Counter::at(c.arena, b, kCntItemTicket).word;
  a.req_id = c.shape.table->req_id;
  a.arena_main = c.arena;
  a.arena_tail = c.tail_arena;
  a.pv_main = c.arena;
  a.pv_tail = c.tail_arena;
  a.oimg_cnt = Counter::at(c.arena, b, kCntOImage).word;
  a.panel_barrier = am.panel_barrier;
  a.selection_ack = am.selection_ack;
  a.epoch = c.epoch;
  a.tail_epoch = c.tail_epoch;
  a.head_base = head_base_of_rank(am.rank);
  // the K pool's tensor map 1 (box {128 B, 16 rows}, 128-B swizzle: two loads per block, the panel
  // layout of ia_tp7m_item.cuh) when it is encoded for this call's pool (k_tmap_valid bit 1): the
  // address of the __grid_constant__ parameter; else nullptr (cp.async rows only)
  a.k_tmap = (am.k_tmap_valid & 2u) != 0u ? static_cast<const void *>(&am.k_tmap[1]) : nullptr;
  return a;
}
static_assert(kCntPvInLines * kCounterLineWords == kNCap &&
                  pv_in_line(kCounterLineWords) == kCntPvIn + 1 &&
                  arena::kCounterLine == size_t(kCounterLineWords) * 4,
              "the kCntPvIn words of the tokens are consecutive: word tok of line kCntPvIn's base");
} // namespace item

// The early plan hook (ia_tp7m_body.cuh declaration; called by producer warps 8 / 9 at the end of
// their roles in the wide PROJ pass, ia_tp7m_proj.cuh): warp 8 + r makes the plan of the CTA's item
// r into u.plan (attn::tp7m::plan_early: one non-blocking read of the selection records, registers
// and global loads only); phase_qkfin_item hands it to the producer group in the wide calls (N =
// 136 / 144; nullptr otherwise: the big pass's early plans are item_plan_early_big's, below). Warps
// other than 8 / 9 and CTAs without the item keep count -1 (the plan is made after the boundary).
template <class Ctx_> __device__ void item_plan_early(const Ctx_ &c, UnitState &u) {
  using C = item::C;
  const int r = c.warp - kConsumerWarps;
  if (r < 0 || r >= C::kPlanBufs)
    return;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  attn::tp7m::plan_early<C>(a, c.cta, kGrid, r, c.lane, u.plan);
}

// The big PROJ pass's early plans (ia_tp7m_body.cuh declaration; producer warp 11 in
// phase_proj_big, 144 < N <= 256, where the warp has no role): the plans of the CTA's items 0 and
// (two-item CTAs) 1, each by plan_early (one non-blocking read of the item's self-validating
// selection records, tag = the call's epoch, then the decode and the block-table pages: the same
// values as plan_selections), repeated after a 32 ns back-off until every item's plan was made or
// the pass's MMA warp issued its last MMA (g_tp7m_proj_issued). Item 0's plan stays in this warp's
// u.plan registers, item 1's goes to g_tp7m_plan1 (static shared memory, which no phase
// repurposes); phase_qkfin_item stores both into the plan buffers after the PROJ hand-off barrier
// (kBarProjDone, every producer thread waits on it). A partial result is dropped (u.plan.count =
// -1: the producers then plan every item after the boundary, plan_selections). No wait on any other
// CTA, rank or barrier: the only loop exit that does not depend on the selection is this CTA's own
// MMA warp, which issues every MMA of the pass without any dependence on this warp.
template <class Ctx_> __device__ void item_plan_early_big(const Ctx_ &c, UnitState &u) {
  using C = item::C;
  static_assert(kPlan1Words == 2 + 2 * attn::tp7m::kSelMax &&
                    tp7m_plan::kPerLane * 32 == attn::tp7m::kSelMax && C::kPlanBufs == 2,
                "g_tp7m_plan1: one item's 128 entries (block id, page), the early plans of a CTA's "
                "two items");
  const attn::tp7m::ItemArgs a = item::item_args(c);
  const int n_items = c.shape.n_tokens * c.shape.item_segments();
  const int nk = c.cta < n_items ? (n_items - 1 - c.cta) / kGrid + 1 : 0;
  u.plan.count = -1;
  if (nk < 1 || nk > C::kPlanBufs)
    return;
  const volatile int *issued = &g_tp7m_proj_issued;
#pragma unroll 1
  for (;;) {
    attn::tp7m::plan_early<C>(a, c.cta, kGrid, 0, c.lane, u.plan);
    bool ok = u.plan.count >= 0;
    if (ok && nk > 1) {
      tp7m_plan::PlanPre p1;
      attn::tp7m::plan_early<C>(a, c.cta, kGrid, 1, c.lane, p1);
      ok = p1.count >= 0; // warp-uniform (plan_early's count)
      if (ok) {
#pragma unroll
        for (int q = 0; q < tp7m_plan::kPerLane; ++q) {
          const int e = c.lane + 32 * q;
          g_tp7m_plan1[2 + e] = p1.blk[q];
          g_tp7m_plan1[2 + attn::tp7m::kSelMax + e] = p1.page[q];
        }
        if (c.lane == 0) {
          g_tp7m_plan1[1] = p1.past;
          g_tp7m_plan1[0] = p1.count;
        }
      }
    }
    if (ok)
      return;
    u.plan.count = -1;
    if (__shfl_sync(0xffffffffu, *issued, 0) != 0)
      return;
    __nanosleep(32);
  }
}

template <class Ctx_> __device__ void phase_item(const Ctx_ &c) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  attn::tp7m::item_setup<C>(c.smem, c.tid);
  __syncthreads();
  attn::tp7m::item_cta<C>(a, c.smem, c.ring, c.tmem, c.cta, kGrid, c.tid);
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  if (c.tid <
      attn::tp7m::kBCount) // thread i invalidates barrier i (every one initialized by item_setup)
    mbar_inval(smem_u32(c.smem + C::kBarOff) + 8u * uint32_t(c.tid));
  phase_drain();
}

// QKFIN and ITEM overlapped (no CTA barrier between them). Shared memory and TMEM are free after
// the PROJ boundary (ia_tp7m_proj.cuh proj_end: the wide calls' CTA barrier; for N = 152 .. 256 the
// producers' wait on kBarProjDone, which every consumer thread arrives on after its last PROJ work;
// QKFIN uses neither), so the producer warps run the item setup (barriers, Q^T padding) while the
// consumer warps run the CTA's QKFIN tasks (phase_qkfin) and then enter their item roles (softmax /
// merge) after the setup barrier below; the producer group (plan, Q^T, panels, K8 injection) and
// the issuer start right after the setup. The item inputs that QKFIN produces are the Q8 / K8
// records, which the producers poll for their tags (the record protocol), so no item step depends
// on this CTA's barrier; the end is phase_item's. The item setup (barriers, Q^T padding, the
// softmax's constant rows) by the 128 producer threads only, so the consumer warps start their
// QKFIN tasks at once (QKFIN uses no shared memory or TMEM): the producers initialize, fence
// (mbarrier init, async proxy), meet on producer_sync and arrive on named barrier kBarSetup
// (release); the consumers, after their QKFIN tasks and before their item roles, sync on it
// (acquire: every setup store and initialization of the producers precedes every consumer use).
// kBarSetup: 128 arrivals + 256 waiters per phase, used once.
constexpr int kBarSetup = 12;
template <class Ctx_> __device__ void phase_qkfin_item(const Ctx_ &c, UnitState &u) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  static_assert(attn::tp7m::kBCount <= kProducerThreads &&
                    kConsumerThreads + kProducerThreads == kBlock,
                "the producer threads initialize every item barrier");
  const bool big_pre =
      !attn::unit::wide_call(c.shape.n_tokens) && c.shape.n_tokens > attn::unit::kWRows;
  if (c.warp >= kConsumerWarps) {
    // the wide pass's release of the CTA's last PROJ unit, deferred past the PROJ -> ITEM CTA
    // barrier (ia_tp7m_proj.cuh proj_release_last_w: kEntryThread, no wait before it)
    proj_release_last_w(c);
    attn::tp7m::item_setup<C>(c.smem, c.tid - kConsumerThreads, kProducerThreads);
    if (big_pre) {
      // the big pass's early plans (item_plan_early_big) into plan buffers 0 / 1 and flags 8 + r
      // (count, -1: not made) / 10 + r (past): warp 11 item 0's from its u.plan registers, warp 8
      // item 1's from g_tp7m_plan1 (written by warp 11 before the PROJ hand-off barrier
      // kBarProjDone, which every producer thread waits on). The same entry stores as
      // producer_loop's early-plan path; neither item_setup nor any other producer thread writes
      // these words before producer_sync below, which orders them before producer_loop reads them
      // (prefill path).
      const attn::tp7m::Smem<C> sm{c.smem, c.ring};
      int *fl = sm.flags();
      const int pw = c.warp - kConsumerWarps;
      if (pw == 3 || pw == 0) {
        const int r = pw == 3 ? 0 : 1;
        const int cnt = r == 0 ? u.plan.count : g_tp7m_plan1[0];
        const int pst = r == 0 ? u.plan.past : g_tp7m_plan1[1];
        if (cnt >= 0) {
          int *eb = sm.ent_blk(r);
          const uint8_t **ea = sm.ent_addr(r);
          const int padded = (cnt + attn::tp7m::kTileBlocks - 1) / attn::tp7m::kTileBlocks *
                             attn::tp7m::kTileBlocks;
#pragma unroll
          for (int q = 0; q < tp7m_plan::kPerLane; ++q) {
            const int e = c.lane + 32 * q;
            if (e < padded) {
              const int blk = r == 0 ? u.plan.blk[q] : g_tp7m_plan1[2 + e];
              const int page = r == 0 ? u.plan.page[q] : g_tp7m_plan1[2 + attn::tp7m::kSelMax + e];
              eb[e] = blk;
              // the block's address: kpool + (page 32 + blk % 32) 16 rows x 256 B (producer_loop's
              // early-plan store)
              ea[e] = blk >= 0 ? a.kpool + (size_t(page) * 32 + size_t(blk & 31)) *
                                               attn::tp7m::kBlockRows * attn::tp7m::kKDim
                               : a.zero16;
            }
          }
        }
        if (c.lane == 0) {
          fl[8 + r] = cnt;
          fl[10 + r] = pst;
        }
      }
    }
    producer_sync();
    asm volatile("bar.arrive %0, %1;" ::"n"(kBarSetup), "n"(kBlock) : "memory");
  } else {
    phase_qkfin(c);
    asm volatile("bar.sync %0, %1;" ::"n"(kBarSetup), "n"(kBlock) : "memory");
    // WG1 (warps 4..7): the discards of the CTA's QKFIN partial lines (every consumer warp's task
    // loads precede the barrier above), before the merge role, whose first wait (the first tile's
    // statistics) lies a QK and a softmax ahead; WG0 enters the softmax role at once
    if (c.warp >= 4)
      qkfin::discard_tasks(c, c.tid - 128);
  }
  // a CTA without items in a wide call (N = 136 / 144: N G < kGrid): after its QKFIN tasks, thread
  // 0 issues the L2 prefetch of its share of the wide OPROJ units' post-gate Wo pages
  // (ia_tp7m_oproj.cuh oproj_rest_l2_prefetch_w)
  {
    const int n_items = c.shape.n_tokens * c.shape.item_segments();
    if (c.tid == 0 && c.cta >= n_items && attn::unit::wide_call(c.shape.n_tokens))
      tp7m_oproj::oproj_rest_l2_prefetch_w(
          tp7m_oproj::oproj_args(*c.ix, c.shape.n_tokens, c.shape.n_requests, c.epoch, c.use),
          c.cta - n_items, kGrid - n_items);
  }
  // The early plans reach producer_loop by one of two paths: the wide calls (N = 136 / 144) pass
  // u.plan, made by producer warps 8 / 9 at the end of the wide PROJ pass (item_plan_early), as
  // `pre` (producer_loop's pre path: flags and two producer barriers); the big pass (144 < N <=
  // 256) passes nullptr there and big_pre = true instead: warp 11 made the plans during the pass
  // (item_plan_early_big) and they were stored into plan buffers 0 / 1 and flags 8 + r / 10 + r
  // above, before producer_sync (producer_loop's prefill path, which skips plan_selections when
  // every item's plan was made, else runs it)
  attn::tp7m::item_cta<C>(a, c.smem, c.ring, c.tmem, c.cta, kGrid, c.tid,
                          attn::unit::wide_call(c.shape.n_tokens) ? &u.plan : nullptr, big_pre);
  // the producer warps (8..11), once the issuer drained (issuer_drain: every MMA of the CTA's tiles
  // completed, so the panels in the ring slots are read out; every TMA box landed before its tile's
  // MMAs; the producers' generic panel writes (cp.async rows, K8 injection) were fenced to the
  // async proxy before their panel_full arrivals): the first A pages of the CTA's first OPROJ unit
  // into the ring, as phase_oproj would issue them after the ITEM boundary (oproj_first_pages,
  // ia_tp7m_oproj_phase.cuh). The consumers' last merges / O image run meanwhile. The edge:
  // issuer_drain (warp 11) waited the o_full commits of the CTA's last kPanelSlots - 1 tiles, and a
  // tcgen05.commit tracks every prior tcgen05 operation of its issuing thread (PTX ISA; one elected
  // issuer thread issues every item MMA and commit), so the last tile's o_full alone covers every
  // QK / PV read of every ring slot; producer_sync orders that observation before the other
  // producer threads, and their bulk copies into the slots come after it (the slots' last
  // async-proxy readers are done; generic writes of the producers into the slots are fenced by the
  // proxy fence below).
  if (c.warp >= kConsumerWarps) {
    producer_sync(); // warp 11's issuer returned (item_cta ends with __syncwarp)
    attn::fence_proxy_async_smem();
    u.oproj_pf = oproj_first_pages(c, u);
  }
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  if (c.tid <
      attn::tp7m::kBCount) // thread i invalidates barrier i (every one initialized by item_setup)
    mbar_inval(smem_u32(c.smem + C::kBarOff) + 8u * uint32_t(c.tid));
  phase_drain();
}

} // namespace tp7m
} // namespace m3ia
