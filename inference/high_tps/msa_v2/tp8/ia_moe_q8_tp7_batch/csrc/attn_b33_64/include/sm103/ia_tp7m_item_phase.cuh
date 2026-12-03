#pragma once
// ITEM phase of the layer kernel (ranks 1..7): the transposed token attention items
// (ia_tp7m_item.cuh, CfgTLayer): items (token, segment g < G), G = item_segments(N)
// (ia_tp7m_policy.h); the first kGrid claims placed statically (CTA cta takes claim
// si_claim(qkfin_col(cta, ta), ta), its static first claim), the rest claimed on kCntItemTicket;
// the token's selection records, Q8 records of its 16 + ta heads and the request's K8 records are
// polled for their tags; at G = 1 (every N of this instance) the merge warps write the token's O
// image directly, then one arrival on kCntOImage word tok / kOprojGroupTokens and one on its
// kCntPvIn word (merge warp 4 lane 0, asynchronous release adds); every CTA's failed claim arrives
// on the panel barrier (the last one writes the selection ACK). Five panels packed from
// kPanelBase of the dynamic shared memory (op scratch and ring); the op scratch below it holds
// Q^T, P^T, the coefficients, the barriers and the planner's two plan buffers (the producer warps
// split into the planner warp 10 and the tile warps 8, 9: ia_tp7m_item.cuh planner_loop /
// tile_loop).
// TMEM [0, 480): S^T, O^T M128 (V dims 64..191) and O^T M64 (V dims 0..63) of the five buffers
// (CfgTLayer kTmEnd). The phase ends with every item barrier invalidated and phase_drain (no ITEM
// copy in flight; the first OPROJ unit's A pages issued by the producer warps at its end may still
// be landing in ring slots 0..2).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item.cuh"

namespace m3ia {
namespace tp7m {

namespace item {
using C = attn::tp7m::CfgTLayer;
static_assert(C::kTmEnd <= kTmemCols && C::kScratchEnd <= kOpScratchBytes &&
                  kRingSlotBytes >= attn::tp7m::kPanelBytes && C::kPanelSlots >= 5 &&
                  tp7m_policy::kOprojGroupTokens % kTokensPerRequest == 0 &&
                  attn::tp7m::kBCount * 8 <= 512 && C::kPanelBase % 1024u == 0 &&
                  C::kScratchEndL <= C::kPanelBase,
              "the layer item fits the CTA's TMEM, op scratch and ring");

template <class Ctx_> __device__ __forceinline__ attn::tp7m::ItemArgs item_args(const Ctx_ &c) {
  const MegaArgs &am = *c.ix;
  const int n = c.shape.n_tokens, b = c.shape.n_requests;
  attn::tp7m::ItemArgs a{};
  a.n_tokens = n;
  a.n_req = b;
  a.heads = kMaxHeads + c.ir->active_heads;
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
  a.k_tmap = &am.k_tmap[1];
  a.use_tma = (am.k_tmap_valid & 2u) != 0u ? 1 : 0;
  // the finish rank reaches OPROJ through the plan header (tile_loop) as the list g_tp7m_oorder,
  // and OWNER (whose rounds follow the CTA's ITEM finish rank) through g_tp7m_orank (the planner's
  // lane 0 stores it at its failed claim)
  a.rank_out = &g_tp7m_orank;
  a.order_out = &g_tp7m_oorder;
  a.otab = g_tp7m_otab;
  a.si_claim =
      *reinterpret_cast<volatile int *>(&g_tp7m_si); // stored under PROJ by the planner warp
  a.wo_pages = am.wo_unit_pages;
  return a;
}
static_assert(kCntPvInLines * kCounterLineWords == kNCap &&
                  pv_in_line(kCounterLineWords) == kCntPvIn + 1 &&
                  arena::kCounterLine == size_t(kCounterLineWords) * 4,
              "the kCntPvIn words of the tokens are consecutive: word tok of line kCntPvIn's base");
} // namespace item

// QKFIN and ITEM with an early item start: the item barriers and the Q^T padding are set up right
// after the PROJ phase boundary, then the producer warps start the item producer at once (planner
// warp: claims, the selection plan, the Q^T record polls; tile warps: the panels' TMA loads) while
// the consumer warps and the issuer warp run the QKFIN units (warps 0..3 and 11 until at most
// kQkfinMergeRest units are unclaimed, tile warps 8 and 9 at most one pair each (kTileWarpPairs)
// under the same bound before their tile loops, warps 4..7 to the end) and then enter the softmax /
// MMA issuer / merge loops. QKFIN uses no dynamic shared memory, no tensor memory and no async
// proxy: only its own static shared memory (the unit claim counter g_tp7m_qkfin_next, reset at
// entry by qkfin_reset before the entry CTA barrier, and the unit table / claim order / preloaded
// inputs written under PROJ), disjoint from the item's op scratch, panels and barriers; every
// cross-CTA input of the producer (selection, Q8, K8 records) is a tag-validated record, so the
// early start needs no further ordering. TMEM: the last PROJ epilogue (proj_final_epilogue: the
// last PROJ pass's acc_full wait and accumulator loads) runs on warps 0..3 right after the set-up
// barrier below, while the other warps start the QKFIN units and the item producer; the ITEM
// issuer's first MMA waits for its tensor memory loads on proj_epi. At the end the producer roles
// drain the issuer's outstanding commits (tile_loop: panel_empty of the last panel-slot tiles;
// planner_loop: q_empty of the last kNQ items), so every MMA that reads a panel or a Q^T buffer
// completed before the producer barrier below; the producer warps then push the A pages of the
// CTA's first OPROJ unit into the ring (the ring slots overlap the panels only, which no role uses
// after ITEM; weights only), so that OPROJ's first MMAs need not wait for them. Then a CTA barrier,
// and the initialized item barriers are invalidated before the op scratch is repurposed. Returns
// the pages' count on the producer warps (0 on the others).
template <class Ctx_>
__device__ int phase_qkfin_item(const Ctx_ &c, UnitState &u, const ProjFinal &pf,
                                uint32_t proj_epi) {
  using C = item::C;
  attn::tp7m::ItemArgs a = item::item_args(c);
  a.proj_epi_bar = proj_epi;
  attn::tp7m::item_setup<C>(c.smem, c.tid);
  // the QKFIN claim counter and gate cache were reset at entry (qkfin_reset; no unit is claimed
  // under PROJ) and the unit table and claim order were written under PROJ (qkfin_proj_worker); the
  // PROJ phase boundary's CTA barrier ordered those
  __syncthreads();
  if (c.warp < 4)
    proj_final_epilogue(c, u, pf, proj_epi);
  phase_qkfin_spread(c); // QKFIN units spread over more warps: 0..9 and 11 (the tile warps one
                         // pair each, kTileWarpPairs; ia_tp7m_qkfin.cuh)
  attn::tp7m::item_cta<C>(a, c.smem, c.ring, c.tmem, c.cta, kGrid, c.tid);
  int first_pf = 0;
  if (c.warp >= kConsumerWarps) {
    producer_sync(); // the item producer's drains (tile thread 0, planner lane 0) and the issuer's
                     // last commits precede it
    first_pf = oproj_first_pages(c, u, *reinterpret_cast<volatile uint32_t *>(&g_tp7m_oorder));
  }
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  // the initialized barriers only (the producer drained every outstanding commit before the
  // barrier): one word per thread in parallel (the phase boundary's CTA barrier orders every
  // invalidation before the bytes are reused)
  if (c.tid < attn::tp7m::kBCount && attn::tp7m::item_bar_count<C>(c.tid) != 0u)
    mbar_inval(smem_u32(c.smem + C::kBarOff) + 8u * uint32_t(c.tid));
  phase_drain();
  return first_pf;
}

} // namespace tp7m
} // namespace m3ia
