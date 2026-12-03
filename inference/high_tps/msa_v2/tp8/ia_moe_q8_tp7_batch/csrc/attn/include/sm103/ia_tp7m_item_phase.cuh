#pragma once
// ITEM phase of the layer kernel (ranks 1..7): the transposed token attention items
// (ia_tp7m_item.cuh, CfgTLayer): items (token, segment g < G), G = item_segments(N)
// (ia_tp7m_policy.h); the first kGrid items on CTA = item index, the rest claimed on
// kCntItemTicket; the token's selection records, Q8 records of its 16 + ta heads and the request's
// K8 records are polled for their tags; every item's result is a segment record in kPvIn, the last
// of the token's G arrivals on kCntPvIn writes its O image and adds one to kCntOImage word tok /
// kOprojGroupTokens; every CTA's failed claim arrives on the panel barrier (the last one writes the
// selection ACK). Panels in the ring slots (four in flight); the op scratch holds Q^T, P^T, the
// coefficients, the barriers and the plan. TMEM [0, 256). The phase ends with every item barrier
// invalidated and phase_drain (no copy in flight).
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item.cuh"

namespace m3ia {
namespace tp7m {

namespace item {
using C = attn::tp7m::CfgTLayer;
static_assert(C::kTmEnd <= kTmemCols && C::kScratchEnd <= kOpScratchBytes &&
                  kRingSlotBytes >= attn::tp7m::kPanelBytes && kRingSlots >= C::kPanelSlots &&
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
  return a;
}
static_assert(kCntPvInLines * kCounterLineWords == kNCap &&
                  pv_in_line(kCounterLineWords) == kCntPvIn + 1 &&
                  arena::kCounterLine == size_t(kCounterLineWords) * 4,
              "the kCntPvIn words of the tokens are consecutive: word tok of line kCntPvIn's base");
} // namespace item

template <class Ctx_> __device__ void phase_item(const Ctx_ &c) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  attn::tp7m::item_setup<C>(c.smem, c.tid);
  __syncthreads();
  attn::tp7m::item_cta<C>(a, c.smem, c.ring, c.tmem, c.cta, kGrid, c.tid);
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  if (c.tid == 0)
    for (int i = 0; i < attn::tp7m::kBCount; ++i)
      mbar_inval(smem_u32(c.smem + C::kBarOff) + 8u * uint32_t(i));
  phase_drain();
}

} // namespace tp7m
} // namespace m3ia
