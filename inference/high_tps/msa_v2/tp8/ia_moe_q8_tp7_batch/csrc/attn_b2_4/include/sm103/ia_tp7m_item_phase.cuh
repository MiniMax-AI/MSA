#pragma once
// ITEM phase of the layer kernel (ranks 1..7): the transposed token attention items in layer mode
// on the wide schedule (ia_tp7m_item_wide.cuh): items (token, segment g < G), G = item_segments(N)
// (ia_tp7m_policy.h); every item of every call of this instance is placed statically (N G <=
// kGrid: item k on the CTA at item_position_n k, inverse item_cta_n; static_assert below), so no
// item is claimed on kCntItemTicket: every CTA still makes its one claim (which fails) and its
// panel barrier arrival (the last one writes the selection ACK). The token's selection records,
// Q8 records of its 16 + ta heads and the request's K8 records are polled for their tags; every
// item's result is a segment record in kPvIn and a release arrival on the token's kCntPvIn word;
// the token's merger CTA (dedicated_merge, every N of this instance: tp7m_policy::merger_cta, CTA
// tok at G = 8 and G = 4) polls the word for its G arrivals and its whole CTA merges the segments
// (the O image, one arrival on kCntOImage word tok / kOprojGroupTokens). Panels in the ring slots
// (tile t in slot t, all gathered at once); the op scratch holds Q^T, the tile infos, the barriers
// and the plan (CfgTLayer's map) and above them P^T, the reductions and the merge chains (<
// wide::kEnd). TMEM [0, 384). The phase ends with every item barrier invalidated (after every
// thread passed its last operation on them, every tcgen05.commit target waited) and phase_drain
// (no copy in flight). A share of the OPROJ weights goes to L2 as the item phase starts
// (ia_tp7m_item_wide.cuh prefetch_wo_share), from the CTAs without an item that run no QKFIN task,
// the token mergers only when fewer than wide::kWoPfMinFree = 16 others exist, at G = 4 and G = 8
// alike, every N of the instance (B = 2 / 3: the mergers share nothing; B = 4: the 20 item-free
// mergers 0 .. 19 share): 9 pages per Wo tile, the kh = 0 units' ring pages 0 .. 3, the kh = 1
// units' ring prefill pages k0 .. k0 + 2 and the kh = 0 units' last ring refill round, pages 8, 9
// (at ta = 2, k0 = 9: page 8 only, 8 pages per tile). Item CTAs prefetch nothing. The item
// positions: tp7m_policy::item_position_n.
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_item.cuh"
#include "ia_tp7m_item_wide.cuh"
#include "ia_tp7m_oproj.cuh"
#include "ia_tp7m_qkfin.cuh"

namespace m3ia {
namespace tp7m {

namespace item {
using C = attn::tp7m::CfgTLayer;
static_assert(C::kScratchEnd <= kOpScratchBytes && kRingSlotBytes >= attn::tp7m::kPanelBytes &&
                  kRingSlots >= C::kPanelSlots &&
                  tp7m_policy::kOprojGroupTokens % kTokensPerRequest == 0,
              "the layer item fits the CTA's op scratch and ring");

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
  // the pool's 128-B swizzled tensor map (map 1, two boxes per block; a __grid_constant__
  // parameter) when the host encoded it for this call
  a.k_tmap =
      (am.k_tmap_valid & 2u) != 0u && am.k_pool_rows > 0 &&
              am.k_pool_rows <= int64_t(0x7fffffff) - kBlockRows
          ? static_cast<const void *>(&am.k_tmap[1]) // the 128-B swizzled map (two boxes per block)
          : nullptr;
  return a;
}
static_assert(kCntPvInLines * kCounterLineWords == kNCap &&
                  pv_in_line(kCounterLineWords) == kCntPvIn + 1 &&
                  arena::kCounterLine == size_t(kCounterLineWords) * 4,
              "the kCntPvIn words of the tokens are consecutive: word tok of line kCntPvIn's base");
} // namespace item

// QKFIN and ITEM without a CTA barrier between them: after their wait at the split PROJ -> ITEM
// boundary (named barrier 14, ia_tp7m_body.cuh attention_body) the producer warps and the issuer
// warp (warps 8..11, 128 threads) run the item setup (threads 0 .. 25 of them one item barrier
// each, thread 26 the deferred-merge flag, the 128 threads zero the Q^T buffer and fence it to the
// async proxy), named barrier kBarSetup among themselves, then start their item roles (producer:
// plan, gathers; issuer) and arrive on named barrier kBarJoin (all 384 threads) once their TMA K
// boxes are issued (ia_tp7m_item_wide.cuh join_arrive). The consumer warps ran their QKFIN tasks
// (no shared memory, no TMEM) right after their PROJ roles ended, then wait on kBarJoin and start
// their item roles (Q^T with the TMA gather, softmax, merge). The consumers' wait has no other wait
// in front of the 128 threads' arrivals than the producers' early selection plan (polls of rank0's
// records, which rank0 publishes independently of this call), the producers' barrier 14 and last
// PROJ pass (acc_full), and the producers' box issue (their producer barriers and, for warp 11, the
// item header: no consumer thread takes part in them); the producers' and the consumers' item waits
// are on selection / Q8 / K8 records (rank0's publication and QKFIN tasks, which wait only on PROJ
// lines).
constexpr int kBarSetup = 6, kBarJoin = 7;
static_assert(kBarJoin == attn::tp7m::wide::kBarJoinId,
              "the producers' kBarJoin arrivals in the wide item");
// The items of every call of this instance run on the wide schedule (ia_tp7m_item_wide.cuh: one
// statically placed item per CTA, every tile gathered at once, the tiles' softmax on the two
// warpgroups, one max-first merge of the tiles; its arithmetic: that file's header; the relation to
// the whole-range kernel: ia_tp7m_item.cuh header).
static_assert(attn::tp7m::wide::instance_ok(tp7m_policy::kNMin, tp7m_policy::kNMax) &&
                  attn::tp7m::wide::kEnd <= attn::unit::kCBarOff,
              "the wide item: one item per CTA, at most four tiles per item, for every N of the "
              "instance; its op "
              "scratch below the compact B stage barriers (kernel lifetime)");
// The producer warps 8..10 of a CTA with an item: its selection plan in registers
// (attn::tp7m::plan_regs), at the end of their PROJ role, before their wait at the split PROJ ->
// ITEM boundary, so that the item phase starts at its tile infos and gathers. The polls are
// unbounded, so the plan is decoded one poll round after the records arrive; no consumer warp
// waits for it before its QKFIN tasks and its last PROJ release (only the consumers' kBarJoin wait
// follows it, as their item roles need the plan anyway).
// Liveness: rank0 publishes the call's selection without waiting for anything of this call (its ACK
// wait is on the slot's earlier calls). Reads only (the selection records, the block table); every
// selection read precedes the CTA's panel-barrier arrival (program order and the barriers of the
// item phase).
template <class Ctx_> __device__ void item_plan_early(const Ctx_ &c, ItemPlanEarly &ep) {
  const int n = c.shape.n_tokens, G = c.shape.item_segments();
  const int k_item = tp7m_policy::item_position_n(c.cta, n);
  if (k_item >= n * G)
    return;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  const int unit = k_item / G;
  attn::tp7m::plan_regs(a, unit, unit / kTokensPerRequest, c.tid - kConsumerThreads, ep);
}

template <class Ctx_> __device__ void phase_qkfin_item(const Ctx_ &c, ItemPlanEarly &ep) {
  using C = item::C;
  const attn::tp7m::ItemArgs a = item::item_args(c);
  constexpr int kSetupThreads = kBlock - kConsumerThreads; // 128
  if (c.warp >= kConsumerWarps) {
    attn::tp7m::item_setup_wide(c.smem, c.tid - kConsumerThreads, kSetupThreads,
                                a.k_tmap != nullptr);
    named_sync(kBarSetup, kSetupThreads);
    // the producers' kBarJoin arrival follows their TMA K boxes (ia_tp7m_item_wide.cuh
    // join_arrive: producer_wide, item_wide_cta)
  } else {
    // the consumer warps ran their QKFIN tasks already, right after their PROJ roles
    // (ia_tp7m_body.cuh attention_body), while the producers met at named barrier 14, waited the
    // last PROJ pass and ran the setup above
    named_sync(kBarJoin, kBlock);
  }
  const uint8_t *wo = nullptr;
  int wo_np = 0;
  if (c.warp >= kConsumerWarps && c.shape.item_segments() >= 4) { // G = 4 and G = 8 (every call)
    // the item-time share of the OPROJ weights (the 9-page form at every N of the instance; see
    // the file header) goes to L2 from the CTAs without an item that run no QKFIN task
    // (the token mergers only when fewer than wide::kWoPfMinFree others exist), each its contiguous
    // share, as their item phase starts (weights only; ia_tp7m_item_wide.cuh producer_wide /
    // prefetch_wo_share)
    wo = c.ix->wo_unit_pages;
    wo_np = -1;
  }
  attn::tp7m::item_wide_cta(a, c.smem, c.ring, c.tmem, c.cta, c.tid, wo, wo_np,
                            unit_geom::kPageBytes, ep);
  // every thread passed its last operation on the item barriers: invalidate them before the op
  // scratch is repurposed
  __syncthreads();
  // the token's segment merge (every item placed statically, so the CTA's one item is done): the
  // whole CTA (merge_segments_cta, one 16-dim chunk per thread on warps 0 .. 7; one L2 round trip),
  // then the CTA barrier inside and thread 0's O-image arrival
  if (tp7m_policy::kDedicatedMergeAll || tp7m_policy::dedicated_merge(c.shape.n_tokens)) { // always
    // G = 8 / 4: CTA merger_cta(tok, N) merges token tok (the dedicated merger: G = 8 CTA tok after
    // its own item; G = 4 CTA tok, which has no OPROJ unit (B = 3: no item; B = 4: CTAs 0 .. 19 no
    // item, 20 .. 31 after their own items 127 .. 116); ia_tp7m_policy.h) once the token's G
    // segment arrivals are in: every thread that loads records (warps 0 .. 7) polls the word with
    // its own acquire loads (each arrival is a release on it, after its item's record stores), so
    // each thread's record loads follow its own acquire; the merge itself and its single O-image
    // arrival do not depend on which threads poll. Liveness: the arrivals come from the item CTAs
    // (and this CTA's own item, finished above, which arrived before this poll), which never wait
    // on a merger.
    const int n = c.shape.n_tokens;
    const int tok = tp7m_policy::merger_token(c.cta, n);
    if (tok >= 0) {
      const uint32_t target = counter_target(uint32_t(a.G), a.use);
      const uint32_t *word = a.seg_cnt + tok;
      // only the threads that read the token's records poll (warps 0 .. 7: merge_segments_cta's
      // loaders, each after its own acquire); warps 8 .. 11 read nothing of the items and go to the
      // merge's final barrier. An item-free merger (B = 3; B = 4 CTAs 0 .. 19) polls the same way
      // from the start of the phase.
      if (c.warp < kConsumerWarps)
        while (!counter_reached(ld_acquire_gpu(word), target))
          __nanosleep(20); // a 20 ns pause between two polls
      attn::tp7m::merge_segments_cta<C>(a, tok, c.tid, 0, kBlock); // one 16-dim chunk per thread
    }
  }
  // the item barriers' invalidation, one barrier per thread (every thread passed its last operation
  // on them: the CTA barrier above, and every commit to them was waited before it; thread 0 may
  // still be in the segment merge's O-image release, which does not hold the others back)
  if (c.tid < attn::tp7m::wide::kBarCount)
    mbar_inval(attn::tp7m::Smem<attn::tp7m::wide::C>{c.smem, nullptr}.bar(c.tid));
  phase_drain();
}

} // namespace tp7m
} // namespace m3ia
