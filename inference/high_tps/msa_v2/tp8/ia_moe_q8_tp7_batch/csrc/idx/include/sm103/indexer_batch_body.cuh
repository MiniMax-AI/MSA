#pragma once
// The rank-0 multi-request index kernel: one launch of kGrid CTAs x 384 threads (8 consumer warps,
// 4 producer warps), one CTA per SM. Work flags: kIndexWork computes the index of the launch's
// index layer (`index`: the next layer with lookahead), kOwnerWork collects the current layer's
// attention result (`owner`), kIndexChainIn marks a launch that depends on the preceding MoE.
//
// Entry: warp 0 reads the request table into the call's shape (lane l takes requests l and l + 32;
// traps on a table the plan cannot hold), then one thread: the private epoch, the slot's epoch and
// use-count words (receive), the publication ticket (compute), the TOPK requests without SCORE
// into the ready queue; then the launch of the dependents (every entry store precedes it), the
// register split (producers 72, consumers 216, every CTA alike).
// Consumers (compute): NORM items, the CTA's PROJ unit (CTAs below 17 S), QKFIN items, then TOPK
// units from the ready queue and SCORE units until every TOPK unit of the call is claimed; in a
// split call (lookahead index + owner) a CTA outside the k(B, context sum) late CTAs may leave
// earlier (may_leave), so that the MoE kernel, launched at the entry trigger, takes its SM.
// Producers: the PROJ unit's operand feed (behind the pass's stamp_x), then warps 1..3 the owner
// tasks (receive). No phase waits for a later phase, every CTA is resident, so the waits (stamps,
// tickets, the ready queue, records of other ranks) always resolve.
// Exit: a CTA barrier, the call's claim set reset by the last CTA (cta_exit), the panel barrier
// arrival (receive), then the grid wait of every thread (kIndexChainIn).
// Shared memory: the op scratch serves PROJ (B stages), then SCORE and TOPK in turn;
// their barriers are static, and a TOPK unit invalidates SCORE's staged Q image.
#include "indexer_batch_launch.h"
#include "indexer_batch_norm.cuh"
#include "indexer_batch_owner.cuh"
#include "indexer_batch_proj.cuh"
#include "indexer_batch_qkfin.cuh"
#include "indexer_batch_score.cuh"
#include "indexer_batch_topk.cuh"

namespace m3idxb {

namespace body {

namespace un = m3idxtc::attn::unit;
namespace ug = m3idxtc::unit_geom;
static_assert(m3idxtc::attn::kTcTmemCols >= score::kTmemCols,
              "one allocation serves PROJ and SCORE");

__shared__ __align__(8) uint64_t s_ring_bars[2 * m3idxtc::kRingSlots];
__shared__ __align__(8) un::Bars s_unit_bars;
__shared__ __align__(8) uint64_t s_score_bars[3];
__shared__ __align__(8) uint64_t s_topk_bar;
__shared__ uint32_t s_tmem;
__shared__ BatchShape s_shape;
__shared__ uint32_t s_epoch, s_slot_epoch, s_input_epoch, s_pub;

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Phase stamps of a CTA (%globaltimer ns) into row cta of the index layer's MegaArgs::trace
// [kGrid][m3ia::kTraceSlots], one thread. A diagnostic: the stack's host API passes nullptr (no
// stamps); a caller that sets the pointer gets one row per CTA. The segment copies keep the same
// slots, except idx_b9_16, whose kernel writes no phase stamps.
enum TraceSlot : int {
  kTrEntry = 0, // entry words done (after the CTA barrier)
  kTrNorm = 1,  // NORM table claimed out
  kTrProj = 2,  // the CTA's PROJ unit consumed (PROJ CTAs)
  kTrQkfin = 3, // QKFIN table claimed out
  kTrIndex = 4, // the TOPK / SCORE loop left
  kTrLate = 5,  // 1: the CTA is one of the k late CTAs (value, not a time)
  kTrExit = 6,  // the CTA's exit (after the closing barrier)
};
__device__ __forceinline__ void trace(const IndexerBatchLaunch &L, int cta, int slot) {
  if (L.index.trace != nullptr) {
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    L.index.trace[size_t(cta) * m3ia::kTraceSlots + slot] = t;
  }
}

template <class T> __device__ __forceinline__ T *at(uint8_t *priv, size_t off) {
  return reinterpret_cast<T *>(priv + off);
}

// The phase arguments of the call from the launch and the entry words.
struct Phases {
  norm::NormArgs na;
  proj::ProjParams pp;
  qkfin::QkfinArgs qa;
  score::ScoreArgs sa;
  topk::TopkArgs ta;
  owner::OwnerArgs oa;
};
__device__ __forceinline__ void phases_of(Phases &p, const IndexerBatchLaunch &L,
                                          const BatchShape &s) {
  uint8_t *pv = L.priv;
  const PrivLayout lay = priv_layout(L.batch);
  uint32_t *claims = at<uint32_t>(pv, claim_off(s.n_requests, 0));
  constexpr int kLineWords = int(priv::kLine / 4);
  const uint32_t epoch = s_epoch;
  const m3ia::MegaArgs &ix = L.index;
  // NORM
  p.na.x_idx = ix.x_idx;
  p.na.x = ix.x;
  p.na.residual = ix.residual;
  p.na.moe_ag = ix.moe_ag;
  p.na.input_gamma = ix.input_gamma;
  p.na.img_codes = pv + priv::kTokImgCodes;
  p.na.img_scales = pv + priv::kTokImgScales;
  p.na.ticket_x = at<uint32_t>(pv, priv::kHdrTicketXq);
  p.na.stamp_x = at<uint32_t>(pv, priv::kHdrStampX);
  p.na.claim = claims + priv::kClaimNorm * kLineWords;
  p.na.epoch = epoch;
  p.na.input_epoch = s_input_epoch;
  p.na.lookahead = ix.idx_lookahead;
  // PROJ
  p.pp.pages = L.proj_pages;
  p.pp.img_codes = p.na.img_codes;
  p.pp.img_scales = p.na.img_scales;
  p.pp.part = L.batch.proj_partial_scratch;
  p.pp.ticket = at<uint32_t>(pv, priv::kHdrTicketProj);
  p.pp.stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
  p.pp.epoch = epoch;
  p.pp.n_tokens = s.n_tokens;
  p.pp.splits = policy::kProjSplits;
  // QKFIN
  p.qa.part = p.pp.part;
  p.qa.stamp_tp = p.pp.stamp_tp;
  p.qa.splits = policy::kProjSplits;
  p.qa.claim = claims + priv::kClaimQkfin * kLineWords;
  p.qa.qk = at<__nv_bfloat16>(pv, priv::kQkRows);
  p.qa.q_gamma = ix.idx_q_gamma;
  p.qa.k_gamma = ix.idx_k_gamma;
  p.qa.compress_query = ix.idx_compress_query;
  p.qa.q_eps = ix.idx_q_eps;
  p.qa.k_eps = ix.idx_k_eps;
  p.qa.rope = ix.rope;
  p.qa.q_images = pv + priv::kQImage;
  p.qa.idx_tail = ix.idx_tail;
  p.qa.pool_ki = L.batch.pool_ki;
  p.qa.pool_ki_scales = L.batch.pool_ki_scales;
  p.qa.block_tables = L.batch.block_tables;
  p.qa.table_pitch = L.batch.table_pitch;
  p.qa.ticket_q = at<uint32_t>(pv, priv::kHdrTicketQ);
  p.qa.stamp_q = at<uint32_t>(pv, priv::kHdrStampQ);
  p.qa.stamp_k = at<uint32_t>(pv, priv::kHdrStampK);
  p.qa.epoch = epoch;
  // SCORE
  p.sa.q_images = p.qa.q_images;
  p.sa.pool_ki = L.batch.pool_ki;
  p.sa.pool_ki_scales = L.batch.pool_ki_scales;
  p.sa.block_tables = L.batch.block_tables;
  p.sa.table_pitch = L.batch.table_pitch;
  p.sa.keys = at<uint32_t>(pv, lay.keys);
  p.sa.group_max = at<uint32_t>(pv, lay.group_max);
  p.sa.sum_stride = lay.sum_stride;
  p.sa.coarse = at<uint32_t>(pv, priv::kCoarseHist);
  p.sa.fine = at<uint32_t>(pv, priv::kFineHist);
  p.sa.stamp_q = p.qa.stamp_q;
  p.sa.stamp_k = p.qa.stamp_k;
  p.sa.ticket_s = at<uint32_t>(pv, priv::kHdrTicketScore);
  p.sa.stamp_s = at<uint32_t>(pv, priv::kHdrStampS);
  p.sa.claim = claims + priv::kClaimScore * kLineWords;
  p.sa.epoch = epoch;
  p.sa.force_begin = ix.idx_force_begin;
  p.sa.force_end = ix.idx_force_end;
  // TOPK
  p.ta.keys = p.sa.keys;
  p.ta.coarse = p.sa.coarse;
  p.ta.fine = p.sa.fine;
  p.ta.group_max = p.sa.group_max;
  p.ta.sum_stride = lay.sum_stride;
  p.ta.ids = at<int32_t>(pv, priv::kIds);
  p.ta.lengths = at<int32_t>(pv, priv::kIdLengths);
  p.ta.ticket_tok = at<uint32_t>(pv, priv::kHdrTicketTok);
  p.ta.ready = at<uint32_t>(pv, priv::kHdrReady);
  p.ta.head = claims + priv::kClaimTopkHead * kLineWords;
  p.ta.tail = claims + priv::kClaimTopkTail * kLineWords;
  for (int r = 0; r < m3ia::kWorld; ++r)
    p.ta.sel[r] = L.sel[r];
  p.ta.acks = L.acks;
  p.ta.pub = s_pub;
  p.ta.force_begin = ix.idx_force_begin;
  p.ta.force_end = ix.idx_force_end;
  // owner role
  const m3ia::MegaArgs &ow = L.owner;
  for (int r = 0; r < m3ia::kWorld; ++r)
    p.oa.peers[r] = ow.result_peers[r];
  p.oa.ia_main = ow.peers[0];
  p.oa.moe_ag = ow.moe_ag;
  p.oa.x = ow.x;
  p.oa.residual = ow.residual;
  p.oa.residual_out = ow.attn_residual_out;
  p.oa.attn_out = ow.attn_out;
  p.oa.ticket_owner = at<uint32_t>(pv, priv::kHdrTicketOwner);
  p.oa.stamp_owner = at<uint32_t>(pv, priv::kHdrStampOwner);
  p.oa.claim = claims + priv::kClaimOwner * kLineWords;
  p.oa.slot_epoch = s_slot_epoch;
  p.oa.input_epoch = s_input_epoch;
  p.oa.epoch = epoch;
}

// Exit rule of a CTA with nothing to claim (split calls): a CTA outside the k late CTAs that holds
// no pending ready-queue ticket leaves once the owner work of the call is done and the TOPK units
// not yet claimed fit the late CTAs' window k x T_W(B) (SCORE is claimed out when this is asked);
// the late CTAs, and every CTA of the other call forms, stay until every TOPK unit is claimed. One
// thread decides, the consumers take the same answer.
__device__ __forceinline__ bool may_leave(const Phases &p, const BatchShape &s, int k_late,
                                          bool receive, int tid) {
  __shared__ int s_leave;
  if (tid == 0) {
    bool ok = !receive || m3idx::ld_acquire_gpu(p.oa.stamp_owner) == p.oa.epoch;
    if (ok) {
      const uint32_t head = imb_ld_relaxed(p.ta.head);
      const int64_t left = int64_t(s.topk_units) -
                           int64_t(head < uint32_t(s.topk_units) ? head : uint32_t(s.topk_units));
      ok = left * policy::kTopkFixedNs <= int64_t(k_late) * policy::moe_window_ns(s.n_requests);
    }
    s_leave = ok;
  }
  m3idx::consumer_sync();
  const bool leave = s_leave != 0;
  m3idx::consumer_sync();
  return leave;
}

// Consumers after their PROJ unit and the QKFIN table: TOPK units first, then SCORE units, until
// every TOPK unit of the call is claimed or the exit rule lets the CTA leave.
__device__ __forceinline__ bool index_tail(const Phases &p, const BatchShape &s,
                                           score::ScoreCta &sc, uint8_t *dyn, int cta, int free0,
                                           bool split, bool receive, int tid) {
  uint32_t topk_parity = 0u;
  bool score_static = false, score_empty = s.score_units == 0;
  const int score_wi = (cta + kGrid - free0) % kGrid; // CTAs without a PROJ unit come first
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  const bool late = cta >= kGrid - k_late;
  int ticket = -1; // thread 0: the CTA's pending ready-queue ticket
  bool has_ticket = false;
#pragma unroll 1
  for (;;) {
    const int u = topk::topk_claim(p.ta, s, ticket, has_ticket, tid);
    if (u >= 0) {
      topk::topk_unit_run(p.ta, s, u, dyn, m3idx::smem_u32(&s_topk_bar), topk_parity, tid);
      sc.cur_req = -1; // the unit wrote the op scratch
      continue;
    }
    if (!score_empty) {
      const int su = score::score_next(p.sa, s, score_wi, kGrid, score_static, tid);
      if (su < s.score_units) {
        score::score_unit(p.sa, s, sc, su, tid,
                          [&](int b) { topk::topk_enqueue_request(p.ta, s, b); });
        continue;
      }
      score_empty = true;
    }
    if (u == topk::kTopkAllClaimed)
      break;
    if (!late && !has_ticket && may_leave(p, s, k_late, receive, tid))
      break;
    __nanosleep(256);
  }
  return late;
}

template <bool kC>
__device__ __forceinline__ void run_producer_unit(const Phases &p, const BatchShape &s,
                                                  proj::ProjCta &c, uint8_t *dyn, int cta) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Producer prod = m3idxtc::make_producer(ring);
  un::UnitBState bs{0u};
  const uint32_t *stamp_x = p.na.stamp_x;
  const uint32_t epoch = p.na.epoch;
  const int B = s.n_requests;
  proj::proj_produce_unit<kC>(p.pp, prod, bs, c, cta, [&](int pass) {
    norm::norm_pass_ready(stamp_x, epoch, pass, B);
    un::operand_fence();
  });
}
template <bool kC>
__device__ __forceinline__ void run_consumer_unit(const Phases &p, proj::ProjCta &c, uint8_t *dyn,
                                                  int cta, int tid) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Consumer cons{ring, 0u};
  un::UnitCState cs{0u, 0u};
  uint32_t chunk = 0;
  proj::proj_consume_unit<kC>(p.pp, cons, cs, chunk, c, cta, tid);
}

// All 384 threads of a CTA.
__device__ __forceinline__ void run(const IndexerBatchLaunch &L, uint8_t *dyn) {
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool compute = (L.work & kIndexWork) != 0, receive = (L.work & kOwnerWork) != 0;
  proj::ProjCta c{};
  c.bstage_s = m3idxtc::smem_u32(dyn + un::kBStageOff);
  c.pbar_s = m3idxtc::smem_u32(dyn + ug::kPromoteBarOff);
  if (warp == 0)
    batch_shape_load_warp(s_shape, L.batch, kGrid, lane);
  if (tid == 0) {
    uint32_t *ep = at<uint32_t>(L.priv, priv::kHdrEpoch) + cta;
    s_epoch = imb_ld_relaxed(ep) + 1u;
    imb_st_relaxed(ep, s_epoch);
    s_slot_epoch =
        receive ? advance_slot_epochs(L.owner.peers[0], L.owner.moe_arena, s_shape.n_requests, cta)
                      .epoch
                : 0u;
    const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
    s_input_epoch = ag != nullptr ? m3ia::moe_input::epoch(ag, cta) : 0u;
    s_pub = compute ? m3ia::publication_of_ticket(atomicAdd(L.pub_ticket, 1u)) : 0u;
    if (compute && cta < proj_units(policy::kProjSplits))
      proj::proj_init_barriers(&s_unit_bars, c.pbar_s, c.bstage_s, s_shape.n_tokens);
    score::ScoreCta sc0{0u, 0u, m3idx::smem_u32(s_score_bars), 0u, 0u, -1};
    score::score_init_barriers(sc0);
    topk::topk_cta_init(&s_topk_bar);
    m3idxtc::mbar_fence_init();
    s_tmem = 0u;
  }
  m3idxtc::ring_init_barriers(s_ring_bars);
  __syncthreads();
  if (tid == 0)
    trace(L, cta, kTrEntry);
  const BatchShape &s = s_shape;
  Phases p;
  phases_of(p, L, s);
  if (tid == 0) {
    pdl_launch_dependents(); // every entry store of the CTA precedes it (behind the barrier)
    if (compute)
      topk::topk_enqueue_unscored(p.ta, s, cta);
  }
  const int free0 = compute ? proj_units(policy::kProjSplits) : 0;
  const bool has_unit = cta < free0;
  const bool compact = proj::proj_compact(s.n_tokens);
  c.bars = un::bar_addrs(&s_unit_bars);
  if (warp >= kConsumerWarps) {
    m3idxtc::setmaxnreg_producer();
    if (has_unit) {
      if (compact)
        run_producer_unit<true>(p, s, c, dyn, cta);
      else
        run_producer_unit<false>(p, s, c, dyn, cta);
    }
    const int pw = warp - kConsumerWarps;
    if (receive && pw >= 1)
      owner::owner_tasks_run(p.oa, s, cta, free0, pw, lane);
  } else {
    m3idxtc::setmaxnreg_consumer();
    if (compute) {
      if (warp == 0)
        m3idxtc::attn::tc_tmem_alloc(m3idxtc::smem_u32(&s_tmem));
      m3idx::consumer_sync();
      m3idxtc::attn::tc_fence_after();
      c.tmem = *reinterpret_cast<volatile uint32_t *>(&s_tmem);
      norm::norm_items(p.na, s, cta, tid);
      if (tid == 0)
        trace(L, cta, kTrNorm);
      if (has_unit) {
        if (compact)
          run_consumer_unit<true>(p, c, dyn, cta, tid);
        else
          run_consumer_unit<false>(p, c, dyn, cta, tid);
        // the unit's tensor-memory reads precede SCORE's writes to the same columns
        m3idxtc::attn::tc_fence_before();
        m3idx::consumer_sync();
        if (tid == 0) {
          trace(L, cta, kTrProj);
          // The unit's op-scratch mbarriers (the promotion barriers and, in a compact call, the
          // compact stage barriers) lie in bytes a later TOPK unit of this CTA overwrites with its
          // warp histograms: invalidated here, past every arrival and wait on them (the consumers'
          // arrivals and waits precede the barrier above; the producers' last wait precedes the
          // fill of the last B stage, which the consumers waited for).
          un::inval_promote_bars(c.pbar_s);
          if (compact)
            un::inval_compact_bars(c.bstage_s);
        }
      }
      qkfin::qkfin_items(p.qa, s, cta, free0, tid);
      if (tid == 0)
        trace(L, cta, kTrQkfin);
      m3idxtc::attn::tc_fence_after();
      score::ScoreCta sc{c.tmem, m3idx::smem_u32(dyn), m3idx::smem_u32(s_score_bars), 0u, 0u, -1};
      const bool late = index_tail(p, s, sc, dyn, cta, free0,
                                   compute && receive && L.index.idx_lookahead != 0, receive, tid);
      if (tid == 0) {
        trace(L, cta, kTrIndex);
        if (L.index.trace != nullptr)
          L.index.trace[size_t(cta) * m3ia::kTraceSlots + kTrLate] = late ? 1u : 0u;
      }
      m3idx::consumer_sync();
      if (warp == 0) {
        m3idxtc::attn::tc_fence_after();
        m3idxtc::attn::tc_tmem_dealloc(c.tmem);
      }
    }
  }
  __syncthreads();
  if (tid == 0) {
    cta_exit(at<uint32_t>(L.priv, claim_off(s.n_requests, 0)), priv::kLine / 4);
    if (receive)
      atomicAdd(L.owner.panel_barrier, 1u);
    trace(L, cta, kTrExit);
  }
  if ((L.work & kIndexChainIn) != 0)
    pdl_wait();
}

} // namespace body
} // namespace m3idxb
