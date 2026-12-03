#pragma once
// The rank-0 multi-request index kernel: one launch of kGrid CTAs x 384 threads (8 consumer warps,
// 4 producer warps), one CTA per SM. Work flags: kIndexWork computes the index of the launch's
// index layer (`index`: the next layer with lookahead), kOwnerWork receives the current layer
// (`owner`: its slot words and rank0's X rows; the attention ranks own the attention output,
// indexer_batch_owner.cuh), kIndexChainIn marks a launch that depends on the preceding MoE.
//
// Entry: independent words on independent warps (the request table's head on warp 0, the epochs,
// the slot words, the input epoch, the publication ticket, the barriers, the phase arguments), and
// the NORM issuer (consumer warp 7 lane 0) issuing its token's copies (norm_issue_first); a CTA
// barrier publishes them; then the launch of the dependents (every entry store precedes it), the
// register split (producers 72, consumers 216, every CTA alike). Producer warp 3 derives the
// shape's tail fields and enqueues the TOPK requests without SCORE during NORM (kShapeTailBar).
// Consumers (compute): NORM items, the CTA's PROJ unit (CTAs below 17 S), QKFIN items, then TOPK
// units from the ready queue and SCORE units until every TOPK unit of the call is claimed; in a
// split call (lookahead index + owner) a CTA outside the k(B, context sum) late CTAs may leave
// earlier (may_leave), so that the MoE kernel, launched at the entry trigger, takes its SM.
// Producers: the PROJ unit's operand feed (behind the pass's xq tickets at 8 in lookahead calls,
// its stamp_x in the others; norm_pass_ready), then warps 1..3 the owner tasks (receive) and,
// behind the three owner warps' named barrier (kOwnerDoneBar), the CTA's one panel barrier arrival
// (producer warp 1 lane 0). No phase waits for a later phase, every CTA is resident, so the waits
// (stamps, tickets, the ready queue, records of other ranks) always resolve.
// Exit: the CTA's exit arrival (cta_exit; the call's kGrid-th arrival resets the claim set) by
// producer warp 1 lane 0 once producer warps 1..3 (kOwnerDoneBar) and consumer thread 0 (kExitBar)
// made their last claim-set access; a CTA barrier; then the grid wait of every thread
// (kIndexChainIn).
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
__shared__ uint32_t s_epoch, s_input_epoch, s_pub;
// Named barrier of consumer warp 0 (bar.arrive, once per call, behind consumer thread 0's last
// access of the call's claim set: before the publication of a unit holding the call's last ticket,
// in the publication once thread 0's view of the queue shows every unit claimed, else behind the
// index loop; at once in a call without index work) and producer warp 1 (bar.sync, once per call,
// behind kOwnerDoneBar; then its lane 0 makes the CTA's exit arrival, cta_exit), 64 threads.
constexpr int kExitBar = 9;
// The CTA's exit arrival (cta_exit) is made by producer warp kExitProducerWarp, lane kExitLane;
// the B filler / PROJ gate reader of the unit is producer thread kGateReaderPtid (= that thread).
constexpr int kExitProducerWarp = 1;
constexpr int kExitLane = 0;
constexpr int kGateReaderPtid = 32;
__device__ __forceinline__ void exit_signal() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kExitBar), "n"(64) : "memory");
}
__device__ __forceinline__ void exit_wait() {
  asm volatile("bar.sync %0, %1;" ::"n"(kExitBar), "n"(64) : "memory");
}

// The shape's derived fields: computed by producer warp kShapeTailWarp after the entry, read by the
// consumers after NORM; named barrier kShapeTailBar (the warp arrives, the 256 consumers wait).
constexpr int kShapeTailWarp = kConsumerWarps + 3;
constexpr int kShapeTailBar = 4;
__device__ __forceinline__ void shape_tail_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kShapeTailBar), "n"(kConsumerThreads + 32) : "memory");
}
__device__ __forceinline__ void shape_tail_wait() {
  asm volatile("bar.sync %0, %1;" ::"n"(kShapeTailBar), "n"(kConsumerThreads + 32) : "memory");
}

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

template <class T> __device__ __forceinline__ T *at(uint8_t *priv, size_t off) {
  return reinterpret_cast<T *>(priv + off);
}

// The phase arguments of the call from the launch and the entry words. One copy per CTA in the
// op scratch above every phase's region (kPhasesOff), written at entry before the CTA barrier and
// read by every role from shared memory: per-thread copies of the ~1 KB of arguments would live in
// local memory (384 threads per SM, far beyond the L1 left by the shared memory carve-out).
struct Phases {
  norm::NormArgs na;
  proj::ProjParams pp;
  qkfin::QkfinArgs qa;
  score::ScoreArgs sa;
  topk::TopkArgs ta;
  owner::OwnerArgs oa;
};
constexpr uint32_t kPhasesOff = 88u * 1024u;
static_assert(kPhasesOff >= norm::kNormBarOff + 8u && kPhasesOff % 128u == 0 &&
                  kPhasesOff + sizeof(Phases) <= m3ia::kOpScratchBytes,
              "the arguments sit above the NORM barrier, inside the op scratch");
// The PROJ unit's op scratch barriers (promotion; the compact stages' bytes are never initialized
// in this segment: no call is compact) stay initialized for the rest of the call: SCORE's and
// TOPK's op scratch ends below them, so nothing overwrites them.
static_assert(score::kScratchEnd <= ug::kPromoteBarOff && topk::kScratchEnd <= ug::kPromoteBarOff &&
                  topk::kFineStageOff + topk::kFineCompactTokBytes <= ug::kPromoteBarOff &&
                  norm::kNormBufEnd <= ug::kPromoteBarOff &&
                  ug::kCBarOff + 96u <= norm::kNormBarOff,
              "SCORE / TOPK / NORM scratch end below the PROJ unit's barriers, which end below the "
              "NORM barrier");
static_assert(score::kLoad1BarOff >= norm::kNormBarOff + 8u &&
                  score::kLoad1BarOff + 8u <= kPhasesOff &&
                  score::kLoad1BarOff >= ug::kScratchEnd &&
                  score::kLoad1BarOff >= score::kScratchEnd &&
                  score::kLoad1BarOff >= topk::kFineStageOff + topk::kFineCompactTokBytes &&
                  score::kLoad1BarOff >= topk::kScratchEnd,
              "SCORE's second load barrier: above every phase's op scratch and the NORM barrier, "
              "below the arguments (initialized at entry, never overwritten)");
static_assert(score::kScoreCmdOff >= score::kLoad1BarOff + 8u &&
                  score::kScoreCmdOff + sizeof(score::ScoreCmd) <= kPhasesOff,
              "the SCORE issuer's command: above the second load barrier, below the arguments");
static_assert(ug::kScratchEnd <= norm::kNormBarOff && score::kScratchEnd <= norm::kNormBarOff &&
                  topk::kFineStageOff + topk::kFineCompactTokBytes <= norm::kNormBarOff &&
                  topk::kScratchEnd <= norm::kNormBarOff,
              "no phase's op scratch reaches the NORM barrier or the arguments");
__device__ __forceinline__ Phases &phases_at(uint8_t *dyn) {
  return *reinterpret_cast<Phases *>(dyn + kPhasesOff);
}

// The launch-only fields of part `part` (0 NORM, 1 PROJ, 2 QKFIN, 3 SCORE, 4 TOPK, 5 owner); one
// thread per part, at entry.
__device__ __forceinline__ void phases_part(Phases &p, const IndexerBatchLaunch &L, int part) {
  // Each part reads every launch word it needs into locals before its stores, with a compiler
  // barrier (an empty asm with a memory clobber) between the reads and the stores, so that the
  // part's loads are issued together: the launch words lie in several constant-cache lines, cold at
  // the kernel's start, and a store after each load would hold back the loads behind it, so the
  // misses would run one after another. Every call passes its part as a constant (run: warp 6 parts
  // 0 and 1, each producer warp its own part behind an opaque warp test), so the chain below folds
  // to the one part and no jump table on `part` is formed; ptxas may still place a few stores
  // between the last loads of a part.
  uint8_t *pv = L.priv;
  const m3ia::MegaArgs &ix = L.index;
  if (part == 0) { // NORM
    const __nv_bfloat16 *x_idx = ix.x_idx, *x = ix.x, *residual = ix.residual,
                        *input_gamma = ix.input_gamma;
    const uint8_t *moe_ag = ix.moe_ag;
    const int lookahead = ix.idx_lookahead;
    asm volatile("" ::: "memory");
    p.na.x_idx = x_idx;
    p.na.x = x;
    p.na.residual = residual;
    p.na.moe_ag = moe_ag;
    p.na.input_gamma = input_gamma;
    p.na.img_codes = pv + priv::kTokImgCodes;
    p.na.img_scales = pv + priv::kTokImgScales;
    p.na.ticket_x = at<uint32_t>(pv, priv::kHdrTicketXq);
    p.na.stamp_x = at<uint32_t>(pv, priv::kHdrStampX);
    p.na.lookahead = lookahead;
  } else if (part == 1) { // PROJ
    const uint8_t *pages = L.proj_pages;
    float *part_s = L.batch.proj_partial_scratch;
    asm volatile("" ::: "memory");
    p.pp.pages = pages;
    p.pp.img_codes = pv + priv::kTokImgCodes;
    p.pp.img_scales = pv + priv::kTokImgScales;
    p.pp.part = part_s;
    p.pp.ticket = at<uint32_t>(pv, priv::kHdrTicketProj);
    p.pp.stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
    p.pp.splits = policy::kProjSplits;
  } else if (part == 2) { // QKFIN
    float *part_s = L.batch.proj_partial_scratch;
    const auto q_gamma = ix.idx_q_gamma;
    const auto k_gamma = ix.idx_k_gamma;
    const auto compress_query = ix.idx_compress_query;
    const auto q_eps = ix.idx_q_eps;
    const auto k_eps = ix.idx_k_eps;
    const auto rope = ix.rope;
    const auto idx_tail = ix.idx_tail;
    const auto pool_ki = L.batch.pool_ki;
    const auto pool_ki_scales = L.batch.pool_ki_scales;
    const auto block_tables = L.batch.block_tables;
    const auto table_pitch = L.batch.table_pitch;
    asm volatile("" ::: "memory");
    p.qa.part = part_s;
    p.qa.stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
    p.qa.ticket_tp = at<uint32_t>(pv, priv::kHdrTicketProj);
    p.qa.splits = policy::kProjSplits;
    p.qa.qk = at<__nv_bfloat16>(pv, priv::kQkRows);
    p.qa.q_gamma = q_gamma;
    p.qa.k_gamma = k_gamma;
    p.qa.compress_query = compress_query;
    p.qa.q_eps = q_eps;
    p.qa.k_eps = k_eps;
    p.qa.rope = rope;
    p.qa.q_images = pv + priv::kQImage;
    p.qa.idx_tail = idx_tail;
    p.qa.pool_ki = pool_ki;
    p.qa.pool_ki_scales = pool_ki_scales;
    p.qa.block_tables = block_tables;
    p.qa.table_pitch = table_pitch;
    p.qa.ticket_q = at<uint32_t>(pv, priv::kHdrTicketQ);
    p.qa.stamp_q = at<uint32_t>(pv, priv::kHdrStampQ);
    p.qa.stamp_k = at<uint32_t>(pv, priv::kHdrStampK);
  } else if (part == 3) { // SCORE
    const auto pool_ki = L.batch.pool_ki;
    const auto pool_ki_scales = L.batch.pool_ki_scales;
    const auto block_tables = L.batch.block_tables;
    const auto table_pitch = L.batch.table_pitch;
    const int32_t max_context = L.batch.max_context;
    const int64_t key_capacity = L.batch.index_key_capacity;
    const int force_begin = ix.idx_force_begin, force_end = ix.idx_force_end;
    asm volatile("" ::: "memory");
    const PrivLayout lay = priv_layout(max_context, key_capacity);
    p.sa.q_images = pv + priv::kQImage;
    p.sa.pool_ki = pool_ki;
    p.sa.pool_ki_scales = pool_ki_scales;
    p.sa.block_tables = block_tables;
    p.sa.table_pitch = table_pitch;
    p.sa.keys = at<uint32_t>(pv, lay.keys);
    p.sa.group_max = at<uint32_t>(pv, lay.group_max);
    p.sa.sum_stride = lay.sum_stride;
    p.sa.coarse = at<uint32_t>(pv, priv::kCoarseHist);
    p.sa.fine = at<uint32_t>(pv, priv::kFineHist);
    p.sa.stamp_q = at<uint32_t>(pv, priv::kHdrStampQ);
    p.sa.ticket_q = at<uint32_t>(pv, priv::kHdrTicketQ);
    p.sa.stamp_k = at<uint32_t>(pv, priv::kHdrStampK);
    p.sa.ticket_s = at<uint32_t>(pv, priv::kHdrTicketScore);
    p.sa.stamp_s = at<uint32_t>(pv, priv::kHdrStampS);
    p.sa.force_begin = force_begin;
    p.sa.force_end = force_end;
  } else if (part == 4) { // TOPK
    const int32_t max_context = L.batch.max_context;
    const int64_t key_capacity = L.batch.index_key_capacity;
    uint8_t *sel[m3ia::kWorld];
#pragma unroll
    for (int r = 0; r < m3ia::kWorld; ++r)
      sel[r] = L.sel[r];
    const uint32_t *acks = L.acks;
    const int force_begin = ix.idx_force_begin, force_end = ix.idx_force_end;
    asm volatile("" ::: "memory");
    const PrivLayout lay = priv_layout(max_context, key_capacity);
    p.ta.keys = at<uint32_t>(pv, lay.keys);
    p.ta.coarse = at<uint32_t>(pv, priv::kCoarseHist);
    p.ta.fine = at<uint32_t>(pv, priv::kFineHist);
    p.ta.group_max = at<uint32_t>(pv, lay.group_max);
    p.ta.sum_stride = lay.sum_stride;
    p.ta.ids = at<int32_t>(pv, priv::kIds);
    p.ta.lengths = at<int32_t>(pv, priv::kIdLengths);
    p.ta.ticket_tok = at<uint32_t>(pv, priv::kHdrTicketTok);
    p.ta.ready = at<uint32_t>(pv, priv::kHdrReady);
#pragma unroll
    for (int r = 0; r < m3ia::kWorld; ++r)
      p.ta.sel[r] = sel[r];
    p.ta.acks = acks;
    p.ta.force_begin = force_begin;
    p.ta.force_end = force_end;
  } else if (part == 5) { // owner role
    const m3ia::MegaArgs &ow = L.owner;
    uint8_t *ia_main = ow.peers[0];
    const uint8_t *moe_ag = ow.moe_ag;
    const __nv_bfloat16 *x = ow.x, *residual = ow.residual;
    __nv_bfloat16 *residual_out = ow.attn_residual_out;
    asm volatile("" ::: "memory");
    p.oa.ia_main = ia_main;
    p.oa.moe_ag = moe_ag;
    p.oa.x = x;
    p.oa.residual = residual;
    p.oa.residual_out = residual_out;
    p.oa.ticket_owner = at<uint32_t>(pv, priv::kHdrTicketOwner);
    p.oa.stamp_owner = at<uint32_t>(pv, priv::kHdrStampOwner);
  }
}
// The fields that follow the entry words, each written by the entry thread that derives them.
__device__ __forceinline__ void phases_shape(Phases &p, uint8_t *priv, int n_tokens,
                                             int B) { // the claim set of the call's B, N
  uint32_t *claims = at<uint32_t>(priv, claim_off(B, 0));
  constexpr int kLineWords = int(priv::kLine / 4);
  p.na.claim = claims + priv::kClaimNorm * kLineWords;
  p.pp.n_tokens = n_tokens;
  p.qa.claim = claims + priv::kClaimQkfin * kLineWords;
  p.sa.claim = claims + priv::kClaimScore * kLineWords;
  p.ta.head = claims + priv::kClaimTopkHead * kLineWords;
  p.ta.tail = claims + priv::kClaimTopkTail * kLineWords;
  p.oa.claim = claims + priv::kClaimOwner * kLineWords;
}
__device__ __forceinline__ void phases_epoch(Phases &p, uint32_t epoch) {
  p.na.epoch = epoch;
  p.pp.epoch = epoch;
  p.qa.epoch = epoch;
  p.sa.epoch = epoch;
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

// Thread 0: n units of request b arrive on its SCORE ticket (one atom.add.release of n behind the
// units' closing barrier); the arrival that completes the request (after an acquire fence) enqueues
// the request's TOPK units, then stores stamp_s[b] = epoch and resets the ticket (relaxed stores).
__device__ __forceinline__ bool score_ticket_check(const Phases &p, const BatchShape &s, int b,
                                                   uint32_t n, uint32_t old, uint32_t *h = nullptr,
                                                   uint32_t *tl = nullptr) {
  const bool last = old + n == uint32_t(request_score_units(s.past[b], s.score_width));
  if (last) {
    // behind the acquire of every unit's arrival: the request's TOPK units into the ready queue
    // first (its entries behind the enqueue's release fence), then stamp_s (read by no one in the
    // call; = epoch at the call's end) and the ticket's reset (read by the next call)
    m3idx::fence_acquire_gpu();
    topk::topk_enqueue_request(p.ta, s, b, h, tl);
    m3idx::st_relaxed_gpu(p.sa.stamp_s + b, p.sa.epoch);
    m3idx::st_relaxed_gpu(p.sa.ticket_s + b, 0u);
  }
  return last;
}
__device__ __forceinline__ void score_ticket_arrive(const Phases &p, const BatchShape &s, int b,
                                                    uint32_t n) {
  score_ticket_check(p, s, b, n, m3idx::atom_add_release_gpu(p.sa.ticket_s + b, n));
}
// All 256 consumer threads: the n units su0 .. of a claimed SCORE chunk back to back; one ticket
// arrival per run of units of one request (every unit's stores precede the closing barrier of its
// run's last unit, score_unit); the chunk's last run (fin_b, fin_n) arrives in the caller's next
// claim step (behind the same barrier). kNarrow = false: a call of 128-key units only.
template <bool kNarrow>
__device__ __forceinline__ void score_chunk(const Phases &p, const BatchShape &s,
                                            score::ScoreCta &sc, score::ScoreRow &srow, int su0,
                                            int n, int tid, int &fin_b, uint32_t &fin_n) {
  int run_b = -1;
  uint32_t run_n = 0u;
  ScoreUnit cur = score_unit_decode(s, su0); // the next ones follow from it (score_unit)
#pragma unroll 1
  for (int k = 0; k < n; ++k) {
    const int su = su0 + k;
    ScoreUnit nxt;
    score::score_unit<kNarrow>(p.sa, s, sc, srow, su, cur, tid, k + 1 < n ? su + 1 : -1, nxt);
    const int b = cur.request;
    cur = nxt;
    if (b != run_b) {
      if (run_b >= 0 && tid == 0)
        score_ticket_arrive(p, s, run_b, run_n);
      run_b = b;
      run_n = 0u;
    }
    ++run_n;
  }
  fin_b = run_b;
  fin_n = run_n;
}
// A chunk of a call with narrow units (s.score_width < 128: short histories; 128-key units of its
// long requests and 64- / 32-key units of the others) out of line, so that the index loop holds
// the 128-key unit's code alone. The CTA's state by value, returned with the chunk's last run; the
// token row computed afresh.
struct ScoreChunkOut {
  score::ScoreCta c;
  int fin_b;
  uint32_t fin_n;
};
// All 256 consumer threads: a chunk of n >= 2 units of a call of 128-key units (s.score_width ==
// 128) as pipelined runs (score::score_run_128): consecutive units of one request, a new run at a
// request change and at the unit holding the block this step completes (its copy waits for
// stamp_k[b], score_run_128's first_holds). A request's ticket arrival (thread 0) once its units of
// the chunk are done, behind the closing consumer barrier of its last run (score_ticket_arrive);
// the chunk's last request's arrival is the caller's next claim step (fin_b, fin_n), as
// score_chunk's. Out of line (the CTA's state by value, returned; the token row computed afresh),
// so that the index loop keeps the single-unit code of score_chunk inline: a chunk of one unit
// (every chunk of a short call, the guided claims' last units) runs score_chunk.
__device__ __forceinline__ ScoreChunkOut score_chunk_pipe_body(const Phases &p, const BatchShape &s,
                                                               score::ScoreCta sc, int su0, int n,
                                                               int tid) {
  score::ScoreRow srow{};
  sc.row_b = -1;
  int run_b = -1;
  uint32_t run_n = 0u;
  ScoreUnit cur = score_unit_decode(s, su0);
  int j = 0;
#pragma unroll 1
  while (j < n) {
    const int b = cur.request, past = s.past[b];
    const int keys = request_score_keys(past);
    const bool completes = lnum_pool_completes_block(past, kTokensPerRequest);
    const int hold = score::kRowsPerBlock * (past / kBlockTokens);
    const auto holds = [&](int kb) {
      return completes && kb <= hold && hold < imin(kb + score::kTileKeys, keys);
    };
    // the run: units j .. j + L - 1 of request b (key rows cur.key_begin + 128 i), ending at the
    // chunk's end, the request's last unit or before the unit holding the completed block
    int L = 1;
#pragma unroll 1
    while (j + L < n) {
      const int kb = cur.key_begin + score::kTileKeys * L;
      if (kb >= keys || holds(kb))
        break;
      ++L;
    }
    if (b != run_b) {
      if (run_b >= 0 && tid == 0)
        score_ticket_arrive(p, s, run_b, run_n);
      run_b = b;
      run_n = 0u;
    }
    score::score_run_128(p.sa, s, sc, srow, b, cur.key_begin, L, holds(cur.key_begin), tid);
    run_n += uint32_t(L);
    j += L;
    if (j < n) {
      const int kb = cur.key_begin + score::kTileKeys * L;
      cur = kb < keys ? ScoreUnit{b, kb, imin(kb + score::kTileKeys, keys), kb / score::kTileKeys}
                      : score_unit_decode(s, su0 + j);
    }
  }
  sc.pre_u = -1;
  ScoreChunkOut o;
  o.c = sc;
  o.fin_b = run_b;
  o.fin_n = run_n;
  return o;
}
__device__ __noinline__ ScoreChunkOut score_chunk_pipe(const Phases &p, const BatchShape &s,
                                                       score::ScoreCta c, int su0, int n, int tid) {
  return score_chunk_pipe_body(p, s, c, su0, n, tid);
}
__device__ __noinline__ ScoreChunkOut score_chunk_narrow(const Phases &p, const BatchShape &s,
                                                         score::ScoreCta c, int su0, int n,
                                                         int tid) {
  score::ScoreRow row{};
  c.row_b = -1;
  ScoreChunkOut o;
  score_chunk<true>(p, s, c, row, su0, n, tid, o.fin_b, o.fin_n);
  o.c = c;
  return o;
}
} // namespace body
// The out-of-line copies of the paths of run<true> (every call that is not split), in a namespace
// whose mangled names sort after every other function's: the toolchain lays out the out-of-line
// functions in mangled-name order, so these copies sit at the end of the kernel's text, behind the
// code a split call runs. This layout, the padding behind the kernel body (indexer_batch_entry.cu)
// and namespace zzcold depend on the CUDA 13.4 toolchain: renaming a __noinline__ function or one
// of these namespaces, adding code ahead of them, or another compiler moves code addresses and
// needs a performance re-check.
namespace ztraced {
__device__ __noinline__ body::ScoreChunkOut score_chunk_pipe(const body::Phases &p,
                                                             const BatchShape &s, score::ScoreCta c,
                                                             int su0, int n, int tid) {
  return body::score_chunk_pipe_body(p, s, c, su0, n, tid);
}
__device__ __noinline__ body::ScoreChunkOut score_chunk_narrow(const body::Phases &p,
                                                               const BatchShape &s,
                                                               score::ScoreCta c, int su0, int n,
                                                               int tid) {
  score::ScoreRow row{};
  c.row_b = -1;
  body::ScoreChunkOut o;
  body::score_chunk<true>(p, s, c, row, su0, n, tid, o.fin_b, o.fin_n);
  o.c = c;
  return o;
}
} // namespace ztraced
namespace body {
// Consumers after their PROJ unit and the QKFIN table: TOPK units first, then SCORE units, until
// every TOPK unit of the call is claimed or the exit rule lets the CTA leave (the SCORE unit's
// ticket arrival right after the unit).
template <bool kFromLaunch>
__device__ __forceinline__ void index_tail(const Phases &p, const BatchShape &s,
                                           score::ScoreCta &sc, uint8_t *dyn, int cta, int free0,
                                           bool split, bool receive, int tid, bool &signalled) {
  uint32_t topk_parity = 0u;
  score::ScoreRow srow{}; // the thread's token row of the current SCORE request (sc.row_b)
  bool score_static = false, score_empty = s.score_units == 0;
  const int score_wi = (cta + kGrid - free0) % kGrid; // CTAs without a PROJ unit come first
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  // the k late CTAs are the SCORE workers kGrid - k .. kGrid - 1, the last in the static chunk
  // order (score_claim_chunk): when the call has fewer SCORE units than workers they are the CTAs
  // without a static SCORE chunk, idle while the first requests' SCORE runs, so they stay and take
  // the first TOPK units as the requests complete, while the busy workers leave after their work
  // under the same exit rule (the late CTAs' count k is policy::late_ctas)
  const bool late = score_wi >= kGrid - k_late;
  int ticket = -1; // thread 0: the CTA's pending ready-queue ticket
  bool has_ticket = false;
  bool last_ticket = false; // the CTA's unit holds the call's last ticket
  uint32_t last_claim = 0u; // thread 0: the SCORE claim word after this CTA's last claim
  int fin_b = -1;           // the last SCORE run's request: its ticket arrival is due (fin_n units)
  uint32_t fin_n = 0u;
  // a CTA with a static SCORE chunk runs it before its first claim step (the chunk needs no round
  // trip; the queue's words are read in the claim step behind it)
  bool static_first = !score_empty && score::score_has_static_chunk(s, score_wi);
  const bool sfirst = policy::score_first(s.unit_prefix[1], s.score_units) ||
                      policy::score_first_long(s.context_sum);
#pragma unroll 1
  for (;;) {
    // SCORE first (policy::score_first): while SCORE units are left a CTA runs SCORE chunks back to
    // back and takes no TOPK claim step - thread 0 makes the last run's ticket arrival (fin_b; an
    // arrival that completes its request enqueues the request's TOPK units) and takes a fresh view
    // of the SCORE claim word for the next chunk's size. Otherwise, and once SCORE is claimed out,
    // the TOPK claim step (thread 0: the pending arrival and that view in flight with the queue's
    // words).
    int u = topk::kTopkNoneReady;
    if (!static_first && (score_empty || !sfirst)) {
      u = topk::topk_claim(
          p.ta, s, ticket, has_ticket, last_ticket, tid,
          [&]() -> uint32_t {
            // a fresh view of the SCORE claim word for the next chunk's size (in flight with the
            // queue's words; a CTA's own last claim can be a whole chunk of claims old)
            if (!score_empty)
              last_claim = m3idx::ld_relaxed_gpu(p.sa.claim);
            return fin_b >= 0 ? m3idx::atom_add_release_gpu(p.sa.ticket_s + fin_b, fin_n) : 0u;
          },
          [&](uint32_t old, uint32_t &h, uint32_t &tl) {
            if (fin_b >= 0)
              score_ticket_check(p, s, fin_b, fin_n, old, &h, &tl);
          });
    } else if (!static_first && tid == 0) {
      last_claim = m3idx::ld_relaxed_gpu(p.sa.claim);
      if (fin_b >= 0)
        score_ticket_arrive(p, s, fin_b, fin_n);
    }
    static_first = false;
    fin_b = -1;
    if (u >= 0) {
      // the exit signal (kExitBar, consumer warp 0) as soon as thread 0 has made its last access
      // of the claim set, so that producer warp 1's exit arrival (cta_exit) runs during the
      // unit's publication: pre_pub, before the publication, when the CTA holds the call's last
      // ticket (the loop ends behind this unit; the publication then reports every unit claimed
      // without reading the queue's words); on_all, in the publication, once thread 0's view of
      // the queue (head and tail, loaded at the publication's start and consumed here) shows
      // every unit claimed and every request enqueued (the same view sets all_claimed: the loop
      // ends behind this unit)
      const bool all_claimed = topk::topk_unit_run(
          p.ta, s, u, dyn, m3idx::smem_u32(&s_topk_bar), topk_parity, tid,
          [&]() -> bool {
            if (!last_ticket)
              return false;
            exit_signal();
            signalled = true;
            return true;
          },
          [&]() {
            exit_signal();
            signalled = true;
          });
      sc.cur_req = -1; // the unit wrote the op scratch
      sc.pre_u = -1;
      // the unit held the call's last ticket: every TOPK unit is claimed (the claim step's
      // kTopkAllClaimed, known without its round trip); SCORE is empty (every request's TOPK
      // units were enqueued behind its SCORE) and no SCORE arrival is pending (fin_b = -1).
      // all_claimed: the same, from the queue's head and tail read during the unit's
      // publication (head >= units: every ticket taken; tail >= units: every request enqueued,
      // so every SCORE unit is done)
      if (last_ticket || all_claimed)
        break;
      continue;
    }
    if (!score_empty) {
      int n = 1;
      const int su0 = score::score_claim_chunk(p.sa, s, score_wi, score_static, last_claim, n, tid);
      if (su0 < s.score_units) {
        if (s.score_width != 128) {
          // a call with narrow units (short histories): its chunks out of line, with their own
          // token row (this call's units never read the thread's srow)
          const ScoreChunkOut o = kFromLaunch ? ztraced::score_chunk_narrow(p, s, sc, su0, n, tid)
                                              : score_chunk_narrow(p, s, sc, su0, n, tid);
          sc = o.c;
          sc.row_b = -1;
          fin_b = o.fin_b;
          fin_n = o.fin_n;
          continue;
        }
        if (n > 1) {
          // a chunk of several 128-key units: pipelined runs, out of line (its own token row)
          const ScoreChunkOut o = kFromLaunch ? ztraced::score_chunk_pipe(p, s, sc, su0, n, tid)
                                              : score_chunk_pipe(p, s, sc, su0, n, tid);
          sc = o.c;
          sc.row_b = -1;
          fin_b = o.fin_b;
          fin_n = o.fin_n;
          continue;
        }
        score_chunk<false>(p, s, sc, srow, su0, n, tid, fin_b, fin_n);
        continue;
      }
      score_empty = true;
      if (sfirst)
        continue; // SCORE claimed out: the TOPK claim step, then the exit rule
    }
    if (u == topk::kTopkAllClaimed)
      break;
    if (!late && !has_ticket && may_leave(p, s, k_late, receive, tid))
      break;
    __nanosleep(64);
  }
}

// Producer warps: unit cta's passes; the ring pages of pass 0 entered the ring right after the
// entry's CTA barrier (proj_prefetch_first; in a CTA with a NORM token pages 0, 1 once the token's
// row has landed, kNormLandBar, and pages 2, 3 after its xq arrival, kNormRowBar). The gate of a
// lookahead call reads the xq tickets (norm_pass_ready; the call's last gate reader publishes
// stamp_x and resets them, norm_gates_done).
// Producer warp 0 of a CTA without a PROJ unit (compute calls; the warp is idle there), once the
// shape-tail warp has stored the shape's derived fields (named barrier kPrefetchBar,
// 32 x score_hint_warps_of threads: the shape-tail warp arrives, the hinting warps wait; the
// consumers take no part and go on to QKFIN at once), and the shape-tail warp itself right after
// its arrival, each for its worker slot: 2 slots per CTA, 4 at long histories
// (policy::score_hint_warps: also the owner warps, producer warps 1, 2, ahead of their owner
// tasks), so fewer dependent block-table loads per lane: this call's SCORE key pages into L2
// (cp.async.bulk.prefetch.L2 hints of this call's own operands; the PROJ / QKFIN window follows, in
// which HBM is idle, and SCORE's units then find their pages in L2). Page g of the call (the scored
// requests in slot order, their pages in order) on thread wi * 32 + lane + k * 32 workers
// (workers = 2 x the CTAs without a PROJ unit): one load of its block-table entry (plan data), then
// two L2 prefetches. A prefetch moves no data into the CTA and orders nothing: SCORE still reads
// the pages behind its stamp_q / stamp_k acquires, and the completed block QKFIN writes later lands
// in L2 like every store.
constexpr int kPrefetchWarp = kConsumerWarps;
constexpr int kPrefetchBar = 5;
// Named barrier of the three owner warps (producer warps 1..3) at the end of their owner tasks
// (receive calls): the CTA's panel-barrier arrival follows it.
constexpr int kOwnerDoneBar = 7;
constexpr int kOwnerWarps = kBlock / 32 - kConsumerWarps - 1;
static_assert(norm::kOwnerNormBar != kOwnerDoneBar && norm::kOwnerNormBar != kExitBar &&
                  norm::kOwnerNormBar != kShapeTailBar && norm::kOwnerNormBar != kPrefetchBar &&
                  norm::kOwnerNormBar != un::kDeferBar &&
                  norm::kOwnerNormBar != norm::kNormRowBar && norm::kOwnerNormBar > 2 &&
                  norm::kOwnerNormBar < 16,
              "the owner warps' NORM barrier: an id of its own");
static_assert(kOwnerDoneBar != kShapeTailBar && kOwnerDoneBar != kPrefetchBar &&
                  kOwnerDoneBar != un::kDeferBar && kOwnerDoneBar != norm::kNormRowBar &&
                  kOwnerDoneBar > 2 && kOwnerDoneBar < 16 && kOwnerWarps == 3 &&
                  kOwnerWarps == owner::kOwnerWarps && kExitBar != kOwnerDoneBar &&
                  kExitBar != kShapeTailBar && kExitBar != kPrefetchBar &&
                  kExitBar != un::kDeferBar && kExitBar != norm::kNormRowBar && kExitBar > 2 &&
                  kExitBar < 16,
              "the owner warps' barrier: an id of its own, producer warps 1..3 (every owner warp)");
static_assert(
    un::kDeferBar != kShapeTailBar && un::kDeferBar != kPrefetchBar &&
        un::kDeferBar != norm::kNormRowBar && norm::kNormRowBar != kShapeTailBar &&
        norm::kNormRowBar != kPrefetchBar && un::kDeferBar > 2 && un::kDeferBar < 16,
    "the named barriers: 0 CTA, 1 consumers, 2 producers, 3 NORM row, 4 shape tail, 5 key "
    "hints, 6 produce_pass's deferred-page barrier (the PROJ CTAs with a lookahead NORM "
    "token: their pages 2, 3 behind the gate's B stages)");
// kPrefetchBar: the shape-tail warp arrives once the shape's derived fields are stored (a CTA
// without a PROJ unit, compute calls), the other hinting producer warps wait before their SCORE
// hints; threads = 32 x score_hint_warps_of(s) on every side (the same head fields)
__device__ __forceinline__ void prefetch_bar_arrive(int threads) {
  asm volatile("bar.arrive %0, %1;" ::"n"(kPrefetchBar), "r"(threads) : "memory");
}
__device__ __forceinline__ void prefetch_bar_wait(int threads) {
  asm volatile("bar.sync %0, %1;" ::"n"(kPrefetchBar), "r"(threads) : "memory");
}
// The SCORE key hints' warps per CTA without a PROJ unit (policy::score_hint_warps of the call's
// context sum), from the shape's head fields (stored before the entry barrier), so that every
// producer warp knows before kPrefetchBar whether it takes part (the barrier's count is 32 x it)
__device__ __forceinline__ int score_hint_warps_of(const BatchShape &s) {
  int64_t cs = 0;
#pragma unroll 1
  for (int b = 0; b < s.n_requests; ++b)
    cs += int64_t(s.past[b]) + kTokensPerRequest;
  return policy::score_hint_warps(cs);
}
__device__ __noinline__ void score_key_prefetch(const Phases &p, const BatchShape &s, int wi,
                                                int workers, int lane) {
  // items in the order the SCORE loop runs the units: item g < base is unit w k0 + j (j = g / W,
  // w = g mod W: the j-th unit of every static chunk before any (j + 1)-th; base, k0 and the W
  // static chunks as score_claim_chunk computes them), item g >= base the claimed unit g
  const int units = s.score_units;
  const int k0 = imax(1, imin(policy::kScoreChunk, units / kGrid));
  const int base = imin(kGrid * k0, units);
  const int W = (base + k0 - 1) / k0;
#pragma unroll 1
  for (int g = wi * 32 + lane; g < units; g += workers * 32) {
    int u = g;
    if (g < base) {
      const int jj = g / W, w = g - jj * W;
      u = w * k0 + jj;
      if (u >= base)
        continue;
    }
    const ScoreUnit su = score_unit_decode(s, u);
    const int slot =
        __ldcg(p.sa.block_tables + size_t(s.rid[su.request]) * p.sa.table_pitch + su.page);
    m3idx::prefetch_l2_bulk(p.sa.pool_ki + size_t(slot) * score::kTileKeys * 64,
                            score::kTileKeys * 64);
    m3idx::prefetch_l2_bulk(p.sa.pool_ki_scales + size_t(slot) * score::kTileKeys * 8,
                            score::kTileKeys * 8);
  }
}

// The same warp after the key hints: the rows SCORE's atomics update - each counted token's coarse
// and fine histogram rows (red.add per key) and, for requests with a streaming token, the group
// maximum rows (red.max) - into L2 (every call starts with them evicted; a unit's closing release
// waits for its reductions, which would each miss to HBM). Hints only: the rows are still written
// and read by their own protocols (SCORE's reductions, TOPK's reads behind the queue, the clears).
__device__ __forceinline__ void score_row_prefetch(const Phases &p, const BatchShape &s, int wi,
                                                   int workers, int lane) {
#pragma unroll 1
  for (int t = wi * 32 + lane; t < s.n_tokens; t += workers * 32) {
    const int b = t / kTokensPerRequest, past = s.past[b];
    if (score_writes_hist(past, t - kTokensPerRequest * b)) {
      m3idx::prefetch_l2_bulk(p.sa.coarse + size_t(t) * kCoarseBins, kCoarseBins * 4u);
      m3idx::prefetch_l2_bulk(p.sa.fine + size_t(t) * kFineCompactBins, kFineCompactBins * 4u);
    }
    if (score_writes_group_max(past))
      m3idx::prefetch_l2_bulk(p.sa.group_max + size_t(t) * size_t(p.sa.sum_stride),
                              uint32_t(m3batch::group_stride(past)) * 4u);
  }
}

template <bool kC, bool kFromLaunch = false>
__device__ __forceinline__ void
run_producer_unit(const Phases &p, const BatchShape &s, proj::ProjCta &c, m3idxtc::Producer &prod,
                  int cta, bool first_issued, int pre = m3idxtc::kRingSlots, bool defer = false) {
  un::UnitBState bs{0u};
  const uint32_t *stamp_x = p.na.stamp_x, *ticket_x = p.na.ticket_x;
  const uint32_t epoch = p.na.epoch;
  const int B = s.n_requests;
  const bool tickets = p.na.lookahead != 0;
  proj::proj_produce_unit<kC>(
      p.pp, prod, bs, c, cta, first_issued,
      [&](int pass) {
        // the B filler's warp (every lane: produce_pass calls the gate on the whole warp): the gate
        // ends with its polling lanes' fence.acquire.gpu and a __syncwarp (norm_pass_ready); the
        // image was stored through the generic proxy, the B stages are bulk copies of the B filler
        // (lane 0, one of the polling lanes): its fence.proxy.async.global
        static_assert(kGateReaderPtid % 32 == 0 && norm::kGatePollLanes >= 1,
                      "the B filler is lane 0 of its warp, a polling lane of the gate");
        // both copies of the body run the warp gate (norm_pass_ready); the out-of-line copy
        // (kFromLaunch) then re-reads the words with the B filler alone (norm_pass_ready_one: they
        // hold their targets - nothing resets them before this unit's own norm_gates_done arrival -
        // so its first round ends the poll; its second round, already in flight, is discarded),
        // then its acquire fence and the warp's __syncwarp. The re-read changes no value; it steers
        // ptxas's register allocation of the module, which the inline copy's code depends on with
        // the CUDA 13.4 toolchain: removing it, or changing the code around it, needs a
        // performance re-check of this segment.
        norm::norm_pass_ready(stamp_x, ticket_x, epoch, pass, B, tickets, prod.ptid & 31);
        if constexpr (kFromLaunch) {
          if (prod.ptid == kGateReaderPtid)
            norm::norm_pass_ready_one(stamp_x, ticket_x, epoch, pass, B, tickets);
          __syncwarp();
        }
        if (prod.ptid == kGateReaderPtid)
          asm volatile("fence.proxy.async.global;" ::: "memory");
      },
      pre, defer);
  // the B filler (its warp runs the gate, the B filler alone issues the B stages and arrives
  // here), every gate of its unit (one per pass) passed and every B stage issued: one arrival of
  // its `passes` gates; the call's last gate reader
  // publishes stamp_x and resets the xq tickets (norm_gates_done; lookahead calls). Every PROJ
  // unit (worker cta < proj_units, one unit per worker) runs every pass, so the arrival completing
  // proj_units x passes follows every gate of the call.
  static_assert(proj_units(policy::kProjSplits) <= kGrid, "one PROJ unit per worker");
  // the gate reader that may reset the xq tickets (ptid 32) is producer warp 1 lane 0, the thread
  // that later makes the CTA's exit arrival (cta_exit, a release RMW; run): its reset stores
  // precede that release in program order, so they happen before the call's claim-set reset
  static_assert(kGateReaderPtid == 32 * kExitProducerWarp + kExitLane,
                "the xq tickets' resetting gate reader is the CTA's exit-arrival thread");
  if (tickets && prod.ptid == kGateReaderPtid) {
    const int passes = proj_call_passes(s.n_tokens);
    norm::norm_gates_done(p.na, B, uint32_t(passes),
                          uint32_t(proj_units(policy::kProjSplits) * passes));
  }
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

// The compact unit (N <= 64 tokens, never a call of this segment's B 9..16) out of line, so that
// its code stays outside the kernel body's hot path.
__device__ __noinline__ void run_producer_unit_compact(const Phases &p, const BatchShape &s,
                                                       proj::ProjCta &c, m3idxtc::Producer &prod,
                                                       int cta, bool first_issued) {
  run_producer_unit<true>(p, s, c, prod, cta, first_issued);
}
__device__ __noinline__ void run_consumer_unit_compact(const Phases &p, proj::ProjCta &c,
                                                       uint8_t *dyn, int cta, int tid) {
  run_consumer_unit<true>(p, c, dyn, cta, tid);
}

// The same entry on all 32 lanes of one warp (receive calls), in one round trip: B (the request
// table), the CTA's attention epoch word and the use counts (arena::epoch_b_off(b), word cta) of
// the segment's request counts b = ThisRange::kBMin .. kBMax (lane l: b = kBMin + l, the lanes past
// the range re-load the last count), loaded together; then lane 0 takes the use count of the call's
// B (a shuffle) and stores the four words (the attention epoch + 1, that use count + 1 into the IA
// and the MoE arena, the MoE epoch = the new attention epoch). The words of the other b are read
// and ignored (the CTA's own slot words; only this lane writes them in a call). Only the segment's
// counts are loaded: a call with B outside them traps at entry (the segment-range trap of
// batch_shape_head_warp, consumer warp 0) and stores nothing here. Lane 0 returns the slot epoch.
__device__ __forceinline__ uint32_t advance_slot_epochs_warp(uint8_t *ia_main, uint8_t *moe_arena,
                                                             const int32_t *table, int cta,
                                                             int lane) {
  constexpr int kB0 = m3batch::seg::ThisRange::kBMin, kB1 = m3batch::seg::ThisRange::kBMax;
  static_assert(kB0 >= 1 && kB1 >= kB0 && kB1 - kB0 < 32 && kB1 <= kMaxB,
                "one candidate use count per lane, the segment's request counts");
  uint32_t *epoch_attn = reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::kEpochAttn) + cta;
  const int bl = kB0 + imin(lane, kB1 - kB0);
  const uint32_t *up =
      reinterpret_cast<const uint32_t *>(ia_main + m3ia::arena::epoch_b_off(bl)) + cta;
  int B;
  uint32_t e, uc;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%3];\n\t"
               "ld.relaxed.gpu.global.u32 %1, [%4];\n\t"
               "ld.relaxed.gpu.global.u32 %2, [%5];"
               : "=r"(B), "=r"(e), "=r"(uc)
               : "l"(table + m3batch::kWordNRequests), "l"(epoch_attn), "l"(up)
               : "memory");
  if (B < kB0 || B > kB1)
    return 0u;
  uint32_t u = __shfl_sync(0xffffffffu, uc, B - kB0);
  if (lane != 0)
    return 0u;
  uint32_t *use_b_ia = reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::epoch_b_off(B)) + cta;
  uint32_t *use_b_moe =
      reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::epoch_b_off(B)) + cta;
  uint32_t *epoch_moe = reinterpret_cast<uint32_t *>(moe_arena + m3moe::arena::kEpochMoe) + cta;
  e += 1u;
  u += 1u;
  imb_st_relaxed(epoch_attn, e);
  imb_st_relaxed(use_b_ia, u);
  imb_st_relaxed(use_b_moe, u);
  imb_st_relaxed(epoch_moe, e);
  return e;
}

// The consumers' index work of a compute call: NORM, the CTA's PROJ unit, QKFIN, the index loop,
// the tensor memory's release. kFromLaunch: the form read from the launch (ztraced::run: every call
// whose form is not split) or the split form's flags as constants (the inline copy); both copies
// write the same outputs.
template <bool kFromLaunch>
__device__ __forceinline__ void consumer_index(const IndexerBatchLaunch &L, const Phases &p,
                                               BatchShape &s, proj::ProjCta &c, uint8_t *dyn,
                                               int cta, int free0, bool has_unit, bool compact,
                                               bool compute, bool receive, int tid, int warp) {
  // consumer warp 0: the tensor memory allocation (lookahead calls: after the CTA's NORM
  // tokens; the others: before the NORM items)
  const auto warp0 = [&]() {
    m3idxtc::attn::tc_tmem_alloc(m3idxtc::smem_u32(&s_tmem));
    __syncwarp();
  };
  if (!kFromLaunch || p.na.lookahead != 0) { // (the inline copy: split calls, lookahead)
    // the allocation behind the CTA's tokens (run: the consumers' NORM tokens precede the role
    // split): ahead of the first token it would sit on the chain head (the token's row lands
    // shortly after the entry barrier); its address is read behind shape_tail_wait's barrier
    // (tc_fence_after)
    if (warp == 0)
      warp0();
  } else {
    if (warp == 0)
      warp0();
    m3idx::consumer_sync();
    if (tid == 0)
      m3idx::mbar_inval(norm::norm_bar(dyn));
    norm::norm_items(p.na, s, cta, tid);
  }
  shape_tail_wait(); // the shape's derived fields (producer warp 3) precede their readers
  m3idxtc::attn::tc_fence_after();
  c.tmem = *reinterpret_cast<volatile uint32_t *>(&s_tmem);
  if (has_unit) {
    // (the unit ends with a consumer barrier behind its tensor-memory reads and partial
    // stores, proj_consume_unit; its ticket arrival is thread 32's)
    if (compact)
      run_consumer_unit_compact(p, c, dyn, cta, tid);
    else
      run_consumer_unit<false>(p, c, dyn, cta, tid);
    // (the unit's promotion mbarriers stay initialized: no later phase writes their bytes,
    // static_assert above)
  }
  qkfin::qkfin_items(p.qa, s, cta, free0, tid, dyn);
  m3idxtc::attn::tc_fence_after();
  score::ScoreCta sc{
      c.tmem, m3idx::smem_u32(dyn), m3idx::smem_u32(s_score_bars), 0u, 0u, -1, 0u, -1, -1};
  bool signalled = false; // consumer warp 0: the exit signal given (in a TOPK unit)
  index_tail<kFromLaunch>(p, s, sc, dyn, cta, free0,
                          !kFromLaunch || (compute && receive && L.index.idx_lookahead != 0),
                          receive, tid, signalled);
  // the SCORE issuer's loop ends (no run of the CTA is left)
  score::score_issuer_stop(sc.base_s, tid);
  // thread 0's claim-set accesses are done: the exit signal (when not given in a TOPK unit)
  if (warp == 0 && !signalled)
    exit_signal();
  m3idx::consumer_sync();
  if (warp == 0) {
    m3idxtc::attn::tc_fence_after();
    m3idxtc::attn::tc_tmem_dealloc(c.tmem);
  }
}

// All 384 threads of a CTA. kFromLaunch: the form read from the launch (ztraced::run: every call
// whose form is not split) or the split form's flags as constants (the kernel's inline copy); both
// copies write the same outputs. A split call (index work for the lookahead layer and the owner
// role: the stack's call of every layer but the first) runs the kernel's inline copy
// body::run<false>; every other call runs the out-of-line copy run<true>, which reads the form from
// the launch. Both copies are one source; run<false> only takes the form flags as constants.
__device__ __forceinline__ bool split_call(const IndexerBatchLaunch &L) {
  return (L.work & (kIndexWork | kOwnerWork)) == (kIndexWork | kOwnerWork) &&
         L.index.idx_lookahead != 0;
}

// The entry's role selection: warp == k as an opaque compare (a volatile setp / selp), so that the
// compiler keeps a chain of compares and branches instead of a jump table on the warp index (a
// constant-bank-2 load, LDC c[0x2] + BRX, which every role would wait for: one more cold constant
// line behind the dispatch's, ahead of each role's own round trip).
__device__ __forceinline__ bool is_warp(int warp, int k) {
  uint32_t r;
  asm volatile("{\n\t.reg .pred p;\n\tsetp.eq.s32 p, %1, %2;\n\tselp.u32 %0, 1, 0, p;\n\t}"
               : "=r"(r)
               : "r"(warp), "r"(k));
  return r != 0u;
}

template <bool kFromLaunch>
__device__ __forceinline__ void run(const IndexerBatchLaunch &L, uint8_t *dyn) {
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  // the inline copy (kFromLaunch = false) runs only split calls (index work, owner work, lookahead
  // index: split_call, the kernel's dispatch), so its form flags are constants; the out-of-line
  // copy reads them from the launch (every form)
  const bool compute = !kFromLaunch || (L.work & kIndexWork) != 0,
             receive = !kFromLaunch || (L.work & kOwnerWork) != 0;
  const bool lookahead = !kFromLaunch || L.index.idx_lookahead != 0;
  proj::ProjCta c{};
  const int32_t *table = reinterpret_cast<const int32_t *>(L.batch.requests);
  // The NORM issuer first (consumer warp 7 lane 0): its mbarrier, then (lookahead compute calls)
  // the first token's copies, in flight during the entry (norm_issue_first). Its round trip (the
  // token's stamp, N, the input epoch) and the row's copy are the head of a token CTA's chain, so
  // its code comes first in the kernel, ahead of the other entry roles.
  int norm_first = norm::kFirstNone; // the NORM issuer's first-token state (norm_issue_first)
  if (warp == kConsumerWarps - 1 && lane == 0) {
    // every launch word of the issuer first, through a generic pointer to the launch (memory loads
    // in program order, one wave; norm_issue_first's note)
    const IndexerBatchLaunch *lp;
    asm("mov.b64 %0, %1;" : "=l"(lp) : "l"(&L));
    const uint8_t *ix_ag = lp->index.moe_ag, *ow_ag = lp->owner.moe_ag;
    const __nv_bfloat16 *x_idx = lp->index.x_idx, *gamma = lp->index.input_gamma;
    const int32_t *tbl = reinterpret_cast<const int32_t *>(lp->batch.requests);
    const uint8_t *pages = lp->proj_pages;
    // every word in flight before the first test reads one (an empty asm consuming the six words)
    asm volatile("" ::"l"(ix_ag), "l"(ow_ag), "l"(x_idx), "l"(gamma), "l"(tbl), "l"(pages));
    norm_first = norm::norm_issue_first(
        ix_ag, ow_ag != nullptr ? ow_ag : ix_ag, x_idx, gamma, tbl, cta, dyn, compute && lookahead,
        compute && cta < proj_units(policy::kProjSplits) ? pages : nullptr);
  }
  c.bstage_s = m3idxtc::smem_u32(dyn + un::kBStageOff);
  c.pbar_s = m3idxtc::smem_u32(dyn + ug::kPromoteBarOff);
  // Entry: independent words on independent warps, all in flight at once (one or two L2 round
  // trips instead of a serial chain); the CTA barrier publishes them.
  Phases &pw_ = phases_at(dyn); // the CTA's argument block, written by the entry threads
  const int free0 = compute ? proj_units(policy::kProjSplits) : 0;
  const bool has_unit = cta < free0;
  m3idxtc::Producer prod{};
  if (warp >= kConsumerWarps) {
    m3idxtc::ring_init_barriers(s_ring_bars);
    // producer warp 10, idle in the entry, of CTA 0: an L2 prefetch hint of the call's hand-off
    // words (tickets, stamps, the ready queue, the path words: one contiguous span of the private
    // header; one CTA's hint brings the span into L2 for every CTA, so no other CTA hints it);
    // nothing is read or waited for here
    if (warp == kConsumerWarps + 2 && lane == 0 && cta == 0) {
      constexpr size_t kSpanBegin = priv::kHdrTicketXq;
      constexpr size_t kSpanEnd = priv::kHdrPathWord + size_t(kNCap) * 4;
      static_assert(kSpanBegin % 16 == 0 && kSpanEnd % 16 == 0, "bulk prefetch granules");
      m3idx::prefetch_l2_bulk(L.priv + kSpanBegin, uint32_t(kSpanEnd - kSpanBegin));
    }
  } else if (is_warp(warp, kConsumerWarps - 1)) {
    // the NORM issuer ran above (norm_issue_first)
  } else if (is_warp(warp, 0)) {
    // every launch word of the role first, through a generic pointer to the launch (memory loads
    // in program order, ahead of the table's round trip; batch_shape_head_warp's HeadWords): the
    // head's words, the private arena of lane 0's claim pointers, the chain test's words
    const IndexerBatchLaunch *lp;
    asm("mov.b64 %0, %1;" : "=l"(lp) : "l"(&L));
    const HeadWords hw = head_words(table, lp->batch);
    uint8_t *priv = lp->priv;
    // a chained launch (kIndexChainIn: the programmatic dependent of the preceding MoE, which can
    // still be running) reads that MoE's rows only behind its stamps, so each role that reads them
    // needs its arena (moe_ag: NORM's carrier / residual rows, the owner's residual rows); a
    // chained call without it stops here (the other forms chain only behind a predecessor). The
    // three words are loaded unconditionally (bitwise tests, no short circuit): one round trip, not
    // one behind the other.
    const uint32_t work = lp->work;
    const uint8_t *ix_ag = lp->index.moe_ag, *ow_ag = lp->owner.moe_ag;
    const bool chain_trap = ((work & kIndexChainIn) != 0) &
                            ((compute & (ix_ag == nullptr)) | (receive & (ow_ag == nullptr)));
    batch_shape_head_warp(s_shape, hw, lane); // N, B, pasts, ids; range / capacity traps
    if (lane == 0) {
      phases_shape(pw_, priv, s_shape.n_tokens, s_shape.n_requests);
      if (chain_trap)
        __trap();
    }
  } else if (is_warp(warp, 1)) {
    if (lane == 0) {
      uint32_t *ep = at<uint32_t>(L.priv, priv::kHdrEpoch) + cta;
      s_epoch = imb_ld_relaxed(ep) + 1u;
      imb_st_relaxed(ep, s_epoch);
      phases_epoch(pw_, s_epoch);
    }
  } else if (is_warp(warp, 2)) {
    // the MoE arena's pointer (lane 0's stores) through a generic pointer to the launch, loaded
    // with the role's other launch words ahead of its round trip (as a constant-bank operand ptxas
    // would place it behind the round trip and the shuffle; warp 0's head words, run)
    const IndexerBatchLaunch *lp;
    asm("mov.b64 %0, %1;" : "=l"(lp) : "l"(&L));
    uint8_t *moe_arena = lp->owner.moe_arena;
    if (receive) // B and the slot words in one round trip (otherwise warp 0 traps on the table)
      (void)advance_slot_epochs_warp(L.owner.peers[0], moe_arena, table, cta, lane);
  } else if (is_warp(warp, 3)) {
    if (lane == 0) {
      const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
      s_input_epoch = ag != nullptr ? m3ia::moe_input::epoch(ag, cta) : 0u;
      pw_.na.input_epoch = s_input_epoch;
      pw_.oa.input_epoch = s_input_epoch;
    } else if (lane == 1) {
      // the SCORE and TOPK mbarriers (each initialization with its fence), beside lane 0's load
      // round trip: the PROJ unit's barriers stay on warp 5
      score::ScoreCta sc0{0u, 0u, m3idx::smem_u32(s_score_bars), 0u, 0u, -1};
      score::score_init_barriers(sc0, m3idx::smem_u32(dyn));
      topk::topk_cta_init(&s_topk_bar);
    }
  } else if (is_warp(warp, 4)) {
    if (lane == 0) {
      s_pub = compute ? m3ia::publication_of_ticket(atomicAdd(L.pub_ticket, 1u)) : 0u;
      pw_.ta.pub = s_pub;
    }
  } else if (is_warp(warp, 5)) {
    if (lane == 0) {
      if (compute && cta < proj_units(policy::kProjSplits)) {
        // the compact stages' barriers only in a segment whose calls can be compact (N <= 64):
        // this segment's calls never are (kCompactCalls, static_assert below), so the barriers'
        // initialization needs no N (no load of the request table on this entry role)
        constexpr bool kCompactSeg =
            m3batch::seg::ThisRange::kNMin <= m3idxtc::attn::unit::kCompactTokens;
        const int n_tokens =
            kCompactSeg ? __ldcg(table + m3batch::kWordNTokens) : m3batch::seg::ThisRange::kNMin;
        proj::proj_init_barriers(&s_unit_bars, c.pbar_s, c.bstage_s, n_tokens);
      }
      m3idxtc::mbar_fence_init();
      s_tmem = 0u;
    }
  } else if (is_warp(warp, 6)) {
    // the NORM and PROJ arguments (the other parts on the producer warps: one part per warp, so
    // that no warp runs the six parts' code one after another)
    if (lane == 0) {
      phases_part(pw_, L, 0);
      phases_part(pw_, L, 1);
    }
  }
  static_assert(kBlock / 32 - kConsumerWarps == 4, "phase parts 2..5 on the four producer warps");
  if (warp >= kConsumerWarps && lane == 0) { // QKFIN, SCORE, TOPK, owner: one part per warp,
    // each call with its part as a constant (opaque warp compares: no jump table, neither on the
    // warp nor inside phases_part)
    if (is_warp(warp, kConsumerWarps))
      phases_part(pw_, L, 2);
    else if (is_warp(warp, kConsumerWarps + 1))
      phases_part(pw_, L, 3);
    else if (is_warp(warp, kConsumerWarps + 2))
      phases_part(pw_, L, 4);
    else
      phases_part(pw_, L, 5);
  }
  __syncthreads();
  BatchShape &s = s_shape;
  const Phases &p = pw_;
  if (tid == 0)
    pdl_launch_dependents(); // every entry store of the CTA precedes it (behind the barrier)
  // compact PROJ units (proj::proj_compact: n_tokens <= un::kCompactTokens) only in a segment whose
  // calls can be that small: this segment's calls have at least ThisRange::kNMin tokens, so its
  // compact branches below are not compiled
  // the K head's PROJ split units (units 0 .. kProjSplits - 1, proj_unit_decode) sit on CTAs
  // below every lookahead NORM token CTA (kGrid - N .. kGrid - 1): their weight pages are never
  // deferred behind a token (defer_pages)
  static_assert(policy::kProjSplits <= kGrid - m3batch::seg::ThisRange::kNMax,
                "the K head's split units sit below every lookahead NORM token CTA of the segment");
  constexpr bool kCompactCalls = m3batch::seg::ThisRange::kNMin <= un::kCompactTokens;
  static_assert(kCompactCalls || !proj::proj_compact(m3batch::seg::ThisRange::kNMin),
                "no compact PROJ unit at the segment's fewest tokens");
  const bool compact = kCompactCalls && proj::proj_compact(s.n_tokens);
  c.bars = un::bar_addrs(&s_unit_bars);
  // a PROJ CTA with a lookahead NORM token (norm_cta): L2 hints of weight pages 2, 3 once the
  // token's row has landed (kNormLandBar; pages 0, 1 were hinted by the NORM issuer behind the
  // row's copy), the copies of pages 0, 1 behind the token's xq arrival (kNormRowBar) and those of
  // pages 2, 3 behind the gate's B stages (defer_pages: produce_pass with defer, kDeferBar)
  const bool norm_cta = has_unit && norm::norm_row_signal(lookahead, cta, s.n_tokens);
  const bool defer_pages = norm_cta && !compact;
  // the consumers' lookahead NORM tokens first, right behind the trigger and before the role split
  // (at the launch's register count): the token pass's code follows the entry's in the text, so
  // the consumers reach it without a jump across the producer branch's code
  if (compute && warp < kConsumerWarps && (!kFromLaunch || p.na.lookahead != 0))
    norm::norm_tokens(p.na, s, cta, dyn, tid, norm_first, has_unit);
  if (warp >= kConsumerWarps) {
    m3idxtc::setmaxnreg_producer();
    if (compute && warp == kShapeTailWarp) {
      // producer warp 3, during NORM: first the shape's derived fields (SCORE width, LPT order,
      // prefixes; read by the consumers only after NORM, behind kShapeTailBar), then the TOPK
      // requests without SCORE into the ready queue (in a PROJ CTA ahead of its own ring
      // arrivals below: they carry no bytes, the copies are producer warp 0's, and the pages are
      // consumed only behind the gate, so the tail's cold code starts right after the barrier)
      batch_shape_tail_warp(s, L.batch, kGrid, lane);
      if (lane == 0)
        topk::topk_enqueue_unscored(p.ta, s, cta);
      __syncwarp();
      shape_tail_arrive();
      // a CTA without a PROJ unit: producer warp 0 may issue the SCORE hints now (the shape's
      // derived fields, which they read, precede the arrival), during the CTA's NORM token
      static_assert(kShapeTailWarp != kPrefetchWarp, "the shape tail and the hints: two warps");
      if (!has_unit) {
        // worker slot 1 of the CTA's score_hint_warps_of slots (the shape's context sum, this
        // warp's own store: the same sum score_hint_warps_of forms from the head fields)
        const int nw = policy::score_hint_warps(s.context_sum);
        prefetch_bar_arrive(32 * nw);
        score_key_prefetch(p, s, nw * (cta - free0) + 1, nw * (kGrid - free0), lane);
      }
      // CTA kGrid - 1 (never a PROJ CTA): L2 hints of the block compressions' inputs
      // (qkfin::k_inputs_prefetch: value-free hints of plan words and earlier calls' ring rows),
      // right after the shape's tail
      static_assert(proj_units(policy::kProjSplits) <= kGrid - 1,
                    "CTA kGrid - 1 runs no PROJ unit: its shape-tail warp has no ring arrivals");
      if (cta == kGrid - 1)
        qkfin::k_inputs_prefetch(p.qa, s, lane);
    }
    if (has_unit) {
      // the unit's first ring pages (weights: plan constants, they do not depend on the call's
      // tokens) right after the entry barrier (the ring issuer's first code after the register
      // split); in a CTA with a NORM token the page issuer (producer warp 0) sends L2 hints of
      // pages 2, 3 once the token's row has landed (kNormLandBar), pages 0, 1 once its xq
      // arrival is issued (kNormRowBar) and pages 2, 3 behind the gate's B stages (produce_pass
      // with defer: it waits on kDeferBar for the B filler's warp); the B filler (producer warp 1)
      // waits for the xq arrival after its ring arrivals of pages 0, 1 and before its gate;
      // producer warps 2, 3 go on (their ring arrivals carry no bytes: shape tail, owner tasks)
      static_assert(norm::kNormRowWaitWarps == 2 && norm::kNormLandBar != norm::kNormRowBar &&
                        norm::kNormLandBar != norm::kOwnerNormBar &&
                        norm::kNormLandBar != kShapeTailBar && norm::kNormLandBar != kPrefetchBar &&
                        norm::kNormLandBar != un::kDeferBar &&
                        norm::kNormLandBar != kOwnerDoneBar && norm::kNormLandBar != kExitBar &&
                        norm::kNormLandBar > 2 && norm::kNormLandBar < 16,
                    "kNormLandBar: a named barrier of its own");
      if (norm_cta && warp == kConsumerWarps) {
        // the page issuer of a token CTA: at the row's landing (kNormLandBar) L2 hints of the
        // unit's pages 2, 3 (pages 0, 1 were hinted by the NORM issuer behind the row's copy);
        // pages 0, 1's copies behind the token's xq arrival (kNormRowBar), pages 2, 3's behind the
        // gate's B stages (produce_pass with defer, kDeferBar), so that no copy into the CTA is in
        // flight during the token pass and at the token's release, and the gate's B stages lead the
        // CTA's copies behind the gate
        norm::norm_land_wait();
        if (lane == 0)
          proj::proj_prefetch_l2(L.proj_pages, cta, policy::kProjSplits, proj::kDeferredPre,
                                 m3idxtc::kRingSlots);
        __syncwarp();
        norm::norm_row_wait();
      }
      prod = m3idxtc::make_producer(m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars));
      proj::proj_prefetch_first(L.proj_pages, prod, cta, policy::kProjSplits,
                                defer_pages ? proj::kDeferredPre : m3idxtc::kRingSlots);
      // producer warps 0, 1's kNormRowBar waits: no compact call in the segment (kCompactCalls), so
      // defer_pages == norm_cta and the barrier gets its 320 threads
      static_assert(!kCompactCalls, "defer_pages == norm_cta: every lookahead token CTA's producer "
                                    "warps 0, 1 wait kNormRowBar");
      // the B filler's warp has made its ring arrivals of pages 0, 1 above (proj_prefetch_first
      // with kDeferredPre: plain arrivals on the pages' full barriers, count 4 with the page
      // issuer's arrive.expect_tx; they carry no bytes and need nothing of NORM, the slots' first
      // use of the call; those of pages 2, 3 follow in produce_pass behind the gate); it waits for
      // the token's xq arrival (kNormRowBar) only now, right before its gate, so that its first
      // poll follows the token's release without the arrivals' code in between
      if (norm_cta && warp == kConsumerWarps + 1)
        norm::norm_row_wait();
    }
    if (has_unit) {
      // the unit's passes (its first ring pages were issued above)
      if (compact)
        run_producer_unit_compact(p, s, c, prod, cta, true);
      else
        run_producer_unit<false, kFromLaunch>(
            p, s, c, prod, cta, true, defer_pages ? proj::kDeferredPre : m3idxtc::kRingSlots,
            defer_pages);
    }
    // a CTA without a PROJ unit: the hinting producer warps wait for the shape's derived fields
    // (kPrefetchBar, 32 x nw threads: the shape-tail warp arrives); producer warp 0 then issues
    // the key hints of worker slot 0, the owner warps 1, 2 those of slots 2, 3 when the call has
    // nw = 4 slots per CTA (long histories), before their owner tasks; with nw = 2 they take no
    // part in the barrier and go on to their owner tasks
    static_assert(
        kShapeTailWarp == kPrefetchWarp + 3 && policy::kScoreHintWarpsShort == 2 &&
            policy::kScoreHintWarpsLong == 4,
        "hint slots: 0 producer warp 0, 1 the shape-tail warp, 2 / 3 producer warps 1 / 2");
    if (compute && !has_unit && warp < kShapeTailWarp) {
      const int nw = score_hint_warps_of(s); // head fields: before the barrier
      const int k = warp == kPrefetchWarp ? 0 : warp - kPrefetchWarp + 1;
      if (k < nw) { // a warp without a slot takes no part in kPrefetchBar (count 32 nw)
        prefetch_bar_wait(32 * nw); // the shape's derived fields are stored (the shape-tail warp)
        score_key_prefetch(p, s, nw * (cta - free0) + k, nw * (kGrid - free0), lane);
      }
    }
    if (compute && !has_unit && warp == kPrefetchWarp) {
      score_row_prefetch(p, s, cta - free0, kGrid - free0, lane);
    }
    // producer warp 0, its PROJ pages or its L2 hints issued: the SCORE issuer of the consumers'
    // pipelined 128-key runs until their STOP command (sent behind their index loop; every compute
    // call's consumers run consumer_index, which sends it)
    static_assert(
        score::kScoreIssuerWarp == kPrefetchWarp && score::kScoreIssuerWarp == kConsumerWarps &&
            score::kScoreCmdBar != kExitBar && score::kScoreCmdBar != norm::kNormLandBar &&
            score::kScoreStagedBar != kExitBar && score::kScoreStagedBar != norm::kNormLandBar &&
            score::kScoreCmdBar != kOwnerDoneBar && score::kScoreStagedBar != kOwnerDoneBar &&
            score::kScoreStagedBars == 2 && score::kScoreStagedBar + 1 == 13 &&
            score::kScoreStagedBar + 1 != kShapeTailBar && score::kScoreStagedBar + 1 != kExitBar &&
            score::kScoreStagedBar + 1 != kOwnerDoneBar &&
            score::kScoreStagedBar + 1 != kPrefetchBar &&
            score::kScoreStagedBar + 1 != norm::kNormLandBar &&
            score::kScoreStagedBar + 1 != norm::kNormRowBar &&
            score::kScoreStagedBar + 1 != norm::kOwnerNormBar,
        "the SCORE issuer is producer warp 0; its barriers (11, and 12 / 13 for the staged "
        "units of a run alternately) have ids of their own");
    if (compute && warp == score::kScoreIssuerWarp)
      score::score_issuer(p.sa, s, m3idx::smem_u32(dyn), m3idx::smem_u32(s_score_bars), lane);
    const int pw = warp - kConsumerWarps;
    if (pw >= 1) {
      // a CTA with a lookahead token and no PROJ unit: the owner tasks behind the token's xq
      // arrival (kOwnerNormBar; its consumers arrive after their first token, norm_tokens)
      if (compute && !has_unit && norm::norm_row_signal(lookahead, cta, s.n_tokens))
        norm::owner_norm_wait();
      if (receive)
        owner::owner_tasks_run(p.oa, s, cta, free0, pw, lane);
      // producer warps 1..3 done (their owner tasks, and before them the B filler's and the
      // shape-tail warp's claim-set accesses): the CTA's one arrival on the owner slot's panel
      // barrier (receive; their last inbox read and their stores precede the named barrier; the
      // index work of a CTA reads nothing of the owner slot); then producer warp 1, once consumer
      // warp 0 signals thread 0's last claim-set access (kExitBar), makes the CTA's exit arrival
      // (cta_exit: the call's kGrid-th arrival resets the claim set), off the consumers' path
      // the producer side's claim-set accesses are all made by producer warps 1..3 before this
      // barrier: the owner claims (owner tasks), the B filler's NORM-claim arrival (ptid 32,
      // norm_gates_done, in its unit), the shape-tail warp's enqueue (topk_enqueue_unscored)
      static_assert(kShapeTailWarp - kConsumerWarps >= 1 &&
                        kShapeTailWarp - kConsumerWarps <= kOwnerWarps,
                    "the shape-tail warp is one of producer warps 1..3 (kOwnerDoneBar)");
      asm volatile("bar.sync %0, %1;" ::"n"(kOwnerDoneBar), "n"(kOwnerWarps * 32) : "memory");
      if (pw == kExitProducerWarp) {
        if (receive && lane == 0)
          atomicAdd(L.owner.panel_barrier, 1u);
        exit_wait();
        if (lane == kExitLane)
          cta_exit(at<uint32_t>(L.priv, claim_off(s.n_requests, 0)), priv::kLine / 4);
      }
    }
  } else {
    m3idxtc::setmaxnreg_consumer();
    if (compute) {
      consumer_index<kFromLaunch>(L, p, s, c, dyn, cta, free0, has_unit, compact, compute, receive,
                                  tid, warp);
    } else {
      // no index work: the NORM barrier is never used; no claim of thread 0 (the exit signal)
      if (tid == 0)
        m3idx::mbar_inval(norm::norm_bar(dyn));
      if (warp == 0)
        exit_signal();
    }
  }
  __syncthreads();
  // (the CTA's exit arrival, cta_exit, was producer warp 1's, before this barrier; a lookahead
  // call's xq words were reset by their last gate reader, norm_gates_done)
  if ((L.work & kIndexChainIn) != 0)
    pdl_wait();
}

} // namespace body

namespace ztraced {
// The kernel's out-of-line copy of the body (run<true>): the form read from the launch. Every call
// whose form is not split (split_call) runs it; at the end of the kernel's text (see the note on
// namespace ztraced above).
__device__ __noinline__ void run(const IndexerBatchLaunch &L, uint8_t *dyn) {
  body::run<true>(L, dyn);
}
} // namespace ztraced
} // namespace m3idxb
