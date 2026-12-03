#pragma once
// The rank-0 multi-request index kernel: one launch of kGrid CTAs x 384 threads (8 consumer warps,
// 4 producer warps), one CTA per SM. Work flags: kIndexWork computes the index of the launch's
// index layer (`index`: the next layer with lookahead), kOwnerWork collects the current layer's
// attention result (`owner`), kIndexChainIn marks a launch that depends on the preceding MoE.
//
// Entry: warp 0 reads the request table into the call's shape (one request per lane, B <= 32; traps
// on a table the plan cannot hold) while thread 32 writes the shape-independent words (the private
// epoch, the publication ticket (compute), the SCORE / NORM / TOPK / phases barriers) and thread 96
// reads the predecessor's input epoch and then advances the slot's epoch and use-count words
// (receive; from the table's header word B); thread 32 also the PROJ unit-engine barriers of a CTA
// with a PROJ unit, from the table's header word N; thread 64 the value-free L2 prefetches of the
// static NORM item's four token stamp lines. Consumer warps 4..7, which have no entry word, run one
// dry pass of the staged NORM item's code meanwhile (indexer_batch_norm.cuh norm_item_dry) and take
// the entry words through named barrier kEntryWordsBar (warps 0..3 arrive after their entry
// stores); warps 0..3 and the producer warps meet at named barrier kEntryBar, then the launch of
// the dependents (every entry store precedes it), consumer warp 0 the copies of the CTA's static
// NORM item, the register split (producers 112 after the entry barrier, consumers 192 after their
// NORM items, every CTA alike: indexer_tc_ring.cuh); the first producer thread (thread 256) the
// CTA's phase arguments, published by the phases mbarrier (count 2: thread 0 also arrives right
// after the trigger of the dependents, so every reader of Phases -- the producers' index work first
// -- follows the trigger): at once (the PROJ weight pages, which do not depend on NORM, stream
// beside the static NORM item's rows, in every call); producer warp 1 lane 0 then enqueues the
// TOPK units of the requests without SCORE (a ready-queue call; in a call of direct claims they are
// claimable at once and nothing is queued).
// Consumers (compute): NORM items (four tokens each, staged in the op scratch), the CTA's PROJ unit
// (CTAs below proj_call_units: (16 S + 7) x 2 one-pass units in this segment), QKFIN items, then
// the SCORE units the producer warp loads, then TOPK units -- claimed directly behind the requests'
// SCORE tickets in a call whose units fit one round, else from the ready queue -- until every TOPK
// unit of the call is claimed; in a split call (lookahead index + owner) a CTA outside the k(B,
// context sum) late CTAs may leave earlier (may_leave), so that the MoE kernel, launched at the
// entry trigger, takes its SM. A fused call (fused_tail) has no TOPK unit and asks no may_leave:
// each CTA leaves once the fused units its loader claimed are run and its owner claims are done
// (every owner task claimed by a resident CTA), without waiting for stamp_owner.
// Designated streaming CTAs (indexer_batch_policy.h kStreamDesignatedCtas): in a call whose only
// streaming request streams every token (BatchShape::stream_req), the last four CTAs
// (policy::kStreamDesignatedCtas) take no SCORE unit (their loaders issue only the sentinel stage)
// and run the streaming select's code once dry while the other CTAs run SCORE; then they claim
// queued TOPK units like every CTA: the request's units are queued, never assigned to a CTA.
// Producers: the PROJ unit's operand feed (behind the CTA's NORM and the pass's xq tickets), then
// warp 0 lane 0 the SCORE loads (every unit claimed), warps 1..3 the owner tasks (receive; every
// task claimed); in a delegated call (policy::score_delegated) warp 3 takes no owner task
// (owner_tasks_run static_only) and its lane 0 accounts the SCORE ticket arrivals (score_account).
// No phase waits for a later phase, every CTA is resident, so the waits (stamps, tickets, the TOPK
// claims, records of other ranks) always resolve.
// Exit: the CTA's exit arrival (cta_exit) by producer thread 256 once every producer warp is past
// its last claim (named barrier 2; the owner warps 1..2 arrive before their owner-ticket arrival)
// and the consumers signalled that they take no further claim (indexer_batch_topk.cuh s_exit_go: at
// a claim step that took the call's last TOPK unit, before that unit, or inside the CTA's last TOPK
// unit when its claim hint proves every unit claimed, else at the end of the index work); the
// call's last arrival resets the claim set and, after the CTA barrier, the chain's counting tickets
// (NORM xq, PROJ split, QKFIN Q, SCORE: the waits poll their counts); then the panel barrier
// arrival (receive) and the grid wait of every thread (kIndexChainIn).
// Shared memory: the op scratch serves NORM (staged rows), PROJ (B stages) and TOPK in turn; SCORE
// uses the PROJ ring region once the CTA's PROJ unit is consumed (go[0]), and a doubled TOPK unit's
// second token uses it after the CTA's SCORE loop (indexer_batch_topk.cuh topk_double_run).
#include "indexer_batch_launch.h"
#include "moe_m3_abi.h"

#include "indexer_batch_norm.cuh"
#include "indexer_batch_owner.cuh"
#include "indexer_batch_proj.cuh"
#include "indexer_batch_qkfin.cuh"
#include "indexer_batch_score.cuh"
#include "indexer_batch_topk.cuh"
// the fused units' functions are defined before the kernel body: fused_unit_run (with
// fused_stage_keys) is inlined into fused_tail and fused_produce into fused_loader (each has one
// caller; a call into out-of-line code first run once per call is a fresh instruction-fetch chain
// at the call's L2-cold start)
#include "indexer_batch_fused.cuh"

namespace m3idxb {

namespace body {

namespace un = m3idxtc::attn::unit;
namespace ug = m3idxtc::unit_geom;
static_assert(m3idxtc::attn::kTcTmemCols >= score::kTmemCols,
              "one allocation serves PROJ and SCORE");
static_assert(topk::kFineStageOff + topk::kFineCompactTokBytes <= score::kSyncOff &&
                  topk::kScratchEnd <= score::kSyncOff,
              "TOPK leaves the SCORE pipeline words alone");
static_assert(norm::kNormBarOff >= topk::kFineDummyEnd &&
                  topk::kFineDummyOff == topk::kFineStageOff + topk::kFineCompactTokBytes &&
                  norm::kNormBarOff >= topk::kScratchEnd &&
                  norm::kNormBarOff >= m3idxtc::unit_geom::kScratchEnd &&
                  norm::kNormFreeOff + 8u <= score::kSyncOff,
              "the NORM barriers lie above every phase's op scratch and below the SCORE words");

__shared__ __align__(8) uint64_t s_ring_bars[2 * m3idxtc::kRingSlots];
__shared__ __align__(8) un::Bars s_unit_bars;
__shared__ __align__(8) uint64_t s_score_bars[3];
__shared__ __align__(8) uint64_t s_topk_bar;
__shared__ uint32_t s_tmem;
__shared__ BatchShape s_shape;
__shared__ uint32_t s_epoch, s_slot_epoch, s_input_epoch, s_pub;
__shared__ uint32_t s_exit_last; // 1: the CTA's exit arrival was the call's last (cta_exit)

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

// Named barriers of the entry (ids 0..4 serve __syncthreads, the consumer / producer barriers and
// the two QKFIN / TOPK pair groups)
constexpr int kEntryBar = 5;      // consumer warps 0..3 and the producer warps
constexpr int kEntryWordsBar = 6; // warps 0..3 arrive after their entry stores, warps 4..7 sync
static_assert(
    kConsumerWarps == 8 && kProducerWarps == 4 && kBlock == 12 * 32,
    "entry barriers: warps 0..3 + 8..11 (kEntryBar), warps 0..3 -> 4..7 (kEntryWordsBar)");
__device__ __forceinline__ void named_arrive(int id, int threads) {
  asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(threads) : "memory");
}

// Phase stamps of a CTA (%globaltimer ns) into row cta of the index layer's MegaArgs::trace
// [kGrid][m3ia::kTraceSlots], one thread. A diagnostic: the stack's host API passes nullptr (no
// stamps); a caller that sets the pointer gets one row per CTA.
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

// The CTA's SCORE state (consumers: tmem = the allocation; the producer warp: 0).
__device__ __forceinline__ score::ScoreCta score_cta(uint32_t tmem, uint8_t *dyn) {
  return score::ScoreCta{tmem,
                         m3idx::smem_u32(dyn + m3ia::kOpScratchBytes),
                         m3idx::smem_u32(s_score_bars),
                         m3idx::smem_u32(dyn + score::kFullOff),
                         m3idx::smem_u32(dyn + score::kEmptyOff),
                         m3idx::smem_u32(dyn + score::kGoOff),
                         reinterpret_cast<int4 *>(dyn + score::kHdrOff),
                         0u,
                         0u,
                         -1,
                         m3idx::smem_u32(dyn + score::kDoneOff),
                         m3idx::smem_u32(dyn + score::kHdrOff)};
}

template <class T> __device__ __forceinline__ T *at(uint8_t *priv, size_t off) {
  return reinterpret_cast<T *>(priv + off);
}

// The phase arguments of the call from the launch and the entry words (one copy per CTA in the
// op scratch at kPhasesOff, see run).
struct Phases {
  norm::NormArgs na;
  proj::ProjParams pp;
  qkfin::QkfinArgs qa;
  score::ScoreArgs sa;
  topk::TopkArgs ta;
  owner::OwnerArgs oa;
};
// NORM's arguments (the consumers build their own copy at once; the CTA's Phases holds another).
__device__ __forceinline__ void norm_args_of(norm::NormArgs &na, const IndexerBatchLaunch &L,
                                             const BatchShape &s) {
  uint8_t *pv = L.priv;
  constexpr int kLineWords = int(priv::kLine / 4);
  const m3ia::MegaArgs &ix = L.index;
  na.x_idx = ix.x_idx;
  na.x = ix.x;
  na.residual = ix.residual;
  na.moe_ag = ix.moe_ag;
  na.input_gamma = ix.input_gamma;
  na.img_codes = pv + priv::kTokImgCodes;
  na.img_scales = pv + priv::kTokImgScales;
  na.ticket_x = at<uint32_t>(pv, priv::kHdrTicketXq);
  na.stamp_x = at<uint32_t>(pv, priv::kHdrStampX);
  na.claim = at<uint32_t>(pv, claim_off(s.n_requests, 0)) + priv::kClaimNorm * kLineWords;
  na.epoch = s_epoch;
  na.input_epoch = s_input_epoch;
  na.lookahead = ix.idx_lookahead;
}
__device__ __forceinline__ void phases_of(Phases &p, const IndexerBatchLaunch &L,
                                          const BatchShape &s) {
  uint8_t *pv = L.priv;
  const PrivLayout lay = priv_layout(L.batch);
  uint32_t *claims = at<uint32_t>(pv, claim_off(s.n_requests, 0));
  constexpr int kLineWords = int(priv::kLine / 4);
  const uint32_t epoch = s_epoch;
  const m3ia::MegaArgs &ix = L.index;
  // NORM
  norm_args_of(p.na, L, s);
  // PROJ
  p.pp.pages = L.proj_pages;
  p.pp.img_codes = p.na.img_codes;
  p.pp.img_scales = p.na.img_scales;
  p.pp.part = L.batch.proj_partial_scratch;
  p.pp.ticket = at<uint32_t>(pv, priv::kHdrTicketProj);
  p.pp.stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
  p.pp.epoch = epoch;
  p.pp.n_tokens = s.n_tokens;
  p.pp.splits = policy::proj_splits(s.n_tokens);
  // QKFIN
  p.qa.part = p.pp.part;
  p.qa.ticket_tp = p.pp.ticket;
  p.qa.stamp_tp = p.pp.stamp_tp;
  p.qa.splits = p.pp.splits;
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
  p.qa.kstage = nullptr; // set to the CTA's op scratch by the phases' writer (run)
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
  p.sa.ticket_q = p.qa.ticket_q;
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
  p.ta.ready = at<uint32_t>(pv, priv::kHdrReady);
  p.ta.head = claims + priv::kClaimTopkHead * kLineWords;
  p.ta.tail = claims + priv::kClaimTopkTail * kLineWords;
  for (int r = 0; r < m3ia::kWorld; ++r)
    p.ta.sel[r] = L.sel[r];
  p.ta.acks = L.acks;
  p.ta.pub = s_pub;
  p.ta.force_begin = ix.idx_force_begin;
  p.ta.force_end = ix.idx_force_end;
  p.ta.ticket_s = p.sa.ticket_s; // direct calls: the SCORE tickets continue as the claim counters
  p.ta.stamp_s = p.sa.stamp_s;
  p.ta.epoch = epoch;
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

constexpr uint32_t kPhasesOff = (norm::kNormFreeOff + 8u + 15u) & ~15u;
// QKFIN's K-row stage (two groups x 8 rows x 256 B) at the op scratch's start: NORM's staged rows
// and PROJ's B stages there are consumed before a CTA's QKFIN items, TOPK runs after them
constexpr uint32_t kQkfinStageOff = 0u;
static_assert(kQkfinStageOff + 2u * kTokensPerRequest * kIdxDim * 2u <= norm::kNormBarOff,
              "the K-row stage lies below the NORM barriers and the phase arguments");
constexpr uint32_t kPhasesBarOff = (kPhasesOff + uint32_t(sizeof(Phases)) + 7u) & ~7u;
static_assert(kPhasesBarOff + 8u <= score::kSyncOff && alignof(Phases) <= 16,
              "the CTA's phase arguments and their barrier lie between the NORM barriers and the "
              "SCORE words");
static_assert(topk::kTopkBar2Off >= score::kSyncEnd &&
                  topk::kTopkBar2Off + 8u <= m3ia::kOpScratchBytes &&
                  topk::kTopkScratch2Off == m3ia::kOpScratchBytes &&
                  topk::kFineDummyEnd <= score::kPEnd && score::kPEnd <= m3ia::kRingBytes,
              "the doubled TOPK unit's mbarrier lies above the SCORE pipeline words (op scratch "
              "written by no phase); its second select's scratch inside the SCORE ring region");

// Exit rule of a CTA with nothing to claim (split calls): a CTA outside the k late CTAs that holds
// no pending ready-queue ticket leaves once the owner work of the call is done and the TOPK units
// not yet claimed fit the late CTAs' window k x T_W(B) (SCORE is claimed out when this is asked);
// the late CTAs, and every CTA of the other call forms, stay until every TOPK unit is claimed.
// (index_tail only: a fused call has no TOPK unit; its CTAs leave from fused_tail once their
// claimed fused units are run, header.) One thread decides, the consumers take the same answer.
// left_direct: a direct call's unclaimed units at its last claim step's read
// (indexer_batch_topk.cuh topk_claim_direct); -1 in a ready-queue call, whose estimate comes from
// the queue head.
__device__ __forceinline__ bool may_leave(const Phases &p, const BatchShape &s, int k_late,
                                          bool receive, int left_direct, int tid) {
  __shared__ int s_leave;
  if (tid == 0) {
    bool ok = !receive || m3idx::ld_acquire_gpu(p.oa.stamp_owner) == p.oa.epoch;
    if (ok) {
      int64_t left = left_direct;
      if (left_direct < 0) {
        const uint32_t head = imb_ld_relaxed(p.ta.head);
        const uint32_t queued = uint32_t(topk_queue_units(s)); // the queued units
        left = int64_t(queued) - int64_t(head < queued ? head : queued);
      }
      ok = left * policy::kTopkFixedNs <= int64_t(k_late) * policy::moe_window_ns(s.n_requests);
    }
    s_leave = ok;
  }
  m3idx::consumer_sync();
  const bool leave = s_leave != 0;
  m3idx::consumer_sync();
  return leave;
}

// All 256 consumer threads of a designated streaming CTA (indexer_batch_policy.h
// kStreamDesignatedCtas), after its SCORE loop (the sentinel only): the streaming select's code
// once dry (indexer_batch_topk.cuh topk_stream_dry), while the other CTAs run SCORE. No unit is
// assigned to the CTA: it then claims queued TOPK units like every CTA (the designated request's
// units are queued at its SCORE completion). Out of line, so the shared TOPK loop's code is not
// changed by it.
__device__ __noinline__ void designated_dry(const Phases &p, uint8_t *dyn, int tid) {
  topk::topk_stream_dry(reinterpret_cast<const uint32_t *>(p.pp.pages), p.ta.force_begin,
                        p.ta.force_end, dyn, tid);
}

// Consumers after their PROJ unit and the QKFIN table: in a call with a designated streaming
// request, a designated CTA (indexer_batch_policy.h kStreamDesignatedCtas) first its dry pass
// (designated_dry). Then the SCORE units the producer warp loads (in
// its claim order) until its claims pass the table, then TOPK units until every TOPK unit of the
// call is claimed or the exit rule lets the CTA leave. A CTA takes no TOPK unit while it holds
// claimed SCORE units, so no SCORE unit waits behind a TOPK unit.
__device__ __forceinline__ bool index_tail(const Phases &p, const BatchShape &s,
                                           score::ScoreCta &sc, uint8_t *dyn, int cta, bool split,
                                           bool receive, int tid) {
  uint32_t topk_parity = 0u;
  bool score_empty = s.score_units == 0;
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  const bool late = cta >= kGrid - k_late;
  int ticket = -1; // thread 0: the CTA's pending ready-queue ticket
  // the hint read during the CTA's previous TOPK unit (indexer_batch_topk.cuh topk_hint_read):
  // thread 0 the queue head, or in a direct call the lanes of consumer warp 0 their claim counters
  uint32_t head_hint = 0u;
  bool has_ticket = false;
  bool took_last = false; // thread 0: the CTA took the call's last ticket
  if (tid == 0)
    m3idx::mbar_arrive(sc.go_s + 8u); // the consumers are in SCORE: the producer claims
  score::RowCache rc;
  rc.b = -1;
  rc.t0 = -1;
  if (!score_empty)
    score::score_loop_call(p.sa, s, sc, rc, tid);
  // go[2]: the CTA's SCORE ticket arrivals are flushed (the accounting thread waits only for the
  // done count). Units already claimable are taken at once (in one-round calls and in calls with a
  // streaming request too, whose streaming units lead the ready queue and so start before the CTA's
  // last arrivals are flushed), and the CTA waits for go[2] the first time it finds nothing to
  // claim, so before it may leave (and before it polls again) a request that its own units
  // completed is claimable / has handed on its TOPK units. The queue and the direct claims only
  // hand out units of requests whose SCORE is complete, so a unit taken before go[2] never waits
  // for this CTA's arrivals.
  bool flushed = s.score_units == 0;
  // a designated streaming CTA's dry pass (designated_dry); then the claim loop below, as every CTA
  // (no unit is assigned to it)
  if (s.stream_req >= 0 && cta >= kGrid - policy::kStreamDesignatedCtas)
    designated_dry(p, dyn, tid);
#pragma unroll 1
  for (;;) {
    bool last = false;
    int left = -1;
    const int u =
        topk::topk_claim(p.ta, s, ticket, has_ticket, took_last, last, left, head_hint, tid, cta);
    if (u >= 0) {
      // a claim that took the call's last TOPK unit (last: every unit of the call is
      // claimed, the loop leaves after this unit without a further claim step): the exit signal
      // now, so the exit arrival's round trip (producer thread kConsumerThreads, cta_exit) overlaps
      // the whole unit; the unit then reads no claim hint (no claim word or ticket after the
      // signal)
      if (last)
        topk::topk_exit_signal(tid);
      topk::topk_unit_run(p.ta, s, u, dyn, m3idx::smem_u32(&s_topk_bar), topk_parity, head_hint,
                          tid, last);
      if (last)
        break; // the unit of the call's last ticket: every TOPK unit is claimed
      continue;
    }
    if (u == topk::kTopkAllClaimed)
      break;
    if (!flushed) {
      m3idx::mbar_wait(sc.go_s + 16u, 0u);
      flushed = true;
      continue;
    }
    if (!late && !has_ticket && may_leave(p, s, k_late, receive, left, tid))
      break;
    __nanosleep(32);
  }
  return late;
}

// (out of line, chosen at the call site in run, so that index_tail's code for every other call is
// not changed by it) a fused call (indexer_batch_fused.cuh): no SCORE unit and no TOPK claim -- the
// fused units the CTA's loader claimed, each announced on full[0] (stage header 0: the unit, or -1
// once the loader's claims are done), run one after the other; the exit signal first (the consumers
// touch no claim word and no counting ticket; the loader's claims precede producer barrier 2 and so
// the exit arrival), so the exit arrival's round trip overlaps the units. Returns whether the CTA
// is one of the late CTAs (index_tail's answer).
__device__ __noinline__ bool fused_tail(const Phases &p, const BatchShape &s, score::ScoreCta sc,
                                        uint8_t *dyn, int cta, bool split, int tid) {
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  topk::topk_exit_signal(tid);
  // go[1] (unused otherwise in a fused call): the consumers are past their QKFIN items; the loader
  // of a CTA without a PROJ unit takes its first claim behind it (indexer_batch_fused.cuh
  // fused_loader)
  if (tid == 0)
    m3idx::mbar_arrive(sc.go_s + 8u);
#pragma unroll 1
  for (uint32_t k = 0u;; ++k) {
    m3idx::mbar_wait(sc.full_s, k & 1u); // the loader's announcement of the CTA's unit k
    int f;
    asm volatile("ld.volatile.shared.s32 %0, [%1];" : "=r"(f) : "r"(sc.hdr_s) : "memory");
    if (k == 0u) {
      // every consumer waited phase 0 of full[0] and read header 0: go[2] (one phase per call,
      // unused otherwise in a fused call) lets the loader open phase 1 (indexer_batch_fused.cuh
      // fused_loader)
      m3idx::consumer_sync();
      if (tid == 0)
        m3idx::mbar_arrive(sc.go_s + 16u);
    }
    if (f < 0)
      break;                    // CTA-uniform: every consumer read the same header word
    if (fused_pair(s.n_tokens)) // fused pair units (policy::kFusedPairs)
      fused::fused_unit_run_pair(p.ta, p.sa, s, sc, dyn, f, k, tid);
    else
      fused::fused_unit_run(p.ta, p.sa, s, sc, dyn, f, k, tid);
  }
  return cta >= kGrid - k_late;
}

// The calls whose owner role starts at once (producer warps that skip the PROJ page feed go to the
// owner tasks at the entry: warps 1..3 in a one-feeder call, below; warps 2..3 in another fused
// call): policy::owner_early (B >= 25, context sum < 2^19) and every fused call
// (indexer_batch_shape.cuh call_fused), whose owner role ends together with its fused units' index
// tail; no call holds its phase arguments behind NORM (run, below).
__device__ __forceinline__ bool owner_early_call(const BatchShape &s) {
  return policy::owner_early(s.n_requests, s.context_sum) || call_fused(s, 0);
}
// The calls whose PROJ unit is fed by producer warp 0 alone (ptid 0 issues the weight pages and the
// B stages; the ring's full count 1) and whose producer warps 1..3 start the owner tasks at the
// entry: policy::owner_early (B >= 25, context sum < 2^19), fused or not. Another fused call
// (B < 25 or a context sum >= 2^19) keeps the two-warp feed (ptid 0 the pages, ptid 32 the B
// stages; full count 2; warps 2..3 to the owner tasks).
__device__ __forceinline__ bool one_feeder_call(const BatchShape &s) {
  return policy::owner_early(s.n_requests, s.context_sum);
}
template <bool kC>
__device__ __forceinline__ void run_producer_unit(const Phases &p, const BatchShape &s,
                                                  proj::ProjCta &c, uint8_t *dyn, int cta) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Producer prod = m3idxtc::make_producer(ring);
  un::UnitBState bs{0u};
  const uint32_t *ticket_x = p.na.ticket_x;
  // every NORM item of a request arrived on its xq ticket (2 s_n items per request)
  const uint32_t items = uint32_t(policy::kNormHalves * policy::norm_slices(s.n_tokens));
  const int B = s.n_requests;
  const uint32_t norm_free = m3idx::smem_u32(dyn + norm::kNormFreeOff);
  proj::proj_produce_unit<kC>(
      p.pp, prod, bs, c, cta,
      [&](int pass) {
        // the B stages hold the CTA's staged NORM rows until its NORM items are done
        m3idx::mbar_wait(norm_free, 0u);
        norm::norm_pass_ready(ticket_x, items, pass, B);
        un::operand_fence();
      },
      policy::proj_prefetch_pass2(s.n_tokens) &&
          (owner_early_call(s) ||
           s.context_sum >=
               policy::kProjPrefetchMinContextSum), // later pages' prefetch (a second pass of >= 64
                                                    // tokens, in owner-early and deep calls)
      one_feeder_call(s));                          // one feeder: ptid 0 issues the B stages too
}
template <bool kC, class OnDone>
__device__ __forceinline__ void run_consumer_unit(const Phases &p, proj::ProjCta &c, uint8_t *dyn,
                                                  int cta, int tid, OnDone &&on_done) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Consumer cons{ring, 0u};
  un::UnitCState cs{0u, 0u};
  uint32_t chunk = 0;
  proj::proj_consume_unit<kC>(p.pp, cons, cs, chunk, c, cta, tid, on_done);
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
    // (the PROJ unit-engine barriers are thread 32's, below: from the table's header word N, in
    // parallel with warp 0's request table)
    topk::s_exit_signaled = 0u; // thread 0's own word (indexer_batch_topk.cuh topk_exit_signal)
  } else if (tid == 96) {
    // The predecessor's input epoch, then the slot's epoch words (receive), by this one thread in
    // program order: the read never observes that advance, also when the predecessor's arena and
    // the slot's MoE arena are one. In parallel with warp 0's request table: the advance needs only
    // the table's request count (the host's header word, read here with __ldcg in the same round
    // trip as the input epoch; a header the plan cannot hold is left to warp 0's check, which traps
    // before the entry barrier).
    uint32_t input_epoch = 0u;
    const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
    if (ag != nullptr)
      input_epoch = m3ia::moe_input::epoch(ag, cta);
    uint32_t slot_epoch = 0u;
    if (receive) {
      const int32_t *words = reinterpret_cast<const int32_t *>(L.batch.requests);
      const int n_tokens = __ldcg(words + m3batch::kWordNTokens);
      const int B = __ldcg(words + m3batch::kWordNRequests);
      // the slot's attention epoch word and the use-count word of every B of this
      // instance's range (relaxed reads, no store: words that earlier calls advanced) in the round
      // trip of the header words, so that the advance's stores follow one round trip instead of
      // two; the call's B picks its use count. A B outside the range (warp 0's check traps on it
      // before the entry barrier) keeps advance_slot_epochs' own reads.
      using Seg = m3batch::seg::ThisRange;
      constexpr int kNB = Seg::kBMax - Seg::kBMin + 1;
      uint8_t *const ia = L.owner.peers[0];
      const uint32_t ea =
          imb_ld_relaxed(reinterpret_cast<const uint32_t *>(ia + m3ia::arena::kEpochAttn) + cta);
      uint32_t ub[kNB];
#pragma unroll
      for (int i = 0; i < kNB; ++i)
        ub[i] = imb_ld_relaxed(
            reinterpret_cast<const uint32_t *>(ia + m3ia::arena::epoch_b_off(Seg::kBMin + i)) +
            cta);
      if (m3batch::table_shape_valid(n_tokens, B)) {
        if (B >= Seg::kBMin && B <= Seg::kBMax) {
          uint32_t u = ub[0];
#pragma unroll
          for (int i = 1; i < kNB; ++i)
            u = B == Seg::kBMin + i ? ub[i] : u;
          slot_epoch = advance_slot_epochs_read(ia, L.owner.moe_arena, B, cta, ea, u).epoch;
        } else {
          slot_epoch = advance_slot_epochs(ia, L.owner.moe_arena, B, cta).epoch;
        }
      }
    }
    s_input_epoch = input_epoch;
    s_slot_epoch = slot_epoch;
  } else if (tid == 32) {
    // the shape-independent words, in parallel with warp 0's request table; and the PROJ
    // unit-engine barriers of a CTA with a PROJ unit, from the table's header word N (the host's,
    // read with __ldcg in the same round trip as the epoch; a header the plan cannot hold is left
    // to warp 0's check, which traps before the entry barrier)
    const int32_t *hw = reinterpret_cast<const int32_t *>(L.batch.requests);
    const int n_tok = __ldcg(hw + m3batch::kWordNTokens);
    const int n_req = __ldcg(hw + m3batch::kWordNRequests);
    uint32_t *ep = at<uint32_t>(L.priv, priv::kHdrEpoch) + cta;
    const uint32_t e = imb_ld_relaxed(ep);
    const uint32_t pub_t = compute ? atomicAdd(L.pub_ticket, 1u) : 0u;
    // the barriers that need no word of the round trip first, initialised while the header words,
    // the epoch word and the publication ticket are in flight
    score::score_init_barriers(score_cta(0u, dyn));
    norm::norm_init_barriers(dyn);
    // the phases barrier: thread 256's arrival (Phases written) and thread 0's (the trigger of the
    // dependents issued), so every reader of Phases -- the PROJ page feed first -- starts behind
    // the trigger
    m3idx::mbar_init(m3idx::smem_u32(dyn + kPhasesBarOff), 2);
    topk::topk_cta_init(&s_topk_bar);
    // the doubled TOPK unit's second mbarrier (indexer_batch_topk.cuh topk_double_run), parity 0
    // next
    m3idx::mbar_init(m3idx::smem_u32(dyn + topk::kTopkBar2Off), 1);
    // the consumers' exit signal (indexer_batch_topk.cuh s_exit_go), one phase per call
    m3idx::mbar_init(m3idx::smem_u32(&topk::s_exit_go), 1);
    s_pub = compute ? m3ia::publication_of_ticket(pub_t) : 0u;
    s_epoch = e + 1u;
    imb_st_relaxed(ep, e + 1u);
    if (compute && m3batch::table_shape_valid(n_tok, n_req) &&
        cta < proj_call_units(n_tok, policy::proj_splits(n_tok)))
      proj::proj_init_barriers(&s_unit_bars, c.pbar_s, c.bstage_s, n_tok);
    m3idxtc::mbar_fence_init(); // after every initialisation above, PROJ's included
    s_tmem = 0u;
  } else if (tid == 64 && compute && L.index.idx_lookahead != 0) {
    // value-free L2 prefetch (no data is read) of the predecessor NORM-stamp lines of the CTA's
    // static NORM item; the request table's header names the item (the table words are the host's,
    // written before the launch). The item's carrier rows and gamma slice are not prefetched here:
    // their bulk copies after the entry barrier fetch them directly, so the entry's bulk-copy queue
    // carries no ~57 KiB of row prefetches per NORM CTA.
    const int32_t *words = reinterpret_cast<const int32_t *>(L.batch.requests);
    const int n_tokens = __ldcg(words + m3batch::kWordNTokens);
    const int B = __ldcg(words + m3batch::kWordNRequests);
    if (m3batch::table_shape_valid(n_tokens, B)) {
      const int sn = policy::norm_slices(n_tokens), per_req = policy::kNormHalves * sn;
      if (cta < imin(kGrid, B * per_req) && norm::norm_staged(1, sn)) {
        // cta / s_n by norm_div_slices (shifts, a constant divisor); kNormHalves = 2
        const int q = policy::norm_div_slices(cta, sn);
        const int b = q >> 1, h = q & 1;
        const int tok0 = kTokensPerRequest * b + 4 * h;
        // the item's four NORM stamps of the predecessor (one 128-B line per token,
        // moe_m3_abi.h norm_token_stamp): value-free L2 prefetches, so that warp 0's acquire of
        // each stamp after the entry barrier (and the trigger) finds its line in L2 instead of
        // paying a cold HBM round trip ahead of the row copies; no value is read here
        if (L.index.moe_ag != nullptr) {
#pragma unroll 1
          for (int k = 0; k < 4; ++k)
            m3idxtc::prefetch_l2_line(L.index.moe_ag + m3moe::arena::kStamps +
                                      size_t(m3moe::norm_token_stamp(tok0 + k)) * 4u);
        }
      }
    }
  }
  // The entry barrier: every entry store is made by consumer warps 0..3 (warp 0 the shape, threads
  // 32 / 96 / 0 the words and barrier initialisations above). Consumer warps 4..7 have no entry
  // work: in a lookahead call they run one dry pass of the staged NORM item's code meanwhile
  // (indexer_batch_norm.cuh norm_item_dry: no global store, values discarded), so the CTA's item
  // runs with warm instruction lines once its rows land, and they take the entry words through
  // named barrier kEntryWordsBar (warps 0..3 arrive after their entry stores, warps 4..7 sync: 256
  // threads); warps 0..3 and the producer warps meet at named barrier kEntryBar (256 threads)
  // before the trigger, so the trigger still follows every entry store of the CTA. Both calls of
  // the out-of-line NORM code run in the launch's register budget: the consumers' register increase
  // follows their NORM items (below).
  if (warp >= 4 && warp < kConsumerWarps) {
    if (compute && L.index.idx_lookahead != 0)
      norm::norm_item_dry(dyn, warp, lane);
    m3idx::named_sync(kEntryWordsBar, 8 * 32);
  } else {
    if (warp < 4)
      named_arrive(kEntryWordsBar, 8 * 32);
    m3idx::named_sync(kEntryBar, 8 * 32);
  }
  if (tid == 0) {
    trace(L, cta, kTrEntry);
    pdl_launch_dependents(); // every entry store of the CTA precedes it (behind the barrier)
    // the phases barrier's second arrival: the producers' index work (they wait this
    // barrier before their first read of Phases) follows the trigger
    m3idx::mbar_arrive(m3idx::smem_u32(dyn + kPhasesBarOff));
  }
  const BatchShape &s = s_shape;
  if (tid == 64 && compute) {
    // value-free L2 prefetches (no data is read) of the QKFIN items' read-only words, cold in HBM
    // at the call's start and loaded by the items right before or across their stamp waits: CTA
    // b < B the block-table word of request b's completed block; CTA B the Q / K gamma and the
    // pooling query (layer weights that every QKFIN item reads). Layer weights and words written by
    // earlier calls or the host (no acquire needed); one thread, after the trigger of the
    // dependents. Request b's RoPE rows and raw-key ring rows are not prefetched here: the QKFIN
    // items load them with __ldcg before their split-ticket waits, which keeps these copies out of
    // the bulk-copy queue of CTAs 0 .. B - 1 beside the static NORM item's row copies and the PROJ
    // weight feed.
    const m3ia::MegaArgs &ix = L.index;
    if (cta < s.n_requests) {
      const int past = s.past[cta], rid = s.rid[cta];
      if (lnum_pool_completes_block(past, kTokensPerRequest)) {
        const int32_t *w = L.batch.block_tables + int64_t(rid) * L.batch.table_pitch +
                           m3batch::page_entry(lnum_pool_completed_block(past));
        m3idx::prefetch_l2_bulk(reinterpret_cast<const void *>(uintptr_t(w) & ~uintptr_t(15)), 16u);
      }
      // the block-table words of the request's SCORE pages (entries 0 .. pages - 1), which
      // the SCORE loaders read with __ldcg a chunk / batch at a time on their serial issue path
      // (host written before the launch, cold in HBM at the call's start): one value-free L2
      // prefetch of the 16-B aligned span strictly inside those entries (start rounded up, end
      // down: no byte outside the request's row)
      if (request_scored(past)) {
        const int32_t *row = L.batch.block_tables + int64_t(rid) * L.batch.table_pitch;
        const int pages = (request_score_keys(past) + score::kTileKeys - 1) / score::kTileKeys;
        const uintptr_t lo = (uintptr_t(row) + 15u) & ~uintptr_t(15);
        const uintptr_t hi = uintptr_t(row + pages) & ~uintptr_t(15);
        if (hi > lo)
          m3idx::prefetch_l2_bulk(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
      }
    } else if (cta == s.n_requests) {
      m3idx::prefetch_l2_bulk(ix.idx_q_gamma, uint32_t(kIdxDim * 2));
      m3idx::prefetch_l2_bulk(ix.idx_k_gamma, uint32_t(kIdxDim * 2));
      m3idx::prefetch_l2_bulk(ix.idx_compress_query, uint32_t(kIdxDim * 2));
    }
  }
  // one copy of the phase arguments per CTA (op scratch above the NORM barriers), written by the
  // first producer thread and published by the phases barrier (arrive: release.cta); every reader
  // waits it before its first read (the consumers' NORM uses its own NormArgs)
  Phases &p = *reinterpret_cast<Phases *>(dyn + kPhasesOff);
  const uint32_t phases_bar = m3idx::smem_u32(dyn + kPhasesBarOff);
  // the CTA's static NORM item starts its copies at once (consumer warp 0, after thread 0's
  // trigger of the dependents), in flight across the register split
  const int norm_slices_c = policy::norm_slices(s.n_tokens);
  const bool norm_early = compute && norm::norm_staged(L.index.idx_lookahead, norm_slices_c) &&
                          cta < imin(kGrid, s.n_requests * policy::kNormHalves * norm_slices_c);
  if (warp == 0 && norm_early) {
    __syncwarp();
    // the item (request, half, slice) of the CTA: cta / s_n by norm_div_slices (shifts, a constant
    // divisor; kNormHalves = 2, indexer_batch_policy.h), no runtime division routine on this issue
    // path
    const int q = policy::norm_div_slices(cta, norm_slices_c);
    norm::norm_item_issue(L.index.x_idx, L.index.input_gamma, L.index.moe_ag, s_input_epoch, q >> 1,
                          q & 1, cta - q * norm_slices_c, norm_slices_c, lane, dyn);
  }
  // the CTAs with a PROJ unit (0 .. free0 - 1) from the call's shape (shared memory), computed
  // where each role uses it (a value live from the entry to the index tail would be spilled to
  // local memory and reloaded at the PROJ, QKFIN and SCORE entries)
  const auto free0_of = [&]() -> int {
    return compute ? proj_call_units(s.n_tokens, policy::proj_splits(s.n_tokens)) : 0;
  };
  // the compact PROJ engine serves calls of at most 64 tokens: none in this segment (N >= 136, the
  // range the entry checks), so only the full-pass engine is built
  static_assert(!proj::proj_compact(m3batch::seg::ThisRange::kNMin),
                "this segment's calls take the full-pass PROJ engine");
  c.bars = un::bar_addrs(&s_unit_bars);
  if (warp >= kConsumerWarps) {
    m3idxtc::setmaxnreg_producer();
    if (tid == kConsumerThreads) {
      // the phase arguments: at once, so that the producers' memory traffic (the PROJ unit's weight
      // pages, which do not depend on NORM; SCORE's first loads) starts with the CTA's static NORM
      // rows instead of behind them -- in every call. The phases barrier also takes thread 0's
      // arrival after the trigger of the dependents.
      phases_of(p, L, s);
      p.qa.kstage = dyn + kQkfinStageOff;
      // the weight ring's barriers (their first users, the PROJ unit's producer and consumer warps,
      // wait the phases barrier below, whose arrive is a release): the full count is the number of
      // producer warps that feed the PROJ pages in this call (one in a one-feeder call, two in
      // another owner-early call -- a fused call --, four otherwise)
      m3idxtc::ring_init_barriers_n(s_ring_bars, one_feeder_call(s)    ? 1
                                                 : owner_early_call(s) ? m3idxtc::kProjPageWarps
                                                                       : kProducerWarps);
      m3idx::mbar_arrive(phases_bar);
    }
    m3idx::mbar_wait(phases_bar, 0u);
    if (warp == kConsumerWarps + 1 && lane == 0 && compute)
      topk::topk_enqueue_unscored(p.ta, s, cta);
    // the PROJ unit's page feed: every producer warp in a call whose owner role does not start at
    // once; warps 0 and 1 in a fused call (owner_early_call: warps 2 and 3 go to the owner tasks;
    // the issuing lanes ptid 0 -- weight pages -- and ptid 32 -- B stages -- lie in those two
    // warps); warp 0 alone in a one-feeder call (below)
    static_assert(m3idxtc::kProjPageWarps == 2 && m3idxtc::kProjPageWarps <= kProducerWarps,
                  "ptid 0 and ptid 32 feed a PROJ unit: producer warps 0 and 1");
    const int free0 = free0_of();
    const bool has_unit = cta < free0;
    // producer warp 0 alone in a one-feeder call (one_feeder_call: ptid 0 issues the weight pages
    // and the B stages -- the gate's acquire and proxy fence on that thread before its image copies
    // -- and warps 1..3 go to the owner tasks)
    if (has_unit && (warp - kConsumerWarps < (one_feeder_call(s) ? 1 : m3idxtc::kProjPageWarps) ||
                     !owner_early_call(s)))
      run_producer_unit<false>(p, s, c, dyn, cta);
    const int pw = warp - kConsumerWarps;
    if (compute && pw == 0 && call_fused(s, lane)) {
      // a fused call: the fused units this CTA claims, their keys and Q images
      // (indexer_batch_fused.cuh fused_loader); a CTA without a PROJ unit or of index >= N claims
      // first behind its QKFIN items (go[1])
      if (lane == 0)
        fused::fused_loader(p.sa, s, score_cta(0u, dyn), has_unit,
                            !has_unit || cta >= fused_units(s.n_tokens));
      __syncwarp();
    } else if (compute && pw == 0) {
      if (lane == 0) {
        // a call with a designated streaming request: its last kStreamDesignatedCtas CTAs take no
        // SCORE unit (the sentinel only), the other `workers` claim the table
        // (policy::score_delegated agrees for both counts: BatchShape::stream_req); every SCORE
        // unit is claimed, none is assigned to a CTA (score_produce)
        const int workers = s.stream_req >= 0 ? kGrid - policy::kStreamDesignatedCtas : kGrid;
        if (cta >= workers)
          score::score_sentinel(
              score_cta(0u, dyn),
              policy::score_delegated(s.n_requests,
                                      policy::score_units_eq(s.score_units, s.score_width), kGrid));
        else
          score::score_produce(p.sa, s, score_cta(0u, dyn), workers, has_unit,
                               [&](int b) { topk::topk_enqueue_request(p.ta, s, b); });
      }
      __syncwarp();
    }
    // in a delegated call the accountant warp (producer warp 3) takes no owner task, so no residual
    // half row (several dependent round trips) runs ahead of the CTA's SCORE ticket arrivals; warps
    // 1 and 2 claim the tasks
    const bool acct_warp =
        compute && pw == kProducerWarps - 1 &&
        policy::score_delegated(s.n_requests, policy::score_units_eq(s.score_units, s.score_width),
                                kGrid);
    // producer warps 1 and 2 arrive on named barrier 2 (the exit arrival's, below) once
    // their last owner claim is taken, before their owner-ticket arrival, so the CTA's exit
    // arrival overlaps that release round trip; warp 3 arrives after its accountant role (below)
    if (receive && pw >= 1)
      owner::owner_tasks_run(p.oa, s, pw, lane, 0u, acct_warp, [&] {
        // warp 3 too when it has no accountant role (a call that is not delegated:
        // score_account then returns at once and touches no claim word or ticket)
        if (pw != kProducerWarps - 1 || !acct_warp)
          named_arrive(2, kProducerWarps * 32);
      });
    if (compute && pw == kProducerWarps - 1) {
      // the accountant of the CTA's SCORE ticket arrivals (indexer_batch_score.cuh score_account)
      // in a delegated call (static_only above: the warp takes no owner task)
      if (lane == 0)
        score::score_account(p.sa, s, score_cta(0u, dyn),
                             [&](int b) { topk::topk_enqueue_request(p.ta, s, b); });
      __syncwarp();
    }
    // the CTA's exit arrival: every producer access to the claim set, the counting tickets and the
    // ready queue precedes it (named barrier 2: warp 0 after its roles, warp 3 of a delegated call
    // after its owner task and accountant role, warps 1..2 -- and warp 3 of a call
    // without the accountant role -- after their last owner claim: their owner-ticket arrivals,
    // which the exit does not reset, may follow it), and the consumers signalled s_exit_go
    // (indexer_batch_topk.cuh: no further claim step) -- in a unit whose hint proved every TOPK
    // unit claimed, so this round trip overlaps the unit's record stores, or at the end of the
    // index work; the call's last arrival resets the claim set (cta_exit) and its counting tickets
    // after the closing barrier (below)
    if (pw == 0) {
      m3idx::producer_sync();
    } else if (!receive || (pw == kProducerWarps - 1 && acct_warp)) {
      // warps 1..2 -- and warp 3 of a call without the accountant role -- arrived after
      // their last owner claim
      named_arrive(2, kProducerWarps * 32);
    }
    if (tid == kConsumerThreads) {
      m3idx::mbar_wait(m3idx::smem_u32(&topk::s_exit_go), 0u);
      s_exit_last =
          cta_exit(at<uint32_t>(L.priv, claim_off(s.n_requests, 0)), priv::kLine / 4) ? 1u : 0u;
    }
  } else {
    // the CTA's NORM items in the launch's register budget (norm_item_staged is also called by the
    // dry pass before the entry barrier), then the consumers' register increase
    if (compute) {
      norm::NormArgs na;
      norm_args_of(na, L, s);
      norm::norm_items(na, s, cta, tid, dyn, norm_early);
    }
    m3idxtc::setmaxnreg_consumer();
    if (compute) {
      if (tid == 0) {
        // every consumer has left its last NORM item (the claim's barrier): PROJ's B stages
        m3idx::mbar_arrive(m3idx::smem_u32(dyn + norm::kNormFreeOff));
        trace(L, cta, kTrNorm);
      }
      // the tensor memory (PROJ, SCORE) after NORM, which uses none
      if (warp == 0)
        m3idxtc::attn::tc_tmem_alloc(m3idxtc::smem_u32(&s_tmem));
      m3idx::consumer_sync();
      m3idxtc::attn::tc_fence_after();
      c.tmem = *reinterpret_cast<volatile uint32_t *>(&s_tmem);
      m3idx::mbar_wait(phases_bar, 0u); // the CTA's Phases is complete
      if (cta < free0_of()) {           // the CTA's PROJ unit
        // consumer warps 6..7 have no role in the PROJ main loop: on a CTA with a Q-tile unit (its
        // QKFIN items start only once the unit is consumed) they run the Q rows' code once dry
        // first (indexer_batch_qkfin.cuh qkfin_rows_dry; shared-memory window only, no barrier; the
        // two-row code every Q item runs, then the K rows' code), then join the unit for its
        // accumulator wait and epilogue
        if (warp >= 6 &&
            proj_unit_decode(cta, policy::proj_splits(s.n_tokens), s.n_tokens).tile < kTcTiles - 1)
          qkfin::qkfin_rows_dry(dyn, warp - 6, lane, false);
        // after the unit's last barrier (the unit's tensor-memory reads, fenced before it, precede
        // SCORE's writes to the same columns; every consumer is done with the ring region): the
        // ring region is SCORE's (no second barrier behind the split ticket's release)
        run_consumer_unit<false>(p, c, dyn, cta, tid, [&] {
          if (tid == 0) {
            m3idx::mbar_arrive(m3idx::smem_u32(dyn + score::kGoOff));
            trace(L, cta, kTrProj);
          }
        });
      }
      // a CTA without a PROJ unit (its first QKFIN items wait for the K tile's splits):
      // consumer warps 6..7 run the rows' code once dry as well (qkfin_rows_dry), then group 1's
      // item (the group's barrier waits for them)
      if (warp >= 6 && cta >= free0_of())
        qkfin::qkfin_rows_dry(dyn, warp - 6, lane);
      qkfin::qkfin_items(p.qa, s, cta, free0_of(), tid);
      if (tid == 0)
        trace(L, cta, kTrQkfin);
      m3idxtc::attn::tc_fence_after();
      score::ScoreCta sc = score_cta(c.tmem, dyn);
      const bool split_call = compute && receive && L.index.idx_lookahead != 0;
      const bool late = call_fused(s, tid & 31)
                            ? fused_tail(p, s, sc, dyn, cta, split_call, tid)
                            : index_tail(p, s, sc, dyn, cta, split_call, receive, tid);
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
    // no further claim step (the index tail is left; every other form takes none): the exit
    // signal, unless a TOPK unit gave it already (indexer_batch_topk.cuh topk_exit_early)
    topk::topk_exit_signal(tid);
  }
  __syncthreads();
  if (warp == 0) {
    // the exit arrival's answer (producer thread kConsumerThreads, before the closing barrier)
    const bool last = s_exit_last != 0u;
    if (lane == 0) {
      if (receive)
        atomicAdd(L.owner.panel_barrier, 1u);
      trace(L, cta, kTrExit);
    }
    // the call's last CTA (every other CTA has left, this one's work is done, so every arrival on
    // and every poll of them is complete): the counting tickets the chain's waits poll -- the NORM
    // xq tickets, the PROJ split tickets, the QKFIN Q tickets, the SCORE tickets -- back to 0 for
    // the next call
    static_assert(m3batch::seg::ThisRange::kBMax <= 32, "one lane of warp 0 per request");
    if (compute && last) {
      uint8_t *pv = L.priv;
      if (lane < s.n_requests) {
        imb_st_relaxed(at<uint32_t>(pv, priv::kHdrTicketXq) + lane, 0u);
        imb_st_relaxed(at<uint32_t>(pv, priv::kHdrTicketQ) + lane, 0u);
        imb_st_relaxed(at<uint32_t>(pv, priv::kHdrTicketScore) + lane, 0u);
        // the call's protocol words of the NORM and QKFIN Q arrivals (no reader within the call;
        // every item of every request of the call has arrived): stamp_x[b] and stamp_q[b] = epoch,
        // one writer (this lane of the call's last CTA), not the tickets' last arrivals
        // (indexer_batch_norm.cuh, indexer_batch_qkfin.cuh)
        imb_st_relaxed(at<uint32_t>(pv, priv::kHdrStampX) + lane, s_epoch);
        imb_st_relaxed(at<uint32_t>(pv, priv::kHdrStampQ) + lane, s_epoch);
      }
#pragma unroll 1
      for (int k = lane; k < kTcTiles * kTcMaxPasses; k += 32)
        imb_st_relaxed(at<uint32_t>(pv, priv::kHdrTicketProj) + k, 0u);
    }
  }
  if ((L.work & kIndexChainIn) != 0)
    pdl_wait();
}

} // namespace body
} // namespace m3idxb
