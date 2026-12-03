#pragma once
// The rank-0 multi-request index kernel: one launch of kGrid CTAs x 384 threads (8 consumer warps,
// 4 producer warps), one CTA per SM. Work flags: kIndexWork computes the index of the launch's
// index layer (`index`: the next layer with lookahead), kOwnerWork collects the current layer's
// attention result (`owner`), kIndexChainIn marks a launch that depends on the preceding MoE.
//
// Entry: warp 0 reads part A of the call's shape (N, B and each slot's past and request id, one
// round trip; traps on a table the plan cannot hold) while thread 32 handles the entry words (the
// private epoch, the slot's epoch and use-count words (receive), the publication ticket
// (compute)); then the entry barrier, behind which thread 0 issues the launch of the dependents
// (every entry store precedes it) and builds the shared phase arguments; after one more CTA
// barrier, producer warp kShapeWarp (warp 11) computes part B of the shape (SCORE / TOPK widths,
// LPT order, unit and key prefixes), its lane 0 puts the TOPK requests without SCORE into the
// ready queue and arrives on the shape-ready mbarrier, which SCORE, TOPK and the loader wait for.
// No register reconfiguration (every warp keeps the launch's registers).
// Consumers (compute): NORM items (then consumer thread 0 arrives on the CTA's NORM-done mbarrier),
// the CTA's PROJ unit (CTAs below 17 S passes; before it the last consumer thread takes the CTA's
// first QKFIN claim), QKFIN items, the CTA's SCORE pipe (two consumer groups, until both
// sentinels), then TOPK units from the ready queue until every TOPK unit of the call is claimed; in
// a split call (lookahead index + owner) a CTA outside the k(B, context sum) late CTAs may leave
// earlier (may_leave; at group width once neither of its groups runs a unit: kTopkBusyOff), so that
// the MoE kernel, launched at the entry trigger, takes its SM; then (receive) they join the owner
// table unless it is claimed out. In a split call whose group-width TOPK units fit one wave, group
// 1 of each late CTA that is not a TOPK pilot is a reserve group: it takes its first ticket only
// once every TOPK unit is enqueued or claimed (topk_reserve_wait).
// Producers: warp 0 feeds the CTA's PROJ unit (lane 0 the first kRingSlots weight pages at the
// entry -- the later pages are issued by the consumers' retire lane, un::AFeed -- and, behind the
// NORM-done mbarrier, lane 1 the B stages, behind the pass's xq tickets: norm_pass_ready polls each
// request's ticket to its NORM item count; stamp_x is written only later, by the request's K-head
// QKFIN item, and is read by no phase of the call), then is the CTA's SCORE loader, then
// joins the owner table (receive) unless it is claimed out; warps 1..3 run owner tasks (receive):
// in calls with index work behind the shape-ready mbarrier and then either the CTA's SCORE
// pipe-ready mbarrier (consumer thread 0 arrives on it once the CTA's PROJ unit is consumed, or
// right after the NORM items in a CTA without a unit) or, in a call with policy::owner_early, the
// NORM-done mbarrier and, on a CTA with a PROJ unit, the PROJ-gate mbarrier (the unit's B-stage
// filler arrives once its pass's xq tickets (NORM readiness) are acquired); from the entry in
// owner-only calls.
// Warp 1 first reads the ACK words; in a call with the SCORE ticket helper (never owner_early) its
// lane 0 is the CTA's helper behind the pipe-ready mbarrier until both consumer groups' last posts
// (the CTA's SCORE end), so in such a call it takes no static owner task (owner_static_warps):
// no owner task (an X-ready arrival, the owner stamp the exit rule waits for) is held for a warp
// busy elsewhere; it claims tasks once its helper role is over.
// No phase waits for a later phase, every CTA is resident, so the waits (stamps, tickets, the
// ready queue, records of other ranks) always resolve.
// Exit: a CTA barrier, the call's claim set reset by the last CTA (cta_exit), the panel barrier
// arrival (receive), then the grid wait of every thread (kIndexChainIn).
// Shared memory: the op scratch serves PROJ (B stages), then SCORE and TOPK in turn;
// their barriers are static, and a TOPK unit invalidates SCORE's staged Q image. Generic accesses
// before a bulk copy into the same bytes: the accessing threads' fence.proxy.async.shared::cta,
// then a barrier to the copying thread (NORM's (1 + gamma) table before the PROJ B stages; the
// consumer warps before the TOPK entry barrier and before each compact row's staging).
#include "indexer_batch_launch.h"
#include "indexer_batch_norm.cuh"
#include "indexer_batch_owner.cuh"
#include "indexer_batch_proj.cuh"
#include "indexer_batch_qkfin.cuh"
#include "indexer_batch_score.cuh"
#include "indexer_batch_topk.cuh"
#include "indexer_topk_cta.cuh"

namespace m3idxb {

namespace body {

namespace un = m3idxtc::attn::unit;
namespace ug = m3idxtc::unit_geom;
static_assert(m3idxtc::attn::kTcTmemCols >= score::kTmemCols,
              "one allocation serves PROJ and SCORE");
static_assert(score::kPipeOpSlots * score::kUnitSlotBytes <= ug::kBStageEnd,
              "SCORE's op-scratch slots lie in PROJ's B stages, below its barriers");
static_assert(ug::kScratchEnd <= norm::kLaXchOff &&
                  score::kPipeOpSlots * score::kUnitSlotBytes <= norm::kLaXchOff &&
                  topk::kFineStageOff + topk::kFineCompactTokBytes <= norm::kLaXchOff &&
                  topkc::kFineStageOff + topkc::kFineCompactTokBytes <= norm::kLaXchOff,
              "the lookahead NORM exchange lies above PROJ's, SCORE's and TOPK's op scratch");
// PROJ's promotion barriers (op scratch kPromoteBarOff) lie inside the lookahead NORM items'
// staging rows and inside the CTA-width TOPK scratch: a CTA with a PROJ unit initializes them after
// its NORM items (proj::proj_init_promote) and invalidates them after its pass
// (proj::proj_consume_unit), so no phase writes the memory of a valid mbarrier object
static_assert(policy::SegRange::kNMin > un::kCompactTokens &&
                  ug::kPromoteBarOff < topkc::kScratchEnd &&
                  ug::kPromoteBarOff + un::kPromoteBarBytes <= norm::kLaXchOff,
              "the promotion barriers: valid from the end of NORM to the end of the PROJ pass");
// The K-head QKFIN items' row exchange (qkfin::kKRowXchBytes, 2 KiB): the op scratch at the unit
// layout's window at kStagingOff, which no PROJ pass writes; QKFIN runs
// on the consumer warps after their NORM items and PROJ unit and before their SCORE pipe and TOPK
// units, and the only other writer of the op scratch meanwhile, the SCORE loader, fills the slots
// below kPipeOpSlots x kUnitSlotBytes; the region lies outside the CTA-width TOPK's bulk-copied key
// and fine stages (its later generic words there need no proxy fence)
constexpr uint32_t kKRowXchOff = ug::kStagingOff;
static_assert(policy::SegRange::kNMin > un::kCompactTokens &&
                  kKRowXchOff >= score::kPipeOpSlots * score::kUnitSlotBytes &&
                  kKRowXchOff >= ug::kPromoteBarOff + 32u &&
                  kKRowXchOff >= uint32_t(topkc::kMaxBlocks) * 4u &&
                  kKRowXchOff >= topk::kGroupScratchBytes &&
                  kKRowXchOff + qkfin::kKRowXchBytes <= topkc::kFineStageOff &&
                  kKRowXchOff + qkfin::kKRowXchBytes <= ug::kScratchEnd && kKRowXchOff % 16u == 0u,
              "the K-head items' row exchange: unused op scratch during QKFIN");
static_assert(topk::kGroupScratchBytes <= score::kPipeFull,
              "TOPK group 1's scratch (ring region, from its start) lies below the SCORE pipe's "
              "barriers, words and mailbox");

__shared__ __align__(8) uint64_t s_ring_bars[2 * m3idxtc::kRingSlots];
__shared__ __align__(8) un::Bars s_unit_bars;
__shared__ __align__(8) uint64_t s_score_bars[3];
__shared__ __align__(8) uint64_t s_topk_bar; // the CTA-width TOPK's mbarrier (topk_group = 0)
// the lookahead NORM items' row copies (norm::la_row_copy; count norm::kLaRowArrivals, one phase
// per item)
__shared__ __align__(8) uint64_t s_norm_rows_bar;
// the first QKFIN claim of a CTA with a PROJ unit (raw claim value; written by the last consumer
// thread before the unit, read by the consumers after the consumer barrier that ends the unit)
__shared__ int s_qkfin_pre;
__shared__ uint32_t s_tmem;
__shared__ BatchShape s_shape;
__shared__ uint32_t s_epoch, s_slot_epoch, s_input_epoch, s_pub;

__device__ __forceinline__ void pdl_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;" ::: "memory"); }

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

template <class T> __device__ __forceinline__ T *at(uint8_t *priv, size_t off) {
  return reinterpret_cast<T *>(priv + off);
}

// The phase arguments of the call from the launch and the entry words.
struct Phases;
// the shared copy of the phase arguments: op scratch above the joining warps' owner slabs (no
// phase touches the op scratch beyond them)
constexpr uint32_t kPhasesOff = owner::kJoinSlabOff + owner::kJoinSlabs * owner::kJoinSlabBytes;
struct Phases {
  norm::NormArgs na;
  proj::ProjParams pp;
  qkfin::QkfinArgs qa;
  score::ScoreArgs sa;
  topk::TopkArgs ta;
  owner::OwnerArgs oa;
};
static_assert(kPhasesOff % 16u == 0u && kPhasesOff + sizeof(Phases) <= m3ia::kOpScratchBytes,
              "the shared phase arguments fit the op scratch above the owner slabs");
// the shape-ready mbarrier (count 1: producer warp kShapeWarp's lane 0 once part B of the call's
// shape is stored): op scratch right above the shared phase arguments (no phase touches it)
constexpr uint32_t kShapeBarOff = (kPhasesOff + uint32_t(sizeof(Phases)) + 7u) & ~7u;
static_assert(kShapeBarOff + 8u <= m3ia::kOpScratchBytes,
              "the shape-ready barrier lies in the op scratch above every phase's layout");
// the owner table's claimed-out flag of the CTA (owner_tasks_loop: set by atomic exchange when a
// warp's claim reaches the table's end; zeroed by thread 0 behind the entry barrier, read by the
// joining warps): the word above the NORM-done barrier
// the NORM-done mbarrier (count 1: consumer thread 0 once the CTA's NORM items are over): the PROJ
// ring warp starts its weight-page stream behind it, so that the NORM rows on the chain's critical
// path have the memory system first; the owner warps start behind the SCORE pipe-ready barrier
// (after the CTA's PROJ unit) in calls with index work
constexpr uint32_t kNormBarOff = kShapeBarOff + 8u;
static_assert(
    kNormBarOff + 8u <= m3ia::kOpScratchBytes,
    "the shape-ready and NORM-done barriers lie in the op scratch above every phase's layout");
constexpr uint32_t kOwnerOutOff = kNormBarOff + 8u;
static_assert(kOwnerOutOff + 4u <= m3ia::kOpScratchBytes,
              "the owner claimed-out flag lies in the op scratch above every phase's layout");
// the PROJ-gate mbarrier (count 1, one phase per call; a CTA with a PROJ unit: the unit's B-stage
// filler arrives once its pass's xq tickets (NORM readiness) are acquired, run_producer_unit): the
// owner warps of a call with policy::owner_early start their tasks behind it on such a CTA, so that
// their row loads follow the call's NORM rows instead of competing with the NORM items still
// running on other CTAs (the static shared memory is full: op scratch, above the owner claimed-out
// flag)
constexpr uint32_t kGateBarOff = kOwnerOutOff + 8u;
static_assert(kGateBarOff % 8u == 0u && kGateBarOff + 8u <= m3ia::kOpScratchBytes,
              "the PROJ-gate barrier lies in the op scratch above every phase's layout");
// the TOPK groups' busy words (op scratch, word g: group g's thread 0 sets it while the group runs
// a TOPK unit and clears it after; zeroed by thread 0 behind the entry barrier): at group width a
// group of a non-late CTA with nothing to claim leaves its loop only once the other group of its
// CTA runs no unit either (the CTA stays resident until then anyway), so that the units enqueued
// meanwhile are claimed there instead of waiting for a late CTA; the CTA's exit is not delayed
// beyond a unit it runs
constexpr uint32_t kTopkBusyOff = kGateBarOff + 8u;
static_assert(kTopkBusyOff % 8u == 0u && kTopkBusyOff + 8u <= m3ia::kOpScratchBytes,
              "the TOPK groups' busy words lie in the op scratch above every phase's layout");
// the inverse of the shape's LPT permutation (byte b = the LPT position of request b; written by
// producer warp kShapeWarp with part B of the shape, before its shape-ready arrival, read by the
// TOPK enqueues of SCORE completions behind that barrier): the op scratch's tail, above the TOPK
// busy words (the static shared memory is full)
constexpr uint32_t kLptInvOff = (kTopkBusyOff + 8u + 15u) & ~15u;
static_assert(kLptInvOff + uint32_t(kMaxB) <= m3ia::kOpScratchBytes,
              "the LPT inverse lies in the op scratch above every phase's layout");
__device__ __forceinline__ int lpt_pos_of(const uint8_t *dyn, int b) {
  return int(dyn[kLptInvOff + uint32_t(b)]);
}
// the CTA's SCORE-done mbarrier (count 1, one phase per call; initialised by thread 0 before the
// entry barrier): consumer thread 0 arrives on it in index_tail right behind the consumer barrier
// that ends both consumer groups' SCORE (every consumer thread's proxy fence precedes that
// barrier); the producer warps' TOPK group (group width, producer_topk_group) waits for it before
// its first access of its scratch, the SCORE pipe's Q-image and unit-slot bytes of the ring region
// (the static shared memory is full: op scratch, above the LPT inverse)
constexpr uint32_t kScoreDoneBarOff = (kLptInvOff + uint32_t(kMaxB) + 7u) & ~7u;
static_assert(kScoreDoneBarOff % 8u == 0u && kScoreDoneBarOff + 8u <= m3ia::kOpScratchBytes,
              "the SCORE-done barrier lies in the op scratch above every phase's layout");
// TOPK group 2 (the producer warps, group width): its scratch is the ring region's bytes right
// above group 1's, below the SCORE pipe's barriers, words and mailbox (kPipeFull), 1 KiB aligned as
// group 1's (the fine stage's alignment)
constexpr uint32_t kTopkG2Off = m3ia::kOpScratchBytes + topk::kGroupScratchBytes;
static_assert(2u * topk::kGroupScratchBytes <= score::kPipeFull &&
                  topk::kGroupScratchBytes % 1024u == 0u && m3ia::kOpScratchBytes % 1024u == 0u,
              "TOPK group 2's scratch lies in the ring region above group 1's, below the SCORE "
              "pipe's barriers, words and mailbox");
// The SCORE loader's late dry run of the small-row coder (topkc::topk_small_row_warm) takes the
// loader's own owner join slab: one warp's 132 slots fit it.
static_assert(topkc::kSmallSlotsBytes <= owner::kJoinSlabBytes && owner::kJoinSlabOff % 16u == 0u &&
                  owner::kJoinSlabBytes % 16u == 0u,
              "the loader's dry small-row slots fit its owner join slab");
// the producer warp that computes part B of the shape behind the entry barrier (not the PROJ ring
// warp, which feeds the CTA's PROJ unit behind the NORM-done barrier and then is the SCORE loader)
constexpr int kShapeWarp = kConsumerWarps + kProducerWarps - 1;
static_assert(kShapeWarp - kConsumerWarps >= m3idxtc::kRingProducerWarps,
              "the shape warp is not a PROJ ring warp");
// The phase arguments that depend only on the launch (pointers, plan constants): built by one idle
// thread before the entry barrier, while warp 0 reads the request table and thread 32 the entry
// words (the shared block is published by the entry barriers).
__device__ __forceinline__ void phases_static(Phases &p, const IndexerBatchLaunch &L) {
  uint8_t *pv = L.priv;
  const PrivLayout lay = priv_layout(L.batch);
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
  p.na.lookahead = ix.idx_lookahead;
  // PROJ
  p.pp.pages = L.proj_pages;
  p.pp.img_codes = p.na.img_codes;
  p.pp.img_scales = p.na.img_scales;
  p.pp.part = L.batch.proj_partial_scratch;
  p.pp.ticket = at<uint32_t>(pv, priv::kHdrTicketProj);
  p.pp.stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
  // QKFIN
  p.qa.part = p.pp.part;
  p.qa.stamp_tp = p.pp.stamp_tp;
  p.qa.ticket_x = p.na.ticket_x;
  p.qa.stamp_x = p.na.stamp_x;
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
  for (int r = 0; r < m3ia::kWorld; ++r)
    p.ta.sel[r] = L.sel[r];
  p.ta.acks = L.acks;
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
}

// The phase arguments of the call: the claim words of its request count, the epochs, the
// publication, N and the split count (thread 0 behind the entry barrier).
__device__ __forceinline__ void phases_call(Phases &p, const IndexerBatchLaunch &L,
                                            const BatchShape &s) {
  uint8_t *pv = L.priv;
  uint32_t *claims = at<uint32_t>(pv, claim_off(s.n_requests, 0));
  constexpr int kLineWords = int(priv::kLine / 4);
  const uint32_t epoch = s_epoch;
  p.na.claim = claims + priv::kClaimNorm * kLineWords;
  p.na.epoch = epoch;
  p.na.input_epoch = s_input_epoch;
  p.pp.epoch = epoch;
  p.pp.n_tokens = s.n_tokens;
  p.pp.splits = policy::proj_splits(s.n_tokens);
  p.qa.splits = p.pp.splits;
  p.qa.claim = claims + priv::kClaimQkfin * kLineWords;
  p.qa.epoch = epoch;
  p.sa.claim = claims + priv::kClaimScore * kLineWords;
  p.sa.epoch = epoch;
  p.ta.head = claims + priv::kClaimTopkHead * kLineWords;
  p.ta.tail = claims + priv::kClaimTopkTail * kLineWords;
  p.ta.pub = s_pub;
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
                                          bool receive, uint8_t *gscratch, int gtid,
                                          const volatile uint32_t *sib_busy) {
  // per TOPK group (the group's thread 0 decides, its 128 threads take the answer behind the
  // group barrier; the CTA leaves once both groups have left their loops); sib_busy: the other
  // group's busy word (kTopkBusyOff), a group stays while the other one runs a unit
  int &s_leave = *topk::ctl_word(gscratch, topk::kCtlLeave);
  if (gtid == 0) {
    // (the other group of the CTA still runs a unit: stay, the CTA is resident until it ends)
    bool ok = *sib_busy == 0u;
    ok = ok && (!receive || m3idx::ld_acquire_gpu(p.oa.stamp_owner) == p.oa.epoch);
    if (ok) {
      const uint32_t head = imb_ld_relaxed(p.ta.head);
      const int64_t left = int64_t(s.topk_units) -
                           int64_t(head < uint32_t(s.topk_units) ? head : uint32_t(s.topk_units));
      ok = left * policy::kTopkFixedNs <= int64_t(k_late) * policy::moe_window_ns(s.n_requests);
    }
    s_leave = ok;
  }
  topk::consumer_sync();
  const bool leave = s_leave != 0;
  topk::consumer_sync();
  return leave;
}

// The exit rule at CTA width (topk_group = 0): thread 0 decides, the 256 consumers take the answer.
__device__ __forceinline__ bool may_leave_cta(const Phases &p, const BatchShape &s, int k_late,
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

// The reserve group's wait (index_tail, thread 0 of the group): relaxed polls until every TOPK unit
// of the call is enqueued (tail >= total) or claimed (head >= total); out of line, so that the
// index loop's code around it stays as it is.
__device__ __noinline__ void topk_reserve_wait(const uint32_t *head, const uint32_t *tail,
                                               uint32_t total) {
#pragma unroll 1
  while (imb_ld_relaxed(tail) < total && imb_ld_relaxed(head) < total)
    __nanosleep(32);
}

// Every TOPK pilot (score::score_pilots: at most kTokensPerRequest of the grid's last CTAs) is one
// of the k late CTAs of every split call of the segment (k = policy::late_ctas(B, context sum)) and
// of every other call form (all CTAs stay), so a pilot that waits for TOPK units never has to
// leave.
__host__ __device__ constexpr bool pilots_are_late() {
  for (int B = policy::SegRange::kBMin; B <= policy::SegRange::kBMax; ++B)
    for (int r = 0; r < 3; ++r) {
      const int64_t cs = r == 0 ? int64_t(0) : r == 1 ? (int64_t(1) << 19) : (int64_t(1) << 21);
      if (policy::late_ctas(B, cs) < kTokensPerRequest)
        return false;
    }
  return true;
}
static_assert(pilots_are_late(), "every TOPK pilot is a late CTA");

// Consumers after their PROJ unit and the QKFIN table: the CTA's SCORE pipe first (units issued by
// the CTA's loader warp; a CTA never holds claimed SCORE units while it runs a TOPK unit), then
// TOPK units, until every TOPK unit of the call is claimed or the exit rule lets the CTA leave
// (only once the pipe has delivered its sentinel: SCORE is claimed out). The ticket of the last
// SCORE unit is evaluated before the CTA waits for a slot or leaves SCORE.
__device__ __forceinline__ bool index_tail(const Phases &p, const BatchShape &s,
                                           score::ScoreCta &sc, uint8_t *dyn, int cta, bool split,
                                           bool receive, int tid) {
  uint32_t topk_parity = 0u;
  bool score_empty = s.score_units == 0;
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  const bool late = cta >= kGrid - k_late;
  int ticket = -1; // thread 0: the CTA's pending ready-queue ticket
  bool has_ticket = false;
  topk::TopkPre tpre{0u, 0u, 0u, 0};
  score::ScoreRow rows[2]{};
  const auto done = [&](int b) { topk::topk_enqueue_request_pos(p.ta, s, b, lpt_pos_of(dyn, b)); };
  // the loader may claim beyond its first unit from now on
  if (tid == 0)
    m3idx::sts_u32(sc.pipe_s + score::kPipeFlag, 1u);
  if (!score_empty) {
    // the two consumer groups take the pipe's items in turn until their sentinels
    const bool leader = (tid & (score::kGroupThreads - 1)) == score::lead_gtid(tid >> 7);
#pragma unroll 1
    for (;;) {
      if (score::pipe_unit_g(p.sa, s, sc, rows, tid, done) < 0)
        break;
    }
    if (leader)
      score::score_resolve(p.sa, s, sc, done);
    score_empty = true;
    // TOPK at group width: thread 0 of a group that is not the reserve group takes the group's
    // first ticket now, at its SCORE end, so that the ticket's round trips (head / tail, then the
    // atomicAdd on head) overlap the wait for the CTA's other group and the barriers below; only
    // when a unit is claimable (head < tail and head < the call's units: the claim rule of
    // topk_claim, whose pending-ticket path reads the ticket's entry after the barriers). A ticket
    // beyond the units is dropped (the claim step answers all claimed from head). Group- and
    // call-uniform condition (the reserve rule of the group loop below); no scratch word written.
    if (s.topk_group && (tid & (score::kGroupThreads - 1)) == 0) {
      const int g0 = tid >> 7;
      const bool rsv = split && late && g0 == 1 && cta < kGrid - score::score_pilots(s) &&
                       policy::score_lead_last_add(s.topk_units, kGrid);
      if (!rsv) {
        const uint32_t total = uint32_t(s.topk_units);
        const uint32_t h = m3idx::ld_relaxed_gpu(p.ta.head);
        const uint32_t tl = m3idx::ld_relaxed_gpu(p.ta.tail);
        if (h < total && h < tl) {
          // the entry of position h read in the atomic's round trip (topk_claim's rule: used by the
          // first claim step as the prefetched entry only when the ticket returned is h)
          const uint32_t eg = m3idx::ld_relaxed_gpu(p.ta.ready + h);
          const uint32_t tk = atomicAdd(p.ta.head, 1u);
          if (tk < total) {
            ticket = int(tk);
            if (tk == h) {
              tpre.e = eg;
              tpre.valid = 2;
            }
          }
        }
      }
    }
  }
  // both groups' SCORE is over (or the call has none): the TOPK scratch is free. Every consumer
  // thread's proxy fence precedes the barrier: the TOPK compact rows' bulk copies overwrite bytes
  // of the op scratch and the ring region that the consumer warps accessed generically in the
  // earlier phases (the producer warps write those bytes only by bulk copies; their generic words,
  // the owner slabs, the barriers, the phase arguments and the SCORE pipe's words, lie above every
  // TOPK scratch)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  m3idx::consumer_sync();
  // the producer warps' TOPK group (group width) starts behind this arrival: every consumer
  // thread's SCORE accesses of the ring region (the staging's loads of the unit slots and Q images)
  // and its proxy fence precede the barrier above (unconditional in every call with index work:
  // one phase per call)
  if (tid == 0)
    m3idx::mbar_arrive(m3idx::smem_u32(dyn + kScoreDoneBarOff));
  // the CTA's SCORE is over (every group's tensor-memory loads retired, tcgen05.wait::ld, and
  // fenced with tcgen05.fence::before_thread_sync before its last barrier; the CTA's PROJ unit
  // long before): warp 0 releases the CTA's tensor memory here, behind the barrier above, instead
  // of after the TOPK loop (TOPK issues no tcgen05 instruction), so that the release is off the
  // exit path of the CTA that runs the call's last TOPK unit
  if ((tid >> 5) == 0) {
    m3idxtc::attn::tc_fence_after();
    m3idxtc::attn::tc_tmem_dealloc(sc.tmem);
  }
  if (!s.topk_group) {
    // TOPK at CTA width (at most one CTA-width unit per worker): all eight consumer warps run one
    // unit at a time in the op scratch (topkc); the claim and exit rules are the groups', per CTA.
    // A TOPK pilot of a table whose LPT-first request has streaming rows (CTA-uniform), idle
    // before its first unit (nothing claimable, no pending ticket), runs the streaming select once
    // dry (a synthetic row of that request's last row length computed in registers: no global
    // access; the op scratch is the TOPK scratch), so that the streaming rows it waits for run
    // with the select's code in the SM's instruction cache
    bool warm = s.score_units > 0 && cta >= kGrid - score::score_pilots(s) &&
                s.score_units >= score::kEarlyClaimPerWorker * kGrid &&
                request_any_long(s.past[s.lpt[0]]);
#pragma unroll 1
    for (;;) {
      const int u = topkc::topk_claim(p.ta, s, ticket, has_ticket, tpre, tid);
      if (u >= 0) {
        warm = false;
        topkc::topk_unit_run(p.ta, s, u, dyn, m3idx::smem_u32(&s_topk_bar), topk_parity, tid);
        continue;
      }
      if (u == topkc::kTopkAllClaimed)
        break;
      if (!late && !has_ticket && may_leave_cta(p, s, k_late, receive, tid))
        break;
      if (warm && !has_ticket) {
        warm = false;
        topkc::topk_select_streaming(
            nullptr, nullptr, token_blocks(s.past[s.lpt[0]], kTokensPerRequest - 1),
            p.ta.force_begin, p.ta.force_end, dyn, tid, tid & 31, tid >> 5, true);
        continue;
      }
      __nanosleep(32);
    }
  } else {
    // TOPK: the two consumer groups (warps 4 g .. 4 g + 3) claim and run units on their own, two
    // units in flight per CTA; group g's scratch, control words and mbarrier lie in its own region
    // of the dynamic shared memory. Each group keeps the claim rule (a ticket only while
    // head < tail) and the exit rule; the CTA leaves once both groups have left.
    const int g = tid >> 7, gtid = tid & (topk::kConsumerThreads - 1);
    uint8_t *gscratch = topk::group_scratch(dyn, g);
    if (gtid == 0)
      topk::topk_group_init(gscratch);
    topk::consumer_sync();
    const uint32_t gbar = topk::topk_group_bar(gscratch);
    volatile uint32_t *busy_w = reinterpret_cast<volatile uint32_t *>(dyn + kTopkBusyOff);
    // The reserve group: group 1 of a late CTA that is not a TOPK pilot, in a split call whose TOPK
    // units fit one wave of the grid's TOPK groups (policy::score_lead_last_add: at most
    // kTopkGroupsPerWorker kGrid units: the two consumer groups and the producer warps' group of
    // every CTA).
    // Before its first claim step its thread 0 waits until every TOPK unit of the call is enqueued
    // (tail >= the unit count: the last request's SCORE has completed) or claimed (head >= the
    // unit count), relaxed polls of the two queue words (no value is consumed: the claim step
    // reads them again); then the group claims as every group does. In such a call the units of
    // the requests whose SCORE completes last are enqueued at the SCORE phase's end, when the
    // non-late CTAs that found nothing to claim have left and the late CTAs' other groups run the
    // earlier requests' units: the reserve groups are free for them. The CTA set and the exit
    // rule are unchanged (a late CTA stays until every unit is claimed anyway); the decision is
    // call- and group-uniform. Liveness: every SCORE unit has a worker, so the last request's
    // SCORE completes and enqueues its units (tail reaches the unit count) without this group.
    const bool reserve = split && late && g == 1 && cta < kGrid - score::score_pilots(s) &&
                         policy::score_lead_last_add(s.topk_units, kGrid);
    if (reserve) {
      if (gtid == 0)
        topk_reserve_wait(p.ta.head, p.ta.tail, uint32_t(s.topk_units));
      topk::consumer_sync();
    }
#pragma unroll 1
    for (;;) {
      const int u = topk::topk_claim(p.ta, s, ticket, has_ticket, tpre, gscratch, gtid);
      if (u >= 0) {
        if (gtid == 0)
          busy_w[g] = 1u;
        topk::topk_unit_run(p.ta, s, u, gscratch, gbar, topk_parity, gtid);
        if (gtid == 0)
          busy_w[g] = 0u;
        continue;
      }
      if (u == topk::kTopkAllClaimed)
        break;
      if (!late && !has_ticket &&
          may_leave(p, s, k_late, receive, gscratch, gtid, busy_w + (1 - g)))
        break;
      __nanosleep(32);
    }
  }
  if ((tid & (score::kGroupThreads - 1)) == score::lead_gtid(tid >> 7))
    score::score_resolve(p.sa, s, sc, done);
  return late;
}

// The producer warps (warps 8 .. 11) as TOPK group 2 of a group-width call (s.topk_group), once
// each warp's roles (the PROJ feed, the SCORE loader, the ticket helper, the owner tasks: the owner
// table is claimed out when they return) are over and the CTA's SCORE has ended (the SCORE-done
// barrier: both consumer groups have passed their sentinels, so every bulk copy the loader issued
// into the pipe's Q images and unit slots has landed and been read, and every consumer thread's
// generic accesses of those bytes are fenced, fence.proxy.async.shared::cta, before the arrival).
// The group's scratch, control words and mbarrier: the ring region's bytes above group 1's
// (kTopkG2Off), the Q images' and unit slots' bytes, below the pipe's barriers, words and mailbox;
// its barrier is named barrier 3 + 2 = 5 (topk::consumer_sync: 3 + thread / 128, 128 threads), its
// thread index tid & 127. The claim rule and the exit rule are the consumer groups' (a late CTA's
// group, and every group of the other call forms, stays until every TOPK unit is claimed; another
// group with nothing to claim and no pending ticket leaves by the same may_leave test, while
// neither consumer group of its CTA runs a unit); no reserve role, no ticket taken ahead.
// Liveness: the SCORE-done arrival is unconditional in every call with index work (index_tail);
// the consumers' SCORE end waits only for the CTA's loader (whose sentinels precede the producer
// warps' arrival here) and, in helper calls, the ticket helper (whose role precedes it as well);
// a TOPK unit waits only for SCORE completions (through the ready queue) and the ACK words.
__device__ __forceinline__ bool may_leave_g2(const Phases &p, const BatchShape &s, int k_late,
                                             bool receive, uint8_t *gscratch, int gtid,
                                             const volatile uint32_t *busy_w) {
  int &s_leave = *topk::ctl_word(gscratch, topk::kCtlLeave);
  if (gtid == 0) {
    bool ok = busy_w[0] == 0u && busy_w[1] == 0u;
    ok = ok && (!receive || m3idx::ld_acquire_gpu(p.oa.stamp_owner) == p.oa.epoch);
    if (ok) {
      const uint32_t head = imb_ld_relaxed(p.ta.head);
      const int64_t left = int64_t(s.topk_units) -
                           int64_t(head < uint32_t(s.topk_units) ? head : uint32_t(s.topk_units));
      ok = left * policy::kTopkFixedNs <= int64_t(k_late) * policy::moe_window_ns(s.n_requests);
    }
    s_leave = ok;
  }
  topk::consumer_sync();
  const bool leave = s_leave != 0;
  topk::consumer_sync();
  return leave;
}
__device__ __forceinline__ void producer_topk_group(const Phases &p, const BatchShape &s,
                                                    uint8_t *dyn, int cta, bool split, bool receive,
                                                    int tid) {
  const int gtid = tid & (topk::kConsumerThreads - 1);
  uint8_t *gscratch = dyn + kTopkG2Off;
  m3idx::mbar_wait(m3idx::smem_u32(dyn + kScoreDoneBarOff), 0u);
  if (gtid == 0)
    topk::topk_group_init(gscratch);
  topk::consumer_sync();
  const uint32_t gbar = topk::topk_group_bar(gscratch);
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  const bool late = cta >= kGrid - k_late;
  const volatile uint32_t *busy_w = reinterpret_cast<const volatile uint32_t *>(dyn + kTopkBusyOff);
  uint32_t topk_parity = 0u;
  int ticket = -1;
  bool has_ticket = false;
  topk::TopkPre tpre{0u, 0u, 0u, 0};
#pragma unroll 1
  for (;;) {
    const int u = topk::topk_claim(p.ta, s, ticket, has_ticket, tpre, gscratch, gtid);
    if (u >= 0) {
      topk::topk_unit_run(p.ta, s, u, gscratch, gbar, topk_parity, gtid);
      continue;
    }
    if (u == topk::kTopkAllClaimed)
      break;
    if (!late && !has_ticket && may_leave_g2(p, s, k_late, receive, gscratch, gtid, busy_w))
      break;
    __nanosleep(32);
  }
}

__device__ __forceinline__ void run_producer_unit(const Phases &p, const BatchShape &s,
                                                  proj::ProjCta &c, uint8_t *dyn, int cta,
                                                  m3idxtc::Producer &prod) {
  un::UnitBState bs{0u};
  const uint32_t *ticket_x = p.na.ticket_x;
  const int B = s.n_requests;
  const uint32_t items = uint32_t(norm::norm_items_per_request(p.na.lookahead != 0, B));
  const uint32_t gate_bar = m3idx::smem_u32(dyn + kGateBarOff);
  proj::proj_produce_unit(p.pp, prod, bs, c, cta, [&](int pass) {
    norm::norm_pass_ready(ticket_x, items, pass, B);
    un::operand_fence();
    // the CTA's PROJ gate has passed (the owner_early warps' start, below)
    m3idx::mbar_arrive(gate_bar);
  });
}
__device__ __forceinline__ void run_consumer_unit(const Phases &p, proj::ProjCta &c, uint8_t *dyn,
                                                  int cta, int tid) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Consumer cons{ring, 0u};
  un::UnitCState cs{0u, 0u};
  uint32_t chunk = 0;
  // consumer warps 4 and 5 have no mainloop role: they run the QKFIN Q-row coder once dry (no
  // tensor loads, no stores: qkfin_q_rows_warm), so that the CTA's QKFIN items after the unit find
  // its instructions in the SM's instruction cache
  const auto warm = [&](int w, int ln) { qkfin::qkfin_q_rows_warm(p.qa, w, ln); };
  proj::proj_consume_unit(p.pp, cons, cs, chunk, c, cta, tid, warm);
}

// All 384 threads of a CTA.
__device__ __forceinline__ void run(const IndexerBatchLaunch &L, uint8_t *dyn) {
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const bool compute = (L.work & kIndexWork) != 0, receive = (L.work & kOwnerWork) != 0;
  proj::ProjCta c{};
  c.bstage_s = m3idxtc::smem_u32(dyn + un::kBStageOff);
  c.pbar_s = m3idxtc::smem_u32(dyn + ug::kPromoteBarOff);
  // part A of the call's shape (request table, N, B, slots, the capacity checks); part B
  // (SCORE / TOPK widths, LPT order, prefixes) follows behind the entry barrier on warp kShapeWarp
  if (warp == 0)
    batch_shape_load_warp_a(s_shape, L.batch, lane);
  // warp 3 (no entry role): value-free L2 prefetches of the private arena's per-call words -- the
  // header from the NORM tickets to the TOPK path words (tickets, stamps, the ready queue) and the
  // claim sets of every request count of the instance's range -- one 128-B line per CTA and
  // pass (CTA c: lines c, c + kGrid, ...): words of this kernel that earlier calls wrote and reset
  // (no acquire is needed to read them, and no value is read here), first touched by the chain's
  // ticket atomics, stamp releases and claims, which then find them in L2 (cold at the call's
  // start) instead of going to HBM on the critical path
  if (warp == 3 && lane == 0) {
    constexpr size_t kHdrLo = priv::kHdrTicketXq, kHdrHi = priv::kHdrPathWord + size_t(kNCap) * 4;
    constexpr int kHdrLines = int((kHdrHi - kHdrLo + priv::kLine - 1) / priv::kLine);
    constexpr int kRangeBs = policy::SegRange::kBMax - policy::SegRange::kBMin + 1;
    constexpr int kClaimLines = kRangeBs * priv::kClaimWords;
    static_assert(priv::kClaimSetBytes == size_t(priv::kClaimWords) * priv::kLine,
                  "a claim set is kClaimWords lines");
#pragma unroll 1
    for (int i = cta; i < kHdrLines + kClaimLines; i += kGrid) {
      const size_t off =
          i < kHdrLines ? kHdrLo + size_t(i) * priv::kLine
                        : claim_off(policy::SegRange::kBMin + (i - kHdrLines) / priv::kClaimWords,
                                    (i - kHdrLines) % priv::kClaimWords);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(L.priv + off) : "memory");
    }
  }
  // warp 3, lane 2 of CTA 0: the value-free L2 prefetch of the input gamma (a layer constant that
  // every lookahead NORM item reads for its (1 + gamma) table; the four-warp items' calls also
  // prefetch it in norm_prefetch_rows_l2)
  if (warp == 3 && lane == 2 && cta == 0 && L.index.idx_lookahead != 0 &&
      L.index.input_gamma != nullptr)
    m3idx::prefetch_l2_bulk(L.index.input_gamma, uint32_t(kH * sizeof(__nv_bfloat16)));
  // warp 3, lane 1: value-free L2 prefetches of the predecessor MoE's token NORM stamps (one
  // 128-B line per token, m3moe::norm_token_stamp; CTA c: tokens c, c + kGrid, ... < kNCap), which
  // the lookahead NORM items and the owner's residual tasks acquire (wait_residual) right after
  // the entry: no value is read here (the acquires read them), and the first poll finds its line
  // in L2 (cold at the call's start)
  if (warp == 3 && lane == 1) {
    const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
    if (ag != nullptr) {
#pragma unroll 1
      for (int t = cta; t < kNCap; t += kGrid)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(ag + m3moe::arena::kStamps +
                                                      size_t(m3moe::norm_token_stamp(t)) * 4)
                     : "memory");
    }
  }
  // warp 1: the use counts of every B of the instance's range (lane k: B = kBMin + k, this CTA's
  // word), loaded with the first round of the entry words; thread 32 takes the call's own once B
  // is known (shuffle), so that its read-modify-write of the use count costs no second round trip
  constexpr int kRangeB = policy::SegRange::kBMax - policy::SegRange::kBMin + 1;
  static_assert(kRangeB >= 1 && kRangeB <= 32, "one lane of warp 1 per request count of the range");
  uint32_t use_b = 0u; // thread 32: the use count of the call's B (valid when use_b_ok)
  bool use_b_ok = false;
  if (warp == 1) {
    uint32_t cand = 0u;
    if (receive && lane < kRangeB)
      cand = imb_ld_relaxed(
          reinterpret_cast<uint32_t *>(L.owner.peers[0] +
                                       m3ia::arena::epoch_b_off(policy::SegRange::kBMin + lane)) +
          cta);
    const int nb1 =
        __ldcg(reinterpret_cast<const int32_t *>(L.batch.requests) + m3batch::kWordNRequests);
    const int kb = nb1 - policy::SegRange::kBMin;
    use_b = __shfl_sync(0xffffffffu, cand, kb >= 0 && kb < kRangeB ? kb : 0);
    use_b_ok = receive && kb >= 0 && kb < kRangeB;
  }
  if (tid == 32) {
    // the call's entry words, in parallel with warp 0's request table: the independent loads and
    // the publication ticket first (one round trip); the use count of the call's B from warp 1's
    // first-round loads
    const int32_t *words = reinterpret_cast<const int32_t *>(L.batch.requests);
    const int nt = __ldcg(words + m3batch::kWordNTokens);
    const int nb = __ldcg(words + m3batch::kWordNRequests);
    uint32_t *ep = at<uint32_t>(L.priv, priv::kHdrEpoch) + cta;
    const uint32_t e0 = imb_ld_relaxed(ep);
    uint8_t *ia_main = L.owner.peers[0];
    uint32_t *ea =
        receive ? reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::kEpochAttn) + cta : nullptr;
    const uint32_t a0 = receive ? imb_ld_relaxed(ea) : 0u;
    const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
    // the predecessor's input epoch (moe_input::epoch): the MoE arena's epoch word, written by the
    // receive call before the predecessor MoE (its only writer), which has completed when this
    // kernel launches (ia_m3_abi.h, "Launch order"); it is the expected tag of the predecessor's
    // packets and stamps, every one of which is then acquired
    // (wait_residual) or validated (record headers) before use
    const uint32_t in_ep = ag != nullptr ? m3ia::moe_input::epoch(ag, cta) : 0u;
    const uint32_t pub_old = compute ? atomicAdd(L.pub_ticket, 1u) : 0u;
    // the rows of this CTA's static lookahead NORM item into L2 while the entry runs (value-free
    // prefetches; the item's row copies are issued behind its warps' acquires of the tokens' NORM
    // stamps): four-warp items only (4 B <= kGrid: two rows per CTA); for the two-warp items' four
    // rows per CTA the prefetches cost more at long contexts than they hide
    if (compute && L.index.idx_lookahead != 0 && L.index.x_idx != nullptr &&
        m3batch::table_shape_valid(nt, nb) && norm::kLa4Items * nb <= kGrid)
      norm::norm_prefetch_rows_l2(L.index.x_idx, L.index.input_gamma, nt, nb, cta);
    s_epoch = e0 + 1u;
    imb_st_relaxed(ep, s_epoch);
    s_slot_epoch = 0u;
    if (receive && m3batch::table_shape_valid(nt, nb)) {
      // the receive call's slot epochs (advance_receive_epochs' words and values) with both loads
      // first: the attention epoch + 1, the use count of B + 1 in the main IA arena and the MoE
      // arena, the MoE epoch = the attention epoch
      uint8_t *moe = L.owner.moe_arena;
      uint32_t *ub_ia = reinterpret_cast<uint32_t *>(ia_main + m3ia::arena::epoch_b_off(nb)) + cta;
      uint32_t *ub_moe = reinterpret_cast<uint32_t *>(moe + m3moe::arena::epoch_b_off(nb)) + cta;
      uint32_t *em = reinterpret_cast<uint32_t *>(moe + m3moe::arena::kEpochMoe) + cta;
      // (the call's B outside the range traps at check_call; its count is then loaded here)
      const uint32_t u1 = (use_b_ok ? use_b : imb_ld_relaxed(ub_ia)) + 1u, e1 = a0 + 1u;
      imb_st_relaxed(ea, e1);
      imb_st_relaxed(ub_ia, u1);
      imb_st_relaxed(ub_moe, u1);
      imb_st_relaxed(em, e1);
      s_slot_epoch = e1;
    }
    s_input_epoch = in_ep;
    s_pub = compute ? m3ia::publication_of_ticket(pub_old) : 0u;
    if (compute && cta < proj_call_units(nt))
      proj::proj_init_barriers(&s_unit_bars);
    m3idxtc::mbar_fence_init();
  }
  const uint32_t shape_bar = m3idx::smem_u32(dyn + kShapeBarOff);
  const uint32_t norm_bar = m3idx::smem_u32(dyn + kNormBarOff);
  const uint32_t gate_bar = m3idx::smem_u32(dyn + kGateBarOff);
  if (tid == 0) {
    m3idxtc::mbar_init(shape_bar, 1u);
    m3idxtc::mbar_init(norm_bar, 1u);
    m3idxtc::mbar_init(gate_bar, 1u);
    score::score_init_barriers(m3idx::smem_u32(s_score_bars));
    topkc::topk_cta_init(&s_topk_bar);
    m3idxtc::mbar_init(m3idx::smem_u32(&s_norm_rows_bar), norm::kLaRowArrivals);
    m3idxtc::mbar_init(m3idx::smem_u32(dyn + kScoreDoneBarOff), 1u);
    topk::s_acks_early = 0u; // the early ACK check (producer warp 1, behind the entry barrier)
    m3idxtc::mbar_fence_init();
    s_tmem = 0u;
  }
  m3idxtc::ring_init_barriers(s_ring_bars);
  // the launch-only phase arguments while warp 0 and thread 32 read the call's words (warp 2 has no
  // entry role); thread 0 completes the block behind the entry barrier (phases_call)
  if (tid == 64)
    phases_static(*reinterpret_cast<Phases *>(dyn + kPhasesOff), L);
  __syncthreads();
  if (tid == 0) {
    // a call outside this instance's request-count range stops before any of its work
    policy::SegRange::check_call(s_shape.n_tokens, s_shape.n_requests);
    trace(L, cta, kTrEntry);
  }
  const BatchShape &s = s_shape;
  // the phase arguments: one shared copy per CTA in the op scratch (built by one thread behind
  // the entry barrier, read by every thread after the next CTA barrier) instead of a per-thread
  // copy in local memory
  Phases &p = *reinterpret_cast<Phases *>(dyn + kPhasesOff);
  if (tid == 0) {
    pdl_launch_dependents(); // every entry store of the CTA precedes it (behind the barrier)
    phases_call(p, L, s);
    *reinterpret_cast<uint32_t *>(dyn + kOwnerOutOff) = 0u; // the CTA barrier below publishes it
    *reinterpret_cast<uint2 *>(dyn + kTopkBusyOff) = make_uint2(0u, 0u); // (likewise)
  }
  __syncthreads();
  if (warp == kShapeWarp) {
    // part B of the shape, then the requests without SCORE into the ready queue (they need the
    // LPT order and the TOPK prefix), then the shape-ready arrival (the warp's stores precede it)
    batch_shape_fill_warp_b(s_shape, kGrid, lane, dyn + kLptInvOff);
    if (compute && lane == 0)
      topk::topk_enqueue_unscored(p.ta, s, cta);
    __syncwarp();
    if (lane == 0)
      m3idx::mbar_arrive(shape_bar);
  }
  const int free0 = compute ? proj_call_units(s.n_tokens) : 0;
  const bool has_unit = cta < free0;
  // owner::owner_static_warps of the call, the same at every owner start and join: part B of the
  // shape (the SCORE unit count, behind the shape-ready barrier) in calls with index work
  const auto owner_nsw = [&]() {
    if (!compute)
      return owner::kOwnerWarps;
    m3idx::mbar_wait(shape_bar, 0u);
    return owner::owner_static_warps(policy::score_ticket_helper(s.score_units, kGrid));
  };
  const uint32_t pipe_s = m3idx::smem_u32(dyn + m3ia::kOpScratchBytes);
  const int score_wi = (cta + kGrid - free0) % kGrid; // CTAs without a PROJ unit come first
  c.bars = un::bar_addrs(&s_unit_bars);
  // the consumer warps' branch first, the producer warps' after it: in the code layout of the
  // CUDA 13.4 toolchain the chain's critical path (NORM, PROJ, QKFIN, SCORE / TOPK) then follows
  // the entry contiguously in the instruction stream; a compiler change can reorder it and needs a
  // performance re-check
  if (warp < kConsumerWarps) {
    m3idxtc::setmaxnreg_consumer();
    if (compute) {
      norm::norm_items(p.na, s, cta, free0, m3idx::smem_u32(dyn) + norm::kLaXchOff, tid,
                       m3idx::smem_u32(&s_norm_rows_bar));
      if (tid == 0) {
        trace(L, cta, kTrNorm);
        m3idx::mbar_arrive(norm_bar);
        // the PROJ unit's promotion barriers, in bytes the NORM items are done with (their last
        // accesses precede norm_items' closing barrier; the consumer barrier below publishes the
        // barriers before the unit's pass)
        if (has_unit)
          proj::proj_init_promote(c);
      }
      // the CTA's tensor memory (NORM does not use it: the allocation is off NORM's path; the PROJ
      // unit's first pages are still streaming when it completes)
      if (warp == 0)
        m3idxtc::attn::tc_tmem_alloc(m3idxtc::smem_u32(&s_tmem));
      m3idx::consumer_sync();
      m3idxtc::attn::tc_fence_after();
      c.tmem = *reinterpret_cast<volatile uint32_t *>(&s_tmem);
      // a CTA with a PROJ unit takes its first QKFIN claim now: the last consumer thread (lane 31
      // of consumer warp 7, the unit's retire warp kRetireWarp, whose page retirement and later
      // weight-page issue (un::AFeed) are its lane 0's), so the claim's round trip overlaps the
      // unit instead of following it; the consumer barrier after the unit publishes it
      if (has_unit && tid == 32 * kConsumerWarps - 1)
        s_qkfin_pre = int(atomicAdd(p.qa.claim, 1u));
      if (has_unit) {
        run_consumer_unit(p, c, dyn, cta, tid);
        // the unit's tensor-memory reads precede SCORE's writes to the same columns
        m3idxtc::attn::tc_fence_before();
        m3idx::consumer_sync();
        if (tid == 0)
          trace(L, cta, kTrProj);
      }
      // the ring region is free (the CTA's PROJ unit is consumed): the SCORE pipe opens
      if (tid == 0)
        score::score_pipe_open(pipe_s, m3idx::smem_u32(s_score_bars));
      // a CTA without a PROJ unit takes the table's first (static) QKFIN item, which waits for the
      // PROJ stamps of its heads: its eight consumer warps run the Q-row coder once dry meanwhile
      // (no loads, no stores; the warm-up the PROJ CTAs' warps 4 and 5 run during their unit), so
      // the item starts with the coder's instructions cached
      if (!has_unit)
        qkfin::qkfin_q_rows_warm(p.qa, warp, lane);
      // QKFIN (its claim policy: policy::qkfin_claim_ahead reads the context sum), SCORE and TOPK
      // read part B of the shape (context sum, LPT order, prefixes, widths): every consumer thread
      // waits for the shape-ready barrier first (producer warp kShapeWarp's arrival after part B;
      // complete long before in practice: part B follows the entry barrier, QKFIN the CTA's PROJ
      // unit or NORM items)
      m3idx::mbar_wait(shape_bar, 0u);
      qkfin::qkfin_items(p.qa, s, cta, free0, tid, has_unit ? s_qkfin_pre : -1, dyn + kKRowXchOff);
      if (tid == 0)
        trace(L, cta, kTrQkfin);
      m3idxtc::attn::tc_fence_after();
      score::ScoreCta sc{c.tmem,
                         pipe_s,
                         m3idx::smem_u32(s_score_bars),
                         0u,
                         uint32_t(warp >> 2),
                         -1,
                         -1,
                         0u,
                         0u,
                         -1,
                         0,
                         -1,
                         0u,
                         -1,
                         0};
      sc.helper = policy::score_ticket_helper(s.score_units, kGrid) ? 1u : 0u;
      const bool late = index_tail(p, s, sc, dyn, cta,
                                   compute && receive && L.index.idx_lookahead != 0, receive, tid);
      if (tid == 0) {
        trace(L, cta, kTrIndex);
        if (L.index.trace != nullptr)
          L.index.trace[size_t(cta) * m3ia::kTraceSlots + kTrLate] = late ? 1u : 0u;
      }
      // (the CTA's tensor memory was released in index_tail, once its SCORE was over)
      m3idx::consumer_sync();
    }
    // the index work is over (the op scratch is free): the consumer warps join the owner table
    if (receive)
      owner::owner_tasks_join(p.oa, s, free0, owner_nsw(), dyn, warp, lane,
                              reinterpret_cast<uint32_t *>(dyn + kOwnerOutOff));
  } else {
    m3idxtc::setmaxnreg_producer();
    const int pw = warp - kConsumerWarps;
    // the PROJ unit's feed: producer warp 0 (kRingProducerWarps = 1: lane 0 the weight pages,
    // lane 1 the B stages); warps 1..3 take owner tasks below
    if (has_unit && pw < m3idxtc::kRingProducerWarps) {
      // the unit's first ring pages at the entry (layer constants: no grid writes them, and the
      // ring region is unused before PROJ), so that they have landed when the CTA's NORM items are
      // over (proj_produce_unit_first; the rest of the unit follows the NORM-done barrier)
      const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
      m3idxtc::Producer prod = m3idxtc::make_producer(ring);
      proj::proj_produce_unit_first(p.pp, prod, cta);
      // the value-free L2 prefetch of the call's weight pages (by the CTAs of the pass-0 units),
      // layer constants: pages kRingSlots .. kPfEntryEnd - 1 at the entry, so that they arrive
      // while the CTA's NORM items run, the rest behind the NORM-done barrier (the NORM rows' HBM
      // reads of the call's start first: proj_prefetch_unit_l2)
      if (lane == 0)
        proj::proj_prefetch_unit_l2(p.pp, cta, m3idxtc::kRingSlots, proj::kPfEntryEnd);
      // the weight pages stream once the CTA's NORM items are over (NORM waits only on the
      // predecessor's stamps)
      m3idx::mbar_wait(norm_bar, 0u);
      if (lane == 0)
        proj::proj_prefetch_unit_l2(p.pp, cta, proj::kPfEntryEnd, kTcPagesK);
      // then the ring
      run_producer_unit(p, s, c, dyn, cta, prod);
    }
    if (compute && pw == 0) {
      // the value-free L2 prefetch of the CTA's static SCORE units' key rows: on a CTA with a PROJ
      // unit after its unit's feed has returned (not during the NORM items: the HBM reads of the
      // call's start belong to the NORM rows and the weight pages on the chain's critical path), on
      // a CTA without one right before its SCORE loader's waits, so that the static units issued
      // behind their request's Q ticket find them in L2
      m3idx::mbar_wait(shape_bar, 0u);
      score::score_prefetch_static_l2(p.sa, s, score_wi, kGrid, lane);
      __syncwarp();
      // the SCORE loader, once the consumers have opened the pipe (the ring region is free) and
      // part B of the shape is stored
      m3idx::mbar_wait(m3idx::smem_u32(s_score_bars), 0u);
      m3idx::mbar_wait(shape_bar, 0u);
      // the grid's last CTA (a late CTA in every call form), or the last kTokensPerRequest CTAs
      // when one request holds at least half of the table (score_pilots), are the TOPK pilots of
      // a large table
      score::score_loader(p.sa, s, pipe_s, score_wi, kGrid, lane,
                          cta >= kGrid - score::score_pilots(s));
      // the CTA's last SCORE units are issued (its consumers still run the pipe's last units): in a
      // call whose TOPK runs at CTA width and holds small requests, the small-row coder dry
      // (topkc::topk_small_row_warm: zero keys, no global loads or stores), so that the CTA's small
      // TOPK units find its instructions in the SM's instruction cache (a warm-up right after NORM
      // is evicted by the PROJ / QKFIN / SCORE code by the time they run); its slot rows in the
      // loader's own owner join slab (slot kJoinSlabs - 1, which only this warp writes, its owner
      // join after this)
      if (s.topk_group == 0)
        topkc::topk_small_row_warm(
            p.ta, s,
            reinterpret_cast<uint16_t *>(dyn + owner::kJoinSlabOff +
                                         uint32_t(owner::kJoinSlabs - 1) * owner::kJoinSlabBytes),
            lane);
      // then the owner table (its slab lies above every phase's op scratch)
      if (receive)
        owner::owner_tasks_join(p.oa, s, free0, owner_nsw(), dyn, owner::kJoinSlabs - 1, lane,
                                reinterpret_cast<uint32_t *>(dyn + kOwnerOutOff));
    }
    // producer warp 2 is idle until the CTA's PROJ unit is consumed: while NORM runs, the
    // value-free L2 prefetch of request cta's QKFIN inputs; then it waits for the CTA's NORM items
    // (its owner tasks follow, behind the NORM-done barrier and the CTA's PROJ gate, or behind the
    // SCORE pipe-ready barrier: policy::owner_early)
    if (compute && pw == 2) {
      // the QKFIN inputs of request cta (CTAs 0 .. B - 1) into L2, value-free, while NORM runs
      if (cta < s.n_requests)
        qkfin::qkfin_prefetch_request_l2(p.qa, s.past[cta], s.rid[cta], cta == 0, lane);
      m3idx::mbar_wait(norm_bar, 0u);
    }
    // producer warp 1 has no chain role: the call's ACK words, read once early (TOPK's first
    // publication then skips its ACK poll when they already allow it); then, in a call without the
    // ticket helper and with policy::owner_early, the owner table behind the NORM-done barrier (and
    // the CTA's PROJ gate) as warps 10 and 11 (below; a helper call is never owner_early: a long
    // SCORE phase has a context sum above the policy's 2^19), else behind the pipe-ready barrier
    // (and the helper role first)
    bool w9_early = false;
    if (compute && pw == 1) {
      topk::topk_ack_check_early(p.ta.acks, p.ta.pub, lane);
      // then the SCORE ticket helper (lane 0): the consumer groups' runs into their requests'
      // tickets, behind the pipe-ready barrier (the mailbox counts are zeroed before its arrival)
      // and the shape-ready barrier (part B: the unit counts), until both groups' last posts
      m3idx::mbar_wait(shape_bar, 0u);
      const bool helper = policy::score_ticket_helper(s.score_units, kGrid);
      w9_early =
          !helper && receive && policy::owner_early(owner::owner_tasks(s.n_tokens), s.context_sum);
      if (!w9_early) {
        m3idx::mbar_wait(m3idx::smem_u32(s_score_bars), 0u);
        if (lane == 0 && helper)
          score::score_ticket_helper(p.sa, s, pipe_s, [&](int b) {
            topk::topk_enqueue_request_pos(p.ta, s, b, lpt_pos_of(dyn, b));
          });
      }
      __syncwarp();
    }
    if (receive && pw >= 1) {
      // in calls with index work: behind the CTA's PROJ unit (the SCORE pipe-ready barrier, which
      // consumer thread 0 arrives on once the unit is consumed, or right after the NORM items in a
      // CTA without a unit), so that the owner rows' loads do not compete with the NORM rows and
      // the PROJ operand streams on the chain's critical path
      // (warps 9, 10 and 11 of a short call with a large owner table: behind the NORM-done barrier
      // and, on a CTA with a PROJ unit, its PROJ gate, policy::owner_early, decided from part B of
      // the shape: the context sum; warp 9 only in a call without the ticket helper); once the
      // NORM-done (or pipe-ready) barrier is passed, warp 11 first issues the value-free L2
      // prefetches of the residual-half tasks' rows of tokens cta, cta + kGrid, ...
      // (owner_prefetch_rows_l2; with policy::owner_early only the first two of those tokens)
      if (compute) {
        bool early = w9_early;
        if (pw >= 2) {
          m3idx::mbar_wait(shape_bar, 0u);
          early = policy::owner_early(owner::owner_tasks(s.n_tokens), s.context_sum);
        }
        m3idx::mbar_wait(early ? norm_bar : m3idx::smem_u32(s_score_bars), 0u);
        if (pw == kProducerWarps - 1)
          owner::owner_prefetch_rows_l2(p.oa, s.n_tokens, cta, lane, early);
        // an owner_early start on a CTA with a PROJ unit: the tasks behind the CTA's PROJ gate (its
        // pass's xq tickets (NORM readiness) acquired by the unit's B-stage filler, which arrives
        // on the gate barrier exactly once per call: one unit, one pass), after warp 11's prefetch
        // above
        if (early && has_unit)
          m3idx::mbar_wait(gate_bar, 0u);
      }
      owner::owner_tasks_run(p.oa, s, cta, free0, owner_nsw(), pw, lane,
                             reinterpret_cast<uint32_t *>(dyn + kOwnerOutOff));
    }
    // a group-width call: the four producer warps, their roles over, are TOPK group 2 behind the
    // CTA's SCORE end (producer_topk_group; s.topk_group is part B of the shape, call-uniform)
    if (compute) {
      m3idx::mbar_wait(shape_bar, 0u);
      if (s.topk_group)
        producer_topk_group(p, s, dyn, cta, receive && L.index.idx_lookahead != 0, receive, tid);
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
