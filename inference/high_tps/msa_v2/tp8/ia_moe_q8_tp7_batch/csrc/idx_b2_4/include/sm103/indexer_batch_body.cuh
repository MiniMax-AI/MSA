#pragma once
// The rank-0 multi-request index kernel: one launch of kGrid CTAs x 384 threads (8 consumer warps,
// 4 producer warps), one CTA per SM. Work flags: kIndexWork computes the index of the launch's
// index layer (`index`: the next layer with lookahead), kOwnerWork receives the current layer
// (`owner`: its slot words and rank0's X rows; the attention ranks own the attention output,
// indexer_batch_owner.cuh), kIndexChainIn marks a launch that depends on the preceding MoE.
//
// Entry, on the producer warps (body::run): warp 11 (the table warp) reads the request table into
// the call's shape (traps on a table the plan cannot hold), warp 8 the predecessor's epoch and
// (receive) the slot's epoch and use-count words, warp 9 the ring barriers, the publication ticket
// (compute) and a PROJ CTA's first weight pages, warp 10 the private epoch, the PROJ unit's
// barriers and the launch-parameter part of the phase block; every entry store precedes named
// barrier 7, then the launch of the dependents (tid 256), then barrier 5, where the consumers join.
// No register reconfiguration (every warp keeps the launch's registers). Consumers (compute): a
// NORM token CTA runs its token item from its first instructions (its stores follow barrier 5); a
// CTA without a PROJ unit rehearses its static QKFIN item dry as soon as the phase block's QKFIN
// fields and the early shape words are written (barrier kBarQkfinEarly, during the entry); then the
// CTA's PROJ unit (logical CTAs below 17 S), its static QKFIN item, the CTA's static SCORE units
// (cta + j W), then TOPK units claimed at static positions (ticket t of the claim head is unit t,
// claimable once its request's SCORE ticket holds its unit count) until every TOPK unit of the call
// is claimed; in a split call (lookahead index + owner) a CTA outside the k(B, context sum) <= 20
// late CTAs that holds no pending ticket leaves as soon as may_leave allows, so that the MoE
// kernel, launched at the entry trigger, takes its SM. Producers: the PROJ unit's B stages (the B
// lane, warp 9, behind the NORM gate; the weight pages were issued at the entry), warp 8 the split
// ticket, QKFIN publications and SCORE arrivals, warps 1..3 the owner tasks (receive; in a compute
// call only on the PROJ CTAs without a NORM token, owner_tasks_run's call site). No phase waits for
// a later phase, every CTA is resident, so the waits (stamps, tickets, records of other ranks)
// always resolve. Exit: a CTA barrier, the call's claim set reset by the last CTA (cta_exit), the
// panel barrier arrival (receive), then the grid wait of every thread (kIndexChainIn). Shared
// memory: the op scratch serves PROJ (B stages), then SCORE and TOPK in turn; their
// barriers are static, and a TOPK unit invalidates SCORE's staged Q image.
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
__shared__ __align__(8) uint64_t s_score_bars[score::kScoreBars];
__shared__ __align__(8) uint64_t s_topk_bar;
__shared__ uint32_t s_tmem;
__shared__ BatchShape s_shape;
__shared__ uint32_t s_epoch, s_input_epoch, s_pub;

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
struct Phases {
  norm::NormArgs na;
  proj::ProjParams pp;
  qkfin::QkfinArgs qa;
  score::ScoreArgs sa;
  topk::TopkArgs ta;
  owner::OwnerArgs oa;
};
// The NORM arguments alone (NORM runs before the other phases' arguments are read).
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
// The shared phase block: op scratch bytes above every phase's use (PROJ's B stages and barriers
// end at ug::kUnitBarEnd, TOPK's fine stage and SCORE's tiles below it).
constexpr uint32_t kPhasesOff = 88064;
static_assert(kPhasesOff >= ug::kScratchEnd && kPhasesOff >= ug::kUnitBarEnd &&
                  kPhasesOff >= score::kScratchEnd &&
                  kPhasesOff >= topk::kFineStageOff + topk::kFineCompactTokBytes &&
                  kPhasesOff >= topk::kScratchEnd && kPhasesOff % 16 == 0 &&
                  kPhasesOff + sizeof(Phases) <= m3ia::kOpScratchBytes,
              "the phase block lies in op scratch bytes no phase uses");
static_assert(
    score::kScratchEnd <= ug::kCBarOff && topk::kScratchEnd <= ug::kCBarOff &&
        topk::kFineStageOff + topk::kFineCompactTokBytes <= ug::kCBarOff,
    "SCORE and TOPK never reuse the PROJ unit's op-scratch barrier bytes (no mbarrier.inval "
    "needed between the phases)");

// The QKFIN items' shared rows (one BF16 row of 128 per consumer warp): the op scratch's top 2 KiB,
// above the phase block. Used by the QKFIN items during QKFIN and, after QKFIN, by the SCORE ticket
// mailbox (score_mbox: its first 12 bytes, warp 8 and consumer thread 0, behind the mailbox's named
// barriers); generic accesses only: no async-proxy access uses these bytes.
constexpr uint32_t kQkfinRowsOff = m3ia::kOpScratchBytes - uint32_t(kConsumerWarps) * kIdxDim * 2u;
static_assert(kQkfinRowsOff >= kPhasesOff + sizeof(Phases) && kQkfinRowsOff % 16 == 0,
              "the QKFIN rows lie above the phase block inside the op scratch");
// The entry's placement padding word (body::run, warp 9 lane 4): op scratch bytes between the phase
// block and the QKFIN dry row, which no phase reads or writes.
constexpr uint32_t kEntryPadOff = kQkfinRowsOff - 2u * uint32_t(qkfin::kQkfinDryRowsBelow) - 16u;
static_assert(kEntryPadOff >= kPhasesOff + sizeof(Phases) && kEntryPadOff % 16 == 0,
              "the padding word lies between the phase block and the QKFIN dry row");
// kEntryPadInsns: the number of padding stores. They only set code placement: every later
// instruction moves by 16 B per store, and 66 puts the PROJ consumer's MMA issue (the first
// UTCQMMA), the SCORE MMAs, the split ticket's release and the kernel's exits at the code addresses
// that give this code layout its lowest step time on B300. The addresses come from the CUDA 13.4
// toolchain's code generation and function order (the __noinline__ functions in mangled-name
// order): changing code ahead of these points, renaming an out-of-line function or changing the
// compiler moves them and needs a performance re-check of the count.
constexpr int kEntryPadInsns = 66;
template <int N> __device__ __forceinline__ void entry_pad(uint32_t a) {
#pragma unroll
  for (int k = 0; k < N; ++k)
    asm volatile("st.volatile.shared.u32 [%0], %0;" ::"r"(a) : "memory");
}
static_assert(
    kQkfinRowsOff - 2u * uint32_t(qkfin::kQkfinDryRowsBelow) >= kPhasesOff + sizeof(Phases) &&
        qkfin::kQkfinDryRowsBelow >= kIdxDim,
    "the QKFIN dry row lies between the phase block and the QKFIN rows (written by no phase)");

} // namespace body
// The QKFIN item out of line (its dry rehearsals, qkfin::qkfin_rehearse_free during the entry on a
// CTA without a PROJ unit and qkfin::qkfin_rehearse_overflow on producer warp 9 of a PROJ CTA, and
// its real pass, qkfin::qkfin_items), outside the kernel's hot sequence (code placement: a call
// fetches the kernel's code cold), in two specialized copies: the K item (h = kIdxHeads, the block
// compression) and the Q items (h < kIdxHeads: no K code in their sequence). Their names (the aq_
// prefix) place them first among the kernel's out-of-line functions, right after the kernel's own
// code: the CUDA 13.4 toolchain lays the out-of-line functions out in mangled-name order, so a
// rename or another compiler can move them (re-check the performance then). They read the CTA's
// phase block (p.qa: the real pass behind barrier 4, the early rehearsal behind barrier
// kBarQkfinEarly, which orders phases_early's QKFIN fields, the only ones a dry pass reads), the
// call's shape (a dry pass reads n_requests, past and rid only) and the QKFIN rows at their
// shared-memory addresses (the kernel's dynamic shared memory, the static shape).
__device__ __noinline__ void aq_qkfin_k(int b, int tid, bool dry) {
  extern __shared__ __align__(1024) uint8_t dyn_qk[];
  const body::Phases &p = *reinterpret_cast<const body::Phases *>(dyn_qk + body::kPhasesOff);
  qkfin::qkfin_item_body(p.qa, body::s_shape, b, kIdxHeads, tid, dry,
                         reinterpret_cast<__nv_bfloat16 *>(dyn_qk + body::kQkfinRowsOff));
}
__device__ __noinline__ void aq_qkfin_q(int b, int h, int tid, bool dry) {
  extern __shared__ __align__(1024) uint8_t dyn_qk[];
  const body::Phases &p = *reinterpret_cast<const body::Phases *>(dyn_qk + body::kPhasesOff);
  qkfin::qkfin_item_body(p.qa, body::s_shape, b, h & (kIdxHeads - 1), tid, dry, // h < 16
                         reinterpret_cast<__nv_bfloat16 *>(dyn_qk + body::kQkfinRowsOff));
}
namespace body {

// The phase block in two parts. phases_early: every field that is a function of the launch
// parameters alone (the kernel's arguments and plan constants; no entry word and no request-table
// word), written by producer warp 10 lane 0 right after its own entry word (the private epoch),
// without waiting for barrier 7. phases_late: the fields of the entry words (the private epoch, the
// predecessor's and the slot's epochs, the publication, n_tokens and the claim set of the call's
// B), written by warp 8 lane 0 after barrier 7. The two parts write disjoint fields; both warps
// arrive on barrier 4 after their part (the consumers read the block after bar.sync 4) and both
// precede the producer barrier (the producers read it after producer_sync). Together they store
// every field of the block.
__device__ __forceinline__ void phases_early(Phases &p, const IndexerBatchLaunch &L) {
  uint8_t *pv = L.priv;
  const PrivLayout lay = priv_layout(L.batch);
  const m3ia::MegaArgs &ix = L.index;
  uint8_t *const img_codes = pv + priv::kTokImgCodes;
  uint8_t *const img_scales = pv + priv::kTokImgScales;
  uint32_t *const ticket_tp = at<uint32_t>(pv, priv::kHdrTicketProj);
  uint32_t *const stamp_tp = at<uint32_t>(pv, priv::kHdrStampTp);
  uint32_t *const stamp_q = at<uint32_t>(pv, priv::kHdrStampQ);
  uint32_t *const stamp_k = at<uint32_t>(pv, priv::kHdrStampK);
  uint32_t *const ticket_q = at<uint32_t>(pv, priv::kHdrTicketQ);
  uint8_t *const q_images = pv + priv::kQImage;
  uint32_t *const keys = at<uint32_t>(pv, lay.keys);
  uint32_t *const group_max = at<uint32_t>(pv, lay.group_max);
  uint32_t *const coarse = at<uint32_t>(pv, priv::kCoarseHist);
  uint32_t *const fine = at<uint32_t>(pv, priv::kFineHist);
  // NORM (norm_args_of without the claim and the epochs)
  p.na.x_idx = ix.x_idx;
  p.na.x = ix.x;
  p.na.residual = ix.residual;
  p.na.moe_ag = ix.moe_ag;
  p.na.input_gamma = ix.input_gamma;
  p.na.img_codes = img_codes;
  p.na.img_scales = img_scales;
  p.na.ticket_x = at<uint32_t>(pv, priv::kHdrTicketXq);
  p.na.stamp_x = at<uint32_t>(pv, priv::kHdrStampX);
  p.na.lookahead = ix.idx_lookahead;
  // PROJ
  p.pp.pages = L.proj_pages;
  p.pp.img_codes = img_codes;
  p.pp.img_scales = img_scales;
  p.pp.part = L.batch.proj_partial_scratch;
  p.pp.ticket = ticket_tp;
  p.pp.stamp_tp = stamp_tp;
  p.pp.splits = policy::kProjSplits;
  // QKFIN
  p.qa.part = L.batch.proj_partial_scratch;
  p.qa.stamp_tp = stamp_tp;
  p.qa.ticket_tp = ticket_tp;
  p.qa.splits = policy::kProjSplits;
  p.qa.qk = at<__nv_bfloat16>(pv, priv::kQkRows);
  p.qa.q_gamma = ix.idx_q_gamma;
  p.qa.k_gamma = ix.idx_k_gamma;
  p.qa.compress_query = ix.idx_compress_query;
  p.qa.q_eps = ix.idx_q_eps;
  p.qa.k_eps = ix.idx_k_eps;
  p.qa.rope = ix.rope;
  p.qa.q_images = q_images;
  p.qa.idx_tail = ix.idx_tail;
  p.qa.pool_ki = L.batch.pool_ki;
  p.qa.pool_ki_scales = L.batch.pool_ki_scales;
  p.qa.block_tables = L.batch.block_tables;
  p.qa.table_pitch = L.batch.table_pitch;
  p.qa.ticket_q = ticket_q;
  p.qa.stamp_q = stamp_q;
  p.qa.stamp_k = stamp_k;
  // SCORE
  p.sa.q_images = q_images;
  p.sa.pool_ki = L.batch.pool_ki;
  p.sa.pool_ki_scales = L.batch.pool_ki_scales;
  p.sa.block_tables = L.batch.block_tables;
  p.sa.table_pitch = L.batch.table_pitch;
  p.sa.keys = keys;
  p.sa.group_max = group_max;
  p.sa.sum_stride = lay.sum_stride;
  p.sa.coarse = coarse;
  p.sa.fine = fine;
  p.sa.stamp_q = stamp_q;
  p.sa.stamp_k = stamp_k;
  p.sa.ticket_q = ticket_q;
  p.sa.ticket_s = at<uint32_t>(pv, priv::kHdrTicketScore);
  p.sa.stamp_s = at<uint32_t>(pv, priv::kHdrStampS);
  p.sa.force_begin = ix.idx_force_begin;
  p.sa.force_end = ix.idx_force_end;
  // TOPK
  p.ta.keys = keys;
  p.ta.coarse = coarse;
  p.ta.fine = fine;
  p.ta.group_max = group_max;
  p.ta.sum_stride = lay.sum_stride;
  p.ta.ids = at<int32_t>(pv, priv::kIds);
  p.ta.lengths = at<int32_t>(pv, priv::kIdLengths);
  p.ta.ticket_tok = at<uint32_t>(pv, priv::kHdrTicketTok);
  p.ta.ready = at<uint32_t>(pv, priv::kHdrReady);
  p.ta.stamp_s = at<uint32_t>(pv, priv::kHdrStampS);
  p.ta.ticket_s = at<uint32_t>(pv, priv::kHdrTicketScore);
  for (int r = 0; r < m3ia::kWorld; ++r)
    p.ta.sel[r] = L.sel[r];
  p.ta.acks = L.acks;
  p.ta.force_begin = ix.idx_force_begin;
  p.ta.force_end = ix.idx_force_end;
  // owner role
  const m3ia::MegaArgs &ow = L.owner;
  p.oa.ia_main = ow.peers[0];
  p.oa.moe_ag = ow.moe_ag;
  p.oa.x = ow.x;
  p.oa.residual = ow.residual;
  p.oa.residual_out = ow.attn_residual_out;
  p.oa.ticket_owner = at<uint32_t>(pv, priv::kHdrTicketOwner);
  p.oa.stamp_owner = at<uint32_t>(pv, priv::kHdrStampOwner);
}
__device__ __forceinline__ void phases_late(Phases &p, const IndexerBatchLaunch &L,
                                            const BatchShape &s) {
  uint32_t *claims = at<uint32_t>(L.priv, claim_off(s.n_requests, 0));
  constexpr int kLineWords = int(priv::kLine / 4);
  const uint32_t epoch = s_epoch, input_epoch = s_input_epoch;
  p.na.claim = claims + priv::kClaimNorm * kLineWords;
  p.na.epoch = epoch;
  p.na.input_epoch = input_epoch;
  p.pp.epoch = epoch;
  p.pp.n_tokens = s.n_tokens;
  p.qa.claim = claims + priv::kClaimQkfin * kLineWords;
  p.qa.epoch = epoch;
  p.sa.claim = claims + priv::kClaimScore * kLineWords;
  p.sa.epoch = epoch;
  p.ta.head = claims + priv::kClaimTopkHead * kLineWords;
  p.ta.tail = claims + priv::kClaimTopkTail * kLineWords;
  p.ta.pub = s_pub;
  p.ta.epoch = epoch;
  p.oa.input_epoch = input_epoch;
  p.oa.epoch = epoch;
}

// Exit rule of a CTA with nothing to claim (split calls): a CTA outside the k late CTAs that holds
// no pending TOPK claim ticket (topk_claim: a head ticket drawn whose unit's request had not
// completed its SCORE; the ready queue is not used) leaves once the owner work of the call (rank0's
// X rows) is done and the TOPK units not yet claimed fit the late CTAs' window k x T_W(B) (SCORE is
// claimed out when this is asked); the late CTAs, and every CTA of the other call forms, stay until
// every TOPK unit is claimed. One thread decides, the consumers take the same answer.
__device__ __forceinline__ bool may_leave(const Phases &p, const BatchShape &s, int k_late,
                                          bool receive, int tid) {
  __shared__ int s_leave;
  if (tid == 0) {
    // the owner stamp and the TOPK claim head in one round trip (relaxed loads issued together;
    // the stamp read becomes an acquire with the fence once it shows the call's epoch)
    const uint32_t owner = receive ? imb_ld_relaxed(p.oa.stamp_owner) : 0u;
    const uint32_t head = imb_ld_relaxed(p.ta.head);
    bool ok = !receive || owner == p.oa.epoch;
    if (receive && ok)
      m3idx::fence_acquire_gpu();
    if (ok) {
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

// Consumers after their PROJ unit and the QKFIN table: the CTA's static SCORE units first (unit j =
// cta + j kGrid; a request's TOPK units wait for all of its SCORE units, so a pending SCORE unit is
// never deferred behind a TOPK unit), then TOPK units, until every TOPK unit of the call is claimed
// or the exit rule lets the CTA leave.
// The SCORE ticket mailbox (score::ScoreMbox): op scratch bytes of the QKFIN rows, which no phase
// after QKFIN uses (SCORE's tiles and TOPK's stages lie below the phase block).
static_assert(sizeof(score::ScoreMbox) <= uint32_t(kConsumerWarps) * kIdxDim * 2u,
              "the SCORE mailbox fits the QKFIN rows");
__device__ __forceinline__ volatile score::ScoreMbox *score_mbox(uint8_t *dyn) {
  return reinterpret_cast<volatile score::ScoreMbox *>(dyn + kQkfinRowsOff);
}
// The SCORE workers W of a call: the static sequence of worker wi < W is wi, wi + W, ... A split
// call with several SCORE waves leaves its k late CTAs (the last k logical CTAs) out of SCORE
// when the other kGrid - k CTAs take every unit in the same number of waves (no CTA gets one more
// unit than the busiest CTA of the kGrid-worker sequence, so SCORE ends no later): the late CTAs
// then reach the TOPK claims right after QKFIN, rehearse a TOPK unit dry while the others score,
// and run the last request's TOPK units with their instructions resident. Otherwise W = kGrid.
// A function of the call's shape only (every CTA computes the same W).
__device__ __forceinline__ int score_workers(const BatchShape &s, int k_late) {
  if (k_late >= kGrid || s.score_units <= kGrid)
    return kGrid;
  const int waves = (s.score_units + kGrid - 1) / kGrid;
  const int w = kGrid - k_late;
  return (s.score_units + w - 1) / w == waves ? w : kGrid;
}
__device__ __forceinline__ bool index_tail(const Phases &p, const BatchShape &s,
                                           score::ScoreCta &sc, uint8_t *dyn, int cta, int free0,
                                           bool split, bool receive, int tid) {
  uint32_t topk_parity = 0u;
  const int score_wi = cta; // worker order: the logical index (PROJ CTAs from 0 up first)
  int score_j = 0;          // the CTA's next SCORE unit: score_wi + score_j W (score_workers)
  score::ScoreSeq seq{0, 0, -1, -1, 0u};
  int score_run = 0;  // units of the current request since the CTA's last SCORE ticket arrival
  int score_msgs = 0; // messages posted to warp 8 (score_ticket_helper)
  const int k_late = split ? policy::late_ctas(s.n_requests, s.context_sum) : kGrid;
  const bool late = cta >= kGrid - k_late;
  const int score_w = score_workers(s, k_late); // the late CTAs (cta >= score_w) score nothing
  static_assert(policy::kLateMax < kGrid, "at least one SCORE worker");
  bool acked = false; // warp 7 lanes 0 .. 6: the call's ACK acquire made (topk_unit_run)
  int ticket = -1;    // thread 0: the CTA's pending TOPK claim ticket (topk_claim; -1: none)
  bool has_ticket = false;
  // the current unit decoded (each unit once: score_unit decodes the next one for the next turn)
  const int su0 = score_wi < score_w ? score_wi : s.score_units;
  ScoreUnit su_cur = su0 < s.score_units ? score_unit_decode(s, su0) : ScoreUnit{0, 0, 0, 0};
#pragma unroll 1
  for (int su = su0; su < s.score_units; su += score_w, ++score_j) {
    ScoreUnit su_nx;
    score::score_unit(p.sa, s, sc, seq, su, score_j, score_run, tid, score_mbox(dyn), score_msgs,
                      score_w, su_cur, su_nx);
    su_cur = su_nx;
  }
  if (score_msgs == 0) // no SCORE unit on this CTA: warp 8 waits for one (empty) message
    score::score_post(score_mbox(dyn), -1, 0, true, score_msgs, tid);
  // Rehearsal: a late CTA (it stays until every TOPK unit is claimed in any case) that finds
  // nothing claimable runs one TOPK unit of the call once dry (topk_rehearsable: the quarter or
  // compact path, unit cta mod topk_units), through the same inlined unit code as its real units,
  // so that their instructions are resident when the first request's units become claimable. The
  // dry pass loads none of the call's SCORE outputs, stores nothing to global memory, takes no
  // ticket and does not touch the claim head. A non-late CTA rehearses only when it scored nothing,
  // its logical index is a multiple of 4 and the exit rule held it at its previous turn
  // (idle_rehearse below), at most once; a CTA coming out of SCORE never does (it claims at once).
  bool rehearsed = false;
  bool idle_rehearse = false; // a non-late CTA without SCORE units held by the exit rule
  uint32_t head_hint = 0u;    // thread 0: the head read during the previous unit (topk_claim)
#pragma unroll 1
  for (;;) {
    int u = topk::topk_claim(p.ta, s, ticket, has_ticket, tid, head_hint);
    bool dry = false;
    if (u == topk::kTopkNoneReady && (late || idle_rehearse) && !rehearsed) {
      rehearsed = true;
      const int ru = cta % s.topk_units;
      if (topk::topk_rehearsable(s, ru, score_wi >= score_w)) {
        u = ru;
        dry = true;
      }
    }
    if (u >= 0) {
      topk::topk_unit_run(p.ta, s, u, dyn, m3idx::smem_u32(&s_topk_bar), topk_parity, tid, acked,
                          head_hint, dry);
      sc.cur_req = -1; // the unit wrote the op scratch
      continue;
    }
    if (u == topk::kTopkAllClaimed)
      break;
    if (!late && !has_ticket && may_leave(p, s, k_late, receive, tid))
      break;
    // a CTA that scored nothing, found nothing claimable and is held by the exit rule rehearses a
    // TOPK unit dry at its next turn if nothing is claimable then either (it is idle until the
    // first TOPK units become claimable and then runs the units it claims with their instructions
    // resident); a CTA coming out of SCORE does not (it claims at once). Only every fourth such
    // CTA (logical index a multiple of 4) rehearses: the dry passes of every idle CTA at once
    // (~110 SMs on the 4K rows) fetch the TOPK code concurrently and run long, so that the CTAs are
    // still mid-rehearsal when the units become claimable; a quarter of them keeps the warm set
    // larger than the unit count of the short calls with a quarter of the concurrent fetches
    idle_rehearse = su0 >= s.score_units && !has_ticket && (cta & 3) == 0;
    // no back-off: thread 0's next claim step reads the head and the requests' SCORE tickets at
    // once (one round trip), so a request's SCORE completion is seen within one round trip
  }
  // the last message read by warp 8 (its kBarScoreDone arrival): every barrier phase completed
  asm volatile("bar.sync %0, %1;" ::"n"(score::kBarScoreDone), "n"(kConsumerThreads + 32)
               : "memory");
  return late;
}

// The PROJ unit's producer roles for the segment's calls: one compact pass whose pages were all
// issued ahead into the CTA's fresh ring (proj_issue_first_pages; static_asserts below and in
// indexer_batch_proj.cuh), so the only producer work left is the B lane's (producer warp 1, all 32
// lanes): the NORM gate, then the pass's kCStages compact B-stage copies (stage i: page page0 + i,
// one arrive.expect_tx on its bfull barrier and the three bulk copies), then (logical CTA
// kStampCta) the NORM stamps. The other producer warps have no page or stage to issue in such a
// pass and skip it. The
// unit's geometry uses the policy's compile-time split count (no runtime division), so the path
// from the producer barrier to the gate's first poll is short: a call fetches it cold from L2 / HBM
// while the weight pages stream, and the gate is on the NORM -> PROJ chain.
static_assert(proj_passes(norm::kSegTokens) == 1 && proj::proj_compact(norm::kSegTokens) &&
                  kTcPagesK / policy::kProjSplits == int(un::kCStages) &&
                  kTcPagesK % policy::kProjSplits == 0,
              "the segment's PROJ units: one compact pass, one B stage per page, every page ahead");
__device__ __forceinline__ void run_b_lane(const Phases &p, const BatchShape &s,
                                           const proj::ProjCta &c, int cta) {
  const ProjUnit pu = proj_unit_decode(cta, policy::kProjSplits);
  const int B = s.n_requests;
  // the stage copies' operands before the gate (the gate -> last B-stage copy path is on the
  // NORM -> PROJ chain): every lane computes the same values, broadcast from lane 0 so that they
  // are provably warp-uniform (uniform registers for the bulk copies). The segment's PROJ unit is
  // one compact pass from fresh stages (static_assert above): stage i holds page page0 + i and its
  // bempty barrier has no earlier phase to wait for, so after the gate one elected lane issues, per
  // stage, the arrive.expect_tx (ntok x kBRowBytes) and the three bulk copies (codes of the page's
  // two K blocks, its scale rows) on the stage's bfull barrier.
  constexpr unsigned kFullMask = 0xffffffffu;
  const uint32_t bst = __shfl_sync(kFullMask, c.bstage_s, 0);
  const uint32_t rows = uint32_t(__shfl_sync(kFullMask, s.n_tokens, 0));
  const int page0 = __shfl_sync(kFullMask, pu.page0, 0);
  const uint64_t codes = __shfl_sync(kFullMask, reinterpret_cast<uint64_t>(p.pp.img_codes), 0) +
                         uint64_t(2 * page0) * uint64_t(kNCap) * 128u;
  const uint64_t sf = __shfl_sync(kFullMask, reinterpret_cast<uint64_t>(p.pp.img_scales), 0) +
                      uint64_t(page0) * uint64_t(kNCap) * 8u;
  const uint32_t tx = rows * un::kBRowBytes, cbytes = rows * 128u, sbytes = rows * 8u;
  // norm_pass_ready ends with fence.acquire.gpu: the bulk copies need only the proxy fence below
  norm::norm_pass_ready(p.na.ticket_x,
                        uint32_t(norm::norm_request_items(p.na.lookahead, s.n_tokens)), B);
  asm volatile("fence.proxy.async.global;" ::: "memory");
  if (un::elect_one()) {
#pragma unroll
    for (uint32_t i = 0; i < un::kCStages; ++i) {
      const uint32_t full = bst + un::kCBarOff + 8u * i, dst = bst + i * un::kCStagePitch;
      m3idxtc::mbar_arrive_expect_tx(full, tx);
#pragma unroll
      for (uint32_t q = 0; q < 2u; ++q)
        m3idxtc::bulk_g2s(dst + q * un::kCKblkPitch,
                          reinterpret_cast<const uint8_t *>(codes) +
                              (uint64_t(2u * i + q) * uint64_t(kNCap)) * 128u,
                          cbytes, full);
      m3idxtc::bulk_g2s(bst + un::kCSfOff + i * un::kCSfPitch,
                        reinterpret_cast<const uint8_t *>(sf) + uint64_t(i) * uint64_t(kNCap) * 8u,
                        sbytes, full);
    }
  }
  __syncwarp();
  // lookahead calls: the NORM stamps, one writer (norm_publish_stamps): lane 0 of the B warp
  // (producer warp 1) of logical CTA kStampCta, after its unit's B stages are issued (off the
  // gate -> B stage path); its gate acquired every ticket of the call's only pass
  if (cta == norm::kStampCta && p.na.lookahead != 0 && threadIdx.x == kConsumerThreads + 32)
    norm::norm_publish_stamps(p.na.stamp_x, p.na.epoch, 1, B);
}
template <bool kC>
__device__ __forceinline__ void run_consumer_unit(const Phases &p, proj::ProjCta &c, uint8_t *dyn,
                                                  int cta, int tid) {
  const m3idxtc::Ring ring = m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars);
  m3idxtc::Consumer cons{ring, 0u};
  un::UnitCState cs{0u, 0u, 0u};
  proj::proj_consume_unit<kC>(p.pp, cons, cs, c, cta, tid);
}

// One read of every 64-B line of the launch blob, spread over `nwarps` warps (idx = 0 .. nwarps -
// 1; one lane each), so that the constant-bank misses of a cold call overlap instead of serializing
// in the phase block's writers (phases_early on warp 10, phases_late on warp 8; the entry and NORM
// then read the parameters from the warm constant cache). The lines k = idx, idx + nwarps, ... are
// independent loads with register addresses, all issued before the first value is used. Plain reads
// of the kernel's own parameters; the values are discarded.
constexpr int kTableWarp = kBlock / 32 - 1; // the request table and the call's shape (entry)
static_assert(kTableWarp >= kConsumerWarps + 3, "four producer warps carry the entry roles");
constexpr int kWarmMaxLines = 8; // lines per warming warp (nwarps >= 5)
// The PROJ unit's ring pages issued at the producers' first instructions; the rest of the first
// kRingSlots pages follow the entry barrier (half of the weight stream overlaps the entry's and the
// NORM token's first cold reads instead of all of it).
constexpr int kEarlyPages = 2;
// The private header lines prefetched at the call's start (tickets, stamps, the ready-queue words
// the static TOPK claim leaves unused, token paths): kHdrPrefetchCtas CTAs one chunk each.
constexpr int kHdrPrefetchCtas = 4;
constexpr size_t kHdrPrefetchChunk = (priv::kHdrBytes - priv::kHdrTicketXq) / kHdrPrefetchCtas;
static_assert((priv::kHdrBytes - priv::kHdrTicketXq) % (16 * kHdrPrefetchCtas) == 0,
              "whole 16-B granules per chunk");
__device__ __forceinline__ void warm_params(const IndexerBatchLaunch &L, int idx, int nwarps) {
  constexpr int kLineWords = 16;
  constexpr int kLines = int(sizeof(IndexerBatchLaunch) / 4 / kLineWords); // whole lines
  static_assert(kLines <= 5 * kWarmMaxLines, "five warming warps cover the blob");
  const uint32_t *w = reinterpret_cast<const uint32_t *>(&L);
  uint32_t v[kWarmMaxLines];
#pragma unroll
  for (int j = 0; j < kWarmMaxLines; ++j) {
    const int k = idx + nwarps * j;
    v[j] = k < kLines ? w[k * kLineWords] : 0u;
  }
  uint32_t acc = 0u;
#pragma unroll
  for (int j = 0; j < kWarmMaxLines; ++j)
    acc ^= v[j];
  asm volatile("" ::"r"(acc));
}

// The table warp after the request table (this grid's own state, cold at the call's start; hints
// only, no value is read): logical CTA c < N the SCORE histogram rows (radix tokens) or the group
// maximum row (long requests) of token c, whose first SCORE reductions are then L2 hits; logical
// CTA 4 the call's claim set (SCORE / TOPK claims, the TOPK claim head, the unused queue tail, exit
// counter).
__device__ __forceinline__ void prefetch_call_rows(const IndexerBatchLaunch &L, const BatchShape &s,
                                                   int cta, int lane) {
  constexpr int kClaimCta = 4;
  __syncwarp();
  if (cta < s.n_tokens && (lane == 9 || lane == 10)) {
    const int b = cta / kTokensPerRequest, t = cta % kTokensPerRequest, past = s.past[b];
    if (lane == 9 && score_writes_hist(past, t)) {
      m3idxtc::prefetch_l2_bulk(L.priv + priv::kCoarseHist + size_t(cta) * kCoarseBins * 4,
                                uint32_t(kCoarseBins * 4));
      m3idxtc::prefetch_l2_bulk(L.priv + priv::kFineHist + size_t(cta) * kFineCompactBins * 4,
                                uint32_t(kFineCompactBins * 4));
    } else if (lane == 10 && score_writes_group_max(past)) {
      const PrivLayout lay = priv_layout(L.batch);
      const uint32_t bytes = (uint32_t(m3batch::group_stride(past)) * 4u + 15u) & ~15u;
      if (bytes <= uint32_t(lay.sum_stride) * 4u)
        m3idxtc::prefetch_l2_bulk(L.priv + lay.group_max + size_t(cta) * size_t(lay.sum_stride) * 4,
                                  bytes);
    }
  } else if (cta == kClaimCta && lane == 11) {
    m3idxtc::prefetch_l2_bulk(L.priv + claim_off(s.n_requests, 0), uint32_t(priv::kClaimSetBytes));
  }
  // the CTA of K item b (qkfin: static item b < B on logical CTA kGrid - 1 - b): when request b's
  // tokens complete a block, the block's 16 ring rows (written by earlier index calls: cold at
  // the call's start; this call's own rows are written later by the K item and read back
  // L2-coherently) into L2, so that compress_block's ring loads are L2 hits (a hint for this call's
  // own K item: no value is read; the ring is this kernel's own state)
  if (cta >= kGrid - s.n_requests && lane == 12) {
    const int b = kGrid - 1 - cta, past = s.past[b];
    if (lnum_pool_completes_block(past, kTokensPerRequest)) {
      const int pos0 = kBlockTokens * lnum_pool_completed_block(past);
      static_assert(LNUM_POOL_RING % kBlockTokens == 0, "a block's ring rows are contiguous");
      m3idxtc::prefetch_l2_bulk(
          L.index.idx_tail +
              (size_t(s.rid[b]) * LNUM_POOL_RING + size_t(lnum_pool_ring_slot(pos0))) * kIdxDim,
          uint32_t(kBlockTokens * kIdxDim * 2));
    }
  }
}

// Named barrier of the early QKFIN rehearsal (a CTA without a PROJ unit, compute calls; one use per
// call): the consumers sync, warp 10 (after phases_early) and the table warp (after the early shape
// words) arrive. Named barriers: 0 .. 7 the kernel's, 8 kBarKStamp, 9 kBarProjTicket, 10 / 11 the
// SCORE mailbox's, 12 this one.
constexpr int kBarQkfinEarly = 12;
constexpr int kBarQkfinEarlyThreads = kConsumerThreads + 64;
static_assert(kBarQkfinEarly != qkfin::kBarKStamp && kBarQkfinEarly != proj::kBarProjTicket &&
                  kBarQkfinEarly != score::kBarScoreFlush &&
                  kBarQkfinEarly != score::kBarScoreDone && kBarQkfinEarly < 16,
              "a named barrier of its own");

// All 384 threads of a CTA.
__device__ __forceinline__ void run(const IndexerBatchLaunch &L, uint8_t *dyn) {
  // logical CTA index: a permutation of the blocks (every per-CTA role keyed by it, one writer
  // per word); the NORM token CTAs (PROJ CTAs, norm::token_cta_of) are the
  // first-dispatched blocks, then the CTAs without a PROJ unit
  const int cta = norm::logical_cta(int(blockIdx.x)), tid = threadIdx.x, warp = tid >> 5,
            lane = tid & 31;
  const bool compute = (L.work & kIndexWork) != 0, receive = (L.work & kOwnerWork) != 0;
  proj::ProjCta c{};
  c.bstage_s = m3idxtc::smem_u32(dyn + un::kBStageOff);
  // A lookahead call's NORM token of this CTA (norm_early): its consumer warps start the token item
  // at their first instructions; the entry runs on the producer warps.
  const bool token_cta =
      compute && norm::norm_early(cta, L.index.idx_lookahead, L.index.moe_ag != nullptr);
  // Entry words, on the producer warps (the independent round trips in parallel): warp 11 reads the
  // request table (one round trip; the derived shape words follow the entry), warp 8 the
  // predecessor epoch and (receive) advances the slot's epoch / use-count words of the call's B,
  // warp 9 initializes the barriers and draws the publication ticket, warp 10 advances the private
  // epoch. Every entry store precedes named barrier 7 (the producer warps), then launch_dependents
  // (tid 256), then the producers' arrival on named barrier 5, where the consumers join.
  // A NORM token CTA's consumer warps run the token item first in program order, so that its code
  // lies right after the kernel's first instructions (a call fetches the kernel's code cold: the
  // chain head's first fetches do not jump past the producers' entry code). The item's stores
  // follow its join, barrier 5, which the producers reach after their entry stores and
  // launch_dependents; the producers' entry and every other role are the role split's below.
  if (token_cta && warp < kConsumerWarps) {
    // the token item from the first instructions; its stores follow the join (barrier 5)
    norm::TokenArgs ta;
    ta.table = reinterpret_cast<const int32_t *>(L.batch.requests);
    ta.x_idx = L.index.x_idx;
    ta.input_gamma = L.index.input_gamma;
    ta.moe_ag = L.index.moe_ag;
    ta.img_codes = L.priv + priv::kTokImgCodes;
    ta.img_scales = L.priv + priv::kTokImgScales;
    ta.ticket_x = at<uint32_t>(L.priv, priv::kHdrTicketXq);
    ta.stamp_x = at<uint32_t>(L.priv, priv::kHdrStampX);
    ta.epoch = &s_epoch;
    norm::norm_token_entry(
        ta, cta, tid, dyn, [&](int idx) { warm_params(L, idx, kConsumerWarps - 2); },
        [] { asm volatile("bar.sync 5, %0;" ::"n"(kBlock)
                          : "memory"); },
        [&] {
          // the token CTA's PROJ unit pages (all kRingSlots of pass 0), by tid 0 after the token's
          // ticket: the 132 KB of weights do not stream into this SM while its image stores await
          // their acknowledgement for the ticket's release (the NORM tail -> PROJ gate is the
          // call's critical path); the ring barriers were initialized by warp 9 before barrier 7
          // (each lane fenced its init), which precedes the join (barrier 5)
          proj::proj_issue_first_pages(L.proj_pages,
                                       m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars),
                                       cta, policy::kProjSplits, 0, m3idxtc::kRingSlots);
        });
    if (tid == 0)
      trace(L, cta, kTrNorm);
  }
  TableWords tw{};
  if (warp == kTableWarp) {
    tw = batch_shape_early_warp(s_shape, L.batch, lane);
    if (receive) // n_requests is written: warp 8 advances the slot words of the call's B
      asm volatile("bar.arrive 3, 64;" ::: "memory");
    // a CTA without a PROJ unit: n_requests, past and rid are written, the consumers' early QKFIN
    // rehearsal may read them (barrier kBarQkfinEarly)
    if (compute && cta >= proj_units(policy::kProjSplits))
      asm volatile("bar.arrive %0, %1;" ::"n"(kBarQkfinEarly), "n"(kBarQkfinEarlyThreads)
                   : "memory");
    // the table warp is the entry's longest path: its call-row prefetch hints follow the entry
    // barrier (after the derived shape words) and the PROJ unit's barriers are initialized by warp
    // 10 lane 0 ahead of its part of the phase block (phases_early; neither is an entry store)
  } else if (warp == kConsumerWarps + 2) {
    if (lane == 0) {
      uint32_t *ep = at<uint32_t>(L.priv, priv::kHdrEpoch) + cta;
      const uint32_t e = imb_ld_relaxed(ep) + 1u;
      imb_st_relaxed(ep, e);
      s_epoch = e;
    }
  } else if (warp == kConsumerWarps) {
    // Every global read of this warp's entry is issued before any of them is used, so that they
    // share one round trip: (receive) the slot words, then the predecessor's epoch word (every
    // lane the same address: one request; only lane 0 uses the value), which lane 0 publishes in
    // shared memory before barrier 3 / 7.
    // The receive advance of the slot (advance_receive_epochs) with its reads issued during the
    // request table's round trip: the CTA's attention epoch word and its use-count words of the
    // request counts of this instance's range (lane l: B = l + 1 and l + 33 when that B lies in
    // [kBMin, kBMax]: every call of this instance has such a B, SegRange::check_call traps any
    // other in the table warp before its arrival on barrier 3; reads only, the values of the other
    // B are discarded), then the lane holding the call's B stores the four words. One writer per
    // word (that lane). The other request counts' words (64 - (kBMax - kBMin + 1) cold lines per
    // CTA at the call's start) are not read.
    const uint8_t *ag = L.owner.moe_ag != nullptr ? L.owner.moe_ag : L.index.moe_ag;
    const uint32_t ein = ag != nullptr ? m3ia::moe_input::epoch(ag, cta) : 0u;
    uint8_t *ia = L.owner.peers[0];
    uint32_t u0 = 0u, u1 = 0u, ea = 0u;
    if (receive) {
      // one straight-line block of reads (a lane outside the range reads the attention epoch word
      // again: the same line, no request of its own)
      constexpr int kBLo = SegRange::kBMin, kBHi = SegRange::kBMax;
      const uint32_t *wa = reinterpret_cast<const uint32_t *>(ia + m3ia::arena::kEpochAttn) + cta;
      const uint32_t *w0 =
          (lane + 1 >= kBLo && lane + 1 <= kBHi)
              ? reinterpret_cast<const uint32_t *>(ia + m3ia::arena::epoch_b_off(lane + 1)) + cta
              : wa;
      const uint32_t *w1 =
          (lane + 33 >= kBLo && lane + 33 <= kBHi)
              ? reinterpret_cast<const uint32_t *>(ia + m3ia::arena::epoch_b_off(lane + 33)) + cta
              : wa;
      ea = imb_ld_relaxed(wa);
      u0 = imb_ld_relaxed(w0);
      u1 = imb_ld_relaxed(w1);
    }
    if (lane == 0)
      s_input_epoch = ein;
    if (receive) {
      asm volatile("bar.sync 3, 64;" ::: "memory");
      const int B = s_shape.n_requests;
      if (lane == ((B - 1) & 31)) {
        const uint32_t e = ea + 1u, u = (B <= 32 ? u0 : u1) + 1u;
        imb_st_relaxed(reinterpret_cast<uint32_t *>(ia + m3ia::arena::kEpochAttn) + cta, e);
        imb_st_relaxed(reinterpret_cast<uint32_t *>(ia + m3ia::arena::epoch_b_off(B)) + cta, u);
        imb_st_relaxed(
            reinterpret_cast<uint32_t *>(L.owner.moe_arena + m3moe::arena::epoch_b_off(B)) + cta,
            u);
        imb_st_relaxed(
            reinterpret_cast<uint32_t *>(L.owner.moe_arena + m3moe::arena::kEpochMoe) + cta, e);
      }
    }
  } else if (warp == kConsumerWarps + 1) {
    // the publication ticket first (its value is consumed last), then the ring barriers (lanes
    // 0 .. 3) and, on a PROJ CTA, the unit's first ring pages (weights: plan constants) by lane 0
    // at once, so that the weight stream overlaps the entry and NORM
    uint32_t ticket = 0u;
    if (lane == 6 && compute)
      ticket = atomicAdd(L.pub_ticket, 1u);
    m3idxtc::ring_init_barriers(s_ring_bars); // lanes 0 .. 3 (each fences its initialization)
    __syncwarp();
    if (lane == 0 && compute && cta < proj_units(policy::kProjSplits) && !token_cta)
      proj::proj_issue_first_pages(L.proj_pages,
                                   m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars),
                                   cta, policy::kProjSplits, 0, kEarlyPages);
    if (lane == 4) {
      // code placement only (kEntryPadInsns volatile shared stores of one word of op scratch that
      // no phase uses: between the phase block and the QKFIN dry row)
      entry_pad<kEntryPadInsns>(m3idx::smem_u32(dyn + kEntryPadOff));
      score::ScoreCta sc0{0u, 0u, m3idx::smem_u32(s_score_bars), 0u, 0u, -1};
      score::score_init_barriers(sc0);
      topk::topk_cta_init(&s_topk_bar);
      m3idxtc::mbar_fence_init();
      s_tmem = 0u;
    } else if (lane == 7 && compute && cta < kHdrPrefetchCtas) {
      // the private header's ticket / stamp / ready-queue lines (this grid's own state, cold at
      // the call's start) into L2: the chain's first atomics and polls on them are L2 hits (a hint,
      // no value is read)
      m3idxtc::prefetch_l2_bulk(L.priv + priv::kHdrTicketXq + size_t(cta) * kHdrPrefetchChunk,
                                uint32_t(kHdrPrefetchChunk));
    }
    __syncwarp();
    if (lane == 6)
      s_pub = compute ? m3ia::publication_of_ticket(ticket) : 0u;
  }
  const int free0 = compute ? proj_units(policy::kProjSplits) : 0;
  const bool has_unit = cta < free0;
  // Named barrier 4: the phase block is complete (the consumers sync, warps 8 and 10 arrive).
  constexpr int kBar4Threads = kConsumerThreads + 64;
  if (warp >= kConsumerWarps) {
    if (warp == kConsumerWarps + 2) {
      // warp 10: its entry store (the private epoch) precedes its arrivals on barriers 7 and 5; it
      // does not wait for barrier 7: lane 0 initializes the PROJ unit's barriers (a PROJ CTA) and
      // writes the phase block's launch-parameter fields while the other producer warps finish the
      // entry, then the warp arrives on barrier 4
      asm volatile("bar.arrive 7, %0;" ::"n"(kProducerWarps * 32) : "memory");
      asm volatile("bar.arrive 5, %0;" ::"n"(kBlock) : "memory");
      if (lane == 0) {
        if (has_unit) {
          // the PROJ unit's barriers: first used behind barrier 4 (consumers) and the producer
          // barrier (producers), which this warp's arrivals below precede. Every call of this
          // instance has N <= kSegTokens (SegRange::check_call traps any other before work): its
          // PROJ units take the compact B stages, so their barriers are initialized as for
          // N = kSegTokens (the same test)
          proj::proj_init_barriers(&s_unit_bars, c.bstage_s, norm::kSegTokens);
          m3idxtc::mbar_fence_init();
        }
        phases_early(*reinterpret_cast<Phases *>(dyn + kPhasesOff), L);
      }
      __syncwarp();
      // a CTA without a PROJ unit: the phase block's launch-parameter fields (the QKFIN
      // arguments) are written, the consumers' early QKFIN rehearsal may read them
      if (!has_unit && compute)
        asm volatile("bar.arrive %0, %1;" ::"n"(kBarQkfinEarly), "n"(kBarQkfinEarlyThreads)
                     : "memory");
      asm volatile("bar.arrive 4, %0;" ::"n"(kBar4Threads) : "memory");
    } else {
      asm volatile("bar.sync 7, %0;" ::"n"(kProducerWarps * 32) : "memory"); // every entry store
    }
    if (tid == kConsumerThreads) {
      trace(L, cta, kTrEntry);
      pdl_launch_dependents(); // every entry store of the CTA precedes it (barrier 7)
    }
    if (warp != kConsumerWarps + 2) // warp 10 arrived above
      asm volatile("bar.arrive 5, %0;" ::"n"(kBlock) : "memory");
    if (tid == kConsumerThreads + 32 && has_unit) // the unit's other first pages after the entry
      if (!token_cta) // a NORM token CTA issues its pages after its token's ticket (below)
        proj::proj_issue_first_pages(L.proj_pages,
                                     m3idxtc::make_ring(dyn + m3ia::kOpScratchBytes, s_ring_bars),
                                     cta, policy::kProjSplits, kEarlyPages, m3idxtc::kRingSlots);
    // The derived shape words (part 2 of the table warp) while NORM runs: until they are stored
    // only n_tokens, n_requests, past and rid of s_shape are read (NORM, the slot words, the PROJ
    // geometry, warp 8's phase block). The table warp stores them before its arrival on named
    // barrier 6 (the consumers read them only after bar.sync 6) and before its producer_sync (bar
    // 2: the producers read them only after it); no warp waits for barrier 6 before the phase
    // block.
    if (warp == kTableWarp) {
      batch_shape_late_warp(s_shape, tw, kGrid, lane);
      // the derived words' readers are the consumer warps' SCORE / TOPK phase (barrier 6)
      asm volatile("bar.arrive 6, %0;" ::"n"(kConsumerThreads + 32) : "memory");
      if (compute)
        prefetch_call_rows(L, s_shape, cta, lane);
    }
  } else if (!token_cta) {
    if (warp >= 1 && lane == 0)
      warm_params(L, warp - 1, kConsumerWarps - 1);
    if (compute && !has_unit) {
      // a CTA without a PROJ unit: its static QKFIN item once dry right after the phase block's
      // launch-parameter fields (warp 10) and the call's early shape words (table warp) are
      // written, instead of after the entry and barrier 4: the item's code (cold in a call) is
      // fetched while the entry's round trips are in flight. The dry pass reads only the phase
      // block's QKFIN arguments, n_requests / past / rid of the shape and the QKFIN dry row; it has
      // no global load (prefetches only), store, atomic, wait or release.
      asm volatile("bar.sync %0, %1;" ::"n"(kBarQkfinEarly), "n"(kBarQkfinEarlyThreads) : "memory");
      qkfin::qkfin_rehearse_free(s_shape, cta, tid);
    }
    asm volatile("bar.sync 5, %0;" ::"n"(kBlock) : "memory"); // the producers' entry
  }
  const BatchShape &s = s_shape;
  if (compute && warp < kConsumerWarps && !token_cta) {
    // NORM of the other forms (and lookahead without a predecessor) on its own arguments; a CTA
    // without a PROJ unit lends the (request, slice) items its idle ring. A lookahead call with a
    // predecessor runs every token on the token CTAs: the other CTAs have no item there.
    if (L.index.idx_lookahead == 0 || L.index.moe_ag == nullptr) {
      norm::NormArgs na;
      norm_args_of(na, L, s);
      norm::norm_items(na, s, cta, tid, has_unit ? nullptr : dyn + m3ia::kOpScratchBytes, dyn);
    }
    if (tid == 0)
      trace(L, cta, kTrNorm);
  }
  // The phase arguments: ONE shared copy per CTA (op scratch bytes no phase uses), written in two
  // disjoint parts while the consumers run NORM, instead of a per-thread stack copy: the
  // launch-parameter fields by warp 10 lane 0 (phases_early, during the entry) and the entry-word
  // fields by warp 8 lane 0 (phases_late, after barrier 7). Readers: producers behind producer_sync
  // (bar 2, which warps 8 and 10 join after their writes), consumers behind named barrier 4 (warps
  // 10 and 8 arrive after their writes).
  Phases &p = *reinterpret_cast<Phases *>(dyn + kPhasesOff);
  // Every call of this instance has N <= kSegTokens (SegRange::check_call traps any other before
  // work), so its PROJ units always take the compact B stages (proj_init_barriers initializes them
  // by the same test): the non-compact engine path is not instantiated in this instance.
  static_assert(proj::proj_compact(norm::kSegTokens),
                "the segment's token counts take the compact PROJ stages");
  c.bars = un::bar_addrs(&s_unit_bars);
  if (warp >= kConsumerWarps) {
    if (warp == kConsumerWarps) {
      // the phase block's entry-word fields (warp 10 writes its launch-parameter fields and the
      // PROJ unit's barriers): they read n_tokens / n_requests and the entry words only (ordered by
      // barrier 7), so they overlap the table warp's derived shape words; the producers read those
      // words only after producer_sync (the table warp joins it after storing them), the consumers
      // only after barrier 6
      if (lane == 0)
        phases_late(p, L, s);
      __syncwarp();
      asm volatile("bar.arrive 4, %0;" ::"n"(kBar4Threads) : "memory");
    }
    m3idx::producer_sync();
    // no register reconfiguration: every warp keeps the launch's registers (the kernel's code fits
    // the 168 registers of a thread), so the consumers do not wait for the producer warpgroup
    const int pw = warp - kConsumerWarps;
    if (has_unit && pw == 1)
      run_b_lane(p, s, c, cta);
    // the B lane's warp of a PROJ CTA, after its B stages: a dry pass of the CTA's overflow QKFIN
    // item (qkfin_rehearse_overflow; no side effect), off the consumers' PROJ path
    if (compute && has_unit && pw == 1)
      qkfin::qkfin_rehearse_overflow(s, cta, free0, lane);
    // warp 8 of a PROJ CTA: the unit's split ticket(s) on behalf of its consumers
    if (has_unit && pw == 0)
      proj::proj_ticket_release(p.pp, cta, lane);
    // warp 8 of a CTA that runs a QKFIN item: the item's publication (qkfin_publish), so that the
    // item's consumers go on to SCORE without waiting for the release fence / the atomic
    if (compute && pw == 0) {
      const int item = qkfin::qkfin_item_of(cta, free0, s.n_requests);
      if (item >= 0)
        qkfin::qkfin_publish(p.qa.stamp_k, p.qa.ticket_q, p.qa.stamp_q, item, s.n_requests,
                             p.qa.epoch, lane);
    }
    // warp 8: the CTA's SCORE ticket arrivals on behalf of the consumers (score_ticket_helper; the
    // consumers post one message per request they finish and at least one); a request's last
    // arrivals bring its SCORE ticket to its unit count, the request's TOPK units' claim
    // (topk_claim)
    if (compute && pw == 0)
      score::score_ticket_helper(p.sa, s, score_mbox(dyn), lane, [](int) {});
    // the owner tasks: producer warps 1..3 (warp 1 of a PROJ CTA is the B lane's warp, busy with
    // the gate and its B stages; the CTA's warps 2..3 take the tasks instead); in a compute call
    // only on the PROJ CTAs without a NORM token (the CTAs without a PROJ unit run the QKFIN items
    // and their cold rehearsal, the token CTAs the NORM chain head and then the PROJ units every Q
    // tile waits for: the owner tasks' instruction stream and packet traffic would share those
    // SMs): the residual halves on the warp pairs of the residual CTAs (owner_tasks_run)
    if (receive && pw >= 1 && !(has_unit && pw == 1) && (!compute || (has_unit && !token_cta)))
      owner::owner_tasks_run(p.oa, s, cta, free0, pw, lane);
  } else {
    // the CTA's tensor memory (independent of the phase block) before barrier 4; its readers
    // follow the consumer barrier below
    if (compute && warp == 0)
      m3idxtc::attn::tc_tmem_alloc(m3idxtc::smem_u32(&s_tmem));
    asm volatile("bar.sync 4, %0;" ::"n"(kBar4Threads) : "memory");
    if (compute) {
      m3idx::consumer_sync();
      m3idxtc::attn::tc_fence_after();
      c.tmem = *reinterpret_cast<volatile uint32_t *>(&s_tmem);
      if (has_unit) {
        run_consumer_unit<true>(p, c, dyn, cta, tid);
        // the unit's tensor-memory reads precede SCORE's writes to the same columns
        m3idxtc::attn::tc_fence_before();
        m3idx::consumer_sync();
        if (tid == 0)
          trace(L, cta, kTrProj);
      }
      qkfin::qkfin_items(s, cta, free0, tid,
                         reinterpret_cast<__nv_bfloat16 *>(dyn + kQkfinRowsOff));
      if (tid == 0)
        trace(L, cta, kTrQkfin);
      m3idxtc::attn::tc_fence_after();
      // the table warp's derived shape words (SCORE / TOPK geometry, LPT order, prefixes): read
      // only from here on (NORM, PROJ and QKFIN use n_tokens, n_requests, past and rid)
      asm volatile("bar.sync 6, %0;" ::"n"(kConsumerThreads + 32) : "memory");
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
    } else {
      asm volatile("bar.sync 6, %0;" ::"n"(kConsumerThreads + 32) : "memory"); // once per CTA
    }
  }
  __syncthreads();
  if (tid == 0) {
    if (cta_exit(at<uint32_t>(L.priv, claim_off(s.n_requests, 0)), priv::kLine / 4) && compute) {
      // the call's last CTA (its acq_rel exit atomic follows every CTA's NORM items, gates, PROJ
      // units, QKFIN items, SCORE polls and TOPK claim steps): the NORM item, Q head, SCORE (the
      // TOPK claimers' signal) and PROJ split tickets back at 0
      // One relaxed 16-B store of zeros per four words (each word single-copy atomic, as a
      // relaxed 32-bit store): the request tickets of the instance's at most kBMax = 4
      // requests (words b >= n_requests of the first four are zero already: no call of this
      // layer's arena runs beside this one and every call resets what it used before its exit),
      // and each PROJ tile's kTcMaxPasses pass tickets (the segment's calls use pass 0 only; the
      // other passes are zero already). 20 stores instead of 3 B + 68 (the last CTA runs this code
      // cold, at the call's end).
      static_assert(SegRange::kBMax <= 4 && kTcMaxPasses == 4 && priv::kHdrTicketXq % 16 == 0 &&
                        priv::kHdrTicketQ % 16 == 0 && priv::kHdrTicketScore % 16 == 0 &&
                        priv::kHdrTicketProj % 16 == 0,
                    "the reset words: aligned groups of four");
      const auto zero4 = [](uint32_t *w) {
        asm volatile("st.relaxed.gpu.global.v4.u32 [%0], {%1, %1, %1, %1};" ::"l"(w), "r"(0u)
                     : "memory");
      };
      zero4(at<uint32_t>(L.priv, priv::kHdrTicketXq));
      zero4(at<uint32_t>(L.priv, priv::kHdrTicketQ));
      zero4(at<uint32_t>(L.priv, priv::kHdrTicketScore)); // the TOPK claimers' signal
      uint32_t *tp = at<uint32_t>(L.priv, priv::kHdrTicketProj);
#pragma unroll
      for (int k = 0; k < kTcTiles; ++k)
        zero4(tp + k * kTcMaxPasses);
    }
    if (receive)
      atomicAdd(L.owner.panel_barrier, 1u);
    trace(L, cta, kTrExit);
  }
  if ((L.work & kIndexChainIn) != 0)
    pdl_wait();
}

} // namespace body
} // namespace m3idxb
