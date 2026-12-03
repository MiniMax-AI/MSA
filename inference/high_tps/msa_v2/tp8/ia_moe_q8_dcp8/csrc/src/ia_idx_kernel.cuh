// DCP8 + TP8 index phases of one layer as per-CTA roles of the IA kernel (ia_dcp8_attn.cuh: next to
// the attention phases of the previous layer, or in an index-only launch). Per CTA, in order:
//   NORM (CTAs 0..63, consumers):      Norm(x_idx, input_gamma) -> the MXFP8 index input image
//                                      kXqIdx / kXqIdxScales, rep_arrive(kCntXqReady)
//                                      (index line, 64 per call).
//   index queue (CTAs 136..147):       producers: histogram clear (kCntHistReady) -> the 14 K pages
//                                      of PROJ items 2 c, 2 c + 1 (after kCntXqReady = 64 x epoch)
//                                      -> the claimed SCORE tiles;
//                                      consumers: PROJ items 2 c, 2 c + 1 -> the head's QKFIN on
//                                      the CTA whose arrival completes the head (Q rows as records
//                                      into every rank's Q inbox; K rows to idx_tail + the owner's
//                                      compression + kCntKReady) -> SCORE -> TOPK -> the deferred
//                                      K head when no block completes.
//   SCORE helpers (CTAs 112..135):     producer warp 0 streams the claimed SCORE tiles, the
//                                      consumers score them (in the attention kernel once the CTA's
//                                      OPROJ is done).
//   TOPK (CTAs 132..147):              token t's lower half of local slots on CTA 132 + t, its
//                                      upper half, the merge of the halves, the candidate
//                                      exchange, the eight-list merge and the selection records on
//                                      CTA 140 + t.
// Epoch: every CTA's words of arena::kEpochAttn (the record tag) and arena::kEpochB (the use count
// of the call's request count, the multiplier of the counter targets) advance by one in the kernel
// that runs the index of a layer (launch flag kIaHasIdx).
#include "fused.cuh"
#include "ia_idx_ops.cuh"

namespace m3ia {
namespace idx {

// SCORE CTAs of a call: the index queue, plus the OPROJ helpers when the rank's tiles outnumber the
// SCORE CTAs (with fewer, the queue CTAs claim them all before a helper finishes its attention
// work; the helper then exits at once and frees its SM for the next kernel).
__device__ __forceinline__ bool is_score_cta(int cta, int P, int rank) {
  return cta >= kIdxCta0 || (cta >= kScoreCta0 && ntiles_local(P, rank) >= kScoreCtas);
}

// The queue CTA that finishes the K head when no block completes (c = 3: one of the Q head 0 CTAs,
// never an upper TOPK / merge CTA; a TOPK lower half only for tokens with >= kTopkSplitMinSlots
// local slots).
constexpr int kKFinishLateC = 3;
static_assert(
    kIdxCta0 + kKFinishLateC < kTopkCta0 &&
        kProjItemsPerCta * kKFinishLateC < kProjItemsPerHead * kKHead,
    "the late K finish runs on a queue CTA outside the merge CTAs and the K head's own PROJ CTAs");

// Producers of index queue CTA c: the histogram clear, the projection pages, then (warp 0) the
// claimed SCORE tiles. epoch_bw: the shared use-count word (the producers wait on counters only,
// whose targets it multiplies).
__device__ __forceinline__ void producer_main(const MegaArgs &args, uint8_t *arena,
                                              const RingI &ring, uint8_t *scratch, int c,
                                              const uint32_t *epoch_bw, int P, int *tile_q) {
  ProducerI prod = make_producer_idx(ring);
  score_clear_hist_producer(arena, c, prod.ptid);
  produce_idx_proj_pages(args, arena, scratch, prod, epoch_bw, c);
  if (prod.ptid >= 32)
    return;
  produce_score_tiles(args, arena, prod, tile_q, epoch_bw, P);
}

// Producers of a SCORE helper CTA (112..135): warp 0 streams the claimed SCORE tiles (the ring
// starts at item 0).
__device__ __forceinline__ void producer_score(const MegaArgs &args, uint8_t *arena,
                                               const RingI &ring, const uint32_t *epoch_bw, int P,
                                               int *tile_q) {
  ProducerI prod = make_producer_idx(ring);
  if (prod.ptid >= 32)
    return;
  produce_score_tiles(args, arena, prod, tile_q, epoch_bw, P);
}

// SCORE and the CTA's TOPK part (all 256 consumer threads of a SCORE CTA, after its own earlier
// phases).
__device__ __forceinline__ void score_topk_consumer(const MegaArgs &args, uint8_t *arena,
                                                    const RingI &ring, ConsumerI &cons,
                                                    uint8_t *scratch, const int *tile_q, int cta,
                                                    uint32_t epoch, uint32_t epoch_b, int P,
                                                    int tid, int lane, int warp) {
  consumer_score(args, arena, ring, cons, scratch, tile_q, cta, epoch, epoch_b, P, tid, lane, warp);
  if (cta >= kTopkCta0)
    topk_merge_token(args, arena, epoch, cta - kTopkCta0, P, scratch, tid, lane, warp);
  else if (cta >= kTopkHalfCta0)
    topk_half_token(args, arena, epoch, cta - kTopkHalfCta0, P, scratch, tid, lane, warp);
}

// Consumers of a SCORE helper CTA (112..135): SCORE from ring item 0, then the token's TOPK lower
// half on 132..135.
__device__ __forceinline__ void helper_consumer(const MegaArgs &args, uint8_t *arena,
                                                const RingI &ring, uint8_t *scratch,
                                                const int *tile_q, int cta, uint32_t epoch,
                                                uint32_t epoch_b, int P, int tid, int lane,
                                                int warp) {
  ConsumerI cons{ring, 0u};
  score_topk_consumer(args, arena, ring, cons, scratch, tile_q, cta, epoch, epoch_b, P, tid, lane,
                      warp);
}

// Consumers of index queue CTA c: PROJ items 2 c, 2 c + 1 (both of local head c / 4), the head's
// QKFIN when the CTA's arrival completes the head (the K head is deferred past SCORE / TOPK when no
// block completes this call), SCORE, and the token's TOPK part on the TOPK CTAs.
__device__ __forceinline__ void queue_consumer(const MegaArgs &args, uint8_t *arena,
                                               const RingI &ring, uint8_t *scratch,
                                               const int *tile_q, int c, uint32_t epoch,
                                               uint32_t epoch_b, int P, int tid, int lane,
                                               int warp) {
  const int cta = kIdxCta0 + c;
  const int h = (kProjItemsPerCta * c) / kProjItemsPerHead;
  QkfinPre pre;
  qkfin_prefetch(args, h, lane, warp, pre);
  ConsumerI cons{ring, 0u};
  // No block completes this call: the K head's finish (idx_tail rows, kCntKReady) gates nothing of
  // the call, and it runs at the end of queue CTA kKFinishLateC instead of on the K head's
  // last-arriving CTA (a TOPK / merge CTA), which then leaves its SM as soon as its records are
  // written.
  const bool no_block = data_rows_of(P) <= ready_rows_of(P);
  const bool defer_k = h == kKHead && no_block;
  // Pass 0, while the consumers wait for the index input image: a warm pass of the once-per-call
  // straight-line code that follows the PROJ pages on the critical path, with every global store
  // disabled, so that pass 1 runs it from a warm instruction cache (one inlined copy of each serves
  // both passes): the joint fold (on the zero partials: no kQkProj row stored, no row flagged, no
  // replay) on every queue CTA, and on the Q-head CTAs (any of which can be its head's last
  // arriver) the Q head's QKFIN (the Q row stage moved above the PROJ regions, no records sent; the
  // kQkProj rows it reads are stale and its results are dropped). Pass 1: the PROJ pages of items 2
  // c, 2 c + 1 (interleaved), the fold, the head arrival and the head's QKFIN on its last arriver.
  const bool q_head = h != kKHead;
  ProjAcc acc;
  acc.clear();
#pragma unroll 1
  for (int pass = 0; pass < 2; ++pass) {
    const bool warm = pass == 0;
    if (!warm)
      proj_pages_pair(cons, scratch, acc, lane, warp);
    proj_fold_pair(args, scratch, kProjItemsPerCta * c, acc, tid, lane, warp, warm);
    if (!warm) {
      if (tid == 0) {
#pragma unroll
        for (int p = 0; p < kProjPages; ++p)
          mbar_inval(smem_u32(scratch + kXqStageBarOff) + 8u * uint32_t(p));
      }
      const bool last = proj_head_arrive(arena, scratch, h, epoch_b, tid);
      if (!last || defer_k)
        break;
      if (!q_head) {
        k_head_finish(args, scratch, P, epoch, tid, lane, warp, pre);
        break;
      }
    } else if (!q_head) {
      continue;
    }
    qkfin_head(args, scratch, h, P, epoch, lane, warp, pre, warm);
  }
  score_topk_consumer(args, arena, ring, cons, scratch, tile_q, cta, epoch, epoch_b, P, tid, lane,
                      warp);
  if (no_block && c == kKFinishLateC) {
    // the K head's eight items are complete once its line reached 8 x the use count (their CTAs
    // arrive after storing the rows; the acquire orders the row reads below)
    QkfinPre kpre;
    qkfin_prefetch(args, kKHead, lane, warp, kpre);
    if (tid == 0)
      Counter::at(arena, kCntHead + kKHead).spin(uint32_t(kProjItemsPerHead) * epoch_b);
    consumer_sync();
    k_head_finish(args, scratch, P, epoch, tid, lane, warp, kpre);
  }
}

} // namespace idx
} // namespace m3ia
