#pragma once
// DCP8 + TP8 IA kernel body: one launch per rank and layer pair. The kernel runs the attention half
// of layer ir (the rest: NORM, PROJ, QKFIN, ATTN items, COMBINE, OPROJ, OWNER) and / or the index
// half of layer ix (the block selection of that layer, published as selection records into its
// arena), as selected by the launch flags (kIa*). Phases of the attention half per CTA:
//   NORM (CTAs 0..15: token x two slices) -> PROJ (CTAs 0..135: 17 heads x 8 tile pairs) -> QKFIN
//   (CTAs 80..113, Q all-gather; TP8: CTAs 46..79)
//   -> ATTN items (token, local split, head group) round-robin over CTAs 0..135 -> COMBINE (CTAs
//   0..127 = token x own head) -> OPROJ (CTAs 0..111, one 64-row chunk each) -> OWNER (producer
//   warps of CTAs 0..55, two (token, chunk) tasks each; OPROJ CTAs 56..111 exit after their RS
//   records) + all-gather records.
// The index half of layer ix (ia_idx_kernel.cuh): its NORM on CTAs 16..79 (consumers, before their
// PROJ), the index queue on CTAs 136..147 (producers: histogram clear, the 14 projection pages, the
// claimed SCORE tiles; consumers: PROJ, QKFIN, SCORE, TOPK / exchange / merge and the selection
// records), which take no attention part and exit after their index work, and the OPROJ helpers
// 112..135, which join the SCORE (claiming tiles from the same counter) and the TOPK lower halves
// (132..135) once their OPROJ is done, on the index ring and with the TMEM (which the attention
// half uses only on the OPROJ CTAs 0..111). Every index-half read is allowed before the grid wait
// (the ring row behind the predecessor MoE's NORM stamp, that MoE's all-gather packets,
// epoch-tagged records, constants), so the queue CTAs wait at entry and trigger at once, and the
// helpers trigger before their index work; the index chain may outlast the attention half, holding
// SMs into the next MoE kernel.
//
// The NORM CTAs are the lowest block ids: with the predecessor MoE triggering this launch at its
// entry, they take the SMs its shared-expert CTAs release first and sit decoded-and-ready (residual
// row, gamma, a warm-up pass over the NORM code) when the all-gather packets arrive; the other CTAs
// follow as the MoE's routed CTAs finish.
//
// Epochs. The index half advances the per-CTA epoch and use-count words of layer ix's slot (its IA
// arena and its MoE arena: ld + 1, st) and tags that layer's records with the new value; the
// attention half only reads the words of ir's slot, which the kernel that ran idx(ir) advanced (the
// predecessor but one, or, under kIaEntryWait, the direct predecessor, whose completion the entry
// wait establishes), and the epoch word of the predecessor MoE's arena (MegaArgs::moe_ag, the slot
// of layer ir - 1, advanced two kernels earlier) for the records and stamps it decodes.
#include "fused.cuh"
#include "ia_attn_ops.cuh"
#include "ia_idx_kernel.cuh"
#include "ia_shape.cuh"
#include "moe_m3_abi.h"

namespace m3ia {

// OWNER CTAs: two (token, chunk) tasks each (coll::owner_chunk_pair_producer), so 56 of the 112
// OPROJ CTAs with eight tokens; the OPROJ CTAs above exit after their RS records.
template <class Shape> __host__ __device__ constexpr int owner_pair_ctas(const Shape &s) {
  return (owner_ctas(s) + 1) / 2;
}

// Chained form (kIaChained): the residual row Y of token tok is read after the predecessor MoE's
// NORM stamp of the token (released after its row's bulk store completed) reached this call's
// epoch; the async-proxy row read is ordered behind the acquire.
__device__ __forceinline__ void wait_y_ready(const uint8_t *moe_arena, int tok,
                                             const uint32_t *epoch_w) {
  const uint32_t *w = reinterpret_cast<const uint32_t *>(moe_arena + m3moe::arena::kStamps) +
                      m3moe::norm_token_stamp(tok);
  uint32_t v = ld_relaxed_gpu(w);
  const uint32_t e = epoch_get(epoch_w);
  while (static_cast<int32_t>(v - e) < 0)
    v = ld_relaxed_gpu(w);
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Chained form: the x row (the predecessor MoE's hidden row) of token t from the all-gather packets
// of the kWorld owners in the MoE arena (this rank's own slot included), decoded into the NORM
// staging row. A packet is one 64-row page: kMoeAgRecPerPage data records of 8 bf16 whose top bit
// carries the generation, plus a header record with the displaced bits and the epoch
// (m3moe::moe_inbox2_off).
__device__ __forceinline__ void norm_x_from_ag(const MegaArgs &a, uint32_t epoch, int t,
                                               uint8_t *smem, int tid) {
  namespace mo = m3moe;
  constexpr int kRecPage = mo::kMoeAgRecPerPage;
  constexpr int kPerOwner = mo::kDownPagesPerSlice * kRecPage;
  constexpr int kTotal = kWorld * kPerOwner;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  static_assert(mo::kDownRowsPerPage == 8 * kRecPage &&
                    mo::kMoeAgPacketRecPerPage == kRecPage + 1 && kPer <= 4,
                "MoE all-gather packets: owners x pages x (8 rows-of-8 + header)");
  static_assert(kPerOwner % 8 == 0 && kRecPage == 8 && kTotal % 8 == 0 && kConsumerThreads % 8 == 0,
                "page record groups are aligned 8-lane groups");
  static_assert(
      mo::kWorld == kWorld && mo::kOwnerRows == kOwnerRows &&
          mo::kDownPagesPerSlice == kOwnerChunks,
      "the MoE owner slices are the attention owner slices (8 owners x 14 pages of 64 rows)");
  const bool leader = (tid & 7) == 0;
  uint8_t *xs = smem + proj::kNormXOff;
  const uint32_t gen = ((epoch + 1u) >> 1) & 1u;
  const uint8_t *src[kPer];
  uint32_t soff[kPer], sh[kPer];
  uint64_t lo[kPer], hi[kPer], hlo[kPer], hhi[kPer];
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads < kTotal ? tid + j * kConsumerThreads : 0;
    const int owner = i / kPerOwner, w = i - owner * kPerOwner, part = w / kRecPage,
              rl = w - part * kRecPage;
    src[j] = a.moe_ag + mo::arena::moe_inbox2_off(epoch, owner, t, part * (kRecPage + 1) + rl);
    soff[j] = uint32_t(owner * kOwnerRows + part * mo::kDownRowsPerPage + 8 * rl) * 2u;
    sh[j] = uint32_t(rl);
    hlo[j] = 0u;
    hhi[j] = 0u;
    if (tid + j * kConsumerThreads < kTotal) {
      pending |= 1u << j;
      ld_rec(src[j], lo[j], hi[j]);
      if (leader)
        ld_rec(src[j] + kRecPage * mo::kRecBytes, hlo[j], hhi[j]);
    }
  }
  uint32_t valid = pending;
  while (__any_sync(0xffffffffu, pending != 0u)) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const uint64_t gh = __shfl_sync(0xffffffffu, hhi[j], (tid & 31) & ~7);
      if ((pending >> j) & 1u) {
        const bool d = uint32_t(hi[j] >> 63) == gen, h = uint32_t(gh >> 32) == epoch;
        if (d && h)
          pending &= ~(1u << j);
        else {
          if (!d)
            ld_rec(src[j], lo[j], hi[j]);
          if (!h && leader)
            ld_rec(src[j] + kRecPage * mo::kRecBytes, hlo[j], hhi[j]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const uint64_t ghl = __shfl_sync(0xffffffffu, hlo[j], (tid & 31) & ~7);
    if ((valid >> j) & 1u) {
      const uint32_t last =
          (uint32_t(hi[j] >> 32) & 0x7fffffffu) | (((uint32_t(ghl) >> sh[j]) & 1u) << 31);
      *reinterpret_cast<uint4 *>(xs + soff[j]) =
          make_uint4(uint32_t(lo[j]), uint32_t(lo[j] >> 32), uint32_t(hi[j]), last);
    }
  }
  fence_proxy_async();
  consumer_sync();
}

__shared__ uint32_t g_epoch;    // the attention half's epoch (ir's arena word)
__shared__ uint32_t g_epoch_x;  // the index half's epoch (ix's arena word after the advance)
__shared__ uint32_t g_epoch_b;  // the attention half's use count of the call's request count
                                // (ir's kEpochB word)
__shared__ uint32_t g_epoch_xb; // the index half's use count (ix's kEpochB word after the advance)
__shared__ uint32_t g_epoch_ag; // the predecessor MoE arena's epoch (MegaArgs::moe_ag): its
                                // packets, stamps and rows
__shared__ __align__(8) uint64_t g_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_xq_bar[attn::kQkMaxItems];
__shared__ __align__(8) uint64_t g_norm_bar[2];
__shared__ attn::AttnPlan g_plan;
// The call's committed rows (past_of(ir)): read once by the producers at entry and published to the
// consumers with the plan (barrier 3), so no item waits on its own L2 read of the word.
__shared__ int g_past;
// PROJ packed-xq issue claim: zeroed by tid 0 before the launch's __syncthreads; the one lane-0
// poller whose atomicExch returns 0 issues every page of its CTA, the other pollers return.
__shared__ uint32_t g_xq_issued;
// OPROJ CTAs: the TMEM address of the OPROJ A images (tcgen05.alloc at entry by consumer warp 0)
// and the barrier of the producers' TMEM stores (kProducerWarps arrivals, phase 0;
// attn::oproj_tmem_fill / op_oproj_dcp8).
__shared__ uint32_t g_otmem;
__shared__ __align__(8) uint64_t g_otmem_bar;

__shared__ __align__(8) uint64_t g_idx_ring_bars[2 * idx::kIdxRingSlots];
__shared__ __align__(8) uint64_t g_idx_norm_bars[2];
__shared__ int g_idx_tile_q[idx::kIdxRingSlots]; // the SCORE tile of each index ring item (-1 = the
                                                 // terminal item)

// The index-input NORM of layer ix, task cta < 64 = (token, slice) (consumers of CTA idx_norm_base
// + task, the 64 block ids above the attention NORM CTAs): the MXFP8 image of Norm(x_idx,
// input_gamma) into ix's arena (kXqIdx / kXqIdxScales) and one arrival on its kCntXqReady line. The
// input row: with lookahead the ring row two layers back (behind the predecessor MoE's NORM stamp
// when that MoE wrote it); without lookahead the layer's own attention input X = h + Y, h from the
// predecessor MoE's all-gather packets (chained) or from the x tensor (the first kernel of a call),
// Y the residual row (behind the stamp when chained); the FP32 sum feeds the norm. epoch_ag: the
// predecessor MoE arena's epoch word (the tag of its packets and stamps).
template <class Shape>
__device__ __forceinline__ void norm_idx_x(const Shape &shape, const MegaArgs &ix, uint8_t *arena_x,
                                           uint8_t *smem, uint32_t *epoch_ag, int cta, int tid,
                                           int lane, int warp) {
  const int tok = tok_of_task(cta, shape.n()), slice = slice_of_task(cta, shape.n());
  const uint32_t barA = smem_u32(&g_idx_norm_bars[0]), barB = smem_u32(&g_idx_norm_bars[1]);
  static_assert(arena::kXqIdxScales - arena::kXqIdx == arena::kXqAttnScales - arena::kXqAttn,
                "the index input image mirrors the attention image layout");
  uint8_t *img = arena_x + (arena::kXqIdx - arena::kXqAttn);
  if (ix.idx_lookahead != 0) {
    if (tid == 32) {
      if (ix.moe_ag != nullptr)
        wait_y_ready(ix.moe_ag, tok, epoch_ag);
      proj::norm_stage_issue_idx(ix.x_idx, ix.input_gamma, tok, slice, smem, barA, barB);
    }
    proj::norm_quant_image_attn_staged<false, proj::kNormGIdxOff>(kRmsNormEps, tok, slice, img,
                                                                  nullptr, smem, proj::kNormXIdxOff,
                                                                  barA, barB, tid, lane, warp);
  } else if (ix.moe_ag != nullptr) {
    if (tid == 32) {
      proj::norm_gamma_issue(ix.input_gamma, slice, smem, barB);
      wait_y_ready(ix.moe_ag, tok, epoch_ag);
      proj::norm_rows_issue(ix.x, ix.residual, tok, smem, barA, barB, false);
    }
    norm_x_from_ag(ix, epoch_get(epoch_ag), tok, smem, tid);
    proj::norm_quant_image_attn_staged<true, proj::kNormGOff>(
        kRmsNormEps, tok, slice, img, nullptr, smem, proj::kNormXOff, barA, barB, tid, lane, warp);
  } else {
    if (tid == 32)
      proj::norm_stage_issue(ix.x, ix.residual, ix.input_gamma, tok, slice, smem, barA, barB);
    proj::norm_quant_image_attn_staged<true, proj::kNormGOff>(
        kRmsNormEps, tok, slice, img, nullptr, smem, proj::kNormXOff, barA, barB, tid, lane, warp);
  }
  rep_arrive(arena_x, kCntXqReady, tid);
}

// Shape: the batch shape of the call (ia_shape.cuh); every role range below is a function of it.
template <class Shape>
__device__ __forceinline__ void attn_dcp8_body(const MegaArgs &ix, const MegaArgs &ir, int flags,
                                               uint8_t *dyn) {
  uint8_t *smem = dyn;
  uint8_t *ring_mem = dyn + kOpScratchBytes;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const bool has_x = (flags & kIaHasIdx) != 0, has_r = (flags & kIaHasRest) != 0;
  Shape shape;
  shape.load(has_r ? ir : ix);
  // The index NORM's 64 (token, slice) tasks run on CTAs idx_norm_base .. + 63, right above the
  // attention NORM CTAs: the attention NORM CTAs 0..15 (the first the predecessor MoE releases) go
  // straight to their attention NORM, and the next 64 block ids (still early-landing PROJ CTAs,
  // whose consumers wait for the attention NORM's image anyway) take the index NORM. Task = cta -
  // idx_norm_base.
  const int idx_norm_base = norm_attn_ctas(shape, proj::kNormAttnSlices);
  const int idx_norm_task = cta - idx_norm_base;
  const bool is_norm_idx =
      has_x && idx_norm_task >= 0 && idx_norm_task < shape.n() * proj::kNormSlices;
  const bool is_queue = has_x && cta >= idx::kIdxCta0;
  const int qc = cta - idx::kIdxCta0;
  const int Px = has_x ? past_of(ix) : 0;
  // the SCORE CTAs: the queue CTAs, and the OPROJ helpers 112..135 when the tiles outnumber the
  // SCORE CTAs
  const bool is_score = has_x && idx::is_score_cta(cta, Px, ix.rank);
  // Chained form: the x rows come from the predecessor MoE's all-gather packets and its NORM stamps
  // gate the residual rows, so the consumers' grid wait moves to the launch trigger; unchained,
  // every role waits at entry.
  const bool chained = has_r && (flags & kIaChained) != 0;
  if (flags & kIaEntryWait)
    pdl_wait();
  uint8_t *arena = ir.peers[ir.rank];   // the attention half's arena (layer ir)
  uint8_t *arena_x = ix.peers[ix.rank]; // the index half's arena (layer ix)
  const int H = kMaxHeads;
  const int norm_cta = cta - attn::resid_base(H);
  const bool is_norm =
      has_r && norm_cta >= 0 && norm_cta < norm_attn_ctas(shape, proj::kNormAttnSlices);
  const bool is_proj = has_r && cta < attn::proj_ctas(H);
  // Epoch words (tid kEpochTid, and tid 32 = the plan builder's lane 0): the index half's words,
  // advanced below, and the attention half's words, read only (the kernel that ran idx(ir) advanced
  // them); when both halves work on one arena (a layer on its own) the attention half uses the
  // advanced values. Two words per arena and CTA: the epoch (the tag of the records) and the use
  // count of the call's request count (the multiplier of the counter targets). The predecessor MoE
  // arena's epoch (its packets, stamps and rows; advanced by the kernel that ran the index half of
  // that MoE's layer, complete) is read when the arena is given.
  constexpr int kEpochTid = 64;
  const size_t eb_off = arena::epoch_b_off(shape.counter_b());
  const size_t meb_off = m3moe::arena::epoch_b_off(shape.counter_b());
  uint32_t epoch_x_prev = 0u, epoch_r = 0u, epoch_xb_prev = 0u, epoch_rb = 0u, epoch_ag = 0u;
  if (tid == kEpochTid || tid == 32) {
    if (has_x) {
      epoch_x_prev =
          ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena_x + arena::kEpochAttn) + cta);
      epoch_xb_prev = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena_x + eb_off) + cta);
    }
    if (has_r) {
      const bool same = has_x && arena_x == arena;
      epoch_r =
          same
              ? epoch_x_prev + 1u
              : ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::kEpochAttn) + cta);
      epoch_rb = same ? epoch_xb_prev + 1u
                      : ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + eb_off) + cta);
    }
    const uint8_t *ag = has_r ? ir.moe_ag : ix.moe_ag;
    if (ag != nullptr)
      epoch_ag =
          ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(ag + m3moe::arena::kEpochMoe) + cta);
  }
  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&g_norm_bar[0]), 1);
    mbar_init(smem_u32(&g_norm_bar[1]), 1);
    mbar_fence_init();
  }
  if (is_norm_idx && tid == 0) {
    mbar_init(smem_u32(&g_idx_norm_bars[0]), 1);
    mbar_init(smem_u32(&g_idx_norm_bars[1]), 1);
    mbar_fence_init();
  }
  if (is_score)
    idx::ring_init_barriers_idx(g_idx_ring_bars);
  if (is_queue && tid == kConsumerThreads + 40) {
#pragma unroll
    for (int p = 0; p < kProjPages; ++p)
      mbar_init(smem_u32(dyn + idx::kXqStageBarOff) + 8u * uint32_t(p), 1);
    mbar_fence_init();
  }
  if (tid == 0) {
    g_epoch = 0u;
    g_epoch_x = 0u;
    g_epoch_b = 0u;
    g_epoch_xb = 0u;
    g_epoch_ag = 0u;
    g_xq_issued = 0u;
#pragma unroll
    for (int i = 0; i < attn::kQkMaxItems; ++i)
      mbar_init(smem_u32(&g_xq_bar[i]), 1);
    mbar_init(smem_u32(&g_otmem_bar), kProducerWarps);
    mbar_fence_init();
  }
  ring_init_barriers(g_ring_bars);
  // OPROJ CTA: consumer warp 0 allocates the TMEM of the OPROJ A images (the CTA is alone on its SM
  // and the attention half has no other TMEM user, so the allocation does not wait); the address is
  // read after the barrier below.
  if (has_r && warp == 0 && attn::oproj_dcp_tiles(cta) > 0) {
    __syncwarp();
    attn::oproj_tmem_alloc(smem_u32(&g_otmem));
  }
  // The attention plan (selection counts, split metadata, local slot lists) is built by the
  // producers after their first ring of PROJ pages (below), not ahead of this barrier: no thread
  // waits on the selection records before the CTA's weight stream starts. Late PROJ CTAs (the last
  // dispatched) issue that first ring before this barrier, behind the ring barrier init only
  // (producer barrier), so the epoch-word loads ahead of the barrier do not delay their weights;
  // the ring and the page-1 scale window have no other user before the PROJ.
  const bool early_pages = is_proj && cta >= attn::kProjLateCta0;
  if (early_pages && warp >= kConsumerWarps) {
    producer_sync();
    Producer early = make_producer(make_ring(ring_mem, g_ring_bars));
    attn::produce_qk_pages(early, ir.qk_pages, cta, smem_u32(smem + attn::kQkWscOff), 0,
                           attn::kQkFirstPages);
  }
  __syncthreads();
  if (tid == kEpochTid) {
    if (has_x) {
      const uint32_t e = epoch_x_prev + 1u, eb = epoch_xb_prev + 1u;
      st_relaxed_gpu(reinterpret_cast<uint32_t *>(arena_x + arena::kEpochAttn) + cta, e);
      st_relaxed_gpu(reinterpret_cast<uint32_t *>(arena_x + eb_off) + cta, eb);
      if (ix.moe_arena != nullptr) { // the layer's MoE arena carries the same words
        st_relaxed_gpu(reinterpret_cast<uint32_t *>(ix.moe_arena + m3moe::arena::kEpochMoe) + cta,
                       e);
        st_relaxed_gpu(reinterpret_cast<uint32_t *>(ix.moe_arena + meb_off) + cta, eb);
      }
      epoch_publish(&g_epoch_x, e);
      epoch_publish(&g_epoch_xb, eb);
    }
    if (has_r) {
      epoch_publish(&g_epoch, epoch_r);
      epoch_publish(&g_epoch_b, epoch_rb);
    }
    if ((has_r ? ir.moe_ag : ix.moe_ag) != nullptr)
      epoch_publish(&g_epoch_ag, epoch_ag);
  }

  // Index-only form: the index half (the index NORM on CTAs 16..79 and the index queue) after the
  // grid wait and the trigger at entry.
  if (!has_r) {
    pdl_wait();
    if (tid == 0)
      pdl_launch_dependents();
    if (warp >= kConsumerWarps) {
      setmaxnreg_producer();
      if (is_queue) {
        const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
        idx::producer_main(ix, arena_x, ring_idx, dyn, qc, &g_epoch_xb, Px, g_idx_tile_q);
      } else if (is_score) {
        const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
        idx::producer_score(ix, arena_x, ring_idx, &g_epoch_xb, Px, g_idx_tile_q);
      }
      return;
    }
    setmaxnreg_consumer();
    if (is_norm_idx) {
      norm_idx_x(shape, ix, arena_x, smem, &g_epoch_ag, idx_norm_task, tid, lane, warp);
    } else if (is_queue) {
      const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
      idx::queue_consumer(ix, arena_x, ring_idx, dyn, g_idx_tile_q, qc, epoch_get(&g_epoch_x),
                          epoch_get(&g_epoch_xb), Px, tid, lane, warp);
    } else if (is_score) {
      const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
      idx::helper_consumer(ix, arena_x, ring_idx, dyn, g_idx_tile_q, cta, epoch_get(&g_epoch_x),
                           epoch_get(&g_epoch_xb), Px, tid, lane, warp);
    }
    return;
  }
  uint32_t epoch = 0u;
  const Ring ring = make_ring(ring_mem, g_ring_bars);

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    if (is_queue) {
      // index queue CTA: the index half's producer (histogram clear, projection pages, SCORE
      // tiles), nothing else
      pdl_wait();
      const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
      idx::producer_main(ix, arena_x, ring_idx, dyn, qc, &g_epoch_xb, Px, g_idx_tile_q);
      return;
    }
    Producer prod = make_producer(ring);
    const int P = past_of(ir); // a per-step input written before the call
    // The CTA's first ring of PROJ pages (plan constants) before the selection-dependent setup
    // (late PROJ CTAs: issued ahead of the launch barrier).
    if (early_pages)
      prod.item = uint32_t(attn::kQkFirstPages);
    else if (is_proj)
      attn::produce_qk_pages(prod, ir.qk_pages, cta, smem_u32(smem + attn::kQkWscOff), 0,
                             attn::kQkFirstPages);
    epoch = epoch_get(&g_epoch);
    if (prod.ptid == 0)
      g_past = P; // ordered before barrier 3's arrive below
    // The plan counts (producer warp 1), the local slot lists and the split metadata (every
    // producer warp, two tokens each) in one selection-record round trip, published to the
    // consumers by barrier 3.
    attn::attn_plan_lids_build(ir, arena, epoch, g_plan, prod.ptid >> 5, prod.ptid & 31);
    producer_sync();
    asm volatile("barrier.cta.arrive 3, %0;" ::"n"(kBlock) : "memory");
    attn::kv_prefetch_selected_dcp8(ir, g_plan, cta, prod.ptid, P);
    if (is_proj)
      attn::produce_qk_pages(prod, ir.qk_pages, cta, smem_u32(smem + attn::kQkWscOff),
                             attn::kQkFirstPages, attn::kQkMaxItems);
    const int nitems = attn::attn_items(g_plan);
    pdl_wait();
    // Launch trigger: the predecessor MoE has completed (this wait), so the next MoE kernel may be
    // launched now; its CTAs take the SMs this grid's CTAs release as they finish. The consumers'
    // wait before their exit stays.
    if (prod.ptid == 0)
      pdl_launch_dependents();
    // One-deep pipeline: the KV gather of the CTA's next item is in flight while this item's PV
    // runs.
    constexpr int kItemCtas = attn::kAttnItemCtas;
    // the CTA's item positions: islot, islot + kItemCtas, ... (attn::attn_item_slot)
    const int islot = cta < kItemCtas ? attn::attn_item_slot(cta) : kItemCtas;
    const bool has_items = cta < kItemCtas && islot < nitems;
    // Early resident Wo half pages (OPROJ CTAs with one to three items): the pages in ring slots no
    // item of the CTA uses are issued during the first item (producer thread 0, after the item's KV
    // gathers), the pages whose slots only item 0 used at the start of item 1, the others after the
    // CTA's last item or at barrier 9 (below).
    const int n_cta_items = has_items ? (nitems - 1 - islot) / kItemCtas + 1 : 0;
    const uint32_t wo_early0 =
        attn::oproj_dcp_tiles(cta) > 0 && has_items ? attn::oproj_early_half_mask(n_cta_items) : 0u;
    // CTAs with two or three items: the pages whose slots only item 0 still used (slot 3) follow at
    // item 1's start
    const uint32_t wo_early1 = attn::oproj_dcp_tiles(cta) > 0 && n_cta_items >= 2
                                   ? attn::oproj_early_half_mask(n_cta_items, 1) & ~wo_early0
                                   : 0u;
    const uint32_t wo_early = wo_early0 | wo_early1;
    // Mid-item pages (OPROJ CTAs with items, calls with one item round): the half pages between the
    // item scratch and the ring slots the CTA's items take, copied once the consumers' first item
    // has its Q image (attn::oproj_mid_half_mask, attn::kOMidBarrier). With a second item round
    // they follow the CTA's last item instead (attn::kWoAfterItemsMask): their copies would compete
    // with the second round's KV gathers.
    const uint32_t wo_mid = attn::oproj_dcp_tiles(cta) > 0 && has_items && nitems <= kItemCtas
                                ? (n_cta_items == 1 ? attn::kWoMidMask1 : attn::kWoMidMaskN)
                                : 0u;
    // After the CTA's last item (barrier 13 inside its produce_pv_item): every half page that
    // avoids the PV record stage and was not issued early or mid-item
    // (attn::oproj_resident_issue_after_items); barrier 9 then issues half page 1 only.
    const uint32_t wo_after = attn::oproj_dcp_tiles(cta) > 0 && has_items
                                  ? attn::kWoAfterItemsMask & ~(wo_early | wo_mid)
                                  : 0u;
    if (has_items) {
      int s, g;
      const int t = attn::attn_item_decode(g_plan, ir.rank, islot, s, g);
      attn::produce_attn_item(ir, prod, arena, g_plan, t, s, prod.item, P);
    }
#pragma unroll 1
    for (int k = islot, j = 0; has_items && k < nitems; k += kItemCtas, ++j) {
      if (k + kItemCtas < nitems) {
        int s1, g1;
        const int t1 = attn::attn_item_decode(g_plan, ir.rank, k + kItemCtas, s1, g1);
        attn::produce_attn_item(ir, prod, arena, g_plan, t1, s1, prod.item + uint32_t(j) + 1u, P);
      }
      if (j == 0 && wo_early0 != 0u && prod.ptid == 0)
        attn::oproj_resident_issue_early(ir, prod, cta, dyn, g_xq_bar, wo_early0);
      if (j == 0 && wo_mid != 0u) {
        // every producer thread: the consumers' first item has its Q image (their arrive)
        asm volatile("bar.sync %0, %1;" ::"n"(attn::kOMidBarrier), "n"(kBlock) : "memory");
        if (prod.ptid == 0)
          attn::oproj_resident_issue_early(ir, prod, cta, dyn, g_xq_bar, wo_mid, wo_early0);
      }
      if (j == 1 && wo_early1 != 0u && prod.ptid == 0)
        attn::oproj_resident_issue_early(ir, prod, cta, dyn, g_xq_bar, wo_early1,
                                         wo_early0 | wo_mid);
      int s, g;
      const int t = attn::attn_item_decode(g_plan, ir.rank, k, s, g);
      attn::produce_pv_item(ir, prod, smem, t, g, (kAttentionTp8 ? 0 : g_plan.base[t]) + s,
                            prod.ptid & 31, prod.ptid >> 5, epoch, prod.item + uint32_t(j));
      if (k + kItemCtas >= nitems && wo_after != 0u && prod.ptid == 0)
        attn::oproj_resident_issue_after_items(ir, prod, cta, dyn, g_xq_bar, wo_after,
                                               wo_early | wo_mid);
    }
    if (has_items)
      prod.item += uint32_t((nitems - 1 - islot) / kItemCtas + 1);
    // Resident OPROJ pages (OPROJ CTAs): once the consumers have retired every smem user (barrier
    // kOResBarrier: their arrive follows their item loop), thread 0 bulk-copies the chunk's four
    // tiles on g_xq_bar[0..3] (phase 1).
    if (attn::oproj_dcp_tiles(cta) > 0) {
      asm volatile("bar.sync %0, %1;" ::"n"(attn::kOResBarrier), "n"(kBlock) : "memory");
      if (prod.ptid == 0)
        attn::oproj_resident_issue(ir, cta, dyn, g_xq_bar, prod.policy,
                                   wo_early | wo_mid | wo_after);
      // the f16 A images of OPROJ tiles 2, 3 into TMEM while the consumers run COMBINE (all four
      // producer warps)
      attn::oproj_tmem_fill(dyn, g_xq_bar, attn::oproj_tmem_base(&g_otmem), smem_u32(&g_otmem_bar),
                            prod.ptid, attn::oproj_tmem_fill_reversed(wo_early));
    }
    if (cta < owner_pair_ctas(shape)) {
      // OWNER CTA: tasks cta and cta + owner_pair_ctas of the owner_ctas (token, chunk) tasks
      // (token-major: with eight tokens tokens t and t + 4 of chunk cta % 14). The OPROJ CTAs above
      // take no OWNER part: their producers return here and the CTA exits once its consumers stored
      // the RS records.
      const int n_task = owner_ctas(shape), i0 = cta, i1 = cta + owner_pair_ctas(shape);
      const bool has1 = i1 < n_task;
      const int tok0 = i0 / kOwnerChunks, cp0 = i0 - tok0 * kOwnerChunks;
      const int tok1 = has1 ? i1 / kOwnerChunks : tok0, cp1 = has1 ? i1 - tok1 * kOwnerChunks : cp0;
      // Pass 0: the dry OWNER pass (one load per record and no re-poll, no global stores; its stage
      // / stream rows are disjoint from the OPROJ scratch) while the consumers run OPROJ; pass 1:
      // the OWNER itself, from warm instruction caches, at once: its inputs are epoch-tagged RS
      // records of the OPROJ CTAs of the eight ranks (for some tasks this CTA's own consumers write
      // one of them; the poll takes it like any other: the consumers never wait on the producers
      // after barrier 9 and the TMEM fill's arrival above, so the wait is satisfiable) and its smem
      // (coll::kOwnerPairOff, above the resident pages and the fold) is no OPROJ user's, so it does
      // not wait for this CTA's consumers. Both passes run on all
      // 128 producer threads; the producer barriers inside each pass order the stage / stream reuse
      // between the passes.
#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        const bool dry = pass == 0;
        coll::owner_chunk_pair_producer(ir.peers, ir.rank, epoch, tok0, cp0, tok1, cp1, has1,
                                        ir.attn_out, smem, prod.ptid, dry);
      }
    } else if (is_score) {
      // OPROJ helper: once the consumers have retired the attention ring (barrier 11), the index
      // ring takes the same bytes and warp 0 streams the SCORE tiles the CTA claims.
      named_sync(11, kBlock);
      const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
      idx::producer_score(ix, arena_x, ring_idx, &g_epoch_xb, Px, g_idx_tile_q);
    }
    return;
  }
  setmaxnreg_consumer();
  if (is_queue) {
    // index queue CTA: the grid wait and the trigger at entry, then the index half's consumer work;
    // no attention part
    pdl_wait();
    if (tid == 0)
      pdl_launch_dependents();
    const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
    idx::queue_consumer(ix, arena_x, ring_idx, dyn, g_idx_tile_q, qc, epoch_get(&g_epoch_x),
                        epoch_get(&g_epoch_xb), Px, tid, lane, warp);
    return;
  }
  if (is_norm && tid == 32)
    proj::norm_attn_gamma_issue(ir.input_gamma, slice_of_task(norm_cta, shape.n()), smem,
                                smem_u32(&g_norm_bar[1]));
  if (!chained)
    pdl_wait();
  // The index NORM of layer ix on CTAs 16..79 (before this CTA's attention PROJ: the CTA's own
  // consumers issue its packed xq pages only afterwards, so its staging rows, below the PROJ's
  // page-1 scale blocks, are dead before they land).
  if (is_norm_idx)
    norm_idx_x(shape, ix, arena_x, smem, &g_epoch_ag, idx_norm_task, tid, lane, warp);
  if (is_norm && tid == 32) {
    const int tok = tok_of_task(norm_cta, shape.n());
    if (chained)
      wait_y_ready(ir.moe_ag, tok, &g_epoch_ag);
    proj::norm_rows_issue(ir.x, ir.residual, tok, smem, smem_u32(&g_norm_bar[0]),
                          smem_u32(&g_norm_bar[1]),
                          !chained); // x rows from ir.x only when unchained
  }
  Consumer cons{ring, 0};
  const int qk_fin_h = attn::qkfin_cta_head(cta, H);
  int64_t qf_pos = 0;
  if (qk_fin_h >= 0 && tid < 128)
    qf_pos = ir.positions[tid >> 4];
  if (is_norm) {
    const int tok = tok_of_task(norm_cta, shape.n()), slice = slice_of_task(norm_cta, shape.n());
    // Chained: pass 0 runs the NORM code once as a warm-up of the instruction caches while the
    // packets are still in flight (no waits, no stores), then the packets are decoded and pass 1 is
    // the NORM itself. One loop body, so both passes execute the same instructions.
#pragma unroll 1
    for (int pass = chained ? 0 : 1; pass < 2; ++pass) {
      const bool warm = pass == 0;
      if (!warm && chained)
        norm_x_from_ag(ir, epoch_get(&g_epoch_ag), tok, smem, tid);
      proj::norm_attn_publish(kRmsNormEps, tok, slice, arena, ir.attn_residual_out, smem,
                              smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]), tid, lane, warp,
                              warm);
    }
    rep_arrive(arena, kCntXqAttnReady, tid);
  }
  epoch = epoch_get(&g_epoch);
  const uint32_t epoch_b = epoch_get(&g_epoch_b);
  if (qk_fin_h >= 0)
    attn::qkfin_operands_issue(ir, smem, qk_fin_h, qf_pos, tid, H);
    // PROJ and QKFIN as two passes of one loop body. QKFIN CTAs: pass 0 is the early warm pass of
    // the QKFIN code (op_qkfin early: all eight warps, no poll, every global store predicated off,
    // stand-in smem windows in the idle PROJ fold rows), run while the NORM image is still being
    // computed (the late-landing QKFIN CTAs' ring pages stream meanwhile); pass 1 is the PROJ and
    // then the QKFIN itself from the same call site, so its once-per-CTA code is fetched before the
    // head's partial records arrive. The other CTAs run pass 1 only.
#pragma unroll 1
  for (int pass = qk_fin_h >= 0 ? 0 : 1; pass < 2; ++pass) {
    if (pass == 1 && is_proj) {
      // Packed-xq pages of this PROJ CTA: lane 0 of consumer warps 0..6 poll one replica each of
      // kCntXqAttnReady for (NORM CTAs of the shape) x (use count): every attention NORM CTA of
      // this call arrived; the first complete poller issues all pages.
      if (lane == 0 && warp < attn::kQkMaxItems)
        attn::proj_xq_issue_first_ready(
            smem, arena, smem_u32(&g_xq_bar[0]), cta, warp,
            uint32_t(norm_attn_ctas(shape, proj::kNormAttnSlices)) * epoch_b, &g_xq_issued);
      consumer_sync();
      // late PROJ CTAs: the xq pages are issued (the NORM is complete), the PROJ tail's weight
      // pages into L2
      if (cta >= attn::kProjLateCta0)
        attn::proj_tail_prefetch_l2(ir.qk_pages, cta, tid);
      attn::op_proj(ir, cons, smem, arena, smem_u32(&g_xq_bar[0]), epoch, cta, tid, lane, warp);
    }
    if (qk_fin_h >= 0)
      attn::op_qkfin(ir, smem, arena, epoch, cta, qk_fin_h, tid, lane, warp, H, pass == 0);
  }
  asm volatile("barrier.cta.sync 3, %0;" ::"n"(kBlock) : "memory"); // the producers' plan and lists
  const int nitems = attn::attn_items(g_plan);
  const int islot = cta < attn::kAttnItemCtas ? attn::attn_item_slot(cta) : attn::kAttnItemCtas;
  const int P = g_past; // published with the plan (barrier 3)
  // the current item, decoded once: the first here, the others as the previous item's next
  int it = 0, is = 0, ig = 0;
  if (cta < attn::kAttnItemCtas && islot < nitems)
    it = attn::attn_item_decode(g_plan, ir.rank, islot, is, ig);
#pragma unroll 1
  for (int k = islot, j = 0; cta < attn::kAttnItemCtas && k < nitems;
       k += attn::kAttnItemCtas, ++j) {
    const int t = it, s = is, g = ig;
    // item j >= 1 reads its records from the copies item j - 1 took (phase j of g_xq_bar[kAPreBar])
    // The next item's records are prefetched with the step's K8 rows always included (4 KiB more
    // of the same bulk copy): the next item reads them only when its split holds a position >= P,
    // so no split_needk pass over its panels runs here on the item path.
    int next = -1;
    if (k + attn::kAttnItemCtas < nitems) {
      it = attn::attn_item_decode(g_plan, ir.rank, k + attn::kAttnItemCtas, is, ig);
      next = it | (ig << 3) | (1 << 6);
    }
    attn::op_attn_item(ir, cons, smem, arena, epoch, t, s, g,
                       (kAttentionTp8 ? 0 : g_plan.base[t]) + s, tid, lane, warp, g_plan, j, next,
                       g_xq_bar, P,
                       j == 0 && attn::oproj_dcp_tiles(cta) > 0 && nitems <= attn::kAttnItemCtas);
  }
  // OPROJ CTAs: every smem user of the consumers (PROJ, QKFIN, items) is retired; the producers may
  // land the Wo pages over the whole dynamic smem (COMBINE uses registers only).
  if (attn::oproj_dcp_tiles(cta) > 0)
    asm volatile("bar.arrive %0, %1;" ::"n"(attn::kOResBarrier), "n"(kBlock) : "memory");
  if (cta < combine_ctas(shape))
    attn::op_combine_dcp8(g_plan, arena, epoch, cta, lane, warp);
  // OPROJ CTAs: the consumer warps without a COMBINE part (6, 7) start their OPROJ gate polls only
  // once the CTA's COMBINE warps are done: every OPROJ warp waits for the last tokens' COMBINE
  // records anyway, and their polls stay off the L2 while the second item round and the late
  // COMBINE run. The per-warp gates are unchanged.
  if (attn::oproj_dcp_tiles(cta) > 0)
    consumer_sync();
  if (attn::oproj_dcp_tiles(cta) > 0)
    attn::op_oproj_dcp8(ir, smem, arena, epoch, o_ready_per_call(shape) * epoch_b, cta, lane, warp,
                        g_xq_bar, attn::oproj_tmem_base(&g_otmem), smem_u32(&g_otmem_bar),
                        cta < attn::kAttnItemCtas && islot < nitems ? 1 : 0);
  if (chained)
    pdl_wait();
  if (tid == 0)
    pdl_launch_dependents();
  if (is_score) {
    // OPROJ helper: the attention ring and op scratch are retired (barrier 11 with the producers,
    // which then stream the SCORE tiles on the index ring); SCORE and the TOPK lower half of CTAs
    // 132..135 follow the trigger.
    named_sync(11, kBlock);
    const idx::RingI ring_idx = idx::make_ring_idx(ring_mem, g_idx_ring_bars);
    idx::helper_consumer(ix, arena_x, ring_idx, dyn, g_idx_tile_q, cta, epoch_get(&g_epoch_x),
                         epoch_get(&g_epoch_xb), Px, tid, lane, warp);
  }
}

} // namespace m3ia
