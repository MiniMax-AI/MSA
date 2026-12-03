#include "ia_m3_abi.h"
#include "moe_moe_mxfp8_ops.cuh"

namespace m3moe {

// Rank 0: the ids of the index layer computed by the previous kernel (kIaIdsDeferred: its TOPK wrote them to its own
// arena only; complete at this kernel's wait) to attention rank `peer`, in topk_publish's record format and tag.
__device__ __forceinline__ void push_deferred_ids(const MoeArgsMx &a, int peer, int tid) {
  const int P = a.past_dev != nullptr ? int(ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(a.past_dev))) : a.past;
  const int C = (P + kQ + m3ia::kBlockTokens - 1) / m3ia::kBlockTokens;
  if (C <= m3ia::kTopK)
    return;
  const uint32_t *ids = reinterpret_cast<const uint32_t *>(a.ids_arena + m3ia::arena::kIdxIds);
  const uint32_t epoch = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(a.ids_arena + m3ia::arena::kEpochAttn));
  uint8_t *dst = a.ids_peers[peer];
  if (C >= m3ia::kLLSplitMinBlocks) {
    if (tid < m3ia::kTopK)
      st_rec(dst + m3ia::arena::ll2_off(0, tid), ld_relaxed_gpu(ids + tid), 0u, 0u, epoch);
  } else if (tid < m3ia::kLL4RecPerTok) {
    const uint32_t i0 = ld_relaxed_gpu(ids + 4 * tid), i1 = ld_relaxed_gpu(ids + 4 * tid + 1);
    const uint32_t i2 = ld_relaxed_gpu(ids + 4 * tid + 2), i3 = ld_relaxed_gpu(ids + 4 * tid + 3);
    st_rec(dst + m3ia::arena::ll4_off(0, tid), (i0 & 0xffffu) | (i1 << 16), (i2 & 0xffffu) | (i3 << 16), 0u, epoch);
  }
}

__shared__ uint32_t g_moe_epoch;
__shared__ __align__(8) uint64_t g_moe_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_moe_sel_bar;
__shared__ __align__(8) uint64_t g_moe_sel_all_bar;
__shared__ __align__(8) uint64_t g_moe_nin_bar[3];
__shared__ __align__(8) uint64_t g_moe_bias_bar;
__shared__ __align__(8) uint64_t g_moe_gu4_bars[moe::kGu4FlatBars];

__global__ __launch_bounds__(kBlock, 1) void moe_mxfp8_persistent(const __grid_constant__ MoeArgsMx args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  const int cta = moe::role_of_block(int(blockIdx.x)), tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];

  // Before griddepcontrol.wait only plan constants (router pages, NORM gamma, bias; bulk copies) and this CTA's own
  // epoch word (ld.relaxed.gpu; written only by this kernel in earlier calls, read by later kernels after their wait).
  if (tid == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochMoe) + cta;
    const uint32_t e = ld_relaxed_gpu(ctr) + 1u;
    *ctr = e;
    g_moe_epoch = e;
    mbar_init(smem_u32(&g_moe_sel_bar), 1);
    mbar_init(smem_u32(&g_moe_sel_all_bar), 1);
    mbar_fence_init();
  }
  const int rjob = moe::router_job(cta);
  // CTA-uniform role sets. forms_n_row: the CTAs that form a private n row from the staged layer input (router CTAs ->
  // router logits, shared GU CTAs -> private MXFP8 token image), so the shared expert's GU depends neither on the NORM
  // CTA nor, under kLaunchInReady, on the IA grid's end; they alone stage gamma (kNormGammaOff, nin barrier 2).
  // norm_in: those CTAs plus the NORM CTA (Y = attn_out + residual_in), all of which stage attn_out and residual_in at
  // kNormXOff / kNormResOff (nin barriers 0 / 1).
  const bool forms_n_row = rjob >= 0 || moe::is_shared_gu_cta(cta);
  const bool norm_in = moe::is_norm_cta(cta) || forms_n_row;

  if (tid == kConsumerThreads && norm_in) {
    mbar_init(smem_u32(&g_moe_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[1]), 1);
    if (forms_n_row)
      mbar_init(smem_u32(&g_moe_nin_bar[2]), 1);
    mbar_fence_init();
    if (forms_n_row) {
      mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[2]), kH * 2);
      bulk_g2s(smem_u32(smem + moe::kNormGammaOff), args.norm_weight, kH * 2, smem_u32(&g_moe_nin_bar[2]));
    }
  }

  moe::ring_init_barriers_early(g_moe_ring_bars);
  // NVFP4 routed GU workers: kGu4FlatBars (13) single-use mbarriers (count 1, parity 0 every launch, exactly one
  // arrive_expect_tx or arrive each), initialised by lane 0 of the second producer warp and visible to every thread
  // after the __syncthreads below. Barrier p < 8: flat GU page p (stream item p, 16 KiB at ring + 16384 p; pages 0..2
  // are requested by the selecting lane in route_token, 3..7 by the producer, over the router pages: every consumer
  // thread fences its generic reads of them (fence.proxy.async) before router_logits' trailing consumer barriers, which
  // precede both issues). Barrier 8 + j: Down page j (11520 B), j < 3 in the NORM / n-row staging rows at
  // kXqOff + 11520 j, j = 3 behind the GU pages at ring + 131072. Barrier kGu4XqDoneBar (12): consumer tid 0 arrives
  // once stage_xq_private4 has read the n row, the producer's try_wait acquires it before it requests the Down pages.
  // Uninitialised, and unused, in MXFP8 layers and in every other CTA.
  if (tid == kConsumerThreads + 32 && args.nvfp4 && moe::is_routed_gu_cta(cta)) {
#pragma unroll 1
    for (int i = 0; i < moe::kGu4FlatBars; ++i)
      mbar_init(smem_u32(&g_moe_gu4_bars[i]), 1);
    mbar_fence_init();
  }
  const uint32_t gu4_bars_s = smem_u32(&g_moe_gu4_bars[0]);
  static_assert(kRingSlots >= 2, "the two pre-entry router pages occupy distinct first-use slots");
  const moe::Ring ring = moe::make_ring(smem, g_moe_ring_bars);

  if (tid == kConsumerThreads && rjob >= 0) {
    moe::RingProducer prod{ring, 0u, l2_evict_first()};

    const uint8_t *base = args.router_pages + size_t(rjob) * 2 * kRouterPageStride;
    prod.page(base, kRouterPageStride);
    prod.page(base + kRouterPageStride, kRouterPageStride);
  }
  // Pre-wait, value-free (plan constants): translation warm of this job's 4 experts' GU slots by lanes 1.. of the first
  // producer warp. NVFP4: the K-page-major GU stream (gu_stream_page4) reaches pages across the whole 2.5 MiB slot, so
  // three lanes per expert touch its start, middle and end (every 2 MiB translation page of the slot, 1.25 MiB apart).
  // MXFP8: two lanes per expert touch page 0 and the last of the 3 x 20 pages its workers request at ROUTE.
  if (rjob >= 0 && warp == kConsumerWarps && lane >= 1 && lane <= (args.nvfp4 ? 3 : 2) * kRouterJobExperts) {
    size_t off;
    int e;
    if (args.nvfp4) {
      static_assert(kGuExpert4Bytes / 2 < size_t(2) << 20 && kGuExpert4Bytes % 32 == 0, "three warm points per slot");
      const int k = (lane - 1) % 3;
      e = rjob * kRouterJobExperts + (lane - 1) / 3;
      off = k == 0 ? size_t(0) : (k == 1 ? kGuExpert4Bytes / 2 : kGuExpert4Bytes - 16);
    } else {
      const size_t last = size_t(moe::route_issue_pages(2u) * moe::kRoutedGuCtasPerExpert - 1) * kGuPageBytes;
      e = rjob * kRouterJobExperts + (lane - 1) / 2;
      off = ((lane - 1) & 1) * last;
    }
    prefetch_l2_bulk(args.gu_pages + size_t(e) * (args.nvfp4 ? kGuExpert4Bytes : kGuExpertBytes) + off, 16u);
  }
  if (warp == kConsumerWarps)
    __syncwarp();

  if (tid == kConsumerThreads && (moe::is_expert_worker_cta(cta) || moe::owner_part(cta) >= 0)) {
    mbar_init(smem_u32(&g_moe_bias_bar), 1);
    mbar_fence_init();
    mbar_arrive_expect_tx(smem_u32(&g_moe_bias_bar), kExperts * 4);
    bulk_g2s(smem_u32(smem + moe::kBiasOff), args.bias, kExperts * 4, smem_u32(&g_moe_bias_bar));
  }
  // kLaunchInReady: the norm_in CTAs (NORM, router and shared GU CTAs, the OWNER and tail CTAs among the latter) skip
  // the entry wait (attn_out from the IA receive's records, residual_in after the kCntMoeIn acquire below) and wait
  // before their trigger / exit. Every other CTA waits at entry.
  const bool in_early = (args.launch_flags & kLaunchInReady) && norm_in;
  if ((args.launch_flags & kLaunchPdlWait) && !in_early)
    cudaGridDependencySynchronize();
  if (!in_early && tid == kConsumerThreads && norm_in) {
    // attn_out / residual by row halves (barrier h: K in [h * kH / 2, (h + 1) * kH / 2) of both rows): the n-row CTAs'
    // RMSNorm statistic (norm_coalesced_statistics) reads only the first half in its first seven pair steps, so it runs
    // while the second half lands; the NORM CTA waits for both halves before it forms Y.
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[h]), kH * 2);
      bulk_g2s(smem_u32(smem + moe::kNormXOff + h * kH), args.attn_out + h * (kH / 2), kH, smem_u32(&g_moe_nin_bar[h]));
      bulk_g2s(smem_u32(smem + moe::kNormResOff + h * kH), args.residual_in + h * (kH / 2), kH,
               smem_u32(&g_moe_nin_bar[h]));
    }
  }
  __syncthreads();
  const uint32_t epoch = g_moe_epoch;
  if (cta >= moe::kExitCtaBase) {
    return;
  }
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads) {
      if (in_early) {
        // The residual writer's arrival of this call (released after its stores and an async-proxy fence; written at
        // the IA kernel's start, long before attn_out): the counter advances by kMoeInArrivals per call, the MoE epoch
        // by one (both arenas zeroed at creation). The barriers then cover the residual halves only.
        const uint32_t *ready = reinterpret_cast<const uint32_t *>(args.in_arena + m3ia::arena::kCounters +
                                                                   size_t(m3ia::kCntMoeIn) * m3ia::arena::kCounterLine);
        const uint32_t want = m3ia::kMoeInArrivals * epoch;
        while (int32_t(ld_acquire_gpu(ready) - want) < 0) {
        }
        moe::fence_proxy_async_global();
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[h]), kH);
          bulk_g2s(smem_u32(smem + moe::kNormResOff + h * kH), args.residual_in + h * (kH / 2), kH,
                   smem_u32(&g_moe_nin_bar[h]));
        }
      }
      if (cta == moe::kTailCtaBase) {
        moe::act_records_l2_warm(arena);
        moe::ag_records_l2_warm(arena, args.rank, epoch);
      }
      moe::RingProducer prod{ring, rjob >= 0 ? 2u : 0u, l2_evict_first()};
      moe::producer_main(prod, args, cta, smem, arena, epoch, smem_u32(&g_moe_sel_bar),
                         smem_u32(&g_moe_sel_all_bar), gu4_bars_s);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  moe::RingConsumer cons{ring, 0u};
  static_assert(moe::router_job(0) < 0 && kQ == 1,
                "the public NORM CTA is never a router CTA (else-branch below is exact)");
  // Rank 0 after a kIaIdsDeferred kernel: token CTA p (1..15, a Down-only worker idle until ROUTE) pushes the deferred
  // lookahead ids to attention rank p.
  static_assert(moe::kTokenCtas == kWorld && !moe::is_routed_gu_cta(1) && moe::router_job(1) < 0,
                "token CTAs 1..15 are Down-only workers, one per attention rank");
  if (args.ids_arena != nullptr && cta >= 1 && cta < kWorld)
    push_deferred_ids(args, cta, tid);

  if (in_early) {
    // attn_out of this call: the IA receive's epoch-tagged 16-B records (single-copy atomic, tag in the same access;
    // ld.relaxed.gpu, L2), six BF16 per record, the last record of each 64-column chunk four; same bits as attn_out.
    constexpr int kRecs = m3ia::kOprojCtas * m3ia::kAttnRsRecPerTok;
    constexpr int kPer = (kRecs + kConsumerThreads - 1) / kConsumerThreads;
    static_assert(m3ia::kOprojCtas * 64 == kH && kPer <= 32, "chunk-major attn_out records cover the row");
    const uint8_t *rec = args.in_arena + m3ia::arena::kMoeInRec;
    uint64_t lo[kPer], hi[kPer];
    uint32_t pending = 0u;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      pending |= uint32_t(tid + j * kConsumerThreads < kRecs) << j;
    while (pending) {
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        if ((pending >> j) & 1u)
          asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
                       : "=l"(lo[j]), "=l"(hi[j])
                       : "l"(rec + size_t(tid + j * kConsumerThreads) * 16u)
                       : "memory");
      uint32_t still = 0u;
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        still |= uint32_t(((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch) << j;
      pending = still;
    }
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const int i = tid + j * kConsumerThreads;
      if (i < kRecs) {
        const int c = i / m3ia::kAttnRsRecPerTok, r = i - c * m3ia::kAttnRsRecPerTok;
        uint32_t *dst = reinterpret_cast<uint32_t *>(smem + moe::kNormXOff + (c * 64 + r * 6) * 2);
        dst[0] = uint32_t(lo[j]);
        dst[1] = uint32_t(lo[j] >> 32);
        if (r < m3ia::kAttnRsRecPerTok - 1)
          dst[2] = uint32_t(hi[j]);
      }
    }
    consumer_sync();
  }
  if (rjob >= 0) {
    moe::norm_router_row(smem, tid, lane, warp, smem_u32(&g_moe_nin_bar[0]));
    moe::router_logits(args, cons, arena, epoch, rjob, cta, smem, tid, lane, warp);
  } else if (moe::is_norm_cta(cta)) {
    moe::norm_token(args, arena, epoch, cta, smem, tid, smem_u32(&g_moe_nin_bar[0]));
  } else if (moe::is_shared_gu_cta(cta)) {
    // The shared expert's private n row (BF16, in place over attn_out at kXqOff; warp w writes K [448 w, +448) and
    // [3584 + 448 w, +448)). norm_router_row ends with __syncwarp only and stage_xq_private below reads one 32-group
    // per thread written by other warps, so the consumer barrier (bar.sync 1, 256) orders every warp's n-row stores
    // before any thread's reads of them.
    moe::norm_router_row(smem, tid, lane, warp, smem_u32(&g_moe_nin_bar[0]));
    consumer_sync();
  }
  if (moe::is_expert_worker_cta(cta)) {
    const int t = 0;

    const uint32_t first_item = rjob >= 0 ? 2u : 0u;
    static_assert(kRingSlots > 2, "the first routed GU item (0 or 2) is a first-use slot");
    const bool route_issue = moe::is_routed_gu_cta(cta);

    const int sel = moe::expert_selection(cta);
    moe::route_token(args, arena, epoch, t, cta, smem, tid, lane, warp, smem_u32(&g_moe_sel_bar),
                     sel, smem_u32(&g_moe_bias_bar), cta == 0 ? kTopExperts - 1 : sel, false,
                     route_issue ? &ring : nullptr, first_item, gu4_bars_s);
    if (tid == 0)
      mbar_arrive(smem_u32(&g_moe_sel_all_bar));
    if (tid == 0 && cta == 0) {
      const moe::Route &route = *reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff);
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s)
        args.route_ids[s] = route.ids[0][s];
    }
    if (moe::is_routed_gu_cta(cta)) {

      static_assert(moe::router_job(moe::kRouterCtaBase) >= 0, "routed GU workers hold the private n row");
      if (args.nvfp4) {
        moe::stage_xq_private4(smem, tid, lane, warp);
        // Quantizer done: stage_xq_private4 ends with fence.proxy.async.shared::cta + consumer barrier, so every
        // consumer thread's generic accesses of the n row and the staging rows [kXqOff, kXqOff + 3 x 11520) precede
        // tid 0's mbarrier.arrive (CTA scope); the producer's try_wait acquires it before its bulk copies of Down pages
        // 0..2 overwrite those rows, which no consumer reads afterwards (the GU reads kGuTokFragOff, the token scale
        // and the flat pages). The arrive precedes the GU page waits, and the producer requests GU pages 3..7 before it
        // waits on this barrier, so neither side blocks the other.
        if (tid == 0)
          mbar_arrive(gu4_bars_s + 8u * uint32_t(moe::kGu4XqDoneBar));
        moe::gate_up_slab4(cons, args, arena, epoch, cta, smem, tid, lane, warp, gu4_bars_s);
      } else {
        moe::stage_xq_private(smem, tid);
        moe::gate_up_slab<false, 2>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
      }
    }
    if (args.nvfp4)
      moe::down_expert_slice4(cons, args, arena, epoch, cta, smem, tid, lane, warp, gu4_bars_s);
    else
      moe::down_expert_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    // Timing only (publishes nothing): the consumer barrier (bar.sync 1, 256) holds warp 0's bulk prefetch below until
    // every Down warp has issued its reduce-scatter records (down_expert_slice4 / down_expert_slice end with __syncwarp
    // and per-warp st_rec, no CTA-wide barrier), so the prefetch's requests never queue ahead of them. CTA-uniform:
    // pf_next is a kernel argument and every consumer thread of an expert worker reaches this point.
    if (args.pf_next != nullptr)
      consumer_sync();
    // Expert work done: L2-prefetch the next IA kernel's projection pages and cold lines (HBM idles in OWNER).
    if (args.pf_next != nullptr && tid < 32) {
      const int w = cta < moe::kTokenCtas ? cta : moe::kTokenCtas + cta - moe::kRouterCtaBase;
      prefetch_l2_pages(args.pf_next, args.pf_next_bytes, tid * moe::kExpertWorkerCtas + w,
                        32 * moe::kExpertWorkerCtas);
    }
    if (cta == 0 && tid == 32) {
#pragma unroll
      for (int k = 0; k < 4; ++k)
        if (args.pf_vec[k] != nullptr)
          prefetch_l2_bulk(args.pf_vec[k], args.pf_vec_bytes[k]);
    }
  }
  if (moe::is_shared_gu_cta(cta)) {
    // The shared expert's MXFP8 token image from the private n row, by the routed workers' quantizer: one 32-group per
    // thread, E4M3 payload at kRoutedXqOff and BF16 scale at kXqScaleOff (the operands gate_up_slab<true> reads), then
    // a consumer barrier.
    moe::stage_xq_private(smem, tid);
    moe::gate_up_slab<true>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    if (moe::is_shared_down_cta(cta))
      moe::down_shared_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp);
  }
  // kLaunchPdlTrigger. Rank 0: after the expert work when the history has >= early_min_blocks compact blocks.
  // Attention ranks: only the OWNER CTAs, after their all-gather push. Every CTA passed its wait (in_early: here).
  if (in_early)
    cudaGridDependencySynchronize();
  if ((args.launch_flags & kLaunchPdlTrigger) && args.early_min_blocks > 0 && tid == 0) {
    const int P = args.past_dev != nullptr ? *args.past_dev : args.past;
    if ((P + kQ + 15) / 16 >= args.early_min_blocks)
      cudaTriggerProgrammaticLaunchCompletion();
  }
  const int opart = moe::owner_part(cta), tpart = moe::tail_part(cta);
  if (opart >= 0) {
    moe::route_token(args, arena, epoch, 0, cta, smem, tid, lane, warp, smem_u32(&g_moe_sel_bar), 0,
                     smem_u32(&g_moe_bias_bar), kTopExperts - 1, true);
    moe::owner_token(args, arena, epoch, 0, opart, smem, tid);
    if ((args.launch_flags & kLaunchPdlTrigger) && args.early_min_blocks <= 0 && tid == 0)
      cudaTriggerProgrammaticLaunchCompletion();
  }
  if (tpart >= 0 && !(args.launch_flags & kLaunchNoTail))
    moe::tail_token(args, arena, epoch, 0, tpart, tid);
}

} // namespace m3moe

namespace m3moe {

__global__ void moe_pack_router_khalf(const uint16_t *__restrict__ w, uint16_t *__restrict__ out) {
  constexpr int kPadded = int(kRouterHalfOff / 2);
  const size_t total = size_t(kRouterImageBytes / 2);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += size_t(gridDim.x) * blockDim.x) {
    const int k = int(i % kPadded);
    size_t t = i / kPadded;
    const int r = int(t % kRouterJobExperts);
    t /= kRouterJobExperts;
    const int h = int(t % 2);
    const int j = int(t / 2);
    out[i] = k < kRouterHalfK ? w[size_t(kRouterJobExperts * j + r) * kH + size_t(h) * kRouterHalfK + k] : uint16_t(0);
  }
}
} // namespace m3moe

extern "C" {

int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page, int k_per_page,
                        int mode, void *out, cudaStream_t stream);
int m3_pack_mxfp8_pages_perm(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                             int k_per_page, int mode, int perm_p, void *out, cudaStream_t stream);

int m3_moe_mxfp8_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3moe::moe_mxfp8_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3moe::moe::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3moe::moe_mxfp8_persistent, m3moe::kBlock,
                                                m3moe::moe::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3moe::kGrid) ? 0 : -4;
}

int m3_launch_moe_mxfp8(const m3moe::MoeArgsMx *args, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(m3moe::kGrid, 1, 1);
  cfg.blockDim = dim3(m3moe::kBlock, 1, 1);
  cfg.dynamicSmemBytes = m3moe::moe::kDynamicSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = (args->launch_flags & m3moe::kLaunchPdlWait) ? 1 : 0;
  return int(cudaLaunchKernelEx(&cfg, m3moe::moe_mxfp8_persistent, *args));
}
size_t m3_moe_mxfp8_args_bytes() { return sizeof(m3moe::MoeArgsMx); }
size_t m3_moe_mxfp8_router_pages_bytes() { return m3moe::kRouterImageBytes; }
size_t m3_moe_mxfp8_gu_pages_bytes() { return size_t(m3moe::kExpertSlots) * m3moe::kGuExpertBytes; }
size_t m3_moe_mxfp8_down_pages_bytes() { return size_t(m3moe::kExpertSlots) * m3moe::kDownExpertBytes; }

int m3_moe_mxfp8_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream) {
  m3moe::moe_pack_router_khalf<<<1024, 256, 0, stream>>>(static_cast<const uint16_t *>(router_bf16),
                                                         static_cast<uint16_t *>(router_pages));
  return int(cudaGetLastError());
}

int m3_moe_mxfp8_pack_gu_slot(const void *payload, const void *scales, int slot, void *gu_pages, cudaStream_t stream) {
  if (slot < 0 || slot >= m3moe::kExpertSlots)
    return -10;
  if (slot != m3moe::kSharedSlot)

    return m3_pack_mxfp8_pages_perm(payload, scales, m3moe::kRoutedGateUpRows, m3moe::kH, 16, m3moe::kGuPageK, 1,
                                    m3moe::moe::kGuPagesPerWorker,
                                    static_cast<uint8_t *>(gu_pages) + size_t(slot) * m3moe::kGuExpertBytes, stream);
  return m3_pack_mxfp8_pages(payload, scales, m3moe::kRoutedGateUpRows, m3moe::kH, 16, m3moe::kGuPageK, 1,
                             static_cast<uint8_t *>(gu_pages) + size_t(slot) * m3moe::kGuExpertBytes, stream);
}

int m3_moe_mxfp8_pack_down_slot(const void *payload, const void *scales, int slot, void *down_pages,
                                cudaStream_t stream) {
  if (slot < 0 || slot >= m3moe::kExpertSlots)
    return -10;
  if (slot != m3moe::kSharedSlot)

    return m3_pack_mxfp8_pages_perm(payload, scales, m3moe::kH, m3moe::kRoutedF, m3moe::kDownRowsPerPage,
                                    m3moe::kRoutedF, 0, m3moe::moe::kDownPagesPerWorker,
                                    static_cast<uint8_t *>(down_pages) + size_t(slot) * m3moe::kDownExpertBytes,
                                    stream);
  return m3_pack_mxfp8_pages(payload, scales, m3moe::kH, m3moe::kRoutedF, m3moe::kDownRowsPerPage, m3moe::kRoutedF, 0,
                             static_cast<uint8_t *>(down_pages) + size_t(slot) * m3moe::kDownExpertBytes, stream);
}
}
