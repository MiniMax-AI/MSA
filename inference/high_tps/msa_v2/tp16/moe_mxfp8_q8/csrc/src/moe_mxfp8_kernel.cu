// MoE-MXFP8 persistent mega-kernel (16 ranks, one launch of kGrid x kBlock per rank) and its host
// entry points.
#include "moe_mxfp8_ops.cuh"

namespace m3 {

// Ring barriers: full[s] = ONE issuing-thread arrival + tx bytes; empty[s] = 256 counted arrivals
// (one per consumer lane). Initialised by producer warp 9 lanes 0 .. kRingSlots - 1 before the
// entry sync (meanwhile the issuer thread 256 stages the NORM rows or the ROUTER operands).
__device__ __forceinline__ void moe_ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_init(smem_u32(bars + kRingSlots + lane), kConsumerThreads);
    mbar_fence_init();
  }
}

__shared__ uint32_t g_moe_epoch;
__shared__ __align__(8) uint64_t g_moe_ring_bars[2 * kRingSlots];
// ROUTE warp 0 lane 0 (one arrival) -> producer and RS emitter: R.ids of this CTA's token written.
__shared__ __align__(8) uint64_t g_moe_sel_bar;
__shared__ __align__(8) uint64_t g_moe_xq_bar; // xq row(s) + raw scales landed
// Routed Down last batch, one barrier per item: 256 consumer arrivals (each after its own fold
// stores of the item) -> RS emitter warp 11.
__shared__ __align__(8) uint64_t g_moe_rs_item_bar[moe::kDownBatch];
// RS emitter warp 11 (one arrival) -> OWNER: the emitter's fold-bank reads are retired.
__shared__ __align__(8) uint64_t g_moe_rs_emit_bar;
// ROUTER pages 0 / 1 in ring slots 0 / 1 (one barrier per page), independent of the raw operands.
__shared__ __align__(8) uint64_t g_moe_rweight_bar[2];
__shared__ __align__(8) uint64_t
    g_moe_nin_bar[3]; // NORM: [0] attn_out row, [1] residual row, [2] norm weight
// ROUTER: the raw K-slices of the kQ attn_out / residual_in rows and of gamma landed.
__shared__ __align__(8) uint64_t g_moe_ract_bar;

__global__ __launch_bounds__(kBlock,
                             1) void moe_persistent(const __grid_constant__ MoeArgsMx args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  // The epoch service thread (tid 288) loads this CTA's cold epoch counter word at kernel entry, so
  // the HBM round trip overlaps the entry barrier; the increment, the store and the publication
  // follow the barrier (tid 0 initializes g_moe_epoch to the sentinel before it).
  uint32_t epoch_prev = 0u;
  if (tid == kConsumerThreads + 32)
    epoch_prev = *(reinterpret_cast<const volatile uint32_t *>(arena + arena::kEpochMoe) + cta);
  if (tid == 0) {
    g_moe_epoch = kEpochUnpublished; // service thread publishes the nonzero call epoch after entry
    mbar_init(smem_u32(&g_moe_sel_bar), 1); // ONE arrival: ROUTE warp 0 lane 0 after writing R.ids
    mbar_init(smem_u32(&g_moe_xq_bar), 1);
#pragma unroll
    for (int b = 0; b < moe::kDownBatch; ++b)
      mbar_init(smem_u32(&g_moe_rs_item_bar[b]), kConsumerThreads);
    mbar_init(smem_u32(&g_moe_rs_emit_bar), 1);
    mbar_fence_init();
  }
  moe_ring_init_barriers(g_moe_ring_bars);
  // NORM CTAs: the issuing thread (tid 256) privately initializes the three nin barriers and issues
  // the three row fills before the entry sync; consumers first touch the barriers after
  // __syncthreads, which orders the init. attn_out / residual_in may be a programmatic
  // predecessor's outputs, so every fill follows this thread's griddepcontrol.wait (which returns
  // at once under a plain launch); the entry barrier of these CTAs therefore also follows the
  // predecessor's completion. Nothing else writes the destinations before NORM reads them.
  if (tid == kConsumerThreads && cta < kQ) {
    mbar_init(smem_u32(&g_moe_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[1]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[2]), 1);
    mbar_fence_init();
    // The two statistics rows go first because the rs factor depends on them; gamma, read only
    // after the rs publication, follows them.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[0]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormXOff), args.attn_out + size_t(cta) * kH, kH * 2,
             smem_u32(&g_moe_nin_bar[0]));
    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[1]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormResOff), args.residual_in + size_t(cta) * kH, kH * 2,
             smem_u32(&g_moe_nin_bar[1]));
    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), args.norm_weight, kH * 2,
             smem_u32(&g_moe_nin_bar[2]));
  }
  // ROUTER CTAs: the same issuing thread privately initializes ract_bar and rweight_bar[0 / 1]
  // (ROUTER CTAs are their only users) and, after its griddepcontrol.wait, fills this job's
  // raw router operands before the entry sync: the K-slice [1792 split, +1792) of the kQ attn_out
  // and residual_in rows and of gamma -> big region [0, 61056) (token-paired rows at 7184 t, gamma
  // at 57472: moe::kRouterRaw*Off) under ract_bar. Consumers first touch these barriers after
  // __syncthreads; nothing reads or writes the destination bytes before router_b_frags' ract_bar
  // wait.
  if (tid == kConsumerThreads && moe::router_job(cta) >= 0) {
    const int job = moe::router_job(cta), tile = job >> 2, split = job & 3;
    mbar_init(smem_u32(&g_moe_ract_bar), 1);
    mbar_init(smem_u32(&g_moe_rweight_bar[0]), 1);
    mbar_init(smem_u32(&g_moe_rweight_bar[1]), 1);
    mbar_fence_init();
    asm volatile("griddepcontrol.wait;" ::: "memory");
    mbar_arrive_expect_tx(smem_u32(&g_moe_ract_bar), moe::kRouterRawBytes);
    // The token order is rotated by CTA: across the 96 ROUTER CTAs, every token's attn_out /
    // residual_in lines (also the NORM CTAs' statistics rows) are among the first requests of
    // 96 / kQ = 12 CTAs, rather than one token being requested last everywhere.
#pragma unroll 1
    for (int i = 0; i < kQ; ++i) {
      const int t = (i + cta) % kQ;
      const size_t row = size_t(t) * kH + size_t(split) * kRouterK;
      bulk_g2s(smem_u32(smem + moe::kRouterRawXOff + t * moe::kRouterRawPairStride),
               args.attn_out + row, moe::kRouterRawRowBytes, smem_u32(&g_moe_ract_bar));
      bulk_g2s(smem_u32(smem + moe::kRouterRawResOff + t * moe::kRouterRawPairStride),
               args.residual_in + row, moe::kRouterRawRowBytes, smem_u32(&g_moe_ract_bar));
    }
    bulk_g2s(smem_u32(smem + moe::kRouterRawGammaOff), args.norm_weight + size_t(split) * kRouterK,
             moe::kRouterRawRowBytes, smem_u32(&g_moe_ract_bar));
    // Then the job's two router pages into ring slots 0 / 1, also before the entry barrier (a
    // single-use prefix that advances no ring item: page p under rweight_bar[p], with the ring's
    // L2::evict_first policy). Nothing writes or reads the ring bytes [ring + 29568 p, +28672)
    // before router_split's rweight_bar[p] wait.
    const uint8_t *rbase =
        args.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
    const uint64_t rpolicy = l2_evict_first();
    const uint32_t ring_s = smem_u32(smem + moe::kRingOff);
    mbar_arrive_expect_tx(smem_u32(&g_moe_rweight_bar[0]), kRouterPageBytes);
    bulk_g2s_hint(ring_s, rbase, kRouterPageBytes, smem_u32(&g_moe_rweight_bar[0]), rpolicy);
    mbar_arrive_expect_tx(smem_u32(&g_moe_rweight_bar[1]), kRouterPageBytes);
    bulk_g2s_hint(ring_s + kRingSlotBytes, rbase + kRouterPageBytes, kRouterPageBytes,
                  smem_u32(&g_moe_rweight_bar[1]), rpolicy);
  }
  __syncthreads();
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads + 32) { // dependency-free epoch service after register donation
      uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochMoe) + cta;
      // epoch_prev was loaded at kernel entry by this thread, the sole writer of the word.
      const uint32_t e = epoch_prev + 1u;
      *ctr = e;
      epoch_publish(&g_moe_epoch, e);
    }
    // Entry L2 prefetch of this state's own arena lines / shared-expert pages (warp 10 lane 0, idle
    // otherwise; entry_prefetch returns at once on the CTAs that carry NORM / ROUTER work). Pure
    // prefetch: no shared-memory write, no publication, no consumer wait.
    if (warp == kConsumerWarps + 2 && lane == 0)
      moe::entry_prefetch(args, arena, cta, &g_moe_epoch);
    if (cta >= moe::kIdleCtaBase)
      return;
    // Warp 11: RS emitter of the routed Down's last batch (routed CTAs only).
    if (warp == kConsumerWarps + 3) {
      if (cta < moe::kTokenDownCtas)
        moe::down_rs_emitter(args, &g_moe_epoch, cta, smem, lane, smem_u32(&g_moe_sel_bar),
                             smem_u32(g_moe_rs_item_bar), smem_u32(&g_moe_rs_emit_bar));
      return;
    }
    const Ring ring = make_ring(smem + moe::kRingOff, g_moe_ring_bars);
    if (tid == kConsumerThreads) {
      // The ROUTER operands and router pages were issued at kernel entry (above); the ROUTER
      // producers still wait for the grid dependency before their first arena readiness poll. The
      // other issuers wait for the NORM stamp (routed xq) or stream route-independent shared weight
      // pages.
      Producer prod = make_producer(ring);
      moe::producer_main(prod, args, cta, smem, smem_u32(&g_moe_sel_bar), smem_u32(&g_moe_xq_bar),
                         smem_u32(&g_moe_rweight_bar[0]), arena, &g_moe_epoch);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  // Consumers: NORM CTAs wait inside norm_token before their first row read; every other consumer
  // waits here for the programmatic predecessor before its first role (router raw rows, tagged
  // router records, xq rows and every arena record derive from attn_out / residual_in).
  if (cta >= kQ)
    asm volatile("griddepcontrol.wait;" ::: "memory");
  if (cta >= moe::kIdleCtaBase) { // idle CTAs still complete their epoch update before exit
    (void)epoch_get(&g_moe_epoch);
    return;
  }
  const Ring ring = make_ring(smem + moe::kRingOff, g_moe_ring_bars);
  Consumer cons{ring, 0u};
  const bool routed = cta < moe::kTokenDownCtas;
  const int token = cta / moe::kCtasPerToken, local = cta % moe::kCtasPerToken;
  const int rjob = moe::router_job(cta);
  if (cta < kQ)
    moe::norm_token(args, arena, &g_moe_epoch, cta, smem, tid, lane, warp,
                    smem_u32(&g_moe_nin_bar[0]));
  if (rjob >= 0)
    moe::router_split(args, cons, arena, &g_moe_epoch, cta, rjob, smem, tid, lane, warp,
                      smem_u32(&g_moe_rweight_bar[0]), smem_u32(&g_moe_ract_bar));
  if (routed) {
    moe::route_token(args, arena, &g_moe_epoch, token, cta, smem, tid, lane, warp,
                     smem_u32(&g_moe_sel_bar));
    const uint32_t epoch = epoch_get(&g_moe_epoch);
    // Public route_ids (DPS, int32 [kQ][4]): CTA 16 t tid 0 publishes its token's live top-4 in
    // selection order from the same Route the GU / Down / OWNER path consumes.
    if (local == 0 && tid == 0) {
      const moe::Route &route = *reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff);
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s) {
        if (args.route_ids != nullptr)
          args.route_ids[token * kTopExperts + s] = route.ids[token][s];
      }
    }
    moe::stage_xq<false>(arena, smem, smem_u32(&g_moe_xq_bar), tid, epoch);
    moe::gate_up_slab<false>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    moe::down_token_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp,
                          smem_u32(g_moe_rs_item_bar));
    if (local >= moe::kOwnerCtaInToken)
      moe::owner_token(args, arena, epoch, token, local - moe::kOwnerCtaInToken, smem, tid,
                       smem_u32(&g_moe_rs_emit_bar));
    else if (local >= moe::kTailCtaInToken)
      moe::tail_token(args, arena, epoch, token, local - moe::kTailCtaInToken, tid);
  } else { // shared-expert CTAs 128..147
    const uint32_t epoch = epoch_get(&g_moe_epoch);
    moe::stage_xq<true>(arena, smem, smem_u32(&g_moe_xq_bar), tid, epoch);
    moe::gate_up_slab<true>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    if (cta < moe::kSharedCtaBase + moe::kSharedDownCtas)
      moe::down_shared_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp);
  }
}

} // namespace m3

extern "C" {
// generic packers (m3_pack.cu, linked separately)
int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                        int k_per_page, int mode, void *out, cudaStream_t stream);
int m3_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                       cudaStream_t stream);

int m3_moe_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3::moe_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::moe::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::moe_persistent, m3::kBlock,
                                                m3::moe::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  // every spin-wait assumes co-residency
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4;
}
int m3_launch_moe(const m3::MoeArgsMx *args, cudaStream_t stream, int programmatic) {
  // programmatic != 0: programmatic stream serialization -- captured right after the
  // indexer-attention kernel of the same layer, this launch becomes that kernel's programmatic
  // dependent (it signals griddepcontrol.launch_dependents at its tails; every read of attn_out /
  // residual_in here follows a griddepcontrol.wait); after a plain predecessor the attribute
  // reduces to stream order. programmatic == 0: a plain launch (full stream ordering), the form for
  // back-to-back calls of this kernel on one stream.
  if (!programmatic) {
    m3::moe_persistent<<<m3::kGrid, m3::kBlock, m3::moe::kDynamicSmemBytes, stream>>>(*args);
    return int(cudaGetLastError());
  }
  cudaLaunchAttribute edge{};
  edge.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  edge.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(m3::kGrid);
  config.blockDim = dim3(m3::kBlock);
  config.dynamicSmemBytes = m3::moe::kDynamicSmemBytes;
  config.stream = stream;
  config.attrs = &edge;
  config.numAttrs = 1;
  return int(cudaLaunchKernelEx(&config, m3::moe_persistent, *args));
}
size_t m3_moe_args_bytes() { return sizeof(m3::MoeArgsMx); }         // size of the argument block
size_t m3_moe_router_pages_bytes() { return m3::kRouterPagesBytes; } // 24 x 8 x 28672
size_t m3_moe_gu_pages_bytes() {
  return size_t(m3::kExpertSlots) * m3::kGuExpertBytes;
} // 385 x 160 x 29568
size_t m3_moe_down_pages_bytes() {
  return size_t(m3::kExpertSlots) * m3::kDownExpertBytes;
} // 385 x 112 x 21120
// router BF16 [384][7168] -> [24 tiles][8 pages][28672] HMMA fragment pages.
int m3_moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream) {
  return m3_pack_bf16_pages(router_bf16, m3::kExperts, m3::kH, m3::kRouterPageK, router_pages,
                            stream);
}
// gate_up u8 [n][640][7168] + gate_up_scales u8 [n][640][224] -> slots [slot0 .. slot0 + n) of the
// GU page tensor. Page rows keep the gate / up interleave; routed slots use the slab-interleaved
// page order with per-warp scale panels (kRoutedGuPackMode), the shared slot the sequential order
// with group-major scales (kSharedGuPackMode); both are lossless. The format tag is kPageFormat.
int m3_moe_pack_gu(const void *payload, const void *scales, int n, int slot0, void *gu_pages,
                   cudaStream_t stream) {
  using namespace m3;
  for (int i = 0; i < n; ++i) {
    const int mode = slot0 + i < kSharedSlot ? kRoutedGuPackMode : kSharedGuPackMode;
    const int rc = m3_pack_mxfp8_pages(
        static_cast<const uint8_t *>(payload) + size_t(i) * kRoutedGateUpRows * kH,
        static_cast<const uint8_t *>(scales) + size_t(i) * kRoutedGateUpRows * kG,
        kRoutedGateUpRows, kH, 16, kGuPageK, mode,
        static_cast<uint8_t *>(gu_pages) + size_t(slot0 + i) * kGuExpertBytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
// down u8 [n][7168][320] + down_scales u8 [n][7168][10] -> slots [slot0 .. slot0 + n) of the Down
// page tensor. Each page holds 64 output rows over the complete local K = 320; routed slots use the
// sequential page order with scale panels (kRoutedDownPackMode), the shared slot the sequential
// order with group-major scales (kSharedDownPackMode); both are lossless.
int m3_moe_pack_down(const void *payload, const void *scales, int n, int slot0, void *down_pages,
                     cudaStream_t stream) {
  using namespace m3;
  for (int i = 0; i < n; ++i) {
    const int mode = slot0 + i < kSharedSlot ? kRoutedDownPackMode : kSharedDownPackMode;
    const int rc = m3_pack_mxfp8_pages(
        static_cast<const uint8_t *>(payload) + size_t(i) * kH * kRoutedF,
        static_cast<const uint8_t *>(scales) + size_t(i) * kH * kRoutedFGroups, kH, kRoutedF,
        kDownRowsPerPage, kRoutedF, mode,
        static_cast<uint8_t *>(down_pages) + size_t(slot0 + i) * kDownExpertBytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
}
