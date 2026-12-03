// MoE-MXFP8 persistent mega-kernel (16 ranks, one launch of kGrid x kBlock per rank) and its host
// entry points.
#include "moe_mxfp8_ops.cuh"

namespace m3 {

__shared__ uint32_t g_moe_epoch;
__shared__ __align__(8) uint64_t g_moe_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_moe_xq_bar; // GU: the xq row(s) + raw scales landed
__shared__
    __align__(8) uint64_t g_moe_sel_bar; // ROUTE -> producer: this CTA's selection id is known
__shared__
    __align__(8) uint64_t g_moe_sel_all_bar; // ROUTE -> producer: all four selections are known
__shared__ __align__(8) uint64_t
    g_moe_nin_bar[3]; // NORM: [0] attn_out row, [1] residual row, [2] norm weight
__shared__
    __align__(8) uint64_t g_moe_bias_bar; // the per-call bias row landed at kBiasOff (BIAS-TMA)

__global__ __launch_bounds__(kBlock,
                             1) void moe_mxfp8_persistent(const __grid_constant__ MoeArgsMx args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  if (tid == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochMoe) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e;
    g_moe_epoch = e;
    mbar_init(smem_u32(&g_moe_xq_bar), 1);
    mbar_init(smem_u32(&g_moe_sel_bar), 1);
    mbar_init(smem_u32(&g_moe_sel_all_bar), 1);
    mbar_fence_init();
  }
  const int rjob = moe::router_job(cta);
  // Dependency-free NORM input staging issued before the entry sync by the producer thread that
  // privately owns the nin barriers (init + expect_tx + copies); consumers first touch them after
  // __syncthreads, which orders the init. NIN-FIRST: these three copies are the first instructions
  // of the issuing thread (before its ring-slot init and the warp-8
  // __syncwarp), so the cold NORM rows -- critical for the router CTAs' private NORM under the
  // in-situ scorer -- enter the copy queue earliest. The nin barriers are disjoint from the ring
  // barriers; the ring init / fence / __syncwarp below still precede every ring copy (router
  // pages), and the entry __syncthreads still precedes every consumer's first nin wait.
  if (tid == kConsumerThreads && (moe::is_norm_cta(cta) || rjob >= 0)) {
    mbar_init(smem_u32(&g_moe_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[1]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[2]), 1);
    mbar_fence_init();
    // the per-layer norm-weight row
    // (HBM-cold in the decode step) is issued first; attn_out / residual (just produced by the
    // preceding layer) follow. Same copies, barriers and destinations.
    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), args.norm_weight, kH * 2,
             smem_u32(&g_moe_nin_bar[2]));
    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[0]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormXOff), args.attn_out, kH * 2, smem_u32(&g_moe_nin_bar[0]));
    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[1]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormResOff), args.residual_in, kH * 2,
             smem_u32(&g_moe_nin_bar[1]));
  }
  // producer warp 8 lane 0 (the issuing thread) initialises ring slots 0 AND 1 itself
  // (full + empty) and fences them, lanes 2..4 initialise slots 2..4, so the issuer's two first-use
  // router pages (slots 0, 1) follow its NORM-row copies immediately -- no wait on the other lanes'
  // initialisers; the warp-8 __syncwarp below still precedes every later ring use (slots 2..4 are
  // first used by the producer after the entry __syncthreads, which orders all initialisers
  // anyway).
  moe::ring_init_barriers_early(g_moe_ring_bars);
  static_assert(kRingSlots >= 2, "the two pre-entry router pages occupy distinct first-use slots");
  const moe::Ring ring = moe::make_ring(smem, g_moe_ring_bars);
  // The same two certain router pages are consumed below. First-use slots need
  // no consumer release, so these input-only copies can overlap the epoch RMW.
  if (tid == kConsumerThreads && rjob >= 0) {
    moe::RingProducer prod{ring, 0u, l2_evict_first()};
    // page (rjob, h) of the padded K-half image = K half h of rows [4 rjob, 4 rjob +
    // 4); half 0 first, then half 1.
    const uint8_t *base = args.router_pages + size_t(rjob) * 2 * kRouterPageStride;
    prod.page(base, kRouterPageStride);
    prod.page(base + kRouterPageStride, kRouterPageStride);
  }
  if (warp == kConsumerWarps)
    __syncwarp(); // all slot initializers/fences precede any later ring use by this warp
  // every CTA that runs ROUTE (expert workers, OWNER CTAs) gets the per-call FP32 bias
  // row by one bulk copy issued here by the producer thread that privately owns bias_bar (init +
  // fence + expect_tx + copy); consumers first touch it after __syncthreads. BIAS-LAST: on a router
  // CTA it queues behind the two router pages (first read by ROUTE, after the logits).
  if (tid == kConsumerThreads && (moe::is_expert_worker_cta(cta) || moe::owner_part(cta) >= 0)) {
    mbar_init(smem_u32(&g_moe_bias_bar), 1);
    mbar_fence_init();
    mbar_arrive_expect_tx(smem_u32(&g_moe_bias_bar), kExperts * 4);
    bulk_g2s(smem_u32(smem + moe::kBiasOff), args.bias, kExperts * 4, smem_u32(&g_moe_bias_bar));
  }
  __syncthreads();
  const uint32_t epoch = g_moe_epoch;
  if (cta >= moe::kExitCtaBase) { // six idle CTAs: epoch counter advanced, nothing else
    return;
  }
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads) {
      if (cta == moe::kTailCtaBase)
        moe::act_records_l2_warm(arena); // ACT-WARM (after the entry barrier; TAIL CTA producer)
      moe::RingProducer prod{ring, rjob >= 0 ? 2u : 0u, l2_evict_first()};
      moe::producer_main(prod, args, cta, smem, arena, epoch, smem_u32(&g_moe_sel_bar),
                         smem_u32(&g_moe_sel_all_bar), smem_u32(&g_moe_xq_bar));
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
  moe::RingConsumer cons{ring, 0u};
  static_assert(moe::router_job(0) < 0 && kQ == 1,
                "the public NORM CTA is never a router CTA (else-branch below is exact)");
  // ROUTER-FIRST code order: the router CTAs' private NORM + router block is the first consumer
  // block after the setmaxnreg handshake; the public NORM (CTA 0, never a router CTA: router_job(0)
  // < 0) is its else-branch. Same work per CTA.
  if (rjob >= 0) {
    moe::norm_router_row(smem, tid, lane, warp, smem_u32(&g_moe_nin_bar[0]));
    moe::router_logits(args, cons, arena, epoch, rjob, cta, smem, tid, lane, warp);
  } else if (moe::is_norm_cta(cta)) {
    moe::norm_token(args, arena, epoch, cta, smem, tid, lane, warp, smem_u32(&g_moe_nin_bar[0]));
  }
  if (moe::is_expert_worker_cta(cta)) {
    const int t = 0;
    // a routed GU worker's first GU page is ring item (rjob >= 0 ? 2 : 0) = a
    // first-use slot (FULL phase 0); the ROUTE lane that forms this CTA's selection issues it (the
    // producer starts its GU stream at page 1).
    const uint32_t first_item = rjob >= 0 ? 2u : 0u;
    static_assert(kRingSlots > 2, "the first routed GU item (0 or 2) is a first-use slot");
    const bool route_issue = moe::is_routed_gu_cta(cta);
    // an expert worker needs only rounds 0 .. its own
    // selection; CTA 0 forms all four ids (route_ids); no worker forms the weights (owner_token,
    // their only reader, runs on the OWNER CTAs' own route_token).
    const int sel = moe::expert_selection(cta);
    moe::route_token(args, arena, epoch, t, cta, smem, tid, lane, warp, smem_u32(&g_moe_sel_bar),
                     sel, smem_u32(&g_moe_bias_bar), cta == 0 ? kTopExperts - 1 : sel, false,
                     route_issue ? &ring : nullptr, first_item);
    if (tid == 0)
      mbar_arrive(smem_u32(&g_moe_sel_all_bar));
    if (tid == 0 && cta == 0) {
      const moe::Route &route = *reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff);
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s)
        args.route_ids[s] = route.ids[0][s];
    }
    if (moe::is_routed_gu_cta(cta)) {
      // every routed GU worker is a router CTA (TOKEN-DOWN) and forms Qmx(n) from its
      // own private n row (no arena xq hop).
      static_assert(moe::router_job(moe::kRouterCtaBase) >= 0,
                    "routed GU workers hold the private n row");
      moe::stage_xq_private(smem, tid);
      moe::gate_up_slab<false, 2>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    }
    moe::down_expert_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp);
  }
  if (moe::is_shared_gu_cta(cta)) {
    moe::stage_xq<true>(arena, smem, smem_u32(&g_moe_xq_bar), tid, epoch);
    moe::gate_up_slab<true>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    if (moe::is_shared_down_cta(cta))
      moe::down_shared_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp);
  }
  const int opart = moe::owner_part(cta), tpart = moe::tail_part(cta);
  if (opart >= 0) {
    moe::route_token(args, arena, epoch, 0, cta, smem, tid, lane, warp, smem_u32(&g_moe_sel_bar), 0,
                     smem_u32(&g_moe_bias_bar), kTopExperts - 1, true);
    moe::owner_token(args, arena, epoch, 0, opart, smem, tid);
  }
  if (tpart >= 0)
    moe::tail_token(args, arena, epoch, 0, tpart, tid);
}

} // namespace m3

namespace m3 {
// ROUTER-KHALF setup packer: router bf16 [384][7168] -> [96 job][2 half][4 row][3600] (3584 values
// + 16 zero pad per half row).
__global__ void moe_pack_router_khalf(const uint16_t *__restrict__ w, uint16_t *__restrict__ out) {
  constexpr int kPadded = int(kRouterHalfOff / 2); // 3600 elements per padded half row
  const size_t total = size_t(kRouterImageBytes / 2);
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += size_t(gridDim.x) * blockDim.x) {
    const int k = int(i % kPadded);
    size_t t = i / kPadded;
    const int r = int(t % kRouterJobExperts);
    t /= kRouterJobExperts;
    const int h = int(t % 2);
    const int j = int(t / 2);
    out[i] = k < kRouterHalfK
                 ? w[size_t(kRouterJobExperts * j + r) * kH + size_t(h) * kRouterHalfK + k]
                 : uint16_t(0);
  }
}
} // namespace m3

extern "C" {
// generic packers (m3_pack.cu, linked separately)
int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                        int k_per_page, int mode, void *out, cudaStream_t stream);
int m3_pack_mxfp8_pages_perm(const void *payload, const void *scales, int rows, int K,
                             int rows_per_page, int k_per_page, int mode, int perm_p, void *out,
                             cudaStream_t stream);
int m3_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                       cudaStream_t stream);
int m3_moe_mxfp8_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3::moe_mxfp8_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::moe::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::moe_mxfp8_persistent, m3::kBlock,
                                                m3::moe::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4; // co-residency of all kGrid CTAs
}
int m3_launch_moe_mxfp8(const m3::MoeArgsMx *args, cudaStream_t stream) {
  m3::moe_mxfp8_persistent<<<m3::kGrid, m3::kBlock, m3::moe::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_moe_mxfp8_args_bytes() { return sizeof(m3::MoeArgsMx); } // size of the argument block
size_t m3_moe_mxfp8_router_pages_bytes() {
  return m3::kRouterImageBytes;
} // 96 x 2 x 28800 (padded K halves)
size_t m3_moe_mxfp8_gu_pages_bytes() {
  return size_t(m3::kExpertSlots) * m3::kGuExpertBytes;
} // 385 x 160 x 29568
size_t m3_moe_mxfp8_down_pages_bytes() {
  return size_t(m3::kExpertSlots) * m3::kDownExpertBytes;
} // 385 x 112 x 21120
// router bf16 [384][7168] -> the padded K-half-page image (lossless permutation + zero pads;
// ROUTER-KHALF).
int m3_moe_mxfp8_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream) {
  m3::moe_pack_router_khalf<<<1024, 256, 0, stream>>>(static_cast<const uint16_t *>(router_bf16),
                                                      static_cast<uint16_t *>(router_pages));
  return int(cudaGetLastError());
}
// One gate/up slot: payload u8 [640][7168] (E4M3, rows [gate; up]) + scales u8 [640][224] -> 160
// mode-1 pages of slot `slot` (page row rr < 8 = gate channel 8 tile + rr, rr >= 8 = up channel 8
// tile + rr - 8; lossless byte permutation).
int m3_moe_mxfp8_pack_gu_slot(const void *payload, const void *scales, int slot, void *gu_pages,
                              cudaStream_t stream) {
  if (slot < 0 || slot >= m3::kExpertSlots)
    return -10;
  if (slot != m3::kSharedSlot) // routed slots in the worker-interleaved page order
                               // (moe::gu_page_pos)
    return m3_pack_mxfp8_pages_perm(
        payload, scales, m3::kRoutedGateUpRows, m3::kH, 16, m3::kGuPageK, 1,
        m3::moe::kGuPagesPerWorker,
        static_cast<uint8_t *>(gu_pages) + size_t(slot) * m3::kGuExpertBytes, stream);
  return m3_pack_mxfp8_pages(payload, scales, m3::kRoutedGateUpRows, m3::kH, 16, m3::kGuPageK, 1,
                             static_cast<uint8_t *>(gu_pages) + size_t(slot) * m3::kGuExpertBytes,
                             stream);
}
// One down slot: payload u8 [7168][320] + scales u8 [7168][10] -> 112 mode-0 pages (page p = rows
// [64 p, 64 p + 64), K = 320).
int m3_moe_mxfp8_pack_down_slot(const void *payload, const void *scales, int slot, void *down_pages,
                                cudaStream_t stream) {
  if (slot < 0 || slot >= m3::kExpertSlots)
    return -10;
  if (slot != m3::kSharedSlot) // routed slots in the worker-interleaved page order
                               // (moe::down_page_pos)
    return m3_pack_mxfp8_pages_perm(
        payload, scales, m3::kH, m3::kRoutedF, m3::kDownRowsPerPage, m3::kRoutedF, 0,
        m3::moe::kDownPagesPerWorker,
        static_cast<uint8_t *>(down_pages) + size_t(slot) * m3::kDownExpertBytes, stream);
  return m3_pack_mxfp8_pages(
      payload, scales, m3::kH, m3::kRoutedF, m3::kDownRowsPerPage, m3::kRoutedF, 0,
      static_cast<uint8_t *>(down_pages) + size_t(slot) * m3::kDownExpertBytes, stream);
}
}
