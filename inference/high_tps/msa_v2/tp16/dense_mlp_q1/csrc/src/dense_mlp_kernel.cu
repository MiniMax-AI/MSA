// Dense Q1 MLP: GU-private xq, live-column GU/DOWN, direct BF16-pair all-reduce.
// Two service warps per work CTA receive all sixteen source partials while
// math warps run GU/DOWN. Each lowest-cohort lane owns one public pair.
#include "dense_mlp_ops.cuh"

namespace m3 {

__shared__ uint32_t g_dense_epoch;
__shared__ __align__(8) uint64_t g_dense_ring_bars[2 * kRingSlots + 2];
__shared__ __align__(8) uint64_t
    g_dense_nin_bar[3]; // NORM: [0] attn_out row, [1] residual row, [2] norm weight
__shared__ __align__(8) uint64_t g_dense_receive_ready[2]; // one single-use guard per DOWN page

__global__
__launch_bounds__(kBlock, 1) void dense_mlp_persistent(const __grid_constant__ DenseMlpArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  if (tid == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpoch) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e;
    g_dense_epoch = e;
  }
  dense::ring_init_barriers(
      g_dense_ring_bars); // producer warp8 lanes0..6: six full guards plus reader retirement
  // Dependency-free NORM input staging issued before the entry sync by the producer thread that
  // privately owns the nin barriers (init + expect_tx + copies); consumers first touch them after
  // __syncthreads, which orders the init.
  if (tid == kConsumerThreads && dense::is_gu_cta(cta)) {
    mbar_init(smem_u32(&g_dense_receive_ready[0]), 1);
    mbar_init(smem_u32(&g_dense_receive_ready[1]), 1);
    mbar_init(smem_u32(&g_dense_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_dense_nin_bar[1]), 1);
    mbar_init(smem_u32(&g_dense_nin_bar[2]), 1);
    mbar_fence_init();
    mbar_arrive_expect_tx(smem_u32(&g_dense_nin_bar[0]), kH * 2);
    bulk_g2s(smem_u32(smem + dense::kNormXOff), args.attn_out, kH * 2,
             smem_u32(&g_dense_nin_bar[0])); // GU stages this invocation's live row
    mbar_arrive_expect_tx(smem_u32(&g_dense_nin_bar[1]), kH * 2);
    bulk_g2s(smem_u32(smem + dense::kNormResOff), args.residual_in, kH * 2,
             smem_u32(&g_dense_nin_bar[1]));
    mbar_arrive_expect_tx(smem_u32(&g_dense_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + dense::kNormGammaOff), args.norm_weight, kH * 2,
             smem_u32(&g_dense_nin_bar[2]));
  }
  // NORM has priority at entry. After its three issues, four producer lanes
  // independently stage the disjoint GU pages before the entry CTA barrier.
  // Each lane owns its full guard and one immutable page destination.
  if (warp == kConsumerWarps && dense::is_gu_cta(cta)) {
    __syncwarp();
    if (lane < kGuPages) {
      const uint32_t full = smem_u32(g_dense_ring_bars + lane);
      const uint32_t dst = smem_u32(smem + dense::kRingOff + lane * kRingSlotBytes);
      const uint8_t *src =
          args.gu_pages + (size_t(cta - dense::kWorkCtaBase) * kGuPages + lane) * kGuPageBytes;
      fence_proxy_async();
      mbar_arrive_expect_tx(full, kGuPageBytes);
      bulk_g2s_hint(dst, src, kGuPageBytes, full, l2_evict_first());
    }
  }
  __syncthreads();
  const uint32_t epoch = g_dense_epoch;
  if (cta >= dense::kWorkCtas) {
    if (tid < kConsumerThreads)
      dense::receive_dedicated(args, arena, epoch, cta, tid);
    return;
  }
  const dense::Ring ring = dense::make_ring(smem, g_dense_ring_bars);
  if (warp >= kConsumerWarps) {
    if (tid == kConsumerThreads && (dense::is_gu_cta(cta) || dense::is_down_cta(cta))) {
      dense::RingProducer prod{ring, uint32_t(kGuPages), l2_evict_first()};
      dense::producer_main(prod, args, cta);
    }
    // The only service warp finishes all weight issues, then sends each
    // completed page. Dedicated receiver CTAs never hold this SM's scheduler.
    __syncwarp();
#pragma unroll
    for (int p = 0; p < kDownPagesPerCta; ++p)
      dense::send_down_pages(args, epoch, cta - dense::kWorkCtaBase, smem, lane + p * 32,
                             smem_u32(g_dense_receive_ready));
  } else {
    dense::RingConsumer cons{ring, 0u};
    if (dense::is_gu_cta(cta)) {
      dense::norm_token<true>(args, arena, epoch, 0, smem, tid, lane, warp,
                              smem_u32(&g_dense_nin_bar[0]));
      dense::gate_up_tile(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    }
    if (dense::is_down_cta(cta))
      dense::down_rows(cons, args, arena, epoch, cta, smem, tid, lane, warp,
                       smem_u32(g_dense_receive_ready));
  }
}

} // namespace m3

extern "C" {
// generic packer (m3_pack.cu, linked separately)
int m3_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K, int rows_per_page,
                        int k_per_page, int mode, void *out, cudaStream_t stream);

int m3_dense_mlp_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3::dense_mlp_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::dense::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::dense_mlp_persistent, m3::kBlock,
                                                m3::dense::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4;
}
int m3_launch_dense_mlp(const m3::DenseMlpArgs *args, cudaStream_t stream) {
  m3::dense_mlp_persistent<<<m3::kGrid, m3::kBlock, m3::dense::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_dense_mlp_args_bytes() { return sizeof(m3::DenseMlpArgs); } // size of the argument block
size_t m3_dense_mlp_gu_pages_bytes() {
  return size_t(m3::kGuTotalPages) * m3::kGuPageBytes;
} // 448 x 29568
size_t m3_dense_mlp_down_pages_bytes() {
  return size_t(m3::kDownPages) * m3::kDownPageBytes;
} // 224 x 29568
// gate_up u8 [2 F_r][7168] (E4M3, rows [gate; up]) + gate_up_scales u8 [2 F_r][224] -> GU pages
// [F_r/8 tiles][4 kpages][29568] (mode 1: page row rr < 8 = gate channel 8 tile + rr, rr >= 8 = up
// channel 8 tile + rr - 8; lossless byte permutation).
int m3_dense_mlp_pack_gu(const void *payload, const void *scales, void *gu_pages,
                         cudaStream_t stream) {
  return m3_pack_mxfp8_pages(payload, scales, m3::kDenseGuRows, m3::kH, 16, m3::kGuPageK, 1,
                             gu_pages, stream);
}
// down u8 [7168][F_r] + down_scales u8 [7168][F_r/32] -> Down pages [224][29568] (mode 0: page p =
// rows [32p, 32p+32), K = F_r).
int m3_dense_mlp_pack_down(const void *payload, const void *scales, void *down_pages,
                           cudaStream_t stream) {
  return m3_pack_mxfp8_pages(payload, scales, m3::kH, m3::kDenseFr, m3::kDownRowsPerPage,
                             m3::kDenseFr, 0, down_pages, stream);
}
}
