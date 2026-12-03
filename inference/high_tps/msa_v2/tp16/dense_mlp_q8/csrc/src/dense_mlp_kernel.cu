// Dense MLP persistent mega-kernel (16 ranks, one launch of kGrid x kBlock per rank) and its host entry points.
#include "dense_mlp_ops.cuh"

namespace m3 {

__shared__ uint32_t g_dense_epoch;
__shared__ __align__(8) uint64_t g_dense_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_dense_xq_bar[kGuPages]; // one completion guard for each disjoint operand K page
__shared__ __align__(8) uint64_t g_dense_nin_bar[3];    // NORM: [0] attn_out row, [1] residual row, [2] norm weight

__global__ __launch_bounds__(kBlock, 1) void dense_mlp_persistent(const __grid_constant__ DenseMlpArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t* smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* arena = args.peers[args.rank];
  if (tid == 0) {
    uint32_t* ctr = reinterpret_cast<uint32_t*>(arena + arena::kEpoch) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e;
    g_dense_epoch = e;
    if (dense::is_gu_cta(cta)) {
      for (int p = 0; p < kGuPages; ++p) mbar_init(smem_u32(&g_dense_xq_bar[p]), 1);
      mbar_fence_init();
    }
  }
  dense::ring_init_barriers(g_dense_ring_bars);           // producer warp8 lanes0..6: six full guards plus reader retirement
  // Dependency-free NORM input staging issued before the entry sync by the producer thread that privately owns the
  // nin barriers (init + expect_tx + copies); consumers first touch them after __syncthreads, which orders the init.
  if (tid == kConsumerThreads && dense::is_norm_cta(cta)) {
    mbar_init(smem_u32(&g_dense_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_dense_nin_bar[1]), 1);
    mbar_init(smem_u32(&g_dense_nin_bar[2]), 1);
    mbar_fence_init();
    mbar_arrive_expect_tx(smem_u32(&g_dense_nin_bar[0]), kH * 2);
    bulk_g2s(smem_u32(smem + dense::kNormXOff), args.attn_out + size_t(cta) * kH, kH * 2, smem_u32(&g_dense_nin_bar[0]));
    mbar_arrive_expect_tx(smem_u32(&g_dense_nin_bar[1]), kH * 2);
    bulk_g2s(smem_u32(smem + dense::kNormResOff), args.residual_in + size_t(cta) * kH, kH * 2, smem_u32(&g_dense_nin_bar[1]));
    mbar_arrive_expect_tx(smem_u32(&g_dense_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + dense::kNormGammaOff), args.norm_weight, kH * 2, smem_u32(&g_dense_nin_bar[2]));
  }
  __syncthreads();
  const uint32_t epoch = g_dense_epoch;
  if (cta >= dense::kIdleCtaBase) {                       // CTAs beyond the role map (none in the 152-CTA launch): epoch counter advanced, nothing else
    return;
  }
  const dense::Ring ring = dense::make_ring(smem, g_dense_ring_bars);
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" :: "n"(kProducerRegs));
    if (tid == kConsumerThreads && (dense::is_gu_cta(cta) || dense::is_down_cta(cta))) {
      dense::RingProducer prod{ring, 0u, l2_evict_first()};
      dense::producer_main(prod, args, cta);
    }
    // A second producer warp independently acquires NORM and issues the four
    // operand pages; compute warps wait only for the K page they will read.
    if (tid == kConsumerThreads + 32 && dense::is_gu_cta(cta))
      dense::stage_xq(arena, smem, smem_u32(&g_dense_xq_bar[0]), 0, epoch);
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" :: "n"(kConsumerRegs));
  if (dense::is_norm_cta(cta)) {
    dense::norm_token(args, arena, epoch, cta, smem, tid, lane, warp,
                      smem_u32(&g_dense_nin_bar[0]));
    dense::owner_token<1>(args, arena, epoch, cta, smem, cta, tid);
  } else if (dense::is_gu_cta(cta) || dense::is_down_cta(cta)) {
    dense::RingConsumer cons{ring, 0u};
    if (dense::is_gu_cta(cta)) {
      dense::gate_up_tile(cons, args, arena, epoch, cta, smem, tid, lane, warp,
                          smem_u32(&g_dense_xq_bar[0]));
    }
    if (dense::is_down_cta(cta))
      dense::down_rows(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    if (cta < dense::kWorkCtaBase + kQ * dense::kTailShards)
      dense::tail_token(args, arena, epoch, cta - dense::kWorkCtaBase, cta, tid);
  } else if (dense::is_owner_cta(cta)) {
    const int owner_slot = cta - dense::kOwnerCtaBase;
    if (owner_slot < kQ)
      dense::owner_token<0>(args, arena, epoch, owner_slot, smem, cta, tid);
    else if (owner_slot < 2 * kQ)
      dense::owner_token<2>(args, arena, epoch, owner_slot - kQ, smem, cta, tid);
    else if (owner_slot < 3 * kQ)
      dense::owner_token<3>(args, arena, epoch, owner_slot - 2 * kQ, smem, cta, tid);
    else
      dense::owner_token<4>(args, arena, epoch, owner_slot - 3 * kQ, smem, cta, tid);
  }
}

}  // namespace m3

extern "C" {
// generic packer (m3_pack.cu, linked separately)
int m3_pack_mxfp8_pages(const void* payload, const void* scales, int rows, int K, int rows_per_page, int k_per_page,
                        int mode, void* out, cudaStream_t stream);

int m3_dense_mlp_init(int device) {
  int prev = -1; cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess) return -1;
  if (cudaFuncSetAttribute(m3::dense_mlp_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::dense::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::dense_mlp_persistent, m3::kBlock,
                                                m3::dense::kDynamicSmemBytes);
  if (prev != device) cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4;
}
int m3_launch_dense_mlp(const m3::DenseMlpArgs* args, cudaStream_t stream) {
  m3::dense_mlp_persistent<<<m3::kGrid, m3::kBlock, m3::dense::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_dense_mlp_args_bytes() { return sizeof(m3::DenseMlpArgs); }   // size of the argument block
size_t m3_dense_mlp_gu_pages_bytes() { return size_t(m3::kGuTotalPages) * m3::kGuPageBytes; }     // 448 x 29568
size_t m3_dense_mlp_down_pages_bytes() { return size_t(m3::kDownPages) * m3::kDownPageBytes; }    // 224 x 29568
// gate_up u8 [2 F_r][7168] (E4M3, rows [gate; up]) + gate_up_scales u8 [2 F_r][224] -> GU pages [F_r/8 tiles][4 kpages][29568]
// (mode 1: page row rr < 8 = gate channel 8 tile + rr, rr >= 8 = up channel 8 tile + rr - 8; lossless byte permutation).
int m3_dense_mlp_pack_gu(const void* payload, const void* scales, void* gu_pages, cudaStream_t stream) {
  return m3_pack_mxfp8_pages(payload, scales, m3::kDenseGuRows, m3::kH, 16, m3::kGuPageK, 1, gu_pages, stream);
}
// down u8 [7168][F_r] + down_scales u8 [7168][F_r/32] -> Down pages [224][29568] (mode 0: page p = rows [32p, 32p+32), K = F_r).
int m3_dense_mlp_pack_down(const void* payload, const void* scales, void* down_pages, cudaStream_t stream) {
  return m3_pack_mxfp8_pages(payload, scales, m3::kH, m3::kDenseFr, m3::kDownRowsPerPage, m3::kDenseFr, 0, down_pages, stream);
}
}
