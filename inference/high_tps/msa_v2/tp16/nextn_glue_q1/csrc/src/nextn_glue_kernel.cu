// NextN glue cluster kernel (16 ranks, one launch of kGrid x kBlock per rank in clusters of four CTAs) and its host
// entry points.
#include "nextn_glue_ops.cuh"

namespace m3 {
namespace cg = cooperative_groups;

__shared__ uint32_t g_glue_epoch;
__shared__ __align__(8) uint64_t g_glue_epoch_bar;
__shared__ __align__(8) uint64_t g_glue_ring_bars[kRingSlots];
__shared__ __align__(8) uint64_t g_glue_nin_bar[2];

__global__ __launch_bounds__(kBlock, 1) void __cluster_dims__(4, 1, 1) nextn_glue_persistent(const __grid_constant__ NextnGlueArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t* smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* arena = args.peers[args.rank];
  if (tid == 0) {
    g_glue_epoch = 0u;                                    // value is not a readiness sentinel; epoch_bar publishes it
    mbar_init(smem_u32(&g_glue_epoch_bar), 1);
    mbar_fence_init();
  }
  // Entry copies of a projection CTA, issued by the service warp's lane 0 before the entry sync: the row this split
  // normalizes (the embedding row by id, or the prev_hidden row) and this split's gamma window, then the eight weight
  // pages into the ring. A position-0 row issues no gather: a plain arrive completes the phase and the norm uses v = 0.
  if (tid == kConsumerThreads && glue::is_gemm_cta(cta)) {
    constexpr int t = 0;
    const int split = cta % kSplits;
    const int half = (split * kSplitK) >= kH;
    const int window_begin = split * kSplitK - half * kH;
#pragma unroll
    for (int slot = 0; slot < kRingSlots; ++slot) mbar_init(smem_u32(&g_glue_ring_bars[slot]), 1);
    mbar_init(smem_u32(&g_glue_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_glue_nin_bar[1]), 1);
    mbar_fence_init();
    if (half == 0) {
      if (args.positions[t] == 0) mbar_arrive(smem_u32(&g_glue_nin_bar[0]));
      else {
        const uint32_t tok = uint32_t(args.tokens[t]);     // domain 0 <= id < V (not checked on the device)
        mbar_arrive_expect_tx(smem_u32(&g_glue_nin_bar[0]), kH * 2);
        bulk_g2s(smem_u32(smem + glue::kNormXOff), args.embed_table + size_t(tok) * kH,
                 kH * 2, smem_u32(&g_glue_nin_bar[0]));
      }
    } else {
      mbar_arrive_expect_tx(smem_u32(&g_glue_nin_bar[0]), kH * 2);
      bulk_g2s(smem_u32(smem + glue::kNormXOff), args.prev_hidden + size_t(t) * kH,
               kH * 2, smem_u32(&g_glue_nin_bar[0]));
    }
    mbar_arrive_expect_tx(smem_u32(&g_glue_nin_bar[1]), kSplitK * 2);
    bulk_g2s(smem_u32(smem + glue::kNormGammaOff),
             (half ? args.hnorm_gamma : args.enorm_gamma) + window_begin, kSplitK * 2,
             smem_u32(&g_glue_nin_bar[1]));
    glue::RingProducer prod{glue::make_ring(smem, g_glue_ring_bars), 0u, l2_evict_first()};
    glue::producer_main(prod, args, cta);
  }
  __syncthreads();
  // The epoch is consumed by the 28 publishers (cluster rank 0 of every projection cluster) and the 15 receive CTAs:
  // their service thread advances the per-CTA counter after the entry sync and publishes the value through a one-arrival
  // mbarrier; the publisher's first use sits behind the first cluster barrier, which the service warp joins.
  const bool epoch_consumer = (glue::is_gemm_cta(cta) && (cta % kSplits) == 0) || glue::is_tail_cta(cta);
  if (tid == kConsumerThreads && epoch_consumer) {
    uint32_t* ctr = reinterpret_cast<uint32_t*>(arena + arena::kEpoch) + cta;
    const uint32_t epoch = *ctr + 1u;
    *ctr = epoch;
    g_glue_epoch = epoch;
    mbar_arrive(smem_u32(&g_glue_epoch_bar));
  }

  if (cta >= glue::kIdleCtaBase) {                         // CTA 127 (the grid is exactly kGrid)
    return;
  }

  if (glue::is_gemm_cta(cta)) {
    cg::cluster_group cluster = cg::this_cluster();
    const int split = cta % kSplits;
    // Defensive: the compile-time cluster shape makes the cluster rank equal to the split; a mismatch stops the kernel.
    if (cluster.num_blocks() != unsigned(glue::kClusterCtas) || cluster.block_rank() != unsigned(split))
      asm volatile("trap;");
    if (warp < kConsumerWarps) {
      glue::RingConsumer cons{glue::make_ring(smem, g_glue_ring_bars), 0u};
      glue::norm_job(args, cta, split, smem, tid, lane, warp, smem_u32(&g_glue_nin_bar[0]));
      glue::gemm_split_cluster(cons, args, cta, smem, tid, lane, warp);
    }
    cluster.sync();                                           // publishes all four [split][16] FP32 DSMEM arrays
    if (int(cluster.block_rank()) == 0 && warp == 0) {
      const uint32_t epoch = g_glue_epoch;                   // the service warp joined cluster.sync after publishing it
      glue::owner_tile_cluster(args, epoch, cta / kSplits, smem, lane);
    }
    cluster.sync();                                           // retires every DSMEM reader before any split CTA exits
  } else if (glue::is_tail_cta(cta)) {
    if (warp < kConsumerWarps) {
      mbar_wait(smem_u32(&g_glue_epoch_bar), 0);             // before the first epoch-tag / address use
      glue::tail_owner(args, arena, g_glue_epoch, cta - glue::kTailCtaBase, tid);
    }
  }
}

}  // namespace m3

extern "C" {
// BF16 page packer (m3_pack.cu, linked separately): [rows][K] bf16 -> [rows/16 tiles][K/k_per_page][16 x k_per_page x 2 B]
int m3_pack_bf16_pages(const void* w, int rows, int K, int k_per_page, void* out, cudaStream_t stream);

// Kernel attributes and the residency check: the 128 CTAs must be co-resident as 32 four-CTA clusters.
int m3_nextn_glue_init(int device) {
  int prev = -1; cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess) return -1;
  if (cudaFuncSetAttribute(m3::nextn_glue_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::glue::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(m3::kGrid, 1, 1);
  config.blockDim = dim3(m3::kBlock, 1, 1);
  config.dynamicSmemBytes = m3::glue::kDynamicSmemBytes;
  int c0 = 0;
  cudaError_t e0 = cudaOccupancyMaxActiveClusters(&c0, m3::nextn_glue_persistent, &config);
  if (prev != device) cudaSetDevice(prev);
  return (e0 == cudaSuccess && c0 * m3::glue::kClusterCtas >= m3::kGrid) ? 0 : -4;
}
// One launch per call; the cluster shape (4, 1, 1) is the kernel's compile-time attribute.
int m3_launch_nextn_glue(const m3::NextnGlueArgs* args, cudaStream_t stream) {
  m3::nextn_glue_persistent<<<m3::kGrid, m3::kBlock, m3::glue::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_nextn_glue_eh_pages_bytes() { return size_t(m3::kTotalPages) * m3::kPageBytes; }   // 896 x 14336 = 12845056
size_t m3_nextn_glue_dynamic_smem_bytes() { return m3::glue::kDynamicSmemBytes; }
// eh_proj_shard bf16 [448][14336] (torch nn.Linear rows [448 r, 448 r + 448), K order [enorm | hnorm]) -> 896 BF16 HMMA
// pages [28 tiles][32 K blocks][14336 B] (lossless permutation of the BF16 bytes; m3_pack.cu pack_bf16_kernel).
int m3_nextn_glue_pack_eh(const void* w, void* eh_pages, cudaStream_t stream) {
  return m3_pack_bf16_pages(w, m3::kOwnerRows, m3::kK2, m3::kPageK, eh_pages, stream);
}
}
