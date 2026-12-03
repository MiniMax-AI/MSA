// NEXTN-GLUE PAIR32/V8 kernel: non-winning GEMM CTAs retire into lossless remote-tile receivers.
#include "nextn_glue_ops.cuh"

namespace m3 {

__shared__ uint32_t g_glue_epoch;
__shared__ __align__(8) uint64_t g_glue_ab_bar; // GEMM: the kQ [a | b] K-window rows landed
__shared__ __align__(8) uint64_t
    g_glue_nin_bar[2]; // NORM: [0] v row (embedding / prev_hidden), [1] gamma row

__global__
__launch_bounds__(kBlock,
                  1) void nextn_glue_persistent(const __grid_constant__ NextnGlueArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  if (tid == 0 && glue::is_gemm_cta(cta)) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpoch) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e;
    g_glue_epoch = e;
    mbar_init(smem_u32(&g_glue_ab_bar), 1);
    mbar_fence_init();
  }
  // NORM input staging (row gather by id, or the prev_hidden row, plus the gamma row) issued before
  // the entry sync by the producer thread that privately owns the nin barriers; consumers first
  // touch them after __syncthreads, which orders the init. A position-0 row issues no gather:
  // a plain arrive completes the phase and the consumers use v = 0.
  if (tid == kConsumerThreads && glue::is_norm_cta(cta)) {
    const int t = cta >> 1, half = cta & 1;
    mbar_init(smem_u32(&g_glue_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_glue_nin_bar[1]), 1);
    mbar_fence_init();
    if (half == 0) {
      if (args.positions[t] == 0) {
        mbar_arrive(smem_u32(&g_glue_nin_bar[0]));
      } else {
        const uint32_t tok =
            uint32_t(args.tokens[t]); // domain 0 <= id < V (not checked on the device)
        mbar_arrive_expect_tx(smem_u32(&g_glue_nin_bar[0]), kH * 2);
        bulk_g2s(smem_u32(smem + glue::kNormXOff), args.embed_table + size_t(tok) * kH, kH * 2,
                 smem_u32(&g_glue_nin_bar[0]));
      }
    } else {
      mbar_arrive_expect_tx(smem_u32(&g_glue_nin_bar[0]), kH * 2);
      bulk_g2s(smem_u32(smem + glue::kNormXOff), args.prev_hidden + size_t(t) * kH, kH * 2,
               smem_u32(&g_glue_nin_bar[0]));
    }
    mbar_arrive_expect_tx(smem_u32(&g_glue_nin_bar[1]), kH * 2);
    bulk_g2s(smem_u32(smem + glue::kNormGammaOff), half ? args.hnorm_gamma : args.enorm_gamma,
             kH * 2, smem_u32(&g_glue_nin_bar[1]));
  }
  __syncthreads();
  if (warp >= kConsumerWarps) {
    if (glue::is_gemm_cta(cta)) {
      const uint32_t epoch = g_glue_epoch;
      glue::stage_ab(arena, smem, smem_u32(&g_glue_ab_bar), tid - kConsumerThreads, epoch,
                     (cta - glue::kGemmCtaBase) % kSplits);
    }
    return;
  }
  if (glue::is_norm_cta(cta)) {
    glue::norm_job(args, arena, 0u, cta, smem, tid, lane, warp, smem_u32(&g_glue_nin_bar[0]));
  } else if (glue::is_gemm_cta(cta)) {
    const uint32_t epoch = g_glue_epoch;
    const uint32_t ordinal =
        glue::gemm_split(args, arena, epoch, cta, smem, tid, lane, warp, smem_u32(&g_glue_ab_bar));
    if (ordinal < uint32_t(kSplits - 1)) {
      const int tile = (cta - glue::kGemmCtaBase) / kSplits;
      const int loser = (kSplits - 1) * tile + int(ordinal);
      int task = -1;
      if (warp < 2)
        task = 2 * loser + warp;
      else if (warp == 2 && ordinal == 0u)
        task = 2 * kTiles * (kSplits - 1) + tile;
      if (task >= 0)
        glue::receive_tile_task(args, arena, epoch, task, lane);
    }
  }
}

} // namespace m3

extern "C" {
// generic BF16 page packer (m3_pack.cu, linked separately): [rows][K] bf16 -> [rows/16
// tiles][K/k_per_page][16 x k_per_page x 2 B]
int m3_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                       cudaStream_t stream);

int m3_nextn_glue_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3::nextn_glue_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::glue::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::nextn_glue_persistent, m3::kBlock,
                                                m3::glue::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4;
}
int m3_launch_nextn_glue(const m3::NextnGlueArgs *args, cudaStream_t stream) {
  m3::nextn_glue_persistent<<<m3::kGrid, m3::kBlock, m3::glue::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
// size of the argument block
size_t m3_nextn_glue_args_bytes() { return sizeof(m3::NextnGlueArgs); }
size_t m3_nextn_glue_eh_pages_bytes() {
  return size_t(m3::kTotalPages) * m3::kPageBytes;
} // 448 x 28672 = 12845056
size_t m3_nextn_glue_dynamic_smem_bytes() { return m3::glue::kDynamicSmemBytes; }
// eh_proj_shard bf16 [448][14336] (torch nn.Linear rows [448 r, 448 r + 448), K order [enorm |
// hnorm]) -> 448 BF16 HMMA pages [28 tiles][16 K blocks][28672 B] (lossless permutation of the BF16
// bytes; m3_pack.cu pack_bf16_kernel).
int m3_nextn_glue_pack_eh(const void *w, void *eh_pages, cudaStream_t stream) {
  return m3_pack_bf16_pages(w, m3::kOwnerRows, m3::kK2, m3::kPageK, eh_pages, stream);
}
}
