// Setup-time lossless re-layout of this rank's lm_head shard into the GEMM's weight blocks
// (head_gemm_layout.h): one block per (tile, stage) of [rows][128 B] with the 128-byte swizzle, the
// last tile's blocks 48 rows. The output holds exactly the public shard bytes (no zero padding, no
// duplication).
#include "head_entry.h"
#include "head_gemm_layout.h"

namespace m3 {
namespace {

// One thread per 16-byte chunk (8 BF16) of the shard.
__global__ void head_gemm_pack_kernel(const uint4 *__restrict__ w, uint8_t *__restrict__ out) {
  constexpr int kChunksPerRow = kH / 8; // 896
  const uint64_t total = uint64_t(kV16) * kChunksPerRow;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total;
       idx += uint64_t(gridDim.x) * blockDim.x) {
    const int row = int(idx / kChunksPerRow), ck = int(idx % kChunksPerRow);
    const int tile = row / gemm::kTileM, r = row % gemm::kTileM;
    const int stage = ck >> 3, c = ck & 7;
    *reinterpret_cast<uint4 *>(out + gemm::a_block_off(tile, stage) + gemm::swz128_off(r, c)) =
        w[idx];
  }
}

} // namespace
} // namespace m3

extern "C" {
// w: BF16 [kV16][kH] row-major; out: the weight blocks, gemm::kWeightBytes in total.
int m3_head_pack_pages(const void *w, void *out, cudaStream_t stream) {
  m3::head_gemm_pack_kernel<<<2048, 256, 0, stream>>>(static_cast<const uint4 *>(w),
                                                      static_cast<uint8_t *>(out));
  return int(cudaGetLastError());
}
}
