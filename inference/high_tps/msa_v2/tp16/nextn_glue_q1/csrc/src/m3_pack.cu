// Plan-time lossless weight re-layout into the BF16 HMMA page format. Every BF16 element is copied verbatim; only
// the order changes.
#include "m3_abi.h"

namespace m3 {
namespace {

// BF16 pages: one tile of 16 rows x k_per_page, m16n8k16 A-fragment order [k16 step][lane][16 B] with the lane's
// 16 B = {a0 = (row g8, k 2t, 2t+1), a1 = (g8 + 8, same), a2 = (g8, k + 8, + 9), a3 = (g8 + 8, k + 8, + 9)}.
__global__ void pack_bf16_kernel(const uint16_t* __restrict__ w, int rows, int K, int k_per_page, uint16_t* __restrict__ out) {
  const int tiles = rows / 16, k_blocks = K / k_per_page, ksteps = k_per_page / 16;
  const uint64_t per_page = uint64_t(ksteps) * 32;   // lane fragments
  const uint64_t total = uint64_t(tiles) * k_blocks * per_page;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += uint64_t(gridDim.x) * blockDim.x) {
    const uint64_t page = idx / per_page;
    const uint32_t rem = uint32_t(idx - page * per_page);
    const int tile = int(page / k_blocks), kb = int(page % k_blocks);
    const int ks = rem >> 5, lane = rem & 31, g8 = lane >> 2, tig = lane & 3;
    const int r0 = tile * 16 + g8, r1 = r0 + 8;
    const int k0 = kb * k_per_page + ks * 16 + tig * 2;
    const uint16_t* row0 = w + size_t(r0) * K;
    const uint16_t* row1 = w + size_t(r1) * K;
    uint16_t* dst = out + page * (uint64_t(k_per_page) * 16) + (size_t(ks) * 32 + lane) * 8;
    dst[0] = row0[k0]; dst[1] = row0[k0 + 1];
    dst[2] = row1[k0]; dst[3] = row1[k0 + 1];
    dst[4] = row0[k0 + 8]; dst[5] = row0[k0 + 9];
    dst[6] = row1[k0 + 8]; dst[7] = row1[k0 + 9];
  }
}

}  // namespace
}  // namespace m3

extern "C" {
// w bf16 [rows][K] (row-major) -> pages [rows/16 tiles][K/k_per_page][16 x k_per_page x 2 B].
int m3_pack_bf16_pages(const void* w, int rows, int K, int k_per_page, void* out, cudaStream_t stream) {
  if (rows % 16 || K % k_per_page || k_per_page % 16) return -2;
  m3::pack_bf16_kernel<<<1024, 256, 0, stream>>>(static_cast<const uint16_t*>(w), rows, K, k_per_page, static_cast<uint16_t*>(out));
  return int(cudaGetLastError());
}
}
