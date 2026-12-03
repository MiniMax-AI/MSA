// Setup-time lossless re-layout into CTA-balanced variable segments. Five adjacent unit pairs per CTA use one aligned
// 16-byte A fragment per lane; an odd final unit uses a compact 8-byte fragment. The output contains exactly the public
// shard bytes: there is no zero-padded page and no weight duplication.
#include "m3_abi.h"

namespace m3 {
namespace {

// One thread per (CTA, tile slot, slice, K step, lane); inactive sixth slots return.
__global__ void head_pack_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out) {
  const uint64_t total = uint64_t(kGrid) * kMaxTilesPerCta * kConsumerWarps * kSliceSteps * 32;
  for (uint64_t idx = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; idx < total; idx += uint64_t(gridDim.x) * blockDim.x) {
    const int lane = int(idx & 31);
    uint64_t rem = idx >> 5;
    const int j = int(rem % kSliceSteps); rem /= kSliceSteps;
    const int slice = int(rem % kConsumerWarps); rem /= kConsumerWarps;
    const int tile = int(rem % kMaxTilesPerCta);
    const int cta = int(rem / kMaxTilesPerCta);
    const int full_tiles = cta_full_tiles(cta);
    if (tile > full_tiles || (tile == full_tiles && !cta_has_tail(cta))) continue;
    const int g8 = lane >> 2, t = lane & 3;
    const int unit = cta_unit_begin(cta) + 2 * tile;
    const int row_lo = unit * kUnitRows + g8;
    const int k0 = slice * kSliceK + j * 16 + 2 * t;
    const uint16_t* src_lo = w + size_t(row_lo) * kH + k0;
    const uint32_t lo0 = *reinterpret_cast<const uint32_t*>(src_lo);
    const uint32_t lo8 = *reinterpret_cast<const uint32_t*>(src_lo + 8);
    if (tile < full_tiles) {
      const int row_hi = row_lo + kUnitRows;
      const uint16_t* src = w + size_t(row_hi) * kH + k0;
      const uint32_t hi0 = *reinterpret_cast<const uint32_t*>(src);
      const uint32_t hi8 = *reinterpret_cast<const uint32_t*>(src + 8);
      auto* dst = reinterpret_cast<uint4*>(out + full_page_off(cta, tile, slice)) + size_t(j) * 32 + lane;
      *dst = make_uint4(lo0, hi0, lo8, hi8);
    } else {
      auto* dst = reinterpret_cast<uint2*>(out + tail_page_off(cta, slice)) + size_t(j) * 32 + lane;
      *dst = make_uint2(lo0, lo8);
    }
  }
}

}  // namespace
}  // namespace m3

extern "C" {
// w: BF16 [kV16][kH] row-major; out: variable per-CTA segments, total kPagesBytes.
int m3_head_pack_pages(const void* w, void* out, cudaStream_t stream) {
  m3::head_pack_kernel<<<2048, 256, 0, stream>>>(static_cast<const uint16_t*>(w), static_cast<uint8_t*>(out));
  return int(cudaGetLastError());
}
}
