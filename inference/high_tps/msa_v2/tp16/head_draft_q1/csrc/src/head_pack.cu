// Setup-time lossless re-layout of the BF16 lm_head shard [kV16][kH] into producer-group items for the m16n8k16
// stream (the page format of m3_abi.h; private to this module). Units [0,kBaseUnits) are paired inside each CTA's
// fixed ten-unit base range. Each final unit becomes two independent four-vocab-row tasks. A base item is 14336 B;
// a diagonal tail-task group item is 14336 B. Every BF16 value is copied verbatim exactly once.
#include "m3_abi.h"

namespace m3 {
namespace {

// One setup block owns the matching runtime CTA. Base pairs use four row-major 8x8 matrices per K16 step for
// ldmatrix.x4. The four-row tail uses the same LDSM layout with four K segments mapped into the sixteen A rows.
__global__ void head_pack_kernel(const uint16_t* __restrict__ w, uint8_t* __restrict__ out) {
  const int cta = int(blockIdx.x);
  if (cta >= kGrid) return;
  const int u_begin = base_unit_begin(cta);
  const uint64_t base_records = uint64_t(kBaseTilesPerCta) * kPagesPerUnit * kSliceSteps * 32u;
  for (uint64_t idx = threadIdx.x; idx < base_records; idx += blockDim.x) {
    const int lane = int(idx & 31u);
    const uint64_t rem = idx >> 5;
    const int j = int(rem % kSliceSteps);
    const uint64_t page = rem / kSliceSteps;
    const int slice = int(page % kPagesPerUnit), tile = int(page / kPagesPerUnit);
    const int u0 = u_begin + 2 * tile;
    const int q = lane >> 3, r = lane & 7;
    const int row = u0 * kUnitRows + ((q & 1) << 3) + r;
    const int k0 = slice * kSliceK + j * 16 + ((q >> 1) << 3);
    const uint4 v = *reinterpret_cast<const uint4*>(w + size_t(row) * kH + k0);
    const int group = ring_group(slice), member = ring_member(slice);
    const int h = j / kHalfSteps, jh = j % kHalfSteps;
    const size_t byte_off = size_t(u0) * kUnitBytes + size_t(h * kRingGroups + group) * kRingSlotBytes
                          + size_t(member) * kMemberFullItemBytes + size_t(jh) * 512u
                          + size_t(q) * 128u + size_t(r) * 16u;
    *reinterpret_cast<uint4*>(out + byte_off) = v;
  }

  const int task = tail_task(cta);
  if (task >= 0) {
    const int unit = kBaseUnits + (task >> 1), row_half = task & 1;
    const uint64_t tail_records = uint64_t(kPagesPerUnit) * kTailSteps * 32u;
    for (uint64_t idx = threadIdx.x; idx < tail_records; idx += blockDim.x) {
      const int lane = int(idx & 31u);
      const uint64_t rem = idx >> 5;
      const int j = int(rem % kTailSteps), slice = int(rem / kTailSteps);
      const int q = lane >> 3, r = lane & 7;
      const int mma_row = ((q & 1) << 3) + r;
      const int segment = mma_row / kRowsPerTailTask;
      const int row = unit * kUnitRows + row_half * kRowsPerTailTask + mma_row % kRowsPerTailTask;
      const int k0 = slice * kSliceK + (segment * kTailSteps + j) * 16 + ((q >> 1) << 3);
      const uint4 v = *reinterpret_cast<const uint4*>(w + size_t(row) * kH + k0);
      const int group = ring_group(slice), member = ring_member(slice);
      const size_t byte_off = size_t(unit) * kUnitBytes + size_t(row_half) * kTailTaskBytes
                            + size_t(group) * kTailGroupItemBytes
                            + size_t(member) * kTailWarpItemBytes + size_t(j) * 512u
                            + size_t(q) * 128u + size_t(r) * 16u;
      *reinterpret_cast<uint4*>(out + byte_off) = v;
    }
  }
}

}  // namespace
}  // namespace m3

extern "C" {
// w: BF16 [kV16][kH] row-major (the public shard); out: kPagesBytes of grouped, CTA-local stream items.
int m3_head_pack_pages(const void* w, void* out, cudaStream_t stream) {
  m3::head_pack_kernel<<<m3::kGrid, 256, 0, stream>>>(static_cast<const uint16_t*>(w), static_cast<uint8_t*>(out));
  return int(cudaGetLastError());
}
}
