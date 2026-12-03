#pragma once

// Scale swizzle of the MXFP8 forward GEMM: compact row-major scales [rows, cols] (row stride ld
// bytes; Transformer Engine's row-wise scale_inv without GEMM swizzle) -> the GEMM-swizzled layout
// of cuBLASLt for [round_up(rows, 128), round_up(cols, 4)]: 512-byte atoms of 128 rows x 4 scales,
// atom (rb, ka) at byte offset (rb * KA + ka) * 512 with KA = round_up(cols, 4) / 4, and inside an
// atom the scale of row r (0..127) and k-block j (0..3) at byte (r % 32) * 16 + (r / 32) * 4 + j.
// Entries outside [rows, cols] become 0.

#include <cuda_runtime.h>

#include <cstdint>

namespace minimax::training::ops::gemm::sm100 {

constexpr int kMaxSwizzleSegments = 2; // the activation and the weight scales of one GEMM
constexpr int kSwizzleAtoms = 8;       // atoms (k-blocks of 4 scales) per warp task
constexpr int kSwizzleThreads = 256;

struct SwizzleSegment {
  const uint8_t *src;
  uint32_t *dst;
  int64_t rows, cols, ld;
};
// start[i]: first warp task of segment i; nkb[i]: its tasks per 128-row block.
struct SwizzleBatch {
  SwizzleSegment d[kMaxSwizzleSegments];
  int32_t start[kMaxSwizzleSegments + 1];
  int32_t nkb[kMaxSwizzleSegments];
  int n;
};

// Batched swizzle (one launch for x and W): one warp per chunk = one 128-row block x 8 atoms (32
// scale bytes per row) of one tensor. Lane l loads the 32 bytes of rows l, 32 + l, 64 + l, 96 + l
// (two 16-byte loads each, full sectors) and writes, for each of the 8 atoms, its 16-byte chunk
// (l): the 4 scales of those 4 rows -- the transpose stays in registers. Chunks that are not whole
// (rows or columns past the tensor, unaligned rows) take a guarded byte path. It releases the
// dependent GEMM grid at its start (griddepcontrol.launch_dependents); the GEMM's TMA producer
// waits for this grid's completion before it reads scales.
__global__ void __launch_bounds__(kSwizzleThreads)
    scale_swizzle_kernel(const __grid_constant__ SwizzleBatch b, int total) {
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int g = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
  if (g >= total)
    return;
  int i = 0;
  while (i + 1 < b.n && g >= b.start[i + 1])
    i++;
  const SwizzleSegment &d = b.d[i];
  const int local = g - b.start[i];
  const int64_t rb = local / b.nkb[i], ka0 = (int64_t)(local % b.nkb[i]) * kSwizzleAtoms;
  const int64_t ka_n = (d.cols + 3) / 4;
  const int na = (int)((ka_n - ka0) < kSwizzleAtoms ? (ka_n - ka0) : kSwizzleAtoms);
  const int64_t c0 = ka0 * 4;
  uint32_t w[4][kSwizzleAtoms];
#pragma unroll
  for (int rg = 0; rg < 4; rg++) {
    const int64_t row = rb * 128 + rg * 32 + lane;
#pragma unroll
    for (int a = 0; a < kSwizzleAtoms; a++)
      w[rg][a] = 0;
    if (row < d.rows) {
      const uint8_t *q = d.src + row * d.ld + c0;
      if (na == kSwizzleAtoms && c0 + 4 * kSwizzleAtoms <= d.cols &&
          (reinterpret_cast<uintptr_t>(q) & 15u) == 0) {
        const uint4 lo = __ldg(reinterpret_cast<const uint4 *>(q)),
                    hi = __ldg(reinterpret_cast<const uint4 *>(q) + 1);
        w[rg][0] = lo.x;
        w[rg][1] = lo.y;
        w[rg][2] = lo.z;
        w[rg][3] = lo.w;
        w[rg][4] = hi.x;
        w[rg][5] = hi.y;
        w[rg][6] = hi.z;
        w[rg][7] = hi.w;
      } else {
#pragma unroll
        for (int a = 0; a < kSwizzleAtoms; a++) {
          if (a < na) {
            uint32_t v = 0;
            for (int j = 0; j < 4; j++)
              if (c0 + 4 * a + j < d.cols)
                v |= (uint32_t)q[4 * a + j] << (8 * j);
            w[rg][a] = v;
          }
        }
      }
    }
  }
  uint4 *out = reinterpret_cast<uint4 *>(d.dst + (rb * ka_n + ka0) * 128) +
               lane; // atom (rb, ka0 + a): chunk lane
#pragma unroll
  for (int a = 0; a < kSwizzleAtoms; a++)
    if (a < na)
      out[a * 32] = make_uint4(w[0][a], w[1][a], w[2][a], w[3][a]);
}

} // namespace minimax::training::ops::gemm::sm100
