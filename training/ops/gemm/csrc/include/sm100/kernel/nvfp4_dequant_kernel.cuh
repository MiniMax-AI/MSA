#pragma once

// Dequantization kernels of the NVFP4 expert dgrad: the weights of all experts of a launch group
// into the BF16 workspace, either expert after expert (M-split launch) or into die-placed weight
// slots by SMs of the die that holds each slot (die-split launch).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "sm100/collective/nvfp4_dequant.cuh"
#include "sm100/common/config.hpp"
#include "sm100/common/ptx.cuh"

namespace minimax::training::ops::gemm::sm100 {

constexpr int kDequantThreads = 256;
constexpr int kDequantUnroll = 8; // 16-byte output chunks per thread per block
// Die-local dequantization tasks: kDequantTaskChunks 16-byte chunks (32 KB of BF16) of one slot per
// block.
constexpr int kDequantTaskChunks = kDequantThreads * kDequantUnroll;
constexpr int kWsDequant0 = 8; // ws[8 .. 10]: task counters of die 0 / 1, finished blocks

struct DequantParams {
  DequantExpert e[kGroupMax];
  int count, K, N, vec; // vec: every packed row base is 4-byte aligned (word loads)
  uint32_t mlo, mhi;    // ceil(2^64 / (N / 8)): row of a 16-byte output chunk by multiply-high
};

// Each thread writes kDequantUnroll 16-byte chunks (8 BF16 = 4 packed bytes = half a scale block).
// Chunk c of row r covers columns [8c, 8c + 8). blockIdx.y counts the experts backwards, so that
// the first expert of the GEMM is dequantized last and is the most likely to still be in L2 when
// the GEMM starts.
__global__ void __launch_bounds__(kDequantThreads)
    nvfp4_dequant_kernel(const __grid_constant__ DequantParams p) {
  const DequantExpert &e = p.e[p.count - 1 - int(blockIdx.y)];
  const uint32_t cpr = uint32_t(p.N) >> 3;
  const uint32_t total = uint32_t(p.K) * cpr;
  const uint32_t base = blockIdx.x * (kDequantThreads * kDequantUnroll) + threadIdx.x;
  dequant_chunks<kDequantUnroll, kDequantThreads>(e, cpr, p.mlo, p.mhi, total, base, p.vec);
}

// Die-local dequantization: every weight slot is written by SMs of the die whose memory holds it.
// The slots of die d form its work list, cut into tasks of kDequantTaskChunks chunks (32 KB of
// BF16) of one slot:
//   list entry sq < na[d]   chunk na[d] - 1 - sq of N half d (die d's own half),
//   list entry sq >= na[d]  chunk ncs - 1 - (sq - na[d]) of N half 1 - d (the chunks of the other
//                           half that the slot table placed in die d's spare slots),
// so chunks are taken from the last expert to the first and the first expert of the GEMM is
// dequantized last. The grid holds exactly one block per task (ntask[0] + ntask[1] blocks). A block
// reads the die of its SM and claims one task of its own die's list, ctr[d] being the next
// unclaimed task (fetch-and-add); when that list is exhausted it takes a task of the other list,
// whose slot is then written across the die boundary. Each task index is returned by exactly one
// fetch-and-add and a block takes at most one task, so with as many blocks as tasks every block
// finds a task and every chunk is written exactly once. The block that counts itself last (ctr[2],
// after its claim) zeroes ctr[0 .. 2], so the next call on the stream starts from zero counters.
// Blocks are short (one 32 KB task), so the SMs of each die keep returning to the block scheduler
// while the dequantization runs: the die split of the slot stores follows the SMs each die actually
// has free, and high-priority kernels of other streams take SMs within one task time instead of
// waiting for a persistent grid to drain.
struct SlotDequantParams {
  DequantExpert e[kGroupMax];
  int kt, ncs,
      vec;      // k-tiles per expert; chunks per N half (count * kt); word loads of the packed rows
  int na[2];    // entries of die d's list taken from its own N half
  int ntask[2]; // tasks of die d's list
  int tps;      // tasks per slot (4 N / kDequantTaskChunks)
  int half_n;   // N / 2
  uint32_t cps, mlo, mhi; // 16-byte chunks per slot row (N / 16); ceil(2^64 / cps)
  __nv_bfloat16 *wq;
  int32_t *ctr;          // ws + kWsDequant0
  const int32_t *sm_die; // SM-to-die table of the call
  int16_t tab[kSlotTableMax];
};
__device__ __forceinline__ int slot_dequant_claim(int32_t *ctr, const int *ntask, int die) {
  const int t = atomicAdd(ctr + die, 1);
  if (t < ntask[die])
    return (die << 30) | t;
  const int t2 = atomicAdd(ctr + (1 - die), 1);
  if (t2 < ntask[1 - die])
    return ((1 - die) << 30) | t2;
  return -1;
}
// kAnyRowScaled: some expert of the call has a per-row amax (dequant_slot_task). Without one the
// kernel fits five resident blocks per SM, so each die's SMs keep more of their die-local slot
// stores in flight.
template <bool kAnyRowScaled>
__global__ void __launch_bounds__(kDequantThreads, kAnyRowScaled ? 4 : 5)
    nvfp4_slot_dequant_kernel(const __grid_constant__ SlotDequantParams p) {
  __shared__ int s_code;
  const int tid = int(threadIdx.x);
  if (tid == 0) {
    const uint32_t sm = smid();
    const int die = (sm < uint32_t(kSmTableInts) && p.sm_die[sm] == 1) ? 1 : 0;
    s_code = slot_dequant_claim(p.ctr, p.ntask, die);
  }
  __syncthreads(); // the claim has been performed (its result is read below)
  const int code = s_code;
  if (tid == 32) {   // one lane of warp 1 counts the block; the other warps start
    __threadfence(); // this block's claim precedes its count
    if (atomicAdd(p.ctr + 2, 1) == int(gridDim.x) - 1) {
      __threadfence(); // every block has claimed
      volatile int32_t *c = p.ctr;
      c[0] = 0;
      c[1] = 0;
      c[2] = 0;
    }
  }
  if (code < 0)
    return; // not reached: one block per task
  const int d = code >> 30, t = code & ((1 << 30) - 1);
  const int sq = t / p.tps, part = t - sq * p.tps;
  const int own = sq < p.na[d];
  const int h = own ? d : 1 - d;
  const int i = own ? p.na[d] - 1 - sq : p.ncs - 1 - (sq - p.na[d]);
  const int slot = p.tab[h * p.ncs + i];
  const int e = i / p.kt, kp = i - e * p.kt;
  dequant_slot_task<kDequantUnroll, kDequantThreads, kAnyRowScaled>(
      p.e[e], int64_t(kp) * 64, uint32_t(h * (p.half_n >> 1)), uint32_t(h * (p.half_n >> 4)), p.cps,
      p.mlo, p.mhi, uint32_t(part) * kDequantTaskChunks + uint32_t(tid), p.vec,
      p.wq + int64_t(slot) * 64 * p.half_n);
}

} // namespace minimax::training::ops::gemm::sm100
