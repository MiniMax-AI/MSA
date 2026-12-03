#pragma once

// Epilogues of the BF16 GEMM kernel: drain an accumulator half (or a whole work unit) from TMEM and
// write it to C, BF16 by TMA store (dgrad) or fp32 by TMA reduce-add (wgrad). Executed by the 128
// threads of one epilogue warpgroup.

#include <cuda.h>
#include <cuda_bf16.h>

#include <cstdint>

#include "sm100/common/bf16_gemm_config.hpp"
#include "sm100/common/ptx.cuh"
#include "sm100/device/tile_scheduler.cuh"

namespace minimax::training::ops::gemm::sm100 {

// =================================================================================================
// dgrad epilogue of one accumulator half (or of a 128-wide quarter piece). Executed by all 128
// threads of an epilogue warpgroup; kColumns = the columns the warpgroup drains (128, or 64 for a
// quarter piece); kKSplitCells compiles the K-split cell path.
//
// On entry the half is complete: the caller has waited for its accfull barrier and fenced. The
// thread owns TMEM lane `row` (its M row within the CTA's 128) and reads kColumns columns from TMEM
// address `tm`. Steps:
//   1. tcgen05.ld the row's kColumns fp32 values into registers and wait for the loads.
//   2. Release the half: fence, then one elected lane of each warp arrives on rank 0's accempty
//      barrier (empty_bar_masked). The barrier completes with the 16 arrivals of the 8 epilogue
//      warps of both CTAs; after that the MMA issuer may overwrite the half, so this function reads
//      TMEM only before this point.
//   3. K-split tail cell only (xflag != nullptr): combine the fp32 partials of the K parts, see the
//      comment in the body.
//   4. Convert to BF16 with round-to-nearest-even, two values per 32-bit register: the single
//      rounding of each element.
//   5. Write out: every 64-column subtile leaves as two boxes of 64 rows x 64 BF16 (8 KB), through
//      the warpgroup's staging buffer and a TMA store at {column, row} = {col0 + 64 sub, m0_cta +
//      64 hr}.
// Staging discipline of one box (`issuer` is the one thread of the warpgroup that issues its TMA
// stores):
//   issuer   cp.async.bulk.wait_group.read 0: every earlier store of this thread has finished
//            reading the staging buffer;
//   all      bar.sync of the warpgroup's 128 threads: nobody overwrites the buffer before that;
//   rows     the 64 threads whose rows are in the box write their 128-B row (128-B swizzle) and
//            fence it for the async proxy;
//   all      bar.sync: every row is written and fenced before the TMA reads the buffer;
//   issuer   TMA store, then commit_group. The store is skipped when the box lies wholly beyond M
//            or N. A box that is partly out of range is issued, and the TMA writes only the
//            elements inside the tensor map's extents. The group is committed in both cases.
// Parameters: wg = warpgroup (0 / 1); m0_cta = first global M row of this CTA; col0 = global N
// column of the warpgroup's first column; stg_smem / stg_gen = the warpgroup's staging buffer
// (shared-window address / generic pointer); c_pol = L2 policy of the store; xflag / xcell = flags
// and fp32 slots of the K-split cell (nullptr otherwise); role_s = shared words used to pass a role
// to the warpgroup; kp = this item's K part, sk = K parts.
// =================================================================================================
template <int kColumns, bool kKSplitCells>
__device__ __forceinline__ void
epilogue_dgrad_half(uint32_t tm, int row, int wg, bool issuer, int m0_cta, int col0, int M, int N,
                    uint32_t stg_smem, char *stg_gen, int empty_bar_masked,
                    const CUtensorMap *C_tmap, uint64_t c_pol, int32_t *xflag, float *xcell,
                    volatile int *role_s, int kp, int sk) {
  constexpr int kLoads = kColumns / 64; // x64 TMEM loads = 64-column BF16 subtiles
  static_assert(kLoads == 1 || kLoads == 2, "kColumns = 64 or 128");
  uint32_t p[32 * kLoads];
  {
    uint32_t v0[64], v1[64];
    tcgen05_ld_32x32b_x64(tm, v0);
    if constexpr (kLoads == 2)
      tcgen05_ld_32x32b_x64(tm + 64, v1);
    tcgen05_wait_ld();
    // The values are in registers: release the half to the MMA issuer now, before the conversion
    // and the write-out. Order: tcgen05.ld, tcgen05.wait::ld, tcgen05.fence::before_thread_sync,
    // then the barrier arrival.
    tcgen05_fence_before_thread_sync();
    if (elect_sync())
      mbarrier_arrive_remote(empty_bar_masked);
    if constexpr (kLoads == 2 && kKSplitCells) {
      if (xflag != nullptr) {
        // K-split tail cell. The K range of a tail piece is cut into sk parts (2 or 4); each part
        // is a separate item and may run in a different cluster. For the same 128 rows x 128
        // columns (this CTA rank, this warpgroup) the parts share one cell of xbuf: two flag words
        // (xflag[0] counts the parts that arrived, xflag[1] the parts that published) and sk slots
        // of 128 x 128 fp32 values, stored column-major so that a warp's 32 rows of a column are
        // contiguous.
        //   every part    takes its arrival rank (role) with an atomic add on xflag[0] and parks
        //                 its partial in slot kp;
        //   role < sk-1   publishes (fence, atomic add on xflag[1]) and returns: this part stores
        //                 nothing to C;
        //   role = sk-1   (the last part to arrive) waits until the other sk - 1 parts have
        //                 published, reads the sk slots back and sums them in K-part order, ((p0 +
        //                 p1) + p2) + p3, into v0 / v1. The rounding and the store below then run
        //                 once for the cell.
        // The sum is formed in slot order whichever part arrives last, so the result does not
        // depend on the finishing order. The issuer takes the role and hands it to the warpgroup
        // through role_s[wg], read after a bar.sync.
        if (issuer)
          role_s[wg] = atomicAdd(xflag, 1);
        {
          float *slot = xcell + (size_t)kp * kScratchCellFloats;
#pragma unroll
          for (int i = 0; i < 64; i++)
            __stcg(slot + i * kBlockM + row, __uint_as_float(v0[i]));
#pragma unroll
          for (int i = 0; i < 64; i++)
            __stcg(slot + (64 + i) * kBlockM + row, __uint_as_float(v1[i]));
        }
        // every thread of the warpgroup has parked its row, and the issuer's role is visible to all
        // of them
        bar_sync_epilogue_wg(wg);
        const int role = role_s[wg];
        if (role < sk - 1) {
          if (issuer) {
            __threadfence();
            atomicAdd(xflag + 1, 1);
          } // publish this part's slot
          return;
        }
        // Last part to arrive: wait until the other sk - 1 parts have published. Those parts took
        // their roles earlier; they only park and publish and never wait for another part, so this
        // wait cannot deadlock. The other threads of the warpgroup wait for the issuer at the
        // bar.sync.
        if (issuer) {
          while (ld_acquire_gpu(xflag + 1) < sk - 1)
            __nanosleep(64);
        }
        bar_sync_epilogue_wg(wg);
#pragma unroll
        for (int c0 = 0; c0 < 128; c0 += 16) {
          float acc[16];
#pragma unroll
          for (int i = 0; i < 16; i++)
            acc[i] = __ldcg(xcell + (c0 + i) * kBlockM + row);
#pragma unroll
          for (int j = 1; j < 4; j++) { // slots 1 .. sk - 1 in K-part order (sk <= 4)
            if (j < sk) {
              const float *slot = xcell + (size_t)j * kScratchCellFloats;
#pragma unroll
              for (int i = 0; i < 16; i++)
                acc[i] += __ldcg(slot + (c0 + i) * kBlockM + row);
            }
          }
#pragma unroll
          for (int i = 0; i < 16; i++) {
            if (c0 < 64)
              v0[c0 + i] = __float_as_uint(acc[i]);
            else
              v1[c0 - 64 + i] = __float_as_uint(acc[i]);
          }
          asm volatile("" ::
                           : "memory"); // empty asm with a memory clobber: a compiler barrier per
                                        // 16-column group
        }
        // Reset the cell's flags for the next launch that uses this plan (it is ordered after this
        // launch on the stream). Every other part has published and does not touch the flags again
        // in this launch.
        if (issuer) {
          xflag[0] = 0;
          xflag[1] = 0;
        }
      }
    }
// The single BF16 rounding of each element: round-to-nearest-even, two fp32 values packed into one
// 32-bit register.
#pragma unroll
    for (int i = 0; i < 32; i++) {
      nv_bfloat162 b2 = __float22bfloat162_rn(
          make_float2(__uint_as_float(v0[2 * i]), __uint_as_float(v0[2 * i + 1])));
      p[i] = *reinterpret_cast<uint32_t *>(&b2);
    }
    if constexpr (kLoads == 2) {
#pragma unroll
      for (int i = 0; i < 32; i++) {
        nv_bfloat162 b2 = __float22bfloat162_rn(
            make_float2(__uint_as_float(v1[2 * i]), __uint_as_float(v1[2 * i + 1])));
        p[32 + i] = *reinterpret_cast<uint32_t *>(&b2);
      }
    }
  }
// Write-out, see the staging discipline in the function comment. Rows [64 hr, +64) of the warpgroup
// belong to two of its four warps; only those threads write the staging buffer for box hr, all 128
// take part in the two bar.sync.
#pragma unroll
  for (int sub = 0; sub < kLoads; sub++) {
#pragma unroll
    for (int hr = 0; hr < 2; hr++) {
      if (issuer)
        bulk_wait_group_read<0>(); // earlier stores have finished reading the staging buffer
      bar_sync_epilogue_wg(wg);
      if ((row >> 6) == hr) {
#pragma unroll
        for (int c = 0; c < 8; c++) {
          *reinterpret_cast<uint4 *>(stg_gen + stg_swizzled_offset(row & 63, c)) =
              make_uint4(p[32 * sub + 4 * c], p[32 * sub + 4 * c + 1], p[32 * sub + 4 * c + 2],
                         p[32 * sub + 4 * c + 3]);
        }
        fence_proxy_async_shared_cta(); // make the row visible to the TMA (async proxy)
      }
      bar_sync_epilogue_wg(wg); // all rows of the box are written and fenced
      if (issuer) {
        if (m0_cta + 64 * hr < M && col0 + 64 * sub < N) // skip a box wholly beyond M or N
          tma_store_2d_hint(C_tmap, stg_smem, col0 + 64 * sub, m0_cta + 64 * hr, c_pol);
        bulk_commit_group(); // one bulk group per box, also when the store was skipped
      }
    }
  }
}

// One box of the dgrad write-out: rows [64 hr, +64) of the warpgroup x 64 BF16 columns, taken from
// p[kOffset .. kOffset + 32) (this thread's packed row of a 64-column subtile) and stored at {col,
// m0_cta + 64 hr}. Staging discipline as described at epilogue_dgrad_half: wait_group.read 0 by the
// issuer, bar.sync, the box's 64 threads write and fence their rows, bar.sync, TMA store unless the
// box lies wholly beyond M or N, commit_group.
template <int kOffset, int kNumPacked>
__device__ __forceinline__ void dgrad_store_box(const uint32_t (&p)[kNumPacked], int hr, int row,
                                                int wg, bool issuer, int m0_cta, int col, int M,
                                                int N, uint32_t stg_smem, char *stg_gen,
                                                const CUtensorMap *C_tmap, uint64_t c_pol) {
  if (issuer)
    bulk_wait_group_read<0>();
  bar_sync_epilogue_wg(wg);
  if ((row >> 6) == hr) {
#pragma unroll
    for (int c = 0; c < 8; c++)
      *reinterpret_cast<uint4 *>(stg_gen + stg_swizzled_offset(row & 63, c)) =
          make_uint4(p[kOffset + 4 * c], p[kOffset + 4 * c + 1], p[kOffset + 4 * c + 2],
                     p[kOffset + 4 * c + 3]);
    fence_proxy_async_shared_cta();
  }
  bar_sync_epilogue_wg(wg);
  if (issuer) {
    if (m0_cta + 64 * hr < M && col < N)
      tma_store_2d_hint(C_tmap, stg_smem, col, m0_cta + 64 * hr, c_pol);
    bulk_commit_group();
  }
}

// fp32 -> BF16 of 64 values, round-to-nearest-even, two per 32-bit register: the single rounding of
// each dgrad element.
__device__ __forceinline__ void pack_bf16x64(const uint32_t (&v)[64], uint32_t (&p)[32]) {
#pragma unroll
  for (int i = 0; i < 32; i++) {
    nv_bfloat162 b2 = __float22bfloat162_rn(
        make_float2(__uint_as_float(v[2 * i]), __uint_as_float(v[2 * i + 1])));
    p[i] = *reinterpret_cast<uint32_t *>(&b2);
  }
}

// dgrad epilogue of a full unit (both halves). Executed by all 128 threads of an epilogue
// warpgroup, which owns 128 columns of each half: TMEM addresses tmx / tmy, global columns colx /
// coly. Values, rounding and boxes are those of epilogue_dgrad_half; the steps of the two halves
// are interleaved so that each half is released as early as possible:
//   X columns [0, 64) -> BF16;  X columns [64, 128) -> registers;  release X (empty_x);
//     -> BF16
//   store X subtile 0
//   wait for Y (accfull_y, phase_y);  Y columns [0, 64) -> BF16;  Y columns [64, 128) ->
//     registers;  release Y (empty_y);  -> BF16
//   store X subtile 1, Y subtile 0, Y subtile 1
// On entry X is complete (the caller waited for its accfull barrier and fenced). Y becomes complete
// during the unit's tail Y jobs, while X's first subtile is written; it is drained before X's
// second subtile so that the next unit's head Y jobs do not wait for X's write-out. Each warp
// arrives once on empty_x and once on empty_y (16 arrivals complete each barrier).
__device__ __forceinline__ void epilogue_dgrad_unit(uint32_t tmx, uint32_t tmy, int row, int wg,
                                                    bool issuer, int m0_cta, int colx, int coly,
                                                    int M, int N, uint32_t stg_smem, char *stg_gen,
                                                    int empty_x, int empty_y, int accfull_y,
                                                    int phase_y, const CUtensorMap *C_tmap,
                                                    uint64_t c_pol) {
  uint32_t px0[32], px1[32];
  {
    uint32_t v[64];
    tcgen05_ld_32x32b_x64(tmx, v);
    tcgen05_wait_ld();
    pack_bf16x64(v, px0);
    tcgen05_ld_32x32b_x64(tmx + 64, v);
    tcgen05_wait_ld();
    tcgen05_fence_before_thread_sync();
    if (elect_sync())
      mbarrier_arrive_remote(empty_x); // release X: both loads have completed
    pack_bf16x64(v, px1);
  }
  // X subtile 0 (two boxes of 64 rows)
  dgrad_store_box<0>(px0, 0, row, wg, issuer, m0_cta, colx, M, N, stg_smem, stg_gen, C_tmap, c_pol);
  dgrad_store_box<0>(px0, 1, row, wg, issuer, m0_cta, colx, M, N, stg_smem, stg_gen, C_tmap, c_pol);
  uint32_t py0[32], py1[32];
  {
    uint32_t v[64];
    mbarrier_wait(accfull_y, phase_y); // half Y complete (all lanes wait: each loads TMEM)
    tcgen05_fence_after_thread_sync(); // order the TMEM loads after the wait
    tcgen05_ld_32x32b_x64(tmy, v);
    tcgen05_wait_ld();
    pack_bf16x64(v, py0);
    tcgen05_ld_32x32b_x64(tmy + 64, v);
    tcgen05_wait_ld();
    tcgen05_fence_before_thread_sync();
    if (elect_sync())
      mbarrier_arrive_remote(empty_y); // release Y
    pack_bf16x64(v, py1);
  }
  // X subtile 1, then Y subtiles 0 and 1
  dgrad_store_box<0>(px1, 0, row, wg, issuer, m0_cta, colx + 64, M, N, stg_smem, stg_gen, C_tmap,
                     c_pol);
  dgrad_store_box<0>(px1, 1, row, wg, issuer, m0_cta, colx + 64, M, N, stg_smem, stg_gen, C_tmap,
                     c_pol);
  dgrad_store_box<0>(py0, 0, row, wg, issuer, m0_cta, coly, M, N, stg_smem, stg_gen, C_tmap, c_pol);
  dgrad_store_box<0>(py0, 1, row, wg, issuer, m0_cta, coly, M, N, stg_smem, stg_gen, C_tmap, c_pol);
  dgrad_store_box<0>(py1, 0, row, wg, issuer, m0_cta, coly + 64, M, N, stg_smem, stg_gen, C_tmap,
                     c_pol);
  dgrad_store_box<0>(py1, 1, row, wg, issuer, m0_cta, coly + 64, M, N, stg_smem, stg_gen, C_tmap,
                     c_pol);
}

// Combine the two per-die fp32 partials of one 128 x 128 wgrad cell in fixed die order (die 0 +
// die 1) through xbuf before a single TMA reduce-add into C. The first arrival (role 0) parks its
// 128 x 128 partial in xcell, fences and signals xflag[1], returning false (no write to C). The
// second arrival (role 1) waits for xflag[1], adds the parked partial in die order into v0 / v1,
// resets xflag[0..1] for the next stream-ordered launch and returns true.
__device__ __forceinline__ bool wgrad_combine_cell(uint32_t (&v0)[64], uint32_t (&v1)[64], int row,
                                                   int wg, bool issuer, int32_t *xflag,
                                                   float *xcell, volatile int *role_s, int kset) {
  if (issuer)
    role_s[wg] = atomicAdd(xflag, 1);
  bar_sync_epilogue_wg(wg);
  const int role = role_s[wg];
  if (role == 0) {
#pragma unroll
    for (int i = 0; i < 64; i++)
      __stcg(xcell + i * kBlockM + row, __uint_as_float(v0[i]));
#pragma unroll
    for (int i = 0; i < 64; i++)
      __stcg(xcell + (64 + i) * kBlockM + row, __uint_as_float(v1[i]));
    bar_sync_epilogue_wg(wg);
    if (issuer) {
      __threadfence();
      atomicAdd(xflag + 1, 1);
    }
    return false;
  }
  if (issuer) {
    while (ld_acquire_gpu(xflag + 1) < 1)
      __nanosleep(64);
  }
  bar_sync_epilogue_wg(wg);
#pragma unroll
  for (int c0 = 0; c0 < 128; c0 += 16) {
    float other[16];
#pragma unroll
    for (int i = 0; i < 16; i++)
      other[i] = __ldcg(xcell + (c0 + i) * kBlockM + row);
#pragma unroll
    for (int i = 0; i < 16; i++) {
      uint32_t &dst = (c0 < 64) ? v0[c0 + i] : v1[c0 - 64 + i];
      const float mine = __uint_as_float(dst);
      dst = __float_as_uint(kset == 0 ? (mine + other[i]) : (other[i] + mine));
    }
    asm volatile("" ::: "memory");
  }
  bar_sync_epilogue_wg(wg);
  if (issuer) {
    xflag[0] = 0;
    xflag[1] = 0;
  }
  return true;
}

// =================================================================================================
// wgrad epilogue of one accumulator half (or of a 128-wide quarter piece). Executed by all 128
// threads of an epilogue warpgroup; kColumns = the columns the warpgroup drains (128, or 64 for a
// quarter piece).
//
// Entry condition, release of the half (steps 1 and 2) and staging discipline are those of
// epilogue_dgrad_half. Differences: the fp32 values are not converted; the kColumns columns leave
// as kColumns / 32 subtiles of 128 rows x 32 fp32 (16 KB; all 128 threads write their row); each
// subtile is added to main_grad by a TMA reduce-add at {col0 + 32 sub, m0_cta}
// (cp.reduce.async.bulk.tensor .add with the FLOAT32 tensor map: one fp32 add per element,
// performed in the L2 cache). The reduce-add is the only write to C and the place where the partial
// sums of different items meet (reorderings (2) and (3) of the file header). r_pol = L2 policy of
// the reduce-add; spread_ns = pause between subtiles.
// =================================================================================================
template <int kColumns, bool kKSplitCells = false>
__device__ __forceinline__ void
epilogue_wgrad_half(uint32_t tm, int row, int wg, bool issuer, int m0_cta, int col0, int M, int N,
                    uint32_t stg_smem, char *stg_gen, int empty_bar_masked,
                    const CUtensorMap *C_tmap, int spread_ns, uint64_t r_pol,
                    int32_t *xflag = nullptr, float *xcell = nullptr,
                    volatile int *role_s = nullptr, int kset = 0, int gt_step_ns = 0) {
  constexpr int kLoads = kColumns / 64; // number of x64 TMEM loads
  static_assert(kLoads == 1 || kLoads == 2, "kColumns = 64 or 128");
  uint32_t v0[64], v1[64];
  tcgen05_ld_32x32b_x64(tm, v0);
  if constexpr (kLoads == 2)
    tcgen05_ld_32x32b_x64(tm + 64, v1);
  tcgen05_wait_ld();
  tcgen05_fence_before_thread_sync();
  if (elect_sync())
    mbarrier_arrive_remote(empty_bar_masked); // release the half: its values are in registers
  if constexpr (kLoads == 2 && kKSplitCells) {
    if (xflag != nullptr &&
        !wgrad_combine_cell(v0, v1, row, wg, issuer, xflag, xcell, role_s, kset))
      return;
  }
  uint64_t t0_gt = 0;
  if (issuer && gt_step_ns > 0)
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0_gt));
#pragma unroll
  for (int sub = 0; sub < 2 * kLoads; sub++) {
    if (gt_step_ns > 0) {
      if (issuer && (2 * sub + wg) > 0) {
        const uint64_t deadline = t0_gt + (uint64_t)(2 * sub + wg) * (uint64_t)gt_step_ns;
        uint64_t now;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        while (now < deadline) {
          __nanosleep(64);
          asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
        }
      }
    } else if (sub > 0 && spread_ns > 0) {
      __nanosleep(spread_ns); // pause between subtiles (write-out pacing)
    }
    if (issuer)
      bulk_wait_group_read<0>(); // earlier reduce-adds have finished reading the staging buffer
    bar_sync_epilogue_wg(wg);
    char *rowp = stg_gen;
#pragma unroll
    for (int c = 0; c < 8; c++) {
      const int i = (sub & 1) * 32 + 4 * c;
      const uint4 val = (sub < 2) ? make_uint4(v0[i], v0[i + 1], v0[i + 2], v0[i + 3])
                                  : make_uint4(v1[i], v1[i + 1], v1[i + 2], v1[i + 3]);
      *reinterpret_cast<uint4 *>(rowp + stg_swizzled_offset(row, c)) = val;
    }
    fence_proxy_async_shared_cta(); // make the rows visible to the TMA (async proxy)
    bar_sync_epilogue_wg(wg);       // all 128 rows are written and fenced
    if (issuer) {
      if (m0_cta < M && col0 + kWgradSubtileCols * sub < N) // skip a subtile wholly beyond M or N
        tma_reduce_add_2d_hint(C_tmap, stg_smem, col0 + kWgradSubtileCols * sub, m0_cta, r_pol);
      bulk_commit_group(); // one bulk group per subtile, also when the add was skipped
    }
  }
}

// One subtile of the wgrad write-out: 128 rows x 32 fp32 columns, columns [32 kHigh, +32) of v
// (this thread's row of a 64-column group), reduce-added at {col, m0_cta}. Staging discipline as
// described at epilogue_dgrad_half, with all 128 threads writing.
template <int kHigh>
__device__ __forceinline__ void wgrad_store_subtile(const uint32_t (&v)[64], int row, int wg,
                                                    bool issuer, int m0_cta, int col, int M, int N,
                                                    uint32_t stg_smem, char *stg_gen,
                                                    const CUtensorMap *C_tmap, uint64_t r_pol) {
  if (issuer)
    bulk_wait_group_read<0>();
  bar_sync_epilogue_wg(wg);
#pragma unroll
  for (int c = 0; c < 8; c++) {
    const int i = kHigh * 32 + 4 * c;
    *reinterpret_cast<uint4 *>(stg_gen + stg_swizzled_offset(row, c)) =
        make_uint4(v[i], v[i + 1], v[i + 2], v[i + 3]);
  }
  fence_proxy_async_shared_cta();
  bar_sync_epilogue_wg(wg);
  if (issuer) {
    if (m0_cta < M && col < N)
      tma_reduce_add_2d_hint(C_tmap, stg_smem, col, m0_cta, r_pol);
    bulk_commit_group();
  }
}

// wgrad epilogue of a full unit (both halves). Executed by all 128 threads of an epilogue
// warpgroup, which owns 128 columns of each half: TMEM addresses tmx / tmy, global columns colx /
// coly. Bytes and reduce-adds are those of epilogue_wgrad_half; the steps are interleaved so that Y
// is released as early as the two register arrays v0 / v1 allow:
//   X -> v0, v1;  release X (empty_x);  add X subtiles 0, 1 (from v0)
//   wait for Y (accfull_y, phase_y);  Y columns [0, 64) -> v0 (free again);  add X subtiles 2, 3
//     (from v1)
//   Y columns [64, 128) -> v1;  release Y (empty_y);  add Y subtiles 0 .. 3, pausing
//     kWgradSpreadNs between them
// On entry X is complete (the caller waited for its accfull barrier and fenced). Each warp arrives
// once on empty_x and once on empty_y.
__device__ __forceinline__ void epilogue_wgrad_unit(uint32_t tmx, uint32_t tmy, int row, int wg,
                                                    bool issuer, int m0_cta, int colx, int coly,
                                                    int M, int N, uint32_t stg_smem, char *stg_gen,
                                                    int empty_x, int empty_y, int accfull_y,
                                                    int phase_y, const CUtensorMap *C_tmap,
                                                    int spread_ns, uint64_t r_pol) {
  uint32_t v0[64], v1[64];
  tcgen05_ld_32x32b_x64(tmx, v0);
  tcgen05_ld_32x32b_x64(tmx + 64, v1);
  tcgen05_wait_ld();
  tcgen05_fence_before_thread_sync();
  if (elect_sync())
    mbarrier_arrive_remote(empty_x); // release X
  wgrad_store_subtile<0>(v0, row, wg, issuer, m0_cta, colx, M, N, stg_smem, stg_gen, C_tmap, r_pol);
  wgrad_store_subtile<1>(v0, row, wg, issuer, m0_cta, colx + kWgradSubtileCols, M, N, stg_smem,
                         stg_gen, C_tmap, r_pol);
  mbarrier_wait(accfull_y, phase_y); // half Y complete (all lanes wait: each loads TMEM)
  tcgen05_fence_after_thread_sync(); // order the TMEM loads after the wait
  tcgen05_ld_32x32b_x64(tmy, v0);
  tcgen05_wait_ld();
  wgrad_store_subtile<0>(v1, row, wg, issuer, m0_cta, colx + 2 * kWgradSubtileCols, M, N, stg_smem,
                         stg_gen, C_tmap, r_pol);
  wgrad_store_subtile<1>(v1, row, wg, issuer, m0_cta, colx + 3 * kWgradSubtileCols, M, N, stg_smem,
                         stg_gen, C_tmap, r_pol);
  tcgen05_ld_32x32b_x64(tmy + 64, v1);
  tcgen05_wait_ld();
  tcgen05_fence_before_thread_sync();
  if (elect_sync())
    mbarrier_arrive_remote(empty_y); // release Y: both of its loads have completed
  wgrad_store_subtile<0>(v0, row, wg, issuer, m0_cta, coly, M, N, stg_smem, stg_gen, C_tmap, r_pol);
  if (spread_ns > 0)
    __nanosleep(spread_ns);
  wgrad_store_subtile<1>(v0, row, wg, issuer, m0_cta, coly + kWgradSubtileCols, M, N, stg_smem,
                         stg_gen, C_tmap, r_pol);
  if (spread_ns > 0)
    __nanosleep(spread_ns);
  wgrad_store_subtile<0>(v1, row, wg, issuer, m0_cta, coly + 2 * kWgradSubtileCols, M, N, stg_smem,
                         stg_gen, C_tmap, r_pol);
  if (spread_ns > 0)
    __nanosleep(spread_ns);
  wgrad_store_subtile<1>(v1, row, wg, issuer, m0_cta, coly + 3 * kWgradSubtileCols, M, N, stg_smem,
                         stg_gen, C_tmap, r_pol);
}

// Deterministic two-die k-split wgrad epilogue of a full unit: each half releases TMEM first, then
// combines the two dies' partials in xbuf before issuing one reduce-add per subtile.
__device__ __forceinline__ void epilogue_wgrad_unit_ksplit(
    uint32_t tmx, uint32_t tmy, int row, int wg, bool issuer, int m0_cta, int colx, int coly, int M,
    int N, uint32_t stg_smem, char *stg_gen, int empty_x, int empty_y, int accfull_y, int phase_y,
    const CUtensorMap *C_tmap, int spread_ns, int32_t *xflag_x, float *xcell_x, int32_t *xflag_y,
    float *xcell_y, volatile int *role_s, int kset) {
  uint32_t v0[64], v1[64];
  tcgen05_ld_32x32b_x64(tmx, v0);
  tcgen05_ld_32x32b_x64(tmx + 64, v1);
  tcgen05_wait_ld();
  tcgen05_fence_before_thread_sync();
  if (elect_sync())
    mbarrier_arrive_remote(empty_x);
  if (xflag_x != nullptr &&
      wgrad_combine_cell(v0, v1, row, wg, issuer, xflag_x, xcell_x, role_s, kset)) {
    wgrad_store_subtile<0>(v0, row, wg, issuer, m0_cta, colx, M, N, stg_smem, stg_gen, C_tmap,
                           kL2EvictFirst);
    wgrad_store_subtile<1>(v0, row, wg, issuer, m0_cta, colx + kWgradSubtileCols, M, N, stg_smem,
                           stg_gen, C_tmap, kL2EvictFirst);
    wgrad_store_subtile<0>(v1, row, wg, issuer, m0_cta, colx + 2 * kWgradSubtileCols, M, N,
                           stg_smem, stg_gen, C_tmap, kL2EvictFirst);
    wgrad_store_subtile<1>(v1, row, wg, issuer, m0_cta, colx + 3 * kWgradSubtileCols, M, N,
                           stg_smem, stg_gen, C_tmap, kL2EvictFirst);
  }
  mbarrier_wait(accfull_y, phase_y);
  tcgen05_fence_after_thread_sync();
  tcgen05_ld_32x32b_x64(tmy, v0);
  tcgen05_ld_32x32b_x64(tmy + 64, v1);
  tcgen05_wait_ld();
  tcgen05_fence_before_thread_sync();
  if (elect_sync())
    mbarrier_arrive_remote(empty_y);
  if (xflag_y != nullptr &&
      wgrad_combine_cell(v0, v1, row, wg, issuer, xflag_y, xcell_y, role_s, kset)) {
    wgrad_store_subtile<0>(v0, row, wg, issuer, m0_cta, coly, M, N, stg_smem, stg_gen, C_tmap,
                           kL2EvictFirst);
    if (spread_ns > 0)
      __nanosleep(spread_ns);
    wgrad_store_subtile<1>(v0, row, wg, issuer, m0_cta, coly + kWgradSubtileCols, M, N, stg_smem,
                           stg_gen, C_tmap, kL2EvictFirst);
    if (spread_ns > 0)
      __nanosleep(spread_ns);
    wgrad_store_subtile<0>(v1, row, wg, issuer, m0_cta, coly + 2 * kWgradSubtileCols, M, N,
                           stg_smem, stg_gen, C_tmap, kL2EvictFirst);
    if (spread_ns > 0)
      __nanosleep(spread_ns);
    wgrad_store_subtile<1>(v1, row, wg, issuer, m0_cta, coly + 3 * kWgradSubtileCols, M, N,
                           stg_smem, stg_gen, C_tmap, kL2EvictFirst);
  }
}

} // namespace minimax::training::ops::gemm::sm100
