#pragma once

// Die-aware block-scaled NVFP4 grouped (routed-expert) forward GEMM kernel: E2M1 x E2M1 with UE4M3
// scales per 16 elements of K and an fp32 output scale per expert, BF16 output. Up to kGroupMax
// experts share N and K; the plan lists the experts' 256-row M tiles back to back, or the items of
// each die explicitly. It is the BF16 die-aware kernel (bf16_gemm_kernel.cuh) with a block-scaled
// main loop: the same scheduler (per-die lists, claim / steal, adaptive paced steal, cluster launch
// control, mailbox), warp roles, ring discipline, job order with the A-collector pairs and skewed
// unit boundary, and a BF16 epilogue.
//
// GEMM: C[M, N] = A[M, K] x B[N, K]^T per expert, both operands K-major (TE grouped "TN": A = x_e,
// B = W_e), C BF16 row-major (the experts' rows of one output).
//
//   * k-tile = 128 bytes of K per row = 256 E2M1 elements. The ring stages hold one k-tile of a
//     work unit (A 16 KB = 128 rows x 128 B with the 128-B swizzle, B of both halves) and its scale
//     atoms.
//   * MMAs: tcgen05.mma.cta_group::2.kind::mxf4nvf4.block_scale.block16 with the scale factors in
//     TMEM, either K = 64 (kNvfp4K64, 4 MMAs per k-tile; SM100 and SM103) or K = 96 (kNvfp4K96,
//     idesc bit 31, wide units; SM103 only).
//   * Work unit = 256 x 384 (K = 64: half X 256 + half Y 128) or 256 x 448 (K = 96: half X 256 +
//     half Y 192).
//   * Scale factors: per k-tile and 128 rows 4 swizzled atoms of 512 bytes, TMA-loaded with the
//     data. The compact scales are converted into this layout inside the launch
//     (Nvfp4GroupedOperands).
//   * No tail pieces, no K split (plans for this kernel have NS0 = NS1 = 0, ID_K = 1).
//   * The fp32 accumulator is multiplied by alpha (fp32) before the single BF16 rounding.
//
// Numerical contract: the block-scaled products are those of the tensor-core instruction,
// accumulated in fp32 in TMEM over K in ascending k-tile order; alpha_e = fl(fl(amax_w * amax_x) *
// fl(1 / (6 * 6 * 448 * 448))) as Transformer Engine computes it for cuBLASLt; one fp32 -> BF16
// round-to-nearest-even per element of alpha * acc.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <type_traits>

#include "sm100/common/config.hpp"
#include "sm100/common/ptx.cuh"
#include "sm100/device/tile_scheduler.cuh"

namespace minimax::training::ops::gemm::sm100::nvfp4 {

// Warps 0..9 have the roles of the BF16 kernel; warp 10 has no role. The CTA keeps 11 warps (352
// threads): the launch bounds of that thread count are the register budget the kernel is tuned for.
constexpr int kNvfp4Warps = kNumWarps + 1;
constexpr int kNvfp4Threads = kNvfp4Warps * kWarpSize; // 352 threads per CTA
// Formats of the kernel: E2M1 x E2M1 with UE4M3 scales per 16 elements, as K = 64 MMAs (SM100 and
// SM103) or K = 96 MMAs (SM103 only, wide units).
enum Nvfp4Format : int { kNvfp4K64 = 1, kNvfp4K96 = 2 };

// ---- geometry
constexpr int kTileNX = 256;          // N of half X (one 2-CTA MMA of N = 256)
constexpr int kTileNY = 128;          // N of half Y (one 2-CTA MMA of N = 128)
constexpr int kKTileBytes = 128;      // bytes of K per row in a k-tile
constexpr int kAccX = 0, kAccY = 256; // TMEM columns of the halves
constexpr int kSfAtomBytes = 512;     // bytes of one swizzled scale atom (128 rows x 4 scales)
// TMEM columns of the scale factors: two banks of 64 columns, [384, 448) and [448, 512), used by
// consecutive k-tiles in turn. The issuer does not wait for MMA completion before a tcgen05.cp
// overwrites a bank: like the K = 96 issuer, this relies on a tcgen05.mma and a later tcgen05.cp of
// the same thread executing in issue order. Inside a bank: SFA +0
// (<= 16 columns), SFB of half X +16 (<= 32), SFB of half Y +48 (<= 16).
constexpr int kSfBank0 = 384, kSfBankCols = 64;
constexpr int kSfaCol = 0, kSfbXCol = 16, kSfbYCol = 48;
constexpr int kBYBytes = (kTileNY / kCtaGroup) * kKTileBytes; // 8 KB: a CTA's 64 columns of half Y
constexpr int kStagingBytes = 8192; // epilogue staging buffer per warpgroup: 64 rows x 64 BF16

template <int kFormat> struct Fmt;
template <> struct Fmt<kNvfp4K64> {
  static constexpr int kKTileElems = 256;
  static constexpr int kScaleVector = 16;
  static constexpr int kSfAtoms = 4; // 16 scales of 16 = 256 elements per row
  // A / B format E2M1 (kind::mxf4nvf4 code 1), scale format UE4M3 (bit 23 = 0), M = 256, K-major, K
  // = 64
  static constexpr uint32_t kIDesc = (1u << 7) | (1u << 10) | (0u << 23) | (16u << 24);
};
// NVFP4 with K = 96 MMAs (sm_103a; idesc bit 31): the same operands, stages, TMA loads and scale
// atoms as kNvfp4K64; only the MMA issuer differs (see the K96 issuer in the kernel).
template <> struct Fmt<kNvfp4K96> : Fmt<kNvfp4K64> {};

// ---- ring: one stage holds one k-tile of a work unit (all operands of its X and Y jobs)
// data part (SW128 tiles, 1024-byte aligned): A [0, 16K) = this CTA's 128 rows; BX [16K, 32K) =
// this CTA's 128 columns of half X; BY [32K, 40K) = this CTA's 64 columns of half Y. scale part (no
// swizzle): SFA (this CTA's 128 rows), SFBX (all 256 columns of half X), SFBY (all 128 of half Y),
// kSfAtoms atoms of 512 bytes per 128 rows each. The stage is filled by one TMA transaction group
// (one full barrier in the leader CTA) and released by one tcgen05.commit after the last MMA that
// reads it.
constexpr int kNumStages = 4;
constexpr int kStageA = 0, kStageBX = kSlotBytes, kStageBY = 2 * kSlotBytes;
constexpr int kStageData = 2 * kSlotBytes + kBYBytes; // 40 KB
// Wide units (the K = 96 NVFP4 format): half Y = N 192, unit = 448 columns, so a k-tile stage
// carries 16.7 % more MMA work for 12.5 % more bytes. TMEM: half X [0, 256), half Y [256, 448),
// scale-atom rings in [448, 504). The B scales of a wide launch use a unit-aligned swizzled layout:
// per unit of 448 rows 4 blocks of 128 rows (X rows 0..127, 128..255, Y rows 0..127, 128..191 + 64
// zero rows), so the X / Y scale boxes start on a block. The K = 64 format keeps 384-column units.
template <int kFormat> struct Geo {
  static constexpr bool kWide = kFormat == kNvfp4K96;
  static constexpr int kNY = kWide ? 192 : kTileNY;  // N of half Y
  static constexpr int kFormatUnitN = kTileNX + kNY; // columns per work unit
  static constexpr int kBYB =
      (kNY / kCtaGroup) * kKTileBytes;                 // a CTA's columns of half Y in a stage
  static constexpr int kSData = 2 * kSlotBytes + kBYB; // data part of a stage
  static constexpr int kSfbYBlocks = kWide ? 2 : 1;    // 128-row blocks of the half-Y scale box
  static constexpr int kUnitBlocks =
      kWide ? 4 : 0; // B scale blocks per unit (0: blocks of the plain layout)
};
constexpr int kWideUnitN = Geo<kNvfp4K96>::kFormatUnitN;
// Wide units load each CTA's weight rows of both halves with ONE TMA box: CTA r loads the unit's
// weight rows [224 r, +224) into its BX | BY regions (contiguous), so half X (N 256) = unit rows
// [0, 128) and [224, 352) and half Y (N 192) = rows [128, 224) and [352, 448) (one TMA operation
// per stage fewer than separate BX and BY boxes). The B scales of the unit layout, the epilogue's
// output columns and the half-Y test follow this assignment.
constexpr int kWideCtaRows = kWideUnitN / 2; // 224 weight rows per CTA and stage
template <int kFormat> __host__ __device__ constexpr int sfa_bytes() {
  return Fmt<kFormat>::kSfAtoms * kSfAtomBytes;
}
template <int kFormat> __host__ __device__ constexpr int sfb_bytes() {
  return 2 * Fmt<kFormat>::kSfAtoms * kSfAtomBytes;
}
template <int kFormat> __host__ __device__ constexpr int sfy_bytes() {
  return Geo<kFormat>::kSfbYBlocks * Fmt<kFormat>::kSfAtoms * kSfAtomBytes;
}
template <int kFormat> __host__ __device__ constexpr int st_sf_bytes() {
  return sfa_bytes<kFormat>() + sfb_bytes<kFormat>() + sfy_bytes<kFormat>();
}
// dynamic shared memory: [kNumStages data parts][kNumStages scale parts][8 staging boxes] +
// alignment slack. Each epilogue warp stores its 64-column groups through its own 1 KB staging box
// (8 rows x 64 BF16, one 128-byte swizzle atom) by TMA (whole 128-byte lines into the L2 instead of
// 32-byte pieces of 32 rows per store instruction), warp-locally (no warpgroup barrier); the
// remaining 32 columns of a wide half Y go straight from registers.
constexpr int kStaging8Rows = 8, kStaging8Bytes = kStaging8Rows * 128;
constexpr int kLastBoxes =
    12; // boxes per epilogue warp staged at once in the idle ring on a cluster's last unit
// epilogue store pacing: units of at least kPaceMinKTiles k-tiles that have a next unit spread
// their stores kPaceCyclesPerKTile cycles per k-tile of the unit apart, so that they fall inside
// the next unit's main loop instead of arriving as one burst
constexpr int kPaceMinKTiles = 24, kPaceCyclesPerKTile = 45;
template <int kFormat> __host__ __device__ constexpr int smem_bytes() {
  return kNumStages * (Geo<kFormat>::kSData + st_sf_bytes<kFormat>()) +
         kNumEpilogueWarps * kStaging8Bytes + kSmemAlignSlack;
}
static_assert(kStageData % 1024 == 0 && Geo<kNvfp4K96>::kSData % 1024 == 0, "SW128 stages");
static_assert(kNumEpilogueWarps * kLastBoxes * kStaging8Bytes <= kNumStages * kStageData,
              "last-unit boxes fit in the data ring");
static_assert(smem_bytes<kNvfp4K64>() <= 231424 && smem_bytes<kNvfp4K96>() <= 231424,
              "shared memory");
// Static shared memory of the kernel (barriers, mailbox), reserved next to smem_bytes<kFormat>() in
// the opt-in limit, as kBf16GemmStaticSmemReserve for the BF16 kernel.
constexpr int kNvfp4StaticSmemReserve = 1024;
static_assert(kSfaCol + 4 * 4 <= kSfbXCol && kSfbXCol + 8 * 4 <= kSfbYCol &&
                  kSfbYCol + 4 * 4 <= kSfBankCols && kSfBank0 + 2 * kSfBankCols <= 512,
              "TMEM SF columns");

template <int kFormat, int N> __host__ __device__ constexpr uint32_t idesc_n() {
  return Fmt<kFormat>::kIDesc | ((uint32_t)(N >> 3) << 17);
}
// scale ids: bits [29, 31) a_sf_id, bits [4, 6) b_sf_id
__host__ __device__ constexpr uint32_t idesc_sfid(uint32_t d, int a_id, int b_id) {
  return d | ((uint32_t)a_id << 29) | ((uint32_t)b_id << 4);
}

// ---- operands
// Tensor maps of one product: A {K bytes, M} box {128, 128}; BX {K bytes, N} box {128, 128}; BY box
// {128, 64}; SFA / SFX / SFY: 3-D uint32 views {128 words, KA atoms, kRingB row blocks} of the
// swizzled scales with boxes {128, kSfAtoms, 1} / {128, kSfAtoms, 2} / {128, kSfAtoms, 1}; C {N, M}
// BF16 box {64, 64}.
struct Nvfp4Maps {
  CUtensorMap A, BX, BY, SFA, SFX, SFY, C;
  const float *amax_a,
      *amax_b;   // NVFP4: per-tensor amax of A and B (alpha computed in the epilogue)
  int rows;      // M extent of this operand set (the expert's rows)
  int m_base;    // first M tile of the expert in the launch
  char *c;       // C (BF16) of this operand set for the epilogue's direct stores, its row stride in
                 // bytes, and whether
  int64_t c_ldb; // both are 32-byte aligned
  int c_al32;
};
// In-launch scale swizzle: the compact scales of every weight (segment 2e) and activation (segment
// 2e + 1) are converted into the swizzled layout by the epilogue warps of the clusters at kernel
// start (they are idle until the first accumulator is full), in tasks of one 128-row block x
// kSwizzleChunk bytes of scales per row, numbered row block major in segment order (weight 0,
// activation 0, weight 1, ...: the first items' scales first). The tasks of a row block count into
// its flag, a 64-bit word (epoch << 32 | tasks done); the TMA producer waits for the flags of the
// scale row blocks of an item before its first load. The epoch of a launch is one more than the
// number of launches completed on its workspace (ws[kWsLaunches]), read by both CTAs of every
// cluster at kernel start: it grows from launch to launch on the same workspace and flags, also
// when a CUDA Graph replays the launch. Task counter: ws[kWsSwizzleTasks0 + (epoch & 1)], zeroed
// for the next launch by the end-of-launch reset of this one (consecutive launches alternate the
// epoch parity).
constexpr int kSwizzleChunk = 128;   // bytes of scales per row in one task (32 atoms)
constexpr int kWsSwizzleTasks0 = 12; // ws[12], ws[13]: task counters
constexpr int kWsSwizzleDone0 =
    14; // ws[14], ws[15]: tasks done (the producers stop waiting once all are)
struct ScaleSegment {
  const uint8_t *src;
  uint32_t *dst;
  int32_t rows, cols, ld, ulay;
}; // ulay: B scales in the unit layout
struct Nvfp4GroupedOperands {
  Nvfp4Maps e[kGroupMax];
  const int32_t *m_owner;
  ScaleSegment sw[2 * kGroupMax]; // segment 2e: weight e, 2e + 1: activation e
  int32_t rbase[2 * kGroupMax +
                1]; // first row block (flag index) of each segment; rbase[nseg] = all row blocks
  unsigned long long *flags;
  int32_t nseg, nch, ntasks; // nch: tasks per row block; ntasks = rbase[nseg] * nch
};
// the operand set of a claimed item: the expert of the item's M tile travels in Item.su
// (grouped_decode), so the warps that read the mailbox need no load of m_owner per item
__device__ __forceinline__ const Nvfp4Maps &maps_of_item(const Nvfp4GroupedOperands &ops,
                                                         const Item &it) {
  return ops.e[it.su];
}

// ---- in-launch scale swizzle
// Task (row block rb, chunk ch) of segment g, one warp: lane l reads kSwizzleChunk bytes of rows l,
// l + 32, l + 64, l + 96 of the block and writes word (l, m4) of each of the chunk's 16 atoms (one
// coalesced 512-byte store per atom per warp); rows beyond the tensor become zeros. Atom layout:
// scale (r, j) of atom ka at byte (r % 32) * 16 + (r / 32) * 4 + j. cols (= K / 16) is a multiple
// of 16 and src / ld are 16-byte aligned (checked by the host).
__device__ __forceinline__ void swz_task(const ScaleSegment &g, int rb, int ch, int lane) {
  const int c0 = ch * kSwizzleChunk;
  // source rows of block rb: plain layout rows [128 rb, +128); unit layout (wide B scales) block j
  // of unit u = rows 448 u + 128 j (j < 3, 128 rows) or 448 u + 384 (j = 3, 64 rows, the other 64
  // rows of the block are zeros) unit layout (wide B scales): block j of unit u holds the scale
  // rows of MMA columns 128 (j & 1) .. of half X (j < 2) or Y (j >= 2), i.e. unit rows 0..127 (j
  // 0), 224..351 (j 1), 128..223 + 352..383 (j 2), 384..447 + 64 zero rows (j 3)
  const int ub = kWideUnitN * (rb >> 2), uj = rb & 3;
  uint4 v[4][kSwizzleChunk / 16];
#pragma unroll
  for (int m4 = 0; m4 < 4; m4++) {
    const int lr = m4 * 32 + lane;
    const int row = !g.ulay ? rb * 128 + lr
                            : ub + (uj == 0   ? lr
                                    : uj == 1 ? kWideCtaRows + lr
                                    : uj == 2 ? (lr < 96 ? 128 + lr : 256 + lr)
                                              : 384 + lr);
    const bool ok = (!g.ulay || uj != 3 || lr < 64) && row < g.rows;
    const uint8_t *q = g.src + (size_t)row * (size_t)g.ld + c0;
#pragma unroll
    for (int p = 0; p < kSwizzleChunk / 16; p++)
      v[m4][p] = (ok && c0 + 16 * p < g.cols) ? __ldg(reinterpret_cast<const uint4 *>(q + 16 * p))
                                              : make_uint4(0u, 0u, 0u, 0u);
  }
  uint4 *out = reinterpret_cast<uint4 *>(
                   g.dst + ((size_t)rb * (size_t)(g.cols >> 2) + (size_t)(c0 >> 2)) * 128) +
               lane;
#pragma unroll
  for (int p = 0; p < kSwizzleChunk / 16; p++) {
    if (c0 + 16 * p < g.cols) { // atoms 4p .. 4p + 3 of the chunk (32 uint4 per atom)
      out[(4 * p + 0) * 32] = make_uint4(v[0][p].x, v[1][p].x, v[2][p].x, v[3][p].x);
      out[(4 * p + 1) * 32] = make_uint4(v[0][p].y, v[1][p].y, v[2][p].y, v[3][p].y);
      out[(4 * p + 2) * 32] = make_uint4(v[0][p].z, v[1][p].z, v[2][p].z, v[3][p].z);
      out[(4 * p + 3) * 32] = make_uint4(v[0][p].w, v[1][p].w, v[2][p].w, v[3][p].w);
    }
  }
}
// one more task of the row block done in this epoch, without waiting: max with (ep << 32) replaces
// the word of a smaller (earlier) epoch by (ep << 32 | 0) and leaves a word of this epoch
// unchanged, then + 1 (same thread, same address: applied in this order). Epochs must grow from
// launch to launch on the same flags.
__device__ __forceinline__ void swz_flag_add(unsigned long long *f, uint32_t ep) {
  asm volatile("red.relaxed.gpu.global.max.u64 [%0], %1;" ::"l"(f),
               "l"((unsigned long long)ep << 32)
               : "memory");
  asm volatile("red.relaxed.gpu.global.add.u64 [%0], %1;" ::"l"(f), "l"(1ull) : "memory");
}
// waits until all nch tasks of the row block are done in this epoch (acquire; the caller then
// orders its TMA loads)
__device__ __forceinline__ void swz_flag_wait(const unsigned long long *f, uint32_t ep,
                                              uint32_t nch) {
  for (;;) {
    const unsigned long long v = ld_acquire_gpu_u64(f);
    if ((uint32_t)(v >> 32) == ep && (uint32_t)v >= nch)
      break;
    __nanosleep(64);
  }
}

// ---- epilogue
// fp32 -> BF16 of 64 values (alpha * value first, in fp32), round-to-nearest-even, packed in pairs.
__device__ __forceinline__ void pack64(const uint32_t (&v)[64], uint32_t (&p)[32], float alpha) {
  const uint64_t al = ((uint64_t)__float_as_uint(alpha) << 32) | (uint64_t)__float_as_uint(alpha);
#pragma unroll
  for (int i = 0; i < 32; i++) {
    float a = __uint_as_float(v[2 * i]), b = __uint_as_float(v[2 * i + 1]);
    { // the pair's alpha products with one mul.rn.f32x2 (each as __fmul_rn)
      uint64_t r;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(r)
          : "l"(((uint64_t)v[2 * i + 1] << 32) | (uint64_t)v[2 * i]), "l"(al));
      a = __uint_as_float((uint32_t)r);
      b = __uint_as_float((uint32_t)(r >> 32));
    }
    nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a, b));
    p[i] = *reinterpret_cast<uint32_t *>(&b2);
  }
}
// fp32 -> BF16 of 32 values (alpha * value first), into p[0 .. 15]
__device__ __forceinline__ void pack32(const uint32_t (&v)[32], uint32_t *p, float alpha) {
  const uint64_t al = ((uint64_t)__float_as_uint(alpha) << 32) | (uint64_t)__float_as_uint(alpha);
#pragma unroll
  for (int i = 0; i < 16; i++) {
    float a = __uint_as_float(v[2 * i]), b = __uint_as_float(v[2 * i + 1]);
    { // the pair's alpha products with one mul.rn.f32x2 (each as __fmul_rn)
      uint64_t r;
      asm("mul.rn.f32x2 %0, %1, %2;"
          : "=l"(r)
          : "l"(((uint64_t)v[2 * i + 1] << 32) | (uint64_t)v[2 * i]), "l"(al));
      a = __uint_as_float((uint32_t)r);
      b = __uint_as_float((uint32_t)(r >> 32));
    }
    nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(a, b));
    p[i] = *reinterpret_cast<uint32_t *>(&b2);
  }
}
// Output stores (TMA boxes and the direct 32-column stores of a wide half Y) use the normal L2
// policy: lines 5 and 6 of a wide unit's half Y are written in two halves by different warps (a box
// and a direct store), which then merge in the L2 instead of one half being written back on its
// own. One box of 8 rows (rows [8 b, +8) of the warp's 32, i.e. lanes 8 b .. 8 b + 7) x 64 BF16
// columns from p (this thread's packed row), stored at {col, m0w + 8 b} by TMA from the warp's own
// staging box; warp-local (lane 0 stores and waits)
__device__ __forceinline__ void store_box8(const uint32_t (&p)[32], int b, int lane, int m0w,
                                           int col, int M, int N, uint32_t stg_smem, char *stg_gen,
                                           const CUtensorMap *C_tmap, long long due) {
  // due (> 0): the SM clock at which the box may go out. The stores of a unit are spread over most
  // of the next unit's main loop: they share the SM's request path to the L2 (32 bytes per cycle of
  // store data) with the operand loads (one cycle per 128-byte line), and a burst of stores starves
  // the ring
  if (due > 0) {
    while (clock64() < due)
      __nanosleep(64);
  }
  if (lane == 0)
    bulk_wait_group_read<0>();
  __syncwarp();
  if ((lane >> 3) == b) {
#pragma unroll
    for (int c = 0; c < 8; c++)
      *reinterpret_cast<uint4 *>(stg_gen + stg_swizzled_offset(lane & 7, c)) =
          make_uint4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3]);
    fence_proxy_async_shared_cta();
  }
  __syncwarp();
  if (lane == 0) {
    if (m0w + 8 * b < M && col < N)
      tma_store_2d_hint(C_tmap, stg_smem, col, m0w + 8 * b, kL2EvictNormal);
    bulk_commit_group();
  }
}
// 32 BF16 columns of one output row from p[0 .. 15], straight from registers: 32-byte stores of 16
// columns each when C is 32-byte aligned, else 16-byte stores; columns at or beyond N are not
// written (N % 8 == 0).
__device__ __forceinline__ void store_row32(const uint32_t *p, char *rowp, int col, int N,
                                            bool al32) {
#pragma unroll
  for (int c = 0; c < 2; c++) {
    const int cc = col + 16 * c;
    char *a = rowp + 2 * (int64_t)cc;
    if (al32 && cc + 16 <= N) {
      asm volatile("st.global.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};" ::"l"(a),
                   "r"(p[8 * c]), "r"(p[8 * c + 1]), "r"(p[8 * c + 2]), "r"(p[8 * c + 3]),
                   "r"(p[8 * c + 4]), "r"(p[8 * c + 5]), "r"(p[8 * c + 6]), "r"(p[8 * c + 7])
                   : "memory");
    } else {
      if (cc + 8 <= N)
        *reinterpret_cast<uint4 *>(a) =
            make_uint4(p[8 * c], p[8 * c + 1], p[8 * c + 2], p[8 * c + 3]);
      if (cc + 16 <= N)
        *reinterpret_cast<uint4 *>(a + 16) =
            make_uint4(p[8 * c + 4], p[8 * c + 5], p[8 * c + 6], p[8 * c + 7]);
    }
  }
}

// ---- explicit per-die item lists (grouped launch)
// meta[kMetaItemLists] > 0: the planner listed the items of each die explicitly, as (m_cl << 16 |
// n_cl) words in the m_owner array from that offset; die 0's list at kMetaMOffset0, die 1's at
// kMetaMOffset1 (relative to it), lengths kMetaMCount0 / 1, kMetaNumNUnits = 1. Used to place each
// item on the die that holds its weight rows (every die computes its local N units for all M
// tiles). Without such lists the item comes from the plan's M-tile lists (decode_item). Either way
// the expert of the item's M tile travels in Item.su (the plans of this kernel have no tail pieces,
// so su is free).
__device__ __forceinline__ Item grouped_decode(int code, const Schedule &s, const int32_t *meta,
                                               const Nvfp4GroupedOperands &ops) {
  const int off = meta[kMetaItemLists];
  if (off > 0) {
    Item it;
    it.valid = code >= 0;
    it.kdir = 0;
    it.hc = 0;
    it.su = 0;
    it.m_cl = 0;
    it.n_cl = 0;
    const int cd = (code >> kItemDieShift) & 1;
    it.kset = cd;
    if (code >= 0) {
      const int t = code & ((1 << kItemDieShift) - 1);
      const int v = ops.m_owner[off + (cd ? s.moff1 : s.moff0) + t];
      it.m_cl = v >> 16;
      it.n_cl = v & 0xFFFF;
      it.su = ops.m_owner[it.m_cl]; // expert of the M tile (maps_of_item)
    }
    return it;
  }
  Item it = decode_item(code, s, meta);
  if (it.valid)
    it.su = ops.m_owner[it.m_cl];
  return it;
}

// =================================================================================================
// The kernel. Template: kFormat (Nvfp4Format). Arguments: ops (tensor maps and the in-launch scale
// swizzle, passed by value), M (256 x number of M tiles of the group), N, KT (k-tiles of K),
// sm_die, meta, ws, sms_die1. Grid (2, 1, clusters), kNvfp4Warps x 32 threads,
// smem_bytes<kFormat>() of dynamic shared memory. The launch may be a programmatic dependent of the
// preceding kernel on the stream: every read of data that kernel may write (ws, operands, scales)
// waits for it (griddepcontrol.wait) first.
// =================================================================================================
template <int kFormat>
__global__ __cluster_dims__(kCtaGroup, 1, 1)
    __launch_bounds__(kNvfp4Threads, 1) void nvfp4_grouped_gemm_kernel(
        const __grid_constant__ Nvfp4GroupedOperands ops, int M, int N, int KT,
        const int32_t *sm_die, const int32_t *meta, int32_t *ws, int sms_die1) {
  using F = Fmt<kFormat>;
  constexpr int kStages = kNumStages;
  // unit boundary skew: the last kSkewTail k-tiles of a unit run their X jobs before their Y jobs
  // (the epilogue drains half X meanwhile), the first kSkewHead k-tiles of the next unit run their
  // X jobs before their Y jobs (half Y drains)
  constexpr int kSkewHead = 2, kSkewTail = 2;
  // unit boundary of the issuer below: kUnitHead Y-first k-tiles, kUnitTail X-last k-tiles
  // (kUnitHead <= 2: two SF banks)
  constexpr int kUnitHead = 2, kUnitTail = 1;
  static_assert(kUnitHead >= 1 && kUnitHead <= 2 && kUnitTail >= 1 && kUnitHead < kStages,
                "unit boundary skew");
  static_assert(kSkewHead < kStages && kSkewTail < kStages, "skewed k-tiles hold their stages");
  using UnitGeo = Geo<kFormat>;
  constexpr int kNY = UnitGeo::kNY, kFormatUnitN = UnitGeo::kFormatUnitN, kBYB = UnitGeo::kBYB,
                kSData = UnitGeo::kSData;
  constexpr int kSfaBytes = sfa_bytes<kFormat>(), kSfbXBytes = sfb_bytes<kFormat>(),
                kSfbYBytes = sfy_bytes<kFormat>();
  constexpr int kStageSfBytes = st_sf_bytes<kFormat>();
  constexpr int kClaimAheadKTiles =
      14; // k-tiles before the end of an item at which the next claim starts
  constexpr int kClaimLead =
      2; // items by which the claims run ahead after the first kClaimLeadFrom claims
  constexpr int kClaimLeadFrom =
      8; // (the staggered first cancellation requests: blockIdx.z & 7 <= 7 claims)
  static_assert(kClaimLead >= 1 && kClaimLead + 2 < kMailboxEntries,
                "claim lead (mailbox ring: kMailboxEntries entries)");
  // Claim requests (signal-only, count 1): the producer's request for item i arrives on claim
  // barrier i % kClaimRing, and the claimer waits for it there with parity (i / kClaimRing) & 1.
  // While the claimer waits for request k - lead (before claim k), the producer can have made
  // requests up to k - 1 (items up to k - 1 are published), i.e. at most lead - 1 beyond the
  // awaited one, so no barrier of the ring can complete a second phase before its waiter looks:
  // kClaimRing > kClaimLead bounds the protocol (a single barrier aliases its parity once the
  // producer is two requests ahead).
  constexpr int kClaimRing = 4;
  static_assert(kClaimRing >= kClaimLead + 1 && (kClaimRing & (kClaimRing - 1)) == 0,
                "claim barrier ring");
  const int tid = threadIdx.x, warp_id = tid / kWarpSize, lane_id = tid % kWarpSize;
  const int cta_rank = cluster_ctarank();

  extern __shared__ __align__(1024) char smem_ptr[];
  const uint32_t smem_raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t smem = (smem_raw + 1023u) & ~1023u;
  char *smem_gen = smem_ptr + (smem - smem_raw);
  const uint32_t d_base = smem; // kStages data parts of kSData bytes
  const uint32_t sf_base =
      smem + (uint32_t)(kStages * kSData); // kStages scale parts of kStageSfBytes bytes
  const uint32_t stg_smem =
      sf_base + (uint32_t)(kStages * kStageSfBytes); // 8 staging boxes (1024-byte aligned)
  char *stg_gen = smem_gen + (stg_smem - smem);

#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ uint64_t mbars[2 * kStages + 4];
  __shared__ int tmem_addr[1];
  __shared__ __align__(8) uint64_t mailbox_s[kMailboxEntries];
  __shared__ uint64_t claim_mbar[kClaimRing];
  __shared__ uint64_t clc_mbar[1];
  __shared__ __align__(16) uint64_t clc_resp[2];
  __shared__ int epoch_s[1]; // swizzle epoch of this launch (see Nvfp4GroupedOperands)
  const int full_mbar = static_cast<int>(__cvta_generic_to_shared(mbars));
  const int empty_mbar = full_mbar + kStages * 8;
  const int accfull_mbar = empty_mbar + kStages * 8;
  const int accempty_mbar = accfull_mbar + 2 * 8;

  if (warp_id == 0 && elect_sync()) {
    for (int i = 0; i < kStages; i++) {
      mbarrier_init(full_mbar + i * 8, 2 * kCtaGroup);
      mbarrier_init(empty_mbar + i * 8, 1);
    }
    for (int i = 0; i < 2; i++) {
      mbarrier_init(accfull_mbar + i * 8, 1);
      mbarrier_init(accempty_mbar + i * 8, kNumEpilogueWarps * kCtaGroup);
    }
    for (int i = 0; i < kClaimRing; i++)
      mbarrier_init(static_cast<int>(__cvta_generic_to_shared(claim_mbar)) + i * 8, 1);
    mbarrier_init(static_cast<int>(__cvta_generic_to_shared(clc_mbar)), 1);
    fence_mbarrier_init_release_cluster();
    for (int i = 0; i < kMailboxEntries; i++)
      mailbox_s[i] = 0xFFFFFFFFull;
    // the tensor maps of every expert with rows (the segments of the in-launch swizzle list them),
    // so that the first TMA of each expert's items finds its descriptor
    for (int e = 0; e < ops.nseg / 2; e++) {
      if (ops.e[e].rows <= 0)
        continue;
      const Nvfp4Maps &me = ops.e[e];
      prefetch_tensormap(&me.A);
      prefetch_tensormap(&me.BX);
      prefetch_tensormap(&me.BY);
      prefetch_tensormap(&me.SFA);
      prefetch_tensormap(&me.SFX);
      prefetch_tensormap(&me.SFY);
      prefetch_tensormap(&me.C);
    }
  } else if (warp_id == 1) {
    tcgen05_alloc_cols(static_cast<int>(__cvta_generic_to_shared(tmem_addr)), kTmemCols);
    tcgen05_relinquish_alloc_permit();
  }

  const uint32_t sm = smid();
  const int cta_die = (sm < (uint32_t)kSmTableInts && sm_die[sm] == 1) ? 1 : 0;
  const bool asker = (cta_rank == 1) && (warp_id == 0) && (lane_id == 0);
  // the scheduler counts k-tiles of 64 "elements": pass 64 per k-tile
  Schedule s = make_schedule(meta, sms_die1, KT * 64, false);
  if (s.clc && (long long)gridDim.z < (long long)die_items(s.mc0, s.nc, s.ns0, s.split) +
                                          (long long)die_items(s.mc1, s.nc, s.ns1, s.split))
    s.clc = 0;
  const uint32_t mbox = static_cast<uint32_t>(__cvta_generic_to_shared(mailbox_s));
  const int creq = static_cast<int>(__cvta_generic_to_shared(claim_mbar));
  const uint64_t a_pol = meta[kMetaAEvictLast]
                             ? kL2EvictLast
                             : (meta[kMetaAEvictFirst] ? kL2EvictFirst : kL2EvictNormal);
  const uint64_t b_pol = meta[kMetaBEvictFirst]
                             ? kL2EvictFirst
                             : (meta[kMetaBEvictLast] ? kL2EvictLast : kL2EvictNormal);

  int code0 = 0;
  uint64_t mbox0 = 0;
  if (warp_id == 1) {
    if (lane_id == 0) {
      // The launch may overlap the previous kernel of the stream (PDL), which may be this kernel's
      // previous launch on the same workspace: its end-of-launch reset of ws must be visible before
      // ws is read. Both CTAs take the swizzle epoch of this launch from the launch counter here,
      // before the cluster rendezvous: the claimer of the cluster counts the cluster as done (which
      // lets the last claimer of the grid advance the counter) only after the rendezvous.
      asm volatile("griddepcontrol.wait;" ::: "memory");
      epoch_s[0] = (int)(*reinterpret_cast<volatile uint32_t *>(ws + kWsLaunches) + 1u);
      if (cta_rank == 1) {
        code0 = die_claim_code<true>(ws, s, cta_die);
        mbox0 = pack_item(grouped_decode(code0, s, meta, ops), 0);
      }
    }
    __syncwarp();
  }
  cluster_sync_all();
  const int taddr = tmem_addr[0];
  const int epoch = epoch_s[0];

  if (warp_id == 0) {
    // ============================================================================ TMA producer
    // (both CTAs) One stage per k-tile: A + SFA, then BX + SFBX and (unit with half Y) BY + SFBY,
    // all on the stage's full barrier (two arrivals per CTA, each with its own bytes). The launch
    // may overlap the previous kernel of the stream (PDL): wait for it before the first load.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int k = 0;
    uint32_t pos = 0;     // k-tiles loaded so far: stage pos % kStages, ring pass pos / kStages
    bool swz_all = false; // in-launch swizzle: all tasks seen done (no more waits)
    for (;;) {
      Item it = mailbox_item<MailboxAccess::kAtomic>(mbox, k, lane_id);
      if (!it.valid)
        break;
      it.kdir = 0; // every item walks its k-tiles in ascending order
      const Nvfp4Maps &mp = maps_of_item(ops, it);
      const int kc = item_kc(it, s);
      if (kc <= 0) {
        if (asker)
          mbarrier_arrive_local(creq + (k & (kClaimRing - 1)) * 8);
        k++;
        continue;
      }
      const int n0 = it.n_cl * kFormatUnitN;
      const bool has_y = UnitGeo::kWide ? (n0 + 128 < N) : (n0 + kTileNX < N);
      const int m0_cta = (it.m_cl - mp.m_base) * kTileM + cta_rank * kBlockM;
      const int claim_at = imax(kc - kClaimAheadKTiles, 0);
      {
        // in-launch swizzle: the scale row blocks this CTA loads (own SFA; rank 0 the two SFX
        // blocks, rank 1 the SFY block, both multicast) must be converted before the item's first
        // load
        if (!swz_all) {
          if (lane_id == 0 && ld_acquire_gpu(ws + kWsSwizzleDone0 + (epoch & 1)) >= ops.ntasks) {
            swz_all = true;
          } else if (lane_id == 0) {
            const int e = ops.m_owner[it.m_cl], sa = 2 * e + 1, sb = 2 * e;
            const uint32_t ep = (uint32_t)epoch, nch = (uint32_t)ops.nch;
            const int nra = ops.rbase[sa + 1] - ops.rbase[sa],
                      nrb = ops.rbase[sb + 1] - ops.rbase[sb];
            const int ra = m0_cta >> 7;
            if (ra < nra)
              swz_flag_wait(ops.flags + ops.rbase[sa] + ra, ep, nch);
            // the B scale blocks this CTA multicasts as well
            {
              if (cta_rank == 0) {
                const int rx = UnitGeo::kWide ? UnitGeo::kUnitBlocks * it.n_cl : n0 >> 7;
                if (rx < nrb)
                  swz_flag_wait(ops.flags + ops.rbase[sb] + rx, ep, nch);
                if (rx + 1 < nrb)
                  swz_flag_wait(ops.flags + ops.rbase[sb] + rx + 1, ep, nch);
              } else if (has_y) {
                const int ry =
                    UnitGeo::kWide ? UnitGeo::kUnitBlocks * it.n_cl + 2 : (n0 + kTileNX) >> 7;
#pragma unroll
                for (int b = 0; b < UnitGeo::kSfbYBlocks; b++)
                  if (ry + b < nrb)
                    swz_flag_wait(ops.flags + ops.rbase[sb] + ry + b, ep, nch);
              }
            }
          }
          if (lane_id == 0)
            asm volatile("fence.proxy.async.global;" ::
                             : "memory"); // generic writes before TMA (async proxy) reads
          swz_all = __shfl_sync(0xffffffffu, swz_all ? 1 : 0, 0) != 0;
        }
      }
      // B scale atoms: CTA 0 multicasts SFX, CTA 1 multicasts SFY into both CTAs (each lands twice
      // on the leader's barrier)
      const int bytes = kSlotBytes + kSfaBytes; // this CTA's A + SFA
      // B scale blocks of the unit (wide: unit layout, X blocks 4 u, 4 u + 1, Y blocks 4 u + 2, 4 u
      // + 3)
      const int bx_blk = UnitGeo::kWide ? UnitGeo::kUnitBlocks * it.n_cl : n0 >> 7,
                by_blk = UnitGeo::kWide ? UnitGeo::kUnitBlocks * it.n_cl + 2 : (n0 + kTileNX) >> 7;
      // the B side of the stage
      const int bytes_b = kSlotBytes + (cta_rank == 0 ? 2 * kSfbXBytes : 0) +
                          ((has_y || UnitGeo::kWide) ? kBYB : 0) +
                          (has_y && cta_rank == 1 ? 2 * kSfbYBytes : 0);
      const int y_rows_b = kNY / kCtaGroup;
      for (int j = 0; j < kc; j++) {
        if (asker && j == claim_at)
          mbarrier_arrive_local(creq + (k & (kClaimRing - 1)) * 8);
        __syncwarp();
        const int kp = item_kp(j, kc, it, s, meta);
        const uint32_t st = pos % kStages;
        mbarrier_wait(empty_mbar + (int)st * 8, (int)(((pos / kStages) & 1u) ^ 1u));
        if (elect_sync()) {
          const uint32_t fbar = (uint32_t)(full_mbar + (int)st * 8) & kPeerBitMask;
          const uint32_t dst = d_base + st * (uint32_t)kSData,
                         sst = sf_base + st * (uint32_t)kStageSfBytes;
          // the scale atoms first: the issuer copies them into TMEM before the stage's first MMA
          tma_3d_2sm(sst, &mp.SFA, 0, kp * F::kSfAtoms, m0_cta >> 7, fbar, a_pol);
          tma_2d_2sm(dst + kStageA, &mp.A, kp * kKTileBytes, m0_cta, fbar, a_pol);
          mbarrier_arrive_expect_tx_cluster((int)fbar, bytes);
          {
            // then the B side: the activation rows (half of the items read them from the other die:
            // longer latency) are always requested before the 224 weight rows, instead of in the
            // order in which two producer warps happen to wake
            if (cta_rank == 0)
              tma_3d_2sm_mc(sst + kSfaBytes, &mp.SFX, 0, kp * F::kSfAtoms, bx_blk, fbar,
                            (uint16_t)3, b_pol);
            if (has_y && cta_rank == 1)
              tma_3d_2sm_mc(sst + kSfaBytes + kSfbXBytes, &mp.SFY, 0, kp * F::kSfAtoms, by_blk,
                            fbar, (uint16_t)3, b_pol);
            if constexpr (UnitGeo::kWide) {
              tma_2d_2sm(dst + kStageBX, &mp.BX, kp * kKTileBytes, n0 + cta_rank * kWideCtaRows,
                         fbar, b_pol);
            } else {
              tma_2d_2sm(dst + kStageBX, &mp.BX, kp * kKTileBytes,
                         n0 + cta_rank * (kTileNX / kCtaGroup), fbar, b_pol);
              if (has_y)
                tma_2d_2sm(dst + kStageBY, &mp.BY, kp * kKTileBytes,
                           n0 + kTileNX + cta_rank * y_rows_b, fbar, b_pol);
            }
            mbarrier_arrive_expect_tx_cluster((int)fbar, bytes_b);
          }
        }
        __syncwarp();
        pos++;
      }
      k++;
    }
    for (int i = 0; i < kStages; i++) {
      mbarrier_wait(empty_mbar + (int)(pos % kStages) * 8, (int)(((pos / kStages) & 1u) ^ 1u));
      pos++;
    }
    __syncwarp();
  } else if (warp_id == kNumWarps) {
    // warp 10: no role
  } else if (warp_id == 1) {
    if (cta_rank == 0) {
      if constexpr (kFormat == kNvfp4K96) {
        // ================================================== MMA issuer (rank 0), NVFP4 with K = 96
        // MMAs (sm_103a) A unit's K range of a_at = 4 kc scale atoms (64 elements each) = 3 p + r
        // is covered by 2 p MMAs of K = 96 (MMA i at element 96 i, byte 48 i) and r MMAs of K = 64
        // at the end (atoms 3 p .. 3 p + r - 1). Eight K = 96 MMAs span three 128-byte k-tiles (a
        // period: bytes 0, 48, 96 | 16, 64, 112 | 32, 80 of its three stages); the MMAs at byte 96
        // / 112 cross into the next stage of the ring with the absolute leading-byte-offset
        // descriptor form (bit 52: LBO = the next stage's tile). A stage is released by the last
        // MMA that reads it (both halves). Scale factors: TMEM rings of scale atoms (atom = 4
        // scales per row = 4 columns for 128 rows, 8 for the 256 rows of half X), laid out below.
        // Atoms are copied just before the first MMA that reads them. Body = pairs (X i, Y i)
        // sharing A through the collector. The issuer is unrolled per period with compile-time
        // offsets; units shorter than 1024 elements (no head / tail separation) take the generic
        // loop. TMEM scale-atom rings behind the wide accumulators, 3 atoms each: SFA [448, 460),
        // SFB of half X [464, 488), of half Y [488, 512) (8 columns per B atom: two 128-row
        // blocks). A K = 96 MMA reads atoms (w, w + 1) from adjacent columns, w = 0 or 1 mod 3, so
        // a ring of 3 never splits them. A copy only overwrites atoms whose MMAs were issued before
        // it (tcgen05.cp after tcgen05.mma of the same thread executes in issue order, as CUTLASS's
        // sm103 mainloop relies on). Unit boundary: head = MMAs 0, 1 of half Y, then of half X (SFA
        // keeps atoms 0..2); tail = the last 2 MMAs of half Y, then of half X.
        constexpr uint32_t kSfRingA = 448, kSfRingX = 464, kSfRingY = 488;
        constexpr uint32_t kRingA = 3, kRingB = 3; // ring lengths in atoms
        static_assert(UnitGeo::kWide && UnitGeo::kNY == 192 && kSfRingA + 4 * kRingA <= kSfRingX &&
                          kSfRingX + 8 * kRingB <= kSfRingY && kSfRingY + 8 * kRingB <= 512 &&
                          kAccY + UnitGeo::kNY <= kSfRingA,
                      "TMEM columns of the wide unit");
        constexpr int kHead = 2, kTail = 2;
        int k = 0;
        uint32_t pos = 0, ux = 0, uy = 0, abase = 0;
        constexpr uint32_t kIDescX = idesc_n<kFormat, kTileNX>(), kIDescY = idesc_n<kFormat, kNY>();
        constexpr uint32_t kK96Bit = 1u << 31;
        const uint32_t tbase = (uint32_t)taddr;
        constexpr uint32_t kHiK =
            (uint32_t)(((desc_encode(1024) << 32) | (1ULL << 46) | (2ULL << 61)) >> 32);
        constexpr uint32_t kHi96 =
            (uint32_t)(((desc_encode(1024) << 32) | (1ULL << 46) | (1ULL << 52) | (2ULL << 61)) >>
                       32);
        constexpr uint32_t kHiSf = (uint32_t)(((desc_encode(128) << 32) | (1ULL << 46)) >> 32);
        constexpr uint32_t kDataStride = (uint32_t)(kSData >> 4),
                           kSfStride = (uint32_t)(kStageSfBytes >> 4);
        constexpr uint32_t kBXPacked = (uint32_t)(kStageBX >> 4) * 0x10001u,
                           kBYPacked = (uint32_t)(kStageBY >> 4) * 0x10001u;
        static_assert(kStageA == 0, "A at the start of a stage");
        auto mk = [](uint32_t hi, uint32_t lo) -> uint64_t {
          return ((uint64_t)hi << 32) | (uint64_t)lo;
        };
        const uint32_t dlo0 = (d_base & 0x3FFFFu) >> 4, slo0 = (sf_base & 0x3FFFFu) >> 4;
        const uint32_t cX = tbase + kSfRingX, cY = tbase + kSfRingY;
        using C0 = std::integral_constant<int, 0>;
        using C1 = std::integral_constant<int, 1>;
        using C2 = std::integral_constant<int, 2>;
        using HX = std::integral_constant<int, 0>;
        using HY = std::integral_constant<int, 1>;
        for (;;) {
          Item it = mailbox_item<MailboxAccess::kAtomic>(mbox, k, lane_id);
          if (!it.valid)
            break;
          const int kc = item_kc(it, s);
          if (kc <= 0) {
            k++;
            continue;
          }
          const int n0 = it.n_cl * kFormatUnitN;
          const bool has_y = UnitGeo::kWide ? (n0 + 128 < N) : (n0 + kTileNX < N);
          const int a_at = 4 * kc;
          // The last unit of N keeps N = 192 half-Y MMAs as well (N = 128 MMAs would need the Y
          // rows split 64 / 64 per CTA; the single-box layout splits 96 / 96): every half-Y scale
          // atom takes 8 TMEM columns (two 128-row blocks).
          {
            const uint32_t pos0 = pos;
            // SFA ring: atom t of the unit in slot (abase + t) mod 3 (abase = 0); sfa_cols[g]:
            // column of the unit's atom 3 g
            uint32_t sfa_cols[4];
#pragma unroll
            for (int g = 0; g < 4; g++)
              sfa_cols[g] = tbase + kSfRingA + 4u * ((abase + 3u * (uint32_t)g) % kRingA);
            const int nfull = a_at / 12, rem = a_at - 12 * nfull;
            auto wait_p = [&](uint32_t p) {
              mbarrier_wait(full_mbar + (int)(p % kStages) * 8, (int)((p / kStages) & 1u));
              tcgen05_fence_after_thread_sync();
            };
            auto release_p = [&](uint32_t p) {
              tcgen05_commit_multicast(empty_mbar + (int)(p % kStages) * 8);
            };
            if (has_y ? ((rem == 0 && nfull >= 2) || (rem > 0 && nfull >= 1)) : true) {
              // ---- unrolled periods
              // per period: packed A descriptor words (start | LBO << 16, 16-byte units) of its
              // stages, LBO = the stage itself (aa) or the next stage (ax), and the scale parts of
              // the stages
              struct PeriodDesc {
                uint32_t aa[3], ax[2], sf[3], p0;
              };
              auto make_period = [&](int period_index) -> PeriodDesc {
                PeriodDesc period;
                period.p0 = pos0 + 3u * (uint32_t)period_index;
                uint32_t d[3];
#pragma unroll
                for (int q = 0; q < 3; q++) {
                  d[q] = dlo0 + ((period.p0 + (uint32_t)q) % kStages) * kDataStride;
                  period.sf[q] = slo0 + ((period.p0 + (uint32_t)q) % kStages) * kSfStride;
                  period.aa[q] = d[q] * 0x10001u;
                }
                period.ax[0] = d[0] | (d[1] << 16);
                period.ax[1] = d[1] | (d[2] << 16);
                return period;
              };
              // scale atom kAtom of the period (compile time): SFA / SFB X / SFB Y copies
              auto cpa = [&](const PeriodDesc &period, auto t_t) {
                constexpr int kAtom = decltype(t_t)::value;
                tcgen05_cp_sf(sfa_cols[kAtom / 3] + 4u * (kAtom % 3),
                              mk(kHiSf, period.sf[kAtom >> 2] + (uint32_t)((kAtom & 3) * 32)));
              };
              auto cpx = [&](const PeriodDesc &period, auto t_t) {
                constexpr int kAtom = decltype(t_t)::value;
                const uint32_t lo =
                    period.sf[kAtom >> 2] + (uint32_t)((kSfaBytes >> 4) + (kAtom & 3) * 32);
                tcgen05_cp_sf(cX + 8u * (kAtom % kRingB), mk(kHiSf, lo));
                tcgen05_cp_sf(cX + 8u * (kAtom % kRingB) + 4u,
                              mk(kHiSf, lo + (uint32_t)((4 * kSfAtomBytes) >> 4)));
              };
              auto cpy = [&](const PeriodDesc &period, auto t_t) {
                constexpr int kAtom = decltype(t_t)::value;
                const uint32_t lo = period.sf[kAtom >> 2] +
                                    (uint32_t)(((kSfaBytes + kSfbXBytes) >> 4) + (kAtom & 3) * 32);
                tcgen05_cp_sf(cY + 8u * (kAtom % kRingB), mk(kHiSf, lo));
                tcgen05_cp_sf(cY + 8u * (kAtom % kRingB) + 4u,
                              mk(kHiSf, lo + (uint32_t)((4 * kSfAtomBytes) >> 4)));
              };
              // MMA Q = kMmaIndex of the period into half kHalf: Q < 8 = K = 96 MMA m = Q, Q >= 8 =
              // K = 64 MMA at period atom Q - 8
              auto mma = [&](const PeriodDesc &period, auto h_t, auto q_t, auto col_t, int acc) {
                constexpr int kHalf = decltype(h_t)::value, kMmaIndex = decltype(q_t)::value,
                              kCollector = decltype(col_t)::value;
                constexpr bool kIsK96 = kMmaIndex < 8;
                constexpr int kByteOffset = kIsK96 ? 48 * kMmaIndex : 32 * (kMmaIndex - 8);
                constexpr int kStageInPeriod = kByteOffset >> 7, kOffsetInStage = kByteOffset & 127;
                constexpr bool kStraddles = kIsK96 && kOffsetInStage > 80;
                constexpr int kAtom = kIsK96 ? (3 * kMmaIndex) >> 1 : kMmaIndex - 8;
                constexpr uint32_t kSfId = kIsK96 ? ((uint32_t)(kMmaIndex & 1) << 1) : 0u;
                constexpr uint32_t kBPacked = kHalf ? kBYPacked : kBXPacked;
                const uint32_t tm = tbase + (kHalf ? kAccY : kAccX);
                const uint32_t sfa = sfa_cols[kAtom / 3] + 4u * (kAtom % 3) + (kSfId << 30);
                const uint32_t sfb =
                    (kHalf ? cY + 8u * (kAtom % kRingB) : cX + 8u * (kAtom % kRingB)) +
                    (kSfId << 30);
                if constexpr (kIsK96) {
                  uint32_t alo;
                  if constexpr (kStraddles)
                    alo = period.ax[kStageInPeriod] + (uint32_t)(kOffsetInStage >> 4);
                  else
                    alo = period.aa[kStageInPeriod] + (uint32_t)(kOffsetInStage >> 4);
                  mma_block_scaled<BlockScaledKind::kMxf4nvf4Block16, kCollector>(
                      tm, mk(kHi96, alo), mk(kHi96, alo + kBPacked),
                      idesc_sfid((kHalf ? kIDescY : kIDescX) | kK96Bit, (int)kSfId, (int)kSfId),
                      sfa, sfb, acc);
                } else {
                  const uint32_t alo =
                      (period.aa[kStageInPeriod] & 0xFFFFu) + (uint32_t)(kOffsetInStage >> 4);
                  mma_block_scaled<BlockScaledKind::kMxf4nvf4Block16, kCollector>(
                      tm, mk(kHiK, alo), mk(kHiK, alo + (kBPacked & 0xFFFFu)),
                      kHalf ? kIDescY : kIDescX, sfa, sfb, acc);
                }
              };
              using I0 = std::integral_constant<int, 0>;
              using I1 = std::integral_constant<int, 1>;
              using I2 = std::integral_constant<int, 2>;
              using I3 = std::integral_constant<int, 3>;
              using I4 = std::integral_constant<int, 4>;
              using I5 = std::integral_constant<int, 5>;
              using I6 = std::integral_constant<int, 6>;
              using I7 = std::integral_constant<int, 7>;
              using I8 = std::integral_constant<int, 8>;
              using I9 = std::integral_constant<int, 9>;
              using I10 = std::integral_constant<int, 10>;
              using I11 = std::integral_constant<int, 11>; // also the K = 64 MMA at period atom 3
              using I14 = std::integral_constant<int, 14>;
              using I15 = std::integral_constant<int, 15>; // K = 64 MMAs at period atoms 6, 7
              // scale atom t_t of the period into all three rings (SFA, SFB X, SFB Y)
              auto cp3 = [&](const PeriodDesc &period, auto t_t) {
                cpa(period, t_t);
                cpx(period, t_t);
                cpy(period, t_t);
              };
              // pair Q with the atoms it reads first: SFA and half-X copies, the X MMA (fills the A
              // collector), then the half-Y copies and the Y MMA (last use) -- the X MMA of a stage
              // waits behind 3 or 6 copies instead of 5 or 10
              auto cpair1 = [&](const PeriodDesc &period, auto a_t, auto q_t) {
                cpa(period, a_t);
                cpx(period, a_t);
                mma(period, HX{}, q_t, C1{}, 1);
                cpy(period, a_t);
                mma(period, HY{}, q_t, C2{}, 1);
              };
              auto cpair2 = [&](const PeriodDesc &period, auto a_t, auto b_t, auto q_t) {
                cpa(period, a_t);
                cpx(period, a_t);
                cpa(period, b_t);
                cpx(period, b_t);
                mma(period, HX{}, q_t, C1{}, 1);
                cpy(period, a_t);
                cpy(period, b_t);
                mma(period, HY{}, q_t, C2{}, 1);
              };
              // full body period: pairs m = 0..7
              auto body = [&](int period_index) {
                const PeriodDesc period = make_period(period_index);
                wait_p(period.p0);
                if (elect_sync()) {
                  cpair2(period, I0{}, I1{}, I0{});
                  cpair1(period, I2{}, I1{});
                }
                __syncwarp();
                wait_p(period.p0 + 1u);
                if (elect_sync()) {
                  cpair2(period, I3{}, I4{}, I2{});
                  release_p(period.p0);
                  cpair1(period, I5{}, I3{});
                  cpair2(period, I6{}, I7{}, I4{});
                }
                __syncwarp();
                wait_p(period.p0 + 2u);
                if (elect_sync()) {
                  cpair1(period, I8{}, I5{});
                  release_p(period.p0 + 1u);
                  cpair2(period, I9{}, I10{}, I6{});
                  cpair1(period, I11{}, I7{});
                  release_p(period.p0 + 2u);
                }
                __syncwarp();
              };
              if (!has_y) {
                // ---- X-only unit
                mbarrier_wait(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
                tcgen05_fence_after_thread_sync();
                for (int period_index = 0; period_index < nfull; period_index++) {
                  const PeriodDesc period = make_period(period_index);
                  const int a0 = period_index > 0 ? 1 : 0;
                  wait_p(period.p0);
                  if (elect_sync()) {
                    cpa(period, I0{});
                    cpx(period, I0{});
                    cpa(period, I1{});
                    cpx(period, I1{});
                    mma(period, HX{}, I0{}, C0{}, a0);
                    cpa(period, I2{});
                    cpx(period, I2{});
                    mma(period, HX{}, I1{}, C0{}, 1);
                  }
                  __syncwarp();
                  wait_p(period.p0 + 1u);
                  if (elect_sync()) {
                    cpa(period, I3{});
                    cpx(period, I3{});
                    cpa(period, I4{});
                    cpx(period, I4{});
                    mma(period, HX{}, I2{}, C0{}, 1);
                    release_p(period.p0);
                    cpa(period, I5{});
                    cpx(period, I5{});
                    mma(period, HX{}, I3{}, C0{}, 1);
                    cpa(period, I6{});
                    cpx(period, I6{});
                    cpa(period, I7{});
                    cpx(period, I7{});
                    mma(period, HX{}, I4{}, C0{}, 1);
                  }
                  __syncwarp();
                  wait_p(period.p0 + 2u);
                  if (elect_sync()) {
                    cpa(period, I8{});
                    cpx(period, I8{});
                    mma(period, HX{}, I5{}, C0{}, 1);
                    release_p(period.p0 + 1u);
                    cpa(period, I9{});
                    cpx(period, I9{});
                    cpa(period, I10{});
                    cpx(period, I10{});
                    mma(period, HX{}, I6{}, C0{}, 1);
                    cpa(period, I11{});
                    cpx(period, I11{});
                    mma(period, HX{}, I7{}, C0{}, 1);
                    release_p(period.p0 + 2u);
                  }
                  __syncwarp();
                }
                if (rem > 0) {
                  const PeriodDesc period = make_period(nfull);
                  const int a0 = nfull > 0 ? 1 : 0;
                  wait_p(period.p0);
                  if (elect_sync()) {
                    cpa(period, I0{});
                    cpx(period, I0{});
                    cpa(period, I1{});
                    cpx(period, I1{});
                    mma(period, HX{}, I0{}, C0{}, a0);
                    cpa(period, I2{});
                    cpx(period, I2{});
                    mma(period, HX{}, I1{}, C0{}, 1);
                  }
                  __syncwarp();
                  if (rem == 4) {
                    if (elect_sync()) {
                      cpa(period, I3{});
                      cpx(period, I3{});
                      mma(period, HX{}, I11{}, C0{}, 1);
                      release_p(period.p0);
                    }
                    __syncwarp();
                  } else {
                    wait_p(period.p0 + 1u);
                    if (elect_sync()) {
                      cpa(period, I3{});
                      cpx(period, I3{});
                      cpa(period, I4{});
                      cpx(period, I4{});
                      mma(period, HX{}, I2{}, C0{}, 1);
                      release_p(period.p0);
                      cpa(period, I5{});
                      cpx(period, I5{});
                      mma(period, HX{}, I3{}, C0{}, 1);
                      cpa(period, I6{});
                      cpx(period, I6{});
                      mma(period, HX{}, I14{}, C0{}, 1);
                      cpa(period, I7{});
                      cpx(period, I7{});
                      mma(period, HX{}, I15{}, C0{}, 1);
                      release_p(period.p0 + 1u);
                    }
                    __syncwarp();
                  }
                }
                if (elect_sync()) {
                  tcgen05_commit_multicast(accfull_mbar + 0 * 8);
                }
                __syncwarp();
              } else {
                // ---- head period: Y 0, 1, X 0, 1, pairs 2..7
                mbarrier_wait(accempty_mbar + 1 * 8, (int)((uy & 1u) ^ 1u));
                tcgen05_fence_after_thread_sync();
                {
                  const PeriodDesc period = make_period(0);
                  wait_p(period.p0);
                  if (elect_sync()) {
                    cpa(period, I0{});
                    cpy(period, I0{});
                    cpa(period, I1{});
                    cpy(period, I1{});
                    mma(period, HY{}, I0{}, C0{}, 0);
                    cpa(period, I2{});
                    cpy(period, I2{});
                    mma(period, HY{}, I1{}, C0{}, 1);
                    // half-X atoms before the wait for the drained X accumulator (their ring slots
                    // were last read by MMAs issued before), so that the X MMAs issue as soon as
                    // the epilogue has released it
                    cpx(period, I0{});
                    cpx(period, I1{});
                    cpx(period, I2{});
                  }
                  __syncwarp();
                  mbarrier_wait(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
                  tcgen05_fence_after_thread_sync();
                  if (elect_sync()) {
                    mma(period, HX{}, I0{}, C0{}, 0);
                    mma(period, HX{}, I1{}, C0{}, 1);
                  }
                  __syncwarp();
                  wait_p(period.p0 + 1u);
                  if (elect_sync()) {
                    cpair2(period, I3{}, I4{}, I2{});
                    release_p(period.p0);
                    cpair1(period, I5{}, I3{});
                    cpair2(period, I6{}, I7{}, I4{});
                  }
                  __syncwarp();
                  wait_p(period.p0 + 2u);
                  if (elect_sync()) {
                    cpair1(period, I8{}, I5{});
                    release_p(period.p0 + 1u);
                    cpair2(period, I9{}, I10{}, I6{});
                    cpair1(period, I11{}, I7{});
                    release_p(period.p0 + 2u);
                  }
                  __syncwarp();
                }
                const int nbody_end = rem == 0 ? nfull - 1 : nfull;
                for (int period_index = 1; period_index < nbody_end; period_index++)
                  body(period_index);
                if (rem == 0) {
                  // ---- last full period: pairs 0..5, tail Y 6, 7, X 6, 7
                  const PeriodDesc period = make_period(nfull - 1);
                  wait_p(period.p0);
                  if (elect_sync()) {
                    cpair2(period, I0{}, I1{}, I0{});
                    cpair1(period, I2{}, I1{});
                  }
                  __syncwarp();
                  wait_p(period.p0 + 1u);
                  if (elect_sync()) {
                    cpair2(period, I3{}, I4{}, I2{});
                    release_p(period.p0);
                    cpair1(period, I5{}, I3{});
                    cpair2(period, I6{}, I7{}, I4{});
                  }
                  __syncwarp();
                  wait_p(period.p0 + 2u);
                  if (elect_sync()) {
                    cpair1(period, I8{}, I5{});
                    release_p(period.p0 + 1u);
                    cpa(period, I9{});
                    cpy(period, I9{});
                    cpa(period, I10{});
                    cpy(period, I10{});
                    mma(period, HY{}, I6{}, C0{}, 1);
                    cpa(period, I11{});
                    cpy(period, I11{});
                    mma(period, HY{}, I7{}, C0{}, 1);
                    tcgen05_commit_multicast(accfull_mbar + 1 * 8);
                    cpx(period, I9{});
                    cpx(period, I10{});
                    mma(period, HX{}, I6{}, C0{}, 1);
                    cpx(period, I11{});
                    mma(period, HX{}, I7{}, C0{}, 1);
                    release_p(period.p0 + 2u);
                  }
                  __syncwarp();
                } else if (rem == 4) {
                  // ---- one-stage period: K96 m 0, 1 + K64 at atom 3, all tail
                  const PeriodDesc period = make_period(nfull);
                  wait_p(period.p0);
                  if (elect_sync()) {
                    cpair2(period, I0{}, I1{}, I0{});
                    cpair1(period, I2{}, I1{});
                    cp3(period, I3{});
                    mma(period, HY{}, I11{}, C0{}, 1);
                    tcgen05_commit_multicast(accfull_mbar + 1 * 8);
                    mma(period, HX{}, I11{}, C0{}, 1);
                    release_p(period.p0);
                  }
                  __syncwarp();
                } else {
                  // ---- two-stage period: K96 m 0..3 + K64 at atoms 6, 7
                  const PeriodDesc period = make_period(nfull);
                  wait_p(period.p0);
                  if (elect_sync()) {
                    cpair2(period, I0{}, I1{}, I0{});
                    cpair1(period, I2{}, I1{});
                  }
                  __syncwarp();
                  wait_p(period.p0 + 1u);
                  if (elect_sync()) {
                    cpair2(period, I3{}, I4{}, I2{});
                    release_p(period.p0);
                    cpair1(period, I5{}, I3{});
                    cpair1(period, I6{}, I14{});
                    cp3(period, I7{});
                    mma(period, HY{}, I15{}, C0{}, 1);
                    tcgen05_commit_multicast(accfull_mbar + 1 * 8);
                    mma(period, HX{}, I15{}, C0{}, 1);
                    release_p(period.p0 + 1u);
                  }
                  __syncwarp();
                }
                if (elect_sync()) {
                  tcgen05_commit_multicast(accfull_mbar + 0 * 8);
                }
                __syncwarp();
              }
            } else if (lane_id == 0) {
              // ---- generic loop (short units, half Y present; one lane)
              const int p3 = a_at / 3, n96 = 2 * p3, nm = n96 + (a_at - 3 * p3);
              uint32_t waited = 0;                          // stages of this unit known to be full
              int copied_a = 0, copied_x = 0, copied_y = 0; // atoms copied into each ring
              auto need_stage = [&](uint32_t hi) {
                if (waited > hi)
                  return;
                do {
                  mbarrier_wait(full_mbar + (int)((pos0 + waited) % kStages) * 8,
                                (int)(((pos0 + waited) / kStages) & 1u));
                  waited++;
                } while (waited <= hi);
                tcgen05_fence_after_thread_sync();
              };
              auto sf_lo = [&](int a) -> uint32_t {
                return slo0 + ((pos0 + (uint32_t)(a >> 2)) % kStages) * kSfStride +
                       (uint32_t)((a & 3) * (kSfAtomBytes >> 4));
              };
              auto col_a = [&](int a) -> uint32_t {
                return tbase + kSfRingA + 4u * ((abase + (uint32_t)a) % kRingA);
              };
              auto end_of = [&](int i) -> int {
                return i < n96 ? 48 * i + 48 : 32 * (3 * p3 + (i - n96)) + 32;
              };
              auto prep = [&](int i, bool x, bool y) {
                const int e = end_of(i), whi = (e - 1) >> 5;
                need_stage((uint32_t)((e - 1) >> 7));
                for (; copied_a <= whi; copied_a++)
                  tcgen05_cp_sf(col_a(copied_a), mk(kHiSf, sf_lo(copied_a)));
                if (x) {
                  for (; copied_x <= whi; copied_x++) {
                    const uint32_t col = cX + 8u * (uint32_t)(copied_x % kRingB),
                                   lo = sf_lo(copied_x) + (uint32_t)(kSfaBytes >> 4);
                    tcgen05_cp_sf(col, mk(kHiSf, lo));
                    tcgen05_cp_sf(col + 4u, mk(kHiSf, lo + (uint32_t)((4 * kSfAtomBytes) >> 4)));
                  }
                }
                if (y) {
                  for (; copied_y <= whi; copied_y++) {
                    const uint32_t col = cY + 8u * (uint32_t)(copied_y % kRingB),
                                   lo = sf_lo(copied_y) + (uint32_t)((kSfaBytes + kSfbXBytes) >> 4);
                    tcgen05_cp_sf(col, mk(kHiSf, lo));
                    tcgen05_cp_sf(col + 4u, mk(kHiSf, lo + (uint32_t)((4 * kSfAtomBytes) >> 4)));
                  }
                }
              };
              auto mma_i = [&](int h, int i, int acc, auto col_tag) -> int {
                constexpr int kCollector = decltype(col_tag)::value;
                int b, w, e;
                uint32_t id;
                const bool k96 = i < n96;
                if (k96) {
                  b = 48 * i;
                  w = (3 * i) >> 1;
                  id = (uint32_t)(i & 1) << 1;
                  e = b + 48;
                } else {
                  w = 3 * p3 + (i - n96);
                  b = 32 * w;
                  id = 0;
                  e = b + 32;
                }
                const int j = b >> 7, off = b & 127;
                const uint32_t dlo = dlo0 + ((pos0 + (uint32_t)j) % kStages) * kDataStride;
                const uint32_t boff = (uint32_t)((h ? kStageBY : kStageBX) >> 4);
                const uint32_t alo = dlo, blo = dlo + boff;
                const uint32_t tm = tbase + (h ? kAccY : kAccX);
                const uint32_t sfa = col_a(w) | (id << 30);
                const uint32_t sfb =
                    (h ? (cY + 8u * (uint32_t)(w % kRingB)) : (cX + 8u * (uint32_t)(w % kRingB))) |
                    (id << 30);
                const uint32_t id64 = h ? kIDescY : kIDescX;
                const uint32_t o16 = (uint32_t)(off >> 4);
                if (k96) {
                  uint32_t al = alo, bl = blo;
                  if (off > 80) {
                    const uint32_t dn = dlo0 + ((pos0 + (uint32_t)j + 1u) % kStages) * kDataStride;
                    al = dn;
                    bl = dn + boff;
                  }
                  mma_block_scaled<BlockScaledKind::kMxf4nvf4Block16, kCollector>(
                      tm, mk(kHi96, (alo + o16) | (al << 16)), mk(kHi96, (blo + o16) | (bl << 16)),
                      idesc_sfid(id64 | kK96Bit, (int)id, (int)id), sfa, sfb, acc);
                } else {
                  mma_block_scaled<BlockScaledKind::kMxf4nvf4Block16, kCollector>(
                      tm, mk(kHiK, alo + o16), mk(kHiK, blo + o16), id64, sfa, sfb, acc);
                }
                return (e >> 7) > j ? j : -1;
              };
              auto release = [&](int j) {
                if (j >= 0)
                  release_p(pos0 + (uint32_t)j);
              };
              const int head_count = imin(kHead, nm), tail_count = imin(kTail, nm - head_count);
              mbarrier_wait(accempty_mbar + 1 * 8, (int)((uy & 1u) ^ 1u));
              tcgen05_fence_after_thread_sync();
              for (int i = 0; i < head_count; i++) {
                prep(i, false, true);
                mma_i(1, i, i > 0, C0{});
              }
              if (head_count == nm)
                tcgen05_commit_multicast(accfull_mbar + 1 * 8);
              mbarrier_wait(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
              tcgen05_fence_after_thread_sync();
              for (int i = 0; i < head_count; i++) {
                prep(i, true, false);
                release(mma_i(0, i, i > 0, C0{}));
              }
              for (int i = head_count; i < nm - tail_count; i++) {
                prep(i, true, true);
                mma_i(0, i, 1, C1{});
                release(mma_i(1, i, 1, C2{}));
              }
              for (int i = nm - tail_count; i < nm; i++) {
                prep(i, false, true);
                mma_i(1, i, 1, C0{});
              }
              if (head_count < nm)
                tcgen05_commit_multicast(accfull_mbar + 1 * 8);
              for (int i = nm - tail_count; i < nm; i++) {
                prep(i, true, false);
                release(mma_i(0, i, 1, C0{}));
              }
              tcgen05_commit_multicast(accfull_mbar + 0 * 8);
            }
          }
          __syncwarp();
          pos += (uint32_t)kc;
          abase = (abase + 3u * (uint32_t)((a_at + 2) / 3)) %
                  kRingA; // SFA ring position of the next unit (stays 0 with kRingA = 3)
          ux++;
          if (has_y)
            uy++;
          k++;
        }
      } else {
        // ========================================================================== MMA issuer
        // (rank 0)
        int k = 0;
        uint32_t pos = 0, ux = 0, uy = 0;
        constexpr uint32_t kIDescX = idesc_n<kFormat, kTileNX>(), kIDescY = idesc_n<kFormat, kNY>();
        constexpr uint64_t kKStep = (uint64_t)(32 >> 4); // 32 bytes of K per MMA (both formats)
        const uint64_t ddesc0 = make_desc_k((int)d_base);
        const uint32_t tbase = (uint32_t)taddr;
        uint32_t sfb =
            tbase +
            kSfBank0;      // scale-factor bank of the current job (set_bank: parity of the k-tile)
        uint32_t kseq = 0; // k-tiles of the earlier units of this CTA
        auto desc_of = [&](uint32_t st, int off) -> uint64_t {
          return ddesc0 + (uint64_t)((st * (uint32_t)kSData + (uint32_t)off) >> 4);
        };
        // scale factors of a job into TMEM bank sfb, from the scale part of stage st
        auto copy_sfa = [&](uint32_t st) {
          const uint32_t a = sf_base + st * (uint32_t)kStageSfBytes;
#pragma unroll
          for (int t = 0; t < F::kSfAtoms; t++)
            tcgen05_cp_sf(sfb + kSfaCol + 4 * t, make_desc_sf(a + t * kSfAtomBytes));
        };
        // SFB of half X: box {128, kSfAtoms, 2} lands as [2][kSfAtoms] atoms; TMEM: k-atom t, N
        // block b at column kSfbXCol + t * 8 + 4 b. Half Y: [1][kSfAtoms] atoms at kSfbYCol + 4 t.
        auto copy_sfx = [&](uint32_t st) {
          const uint32_t a = sf_base + st * (uint32_t)kStageSfBytes + kSfaBytes;
#pragma unroll
          for (int b = 0; b < 2; b++) {
#pragma unroll
            for (int t = 0; t < F::kSfAtoms; t++)
              tcgen05_cp_sf(sfb + kSfbXCol + 4 * (t * 2 + b),
                            make_desc_sf(a + (b * F::kSfAtoms + t) * kSfAtomBytes));
          }
        };
        auto copy_sfy = [&](uint32_t st) {
          const uint32_t a = sf_base + st * (uint32_t)kStageSfBytes + kSfaBytes + kSfbXBytes;
#pragma unroll
          for (int t = 0; t < F::kSfAtoms; t++)
            tcgen05_cp_sf(sfb + kSfbYCol + 4 * t, make_desc_sf(a + t * kSfAtomBytes));
        };
        // TMEM scale addresses and instruction descriptor of MMA k2 of a k-tile into half h
        auto sf_addr_a = [&](int k2) -> uint32_t { return sfb + kSfaCol + 4 * k2; };
        auto sf_addr_b = [&](int k2, int h) -> uint32_t {
          const uint32_t col = h ? kSfbYCol : kSfbXCol;
          return sfb + col + 4 * (h ? 1 : 2) * k2;
        };
        auto idesc_of = [&](int k2, int h) -> uint32_t {
          (void)k2;
          return h ? kIDescY : kIDescX;
        };
        // MMA step q (0..3) of the k-tile in stage st into half h; kCollector: collector hint
        auto mma_step = [&](uint32_t st, int h, int q, int acc, auto col_tag) {
          constexpr int kCollector = decltype(col_tag)::value;
          const uint32_t tm = tbase + (h ? kAccY : kAccX);
          const uint64_t ad = desc_of(st, kStageA), bd = desc_of(st, h ? kStageBY : kStageBX);
          mma_block_scaled<BlockScaledKind::kMxf4nvf4Block16, kCollector>(
              tm, ad + (uint64_t)q * kKStep, bd + (uint64_t)q * kKStep, idesc_of(q, h),
              sf_addr_a(q), sf_addr_b(q, h), acc);
        };
        constexpr int kNumSteps = 4;
        using C0 = std::integral_constant<int, 0>;
        using C1 = std::integral_constant<int, 1>;
        using C2 = std::integral_constant<int, 2>;
        // the MMAs of one k-tile into one half (first: the unit's first k-tile, overwrite the
        // accumulator)
        auto mmas_half = [&](uint32_t st, int h, bool first) {
#pragma unroll
          for (int q = 0; q < kNumSteps; q++)
            mma_step(st, h, q, (first && q == 0) ? 0 : 1, C0{});
        };
        // X and Y of one k-tile, A shared through the collector (X fills, Y last use)
        auto mmas_pair = [&](uint32_t st) {
#pragma unroll
          for (int q = 0; q < kNumSteps; q++) {
            mma_step(st, 0, q, 1, C1{});
            mma_step(st, 1, q, 1, C2{});
          }
        };
        auto wait_full = [&](uint32_t p) {
          mbarrier_wait(full_mbar + (int)(p % kStages) * 8, (int)((p / kStages) & 1u));
          tcgen05_fence_after_thread_sync();
        };
        for (;;) {
          Item it = mailbox_item<MailboxAccess::kAtomic>(mbox, k, lane_id);
          if (!it.valid)
            break;
          const int kc = item_kc(it, s);
          if (kc <= 0) {
            k++;
            continue;
          }
          const int n0 = it.n_cl * kFormatUnitN;
          const bool has_y = UnitGeo::kWide ? (n0 + 128 < N) : (n0 + kTileNX < N);
          // SF bank of k-tile j of this unit: the parity of its sequence number (all SF of a k-tile
          // are copied at its first job)
          auto set_bank = [&](int j) {
            sfb = tbase + kSfBank0 + (((kseq + (uint32_t)j) & 1u) ? (uint32_t)kSfBankCols : 0u);
          };
          // first job of a k-tile on one half h (elected lane): copies (A, and X / Y atoms) + the 4
          // MMA steps of h
          auto first_half = [&](uint32_t st, int h, bool first, bool x, bool y) {
            copy_sfa(st);
            if (x)
              copy_sfx(st);
            if (y)
              copy_sfy(st);
            mmas_half(st, h, first);
          };
          // first (and only) job of a body k-tile: both halves, A shared through the collector (X
          // fills, Y last use)
          auto first_pair = [&](uint32_t st) {
            copy_sfa(st);
            copy_sfx(st);
            copy_sfy(st);
            mmas_pair(st);
          };
          if (!has_y) {
            mbarrier_wait(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
            tcgen05_fence_after_thread_sync();
            for (int j = 0; j < kc; j++) {
              wait_full(pos);
              set_bank(j);
              if (elect_sync()) {
                const uint32_t st = pos % kStages;
                first_half(st, 0, j == 0, true, false);
                tcgen05_commit_multicast(empty_mbar + (int)st * 8);
                if (j == kc - 1)
                  tcgen05_commit_multicast(accfull_mbar + 0 * 8);
              }
              __syncwarp();
              pos++;
            }
          } else {
            // head: Y jobs of k-tiles [0, head_count) while half X of the previous unit drains,
            // then their X jobs; body: pairs; tail: Y jobs of the last tail_count k-tiles, then
            // their X jobs (half Y drains meanwhile). A stage is released by its X job.
            const int head_count = imin(kUnitHead, kc),
                      tail_count = imin(kUnitTail, kc - head_count);
            mbarrier_wait(accempty_mbar + 1 * 8, (int)((uy & 1u) ^ 1u));
            tcgen05_fence_after_thread_sync();
            for (int j = 0; j < head_count; j++) {
              wait_full(pos + j);
              set_bank(j);
              if (elect_sync()) {
                const uint32_t st = (pos + j) % kStages;
                first_half(st, 1, j == 0, true, true);
                if (j == kc - 1)
                  tcgen05_commit_multicast(accfull_mbar + 1 * 8);
              }
              __syncwarp();
            }
            mbarrier_wait(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
            tcgen05_fence_after_thread_sync();
            for (int j = 0; j < head_count; j++) {
              set_bank(j);
              if (elect_sync()) {
                const uint32_t st = (pos + j) % kStages;
                mmas_half(st, 0, j == 0);
                tcgen05_commit_multicast(empty_mbar + (int)st * 8);
                if (j == kc - 1)
                  tcgen05_commit_multicast(accfull_mbar + 0 * 8);
              }
              __syncwarp();
            }
            pos += (uint32_t)head_count;
            for (int j = head_count; j < kc - tail_count; j++) {
              wait_full(pos);
              set_bank(j);
              if (elect_sync()) {
                const uint32_t st = pos % kStages;
                first_pair(st);
                tcgen05_commit_multicast(empty_mbar + (int)st * 8);
              }
              __syncwarp();
              pos++;
            }
            for (int jj = 0; jj < tail_count; jj++) {
              const int j = kc - tail_count + jj;
              wait_full(pos + jj);
              set_bank(j);
              if (elect_sync()) {
                const uint32_t st = (pos + jj) % kStages;
                first_half(st, 1, false, true, true);
                if (j == kc - 1)
                  tcgen05_commit_multicast(accfull_mbar + 1 * 8);
              }
              __syncwarp();
            }
            for (int jj = 0; jj < tail_count; jj++) {
              const int j = kc - tail_count + jj;
              set_bank(j);
              if (elect_sync()) {
                const uint32_t st = (pos + jj) % kStages;
                mmas_half(st, 0, false);
                tcgen05_commit_multicast(empty_mbar + (int)st * 8);
                if (j == kc - 1)
                  tcgen05_commit_multicast(accfull_mbar + 0 * 8);
              }
              __syncwarp();
            }
            pos += (uint32_t)tail_count;
          }
          kseq += (uint32_t)kc;
          ux++;
          if (has_y)
            uy++;
          k++;
        }
      }
    } else {
      // =============================================================================== claimer
      // (rank 1)
      int k = 0;
      uint32_t clc_phase = 0;
      bool clc_failed =
          false; // a try_cancel of this CTA has failed: no further try_cancel (PTX ISA)
      const int clc_mbar_a = static_cast<int>(__cvta_generic_to_shared(clc_mbar));
      const int clc_resp_a = static_cast<int>(__cvta_generic_to_shared(clc_resp));
      // one cancellation request: true = a cluster of the grid that had not started was cancelled
      // (and counted as done); a refusal (no cluster left, or a higher-priority grid waits for SMs)
      // is recorded and ends the requests of this CTA
      auto clc_request = [&]() -> bool {
        fence_proxy_async_shared_cta();
        mbarrier_arrive_expect_tx_local(clc_mbar_a, 16);
        clc_try_cancel(clc_resp_a, clc_mbar_a);
        mbarrier_wait(clc_mbar_a, (int)clc_phase);
        clc_phase ^= 1u;
        const bool ok = clc_is_canceled(clc_resp_a) != 0;
        if (ok)
          atomicAdd(ws + kWsDone, 1);
        else
          clc_failed = true;
        return ok;
      };
      // Staggered first request: claims 1 .. clc_defer (cluster index mod 8) take their items
      // without a cancellation request. A higher-priority grid that becomes ready together with the
      // launch (the step's DeepEP kernels) is refused to all clusters that ask while it waits for
      // SMs, so with every cluster asking at its first claim the whole first wave yields after one
      // unit and is relaunched; staggered, about one eighth asks first, yields the SMs, and the
      // others find the grid placed when they ask. The skipped requests are made up right after the
      // first one succeeds.
      const int clc_defer = (int)(blockIdx.z & 7u);
      // Claims run ahead of the items in progress: claim k starts after the producer's request
      // during item k - lead (kClaimAheadKTiles k-tiles before that item's end), lead = 1 for the
      // first kClaimLeadFrom claims (the staggered cancellation requests above keep their timing: a
      // cluster yields after the same item as with lead 1) and kClaimLead after them, so that a
      // claim (cancellation request, list atomics, decode) has more than a whole item to complete
      // before its item's first load.
      auto claim_k = [&](int kk) -> int { // lane 0: claim kk >= 1, published; returns its code
        int code;
        bool go = true;
        if (s.clc && kk > clc_defer)
          go = !clc_failed && clc_request();
        if (go) {
          code = die_claim_code<true>(ws, s, cta_die);
          die_publish<MailboxAccess::kAtomic>(pack_item(grouped_decode(code, s, meta, ops), kk), kk,
                                              mbox, 0u);
        } else {
          code = -1;
          die_publish<MailboxAccess::kAtomic>(pack_item(decode_item(-1, s, meta), kk), kk, mbox,
                                              0u);
        }
        // after the published claim: the requests of the deferred claims (a refusal here yields at
        // the next claim)
        if (s.clc && go && code >= 0 && kk == clc_defer + 1)
          for (int r = 0; r < clc_defer && !clc_failed; r++)
            clc_request();
        return code;
      };
      uint32_t req = 0; // producer requests consumed
      for (;;) {
        if (k > 0) {
          const int need =
              k - (k > kClaimLeadFrom ? kClaimLead : 1); // the item whose request starts claim k
          while ((int)req <= need) {
            mbarrier_wait(creq + (int)(req & (uint32_t)(kClaimRing - 1)) * 8,
                          (int)((req / (uint32_t)kClaimRing) & 1u));
            req++;
          }
          __syncwarp();
        }
        int code = 0;
        if (lane_id == 0) {
          if (k == 0) {
            code = code0;
            die_publish<MailboxAccess::kAtomic>(mbox0, 0, mbox, 0u);
          } else
            code = claim_k(k);
        }
        code = __shfl_sync(0xffffffffu, code, 0);
        if (code < 0)
          break;
        k++;
      }
      if (lane_id == 0) {
        // no work is left: cancel the clusters of the grid that have not started yet (each counts
        // as done), so that they do not launch onto the SMs that the finishing clusters free only
        // to find the lists empty; stops at the first failed request
        if (s.clc && !clc_failed)
          while (clc_request()) {
          }
      }
      __syncwarp();
      if (lane_id == 0) {
        int zero_idx = -1;
        zero_idx = kWsSwizzleTasks0 + 1 - (epoch & 1); // the next launch's task counter
        end_of_launch_reset(ws, (int)gridDim.z, zero_idx);
      }
      __syncwarp();
    }
  } else {
    // ================================================================================ epilogue
    // (warps 2-9) Warpgroup wg drains columns [128 wg, +128) of half X and [64 wg, +64) of half Y
    // for the CTA's 128 rows.
    int k = 0;
    uint32_t ux = 0, uy = 0;
    const int q4 = warp_id % 4, wg = (warp_id - 2) / 4;
    const int row = q4 * kWarpSize + lane_id;
    const uint32_t lane_off = (uint32_t)(q4 * kWarpSize) << 16;
    const uint32_t my_stg = stg_smem + (uint32_t)((warp_id - 2) * kStaging8Bytes);
    char *my_stg_gen = stg_gen + (warp_id - 2) * kStaging8Bytes;
    const int empty_x = (int)((uint32_t)(accempty_mbar + 0 * 8) & kPeerBitMask);
    const int empty_y = (int)((uint32_t)(accempty_mbar + 1 * 8) & kPeerBitMask);
    // in-launch scale swizzle (see Nvfp4GroupedOperands): tasks taken from this epoch's counter
    // until none is left (the end-of-launch reset zeroes only the other parity's counter, so a late
    // taker never restarts the tasks). A cluster without an item takes none.
    {
      asm volatile("griddepcontrol.wait;" ::: "memory");
      if (mailbox_item<MailboxAccess::kAtomic>(mbox, 0, lane_id).valid) {
        int32_t *cnt = ws + kWsSwizzleTasks0 + (epoch & 1);
        int t = 0;
        if (lane_id == 0)
          t = atomicAdd(cnt, 1);
        t = __shfl_sync(0xffffffffu, t, 0);
        while (t < ops.ntasks) {
          int tn = 0;
          if (lane_id == 0)
            tn = atomicAdd(cnt, 1); // the next task, taken while this one runs
          const int rbt = t / ops.nch, ch = t - rbt * ops.nch;
          int sg = 0;
          while (sg + 1 < ops.nseg && rbt >= ops.rbase[sg + 1])
            sg++;
          swz_task(ops.sw[sg], rbt - ops.rbase[sg], ch, lane_id);
          __syncwarp();
          if (lane_id == 0) {
            __threadfence(); // the warp's stores (ordered by the warp barrier) before the flag
            swz_flag_add(ops.flags + rbt, (uint32_t)epoch);
            asm volatile("red.relaxed.gpu.global.add.s32 [%0], %1;" ::"l"(ws + kWsSwizzleDone0 +
                                                                          (epoch & 1)),
                         "r"(1)
                         : "memory");
          }
          t = __shfl_sync(0xffffffffu, tn, 0);
        }
      }
    }
    for (;;) {
      const Item it = mailbox_item<MailboxAccess::kAtomic>(mbox, k, lane_id);
      if (!it.valid)
        break;
      if (item_kc(it, s) <= 0) {
        k++;
        continue;
      }
      const Nvfp4Maps &mp = maps_of_item(ops, it);
      const int Mr = mp.rows;
      // NVFP4 output scale, as Transformer Engine computes it for cuBLASLt: fl(fl(amax_w * amax_x)
      // * fl(1 / 7225344))
      const float alpha =
          __fmul_rn(__fmul_rn(__ldg(mp.amax_b), __ldg(mp.amax_a)), 1.0f / 7225344.0f);
      const int n0 = it.n_cl * kFormatUnitN;
      const bool has_y = UnitGeo::kWide ? (n0 + 128 < N) : (n0 + kTileNX < N);
      const int m0_cta = (it.m_cl - mp.m_base) * kTileM + cta_rank * kBlockM;
      const int colx = n0 + wg * (UnitGeo::kWide ? kWideCtaRows : 128),
                coly = n0 + (UnitGeo::kWide ? 128 + wg * kWideCtaRows : kTileNX + wg * (kNY / 2));
      const uint32_t tmx = (uint32_t)taddr + lane_off + (uint32_t)(kAccX + wg * 128);
      const uint32_t tmy = (uint32_t)taddr + lane_off + (uint32_t)(kAccY + wg * (kNY / 2));
      // half Y first (its MMAs end kUnitTail X k-tiles earlier), then half X; both go back to the
      // issuer before the stores (wide units: 96 columns of half Y per warpgroup, one x64 and one
      // x32 load)
      uint32_t py[32], py2[16];
      if (has_y) {
        uint32_t v[64];
        mbarrier_wait(accfull_mbar + 1 * 8, (int)(uy & 1u));
        tcgen05_fence_after_thread_sync();
        tcgen05_ld_32x32b_x64(tmy, v);
        if constexpr (kNY == 192) {
          uint32_t v2[32];
          tcgen05_ld_32x32b_x32(tmy + 64, v2);
          tcgen05_wait_ld();
          tcgen05_fence_before_thread_sync();
          if (elect_sync())
            mbarrier_arrive_remote(empty_y);
          pack32(v2, py2, alpha);
        } else {
          tcgen05_wait_ld();
          tcgen05_fence_before_thread_sync();
          if (elect_sync())
            mbarrier_arrive_remote(empty_y);
        }
        pack64(v, py, alpha);
      }
      uint32_t px0[32], px1[32];
      {
        uint32_t v0[64], v1[64];
        mbarrier_wait(accfull_mbar + 0 * 8, (int)(ux & 1u));
        tcgen05_fence_after_thread_sync();
        tcgen05_ld_32x32b_x64(tmx, v0);
        tcgen05_ld_32x32b_x64(tmx + 64, v1);
        tcgen05_wait_ld();
        tcgen05_fence_before_thread_sync();
        if (elect_sync())
          mbarrier_arrive_remote(empty_x);
        pack64(v0, px0, alpha);
        pack64(v1, px1, alpha);
      }
      // 64-column groups through the staging box (TMA clips rows beyond the expert and columns
      // beyond N); the last 32 columns of a wide half Y straight from registers (rows beyond the
      // expert's rows are not written)
      {
        const int m0w = m0_cta + q4 * kWarpSize;
        // paced (a cluster's last unit is not: nothing follows it): box i of epilogue warp w goes
        // out at t0 + (i + w / 8) d, d = kPaceCyclesPerKTile cycles per k-tile of the unit, so the
        // stores of a unit are spread over the next unit's main loop
        const int kcu = item_kc(it, s);
        const bool last = !mailbox_item<MailboxAccess::kAtomic>(mbox, k + 1, lane_id).valid;
        const bool pace_st = kcu >= kPaceMinKTiles && !last;
        const long long dcyc = (long long)kcu * kPaceCyclesPerKTile;
        const long long t0 =
            pace_st ? clock64() + dcyc * (long long)(warp_id - 2) / kNumEpilogueWarps : 0;
        int nb = 0;
        if (last) {
          // the cluster's last unit: every MMA of the cluster has completed and no load follows, so
          // the operand ring is idle; each warp stages all its boxes in its own kLastBoxes KB of it
          // and stores them back to back (no wait for a staging box)
          const uint32_t lb = d_base + (uint32_t)((warp_id - 2) * kLastBoxes * kStaging8Bytes);
          char *lb_gen = smem_gen + (lb - smem);
          const int bq = lane_id >> 3, r8 = lane_id & 7;
#pragma unroll
          for (int c = 0; c < 8; c++) {
            *reinterpret_cast<uint4 *>(lb_gen + (0 + bq) * kStaging8Bytes +
                                       stg_swizzled_offset(r8, c)) =
                make_uint4(px0[4 * c], px0[4 * c + 1], px0[4 * c + 2], px0[4 * c + 3]);
            *reinterpret_cast<uint4 *>(lb_gen + (4 + bq) * kStaging8Bytes +
                                       stg_swizzled_offset(r8, c)) =
                make_uint4(px1[4 * c], px1[4 * c + 1], px1[4 * c + 2], px1[4 * c + 3]);
            if (has_y)
              *reinterpret_cast<uint4 *>(lb_gen + (8 + bq) * kStaging8Bytes +
                                         stg_swizzled_offset(r8, c)) =
                  make_uint4(py[4 * c], py[4 * c + 1], py[4 * c + 2], py[4 * c + 3]);
          }
          fence_proxy_async_shared_cta();
          __syncwarp();
          if (lane_id == 0) {
            const int nbx = has_y ? 12 : 8;
            for (int i = 0; i < nbx; i++) {
              const int col = i < 4 ? colx : (i < 8 ? colx + 64 : coly), row = m0w + 8 * (i & 3);
              if (row < Mr && col < N)
                tma_store_2d_hint(&mp.C, lb + (uint32_t)(i * kStaging8Bytes), col, row,
                                  kL2EvictNormal);
            }
            bulk_commit_group();
          }
          __syncwarp();
        } else {
#pragma unroll 1
          for (int b = 0; b < kWarpSize / kStaging8Rows; b++, nb++)
            store_box8(px0, b, lane_id, m0w, colx, Mr, N, my_stg, my_stg_gen, &mp.C,
                       pace_st ? t0 + nb * dcyc : 0);
#pragma unroll 1
          for (int b = 0; b < kWarpSize / kStaging8Rows; b++, nb++)
            store_box8(px1, b, lane_id, m0w, colx + 64, Mr, N, my_stg, my_stg_gen, &mp.C,
                       pace_st ? t0 + nb * dcyc : 0);
          if (has_y) {
#pragma unroll 1
            for (int b = 0; b < kWarpSize / kStaging8Rows; b++, nb++)
              store_box8(py, b, lane_id, m0w, coly, Mr, N, my_stg, my_stg_gen, &mp.C,
                         pace_st ? t0 + nb * dcyc : 0);
          }
        }
        if constexpr (kNY == 192) {
          if (has_y && coly + 64 < N) {
            if (pace_st) {
              const long long due = t0 + nb * dcyc;
              while (clock64() < due)
                __nanosleep(64);
            }
            if (m0_cta + row < Mr)
              store_row32(py2, mp.c + (int64_t)(m0_cta + row) * mp.c_ldb, coly + 64, N,
                          mp.c_al32 != 0);
          }
        }
      }
      if (has_y)
        uy++;
      ux++;
      k++;
    }
    if (lane_id == 0)
      bulk_wait_group_all();
  }
  cluster_sync_all();
  if (warp_id == 0)
    tcgen05_dealloc_cols(taddr, kTmemCols);
}

} // namespace minimax::training::ops::gemm::sm100::nvfp4
