#pragma once

// Geometry of the BF16 die-aware GEMM kernel (dgrad and wgrad of a linear layer, and the grouped
// NVFP4 expert dgrad that runs on the same kernel).
//
// GEMM terms: C[M, N] = A[M, K] x B[K, N]. A cluster computes either one work unit of 256 x 512
// outputs at a time (both 256 x 256 accumulator halves sharing an A k-tile) or, with
// kMetaHalfUnit, independent 256 x 256 tiles double-buffered across accumulator halves X ([0, 256))
// and Y ([256, 512)).

#include <cuda_runtime.h>

#include <cstdint>

#include "sm100/common/config.hpp"

namespace minimax::training::ops::gemm::sm100 {

// Operation of a launch.
//   kDgrad   C = A @ B      C is BF16 and is overwritten (TMA store)
//   kWgrad   C += A^T @ B   C is fp32 and is added to (TMA reduce-add)
enum GemmKind : int { kDgrad = 0, kWgrad = 1 };

constexpr int kTileN = 256;   // N columns of one accumulator half = N of a full-width MMA
constexpr int kNumHalves = 2; // accumulator halves per work unit
constexpr int kUnitN = kTileN * kNumHalves; // 512: N columns of a work unit
constexpr int kTileK = 64;                  // K elements of a k-tile = 4 MMAs of kMmaK
constexpr int kMmaK = 16;                   // K elements of one tcgen05.mma of kind::f16

// ---- shared memory of one CTA
// Dynamic shared memory, from a 1024-byte aligned base: an A ring of kNumA slots, a B ring of kNumB
// slots, kNumStaging staging buffers. A slot is 16,384 bytes. An A slot holds one A k-tile: this
// CTA's 128 M rows x 64 K. A B slot holds one B k-tile of one accumulator half: 64 K x this CTA's
// 128 of the half's 256 N columns. An MMA job is the four K16 MMAs of one k-tile into one half;
// every job has its own B slot. An A slot is filled together with the B slot of an X job and stays
// occupied until the Y job of the same k-tile has run (until the X job has run when the unit has no
// Y half). Both rings are used in FIFO order. A staging buffer belongs to one epilogue warpgroup,
// which writes a subtile into it for TMA to send to C.
constexpr int kABytes = kBlockM * kTileK * 2;              // 128 rows x 64 BF16
constexpr int kBBytes = (kTileN / kCtaGroup) * kTileK * 2; // 128 columns x 64 BF16
static_assert(kABytes == kSlotBytes && kBBytes == kSlotBytes, "A and B slots are both 16 KB");
constexpr int kBoxBytes64x64 = 64 * 64 * 2; // 8,192: one TMA box of 64 x 64 BF16
constexpr int kStagingBytes = 16384;        // largest staging buffer: 128 rows x 128 bytes
constexpr int kNumStaging = 2;              // one staging buffer per epilogue warpgroup
// Bytes of one staging buffer. wgrad: 128 rows x 128 bytes, a subtile of 32 fp32 columns for the
// CTA's 128 rows. dgrad: 64 rows x 128 bytes, half of a subtile of 64 BF16 columns (a warpgroup
// sends its 128 rows as two boxes of 64 rows); the 16,384 bytes this saves over the two buffers pay
// for one more B slot in the dgrad rings.
template <int kKind> __host__ __device__ constexpr int staging_bytes() {
  return kKind == kDgrad ? kStagingBytes / 2 : kStagingBytes;
}
constexpr int kWgradSubtileCols = 32; // wgrad subtile width: 32 fp32 = 128 bytes per row
// Pause in nanoseconds (__nanosleep) between consecutive subtiles while the epilogue writes out the
// last half of a work unit. Only wgrad pauses: its fp32 write-out is twice the bytes of dgrad's
// BF16 write-out, and the pause spreads that TMA traffic over the MMAs of the next unit instead of
// issuing it as one burst at the unit boundary.
constexpr int kWgradSpreadNs = 1000;
// Per-step deadline spacing of the 256 x 256 double-buffered wgrad epilogue: warpgroups 0 and 1
// stagger their eight 16-KB TMA reduce-add subtiles across (2 * sub + wg) * step_ns on
// %globaltimer, scaled to the item's k-tile count and capped so write-out finishes within the next
// tile's compute window.
constexpr int kWgradStepNsPerKTile = 42;
constexpr int kWgradMaxStepNs = 1450;
static_assert(kWgradSubtileCols * 4 == 128,
              "one fp32 staging row = 128 B = the SW128 span = the inner box of the C tensor map");
static_assert(kBlockM * 128 == kStagingBytes,
              "a staging buffer holds the CTA's 128 rows x 128 B in both epilogues");
// Dynamic shared memory per CTA, in bytes, of a kernel of kind kKind with kNumA + kNumB ring slots.
template <int kNumA, int kNumB, int kKind> constexpr int smem_bytes_for_rings() {
  return (kNumA + kNumB) * kSlotBytes + kNumStaging * staging_bytes<kKind>() + kSmemAlignSlack;
}
// RingConfig<kKind>: A slots (kNumA), B slots (kNumB) and unit-boundary skew (kLag) per kernel
// kind. kLag: where two work units meet, the kernel issues the jobs of one half as a group before
// it switches to the other half, kLag + 1 jobs or more when the unit has that many k-tiles, so that
// the epilogue of each half overlaps jobs of the other half. The kernel derives the group sizes at
// the head and the tail of a unit (the skew) from kNumA and kLag and requires kNumA >= skew + 1,
// because the A k-tiles of the grouped X jobs stay in the ring until their Y jobs have run. dgrad
// has one B slot more than wgrad (see staging_bytes). When the B slots of a pair of jobs X[j], Y[j]
// would straddle the wrap of the B ring, the producer loads them as two TMA boxes instead of one
// merged box.
template <int kKind> struct RingConfig;
template <> struct RingConfig<kDgrad> {
  static constexpr int kNumA = 6, kNumB = 7, kLag = 1;
};
template <> struct RingConfig<kWgrad> {
  static constexpr int kNumA = 6, kNumB = 6, kLag = 2;
};
// Both kinds need the same dynamic shared memory, so one size serves every kernel variant.
constexpr int kBf16GemmSmemBytes =
    smem_bytes_for_rings<RingConfig<kDgrad>::kNumA, RingConfig<kDgrad>::kNumB, kDgrad>();
static_assert(
    kBf16GemmSmemBytes == 230400 &&
        smem_bytes_for_rings<RingConfig<kWgrad>::kNumA, RingConfig<kWgrad>::kNumB, kWgrad>() ==
            kBf16GemmSmemBytes,
    "ring configurations = 230,400 B");
// Static shared memory of the kernel (barriers, mailbox; a few hundred bytes, rounded up by the
// 1024-byte alignment of the dynamic part) that must fit next to kBf16GemmSmemBytes in the opt-in
// limit.
constexpr int kBf16GemmStaticSmemReserve = 1024;

// Accumulator columns of one half in TMEM: 256 fp32 columns for each half (X from column 0, Y from
// 256).
constexpr int kAccCols = 256;
static_assert(kTileN * kNumHalves <= kTmemCols,
              "the two accumulator halves must fit the 512 TMEM columns");

// Claim-ahead distance: the TMA producer of the claimer's CTA requests the next claim kClaimAhead
// load jobs before the end of the current item (with its first job if the item has fewer), so that
// the claim's atomics, the decode and the mailbox stores overlap the item's loads.
constexpr int kBf16ClaimAhead = 12;

// Bits of the kernel's mode3d argument: the layout of the launch's tensor maps, set by the host.
constexpr int kMode3dA = 1;  // A_tmap is the 3-D view (wgrad)
constexpr int kMode3dB = 2;  // B_tmap is the 3-D view
constexpr int kMode3dB4 = 4; // B4_tmap, the 4-chunk view {64, 64, 4} of B, is valid

// Instruction descriptor of the kernel's MMAs (PTX ISA, tcgen05 instruction descriptor for
// kind::f16; UMMA::InstrDescriptor in CUTLASS, cute/arch/mma_sm100_desc.hpp). kMmaN: N of the MMA,
// 256, or 128 for a tail piece that is 128 columns wide.
//   dgrad   A = dY, K-major (not transposed)   B = W, N-major (transposed)   0x10410490 for N = 256
//   wgrad   A = dY^T, M-major (transposed)     B = x, N-major (transposed)   0x10418490 for N = 256
// All other fields are 0: dense operands, no saturation, no negation of A or B.
template <int kKind, int kMmaN = kTileN>
__device__ __host__ inline constexpr uint32_t make_idesc() {
  return (1U << 4U)                             // bits [4, 6): type of D, 1 = fp32
         | (1U << 7U)                           // bits [7, 10): type of A, 1 = BF16
         | (1U << 10U)                          // bits [10, 13): type of B, 1 = BF16
         | ((kKind == kWgrad ? 1U : 0U) << 15U) // bit 15: transpose A (A is M-major), wgrad only
         | (1U << 16U)                          // bit 16: transpose B (B is N-major), both kinds
         | ((uint32_t)kMmaN >> 3U << 17U)       // bits [17, 23): N >> 3
         | ((uint32_t)(kBlockM * kCtaGroup) >> 4U << 24U); // bits [24, 29): M >> 4, M = 256
}
static_assert(make_idesc<kDgrad>() == 0x10410490u, "instruction descriptor of the dgrad MMA");
static_assert(make_idesc<kWgrad>() == 0x10418490u, "instruction descriptor of the wgrad MMA");
static_assert(make_idesc<kDgrad, 128>() == 0x10210490u && make_idesc<kWgrad, 128>() == 0x10218490u,
              "N = 128 idesc (quarter pieces)");

} // namespace minimax::training::ops::gemm::sm100
