#pragma once

// Geometry and limits shared by the die-aware GEMM kernels of this operator: 2-CTA clusters of
// 128-row CTAs (256 output rows per work item), warp-specialised CTAs and the device buffers every
// launch receives (the SM-to-die table, the plan `meta` and the workspace `ws`).

#include <cstdint>

namespace minimax::training::ops::gemm::sm100 {

// ---- threads and tiles of one cluster
constexpr int kCtaGroup = 2; // CTAs per cluster; every tcgen05 instruction uses .cta_group::2
constexpr int kBlockM = 128; // M rows per CTA = TMEM lanes per CTA
constexpr int kTileM = kBlockM * kCtaGroup; // M rows of a work item
constexpr int kNumEpilogueWarps = 8;        // two warpgroups of four warps
// Warp 0: TMA producer. Warp 1: MMA issuer in the CTA of rank 0, claimer in the CTA of rank 1.
// Warps 2-9: epilogue.
constexpr int kNumWarps = 2 + kNumEpilogueWarps;
constexpr int kWarpSize = 32;
constexpr int kThreads = kNumWarps * kWarpSize; // 320 threads per CTA
constexpr int kSlotBytes = 16384; // one 128-row x 128-byte operand tile with the 128-byte swizzle
constexpr int kTmemCols = 512;    // TMEM columns allocated by every kernel
// Room for rounding the dynamic shared-memory base up to a multiple of 1024 bytes, the period of
// the 128-byte swizzle pattern (8 rows of 128 bytes); with that alignment the tcgen05 descriptors
// can use base offset 0.
constexpr int kSmemAlignSlack = 1024;

// ---- device buffers of a launch
constexpr int kSmTableInts = 256;  // int32 SM-id -> die table; SMs with larger ids count as die 0
constexpr int kMetaInts = 4096;    // int32 plan: header + per-die lists
constexpr int kMetaLists = 32;     // first plan index of the lists written by the host planners
constexpr int kWorkspaceInts = 16; // int32 claim counters of a launch (self-resetting)
// A cluster numbers its claims in a 16-bit field whose initial value 0xFFFF must never match a real
// claim, and the M-tile and N-unit indices of an item travel in 16-bit fields of the same word: at
// most 65534 items.
constexpr int kMaxItemsPerLaunch = (1 << 16) - 2;
constexpr int kMaxClcClusters = 65535; // grid limit of a launch with cluster launch control
constexpr int kGroupMax = 16;          // experts of one grouped launch
// Slot table of the die-split NVFP4 expert dgrad: 2 N halves x (experts x k-tiles) entries.
constexpr int kSlotTableMax = 8192;
// Scratch buffer xbuf of the K-split cells (owned by the host, used by the BF16 epilogue): 2 flag
// ints per cell for at most 262,144 cells, then one fp32 block of 128 rows x 128 columns per cell
// (per K part for dgrad, or one parked partial per cell for deterministic k-split wgrad).
constexpr int kScratchFlagInts = 1 << 19;
constexpr int kScratchCellFloats = 128 * 128;

// 64-bit cache-policy operands for TMA instructions with .L2::cache_hint: the values CUTLASS uses
// (TMA::CacheHintSm90 in cute/arch/copy_sm90_desc.hpp). A policy is a performance hint only.
constexpr uint64_t kL2EvictNormal = 0x1000000000000000ull;
constexpr uint64_t kL2EvictFirst = 0x12F0000000000000ull;
constexpr uint64_t kL2EvictLast = 0x14F0000000000000ull;

// AND-mask that turns the shared-memory address of an object in this CTA into the .shared::cluster
// address of the same object in the CTA of rank 0 of a 2-CTA cluster. Both CTAs apply it to barrier
// addresses so that TMA completions and mbarrier arrivals from either CTA reach the barrier in rank
// 0 (CUTLASS Sm100MmaPeerBitMask, cute/arch/copy_sm100_tma.hpp).
constexpr uint32_t kPeerBitMask = 0xFEFFFFFFu;

} // namespace minimax::training::ops::gemm::sm100
