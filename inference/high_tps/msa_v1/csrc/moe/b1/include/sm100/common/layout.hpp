#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>

#include "include/sm100/common/params.hpp"

// Launch geometry, private arena layout and launch arguments, shared by the
// kernels and the host plan.
namespace moe_b1::kernels {
constexpr int kRouted = 128, kShared = 12, kGrid = kRouted + kShared;
// Two-CTA grid granularity (checked only: the kernels launch without clusters
// and every CTA works alone).
constexpr int kClusterCtas = 2;
static_assert(kGrid % kClusterCtas == 0);
constexpr int kConsumers = 256, kProducers = 128, kThreads = 384;
// A slab is one quarter (96 channels) of the local intermediate, in two
// halves of 48 channels; it sizes the parts of a route's FC2 input row (see
// kMidCodeBytes). Routed FC1 works in 32-channel blocks (kUpgateBlockChannels).
constexpr int kSlabChannels = I / 4, kRoutedTileRows = kSlabChannels / 2;
// Each shared CTA owns 32 FC1 channels (exactly one MXFP8 scale group of the
// shared intermediate, so its quantization needs no cross-CTA exchange) and
// 512 FC2 rows (four M128 tiles), streaming the K384 shared intermediate as
// three K128 SW128 panels.
constexpr int kSharedChannels = I / kShared;
constexpr int kSharedRows = H / kShared, kSharedTiles = kSharedRows / 128, kSharedPanels = I / 128;
static_assert(kSharedChannels == 32);
static_assert(kRoutedTileRows % 16 == 0 && kSharedRows % 128 == 0 && I % 128 == 0);
// Dynamic shared memory bound of every kernel: the full opt-in 227 KiB.
constexpr int kSmemBytes = 232448;
static_assert(kRouted == 128 && kShared == 12 && kGrid == 140);
static_assert(kSmemBytes == 227 * 1024);

// Private 16 MiB arena per rank, zeroed once at workspace creation. Offset zero
// is the completion generation; every flag and record carries a call
// generation, so no per-call clearing is required.
constexpr size_t kArenaBytes = size_t(16) << 20;
constexpr size_t kInputReady = 256, kGuReady = 2048, kDownReady = 4352;
static_assert(kInputReady + size_t(T) * 16 <= kGuReady);
static_assert(kGuReady + size_t(kGrid) * 16 <= kDownReady);
constexpr size_t kSharedPartials = 843776;
static_assert(kDownReady + size_t(kGrid) * 16 <= kSharedPartials);
static_assert(kSharedPartials + size_t(T) * H * sizeof(float) <= (size_t(1) << 20));
// Activation hand-offs between the kernels of one call. They are written and
// read only by the kernels and never exposed to the caller.
constexpr size_t kSharedInput = size_t(12) << 20;
constexpr size_t kSharedInputScale = kSharedInput + size_t(T) * H;
constexpr size_t kRoutedInput = kSharedInputScale + size_t(T) * (H / 32);
constexpr size_t kRoutedInputScale = kRoutedInput + size_t(T) * (H / 2);
constexpr size_t kSharedMid = kRoutedInputScale + size_t(T) * (H / 16);
constexpr size_t kSharedMidScale = kSharedMid + size_t(T) * I;
constexpr size_t kRoutedMid = kSharedMidScale + size_t(T) * (I / 32);
constexpr size_t kRoutedMidScale = kRoutedMid + size_t(R) * (I / 2);
constexpr size_t kActivationEnd = kRoutedMidScale + size_t(R) * (I / 16);
static_assert(kSharedInputScale % 16 == 0 && kRoutedInput % 16 == 0 &&
              kRoutedInputScale % 16 == 0 && kSharedMid % 16 == 0 && kSharedMidScale % 16 == 0 &&
              kRoutedMid % 16 == 0 && kRoutedMidScale % 16 == 0);
static_assert(kActivationEnd <= (size_t(13) << 20));
// DP2 entry gather: the owner group's eight BF16 hidden rows arrive as
// records pushed by the owner peer (rank ^ GROUP_RANKS) into the arenas of the
// other group, parity double buffered by the call generation. Record (t, c) =
// {BF16 columns 4c..4c+3 of token t, epoch, epoch}: one router-job thread's
// four K positions of one token, read in place (no gathered copy and no
// readiness flag).
constexpr size_t kGatherRecv = size_t(13) << 20;
constexpr int kGatherRecords = H / 4;
constexpr size_t kGatherRecBytes = 16;
constexpr size_t kGatherParityBytes = size_t(T) * kGatherRecords * kGatherRecBytes;
static_assert(H % 4 == 0 && kGatherRecv % 16 == 0);
static_assert(kGatherRecv + 2 * kGatherParityBytes <= (size_t(14) << 20));

// Tensor maps encoded once per plan. All public tensors are contiguous and
// 16-byte aligned, and the private hand-off buffers live in the arena.
enum MapId {
  RoutedFc1Value,
  RoutedFc1Scale,
  SharedFc1Value,
  SharedFc2Value,
  SharedInputValue,
  SharedMidValue,
  MapCount
};
struct Maps {
  CUtensorMap map[MapCount];
  // Routed FC2 values: the SW128 K256 panel and the SW64 K128 panel.
  CUtensorMap routed_fc2_full, routed_fc2_k128;
};
struct KernelArgs {
  Args a;
  Maps maps;
};
static_assert(sizeof(CUtensorMap) == 128);
} // namespace moe_b1::kernels
