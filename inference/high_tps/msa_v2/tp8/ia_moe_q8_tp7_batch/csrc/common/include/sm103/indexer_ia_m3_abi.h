#pragma once
// The names that the indexer primitives (indexer_ia_m3_sync.cuh, indexer_ia_m3_quant.cuh: files
// kept identical with the single-request stack's copies in ia_moe_q8_tp7/csrc/include/sm103/) take
// from namespace m3idx: the warp roles of a CTA, the RMSNorm epsilon, and the counter / stamp lines
// their arena helpers address. The batch kernel's own geometry is indexer_batch_abi.h's.
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace m3idx {

constexpr int kConsumerWarps = 8;
constexpr int kConsumerThreads = kConsumerWarps * 32;
constexpr int kProducerWarps = 4;
constexpr int kProducerThreads = kProducerWarps * 32;

constexpr float kRmsNormEps = 1.0e-6f;

namespace arena {
constexpr size_t kCounters = 0x000000;
constexpr size_t kCounterLine = 128;
constexpr size_t kStamps = 0x002800;
} // namespace arena

enum CounterId : int {
  kCntQkReady = 17,
  kCntOReady = 26,
  kCntXqReady = 28,
  kCntTopkRefine = 44,
  kCntCount = 64,
};

} // namespace m3idx
