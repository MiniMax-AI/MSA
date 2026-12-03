#pragma once
// Consumer-side view of the unchanged TP8 MoE publication protocol. The
// preceding MoE already pushed each owner's BF16 pages into this rank's inbox.
// Readers consume these records directly; no intermediate hidden/output tensor
// and no additional cross-rank publication is needed.
#include "ia_m3_sync.cuh"
#include "moe_m3_abi.h"

namespace m3ia {
namespace moe_input {

__device__ __forceinline__ uint32_t epoch(const uint8_t *arena, int cta) {
  return ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kEpochMoe) + cta);
}

__device__ __forceinline__ void wait_residual(const uint8_t *arena, int token, uint32_t expected) {
  const uint32_t *stamp = reinterpret_cast<const uint32_t *>(arena + m3moe::arena::kStamps) +
                          m3moe::norm_token_stamp(token);
  while (static_cast<int32_t>(ld_relaxed_gpu(stamp) - expected) < 0)
    __nanosleep(32);
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

// Column is aligned to eight BF16 elements. Payload and generation are loaded
// atomically, and the separate page header carries the exact epoch and displaced
// BF16 sign bits. Neither record is discarded or modified by the consumer.
__device__ __forceinline__ uint4 hidden8(const uint8_t *arena, uint32_t expected, int token,
                                         int column) {
  constexpr int kPageRecords = m3moe::kMoeAgRecPerPage;
  static_assert(kPageRecords == 8 && m3moe::kDownRowsPerPage == 64 && m3moe::kWorld == 8,
                "the unchanged TP8 MoE packet layout");
  const int owner = column / m3moe::kOwnerRows;
  const int local = column - owner * m3moe::kOwnerRows;
  const int page = local / m3moe::kDownRowsPerPage;
  const int record = (local % m3moe::kDownRowsPerPage) / 8;
  const int first = page * m3moe::kMoeAgPacketRecPerPage;
  const uint8_t *data =
      arena + m3moe::arena::moe_inbox2_off(expected, owner, token, first + record);
  const uint8_t *header =
      arena + m3moe::arena::moe_inbox2_off(expected, owner, token, first + kPageRecords);
  uint64_t lo, hi, hlo, hhi;
  ld_rec(data, lo, hi);
  ld_rec(header, hlo, hhi);
  const uint32_t generation = ((expected + 1u) >> 1) & 1u;
  while (uint32_t(hi >> 63) != generation || uint32_t(hhi >> 32) != expected) {
    if (uint32_t(hi >> 63) != generation)
      ld_rec(data, lo, hi);
    if (uint32_t(hhi >> 32) != expected)
      ld_rec(header, hlo, hhi);
  }
  const uint32_t last =
      (uint32_t(hi >> 32) & 0x7fffffffu) | (((uint32_t(hlo) >> record) & 1u) << 31);
  return make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), last);
}

// Called collectively by the indexer's consumer threads. The caller performs
// its own consumer barrier after filling the existing NORM staging row.
__device__ __forceinline__ void norm_row(const uint8_t *arena, uint32_t expected, int token,
                                         uint8_t *row, int tid, int threads) {
  for (int column = tid * 8; column < m3moe::kH; column += threads * 8)
    *reinterpret_cast<uint4 *>(row + column * 2) = hidden8(arena, expected, token, column);
}

} // namespace moe_input
} // namespace m3ia
