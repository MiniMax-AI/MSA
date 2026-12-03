#pragma once

#include <cuda.h>

#include <cstddef>
#include <cstdint>
#include <initializer_list>

#include "common/kernel/include/tp4_mailbox_layout.hpp"

// The TP4 workspace regions of the multi-request Attention kernels, after the one-request mailbox
// of tp4_mailbox_layout.hpp. Every Attention extension places its regions here, so one context
// serves runners of every request count and of both kinds (non-mega and mega).
namespace mega_atten::m3_decode::tp4_multi_request {

inline constexpr size_t align_up(size_t value, size_t alignment) {
  return (value + alignment - 1) / alignment * alignment;
}

// A multi-token mailbox: u32 generation words (one per CTA) then kGenerations x 4 ranks x tokens x
// 6144 BF16 payload. One mailbox per width, each at the next 4 KiB boundary: 64 tokens (calls of up
// to 8 requests), 128 (9..16) and 256 (17..32).
inline constexpr int kGenerations = tp4_mailbox::kGenerationCount;
inline constexpr size_t kMailboxEpochBytes = 4096;

struct Mailbox {
  int tokens;
  size_t epoch_offset;
  size_t payload_offset;
  size_t payload_bytes;
  constexpr size_t end() const { return payload_offset + payload_bytes; }
};

inline constexpr Mailbox mailbox(int tokens, size_t begin) {
  const size_t epoch = align_up(begin, 4096);
  return {tokens, epoch, epoch + kMailboxEpochBytes,
          size_t(kGenerations) * tp4_mailbox::kWorldSize * tokens * tp4_mailbox::kHiddenSize * 2};
}

inline constexpr Mailbox kMailbox64 = mailbox(64, tp4_mailbox::kWorkspaceBytes);
inline constexpr Mailbox kMailbox128 = mailbox(128, kMailbox64.end());
inline constexpr Mailbox kMailbox256 = mailbox(256, kMailbox128.end());

// A peer-exchange region of a mega kernel that scores long requests context-parallel over the four
// ranks (its CP4 mode): a 1 MiB control area (u64 call counters, one per CTA) then the payload of
// epoch-tagged records, written into the peers' copies through their workspace mappings. 2 MiB
// aligned.
inline constexpr size_t kPeerExchangeAlign = size_t(2) << 20;
inline constexpr size_t kPeerExchangeControlBytes = size_t(1) << 20;

struct PeerExchange {
  size_t offset;
  size_t control_bytes;
  size_t payload_bytes;
  constexpr size_t end() const { return offset + control_bytes + payload_bytes; }
};

inline constexpr PeerExchange peer_exchange(size_t begin, size_t payload_bytes) {
  return {align_up(begin, kPeerExchangeAlign), kPeerExchangeControlBytes, payload_bytes};
}

// The regions of the mega Attention trees csrc/mega_attention/<tree>, named by the tree whose
// kernels bind them. The static_asserts below pin the offsets, at which the tests read each
// region's call counters.
inline constexpr PeerExchange kPeerExchangeB1_2 = peer_exchange(kMailbox256.end(), size_t(4) << 20);
inline constexpr PeerExchange kPeerExchangeB3_8 =
    peer_exchange(kPeerExchangeB1_2.end(), size_t(8) << 20);
inline constexpr PeerExchange kPeerExchangeB13_16 =
    peer_exchange(kPeerExchangeB3_8.end(), size_t(16) << 20);
inline constexpr PeerExchange kPeerExchangeB9_12 =
    peer_exchange(kPeerExchangeB13_16.end(), size_t(16) << 20);
// The long build of the 17-32 tree (17 to 32 requests per call; csrc/mega_attention/b17_32_long;
// its default build has no mode and leaves the region untouched).
inline constexpr PeerExchange kPeerExchangeB17_32 =
    peer_exchange(kPeerExchangeB9_12.end(), size_t(32) << 20);

// The workspace size of a context serving the mega kernels (every region above).
inline constexpr size_t kWorkspaceBytes = kPeerExchangeB17_32.end();

static_assert(kMailbox64.epoch_offset == 1744896);
static_assert(kMailbox128.epoch_offset == 11186176);
static_assert(kMailbox256.epoch_offset == 30064640);
static_assert(kPeerExchangeB1_2.offset == 69206016);
static_assert(kPeerExchangeB3_8.offset == 75497472);
static_assert(kPeerExchangeB13_16.offset == 85983232);
static_assert(kPeerExchangeB9_12.offset == 104857600);
static_assert(kPeerExchangeB17_32.offset == 123731968);
static_assert(kWorkspaceBytes == 158334976);

// Initialize every region on one rank's unicast mapping, once per context before its first call:
// generation words 0, mailbox payloads empty, peer-exchange regions 0 (no call counted, no record).
inline bool reset(CUdeviceptr base, CUstream stream) {
  for (const Mailbox &box : {kMailbox64, kMailbox128, kMailbox256}) {
    if (cuMemsetD32Async(base + box.epoch_offset, 0u, kMailboxEpochBytes / 4, stream) !=
            CUDA_SUCCESS ||
        cuMemsetD16Async(base + box.payload_offset, tp4_mailbox::kEmpty, box.payload_bytes / 2,
                         stream) != CUDA_SUCCESS)
      return false;
  }
  for (const PeerExchange &region : {kPeerExchangeB1_2, kPeerExchangeB3_8, kPeerExchangeB13_16,
                                     kPeerExchangeB9_12, kPeerExchangeB17_32}) {
    if (cuMemsetD32Async(base + region.offset, 0u,
                         (region.control_bytes + region.payload_bytes) / 4, stream) != CUDA_SUCCESS)
      return false;
  }
  return true;
}

} // namespace mega_atten::m3_decode::tp4_multi_request
