#pragma once
// The slab of one rank: a pool of layer slots in one allocation (exported as one CUDA IPC handle
// and opened once by every peer). Layer l of a call uses slot l mod pool; the host, the attention
// kernel, the index kernel and the MoE kernel address a slot through these offsets alone.
//
// A slot (kSlotBytes, 4 KiB aligned parts):
//   kIaMain    the main IA arena (ia_m3_abi.h): the main heads' records and the selection records
//              (ranks 1..7); rank0 uses only its X-ready lines and its epoch / use-count words
//   kIaTail    the tail IA arena: the tail heads' records (ranks 1..7)
//   kMoe       the MoE arena (moe_m3_abi.h)
//   kPanel     the panel region (kNCap x kH x 4 B, unused on rank0) holds the OPROJ K-half pair
//              partials of ranks 1..7, each attention instance in its own layout: FP32 [token][kH]
//              partials (attn/, attn_b2_4, attn_b17_32, the last with its tagged records in token
//              row kNCap - 1), attn_b9_16's FP32 (group, tile) slices with its flag records at
//              (1, tile), and attn_b5_8's self-validating 16-B pair records in bytes
//              [0, 56 x 64 KiB); each reader accepts only its own format's records of the call,
//              and no instance discards panel lines
//   kControl   the control page (words below)
// Control page words (u32):
//   kPanelBarrier   every rank: kGrid arrivals per call of the slot's layer (ia_m3_abi.h,
//                   "Selection records, ACK and publication")
//   kPubTicket      rank0: the publication ticket, kGrid adds per compute call
//   kAck + 4 p      rank0: the ACK of attention rank p = 1..7 (the slot epoch of p's last call
//                   whose selection reads are done)
// The other control-page bytes are unused. The host zeroes the whole slab once at plan time on all
// eight ranks alike, never between calls; the protocols of ia_m3_abi.h and moe_packet_input.cuh
// assume a zeroed start. A slab serves the multi-request kernels alone: every request count's
// counter set and use-count words have one writer (the single-request module has its own slab).
// The slot epoch (ia_m3_abi.h kEpochAttn, moe_m3_abi.h kEpochMoe) is a 32-bit count of the layer
// calls the slot has served; a plan must be closed and re-created before a slot has served 2^32
// calls. A decode step makes layers / pool calls per slot: 17 at 68 layers and the default pool
// of 4.
#include "ia_m3_abi.h"
#include "moe_m3_abi.h"

namespace m3batch {
namespace slot {

constexpr size_t kAlign = 4096;
__host__ __device__ constexpr size_t align_up(size_t x) {
  return (x + kAlign - 1) / kAlign * kAlign;
}
constexpr size_t kIaArenaBytes = m3ia::arena::kArenaBytes;
constexpr size_t kMoeArenaBytes = m3moe::arena::kArenaBytes;
constexpr size_t kPanelBytes = align_up(size_t(kNCap) * m3ia::kH * sizeof(float));
constexpr size_t kControlBytes = 4096;

constexpr size_t kIaMain = 0;
constexpr size_t kIaTail = kIaMain + kIaArenaBytes;
constexpr size_t kMoe = kIaTail + kIaArenaBytes;
constexpr size_t kPanel = kMoe + kMoeArenaBytes;
constexpr size_t kControl = kPanel + kPanelBytes;
constexpr size_t kSlotBytes = kControl + kControlBytes;

constexpr size_t kPanelBarrier = 0;
constexpr size_t kPubTicket = 32;
constexpr size_t kAck = 3200;
__host__ __device__ constexpr size_t ack_off(int peer) { return kAck + size_t(peer) * 4; }

// Pool sizes: below kPoolMin a call could reuse a slot while a kernel of the slot's previous
// call still runs (ia_m3_abi.h, "Launch order"); kMaxLayers bounds a call's layer list.
constexpr int kPoolMin = 3;
constexpr int kPoolDefault = 4;
constexpr int kMaxLayers = 256;

__host__ __device__ constexpr int slot_of(int layer, int pool) { return layer % pool; }
__host__ __device__ constexpr size_t slot_off(int layer, int pool) {
  return size_t(slot_of(layer, pool)) * kSlotBytes;
}

static_assert(kIaArenaBytes % kAlign == 0 && kMoeArenaBytes % kAlign == 0 &&
                  kPanelBytes % kAlign == 0 && kSlotBytes % kAlign == 0,
              "the parts of a slot keep page alignment");
static_assert(kPubTicket >= kPanelBarrier + 4 && kAck >= kPubTicket + 4 &&
                  ack_off(kWorld - 1) + 4 <= kControlBytes,
              "control page words");
static_assert(kPanelBytes == size_t(kNCap) * m3ia::kH * 4 && kPanelBytes == 14680064,
              "the panel region holds one FP32 row per token of the layout");
static_assert(kMoe == 701341696 && kPanel == 941862912 && kControl == 956542976 &&
                  kSlotBytes == 956547072,
              "the slot layout of kNCap = 512");
} // namespace slot
} // namespace m3batch
