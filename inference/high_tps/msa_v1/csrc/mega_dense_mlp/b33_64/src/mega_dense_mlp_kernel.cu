#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/device.cuh"
#include "src/mega_dense_mlp_kernel.hpp"

namespace DENSE_NS::kernels {
namespace {

// The call's layout. Each rank orders the call's tokens with its own group first (its local token
// order): the own group's rows at [0, rows), then the other group's at [rp, rp + other)
// (split_parts, layout.hpp: uniform parts with rp = rows, or own/other parts with rp = 2 po and a
// gap of at most 8 never-written rows). Part j holds the local rows [part_first(j), part_first(j) +
// part_size(j)); its tokens are contiguous from part_first(j) (an own/other part holds rows of one
// group only, a uniform part may hold the last own rows and the first other rows). A part reads
// (TMA boxes span its whole size) the other group's rows, which the exchange writes in the call,
// only when it waits for the exchange; its rows past its tokens are gap rows, rows past the call's
// tokens or out of bounds. The packed input, the intermediate and the FC1/FC2 parts use the local
// order; the combine addresses rows of a group. FC1 (FC2) streams through slots1 (slots2) ring
// slots of slot1 (slot2) bytes: as many as the ring holds for the CTA's part (window), at most
// kMaxSlots1 (kMaxSlots2).
struct Layout {
  int n[GROUPS], group, rows, other, po, pt, rp, slots1, slot1, slots2, slot2;
  __device__ int first(int g) const { return g == group ? 0 : rp; }
  __device__ int part_size(int j) const { return j < 2 ? po : pt; }
  __device__ int part_first(int j) const { return j < 2 ? j * po : 2 * po + (j - 2) * pt; }
  // The part's tokens: its rows of the own group and of the other group.
  __device__ int part_tokens(int j) const {
    int const lo = part_first(j), hi = lo + part_size(j);
    return max(0, min(hi, rows) - lo) + max(0, min(hi, rp + other) - max(lo, rp));
  }
  // Whether the part's rows (its box) include rows of the own group / of the other group.
  __device__ bool reads_own(int j) const { return part_first(j) < rows; }
  __device__ bool reads_other(int j) const {
    return part_first(j) < rp + other && part_first(j) + part_size(j) > rp;
  }
};
// FC2 runs both parts' tokens of a window in one MMA (N = 2 part <= 256, the A tile read once a K32
// step); its B scales are two 128-row panels in consecutive TMEM column quads (rows 0..127, then
// 128..255), and part 2 p + 1's accumulator columns follow part 2 p's (at column part).
static_assert(2 * NP <= 256);
__device__ __forceinline__ Layout layout_of(Args const &a) {
  Layout l;
  l.n[0] = a.requests[0];
  l.n[1] = a.requests[1];
  l.group = a.rank / GROUP_RANKS;
  l.rows = Q * l.n[l.group];
  l.other = Q * l.n[l.group ^ 1];
  split_parts(l.rows, l.other, l.po, l.pt, l.rp);
  int const u = int(blockIdx.x), fc1_part = u % kParts, window = (u % kParts) / kClusterCtas;
  l.slots1 = slots1_of(l.part_size(fc1_part));
  l.slot1 = slot1_bytes(l.part_size(fc1_part));
  l.slots2 = slots2_of(l.part_size(2 * window));
  l.slot2 = slot2_bytes(l.part_size(2 * window));
  return l;
}
__device__ __forceinline__ uint8_t *slot1(uint8_t *smem, Layout const &l, int s) {
  return smem + kRing + s * l.slot1;
}
__device__ __forceinline__ uint8_t *slot2(uint8_t *smem, Layout const &l, int s) {
  return smem + kRing + s * l.slot2;
}

// ----- entry: this group's rows to MXFP8 (eight values a lane, four lanes a group), local and peer
// arena ----- Warp w of CTA u packs tasks u * 8 + w + k * kPackWarps (task = row x 256-value
// segment); a group of up to 32 requests is one batch of kPackBatch tasks a warp, whose loads are
// issued before the CTA's setup.
constexpr int kPackSegment = 256, kPackSegments = H / kPackSegment;
constexpr int kPackWarps = kGrid * (kConsumers / 32);
constexpr int kPackBatch = (Q * 32 * kPackSegments + kPackWarps - 1) / kPackWarps;
static_assert(kPackBatch == 6);

__device__ __forceinline__ void pack_load(Args const &a, int rows, int task0, int lane,
                                          uint4 (&raw)[kPackBatch]) {
#pragma unroll
  for (int b = 0; b < kPackBatch; ++b) {
    int const task = task0 + b * kPackWarps;
    raw[b] = make_uint4(0u, 0u, 0u, 0u);
    if (task < rows * kPackSegments) {
      int const i = task / kPackSegments, column = (task % kPackSegments) * kPackSegment + 8 * lane;
      raw[b] = load_nc(a.post_attention_norm + size_t(i) * H + column);
    }
  }
}

// A task's row segment goes to the partner rank as sealed 64-bit elements (layout.hpp kXRecv: row i
// of this rank's group, the lane's eight codes as element 32 seg + lane, the segment's eight scales
// as element kXCodeElems + seg). The exchange runs in kXChunks K chunks: every scale element and
// the codes of chunk 0 first, the codes of the later chunks, in order, once the local pack is
// published.
constexpr int kXChunkSegs = kPackSegments / kXChunks;
static_assert(kXChunkSegs * kXChunks == kPackSegments);
__device__ __forceinline__ int chunk_of(int task) { return task % kPackSegments / kXChunkSegs; }
__device__ __forceinline__ uint8_t *peer_row(uint8_t *peer, int task, int parity) {
  return peer + kXRecv + size_t(parity) * kXParityBytes +
         size_t(task / kPackSegments) * kXRowElems * 8;
}
__device__ __forceinline__ void pack_peer_codes(uint8_t *peer, int task, int lane, uint64_t codes,
                                                int parity) {
  store_sealed64(peer_row(peer, task, parity) + size_t((task % kPackSegments) * 32 + lane) * 8,
                 codes);
}
// Called by every lane of the warp (the scale element is gathered across the lanes).
__device__ __forceinline__ void pack_peer_scales(uint8_t *peer, int task, int lane, uint32_t scale,
                                                 int parity) {
  // The segment's eight scales (lane 4 j holds group j's) as one element (never all 0xFF: codes are
  // at most 254).
  uint32_t const mine = (lane & 3) == 0 ? scale << (8 * ((lane >> 2) & 3)) : 0u;
  uint32_t const lo = __reduce_or_sync(0xffffffffu, lane < 16 ? mine : 0u);
  uint32_t const hi = __reduce_or_sync(0xffffffffu, lane >= 16 ? mine : 0u);
  if (lane == 0)
    store_sealed64(peer_row(peer, task, parity) + size_t(kXCodeElems + task % kPackSegments) * 8,
                   uint64_t(lo) | (uint64_t(hi) << 32));
}

// The local rows are published (GPU scope: this rank's own token parts start FC1 without waiting
// for the NVLink copies) by producer warp 3 (publish_pack); the peer copies are sealed elements,
// decoded by the partner rank. parity: the call generation's parity (the input buffer of this call,
// local and on the partner rank).
__device__ void pack_input(Args const &a, Layout const &l, int tid, uint4 (&raw)[kPackBatch],
                           int parity) {
  int const warp = tid >> 5, lane = tid & 31;
  uint8_t *const local = own_arena(a), *const peer = a.arena[a.rank ^ GROUP_RANKS];
  int const total = l.rows * kPackSegments, task_first = int(blockIdx.x) * (kConsumers / 32) + warp;
  uint64_t
      late[kPackBatch]; // the second K half's codes of the last batch, sent after the local publish
  int task_last = -1;
#pragma unroll 1
  for (int task0 = task_first; task0 < total; task0 += kPackBatch * kPackWarps) {
    if (task_last >=
        0) { // past a group of 32 requests: the previous batch's late codes, the next batch's loads
#pragma unroll 1
      for (int c = 1; c < kXChunks; ++c)
#pragma unroll
        for (int b = 0; b < kPackBatch; ++b) {
          int const task = task_last + b * kPackWarps;
          if (task < total && chunk_of(task) == c)
            pack_peer_codes(peer, task, lane, late[b], parity);
        }
      pack_load(a, l.rows, task0, lane, raw);
    }
#pragma unroll
    for (int b = 0; b < kPackBatch; ++b) {
      int const task = task0 + b * kPackWarps;
      if (task >= total)
        break;
      int const i = task / kPackSegments, column = (task % kPackSegments) * kPackSegment + 8 * lane;
      uint32_t const w[4] = {raw[b].x, raw[b].y, raw[b].z, raw[b].w};
      float v[8];
      int ordered = -1; // as the warp-wide group amax: -1 only when every value of the group is NaN
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        v[2 * k] = m3::from_bits((w[k] & 0xffffu) << 16);
        v[2 * k + 1] = m3::from_bits(w[k] & 0xffff0000u);
      }
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        int const magnitude = __float_as_int(fabsf(v[k]));
        ordered = max(ordered, magnitude > 0x7f800000 ? -1 : magnitude);
      }
      ordered = max(ordered, __shfl_xor_sync(0xffffffffu, ordered, 1));
      ordered = max(ordered, __shfl_xor_sync(0xffffffffu, ordered, 2));
      uint8_t const scale = m3::ue8m0_up(__int_as_float(ordered) * (1.f / 448.f));
      float const inverse = m3::input_inv_scale(scale);
      // Two values a conversion (cvt.rn.satfinite.e4m3x2: the second operand to the low byte), the
      // same rounding as m3::to_e4m3 value by value.
      uint32_t pairs[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint16_t pair;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;"
            : "=h"(pair)
            : "f"(v[2 * k + 1] * inverse), "f"(v[2 * k] * inverse));
        pairs[k] = pair;
      }
      uint32_t const lo = pairs[0] | (pairs[1] << 16), hi = pairs[2] | (pairs[3] << 16);
      // Eight 0xFF codes (whose complement is zero) are sent, and kept locally, with the first
      // code's sign flipped: a NaN either way.
      uint64_t value = uint64_t(lo) | (uint64_t(hi) << 32);
      value = value == ~0ull ? value ^ 0x80ull : value;
      // The partner's copy first (the exchange is on the call's critical path: the scales and the
      // first K half's codes now), then the local one.
      pack_peer_scales(peer, task, lane, scale, parity);
      if (chunk_of(task) == 0)
        pack_peer_codes(peer, task, lane, value, parity);
      late[b] = value;
      size_t const token = size_t(l.first(l.group) + i);
      *reinterpret_cast<uint64_t *>(local + kInput + parity * kInputBytes + token * H + column) =
          value;
      if ((lane & 3) == 0)
        local[kInputScale + parity * kInputScaleBytes + token * (H / 32) + column / 32] = scale;
    }
    task_last = task0;
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  pack_local_arrive();
  if (task_last >= 0) {
#pragma unroll 1
    for (int c = 1; c < kXChunks; ++c)
#pragma unroll
      for (int b = 0; b < kPackBatch; ++b) {
        int const task = task_last + b * kPackWarps;
        if (task < total && chunk_of(task) == c)
          pack_peer_codes(peer, task, lane, late[b], parity);
      }
  }
}

// Producer warp 3: publishes the CTA's local pack once every consumer arrived after its local
// stores.
__device__ void publish_pack(Args const &a, Layout const &l, int ptid) {
  pack_local_wait();
  if (ptid == 96) {
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    add_relaxed_gpu(line(own_arena(a), kInputCount, kFlagStride * l.group), 1u);
  }
}

// Producer warps 1..3 of every CTA (dw = warp - 1): this CTA's share of the partner rank's input
// rows (tasks = row of the partner's group x 256-value segment, strided over the kGrid x
// kDecodeWarps warps), in kXChunks phases: chunk c's codes (phase 0 also every scale element). Each
// lane polls its code element of every task of the phase, lane b also task b's scale element, until
// nonzero and decodes it into the packed input (local order: after this rank's group's rows); after
// each phase the CTA's decoded elements are published (counter c of kXDecoded, GPU scope) and then
// zeroed back.
constexpr int kDecodeWarps = 3, kDecodeBatch = 15;
static_assert(kDecodeBatch * kGrid * kDecodeWarps >= kGroupRows * kPackSegments &&
              kDecodeBatch < 31);
__device__ void decode_input(Args const &a, Layout const &l, int dw, int lane, int parity) {
  uint8_t *const arena = own_arena(a);
  uint8_t *const recv = arena + kXRecv + size_t(parity) * kXParityBytes;
  int const total = l.other * kPackSegments, task0 = int(blockIdx.x) * kDecodeWarps + dw;
  constexpr int kStride = kGrid * kDecodeWarps;
  // Bit b: this lane's code element of task b; bit 31: the scale element of task `lane` (decoded in
  // phase 0).
  uint32_t all = 0;
#pragma unroll
  for (int b = 0; b < kDecodeBatch; ++b)
    if (task0 + b * kStride < total)
      all |= 1u << b;
  if (lane < kDecodeBatch && task0 + lane * kStride < total)
    all |= 1u << 31;
  // One lane first waits for the warp's first scale element, so that the whole batch polls only
  // once the rows arrive.
  if (lane == 0 && (all & 1u)) {
    while (load_sealed64(recv + (size_t(task0 / kPackSegments) * kXRowElems + kXCodeElems +
                                 task0 % kPackSegments) *
                                    8) == 0)
      __nanosleep(64);
  }
  __syncwarp();
#pragma unroll 1
  for (int phase = 0; phase < kXChunks; ++phase) {
    uint32_t mask = phase == 0
                        ? 1u << 31
                        : 0u; // this phase's elements: chunk `phase` codes (phase 0: the scales)
#pragma unroll
    for (int b = 0; b < kDecodeBatch; ++b)
      if (chunk_of(task0 + b * kStride) == phase)
        mask |= 1u << b;
    uint32_t pending = all & mask;
    while (pending) {
      uint64_t v[kDecodeBatch], w = 0;
#pragma unroll
      for (int b = 0; b < kDecodeBatch; ++b)
        if (pending >> b & 1u) {
          int const task = task0 + b * kStride, i = task / kPackSegments,
                    seg = task % kPackSegments;
          v[b] = load_sealed64(recv + (size_t(i) * kXRowElems + seg * 32 + lane) * 8);
        }
      if (pending >> 31) {
        int const task = task0 + lane * kStride, i = task / kPackSegments,
                  seg = task % kPackSegments;
        w = load_sealed64(recv + (size_t(i) * kXRowElems + kXCodeElems + seg) * 8);
      }
#pragma unroll
      for (int b = 0; b < kDecodeBatch; ++b)
        if ((pending >> b & 1u) && v[b] != 0) {
          int const task = task0 + b * kStride, i = task / kPackSegments,
                    seg = task % kPackSegments;
          size_t const token =
              size_t(l.rp + i); // local order: the partner's group after this rank's (and the gap)
          *reinterpret_cast<uint64_t *>(arena + kInput + parity * kInputBytes + token * H +
                                        seg * kPackSegment + 8 * lane) = ~v[b];
          pending &= ~(1u << b);
        }
      if ((pending >> 31) && w != 0) {
        int const task = task0 + lane * kStride, i = task / kPackSegments,
                  seg = task % kPackSegments;
        size_t const token = size_t(l.rp + i);
        *reinterpret_cast<uint64_t *>(arena + kInputScale + parity * kInputScaleBytes +
                                      token * (H / 32) + seg * (kPackSegment / 32)) = ~w;
        pending &= ~(1u << 31);
      }
      if (pending)
        __nanosleep(64);
    }
    // The decoded elements are read by the FC1 TMA (async proxy); bar.sync orders every decoder's
    // writes before the release.
    asm volatile("fence.proxy.async.global;" ::: "memory");
    decode_sync();
    if (dw == 0 && lane == 0)
      add_release_gpu(line(arena, kXDecoded, kFlagStride * phase), 1u);
    // The phase's elements zeroed back once published (their next write is two calls later,
    // layout.hpp): the zero-backs are not on the path to the release.
    uint32_t const done = all & mask;
#pragma unroll
    for (int b = 0; b < kDecodeBatch; ++b)
      if (done >> b & 1u) {
        int const task = task0 + b * kStride, i = task / kPackSegments, seg = task % kPackSegments;
        clear_sealed64(recv + (size_t(i) * kXRowElems + seg * 32 + lane) * 8);
      }
    if (done >> 31) {
      int const task = task0 + lane * kStride, i = task / kPackSegments, seg = task % kPackSegments;
      clear_sealed64(recv + (size_t(i) * kXRowElems + kXCodeElems + seg) * 8);
    }
  }
}

// The combine work of CTA u: slice u % kSlices of tile 4 (u / kSlices) + rank % 4 (reduced here)
// and of the band's three other tiles (copied from their reducers).
struct Slice {
  int band, index, lo, hi;
};
__device__ __forceinline__ Slice slice_of(Layout const &l) {
  Slice s;
  s.band = int(blockIdx.x) / kSlices;
  s.index = int(blockIdx.x) % kSlices;
  int const rows = (l.rows + kSlices - 1) / kSlices;
  s.lo = min(l.rows, s.index * rows);
  s.hi = min(l.rows, s.lo + rows);
  return s;
}

// After the pack (its hidden loads retired): L2 prefetch of this call's operands that the CTA
// streams later (its sixth of the FC1 block, its third of the FC2 tile's scales) and of the
// residual rows it reduces. Its third of the FC2 tile's weights follows once the CTA's FC1 stream
// is issued (prefetch_fc2), so that it does not compete with the FC1 weights for HBM while FC1
// runs.
__device__ void prefetch_operands(Args const &a, Layout const &l, int tid, int block, int part,
                                  int tile, int pair) {
  int const warp = tid >> 5, lane = tid & 31;
  constexpr uint32_t kChunk = 2048;
  constexpr size_t kFc1Share = size_t(64) * H / kParts, kFc2Share = size_t(kTileRows) * I / kPairs;
  static_assert(kFc1Share == 32 * kChunk && kFc2Share == 32 * kChunk);
  if (warp == 1 || warp == 2) {
    size_t const row = size_t(warp == 1 ? 64 * block : I + 64 * block);
    prefetch_l2(a.fc1 + row * H + part * kFc1Share + lane * kChunk, kChunk);
  } else if (warp == 4) {
    constexpr uint32_t kScaleShare = kTileRows * (I / 32) / kPairs;
    if (lane == 0)
      prefetch_l2(a.fc2_sf + size_t(kTileRows) * tile * (I / 32) + pair * kScaleShare, kScaleShare);
  } else if (warp == 5) {
    Slice const s = slice_of(l);
    int const reduce_tile = GROUP_RANKS * s.band + a.rank % GROUP_RANKS;
    for (int i = s.lo + lane; i < s.hi; i += 32)
      prefetch_l2(a.attention_residual + size_t(i) * H + kTileRows * reduce_tile, kTileRows * 2);
  }
}

// The packed rows part j reads: its own group's rows after the local pack, without the cross-rank
// exchange; the other group's rows after every CTA decoded its share of their scales and chunk 0's
// codes (the producer waits for each later chunk's counter before its first double page of that
// chunk). A part without rows of either group (it reads only rows past the call's tokens) waits for
// the local pack. Returns whether the part reads the other group's rows.
__device__ __forceinline__ bool wait_input(Args const &a, Layout const &l, int part,
                                           uint32_t generation) {
  bool const other = l.reads_other(part);
  if (l.reads_own(part) || !other) // released at GPU scope by this rank's CTAs (publish_pack)
    wait_gpu(line(own_arena(a), kInputCount, kFlagStride * l.group), uint32_t(kGrid) * generation);
  if (other) // the scales and chunk 0's codes
    wait_gpu(line(own_arena(a), kXDecoded, 0), uint32_t(kGrid) * generation);
  return other;
}

// Producer warp 0 lane 0, once its FC1 stream is issued: L2 prefetch of the CTA's third of its FC2
// tile's weights (consumed by FC2 later in this call).
__device__ __forceinline__ void prefetch_fc2(Args const &a, int tile, int pair) {
  constexpr uint32_t kPiece = 8192;
  constexpr size_t kFc2Share = size_t(kTileRows) * I / kPairs;
  static_assert(kFc2Share % kPiece == 0);
#pragma unroll 1
  for (int c = 0; c < int(kFc2Share / kPiece); ++c)
    prefetch_l2(a.fc2 + size_t(kTileRows) * tile * I + pair * kFc2Share + c * kPiece, kPiece);
}

// ===== FC1: block b = u / 6 (64 channels), token part j = u % 6, full K (48 pages in 24 K256
// double pages) ===== Producer warp 0 lane 0: the block's raw weight-scale rows (one TMA into the
// staging area), then the double pages' weights and inputs through the ring (operands only, each
// CTA its own: no cluster coupling in FC1). The weights of the ring's first use do not depend on
// the call's inputs: they are issued before the exchange completes (first use of every slot: no
// empty wait); each slot's full phase also expects this CTA's two input pages. Once the part's
// packed rows are ready and the weight rows were read, the part's raw input-scale rows replace them
// in the staging area.
constexpr int kFc1Doubles = kFc1Pages / 2;
__device__ void produce_fc1(KernelArgs const &k, Layout const &l, uint8_t *smem, int ptid,
                            int block, int part, int tile, int pair, uint32_t generation) {
  uint32_t const full = smem_address(smem + kBarFull), empty = smem_address(smem + kBarEmpty);
  if (ptid == 0) {
    int const p = l.part_size(part), slots = l.slots1, early = early_slots1_of(p),
              rows = l.part_first(part);
    CUtensorMap const *const input = &k.maps.map[part < 2 ? InputValue : InputValueO];
    int const parity = int(generation & 1u); // this call's input buffer
    uint32_t const bytes = uint32_t(l.slot1), raw1 = smem_address(smem + kBarRaw1);
    expect_bytes(raw1, kScaleRows);
    tma_load_2d(smem + kRaw, &k.maps.map[Fc1Scale], 0, 64 * block, raw1);
    tma_load_2d(smem + kRaw + 64 * (H / 32), &k.maps.map[Fc1Scale], 0, I + 64 * block, raw1);
    // The slots below the staging area: their weights before the exchange.
#pragma unroll 1
    for (int d = 0; d < early; ++d) {
      expect_bytes(full + 8 * d, bytes);
      tma_load_5d(slot1(smem, l, d), &k.maps.map[Fc1Value], 0, 0, 0, block, 2 * d, full + 8 * d);
    }
    // Double page d reads K segment d: chunk d / kXChunkSegs of the exchange. Chunks [0, ready) are
    // decoded.
    int ready = wait_input(k.a, l, part, generation) ? 1 : kXChunks;
    auto ensure = [&](int d) {
      while (ready <= d / kXChunkSegs) {
        wait_gpu(line(own_arena(k.a), kXDecoded, kFlagStride * ready),
                 uint32_t(kGrid) * generation);
        ++ready;
      }
    };
    wait_bar(smem_address(smem + kBarRaw1Read), 0);
    expect_bytes(smem_address(smem + kBarRawX), p * (H / 32));
    tma_load_3d(smem + kRaw, &k.maps.map[part < 2 ? InputScale : InputScaleO], 0, rows, parity,
                smem_address(smem + kBarRawX));
#pragma unroll 1
    for (int d = 0; d < early; ++d) {
      ensure(d);
      tma_load_4d(slot1(smem, l, d) + 2 * kPage1, input, 0, rows, 2 * d, parity, full + 8 * d);
    }
    // The slots over the staging area (first use: no empty wait) once the inputs' scale rows were
    // read.
    if (early < slots) {
      wait_bar(smem_address(smem + kBarRawXRead), 0);
#pragma unroll 1
      for (int d = early; d < slots; ++d) {
        expect_bytes(full + 8 * d, bytes);
        tma_load_5d(slot1(smem, l, d), &k.maps.map[Fc1Value], 0, 0, 0, block, 2 * d, full + 8 * d);
        ensure(d);
        tma_load_4d(slot1(smem, l, d) + 2 * kPage1, input, 0, rows, 2 * d, parity, full + 8 * d);
      }
    }
    int s = 0, use = 1;
    static_assert(kFc1Doubles == kPackSegments, "double page d reads K segment d");
#pragma unroll 1
    for (int d = slots; d < kFc1Doubles; ++d) {
      ensure(d);
      wait_bar(empty + 8 * s, (use & 1) ^ 1);
      expect_bytes(full + 8 * s, bytes);
      tma_load_5d(slot1(smem, l, s), &k.maps.map[Fc1Value], 0, 0, 0, block, 2 * d, full + 8 * s);
      tma_load_4d(slot1(smem, l, s) + 2 * kPage1, input, 0, rows, 2 * d, parity, full + 8 * s);
      if (++s == slots) {
        s = 0;
        ++use;
      }
    }
    prefetch_fc2(k.a, tile, pair);
  }
  __syncwarp();
}

// Consumer warps 4..7 (TMEM lane quadrant q = warp % 4): every FC1 page's scale words written once
// to TMEM, as the native 32x128b panel replicated to the four lane quadrants (lane 32 q + i, column
// 4 p + j: page p's word of row i + 32 j), from the staged raw rows: first the weights'
// (kBarRaw1Read frees the staging area), then the part's tokens' (zero past the part's tokens);
// pages [16 g, 16 g + 16) are published by kBarScales + 8 g (one arrival a warp).
__device__ void build_fc1_scales(Layout const &l, uint8_t *smem, uint32_t tmem, int tid, int part) {
  int const lane = tid & 31;
  uint32_t const lanes = tmem + (uint32_t((tid >> 5) & 3) << 21);
  uint8_t const *const raw = smem + kRaw;
  constexpr int kQuads = kFc1Pages / 4, kGroupQuads = 4;
  wait_bar(smem_address(smem + kBarRaw1), 0);
#pragma unroll 1
  for (int g = 0; g < kQuads / kGroupQuads; ++g) {
    uint4 v[kGroupQuads][4];
#pragma unroll
    for (int c = 0; c < kGroupQuads; ++c)
#pragma unroll
      for (int j = 0; j < 4;
           ++j) // row i + 32 j of the M128 tile: 64 gate rows, then the matching up rows
        v[c][j] = *reinterpret_cast<uint4 const *>(raw + (lane + 32 * j) * (H / 32) +
                                                   16 * (kGroupQuads * g + c));
#pragma unroll
    for (int c = 0; c < kGroupQuads; ++c)
      store_scales16(lanes + kSfa1 + 16 * (kGroupQuads * g + c), v[c]);
  }
  // The TMA that kBarRaw1Read releases (the inputs' raw scale rows) overwrites the staged rows read
  // above through the generic proxy: the cross-proxy fence orders those reads before its
  // async-proxy writes (this CTA's shared memory, written by this CTA's TMA).
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarRaw1Read));
  wait_bar(smem_address(smem + kBarRawX), 0);
  int const n = l.part_tokens(part);
  // The inputs' panels: the first quad published as soon as it is in TMEM (the first MMAs after the
  // exchange wait for one quad), then every other quad's staged rows read and stored before one
  // wait, so that the staging area (under the FC1 ring's last slot) is released early.
#pragma unroll 1
  for (int q = 0; q < kQuads; ++q) {
    uint4 v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) // row i + 32 j of the B tile: the part's token i + 32 j
      v[j] = lane + 32 * j < n
                 ? *reinterpret_cast<uint4 const *>(raw + (lane + 32 * j) * (H / 32) + 16 * q)
                 : make_uint4(0u, 0u, 0u, 0u);
    store_scales16(lanes + kSfb1 + 16 * q, v);
    if (q == 0) {
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0)
        arrive_bar(smem_address(smem + kBarScales));
    }
  }
  // Every staged input-scale row was read (its values were consumed by the stores above): the FC1
  // ring's slots over the staging area may be filled. When the FC1 ring has slots over the staging
  // area, their TMA writes (released below) overwrite the rows read above through the generic
  // proxy: a cross-proxy fence orders those reads before them. Otherwise the next async writes
  // there are FC2's, after fc1_activate's fence.
  if (early_slots1_of(l.part_size(part)) < l.slots1)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    arrive_bar(smem_address(smem + kBarRawXRead));
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
#pragma unroll 1
    for (int q = 1; q < kQuads; ++q)
      arrive_bar(smem_address(smem + kBarScales + 8 * q));
}

__device__ void issue_fc1(Layout const &l, uint8_t *smem, uint32_t tmem, int part) {
  uint32_t const full = smem_address(smem + kBarFull), empty = smem_address(smem + kBarEmpty);
  int const slots = l.slots1, p = l.part_size(part);
  int s = 0, use = 0;
#pragma unroll 1
  for (int d = 0; d < kFc1Doubles; ++d) {
    if (d % 2 == 0)
      wait_bar(smem_address(smem + kBarScales + 8 * (d / 2)), 0);
    wait_bar(full + 8 * s, use & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint8_t *const slot = slot1(smem, l, s);
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int const page = 2 * d + h;
      uint64_t const ad = value_desc(slot + h * kPage1),
                     bd = value_desc(slot + 2 * kPage1 + h * p * 128);
      uint32_t const sfa = tmem + kSfa1 + 4 * page, sfb = tmem + kSfb1 + 4 * page;
#pragma unroll
      for (int kk = 0; kk < 4; ++kk) {
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8(tmem + kAcc1, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word, sfb | word,
                 page != 0 || kk != 0, uint32_t(kk), p);
      }
    }
    tc_commit(empty + 8 * s);
    if (++s == slots) {
      s = 0;
      ++use;
    }
  }
  tc_commit(smem_address(smem + kBarDone1));
  // Done1's phase also needs this thread's release: the bridge (fc1_bridge) overlays the ring's
  // first slots with generic writes after Done1, and each fill's TMA writes were observed complete
  // above (its full phase; the implicit generic-async proxy fence makes them visible to the generic
  // proxy).
  arrive_bar(smem_address(smem + kBarDone1));
}

// The FC1 accumulator (lanes 0..63 the gate rows, 64..127 the up rows, columns the part's tokens)
// to the bridge by the consumer warps (TMEM lane quadrant q = warp % 4, the quadrant's two warps
// taking alternate 8-column chunks), in two batches of at most four chunks a warp (each batch's
// TMEM loads in flight before one wait).
__device__ void fc1_bridge(Layout const &l, uint8_t *smem, uint32_t tmem, int tid, int part) {
  int const n = l.part_tokens(part), p = l.part_size(part), stride = bridge_stride(p);
  int const warp = tid >> 5, q = warp & 3, lane = tid & 31, half = warp >> 2, row = 32 * q + lane;
  float *const bridge = reinterpret_cast<float *>(smem + kBridge); // [128 rows][stride]
  // Done1 for every part, one without tokens included: the mid_ready publish that follows
  // (fc1_activate) lets the cluster peer multicast FC2's intermediate into this CTA's ring, which
  // this CTA's FC1 MMAs read until Done1. Done1's phase includes the FC1 issuer's release
  // (issue_fc1), which orders the ring's TMA writes it observed before the bridge's generic writes
  // below.
  wait_bar(smem_address(smem + kBarDone1), 0);
  if (n > 0) {
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    constexpr int kBatch = 4; // chunks of 8 columns a warp a batch: NP / 16 chunks a warp in all
    static_assert(NP / 16 == 2 * kBatch);
#pragma unroll 1
    for (int b = 0; b < 2; ++b) {
      float v[kBatch][8];
#pragma unroll
      for (int k = 0; k < kBatch; ++k)
        if (half * 8 + 16 * (kBatch * b + k) < p)
          load_acc8(tmem + (uint32_t(q) << 21) + kAcc1 + half * 8 + 16 * (kBatch * b + k), v[k]);
      // The bridge overlays FC1 ring slots that the MMAs read through the async proxy (complete:
      // Done1): the cross-proxy fence orders those reads before the generic bridge writes, in the
      // shadow of the TMEM loads.
      if (b == 0)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int k = 0; k < kBatch; ++k) {
        int const c = half * 8 + 16 * (kBatch * b + k);
        if (c < p) {
          *reinterpret_cast<float4 *>(bridge + row * stride + c) =
              make_float4(v[k][0], v[k][1], v[k][2], v[k][3]);
          *reinterpret_cast<float4 *>(bridge + row * stride + c + 4) =
              make_float4(v[k][4], v[k][5], v[k][6], v[k][7]);
        }
      }
    }
    // FC2's accumulator may reuse these TMEM columns: its MMAs follow the next CTA barrier
    // (fc1_activate).
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  }
}

// Every warp of the CTA (the producers join once FC1's last page is issued): each token's two
// 32-channel groups activated and quantized from the bridge, then the part's intermediate published
// (mid_ready). Warp w takes token quads w, w + 12, ...; lane j channel 64 b + 32 g + j of group g =
// 0, 1, the quad's four tokens of its gate and up rows read as one 16-byte chunk each: eight
// independent activation/quantization chains, no branch around them (a quad's tokens past the part
// are computed from the bridge's padding columns and not stored).
constexpr int kAllWarps = kThreads / 32;
__device__ void fc1_activate(Args const &a, Layout const &l, uint8_t *smem, int tid, int block,
                             int part, uint32_t generation) {
  all_sync(); // the bridge is complete
  int const n = l.part_tokens(part), stride = bridge_stride(l.part_size(part)), warp = tid >> 5,
            lane = tid & 31;
  float const *const bridge = reinterpret_cast<float const *>(smem + kBridge);
  uint8_t *const arena = own_arena(a);
  int const first = l.part_first(part), quads = (n + 3) / 4;
#pragma unroll 1
  for (int qd = warp; qd < quads; qd += kAllWarps) {
    int const t0 = 4 * qd;
    float4 gv[2], uv[2];
#pragma unroll
    for (int g = 0; g < 2; ++g) {
      gv[g] = *reinterpret_cast<float4 const *>(bridge + (32 * g + lane) * stride + t0);
      uv[g] = *reinterpret_cast<float4 const *>(bridge + (64 + 32 * g + lane) * stride + t0);
    }
    uint8_t code[4][2], scale[4][2];
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
      for (int g = 0; g < 2; ++g) {
        float const gate = j == 0 ? gv[g].x : j == 1 ? gv[g].y : j == 2 ? gv[g].z : gv[g].w;
        float const up = j == 0 ? uv[g].x : j == 1 ? uv[g].y : j == 2 ? uv[g].z : uv[g].w;
        quantize_group(activation_paired(gate, up), code[j][g], scale[j][g]);
      }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      int const t = t0 + j;
      if (t < n) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          arena[kMid + size_t(first + t) * I + 64 * block + 32 * g + lane] = code[j][g];
          if (lane == 0)
            arena[kMidScale + size_t(first + t) * (I / 32) + 2 * block + g] = scale[j][g];
        }
      }
    }
  }
  // Generic-proxy accesses before the async proxy's: the intermediate (global memory, read by FC2's
  // TMA) and the bridge (shared memory, overwritten by this CTA's FC2 TMA loads and by the cluster
  // peer's multicast).
  asm volatile("fence.proxy.async;" ::: "memory");
  all_sync();
  if (tid == 0) {
    // tag_of the generation; its readers (this rank's FC2 producers) run in the same call: the next
    // call's kernel starts after this one completed.
    store_release_gpu(line(arena, kMidReady, kFlagStride * (block * kParts + part)),
                      tag_of(generation));
    arrive_bar(smem_address(smem + kBarBridge));
  }
}

// ===== FC2: tile t = u / 3 (128 rows), token parts 2 p and 2 p + 1 (p = u % 3), full K (12 panels)
// ===== Producer warp 0 lane 0: the tile's raw weight-scale rows (one TMA into the staging area),
// then the weight and intermediate panels through the ring (operands only). The weight panels of
// the ring's first use do not depend on the intermediate: they are issued once FC1 retired and the
// bridge was read, before the mid_ready wait (first use of every slot: no empty wait); each slot's
// full phase also expects the pair's intermediate panel. After every mid_ready: the pair's raw
// intermediate-scale rows, then panel q's intermediate fetched by cluster CTA q % 2 (both CTAs own
// the same token-part pair, after their own mid_ready wait, which covers the peer's FC1 part: the
// peer's ring and bridge are free) and multicast to both; a slot's empty phase completes once both
// CTAs' MMAs released it.
__device__ void produce_fc2(KernelArgs const &k, Layout const &l, uint8_t *smem, int ptid, int tile,
                            int pair, uint32_t generation) {
  Args const &a = k.a;
  uint32_t const full = smem_address(smem + kBarFull2), empty = smem_address(smem + kBarEmpty2);
  uint32_t const empty_odd = smem_address(smem + kBarEmpty2Odd);
  int const p = l.part_size(2 * pair), first = l.part_first(2 * pair), slots = l.slots2;
  uint32_t const bytes = uint32_t(kPanel2 + 2 * p * 128);
  CUtensorMap const *const mid = &k.maps.map[pair == 0 ? MidValue : MidValueO];
  wait_bar(smem_address(smem + kBarDone1), 0);
  wait_bar(smem_address(smem + kBarBridge), 0);
  if (ptid == 0) {
    expect_bytes(smem_address(smem + kBarRaw2), kTileRows * (I / 32));
    tma_load_2d(smem + kRaw, &k.maps.map[Fc2Scale], 0, kTileRows * tile,
                smem_address(smem + kBarRaw2));
#pragma unroll 1
    for (int panel = 0; panel < slots; ++panel) {
      expect_bytes(full + 8 * panel, bytes);
      tma_load_3d_ef(slot2(smem, l, panel), &k.maps.map[Fc2Value], 0, kTileRows * tile, panel,
                     full + 8 * panel);
    }
  }
  if (ptid < 2 * kBlocks)
    wait_tag_gpu(
        line(own_arena(a), kMidReady, kFlagStride * ((ptid / 2) * kParts + 2 * pair + (ptid & 1))),
        tag_of(generation));
  producer_sync();
  if (ptid == 0) {
    expect_bytes(smem_address(smem + kBarRawX2), 2 * p * (I / 32));
    tma_load_2d(smem + kRaw2X, &k.maps.map[pair == 0 ? MidScale : MidScaleO], 0, first,
                smem_address(smem + kBarRawX2));
    int const crank = int(blockIdx.x) % kClusterCtas;
#pragma unroll 1
    for (int panel = 0; panel < slots; ++panel)
      if (panel % kClusterCtas == crank)
        tma_load_3d_multicast(slot2(smem, l, panel) + kPanel2, mid, 0, first, panel,
                              full + 8 * panel, kClusterMask);
    int s = 0, use = 1;
#pragma unroll 1
    for (int panel = slots; panel < kFc2Panels; ++panel) {
      // The release of the slot's previous use u - 1: kBarEmpty2 (u - 1 even) or kBarEmpty2Odd,
      // phase (u - 1) / 2.
      wait_bar(((use - 1) & 1 ? empty_odd : empty) + 8 * s, uint32_t(((use - 1) >> 1) & 1));
      expect_bytes(full + 8 * s, bytes);
      tma_load_3d_ef(slot2(smem, l, s), &k.maps.map[Fc2Value], 0, kTileRows * tile, panel,
                     full + 8 * s);
      if (panel % kClusterCtas == crank)
        tma_load_3d_multicast(slot2(smem, l, s) + kPanel2, mid, 0, first, panel, full + 8 * s,
                              kClusterMask);
      if (++s == slots) {
        s = 0;
        ++use;
      }
    }
    // Tail: every slot's last release by both CTAs, so that no peer arrival on this CTA's barriers
    // (and no multicast of this CTA) is outstanding past this point. The last use u is released on
    // the barrier of its parity as its phase u / 2; that barrier's earlier phase (use u - 2) was
    // observed before a refill above, so a parity wait on its last phase is exact.
#pragma unroll 1
    for (int slot = 0; slot < slots; ++slot) {
      int const last = (kFc2Panels - 1 - slot) / slots;
      wait_bar((last & 1 ? empty_odd : empty) + 8 * slot, uint32_t((last >> 1) & 1));
    }
    // The FC1 ring likewise: each slot's last release (the commit of its last MMAs), so that no
    // arrive-on of this CTA's MMAs on the FC1 ring's barriers is outstanding at exit. The FC1
    // refills waited every earlier phase in order, so a parity wait on the last one is exact.
#pragma unroll 1
    for (int slot = 0; slot < l.slots1; ++slot)
      wait_bar(smem_address(smem + kBarEmpty + 8 * slot),
               ((kFc1Doubles - 1 - slot) / l.slots1) & 1);
  }
  __syncwarp();
}

// Consumer warps 4..7 (TMEM lane quadrant q = warp % 4): every FC2 panel's scale words written once
// to TMEM from the staged raw rows, once FC1's MMAs retired (their TMEM columns are free): the
// tile's weights' first, then the pair's intermediate's (B rows 0..127 and 128..255: part 2 p's
// tokens, then part 2 p + 1's; zero past the pair's tokens). One kBarScales2 arrival a warp.
__device__ void build_fc2_scales(Layout const &l, uint8_t *smem, uint32_t tmem, int tid, int pair) {
  int const lane = tid & 31;
  uint32_t const lanes = tmem + (uint32_t((tid >> 5) & 3) << 21);
  constexpr int kQuads = kFc2Panels / 4;
  wait_bar(smem_address(smem + kBarDone1), 0);
  wait_bar(smem_address(smem + kBarRaw2), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  {
    uint8_t const *const raw = smem + kRaw;
    uint4 v[kQuads][4];
#pragma unroll
    for (int c = 0; c < kQuads; ++c)
#pragma unroll
      for (int j = 0; j < 4; ++j)
        v[c][j] = *reinterpret_cast<uint4 const *>(raw + (lane + 32 * j) * (I / 32) + 16 * c);
#pragma unroll
    for (int c = 0; c < kQuads; ++c)
      store_scales16(lanes + kSfa2 + 16 * c, v[c]);
  }
  wait_bar(smem_address(smem + kBarRawX2), 0);
  {
    int const n = l.part_tokens(2 * pair) + l.part_tokens(2 * pair + 1);
    uint8_t const *const raw = smem + kRaw2X;
    // Four panels at a time, each quad published as soon as it is in TMEM (with the weights' panels
    // written above).
#pragma unroll 1
    for (int c = 0; c < kQuads; ++c) {
      uint4 x[4], y[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        int const r = lane + 32 * j;
        x[j] = r < n ? *reinterpret_cast<uint4 const *>(raw + r * (I / 32) + 16 * c)
                     : make_uint4(0u, 0u, 0u, 0u);
        y[j] = 128 + r < n ? *reinterpret_cast<uint4 const *>(raw + (128 + r) * (I / 32) + 16 * c)
                           : make_uint4(0u, 0u, 0u, 0u);
      }
      store_scales32(lanes + kSfb2 + 32 * c, x, y);
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      __syncwarp();
      if (lane == 0)
        arrive_bar(smem_address(smem + kBarScales2 + 8 * c));
    }
  }
}

__device__ void issue_fc2(Layout const &l, uint8_t *smem, uint32_t tmem, int pair) {
  uint32_t const full = smem_address(smem + kBarFull2), empty = smem_address(smem + kBarEmpty2);
  uint32_t const empty_odd = smem_address(smem + kBarEmpty2Odd);
  int const n0 = l.part_tokens(2 * pair), slots = l.slots2;
  int s = 0, use = 0;
#pragma unroll 1
  for (int panel = 0; panel < kFc2Panels; ++panel) {
    if (panel % 4 == 0)
      wait_bar(smem_address(smem + kBarScales2 + 8 * (panel / 4)), 0);
    // Cluster-scope acquire: the peer CTA's multicast copies complete this barrier with a
    // cluster-scope release.
    asm volatile(
        "{ .reg .pred done; again: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "done,[%0],%1; @!done bra again; }" ::"r"(full + 8 * s),
        "r"(uint32_t(use & 1))
        : "memory");
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint64_t const ad = value_desc(slot2(smem, l, s)), bd = value_desc(slot2(smem, l, s) + kPanel2);
    uint32_t const sfa = tmem + kSfa2 + 4 * panel, sfb = tmem + kSfb2 + 8 * panel;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t const word = uint32_t(kk) << 30;
      // Both parts' 2 part rows (contiguous in the slot) in one MMA, their scales in the two B
      // panels.
      if (n0 > 0)
        mma_mxf8(tmem + kAcc2, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word, sfb | word,
                 panel != 0 || kk != 0, uint32_t(kk), 2 * l.part_size(2 * pair));
    }
    // Both CTAs of the pair refill the slot's intermediate (multicast): release it on both, on the
    // barrier of the use's parity (kBarEmpty2 or kBarEmpty2Odd, layout.hpp).
    tc_commit_multicast((use & 1 ? empty_odd : empty) + 8 * s, kClusterMask);
    if (++s == slots) {
      s = 0;
      ++use;
    }
  }
  tc_commit(smem_address(smem + kBarDone2));
  // Done2's phase also needs this thread's release: the stage (fc2_epilogue) overlays the ring's
  // first slots with generic writes after Done2, and each panel's TMA writes (this CTA's loads and
  // the cluster's multicasts) were observed complete above (its full phase, cluster scope; the
  // implicit generic-async proxy fence makes them visible to the generic proxy).
  arrive_bar(smem_address(smem + kBarDone2));
}

// The partial vector (parity, tile, sender rank, row i of the group, vector v) in the tile's
// reducing rank's arena.
__device__ __forceinline__ size_t partial_vec(int parity, int tile, int sender, int i, int v) {
  return kCombine + size_t(parity) * kPartialBytes +
         (((size_t(tile / GROUP_RANKS) * WORLD + sender) * kGroupRows + i) * kRowVecs + v) * 16;
}

// One 16-token chunk of a half's FC2 accumulator (16 columns, this thread's row): staged as BF16,
// then once the half's 128 rows are staged (its named barrier) its tokens' vectors are pushed to
// the reducing ranks.
__device__ __forceinline__ void fc2_push_chunk(Args const &a, Layout const &l, uint16_t *stage,
                                               int row, int h, int p, int first, int c, int tokens,
                                               int reducer_index, int tile, int parity,
                                               float const (&lo)[8], float const (&hi)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    stage[(h * p + c + i) * kTileRows + row] = uint16_t(bf16x2_rn(lo[i], lo[i]) & 0xffffu);
    stage[(h * p + c + 8 + i) * kTileRows + row] = uint16_t(bf16x2_rn(hi[i], hi[i]) & 0xffffu);
  }
  asm volatile("bar.sync %0, 128;" ::"r"(7 + h) : "memory"); // the chunk's 128 rows are staged
#pragma unroll 1
  for (int task = row; task < tokens * kRowVecs; task += kTileRows) {
    int const local = h * p + c + task / kRowVecs, vec = task % kRowVecs, tok = first + local;
    int const g = tok >= l.rp ? l.group ^ 1 : l.group,
              i = tok - l.first(g); // local order: own group first
    uint4 const x = *reinterpret_cast<uint4 const *>(stage + local * kTileRows + 8 * vec);
    store_sealed(a.arena[GROUP_RANKS * g + reducer_index] +
                     partial_vec(parity, tile, a.rank, i, vec),
                 uint64_t(x.x) | (uint64_t(x.y) << 32), uint64_t(x.z) | (uint64_t(x.w) << 32));
  }
}

// The FC2 accumulators to this rank's BF16 partial of the pair's tokens (warps 0..3 the first
// part, 4..7 the second), pushed to the tile's reducing rank of each token's group as sealed 64-bit
// elements (layout.hpp; no counter, fence or flag), 16-byte vectors of eight values.
__device__ void fc2_epilogue(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                             int tile, int pair, uint32_t generation) {
  int const p = l.part_size(2 * pair), first = l.part_first(2 * pair);
  int const n = l.part_tokens(2 * pair) + l.part_tokens(2 * pair + 1);
  uint16_t *const stage = reinterpret_cast<uint16_t *>(smem + kStage); // [2 NP tokens][128 rows]
  // Each half (warps 4 h .. 4 h + 3: the tile's 128 rows of part 2 p + h) drains its part's
  // accumulator 16 tokens at a time and pushes those tokens' vectors as soon as its 128 rows are
  // staged (its own named barrier), so the NVLink push starts while the rest of the accumulator is
  // still being drained.
  int const row = tid & (kTileRows - 1), h = tid >> 7, count = min(p, n - h * p);
  int const reducer_index = tile % GROUP_RANKS, parity = int(generation & 1u);
  if (count > 0) {
    wait_bar(smem_address(smem + kBarDone2), 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint32_t const columns = tmem + (uint32_t((tid >> 5) & 3) << 21) + kAcc2 + uint32_t(h * p);
    // Two 16-column chunks a step, double-buffered: the next chunk's TMEM loads are in flight while
    // this one is staged and pushed (tcgen05.wait::ld waits for every load issued before it, so
    // each wait comes before the next chunk's loads are issued).
    float v0[8], v1[8], w0[8], w1[8];
    load_acc8(columns, v0);
    load_acc8(columns + 8, v1);
    // The stage overlays FC2 ring slots that this CTA's MMAs read through the async proxy
    // (complete: Done2): the cross-proxy fence orders those reads before the generic stage writes,
    // in the shadow of the TMEM loads.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll 1
    for (int c = 0; c < count; c += 32) {
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (c + 16 < count) {
        load_acc8(columns + c + 16, w0);
        load_acc8(columns + c + 24, w1);
      }
      fc2_push_chunk(a, l, stage, row, h, p, first, c, min(16, count - c), reducer_index, tile,
                     parity, v0, v1);
      if (c + 16 >= count)
        break;
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      if (c + 32 < count) {
        load_acc8(columns + c + 32, v0);
        load_acc8(columns + c + 40, v1);
      }
      fc2_push_chunk(a, l, stage, row, h, p, first, c + 16, min(16, count - c - 16), reducer_index,
                     tile, parity, w0, w1);
    }
  }
  // The combine uses no shared memory.
}

// The TP8 combine of this CTA's slice: on this rank, tile 4 band + rank % 4 is reduced in rank
// order with the residual once all WORLD x kPairs partials arrived, written to the output and
// pushed to the group's three other ranks; the band's three other tiles arrive from their reducers
// and are copied to the output.
constexpr int kReduceBatch = 2, kCopyBatch = 5;
constexpr int kSliceRows =
    (kGroupRows + kSlices - 1) / kSlices; // the rows of a slice of a group of up to 32 requests
constexpr int kSliceTasks = kSliceRows * kRowVecs; // a slice's vectors
static_assert(kReduceBatch * kConsumers >= kSliceTasks);
static_assert(kCopyBatch * kConsumers >= (GROUP_RANKS - 1) * kSliceTasks);

// The reduced vector (parity, tile, row i of the group, vector v) in an arena.
__device__ __forceinline__ size_t result_vec(int parity, int tile, int i, int v) {
  return kResult + size_t(parity) * kResultBytes +
         ((size_t(tile) * kGroupRows + i) * kRowVecs + v) * 16;
}

// The TP8 combine of this CTA's slice: on this rank, tile 4 band + rank % 4 is reduced in rank
// order with the residual once all WORLD x kPairs partials arrived and written to the output; each
// reduced vector goes to the group's three other ranks as sealed elements; the band's three other
// tiles arrive the same way from their reducers and each vector is copied to the output as soon as
// both its elements are nonzero. Every consumed vector is zeroed back (layout.hpp).
__device__ void combine(Args const &a, Layout const &l, uint8_t *smem, int tid,
                        uint32_t generation) {
  Slice const s = slice_of(l);
  int const index = a.rank % GROUP_RANKS, rows = s.hi - s.lo, tasks = rows * kRowVecs;
  int const tile = GROUP_RANKS * s.band + index, parity = int(generation & 1u);
  uint8_t *const arena = own_arena(a);
  // A slice of a group of up to 32 requests is at most kReduceBatch vectors a thread; their
  // residual values (a call input) are loaded first, then each vector's eight partials are polled
  // until all their elements are nonzero.
  uint4 residual[kReduceBatch];
#pragma unroll
  for (int b = 0; b < kReduceBatch; ++b) {
    int const task = tid + b * kConsumers;
    if (task < tasks) {
      int const i = s.lo + task / kRowVecs, v = task % kRowVecs;
      residual[b] = __ldg(reinterpret_cast<uint4 const *>(a.attention_residual + size_t(i) * H +
                                                          size_t(kTileRows) * tile + 8 * v));
    }
  }
  // One thread per sender rank first waits for that rank's first vector of the slice, so that the
  // others poll only once the partials are arriving.
  if (rows > 0 && tid < WORLD) {
    uint64_t x, y;
    for (load_sealed(arena + partial_vec(parity, tile, tid, s.lo, 0), x, y); x == 0 || y == 0;
         load_sealed(arena + partial_vec(parity, tile, tid, s.lo, 0), x, y))
      __nanosleep(32);
  }
  consumer_sync();
  // Both vectors of a thread polled together (all their loads in flight); each vector is reduced as
  // soon as its eight partials are complete (its residual and result pushes do not wait for the
  // thread's other vector).
  uint32_t reducing = 0;
#pragma unroll
  for (int b = 0; b < kReduceBatch; ++b)
    if (tid + b * kConsumers < tasks)
      reducing |= 1u << b;
  while (reducing) {
    uint64_t piece[kReduceBatch][WORLD][2];
#pragma unroll
    for (int b = 0; b < kReduceBatch; ++b)
      if (reducing >> b & 1u) {
        int const task = tid + b * kConsumers, i = s.lo + task / kRowVecs, v = task % kRowVecs;
#pragma unroll
        for (int q = 0; q < WORLD; ++q)
          load_sealed(arena + partial_vec(parity, tile, q, i, v), piece[b][q][0], piece[b][q][1]);
      }
#pragma unroll
    for (int b = 0; b < kReduceBatch; ++b) {
      if (!(reducing >> b & 1u))
        continue;
      bool ready = true;
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        ready = ready && piece[b][q][0] != 0 && piece[b][q][1] != 0;
      if (!ready)
        continue;
      int const task = tid + b * kConsumers, i = s.lo + task / kRowVecs, v = task % kRowVecs;
      uint32_t const res[4] = {residual[b].x, residual[b].y, residual[b].z, residual[b].w};
      uint32_t result[4];
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        uint32_t bits[WORLD];
#pragma unroll
        for (int q = 0; q < WORLD; ++q)
          bits[q] = uint32_t(~piece[b][q][k >> 1] >> (32 * (k & 1)));
        result[k] = reduce_pair(bits, m3::bf16(uint16_t(res[k] & 0xffffu)),
                                m3::bf16(uint16_t(res[k] >> 16)));
      }
      uint64_t const x = sendable(uint64_t(result[0]) | (uint64_t(result[1]) << 32));
      uint64_t const y = sendable(uint64_t(result[2]) | (uint64_t(result[3]) << 32));
      size_t const offset = result_vec(parity, tile, i, v);
#pragma unroll
      for (int d = 1; d < GROUP_RANKS; ++d)
        store_sealed(a.arena[GROUP_RANKS * l.group + (index + d) % GROUP_RANKS] + offset, x, y);
      *reinterpret_cast<uint4 *>(a.out + size_t(i) * H + size_t(kTileRows) * tile + 8 * v) =
          make_uint4(uint32_t(x), uint32_t(x >> 32), uint32_t(y), uint32_t(y >> 32));
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        clear_sealed(arena + partial_vec(parity, tile, q, i, v));
      reducing &= ~(1u << b);
    }
    if (reducing)
      __nanosleep(64);
  }
  // The band's other tiles, reduced by the group's other three ranks: each vector is polled until
  // both its elements are nonzero, then copied and zeroed back. One thread per source first waits
  // for the source's first vector, so that the others poll only once the source is writing.
  int const copies = (GROUP_RANKS - 1) * tasks;
  if (rows > 0 && tid < GROUP_RANKS - 1) {
    int const t = GROUP_RANKS * s.band + (index + 1 + tid) % GROUP_RANKS;
    uint8_t const *const probe = arena + result_vec(parity, t, s.lo, 0);
    uint64_t x, y;
    for (load_sealed(probe, x, y); x == 0 || y == 0; load_sealed(probe, x, y))
      __nanosleep(32);
  }
  consumer_sync();
  uint32_t pending = 0;
#pragma unroll
  for (int b = 0; b < kCopyBatch; ++b)
    if (tid + b * kConsumers < copies)
      pending |= 1u << b;
  while (pending) {
    uint64_t v[kCopyBatch][2];
#pragma unroll
    for (int b = 0; b < kCopyBatch; ++b)
      if (pending >> b & 1u) {
        int const task = tid + b * kConsumers, j = task / tasks, rv = task % tasks;
        int const t = GROUP_RANKS * s.band + (index + 1 + j) % GROUP_RANKS;
        load_sealed(arena + result_vec(parity, t, s.lo + rv / kRowVecs, rv % kRowVecs), v[b][0],
                    v[b][1]);
      }
#pragma unroll
    for (int b = 0; b < kCopyBatch; ++b)
      if ((pending >> b & 1u) && v[b][0] != 0 && v[b][1] != 0) {
        int const task = tid + b * kConsumers, j = task / tasks, rv = task % tasks;
        int const t = GROUP_RANKS * s.band + (index + 1 + j) % GROUP_RANKS,
                  i = s.lo + rv / kRowVecs;
        uint64_t const x = ~v[b][0], y = ~v[b][1];
        *reinterpret_cast<uint4 *>(a.out + size_t(i) * H + size_t(kTileRows) * t +
                                   8 * (rv % kRowVecs)) =
            make_uint4(uint32_t(x), uint32_t(x >> 32), uint32_t(y), uint32_t(y >> 32));
        clear_sealed(arena + result_vec(parity, t, i, rv % kRowVecs));
        pending &= ~(1u << b);
      }
    if (pending)
      __nanosleep(64);
  }
}

} // namespace

__global__ __launch_bounds__(kThreads,
                             1) void dense_mlp_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), u = int(blockIdx.x);
  int const block = u / kParts, part = u % kParts;
  int const tile = kClusterCtas * (u / kParts) + u % kClusterCtas,
            pair = (u % kParts) / kClusterCtas;
  Layout const l = layout_of(a);
  // The pack depends on nothing of the CTA's setup and the setup on nothing of the pack: the
  // consumers issue their hidden loads, arrive on the cluster barrier, pack (producer warp 3
  // publishes it) and wait on the barrier only then; producer thread 0 initializes the barriers and
  // producer warp 1 allocates the TMEM, then they arrive and wait, so the producers' rings start
  // filling while the consumers still pack. The barrier (arrive.release / wait.acquire, every
  // thread of both CTAs of the pair) orders the barrier initialization, the TMEM address and the
  // generation before every use, in this CTA and in the cluster peer.
  constexpr int kTmemWarp = 1; // producer warp 1 allocates and frees the TMEM
  if (tid < kConsumers) {
    uint4 packed[kPackBatch];
    pack_load(a, l.rows, u * (kConsumers / 32) + (tid >> 5), tid & 31, packed);
    cluster_arrive();
    // The CTA's generation line was written by this CTA at the end of the previous call (kernel
    // boundary).
    int const parity = int((load_relaxed_gpu(line(own_arena(a), kGenerations, u)) + 1u) & 1u);
    pack_input(a, l, tid, packed, parity);
    prefetch_operands(a, l, tid, block, part, tile, pair);
    cluster_wait();
  } else {
    int const ptid = tid - kConsumers;
    if (ptid == 0) {
      prefetch_map(&k.maps.map[Fc1Value]);
      prefetch_map(&k.maps.map[InputValue]);
      prefetch_map(&k.maps.map[Fc2Value]);
      prefetch_map(&k.maps.map[MidValue]);
      prefetch_map(&k.maps.map[Fc1Scale]);
      prefetch_map(&k.maps.map[InputScale]);
      prefetch_map(&k.maps.map[Fc2Scale]);
      prefetch_map(&k.maps.map[MidScale]);
      prefetch_map(&k.maps.map[InputValueO]);
      prefetch_map(&k.maps.map[InputScaleO]);
      prefetch_map(&k.maps.map[MidValueO]);
      prefetch_map(&k.maps.map[MidScaleO]);
      for (int s = 0; s < kMaxSlots1; ++s) {
        init_bar(smem_address(smem + kBarFull + 8 * s), 1);  // the transfers (their expect arrival)
        init_bar(smem_address(smem + kBarEmpty + 8 * s), 1); // this CTA's MMAs (no FC1 multicast)
      }
      for (int s = 0; s < kMaxSlots2; ++s) {
        init_bar(smem_address(smem + kBarFull2 + 8 * s), 1);
        init_bar(smem_address(smem + kBarEmpty2 + 8 * s),
                 kClusterCtas); // a slot's even uses (both CTAs)
        init_bar(smem_address(smem + kBarEmpty2Odd + 8 * s), kClusterCtas); // its odd uses
      }
      init_bar(smem_address(smem + kBarDone1),
               2); // this CTA's FC1 MMAs (commit), the FC1 issuer's release
      init_bar(smem_address(smem + kBarDone2),
               2); // this CTA's FC2 MMAs (commit), the FC2 issuer's release
      init_bar(smem_address(smem + kBarBridge), 1);
      init_bar(smem_address(smem + kBarRaw1), 1);
      init_bar(smem_address(smem + kBarRaw1Read), 4); // consumer warps 4..7
      init_bar(smem_address(smem + kBarRawX), 1);
      init_bar(smem_address(smem + kBarRaw2), 1);
      init_bar(smem_address(smem + kBarRawX2), 1);
      init_bar(smem_address(smem + kBarRawXRead), 4); // consumer warps 4..7
      for (int g = 0; g < kFc1Pages / 4; ++g)
        init_bar(smem_address(smem + kBarScales + 8 * g), 4); // consumer warps 4..7
      for (int g = 0; g < kFc2Panels / 4; ++g)
        init_bar(smem_address(smem + kBarScales2 + 8 * g), 4); // consumer warps 4..7
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) =
          load_relaxed_gpu(line(own_arena(a), kGenerations, u)) + 1u;
    } else if (ptid >= 32 * kTmemWarp && ptid < 32 * (kTmemWarp + 1)) {
      tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
      tmem_relinquish();
    }
    __syncwarp();
    asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
    cluster_arrive();
    if (ptid >= 96)
      publish_pack(a, l, ptid);
    cluster_wait();
  }
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const generation = *reinterpret_cast<uint32_t const *>(smem + kGenerationSlot);
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers;
    if (ptid >= 32)
      decode_input(a, l, (ptid >> 5) - 1, ptid & 31, int(generation & 1u));
    produce_fc1(k, l, smem, ptid, block, part, tile, pair, generation);
    fc1_activate(a, l, smem, tid, block, part, generation);
    produce_fc2(k, l, smem, ptid, tile, pair, generation);
  } else {
    if (tid < 32) {
      if (elect_one())
        issue_fc1(l, smem, tmem, part);
      __syncwarp();
    } else if (tid >= 128) {
      build_fc1_scales(l, smem, tmem, tid, part);
    }
    fc1_bridge(l, smem, tmem, tid, part);
    fc1_activate(a, l, smem, tid, block, part, generation);
    if (tid < 32) {
      if (elect_one())
        issue_fc2(l, smem, tmem, pair);
      __syncwarp();
    } else if (tid >= 128) {
      build_fc2_scales(l, smem, tmem, tid, pair);
    }
    fc2_epilogue(a, l, smem, tmem, tid, tile, pair, generation);
    combine(a, l, smem, tid, generation);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid >= kConsumers + 32 * kTmemWarp && tid < kConsumers + 32 * (kTmemWarp + 1))
    tmem_free(tmem, kTmemColumns);
  if (tid == 0)
    *line(own_arena(a), kGenerations, u) = generation;
}

namespace {
CUresult encode(CUtensorMap *map, int rank, void const *pointer, uint64_t const *dims,
                uint64_t const *strides, uint32_t const *box,
                CUtensorMapSwizzle swizzle = CU_TENSOR_MAP_SWIZZLE_128B) {
  uint32_t const step[5] = {1, 1, 1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void *>(pointer), dims, strides, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
} // namespace

cudaError_t encode_maps(Args const &a, Maps *maps) {
  CUresult status = CUDA_SUCCESS;
  auto check = [&](CUresult result) {
    if (status == CUDA_SUCCESS)
      status = result;
  };
  uint8_t const *arena = a.arena[a.rank];
  // The contract domain: at most 32 requests a group (the combine's kGroupRows rows a group).
  if (Q * a.requests[0] > kGroupRows || Q * a.requests[1] > kGroupRows)
    return cudaErrorInvalidValue;
  // This rank's part sizes (split_parts, layout.hpp): parts 0 and 1 of po rows, parts 2..5 of pt
  // rows.
  int const group = a.rank / GROUP_RANKS;
  int const own_rows = Q * a.requests[group], other_rows = Q * a.requests[group ^ 1];
  int own_part = 0, other_part = 0, other_first = 0;
  split_parts(own_rows, other_rows, own_part, other_part, other_first);
  uint32_t const po = uint32_t(own_part), pt = uint32_t(other_part);
  if (po < 8 || po > uint32_t(NP) || pt < 8 || pt > uint32_t(NP) || other_first + other_rows > TCAP)
    return cudaErrorInvalidValue;
  {
    // FC1: per K256 double page, a block's 64 gate rows then its 64 up rows of each K128 page (2 x
    // 16 KiB, SW128).
    uint64_t dims[5] = {128, 64, 2, uint64_t(kBlocks), uint64_t(H / 128)};
    uint64_t strides[4] = {uint64_t(H), uint64_t(H) * I, uint64_t(64) * H, 128};
    uint32_t box[5] = {128, 64, 2, 1, 2};
    check(encode(&maps->map[Fc1Value], 5, a.fc1, dims, strides, box));
  }
  for (int other = 0; other < 2; ++other) {
    // The call tokens' MXFP8 input: a part's rows (po or pt) of two K128 pages per box (rows past
    // the capacity read as zeros), of the parity buffer selected by the last coordinate.
    uint64_t dims[4] = {128, uint64_t(TCAP), uint64_t(H / 128), 2};
    uint64_t strides[3] = {uint64_t(H), 128, uint64_t(kInputBytes)};
    uint32_t box[4] = {128, other ? pt : po, 2, 1};
    check(encode(&maps->map[other ? InputValueO : InputValue], 4, arena + kInput, dims, strides,
                 box));
  }
  {
    // FC2: one K128 panel of a tile's 128 rows (16 KiB).
    uint64_t dims[3] = {128, uint64_t(H), uint64_t(I / 128)}, strides[2] = {uint64_t(I), 128};
    uint32_t box[3] = {128, uint32_t(kTileRows), 1};
    check(encode(&maps->map[Fc2Value], 3, a.fc2, dims, strides, box));
  }
  for (int other = 0; other < 2; ++other) {
    // The intermediate: the rows of a window (a pair of parts) of one K128 panel.
    uint64_t dims[3] = {128, uint64_t(TCAP), uint64_t(I / 128)}, strides[2] = {uint64_t(I), 128};
    uint32_t box[3] = {128, 2 * (other ? pt : po), 1};
    check(encode(&maps->map[other ? MidValueO : MidValue], 3, arena + kMid, dims, strides, box));
  }
  // Raw (unswizzled) scale rows: 64 FC1 weight rows, a part's input rows, a tile's 128 FC2 weight
  // rows, a pair of parts' intermediate rows.
  auto rows = [&](MapId id, void const *pointer, uint64_t width, uint64_t height,
                  uint32_t box_rows) {
    uint64_t dims[2] = {width, height}, strides[1] = {width};
    uint32_t box[2] = {uint32_t(width), box_rows};
    check(encode(&maps->map[id], 2, pointer, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_NONE));
  };
  rows(Fc1Scale, a.fc1_sf, H / 32, 2 * I, 64);
  for (int other = 0; other < 2; ++other) {
    // A part's raw input-scale rows of the parity buffer selected by the last coordinate.
    uint64_t dims[3] = {H / 32, uint64_t(TCAP), 2},
             strides[2] = {H / 32, uint64_t(kInputScaleBytes)};
    uint32_t box[3] = {H / 32, other ? pt : po, 1};
    check(encode(&maps->map[other ? InputScaleO : InputScale], 3, arena + kInputScale, dims,
                 strides, box, CU_TENSOR_MAP_SWIZZLE_NONE));
  }
  rows(Fc2Scale, a.fc2_sf, I / 32, H, kTileRows);
  rows(MidScale, arena + kMidScale, I / 32, TCAP, 2 * po);
  rows(MidScaleO, arena + kMidScale, I / 32, TCAP, 2 * pt);
  return status == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status = cudaFuncSetAttribute(
      dense_mlp_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dense_mlp_kernel, kThreads,
                                                         kSmemBytes);
  if (status != cudaSuccess)
    return status;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kClusterCtas;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int clusters = 0;
  if ((status = cudaOccupancyMaxActiveClusters(&clusters, dense_mlp_kernel, &config)) !=
      cudaSuccess)
    return status;
  *resident_ctas = properties.cooperativeLaunch
                       ? std::min(per_sm * properties.multiProcessorCount, clusters * kClusterCtas)
                       : 0;
  return cudaSuccess;
}

cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attributes[2]{};
  attributes[0].id = cudaLaunchAttributeCooperative;
  attributes[0].val.cooperative = 1;
  attributes[1].id = cudaLaunchAttributeClusterDimension;
  attributes[1].val.clusterDim.x = kClusterCtas;
  attributes[1].val.clusterDim.y = 1;
  attributes[1].val.clusterDim.z = 1;
  config.attrs = attributes;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, dense_mlp_kernel, arguments);
}
} // namespace DENSE_NS::kernels
