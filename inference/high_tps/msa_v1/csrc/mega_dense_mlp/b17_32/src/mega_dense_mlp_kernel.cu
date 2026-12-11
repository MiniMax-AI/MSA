#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/common/device.cuh"
#include "src/mega_dense_mlp_kernel.hpp"

namespace DENSE_NS::kernels {
namespace {

// The call's layout: tokens of group g start at first(g); part j holds tokens [j part, j part +
// part) of the call (part a multiple of 8, the last part possibly short or empty).
struct Layout {
  int n[GROUPS], tokens, part, group, rows;
  __device__ int first(int g) const { return g ? Q * n[0] : 0; }
  __device__ int part_tokens(int j) const { return max(0, min(part, tokens - j * part)); }
};
__device__ __forceinline__ Layout layout_of(Args const &a) {
  Layout l;
  l.n[0] = a.requests[0];
  l.n[1] = a.requests[1];
  l.tokens = Q * (l.n[0] + l.n[1]);
  l.part = part_size(l.tokens);
  l.group = a.rank / GROUP_RANKS;
  l.rows = Q * l.n[l.group];
  return l;
}
constexpr int kPanelWarps = kProducers / 32 - 1; // producer warps 1..3 build the TMEM scale panels
__device__ __forceinline__ uint8_t *slot1(uint8_t *smem, int s) {
  return smem + kRing + s * kSlot1Bytes;
}
__device__ __forceinline__ uint8_t *slot2(uint8_t *smem, int s) {
  return smem + kRing + s * kSlot2Bytes;
}

// ----- entry: this group's rows to MXFP8 (sixteen values a lane, two lanes a group) -----
// The local arena gets plain rows (this rank's FC1 reads them by TMA after a GPU-scope counter);
// the peer rank gets tagged records of the segment's 512 values and sixteen scales (staged per warp
// in shared memory: one 32-byte record of 28 payload bytes a lane) in its staging area (no fence,
// no remote counter), which it unpacks itself. Up to kPackDepth tasks of a warp have their hidden
// loads in flight together; the first batch is issued before the CTA's prologue barrier. A warp's
// task is 512 values of a row.
constexpr int kPackDepth = 2, kSegment = 512, kSegments = H / kSegment,
              kPackStride = kGrid * (kConsumers / 32);
using PackBatch = uint4[kPackDepth][2];
__device__ __forceinline__ int pack_start(int tid) {
  return int(blockIdx.x) * (kConsumers / 32) + (tid >> 5);
}
__device__ __forceinline__ void pack_load(Args const &a, Layout const &l, int base, int lane,
                                          PackBatch &raw) {
  int const tasks = l.rows * kSegments;
#pragma unroll
  for (int d = 0; d < kPackDepth; ++d) {
    int const task = base + d * kPackStride;
    if (task < tasks) {
      int const i = task / kSegments, column = (task % kSegments) * kSegment + 16 * lane;
      uint4 const *const src =
          reinterpret_cast<uint4 const *>(a.post_attention_norm + size_t(i) * H + column);
      raw[d][0] = src[0];
      raw[d][1] = src[1];
    }
  }
}
__device__ void pack_input(Args const &a, Layout const &l, uint8_t *smem, int tid, PackBatch &batch,
                           uint32_t generation) {
  int const lane = tid & 31;
  uint8_t *const local = own_arena(a), *const peer = a.arena[a.rank ^ GROUP_RANKS];
  uint8_t *const staged =
      smem + kPackStage + (tid >> 5) * kPackStageBytes; // the segment's 528 payload bytes
  int const tasks = l.rows * kSegments;
#pragma unroll 1
  for (int base = pack_start(tid); base < tasks; base += kPackDepth * kPackStride) {
    PackBatch raw;
#pragma unroll
    for (int d = 0; d < kPackDepth; ++d) {
      raw[d][0] = batch[d][0];
      raw[d][1] = batch[d][1];
    }
    pack_load(a, l, base + kPackDepth * kPackStride, lane, batch);
#pragma unroll
    for (int d = 0; d < kPackDepth; ++d) {
      int const task = base + d * kPackStride;
      if (task >= tasks)
        break;
      int const i = task / kSegments, column = (task % kSegments) * kSegment + 16 * lane;
      uint32_t const w[8] = {raw[d][0].x, raw[d][0].y, raw[d][0].z, raw[d][0].w,
                             raw[d][1].x, raw[d][1].y, raw[d][1].z, raw[d][1].w};
      float v[16];
      int ordered = -1; // as the warp-wide group amax: -1 only when every value of the group is NaN
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        v[2 * k] = m3::from_bits((w[k] & 0xffffu) << 16);
        v[2 * k + 1] = m3::from_bits(w[k] & 0xffff0000u);
      }
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        int const magnitude = __float_as_int(fabsf(v[k]));
        ordered = max(ordered, magnitude > 0x7f800000 ? -1 : magnitude);
      }
      ordered = max(ordered, __shfl_xor_sync(0xffffffffu, ordered, 1));
      uint8_t const scale = m3::ue8m0_up(__int_as_float(ordered) * (1.f / 448.f));
      float const inverse = m3::input_inv_scale(scale);
      uint32_t q[4] = {0, 0, 0, 0};
#pragma unroll
      for (int k = 0; k < 16; ++k)
        q[k / 4] |= uint32_t(m3::to_e4m3(v[k] * inverse)) << (8 * (k % 4));
      size_t const token = size_t(l.first(l.group) + i);
      int const segment = task % kSegments;
      uint4 const out = make_uint4(q[0], q[1], q[2], q[3]);
      *reinterpret_cast<uint4 *>(local + kInput + token * H + column) = out;
      *reinterpret_cast<uint4 *>(staged + 16 * lane) = out;
      if ((lane & 1) == 0) {
        local[kInputScale + token * (H / 32) + column / 32] = scale;
        staged[kSegment + lane / 2] = scale;
      }
      __syncwarp();
      if (lane < kSegmentRecords) {
        uint32_t y[7];
#pragma unroll
        for (int j = 0; j < 7; ++j)
          y[j] = kRecordPayload * lane + 4 * j < kSegment + 16
                     ? *reinterpret_cast<uint32_t const *>(staged + kRecordPayload * lane + 4 * j)
                     : 0u;
        store_record(peer + kStageIn +
                         ((token * kSegments + segment) * kSegmentRecords + lane) * kRecordBytes,
                     y, generation);
      }
      __syncwarp();
    }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(line(local, kInputCount, l.group), 1u);
}

// The FC1 token parts holding tokens of the peer group (contiguous part indices [p0, p1)): their
// CTAs unpack the peer's staged records into kInput / kInputScale, then count; every other CTA
// counts at once.
__device__ __forceinline__ void peer_parts(Layout const &l, int &p0, int &p1) {
  int const pg = l.group ^ 1, lo = l.first(pg), hi = lo + Q * l.n[pg];
  p0 = lo / l.part;
  p1 = (hi - 1) / l.part + 1;
}
__device__ void unpack_peer(Args const &a, Layout const &l, int tid, int block, int part,
                            uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const pg = l.group ^ 1, first = l.first(pg), rows = Q * l.n[pg];
  int p0, p1;
  peer_parts(l, p0, p1);
  if (part >= p0 && part < p1) {
    int const unpackers = kBlocks * (p1 - p0), index = block * (p1 - p0) + (part - p0);
    int const records = rows * kSegments * kSegmentRecords;
    // Up to kUnpackDepth records of a thread polled together; stragglers re-polled after a short
    // back-off. Each record is cleared once unpacked.
    constexpr int kUnpackDepth =
        2; // at most 48 rows x 228 records over 24 CTAs x 256 threads: under two a thread
    int const stride = unpackers * kConsumers;
#pragma unroll 1
    for (int base = index * kConsumers + tid; base < records; base += kUnpackDepth * stride) {
      // Every round issues the thread's loads back to back and checks the tags afterwards (a slot
      // past the records reads the thread's first record and is ignored).
      uint32_t y[kUnpackDepth][7];
      while (true) {
        bool done = true;
#pragma unroll
        for (int d = 0; d < kUnpackDepth; ++d) {
          bool const valid = base + d * stride < records;
          int const r = valid ? base + d * stride : base;
          done &= load_record(arena + kStageIn +
                                  (size_t(first) * kSegments * kSegmentRecords + size_t(r)) *
                                      kRecordBytes,
                              generation, y[d]) |
                  !valid;
        }
        if (done)
          break;
        __nanosleep(32);
      }
#pragma unroll
      for (int d = 0; d < kUnpackDepth; ++d) {
        int const r = base + d * stride;
        if (r < records) {
          // Record k of a segment: payload bytes 28 k .. 28 k + 27 (values, then the sixteen
          // scales, then padding).
          int const k = r % kSegmentRecords, sr = r / kSegmentRecords;
          size_t const token = size_t(first + sr / kSegments);
          int const segment = sr % kSegments;
          uint8_t *const values = arena + kInput + token * H + segment * kSegment;
          uint8_t *const scales = arena + kInputScale + token * (H / 32) + segment * 16;
#pragma unroll
          for (int j = 0; j < 7; ++j) {
            int const byte = kRecordPayload * k + 4 * j;
            if (byte < kSegment)
              *reinterpret_cast<uint32_t *>(values + byte) = y[d][j];
            else if (byte < kSegment + 16)
              *reinterpret_cast<uint32_t *>(scales + byte - kSegment) = y[d][j];
          }
          clear_record(arena + kStageIn +
                       (size_t(first) * kSegments * kSegmentRecords + size_t(r)) * kRecordBytes);
        }
      }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    consumer_sync();
    if (tid == 0)
      add_release_gpu(line(arena, kInputCount, pg), 1u);
  } else if (tid == 0) {
    add_relaxed_gpu(line(arena, kInputCount, pg), 1u);
  }
}

// The TP8 combine runs on every CTA: this rank reduces the twelve tiles t with t % 4 == rank % 4,
// each in twelve row chunks of its group's rows. CTA u reduces chunk u % 12 of tile 4 (u / 12) +
// rank % 4 and copies the same chunk of the three tiles the group's other ranks reduce.
constexpr int kChunks = kGrid / (kTiles / GROUP_RANKS), kChunkTasks = kTileRows / 8;
static_assert(kChunks == 12 && kChunks * (kTiles / GROUP_RANKS) == kGrid);
static_assert((TCAP + kChunks - 1) / kChunks * kChunkTasks <= kThreads); // one reduce task a thread
__device__ __forceinline__ void chunk_rows(Layout const &l, int u, int &lo, int &hi) {
  int const share = (l.rows + kChunks - 1) / kChunks;
  lo = min(l.rows, (u % kChunks) * share);
  hi = min(l.rows, lo + share);
}
__device__ __forceinline__ int reduce_tile(Args const &a, int u) {
  return GROUP_RANKS * (u / kChunks) + a.rank % GROUP_RANKS;
}

// After the pack (the hidden loads are done), warp 1 hints the L2 with what this CTA streams later:
// its share of the block's FC1 pages past the first ring pass (the six part CTAs of a block take
// every sixth page), its share of the tile's FC2 panels, the tile's FC2 scale rows, and the
// residual rows of the chunk this CTA reduces.
__device__ void prefetch_call(KernelArgs const &k, Layout const &l, int lane, int block, int part,
                              int tile, int pair, int u) {
  Args const &a = k.a;
  if (lane == 0) {
#pragma unroll 1
    for (int q = kSlots1 + part; q < kFc1Pages / kSlotPages1; q += kParts)
      prefetch_tile_5d(&k.maps.map[Fc1Value], 0, 0, 0, block, kSlotPages1 * q);
#pragma unroll 1
    for (int q = pair; q < kFc2Panels / kSlotPanels2; q += kPairs)
      prefetch_tile_3d(&k.maps.map[Fc2Value], 0, kTileRows * tile, kSlotPanels2 * q);
    if (pair == 0)
      prefetch_l2(a.fc2_sf + size_t(kTileRows) * tile * (I / 32), kTileRows * (I / 32));
  }
  int lo, hi;
  chunk_rows(l, u, lo, hi);
  for (int i = lo + lane; i < hi; i += 32)
    prefetch_l2(a.attention_residual + size_t(i) * H + size_t(kTileRows) * reduce_tile(a, u),
                kTileRows * 2);
}

// The input rows of token part `part`: only the groups holding tokens of the part (a part of this
// rank's own group does not wait for the peer's exchange; rows past the call's tokens are never
// read into an output).
__device__ __forceinline__ void wait_input(Args const &a, Layout const &l, int part,
                                           uint32_t generation) {
  uint32_t const target = uint32_t(kGrid) * generation;
  int const lo = part * l.part, hi = min(l.tokens, lo + l.part);
  if (lo < l.first(1))
    wait_gpu(line(own_arena(a), kInputCount, 0), target);
  if (hi > l.first(1))
    wait_gpu(line(own_arena(a), kInputCount, 1), target);
}

// The native 32x128b scale panel of 128 rows: lane l's 16 bytes are rows l, l + 32, l + 64, l + 96.
__device__ __forceinline__ void write_panel(uint8_t *panel, int lane, uint32_t w0, uint32_t w1,
                                            uint32_t w2, uint32_t w3) {
  *reinterpret_cast<uint4 *>(panel + lane * 16) = make_uint4(w0, w1, w2, w3);
}

// ===== FC1: block b = u / 6 (64 channels), token part j = u % 6, full K (48 pages) =====
// At kernel entry (before the prologue barrier) the first producer thread initializes the FC1 ring
// barriers itself and starts the weight stream that does not depend on the call's inputs: the
// block's raw scale rows (64 gate then 64 up rows) and the first ring pass of weight pages (each
// slot's barrier expects its two pages and their input bytes; the inputs follow the input wait).
// Every other thread uses these barriers after the prologue barrier.
__device__ void fc1_stream_start(KernelArgs const &k, Layout const &l, uint8_t *smem, int block) {
  uint32_t const full = smem_address(smem + kBarFull), empty = smem_address(smem + kBarEmpty);
  uint32_t const raw1 = smem_address(smem + kBarRaw1);
  for (int s = 0; s < kSlots1; ++s) {
    init_bar(full + 8 * s, 2); // the transfers, the scale panels in shared memory
    init_bar(empty + 8 * s, 1);
  }
  init_bar(raw1, 1);
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  expect_bytes(raw1, 128 * (H / 32));
  tma_load_2d(smem + kRaw, &k.maps.map[Fc1Scale], 0, 64 * block, raw1);
  tma_load_2d(smem + kRaw + 64 * (H / 32), &k.maps.map[Fc1Scale], 0, I + 64 * block, raw1);
  uint32_t const slot_bytes = kSlotPages1 * (kPage1 + l.part * 128);
#pragma unroll 1
  for (int q = 0; q < kSlots1; ++q) {
    expect_bytes(full + 8 * q, slot_bytes);
    tma_load_5d(slot1(smem, q), &k.maps.map[Fc1Value], 0, 0, 0, block, kSlotPages1 * q,
                full + 8 * q);
  }
}

// Producer warp 0 lane 0: the raw scale rows (the block's 64 gate then 64 up weight rows; the
// part's tokens after the pack), then the weight and input pages through the ring. Warp 1: each
// page's weight and input scale panels from the raw rows, then TMEM.
__device__ void produce_fc1(KernelArgs const &k, Layout const &l, uint8_t *smem, uint32_t tmem,
                            int ptid, int block, int part, uint32_t generation) {
  uint32_t const full = smem_address(smem + kBarFull), empty = smem_address(smem + kBarEmpty);
  uint32_t const raw1 = smem_address(smem + kBarRaw1), rawx = smem_address(smem + kBarRawX);
  int const lane = ptid & 31;
  if (ptid < 32) {
    if (lane == 0) {
      // The raw scale rows and the first ring pass of weight pages were issued at kernel entry
      // (fc1_stream_start). Slot pair q holds pages 2 q and 2 q + 1: one weight box and one input
      // box each.
      uint32_t const slot_bytes = kSlotPages1 * (kPage1 + l.part * 128);
      wait_input(k.a, l, part, generation);
      expect_bytes(rawx, l.part * (H / 32));
      tma_load_2d(smem + kRawX, &k.maps.map[InputScale], 0, part * l.part, rawx);
#pragma unroll 1
      for (int q = 0; q < kSlots1; ++q)
        tma_load_3d(slot1(smem, q) + kSlotPages1 * kPage1, &k.maps.map[InputValue], 0,
                    part * l.part, kSlotPages1 * q, full + 8 * q);
#pragma unroll 1
      for (int q = kSlots1; q < kFc1Pages / kSlotPages1; ++q) {
        int const s = q % kSlots1, use = q / kSlots1;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        expect_bytes(full + 8 * s, slot_bytes);
        tma_load_5d(slot1(smem, s), &k.maps.map[Fc1Value], 0, 0, 0, block, kSlotPages1 * q,
                    full + 8 * s);
        tma_load_3d(slot1(smem, s) + kSlotPages1 * kPage1, &k.maps.map[InputValue], 0,
                    part * l.part, kSlotPages1 * q, full + 8 * s);
      }
    }
    __syncwarp();
  } else {
    // Producer warps 1..3 build the scale panels of every third slot pair in shared memory (both
    // pages' weight and input panels, one arrive a slot).
    uint8_t const *const raw = smem + kRaw, *const raw_x = smem + kRawX;
    wait_bar(raw1, 0);
#pragma unroll 1
    // Each slot always built by the same panel warp (slots 0 and 3: warp 1, slot 1: warp 2, slot 2:
    // warp 3): a warp's empty wait for a slot's use u follows its own wait for use u - 1 of that
    // slot.
    for (int q = 0; q < kFc1Pages / kSlotPages1; ++q) {
      int const s = q % kSlots1, use = q / kSlots1;
      if (s % kPanelWarps != (ptid >> 5) - 1)
        continue;
      // The two pages' four scale words of each row: 8 bytes of the raw rows (page 2 q's word, then
      // 2 q + 1's). The weight panels do not depend on the call's inputs: on the first ring pass
      // they are written while the input exchange completes.
      uint2 x[4], y[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        x[j] = *reinterpret_cast<uint2 const *>(raw + (lane + 32 * j) * (H / 32) + 8 * q);
      wait_bar(empty + 8 * s, (use & 1) ^ 1);
      // The empty phase observed that the previous use's tcgen05.cp reads of these panel bytes
      // (async proxy) completed; tcgen05 completion implies no generic-async proxy fence: order
      // those reads before the generic panel stores below.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      uint8_t *const panels = slot1(smem, s) + kSlot1Panels;
      write_panel(panels, lane, x[0].x, x[1].x, x[2].x, x[3].x);
      write_panel(panels + 1024, lane, x[0].y, x[1].y, x[2].y, x[3].y);
      wait_bar(rawx, 0);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        y[j] = lane + 32 * j < l.part
                   ? *reinterpret_cast<uint2 const *>(raw_x + (lane + 32 * j) * (H / 32) + 8 * q)
                   : make_uint2(0u, 0u);
      write_panel(panels + 512, lane, y[0].x, y[1].x, y[2].x, y[3].x);
      write_panel(panels + 1536, lane, y[0].y, y[1].y, y[2].y, y[3].y);
      // The panels are ready in shared memory; the MMA thread copies them to TMEM in order with its
      // MMAs.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (elect_one())
        arrive_bar(full + 8 * s);
      __syncwarp();
    }
  }
}

// Slot pair q: page 2 q + h's weights at h kPage1, its n input rows at 2 kPage1 + h n 128 (the
// input box packs the two pages' rows), its panels at kSlot1Panels + 1024 h; its TMEM scale columns
// are those of page % 8. Unrolled over the ring's slots: slot pair q = kSlots1 pass + s, its
// descriptors and TMEM scale columns (those of page % 8 = 2 s + h) are loop invariant.
__device__ void issue_fc1(uint8_t *smem, uint32_t tmem, int n) {
  uint32_t const full = smem_address(smem + kBarFull), empty = smem_address(smem + kBarEmpty);
  static_assert((kFc1Pages / kSlotPages1) % kSlots1 == 0 && kSlotPages1 * kSlots1 == 8);
#pragma unroll 1
  for (int pass = 0; pass < kFc1Pages / kSlotPages1 / kSlots1; ++pass) {
#pragma unroll
    for (int s = 0; s < kSlots1; ++s) {
      wait_bar(full + 8 * s, pass & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int h = 0; h < kSlotPages1; ++h) {
        uint64_t const ad = value_desc(slot1(smem, s) + h * kPage1);
        uint64_t const bd = value_desc(slot1(smem, s) + kSlotPages1 * kPage1 + h * n * 128);
        uint32_t const sfa = tmem + kSf1 + 8 * (kSlotPages1 * s + h), sfb = sfa + 4;
        uint8_t const *const panels = slot1(smem, s) + kSlot1Panels + 1024 * h;
        copy_scales(sfa, scale_desc(panels));
        copy_scales(sfb, scale_desc(panels + 512));
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t const word = uint32_t(kk) << 30;
          mma_mxf8(tmem + kAcc1, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word,
                   sfb | word, (pass | s | h | kk) != 0, uint32_t(kk), n);
        }
      }
      tc_commit(empty + 8 * s);
    }
  }
  tc_commit(smem_address(smem + kBarDone1));
}

// The FC1 accumulator (lanes 0..63 the gate rows, 64..127 the up rows, columns the part's tokens)
// to the bridge, then each token's two 32-channel groups activated and quantized.
__device__ void fc1_epilogue(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                             int block, int part, uint32_t generation) {
  int const n = l.part_tokens(part);
  int const warp = tid >> 5, q = warp & 3, lane = tid & 31;
  float *const bridge = reinterpret_cast<float *>(smem + kBridge); // [128 rows][kBridgeStride]
  if (n > 0) {
    // All twelve warps drain (the producer warps are done with the FC1 ring): warp w the lane
    // quarter w % 4, every third 8-column chunk from 8 (w / 4) (at most NP / 24 of them), in flight
    // together, one wait.
    constexpr int kChunks = NP / 24;
    static_assert(kThreads / 32 == 12 && NP % 24 == 0);
    int const set = warp >> 2;
    wait_bar(smem_address(smem + kBarDone1), 0);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // The bridge overlays FC1 ring bytes written by TMA loads and read by tcgen05.mma (async
    // proxy). Observe each FC1 slot's last full phase (already complete: the MMA thread waited on
    // it before committing kBarDone1, and no later phase is armed), then order the async-proxy
    // accesses before this thread's generic bridge stores (tcgen05 completion implies no
    // generic-async proxy fence).
    for (int s = 0; s < kSlots1; ++s)
      wait_bar(smem_address(smem + kBarFull + 8 * s),
               uint32_t((kFc1Pages / kSlotPages1 - 1 - s) / kSlots1) & 1u);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    float v[kChunks][8];
#pragma unroll
    for (int j = 0; j < kChunks; ++j)
      if (8 * set + 24 * j < l.part)
        load_acc8(tmem + (uint32_t(q) << 21) + kAcc1 + 8 * set + 24 * j, v[j]);
    asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
    for (int j = 0; j < kChunks; ++j)
      if (8 * set + 24 * j < l.part) {
#pragma unroll
        for (int i = 0; i < 8; ++i)
          bridge[(32 * q + lane) * kBridgeStride + 8 * set + 24 * j + i] = v[j][i];
      }
  }
  // All twelve warps activate and quantize (the producer warps are done with the FC1 ring).
  all_sync();
  uint8_t *const arena = own_arena(a);
  int const first = part * l.part;
  // Warp w: tokens w, w + 12, ... (four tokens in flight per step: one step for parts of up to 48
  // tokens); lane j: channel 64 b + 32 g + j of group g = 0, 1.
#pragma unroll 1
  for (int t0 = warp; t0 < n; t0 += 4 * (kThreads / 32)) {
#pragma unroll
    for (int d = 0; d < 4; ++d) {
      int const t = t0 + d * (kThreads / 32);
      if (t < n) {
#pragma unroll
        for (int g = 0; g < 2; ++g) {
          int const c = 32 * g + lane;
          uint8_t code, scale;
          quantize_group(
              activation(bridge[c * kBridgeStride + t], bridge[(64 + c) * kBridgeStride + t]), code,
              scale);
          arena[kMid + size_t(first + t) * I + 64 * block + c] = code;
          if (lane == 0)
            arena[kMidScale + size_t(first + t) * (I / 32) + 2 * block + g] = scale;
        }
      }
    }
  }
  // All state spaces: also orders the bridge's generic shared-memory accesses (written and read by
  // all twelve warps) before the FC2 TMA that overwrites the same bytes (ring2 slot 0), besides the
  // intermediate's global stores before the FC2 TMA reads them.
  asm volatile("fence.proxy.async;" ::: "memory");
  all_sync();
  if (tid == 0) {
    store_release_gpu(line(arena, kMidReady, block * kParts + part), generation);
    arrive_bar(smem_address(smem + kBarBridge));
  }
}

// ===== FC2: tile t = u / 3 (128 rows), token parts 2 p and 2 p + 1 (p = u % 3), full K (12 panels)
// =====
__device__ void produce_fc2(KernelArgs const &k, Layout const &l, uint8_t *smem, uint32_t tmem,
                            int ptid, int tile, int pair, uint32_t generation) {
  Args const &a = k.a;
  int const lane = ptid & 31;
  uint32_t const full = smem_address(smem + kBarFull2), empty = smem_address(smem + kBarEmpty2);
  uint32_t const raw2 = smem_address(smem + kBarRaw2), raw2x = smem_address(smem + kBarRaw2X);
  int const first = 2 * pair * l.part;
  // Every FC1 MMA retired (the ring and the raw rows are free) and the bridge read: the tile's
  // weight scale rows and its first ring pass of weight panels do not depend on the intermediate
  // and stream at once (each slot's barrier and the raw barrier expect the intermediate bytes too);
  // then every block's intermediate of both parts.
  wait_bar(smem_address(smem + kBarDone1), 0);
  wait_bar(smem_address(smem + kBarBridge), 0);
  uint32_t const slot_bytes = kSlotPanels2 * (kPanel2 + 2 * l.part * 128);
  if (ptid == 0) {
    expect_bytes(raw2, 128 * (I / 32));
    tma_load_2d(smem + kRaw, &k.maps.map[Fc2Scale], 0, kTileRows * tile, raw2);
#pragma unroll 1
    for (int q = 0; q < kSlots2; ++q) {
      expect_bytes(full + 8 * q, slot_bytes);
      tma_load_3d_ef(slot2(smem, q), &k.maps.map[Fc2Value], 0, kTileRows * tile, kSlotPanels2 * q,
                     full + 8 * q);
    }
  }
  if (ptid < 2 * kBlocks)
    wait_gpu(line(own_arena(a), kMidReady, (ptid / 2) * kParts + 2 * pair + (ptid & 1)),
             generation);
  producer_sync();
  if (ptid < 32) {
    if (lane == 0) {
      expect_bytes(raw2x, 2 * l.part * (I / 32));
      tma_load_2d(smem + kRawX, &k.maps.map[MidScale], 0, first, raw2x);
#pragma unroll 1
      for (int q = 0; q < kSlots2; ++q)
        tma_load_3d(slot2(smem, q) + kSlotPanels2 * kPanel2, &k.maps.map[MidValue], 0, first,
                    kSlotPanels2 * q, full + 8 * q);
#pragma unroll 1
      for (int q = kSlots2; q < kFc2Panels / kSlotPanels2; ++q) {
        int const s = q % kSlots2, use = q / kSlots2;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        expect_bytes(full + 8 * s, slot_bytes);
        tma_load_3d_ef(slot2(smem, s), &k.maps.map[Fc2Value], 0, kTileRows * tile, kSlotPanels2 * q,
                       full + 8 * s);
        tma_load_3d(slot2(smem, s) + kSlotPanels2 * kPanel2, &k.maps.map[MidValue], 0, first,
                    kSlotPanels2 * q, full + 8 * s);
      }
    }
    __syncwarp();
  } else {
    uint8_t const *const raw = smem + kRaw, *const raw_x = smem + kRawX;
    wait_bar(raw2, 0);
    // The FC2 scale panels overwrite FC1 ring bytes written by FC1 TMA loads: observe each FC1
    // slot's last full phase (already complete: the FC1 MMA thread waited on it before committing
    // kBarDone1, observed above, and no later phase is armed) so that those writes are complete and
    // visible before the proxy fence in the loop.
    for (int s = 0; s < kSlots1; ++s)
      wait_bar(smem_address(smem + kBarFull + 8 * s),
               uint32_t((kFc1Pages / kSlotPages1 - 1 - s) / kSlots1) & 1u);
#pragma unroll 1
    for (int q = (ptid >> 5) - 1; q < kFc2Panels / kSlotPanels2; q += kPanelWarps) {
      int const s = q % kSlots2, use = q / kSlots2;
      // The pair's 2 P intermediate rows (P a multiple of 8, 2 P <= 96) share one 128-row panel;
      // the two panels' scale words of each row are 8 bytes of the raw rows. The weight panels
      // first (before the intermediate is complete).
      uint2 x[4], y[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        x[j] = *reinterpret_cast<uint2 const *>(raw + (lane + 32 * j) * (I / 32) + 8 * q);
      wait_bar(empty + 8 * s, (use & 1) ^ 1);
      // These panel bytes were last read through the async proxy (the previous use's tcgen05.cp,
      // observed by the empty phase; for the first use, the FC1 tcgen05.mma of the overlaid FC1
      // ring, observed through kBarDone1) and, for the first use, written by FC1 TMA loads
      // (observed above); tcgen05 completion implies no generic-async proxy fence: order those
      // accesses before the generic panel stores below.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      uint8_t *const panels = slot2(smem, s) + kSlot2Panels;
      write_panel(panels, lane, x[0].x, x[1].x, x[2].x, x[3].x);
      write_panel(panels + 1024, lane, x[0].y, x[1].y, x[2].y, x[3].y);
      wait_bar(raw2x, 0);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        y[j] = lane + 32 * j < 2 * l.part
                   ? *reinterpret_cast<uint2 const *>(raw_x + (lane + 32 * j) * (I / 32) + 8 * q)
                   : make_uint2(0u, 0u);
      write_panel(panels + 512, lane, y[0].x, y[1].x, y[2].x, y[3].x);
      write_panel(panels + 1536, lane, y[0].y, y[1].y, y[2].y, y[3].y);
      // The panels are ready in shared memory; the MMA thread copies them to TMEM in order with its
      // MMAs.
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (elect_one())
        arrive_bar(full + 8 * s);
      __syncwarp();
    }
  }
}

// One MMA per K32 step over both parts of the pair (N = 2 P: their rows are contiguous in the
// slot), the same per-column K chain as one MMA per part. Slot pair q: panel 2 q + h's weights at h
// kPanel2, its 2 P intermediate rows at 2 kPanel2 + h 2 P 128, its scale panels at kSlot2Panels +
// 1024 h; its TMEM scale columns are those of panel % 6.
__device__ void issue_fc2(Layout const &l, uint8_t *smem, uint32_t tmem) {
  uint32_t const full = smem_address(smem + kBarFull2), empty = smem_address(smem + kBarEmpty2);
  int const n = 2 * l.part;
  // Unrolled over the ring's slots like issue_fc1 (TMEM scale columns of panel % 6 = 2 s + h).
  static_assert((kFc2Panels / kSlotPanels2) % kSlots2 == 0);
#pragma unroll 1
  for (int pass = 0; pass < kFc2Panels / kSlotPanels2 / kSlots2; ++pass) {
#pragma unroll
    for (int s = 0; s < kSlots2; ++s) {
      wait_bar(full + 8 * s, pass & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll
      for (int h = 0; h < kSlotPanels2; ++h) {
        uint64_t const ad = value_desc(slot2(smem, s) + h * kPanel2);
        uint64_t const bd = value_desc(slot2(smem, s) + kSlotPanels2 * kPanel2 + h * n * 128);
        uint32_t const sfa = tmem + kSf2 + 8 * (kSlotPanels2 * s + h), sfb = sfa + 4;
        uint8_t const *const panels = slot2(smem, s) + kSlot2Panels + 1024 * h;
        copy_scales(sfa, scale_desc(panels));
        copy_scales(sfb, scale_desc(panels + 512));
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          uint32_t const word = uint32_t(kk) << 30;
          mma_mxf8(tmem + kAcc2, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word,
                   sfb | word, (pass | s | h | kk) != 0, uint32_t(kk), n);
        }
      }
      tc_commit(empty + 8 * s);
    }
  }
  tc_commit(smem_address(smem + kBarDone2));
}

// The FC2 partial of row i (of its group) of tile t from sender rank q, record k, in the reducing
// rank's arena; the buffer alternates with the call parity.
__device__ __forceinline__ size_t partial_record(uint32_t generation, int tile, int sender, int i,
                                                 int k) {
  return kCombine +
         ((((size_t(generation & 1u) * (kTiles / GROUP_RANKS) + tile / GROUP_RANKS) * WORLD +
            sender) *
               TCAP +
           i) *
              kRowRecords +
          k) *
             kRecordBytes;
}

// The FC2 accumulators to this rank's BF16 partial of the pair's tokens, staged in shared memory,
// then sent as tagged records (ten a token row), both by all threads to the tile's reducing rank of
// each token's group (the consumers). No completion wait, no fence and no flag: a reducer polls the
// records themselves (each word carries its own tag) and clears them; the buffers alternate with
// the call parity, so a cleared slot is written again two calls later at the earliest.
__device__ void fc2_epilogue(Args const &a, Layout const &l, uint8_t *smem, uint32_t tmem, int tid,
                             int tile, int pair, uint32_t generation) {
  int const first = 2 * pair * l.part, n = l.part_tokens(2 * pair) + l.part_tokens(2 * pair + 1);
  uint16_t *const stage = reinterpret_cast<uint16_t *>(smem + kStage); // [2 NP tokens][128 rows]
  // Also when n == 0 (layouts outside the contract domain only): issue_fc2 issues the FC2 cp/MMAs
  // unconditionally; every thread (warp 0 deallocates) observes kBarDone2 before the TMEM dealloc.
  wait_bar(smem_address(smem + kBarDone2), 0);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // The stage overlays FC2 ring bytes written by TMA loads and read by tcgen05.mma (async proxy).
  // Observe each FC2 slot's last full phase (already complete: the MMA thread waited on it before
  // committing kBarDone2, and no later phase is armed), then order the async-proxy accesses before
  // this thread's generic stage stores (tcgen05 completion implies no generic-async proxy fence).
  for (int s = 0; s < kSlots2; ++s)
    wait_bar(smem_address(smem + kBarFull2 + 8 * s),
             uint32_t((kFc2Panels / kSlotPanels2 - 1 - s) / kSlots2) & 1u);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  if (n > 0) {
    // Warps w, w + 4 and w + 8 drain lane quarter w % 4, every third 16-token chunk of the pair's
    // tokens.
    int const q = (tid >> 5) & 3, third = tid >> 7, row = 32 * q + (tid & 31);
#pragma unroll 1
    for (int c = 16 * third; c < n; c += 16 * (kThreads / 128)) {
      float v[16];
      load_acc16(tmem + (uint32_t(q) << 21) + kAcc2 + c, v);
#pragma unroll
      for (int i = 0; i < 16; ++i)
        stage[(c + i) * kTileRows + row] = uint16_t(bf16x2_rn(v[i], v[i]) & 0xffffu);
    }
  }
  // Every thread of the CTA sends records (the producer warps are done with the FC2 ring by now).
  all_sync();
  int const reducer_index = tile % GROUP_RANKS;
  uint8_t const *const staged = reinterpret_cast<uint8_t const *>(stage);
#pragma unroll 1
  for (int t = tid; t < n * kRowRecords; t += kThreads) {
    int const token = t / kRowRecords, k = t % kRowRecords, call = first + token,
              g = call >= l.first(1) ? 1 : 0;
    uint32_t y[7];
#pragma unroll
    for (int j = 0; j < 7; ++j)
      y[j] = kRecordPayload * k + 4 * j < kTileRows * 2
                 ? *reinterpret_cast<uint32_t const *>(staged + token * kTileRows * 2 +
                                                       kRecordPayload * k + 4 * j)
                 : 0u;
    store_record(a.arena[GROUP_RANKS * g + reducer_index] +
                     partial_record(generation, tile, a.rank, call - l.first(g), k),
                 y, generation);
  }
}

__device__ __forceinline__ size_t result_record(int tile, int i, int k) {
  return kResult + ((size_t(tile) * TCAP + i) * kRowRecords + k) * kRecordBytes;
}

// CTA u's TP8 combine: chunk u % 12 of its reduce tile, one thread a (row, record): the eight
// senders' partial records in rank order, then the residual, to the output and as the matching
// result record to the group's other three ranks; then the same chunk of the three tiles those
// ranks reduce, from their records (each complete once its four words carry this call's tag;
// cleared once copied, as are the consumed partial records).
constexpr int kCopyGroups = GROUP_RANKS - 1, kCopyThreads = kThreads / kCopyGroups,
              kDirectRows = 12;
constexpr int kCopyDepth =
    (kRowRecords * ((TCAP + kChunks - 1) / kChunks) + kCopyThreads - 1) / kCopyThreads;
static_assert(kCopyGroups * kCopyThreads == kThreads && kCopyThreads % 32 == 0 && kCopyDepth == 2);
static_assert((TCAP + kChunks - 1) / kChunks * 2 * kRowRecords <=
              2 * kThreads); // at most two half tasks a thread
__device__ void combine(Args const &a, Layout const &l, int tid, int u, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int lo, hi;
  chunk_rows(l, u, lo, hi);
  if (hi == lo)
    return;
  int const own = a.rank % GROUP_RANKS, base = GROUP_RANKS * (u / kChunks), tile = base + own;
  {
    // Shares of more than kDirectRows rows: one thread per sender and FC2 pair holding rows of [lo,
    // hi) first waits for the first record of those rows (a sender CTA writes all its records
    // together: light polling while the partials are in flight). Smaller shares (at most 20
    // kDirectRows polling threads) poll their records directly.
    int const reduce_tasks = 2 * (hi - lo) * kRowRecords;
    bool const gated = hi - lo > kDirectRows;
    if (gated && tid < WORLD * kPairs) {
      int const first = l.first(l.group), span = 2 * l.part, q = tid / kPairs, p = tid % kPairs;
      if (p >= (first + lo) / span && p <= (first + hi - 1) / span) {
        uint32_t sentinel[7];
        while (
            !load_record(arena + partial_record(generation, tile, q, max(lo, p * span - first), 0),
                         generation, sentinel))
          __nanosleep(32);
      }
    }
    if (gated)
      all_sync();
    // Task t: half h = t % 2 of record (row i, record k) (t / 2 = (i - lo) 10 + k), the row's
    // values 14 k + 7 h .. 14 k + 7 h + 6 (bytes 28 k + 14 h ..; the last record of a row holds two
    // values): the eight senders' halves in rank order, then the residual (loaded before the
    // partials arrive, from L2), to the output and the other three ranks' result records.
#pragma unroll 1
    for (int t = tid; t < reduce_tasks; t += kThreads) {
      int const h = t & 1, i = lo + (t >> 1) / kRowRecords, k = (t >> 1) % kRowRecords;
      int const b =
          kRecordPayload * k + 12 * h; // 4-byte aligned: the residual words covering the half
      uint8_t const *const residual_row = reinterpret_cast<uint8_t const *>(
          a.attention_residual + size_t(i) * H + size_t(kTileRows) * tile);
      uint8_t *const out_row =
          reinterpret_cast<uint8_t *>(a.out + size_t(i) * H + size_t(kTileRows) * tile);
      uint32_t r[4] = {0, 0, 0, 0}, residual[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        if (b + 4 * j < kTileRows * 2)
          r[j] = *reinterpret_cast<uint32_t const *>(residual_row + b + 4 * j);
#pragma unroll
      for (int j = 0; j < 3; ++j)
        residual[j] = h ? __funnelshift_r(r[j], r[j + 1], 16) : r[j];
      residual[3] = h ? r[3] >> 16 : r[3] & 0xffffu;
      // Every round issues the eight senders' loads back to back and checks the tags afterwards
      // (one L2 round trip a round; a complete half does not change within the call).
      uint32_t piece[WORLD][4];
      while (true) {
        bool done = true;
#pragma unroll
        for (int q = 0; q < WORLD; ++q)
          done &= load_half(arena + partial_record(generation, tile, q, i, k) + 16 * h, generation,
                            piece[q]);
        if (done)
          break;
        __nanosleep(32);
      }
#pragma unroll
      for (int q = 0; q < WORLD; ++q)
        clear_half(arena + partial_record(generation, tile, q, i, k) + 16 * h);
      uint32_t result[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t bits[WORLD];
#pragma unroll
        for (int q = 0; q < WORLD; ++q)
          bits[q] = piece[q][j];
        result[j] = reduce_pair(bits, m3::bf16(uint16_t(residual[j] & 0xffffu)),
                                m3::bf16(uint16_t(residual[j] >> 16)));
      }
      // This rank's output (nothing past the row), then the other ranks' result records.
      int const o = kRecordPayload * k + 14 * h;
      if (h) {
        if (o + 2 <= kTileRows * 2)
          *reinterpret_cast<uint16_t *>(out_row + o) = uint16_t(result[0]);
#pragma unroll
        for (int j = 0; j < 3; ++j)
          if (o + 6 + 4 * j <= kTileRows * 2)
            *reinterpret_cast<uint32_t *>(out_row + o + 2 + 4 * j) =
                __funnelshift_r(result[j], result[j + 1], 16);
      } else {
#pragma unroll
        for (int j = 0; j < 3; ++j)
          if (o + 4 + 4 * j <= kTileRows * 2)
            *reinterpret_cast<uint32_t *>(out_row + o + 4 * j) = result[j];
        if (o + 14 <= kTileRows * 2)
          *reinterpret_cast<uint16_t *>(out_row + o + 12) = uint16_t(result[3]);
      }
#pragma unroll
      for (int d = 1; d < GROUP_RANKS; ++d)
        store_half(a.arena[GROUP_RANKS * l.group + (own + d) % GROUP_RANKS] +
                       result_record(tile, i, k) + 16 * h,
                   result, generation);
    }
  }
  // Copy group g (threads [128 g, 128 g + 128)) copies the chunk of tile base + (own + 1 + g) % 4:
  // every record of it comes from one CTA of that tile's reducing rank, written together; one
  // thread polls the first record until it arrives, then every thread of the group reads its own
  // records (stragglers re-polled after a short back-off).
  int const group = tid / kCopyThreads, j = tid % kCopyThreads, records = (hi - lo) * kRowRecords;
  int const copy_tile = base + (own + 1 + group) % GROUP_RANKS;
  if (j == 0)
    wait_tagged(arena + result_record(copy_tile, lo, 0), generation);
  asm volatile("bar.sync %0,%1;" ::"r"(5 + group), "r"(kCopyThreads) : "memory");
  // Every round issues the thread's loads back to back and checks the tags afterwards (a slot past
  // the chunk reads the chunk's first record and is ignored).
  uint32_t piece[kCopyDepth][7];
  while (true) {
    bool done = true;
#pragma unroll
    for (int d = 0; d < kCopyDepth; ++d) {
      bool const valid = j + d * kCopyThreads < records;
      int const task = valid ? j + d * kCopyThreads : 0;
      done &=
          load_record(arena + result_record(copy_tile, lo + task / kRowRecords, task % kRowRecords),
                      generation, piece[d]) |
          !valid;
    }
    if (done)
      break;
    __nanosleep(32);
  }
#pragma unroll
  for (int d = 0; d < kCopyDepth; ++d) {
    int const task = j + d * kCopyThreads;
    if (task < records) {
      int const i = lo + task / kRowRecords, k = task % kRowRecords;
      uint8_t *const row =
          reinterpret_cast<uint8_t *>(a.out + size_t(i) * H + size_t(kTileRows) * copy_tile);
#pragma unroll
      for (int w = 0; w < 7; ++w)
        if (kRecordPayload * k + 4 * w < kTileRows * 2)
          *reinterpret_cast<uint32_t *>(row + kRecordPayload * k + 4 * w) = piece[d][w];
      clear_record(arena + result_record(copy_tile, i, k));
    }
  }
}

} // namespace

__global__ __launch_bounds__(kThreads,
                             1) void dense_mlp_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), u = int(blockIdx.x);
  // FC1 part of CTA u: one of the two parts of its own FC2 pair (tile u / 3 holds part 2 (u % 3) +
  // tile % 2 of block tile / 2 = u / 6): a CTA never holds its FC2 pair back behind an FC1 part of
  // another pair.
  int const tile = u / kPairs, pair = u % kPairs, block = u / kParts, part = 2 * pair + tile % 2;
  Layout const l = layout_of(a);
  PackBatch batch;
  if (tid < kConsumers)
    pack_load(a, l, pack_start(tid), tid & 31, batch);
  if (tid == kConsumers) {
    fc1_stream_start(k, l, smem, block);
    prefetch_map(&k.maps.map[Fc1Value]);
    prefetch_map(&k.maps.map[InputValue]);
    prefetch_map(&k.maps.map[Fc2Value]);
    prefetch_map(&k.maps.map[MidValue]);
    prefetch_map(&k.maps.map[Fc1Scale]);
    prefetch_map(&k.maps.map[InputScale]);
    prefetch_map(&k.maps.map[Fc2Scale]);
    prefetch_map(&k.maps.map[MidScale]);
  }
  if (tid == 0) {
    uint32_t const previous = load_relaxed_gpu(line(own_arena(a), kGenerations, u));
    for (int s = 0; s < kSlots2; ++s) {
      init_bar(smem_address(smem + kBarFull2 + 8 * s), 2);
      init_bar(smem_address(smem + kBarEmpty2 + 8 * s), 1);
    }
    init_bar(smem_address(smem + kBarDone1), 1);
    init_bar(smem_address(smem + kBarDone2), 1);
    init_bar(smem_address(smem + kBarRawX), 1);
    init_bar(smem_address(smem + kBarRaw2), 1);
    init_bar(smem_address(smem + kBarBridge), 1);
    init_bar(smem_address(smem + kBarRaw2X), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) = previous + 1u;
  }
  if (tid < 32) {
    tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
    tmem_relinquish();
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const generation = *reinterpret_cast<uint32_t const *>(smem + kGenerationSlot);
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  if (tid >= kConsumers) {
    produce_fc1(k, l, smem, tmem, tid - kConsumers, block, part, generation);
  } else {
    pack_input(a, l, smem, tid, batch, generation);
    if (tid >= 32 && tid < 64)
      prefetch_call(k, l, tid & 31, block, part, tile, pair, u);
    unpack_peer(a, l, tid, block, part, generation);
    if (tid < 32 && elect_one())
      issue_fc1(smem, tmem, l.part);
    __syncwarp();
  }
  fc1_epilogue(a, l, smem, tmem, tid, block, part, generation);
  if (tid >= kConsumers) {
    produce_fc2(k, l, smem, tmem, tid - kConsumers, tile, pair, generation);
  } else {
    if (tid < 32 && elect_one())
      issue_fc2(l, smem, tmem);
    __syncwarp();
  }
  fc2_epilogue(a, l, smem, tmem, tid, tile, pair, generation);
  combine(a, l, tid, u, generation);
  // Ring producer tail: the last use of every ring slot commits one more empty phase (FC1 phase 5,
  // FC2 phase 1) that no thread waits for (the slot reuse is ordered by kBarDone1 / kBarDone2,
  // which track the same tcgen05 operations). PTX orders that commit's arrive-on neither before
  // theirs nor before the CTA exit, so the ring producer, which waited every earlier empty phase of
  // every slot in order, also waits the last one: no committed phase is still in flight when the
  // CTA exits. Each wait has the parity of the slot's next use.
  if (tid == kConsumers) {
    static_assert((kFc1Pages / kSlotPages1) % kSlots1 == 0 &&
                  (kFc2Panels / kSlotPanels2) % kSlots2 == 0);
    for (int s = 0; s < kSlots1; ++s)
      wait_bar(smem_address(smem + kBarEmpty + 8 * s),
               (uint32_t((kFc1Pages / kSlotPages1) / kSlots1) & 1u) ^ 1u);
    for (int s = 0; s < kSlots2; ++s)
      wait_bar(smem_address(smem + kBarEmpty2 + 8 * s),
               (uint32_t((kFc2Panels / kSlotPanels2) / kSlots2) & 1u) ^ 1u);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32)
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
  // The boxes of the call tokens' rows hold exactly one part (FC1) or one pair of parts (FC2) of
  // this layout.
  uint32_t const part = uint32_t(part_size(Q * (a.requests[0] + a.requests[1])));
  {
    // FC1: per K128 page, a block's 64 gate rows then its 64 up rows (16 KiB, SW128); a box holds
    // two pages.
    uint64_t dims[5] = {128, 64, 2, uint64_t(kBlocks), uint64_t(H / 128)};
    uint64_t strides[4] = {uint64_t(H), uint64_t(H) * I, uint64_t(64) * H, 128};
    uint32_t box[5] = {128, 64, 2, 1, uint32_t(kSlotPages1)};
    check(encode(&maps->map[Fc1Value], 5, a.fc1, dims, strides, box));
  }
  {
    // The call tokens' MXFP8 input: one part's rows of two K128 pages per box, page-major (rows
    // past the capacity read as zeros).
    uint64_t dims[3] = {128, uint64_t(TCAP), uint64_t(H / 128)}, strides[2] = {uint64_t(H), 128};
    uint32_t box[3] = {128, part, uint32_t(kSlotPages1)};
    check(encode(&maps->map[InputValue], 3, arena + kInput, dims, strides, box));
  }
  {
    // FC2: two K128 panels of a tile's 128 rows (2 x 16 KiB).
    uint64_t dims[3] = {128, uint64_t(H), uint64_t(I / 128)}, strides[2] = {uint64_t(I), 128};
    uint32_t box[3] = {128, uint32_t(kTileRows), uint32_t(kSlotPanels2)};
    check(encode(&maps->map[Fc2Value], 3, a.fc2, dims, strides, box));
  }
  {
    // The intermediate: a pair of parts' rows of two K128 panels, panel-major.
    uint64_t dims[3] = {128, uint64_t(TCAP), uint64_t(I / 128)}, strides[2] = {uint64_t(I), 128};
    uint32_t box[3] = {128, 2 * part, uint32_t(kSlotPanels2)};
    check(encode(&maps->map[MidValue], 3, arena + kMid, dims, strides, box));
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
  rows(InputScale, arena + kInputScale, H / 32, TCAP, part);
  rows(Fc2Scale, a.fc2_sf, I / 32, H, kTileRows);
  rows(MidScale, arena + kMidScale, I / 32, TCAP, 2 * part);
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
  *resident_ctas = properties.cooperativeLaunch ? per_sm * properties.multiProcessorCount : 0;
  return cudaSuccess;
}

cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, dense_mlp_kernel, arguments);
}
} // namespace DENSE_NS::kernels
