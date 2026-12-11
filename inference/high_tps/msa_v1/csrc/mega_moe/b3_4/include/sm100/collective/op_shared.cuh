#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b3_4::kernels {
// Shared expert on twelve CTAs, N = all tokens. CTA s owns channels
// 32s..32s+31 of up/gate (padded to 64 gate + 64 up rows by the tensor map)
// and output rows 512s..512s+511 of down. Every token column reproduces the
// b1 kernel's accumulation exactly: four K32-phase chains over
// the K128 pages for up/gate, one K32 chain for down.
__device__ __forceinline__ uint8_t *shared_mid(Args const &a) { return arena(a) + kSharedMid; }
__device__ __forceinline__ uint8_t *shared_mid_sf(Args const &a) {
  return arena(a) + kSharedMidScale;
}
// The shared expert's down outputs, [token][H], as BF16 RN codes: the combine
// uses each of them rounded to BF16 (RN), its only use, so the arena carries
// exactly the values it uses (half the bytes of the FP32 partials).
__device__ __forceinline__ uint16_t *shared_partials(Args const &a) {
  return reinterpret_cast<uint16_t *>(arena(a) + kSharedPartials);
}
__device__ __forceinline__ uint8_t *sg_slot(int slot) {
  return dynamic_smem() + kRing + slot * kSgSlotBytes;
}

// The shared expert's weights do not depend on the routes: once the router's
// weight pages have landed (router CTA kRouterJobs - 12 + s of the last expert
// tile has its pages: every router job requested its pages at entry, so the
// prefetch never queues ahead of them; it streams while the router computes),
// producer warp 3 prefetches the CTA's rows into L2, so the up/gate and down
// rings stream from L2 instead of competing with the routed weight stream.
// Lane l issues one contiguous piece: FC1 gate and up values (6 x 32 KiB
// each), their two scale panels, FC2 values (6 x 32 KiB), the FC2 scale panel.
__device__ inline void shared_prefetch(Args const &a, int s, int lane, uint32_t generation) {
  constexpr uint32_t kPiece = 32768;
  constexpr uint32_t kFc1Half = uint32_t(kSharedChannels) * H,
                     kFc2Bytes = uint32_t(kSharedRows) * I;
  constexpr int kFc1Pieces = kFc1Half / kPiece, kFc2Pieces = kFc2Bytes / kPiece;
  static_assert(kFc1Pieces * kPiece == kFc1Half && kFc2Pieces * kPiece == kFc2Bytes &&
                2 * kFc1Pieces + 2 + kFc2Pieces + 1 <= 32);
  if (lane == 0) {
    uint32_t const *const landed = flag(a, kRouterLanded, s);
    for (;;) {
      uint32_t value;
      asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(value) : "l"(landed) : "memory");
      if (int32_t(value - generation) >= 0)
        break;
      __nanosleep(128);
    }
  }
  __syncwarp();
  uint8_t const *src = nullptr;
  uint32_t bytes = 0;
  if (lane < 2 * kFc1Pieces) {
    int const half = lane / kFc1Pieces, piece = lane % kFc1Pieces;
    src = a.shared_fc1 + (size_t(half) * I + size_t(s) * kSharedChannels) * H +
          size_t(piece) * kPiece;
    bytes = kPiece;
  } else if (lane < 2 * kFc1Pieces + 2) {
    int const half = lane - 2 * kFc1Pieces;
    src = a.shared_fc1_sf + (size_t(half) * I + size_t(s) * kSharedChannels) * (H / 32);
    bytes = kSharedChannels * (H / 32);
  } else if (lane < 2 * kFc1Pieces + 2 + kFc2Pieces) {
    int const piece = lane - 2 * kFc1Pieces - 2;
    src = a.shared_fc2 + size_t(s) * kFc2Bytes + size_t(piece) * kPiece;
    bytes = kPiece;
  } else if (lane == 2 * kFc1Pieces + 2 + kFc2Pieces) {
    src = a.shared_fc2_sf + size_t(s) * kSharedRows * (I / 32);
    bytes = kSharedRows * (I / 32);
  }
  if (bytes)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(src), "r"(bytes) : "memory");
}

// ---- Shared up/gate producers ----
// Warp 0: weight scales; warp 1: input scales; warp 2 lane 0: values.
__device__ inline void shared_gu_produce(KernelArgs const &k, int s, int ptid, uint32_t tmem,
                                         uint32_t generation) {
  Args const &a = k.a;
  int const tokens = a.tokens, lane = ptid & 31, warp = ptid / 32;
  if (ptid < tokens)
    wait_flag(input_flag(a, ptid), generation);
  producer_sync();
  int const row = s * kSharedChannels;
  if (warp == 0) {
    // Native SFA lane l carries weight rows l, l+32, l+64, l+96.
    for (int first = 0; first < H / 128; first += 12) {
      uint4 raw[4][3];
#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        int const m = lane + chunk * 32;
        int const logical = row + (m & 63) + (m >= 64 ? I : 0);
#pragma unroll
        for (int vec = 0; vec < 3; ++vec)
          raw[chunk][vec] =
              (m & 63) < kSharedChannels
                  ? *reinterpret_cast<uint4 const *>(a.shared_fc1_sf + size_t(logical) * (H / 32) +
                                                     first * 4 + vec * 16)
                  : make_uint4(0, 0, 0, 0);
      }
#pragma unroll
      for (int j = 0; j < 12; j += kSgPages) {
        int const item = (first + j) / kSgPages, slot = item % kSgSlots;
        if (item >= kSgSlots)
          wait_bar(bar(kSgEmpty + slot * 8), ((item / kSgSlots) - 1) & 1);
#pragma unroll
        for (int sub = 0; sub < kSgPages; ++sub) {
          int const q = j + sub;
          uint32_t code[4];
#pragma unroll
          for (int chunk = 0; chunk < 4; ++chunk) {
            uint4 const bits = raw[chunk][q / 4];
            code[chunk] = (q & 3) == 0   ? bits.x
                          : (q & 3) == 1 ? bits.y
                          : (q & 3) == 2 ? bits.z
                                         : bits.w;
          }
          *reinterpret_cast<uint4 *>(sg_slot(slot) + kSgSfa + sub * 512 + lane * 16) =
              make_uint4(code[0], code[1], code[2], code[3]);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        __syncwarp();
        if (elect_one()) {
          fence_after();
#pragma unroll
          for (int sub = 0; sub < kSgPages; ++sub)
            copy_scales(tmem + kSgBank + (slot * kSgPages + sub) * 8,
                        scale_desc(sg_slot(slot) + kSgSfa + sub * 512));
          commit(bar(kSgFull + slot * 8));
        }
        __syncwarp();
      }
    }
  } else if (warp == 1) {
    // Native SFB lane l carries tokens l and l + 32 (at most 64 tokens). The
    // tokens' input scales are read from global memory once and staged, so
    // no item waits on a global load.
    uint32_t *const staged = smem_at<uint32_t>(kSgInSf);
    for (int half = 0; half < 2; ++half) {
      constexpr int kWords = H / 128, kVectors = kWords / 4;
      int const t = lane + 32 * half;
      uint4 v[kVectors];
      uint4 const *src = reinterpret_cast<uint4 const *>(shared_input_sf(a) + size_t(t) * (H / 32));
#pragma unroll
      for (int q = 0; q < kVectors; ++q)
        v[q] = t < tokens ? src[q] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
      for (int q = 0; q < kVectors; ++q) {
        staged[((4 * q + 0) * 2 + half) * 32 + lane] = v[q].x;
        staged[((4 * q + 1) * 2 + half) * 32 + lane] = v[q].y;
        staged[((4 * q + 2) * 2 + half) * 32 + lane] = v[q].z;
        staged[((4 * q + 3) * 2 + half) * 32 + lane] = v[q].w;
      }
    }
    for (int item = 0; item < kSgItems; ++item) {
      int const slot = item % kSgSlots;
      uint32_t lo[kSgPages], hi[kSgPages];
#pragma unroll
      for (int sub = 0; sub < kSgPages; ++sub) {
        lo[sub] = staged[((item * kSgPages + sub) * 2 + 0) * 32 + lane];
        hi[sub] = staged[((item * kSgPages + sub) * 2 + 1) * 32 + lane];
      }
      if (item >= kSgSlots)
        wait_bar(bar(kSgEmpty + slot * 8), ((item / kSgSlots) - 1) & 1);
#pragma unroll
      for (int sub = 0; sub < kSgPages; ++sub)
        *reinterpret_cast<uint4 *>(sg_slot(slot) + kSgSfb + sub * 512 + lane * 16) =
            make_uint4(lo[sub], hi[sub], 0u, 0u);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      __syncwarp();
      if (elect_one()) {
        fence_after();
#pragma unroll
        for (int sub = 0; sub < kSgPages; ++sub)
          copy_scales(tmem + kSgBank + (slot * kSgPages + sub) * 8 + 4,
                      scale_desc(sg_slot(slot) + kSgSfb + sub * 512));
        commit(bar(kSgFull + slot * 8));
      }
      __syncwarp();
    }
  } else if (ptid == 64) {
    for (int item = 0; item < kSgItems; ++item) {
      int const slot = item % kSgSlots;
      if (item >= kSgSlots)
        wait_bar(bar(kSgEmpty + slot * 8), ((item / kSgSlots) - 1) & 1);
      uint32_t const full = bar(kSgFull + slot * 8);
      expect_bytes(full, kSgPages * (kSgA + 128 * tokens));
      tensor_load5(sg_slot(slot), &k.maps.map[SharedFc1Value], 0, 0, 0, s, item * kSgPages, full);
      tensor_load3(sg_slot(slot) + kSgB, &k.maps.map[SharedInputValue], 0, 0, item * kSgPages, full,
                   false);
    }
  }
}

// ---- Shared up/gate MMAs: two issuers, two K32-phase chains each ----
__device__ inline void shared_gu_issue(int tokens, uint32_t tmem, int half) {
  for (int item = 0; item < kSgItems; ++item) {
    int const slot = item % kSgSlots;
    wait_bar(bar(kSgFull + slot * 8), (item / kSgSlots) & 1);
    fence_after();
    uint8_t const *page = sg_slot(slot);
#pragma unroll
    for (int sub = 0; sub < kSgPages; ++sub) {
      uint32_t const sfa = tmem + kSgBank + (slot * kSgPages + sub) * 8, sfb = sfa + 4;
      uint64_t const ad = value_desc(page + sub * kSgA);
      uint64_t const bd = value_desc(page + kSgB + sub * 128 * tokens);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int const kk = half + j;
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8(tmem + kk * kSgChain, ad + uint64_t(kk * 2), bd + uint64_t(kk * 2), sfa | word,
                 sfb | word, item != 0 || sub != 0, uint32_t(kk), tokens);
      }
    }
    commit(bar(kSgEmpty + slot * 8));
  }
}

// One MXFP8 group: the CTA's 32 channels of token t, lane j holding channel
// 32s + j (the b1 kernel's quantization, no cross-CTA exchange).
__device__ inline void quantize_shared32(Args const &a, int s, int t, float const *activated) {
  int const lane = threadIdx.x & 31;
  shared_tc::quantize(activated[lane], shared_mid(a) + size_t(t) * I,
                      shared_mid_sf(a) + size_t(t) * (I / 32), s * kSharedChannels + lane);
}

// ---- Shared up/gate consumers: MMAs, then the epilogue per 8-token block ----
__device__ inline void shared_gu_consume(Args const &a, int s, uint32_t tmem, uint32_t generation) {
  int const tid = threadIdx.x, tokens = a.tokens;
  if ((tid < 32 || (tid >= 64 && tid < 96)) && elect_one()) {
    int const half = tid < 32 ? 0 : 2;
    shared_gu_issue(tokens, tmem, half);
    // Both issuers' final commits flip the last EMPTY phase of every slot.
    if (half == 0)
      for (int slot = 0; slot < kSgSlots; ++slot)
        wait_bar(bar(kSgEmpty + slot * 8), (kSgItems / kSgSlots - 1) & 1);
  }
  consumer_sync();
  fence_after();
  float *const bridge = smem_at<float>(kSharedBridge);
  int const warp = tid >> 5, q = warp & 3, t4 = 4 * (warp >> 2);
  int const ch = 32 * (q & 1) + (tid & 31);
  bool const up = q >= 2;
  for (int block = 0; block < tokens / kChunk; ++block) {
    int const t0 = block * kChunk + t4;
    uint32_t const address = tmem + (uint32_t(q) << 21) + t0;
    float p[4][4];
#pragma unroll
    for (int chain = 0; chain < 4; ++chain)
      tmem_load4(address + chain * kSgChain, p[chain]);
    tmem_wait_load();
    // Sum the four K32-phase chains in FP32, in a fixed order.
    float v[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      v[j] = (p[0][j] + p[1][j]) + (p[2][j] + p[3][j]);
    float const own0 = up ? v[2] : v[0], own1 = up ? v[3] : v[1];
    int const exchange = t4 + (up ? 0 : 2);
    bridge[exchange * 64 + ch] = up ? v[0] : v[2];
    bridge[(exchange + 1) * 64 + ch] = up ? v[1] : v[3];
    consumer_sync();
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      int const t = t4 + (up ? 2 : 0) + pass;
      float const own = pass ? own1 : own0, other = bridge[t * 64 + ch];
      float const h = up ? shared_tc::activation(other, own) : shared_tc::activation(own, other);
      if (ch < kSharedChannels)
        bridge[512 + t * 64 + ch] = h;
    }
    consumer_sync();
    quantize_shared32(a, s, block * kChunk + warp, bridge + 512 + warp * 64);
    consumer_sync();
  }
  fence_before();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  publish_consumers_at(gu_flag(a, s), generation);
}

// ---- Shared down ----
// Producer warps: retire the up/gate ring, request the shared intermediate
// of every token and this CTA's weight scales, stream four K384 tiles
// through three pages, and stage all scales in tensor memory.
__device__ inline void shared_down_produce(KernelArgs const &k, int s, int ptid, uint32_t tmem,
                                           uint32_t generation) {
  Args const &a = k.a;
  int const tokens = a.tokens, lane = ptid & 31;
  uint8_t *const smem = dynamic_smem();
  if (ptid < kShared)
    wait_flag(gu_flag(a, ptid), generation);
  producer_sync();
  auto request = [&](int item) {
    int const slot = item % kSdPages;
    uint32_t const full = bar(kSdFull + slot * 8);
    expect_bytes(full, kSdPageBytes);
    tensor_load3(smem + kRing + slot * kSdPageBytes, &k.maps.map[SharedFc2Value], 0,
                 s * kSharedRows + item * 128, 0, full, true);
  };
  if (ptid == 0) {
    for (int slot = 0; slot < kSgSlots; ++slot)
      wait_bar(bar(kSgEmpty + slot * 8), (kSgItems / kSgSlots - 1) & 1);
    uint32_t const loaded = bar(kSdLoaded);
    constexpr int raw_bytes = kSharedRows * (I / 32);
    expect_bytes(loaded, raw_bytes + tokens * (I / 32) + tokens * I);
    bulk_load_ef(smem + kSdRaw, a.shared_fc2_sf + size_t(s) * raw_bytes, raw_bytes, loaded);
    bulk_load(smem + kSdInputScale, shared_mid_sf(a), tokens * (I / 32), loaded);
    tensor_load3(smem + kSdB, &k.maps.map[SharedMidValue], 0, 0, 0, loaded, false);
    for (int item = 0; item < kSdPages; ++item)
      request(item);
  }
  __syncwarp();
  wait_bar(bar(kSdLoaded), 0);
  uint8_t const *raw = smem + kSdRaw;
  uint8_t const *input_scales = smem + kSdInputScale;
  uint32_t const partition = lane_base(ptid / 32);
  for (int tile = 0; tile < kSharedTiles; ++tile)
    for (int p = 0; p < I / 128; ++p) {
      uint32_t w[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        w[j] = *reinterpret_cast<uint32_t const *>(raw + (tile * 128 + lane + 32 * j) * (I / 32) +
                                                   p * 4);
      tmem_store4(tmem + partition + kSdSfa + tile * 12 + p * 4, w[0], w[1], w[2], w[3]);
    }
  for (int p = 0; p < I / 128; ++p) {
    uint32_t const lo =
        lane < tokens ? *reinterpret_cast<uint32_t const *>(input_scales + lane * (I / 32) + p * 4)
                      : 0u;
    uint32_t const hi =
        lane + 32 < tokens
            ? *reinterpret_cast<uint32_t const *>(input_scales + (lane + 32) * (I / 32) + p * 4)
            : 0u;
    tmem_store4(tmem + partition + kSdSfb + p * 4, lo, hi, 0u, 0u);
  }
  tmem_wait_store();
  fence_before();
  producer_sync();
  if (ptid == 0) {
    arrive_bar(bar(kSdScales));
    for (int item = kSdPages; item < kSdItems; ++item) {
      wait_bar(bar(kSdEmpty + (item % kSdPages) * 8), ((item / kSdPages) - 1) & 1);
      request(item);
    }
  }
}

__device__ inline void shared_down_consume(Args const &a, int s, uint32_t tmem,
                                           uint32_t generation) {
  int const tid = threadIdx.x, tokens = a.tokens, warp = tid >> 5;
  uint8_t *const smem = dynamic_smem();
  if (tid < 32 && elect_one()) {
    wait_bar(bar(kSdScales), 0);
    fence_after();
    for (int item = 0; item < kSdItems; ++item) {
      int const slot = item % kSdPages, tile = item;
      wait_bar(bar(kSdFull + slot * 8), (item / kSdPages) & 1);
      fence_after();
      uint8_t const *page = smem + kRing + slot * kSdPageBytes;
#pragma unroll
      for (int kp = 0; kp < I / 128; ++kp) {
        uint64_t const ad = value_desc(page + kp * 16384);
        uint64_t const bd = value_desc(smem + kSdB + kp * 128 * tokens);
#pragma unroll
        for (int phase = 0; phase < 4; ++phase)
          mma_mxf8(tmem + kSdAcc + tile * kSgChain, ad + uint64_t(phase * 2),
                   bd + uint64_t(phase * 2), tmem + kSdSfa + tile * 12 + kp * 4,
                   tmem + kSdSfb + kp * 4, kp != 0 || phase != 0, uint32_t(phase), tokens);
      }
      commit(bar(kSdEmpty + slot * 8));
    }
    commit(bar(kSdTile));
  }
  __syncwarp();
  if (tid < 128) {
    wait_bar(bar(kSdTile), 0);
    fence_after();
    uint16_t *const partials = shared_partials(a);
    for (int tile = 0; tile < kSharedTiles; ++tile) {
      int const row = s * kSharedRows + tile * 128 + tid;
      for (int block = 0; block < tokens / kChunk; ++block) {
        float v[8];
        tmem_load8(tmem + kSdAcc + tile * kSgChain + block * kChunk + lane_base(warp), v);
#pragma unroll
        for (int n = 0; n < kChunk; ++n) {
          uint16_t code;
          asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(code) : "f"(v[n]));
          partials[size_t(block * kChunk + n) * H + row] = code;
        }
      }
    }
    fence_before();
  }
  publish_consumers_at(down_flag(a, s), generation);
}
} // namespace mega_moe_b3_4::kernels
