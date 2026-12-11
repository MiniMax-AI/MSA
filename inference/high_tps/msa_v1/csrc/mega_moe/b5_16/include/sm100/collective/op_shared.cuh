#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/collective/op_router.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b5_16::kernels {
// Shared expert on twelve CTAs. Up/gate: CTA s owns the 64-channel block
// s % 6 (64 gate + 64 up rows) for one token half of the call; down: output
// rows 512s..512s+511 for all tokens. Every token column reproduces the
// b1 kernel's accumulation exactly: four K32-phase chains over
// the K128 pages for up/gate, one K32 chain for down.
__device__ __forceinline__ uint8_t *shared_mid(Args const &a) { return arena(a) + kSharedMid; }
__device__ __forceinline__ uint8_t *shared_mid_sf(Args const &a) {
  return arena(a) + kSharedMidScale;
}
// The shared expert's output rows, rounded once to BF16 (RN): the combine
// uses every shared value only as BF16(shared), so storing it rounded keeps
// the arithmetic and halves the hand-off.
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
  // Up/gate: this CTA's 32-channel slice of its pair's 64-channel block (the
  // pair covers the block together); down: its own 512 output rows.
  int const slice = 2 * (s % kGuBlocks) + s / kGuBlocks;
  constexpr uint32_t kPiece = 32768;
  constexpr uint32_t kFc1Half = uint32_t(kSharedChannels) * H, kFc2Bytes = uint32_t(kSharedRows) * I;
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
    src = a.shared_fc1 + (size_t(half) * I + size_t(slice) * kSharedChannels) * H +
          size_t(piece) * kPiece;
    bytes = kPiece;
  } else if (lane < 2 * kFc1Pieces + 2) {
    int const half = lane - 2 * kFc1Pieces;
    src = a.shared_fc1_sf + (size_t(half) * I + size_t(slice) * kSharedChannels) * (H / 32);
    bytes = kSharedChannels * (H / 32);
  } else if (lane < 2 * kFc1Pieces + 2 + kFc2Pieces) {
    int const piece = lane - 2 * kFc1Pieces - 2;
    src = a.shared_fc2 + size_t(s) * kFc2Bytes + size_t(piece) * kPiece;
    bytes = kPiece;
  } else if (lane == 2 * kFc1Pieces + 2 + kFc2Pieces) {
    src = a.shared_fc2_sf + size_t(s) * kSharedRows * (I / 32);
    bytes = kSharedRows * (I / 32);
  }
  // evict_first, as every other weight-side access: the CTA's TMA loads read
  // these lines a few microseconds later and nothing reads them after this
  // call, so they must not outlive it at the default L2 priority (dead
  // default-priority lines shrink the L2 share of the evict_first routed
  // stream, whose promoted lines are reused across consecutive pages).
  if (bytes)
    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0],%1,%2;" ::"l"(src),
                 "r"(bytes), "l"(evict_first_policy())
                 : "memory");
}

// The call's tokens in waves of at most kWaveTokens: wave w holds tokens
// 64w..64w + wave_tokens(w) - 1 (every wave but the last is full). The TMA
// boxes hold min(T, 64) token rows; the rows of a partial last wave beyond
// T are zero-filled and never multiplied. Ring items and barrier phases
// count across the waves of the call.
__device__ __forceinline__ int shared_waves(int tokens) {
  return (tokens + kWaveTokens - 1) / kWaveTokens;
}
__device__ __forceinline__ int wave_box(int tokens) { return min(tokens, kWaveTokens); }
__device__ __forceinline__ int wave_tokens(int tokens, int w) {
  return min(kWaveTokens, tokens - w * kWaveTokens);
}
static_assert(kSgItems % kSgSlots == 0 && (kSgItems / kSgSlots) % 2 == 0);
// The parity of the last EMPTY phase of every up/gate slot, after any number
// of up/gate waves (each wave completes an even number of phases per slot).
__device__ __forceinline__ uint32_t sg_last_parity() {
  return uint32_t((kSgItems / kSgSlots) - 1) & 1u;
}
// Up/gate work of shared CTA s: channel block, first token and token count
// of its half, in waves of at most kWaveTokens tokens (wave w holds the
// half's tokens 64w..; ring items and barrier phases count across the
// waves). The TMA box holds min(T0, 64) rows (T0 = gu_half_tokens); rows
// beyond the wave are never multiplied, rows beyond T are zero-filled.
__device__ __forceinline__ int gu_block(int s) { return s % kGuBlocks; }
__device__ __forceinline__ int gu_first(int s, int tokens) {
  return s < kGuBlocks ? 0 : gu_half_tokens(tokens);
}
__device__ __forceinline__ int gu_count(int s, int tokens) {
  return s < kGuBlocks ? gu_half_tokens(tokens) : tokens - gu_half_tokens(tokens);
}
__device__ __forceinline__ int gu_box(int tokens) { return min(gu_half_tokens(tokens), kWaveTokens); }
__device__ __forceinline__ int gu_waves(int n) { return (n + kWaveTokens - 1) / kWaveTokens; }

// ---- Shared up/gate producers ----
// Warp 0: weight scales; warp 1: input scales; warp 2 lane 0: values.
__device__ inline void shared_gu_produce(KernelArgs const &k, int s, int ptid, uint32_t tmem,
                                         uint32_t generation) {
  Args const &a = k.a;
  int const tokens = a.tokens, lane = ptid & 31, warp = ptid / 32;
  int const box = gu_box(tokens), first = gu_first(s, tokens), n = gu_count(s, tokens);
  int const waves = gu_waves(n), pages = waves * (H / 128);
  if (ptid == 0)
    wait_packed(a, generation);
  producer_sync();
  int const row = gu_block(s) * kGuChannels;
  if (warp == 0) {
    // Native SFA lane l carries weight rows l, l+32 (gate channels) and
    // l+64, l+96 (up channels) of the block. The raw words of the next two
    // items (four pages) are requested before the current two are staged,
    // so no item waits on a global load.
    auto load_raw = [&](int page0, uint4 (&raw)[4]) {
#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk) {
        int const m = lane + chunk * 32;
        int const logical = row + (m & 63) + (m >= 64 ? I : 0);
        raw[chunk] = *reinterpret_cast<uint4 const *>(a.shared_fc1_sf + size_t(logical) * (H / 32) +
                                                      page0 * 4);
      }
    };
    // The weight scales are the same in every wave (pages count across them).
    constexpr int kRawPages = 4;
    static_assert((H / 128) % kRawPages == 0);
    uint4 raw[4], next[4];
    load_raw(0, raw);
#pragma unroll 1
    for (int page0 = 0; page0 < pages; page0 += kRawPages) {
      if (page0 + kRawPages < pages)
        load_raw((page0 + kRawPages) % (H / 128), next);
#pragma unroll
      for (int j = 0; j < kRawPages; j += kSgPages) {
        int const item = (page0 + j) / kSgPages, slot = item % kSgSlots;
        if (item >= kSgSlots)
          wait_bar(bar(kSgEmpty + slot * 8), ((item / kSgSlots) - 1) & 1);
#pragma unroll
        for (int sub = 0; sub < kSgPages; ++sub) {
          int const q = j + sub;
          uint32_t code[4];
#pragma unroll
          for (int chunk = 0; chunk < 4; ++chunk) {
            uint4 const bits = raw[chunk];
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
#pragma unroll
      for (int chunk = 0; chunk < 4; ++chunk)
        raw[chunk] = next[chunk];
    }
  } else if (warp == 1) {
    // Native SFB lane l carries the wave's tokens l and l + 32. Their input
    // scales are read from global memory once per wave and staged, so no
    // item waits on a global load (each lane restages only its own words).
    uint32_t *const staged = smem_at<uint32_t>(kSgInSf);
#pragma unroll 1
    for (int w = 0; w < waves; ++w) {
      for (int half = 0; half < 2; ++half) {
        constexpr int kWords = H / 128, kVectors = kWords / 4;
        int const local_t = kWaveTokens * w + lane + 32 * half;
        uint4 v[kVectors];
        uint4 const *src = reinterpret_cast<uint4 const *>(shared_input_sf(a) +
                                                           size_t(first + local_t) * (H / 32));
#pragma unroll
        for (int q = 0; q < kVectors; ++q)
          v[q] = local_t < n ? src[q] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int q = 0; q < kVectors; ++q) {
          staged[((4 * q + 0) * 2 + half) * 32 + lane] = v[q].x;
          staged[((4 * q + 1) * 2 + half) * 32 + lane] = v[q].y;
          staged[((4 * q + 2) * 2 + half) * 32 + lane] = v[q].z;
          staged[((4 * q + 3) * 2 + half) * 32 + lane] = v[q].w;
        }
      }
      for (int local = 0; local < kSgItems; ++local) {
        int const item = w * kSgItems + local, slot = item % kSgSlots;
        uint32_t lo[kSgPages], hi[kSgPages];
#pragma unroll
        for (int sub = 0; sub < kSgPages; ++sub) {
          lo[sub] = staged[((local * kSgPages + sub) * 2 + 0) * 32 + lane];
          hi[sub] = staged[((local * kSgPages + sub) * 2 + 1) * 32 + lane];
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
    }
  } else if (ptid == 64) {
    for (int item = 0; item < waves * kSgItems; ++item) {
      int const slot = item % kSgSlots, local = item % kSgItems;
      if (item >= kSgSlots)
        wait_bar(bar(kSgEmpty + slot * 8), ((item / kSgSlots) - 1) & 1);
      uint32_t const full = bar(kSgFull + slot * 8);
      expect_bytes(full, kSgPages * (kSgA + 128 * box));
      tensor_load5(sg_slot(slot), &k.maps.map[SharedFc1Value], 0, 0, 0, gu_block(s),
                   local * kSgPages, full);
      tensor_load3(sg_slot(slot) + kSgB, &k.maps.map[SharedInputValue], 0,
                   first + kWaveTokens * (item / kSgItems), local * kSgPages, full, false);
    }
  }
}

// ---- Shared up/gate MMAs of one wave of the CTA's token half: two issuers,
// two K32-phase chains each (N = the wave's tokens, B pages of `box` rows) ----
__device__ inline void shared_gu_issue(int n, int box, uint32_t tmem, int half, int w) {
  for (int local = 0; local < kSgItems; ++local) {
    int const item = w * kSgItems + local, slot = item % kSgSlots;
    wait_bar(bar(kSgFull + slot * 8), (item / kSgSlots) & 1);
    fence_after();
    uint8_t const *page = sg_slot(slot);
#pragma unroll
    for (int sub = 0; sub < kSgPages; ++sub) {
      uint32_t const sfa = tmem + kSgBank + (slot * kSgPages + sub) * 8, sfb = sfa + 4;
      uint64_t const ad = value_desc(page + sub * kSgA);
      uint64_t const bd = value_desc(page + kSgB + sub * 128 * box);
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        int const kk = half + j;
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8(tmem + kk * kSgChain, ad + uint64_t(kk * 2), bd + uint64_t(kk * 2), sfa | word,
                 sfb | word, local != 0 || sub != 0, uint32_t(kk), n);
      }
    }
    commit(bar(kSgEmpty + slot * 8));
  }
}

// The two MXFP8 groups of the CTA's 64 channels of token t (lane j holds
// channels 64b + j and 64b + 32 + j: the b1 kernel's
// quantization, no cross-CTA exchange).
__device__ inline void quantize_shared64(Args const &a, int s, int t, float const *activated) {
  int const lane = threadIdx.x & 31, c0 = gu_block(s) * kGuChannels;
#pragma unroll
  for (int j = 0; j < 2; ++j)
    shared_tc::quantize(activated[32 * j + lane], shared_mid(a) + size_t(t) * I,
                        shared_mid_sf(a) + size_t(t) * (I / 32), c0 + 32 * j + lane);
}

// ---- Shared up/gate consumers: the MMAs of the CTA's token half, then the
// epilogue per 8-token block ----
__device__ inline void shared_gu_consume(Args const &a, int s, uint32_t tmem, uint32_t generation) {
  int const tid = threadIdx.x, tokens = a.tokens;
  int const box = gu_box(tokens), first = gu_first(s, tokens), half_n = gu_count(s, tokens);
  int const waves = gu_waves(half_n);
  float *const bridge = smem_at<float>(kSharedBridge);
  // Warp q of each four: TMEM lanes 32q.. = gate channels 0-31 / 32-63, up
  // channels 0-31 / 32-63 of the block.
  int const warp = tid >> 5, q = warp & 3, t4 = 4 * (warp >> 2);
  int const ch = 32 * (q & 1) + (tid & 31);
  bool const up = q >= 2;
#pragma unroll 1
  for (int w = 0; w < waves; ++w) {
  int const n = min(kWaveTokens, half_n - kWaveTokens * w), wave_first = first + kWaveTokens * w;
  if ((tid < 32 || (tid >= 64 && tid < 96)) && elect_one()) {
    int const half = tid < 32 ? 0 : 2;
    shared_gu_issue(n, box, tmem, half, w);
    // Both issuers' final commits of the wave flip the last EMPTY phase of
    // every slot (the issue waited on FULL of the wave's last items, so at
    // least the phase before it has completed: the wait cannot pass early).
    if (half == 0)
      for (int slot = 0; slot < kSgSlots; ++slot)
        wait_bar(bar(kSgEmpty + slot * 8), sg_last_parity());
  }
  consumer_sync();
  fence_after();
  for (int block = 0; block < n / kChunk; ++block) {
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
      bridge[512 + t * 64 + ch] =
          up ? shared_tc::activation(other, own) : shared_tc::activation(own, other);
    }
    consumer_sync();
    quantize_shared64(a, s, wave_first + block * kChunk + warp, bridge + 512 + warp * 64);
    consumer_sync();
  }
  // The next wave's MMAs (accumulate = false) follow every drain of this one.
  if (w + 1 < waves) {
    fence_before();
    consumer_sync();
  }
  }
  fence_before();
  asm volatile("fence.proxy.async.global;" ::: "memory");
  publish_consumers_at(gu_flag(a, s), generation);
}

// ---- Shared down ----
// Producer warps: retire the up/gate ring; per wave, request the wave's
// shared intermediate (and, once, this CTA's weight scales), stream four K384
// tiles through three pages, and stage the scales in tensor memory.
__device__ inline void shared_down_produce(KernelArgs const &k, int s, int ptid, uint32_t tmem,
                                           uint32_t generation) {
  Args const &a = k.a;
  int const tokens = a.tokens, lane = ptid & 31;
  int const waves = shared_waves(tokens), box = wave_box(tokens);
  uint8_t *const smem = dynamic_smem();
  if (ptid < kShared)
    wait_flag(gu_flag(a, ptid), generation);
  producer_sync();
  // Item n of the call: tile n % kSdItems of wave n / kSdItems.
  auto request = [&](int n) {
    int const slot = n % kSdPages;
    if (n >= kSdPages)
      wait_bar(bar(kSdEmpty + slot * 8), ((n / kSdPages) - 1) & 1);
    uint32_t const full = bar(kSdFull + slot * 8);
    expect_bytes(full, kSdPageBytes);
    tensor_load3(smem + kRing + slot * kSdPageBytes, &k.maps.map[SharedFc2Value], 0,
                 s * kSharedRows + (n % kSdItems) * 128, 0, full, true);
  };
  uint8_t const *raw = smem + kSdRaw;
  uint8_t const *input_scales = smem + kSdInputScale;
  uint32_t const partition = lane_base(ptid / 32);
  for (int w = 0; w < waves; ++w) {
    int const t0 = w * kWaveTokens, n = wave_tokens(tokens, w);
    if (ptid == 0) {
      if (w == 0) {
        for (int slot = 0; slot < kSgSlots; ++slot)
          wait_bar(bar(kSgEmpty + slot * 8), sg_last_parity());
      } else {
        // The previous wave's MMAs have read its token rows and scales.
        wait_bar(bar(kSdTile), (w - 1) & 1);
      }
      uint32_t const loaded = bar(kSdLoaded);
      constexpr int raw_bytes = kSharedRows * (I / 32);
      expect_bytes(loaded, (w == 0 ? raw_bytes : 0) + n * (I / 32) + box * I);
      if (w == 0)
        bulk_load_ef(smem + kSdRaw, a.shared_fc2_sf + size_t(s) * raw_bytes, raw_bytes, loaded);
      bulk_load(smem + kSdInputScale, shared_mid_sf(a) + size_t(t0) * (I / 32), n * (I / 32),
                loaded);
      tensor_load3(smem + kSdB, &k.maps.map[SharedMidValue], 0, t0, 0, loaded, false);
      for (int item = w * kSdItems; item < w * kSdItems + kSdPages; ++item)
        request(item);
    }
    __syncwarp();
    wait_bar(bar(kSdLoaded), w & 1);
    if (w == 0)
      for (int tile = 0; tile < kSharedTiles; ++tile)
        for (int p = 0; p < I / 128; ++p) {
          uint32_t v[4];
#pragma unroll
          for (int j = 0; j < 4; ++j)
            v[j] = *reinterpret_cast<uint32_t const *>(
                raw + (tile * 128 + lane + 32 * j) * (I / 32) + p * 4);
          tmem_store4(tmem + partition + kSdSfa + tile * 12 + p * 4, v[0], v[1], v[2], v[3]);
        }
    for (int p = 0; p < I / 128; ++p) {
      uint32_t const lo =
          lane < n ? *reinterpret_cast<uint32_t const *>(input_scales + lane * (I / 32) + p * 4)
                   : 0u;
      uint32_t const hi =
          lane + 32 < n
              ? *reinterpret_cast<uint32_t const *>(input_scales + (lane + 32) * (I / 32) + p * 4)
              : 0u;
      tmem_store4(tmem + partition + kSdSfb + p * 4, lo, hi, 0u, 0u);
    }
    tmem_wait_store();
    fence_before();
    producer_sync();
    if (ptid == 0) {
      arrive_bar(bar(kSdScales));
      for (int item = w * kSdItems + kSdPages; item < (w + 1) * kSdItems; ++item)
        request(item);
    }
  }
}

__device__ inline void shared_down_consume(Args const &a, int s, uint32_t tmem,
                                           uint32_t generation) {
  int const tid = threadIdx.x, tokens = a.tokens, warp = tid >> 5;
  int const waves = shared_waves(tokens), box = wave_box(tokens);
  uint8_t *const smem = dynamic_smem();
  uint16_t *const partials = shared_partials(a);
  for (int w = 0; w < waves; ++w) {
    int const t0 = w * kWaveTokens, n = wave_tokens(tokens, w);
    if (tid < 32 && elect_one()) {
      wait_bar(bar(kSdScales), w & 1);
      fence_after();
      for (int tile = 0; tile < kSdItems; ++tile) {
        int const item = w * kSdItems + tile, slot = item % kSdPages;
        wait_bar(bar(kSdFull + slot * 8), (item / kSdPages) & 1);
        fence_after();
        uint8_t const *page = smem + kRing + slot * kSdPageBytes;
#pragma unroll
        for (int kp = 0; kp < I / 128; ++kp) {
          uint64_t const ad = value_desc(page + kp * 16384);
          uint64_t const bd = value_desc(smem + kSdB + kp * 128 * box);
#pragma unroll
          for (int phase = 0; phase < 4; ++phase)
            mma_mxf8(tmem + kSdAcc + tile * kSgChain, ad + uint64_t(phase * 2),
                     bd + uint64_t(phase * 2), tmem + kSdSfa + tile * 12 + kp * 4,
                     tmem + kSdSfb + kp * 4, kp != 0 || phase != 0, uint32_t(phase), n);
        }
        commit(bar(kSdEmpty + slot * 8));
      }
      commit(bar(kSdTile));
    }
    __syncwarp();
    if (tid < 128) {
      wait_bar(bar(kSdTile), w & 1);
      fence_after();
      for (int tile = 0; tile < kSharedTiles; ++tile) {
        int const row = s * kSharedRows + tile * 128 + tid;
        for (int block = 0; block < n / kChunk; ++block) {
          float v[8];
          tmem_load8(tmem + kSdAcc + tile * kSgChain + block * kChunk + lane_base(warp), v);
#pragma unroll
          for (int c = 0; c < kChunk; ++c) {
            uint16_t bits;
            asm("cvt.rn.bf16.f32 %0,%1;" : "=h"(bits) : "f"(v[c]));
            partials[size_t(t0 + block * kChunk + c) * H + row] = bits;
          }
        }
      }
      fence_before();
    }
    // The next wave's MMAs follow every drain of this one.
    if (w + 1 < waves)
      consumer_sync();
  }
  publish_consumers_at(down_flag(a, s), generation);
}
} // namespace mega_moe_b5_16::kernels
