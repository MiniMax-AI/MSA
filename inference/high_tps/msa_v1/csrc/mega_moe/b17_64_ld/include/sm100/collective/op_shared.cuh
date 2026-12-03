#pragma once
#include "include/sm100/collective/op_input_pack.cuh"
#include "include/sm100/common/tc.cuh"
#include "include/sm100/common/tma.cuh"

namespace mega_moe_b17_64_ld::kernels {
// Shared expert on eighteen CTAs (layout.hpp): CTA s owns the 64-channel
// up/gate block s % 6 for token part s / 6, and the down jobs s, s + kShared,
// ... (one FC2 unit and 64 call tokens each). Every token column accumulates
// in a fixed order: four K32-phase chains over the K128 pages for up/gate,
// one K32 chain for down.
__device__ __forceinline__ uint8_t *shared_mid(Args const &a) { return arena(a) + kSharedMid; }
__device__ __forceinline__ uint8_t *shared_mid_sf(Args const &a) {
  return arena(a) + kSharedMidScale;
}
__device__ __forceinline__ uint8_t *sg_slot(int slot) {
  return dynamic_smem() + kRing + slot * kSgSlotBytes;
}

// The shared expert's weights do not depend on the routes: once the router's
// weight pages have landed (the last expert tile's router CTA of K split
// s % kRouterSplits has its pages: every router job requested its pages at
// entry, so the prefetch never queues ahead of them; it streams while the
// router computes), or at once in calls of at most kEntryReleaseTokens tokens
// (layout.hpp), consumer warp 7 prefetches a third of its block's rows into
// L2 (the three parts of a block share them), so the up/gate and down rings
// stream from L2 instead of competing with the routed weight stream. Lane l
// issues one contiguous 32 KiB piece: every third piece of the block's FC1 gate
// and up values (2 x 12 pieces) and FC2 values (12 pieces); part 0 the two FC1
// scale panels, part 1 the FC2 scale panel.
__device__ inline void shared_prefetch(Args const &a, int s, int lane, uint32_t generation) {
  int const block = s % kGuBlocks, part = s / kGuBlocks;
  constexpr uint32_t kPiece = 32768;
  constexpr uint32_t kFc1Half = uint32_t(kGuChannels) * H, kFc2Bytes = uint32_t(kSharedRows) * I;
  constexpr int kFc1Pieces = kFc1Half / kPiece, kFc2Pieces = kFc2Bytes / kPiece;
  static_assert(kFc1Pieces * kPiece == kFc1Half && kFc2Pieces * kPiece == kFc2Bytes &&
                kFc1Pieces % kSharedParts == 0 && kFc2Pieces % kSharedParts == 0 &&
                (2 * kFc1Pieces + kFc2Pieces) / kSharedParts + 2 <= 32);
  constexpr int kOwnFc1 = 2 * kFc1Pieces / kSharedParts, kOwnFc2 = kFc2Pieces / kSharedParts;
  if (lane == 0 && a.tokens > kEntryReleaseTokens) {
    uint32_t const *const landed = flag(a, kRouterLanded, s % kRouterSplits);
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
  if (lane < kOwnFc1) {
    int const index = part + kSharedParts * lane, half = index / kFc1Pieces,
              piece = index % kFc1Pieces;
    src = a.shared_fc1 + (size_t(half) * I + size_t(block) * kGuChannels) * H +
          size_t(piece) * kPiece;
    bytes = kPiece;
  } else if (lane < kOwnFc1 + kOwnFc2) {
    int const piece = part + kSharedParts * (lane - kOwnFc1);
    src = a.shared_fc2 + size_t(block) * kFc2Bytes + size_t(piece) * kPiece;
    bytes = kPiece;
  } else if (part == 0 && lane < kOwnFc1 + kOwnFc2 + 2) {
    int const half = lane - kOwnFc1 - kOwnFc2;
    src = a.shared_fc1_sf + (size_t(half) * I + size_t(block) * kGuChannels) * (H / 32);
    bytes = kGuChannels * (H / 32);
  } else if (part == 1 && lane == kOwnFc1 + kOwnFc2) {
    src = a.shared_fc2_sf + size_t(block) * kSharedRows * (I / 32);
    bytes = kSharedRows * (I / 32);
  }
  if (bytes)
    asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(src), "r"(bytes) : "memory");
}

// The block's up/gate weights are read only by its three token parts' up/gate
// streams: once all three have published their up/gate outputs (gu flags),
// each part's CTA reads the third of the block's FC1 weight pieces it
// prefetched (shared_prefetch) once more with the evict-first policy, so
// those dead lines stop holding normal-priority L2 space for the
// rest of the call (the routed stream's head-prefetched FC1 scales and the
// combine records keep it). Plain reads of the weights (no write); eight
// independent loads per piece and lane, consumed once at the end.
__device__ inline void shared_demote(Args const &a, int s, int lane, uint32_t generation) {
  int const block = s % kGuBlocks, part = s / kGuBlocks;
  constexpr uint32_t kPiece = 32768;
  constexpr uint32_t kFc1Half = uint32_t(kGuChannels) * H;
  constexpr int kFc1Pieces = kFc1Half / kPiece, kOwnFc1 = 2 * kFc1Pieces / kSharedParts;
  constexpr int kLines = kPiece / 128 / 32;
  static_assert(kLines * 32 * 128 == kPiece && kOwnFc1 * kSharedParts == 2 * kFc1Pieces);
  if (lane < kSharedParts)
    wait_flag(gu_flag(a, block + kGuBlocks * lane), generation);
  __syncwarp();
  uint64_t const policy = evict_first_policy();
  uint32_t sink = 0;
#pragma unroll 1
  for (int i = 0; i < kOwnFc1; ++i) {
    int const index = part + kSharedParts * i, half = index / kFc1Pieces,
              piece = index % kFc1Pieces;
    uint8_t const *const src = a.shared_fc1 + (size_t(half) * I + size_t(block) * kGuChannels) * H +
                               size_t(piece) * kPiece;
    uint32_t v[kLines];
#pragma unroll
    for (int l = 0; l < kLines; ++l)
      asm volatile("ld.global.L2::cache_hint.u32 %0,[%1],%2;"
                   : "=r"(v[l])
                   : "l"(src + size_t(lane + 32 * l) * 128), "l"(policy)
                   : "memory");
#pragma unroll
    for (int l = 0; l < kLines; ++l)
      sink ^= v[l];
  }
  asm volatile("" ::"r"(sink));
}

// A token part's tokens in waves of at most kWaveTokens: wave w holds the
// part's tokens kWaveTokens w .. min(kWaveTokens (w + 1), n) - 1 (every wave
// but the last is full). The TMA boxes hold min(part_max(T), kWaveTokens)
// token rows; rows beyond a wave are never multiplied, rows beyond T are
// zero-filled. Ring items and barrier phases count across the waves of the
// call.
__device__ __forceinline__ int part_waves(int n) { return (n + kWaveTokens - 1) / kWaveTokens; }
static_assert(kSgItems % kSgSlots == 0 && (kSgItems / kSgSlots) % 2 == 0);
// The parity of the last EMPTY phase of every up/gate slot, after any number
// of up/gate waves (each wave completes an even number of phases per slot).
__device__ __forceinline__ uint32_t sg_last_parity() {
  return uint32_t((kSgItems / kSgSlots) - 1) & 1u;
}
// Work of shared CTA s: its block (channel block of up/gate, row group of
// down), and the first token and token count of its part.
__device__ __forceinline__ int gu_block(int s) { return s % kGuBlocks; }
__device__ __forceinline__ int gu_first(int s, int tokens) {
  return part_first(s / kGuBlocks, tokens);
}
__device__ __forceinline__ int gu_count(int s, int tokens) {
  return part_first(s / kGuBlocks + 1, tokens) - gu_first(s, tokens);
}
__device__ __forceinline__ int gu_box(int tokens) { return min(part_max(tokens), kWaveTokens); }
__device__ __forceinline__ int gu_waves(int n) { return part_waves(n); }

// ---- Shared up/gate producers ----
// Warp 0: weight scales; warp 1: input scales; warp 2 lane 0: values.
__device__ inline void shared_gu_produce(KernelArgs const &k, int s, int ptid, uint32_t tmem,
                                         uint32_t generation) {
  Args const &a = k.a;
  int const tokens = a.tokens, lane = ptid & 31, warp = ptid / 32;
  int const box = gu_box(tokens), first = gu_first(s, tokens), n = gu_count(s, tokens);
  int const waves = gu_waves(n), pages = waves * (H / 128);
  // Only this CTA's token part is multiplied (the TMA boxes' rows beyond a
  // wave are loaded but never used, and the input scales are read for the
  // part's tokens only): its packed inputs are awaited, not the whole call's,
  // so a part whose tokens are packed early (the rank's own group) starts
  // early and its shared partials (and the combine pushes that wait on
  // them) are ready earlier.
  // The peer group's tokens all share one flag (its last packer's release):
  // one thread polls it, not every thread holding a peer token (a part of
  // peer tokens would otherwise keep ~128 acquiring pollers per shared CTA on
  // that one line until the peer's pack completes, through the router and
  // route exchange). This group's tokens were packed by the pack CTAs (item i
  // on pack CTA i % kPackCtas), each of which publishes all of its items after
  // one release: thread p < kPackCtas polls pack CTA p's first-item flag (it
  // implies all of that CTA's rows; a superset of the part's packers), with
  // relaxed loads and one acquire, instead of one acquiring poller per token.
  int const own = own_group(a), peer_begin = group_begin(a, own ^ 1),
            peer_end = group_end(a, own ^ 1);
  int const own_begin = group_begin(a, own), own_end = group_end(a, own);
  bool const has_own = first < own_end && first + n > own_begin;
  uint32_t const *const own_flag = has_own && ptid < kPackCtas && ptid < own_end - own_begin
                                       ? input_flag(a, own_begin + ptid)
                                       : nullptr;
  uint32_t const *const peer_flag = ptid == 0 && first < peer_end && first + n > peer_begin
                                        ? input_flag(a, max(first, peer_begin))
                                        : nullptr;
  for (;;) {
    uint32_t own_value = generation, peer_value = generation;
    if (own_flag)
      asm volatile("ld.relaxed.sys.global.u32 %0,[%1];"
                   : "=r"(own_value)
                   : "l"(own_flag)
                   : "memory");
    if (peer_flag)
      asm volatile("ld.relaxed.sys.global.u32 %0,[%1];"
                   : "=r"(peer_value)
                   : "l"(peer_flag)
                   : "memory");
    if (int32_t(own_value - generation) >= 0 && int32_t(peer_value - generation) >= 0)
      break;
    __nanosleep(64);
  }
  asm volatile("fence.acquire.sys;" ::: "memory");
  producer_sync();
  // Rows packed by the peer rank were acquired at system scope through the
  // generic proxy; the tensor copies below read them through the async proxy.
  asm volatile("fence.proxy.async.global;" ::: "memory");
  uint32_t const parity = generation & 1u;
  int const row = gu_block(s) * kGuChannels;
  if (warp == 0) {
    // Native SFA lane l carries weight rows l, l+32 (gate channels) and
    // l+64, l+96 (up channels) of the block. The raw words of the next two
    // items (four pages) are requested before the current two are staged,
    // so no item waits on a global load.
    auto load_raw = [&](int page0, uint4(&raw)[4]) {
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
    // Native SFB lane l carries the wave's tokens l, l + 32 and l + 64. Their
    // input scales are read from global memory once per wave and staged, so
    // no item waits on a global load (each lane restages only its own words).
    uint32_t *const staged = smem_at<uint32_t>(kSgInSf);
#pragma unroll 1
    for (int w = 0; w < waves; ++w) {
      for (int half = 0; half < kWaveLanes; ++half) {
        constexpr int kWords = H / 128, kVectors = kWords / 4;
        int const local_t = kWaveTokens * w + lane + 32 * half;
        uint4 v[kVectors];
        uint4 const *src = reinterpret_cast<uint4 const *>(
            shared_input_sf(packed_slab(arena(a), parity)) + size_t(first + local_t) * (H / 32));
#pragma unroll
        for (int q = 0; q < kVectors; ++q)
          v[q] = local_t < n ? src[q] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
        for (int q = 0; q < kVectors; ++q) {
          staged[((4 * q + 0) * kWaveLanes + half) * 32 + lane] = v[q].x;
          staged[((4 * q + 1) * kWaveLanes + half) * 32 + lane] = v[q].y;
          staged[((4 * q + 2) * kWaveLanes + half) * 32 + lane] = v[q].z;
          staged[((4 * q + 3) * kWaveLanes + half) * 32 + lane] = v[q].w;
        }
      }
      for (int local = 0; local < kSgItems; ++local) {
        int const item = w * kSgItems + local, slot = item % kSgSlots;
        uint32_t lo[kSgPages], hi[kSgPages], top[kSgPages];
        static_assert(kWaveLanes == 3);
#pragma unroll
        for (int sub = 0; sub < kSgPages; ++sub) {
          lo[sub] = staged[((local * kSgPages + sub) * kWaveLanes + 0) * 32 + lane];
          hi[sub] = staged[((local * kSgPages + sub) * kWaveLanes + 1) * 32 + lane];
          top[sub] = staged[((local * kSgPages + sub) * kWaveLanes + 2) * 32 + lane];
        }
        if (item >= kSgSlots)
          wait_bar(bar(kSgEmpty + slot * 8), ((item / kSgSlots) - 1) & 1);
#pragma unroll
        for (int sub = 0; sub < kSgPages; ++sub)
          *reinterpret_cast<uint4 *>(sg_slot(slot) + kSgSfb + sub * 512 + lane * 16) =
              make_uint4(lo[sub], hi[sub], top[sub], 0u);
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
      tensor_load5_keep(sg_slot(slot), &k.maps.map[SharedFc1Value], 0, 0, 0, gu_block(s),
                        local * kSgPages, full);
      tensor_load4(sg_slot(slot) + kSgB, &k.maps.map[SharedInputValue], 0,
                   first + kWaveTokens * (item / kSgItems), local * kSgPages, int(parity), full);
    }
  }
}

// ---- Shared up/gate MMAs of one wave of the CTA's token part: two issuers,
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
// channels 64b + j and 64b + 32 + j: both groups are CTA-local, no
// cross-CTA exchange).
__device__ inline void quantize_shared64(Args const &a, int s, int t, float const *activated) {
  int const lane = threadIdx.x & 31, c0 = gu_block(s) * kGuChannels;
#pragma unroll
  for (int j = 0; j < 2; ++j)
    shared_tc::quantize(activated[32 * j + lane], shared_mid(a) + size_t(t) * I,
                        shared_mid_sf(a) + size_t(t) * (I / 32), c0 + 32 * j + lane);
}

// ---- Shared up/gate consumers: the MMAs of the CTA's token part, then the
// epilogue in rounds of kSgRoundTokens tokens, per wave ----
__device__ inline void shared_gu_consume(Args const &a, int s, uint32_t tmem, uint32_t generation) {
  int const tid = threadIdx.x, tokens = a.tokens;
  int const box = gu_box(tokens), first = gu_first(s, tokens), half_n = gu_count(s, tokens);
  int const waves = gu_waves(half_n);
  // Rounds of kSgRoundTokens tokens: the gate/up exchange, then the activated
  // values ([token][64 channels] each).
  float *const exchange = smem_at<float>(kSgBridge);
  float *const activated = exchange + kSgRoundTokens * kGuChannels;
  // Warp q of each four: TMEM lanes 32q.. = gate channels 0-31 / 32-63, up
  // channels 0-31 / 32-63 of the block; warps 0-3 hold round tokens 0..15,
  // warps 4-7 round tokens 16..31.
  int const warp = tid >> 5, q = warp & 3, h = warp >> 2;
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
#pragma unroll 1
    for (int r0 = 0; r0 < n; r0 += kSgRoundTokens) {
      int const rn = min(kSgRoundTokens, n - r0);
      // Sixteen columns per chain (a round's columns beyond the wave lie inside
      // the chain and are never quantized).
      uint32_t const address = tmem + (uint32_t(q) << 21) + r0 + 16 * h;
      float p[4][16];
#pragma unroll
      for (int chain = 0; chain < 4; ++chain)
        tmem_load16(address + chain * kSgChain, p[chain]);
      tmem_wait_load();
      // Sum the four K32-phase chains in FP32, in a fixed order.
      float v[16];
#pragma unroll
      for (int j = 0; j < 16; ++j)
        v[j] = (p[0][j] + p[1][j]) + (p[2][j] + p[3][j]);
        // The gate warps activate tokens 0..7 of their sixteen, the up warps
        // tokens 8..15: each hands the other the values it does not keep.
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int const t = 16 * h + (up ? j : j + 8);
        exchange[t * kGuChannels + ch] = up ? v[j] : v[j + 8];
      }
      consumer_sync();
#pragma unroll
      for (int j = 0; j < 8; ++j) {
        int const t = 16 * h + (up ? j + 8 : j);
        float const own = up ? v[j + 8] : v[j], other = exchange[t * kGuChannels + ch];
        activated[t * kGuChannels + ch] =
            up ? shared_tc::activation(other, own) : shared_tc::activation(own, other);
      }
      consumer_sync();
      for (int t = warp; t < rn; t += 8)
        quantize_shared64(a, s, wave_first + r0 + t, activated + t * kGuChannels);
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

// ---- Shared down: jobs (FC2 unit u, 64-token block b), unit-major ----
// Job x of a call of T tokens: unit x / B, block x % B (B = ceil(T / 64)), the
// 768 rows of unit u (six 128-row tiles, each one K32 chain per token, so
// the grouping of tokens changes no arithmetic) for call tokens
// 64b..min(64b + 64, T) - 1. Shared CTA s runs jobs s, s + kShared, ...: the units
// complete in FC2 pass order, and each job's rows go out as flag-in-data
// records in the routed FC2 records' layout, so a combine push waits only for
// its own segment's shared rows.
__device__ __forceinline__ int sd_blocks(int tokens) {
  return (tokens + kSdBlockTokens - 1) / kSdBlockTokens;
}
// The jobs of shared CTA s: s, s + kShared, ... below kFc2Units * B.
__device__ __forceinline__ int sd_jobs(int s, int tokens) {
  int const jobs = kFc2Units * sd_blocks(tokens);
  return s < jobs ? (jobs - s + kShared - 1) / kShared : 0;
}
// The token part holding call token t.
__device__ __forceinline__ int part_of(int t, int tokens) {
  return t >= part_first(2, tokens) ? 2 : t >= part_first(1, tokens) ? 1 : 0;
}
// Shared record of call token t, FC2 unit u, accumulator lane j: {BF16 rows
// 768u + 256p + 2j + r (m = 2p + r = 0..5), generation}.
__device__ __forceinline__ uint8_t *shared_record(Args const &a, int t, int u, int j) {
  return arena(a) + kSharedRecords + ((size_t(t) * kFc2Units + u) * 128 + j) * 16;
}
__device__ __forceinline__ uint32_t shared_bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// Producer warps: retire the up/gate ring; per job, request the unit's six
// tiles through the three-page ring (the first three as soon as the previous
// job's last three tiles retire), wait for the block's intermediate rows (the
// up/gate CTAs of the parts it overlaps), load them with the unit's weight
// scales and the block's input scales once the previous job's MMAs retired,
// and stage the scales in tensor memory.
__device__ inline void shared_down_produce(KernelArgs const &k, int s, int ptid, uint32_t tmem,
                                           uint32_t generation) {
  Args const &a = k.a;
  int const tokens = a.tokens, lane = ptid & 31;
  int const blocks = sd_blocks(tokens), mine = sd_jobs(s, tokens);
  uint8_t *const smem = dynamic_smem();
  // Ring item i: tile i % 6 of this CTA's job i / 6.
  auto request = [&](int i) {
    int const slot = i % kSdPages, x = s + kShared * (i / kSdUnitTiles), u = x / blocks;
    if (i >= kSdPages)
      wait_bar(bar(kSdEmpty + slot * 8), ((i / kSdPages) - 1) & 1);
    uint32_t const full = bar(kSdFull + slot * 8);
    expect_bytes(full, kSdPageBytes);
    // Tile m = 2p + r of FC2 unit u: its rows 768u + 256p + 2i + r.
    int const m = i % kSdUnitTiles;
    tensor_load4(smem + kRing + slot * kSdPageBytes, &k.maps.map[SharedFc2Value], 0, m & 1,
                 (u * kFc2Rows + (m >> 1) * 256) / 2, 0, full);
  };
  // The down ring and operands overlay the up/gate ring, and the down scales
  // the up/gate scale banks: their last readers (the up/gate MMAs) retire first.
  if (ptid == 0)
    for (int slot = 0; slot < kSgSlots; ++slot)
      wait_bar(bar(kSgEmpty + slot * 8), sg_last_parity());
  uint8_t const *raw = smem + kSdRaw;
  uint8_t const *input_scales = smem + kSdInputScale;
  uint32_t const partition = lane_base(ptid / 32);
  int const box = min(kSdBlockTokens, tokens);
#pragma unroll 1
  for (int job = 0; job < mine; ++job) {
    int const x = s + kShared * job, u = x / blocks, b = x - u * blocks;
    int const t0 = b * kSdBlockTokens, n = min(kSdBlockTokens, tokens - t0);
    if (ptid == 0)
      for (int m = 0; m < kSdPages; ++m)
        request(job * kSdUnitTiles + m);
    // The block's intermediate rows: written by the up/gate CTAs of the
    // token parts it overlaps.
    {
      int const p0 = part_of(t0, tokens), p1 = part_of(t0 + n - 1, tokens);
      if (ptid < (p1 - p0 + 1) * kGuBlocks)
        wait_flag(gu_flag(a, p0 * kGuBlocks + ptid), generation);
    }
    producer_sync();
    // The block's packed shared input rows (values and scales) are read only
    // by the up/gate CTAs of its token parts, all published now: CTA s < B
    // (its first job is block s) drops block s's rows from L2 without writing
    // them back (the slab is rewritten two calls later; a write-back would
    // compete with the routed weight stream).
    if (job == 0 && s < blocks) {
      uint8_t *const slab = packed_slab(arena(a), generation & 1u);
      int const value_lines = n * (H / 128);
      int const scale_first = (t0 * (H / 32)) / 128, scale_end = ((t0 + n) * (H / 32) + 127) / 128;
      static_assert(H % 128 == 0 && (kSdBlockTokens * (H / 32)) % 128 == 0);
#pragma unroll 1
      for (int l = ptid; l < value_lines; l += kProducers)
        discard_line(shared_input(slab) + size_t(t0) * H + size_t(l) * 128);
#pragma unroll 1
      for (int l = scale_first + ptid; l < scale_end; l += kProducers)
        discard_line(shared_input_sf(slab) + size_t(l) * 128);
    }
    if (ptid == 0) {
      // The previous job's MMAs have read the token rows and the scales.
      if (job > 0)
        wait_bar(bar(kSdTile), (job - 1) & 1);
      uint32_t const loaded = bar(kSdLoaded);
      constexpr int raw_bytes = kFc2Rows * (I / 32);
      expect_bytes(loaded, raw_bytes + n * (I / 32) + box * I);
      bulk_load(smem + kSdRaw, a.shared_fc2_sf + size_t(u) * raw_bytes, raw_bytes, loaded);
      bulk_load(smem + kSdInputScale, shared_mid_sf(a) + size_t(t0) * (I / 32), n * (I / 32),
                loaded);
      tensor_load3(smem + kSdB, &k.maps.map[SharedMidValue], 0, t0, 0, loaded);
    }
    __syncwarp();
    wait_bar(bar(kSdLoaded), job & 1);
    fence_after();
#pragma unroll 1
    for (int tile = 0; tile < kSdUnitTiles; ++tile)
#pragma unroll
      for (int p = 0; p < I / 128; ++p) {
        uint32_t v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          v[j] = *reinterpret_cast<uint32_t const *>(
              raw + ((tile >> 1) * 256 + 2 * (lane + 32 * j) + (tile & 1)) * (I / 32) + p * 4);
        tmem_store4(tmem + partition + kSdSfa + tile * 12 + p * 4, v[0], v[1], v[2], v[3]);
      }
#pragma unroll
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
      for (int m = kSdPages; m < kSdUnitTiles; ++m)
        request(job * kSdUnitTiles + m);
    }
  }
}

// Shared down consumers: per job, the elected issuer runs the six tiles'
// chains (accumulator m = tile m, the job's N tokens) and commits TILE; every
// consumer warp then drains: warps q and q + 4 read lane quadrant q (rows
// 32q.. of every tile) for tokens 0-31 / 32-63 of the block, eight tokens at a
// time, and store each token's record j {rows 256p + 2j + r of the unit (tile
// m = 2p + r), generation}.
// Every consumer meets before the next job's MMAs reuse the accumulators.
__device__ inline void shared_down_consume(Args const &a, int s, uint32_t tmem,
                                           uint32_t generation) {
  int const tid = threadIdx.x, tokens = a.tokens, warp = tid >> 5;
  int const blocks = sd_blocks(tokens), mine = sd_jobs(s, tokens);
  int const box = min(kSdBlockTokens, tokens);
  uint8_t *const smem = dynamic_smem();
#pragma unroll 1
  for (int job = 0; job < mine; ++job) {
    int const x = s + kShared * job, u = x / blocks, b = x - u * blocks;
    int const t0 = b * kSdBlockTokens, n = min(kSdBlockTokens, tokens - t0);
    if (tid < 32 && elect_one()) {
      wait_bar(bar(kSdScales), job & 1);
      fence_after();
      for (int tile = 0; tile < kSdUnitTiles; ++tile) {
        int const item = job * kSdUnitTiles + tile, slot = item % kSdPages;
        wait_bar(bar(kSdFull + slot * 8), (item / kSdPages) & 1);
        fence_after();
        uint8_t const *page = smem + kRing + slot * kSdPageBytes;
#pragma unroll
        for (int kp = 0; kp < I / 128; ++kp) {
          uint64_t const ad = value_desc(page + kp * 16384);
          uint64_t const bd = value_desc(smem + kSdB + kp * 128 * box);
#pragma unroll
          for (int phase = 0; phase < 4; ++phase)
            mma_mxf8(tmem + kSdAcc + tile * kSdBlockTokens, ad + uint64_t(phase * 2),
                     bd + uint64_t(phase * 2), tmem + kSdSfa + tile * 12 + kp * 4,
                     tmem + kSdSfb + kp * 4, kp != 0 || phase != 0, uint32_t(phase), n);
        }
        commit(bar(kSdEmpty + slot * 8));
      }
      commit(bar(kSdTile));
    }
    __syncwarp();
    wait_bar(bar(kSdTile), job & 1);
    fence_after();
    {
      int const quad = warp & 3, half = warp >> 2, row = 32 * quad + (tid & 31);
      int const c_end = min(n, 32 * half + 32);
#pragma unroll 1
      for (int c0 = 32 * half; c0 < c_end; c0 += 8) {
        float v[kSdUnitTiles][8];
#pragma unroll
        for (int m = 0; m < kSdUnitTiles; ++m)
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                       : "=f"(v[m][0]), "=f"(v[m][1]), "=f"(v[m][2]), "=f"(v[m][3]), "=f"(v[m][4]),
                         "=f"(v[m][5]), "=f"(v[m][6]), "=f"(v[m][7])
                       : "r"(tmem + kSdAcc + m * kSdBlockTokens + c0 + lane_base(warp))
                       : "memory");
        tmem_wait_load();
#pragma unroll
        for (int c = 0; c < 8; ++c)
          record_store(shared_record(a, t0 + c0 + c, u, row), shared_bf16x2_rn(v[1][c], v[0][c]),
                       shared_bf16x2_rn(v[3][c], v[2][c]), shared_bf16x2_rn(v[5][c], v[4][c]),
                       generation);
      }
    }
    // The next job's MMAs (accumulate = false) follow every drain of this one.
    fence_before();
    consumer_sync();
  }
}
} // namespace mega_moe_b17_64_ld::kernels
