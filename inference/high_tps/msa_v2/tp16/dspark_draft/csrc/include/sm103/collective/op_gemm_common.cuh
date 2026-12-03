#pragma once

// Shared by the four GEMM OPs: the MXFP8 mainloop, the reduction readout, the activation loaders (each GEMM's input contract)
// and the per-phase prologue, for the K extents 7168 = 3 x 2048 + 1024, 2048 and 1280: full 2048-byte stages take 8 scale
// groups per warp, the tail stage tail / 256 (4 or 5).

#include "collective/op_tp_norm.cuh"
#include "collective/op_weight_stream.cuh"

#include <type_traits>

namespace dspark_draft {
namespace {

__device__ int gemm_gate_word(int g, int grid); // op_weight_producer.cuh

__device__ __forceinline__ float tall_sum(float const *red, int t, int r) {
  int const lane = (r & 7) * 4 + (t >> 1), j = (r >> 3) * 2 + (t & 1);
  float v = red[lane * 4 + j];
#pragma unroll
  for (int w = 1; w < kConsumerWarps; ++w)
    v += red[(w * 32 + lane) * 4 + j];
  return v;
}

__device__ __forceinline__ uint32_t lds_u8(uint32_t addr) {
  uint32_t v;
  asm volatile("ld.shared.u8 %0, [%1];" : "=r"(v) : "r"(addr) : "memory");
  return v;
}

// The unit's MXFP8 product over the full K: every stage of the unit in ring order, warp w taking the scale groups
// gw * w .. gw * w + gw - 1 of each stage. A = weights via ldmatrix from the swizzled stage, B = activation^T, the e4m3
// product of each group as two exact f16 MMAs, the group's two UE8M0 scales applied to the FP32 result before accumulating in
// FP32; the eight warp sums are added in warp order by the readout.
// A GEMM whose K is one stage (o: one 2048-byte stage, 8 groups per warp; down: the 1280-byte tail, 5 groups per warp) reads the
// same activation fragments in every unit: the warp converts them (and loads their scales) once per phase.
template <int G> struct ActFrags {
  static constexpr int kN = (gemm_full_stages(G) == 1 && gemm_tail_bytes(G) == 0) ? kStageRow / (kConsumerWarps * kScaleBlock)
                            : gemm_full_stages(G) == 0                          ? gemm_tail_bytes(G) / (kConsumerWarps * kScaleBlock)
                                                                                 : 0;
  static constexpr int kSlots = kN > 0 ? kN : 1;
  uint32_t lo[kSlots][2], hi[kSlots][2]; // f16x2 of bytes 0, 1 / 2, 3 of the two B registers of group jj
  float2 xs[kSlots];
};
template <int G> __device__ __forceinline__ void load_act_frags(Ctx &c, ActFrags<G> &f) {
  constexpr int kN = ActFrags<G>::kN;
  static_assert(kN > 0, "single-stage GEMMs only");
  int const g8 = c.lane >> 2, tig = c.lane & 3;
  uint32_t const *b_row = reinterpret_cast<uint32_t const *>(c.smem + kSmemAct + g8 * kActRow + tig * 4);
  float2 const *xf = reinterpret_cast<float2 const *>(c.smem + kSmemXf) + tig * kXfStride;
  int const grp = c.warp * kN;
#pragma unroll
  for (int jj = 0; jj < kN; ++jj) {
    uint32_t const b0 = b_row[(grp + jj) * (kScaleBlock / 4)], b1 = b_row[(grp + jj) * (kScaleBlock / 4) + 4];
    e4m3x4_to_f16x2x2(b0, f.lo[jj][0], f.hi[jj][0]);
    e4m3x4_to_f16x2x2(b1, f.lo[jj][1], f.hi[jj][1]);
    f.xs[jj] = xf[grp + jj];
  }
}

__device__ __forceinline__ uint32_t lds_u16(uint32_t addr) {
  uint16_t v;
  asm volatile("ld.shared.u16 %0, [%1];" : "=h"(v) : "r"(addr) : "memory");
  return v;
}

// `red`: the unit's reduction buffer (gemm_unit / commit_kv parity buffer). Warp w's slice (128 floats, written by its own epilogue
// after this mainloop) holds the decoded weight scales of the warp's groups of the current stage, [16 rows][8 groups].
template <int G>
__device__ __forceinline__ void gemm_mainloop(Ctx &c, float2 &acc01, float2 &acc23, float *red, ActFrags<G> const *frags = nullptr) {
  constexpr int k = gemm_k(G), ksf = k / kScaleBlock;
  constexpr int kFull = gemm_full_stages(G);
  constexpr int kTail = gemm_tail_bytes(G) / (kConsumerWarps * kScaleBlock); // groups per warp of the tail stage: 0, 4, 5
  constexpr bool pair = G == kGemmGateUp;
  constexpr uint32_t block_bytes = pair ? kPairRows * kKBlock : kTallRows * kKBlock; // one K block of a box
  int const lane = c.lane, g8 = lane >> 2, tig = lane & 3;
  int const lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lhalf = lane >> 4;
  uint32_t const row_off = pair ? (lrow >> 3) * (kSlotW / 2) + (lrow & 7) * kKBlock : lrow * kKBlock;
  uint32_t const *b_row = reinterpret_cast<uint32_t const *>(c.smem + kSmemAct + g8 * kActRow + tig * 4);
  float2 const *xf = reinterpret_cast<float2 const *>(c.smem + kSmemXf) + tig * kXfStride;
  float4 const *xf4 = reinterpret_cast<float4 const *>(xf);
  auto stage = [&](auto gw_const, int st) {
    constexpr int gw = decltype(gw_const)::value;
    constexpr int kWords = (gw + 3) / 4;
    uint32_t const slot_base = c.weights.acquire();
    int const j0 = c.warp * gw;                          // first group of this warp in the stage
    int const grp = st * (kStageRow / kScaleBlock) + j0; // first group of this warp in K
    uint32_t const sw_base = slot_base + kSlotW;
    uint32_t const *b_grp = b_row + grp * (kScaleBlock / 4);
    // every shared load of the stage first (weight fragments, the two rows' scale codes, activation fragments and scales), then
    // the slot goes back to the weight stream (the arrival's release orders the slot reads before it), then the products
    uint32_t a[gw][4];
#pragma unroll
    for (int jj = 0; jj < gw; ++jj) {
      int const jg = j0 + jj; // group index inside the stage: K block jg / 4, 32-byte group jg % 4 of its 128 bytes
      ldsm_x4(a[jj], slot_base + uint32_t(jg >> 2) * block_bytes + row_off + (uint32_t((((jg & 3) * 2 + lhalf) ^ (lrow & 7))) << 4));
    }
    // the warp decodes its 16 x gw scale codes once (lane l: row l / 2, half l % 2 of the groups), then every lane reads its two rows
    constexpr bool shared_dec = gw == 8 || gw == 4 || gw == 5;
    uint32_t wc0[kWords], wc1[kWords]; // (no shared decode) scale codes of rows g8, g8 + 8: byte jj % 4 of word jj / 4
    float wdec[(gw + 1) / 2];
    if constexpr (gw == 8) {
      // lane l: row l / 2, groups 4 (l % 2) .. + 3 (grp % 8 == 0, ksf % 4 == 0: 4-byte aligned)
      uint32_t const wd = lds_u32(sw_base + (lane >> 1) * ksf + grp + (lane & 1) * 4);
#pragma unroll
      for (int k = 0; k < 4; ++k)
        wdec[k] = ue8m0_byte(wd, k);
    } else if constexpr (gw == 4) {
      uint32_t const wd = lds_u16(sw_base + (lane >> 1) * ksf + grp + (lane & 1) * 2);
#pragma unroll
      for (int k = 0; k < 2; ++k)
        wdec[k] = ue8m0_byte(wd, k);
    } else if constexpr (gw == 5) {
      // lane l: row l / 2, groups 0 .. 2 (even lanes) or 3 .. 4 (odd lanes)
      int const h = lane & 1;
#pragma unroll
      for (int k = 0; k < 3; ++k)
        if (k < 3 - h)
          wdec[k] = ue8m0(lds_u8(sw_base + (lane >> 1) * ksf + grp + 3 * h + k));
    } else {
#pragma unroll
      for (int w = 0; w < kWords; ++w)
        wc0[w] = wc1[w] = 0u;
#pragma unroll
      for (int jj = 0; jj < gw; ++jj) {
        wc0[jj >> 2] |= lds_u8(sw_base + g8 * ksf + grp + jj) << (8 * (jj & 3));
        wc1[jj >> 2] |= lds_u8(sw_base + (g8 + 8) * ksf + grp + jj) << (8 * (jj & 3));
      }
    }
    constexpr bool cached = ActFrags<G>::kN == gw; // the phase's activation fragments are in registers (frags)
    uint32_t b[gw][2];
    float2 xs[gw];
    if constexpr (cached) {
#pragma unroll
      for (int jj = 0; jj < gw; ++jj)
        xs[jj] = frags->xs[jj];
    } else {
#pragma unroll
    for (int jj = 0; jj < gw; ++jj) {
      b[jj][0] = b_grp[jj * (kScaleBlock / 4)];
      b[jj][1] = b_grp[jj * (kScaleBlock / 4) + 4];
    }
    if constexpr (gw % 2 == 0) {
#pragma unroll
      for (int jj = 0; jj < gw; jj += 2) { // grp + jj even: 16-byte aligned pairs of groups
        float4 const v = xf4[(grp + jj) >> 1];
        xs[jj] = make_float2(v.x, v.y);
        xs[jj + 1] = make_float2(v.z, v.w);
      }
    } else {
#pragma unroll
      for (int jj = 0; jj < gw; ++jj)
        xs[jj] = xf[grp + jj];
    }
    }
    c.weights.retire(lane);
    float wr0[gw], wr1[gw]; // decoded scales of rows g8, g8 + 8 (shared_dec)
    if constexpr (shared_dec) {
      float *s_w = red + c.warp * 128;
      if constexpr (gw == 8) {
        *reinterpret_cast<float4 *>(s_w + (lane >> 1) * 8 + (lane & 1) * 4) = make_float4(wdec[0], wdec[1], wdec[2], wdec[3]);
      } else if constexpr (gw == 4) {
        *reinterpret_cast<float2 *>(s_w + (lane >> 1) * 8 + (lane & 1) * 2) = make_float2(wdec[0], wdec[1]);
      } else {
        int const h = lane & 1;
#pragma unroll
        for (int k = 0; k < 3; ++k)
          if (k < 3 - h)
            s_w[(lane >> 1) * 8 + 3 * h + k] = wdec[k];
      }
      __syncwarp();
#pragma unroll
      for (int k = 0; k < gw; k += 4) {
        float4 const v0 = *reinterpret_cast<float4 const *>(s_w + g8 * 8 + k);
        float4 const v1 = *reinterpret_cast<float4 const *>(s_w + (g8 + 8) * 8 + k);
        float const e0[4] = {v0.x, v0.y, v0.z, v0.w}, e1[4] = {v1.x, v1.y, v1.z, v1.w};
#pragma unroll
        for (int e = 0; e < 4; ++e)
          if (k + e < gw)
            wr0[k + e] = e0[e], wr1[k + e] = e1[e];
      }
      __syncwarp(); // the slice is rewritten by the next stage's decode
    }
#pragma unroll
    for (int jj = 0; jj < gw; ++jj) {
      float d[4];
      if constexpr (cached) {
        uint32_t al[4], ah[4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
          e4m3x4_to_f16x2x2(a[jj][i], al[i], ah[i]);
        d[0] = d[1] = d[2] = d[3] = 0.0f;
        mma_f16_reg(d, al, frags->lo[jj][0], frags->lo[jj][1]);
        mma_f16_reg(d, ah, frags->hi[jj][0], frags->hi[jj][1]);
      } else {
        mma_e4m3_f16_reg(d, a[jj], b[jj]);
      }
      float w0, w1;
      if constexpr (shared_dec) {
        w0 = wr0[jj], w1 = wr1[jj];
      } else {
        w0 = ue8m0_byte(wc0[jj >> 2], jj & 3);
        w1 = ue8m0_byte(wc1[jj >> 2], jj & 3);
      }
      float2 const p0 = f2x2_mul(make_float2(w0, w0), xs[jj]);
      float2 const p1 = f2x2_mul(make_float2(w1, w1), xs[jj]);
      acc01 = f2x2_fma(make_float2(d[0], d[1]), p0, acc01);
      acc23 = f2x2_fma(make_float2(d[2], d[3]), p1, acc23);
    }
  };
  for (int st = 0; st < kFull; ++st)
    stage(std::integral_constant<int, 8>{}, st);
  if constexpr (kTail > 0)
    stage(std::integral_constant<int, kTail>{}, kFull);
}

// The decoded activation scale of token row `row`, group `grp` (pair (tig, grp) = tokens 2 tig, 2 tig + 1).
__device__ __forceinline__ void put_act_scale(Ctx &c, int row, int grp, uint32_t code) {
  reinterpret_cast<float *>(c.smem + kSmemXf)[((row >> 1) * kXfStride + grp) * 2 + (row & 1)] = ue8m0(code);
}

// Poll `n` LL4 words (payload | epoch << 32) of `src` (strided by the thread index) until all carry this call's epoch, then
// hand each word to `use(i, payload)`. kPer words per thread in flight at once.
template <int kN, class Use>
__device__ __forceinline__ void poll_ll4(Ctx &c, uint64_t const *src, Use use) {
  constexpr int kPer = (kN + kConsumerThreads - 1) / kConsumerThreads;
  uint64_t w[kPer];
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    int const i = c.tid + k * kConsumerThreads;
    w[k] = i < kN ? ld_relaxed_gpu_u64(src + i) : uint64_t(c.epoch) << 32;
  }
  unsigned long long start = 0;
  for (;;) {
    bool ready = true;
#pragma unroll
    for (int k = 0; k < kPer; ++k)
      ready &= uint32_t(w[k] >> 32) == c.epoch;
    if (ready)
      break;
    if (start == 0)
      start = globaltimer();
    else
      check_deadline(start);
    // the words land as a burst (the combine rows / norm rows): fewer poll rounds of the CTA's 256 threads keep the L2 free
    // for the producers' own traffic
    __nanosleep(96);
#pragma unroll
    for (int k = 0; k < kPer; ++k) {
      int const i = c.tid + k * kConsumerThreads;
      if (uint32_t(w[k] >> 32) != c.epoch)
        w[k] = ld_relaxed_gpu_u64(src + i);
    }
  }
#pragma unroll
  for (int k = 0; k < kPer; ++k) {
    int const i = c.tid + k * kConsumerThreads;
    if (i < kN)
      use(i, uint32_t(w[k]));
  }
}

// down's input: the BF16 SwiGLU rows (plain stores of the gate_up epilogues), MXFP8-quantized here (UE8M0 per 32 values, E4M3
// RNE). Thread 0 acquires the layer's SwiGLU counter (every CTA arrived after its last gate_up unit), then one bulk copy per
// token row lands the BF16 rows in the free tail of the GEMM activation rows; item (t, g) = token row t, 32-value group g.
__device__ void load_swiglu_ll(Ctx &c, int layer) {
  constexpr int kItems = kRows * kSwiGroups; // 280
  constexpr int kStageOff = 2048;            // bf16 row t staged at activation row t, bytes 2048 .. 4607 (the e4m3 row: 0 .. 1279)
  static_assert(kStageOff >= kInter && kStageOff + kInter * 2 <= kActRow && kStageOff % 16 == 0 && kActRow % 16 == 0, "staging");
  uint32_t const bar = smem_u32(&c.misc->actbar);
  if (c.tid == 0) {
    wait_count(swi_count(c.arena, layer), c.epoch * uint32_t(c.grid));
    fence_proxy_async_global(); // the acquired (generic proxy) stores, then the bulk copies' (async proxy) reads
    mbar_expect_tx(bar, uint32_t(kRows * kInter * 2));
    for (int t = 0; t < kRows; ++t)
      bulk_copy(smem_u32(c.smem + kSmemAct + t * kActRow + kStageOff), swi_plain(c.arena, layer) + size_t(t) * kInter,
                uint32_t(kInter * 2), bar);
  }
  mbar_wait(bar, c.act_uses & 1u);
  ++c.act_uses;
  for (int item = c.tid; item < kItems; item += kConsumerThreads) {
    int const t = item / kSwiGroups, g = item % kSwiGroups;
    uint4 const *srow = reinterpret_cast<uint4 const *>(c.smem + kSmemAct + t * kActRow + kStageOff + g * kScaleBlock * 2);
    uint32_t pk[kScaleBlock / 2];
#pragma unroll
    for (int i = 0; i < kScaleBlock / 8; ++i) {
      uint4 const v = srow[i];
      pk[4 * i] = v.x, pk[4 * i + 1] = v.y, pk[4 * i + 2] = v.z, pk[4 * i + 3] = v.w;
    }
    auto value = [&](int j) { return bf2f(uint16_t(pk[j >> 1] >> (16 * (j & 1)))); };
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < kScaleBlock; ++j)
      amax = fmaxf(amax, fabsf(value(j)));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    uint32_t b[kScaleBlock / 4];
#pragma unroll
    for (int i = 0; i < kScaleBlock / 4; ++i)
      b[i] = to_e4m3x2(value(4 * i) * inv, value(4 * i + 1) * inv) | (to_e4m3x2(value(4 * i + 2) * inv, value(4 * i + 3) * inv) << 16);
    uint4 *dst = reinterpret_cast<uint4 *>(c.smem + kSmemAct + t * kActRow + g * kScaleBlock);
    dst[0] = make_uint4(b[0], b[1], b[2], b[3]);
    dst[1] = make_uint4(b[4], b[5], b[6], b[7]);
    put_act_scale(c, t, g, uint32_t(scale));
  }
}

// The o_proj activation from its LL4 words (the combine's writes).
__device__ void load_attn_act(Ctx &c, int layer) {
  if (first_combine_row(c.cta, c.grid) >= kAttnRows)
    wait_signal(c, kSigAttn, layer, uint32_t(c.grid));
  poll_ll4<kAttnLLWords>(c, at<uint64_t>(c.arena, kAttnLL) + size_t(layer) * kAttnLLWords, [&](int i, uint32_t v) {
    if (i < kAttnActWords) {
      int const t = i / (kQSize / 4), j = i % (kQSize / 4);
      *reinterpret_cast<uint32_t *>(c.smem + kSmemAct + t * kActRow + j * 4) = v;
    } else {
      int const si = i - kAttnActWords, t = si / (kQSize / kScaleBlock), grp = si % (kQSize / kScaleBlock);
      put_act_scale(c, t, grp, v & 0xffu);
    }
  });
}

// The stage's activation into the GEMM rows (e4m3) and the decoded scale table, after all CTAs published it: thread 0 acquires
// the stage counter, then one bulk copy per token row and one for the scale codes land on misc->actbar.
__device__ void load_act_dist(Ctx &c, int stage) {
  using namespace norm_dist_detail;
  static_assert(kHidden % 16 == 0 && kNormItems % 16 == 0 && kActRow % 16 == 0 && kDistActBytes % 16 == 0, "bulk copy sizes");
  uint32_t const bar = smem_u32(&c.misc->actbar);
  uint8_t const *src = act(c.arena, stage);
  uint8_t *sf = c.smem + kSmemRed; // staging of the codes (the reduction buffer is free before the mainloop)
  if (c.tid == 0) {
    wait_count(count(c.arena, stage), c.epoch * uint32_t(c.grid));
    fence_proxy_async_global(); // the acquired (generic proxy) stores, then the bulk copies' (async proxy) reads
    mbar_expect_tx(bar, uint32_t(kRows * kHidden + kNormItems));
    for (int t = 0; t < kRows; ++t)
      bulk_copy(smem_u32(c.smem + kSmemAct + t * kActRow), src + size_t(t) * kHidden, uint32_t(kHidden), bar);
    bulk_copy(smem_u32(sf), src + size_t(kRows) * kHidden, uint32_t(kNormItems), bar);
  }
  mbar_wait(bar, c.act_uses & 1u);
  ++c.act_uses;
  for (int i = c.tid; i < kNormItems; i += kConsumerThreads)
    put_act_scale(c, i / kNormGroups, i % kNormGroups, sf[i]);
}

// The per-phase prologue shared by every GEMM. Returns false when the CTA has no unit of this GEMM.
template <int G> __device__ bool gemm_prologue(Ctx &c, int layer, int units) {
  if (first_gemm_unit(c.cta, c.grid) >= units)
    return false;
  for (int i = c.tid; i < gemm_k(G) / 16; i += kConsumerThreads)
    reinterpret_cast<int4 *>(c.smem + kSmemAct + kRows * kActRow)[i] = make_int4(0, 0, 0, 0);
  for (int i = c.tid; i < gemm_k(G) / kScaleBlock; i += kConsumerThreads)
    put_act_scale(c, kRows, i, 0x7fu);
  if constexpr (G == kGemmO)
    load_attn_act(c, layer);
  else if constexpr (G == kGemmDown)
    load_swiglu_ll(c, layer);
  else
    load_act_dist(c, G == kGemmQkv ? 2 * layer : 2 * layer + 1);
  consumer_sync();
  return true;
}

} // namespace
} // namespace dspark_draft
