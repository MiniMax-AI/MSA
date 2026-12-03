#pragma once

// OP combine: merge the attention chunks of one query row (token * kQHeads + head), round to BF16
// (the attention output) and quantize it for o_proj (LL4 words). Thread (group cg < 4, quad q < 64)
// adds chunks cg, cg + 4, ... for dims 4q .. 4q + 3; the four group sums are then added in group
// order.

#include "collective/op_attention.cuh"

namespace dspark_draft {
namespace {

__device__ void combine_phase(Ctx &c, int layer) {
  constexpr int kGroups = kConsumerThreads / (kHeadDim / 4); // 4
  constexpr int kPerGroup = kMaxChunks / kGroups;            // 8
  int const kv_len = c.misc->kv_len;
  int const keys = kv_len < kWindow ? kv_len : kWindow;
  int const chunks = (keys - kRows + kChunk - 1) / kChunk; // the context keys' chunks
                                                           // (op_attention.cuh)
  float *acc_s = reinterpret_cast<float *>(c.smem + kSmemCombAcc);
  float *s_bs =
      reinterpret_cast<float *>(c.smem + kSmemCombS); // [8, 15): the block keys' softmax numerators
  bool waited = false;
  uint32_t const tag = ll_tag(c.epoch);
  for (int row = first_combine_row(c.cta, c.grid, kv_len); row < kAttnRows; row += c.grid) {
    int const quad = c.tid % (kHeadDim / 4), cg = c.tid / (kHeadDim / 4);
    float bsc = 0.0f;  // warp 0, lane j < 7: block key j's score (the block item's)
    uint32_t vb[2][2]; // the BF16 pairs 2 quad, 2 quad + 1 of the block keys cg, cg + 4 (raw v rows
                       // of the qkv words)
    // the block items computed the row's 7 block scores (published by their attention signal); the
    // v words of qkv's last wave go out before the signal wait and are checked after it
    uint64_t const *vsrc = qkv_ll(c.arena, layer) + (kQSize + kHeadDim) / 2 + 2 * quad;
    uint64_t vw[2][2];
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (cg + kGroups * k < kRows)
        ld_relaxed_gpu_v2(vsrc + (cg + kGroups * k) * kQkvLLRowWords, vw[k][0], vw[k][1]);
      else
        vw[k][0] = vw[k][1] = ll_word(0, tag);
    }
    if (!waited)
      wait_signal(c, kSigAttn, layer, uint32_t(c.grid));
    else
      consumer_sync();
    waited = true;
    if (c.warp == 0 && c.lane < kRows)
      bsc = __ldcg(at<float>(c.arena, kAttnBlockS) + size_t(row) * 8 + c.lane);
    unsigned long long start = 0;
    while (!(ll_ok(vw[0][0], tag) && ll_ok(vw[0][1], tag) && ll_ok(vw[1][0], tag) &&
             ll_ok(vw[1][1], tag))) {
      if (start == 0)
        start = globaltimer();
      else
        check_deadline(start);
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (cg + kGroups * k < kRows)
          ld_relaxed_gpu_v2(vsrc + (cg + kGroups * k) * kQkvLLRowWords, vw[k][0], vw[k][1]);
    }
#pragma unroll
    for (int k = 0; k < 2; ++k)
      vb[k][0] = uint32_t(vw[k][0]), vb[k][1] = uint32_t(vw[k][1]);
    float const *partial = at<float>(c.arena, kAttnPartial) + size_t(row) * kHeadDim + quad * 4;
    float4 pv[kPerGroup];
#pragma unroll
    for (int k = 0; k < kPerGroup; ++k) {
      int const ch = cg + kGroups * k;
      pv[k] = ch < chunks ? __ldcg(reinterpret_cast<float4 const *>(
                                partial + size_t(ch) * kAttnRows * kHeadDim))
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float const *stats = at<float>(c.arena, kAttnStats);
    if (c.tid < chunks) {
      float2 const st =
          __ldcg(reinterpret_cast<float2 const *>(stats + (size_t(row) * kMaxChunks + c.tid) * 2));
      c.misc->comb_stat[c.tid][0] = st.x;
      c.misc->comb_stat[c.tid][1] = st.y;
    }
    consumer_sync();
    if (c.warp == 0) {
      float m = kNegInf;
      for (int ch = c.lane; ch < chunks; ch += 32)
        m = fmaxf(m, c.misc->comb_stat[ch][0]);
      float const bs = bsc;
      if (c.lane < kRows)
        m = fmaxf(m, bs);
      for (int mask = 16; mask > 0; mask >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
      float l = 0.0f;
      for (int ch = c.lane; ch < chunks; ch += 32) {
        float const w = exp2f(c.misc->comb_stat[ch][0] - m);
        c.misc->comb_w[ch] = w;
        l = fmaf(c.misc->comb_stat[ch][1], w, l);
      }
      if (c.lane < kRows) {
        float const p = exp2f(bs - m); // the block key's softmax numerator (FP32)
        s_bs[8 + c.lane] = p;
        l += p;
      }
      for (int mask = 16; mask > 0; mask >>= 1)
        l += __shfl_xor_sync(0xffffffffu, l, mask);
      if (c.lane == 0)
        c.misc->comb_l = l;
    }
    consumer_sync();
    float a4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int k = 0; k < kPerGroup; ++k) {
      int const ch = cg + kGroups * k;
      if (ch < chunks) {
        float const w = c.misc->comb_w[ch];
        a4[0] = fmaf(pv[k].x, w, a4[0]);
        a4[1] = fmaf(pv[k].y, w, a4[1]);
        a4[2] = fmaf(pv[k].z, w, a4[2]);
        a4[3] = fmaf(pv[k].w, w, a4[3]);
      }
    }
    // the block keys cg, cg + 4: numerator x v (FP32)
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      int const j = cg + kGroups * k;
      if (j < kRows) {
        float const p = s_bs[8 + j];
        float2 const v01 = bf2x2(vb[k][0]), v23 = bf2x2(vb[k][1]);
        a4[0] = fmaf(v01.x, p, a4[0]);
        a4[1] = fmaf(v01.y, p, a4[1]);
        a4[2] = fmaf(v23.x, p, a4[2]);
        a4[3] = fmaf(v23.y, p, a4[3]);
      }
    }
    *reinterpret_cast<float4 *>(acc_s + cg * kHeadDim + quad * 4) =
        make_float4(a4[0], a4[1], a4[2], a4[3]);
    consumer_sync();
    if (c.tid < kHeadDim / 4) {
      int const q = c.tid; // dims 4q .. 4q + 3; a 32-dim scale group is eight lanes
      float value[4], amax = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        float total = acc_s[4 * q + i];
#pragma unroll
        for (int k = 1; k < kGroups; ++k)
          total += acc_s[k * kHeadDim + 4 * q + i];
        value[i] = bf16r(total / c.misc->comb_l);
        amax = fmaxf(amax, fabsf(value[i]));
      }
      for (int mask = 1; mask < 8; mask <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      int const t = row / kQHeads, head = row % kQHeads;
      uint64_t *ll = at<uint64_t>(c.arena, kAttnLL) + size_t(layer) * kAttnLLWords;
      uint64_t const tag = uint64_t(c.epoch) << 32;
      uint32_t const bytes = to_e4m3x2(value[0] * inv, value[1] * inv) |
                             (to_e4m3x2(value[2] * inv, value[3] * inv) << 16);
      st_relaxed_gpu_u64(ll + t * (kQSize / 4) + head * (kHeadDim / 4) + q, tag | bytes);
      if ((q & 7) == 0)
        st_relaxed_gpu_u64(ll + kAttnActWords + t * (kQSize / kScaleBlock) +
                               head * (kHeadDim / kScaleBlock) + q / 8,
                           tag | uint32_t(scale));
    }
    consumer_sync();
  }
}

} // namespace
} // namespace dspark_draft
