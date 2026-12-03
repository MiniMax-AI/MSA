#pragma once

// OP combine: merge the attention chunks of one query row (token * 8 + head), round to BF16 (the attention output) and quantize
// it for o_proj (LL4 words). Thread (group cg < 4, quad q < 64) adds chunks cg, cg + 4, ... for dims 4q .. 4q + 3; the four
// group sums are then added in group order.

#include "collective/op_attention.cuh"

namespace dspark_draft {
namespace {

__device__ void combine_phase(Ctx &c, int layer) {
  constexpr int kGroups = kConsumerThreads / (kHeadDim / 4); // 4
  constexpr int kPerGroup = kMaxChunks / kGroups;            // 8
  int const kv_len = c.misc->kv_len;
  int const keys = kv_len < kWindow ? kv_len : kWindow;
  int const chunks = (keys - kRows + kChunk - 1) / kChunk; // the context keys' chunks (op_attention.cuh)
  float *acc_s = reinterpret_cast<float *>(c.smem + kSmemCombAcc);
  uint32_t const *s_q = reinterpret_cast<uint32_t const *>(c.smem + kSmemCombQ);
  uint32_t const *s_k = reinterpret_cast<uint32_t const *>(c.smem + kSmemCombK);
  uint32_t const *s_v = reinterpret_cast<uint32_t const *>(c.smem + kSmemCombV);
  float *s_bs = reinterpret_cast<float *>(c.smem + kSmemCombS); // [0, 7): block scores (log2 units), [8, 15): numerators
  bool waited = false;
  for (int row = first_combine_row(c.cta, c.grid); row < kAttnRows; row += c.grid) {
    int const t = row / kQHeads, head = row % kQHeads;
    // the block's own keys: q of the row and the block's k / v (qkv words, ready long before the chunks' signal)
    build_block_rows(c, layer, t, head);
    // scores of the 7 block keys: warp j < 7, FP32 dot product of the BF16 q and k_j
    if (c.warp < kRows) {
      float acc = 0.0f;
#pragma unroll
      for (int h = 0; h < kHeadDim / 64; ++h) {
        float2 const qf = bf2x2(s_q[32 * h + c.lane]), kf = bf2x2(s_k[c.warp * (kHeadDim / 2) + 32 * h + c.lane]);
        acc = fmaf(qf.x, kf.x, acc);
        acc = fmaf(qf.y, kf.y, acc);
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1)
        acc += __shfl_xor_sync(0xffffffffu, acc, mask);
      if (c.lane == 0)
        s_bs[c.warp] = acc * kSoftmaxScaleLog2;
    }
    if (!waited)
      wait_signal(c, kSigAttn, layer, uint32_t(c.grid));
    else
      consumer_sync();
    waited = true;
    int const quad = c.tid % (kHeadDim / 4), cg = c.tid / (kHeadDim / 4);
    float const *partial = at<float>(c.arena, kAttnPartial) + size_t(row) * kHeadDim + quad * 4;
    float4 pv[kPerGroup];
#pragma unroll
    for (int k = 0; k < kPerGroup; ++k) {
      int const ch = cg + kGroups * k;
      pv[k] = ch < chunks ? __ldcg(reinterpret_cast<float4 const *>(partial + size_t(ch) * kAttnRows * kHeadDim))
                          : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    float const *stats = at<float>(c.arena, kAttnStats);
    if (c.tid < chunks) {
      float2 const st = __ldcg(reinterpret_cast<float2 const *>(stats + (size_t(row) * kMaxChunks + c.tid) * 2));
      c.misc->comb_stat[c.tid][0] = st.x;
      c.misc->comb_stat[c.tid][1] = st.y;
    }
    consumer_sync();
    if (c.warp == 0) {
      float m = kNegInf;
      for (int ch = c.lane; ch < chunks; ch += 32)
        m = fmaxf(m, c.misc->comb_stat[ch][0]);
      if (c.lane < kRows)
        m = fmaxf(m, s_bs[c.lane]);
      for (int mask = 16; mask > 0; mask >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
      float l = 0.0f;
      for (int ch = c.lane; ch < chunks; ch += 32) {
        float const w = exp2f(c.misc->comb_stat[ch][0] - m);
        c.misc->comb_w[ch] = w;
        l = fmaf(c.misc->comb_stat[ch][1], w, l);
      }
      if (c.lane < kRows) {
        float const p = exp2f(s_bs[c.lane] - m); // the block key's softmax numerator (FP32)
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
    for (int j = cg; j < kRows; j += kGroups) {
      float const p = s_bs[8 + j];
      float2 const v01 = bf2x2(s_v[j * (kHeadDim / 2) + 2 * quad]), v23 = bf2x2(s_v[j * (kHeadDim / 2) + 2 * quad + 1]);
      a4[0] = fmaf(v01.x, p, a4[0]);
      a4[1] = fmaf(v01.y, p, a4[1]);
      a4[2] = fmaf(v23.x, p, a4[2]);
      a4[3] = fmaf(v23.y, p, a4[3]);
    }
    *reinterpret_cast<float4 *>(acc_s + cg * kHeadDim + quad * 4) = make_float4(a4[0], a4[1], a4[2], a4[3]);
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
      uint32_t const bytes = to_e4m3x2(value[0] * inv, value[1] * inv) | (to_e4m3x2(value[2] * inv, value[3] * inv) << 16);
      st_relaxed_gpu_u64(ll + t * (kQSize / 4) + head * (kHeadDim / 4) + q, tag | bytes);
      if ((q & 7) == 0)
        st_relaxed_gpu_u64(ll + kAttnActWords + t * (kQSize / kScaleBlock) + head * (kHeadDim / kScaleBlock) + q / 8,
                           tag | uint32_t(scale));
    }
    consumer_sync();
  }
}

} // namespace
} // namespace dspark_draft
