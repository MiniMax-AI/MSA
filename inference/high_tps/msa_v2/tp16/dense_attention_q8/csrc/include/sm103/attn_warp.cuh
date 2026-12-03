// Included inside m3::attn, after the shared split schedule and producer.
// One consumer warp owns all eight heads of one token throughout ATTN.
__device__ __forceinline__ uint4 load_k_a(uint32_t address) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(address));
  return a;
}

// Transpose a QK C-fragment's 16 keys x 8 heads into the eight-head B
// fragment. The input word holds (key g, head 2t/2t+1), then key g+8.
__device__ __forceinline__ uint32_t probability_b(uint32_t packed, int lane) {
  const int head = lane >> 2, key_group = lane & 3;
  const int shift = (key_group >> 1) * 16 + (head & 1) * 8;
  uint32_t result = 0;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int src = (((4 * key_group + i) & 7) << 2) + (head >> 1);
    const uint32_t v = __shfl_sync(0xffffffffu, packed, src);
    result |= ((v >> shift) & 255u) << (8 * i);
  }
  return result;
}

__device__ __forceinline__ void op_attn_warp(const DenseArgs& a, Consumer& cons, uint8_t* smem,
                                      uint8_t* arena, int cta, int tid, int lane, int warp) {
  const int past = past_of(a);
  const SplitRange r = split_range_short(past, cta);
  const int nchunks = split_chunks(r);
  const int g = lane >> 2, t = lane & 3;
  const int tok = warp, h0 = 2 * t, h1 = h0 + 1;
  const float c = __uint_as_float(kAttnLog2ScaleBits);
  asm volatile("barrier.cta.sync 4, %0;" :: "n"(kBlock) : "memory");

  if (nchunks > 0) {
    // Transform the existing Q8 A-fragment image into bank-clean B words.
    // Every word has one writer; all writers finish at the consumer barrier.
    const uint4* src = reinterpret_cast<const uint4*>(arena + arena::kQ8);
    uint32_t* dst = reinterpret_cast<uint32_t*>(smem + kAQ8Off);
#pragma unroll
    for (int i = tid; i < int(kAQ8Bytes / 16); i += kConsumerThreads) {
      const uint4 v = src[i];
      const int tile = i >> 8, grp = (i >> 5) & 7, qlane = i & 31;
      const int base = ((grp * kQ + 2 * tile) * 2) * 32 + qlane;
      dst[base] = v.x; dst[base + 32] = v.z;
      dst[base + 64] = v.y; dst[base + 96] = v.w;
    }
    consumer_sync();
  }
  const uint32_t qbase = smem_u32(smem + kAQ8Off) + uint32_t(tok * 64 + lane) * 4u;
  float o[16][4] = {};
  float mrun0 = -INFINITY, mrun1 = -INFINITY, lrun0 = 0.f, lrun1 = 0.f;

#pragma unroll 1
  for (int j = 0; j < nchunks; ++j) {
    const int blk0 = r.blk_begin + kKvPanels * j;
    const uint32_t kv_s = cons.acquire();
    float acc[4][4] = {};
#pragma unroll
    for (int grp = 0; grp < kD / 32; ++grp) {
      const uint32_t qb = qbase + uint32_t(grp) * kQ * 64u * 4u;
      const uint32_t b0 = lds_u32(qb), b1 = lds_u32(qb + 128u);
#pragma unroll
      for (int kt = 0; kt < 4; ++kt) {
        // Logical key i maps to panel i%8, row i/8. Each eight-lane
        // address cohort spans all eight panels, avoiding bank conflicts.
        const uint32_t ka = kv_s + uint32_t(lane & 7) * kKvPanelStride
          + uint32_t(2 * kt + ((lane >> 3) & 1)) * kD
          + uint32_t(grp * 32 + (lane >> 4) * 16);
        qmma(acc[kt], load_k_a(ka), b0, b1);
      }
    }
    float ms[4][4];
    float m0 = -INFINITY, m1 = -INFINITY;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const int blk = blk0 + g;
      const int key0 = blk * kKvBlock + 2 * kt, key1 = key0 + 1;
      const bool live0 = blk < r.blk_end && key0 <= past + tok;
      const bool live1 = blk < r.blk_end && key1 <= past + tok;
      ms[kt][0] = live0 ? __fmul_rn(acc[kt][0], c) : -INFINITY;
      ms[kt][1] = live0 ? __fmul_rn(acc[kt][1], c) : -INFINITY;
      ms[kt][2] = live1 ? __fmul_rn(acc[kt][2], c) : -INFINITY;
      ms[kt][3] = live1 ? __fmul_rn(acc[kt][3], c) : -INFINITY;
      m0 = fmaxf(m0, fmaxf(ms[kt][0], ms[kt][2]));
      m1 = fmaxf(m1, fmaxf(ms[kt][1], ms[kt][3]));
    }
#pragma unroll
    for (int offset = 4; offset <= 16; offset *= 2) {
      m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, offset));
      m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, offset));
    }
    const float mn0 = fmaxf(mrun0, m0), mn1 = fmaxf(mrun1, m1);
    const float alpha0 = mn0 == -INFINITY ? 1.f : softmax_exp2(__fsub_rn(mrun0, mn0));
    const float alpha1 = mn1 == -INFINITY ? 1.f : softmax_exp2(__fsub_rn(mrun1, mn1));
    uint32_t pb[4];
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
      const float p0 = ms[kt][0] != -INFINITY ? softmax_exp2(__fsub_rn(ms[kt][0], mn0)) : 0.f;
      const float p1 = ms[kt][1] != -INFINITY ? softmax_exp2(__fsub_rn(ms[kt][1], mn1)) : 0.f;
      const float p2 = ms[kt][2] != -INFINITY ? softmax_exp2(__fsub_rn(ms[kt][2], mn0)) : 0.f;
      const float p3 = ms[kt][3] != -INFINITY ? softmax_exp2(__fsub_rn(ms[kt][3], mn1)) : 0.f;
      l0 = __fadd_rn(l0, __fadd_rn(p0, p2));
      l1 = __fadd_rn(l1, __fadd_rn(p1, p3));
      const uint32_t pack = e4m3x2_from_f32(p0, p1) | (e4m3x2_from_f32(p2, p3) << 16);
      pb[kt] = probability_b(pack, lane);
    }
#pragma unroll
    for (int offset = 4; offset <= 16; offset *= 2) {
      l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, offset));
      l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, offset));
    }
    lrun0 = __fadd_rn(__fmul_rn(alpha0, lrun0), l0);
    lrun1 = __fadd_rn(__fmul_rn(alpha1, lrun1), l1);
    mrun0 = mn0; mrun1 = mn1;
#pragma unroll
    for (int vt = 0; vt < 16; ++vt) {
      o[vt][0] = __fmul_rn(o[vt][0], alpha0); o[vt][2] = __fmul_rn(o[vt][2], alpha0);
      o[vt][1] = __fmul_rn(o[vt][1], alpha1); o[vt][3] = __fmul_rn(o[vt][3], alpha1);
    }
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      const uint32_t va = kv_s + kKvVOff + uint32_t(lane & 7) * kKvPanelStride
        + uint32_t(4 * ks + (lane >> 3)) * kD;
#pragma unroll
      for (int vt = 0; vt < 16; ++vt) {
        const uint4 af = ldsm_32x16_trans_b8(va + uint32_t(vt) * 16u);
        qmma(o[vt], af, pb[2 * ks], pb[2 * ks + 1]);
      }
    }
    // Every warp retires its own reads; reuse still waits for all 256 consumers.
    cons.release(lane);
  }
  const int row0 = tok * kHeadsPerRank + h0, row1 = row0 + 1;
  if (nchunks > 0) {
    float* part0 = reinterpret_cast<float*>(arena + arena::part_off(cta, row0));
    float* part1 = reinterpret_cast<float*>(arena + arena::part_off(cta, row1));
#pragma unroll
    for (int vt = 0; vt < 16; ++vt) {
      part0[16 * vt + g] = o[vt][0]; part1[16 * vt + g] = o[vt][1];
      part0[16 * vt + g + 8] = o[vt][2]; part1[16 * vt + g + 8] = o[vt][3];
    }
  }
  if (g == 0) {
    *reinterpret_cast<float2*>(arena + arena::stats_off(cta, row0)) = make_float2(mrun0, lrun0);
    *reinterpret_cast<float2*>(arena + arena::stats_off(cta, row1)) = make_float2(mrun1, lrun1);
  }
  consumer_sync();
  Counter::at(arena, kCntSplit).arrive(tid, true);
}
