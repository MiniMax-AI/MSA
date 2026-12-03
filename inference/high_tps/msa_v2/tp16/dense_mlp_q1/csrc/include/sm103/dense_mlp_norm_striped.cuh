// Included inside m3::dense after the norm helpers and shared-layout constants.
// Seven math warps cooperate: four lanes cover each group32, four groups
// per lane cohort. Each shared input load is a contiguous sixteen-byte span.
#pragma once

__device__ __forceinline__ void norm_token_striped(const DenseMlpArgs &a, uint8_t *smem, int tid,
                                                   int lane, int warp, uint32_t nin_bar_s) {
  static_assert(kQ == 1 && kH == 8 * kG * 4 && kG == 224 && kGuPageGroups == kG / 4,
                "quad NORM covers all7168 values with224 lanes and four pages");
  float *red = reinterpret_cast<float *>(smem + kNormRedOff);
  float2 z[4][4];
  float2 sq[4] = {};
  const bool active = tid < kG;
  const uint32_t xs = smem_u32(smem + kNormXOff);
  const uint32_t rs_in = smem_u32(smem + kNormResOff);
  mbar_wait(nin_bar_s, 0);
  mbar_wait(nin_bar_s + 8, 0);
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t off = uint32_t(tid + i * kG) * 16u;
      const uint4 xv = lds_128(xs + off), rv = lds_128(rs_in + off);
      const uint32_t xw[4] = {xv.x, xv.y, xv.z, xv.w}, rw[4] = {rv.x, rv.y, rv.z, rv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        z[i][j] = norm_add2(make_float2(bf16_lo(xw[j]), bf16_hi(xw[j])),
                            make_float2(bf16_lo(rw[j]), bf16_hi(rw[j])));
        sq[j] = norm_add2(sq[j], norm_mul2(z[i][j], z[i][j]));
      }
    }
    const float2 sums = norm_add2(norm_add2(sq[0], sq[1]), norm_add2(sq[2], sq[3]));
    const float ss = warp_sum(__fadd_rn(sums.x, sums.y));
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG); // seven disjoint warp partials and all active input readers
    if (warp == 0) {
      const float mean = torch_tree_mean<kH>(lane < kG / 32 ? red[lane] : 0.f, lane);
      if (lane == 0) {
        const float variance = __fadd_rn(mean, kRmsNormEps);
        float inv = rsqrtf(variance);
        if (isfinite(variance)) {
          // NORM x^-1/2 approximation point. variance >= eps keeps both
          // variance*inv and 0.5*inv normal over the full finite range.
          // One scaled Newton step has <2^-22 relative nominal error,
          // including FP32 roundings, below the required 2^-20 bound.
          const float scaled = __fmul_rn(variance, inv);
          const float error = __fmaf_rn(-scaled, inv, 1.0f);
          inv = __fmaf_rn(__fmul_rn(0.5f, inv), error, inv);
        }
        red[64] = inv;
      }
    }
  }
  consumer_sync(); // rs publication; all old input readers retired before xq stores
  const float inv = red[64];
  mbar_wait(nin_bar_s + 16, 0);
  const uint32_t gs = smem_u32(smem + kNormGammaOff);
  const int lane4 = lane & 3;
  if (active) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint32_t off = uint32_t(tid + i * kG) * 16u;
      const uint4 gv = lds_128(gs + off);
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 n = norm_mul2(
            norm_mul2(z[i][j], make_float2(inv, inv)),
            norm_add2(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[j]), bf16_hi(gw[j]))));
        nw[j] = pack_bf16x2(n.x, n.y); // ONE BF16 per n value
      }
      const uint32_t am =
          norm_max_bf16x2(norm_max_bf16x2(nw[0], nw[1]), norm_max_bf16x2(nw[2], nw[3])) &
          0x7fff7fffu;
      float amax = fmaxf(bf16_lo(am), bf16_hi(am));
#pragma unroll
      for (int m = 2; m > 0; m >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m, 4));
      const int e = mx_exponent_bf16_value(amax);
      const float mul = mx_scale_mul(e);
      uint32_t words[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        const float2 v0 =
            norm_mul2(make_float2(bf16_lo(nw[2 * j]), bf16_hi(nw[2 * j])), make_float2(mul, mul));
        const float2 v1 = norm_mul2(make_float2(bf16_lo(nw[2 * j + 1]), bf16_hi(nw[2 * j + 1])),
                                    make_float2(mul, mul));
        words[j] = (e4m3x2_from_f32(v0.x, v0.y) | (e4m3x2_from_f32(v1.x, v1.y) << 16)) &
                   qmx_payload_mask(e);
      }
      const int pg = tid >> 2;
      uint8_t *image = smem + kXqOff + size_t(i) * kXqPageBytes;
      // Complementary word order in the upper half-warp makes each STS32
      // cover all32 banks. The final paired B-fragment layout is unchanged.
      const bool flip = (lane & 16) != 0;
      const int j = 4 * (lane4 & 1) + (lane4 >> 1) + (flip ? 2 : 0);
      const uint32_t dst = smem_u32(image + pg * 32);
      sts_u32(dst + uint32_t(j) * 4u, flip ? words[1] : words[0]);
      sts_u32(dst + uint32_t(j ^ 2) * 4u, flip ? words[0] : words[1]);
      if (lane4 == 0) {
        reinterpret_cast<uint16_t *>(image + kXqScaleOff)[pg] =
            uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
        if (pg == 0)
          *reinterpret_cast<uint4 *>(image + kGuPageK) = make_uint4(0u, 0u, 0u, 0u);
      }
    }
  }
  // Every generic writer fences before GU can read. The existing eight-warp
  // xq-retirement guard still orders both DOWN async overwrites of this range.
  fence_proxy_async();
  consumer_sync();
}
