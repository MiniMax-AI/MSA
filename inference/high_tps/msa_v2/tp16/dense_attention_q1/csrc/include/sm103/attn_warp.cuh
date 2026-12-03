// Included inside m3::attn, after the shared split schedule and producer.
// Q=1 cooperative warp MMA: four/eight score warps own disjoint 16-key tiles
// in a 64/128-key group; eight PV warps own distinct 32-value slices.
__device__ __forceinline__ uint4 load_k_a(uint32_t address) {
  uint4 a;
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w)
               : "r"(address));
  return a;
}

// Store the QK C fragment as eight contiguous 16-key head rows. The
// following ldmatrix recovers the same B words as the shuffle transpose.
__device__ __forceinline__ void store_probability_b(uint32_t base, uint32_t packed, int lane) {
  const uint32_t address = base + uint32_t(lane & 7) * 16u;
  asm volatile("stmatrix.sync.aligned.m16n8.x1.trans.shared::cta.b8 [%0], {%1};" ::"r"(address),
               "r"(packed)
               : "memory");
}

// Retain one acquired 64-key item's V slice before releasing its ring bytes.
__device__ __forceinline__ void load_v_item(uint4 *regs, uint32_t kv_s, int warp, int lane,
                                            uint32_t panel) {
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const uint32_t va =
        kv_s + kKvVOff + panel * kKvPanelStride + uint32_t(4 * ks + (lane >> 3)) * kD;
#pragma unroll
    for (int vt = 0; vt < 2; ++vt)
      regs[2 * ks + vt] = ldsm_32x16_trans_b8(va + uint32_t(2 * warp + vt) * 16u);
  }
}

template <int ItemsPerTile = 1>
__device__ __forceinline__ void op_attn_warp(const DenseArgs &a, Consumer &cons, uint8_t *smem,
                                             uint8_t *arena, int cta, int tid, int lane, int warp) {
  static_assert(ItemsPerTile == 1 || ItemsPerTile == 2, "one or two KV items per score tile");
  constexpr int kScoreWarps = 4 * ItemsPerTile;
  const int past = past_of(a);
  const SplitRange r = ItemsPerTile == 1 ? split_range_short(past, cta) : split_range(past, cta);
  const int nchunks = split_chunks(r);
  const int g = lane >> 2, t = lane & 3;
  const int h0 = 2 * t, h1 = h0 + 1;
  const float c = __uint_as_float(kAttnLog2ScaleBits);
  // Live-head scratch is disjoint from the early producer OWNER slab.
  float *tile_max = reinterpret_cast<float *>(smem + kARowMaxOff);  // [kScoreWarps][8]
  float *tile_sum = reinterpret_cast<float *>(smem + kALPartOff);   // [kScoreWarps][8]
  uint32_t *tile_p = reinterpret_cast<uint32_t *>(smem + kAP8XOff); // [kScoreWarps][32]
  asm volatile("barrier.cta.sync 4, %0;" ::"n"(kBlock) : "memory");

  // Q=1 has one immutable query per head for this invocation. Keep its
  // two B-fragment words per K group in the score thread's registers.
  // Barrier 4 carries the producer's QkReady acquire to every consumer;
  // these exact same live Q8 words therefore need no shared publication.
  uint32_t qreg[kD / 32][2];
  if (nchunks > 0 && warp < kScoreWarps) {
    const uint2 *qwords = reinterpret_cast<const uint2 *>(arena + arena::kQ8);
#pragma unroll
    for (int grp = 0; grp < kD / 32; ++grp) {
      const uint2 b = qwords[grp * 32 + lane];
      qreg[grp][0] = b.x;
      qreg[grp][1] = b.y;
    }
  }
  float o[2][4] = {};
  float mrun0 = -INFINITY, mrun1 = -INFINITY, lrun0 = 0.f, lrun1 = 0.f;

#pragma unroll 1
  for (int j = 0; j < (nchunks + ItemsPerTile - 1) / ItemsPerTile; ++j) {
    const int blk0 = r.blk_begin + kKvPanels * ItemsPerTile * j;
    const uint32_t kv_s = cons.acquire();
    const bool has_second = ItemsPerTile == 2 && 2 * j + 1 < nchunks;
    const int valid_panels0 = min(kKvPanels, r.blk_end - blk0);
    const int valid_panels1 =
        has_second ? min(kKvPanels, r.blk_end - blk0 - kKvPanels) : valid_panels0;
    const uint32_t panel0 = uint32_t(min(lane & 7, valid_panels0 - 1));
    const uint32_t panel1 = has_second ? uint32_t(min(lane & 7, valid_panels1 - 1)) : panel0;
    uint32_t kv_s1 = kv_s;
    uint32_t full1 = 0, phase1 = 0;
    if constexpr (ItemsPerTile == 2) {
      const bool wrap = cons.cursor_slot + 1u == cons.ring.depth();
      const uint32_t slot1 = wrap ? 0u : cons.cursor_slot + 1u;
      phase1 = cons.cursor_phase ^ uint32_t(wrap);
      full1 = cons.ring.full_s + slot1 * 8u;
      if (has_second)
        kv_s1 = cons.ring.ring_s + slot1 * kRingSlotBytes;
    }
    uint4 vregs[4 * ItemsPerTile];
    if constexpr (ItemsPerTile == 2) {
      // Upper score warps use only the second K item. They can retire their
      // first V slice before its arrival; an odd tail keeps the aliased item.
      if (warp >= 4 && has_second) {
        load_v_item(vregs, kv_s, warp, lane, panel0);
        cons.release(lane);
        mbar_wait(full1, phase1);
      }
    }
    float ms[4];
    if (warp < kScoreWarps) {
      const int score_warp = warp & 3, key_half = warp >> 2;
      const uint32_t score_kv = key_half == 0 ? kv_s : kv_s1;
      const uint32_t score_panel = key_half == 0 ? panel0 : panel1;
      float acc[4] = {};
#pragma unroll
      for (int grp = 0; grp < kD / 32; ++grp) {
        const uint32_t b0 = qreg[grp][0], b1 = qreg[grp][1];
        // Logical key i maps to panel i%8, row i/8. Each eight-lane
        // address cohort spans all eight panels, avoiding bank conflicts.
        const uint32_t ka = score_kv + score_panel * kKvPanelStride +
                            uint32_t(2 * score_warp + ((lane >> 3) & 1)) * kD +
                            uint32_t(grp * 32 + (lane >> 4) * 16);
        qmma(acc, load_k_a(ka), b0, b1);
      }
      const int blk = blk0 + key_half * kKvPanels + g;
      bool live0, live1;
      if constexpr (ItemsPerTile == 1) {
        const int key0 = blk * kKvBlock + 2 * score_warp;
        live0 = blk < r.blk_end && key0 <= past;
        live1 = blk < r.blk_end && key0 + 1 <= past;
      } else {
        const int64_t key0 = int64_t(blk) * kKvBlock + 2 * score_warp;
        live0 = blk < r.blk_end && key0 <= int64_t(past);
        live1 = blk < r.blk_end && key0 + 1 <= int64_t(past);
      }
      ms[0] = live0 ? __fmul_rn(acc[0], c) : -INFINITY;
      ms[1] = live0 ? __fmul_rn(acc[1], c) : -INFINITY;
      ms[2] = live1 ? __fmul_rn(acc[2], c) : -INFINITY;
      ms[3] = live1 ? __fmul_rn(acc[3], c) : -INFINITY;
      float m0 = fmaxf(ms[0], ms[2]), m1 = fmaxf(ms[1], ms[3]);
#pragma unroll
      for (int offset = 4; offset <= 16; offset *= 2) {
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, offset));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, offset));
      }
      if (g == 0) {
        tile_max[warp * 8 + h0] = m0;
        tile_max[warp * 8 + h1] = m1;
      }
    }
    // Lower score warps complete first-item QK without waiting for item two.
    // Each warp releases each real item after its own final K/V load.
    if constexpr (ItemsPerTile == 2) {
      if (warp < 4 || !has_second) {
        load_v_item(vregs, kv_s, warp, lane, panel0);
        if (has_second)
          cons.release(lane);
      }
      if (warp < 4 && has_second)
        mbar_wait(full1, phase1);
      load_v_item(vregs + 4, kv_s1, warp, lane, panel1);
      cons.release(lane);
    } else {
      // Retain every V operand before returning this warp's ring readership.
      // Refill can then overlap both softmax barriers and register-only PV.
      load_v_item(vregs, kv_s, warp, lane, panel0);
      cons.release(lane);
    }
    consumer_sync(); // A: publish tile maxima; retire preceding P8/denominator readers.
    // Adjacent heads share one vector load. Three-input MAX performs the
    // same ordered pair of maximum steps without a cross-lane subgroup.
    float m0 = -INFINITY, m1 = -INFINITY;
    const uint32_t max_s = smem_u32(tile_max) + uint32_t(h0) * 4u;
#pragma unroll
    for (int kt = 0; kt < kScoreWarps; kt += 2) {
      const uint2 ma = lds_64(max_s + uint32_t(kt) * 32u);
      const uint2 mb = lds_64(max_s + uint32_t(kt + 1) * 32u);
      asm volatile("max.f32 %0, %1, %2, %3;"
                   : "=f"(m0)
                   : "f"(m0), "f"(__uint_as_float(ma.x)), "f"(__uint_as_float(mb.x)));
      asm volatile("max.f32 %0, %1, %2, %3;"
                   : "=f"(m1)
                   : "f"(m1), "f"(__uint_as_float(ma.y)), "f"(__uint_as_float(mb.y)));
    }
    const float mn0 = fmaxf(mrun0, m0), mn1 = fmaxf(mrun1, m1);
    const float alpha0 = mn0 == -INFINITY ? 1.f : softmax_exp2(__fsub_rn(mrun0, mn0));
    const float alpha1 = mn1 == -INFINITY ? 1.f : softmax_exp2(__fsub_rn(mrun1, mn1));
    if (warp < kScoreWarps) {
      const float p0 = ms[0] != -INFINITY ? softmax_exp2(__fsub_rn(ms[0], mn0)) : 0.f;
      const float p1 = ms[1] != -INFINITY ? softmax_exp2(__fsub_rn(ms[1], mn1)) : 0.f;
      const float p2 = ms[2] != -INFINITY ? softmax_exp2(__fsub_rn(ms[2], mn0)) : 0.f;
      const float p3 = ms[3] != -INFINITY ? softmax_exp2(__fsub_rn(ms[3], mn1)) : 0.f;
      float l0 = __fadd_rn(p0, p2), l1 = __fadd_rn(p1, p3);
      const uint32_t pack = e4m3x2_from_f32(p0, p1) | (e4m3x2_from_f32(p2, p3) << 16);
      store_probability_b(smem_u32(tile_p) + uint32_t(warp) * 128u, pack, lane);
#pragma unroll
      for (int offset = 4; offset <= 16; offset *= 2) {
        l0 = __fadd_rn(l0, __shfl_xor_sync(0xffffffffu, l0, offset));
        l1 = __fadd_rn(l1, __shfl_xor_sync(0xffffffffu, l1, offset));
      }
      if (g == 0) {
        tile_sum[warp * 8 + h0] = l0;
        tile_sum[warp * 8 + h1] = l1;
      }
    }
    consumer_sync(); // B: publish P8/denominators; retire this iteration's max readers.
    uint32_t pb[kScoreWarps];
    // Four 128-byte head-major matrices map to the original four B words.
    // Each lane supplies one aligned 16-byte row address to the matrix load.
    const uint32_t pbase = smem_u32(tile_p) + uint32_t(lane) * 16u;
    const uint4 p0 = load_k_a(pbase);
    pb[0] = p0.x;
    pb[1] = p0.y;
    pb[2] = p0.z;
    pb[3] = p0.w;
    if constexpr (ItemsPerTile == 2) {
      const uint4 p1 = load_k_a(pbase + 512u);
      pb[4] = p1.x;
      pb[5] = p1.y;
      pb[6] = p1.z;
      pb[7] = p1.w;
    }
    float l0 = 0.f, l1 = 0.f;
#pragma unroll
    for (int kt = 0; kt < kScoreWarps; ++kt) {
      l0 = __fadd_rn(l0, tile_sum[kt * 8 + h0]);
      l1 = __fadd_rn(l1, tile_sum[kt * 8 + h1]);
    }
    lrun0 = __fadd_rn(__fmul_rn(alpha0, lrun0), l0);
    lrun1 = __fadd_rn(__fmul_rn(alpha1, lrun1), l1);
    mrun0 = mn0;
    mrun1 = mn1;
#pragma unroll
    for (int vt = 0; vt < 2; ++vt) {
      o[vt][0] = __fmul_rn(o[vt][0], alpha0);
      o[vt][2] = __fmul_rn(o[vt][2], alpha0);
      o[vt][1] = __fmul_rn(o[vt][1], alpha1);
      o[vt][3] = __fmul_rn(o[vt][3], alpha1);
    }
#pragma unroll
    for (int ks = 0; ks < 2 * ItemsPerTile; ++ks) {
#pragma unroll
      for (int vt = 0; vt < 2; ++vt) {
        const uint4 af = vregs[2 * ks + vt];
        qmma(o[vt], af, pb[2 * ks], pb[2 * ks + 1]);
      }
    }
    // All value operands above are registers; no ring byte is read after release.
  }
  // Publish each live head once. COMBINE broadcasts these live-row partials
  // into its private OPROJ columns; no padded split result is consumed.
#pragma unroll
  for (int tok = 0; tok < kQ; ++tok) {
    const int row0 = tok * kHeadsPerRank + h0, row1 = row0 + 1;
    if (nchunks > 0) {
      float4 *part0 = reinterpret_cast<float4 *>(arena + arena::part_group_off(cta, row0, warp));
      float4 *part1 = reinterpret_cast<float4 *>(arena + arena::part_group_off(cta, row1, warp));
      part0[g] = make_float4(o[0][0], o[0][2], o[1][0], o[1][2]);
      part1[g] = make_float4(o[0][1], o[0][3], o[1][1], o[1][3]);
    }
    if (warp == 0 && g == 0) {
      *reinterpret_cast<float2 *>(arena + arena::stats_off(cta, row0)) = make_float2(mrun0, lrun0);
      *reinterpret_cast<float2 *>(arena + arena::stats_off(cta, row1)) = make_float2(mrun1, lrun1);
    }
  }
  consumer_sync();
  publish_dense_split(arena, cta, tid);
}
