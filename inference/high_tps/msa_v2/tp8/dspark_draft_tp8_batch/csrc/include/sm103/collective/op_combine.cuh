#pragma once

// OP combine: merge the attention items of one query row (request b, token t, head h) with the
// block's own 7 keys (FP32 scores against the block's fresh K / V), round to BF16 (the attention
// output) and quantize the row for o_proj (the e4m3 activation rows, stage-ordered scale bytes).
//
// The arithmetic of a row is a fixed expression tree, the same for every request count:
//   mx  = the xor-butterfly maximum (lane-0 order) of the 32 slots {x < items: m_x; x < 7: max(.,
//       s_x); else -inf};
//   w_x = exp2(m_x - mx), p_j = exp2(s_j - mx);
//   l   = the xor-butterfly sum (lane-0 order) of the 32 slots {x < items: fma(l_x, w_x, 0); x < 7:
//       + p_x; else 0};
//   per dim: g_c = fma chain over items c, c + 4 (fma(o_i, w_i, .)) then block keys c, c + 4
//     (fma(v_j, p_j, .)) from 0, o = BF16(((g_0 + g_1) + g_2) + g_3) / l); per 32 dims: UE8M0 scale
//     of the group maximum, E4M3 codes.
// Work: unit = (request b, a block of 32 / LPR rows, one or two 32-dim groups), one warp per unit
// over the grid; LPR lanes share a row (LPR = 8 / 4 / 2 / 1 as the request count grows,
// combine_phase), so a lane's chain of dependent loads stays short at few requests. A warp's rows
// of an item's 4-dim group are contiguous loads (the items' group-major partials). The block scores
// come from the items (each item scores its share of the rows); a request without items (no context
// keys) scores its rows here.

#include "collective/op_attention.cuh"

namespace dspark_draft {
namespace {

// The xor-butterfly reduction of 32 lane values as lane 0 computes it (masks 16, 8, 4, 2, 1; lane 0
// combines (own, partner)).
template <class Op> __device__ __forceinline__ float lane0_tree(float (&v)[32], Op op) {
#pragma unroll
  for (int l = 0; l < 16; ++l)
    v[l] = op(v[l], v[l + 16]);
#pragma unroll
  for (int l = 0; l < 8; ++l)
    v[l] = op(v[l], v[l + 8]);
#pragma unroll
  for (int l = 0; l < 4; ++l)
    v[l] = op(v[l], v[l + 4]);
#pragma unroll
  for (int l = 0; l < 2; ++l)
    v[l] = op(v[l], v[l + 2]);
  return op(v[0], v[1]);
}

constexpr int kCombGroups = kHeadDim / kScaleBlock; // 8 groups of 32 dims per row

// One combine unit: request b, the RPW = 32 / LPR rows [row0, row0 + RPW) of its 112, the 32-dim
// groups [grp0, grp0 + G); lane = sub x RPW + r: row row0 + r, dims 32 grp + (32 / LPR) sub .. of
// every group (LPR lanes share a row; a warp's lanes of one sub read consecutive rows of a 4-dim
// group: contiguous loads). The partition changes no value (every dim is one independent
// expression; the per-row scalars are computed by every lane of the row in the same order). `first`
// (the units of two lanes per row in calls whose units fit the grid's warps once, CTA-uniform): the
// request's item done words are polled by warp 0 alone and handed to the CTA's other warps by a CTA
// barrier (the round runs on all eight warps with units of one request: see combine_phase), instead
// of by all eight warps while the call's slowest items still drain; calls of several rounds poll
// per warp, so the warps of a CTA run their rounds independently.
template <int LPR>
__device__ __forceinline__ void combine_unit(Ctx &c, int layer, int b, int row0, int grp0, int G,
                                             int parts, bool first = false) {
  constexpr int RPW = 32 / LPR, DPL = kScaleBlock / LPR, E = DPL / 4;
  int const r = c.lane % RPW, sub = c.lane / RPW;
  int const m = row0 + r;
  bool const live = m < kAttnRows;
  int const mm = live ? m : 0;
  int const h = mm / kRows, t = mm % kRows;
  int const token = kRows * b + t;
  int const nitems = req_items(c.misc, b);
  // the request's items landed (tagged words; split items: lane p nitems + i polls part p of item
  // i, at most 4 x 8 lanes)
  static_assert(4 * kAttnItems <= 32, "one lane per item part");
  bool const cta_poll =
      LPR <= 2 && first; // (compile-time false for the eight- and four-lane units)
  if ((!cta_poll || c.warp == 0) && c.lane < parts * nitems) {
    uint32_t const *w = attn_done_word_part(c.arena, c.lane / nitems, layer, b, c.lane % nitems);
    uint32_t v = ld_relaxed_gpu(w); // (relaxed polls, then this lane's acquire-only fence below)
    if (v != c.epoch) {
      unsigned long long const start = globaltimer();
      do {
        check_deadline(start);
        v = ld_relaxed_gpu(w);
      } while (v != c.epoch);
    }
    fence_acquire_gpu(); // the polling lane completes the acquire itself before the barrier passes
                         // the order on
  }
  if (cta_poll)
    consumer_sync(); // (every warp of a CTA with units: the call's one round, units of one request)
  else
    __syncwarp();
  // every lane: an acquire-only fence after the barrier, behind the polling lanes' completed
  // acquires (each saw its word at this call's generation), before its partial loads
  fence_acquire_gpu();
  if (nitems == 0) { // no items scored the rows: this warp scores its block's rows
    uint8_t const *qimg = attn_qimg(c.scratch, b);
    attn_block_scores(
        c, b, row0, row0 + RPW < kAttnRows ? row0 + RPW : kAttnRows, 0, 1,
        [&](int rr, int p) {
          return ld_relaxed_gpu(reinterpret_cast<uint32_t const *>(qimg + qimg_pair_off(rr, p)));
        },
        [&](int j, int p) {
          return ld_relaxed_gpu(
              reinterpret_cast<uint32_t const *>(attn_kfresh(c.scratch, kRows * b + j)) + p);
        });
    __syncwarp();
  }
  uint16_t const *vrow0 =
      qkv_row(c, kRows * b) + kQSize + kHeadDim; // block key j's v row: vrow0 + j * kQkvRows
  float4 const *part0 = attn_partial4(c.scratch, b, 0) + mm;
  // (eight lanes per row: the lane's one 4-dim group's item partials and block v values are loaded
  // with the row's statistics, one round of loads instead of two; the values are the same)
  float4 o8[DPL == 4 ? kAttnItems : 1];
  uint2 v8[DPL == 4 ? kRows : 1];
  if constexpr (DPL == 4) {
    int const d = kScaleBlock * grp0 + DPL * sub, g4 = d / 4;
#pragma unroll
    for (int i = 0; i < kAttnItems; ++i)
      o8[i] = (live && i < nitems) ? __ldcg(part0 + (size_t(i) * (kHeadDim / 4) + g4) * kAttnRows)
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
    for (int j = 0; j < kRows; ++j)
      v8[j] = __ldcg(reinterpret_cast<uint2 const *>(vrow0 + size_t(j) * kQkvRows + d));
  }
  // the row's statistics, block scores, weights and l
  float s[kRows], wi[kAttnItems], pj[kRows], l = 0.0f;
  {
    float const *srow = attn_scores(c.scratch, b) + mm * 8;
    float mi[kAttnItems], li[kAttnItems];
#pragma unroll
    for (int j = 0; j < kRows; ++j)
      s[j] = __ldcg(srow + j);
#pragma unroll
    for (int i = 0; i < kAttnItems; ++i) {
      float2 st = make_float2(kNegInf, 0.0f);
      if (i < nitems)
        st = __ldcg(reinterpret_cast<float2 const *>(attn_stats(c.scratch, b, i) + 2 * mm));
      mi[i] = st.x;
      li[i] = st.y;
    }
    float slot[32];
#pragma unroll
    for (int x = 0; x < 32; ++x) {
      float v = kNegInf;
      if (x < kAttnItems) // (a missing item's maximum was loaded as kNegInf: the same slot value as
                          // no item)
        v = mi[x < kAttnItems ? x : 0];
      if (x < kRows)
        v = fmaxf(v, s[x < kRows ? x : 0]);
      slot[x] = v;
    }
    float const mx = lane0_tree(slot, [](float a, float bb) { return fmaxf(a, bb); });
#pragma unroll
    for (int x = 0; x < 32; ++x) {
      float v = 0.0f;
      if (x < kAttnItems) { // (every item's weight as straight-line code; a missing item's,
                            // exp2f(-inf) = 0, is not added)
        float const w = exp2f(__fsub_rn(mi[x < kAttnItems ? x : 0], mx));
        wi[x < kAttnItems ? x : 0] = w;
        v = x < nitems ? fmaf(li[x < kAttnItems ? x : 0], w, v) : v;
      }
      if (x < kRows) {
        float const p = exp2f(__fsub_rn(s[x < kRows ? x : 0], mx));
        pj[x < kRows ? x : 0] = p;
        v = __fadd_rn(v, p);
      }
      slot[x] = v;
    }
    l = lane0_tree(slot, [](float a, float bb) { return __fadd_rn(a, bb); });
  }
  uint8_t *act = c.arena + kActAttn;
#pragma unroll 1
  for (int gg = 0; gg < G; ++gg) {
    int const d0 = kScaleBlock * (grp0 + gg) + DPL * sub; // the lane's first dim of the group
    float value[DPL];
#pragma unroll
    for (int e = 0; e < E; ++e) {
      int const d = d0 + 4 * e, g4 = d / 4;
      float4 o[kAttnItems];
#pragma unroll
      for (int i = 0; i < kAttnItems; ++i)
        o[i] = DPL == 4 ? o8[DPL == 4 ? i : 0]
               : (live && i < nitems)
                   ? __ldcg(part0 + (size_t(i) * (kHeadDim / 4) + g4) * kAttnRows)
                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      float vv[kRows][4];
#pragma unroll
      for (int j = 0; j < kRows; ++j) {
        uint2 const raw =
            DPL == 4 ? v8[DPL == 4 ? j : 0]
                     : __ldcg(reinterpret_cast<uint2 const *>(vrow0 + size_t(j) * kQkvRows + d));
        float2 const v01 = bf2x2(raw.x), v23 = bf2x2(raw.y);
        vv[j][0] = v01.x, vv[j][1] = v01.y, vv[j][2] = v23.x, vv[j][3] = v23.y;
      }
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float g[4];
#pragma unroll
        for (int cg = 0; cg < 4; ++cg) {
          float a = 0.0f;
#pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            int const i = cg + 4 * kk;
            float const ov = k == 0 ? o[i].x : k == 1 ? o[i].y : k == 2 ? o[i].z : o[i].w;
            a = i < nitems ? fmaf(ov, wi[i], a)
                           : a; // (a missing item adds nothing: a stays as it is)
          }
#pragma unroll
          for (int j = cg; j < kRows; j += 4)
            a = fmaf(vv[j][k], pj[j], a);
          g[cg] = a;
        }
        float total = g[0];
        total = __fadd_rn(total, g[1]);
        total = __fadd_rn(total, g[2]);
        total = __fadd_rn(total, g[3]);
        value[4 * e + k] = bf16r(__fdiv_rn(total, l));
      }
    }
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < DPL; ++k)
      amax = fmaxf(amax, fabsf(value[k]));
#pragma unroll
    for (int mask = RPW; mask < 32; mask <<= 1) // the LPR lanes of the row: the group maximum
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    uint32_t codes[DPL / 4];
#pragma unroll
    for (int k = 0; k < DPL / 4; ++k)
      codes[k] = to_e4m3x2(value[4 * k] * inv, value[4 * k + 1] * inv) |
                 (to_e4m3x2(value[4 * k + 2] * inv, value[4 * k + 3] * inv) << 16);
    if (live) {
      int const off = h * kHeadDim + d0;
      if constexpr (DPL == 4) { // (eight lanes per row: the lane's four codes, one 4-byte store)
        *reinterpret_cast<uint32_t *>(act + act_data_off(kRowsCap, token, off)) = codes[0];
      } else {
#pragma unroll
        for (int k = 0; k < DPL / 4;
             k += 2) // 8 codes per 8-byte store (inside one 16-byte chunk of the stage row)
          *reinterpret_cast<uint2 *>(act + act_data_off(kRowsCap, token, off + 4 * k)) =
              make_uint2(codes[k], codes[k + 1]);
      }
      if (sub == 0)
        act[act_sf_off(kRowsCap, token, off / kScaleBlock)] = uint8_t(scale);
    }
  }
}
// The items' partials of a unit's rows and dims, dead once the unit read them (a (row, 4-dim group)
// belongs to one unit): lane r % 8 == 0 drops the 128-byte lines of rows r .. r + 7 of its groups.
// Issued after the phase's output arrival (off its path): no later pass of this kernel writes
// region 1 (the o partials have a region of their own), and its next writers (the next layer
// kernel's items, the head's logits) store only after their griddepcontrol.wait saw this kernel
// complete.
template <int LPR>
__device__ __forceinline__ void combine_unit_drops(Ctx &c, int b, int row0, int grp0, int G) {
  constexpr int RPW = 32 / LPR, DPL = kScaleBlock / LPR, E = DPL / 4;
  int const r = c.lane % RPW, sub = c.lane / RPW;
  int const m = row0 + r;
  if (m < kAttnRows && (r & 7) == 0) {
    int const nitems = req_items(c.misc, b);
    for (int gg = 0; gg < G; ++gg)
      for (int e = 0; e < E; ++e) {
        int const g4 = (kScaleBlock * (grp0 + gg) + DPL * sub + 4 * e) / 4;
        for (int i = 0; i < nitems; ++i)
          discard_l2_line(attn_partial4(c.scratch, b, i) + size_t(g4) * kAttnRows + m);
      }
  }
}

// The units of the phase, one warp each over the grid: LPR = 8 (4 rows x 1 group per unit, 224
// units per request: a lane four dims) while they fit the grid's warps, else LPR = 4 (8 rows x 1
// group per unit, 112 units per request) while they fit the grid's warps, else LPR = 2 (16 rows, 56
// per request): up to four waves of the two-lane units end before one wave of one-lane units with
// twice the rows per lane would (a lane's chain of dependent loads stays short). At every supported
// grid (at least 120 CTAs) and request count (at most 64) the two-lane units fit four waves
// (static_assert in combine_phase), so no one-lane form is compiled (G, the groups per unit, is 1
// for every form). `parts`: the call's items ran as `parts` dim parts (attention_phase): every item
// has `parts` done words. In calls with more attention items than CTAs (CTAs 0, 1, .. ran one item
// more than the last ones) the units go to the CTAs from the last one down (warp w of CTA grid - 1
// - k takes units 8 k + w, 8 k + w + 8 grid, ..), so the CTAs that ran the extra item round are not
// also the ones that run an extra wave of units: the same units and values on other warps. The item
// count is the attention phase's prefix total (s_pref[B] in the staging buffer, written before that
// phase's CTA barrier; nothing writes those bytes between the two phases).
__device__ void combine_phase(Ctx &c, int layer, int parts, unsigned long long *go = nullptr) {
  int const B = c.misc->requests;
  int const nwarps = c.grid * kConsumerWarps;
  // (lanes per row: 8 / 4 while the units fit the grid's warps once, else 2 -- the two-lane units
  // fit four waves for every supported request count and grid: B x 7 x 8 <= 4 x 8 x kMinGrid; the
  // one-lane units are not compiled)
  static_assert(kBatchCap * 7 * kCombGroups <= 4 * kMinGrid * kConsumerWarps,
                "two-lane units fit four waves at every supported size");
  int const lpr = B * 28 * kCombGroups <= nwarps ? 8 : B * 14 * kCombGroups <= nwarps ? 4 : 2;
  int const rpw = 32 / lpr;
  int const blocks = (kAttnRows + rpw - 1) / rpw; // row blocks per request
  constexpr int G = 1;                            // groups per unit
  int const slices = kCombGroups / G;
  int const upr = blocks * slices; // units per request
  int const units = B * upr;
  int const items = reinterpret_cast<int const *>(
      c.smem + kSmemAttnPref)[B]; // (the attention phase's item count)
  int const slot = items > c.grid ? c.grid - 1 - c.cta : c.cta; // (CTA-uniform)
  // (every round of the loop runs on all eight warps of the CTA with units of one request: upr, the
  // unit count and a round's first unit are multiples of kConsumerWarps, so the one round's CTA
  // barrier of the two-lane units is reached by every warp of a CTA with units)
  bool const one_round =
      units <=
      nwarps; // (the call's units fit the grid's warps once: every CTA runs at most one round)
  // `go` (calls of at least kLateGoTokens rows): in calls whose units take at least two full rounds
  // of the grid's warps (every warp runs two rounds or more), thread 0 releases the ring space to
  // o_proj's weight stream as warp 0 starts its last round, so the refill overlaps the CTA's last
  // round instead of following the whole phase; smaller calls release it after the phase
  // (the ring space is idle since the attention phase's proxy fence and barrier, which precede this
  // phase)
  bool const mid_go =
      go != nullptr && units >= 2 * nwarps; // (CTA-uniform: the call's unit count and the grid)
  if (mid_go)
    consumer_sync(); // every consumer's proxy fence (the caller's, after the attention phase)
                     // precedes the arrival below
  bool released = go == nullptr;
  for (int u = slot * kConsumerWarps + c.warp; u < units; u += nwarps) { // warp-uniform
    if (mid_go && !released &&
        u + nwarps >= units) { // (warp 0's last round: its first is not, two rounds or more)
      if (c.tid == 0)
        mbar_arrive(smem_u32(go));
      released = true;
    }
    int const b = u / upr, rb = (u % upr) / slices, ds = u % slices;
    if (lpr == 8)
      combine_unit<8>(c, layer, b, rb * rpw, ds * G, G, parts);
    else if (lpr == 4)
      combine_unit<4>(c, layer, b, rb * rpw, ds * G, G, parts);
    else // (lpr == 2: the two-lane units fit four waves at every supported request count and grid)
      combine_unit<2>(c, layer, b, rb * rpw, ds * G, G, parts, one_round); // (the call's one round)
  }
  fence_proxy_async_global_only(); // the o_proj rows, then the release: the bulk copies read them
  consumer_sync(); // (the release below is cumulative over the CTA's stores ordered by the barrier)
  if (c.tid == kConsumerThreads - 1) // every CTA arrives (the last consumer thread): o_proj's
                                     // weight stream waits for grid arrivals
    red_add_release_gpu(counter(c.arena, kCntAttnAct + layer), 1u);
  // (the four-row units of eight lanes per row drop nothing: a 128-byte line of a 4-dim group holds
  // eight rows, read by two units that may run on different CTAs)
  if (c.misc->tokens >= kDiscardMinTokens &&
      lpr != 8) // the units' dead item partials (every unit's reads precede the barrier above)
    for (int u = slot * kConsumerWarps + c.warp; u < units;
         u += nwarps) { // (the same units as above, each on its warp)
      int const b = u / upr, rb = (u % upr) / slices, ds = u % slices;
      if (lpr == 4)
        combine_unit_drops<4>(c, b, rb * rpw, ds * G, G);
      else
        combine_unit_drops<2>(c, b, rb * rpw, ds * G, G);
    }
  if (!released && c.tid == 0) // (the release after the phase)
    mbar_arrive(smem_u32(go));
}

} // namespace
} // namespace dspark_draft
