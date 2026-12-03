#pragma once

// OP head: lm_head (this rank's 12504 vocab rows, BF16) on the 7 final-normed rows, then the vanilla markov head, greedy and
// strictly sequential over the 7 rows: step i adds markov_w2 . markov_w1[prev_i] to base row i (value =
// bf16(f32(base) + f32(bf16 bias))) and takes the largest value, lowest vocab id on ties, over the 16 ranks.
//
// CTA c owns the vocab rows of its 8-row groups (layout.hpp head plan) for both phases, so no grid-wide hand-over separates
// them: lm_head streams the CTA's rows through a TMA ring (the weight-stream warp starts at kernel entry, the rows are plan
// constants) into BF16 mma.sync (FP32 accumulation; warp w takes K blocks 2w, 2w + 1 of every stage and holds its activation
// fragments in registers; the eight warp sums are added in warp order), and the markov steps read the CTA's markov_w2 rows
// from shared memory (bulk-loaded at entry). A step's candidates travel in one hop: every CTA pushes its best (one tagged word,
// ordered key of the BF16 value and the vocab id) to every rank, and every CTA reduces the 16 x grid words itself.

#include "collective/op_tp_norm.cuh"

namespace dspark_draft {
namespace {

__host__ __device__ constexpr int head_group0(int cta, int grid) { return cta * kLmGroups / grid; }

// Markov slot word: [63:34] call tag (30 bits, never 0), [33:18] the order of the BF16 value, [17:0] 0x3ffff - vocab id. The
// largest word of a step is the largest value, the lowest id on ties (value 0 key 0 = no candidate).
constexpr uint64_t kKeyMask = (uint64_t(1) << 34) - 1u;
constexpr uint32_t kIdMask = 0x3ffffu;
static_assert(int64_t(kVocabShard) * kTp <= int64_t(kIdMask) + 1, "vocab ids fit the key");
__device__ __forceinline__ uint64_t markov_tag(uint32_t epoch) { return uint64_t((epoch - 1u) % 0x3fffffffu + 1u) << 34; }
// The step's anchor: the device-resident step reads it from the verify step's control words.
__device__ __forceinline__ int64_t head_anchor(Args const &a, HeadArgs const &h) {
  return a.loop == 1 ? int64_t(a.prep.draft_tokens[(1 - a.prep.parity) * 8]) : a.loop == 2 ? a.d_anchor : *h.anchor;
}
// v is BF16-rounded (its low 16 bits are zero): the high half of the sign-magnitude -> unsigned order map is exact; -0 == +0.
__device__ __forceinline__ uint64_t markov_key(float v, int64_t id) {
  uint32_t const u = __float_as_uint(v == 0.0f ? 0.0f : v);
  uint32_t const ord = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
  return (uint64_t(ord >> 16) << 18) | uint64_t(kIdMask - uint32_t(id));
}

// The weight-stream warp of the head: the CTA's markov_w2 rows (one bulk copy on misc->go), then every lm_head stage of the
// CTA's units in consumption order.
__device__ void head_stream(HeadArgs const &h, WeightMaps const &maps, uint8_t *smem, SmemMisc *misc, int group0, int ngroups,
                            int lane) {
  uint64_t const policy = evict_first_policy();
  if (lane == 0) {
    uint32_t const bar = smem_u32(&misc->go);
    uint32_t const bytes = uint32_t(ngroups) * 8u * kMarkovRank * 2u;
    mbar_expect_tx(bar, bytes);
    bulk_load(smem_u32(smem + kHeadSmemW2), h.w2 + size_t(group0) * 8 * kMarkovRank, bytes, bar, policy);
  }
  uint32_t const ring0 = smem_u32(smem + kHeadSmemRing);
  uint32_t item = 0;
  for (int gi = 0; gi < ngroups; gi += 2) {
    bool const pair = ngroups - gi >= 2;
    int const y = (group0 + gi) * 8;
    for (int st = 0; st < kLmStages; ++st, ++item) {
      uint32_t const s = item % kLmRing;
      if (item >= uint32_t(kLmRing))
        mbar_wait(smem_u32(&misc->empty[s]), ((item / kLmRing) & 1u) ^ 1u);
      if (lane == 0) {
        uint32_t const dst = ring0 + s * uint32_t(kLmSlotBytes);
        uint32_t const full = smem_u32(&misc->full[s]);
        mbar_expect_tx(full, uint32_t(pair ? 2 * kLmBoxBytes : kLmBoxBytes));
        tma_load_3d(dst, &maps.lm, 0, y, st * kLmStageBlocks, full, policy);
        if (pair)
          tma_load_3d(dst + kLmBoxBytes, &maps.lm, 0, y + 8, st * kLmStageBlocks, full, policy);
      }
      __syncwarp();
    }
  }
}

// bias = w2[r] . w1[prev] (FP32, 8 lanes per vocab row: lane q of a group takes the 16-byte pieces q, q + 8, q + 16, q + 24,
// then a fixed shuffle tree) of vocab row r = r0 + (lane >> 3); the row's BF16-rounded bias is returned in every lane.
__device__ __forceinline__ float markov_row_bias(uint4 const *s_w2, float2 const (&xw)[4][4], int r, int q, bool valid) {
  float acc = 0.0f;
  if (valid) {
#pragma unroll
    for (int m = 0; m < 4; ++m) {
      uint4 const wv = s_w2[r * (kMarkovRank / 8) + q + 8 * m];
      uint32_t const wb[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 const wf = bf2x2(wb[k]);
        acc = fmaf(wf.x, xw[m][k].x, acc);
        acc = fmaf(wf.y, xw[m][k].y, acc);
      }
    }
  }
  acc += __shfl_xor_sync(0xffffffffu, acc, 1);
  acc += __shfl_xor_sync(0xffffffffu, acc, 2);
  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
  return bf16r(acc);
}
// The biases of the lane group's three vocab rows r0, r0 + 32, r0 + 64 (rows >= nrows: unused), each in markov_row_bias's order
// (three independent FMA chains).
__device__ __forceinline__ void markov_row_bias3(uint4 const *s_w2, float2 const (&xw)[4][4], int r0, int q, int nrows, float (&out)[3]) {
  float acc[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint4 wv[3];
#pragma unroll
    for (int p = 0; p < 3; ++p)
      wv[p] = r0 + 32 * p < nrows ? s_w2[(r0 + 32 * p) * (kMarkovRank / 8) + q + 8 * m] : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int p = 0; p < 3; ++p) {
      uint32_t const wb[4] = {wv[p].x, wv[p].y, wv[p].z, wv[p].w};
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        float2 const wf = bf2x2(wb[k]);
        acc[p] = fmaf(wf.x, xw[m][k].x, acc[p]);
        acc[p] = fmaf(wf.y, xw[m][k].y, acc[p]);
      }
    }
  }
#pragma unroll
  for (int p = 0; p < 3; ++p) {
    float a = acc[p];
    a += __shfl_xor_sync(0xffffffffu, a, 1);
    a += __shfl_xor_sync(0xffffffffu, a, 2);
    a += __shfl_xor_sync(0xffffffffu, a, 4);
    out[p] = bf16r(a);
  }
}
// The warp's largest 64-bit key (every lane): the largest high word, then the largest low word among its holders.
__device__ __forceinline__ uint64_t warp_max_key(uint64_t v) {
  uint32_t const hi = uint32_t(v >> 32), mhi = __reduce_max_sync(0xffffffffu, hi);
  uint32_t const mlo = __reduce_max_sync(0xffffffffu, hi == mhi ? uint32_t(v) : 0u);
  return (uint64_t(mhi) << 32) | mlo;
}
__device__ __forceinline__ void markov_w1_frags(uint4 const *s_w1, int q, float2 (&xw)[4][4]) {
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    uint4 const xv = s_w1[q + 8 * m];
    xw[m][0] = bf2x2(xv.x), xw[m][1] = bf2x2(xv.y), xw[m][2] = bf2x2(xv.z), xw[m][3] = bf2x2(xv.w);
  }
}

// Step 0's markov bias (prev = the anchor, a step input) of the CTA's vocab rows into shared memory, between the final norm and
// the lm_head phase: the anchor's markov_w1 row was copied at kernel entry (cp.async), the CTA's markov_w2 rows land on `go`.
__device__ void head_bias0_issue(Ctx &c, HeadArgs const &h) {
  if (c.tid < kMarkovRank / 8)
    cp_async_16(smem_u32(c.smem + kHeadSmemW1) + 16u * uint32_t(c.tid),
                reinterpret_cast<uint4 const *>(h.w1 + size_t(head_anchor(c.a, h)) * kMarkovRank) + c.tid);
}
__device__ void head_bias0(Ctx &c, int ngroups) {
  cp_async_wait_all();
  consumer_sync();
  mbar_wait(smem_u32(&c.misc->go), 0); // the CTA's markov_w2 rows landed
  uint4 const *s_w2 = reinterpret_cast<uint4 const *>(c.smem + kHeadSmemW2);
  float *s_bias = reinterpret_cast<float *>(c.smem + kHeadSmemBias0);
  int const q = c.lane & 7, rr = c.lane >> 3, nrows = ngroups * 8;
  float2 xw[4][4];
  markov_w1_frags(reinterpret_cast<uint4 const *>(c.smem + kHeadSmemW1), q, xw);
  for (int r0 = c.warp * 4; r0 < nrows; r0 += kConsumerWarps * 4) {
    int const r = r0 + rr;
    float const b = markov_row_bias(s_w2, xw, r, q, r < nrows);
    if (q == 0 && r < nrows)
      s_bias[r] = b;
  }
}

// base logits of the CTA's vocab rows: D (16 vocab rows x 8 tokens) = lm_head rows (A, from the ring) x final rows^T (B, the
// warp's fragments in registers), FP32; the eight warp partials are added in warp order and rounded to BF16 (the lm_head GEMM
// output), stored as FP32 into the arena logits (the markov steps read them back).
__device__ void head_lm(Ctx &c, int group0, int ngroups) {
  int const lane = c.lane, g = lane >> 2, tig = lane & 3;
  // the final-normed rows `out`: every CTA of the norm stage arrived (their plain stores precede the release arrival)
  if (c.tid == 0)
    wait_count(norm_dist_detail::count(c.arena, 2 * kLayers), c.epoch * uint32_t(c.grid));
  consumer_sync();
  // B fragments (token g, the k pairs 2 tig, 2 tig + 8 of each 16-value step) of stage st, step jj: K st * 1024 + (8 warp + jj) * 16,
  // from the final norm's fragment-ordered copy (kHeadFrag): one coalesced 8-byte load per step and lane
  static_assert(head_frag_index(1, 4) == 2 * 1 * 4 + 1 && head_frag_index(0, 8) == 2 * 8 * 4 && head_frag_index(0, 64) == 2 * 7 * 8 * 8 * 4,
                "fragment order");
  uint32_t bf[kLmStages][8][2];
  {
    uint64_t const *frag = at<uint64_t>(c.arena, kHeadFrag) + size_t(c.warp) * kLmStages * 8 * 8 * 4;
#pragma unroll
    for (int st = 0; st < kLmStages; ++st)
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        uint64_t const v = g < kRows ? __ldcg(reinterpret_cast<unsigned long long const *>(frag) + ((st * 8 + jj) * 8 + g) * 4 + tig) : 0ull;
        bf[st][jj][0] = uint32_t(v);
        bf[st][jj][1] = uint32_t(v >> 32);
      }
  }
  float *logits = at<float>(c.arena, kHeadLogits);
  float *s_logit = reinterpret_cast<float *>(c.smem + kHeadSmemLogit);
  float *red_base = reinterpret_cast<float *>(c.smem + kHeadSmemRed);
  uint32_t const ring0 = smem_u32(c.smem + kHeadSmemRing);
  int const lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lhalf = lane >> 4;
  uint32_t const row_off = uint32_t(lrow >> 3) * kLmBoxBytes + uint32_t(lrow & 7) * kKBlock;
  uint32_t item = 0;
  int parity = 0;
  for (int gi = 0; gi < ngroups; gi += 2, parity ^= 1) {
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int st = 0; st < kLmStages; ++st, ++item) {
      uint32_t const s = item % kLmRing;
      mbar_wait(smem_u32(&c.misc->full[s]), (item / kLmRing) & 1u);
      uint32_t const slot = ring0 + s * uint32_t(kLmSlotBytes);
      // the stage's fragments first, then the slot goes back to the weight stream, then the (same-order) MMAs
      uint32_t a[8][4];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        int const jg = 8 * c.warp + jj; // 32-byte group of the stage row: K block jg / 4, piece jg % 4
        uint32_t const addr = slot + uint32_t(jg >> 2) * (8u * kKBlock) + row_off + (uint32_t(((jg & 3) * 2 + lhalf) ^ (lrow & 7)) << 4);
        ldsm_x4(a[jj], addr);
      }
      __syncwarp();
      if (lane == 0)
        mbar_arrive(smem_u32(&c.misc->empty[s]));
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        mma_bf16_reg(d, a[jj], bf[st][jj][0], bf[st][jj][1]);
    }
    float *red = red_base + parity * kConsumerWarps * 32 * 4;
    *reinterpret_cast<float4 *>(red + (c.warp * 32 + lane) * 4) = make_float4(d[0], d[1], d[2], d[3]);
    consumer_sync();
    // No barrier after the epilogue: the next unit reduces into the other buffer (see gemm_unit).
    int const rows = ngroups - gi >= 2 ? 16 : 8;
    if (c.tid < 16 * kRows) {
      int const r = c.tid / kRows, t = c.tid % kRows;
      if (r < rows) {
        int const lane_r = (r & 7) * 4 + (t >> 1), j = (r >> 3) * 2 + (t & 1);
        float v = red[lane_r * 4 + j];
#pragma unroll
        for (int w = 1; w < kConsumerWarps; ++w)
          v += red[(w * 32 + lane_r) * 4 + j];
        logits[size_t(t) * kVocabShard + (group0 + gi) * 8 + r] = bf16r(v);
        s_logit[t * kLmMaxRows + gi * 8 + r] = bf16r(v); // the markov steps' copy (the arena rows are the stages() readout)
      }
    }
  }
  consumer_sync(); // the shared logits precede the markov steps
}

__device__ __forceinline__ uint64_t *markov_rank_slots(uint8_t *arena, int i) { return at<uint64_t>(arena, kHeadRank) + size_t(i) * kTp; }
static_assert(kHeadCta % 128 == 0 && kHeadRank % 128 == 0 && 1024 + kRows * 128 <= kRows * 256 * 16, "markov exchange words");
// Every CTA's best key of step i (tagged u64 [kRows][256], after the rank word / counter lines of the kHeadCta region): the rank's
// aggregator (CTA 0) polls them all.
__device__ __forceinline__ uint64_t *markov_cta_slots(uint8_t *arena, int i) { return at<uint64_t>(arena, kHeadCta + 2048) + size_t(i) * 256; }
static_assert(2048 + kRows * 256 * 8 <= kRows * 256 * 16, "markov CTA slots");


// The 7 greedy steps. A step's candidates meet in two hops: every CTA red.max's its best key (ordered value | ~vocab id) into
// the rank word and arrives on the step counter (acq_rel); the rank's last arriving CTA reads the rank's best and pushes it to
// every rank (one tagged word per rank); every CTA then reduces the 16 rank words (one lane of warp 0 polls each).
__device__ void head_markov(Ctx &c, HeadArgs const &h, int group0, int ngroups) {
  __shared__ uint64_t s_key[kConsumerWarps];
  __shared__ uint64_t s_win;
  int const row0 = group0 * 8, nrows = ngroups * 8;
  float *s_logit = reinterpret_cast<float *>(c.smem + kHeadSmemLogit);
  uint4 const *s_w2 = reinterpret_cast<uint4 const *>(c.smem + kHeadSmemW2);
  float const *s_bias0 = reinterpret_cast<float const *>(c.smem + kHeadSmemBias0);
  int64_t prev = head_anchor(c.a, h);
  uint64_t const tag = markov_tag(c.epoch);
  int64_t const id0 = int64_t(h.rank) * kVocabShard + row0;
  // 8 lanes per vocab row (lane q of a group takes the 16-byte pieces q, q + 8, q + 16, q + 24), 4 rows per warp pass
  int const q = c.lane & 7, rr = c.lane >> 3;
  for (int i = 0; i < kRows; ++i) {
    // bias = w2[r] . w1[prev] (FP32, rounded to BF16; step 0: precomputed before the lm_head phase), value = bf16(base + bias);
    // steps > 0: the lane's pieces q, q + 8, q + 16, q + 24 of markov_w1[prev] straight from global memory (the row was
    // L2-prefetched as the previous step's rank candidates arrived)
    float2 xw[4][4];
    if (i > 0) {
      uint4 xv[4];
#pragma unroll
      for (int m = 0; m < 4; ++m)
        xv[m] = __ldg(reinterpret_cast<uint4 const *>(h.w1 + size_t(prev) * kMarkovRank) + q + 8 * m);
#pragma unroll
      for (int m = 0; m < 4; ++m)
        xw[m][0] = bf2x2(xv[m].x), xw[m][1] = bf2x2(xv[m].y), xw[m][2] = bf2x2(xv[m].z), xw[m][3] = bf2x2(xv[m].w);
    }
    uint64_t best = 0;
    static_assert(kLmMaxRows <= 3 * kConsumerWarps * 4, "three row passes of the eight warps");
    {
      int const rb = c.warp * 4 + rr; // the lane group's rows rb, rb + 32, rb + 64
      float bias[3];
      if (i > 0) {
        markov_row_bias3(s_w2, xw, rb, q, nrows, bias);
      } else {
#pragma unroll
        for (int p = 0; p < 3; ++p)
          bias[p] = rb + 32 * p < nrows ? s_bias0[rb + 32 * p] : 0.0f;
      }
#pragma unroll
      for (int p = 0; p < 3; ++p) {
        int const r = rb + 32 * p;
        if (r < nrows) {
          float const v = bf16r(s_logit[i * kLmMaxRows + r] + bias[p]);
          int64_t const id = id0 + r;
          if (id < h.vocab && v == v) {
            uint64_t const key = markov_key(v, id);
            best = key > best ? key : best;
          }
        }
      }
    }
    best = warp_max_key(best);
    if (c.lane == 0)
      s_key[c.warp] = best;
    consumer_sync();
    if (c.warp == 0) {
      uint64_t k = s_key[0];
#pragma unroll
      for (int w = 1; w < kConsumerWarps; ++w)
        k = s_key[w] > k ? s_key[w] : k;
      // rank-local hop: the CTA's best as a tagged slot word; the rank's aggregator (CTA 0) polls the grid's slot words of the
      // step (lane l: words l, l + 32, ...), reduces them and pushes the rank's best to every rank
      uint64_t *cslots = markov_cta_slots(c.arena, i);
      if (c.lane == 0)
        st_relaxed_gpu_u64(cslots + c.cta, tag | k);
      if (c.cta == 0) {
        constexpr int kPerLane = 256 / 32; // grid <= 256 (prepare_plan)
        uint64_t sw[kPerLane];
#pragma unroll
        for (int x = 0; x < kPerLane; ++x) {
          int const j = c.lane + 32 * x;
          sw[x] = j < c.grid ? ld_relaxed_gpu_u64(cslots + j) : tag;
        }
        unsigned long long start = 0;
        for (;;) {
          bool ok = true;
#pragma unroll
          for (int x = 0; x < kPerLane; ++x)
            ok &= (sw[x] & ~kKeyMask) == tag;
          if (__all_sync(0xffffffffu, ok))
            break;
          if (start == 0)
            start = globaltimer();
          else
            check_deadline(start);
#pragma unroll
          for (int x = 0; x < kPerLane; ++x) {
            int const j = c.lane + 32 * x;
            if ((sw[x] & ~kKeyMask) != tag)
              sw[x] = ld_relaxed_gpu_u64(cslots + j);
          }
        }
        uint64_t m = 0;
#pragma unroll
        for (int x = 0; x < kPerLane; ++x)
          m = (sw[x] & kKeyMask) > m ? (sw[x] & kKeyMask) : m;
        m = warp_max_key(m);
        if (c.lane < kTp)
          st_ll(markov_rank_slots(h.arena[c.lane], i) + h.rank, tag | m);
      }
      // cross-rank hop: lane r < 16 polls rank r's best; CTA r < 16 L2-prefetches the markov_w1 row of rank r's candidate as it
      // arrives (the next step reads the winner's row)
      uint64_t const *slots = markov_rank_slots(c.arena, i);
      uint64_t w = c.lane < kTp ? ld_relaxed_sys_u64(slots + c.lane) : tag;
      bool pending = i + 1 < kRows && c.lane == c.cta;
      unsigned long long start = 0;
      for (;;) {
        bool const ok = (w & ~kKeyMask) == tag;
        if (pending && ok) {
          uint64_t const key = w & kKeyMask;
          if (key != 0)
            bulk_prefetch_l2(h.w1 + size_t(kIdMask - uint32_t(key & kIdMask)) * kMarkovRank, uint32_t(kMarkovRank * 2));
          pending = false;
        }
        if (__all_sync(0xffffffffu, ok))
          break;
        if (start == 0)
          start = globaltimer();
        else
          check_deadline(start);
        if (!ok)
          w = ld_relaxed_sys_u64(slots + c.lane);
      }
      uint64_t m = warp_max_key(w & kKeyMask);
      if (c.lane == 0)
        s_win = m;
    }
    consumer_sync();
    uint64_t const win = s_win;
    prev = win != 0 ? int64_t(kIdMask - uint32_t(win & kIdMask)) : 0;
    if (c.cta == 0 && c.tid == 0) {
      h.ids[i] = int32_t(prev);
      if (h.ids2 != nullptr)
        h.ids2[i] = int32_t(prev);
    }
  }
}

} // namespace
} // namespace dspark_draft
