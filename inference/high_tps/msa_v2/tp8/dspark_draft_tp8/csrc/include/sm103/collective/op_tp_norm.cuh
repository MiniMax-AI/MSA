#pragma once

// OP tp_norm: TP rank-ordered sum + residual + Gemma RMSNorm, then the MXFP8 publish of the normed
// rows (or the final output rows). Stage 0 starts the residual stream with the embedding rows (the
// table is replicated: no TP sum).

#include "common/sync.cuh"

namespace dspark_draft {
namespace {

// The items of a stage sit on CTAs 0 .. kNormCtas - 1, kNormItemsPerCta each (item = token row t,
// 32-column group g), eight threads per item, four columns per thread: the TP sum of its columns
// (kTp senders, rank order, FP32) + residual, the item's sum of squares published as a tagged word,
// the row totals summed from the 224 item words in one fixed tree (identical bits on every CTA and
// rank), then the Gemma norm and the MXFP8 group of the item (plain stores) and one release arrival
// of the item CTA on the stage counter. Consumers wait for the kArrivals arrivals, then copy the
// rows (load_act_dist). u32 index in the kHeadFrag buffer of pair word i (columns 2i, 2i + 1) of
// final row t: the lm_head B fragment of warp w, stage st, k-step jj, lane (t, tig), register h
// (op_head.cuh head_lm: pair word st * 512 + (8 w + jj) * 8 + tig + 4 h of the row).
__host__ __device__ constexpr int head_frag_index(int t, int i) {
  return ((((((i % 512) / 64) * 7 + i / 512) * 8 + ((i % 512) / 8) % 8) * 8 + t) * 4 +
          (i % 8) % 4) *
             2 +
         (i % 8) / 4;
}
namespace norm_dist_detail {
__device__ __forceinline__ uint32_t *count(uint8_t *arena, int stage) {
  return at<uint32_t>(arena, kDistCount + size_t(stage) * 128);
}
__device__ __forceinline__ uint8_t *act(uint8_t *arena, int stage) {
  return at<uint8_t>(arena, kDistAct + size_t(stage) * kDistActBytes);
}
// The arrivals on a stage's counter per call: only the CTAs with norm items arrive (CTAs 0 ..
// kNormCtas - 1, the only writers of the stage's activation, residual and output rows;
// prepare_plan: grid * kNormItemsPerCta >= kNormItems), so a GEMM's activation copy and the next
// stage's residual reads wait for the writers, not for the kernel's last resident CTAs.
constexpr uint32_t kArrivals = kNormCtas;
} // namespace norm_dist_detail

// One-shot TP sums: the producing GEMM's epilogue pushes each unit's BF16 partial columns to every
// rank (op_gemm_ops.cuh), and the consuming kernel's norm items add the kTp senders of their four
// columns themselves (rank order, FP32, one BF16 rounding, + residual, then the item's
// sum-of-squares tree); the item sums of squares are exchanged between the item CTAs of a rank as
// tagged words (kItemSs, written locally).
// The device-resident step (Args::loop 1): norm stage 0 of ATTN(0) (the embedding rows of the
// anchor and the six mask tokens: replicated table, no TP sum, no cross-CTA exchange) runs in the
// step's commit kernel (draft_commit.cu commit_embed_norm), on the commit's item CTAs 0 ..
// kNormCtas - 1 while their fc rings fill; ATTN(0) skips it (draft_layers.cu layer_body). The same
// items, arithmetic, stores and counter arrivals (the backbone's generation); the host-driven draft
// (loop 2) keeps it in ATTN(0).

// kOutput: the final norm (HEAD: BF16 rows to `out` and the head's fragment copy, no residual /
// MXFP8 publish); kMayEmbed: the stage may be 0 (ATTN: the embedding rows); each kernel compiles
// only the paths it runs (instruction footprint).
template <bool kOutput, bool kMayEmbed>
__device__ void norm_dist(Ctx &c, int stage, uint16_t const *weight, uint16_t *out) {
  using namespace norm_dist_detail;
  constexpr bool output = kOutput;
  bool const embed = kMayEmbed && stage == 0;
  // The items sit on the lowest CTAs, kNormItemsPerCta each (every thread busy): a dependent grid's
  // CTAs are dispatched in index order as its predecessor's CTAs exit, so the high CTAs of this
  // kernel become resident late; they have no items and do not arrive on the stage counter
  // (prepare_plan: grid * kNormItemsPerCta >= kNormItems).
  int const per = kNormItemsPerCta;
  // cta >= 0 always holds; the select keeps the kernels' instruction schedule (the plain product
  // compiles to another one)
  int const first = c.cta >= 0 ? c.cta * per : kNormItems;
  int const n = first < kNormItems ? (kNormItems - first < per ? kNormItems - first : per) : 0;
  bool const active = c.tid < 8 * n;
  int const item = first + c.tid / 8, q = c.tid % 8;
  int const t = active ? item / kNormGroups : 0,
            col = active ? (item % kNormGroups) * kScaleBlock + q * 4 : 0;
  int const row_a = n > 0 ? first / kNormGroups : 0,
            row_b = n > 0 ? (first + n - 1) / kNormGroups : 0;
  uint16_t *residual = at<uint16_t>(c.arena, kResidual) + size_t(t) * kHidden + col;
  uint2 const wv = active ? __ldg(reinterpret_cast<uint2 const *>(weight + col)) : make_uint2(0, 0);
  uint2 const ev = embed && active ? __ldg(reinterpret_cast<uint2 const *>(
                                         c.a.embed + size_t(c.misc->input_ids[t]) * kHidden + col))
                                   : make_uint2(0, 0);
  // stage 0: the rows' item sums of squares are computed here from the replicated embedding rows
  // (thread i < 224: group i of rows a and b), in the item lanes' exact order, instead of being
  // exchanged between the CTAs through tagged words: no L2 round trip behind the kernel's entry
  // weight burst
  uint4 erow[2][kScaleBlock / 8];
  if (embed && n > 0 && c.tid < kNormGroups) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int const row = r == 0 ? row_a : row_b;
      uint4 const *src = reinterpret_cast<uint4 const *>(
          c.a.embed + size_t(c.misc->input_ids[row]) * kHidden + c.tid * kScaleBlock);
#pragma unroll
      for (int k = 0; k < kScaleBlock / 8; ++k)
        erow[r][k] = r == 0 || row_b != row_a ? __ldg(src + k) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  // the gamma (and stage 0's embedding) loads are issued: release the weight stream. An item CTA of
  // a stage > 0 releases it only after its items (norm_stage), so its ring fill does not share the
  // SM's memory pipe with the latency-critical polls of the partials and item sums of squares.
  if (c.issue_gate && (embed || n == 0)) {
    issue_gate_arrive();
    c.issue_gate = false;
  }
  float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (embed) {
    if (active) {
      float2 const lo = bf2x2(ev.x), hi = bf2x2(ev.y);
      x[0] = lo.x, x[1] = lo.y, x[2] = hi.x, x[3] = hi.y;
    }
  } else {
    // One-shot TP sum: every sender pushed its whole partial rows to every rank (kLL,
    // sender-indexed, tag = generation + 1). The residual of stage - 1 is proven by one acquire of
    // that stage's counter, then one barrier. Early reads: every item thread then issues its
    // residual read and its first read of the kTp senders' pair words BEFORE the gate (not after
    // the gate's barrier, one full L2 round trip behind the last wave): the words of the producing
    // GEMM's earlier waves are in L2 by then. The columns of the producing GEMM's last wave (o_proj
    // and down both run 448 = 3 x 148 + 4 units, so units 444 .. 447 = columns 7104 .. 7167 on 148
    // SMs) arrive last: those threads poll their own words with a short backoff; every word is
    // validated (tag checked) before the barrier, so the early reads and the gate only shape
    // timing.
    uint32_t const flag = sum_generation(c, stage) + 1u;
    int const buf = int((flag - 1u) & 1u);
    if (c.warp == 0 && c.lane == 0 && n > 0) // a CTA without items reads nothing
                                             // (and does not arrive on the counter)
      wait_count(count(c.arena, stage - 1), c.epoch * kArrivals);
    consumer_sync();
    uint2 const rv = active ? __ldcg(reinterpret_cast<uint2 const *>(residual)) : make_uint2(0, 0);
    // the kTp senders' pair words of the item's four columns (two words each, one 16-byte load per
    // sender)
    uint64_t w0[kTp], w1[kTp];
    uint64_t const *const src = ll_row(c.arena, buf, 0, t) + col / 2;
    constexpr size_t kSenderStride =
        size_t(kRows) * kLLWords; // ll_row(.., s + 1, t) - ll_row(.., s, t)
    if (active) {
#pragma unroll
      for (int s = 0; s < kTp; ++s)
        ld_ll2(src + s * kSenderStride, w0[s], w1[s]);
    }
    // Every item thread polls its own words to completion BEFORE the gate's barrier (the missing
    // ones are read again, with a short backoff), so nothing is read after it. Lanes 0 .. kTp - 1
    // of warp 0 still gate (backoff) on each sender's word of the producing GEMM's last unit, whose
    // last wave ends the phase, so no CTA reaches its row-total polls while the partials fly.
    if (active) {
      unsigned long long start = 0;
      for (;;) {
        bool ok = true;
#pragma unroll
        for (int s = 0; s < kTp; ++s)
          ok &= uint32_t(w0[s] >> 32) == flag && uint32_t(w1[s] >> 32) == flag;
        if (ok)
          break;
        if (start == 0)
          start = globaltimer();
        else
          check_deadline(start);
        __nanosleep(32);
#pragma unroll
        for (int s = 0; s < kTp; ++s)
          if (uint32_t(w0[s] >> 32) != flag || uint32_t(w1[s] >> 32) != flag)
            ld_ll2(src + s * kSenderStride, w0[s], w1[s]);
      }
    }
    if (c.warp == 0 && n > 0 && c.lane < kTp) {
      uint64_t const *gate =
          ll_row(c.arena, buf, c.lane, kRows - 1) + (kHidden / kTallRows - 1) * (kTallRows / 2);
      unsigned long long start = 0;
      while (uint32_t(ld_relaxed_sys_u64(gate) >> 32) != flag) {
        if (start == 0)
          start = globaltimer();
        else
          check_deadline(start);
        __nanosleep(32); // a short backoff: the last unit's words land last
      }
    }
    consumer_sync();
    if (active) {
      // the senders in rank order (FP32), BF16 (the all-reduce output), + residual
      float2 s0 = bf2x2(uint32_t(w0[0])), s1 = bf2x2(uint32_t(w1[0]));
#pragma unroll
      for (int r = 1; r < kTp; ++r) {
        s0 = f2_add(s0, bf2x2(uint32_t(w0[r])));
        s1 = f2_add(s1, bf2x2(uint32_t(w1[r])));
      }
      float2 const v0 = f2_add(bf2x2(f2bf2(s0.x, s0.y)), bf2x2(rv.x));
      float2 const v1 = f2_add(bf2x2(f2bf2(s1.x, s1.y)), bf2x2(rv.y));
      x[0] = v0.x, x[1] = v0.y, x[2] = v1.x, x[3] = v1.y;
    }
  }
  if (active && !output)
    *reinterpret_cast<uint2 *>(residual) = make_uint2(f2bf2(x[0], x[1]), f2bf2(x[2], x[3]));
  // the item's sum of squares (eight lanes, fixed tree)
  float ss = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    ss = fmaf(x[i], x[i], ss);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  // stage > 0: the item sums of squares of this rank's item CTAs; the item's own (the tree above)
  // is published here
  uint64_t *ssw = at<uint64_t>(c.arena, kItemSs);
  uint64_t const tag = uint64_t(sum_generation(c, stage) + 1u) << 32;
  if (!embed && active && q == 0)
    st_relaxed_gpu_u64(ssw + item, tag | __float_as_uint(ss));
  // the totals of rows a and b: thread i < 224 holds item word i of each row, warp trees, then the
  // warp sums in warp order
  float part[2] = {0.0f, 0.0f};
  if (embed && n > 0 && c.tid < kNormGroups) {
    // item (row, group tid): its eight lanes' four-value FMA chains and their xor-1 / 2 / 4 tree,
    // as the item lanes compute it
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      float l[8];
#pragma unroll
      for (int k = 0; k < kScaleBlock / 8; ++k) {
        uint32_t const w[4] = {erow[r][k].x, erow[r][k].y, erow[r][k].z, erow[r][k].w};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          float2 const lo = bf2x2(w[2 * h]), hi = bf2x2(w[2 * h + 1]);
          float s = 0.0f;
          s = fmaf(lo.x, lo.x, s);
          s = fmaf(lo.y, lo.y, s);
          s = fmaf(hi.x, hi.x, s);
          s = fmaf(hi.y, hi.y, s);
          l[2 * k + h] = s;
        }
      }
      part[r] = ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
    }
    if (row_b == row_a)
      part[1] = 0.0f;
  } else if (n > 0 && c.tid < kNormGroups) {
    uint64_t wa = 0;
    uint64_t wb = row_b != row_a ? 0 : tag;
    unsigned long long start = 0;
    while ((wa & ~uint64_t(0xffffffffu)) != tag || (wb & ~uint64_t(0xffffffffu)) != tag) {
      if ((wa & ~uint64_t(0xffffffffu)) != tag)
        wa = ld_relaxed_sys_u64(ssw + row_a * kNormGroups + c.tid);
      if ((wb & ~uint64_t(0xffffffffu)) != tag)
        wb = ld_relaxed_sys_u64(ssw + row_b * kNormGroups + c.tid);
      if (start == 0)
        start = globaltimer();
      else
        check_deadline(start);
    }
    part[0] = __uint_as_float(uint32_t(wa));
    part[1] = row_b != row_a ? __uint_as_float(uint32_t(wb)) : 0.0f;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float v = part[r];
    for (int mask = 16; mask > 0; mask >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, mask);
    if (c.lane == 0)
      c.misc->ssred[r][c.warp] = v;
  }
  consumer_sync();
  float total[2] = {0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total[r] += c.misc->ssred[r][w];
  float const factor = rsqrtf((t == row_a ? total[0] : total[1]) / float(kHidden) + c.a.eps);
  uint32_t const wb2[2] = {wv.x, wv.y};
  float y[4], amax = 0.0f;
#pragma unroll
  for (int w = 0; w < 2; ++w) {
    float2 const p =
        f2_mul(f2_mul(make_float2(x[2 * w], x[2 * w + 1]), make_float2(factor, factor)),
               f2_add(make_float2(1.0f, 1.0f), bf2x2(wb2[w])));
    float2 const r = bf2x2(f2bf2(p.x, p.y));
    y[2 * w] = r.x;
    y[2 * w + 1] = r.y;
    amax = fmaxf(amax, fmaxf(fabsf(r.x), fabsf(r.y)));
  }
  if constexpr (output) {
    if (active) {
      uint32_t const p0 = f2bf2(y[0], y[1]), p1 = f2bf2(y[2], y[3]);
      *reinterpret_cast<uint2 *>(out + size_t(t) * kHidden + col) = make_uint2(p0, p1);
      uint32_t *frag = at<uint32_t>(c.arena, kHeadFrag); // the same pairs in the head's
                                                         // B-fragment order
      frag[head_frag_index(t, col / 2)] = p0;
      frag[head_frag_index(t, col / 2 + 1)] = p1;
    }
  } else {
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    if (active) {
      uint8_t *dst = act(c.arena, stage);
      *reinterpret_cast<uint32_t *>(dst + size_t(t) * kHidden + col) =
          to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16);
      if (q == 0)
        dst[size_t(kRows) * kHidden + item] = uint8_t(scale);
    }
  }
  consumer_sync();
  if (c.tid == 0 && n > 0)                          // the item CTAs only (kArrivals)
    red_add_release_gpu(count(c.arena, stage), 1u); // cumulative release: the barrier orders the
                                                    // CTA's stores before it
}

// The TP-sum / norm stage.
template <bool kOutput, bool kMayEmbed>
__device__ __forceinline__ void norm_stage(Ctx &c, int stage, uint16_t const *weight,
                                           uint16_t *out) {
  norm_dist<kOutput, kMayEmbed>(c, stage, weight, out);
  if (c.issue_gate) { // forms without an earlier arrival
    issue_gate_arrive();
    c.issue_gate = false;
  }
}

} // namespace
} // namespace dspark_draft
