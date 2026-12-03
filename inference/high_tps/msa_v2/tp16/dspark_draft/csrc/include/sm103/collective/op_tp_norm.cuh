#pragma once

// OP tp_norm: TP16 rank-ordered sum + residual + Gemma RMSNorm, then the MXFP8 publish of the normed rows (or the final
// output rows). Stage 0 starts the residual stream with the embedding rows (the table is replicated: no TP sum).

#include "common/sync.cuh"

namespace dspark_draft {
namespace {

// Every CTA owns the contiguous items [cta * per, cta * per + per) of the stage (item = token row t, 32-column group g; per =
// ceil(1568 / grid)), eight threads per item, four columns per thread: the TP16 sum of its columns (16 senders, rank order,
// FP32) + residual, the item's sum of squares published as a tagged word, the row totals summed from the 224 item words in one
// fixed tree (identical bits on every CTA and rank), then the Gemma norm and the MXFP8 group of the item (plain stores) and one
// release arrival of the CTA on the stage counter. Consumers wait for grid arrivals, then copy the rows (load_act_dist).
// u32 index in the kHeadFrag buffer of pair word i (columns 2i, 2i + 1) of final row t: the lm_head B fragment of warp w, stage st,
// k-step jj, lane (t, tig), register h (op_head.cuh head_lm: pair word st * 512 + (8 w + jj) * 8 + tig + 4 h of the row).
__host__ __device__ constexpr int head_frag_index(int t, int i) {
  return ((((((i % 512) / 64) * 7 + i / 512) * 8 + ((i % 512) / 8) % 8) * 8 + t) * 4 + (i % 8) % 4) * 2 + (i % 8) / 4;
}
namespace norm_dist_detail {
__device__ __forceinline__ uint32_t *count(uint8_t *arena, int stage) { return at<uint32_t>(arena, kDistCount + size_t(stage) * 128); }
__device__ __forceinline__ uint8_t *act(uint8_t *arena, int stage) { return at<uint8_t>(arena, kDistAct + size_t(stage) * kDistActBytes); }
} // namespace norm_dist_detail

// Owner side of the TP16 sum of norm stage `stage` > 0 (layout.hpp kOwnCols): owner item (t, j) = row t, columns
// kOwnCols rank + 32 j .. + 31; thread (sender s, pair word p) polls one word, then lane q < 8 of warp 0 takes columns 4q .. 4q + 3
// exactly as an item lane does: the senders in rank order (FP32), BF16 (the all-reduce output), + residual, the item's sum of
// squares in the items' tree. The BF16 pairs and the sum of squares go to every rank.
__device__ void tp_owner(Ctx &c, int stage) {
  constexpr int kPairs = kScaleBlock / 2; // 16 pair words of an item
  __shared__ uint32_t s_part[kTp][kPairs];
  __shared__ uint64_t s_word[kPairs + 1];
  uint32_t const flag = sum_generation(c, stage) + 1u;
  int const buf = int((flag - 1u) & 1u);
  uint64_t const tag = uint64_t(flag) << 32;
  for (int oi = c.cta; oi < kOwnItems; oi += c.grid) {
    int const t = oi / kOwnGroups, j = oi % kOwnGroups;
    int const col0 = c.a.rank * kOwnCols + j * kScaleBlock;
    // the item's residual columns (the previous stage's, visible after the predecessor wait) load while the TP words arrive
    uint2 rv = make_uint2(0u, 0u);
    if (c.tid < kScaleBlock / 4)
      rv = __ldcg(reinterpret_cast<uint2 const *>(at<uint16_t>(c.arena, kResidual) + size_t(t) * kHidden + col0 + 4 * c.tid));
    {
      int const s = c.tid / kPairs, p = c.tid % kPairs;
      uint64_t const *src = ll_row(c.arena, buf, s, t) + col0 / 2 + p;
      uint64_t w = ld_relaxed_sys_u64(src);
      unsigned long long start = 0;
      while (uint32_t(w >> 32) != flag) {
        if (start == 0)
          start = globaltimer();
        else
          check_deadline(start);
        __nanosleep(32); // 98 owner CTAs x 256 pollers: a short backoff keeps their L2 traffic off the GEMM tails
        w = ld_relaxed_sys_u64(src);
      }
      s_part[s][p] = uint32_t(w);
    }
    consumer_sync();
    if (c.tid < kScaleBlock / 4) {
      int const q = c.tid;
      uint32_t const res[2] = {rv.x, rv.y};
      float x[4];
      uint32_t a[2];
#pragma unroll
      for (int w = 0; w < 2; ++w) {
        float2 sum = bf2x2(s_part[0][2 * q + w]);
#pragma unroll
        for (int r = 1; r < kTp; ++r)
          sum = f2_add(sum, bf2x2(s_part[r][2 * q + w]));
        a[w] = f2bf2(sum.x, sum.y);
        float2 const value = f2_add(bf2x2(a[w]), bf2x2(res[w])); // all-reduce output (BF16) + residual
        x[2 * w] = value.x;
        x[2 * w + 1] = value.y;
      }
      float ss = 0.0f;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        ss = fmaf(x[i], x[i], ss);
      ss += __shfl_xor_sync(0xffu, ss, 1);
      ss += __shfl_xor_sync(0xffu, ss, 2);
      ss += __shfl_xor_sync(0xffu, ss, 4);
      s_word[2 * q] = tag | a[0];
      s_word[2 * q + 1] = tag | a[1];
      if (q == 0)
        s_word[kPairs] = tag | __float_as_uint(ss);
    }
    consumer_sync();
    {
      int const r = c.tid / kPairs, p = c.tid % kPairs; // receiver, pair word
      st_ll(at<uint64_t>(c.a.arena[r], kAgVals) + size_t(t) * kLLWords + col0 / 2 + p, s_word[p]);
      if (p == 0)
        st_ll(at<uint64_t>(c.a.arena[r], kAgSs) + size_t(t) * kNormGroups + col0 / kScaleBlock, s_word[kPairs]);
    }
    consumer_sync(); // s_part / s_word of the next owner item
  }
}

// The owner reduction of norm stage `stage` at the tail of the kernel whose GEMM produced its partials (o_proj: stage 2l + 1,
// down: 2l + 2), so the reduce-scatter -> all-gather hop does not wait for the kernel boundary. The owner adds the residual of
// stage - 1 (this kernel's norm stage: one acquire of its counter proves every CTA's residual stores).
__device__ void tp_owner_tail(Ctx &c, int stage) {
  if (c.cta >= kOwnItems)
    return;
  if (c.tid == 0)
    wait_count(norm_dist_detail::count(c.arena, stage - 1), c.epoch * uint32_t(c.grid));
  consumer_sync();
  tp_owner(c, stage);
}

__device__ void norm_dist(Ctx &c, int stage, uint16_t const *weight, bool output, uint16_t *out) {
  using namespace norm_dist_detail;
  // The items sit on the lowest CTAs, kNormItemsPerCta each (every thread busy): a dependent grid's CTAs are dispatched in index
  // order as its predecessor's CTAs exit, and the predecessor's TP16 owner CTAs (tp_owner_tail) exit last, so the high CTAs of this
  // kernel become resident late. They only arrive on the stage counter (prepare_plan: grid * kNormItemsPerCta >= kNormItems).
  int const per = kNormItemsPerCta;
  int const first = c.cta * per;
  int const n = first < kNormItems ? (kNormItems - first < per ? kNormItems - first : per) : 0;
  bool const active = c.tid < 8 * n;
  int const item = first + c.tid / 8, q = c.tid % 8;
  int const t = active ? item / kNormGroups : 0, col = active ? (item % kNormGroups) * kScaleBlock + q * 4 : 0;
  int const row_a = n > 0 ? first / kNormGroups : 0, row_b = n > 0 ? (first + n - 1) / kNormGroups : 0;
  uint16_t *residual = at<uint16_t>(c.arena, kResidual) + size_t(t) * kHidden + col;
  uint2 const wv = active ? __ldg(reinterpret_cast<uint2 const *>(weight + col)) : make_uint2(0, 0);
  uint2 const ev = stage == 0 && active ? __ldg(reinterpret_cast<uint2 const *>(c.a.embed + size_t(c.misc->input_ids[t]) * kHidden + col))
                                        : make_uint2(0, 0);
  // stage 0: the rows' item sums of squares are computed here from the replicated embedding rows (thread i < 224: group i of
  // rows a and b), in the item lanes' exact order, instead of being exchanged between the CTAs through tagged words: no L2 round
  // trip behind the kernel's entry weight burst
  uint4 erow[2][kScaleBlock / 8];
  if (stage == 0 && n > 0 && c.tid < kNormGroups) {
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      int const row = r == 0 ? row_a : row_b;
      uint4 const *src = reinterpret_cast<uint4 const *>(c.a.embed + size_t(c.misc->input_ids[row]) * kHidden + c.tid * kScaleBlock);
#pragma unroll
      for (int k = 0; k < kScaleBlock / 8; ++k)
        erow[r][k] = r == 0 || row_b != row_a ? __ldg(src + k) : make_uint4(0u, 0u, 0u, 0u);
    }
  }
  if (c.issue_gate) { // the gamma (and stage 0's embedding) loads are issued: release the weight stream
    issue_gate_arrive();
    c.issue_gate = false;
  }
  float x[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  if (stage == 0) {
    if (active) {
      float2 const lo = bf2x2(ev.x), hi = bf2x2(ev.y);
      x[0] = lo.x, x[1] = lo.y, x[2] = hi.x, x[3] = hi.y;
    }
  } else {
    // The residual columns of the item were written by its CTA in the previous kernel's norm stage (stage - 1), whose CTAs each
    // arrive on that stage's counter (release) after their stores: one acquire of the full count proves them, without waiting
    // for the previous kernel to complete (griddepcontrol.wait). The previous kernel's tail runs this stage's owner reduction
    // (tp_owner_tail) and pushes the generation-tagged all-gather words polled below. While those are in flight (the CTA may
    // become resident during the previous kernel's tail), one thread gates on the all-gather sum-of-squares word of the CTA's
    // first item with a backoff, so the CTA's threads do not poll the L2 under the owners' reduce-scatter polls.
    if (c.tid == 0 && n > 0) { // a CTA without items reads no residual: it only arrives on the counter
      wait_count(count(c.arena, stage - 1), c.epoch * uint32_t(c.grid));
      {
        uint64_t const *gate = at<uint64_t>(c.arena, kAgSs) + size_t(first / kNormGroups) * kNormGroups + first % kNormGroups;
        uint64_t const want = uint64_t(sum_generation(c, stage) + 1u) << 32;
        unsigned long long start = 0;
        while ((ld_relaxed_sys_u64(gate) & ~uint64_t(0xffffffffu)) != want) {
          if (start == 0)
            start = globaltimer();
          else
            check_deadline(start);
          __nanosleep(64);
        }
      }
    }
    consumer_sync();
    uint2 const rv = active ? __ldcg(reinterpret_cast<uint2 const *>(residual)) : make_uint2(0, 0);
    if (active) {
      // the owner's all-reduce output of the four columns
      uint32_t const flag = sum_generation(c, stage) + 1u;
      uint64_t const *src = at<uint64_t>(c.arena, kAgVals) + size_t(t) * kLLWords + col / 2;
      uint64_t a0, a1;
      ld_ll2(src, a0, a1);
      unsigned long long start = 0;
      while (uint32_t(a0 >> 32) != flag || uint32_t(a1 >> 32) != flag) {
        if (start == 0)
          start = globaltimer();
        else
          check_deadline(start);
        ld_ll2(src, a0, a1);
      }
      float2 const v0 = f2_add(bf2x2(uint32_t(a0)), bf2x2(rv.x)); // all-reduce output (BF16) + residual
      float2 const v1 = f2_add(bf2x2(uint32_t(a1)), bf2x2(rv.y));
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
  // stage > 0: the owners' item sums of squares (all-gather words, every rank)
  uint64_t *ssw = at<uint64_t>(c.arena, kAgSs);
  uint64_t const tag = uint64_t(sum_generation(c, stage) + 1u) << 32;
  // the totals of rows a and b: thread i < 224 holds item word i of each row, warp trees, then the warp sums in warp order
  float part[2] = {0.0f, 0.0f};
  if (stage == 0 && n > 0 && c.tid < kNormGroups) {
    // item (row, group tid): its eight lanes' four-value FMA chains and their xor-1 / 2 / 4 tree, as the item lanes compute it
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
    uint64_t wa = ld_relaxed_sys_u64(ssw + row_a * kNormGroups + c.tid);
    uint64_t wb = row_b != row_a ? ld_relaxed_sys_u64(ssw + row_b * kNormGroups + c.tid) : tag;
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
    float2 const p = f2_mul(f2_mul(make_float2(x[2 * w], x[2 * w + 1]), make_float2(factor, factor)),
                            f2_add(make_float2(1.0f, 1.0f), bf2x2(wb2[w])));
    float2 const r = bf2x2(f2bf2(p.x, p.y));
    y[2 * w] = r.x;
    y[2 * w + 1] = r.y;
    amax = fmaxf(amax, fmaxf(fabsf(r.x), fabsf(r.y)));
  }
  if (output) {
    if (active) {
      uint32_t const p0 = f2bf2(y[0], y[1]), p1 = f2bf2(y[2], y[3]);
      *reinterpret_cast<uint2 *>(out + size_t(t) * kHidden + col) = make_uint2(p0, p1);
      uint32_t *frag = at<uint32_t>(c.arena, kHeadFrag); // the same pairs in the head's B-fragment order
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
  if (c.tid == 0)
    red_add_release_gpu(count(c.arena, stage), 1u); // cumulative release: the barrier orders the CTA's stores before it
}

// The TP-sum / norm stage.
__device__ __forceinline__ void norm_stage(Ctx &c, int stage, uint16_t const *weight, bool output, uint16_t *out) {
  norm_dist(c, stage, weight, output, out);
  if (c.issue_gate) { // forms without an earlier arrival
    issue_gate_arrive();
    c.issue_gate = false;
  }
}

} // namespace
} // namespace dspark_draft
