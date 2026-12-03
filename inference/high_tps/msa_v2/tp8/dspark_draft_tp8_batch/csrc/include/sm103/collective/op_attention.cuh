#pragma once

// OP attention (one layer, this rank's 16 heads of 256): q / k Gemma norm + NeoX RoPE on the first
// 64 dims and the sliding-window attention of every request's 7 block rows over the request's
// context keys, on the tensor core.
//
// Item = (request b, 256-key item i): the context keys [256 i, 256 i + 256) of the window
// (positions start + 256 i ..; the window is [kv_len - min(kv_len, 2048), kv_len), kv_len = P + 7;
// the block's own 7 keys at positions >= P are merged by the combine with FP32 scores). One CTA
// computes an item for all 16 heads x 7 rows (112 rows of Q, padded to 128) in two panels of 128
// keys: S = Q K^T (kind::f16, BF16, M = 128, N = 128 keys, K = 256 dims), the item maximum over the
// valid keys of both panels, P = BF16(exp2(S c - m c)) written over S in tensor memory, O (+)= P V
// (M = 128, N = 256 dims, K = 128 keys, V read N-major), l = the sum of the unrounded exponentials.
// The unnormalized O rows (f32), m and l go to the item's partial in the local scratch; the item's
// done word carries the call generation.
//
// Phase structure (every arithmetic step above is the one-pass-per-item form; only the data
// movement is scheduled):
//   QPREP  every CTA, one warp per row: the normed and rotated Q rows of every request, written
//          once as the request's Q image (the shared-memory image of the items' A operand, pad rows
//          zero), and the normed and rotated k rows of the block tokens (the combine's fresh keys);
//          one grid arrival per CTA.
//   ITEMS  item k on CTA k, k + grid, ..: Q by one bulk copy of the image, K panel 0 into the K
//          regions and K panel 1 into the V regions (once Q and both K panels landed, both QK GEMMs
//          issue together: panel 0's MMAs and commit, then panel 1's), V panel 0 into the K regions
//          once QK 0 read them and V panel 1 into the Q regions once QK 1 read them (both land
//          during the softmax), then the panel-0 PV MMAs once V panel 0 landed and the panel-1 PV
//          MMAs behind them once V panel 1 landed, with the PV commit. While the QK GEMMs run, the
//          CUDA cores compute the block scores (FP32 q . k_j of the 7 block keys) of the item's
//          share of the request's 112 rows. O is drained group-major (a warp's 32 rows of a 4-dim
//          group are one 512-byte store); in a CTA with a next item, that item's QK GEMMs are
//          issued before this item's O drain (S / P and O are other tensor-memory columns).
//   The first item's K panels are issued before QPREP (they do not depend on it) and land during
//   it. Every read of the K / V rows follows the kernel's griddepcontrol.wait (and the proxy
//   fence); in calls of at most one item (part) per CTA the first item's full non-wrapping V panels
//   are prefetched into L2 right after its Q copy is issued (attn_prefetch_v, a cache hint).
//
//   Split items (calls whose items fit the grid four or two times, attention_phase): every item
//   runs on `parts` CTAs, each computing the item's same S, softmax, m and l and its own 256 /
//   parts dims of P V (N = 256 / parts) and of O.
//
// Shared memory (the ring space, idle during the phase): three slices of eight 64-byte-swizzled
// regions of [128 rows][64 B] (region j = dims 32 j .. 32 j + 31): Q / V1, K0 / V0, K1. The same
// region layout is the K-major B operand of QK and the N-major B operand of PV. Tensor memory: S0 /
// P0 [0, 128), S1 / P1 [128, 256), O [256, 512).

#include "collective/op_gemm.cuh" // GemmJob (and common/sync.cuh)

namespace dspark_draft {
namespace {

constexpr int kAttnRows = kRows * kQHeads; // 112 rows: row m = head m / 7, token m % 7
constexpr uint32_t kTmS0 = 0, kTmS1 = 128, kTmO = 256;

__device__ __forceinline__ int req_ctx_keys(SmemMisc const *misc, int b) {
  int const p = misc->pos0[b];
  return p < kWindow - kRows ? p : kWindow - kRows; // min(P, 2041)
}
__device__ __forceinline__ int req_items(SmemMisc const *misc, int b) {
  return (req_ctx_keys(misc, b) + kAttnItemKeys - 1) / kAttnItemKeys;
}
// The first window position of request b.
__device__ __forceinline__ int req_start(SmemMisc const *misc, int b) {
  int const kv_len = misc->pos0[b] + kRows;
  return kv_len - (kv_len < kWindow ? kv_len : kWindow);
}
__device__ __forceinline__ uint32_t *attn_done_word(uint8_t *arena, int layer, int b, int i) {
  return at<uint32_t>(arena, kAttnDone) + (size_t(layer) * kBatchCap + b) * kAttnItemsStride + i;
}
// The done word of dim part `part` of an item (split items, attention_phase): part 0 the item's
// word above, parts 1 .. 3 a region of their own.
__device__ __forceinline__ uint32_t *attn_done_word_part(uint8_t *arena, int part, int layer, int b,
                                                         int i) {
  return part == 0
             ? attn_done_word(arena, layer, b, i)
             : at<uint32_t>(arena, kAttnDoneP) +
                   ((size_t(part - 1) * kLayers + layer) * kBatchCap + b) * kAttnItemsStride + i;
}
__device__ __forceinline__ float *attn_partial(uint8_t *scratch, int b, int i) {
  return reinterpret_cast<float *>(scratch + kScrAttnPartial) +
         (size_t(b) * kAttnItems + i) * kAttnRows * kHeadDim;
}
__device__ __forceinline__ float *attn_stats(uint8_t *scratch, int b, int i) {
  return reinterpret_cast<float *>(scratch + kScrAttnStats) +
         (size_t(b) * kAttnItems + i) * kAttnRows * 2;
}
__device__ __forceinline__ uint16_t const *qkv_row(Ctx &c, int token) {
  return at<uint16_t>(c.scratch, kScrQkvRows) + size_t(token) * kQkvRows;
}

// The operands of a lane's norm + RoPE that do not depend on the row: its eight norm weights and
// (lanes 0-7) the cos | sin values of its dims at `pos` (loaded ahead of the row's statistics).
struct RopeOps {
  uint4 w;
  float4 c0, c1, s0, s1;
};
__device__ __forceinline__ RopeOps rope_ops(uint16_t const *wt, float const *cos_sin, int64_t pos,
                                            int lane) {
  RopeOps o;
  o.w = __ldg(reinterpret_cast<uint4 const *>(wt + 8 * lane));
  o.c0 = o.c1 = o.s0 = o.s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  if (lane < 8) {
    float const *cs = cos_sin + size_t(pos) * kRotaryDim + ((8 * lane) & 31);
    o.c0 = __ldg(reinterpret_cast<float4 const *>(cs));
    o.c1 = __ldg(reinterpret_cast<float4 const *>(cs + 4));
    o.s0 = __ldg(reinterpret_cast<float4 const *>(cs + kRotaryDim / 2));
    o.s1 = __ldg(reinterpret_cast<float4 const *>(cs + kRotaryDim / 2 + 4));
  }
  return o;
}
// One lane's eight dims (8 l .. 8 l + 7) of a 256-dim q / k row: Gemma norm over the row (warp),
// NeoX RoPE on dims < 64 with the cos | sin of its position (the partner dims 8 l + 32 .. sit in
// lane l + 4), BF16 pairs out. `round_norm`: the normed values are rounded to BF16 before the
// rotation (the context K rows: k = BF16(RoPE(BF16(k_norm(k))))).
__device__ __forceinline__ uint4 norm_rope8(uint4 raw, RopeOps const &ops, float eps, int lane,
                                            bool round_norm = false) {
  uint32_t const w[4] = {raw.x, raw.y, raw.z, raw.w};
  float x[8], ss = 0.0f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 const f = bf2x2(w[k]);
    x[2 * k] = f.x;
    x[2 * k + 1] = f.y;
    ss = fmaf(f.x, f.x, fmaf(f.y, f.y, ss));
  }
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, mask);
  float const inv_rms = rsqrtf(ss / float(kHeadDim) + eps);
  uint4 const wv = ops.w;
  uint32_t const ww[4] = {wv.x, wv.y, wv.z, wv.w};
  float n[8];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    float2 const g = bf2x2(ww[k]);
    n[2 * k] = x[2 * k] * inv_rms * (1.0f + g.x);
    n[2 * k + 1] = x[2 * k + 1] * inv_rms * (1.0f + g.y);
    if (round_norm) {
      n[2 * k] = bf16r(n[2 * k]);
      n[2 * k + 1] = bf16r(n[2 * k + 1]);
    }
  }
  // RoPE: lanes 0-7 hold dims 0-63; dim d < 32 pairs with d + 32 (lane ^ 4)
  float p[8];
#pragma unroll
  for (int k = 0; k < 8; ++k)
    p[k] = __shfl_xor_sync(0xffffffffu, n[k], 4);
  if (lane < 8) {
    float const cosa[8] = {ops.c0.x, ops.c0.y, ops.c0.z, ops.c0.w,
                           ops.c1.x, ops.c1.y, ops.c1.z, ops.c1.w};
    float const sina[8] = {ops.s0.x, ops.s0.y, ops.s0.z, ops.s0.w,
                           ops.s1.x, ops.s1.y, ops.s1.z, ops.s1.w};
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      float const cosv = cosa[k], sinv = sina[k];
      n[k] = lane < 4 ? n[k] * cosv - p[k] * sinv : n[k] * cosv + p[k] * sinv;
    }
  }
  return make_uint4(pack_bf16(n[0], n[1]), pack_bf16(n[2], n[3]), pack_bf16(n[4], n[5]),
                    pack_bf16(n[6], n[7]));
}

// A barrier of a row group's two warps only (q and q + 4: the same tensor-memory lanes and the same
// shared-memory rows of the softmax): named barrier 2 + q over their 64 threads (consumer_sync
// holds barrier 1, __syncthreads barrier 0).
__device__ __forceinline__ void attn_row_pair_sync(int q) {
  asm volatile("bar.sync %0, 64;" ::"r"(2 + q) : "memory");
}
// The softmax of an item over its panels (npanels of the item): warp w owns rows 32 (w & 3) + lane
// and keys 64 (w >> 2) .. + 63 of every panel. Every key's score is taken: an item with a partial
// panel first turned its invalid keys' scores into -inf (attn_mask_scores). Pass 1: the row maximum
// through the reduction loads (both 32-key quarters of the warp's half), a row's two halves' maxima
// exchanged through shared memory behind a barrier of the row's two warps (attn_row_pair_sync);
// pass 2: P = BF16 pairs of exp2(S c - m c) over S in tensor memory, stored once both warps of the
// rows loaded the panel's S (the same pair barrier), l = the sum of the unrounded exponentials (the
// warp's half's sum: the first half adds the second's later, attn_add_second_half). Returns (m, l)
// of the lane's row (m in the scaled log2 domain).

__device__ __forceinline__ void attn_softmax(Ctx &c, int npanels, float &m_out, float &l_out) {
  float *s_red = reinterpret_cast<float *>(
      c.smem + kSmemAttnRed); // maxima [2 halves][128 rows]; block 3: second-half sums
  int const q = c.warp & 3, h = c.warp >> 2, row = 32 * q + c.lane;
  uint32_t const lane_base = uint32_t(32 * q) << 16;
  float m = kNegInf;
  tc_fence_after();
#pragma unroll 1
  for (int p = 0; p < npanels; ++p) {
    uint32_t const src = c.misc->tmem + lane_base + (p ? kTmS1 : kTmS0) + uint32_t(64 * h);
    float a[32];
    m = fmaxf(m, tc_ld32_max(src, a));
    m = fmaxf(m, tc_ld32_max(src + 32u, a));
    tc_ld_wait();
  }
  m *= kSoftmaxScaleLog2; // the scores are scaled after the maximum (the scale is positive)
  s_red[h * kTileRows + row] = m;
  attn_row_pair_sync(q); // (the row's other warp wrote the other half's maximum)
  m = fmaxf(s_red[row], s_red[kTileRows + row]);
  float l = 0.0f;
#pragma unroll 1
  for (int p = 0; p < npanels; ++p) {
    uint32_t const src = c.misc->tmem + lane_base + (p ? kTmS1 : kTmS0) + uint32_t(64 * h);
    float a[32], bb[32];
    tc_ld32(src, a);
    tc_ld32(src + 32u, bb);
    tc_ld_wait();
    uint32_t pk[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      float const e0 = exp2f(fmaf(a[2 * i], kSoftmaxScaleLog2, -m));
      float const e1 = exp2f(fmaf(a[2 * i + 1], kSoftmaxScaleLog2, -m));
      float const e2 = exp2f(fmaf(bb[2 * i], kSoftmaxScaleLog2, -m));
      float const e3 = exp2f(fmaf(bb[2 * i + 1], kSoftmaxScaleLog2, -m));
      l += (e0 + e1) + (e2 + e3);
      pk[i] = pack_bf16(e0, e1);
      pk[16 + i] = pack_bf16(e2, e3);
    }
    attn_row_pair_sync(
        q); // both warps' S loads of these rows of the panel precede the P stores over them
    tc_st32(c.misc->tmem + lane_base + (p ? kTmS1 : kTmS0) + uint32_t(32 * h), pk);
  }
  tc_st_wait(); // (the P stores complete; the barrier before the PV issue orders them before its
                // MMAs)
  // the row's second half (warp q + 4) leaves its sum in shared memory; the first half (warp q, the
  // one that stores the row's statistics) adds it after the CTA barrier that precedes the PV issue
  // (attn_add_second_half): l = l_h0 + l_h1
  if (h == 1)
    s_red[3 * kTileRows + row] = l;
  m_out = m;
  l_out = l;
}

// Items with a partial panel: the scores of the invalid keys of the thread's row (its 64-key half
// of each panel) become -inf in tensor memory, so the softmax (attn_softmax) takes every key of
// every item. An invalid key's exponential is then exp2f(-inf) = 0 exactly (the row maximum is
// finite: every row has a valid key in panel 0's first half), so its BF16 pair is 0 and it adds 0
// to l, as a key left out of the row would; the row maximum over the half (the reduction load's
// max) is the maximum of its valid keys (max is exact). A thread loads, selects and stores back
// only its own row's columns of its own half (the lane access rule; the condition is warp-uniform),
// and its stores complete (tcgen05.wait::st) before the softmax loads them.
__device__ __forceinline__ void attn_mask_scores(Ctx &c, int npanels, int nvalid) {
  int const q = c.warp & 3, h = c.warp >> 2;
  uint32_t const lane_base = uint32_t(32 * q) << 16;
  tc_fence_after();
#pragma unroll 1
  for (int p = 0; p < npanels; ++p) {
    int const valid = nvalid - p * kAttnPanelKeys -
                      64 * h; // valid keys of this thread's 64 (warp-uniform; may be <= 0)
    if (valid >= 64)
      continue;
    uint32_t const src = c.misc->tmem + lane_base + (p ? kTmS1 : kTmS0) + uint32_t(64 * h);
    float a[32], bb[32];
    tc_ld32(src, a);
    tc_ld32(src + 32u, bb);
    tc_ld_wait();
    uint32_t wa[32], wb[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      wa[i] = __float_as_uint(i < valid ? a[i] : kNegInf);
      wb[i] = __float_as_uint(32 + i < valid ? bb[i] : kNegInf);
    }
    tc_st32(src, wa);
    tc_st32(src + 32u, wb);
  }
  tc_st_wait();
}

// The row sum's second half (see attn_softmax), for the first-half warps (h = 0) after a CTA
// barrier that follows the softmax.
__device__ __forceinline__ float attn_add_second_half(Ctx &c, float l) {
  float const *s_red = reinterpret_cast<float const *>(c.smem + kSmemAttnRed);
  return l + s_red[3 * kTileRows + 32 * (c.warp & 3) + c.lane];
}

// ---- the phase's data movement and the block scores ----

// The item partial of (request b, item i): f32 [64 groups of 4 dims][112 rows][4].
__device__ __forceinline__ float4 *attn_partial4(uint8_t *scratch, int b, int i) {
  return reinterpret_cast<float4 *>(attn_partial(scratch, b, i));
}
__device__ __forceinline__ uint8_t *attn_qimg(uint8_t *scratch, int b) {
  return scratch + kScrQImg + size_t(b) * kAttnQImgBytes;
}
__device__ __forceinline__ uint16_t *attn_kfresh(uint8_t *scratch, int token) {
  return at<uint16_t>(scratch, kScrKFresh) + size_t(token) * kHeadDim;
}
__device__ __forceinline__ float *attn_scores(uint8_t *scratch, int b) {
  return reinterpret_cast<float *>(scratch + kScrBlockScores) + size_t(b) * kAttnRows * 8;
}
// Byte offset of bf16 pair p (dims 2 p, 2 p + 1) of row m inside a Q image (region p / 16, 16-byte
// chunk (p % 16) / 4).
__device__ __forceinline__ uint32_t qimg_pair_off(int m, int p) {
  return uint32_t(p >> 4) * kAttnRegionBytes + swz64_off(m, (p & 15) >> 2) + uint32_t(p & 3) * 4u;
}

// QPREP: per request 112 q row units, 7 block k row units and one unit of the image's zero pad
// rows; warp w of the grid takes units w, w + 8 grid, .., one at a time, each awaited and normed on
// its own; the next unit's tagged words and its norm weights and cos | sin are loaded before this
// unit's are polled, so a warp's later units (calls of more than nine requests) do not each start
// with a round trip, and no unit waits for another's words.
constexpr int kQprepUnits = kAttnRows + kRows + 1;
__device__ void attn_qprep(Ctx &c, int layer) {
  LayerArgs const &la = c.a.layer[layer];
  int const total = c.misc->requests * kQprepUnits;
  int const nwarps = c.grid * kConsumerWarps;
  uint64_t const tag = qk_tag(c, layer);
  // unit u's q / k row: the lane's four tagged pair words (dims 8 l .. 8 l + 7) and its norm
  // weights and cos | sin (the pad unit and units beyond the call's: no words, every word set to
  // the tag)
  auto issue = [&](int u, uint64_t const *&src, uint64_t (&w)[4], RopeOps &ops) {
    src = nullptr;
    if (u < total) {
      int const b = u / kQprepUnits, x = u % kQprepUnits;
      if (x < kAttnRows) {
        src = qk_word(c.scratch, kRows * b + x % kRows, (x / kRows) * (kHeadDim / 2) + 4 * c.lane);
        ops = rope_ops(la.q_norm, c.a.cos_sin, int64_t(c.misc->pos0[b]) + x % kRows, c.lane);
      } else if (x < kAttnRows + kRows) {
        src = qk_word(c.scratch, kRows * b + (x - kAttnRows), kQSize / 2 + 4 * c.lane);
        ops = rope_ops(la.k_norm, c.a.cos_sin, int64_t(c.misc->pos0[b]) + (x - kAttnRows), c.lane);
      }
    }
    w[0] = w[1] = w[2] = w[3] = tag;
    if (src != nullptr) {
      ld_relaxed_gpu_v2_u64(src, w[0], w[1]);
      ld_relaxed_gpu_v2_u64(src + 2, w[2], w[3]);
    }
  };
  int u = c.cta * kConsumerWarps + c.warp;
  uint64_t const *src;
  uint64_t w[4];
  RopeOps ops;
  issue(u, src, w, ops);
  for (; u < total; u += nwarps) {
    uint64_t const *srcn;
    uint64_t wn[4];
    RopeOps opsn;
    issue(u + nwarps, srcn, wn,
          opsn); // (the next unit's loads in flight while this one is polled and normed)
    {
      // this unit's words, polled until each carries this layer's tag (every round re-loads the
      // lane's missing word pairs)
      constexpr uint64_t kHi = 0xffffffff00000000ull;
      bool ready = true;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        ready = ready && (w[i] & kHi) == tag;
      if (!ready) {
        unsigned long long const start = globaltimer();
        do {
          check_deadline(start);
          bool miss[2];
#pragma unroll
          for (int h = 0; h < 2; ++h)
            miss[h] = (w[2 * h] & kHi) != tag || (w[2 * h + 1] & kHi) != tag;
#pragma unroll
          for (int h = 0; h < 2; ++h)
            if (miss[h])
              ld_relaxed_gpu_v2_u64(src + 2 * h, w[2 * h], w[2 * h + 1]);
          ready = true;
#pragma unroll
          for (int i = 0; i < 4; ++i)
            ready = ready && (w[i] & kHi) == tag;
        } while (!ready);
      }
    }
    uint4 const raw = make_uint4(uint32_t(w[0]), uint32_t(w[1]), uint32_t(w[2]), uint32_t(w[3]));
    { // (warp-uniform: u < total)
      int const b = u / kQprepUnits, x = u % kQprepUnits;
      if (x < kAttnRows) {
        uint4 const v = norm_rope8(raw, ops, c.a.eps, c.lane);
        *reinterpret_cast<uint4 *>(attn_qimg(c.scratch, b) +
                                   uint32_t(c.lane >> 2) * kAttnRegionBytes +
                                   swz64_off(x, c.lane & 3)) = v;
      } else if (x < kAttnRows + kRows) {
        int const j = x - kAttnRows;
        uint4 const v = norm_rope8(raw, ops, c.a.eps, c.lane);
        reinterpret_cast<uint4 *>(attn_kfresh(c.scratch, kRows * b + j))[c.lane] = v;
      } else {
        for (int k = c.lane; k < (kTileRows - kAttnRows) * kAttnRegions * 4; k += 32) {
          int const row = kAttnRows + k / (kAttnRegions * 4), j = (k / 4) % kAttnRegions,
                    c16 = k % 4;
          *reinterpret_cast<uint4 *>(attn_qimg(c.scratch, b) + uint32_t(j) * kAttnRegionBytes +
                                     swz64_off(row, c16)) = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
    src = srcn;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      w[i] = wn[i];
    ops = opsn;
  }
}

// The block scores of rows [r0, r1) of request b (warp w: rows r0 + w, r0 + w + 8, ..): s_j = FP32
// q . k_j in the warp's lane order (lane l adds pairs l, l + 32, l + 64, l + 96 of the row, then
// the xor tree), times the softmax scale (log2 units). `Pairs` reads (pair index p of q row m) and
// (pair p of block key j).
template <class QPair, class KPair>
__device__ __forceinline__ void attn_block_scores(Ctx &c, int b, int r0, int r1, int warp,
                                                  int warps, QPair qpair, KPair kpair) {
  float *dst = attn_scores(c.scratch, b);
  for (int m = r0 + warp; m < r1; m += warps) {
    uint32_t qw[kHeadDim / 64];
#pragma unroll
    for (int k = 0; k < kHeadDim / 64; ++k)
      qw[k] = qpair(m, 32 * k + c.lane);
    // the seven keys' FMA chains, then their xor trees step by step (each key's chain and tree
    // order unchanged; the seven trees' shuffles interleave)
    float acc[kRows];
#pragma unroll
    for (int j = 0; j < kRows; ++j) {
      float a = 0.0f;
#pragma unroll
      for (int k = 0; k < kHeadDim / 64; ++k) {
        float2 const qf = bf2x2(qw[k]), kf = bf2x2(kpair(j, 32 * k + c.lane));
        a = fmaf(qf.x, kf.x, a);
        a = fmaf(qf.y, kf.y, a);
      }
      acc[j] = a;
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
#pragma unroll
      for (int j = 0; j < kRows; ++j)
        acc[j] += __shfl_xor_sync(0xffffffffu, acc[j], mask);
    if (c.lane == 0) {
#pragma unroll
      for (int j = 0; j < kRows; ++j)
        dst[m * 8 + j] = __fmul_rn(acc[j], kSoftmaxScaleLog2);
    }
  }
}

// A panel of `valid` keys (positions pos0 + r) of the layer's K or V ring of request rid into the
// panel regions at panel_s, as one cp.async group of this thread (rows beyond `valid` are zero).
// The context rows are read once per layer: the copies carry the evict-first L2 policy.
__device__ __forceinline__ void attn_gather_panel_async(Ctx &c, uint16_t const *cache, int rid,
                                                        int pos0, int valid, uint32_t panel_s) {
  uint64_t const policy = evict_first_policy();
  for (int i = c.tid; i < kAttnPanelKeys * kAttnRegions * 4; i += kConsumerThreads) {
    int const r = i >> 5, c16 = i & 31; // key row, 16-byte chunk of its 512-byte row
    bool const live = r < valid;
    uint16_t const *src = cache + ctx_row(rid, int64_t(pos0) + (live ? r : 0)) * kHeadDim + c16 * 8;
    cp_async_16_zfill_policy(panel_s + uint32_t(c16 >> 2) * kAttnRegionBytes +
                                 swz64_off(r, c16 & 3),
                             src, live ? 16u : 0u, policy);
  }
  cp_async_commit();
}
// Thread 0: S_panel = Q K^T with K at k_s (16 K steps of 16 dims), committed to bar.
__device__ __forceinline__ void attn_issue_qk_at(Ctx &c, int panel, uint32_t k_s, uint32_t bar) {
  uint32_t const q_s = smem_u32(c.smem + kSmemAttnQ);
  uint32_t const d = c.misc->tmem + (panel ? kTmS1 : kTmS0);
  tc_fence_after();
#pragma unroll 1
  for (int ks = 0; ks < kHeadDim / 16; ++ks) {
    uint32_t const off = uint32_t(ks >> 1) * kAttnRegionBytes + uint32_t(ks & 1) * 32u;
    tc_mma_bf16(d, desc_k64(q_s + off), desc_k64(k_s + off),
                idesc_bf16(kAttnPanelKeys, kTileRows, false), ks > 0);
  }
  tc_commit(bar);
}
// Thread 0: S0 = Q K0^T and S1 = Q K1^T (K panel 0 at k0_s, panel 1 at k1_s): panel 0's 16 MMAs,
// its commit to bar0 (K panel 0 read: V panel 0 may go into its regions while panel 1's MMAs run),
// then panel 1's 16 MMAs and their commit to bar1 (each accumulator's MMAs are attn_issue_qk_at's,
// in the same K order).
__device__ __forceinline__ void attn_issue_qk2_at(Ctx &c, uint32_t k0_s, uint32_t k1_s,
                                                  uint32_t bar0, uint32_t bar1) {
  uint32_t const q_s = smem_u32(c.smem + kSmemAttnQ);
  uint32_t const d0 = c.misc->tmem + kTmS0, d1 = c.misc->tmem + kTmS1;
  uint32_t const id = idesc_bf16(kAttnPanelKeys, kTileRows, false);
  tc_fence_after();
#pragma unroll 1
  for (int ks = 0; ks < kHeadDim / 16; ++ks) {
    uint32_t const off = uint32_t(ks >> 1) * kAttnRegionBytes + uint32_t(ks & 1) * 32u;
    tc_mma_bf16(d0, desc_k64(q_s + off), desc_k64(k0_s + off), id, ks > 0);
  }
  tc_commit(bar0);
#pragma unroll 1
  for (int ks = 0; ks < kHeadDim / 16; ++ks) {
    uint32_t const off = uint32_t(ks >> 1) * kAttnRegionBytes + uint32_t(ks & 1) * 32u;
    tc_mma_bf16(d1, desc_k64(q_s + off), desc_k64(k1_s + off), id, ks > 0);
  }
  tc_commit(bar1);
}
// Thread 0: O (+)= P_panel V with V at v_s (8 K steps of 16 keys; A = P in tensor memory, B = the V
// regions read N-major). A split item's part (part >= 0 of `parts`): its dims' V regions only, N =
// 256 / parts into O columns 0 .. (every O element is the same chain of K steps over the same P and
// V values as in the N = 256 MMA: an element's column depends only on its own V column).
__device__ __forceinline__ void attn_issue_pv_at(Ctx &c, int panel, bool acc, uint32_t v_s,
                                                 int part = -1, int parts = 1) {
  uint32_t const a = c.misc->tmem + (panel ? kTmS1 : kTmS0);
  uint32_t const vb =
      part < 0 ? v_s : v_s + uint32_t(kAttnRegions * part / parts) * kAttnRegionBytes;
  int const n = part < 0 ? kHeadDim : kHeadDim / parts;
#pragma unroll 1
  for (int ks = 0; ks < kAttnPanelKeys / 16; ++ks)
    tc_mma_bf16_ta(c.misc->tmem + kTmO, a + uint32_t(8 * ks),
                   desc_mn64(vb + uint32_t(ks) * 16u * 64u, kAttnRegionBytes),
                   idesc_bf16(n, kTileRows, true), acc || ks > 0);
}

// A full panel (128 valid keys) whose rows do not wrap the request's ring is one run of 128
// consecutive cache rows: thread 0 copies it by tensor map, the eight 64-byte column boxes (dims 32
// j .. 32 j + 31) into regions j with the 64-byte swizzle -- the same region images the cp.async
// gather writes -- completing on the panel's barrier (`bar`), and every thread commits an empty
// cp.async group (the group order of the panels stays the same). Any other panel (rows beyond
// `valid` are zero, or the rows wrap the ring) is the cp.async gather. The copies carry the
// evict-first L2 policy (read once per layer).
__device__ __forceinline__ bool attn_panel_tma(int pos0, int valid) {
  return valid == kAttnPanelKeys && (pos0 & (kCtxRing - 1)) + kAttnPanelKeys <= kCtxRing;
}
__device__ __forceinline__ void attn_gather_panel(Ctx &c, CUtensorMap const *map,
                                                  uint16_t const *cache, int rid, int pos0,
                                                  int valid, uint32_t panel_s, uint32_t bar) {
  if (attn_panel_tma(pos0, valid)) {
    if (c.warp == 0 &&
        elect_one_sync()) { // (CTA-uniform branch: warp 0 converged, lane 0 issues the copies)
      uint64_t const policy = evict_first_policy();
      fence_proxy_async_smem(); // this CTA's earlier generic accesses of the regions (ordered by
                                // the CTA barrier before), then the copies
      mbar_expect_tx(bar, uint32_t(kAttnPanelKeys) * kHeadDim * 2u);
      int const row = int(ctx_row(rid, int64_t(pos0)));
      for (int j = 0; j < kAttnRegions; ++j)
        tma_load_2d(panel_s + uint32_t(j) * kAttnRegionBytes, map, j * kSw64, row, bar, policy);
    }
    cp_async_commit();
  } else {
    attn_gather_panel_async(c, cache, rid, pos0, valid, panel_s);
  }
}
// A V panel of dim part `part` of `parts` (dims 256 part / parts .. : regions 8 part / parts .. 8
// (part + 1) / parts - 1): a full non-wrapping panel copies only those column boxes; any other
// panel is the whole cp.async gather (the other parts' regions are not read).
__device__ __forceinline__ void attn_gather_panel_part(Ctx &c, CUtensorMap const *map,
                                                       uint16_t const *cache, int rid, int pos0,
                                                       int valid, uint32_t panel_s, uint32_t bar,
                                                       int part, int parts) {
  if (attn_panel_tma(pos0, valid)) {
    if (c.warp == 0 &&
        elect_one_sync()) { // (CTA-uniform branch: warp 0 converged, lane 0 issues the copies)
      uint64_t const policy = evict_first_policy();
      fence_proxy_async_smem(); // this CTA's earlier generic accesses of the regions (ordered by
                                // the CTA barrier before), then the copies
      int const r0 = kAttnRegions * part / parts, r1 = kAttnRegions * (part + 1) / parts;
      mbar_expect_tx(bar, uint32_t(kAttnPanelKeys) * uint32_t(r1 - r0) * kSw64);
      int const row = int(ctx_row(rid, int64_t(pos0)));
      for (int j = r0; j < r1; ++j)
        tma_load_2d(panel_s + uint32_t(j) * kAttnRegionBytes, map, j * kSw64, row, bar, policy);
    }
    cp_async_commit();
  } else {
    attn_gather_panel_async(c, cache, rid, pos0, valid, panel_s);
  }
}
// The parities of the phase's barriers' next phases (identical in every consumer thread), one bit
// each: the Q image copy (actbar), the QK 0 / QK 1 commits (abar[0], abar[1]), the PV commit
// (abar[2]), the panel barriers kvbar[0 .. 3] (K panel 0, K panel 1, V panel 0, V panel 1) and the
// panel-0 PV commit (abar[3]). ph_take returns a barrier's parity to wait for and advances it (one
// wait per phase).
struct AttnPhases {
  uint32_t bits;
};
constexpr uint32_t kPhQ = 0, kPhQk0 = 1, kPhQk1 = 2, kPhPv = 3, kPhKv = 4, kPhPv0 = 8;
__device__ __forceinline__ uint32_t ph_take(AttnPhases &ph, uint32_t k) {
  uint32_t const parity = (ph.bits >> k) & 1u;
  ph.bits ^= 1u << k;
  return parity;
}
// The panel's tensor-map copies landed (a panel copied by tensor map; the cp.async gathers are
// waited for by group). One phase of the panel's barrier per copy: the copy of a panel slot is
// issued only after the wait for its previous copy.
__device__ __forceinline__ void attn_wait_panel(Ctx &c, int pos0, int valid, int k,
                                                AttnPhases &ph) {
  if (attn_panel_tma(pos0, valid))
    mbar_wait(smem_u32(&c.misc->kvbar[k]), ph_take(ph, kPhKv + uint32_t(k)));
}

// An item's geometry.
struct ItemGeo {
  int b, i, rid, nitems, nvalid, npanels, valid0, pos0;
};
__device__ __forceinline__ ItemGeo attn_item_geo(Ctx &c, int const *s_pref, int B, int k) {
  int b = 0, hi = B - 1; // the request of item k: the last b with s_pref[b] <= k (bisection; s_pref
                         // is non-decreasing)
  while (b < hi) {
    int const mid = (b + hi + 1) >> 1;
    if (s_pref[mid] <= k)
      b = mid;
    else
      hi = mid - 1;
  }
  ItemGeo g;
  g.b = b;
  g.i = k - s_pref[b];
  g.rid = c.misc->rid[b];
  g.nitems = req_items(c.misc, b);
  int const ctx = req_ctx_keys(c.misc, b);
  g.nvalid = ctx - g.i * kAttnItemKeys < kAttnItemKeys ? ctx - g.i * kAttnItemKeys : kAttnItemKeys;
  g.npanels = g.nvalid > kAttnPanelKeys ? 2 : 1;
  g.valid0 = g.nvalid < kAttnPanelKeys ? g.nvalid : kAttnPanelKeys;
  g.pos0 = req_start(c.misc, b) + g.i * kAttnItemKeys;
  return g;
}
// The item's full non-wrapping V panels (whole rows: every part's dims) into L2 (a cache hint; one
// elected lane of warp 0).
__device__ __forceinline__ void attn_prefetch_v(Ctx &c, uint16_t const *v_cache, ItemGeo const &g) {
  if (c.warp == 0 && elect_one_sync()) {
    for (int p = 0; p < g.npanels; ++p) {
      int const pos = g.pos0 + p * kAttnPanelKeys,
                valid = p == 0 ? g.valid0 : g.nvalid - kAttnPanelKeys;
      if (attn_panel_tma(pos, valid))
        prefetch_l2_range(v_cache + ctx_row(g.rid, int64_t(pos)) * kHeadDim,
                          uint32_t(kAttnPanelKeys) * kHeadDim * 2u);
    }
  }
}
// Lane 0 of warp 0 (elected; every caller reaches this with the whole CTA): the request's Q image
// into the Q regions (one bulk copy; this CTA's earlier generic accesses of them precede it).
__device__ __forceinline__ void attn_issue_q(Ctx &c, ItemGeo const &g) {
  if (c.warp == 0 && elect_one_sync()) {
    uint32_t const bar_q = smem_u32(&c.misc->actbar);
    fence_proxy_async_smem();
    mbar_expect_tx(bar_q, uint32_t(kAttnQImgBytes));
    bulk_copy(smem_u32(c.smem + kSmemAttnQ), attn_qimg(c.scratch, g.b), uint32_t(kAttnQImgBytes),
              bar_q);
  }
}

// An item's start: its request's 7 block k rows (the block scores) into shared memory, the waits
// for its Q image and K panels (in flight since the CTA's item before, or the phase's start), then
// one CTA barrier and the QK GEMMs (panel 0's, then panel 1's, committed to abar[0] / abar[1]). K
// panel 0 is at x_s, K panel 1 at y_s.
__device__ __forceinline__ void attn_item_qk(Ctx &c, ItemGeo const &g, uint32_t x_s, uint32_t y_s,
                                             AttnPhases &ph, int part) {
  uint32_t const bar_q = smem_u32(&c.misc->actbar), bar_qk0 = smem_u32(&c.misc->abar[0]),
                 bar_qk1 = smem_u32(&c.misc->abar[1]);
  if (part <= 0 &&
      c.tid < kRows * kHeadDim * 2 / 16) { // (a split item: part 0 alone computes the block scores)
    int const j = c.tid / (kHeadDim * 2 / 16), q = c.tid % (kHeadDim * 2 / 16);
    reinterpret_cast<uint4 *>(c.smem + kSmemAttnKf)[c.tid] =
        ld_global_u128_cg(attn_kfresh(c.scratch, kRows * g.b + j) + 8 * q);
  }
  cp_async_wait_pending(g.npanels == 2 ? 1 : 0); // K panel 0 landed
  attn_wait_panel(c, g.pos0, g.valid0, 0, ph);
  fence_proxy_async_smem();
  mbar_wait(bar_q, ph_take(ph, kPhQ));
  if (g.npanels == 2) { // K panel 1 landed too: both QK GEMMs issue together (panel 0's MMAs first)
    cp_async_wait_pending(0);
    attn_wait_panel(c, g.pos0 + kAttnPanelKeys, g.nvalid - kAttnPanelKeys, 1, ph);
    fence_proxy_async_smem();
  }
  tc_fence_before();
  consumer_sync();
  if (c.warp == 0 && elect_one_sync()) { // (warp 0 converged behind the barrier: lane 0 issues)
    if (g.npanels == 2)
      attn_issue_qk2_at(c, x_s, y_s, bar_qk0, bar_qk1);
    else
      attn_issue_qk_at(c, 0, x_s, bar_qk0);
  }
}

// One item. The CTA's consecutive items alternate the K regions and the V regions as their panel-0
// / panel-1 slices: X (K panel 0, then V panel 0) and Y (K panel 1); V panel 1 goes into the Q
// regions. On entry the item's Q copy and its K panel copies (one cp.async group each, panel 0
// first) are in flight -- or, `qk_issued` (every item after the CTA's first), the item before
// already ran this item's start (attn_item_qk: its block k rows, its Q / K waits and its QK GEMMs).
// With a next item (gn, `more`), its K panel 0 goes into Y once this item's QK 1 read Y (its copies
// land during this item's softmax / PV), its K panel 1 (into X) once this item's panel-0 PV MMAs
// read X (a commit of their own when both items have two panels: during the panel-1 PV MMAs;
// otherwise once the whole PV read X), and its Q once the PV read the Q regions; then this item
// runs the next item's start (attn_item_qk) before its own O drain. `part` (split items,
// attention_phase): -1 the whole item; 0 .. parts - 1 the item's dims 256 part / parts .. only --
// every part computes the same S, softmax, m and l from the same Q and K; part 0 alone stores the
// statistics and the block scores, and each part stores its dims of O and its own done word.
// (`kSplit` only names the two call sites, the split-item path and the item loop of
// attention_phase; both run the same code.)
template <bool kSplit>
__device__ void attn_item(Ctx &c, WeightMaps const &maps, int layer, ItemGeo const &g,
                          ItemGeo const &gn, bool more, uint32_t x_s, uint32_t y_s, AttnPhases &ph,
                          int part = -1, int parts = 1, bool qk_issued = false) {
  LayerArgs const &la = c.a.layer[layer];
  CUtensorMap const *kmap = &maps.kv[2 * layer], *vmap = &maps.kv[2 * layer + 1];
  uint32_t const kv0 = smem_u32(&c.misc->kvbar[0]), kv1 = smem_u32(&c.misc->kvbar[1]),
                 kv2 = smem_u32(&c.misc->kvbar[2]), kv3 = smem_u32(&c.misc->kvbar[3]);
  uint32_t const q_s = smem_u32(c.smem + kSmemAttnQ);
  uint32_t const bar_qk0 = smem_u32(&c.misc->abar[0]), bar_qk1 = smem_u32(&c.misc->abar[1]),
                 bar_pv = smem_u32(&c.misc->abar[2]), bar_pv0 = smem_u32(&c.misc->abar[3]);
  if (!qk_issued) // (otherwise the CTA's item before issued this item's QK GEMMs ahead of its O
                  // drain)
    attn_item_qk(c, g, x_s, y_s, ph, part);
  // the block scores of this item's share of the request's rows, on the CUDA cores while the QK
  // GEMMs run
  if (part <= 0) {
    uint32_t const *s_k = reinterpret_cast<uint32_t const *>(c.smem + kSmemAttnKf);
    attn_block_scores(
        c, g.b, g.i * kAttnRows / g.nitems, (g.i + 1) * kAttnRows / g.nitems, c.warp,
        kConsumerWarps, [&](int m, int p) { return lds_u32(q_s + qimg_pair_off(m, p)); },
        [&](int j, int p) { return s_k[j * (kHeadDim / 2) + p]; });
  }
  consumer_sync(); // every warp's Q reads precede the V panel 1 copies over the Q regions
  // V panel 0 -> X once QK 0 read it, V panel 1 -> Q regions once QK 1 read them; the next item's K
  // panel 0 -> Y
  mbar_wait(bar_qk0, ph_take(ph, kPhQk0));
  if (part < 0)
    attn_gather_panel(c, vmap, la.v_cache, g.rid, g.pos0, g.valid0, x_s, kv2);
  else
    attn_gather_panel_part(c, vmap, la.v_cache, g.rid, g.pos0, g.valid0, x_s, kv2, part, parts);
  if (g.npanels == 2) {
    mbar_wait(bar_qk1, ph_take(ph, kPhQk1));
    if (part < 0)
      attn_gather_panel(c, vmap, la.v_cache, g.rid, g.pos0 + kAttnPanelKeys,
                        g.nvalid - kAttnPanelKeys, q_s, kv3);
    else
      attn_gather_panel_part(c, vmap, la.v_cache, g.rid, g.pos0 + kAttnPanelKeys,
                             g.nvalid - kAttnPanelKeys, q_s, kv3, part, parts);
  }
  if (more)
    attn_gather_panel(c, kmap, la.k_cache, gn.rid, gn.pos0, gn.valid0, y_s, kv0);
  float m, l;
  if (g.nvalid < 2 * kAttnPanelKeys) // (an item with a partial panel: its invalid keys' scores
                                     // become -inf first)
    attn_mask_scores(c, g.npanels, g.nvalid);
  attn_softmax(c, g.npanels, m, l);
  // the panel-0 PV MMAs once V panel 0 landed (V panel 1 and the next item's K panel 0 may not:
  // cp.async groups V0, V1, the next K0), the panel-1 PV MMAs once V panel 1 landed too (issued
  // behind them: the same MMAs in the same order)
  cp_async_wait_pending((g.npanels == 2 ? 1 : 0) + (more ? 1 : 0)); // V panel 0 landed
  attn_wait_panel(c, g.pos0, g.valid0, 2, ph);
  fence_proxy_async_smem();
  tc_fence_before();
  consumer_sync();
  if ((c.warp >> 2) == 0) // (the first-half warps: the row's full sum, behind the barrier above)
    l = attn_add_second_half(c, l);
  // (item-uniform) with a next item of two panels, this item's panel-0 PV MMAs (the last readers of
  // X) commit on their own barrier, and the next item's K panel 1 goes into X while the panel-1 PV
  // MMAs still run
  bool const early_k1 = more && g.npanels == 2 && gn.npanels == 2;
  if (c.warp == 0 && elect_one_sync()) {
    tc_fence_after();
    attn_issue_pv_at(c, 0, false, x_s, part, parts);
    if (early_k1)
      tc_commit(bar_pv0);
    if (g.npanels == 1)
      tc_commit(bar_pv);
  }
  if (g.npanels == 2) {
    cp_async_wait_pending(more ? 1 : 0); // V panel 1 landed
    attn_wait_panel(c, g.pos0 + kAttnPanelKeys, g.nvalid - kAttnPanelKeys, 3, ph);
    fence_proxy_async_smem();
    tc_fence_before();
    consumer_sync();
    if (c.warp == 0 && elect_one_sync()) {
      tc_fence_after();
      attn_issue_pv_at(c, 1, true, q_s, part, parts);
      tc_commit(bar_pv);
    }
  }
  if (early_k1) { // X (V panel 0) read by the panel-0 PV MMAs: the next item's K panel 1 into it
    mbar_wait(bar_pv0, ph_take(ph, kPhPv0));
    attn_gather_panel(c, kmap, la.k_cache, gn.rid, gn.pos0 + kAttnPanelKeys,
                      gn.nvalid - kAttnPanelKeys, x_s, kv1);
  }
  mbar_wait(bar_pv, ph_take(ph, kPhPv));
  if (more) { // the next item's Q (and its K panel 1 into X, unless issued above)
    attn_issue_q(c, gn);
    if (gn.npanels == 2 && !early_k1)
      attn_gather_panel(c, kmap, la.k_cache, gn.rid, gn.pos0 + kAttnPanelKeys,
                        gn.nvalid - kAttnPanelKeys, x_s, kv1);
    // the next item's start (its block k rows, its Q / K waits, the barrier and its QK GEMMs: K
    // panel 0 in Y, K panel 1 in X) ahead of this item's O drain, so the tensor core computes the
    // next S while the consumers drain this item's O; S and P (columns 0 .. 255) are free (this
    // item's PV MMAs completed), O (256 .. 511) is only read by the drain below
    attn_item_qk(c, gn, y_s, x_s, ph, -1);
  }
  // O rows, group-major: warp w reads rows 32 (w & 3) + lane, dims 128 (w >> 2) .. + 127 (every
  // lane runs the warp-aligned tensor-memory loads; the pad rows >= 112 store nothing); a split
  // item's part p: its dims 256 p / parts .., warp w the half w >> 2 of them (O columns from 128 (w
  // >> 2) / parts), its statistics by part 0
  if (part >= 0) {
    int const q = c.warp & 3, h = c.warp >> 2, row = 32 * q + c.lane;
    int const cols = kHeadDim / 2 / parts; // this warp's O columns (64 or 32)
    bool const live = row < kAttnRows;
    uint32_t const src = c.misc->tmem + (uint32_t(32 * q) << 16) + kTmO + uint32_t(cols * h);
    tc_fence_after();
    float v[2][32]; // (up to) two 32-column loads in flight together
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (32 * k < cols)
        tc_ld32(src + uint32_t(32 * k), v[k]);
    tc_ld_wait();
    if (live) {
      float4 *dst = attn_partial4(c.scratch, g.b, g.i) + row;
      int const g0 = (kHeadDim / 4) * part / parts +
                     (cols / 4) * h; // the first 4-dim group of the warp's columns
#pragma unroll
      for (int k = 0; k < 2; ++k)
        if (32 * k < cols) {
#pragma unroll
          for (int j = 0; j < 8; ++j)
            dst[size_t(g0 + 8 * k + j) * kAttnRows] =
                make_float4(v[k][4 * j], v[k][4 * j + 1], v[k][4 * j + 2], v[k][4 * j + 3]);
        }
      if (part == 0 && h == 0)
        *reinterpret_cast<float2 *>(attn_stats(c.scratch, g.b, g.i) + 2 * row) = make_float2(m, l);
    }
  } else {
    int const q = c.warp & 3, h = c.warp >> 2, row = 32 * q + c.lane;
    bool const live = row < kAttnRows;
    uint32_t const src = c.misc->tmem + (uint32_t(32 * q) << 16) + kTmO + uint32_t(128 * h);
    tc_fence_after();
    float v[4][32]; // the four 32-column loads in flight together
#pragma unroll
    for (int k = 0; k < 4; ++k)
      tc_ld32(src + uint32_t(32 * k), v[k]);
    tc_ld_wait();
    if (live) {
      float4 *dst = attn_partial4(c.scratch, g.b, g.i) + row;
#pragma unroll
      for (int k = 0; k < 4; ++k)
#pragma unroll
        for (int j = 0; j < 8; ++j)
          dst[size_t(32 * h + 8 * k + j) * kAttnRows] =
              make_float4(v[k][4 * j], v[k][4 * j + 1], v[k][4 * j + 2], v[k][4 * j + 3]);
      if (h == 0)
        *reinterpret_cast<float2 *>(attn_stats(c.scratch, g.b, g.i) + 2 * row) = make_float2(m, l);
    }
  }
  tc_fence_before();
  consumer_sync(); // every thread's partial / statistics / score stores precede the done word
                   // (cumulative release below)
  if (c.tid ==
      kConsumerThreads -
          1) // (the last consumer thread: a pad row, no partial or statistics store of its own)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(
                     attn_done_word_part(c.arena, part < 0 ? 0 : part, layer, g.b, g.i)),
                 "r"(c.epoch)
                 : "memory");
}

// Layer 0's QPREP in the step's commit kernel (commit_runs_qkv0: the commit ran layer 0's qkv pass
// too), after its k / v passes: every CTA runs its QPREP units (their q / k rows: the qkv reducers'
// tagged words, polled directly), then after the proxy fence and a CTA barrier the last consumer
// thread arrives on the layer's QPREP counter (one arrival per CTA per call, keeping the counter's
// per-call count). No reader acquires the qkv rows through that counter: the layer-0 kernel that
// follows skips its QPREP waits and starts with its items, its griddepcontrol.wait ordering every
// write of this kernel (the Q images, block k rows and their proxy fence, and the qkv reducers' v
// rows its combine reads) before its reads, so no CTA waits here for the qkv pass's counter.
__device__ void commit_qprep0(Ctx &c) {
  attn_qprep(c, 0);                // (its q / k rows: the tagged words, polled)
  fence_proxy_async_global_only(); // the Q images, then the release: the items' bulk copies read
                                   // them
  consumer_sync();
  if (c.tid == kConsumerThreads - 1)
    red_add_release_gpu(counter(c.arena, kCntQprep + 0), 1u); // every CTA arrives
}

// The attention phase of a layer: QPREP on every CTA, then the items of every request, item k on
// CTA k, k + grid, .. The first item's K panels (context rows, independent of QPREP) are copied
// before QPREP, so they land during it. `qkv_done`: the step's commit kernel (the kernel before)
// produced the qkv rows: no wait for their counter. `ph`: the phase parities of the item barriers
// (Q image, QK / PV commits, K / V panels). Split items: while the call's items fit the grid
// `parts` times (4 x items <= CTAs: 4 parts, else 2 x items <= CTAs: 2 parts), every item runs on
// `parts` CTAs, CTA parts k + p taking dims 256 p / parts .. of item k (the same Q, K panels, S,
// softmax, m and l on every part: the arithmetic of every value is the item's; part 0 alone stores
// m / l and the block scores, each part its own dims' O groups and its own done word); otherwise
// item k on CTA k, k + grid, .. Returns the call's part count (the combine waits for every part's
// done word; the count follows from the request table alone, the same on every CTA).
__device__ int attention_phase(Ctx &c, WeightMaps const &maps, int layer, uint32_t qkv_target,
                               GemmJob const &o, AttnPhases &ph, bool qkv_done = false) {
  int const B = c.misc->requests;
  // the items' prefix sums over the requests (B <= 64)
  int *s_pref = reinterpret_cast<int *>(c.smem + kSmemAttnPref); // [65]
  static_assert(kBatchCap <= 64, "two requests per lane");
  if (c.warp == 0) { // an inclusive warp scan of the item counts of requests lane and lane + 32
                     // (exclusive prefix sums out)
    int const n0 = c.lane < B ? req_items(c.misc, c.lane) : 0,
              n1 = c.lane + 32 < B ? req_items(c.misc, c.lane + 32) : 0;
    int x0 = n0, x1 = n1;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      int const y0 = __shfl_up_sync(0xffffffffu, x0, o), y1 = __shfl_up_sync(0xffffffffu, x1, o);
      if (c.lane >= o) {
        x0 += y0;
        x1 += y1;
      }
    }
    int const t0 = __shfl_sync(0xffffffffu, x0, 31), t1 = __shfl_sync(0xffffffffu, x1, 31);
    if (c.lane < B)
      s_pref[c.lane] = x0 - n0;
    if (c.lane + 32 < B)
      s_pref[c.lane + 32] = t0 + x1 - n1;
    if (c.lane == 0)
      s_pref[B] = t0 + t1;
  }
  consumer_sync();
  int const total = s_pref[B];
  int const parts = 4 * total <= c.grid ? 4 : 2 * total <= c.grid ? 2 : 1;
  int const units = parts * total; // (CTA-uniform)
  LayerArgs const &la = c.a.layer[layer];
  uint32_t const k_s = smem_u32(c.smem + kSmemAttnK), v_s = smem_u32(c.smem + kSmemAttnV);
  // the first item's K panels into the K / V regions (a full non-wrapping panel by tensor-map
  // copies, otherwise the cp.async gather; one cp.async group each either way, panel 0 first); the
  // GEMM pass before read the ring space through the async proxy (its MMAs completed: the pass's
  // segment barriers). The context rows were last written by generic stores of an earlier kernel
  // (the commit kernel's k / v rows), which every thread here acquired at its griddepcontrol.wait:
  // each thread fences the generic proxy against the async proxy (global and shared) before the
  // tensor-map copies read the rows.
  ItemGeo g{};
  if (c.cta < units) {
    g = attn_item_geo(c, s_pref, B, parts > 1 ? c.cta / parts : c.cta);
    fence_proxy_async_global();
    attn_gather_panel(c, &maps.kv[2 * layer], la.k_cache, g.rid, g.pos0, g.valid0, k_s,
                      smem_u32(&c.misc->kvbar[0]));
    if (g.npanels == 2)
      attn_gather_panel(c, &maps.kv[2 * layer], la.k_cache, g.rid, g.pos0 + kAttnPanelKeys,
                        g.nvalid - kAttnPanelKeys, v_s, smem_u32(&c.misc->kvbar[1]));
  }
  if (!qkv_done) { // (otherwise the step's commit kernel, the kernel before, ran this layer's qkv
                   // pass and QPREP: commit_qprep0)
    attn_qprep(c, layer);            // (its q / k rows: the tagged words, polled)
    fence_proxy_async_global_only(); // the Q images, then the release: the items' bulk copies read
                                     // them
    consumer_sync();
    if (c.tid ==
        kConsumerThreads -
            1) { // every CTA arrives (the last consumer thread; thread 0 polls the count below)
      red_add_release_gpu(counter(c.arena, kCntQprep + layer), 1u);
      // then every qkv output (the v rows the combine reads included): this thread's acquire of the
      // qkv counter, while thread 0 polls the QPREP count; the CTA barrier after that poll and
      // every thread's acquire-only fence pass the order on to the combine's loads (no other reader
      // takes the qkv rows through the QPREP counter: the items read the Q images and block k rows,
      // which this release carries)
      wait_count(counter(c.arena, kCntQkv + layer), qkv_target);
    }
    if (c.tid == 0)
      wait_count(counter(c.arena, kCntQprep + layer), c.epoch * uint32_t(c.grid));
  }
  consumer_sync();
  fence_proxy_async_global(); // the acquired generic stores of the images, then the bulk copies'
                              // async-proxy reads
  fence_acquire_gpu(); // every thread acquires behind thread 0's read of the arrivals and the
                       // barrier, before its block-row loads
  if (c.cta >= units)
    return parts;
  // (`ph`: the barriers' phase parities; every phase a CTA starts is waited for before the
  // barrier's next phase starts) the first item's Q image (its K panels are in flight)
  attn_issue_q(c, g);
  if (units <= c.grid &&
      c.cta % parts ==
          0) // (one item or part per CTA) its full non-wrapping V panels into L2 behind the K and Q
             // copies (a cache hint: the item's V copies after its QK GEMMs find them there)
    attn_prefetch_v(c, la.v_cache, g);
  if (parts > 1) { // one item part per CTA
    attn_item<true>(c, maps, layer, g, g, false, k_s, v_s, ph, c.cta % parts, parts);
    return parts;
  }
  int n = 0;
  for (int k = c.cta; k < total; k += c.grid, ++n) {
    bool const more = k + c.grid < total;
    ItemGeo gn{};
    if (more)
      gn = attn_item_geo(c, s_pref, B, k + c.grid);
    attn_item<false>(c, maps, layer, g, gn, more, (n & 1) ? v_s : k_s, (n & 1) ? k_s : v_s, ph, -1,
                     1, n > 0);
    g = gn;
  }
  return parts;
}

} // namespace
} // namespace dspark_draft
