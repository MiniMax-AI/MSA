#pragma once
// QKFIN phase of the layer kernel (ranks 1..7): the Q / K head rows of the call's tokens from the
// PROJ partials. Tasks: (head h, token) warp tasks, (17 + ta) N per call (ia_tp7m_policy.h): h < 16
// the main Q heads, h = 16 the K head, h = 17 + t the tail Q heads (t < ta = the tail arguments'
// active_heads); the CTA at position k of the QKFIN order (ia_tp7m_policy.h qkfin_position: the
// CTAs whose PROJ units end first come first; k += kGrid) runs warp tasks m = 8 k + w on consumer
// warp w (phase_qkfin): tasks m < N are the K head's (request b = m % B, token 8 b + m / B), the
// others m' = m - N take head qkfin_head_at(m' % (heads - 1)), request b = (m' / (heads - 1)) % B,
// token 8 b + (m' / (heads - 1)) / B (one lane = 8 of the 256 dimensions: lane l holds dims 8 l ..
// 8 l + 7 = half l / 16, rows 8 (l % 16) .. + 7 of the head's two PROJ tiles). Readiness: the
// (pass, head) word of the PROJ line (main arena for h <= 16: >= 8 x use; tail arena for the tail
// heads: >= 28 x the tail use count), acquired by every lane (warp_wait_counter: each lane its own
// acquire poll); the partials are other CTAs' generic stores, read at L2. Arithmetic (the
// single-request package's QKFIN): the K splits summed in split order in FP32 (((s0 + s1) + s2) +
// ..), rounded to BF16; the Gemma RMS norm over the 256 dims (the mean of the squares in the torch
// tree order, torch_mean32, as the whole-range kernel, attn/) with q_gamma (Q heads) or k_gamma
// (the K head), each value rounded to BF16; RoPE on dims 0..63 (pairs (d, d + 32), d < 32, cos /
// sin = rope[pos][d] / rope[pos][32 + d], pos = positions[token]), rounded to BF16; E4M3
// (satfinite) of the 256 values. Outputs (16-B records: E4M3 dims 8 l .. 8 l + 7 in words 0..1,
// word 2 = 0, word 3 = the arena's call epoch):
//   Q heads  the Q8 records of global head 16 rank + h (main arena) or 16 rank + t (tail arena) at
//            qag_off(tok, head, l);
//   K head the K8 record at the main arena's k8_rec_off(tok, l), and the 8 bytes at the token's row
//            of request b's paged K pool (MegaArgs::cache, row past(b) + j; the kernel traps when
//            the row's block-table entry is not a page, the host's precondition); the items of this
//            call read the step's rows from the K8 records only, never from the pages.
#include "ia_tp7m_body.cuh"

namespace m3ia {
namespace tp7m {
namespace qkfin {

namespace ug = unit_geom;
constexpr unsigned kFull = 0xffffffffu;
static_assert(kD == ug::kHeadDim && kD == 32 * 8 && kR == 64 &&
                  torch_reduce_bw(16 * 16, kD) == 32 && torch_reduce_bw(16, kD) == 32 &&
                  kMaxHeads == ug::kMainHeads && kTailMaxHeads == ug::kTailMaxHeads,
              "head rows of 256 dims as 8 per lane; the 32-lane torch reduce for 16 or more rows; "
              "64 rope floats");

// The torch mean of the squares of the warp's 256 BF16 values (lane l: dims 8 l .. 8 l + 7 in raw),
// 32 torch lanes: the whole-range kernel's torch_mean32 (attn/ ia_tp7m_qkfin.cuh), bit for bit.
// Torch lane t sums its eight squares of dims 4 t .. 4 t + 3 (a) and 4 t + 128 .. 4 t + 131 (b) as
// ((x0 + x1) + x2) + x3, x_i = RN(a_i^2) + RN(b_i^2), then the 32 torch lanes go through the xor
// butterfly over torch lane offsets 16, 8, 4, 2, 1 (torch_tree_mean<kD>). Here physical lane p
// holds torch lane tl(p) = 2 p (p < 16) or 2 (p - 16) + 1 (p >= 16): lane j < 16's own words x, y
// are dims 8 j .. 8 j + 3 (torch lane 2 j's a) and lane j + 16's words x, y its b; lane j's words
// z, w are torch lane 2 j + 1's a and lane j + 16's own words z, w its b. So each lane receives
// from its partner (lane ^ 16) the two words it lacks (lane < 16: the partner's x, y; else the
// partner's z, w), two shuffles in all (a gather into torch lane = physical lane takes eight).
// Under tl, torch offset 16 / 8 / 4 / 2 is physical offset 8 / 4 / 2 / 1 and torch offset 1 is
// physical offset 16, so the butterfly over physical offsets 8, 4, 2, 1, 16 adds the same pairs of
// torch lanes at every level as torch_tree_mean<kD> (own + partner, operands at most commuted; FP32
// addition is commutative): every lane ends with the bits of torch_tree_mean<kD>.
__device__ __forceinline__ float torch_mean32(uint4 raw, int lane) {
  const bool lo = lane < 16;
  const uint32_t r0 = __shfl_xor_sync(kFull, lo ? raw.z : raw.x, 16);
  const uint32_t r1 = __shfl_xor_sync(kFull, lo ? raw.w : raw.y, 16);
  const uint32_t ap = lo ? raw.x : r0, aq = lo ? raw.y : r1;
  const uint32_t bp = lo ? r0 : raw.z, bq = lo ? r1 : raw.w;
  const float av[4] = {bf16_lo(ap), bf16_hi(ap), bf16_lo(aq), bf16_hi(aq)};
  const float bv[4] = {bf16_lo(bp), bf16_hi(bp), bf16_lo(bq), bf16_hi(bq)};
  float x[4];
#pragma unroll
  for (int i = 0; i < 4;
       ++i) // (0 + a^2) + b^2: a square is +0, positive, +Inf or NaN, so 0 + a^2 == a^2 bitwise
    x[i] = __fadd_rn(__fmul_rn(av[i], av[i]), __fmul_rn(bv[i], bv[i]));
  float val = __fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3]);
  // torch_tree_mean<kD>'s levels (torch offsets 16, 8, 4, 2, 1) as physical offsets 8, 4, 2, 1, 16
#pragma unroll
  for (int off = 8; off > 0; off >>= 1)
    val = __fadd_rn(val, __shfl_xor_sync(kFull, val, off));
  val = __fadd_rn(val, __shfl_xor_sync(kFull, val, 16));
  constexpr float kInvD = 1.0f / float(kD);
  return __fmul_rn(val, kInvD);
}

// The 256-bit partial loads of sum_splits need each lane's 8 rows 32-B aligned: every partial block
// (128 rows x 4 B) starts 32-B aligned (the region, the token pitch and the block size are
// multiples of 32 B) and a lane's rows start at 32 (lane % 16) bytes of its block.
static_assert(arena::kQkPart % 32 == 0 && arena::kQkPartTok % 32 == 0 &&
                  (arena::kUnitTileRows * 4) % 32 == 0,
              "the PROJ partial blocks are 32-B aligned (one 256-bit load per lane and K split)");
// The lane's 8 rows of (token tok, head hw, half) summed over the kSplits K split partials in split
// order (((s0 + s1) + s2) + ..): the loads of kBatch splits go out together before their adds (the
// partials are other CTAs' generic stores, read at L2 after the caller's acquire).
template <int kSplits, int kBatch, bool kTail>
__device__ __forceinline__ void sum_splits(const uint8_t *arena, int tok, int hw, int half,
                                           int row0, float (&v)[8]) {
#pragma unroll
  for (int k0 = 0; k0 < kSplits; k0 += kBatch) {
    float4 p[kBatch][2];
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      if (k0 + i < kSplits) {
        const int ks = k0 + i;
        const size_t off = kTail ? arena::qk_part_tail_off(tok, hw, ks, half)
                                 : arena::qk_part_unit_off(tok, hw, ks, half);
        // the lane's 8 rows (32 B, 32-B aligned: 512-B blocks, row0 = 8 (lane % 16)) as one 256-bit
        // L2 load (half the load requests of two 128-bit loads), with the evict_first L2 cache
        // policy (each partial is read by this task alone, once per call: its lines become the
        // first eviction candidates after the read instead of lingering as normal-priority lines;
        // the policy does not change the values)
        const float *q = reinterpret_cast<const float *>(arena + off + size_t(row0) * 4);
        asm volatile("ld.global.cg.L2::cache_hint.v8.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                     : "=f"(p[i][0].x), "=f"(p[i][0].y), "=f"(p[i][0].z), "=f"(p[i][0].w),
                       "=f"(p[i][1].x), "=f"(p[i][1].y), "=f"(p[i][1].z), "=f"(p[i][1].w)
                     : "l"(q), "l"(l2_evict_first()));
      }
    }
#pragma unroll
    for (int i = 0; i < kBatch; ++i) {
      if (k0 + i < kSplits) {
        const float w[8] = {p[i][0].x, p[i][0].y, p[i][0].z, p[i][0].w,
                            p[i][1].x, p[i][1].y, p[i][1].z, p[i][1].w};
        // each element's split-order sum as f32x2 pairs (add.rn.f32x2: two independent
        // round-to-nearest additions, bit for bit __fadd_rn per element, the same order)
#pragma unroll
        for (int e = 0; e < 8; e += 2) {
          if (k0 + i == 0) {
            v[e] = w[e];
            v[e + 1] = w[e + 1];
          } else {
            const float2 r = fadd2_rn(make_float2(v[e], v[e + 1]), make_float2(w[e], w[e + 1]));
            v[e] = r.x;
            v[e + 1] = r.y;
          }
        }
      }
    }
  }
}

// One warp: token tok = 8 b + j of head h.
template <class Ctx_> __device__ __forceinline__ void task(const Ctx_ &c, int b, int h, int j) {
  const MegaArgs &am = *c.ix;
  const int lane = c.lane, tok = kTokensPerRequest * b + j, pass = tok / ug::kPassTokens;
  const bool is_k = h == kMaxHeads, tail = h > kMaxHeads;
  const int hw =
      tail ? h - kMaxHeads - 1 : h; // head index of the arena's partials and counter words
  uint8_t *arena = tail ? c.tail_arena : c.arena;
  const int splits = tail ? ug::kQkTailKSplits : ug::kQkMainKSplits;
  // the task's inputs that do not depend on PROJ first (gamma, the token's rope row): their loads
  // overlap the wait
  const __nv_bfloat16 *gamma = is_k ? am.k_gamma : (tail ? c.ir->q_gamma : am.q_gamma);
  const uint4 gg = __ldg(reinterpret_cast<const uint4 *>(gamma) + lane);
  float rcs[8], rsn[8];
  if (lane < 8) {
    const float *rope = am.rope + size_t(am.positions[tok]) * kR;
    const int d0 = (lane < 4 ? lane : lane - 4) * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      rcs[i] = __ldg(rope + d0 + i);
      rsn[i] = __ldg(rope + 32 + d0 + i);
    }
  }
  // the K head's pool-row lookup (the request's block-table entry of the row, the unallocated-page
  // trap) before the PROJ-line wait, so that it leaves the post-wait chain
  uint8_t *k_pool_row = nullptr;
  if (is_k) {
    const int pos = c.shape.past(b) + j;
    if (c.shape.slot(b, pos / kBlockRows) < 0)
      __trap();
    k_pool_row = c.shape.k_row(am.cache, b, pos) + lane * 8;
  }
  warp_wait_counter(Counter::at(arena, c.shape.n_requests, kCntProjUnit + pass).word + hw,
                    counter_target(proj_unit_arrivals(splits), tail ? c.tail_use : c.use), lane);
  const int half = lane >> 4, row0 = 8 * (lane & 15);
  float v[8];
  if (tail)
    sum_splits<ug::kQkTailKSplits, ug::kQkTailKSplits, true>(arena, tok, hw, half, row0, v);
  else
    sum_splits<ug::kQkMainKSplits, ug::kQkMainKSplits, false>(arena, tok, hw, half, row0, v);
  const uint4 raw = make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                               pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
  // the mean of the squares of the warp's 256 BF16 values as the whole-range kernel's
  // torch_mean32 (every lane the same bits)
  const float rs = gemma_rs_mean(torch_mean32(raw, lane), kRmsNormEps);
  float n[8], o[8];
  // n as its four BF16 pair words: n[2 k] = bf16_lo(npk[k]), n[2 k + 1] = bf16_hi(npk[k])
  uint32_t npk[4];
  {
    // the Gemma norm of the lane's two values of each word as f32x2 pairs, per element
    // RN(RN(z rs) RN(1 + g)) (RN(1 + g) as fma(g, 1, 1): the product is exact), then both rounded
    // to BF16 by one cvt.rn.bf16x2.f32 (pack_bf16x2: each half rounded on its own)
    const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float2 zr = fmul2_rn(make_float2(bf16_lo(rw[k]), bf16_hi(rw[k])), make_float2(rs, rs));
      const float2 g1 = ffma2_rn(make_float2(bf16_lo(gw[k]), bf16_hi(gw[k])), make_float2(1.f, 1.f),
                                 make_float2(1.f, 1.f));
      const float2 y = fmul2_rn(zr, g1);
      const uint32_t pk = pack_bf16x2(y.x, y.y);
      npk[k] = pk;
      n[2 * k] = bf16_lo(pk);
      n[2 * k + 1] = bf16_hi(pk);
    }
  }
  if (lane < 8) {
    const bool lo4 = lane < 4;
    const int partner = lo4 ? lane + 4 : lane - 4;
    // the RoPE value of this lane for two dims at a time as f32x2 pairs: A = RN(n cos), B =
    // RN(other sin), then RN(A - B) (lanes 0 .. 3, the pair's first value) or RN(B + A) (lanes 4 ..
    // 7, its second) as one fma(B, -1 / +1, A) (the product by +-1 is exact), both rounded to BF16
    // by one cvt.rn.bf16x2.f32
    const float sgn = lo4 ? -1.f : 1.f;
    // the partner's eight normed values as its four BF16 pair words (four shuffles), unpacked
    // here: each normed value is exactly a BF16 value, so ot holds the partner's n bit for bit
    float ot[8];
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const uint32_t opk = __shfl_sync(0x000000ffu, npk[k], partner, 8);
      ot[2 * k] = bf16_lo(opk);
      ot[2 * k + 1] = bf16_hi(opk);
    }
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float2 A = fmul2_rn(make_float2(n[i], n[i + 1]), make_float2(rcs[i], rcs[i + 1]));
      const float2 B = fmul2_rn(make_float2(ot[i], ot[i + 1]), make_float2(rsn[i], rsn[i + 1]));
      const float2 r = ffma2_rn(B, make_float2(sgn, sgn), A);
      const uint32_t pk = pack_bf16x2(r.x, r.y);
      o[i] = bf16_lo(pk);
      o[i + 1] = bf16_hi(pk);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o[i] = n[i];
  }
  const uint32_t qlo = e4m3x2_from_f32(o[0], o[1]) | (e4m3x2_from_f32(o[2], o[3]) << 16);
  const uint32_t qhi = e4m3x2_from_f32(o[4], o[5]) | (e4m3x2_from_f32(o[6], o[7]) << 16);
  if (is_k) {
    st_rec_gpu(c.arena + arena::k8_rec_off(tok, lane), qlo, qhi, 0u, c.epoch);
    // The request's page of the row must be allocated (request_table.h: every page of a position
    // below past + 8): an unallocated block-table entry (-1) would put the row before the pool, so
    // the kernel stops instead.
    *reinterpret_cast<uint2 *>(k_pool_row) = make_uint2(qlo, qhi);
    // The writing lane's own async-proxy fence of its K pool row bytes, which later calls read with
    // the items' TMA K boxes (this call's items inject the step rows from the K8 records instead)
    asm volatile("fence.proxy.async.global;" ::: "memory");
  } else {
    st_rec_gpu(arena + arena::qag_off(tok, head_base_of_rank(am.rank) + hw, lane), qlo, qhi, 0u,
               tail ? c.tail_epoch : c.epoch);
  }
}

} // namespace qkfin

template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c) {
  if (c.warp >= kConsumerWarps)
    return;
  // (head, token) warp tasks: the CTA at QKFIN position k runs tasks 8 k .. 8 k + 7, consumer warp
  // w task m = 8 k + w. The N tasks of the K head first (m < N: token index m, request m % B, token
  // row m / B), on the first N / 8 positions (CTAs 135, 134, ..: the CTAs whose PROJ ends first,
  // the K head's own units among them), then the other heads: m' = m - N, head position m' % (heads
  // - 1) (tp7m_policy::qkfin_head_at over positions 0 .. heads - 2, which never yield the K head:
  // qkfin_k_last), request (m' / (heads - 1)) % B, token row (m' / (heads - 1)) / B; so a CTA's
  // eight warps take eight different heads of a token, at most two tail heads (qkfin_k_last). The
  // K head's tasks come first because every item's step tile injects its request's eight K8
  // records: they are written by the CTAs whose PROJ ends first, not by CTAs whose PROJ follows a
  // NORM task. The task order is numerics-neutral (it only decides which warp runs which task).
  static_assert(kMaxHeads == 16 && tp7m_policy::qkfin_k_last(kTailMaxHeads),
                "the K head index of qkfin_k_last");
  const int ta = c.ir->active_heads;
  const int heads = kMaxHeads + 1 + ta, b_n = c.shape.n_requests;
  const int ntok = b_n * kTokensPerRequest;
  const int warp_tasks = heads * ntok;
#pragma unroll 1
  for (int k = tp7m_policy::qkfin_position(c.cta); k * kConsumerWarps < warp_tasks; k += kGrid) {
    const int m = k * kConsumerWarps + c.warp;
    if (m >= warp_tasks)
      continue;
    // one call site (one copy of the task's code) for the K head's tasks and the other heads'
    const bool kt = m < ntok;
    const int m2 = kt ? 0 : m - ntok;
    const int rest = kt ? m : m2 / (heads - 1);
    const int h = kt ? kMaxHeads : tp7m_policy::qkfin_head_at(m2 % (heads - 1), ta);
    qkfin::task(c, rest % b_n, h, rest / b_n);
  }
}

} // namespace tp7m
} // namespace m3ia
