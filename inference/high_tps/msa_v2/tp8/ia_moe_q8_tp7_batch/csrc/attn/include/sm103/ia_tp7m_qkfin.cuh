#pragma once
// QKFIN phase of the layer kernel (ranks 1..7): the Q / K head rows of the call's tokens from the
// PROJ partials. Tasks (head h, request b), (17 + ta) B per call (ia_tp7m_policy.h): h < 16 the
// main Q heads, h = 16 the K head, h = 17 + t the tail Q heads (t < ta = the tail arguments'
// active_heads); task k = (b = k / heads, h = k % heads) on CTA k mod kGrid, consumer warp j
// handles token 8 b + j (one lane = 8 of the 256 dimensions: lane l holds dims 8 l .. 8 l + 7 =
// half l / 16, rows 8 (l % 16) .. + 7 of the head's two PROJ tiles). Readiness: the (pass, head)
// word of the PROJ line (main arena for h <= 16: >= 8 x use; tail arena for the tail heads: >= 28 x
// the tail use count), acquired by every lane; the partials are other CTAs' generic stores, read at
// L2. Arithmetic (the single-request package's QKFIN): the K splits summed in split order in FP32
// (((s0 + s1) + s2) + ..), rounded to BF16; the Gemma RMS norm over the 256 dims (the torch reduce
// with 32 lanes: lane L sums the squares of the 4-element vectors L and L + 32; the order torch
// uses for 16 or more rows) with q_gamma (Q heads) or k_gamma (the K head), each value rounded to
// BF16; RoPE on dims 0..63 (pairs (d, d + 32), d < 32, cos / sin = rope[pos][d] / rope[pos][32 +
// d], pos = positions[token]), rounded to BF16; E4M3 (satfinite) of the 256 values. Outputs (16-B
// records: E4M3 dims 8 l .. 8 l + 7 in words 0..1, word 2 = 0, word 3 = the arena's call epoch):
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
// 32 torch lanes.
__device__ __forceinline__ float torch_mean32(uint4 raw, int lane) {
  const int src0 = lane >> 1, src1 = src0 + 16;
  const bool odd = lane & 1;
  const uint32_t a0 = __shfl_sync(kFull, raw.x, src0), a1 = __shfl_sync(kFull, raw.y, src0);
  const uint32_t a2 = __shfl_sync(kFull, raw.z, src0), a3 = __shfl_sync(kFull, raw.w, src0);
  const uint32_t b0 = __shfl_sync(kFull, raw.x, src1), b1 = __shfl_sync(kFull, raw.y, src1);
  const uint32_t b2 = __shfl_sync(kFull, raw.z, src1), b3 = __shfl_sync(kFull, raw.w, src1);
  const uint32_t ap = odd ? a2 : a0, aq = odd ? a3 : a1;
  const uint32_t bp = odd ? b2 : b0, bq = odd ? b3 : b1;
  const float av[4] = {bf16_lo(ap), bf16_hi(ap), bf16_lo(aq), bf16_hi(aq)};
  const float bv[4] = {bf16_lo(bp), bf16_hi(bp), bf16_lo(bq), bf16_hi(bq)};
  float x[4];
#pragma unroll
  for (int i = 0; i < 4;
       ++i) // (0 + a^2) + b^2: a square is +0, positive, +Inf or NaN, so 0 + a^2 == a^2 bitwise
    x[i] = __fadd_rn(__fmul_rn(av[i], av[i]), __fmul_rn(bv[i], bv[i]));
  return torch_tree_mean<kD>(__fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3]), lane);
}

// One warp: token tok = 8 b + j of task (h, b).
template <class Ctx_> __device__ __forceinline__ void task(const Ctx_ &c, int b, int h) {
  const MegaArgs &am = *c.ix;
  const int lane = c.lane, j = c.warp, tok = kTokensPerRequest * b + j,
            pass = tok / ug::kPassTokens;
  const bool is_k = h == kMaxHeads, tail = h > kMaxHeads;
  const int hw =
      tail ? h - kMaxHeads - 1 : h; // head index of the arena's partials and counter words
  uint8_t *arena = tail ? c.tail_arena : c.arena;
  const int splits = tail ? ug::kQkTailKSplits : ug::kQkMainKSplits;
  warp_wait_counter(Counter::at(arena, c.shape.n_requests, kCntProjUnit + pass).word + hw,
                    counter_target(proj_unit_arrivals(splits), tail ? c.tail_use : c.use), lane);
  const int half = lane >> 4, row0 = 8 * (lane & 15);
  float v[8];
#pragma unroll 1
  for (int ks = 0; ks < splits; ++ks) {
    const size_t off = tail ? arena::qk_part_tail_off(tok, hw, ks, half)
                            : arena::qk_part_unit_off(tok, hw, ks, half);
    const float4 *p = reinterpret_cast<const float4 *>(arena + off + size_t(row0) * 4);
    const float4 p0 = __ldcg(p), p1 = __ldcg(p + 1);
    const float w[8] = {p0.x, p0.y, p0.z, p0.w, p1.x, p1.y, p1.z, p1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i)
      v[i] = ks == 0 ? w[i] : __fadd_rn(v[i], w[i]);
  }
  const uint4 raw = make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                               pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
  const float rs = gemma_rs_mean(torch_mean32(raw, lane), kRmsNormEps);
  const __nv_bfloat16 *gamma = is_k ? am.k_gamma : (tail ? c.ir->q_gamma : am.q_gamma);
  float n[8], o[8];
  {
    const uint4 gg = __ldg(reinterpret_cast<const uint4 *>(gamma) + lane);
    const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      n[2 * k] = gemma_apply(bf16_lo(rw[k]), rs, bf16_lo(gw[k]));
      n[2 * k + 1] = gemma_apply(bf16_hi(rw[k]), rs, bf16_hi(gw[k]));
    }
  }
  if (lane < 8) {
    const bool lo4 = lane < 4;
    const int partner = lo4 ? lane + 4 : lane - 4;
    const float *rope = am.rope + size_t(am.positions[tok]) * kR;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
      const int d = (lo4 ? lane : lane - 4) * 8 + i;
      const float cs = __ldg(rope + d), sn = __ldg(rope + 32 + d);
      float oa, ob;
      if (lo4) {
        rope_pair(n[i], other, cs, sn, oa, ob);
        o[i] = oa;
      } else {
        rope_pair(other, n[i], cs, sn, oa, ob);
        o[i] = ob;
      }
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
    const int pos = c.shape.past(b) + j;
    if (c.shape.slot(b, pos / kBlockRows) < 0)
      __trap();
    uint8_t *row = c.shape.k_row(am.cache, b, pos) + lane * 8;
    *reinterpret_cast<uint2 *>(row) = make_uint2(qlo, qhi);
  } else {
    st_rec_gpu(arena + arena::qag_off(tok, head_base_of_rank(am.rank) + hw, lane), qlo, qhi, 0u,
               tail ? c.tail_epoch : c.epoch);
  }
}

} // namespace qkfin

template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c) {
  if (c.warp >= kConsumerWarps)
    return;
  const int heads = kMaxHeads + 1 + c.ir->active_heads;
  const int tasks = heads * c.shape.n_requests;
#pragma unroll 1
  for (int k = c.cta; k < tasks; k += kGrid)
    qkfin::task(c, k / heads, k % heads);
}

} // namespace tp7m
} // namespace m3ia
