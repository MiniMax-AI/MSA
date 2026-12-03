#pragma once
// QKFIN phase of the layer kernel (ranks 1..7): the Q / K head rows of the call's tokens from the
// PROJ partials. Warp tasks are token pairs: task (request b, head h, pair p) runs tokens 8 b + 2 p
// (lanes 0..15) and 8 b + 2 p + 1 (lanes 16..31) of head h, 4 (17 + ta) B tasks per call: h < 16
// the main Q heads, h = 16 the K head, h = 17 + t the tail Q heads (t < ta = the tail arguments'
// active_heads); their placement on the grid's warps: phase_qkfin below. The one-token task (one
// warp per token: the form of the single-request package's QKFIN and of the whole-range kernel)
// has lane l < 16 hold dims 8 l .. 8 l + 7 (tile half 0, rows 8 l .. + 7) and lane l + 16 dims
// 128 + 8 l .. + 7 (tile half 1, the same rows); here half-lane l = lane & 15 holds both, as its
// elements 0 and 1. Readiness: the (pass, head) word of the PROJ line (main arena for h <= 16:
// >= 8 x use; tail arena for the tail heads: >= 28 x the tail use count), acquired by every lane
// (both tokens of a task lie in one pass and share the word); the partials are other CTAs' generic
// stores, read at L2. Arithmetic (the single-request package's QKFIN), per token: the K splits
// summed in split order in FP32 (((s0 + s1) + s2) + ..), rounded to BF16; the Gemma RMS norm over
// the 256 dims (the torch reduce with 32 lanes: torch lane L sums the squares of the 4-element
// vectors L and L + 32, the order torch uses for 16 or more rows; torch lane L = 2 l + t is
// half-lane l's sub-vector t of its elements 0 and 1, and the xor tree over the torch lanes,
// offsets 16 .. 2, is the half-lane xor tree 8 .. 1 then the in-lane add of t = 0, 1: the same
// operands at every level) with q_gamma (Q heads) or k_gamma (the K head), each value rounded to
// BF16; RoPE on dims 0..63 (pairs (d, d + 32), d < 32, cos / sin = rope[pos][d] / rope[pos][32 +
// d], pos = positions[token]; element 0 of half-lanes 0..7), rounded to BF16; E4M3 (satfinite) of
// the 256 values. Every operation takes the one-token task's operands, so every value is bitwise
// the one-token task's. Outputs (16-B records: E4M3 dims 8 l .. 8 l + 7 in words 0..1, word 2 = 0,
// word 3 = the arena's call epoch; record l = element l / 16 of half-lane l % 16):
//   Q heads the Q8 records of global head 16 rank + h (main arena) or 16 rank + t (tail arena) at
//            qag_off(tok, head, l); at G = 1 and G = 2 the main heads' rows instead go straight
//            into the token's item CTAs' Q^T buffers (local tasks of phase_qkfin: those CTAs
//            compute them; no Q8 record of a main head is written then);
//   K head the K8 record at the main arena's k8_rec_off(tok, l), and the 8 bytes at the token's row
//            of request b's paged K pool (MegaArgs::cache, row past(b) + j; the kernel traps when
//            the row's block-table entry is not a page, the host's precondition); the items of this
//            call read the step's rows from the K8 records only, never from the pages.
#include "ia_tp7m_body.cuh"

namespace m3ia {
namespace tp7m {
// defined by ia_tp7m_item_phase.cuh: the shared address of Q8 record l of head h in the CTA's first
// item's Q^T buffer
namespace item {
template <class Ctx_> __device__ __forceinline__ uint32_t item_qt_rec(const Ctx_ &c, int h, int l);
}
namespace qkfin {

namespace ug = unit_geom;
constexpr unsigned kFull = 0xffffffffu;
static_assert(kD == ug::kHeadDim && kD == 32 * 8 && kR == 64 &&
                  torch_reduce_bw(16 * 16, kD) == 32 && torch_reduce_bw(16, kD) == 32 &&
                  kMaxHeads == ug::kMainHeads && kTailMaxHeads == ug::kTailMaxHeads,
              "head rows of 256 dims as 8 per lane; the 32-lane torch reduce for 16 or more rows; "
              "64 rope floats");

// The torch mean of the squares of each half-warp's 256 BF16 values (half-lane l: element 0 = dims
// 8 l .. 8 l + 7 in r0, element 1 = dims 128 + 8 l .. + 7 in r1), 32 torch lanes: torch lane L = 2
// l + t sums the squares of vectors L (r0's sub-vector t) and L + 32 (r1's sub-vector t);
// the torch tree's xor offsets 16, 8, 4, 2 between torch lanes are the half-lane offsets 8, 4, 2,
// 1 (sub-vector t kept) and offset 1 the in-lane add of the two sub-vectors (commuted operands on
// the odd torch lanes, the same bits): every value and the operand pairs of every add are those of
// the one-token task's 32-lane torch reduce, bitwise.
__device__ __forceinline__ float torch_mean32_pair(uint4 r0, uint4 r1) {
  float s[2];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    const uint32_t ap = t ? r0.z : r0.x, aq = t ? r0.w : r0.y;
    const uint32_t bp = t ? r1.z : r1.x, bq = t ? r1.w : r1.y;
    const float av[4] = {bf16_lo(ap), bf16_hi(ap), bf16_lo(aq), bf16_hi(aq)};
    const float bv[4] = {bf16_lo(bp), bf16_hi(bp), bf16_lo(bq), bf16_hi(bq)};
    float x[4];
    // (0 + a^2) + b^2: a square is +0, positive, +Inf or NaN, so 0 + a^2 == a^2 bitwise; two
    // columns at a time (FMUL2 / FADD2: each half the scalar IEEE operation)
#pragma unroll
    for (int i = 0; i < 4; i += 2) {
      const float2 a2 = make_float2(av[i], av[i + 1]), b2 = make_float2(bv[i], bv[i + 1]);
      const float2 q = __fadd2_rn(__fmul2_rn(a2, a2), __fmul2_rn(b2, b2));
      x[i] = q.x;
      x[i + 1] = q.y;
    }
    s[t] = __fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3]);
  }
#pragma unroll
  for (int off = 8; off > 0; off >>= 1) {
    s[0] = __fadd_rn(s[0], __shfl_xor_sync(kFull, s[0], off));
    s[1] = __fadd_rn(s[1], __shfl_xor_sync(kFull, s[1], off));
  }
  constexpr float kInvD = 1.0f / float(kD);
  return __fmul_rn(__fadd_rn(s[0], s[1]), kInvD);
}

// The lane's 8 FP32 partials of one K split (the PROJ units' FP32 accumulators: EpiStoreF32,
// ia_tp7m_proj.cuh; 32 contiguous bytes) as ONE 32-B L2-coherent vector load (ld.global.cg.v8.f32,
// sm_100 and later), one sector request; a half-warp's 16 loads cover the (split, half) block's
// 512 B. Alignment: the arena base is page aligned (the slot's IPC mapping) and every term of the
// address -- the region offset, the token stride, the 512-B blocks and the lane offset row0 x 4 =
// 32 hl -- is a multiple of 32 B.
static_assert(arena::kQkPart % 32 == 0 && arena::kQkPartTok % 32 == 0 &&
                  (ug::kTileRows * 4) % 32 == 0,
              "a lane's 8 partials of a split are one 32-B aligned sector (page-aligned arena)");
__device__ __forceinline__ void ld_cg_f32x8(const void *src, float (&w)[8]) {
  asm volatile("ld.global.cg.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]), "=f"(w[4]), "=f"(w[5]), "=f"(w[6]),
                 "=f"(w[7])
               : "l"(src)
               : "memory");
}

// The K split sums of the half-lane's two elements (8 values each) in split order (((s0 + s1) + s2)
// + ..): the loads of kBatch splits of both elements are issued together (2 kBatch 32-B loads per
// lane), then added in order (the same FP32 operations as one split per step).
template <int kSplits, int kBatch, class Off>
__device__ __forceinline__ void split_sum2(const uint8_t *arena, Off off, int row0, float (&v0)[8],
                                           float (&v1)[8]) {
  static_assert(kSplits % kBatch == 0, "whole batches");
#pragma unroll
  for (int b0 = 0; b0 < kSplits; b0 += kBatch) {
    float p0[kBatch][8], p1[kBatch][8];
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      ld_cg_f32x8(arena + off(b0 + q, 0) + size_t(row0) * 4, p0[q]);
      ld_cg_f32x8(arena + off(b0 + q, 1) + size_t(row0) * 4, p1[q]);
    }
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      // the adds of a split two values at a time (FADD2: each half the scalar IEEE add, same order)
#pragma unroll
      for (int i = 0; i < 8; i += 2) {
        if ((b0 + q) == 0) {
          v0[i] = p0[q][i];
          v0[i + 1] = p0[q][i + 1];
          v1[i] = p1[q][i];
          v1[i + 1] = p1[q][i + 1];
        } else {
          const float2 t0 =
              __fadd2_rn(make_float2(v0[i], v0[i + 1]), make_float2(p0[q][i], p0[q][i + 1]));
          const float2 t1 =
              __fadd2_rn(make_float2(v1[i], v1[i + 1]), make_float2(p1[q][i], p1[q][i + 1]));
          v0[i] = t0.x;
          v0[i + 1] = t0.y;
          v1[i] = t1.x;
          v1[i + 1] = t1.y;
        }
      }
    }
  }
}

// The Gemma norm of one element's 8 values (raw: their BF16, gw: the 8 gammas): bf16(RN(RN(z rs)
// RN(1 + g))) of a pair (FMUL2 / FADD2 and one bf16x2 rounding; each half the scalar value).
__device__ __forceinline__ void gemma8(uint4 raw, uint4 gg, float rs, float (&n)[8]) {
  const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const float2 z = make_float2(bf16_lo(rw[k]), bf16_hi(rw[k]));
    const float2 g1 =
        __fadd2_rn(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[k]), bf16_hi(gw[k])));
    const float2 y = __fmul2_rn(__fmul2_rn(z, make_float2(rs, rs)), g1);
    const uint32_t pb = pack_bf16x2(y.x, y.y);
    n[2 * k] = bf16_lo(pb);
    n[2 * k + 1] = bf16_hi(pb);
  }
}

// One warp: tokens 8 b + 2 p (lanes 0..15) and 8 b + 2 p + 1 (lanes 16..31) of head h (task (b, h,
// p)). The loads that do not depend on PROJ and on no other load (gamma, the token's position), and
// for the K head its pool row (request / block table, below), are issued before the wait on the
// PROJ word; the rope row, whose address needs the position, after it, together with the split
// loads (issued before the wait, its dependent address would put the position's L2 round trip in
// front of the wait's first poll, on the critical path of every task whose word had already
// completed). j and h are the lane's half-warp's token (in request b) and head: a token-pair task
// passes j = 2 p + (lane >> 4) and one head, a local task (G = 1 or 2) one token and the main heads
// h = 2 w + (lane >> 4), local = true: its rows go straight into the CTA's first item's Q^T buffer
// instead of Q8 records. Both halves of a warp are main heads, or both the one K / tail head: is_k
// and tail are warp-uniform.
constexpr unsigned kLocalPollBackoffNs = 32u; // task2's local-task poll back-off (<= 50 ns)
// The spent PROJ partial lines of a task: the (K split, half) blocks of its half-warp's (token,
// head), 512 B = four 128-B lines each, read only by the task's own split loads. task2 returns them
// (first = the token's first block, qk_part_*_off(tok, hw, 0, 0); count = splits x 2 x 4 lines, 0
// when the task must not discard them) and its caller, phase_qkfin, drops them with
// discard.global.L2 once the task's outputs are out (records / rows stored, or a local task's Q^T
// rows handed to the issuer), so no discard stands between the split loads and the task's stores.
struct SpentLines {
  static constexpr int kBlockBytes = ug::kTileRows * 4;    // one (K split, half) block: 512 B
  static constexpr int kLinesPerBlock = kBlockBytes / 128; // its four 128-B lines
  static_assert(kBlockBytes % 128 == 0 && kLinesPerBlock == 4, "four FP32 lines per block");
  const uint8_t *first;
  int count;
};
// discard: whether the task's partial lines may be discarded (their only reader is this task). A
// G = 2 local task (both segment CTAs of the token read the same main-head partials, phase_qkfin)
// passes false (count 0): no line is discarded while another reader may still load it.
template <class Ctx_>
__device__ __forceinline__ SpentLines task2(const Ctx_ &c, int b, int j, int h, bool local,
                                            bool discard = true) {
  const MegaArgs &am = *c.ix;
  const int lane = c.lane, hl = lane & 15;
  const int tok = kTokensPerRequest * b + j, pass = tok / ug::kPassTokens;
  static_assert(ug::kPassTokens % kTokensPerRequest == 0,
                "a request's tokens (both of a pair) lie in one pass");
  const bool is_k = h == kMaxHeads, tail = h > kMaxHeads;
  const int hw =
      tail ? h - kMaxHeads - 1 : h; // head index of the arena's partials and counter words
  uint8_t *arena = tail ? c.tail_arena : c.arena;
  const __nv_bfloat16 *gamma = is_k ? am.k_gamma : (tail ? c.ir->q_gamma : am.q_gamma);
  const uint4 gg0 = __ldg(reinterpret_cast<const uint4 *>(gamma) + hl);
  const uint4 gg1 = __ldg(reinterpret_cast<const uint4 *>(gamma) + hl + 16);
  const int64_t position = hl < 8 ? __ldg(am.positions + tok) : int64_t(0);
  const int splits = tail ? ug::kQkTailKSplits : ug::kQkMainKSplits;
  // the K head's pool row resolved now (request table: past, resident id; block table: the page),
  // before the PROJ word's wait: these loads depend on (b, j) alone, so their round trips overlap
  // the wait and the split loads instead of following the task's arithmetic (the same row, the same
  // trap check below)
  int64_t k_slot = 0;
  uint8_t *k_row_p = nullptr;
  if (is_k) {
    const int pos = c.shape.past(b) + j;
    k_slot = c.shape.slot(b, pos / kBlockRows);
    k_row_p = c.shape.k_row(am.cache, b, pos) + hl * 8;
  }
  // The wait on the PROJ words: relaxed polls and one acquire fence per lane (the pattern of
  // ia_tp7m_oproj.cuh consume_kh0's flag wait), with a kLocalPollBackoffNs __nanosleep between
  // polls (a poll back-off of 32 ns, at most 50 ns; no delay before or between work items). The
  // PROJ units' release arrivals go to the pass's one PROJ counter line that these tasks poll; the
  // back-off thins the poll stream on the line. Ordering: a strong relaxed read that observed the
  // target, then fence.acquire.gpu on every lane, before the split loads; the wait completes once
  // the head's unit arrivals of the call landed (the sleep only spaces the polls). Local tasks poll
  // through one warp per item CTA (below), the K / tail head tasks each on their own word.
  if (local) {
    // Every local task (G = 1 and G = 2: an item CTA's eight consumer warps, its token's 16 main
    // heads, each warp's local task the last of its QKFIN list): one poller per item CTA. Consumer
    // warp 7 (heads 14, 15, among the last to complete: at G = 1 their units run on the tail + main
    // CTAs) polls the 16 main heads' words of the pass's line (lanes 0 .. 15, one request per poll)
    // with the same kLocalPollBackoffNs back-off until every head completed; after each poll that
    // found new heads complete it acquires (fence.acquire.gpu) and publishes them in
    // g_tp7m_head_mask (st.release.cta). Warps 0 .. 6 wait for their two heads' bits there
    // (ld.acquire.cta, spaced by the same back-off), then fence.acquire.gpu before the split loads.
    // The line takes one poll stream per item CTA (128 at B16, 144 at B9) beside the PROJ units'
    // release arrivals on it. Ordering: PROJ releases -> warp 7's relaxed read and
    // fence.acquire.gpu -> st.release.cta / ld.acquire.cta of the mask -> this warp's loads.
    // Liveness: warp 7 waits only for the PROJ words (no PROJ unit waits for QKFIN); warps 0 .. 6
    // only for warp 7's bits, which it sets as it observes them, before its own task; every bit is
    // set once all 16 words completed.
    static_assert(kConsumerWarps * 2 == kMaxHeads && kMaxHeads <= 16,
                  "the main heads' bits of one mask word");
    const uint32_t mask_s = smem_u32(&g_tp7m_head_mask);
    if (c.warp == kConsumerWarps - 1) {
      const uint32_t *w0 = Counter::at(arena, c.shape.n_requests, kCntProjUnit + pass).word;
      const uint32_t tgt = counter_target(proj_unit_arrivals(splits), c.use);
      uint32_t done = 0u;
#pragma unroll 1
      for (;;) {
        const bool r = lane < kMaxHeads && counter_reached(ld_relaxed_gpu(w0 + lane), tgt);
        const uint32_t m = __ballot_sync(0xffffffffu, r);
        if (m != done) {
          fence_acquire_gpu();
          __syncwarp(); // every lane's acquire ordered before lane 0's release (__syncwarp
                        // orders the memory accesses of the participating threads)
          if (lane == 0)
            asm volatile("st.release.cta.shared.u32 [%0], %1;" ::"r"(mask_s), "r"(m) : "memory");
          done = m;
        }
        if (done == (1u << kMaxHeads) - 1u)
          break;
        __nanosleep(kLocalPollBackoffNs);
      }
    } else {
      const uint32_t need = 3u << (2 * c.warp);
#pragma unroll 1
      for (;;) {
        uint32_t m;
        asm volatile("ld.acquire.cta.shared.u32 %0, [%1];" : "=r"(m) : "r"(mask_s) : "memory");
        if (__all_sync(0xffffffffu, (m & need) == need))
          break;
        __nanosleep(kLocalPollBackoffNs);
      }
      fence_acquire_gpu();
    }
  } else {
    // the K / tail head tasks: the same polls on the task's own word, relaxed polls with the
    // kLocalPollBackoffNs back-off between them and a per-lane fence.acquire.gpu
    const uint32_t *w = Counter::at(arena, c.shape.n_requests, kCntProjUnit + pass).word + hw;
    const uint32_t tgt = counter_target(proj_unit_arrivals(splits), tail ? c.tail_use : c.use);
    while (!__all_sync(0xffffffffu, counter_reached(ld_relaxed_gpu(w), tgt)))
      __nanosleep(kLocalPollBackoffNs);
    fence_acquire_gpu();
  }
  const int row0 = 8 * hl;
  // the rope row first (its address needs only the position, loaded before the wait), then the
  // split loads: the split_sum2 loads are asm volatile with a memory clobber, so a rope load placed
  // after them in the source would be issued only after their adds, i.e. after the split loads
  // returned (one more L2 round trip per task)
  float cs[8], sn[8];
  if (hl < 8) {
    const float4 *rope =
        reinterpret_cast<const float4 *>(am.rope + size_t(position) * kR) + 2 * (hl & 3);
    const float4 c0 = __ldg(rope), c1 = __ldg(rope + 1), s0 = __ldg(rope + 8), s1 = __ldg(rope + 9);
    cs[0] = c0.x;
    cs[1] = c0.y;
    cs[2] = c0.z;
    cs[3] = c0.w;
    cs[4] = c1.x;
    cs[5] = c1.y;
    cs[6] = c1.z;
    cs[7] = c1.w;
    sn[0] = s0.x;
    sn[1] = s0.y;
    sn[2] = s0.z;
    sn[3] = s0.w;
    sn[4] = s1.x;
    sn[5] = s1.y;
    sn[6] = s1.z;
    sn[7] = s1.w;
  }
  float v0[8], v1[8];
  // tail heads: the 14 splits in seven batches of two (four 32-B loads and 32 load registers in
  // flight per lane: a batch of k splits holds 16 k floats per lane); the main / K heads' 4 splits
  // in one batch. The adds stay in split order, so the batch size changes no value.
  static_assert(ug::kQkTailKSplits % 2 == 0, "the tail heads' splits pair up");
  if (tail)
    split_sum2<ug::kQkTailKSplits, 2>(
        arena, [&](int ks, int e) { return arena::qk_part_tail_off(tok, hw, ks, e); }, row0, v0,
        v1);
  else
    split_sum2<ug::kQkMainKSplits, ug::kQkMainKSplits>(
        arena, [&](int ks, int e) { return arena::qk_part_unit_off(tok, hw, ks, e); }, row0, v0,
        v1);
  // The (token, head) partials are read by this half-warp only, and no later call reads them before
  // PROJ rewrites them: the caller discards their lines (4 KiB main / K head, 14 KiB tail head)
  // after the task's outputs, so the dead partials are not written back to HBM.
  const SpentLines spent{arena + (tail ? arena::qk_part_tail_off(tok, hw, 0, 0)
                                       : arena::qk_part_unit_off(tok, hw, 0, 0)),
                         discard ? splits * 2 * SpentLines::kLinesPerBlock : 0};
  const uint4 raw0 = make_uint4(pack_bf16x2(v0[0], v0[1]), pack_bf16x2(v0[2], v0[3]),
                                pack_bf16x2(v0[4], v0[5]), pack_bf16x2(v0[6], v0[7]));
  const uint4 raw1 = make_uint4(pack_bf16x2(v1[0], v1[1]), pack_bf16x2(v1[2], v1[3]),
                                pack_bf16x2(v1[4], v1[5]), pack_bf16x2(v1[6], v1[7]));
  const float rs = gemma_rs_mean(torch_mean32_pair(raw0, raw1), kRmsNormEps);
  float n0[8], n1[8];
  gemma8(raw0, gg0, rs, n0);
  gemma8(raw1, gg1, rs, n1);
  float o0[8];
  if (hl < 8) {
    // RoPE: dims 0..63 are element 0 of half-lanes 0..7 (lanes 0..7 and 16..23), each with its
    // partner l ^ 4 of the same half (width-8 shuffles)
    const bool lo4 = hl < 4;
    const int partner = lo4 ? hl + 4 : hl - 4;
    // the RoPE output of this lane for two dims at a time: lanes < 4 out_a = bf16(RN(n c) - RN(o
    // s)), lanes 4..7 out_b = bf16(RN(o s) + RN(n c)) (the products by FMUL2, the difference as the
    // exact IEEE sum with the negated product, the sum commutative: each half the scalar form's
    // value bitwise)
    float other[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      other[i] = __shfl_sync(0x00ff00ffu, n0[i], partner, 8);
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float2 nc = __fmul2_rn(make_float2(n0[i], n0[i + 1]), make_float2(cs[i], cs[i + 1]));
      const float2 os =
          __fmul2_rn(make_float2(other[i], other[i + 1]), make_float2(sn[i], sn[i + 1]));
      const float2 t = lo4 ? __fadd2_rn(nc, make_float2(-os.x, -os.y)) : __fadd2_rn(os, nc);
      const uint32_t pb = pack_bf16x2(t.x, t.y);
      o0[i] = bf16_lo(pb);
      o0[i + 1] = bf16_hi(pb);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; ++i)
      o0[i] = n0[i];
  }
  const uint32_t q0lo = e4m3x2_from_f32(o0[0], o0[1]) | (e4m3x2_from_f32(o0[2], o0[3]) << 16);
  const uint32_t q0hi = e4m3x2_from_f32(o0[4], o0[5]) | (e4m3x2_from_f32(o0[6], o0[7]) << 16);
  const uint32_t q1lo = e4m3x2_from_f32(n1[0], n1[1]) | (e4m3x2_from_f32(n1[2], n1[3]) << 16);
  const uint32_t q1hi = e4m3x2_from_f32(n1[4], n1[5]) | (e4m3x2_from_f32(n1[6], n1[7]) << 16);
  if (local) {
    // local task: the token's item is this CTA's, the rows' only reader (no Q8 record)
    sts_64(item::item_qt_rec(c, h, hl), make_uint2(q0lo, q0hi));
    sts_64(item::item_qt_rec(c, h, hl + 16), make_uint2(q1lo, q1hi));
  } else if (is_k) {
    st_rec_gpu(c.arena + arena::k8_rec_off(tok, hl), q0lo, q0hi, 0u, c.epoch);
    st_rec_gpu(c.arena + arena::k8_rec_off(tok, hl + 16), q1lo, q1hi, 0u, c.epoch);
    // The request's page of the row must be allocated (request_table.h: every page of a position
    // below past + 8): an unallocated block-table entry (-1) would put the row before the pool, so
    // the kernel stops instead (the row and its slot were resolved at the task's start, above).
    if (k_slot < 0)
      __trap();
    *reinterpret_cast<uint2 *>(k_row_p) = make_uint2(q0lo, q0hi);
    *reinterpret_cast<uint2 *>(k_row_p + 16 * 8) = make_uint2(q1lo, q1hi);
    // the pool rows are read by later calls' TMA gathers (the async proxy): the writer's own fence
    // after its generic stores (this call's items read the step's rows from the K8 records only)
    attn::fence_proxy_async_global();
  } else {
    const int gh = head_base_of_rank(am.rank) + hw;
    const uint32_t ep = tail ? c.tail_epoch : c.epoch;
    st_rec_gpu(arena + arena::qag_off(tok, gh, hl), q0lo, q0hi, 0u, ep);
    st_rec_gpu(arena + arena::qag_off(tok, gh, hl + 16), q1lo, q1hi, 0u, ep);
  }
  return spent;
}

} // namespace qkfin

// Warp tasks (request b, head h, token pair p), 4 (17 + ta) B per call (qkfin::task2: a warp's
// tasks are independent: its own readiness wait, loads and stores; producer warps 8..10 first issue
// the first item's tile gathers (phase_item_preissue; warp 11 has no pre-issue role; those copies
// stay in flight during QKFIN), and each ITEM role starts once its own warps finished their tasks,
// with no CTA barrier between the phases). Every N of the instance has G = 1 or G = 2 (the
// static_assert in phase_qkfin). At G = 1 (B >= 10) phase_qkfin's own placement applies (the K
// tasks in one round at every N = 80 .. 128; the tail tasks in one round of 144 on the twelve
// main-less CTAs' warps, the rest, e.g. 48 of the 192 at B16 with ta = 3, on the K tasks' CTAs
// ahead of their K tasks; comment there). At G = 2 (B = 9) the main heads are local tasks of the
// item CTAs' consumer warps, and the other tasks form two pools, each in (b, h, p) order:
//   pool T: the first min(4 ta B, 144) tail head tasks on the CTAs without a main PROJ unit
//     (kProjMainUnits .. kGrid - 1, 12 x 12 warps, task t on warp rank t / 12 of CTA kProjMainUnits
//     + t mod 12, one round; tasks 108 .. 143, only at ta = 4, on producer warps 8..10): those CTAs
//     end PROJ after their 2-page tail unit (140 .. 147 after two, the K CTAs' tail units), and the
//     tail heads' PROJ words complete early (every CTA runs its tail unit before its main unit),
//     so these tasks run while the main units still stream;
//   pool M: the K head tasks, then the remaining tail head tasks (the overflow: their words
//     completed before the main heads'), on the item-less CTAs: task t at position t of the
//     positions w x n_idle + CTA - N G (warp rank w: WG1, WG0, the issuer warp 11, then producer
//     warps 8..10), in rounds of kWarps x n_idle positions.
// Every task index is reached exactly once (pool T: a bijection of its 144 warps onto tasks 0 ..
// tcap - 1; pool M: positions tm, tm + kWarps n_idle, .. cover 0 .. mpool - 1 once); a function of
// N and ta only; numerics-neutral.
// Returns true on a consumer warp that ran a local task: that warp's end of QKFIN (the Q^T proxy
// fence, named barrier 7, tcgen05 fence::after_thread_sync, its q_full arrival) ran here, right
// after the task, and attention_body does not repeat it.
template <class Ctx_> __device__ bool phase_qkfin(const Ctx_ &c) {
  bool qfull_done = false;
  const int ta = c.ir->active_heads;
  const int nb = c.shape.n_requests;
  constexpr int kWarps = kBlock / 32, kMainCtas = tp7m_policy::kProjMainUnits,
                kTailCtas = kGrid - kMainCtas;
  constexpr int kPairs = kTokensPerRequest / 2; // token pairs of a (request, head)
  // G = 1: token t's one item runs on CTA t (N <= kGrid), the only reader of the token's Q heads.
  // Local tasks: consumer warp w of item CTA t computes main heads 2 w, 2 w + 1 of token t (one per
  // half-warp) and stores their rows into the CTA's first item's Q^T buffer (no Q8 record, no
  // record poll), then fences them to the async proxy; after bar.sync 7 (in this phase) each
  // consumer warp arrives once on q_full of the item's Q^T buffer 0, which the issuer waits before
  // the item's first QK. The K head's and the tail heads' token-pair tasks go to the CTAs without
  // an item: the K tasks (whose word completes with the K head's units on CTAs 128 .. 135, among
  // the last; their records are read only by the tiles that hold the step's blocks) on the
  // item-less CTAs with a main PROJ unit (N .. 135, rank order), after the tail tasks beyond pool
  // T's one round (below); the first 144 tail tasks (words complete early: every CTA runs its tail
  // unit first) on every warp of the CTAs without a main unit (136 .. 147, which end PROJ after
  // their 2-page tail unit - 140 .. 147 after two, the K CTAs' tail units - and hold no item; ranks
  // wrk < kPoolTWarps = 12: tail positions 0 .. 143, one round; twelve warps load an SM with
  // 336 KiB of FP32 partials). No item CTA's warp 11 takes a task: it is the ITEM issuer and would
  // reach its task only after its CTA's whole PROJ unit. The K tasks alone fit one round at every
  // N = 80 .. 128 (N / 2 <= 12 (136 - N)). Every task exactly once. One task call site below for
  // both G.
  const bool g1 = c.shape.item_segments() == 1;
  static_assert(tp7m_policy::kNMax * tp7m_policy::item_segments(tp7m_policy::kNMax) <= kGrid &&
                    tp7m_policy::kNMax < kMainCtas && kConsumerWarps * 2 == kMaxHeads,
                "G = 1: item t on CTA t, item-less CTAs with a main unit, the main heads on the "
                "consumer warps' half-warps");
  int p1 = 0, s1 = 1, l1 = 0,
      kind1 = 0; // G = 1: the warp's list (1 local, 2 K, 3 tail): p1, p1 + s1, .. < l1
  constexpr int kPoolTWarps =
      12; // G = 1: tail task warps per CTA without a main unit (every warp: no item there)
  static_assert(kPoolTWarps <= kWarps, "G = 1 pool T: the CTA's warps");
  // G = 1: the tail tasks beyond pool T's one round (ovf1 = 4 ta B - 144 > 0, e.g. 48 at B16 / ta
  // 3) run on the K tasks' CTAs ahead of their K tasks (list index i < ovf1: tail task kTailRound +
  // i, else K task i - ovf1), not in a second round on the main-less CTAs: tail Q8 records are read
  // by every item's Q stage, K records only by the tiles holding the step's blocks (any tile in
  // list order, a pre-issued first tile included), and the K head's words complete last (its units
  // on CTAs 128 .. 135), so a K task placed ahead of the overflow would wait for them while the
  // tail tasks wait behind it. The trade-off: an item whose step's blocks lie in an early tile
  // waits at that tile for the K records (latency only; signal_group / inject_k8 poll each record's
  // tag). Every task exactly once; a function of N and ta only; numerics-neutral.
  constexpr int kTailRound = kPoolTWarps * kTailCtas;
  int ovf1 = 0;
  if (g1) {
    const int n = c.shape.n_tokens, nlate = kMainCtas - n;
    const int wrk = c.warp < 4     ? c.warp + 4
                    : c.warp < 8   ? c.warp - 4
                    : c.warp == 11 ? 8
                                   : c.warp + 1;
    if (c.cta < n) {
      if (c.warp < kConsumerWarps) {
        kind1 = 1;
        l1 = 1;
      }
    } else if (c.cta < kMainCtas) {
      kind1 = 2;
      p1 = wrk * nlate + (c.cta - n);
      s1 = kWarps * nlate;
      ovf1 = ta * kPairs * nb > kTailRound ? ta * kPairs * nb - kTailRound : 0;
      l1 = ovf1 + kPairs * nb;
    } else if (wrk < kPoolTWarps) {
      // the tail tasks here, one round of 144 (the rest on the K tasks' CTAs, above)
      kind1 = 3;
      p1 = wrk * kTailCtas + (c.cta - kMainCtas);
      s1 = kTailRound;
      l1 = ta * kPairs * nb < kTailRound ? ta * kPairs * nb : kTailRound;
    }
  }
  // G = 2 (B9: item k on CTA k < N G = 144): each item CTA's consumer warps compute its token's 16
  // main heads into its own Q^T as at G = 1 (both segment CTAs the same rows), after their pool T
  // task if any; pool M holds only the K tasks (and any tail overflow), on the item-less CTAs after
  // their pool T task; no main-head Q8 record.
  const int n_items = c.shape.n_tokens * c.shape.item_segments(), n_idle = kGrid - n_items;
  static_assert(tp7m_policy::item_segments(tp7m_policy::kNMin) <= 2 &&
                    (tp7m_policy::item_segments(tp7m_policy::kNMin) == 1 ||
                     tp7m_policy::kNMin * tp7m_policy::item_segments(tp7m_policy::kNMin) < kGrid),
                "G = 2 local tasks: at most two segments, and item-less CTAs for pool M (N G <= "
                "144 for N = 8 B <= 74)");
  const int mper = kPairs, tper = ta * kPairs; // (pool M's head tasks: the K head's)
  const int mtasks = mper * nb, ttasks = tper * nb;
  const int tcap = ttasks < kWarps * kTailCtas ? ttasks : kWarps * kTailCtas; // pool T: one round
  const int mpool = mtasks + (ttasks - tcap);
  // (the pools' warp order WG1 (4..7), WG0 (0..3), the issuer warp 11, then producer warps 8..10:
  // warps 8..10 first issue the CTA's pre-issued ITEM tiles (phase_item_preissue) and only then
  // take their QKFIN tasks; warp 11 has no pre-issue role)
  const int wr = c.warp < 4 ? c.warp + 4 : c.warp < 8 ? c.warp - 4 : c.warp == 11 ? 8 : c.warp + 1;
  // the warp's tasks: its pool T task (CTAs without a main unit; task t on warp rank t / 12, so
  // that at B9, where CTAs 136 .. 143 hold items, its 4 ta B <= 108 tasks at ta <= 3 leave their
  // producer warps free; at ta = 4 its 144 tasks reach warp ranks 9 .. 11, the producer warps
  // 8..10), then its pool M tasks; one task call site
  int tt = c.cta >= kMainCtas ? wr * kTailCtas + (c.cta - kMainCtas) : tcap;
  // G = 2: pool M's positions w x n_idle + CTA - n_items on the item-less CTAs (rounds of kWarps
  // n_idle); loc2: local task
  int tm = c.cta >= n_items ? wr * n_idle + (c.cta - n_items) : mpool;
  const int tm_step = kWarps * n_idle;
  bool loc2 = c.cta < n_items && c.warp < kConsumerWarps;
#pragma unroll 1
  for (;;) {
    int b, j, h;
    bool local = false;
    if (g1) {
      if (p1 >= l1)
        break;
      if (kind1 == 1) {
        b = c.cta / kTokensPerRequest;
        j = c.cta % kTokensPerRequest;
        h = 2 * c.warp + (c.lane >> 4);
        local = true;
      } else {
        const bool tl = kind1 == 3 || p1 < ovf1; // kind 2: its overflow tail tasks first
        const int x = kind1 == 3 ? p1 : (tl ? kTailRound + p1 : p1 - ovf1);
        const int per = tl ? tper : kPairs, bb = x / per, u = x - bb * per;
        b = bb;
        j = 2 * (u % kPairs) + (c.lane >> 4);
        h = tl ? kMaxHeads + 1 + u / kPairs : kMaxHeads;
      }
      p1 += s1;
    } else {
      int ti; // tail task index (pool T or overflow), or -1 - main / K task index
      if (tt < tcap) {
        ti = tt;
        tt += kWarps * kTailCtas;
      } else if (tm < mpool) {
        ti = tm < mtasks ? -1 - tm : tcap + (tm - mtasks);
        tm += tm_step;
      } else if (loc2) {
        loc2 = false;
        const int unit = c.cta / c.shape.item_segments();
        b = unit / kTokensPerRequest;
        j = unit % kTokensPerRequest;
        h = 2 * c.warp + (c.lane >> 4);
        local = true;
        ti = 0;
      } else {
        break;
      }
      if (!local) {
        const bool tl = ti >= 0;
        const int x = tl ? ti : -1 - ti, per = tl ? tper : mper, bb = x / per, u = x - bb * per;
        b = bb;
        j = 2 * (u % kPairs) + (c.lane >> 4);
        h = tl ? kMaxHeads + 1 + u / kPairs : kMaxHeads; // (pool M's head tasks: the K head's)
      }
    }
    const qkfin::SpentLines spent = qkfin::task2(c, b, j, h, local, g1 || !local);
    if (local) {
      // A local task is the last task of its consumer warp (G = 1: its only one; G = 2: after its
      // pool tasks), so the warp ends QKFIN here, right after it, with the sequence attention_body
      // runs for the other consumer warps: this thread's generic Q^T stores fenced to the async
      // proxy (the QK MMAs read them), named barrier 7 (the producer warps arrive on it once the
      // item barriers are set up), tcgen05 fence::after_thread_sync, then the warp's q_full arrival
      // on the item's Q^T buffer 0.
      attn::fence_proxy_async_smem();
      named_sync(7, kBlock);
      attn::tc_fence_after();
      phase_item_qfull_arrive(c);
      qfull_done = true;
    }
    // The task's spent partial lines, after its outputs (records / rows stored, or the Q^T rows
    // handed over): __syncwarp orders every lane's split loads (already summed into the outputs)
    // before any lane's discard of a line its half-warp read; half-lane hl drops lines hl, hl + 16,
    // .. of its half-warp's (token, head). Next writer: the next call's PROJ (behind this kernel's
    // completion in the launch chain); next reader: that call's QKFIN (behind its PROJ word).
    __syncwarp();
#pragma unroll 1
    for (int i = c.lane & 15; i < spent.count; i += 16)
      asm volatile(
          "discard.global.L2 [%0], 128;" ::"l"(spent.first +
                                               size_t(i / qkfin::SpentLines::kLinesPerBlock) *
                                                   qkfin::SpentLines::kBlockBytes +
                                               size_t(i % qkfin::SpentLines::kLinesPerBlock) * 128)
          : "memory");
  }
  return qfull_done;
}

} // namespace tp7m
} // namespace m3ia
