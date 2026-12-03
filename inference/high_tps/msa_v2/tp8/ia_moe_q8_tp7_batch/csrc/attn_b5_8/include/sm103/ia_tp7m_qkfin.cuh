#pragma once
// QKFIN phase of the layer kernel (ranks 1..7): the Q / K head rows of the call's tokens from the
// PROJ partials. Tasks (head h, request b), (17 + ta) B per call (ia_tp7m_policy.h): h < 16 the
// main Q heads, h = 16 the K head, h = 17 + t the tail Q heads (t < ta = the tail arguments'
// active_heads); task k = (head order o, request b = k % B), o = k / B, head-major with the main
// heads 0 .. 5 last (qk_task_head below); job (task k, token j) = w = 8 k + j on the slot of
// qk_job_at (B 8: jobs w < ovf on early CTAs; the last jobs on the CTAs without a static item), one
// warp per token 8 b + j (one lane = 8 of the 256 dimensions: lane l holds dims 8 l .. 8 l + 7 =
// half l / 16, rows 8 (l % 16) .. + 7 of the head's two PROJ tiles). Readiness: the (pass, head)
// word of the PROJ line (main arena for h <= 16: >= 8 x use; tail arena for the tail heads: >= 28 x
// the tail use count). One poller warp per CTA (warp 11, phase_qkfin) watches the words of the
// heads of the CTA's jobs, one lane per head, with one coalesced load per line and round; the lane
// that observed its head's target executes the acquire fence and arrives on the head's mbarrier
// (g_tp7m_qk_bar, ia_tp7m_body.cuh), which the job warps of that head wait (every lane, then the
// warp barrier) before their partial loads; the partials are other CTAs' generic stores, read at
// L2. Arithmetic (the single-request package's QKFIN): the K splits' FP32 partials summed in split
// order in FP32 (((s0 + s1) + s2) + ..), rounded to BF16 once; the Gemma RMS norm over the 256 dims
// (the torch reduce with 32 lanes: lane L sums the squares of the 4-element vectors L and L + 32;
// the order torch uses for 16 or more rows) with q_gamma (Q heads) or k_gamma (the K head), each
// value rounded to BF16; RoPE on dims 0..63 (pairs (d, d + 32), d < 32, cos / sin = rope[pos][d] /
// rope[pos][32 + d], pos = positions[token]), rounded to BF16; E4M3 (satfinite) of the 256 values.
// Outputs (16-B records: E4M3 dims 8 l .. 8 l + 7 in words 0..1, word 2 = 0, word 3 = the arena's
// call epoch):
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
// Packed FP32 pairs (as NORM's norm::add2_rn / mul2_rn): each element the IEEE add.rn / mul.rn
// (no .ftz).
__device__ __forceinline__ void add2_rn(float a0, float a1, float b0, float b1, float &d0,
                                        float &d1) {
  uint64_t A, B, D;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(B) : "f"(b0), "f"(b1));
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(D) : "l"(A), "l"(B));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(d0), "=f"(d1) : "l"(D));
}
__device__ __forceinline__ void mul2_rn(float a0, float a1, float b0, float b1, float &d0,
                                        float &d1) {
  uint64_t A, B, D;
  asm("mov.b64 %0, {%1, %2};" : "=l"(A) : "f"(a0), "f"(a1));
  asm("mov.b64 %0, {%1, %2};" : "=l"(B) : "f"(b0), "f"(b1));
  asm("mul.rn.f32x2 %0, %1, %2;" : "=l"(D) : "l"(A), "l"(B));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(d0), "=f"(d1) : "l"(D));
}
static_assert(kD == ug::kHeadDim && kD == 32 * 8 && kR == 64 &&
                  torch_reduce_bw(16 * 16, kD) == 32 && torch_reduce_bw(16, kD) == 32 &&
                  kMaxHeads == ug::kMainHeads && kTailMaxHeads == ug::kTailMaxHeads,
              "head rows of 256 dims as 8 per lane; the 32-lane torch reduce for 16 or more rows; "
              "64 rope floats");

// The lane's 8 FP32 partials of one K split (the PROJ units' FP32 accumulators, EpiStoreF32: rows
// row0 .. row0 + 7 of the (head, split, half) block's 512-B slot, 32 contiguous bytes at row0 = 8 x
// (lane & 15)) in one 32-B L2-coherent load, so that each lane requests its whole 32-B sector once
// (two 16-B loads per lane would send every sector of the half-warp's 512 B to L2 twice). Read
// after the task's mbarrier acquire (asm volatile, memory clobber); the values are added below in
// split order.
// Alignment: the ABI's partial blocks are qk_part_*_off = kQkPart + tok kQkPartTok + idx x 512 on a
// 4096-B aligned arena region, and row0 x 4 = 32 (lane & 15).
static_assert(arena::kQkPart % 32 == 0 && arena::kQkPartTok % 32 == 0 &&
                  arena::qk_part_unit_off(1, 1, 1, 1) % 32 == 0 &&
                  arena::qk_part_tail_off(1, 1, 1, 1) % 32 == 0,
              "every lane's 8 partials of a split are one 32-B aligned sector (given a 32-B "
              "aligned arena base)");
__device__ __forceinline__ void ld_cg_f32x8(const float *src, float (&w)[8]) {
  asm volatile("ld.global.cg.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]), "=f"(w[4]), "=f"(w[5]), "=f"(w[6]),
                 "=f"(w[7])
               : "l"(src)
               : "memory");
}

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
  // (0 + a^2) + b^2 per element, as packed pairs: a square is +0, positive, +Inf or NaN, so
  // 0 + a^2 == a^2 bitwise
#pragma unroll
  for (int i = 0; i < 4; i += 2) {
    float a0, a1, b0, b1;
    mul2_rn(av[i], av[i + 1], av[i], av[i + 1], a0, a1);
    mul2_rn(bv[i], bv[i + 1], bv[i], bv[i + 1], b0, b1);
    add2_rn(a0, a1, b0, b1, x[i], x[i + 1]);
  }
  return torch_tree_mean<kD>(__fadd_rn(__fadd_rn(__fadd_rn(x[0], x[1]), x[2]), x[3]), lane);
}

// The CTA's head-ready mbarriers g_tp7m_qk_bar (ia_tp7m_body.cuh; head h: main head / K head h <=
// 16, tail head 17 + t): the CTA's poller warp (phase_qkfin) polls the PROJ counter lines and
// arrives on a head's barrier after its acquire of the head's arrivals, so the CTA's job warps wait
// in mbarrier.try_wait instead of each polling the same counter line.

// One warp: token tok = 8 b + j of task (h, b).
template <class Ctx_> __device__ __forceinline__ void task(const Ctx_ &c, int b, int h, int j) {
  const MegaArgs &am = *c.ix;
  const int lane = c.lane, tok = kTokensPerRequest * b + j;
  const bool is_k = h == kMaxHeads, tail = h > kMaxHeads;
  const int hw =
      tail ? h - kMaxHeads - 1 : h; // head index of the arena's partials and counter words
  uint8_t *arena = tail ? c.tail_arena : c.arena;
  // the layer inputs of the task first (independent of this call's PROJ): gamma, the token's
  // position and its rope row
  const __nv_bfloat16 *gamma = is_k ? am.k_gamma : (tail ? c.ir->q_gamma : am.q_gamma);
  const uint4 gg = __ldg(reinterpret_cast<const uint4 *>(gamma) + lane);
  float rcs[8], rsn[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    rcs[i] = rsn[i] = 0.f; // lanes >= 8: not used (their o is n)
  if (lane < 8) {
    const float *rope = am.rope + size_t(am.positions[tok]) * kR;
    const int d0 = (lane & 3) * 8;
    // the lane's 8 cos / 8 sin values by four 16-B loads (32-B aligned offsets of the 64-float
    // row)
    const float4 c0 = __ldg(reinterpret_cast<const float4 *>(rope + d0)),
                 c1 = __ldg(reinterpret_cast<const float4 *>(rope + d0 + 4));
    const float4 s0 = __ldg(reinterpret_cast<const float4 *>(rope + 32 + d0)),
                 s1 = __ldg(reinterpret_cast<const float4 *>(rope + 32 + d0 + 4));
    rcs[0] = c0.x;
    rcs[1] = c0.y;
    rcs[2] = c0.z;
    rcs[3] = c0.w;
    rcs[4] = c1.x;
    rcs[5] = c1.y;
    rcs[6] = c1.z;
    rcs[7] = c1.w;
    rsn[0] = s0.x;
    rsn[1] = s0.y;
    rsn[2] = s0.z;
    rsn[3] = s0.w;
    rsn[4] = s1.x;
    rsn[5] = s1.y;
    rsn[6] = s1.z;
    rsn[7] = s1.w;
  }
  // the (pass, head) word's readiness from the CTA's poller (pass 0: every call of the instance has
  // N <= 128): every lane's wait on the head's mbarrier (acquire, CTA scope; the whole warp, no
  // single-lane wait in a divergent branch) observes the poller's arrival (release, CTA scope),
  // which follows the poller's acquire of the PROJ arrivals, so it orders the lane's own partial
  // loads after them; the warp barrier then reconverges the warp
  static_assert(tp7m_policy::kNMax <= ug::kPassTokens,
                "one PROJ pass: the poller watches the pass-0 lines");
  mbar_wait(smem_u32(&g_tp7m_qk_bar[h]), 0u);
  __syncwarp();
  const int half = lane >> 4, row0 = 8 * (lane & 15);
  // the K split partials, every load issued before the first add (main: 4 splits, tail: 14); the
  // sum in split order (((s0 + s1) + s2) + ..), as the single-request package's
  float v[8];
  static_assert(ug::kQkMainKSplits == 4 && ug::kQkTailKSplits == 14,
                "main: one batch of 4 splits, tail: one of 14");
  // the partials are FP32 (the PROJ units' EpiStoreF32: a unit's 128 rows in its 512-B slot): the
  // lane's 8 rows are one 32-B load per split (ld_cg_f32x8)
  const auto part = [&](int ks) -> const float * {
    const size_t off = tail ? arena::qk_part_tail_off(tok, hw, ks, half)
                            : arena::qk_part_unit_off(tok, hw, ks, half);
    return reinterpret_cast<const float *>(arena + off + size_t(row0) * 4);
  };
  // a split's adds as packed pairs (each element the same add as __fadd_rn; split order kept)
  const auto add_split = [&](int ks, const float(&w)[8]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      if (ks == 0) {
        v[2 * k] = w[2 * k];
        v[2 * k + 1] = w[2 * k + 1];
      } else {
        add2_rn(v[2 * k], v[2 * k + 1], w[2 * k], w[2 * k + 1], v[2 * k], v[2 * k + 1]);
      }
    }
  };
  if (!tail) {
    float p[ug::kQkMainKSplits][8];
#pragma unroll
    for (int ks = 0; ks < ug::kQkMainKSplits; ++ks)
      ld_cg_f32x8(part(ks), p[ks]);
#pragma unroll
    for (int ks = 0; ks < ug::kQkMainKSplits; ++ks)
      add_split(ks, p[ks]);
  } else { // every load of the 14 splits issued before the first add (one L2 round trip), the sum
           // in split order
    float p[ug::kQkTailKSplits][8];
#pragma unroll
    for (int ks = 0; ks < ug::kQkTailKSplits; ++ks)
      ld_cg_f32x8(part(ks), p[ks]);
#pragma unroll
    for (int ks = 0; ks < ug::kQkTailKSplits; ++ks)
      add_split(ks, p[ks]);
  }
  const uint4 raw = make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                               pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
  const float rs = gemma_rs_mean(torch_mean32(raw, lane), kRmsNormEps);
  float n[8], o[8];
  {
    const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
    // the Gemma norm on value pairs: (z rs)(1 + g) per element (FP32, RN), one RN pack to BF16 for
    // both
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float t0, t1, w0, w1, m0, m1;
      mul2_rn(bf16_lo(rw[k]), bf16_hi(rw[k]), rs, rs, t0, t1);
      add2_rn(1.f, 1.f, bf16_lo(gw[k]), bf16_hi(gw[k]), w0, w1);
      mul2_rn(t0, t1, w0, w1, m0, m1);
      const uint32_t nb = pack_bf16x2(m0, m1);
      n[2 * k] = bf16_lo(nb);
      n[2 * k + 1] = bf16_hi(nb);
    }
  }
  // the rope partner's values by full-warp shuffles (width 8, every lane), then the rope on lanes
  // 0 .. 7 (lanes >= 8 keep n) in one branch-free packed form, o = RN_bf16(n c + other s'):
  // s' = -sn on lanes 0 .. 3 (a c - b s with a = n: exact negation, fadd(x, -y) = fsub(x, y)), sn
  // on lanes 4 .. 7 (a s + b c with a = other: fadd commutes): the values of the scalar RoPE pair
  // (a c - b s, a s + b c), each rounded to BF16
  {
    const bool lo4 = (lane & 4) == 0;
    const int partner = lo4 ? lane + 4 : lane - 4;
    float other[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      other[i] = __shfl_sync(kFull, n[i], partner, 8);
    const bool roped = lane < 8;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float s0 = lo4 ? -rsn[2 * k] : rsn[2 * k], s1 = lo4 ? -rsn[2 * k + 1] : rsn[2 * k + 1];
      float t0, t1, u0, u1, r0, r1;
      mul2_rn(n[2 * k], n[2 * k + 1], rcs[2 * k], rcs[2 * k + 1], t0, t1);
      mul2_rn(other[2 * k], other[2 * k + 1], s0, s1, u0, u1);
      add2_rn(t0, t1, u0, u1, r0, r1);
      const uint32_t rb = pack_bf16x2(r0, r1);
      o[2 * k] = roped ? bf16_lo(rb) : n[2 * k];
      o[2 * k + 1] = roped ? bf16_hi(rb) : n[2 * k + 1];
    }
  }
  const uint32_t qlo =
      e4m3x4_from_f32(o[0], o[1], o[2], o[3]); // the same codes as two e4m3x2_from_f32 pairs
  const uint32_t qhi = e4m3x4_from_f32(o[4], o[5], o[6], o[7]);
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

// Jobs (task k, token j) = w = 8 k + j, (17 + ta) B x 8 of them (numerics-neutral: a job's result
// is its own). Warps 8..10 (the ITEM producer group) set up ITEM meanwhile (phase_item_plan) and
// warp 11 is the CTA's poller, so the jobs run on the eight warps 0..7
// (kRound = 148 x 8 = 1,184 job slots per round), placed by qk_job_at below: the ovf = max(0, jobs
// - kRound) overflow jobs (B = 8: 1,280 jobs with ta = 3, ovf = 96; 1,344 with ta = 4, ovf = 160 <=
// 24 x 8 slots; none at B <= 7) are the FIRST jobs of the order, w = 0 .. ovf - 1: the first
// 3 qk_item_lo of them run on the producer warps of the CTAs below the static items (qk_prod_job
// below), the rest as the round-0 (first) job of warp jw on the 24 overflow CTAs 48 .. 55 and
// 120 .. 135 (qk_ovf_rank q = 0 .. 23, job 3 qk_item_lo + q + 24 jw: CTAs with a single main PROJ
// unit and no NORM task at any N of the instance, static_assert below); every other job w >= ovf
// runs as the round-1 job of the slot s = jobs - 1 - w (qk_slot below: the CTAs without a static
// item first). So an overflow CTA's warp runs at most two jobs (its round-0 job of an early head
// first), every other warp at most one. The task order (numerics-neutral): head-major, task k =
// (order of head h) B + b, the main heads 0 .. kLateHeads - 1 last. kLateHeads = 6: on a rank with
// three tail heads (ta = 3) their PROJ main units run on the CTAs 0 .. 47 that also run a tail unit
// first (the last Q^T rows of every token); with ta = 2 only CTAs 0 .. 19 (heads 0 .. 2) do, and
// the order keeps all six last there too, not a per-ta count (3 at ta = 2): the ranks are coupled
// through the OPROJ / OWNER records, so the order is one policy for every rank. Each job waits for
// its own head's PROJ arrivals only (the poller warp's per-head mbarrier).
constexpr int kLateHeads = 6;
__device__ __forceinline__ int qk_task_head(int k, int n_requests, int heads) {
  const int ho = k / n_requests;
  return ho < heads - kLateHeads ? ho + kLateHeads : ho - (heads - kLateHeads);
}
__device__ __forceinline__ int qk_task_request(int k, int n_requests) {
  return k - (k / n_requests) * n_requests;
}
// the overflow CTAs' rank q (0 .. 23: CTAs 48 .. 55, 120 .. 135), -1 for the other CTAs
__device__ __forceinline__ int qk_ovf_rank(int cta) {
  return cta >= 48 && cta < 56 ? cta - 48 : cta >= 120 && cta < 136 ? cta - 112 : -1;
}
static_assert(tp7m_policy::kNormCta0 + tp7m_policy::kNMax <= 120 && tp7m_policy::kNormCta0 >= 56 &&
                  (kMaxHeads + 1 + kTailMaxHeads) * tp7m_policy::kNMax - kGrid * kConsumerWarps <=
                      24 * kConsumerWarps,
              "overflow CTAs");
// The round-1 jobs in reverse order w = jobs - 1 - s over the slots s, which fill the CTAs without
// a static item first (rank q < kGrid - N G: slot s = q + (kGrid - N G) jw), then the static items'
// CTAs qk_item_lo .. + N G - 1 (slot s = 8 (kGrid - N G) + (cta - qk_item_lo) + N G jw): the task
// order's last jobs, the late heads 0 .. 5, run on the CTAs without an item, and an item CTA's
// warps carry the call's earliest heads only (B 5 / 6: every late-head job on the item-free CTAs),
// so the item's own QKFIN jobs end before the late heads' Q8 records it polls exist. A permutation
// of the kGrid x 8 slots (numerics-neutral: a job's result is its own).
__host__ __device__ constexpr int qk_item_lo(int n) {
  return kGrid - tp7m_policy::item_shift(n) - n * tp7m_policy::item_segments(n);
}
__host__ __device__ constexpr int qk_slot(int cta, int jw, int n) {
  const int dn = n * tp7m_policy::item_segments(n), nn = kGrid - dn, t = cta - qk_item_lo(n);
  return t >= 0 && t < dn ? kConsumerWarps * nn + t + dn * jw : (t < 0 ? cta : cta - dn) + nn * jw;
}
// The first overflow jobs w < 3 qk_item_lo(n) run on the producer warps 8 .. 10 of the CTAs below
// the static items (cta < qk_item_lo: no static item to plan there, so those warps have no other
// QKFIN work): job w = 3 cta + (warp - 8) (qk_prod_job); the overflow CTAs' round-0 jobs take the
// rest, w = 3 qk_item_lo + q + 24 jw. Numerics-neutral (a job's result is its own); only a call
// with more jobs than the kGrid x 8 consumer warps has overflow jobs (B 8 in this instance).
__device__ __forceinline__ int qk_prod_job(int cta, int pw, int jobs, int n) {
  constexpr int kRound = kGrid * kConsumerWarps;
  const int ovf = jobs > kRound ? jobs - kRound : 0;
  const int w = 3 * cta + pw;
  return cta < qk_item_lo(n) && w < ovf ? w : -1;
}
__device__ __forceinline__ int qk_job_at(int cta, int jw, int r, int jobs, int n) {
  constexpr int kRound = kGrid * kConsumerWarps;
  const int ovf = jobs > kRound ? jobs - kRound : 0;
  if (r == 0) {
    const int q = qk_ovf_rank(cta), i = 3 * qk_item_lo(n) + q + 24 * jw;
    return q >= 0 && i < ovf ? i : -1;
  }
  const int w = jobs - 1 - qk_slot(cta, jw, n); // the last jobs (the late heads) on the first slots
  return w >= ovf ? w : -1;
}
constexpr bool qk_slots_permute() {
  for (int n = tp7m_policy::kNMin; n <= tp7m_policy::kNMax; n += kTokensPerRequest) {
    const int m = n * tp7m_policy::item_segments(n);
    for (int k = 0; k < m; ++k) // the static items fill [qk_item_lo, + N G)
      if (tp7m_policy::static_item_cta(n, k) < qk_item_lo(n) ||
          tp7m_policy::static_item_cta(n, k) >= qk_item_lo(n) + m)
        return false;
    bool hit[kGrid * kConsumerWarps] = {};
    for (int c = 0; c < kGrid; ++c)
      for (int w = 0; w < kConsumerWarps; ++w) {
        const int q = qk_slot(c, w, n);
        if (q < 0 || q >= kGrid * kConsumerWarps || hit[q])
          return false;
        hit[q] = true;
      }
  }
  return true;
}
static_assert(qk_slots_permute(),
              "the round-1 job slots are a permutation of the CTAs' job warps at every N");
template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c) {
  constexpr int kPlanWarp0 = kConsumerWarps, kPlanWarps = 3,
                kJobWarps = kConsumerWarps; // warps 0..7 run the jobs
  const int heads = kMaxHeads + 1 + c.ir->active_heads;
  const int jobs = heads * c.shape.n_requests * kTokensPerRequest;
  const bool prod = c.warp >= kPlanWarp0 && c.warp < kPlanWarp0 + kPlanWarps;
  if (prod) {
    phase_item_plan(c);
    // a CTA below the static items (no static item) runs its producer warps' overflow jobs
    // (qk_prod_job) through the job loop below (one instance of the job code)
    if (qk_prod_job(c.cta, c.warp - kPlanWarp0, jobs, c.shape.n_tokens) < 0)
      return;
  }
  const int jw = c.warp; // a job warp: 0..7, or 8..10 for the overflow jobs above (not warp 11)
  // The CTA's poller warp (warp 11): lane l watches head bit l (lanes 0 .. 16: the main arena's
  // pass-0 PROJ words of heads 0..16; lanes 17 .. 20: the tail arena's words of tail heads 0..3)
  // when a job of the CTA needs that head. Each round the watching lanes load their words with one
  // warp instruction (one coalesced L2 request per line, so the line's slice serves one request per
  // CTA and round trip instead of one per job warp); a lane that observed its target executes its
  // acquire fence and arrives once on the head's mbarrier (g_tp7m_qk_bar, ia_tp7m_body.cuh: release
  // to the head's job warps, which wait there). Liveness: the poller waits only for PROJ arrivals
  // (every unit of the call arrives once, none waits for QKFIN); each job waits only for its head's
  // arrival, made for every head of the CTA's jobs; warp 11 runs no job (it returns once every
  // watched head arrived).
  if (c.warp == kBlock / 32 - 1) {
    const int l = c.lane;
    // The heads to watch. On a CTA with a static item the poller watches every head of the call, so
    // this warp reaches the QKFIN -> ITEM barrier (phase_boundary_item_split, bar.sync with warps
    // 0 .. 7) only once every head's PROJ units arrived: the item's Q8 record polls (WG0 / WG1,
    // item_q8_poll) then start when the records can exist and do not re-poll L2 every round trip
    // during the PROJ tail. Every other CTA watches the heads of its own jobs, the 2 x 8 job slots
    // of warps 0 .. 7 (qk_job_at) and the producer warps' overflow jobs (qk_prod_job): lane l
    // evaluates slot l (job warp l & 7, round l >> 3 for l < 16; producer warp l - 16 for l < 19)
    // and the warp ORs the slots' head bits (the union over all 19 slots). Liveness: every PROJ
    // unit of the call arrives once and waits for no QKFIN or ITEM work; a head barrier without a
    // job waiter is simply never waited
    static_assert(2 * kConsumerWarps + kPlanWarps <= 32 && kConsumerWarps == 8,
                  "one job slot per poller lane");
    uint32_t need;
    if (tp7m_policy::static_item_of_cta(c.shape.n_tokens, c.cta) >= 0) {
      need = (1u << heads) - 1u;
    } else {
      int w = -1;
      if (l < 2 * kConsumerWarps)
        w = qk_job_at(c.cta, l & (kConsumerWarps - 1), l >> 3, jobs, c.shape.n_tokens);
      else if (l < 2 * kConsumerWarps + kPlanWarps)
        w = qk_prod_job(c.cta, l - 2 * kConsumerWarps, jobs, c.shape.n_tokens);
      need = __reduce_or_sync(
          0xffffffffu,
          w >= 0 ? 1u << qk_task_head(w / kTokensPerRequest, c.shape.n_requests, heads) : 0u);
    }
    static_assert(kMaxHeads + 1 + kTailMaxHeads <= 32 &&
                      kQkReadyBars == kMaxHeads + 1 + kTailMaxHeads,
                  "one poller lane per head bit");
    const bool main_l = l <= kMaxHeads;
    const uint32_t *wp = main_l ? Counter::at(c.arena, c.shape.n_requests, kCntProjUnit).word + l
                                : Counter::at(c.tail_arena, c.shape.n_requests, kCntProjUnit).word +
                                      (l - kMaxHeads - 1);
    const uint32_t tgt =
        main_l ? counter_target(proj_unit_arrivals(unit_geom::kQkMainKSplits), c.use)
               : counter_target(proj_unit_arrivals(unit_geom::kQkTailKSplits), c.tail_use);
    bool watch = l < kQkReadyBars && ((need >> l) & 1u) != 0u;
    while (__any_sync(0xffffffffu, watch)) {
      if (watch && counter_reached(ld_relaxed_gpu(wp), tgt)) {
        fence_acquire_gpu(); // with the observing load: the acquire of the head's arrivals
        mbar_arrive(smem_u32(&g_tp7m_qk_bar[l])); // release (CTA scope) to the head's job warps
        watch = false;
      }
    }
    return;
  }
  static_assert(kJobWarps == kPlanWarp0, "the job warps are the consumer warps 0..7");
#pragma unroll 1
  for (int r = 0; r < 2; ++r) {
    const int w =
        prod ? (r == 0 ? qk_prod_job(c.cta, c.warp - kPlanWarp0, jobs, c.shape.n_tokens) : -1)
             : qk_job_at(c.cta, jw, r, jobs, c.shape.n_tokens);
    if (w < 0)
      continue;
    const int k = w / kTokensPerRequest;
    qkfin::task(c, qk_task_request(k, c.shape.n_requests),
                qk_task_head(k, c.shape.n_requests, heads), w % kTokensPerRequest);
  }
}

} // namespace tp7m
} // namespace m3ia
