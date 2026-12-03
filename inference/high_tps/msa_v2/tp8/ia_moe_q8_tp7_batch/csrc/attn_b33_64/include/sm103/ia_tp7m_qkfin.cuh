#pragma once
// QKFIN phase of the layer kernel (ranks 1..7): the Q / K head rows of the call's tokens from the
// PROJ partials. Tasks (head h, request b), (17 + ta) B per call (ia_tp7m_policy.h): h < 16 the
// main Q heads, h = 16 the K head, h = 17 + t the tail Q heads (t < ta = the tail arguments'
// active_heads); task k = (b = k / heads, h = k % heads) on the CTA of task column k mod kGrid
// (tp7m_policy::qkfin_col: columns 0..11 on the tail-only CTAs 136..147, then the main-only CTAs
// S..135, the last S columns on CTAs 0..S - 1, S = qkfin_col_shift(ta)); its (task, token j) units
// are claimed in pairs from the CTA's counter g_tp7m_qkfin_next by the warp that runs them
// (phase_qkfin_spread, after the PROJ phase boundary, in the claim order g_tp7m_qk_perm); lane l
// holds dims 4 l .. 4 l + 3 of each 128-dim half (rows 4 l .. 4 l + 3 of the head's two PROJ
// tiles: the torch reduce's 4-element vectors l and l + 32, below). Readiness: the (pass, head)
// word of the PROJ line (main arena for h <= 16: >= 8 x use; tail arena for the tail heads: >= 28 x
// the tail use count), acquired by every lane; the FP32 partials are other CTAs' generic stores,
// read at L2. Arithmetic (the single-request package's op_qkfin): the K splits summed in split
// order in FP32 (((s0 + s1) + s2) + ..), rounded to BF16;
// the Gemma RMS norm over the 256 dims (the torch reduce with 32 lanes: lane L sums the squares of
// the 4-element vectors L and L + 32; the order torch uses for 16 or more rows) with q_gamma (Q
// heads) or k_gamma (the K head), each value rounded to BF16; RoPE on dims 0..63 (pairs (d, d +
// 32), d < 32, cos / sin = rope[pos][d] / rope[pos][32 + d], pos = positions[token]), rounded to
// BF16; E4M3 (satfinite) of the 256 values. Outputs (16-B records: record r = E4M3 dims 8 r ..
// 8 r + 7 in words 0..1, word 2 = 0, word 3 = the arena's call epoch; record_lane):
//   Q heads  the Q8 records of global head 16 rank + h (main arena) or 16 rank + t (tail arena) at
//            qag_off(tok, head, r);
//   K head the K8 record at the main arena's k8_rec_off(tok, r), and the 8 bytes at the token's row
//            of request b's paged K pool (MegaArgs::cache, row past(b) + j; the kernel traps when
//            the row's block-table entry is not a page, the host's precondition); the items of this
//            call read the step's rows from the K8 records only, never from the pages.
#include "ia_tp7m_body.cuh"
#include "ia_tp7m_oproj_plan.h"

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

// The torch mean of the squares of the warp's 256 BF16 values, 32 torch lanes: lane l's raw holds
// torch lane l's two 4-element vectors l and l + 32 (dims 4 l .. 4 l + 3 in x, y and 128 + 4 l ..
// 128 + 4 l + 3 in z, w: the lane's partial rows, task_prep).
__device__ __forceinline__ float torch_mean32(uint4 raw, int lane) {
  const uint32_t ap = raw.x, aq = raw.y, bp = raw.z, bq = raw.w;
  const float av[4] = {bf16_lo(ap), bf16_hi(ap), bf16_lo(aq), bf16_hi(aq)};
  const float bv[4] = {bf16_lo(bp), bf16_hi(bp), bf16_lo(bq), bf16_hi(bq)};
  // (0 + a^2) + b^2: a square is +0, positive, +Inf or NaN, so 0 + a^2 == a^2 bitwise; two elements
  // per f32x2 instruction (each element the scalar __fmul_rn / __fadd_rn value)
  const uint64_t a01 = fx2(av[0], av[1]), a23 = fx2(av[2], av[3]), b01 = fx2(bv[0], bv[1]),
                 b23 = fx2(bv[2], bv[3]);
  const uint64_t x01 = fx2_add(fx2_mul(a01, a01), fx2_mul(b01, b01)),
                 x23 = fx2_add(fx2_mul(a23, a23), fx2_mul(b23, b23));
  return torch_tree_mean<kD>(
      __fadd_rn(__fadd_rn(__fadd_rn(fx2_lo(x01), fx2_hi(x01)), fx2_lo(x23)), fx2_hi(x23)), lane);
}

// One warp: token tok = 8 b + j of task (h, b), in three steps:
//   prep    the call's inputs (gamma, the token's rope row, the K head's pool row) and the gate
//           word (task_prep, task_prep_next);
//   first   after the caller's PROJ gate (the (pass, head) word reached, acquired by every lane):
//           the loads of the first kFirstSplits partials (L2) (task_first);
//   finish  the remaining partials, the split-order sum (((s0 + s1) + s2) + ..), norm, rope, E4M3,
//           the stores (task_finish_pair: the two units of a pair in lockstep).
constexpr int kFirstSplits = 4;
constexpr int kRestBatch = 5;
static_assert(
    ug::kQkMainKSplits == kFirstSplits && (ug::kQkTailKSplits - kFirstSplits) % kRestBatch == 0,
    "split batches: the main heads' four splits at once, the tail heads' rest in batches");
struct TaskState {
  int b, tok, hw, splits;
  bool is_k, tail;
  uint8_t *arena;
  uint4 gg;
  float4 rc, rsn; // lanes 0..15: the cos / sin values of the lane's four rotary dims (prep_rope)
  uint8_t *krow;
  bool kbad;
  const uint32_t *word;
  uint32_t target;
  // the lane's K split 0 rows 4 l .. 4 l + 3 of half 0 (half 1's kPartHalfVecs float4 further;
  // part_ptr: split ks at + 1,024 ks)
  const uint8_t *pbase;
  float4 pa[2 * kFirstSplits]; // the first splits' eight FP32 partials of the lane (two per split)
};
// The CTA's QKFIN unit table: unit v = 8 pos + j (claim position pos of the claim order: the CTA's
// task i = qk_task_at(pos), k = qkfin_col(cta, ta) + kGrid i; token j) holds the rope row of the
// token's position and, for the K head, the token's pool row index slot x 16 + pos % 16 (pos = past
// + j; negative exactly when the block-table entry is not a page). Written at the start of PROJ by
// the PROJ-time QKFIN workers (consumer warps 4..7: worker thread t = 32 (warp - 4) + lane fills
// units t, t + kQkPqThreads, ...; qkfin_preload: warp 7's threads 96..127 lie past kQkMaxUnits and
// fill none), read by the QKFIN units after it.
constexpr int kQkMaxTasks =
    ((kMaxHeads + 1 + kTailMaxHeads) * (tp7m_policy::kNMax / kTokensPerRequest) + kGrid - 1) /
    kGrid;
constexpr int kQkMaxUnits = kQkMaxTasks * kTokensPerRequest;
static_assert(
    kQkMaxTasks <= 32 && kQkMaxUnits <= 80 && kTokensPerRequest % 2 == 0,
    "a CTA's tasks fit one per lane; the unit table holds 80 units; a unit pair lies in one task");
} // namespace qkfin
__shared__ const float *g_tp7m_qk_rope[qkfin::kQkMaxUnits];
__shared__ int64_t g_tp7m_qk_krow[qkfin::kQkMaxUnits];
namespace qkfin {
// The output record (eight E4M3 dims) lane l writes: lanes 2 m and 2 m + 1 hold dims 8 m .. 8 m + 7
// of each half, so the even lane writes record m (half 0) and the odd lane record m + 16 (half 1).
__device__ __forceinline__ int record_lane(int lane) { return (lane >> 1) + 16 * (lane & 1); }

// Lanes 0..15: the cos / sin values of rotary dims d = 4 (l % 8) .. + 3 (rope[pos][d],
// rope[pos][32 + d]) of unit v's rope row as 16-B loads (a rope row is 256 B, 16-B aligned).
__device__ __forceinline__ void prep_rope(TaskState &t, int v, int lane) {
  if (lane < 16) {
    const float4 *row = reinterpret_cast<const float4 *>(g_tp7m_qk_rope[v]);
    t.rc = __ldg(row + (lane & 7));
    t.rsn = __ldg(row + 8 + (lane & 7));
  }
}

template <class Ctx_>
__device__ __forceinline__ void task_prep(const Ctx_ &c, int b, int h, TaskState &t, int j, int v) {
  const MegaArgs &am = *c.ix;
  const int lane = c.lane;
  t.b = b;
  t.tok = kTokensPerRequest * b + j;
  const int pass = t.tok / ug::kPassTokens;
  t.is_k = h == kMaxHeads;
  t.tail = h > kMaxHeads;
  t.hw = t.tail ? h - kMaxHeads - 1 : h; // head index of the arena's partials and counter words
  t.arena = t.tail ? c.tail_arena : c.arena;
  t.splits = t.tail ? ug::kQkTailKSplits : ug::kQkMainKSplits;
  // inputs of the call (never written during it), loaded before the PROJ gate: gamma (the lane's
  // dims, as two 8-B loads), the token's rope row
  const __nv_bfloat16 *gamma = t.is_k ? am.k_gamma : (t.tail ? c.ir->q_gamma : am.q_gamma);
  const uint2 *g4 = reinterpret_cast<const uint2 *>(gamma);
  const uint2 lo = __ldg(g4 + lane), hi = __ldg(g4 + 32 + lane);
  t.gg = make_uint4(lo.x, lo.y, hi.x, hi.y);
  prep_rope(t, v, lane);
  // the K head's pool row (request table and block table: inputs of the call; unit table)
  t.krow = nullptr;
  t.kbad = false;
  if (t.is_k) {
    const int64_t row = g_tp7m_qk_krow[v];
    t.kbad = row < 0;
    t.krow = am.cache + size_t(row) * kCacheRowBytes + record_lane(lane) * 8;
  }
  t.word = Counter::at(t.arena, c.shape.n_requests, kCntProjUnit + pass).word + t.hw;
  t.target = counter_target(proj_unit_arrivals(t.splits), t.tail ? c.tail_use : c.use);
  // the lane's split-0 address of the unit's partial block (half 0, rows 4 l ..)
  const size_t off = t.tail ? arena::qk_part_tail_off(t.tok, t.hw, 0, 0)
                            : arena::qk_part_unit_off(t.tok, t.hw, 0, 0);
  t.pbase = t.arena + off + size_t(lane) * sizeof(float4);
}
// the pair's second unit (token j + 1 of the same task, unit v + 1): task_prep's values for it from
// the first unit's -- the same head, arena, split count, gamma and (pass, head) word (a request's
// eight tokens lie in one 128-token pass) -- and its own token, partial block (one token's
// kQkPartTok bytes further in both arenas), rope values and K pool row (the unit table): the same
// values task_prep forms
template <class Ctx_>
__device__ __forceinline__ void task_prep_next(const Ctx_ &c, const TaskState &t0, TaskState &t,
                                               int v) {
  const int lane = c.lane;
  t = t0;
  t.tok = t0.tok + 1;
  t.pbase = t0.pbase + arena::kQkPartTok;
  prep_rope(t, v, lane);
  if (t.is_k) {
    const int64_t row = g_tp7m_qk_krow[v];
    t.kbad = row < 0;
    t.krow = c.ix->cache + size_t(row) * kCacheRowBytes + record_lane(lane) * 8;
  }
}
static_assert(arena::qk_part_unit_off(5, 3, 1, 1) + arena::kQkPartTok ==
                      arena::qk_part_unit_off(6, 3, 1, 1) &&
                  arena::qk_part_tail_off(5, 2, 7, 0) + arena::kQkPartTok ==
                      arena::qk_part_tail_off(6, 2, 7, 0) &&
                  kTokensPerRequest % 2 == 0 && unit_geom::kPassTokens % kTokensPerRequest == 0,
              "the next token's partial block one kQkPartTok further in both arenas; a pair's "
              "tokens in one pass");
// the partial block (ks, half) holds the 128 rows as FP32 partials, 512 B (ia_tp7m_proj.cuh's
// stores: attn::unit::EpiStoreF32): the lane's eight rows are two 16-B loads, rows 4 l .. 4 l + 3
// of half 0 and of half 1 (kPartHalfVecs float4 = 512 B apart), from the unit's split-0 address
// formed once in task_prep: the (K split, half) blocks of a (token, head) are 512 B apart in (ks,
// half) order in both arenas, so split ks lies 1,024 ks bytes after split 0 (static_assert): the
// same addresses as the per-split offset arithmetic, formed once per unit
constexpr uint32_t kPartSplitBytes = 2u * uint32_t(ug::kTileRows) * 4u;
constexpr int kPartHalfVecs = ug::kTileRows * 4 / 16; // half 1's rows after half 0's, in float4
static_assert(arena::qk_part_unit_off(3, 5, 2, 1) - arena::qk_part_unit_off(3, 5, 0, 1) ==
                      2u * kPartSplitBytes &&
                  arena::qk_part_tail_off(3, 2, 9, 0) - arena::qk_part_tail_off(3, 2, 0, 0) ==
                      9u * kPartSplitBytes,
              "the K splits of a (token, head, half) at a 1,024-B stride in both arenas");
static_assert(arena::qk_part_unit_off(3, 5, 2, 1) - arena::qk_part_unit_off(3, 5, 2, 0) ==
                      size_t(kPartHalfVecs) * 16 &&
                  arena::qk_part_tail_off(3, 2, 9, 1) - arena::qk_part_tail_off(3, 2, 9, 0) ==
                      size_t(kPartHalfVecs) * 16,
              "half 1 of a (token, head, K split) 512 B after half 0 in both arenas");
__device__ __forceinline__ const float4 *part_ptr(const TaskState &t, int ks) {
  return reinterpret_cast<const float4 *>(t.pbase + size_t(ks) * kPartSplitBytes);
}
// One split's eight FP32 partials (two float4) added to the lane's four FP32 pair sums in split
// order (first: they start the sums): two rows per add.rn.f32x2, each element the scalar __fadd_rn
// of the sum and the partial
__device__ __forceinline__ void split_add(uint64_t (&v2)[4], const float4 &w0, const float4 &w1,
                                          bool first) {
  const uint64_t w[4] = {fx2(w0.x, w0.y), fx2(w0.z, w0.w), fx2(w1.x, w1.y), fx2(w1.z, w1.w)};
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v2[i] = first ? w[i] : fx2_add(v2[i], w[i]);
}
// The first partials of a task whose gate the caller acquired.
__device__ __forceinline__ void task_first(TaskState &t) {
#pragma unroll
  for (int q = 0; q < kFirstSplits; ++q) {
    const float4 *p = part_ptr(t, q);
    t.pa[2 * q] = __ldcg(p);
    t.pa[2 * q + 1] = __ldcg(p + kPartHalfVecs);
  }
}
// The finish of a unit pair (v, v + 1: tokens j, j + 1 of one task, so the same head, arena, split
// count and gate) in lockstep: each step of a unit's finish for both units before the next step, so
// the two dependent chains (the sums, the shuffle trees of the torch mean, gemma, rope) overlap;
// each unit's operations, their order and its stores are those of a single unit.
__device__ __forceinline__ void pair_sum_first(const TaskState &t, uint64_t (&v2)[4]) {
#pragma unroll
  for (int q = 0; q < kFirstSplits; ++q)
    split_add(v2, t.pa[2 * q], t.pa[2 * q + 1], q == 0);
}
__device__ __forceinline__ uint4 pair_raw(const uint64_t (&v2)[4]) {
  return make_uint4(
      pack_bf16x2(fx2_lo(v2[0]), fx2_hi(v2[0])), pack_bf16x2(fx2_lo(v2[1]), fx2_hi(v2[1])),
      pack_bf16x2(fx2_lo(v2[2]), fx2_hi(v2[2])), pack_bf16x2(fx2_lo(v2[3]), fx2_hi(v2[3])));
}
__device__ __forceinline__ void pair_gemma(uint4 raw, uint4 gg, float rs, uint32_t (&n)[4]) {
  const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
  const uint64_t rs2 = fx2(rs, rs), one2 = fx2(1.f, 1.f);
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const uint64_t y2 = fx2_mul(fx2_mul(fx2(bf16_lo(rw[k]), bf16_hi(rw[k])), rs2),
                                fx2_add(one2, fx2(bf16_lo(gw[k]), bf16_hi(gw[k]))));
    n[k] = pack_bf16x2(fx2_lo(y2), fx2_hi(y2));
  }
}
// Lanes 0..15 only (the caller's branch): their half-0 values n[0], n[1] are the 64 rotary dims
// (lane l: dims 4 l .. 4 l + 3); the partner dim d ^ 32 lies in lane l ^ 8 (one xor shuffle over
// the 16 lanes); lanes 0..7 x cos - x' sin, lanes 8..15 x' sin + x cos, rounded to BF16.
__device__ __forceinline__ void pair_rope(const TaskState &t, uint32_t (&n)[4], int lane) {
  const float cosv[4] = {t.rc.x, t.rc.y, t.rc.z, t.rc.w};
  const float sinv[4] = {t.rsn.x, t.rsn.y, t.rsn.z, t.rsn.w};
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const uint32_t r = __shfl_xor_sync(0x0000ffffu, n[k], 8, 16);
    const uint64_t own = fx2(bf16_lo(n[k]), bf16_hi(n[k])), other = fx2(bf16_lo(r), bf16_hi(r));
    const uint64_t x = fx2_mul(own, fx2(cosv[2 * k], cosv[2 * k + 1]));
    const uint64_t y = fx2_mul(other, fx2(sinv[2 * k], sinv[2 * k + 1]));
    const uint64_t rotated = lane < 8 ? fx2_sub(x, y) : fx2_add(y, x);
    n[k] = pack_bf16x2(fx2_lo(rotated), fx2_hi(rotated));
  }
}
// E4M3 (satfinite) of the lane's eight BF16 values (lo: its half-0 dims, hi: its half-1 dims),
// then one exchange with the adjacent lane: the even lane writes the half-0 record of the two
// lanes (its lo, then the odd lane's), the odd lane the half-1 record (the even lane's hi, then its
// own): record record_lane(l), one 16-B store per record.
template <class Ctx_>
__device__ __forceinline__ void pair_store(const Ctx_ &c, const TaskState &t,
                                           const uint32_t (&n)[4]) {
  const MegaArgs &am = *c.ix;
  const uint32_t lo = e4m3x2_from_bf16x2(n[0]) | (e4m3x2_from_bf16x2(n[1]) << 16);
  const uint32_t hi = e4m3x2_from_bf16x2(n[2]) | (e4m3x2_from_bf16x2(n[3]) << 16);
  const bool odd = (c.lane & 1) != 0;
  const uint32_t from_adjacent = __shfl_xor_sync(kFull, odd ? lo : hi, 1);
  const uint32_t qlo = odd ? from_adjacent : lo, qhi = odd ? hi : from_adjacent;
  const int rec = record_lane(c.lane);
  if (t.is_k) {
    st_rec_gpu(c.arena + arena::k8_rec_off(t.tok, rec), qlo, qhi, 0u, c.epoch);
    // The request's page of the row must be allocated (request_table.h: every page of a position
    // below past + 8): an unallocated block-table entry (-1) would put the row before the pool, so
    // the kernel stops instead.
    if (t.kbad)
      __trap();
    *reinterpret_cast<uint2 *>(t.krow) = make_uint2(qlo, qhi);
  } else {
    st_rec_gpu(t.arena + arena::qag_off(t.tok, head_base_of_rank(am.rank) + t.hw, rec), qlo, qhi,
               0u, t.tail ? c.tail_epoch : c.epoch);
  }
}
template <class Ctx_>
__device__ __forceinline__ void task_finish_pair(const Ctx_ &c, TaskState &t0, TaskState &t1) {
  const int lane = c.lane;
  uint64_t a2[4], b2[4];
  pair_sum_first(t0, a2);
  pair_sum_first(t1, b2);
  // the two units' remaining K-split batches in shared round trips: a pair's units are tokens j, j
  // + 1 of one task (the callers' claims), so they have one head and one split count; batch k of t0
  // and of t1 are loaded together and each unit adds its own in split order (the same per-unit
  // sums, bitwise). A tail-head pair (14 splits) waits 3 L2 round trips instead of 5.
#pragma unroll 1
  for (int k0 = kFirstSplits; k0 < t0.splits; k0 += kRestBatch) {
    float4 pa[2 * kRestBatch], pb[2 * kRestBatch];
#pragma unroll
    for (int q = 0; q < kRestBatch; ++q) {
      const float4 *qa = part_ptr(t0, k0 + q), *qb = part_ptr(t1, k0 + q);
      pa[2 * q] = __ldcg(qa);
      pa[2 * q + 1] = __ldcg(qa + kPartHalfVecs);
      pb[2 * q] = __ldcg(qb);
      pb[2 * q + 1] = __ldcg(qb + kPartHalfVecs);
    }
#pragma unroll
    for (int q = 0; q < kRestBatch; ++q) {
      split_add(a2, pa[2 * q], pa[2 * q + 1], false);
      split_add(b2, pb[2 * q], pb[2 * q + 1], false);
    }
  }
  const uint4 raw0 = pair_raw(a2), raw1 = pair_raw(b2);
  const float rs0 = gemma_rs_mean(torch_mean32(raw0, lane), kRmsNormEps);
  const float rs1 = gemma_rs_mean(torch_mean32(raw1, lane), kRmsNormEps);
  uint32_t n0[4], n1[4];
  pair_gemma(raw0, t0.gg, rs0, n0);
  pair_gemma(raw1, t1.gg, rs1, n1);
  if (lane < 16) {
    pair_rope(t0, n0, lane);
    pair_rope(t1, n1, lane);
  }
  pair_store(c, t0, n0);
  pair_store(c, t1, n1);
}
// The task's PROJ partial block (token t.tok, head t.hw: every K split and half, 128 rows; 4 KiB
// for a main head, 14 KiB for a tail head, contiguous and 128-B aligned; the rows as FP32, 512 B
// per (K split, half) block) has exactly one reader per call, this unit,
// and the next call's PROJ epilogue rewrites every line of it that this call read before any read:
// once every lane of the warp consumed its loads (task_finish_pair's sums; the caller's __syncwarp
// after it), the lines are dropped from L2 (discard.global.L2: no write-back of the dead partials
// to HBM)
constexpr int kPartLinesMain = ug::kQkMainKSplits * 2 * ug::kTileRows * 4 / 128; // 32
constexpr int kPartLinesTail = ug::kQkTailKSplits * 2 * ug::kTileRows * 4 / 128; // 112
static_assert(arena::qk_part_unit_off(1, 1, 0, 0) - arena::qk_part_unit_off(1, 0, 0, 0) ==
                      size_t(kPartLinesMain) * 128 &&
                  arena::qk_part_tail_off(1, 1, 0, 0) - arena::qk_part_tail_off(1, 0, 0, 0) ==
                      size_t(kPartLinesTail) * 128 &&
                  arena::qk_part_unit_off(1, 0, 0, 0) % 128 == 0 &&
                  arena::qk_part_tail_off(1, 0, 0, 0) % 128 == 0 && arena::kQkPartTok % 128 == 0,
              "a task's partial block: whole 128-B lines, contiguous");
// every line of the block: the PROJ epilogue wrote and this unit read the 128 FP32 rows (512 B,
// four 128-B lines) of each (K split, half) block
__device__ __forceinline__ void task_discard(const TaskState &t, int lane) {
  // the block's base from the lane's split-0 address (task_prep: + 16 B per lane)
  const uint8_t *base = t.pbase - size_t(lane) * sizeof(float4);
  const int lines = t.tail ? kPartLinesTail : kPartLinesMain;
#pragma unroll 1
  for (int i = lane; i < lines; i += 32)
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(base + size_t(i) * 128u) : "memory");
}

} // namespace qkfin

// QKFIN of the layer's QKFIN / ITEM overlap on the warps W of the CTA (the consumer warps 0..7, the
// MMA issuer warp 11 and the tile warps 8 / 9 with at most kTileWarpPairs pairs each; not the
// planner warp 10): the CTA's tasks k = qkfin_col(cta, ta) + kGrid i; their (task, token) units v =
// 8 pos + j (claim position pos of the claim order g_tp7m_qk_perm) are claimed in pairs (v, v + 1)
// from g_tp7m_qkfin_next by those warps (a pair's two units in lockstep: task_finish_pair). A
// unit's arithmetic, gates and stores do not depend on the warp that runs it.
__shared__ int g_tp7m_qkfin_next; // the CTA's next unclaimed QKFIN unit (zeroed before the phase's
                                  // CTA barrier)
// Per task of the CTA (i < kQkMaxTasks): 1 once a warp observed the task's PROJ gate reached and
// acquired it (zeroed with g_tp7m_qkfin_next). The observing warp's lane 0 sets it with
// st.release.cta after its lanes' relaxed polls and fence.acquire.gpu; a warp that later claims a
// pair of the same task reads it with ld.acquire.cta on every lane and, when set, skips the gate
// polls: the PROJ writers' partial stores -> (release / acquire, gpu) the observer -> (release /
// acquire, cta) this warp's lanes -> their partial loads (causality order is transitive). Every
// pair of a task polls the same (pass, head) word with the same target (the task's eight tokens lie
// in one 128-token pass).
__shared__ int g_tp7m_qk_gate[qkfin::kQkMaxTasks];
// The claim order of a CTA's QKFIN tasks (no unit is claimed under PROJ): position pos (unit v = 8
// pos + token) runs the CTA's task qk_task_at(pos). Tasks of the requests whose tokens are the
// call's static first items (8 b < kGrid: the first item round, whose Q^T and K8 polls wait for
// them) come first, and inside each of the two groups the K head and the tail heads first (the K
// head's records serve the request's eight items; a tail head's unit sums 14 K splits, three L2
// round trips per unit against one), then the other main heads; ascending task index within each
// class. A permutation of the CTA's tasks (every unit still claimed exactly once), a function of N,
// ta and the CTA alone (the same rule at every N).
__shared__ int g_tp7m_qk_perm[qkfin::kQkMaxTasks];
namespace qkfin {
__device__ __forceinline__ int qk_task_at(int qcol, int heads, int my_tasks, int pos) {
  int cnt = 0;
#pragma unroll 1
  for (int cls = 0; cls < 4; ++cls) {
#pragma unroll 1
    for (int i = 0; i < my_tasks; ++i) {
      const int k = qcol + kGrid * i, h = k % heads, b = k / heads;
      const int ci = (kTokensPerRequest * b < kGrid ? 0 : 2) + (h >= kMaxHeads ? 0 : 1);
      if (ci == cls) {
        if (cnt == pos)
          return i;
        ++cnt;
      }
    }
  }
  return pos;
}
} // namespace qkfin
template <class Ctx_> __device__ void phase_qkfin_spread(const Ctx_ &c) {
  // the eight consumer warps and the MMA issuer warp claim pairs of (task, token) units from the
  // CTA's counter (lane 0's shared-memory atomic, broadcast to the warp): heavier units (the tail
  // heads' 14 K splits) do not leave one warp late; the units' gates, loads, arithmetic and stores
  // do not depend on the claiming warp. The tile warps 8 / 9 claim too, at most kTileWarpPairs
  // pairs each (a fixed cap, below) and within the softmax warps' bound (leave), before their
  // tile loop: their first ITEM work, the first item's panels, then starts after their last claimed
  // pair (the issuer's first QK waits for the first item's Q^T, which these units help complete;
  // the cap keeps the panels' start from moving with N). Their claims wait only for PROJ gates (the
  // epilogues of every CTA's PROJ phase and deferred epilogue), never for an ITEM role, so no wait
  // closes a cycle.
  const bool issuer = c.warp == kBlock / 32 - 1;
  const bool tile_warp = c.warp == kConsumerWarps || c.warp == kConsumerWarps + 1;
  if (!issuer && !tile_warp && c.warp >= kConsumerWarps)
    return;
  const int heads = kMaxHeads + 1 + c.ir->active_heads;
  const int tasks = heads * c.shape.n_requests;
  const int qcol = tp7m_policy::qkfin_col(c.cta, c.ir->active_heads); // the CTA's task column
  const int my_tasks = tasks > qcol ? (tasks - qcol + kGrid - 1) / kGrid : 0;
  const int units = my_tasks * kTokensPerRequest;
  // the softmax warps (0..3) and the MMA issuer start the item pipeline once at most
  // kQkfinMergeRest of the CTA's units are unclaimed (with the first item's leading panels issued
  // before its Q^T polls, ia_tp7m_item.cuh, the producer side of the first tile is ready earlier);
  // the merge warps (4..7), whose first tile follows the first softmax and PV, claim the rest (the
  // five S/P/O buffers let the softmax run ahead meanwhile). Every unit is still claimed exactly
  // once.
  const bool merge_warp = c.warp >= 4 && c.warp < kConsumerWarps;
  // the units left to the merge warps alone: a fixed amount of work (kQkfinMergeRest, even), the
  // QKFIN tail the merge warps run while the softmax side starts the CTA's first tiles (their five
  // S/P/O buffers of slack), whatever the CTA's unit count: kQkfinMergeRest = 10, a constant at
  // every N.
  constexpr int kQkfinMergeRest = 10;
  const int rest = (units < kQkfinMergeRest ? units : kQkfinMergeRest) & ~1;
  const int leave = merge_warp ? units : units - rest;
  // a tile warp claims at most kTileWarpPairs pairs (then its tile loop: the first item's
  // panels), the same cap at every N; the other claiming warps are not capped (pairs_left = units
  // is never reached first)
  constexpr int kTileWarpPairs = 1;
  int pairs_left = tile_warp ? kTileWarpPairs : units;
#pragma unroll 1
  for (;;) {
    if (pairs_left-- == 0)
      break;
    int v = 0;
    if (c.lane == 0)
      v = *reinterpret_cast<volatile int *>(&g_tp7m_qkfin_next) >= leave
              ? units
              : atomicAdd(&g_tp7m_qkfin_next, 2);
    v = __shfl_sync(0xffffffffu, v, 0);
    if (v >= units)
      break;
    // v is even (claims of 2 from 0) and units a multiple of kTokensPerRequest (even): the pair
    // always exists
    // the pair's task (v even: v and v + 1 are tokens of one task) and whether its gate is already
    // known reached
    const uint32_t gate_s = smem_u32(&g_tp7m_qk_gate[v / kTokensPerRequest]);
    uint32_t known;
    asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(known) : "r"(gate_s) : "memory");
    // the pair's task at claim position v / 8 of the claim order (g_tp7m_qk_perm: written by the
    // PROJ-time workers before their barrier kQkPqBar; the PROJ phase boundary's CTA barrier orders
    // it before this read)
    const int tpos = g_tp7m_qk_perm[v / kTokensPerRequest];
    const int k0 = qcol + kGrid * tpos, j0 = v % kTokensPerRequest;
    const int v1 = v + 1;
    qkfin::TaskState t0, t1;
    qkfin::task_prep(c, k0 / heads, k0 % heads, t0, j0, v);
    // the same task as t0: token j0 + 1 of it
    qkfin::task_prep_next(c, t0, t1, v1);
    if (known == 0u) {
      // the pair's two units share the task's (pass, head) word and target (task_prep_next
      // copies them), so the poll reads the one word
      for (;;) {
        if (counter_reached(ld_relaxed_gpu(t0.word), t0.target))
          break;
        __nanosleep(32);
      }
      fence_acquire_gpu();
      __syncwarp();
      if (c.lane == 0)
        asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(gate_s), "r"(1u) : "memory");
    }
    qkfin::task_first(t0);
    qkfin::task_first(t1);
    qkfin::task_finish_pair(c, t0, t1);
    __syncwarp(); // every lane's partial loads of both units consumed
    qkfin::task_discard(t0, c.lane);
    qkfin::task_discard(t1, c.lane);
  }
}

// The CTA's QKFIN unit table (above) and claim order (g_tp7m_qk_perm), by the PROJ-time QKFIN
// workers (consumer warps 4..7, worker thread t = 0..127) at the start of PROJ: unit v = 8 pos + j
// (claim position pos, token j) by thread v. Call inputs only (positions plain load, request and
// block table __ldcg); then the workers' barrier kQkPqBar; the table and the order are read by
// phase_qkfin_spread (after the PROJ phase boundary's CTA barrier).
template <class Ctx_> __device__ void qkfin_preload(const Ctx_ &c, int t) {
  const MegaArgs &am = *c.ix;
  const int heads = kMaxHeads + 1 + c.ir->active_heads;
  const int tasks = heads * c.shape.n_requests;
  const int qcol = tp7m_policy::qkfin_col(c.cta, c.ir->active_heads); // the CTA's task column
  // the claim order (the same rule at every N)
  const int my_tasks = tasks > qcol ? (tasks - qcol + kGrid - 1) / kGrid : 0;
  if (t < qkfin::kQkMaxTasks)
    g_tp7m_qk_perm[t] = qkfin::qk_task_at(qcol, heads, my_tasks, t);
#pragma unroll 1
  for (int v = t; v < qkfin::kQkMaxUnits; v += kQkPqThreads) {
    const int i = qkfin::qk_task_at(qcol, heads, my_tasks, v / kTokensPerRequest),
              j = v % kTokensPerRequest, k = qcol + i * kGrid;
    if (k < tasks) {
      const int b = k / heads;
      int64_t krow = 0;
      if (k % heads == kMaxHeads) {
        const int pos = c.shape.past(b) + j;
        krow = c.shape.slot(b, pos / kBlockRows) * kBlockRows + pos % kBlockRows;
      }
      g_tp7m_qk_rope[v] = am.rope + size_t(am.positions[kTokensPerRequest * b + j]) * kR;
      g_tp7m_qk_krow[v] = krow;
    }
  }
  asm volatile("bar.sync %0, %1;" ::"r"(kQkPqBar), "r"(kQkPqThreads) : "memory");
}

// Every thread at entry, before the entry CTA barrier: the CTA's QKFIN unit claim counter and task
// gate cache (static shared memory: per call). Every claim is made after the PROJ phase boundary
// (phase_qkfin_spread).
template <class Ctx_> __device__ void qkfin_reset(const Ctx_ &c) {
  if (c.tid == 0)
    g_tp7m_qkfin_next = 0;
  if (c.tid < qkfin::kQkMaxTasks)
    g_tp7m_qk_gate[c.tid] = 0; // no task's gate observed yet
}

// The PROJ-time QKFIN workers (consumer warps 4..7, which the 256-token PROJ phase leaves idle:
// phase_proj): the CTA's QKFIN unit table and claim order (qkfin_preload: rope rows and K pool rows
// of the CTA's units, call inputs only) and, on warp 7, the L1 prefetch of the planner's first-item
// plan inputs. No QKFIN unit is claimed under PROJ, at any N. Every unit is claimed after the PROJ
// phase boundary by phase_qkfin_spread. Not inlined, so that the QKFIN / ITEM code after PROJ keeps
// its place in the binary; the placement depends on the code layout of CUDA 13.4 and must be
// re-checked after a rename or a compiler upgrade.
template <class Ctx_> __device__ __noinline__ void qkfin_proj_worker(const Ctx_ c) {
  // the unit table, then the workers' barrier: the workers are consumer warps 4..7, worker thread t
  // = 32 (warp - 4) + lane (warp 7's threads 96..127 lie past kQkMaxUnits <= 80: no unit; it makes
  // the first-item work below); warp 7's lane 0 logs the OPROJ placement's level steps (order_log)
  // once per CTA, before the workers' barrier in qkfin_preload publishes them
  namespace op = ::m3ia::tp7m_oproj;
  static_assert(
      kOtbLogOff >= kSelStashFlagOff + 16u && kOtbLogOff % 16u == 0u &&
          kOtbLogOff + 16u + uint32_t(sizeof(op::OrderStep)) * uint32_t(op::kOrderLogSteps) <=
              kDynamicSmemBytes,
      "the step log above the selection stash (kSelStashOff), inside the dynamic shared memory");
  int *const log_n = reinterpret_cast<int *>(c.smem + kOtbLogOff);
  op::OrderStep *const log = reinterpret_cast<op::OrderStep *>(c.smem + kOtbLogOff + 16u);
  if (c.warp == 7 && c.lane == 0)
    *log_n = op::order_log(c.shape.n_tokens, log);
  qkfin_preload(c, 32 * (c.warp - 4) + c.lane);
  if (c.warp == 7) {
    // for the planner warp (10), whose first ITEM work is the plan of the CTA's first item (its
    // static first claim k0): the call inputs that plan reads besides the selection records -- the
    // request's block-table row id, its past and the row's block-table lines (one 128-B line per
    // lane, 64 lines: the pages of any history up to 1M) -- into this SM's L1 now, under PROJ, so
    // that the planner's dependent loads of them after the PROJ phase boundary hit L1. Inputs of
    // the call (read-only during it), after the entry griddepcontrol.wait: prefetches and one load,
    // no store, no wait on others.
    const int n = c.shape.n_tokens;
    // the CTA's static first claim (planner_loop): si_claim of its QKFIN column, published for the
    // planner (g_tp7m_si)
    const int k0 = tp7m_policy::si_claim(tp7m_policy::qkfin_col(c.cta, c.ir->active_heads),
                                         c.ir->active_heads);
    if (c.lane == 0)
      g_tp7m_si = k0;
    if (c.shape.item_segments() == 1 && k0 < n) {
      const int req = k0 / kTokensPerRequest;
      const int *rid = c.shape.table->req_id;
      if (c.lane == 0) {
        asm volatile("prefetch.global.L1 [%0];" ::"l"(c.shape.table->past + req));
        if (rid != nullptr)
          asm volatile("prefetch.global.L1 [%0];" ::"l"(rid + req));
      }
      const int row = rid != nullptr ? rid[req] : req;
      const int *bt = c.shape.block_tables + size_t(row) * size_t(c.shape.table_pitch);
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int e = 32 * (c.lane + 32 * i);
        if (e < c.shape.table_pitch)
          asm volatile("prefetch.global.L1 [%0];" ::"l"(bt + e));
      }
    }
    // the selection records of that first item, one load per record (lane r: record r; no poll, no
    // wait): into the stash (kSelStashOff) with a flag word = the call's epoch when every record
    // already carried it, else 0, so that the ITEM planner's first plan skips its own record round
    // trip when they were published before this point
    {
      const int unit = (c.shape.item_segments() == 1 && k0 < n) ? k0 : -1;
      bool ok = unit >= 0;
      if (unit >= 0 && c.lane < arena::kSelRecPerTok) {
        uint64_t lo, hi;
        ld_rec(c.arena + arena::selrec_off(unit, c.lane), lo, hi);
        ok = uint32_t(hi >> 32) == c.epoch;
        uint8_t *st = c.smem + kSelStashOff + 16u * uint32_t(c.lane);
        *reinterpret_cast<uint4 *>(st) =
            make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32));
      }
      ok = __all_sync(0xffffffffu, ok);
      if (c.lane == 0)
        *reinterpret_cast<uint32_t *>(c.smem + kSelStashFlagOff) = ok ? c.epoch : 0u;
    }
  }
  // every finish rank's OPROJ unit list (tp7m_oproj::cta_order: the placement simulation of the
  // call's N) into g_tp7m_otab, one rank per worker thread (worker threads t = 0..127 cover ranks t
  // and t + 128), so that ITEM's tile warp 9 reads its rank's list at its failed claim instead of
  // running the simulation there; call shape only
  {
    // each rank's walk over the CTA's step log (order_replay == cta_order: static_assert
    // order_log_valid)
    const int t = 32 * (c.warp - 4) + c.lane; // the worker thread
    const int steps = *reinterpret_cast<volatile int *>(log_n);
#pragma unroll 1
    for (int r = t; r < kGrid; r += kQkPqThreads)
      g_tp7m_otab[r] = op::order_replay(c.shape.n_tokens, r, log, steps).packed;
  }
  // no PROJ-time claims: every QKFIN unit is claimed by phase_qkfin_spread after the PROJ phase
  // boundary
}

} // namespace tp7m
} // namespace m3ia
