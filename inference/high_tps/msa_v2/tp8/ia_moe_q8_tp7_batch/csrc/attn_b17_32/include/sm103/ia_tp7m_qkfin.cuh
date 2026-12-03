#pragma once
// QKFIN phase of the layer kernel (ranks 1..7): the Q / K head rows of the call's tokens from the
// PROJ partials. Tasks (head h, request b), (17 + ta) B per call (ia_tp7m_policy.h): h < 16 the
// main Q heads, h = 16 the K head, h = 17 + t the tail Q heads (t < ta = the tail arguments'
// active_heads); task k = (b = k / heads, h = k % heads) on CTA (k + f0) mod kGrid (f0 = (N G) mod
// kGrid: phase_qkfin below), consumer warp j handles token 8 b + j (one lane = 8 of the 256
// dimensions: lane l holds dims 8 l .. 8 l + 7 = half l / 16, rows 8 (l % 16) .. + 7 of the head's
// two PROJ tiles). Readiness: the (pass, head) word of the PROJ line (main arena for h <= 16: >= 8
// x use; tail arena for the tail heads: >= 28 x the tail use count), acquired by every lane; the
// partials are other CTAs' generic stores, read at L2. Arithmetic (the single-request package's
// QKFIN): the K splits summed in split order in FP32 (((s0 + s1) + s2) + ..), rounded to BF16;
// the Gemma RMS norm over the 256 dims (the torch reduce with 32 lanes: lane L sums the squares of
// the 4-element vectors L and L + 32; the order torch uses for 16 or more rows) with q_gamma (Q
// heads) or k_gamma (the K head), each value rounded to BF16; RoPE on dims 0..63 (pairs (d, d +
// 32), d < 32, cos / sin = rope[pos][d] / rope[pos][32 + d], pos = positions[token]), rounded to
// BF16; E4M3 (satfinite) of the 256 values. Outputs (16-B records: E4M3 dims 8 l .. 8 l + 7 in
// words 0..1, word 2 = 0, word 3 = the arena's call epoch):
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

// The lane's 8 FP32 partials of one K split (the PROJ units' FP32 accumulators,
// ia_tp7m_proj.cuh): 32 contiguous bytes at row0 = 8 (lane & 15) of the (token, head, split,
// half) block, read by one 256-bit L2-coherent load (ld.global.cg.v8.f32, sm_100+): one request
// per 32-B sector. Alignment: the region, token and block offsets are 32-B multiples (below, from
// the ABI's offset functions themselves) and row0 * 4 = 32 (lane & 15); every IA arena base is a
// 4 KiB-aligned part of the slot slab (slot_layout.h kIaMain / kIaTail, kSlotBytes % 4096 == 0).
// asm volatile with a memory clobber: issued after the task's readiness acquire and before the
// next task's acquire load in program order.
static_assert(
    arena::kQkPart % 32 == 0 && arena::kQkPartTok % 32 == 0 &&
        (arena::qk_part_unit_off(0, 0, 0, 1) - arena::qk_part_unit_off(0, 0, 0, 0)) % 32 == 0 &&
        (arena::qk_part_tail_off(0, 0, 0, 1) - arena::qk_part_tail_off(0, 0, 0, 0)) % 32 == 0 &&
        arena::qk_part_unit_off(0, 0, 0, 0) % 32 == 0 &&
        arena::qk_part_tail_off(0, 0, 0, 0) % 32 == 0,
    "every lane's 8 partials of a split are one 32-B aligned run (32-B aligned arena)");
__device__ __forceinline__ void ld_cg_f32x8(const void *src, float (&w)[8]) {
  asm volatile("ld.global.cg.v8.f32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
               : "=f"(w[0]), "=f"(w[1]), "=f"(w[2]), "=f"(w[3]), "=f"(w[4]), "=f"(w[5]), "=f"(w[6]),
                 "=f"(w[7])
               : "l"(src)
               : "memory");
}

// The readiness word of task (h, b) for this warp's token 8 b + warp (the word task() waits) and
// its target.
template <class Ctx_>
__device__ __forceinline__ const uint32_t *task_word(const Ctx_ &c, int b, int h,
                                                     uint32_t &target) {
  const int tok = kTokensPerRequest * b + c.warp, pass = tok / ug::kPassTokens;
  const bool tail = h > kMaxHeads;
  target = counter_target(proj_unit_arrivals(tail ? ug::kQkTailKSplits : ug::kQkMainKSplits),
                          tail ? c.tail_use : c.use);
  return Counter::at(tail ? c.tail_arena : c.arena, c.shape.n_requests, kCntProjUnit + pass).word +
         (tail ? h - kMaxHeads - 1 : h);
}

// One warp: token tok = 8 b + j of task (h, b). rpos = positions[tok] and, for the K head, the step
// row's block slot (shape.slot(b, (past(b) + j) / 16)) and past(b) were loaded up front by
// phase_qkfin (call inputs no CTA writes): lane i of kslot_l / past_l holds them for the warp's
// task i, taken by shuffle in the K head's branch only, where they are used; acquired: every lane's
// acquire load of the task's readiness word (phase_qkfin, ahead of this call) already observed the
// target, so the task skips its wait. next_word: the readiness word of the warp's next task
// (nullptr: none); the lane's acquire load of it goes out right after this task's last batch of
// partial loads (next_v), so that the next task skips its own acquire round trip when every lane
// observed its target (phase_qkfin).
template <class Ctx_>
__device__ __forceinline__ void task(const Ctx_ &c, int b, int h, int64_t rpos, int64_t kslot_l,
                                     int past_l, int i, bool acquired, const uint32_t *next_word,
                                     uint32_t &next_v) {
  const MegaArgs &am = *c.ix;
  const int lane = c.lane, j = c.warp, tok = kTokensPerRequest * b + j,
            pass = tok / ug::kPassTokens;
  const bool is_k = h == kMaxHeads, tail = h > kMaxHeads;
  const int hw =
      tail ? h - kMaxHeads - 1 : h; // head index of the arena's partials and counter words
  uint8_t *arena = tail ? c.tail_arena : c.arena;
  const int splits = tail ? ug::kQkTailKSplits : ug::kQkMainKSplits;
  // call inputs no CTA writes, before the wait: gamma, and (lanes < 8) the token's rope row (at the
  // preloaded position: the rope loads go out with gamma, ahead of the counter acquire, instead of
  // after a positions round trip)
  const __nv_bfloat16 *gamma = is_k ? am.k_gamma : (tail ? c.ir->q_gamma : am.q_gamma);
  const uint4 gg = __ldg(reinterpret_cast<const uint4 *>(gamma) + lane);
  float rcs[8], rsn[8];
  if (lane < 8) {
    const float *rope = am.rope + size_t(rpos) * kR;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = (lane & 3) * 8 + i;
      rcs[i] = __ldg(rope + d);
      rsn[i] = __ldg(rope + 32 + d);
    }
  }
  // the K head: the step row's page (block-table entry) is a call input (request table and block
  // tables), so it is not loaded after the wait; phase_qkfin loads it up front with the positions
  // (the kslot_l argument)
  if (!acquired)
    warp_wait_counter(Counter::at(arena, c.shape.n_requests, kCntProjUnit + pass).word + hw,
                      counter_target(proj_unit_arrivals(splits), tail ? c.tail_use : c.use));
  const int half = lane >> 4, row0 = 8 * (lane & 15);
  float v[8];
  // the K-split partials are FP32 (ia_tp7m_proj.cuh, un::EpiStoreF32): lane l's 8 rows of a split
  // are one 32-B run, read by one 256-bit load (ld_cg_f32x8); the splits in batches of kBatch (the
  // batch's loads in flight together, then its adds: the main heads' 4 splits in one batch, the
  // tail heads' 14 in two), summed in split order in FP32 across the batches, then rounded to BF16
  // once
  constexpr int kBatch = 7;
  static_assert(ug::kQkMainKSplits <= kBatch && ug::kQkTailKSplits <= 2 * kBatch,
                "one split batch for the main heads, two for the tail heads");
#pragma unroll 1
  for (int k0 = 0; k0 < splits; k0 += kBatch) {
    float p[kBatch][8];
#pragma unroll
    for (int i = 0; i < kBatch; ++i)
      if (k0 + i < splits) {
        const size_t off = tail ? arena::qk_part_tail_off(tok, hw, k0 + i, half)
                                : arena::qk_part_unit_off(tok, hw, k0 + i, half);
        ld_cg_f32x8(arena + off + size_t(row0) * 4, p[i]);
      }
    // after the task's last batch of loads: the next task's readiness word, this lane's own
    // acquire load (asm volatile with a memory clobber: after the partial loads in program order,
    // so it does not delay them; every load of the next task follows it)
    if (k0 + kBatch >= splits && next_word != nullptr)
      next_v = ld_acquire_gpu(next_word);
#pragma unroll
    for (int i = 0; i < kBatch; ++i)
      if (k0 + i < splits) {
#pragma unroll
        for (int e = 0; e < 8; ++e)
          v[e] = k0 + i == 0 ? p[i][e] : __fadd_rn(v[e], p[i][e]);
      }
  }
  const uint4 raw = make_uint4(pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3]),
                               pack_bf16x2(v[4], v[5]), pack_bf16x2(v[6], v[7]));
  const float rs = gemma_rs_mean(torch_mean32(raw, lane), kRmsNormEps);
  float n[8], o[8];
  {
    const uint32_t rw[4] = {raw.x, raw.y, raw.z, raw.w}, gw[4] = {gg.x, gg.y, gg.z, gg.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      // two Gemma-norm values RN(RN(z rs) RN(1 + g)), rounded to BF16 by one cvt.rn.bf16x2.f32
      // (each half on its own: the bits of two separate BF16 roundings)
      const uint32_t p =
          pack_bf16x2(__fmul_rn(__fmul_rn(bf16_lo(rw[k]), rs), __fadd_rn(1.f, bf16_lo(gw[k]))),
                      __fmul_rn(__fmul_rn(bf16_hi(rw[k]), rs), __fadd_rn(1.f, bf16_hi(gw[k]))));
      n[2 * k] = bf16_lo(p);
      n[2 * k + 1] = bf16_hi(p);
    }
  }
  if (lane < 8) {
    const bool lo4 = lane < 4;
    const int partner = lo4 ? lane + 4 : lane - 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float other = __shfl_sync(0x000000ffu, n[i], partner, 8);
      const float cs = rcs[i], sn = rsn[i];
      // the one output of the rotary pair this lane keeps, rounded alone: lanes 0..3 out_a =
      // RN(a c - b s), lanes 4..7 out_b = RN(a s + b c), a = the low-dim value, b = the high one
      if (lo4)
        o[i] = round_bf16(__fsub_rn(__fmul_rn(n[i], cs), __fmul_rn(other, sn)));
      else
        o[i] = round_bf16(__fadd_rn(__fmul_rn(other, sn), __fmul_rn(n[i], cs)));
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
    // the kernel stops instead. the step row's slot and the request's past from lane i
    // (phase_qkfin's preload; the same values as shape.slot(b, (past(b) + j) / 16) and past(b))
    const int64_t kslot =
        int64_t((uint64_t(__shfl_sync(0xffffffffu, uint32_t(uint64_t(kslot_l) >> 32), i)) << 32) |
                uint64_t(__shfl_sync(0xffffffffu, uint32_t(uint64_t(kslot_l)), i)));
    const int pos = __shfl_sync(0xffffffffu, past_l, i) + j;
    if (kslot < 0)
      __trap();
    // the row from the early slot: k_row(pool, b, pos) = pool + (slot(b, pos / 16) 16 + pos % 16)
    // 256 B
    uint8_t *row = am.cache +
                   (size_t(kslot) * kBlockRows + size_t(pos % kBlockRows)) * kCacheRowBytes +
                   lane * 8;
    *reinterpret_cast<uint2 *>(row) = make_uint2(qlo, qhi);
    // the row is read by the async proxy only by later calls' TMA K gathers (this call's items take
    // the step's rows from the K8 records): the writer's fence.proxy.async.global is made once per
    // thread before the kernel's exit barrier (attention_body), off the path from this task to the
    // CTA's next task and its item roles
  } else {
    st_rec_gpu(arena + arena::qag_off(tok, head_base_of_rank(am.rank) + hw, lane), qlo, qhi, 0u,
               tail ? c.tail_epoch : c.epoch);
  }
  // no discard here: the task's partial lines are discarded by the CTA's WG1 warps after the QKFIN
  // -> ITEM setup barrier (qkfin::discard_tasks below), off the path from this task to the next one
  // and to the item roles
}

// The partial lines of the CTA's QKFIN tasks are consumed (each task's warps summed their values
// before the QKFIN -> ITEM setup barrier, kBarSetup in phase_qkfin_item, which every consumer warp
// reaches after its last task): the 128-B L2 lines are discarded instead of left dirty (the next
// call's PROJ rewrites them before any read, behind kCntProjUnit). Run by the 128 threads of WG1
// (warps 4..7, t = 0..127) after that barrier, before their item role: the same lines the task
// warps read, ordered after every reading warp's loads by the CTA barrier (not a warp barrier). A
// task's lines: token 8 b + j (j < 8), split ks, half, rows 32 m .. 32 m + 31, m < 4 (four 128-B
// lines per 128-row half of FP32 partials).
template <class Ctx_> __device__ void discard_tasks(const Ctx_ &c, int t) {
  const int heads = kMaxHeads + 1 + c.ir->active_heads;
  const int tasks = heads * c.shape.n_requests;
  const int f0 = (c.shape.n_tokens * c.shape.item_segments()) % kGrid;
  const int k0 = (c.cta - f0 + kGrid) % kGrid;
#pragma unroll 1
  for (int k = k0; k < tasks; k += kGrid) {
    const int b = k / heads, h = k % heads;
    const bool tail = h > kMaxHeads;
    const int hw = tail ? h - kMaxHeads - 1 : h;
    uint8_t *arena = tail ? c.tail_arena : c.arena;
    const int splits = tail ? ug::kQkTailKSplits : ug::kQkMainKSplits;
    const int nl = kTokensPerRequest * splits * 8;
#pragma unroll 1
    for (int i = t; i < nl; i += 128) {
      const int line = i & 7, ks = (i >> 3) % splits, j = (i >> 3) / splits;
      const int tok = kTokensPerRequest * b + j, half = line >> 2, row0 = 32 * (line & 3);
      const size_t off = tail ? arena::qk_part_tail_off(tok, hw, ks, half)
                              : arena::qk_part_unit_off(tok, hw, ks, half);
      asm volatile("discard.global.L2 [%0], 128;" ::"l"(arena + off + size_t(row0) * 4) : "memory");
    }
  }
}

} // namespace qkfin

template <class Ctx_> __device__ void phase_qkfin(const Ctx_ &c) {
  if (c.warp >= kConsumerWarps)
    return;
  const int heads = kMaxHeads + 1 + c.ir->active_heads;
  const int tasks = heads * c.shape.n_requests;
  // the placement (numerics-neutral): task k on CTA (k + f0) mod kGrid, f0 = (N G) mod kGrid the
  // first CTA with the fewest items (static item placement), so the CTAs that hold a task more are
  // the ones with an item less
  const int f0 = (c.shape.n_tokens * c.shape.item_segments()) % kGrid;
  const int k0 = (c.cta - f0 + kGrid) % kGrid;
  // The call inputs of every task of the CTA up front, one task per lane (lane t: task k0 + kGrid
  // t; at most ceil((17 + 4) 32 / 148) = 5 tasks), all loads in flight at once: the warp's token's
  // position (the rope row) and, for the K head's task, the step row's block slot (request table
  // and block table). Each task then takes them from its lane by shuffle, so its rope loads (and
  // the K head's page) do not wait on a dependent positions / request-table round trip ahead of
  // the task's counter acquire. Call inputs only (no CTA writes them): no ordering obligation; the
  // values are those a per-task load would return.
  static_assert(
      ((kMaxHeads + 1 + kTailMaxHeads) * (tp7m_policy::kNMax / kTokensPerRequest) + kGrid - 1) /
              kGrid <=
          32,
      "QKFIN: every task of a CTA has a lane for its preloaded inputs");
  // The order of the preload: the independent loads first (the positions; the K head lanes' past
  // and req_id), then the acquire load of task 0's readiness word, then the K head lanes' dependent
  // block-table load. The warp issues in order and a dependent load stalls it until its operands
  // return; in this order the acquire's round trip overlaps the preload's (a dependent load ahead
  // of it would put the preload's one or two round trips before task 0's acquire and its partial
  // loads), and the slot is taken only by the K head's task, where it is used (qkfin::task).
  int64_t pos_l = 0, kslot_l = 0;
  int past_l = 0, rid_l = 0;
  bool khead_l = false;
  {
    const int kt = k0 + kGrid * c.lane;
    if (kt < tasks) {
      const int bt = kt / heads, ht = kt % heads;
      pos_l = c.ix->positions[kTokensPerRequest * bt + c.warp];
      if (ht == kMaxHeads) {
        khead_l = true;
        past_l = c.shape.past(bt);
        rid_l = c.shape.req_id(bt);
      }
    }
  }
  // task 0's readiness word, every lane's acquire load (asm volatile, memory clobber: the loads
  // above stay before it)
  uint32_t v0 = 0u, t0 = 0u;
  if (k0 < tasks)
    v0 = ld_acquire_gpu(qkfin::task_word(c, k0 / heads, k0 % heads, t0));
  if (khead_l) { // shape.slot(bt, (past + warp) / 16), its page load issued behind the acquire
    const int blk = (past_l + c.warp) / kBlockRows;
    kslot_l = int64_t(m3batch::table_page(c.shape.block_tables, c.shape.table_pitch, rid_l, blk)) *
                  m3batch::kPageBlocks +
              (blk % m3batch::kPageBlocks);
  }
  bool acquired = __all_sync(0xffffffffu, k0 < tasks && counter_reached(v0, t0));
  int i = 0;
#pragma unroll 1
  for (int k = k0; k < tasks; k += kGrid, ++i) {
    const int64_t pos =
        int64_t((uint64_t(__shfl_sync(0xffffffffu, uint32_t(uint64_t(pos_l) >> 32), i)) << 32) |
                uint64_t(__shfl_sync(0xffffffffu, uint32_t(uint64_t(pos_l)), i)));
    // the next task's readiness word, sampled one task ahead by every lane's own acquire load
    // inside this task (after its partial loads): when every lane observed the next task's target,
    // that task skips its wait (as task 0 with the preload's acquire above); otherwise it waits
    // (warp_wait_counter). The words, targets and per-lane acquires are the same either way.
    const int kn = k + kGrid;
    uint32_t tn = 0u, vn = 0u;
    const uint32_t *wn = kn < tasks ? qkfin::task_word(c, kn / heads, kn % heads, tn) : nullptr;
    qkfin::task(c, k / heads, k % heads, pos, kslot_l, past_l, i, acquired, wn, vn);
    acquired = __all_sync(0xffffffffu, wn != nullptr && counter_reached(vn, tn));
  }
}

} // namespace tp7m
} // namespace m3ia
