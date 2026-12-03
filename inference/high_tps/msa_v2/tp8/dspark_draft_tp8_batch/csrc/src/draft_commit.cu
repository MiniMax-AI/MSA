// The DSpark context commit of every request of the call: for the aux rows of request slot b
// (positions cstart .. cstart + crows - 1, the verify rows 0 .. crows - 1 of its slot, 8 rows
// always computed, crows <= 8 written):
//   ctx_hidden = hidden_norm(fc([x_after4 | 19 | 35 | 51 | 67])) (fc column-parallel: 896 outputs
//     per rank) per draft layer l: k = k_norm(W_k^l . ctx_hidden) + RoPE(position), v = W_v^l .
//     ctx_hidden (MXFP8 W8A8, replicated)
// written to the request's rows of the layer's context ring: k = BF16(RoPE(BF16(k_norm(k)))). One
// CTA per SM: eight consumer warps and three single-thread worker warps (the weight stream, the MMA
// issuer, the activation stream).
//   fc:   the BF16 GEMM of the 8 B aux rows (K = 35840 = 5 features x 7168) against this rank's 896
//         fc rows (stream-K over the CTAs), the BF16 outputs kept locally (commits of at most
//         kCommitRecTokens rows: the reducers also publish them as the norm's tagged records into
//         every rank, write_fc_records);
//   norm: commits of at most kCommitRecTokens rows: every rank's fc outputs as tagged records to
//         every rank, every rank norms every row (hidden_norm_rec); larger commits: owner items of
//         eight tokens, the sum of squares of this rank's 896 columns, the eight ranks' sums
//         exchanged as tagged words, Gemma RMSNorm, MXFP8 rows broadcast to every rank's hidden
//         activation buffer (op_norm.cuh);
//   k/v:  the k | v rows of the five layers' qkv weights (20 tiles of 128 rows) against the hidden
//         activation, in one pass of every commit row up to 448 rows (two N pieces), else in passes
//         of 256 tokens (kv_passes); v rows go straight to the rings, k rows to the scratch, then k
//         norm + RoPE per (layer, request) once both k tiles of the layer landed for the pass of
//         the request's rows.

#include "collective/op_attention.cuh"
#include "collective/op_entry.cuh"
#include "collective/op_norm.cuh"

namespace dspark_draft {
namespace {

// In steps of fewer than kCommitPaceRows = 128 draft rows (7 B; the bound of the layer kernels'
// paced o_proj / gate_up copies) layer 0's qkv and the k / v passes issue their weight copies at
// most one per kCommitWeightPace SM cycles per CTA (gemm_stream): their refills run beside the
// hidden norm's record hand-off, which a whole ring's copies queued at once would delay. The value
// is kWeightPace's (draft_layers.cu): the same 16.5 KB MXFP8 stage blocks, the same per-CTA rate
// cap at about the HBM share of an SM, the same for every request count and every call; it changes
// issue times only.
constexpr long long kCommitWeightPace = 560;
constexpr int kCommitPaceRows = 128;

// The fc output of (token, group) of this rank's columns.
struct FcSource {
  Ctx &c;
  __device__ void operator()(int token, int g, float (&x)[32]) const {
    load_bf16x32(c.scratch + kScrFcOut + (size_t(token) * kFcRows + g * kScaleBlock) * 2, x, true);
  }
};

__device__ __forceinline__ GemmJob fc_job(Args const &a, CommitArgs const &cm,
                                          SmemMisc const *misc) {
  GemmJob j{};
  j.g = kGemmFc;
  j.layer = 0;
  j.token0 = 0;
  j.tokens = misc->tokens;
  j.cap = kCommitRowsCap;
  j.a = cm.fc;
  j.b = a.scratch + kScrAux;
  return j;
}
// The hidden norm of a commit of at most kCommitRecTokens rows through tagged records (instead of
// the owner items' sums-of-squares exchange and MXFP8 broadcast): CTA t takes commit rows t, t +
// grid, .. (at most two on a full-size grid). The fc pass's reducing threads published this rank's
// fc outputs of the row (BF16, as the fc epilogue rounded them) as tagged u64 records (tag << 32 |
// two bf16) into every rank's buffer (write_fc_records, op_gemm.cuh); warp w polls rank w's records
// of the row (lane g < 28: group 28 w + g), the warp's xor tree gives rank w's sum of squares, the
// eight sums add in rank order, and the same norm / UE8M0 / E4M3 expressions as owner_norm write
// the row into this rank's hidden activation only. Every CTA arrives kTp times on this rank's
// counter (the per-call count stays kTp x grid). The records live in their own region (layout.h) in
// two slots by the parity of the commit generation, and carry the full 32-bit commit generation as
// their tag: a word read with this commit's tag is this commit's. A rank writes a slot again only
// in the commit two generations later, which starts after its own next commit completed; that
// commit consumed every rank's records of the next generation, which each rank publishes only in
// its next commit kernel (its fc pass), after its own commit kernel of this generation (the one
// reading this slot) ended.
__device__ void hidden_norm_rec(Ctx &c, int tokens, uint16_t const *w) {
  uint32_t const tag32 = c.epoch;
  if (c.cta < tokens) { // CTA-uniform; every rank's fc reducers publish the row's records (tagged:
                        // no counter to acquire)
    for (int token = c.cta; token < tokens; token += c.grid) { // norm the CTA's rows
      int const g = c.lane, grp = kOwnGroups * c.warp + g;     // rank `warp`'s group g of the row
      bool const live = g < kOwnGroups;
      float x[32], part = 0.0f;
      uint4 wv[4];
      if (live) {
        load_w32(w + grp * kScaleBlock, wv);
        uint64_t const *rec = cmt_record(c.arena, c.epoch, token, grp * (kScaleBlock / 2));
        uint64_t v[16];
#pragma unroll
        for (int k = 0; k < 8; ++k)
          ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
        bool ready = true;
#pragma unroll
        for (int k = 0; k < 16; ++k)
          ready = ready && uint32_t(v[k] >> 32) == tag32;
        if (!ready) { // rank `warp`'s records of this commit: every round re-loads all the missing
                      // ones, then checks
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            bool miss[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
              miss[k] = uint32_t(v[2 * k] >> 32) != tag32 || uint32_t(v[2 * k + 1] >> 32) != tag32;
#pragma unroll
            for (int k = 0; k < 8; ++k)
              if (miss[k])
                ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
            ready = true;
#pragma unroll
            for (int k = 0; k < 16; ++k)
              ready = ready && uint32_t(v[k] >> 32) == tag32;
          } while (!ready);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          float2 const f = bf2x2(uint32_t(v[k]));
          x[2 * k] = f.x;
          x[2 * k + 1] = f.y;
        }
        part = ss32(x);
      }
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, mask);
      if (c.lane == 0)
        c.misc->red[c.warp] = part;
      consumer_sync();
      float total = 0.0f;
#pragma unroll
      for (int r = 0; r < kTp; ++r) // the eight ranks' sums of squares, in rank order
        total += c.misc->red[r];
      float const factor = rsqrtf(total / float(kHidden) + c.a.eps);
      float y[32];
      float amax = 0.0f;
      if (live)
        amax = norm_group_w(x, factor, wv, y);
      uint8_t *act = c.arena + kActHidden;
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      if (live) {
        uint32_t bq[8];
        quant_group(y, inv, bq);
        act_store_group(act, kCommitRowsCap, token, grp, make_uint4(bq[0], bq[1], bq[2], bq[3]),
                        make_uint4(bq[4], bq[5], bq[6], bq[7]));
      }
      // the scale word of the stage (group / 2): bytes of groups 2 s, 2 s + 1
      uint32_t const other = __shfl_xor_sync(0xffffffffu, uint32_t(scale), 1);
      if (live && (g & 1) == 0)
        *reinterpret_cast<uint16_t *>(act + act_sf_off(kCommitRowsCap, token, grp)) =
            uint16_t(uint32_t(scale) | (other << 8));
      if (token + c.grid <
          tokens) // every warp read the row's sums of squares before the next row's (after the
                  // CTA's last row the barrier before the release below orders them)
        consumer_sync();
    }
  }
  fence_proxy_async_global_only(); // the rows, then the release: the k / v GEMM's bulk copies read
                                   // them
  consumer_sync();
  // (cumulative over the barrier. The norm above stores no remote record, but in a CTA that reduced
  // fc blocks this thread may have published remote commit records earlier in the kernel
  // (write_fc_records, warp 7): they precede the release in program order and are ordered by it too
  // -- it may wait for their completion; nothing reads them through it)
  if (c.tid == kConsumerThreads - 1)
    red_add_release_gpu(counter(c.arena, kCntHidden), uint32_t(kTp));
}

__device__ __forceinline__ GemmJob kv_job(Args const &a, SmemMisc const *misc, int pass) {
  GemmJob j{};
  j.g = kGemmKv;
  j.layer = 0;
  j.token0 = pass * kKvPassTokens; // (one pass: pass 0, every row)
  j.tokens = kv_passes(misc->tokens) == 1              ? misc->tokens
             : misc->tokens - j.token0 < kKvPassTokens ? misc->tokens - j.token0
                                                       : kKvPassTokens;
  j.cap = kCommitRowsCap;
  j.a = a.layer[0].qkv; // per tile: the tile's layer (gemm_stream)
  j.b = a.arena[a.rank] + kActHidden;
  return j;
}

// Layer 0's qkv GEMM of the draft rows that follow this commit (commit_runs_qkv0): the
// embedding-normed rows of stage 0 as the B operand, the same job the layer-0 kernel runs
// otherwise.
__device__ __forceinline__ GemmJob qkv0_job(Args const &a, SmemMisc const *misc) {
  GemmJob j{};
  j.g = kGemmQkv;
  j.layer = 0;
  j.token0 = 0;
  j.tokens = kRows * misc->requests;
  j.cap = kRowsCap;
  j.a = a.layer[0].qkv;
  j.b = a.arena[a.rank] + kActDist;
  return j;
}

// k norm + RoPE of row j of request slot b's commit rows of layer l (one warp; lane l the dims 8 l
// .. 8 l + 7) into its ring.
__device__ __forceinline__ void commit_k_row(Ctx &c, int l, int b, int j) {
  int const token = kCommitRows * b + j;
  int64_t const pos = int64_t(c.misc->cstart[b]) + j;
  uint4 const raw =
      __ldcg(reinterpret_cast<uint4 const *>(c.scratch + kScrKraw +
                                             (size_t(l) * kCommitRowsCap + token) * kHeadDim * 2) +
             c.lane);
  RopeOps const ops = rope_ops(c.a.layer[l].k_norm, c.a.cos_sin, pos, c.lane);
  uint4 const v = norm_rope8(raw, ops, c.a.eps, c.lane, true);
  reinterpret_cast<uint4 *>(c.a.layer[l].k_cache +
                            ctx_row(c.misc->rid[b], pos) * kHeadDim)[c.lane] = v;
}

// L2 prefetch (cache hints) of the step's small operands that later phases read on their
// latency-critical paths after the L2 has lost them: every norm weight, the q / k norm weights, the
// RoPE rows of the requests' commit positions and (device- resident step) of their draft positions,
// and the embedding rows of the block tokens. Thread 0 of CTA b < B takes request b's rows, thread
// 0 of CTA grid - 1 the weights.
__device__ void prefetch_step_operands(Ctx &c, CommitArgs const &cm) {
  if (c.tid != 0)
    return;
  int const B = c.misc->requests;
  if (c.cta < B) {
    int const b = c.cta;
    if (c.misc->crows[b] > 0)
      prefetch_l2_range(c.a.cos_sin + size_t(c.misc->cstart[b]) * kRotaryDim,
                        uint32_t(c.misc->crows[b] < kCommitRows ? c.misc->crows[b] : kCommitRows) *
                            kRotaryDim * 4u);
    if (c.a.loop == 1) {
      prefetch_l2_range(c.a.cos_sin + size_t(c.misc->pos0[b]) * kRotaryDim,
                        uint32_t(kRows) * kRotaryDim * 4u);
      prefetch_l2_range(c.a.embed + size_t(c.misc->anchor[b]) * kHidden, kHidden * 2u);
    }
  }
  if (c.cta == c.grid - 1) {
    if (c.a.loop == 1)
      prefetch_l2_range(c.a.embed + size_t(c.a.prep.mask_id) * kHidden, kHidden * 2u);
    prefetch_l2_range(cm.hidden_norm, kHidden * 2u);
    for (int l = 0; l < kLayers; ++l) {
      LayerArgs const &la = c.a.layer[l];
      prefetch_l2_range(la.input_norm, kHidden * 2u);
      prefetch_l2_range(la.post_norm, kHidden * 2u);
      prefetch_l2_range(la.q_norm, kHeadDim * 2u);
      prefetch_l2_range(la.k_norm, kHeadDim * 2u);
    }
    prefetch_l2_range(c.a.final_norm, kHidden * 2u);
  }
}

__global__ void __launch_bounds__(kThreads, 1)
    commit_kernel(const __grid_constant__ Args a, const __grid_constant__ CommitArgs cm,
                  const __grid_constant__ WeightMaps maps, const __grid_constant__ PlanState plan) {
  // (the fc pass's first stages go out at entry: entry_stage_copies)
  Entry const e = kernel_entry_early(a, true, [&](uint8_t *smem, SmemMisc *misc) {
    entry_stage_copies(cm.fc, kGemmFc, int(blockIdx.x), int(gridDim.x), smem_u32(smem + kSmemRing),
                       uint32_t(ring_a_bytes(false)), misc);
  });
  Ctx c = consumer_ctx(a, e);
  RingGeom const ring = ring_geom(e.misc->tokens, false, smem_u32(e.smem + kSmemRing));
  uint32_t item = 0,
           segments = 0; // the ring item and tile segment counts (each role thread its own copy)
  int const tokens = e.misc->tokens;
  int const passes = kv_passes(tokens);
  GemmJob const fc = fc_job(a, cm, e.misc);
  bool const q0 = commit_runs_qkv0(
      a, e.misc); // layer 0's embedding norm and qkv run here (fc, qkv0, k / v passes)
  if (c.warp != kStreamWarp)
    pdl_enter();
  if (c.warp == kStreamWarp) {
    fence_proxy_async_global_only(); // the weights' stage blocks (generic stores of the plan's
                                     // relayout), then the bulk copies
    gemm_stream(fc, a, ring, e.misc, item, c.cta, c.grid, c.lane, 0ll,
                entry_stages(kGemmFc, c.cta, c.grid)); // (after the entry copies)
    long long const pace = e.misc->requests * kRows < kCommitPaceRows ? kCommitWeightPace : 0ll;
    // layer 0's qkv pass (pass -1, when this kernel runs it) and the k / v passes as one loop over
    // the MXFP8 passes: one copy of the stream code, warm in the instruction caches after the
    // loop's first pass (paced: beside the hidden norm's hand-off)
#pragma unroll 1
    for (int p = q0 ? -1 : 0; p < passes; ++p) {
      if (p < 0) // (layer 0's qkv stages once this CTA's fc finalize is done, see below)
        mbar_wait(smem_u32(&e.misc->go2), 0);
      GemmJob const job = p < 0 ? qkv0_job(a, e.misc) : kv_job(a, e.misc, p);
      if (pace > 0 && tokens > kRunAheadMinTokens) // (with the L2 run-ahead)
        gemm_stream<true, true>(job, a, ring, e.misc, item, c.cta, c.grid, c.lane, pace);
      else
        gemm_stream<true>(job, a, ring, e.misc, item, c.cta, c.grid, c.lane, pace);
    }
    pdl_wait();
    // Every CTA of this commit kernel reads the commit generation at its entry (each counts itself
    // into kCommitStart there); once all of them did, CTA 0's weight-stream thread publishes it,
    // beside the commit's later passes rather than after CTA 0's last work (only commit kernel
    // entries read the word, and the next commit starts after this call ends).
    if (c.cta == 0 && c.lane == 0) {
      wait_count(at<uint32_t>(c.arena, kCommitStart), c.epoch * uint32_t(c.grid));
      __threadfence();
      *reinterpret_cast<uint32_t volatile *>(c.arena + kCommitCall) = c.epoch;
    }
    return;
  }
  if (c.warp == kStreamBWarp) {
    gemm_stream_b_aux(fc, ring, e.misc, item, c.cta, c.grid, c.lane, maps.aux, e.misc->ctoken0,
                      cm.aux_rows); // from the aux rows
    // (one loop over the MXFP8 passes, as the weight stream: layer 0's qkv rows of stage 0 of the
    // layer call's generation, then the k / v passes' hidden rows -- system scope only where other
    // ranks' owner CTAs arrive: the record path's arrivals are this rank's)
#pragma unroll 1
    for (int p = q0 ? -1 : 0; p < passes; ++p)
      gemm_stream_b(
          p < 0 ? qkv0_job(a, e.misc) : kv_job(a, e.misc, p), ring, e.misc, item, c.cta, c.grid,
          c.lane,
          p < 0 ? BWait{counter(c.arena, kCntAct + 0), e.misc->epoch_b * uint32_t(c.grid), false}
                : BWait{counter(c.arena, kCntHidden), c.epoch * owner_arrivals(c.grid),
                        tokens > kCommitRecTokens});
    return;
  }
  if (c.warp == kIssueWarp) {
    gemm_issue_pass<kBf16Only>(fc, e.misc, ring, item, segments, c.cta, c.grid, c.lane);
#pragma unroll 1
    for (int p = q0 ? -1 : 0; p < passes;
         ++p) // (one loop over the MXFP8 passes, as the weight stream)
      gemm_issue_pass<kMxOnly>(p < 0 ? qkv0_job(a, e.misc) : kv_job(a, e.misc, p), e.misc, ring,
                               item, segments, c.cta, c.grid, c.lane);
    return;
  }
  prefetch_step_operands(c, cm);
  // layer 0's work carries the generation of the layer call that follows (its counters and done
  // words are that call's)
  Ctx cb = c;
  cb.epoch = e.misc->epoch_b;
  if (q0)
    norm_embedding(cb, kRows * e.misc->requests);
  gemm_pass<false, true>(c, fc, item, segments, 0, counter(c.arena, kCntFc));
  // layer 0's qkv weight stream refills the ring only now (this CTA's fc finalize is done), not
  // during the fc pass's stream-K fixup, whose partial traffic its HBM burst would delay; its MMAs
  // then run during the hidden norm (the same copies; one go2 phase per kernel)
  if (q0 && c.tid == 0)
    mbar_arrive(smem_u32(&e.misc->go2));
  // the hidden norm of this rank's fc columns (owner items), broadcast as the k / v GEMM's B
  // operand; the record path polls the fc reducers' tagged records (write_fc_records) instead of
  // the fc counter
  if (tokens > kCommitRecTokens && c.cta < owner_items(tokens, c.grid)) {
    if (c.tid == 0)
      wait_count(counter(c.arena, kCntFc), c.epoch * uint32_t(plan.contributors[kGemmFc]));
    consumer_sync();
    fence_acquire_gpu(); // every thread acquires behind thread 0's read of the arrivals and the
                         // barrier, before its fc-output loads
  }
  if (tokens <=
      kCommitRecTokens) // few rows: tagged records and a local norm of every row on every rank
    hidden_norm_rec(c, tokens, cm.hidden_norm);
  else
    owner_norm(c, kSsCommitStage, tokens, FcSource{c}, cm.hidden_norm, false, kActHidden,
               kCommitRowsCap, kCntHidden);
  if (q0) // layer 0's qkv rows (its MMAs ran during the fc reduction and the hidden norm)
    gemm_pass<false, true>(cb, qkv0_job(a, e.misc), item, segments, 0,
                           counter(c.arena, kCntQkv + 0));
  for (int p = 0; p < passes; ++p)
    gemm_pass<false, true>(c, kv_job(a, e.misc, p), item, segments, p, nullptr);
  if (q0) // layer 0's QPREP (its units on the low CTAs, the k-row units below on the high ones)
    commit_qprep0(cb);
  // k norm + RoPE of the commit rows: unit u = (layer u / B, request slot u % B) on CTA grid - 1 -
  // u % grid (the next kernel starts its first work on the low CTAs), warp j takes the request's
  // row j (below its commit rows) once both k tiles of the layer landed for the request's pass
  {
    int const B = e.misc->requests;
    for (int u = c.grid - 1 - c.cta; u < kLayers * B; u += c.grid) {
      int const l = u / B, b = u % B, p = kv_pass_of(e.misc->tokens, kCommitRows * b);
      if (c.tid < 2 * sk_max_contributors(kGemmKv)) {
        int const tile = kKvTilesPerLayer * l + c.tid / sk_max_contributors(kGemmKv),
                  j = c.tid % sk_max_contributors(kGemmKv);
        if (j < sk_contributors(kGemmKv, tile, c.grid)) {
          uint32_t const *w = kv_done_word(c.scratch, p, tile, j);
          uint32_t v =
              ld_relaxed_gpu(w); // (relaxed polls, then this thread's acquire-only fence below)
          if (v != c.epoch) {
            unsigned long long const start = globaltimer();
            do {
              check_deadline(start);
              v = ld_relaxed_gpu(w);
            } while (v != c.epoch);
          }
          fence_acquire_gpu(); // the polling thread completes the acquire itself before the barrier
                               // passes the order on
        }
      }
      consumer_sync();
      fence_acquire_gpu(); // every thread's raw-k loads follow the tiles' done words (the polling
                           // threads' acquires, the barrier, the fence)
      if (c.warp < e.misc->crows[b])
        commit_k_row(c, l, b, c.warp);
    }
  }
  // (this call's commit generation is published by CTA 0's weight-stream thread, above)
  kernel_exit(c);
}

} // namespace

cudaError_t configure_commit() {
  return cudaFuncSetAttribute(commit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              kSmemBytes);
}

cudaError_t launch_commit(Args const &args, CommitArgs const &commit, void const *state,
                          cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  commit_kernel<<<plan->grid, kThreads, kSmemBytes, stream>>>(
      args, commit, *plan_maps(const_cast<void *>(state)), *plan);
  return cudaGetLastError();
}
} // namespace dspark_draft
