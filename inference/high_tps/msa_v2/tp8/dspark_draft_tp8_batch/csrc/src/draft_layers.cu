// Batched DSpark draft on 8 tensor-parallel ranks: design of the draft step.
//
// Network and step
//   The draft is a 5-layer decoder that proposes 7 tokens per step per request. One call serves B
//   <= 64 requests at once: the 7 block rows of every request (the anchor and six mask tokens at
//   positions P .. P + 6) form one activation matrix of 7 B rows; every rank runs the identical
//   computation on its tensor-parallel shard (16 of the 128 query heads, one replicated KV head of
//   256, 2560 of the 20480 FFN channels, 25008 of the 200064 vocab rows) and every rank produces
//   bit-identical ids. One step is one chain of launches on the caller's stream: the commit kernel
//   (a plain launch: it starts once the stream's previous work completed), then one kernel per
//   layer running its ATTN then its FFN phase and the head kernel, each a programmatic dependent of
//   the kernel before (a host-driven draft's first layer kernel is a plain launch):
//     COMMIT    the context K / V of the accepted verify rows of every request: fc over the five
//               target feature rows (column-parallel, 896 outputs per rank), hidden_norm (tagged
//               records of every rank's fc outputs and a norm of every row on every rank up to
//               kCommitRecTokens rows, owner-distributed above), then per layer k = k_norm(W_k h) +
//               RoPE and v = W_v h into the request's ring rows; a device-resident step's commit
//               kernel also runs layer 0's embedding norm, qkv pass and QPREP (draft_commit.cu);
//     ATTN(l)   TP sum + residual + input norm -> qkv -> q / k norm + RoPE once per row (QPREP) ->
//               sliding-window attention items (request, 256 keys) with the block scores -> combine
//               (one warp per (request, rows, dims) unit) -> o_proj;
//     FFN(l)    TP sum + residual + post norm -> gate_up -> SwiGLU -> down partial;
//     HEAD      TP sum + residual + final norm -> lm_head -> 7 markov steps per request (the
//               requests in parallel, each request's per-rank aggregation on its own warp).
//   The arithmetic of a request never depends on the request count or on the other requests of the
//   call.
//
// Kernels and CTA roles
//   Every kernel is persistent with one CTA per SM and grid = SM count. A CTA has eight consumer
//   warps and three single-thread worker warps (the weight stream, the MMA issuer, the activation
//   stream). The GEMMs run on the tensor core (collective/op_gemm.cuh): every weight tile streams
//   exactly once per call over all CTAs (stream-K over (tile, 128-byte K stage)), the tokens form
//   the N dimension, the partial sums of a tile are reduced in a fixed order. Each kernel allocates
//   the whole tensor memory at entry and frees it at exit.
//
// Hand-overs
//   Cross-CTA and cross-rank hand-overs go through a private arena per rank (IPC memory, zeroed
//   once) as cumulative release counters (one target per call generation), generation-tagged words,
//   and plain data the counters publish; the partial sums and the raw qkv rows stay in a local
//   scratch. TP sums are a reduce-scatter (each o_proj / down tile's BF16 partial goes to the rank
//   owning its columns as tagged records) followed by the owner's sender-order sum of its columns,
//   broadcast to every rank as tagged records, and every rank's norm of every row into its own
//   activation buffer (op_norm.cuh).

#include "collective/op_combine.cuh"
#include "collective/op_entry.cuh"
#include "collective/op_head.cuh"
#include "collective/op_norm.cuh"

namespace dspark_draft {
namespace {

constexpr uint32_t kStepKernels =
    kLayers + 1; // the kernels of one draft step that read the step generation (layers, head)

// The layer GEMM jobs.
__device__ __forceinline__ GemmJob layer_job(Args const &a, SmemMisc const *misc, int g,
                                             int layer) {
  GemmJob j{};
  j.g = g;
  j.layer = layer;
  j.token0 = 0;
  j.tokens = misc->tokens;
  j.cap = kRowsCap;
  LayerArgs const &la = a.layer[layer];
  uint8_t *arena = a.arena[a.rank];
  switch (g) {
  case kGemmQkv:
    j.a = la.qkv;
    j.b = act_dist(arena, 2 * layer); // the activation of norm stage 2 l (input norm)
    break;
  case kGemmO:
    j.a = la.o;
    j.b = arena + kActAttn;
    break;
  case kGemmGateUp:
    j.a = la.gate_up;
    j.b = act_dist(arena, 2 * layer + 1); // the activation of norm stage 2 l + 1 (post norm)
    break;
  default:
    j.a = la.down;
    j.b = arena + kActSwi;
    break;
  }
  return j;
}
__device__ __forceinline__ GemmJob lm_job(Args const &a, HeadArgs const &h, SmemMisc const *misc) {
  GemmJob j{};
  j.g = kGemmLm;
  j.layer = 0;
  j.token0 = 0;
  j.tokens = misc->tokens;
  j.cap = kRowsCap;
  j.a = h.lm_head;
  j.b = a.arena[a.rank] + kOutBlocks;
  return j;
}
// The final rows' stage blocks unpacked into the row-major `hidden` rows the host reads (no later
// kernel of the step reads them): the head's activation-stream warp, once it issued its last
// lm_head B copy (off the consumers' path to the markov steps; the kernel ends after it). Every
// lane first acquires the final rows' counter itself (lane 0 waited for it).
__device__ void unpack_hidden_warp(Ctx &c) {
  (void)ld_acquire_gpu(counter(c.arena, kCntAct + kSumStages - 1));
  int const tokens = c.misc->tokens;
  uint8_t const *blk = c.arena + kOutBlocks;
  uint8_t *out = c.arena + kOut;
  int const chunks = tokens * (kHidden * 2 / 16), stride = c.grid * 32;
  constexpr int kBatch = 8; // a lane's chunks loaded together before their stores
  for (int i0 = c.cta * 32 + c.lane; i0 < chunks; i0 += kBatch * stride) {
    uint4 v[kBatch];
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
      int const i = i0 + k * stride;
      if (i < chunks)
        v[k] = __ldcg(reinterpret_cast<uint4 const *>(
            blk + act_data_off(kRowsCap, i / (kHidden * 2 / 16), (i % (kHidden * 2 / 16)) * 16)));
    }
#pragma unroll
    for (int k = 0; k < kBatch; ++k) {
      int const i = i0 + k * stride;
      if (i < chunks)
        *reinterpret_cast<uint4 *>(out + size_t(i / (kHidden * 2 / 16)) * kHidden * 2 +
                                   (i % (kHidden * 2 / 16)) * 16) = v[k];
    }
  }
}
// The stage's activation counter: system scope where other ranks' owner CTAs arrive (owner norms),
// GPU scope where every arrival is one of this rank's CTAs (the embedding norm, the record norms of
// calls up to kLlTokens rows).
__device__ __forceinline__ BWait act_wait(Ctx const &c, int stage) {
  return BWait{counter(c.arena, kCntAct + stage),
               stage == 0 ? c.epoch * uint32_t(c.grid) : c.epoch * owner_arrivals(c.grid),
               stage != 0 && !ll_mode(c)};
}

// One layer as one persistent kernel: ATTN (input norm, qkv, attention, combine, o_proj) then FFN
// (post norm, gate_up, down). The FFN phase hands over from the ATTN phase exactly as a separate
// kernel would (counters, done words and tagged records; every CTA runs both phases in program
// order); the ring item, segment counts run on, and the weight stream refills the ring with
// gate_up's stages as soon as o's slots retire. Where a layer's input norm runs: in calls of at
// least kLateNormTokens rows the next layer's input norm (or the final norm) runs at the end of the
// layer kernel before it, right after its down pass, so its owner part starts as the reduce-scatter
// records arrive instead of after the kernel boundary; in smaller calls (the stage's latency is
// better hidden by the next kernel's qkv weight ring filling meanwhile) at the start of the kernel
// that consumes it. The same stage either way (it awaits the stage-done counter of the down pass
// when it runs in the producing kernel); no value changes. The choice depends only on the call's
// token count read from the request table.
constexpr int kLateNormTokens = 64;
// Calls of at least this many rows (30 requests) release the ring space to o_proj's streams after
// the combine (layer_kernel), smaller calls before it; gate_up's weight stream resumes after the
// post-attention norm stage (go2) and down's after the CTA's gate_up finalize (go4) always.
constexpr int kLateGoTokens = 30 * kRows;
__device__ __forceinline__ bool late_norm(SmemMisc const *misc) {
  return misc->tokens >= kLateNormTokens;
}
// A call's token count is kRows x its request count: a stage placed at the start of its consuming
// kernel (fewer than kLateNormTokens rows) always hands its sums over in the unpacked form, a stage
// placed at the end of the producing kernel (at least kLateNormTokens rows, so at least the next
// multiple of kRows) always in the packed form; those call sites compile only that form
// (norm_stage_tp<kUnpackedForm / kPackedForm>), the post-attention norm both.
static_assert(kLateNormTokens - 1 <= kPackMinTokens &&
                  (kLateNormTokens + kRows - 1) / kRows * kRows > kPackMinTokens,
              "early stages unpacked, late stages packed");
// The lm_head stage blocks a head CTA moves into L2 beyond its full weight ring (a cache hint: the
// head's weight stream reads them from L2 once its MMAs free ring slots), at most this many stages
// ahead of the ring's next copy (gemm_stream_lm_l2): in calls whose final norm runs at the head's
// start (fewer than kLateNormTokens rows; the norm's duration covers the ring's copies and these),
// and in calls whose final norm ran in the last layer kernel up to kHeadRunAheadMaxTokens rows (B
// 10 .. 32), whose lm_head pass starts with its operand ready and is bound by the weight stream
// (its stage loop issues an MMA chain shorter than a stage block's HBM share). Larger calls (more
// MMA work per stage) issue their copies unpaced, without the run-ahead.
constexpr int kHeadL2Stages = 24;
constexpr int kHeadRunAheadMaxTokens = 224;
static_assert(kLateNormTokens <= kHeadRunAheadMaxTokens,
              "every call whose final norm runs at the head's start takes the run-ahead");
// In calls of fewer than 2 x kLateNormTokens = 128 rows the qkv, o_proj and gate_up passes' weight
// copies, and down's in calls of at most 32 rows, go out at most one per kWeightPace SM cycles per
// CTA (gemm_stream); every other layer copy goes out unpaced. The pace is a per-CTA rate cap
// derived from hardware rates, not from the call: one CTA per SM, so the grid requests at most grid
// x 16.5 KB (one MXFP8 stage block) per kWeightPace cycles -- on 148 SMs at about 1.9 GHz about 8.5
// TB/s, at or a little above the HBM rate (the HBM share of one 16.5 KB block per SM at ~8 TB/s is
// about 0.31 us, ~600 cycles). A ring refill then keeps HBM busy behind a short queue instead of
// queueing a whole ring of every CTA's copies at once ahead of the latency-bound hand-offs running
// beside it (the input norm at the kernel's start, the combine, the gate_up finalize, the
// post-attention norm stage for gate_up's copies released at its start (go2)). In calls of more
// than kRunAheadMinTokens rows a paced stream also moves the stages beyond its ring into L2 at the
// pace while the ring is full (gemm_stream<true, true>). The value is the same for every request
// count and every call (no state across calls); it changes issue times only: each pace wait is
// bounded by the pace and awaits no other party, and the copies, slots and order are the same.
constexpr long long kWeightPace = 560;
// The head's lm_head stream (calls of at most kHeadRunAheadMaxTokens rows: gemm_stream_lm_l2 with
// the run-ahead) issues at most one 16 KB (BF16) stage block per kHeadPace SM cycles per CTA: about
// 0.7 of the HBM share of a 16 KB block per SM (~580 cycles on the estimate above), so the
// bandwidth-bound lm_head stream keeps a queue ahead of HBM (once the norm stage beside its start
// is past, in calls whose final norm runs there); the same copies and prefetches, in the same
// order; only their issue times change.
constexpr long long kHeadPace = 400;

// `kHostL0`: the first layer kernel of a host-driven draft (Args::loop 2), the only launch whose
// layer-0 work includes the embedding norm (stage 0): in a device-resident step (loop 1) the step's
// commit kernel runs layer 0's embedding norm, qkv pass and QPREP for every request count
// (commit_runs_qkv0: B <= kCommitQkvMaxB = kBatchCap), so the instantiation every other launch uses
// does not carry the embedding-norm code (code it would never run).
template <bool kHostL0>
__global__ void __launch_bounds__(kThreads, 1)
    layer_kernel(const __grid_constant__ Args a, const __grid_constant__ WeightMaps maps,
                 const __grid_constant__ PlanState plan, int layer) {
  Entry const e = kernel_entry(a, false);
  Ctx c = consumer_ctx(a, e);
  RingGeom const ring = ring_geom(e.misc->tokens, false, smem_u32(e.smem + kSmemRing));
  uint32_t item = 0,
           segments = 0; // the ring item and tile segment counts (each role thread its own copy)
  GemmJob const qkv = layer_job(a, e.misc, kGemmQkv, layer),
                o = layer_job(a, e.misc, kGemmO, layer);
  GemmJob const gu = layer_job(a, e.misc, kGemmGateUp, layer),
                down = layer_job(a, e.misc, kGemmDown, layer);
  bool const qkv_done =
      layer == 0 &&
      commit_runs_qkv0(a, e.misc); // the step's commit kernel ran layer 0's norm and qkv
  if (c.warp != kStreamWarp)
    pdl_enter();
  // The worker warps run the layer's four passes (qkv unless the commit kernel ran it, o, gate_up,
  // down) as one loop over the GEMM kind: one copy of each worker's pass code, warm in the
  // instruction caches after the layer's first pass.
  static_assert(kGemmQkv == 0 && kGemmO == 1 && kGemmGateUp == 2 && kGemmDown == 3,
                "the layer passes in kind order");
  if (c.warp == kStreamWarp) {
    fence_proxy_async_global_only(); // the weights' stage blocks (generic stores of the plan's
                                     // relayout), then the bulk copies
#pragma unroll 1
    for (int g = qkv_done ? kGemmO : kGemmQkv; g <= kGemmDown; ++g) {
      if (g == kGemmO)
        mbar_wait(smem_u32(&e.misc->go), 0); // the attention phase freed the ring space
      if (g == kGemmGateUp)
        mbar_wait(smem_u32(&e.misc->go2),
                  0); // (gate_up's stages after the post-attention norm stage)
      if (g == kGemmDown)
        mbar_wait(smem_u32(&e.misc->go4), 0); // (down's stages after this CTA's gate_up finalize)
      long long const pace =
          e.misc->tokens < 2 * kLateNormTokens && (g != kGemmDown || e.misc->tokens <= 32)
              ? kWeightPace
              : 0ll; // (calls under 128 rows: every pass but down, down up to 32 rows)
      if (pace > 0 && e.misc->tokens > kRunAheadMinTokens) // (with the L2 run-ahead)
        gemm_stream<true, true>(layer_job(a, e.misc, g, layer), a, ring, e.misc, item, c.cta,
                                c.grid, c.lane, pace);
      else
        gemm_stream<true>(layer_job(a, e.misc, g, layer), a, ring, e.misc, item, c.cta, c.grid,
                          c.lane, pace);
    }
    pdl_wait();
    return;
  }
  if (c.warp == kStreamBWarp) {
#pragma unroll 1
    for (int g = qkv_done ? kGemmO : kGemmQkv; g <= kGemmDown; ++g) {
      if (g == kGemmO)
        mbar_wait(smem_u32(&e.misc->go), 0);
      BWait const bw =
          g == kGemmQkv ? act_wait(c, 2 * layer)
          : g == kGemmO
              ? BWait{counter(c.arena, kCntAttnAct + layer), c.epoch * uint32_t(c.grid), false}
          : g == kGemmGateUp ? act_wait(c, 2 * layer + 1)
                             : BWait{counter(c.arena, kCntSwi + layer),
                                     c.epoch * uint32_t(plan.contributors[kGemmGateUp]), false};
      gemm_stream_b(layer_job(a, e.misc, g, layer), ring, e.misc, item, c.cta, c.grid, c.lane, bw);
    }
    return;
  }
  if (c.warp == kIssueWarp) {
#pragma unroll 1
    for (int g = qkv_done ? kGemmO : kGemmQkv; g <= kGemmDown; ++g) {
      gemm_issue_pass<kMxOnly>(layer_job(a, e.misc, g, layer), e.misc, ring, item, segments, c.cta,
                               c.grid, c.lane);
      if ((g == kGemmO || g == kGemmDown) && c.lane == 0) // the o / down pass's stage-done arrival
        stage_done_arrive(e.misc, c.arena, item, g == kGemmO ? 2 * layer + 1 : 2 * layer + 2);
    }
    return;
  }
  // ---- ATTN ----
  if (!qkv_done) {
    if (layer == 0) {
      if constexpr (kHostL0)
        norm_embedding(c, c.misc->tokens);
      else
        __trap(); // launch fault: layer 0 without the embedding norm runs only after a commit
                  // kernel that ran layer 0's qkv (a host-driven draft's layer 0 is kHostL0)
    } else if (!late_norm(c.misc)) // (otherwise the layer kernel before ran it; else its owner part
                                   // ran there and its row part here)
      norm_stage_tp<kUnpackedForm, kRowPart>(c, 2 * layer, a.layer[layer].input_norm,
                                             true); // (its producer and its owner part
                                                    // ran in the kernel before)
    gemm_pass<false, true>(c, qkv, item, segments, 2 * layer, counter(c.arena, kCntQkv + layer));
  }
  AttnPhases ph{
      0u}; // the attention barriers' phase parities (the barriers start at phase 0 in every kernel)
  int const parts = attention_phase(c, maps, layer, c.epoch * uint32_t(plan.contributors[kGemmQkv]),
                                    o, ph, qkv_done);
  // the ring space is free again: every consumer's generic accesses of it (and the items' MMAs,
  // waited for) precede the streams' bulk copies into it (proxy fence, barrier, then the arrival
  // the streams wait for). In calls of at least kLateGoTokens rows the arrival follows the combine
  // (its closing barrier): o_proj's weight stream then refills the ring after the combine's partial
  // loads instead of during them (a long, bandwidth-bound combine at these sizes) -- except in
  // calls whose combine units take two full rounds of the grid's warps or more, where it comes as
  // warp 0 starts its last round (combine_phase: its own barrier after the fence), so the refill
  // overlaps that round; smaller calls release it before.
  fence_proxy_async_smem();
  bool const go_late = c.misc->tokens >= kLateGoTokens; // (CTA-uniform: the call's token count)
  if (!go_late) {
    consumer_sync();
    if (c.tid == 0)
      mbar_arrive(smem_u32(&e.misc->go));
  }
  combine_phase(c, layer, parts,
                go_late ? &e.misc->go : nullptr); // (late: the arrival during or after the combine)
  gemm_pass<false, true>(c, o, item, segments, 2 * layer + 1, nullptr);
  // ---- FFN ----
  // gate_up's weight stream refills the ring only after this CTA's o_proj finalize (its HBM burst
  // would delay the finalize's hand-off; one go2 phase per kernel): in calls of fewer than 2 x
  // kLateNormTokens = 128 rows (at most one token per CTA in the stage on grids of at least 128
  // CTAs; tokens c, c + grid, .. on smaller ones) as the stage starts (paced, gemm_stream), so the
  // stage's own CTAs hold gate_up's first stages when it ends; in larger calls, where CTAs run the
  // stage's record hand-off for one or more tokens each beside a packed-record exchange, after the
  // stage's closing barrier (unpaced)
  bool const early_go2 =
      c.misc->tokens < 2 * kLateNormTokens; // (CTA-uniform: the call's token count)
  if (early_go2 && c.tid == 0)
    mbar_arrive(smem_u32(&e.misc->go2));
  if (c.misc->tokens <=
      kPackMinTokens) // (each record form at a call site of its own: one contiguous copy per form)
    norm_stage_tp<kUnpackedForm>(c, 2 * layer + 1, a.layer[layer].post_norm);
  else
    norm_stage_tp<kPackedForm>(c, 2 * layer + 1, a.layer[layer].post_norm);
  if (c.misc->tokens >= 2 * kLateNormTokens &&
      c.tid == 0) // (!early_go2, re-read from the request count rather than kept live
                  // across the stage)
    mbar_arrive(smem_u32(&e.misc->go2));
  gemm_pass<false, true>(c, gu, item, segments, 2 * layer + 1, counter(c.arena, kCntSwi + layer));
  // down's weight stream refills the ring only now (this CTA's gate_up finalize is done), not
  // during gate_up's stream-K fixup and SwiGLU epilogue, whose partial traffic its HBM burst would
  // delay (the same copies; one go4 phase per kernel)
  if (c.tid == 0)
    mbar_arrive(smem_u32(&e.misc->go4));
  gemm_pass<false, true>(c, down, item, segments, 2 * layer + 2, nullptr);
  if (late_norm(c.misc)) // the next layer's input norm, or the final norm
    norm_stage_tp<kPackedForm>(c, 2 * layer + 2,
                               layer + 1 < kLayers ? a.layer[layer + 1].input_norm : a.final_norm);
  else if (layer + 1 < kLayers) // the next layer's input norm: its owner part here (the next kernel
                                // runs its row part)
    norm_stage_tp<kUnpackedForm, kOwnerPart>(c, 2 * layer + 2, nullptr);
  kernel_exit(c);
}

__global__ void __launch_bounds__(kThreads, 1)
    head_kernel(const __grid_constant__ Args a, const __grid_constant__ HeadArgs h,
                const __grid_constant__ WeightMaps maps) {
  // (the lm_head pass's first stages go out at entry: entry_stage_copies)
  Entry const e = kernel_entry_early(a, false, [&](uint8_t *smem, SmemMisc *misc) {
    entry_stage_copies(h.lm_head, kGemmLm, int(blockIdx.x), int(gridDim.x),
                       smem_u32(smem + kSmemRing), uint32_t(ring_a_bytes(true)), misc);
  });
  Ctx c = consumer_ctx(a, e);
  RingGeom const ring =
      ring_geom(e.misc->tokens, true, smem_u32(e.smem + kSmemRing)); // lm_head only: BF16 weights
  uint32_t item = 0,
           segments = 0; // the ring item and tile segment counts (each role thread its own copy)
  GemmJob const lm = lm_job(a, h, e.misc);
  if (c.warp != kStreamWarp)
    pdl_enter();
  if (c.warp == kStreamWarp) {
    fence_proxy_async_global_only(); // the weights' stage blocks (generic stores of the plan's
                                     // relayout), then the bulk copies
    // calls whose final norm runs here (fewer than kLateNormTokens rows) and calls of at most
    // kHeadRunAheadMaxTokens rows: the paced stream with the stages after the full ring into L2
    // (during the norm, or while the stage loop waits for its slots)
    gemm_stream_lm_l2(lm, ring, e.misc, item, c.cta, c.grid,
                      e.misc->tokens <= kHeadRunAheadMaxTokens ? kHeadL2Stages : 0, kHeadPace,
                      entry_stages(kGemmLm, c.cta, c.grid)); // (after the entry copies)
    if (c.lane == 0) { // the ring space is free once this CTA's last lm_head MMA retired: the
                       // markov operands go there
      if (item > 0u)
        mbar_wait(done_bar(e.misc, item - 1u), done_parity(item - 1u));
      head_load_w2(e.smem, e.misc, maps, c.cta, c.grid);
    }
    pdl_wait();
    return;
  }
  if (c.warp == kStreamBWarp) {
    gemm_stream_b(lm, ring, e.misc, item, c.cta, c.grid, c.lane, act_wait(c, kSumStages - 1));
    __syncwarp();
    unpack_hidden_warp(c);
    return;
  }
  if (c.warp == kIssueWarp) {
    gemm_issue_pass<kBf16Only>(lm, e.misc, ring, item, segments, c.cta, c.grid, c.lane);
    return;
  }
  if (c.tid == 0 && c.cta < e.misc->requests) // the anchor's markov w1 row (the first step's B
                                              // operand) into L2 (a cache hint)
    bulk_prefetch_l2(h.w1 + size_t(e.misc->anchor[c.cta]) * kMarkovRank, kMarkovRank * 2u);
  if (!late_norm(c.misc)) // (otherwise the last layer kernel ran the final norm)
    norm_stage_tp<kUnpackedForm>(c, kSumStages - 1, a.final_norm,
                                 true); // (its producer ran in the last layer kernel)
  gemm_pass<true>(c, lm, item, segments, 0, counter(c.arena, kCntLogits));
  // (CTA 0's thread 0: the count of the step's CTAs that read the generation, loaded ahead of the
  // markov steps -- every CTA of this kernel started long before -- and checked after them, so the
  // end of the step does not wait for its round trip)
  uint32_t starts = 0u;
  if (c.cta == 0 && c.tid == 0)
    starts = ld_relaxed_gpu(at<uint32_t>(c.arena, kStartWord));
  head_markov(c, h);
  // Every CTA of the step's kernels read this step's generation (each read it before releasing its
  // dependents, and this kernel started after all of them released); the next step starts after
  // this call ends.
  if (c.cta == 0 && c.tid == 0) {
    uint32_t const target = c.epoch * kStepKernels * uint32_t(c.grid);
    if (int32_t(starts - target) < 0)
      wait_count(at<uint32_t>(c.arena, kStartWord),
                 target); // (polls until the count is in, then the acquire-only fence)
    else
      fence_acquire_gpu(); // (the relaxed read above saw every arrival: the acquire-only fence, as
                           // wait_count closes)
    *reinterpret_cast<uint32_t volatile *>(c.arena + kCallWord) = c.epoch;
  }
  kernel_exit(c);
}

// A launch on the caller's stream: a programmatic dependent of the stream's previous kernel
// (`programmatic`), or a plain launch (it starts once its predecessor completed).
template <class Kernel, class... P>
cudaError_t launch_pdl(bool programmatic, Kernel kernel, int grid, int smem, cudaStream_t stream,
                       P... params) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(grid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  config.numAttrs = programmatic ? 1 : 0;
  return cudaLaunchKernelEx(&config, kernel, params...);
}

// Tensor maps: K-major rows of `k_bytes` bytes, `rows` rows, boxes of {64 bytes, box_rows}, 64-byte
// swizzle (the markov operands).
bool encode_rows(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap *map, void const *base,
                 size_t k_bytes, size_t rows, int box_rows, bool weights) {
  cuuint64_t const dims[2] = {cuuint64_t(k_bytes), cuuint64_t(rows)};
  cuuint64_t const strides[1] = {cuuint64_t(k_bytes)};
  cuuint32_t const box[2] = {cuuint32_t(kSw64), cuuint32_t(box_rows)};
  cuuint32_t const elements[2] = {1, 1};
  return encode(map, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void *>(base), dims, strides, box,
                elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                weights ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// Tensor map of the commit's aux rows: bf16 [rows][kHidden], boxes {64 values (128 B), box_rows},
// 128-byte swizzle (the shared-memory image of an activation stage block's rows).
bool encode_aux(PFN_cuTensorMapEncodeTiled_v12000 encode, CUtensorMap *map, void const *base,
                size_t rows, int box_rows) {
  cuuint64_t const dims[2] = {cuuint64_t(kHidden), cuuint64_t(rows)};
  cuuint64_t const strides[1] = {cuuint64_t(kHidden) * 2};
  cuuint32_t const box[2] = {cuuint32_t(kStageK / 2), cuuint32_t(box_rows)};
  cuuint32_t const elements[2] = {1, 1};
  return encode(map, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void *>(base), dims, strides,
                box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}
// ---- weight stage blocks ----
// Thread per 16-byte chunk of the output: block (tile, stage), row r (0 .. 127), chunk c (0 .. 7)
// <- codes[row(tile, r)][128 stage
// + 16 c ..], placed at the 128-byte swizzle position of (r, c); rows beyond n are zero. The scale
// threads (one per row) append the row's four codes of the stage.
__global__ void relayout_kernel(uint8_t const *codes, uint8_t const *sf, uint8_t *out, int n, int k,
                                int tiles, int stages, bool mx, bool gate_up) {
  size_t const block = mx ? kStageBlockMx : kStageBlockCodes;
  size_t const i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t const chunks = size_t(tiles) * stages * kTileRows * 8;
  if (i < chunks) {
    int const c = int(i & 7), r = int((i >> 3) & (kTileRows - 1));
    size_t const bs = i >> 10; // (tile, stage)
    int const tile = int(bs / stages), ks = int(bs % stages);
    int const row = gate_up
                        ? (r < kTileRows / 2 ? tile * (kTileRows / 2) + r
                                             : n / 2 + tile * (kTileRows / 2) + r - kTileRows / 2)
                        : tile * kTileRows + r;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (row < n)
      v = *reinterpret_cast<uint4 const *>(codes + size_t(row) * k + size_t(ks) * kStageK + 16 * c);
    *reinterpret_cast<uint4 *>(out + bs * block + swz128_off(r, c)) = v;
  } else if (mx && i < chunks + chunks / 8) {
    size_t const j = i - chunks; // (tile, stage, row)
    int const r = int(j & (kTileRows - 1));
    size_t const bs = j >> 7;
    int const tile = int(bs / stages), ks = int(bs % stages);
    int const row = gate_up
                        ? (r < kTileRows / 2 ? tile * (kTileRows / 2) + r
                                             : n / 2 + tile * (kTileRows / 2) + r - kTileRows / 2)
                        : tile * kTileRows + r;
    uint32_t v = 0;
    if (row < n)
      v = *reinterpret_cast<uint32_t const *>(sf + size_t(row) * (k / kScaleBlock) +
                                              4 * ks); // the four groups of the stage
    *reinterpret_cast<uint32_t *>(out + bs * block + kStageBlockCodes + sf_atom_off(r, 0)) = v;
  }
}
} // namespace

size_t scratch_bytes() { return kScratchTotalBytes; }

size_t stage_blocks_bytes(int n, int k, bool mx) {
  int const tiles = (n + kTileRows - 1) / kTileRows, stages = k / kStageK;
  return size_t(tiles) * stages * (mx ? kStageBlockMx : kStageBlockCodes);
}
cudaError_t relayout_weight(void const *codes, void const *sf, void *out, int n, int k, bool mx,
                            bool gate_up, cudaStream_t stream) {
  if (k % kStageK != 0 || (gate_up && (n % kTileRows != 0)))
    return cudaErrorInvalidValue;
  int const tiles = (n + kTileRows - 1) / kTileRows, stages = k / kStageK;
  size_t const chunks = size_t(tiles) * stages * kTileRows * 8;
  size_t const threads = chunks + (mx ? chunks / 8 : 0);
  relayout_kernel<<<unsigned((threads + 255) / 256), 256, 0, stream>>>(
      static_cast<uint8_t const *>(codes), static_cast<uint8_t const *>(sf),
      static_cast<uint8_t *>(out), n, k, tiles, stages, mx, gate_up);
  return cudaGetLastError();
}

cudaError_t configure_kernels(int device, int *needed_ctas, int *resident_ctas) {
  cudaError_t status;
  void const *kernels[] = {reinterpret_cast<void const *>(layer_kernel<false>),
                           reinterpret_cast<void const *>(layer_kernel<true>),
                           reinterpret_cast<void const *>(head_kernel)};
  for (auto const *k : kernels)
    if ((status = cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       kSmemBytes)) != cudaSuccess)
      return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  if ((status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, layer_kernel<false>,
                                                              kThreads, kSmemBytes)) != cudaSuccess)
    return status;
  *needed_ctas = properties.multiProcessorCount;
  *resident_ctas = per_sm * properties.multiProcessorCount;
  return cudaSuccess;
}

cudaError_t prepare_plan(Args const &args, HeadArgs const &head, CommitArgs const &commit,
                         void *state) {
  PlanState *plan = static_cast<PlanState *>(state);
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess)
    return status;
  if ((status = cudaDeviceGetAttribute(&plan->grid, cudaDevAttrMultiProcessorCount, device)) !=
      cudaSuccess)
    return status;
  if (plan->grid < kMinGrid || plan->grid > kMaxGrid)
    return cudaErrorInvalidConfiguration;
  for (int g = 0; g < kGemmKinds; ++g) {
    int sum = 0;
    for (int t = 0; t < gemm_tiles(g); ++t)
      sum += sk_contributors(g, t, plan->grid);
    plan->contributors[g] = sum;
  }
  void *entry = nullptr;
  cudaDriverEntryPointQueryResult query = cudaDriverEntryPointSymbolNotFound;
  if ((status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000,
                                                 cudaEnableDefault, &query)) != cudaSuccess)
    return status;
  if (entry == nullptr || query != cudaDriverEntryPointSuccess)
    return cudaErrorNotSupported;
  auto const encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
  WeightMaps *maps = plan_maps(state);
  if (!encode_rows(encode, &maps->w2, head.w2, size_t(kMarkovRank) * 2, kVocabShard, kTileRows,
                   true))
    return cudaErrorInvalidValue;
  for (int l = 0; l < kLayers;
       ++l) // the context K / V rows of every layer (the attention items' full panels)
    if (!encode_rows(encode, &maps->kv[2 * l], args.layer[l].k_cache, size_t(kHeadDim) * 2,
                     size_t(kBatchCap) * kCtxRing, kAttnPanelKeys, false) ||
        !encode_rows(encode, &maps->kv[2 * l + 1], args.layer[l].v_cache, size_t(kHeadDim) * 2,
                     size_t(kBatchCap) * kCtxRing, kAttnPanelKeys, false))
      return cudaErrorInvalidValue;
  for (int k = 0; k < kAuxBoxes; ++k) // the boxes a commit of up to aux_rows rows uses
    if ((8 << k) <= commit.aux_rows &&
        !encode_aux(encode, &maps->aux[k], commit.aux, size_t(kFeatures) * commit.aux_rows, 8 << k))
      return cudaErrorInvalidValue;
  return cudaSuccess;
}

// The draft step after its commit: 5 layer kernels (ATTN + FFN each), then HEAD, every launch a
// programmatic dependent of its predecessor.
cudaError_t launch_backbone(Args const &args, void const *state, cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  WeightMaps const *maps = plan_maps(const_cast<void *>(state));
  for (int l = 0; l < kLayers; ++l) {
    // the first kernel of a host-driven draft is a plain launch: its predecessor may be the
    // previous call's head kernel, which publishes the call generation at its end, and every kernel
    // reads the generation at entry (a device-resident step's layer-0 kernel follows the step's
    // commit kernel, which writes no generation word)
    bool const programmatic = l > 0 || args.loop == 1;
    cudaError_t status = args.loop != 1 && l == 0
                             ? launch_pdl(programmatic, layer_kernel<true>, plan->grid, kSmemBytes,
                                          stream, args, *maps, *plan, l)
                             : launch_pdl(programmatic, layer_kernel<false>, plan->grid, kSmemBytes,
                                          stream, args, *maps, *plan, l);
    if (status != cudaSuccess)
      return status;
  }
  return cudaSuccess;
}

cudaError_t launch_head_step(Args const &args, HeadArgs const &head, void const *state,
                             cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  return launch_pdl(true, head_kernel, plan->grid, kSmemBytes, stream, args, head,
                    *plan_maps(const_cast<void *>(state)));
}
} // namespace dspark_draft
