// DSpark draft on the kTp = 8 tensor-parallel ranks of one node: design of the draft step.
//
// Network and step
//   The draft is a 5-layer decoder that proposes 7 tokens per step for one greedy request. Every
//   rank runs the identical computation on its tensor-parallel shard (16 of the 128 query heads,
//   one replicated KV head of dimension 256, 2560 of the 20480 FFN channels, 25008 of the 200064
//   vocab rows) and every rank produces bit-identical ids. One draft step is one chain of
//   programmatically dependent launches on the caller's stream:
//     COMMIT    the context K / V of the accepted verify rows: fc over the five target feature rows
//               (column-parallel, 896 outputs per rank, all-gathered), hidden_norm, then per layer
//               k = k_norm(W_k h) + RoPE and v = W_v h written to the layer's context cache rows
//               (BF16, row = absolute position) (draft_commit.cu);
//     ATTN(l)   TP sum + residual + input norm -> MXFP8 qkv -> q / k norm + RoPE -> sliding-window
//               attention over the context rows and the block's own 7 rows -> combine -> o_proj
//               partial, for l = 0 .. 4;
//     FFN(l)    TP sum + residual + post norm -> gate_up -> SwiGLU (alpha 1.702, limit 7) -> down
//               partial;
//     HEAD      TP sum + residual + final norm -> lm_head -> 7 sequential markov steps with an
//               8-rank (max value, lowest id) exchange (op_head.cuh).
//   ATTN(l) and FFN(l) are the two phases of one kernel image (layer_kernel), so that is 12
//   launches per step. The block is the anchor token and six mask tokens at positions P .. P + 6.
//
// Kernels and CTA roles
//   Every kernel is persistent with one CTA per SM and grid = SM count, so the whole GPU belongs to
//   the step while it runs; the caller must not run other kernels concurrently with the chain. A
//   CTA has eight consumer warps and one weight-stream warp. The weight-stream warp issues every
//   weight stage of its kernel (TMA into a shared-memory ring, mbarrier slots) from kernel entry
//   on, before any griddepcontrol.wait: the weights are plan constants, so the next kernel's
//   weights stream while the previous kernel's tail runs. An issue gate (a named barrier) holds the
//   first weight copy until the consumers have issued their own latency-critical loads (norm
//   weights, embedding rows, aux rows), which therefore go first. Each kernel reads the step
//   generation at entry and triggers its dependents right after, so a dependent grid becomes
//   resident as SMs free up. Shared memory is planned per kernel: the layer kernel uses the ATTN
//   plan in both phases (a 4-stage ring whose last slot is also the attention slice), the HEAD a
//   4-stage lm_head ring next to its markov rows, the commit a GEMM-only plan with a 4-stage ring.
//
// Hand-overs
//   All cross-kernel, cross-CTA and cross-rank hand-overs go through a private arena per rank (32
//   MiB, mapped by every peer through CUDA IPC, zeroed once at plan time and never cleared per
//   call) as generation-tagged words and release / acquire counters.
//   Nothing is cleared between calls: every word carries the generation of the call that wrote it.
//   Only the first ATTN kernel waits for its predecessor with griddepcontrol.wait (it reads the
//   context rows the commit wrote); every later kernel proves its inputs by counter acquires and
//   tag checks. Polling loops back off with short sleeps and give up after a deadline.
//   - TP sums (o_proj and down partials) are one-shot: the epilogue of the producing GEMM pushes
//     each unit's BF16 pairs to every rank, and the consuming kernel's norm items add the kTp
//     senders of their columns in rank order in FP32 and round to BF16 (op_tp_norm.cuh), with no
//     owner reduction and no all-gather hop.
//   - The norm of a stage is distributed: item = (token row, 32-column group), 32 items per CTA on
//     the lowest CTAs (the earliest resident ones), eight threads per item. Each item's sum of
//     squares is a tagged word; the row totals come from the 224 item words in one fixed tree, so
//     every CTA and rank computes identical bits. The normed MXFP8 activation is written with plain
//     stores, announced by one release arrival per CTA on the stage counter, and copied into the
//     GEMM's shared rows with bulk copies once the counter is complete. Stage 0 (the embedding
//     rows) needs no exchange because the table is replicated; in the device-resident step it runs
//     in the commit kernel.
//   - The SwiGLU rows go from gate_up to down as plain BF16 rows plus a per-layer counter; down
//     quantizes them to MXFP8.
//   - The attention output goes to o_proj as LL4 words (32-bit payload, generation in the high
//     half).
//
// Numerics
//   GEMMs are MXFP8 W8A8: E4M3 weights with UE8M0 scales per 32 values, activations quantized
//   dynamically per 32 values. The mainloop issues all shared loads of a stage first and releases
//   the ring slot early. It forms each group's product as two exact f16 MMAs, applies the two group
//   scales to the FP32 result and accumulates in FP32 with packed f32x2 FMAs. The eight warp sums
//   are added in warp order. This file is compiled with FMA contraction allowed. Attention uses
//   split-KV chunks of 64 keys over the 2048-key window, BF16 P in PV, an FP32 log-sum-exp merge,
//   and the block's 7 fresh keys merged in combine with FP32 block probabilities. lm_head runs BF16
//   mma.sync with FP32 accumulation, and the markov bias is bf16(f32(base) + f32(bf16(w2 .
//   w1[prev]))).
//
// Step inputs
//   Args::loop selects where the kernels of a step read the step's values:
//   - mode 2, the host-driven commit / draft: start, rows, anchor and P are launch arguments, so no
//     tensor-filling launches separate the commit from the draft;
//   - mode 1, the device-resident step: every kernel derives the values from the verify step's
//     control words (past_verify, accept_len, draft_tokens), so one captured graph per verify
//     parity serves every step;
//   - mode 0: the values come from the step tensors.
//   In modes 1 and 2 the kernels also mirror the values into the step tensors, off the critical
//   path. The HEAD kernel of a step publishes the step generation after every CTA of the step's
//   kernels has read it, so the next step can start.

#include "collective/op_attention.cuh"
#include "collective/op_combine.cuh"
#include "collective/op_head.cuh"
#include "collective/op_tp_norm.cuh"
#include "collective/op_weight_producer.cuh"

namespace dspark_draft {
namespace {

constexpr uint32_t kStepKernels = 2 * kLayers + 1; // the kernels of one draft step that read the
                                                   // step generation

struct Entry {
  uint8_t *smem;
  SmemMisc *misc;
};

// Every CTA: barrier / generation / step inputs into shared memory, then release the dependents.
// The weight-stream warp leaves right after the barrier init; it reads the generation and kv_len
// only after misc->entry.
__device__ Entry kernel_entry(Args const &a, SmemPlan const plan) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t *smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  SmemMisc *misc = reinterpret_cast<SmemMisc *>(smem + plan.misc);
  uint8_t *arena = a.arena[a.rank];
  int const tid = int(threadIdx.x);
  if (tid == 0) {
    init_ring(misc, plan.ring);
    mbar_init(smem_u32(&misc->go), 1);
    mbar_init(smem_u32(&misc->actbar), 1);
    mbar_init(smem_u32(&misc->attnfree), 1);
    mbar_init(smem_u32(&misc->entry), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  // the barriers are initialized: the weight-stream warp starts here (stream_weights); it reads the
  // generation and the step inputs only after misc->entry (below)
  __syncthreads();
  if (tid >= kConsumerThreads)
    return Entry{smem, misc};
  if (tid == 0) {
    // the generation and the step inputs leave together (one L2 round trip before the CTA barrier):
    // modes 1 / 2 derive every position, id and kv_len from one control word (or the launch
    // arguments) and the anchor
    uint32_t const gen = *reinterpret_cast<uint32_t volatile *>(arena + kCallWord);
    int64_t pos0 = 0, anchor = 0, mask = 0;
    if (a.loop == 1) { // the device-resident step: positions P + t, ids [anchor, mask x 6] from the
                       // control words
      int const nxt = 1 - a.prep.parity;
      pos0 = int64_t(a.prep.past_verify[nxt]);
      anchor = int64_t(a.prep.draft_tokens[nxt * 8]);
      mask = a.prep.mask_id;
    } else if (a.loop == 2) { // the launch arguments of draft_device
      pos0 = a.d_pos0;
      anchor = a.d_anchor;
      mask = a.d_mask;
    }
    misc->epoch = gen + 1u;
    if (a.loop == 1 || a.loop == 2) {
      misc->kv_len = int(pos0) + kRows;
#pragma unroll 1
      for (int t = 0; t < kRows; ++t) {
        misc->positions[t] = pos0 + t;
        misc->input_ids[t] = t == 0 ? anchor : mask;
      }
    } else {
      misc->kv_len = *a.kv_len;
    }
    mbar_arrive(smem_u32(&misc->entry)); // release: the generation and kv_len for the
                                         // weight-stream warp
    atomicAdd(at<uint32_t>(arena, kStartWord), 1u);
  }
  if (a.loop != 1 && a.loop != 2 && tid >= 32 &&
      tid < 32 + kRows) { // mode 0: the step tensors (warp 1, beside warp 0's loads)
    misc->positions[tid - 32] = a.positions[tid - 32];
    misc->input_ids[tid - 32] = a.input_ids[tid - 32];
  }
  consumer_sync();
  pdl_trigger(); // after the generation read (thread 0, before the barrier); the CTA's first
                 // trigger counts
  return Entry{smem, misc};
}

// The weight-stream warp of a layer kernel: GEMMs first .. last of `layer` (the ATTN pair also
// L2-prefetches the K / V rows of the CTA's attention chunks, producer).
template <int first, int last>
__device__ void stream_weights(Args const &a, WeightMaps const &maps, Entry const &e,
                               SmemPlan const plan, int layer) {
  Ring const ring{smem_u32(e.smem + kSmemRing), e.misc, uint32_t(plan.ring)};
  if (has_norm_items(int(blockIdx.x)))
    issue_gate_wait(); // the consumers' first critical loads go first
  producer<first, last>(a, maps, Producer{ring}, layer, int(blockIdx.x), int(gridDim.x),
                        int(threadIdx.x) - kConsumerThreads);
  int const lane = int(threadIdx.x) - kConsumerThreads;
  if (a.loop == 2 && first == kGemmQkv && layer == 0 && blockIdx.x == 0 && lane < kRows) {
    // draft_device's step tensors (no kernel of the step reads them in this mode), after the CTA's
    // last weight stage
    PrepArgs const &pa = a.prep;
    if (lane == 0) {
      *pa.kv_len = int32_t(a.d_pos0) + kRows;
      *pa.anchor = a.d_anchor;
    }
    pa.positions[lane] = a.d_pos0 + lane;
    pa.input_ids[lane] = lane == 0 ? a.d_anchor : a.d_mask;
  }
}

__device__ Ctx consumer_ctx(Args const &a, Entry const &e, SmemPlan const plan) {
  int const tid = int(threadIdx.x);
  Ring const ring{smem_u32(e.smem + kSmemRing), e.misc, uint32_t(plan.ring)};
  Ctx c{a,
        a.arena[a.rank],
        e.smem + plan.shift,
        e.misc,
        e.misc->epoch,
        int(blockIdx.x),
        int(gridDim.x),
        tid,
        tid / 32,
        tid % 32,
        Consumer{ring}};
  // the kernel's first norm stage arrives on the issue gate (stream_weights / head_stream wait for
  // it): CTAs with norm items only
  c.issue_gate = has_norm_items(c.cta);
  c.asmem = e.smem; // the attention slices: from the unshifted base (kPlanAttn: over the ring's
                    // last slot)
  return c;
}

// ATTN(l) (ffn = 0): TP sum + input norm -> qkv -> attention -> combine -> o_proj partial; FFN(l)
// (ffn = 1): TP sum + post norm -> gate_up (SwiGLU) -> down partial. The two phases are one kernel
// image (layer_kernel, `ffn` selects the phase at run time): they share their norm stage (one call
// site), the entry, the weight-ring and wait code, so the SM instruction cache keeps one copy of
// that code across the ATTN -> FFN -> ATTN launches of a step instead of two kernels' images. Both
// phases use the ATTN smem plan (the FFN phase's GEMM slices sit at the plan's shifted base).
__device__ void layer_body(Ctx &c, int layer, bool ffn) {
  if (!ffn) {
    stage_attention(c, layer);
    consumer_sync();
  }
  LayerArgs const &la = c.a.layer[layer];
  if (!ffn && layer == 0 && c.a.loop == 1) {
    // the device-resident step: norm stage 0 (the embedding rows) ran in this step's commit kernel
    // (commit_embed_norm); its activation is proven by the GEMM prologue's acquire of the stage
    // counter. The weight stream starts at once.
    if (c.issue_gate) {
      issue_gate_arrive();
      c.issue_gate = false;
    }
  } else {
    // stage 0 (ATTN(0)): the embedding rows (norm_dist's embed path runs for stage 0 only)
    norm_stage<false, true>(c, ffn ? 2 * layer + 1 : 2 * layer, ffn ? la.post_norm : la.input_norm,
                            nullptr);
  }
  gemm_phase_a(c, layer, ffn); // qkv | gate_up: one code copy (op_gemm_ops.cuh)
  if (ffn) {
    // cumulative release: gemm_phase_a's closing barrier orders the CTA's SwiGLU stores before it
    // (no store without a unit)
    if (c.tid == 0)
      red_add_release_gpu(swi_count(c.arena, layer), 1u);
    gemm_phase<kGemmDown>(c, layer);
  } else {
    if (layer == 0)
      pdl_wait(); // the commit kernel (the step's first predecessor) wrote the context K / V rows
    attention_phase(c, layer);
    // the attention slice over the ring's last slot is free: the CTA's generic stores of the slice
    // are ordered before the weight stream's next TMA write of the slot (fence.proxy.async), then
    // one arrival releases the slot's o_proj stage (producer)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    consumer_sync();
    if (c.tid == 0)
      mbar_arrive(smem_u32(&c.misc->attnfree));
    combine_phase(c, layer);
    gemm_phase<kGemmO>(c, layer);
  }
}

// ATTN(l) (ffn = 0; layer 0 with the embedding norm stage and the commit's PDL wait) and FFN(l)
// (ffn = 1), see layer_body.
__global__ void __launch_bounds__(kThreads, 1)
    layer_kernel(const __grid_constant__ Args a, const __grid_constant__ WeightMaps maps, int layer,
                 int ffn) {
  Entry const e = kernel_entry(a, kPlanAttn);
  if (int(threadIdx.x) >= kConsumerThreads) {
    if (ffn)
      stream_weights<kGemmGateUp, kGemmDown>(a, maps, e, kPlanAttn, layer);
    else
      stream_weights<kGemmQkv, kGemmO>(a, maps, e, kPlanAttn, layer);
    return;
  }
  Ctx c = consumer_ctx(a, e, kPlanAttn);
  layer_body(c, layer, ffn != 0);
}

__global__ void __launch_bounds__(kThreads, 1)
    head_kernel(const __grid_constant__ Args a, const __grid_constant__ HeadArgs h,
                const __grid_constant__ WeightMaps maps) {
  // The weight-stream warp leaves the entry right after the barrier init, before the generation
  // read (the markov_w2 rows and the lm_head stages are plan constants; head_stream reads no entry
  // data), and a CTA without final-norm items skips the issue gate (nothing latency-critical of its
  // own to protect), as in the layer kernels; item CTAs keep the gate.
  Entry const e = kernel_entry(a, kPlanHead);
  int const tid = int(threadIdx.x);
  int const group0 = head_group0(int(blockIdx.x), int(gridDim.x));
  int const ngroups = head_group0(int(blockIdx.x) + 1, int(gridDim.x)) - group0;
  if (tid >= kConsumerThreads) {
    if (has_norm_items(int(blockIdx.x)))
      issue_gate_wait(); // the final norm's gamma loads go first
    head_stream(h, maps, e.smem, e.misc, group0, ngroups, tid - kConsumerThreads);
    return;
  }
  Ctx c = consumer_ctx(a, e, kPlanHead);
  head_bias0_issue(c, h);
  norm_stage<true, false>(c, 2 * kLayers, a.final_norm, a.out);
  head_bias0(c, ngroups);
  head_lm(c, group0, ngroups);
  head_markov(c, h, group0, ngroups);
  // Every CTA of the step's kernels read this step's generation (each read it before releasing its
  // dependents, and this kernel started after all of them released); the next step starts after
  // this call ends.
  if (c.cta == 0 && c.tid == 0) {
    wait_count(at<uint32_t>(c.arena, kStartWord), c.epoch * kStepKernels * uint32_t(c.grid));
    *reinterpret_cast<uint32_t volatile *>(c.arena + kCallWord) = c.epoch;
  }
}

WeightMaps *plan_maps(void const *state) {
  uintptr_t const raw =
      reinterpret_cast<uintptr_t>(static_cast<PlanState const *>(state)->maps_raw);
  return reinterpret_cast<WeightMaps *>((raw + 127) & ~uintptr_t(127));
}

template <class Kernel, class... P>
cudaError_t launch_pdl(Kernel kernel, int grid, int smem, cudaStream_t stream, P... params) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(grid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attribute[1];
  attribute[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute[0].val.programmaticStreamSerializationAllowed = 1;
  config.attrs = attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, kernel, params...);
}
} // namespace

cudaError_t configure_kernels(int device, int *needed_ctas, int *resident_ctas) {
  cudaError_t status;
  struct {
    void const *kernel;
    int smem;
  } const kernels[] = {{reinterpret_cast<void const *>(layer_kernel), kPlanAttn.bytes},
                       {reinterpret_cast<void const *>(head_kernel), kPlanHead.bytes}};
  for (auto const &k : kernels)
    if ((status = cudaFuncSetAttribute(k.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       k.smem)) != cudaSuccess)
      return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  if ((status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, layer_kernel, kThreads,
                                                              kPlanAttn.bytes)) != cudaSuccess)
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
  if (plan->grid > 256 || (kLmGroups + plan->grid - 1) / plan->grid > kLmMaxGroups ||
      (kCommitRows * kMaxSfRow + plan->grid - 1) / plan->grid > 16 ||
      plan->grid * kNormItemsPerCta < kNormItems)
    return cudaErrorInvalidConfiguration; // the head's per-CTA slots and vocab rows, the commit's
                                          // norm items (16 per CTA)
  void *entry = nullptr;
  cudaDriverEntryPointQueryResult query = cudaDriverEntryPointSymbolNotFound;
  if ((status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000,
                                                 cudaEnableDefault, &query)) != cudaSuccess)
    return status;
  if (entry == nullptr || query != cudaDriverEntryPointSuccess)
    return cudaErrorNotSupported;
  auto const encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
  WeightMaps *maps = plan_maps(state);
  for (int l = 0; l < kLayers; ++l) {
    LayerArgs const &layer = args.layer[l];
    if (!GemmShape<kGemmQkv>::encode(encode, layer, l, maps) ||
        !GemmShape<kGemmO>::encode(encode, layer, l, maps) ||
        !GemmShape<kGemmGateUp>::encode(encode, layer, l, maps) ||
        !GemmShape<kGemmDown>::encode(encode, layer, l, maps))
      return cudaErrorInvalidValue;
  }
  {
    // lm_head shard: (128 bytes, kVocabShard rows, K blocks), boxes of 8 rows x kLmStageBlocks
    // blocks, 128-byte swizzle
    cuuint64_t const dims[3] = {cuuint64_t(kKBlock), cuuint64_t(kVocabShard),
                                cuuint64_t(kHidden * 2 / kKBlock)};
    cuuint64_t const strides[2] = {cuuint64_t(kHidden * 2), cuuint64_t(kKBlock)};
    cuuint32_t const box[3] = {cuuint32_t(kKBlock), 8u, cuuint32_t(kLmStageBlocks)};
    cuuint32_t const elements[3] = {1, 1, 1};
    if (encode(&maps->lm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint16_t *>(head.lm_head),
               dims, strides, box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE,
               CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return cudaErrorInvalidValue;
  }
  {
    // this rank's fc rows: (128 bytes, kFcRows rows, K blocks), boxes of 8 rows x kLmStageBlocks
    // blocks, 128-byte swizzle
    cuuint64_t const dims[3] = {cuuint64_t(kKBlock), cuuint64_t(kFcRows),
                                cuuint64_t(kAuxK * 2 / kKBlock)};
    cuuint64_t const strides[2] = {cuuint64_t(kAuxK * 2), cuuint64_t(kKBlock)};
    cuuint32_t const box[3] = {cuuint32_t(kKBlock), 8u, cuuint32_t(kLmStageBlocks)};
    cuuint32_t const elements[3] = {1, 1, 1};
    if (encode(&maps->fc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint16_t *>(commit.fc), dims,
               strides, box, elements, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
               CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

// The draft step after its commit: 5 x (ATTN, FFN), then HEAD, every launch a programmatic
// dependent of its predecessor.
cudaError_t launch_backbone(Args const &args, void const *state, cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  WeightMaps const *maps = plan_maps(state);
  for (int l = 0; l < kLayers; ++l) {
    cudaError_t status =
        launch_pdl(layer_kernel, plan->grid, kPlanAttn.bytes, stream, args, *maps, l, 0);
    if (status != cudaSuccess)
      return status;
    status = launch_pdl(layer_kernel, plan->grid, kPlanAttn.bytes, stream, args, *maps, l, 1);
    if (status != cudaSuccess)
      return status;
  }
  return cudaSuccess;
}

cudaError_t launch_head_step(Args const &args, HeadArgs const &head, void const *state,
                             cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  return launch_pdl(head_kernel, plan->grid, kPlanHead.bytes, stream, args, head,
                    *plan_maps(state));
}
} // namespace dspark_draft
