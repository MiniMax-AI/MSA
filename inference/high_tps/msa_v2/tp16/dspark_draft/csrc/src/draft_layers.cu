// DSpark draft on TP16: design of the draft step.
//
// Network and step
//   The draft is a 5-layer decoder that proposes 7 tokens per step for one greedy request. Every rank runs the identical
//   computation on its tensor-parallel shard (8 of the 128 query heads, one replicated KV head of dimension 256, 1280 of the
//   20480 FFN channels, 12504 of the 200064 vocab rows) and every rank produces bit-identical ids. One draft step is one
//   chain of programmatically dependent launches on the caller's stream:
//     COMMIT    the context K / V of the accepted verify rows: fc over the five target feature rows (column-parallel, 448
//               outputs per rank, all-gathered), hidden_norm, then per layer k = k_norm(W_k h) + RoPE and v = W_v h written to
//               the layer's context cache rows (BF16, row = absolute position) (draft_commit.cu);
//     ATTN(l)   TP16 sum + residual + input norm -> MXFP8 qkv -> q / k norm + RoPE -> sliding-window attention over the
//               context rows and the block's own 7 rows -> combine -> o_proj partial, for l = 0 .. 4;
//     FFN(l)    TP16 sum + residual + post norm -> gate_up -> SwiGLU (alpha 1.702, limit 7) -> down partial;
//     HEAD      TP16 sum + residual + final norm -> lm_head -> 7 sequential markov steps with a 16-rank (max value, lowest
//               id) exchange (op_head.cuh).
//   That is 12 launches per step. The block is the anchor token and six mask tokens at positions P .. P + 6.
//
// Kernels and CTA roles
//   Every kernel is persistent with one CTA per SM and grid = SM count, so the whole GPU belongs to the step while it runs;
//   the caller must not run other kernels concurrently with the chain. A CTA has eight consumer warps and one weight-stream
//   warp. The weight-stream warp issues every weight stage of its kernel (TMA into a shared-memory ring, mbarrier slots) from
//   kernel entry on, before any griddepcontrol.wait: the weights are plan constants, so the next kernel's weights stream while
//   the previous kernel's tail runs. An issue gate (a named barrier) holds the first weight copy until the consumers have
//   issued their own latency-critical loads (norm weights, embedding rows, aux rows), which therefore go first.
//   Each kernel reads the step generation at entry and triggers its dependents right after, so a dependent grid becomes
//   resident as SMs free up. Shared memory is planned per kernel: ATTN and HEAD use the full plan (attention leaves room for a
//   3-stage ring), FFN a GEMM-only plan with a 4-stage ring.
//
// Hand-overs
//   All cross-kernel, cross-CTA and cross-rank hand-overs go through a private fabric arena per rank (32 MiB, mapped by every
//   peer, zeroed once at plan time and never cleared per call) as generation-tagged words and release / acquire counters.
//   Nothing is cleared between calls: every word carries the generation of the call that wrote it. Only the first ATTN kernel
//   waits for its predecessor with griddepcontrol.wait (it reads the context rows the commit wrote); every later kernel proves
//   its inputs by counter acquires and tag checks. Polling loops back off with short sleeps and give up after a deadline.
//   - TP16 sums (o_proj and down partials) are a reduce-scatter plus an all-gather: rank r owns the columns
//     [448 r, 448 r + 448) of every row. The epilogue of the producing GEMM pushes each unit's BF16 pairs to the owner of its
//     columns; the owner adds the 16 senders in rank order in FP32, rounds to BF16 and broadcasts the sum with the items' sums
//     of squares. The owner reduction runs at the tail of the producing kernel, so the hop does not wait for the kernel
//     boundary.
//   - The norm of a stage is distributed: item = (token row, 32-column group), 32 items per CTA on the lowest CTAs (the
//     earliest resident ones), eight threads per item. Each item's sum of squares is a tagged word; the row totals come from
//     the 224 item words in one fixed tree, so every CTA and rank computes identical bits. The normed MXFP8 activation is
//     written with plain stores, announced by one release arrival per CTA on the stage counter, and copied into the GEMM's
//     shared rows with bulk copies once the counter is complete. Stage 0 (the embedding rows) needs no exchange because the
//     table is replicated.
//   - The SwiGLU rows go from gate_up to down as plain BF16 rows plus a per-layer counter; down quantizes them to MXFP8.
//   - The attention output goes to o_proj as LL4 words (32-bit payload, generation in the high half).
//
// Numerics
//   GEMMs are MXFP8 W8A8: E4M3 weights with UE8M0 scales per 32 values, activations quantized dynamically per 32 values. The
//   mainloop issues all shared loads of a stage first and releases the ring slot early. It forms each group's product as two
//   exact f16 MMAs, applies the two group scales to the FP32 result and accumulates in FP32 with packed f32x2 FMAs. The eight
//   warp sums are added in warp order. This file is compiled with FMA contraction allowed. Attention uses split-KV chunks of
//   64 keys over the 2048-key window, BF16 P in PV, an FP32 log-sum-exp merge, and the block's 7 fresh keys merged in combine
//   with FP32 block probabilities. lm_head runs BF16 mma.sync with FP32 accumulation, and the markov bias is
//   bf16(f32(base) + f32(bf16(w2 . w1[prev]))).
//
// Step inputs
//   Args::loop selects where the kernels of a step read the step's values:
//   - mode 2, the host-driven commit / draft: start, rows, anchor and P are launch arguments, so no tensor-filling launches
//     separate the commit from the draft;
//   - mode 1, the device-resident step: every kernel derives the values from the verify step's control words (past_verify,
//     accept_len, draft_tokens), so one captured graph per verify parity serves every step;
//   - mode 0: the values come from the step tensors.
//   In modes 1 and 2 the kernels also mirror the values into the step tensors, off the critical path. The HEAD kernel of a
//   step publishes the step generation after every CTA of the step's kernels has read it, so the next step can start.

#include "collective/op_attention.cuh"
#include "collective/op_combine.cuh"
#include "collective/op_head.cuh"
#include "collective/op_tp_norm.cuh"
#include "collective/op_weight_producer.cuh"

namespace dspark_draft {
namespace {

constexpr uint32_t kStepKernels = 2 * kLayers + 1; // the kernels of one draft step that read the step generation

struct Entry {
  uint8_t *smem;
  SmemMisc *misc;
};

// Every CTA: barrier / generation / step inputs into shared memory, then release the dependents.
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
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    misc->epoch = *reinterpret_cast<uint32_t volatile *>(arena + kCallWord) + 1u;
    misc->kv_len = a.loop == 1 ? a.prep.past_verify[1 - a.prep.parity] + kRows : a.loop == 2 ? int(a.d_pos0) + kRows : *a.kv_len;
    atomicAdd(at<uint32_t>(arena, kStartWord), 1u);
  }
  if (tid < kRows) {
    if (a.loop == 1) { // the device-resident step: positions P + t, ids [anchor, mask x 6] from the control words
      int const nxt = 1 - a.prep.parity;
      misc->positions[tid] = int64_t(a.prep.past_verify[nxt]) + tid;
      misc->input_ids[tid] = tid == 0 ? int64_t(a.prep.draft_tokens[nxt * 8]) : a.prep.mask_id;
    } else if (a.loop == 2) { // the launch arguments of draft_device
      misc->positions[tid] = a.d_pos0 + tid;
      misc->input_ids[tid] = tid == 0 ? a.d_anchor : a.d_mask;
    } else {
      misc->positions[tid] = a.positions[tid];
      misc->input_ids[tid] = a.input_ids[tid];
    }
  }
  __syncthreads();
  pdl_trigger();
  return Entry{smem, misc};
}

// The weight-stream warp of a layer kernel: GEMMs first .. last of `layer`.
__device__ void prefetch_attention_kv(Args const &a, Entry const &e, int layer);
__device__ void stream_weights(Args const &a, WeightMaps const &maps, Entry const &e, SmemPlan const plan, int layer, int first,
                               int last) {
  Ring const ring{smem_u32(e.smem + kSmemRing), e.misc, uint32_t(plan.ring)};
  issue_gate_wait(); // the consumers' first critical loads go first
  if (first == kGemmQkv && int(threadIdx.x) == kConsumerThreads)
    prefetch_attention_kv(a, e, layer);
  __syncwarp();
  producer(a, maps, Producer{ring}, e.misc->epoch, layer, first, last, int(blockIdx.x), int(gridDim.x),
           int(threadIdx.x) - kConsumerThreads);
  int const lane = int(threadIdx.x) - kConsumerThreads;
  if (a.loop == 2 && first == kGemmQkv && layer == 0 && blockIdx.x == 0 && lane < kRows) {
    // draft_device's step tensors (no kernel of the step reads them in this mode), after the CTA's last weight stage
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
  Ctx c{a, a.arena[a.rank], e.smem + plan.shift, e.misc, e.misc->epoch, int(blockIdx.x), int(gridDim.x), tid, tid / 32, tid % 32,
        Consumer{ring}};
  c.issue_gate = true; // the kernel's first norm stage arrives on the issue gate (stream_weights / head_stream wait for it)
  return c;
}

// ATTN phases of a layer: TP16 sum + input norm -> qkv -> attention -> combine -> o_proj partial.
__device__ void attn_body(Ctx &c, int layer) {
  stage_attention(c, layer);
  consumer_sync();
  norm_stage(c, 2 * layer, c.a.layer[layer].input_norm, false, nullptr);
  gemm_phase<kGemmQkv>(c, layer);
  if (layer == 0)
    pdl_wait(); // the commit kernel (the step's first predecessor) wrote the context K / V rows
  attention_phase(c, layer);
  combine_phase(c, layer);
  gemm_phase<kGemmO>(c, layer);
  tp_owner_tail(c, 2 * layer + 1); // the FFN kernel's norm stage only polls the all-gather words
}

// FFN phases of a layer: TP16 sum + post norm -> gate_up (SwiGLU) -> down partial.
__device__ void ffn_body(Ctx &c, int layer) {
  norm_stage(c, 2 * layer + 1, c.a.layer[layer].post_norm, false, nullptr);
  gemm_phase<kGemmGateUp>(c, layer);
  // cumulative release: gemm_phase's closing barrier orders the CTA's SwiGLU stores before it (no store without a unit)
  if (c.tid == 0)
    red_add_release_gpu(swi_count(c.arena, layer), 1u);
  gemm_phase<kGemmDown>(c, layer);
  tp_owner_tail(c, 2 * layer + 2); // the next ATTN (or the HEAD) kernel's norm stage only polls the all-gather words
}

// The context K / V rows of the CTA's attention chunks into L2 at entry (lane 0 of the weight-stream warp; the even item of a
// chunk). Only rows below kv_len - kRows - kCommitRows: the commits of earlier calls wrote them (the step's own commit may
// still be writing the rows above).
__device__ void prefetch_attention_kv(Args const &a, Entry const &e, int layer) {
  int const kv_len = e.misc->kv_len;
  int const keys = kv_len < kWindow ? kv_len : kWindow;
  int const start = kv_len - keys;
  int const settled = kv_len - kRows - kCommitRows;
  int const items = 2 * ((keys - kRows + kChunk - 1) / kChunk); // the context keys' chunks (op_attention.cuh)
  for (int item = first_attention_item(int(blockIdx.x)); item < items; item += int(gridDim.x)) {
    if (item_half(item) != 0)
      continue;
    int const p0 = start + item_chunk(item) * kChunk;
    int const p1 = p0 + kChunk < settled ? p0 + kChunk : settled;
    if (p1 > p0) {
      bulk_prefetch_l2(a.layer[layer].k_cache + size_t(p0) * kHeadDim, uint32_t(p1 - p0) * kHeadDim * 2u);
      bulk_prefetch_l2(a.layer[layer].v_cache + size_t(p0) * kHeadDim, uint32_t(p1 - p0) * kHeadDim * 2u);
    }
  }
}

__global__ void __launch_bounds__(kThreads, 1)
    attn_kernel(const __grid_constant__ Args a, const __grid_constant__ WeightMaps maps, int layer) {
  Entry const e = kernel_entry(a, kPlanFull);
  if (int(threadIdx.x) >= kConsumerThreads) {
    stream_weights(a, maps, e, kPlanFull, layer, kGemmQkv, kGemmO);
    return;
  }
  Ctx c = consumer_ctx(a, e, kPlanFull);
  attn_body(c, layer);
}

__global__ void __launch_bounds__(kThreads, 1)
    ffn_kernel(const __grid_constant__ Args a, const __grid_constant__ WeightMaps maps, int layer) {
  Entry const e = kernel_entry(a, kPlanFfn);
  if (int(threadIdx.x) >= kConsumerThreads) {
    stream_weights(a, maps, e, kPlanFfn, layer, kGemmGateUp, kGemmDown);
    return;
  }
  Ctx c = consumer_ctx(a, e, kPlanFfn);
  ffn_body(c, layer);
}

__global__ void __launch_bounds__(kThreads, 1)
    head_kernel(const __grid_constant__ Args a, const __grid_constant__ HeadArgs h, const __grid_constant__ WeightMaps maps) {
  Entry const e = kernel_entry(a, kPlanHead);
  int const tid = int(threadIdx.x);
  int const group0 = head_group0(int(blockIdx.x), int(gridDim.x));
  int const ngroups = head_group0(int(blockIdx.x) + 1, int(gridDim.x)) - group0;
  if (tid >= kConsumerThreads) {
    issue_gate_wait(); // the final norm's gamma loads go first
    head_stream(h, maps, e.smem, e.misc, group0, ngroups, tid - kConsumerThreads);
    return;
  }
  Ctx c = consumer_ctx(a, e, kPlanHead);
  head_bias0_issue(c, h);
  norm_stage(c, 2 * kLayers, a.final_norm, true, a.out);
  head_bias0(c, ngroups);
  head_lm(c, group0, ngroups);
  head_markov(c, h, group0, ngroups);
  // Every CTA of the step's kernels read this step's generation (each read it before releasing its dependents, and this kernel
  // started after all of them released); the next step starts after this call ends.
  if (c.cta == 0 && c.tid == 0) {
    wait_count(at<uint32_t>(c.arena, kStartWord), c.epoch * kStepKernels * uint32_t(c.grid));
    *reinterpret_cast<uint32_t volatile *>(c.arena + kCallWord) = c.epoch;
  }
}

WeightMaps *plan_maps(void const *state) {
  uintptr_t const raw = reinterpret_cast<uintptr_t>(static_cast<PlanState const *>(state)->maps_raw);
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
  } const kernels[] = {{reinterpret_cast<void const *>(attn_kernel), kPlanFull.bytes},
                       {reinterpret_cast<void const *>(ffn_kernel), kPlanFfn.bytes},
                       {reinterpret_cast<void const *>(head_kernel), kPlanHead.bytes}};
  for (auto const &k : kernels)
    if ((status = cudaFuncSetAttribute(k.kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, k.smem)) != cudaSuccess)
      return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  if ((status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, attn_kernel, kThreads, kSmemBytes)) != cudaSuccess)
    return status;
  *needed_ctas = properties.multiProcessorCount;
  *resident_ctas = per_sm * properties.multiProcessorCount;
  return cudaSuccess;
}

cudaError_t prepare_plan(Args const &args, HeadArgs const &head, CommitArgs const &commit, void *state) {
  PlanState *plan = static_cast<PlanState *>(state);
  int device = 0;
  cudaError_t status = cudaGetDevice(&device);
  if (status != cudaSuccess)
    return status;
  if ((status = cudaDeviceGetAttribute(&plan->grid, cudaDevAttrMultiProcessorCount, device)) != cudaSuccess)
    return status;
  if (plan->grid > 256 || (kLmGroups + plan->grid - 1) / plan->grid > kLmMaxGroups ||
      (kCommitRows * kMaxSfRow + plan->grid - 1) / plan->grid > 16 || plan->grid * kNormItemsPerCta < kNormItems)
    return cudaErrorInvalidConfiguration; // the head's per-CTA slots and vocab rows, the commit's norm items (16 per CTA)
  void *entry = nullptr;
  cudaDriverEntryPointQueryResult query = cudaDriverEntryPointSymbolNotFound;
  if ((status = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &entry, 12000, cudaEnableDefault, &query)) != cudaSuccess)
    return status;
  if (entry == nullptr || query != cudaDriverEntryPointSuccess)
    return cudaErrorNotSupported;
  auto const encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(entry);
  WeightMaps *maps = plan_maps(state);
  for (int l = 0; l < kLayers; ++l) {
    LayerArgs const &layer = args.layer[l];
    if (!GemmShape<kGemmQkv>::encode(encode, layer, l, maps) || !GemmShape<kGemmO>::encode(encode, layer, l, maps) ||
        !GemmShape<kGemmGateUp>::encode(encode, layer, l, maps) || !GemmShape<kGemmDown>::encode(encode, layer, l, maps))
      return cudaErrorInvalidValue;
  }
  {
    // lm_head shard: (128 bytes, kVocabShard rows, K blocks), boxes of 8 rows x kLmStageBlocks blocks, 128-byte swizzle
    cuuint64_t const dims[3] = {cuuint64_t(kKBlock), cuuint64_t(kVocabShard), cuuint64_t(kHidden * 2 / kKBlock)};
    cuuint64_t const strides[2] = {cuuint64_t(kHidden * 2), cuuint64_t(kKBlock)};
    cuuint32_t const box[3] = {cuuint32_t(kKBlock), 8u, cuuint32_t(kLmStageBlocks)};
    cuuint32_t const elements[3] = {1, 1, 1};
    if (encode(&maps->lm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint16_t *>(head.lm_head), dims, strides, box, elements,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return cudaErrorInvalidValue;
  }
  {
    // this rank's fc rows: (128 bytes, kFcRows rows, K blocks), boxes of 8 rows x kLmStageBlocks blocks, 128-byte swizzle
    cuuint64_t const dims[3] = {cuuint64_t(kKBlock), cuuint64_t(kFcRows), cuuint64_t(kAuxK * 2 / kKBlock)};
    cuuint64_t const strides[2] = {cuuint64_t(kAuxK * 2), cuuint64_t(kKBlock)};
    cuuint32_t const box[3] = {cuuint32_t(kKBlock), 8u, cuuint32_t(kLmStageBlocks)};
    cuuint32_t const elements[3] = {1, 1, 1};
    if (encode(&maps->fc, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, const_cast<uint16_t *>(commit.fc), dims, strides, box, elements,
               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS)
      return cudaErrorInvalidValue;
  }
  return cudaSuccess;
}

// The draft step after its commit: 5 x (ATTN, FFN), then HEAD, every launch a programmatic dependent of its predecessor.
cudaError_t launch_backbone(Args const &args, void const *state, cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  WeightMaps const *maps = plan_maps(state);
  for (int l = 0; l < kLayers; ++l) {
    cudaError_t status = launch_pdl(attn_kernel, plan->grid, kPlanFull.bytes, stream, args, *maps, l);
    if (status != cudaSuccess)
      return status;
    if ((status = launch_pdl(ffn_kernel, plan->grid, kPlanFfn.bytes, stream, args, *maps, l)) != cudaSuccess)
      return status;
  }
  return cudaSuccess;
}

cudaError_t launch_head_step(Args const &args, HeadArgs const &head, void const *state, cudaStream_t stream) {
  PlanState const *plan = static_cast<PlanState const *>(state);
  return launch_pdl(head_kernel, plan->grid, kPlanHead.bytes, stream, args, head, *plan_maps(state));
}
} // namespace dspark_draft
