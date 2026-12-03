#include <cuda.h>
#include <cuda_runtime.h>

#include "src/draft_kernel.hpp"
#include "src/draft_phases.cuh"

namespace DRAFT_NS::kernels {
namespace {

// The call's request table: KV lengths, window keys, attention segments and the first work item of
// each request; the CTA's attention item (every layer has the same items), its page-table entries
// and, per thread, its keys whose slot a row of the call writes (read only once the layer's qkv
// epilogue published; the others stream early).
__device__ void fill_control(Args const &a, Call const &c, uint8_t *smem, int tid) {
  Control *ctl = control(smem);
  if (tid < c.requests) {
    int const kv = max(1, a.kv_len[tid]);
    int const keys = min(kv, WINDOW);
    ctl->kv_len[tid] = kv;
    ctl->keys[tid] = keys;
    ctl->segments[tid] = (keys + ASEG - 1) / ASEG;
  }
  for (int n = tid; n < c.rows; n += kConsumers) {
    int64_t const slot = a.slot_mapping[n];
    ctl->slots[n] = slot >= 0 ? slot : -1;
    ctl->positions[n] = a.positions[n];
  }
  if (tid < ASEG)
    ctl->late_row[tid] = -1;
  consumer_sync();
  // row n writes its slot unless a later row of the call writes the same slot (the later row wins)
  for (int n = tid; n < c.rows; n += kConsumers) {
    int64_t const slot = ctl->slots[n];
    bool write = slot >= 0;
    for (int m = n + 1; m < c.rows && write; ++m)
      write = ctl->slots[m] != slot;
    ctl->writes[n] = write ? 1 : 0;
  }
  if (tid == 0) {
    int base = 0;
    for (int b = 0; b < c.requests; ++b) {
      ctl->item_base[b] = base;
      base += ctl->segments[b];
    }
    ctl->item_base[c.requests] = base;
    int const u = int(blockIdx.x);
    ctl->item_request = -1;
    if (u < base) {
      int b = 0;
      while (ctl->item_base[b + 1] <= u)
        ++b;
      int const s = u - ctl->item_base[b];
      int const first = ctl->kv_len[b] - ctl->keys[b] + s * ASEG,
                count = min(ctl->keys[b] - s * ASEG, ASEG);
      int32_t const *table = a.page_table + size_t(b) * a.page_stride;
      ctl->item_request = b;
      ctl->item_segment = s;
      ctl->entry[0] = table[first / PAGE];
      ctl->entry[1] = (first + count - 1) / PAGE != first / PAGE ? table[first / PAGE + 1] : -1;
    }
  }
  consumer_sync();
  uint32_t late = 0;
  if (ctl->item_request >= 0) {
    int const b = ctl->item_request, s = ctl->item_segment;
    int const first = ctl->kv_len[b] - ctl->keys[b] + s * ASEG,
              count = min(ctl->keys[b] - s * ASEG, ASEG);
    int const page0 = first / PAGE;
    for (int n = 0; n < c.rows; ++n) {
      int64_t const w = ctl->slots[n];
      if (w < 0)
        continue;
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        if (int64_t(ctl->entry[e]) != (w >> 7))
          continue;
        int const key = (page0 + e) * PAGE + int(w & (PAGE - 1)) - first;
        if (key >= 0 && key < count && (key & 15) == (tid >> 4)) {
          late |= 1u << (key >> 4);
          if ((tid & 15) == 0 && ctl->writes[n])
            ctl->late_row[key] = int8_t(n);
        }
      }
    }
  }
  ctl->late[tid] = uint8_t(late);
  consumer_sync();
}

__device__ void consumers(KernelArgs const &k, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                          uint32_t generation, uint32_t count_call, bool embed_push,
                          uint2 const (&embed_row)[kEmbedPieces]) {
  Args const &a = k.a;
  uint8_t *const arena = own_arena(a);
  int const u = int(blockIdx.x);
  Control const *ctl = control(smem);
  // the embedding rows first: their cross-rank latency overlaps the request table and the first K /
  // V rows
  embedding_push(a, tid, generation, embed_push, embed_row);
  fill_control(a, c, smem, tid);
  // thread 0 arrives at the CTA's arrival barrier right after each GEMM input counter increment
  // (the activation producer's gate for polling that counter)
  uint32_t const arrived = smem_address(smem + kBarArrived);
  norm_rows(a, c, smem, tid, kEmbedInbox, 0u, a.layer[0].input_norm, kActQkv, false,
            counter(arena, LAYERS, kPhNorm2), generation, 1);
  if (tid == 0)
    arrive_bar(arrived);
  // layer 0's early K / V rows stream once the embedding exchange and its norm are done (off their
  // critical path)
  attention_prefetch(a, ctl, smem, tid, 0);
  int gb = 0, phase = 0, attention_items = 0, ring = 0;
  auto gemm = [&](int layer, int g) {
    if (tid < 32 * kMmaThreads) {
      if (elect_one())
        issue_gemm(c, smem, tmem, g, u, gb, layer, tid >> 5, ring);
      __syncwarp();
    }
    drain_gemm(a, c, smem, tmem, tid, layer, g, u, phase++, generation);
  };
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer) {
    // qkv, then q / k norm + RoPE + the block's cache rows
    gemm(layer, kQkv);
    qkv_epilogue(a, c, smem, tid, layer, u, generation);
    // the qkv epilogue finished (its closing barrier): the weight producer may stream this layer's
    // o_proj pages
    if (tid == 0)
      arrive_bar(smem_address(smem + kBarQkvEpi));
    // attention work items (at most one per CTA; q polled as self-validating pairs, the late K / V
    // rows as LL words), then their combine (the o_proj input)
    if (ctl->item_request >= 0)
      attention_item_tc(a, ctl, smem, tmem, tid, layer, attention_items, generation);
    // the attention left the scratch: its generic writes into the K / V part were fenced to the
    // async proxy before the barrier ahead of its MMAs, and its MMAs' reads of that part retired
    // before the barriers that followed them; the gate_up GEMM's overflow pages may land there
    // until the next layer's K / V prefetch
    if (tid == 0)
      arrive_bar(smem_address(smem + kBarScratchFree));
    combine(a, c, smem, ctl, tid, layer, generation);
    if (tid == 0)
      arrive_bar(arrived);
    // o_proj, TP4 sum + residual + post-attention norm
    gemm(layer, kO);
    // the o_proj GEMM drained: the weight producer may stream this layer's gate_up pages
    if (tid == 0)
      arrive_bar(smem_address(smem + kBarCombined));
    push_epilogue(a, c, tid, layer, kO, tp_tag(count_call, layer), generation);
    norm_rows(a, c, smem, tid, kInboxO, tp_tag(count_call, layer), a.layer[layer].post_norm,
              kActGateUp, false, counter(arena, layer, kPhNorm1), generation, 0);
    if (tid == 0) {
      arrive_bar(arrived);
      arrive_bar(smem_address(smem + kBarNorm1));
    }
    // gate_up + SwiGLU, down, TP4 sum + residual + the next input norm (or the final norm)
    gemm(layer, kGateUp);
    gate_up_epilogue(a, c, tid, layer, u, generation);
    if (tid == 0)
      arrive_bar(arrived);
    gemm(layer, kDown);
    if (tid == 0)
      arrive_bar(smem_address(smem + kBarDownDone));
    push_epilogue(a, c, tid, layer, kDown, tp_tag(count_call, layer), generation);
    bool const last = layer + 1 == LAYERS;
    norm_rows(a, c, smem, tid, kInboxDown, tp_tag(count_call, layer),
              last ? a.final_norm : a.layer[layer + 1].input_norm, kActQkv, last,
              counter(arena, layer, kPhNorm2), generation, 1);
    if (tid == 0 && !last)
      arrive_bar(arrived);
    // the next layer's early K / V rows of the item stream into the attention scratch after the
    // norm that feeds its qkv GEMM: their HBM reads overlap that GEMM and its epilogue, not the
    // latency-bound o_proj push and norms
    if (!last)
      attention_prefetch(a, ctl, smem, tid, layer + 1);
  }
}

} // namespace

__global__ __launch_bounds__(kThreads, 1) void draft_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), u = int(blockIdx.x);
  Call const c = call_of(a);
  if (tid == kConsumers)
    for (int m = 0; m < kMapB; ++m) // the weight maps (the activations load by bulk copies)
      prefetch_map(&k.maps.map[m]);
  if (tid == 0) {
    for (int s = 0; s < kSlotsA; ++s) {
      init_bar(smem_address(smem + kBarFullA + 8 * s), 2); // the page transfer, the scale copy
      init_bar(smem_address(smem + kBarEmptyA + 8 * s), 1);
    }
    for (int s = 0; s < kSlotsB; ++s) {
      init_bar(smem_address(smem + kBarFullB + 8 * s),
               1); // the page and its scale panels (one transaction)
      init_bar(smem_address(smem + kBarEmptyB + 8 * s), 1);
    }
    init_bar(smem_address(smem + kBarDone), kMmaThreads); // the MMA threads' commits
    init_bar(smem_address(smem + kBarAttnS), 1);
    init_bar(smem_address(smem + kBarAttnPV), 1);
    init_bar(smem_address(smem + kBarArrived), 1);
    init_bar(smem_address(smem + kBarCombined), 1);
    init_bar(smem_address(smem + kBarDownDone), 1);
    for (int o = 0; o < kSlotsO; ++o)
      init_bar(smem_address(smem + kBarFullO + 8 * o), 2); // the page transfer, the scale copy
    init_bar(smem_address(smem + kBarScratchFree), 1);
    init_bar(smem_address(smem + kBarQkvEpi), 1);
    init_bar(smem_address(smem + kBarNorm1), 1);
    for (int t = 0; t < kSlotsT; ++t) {
      init_bar(smem_address(smem + kBarFullT + 8 * t), 1);  // the stager's page copy
      init_bar(smem_address(smem + kBarEmptyT + 8 * t), 1); // the page's MMAs
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) =
        load_relaxed_gpu(line(own_arena(a), kGenerations, u)) + 1u;
    *reinterpret_cast<uint32_t *>(smem + kCountCallSlot) =
        load_relaxed_gpu(line(own_arena(a), kCountCalls, a.requests * kGrid + u)) + 1u;
  }
  if (tid < 32) {
    tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
    tmem_relinquish();
  }
  // the CTA's embedding row (owner rank) loads while the prologue completes
  uint2 embed_row[kEmbedPieces];
  bool const embed_push = tid < kConsumers && embedding_load(a, c, tid, embed_row);
  // the activation ring starts zeroed (defined initial contents only: every byte the MMAs and scale
  // copies read is rewritten first by the slot's bulk copy of the whole kActPage image)
  if (tid < kConsumers)
    for (int i = tid; i < kSlotsB * kSlotBBytes / 16; i += kConsumers)
      *reinterpret_cast<uint4 *>(slot_b(smem, i / (kSlotBBytes / 16)) +
                                 (i % (kSlotBBytes / 16)) * 16) = make_uint4(0, 0, 0, 0);
  // the zero stores are generic-proxy writes of the slots the producer's TMA / bulk copies (async
  // proxy) refill: ordered before them
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const generation = *reinterpret_cast<uint32_t const *>(smem + kGenerationSlot);
  uint32_t const count_call = *reinterpret_cast<uint32_t const *>(smem + kCountCallSlot);
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers, warp = ptid >> 5, lane = ptid & 31;
    if (warp == 0) {
      if (lane == 0)
        produce_weights(k, smem, u);
    } else if (warp == 1) {
      produce_weight_scales(k, smem, tmem, u, lane);
    } else if (warp == 2) {
      if (lane == 0)
        produce_activations(k, c, smem, u, generation);
    } else if (elect_one()) {
      stage_weights(smem, tmem, u);
    }
    __syncwarp();
  } else {
    consumers(k, c, smem, tmem, tid, generation, count_call, embed_push, embed_row);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32)
    tmem_free(tmem, kTmemColumns);
  if (tid == 0) {
    *line(own_arena(a), kGenerations, u) = generation;
    *line(own_arena(a), kCountCalls, a.requests * kGrid + u) = count_call;
  }
}

namespace {
CUresult encode(CUtensorMap *map, int rank, void const *pointer, uint64_t const *dims,
                uint64_t const *strides, uint32_t const *box) {
  uint32_t const step[5] = {1, 1, 1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void *>(pointer), dims, strides, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
} // namespace

cudaError_t encode_maps(Args const &a, Maps *maps) {
  CUresult status = CUDA_SUCCESS;
  auto check = [&](CUresult result) {
    if (status == CUDA_SUCCESS)
      status = result;
  };
  // A K128 page of 128 weight rows per box (16 KiB, SW128)
  auto rows = [&](CUtensorMap *map, void const *pointer, uint64_t height, uint64_t k) {
    uint64_t dims[3] = {128, height, k / 128}, strides[2] = {k, 128};
    uint32_t box[3] = {128, 128, 1};
    check(encode(map, 3, pointer, dims, strides, box));
  };
  for (int layer = 0; layer < LAYERS; ++layer) {
    LayerArgs const &l = a.layer[layer];
    CUtensorMap *m = &maps->map[kMapA + layer * 4];
    rows(m + kQkv, l.qkv, QKV, H);
    rows(m + kO, l.o, H, OK);
    {
      // gate_up: a block's 64 gate rows, then its 64 up rows
      uint64_t dims[5] = {128, 64, 2, uint64_t(INTER / 64), uint64_t(H / 128)};
      uint64_t strides[4] = {uint64_t(H), uint64_t(H) * INTER, uint64_t(64) * H, 128};
      uint32_t box[5] = {128, 64, 2, 1, 1};
      check(encode(m + kGateUp, 5, l.gate_up, dims, strides, box));
    }
    rows(m + kDown, l.down, H, INTER);
  }
  // the activation entries (kMapB ..) stay unencoded: the activation pages load by bulk copies
  return status == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status =
      cudaFuncSetAttribute(draft_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  status =
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, draft_kernel, kThreads, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  *resident_ctas = properties.cooperativeLaunch ? per_sm * properties.multiProcessorCount : 0;
  return cudaSuccess;
}

cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeCooperative;
  attribute.val.cooperative = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  return cudaLaunchKernelEx(&config, draft_kernel, arguments);
}
} // namespace DRAFT_NS::kernels
