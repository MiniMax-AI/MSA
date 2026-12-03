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
  static_assert(BCAP == 1, "one request per call");
  if (tid == 0) {
    // one request: two items per segment of request 0
    // (item u is head group u % 2 of segment u / 2)
    int const segments = ctl->segments[0];
    ctl->item_base[0] = 0;
    ctl->item_base[1] = segments * kHeadGroups;
    int const u = int(blockIdx.x), seg = u / kHeadGroups;
    ctl->item_request = -1;
    if (seg < segments) {
      int const first = ctl->kv_len[0] - ctl->keys[0] + seg * ASEG,
                count = min(ctl->keys[0] - seg * ASEG, ASEG);
      ctl->item_request = 0;
      ctl->item_segment = seg;
      ctl->item_group = u % kHeadGroups;
      ctl->entry[0] = a.page_table[first / PAGE];
      ctl->entry[1] =
          (first + count - 1) / PAGE != first / PAGE ? a.page_table[first / PAGE + 1] : -1;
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
                          int64_t id, uint32_t generation) {
  Args const &a = k.a;
  int const u = int(blockIdx.x);
  Control const *ctl = control(smem);
  // the embedding rows first: their cross-rank latency overlaps the request table and the first K /
  // V rows
  embedding_push(a, c, tid, id, generation);
  fill_control(a, c, smem, tid);
  attention_prefetch(a, ctl, smem, tid, 0);
  norm_rows(a, c, smem, tid, kEmbedInbox, 0u, a.layer[0].input_norm, kQkv, 0, false, generation);
  int ga = 0, gt = 0, gd = 0, phase = 0, attention_items = 0;
  auto gemm = [&](int layer, int g) {
    int const split = u % gemm_splits(g);
    int const first = split_first(g, split), last = split_first(g, split + 1);
    // the split's activation pages are polled in one batch (kActBatch covers the largest split,
    // gate_up's 16 pages), then all of its MMAs go out: the loop runs once and upto == last
    constexpr int kActBatch = kActPagesMax;
    static_assert(kActBatch >= H / 128 / 3);
    int issued = first;
#pragma unroll 1
    for (int p0 = first; p0 < last; p0 += kActBatch) {
      int const p1 = min(last, p0 + kActBatch), upto = p1 == last ? last : min(p1, first + kSlotsA);
      load_activations(a, smem, tid, layer, g, first, p0, p1, generation);
      // the weight stream's pacing hint: this GEMM's MMAs now wait only for its pages
      if (tid == 0 && p0 == first)
        store_volatile_shared(smem + kConsumerPhaseSlot, layer * 4 + g);
      // (every issuer has a page in every split: its chains are initialized by its first page)
      static_assert(gemm_pages(kO) / gemm_splits(kO) >= kIssuers &&
                    gemm_pages(kQkv) / gemm_splits(kQkv) >= kIssuers);
      if (tid < 32 * kIssuers) {
        if (elect_one())
          issue_gemm(c, smem, tmem, first, issued, upto, upto == last, ga, gt, gd, tid >> 5);
        __syncwarp();
      }
      issued = upto;
    }
    drain_gemm(a, c, smem, tmem, tid, layer, g, u, phase++, generation);
  };
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer) {
    // qkv, then q / k norm + RoPE + the block's cache rows
    gemm(layer, kQkv);
    qkv_epilogue(a, c, smem, tid, layer, u, generation);
    // attention work items (at most one per CTA; q and the late K / V rows polled as LL words),
    // then their combine (the o_proj input); then the next layer's early K / V rows of the item
    // stream into the attention scratch
    if (ctl->item_request >= 0) {
      // every thread polls its q words (self-validating; 28 KiB per item, pending-only reloads with
      // a short backoff)
      attention_item_tc(a, ctl, smem, tmem, tid, layer, attention_items, generation);
    }
    combine(a, c, ctl, smem, tid, layer, generation);
    // o_proj, TP4 sum + residual + post-attention norm
    gemm(layer, kO);
    push_epilogue(a, c, tid, layer, kO, u, generation);
    norm_rows(a, c, smem, tid, kInboxO, inbox_tag(generation, layer), a.layer[layer].post_norm,
              kGateUp, layer, false, generation);
    // the next layer's early K / V rows of the item stream into the attention scratch (off the
    // o_proj path)
    if (layer + 1 < LAYERS)
      attention_prefetch(a, ctl, smem, tid, layer + 1);
    // gate_up + SwiGLU, down, TP4 sum + residual + the next input norm (or the final norm)
    gemm(layer, kGateUp);
    gate_up_epilogue(a, c, tid, layer, u, generation);
    gemm(layer, kDown);
    push_epilogue(a, c, tid, layer, kDown, u, generation);
    bool const last = layer + 1 == LAYERS;
    norm_rows(a, c, smem, tid, kInboxDown, inbox_tag(generation, layer),
              last ? a.final_norm : a.layer[layer + 1].input_norm, kQkv, layer + 1, last,
              generation);
  }
}

} // namespace

constexpr int kProducerRegs = 56, kConsumerRegs = 224, kLaunchRegs = 168;
__global__ __launch_bounds__(kThreads, 1) void draft_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), u = int(blockIdx.x);
  Call const c = call_of(a);
  // the CTA's embedding row token (CTAs 0 .. R - 1) loads while the CTA sets up
  int64_t const id = tid < kConsumers && u < c.rows ? a.input_ids[u] : 0;
  if (tid == kConsumers)
    for (int m = 0; m < kMapB; ++m)
      prefetch_map(&k.maps.map[m]);
  if (tid == 0) {
    for (int s = 0; s < kSlotsA; ++s) {
      init_bar(smem_address(smem + kBarFullA + 8 * s), 2); // the page transfer, the scale copy
      init_bar(smem_address(smem + kBarEmptyA + 8 * s), 1);
    }
    for (int s = 0; s < kSlotsB; ++s) {
      init_bar(smem_address(smem + kBarFullB + 8 * s),
               1); // kBarDirect: the stage thread's hand-off of direct page s
      init_bar(smem_address(smem + kBarEmptyB + 8 * s), 1);
    }
    init_bar(smem_address(smem + kBarDone), kIssuers); // one commit per MMA issuer
    init_bar(smem_address(smem + kBarAttnS), 1);
    init_bar(smem_address(smem + kBarAttnPV), 1);
    for (int t = 0; t < kWSlots; ++t) {
      init_bar(smem_address(smem + kBarTFull + 8 * t), 1);  // the page's copies into the TMEM slot
      init_bar(smem_address(smem + kBarTEmpty + 8 * t), 1); // the MMAs reading the TMEM slot
    }
    *reinterpret_cast<int *>(smem + kConsumerPhaseSlot) = -1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) =
        load_relaxed_gpu(line(own_arena(a), kGenerations, u)) + 1u;
  }
  if (tid < 32) {
    tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
    tmem_relinquish();
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  uint32_t const generation = *reinterpret_cast<uint32_t const *>(smem + kGenerationSlot);
  uint32_t const tmem = *reinterpret_cast<uint32_t const *>(smem + kTmemSlot);
  // registers move from the producer warpgroup (two streaming threads' worth of state) to the two
  // consumer warpgroups
  static_assert(kProducers == 128 && kConsumers == 256 &&
                kProducerRegs * 128 + kConsumerRegs * 256 <=
                    kLaunchRegs * kThreads); // the launched pool
  if (tid >= kConsumers) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    int const ptid = tid - kConsumers, warp = ptid >> 5, lane = ptid & 31;
    if (warp == 0) {
      if (lane == 0)
        produce_weights(k, smem, u);
    } else if (warp == 1) {
      produce_weight_scales(k, smem, u, lane);
    } else if (warp == 2) {
      if (lane == 0)
        stage_weights(smem, tmem, u);
    }
    __syncwarp();
    // both roles return to the launch budget before the common tail (the producers wait for the
    // consumers' release); each warpgroup synchronizes between its two setmaxnreg instructions
    producer_sync();
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kLaunchRegs));
  } else {
    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
    consumers(k, c, smem, tmem, tid, id, generation);
    consumer_sync();
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kLaunchRegs));
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32)
    tmem_free(tmem, kTmemColumns);
  if (tid == 0)
    *line(own_arena(a), kGenerations, u) = generation;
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
  // the call's N activation rows of one K128 page
  int const n = (ROWS * a.requests + 15) / 16 * 16;
  auto acts = [&](CUtensorMap *map, size_t offset, uint64_t k) {
    uint64_t dims[3] = {128, uint64_t(NCAP), k / 128}, strides[2] = {k, 128};
    uint32_t box[3] = {128, uint32_t(n), 1};
    check(encode(map, 3, a.arena[a.rank] + offset, dims, strides, box));
  };
  acts(&maps->map[kMapB + kQkv], kActQkv, H);
  acts(&maps->map[kMapB + kO], kActO, OK);
  acts(&maps->map[kMapB + kGateUp], kActGateUp, H);
  acts(&maps->map[kMapB + kDown], kActDown, INTER);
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
