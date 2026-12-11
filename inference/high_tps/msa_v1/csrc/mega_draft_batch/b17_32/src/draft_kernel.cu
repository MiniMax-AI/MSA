#include <cuda.h>
#include <cuda_runtime.h>

#include "src/draft_kernel.hpp"
#include "src/draft_phases.cuh"

namespace DRAFT_NS::kernels {
namespace {

// The smallest chunk count per attention work item that fits `requests` windows of `chunks` chunks
// into `items` work items (a compile-time constant of this kernel, so the split never depends on
// the call's other requests).
__host__ __device__ constexpr int fixed_span(int requests, int chunks, int items) {
  int s = 1;
  while (requests * ((chunks + s - 1) / s) > items)
    ++s;
  return s;
}

// The call's request table: KV lengths, window starts, the windows' 64-position chunks, the
// attention span (the fewest chunks per work item that fit every item in one wave) and the first
// work item of each request.
__device__ void fill_control(Args const &a, Call const &c, uint8_t *smem, int tid) {
  Control *ctl = control(smem);
  if (tid < 32) {
    int chunks = 0;
    if (tid < c.requests) {
      int const kv = max(1, a.kv_len[tid]);
      int const start = kv - min(kv, WINDOW);
      chunks = (kv - 1) / 64 - start / 64 + 1;
      ctl->kv_len[tid] = kv;
      ctl->start[tid] = start;
      ctl->chunk0[tid] = start / 64;
      ctl->chunks[tid] = chunks;
    }
    // Batch invariance (a request's bits must not depend on the call's other requests or on B): the
    // span is the compile-time smallest chunk count that fits BCAP requests of the largest window
    // (WINDOW / 64 + 1 chunks) into one wave of kGrid items, never a function of the call's
    // windows.
    constexpr int span = fixed_span(BCAP, WINDOW / 64 + 1, kGrid);
    // the combine holds at most (WINDOW / 64 + 1 + 16) / 17 items of a request
    static_assert(span == 17, "combine sizes its item arrays for a 17-chunk span");
    // the attention roles serve one item per CTA (item u)
    static_assert(BCAP * ((WINDOW / 64 + 1 + span - 1) / span) <= kGrid);
    // inclusive scan of the requests' item counts
    int const own = (chunks + span - 1) / span;
    int scan = own;
    for (int d = 1; d < 32; d <<= 1) {
      int const v = __shfl_up_sync(0xffffffffu, scan, d);
      if (tid >= d)
        scan += v;
    }
    if (tid < c.requests)
      ctl->item_base[tid + 1] = scan;
    if (tid == 0) {
      ctl->item_base[0] = 0;
      ctl->span = span;
    }
  }
  // row n writes its slot unless a later row of the call writes the same slot (the later row wins);
  // the call's slots are staged in the activation ring, idle until the embedding norm completes
  int64_t *const slots = reinterpret_cast<int64_t *>(smem + kRingB);
  for (int n = tid; n < c.rows; n += kConsumers)
    slots[n] = a.slot_mapping[n];
  consumer_sync();
  for (int n = tid; n < c.rows; n += kConsumers) {
    int64_t const slot = slots[n];
    bool write = slot >= 0;
#pragma unroll 8
    for (int m = n + 1; m < c.rows; ++m)
      write &= slots[m] != slot;
    ctl->writes[n] = write ? 1 : 0;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); // before the ring's TMA writes
  consumer_sync();
}

__device__ void consumers(KernelArgs const &k, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                          uint32_t generation) {
  Args const &a = k.a;
  uint8_t *const arena = own_arena(a);
  int const u = int(blockIdx.x);
  Control const *ctl = control(smem);
  fill_control(a, c, smem, tid);
  if (tid >= 128 && tid < 160)
    attention_plan(a, c, ctl, smem, tid & 31);
  table_arrive(); // the request table and the item's chunk slots to the producer warps' attention
                  // roles
  embedding_norm(a, c, smem, tid, generation);
  // layer 0's qkv input: the gathered embedding norm rows
  unpack_rows(a, c, tid, kActQkv, counter(arena, LAYERS, kPhNorm2), LAYERS, kPhDone2);
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer) {
    // the layer's attention K / V into L2 under the qkv phase
    if (tid == 128)
      attention_prefetch(k, c, ctl, smem, layer);
    // The four GEMMs share one copy of the GEMM issue / drain (the ring position and the
    // done-barrier phase follow from (layer, gemm)), and the two TP4 boundaries one copy of the
    // push and the norm: qkv, then q / k norm + RoPE + the block's cache rows, attention and the
    // combine; o_proj, then the post-attention norm; gate_up, then SwiGLU; down, then the next
    // input norm (or the final norm).
#pragma unroll 1
    for (int g = kQkv; g <= kDown; ++g) {
      if (tid < 32) {
        if (elect_one())
          issue_gemm(c, smem, tmem, g, u, pages_before(layer, g, u));
        __syncwarp();
      }
      drain_gemm(a, c, smem, tmem, tid, layer, g, u, 4 * layer + g, generation);
      if (g == kQkv) {
        qkv_epilogue(a, c, smem, tid, layer, u, generation);
        // the attention work item (producer warps 2 and 3 stream it once its request's qkv row
        // splits published), then the combine (the o_proj input)
        int const b = attention_request(ctl, c.requests, u);
        if (b >= 0)
          attention_item(k, ctl, smem, tmem, tid, layer, b, u - ctl->item_base[b], u, generation);
        combine(a, c, ctl, tid, layer, generation);
        continue;
      }
      if (g == kGateUp) {
        gate_up_epilogue(a, c, tid, layer, u, generation);
        continue;
      }
      bool const down = g == kDown, last = down && layer + 1 == LAYERS;
      push_epilogue(a, c, tid, layer, g, u, generation);
      uint16_t const *const weight = !down  ? a.layer[layer].post_norm
                                     : last ? a.final_norm
                                            : a.layer[layer + 1].input_norm;
      norm_rows(a, c, smem, tid, down ? kInboxDown : kInboxO, weight, last);
      if (!last)
        unpack_rows(a, c, tid, down ? kActQkv : kActGateUp,
                    counter(arena, layer, down ? kPhNorm2 : kPhNorm1), layer,
                    down ? kPhDone2 : kPhDone1);
    }
  }
  gather_output(a, c, tid);
}

} // namespace

__global__ __launch_bounds__(kThreads, 1) void draft_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  Args const &a = k.a;
  int const tid = int(threadIdx.x), u = int(blockIdx.x);
  Call const c = call_of(a);
  if (tid == kConsumers)
    for (int m = 0; m < kMapCount; ++m)
      prefetch_map(&k.maps.map[m]);
  if (tid == 0) {
    for (int s = 0; s < kSlotsA; ++s) {
      init_bar(smem_address(smem + kBarFullA + 8 * s), 2); // the page transfer, the scale copy
      init_bar(smem_address(smem + kBarEmptyA + 8 * s), 1);
    }
    for (int s = 0; s < kSlotsB; ++s) {
      init_bar(smem_address(smem + kBarFullB + 8 * s),
               1); // the page and its scale panels (one transaction count)
      init_bar(smem_address(smem + kBarEmptyB + 8 * s), 1);
    }
    init_bar(smem_address(smem + kBarDone), 1);
    for (int s = 0; s < kAttnStages; ++s) {
      init_bar(smem_address(smem + kBarAttnKFull + 8 * s), 1);
      init_bar(smem_address(smem + kBarAttnKFree + 8 * s), 1);
      init_bar(smem_address(smem + kBarAttnVFull + 8 * s), 1);
      init_bar(smem_address(smem + kBarAttnVFree + 8 * s), 1);
    }
    for (int s = 0; s < kAttnBuffers; ++s) {
      init_bar(smem_address(smem + kBarAttnSFull + 8 * s), 1);
      init_bar(smem_address(smem + kBarAttnSFree + 8 * s), 1);
      init_bar(smem_address(smem + kBarAttnPFull + 8 * s),
               4); // the four softmax warps of the chunk's stream
    }
    for (int s = 0; s < 2; ++s)
      init_bar(smem_address(smem + kBarAttnODone + 8 * s), 1);
    init_bar(smem_address(smem + kBarAttnQ), 1);
    init_bar(smem_address(smem + kBarAttnO), 1);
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
  if (tid >= kConsumers) {
    int const ptid = tid - kConsumers, warp = ptid >> 5, lane = ptid & 31;
    if (warp == 0) {
      if (lane == 0)
        produce_weights(k, smem, u);
    } else {
      table_sync(); // the consumers' request table (the attention roles)
      if (warp == 1) {
        produce_weight_scales(k, smem, tmem, u, lane,
                              attention_request(control(smem), c.requests, u) >= 0);
      } else if (warp == 2) {
        if (lane == 0)
          produce_activations(k, c, smem, u, generation);
      } else {
        produce_activation_scales(k, c, smem, tmem, u, lane, generation);
      }
    }
    __syncwarp();
  } else {
    consumers(k, c, smem, tmem, tid, generation);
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
  // K / V caches: 64 slots (rows of 256 B) x both 128-byte halves per box; the slot extent is not
  // part of the plan, every box the kernel requests lies inside a page of the request's page table
  auto cache = [&](CUtensorMap *map, void const *pointer) {
    uint64_t dims[3] = {128, uint64_t(1) << 31, 2}, strides[2] = {256, 128};
    uint32_t box[3] = {128, 64, 2};
    check(encode(map, 3, pointer, dims, strides, box));
  };
  for (int layer = 0; layer < LAYERS; ++layer) {
    cache(&maps->map[kMapK + layer], a.layer[layer].k_cache);
    cache(&maps->map[kMapV + layer], a.layer[layer].v_cache);
  }
  {
    // Q rows (row 16 n + h = head h of call row n) x both halves; a request's 112 rows per box
    uint64_t dims[3] = {128, uint64_t(NCAP) * QH, 2}, strides[2] = {256, 128};
    uint32_t box[3] = {128, 112, 2};
    check(encode(&maps->map[kMapQ], 3, a.arena[a.rank] + kQ, dims, strides, box));
  }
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
