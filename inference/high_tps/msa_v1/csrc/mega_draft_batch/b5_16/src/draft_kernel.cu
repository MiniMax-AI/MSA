#include <cuda.h>
#include <cuda_runtime.h>

#include "src/draft_kernel.hpp"
#include "src/draft_phases.cuh"

namespace DRAFT_NS::kernels {
namespace {

// The call's request table: KV lengths, window keys, attention segments and the first work item of
// each request.
__device__ void fill_control(Args const &a, Call const &c, uint8_t *smem, int tid) {
  Control *ctl = control(smem);
  if (tid < c.requests) {
    int const kv = max(1, a.kv_len[tid]);
    int const keys = min(kv, WINDOW);
    ctl->kv_len[tid] = kv;
    ctl->keys[tid] = keys;
  }
  // row n writes its slot unless a later row of the call writes the same slot (the later row wins);
  // the slots are staged in shared memory for the scan
  for (int n = tid; n < c.rows; n += kConsumers)
    ctl->slots[n] = a.slot_mapping[n];
  consumer_sync();
  for (int n = tid; n < c.rows; n += kConsumers) {
    int64_t const slot = ctl->slots[n];
    bool duplicate = false;
#pragma unroll 8
    for (int m = n + 1; m < c.rows; ++m)
      duplicate |= ctl->slots[m] == slot;
    ctl->writes[n] = slot >= 0 && !duplicate ? 1 : 0;
  }
  consumer_sync();
  if (tid == 0) {
    // Batch invariance (a request's bits must not depend on the call's other requests or on B): a
    // request's partials are those of its window's absolute 256-position segments, whatever the
    // work items that compute them.
    int base = 0;
    for (int b = 0; b < c.requests; ++b) {
      ctl->segments[b] = item_segments(ctl->kv_len[b], ctl->keys[b]);
      ctl->seg_base[b] = base;
      base += ctl->segments[b];
    }
    ctl->seg_base[c.requests] = base;
    // Scheduling only, never the bits: a request's partials are always those of its fixed absolute
    // 256-position segments, merged in two fixed levels (segment pairs, then the pairs in order). A
    // CTA takes one segment, or, when the call has more than kGrid segments, two consecutive
    // segments of one request (a persistent CTA looping over two fixed-size items; at most BCAP *
    // ceil(kMaxSegments / 2) <= kGrid items), merging that pair with the combine's exact
    // first-level arithmetic: every request's output is bitwise the same either way.
    int const pair = base > kGrid ? 2 : 1;
    ctl->pair = pair;
    int items = 0;
    for (int b = 0; b < c.requests; ++b) {
      ctl->item_base[b] = items;
      items += (ctl->segments[b] + pair - 1) / pair;
    }
    ctl->item_base[c.requests] = items;
  }
  consumer_sync();
  // this CTA's attention item's page-table entries (the table is fixed for the call; an item's
  // chunks span at most 2 * kSegChunks * 64 / PAGE = 4 pages from a 256-aligned segment); read by
  // the attention loaders after later consumer barriers
  int const item = int(blockIdx.x);
  if (tid < 8 && item < ctl->item_base[c.requests]) {
    int b = 0;
    while (ctl->item_base[b + 1] <= item)
      ++b;
    ItemSpan const span = item_span(ctl, b, item - ctl->item_base[b]);
    int const page0 = span.jfirst * kAttnChunk / PAGE;
    if (page0 + tid <= ((span.jfirst + span.count) * kAttnChunk - 1) / PAGE)
      ctl->pages[tid] = a.page_table[size_t(b) * a.page_stride + page0 + tid];
    if (tid == 0)
      ctl->page0 = page0;
  }
}

__device__ void consumers(KernelArgs const &k, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                          uint32_t generation) {
  Args const &a = k.a;
  int progress = 0;
  // the end of every phase advances the call's phase count; consumer thread 0 publishes the
  // attention steps (the weight producers' high-slot gate, layer_progress(layer, 3)): every
  // consumer passed a CTA barrier since its last access of the attention scratch; the other steps
  // publish nothing (a release of consumer thread 0 would wait for its outstanding stores, the
  // remote pushes included)
  auto advance = [&]() {
    ++progress;
    if (tid == 0 && progress >= 3 && (progress - 3) % kLayerSteps == 3)
      store_release_cta(smem_address(smem + kProgressSlot), uint32_t(progress));
  };
  advance();
  uint8_t *const arena = own_arena(a);
  int const u = int(blockIdx.x);
  Control const *ctl = control(smem);
  // the request table is first needed by the qkv epilogue: built while the embedding rows cross the
  // ranks (pushed before the setup barrier)
  fill_control(a, c, smem, tid);
  advance();
  norm_rows(a, c, smem, tid, kEmbedInbox, a.layer[0].input_norm, kActQkv, false,
            counter(arena, LAYERS, kPhNorm2), generation);
  advance();
  int ga = 0, gb = 0, phase = 0, attention_chunks = 0;
  auto gemm = [&](int layer, int g) {
    if (tid < 32) {
      if (elect_one())
        issue_gemm(c, smem, tmem, g, u, ga, gb);
      __syncwarp();
    } else if (tid >= 128) {
      // the inbox row the preceding norm consumed back to zero (ahead of the drain's publish)
      if (g == kGateUp)
        clear_inbox_row(a, c, tid - 128, kInboxO);
      else if (g == kQkv && layer > 0)
        clear_inbox_row(a, c, tid - 128, kInboxDown);
    }
    drain_gemm(a, c, smem, tmem, tid, g, u, phase++);
    advance();
  };
  // One call site per phase function (the GEMM kind is a runtime value): the instruction footprint
  // of a layer is what every CTA streams through its instruction cache once per layer.
#pragma unroll 1
  for (int step = 0; step < LAYERS * 4; ++step) {
    int const layer = step >> 2, g = step & 3;
    gemm(layer, g);
    if (g == kQkv) {
      // q / k norm + RoPE + the block's cache rows, then the attention work items and their combine
      // (o_proj input)
      qkv_epilogue(a, c, smem, tid, layer, u, generation);
      advance();
      // the item needs its request's q rows and block K / V rows only: the qkv epilogues of the row
      // splits covering the request's rows (every tile of those splits); a CTA without an item goes
      // straight to the combine
      uint32_t kv_pre = 0;
      if ((tid >> 5) == 5 && u < ctl->item_base[c.requests]) {
        int b = 0;
        while (ctl->item_base[b + 1] <= u)
          ++b;
        kv_pre = attention_prefetch(c, &k.maps.map[kMapKv + 2 * layer], ctl, smem, tid, b,
                                    u - ctl->item_base[b], attention_chunks);
      }
      if (tid == 0 && u < ctl->item_base[c.requests]) {
        int b = 0;
        while (ctl->item_base[b + 1] <= u)
          ++b;
        int const per = (c.rows + gemm_splits(kQkv) - 1) / gemm_splits(kQkv);
        for (int s = ROWS * b / per; s <= (ROWS * b + ROWS - 1) / per; ++s)
          wait_gpu(counter(arena, layer, kPhPrep + s), uint32_t(gemm_tiles(kQkv)) * generation);
      }
      consumer_sync();
      // at most kGrid items: CTA u takes item u
      if (u < ctl->item_base[c.requests]) {
        int b = 0;
        while (ctl->item_base[b + 1] <= u)
          ++b;
        attention_item_tc(a, &k.maps.map[kMapKv + 2 * layer], ctl, smem, tmem, tid, layer, b,
                          u - ctl->item_base[b], attention_chunks, generation, kv_pre);
      }
      advance();
      combine(a, c, ctl, tid, layer);
      advance();
    } else if (g == kGateUp) {
      // SwiGLU (the down input)
      gate_up_epilogue(a, c, tid, layer, u);
      advance();
    } else {
      // o_proj / down: TP4 sum + residual + the post-attention norm, the next input norm or the
      // final norm
      push_epilogue(a, c, tid, g, u);
      advance();
      bool const last = g == kDown && layer + 1 == LAYERS;
      uint16_t const *weight = g == kO ? a.layer[layer].post_norm
                               : last  ? a.final_norm
                                       : a.layer[layer + 1].input_norm;
      norm_rows(a, c, smem, tid, g == kO ? kInboxO : kInboxDown, weight,
                g == kO ? kActGateUp : kActQkv, last,
                counter(arena, layer, g == kO ? kPhNorm1 : kPhNorm2), generation);
      advance();
      if (last && tid < 128)
        clear_inbox_row(a, c, tid, kInboxDown);
    }
  }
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
      init_bar(smem_address(smem + kBarFullB + 8 * s), 1); // the page and scale transfers
      init_bar(smem_address(smem + kBarEmptyB + 8 * s), 1);
    }
    init_bar(smem_address(smem + kBarDone), 1);
    init_bar(smem_address(smem + kBarStaged),
             1); // the scale producer's commit after a GEMM unit's staged pages (gate_up, down)
    for (int s = 0; s < kAttnStages; ++s) {
      init_bar(smem_address(smem + kBarKvFull + 8 * s),
               kAttnLoaders); // the loaders' arrivals (after their copies)
      init_bar(smem_address(smem + kBarKvEmpty + 8 * s), 1);
    }
    for (int s = 0; s < 2; ++s) {
      init_bar(smem_address(smem + kBarSFull + 8 * s), 1);
      init_bar(smem_address(smem + kBarSFree + 8 * s), 128); // the softmax threads
    }
    for (int s = 0; s < 2; ++s) {
      init_bar(smem_address(smem + kBarPFull + 8 * s), 128); // the softmax threads
      init_bar(smem_address(smem + kBarPFree + 8 * s), 1);
    }
    *reinterpret_cast<uint32_t *>(smem + kProgressSlot) = 0u;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *reinterpret_cast<uint32_t *>(smem + kGenerationSlot) =
        load_relaxed_gpu(line(own_arena(a), kGenerations, u)) + 1u;
  }
  if (tid < 32) {
    tmem_alloc(smem_address(smem + kTmemSlot), kTmemColumns);
    tmem_relinquish();
  }
  // the embedding rows cross the ranks while the setup completes (the push needs no barrier, TMEM
  // or generation)
  if (tid < kConsumers)
    embedding_push(a, c, tid, 0u);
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
    } else if (warp == 1) {
      produce_weight_scales(k, smem, tmem, u, lane);
    } else if (warp == 2) {
      if (lane == 0)
        produce_activations(k, c, smem, u, generation);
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
  // the K / V caches: [slots][256 bytes], a box = one 128-byte half of 64 consecutive slot rows
  // (SW128, the attention's K-major K / MN-major V page). The slot count is not part of the plan:
  // the extent covers every int32 slot.
  for (int layer = 0; layer < LAYERS; ++layer) {
    uint64_t dims[2] = {uint64_t(HD) * 2, uint64_t(1) << 31}, strides[1] = {uint64_t(HD) * 2};
    uint32_t box[2] = {128, uint32_t(kAttnChunk)};
    check(encode(&maps->map[kMapKv + 2 * layer], 2, a.layer[layer].k_cache, dims, strides, box));
    check(
        encode(&maps->map[kMapKv + 2 * layer + 1], 2, a.layer[layer].v_cache, dims, strides, box));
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
