#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/mega_moe_kernel.hpp"

namespace mega_moe_b3_4::kernels {
// One persistent cooperative launch for 16..48 call tokens of two
// data-parallel groups of at most 32 tokens each (served calls: 3 or 4
// requests, 24 or 32 call tokens).
//   Routed CTAs 0..R-1 (R = kGrid - kShared = 128; the grid is fixed at
//   kGrid = 140 CTAs), in three stages:
//     1. router jobs on the first-launched CTAs 0..95 (the stage-1 critical
//        path), route selection of this group's token i on the producers of
//        router CTA 64 + i; the producers of CTAs 96..127 push this group's
//        hidden rows to the peer rank of the other group and their consumers
//        pack call token `role - 96`; every routed CTA then builds the same
//        expert groups (own-first numbering, identical within the rank);
//     2. the expert-grouped FC1 and FC2 units this CTA claims (dynamic
//        tickets: all FC1 units, then all FC2 units, group-major);
//     3. the combine segments (token, FC2 unit) role, role + R, ...: every
//        rank pushes its partial to the token's group (producer warps 2-3,
//        each in the order its segments' routes complete, during stage 2),
//        the group's ranks reduce it (two 128-thread halves after stage 2).
//   Shared CTAs R..R+11: the input pack of call tokens 32+sh, 44+sh on the
//   consumers, then shared up/gate and down for all tokens.
// Stage 2 warp roles: consumer warps 0-3 epilogue, 4-5 scale formatters (warp 6
// relays the packed inputs before stage 2); producer warp 0 lane 0 TMA, one
// elected lane of producer warp 1 MMA.
__global__ __launch_bounds__(kThreads, 1) void moe_kernel(const __grid_constant__ KernelArgs k) {
  uint8_t *const smem = dynamic_smem();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  int const routed_ctas = int(gridDim.x) - kShared;
  bool const routed = role < routed_ctas, produces = tid >= kConsumers;
  int const ptid = tid - kConsumers;
  bool const router_job = routed && role >= kRouterBase && role < kRouterBase + kRouterJobs;
  float route_bias = 0.f;
  if (routed && produces)
    route_bias = a.router_bias[ptid];
  // Router producers load their first three token chunks before the entry
  // barrier: the loads depend on nothing and land while the CTA initializes.
  RouterWords router_x[kRouterPreload];
  if (router_job && produces)
    router_preload(a, role - kRouterBase, ptid, router_x);
  // This CTA's call count, advanced only at its exit: the call generation is
  // the count + 1, shared by all CTAs of this launch.
  uint32_t *const count = reinterpret_cast<uint32_t *>(arena(a) + kGenerations) + role;
  // The producers of CTAs 96..127 push this group's hidden rows to the peer
  // rank before the entry barrier: they read the call count themselves, so
  // the gather starts as soon as their words have landed (nothing in the
  // CTA's initialization orders it).
  bool const pack_cta = routed && role >= kPackBase && role < kPackBase + kPackCtas;
  if (pack_cta && produces) {
    PushWords push_words;
    push_load(a, role - kPackBase, ptid, push_words);
    uint32_t calls;
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(calls) : "l"(count) : "memory");
    push_hidden(a, role - kPackBase, ptid, calls + 1u, push_words);
  }
  // The router weight pages depend on nothing: thread 0 initializes and arms
  // their two barriers first, then the eight consumer warps request their 32
  // rows (four each, see router_weights) while thread 0 initializes the CTA's
  // other barriers.
  if (router_job && !produces) {
    if (tid == 0) {
      init_bar(bar(kBarRouterPage), 1);
      init_bar(bar(kBarRouterPage + 8), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      router_weights_arm();
    }
    consumer_sync();
    if ((tid & 31) < 4)
      router_weights(a, role - kRouterBase, (tid >> 5) * 4 + (tid & 31));
  }
  // The call count's round trip overlaps the barrier initialization.
  uint32_t entry_count = 0;
  if (tid == 0)
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(entry_count) : "l"(count) : "memory");
  if (tid == 0) {
    if (routed) {
      for (int s = 0; s < kRingSlots; ++s) {
        init_bar(bar(kBarEmpty + s * 8), 1);
        init_bar(bar(kBarLoaded + s * 8), 1);
        init_bar(bar(kBarRaw + s * 8), 1);
        init_bar(bar(kBarScaled + s * 8), kFormatters);
      }
      for (int b = 0; b < 2; ++b) {
        init_bar(bar(kBarAccFull + b * 8), 1);
        init_bar(bar(kBarAccFree + b * 8), 1);
      }
      for (int b = 0; b < kRouterBuffers; ++b) {
        init_bar(bar(kBarXFull + b * 8), 4);
        init_bar(bar(kBarXFree + b * 8), 8);
      }
      for (int q = 0; q < kQueueDepth; ++q) {
        init_bar(bar(kBarUnitFull + q * 8), 1);
        init_bar(bar(kBarUnitEmpty + q * 8), kQueueReaders);
      }
      for (int b = 0; b < 2; ++b) {
        init_bar(bar(kBarB + b * 8), 1);
        init_bar(bar(kBarBFree + b * 8), 1);
        init_bar(bar(kBarFc2B + b * 8), 1);
        init_bar(bar(kBarFc2Copy + b * 8), 1);
        init_bar(bar(kBarFc2Free + b * 8), 1);
      }
      init_bar(bar(kBarGroups), 1);
      init_bar(bar(kBarInputs), 1);
      init_bar(bar(kBarPeerAdopted), 64);
      init_bar(bar(kBarRouterRetired), 1);
    } else {
      for (int s = 0; s < kSgSlots; ++s) {
        init_bar(bar(kSgFull + s * 8), 3);
        init_bar(bar(kSgEmpty + s * 8), 2);
      }
      for (int s = 0; s < kSdPages; ++s) {
        init_bar(bar(kSdFull + s * 8), 1);
        init_bar(bar(kSdEmpty + s * 8), 1);
      }
      init_bar(bar(kSdLoaded), 1);
      init_bar(bar(kSdScales), 1);
      init_bar(bar(kSdTile), 1);
    }
    *smem_at<int>(kStage2Done) = 0;
    *smem_at<int>(kTail) = 0;
    *smem_at<int>(kPushNext) = 0;
    for (int n = 0; n < kPushGroups; ++n)
      smem_at<int>(kPushDone)[n] = 0;
    *smem_at<int>(kDownsNoted) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *smem_at<uint32_t>(kGeneration) = entry_count + 1u;
  }
  if (tid >= kConsumers + 64 && tid < kConsumers + 96) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                     smem_address(smem + kTmemSlot))
                 : "memory");
    shared_tc::tmem_relinquish();
  }
  if (routed && tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[RoutedFc1Value]);
    prefetch_map(&k.maps.map[RoutedFc1Scale]);
    prefetch_map(&k.maps.map[RoutedFc2Full]);
    prefetch_map(&k.maps.map[RoutedFc2K128]);
  }
  fence_before();
  __syncthreads();
  fence_after();
  uint32_t const tmem = *smem_at<uint32_t>(kTmemSlot);
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  int const tokens = a.tokens;
  // The next call claims its stage-2 tickets from the other parity's
  // counter, last used by the previous call (which has exited).
  if (role == 0 && tid == 0)
    *work_counter(a, (generation & 1u) ^ 1u) = 0u;

  if (routed) {
    // ---- Stage 1: router, input pack, route selection, groups ----
    if (router_job) {
      if (produces)
        router_produce(a, role - kRouterBase, ptid, router_x);
      else
        router_consume(a, role - kRouterBase, tid, generation);
    }
    if (produces) {
      int const own = own_group(a);
      // On a router CTA, the route selection and the route adoption poll only
      // once this CTA's own router passes have retired: their loads (and any
      // other work of these warps) would otherwise compete with the router's
      // operand stream, and none of the records they wait for can be complete
      // before (each token's route depends on every router job's logits).
      if (router_job)
        wait_bar(bar(kBarRouterRetired), 0);
      bool const selects =
          role >= kSelectBase && role - kSelectBase < group_end(a, own) - group_begin(a, own);
      if (selects)
        select_routes(a, role - kSelectBase, ptid, route_bias, generation);
      // The first unit of this CTA (ticket `role`) is an FC1 unit of one of
      // the own-first groups whenever role < 6 n_own: its expert is known
      // once this group's routes are in, so the last producer thread (no
      // route adoption) requests its first pages while the other group's
      // routes still cross.
      build_groups(a, ptid, generation, !selects, [&](int n_own) {
        if (ptid == kProducers - 1 && role < kFc1Units * n_own) {
          if (router_job)
            wait_bar(bar(kBarRouterRetired), 0);
          request_early_pages(k, role);
        }
      });
    }
    // The input pack of call token `role - 96` on the consumers of the
    // non-router CTAs 96..127 (one token per CTA, no other stage-1 work); the
    // shared CTAs pack the call tokens from 32 on.
    if (!produces && pack_cta && role - kPackBase < tokens)
      op_input_pack(a, role - kPackBase, tid, generation);
    // Consumer warps 4-5 adopt the other group's route records (they cross
    // NVLink) while the producer warps adopt this group's.
    if (tid >= 128 && tid < 192)
      peer_adopt(a, tid - 128, generation);
    // Consumer warp 6 confirms every call token's packed input while the
    // routes are still being determined and relays it to the epilogue
    // (kBarInputs): no FC1 B operand staging polls the input flags.
    if (tid >= 192 && tid < 224) {
      // At most 48 flag lines: polled at the usual rate, so the relay never
      // trails the last pack (the first FC1 B staging waits on it).
      for (int t = tid & 31; t < tokens; t += 32)
        wait_flag(input_flag(a, t), generation);
      __syncwarp();
      if ((tid & 31) == 0)
        arrive_bar(bar(kBarInputs));
    }
    wait_bar(bar(kBarGroups), 0);
    // ---- Stage 2: expert-grouped FC1 and FC2 units, claimed dynamically ----
    if (produces) {
      if (ptid < 32) {
        if (ptid == 0)
          routed_produce(k, role, routed_ctas, router_job, generation);
        __syncwarp();
      } else if (ptid < 64) {
        if (elect_one())
          routed_issue(tmem);
        __syncwarp();
      }
    } else if (tid < 128) {
      routed_epilogue(a, tmem, generation);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    } else if (tid < 128 + 32 * kFormatters) {
      routed_format(tmem, (tid - 128) / 32);
    }
    // Combine pushes of this CTA's segments role, role + R, ... in their
    // expected completion order, as soon as each segment's route records
    // exist: producer warps 2-3 and consumer warps 6-7 from the start of
    // stage 2, producer warps 0-1 once their stage-2 roles are done (segments
    // claimed from a shared counter).
    if (produces)
      op_push_all(a, role, routed_ctas, ptid & 63, ptid < 64 ? 2 : 0, generation);
    else if (tid >= kConsumers - 64)
      op_push_all(a, role, routed_ctas, tid - (kConsumers - 64), 1, generation);
    // ---- Stage 3: receive this group's segments, two 128-thread halves ----
    // A half starts as soon as its own warps are free (the epilogue warps
    // right after stage 2): its records are polled, so it needs no barrier
    // with this CTA's pushers (one of whose pushes it may be receiving).
    if (!produces) {
      int const half = tid / 128;
      for (int segment = role + half * routed_ctas; segment < kFc2Units * tokens;
           segment += 2 * routed_ctas)
        if (token_group(a, segment / kFc2Units) == own_group(a))
          op_receive(a, segment, routed_ctas, generation);
    }
  } else {
    int const sh = role - routed_ctas;
    if (produces) {
      if (ptid >= 96)
        shared_prefetch(a, sh, ptid - 96, generation);
      shared_gu_produce(k, sh, ptid, tmem, generation);
      shared_down_produce(k, sh, ptid, tmem, generation);
    } else {
      // The input pack of call tokens 32 + sh, 44 + sh (the routed CTAs
      // 96..127 pack the first 32 call tokens).
      for (int t = kPackCtas + sh; t < tokens; t += kShared)
        op_input_pack(a, t, tid, generation);
      shared_gu_consume(a, sh, tmem, generation);
      shared_down_consume(a, sh, tmem, generation);
    }
  }
  fence_before();
  __syncthreads();
  fence_after();
  if (tid >= kConsumers + 64 && tid < kConsumers + 96)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem) : "memory");
  // Every thread of this CTA is done with the call: its count advances for
  // the next launch (stream ordered after this one).
  if (tid == 0)
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(count), "r"(generation) : "memory");
}

namespace {
CUresult encode(CUtensorMap *map, int rank, void const *pointer, uint64_t const *dims,
                uint64_t const *strides, uint32_t const *box, CUtensorMapSwizzle swizzle,
                CUtensorMapL2promotion promotion) {
  uint32_t const step[5] = {1, 1, 1, 1, 1};
  return cuTensorMapEncodeTiled(
      map, CU_TENSOR_MAP_DATA_TYPE_UINT8, rank, const_cast<void *>(pointer), dims, strides, box,
      step, CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, promotion, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}
} // namespace

cudaError_t encode_maps(Args const &a, Maps *maps) {
  CUresult status = CUDA_SUCCESS;
  auto check = [&](CUresult result) {
    if (status == CUDA_SUCCESS)
      status = result;
  };
  uint8_t *const arena_base = a.arena[a.rank];
  {
    // Routed FC1 values of one unit page: 64 gate + 64 up rows of a tile, K768
    // as three SW128 K256 panels adjacent within each eight-row atom.
    // Coordinates {0, 0, kpanel, row/8, half} with half = 2*expert + gate|up.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(I / 8), uint64_t(2 * E)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(8) * (H / 2), uint64_t(I) * (H / 2)};
    uint32_t box[5] = {128u, 8u, 3u, 8u, 2u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Routed FC1 scales of one unit page: 48 bytes (K768) of 64 gate + 64 up
    // rows, row-major, landing as the page's raw 128 x 48 panel. A row's 384
    // scale bytes are three whole L2 lines shared by the unit's pages 0-2, 2-5
    // and 5-7: 128-byte promotion fetches each line once in one DRAM request
    // (the same bytes as single 32-byte sectors, in a third of the requests,
    // and never beyond the row's own lines).
    uint64_t dims[3] = {uint64_t(H / 16), uint64_t(I), uint64_t(2 * E)};
    uint64_t strides[2] = {uint64_t(H / 16), uint64_t(I) * (H / 16)};
    uint32_t box[3] = {48u, 64u, 2u};
    check(encode(&maps->map[RoutedFc1Scale], 3, a.routed_fc1_sf, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
  }
  {
    // Routed FC2 values: 256 output rows x K384 as the SW128 K256 panel
    // (bytes 0..127) and the SW64 K128 panel (bytes 128..191).
    uint64_t dims[2] = {uint64_t(I / 2), uint64_t(E) * H}, strides[1] = {I / 2};
    uint32_t box[2] = {128u, 256u}, box64[2] = {64u, 256u};
    // A page is 48 KiB of contiguous rows read as two interleaved panels
    // (bytes 0..127 and 128..191 of every 192-byte row): 256-byte L2
    // promotion lets the first panel's misses fetch whole 256-byte blocks, so
    // the second panel hits L2 instead of re-opening the same DRAM rows.
    check(encode(&maps->map[RoutedFc2Full], 2, a.routed_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
    check(encode(&maps->map[RoutedFc2K128], 2, a.routed_fc2, dims, strides, box64,
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Shared FC1: each CTA's channel dimension is bounded to 32; TMA fills the
    // 32 unused rows of each half with zero. Two K128 pages per request.
    uint64_t dims[5] = {128, uint64_t(kSharedChannels), 2, kShared, H / 128};
    uint64_t strides[4] = {H, uint64_t(H) * I, uint64_t(kSharedChannels) * H, 128};
    uint32_t box[5] = {128, 64, 2, 1, kSgPages};
    check(encode(&maps->map[SharedFc1Value], 5, a.shared_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Shared input: T token rows of two K128 pages.
    uint64_t dims[3] = {128, uint64_t(a.tokens), H / 128}, strides[2] = {H, 128};
    uint32_t box[3] = {128, uint32_t(a.tokens), kSgPages};
    check(encode(&maps->map[SharedInputValue], 3, arena_base + kSharedInput, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Shared FC2: 128 rows x the three K128 panels of K384.
    uint64_t dims[3] = {128, uint64_t(H), I / 128}, strides[2] = {I, 128};
    uint32_t box[3] = {128, 128, 3};
    check(encode(&maps->map[SharedFc2Value], 3, a.shared_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Shared intermediate: T token rows x three K128 panels.
    uint64_t dims[3] = {128, uint64_t(a.tokens), I / 128}, strides[2] = {I, 128};
    uint32_t box[3] = {128, uint32_t(a.tokens), I / 128};
    check(encode(&maps->map[SharedMidValue], 3, arena_base + kSharedMid, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  if (status != CUDA_SUCCESS)
    return cudaErrorInvalidValue;
  // The co-resident minimum grid (the host verifies it): 128 routed CTAs
  // already saturate the HBM-bound weight stream, and fewer stage-1 pollers
  // and a smaller first-page burst shorten the start of stage 2.
  maps->grid = kGrid;
  return cudaSuccess;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status =
      cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  int per_sm = 0;
  status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_kernel, kThreads, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  *resident_ctas = properties.cooperativeLaunch ? per_sm * properties.multiProcessorCount : 0;
  return cudaSuccess;
}

cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  void *parameters[] = {const_cast<KernelArgs *>(&arguments)};
  return cudaLaunchCooperativeKernel(reinterpret_cast<void *>(moe_kernel),
                                     dim3(arguments.maps.grid), dim3(kThreads), parameters,
                                     kSmemBytes, stream);
}
} // namespace mega_moe_b3_4::kernels
