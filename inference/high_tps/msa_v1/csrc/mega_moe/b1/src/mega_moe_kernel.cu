#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine_allreduce.cuh"
#include "include/sm100/collective/op_routed_down.cuh"
#include "include/sm100/collective/op_routed_upgate.cuh"
#include "include/sm100/collective/op_router_pack.cuh"
#include "include/sm100/collective/op_shared_down.cuh"
#include "include/sm100/collective/op_shared_upgate.cuh"
#include "include/sm100/collective/router_fp32.cuh"
#include "src/mega_moe_kernel.hpp"

namespace mega_moe_b1::kernels {
// One persistent cooperative launch: 128 routed CTAs (token x top-k x slab
// for FC1; token x 384-row output chunk over all four routes for FC2, the
// combine and the owner-group reduce) and 12 shared CTAs. On the owner group, router
// jobs run on routed CTAs 8..103 before their own expert work; the first eight
// routed CTAs also pack one token's input.
__global__ __launch_bounds__(kThreads, 1) void moe_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  auto const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  // Each routed producer thread owns one expert during route selection. Its
  // router bias is an input independent of every stage: request it now so
  // the selection after the router hand-off finds it in a register.
  float route_bias = 0.f;
  if (role < kRouted && tid >= kConsumers)
    route_bias = a.router_bias[tid - kConsumers];
  // Only the owner group routes (DP2 router hand-off, see kRouterRemote).
  bool const router_job = role >= 8 && role < 8 + kRouterJobs && is_owner(a);
  if (role < kRouted && tid == kConsumers + 96) {
    // Warm the routed descriptors before route selection issues the first
    // FC1 transfer and before FC2 begins.
    prefetch_map(&k.maps.map[RoutedFc1Value]);
    prefetch_map(&k.maps.map[RoutedFc1Scale]);
    prefetch_map(&k.maps.routed_fc2_full);
    prefetch_map(&k.maps.routed_fc2_k128);
  }
  if (role >= kRouted && tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[SharedFc1Value]);
    prefetch_map(&k.maps.map[SharedInputValue]);
    prefetch_map(&k.maps.map[SharedFc2Value]);
    prefetch_map(&k.maps.map[SharedMidValue]);
  }
  // Router pages depend on nothing: router jobs stage weights and BF16 token
  // vectors at entry, overlapping the startup join and TMEM allocation.
  if (router_job && tid >= kConsumers) {
    produce_router_early(smem, k, role - 8, tid - kConsumers);
    // Once this job's second router page has landed, an idle producer lane
    // (not a router compute warp, whose FP32 work heads the routing chain)
    // hands HBM to its share of the shared expert's L2 warm-up.
    if (tid == kConsumers + 96) {
      wait_bar(smem_address(smem + kRouterBar) + 8, 0);
      shared_warmup(k, role - 8, kRouterJobs);
    }
  }
  // Without router pages, the other group's share of the shared expert's L2
  // warm-up is requested at entry.
  if (!is_owner(a) && role >= 8 && role < 8 + kRouterJobs && tid == 128)
    shared_warmup(k, role - 8, kRouterJobs);
  Ring const ring = make_ring(smem);
  if (role < kRouted) {
    if (tid < kUpgateMegaSlots) {
      // Four producer arrivals plus one arrival from each of the four
      // scale-storing warps. Values and scales share one readiness acquire.
      init_bar(smem_address(smem + kUpgateFull + tid * 8), 4 + 4);
      // Ordinary pages let tcgen05.commit release the slot directly. Tile
      // endings commit to one-shot ready barriers shared by retire/epilogue.
      init_bar(smem_address(smem + kUpgateEmpty + tid * 8), 1);
      if (tid < 2) {
        init_bar(smem_address(smem + kUpgateQuadReady + tid * 8), 1);
        init_bar(smem_address(smem + kUpgateQuadFree + tid * 8), 4);
      }
      if (tid == 0)
        init_bar(smem_address(smem + kUpgateScalesBar), 1);
    }
    if (tid < kRoutedTiles)
      init_bar(smem_address(smem + kUpgateTileReady + tid * 8), 1);
    if (tid == 4)
      init_bar(smem_address(smem + kRouteBar), 1);
    if (tid == 5)
      init_bar(smem_address(smem + kDownACopied), 4);
    if (tid == 7)
      init_bar(smem_address(smem + kSharedSeenBar), 1);
    if (tid >= 8 && tid < 8 + kDownSlots) {
      int const s = tid - 8;
      init_bar(smem_address(smem + kOvFull + s * 8), 1);
      init_bar(smem_address(smem + kOvEmpty + s * 8), 1);
      init_bar(smem_address(smem + kOvDone + s * 8), 1);
      init_bar(smem_address(smem + kOvLoaded + s * 8), 4);
    }
    if (tid < kUpgateMegaSlots || tid < kRoutedTiles || tid == 4 || tid == 5 || tid == 7 ||
        (tid >= 8 && tid < 8 + kDownSlots))
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (role >= kRouted && tid == 0) {
    init_bar(smem_address(smem + kSharedInputBar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  // A router job's consumer warps run it before the startup join: its pages
  // were requested at entry and it needs only its own generation snapshot.
  if (router_job && tid < kConsumers)
    op_router_prejoin(smem, k, role - 8, tid);
  // One launch per call advances the completion generation exactly once:
  // the final combine arrival publishes ready = this call's generation, and
  // the next call is ordered after it by the stream's kernel boundary. Every
  // CTA snapshots before any of its own contributions, so it never observes
  // this call's final publication.
  if (tid == 0) {
    uint32_t const generation = load_relaxed_gpu(a.ready[a.rank]) + 1u;
    *reinterpret_cast<uint32_t *>(smem + 8) = generation;
  }
  int const tmem_owner_base = role < kRouted ? kConsumers + 64 : 0;
  if (tid >= tmem_owner_base && tid < tmem_owner_base + 32) {
    if (role < kRouted)
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                       smem_address(smem))
                   : "memory");
    else
      shared_tc::tmem_alloc(smem_address(smem), kSharedGuTmemColumns);
    shared_tc::tmem_relinquish();
  }
  // Input-pack rows depend on nothing: issue their loads before the CTA join
  // so the global latency hides under it.
  InputLoad input_load;
  if (role < T && tid < kConsumers)
    op_input_load(a, role, tid, input_load);
  __syncthreads();
  Context c{tid,
            *reinterpret_cast<uint32_t *>(smem + 8),
            0u,
            *reinterpret_cast<uint32_t *>(smem),
            smem,
            reinterpret_cast<float *>(smem + kBridgeOffset),
            Producer{ring, 0u, tid - kConsumers},
            Consumer{ring, 0u, tid},
            nullptr};
  if (c.produces()) {
    if (role < kRouted) {
      select_routes(c, a, role, route_bias);
      produce_routed_upgate(c, k, role);
      // FC2 streams into retiring FC1 slots without a CTA-wide reset.
      if (c.producer.ptid == 0)
        produce_down_overlap(c, k, role);
    } else {
      produce_shared_upgate(c, k, role);
      produce_shared_down(c, k, role);
    }
  } else {
    if (role < 8)
      op_input_pack(c, a, role, input_load);
    if (role < kRouted) {
      op_routed_upgate(c, a, role);
      // Every routed CTA combines one output chunk of its token and pushes it
      // to the owner group, which reduces all eight ranks' partials.
      c.comm_epoch = c.local_epoch;
      c.shared_down = shared_partials(a);
      op_routed_down_overlap(c, a, role);
    } else {
      op_shared_upgate(c, a, role);
      c.shared_down = shared_partials(a);
      op_shared_down(c, a, role);
    }
  }
  if (role < kRouted) {
    // Routed CTAs end without a CTA-wide join: consumer warp 4 (idle after
    // the FC2 scale stores and the consumer join) releases TMEM once the four
    // epilogue warps have read the FC2 accumulators (op_routed_down_overlap
    // arrives on named barrier 9 after its tcgen05.wait::ld), while those
    // warps go on with the combine, the exit push and the owner reduction.
    if (tid >= 128 && tid < 160) {
      asm volatile("bar.sync 9, 160;" ::: "memory");
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(c.tmem)
                   : "memory");
    }
    return;
  }
  // Release TMEM after shared down has consumed the shared intermediate.
  __syncthreads();
  if (tid < 32)
    shared_tc::tmem_free(c.tmem, kSharedGuTmemColumns);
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
  {
    // Routed FC1 values: K256 panels adjacent within each eight-row swizzle
    // atom; the native descriptor strides over all K panels to the next atom.
    // One box holds a tile's 48 gate rows, then its 48 up rows.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(I / 8), uint64_t(2 * E)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(8) * (H / 2), uint64_t(I) * (H / 2)};
    uint32_t box[5] = {128u, 8u, uint32_t(kUpgateK / 256), uint32_t(kRoutedTileRows / 8), 2u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Routed FC1 scales: rows are 384 bytes apart; one request carries the
    // 128-byte segment (K2048 of codes, four K512 items) of each row.
    uint64_t dims[4] = {128u, uint64_t(I), uint64_t(2 * E), uint64_t(H / 2048)};
    uint64_t strides[3] = {uint64_t(H / 16), uint64_t(I) * (H / 16), 128u};
    uint32_t box[4] = {128u, uint32_t(kRoutedTileRows), 2u, 1u};
    check(encode(&maps->map[RoutedFc1Scale], 4, a.routed_fc1_sf, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE));
  }
  {
    // Routed FC2 values: K384 rows of 192 bytes, loaded as one SW128 K256
    // panel (bytes 0..127) and one SW64 K128 panel (bytes 128..191).
    uint64_t dims[2] = {uint64_t(I / 2), uint64_t(E) * H}, strides[1] = {I / 2};
    uint32_t box[2] = {128u, 128u};
    check(encode(&maps->routed_fc2_full, 2, a.routed_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE));
    uint32_t box64[2] = {64u, 128u};
    check(encode(&maps->routed_fc2_k128, 2, a.routed_fc2, dims, strides, box64,
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_NONE));
  }
  {
    // Shared FC1: each CTA's 32 gate rows then its 32 up rows per K128 page
    // (kSharedGuPageBytes); no zero-filled rows are written to shared memory.
    uint64_t dims[5] = {128, uint64_t(kSharedChannels), 2, kShared, H / 128};
    uint64_t strides[4] = {H, uint64_t(H) * I, uint64_t(kSharedChannels) * H, 128};
    uint32_t box[5] = {128, uint32_t(kSharedChannels), 2, 1, kSharedGuPagesPerSlot};
    check(encode(&maps->map[SharedFc1Value], 5, a.shared_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    uint64_t dims[3] = {128, T, H / 128}, strides[2] = {H, 128};
    uint32_t box[3] = {128, T, kSharedGuPagesPerSlot};
    check(encode(&maps->map[SharedInputValue], 3, a.shared_input, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  auto encode_down = [&](MapId id, void const *pointer, int rows, int tile_rows) {
    uint64_t dims[3] = {128, uint64_t(rows), uint64_t(kSharedPanels)}, strides[2] = {I, 128};
    uint32_t box[3] = {128, uint32_t(tile_rows), uint32_t(kSharedPanels)};
    check(encode(&maps->map[id], 3, pointer, dims, strides, box, CU_TENSOR_MAP_SWIZZLE_128B,
                 CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  };
  encode_down(SharedFc2Value, a.shared_fc2, H, 128);
  encode_down(SharedMidValue, a.shared_mid, T, 8);
  return status == CUDA_SUCCESS ? cudaSuccess : cudaErrorInvalidValue;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status =
      cudaFuncSetAttribute(moe_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  // Co-residency of the cooperative cluster launch: whole two-CTA clusters.
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeClusterDimension;
  attribute.val.clusterDim.x = kClusterCtas;
  attribute.val.clusterDim.y = 1;
  attribute.val.clusterDim.z = 1;
  config.attrs = &attribute;
  config.numAttrs = 1;
  int clusters = 0;
  status = cudaOccupancyMaxActiveClusters(&clusters, moe_kernel, &config);
  if (status != cudaSuccess)
    return status;
  *resident_ctas = properties.cooperativeLaunch ? clusters * kClusterCtas : 0;
  return cudaSuccess;
}

// One cooperative launch (co-residency guaranteed, as every CTA polls its
// peers) of two-CTA clusters. The clusters change no stage of the kernel:
// every barrier, TMA and tensor-core operation stays CTA-local.
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(kGrid);
  config.blockDim = dim3(kThreads);
  config.dynamicSmemBytes = kSmemBytes;
  config.stream = stream;
  cudaLaunchAttribute attributes[2]{};
  attributes[0].id = cudaLaunchAttributeCooperative;
  attributes[0].val.cooperative = 1;
  attributes[1].id = cudaLaunchAttributeClusterDimension;
  attributes[1].val.clusterDim.x = kClusterCtas;
  attributes[1].val.clusterDim.y = 1;
  attributes[1].val.clusterDim.z = 1;
  config.attrs = attributes;
  config.numAttrs = 2;
  return cudaLaunchKernelEx(&config, moe_kernel, arguments);
}
} // namespace mega_moe_b1::kernels
