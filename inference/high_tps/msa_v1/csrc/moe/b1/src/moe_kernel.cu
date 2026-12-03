#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine_allreduce.cuh"
#include "include/sm100/collective/op_routed_down.cuh"
#include "include/sm100/collective/op_routed_upgate.cuh"
#include "include/sm100/collective/op_router_pack.cuh"
#include "include/sm100/collective/op_shared_down.cuh"
#include "include/sm100/collective/op_shared_upgate.cuh"
#include "include/sm100/collective/router_fp32.cuh"
#include "src/moe_kernel.hpp"

namespace moe_b1::kernels {
// One call = five stream-ordered kernels. The route kernel is an ordinary
// launch; select, fc1, fc2 and combine use programmatic dependent launch (PDL):
//   route   (96 CTAs): on the owner group the 96 router jobs (K512 x four
//           experts each, pushed to every rank) and the DP2 entry gather push
//           to the other group.
//   select  (96 small CTAs, route stage): CTA (token, slice) packs its slice
//           of the token's shared and routed expert inputs and selects the
//           token's routes (slice 0 stores them in the route table); the CTAs
//           are small enough to stay co-resident with FC1 CTAs.
//   fc1     (one CTA per SM: 12 shared + at least 128 routed CTAs): routed
//           CTAs compute the call's expert-grouped up/gate blocks + SwiGLU
//           into NVFP4 rows; shared CTA i computes 32 shared channels into
//           the MXFP8 intermediate.
//   fc2     (128 routed + 12 shared CTAs): shared CTA i computes 512 shared
//           down rows; routed CTA (token, 384-row chunk) runs the chunk's FC2
//           over all four routes, adds the shared rows and pushes the rank's
//           BF16 partial to the owner group.
//   combine (128 CTAs): owner-group ranks reduce the eight partials of their
//           chunk in rank order and add the residual.
constexpr int kRouteGrid = kRouterJobs;
constexpr int kRouteSmemBytes = kRingOffset + kFusedRouterPartials + 8 * 128 * 4;
static_assert(kRouteSmemBytes >= kRingOffset + kRouterPages * kSlotBytes);
// The FC1 kernel's dynamic shared memory: the shared CTAs' ring (the routed
// CTAs use less). It leaves room for one select CTA on the same SM.
constexpr int kFc1SmemBytes = kSharedGuSmemBytes;
static_assert(kFc1SmemBytes >= kUpgateB + kUpgateBBytes && kFc1SmemBytes <= kSmemBytes);

// Route stage, first kernel: the owner group's 96 router jobs (K512 x four
// experts each, pushed to every rank) and the DP2 entry gather push to the
// other group; on the other group the CTAs only warm the shared expert in L2.
// No CTA waits for another, so the launch is an ordinary one.
__global__ __launch_bounds__(kThreads, 1) void route_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  auto const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  pdl_trigger();
  // Only the owner group routes (DP2 router hand-off, see kRouterRemote).
  bool const router_job = is_owner(a);
  // Router pages depend on nothing: router jobs stage weights and BF16 token
  // vectors at entry.
  if (router_job && tid >= kConsumers) {
    produce_router_early(smem, k, role, tid - kConsumers);
    // Once this job's second router page has landed, an idle producer lane
    // hands HBM to its share of the shared expert's L2 warm-up.
    if (tid == kConsumers + 96) {
      wait_bar(smem_address(smem + kRouterBar) + 8, 0);
      shared_warmup(k, role, kRouterJobs);
    }
  }
  // Without router pages, the other group's share of the shared expert's L2
  // warm-up is requested at entry.
  if (!router_job && tid == 128)
    shared_warmup(k, role, kRouterJobs);
  if (router_job && tid < kConsumers)
    op_router_prejoin(smem, k, role, tid);
}

// Route stage, second kernel (see op_select_slice): input pack and route
// selection into the route table, CTA (token blockIdx % T, slice
// blockIdx / T).
__global__
__launch_bounds__(kSelectThreads) void select_kernel(const __grid_constant__ KernelArgs k) {
  __shared__ float raw_s[E], score_s[E];
  int const t = int(blockIdx.x) % T, slice = int(blockIdx.x) / T;
  pdl_trigger();
  // This thread's expert bias is an input independent of every stage.
  float const bias = k.a.router_bias[threadIdx.x];
  op_select_slice(k, t, slice, bias, raw_s, score_s);
}

__global__ __launch_bounds__(kThreads, 1) void fc1_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  auto const &a = k.a;
  // One CTA per SM (launch): the first kShared CTAs are the shared CTAs (roles
  // kRouted..kGrid-1), dispatched first so that they land on the SMs the route
  // kernel leaves free and stream their call-invariant weights during it; every
  // other CTA is a routed CTA of the call's expert-grouped block schedule,
  // which spreads the blocks over all of them.
  int const routed = int(gridDim.x) - kShared, tid = int(threadIdx.x);
  bool const is_routed = int(blockIdx.x) >= kShared;
  int const role = is_routed ? int(blockIdx.x) - kShared : kRouted + int(blockIdx.x);
  // No trigger at entry: each CTA lets the FC2 kernel launch only from one
  // producer thread (routed: ptid 64, shared: ptid 0), after that thread's
  // griddepcontrol.wait (pdl_release), so the route and select kernels have
  // completed before any FC2 CTA starts and the FC2 kernel may read the route
  // table (two launches back) before its own wait.
  if (is_routed && tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[RoutedFc1Value]);
    prefetch_map(&k.maps.map[RoutedFc1Scale]);
  }
  if (!is_routed && tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[SharedFc1Value]);
    prefetch_map(&k.maps.map[SharedInputValue]);
  }
  Ring const ring = make_ring(smem);
  if (is_routed) {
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
    if (tid < kUpgateMaxTiles)
      init_bar(smem_address(smem + kUpgateTileReady + tid * 8), 1);
    if (tid == 4)
      init_bar(smem_address(smem + kRouteBar), 1);
    if (tid == 5)
      init_bar(smem_address(smem + kUpgateInputBar), 1);
    if (tid < kUpgateMegaSlots || tid < kUpgateMaxTiles || tid == 4 || tid == 5)
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  if (!is_routed && tid == 0) {
    init_bar(smem_address(smem + kSharedInputBar), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  int const tmem_owner_base = is_routed ? kConsumers + 64 : 0;
  if (tid >= tmem_owner_base && tid < tmem_owner_base + 32) {
    if (is_routed)
      asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                       smem_address(smem))
                   : "memory");
    else
      shared_tc::tmem_alloc(smem_address(smem), kSharedGuTmemColumns);
    shared_tc::tmem_relinquish();
  }
  __syncthreads();
  Context c{tid,
            0u,
            0u,
            *reinterpret_cast<uint32_t *>(smem),
            smem,
            reinterpret_cast<float *>(smem + kBridgeOffset),
            Producer{ring, 0u, tid - kConsumers},
            Consumer{ring, 0u}};
  if (c.produces()) {
    if (is_routed) {
      if (c.producer.ptid < 32) {
        pdl_wait();
        // Every route of the call (one per lane): the expert-grouped block
        // schedule of this CTA.
        build_upgate_schedule(c, a, role, routed);
      } else if (c.producer.ptid == 64) {
        // Idle producer warp 2 requests the B operand (the eight tokens'
        // NVFP4 inputs packed by the select kernel) and lets the FC2 kernel
        // launch (after its own wait), off the weight-stream path of warp 0.
        pdl_wait();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        uint32_t const input_bar = smem_address(smem + kUpgateInputBar);
        expect_bytes(input_bar, kUpgateBBytes + kUpgateBScaleBytes);
        bulk_load(smem + kUpgateB, a.routed_input, kUpgateBBytes, input_bar);
        bulk_load(smem + kUpgateBScale, a.routed_input_sf, kUpgateBScaleBytes, input_bar);
        pdl_release();
      }
      produce_routed_upgate(c, k, role);
    } else {
      produce_shared_upgate(c, k, role);
    }
  } else {
    if (is_routed)
      op_routed_upgate(c, a);
    else
      op_shared_upgate(c, a, role);
  }
  // Every MMA has completed (the epilogues waited for the final commits) and
  // every accumulator read has retired.
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncthreads();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32) {
    if (is_routed)
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(c.tmem)
                   : "memory");
    else
      shared_tc::tmem_free(c.tmem, kSharedGuTmemColumns);
  }
}

__global__ __launch_bounds__(kThreads, 1) void fc2_kernel(const __grid_constant__ KernelArgs k) {
  extern __shared__ __align__(1024) uint8_t smem[];
  auto const &a = k.a;
  // The twelve shared CTAs take the lowest block indices: they are dispatched
  // first (onto the SMs the FC1 kernel leaves free) and their weight stream,
  // which depends on no stage of this call, starts before the routed CTAs'.
  int const role = (int(blockIdx.x) + kRouted) % kGrid, tid = int(threadIdx.x);
  pdl_trigger();
  if (role < kRouted && tid == kConsumers + 96) {
    prefetch_map(&k.maps.routed_fc2_full);
    prefetch_map(&k.maps.routed_fc2_k128);
  }
  if (role >= kRouted && tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[SharedFc2Value]);
    prefetch_map(&k.maps.map[SharedMidValue]);
  }
  Ring const ring = make_ring(smem);
  if (role < kRouted && tid >= kConsumers && tid < kConsumers + 32) {
    // Routed producer warp 0 initializes every routed FC2 barrier itself and
    // starts the weight stream before the CTA startup join (TMEM allocation,
    // __syncthreads): a CTA landing as an FC1 CTA exits loses no prologue
    // time on it. Every other warp touches these barriers only after the
    // join, which this warp reaches after the initialization.
    int const ptid = tid - kConsumers;
    // The route table was written by the select kernel, two launches back:
    // every FC1 CTA issues launch_dependents only after its own
    // griddepcontrol.wait (and a release fence), so the select kernel had
    // completed before this kernel launched. Request it first; the barrier
    // setup below overlaps its L2 round trip.
    RouteLoad const routes = fetch_routes(a, token(role), ptid);
    if (ptid == 0)
      init_bar(smem_address(smem + kRouteBar), 1);
    if (ptid == 1)
      init_bar(smem_address(smem + kDownACopied), 4);
    if (ptid == 3) {
      init_bar(smem_address(smem + kSharedSeenBar), 1);
      init_bar(smem_address(smem + kFc1DoneBar), 1);
    }
    if (ptid >= 8 && ptid < 8 + kDownSlots) {
      int const s = ptid - 8;
      init_bar(smem_address(smem + kOvFull + s * 8), 1);
      init_bar(smem_address(smem + kOvEmpty + s * 8), 1);
      init_bar(smem_address(smem + kOvDone + s * 8), 1);
      init_bar(smem_address(smem + kOvLoaded + s * 8), 4);
    }
    if (ptid == 0 || ptid == 1 || ptid == 3 || (ptid >= 8 && ptid < 8 + kDownSlots))
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    __syncwarp();
    // The routes and the FC2 weights they select are read before this
    // kernel's wait; only the FC1 outputs (consumers) wait for the FC1 kernel.
    store_routes(routes, ptid);
    if (ptid == 0)
      produce_down_overlap(smem, k, role, 0, kDownInFlight);
  }
  if (tid == 0)
    *reinterpret_cast<uint32_t *>(smem + 8) = load_relaxed_gpu(a.ready[a.rank]) + 1u;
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
  __syncthreads();
  Context c{tid,
            *reinterpret_cast<uint32_t *>(smem + 8),
            0u,
            *reinterpret_cast<uint32_t *>(smem),
            smem,
            reinterpret_cast<float *>(smem + kBridgeOffset),
            Producer{ring, uint32_t(kSharedGuResumeItems), tid - kConsumers},
            Consumer{ring, uint32_t(kSharedGuResumeItems)}};
  if (c.produces()) {
    if (role < kRouted) {
      // The rest of the weight stream (tiles kDownInFlight..11; the first
      // ones were requested before the startup join).
      if (c.producer.ptid == 0)
        produce_down_overlap(smem, k, role, kDownInFlight, 12);
    } else {
      produce_shared_down(c, k, role);
    }
  } else {
    if (role < kRouted) {
      c.comm_epoch = c.local_epoch;
      op_routed_down_overlap(c, a, role);
    } else {
      op_shared_down(c, k, role);
    }
  }
  if (role < kRouted) {
    // Routed CTAs end without a CTA-wide join: consumer warp 4 releases TMEM
    // once the four epilogue warps have read the FC2 accumulators
    // (op_routed_down_overlap arrives on named barrier 9 after its
    // tcgen05.wait::ld), while those warps go on with the partial's push.
    if (tid >= 128 && tid < 160) {
      asm volatile("bar.sync 9, 160;" ::: "memory");
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(c.tmem)
                   : "memory");
    }
    return;
  }
  // Release TMEM after shared down has read its accumulators.
  __syncthreads();
  if (tid < 32)
    shared_tc::tmem_free(c.tmem, kSharedGuTmemColumns);
}

__global__ __launch_bounds__(128) void combine_kernel(const __grid_constant__ KernelArgs k) {
  auto const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  pdl_trigger();
  // The generation is read before this CTA's arrival (below), hence before
  // the final arrival publishes it (combine_reduce).
  __shared__ uint32_t generation;
  if (tid == 0)
    generation = load_relaxed_gpu(a.ready[a.rank]) + 1u;
  // The residual is a caller input: read it before the FC2 kernel completes.
  float residual[kChunkTiles] = {};
  if (is_owner(a)) {
    uint16_t const *const row =
        a.attention_residual + size_t(token(role)) * H + chunk(role) * kChunkRows + tid;
#pragma unroll
    for (int m = 0; m < kChunkTiles; ++m)
      residual[m] = m3::bf16(row[m * 128]);
  }
  __syncthreads();
  uint32_t const epoch = generation;
  // This CTA's arrival on the completion counter touches only combine-kernel
  // state (no earlier kernel of this call writes it), so its L2 atomic round
  // trip overlaps the FC2 kernel's drain instead of the reduction. The barrier
  // above follows thread 0's generation read, so that read precedes this
  // arrival; only the publication of the generation (after every CTA has
  // arrived) waits for the FC2 kernel, in combine_reduce after the wait.
  uint32_t arrival = 0u;
  if (tid == 0)
    asm volatile("atom.relaxed.gpu.global.add.u32 %0,[%1],%2;"
                 : "=r"(arrival)
                 : "l"(arena(a, a.rank) + kCombineArrive), "r"(1u)
                 : "memory");
  pdl_wait();
  combine_reduce(a, role, epoch, residual, arrival);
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
    // One box holds a block's 32 gate rows, then its 32 up rows.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(I / 8), uint64_t(2 * E)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(8) * (H / 2), uint64_t(I) * (H / 2)};
    uint32_t box[5] = {128u, 8u, uint32_t(kUpgateK / 256), uint32_t(kUpgateBlockChannels / 8), 2u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Routed FC1 scales: rows are 384 bytes apart; one request carries the
    // 128-byte segment (K2048 of codes, four K512 items) of each row.
    uint64_t dims[4] = {128u, uint64_t(I), uint64_t(2 * E), uint64_t(H / 2048)};
    uint64_t strides[3] = {uint64_t(H / 16), uint64_t(I) * (H / 16), 128u};
    uint32_t box[4] = {128u, uint32_t(kUpgateBlockChannels), 2u, 1u};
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

namespace {
cudaError_t launch_kernel(void (*kernel)(KernelArgs), KernelArgs const &arguments,
                          cudaStream_t stream, int grid, int threads, int smem, bool programmatic) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(grid);
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attributes[1]{};
  int count = 0;
  if (programmatic) {
    attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[count++].val.programmaticStreamSerializationAllowed = 1;
  }
  config.attrs = attributes;
  config.numAttrs = count;
  return cudaLaunchKernelEx(&config, kernel, arguments);
}
} // namespace

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status;
  // Every kernel of the call prefers the maximum shared-memory carveout. An SM
  // changes its L1 / shared-memory split only while it holds no CTA, so a small
  // route-stage or combine CTA placed on an idle SM with a small carveout would
  // keep the next stage's one-per-SM CTAs off that SM until it drains.
  void (*const kernels[])(KernelArgs) = {route_kernel, select_kernel, fc1_kernel, fc2_kernel,
                                         combine_kernel};
  for (auto kernel : kernels)
    if ((status = cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                       cudaSharedmemCarveoutMaxShared)) != cudaSuccess)
      return status;
  if ((status = cudaFuncSetAttribute(route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kRouteSmemBytes)) != cudaSuccess ||
      (status = cudaFuncSetAttribute(fc1_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kFc1SmemBytes)) != cudaSuccess ||
      (status = cudaFuncSetAttribute(fc2_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kFc2SmemBytes)) != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  // No route-stage CTA waits for another CTA of its kernel. The FC2 kernel's
  // shared -> routed hand-off needs all of its CTAs (one per SM) resident at
  // once; the FC1 kernel also takes one CTA per SM.
  int route_blocks = 0, fc1_blocks = 0, fc2_blocks = 0;
  if ((status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&route_blocks, route_kernel, kThreads,
                                                              kRouteSmemBytes)) != cudaSuccess ||
      (status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fc1_blocks, fc1_kernel, kThreads,
                                                              kFc1SmemBytes)) != cudaSuccess ||
      (status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&fc2_blocks, fc2_kernel, kThreads,
                                                              kFc2SmemBytes)) != cudaSuccess)
    return status;
  int const sms = properties.multiProcessorCount;
  bool const route_ok = route_blocks >= 1;
  *resident_ctas = route_ok ? min(fc1_blocks, fc2_blocks) * sms : 0;
  return cudaSuccess;
}

// The call's five kernels; the select, FC1, FC2 and combine kernels launch
// programmatically (their CTAs set up while the predecessor drains and wait
// for it with pdl_wait()); the route kernel starts after all earlier work.
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaError_t status;
  // The FC1 kernel takes one CTA per SM (device metadata; the workspace
  // guarantees at least kGrid co-resident CTAs, hence at least kGrid SMs).
  int device = 0, sms = 0;
  if ((status = cudaGetDevice(&device)) != cudaSuccess ||
      (status = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device)) !=
          cudaSuccess)
    return status;
  int const fc1_grid = sms > kGrid ? sms : kGrid;
  if ((status = launch_kernel(route_kernel, arguments, stream, kRouteGrid, kThreads,
                              kRouteSmemBytes, false)) != cudaSuccess ||
      (status = launch_kernel(select_kernel, arguments, stream, kSelectGrid, kSelectThreads, 0,
                              true)) != cudaSuccess ||
      (status = launch_kernel(fc1_kernel, arguments, stream, fc1_grid, kThreads, kFc1SmemBytes,
                              true)) != cudaSuccess ||
      (status = launch_kernel(fc2_kernel, arguments, stream, kGrid, kThreads, kFc2SmemBytes,
                              true)) != cudaSuccess)
    return status;
  return launch_kernel(combine_kernel, arguments, stream, kRouted, 128, 0, true);
}
} // namespace moe_b1::kernels
