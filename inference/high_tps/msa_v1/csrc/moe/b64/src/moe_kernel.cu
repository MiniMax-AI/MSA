#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/moe_kernel.hpp"

namespace moe_b64::kernels {
// One call = four stream-ordered kernels: the route kernel (cooperative
// launch, no programmatic dependency on earlier work), then the FC1, FC2 and
// combine kernels, each launched with programmatic dependent launch. The
// first three run on the device-sized grid (one CTA per SM), the combine
// kernel on kCombineCtasPerSm CTAs per SM:
//   route   router jobs on CTAs 0..95, route selection of this group's tokens
//           on the producers of router CTAs select_index (layout.hpp), the
//           input pack of this group's tokens on the pack CTAs 96..127 (into
//           this rank's and the peer rank's arenas); the builder CTA adopts
//           every route record, builds the expert groups, confirms every
//           packed input and stores the group tables in the arena. The CTAs
//           without a stage-1 role (the shared CTAs, the last kShared, and the
//           idle CTAs before them) issue the head-time L2 prefetches of the
//           FC1 weight scales and the shared weights; the pack CTAs prefetch
//           the first FC1 weight pages.
//   fc1     the expert-grouped FC1 units (dynamic tickets) on the routed
//           CTAs (every CTA but the last kShared); shared up/gate on the
//           shared CTAs. Every thread lets the FC2 kernel launch only after
//           its own pdl_wait().
//   fc2     the expert-grouped FC2 units on the routed CTAs (the last
//           kFc2StreamCtas); shared down on the shared CTAs before them; every
//           CTA's free warps push this rank's partials of the combine segments
//           (token, FC2 unit) to the token's group as soon as each segment's
//           records exist (mostly under the stream). A routed CTA resident
//           before the FC1 kernel completes imports the group tables (route
//           kernel, two launches back) and requests its first unit's weight
//           pages before its pdl_wait().
//   combine every CTA receives this group's segments (rank-ordered
//           reduction, residual, output rows).
// Routed warp roles in fc1 / fc2: consumer warps 0-3 epilogue (drains), 4-7
// FC1 B stager (fc1; fc2: routed-input retirement, then pushes); producer
// warp 0 lane 0 TMA, one elected lane of producer warp 1 MMA, producer warps
// 2-3 scale formatters.

// The CTA's call generation from its own counter of kernel `kernel`.
__device__ __forceinline__ uint32_t advance_generation(Args const &a, int kernel, int role) {
  uint32_t *const count = reinterpret_cast<uint32_t *>(arena(a) + kCallGenerations(kernel)) + role;
  uint32_t entry_count;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(entry_count) : "l"(count) : "memory");
  uint32_t const generation = entry_count + 1u;
  asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(count), "r"(generation) : "memory");
  return generation;
}

__global__ __launch_bounds__(kThreads, 1) void route_kernel(const __grid_constant__ KernelArgs k) {
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  int const shared_base = int(gridDim.x) - kShared;
  bool const stage1 = role < kMinRouted;
  bool const routed = role < kStreamCtas, produces = tid >= kConsumers;
  bool const idle = role >= kMinRouted && role < shared_base;
  bool const builder = role == builder_role(int(gridDim.x));
  int const ptid = tid - kConsumers;
  bool const router_job = routed && role >= kRouterBase && role < kRouterBase + kRouterJobs;
  float route_bias = 0.f;
  if (routed && produces)
    route_bias = a.router_bias[ptid];
  // Router producers load their first four token chunks (kRouterPreload)
  // before the entry barrier: the loads depend on nothing and land while the
  // CTA initializes.
  RouterWords router_x[kRouterPreload];
  if (router_job && produces)
    router_preload(a, role - kRouterBase, ptid, router_x);
  bool const pack_cta = stage1 && role >= kPackBase && role < kPackBase + kPackCtas;
  // The router weights depend on nothing: thread 0 initializes and arms their
  // barrier first, then consumer warps 0-3 request their 16 rows, four each.
  if (tid < 128 && router_job) {
    if (tid == 0) {
      init_bar(bar(kBarRouterPage), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      router_weights_arm();
    }
    epilogue_sync();
    if ((tid & 31) < 4)
      router_weights(a, role - kRouterBase, (tid & 31) + 4 * (tid >> 5));
  }
  if (tid == 0) {
    if (stage1 || builder) {
      // Router token buffers (four producer warps), or a pack CTA's input
      // row buffers (one bulk copy each).
      for (int b = 0; b < kRouterBuffers; ++b)
        init_bar(bar(kBarXFull + b * 8), router_job ? 4 : 1);
      init_bar(bar(kBarAdopted), 1);
      init_bar(bar(kBarRouterRetired), 1);
    }
    *smem_at<int>(kRouterPassesDone) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // A pack CTA's row copies (they need only the row barriers above), ahead
    // of the generation's round trip, which they overlap.
    if (pack_cta)
      pack_request_rows(a, role - kPackBase, kPackCtas, kPackCtaRounds);
    *smem_at<uint32_t>(kGeneration) = advance_generation(a, 0, role);
  }
  fence_before();
  __syncthreads();
  fence_after();
  // The FC1 kernel may launch once this CTA's entry (barriers, router weight
  // and pack row requests, generation) is done: its early-resident CTAs'
  // prologues then never contend with the entry's requests.
  pdl_trigger();
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // The next call claims its tickets from the other parity's counters, last
  // used by the previous call (which has exited: this kernel starts after it).
  if (role == 0 && tid == 0) {
    *work_counter(a, (generation & 1u) ^ 1u) = 0u;
    *work2_counter(a, (generation & 1u) ^ 1u) = 0u;
    *push_counter(a, (generation & 1u) ^ 1u) = 0u;
    *reinterpret_cast<uint32_t *>(arena(a) + kPackCounter + 16 * ((generation & 1u) ^ 1u)) = 0u;
  }
  // The input pack of this group's tokens (layout.hpp): the pack CTAs
  // 96..127, every item from the call's start, on all their threads.
  if (pack_cta) {
    // Consumer warp 5 issues its share of the head-time L2 prefetch
    // (op_routed.cuh prefetch_pack_tiles) before the first pack round.
    op_input_pack(a, role - kPackBase, kPackCtas, kPackCtaRounds, tid, generation, [&](int t) {
      if (t >= 160 && t < 192)
        prefetch_pack_tiles(k, role - kPackBase, t - 160, generation,
                            role - kPackBase <
                                group_end(a, own_group(a)) - group_begin(a, own_group(a)));
    });
  }
  if (routed) {
    if (router_job) {
      if (produces)
        router_produce(a, role - kRouterBase, ptid, router_x);
      else
        router_consume(a, role - kRouterBase, tid, generation);
    }
    if (produces) {
      int const own = own_group(a);
      // One call site in a rolled loop: round x selects a token of router
      // pass x, so the second round runs warm selection code.
#pragma unroll 1
      for (int x = 0; x < kSelectRounds; ++x) {
        int const selected = select_index(role, a.rank & (GROUP_RANKS - 1), router_split(a), x);
        if (selected >= 0 && selected < group_end(a, own) - group_begin(a, own) &&
            routes_token(a, selected)) {
          // The selected token's logits are complete once every router job
          // has run the pass of its chunk (pass x): the selection polls once
          // this CTA's own job has.
          while (*reinterpret_cast<int volatile *>(smem_at<int>(kRouterPassesDone)) <= x)
            __nanosleep(64);
          select_routes(a, selected, ptid, route_bias, generation);
        }
      }
    }
  }
  if (builder) {
    // A builder without a stage-1 role keeps its CTA's share of the head-time
    // FC1 weight-scale prefetch (as an idle CTA's warp 0 would), on consumer
    // warp 5: warps 0-3 join the route slot placement.
    if (idle && tid >= 160 && tid < 192)
      prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted, tid - 160, generation);
    // Consumer warp 6 confirms every call token's packed input: pack CTA p's
    // tokens after its one GPU-scope release, the peer group's after the
    // peer's last packer's system-scope release (lane p: pack CTA p's first
    // item; lane 0 also the peer group's flag), so every packed row is
    // complete once this kernel has completed.
    if (tid >= 192 && tid < 224) {
      int const lane = tid & 31, own = own_group(a);
      int const first = group_begin(a, own), n = group_end(a, own) - first;
      static_assert(kPackCtas == 32);
      uint32_t const *const own_flag = lane < n ? input_flag(a, first + lane) : nullptr;
      uint32_t const *const peer_flag =
          lane == 0 ? input_flag(a, group_begin(a, own ^ 1)) : nullptr;
      for (int spins = 0;; ++spins) {
        uint32_t own_value = generation, peer_value = generation;
        if (own_flag)
          asm volatile("ld.relaxed.sys.global.u32 %0,[%1];"
                       : "=r"(own_value)
                       : "l"(own_flag)
                       : "memory");
        if (peer_flag)
          asm volatile("ld.relaxed.sys.global.u32 %0,[%1];"
                       : "=r"(peer_value)
                       : "l"(peer_flag)
                       : "memory");
        bool const done =
            int32_t(own_value - generation) >= 0 && int32_t(peer_value - generation) >= 0;
        if (__all_sync(0xffffffffu, done))
          break;
        __nanosleep(spins < 8 ? 64 : 256);
      }
      asm volatile("fence.acquire.sys;" ::: "memory");
    }
    // Group construction (op_router.cuh): the producer warps build the
    // groups (build_groups ends at the placers' first meeting), consumer
    // warps 0-3 join them for the route slot placement (one round); the
    // placers then store the tables for the FC1 / FC2 kernels. Two passes of
    // one rolled loop: the first (rehearse) builds and places a synthetic
    // routing while the route records still cross between the ranks, so the
    // real pass runs the once-per-call build and placement code from the
    // instruction cache instead of fetching it on the stage's critical path
    // (the rehearsal's tables are overwritten and never exported).
    if (produces || tid < 128) {
      if (produces && router_job)
        wait_bar(bar(kBarRouterRetired), 0);
      int const x = produces ? ptid : kProducers + tid;
#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass) {
        // The tables are read only once this kernel has completed: every
        // route record is adopted before region 1 is ranked (one adoption
        // phase, no early region-1 publication).
        if (produces)
          build_groups(a, ptid, generation, pass == 0);
        else
          placement_sync();
        place_routes(a, x);
        placement_sync();
      }
      uint32_t *const tables = reinterpret_cast<uint32_t *>(arena(a) + kTables);
      // Every word of this thread read first, then stored (one shared-memory
      // round trip, not one per word).
      constexpr int kWords = kTableWordsA + kTableWordsB, kPer = (kWords + kPlacers - 1) / kPlacers;
      uint32_t v[kPer];
#pragma unroll
      for (int i = 0; i < kPer; ++i) {
        int const w = x + i * kPlacers;
        v[i] = w < kTableWordsA ? smem_at<uint32_t>(kGroupTotal)[w]
               : w < kWords     ? smem_at<uint32_t>(kGroupExpert)[w - kTableWordsA]
                                : 0u;
      }
#pragma unroll
      for (int i = 0; i < kPer; ++i)
        if (x + i * kPlacers < kWords)
          tables[x + i * kPlacers] = v[i];
    }
  } else if (role >= shared_base) {
    // Consumer warp 7: its block's shared weights; consumer warp 6 at the
    // same time: this CTA's share of the head-time FC1 weight-scale prefetch
    // (paced from the router weights' landing, as on the idle CTAs, so the
    // CTA's last pieces leave on schedule and land before the route kernel
    // completes).
    if (tid >= kConsumers - 32)
      shared_prefetch(a, role - shared_base, tid - (kConsumers - 32), generation);
    else if (tid >= kConsumers - 64)
      prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted, tid - (kConsumers - 64),
                           generation);
  } else if (idle && tid < 32) {
    prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted, tid, generation);
  }
}

// The FC1 (kFc2 false) or FC2 kernel.
template <bool kFc2>
__global__ __launch_bounds__(kThreads, 1) void units_kernel(const __grid_constant__ KernelArgs k) {
  uint8_t *const smem = dynamic_smem();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  // The FC2 kernel lets the combine kernel launch once its entry barrier has
  // passed. Every thread of the FC1 kernel lets the FC2 kernel launch only
  // after its own pdl_wait() and the group-table import: the FC2 kernel then
  // starts only after the route kernel has completed, so it may read the
  // route kernel's group tables before its own pdl_wait().
  // FC1: every CTA but the shared ones streams routed units (the FC1 kernel
  // has no idle CTAs: more streams, more weight pages in flight). FC2: the
  // first kStreamCtas CTAs; the rest run shared down jobs.
  int const routed_ctas = kFc2 ? kFc2StreamCtas : int(gridDim.x) - kShared;
  // FC1: the last kShared CTAs run shared up/gate (token part x channel
  // block). FC2: the first gridDim.x - kFc2StreamCtas CTAs run the shared
  // down jobs (no shared CTA runs more than ceil(jobs / CTAs) of them): the
  // grid's CTAs take the SMs in index order as the FC1 CTAs exit, so the
  // shared down CTAs land first and request their first job's weights while
  // the FC1 kernel drains; routed CTA r is CTA shared_ctas + r.
  int const shared_ctas = kFc2 ? int(gridDim.x) - routed_ctas : kShared;
  int const shared_base = kFc2 ? 0 : int(gridDim.x) - kShared;
  int const routed_base = kFc2 ? shared_ctas : 0;
  bool const routed = role >= routed_base && role < routed_base + routed_ctas,
             produces = tid >= kConsumers;
  bool const shared = role >= shared_base && role < shared_base + shared_ctas;
  int const ptid = tid - kConsumers;
  if (tid == 0) {
    uint32_t const generation = advance_generation(a, kFc2 ? 2 : 1, role);
    if (routed) {
      for (int s = 0; s < kRingSlots; ++s) {
        init_bar(bar(kBarEmpty + s * 8), 1);
        init_bar(bar(kBarLoaded + s * 8), 1);
        init_bar(bar(kBarRaw + s * 8), 1);
        init_bar(bar(kBarScaled + s * 8), kFormatters);
      }
      for (int b = 0; b < 2; ++b) {
        init_bar(bar(kBarAccFull + b * 8), 1);
        init_bar(bar(kBarAccFree + b * 8), 4);
      }
      for (int q = 0; q < kQueueDepth; ++q) {
        init_bar(bar(kBarUnitFull + q * 8), 1);
        init_bar(bar(kBarUnitEmpty + q * 8), kQueueReaders);
        init_bar(bar(kBarStagerFull + q * 8), 1);
        init_bar(bar(kBarStagerEmpty + q * 8), kStagerReaders);
      }
      // FC1 B chunk READY: the four stager warps' scale stores and the
      // value gathers' bytes (one expect-tx arrival).
      for (int b = 0; b < kFc1Buffers; ++b) {
        init_bar(bar(kBarB + b * 8), 5);
        init_bar(bar(kBarBFree + b * 8), 1);
      }
      for (int b = 0; b < 2; ++b) {
        init_bar(bar(kBarFc2B + b * 8), 1);
        init_bar(bar(kBarFc2Copy + b * 8), 1);
        init_bar(bar(kBarFc2Free + b * 8), 1);
      }
      init_bar(bar(kBarInputs), 1);
      init_bar(bar(kBarLastPassOrder), 1);
    } else if (shared) {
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
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *smem_at<uint32_t>(kGeneration) = generation;
  }
  if (tid >= kConsumers + 64 && tid < kConsumers + 96) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                     smem_address(smem + kTmemSlot))
                 : "memory");
    shared_tc::tmem_relinquish();
  }
  if (routed && tid == kConsumers + 96) {
    if (kFc2) {
      prefetch_map(&k.maps.map[RoutedFc2Full]);
    } else {
      prefetch_map(&k.maps.map[RoutedFc1Value]);
      prefetch_map(&k.maps.map[RoutedFc1Scale]);
    }
  }
  if (!kFc2 && routed && tid == kConsumers - 128) {
    prefetch_map(&k.maps.map[RoutedInput0]);
    prefetch_map(&k.maps.map[RoutedInput1]);
  }
  // FC1 kernel: the speculative weight-page prefetch (call-invariant bytes),
  // before the wait, shared by the CTAs past the first gridDim.x - kMinRouted:
  // those take the SMs of the route kernel's CTAs without a stage-1 role,
  // which exit while the router's HBM loads are still in flight; the others
  // land once the stage-1 CTAs have exited.
  if (!kFc2 && role >= int(gridDim.x) - kMinRouted && tid >= kConsumers - 32 && tid < kConsumers)
    prefetch_spec_fc1_pages(k, role - (int(gridDim.x) - kMinRouted), kMinRouted,
                            tid - (kConsumers - 32));
  fence_before();
  __syncthreads();
  fence_after();
  uint32_t const tmem = *smem_at<uint32_t>(kTmemSlot);
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  if (kFc2)
    pdl_trigger();
  if (routed) {
    // FC1 kernel: the route kernel's group tables and every packed input are
    // complete after pdl_wait(). FC2 kernel: the tables (route kernel, two
    // launches back) are complete before it (every FC1 thread triggers only
    // after its own wait); its FC1 tiles only after it, so every FC2 thread
    // that reads them waits first (the producer once it has requested its
    // first unit's pages, the formatters before staging that unit's B
    // operand, the issuer, the epilogue, the stager warps and the pushers).
    if (!kFc2)
      pdl_wait();
    // Every thread's table words are requested at once (one round trip),
    // then stored: a load-store loop pays one round trip per word.
    {
      constexpr int kWords = kTableWordsA + kTableWordsB, kPer = (kWords + kThreads - 1) / kThreads;
      uint32_t const *const tables = reinterpret_cast<uint32_t const *>(arena(a) + kTables);
      uint32_t v[kPer];
#pragma unroll
      for (int j = 0; j < kPer; ++j)
        v[j] = tid + j * kThreads < kWords ? tables[tid + j * kThreads] : 0u;
#pragma unroll
      for (int j = 0; j < kPer; ++j) {
        int const w = tid + j * kThreads;
        if (w < kTableWordsA)
          smem_at<uint32_t>(kGroupTotal)[w] = v[j];
        else if (w < kWords)
          smem_at<uint32_t>(kGroupExpert)[w - kTableWordsA] = v[j];
      }
    }
    if (!kFc2 && tid == 0)
      arrive_bar(bar(kBarInputs));
    __syncthreads();
    // FC1 kernel: every thread has waited (above) and the tables are imported.
    if (!kFc2)
      pdl_trigger();
    if (produces) {
      if (ptid < 32) {
        if (ptid == 0)
          routed_produce<kFc2>(k, role - routed_base, routed_ctas, generation);
        __syncwarp();
      } else if (ptid < 64) {
        if (kFc2)
          pdl_wait();
        if (elect_one())
          routed_issue(tmem);
        __syncwarp();
      } else {
        routed_format(a, tmem, (ptid - 64) / 32);
      }
    } else if (tid < 128) {
      // FC2 kernel: the epilogue waits inside, after building the last
      // pass's claim order from the tables.
      routed_epilogue<kFc2>(a, tmem, generation, routed_ctas);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    } else if (!kFc2) {
      routed_stage(k, tmem, generation);
    } else {
      // FC2 kernel: the FC1 kernel's routed input rows are dead.
      pdl_wait();
      retire_routed_inputs(a, role - routed_base, routed_ctas, generation);
    }
    // FC2 kernel: the combine pushes of this rank's partials (op_combine.cuh),
    // every pusher group once its warps' FC2 roles have ended: the idle FC1
    // B stager warps (groups 1 and 3) once they have retired the routed input
    // rows, the producer warps (groups 0 and 2) once the TMA producer, MMA
    // issuer and formatters are done, the epilogue warps (groups 4 and 5) once
    // the CTA has drained.
    if (kFc2)
      op_push_global(a, tid & 63,
                     produces     ? (ptid < 64 ? 2 : 0)
                     : tid >= 128 ? (tid >= kConsumers - 64 ? 1 : 3)
                                  : (tid < 64 ? 4 : 5),
                     generation, true);
  } else if (shared) {
    int const sh = role - shared_base;
    if (kFc2) {
      if (produces)
        shared_down_produce(k, sh, shared_ctas, ptid, tmem, generation);
      else
        shared_down_consume(a, sh, shared_ctas, tmem, generation);
      // Then six pusher groups (threads 64g .. 64g + 63) push.
      op_push_global(a, tid & 63, tid / 64, generation, false);
    } else {
      // Shared up/gate: the producers trigger after their pdl_wait() in
      // shared_gu_produce, the consumers (who wait on the producers' pages
      // anyway) here.
      if (produces) {
        shared_gu_produce(k, sh, ptid, tmem, generation);
      } else {
        pdl_wait();
        pdl_trigger();
        shared_gu_consume(a, sh, tmem);
      }
    }
  }
  fence_before();
  __syncthreads();
  fence_after();
  if (tid >= kConsumers + 64 && tid < kConsumers + 96)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem) : "memory");
}

__global__ __launch_bounds__(kCombineThreads,
                             2) void combine_kernel(const __grid_constant__ KernelArgs k) {
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  pdl_trigger();
  if (tid == 0) {
    for (int u = 0; u < kCombineUnits; ++u)
      init_bar(bar(kCombineBar + 8 * u), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    *smem_at<uint32_t>(kGeneration) = advance_generation(a, 3, role);
  }
  // Before the wait (the residual is a call-invariant caller input): this
  // CTA's share of the group's residual rows, which the receives read once,
  // goes to L2 while the FC2 kernel drains (plain prefetch).
  if (tid == 32) {
    int const own = own_group(a);
    size_t const total = size_t(group_end(a, own) - group_begin(a, own)) * H * 2;
    size_t const share = ((total + gridDim.x - 1) / gridDim.x + 255) & ~size_t(255);
    size_t const end = min(total, size_t(role + 1) * share);
    uint8_t const *const residual = reinterpret_cast<uint8_t const *>(a.attention_residual);
#pragma unroll 1
    for (size_t x = size_t(role) * share; x < end; x += 8192)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(residual + x),
                   "r"(uint32_t(min(end - x, size_t(8192))))
                   : "memory");
  }
  __syncthreads();
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // Every partial of this rank was pushed by the FC2 kernel: the CTA's
  // kCombineUnits 64-thread receive units take this group's receives
  // (rank-ordered reductions of the owned segments, their result forwards, the
  // other owners' results); each executes pdl_wait before its first record
  // read (op_receive_all).
  op_receive_all(a, tid & 63, tid / 64, generation);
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
    // as three SW128 K256 panels adjacent within each eight-row atom. A page
    // reads three whole 128-byte lines per row: 128-byte promotion never
    // fetches a line of the row's next page (which the evict-first stream may
    // drop before that page is requested).
    // Coordinates {0, 0, kpanel, half, row/8} with half = 2*expert + gate|up:
    // the page's eight-row atoms land atom-major, gate then up (row 16 a + 8 h
    // + j = channel 8 a + j of half h), so the accumulator lane quadrant of
    // epilogue warp w holds both the gate and the up rows of channels
    // 16w..16w+15. The same bytes as a half-major box.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(2 * E), uint64_t(I / 8)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(I) * (H / 2), uint64_t(8) * (H / 2)};
    uint32_t box[5] = {128u, 8u, 3u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
  }
  {
    // Routed FC1 scales of one unit page: 48 bytes (K768) of 64 gate + 64 up
    // rows, row-major, landing as the page's raw 128 x 48 panel in the value
    // rows' order (eight-row atoms atom-major, gate then up).
    // Coordinates {kbyte, row % 8, half, row / 8}.
    uint64_t dims[4] = {uint64_t(H / 16), 8u, uint64_t(2 * E), uint64_t(I / 8)};
    uint64_t strides[3] = {uint64_t(H / 16), uint64_t(I) * (H / 16), uint64_t(8) * (H / 16)};
    uint32_t box[4] = {48u, 8u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Scale], 4, a.routed_fc1_sf, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE));
  }
  {
    // Routed FC2 values: an FC2 page's 256 output rows x K384 as 128 row
    // pairs (384 bytes: three whole 128-byte lines each), SW128 block l =
    // line l of every pair (dims {byte, pair, line}): whole-line requests only.
    uint64_t dims[3] = {128u, uint64_t(E) * H / 2, 3u}, strides[2] = {uint64_t(I), 128u};
    uint32_t box[3] = {128u, 128u, 3u};
    check(encode(&maps->map[RoutedFc2Full], 3, a.routed_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_NONE));
  }
  {
    // Shared FC1: the 64 gate + 64 up rows of one 64-channel block. Two K128
    // pages per request.
    uint64_t dims[5] = {128, uint64_t(kGuChannels), 2, kGuBlocks, H / 128};
    uint64_t strides[4] = {H, uint64_t(H) * I, uint64_t(kGuChannels) * H, 128};
    uint32_t box[5] = {128, uint32_t(kGuChannels), 2, 1, kSgPages};
    check(encode(&maps->map[SharedFc1Value], 5, a.shared_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  for (int parity = 0; parity < 2; ++parity) {
    // Packed routed input rows of the parity's slab (the FC1 B values): one
    // 128-byte line of four token rows per gather (box {128 bytes, 1 row}),
    // landing as rows of the stager's K-major SW128 atoms. A row index past
    // kMaxTokens (a padded column) reads as zeros.
    uint64_t dims[2] = {uint64_t(H / 2), uint64_t(kMaxTokens)}, strides[1] = {uint64_t(H / 2)};
    uint32_t box[2] = {128u, 1u};
    check(encode(&maps->map[parity ? RoutedInput1 : RoutedInput0], 2,
                 arena_base + size_t(parity) * kPackedParity + kRoutedInput, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
  }
  {
    // Shared input: one up/gate wave's min(P, kWaveTokens) rows (P = part_max(T), the
    // largest token part) of two K128 pages (rows beyond T zero-filled), in
    // the call's packed slab (the outer coordinate: the generation's parity).
    uint64_t dims[4] = {128, uint64_t(a.tokens), H / 128, 2};
    uint64_t strides[3] = {H, 128, kPackedParity};
    uint32_t box[4] = {128, uint32_t(std::min(part_max(a.tokens), kWaveTokens)), kSgPages, 1};
    check(encode(&maps->map[SharedInputValue], 4, arena_base + kSharedInput, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Shared FC2: one 128-row tile x the three K128 panels of K384, the
    // tile's rows 2i + r (i < 128) of a 256-row page (dims {byte, r, row
    // pair, panel}): tile 2p + r of an FC2 unit holds its rows 256p + 2i + r,
    // as the routed FC2 tiles (the records' row order).
    uint64_t dims[4] = {128, 2, uint64_t(H / 2), I / 128}, strides[3] = {I, 2 * I, 128};
    uint32_t box[4] = {128, 1, 128, 3};
    check(encode(&maps->map[SharedFc2Value], 4, a.shared_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  {
    // Shared intermediate: one down job's min(T, 64) token rows x three K128
    // panels (rows beyond T zero-filled).
    uint64_t dims[3] = {128, uint64_t(a.tokens), I / 128}, strides[2] = {I, 128};
    uint32_t box[3] = {128, uint32_t(std::min(a.tokens, kSdBlockTokens)), I / 128};
    check(encode(&maps->map[SharedMidValue], 3, arena_base + kSharedMid, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  if (status != CUDA_SUCCESS)
    return cudaErrorInvalidValue;
  // One CTA per SM of the device (device metadata and the kernel's
  // occupancy, so every plan on the device launches the same grid and the
  // per-CTA call generations stay in lockstep): the route kernel's CTAs
  // beyond the kGrid minimum (no stage-1 role) issue head-time prefetches.
  // Never below the co-resident minimum the workspace verified, never above
  // the generation slots.
  int device = 0, sms = 0, per_sm = 0;
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess)
    error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (error == cudaSuccess)
    error = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, units_kernel<false>, kThreads,
                                                          kSmemBytes);
  if (error != cudaSuccess)
    return error;
  maps->grid = std::max(kGrid, std::min(per_sm * sms, kMaxGrid));
  return cudaSuccess;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status;
  if ((status = cudaFuncSetAttribute(route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kSmemBytes)) != cudaSuccess ||
      (status = cudaFuncSetAttribute(units_kernel<false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes)) !=
          cudaSuccess ||
      (status = cudaFuncSetAttribute(units_kernel<true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes)) !=
          cudaSuccess ||
      (status = cudaFuncSetAttribute(combine_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kCombineSmemBytes)) != cudaSuccess ||
      // The combine CTAs take the SMs the FC2 CTAs leave: the same (maximum
      // shared memory) carveout, so no SM reconfigures between the kernels.
      (status = cudaFuncSetAttribute(combine_kernel, cudaFuncAttributePreferredSharedMemoryCarveout,
                                     int(cudaSharedmemCarveoutMaxShared))) != cudaSuccess)
    return status;
  cudaDeviceProp properties{};
  if ((status = cudaGetDeviceProperties(&properties, device)) != cudaSuccess)
    return status;
  // The route kernel's CTAs poll each other (router passes, route records,
  // packed inputs): one cooperative launch on the device-sized grid.
  int per_sm = 0;
  status =
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, route_kernel, kThreads, kSmemBytes);
  if (status != cudaSuccess)
    return status;
  *resident_ctas = properties.cooperativeLaunch ? per_sm * properties.multiProcessorCount : 0;
  return cudaSuccess;
}

namespace {
cudaError_t launch_kernel(void (*kernel)(KernelArgs), KernelArgs const &arguments,
                          cudaStream_t stream, int smem, bool cooperative, bool programmatic,
                          int grid_scale = 1, int threads = kThreads) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(arguments.maps.grid * grid_scale);
  config.blockDim = dim3(threads);
  config.dynamicSmemBytes = smem;
  config.stream = stream;
  cudaLaunchAttribute attributes[2]{};
  int count = 0;
  if (cooperative) {
    attributes[count].id = cudaLaunchAttributeCooperative;
    attributes[count++].val.cooperative = 1;
  }
  if (programmatic) {
    attributes[count].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attributes[count++].val.programmaticStreamSerializationAllowed = 1;
  }
  config.attrs = attributes;
  config.numAttrs = count;
  return cudaLaunchKernelEx(&config, kernel, arguments);
}
} // namespace

// The call's four kernels; the FC1, FC2 and combine kernels launch
// programmatically (their CTAs set up while the predecessor drains and wait
// for it with pdl_wait(); the FC2 kernel launches once every FC1 thread has
// passed its wait); the route kernel (cooperative) starts after all earlier
// work.
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaError_t status;
  if ((status = launch_kernel(route_kernel, arguments, stream, kSmemBytes, true, false)) !=
          cudaSuccess ||
      (status = launch_kernel(units_kernel<false>, arguments, stream, kSmemBytes, false, true)) !=
          cudaSuccess ||
      (status = launch_kernel(units_kernel<true>, arguments, stream, kSmemBytes, false, true)) !=
          cudaSuccess)
    return status;
  // Its per-CTA generation words (kCallGenerations(3)) hold at most kMaxGrid CTAs.
  int const scale = std::max(1, std::min(kCombineCtasPerSm, kMaxGrid / arguments.maps.grid));
  return launch_kernel(combine_kernel, arguments, stream, kCombineSmemBytes, false, true, scale,
                       kCombineThreads);
}
} // namespace moe_b64::kernels
