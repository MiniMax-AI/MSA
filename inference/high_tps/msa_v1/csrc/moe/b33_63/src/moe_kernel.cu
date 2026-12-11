#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/moe_kernel.hpp"

namespace moe_b33_63::kernels {
// One call = four stream-ordered kernels: the route kernel (a cooperative
// launch) and the FC1, FC2 and combine kernels (programmatic dependent
// launches), on the device-sized grid (one CTA per SM; the combine kernel up
// to kCombineCtasPerSm per SM):
//   route   (cooperative): router jobs on CTAs 0..95, route selection of this
//           group's tokens on the producers of router CTAs select_index
//           (layout.hpp), the input pack of this group's tokens on the pack
//           CTAs 96..127 (into this rank's and the peer rank's arenas); the
//           builder CTA adopts every route record, builds the expert groups,
//           confirms every packed input and stores the group tables in the
//           arena. The CTAs without a stage-1 role (the last kShared and the
//           idle ones) issue the head-time L2 prefetches of the FC1 weight
//           scales and the shared weights; the stage-1 CTAs prefetch FC1
//           weight pages (tiles 0 and 1, the first units). Only the builder
//           issues launch_dependents (once it has built the groups), so the
//           FC1 kernel launches once the other route CTAs have exited.
//   fc1     the expert-grouped FC1 units (dynamic tickets) on the routed
//           CTAs; shared up/gate on the last kShared CTAs. Every thread lets
//           the FC2 kernel launch only after its own pdl_wait().
//   fc2     the expert-grouped FC2 units on the routed CTAs; shared down on
//           the grid's first CTAs (fc2_routed_ctas); every CTA's free warps
//           push this rank's partials of the combine segments (token, FC2
//           unit) to the token's group (owner mode: the segment's owner) as
//           soon as each segment's records exist (mostly under the stream).
//           A routed CTA resident before the FC1 kernel completes imports the
//           group tables (route kernel, two launches back) and requests its
//           first unit's weight pages before its pdl_wait().
//   combine every CTA receives this group's segments (rank-ordered
//           reduction, residual, output rows). The FC2 kernel leaves every
//           SM room for one combine CTA, so the first-dispatched combine CTAs
//           (the owned positions) are resident and through their entry while
//           the FC2 kernel still runs.
// Routed warp roles in fc1 / fc2: consumer warps 0-3 epilogue (drains), 4-7
// FC1 B stager (fc1; fc2: routed input retirement, then pushes); producer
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
  // No launch_dependents at entry: the FC1 kernel launches once every other
  // route CTA has exited and the builder has built the groups (the FC1 CTAs
  // then set up while the route kernel completes instead of waiting in
  // griddepcontrol.wait from the call's start).
  int const shared_base = int(gridDim.x) - kShared;
  bool const stage1 = role < kMinRouted;
  bool const routed = role < kStreamCtas, produces = tid >= kConsumers;
  bool const idle = role >= kMinRouted && role < shared_base;
  bool const builder = role == kBuilder;
  int const ptid = tid - kConsumers;
  bool const router_job = routed && role >= kRouterBase && role < kRouterBase + kRouterJobs;
  float route_bias = 0.f;
  if (routed && produces)
    route_bias = a.router_bias[ptid];
  // Router producers load their first kRouterPreload (four) token chunks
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
    if (stage1) {
      // Router token buffers (four producer warps), or a pack CTA's input
      // row buffers (one bulk copy each).
      for (int b = 0; b < kRouterBuffers; ++b)
        init_bar(bar(kBarXFull + b * 8), router_job ? 4 : 1);
      init_bar(bar(kBarGroupsOwn), 1);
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
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // The next call claims its tickets from the other parity's counters, last
  // used by the previous call (which has exited: this kernel starts after it).
  if (role == 0 && tid == 0) {
    *work_counter(a, (generation & 1u) ^ 1u) = 0u;
    *work2_counter(a, (generation & 1u) ^ 1u) = 0u;
    *push_counter(a, (generation & 1u) ^ 1u) = 0u;
    *receive_counter(a, (generation & 1u) ^ 1u) = 0u;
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
      // A route-selection CTA's first producer warp, its selections stored:
      // its share of the tile-1 pages' L2 prefetch.
      if (ptid < 32 && role >= kSelectBase && role < kSelectBase + kSelectCtas)
        prefetch_tile1_pages(k, role - kSelectBase, ptid);
      if (builder) {
        if (router_job)
          wait_bar(bar(kBarRouterRetired), 0);
        // Region 1 (this group's cold experts) is known before the other
        // group's routes are in: published for the first-wave prefetch by
        // consumer warp 5 (below), so no producer's release fence delays the
        // second adoption phase.
        build_groups(a, ptid, generation);
      }
    }
  }
  if (builder) {
    // Consumer warp 5 (done with its router passes) publishes region 1 once
    // the producers have written it (kBarGroupsOwn, arrived after their
    // meeting; its expert ids are rewritten later with the same values).
    if (tid >= 160 && tid < 192) {
      wait_bar(bar(kBarGroupsOwn), 0);
      publish_region1(a, tid - 160, *smem_at<int>(kOwnGroups), generation);
    }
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
    // The route slot placement of group construction (op_router.cuh): the
    // producer warps once they have written the group tables (build_groups
    // ends at the placers' first meeting), the epilogue warps joining them.
    // The placers then store the tables for the FC1 / FC2 kernels.
    if (produces || tid < 128) {
      // The builder is the route kernel's last running CTA: the FC1 kernel
      // may launch while it places the routes and stores the tables (its CTAs
      // set up on the SMs the other route CTAs have left and wait for this
      // kernel in griddepcontrol.wait).
      if (tid == kConsumers)
        pdl_trigger();
      if (!produces)
        placement_sync();
      int const x = produces ? ptid : kProducers + tid;
      place_routes(a, x);
      placement_sync();
      uint32_t *const tables = reinterpret_cast<uint32_t *>(arena(a) + kTables);
      for (int w = x; w < kTableWordsA + kTableWordsB; w += kPlacers)
        tables[w] = w < kTableWordsA ? smem_at<uint32_t>(kGroupTotal)[w]
                                     : smem_at<uint32_t>(kGroupExpert)[w - kTableWordsA];
    }
  } else if (role >= shared_base) {
    // Consumer warp 7: this CTA's share of the head-time FC1 weight-scale
    // prefetch, then its block's shared weights.
    if (tid >= kConsumers - 32) {
      prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted,
                           tid - (kConsumers - 32), generation);
      shared_prefetch(a, role - shared_base, tid - (kConsumers - 32), generation);
    }
  } else if (idle && tid < 32) {
    prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted, tid, generation);
  }
  // The FC1 kernel's first wave: stage-1 CTA c (consumer thread 0, done with
  // its router or pack role) prefetches FC1 ticket c's first page into L2
  // once the builder has published region 1 (CTA kStreamCtas takes the
  // builder's ticket 0); the builder completes the tables meanwhile.
  if (tid == 0 && stage1 && !builder && role <= kStreamCtas)
    prefetch_first_unit(k, role == kStreamCtas ? 0 : role, generation);
}

// The route kernel's group tables into this CTA's control region: thread x
// of n importing threads requests its words at once (one round trip), then
// stores them (a load-store loop pays one round trip per word).
__device__ __forceinline__ void import_tables(Args const &a, int x, int n) {
  constexpr int kWords = kTableWordsA + kTableWordsB, kPer = (kWords + kThreads - 2) / (kThreads - 1);
  static_assert(kPer * (kThreads - 1) >= kWords);
  uint32_t const *const tables = reinterpret_cast<uint32_t const *>(arena(a) + kTables);
  uint32_t v[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    v[j] = x + j * n < kWords ? tables[x + j * n] : 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    int const w = x + j * n;
    if (w < kTableWordsA)
      smem_at<uint32_t>(kGroupTotal)[w] = v[j];
    else if (w < kWords)
      smem_at<uint32_t>(kGroupExpert)[w - kTableWordsA] = v[j];
  }
}
// FC1 kernel, producer thread after its pdl_wait: FC1 CTA `role`'s first
// ticket is `role`. With q = role / 6 below the count n of the route
// kernel's region-1 record (n <= groups; q < lead as role < routed), q < k1 =
// min(groups, lead), so the ticket is the single tile role % 6 of claim
// position q (decode_unit), which is region-1 group q (group_at is the
// identity), and the record names its expert: the first kRingSlots pages are
// requested here, before the table import ends.
// Returns the number of pages requested (0: no region-1 group for this CTA).
__device__ inline int request_region1_pages(KernelArgs const &k, int role, uint32_t generation) {
  int const q = role / kFc1Units;
  if (q >= kFirstWaveGroups)
    return 0;
  uint4 const record = record_load(arena(k.a) + kRegion1 + 16 * size_t(q / 4));
  if (record.w != generation || q >= int(record.y))
    return 0;
  int const expert = int((record.x >> (8 * (q % 4))) & 255u), tile = role - q * kFc1Units;
#pragma unroll 1
  for (int p = 0; p < kRingSlots; ++p) {
    request_fc1_lo(k, expert, tile, p, p);
    request_fc1_hi(k, expert, tile, p, p);
  }
  return kRingSlots;
}

// The FC1 (kFc2 false) or FC2 kernel.
template <bool kFc2>
__global__ __launch_bounds__(kThreads, 1) void units_kernel(const __grid_constant__ KernelArgs k) {
  uint8_t *const smem = dynamic_smem();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  // An FC2 CTA issues launch_dependents once its weight stream (or its shared
  // down jobs) has ended, so the combine kernel launches near the FC2
  // kernel's end. Every thread of the FC1 kernel lets the FC2 kernel launch
  // only after its own pdl_wait(): the FC2 kernel then starts only after the
  // route kernel has completed, so it may read the route kernel's group
  // tables before its own pdl_wait().
  // FC2 kernel: the routed CTA count is taken from the call's shared down
  // jobs (fc2_routed_ctas), so larger calls run more shared down CTAs. FC1
  // kernel: every CTA but the kShared shared up/gate CTAs streams, up to
  // 32 * kFc1Units of them (at most 32 claim positions per wave,
  // build_last_wave_order); any CTA beyond is idle.
  int const routed_ctas = kFc2 ? fc2_routed_ctas(a.tokens, int(gridDim.x))
                               : min(int(gridDim.x) - kShared, 32 * kFc1Units);
  // FC1: the last kShared CTAs run shared up/gate (token part x channel
  // block); FC2: every CTA past the routed ones runs shared down jobs (no
  // shared CTA runs more than ceil(jobs / CTAs) of them).
  int const shared_base = kFc2 ? routed_ctas : int(gridDim.x) - kShared;
  int const shared_ctas = int(gridDim.x) - shared_base;
  // The CTA's work role. FC2 kernel: the shared down CTAs are the grid's first
  // CTAs (blockIdx order is residency order: they take the SMs the FC1 kernel
  // leaves first, request their first job's weights and start their jobs as
  // soon as the FC1 kernel has completed), the routed CTAs the others. FC1
  // kernel: the block index.
  int const work = !kFc2 ? role : role < shared_ctas ? routed_ctas + role : role - shared_ctas;
  bool const routed = work < routed_ctas, produces = tid >= kConsumers;
  bool const shared = work >= shared_base, idle = !routed && !shared;
  int const ptid = tid - kConsumers;
  if (tid == 0) {
    // The CTA's call count is requested first; its round trip overlaps the
    // barrier initialization (advance_generation, split).
    uint32_t *const count =
        reinterpret_cast<uint32_t *>(arena(a) + kCallGenerations(kFc2 ? 2 : 1)) + role;
    uint32_t entry_count;
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(entry_count) : "l"(count) : "memory");
    if (routed) {
      for (int s = 0; s < kRingSlots; ++s) {
        init_bar(bar(kBarEmpty + s * 8), 1);
        init_bar(bar(kBarLoaded + s * 8), 1);
        init_bar(bar(kBarRaw + s * 8), 1);
        init_bar(bar(kBarScaled + s * 8), kFormatters);
        if (!kFc2) {
          init_bar(bar(kBarPanel + s * 8), 1);
          init_bar(bar(kBarEmptyLo + s * 8), 1);
        }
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
    uint32_t const generation = entry_count + 1u;
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(count), "r"(generation) : "memory");
    *smem_at<uint32_t>(kGeneration) = generation;
  }
  if (!idle && tid >= kConsumers + 64 && tid < kConsumers + 96) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                     smem_address(smem + kTmemSlot))
                 : "memory");
    shared_tc::tmem_relinquish();
  }
  if (routed && tid == kConsumers + 96) {
    if (kFc2) {
      prefetch_map(&k.maps.map[RoutedFc2Full]);
    } else {
      prefetch_map(&k.maps.map[RoutedFc1Lo]);
      prefetch_map(&k.maps.map[RoutedFc1Hi]);
      prefetch_map(&k.maps.map[RoutedFc1Scale]);
    }
  }
  if (!kFc2 && routed && tid == kConsumers - 128) {
    prefetch_map(&k.maps.map[RoutedInput0]);
    prefetch_map(&k.maps.map[RoutedInput1]);
  }
  // FC2 kernel: the route kernel's group tables (two launches back) are
  // imported here, their round trip overlapping thread 0's generation round
  // trip and the barrier initialization (no table word shares a byte with a
  // barrier or flag set above).
  if (kFc2 && routed)
    import_tables(a, tid, kThreads);
  fence_before();
  __syncthreads();
  fence_after();
  uint32_t const tmem = *smem_at<uint32_t>(kTmemSlot);
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // FC1 kernel: the number of the producer's first-unit ring pages already
  // requested (request_region1_pages).
  int fc1_early = 0;
  if (routed) {
    // FC1 kernel: the route kernel's group tables and every packed input are
    // complete after pdl_wait(). FC2 kernel: the tables (route kernel, two
    // launches back) are complete before it (every FC1 thread triggers only
    // after its own wait); its FC1 tiles only after it: the producer waits
    // once it has requested its first unit's pages (it stages every unit's B
    // operand), as do the stager warps (routed input retirement) and the
    // pushers; the issuer, the formatters and the epilogue read no output of
    // the FC1 kernel.
    if (!kFc2) {
      pdl_wait();
      pdl_trigger();
      // FC1 kernel: the producer's first unit (ticket `role`, a single tile
      // of region-1 group role / 6 when that group exists) is named by the
      // route kernel's region-1 record: its first ring pages are requested
      // as soon as the record is in, while the other threads import the
      // tables (the producer imports none).
      if (tid == kConsumers)
        fc1_early = request_region1_pages(k, work, generation);
      else
        import_tables(a, tid < kConsumers ? tid : tid - 1, kThreads - 1);
      if (tid == 0)
        arrive_bar(bar(kBarInputs));
      __syncthreads();
    }
    if (produces) {
      if (ptid < 32) {
        if (ptid == 0) {
          routed_produce<kFc2>(k, work, routed_ctas, generation, fc1_early);
          // FC2 kernel: this CTA's stream has requested its last page; the
          // combine kernel may launch (its CTAs read only call-invariant
          // inputs before their wait), so its first CTAs are resident and
          // through their entry when the FC2 kernel completes.
          if (kFc2)
            pdl_trigger();
        }
        __syncwarp();
      } else if (ptid < 64) {
        // No pdl_wait (FC2 kernel): the issuer reads only shared and tensor
        // memory, its FC2 B operands loaded by bulk copies the producer issues
        // after its own pdl_wait and orders before the issuer through their
        // barriers, so it reaches its first unit while the FC1 kernel drains.
        if (elect_one())
          routed_issue(tmem, kFc2);
        __syncwarp();
      } else {
        routed_format(tmem, (ptid - 64) / 32, kFc2);
      }
    } else if (tid < 128) {
      // The epilogue (FC2 kernel: no pdl_wait) first builds the claim order of
      // the last FC2 pass (FC1 kernel: of the last claim wave) from the tables.
      routed_epilogue<kFc2>(a, tmem, generation, routed_ctas);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    } else if (!kFc2) {
      routed_stage(k, tmem, generation);
    } else {
      // FC2 kernel: the FC1 kernel's routed input rows are dead.
      pdl_wait();
      retire_routed_inputs(a, work, routed_ctas, generation);
    }
    // FC2 kernel: the combine pushes of this rank's partials (op_combine.cuh),
    // every pusher group once its warps' FC2 roles have ended: the idle FC1 B
    // stager warps (groups 1 and 3) once they have retired the routed input
    // rows, the producer warps (groups 0 and 2) once the TMA producer, MMA
    // issuer and formatters are done, the epilogue warps (groups 4 and 5) once
    // the CTA has drained.
  } else if (shared) {
    int const sh = work - shared_base;
    if (kFc2) {
      if (produces) {
        shared_down_produce(k, sh, shared_ctas, ptid, tmem, generation);
        pdl_trigger();
      } else {
        shared_down_consume(a, sh, shared_ctas, tmem, generation);
      }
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
  } else {
    // An idle CTA of the FC1 kernel triggers only after its wait, too.
    pdl_wait();
    pdl_trigger();
  }
  // FC2 kernel (every CTA routed or shared), one call site: the pushes of this
  // rank's partials. A routed CTA's six pusher groups once their warps' roles
  // above have ended (the idle FC1 B stager warps, groups 1 and 3, once they
  // have retired the routed input rows; the producer warps, groups 0 and 2,
  // once the TMA producer, MMA issuer and formatters are done; the epilogue
  // warps, groups 4 and 5, once the CTA has drained); a shared CTA's six groups
  // (threads 64g .. 64g + 63) after its shared down jobs.
  if (kFc2)
    op_push_global(a, tid & 63,
                   !routed      ? tid / 64
                   : produces   ? (ptid < 64 ? 2 : 0)
                   : tid >= 128 ? (tid >= kConsumers - 64 ? 1 : 3)
                                : (tid < 64 ? 4 : 5),
                   generation, routed);
  fence_before();
  __syncthreads();
  fence_after();
  if (!idle && tid >= kConsumers + 64 && tid < kConsumers + 96)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem) : "memory");
}

__global__
__launch_bounds__(kCombineThreads,
                  kCombineCtasPerSm) void combine_kernel(const __grid_constant__ KernelArgs k) {
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  pdl_trigger();
  if (tid == 0)
    *smem_at<uint32_t>(kGeneration) = advance_generation(a, 3, role);
  // No residual prefetch: each receive unit requests its first position's
  // residual words before its wait (op_receive_all), and an L2 prefetch of
  // the group's rows would land under the FC2 kernel's last units.
  __syncthreads();
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // Every partial of this rank is pushed by the FC2 kernel: the CTA's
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
    // reads three whole 128-byte lines per row (384 bytes of a 3 KiB row):
    // 256-byte promotion fetches each row from HBM in 256-byte blocks, an even
    // page's block reaching into the next page's first line and an odd page's
    // first block holding the previous page's last line (both read within a
    // page of each other), fewer and larger HBM accesses for the same bytes.
    // Coordinates {0, 0, kpanel, half, row/8} with half = 2*expert + gate|up:
    // the page's eight-row atoms land atom-major, gate then up (row 16 a + 8 h
    // + j = channel 8 a + j of half h), so the accumulator lane quadrant of
    // epilogue warp w holds both the gate and the up rows of channels
    // 16w..16w+15. The same bytes as a half-major box.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(2 * E), uint64_t(I / 8)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(I) * (H / 2), uint64_t(8) * (H / 2)};
    uint32_t box[5] = {128u, 8u, 3u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
    // The same page as two loads (the FC1 kernel's requests): K256 panels 0-1
    // of the page's rows (each row's first two lines together, eight-row
    // atoms 2 KiB apart), then panel 2 (atoms 1 KiB apart).
    uint32_t lo[5] = {128u, 8u, 2u, 2u, 8u}, hi[5] = {128u, 8u, 1u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Lo], 5, a.routed_fc1, dims, strides, lo,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
    check(encode(&maps->map[RoutedFc1Hi], 5, a.routed_fc1, dims, strides, hi,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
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
    // pairs (384 bytes: three whole 128-byte lines each) in sixteen groups of
    // eight pairs (dims {byte, pair, line, group}): the box requests each
    // group's contiguous 3 KiB block as 24 consecutive whole-line requests (a
    // pair's three lines at most eight requests apart, not 128 as a box of
    // every pair's line 0, then line 1, then line 2) and lands it as three
    // SW128 atoms, line l of the eight pairs at 1 KiB (3 g + l) (layout.hpp
    // kFc2LineAtom).
    uint64_t dims[4] = {128u, 8u, 3u, uint64_t(E) * H / 2 / 8};
    uint64_t strides[3] = {uint64_t(I), 128u, uint64_t(8) * I};
    uint32_t box[4] = {128u, 8u, 3u, 16u};
    check(encode(&maps->map[RoutedFc2Full], 4, a.routed_fc2, dims, strides, box,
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
  // One CTA per SM of the device (device metadata and the FC1 kernel's
  // occupancy, so every plan on the device launches the same grid and the
  // per-CTA call generations stay in lockstep). Never below the co-resident
  // minimum the workspace verified, never above the generation slots.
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
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, kFc2SmemBytes)) !=
          cudaSuccess ||
      (status = cudaFuncSetAttribute(combine_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kCombineSmemBytes)) != cudaSuccess ||
      // The combine CTAs share the SMs with the FC2 CTAs (one each) and take
      // the SMs they leave: the same (maximum shared memory) carveout, so no
      // SM reconfigures between the kernels.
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
// passed its wait); the route kernel, a cooperative launch, starts after all
// earlier work.
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaError_t status;
  if ((status = launch_kernel(route_kernel, arguments, stream, kSmemBytes, true, false)) !=
          cudaSuccess ||
      (status = launch_kernel(units_kernel<false>, arguments, stream, kSmemBytes, false, true)) !=
          cudaSuccess ||
      (status = launch_kernel(units_kernel<true>, arguments, stream, kFc2SmemBytes, false, true)) !=
          cudaSuccess)
    return status;
  // Its per-CTA generation words (kCallGenerations(3)) hold at most kMaxGrid CTAs.
  int const scale = std::max(1, std::min(kCombineCtasPerSm, kMaxGrid / arguments.maps.grid));
  return launch_kernel(combine_kernel, arguments, stream, kCombineSmemBytes, false, true, scale,
                       kCombineThreads);
}
} // namespace moe_b33_63::kernels
