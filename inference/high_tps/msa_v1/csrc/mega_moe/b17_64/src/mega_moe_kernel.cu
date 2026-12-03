#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/mega_moe_kernel.hpp"

namespace mega_moe_b17_64::kernels {
// One persistent cooperative launch for kMinTokens..kMaxTokens call tokens of
// two data-parallel groups of at most kMaxGroupTokens tokens each
// (params.hpp).
//   Routed CTAs 0..R-1 (R = routed_ctas below; the grid is one CTA per SM),
//   in three stages:
//     1. router jobs on the first-launched CTAs 0..95 (the stage-1 critical
//        path), route selection of this group's token i on the producers of
//        router CTA select_index (layout.hpp); CTAs 96..127 pack this
//        group's tokens into this rank's and the peer rank's arenas
//        (layout.hpp: the peer group's tokens arrive packed);
//        every routed CTA then builds the same expert groups (own-first
//        numbering, identical within the rank);
//     2. the expert-grouped FC1 and FC2 units this CTA claims (dynamic
//        tickets: all FC1 units, then all FC2 units; decode_unit);
//     3. the combine segments (token, FC2 unit): every rank pushes its
//        partial to the token's group (in owner mode to the segment's owner;
//        pusher groups, op_push_global), the group's ranks reduce it
//        (128-thread shares, op_receive_all).
//   Shared CTAs (the last kShared): shared up/gate (one token part and one
//   64-channel block per CTA, in waves of at most kWaveTokens tokens) and
//   down (jobs of one FC2 unit and 64 call tokens).
// Stage 2 warp roles: consumer warps 0-3 epilogue (drains), 4-7 FC1 B
// stager; producer warp 0 lane 0 TMA, one elected lane of producer warp 1
// MMA, producer warps 2-3 scale formatters.
__global__ __launch_bounds__(kThreads, 1) void moe_kernel(const __grid_constant__ KernelArgs k) {
  uint8_t *const smem = dynamic_smem();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  // The last kShared CTAs own the shared expert. CTAs 0..kMinRouted-1 hold
  // the stage-1 roles; the first kStreamCtas of them (all of them:
  // kStreamCtas == kMinRouted, layout.hpp) stream every call's routed units.
  // The device's further CTAs (no stage-1 role) idle until they receive.
  int const shared_base = int(gridDim.x) - kShared;
  int const routed_ctas = kStreamCtas;
  bool const stage1 = role < kMinRouted;
  bool const routed = role < routed_ctas, produces = tid >= kConsumers;
  bool const idle = role >= kMinRouted && role < shared_base;
  int const ptid = tid - kConsumers;
  bool const router_job = routed && role >= kRouterBase && role < kRouterBase + kRouterJobs;
  float route_bias = 0.f;
  if (routed && produces)
    route_bias = a.router_bias[ptid];
  // Router producers load their first kRouterPreload token chunks before the
  // entry barrier: the loads depend on nothing and land while the CTA
  // initializes.
  RouterWords router_x[kRouterPreload];
  if (router_job && produces)
    router_preload(a, role - kRouterBase, ptid, router_x);
  bool const pack_cta = stage1 && role >= kPackBase && role < kPackBase + kPackCtas;
  // The router weights depend on nothing: thread 0 initializes and arms their
  // barrier first, then consumer warps 0-3 request their 16 rows, four each
  // (lanes 0-3: four election loops of four in parallel), while thread 0
  // goes on to initialize the CTA's other barriers. Warps 0-3 meet once at
  // the epilogue barrier (they meet there again only from the group tables
  // on, op_router.cuh build_tables, all four every time).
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
  // This CTA's call count is the call generation, shared by all CTAs of this
  // launch; its round trip overlaps the barrier initialization.
  uint32_t *const count = reinterpret_cast<uint32_t *>(arena(a) + kGenerations) + role;
  uint32_t entry_count = 0;
  if (tid == 0)
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(entry_count) : "l"(count) : "memory");
  if (tid == 0) {
    if (stage1) {
      for (int s = 0; s < kRingSlots; ++s) {
        init_bar(bar(kBarEmpty + s * 8), 1);
        init_bar(bar(kBarPanel + s * 8), 1);
        init_bar(bar(kBarEmptyLo + s * 8), 1);
        init_bar(bar(kBarLoaded + s * 8), 1);
        init_bar(bar(kBarRaw + s * 8), 1);
        init_bar(bar(kBarScaled + s * 8), kFormatters);
      }
      for (int b = 0; b < 2; ++b) {
        init_bar(bar(kBarAccFull + b * 8), 1);
        init_bar(bar(kBarAccFree + b * 8), 4);
      }
      // Router token buffers (four producer warps), or a pack CTA's input
      // row buffers (one bulk copy each).
      for (int b = 0; b < kRouterBuffers; ++b)
        init_bar(bar(kBarXFull + b * 8), router_job ? 4 : 1);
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
      // GROUPS: epilogue thread 0 once every route slot is stored, and the
      // FC1 B stager once its reads of the token masks are done.
      init_bar(bar(kBarGroups), 2);
      init_bar(bar(kBarAdopted), 1);
      init_bar(bar(kBarGroupsOwn), 1);
      init_bar(bar(kBarInputs), 1);
      init_bar(bar(kBarRouterRetired), 1);
      init_bar(bar(kBarPacked), 1);
      init_bar(bar(kBarLastPassOrder), 1);
      init_bar(bar(kBarStageWarm), 2 * (1 + 4));
    } else if (!idle) {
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
    *smem_at<int>(kRouterPassesDone) = 0;
    *smem_at<int>(kTail) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    // A pack CTA's row copies, while the call count's round trip is in
    // flight (they need only the row barriers initialized above).
    if (pack_cta)
      pack_request_rows(a, role - kPackBase, kPackCtas, kPackCtaRounds);
    uint32_t const generation = entry_count + 1u;
    asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(count), "r"(generation) : "memory");
    *smem_at<uint32_t>(kGeneration) = generation;
  }
  if (tid >= kConsumers + 64 && tid < kConsumers + 96) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" ::"r"(
                     smem_address(smem + kTmemSlot))
                 : "memory");
    shared_tc::tmem_relinquish();
  }
  if (routed && tid == kConsumers + 96) {
    prefetch_map(&k.maps.map[RoutedFc1Lo]);
    prefetch_map(&k.maps.map[RoutedFc1Hi]);
    prefetch_map(&k.maps.map[RoutedFc1Scale]);
    prefetch_map(&k.maps.map[RoutedFc2Full]);
  }
  if (routed && tid == kConsumers - 128) {
    prefetch_map(&k.maps.map[RoutedInput0]);
    prefetch_map(&k.maps.map[RoutedInput1]);
  }
  fence_before();
  __syncthreads();
  fence_after();
  uint32_t const tmem = *smem_at<uint32_t>(kTmemSlot);
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // The next call claims its stage-2 tickets from the other parity's
  // counter, last used by the previous call (which has exited).
  if (role == 0 && tid == 0) {
    *work_counter(a, (generation & 1u) ^ 1u) = 0u;
    *push_counter(a, (generation & 1u) ^ 1u) = 0u;
    *staged_counter(a, (generation & 1u) ^ 1u) = 0u;
    *receive_counter(a, (generation & 1u) ^ 1u) = 0u;
    *reinterpret_cast<uint32_t *>(arena(a) + kPackCounter + 16 * ((generation & 1u) ^ 1u)) = 0u;
  }

  // The input pack of this group's tokens (layout.hpp): the routed pack CTAs
  // 96..127, every item from the call's start, on all their threads (their
  // producer warps then adopt the route records). One call site.
  if (pack_cta) {
    // Consumer warp 5 (idle until stage 2) issues its share of the head-time
    // L2 prefetch (op_routed.cuh prefetch_pack_tiles) before the first pack
    // round, behind the row copies, once the router weights have landed
    // (paced by the CTA's first row, which lands after them).
    op_input_pack(a, role - kPackBase, kPackCtas, kPackCtaRounds, tid, generation, [&](int t) {
      if (t >= 160 && t < 192)
        prefetch_pack_tiles(k, role - kPackBase, t - 160, generation,
                            role - kPackBase <
                                group_end(a, own_group(a)) - group_begin(a, own_group(a)));
    });
  }
  if (routed) {
    // ---- Stage 1: router, input pack, route selection, groups ----
    if (router_job) {
      if (produces) {
        router_produce(a, role - kRouterBase, ptid, router_x);
        // The FC1 B stager's warm-up pass (op_routed_epilogue.cuh
        // routed_stage) on the router CTAs that select no route: their
        // producer warps idle until the router retires.
        if (role < kSelectBase)
          routed_stage(k, tmem, generation, true);
      } else {
        router_consume(a, role - kRouterBase, tid, generation);
      }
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
          // this CTA's own job has (the other jobs run the same passes at the
          // same pace), not after all of its passes. Every selecting CTA is a
          // router CTA, whose producers have stored all of its token buffers
          // by now (the consumers never wait on them again).
          while (*reinterpret_cast<int volatile *>(smem_at<int>(kRouterPassesDone)) <= x)
            __nanosleep(64);
          select_routes(a, selected, ptid, route_bias, generation);
        }
      }
      // On a router CTA, the route adoption polls only once this CTA's own
      // router passes have retired: its loads would otherwise compete with
      // the router's shared-memory operand stream, and not every record it
      // waits for can be complete before.
      if (router_job)
        wait_bar(bar(kBarRouterRetired), 0);
      build_groups(a, ptid, generation);
    }
  }

  if (routed) {
    // The first unit of this CTA (ticket `role`) is an FC1 unit of one of the
    // n_cold region-1 groups (cold own experts) whenever role < 6 n_cold: its
    // expert is known once this group's routes are in (kBarGroupsOwn), so
    // consumer warp 7, idle until stage 2, requests its first pages while the
    // other group's routes still cross. The producers building the groups
    // never issue them (a bulk copy issue may stall on the CTA's copy engine).
    if (tid == 224) {
      wait_bar(bar(kBarGroupsOwn), 0);
      if (role < kFc1Units * own_groups()) {
        if (router_job)
          wait_bar(bar(kBarRouterRetired), 0);
        request_early_pages(k, role);
      }
    }
    // Consumer warp 6 confirms every call token's packed input while the
    // routes are still being determined and relays it to the epilogue
    // (kBarInputs): no FC1 B operand staging polls the input flags. Every
    // packer publishes its tokens after one release: pack CTA p's tokens
    // (items p + kPackCtas r of this group) after one GPU-scope release, the
    // peer group's after the peer's last packer's one system-scope release.
    // So lane p acquires the flag of pack CTA p's first item (it implies all
    // of that CTA's rows) and lane 0 also the peer group's flag: 33 lines
    // polled per round instead of every token's (relaxed loads, then one
    // fence).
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
      // The peer group's flag is written by the peer rank: a system-scope
      // acquire (it only invalidates this SM's L1).
      asm volatile("fence.acquire.sys;" ::: "memory");
      __syncwarp();
      if ((tid & 31) == 0)
        arrive_bar(bar(kBarInputs));
    }
    // The FC1 B stager warps enter their stage-2 loop at once: once every
    // route record is adopted (kBarAdopted) they stage the first chunks of an
    // early first unit from its expert's token mask (stage_first_unit; their
    // list warp's arrival completes kBarGroups with the epilogue's), then
    // follow the stager queue, whose later entries the producer thread pushes
    // only after kBarGroups (its release carries the group tables to them).
    // The producer warps go on to stage 2 at the route adoption (build_groups
    // ends there; routed_produce awaits the groups before it needs them). The
    // epilogue warps, idle until then, build the group tables (op_router.cuh
    // build_tables) and place the routes, one call site each; epilogue thread
    // 0 then publishes the groups (they build the last pass's claim order from
    // the tables next).
    if (tid < 128) {
      wait_bar(bar(kBarAdopted), 0);
      build_tables(a, tid);
      place_routes(a, tid);
      epilogue_sync();
      if (tid == 0)
        arrive_bar(bar(kBarGroups));
    }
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
      } else {
        routed_format(a, tmem, (ptid - 64) / 32, generation);
      }
    } else if (tid < 128) {
      routed_epilogue(a, tmem, generation, routed_ctas);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    } else {
      int const chunks = routed_stage(k, tmem, generation, false);
      retire_routed_inputs(a, routed_ctas, generation, chunks);
    }
    // Combine pushes, claimed from the call's push counter in FC2 pass order
    // (op_push_global), each as soon as its segment's records exist: every
    // pusher group once its warps' stage-2 roles are done (formatters,
    // stager, TMA producer, MMA issuer: they are the stream's consumers; the
    // pushes complete mostly at its end anyway).
    // The FC1 B stager warps (pusher groups 1 and 3) push as soon as the
    // CTA's FC1 units are staged (the earlier FC2 passes' segments then leave
    // under the stream); the producer warps (groups 0 and 2) once their
    // stage-2 roles have ended, the epilogue warps (groups 4 and 5) once the
    // CTA's stage 2 has drained: the last passes' segments leave on six
    // groups. The shared CTAs push too (below); the idle CTAs do not.
    op_push_global(a, tid & 63,
                   produces     ? (ptid < 64 ? 2 : 0)
                   : tid >= 128 ? (tid >= kConsumers - 64 ? 1 : 3)
                                : (tid < 64 ? 4 : 5),
                   generation);
    // ---- Stage 3: receive this group's segments, three 128-thread shares ----
    // (consumer warps 0-3, consumer warps 4-7, producer warps). A share
    // starts as soon as its own warps are free (once their pushes are all
    // claimed): its records are polled, so it needs no barrier with
    // this CTA's pushers (one of whose pushes it may be receiving).
    // The group's receives are claimed from the call's receive counter by
    // whichever share of any CTA is free (op_receive_all below).
  } else if (role >= shared_base) {
    int const sh = role - shared_base;
    if (produces) {
      shared_gu_produce(k, sh, ptid, tmem, generation);
      shared_down_produce(k, sh, ptid, tmem, generation);
    } else {
      // Consumer warp 7 (idle until the first wave's MMAs are issued) issues
      // this CTA's L2 prefetches (its share of the head-time FC1 weight-scale
      // prefetch, which the routed stream reads from its first pages on, then
      // its block's shared weights, whose expert starts later and is not on
      // the call's critical path), so no shared-expert producer warp waits for
      // the SM's copy engine before the expert's first barrier.
      if (tid >= kConsumers - 32) {
        prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted,
                             tid - (kConsumers - 32), generation);
        shared_prefetch(a, sh, tid - (kConsumers - 32), generation);
      }
      shared_gu_consume(a, sh, tmem, generation);
      // Consumer warp 7 demotes the block's dead up/gate weights (its third)
      // once the block's three token parts have published their up/gate.
      if (tid >= kConsumers - 32)
        shared_demote(a, sh, tid - (kConsumers - 32), generation);
      shared_down_consume(a, sh, tmem, generation);
      // The shared CTAs also push: once this CTA's share of the shared
      // expert is done, consumer warps 4-7 (pusher groups 3 and 1, at the
      // drained polling rate: no weight stream here) claim push indices with
      // the routed CTAs' pushers until every index is claimed, then receive
      // (share 1). Pushes wait on records only, never on a receive, and a
      // share receives only once its warps' pushes are all claimed, as on
      // the routed CTAs.
      if (tid >= 128) {
        if (tid == 128)
          *reinterpret_cast<int volatile *>(smem_at<int>(kTail)) = 1;
        op_push_global(a, tid & 63, tid >= kConsumers - 64 ? 1 : 3, generation);
      }
    }
    // Then the shared CTA receives this group's segments while the routed
    // CTAs still stream (the owner reductions and result forwards of the
    // earlier FC2 passes leave under the stream): consumer warps 0-3 and the
    // producer warps at once, warps 4-7 once their pushes are all claimed;
    // its receives may block (on pushes, which never wait on a receive). The
    // idle CTAs only receive, from the start of the call (warp 0 after its
    // share of the head-time FC1 weight-scale prefetch).
  } else if (idle && tid < 32) {
    prefetch_first_tiles(k, role - kMinRouted, int(gridDim.x) - kMinRouted, tid, generation);
  }
  // Stage 3, one call site for every CTA: the routed CTAs reach it only at
  // the end of their stream and then run the instructions the shared and
  // idle CTAs have been executing under it (warm in L2), not a private
  // inlined copy fetched cold. The group's receives are claimed from the
  // call's receive counter by whichever share of any CTA is free, in order
  // (owner_position).
  op_receive_all(a, tid / 128, generation);
  fence_before();
  __syncthreads();
  fence_after();
  if (tid >= kConsumers + 64 && tid < kConsumers + 96)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem) : "memory");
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
    // The same page as two loads (the stream's requests): K256 panels 0-1 of
    // the page's rows (each row's first two lines together, eight-row atoms 2
    // KiB apart), then panel 2 (atoms 1 KiB apart).
    uint32_t lo[5] = {128u, 8u, 2u, 2u, 8u}, hi[5] = {128u, 8u, 1u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Lo], 5, a.routed_fc1, dims, strides, lo,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
    check(encode(&maps->map[RoutedFc1Hi], 5, a.routed_fc1, dims, strides, hi,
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
    // 128-byte line of each of four token rows per gather (box {128 bytes, 1
    // row}), landing as rows of the stager's K-major SW128 atoms. Row index
    // kMaxTokens (a padded column, past the tensor) reads as zeros.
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
  // per-CTA call generations stay in lockstep): the grid - kGrid CTAs between
  // the stage-1 and the shared CTAs prefetch, then receive. Never below the
  // co-resident minimum the workspace verified, never above the generation
  // slots.
  int device = 0, sms = 0, per_sm = 0;
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess)
    error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (error == cudaSuccess)
    error =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, moe_kernel, kThreads, kSmemBytes);
  if (error != cudaSuccess)
    return error;
  maps->grid = std::max(kGrid, std::min(per_sm * sms, kMaxGrid));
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
} // namespace mega_moe_b17_64::kernels
