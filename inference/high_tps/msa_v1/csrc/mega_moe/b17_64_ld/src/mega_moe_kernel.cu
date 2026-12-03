#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/mega_moe_kernel.hpp"

namespace mega_moe_b17_64_ld::kernels {
// One persistent cooperative launch for kMinTokens..kMaxTokens call tokens of
// two data-parallel groups of at most kMaxGroupTokens tokens each
// (params.hpp).
//   Routed CTAs 0..R-1 (R = routed_ctas below; the grid is one CTA per SM),
//   in three stages:
//     1. router jobs on the first-launched CTAs 0..95 (the stage-1 critical
//        path), route selection of this group's token i on the producers of
//        router CTA select_index (layout.hpp); the pack CTAs 96..127 (the
//        last two of them beyond R) pack this group's tokens into this
//        rank's and the peer rank's arenas (layout.hpp: the peer group's
//        tokens arrive packed); every routed CTA then builds the same expert
//        groups (numbered per locality domain, identical within the rank:
//        op_router.cuh build_groups);
//     2. the expert-grouped FC1 and FC2 units this CTA claims (dynamic
//        tickets of its home locality domain's list: its FC1 units, then
//        its FC2 units; op_routed.cuh routed_produce, decode_dom);
//     3. the combine segments (token, FC2 unit), on every CTA: every rank
//        pushes its partial to the token's group (in owner mode to the
//        segment's owner rank; pusher groups, op_push_global), the group's
//        ranks reduce it (in owner mode the owner, which forwards the
//        result; 128-thread shares, op_receive_all).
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
  // the stage-1 roles; the first kStreamCtas of them stream every call's
  // routed units, the others only pack (layout.hpp). Those and the device's
  // further CTAs (no stage-1 role) are `idle`: they issue a share of the
  // head-time L2 prefetch, then receive.
  int const shared_base = int(gridDim.x) - kShared;
  int const routed_ctas = kStreamCtas;
  bool const stage1 = role < kMinRouted;
  bool const routed = role < routed_ctas, produces = tid >= kConsumers;
  bool const idle = role >= kStreamCtas && role < shared_base;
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
  // the epilogue barrier (they meet there again only from the group-table
  // construction on, all four every time).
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
  // The CTA's locality domain (scheduling only: its SM's entry of the SM
  // table), looked up while the call count's round trip is in flight.
  int domain = 0;
  if (tid == 0) {
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(entry_count) : "l"(count) : "memory");
    domain = cta_domain_lookup(a, role);
  }
  if (tid == 0) {
    if (stage1 || routed) {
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
      init_bar(bar(kBarOwnAdopted), 1);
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
    *smem_at<int>(kCtaDomain) = domain;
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
  // The next call's ticket counters: the other parity's, last used by the
  // previous call (which has exited), reset here.
  if (role == 0 && tid == 0) {
    *push_counter(a, (generation & 1u) ^ 1u) = 0u;
    *staged_counter(a, (generation & 1u) ^ 1u) = 0u;
    *receive_counter(a, (generation & 1u) ^ 1u) = 0u;
    *reinterpret_cast<uint32_t *>(arena(a) + kPackCounter + 16 * ((generation & 1u) ^ 1u)) = 0u;
#pragma unroll
    for (int c = 0; c < kLdCounters; ++c)
      *ld_counter(a, c, (generation & 1u) ^ 1u) = 0u;
  }
  // A streaming CTA's arrival index among the streaming CTAs of its SM's
  // domain, taken now by its TMA producer thread (the round trip runs under
  // stage 1); group construction turns it into the CTA's home domain and
  // first ticket.
  uint32_t entry_arrival = 0;
  if (routed && tid == kConsumers)
    asm volatile("atom.relaxed.gpu.global.add.u32 %0,[%1],1;"
                 : "=r"(entry_arrival)
                 : "l"(ld_counter(a, kLdArrival + *smem_at<int>(kCtaDomain), generation & 1u))
                 : "memory");

  // The input pack of this group's tokens (layout.hpp): the pack CTAs
  // kPackBase.. (96..127), every item from the call's start, on all their
  // threads (on a routed pack CTA its producer warps then adopt the route
  // records). One call site.
  if (pack_cta) {
    // Consumer warp 5 (idle until stage 2) issues its share of the head-time
    // L2 prefetch (op_routed.cuh prefetch_pack_tiles) before the first pack
    // round, behind the row copies, once its first row has landed (packing
    // none, once the router weights have).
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
      build_groups(a, ptid, generation, int(entry_arrival));
    }
  }

  if (routed) {
    // The first unit of this CTA (its first ticket t of its entry-home domain's
    // FC1 list) is FC1 tile t % 6 of one of the domain's prefix groups (the
    // domain's first region-1 groups, cold own experts) whenever
    // early_first_unit(): its expert is known once this group's routes are in
    // (kBarGroupsOwn), so epilogue warps 0 and 1 request its first pages, one
    // each, while the other group's routes still cross. The producers
    // building the groups never issue them, nor the FC1 B stager warps, whose
    // proxy fence before their first gathers would wait for a copy of their
    // own still in flight.
    auto early_page = [&](int p) {
      wait_bar(bar(kBarGroupsOwn), 0);
      if (early_first_unit()) {
        if (router_job)
          wait_bar(bar(kBarRouterRetired), 0);
        int const t = first_ticket();
        request_early_page(k, cold_expert(cta_home(), t / kFc1Units), t % kFc1Units, p);
      }
    };
    static_assert(kEarlyPages == 2);
    // Epilogue warps 0 and 1 (idle until this group's routes are adopted,
    // past a router CTA's router or a pack CTA's pack) request pages 0 and 1,
    // one each, right after they derive region 1 (own_tables, below): no FC1 B
    // stager thread holds a weight-page copy in flight, so the stager's proxy
    // fence before its first gathers (routed_stage) never waits for one to
    // land.
    // Consumer warp 6 confirms every call token's packed input while the routes
    // are still being determined and relays it to the FC1 B stager
    // (kBarInputs, awaited at the start of routed_stage): no FC1 B staging
    // polls the input flags. Every packer publishes its tokens after one
    // release: pack CTA p's tokens (items p + kPackCtas r of this group) after
    // one GPU-scope release, the peer group's after the peer's last packer's
    // one system-scope release. So lane p acquires the flag of pack CTA p's
    // first item (it implies all of that CTA's rows) and lane 0 also the peer
    // group's flag: at most kPackCtas + 1 lines polled per round instead of
    // every token's (relaxed loads, then one fence).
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
    // epilogue warps derive region 1 once this group's routes are adopted
    // (op_router.cuh own_tables, then the early pages), then, once every route
    // record is (kBarAdopted), build the group tables (build_tables) and place
    // the routes, one call site each; epilogue thread 0 then publishes the
    // groups (they build the last pass's claim order from the tables next).
    if (tid < 128) {
      own_tables(a, tid);
      if (tid == 0)
        early_page(0);
      if (tid == 32)
        early_page(1);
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
          routed_produce(k, role, router_job, generation);
        __syncwarp();
      } else if (ptid < 64) {
        if (elect_one())
          routed_issue(tmem);
        __syncwarp();
      } else {
        routed_format(a, tmem, (ptid - 64) / 32, generation);
      }
    } else if (tid < 128) {
      routed_epilogue(a, tmem, generation);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    } else {
      int const chunks = routed_stage(k, tmem, generation, false);
      retire_routed_inputs(a, routed_ctas, generation, chunks);
    }
    // Combine pushes: every pusher group claims push indices (the segments in
    // FC2 pass order) from the call's push counter once its warps' stage-2
    // roles are done, and pushes each segment as soon as its route records
    // exist (op_combine.cuh op_push_global).
    // The FC1 B stager warps (pusher groups 1 and 3) push as soon as the
    // CTA's FC1 units are staged (the earlier FC2 passes' segments then leave
    // under the stream); the producer warps (groups 0 and 2) once their
    // stage-2 roles have ended, the epilogue warps (groups 4 and 5) once the
    // CTA's stage 2 has drained: the last passes' segments leave on six
    // groups. The routed CTAs push, and the shared CTAs' consumer warps 4-7
    // once their share of the shared expert is done.
    op_push_global(a, tid & 63,
                   produces     ? (ptid < 64 ? 2 : 0)
                   : tid >= 128 ? (tid >= kConsumers - 64 ? 1 : 3)
                                : (tid < 64 ? 4 : 5),
                   generation);
    // ---- Stage 3: receive this group's segments, three 128-thread shares ----
    // (consumer warps 0-3, consumer warps 4-7, producer warps). A share
    // starts as soon as its own warps have left their push loops (every push
    // index of the call is claimed): its records are polled, so it needs no
    // barrier with this CTA's pushers (one of whose pushes it may be
    // receiving).
    // The group's receives are claimed from the call's receive counter by
    // whichever share of any CTA is free (op_receive_all below).
  } else if (role >= shared_base) {
    int const sh = role - shared_base;
    if (produces) {
      shared_gu_produce(k, sh, ptid, tmem, generation);
      shared_down_produce(k, sh, ptid, tmem, generation);
    } else {
      // Consumer warp 7 (idle until the first wave's MMAs are issued) issues
      // this CTA's L2 prefetches (its share of the head's hand-off lines,
      // op_routed.cuh warm_head_lines; then its block's shared weights, once
      // the router weights have landed or at once in calls of at most
      // kEntryReleaseTokens tokens: its expert starts as soon as its token
      // part is packed and its completion paces the combine; then its
      // share of the head-time FC1 weight-scale prefetch, which the routed
      // stream reads from its first pages on, and of the FC2 weight touches),
      // so no shared-expert producer warp waits for the SM's copy engine
      // before the expert's first barrier.
      if (tid >= kConsumers - 32) {
        int const lane = tid - (kConsumers - 32);
        prefetch_first_tiles(k, role - kStreamCtas, int(gridDim.x) - kStreamCtas, lane, generation,
                             [&]() { shared_prefetch(a, sh, lane, generation); });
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
    // idle CTAs only receive, from the start of the call (the pack-only CTAs
    // from the end of their pack; warp 0 after its share of the head-time L2
    // prefetch, op_routed.cuh prefetch_first_tiles).
  } else if (idle && tid < 32) {
    prefetch_first_tiles(k, role - kStreamCtas, int(gridDim.x) - kStreamCtas, tid, generation,
                         []() {});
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
// Calls of at most this many tokens deepen the head-time tile-0 L2 prefetch
// to three K pages (encode_maps: a per-plan box, no device code).
constexpr int kMidPrefetchTokens = 448;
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
    // as three SW128 K256 panels adjacent within each eight-row atom: a page
    // reads three whole 128-byte lines per row.
    // Coordinates {0, 0, kpanel, half, row/8} with half = 2*expert + gate|up:
    // the page's eight-row atoms land atom-major, gate then up (row 16 a + 8 h
    // + j = channel 8 a + j of half h), so the accumulator lane quadrant of
    // epilogue warp w holds both the gate and the up rows of channels
    // 16w..16w+15. The same bytes as a half-major box.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(2 * E), uint64_t(I / 8)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(I) * (H / 2), uint64_t(8) * (H / 2)};
    // Only the head-time tile-0 L2 prefetch (op_routed.cuh prefetch_pack_tiles,
    // pages 0 and 1 of every expert's tile 0) reads this map: in calls of at
    // most kMidPrefetchTokens tokens its box spans two pages from each
    // request's K page (pages 0-1 and 1-2: K pages 0-2 of tile 0), else one.
    // 256-byte promotion: the prefetch fills aligned 256-byte blocks of each
    // row, as the stream's own FC1 loads do (RoutedFc1Lo/Hi).
    uint32_t const panels = a.tokens <= kMidPrefetchTokens ? 6u : 3u;
    uint32_t box[5] = {128u, 8u, panels, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
    // The same page as two loads (the stream's requests): K256 panels 0-1 of
    // the page's rows (each row's first two lines together, eight-row atoms 2
    // KiB apart), then panel 2 (atoms 1 KiB apart).
    uint32_t lo[5] = {128u, 8u, 2u, 2u, 8u}, hi[5] = {128u, 8u, 1u, 2u, 8u};
    // 256-byte promotion: pages 2k and 2k + 1 read each row's 768 bytes as
    // three aligned 256-byte blocks (page 2k's panel-2 request fills page
    // 2k + 1's panel 0, page 2k + 1's panels 0-1 request its own panel 2)
    // instead of a 256-byte and a 128-byte piece per page.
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
    // pairs (384 bytes: three whole 128-byte lines each), in groups of eight
    // pairs (3 KiB, contiguous): dims {byte, pair % 8, line, pair / 8}, so a
    // group lands as three SW128 atoms (line l of its eight pairs at 1 KiB l)
    // and the page's groups 3 KiB apart (SBO 3 KiB, the FC1 pages' form).
    // Whole-line requests only, and the box walks the page's contiguous 48 KiB
    // once, 3 KiB at a time (every line of a pair eight requests after its
    // first), instead of three sweeps at the pair stride: DRAM serves each
    // stretch of the page in one visit. 256-byte promotion fills each line's
    // neighbour (a line of the same page, requested by the same load).
    uint64_t dims[4] = {128u, 8u, 3u, uint64_t(E) * H / 16};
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
    // Packed routed input rows of the parity's slab (the FC1 B values): per
    // gather one 128-byte line of each of four token rows (box {128 bytes,
    // 1 row}), landing as rows of the stager's K-major SW128 atoms. Row index
    // kMaxTokens (a padded column) lies past the tensor and reads as zeros.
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
  // One CTA per SM of the device (device metadata and the kernel's occupancy,
  // so every plan on the device launches the same grid and the per-CTA call
  // generations stay in lockstep): the CTAs kMinRouted .. grid - kShared - 1
  // (no stage-1 role, present when the grid exceeds kGrid) prefetch, then
  // receive. Never below the co-resident minimum the workspace verified,
  // never above the generation slots.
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
} // namespace mega_moe_b17_64_ld::kernels
