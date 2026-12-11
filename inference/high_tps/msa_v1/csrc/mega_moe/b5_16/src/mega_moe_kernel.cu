#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/mega_moe_kernel.hpp"

namespace mega_moe_b5_16::kernels {
// One persistent cooperative launch for 16..256 call tokens of two
// data-parallel groups of at most 128 tokens each (served calls: 5 to 16
// requests, 40 to 128 call tokens).
//   Routed CTAs 0..R-1 (R = grid - 12, the grid one CTA per SM), in three
//   stages:
//     1. router jobs on the first-launched CTAs 0..95 (the stage-1 critical
//        path), route selection of this group's token i on the producers of
//        router CTA select_index (layout.hpp); the producers of CTAs 96..127
//        push this group's hidden rows to the peer rank of the other group
//        and their consumers pack call token `role - 96` (and 140 + role - 96);
//        the consumers of router CTA j pack call token 44 + j (and 172 + j)
//        after its passes; every routed CTA then
//        builds the same
//        expert groups (numbered in claim order: this group's cold-expert
//        prefix, then an order common to all ranks; identical within the rank);
//     2. the expert-grouped FC1 and FC2 units this CTA claims (dynamic
//        tickets: all FC1 units, then all FC2 units, group-major);
//     3. the combine segments (token, FC2 unit) role, role + R, ...: every
//        rank pushes its partial to the token's group (producer warps 2-3,
//        each in the order its segments' routes complete, during stage 2),
//        the group's ranks reduce it (three 128-thread shares after stage 2).
//   Shared CTAs R..R+11: the input pack of call token 32+sh on the
//   consumers, then shared up/gate (one token half per CTA) and down (all
//   tokens), in waves of at most 64 tokens.
// Stage 2 warp roles: consumer warps 0-3 epilogue, 4-5 scale formatters (warp 6
// relays the packed inputs before stage 2); producer warp 0 lane 0 TMA, one
// elected lane of producer warp 1 MMA.
__global__ __launch_bounds__(kThreads, 1) void moe_kernel(const __grid_constant__ KernelArgs k) {
  uint8_t *const smem = dynamic_smem();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  // The last kShared CTAs own the shared expert. Of the others, the first
  // kMinRouted stream every call's routed units; the device's further CTAs
  // (no stage-1 role but their input pack) join them in calls of at most
  // kWideGridTokens tokens, and idle after their pack in larger calls.
  int const shared_base = int(gridDim.x) - kShared;
  int const routed_ctas = k.a.tokens > kWideGridTokens ? kMinRouted : shared_base;
  bool const routed = role < routed_ctas, produces = tid >= kConsumers;
  bool const idle = role >= routed_ctas && role < shared_base;
  int const ptid = tid - kConsumers;
  bool const router_job = routed && role >= kRouterBase && role < kRouterBase + kRouterJobs;
  float route_bias = 0.f;
  if (routed && produces)
    route_bias = a.router_bias[ptid];
  // Router producers load their first two token chunks before the entry
  // barrier: the loads depend on nothing and land while the CTA initializes.
  RouterWords router_x[kRouterPreload];
  if (router_job && produces)
    router_preload(a, role - kRouterBase, ptid, router_x);
  // This group's hidden rows, the source of the entry gather and of this
  // group's input packs, are prefetched into L2 at entry by the first-launched
  // router CTAs (two rows each, from one idle consumer thread): the gather
  // pushers and the packers enter later and find them there, so the peer
  // group's rows (which gate the packed inputs of the larger calls) cross
  // sooner.
  if (router_job && tid == 32) {
    constexpr uint32_t kRowsBytes = 2 * H * 2;
    int const own = own_group(a);
    uint32_t const bytes = uint32_t(group_end(a, own) - group_begin(a, own)) * (H * 2);
    uint32_t const offset = uint32_t(role - kRouterBase) * kRowsBytes;
    if (offset < bytes)
      asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0],%1,%2;" ::"l"(
                       reinterpret_cast<uint8_t const *>(a.post_attention_norm) + offset),
                   "r"(min(kRowsBytes, bytes - offset)), "l"(last_use_policy())
                   : "memory");
  }
  // The route record lines of both call parities (one 128-byte line per call
  // token, each parity reused every other call, so often cold by then) are
  // prefetched into L2 at entry, before any weight burst: the first polls of
  // the records (the remote ones after the claim prefix is published, while
  // its early pages stream) then hit L2 instead of queueing behind DRAM.
  if (role == kRouterBase && tid == 64) {
#pragma unroll
    for (int parity = 0; parity < 2; ++parity)
      asm volatile("cp.async.bulk.prefetch.L2.global [%0],%1;" ::"l"(
                       arena(a) + kRouteLines + size_t(parity) * kRouteLineParity),
                   "r"(uint32_t(a.tokens) * uint32_t(kLine))
                   : "memory");
  }
  // So do the entry-gather words of the producers of CTAs 96..127.
  PushWords push_words;
  bool const pack_cta = routed && role >= kPackBase && role < kPackBase + kPackCtas;
  if (pack_cta && produces)
    push_load(a, role - kPackBase, ptid, push_words);
  // This CTA's call count is the call generation, shared by all CTAs of this
  // launch: thread 0 requests it first, so its round trip overlaps the router
  // weight requests and the barrier initialization.
  uint32_t *const count = reinterpret_cast<uint32_t *>(arena(a) + kGenerations) + role;
  uint32_t entry_count = 0;
  if (tid == 0)
    asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];" : "=r"(entry_count) : "l"(count) : "memory");
  // The router weight pages depend on nothing: thread 0 initializes and arms
  // their two barriers, requests both pages, then initializes the CTA's other
  // barriers.
  if (tid == 0 && router_job) {
    init_bar(bar(kBarRouterPage), 1);
    init_bar(bar(kBarRouterPage + 8), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    router_weights_arm();
    router_weights(k, role - kRouterBase);
  }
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
      for (int b = 0; b < kRouterBuffers; ++b)
        init_bar(bar(kBarXFull + b * 8), 4);
      for (int q = 0; q < kQueueDepth; ++q) {
        init_bar(bar(kBarUnitFull + q * 8), 1);
        init_bar(bar(kBarUnitEmpty + q * 8), kQueueReaders);
      }
      for (int b = 0; b < kFc1Buffers; ++b) {
        init_bar(bar(kBarB + b * 8), 1);
        init_bar(bar(kBarBFree + b * 8), 1);
      }
      for (int b = 0; b < 2; ++b) {
        init_bar(bar(kBarFc2B + b * 8), 1);
        init_bar(bar(kBarFc2Copy + b * 8), 1);
        init_bar(bar(kBarFc2Free + b * 8), 1);
      }
      init_bar(bar(kBarGroups), 1);
      init_bar(bar(kBarGroupsOwn), 1);
      init_bar(bar(kBarInputs), 1);
      init_bar(bar(kBarMasks), 1);
      init_bar(bar(kBarTables), 1);
      init_bar(bar(kBarRouterRetired), 1);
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
    *smem_at<int>(kTail) = 0;
    *smem_at<int>(kPushNext) = 0;
    *smem_at<int>(kRecvNext) = 0;
    *smem_at<int>(kDownsReady) = 0;
    *smem_at<int>(kPushNextLarge) = 0;
    *smem_at<int>(kThirdPage) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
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
  if (role == 0 && tid == 0) {
    *work_counter(a, (generation & 1u) ^ 1u) = 0u;
    *packed_count(a, (generation & 1u) ^ 1u) = 0u;
  }

  if (routed) {
    // ---- Stage 1: router, input pack, route selection, groups ----
    if (router_job) {
      if (produces)
        router_produce(a, role - kRouterBase, ptid, router_x);
      else
        router_consume(a, role - kRouterBase, tid, generation);
    }
    if (produces) {
      if (pack_cta)
        push_hidden(a, role - kPackBase, ptid, generation, push_words);
      int const own = own_group(a);
      // On a router CTA, the route selection and the route adoption poll only
      // once this CTA's own router passes have retired: their loads would
      // otherwise compete with the router's shared-memory operand stream, and
      // none of the records they wait for can be complete before (each
      // token's route depends on every router job's logits).
      if (router_job)
        wait_bar(bar(kBarRouterRetired), 0);
      int const selected = select_index(role, a.rank & (GROUP_RANKS - 1));
      if (selected >= 0 && selected < group_end(a, own) - group_begin(a, own) &&
          routes_token(a, selected))
        select_routes(a, selected, ptid, route_bias, generation);
      build_groups(a, ptid, routed_ctas, generation);
    }
  }
  // The input pack (latency bound: load, quantize, publish). A call of at
  // most kWideGridTokens tokens is packed mostly by the CTAs without stage-1
  // work on the route chain, as their first work: the pack CTAs 96..127, the
  // device's further CTAs and the shared CTAs (their entry order), call
  // tokens round-robin over them, this group's tokens first (their rows are
  // local; the other group's wait for the entry gather), at most two each (a
  // pack is a load, quantize, publish chain: a third in a row would end
  // after the router passes). The rest (the other group's last tokens, which
  // the gather delivers last) go one each to the router CTAs once their
  // passes have retired.
  // Larger calls: one call token per CTA and round, tokens 0..31 on the pack
  // CTAs and 32..43 on the shared CTAs, both before any other work of theirs,
  // then the further CTAs', then 44 + j (+ the further CTAs) on router CTA j
  // once its router passes have retired; a second round on the pack and
  // router CTAs (layout.hpp). One call site: every pack runs the same
  // (single) copy of the code.
  if (!produces && (routed || role >= routed_ctas)) {
    int const extra_ctas = shared_base - kMinRouted;
    bool const extra = role >= kMinRouted && role < shared_base;
    bool const small = tokens <= kWideGridTokens;
    int const step = kPackCtas + extra_ctas + kShared, first = group_begin(a, own_group(a));
    // Small calls: pack slot s of this CTA, its tokens j = s and s + step (a
    // router CTA: j = s only) in the rank's token order (this group's tokens,
    // then the other group's): every j < 2 step + kRouterJobs >= kWideGridTokens
    // has exactly one packer.
    int const s = pack_cta              ? role - kPackBase
                  : extra               ? kPackCtas + role - kMinRouted
                  : role >= shared_base ? kPackCtas + extra_ctas + role - shared_base
                  : router_job          ? 2 * step + role - kRouterBase
                                        : tokens;
    int const rounds = router_job ? 1 : 2;
    int const t0 = role >= shared_base ? kPackCtas + role - shared_base
                   : extra             ? kPackLate + role - kMinRouted
                   : pack_cta          ? role - kPackBase
                   : router_job        ? kPackLate + extra_ctas + role - kRouterBase
                                       : kMaxTokens;
    int const t1 = pack_cta     ? kPackRound + extra_ctas + role - kPackBase
                   : router_job ? kPackRound + extra_ctas + kPackCtas + role - kRouterBase
                                : kMaxTokens;
#pragma unroll 1
    for (int r = 0; small ? r < rounds && s + r * step < tokens : r < 2; ++r) {
      int const j = s + r * step;
      int const t = !small               ? (r == 0 ? t0 : t1)
                    : first + j < tokens ? first + j
                                         : first + j - tokens;
      if (t < tokens)
        op_input_pack(a, t, tid, generation);
    }
  }
  if (routed) {
    // The first unit of this CTA (ticket `role`) is an FC1 unit of one of the
    // claim-prefix groups (cold own experts) whenever role < 6 n_cold (then
    // role / 6 < claim_prefix_of(n_cold, R)): its expert is known once this
    // group's routes are in (kBarGroupsOwn), and its first pages are
    // requested there (build_groups above; on a router CTA its passes have
    // retired before its route selection).
    // Consumer warp 6 confirms every call token's packed input while the
    // routes are still being determined and relays it to the epilogue
    // (kBarInputs): one thread polls the call's packed-input counter (one
    // round trip once the last pack is published, wherever this CTA's own
    // packs left it), and no FC1 B operand staging polls.
    if (tid >= 192 && tid < 224) {
      if (tid == 192)
        wait_packed(a, generation);
      __syncwarp();
      if (tid == 192)
        arrive_bar(bar(kBarInputs));
    }
    // The first pages of a claim-prefix first unit are requested once this
    // group's routes are in (kBarGroupsOwn: the prefix is in shared memory,
    // the CTA's copy engine idle), while the other group's routes still
    // cross, by consumer warp 7 (idle until stage 2), paced by the CTA's
    // index at about the rate the DRAM drains them: the routed CTAs' early
    // pages then stream without every request of the call queued at once in
    // the memory system that serves the route-record polls of the remote
    // adoption meanwhile.
    if (tid == 224) {
      wait_bar(bar(kBarGroupsOwn), 0);
      if (role < kFc1Units * own_groups()) {
        long long const start = clock64();
        while (clock64() - start < kEarlyPagePace * role)
          __nanosleep(32);
        request_early_pages(k, role);
        // Above kThirdPageTokens tokens (a longer route exchange) the first
        // unit's third page follows once the first two have landed.
        if (tokens > kThirdPageTokens)
          request_third_page(k, role);
      }
    }
    // Warm start of a claim-prefix first unit (its early pages requested at
    // kBarGroupsOwn): the scale formatters format the early pages as they
    // land, and the epilogue warps stage an N8 or N16 unit's first two B chunks once the
    // token masks are final (kBarMasks), both while the producer warps still
    // build the group tables; the unit's first MMAs then follow kBarGroups
    // without a staging round trip. The roles' loops skip what is done here.
    bool prestaged = false;
    int preformatted = 0;
    if (tid < 128 + 32 * kFormatters) {
      wait_bar(bar(kBarGroupsOwn), 0);
      if (role < kFc1Units * own_groups()) {
        if (tid < 128) {
          wait_bar(bar(kBarMasks), 0);
          prestaged = prestage_first_unit(a, role, tmem);
        } else {
          preformatted = kEarlyPages;
#pragma unroll 1
          for (int p = 0; p < kEarlyPages; ++p)
            format_page(true, p, 0, (tid - 128) / 32, tmem);
        }
      }
    }
    // The TMA producer, the MMA issuer and the scale formatters need the group
    // tables only (the unit queue); the epilogue and the pushers read the route
    // slots.
    wait_bar(bar((produces && ptid < 64) || (tid >= 128 && tid < 128 + 32 * kFormatters)
                     ? kBarTables
                     : kBarGroups),
             0);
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
      routed_epilogue(a, tmem, generation, prestaged);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    } else if (tid < 128 + 32 * kFormatters) {
      routed_format(tmem, (tid - 128) / 32, preformatted);
    }
    // Combine pushes of this CTA's segments role, role + R, ... in their
    // expected completion order, as soon as each segment's route records
    // exist: producer warps 2-3 and consumer warps 6-7 from the start of
    // stage 2, producer warps 0-1 and consumer warps 4-5 once their stage-2
    // roles are done (segments claimed from a shared counter). Calls of more
    // than kClaimTokens tokens push in the large combine instead (below).
    // Producer warps 0-1 and the scale formatters started stage 2 at
    // kBarTables: the pushes read the route slots.
    if ((produces && ptid < 64) || (tid >= 128 && tid < 128 + 32 * kFormatters))
      wait_bar(bar(kBarGroups), 0);
    if (produces || tid >= 128)
      op_push_all(a, role, routed_ctas, produces ? (ptid & 63) : (tid & 63),
                  produces ? (ptid < 64 ? 2 : 0) : (tid >= kConsumers - 64 ? 1 : 3), generation);
    // ---- Stage 3: receive this group's segments, three 128-thread shares ----
    // (consumer warps 0-3, consumer warps 4-7, producer warps). A share
    // starts as soon as its own warps are free (the epilogue warps right
    // after stage 2): its records are polled, so it needs no barrier with
    // this CTA's pushers (one of whose pushes it may be receiving).
    {
      int const own = own_group(a), first = group_begin(a, own), n = group_end(a, own) - first;
      if (tokens > kClaimTokens)
        op_combine_large(a, role, routed_ctas, generation);
      else
        for (int m = role + (tid / 128) * routed_ctas; m < kFc2Units * n; m += 3 * routed_ctas)
          op_receive(a, received_segment(a, first, n, m), generation);
    }
  } else if (!idle) {
    int const sh = role - shared_base;
    if (produces) {
      if (ptid >= 96)
        shared_prefetch(a, sh, ptid - 96, generation);
      shared_gu_produce(k, sh, ptid, tmem, generation);
      shared_down_produce(k, sh, ptid, tmem, generation);
    } else {
      shared_gu_consume(a, sh, tmem, generation);
      shared_down_consume(a, sh, tmem, generation);
    }
  }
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
    // Router weights: one page (16 experts x K256 FP32) per load as eight
    // 128-byte column blocks of 16 rows, 128-byte swizzled. Coordinates
    // {0, expert, column / 32}.
    uint64_t dims[3] = {128u, uint64_t(E), uint64_t(H / 32)};
    uint64_t strides[2] = {uint64_t(H) * 4, 128u};
    uint32_t box[3] = {128u, 16u, 8u};
    check(encode(&maps->map[RouterWeight], 3, a.router_weight, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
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
    // rows, row-major, landing as the page's raw 128 x 48 panel. 128-byte L2
    // promotion: a row's 384 scale bytes come from HBM as three 128-byte
    // lines (each serving about three consecutive pages of the unit from L2)
    // instead of eight 32- or 64-byte sector runs.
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
    // 256-byte L2 promotion: a page's 256 rows are 48 KiB of contiguous
    // bytes, fetched in 256-byte runs (the K128 panel then hits L2).
    check(encode(&maps->map[RoutedFc2Full], 2, a.routed_fc2, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
    check(encode(&maps->map[RoutedFc2K128], 2, a.routed_fc2, dims, strides, box64,
                 CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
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
  {
    // Shared input: one up/gate wave's min(T0, 64) rows (T0 = gu_half_tokens(T),
    // the token half) of two K128 pages (rows beyond T zero-filled).
    uint64_t dims[3] = {128, uint64_t(a.tokens), H / 128}, strides[2] = {H, 128};
    uint32_t box[3] = {128, uint32_t(std::min(gu_half_tokens(a.tokens), kWaveTokens)), kSgPages};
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
    // Shared intermediate: one wave's min(T, 64) token rows x three K128
    // panels.
    uint64_t dims[3] = {128, uint64_t(a.tokens), I / 128}, strides[2] = {I, 128};
    uint32_t box[3] = {128, uint32_t(std::min(a.tokens, kWaveTokens)), I / 128};
    check(encode(&maps->map[SharedMidValue], 3, arena_base + kSharedMid, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B));
  }
  if (status != CUDA_SUCCESS)
    return cudaErrorInvalidValue;
  // One CTA per SM of the device (device metadata and the kernel's
  // occupancy, so every plan on the device launches the same grid and the
  // per-CTA call generations stay in lockstep): the CTAs beyond kGrid stream
  // routed units too (no stage-1 role). Never below the co-resident minimum
  // the workspace verified, never above the generation slots.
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
} // namespace mega_moe_b5_16::kernels
