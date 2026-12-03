#include <algorithm>
#include <cuda.h>
#include <cuda_runtime.h>

#include "include/sm100/collective/op_combine.cuh"
#include "src/moe_kernel.hpp"

namespace moe_b7_16::kernels {
// One call = four stream-ordered kernels, each on the device-sized grid (one
// CTA per SM). The shared CTAs are the last kShared CTAs (the FC2 kernel's
// are its first kShared CTAs, units_kernel); the routed CTAs are CTAs
// 0..kMinRouted-1 of the route kernel (the rest idle) and every other CTA of
// the FC1 / FC2 kernels. The FC1, FC2 and combine kernels launch with
// programmatic dependent launch (PDL), the route kernel cooperatively:
//   route   (cooperative): router jobs on CTAs 0..95, route selection of this
//           group's tokens on the producers of the select CTAs (layout.hpp),
//           the input pack of this group's tokens on the pack CTAs 96..127
//           (into this rank's and the peer rank's arenas); the builder CTA
//           adopts every route record, builds the expert groups, confirms
//           every packed input and stores the group tables in the arena. The
//           other CTAs' idle warps issue the head-time L2 prefetches (FC1
//           pages, shared weights, address translations) during their own
//           stage-1 roles, then exit.
//   fc1     the expert-grouped FC1 units (dynamic tickets) on the routed
//           CTAs; shared up/gate on the shared CTAs. Resident as the route
//           kernel's CTAs exit, a routed CTA continues the FC1 tile-0 L2
//           prefetch until its wait returns.
//   fc2     the expert-grouped FC2 units on the routed CTAs; shared down on
//           the shared CTAs. Under the stream, the pushers (the routed CTAs'
//           idle consumer warps 4-7, then their producer warps) form this
//           rank's partials of the combine segments (token, FC2 unit) as their
//           records complete and push them to the token's group.
//   combine every CTA receives this group's segments (rank-ordered
//           reduction, residual, output rows).
// Routed warp roles in fc1 / fc2: consumer warps 0-3 epilogue (drains), 4-7
// FC1 B stager (fc1; pushers in fc2); producer warp 0 lane 0 TMA, one elected
// lane of producer warp 1 MMA, producer warps 2-3 scale formatters.

// The group tables in the arena (kTables) as 16-byte pieces: pieces 0-1
// the eight words of control bytes kGroupTotal.., pieces 2.. the words of
// control bytes kGroupExpert.. (the group expert / size / width / first slot
// tables, the route slots), then the last word (kOwnGroups) alone.
constexpr int kTablePiecesB = kTableWordsB / 4;
constexpr int kTablePieces = 2 + kTablePiecesB;
static_assert(kTableWordsA == 8 && kTableWordsB == 4 * kTablePiecesB + 1 && kTables % 16 == 0 &&
              kGroupTotal % 16 == 0 && kGroupExpert % 16 == 0 && kTablePieces < kThreads);
// One 16-byte piece of the tables (piece q < kTablePieces, or the last word
// for q == kTablePieces): store (route kernel's builder) or import (FC1 /
// FC2 kernels), so every thread issues its load or store at once.
__device__ __forceinline__ void table_piece(Args const &a, int q, bool import) {
  uint4 *const arena_pieces = reinterpret_cast<uint4 *>(arena(a) + kTables);
  if (q < kTablePieces) {
    uint4 *const smem_piece =
        q < 2 ? smem_at<uint4>(kGroupTotal) + q : smem_at<uint4>(kGroupExpert) + (q - 2);
    if (import)
      *smem_piece = arena_pieces[q];
    else
      arena_pieces[q] = *smem_piece;
  } else if (q == kTablePieces) {
    uint32_t *const arena_word =
        reinterpret_cast<uint32_t *>(arena_pieces) + kTableWordsA + 4 * kTablePiecesB;
    uint32_t *const smem_word = smem_at<uint32_t>(kGroupExpert) + 4 * kTablePiecesB;
    if (import)
      *smem_word = *arena_word;
    else
      *arena_word = *smem_word;
  }
}

// The CTA's call generation from its own counter of kernel `kernel`.
__device__ __forceinline__ uint32_t *generation_count(Args const &a, int kernel, int role) {
  return reinterpret_cast<uint32_t *>(arena(a) + kCallGenerations(kernel)) + role;
}
// Request the count (the round trip overlaps whatever the thread does before
// publish_generation uses it).
__device__ __forceinline__ uint32_t load_generation_count(Args const &a, int kernel, int role) {
  uint32_t entry_count;
  asm volatile("ld.relaxed.gpu.global.u32 %0,[%1];"
               : "=r"(entry_count)
               : "l"(generation_count(a, kernel, role))
               : "memory");
  return entry_count;
}
// Advance the count and publish this call's generation in the control region.
__device__ __forceinline__ uint32_t publish_generation(Args const &a, int kernel, int role,
                                                       uint32_t entry_count) {
  uint32_t const generation = entry_count + 1u;
  asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(generation_count(a, kernel, role)),
               "r"(generation)
               : "memory");
  *smem_at<uint32_t>(kGeneration) = generation;
  return generation;
}
__device__ __forceinline__ uint32_t advance_generation(Args const &a, int kernel, int role) {
  return publish_generation(a, kernel, role, load_generation_count(a, kernel, role));
}

__global__ __launch_bounds__(kThreads, 1) void route_kernel(const __grid_constant__ KernelArgs k) {
  long long const entry_clock = clock64();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  pdl_trigger();
  int const shared_base = int(gridDim.x) - kShared;
  int const routed_ctas = kMinRouted;
  bool const routed = role < routed_ctas, produces = tid >= kConsumers;
  bool const idle = role >= routed_ctas && role < shared_base;
  bool const builder = role == kBuilder;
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
  bool const pack_cta = routed && role >= kPackBase && role < kPackBase + kPackCtas;
  // The router weight pages depend on nothing: thread 0 initializes and arms
  // their two barriers first, then warp 0 requests their rows.
  if (tid < 32 && router_job) {
    if (tid == 0) {
      init_bar(bar(kBarRouterPage), 1);
      init_bar(bar(kBarRouterPage + 8), 1);
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
      router_weights_arm();
    }
    __syncwarp();
    router_weights(a, role - kRouterBase, tid);
  }
  if (tid == 0) {
    // The count's round trip overlaps the barrier initialization.
    uint32_t const entry_count = load_generation_count(a, 0, role);
    if (routed) {
      // Router token buffers (four producer warps), or a pack CTA's input
      // row buffers (one bulk copy each).
      for (int b = 0; b < kRouterBuffers; ++b)
        init_bar(bar(kBarXFull + b * 8), router_job ? 4 : 1);
      init_bar(bar(kBarGroups), 1);
      init_bar(bar(kBarRouterRetired), 1);
    }
    *smem_at<int>(kRouterPassesDone) = 0;
    *smem_at<int>(kPrefetchNext) = 1;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    publish_generation(a, 0, role, entry_count);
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
  // The input pack of this group's tokens (layout.hpp): the routed pack CTAs
  // 96..127, every item from the call's start, on all their threads.
  if (pack_cta)
    op_input_pack(
        a, role - kPackBase, kPackCtas, kPackCtaRounds, tid, generation,
        [&]() { prefetch_entry_burst(k, role - kPackBase, entry_clock); },
        [&]() { prefetch_pack_round(k, role); });
  if (routed) {
    int const selected = select_index(role, a.rank & (GROUP_RANKS - 1), router_split(a));
    bool const selector = selected >= 0 &&
                          selected < group_end(a, own_group(a)) - group_begin(a, own_group(a)) &&
                          routes_token(a, selected);
    if (router_job) {
      if (produces) {
        router_produce(a, role - kRouterBase, ptid, router_x);
        // A selecting CTA's producer warp 3 runs its paced prefetch after the
        // selection's warm-up pass (below).
        if (ptid >= 96 && !selector)
          routed_prefetch_first(k, role, generation);
      } else {
        router_consume(a, role - kRouterBase, tid, generation);
      }
    }
    if (produces) {
      if (selector) {
        // The selected token's logits are complete once every router job has
        // run the pass of its chunk: the selection polls once this CTA's own
        // job has (the other jobs run the same passes at the same pace).
        // The selection runs twice, one copy of its code: a dry warm-up pass
        // (no partial read, no record stored) while the router pass runs,
        // then the real one once the pass is done.
        int const pass = (role - kSelectBase) / (kChunk * kRouterPass4);
        uint32_t sel;
        asm volatile("mov.u32 %0, 0;" : "=r"(sel));
#pragma unroll 1
        for (;;) {
          bool const dry = sel == 0u;
          if (!dry) {
            if (router_job && ptid >= 96)
              routed_prefetch_first(k, role, generation);
            while (*reinterpret_cast<int volatile *>(smem_at<int>(kRouterPassesDone)) <= pass)
              __nanosleep(64);
          }
          select_routes(a, selected, ptid, route_bias, generation, dry);
          if (!dry)
            break;
          asm volatile("mov.u32 %0, 1;" : "=r"(sel));
        }
      }
      if (builder) {
        if (router_job)
          wait_bar(bar(kBarRouterRetired), 0);
        // The builder selects no route: reaching the construction early
        // (within kWarmBuildCycles of its entry), it runs its once-per-call
        // code on empty tables first (build_groups, pass 0), so the real pass
        // runs with its code resident while the records it waits for still
        // cross.
        bool const warm = clock64() - entry_clock < kWarmBuildCycles;
        build_groups(a, ptid, routed_ctas, generation, warm);
        // The producers store the group tables for the FC1 / FC2 kernels
        // (complete once this kernel has; no flag: nothing polls them).
        wait_bar(bar(kBarGroups), 0);
#pragma unroll
        for (int q = ptid; q <= kTablePieces; q += kProducers)
          table_piece(a, q, false);
      }
    }
    // Every other CTA exits once its own stage-1 roles end: the FC1 kernel's
    // CTAs take its SM while the builder still builds the groups, and they
    // continue the FC1 tile-0 L2 prefetch before their wait
    // (fc1_prefetch_tile0).
    // The builder's epilogue warp 2 confirms every call token's packed input
    // (pack CTA p's tokens after its one GPU-scope release, the peer group's
    // after the peer's last packer's system-scope release), so every packed
    // row is complete once this kernel has completed.
    if (builder && tid >= 64 && tid < 96) {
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
  } else if (!idle) {
    // A shared CTA's producer warp 3: the L2 prefetch of its block's shared
    // weights.
    if (produces && ptid >= 96)
      shared_prefetch(a, role - shared_base, ptid - 96, generation);
  } else {
    // An idle CTA walks the address translations of the call's routed weight
    // stream (one line per 64 KiB, no waits).
    touch_routed_weights(a, role - routed_ctas, shared_base - routed_ctas);
  }
}

// The FC1 (stage kStageFc1) or FC2 (kStageFc2) kernel: one function for both
// launches (Maps::stage), so an FC2 CTA finds the code it shares with the
// FC1 CTA that ran on its SM before it (the stream's producer, formatter,
// issuer and drain loops) in the SM's instruction cache.
__global__ __launch_bounds__(kThreads, 1) void units_kernel(const __grid_constant__ KernelArgs k) {
  bool const kFc2 = k.maps.stage == kStageFc2;
  uint8_t *const smem = dynamic_smem();
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  // The FC2 kernel lets the combine kernel launch at entry. The FC1 kernel
  // lets the FC2 kernel launch only once the route kernel has completed (its
  // thread 0's trigger follows its own pdl_wait, below), so the FC2 kernel
  // may read the route kernel's group tables before its own wait.
  if (kFc2)
    pdl_trigger();
  // Every call streams on every non-shared CTA of the device (the CTAs
  // beyond kMinRouted have no stage-1 role: their ring slots join the weight
  // stream instead of idling). FC1 kernel: the
  // last kShared blocks are the shared CTAs. FC2 kernel: the first kShared
  // blocks are (scheduled first, onto the SMs the FC1 kernel's shared CTAs
  // free once their up/gate is done: their down weights are staged and their
  // jobs start right after the wait), the routed CTAs the others (routed role
  // = block - kShared; the last of them start where the FC1 kernel's last
  // CTAs exit, their first pages streaming while its completion propagates).
  int const routed_ctas = int(gridDim.x) - kShared;
  int const sh = kFc2 ? role : role - routed_ctas, unit_role = kFc2 ? role - kShared : role;
  bool const shared = sh >= 0 && sh < kShared, produces = tid >= kConsumers;
  bool const routed = !shared && unit_role < routed_ctas;
  int const ptid = tid - kConsumers;
  // Thread 0 requests the CTA's call count first: its round trip overlaps the
  // barrier initialization and, on a routed CTA, the CTA's entry barrier and
  // table import (a routed CTA publishes the generation with the imported
  // tables, below; a shared CTA before the entry barrier).
  uint32_t entry_count = 0u;
  if (tid == 0) {
    entry_count = load_generation_count(a, kFc2 ? 2 : 1, role);
    if (routed) {
      for (int s = 0; s < kRingSlots; ++s) {
        init_bar(bar(kBarEmpty + s * 8), 1);
        init_bar(bar(kBarLoaded + s * 8), 1);
        for (int j = 0; j < kPanelBarriers; ++j)
          init_bar(bar(kBarPanel + s * 16 + j * 8), 1);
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
      for (int b = 0; b < kFc1Buffers; ++b) {
        init_bar(bar(kBarB + b * 8), 4);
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
    *smem_at<int>(kWaited) = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (!routed)
      publish_generation(a, kFc2 ? 2 : 1, role, entry_count);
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
      prefetch_map(&k.maps.map[RoutedFc2K128]);
    } else {
      prefetch_map(&k.maps.map[RoutedFc1Panel]);
      prefetch_map(&k.maps.map[RoutedFc1Value]);
      prefetch_map(&k.maps.map[RoutedFc1Scale]);
    }
  }
  fence_before();
  __syncthreads();
  fence_after();
  uint32_t const tmem = *smem_at<uint32_t>(kTmemSlot);
  // A routed CTA's generation is published with its table import (below).
  uint32_t generation = routed ? 0u : *smem_at<uint32_t>(kGeneration);
  if (!kFc2 && tid == 0) {
    // FC1: the route kernel has completed (its tables, records and packed
    // inputs are visible); a GPU-scope release, then the FC2 kernel may
    // launch (every CTA of this kernel triggers only here).
    pdl_wait();
    asm volatile("fence.acq_rel.gpu;" ::: "memory");
    pdl_trigger();
    *reinterpret_cast<int volatile *>(smem_at<int>(kWaited)) = 1;
  }
  if (routed) {
    // FC1: the route kernel's group tables and every packed input are
    // complete once it has (pdl_wait). FC2: the tables are the route
    // kernel's, two launches back, complete before this kernel could launch
    // (the FC1 kernel triggers only after its own wait): read before the
    // wait, so a CTA resident before the FC1 kernel ends imports them and
    // streams its first unit's weights (call-invariant) while the FC1 kernel
    // drains. Its FC1-dependent reads (the FC2 B operands, formatter warp 0)
    // and its pushers follow their own pdl_wait.
    // FC1: epilogue warp 3 continues the route kernel's L2 prefetch of FC1
    // tile 0 (call-invariant weights) until thread 0's wait has returned.
    if (!kFc2 && tid >= 96 && tid < 128 && role < E)
      fc1_prefetch_tile0(k, role);
    // FC1: the TMA producer thread and the B stager warps run one warm-up
    // pass of their stream loops before their pdl_wait (it reads no global
    // memory: no copy, barrier, queue or counter of the producer's; B buffers,
    // scale staging and tensor memory only of the stager's), at the same call
    // site as the stream itself: the stream that follows the wait runs the
    // code the pass left in the SM's instruction cache (once-per-call code is
    // otherwise fetched cold at the head of the weight stream). The pass flag
    // is opaque to the compiler, so the pass is not split into a copy of its
    // own. Every other thread (and every FC2 thread) runs the loop once.
    bool const warms = !kFc2 && (produces || tid >= 128);
    uint32_t pass;
    asm volatile("mov.u32 %0, %1;" : "=r"(pass) : "r"(warms ? 0u : 1u));
#pragma unroll 1
    for (;;) {
      bool const dry = pass == 0u;
      if (!dry) {
        if (!kFc2)
          pdl_wait();
        // One round trip: every thread below kTablePieces imports one piece;
        // thread 0's count (requested at entry) has long arrived. FC1: thread 0
        // runs the GPU-scope fence and the trigger after its wait, so its piece
        // goes to the last thread (which has none): the import's round trip
        // overlaps the fence instead of following it.
        int const piece = kFc2 ? tid : tid == 0 ? kThreads - 1 : tid == kThreads - 1 ? 0 : tid;
        static_assert(kThreads - 1 > kTablePieces);
        table_piece(a, piece, true);
        if (tid == 0) {
          if (!kFc2)
            arrive_bar(bar(kBarInputs));
          publish_generation(a, kFc2 ? 2 : 1, role, entry_count);
        }
        __syncthreads();
        generation = *smem_at<uint32_t>(kGeneration);
      }
      if (produces) {
        if (ptid < 32) {
          if (ptid == 0)
            routed_produce(k, unit_role, routed_ctas, generation, kFc2, dry);
          __syncwarp();
        } else if (ptid < 64) {
          if (elect_one())
            routed_issue(tmem, dry);
          __syncwarp();
        } else {
          routed_format(a, tmem, (ptid - 64) / 32, dry);
        }
      } else if (!kFc2 && tid >= 128) {
        routed_stage(a, tmem, generation, dry);
      }
      if (!dry)
        break;
      asm volatile("mov.u32 %0, 1;" : "=r"(pass));
    }
    // (The producer warps' roles ran above.)
    if (!produces && tid < 128) {
      routed_epilogue(a, tmem, generation);
      if (tid == 0)
        *reinterpret_cast<int volatile *>(smem_at<int>(kStage2Done)) = 1;
    }
    // (FC1: the B stager ran above.)
    // FC2: the pushers read the FC2 kernel's records only once the FC1 kernel
    // has completed (the TMA producer and the MMA issuer never waited).
    if (kFc2)
      pdl_wait();
    // FC2 kernel: this rank's partials of the combine segments (token, FC2
    // unit), formed under the stream as soon as each segment's four route
    // records (FC2 epilogue) and its shared records (shared down) exist,
    // pushed to the token's group for the combine kernel. Consumer warps 4-7
    // (no FC2 role: pusher groups 1 and 3) from the start, slow-polling the
    // early passes; the producer warps (groups 2 and 0) once their stream
    // roles end. A pusher waits only on this kernel's routed drains and
    // shared down jobs, which never wait on a pusher.
    if (kFc2 && (produces || tid >= 128))
      op_push_global(a, produces ? (ptid & 63) : (tid & 63),
                     produces ? (ptid < 64 ? 2 : 0) : (tid >= kConsumers - 64 ? 1 : 3), generation);
  } else if (shared) {
    if (kFc2) {
      // The shared down jobs only: the routed CTAs' pushers form every
      // combine segment, and this CTA exits once its jobs are drained, so a
      // combine kernel CTA (the lowest ones, holding the last pass's
      // receives) is resident before the FC2 kernel ends.
      if (produces)
        shared_down_produce(k, sh, ptid, tmem);
      else
        shared_down_consume(a, sh, tmem, generation);
    } else {
      if (produces)
        shared_gu_produce(k, sh, ptid, tmem, generation);
      else
        shared_gu_consume(a, sh, tmem);
    }
  }
  fence_before();
  __syncthreads();
  fence_after();
  if (tid >= kConsumers + 64 && tid < kConsumers + 96)
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" ::"r"(tmem) : "memory");
}

__global__ __launch_bounds__(kThreads,
                             1) void combine_kernel(const __grid_constant__ KernelArgs k) {
  Args const &a = k.a;
  int const role = int(blockIdx.x), tid = int(threadIdx.x);
  pdl_trigger();
  // Thread 0 advances the CTA's call count (this kernel's own counter, last
  // written by the previous call) before the wait and the CTA shares it then:
  // only the receives follow the wait.
  if (tid == 0)
    advance_generation(a, 3, role);
  __syncthreads();
  uint32_t const generation = *smem_at<uint32_t>(kGeneration);
  // This rank's own partials were pushed by its FC2 kernel: complete once it
  // has. Three 128-thread shares claim this group's receives (the peers'
  // partials are polled by their generation).
  pdl_wait();
  op_receive_all(a, tid / 128, generation);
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
    // reads three whole 128-byte lines per row, fetched with 128-byte
    // promotion: no line is fetched for a later page. (Under 256-byte
    // promotion the block shared by a page pair is read again a page later;
    // with stage 1's default-priority prefetch resident in L2 the
    // evict_first stream's lines are short lived, and a block evicted in
    // between is fetched twice.)
    // Coordinates {0, 0, kpanel, half, row/8} with half = 2*expert + gate|up:
    // the page's eight-row atoms land atom-major, gate then up (row 16a + 8h
    // + j = channel 8a + j of half h), so the accumulator lane quadrant of
    // epilogue warp w holds both the gate and the up rows of channels
    // 16w..16w+15. The same bytes as a half-major box.
    uint64_t dims[5] = {128u, 8u, uint64_t(H / 256), uint64_t(2 * E), uint64_t(I / 8)};
    uint64_t strides[4] = {uint64_t(H / 2), 128u, uint64_t(I) * (H / 2), uint64_t(8) * (H / 2)};
    uint32_t box[5] = {128u, 8u, 3u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Value], 5, a.routed_fc1, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
    // The ring's loads: one K256 panel of the page per request (the panel's
    // 64 gate + 64 up rows, eight-row atoms 1 KiB apart: panel j of a page
    // at 16 KiB j), each landing on its own barrier.
    uint32_t panel_box[5] = {128u, 8u, 1u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Panel], 5, a.routed_fc1, dims, strides, panel_box,
                 CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B));
  }
  {
    // Routed FC1 scales of one unit page: 48 bytes (K768) of 64 gate + 64 up
    // rows, row-major, landing as the page's raw 128 x 48 panel in the value
    // rows' order (eight-row atoms atom-major, gate then up).
    // Coordinates {kbyte, row % 8, half, row / 8}. A row's 384 scale bytes
    // are three aligned lines, each read by about three consecutive pages: no
    // promotion, so each page fetches only the sectors of its own 48-byte
    // piece and no read depends on an evict_first line surviving to a later
    // page.
    uint64_t dims[4] = {uint64_t(H / 16), 8u, uint64_t(2 * E), uint64_t(I / 8)};
    uint64_t strides[3] = {uint64_t(H / 16), uint64_t(I) * (H / 16), uint64_t(8) * (H / 16)};
    uint32_t box[4] = {48u, 8u, 2u, 8u};
    check(encode(&maps->map[RoutedFc1Scale], 4, a.routed_fc1_sf, dims, strides, box,
                 CU_TENSOR_MAP_SWIZZLE_NONE, CU_TENSOR_MAP_L2_PROMOTION_NONE));
  }
  {
    // Routed FC2 values: 256 output rows x K384 as the SW128 K256 panel
    // (bytes 0..127) and the SW64 K128 panel (bytes 128..191). A page is one
    // contiguous, 256-byte aligned 48 KiB run of 192-byte rows, all of which
    // it reads: 256-byte promotion fetches it as whole aligned blocks with
    // the first panel's request (the second panel's then hit L2) instead of
    // two sector passes over the same lines.
    uint64_t dims[2] = {uint64_t(I / 2), uint64_t(E) * H}, strides[1] = {I / 2};
    uint32_t box[2] = {128u, 256u}, box64[2] = {64u, 256u};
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
    // Shared input: one up/gate wave's min(P, kWaveTokens) rows (P =
    // part_max(T), the largest token part) of two K128 pages (rows beyond T
    // zero-filled), in the call's packed slab (the outer coordinate: the
    // generation's parity).
    uint64_t dims[4] = {128, uint64_t(a.tokens), H / 128, 2};
    uint64_t strides[3] = {H, 128, kPackedParity};
    uint32_t box[4] = {128, uint32_t(std::min(part_max(a.tokens), kWaveTokens)), kSgPages, 1};
    check(encode(&maps->map[SharedInputValue], 4, arena_base + kSharedInput, dims, strides, box,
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
  // per-CTA call generations stay in lockstep): the CTAs beyond kGrid stream
  // routed units too (no stage-1 role). Never below the co-resident minimum
  // the workspace verified, never above the generation slots.
  int device = 0, sms = 0, per_sm = 0;
  cudaError_t error = cudaGetDevice(&device);
  if (error == cudaSuccess)
    error = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (error == cudaSuccess)
    error =
        cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, units_kernel, kThreads, kSmemBytes);
  if (error != cudaSuccess)
    return error;
  maps->grid = std::max(kGrid, std::min(per_sm * sms, kMaxGrid));
  return cudaSuccess;
}

cudaError_t configure_kernel(int device, int *resident_ctas) {
  cudaError_t status;
  if ((status = cudaFuncSetAttribute(route_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kSmemBytes)) != cudaSuccess ||
      (status = cudaFuncSetAttribute(units_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kSmemBytes)) != cudaSuccess ||
      (status = cudaFuncSetAttribute(combine_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     kCombineSmemBytes)) != cudaSuccess)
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
                          cudaStream_t stream, int smem, bool cooperative, bool programmatic) {
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(arguments.maps.grid);
  config.blockDim = dim3(kThreads);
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
// for it with pdl_wait()); the route kernel starts after all earlier work.
cudaError_t launch(KernelArgs const &arguments, cudaStream_t stream) {
  cudaError_t status;
  KernelArgs fc1 = arguments, fc2 = arguments;
  fc1.maps.stage = kStageFc1;
  fc2.maps.stage = kStageFc2;
  if ((status = launch_kernel(route_kernel, arguments, stream, kSmemBytes, true, false)) !=
          cudaSuccess ||
      (status = launch_kernel(units_kernel, fc1, stream, kSmemBytes, false, true)) != cudaSuccess ||
      (status = launch_kernel(units_kernel, fc2, stream, kSmemBytes, false, true)) != cudaSuccess)
    return status;
  return launch_kernel(combine_kernel, arguments, stream, kCombineSmemBytes, false, true);
}
} // namespace moe_b7_16::kernels
