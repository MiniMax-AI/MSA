#pragma once
// The GEMM machinery of the multi-request draft backbone: every GEMM phase (layer, gemm) gives each
// CTA one unit (tile, K split); the producer warps stream its weight pages and scale panels into
// the smem ring (never waiting on activations) and copy a split's first kWSlots pages into TMEM;
// the consumer threads poll the split's activation pages (tagged LL words of the arena) into the
// activation slots, consumer warps 0 .. kIssuers - 1 (one elected lane each) issue the MMAs, and
// the consumer warps drain the FP32 accumulator into the unit's partial in the arena.

#include "include/sm100/common/device.cuh"

namespace DRAFT_NS::kernels {
namespace {

// The call: B requests, R = 7 B rows, N = R rounded up to 16 rows (two MMA parts above 128).
struct Call {
  int requests, rows, n, parts, n0, n1;
};
// (this kernel serves exactly one request per call: the plan API admits requests = 1 .. BCAP = 1,
// so the call's geometry is a compile-time constant)
__device__ __forceinline__ Call call_of(Args const &) {
  static_assert(BCAP == 1 && RCAP == ROWS && NCAP == 16);
  return Call{1, ROWS, NCAP, 1, NCAP, 0};
}

__device__ __forceinline__ uint8_t *slot_a(uint8_t *smem, int s) {
  return smem + kRingA + s * kSlotABytes;
}
__device__ __forceinline__ uint8_t *slot_b(uint8_t *smem, int s) {
  return smem +
         (s < kSlotsBLow ? kRingB + s * kSlotBBytes : kRingBHigh + (s - kSlotsBLow) * kSlotBBytes);
}

// ----- arena words -----
__device__ __forceinline__ uint32_t *unit_flag(uint8_t *arena, int layer, int gemm, int unit) {
  return line(arena, kUnitFlags, (layer * 4 + gemm) * kGrid + unit);
}
__device__ __forceinline__ void add_release_gpu(uint32_t *p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0],%1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ size_t act_offset(int gemm) {
  return gemm == kQkv ? kActQkv : gemm == kO ? kActO : gemm == kGateUp ? kActGateUp : kActDown;
}
__device__ __forceinline__ int gemm_k(int gemm) {
  return gemm == kO ? OK : gemm == kDown ? INTER : H;
}
// The LL word of a GEMM's activation: E4M3 word w (K bytes 4 w ..) of row n, page p.
__device__ __forceinline__ size_t act_word(int gemm, int page, int n, int w) {
  return act_offset(gemm) + ((size_t(page) * 8 + n) * 32 + w) * 8;
}
// The tag of a GEMM's activation LL words (their high word's low 24 bits; the high 8 bits carry the
// word's UE8M0 group scale): unique per call, layer and GEMM between consecutive calls (every call
// rewrites every word of its rows), never 0 (the low five bits are layer * 4 + gemm + 1).
constexpr uint32_t kActTagMask = 0xffffffu;
__device__ __forceinline__ uint32_t act_tag(uint32_t generation, int layer, int gemm) {
  static_assert(LAYERS * 4 < 32);
  return ((generation << 5) | uint32_t(layer * 4 + gemm + 1)) & kActTagMask;
}
// The high word of an activation LL word: the tag and the word's group scale code.
__device__ __forceinline__ uint32_t act_high(uint32_t tag, int scale) {
  return tag | (uint32_t(scale) << 24);
}

// The K pages [first, last) of split s of a GEMM.
__device__ __forceinline__ int split_first(int gemm, int s) {
  return s * gemm_pages(gemm) / gemm_splits(gemm);
}

// The weight row of row m of a tile (gate_up: 64 gate rows, then the matching 64 up rows).
__device__ __forceinline__ int weight_row(int gemm, int tile, int m) {
  return gemm == kGateUp ? (m < 64 ? 64 * tile + m : INTER + 64 * tile + m - 64) : 128 * tile + m;
}
__device__ __forceinline__ uint8_t const *weight_sf(LayerArgs const &l, int gemm) {
  return gemm == kQkv ? l.qkv_sf : gemm == kO ? l.o_sf : gemm == kGateUp ? l.gate_up_sf : l.down_sf;
}

// ----- producers -----
// Pages of the weight stream in flight per GEMM while its input is not needed yet (every page in
// flight slows the latency-bound hand-offs it overlaps): o_proj's fill overlaps the long qkv
// epilogue / attention / combine chain, down's the short gate_up epilogue. Once the consumers hold
// a GEMM's activation, its remaining pages stream with the whole smem ring in flight (the MMAs wait
// for them).
constexpr int kInFlightQkv = 2, kInFlightO = 1, kInFlightGateUp = 2, kInFlightDown = 2,
              kInFlightLive = kSlotsA;
__device__ __forceinline__ int in_flight(int gemm) {
  return gemm == kQkv      ? kInFlightQkv
         : gemm == kO      ? kInFlightO
         : gemm == kGateUp ? kInFlightGateUp
                           : kInFlightDown;
}
__device__ __forceinline__ int load_volatile_shared(uint8_t const *p) {
  int v;
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(smem_address(p)) : "memory");
  return v;
}
__device__ __forceinline__ void store_volatile_shared(uint8_t *p, int v) {
  asm volatile("st.volatile.shared.u32 [%0], %1;" ::"r"(smem_address(p)), "r"(v) : "memory");
}
// Warp 0 lane 0: every weight page of the call, in consumption order, into the smem ring.
__device__ void produce_weights(KernelArgs const &k, uint8_t *smem, int u) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  int ga = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const splits = gemm_splits(gemm), tile = u / splits, split = u % splits;
      CUtensorMap const *map = &k.maps.map[kMapA + layer * 4 + gemm];
#pragma unroll 1
      for (int page = split_first(gemm, split); page < split_first(gemm, split + 1); ++page, ++ga) {
        int const s = ga % kSlotsA, use = ga / kSlotsA;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        // at most kInFlight pages of the stream in flight: the HBM sees a steady stream, not
        // ring-sized bursts (down's pages go out with the whole ring once the consumers hold
        // gate_up's activation: the gate_up epilogue is short)
        int const live = layer * 4 + gemm - (gemm == kDown ? 1 : 0);
        int const limit = load_volatile_shared(smem + kConsumerPhaseSlot) >= live ? kInFlightLive
                                                                                  : in_flight(gemm);
        if (ga >= limit) {
          // the window's oldest page landed, or the consumers reached the GEMM (its pages then go
          // out without the window)
          int const prior = ga - limit;
          uint32_t const bar = full + 8 * (prior % kSlotsA), parity = (prior / kSlotsA) & 1;
          while (!try_bar(bar, parity, 200) &&
                 load_volatile_shared(smem + kConsumerPhaseSlot) < live) {
          }
        }
        expect_bytes(full + 8 * s, 16384);
        if (gemm == kGateUp)
          tma_load_5d(slot_a(smem, s), map, 0, 0, 0, tile, page, full + 8 * s);
        else
          tma_load_3d_ef(slot_a(smem, s), map, 0, 128 * tile, page, full + 8 * s);
      }
    }
  // producer tail: every slot's last release (a tcgen05.commit arrival on its empty barrier) has
  // landed before this thread exits, so no arrive-on of the CTA is still in flight once its shared
  // memory is released
#pragma unroll 1
  for (int i = 0; i < kSlotsA; ++i, ++ga)
    wait_bar(empty + 8 * (ga % kSlotsA), ((ga / kSlotsA) & 1) ^ 1);
}

// The 128-row scale panel of a page: lane l holds rows l, l + 32, l + 64, l + 96.
__device__ __forceinline__ void write_panel(uint8_t *panel, int lane, uint32_t const (&w)[4]) {
  *reinterpret_cast<uint4 *>(panel + lane * 16) = make_uint4(w[0], w[1], w[2], w[3]);
}

// Warp 1: the weight scale panel of every weight page into its smem slot (row-major checkpoint
// scales; the unit's rows are loaded into registers per page group of four, all loads in flight
// before the slots are waited on). The panel's arrival is the second of the slot's two full
// arrivals (the page transfer is the first).
__device__ void produce_weight_scales(KernelArgs const &k, uint8_t *smem, int u, int lane) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  uint64_t const policy = evict_first_policy();
  int ga = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const splits = gemm_splits(gemm), tile = u / splits, split = u % splits;
      int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
      int const stride = gemm_k(gemm) / SB;
      uint8_t const *sf = weight_sf(k.a.layer[layer], gemm);
#pragma unroll 1
      for (int base = first; base < last; base += 4) {
        uint32_t w[4][4];
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            w[p][j] = base + p < last
                          ? ldg_ef(reinterpret_cast<uint32_t const *>(
                                       sf + size_t(weight_row(gemm, tile, lane + 32 * j)) * stride +
                                       4 * (base + p)),
                                   policy)
                          : 0u;
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          if (base + p >= last)
            break;
          int const s = ga % kSlotsA, use = ga / kSlotsA;
          ++ga;
          wait_bar(empty + 8 * s, (use & 1) ^ 1);
          // the slot's previous scale panel was read by tcgen05.cp (async proxy), complete per the
          // wait above: ordered before this warp's generic panel writes
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          write_panel(slot_a(smem, s) + 16384, lane, w[p]);
          // the panel is read by the async proxy (tcgen05.cp)
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (lane == 0)
            arrive_bar(full + 8 * s);
          __syncwarp();
        }
      }
    }
}

// Warp 2 lane 0: the first kWSlots weight pages of every split of the call from their smem slots
// (page and scale panel complete) into TMEM slot gt % kWSlots (gt: the call's running count of TMEM
// pages) once the MMAs of the slot's previous page retired; the copies' completion frees the smem
// slot and fills the TMEM slot. The copy runs ahead of the page's activation, so the MMAs read A
// from TMEM. A split's later pages stay in their smem slots: their MMAs read them there (and their
// commits free the slots), without waiting for a TMEM slot: the stage thread waits their full
// barrier too (it is that barrier's only waiter, every phase in order) and hands them to their MMA
// issuer (kBarDirect).
__device__ void stage_weights(uint8_t *smem, uint32_t tmem, int u) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  uint32_t const tfull = smem_address(smem + kBarTFull), tempty = smem_address(smem + kBarTEmpty);
  uint32_t const direct = smem_address(smem + kBarDirect);
  int ga = 0, gt = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const split = u % gemm_splits(gemm);
      int const pages = split_first(gemm, split + 1) - split_first(gemm, split);
#pragma unroll 1
      for (int i = 0; i < pages; ++i, ++ga) {
        int const s = ga % kSlotsA, t = gt % kWSlots;
        wait_bar(full + 8 * s, (ga / kSlotsA) & 1);
        if (i >= kWSlots) { // a direct page: landed (page and scale panel), to its MMA issuer
          arrive_bar(direct + 8 * (i - kWSlots));
          continue;
        }
        wait_bar(tempty + 8 * t, ((gt / kWSlots) & 1) ^ 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        uint8_t *const page = slot_a(smem, s);
        uint64_t const desc = value_desc(page);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          copy_rows32(tmem + kWa + 32 * t + 8 * kk, desc + uint64_t(2 * kk));
        copy_scales(tmem + kSfA + 4 * t, scale_desc(page + 16384));
        tc_commit(empty + 8 * s);
        tc_commit(tfull + 8 * t);
        ++gt;
      }
    }
  // producer tail: every TMEM slot's last release (its MMA issuer's tcgen05.commit on the slot's
  // empty barrier) has landed before this thread exits, so no arrive-on of the CTA is still in
  // flight once its shared memory is released
#pragma unroll 1
  for (int i = 0; i < kWSlots; ++i, ++gt)
    wait_bar(tempty + 8 * (gt % kWSlots), ((gt / kWSlots) & 1) ^ 1);
}

// ----- consumers -----
// The smem page slot s of a GEMM phase's activation (N = 16 rows of a K128 page, SW128) and its
// scale panel.
__device__ __forceinline__ uint8_t *act_slot(uint8_t *smem, int s) {
  return smem + kActData + s * kActSlotBytes;
}
__device__ __forceinline__ uint8_t *act_panel(uint8_t *smem, int s) {
  return smem + kActPanels + s * 512;
}

// All consumer threads: the GEMM phase's activation pages of the unit's split from the producers'
// LL words. Every thread polls its share of the split's 16-byte vectors from the phase's entry on
// (no counter round trip ahead of the data: each word is self-validating) (per page: rows 0 .. RCAP
// - 1 x 16 vectors of two E4M3 words) until each carries the tag, and writes them into the page
// slots (rows RCAP .. 15 are never written: their MMA outputs land in partial rows that no reducer
// reads) and the group scale codes the words carry into the panels (byte g of panel row n: row n's
// group g code, from the row's vector 4 g).
constexpr int kActVecs = RCAP * 16;
// An opaque copy: the loader's per-phase address arithmetic stays inside the phase (not hoisted
// across the layer loop, where it would hold registers through the attention).
__device__ __forceinline__ int opaque(int x) {
  int y;
  asm volatile("mov.b32 %0, %1;" : "=r"(y) : "r"(x));
  return y;
}
// A loader thread's activation vectors: one vector position of every other page of the batch
// (vector k: page 2 k).
constexpr int kActPagesMax = 16;
struct ActPageVectors {
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t(2 * k) * int64_t(kActPageWords);
  }
};
// Pages [p0, p1) of the unit's split (slot = page - first), all polled in one round: thread t < 2
// kActVecs takes vector t % kActVecs (row n, 16-byte vector vec of the row's page words) of pages
// p0 + t / kActVecs + 2 k.
__device__ __forceinline__ void load_activations(Args const &a, uint8_t *smem, int tid_, int layer,
                                                 int gemm, int first, int p0_, int p1,
                                                 uint32_t generation) {
  int const tid = opaque(tid_), p0 = opaque(p0_);
  uint8_t *const arena = own_arena(a);
  uint32_t const tag = act_tag(generation, layer, gemm);
  static_assert(2 * kActVecs <= kConsumers && kActPagesMax % 2 == 0);
  if (tid < 2 * kActVecs) {
    int const r = tid % kActVecs, half = tid / kActVecs, n = r >> 4, vec = r & 15;
    uint32_t pending = 0; // bit k: page p0 + half + 2 k not yet stored
#pragma unroll
    for (int k = 0; k < kActPagesMax / 2; ++k)
      if (half + 2 * k < p1 - p0)
        pending |= 1u << k;
    uint8_t const *const base = arena + act_word(gemm, p0 + half, n, 2 * vec);
    int const slot = p0 - first + half;
    uint8_t *const dst = act_slot(smem, slot) + sw128(n, vec >> 1) + 8 * (vec & 1);
    uint8_t *const panel = act_panel(smem, slot) + n * 16 + (vec >> 2);
    uint4 w[kActPagesMax / 2];
#pragma unroll
    for (int k = 0; k < kActPagesMax / 2; ++k)
      w[k] = make_uint4(0, 0, 0, 0);
    while (pending != 0) {
      load_ll_pending<ActPageVectors, true>(w, base, pending,
                                            std::make_integer_sequence<int, kActPagesMax / 2>{});
#pragma unroll
      for (int k = 0; k < kActPagesMax / 2; ++k)
        if (((pending >> k) & 1) && ((w[k].y ^ tag) & kActTagMask) == 0 &&
            ((w[k].w ^ tag) & kActTagMask) == 0) {
          *reinterpret_cast<uint2 *>(dst + 2 * k * kActSlotBytes) = make_uint2(w[k].x, w[k].z);
          if ((vec & 3) == 0)
            panel[2 * k * 512] = uint8_t(w[k].y >> 24);
          pending &= ~(1u << k);
        }
    }
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
}

// Issuer i (consumer warp i, one elected lane) of kIssuers: the MMAs of its pages i, i + kIssuers,
// .. of [p0, p1) of the unit's split (their activation pages are in their slots; the split's first
// page of the issuer initializes its chains); ga is the call's running page count of the weight
// ring, gt its running count of TMEM pages. The split's first kWSlots pages are read from TMEM slot
// (gt + index) % kWSlots (the MMAs' completion frees the slot); its later pages from their smem
// ring slot (ga + index) % kSlotsA once the stage thread handed them over (kBarDirect + 8 d, phase
// gd: the call's GEMM phases with direct pages so far; the issuer copies the panel to TMEM ahead of
// the MMAs; their completion frees the smem slot). The phase's last batch commits the done barrier.
__device__ void issue_gemm(Call const &c, uint8_t *smem, uint32_t tmem, int first, int p0, int p1,
                           bool done, int &ga, int &gt, int &gd, int issuer) {
  uint32_t const tfull = smem_address(smem + kBarTFull), tempty = smem_address(smem + kBarTEmpty);
  uint32_t const direct = smem_address(smem + kBarDirect), empty = smem_address(smem + kBarEmptyA);
  // the issuer's first page (index in the split of the issuer's parity), its TMEM slot and phase;
  // the slot, the activation page's descriptors and scale columns advance by kIssuers pages
  int const page0 = p0 + ((first + issuer - p0) & (kIssuers - 1));
  int const tlast = min(p1, first + kWSlots); // the batch's TMEM pages end here
  int const g0 = gt + (page0 - first);
  int t = g0 % kWSlots;
  uint32_t parity = uint32_t(g0 / kWSlots) & 1u;
  int const sb0 = page0 - first;
  uint64_t bd = value_desc(act_slot(smem, sb0)), pd = scale_desc(act_panel(smem, sb0));
  uint32_t sfb = tmem + kSfB + 4 * sb0;
  uint32_t const acc = tmem + kAcc + kAccStride * kChainsPerIssuer * issuer;
  static_assert(kActSlotBytes % 16 == 0 && 512 % 16 == 0 && kIssuers <= kWSlots &&
                (kIssuers & (kIssuers - 1)) == 0);
  int page = page0;
#pragma unroll 1
  for (; page < tlast; page += kIssuers) {
    wait_bar(tfull + 8 * t, parity);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // the page's activation scale panel to TMEM (the copy -> MMA pair of this thread is pipelined)
    copy_scales(sfb, pd);
    uint32_t const ad = tmem + kWa + 32 * t, sfa = tmem + kSfA + 4 * t;
    bool const accumulate = page >= first + kIssuers;
    // K32 chunk kk accumulates into the issuer's chain kk % kChainsPerIssuer (the issuer's first
    // page initializes its chains with its first chunks)
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t const word = uint32_t(kk) << 30;
      mma_mxf8_ts(acc + kAccStride * (kk % kChainsPerIssuer), ad + uint32_t(8 * kk),
                  bd + uint64_t(2 * kk), sfa | word, sfb | word,
                  accumulate || kk >= kChainsPerIssuer, uint32_t(kk), c.n0);
    }
    tc_commit(tempty + 8 * t);
    bd += kIssuers * (kActSlotBytes >> 4);
    pd += kIssuers * (512 >> 4);
    sfb += 4 * kIssuers;
    t += kIssuers;
    if (t >= kWSlots) {
      t -= kWSlots;
      parity ^= 1u;
    }
  }
#pragma unroll 1
  for (; page < p1; page += kIssuers) {
    int const ring = ga + (page - p0), s = ring % kSlotsA;
    wait_bar(direct + 8 * (page - first - kWSlots), uint32_t(gd) & 1u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // the activation and weight scale panels to TMEM, then the MMAs read A from the smem slot (copy
    // -> MMA pipelined)
    uint8_t *const slot = slot_a(smem, s);
    uint32_t const sfa = tmem + kSfD + 4 * (page - first - kWSlots);
    copy_scales(sfb, pd);
    copy_scales(sfa, scale_desc(slot + 16384));
    uint64_t const ad = value_desc(slot);
    bool const accumulate = page >= first + kIssuers;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t const word = uint32_t(kk) << 30;
      mma_mxf8(acc + kAccStride * (kk % kChainsPerIssuer), ad + uint64_t(2 * kk),
               bd + uint64_t(2 * kk), sfa | word, sfb | word, accumulate || kk >= kChainsPerIssuer,
               uint32_t(kk), c.n0);
    }
    tc_commit(empty + 8 * s);
    bd += kIssuers * (kActSlotBytes >> 4);
    pd += kIssuers * (512 >> 4);
    sfb += 4 * kIssuers;
  }
  gt += max(0, tlast - p0);
  ga += p1 - p0;
  if (done && p1 - first > kWSlots)
    ++gd;
  if (done)
    tc_commit(smem_address(smem + kBarDone));
}

// The tag of a GEMM phase's partial LL words: unique per call, layer and GEMM.
// (The low five bits are layer * 4 + gemm + 1, never zero: no generation, wrapped or not, gives the
// zeroed arena's 0.)
__device__ __forceinline__ uint32_t partial_tag(uint32_t generation, int layer, int gemm) {
  static_assert(LAYERS * 4 < 32);
  return (generation << 5) | uint32_t(layer * 4 + gemm + 1);
}

// All consumer warps: the unit's accumulator (lane m = output row m of the tile) to its partial
// [n][128] of LL words (the reducers poll the words; no flag); warps w and w + 4 share TMEM lanes
// 32 (w % 4) .. and take the two halves of the call's N columns. `phase` counts the call's GEMM
// phases (the done barrier's parity); the closing consumer barrier orders the TMEM reads before the
// next MMAs.
__device__ void drain_gemm(Args const &a, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                           int layer, int gemm, int u, int phase, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, m = 32 * (warp & 3) + (tid & 31);
  wait_bar(smem_address(smem + kBarDone), phase & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // the phase's MMAs and scale copies (async-proxy reads of the activation slots and panels) are
  // complete: ordered before the generic writes that refill those bytes (the next GEMM's
  // activations, the attention's Q)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  uint32_t const tag = partial_tag(generation, layer, gemm);
  uint8_t *const words =
      arena + kPartials + size_t(gemm & 1) * kPartialBuffer + (size_t(u) * NCAP * 128 + m) * 8;
  uint32_t const lane_base = tmem + (uint32_t(warp & 3) << 21) + kAcc;
  // the four chains' FP32 values summed in chain order
  static_assert(kAccChains == 4 && NCAP <= 32);
  int const half = c.n0 >> 1, col = half * (warp >> 2);
  if (col >= c.rows) {
    // the call's padding rows only: nothing a reducer reads
  } else if (half == 16) {
    float v[4][16];
    load_acc16x4(lane_base + col, kAccStride, v);
#pragma unroll
    for (int i = 0; i < 16; ++i)
      store_ll2_gpu(words + size_t(col + i) * 128 * 8,
                    __float_as_uint(((v[0][i] + v[1][i]) + v[2][i]) + v[3][i]), tag);
  } else {
    float v[4][8];
    load_acc8x4(lane_base + col, kAccStride, v);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (col + i < c.rows) // (the padding rows' columns: nothing a reducer reads)
        store_ll2_gpu(words + size_t(col + i) * 128 * 8,
                      __float_as_uint(((v[0][i] + v[1][i]) + v[2][i]) + v[3][i]), tag);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
}

// The LL words of unit `unit` of GEMM `gemm` (its parity's buffer), row n, columns c .. c + 3 (two
// 16-byte vectors).
__device__ __forceinline__ uint8_t const *partial_words(uint8_t const *arena, int gemm, int unit,
                                                        int n, int c) {
  return arena + kPartials + size_t(gemm & 1) * kPartialBuffer +
         ((size_t(unit) * NCAP + n) * 128 + c) * 8;
}

// The FP32 sum over the splits (fixed split order) of row n, columns 4 j .. 4 j + 3 of a tile, from
// the polled LL vectors w[2 s + h] (split s, columns 4 j + 2 h ..).
template <int kSplits> __device__ __forceinline__ float4 sum_splits(uint4 const *w) {
  float4 sum = make_float4(__uint_as_float(w[0].x), __uint_as_float(w[0].z),
                           __uint_as_float(w[1].x), __uint_as_float(w[1].z));
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    sum.x += __uint_as_float(w[2 * s].x);
    sum.y += __uint_as_float(w[2 * s].z);
    sum.z += __uint_as_float(w[2 * s + 1].x);
    sum.w += __uint_as_float(w[2 * s + 1].z);
  }
  return sum;
}
// The partial vectors of a row of one tile: vector 2 s + h (s < kSplits) is split s, columns + 2 h;
// then (k >= 2 kSplits) the same for row + kRowStep.
template <int kSplits, int kRowStep = 0> struct SplitVectors {
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t((k % (2 * kSplits)) >> 1) * NCAP * 128 * 8 +
           int64_t(k / (2 * kSplits)) * kRowStep * 128 * 8 + 16 * (k & 1);
  }
};
// A push item's partial vectors: vector 2 s + h (s < kSplits) is split s, columns + 64 h (two
// column pairs 64 apart, so a warp's lanes read 512 contiguous bytes per vector); then (k >= 2
// kSplits) the same for row + kRowStep.
template <int kSplits, int kRowStep = 0> struct SplitPairs {
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t((k % (2 * kSplits)) >> 1) * NCAP * 128 * 8 +
           int64_t(k / (2 * kSplits)) * kRowStep * 128 * 8 + (k & 1) * 64 * 8;
  }
};
// The same once every split's words of tile `tile` carry `tag` (all loads in flight per polling
// round).
template <int kSplits>
__device__ __forceinline__ float4 reduce4(uint8_t const *arena, int gemm, int tile, int n, int j,
                                          uint32_t tag) {
  uint4 w[2 * kSplits];
  poll_ll<2 * kSplits, SplitVectors<kSplits>, 0, true>(
      w, partial_words(arena, gemm, tile * kSplits, n, 4 * j), tag);
  return sum_splits<kSplits>(w);
}

// The FP32 split sum of row n, column pairs 2 j and 64 + 2 j of a tile (x, y: columns 2 j, 2 j + 1;
// z, w: 64 + 2 j, 65 + 2 j): every lane's vector of a split is one of 32 contiguous 16-byte vectors
// of the warp.
template <int kSplits>
__device__ __forceinline__ float4 reduce_pairs(uint8_t const *arena, int gemm, int tile, int n,
                                               int j, uint32_t tag) {
  uint4 w[2 * kSplits];
  poll_ll<2 * kSplits, SplitPairs<kSplits>, 0, true>(
      w, partial_words(arena, gemm, tile * kSplits, n, 2 * j), tag);
  return sum_splits<kSplits>(w);
}

// The rows [first, last) a split reduces of its tile.
__device__ __forceinline__ void split_rows(Call const &c, int gemm, int split, int &first,
                                           int &last) {
  int const splits = gemm_splits(gemm), per = (c.rows + splits - 1) / splits;
  first = min(c.rows, split * per);
  last = min(c.rows, first + per);
}

} // namespace
} // namespace DRAFT_NS::kernels
