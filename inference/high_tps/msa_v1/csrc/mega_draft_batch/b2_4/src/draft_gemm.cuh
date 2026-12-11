#pragma once
// The GEMM machinery of the multi-request draft backbone: every GEMM phase (layer, gemm) gives each
// CTA one unit (tile, K split); the producer warps stream its weight pages (never waiting on
// activations) and, once the phase's input is published, its activation pages; consumer warps 0-3
// issue the MMAs (whole pages each, the weight pages from TMEM); warps 0-3 drain the FP32
// accumulator into the unit's partial in the arena.

#include "include/sm100/common/device.cuh"

namespace DRAFT_NS::kernels {
namespace {

// The call: B requests, R = 7 B rows, N = R rounded up to 16 rows (two MMA parts above 128).
struct Call {
  int requests, rows, n, parts, n0, n1;
};
__device__ __forceinline__ Call call_of(Args const &a) {
  Call c;
  c.requests = a.requests;
  c.rows = ROWS * a.requests;
  c.n = (c.rows + 15) / 16 * 16;
  c.parts = c.n > 128 ? 2 : 1;
  c.n0 = c.n > 128 ? 128 : c.n;
  c.n1 = c.n - c.n0;
  return c;
}

__device__ __forceinline__ uint8_t *slot_a(uint8_t *smem, int s) {
  return smem + kRingA + s * kSlotABytes;
}
__device__ __forceinline__ uint8_t *slot_o(uint8_t *smem, int i) {
  return smem + kOverflow + i * kSlotABytes;
}
// The overflow slot of page `rel` (index in the unit) of a GEMM, or -1: the ring's slots hold every
// other page.
__device__ __forceinline__ int overflow_slot(int gemm, int rel) {
  return gemm == kGateUp && rel >= kSlotsA && rel < kSlotsA + kSlotsO ? rel - kSlotsA : -1;
}
__device__ __forceinline__ uint8_t *slot_b(uint8_t *smem, int s) {
  return smem +
         (s < kSlotsBLow ? kRingB + s * kSlotBBytes : kRingBHigh + (s - kSlotsBLow) * kSlotBBytes);
}

// ----- arena words -----
__device__ __forceinline__ uint32_t *counter(uint8_t *arena, int layer, int phase) {
  return line(arena, kCounters, layer * kPhases + phase);
}
// The per-split counter of the o_proj (kind 0: the combine) or down (kind 1: the gate_up epilogue)
// input of a layer.
constexpr int kSplitCtas = kGrid / 3;
static_assert(gemm_splits(kO) == 3 && gemm_splits(kDown) == 3 && gemm_splits(kGateUp) == 3 &&
              kGrid % 3 == 0 && kSplitCtas % 8 == 0);
__device__ __forceinline__ uint32_t *split_counter(uint8_t *arena, int layer, int kind, int split) {
  return reinterpret_cast<uint32_t *>(arena + kSplitCounters +
                                      size_t((layer * 2 + kind) * 3 + split) * kSplitCounterStride);
}
// The counter a GEMM phase's input completes (the qkv input of layer 0 is the embedding norm, row
// LAYERS), and the count of a call's arrivals at it.
__device__ __forceinline__ uint32_t *input_counter(uint8_t *arena, int layer, int gemm, int split) {
  switch (gemm) {
  case kQkv:
    return layer == 0 ? counter(arena, LAYERS, kPhNorm2) : counter(arena, layer - 1, kPhNorm2);
  case kO:
    return split_counter(arena, layer, 0, split);
  case kGateUp:
    return counter(arena, layer, kPhNorm1);
  default:
    return split_counter(arena, layer, 1, split);
  }
}
__host__ __device__ constexpr uint32_t input_arrivals(int gemm) {
  return gemm == kO || gemm == kDown ? uint32_t(kSplitCtas) : uint32_t(kGrid);
}
__device__ __forceinline__ uint32_t *unit_flag(uint8_t *arena, int layer, int gemm, int unit) {
  return line(arena, kUnitFlags, (layer * 4 + gemm) * kGrid + unit);
}
__device__ __forceinline__ uint32_t *item_flag(uint8_t *arena, int layer, int request,
                                               int segment) {
  return line(arena, kItemFlags, (layer * BCAP + request) * ASEGS + segment);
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

// The K pages [first, last) of split s of a GEMM.
__device__ __forceinline__ int split_first(int gemm, int s) {
  return s * gemm_pages(gemm) / gemm_splits(gemm);
}
// A GEMM unit's (tile, split) of CTA u: qkv / gate_up tile-major (u = splits tile + split); o_proj
// / down split-major (u = kSplitCtas split + tile). The partials are two buffers by GEMM parity
// (qkv / gate_up, o / down): every rewrite of a buffer and every poll of the new values is ordered
// after the previous values' zero-backs by the norm phase between them (kPhNorm1 / kPhNorm2, which
// needs every CTA's push).
__device__ __forceinline__ bool split_major(int gemm) { return gemm == kO || gemm == kDown; }
__device__ __forceinline__ int unit_tile(int gemm, int u) {
  return split_major(gemm) ? u % kSplitCtas : u / gemm_splits(gemm);
}
__device__ __forceinline__ int unit_split(int gemm, int u) {
  return split_major(gemm) ? u / kSplitCtas : u % gemm_splits(gemm);
}
__device__ __forceinline__ int unit_of(int gemm, int tile, int split) {
  return split_major(gemm) ? kSplitCtas * split + tile : gemm_splits(gemm) * tile + split;
}

// The weight row of row m of a tile (gate_up: 64 gate rows, then the matching 64 up rows).
__device__ __forceinline__ int weight_row(int gemm, int tile, int m) {
  return gemm == kGateUp ? (m < 64 ? 64 * tile + m : INTER + 64 * tile + m - 64) : 128 * tile + m;
}
__device__ __forceinline__ uint8_t const *weight_sf(LayerArgs const &l, int gemm) {
  return gemm == kQkv ? l.qkv_sf : gemm == kO ? l.o_sf : gemm == kGateUp ? l.gate_up_sf : l.down_sf;
}

// ----- producers -----
// Warp 0 lane 0: every weight page of the call, in consumption order.
// A refill for a later GEMM phase (the slot's previous page belongs to an earlier phase: the
// running GEMM is not waiting for it) is paced kRefillPace cycles after the previous one, so the
// ring's refill does not land as one burst on the epilogue phases that run meanwhile (down's too:
// their refill otherwise lands on gate_up's streaming pages); pages of the running GEMM go at once,
// and so do qkv's (held until the down GEMM drained: short slack).
constexpr long long kRefillPace = 1000;
// o_proj's and gate_up's refills (needed an attention + combine, or an o_proj GEMM + push + norm
// later) spread wider.
constexpr long long kRefillPaceLong = 1000, kRefillPaceGateUp = 800;
// down's ring fill overlaps the gate_up GEMM's in-GEMM pages (6 with the overflow slots, not 9): a
// tighter pace
constexpr long long kRefillPaceDown = 650;
// gate_up's pages [0, kEarlyGateUp) of the unit stream during the attention and combine, at a slow
// pace (the TMEM ring holds them with the o_proj pages)
constexpr int kEarlyGateUp = 6;
constexpr long long kPaceEarlyGateUp = 1500;
static_assert(kEarlyGateUp <= kSlotsA);
__device__ __forceinline__ long long clock_cycles() {
  long long t;
  asm volatile("mov.u64 %0, %clock64;" : "=l"(t));
  return t;
}
__device__ void produce_weights(KernelArgs const &k, uint8_t *smem, int u) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  int ga = 0;
  long long last_paced = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const tile = unit_tile(gemm, u), split = unit_split(gemm, u),
                first = split_first(gemm, split);
      CUtensorMap const *map = &k.maps.map[kMapA + layer * 4 + gemm];
      if (gemm == kQkv && layer > 0)
        wait_bar(smem_address(smem + kBarDownDone), uint32_t(layer - 1) & 1u);
      if (gemm == kO)
        wait_bar(smem_address(smem + kBarQkvEpi), uint32_t(layer) & 1u);
      if (gemm == kDown)
        wait_bar(smem_address(smem + kBarNorm1), uint32_t(layer) & 1u);
#pragma unroll 1
      for (int page = first; page < split_first(gemm, split + 1); ++page) {
        int const rel = page - first, o = overflow_slot(gemm, rel);
        // gate_up's first pages trickle in behind the o_proj pages (the TMEM ring holds both
        // through the attention); the others wait for the CTA's o_proj GEMM to drain
        if (gemm == kGateUp && rel == kEarlyGateUp)
          wait_bar(smem_address(smem + kBarCombined), uint32_t(layer) & 1u);
        // short sleeps, not a spin: this thread shares its SM sub-partition's issue slots with
        // consumer warps (one of them the MMA issuer)
        long long const pace = gemm == kO ? kRefillPaceLong
                               : gemm == kGateUp
                                   ? (rel < kEarlyGateUp ? kPaceEarlyGateUp : kRefillPaceGateUp)
                               : gemm == kQkv ? kRefillPace / 2
                                              : kRefillPaceDown;
        if (o >= 0) {
          // an overflow slot (not a ring slot: ga does not advance), once the CTA's attention of
          // the layer left the scratch
          if (o == 0)
            wait_bar(smem_address(smem + kBarScratchFree), uint32_t(layer) & 1u);
          while (clock_cycles() - last_paced < pace)
            __nanosleep(32);
          last_paced = clock_cycles();
          uint32_t const full_o = smem_address(smem + kBarFullO + 8 * o);
          expect_bytes(full_o, 16384);
          tma_load_5d(slot_o(smem, o), map, 0, 0, 0, tile, page, full_o);
          continue;
        }
        int const s = ga % kSlotsA, use = ga / kSlotsA;
        ++ga;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        while (clock_cycles() - last_paced < pace)
          __nanosleep(32);
        last_paced = clock_cycles();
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

// Warp 1: the weight scale panel of every weight page (row-major checkpoint scales; the unit's rows
// are loaded into registers per page group of four, all loads in flight before the slots are waited
// on). The TMEM page slots are owned by the MMA threads: MMA thread x (the owner of the pages p
// with p % kMmaThreads == x) uses slots 2 x and 2 x + 1 alternately, so every use of a slot is
// consumed by the same thread, which waits for each of the slot's fills in order (no wait depends
// on the arrival order of fills consumed by another thread). `count` is the owner's running count
// of TMEM ring pages in the call; its use of the slot is count / 2.
static_assert(kSlotsT == 2 * kMmaThreads);
__device__ __forceinline__ int tmem_slot(int owner, int count) { return 2 * owner + (count & 1); }
// the producers' per-owner counts modulo 4 (all a slot choice and its parity need), 2 bits per
// owner in one register
__device__ __forceinline__ int ring_count(uint32_t ring, int owner) {
  return int(ring >> (2 * owner)) & 3;
}
__device__ __forceinline__ uint32_t ring_bump(uint32_t ring, int owner) {
  return (ring & ~(3u << (2 * owner))) |
         (uint32_t((ring_count(ring, owner) + 1) & 3) << (2 * owner));
}
__device__ void produce_weight_scales(KernelArgs const &k, uint8_t *smem, uint32_t tmem, int u,
                                      int lane) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  uint32_t const empty_t = smem_address(smem + kBarEmptyT);
  uint64_t const policy = evict_first_policy();
  int ga = 0;
  uint32_t ring = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const tile = unit_tile(gemm, u), split = unit_split(gemm, u);
      int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
      int const stride = gemm_k(gemm) / SB;
      uint8_t const *sf = weight_sf(k.a.layer[layer], gemm);
      // 4-page groups aligned to the row's 16-byte vectors (pages outside [first, last) are loaded
      // and skipped; every GEMM's K / 128 is a multiple of 4, so a group never leaves the row)
      static_assert(gemm_pages(kQkv) % 4 == 0 && gemm_pages(kO) % 4 == 0 &&
                    gemm_pages(kDown) % 4 == 0 && gemm_pages(kGateUp) % 4 == 0);
#pragma unroll 1
      for (int base = first & ~3; base < last; base += 4) {
        uint32_t w[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          uint4 const q =
              ldg_ef(reinterpret_cast<uint4 const *>(
                         sf + size_t(weight_row(gemm, tile, lane + 32 * j)) * stride + 4 * base),
                     policy);
          w[0][j] = q.x;
          w[1][j] = q.y;
          w[2][j] = q.z;
          w[3][j] = q.w;
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
          if (base + p < first)
            continue;
          if (base + p >= last)
            break;
          int const o = overflow_slot(gemm, base + p - first);
          if (o >= 0) {
            // an overflow slot's panel (ga does not advance), once the CTA's attention of the layer
            // left the scratch
            if (o == 0)
              wait_bar(smem_address(smem + kBarScratchFree), uint32_t(layer) & 1u);
            // the panel's bytes were read by the attention's MMAs and the previous layer's
            // tcgen05.cp (async proxy), complete before the scratch-free arrival: ordered before
            // this warp's generic panel writes
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            uint8_t *panel = slot_o(smem, o) + 16384;
            write_panel(panel, lane, w[p]);
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (elect_one()) {
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              copy_scales(tmem + kSfO + 4 * o, scale_desc(panel));
              tc_commit(smem_address(smem + kBarFullO + 8 * o));
            }
            __syncwarp();
            continue;
          }
          int const owner = (base + p - first) % kMmaThreads;
          int const s = ga % kSlotsA, use = ga / kSlotsA,
                    t = tmem_slot(owner, ring_count(ring, owner));
          int const use_t = ring_count(ring, owner) >> 1;
          ++ga;
          ring = ring_bump(ring, owner);
          wait_bar(empty + 8 * s, (use & 1) ^ 1);
          // the slot's previous scale panel was read by tcgen05.cp (async proxy), complete per the
          // wait above: ordered before this warp's generic panel writes
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          uint8_t *panel = slot_a(smem, s) + 16384;
          write_panel(panel, lane, w[p]);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          // the page's scales go with its TMEM page slot: once that slot's previous page's MMAs
          // retired
          wait_bar(empty_t + 8 * t, (use_t & 1) ^ 1);
          if (elect_one()) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            copy_scales(tmem + kSfT + 4 * t, scale_desc(panel));
            tc_commit(full + 8 * s);
          }
          __syncwarp();
        }
      }
    }
}

// Warp 3 (one elected lane): every ring page, in the ring's order, from its shared-memory slot into
// the next TMEM page slot once both are ready (the page and its scale panel landed; the TMEM slot's
// previous page's MMAs retired), then the shared-memory slot is free again (the copies' commit) and
// the TMEM slot full.
__device__ void stage_weights(uint8_t *smem, uint32_t tmem, int u) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  uint32_t const full_t = smem_address(smem + kBarFullT), empty_t = smem_address(smem + kBarEmptyT);
  int ga = 0;
  uint32_t ring = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const split = unit_split(gemm, u), first = split_first(gemm, split);
#pragma unroll 1
      for (int page = first; page < split_first(gemm, split + 1); ++page) {
        if (overflow_slot(gemm, page - first) >= 0)
          continue;
        int const owner = (page - first) % kMmaThreads;
        int const s = ga % kSlotsA, t = tmem_slot(owner, ring_count(ring, owner)),
                  use_t = ring_count(ring, owner) >> 1;
        ring = ring_bump(ring, owner);
        wait_bar(empty_t + 8 * t, (use_t & 1) ^ 1);
        wait_bar(full + 8 * s, (ga / kSlotsA) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        uint64_t const d = value_desc(slot_a(smem, s));
#pragma unroll
        for (int kk = 0; kk < kAccChains; ++kk)
          copy_chunk(tmem + kW + 32 * t + 8 * kk, d + uint64_t(2 * kk));
        tc_commit(empty + 8 * s);
        tc_commit(full_t + 8 * t);
        ++ga;
      }
    }
  // producer tail: every TMEM slot's last release (its owner's tcgen05.commit) has landed before
  // this thread exits
#pragma unroll 1
  for (int owner = 0; owner < kMmaThreads; ++owner)
#pragma unroll 1
    for (int i = 0; i < 2; ++i) {
      int const t = tmem_slot(owner, ring_count(ring, owner)), use_t = ring_count(ring, owner) >> 1;
      ring = ring_bump(ring, owner);
      wait_bar(empty_t + 8 * t, (use_t & 1) ^ 1);
    }
}

// Warp 2 lane 0: each GEMM phase's activation pages once its input is published. The quantizers
// write every K128 page as the image of an activation-ring slot (the E4M3 rows [NCAP][128 B] in
// the MMA operand's 128-byte swizzle, then the page's scale panel [512]), so one bulk copy of
// kActPage bytes fills the slot; the MMA thread moves the panel to TMEM.
__device__ void produce_activations(KernelArgs const &k, Call const &c, uint8_t *smem, int u,
                                    uint32_t generation) {
  uint32_t const full = smem_address(smem + kBarFullB), empty = smem_address(smem + kBarEmptyB);
  uint8_t *const arena = own_arena(k.a);
  int gb = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const split = unit_split(gemm, u);
      wait_bar(smem_address(smem + kBarArrived), uint32_t(layer * 4 + gemm) & 1u);
      wait_gpu(input_counter(arena, layer, gemm, split), input_arrivals(gemm) * generation);
      uint8_t const *pages = arena + act_offset(gemm);
#pragma unroll 1
      for (int page = split_first(gemm, split); page < split_first(gemm, split + 1); ++page, ++gb) {
        int const s = gb % kSlotsB, use = gb / kSlotsB;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        // the page's rows (already in the slot's swizzled image; rows past the call's are stale and
        // feed only the accumulator's padding columns, which no drain stores) and its scale panel:
        // one bulk copy
        expect_bytes(full + 8 * s, uint32_t(kActPage));
        bulk_load(slot_b(smem, s), pages + size_t(page) * kActPageStride, uint32_t(kActPage),
                  full + 8 * s);
      }
    }
  // producer tail: every activation slot's last release (an MMA thread's tcgen05.commit) has landed
  // before this thread exits
#pragma unroll 1
  for (int i = 0; i < kSlotsB; ++i, ++gb)
    wait_bar(empty + 8 * (gb % kSlotsB), ((gb / kSlotsB) & 1) ^ 1);
}

// ----- consumers -----
// Consumer warps 0-3 (one elected lane each): the unit's MMAs of one GEMM phase, warp `par` those
// of the pages p with p % kMmaThreads == par (each MMA thread's per-instruction issue cost then
// covers a quarter of the pages), all into its own accumulator chain; ring pages are read from
// their TMEM page slot (A operand in TMEM), overflow pages from shared memory. gb is the call's
// running count of activation pages (every page advances it in every thread); `ring` the thread's
// running count of its TMEM ring pages (slot tmem_slot(par, ring), use ring / 2).
__device__ void issue_gemm(Call const &c, uint8_t *smem, uint32_t tmem, int gemm, int u, int &gb,
                           int layer, int par, int &ring) {
  uint32_t const full_t = smem_address(smem + kBarFullT), empty_t = smem_address(smem + kBarEmptyT);
  uint32_t const full_b = smem_address(smem + kBarFullB), empty_b = smem_address(smem + kBarEmptyB);
  int const split = unit_split(gemm, u);
  int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
  uint32_t const chain = tmem + kAcc + kAccStride * uint32_t(par);
#pragma unroll 1
  for (int page = first; page < last; ++page, ++gb) {
    int const o = overflow_slot(
        gemm, page - first); // an overflow slot (one phase per layer) or the TMEM ring's next
    int const sb = gb % kSlotsB;
    if ((page - first) % kMmaThreads != par)
      continue;
    int const t = tmem_slot(par, ring),
              use_t = ring >> 1; // this thread's TMEM slot (ring pages only)
    if (o < 0)
      ++ring;
    if (o >= 0)
      wait_bar(smem_address(smem + kBarFullO + 8 * o), uint32_t(layer) & 1u);
    else
      wait_bar(full_t + 8 * t, use_t & 1);
    wait_bar(full_b + 8 * sb, (gb / kSlotsB) & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // the page's activation scale panels to TMEM (the columns' previous panel fed the MMAs of the
    // slot's previous page, which retired before the slot was refilled: their commit on the slot's
    // empty barrier gated the producer's copy that the full wait above observed; the copy -> MMA
    // pair of one thread is pipelined)
    for (int q = 0; q < c.parts; ++q)
      copy_scales(tmem + kSfB + 4 * (kParts * sb + q),
                  scale_desc(slot_b(smem, sb) + NCAP * 128 + q * 512));
    uint64_t const bd = value_desc(slot_b(smem, sb));
    uint32_t const sfb = tmem + kSfB + 4 * kParts * sb;
    // the thread's first page's first chunk initializes its chain
    if (o >= 0) {
      uint64_t const ad = value_desc(slot_o(smem, o));
#pragma unroll
      for (int kk = 0; kk < kChunks; ++kk) {
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8(chain, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), (tmem + kSfO + 4 * o) | word,
                 sfb | word, page - first >= kMmaThreads || kk > 0, uint32_t(kk), c.n0);
      }
    } else {
#pragma unroll
      for (int kk = 0; kk < kChunks; ++kk) {
        uint32_t const word = uint32_t(kk) << 30;
        mma_mxf8_ta(chain, tmem + kW + 32 * t + 8 * kk, bd + uint64_t(2 * kk),
                    (tmem + kSfT + 4 * t) | word, sfb | word, page - first >= kMmaThreads || kk > 0,
                    uint32_t(kk), c.n0);
      }
      tc_commit(empty_t + 8 * t);
    }
    tc_commit(empty_b + 8 * sb);
  }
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
// [n][64] of paired self-validating elements {feature 2 p, feature 2 p + 1} (only the call's rows:
// padding columns feed no reducer; the reducers poll the elements and zero them back); warps w and
// w + 4 share TMEM lanes 32 (w % 4) .. and take the two halves of the call's N columns, and a lane
// pair (m, m ^ 1) exchanges its values: the even lane stores the first half of the warp's columns,
// the odd lane the second. `phase` counts the call's GEMM phases (the done barrier's parity). The
// TMEM reads are fenced here; the next consumer barrier (every phase that follows a drain passes
// one before the MMA threads issue further MMAs) orders them before the next MMAs.
constexpr int64_t kUnitBytes =
    int64_t(NCAP) * 64 * 8; // a unit's partial: [NCAP rows][64 feature pairs]
static_assert(2 * size_t(kGrid) * kUnitBytes <=
              kQ - kPartials); // two buffers: GEMM parity (qkv / gate_up, o / down)
__device__ void drain_gemm(Args const &a, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                           int layer, int gemm, int u, int phase, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, m = 32 * (warp & 3) + (tid & 31);
  bool const odd = (m & 1) != 0;
  wait_bar(smem_address(smem + kBarDone), phase & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // the phase's MMAs and scale copies (async-proxy reads of the activation slots, the overflow
  // pages and panels) are complete: ordered before the generic writes that reuse those bytes (the
  // attention's Q, the K / V prefetch)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  uint8_t *const elems =
      arena + kPartials + size_t((gemm & 1) * kGrid + u) * kUnitBytes + size_t(m >> 1) * 8;
  uint32_t const lane_base = tmem + (uint32_t(warp & 3) << 21) + kAcc;
  // the four chains' FP32 values (one per MMA thread) summed in chain order
  static_assert(kAccChains == 4 && NCAP <= 32);
  int const half = c.n0 >> 1, col = half * (warp >> 2);
  // step i: the even lane stores column i, the odd lane column i + half / 2 (every lane stores at
  // every step)
  if (half == 16) {
    float v[4][16];
    load_acc16x4(lane_base + col, kAccStride, v);
    uint32_t e[16];
#pragma unroll
    for (int i = 0; i < 16; ++i)
      e[i] = sv_encode(((v[0][i] + v[1][i]) + v[2][i]) + v[3][i]);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      uint32_t const partner = __shfl_xor_sync(0xffffffffu, odd ? e[i] : e[i + 8], 1);
      int const r = odd ? i + 8 : i;
      if (col + r < c.rows)
        store_sv(elems + size_t(col + r) * 64 * 8, odd ? partner : e[i], odd ? e[i + 8] : partner);
    }
  } else {
    float v[4][8];
    load_acc8x4(lane_base + col, kAccStride, v);
    uint32_t e[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      e[i] = sv_encode(((v[0][i] + v[1][i]) + v[2][i]) + v[3][i]);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      uint32_t const partner = __shfl_xor_sync(0xffffffffu, odd ? e[i] : e[i + 4], 1);
      int const r = odd ? i + 4 : i;
      if (col + r < c.rows)
        store_sv(elems + size_t(col + r) * 64 * 8, odd ? partner : e[i], odd ? e[i + 4] : partner);
    }
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

// The partial element of unit `unit`, row n, feature pair p.
__device__ __forceinline__ uint8_t *partial_elems(uint8_t *arena, int unit, int n, int p) {
  return arena + kPartials + size_t(unit) * kUnitBytes + (size_t(n) * 64 + p) * 8;
}
// A tile's split elements of one row: element 2 s + h (s < kSplits) is split s, feature pair + 32
// h; then (k >= 2 kSplits) the same for row + kRowStep.
template <int kSplits, int kRowStep = 0> struct SplitPairs {
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t((k % (2 * kSplits)) >> 1) * kUnitBytes +
           int64_t(k / (2 * kSplits)) * kRowStep * 64 * 8 + (k & 1) * 32 * 8;
  }
};
// The FP32 split sum (fixed split order) of row n, features 2 j, 2 j + 1, 64 + 2 j, 65 + 2 j of a
// tile (x, y, z, w), from the polled elements w[2 s + h] (split s, feature pair j + 32 h).
template <int kSplits> __device__ __forceinline__ float4 sum_split_pairs(uint2 const *w) {
  float4 sum =
      make_float4(sv_decode(w[0].x), sv_decode(w[0].y), sv_decode(w[1].x), sv_decode(w[1].y));
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    sum.x += sv_decode(w[2 * s].x);
    sum.y += sv_decode(w[2 * s].y);
    sum.z += sv_decode(w[2 * s + 1].x);
    sum.w += sv_decode(w[2 * s + 1].y);
  }
  return sum;
}
// The same once every split's elements of tile `tile` are valid (all loads in flight per polling
// round).
template <int kSplits>
__device__ __forceinline__ float4 reduce_pairs(uint8_t *arena, int tile, int n, int j) {
  uint2 w[2 * kSplits];
  poll_sv<2 * kSplits, SplitPairs<kSplits>>(w, partial_elems(arena, tile * kSplits, n, j));
  return sum_split_pairs<kSplits>(w);
}
// The zero-back of the elements reduce_pairs consumed.
template <int kSplits>
__device__ __forceinline__ void zero_pairs(uint8_t *arena, int tile, int n, int j) {
  zero_sv_all<SplitPairs<kSplits>>(partial_elems(arena, tile * kSplits, n, j),
                                   std::make_integer_sequence<int, 2 * kSplits>{});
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
