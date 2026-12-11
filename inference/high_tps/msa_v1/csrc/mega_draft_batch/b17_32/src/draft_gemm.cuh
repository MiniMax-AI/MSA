#pragma once
// The GEMM machinery of the multi-request draft backbone: every GEMM phase (layer, gemm) gives each
// CTA one unit (tile, K split); the producer warps stream its weight pages (never waiting on
// activations) and, once the phase's input is published, its activation pages; consumer warp 0
// issues the MMAs; warps 0-3 drain the FP32 accumulator into the unit's partial in the arena.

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

// The attention roles of producer warps 2 and 3 (draft_phases.cuh).
__device__ void attention_loads(KernelArgs const &k, Call const &c, uint8_t *smem, int layer,
                                uint32_t generation);
__device__ void attention_mma(Call const &c, uint8_t *smem, uint32_t tmem, int layer);
__device__ __forceinline__ bool attention_range(Control const *ctl, int requests, int &b,
                                                int &first, int &count);

__device__ __forceinline__ uint8_t *slot_a(uint8_t *smem, int s) {
  return smem + kRingA + s * kSlotABytes;
}
__device__ __forceinline__ uint8_t *slot_b(uint8_t *smem, int s) {
  return smem + kRingB + s * kSlotBBytes;
}

// ----- arena words -----
__device__ __forceinline__ uint32_t *counter(uint8_t *arena, int layer, int phase) {
  return line(arena, kCounters, layer * kPhases + phase);
}
// The counter a GEMM phase's input completes: the qkv input of layer 0 is the embedding norm (row
// LAYERS).
__device__ __forceinline__ uint32_t *input_counter(uint8_t *arena, int layer, int gemm) {
  switch (gemm) {
  case kQkv:
    return layer == 0 ? counter(arena, LAYERS, kPhNorm2) : counter(arena, layer - 1, kPhNorm2);
  case kO:
    return counter(arena, layer, kPhComb);
  case kGateUp:
    return counter(arena, layer, kPhNorm1);
  default:
    return counter(arena, layer, kPhAct); // K split s of the down GEMM: kPhAct + s
  }
}
// Every input is complete once every CTA of this rank published its part: the norms' all-gathered
// rows (qkv, gate_up) once each CTA unpacked its rows of the gather inbox; the o / down inputs this
// rank's phases. The TMA then reads them through the async proxy. The down GEMM's K split s waits
// only for the gate_up units that wrote its SwiGLU columns.
__device__ __forceinline__ void wait_input(uint8_t *arena, int layer, int gemm, int split,
                                           uint32_t generation) {
  static_assert(gemm_splits(kDown) == 3 && gemm_pages(kDown) % 3 == 0 && gemm_tiles(kGateUp) == 48);
  if (gemm == kDown)
    wait_gpu(input_counter(arena, layer, gemm) + split * (kLine / 4),
             uint32_t(kGrid / 3) * generation);
  else
    wait_gpu(input_counter(arena, layer, gemm), uint32_t(kGrid) * generation);
  if (gemm == kQkv || gemm == kGateUp)
    asm volatile("fence.proxy.async.global;" ::: "memory");
}
__device__ __forceinline__ uint32_t *unit_flag(uint8_t *arena, int layer, int gemm, int unit) {
  return line(arena, kUnitFlags, (layer * 4 + gemm) * kGrid + unit);
}
__device__ __forceinline__ uint32_t *item_flag(uint8_t *arena, int layer, int item) {
  return line(arena, kItemFlags, layer * kGrid + item);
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
// The K pages of unit u of a GEMM phase, and the unit's pages of the call's GEMM phases before
// (layer, gemm): the running page index of the two rings at the phase's first page.
__device__ __forceinline__ int unit_pages(int gemm, int u) {
  int const split = u % gemm_splits(gemm);
  return split_first(gemm, split + 1) - split_first(gemm, split);
}
__device__ __forceinline__ int pages_before(int layer, int gemm, int u) {
  int per_layer = 0, before = 0;
#pragma unroll
  for (int g = 0; g < 4; ++g) {
    per_layer += unit_pages(g, u);
    before += g < gemm ? unit_pages(g, u) : 0;
  }
  return layer * per_layer + before;
}

// The weight row of row m of a tile (gate_up: 64 gate rows, then the matching 64 up rows).
__device__ __forceinline__ int weight_row(int gemm, int tile, int m) {
  return gemm == kGateUp ? (m < 64 ? 64 * tile + m : INTER + 64 * tile + m - 64) : 128 * tile + m;
}
__device__ __forceinline__ uint8_t const *weight_sf(LayerArgs const &l, int gemm) {
  return gemm == kQkv ? l.qkv_sf : gemm == kO ? l.o_sf : gemm == kGateUp ? l.gate_up_sf : l.down_sf;
}

// ----- producers -----
// Warp 0 lane 0: every weight page of the call, in consumption order. A phase's first kSlotsA pages
// load straight into the ring (their slots free up while the previous phase's MMAs run); its later
// pages go into L2 once those loads are issued, i.e. once the previous phase's last MMAs retired,
// so the L2 fill overlaps the previous phase's epilogue / norm instead of its page stream (the ring
// then refills from L2 during the phase).
__device__ void produce_weights(KernelArgs const &k, uint8_t *smem, int u) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  int ga = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const splits = gemm_splits(gemm), tile = u / splits, split = u % splits;
      CUtensorMap const *map = &k.maps.map[kMapA + layer * 4 + gemm];
      int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
      static_assert(kSlotsA < 5, "every unit has more pages than the ring");
#pragma unroll 1
      for (int page = first; page < last; ++page, ++ga) {
        int const s = ga % kSlotsA, use = ga / kSlotsA;
        if (page == first + kSlotsA) {
#pragma unroll 1
          for (int p = page; p < last; ++p) {
            if (gemm == kGateUp)
              tma_prefetch_5d(map, 0, 0, 0, tile, p);
            else
              tma_prefetch_3d(map, 0, 128 * tile, p);
          }
        }
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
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
// on). The attention takes every TMEM column: a CTA with an attention item (`attention`) copies the
// o_proj panels once its last MMA retired.
__device__ void produce_weight_scales(KernelArgs const &k, uint8_t *smem, uint32_t tmem, int u,
                                      int lane, bool attention) {
  uint32_t const full = smem_address(smem + kBarFullA), empty = smem_address(smem + kBarEmptyA);
  int ga = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const splits = gemm_splits(gemm), tile = u / splits, split = u % splits;
      int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
      int const stride = gemm_k(gemm) / SB;
      uint8_t const *sf = weight_sf(k.a.layer[layer], gemm);
    // the unit's scale bytes of rows lane + 32 j into L2 (one 4-byte word per page per row)
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint8_t const *row = sf + size_t(weight_row(gemm, tile, lane + 32 * j)) * stride;
        prefetch_l2(row + 4 * first);
        if (((uintptr_t(row) + 4 * first) >> 7) != ((uintptr_t(row) + 4 * last - 1) >> 7))
          prefetch_l2(row + 4 * last - 1);
      }
#pragma unroll 1
      for (int base = first; base < last; base += 4) {
        uint32_t w[4][4];
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            w[p][j] = base + p < last
                          ? __ldg(reinterpret_cast<uint32_t const *>(
                                sf + size_t(weight_row(gemm, tile, lane + 32 * j)) * stride +
                                4 * (base + p)))
                          : 0u;
      // one copy of the per-page code: page p sits in slot 0 of w, which shifts down by one per
      // page
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          if (base + p >= last)
            break;
          int const s = ga % kSlotsA, use = ga / kSlotsA;
          ++ga;
          uint32_t const wp[4] = {w[0][0], w[0][1], w[0][2], w[0][3]};
#pragma unroll
          for (int q = 0; q < 3; ++q)
#pragma unroll
            for (int j = 0; j < 4; ++j)
              w[q][j] = w[q + 1][j];
          wait_bar(empty + 8 * s, (use & 1) ^ 1);
          uint8_t *panel = slot_a(smem, s) + 16384;
          // the slot's previous scale panel was read by tcgen05.cp (async proxy), complete per the
          // wait above: ordered before this warp's generic panel writes
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          write_panel(panel, lane, wp);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          if (gemm == kO && attention && base + p == first)
            wait_bar(smem_address(smem + kBarAttnO), layer & 1); // the layer's item (one per layer)
          __syncwarp();
          if (elect_one()) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            copy_scales(tmem + kSfA + 4 * s, scale_desc(panel));
            tc_commit(full + 8 * s);
          }
          __syncwarp();
        }
      }
    }
}

// Warp 2 lane 0: each GEMM phase's activation pages once its input is published; between the qkv
// and the o_proj pages, the attention item's Q / K / V.
__device__ void produce_activations(KernelArgs const &k, Call const &c, uint8_t *smem, int u,
                                    uint32_t generation) {
  uint32_t const full = smem_address(smem + kBarFullB), empty = smem_address(smem + kBarEmptyB);
  uint8_t *const arena = own_arena(k.a);
  int sb = 0;       // the activation ring's slot of the next page
  uint32_t pb = 0u; // and its phase parity
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const split = u % gemm_splits(gemm);
      wait_input(arena, layer, gemm, split, generation);
      CUtensorMap const *map = &k.maps.map[kMapB + gemm];
      // the quantizers wrote the activation scales in panel layout [K / 128][kParts][512]: a page's
      // first c.parts panels ride on the page's barrier as one bulk copy (behind the rows in the
      // slot); the MMA thread moves them to TMEM
      uint8_t const *panels = arena + act_offset(gemm) + size_t(NCAP) * gemm_k(gemm);
      uint32_t const panel_bytes = uint32_t(c.parts) * 512;
#pragma unroll 1
      for (int page = split_first(gemm, split); page < split_first(gemm, split + 1); ++page) {
        int const s = sb;
        wait_bar(empty + 8 * s, pb ^ 1u);
        // the ring position advances per page (no division on the refill path)
        if (++sb == kSlotsB) {
          sb = 0;
          pb ^= 1u;
        }
        expect_bytes(full + 8 * s, uint32_t(c.n) * 128 + panel_bytes);
        tma_load_3d(slot_b(smem, s), map, 0, 0, page, full + 8 * s);
        bulk_load(slot_b(smem, s) + c.n * 128, panels + size_t(page) * kParts * 512, panel_bytes,
                  full + 8 * s);
      }
      if (gemm == kQkv)
        attention_loads(k, c, smem, layer, generation);
    }
  // producer tail: every slot's last release (a tcgen05.commit arrival on its empty barrier) has
  // landed before this thread exits, so no arrive-on of the CTA is still in flight once its shared
  // memory is released
#pragma unroll 1
  for (int i = 0; i < kSlotsB; ++i) {
    wait_bar(empty + 8 * sb, pb ^ 1u);
    if (++sb == kSlotsB) {
      sb = 0;
      pb ^= 1u;
    }
  }
  // and the attention's K / V stages (warp 3's tcgen05.commit releases after the call's last item)
  int b, first, count;
  if (attention_range(reinterpret_cast<Control const *>(smem + kControl), c.requests, b, first,
                      count)) {
    uint32_t const k_free = smem_address(smem + kBarAttnKFree),
                   v_free = smem_address(smem + kBarAttnVFree);
#pragma unroll 1
    for (int g = LAYERS * count; g < LAYERS * count + kAttnStages; ++g) {
      wait_bar(k_free + 8 * (g % kAttnStages), ((g / kAttnStages) & 1) ^ 1);
      wait_bar(v_free + 8 * (g % kAttnStages), ((g / kAttnStages) & 1) ^ 1);
    }
  }
}

// Warp 3 runs the attention item's MMAs of every layer and the TP4 boundary publication below.
// Warp 3 at a TP4 boundary: once this CTA's consumers cleared the boundary's inbox words
// (done_arrive in unpack_rows), one system fence and the four ranks' `done` counters (the next
// writers of those words acquire them).
__device__ __forceinline__ void publish_done(KernelArgs const &k, int lane, int layer, int phase) {
  done_sync(phase == kPhDone2);
  if (lane == 0) {
    asm volatile("fence.acq_rel.sys;" ::: "memory");
#pragma unroll
    for (int r = 0; r < TP; ++r)
      add_relaxed_sys(counter(k.a.arena[r], layer, phase), 1u);
  }
  __syncwarp();
}
__device__ void produce_activation_scales(KernelArgs const &k, Call const &c, uint8_t *smem,
                                          uint32_t tmem, int u, int lane, uint32_t generation) {
  // Warp 3: each layer's attention MMAs (attention_mma waits for the layer's Q itself) and the
  // system-scope publication of the TP4 boundaries' clears: the embedding's, then each layer's
  // post-attention and (but the last) next-input boundary. The activation scale panels ride with
  // the activation pages (produce_activations bulk-copies them, issue_gemm moves them to TMEM).
  publish_done(k, lane, LAYERS, kPhDone2);
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer) {
    attention_mma(c, smem, tmem, layer);
    publish_done(k, lane, layer, kPhDone1);
    if (layer + 1 < LAYERS)
      publish_done(k, lane, layer, kPhDone2);
  }
  // producer tail: the S/P buffers' last releases (this warp's own commits after their last PV)
  // have landed before the CTA exits
  int b, first, count;
  if (lane == 0 && attention_range(reinterpret_cast<Control const *>(smem + kControl), c.requests,
                                   b, first, count)) {
    uint32_t const s_free = smem_address(smem + kBarAttnSFree);
#pragma unroll 1
    for (int g = LAYERS * count; g < LAYERS * count + kAttnBuffers; ++g)
      wait_bar(s_free + 8 * (g % kAttnBuffers), ((g / kAttnBuffers) & 1) ^ 1);
  }
  __syncwarp();
}

// ----- consumers -----
// Consumer warp 0 (one elected lane): the unit's MMAs of one GEMM phase; ga = gb is the call's
// running page count of the two rings at the phase's first page.
__device__ void issue_gemm(Call const &c, uint8_t *smem, uint32_t tmem, int gemm, int u, int ga) {
  uint32_t const full_a = smem_address(smem + kBarFullA), empty_a = smem_address(smem + kBarEmptyA);
  uint32_t const full_b = smem_address(smem + kBarFullB), empty_b = smem_address(smem + kBarEmptyB);
  int const split = u % gemm_splits(gemm);
  int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
  // the two rings' slots and phase parities at the phase's first page, advanced per page (no
  // division in the loop: this thread's per-page latency is on the GEMM's critical path)
  int sa = ga % kSlotsA, sb = ga % kSlotsB;
  uint32_t pa = uint32_t(ga / kSlotsA) & 1u, pb = uint32_t(ga / kSlotsB) & 1u;
  // the descriptors of slot 0; a slot adds its byte offset >> 4 to the address field (all slots
  // below 256 KiB)
  uint64_t const a0 = value_desc(slot_a(smem, 0)), b0 = value_desc(slot_b(smem, 0));
  uint64_t const p0 = scale_desc(slot_b(smem, 0) + c.n * 128);
  bool const two = c.parts > 1;
  static_assert(kSlotABytes % 16 == 0 && kSlotBBytes % 16 == 0 && kSlotsA == 4);
#pragma unroll 1
  for (int page = first; page < last; ++page) {
    wait_bar(full_a + 8 * sa, pa);
    wait_bar(full_b + 8 * sb, pb);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint64_t const ob = uint64_t(uint32_t(sb) * uint32_t(kSlotBBytes / 16));
    uint32_t const sfb = tmem + kSfB + 8 * sb, sfa = tmem + kSfA + 4 * sa;
    // the page's activation scale panels (bulk-copied behind its rows) into the slot's TMEM
    // columns, ahead of this page's MMAs in the thread's tcgen05 order (the slot's previous MMAs
    // completed before its refill was issued)
    copy_scales(sfb, p0 + ob);
    if (two)
      copy_scales(sfb + 4, p0 + ob + 512 / 16);
    uint64_t const ad = a0 + uint64_t(uint32_t(sa) * uint32_t(kSlotABytes / 16)), bd = b0 + ob;
    // one M128 x N MMA per K32 step over all N <= 224 call rows: the B rows are contiguous in the
    // slot and the two 128-row scale panels sit in consecutive TMEM columns (row n: column 8 sb + n
    // / 32, lane n % 32), the block32 scale-factor B layout of an N <= 256 MMA
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      uint32_t const word = uint32_t(kk) << 30;
      bool const accumulate = page != first || kk != 0;
      mma_mxf8(tmem + kAcc, ad + uint64_t(2 * kk), bd + uint64_t(2 * kk), sfa | word, sfb | word,
               accumulate, uint32_t(kk), c.n);
    }
    tc_commit(empty_a + 8 * sa);
    tc_commit(empty_b + 8 * sb);
    pa ^= sa == kSlotsA - 1 ? 1u : 0u;
    sa = (sa + 1) & (kSlotsA - 1);
    if (++sb == kSlotsB) {
      sb = 0;
      pb ^= 1u;
    }
  }
  tc_commit(smem_address(smem + kBarDone));
}

// Consumer warps 0-7: the unit's accumulator (TMEM lane m = output row m of the tile; warp w reads
// lanes 32 (w % 4) .., warps 0-3 the even and warps 4-7 the odd 32-column blocks; column t holds
// call row t) to its FP32 partial [n][128] as self-validating words (device.cuh), the call's rows
// only (rows past them are MMA padding nobody reads). The epilogues poll the words themselves: no
// unit flag. `phase` counts the call's GEMM phases (the done barrier's parity).
__device__ void drain_gemm(Args const &a, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                           int layer, int gemm, int u, int phase, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, row = 32 * (warp & 3) + (tid & 31);
  // The partial words were last read and zeroed by the previous GEMM phase's epilogues (any CTA),
  // which every CTA finishes before it counts on this phase's input: one thread acquires that
  // counter (long complete, under the MMAs), then the barrier orders every consumer thread (this
  // drain's stores, this CTA's epilogue polls) after the zeroing.
  if (tid == kConsumers - 1) {
    if (gemm == kDown) {
      // the down input counts per K split (kPhAct + s: the 48 gate_up units of that split's SwiGLU
      // columns); all three together are every gate_up epilogue, i.e. every zeroing of the previous
      // phase's partial words
#pragma unroll 1
      for (int s = 0; s < gemm_splits(kDown); ++s)
        wait_gpu(input_counter(arena, layer, gemm) + s * (kLine / 4),
                 uint32_t(kGrid / 3) * generation);
    } else {
      wait_gpu(input_counter(arena, layer, gemm), uint32_t(kGrid) * generation);
    }
  }
  consumer_sync();
  wait_bar(smem_address(smem + kBarDone), phase & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  float *partial = reinterpret_cast<float *>(arena + kPartials) + size_t(u) * NCAP * 128 + row;
  uint32_t const lane_base = tmem + (uint32_t(warp & 3) << 21) + kAcc;
  // 32-column blocks alternating between the two warp groups: one TMEM round trip per block (one
  // copy of the code: a block past N, when N is an odd multiple of 16, reads allocated accumulator
  // columns nobody stores)
  static_assert(kAcc + NCAP + 16 <= kTmemColumns);
#pragma unroll 1
  for (int t = 32 * (warp >> 2); t < c.n; t += 64) {
    float v[32];
    load_acc32(lane_base + t, v);
    tmem_wait_ld();
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if (t + i < c.rows)
        st_partial(partial + size_t(t + i) * 128, v[i]);
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

// The FP32 sum over the splits of tile `tile` (fixed split order) of row n, columns 4 j .. 4 j + 3
// (a compile-time split count: every load of the sum is issued at once).
template <int splits>
__device__ __forceinline__ float4 reduce4(uint8_t const *arena, int tile, int n, int j);
// reduce4 of a row that may lie past the split (no loads then: zeros, never used)
template <int splits>
__device__ __forceinline__ float4 reduce4_if(uint8_t const *arena, int tile, int n, int j,
                                             bool valid) {
  return valid ? reduce4<splits>(arena, tile, n, j) : make_float4(0.f, 0.f, 0.f, 0.f);
}
template <int splits>
__device__ __forceinline__ float4 reduce4(uint8_t const *arena, int tile, int n, int j) {
  float const *base = reinterpret_cast<float const *>(arena + kPartials);
  float4 sum =
      __ldcg(reinterpret_cast<float4 const *>(base + (size_t(tile * splits) * NCAP + n) * 128) + j);
#pragma unroll
  for (int s = 1; s < splits; ++s) {
    float4 const v = __ldcg(
        reinterpret_cast<float4 const *>(base + (size_t(tile * splits + s) * NCAP + n) * 128) + j);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  return sum;
}

// Every split of the unit's tile published its partial (threads 0..splits-1 wait, then the consumer
// barrier).
__device__ __forceinline__ void wait_tile(uint8_t *arena, int tid, int layer, int gemm, int tile,
                                          uint32_t generation) {
  int const splits = gemm_splits(gemm);
  if (tid < splits)
    wait_gpu(unit_flag(arena, layer, gemm, tile * splits + tid), generation);
  consumer_sync();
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
