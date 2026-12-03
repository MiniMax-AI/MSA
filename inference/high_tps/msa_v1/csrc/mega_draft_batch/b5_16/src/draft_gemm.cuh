#pragma once
// The GEMM machinery of the multi-request draft backbone: every GEMM phase (layer, gemm) gives each
// CTA one unit (tile, K split); the producer warps stream its weight pages (never waiting on
// activations) and, once the phase's input is published, its activation pages; consumer warp 0
// issues the MMAs; warps 0-7 drain the FP32 accumulator into the unit's partial in the arena.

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
  return smem +
         (s < kLowSlotsA ? kRingA + s * kSlotABytes : kHighA + (s - kLowSlotsA) * kSlotABytes);
}

// The consumers' progress steps of a call: 3 before layer 0 (entry, embedding + request table,
// norm0), then 12 per layer (qkv drain, qkv epilogue, attention, combine, o drain, o push, norm1,
// gate_up drain, gate_up epilogue, down drain, down push, norm2).
constexpr int kLayerSteps = 12;
__host__ __device__ constexpr int layer_progress(int layer, int k) {
  return 3 + kLayerSteps * layer + k;
}

// A page of a phase after the layer's qkv (o, gate_up, down) enters a high weight slot (the
// attention scratch) only once this CTA's attention of the layer retired (its progress step); the
// proxy fence orders the scratch's generic accesses before the slot's async-proxy fill.
__device__ __forceinline__ void wait_high_slot(uint8_t *smem, int s, int layer, int gemm) {
  if (s >= kLowSlotsA && gemm != kQkv) {
    uint32_t const progress = smem_address(smem + kProgressSlot);
    while (int(load_acquire_cta(progress)) < layer_progress(layer, 3))
      __nanosleep(64);
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
}
// Ring positions skipped (no data: both producers arrive, the MMA thread releases) before the first
// o page, so that o's first pages always fill the low slots and stream through the attention.
__device__ __forceinline__ int weight_skips(int gemm, int ga) {
  return gemm == kO ? (kSlotsA - ga % kSlotsA) % kSlotsA : 0;
}
__device__ __forceinline__ uint8_t *slot_b(uint8_t *smem, int s) {
  return smem +
         (s < kLowSlotsB ? kRingB + s * kSlotBBytes : kHighB + (s - kLowSlotsB) * kSlotBBytes);
}

// ----- arena words -----
__device__ __forceinline__ uint32_t *counter(uint8_t *arena, int layer, int phase) {
  return line(arena, kCounters, layer * kPhases + phase);
}
static_assert(kPhases - kPhPrep == gemm_splits(kQkv));
// The counter a GEMM phase's input completes: the qkv input of layer 0 is the embedding norm (row
// LAYERS); down split s waits only for the gate_up epilogues of its channels.
__device__ __forceinline__ uint32_t *input_counter(uint8_t *arena, int layer, int gemm, int split) {
  switch (gemm) {
  case kQkv:
    return layer == 0 ? counter(arena, LAYERS, kPhNorm2) : counter(arena, layer - 1, kPhNorm2);
  case kO:
    return counter(arena, layer, kPhComb);
  case kGateUp:
    return counter(arena, layer, kPhNorm1);
  default:
    return counter(arena, layer, kPhAct + split);
  }
}
// Arrivals per call on an input counter: every CTA, or for down the 16 gate_up tiles x 3 splits of
// the split's channels.
constexpr int kDownInputUnits = gemm_tiles(kGateUp) / gemm_splits(kDown) * gemm_splits(kGateUp);
static_assert(kDownInputUnits == 48 &&
              INTER / gemm_splits(kDown) == 64 * (gemm_tiles(kGateUp) / gemm_splits(kDown)));
__host__ __device__ constexpr uint32_t input_arrivals(int gemm) {
  return gemm == kDown ? kDownInputUnits : kGrid;
}
// The partial buffer of a GEMM's units: qkv and gate_up alternate with o and down, so a unit's
// drain never overwrites words the previous phase's consumers may still be reading or zeroing.
__host__ __device__ constexpr size_t partial_buffer(int gemm) {
  return gemm == kQkv || gemm == kGateUp ? kPartials : kPartialsB;
}
// The words of unit `unit`'s partial, row n, columns 4 j .. 4 j + 3.
__device__ __forceinline__ uint8_t *partial_words(uint8_t *arena, size_t buffer, int unit, int n,
                                                  int j) {
  return arena + buffer + ((size_t(unit) * NCAP + n) * 128 + 4 * j) * 4;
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

// The weight row of row m of a tile (gate_up: 64 gate rows, then the matching 64 up rows).
__device__ __forceinline__ int weight_row(int gemm, int tile, int m) {
  return gemm == kGateUp ? (m < 64 ? 64 * tile + m : INTER + 64 * tile + m - 64) : 128 * tile + m;
}
__device__ __forceinline__ uint8_t const *weight_sf(LayerArgs const &l, int gemm) {
  return gemm == kQkv ? l.qkv_sf : gemm == kO ? l.o_sf : gemm == kGateUp ? l.gate_up_sf : l.down_sf;
}

// ----- producers -----
// Warp 0 lane 0: every weight page of the call, in consumption order.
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
      for (int skip = weight_skips(gemm, ga); skip > 0; --skip, ++ga) {
        int const s = ga % kSlotsA, use = ga / kSlotsA;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        arrive_bar(full + 8 * s);
      }
#pragma unroll 1
      for (int page = split_first(gemm, split); page < split_first(gemm, split + 1); ++page, ++ga) {
        int const s = ga % kSlotsA, use = ga / kSlotsA;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        wait_high_slot(smem, s, layer, gemm);
        // A phase's first kSlotsA pages are filled ahead of its GEMM (their slots free together
        // when the previous GEMM's MMAs retire), while the latency-bound epilogue / norm /
        // attention phases run: spaced out instead of one burst of every CTA's pages into HBM
        // (down's pages, needed soonest, closer together).
        if (page > split_first(gemm, split) && page - split_first(gemm, split) < kSlotsA)
          __nanosleep(gemm == kDown ? 96 : 384);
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
// on).
__device__ void produce_weight_scales(KernelArgs const &k, uint8_t *smem, uint32_t tmem, int u,
                                      int lane) {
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
      // the scale words of pages base .. base + 3 for rows lane + 32 j (none past the unit's last
      // page); the next group's loads are in flight while this group's slots are waited on
      auto load4 = [&](int base, uint32_t (&w)[4][4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            w[p][j] = base + p < last
                          ? __ldg(reinterpret_cast<uint32_t const *>(
                                sf + size_t(weight_row(gemm, tile, lane + 32 * j)) * stride +
                                4 * (base + p)))
                          : 0u;
      };
#pragma unroll 1
      for (int skip = weight_skips(gemm, ga); skip > 0; --skip, ++ga) {
        int const s = ga % kSlotsA, use = ga / kSlotsA;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        __syncwarp();
        if (lane == 0)
          arrive_bar(full + 8 * s);
        __syncwarp();
      }
      uint32_t w[4][4], next[4][4];
      load4(first, w);
#pragma unroll 1
      for (int base = first; base < last; base += 4) {
        load4(base + 4, next);
      // one copy of the page body (instruction footprint): page p's scale words rotate into w[0]
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
          if (base + p >= last)
            break;
          int const s = ga % kSlotsA, use = ga / kSlotsA, j = base + p - first;
          bool const staged = j < stage_pages(gemm);
          ++ga;
          wait_bar(empty + 8 * s, (use & 1) ^ 1);
          wait_high_slot(smem, s, layer, gemm);
          // the slot's previous scale panel was read by tcgen05.cp (async proxy), complete per the
          // wait above: ordered before this warp's generic panel writes
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          uint8_t *panel = slot_a(smem, s) + 16384;
          write_panel(panel, lane, w[0]);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          __syncwarp();
          if (lane == 0) {
            asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
            copy_scales(tmem + (staged ? stage_panel_col(j) : kSfA + 4 * s), scale_desc(panel));
            tc_commit(full + 8 * s);
          }
          __syncwarp();
          if (staged) {
            // a staged gate_up page: once it landed (transfer and scale copy), its rows into TMEM,
            // and the slot is free again for a later page of the ring (the MMA thread skips the
            // slot's barriers for this page)
            wait_bar(full + 8 * s, use & 1);
            if (lane == 0) {
              asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
              uint64_t const d = value_desc(slot_a(smem, s));
#pragma unroll
              for (int kk = 0; kk < 4; ++kk)
                copy_rows32(tmem + stage_data_col(j) + 8 * kk, d + uint64_t(2 * kk));
              tc_commit(empty + 8 * s);
              if (j == stage_pages(gemm) - 1)
                tc_commit(smem_address(smem + kBarStaged));
            }
            __syncwarp();
          }
#pragma unroll
          for (int q = 0; q < 3; ++q)
#pragma unroll
            for (int i = 0; i < 4; ++i)
              w[q][i] = w[q + 1][i];
        }
#pragma unroll
        for (int p = 0; p < 4; ++p)
#pragma unroll
          for (int j = 0; j < 4; ++j)
            w[p][j] = next[p][j];
      }
    }
}

// Warp 2 lane 0: each GEMM phase's activation pages, each with its scale panels (the quantizers
// wrote them in panel layout) on the same barrier, once the phase's input is published.
__device__ void produce_activations(KernelArgs const &k, Call const &c, uint8_t *smem, int u,
                                    uint32_t generation) {
  uint32_t const full = smem_address(smem + kBarFullB), empty = smem_address(smem + kBarEmptyB);
  uint8_t *const arena = own_arena(k.a);
  int gb = 0;
#pragma unroll 1
  for (int layer = 0; layer < LAYERS; ++layer)
#pragma unroll 1
    for (int gemm = 0; gemm < 4; ++gemm) {
      int const split = u % gemm_splits(gemm);
      wait_gpu(input_counter(arena, layer, gemm, split), input_arrivals(gemm) * generation);
      // the ring overlays the attention scratch: its generic-proxy writes (cp.async, st.shared) are
      // ordered before the TMA overwrites
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      CUtensorMap const *map = &k.maps.map[kMapB + gemm];
      uint8_t const *panels = arena + act_offset(gemm) + size_t(NCAP) * gemm_k(gemm);
#pragma unroll 1
      for (int page = split_first(gemm, split); page < split_first(gemm, split + 1); ++page, ++gb) {
        int const s = gb % kSlotsB, use = gb / kSlotsB;
        wait_bar(empty + 8 * s, (use & 1) ^ 1);
        expect_bytes(full + 8 * s, uint32_t(c.n) * 128 + kParts * 512);
        tma_load_3d(slot_b(smem, s), map, 0, 0, page, full + 8 * s);
        bulk_load(slot_b(smem, s) + c.n * 128, panels + size_t(page) * kParts * 512, kParts * 512,
                  full + 8 * s);
      }
    }
  // producer tail: every slot's last release (a tcgen05.commit arrival on its empty barrier) has
  // landed before this thread exits, so no arrive-on of the CTA is still in flight once its shared
  // memory is released
#pragma unroll 1
  for (int i = 0; i < kSlotsB; ++i, ++gb)
    wait_bar(empty + 8 * (gb % kSlotsB), ((gb / kSlotsB) & 1) ^ 1);
}

// ----- consumers -----
// Consumer warp 0 (one elected lane): the unit's MMAs of one GEMM phase; ga / gb are the call's
// running page counts of the two rings.
__device__ void issue_gemm(Call const &c, uint8_t *smem, uint32_t tmem, int gemm, int u, int &ga,
                           int &gb) {
  // The issue rate bounds the GEMM once the ring holds the pages: the ring positions advance
  // incrementally (slot and parity, no division per page), the four K32 instruction descriptors are
  // built once, and the call's N <= 112 rows are one M128 x N part (kParts == 1 in this kernel).
  static_assert(kParts == 1);
  uint32_t const full_a = smem_address(smem + kBarFullA), empty_a = smem_address(smem + kBarEmptyA);
  uint32_t const full_b = smem_address(smem + kBarFullB), empty_b = smem_address(smem + kBarEmptyB);
  int const split = u % gemm_splits(gemm);
  int const first = split_first(gemm, split), last = split_first(gemm, split + 1);
  int sa = ga % kSlotsA, sb = gb % kSlotsB;
  uint32_t pa = uint32_t(ga / kSlotsA) & 1u, pb = uint32_t(gb / kSlotsB) & 1u;
#pragma unroll 1
  for (int skip = weight_skips(gemm, ga); skip > 0; --skip) {
    wait_bar(full_a + 8 * sa, pa);
    arrive_bar(empty_a + 8 * sa);
    ++ga;
    if (++sa == kSlotsA) {
      sa = 0;
      pa ^= 1u;
    }
  }
  uint32_t const id0 = mxf8_idesc(c.n0, 0), id1 = mxf8_idesc(c.n0, 1), id2 = mxf8_idesc(c.n0, 2),
                 id3 = mxf8_idesc(c.n0, 3);
  uint32_t const acc = tmem + kAcc;
  int const panel = c.n * 128;
  int page = first;
  if (stage_pages(gemm) > 0) {
    // the unit's first stage_pages(gemm) pages from TMEM (the scale producer copied them there and
    // released their slots; two completions per layer: gate_up, then down)
    static_assert(gemm_pages(kGateUp) / gemm_splits(kGateUp) > stage_pages(kGateUp) &&
                  gemm_pages(kDown) / gemm_splits(kDown) > stage_pages(kDown));
    wait_bar(smem_address(smem + kBarStaged), gemm == kDown ? 1u : 0u);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
    for (int j = 0; j < stage_pages(gemm); ++j, ++page) {
      wait_bar(full_b + 8 * sb, pb);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      uint8_t *const bs = slot_b(smem, sb);
      copy_scales(tmem + kSfB + 8 * sb, scale_desc(bs + panel));
      uint64_t const bd = value_desc(bs);
      uint32_t const at = tmem + stage_data_col(j), sfa = tmem + stage_panel_col(j),
                     sfb = tmem + kSfB + 8 * sb;
      mma_mxf8_tmem_a(acc, at, bd, sfa, sfb, j != 0, id0);
      mma_mxf8_tmem_a(acc, at + 8, bd + 2, sfa | (1u << 30), sfb | (1u << 30), true, id1);
      mma_mxf8_tmem_a(acc, at + 16, bd + 4, sfa | (2u << 30), sfb | (2u << 30), true, id2);
      mma_mxf8_tmem_a(acc, at + 24, bd + 6, sfa | (3u << 30), sfb | (3u << 30), true, id3);
      tc_commit(empty_b + 8 * sb);
      ++ga;
      if (++sa == kSlotsA) {
        sa = 0;
        pa ^= 1u;
      }
      ++gb;
      if (++sb == kSlotsB) {
        sb = 0;
        pb ^= 1u;
      }
    }
  }
#pragma unroll 1
  for (; page < last; ++page) {
    wait_bar(full_a + 8 * sa, pa);
    wait_bar(full_b + 8 * sb, pb);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    uint8_t *const bs = slot_b(smem, sb);
    // the page's activation scale panel into TMEM before its MMAs (copy -> MMA is pipelined; the
    // columns' previous readers, the slot's previous MMAs, retired before the slot's refill:
    // empty_b -> producer -> full_b)
    copy_scales(tmem + kSfB + 8 * sb, scale_desc(bs + panel));
    uint64_t const ad = value_desc(slot_a(smem, sa)), bd = value_desc(bs);
    uint32_t const sfa = tmem + kSfA + 4 * sa, sfb = tmem + kSfB + 8 * sb;
    bool const more = page != first;
    mma_mxf8_desc(acc, ad, bd, sfa, sfb, more, id0);
    mma_mxf8_desc(acc, ad + 2, bd + 2, sfa | (1u << 30), sfb | (1u << 30), true, id1);
    mma_mxf8_desc(acc, ad + 4, bd + 4, sfa | (2u << 30), sfb | (2u << 30), true, id2);
    mma_mxf8_desc(acc, ad + 6, bd + 6, sfa | (3u << 30), sfb | (3u << 30), true, id3);
    tc_commit(empty_a + 8 * sa);
    tc_commit(empty_b + 8 * sb);
    ++ga;
    if (++sa == kSlotsA) {
      sa = 0;
      pa ^= 1u;
    }
    ++gb;
    if (++sb == kSlotsB) {
      sb = 0;
      pb ^= 1u;
    }
  }
  tc_commit(smem_address(smem + kBarDone));
}

// Warps 0-7: the unit's accumulator (lane m = output row m of the tile) to its partial [n][128] as
// self-validating words (the tile's epilogues poll them; no flag). The unit's words were zeroed by
// the consumers of the buffer's previous phase, which released that before this phase's input was
// published. `phase` counts the call's GEMM phases (the done barrier's parity).
__device__ void drain_gemm(Args const &a, Call const &c, uint8_t *smem, uint32_t tmem, int tid,
                           int gemm, int u, int phase) {
  uint8_t *const arena = own_arena(a);
  {
    // all eight consumer warps: warps w and w + 4 read TMEM lane quadrant w & 3 (tile rows 32 (w &
    // 3) ..), warp w the even 32-column groups of the call rows, warp w + 4 the odd ones
    int const m = tid & 127, half = tid >> 7;
    wait_bar(smem_address(smem + kBarDone), phase & 1);
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // lanes 2 j and 2 j + 1 (tile rows m, m + 1) write the 64-bit elements of words (m, m + 1): the
    // even lane that of call row n, the odd lane that of row n + 1 (one exchange per row pair)
    int const odd = m & 1;
    uint32_t *partial = reinterpret_cast<uint32_t *>(arena + partial_buffer(gemm)) +
                        size_t(u) * NCAP * 128 + (m & ~1) + odd * 128;
    uint32_t const lane_base = tmem + (uint32_t(m >> 5) << 21) + kAcc;
    for (int q = 0; q < c.parts; ++q) {
      // only the call's rows are stored (the epilogues read no padding row)
      int const n = min(q ? c.n1 : c.n0, c.rows - 128 * q);
      // 32 columns per TMEM round trip (columns past n are read, not stored)
      for (int col = 32 * half; col < n; col += 64) {
        float v[32];
#pragma unroll
        for (int g = 0; g < 4; ++g)
          load_acc8(lane_base + 128 * q + col + 8 * g, reinterpret_cast<float (&)[8]>(v[8 * g]));
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
        // every exchange first, then the stores
        float other[16];
#pragma unroll
        for (int i = 0; i < 16; ++i)
          other[i] = __shfl_xor_sync(0xffffffffu, odd ? v[2 * i] : v[2 * i + 1], 1);
        uint32_t *const rows = partial + size_t(128 * q + col) * 128;
#pragma unroll
        for (int i = 0; i < 16; ++i)
          store_pair_if(col + 2 * i + odd < n, rows + 2 * i * 128,
                        enc_word(odd ? other[i] : v[2 * i]),
                        enc_word(odd ? v[2 * i + 1] : other[i]));
      }
    }
  }
  // the accumulator reads are ordered before the next MMAs by the CTA barriers of the following
  // phases
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}

// The FP32 sum over the kSplits splits (fixed split order) of four decoded columns.
template <int kSplits> __device__ __forceinline__ float4 sum_splits(uint4 const (&w)[kSplits]) {
  float4 sum = dec_word4(w[0]);
#pragma unroll
  for (int s = 1; s < kSplits; ++s) {
    float4 const v = dec_word4(w[s]);
    sum.x += v.x;
    sum.y += v.y;
    sum.z += v.z;
    sum.w += v.w;
  }
  return sum;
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
