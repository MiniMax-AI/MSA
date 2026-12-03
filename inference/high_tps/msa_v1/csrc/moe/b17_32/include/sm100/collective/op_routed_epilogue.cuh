#pragma once
#include "include/sm100/collective/op_routed.cuh"

namespace moe_b17_32::kernels {
// ---- FC1 B stager: consumer warps 4-7 (one warpgroup, TMEM lane quadrants
// 0-3), so the B staging never waits behind an accumulator drain ----
// FC1 B chunk j of group g: N8 -> K half j (16-byte pieces 96j..96j+95 of
// each row), four pages; N16 -> K quarter j (pieces 48j..48j+47), two pages;
// N32 -> K eighth j (pieces 24j..24j+23), one page. The values are K-major
// with the 128-byte swizzle, page by page: page pp of the chunk at pp (N / 8)
// 3 KiB, then per eight-column atom a (3 KiB apart) its three K256 panels
// (1 KiB apart) of eight 128-byte rows (column n in row n % 8, 16-byte piece
// c at (c ^ n % 8) 16), the A operand's form. Padded columns are zero; the
// chunk's K64 scale words go to the resident scale columns of every lane group
// (lane n holds column n). A chunk's global words are requested into
// registers (load_chunk) two chunks ahead of the buffer they wait for and
// stored once it is free (store_chunk). x = the thread's index in the stager
// warpgroup. Values: the chunk's 96 128-byte lines (L = n + N l, l = 3 pp +
// panel) eight threads each, so a warp's load covers four whole lines and its
// stores one row of each. Scale words: a chunk's 12 K64 groups per column
// (N32: 12, N16: 24, N8: 48 words) are split over the warp's 32 / N lane
// parts of N lanes (lane part r of column n holds words 12r..12r+11) and
// moved to lane n for the stores.
__device__ __forceinline__ void stager_sync() { asm volatile("bar.sync 5,128;" ::: "memory"); }
struct Chunk {
  uint4 v[6];
  // Threads x < 96: 16-byte piece x % P of column x / P's scale words of the
  // chunk (P = 96 / N pieces per column), requested once for the warpgroup.
  uint4 s;
};
__device__ __forceinline__ int chunk_row_chunks(int width) {
  return width == kMaxWidth ? kFc1QuarterChunks / 2
         : width > kChunk   ? kFc1QuarterChunks
                            : 2 * kFc1QuarterChunks;
}
__device__ __forceinline__ int chunk_shift(int width) {
  return width == kMaxWidth ? 5 : width > kChunk ? 4 : 3;
}
__device__ inline void load_chunk(uint8_t *slab, int g, int width, int j, int x, Chunk &k,
                                  bool dry) {
  // A dry chunk (routed_stage's warm-up pass) reads no row: every column is
  // padding (zeros), whatever the group tables hold before kBarGroups.
  int const size = dry ? 0 : group_size(g);
  int const row_chunks = chunk_row_chunks(width), first = j * row_chunks;
  // Thread x copies 16-byte piece x % 8 of lines L = x / 8 + 16 m: column
  // L % N (x / 8 % N, or for N32 also x / 8 + 16 at odd m), line L / N of the
  // column's chunk range.
  int const shift = chunk_shift(width), piece = x & 7, l0 = x >> 3;
  static_assert(6 * 16 * 8 == 2 * kFc1QuarterChunks * kChunk &&
                6 * 16 * 8 == kFc1QuarterChunks * kWideN &&
                6 * 16 * 8 == (kFc1QuarterChunks / 2) * kMaxWidth);
  int const n0 = l0 & (width - 1), n1 = (l0 + 16) & (width - 1);
  uint8_t const *src0 = n0 < size ? routed_input(slab) + size_t(group_route(g, n0) / K) * (H / 2) +
                                        (first + piece) * 16
                                  : nullptr;
  uint8_t const *src1 = n1 < size ? routed_input(slab) + size_t(group_route(g, n1) / K) * (H / 2) +
                                        (first + piece) * 16
                                  : nullptr;
#pragma unroll
  for (int m = 0; m < 6; ++m) {
    uint8_t const *src = (m & 1) ? src1 : src0;
    int const l = (l0 + 16 * m) >> shift;
    k.v[m] = src ? *reinterpret_cast<uint4 const *>(src + l * 128) : make_uint4(0, 0, 0, 0);
  }
  // One scale word per K64 group (two 16-byte chunks), four per uint4: the
  // chunk's 96 pieces (3 (32 / N) per column) once, thread x < 96 piece
  // x % P of column x / P, adjacent threads adjacent pieces of one row.
  static_assert((kFc1QuarterChunks / 2) / 8 == 3);
  if (x < 96) {
    int const column = (x >> (5 - shift)) / 3, ps = x - column * (96 >> shift);
    k.s = column < size
              ? *(reinterpret_cast<uint4 const *>(routed_input_sf(slab) +
                                                  size_t(group_route(g, column) / K) * (H / 16)) +
                  first / 8 + ps)
              : make_uint4(0, 0, 0, 0);
  }
}
__device__ inline void store_chunk(int width, int j, int qb, int x, Chunk const &k, uint32_t tmem,
                                   int c) {
  int const lane = x & 31;
  int const row_chunks = chunk_row_chunks(width), first = j * row_chunks;
  int const shift = chunk_shift(width), piece = x & 7, l0 = x >> 3;
  uint8_t *const input = dynamic_smem() + kFc1Input + qb * kFc1QuarterBytes;
#pragma unroll
  for (int m = 0; m < 6; ++m) {
    int const L = l0 + 16 * m, n = L & (width - 1), l = L >> shift;
    int const pp = l / 3, panel = l - 3 * pp, atom = pp * (width >> 3) + (n >> 3);
    uint8_t *const dst =
        input + (atom * 3 + panel) * 1024 + (n & 7) * 128 + ((piece ^ (n & 7)) << 4);
    *reinterpret_cast<uint4 *>(dst) = k.v[m];
  }
  // The scale pieces go to the staging slot (thread x's at 16 x: column n's
  // words of the chunk at n 1536 / N); once every piece is there, every warp
  // runs the same (aligned) tensor-memory stores, warp x / 32 into its lane
  // quadrant: lane part r's 12 words of column n < N to lane n, columns 24r..
  // of the chunk (the two-column spacing); lanes n >= N store zeros.
  // Two staging slots, by chunk parity: chunk c + 2 rewrites chunk c's slot
  // only after chunk c + 1's barrier below, which every stager warp reaches
  // after its reads of chunk c's words (no barrier at a chunk's end).
  uint8_t *const stage = dynamic_smem() + kFc1ScaleStage + (c & 1) * kFc1ScaleSlot;
  if (x < 96)
    *reinterpret_cast<uint4 *>(stage + x * 16) = k.s;
  stager_sync();
  uint32_t const sfb = tmem + kFc1Sfb + first + lane_base(x / 32);
  int const parts = kMaxWidth / width;
#pragma unroll 1
  for (int r = 0; r < parts; ++r) {
    uint4 q0 = make_uint4(0, 0, 0, 0), q1 = q0, q2 = q0;
    if (lane < width) {
      uint4 const *const words =
          reinterpret_cast<uint4 const *>(stage + lane * (kFc1ScaleSlot >> shift) + r * 48);
      q0 = words[0];
      q1 = words[1];
      q2 = words[2];
    }
    uint32_t const w8[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
    tmem_store_spaced8(sfb + 24 * r, w8);
    uint32_t const w4[4] = {q2.x, q2.y, q2.z, q2.w};
    tmem_store_spaced4(sfb + 24 * r + 16, w4);
  }
  tmem_wait_store();
}
// Each stager warp publishes its part of the chunk (READY counts the four
// warps): its shared-memory value stores fenced to the async proxy and its
// tensor-memory scale stores ordered before its arrival, with no barrier
// across the stager warps.
__device__ __forceinline__ void stager_staged(uint32_t barrier, bool live) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  fence_before();
  __syncwarp();
  if (live && (threadIdx.x & 31) == 0)
    arrive_bar(barrier);
}
// Whether any stager thread sees the CTA's wait returned (kWaited): one
// decision for the four stager warps (named barrier 5, as stager_sync).
__device__ __forceinline__ bool stager_waited() {
  uint32_t any;
  uint32_t const in = *reinterpret_cast<int volatile *>(smem_at<int>(kWaited)) != 0 ? 1u : 0u;
  asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 5, 128, p; selp.u32 "
               "%0, 1, 0, q; }"
               : "=r"(any)
               : "r"(in)
               : "memory");
  return any != 0;
}
// The CTA's B chunk c = chunk j of an FC1 unit of `chunks` chunks: once
// chunk c - 3 (the previous use of buffer c % 3) retired. The resident scale
// columns are indexed by K, not by buffer, so a chunk also waits for the
// latest earlier chunk sharing K with it. Chunks of one unit share no K, and
// a unit's chunk 0 shares no K with the previous unit's last chunk; chunk c -
// 2 shares K with chunk c only for a unit's chunk 0 after a two-chunk (N8)
// unit (both start at K 0) and for chunk 1 of a two-chunk unit (K half 1,
// which every unit's last chunk ends), otherwise only chunks c - 3 and before
// do (an N16 or N32 unit's chunk 1 ends at K / 2 or K / 4, before the last
// chunk of any unit starts). Buffer (c - 2) % 3 is next used by chunk c + 1,
// so the parity of chunk c - 2's phase is unambiguous.
__device__ __forceinline__ void wait_fc1_buffer(int c, int j, int chunks, int prev_chunks) {
  int const back = (j == 0 && prev_chunks == 2) || (j == 1 && chunks == 2) ? 2 : kFc1Buffers;
  if (c >= back)
    wait_bar(bar(kBarBFree + ((c - back) % kFc1Buffers) * 8), ((c - back) / kFc1Buffers) & 1);
}
// The stager follows the stager queue (the CTA's FC1 units in queue order)
// and stages every FC1 chunk of the CTA in order (chunk c in buffer c % 3),
// after one dry pass (k = -1) of the loop body: a padded N8 unit's two chunks
// stored into B buffers 0 and 1, their scale staging slots and the resident
// scale columns, never published (no READY arrival) and rewritten by the
// CTA's first real chunks before any MMA reads them. Once-per-call code runs
// with a cold instruction cache, so the first real unit's chunks do not pay
// for fetching the loop's code at the start of the weight stream. Those
// buffers and tensor memory hold nothing else in the FC1 kernel before its
// first chunk. The stager keeps the words of the next two chunks of the unit
// in flight (a unit has an even number of chunks: two at a time) and ends at
// the end marker. It never waits on the stager queue while a chunk of the
// current unit is unstaged: the next FC1 unit is claimed only once the
// current unit's MMAs are under way.
// FC1 kernel: the dry pass alone (dry_only, k = -1: it reads no global
// memory, so it runs before the kernel's pdl_wait), then the real units from
// k = 0.
// The FC1 kernel's dry pass (before its wait) and its stream run from one
// call site (one copy of the code), so the stream's first chunk finds it
// resident. The dry pass stops once the CTA's wait has returned (a CTA
// resident late starts its stream at once).
__device__ inline void routed_stage(Args const &a, uint32_t tmem, uint32_t generation,
                                    bool dry_only) {
  int const x = int(threadIdx.x) - (kConsumers - 128);
  uint8_t *const slab = packed_slab(arena(a), generation & 1u);
  int c = 0, prev_chunks = 0;
  bool inputs = false;
  constexpr int kDryUnit = (1 << 30) | kChunk; // FC1, group 0, tile 0, N8
  for (int k = dry_only ? -1 : 0;; ++k) {
    bool const dry = k < 0;
    if (dry_only && !dry)
      break;
    Unit const u = dry ? Unit{kDryUnit} : stager_read(k);
    if (!u.valid())
      break;
    int const g = u.group(), width = u.width(), chunks = fc1_chunks(width);
    if (!inputs && !dry) {
      // Until kBarInputs has completed (thread 0, once its pdl_wait has
      // returned: the route kernel confirmed every packed input), each
      // thread acquires the packed-input flags of the tokens whose rows it
      // reads for this unit (the value columns x / 8 mod N and (x / 8 + 16)
      // mod N, the scale column x / P of threads x < 96): relaxed polls of all
      // three at once, then one acquire fence.
      uint32_t ready;
      asm volatile(
          "{ .reg .pred q; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 q,[%1],0; "
          "selp.u32 %0, 1, 0, q; }"
          : "=r"(ready)
          : "r"(bar(kBarInputs))
          : "memory");
      if (ready) {
        inputs = true;
      } else {
        static_assert(kMaxWidth <= 32);
        int const size = group_size(g);
        int const scol = x < 96 ? (x >> (5 - chunk_shift(width))) / 3 : width;
        int const col[3] = {(x >> 3) & (width - 1), ((x >> 3) + 16) & (width - 1), scol};
        uint32_t const *flags[3];
#pragma unroll
        for (int f = 0; f < 3; ++f)
          flags[f] = col[f] < size ? input_flag(a, group_route(g, col[f]) / K) : nullptr;
        for (;;) {
          uint32_t value[3];
#pragma unroll
          for (int f = 0; f < 3; ++f)
            if (flags[f])
              asm volatile("ld.relaxed.sys.global.u32 %0,[%1];"
                           : "=r"(value[f])
                           : "l"(flags[f])
                           : "memory");
          bool done = true;
#pragma unroll
          for (int f = 0; f < 3; ++f)
            if (flags[f] && int32_t(value[f] - generation) < 0)
              done = false;
          if (done)
            break;
          __nanosleep(64);
        }
        asm volatile("fence.acquire.sys;" ::: "memory");
      }
    }
    // The unit's first two chunks are requested by the loop's first pass
    // (j = -2, no stores): one copy of each chunk load in the stream's
    // instruction working set. Both chunks of a pair are stored before the
    // next pair's words are requested: a staging's proxy fence then never
    // has a just-issued chunk load of this thread in flight.
    Chunk p, q;
#pragma unroll 1
    for (int j = -2; j < chunks; j += 2) {
      if (j >= 0) {
        if (dry && stager_waited())
          return;
        wait_fc1_buffer(c, j, chunks, prev_chunks);
        store_chunk(width, j, c % kFc1Buffers, x, p, tmem, c);
        stager_staged(bar(kBarB + (c % kFc1Buffers) * 8), !dry);
        ++c;
        wait_fc1_buffer(c, j + 1, chunks, prev_chunks);
        store_chunk(width, j + 1, c % kFc1Buffers, x, q, tmem, c);
        stager_staged(bar(kBarB + (c % kFc1Buffers) * 8), !dry);
        ++c;
      }
      if (j + 2 < chunks)
        load_chunk(slab, g, width, j + 2, x, p, dry);
      if (j + 3 < chunks)
        load_chunk(slab, g, width, j + 3, x, q, dry);
      // The CTA's first unit: its first two chunks' loads are issued, the
      // producer requests the rest of its first ring fill (kBarBIssued).
      if (j < 0 && k == 0 && !dry) {
        __syncwarp();
        if ((threadIdx.x & 31) == 0)
          arrive_bar(bar(kBarBIssued));
      }
    }
    // The dry pass leaves no trace in the chunk sequence (its chunks waited on
    // no buffer: c < 2 and no earlier unit).
    prev_chunks = dry ? 0 : chunks;
    c = dry ? 0 : c;
  }
}
// Round-to-nearest-even FP32 -> BF16 pair in one hardware conversion.
__device__ __forceinline__ uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// Drain unit i (its MMAs have completed): FC1 activates and quantizes its 64
// channels into the group's intermediate and publishes them; FC2 writes the
// BF16 alpha-scaled route rows as flag-in-data records.
// Each epilogue warp releases the accumulator buffers once its own tensor-
// memory loads have completed (FREE counts the four warps): no warp waits for
// the others' loads before its bridge rounds or record stores.
__device__ __forceinline__ void release_acc(int mask) {
  fence_before();
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
#pragma unroll
    for (int x = 0; x < 2; ++x)
      if ((mask >> x) & 1)
        arrive_bar(bar(kBarAccFree + x * 8));
}
// One copy for both widths (N8: one block of eight columns, N16: two).
template <int kStage>
__device__ inline void drain_unit_w(Args const &a, Unit const &u, int base, int mask, float alpha,
                                    uint32_t tmem, uint32_t generation, int width) {
  int const tid = threadIdx.x, warp = tid / 32;
  float *const bridge = smem_at<float>(kBridge);
  int const g = u.group(), tile = u.tile();
  uint32_t const acc = tmem + kAcc + base + lane_base(warp);
  int const row = tid; // accumulator row = TMEM lane
  if (unit_fc1<kStage>()) {
    // Rows 0-63 are gate, 64-127 up channels tile*64 + c. The bridge holds
    // kBridgeCols columns: an N32 unit drains in two rounds of two blocks
    // (the accumulator is released after the last round's loads). Epilogue
    // warp w quantizes the NVFP4 block of channels 16w..16w+15 of every
    // column: in a round of `cols` columns (8 or 16), lane part * cols + nl
    // activates channels 16w + part * cpl .. + cpl - 1 (cpl = cols / 2) of
    // column nl, and the block's amax is reduced over its 16 / cpl lanes; the
    // values, roundings and stored bytes are those of the per-channel form.
    // Only the column blocks holding routes are drained: a padded block's
    // intermediate columns are never read by the group's FC2 drains (their
    // FC2 columns are computed but never stored).
    int const warp = tid / 32, lane = tid & 31;
    int const used = (group_size(g) + kChunk - 1) / kChunk;
    uint8_t *const group_mid = mid(a, g);
    constexpr int kRoundBlocks = kBridgeCols / kChunk;
    // Every used block of eight columns in one tensor-memory round trip (at
    // most 32 values per thread), then the accumulator buffer is released
    // before any bridge round.
    float acc_v[kMaxWidth / kChunk][kChunk];
#pragma unroll
    for (int h = 0; h < kMaxWidth / kChunk; ++h)
      if (h < used)
        asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                     "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                     : "=f"(acc_v[h][0]), "=f"(acc_v[h][1]), "=f"(acc_v[h][2]), "=f"(acc_v[h][3]),
                       "=f"(acc_v[h][4]), "=f"(acc_v[h][5]), "=f"(acc_v[h][6]), "=f"(acc_v[h][7])
                     : "r"(acc + h * kChunk)
                     : "memory");
    tmem_wait_load();
    release_acc(mask);
    // The rounds (one eight-column block each) run in a rolled loop (one copy
    // of the round body in the stream's instruction working set); round h0's
    // block is picked from the loaded values by select.
    static_assert(kRoundBlocks == 1 && kMaxWidth / kChunk == 4);
    // Warp w's lane quadrant holds the gate and up rows of channels
    // 16w..16w+15 (lane 16 a + 8 h + j: channel 16w + 8 a + j, gate h = 0, up
    // h = 1), so each warp pairs them in its own bridge: no epilogue-wide
    // barrier per round.
    float *const wbridge = bridge + warp * kBridgeWarp;
    // Eight columns per round, four channels per lane: lane part * 8 + nl
    // activates channels 16 warp + 4 part .. + 3 of column nl (gate lanes
    // 16 (part / 2) + 4 (part % 2) + 0..3, up lanes 8 above). Two rounds per
    // pass through the warp's bridge: both rounds' gate/up words are taken to
    // registers first, then their activations and quantizations run together
    // (independent chains).
    int const nl = lane & 7, part = lane >> 3;
    int const c0 = 16 * warp + part * 4, gl = 16 * (part >> 1) + 4 * (part & 1);
#pragma unroll 1
    for (int h0 = 0; h0 < used; h0 += 2) {
      bool const two = h0 + 1 < used;
      float4 g0[2], u0[2];
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        if (d == 1 && !two)
          break;
        int const h = h0 + d;
        // The previous round's bridge reads are done (this warp's own).
        if (h > 0)
          __syncwarp();
#pragma unroll
        for (int n = 0; n < kChunk; ++n)
          wbridge[n * kBridgeStride + lane] = h == 0   ? acc_v[0][n]
                                              : h == 1 ? acc_v[1][n]
                                              : h == 2 ? acc_v[2][n]
                                                       : acc_v[3][n];
        __syncwarp();
        g0[d] = *reinterpret_cast<float4 const *>(wbridge + nl * kBridgeStride + gl);
        u0[d] = *reinterpret_cast<float4 const *>(wbridge + nl * kBridgeStride + gl + 8);
      }
#pragma unroll
      for (int d = 0; d < 2; ++d) {
        if (d == 1 && !two)
          break;
        float const x[4] = {
            gated(g0[d].x * alpha, u0[d].x * alpha), gated(g0[d].y * alpha, u0[d].y * alpha),
            gated(g0[d].z * alpha, u0[d].z * alpha), gated(g0[d].w * alpha, u0[d].w * alpha)};
        float amax = fmaxf(fmaxf(fabsf(x[0]), fabsf(x[1])), fmaxf(fabsf(x[2]), fabsf(x[3])));
        // The block's other parts: lanes nl + 8 k.
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 16));
        uint8_t const code = m3::to_e4m3(fminf(amax * (1.f / 6.f), 448.f));
        float const scale = e4m3_scale(code);
        float inv = fminf(reciprocal(scale), 3.4028234663852886e38f);
        if (!(scale > 0.f))
          inv = 0.f;
        uint32_t const bytes = uint32_t(pack_fp4(x[0] * inv, x[1] * inv)) |
                               (uint32_t(pack_fp4(x[2] * inv, x[3] * inv)) << 8);
        int const n = (h0 + d) * kChunk + nl, i = tile * 64 + c0;
        uint8_t *const dst =
            group_mid + (n >> 3) * kFc2Block + (i / 32) * 128 + (n & 7) * 16 + (i % 32) / 2;
        *reinterpret_cast<uint16_t *>(dst) = uint16_t(bytes);
        if (part == 0) {
          // Column n's scale word `tile` (byte `warp`) in its cp-format panel,
          // and a zero byte of the unused word after it.
          uint8_t *const word =
              group_mid + kMidPanels + (tile >> 1) * 512 + n * 16 + (tile & 1) * 8 + warp;
          word[0] = code;
          word[4] = 0;
        }
      }
    }
    // The FC2 kernel stages these values with bulk copies (async proxy)
    // after this kernel has completed: no publication flag, no barrier.
    asm volatile("fence.proxy.async.global;" ::: "memory");
  } else {
    // Six accumulators of N columns: rows 768u + 128m + lane, m = 0..5; read
    // eight columns at a time (only the blocks holding routes) and rounded
    // to the BF16 alpha-scaled record words at once, so the accumulators are
    // released (the next unit's MMAs may start) before any record is stored.
    int const size = group_size(g), used = (size + kChunk - 1) / kChunk;
    // Two blocks of eight columns per tensor-memory round trip (one wait per
    // sixteen columns); the accumulators are released right after the last
    // wait, and each pair of blocks' records is stored once converted. The
    // block pairs run in a rolled loop: one copy of the drain body in the
    // stream's instruction working set.
#pragma unroll 1
    for (int h0 = 0; h0 < used; h0 += 2) {
      float v[2][6][8];
#pragma unroll
      for (int d = 0; d < 2; ++d)
        if (d == 0 || h0 + 1 < used)
#pragma unroll
          for (int m = 0; m < 6; ++m)
            asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                         "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                         : "=f"(v[d][m][0]), "=f"(v[d][m][1]), "=f"(v[d][m][2]), "=f"(v[d][m][3]),
                           "=f"(v[d][m][4]), "=f"(v[d][m][5]), "=f"(v[d][m][6]), "=f"(v[d][m][7])
                         : "r"(acc + m * width + (h0 + d) * kChunk)
                         : "memory");
      tmem_wait_load();
      if (h0 + 2 >= used)
        release_acc(mask);
      // BF16 alpha-scaled route rows as flag-in-data records: the combine
      // polls each record's generation word. Lane n holds the route of
      // column n (one route lookup per lane); each run of four columns'
      // stores takes its routes by shuffle and issues back to back,
      // predicated on the group's size, instead of each record waiting on
      // dependent shared loads of its route behind a branch.
      static_assert(kMaxWidth <= 32);
      int const lane_route = (tid & 31) < size ? group_route(g, tid & 31) : 0;
      uint8_t *const records = arena(a) + kRoutedOut + (size_t(tile) * 128 + row) * 16;
#pragma unroll
      for (int d = 0; d < 2; ++d)
        if (d == 0 || h0 + 1 < used)
#pragma unroll
          for (int n0 = 0; n0 < kChunk; n0 += 4) {
            uint32_t w[4][3];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              w[q][0] = bf16x2_rn(v[d][1][n0 + q] * alpha, v[d][0][n0 + q] * alpha);
              w[q][1] = bf16x2_rn(v[d][3][n0 + q] * alpha, v[d][2][n0 + q] * alpha);
              w[q][2] = bf16x2_rn(v[d][5][n0 + q] * alpha, v[d][4][n0 + q] * alpha);
            }
            record_store4_routed(records, lane_route, (h0 + d) * kChunk + n0, size,
                                 uint32_t(kRoutedOutRouteBytes), w, generation);
          }
    }
  }
}

template <int kStage>
__device__ __forceinline__ void drain_unit(Args const &a, Unit const &u, int base, int mask,
                                           float alpha, uint32_t tmem, uint32_t generation) {
  drain_unit_w<kStage>(a, u, base, mask, alpha, tmem, generation, u.width());
}
// The unit's FC1 or FC2 alpha (requested one queue entry ahead of its use).
__device__ __forceinline__ float unit_alpha(Args const &a, Unit const &u) {
  return (u.fc1() ? a.fc1_alpha : a.fc2_alpha)[group_expert(u.group())];
}
// The epilogue drains every unit in queue order as soon as its MMAs complete
// (the FC1 B chunks are the stager's, the FC2 B operands formatter warp 0's,
// so no drain waits behind a flag poll), following the queue one entry ahead
// for the next unit's alpha.
// The last FC2 pass's claim order (kLastPassOrder), built by the 128 epilogue
// warp threads once the group tables are imported (they idle until the CTA's
// first unit completes): a stable partition of the claim order by group
// width, N32 first, then N16, then N8. Thread x takes claim positions per x
// .. per x + per - 1 (per = ceil(G / 128)); the three bucket counts are
// scanned packed (ten bits each, G <= kMaxGroups < 1024) over the warp, then
// over the four warps. Every group gets exactly one position.
__device__ inline void build_last_pass_order() {
  int const tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  int const groups = group_total(), per = (groups + 127) / 128;
  int const k0 = min(groups, tid * per), k1 = min(groups, k0 + per);
  static_assert(kMaxGroups < 1024);
  auto bucket_bits = [](int width) { return width == kMaxWidth ? 0 : width == kWideN ? 10 : 20; };
  uint32_t mine = 0;
#pragma unroll 1
  for (int k = k0; k < k1; ++k)
    mine += 1u << bucket_bits(group_n(group_at(k)));
  uint32_t scan = mine;
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    uint32_t const other = __shfl_up_sync(0xffffffffu, scan, d);
    if (lane >= d)
      scan += other;
  }
  auto totals = smem_at<uint32_t>(kLastPassTotals);
  if (lane == 31)
    totals[warp] = scan;
  epilogue_sync();
  uint32_t before = scan - mine, all = 0;
#pragma unroll
  for (int w = 0; w < 4; ++w) {
    before += w < warp ? totals[w] : 0u;
    all += totals[w];
  }
  int n32 = int(before & 1023u), n16 = int(all & 1023u) + int((before >> 10) & 1023u);
  int n8 = int(all & 1023u) + int((all >> 10) & 1023u) + int((before >> 20) & 1023u);
  auto order = smem_at<uint16_t>(kLastPassOrder);
#pragma unroll 1
  for (int k = k0; k < k1; ++k) {
    int const g = group_at(k), width = group_n(g);
    int const position = width == kMaxWidth ? n32++ : width == kWideN ? n16++ : n8++;
    order[position] = uint16_t(g);
  }
  epilogue_sync();
  if (tid == 0)
    arrive_bar(bar(kBarLastPassOrder));
}
template <int kStage>
__device__ inline void routed_epilogue(Args const &a, uint32_t tmem, uint32_t generation) {
  build_last_pass_order();
  // FC2 kernel: the epilogue drains only units whose B operands followed the
  // FC1 kernel's completion; it waits for it too (FC1: done before).
  pdl_wait();
  Unit cur = queue_read(0);
  if (!cur.valid())
    return;
  float alpha = unit_alpha(a, cur);
  // acct: the issuer's accumulator bookkeeping, replayed.
  Acct acct;
  for (int i = 0;; ++i) {
    Unit const next = queue_read(i + 1);
    float const next_alpha = next.valid() ? unit_alpha(a, next) : 0.f;
    int const region = acct.region(cur), base = Acct::base(cur, region), mask = 1 << region;
#pragma unroll
    for (int b = 0; b < 2; ++b)
      if ((mask >> b) & 1)
        wait_bar(bar(kBarAccFull + b * 8), acct.uses[b] & 1);
    fence_after();
    drain_unit<kStage>(a, cur, base, mask, alpha, tmem, generation);
    acct.advance(cur, region);
    if (!next.valid())
      break;
    cur = next;
    alpha = next_alpha;
  }
}
} // namespace moe_b17_32::kernels
