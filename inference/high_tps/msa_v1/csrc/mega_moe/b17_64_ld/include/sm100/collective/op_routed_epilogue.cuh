#pragma once
#include "include/sm100/collective/op_routed.cuh"

namespace mega_moe_b17_64_ld::kernels {
// ---- FC1 B stager: consumer warps 4-7 (one warpgroup, TMEM lane quadrants
// 0-3), so the B staging never waits behind an accumulator drain ----
// FC1 B chunk j of group g: N8 -> K half j (16-byte pieces 96j..96j+95 of
// each row), four pages; N16 -> K quarter j (pieces 48j..48j+47), two pages;
// N32 -> K eighth j (pieces 24j..24j+23), one page. The values are K-major
// with the 128-byte swizzle, page by page: page pp of the chunk at pp (N / 8)
// 3 KiB, then per eight-column atom a (3 KiB apart) its three K256 panels
// (1 KiB apart) of eight 128-byte rows (column n in row n % 8, 16-byte piece
// c at (c ^ n % 8) 16), the A operand's form. They are gathered from the
// packed rows by the tensor engine (request_values), straight into the
// buffer, once it is free. Padded columns are zero; the chunk's K64 scale
// words go to the resident scale columns of every lane group (lane n holds
// column n): requested into registers (load_scales) two chunks ahead of the
// buffer they wait for and stored once it is free (store_scales). x = the
// thread's index in the stager warpgroup. Scale words: a chunk's K64 groups
// per column (N32: 12, N16: 24, N8: 48 words) are split into 32 / N parts of
// 12 words (part r: words 12r..12r+11), which lane n of every lane quadrant
// stores to columns 24r.. by way of the staging slot.
__device__ __forceinline__ void stager_sync() { asm volatile("bar.sync 5,128;" ::: "memory"); }
// Threads x < 96: 16-byte piece x % P of column x / P's scale words of the
// chunk (P = 96 / N pieces per column), requested once for the warpgroup.
struct Chunk {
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
// The unit's token list (stager_list): column n's call token, kMaxTokens past
// the group's size.
__device__ __forceinline__ uint16_t *stager_list(int unit) {
  return smem_at<uint16_t>(kStagerList) + (unit & 1) * kMaxWidth;
}
__device__ inline void load_scales(uint8_t *slab, uint16_t const *list, int size, int width, int j,
                                   int x, Chunk &k) {
  int const first = j * chunk_row_chunks(width), shift = chunk_shift(width);
  // One scale word per K64 group (two 16-byte chunks), four per uint4: the
  // chunk's 96 pieces (3 (32 / N) per column) once, thread x < 96 piece
  // x % P of column x / P, adjacent threads adjacent pieces of one row.
  static_assert((kFc1QuarterChunks / 2) / 8 == 3);
  if (x < 96) {
    int const column = (x >> (5 - shift)) / 3, ps = x - column * (96 >> shift);
    k.s = column < size ? *(reinterpret_cast<uint4 const *>(routed_input_sf(slab) +
                                                            size_t(list[column]) * (H / 16)) +
                            first / 8 + ps)
                        : make_uint4(0, 0, 0, 0);
  }
}
// The chunk's 96 128-byte lines (L = n + N l: line l of column n's chunk
// range) as 24 gathers of four columns' line (512 bytes each) into buffer qb,
// completing on its READY barrier: lanes 0..5 of each stager warp issue one
// (gather i = 6 w + lane: line l = i / (N / 4), columns 4q..4q+3 for q = i %
// (N / 4)), lane 0 of warp 0 first expects the chunk's bytes (a gather that
// lands before it leaves the transaction count transiently negative; the
// phase cannot complete before every arrival). The four rows land as rows
// 4 (q & 1)..+3 of atom (l / 3) (N / 8) + q / 2, panel l % 3: the tensor
// engine's 128-byte swizzle follows the shared-memory address, so the
// destination's 512-byte offset gives column n the row phase n % 8 of the
// layout above. A padded column names row kMaxTokens (past the tensor:
// zeros).
constexpr int kChunkGathers = 96 / 4, kGathersPerWarp = kChunkGathers / 4;
static_assert(kChunkGathers * 512 == kFc1QuarterBytes && kGathersPerWarp * 4 == kChunkGathers);
__device__ __forceinline__ void request_values(CUtensorMap const *map, uint16_t const *list,
                                               int size, int width, int j, int qb, int x,
                                               uint32_t ready) {
  int const warp = x >> 5, lane = x & 31;
  if (x == 0)
    expect_bytes(ready, kFc1QuarterBytes);
  if (lane < kGathersPerWarp) {
    int const shift = chunk_shift(width), i = warp * kGathersPerWarp + lane;
    int const l = i >> (shift - 2), q = i & ((width >> 2) - 1);
    int rows[4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
      rows[r] = 4 * q + r < size ? int(list[4 * q + r]) : kMaxTokens;
    int const pp = l / 3, panel = l - 3 * pp, atom = pp * (width >> 3) + (q >> 1);
    uint8_t *const dst = dynamic_smem() + kFc1Input + qb * kFc1QuarterBytes +
                         (atom * 3 + panel) * 1024 + (q & 1) * 512;
    tensor_gather4(dst, map, (j * (96 >> shift) + l) * 128, rows[0], rows[1], rows[2], rows[3],
                   ready);
  }
}
__device__ inline void store_scales(int width, int j, int x, Chunk const &k, uint32_t tmem, int c) {
  int const lane = x & 31;
  int const first = j * chunk_row_chunks(width), shift = chunk_shift(width);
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
// warps and the gathers' expect-tx arrival): its tensor-memory scale stores
// ordered before its arrival, and its staging-slot accesses before the later
// async-proxy writes of that region (FC2 B buffer 1), with no barrier across
// the stager warps.
__device__ __forceinline__ void stager_staged(uint32_t barrier) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  fence_before();
  __syncwarp();
  if ((threadIdx.x & 31) == 0)
    arrive_bar(barrier);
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
// One staged chunk: its buffer free, its value gathers, its scale words. The
// warm-up pass (dry) gathers into FC1 B buffer 2 only (buffers 0-1 hold the
// router's warp partials while it runs) and completes on its own barrier.
__device__ __forceinline__ void stage_chunk(CUtensorMap const *map, uint16_t const *list, int size,
                                            int width, int j, int chunks, int prev_chunks, int c,
                                            int x, Chunk const &k, uint32_t tmem, bool dry) {
  int const qb = dry ? kFc1Buffers - 1 : c % kFc1Buffers;
  uint32_t const ready = dry ? bar(kBarStageWarm) : bar(kBarB + qb * 8);
  wait_fc1_buffer(c, j, chunks, prev_chunks);
  request_values(map, list, size, width, j, qb, x, ready);
  store_scales(width, j, x, k, tmem, c);
  stager_staged(ready);
}
// Until every call token's packed input is confirmed (kBarInputs, relayed by
// consumer warp 6), the stager confirms the packed-input flags of the tokens a
// unit reads: one poller per distinct flag line (thread n < size column n's,
// except the peer group's columns after the first of them: they all share the
// peer group's one line, which every routed CTA's stager polls until the
// peer's pack is published), relaxed polls, then an acquire fence; a
// warpgroup barrier then orders them before every gather and scale load. The
// decision is the warpgroup's (one barrier reduction), so every stager thread
// takes the same path. Returns whether every input is confirmed.
__device__ inline bool confirm_inputs(Args const &a, uint16_t const *list, int size, int x,
                                      uint32_t generation) {
  uint32_t ready;
  asm volatile("{ .reg .pred q, r; mbarrier.test_wait.parity.acquire.cta.shared::cta.b64 q,[%1],0; "
               "bar.red.and.pred r, 5, 128, q; selp.u32 %0, 1, 0, r; }"
               : "=r"(ready)
               : "r"(bar(kBarInputs))
               : "memory");
  if (!ready) {
    // A unit's columns are this group's tokens first, then the other group's
    // (the route placement's order), so the peer columns are its last ones.
    static_assert(kMaxWidth <= 32);
    uint32_t const *flag = nullptr;
    if (x < size) {
      int const own = own_group(a), t = list[x];
      if (token_group(a, t) == own || x == 0 || token_group(a, list[x - 1]) == own)
        flag = input_flag(a, t);
    }
    if (flag)
      for (;;) {
        uint32_t value;
        asm volatile("ld.relaxed.sys.global.u32 %0,[%1];" : "=r"(value) : "l"(flag) : "memory");
        if (int32_t(value - generation) >= 0)
          break;
        __nanosleep(64);
      }
    asm volatile("fence.acquire.sys;" ::: "memory");
    stager_sync();
  }
  // Rows acquired through the generic proxy are read by the gathers (async
  // proxy).
  asm volatile("fence.proxy.async.global;" ::: "memory");
  return ready != 0;
}
// The first unit of a CTA with early pages (early_first_unit: its first
// ticket t is the single FC1 tile t % 6 of its domain's prefix group t / 6,
// the first split of that domain's region-1 expert e of rank t / 6) is staged
// before the groups are built: once every route record is adopted
// (kBarAdopted), its token list follows from the expert's token mask exactly
// as the route placement orders the expert's routes (this group's tokens,
// then the other group's, each in token order; the first split holds the
// first min(count, 32) routes, width_bucket of that its MMA width), so its
// first chunks are staged while the epilogue warps still build the tables.
// Warp 0 of the stager writes the list (unit 0's, its size at kStagerSize)
// and then, its reads of the token masks ordered before the async-proxy
// writes that later reuse their region (FC2 B operands), arrives on GROUPS
// (every CTA, whether it stages early or not). Returns the size (0: none).
// The warm-up pass (dry, routed_stage) runs the same instructions before the
// routes exist: it neither waits for the adoption nor arrives on GROUPS, and
// its list (from whatever the token masks hold: any values) is rewritten here
// by the real pass before anything reads it.
__device__ inline int stage_first_unit(Args const &a, bool dry) {
  int const x = int(threadIdx.x) & 127, lane = x & 31;
  if (!dry)
    wait_bar(bar(kBarAdopted), 0);
  // Every warp is converged before the warpgroup barriers below.
  __syncwarp();
  bool const early = dry || early_first_unit();
  if (x < 32) {
    if (early) {
      // Warp-parallel over the expert's mask words: lane w < words counts word
      // w's routes of this group's and of the other group's tokens, two warp
      // scans give each word's first list positions, and each lane writes its
      // word's routes there (positions below 32 only): one load per lane
      // instead of a serial pass over the words.
      int const e = dry ? 0 : cold_expert(cta_home(), first_ticket() / kFc1Units),
                words = (a.tokens + 63) / 64;
      auto masks = smem_at<unsigned long long>(kExpertMask);
      auto own_words = smem_at<unsigned long long>(kOwnWords);
      unsigned long long const m = lane < words ? masks[E * lane + e] : 0ull;
      unsigned long long const ow = lane < words ? own_words[lane] : 0ull;
      unsigned long long mo = m & ow, mx = m & ~ow;
      int const po = __popcll(mo), px = __popcll(mx);
      int so = po, sx = px;
#pragma unroll
      for (int d = 1; d < 32; d <<= 1) {
        int const ao = __shfl_up_sync(0xffffffffu, so, d), ax = __shfl_up_sync(0xffffffffu, sx, d);
        if (lane >= d) {
          so += ao;
          sx += ax;
        }
      }
      int const own_total = __shfl_sync(0xffffffffu, so, 31),
                other_total = __shfl_sync(0xffffffffu, sx, 31);
      int const size = min(own_total + other_total, kMaxWidth);
      uint16_t *const list = stager_list(0);
      if (lane >= size)
        list[lane] = uint16_t(kMaxTokens);
      int pos = so - po;
#pragma unroll 1
      for (; mo != 0ull && pos < kMaxWidth; mo &= mo - 1ull)
        list[pos++] = uint16_t(64 * lane + __ffsll(static_cast<long long>(mo)) - 1);
      pos = own_total + sx - px;
#pragma unroll 1
      for (; mx != 0ull && pos < kMaxWidth; mx &= mx - 1ull)
        list[pos++] = uint16_t(64 * lane + __ffsll(static_cast<long long>(mx)) - 1);
      if (lane == 0)
        *smem_at<int>(kStagerSize) = size;
    }
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    __syncwarp();
    if (lane == 0 && !dry)
      arrive_bar(bar(kBarGroups));
  }
  if (!early)
    return 0;
  stager_sync();
  return dry ? 0 : *smem_at<int>(kStagerSize);
}
// The stager follows the stager queue (the CTA's FC1 units in queue order)
// and stages every FC1 chunk of the CTA in order (chunk c in buffer c % 3),
// the scale words of the next two chunks of the unit in flight (a unit has an
// even number of chunks: two at a time); at the end marker it returns (the
// kernel then retires the routed inputs, retire_routed_inputs, and the
// stager warps push combine segments, op_push_global). It never waits on the
// stager queue while a chunk of the current unit is unstaged: the next FC1
// unit is claimed only once the current unit's MMAs are under way. Each
// unit's token list is written once (warp 0 of the stager, from the group's
// route slots) and read by every chunk of it. An early first unit
// (stage_first_unit) is staged from its mask-derived list before its queue
// entry exists; the entry (the same unit) is read once its first two chunks
// are staged. Returns the CTA's chunk count.
// The stager's once-per-call code (its first unit: the token list, input
// confirmation, the first chunks' scale loads, gathers and scale stores) runs
// cold, at about one instruction-cache line fill per line, between the route
// adoption and the CTA's first B chunk (the first MMAs wait for it). So on the
// router CTAs that select no route (their producer warps idle from their
// token-chunk stores to the router's retirement) the producer warps first run
// this code as a warm-up pass (dry): the same instructions (one out-of-line
// copy for both passes) over one N8 unit of no columns, with no effect: its
// gathers read padded rows (zeros) into FC1 B buffer 2 (the router's partials
// occupy buffers 0-1), its scale words are zero and go to its staging slots and
// the resident scale columns, all rewritten before any MMA reads them; its list
// is unit 1's, rewritten before unit 1 reads it; it completes on its own
// barrier (kBarStageWarm), awaited here. The producers then build the groups,
// so the warm-up ends before the route adoption that the real pass waits for,
// and its uses of the stager's named barrier precede the stager warps' first.
// x = the thread's index in its warpgroup (stager or producer warps: the
// tensor-memory lane quadrant of warp x / 32 either way).
__device__ __noinline__ int routed_stage(KernelArgs const &kargs, uint32_t tmem,
                                         uint32_t generation, bool dry) {
  Args const &a = kargs.a;
  int const x = int(threadIdx.x) & 127;
  uint8_t *const slab = packed_slab(arena(a), generation & 1u);
  CUtensorMap const *const map = &kargs.maps.map[(generation & 1u) ? RoutedInput1 : RoutedInput0];
  int c = 0, prev_chunks = 0;
  bool inputs = false;
  // The call's packed inputs are confirmed by consumer warp 6 (kBarInputs)
  // well before the routes are adopted: every stager thread acquires them and
  // orders them before its gathers (async proxy) here, while it waits for the
  // adoption anyway, so the first chunk's gathers and scale loads follow the
  // token list at once (confirm_inputs then has nothing left to confirm).
  if (!dry) {
    wait_bar(bar(kBarInputs), 0);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    inputs = true;
  }
  int const first_size = stage_first_unit(a, dry);
#pragma unroll 1
  for (int k = 0;; ++k) {
    bool const early = k == 0 && first_size > 0;
    int width, size;
    // The warm-up's list is unit 1's (written again before unit 1 reads it).
    uint16_t *const list = stager_list(k + int(dry));
    if (early) {
      size = first_size;
      width = width_bucket(size);
    } else {
      Unit const u = dry ? Unit{kChunk} : stager_read(k);
      if (!u.valid())
        break;
      int const g = u.group();
      width = u.width();
      size = dry ? 0 : group_size(g);
      if (x < 32)
        list[x] = uint16_t(x < size ? group_route(g, x) / K : kMaxTokens);
      stager_sync();
    }
    int const chunks = fc1_chunks(width);
    if (!inputs)
      inputs = confirm_inputs(a, list, size, x, generation);
    // The unit's first two chunks' scale words are requested by the loop's
    // first pass (j = -2, no stores): one copy of each load in the stream's
    // instruction working set. The pair's two chunks are staged by one call
    // site in a rolled loop (one copy of the staging code, fetched once: the
    // CTA's first chunk fetches it cold, its second runs it warm); chunk j + h
    // takes its words from p (h = 0) or q (h = 1) by select, both requested a
    // pair earlier.
    Chunk p, q;
#pragma unroll 1
    for (int j = -2; j < chunks; j += 2) {
      if (j >= 0) {
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
          Chunk const k = {h ? q.s : p.s};
          stage_chunk(map, list, size, width, j + h, chunks, prev_chunks, c, x, k, tmem, dry);
          ++c;
        }
        // An early unit's queue entry (pushed once the groups are built).
        if (early && j == 0)
          stager_read(0);
      }
      if (j + 2 < chunks)
        load_scales(slab, list, size, width, j + 2, x, p);
      if (j + 3 < chunks)
        load_scales(slab, list, size, width, j + 3, x, q);
    }
    prev_chunks = chunks;
    if (dry)
      break;
  }
  // The warm-up's zero gathers into FC1 B buffer 2 have landed and every
  // arrival on its barrier is in (a single-use barrier, never re-armed).
  if (dry)
    wait_bar(bar(kBarStageWarm), 0);
  return c;
}
// The call's packed routed input (FC1 B source) is read only by the FC1 B
// stagers (their gathers and scale loads): once every routed CTA's stager has
// staged its last chunk (each takes a completion ticket after its warps'
// scale loads have returned and its last gathers have landed: every earlier
// chunk's gathers landed before its buffer was reused), the last one drops
// the call's routed input rows from L2 without writing them back (the slab is
// rewritten two calls later; a write-back would compete with the FC2 weight
// stream). The ticket is acq_rel: every other stager's reads precede the
// drops.
__device__ inline void retire_routed_inputs(Args const &a, int routed, uint32_t generation,
                                            int chunks) {
  int const x = int(threadIdx.x) - (kConsumers - 128);
  if (x == 0)
#pragma unroll 1
    for (int cc = max(0, chunks - kFc1Buffers); cc < chunks; ++cc)
      wait_bar(bar(kBarB + (cc % kFc1Buffers) * 8), (cc / kFc1Buffers) & 1);
  stager_sync();
  uint32_t last = 0;
  if (x == 0) {
    uint32_t ticket;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0,[%1],1;"
                 : "=r"(ticket)
                 : "l"(staged_counter(a, generation & 1u))
                 : "memory");
    last = ticket == uint32_t(routed - 1) ? 1u : 0u;
  }
  uint32_t any;
  asm volatile("{ .reg .pred p, q; setp.ne.u32 p, %1, 0; bar.red.or.pred q, 5, 128, p; "
               "selp.u32 %0, 1, 0, q; }"
               : "=r"(any)
               : "r"(last)
               : "memory");
  if (!any)
    return;
  uint8_t *const slab = packed_slab(arena(a), generation & 1u);
  int const value_lines = a.tokens * (H / 2 / 128), scale_lines = a.tokens * (H / 16 / 128);
  static_assert((H / 2) % 128 == 0 && (H / 16) % 128 == 0);
#pragma unroll 1
  for (int l = x; l < value_lines; l += 128)
    discard_line(routed_input(slab) + size_t(l) * 128);
#pragma unroll 1
  for (int l = x; l < scale_lines; l += 128)
    discard_line(routed_input_sf(slab) + size_t(l) * 128);
}
// x * s and y * s in one packed FP32x2 multiply: two IEEE round-to-nearest
// products (subnormals kept, no flush), the values of two scalar multiplies.
__device__ __forceinline__ void scale_pair(float &x, float &y, float s) {
  uint64_t p = uint64_t(__float_as_uint(x)) | (uint64_t(__float_as_uint(y)) << 32);
  uint64_t const ss = uint64_t(__float_as_uint(s)) | (uint64_t(__float_as_uint(s)) << 32);
  asm("mul.rn.f32x2 %0,%0,%1;" : "+l"(p) : "l"(ss));
  x = __uint_as_float(uint32_t(p));
  y = __uint_as_float(uint32_t(p >> 32));
}
// Round-to-nearest-even FP32 -> BF16 pair in one hardware conversion.
__device__ __forceinline__ uint32_t bf16x2_rn(float hi, float lo) {
  uint32_t r;
  asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}

// Drain unit i (its MMAs have completed): FC1 activates and quantizes its 64
// channels per tile into the group's intermediate and publishes them; FC2
// writes the BF16 alpha-scaled route rows as flag-in-data records.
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
// One copy for every width (N8, N16, N32: one, two or four blocks of eight
// columns).
__device__ inline void drain_unit_w(Args const &a, Unit const &u, int base, int mask, float alpha,
                                    uint32_t tmem, uint32_t generation, int width) {
  int const tid = threadIdx.x, warp = tid / 32;
  float *const bridge = smem_at<float>(kBridge);
  int const g = u.group(), tile = u.tile();
  uint32_t const acc = tmem + kAcc + base + lane_base(warp);
  int const row = tid; // accumulator row = TMEM lane
  if (u.fc1()) {
    // Accumulator row 16 a + 8 h + j holds channel tile * 64 + 8 a + j of the
    // gate (h = 0) or up (h = 1) rows (the RoutedFc1Lo/Hi atom order). The
    // bridge holds kBridgeCols columns, one eight-column block per round;
    // every used block of a tile is loaded before its rounds, and the
    // accumulator is released after the last tile's loads. Epilogue warp w
    // quantizes the NVFP4 block of channels 16w..16w+15 of every column (four
    // lanes per block and column, below); the values, roundings and stored
    // bytes are those of the per-channel form.
    // Only the column blocks holding routes are drained: a padded block's
    // intermediate columns are never read by the group's FC2 drains (their
    // FC2 columns are computed but never stored).
    int const warp = tid / 32, lane = tid & 31;
    int const used = (group_size(g) + kChunk - 1) / kChunk;
    uint8_t *const group_mid = mid(a, g);
    constexpr int kRoundBlocks = kBridgeCols / kChunk;
    // A tile pair drains its two tiles in turn (tile t's accumulator first,
    // then tile t + 1's, N columns after it), then publishes both.
    float *const wbridge = bridge + warp * kBridgeWarp;
    int const tiles = u.paired() ? 2 : 1;
#pragma unroll 1
    for (int ti = 0; ti < tiles; ++ti) {
      int const tile_i = tile + ti;
      // Every used block of eight columns of the tile in one tensor-memory
      // round trip (at most 32 values per thread), then (after the last tile's
      // loads) the accumulator buffer is released before any bridge round.
      float acc_v[kMaxWidth / kChunk][kChunk];
#pragma unroll
      for (int h = 0; h < kMaxWidth / kChunk; ++h)
        if (h < used)
          asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 "
                       "{%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                       : "=f"(acc_v[h][0]), "=f"(acc_v[h][1]), "=f"(acc_v[h][2]), "=f"(acc_v[h][3]),
                         "=f"(acc_v[h][4]), "=f"(acc_v[h][5]), "=f"(acc_v[h][6]), "=f"(acc_v[h][7])
                       : "r"(acc + uint32_t(ti * width + h * kChunk))
                       : "memory");
      tmem_wait_load();
      if (ti == tiles - 1)
        release_acc(mask);
      // The rounds (one eight-column block each) run in a rolled loop (one copy
      // of the round body in the stream's instruction working set); round h0's
      // block is picked from the loaded values by select.
      static_assert(kRoundBlocks == 1 && kMaxWidth / kChunk == 4);
      // Warp w's lane quadrant holds the gate and up rows of channels
      // 16w..16w+15 (lane 16 a + 8 h + j: channel 16w + 8 a + j, gate h = 0, up
      // h = 1), so each warp pairs them in its own bridge: no epilogue-wide
      // barrier per round.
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
          // The previous round's bridge reads are done (this warp's own; the
          // first tile's last round before the second tile's first).
          if (h > 0 || ti > 0)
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
          int const n = (h0 + d) * kChunk + nl, i = tile_i * 64 + c0;
          uint8_t *const dst =
              group_mid + (n >> 3) * kFc2Block + (i / 32) * 128 + (n & 7) * 16 + (i % 32) / 2;
          *reinterpret_cast<uint16_t *>(dst) = uint16_t(bytes);
          if (part == 0) {
            // Column n's scale word `tile_i` (byte `warp`) in its cp-format
            // panel, and a zero byte of the unused word after it.
            uint8_t *const word =
                group_mid + kMidPanels + (tile_i >> 1) * 512 + n * 16 + (tile_i & 1) * 8 + warp;
            word[0] = code;
            word[4] = 0;
          }
        }
      }
    }
    asm volatile("fence.proxy.async.global;" ::: "memory");
    epilogue_sync();
    // One release fence publishes the unit's tiles (one flag each): release
    // only (this thread acquires nothing here, so no L1 invalidation).
    if (threadIdx.x == 0) {
      asm volatile("fence.release.gpu;" ::: "memory");
      for (int ti = 0; ti < tiles; ++ti)
        asm volatile("st.relaxed.gpu.global.u32 [%0],%1;" ::"l"(mid_flag(a, g, tile + ti)),
                     "r"(generation)
                     : "memory");
    }
  } else {
    // Six accumulators of N columns: accumulator m = 2p + r holds rows
    // 768u + 256p + 2 lane + r (page p, row tile r); read eight columns at a
    // time (only the blocks holding routes) and rounded to the BF16
    // alpha-scaled record words at once, so the accumulators are released
    // (the next unit's MMAs may start) before any record is stored.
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
            // The alpha scaling multiplies adjacent columns of one
            // accumulator in one packed FP32x2 instruction (two IEEE
            // round-to-nearest products: the scalar products' values).
#pragma unroll
            for (int m = 0; m < 6; ++m) {
              scale_pair(v[d][m][n0], v[d][m][n0 + 1], alpha);
              scale_pair(v[d][m][n0 + 2], v[d][m][n0 + 3], alpha);
            }
            uint32_t w[4][3];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
              w[q][0] = bf16x2_rn(v[d][1][n0 + q], v[d][0][n0 + q]);
              w[q][1] = bf16x2_rn(v[d][3][n0 + q], v[d][2][n0 + q]);
              w[q][2] = bf16x2_rn(v[d][5][n0 + q], v[d][4][n0 + q]);
            }
            record_store4_routed(records, lane_route, (h0 + d) * kChunk + n0, size,
                                 uint32_t(kRoutedOutRouteBytes), w, generation);
          }
    }
  }
}

__device__ __forceinline__ void drain_unit(Args const &a, Unit const &u, int base, int mask,
                                           float alpha, uint32_t tmem, uint32_t generation) {
  drain_unit_w(a, u, base, mask, alpha, tmem, generation, u.width());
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
// warp threads once the groups are built (they idle until the CTA's first
// unit completes): per locality domain d (positions from its first group
// start_d), a stable partition of the domain's claim order by group width,
// N32 first, then N16, then N8 (a split expert's narrower last group with its
// full ones). Thread x takes claim positions per x .. per x
// + per - 1 (per = ceil(G_d / 128)); the three bucket counts are scanned
// packed (ten bits each, G <= kMaxGroups < 1024) over the warp, then over the
// four warps. Every group gets exactly one position.
__device__ inline void build_last_pass_order() {
  int const tid = threadIdx.x, lane = tid & 31, warp = tid / 32;
  int const g0 = domain_groups0(), total = group_total();
  static_assert(kMaxGroups < 1024);
  auto bucket_bits = [](int width) { return width == kMaxWidth ? 0 : width == kWideN ? 10 : 20; };
  // A split expert's further groups follow its first ones in the claim order
  // (adjacent positions); its narrower last split goes with them (the bucket
  // of the widest group of the run), so the expert's last FC2 units are
  // claimed together and share the unit's weight pages in L2.
  auto bucket_of = [](int k, int start, int g) {
    int width = group_n(g);
    if (width != kMaxWidth && k > 0) {
      int const prev = group_at(k - 1, start);
      if (group_expert(prev) == group_expert(g) && group_n(prev) == kMaxWidth)
        width = kMaxWidth;
    }
    return width;
  };
  auto totals = smem_at<uint32_t>(kLastPassTotals);
  auto order = smem_at<uint16_t>(kLastPassOrder);
#pragma unroll 1
  for (int d = 0; d < 2; ++d) {
    int const start = d ? g0 : 0, groups = d ? total - g0 : g0, per = (groups + 127) / 128;
    int const k0 = min(groups, tid * per), k1 = min(groups, k0 + per);
    uint32_t mine = 0;
#pragma unroll 1
    for (int k = k0; k < k1; ++k)
      mine += 1u << bucket_bits(bucket_of(k, start, group_at(k, start)));
    uint32_t scan = mine;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
      uint32_t const other = __shfl_up_sync(0xffffffffu, scan, s);
      if (lane >= s)
        scan += other;
    }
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
#pragma unroll 1
    for (int k = k0; k < k1; ++k) {
      int const g = group_at(k, start), width = bucket_of(k, start, g);
      int const position = width == kMaxWidth ? n32++ : width == kWideN ? n16++ : n8++;
      order[start + position] = uint16_t(g);
    }
    // Every thread's reads of the totals precede the next domain's stores.
    epilogue_sync();
  }
  if (tid == 0)
    arrive_bar(bar(kBarLastPassOrder));
}
__device__ inline void routed_epilogue(Args const &a, uint32_t tmem, uint32_t generation) {
  build_last_pass_order();
  Unit cur = queue_read(0);
  if (!cur.valid())
    return;
  float alpha = unit_alpha(a, cur);
  // acct: the issuer's accumulator bookkeeping, replayed.
  Acct acct;
  for (int i = 0;; ++i) {
    Unit const next = queue_read(i + 1);
    float const next_alpha = next.valid() ? unit_alpha(a, next) : 0.f;
    int const base = acct.base(cur), mask = acct.mask(cur);
#pragma unroll
    for (int b = 0; b < 2; ++b)
      if ((mask >> b) & 1)
        wait_bar(bar(kBarAccFull + b * 8), acct.uses[b] & 1);
    fence_after();
    drain_unit(a, cur, base, mask, alpha, tmem, generation);
    acct.advance(cur);
    if (!next.valid())
      break;
    cur = next;
    alpha = next_alpha;
  }
}
} // namespace mega_moe_b17_64_ld::kernels
