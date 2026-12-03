// NEXTN-GLUE Q8: tile-local last-arriver fold and lossless TILETAG33 all-gather.
// NORM CTAs 0..15 keep the page-ring form's NORM math. GEMM CTAs 16..127 load packed BF16
// weight fragments directly into registers while a service warp stages B.
// Eight split CTAs publish FP32 partials to a per-tile acq_rel counter; the last one
// rounds h once and sends thirty-two tagged eight-BF16 payloads plus one sign/epoch sidecar.
// The seven non-winning GEMM CTAs become receivers; NORM CTAs exit after publishing their rows.
// Two parity banks and a bit toggled at each bank reuse prevent stale payload acceptance.
// All calls recompute current inputs; no activation, partial or output survives as cached work.
#pragma once
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_sync.cuh"

namespace m3 {
namespace glue {

// ---- CTA role map
// -----------------------------------------------------------------------------------------------
constexpr int kNormCtas = 2 * kQ; // (token, half) jobs
constexpr int kGemmCtaBase = kNormCtas;
constexpr int kOwnerCtaBase = kGemmCtaBase + kGemmCtas; // 128 (Q = 8) / 114 (Q = 1)
constexpr int kTailCtaBase = kOwnerCtaBase + kQ;
constexpr int kIdleCtaBase = kOwnerCtaBase;
static_assert(kIdleCtaBase == kGrid, "the launch contains exactly NORM and GEMM CTAs");
__host__ __device__ constexpr bool is_norm_cta(int cta) { return cta < kNormCtas; }
__host__ __device__ constexpr bool is_gemm_cta(int cta) {
  return cta >= kGemmCtaBase && cta < kGemmCtaBase + kGemmCtas;
}

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; ring at the top)
// ----------------------------- GEMM CTAs: only the 8-warp FP32 fold bank is live; B is read
// directly from the current-call arena rows.
constexpr uint32_t kActOff = 0;              // no live async B destination
constexpr uint32_t kActStride = kAbRowBytes; // arena's padded paired-fragment row
constexpr uint32_t kFoldOff = uint32_t(kQ) * kActStride; // f32 [8 warp][8 tok][32 rows]
constexpr uint32_t kFoldBytes = uint32_t(kConsumerWarps) * 8 * kTileRows * 4;
// NORM CTAs (never stage a B window): the gathered / hidden BF16 row, the gamma row, the statistic
// scratch.
constexpr uint32_t kNormXOff = 0;                    // bf16 [kH] embedding row or prev_hidden row
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 2; // bf16 [kH] gamma
constexpr uint32_t kNormRedOff =
    uint32_t(kH) * 4; // f32 [96]: warp sum-of-squares partials, rs at [64]
constexpr uint32_t kNormScratchEnd = kNormRedOff + 96 * 4; // 29056
// Publisher scratch stays below and disjoint from the fold bank.
constexpr uint32_t kRecWordsOff = 0; // u32[128]: exact h pairs
constexpr uint32_t kTileElectOff =
    kRecWordsOff + kQ * kTileRows * 2; // u32: CTA-uniform arrival ordinal
constexpr uint32_t kScratchRaw =
    (kFoldOff + kFoldBytes) > kNormScratchEnd ? (kFoldOff + kFoldBytes) : kNormScratchEnd;
constexpr uint32_t kScratchBytes = (kScratchRaw + 127u) & ~127u; // ring base (128-B aligned)
static_assert(kTileElectOff + 4 <= kFoldOff, "publisher scratch stays below the fold bank");
static_assert(kActStride == kAbRowBytes && uint32_t(kQ) * kActStride == kAbSplitBytes,
              "arena and shared GEMM B-window layouts must be byte-identical");
static_assert((kActStride & 15) == 0 && (kFoldOff & 15) == 0 && (kNormGammaOff & 15) == 0,
              "16-B aligned staging");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kScratchBytes; // weights load directly into registers
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");

// ---- inactive page-pool helpers (direct-A execution does not call them)
// -----------------------------------
struct Ring {
  uint32_t ring_s; // shared address of slot 0
  uint32_t full_s; // full[0]  (full[s] = full_s + 8 s)
};
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
struct RingConsumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item & (kRingSlots - 1);
    ring_mbar_wait(ring.full_s + slot * 8, (item >> 2) & 1u);
    return ring.ring_s + slot * kRingSlotBytes;
  }
  __device__ __forceinline__ void advance() { ++item; }
};
struct RingProducer { // executed by ONE thread (producer warp 8 lane 0)
  Ring ring;
  uint32_t item;
  uint64_t policy;
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    ++item;
  }
};

__device__ __forceinline__ void mbar_arrive_release_cta(uint32_t bar) {
  asm volatile("mbarrier.arrive.release.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory");
}

// One aligned 256-bit lane record contains two adjacent k16 A fragments. Consecutive lanes cover
// one contiguous 1024-byte fragment pair. The current-call stream bypasses L1 and retains
// evict-first in L2.
struct WideAFragment {
  uint4 even;
  uint4 odd;
};
__device__ __forceinline__ WideAFragment load_a_pair(const void *src, uint64_t policy) {
  WideAFragment v;
  asm volatile(
      "ld.global.L1::no_allocate.L2::cache_hint.v8.u32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
      : "=r"(v.even.x), "=r"(v.even.y), "=r"(v.even.z), "=r"(v.even.w), "=r"(v.odd.x),
        "=r"(v.odd.y), "=r"(v.odd.z), "=r"(v.odd.w)
      : "l"(src), "l"(policy)
      : "memory");
  return v;
}

// One aligned 128-bit direct load supplies both adjacent m16n8k16 B fragments for this lane.  B
// bypasses L1 but is unhinted in L2 because fourteen output tiles reuse the current-call operand
// rows; immutable A stays evict-first.
__device__ __forceinline__ uint4 load_b_pair(const uint8_t *arena, int split, int pair, int lane) {
  const void *src =
      arena + arena::ab_off(split, lane >> 2) + size_t(pair) * 64u + size_t(lane & 3) * 16u;
  uint4 v;
  asm volatile("ld.global.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(src)
               : "memory");
  return v;
}

// ---- NORM job: all 256 consumers own three vectors; threads 0..127 own a fourth
// ------------------------------- v = FP32 of the staged BF16 row (the embedding row of tokens[t],
// or prev_hidden[t]); v = 0 when half == 0 and positions[t] == 0 (no gather issued; the arithmetic
// below then yields exactly the reference's 0 * rs * (1 + g) = +-0). mean = sum v^2 / H in FP32
// (fixed association: per-thread 4 accumulators -> warp xor tree -> 7 warp partials -> 32-lane
// shfl_down tree, * RN(1/H)); rs = rsqrtf(mean + eps) (the permitted x^-1/2 approximation point); n
// = B(RN(RN(v * rs) * RN(1 + g))) -> arena kAb[t][half * kH + ...] (BF16, exactly ONE rounding).
// The two BF16 rows were staged by the producer thread at kernel entry (nin_bar_s + 0 = v row, + 8
// = gamma).
__device__ __forceinline__ void norm_job(const NextnGlueArgs &a, uint8_t *arena, uint32_t epoch,
                                         int job, uint8_t *smem, int tid, int lane, int warp,
                                         uint32_t nin_bar_s) {
  (void)epoch;
  const int t = job >> 1, half = job & 1;
  const bool zero_row =
      (half == 0) && (a.positions[t] == 0); // zero-row predicate on the int64 value (CTA-uniform)
  float *red = reinterpret_cast<float *>(smem + kNormRedOff);
  constexpr int kNormVecs = kH / 8;
  static_assert(kNormVecs == 3 * kConsumerThreads + 128,
                "three full vector rounds plus four warps");
  float v[32];
  float sq[4] = {0.f, 0.f, 0.f, 0.f};
  mbar_wait(nin_bar_s, 0); // the v row landed (or the zero-row arrive completed)
#pragma unroll
  for (int i = 0; i < 32; ++i)
    v[i] = 0.f;
  if (!zero_row) {
    const uint4 *xv = reinterpret_cast<const uint4 *>(smem + kNormXOff) + tid;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      if (i < 3 || tid < 128) {
        const uint4 x = xv[i * kConsumerThreads];
        const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[8 * i + 2 * j] = bf16_lo(xw[j]);
          v[8 * i + 2 * j + 1] = bf16_hi(xw[j]);
          sq[j] = fmaf(v[8 * i + 2 * j], v[8 * i + 2 * j], sq[j]);
          sq[j] = fmaf(v[8 * i + 2 * j + 1], v[8 * i + 2 * j + 1], sq[j]);
        }
      }
    }
  }
  float ss = __fadd_rn(__fadd_rn(sq[0], sq[1]), __fadd_rn(sq[2], sq[3]));
  ss = warp_sum(ss);
  if (lane == 0)
    red[warp] = ss;
  named_sync(3, kConsumerThreads);
  const float p = lane < kConsumerWarps ? red[lane] : 0.f;
  const float mean = torch_tree_mean<kH>(p, lane);
  const float rs = gemma_rs_mean(mean, kRmsNormEps);
  mbar_wait(nin_bar_s + 8, 0); // gamma row, off the statistic path
  const uint4 *gg = reinterpret_cast<const uint4 *>(smem + kNormGammaOff) + tid;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    if (i < 3 || tid < 128) {
      const int vec = i * kConsumerThreads + tid;
      const uint4 gv = gg[i * kConsumerThreads];
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float n0 = __fmul_rn(__fmul_rn(v[8 * i + 2 * j], rs), __fadd_rn(1.f, bf16_lo(gw[j])));
        const float n1 =
            __fmul_rn(__fmul_rn(v[8 * i + 2 * j + 1], rs), __fadd_rn(1.f, bf16_hi(gw[j])));
        nw[j] = pack_bf16x2(n0, n1); // exactly ONE BF16 at a / b
      }
      const int split = (kSplits / 2) * half + vec / (kSplitK / 8);
      // Four adjacent source lanes cover one K32 block.  XOR-1 pairs (s0,s1) and (s2,s3);
      // each source lane writes two disjoint uint2 halves, collectively forming four aligned b128
      // records.
      const int s = lane & 3, f = 2 * (s & 1), pair = s >> 1;
      const uint32_t p0 = __shfl_xor_sync(0xffffffffu, nw[0], 1);
      const uint32_t p1 = __shfl_xor_sync(0xffffffffu, nw[1], 1);
      const uint32_t p2 = __shfl_xor_sync(0xffffffffu, nw[2], 1);
      const uint32_t p3 = __shfl_xor_sync(0xffffffffu, nw[3], 1);
      const uint32_t x0 = f == 0 ? nw[0] : nw[2];
      const uint32_t x1 = f == 0 ? nw[1] : nw[3];
      const uint32_t q0 = f == 0 ? p0 : p2;
      const uint32_t q1 = f == 0 ? p1 : p3;
      const uint2 lo = (s & 1) ? make_uint2(q0, x0) : make_uint2(x0, q0);
      const uint2 hi = (s & 1) ? make_uint2(q1, x1) : make_uint2(x1, q1);
      const int local_vec = vec % (kSplitK / 8);
      const int b = (local_vec >> 2) * 8 + f * 2 + pair;
      uint2 *dst = reinterpret_cast<uint2 *>(arena + arena::ab_off(split, t));
      dst[b] = lo;
      dst[b + 2] = hi;
    }
  }
  consumer_sync(); // every kAb store of this row is complete
  if (tid == 0) {
    Counter::at(arena, half ? kCntNormH : kCntNormE).arrive(0, true);
  }
}

// ---- GEMM B readiness: one service lane relays the complete half-quorum to every math warp. ----
__device__ __forceinline__ void stage_ab(uint8_t *arena, uint8_t *smem, uint32_t ab_bar_s,
                                         int service_lane, uint32_t epoch, int split) {
  (void)smem;
  if (service_lane == 0) {
    const bool enorm_half = (split * kSplitK) < kH; // K columns [0, kH) = a, [kH, kK2) = b
    Counter::at(arena, enorm_half ? kCntNormE : kCntNormH).spin(uint32_t(kQ) * epoch);
    mbar_arrive_release_cta(ab_bar_s);
  }
  // Every math warp acquires the relay after independent A-fragment loads and before its first
  // direct B read.
}

// Split-K fold bank: f32 [8 warps][8 tok][32 rows] (two physical 16-row HMMA subtiles).
// the zero B columns and are never folded). D fragment: run[0] = (row g8, tok 2t), run[1] = (g8,
// 2t+1), run[2] = (g8+8, 2t), run[3] = (g8+8, 2t+1).
__device__ __forceinline__ void glue_store_partial(float *fold, int warp, int lane, int row_base,
                                                   const float (&run)[4]) {
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
  const int row_xor = (lane & 3) * 8; // bijective token-pair bank swizzle
  float *w = fold + size_t(warp) * 8 * kTileRows;
  w[(t2)*kTileRows + ((row_base + g8) ^ row_xor)] = run[0];
  w[(t2 + 1) * kTileRows + ((row_base + g8) ^ row_xor)] = run[1];
  w[(t2)*kTileRows + ((row_base + g8 + 8) ^ row_xor)] = run[2];
  w[(t2 + 1) * kTileRows + ((row_base + g8 + 8) ^ row_xor)] = run[3];
}

// Each parity bank is initially zero. Its first use has generation 1, then the bit toggles on every
// reuse.
__device__ __forceinline__ uint32_t tile_generation(uint32_t epoch) {
  return ((epoch + 1u) >> 1) & 1u;
}

__device__ __forceinline__ void
publish_tile(const NextnGlueArgs &a, const uint8_t *arena, uint32_t epoch, int cta, int tile,
             int own_split, float own_sum, uint8_t *smem, int tid, int lane, int warp) {
  uint32_t *words = reinterpret_cast<uint32_t *>(smem + kRecWordsOff);
  if (tid < kQ * kTileRows) {
    const int tok = tid / kTileRows, row = tid % kTileRows;
    const int col = tile * kTileRows + row;
    float value = 0.f;
#pragma unroll
    for (int split = 0; split < kSplits; ++split) {
      const float p =
          split == own_split
              ? own_sum
              : *reinterpret_cast<const float *>(arena + arena::part_off(split, tok, col));
      value = __fadd_rn(value, p);
    }
    // Every lane in the token's warp participates before the even-lane store predicate.
    const float adjacent = __shfl_down_sync(0xffffffffu, value, 1);
    uint32_t pair = 0u;
    if ((tid & 1) == 0) {
      pair = pack_bf16x2(value, adjacent); // ONE BF16 at h after the complete-K FP32 fold.
      words[tid / 2] = pair;
    }
  }
  consumer_sync(); // every packed word precedes local stores, sign collection, and peer-record
                   // readers
  const uint4 raw = reinterpret_cast<const uint4 *>(words)[lane];
  if (warp == kConsumerWarps - 1) {
    const int tok = lane >> 2, chunk = lane & 3;
    *reinterpret_cast<uint4 *>(a.h + size_t(tok) * kH + a.rank * kOwnerRows + tile * kTileRows +
                               chunk * 8) = raw;
  }
  uint4 tagged = raw;
  tagged.w = (tagged.w & 0x7fffffffu) | (tile_generation(epoch) << 31);
  const int peer0 = (a.rank + 1 + warp) & (kWorld - 1);
  st_rec(a.peers[peer0] + arena::inbox2_off(epoch, a.rank, tile, lane), tagged.x, tagged.y,
         tagged.z, tagged.w);
  if (warp < kConsumerWarps - 1) {
    const int peer1 = (a.rank + 1 + warp + kConsumerWarps) & (kWorld - 1);
    st_rec(a.peers[peer1] + arena::inbox2_off(epoch, a.rank, tile, lane), tagged.x, tagged.y,
           tagged.z, tagged.w);
  } else {
    const uint32_t signs = __ballot_sync(0xffffffffu, (raw.w >> 31) != 0u);
    if (lane < kWorld - 1) {
      const int peer = (a.rank + 1 + lane) & (kWorld - 1);
      st_rec(a.peers[peer] + arena::inbox2_off(epoch, a.rank, tile, kTileDataRecords), signs, 0u,
             0u, epoch);
    }
  }
}

// ---- GEMM (paired tile, split): 32 owned rows x 1792 K for all kQ tokens
// ---------------------------------------------- Each warp owns a contiguous 224-K segment. Seven
// 256-bit loads provide fourteen adjacent k16 fragments for each physical 16-row output half; BF16
// x BF16 products accumulate in FP32 and the eight warp partials fold in FP32.
__device__ __forceinline__ uint32_t gemm_split(const NextnGlueArgs &a, uint8_t *arena,
                                               uint32_t epoch, int cta, uint8_t *smem, int tid,
                                               int lane, int warp, uint32_t ab_bar_s) {
  const int item = cta - kGemmCtaBase, tile = item / kSplits, split = item % kSplits;
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  float run[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  WideAFragment afr[2][kPairsPerWarp];
  const uint64_t a_policy = l2_evict_first();
#pragma unroll
  for (int half = 0; half < 2; ++half) {
    const int physical_page = (2 * tile + half) * kPagesPerTile + split * kPagesPerSplit + warp / 4;
    const uint8_t *page = a.eh_pages + size_t(physical_page) * kPageBytes;
#pragma unroll
    for (int i = 0; i < kPairsPerWarp; ++i) {
      const int pair = (warp & 3) * kPairsPerWarp + i;
      afr[half][i] = load_a_pair(page + size_t(pair) * 1024u + size_t(lane) * 32u, a_policy);
    }
  }
  ring_mbar_wait(ab_bar_s, 0); // NORM release/acquire relay; A is already in registers
#pragma unroll
  for (int i = 0; i < kPairsPerWarp; ++i) {
    const uint4 b = load_b_pair(arena, split, warp * kPairsPerWarp + i, lane);
    hmma_bf16(run[0], afr[0][i].even, b.x, b.y);
    hmma_bf16(run[1], afr[1][i].even, b.x, b.y);
    hmma_bf16(run[0], afr[0][i].odd, b.z, b.w);
    hmma_bf16(run[1], afr[1][i].odd, b.z, b.w);
  }
  glue_store_partial(fold, warp, lane, 0, run[0]);
  glue_store_partial(fold, warp, lane, kPageRows, run[1]);
  consumer_sync();
  float own_sum = 0.f;
  if (tid < kQ * kTileRows) {
    const int tok = tid / kTileRows, row = tid % kTileRows;
    const int physical_row = row ^ ((tok >> 1) * 8);
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      own_sum = __fadd_rn(own_sum, fold[(size_t(w) * 8 + tok) * kTileRows + physical_row]);
    *reinterpret_cast<float *>(arena + arena::part_off(split, tok, tile * kTileRows + row)) =
        own_sum; // FP32 partial
  }
  consumer_sync(); // all partial stores precede this CTA's release; all fold readers have retired
  uint32_t *arrival_slot = reinterpret_cast<uint32_t *>(smem + kTileElectOff);
  if (tid == 0) {
    uint32_t prior;
    uint32_t *counter = Counter::at(arena, kCntTileBase + tile).word;
    // The acq_rel RMW chain carries all eight CTAs' stores to the final arriver.
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                 : "=r"(prior)
                 : "l"(counter)
                 : "memory");
    const uint32_t ordinal = prior - uint32_t(kSplits) * (epoch - 1u);
    if (ordinal >= uint32_t(kSplits))
      asm volatile("trap;");
    *arrival_slot = ordinal;
  }
  consumer_sync(); // propagates the winning acquire and ordinal to every merge/receiver lane
  const uint32_t ordinal = *arrival_slot;
  if (ordinal == uint32_t(kSplits - 1)) {
    publish_tile(a, arena, epoch, cta, tile, split, own_sum, smem, tid, lane, warp);
  }
  return ordinal;
}

// one retired loser warp receives one remote owner's complete 32-column x eight-token tile.
// Data and metadata are polled together; each b128 load observes its own payload and generation
// atomically.
__device__ __forceinline__ void receive_tile_task(const NextnGlueArgs &a, uint8_t *arena,
                                                  uint32_t epoch, int task, int lane) {
  const int rec = lane;
  const int remote = task / kTiles, tile = task % kTiles;
  const int owner = (a.rank - 1 - remote) & (kWorld - 1);
  uint64_t lo = 0u, hi = 0u, meta_lo = 0u, meta_hi = 0u;
  bool data_ready = false, meta_ready = false;
  while (!data_ready || !meta_ready) {
    if (!data_ready) {
      ld_rec(arena + arena::inbox2_off(epoch, owner, tile, rec), lo, hi);
      data_ready = uint32_t(hi >> 63) == tile_generation(epoch);
    }
    if (!meta_ready) {
      ld_rec(arena + arena::inbox2_off(epoch, owner, tile, kTileDataRecords), meta_lo, meta_hi);
      meta_ready = uint32_t(meta_hi >> 32) == epoch;
    }
  }
  const uint32_t signs = uint32_t(meta_lo);
  const int tok = rec / 4, chunk = rec & 3;
  const uint32_t w3 = (uint32_t(hi >> 32) & 0x7fffffffu) | (((signs >> rec) & 1u) << 31);
  const uint4 packet = make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), w3);
  *reinterpret_cast<uint4 *>(a.h + size_t(tok) * kH + owner * kOwnerRows + tile * kTileRows +
                             chunk * 8) = packet;
}


} // namespace glue
} // namespace m3
