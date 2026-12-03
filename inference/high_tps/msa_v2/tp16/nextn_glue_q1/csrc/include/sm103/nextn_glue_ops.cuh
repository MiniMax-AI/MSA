// NextN glue, one row: CTA roles of the cluster kernel (128 CTAs x 256 threads; warps 0..6 are the math warps,
// warp 7 is the service warp that issues the entry copies and the weight pages).
//   Projection CTAs 0..111, launched as 28 clusters of four: tile = cta / 4 (16 owned output rows), split = cta % 4
//   (3584 of the 14336 K, eight weight pages). Every one of the four CTAs computes the Gemma norm of the row half its
//   split reads (the gathered embedding row for splits 0..1, the prev_hidden row for splits 2..3): the full-row FP32
//   statistic, then the BF16 normalized values of its own 3584-element window, staged in shared memory as the B operand.
//   The eight weight pages stream through an eight-slot shared-memory ring (one fill per call), the math warps
//   accumulate the 16-row tile in FP32 on the tensor cores, fold the seven warp partials in FP32 and leave one FP32
//   partial per row in shared memory. After a cluster barrier, cluster rank 0 reads the four FP32 partials through
//   distributed shared memory, adds them in split order, rounds each element once to BF16, writes its own h columns
//   and sends the tile to the 15 peers as 3 tagged 16-byte records each; a second cluster barrier retires the remote
//   reads before any CTA of the cluster exits.
//   Receive CTAs 112..126: one remote rank each; its 84 records -> that rank's 448 columns of h (bytes verbatim).
//   CTA 127 is inert.
// Records carry the epoch of the call and alternate between two parity banks (epoch & 1): a rank reaches epoch e + 2
// only after completing e + 1, which needs every other rank's epoch-(e + 1) records, which those ranks publish only
// after finishing epoch e (stream order) -> the parity-(e & 1) slots are never overwritten before their epoch-e readers
// are done. Launch e completes before e + 1 on the same stream. All calls recompute the current inputs; no activation,
// partial or output survives as cached work.
#pragma once
#include <cooperative_groups.h>
#include "m3_sync.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"

namespace m3 {
namespace glue {

// ---- CTA role map -----------------------------------------------------------------------------------------------
constexpr int kGemmCtaBase = 0;
constexpr int kTailCtas = kWorld - 1;
constexpr int kTailCtaBase = kGemmCtaBase + kGemmCtas;          // 112
constexpr int kIdleCtaBase = kTailCtaBase + kTailCtas;          // 127
constexpr int kClusterCtas = kSplits;                           // one split per CTA, one 16-row tile per cluster
static_assert(kClusterCtas == 4 && kGemmCtas % kClusterCtas == 0, "four complete-K split CTAs per tile cluster");
static_assert(kIdleCtaBase + 1 == kGrid && kQ == 1, "the role map covers the grid exactly");
__host__ __device__ constexpr bool is_gemm_cta(int cta) { return cta >= 0 && cta < kGemmCtas; }
__host__ __device__ constexpr bool is_tail_cta(int cta) { return cta >= kTailCtaBase && cta < kIdleCtaBase; }

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; the page ring at the top) --------------------
// Projection CTAs: the gathered / hidden BF16 row lands at 0 (14336 B) and the gamma window behind it; after the norm
// statistic has retired every reader of the row, the BF16 window of this split's normalized values (the B operand)
// overwrites the first 7168 B of it, and the FP32 fold bank follows; after the fold has retired every B reader, the
// first 64 B hold the CTA's sixteen FP32 row partials for the cluster merge. No bulk copy writes below the ring after
// the two entry copies have completed.
constexpr uint32_t kActOff       = 0;                                     // bf16 [kQ][kActStride B] split K window
constexpr uint32_t kActStride    = uint32_t(kSplitK) * 2 + 16;            // 7184: bank-spread row stride (16-B aligned)
constexpr uint32_t kFoldOff      = kActOff + uint32_t(kQ) * kActStride;   // f32 [7 warp][8 tok][16 rows] (always 8 columns)
constexpr uint32_t kFoldBytes    = uint32_t(kConsumerWarps) * 8 * kPageRows * 4;   // 3584
constexpr uint32_t kNormXOff     = 0;                                     // bf16 [kH] embedding row or prev_hidden row
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 2;                      // bf16 [kSplitK] gamma window of the split
constexpr uint32_t kNormRedOff   = uint32_t(kH) * 4;                      // f32 [96]: warp sum-of-squares partials
constexpr uint32_t kNormScratchEnd = kNormRedOff + 96 * 4;                // 29056
constexpr uint32_t kScratchRaw   = (kFoldOff + kFoldBytes) > kNormScratchEnd ? (kFoldOff + kFoldBytes) : kNormScratchEnd;
constexpr uint32_t kScratchBytes = (kScratchRaw + 127u) & ~127u;          // ring base (128-B aligned)
static_assert((kActStride & 15) == 0 && (kFoldOff & 15) == 0 && (kNormGammaOff & 15) == 0, "16-B aligned staging");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes;             // 143744
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448, "dynamic smem fits sm_100/103");
// After every B reader retires, each split CTA reuses [0, 64) for its sixteen FP32 tile partials.
constexpr uint32_t kClusterPartOff = 0;
constexpr uint32_t kClusterPartBytes = kPageRows * 4;
static_assert(kClusterPartBytes <= kActStride && kClusterPartOff + kClusterPartBytes <= kFoldOff,
              "DSMEM partials alias retired B bytes and stay disjoint from the fold bank");

// ---- single-use page slots: eight FULL barriers, no EMPTY protocol because no slot is refilled in this call -----------
struct Ring {
  uint32_t ring_s;    // shared address of slot 0
  uint32_t full_s;    // full[0]  (full[s] = full_s + 8 s)
};
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}"
               :: "r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ Ring make_ring(uint8_t* smem, uint64_t* bars) {
  return Ring{smem_u32(smem + kRingOff), smem_u32(bars)};
}
struct RingConsumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    const uint32_t slot = item & (kRingSlots - 1);
    ring_mbar_wait(ring.full_s + slot * 8, 0u);             // eight single-use slots: every FULL is first-use phase 0
    return ring.ring_s + slot * kRingSlotBytes;
  }
  __device__ __forceinline__ void release(int) { ++item; }
};
struct RingProducer {   // executed by ONE thread (the service warp's lane 0)
  Ring ring;
  uint32_t item;
  uint64_t policy;
  __device__ __forceinline__ void page(const void* src, uint32_t bytes) {
    const uint32_t slot = item & (kRingSlots - 1);
    const uint32_t full = ring.full_s + slot * 8;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    ++item;
  }
};

// ---- Gemma norm of the row half this split reads, by the 224 math threads of the CTA ------------------------------------
// Every CTA of the cluster pair that shares a half computes the same full 7168-element statistic: thread g holds the 32
// elements [32 g, 32 g + 32) of the FP32 row, four fused-add accumulators of the squares, a warp butterfly, the seven warp
// sums through shared memory and one consumer barrier (which also retires every reader of the row before the B window
// overwrites it), then every warp evaluates the same 32-lane tree and the inverse square root. Only the 112 groups of
// this split's 3584-element window apply (1 + gamma) and write the BF16 window: exactly one BF16 rounding per value.
__device__ __forceinline__ void norm_job(const NextnGlueArgs& a, int cta, int split, uint8_t* smem,
                                         int tid, int lane, int warp, uint32_t nin_bar_s) {
  constexpr int t = 0;
  const int half = (split * kSplitK) >= kH;
  const int g0 = (split * kSplitK - half * kH) / 32;
  const bool zero_row = (half == 0) && (a.positions[t] == 0);   // the int64 position predicate (CTA-uniform)
  float* red = reinterpret_cast<float*>(smem + kNormRedOff);
  const bool active = tid < kG;
  const int g = tid;
  float v[32];
  float sq[4] = {0.f, 0.f, 0.f, 0.f};
  mbar_wait(nin_bar_s, 0);                                  // the v row landed (or the zero-row arrive completed)
  if (active) {
#pragma unroll
    for (int i = 0; i < 32; ++i) v[i] = 0.f;
    if (!zero_row) {
      const uint4* xv = reinterpret_cast<const uint4*>(smem + kNormXOff + g * 64);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint4 x = xv[i];
        const uint32_t xw[4] = {x.x, x.y, x.z, x.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          v[8 * i + 2 * j] = bf16_lo(xw[j]);
          v[8 * i + 2 * j + 1] = bf16_hi(xw[j]);
          sq[j] = __fadd_rn(sq[j], __fmul_rn(v[8 * i + 2 * j], v[8 * i + 2 * j]));
          sq[j] = __fadd_rn(sq[j], __fmul_rn(v[8 * i + 2 * j + 1], v[8 * i + 2 * j + 1]));
        }
      }
    }
    float ss = __fadd_rn(__fadd_rn(sq[0], sq[1]), __fadd_rn(sq[2], sq[3]));
    ss = warp_sum(ss);
    if (lane == 0) red[warp] = ss;
  }
  consumer_sync();                                          // seven sums visible; every x reader retired before B aliases x
  const float p = lane < kG / 32 ? red[lane] : 0.f;
  const float mean = torch_tree_mean<kH>(p, lane);          // identical warp-uniform tree in all seven warps
  const float rs = gemma_rs_mean(mean, kRmsNormEps);
  mbar_wait(nin_bar_s + 8, 0);                              // this split's gamma window, off the statistic path
  if (active && g >= g0 && g < g0 + kSplitK / 32) {
    const uint4* gg = reinterpret_cast<const uint4*>(smem + kNormGammaOff + (g - g0) * 64);
    uint4* dst = reinterpret_cast<uint4*>(smem + kActOff + (g - g0) * 64);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 gv = gg[i];
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
      uint32_t nw[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float n0 = __fmul_rn(__fmul_rn(v[8 * i + 2 * j], rs), __fadd_rn(1.f, bf16_lo(gw[j])));
        const float n1 = __fmul_rn(__fmul_rn(v[8 * i + 2 * j + 1], rs), __fadd_rn(1.f, bf16_hi(gw[j])));
        nw[j] = pack_bf16x2(n0, n1);                        // exactly ONE BF16 rounding of the normalized values
      }
      dst[i] = make_uint4(nw[0], nw[1], nw[2], nw[3]);
    }
  }
  consumer_sync();                                          // every BF16 B-window store is visible to the math warps
}

// Split-K fold bank: f32 [7 warps][8 tok][16 rows] (always 8 token columns: the n8 tile of the MMA; columns >= kQ are
// the zero B columns and are never folded). D fragment: run[0] = (row g8, tok 2t), run[1] = (g8, 2t+1),
// run[2] = (g8+8, 2t), run[3] = (g8+8, 2t+1).
__device__ __forceinline__ void glue_store_partial(float* fold, int warp, int lane, const float (&run)[4]) {
  if ((lane & 3) == 0) {
    const int g8 = lane >> 2;
    float* w = fold + size_t(warp) * 8 * kPageRows;          // token-0 row is the first 16 floats
    w[g8] = run[0];
    w[g8 + 8] = run[2];
  }
}

// ---- projection of one split: eight pages through the ring, FP32 accumulation, the FP32 warp fold, one FP32 partial per
// row into this CTA's [0, 64) after all B readers retired ---------------------------------------------------------------
__device__ __forceinline__ void gemm_split_cluster(RingConsumer& cons, const NextnGlueArgs& a,
                                                   int cta, uint8_t* smem, int tid, int lane, int warp) {
  const int item = cta - kGemmCtaBase, tile = item / kSplits;
  const uint32_t act_s = smem_u32(smem + kActOff);
  float* fold = reinterpret_cast<float*>(smem + kFoldOff);
  const bool tok_live = (lane >> 2) < kQ;
  float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
  for (int p = 0; p < kPagesPerSplit; ++p) {
    const uint32_t page_s = cons.acquire();
    uint4 afr[kKStepsPerWarpPage];
#pragma unroll
    for (int i = 0; i < kKStepsPerWarpPage; ++i)
      afr[i] = router_a_frag(page_s, warp * kKStepsPerWarpPage + i, lane);
    cons.release(lane);
#pragma unroll
    for (int i = 0; i < kKStepsPerWarpPage; ++i) {
      const int k0 = p * kPageK + (warp * kKStepsPerWarpPage + i) * 16;
      uint32_t b0 = 0u, b1 = 0u;
      if (tok_live) bf16_act_frag(act_s, kActStride, k0, lane, b0, b1);
      hmma_bf16(run, afr[i], b0, b1);
    }
  }
  glue_store_partial(fold, warp, lane, run);
  consumer_sync();                                           // publishes all warp folds and retires every B/page read
  if (tid < kPageRows) {
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      s = __fadd_rn(s, fold[size_t(w) * 8 * kPageRows + tid]);
    reinterpret_cast<float*>(smem + kClusterPartOff)[tid] = s;
  }
}

// ---- complete-K cluster fold and publication: cluster rank 0, warp 0, publishes one 16-column tile ------------------------
// Lanes 0..7 each add the four FP32 split partials of two adjacent columns in split order (distributed shared memory),
// round the two values once to BF16 and store them into this rank's h; then all 32 lanes assemble the 45 records
// (3 per peer) by warp shuffles from those eight lanes (lane 8 supplies the zero pad) and send them, the peer order
// rotated by the tile so that the 28 publishers of a rank spread their traffic over the peers.
__device__ __forceinline__ void owner_tile_cluster(const NextnGlueArgs &a, uint32_t epoch, int tile,
                                                   uint8_t *smem, int lane) {
  constexpr int t = 0;
  float* local_part = reinterpret_cast<float*>(smem + kClusterPartOff);
  const auto cluster = cooperative_groups::this_cluster();
  uint32_t hw = 0u;
  if (lane < kPageRows / 2) {
    float s0 = 0.f, s1 = 0.f;
#pragma unroll
    for (int split = 0; split < kSplits; ++split) {
      const float* remote_part = cluster.map_shared_rank(local_part, split);
      s0 = __fadd_rn(s0, remote_part[2 * lane]);
      s1 = __fadd_rn(s1, remote_part[2 * lane + 1]);
    }
    hw = pack_bf16x2(s0, s1);                              // exactly ONE BF16 after the complete-K FP32 fold
    *reinterpret_cast<uint32_t*>(a.h + size_t(t) * kH + a.rank * kOwnerRows + tile * kPageRows + 2 * lane) = hw;
  }
  // All lanes execute every shuffle. Lanes 0..7 carry live pairs and lane 8's initialized zero supplies padding.
  for (int base = 0; base < kRecPerGroup * (kWorld - 1); base += 32) {
    const int i = base + lane;
    const int remote_slot = i / kRecPerGroup, rec = i - remote_slot * kRecPerGroup;
    const int tile_rotation = tile < (kWorld - 1) ? tile : tile - (kWorld - 1);
    int remote = remote_slot + tile_rotation;
    if (remote >= kWorld - 1) remote -= kWorld - 1;          // stagger peer order across tile publishers
    const uint32_t w0 = __shfl_sync(0xffffffffu, hw, 3 * rec);
    const uint32_t w1 = __shfl_sync(0xffffffffu, hw, 3 * rec + 1);
    const uint32_t w2 = __shfl_sync(0xffffffffu, hw, 3 * rec + 2);
    if (i < kRecPerGroup * (kWorld - 1)) {
      const int peer = (a.rank + 1 + remote) & (kWorld - 1);
      const int global_rec = tile * kRecPerGroup + rec;
      st_rec(a.peers[peer] + arena::inbox2_off(epoch, a.rank, t, global_rec), w0, w1, w2, epoch);
    }
  }
}

// ---- receive: one CTA per remote owner rank, its 84 records -> that owner's 448 columns of h (bytes verbatim) -------------
__device__ __forceinline__ void tail_owner(const NextnGlueArgs& a, uint8_t* arena, uint32_t epoch, int remote, int tid) {
  constexpr int t = 0;
  uint16_t* hs = reinterpret_cast<uint16_t*>(a.h);
  const int o = (a.rank - 1 - remote) & (kWorld - 1);       // inverse of the owners' cyclic publication order
  for (int rec = tid; rec < kAgRecPerTok; rec += kConsumerThreads) {
    const int cp = rec / kRecPerGroup, k = rec - cp * kRecPerGroup;
    uint32_t w[3];
    wait_rec(arena + arena::inbox2_off(epoch, o, t, rec), epoch, w[0], w[1], w[2]);
    const int col = o * kOwnerRows + cp * kAgGroupCols + kRecElems * k;
    uint32_t* hp = reinterpret_cast<uint32_t*>(hs + col);
#pragma unroll
    for (int j = 0; j < 3; ++j) {
      if (kRecElems * k + 2 * j < kAgGroupCols) hp[j] = w[j];
    }
  }
}

// ---- the page sequence of projection CTA `cta` (one thread): the eight pages tile * 32 + split * 8 + p --------------------
__device__ __forceinline__ void producer_main(RingProducer& prod, const NextnGlueArgs& a, int cta) {
  const int item = cta - kGemmCtaBase, tile = item / kSplits, split = item % kSplits;
  const uint8_t* base = a.eh_pages + (size_t(tile) * kPagesPerTile + size_t(split) * kPagesPerSplit) * kPageBytes;
#pragma unroll 1
  for (int p = 0; p < kPagesPerSplit; ++p) prod.page(base + size_t(p) * kPageBytes, kPageBytes);
}

}  // namespace glue
}  // namespace m3
