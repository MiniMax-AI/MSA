// Active exchange delta: DOWN broadcasts each completed BF16 pair to all ranks;
// CTAs0..7 and120..139 perform identical two-part FP32 all-reduce.
// Dense MLP persistent mega-kernel OP bodies (16 ranks, TP16 over F = contiguous
// slices). Q = 1: Each GU CTA computes its own compact xq pages from current inputs. Unique
// OWNER/TAIL output writers compute residual pairs locally; only token0 is materialized.
//
// CTA roles (152 CTAs x 384 threads; warps 0..7 consumers, 8..11 producers; one role chain per CTA,
// roles disjoint):
//   GU     CTAs 8..119      private NORM -> smem xq, then tile = cta - 8 (8 gate + 8 up channels, K
//   = 7168): FP32 fold, ONE BF16 at
//                           gu, SwiGLU-OAI in FP32, ONE BF16 at a -> tagged BF16 pairs at arena
//                           kAct
//   DOWN   CTAs 8..119      item = cta - 8: output rows [64 item, +64) over the local K = F_r (2
//   pages): Qmx(a) staged from
//                           kAct row0, FP32 QMMA fold, Tb_r=B(T_r) ->32 full-epoch BF16-pair
//                           records,16 per page
//   OWNER  CTAs0/120/128/136/144: five column shards, independent page warps, ascending-rank FP32
//   sum -> BF16 hidden and the layer output
//                           followed by register-pair all-gather to15 peers
//   TAIL   CTAs1..7 and121..127: fourteen shards receive224 hidden pairs per remote owner and
//   compute the exact local layer output
//
// Producer sequence: four GU pages, then DOWN reuses GU0/GU1 after every A/scale LDS retires to
// registers. The xq-retirement guard and two count8 guards protect
// GU0/GU1 from overwrite. Every page still has a separate full-completion guard, and weights remain
// immutable per state.
//
// GU -> DOWN uses full-epoch BF16-pair records. No inter-CTA counter is active.
// The all-reduce banks (dense_mlp_ag.cuh) hold aligned b64 BF16-pair + epoch records.
// Two-deep parity banks (epoch & 1): a rank reaches epoch e+2 only after completing e+1, which
// needs every other rank's epoch-(e+1) records, which those ranks publish only after finishing
// epoch e (stream order) -> the parity-(e & 1) slots are never overwritten before their epoch-e
// readers are done.
#pragma once
#include "dense_mlp_ag.cuh"
#include "m3_mma.cuh"
#include "m3_quant.cuh"
#include "m3_sync.cuh"

namespace m3 {
namespace dense {

// ---- CTA role map
// -----------------------------------------------------------------------------------------------
constexpr int kNormCtas = kQ;             // CTA0: OWNER shard1
constexpr int kWorkCtaBase = 0;           // all launched CTAs are live compute/service workers
constexpr int kHeadCtas = kQCap;          // CTAs 0..7: OWNER shard1 and the head TAIL shards
static_assert(kNormCtas == 1 && kNormCtas <= kHeadCtas,
              "the head OWNER shard lies within the head CTAs");
constexpr int kGuCtas = kGuTiles;                                    // 112 (F_r / 8)
constexpr int kWorkCtas = kGuCtas > kDownCtas ? kGuCtas : kDownCtas; // 112
constexpr int kDedicatedReceiveCtas =
    kH / (2 * kConsumerThreads);                              // 14, one public pair per math lane
constexpr int kReceiveWarps = 2;                              // one service warp per DOWN page
constexpr int kOwnerCtaBase = kHeadCtas + kWorkCtas; // 120
constexpr int kOwnerGridEnd = kOwnerCtaBase + 4 * kQCap;      // 152: end of the OWNER CTA range
constexpr int kOwnerShards = 5; // CTA0 shard1; CTAs120/128/136/144 shards0/2/3/4
constexpr int kOwnerGroupsPerShard = (kCprimePerOwner + kOwnerShards - 1) / kOwnerShards;
constexpr int kTailShards = 14;
constexpr int kHeadTailCtas = kQCap - kQ;                   // CTAs1..7
constexpr int kEarlyTailCtas = kTailShards - kHeadTailCtas; // CTAs121..127
constexpr int kEarlyTailCtaBase = kOwnerCtaBase + kQ;
constexpr int kArPairsPerCta = kConsumerThreads / 2; // two half-warp lanes cooperate on each pair
constexpr int kArCtas = kH / (2 * kArPairsPerCta);   // 28 receive CTAs, 128 pairs per CTA
constexpr int kArHeadCtas = kHeadCtas;      // CTAs0..7
constexpr int kArTailCtas = kArCtas - kArHeadCtas;   // CTAs120..139
static_assert(kArCtas * kArPairsPerCta * 2 == kH && kArCtas == 28 && kArTailCtas == 20,
              "direct all-reduce receivers partition every public column exactly once");
static_assert(kOwnerCtaBase + kArTailCtas <= kOwnerGridEnd && kWorkCtas + kArCtas <= 144,
              "the receive CTAs stay within the OWNER range and the SM count");
static_assert(kWorkCtaBase == 0 && kGuCtas == kWorkCtas && kDownCtas == kWorkCtas &&
                  kGrid == kWorkCtas + kDedicatedReceiveCtas && kGrid <= 144,
              "all112 producers and14 independent receivers fit with eight occupied SMs");
static_assert(kQ == 1 && kEarlyTailCtaBase + kEarlyTailCtas <= kOwnerCtaBase + kQCap,
              "early TAIL uses only otherwise inactive pad-token OWNER CTAs");
constexpr int kIdleCtaBase = kGrid; // launch upper bound; unused role slots retire after entry
static_assert(kOwnerShards == 5 && kCprimePerOwner == 7 &&
                  kOwnerCtaBase + 4 * kQCap == kOwnerGridEnd,
              "head OWNER plus four dedicated OWNER roles partition all seven column groups");
static_assert(kIdleCtaBase == kGrid, "every launched CTA has a live role; no idle CTA range");
static_assert(kTailShards * kConsumerThreads >= kPairAgCount * (kWorld - 1),
              "one remote pair per receive thread");
static_assert(kEarlyTailCtaBase >= kOwnerCtaBase,
              "dedicated TAIL never aliases a GU or DOWN worker");
__host__ __device__ constexpr bool is_gu_cta(int cta) {
  return cta >= kWorkCtaBase && cta < kWorkCtaBase + kGuCtas;
}
__host__ __device__ constexpr bool is_down_cta(int cta) {
  return cta >= kWorkCtaBase && cta < kWorkCtaBase + kDownCtas;
}

// ---- dynamic shared-memory layout (bytes from the dynamic smem base; ring at the top)
// -----------------------------
constexpr uint32_t kXqOff = 0;                // four page-major GU B operand images
constexpr uint32_t kXqStride = kGuPageK + 16; // 1808: preserve the 16-byte row bank spread
constexpr uint32_t kXqScaleOff = uint32_t(kQ) * kXqStride; // 1808 within each page: u16 [56][1]
constexpr uint32_t kXqPageBytes = kXqScaleOff + uint32_t(kGuPageGroups) * kQ * 2; // 1920
constexpr uint32_t kFoldOff = 8192; // disjoint from live compact xq; reuses retired NORM rows
static_assert(kXqOff + uint32_t(kGuPages) * kXqPageBytes <= kFoldOff,
              "all live compact xq pages precede the fold bank");
constexpr uint32_t kFoldBytes = uint32_t(kConsumerWarps) * kQCap * kDownRowsPerPage * 4; // 8192
constexpr uint32_t kActOff = kFoldOff + kFoldBytes; // 16384: e4m3 Qmx(a) rows [kQCap][kActStride]
constexpr uint32_t kActStride = kDenseFr + 16;      // 912
constexpr uint32_t kActScaleOff =
    kActOff + uint32_t(kQCap) * kActStride; // 23680: u16 [28][8] exact scale bits
constexpr uint32_t kXsRawOff =
    kActScaleOff + uint32_t(kDenseFrGroups) * kQCap * 2; // 24128: unused after NORM
constexpr uint32_t kDownOutOff =
    kXsRawOff + uint32_t(kQCap) * kG; // 25920: reserved
constexpr uint32_t kRecWordsOff =
    kDownOutOff + uint32_t(kQCap) * kDownRowsPerCta * 2; // 26944: reserved
constexpr uint32_t kScratchBytes = 43392; // exact end of the largest NORM scratch lifetime
static_assert(kXqPageBytes == arena::kXqPageStride && (kXqPageBytes & 127u) == 0,
              "arena and shared operand pages have identical aligned layouts");
static_assert((kRecWordsOff & 15u) == 0 && kRecWordsOff + kOwnerRows * 2 <= kScratchBytes,
              "dense hidden octets fit and align");
static_assert(kRecWordsOff + kOwnerRows * 4 <= kScratchBytes,
              "hidden/output OWNER staging is disjoint from the ring");
static_assert(kFoldOff + kFoldBytes <= kRecWordsOff,
              "GU/DOWN fold bank is disjoint from both OWNER staging rows");
static_assert((kXqStride & 15) == 0 && (kXsRawOff & 15) == 0 && (kActOff & 15) == 0 &&
                  (kActStride & 15) == 0 && (uint32_t(kQCap) * kG) % 16 == 0 && (kH % 16) == 0,
              "bulk-copy destinations and staged rows are 16-B aligned");
// Every GU CTA stages three BF16 NORM rows here. GU-private compact xq reuses only the attn_out row
// after the statistics consumer barrier retires its readers. Fold/Qmx(a) later reuse other retired
// NORM bytes.
constexpr uint32_t kNormXOff = 0; // bf16 attn_out row (14336 B)
constexpr uint32_t kNormResOff =
    uint32_t(kH) * 2; // bf16 residual row, rewritten in place as residual_out
constexpr uint32_t kNormGammaOff = uint32_t(kH) * 4; // bf16 norm weight
constexpr uint32_t kNormRedOff =
    uint32_t(kH) * 6; // f32 [96]: warp sum-of-squares partials [0..7], rs at [64]
static_assert(kNormRedOff + 96 * 4 <= kScratchBytes, "NORM scratch fits");
static_assert(kNormXOff == 0 && kNormResOff == 14336 && kNormGammaOff == 28672 &&
                  kNormRedOff == 43008 && kNormRedOff + 96 * 4 == 43392,
              "private NORM input rows [0,43008) and reduction scratch [43008,43392)");
static_assert(kXqOff == 0 && kGuPages * kXqPageBytes == 7680 &&
                  kXqOff + kGuPages * kXqPageBytes <= kNormResOff,
              "private compact xq [0,7680) aliases only retired attn_out, not "
              "residual/gamma/reduction scratch");
constexpr uint32_t kRingOff = kScratchBytes;
constexpr uint32_t kDynamicSmemBytes = kRingOff + kRingBytes; // 165248
static_assert(kGuPageBytes == 30464 && kDownPageBytes == 30464 && kDynamicSmemBytes == 165248,
              "lossless BF16-encoded scale page extents match producer and consumer formats");
static_assert((kRingOff & 127u) == 0u && kDynamicSmemBytes <= 232448,
              "dynamic smem fits sm_100/103");

// ---- six weight leases; the first two GU slots are reused once, after all readers cache their
// operands ----------
struct Ring {
  uint32_t ring_s;       // shared address of slot 0
  uint32_t full_s;       // full[0]  (full[s] = full_s + 8 s)
  uint32_t operand_s;    // retired GU0/GU1 slots house the two DOWN pages
  uint32_t retired_s;    // all eight warps cached every xq payload/scale operand
  uint32_t gu_retired_s; // two count8 guards: all GU0/GU1 A/scale readers retired
};
constexpr uint32_t kDownLeaseStride = kRingSlotBytes;
static_assert(kGuPages == 4 && kDownPagesPerCta == 2 && 2 * kDownLeaseStride <= kRingBytes,
              "two DOWN leases reuse exactly the first two retired GU slots");
static_assert(kDownPageBytes <= kDownLeaseStride &&
                  2 * kRingSlots + 2 >= kGuPages + kDownPagesPerCta + 3,
              "six full guards, xq retirement, and two GU retirement guards fit static storage");
static_assert(kNormRedOff + 96 * 4 == kRingOff && kRingOff == 43392 &&
                  kRingOff + 2 * kDownLeaseStride == 104320,
              "GU/DOWN slots never alias NORM, xq, fold, activation, or the reserved scratch");
static_assert(
    kGuCtas == kDownCtas && kWorkCtas == kGuCtas,
    "every weight producer and consumer executes four GU pages followed by two DOWN pages");
// Acquire-qualified parity wait with a suspend hint.
__device__ __forceinline__ void ring_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n\t.reg .pred P1;\n\tRING_WAIT_%=:\n\t"
               "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 P1, [%0], %1, 128;\n\t"
               "@!P1 bra RING_WAIT_%=;\n\t}" ::"r"(bar),
               "r"(parity)
               : "memory");
}
// Six full guards and three reader-retirement guards, initialized by warp8 lanes0..8 before entry
// sync.
__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - kConsumerThreads;
  if (lane >= 0 && lane < kGuPages + kDownPagesPerCta) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_fence_init();
  }
  if (lane >= kGuPages + kDownPagesPerCta && lane < kGuPages + kDownPagesPerCta + 3) {
    mbar_init(smem_u32(bars + lane), kConsumerWarps);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *smem, uint64_t *bars) {
  return Ring{smem_u32(smem + kRingOff), smem_u32(bars), smem_u32(smem + kRingOff),
              smem_u32(bars + kGuPages + kDownPagesPerCta),
              smem_u32(bars + kGuPages + kDownPagesPerCta + 1)};
}
struct RingConsumer {
  Ring ring;
  uint32_t item;
  __device__ __forceinline__ uint32_t acquire() const {
    ring_mbar_wait(ring.full_s + item * 8, 0);
    return item < kGuPages ? ring.ring_s + item * kRingSlotBytes
                           : ring.operand_s + (item - kGuPages) * kDownLeaseStride;
  }
  // Single-use leases never need an EMPTY arrival.
  __device__ __forceinline__ void release(int lane) {
    // GU0/GU1 reuse is ordered by the separate per-page reader-retirement arrivals.
    ++item;
  }
};
struct RingProducer { // executed by ONE thread (producer warp 8 lane 0)
  Ring ring;
  uint32_t item;
  uint64_t policy;
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    if (item == kGuPages) {
      ring_mbar_wait(ring.retired_s, 0);
      // The xq readers retire before DOWN pages reuse the GU slots.
    }
    if (item >= kGuPages) {
      // Every GU A/scale LDS has retired to registers before its warp arrival.
      // The subsequent MMA consumes only those registers, so the slot is reusable.
      ring_mbar_wait(ring.gu_retired_s + (item - kGuPages) * 8u, 0);
      fence_proxy_async();
    }
    const uint32_t full = ring.full_s + item * 8;
    const uint32_t dst = item < kGuPages ? ring.ring_s + item * kRingSlotBytes
                                         : ring.operand_s + (item - kGuPages) * kDownLeaseStride;
    mbar_arrive_expect_tx(full, bytes);
    bulk_g2s_hint(dst, src, bytes, full, policy);
    ++item;
  }
};


// Each activation pair is its own publication: BF16 payload and the full epoch
// occupy one aligned scalar record. The full call boundary retires local readers.
static_assert(arena::kAct + size_t(kDenseFr / 2) * 8 <= arena::kInbox1,
              "tagged live activation pairs fit before the cross-rank inbox");
// These records never cross a rank: the matching GPU-scope scalar accesses
// publish the payload and its full epoch together to the local DOWN CTAs.
__device__ __forceinline__ void activation_pair_store(void *address, uint32_t payload,
                                                      uint32_t epoch) {
  const uint64_t record = uint64_t(payload) | (uint64_t(epoch) << 32);
  asm volatile("st.relaxed.gpu.global.b64 [%0], %1;" ::"l"(address), "l"(record) : "memory");
}
__device__ __forceinline__ uint64_t activation_pair_load(const void *address) {
  uint64_t record;
  asm volatile("ld.relaxed.gpu.global.b64 %0, [%1];" : "=l"(record) : "l"(address) : "memory");
  return record;
}
__device__ __forceinline__ uint2 activation_pairs_wait(const uint8_t *address, uint32_t epoch) {
  uint64_t r0 = activation_pair_load(address), r1 = activation_pair_load(address + 8);
  // All seven calling warps are complete. Every lane validates both epochs;
  // a uniform exit avoids divergent loop retirement before group32 shuffles.
  while (!__all_sync(0xffffffffu, uint32_t(r0 >> 32) == epoch && uint32_t(r1 >> 32) == epoch)) {
    if (uint32_t(r0 >> 32) != epoch)
      r0 = activation_pair_load(address);
    if (uint32_t(r1 >> 32) != epoch)
      r1 = activation_pair_load(address + 8);
    __nanosleep(32);
  }
  return make_uint2(uint32_t(r0), uint32_t(r1));
}

__device__ __forceinline__ uint32_t ue8m0_byte_to_bf16_bits(uint32_t e) {
  return e ? (e << 7) : 0x0040u;
}

// Group32 activation words [0,4,1,5,2,6,3,7] pair the two K16 halves
// required by each mma.sync B lane. All physical N columns use the live row.
__device__ __forceinline__ void paired_act_frag(uint32_t act_s, uint32_t kbyte, int lane,
                                                uint32_t &b0, uint32_t &b1) {
  const uint2 v = lds_64(act_s + kbyte + uint32_t(lane & 3) * 8u);
  b0 = v.x;
  b1 = v.y;
}

// One MXFP8 QMMA step of this lane over one 32-group. All lanes execute the unchanged zero-C
// m16n8k32 e4m3 MMA. Only the even-column accumulators are needed: lanes 0,4,...,28 own token 0 in
// d[0]/d[2], and only those lanes publish through store_partial. Keep the exact power-of-two
// scales, FP32 fmaf and K association of that column.
__device__ __forceinline__ void mx_scale_accumulate(const float (&d)[4], uint32_t sw_bf16x2,
                                                    uint32_t sb_bf16x2, float (&run)[4]) {
  static_assert(kQ == 1 && kQCap == 8,
                "live-column accumulation keeps the eight-slot physical layout for Q=1");
  const float sa_lo = __uint_as_float(sw_bf16x2 << 16),
              sa_hi = __uint_as_float(sw_bf16x2 & 0xffff0000u);
  const float sb_lo = __uint_as_float(sb_bf16x2 << 16);
  // Blackwell packed FP32 math preserves each independent RN scale product
  // and RN fused accumulation, including subnormals (no .ftz qualifier).
  asm("{\n\t"
      ".reg .b64 dd, ss, bb, rr, scale, out;\n\t"
      "mov.b64 dd, {%2, %3};\n\t"
      "mov.b64 ss, {%4, %5};\n\t"
      "mov.b64 bb, {%6, %6};\n\t"
      "mov.b64 rr, {%7, %8};\n\t"
      "mul.rn.f32x2 scale, ss, bb;\n\t"
      "fma.rn.f32x2 out, dd, scale, rr;\n\t"
      "mov.b64 {%0, %1}, out;\n\t"
      "}"
      : "=f"(run[0]), "=f"(run[2])
      : "f"(d[0]), "f"(d[2]), "f"(sa_lo), "f"(sa_hi), "f"(sb_lo), "f"(run[0]), "f"(run[2]));
}


// Independent RN FP32 lanes; no FTZ, contraction, or reduced-precision operand.
__device__ __forceinline__ float2 norm_add2(float2 a, float2 b) {
  float2 out;
  asm("{ .reg .b64 av,bv,ov; mov.b64 av,{%2,%3}; mov.b64 bv,{%4,%5}; "
      "add.rn.f32x2 ov,av,bv; mov.b64 {%0,%1},ov; }"
      : "=f"(out.x), "=f"(out.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return out;
}
__device__ __forceinline__ float2 norm_mul2(float2 a, float2 b) {
  float2 out;
  asm("{ .reg .b64 av,bv,ov; mov.b64 av,{%2,%3}; mov.b64 bv,{%4,%5}; "
      "mul.rn.f32x2 ov,av,bv; mov.b64 {%0,%1},ov; }"
      : "=f"(out.x), "=f"(out.y)
      : "f"(a.x), "f"(a.y), "f"(b.x), "f"(b.y));
  return out;
}

// Comparison of values that already passed the mandatory BF16 n boundary.
// No arithmetic or conversion is performed, including for BF16 subnormals.
__device__ __forceinline__ uint32_t norm_max_bf16x2(uint32_t a, uint32_t b) {
  uint32_t out;
  asm("max.xorsign.abs.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
  return out;
}

#include "dense_mlp_norm_striped.cuh"

// ---- NORM: CTA t, consumer warps (224 active threads = one 32-group each)
// ----------------------------------------- z = RN(FP32(attn_out) + FP32(residual)); residual_out =
// B(z) (exact); mean = sum z^2 / H in FP32 (fixed association: per-thread 4 accumulators -> warp
// xor tree -> 7 warp partials -> 32-lane shfl_down tree, * RN(1/H)); rs = rsqrtf(mean + eps)
// refined by one FP64 Newton step and rounded once to FP32 (the x^-1/2 point); n = B(RN(RN(z * rs)
// * RN(1 + g))); Qmx(n) -> the four compact page-major operand images of arena kXq (public NORM) or
// this CTA's smem (LocalXq). The three BF16 input rows were staged by the producer thread at kernel
// entry (nin_bar_s + 0 / 8 / 16).
template <bool LocalXq = false>
__device__ __forceinline__ void norm_token(const DenseMlpArgs &a, uint8_t *arena, uint32_t epoch,
                                           int t, uint8_t *smem, int tid, int lane, int warp,
                                           uint32_t nin_bar_s) {
  if constexpr (LocalXq) {
    norm_token_striped(a, smem, tid, lane, warp, nin_bar_s);
    return;
  }
  float *red = reinterpret_cast<float *>(smem + kNormRedOff);
  const bool active = tid < kG;
  const int g = tid;
  float z[32];
  float2 zsq[4] = {};
  mbar_wait(nin_bar_s, 0);     // BF16 attn_out row
  mbar_wait(nin_bar_s + 8, 0); // residual row
  if (active) {
    const uint4 *xv = reinterpret_cast<const uint4 *>(smem + kNormXOff + g * 64);
    const uint4 *rv = reinterpret_cast<const uint4 *>(smem + kNormResOff + g * 64);
    uint4 *ro = reinterpret_cast<uint4 *>(smem + kNormResOff + g * 64);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 x = xv[i], r = rv[i];
      const uint32_t xw[4] = {x.x, x.y, x.z, x.w}, rw[4] = {r.x, r.y, r.z, r.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 zp = norm_add2(make_float2(bf16_lo(xw[j]), bf16_hi(xw[j])),
                                    make_float2(bf16_lo(rw[j]), bf16_hi(rw[j])));
        z[8 * i + 2 * j] = zp.x;
        z[8 * i + 2 * j + 1] = zp.y;
        zsq[j] = norm_add2(zsq[j], norm_mul2(zp, zp));
      }
      if constexpr (!LocalXq) {
        ro[i] = make_uint4(
            pack_bf16x2(z[8 * i], z[8 * i + 1]), pack_bf16x2(z[8 * i + 2], z[8 * i + 3]),
            pack_bf16x2(z[8 * i + 4], z[8 * i + 5]), pack_bf16x2(z[8 * i + 6], z[8 * i + 7]));
      }
    }
    if constexpr (!LocalXq)
      fence_proxy_async(); // only CTA0 materializes the BF16 residual row
  }
  if (active) {
    const float2 sums = norm_add2(norm_add2(zsq[0], zsq[1]), norm_add2(zsq[2], zsq[3]));
    float ss = __fadd_rn(sums.x, sums.y);
    ss = warp_sum(ss);
    if (lane == 0)
      red[warp] = ss;
    named_sync(3, kG); // the seven active warps
    if (warp == 0) {
      if (lane == 0) {
        // Every residual writer fenced before named_sync(3,kG). This range
        // is now immutable while statistics and Qmx(n) continue in other bytes.
        if constexpr (!LocalXq) {
          fence_proxy_async();
          if (t < kQ)
            bulk_s2g(a.residual_out + size_t(t) * kH, smem_u32(smem + kNormResOff),
                     kH * 2); // CTA0 is the only public residual writer
        }
      }
      const float v = lane < kG / 32 ? red[lane] : 0.f;
      const float mean = torch_tree_mean<kH>(v, lane);
      if (lane == 0) {
        const float variance = __fadd_rn(mean, kRmsNormEps);
        double rs = double(rsqrtf(variance));
        if (isfinite(variance))
          rs = fma(rs, fma(-0.5 * double(variance), rs * rs, 0.5), rs);
        red[64] = __double2float_rn(rs);
      }
    }
  }
  consumer_sync(); // retire every NORM-x/residual reader before LocalXq can overwrite [0,7680)
  const float rs = red[64];
  mbar_wait(nin_bar_s + 16, 0); // gamma row, off the statistic path
  if (active) {
    const uint4 *gg = reinterpret_cast<const uint4 *>(smem + kNormGammaOff + g * 64);
    uint32_t rounded[16];
    uint32_t maxima[4] = {0u, 0u, 0u, 0u};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const uint4 gv = gg[i];
      const uint32_t gw[4] = {gv.x, gv.y, gv.z, gv.w};
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 np = norm_mul2(
            norm_mul2(make_float2(z[8 * i + 2 * j], z[8 * i + 2 * j + 1]), make_float2(rs, rs)),
            norm_add2(make_float2(1.f, 1.f), make_float2(bf16_lo(gw[j]), bf16_hi(gw[j]))));
        const uint32_t nw = pack_bf16x2(np.x, np.y); // ONE BF16 at n
        rounded[4 * i + j] = nw;
        maxima[j] = norm_max_bf16x2(maxima[j], nw);
      }
    }
    // Qmx(n) of this group: exact exponent from the BF16 amax, E4M3 RN-sat payload, zero-group
    // flush.
    const uint32_t pair_max = norm_max_bf16x2(norm_max_bf16x2(maxima[0], maxima[1]),
                                              norm_max_bf16x2(maxima[2], maxima[3])) &
                              0x7fff7fffu;
    const float amax = fmaxf(bf16_lo(pair_max), bf16_hi(pair_max));
    const int e = mx_exponent_bf16_value(amax);
    const float mul = mx_scale_mul(e);
    const uint32_t mask = qmx_payload_mask(e);
    uint32_t words[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t n01 = rounded[2 * j], n23 = rounded[2 * j + 1];
      const float2 v01 = norm_mul2(make_float2(bf16_lo(n01), bf16_hi(n01)), make_float2(mul, mul));
      const float2 v23 = norm_mul2(make_float2(bf16_lo(n23), bf16_hi(n23)), make_float2(mul, mul));
      const uint32_t p01 = e4m3x2_from_f32(v01.x, v01.y);
      const uint32_t p23 = e4m3x2_from_f32(v23.x, v23.y);
      words[j] = (p01 | (p23 << 16)) & mask;
    }
    const int page = g / kGuPageGroups, pg = g % kGuPageGroups;
    uint8_t *image;
    if constexpr (LocalXq)
      image = smem + kXqOff + size_t(page) * kXqPageBytes;
    else
      image = arena + arena::kXq + size_t(page) * kXqPageBytes;
    uint4 *xq = reinterpret_cast<uint4 *>(image + size_t(t) * kXqStride + pg * 32);
    xq[0] = make_uint4(words[0], words[4], words[1], words[5]);
    xq[1] = make_uint4(words[2], words[6], words[3], words[7]);
    reinterpret_cast<uint16_t *>(image + kXqScaleOff)[size_t(pg) * kQ + t] =
        uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
    if (pg == 0)
      *reinterpret_cast<uint4 *>(image + size_t(t) * kXqStride + kGuPageK) =
          make_uint4(0u, 0u, 0u, 0u);
  }
  // All 256 consumers execute this fence after their final generic writes, including red[],
  // residual scratch, local xq payload/scales/padding. The following barrier publishes those writes
  // to all GU readers, whose unchanged eight-warp retirement guard later permits the producer's
  // async writes into both DOWN lease ranges.
  if constexpr (LocalXq)
    fence_proxy_async();
  consumer_sync(); // every xq store and the staged residual_out row are complete
  if constexpr (!LocalXq) {
    if (tid == 0) {
      bulk_s2g_wait(); // residual_out row complete before the release
      Counter::at(arena, kCntNorm)
          .arrive(0, true); // CTA0 alone publishes residual_out to OWNER/TAIL
    }
  }
}


// ---- GU tile: 16 weight rows (8 gate + 8 up channels) x K = 7168 for live token 0
// ------------------------------ Warp w owns groups 7w..7w+6 of every page (56 groups per 1792-K
// page); 4 pages; FP32 fold of the 8 warp partials in fixed order (0 + p0 + ... + p7); gate / up
// rounded ONCE to BF16; a = B(RN(RN(g sigma(RN(1.702 g))) RN(u + 1))) with g = min(gate, 7), u
// = clamp(up, -7, 7) (FP32 chain, ONE BF16) -> tagged pairs at arena kAct.
__device__ __forceinline__ void gate_up_tile(RingConsumer &cons, const DenseMlpArgs &a,
                                             uint8_t *arena, uint32_t epoch, int cta, uint8_t *smem,
                                             int tid, int lane, int warp) {
  const int tile = cta - kWorkCtaBase;
  const uint32_t xq_s = smem_u32(smem + kXqOff), scl_s = smem_u32(smem + kXqScaleOff);
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  constexpr uint32_t kScaleOff = page_scale_off(1, kGuPageGroups);
  uint32_t b0_cache[kGuPages][7], b1_cache[kGuPages][7], sb_cache[kGuPages][7];
  // The preceding private norm_token completion barrier publishes all four local xq pages; no arena
  // counter or async xq page completion is needed. Reader retirement below still protects both
  // subsequent DOWN leases.
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int ag = warp * 7 + i;
      paired_act_frag(xq_s + p * kXqPageBytes, uint32_t(ag) * 32u, lane, b0_cache[p][i],
                      b1_cache[p][i]);
      const uint32_t scale0 = lds_u16(scl_s + p * kXqPageBytes + uint32_t(ag) * 2u);
      sb_cache[p][i] = scale0 | (scale0 << 16);
    }
  }
  __syncwarp(); // every lane's final xq LDS retires before its warp's arrival
  if (lane == 0)
    mbar_arrive(cons.ring.retired_s);
  float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
  for (int p = 0; p < kGuPages; ++p) {
    const uint32_t page_s = cons.acquire();
    uint4 afr[7];
    uint32_t sw[7];
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      const int g = warp * 7 + i;
      afr[i] = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
      sw[i] = lds_u32(page_s + kScaleOff + uint32_t(g) * 32u + uint32_t(lane >> 2) * 4u);
    }
    if (p < kDownPagesPerCta) {
      __syncwarp();
      if (lane == 0)
        mbar_arrive(cons.ring.gu_retired_s + uint32_t(p) * 8u);
    }
    cons.release(lane); // advance past this immutable single-use GU page
    // Independent zero-C products may issue before any result is consumed.
    // Rescaling keeps the group order and the exact FP32 association.
    float dots[7][4];
#pragma unroll
    for (int i = 0; i < 7; ++i)
      qmma_zero(dots[i], afr[i], b0_cache[p][i], b1_cache[p][i]);
#pragma unroll
    for (int i = 0; i < 7; ++i) {
      mx_scale_accumulate(dots[i], sw[i], sb_cache[p][i], run);
    }
  }
  store_partial(fold, 16, warp, 0, lane, run);
  consumer_sync();
  if (tid < 16) {
    // Lanes0..7 fold gate rows and lanes8..15 fold up rows independently.
    // Every row keeps the identical eight-way FP32 association and ONE BF16.
    const float gu = round_bf16(fold_partials(fold, 16, 0, tid));
    const float partner = __shfl_xor_sync(0xffffu, gu, 8, 16);
    if (tid < 8) {
      const int ch = tid;
      const float gl = fminf(gu, 7.0f), ul = fminf(fmaxf(partner, -7.0f), 7.0f);
      const float act =
          __fmul_rn(__fmul_rn(gl, sigmoid_f32(__fmul_rn(1.702f, gl))), __fadd_rn(ul, 1.0f));
      const uint32_t av = f32_to_bf16_bits(act); // ONE BF16 at a
      const uint32_t other = __shfl_xor_sync(0xffu, av, 1, 8);
      if ((ch & 1) == 0)
        activation_pair_store(arena + arena::kAct + size_t(tile * 4 + ch / 2) * 8,
                              av | (other << 16), epoch);
    }
  }
  // The post-Qmx barrier in down_rows retires these fold readers before reuse.
  // No other memory is covered by an activation pair's self-contained tag.
}

// Eight lanes cooperate on a complete group: four BF16 values from validated records,
// exact amax over all32 values, then one 4-byte payload store per lane.
// Called by seven complete warps; every shuffle subgroup has eight lanes.
__device__ __forceinline__ void qmx_group32_octet(const uint2 &v, uint8_t *payload,
                                                  uint16_t *scale_bf16, int lane8) {
  const float f0 = bf16_lo(v.x), f1 = bf16_hi(v.x);
  const float f2 = bf16_lo(v.y), f3 = bf16_hi(v.y);
  float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
#pragma unroll
  for (int mask = 4; mask > 0; mask >>= 1)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask, 8));
  const int e = mx_exponent_bf16_value(amax);
  const float mul = mx_scale_mul(e);
  const uint32_t lo = e4m3x2_from_f32(__fmul_rn(f0, mul), __fmul_rn(f1, mul));
  const uint32_t hi = e4m3x2_from_f32(__fmul_rn(f2, mul), __fmul_rn(f3, mul));
  reinterpret_cast<uint32_t *>(payload)[2 * (lane8 & 3) + (lane8 >> 2)] =
      (lo | (hi << 16)) & qmx_payload_mask(e);
  if (lane8 == 0)
    *scale_bf16 = uint16_t(ue8m0_byte_to_bf16_bits(mx_scale_byte(e)));
}

// ---- DOWN rows: output rows [64 item, +64) of this rank's partial over the LOCAL K = F_r, live
// token 0 ------------------ Qmx(a) per 32-group of the local (= global) F index from the complete
// BF16 activation image; warp w: tile w >> 2 of the 32-row page, K quarter w & 3 (7 groups); fold
// of the four quarters in fixed order (0 + q0 + q1 + q2 + q3) = FP32 T_r; Tb_r = B(T_r) (ONE BF16
// per rank partial);32 self-contained pairs published directly from registers.
__device__ __forceinline__ void down_rows(RingConsumer &cons, const DenseMlpArgs &a, uint8_t *arena,
                                          uint32_t epoch, int cta, uint8_t *smem, int tid, int lane,
                                          int warp, uint32_t receive_ready_s) {
  const int item = cta - kWorkCtaBase;
  const int tile = warp >> 2, q = warp & 3;
  constexpr uint32_t kScaleOff = page_scale_off(kDownPageTiles, kDenseFrGroups);
  static_assert(kDownPagesPerCta == 2, "two independent DOWN page operand caches");
  uint4 afr[kDownGroupsPerWarp];
  uint32_t sw[kDownGroupsPerWarp];
  const uint32_t page0 = cons.acquire();
#pragma unroll
  for (int i = 0; i < kDownGroupsPerWarp; ++i) {
    const int tg = tile * kDenseFrGroups + q * kDownGroupsPerWarp + i;
    afr[i] = lds_128(page0 + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
    sw[i] = lds_u32(page0 + kScaleOff + uint32_t(tg) * 32u + uint32_t(lane >> 2) * 4u);
  }
  cons.release(lane);
  if (tid < 8 * kDenseFrGroups) {
    static_assert(8 * kDenseFrGroups == 224 && 8 * kDenseFrGroups <= kConsumerThreads,
                  "seven full warps quantize all28 activation groups");
    const int tok = 0, g = tid >> 3;
    const uint2 values =
        activation_pairs_wait(arena + arena::kAct + size_t(g * 16 + 2 * (tid & 7)) * 8, epoch);
    qmx_group32_octet(values, smem + kActOff + tok * kActStride + g * 32,
                      reinterpret_cast<uint16_t *>(smem + kActScaleOff) + g * kQCap + tok, tid & 7);
  }
  consumer_sync();
  const uint32_t act_s = smem_u32(smem + kActOff), ascl_s = smem_u32(smem + kActScaleOff);
  uint32_t b0[kDownGroupsPerWarp], b1[kDownGroupsPerWarp], sb[kDownGroupsPerWarp];
#pragma unroll
  for (int i = 0; i < kDownGroupsPerWarp; ++i) {
    const int g = q * kDownGroupsPerWarp + i;
    // All physical MMA columns read the complete live row; no unstored pad activation or pad scale
    // is read.
    paired_act_frag(act_s, uint32_t(g) * 32u, lane, b0[i], b1[i]);
    const uint32_t scale0 = lds_u16(ascl_s + uint32_t(g) * 16u);
    sb[i] = scale0 | (scale0 << 16);
  }
  float *fold = reinterpret_cast<float *>(smem + kFoldOff);
  static_assert(kDownPagesPerCta <= kQCap, "each DOWN page owns a distinct FP32 fold bank");
  static_assert(((kConsumerWarps - 1) * kQCap + kDownPagesPerCta) * kDownRowsPerPage * 4 <=
                    kFoldBytes,
                "all DOWN page fold intervals are inside the reserved bank");
#pragma unroll
  for (int p = 0; p < kDownPagesPerCta; ++p) {
    if (p != 0) {
      // Page 0's service publication may run concurrently. Reuse only
      // math registers; full[5] still guards every page-1 shared read,
      // and its separate fold bank never overwrites page 0's readers.
      const uint32_t page_s = cons.acquire();
#pragma unroll
      for (int i = 0; i < kDownGroupsPerWarp; ++i) {
        const int tg = tile * kDenseFrGroups + q * kDownGroupsPerWarp + i;
        afr[i] = lds_128(page_s + uint32_t(tg) * kFragBytes + uint32_t(lane) * 16u);
        sw[i] = lds_u32(page_s + kScaleOff + uint32_t(tg) * 32u + uint32_t(lane >> 2) * 4u);
      }
      cons.release(lane);
    }
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    // Each group has an independent zero-C MMA. Issue the seven products
    // before reading any result, then keep the FP32 scale/fold
    // order. This exposes tensor-core work across the result-scoreboard gap.
    float dots[kDownGroupsPerWarp][4];
#pragma unroll
    for (int i = 0; i < kDownGroupsPerWarp; ++i)
      qmma_zero(dots[i], afr[i], b0[i], b1[i]);
#pragma unroll
    for (int i = 0; i < kDownGroupsPerWarp; ++i)
      mx_scale_accumulate(dots[i], sw[i], sb[i], run);
    float *page_fold = fold + p * kDownRowsPerPage;
    store_partial(page_fold, kDownRowsPerPage, warp, tile, lane, run);
    consumer_sync();
    // Fold completion admits this page's receive warp and its service
    // sender; receivers still validate every system-scope source record.
    // No claim about peer-store completion or payload visibility is made here.
    if (tid == 0)
      mbar_arrive(receive_ready_s + uint32_t(p) * 8u);
    // Page p is folded and broadcast by service warp 10+p. Math
    // continues or retires immediately; each page owns a disjoint fold bank.
    // No reader-retirement rendezvous: the next page writes another fold bank.
  }
}

// Each page has one service sender, warp 10+p. Both fold banks are
// immutable after their publications through kernel completion.
__device__ __forceinline__ void send_down_pages(const DenseMlpArgs &a, uint32_t epoch, int item,
                                                uint8_t *smem, int tid, uint32_t receive_ready_s) {
  static_assert(kProducerWarps == 1 && kReceiveWarps == 2 && kWorld == 16,
                "one service sender per page covers all peers in four vector rounds");
  static_assert((kArSourceBytes & 15u) == 0 && (kPairRsSlotBytes & 15u) == 0 &&
                    (arena::kInbox1 & 15u) == 0,
                "adjacent full-epoch pairs are 16-byte aligned");
  const int lane = tid & 31, p = tid >> 5;
  static_assert(kDownPagesPerCta == 2, "two distinct completed fold banks and guards");
  ring_mbar_wait(receive_ready_s + uint32_t(p) * 8u, 0);
  const float *fold = reinterpret_cast<const float *>(smem + kFoldOff) + p * kDownRowsPerPage;
  const int row = lane, tl = row / 16;
  float sum = 0.f;
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    const size_t f = size_t(4 * tl + k) * kQCap * kDownRowsPerPage + row;
    sum = __fadd_rn(sum, fold[f]);
  }
  // Each lane folds one row in the q0,q1,q2,q3 order. The
  // shuffles only assemble adjacent rows; each row has ONE DOWN BF16 round.
  const float adjacent = __shfl_xor_sync(0xffffffffu, sum, 1);
  const uint32_t pair = pack_bf16x2(sum, adjacent);
  const uint32_t partial0 = __shfl_sync(0xffffffffu, pair, 4 * (lane & 7));
  const uint32_t partial1 = __shfl_sync(0xffffffffu, pair, 4 * (lane & 7) + 2);
  const uint64_t r0 = uint64_t(partial0) | (uint64_t(epoch) << 32);
  const uint64_t r1 = uint64_t(partial1) | (uint64_t(epoch) << 32);
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int peer = (a.rank + 4 * step + (lane >> 3)) & (kWorld - 1);
    void *dst = a.peers[peer] + ar_pair_slot(epoch, a.rank, item) +
                size_t(p) * (kDownRowsPerPage / 2) * 8 + size_t(lane & 7) * 16;
    // PTX vectors preserve scalar b64 atomicity for each payload/epoch pair.
    asm volatile("st.relaxed.sys.global.v2.b64 [%0], {%1,%2};" ::"l"(dst), "l"(r0), "l"(r1)
                 : "memory");
  }
}

// ---- OWNER: token t, this rank's 448 owned columns
// ------------------------------------------------------------- Exactly the thread that writes this
// public hidden/output pair also owns its residual pair. Current immutable inputs are independent
// of all GU/DOWN work.
__device__ __forceinline__ uint32_t residual_pair(const DenseMlpArgs &a, size_t o) {
  const uint32_t x = *reinterpret_cast<const uint32_t *>(a.attn_out + o);
  const uint32_t r = *reinterpret_cast<const uint32_t *>(a.residual_in + o);
  const uint32_t z =
      pack_bf16x2(__fadd_rn(bf16_lo(x), bf16_lo(r)), __fadd_rn(bf16_hi(x), bf16_hi(r)));
  *reinterpret_cast<uint32_t *>(a.residual_out + o) = z;
  return z;
}


// Dedicated receiver CTAs: every lane owns a complete pair. The FP32
// association matches the Q = 8 form (two ascending eight-source sums + join).
__device__ __forceinline__ void receive_dedicated(const DenseMlpArgs &a, uint8_t *arena,
                                                  uint32_t epoch, int cta, int tid) {
  static_assert(kDedicatedReceiveCtas * kConsumerThreads * 2 == kH,
                "dedicated receive lanes partition all public output bytes");
  const int global_pair = (cta - kWorkCtas) * kConsumerThreads + tid;
  const int item = global_pair / kPairRsCount, pair = global_pair % kPairRsCount;
  const size_t o = size_t(global_pair) * 2;
  const uint32_t rw = residual_pair(a, o);
  (void)ag_pair_wait(arena + ar_pair_slot(epoch, a.rank, item) + size_t(pair) * 8, epoch);
  uint64_t records[kWorld];
  ar_pairs_poll16(arena + ar_pair_slot(epoch, 0, item), pair, epoch, records);
  float lo0 = 0.f, hi0 = 0.f, lo1 = 0.f, hi1 = 0.f;
#pragma unroll
  for (int src = 0; src < kWorld / 2; ++src) {
    const uint32_t v0 = uint32_t(records[src]), v1 = uint32_t(records[src + kWorld / 2]);
    lo0 = __fadd_rn(lo0, bf16_lo(v0));
    hi0 = __fadd_rn(hi0, bf16_hi(v0));
    lo1 = __fadd_rn(lo1, bf16_lo(v1));
    hi1 = __fadd_rn(hi1, bf16_hi(v1));
  }
  const uint32_t hw = pack_bf16x2(__fadd_rn(lo0, lo1), __fadd_rn(hi0, hi1));
  *reinterpret_cast<uint32_t *>(a.hidden_states + o) = hw;
  *reinterpret_cast<uint32_t *>(a.output + o) =
      pack_bf16x2(__fadd_rn(bf16_lo(hw), bf16_lo(rw)), __fadd_rn(bf16_hi(hw), bf16_hi(rw)));
}


// ---- producer: the page sequence of CTA c (one thread)
// ---------------------------------------------------------------------
__device__ __forceinline__ void producer_main(RingProducer &prod, const DenseMlpArgs &a, int cta) {
  // The four GU pages have already been issued by producer lanes at entry.
  // All call sites begin at full[4]; the existing xq/GU retirement guards
  // still retire every reader before the two DOWN overwrite issues.
  static_assert(kGuPages == 4 && kDownPagesPerCta == 2,
                "entry GU issues leave exactly two guarded DOWN pages");
  if (prod.item != uint32_t(kGuPages))
    asm volatile("trap;");
  if (is_down_cta(cta)) {
    const uint8_t *base =
        a.down_pages + size_t(cta - kWorkCtaBase) * kDownPagesPerCta * kDownPageBytes;
#pragma unroll 1
    for (int p = 0; p < kDownPagesPerCta; ++p)
      prod.page(base + size_t(p) * kDownPageBytes, kDownPageBytes);
  }
}

} // namespace dense
} // namespace m3
