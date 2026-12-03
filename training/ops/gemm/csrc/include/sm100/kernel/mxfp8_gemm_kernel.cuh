#pragma once

// Die-aware block-scaled MXFP8 forward GEMM kernel: E4M3 x E4M3 with UE8M0 scales per 32 elements
// of K, BF16 output. It is the BF16 die-aware kernel (bf16_gemm_kernel.cuh) with a block-scaled
// main loop: the same scheduler (per-die M-tile lists, claim / steal, cluster launch control,
// mailbox), warp roles, job order with the A-collector pairs and skewed unit boundary, and a BF16
// TMA-store epilogue.
//
// GEMM: C[M, N] = A[M, K] x B[N, K]^T, both operands K-major (TE "TN": A = x, B = W), C BF16
// row-major.
//
//   * k-tile = 128 bytes of K per row (128 E4M3). A slots 16 KB (128 rows x 128 B, 128-B swizzle),
//     4 MMAs of K = 32 per k-tile, each advancing the descriptors by 32 bytes.
//   * MMAs: tcgen05.mma.cta_group::2.kind::mxf8f6f4.block_scale (scale_vec 1X), scale factors in
//     TMEM.
//   * Work unit = 256 x 384: half X = 256 columns (TMEM [0, 256)), half Y = 128 columns (TMEM [256,
//     384)); TMEM [384, 512) holds the scale factors of the k-tiles being multiplied (two banks
//     used by consecutive jobs in turn). Plans with narrow units (kMetaFullUnits) end each list on
//     256-column units (half X only).
//   * Three rings: A (x rows, 16 KB + SFA atom), BX (W rows of half X, 16 KB + 2 SFB atoms) and BY
//     (W rows of half Y, 8 KB + 1 SFB atom), kNumA = kNumX = kNumY = 5 slots each, so 5 k-tiles of
//     a whole unit are in flight. The A k-tile arrives with the X job of the same k-tile (one full
//     barrier).
//   * Scale factors: per k-tile and 128 rows one swizzled atom of 512 bytes, TMA-loaded with the
//     data into the slot's SF area: SFA with the A slot (this CTA's 128 rows), SFB with the B slot
//     (all 256 / 128 columns of the half: both CTAs hold the full SFB, as in CUTLASS). Before the
//     MMAs of a job the issuer copies them into TMEM with tcgen05.cp.cta_group::2.32x128b.warpx4
//     (each CTA's shared memory into its own TMEM; one atom -> 4 TMEM columns).
//   * No tail pieces, no K split (plans for this kernel have NS0 = NS1 = 0, ID_K = 1).
//   * Shared memory: one dynamic buffer, no static __shared__; the control block (barriers,
//     mailbox, CLC response, TMEM address) sits in the alignment slack before the 1024-aligned data
//     or right after the data.
//
// Numerical contract: the block-scaled products are those of the tensor-core instruction (the same
// instruction cuBLASLt uses), accumulated in fp32 in TMEM over K in ascending k-tile order (one
// fp32 chain over K per element); one fp32 -> BF16 round-to-nearest-even per element.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "sm100/common/config.hpp"
#include "sm100/common/ptx.cuh"
#include "sm100/device/tile_scheduler.cuh"

namespace minimax::training::ops::gemm::sm100::mxfp8 {

// ---- geometry
constexpr int kTileNX = 256;              // N of half X (one 2-CTA MMA of N = 256)
constexpr int kTileNY = 128;              // N of half Y (one 2-CTA MMA of N = 128)
constexpr int kUnitN = kTileNX + kTileNY; // 384 columns per work unit
constexpr int kKTileBytes = 128;          // bytes of K per row in a k-tile
constexpr int kAccX = 0, kAccY = 256;     // TMEM columns of the halves
constexpr int kSfAtomBytes = 512;         // bytes of one swizzled scale atom (128 rows x 4 scales)
// TMEM columns of the scale factors: two banks of 64 columns, [384, 448) and [448, 512), used by
// consecutive jobs in turn. Inside a bank: SFA +0, SFB of half X +16 (2 atoms), SFB of half Y +48
// (1 atom).
constexpr int kSfBank0 = 384, kSfBankCols = 64;
constexpr int kSfaCol = 0, kSfbXCol = 16, kSfbYCol = 48;
constexpr int kABytes = kBlockM * kKTileBytes; // 16 KB: this CTA's 128 rows of A
constexpr int kBXBytes =
    (kTileNX / kCtaGroup) * kKTileBytes; // 16 KB: a CTA's 128 columns of half X
constexpr int kBYBytes = (kTileNY / kCtaGroup) * kKTileBytes; // 8 KB: a CTA's 64 columns of half Y
constexpr int kSfaBytes = kSfAtomBytes, kSfbXBytes = 2 * kSfAtomBytes, kSfbYBytes = kSfAtomBytes;
constexpr int kStagingBytes = 8192; // epilogue staging buffer per warpgroup: 64 rows x 64 BF16
constexpr int kNumA = 5, kNumX = 5, kNumY = 5; // ring slots: A, B of half X, B of half Y
constexpr int kLag = 1;
// Claim-ahead distance in load jobs (see kBf16ClaimAhead); a k-tile here carries 32 KB per CTA.
constexpr int kMxfp8ClaimAhead = 24;

// dynamic shared memory, offsets from the 1024-aligned base: [A ring][BX ring][BY ring][2
// staging][SFA][SFX][SFY]
constexpr int kOffsetA = 0;
constexpr int kOffsetBX = kOffsetA + kNumA * kABytes;
constexpr int kOffsetBY = kOffsetBX + kNumX * kBXBytes;
constexpr int kOffsetStaging = kOffsetBY + kNumY * kBYBytes;
constexpr int kOffsetSfa = kOffsetStaging + 2 * kStagingBytes;
constexpr int kOffsetSfbX = kOffsetSfa + kNumA * kSfaBytes;
constexpr int kOffsetSfbY = kOffsetSfbX + kNumX * kSfbXBytes;
constexpr int kDataBytes = kOffsetSfbY + kNumY * kSfbYBytes;
// control block (byte offsets): mbarriers, then the mailbox ring, the CLC response and the TMEM
// address
constexpr int kCtrlXFull = 0;
constexpr int kCtrlXEmpty = kCtrlXFull + 8 * kNumX;
constexpr int kCtrlYFull = kCtrlXEmpty + 8 * kNumX;
constexpr int kCtrlYEmpty = kCtrlYFull + 8 * kNumY;
constexpr int kCtrlAEmpty = kCtrlYEmpty + 8 * kNumY;
constexpr int kCtrlAccFull = kCtrlAEmpty + 8 * kNumA;
constexpr int kCtrlAccEmpty = kCtrlAccFull + 16;
constexpr int kCtrlClaim = kCtrlAccEmpty + 16;
constexpr int kCtrlClc = kCtrlClaim + 8;
constexpr int kCtrlMailbox = (kCtrlClc + 8 + 15) & ~15;
constexpr int kCtrlClcResponse = kCtrlMailbox + 8 * kMailboxEntries;
constexpr int kCtrlTmem = kCtrlClcResponse + 16;
constexpr int kCtrlBytes = (kCtrlTmem + 16 + 15) & ~15;
// the control block lies in [raw, base) when that gap holds it, else right after the data:
// kCtrlBytes <= 512 keeps both cases inside kDataBytes + 1024 bytes
constexpr int kMxfp8SmemBytes = kDataBytes + 1024;
static_assert(kCtrlBytes <= 512, "control block");
static_assert(kMxfp8SmemBytes <= 232448, "shared memory");
static_assert((kOffsetBX % 1024) == 0 && (kOffsetBY % 1024) == 0 && (kOffsetStaging % 1024) == 0 &&
                  (kBYBytes % 1024) == 0,
              "SW128 alignment");
static_assert(kSfaCol + 4 <= kSfbXCol && kSfbXCol + 8 <= kSfbYCol && kSfbYCol + 4 <= kSfBankCols &&
                  kSfBank0 + 2 * kSfBankCols <= 512,
              "TMEM SF columns");

// block-scaled instruction descriptor without N and the scale ids: A / B format E4M3 (0), scale
// format UE8M0 (bit 23 = 1), M = 256 (bits [24, 29) = 16), both K-major, dense, K = 32
constexpr uint32_t kMxfp8IDesc = (0u << 7) | (0u << 10) | (1u << 23) | (16u << 24);
template <int N> __host__ __device__ constexpr uint32_t idesc_n() {
  return kMxfp8IDesc | ((uint32_t)(N >> 3) << 17);
}
// scale ids: bits [29, 31) a_sf_id, bits [4, 6) b_sf_id
__host__ __device__ constexpr uint32_t idesc_sfid(uint32_t d, int a_id, int b_id) {
  return d | ((uint32_t)a_id << 29) | ((uint32_t)b_id << 4);
}

// ---- operands
// Tensor maps of one product: A {K bytes, M} box {128, 128}; BX {K bytes, N} box {128, 128}; BY box
// {128, 64}; SFA / SFX / SFY: 3-D uint32 views {128 words, KA atoms, RB row blocks} of the swizzled
// scales with boxes {128, 1, 1} / {128, 1, 2} / {128, 1, 1}; C {N, M} BF16 box {64, 64}.
struct Mxfp8Maps {
  CUtensorMap A, BX, BY, SFA, SFX, SFY, C;
  int rows; // M extent
  int pad;
};

// ---- epilogue
// fp32 -> BF16 of 64 values, round-to-nearest-even, packed in pairs.
__device__ __forceinline__ void pack64(const uint32_t (&v)[64], uint32_t (&p)[32]) {
#pragma unroll
  for (int i = 0; i < 32; i++) {
    nv_bfloat162 b2 = __float22bfloat162_rn(
        make_float2(__uint_as_float(v[2 * i]), __uint_as_float(v[2 * i + 1])));
    p[i] = *reinterpret_cast<uint32_t *>(&b2);
  }
}
// One box of 64 rows (rows [64 hr, +64) of the warpgroup) x 64 BF16 columns from p (this thread's
// packed row), stored at {col, m0_cta + 64 hr}: the staging discipline of the BF16 dgrad epilogue
// (dgrad_store_box).
__device__ __forceinline__ void store_box(const uint32_t (&p)[32], int hr, int row, int wg,
                                          bool issuer, int m0_cta, int col, int M, int N,
                                          uint32_t stg_smem, char *stg_gen,
                                          const CUtensorMap *C_tmap, bool reuse = true) {
  if (issuer && reuse)
    bulk_wait_group_read<0>(); // the staging buffer is the one of the previous box
  bar_sync_epilogue_wg(wg);
  if ((row >> 6) == hr) {
#pragma unroll
    for (int c = 0; c < 8; c++)
      *reinterpret_cast<uint4 *>(stg_gen + stg_swizzled_offset(row & 63, c)) =
          make_uint4(p[4 * c], p[4 * c + 1], p[4 * c + 2], p[4 * c + 3]);
    fence_proxy_async_shared_cta();
  }
  bar_sync_epilogue_wg(wg);
  if (issuer) {
    if (m0_cta + 64 * hr < M && col < N)
      tma_store_2d_hint(C_tmap, stg_smem, col, m0_cta + 64 * hr, kL2EvictFirst);
    bulk_commit_group();
  }
}

// Halves of an item: xcol / ycol = first output column of half X (256 wide) / half Y (128 wide), -1
// if the item has none. A whole unit at n0 has X at n0 and Y at n0 + 256 (if any column of it is
// inside N); a unit with at most 128 columns left is computed as a Y half at n0 (N = 128 MMAs
// instead of a half-empty N = 256 one); a tail piece (hc 1 / 2) is the X / Y half of its unit
// alone.
struct Halves {
  int xcol, ycol;
};
__device__ __forceinline__ Halves item_halves(const Item &it, int N, int nfull) {
  Halves h;
  if (nfull > 0 && it.n_cl >= nfull) { // narrow tail unit: 256 columns, half X only
    h.xcol = (it.hc == 2) ? -1 : nfull * kUnitN + (it.n_cl - nfull) * kTileNX;
    h.ycol = -1;
    return h;
  }
  const int n0 = it.n_cl * kUnitN;
  if (N - n0 <= kTileNY) {
    h.xcol = -1;
    h.ycol = (it.hc == 1) ? -1 : n0;
    return h;
  }
  h.xcol = (it.hc == 2) ? -1 : n0;
  h.ycol = (it.hc == 1 || n0 + kTileNX >= N) ? -1 : n0 + kTileNX;
  return h;
}

// =================================================================================================
// The kernel. Arguments: mp (tensor maps, passed by value), M (rows of A / C), N, KT (k-tiles of
// K), sm_die, meta, ws, sms_die1. Grid (2, 1, clusters), 320 threads, kMxfp8SmemBytes of dynamic
// shared memory. The launch is a programmatic dependent of the scale swizzle that precedes it on
// the stream.
// =================================================================================================
__global__ __cluster_dims__(kCtaGroup, 1, 1)
    __launch_bounds__(kThreads,
                      1) void mxfp8_gemm_kernel(const __grid_constant__ Mxfp8Maps mp, int M, int N,
                                                int KT, const int32_t *sm_die, const int32_t *meta,
                                                int32_t *ws, int sms_die1) {
  constexpr int kSkew = kLag + 1;
  // unit tail: the last kSkewTail k-tiles of half X run before those of half Y, so that the
  // epilogue drains X while the MMAs of Y finish; the A ring holds kSkewTail + 1 k-tiles then. Unit
  // head: kSkewHead X jobs before the first Y job (time for the epilogue to drain the previous
  // unit's Y).
  constexpr int kSkewTail =
      kNumA - 2; // 3: the faster X drain needs less tail; the A ring keeps a slot for the next head
  constexpr int kSkewHead = (kNumA >= kSkew + 2) ? kSkew + 1 : kSkew;
  static_assert(kNumA == kNumX && kNumX >= kSkewTail + 2 && kNumX >= kSkewHead + 1 && kNumY >= 2,
                "ring configuration");
  const int tid = threadIdx.x, warp_id = tid / kWarpSize, lane_id = tid % kWarpSize;
  const int cta_rank = cluster_ctarank();

  extern __shared__ __align__(1024) char smem_ptr[];
  const uint32_t smem_raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t smem = (smem_raw + 1023u) & ~1023u;
  char *smem_gen = smem_ptr + (smem - smem_raw);
  const uint32_t ctrl =
      (smem - smem_raw >= (uint32_t)kCtrlBytes) ? smem_raw : smem + (uint32_t)kDataBytes;
  char *ctrl_gen = smem_ptr + (ctrl - smem_raw);
  const uint32_t a_base = smem + kOffsetA, bx_base = smem + kOffsetBX, by_base = smem + kOffsetBY;
  const uint32_t stg_smem = smem + kOffsetStaging;
  char *stg_gen = smem_gen + kOffsetStaging;
  const uint32_t sfa_base = smem + kOffsetSfa, sfx_base = smem + kOffsetSfbX,
                 sfy_base = smem + kOffsetSfbY;

  const int xfull_mbar = (int)(ctrl + kCtrlXFull), xempty_mbar = (int)(ctrl + kCtrlXEmpty);
  const int yfull_mbar = (int)(ctrl + kCtrlYFull), yempty_mbar = (int)(ctrl + kCtrlYEmpty);
  const int aempty_mbar = (int)(ctrl + kCtrlAEmpty);
  const int accfull_mbar = (int)(ctrl + kCtrlAccFull), accempty_mbar = (int)(ctrl + kCtrlAccEmpty);
  const int creq = (int)(ctrl + kCtrlClaim);
  const uint32_t mbox = ctrl + kCtrlMailbox;
  volatile int *tmem_addr = reinterpret_cast<volatile int *>(ctrl_gen + kCtrlTmem);
  volatile int *last_flag =
      reinterpret_cast<volatile int *>(ctrl_gen + kCtrlTmem + 4); // [2]: per epilogue warpgroup

  if (warp_id == 0 && elect_sync()) {
    // full barriers: one arrival per phase, rank 0's expect_tx with the bytes of both CTAs (rank
    // 1's loads complete on rank 0's barrier; the transaction count may go negative until rank 0
    // arrives)
    for (int i = 0; i < kNumX; i++) {
      mbarrier_init(xfull_mbar + i * 8, 1);
      mbarrier_init(xempty_mbar + i * 8, 1);
    }
    for (int i = 0; i < kNumY; i++) {
      mbarrier_init(yfull_mbar + i * 8, 1);
      mbarrier_init(yempty_mbar + i * 8, 1);
    }
    for (int i = 0; i < kNumA; i++)
      mbarrier_init(aempty_mbar + i * 8, 1);
    for (int i = 0; i < 2; i++) {
      mbarrier_init(accfull_mbar + i * 8, 1);
      mbarrier_init(accempty_mbar + i * 8, kNumEpilogueWarps * kCtaGroup);
    }
    mbarrier_init(creq, 1);
    mbarrier_init((int)(ctrl + kCtrlClc), 1);
    fence_mbarrier_init_release_cluster();
    for (int i = 0; i < kMailboxEntries; i++)
      mailbox_store_local(mbox + 8u * (uint32_t)i, 0xFFFFFFFFull);
    prefetch_tensormap(&mp.A);
    prefetch_tensormap(&mp.BX);
    prefetch_tensormap(&mp.BY);
    prefetch_tensormap(&mp.SFA);
    prefetch_tensormap(&mp.SFX);
    prefetch_tensormap(&mp.SFY);
    prefetch_tensormap(&mp.C);
  } else if (warp_id == 1) {
    tcgen05_alloc_cols((int)(ctrl + kCtrlTmem), kTmemCols);
    tcgen05_relinquish_alloc_permit();
    tcgen05_fence_before_thread_sync(); // the allocation result, before the barrier that publishes
                                        // it
  }

  const uint32_t sm = smid();
  const int cta_die = (sm < (uint32_t)kSmTableInts && sm_die[sm] == 1) ? 1 : 0;
  const bool asker = (cta_rank == 1) && (warp_id == 0) && (lane_id == 0);
  // the scheduler counts k-tiles of 64 "elements": pass 64 per k-tile
  Schedule s = make_schedule<true>(meta, sms_die1, KT * 64, false);
  if (s.clc && (long long)gridDim.z < (long long)die_items(s.mc0, s.nc, s.ns0, s.split) +
                                          (long long)die_items(s.mc1, s.nc, s.ns1, s.split))
    s.clc = 0;
  const uint64_t a_pol = meta[kMetaAEvictLast]
                             ? kL2EvictLast
                             : (meta[kMetaAEvictFirst] ? kL2EvictFirst : kL2EvictNormal);
  const uint64_t b_pol = meta[kMetaBEvictFirst]
                             ? kL2EvictFirst
                             : (meta[kMetaBEvictLast] ? kL2EvictLast : kL2EvictNormal);

  int code0 = 0;
  uint64_t mbox0 = 0;
  if (warp_id == 1 && cta_rank == 1) {
    if (lane_id == 0) {
      code0 = die_claim_code(ws, s, cta_die);
      mbox0 = pack_item(decode_item<true>(code0, s, meta), 0);
    }
    __syncwarp();
  }
  cluster_sync_all();
  tcgen05_fence_after_thread_sync();
  const int taddr = *tmem_addr;

  if (warp_id == 0) {
    // ============================================================================ TMA producer
    // (both CTAs) The swizzled scales come from the preceding grid (programmatic dependent launch):
    // the producer is their only reader, so only it waits for that grid; set-up, claims and the
    // other roles overlap the swizzle.
    int early_n = 0; // jobs X[0, early_n) and Y[0, early_n) of claim 0: issued before the item loop
    {
      // The operand bytes do not come from the swizzle grid (it started after all earlier work of
      // the stream had completed). A whole first unit (halves X and Y): its first kNumX k-tiles of
      // A and W go straight into ring slots 0 .. kNumX - 1 (all free, phase 0) now, their full
      // barriers announcing the scale atoms as well, and the atoms are loaded once the swizzle grid
      // has completed. Any other first item: its first k-tiles are brought into L2.
      Item it0 = mailbox_item(mbox, 0, lane_id);
      int ne = 0, kc0 = 0, m0c = 0;
      Halves hv0{-1, -1};
      if (it0.valid) {
        it0.kdir = 0;
        kc0 = item_kc(it0, s);
        hv0 = item_halves(it0, N, s.nfull);
        m0c = it0.m_cl * kTileM + cta_rank * kBlockM;
        if (kc0 > 0 && hv0.xcol >= 0 && hv0.ycol >= 0)
          ne = imin(kc0, imin(kNumX, kNumY));
      }
      if (ne > 0) {
        if (elect_sync()) {
          for (int j = 0; j < ne; j++) {
            const int kp = item_kp(j, kc0, it0, s, meta);
            const uint32_t xbar = (uint32_t)(xfull_mbar + j * 8) & kPeerBitMask;
            const uint32_t ybar = (uint32_t)(yfull_mbar + j * 8) & kPeerBitMask;
            if (cta_rank == 0)
              mbarrier_arrive_expect_tx_local(
                  (int)xbar, kCtaGroup * (kABytes + kBXBytes + kSfaBytes + kSfbXBytes));
            tma_2d_2sm(a_base + (uint32_t)j * (uint32_t)kABytes, &mp.A, kp * kKTileBytes, m0c, xbar,
                       a_pol);
            tma_2d_2sm(bx_base + (uint32_t)j * (uint32_t)kBXBytes, &mp.BX, kp * kKTileBytes,
                       hv0.xcol + cta_rank * (kTileNX / kCtaGroup), xbar, b_pol);
            if (cta_rank == 0)
              mbarrier_arrive_expect_tx_local((int)ybar, kCtaGroup * (kBYBytes + kSfbYBytes));
            tma_2d_2sm(by_base + (uint32_t)j * (uint32_t)kBYBytes, &mp.BY, kp * kKTileBytes,
                       hv0.ycol + cta_rank * (kTileNY / kCtaGroup), ybar, b_pol);
          }
        }
        __syncwarp();
        asm volatile("griddepcontrol.wait;" ::: "memory");
        if (elect_sync()) {
          for (int j = 0; j < ne; j++) {
            const int kp = item_kp(j, kc0, it0, s, meta);
            const uint32_t xbar = (uint32_t)(xfull_mbar + j * 8) & kPeerBitMask;
            const uint32_t ybar = (uint32_t)(yfull_mbar + j * 8) & kPeerBitMask;
            tma_3d_2sm(sfa_base + (uint32_t)j * (uint32_t)kSfaBytes, &mp.SFA, 0, kp, m0c >> 7, xbar,
                       a_pol);
            if (cta_rank == 0)
              tma_3d_2sm_mc(sfx_base + (uint32_t)j * (uint32_t)kSfbXBytes, &mp.SFX, 0, kp,
                            hv0.xcol >> 7, xbar, (uint16_t)0x3, b_pol);
            if (cta_rank == 1)
              tma_3d_2sm_mc(sfy_base + (uint32_t)j * (uint32_t)kSfbYBytes, &mp.SFY, 0, kp,
                            hv0.ycol >> 7, ybar, (uint16_t)0x3, b_pol);
          }
        }
        __syncwarp();
        early_n = ne;
      } else if (it0.valid && elect_sync()) {
        for (int j = 0; j < imin(kc0, kNumX) && (hv0.xcol >= 0 || hv0.ycol >= 0); j++) {
          const int kp = item_kp(j, kc0, it0, s, meta);
          tma_prefetch_2d(&mp.A, kp * kKTileBytes, m0c, a_pol);
          if (hv0.xcol >= 0)
            tma_prefetch_2d(&mp.BX, kp * kKTileBytes, hv0.xcol + cta_rank * (kTileNX / kCtaGroup),
                            b_pol);
          if (hv0.ycol >= 0)
            tma_prefetch_2d(&mp.BY, kp * kKTileBytes, hv0.ycol + cta_rank * (kTileNY / kCtaGroup),
                            b_pol);
        }
      }
      if (ne == 0) {
        __syncwarp();
        asm volatile("griddepcontrol.wait;" ::: "memory");
      }
    }
    int k = 0;
    uint32_t x_slot = 0, x_phase = 0, y_slot = 0,
             y_phase = 0; // the A k-tile of an X job sits in A slot x_slot
    for (;;) {
      Item it = mailbox_item(mbox, k, lane_id);
      if (!it.valid)
        break;
      it.kdir = 0; // k-tiles always in ascending order (one fp32 chain over K per element)
      const int kc = item_kc(it, s);
      if (kc <= 0) {
        if (asker)
          mbarrier_arrive_local(creq);
        k++;
        continue;
      }
      const Halves hv = item_halves(it, N, s.nfull);
      if (hv.xcol < 0 && hv.ycol < 0) {
        if (asker)
          mbarrier_arrive_local(creq);
        k++;
        continue;
      }
      const bool has_x = hv.xcol >= 0, has_y = hv.ycol >= 0;
      const int m0_cta = it.m_cl * kTileM + cta_rank * kBlockM;
      const int njobs = (has_x && has_y) ? 2 * kc : kc;
      const int claim_at = imax(njobs - kMxfp8ClaimAhead, 0);
      int q = 0;
      // job X[j]: A k-tile (this CTA's 128 rows) + SFA, B k-tile of half X (this CTA's 128 columns)
      // + SFB of all 256 columns of the half
      auto load_x = [&](int j) {
        if (asker && q == claim_at)
          mbarrier_arrive_local(creq);
        __syncwarp();
        const int kp = item_kp(j, kc, it, s, meta);
        const bool done = k == 0 && j < early_n; // issued before the item loop
        if (!done)
          mbarrier_wait_fast(xempty_mbar + (int)x_slot * 8, (int)(x_phase ^ 1u));
        if (!done && elect_sync()) {
          const uint32_t fbar = (uint32_t)(xfull_mbar + (int)x_slot * 8) & kPeerBitMask;
          tma_2d_2sm(a_base + x_slot * (uint32_t)kABytes, &mp.A, kp * kKTileBytes, m0_cta, fbar,
                     a_pol);
          tma_3d_2sm(sfa_base + x_slot * (uint32_t)kSfaBytes, &mp.SFA, 0, kp, m0_cta >> 7, fbar,
                     a_pol);
          tma_2d_2sm(bx_base + x_slot * (uint32_t)kBXBytes, &mp.BX, kp * kKTileBytes,
                     hv.xcol + cta_rank * (kTileNX / kCtaGroup), fbar, b_pol);
          // SFB of half X: loaded once per pair by rank 0, multicast into both CTAs (both copies
          // count on rank 0's barrier)
          if (cta_rank == 0)
            tma_3d_2sm_mc(sfx_base + x_slot * (uint32_t)kSfbXBytes, &mp.SFX, 0, kp, hv.xcol >> 7,
                          fbar, (uint16_t)0x3, b_pol);
          if (cta_rank == 0)
            mbarrier_arrive_expect_tx_local(
                (int)fbar, kCtaGroup * (kABytes + kBXBytes + kSfaBytes + kSfbXBytes));
        }
        __syncwarp();
        if (++x_slot == (uint32_t)kNumX) {
          x_slot = 0;
          x_phase ^= 1u;
        }
        q++;
      };
      // job Y[j]: B k-tile of half Y (this CTA's 64 columns) + SFB of its 128 columns; A stays from
      // X[j], or (with_a: an item without half X) the A k-tile + SFA come with this job, under its
      // full barrier
      auto load_y = [&](int j, bool with_a) {
        if (asker && q == claim_at)
          mbarrier_arrive_local(creq);
        __syncwarp();
        const int kp = item_kp(j, kc, it, s, meta);
        const bool done =
            k == 0 && j < early_n; // issued before the item loop (never with_a: claim 0 has half X)
        if (!done)
          mbarrier_wait_fast(yempty_mbar + (int)y_slot * 8, (int)(y_phase ^ 1u));
        if (!done && with_a)
          mbarrier_wait_fast(xempty_mbar + (int)x_slot * 8, (int)(x_phase ^ 1u));
        if (!done && elect_sync()) {
          if (with_a) { // the A k-tile takes X slot x_slot (B part unused), under that slot's full
                        // barrier
            const uint32_t xbar = (uint32_t)(xfull_mbar + (int)x_slot * 8) & kPeerBitMask;
            tma_2d_2sm(a_base + x_slot * (uint32_t)kABytes, &mp.A, kp * kKTileBytes, m0_cta, xbar,
                       a_pol);
            tma_3d_2sm(sfa_base + x_slot * (uint32_t)kSfaBytes, &mp.SFA, 0, kp, m0_cta >> 7, xbar,
                       a_pol);
            if (cta_rank == 0)
              mbarrier_arrive_expect_tx_local((int)xbar, kCtaGroup * (kABytes + kSfaBytes));
          }
          const uint32_t fbar = (uint32_t)(yfull_mbar + (int)y_slot * 8) & kPeerBitMask;
          tma_2d_2sm(by_base + y_slot * (uint32_t)kBYBytes, &mp.BY, kp * kKTileBytes,
                     hv.ycol + cta_rank * (kTileNY / kCtaGroup), fbar, b_pol);
          // SFB of half Y: loaded once per pair by rank 1, multicast into both CTAs
          if (cta_rank == 1)
            tma_3d_2sm_mc(sfy_base + y_slot * (uint32_t)kSfbYBytes, &mp.SFY, 0, kp, hv.ycol >> 7,
                          fbar, (uint16_t)0x3, b_pol);
          if (cta_rank == 0)
            mbarrier_arrive_expect_tx_local((int)fbar, kCtaGroup * (kBYBytes + kSfbYBytes));
        }
        __syncwarp();
        if (with_a && ++x_slot == (uint32_t)kNumX) {
          x_slot = 0;
          x_phase ^= 1u;
        }
        if (++y_slot == (uint32_t)kNumY) {
          y_slot = 0;
          y_phase ^= 1u;
        }
        q++;
      };
      if (!has_y) {
        for (int j = 0; j < kc; j++)
          load_x(j);
      } else if (!has_x) {
        for (int j = 0; j < kc; j++)
          load_y(j, true);
      } else {
        const int d0 = imin(kSkewHead, kc), d1 = imin(kSkewTail, kc - d0);
        for (int j = 0; j < d0; j++)
          load_x(j);
        for (int j = 0; j < d0; j++)
          load_y(j, false);
        for (int j = d0; j < kc - d1; j++) {
          load_x(j);
          load_y(j, false);
        }
        for (int j = kc - d1; j < kc; j++)
          load_x(j);
        for (int j = kc - d1; j < kc; j++)
          load_y(j, false);
      }
      k++;
    }
    // every slot released by the MMAs (their commits arrive in this CTA's barriers before it exits)
    for (int i = 0; i < kNumX; i++) {
      mbarrier_wait_fast(xempty_mbar + (int)x_slot * 8, (int)(x_phase ^ 1u));
      if (++x_slot == (uint32_t)kNumX) {
        x_slot = 0;
        x_phase ^= 1u;
      }
    }
    for (int i = 0; i < kNumY; i++) {
      mbarrier_wait_fast(yempty_mbar + (int)y_slot * 8, (int)(y_phase ^ 1u));
      if (++y_slot == (uint32_t)kNumY) {
        y_slot = 0;
        y_phase ^= 1u;
      }
    }
    __syncwarp();
  } else if (warp_id == 1) {
    if (cta_rank == 0) {
      // ========================================================================== MMA issuer (rank
      // 0)
      int k = 0;
      uint32_t ax = 0, ar = 0, x_slot = 0, x_phase = 0, y_slot = 0, y_phase = 0, ux = 0, uy = 0;
      constexpr uint32_t kIDescX = idesc_n<kTileNX>(), kIDescY = idesc_n<kTileNY>();
      constexpr uint64_t kKStep = (uint64_t)(32 >> 4); // 32 bytes of K per MMA
      const uint64_t adesc0 = make_desc_k((int)a_base), bxdesc0 = make_desc_k((int)bx_base),
                     bydesc0 = make_desc_k((int)by_base);
      const uint32_t tbase = (uint32_t)taddr;
      uint32_t sfb = tbase + kSfBank0; // scale-factor bank of the next job (alternates)
      auto next_bank = [&]() {
        sfb = (sfb == tbase + kSfBank0) ? tbase + kSfBank0 + kSfBankCols : tbase + kSfBank0;
      };
      auto copy_sfa = [&](uint32_t as) {
        tcgen05_cp_sf(sfb + kSfaCol, make_desc_sf(sfa_base + as * (uint32_t)kSfaBytes));
      };
      // SFB of half X: atom b (N block b of the half) -> columns +4 b
      auto copy_sfx = [&](uint32_t xs) {
        tcgen05_cp_sf(sfb + kSfbXCol, make_desc_sf(sfx_base + xs * (uint32_t)kSfbXBytes));
        tcgen05_cp_sf(sfb + kSfbXCol + 4,
                      make_desc_sf(sfx_base + xs * (uint32_t)kSfbXBytes + kSfAtomBytes));
      };
      auto copy_sfy = [&](uint32_t ys) {
        tcgen05_cp_sf(sfb + kSfbYCol, make_desc_sf(sfy_base + ys * (uint32_t)kSfbYBytes));
      };
      for (;;) {
        Item it = mailbox_item(mbox, k, lane_id);
        if (!it.valid)
          break;
        const int kc = item_kc(it, s);
        if (kc <= 0) {
          k++;
          continue;
        }
        const Halves hv = item_halves(it, N, s.nfull);
        if (hv.xcol < 0 && hv.ycol < 0) {
          k++;
          continue;
        }
        const bool has_x = hv.xcol >= 0, has_y = hv.ycol >= 0;
        auto mma_x = [&](bool first, uint32_t as, bool rel_a, bool last) {
          mbarrier_wait_fast(xfull_mbar + (int)x_slot * 8, (int)x_phase);
          tcgen05_fence_after_thread_sync();
          if (elect_sync()) {
            copy_sfa(as);
            copy_sfx(x_slot);
            const uint64_t ad = adesc0 + (uint64_t)as * (kABytes >> 4),
                           bd = bxdesc0 + (uint64_t)x_slot * (kBXBytes >> 4);
#pragma unroll
            for (int k2 = 0; k2 < 4; k2++)
              mma_block_scaled<BlockScaledKind::kMxf8f6f4, 0>(
                  tbase + kAccX, ad + (uint64_t)k2 * kKStep, bd + (uint64_t)k2 * kKStep,
                  idesc_sfid(kIDescX, k2, k2), (sfb + kSfaCol) | ((uint32_t)k2 << 30),
                  (sfb + kSfbXCol) | ((uint32_t)k2 << 30), (first && k2 == 0) ? 0 : 1);
            if (rel_a)
              tcgen05_commit_multicast(xempty_mbar + (int)x_slot * 8); // the A k-tile's last reader
            if (last)
              tcgen05_commit_multicast(accfull_mbar + 0 * 8);
          }
          __syncwarp();
          next_bank();
          if (++x_slot == (uint32_t)kNumX) {
            x_slot = 0;
            x_phase ^= 1u;
          }
        };
        auto mma_y = [&](bool first, uint32_t as, bool last) {
          mbarrier_wait_fast(yfull_mbar + (int)y_slot * 8, (int)y_phase);
          tcgen05_fence_after_thread_sync();
          if (elect_sync()) {
            copy_sfa(as);
            copy_sfy(y_slot);
            const uint64_t ad = adesc0 + (uint64_t)as * (kABytes >> 4),
                           bd = bydesc0 + (uint64_t)y_slot * (kBYBytes >> 4);
#pragma unroll
            for (int k2 = 0; k2 < 4; k2++)
              mma_block_scaled<BlockScaledKind::kMxf8f6f4, 0>(
                  tbase + kAccY, ad + (uint64_t)k2 * kKStep, bd + (uint64_t)k2 * kKStep,
                  idesc_sfid(kIDescY, k2, k2), (sfb + kSfaCol) | ((uint32_t)k2 << 30),
                  (sfb + kSfbYCol) | ((uint32_t)k2 << 30), (first && k2 == 0) ? 0 : 1);
            tcgen05_commit_multicast(yempty_mbar + (int)y_slot * 8);
            tcgen05_commit_multicast(xempty_mbar +
                                     (int)as * 8); // X slot of its k-tile (A + B half X)
            if (last)
              tcgen05_commit_multicast(accfull_mbar + 1 * 8);
          }
          __syncwarp();
          next_bank();
          if (++y_slot == (uint32_t)kNumY) {
            y_slot = 0;
            y_phase ^= 1u;
          }
        };
        // body job: X and Y of one k-tile on one A k-tile (X fills the A collector, Y reuses it)
        auto mma_pair = [&]() {
          mbarrier_wait_fast(xfull_mbar + (int)x_slot * 8, (int)x_phase);
          mbarrier_wait_fast(yfull_mbar + (int)y_slot * 8, (int)y_phase);
          tcgen05_fence_after_thread_sync();
          if (elect_sync()) {
            copy_sfa(ax);
            copy_sfx(x_slot);
            copy_sfy(y_slot);
            const uint64_t ad = adesc0 + (uint64_t)ax * (kABytes >> 4);
            const uint64_t bdx = bxdesc0 + (uint64_t)x_slot * (kBXBytes >> 4),
                           bdy = bydesc0 + (uint64_t)y_slot * (kBYBytes >> 4);
#pragma unroll
            for (int k2 = 0; k2 < 4; k2++) {
              mma_block_scaled<BlockScaledKind::kMxf8f6f4, 1>(
                  tbase + kAccX, ad + (uint64_t)k2 * kKStep, bdx + (uint64_t)k2 * kKStep,
                  idesc_sfid(kIDescX, k2, k2), (sfb + kSfaCol) | ((uint32_t)k2 << 30),
                  (sfb + kSfbXCol) | ((uint32_t)k2 << 30), 1);
              mma_block_scaled<BlockScaledKind::kMxf8f6f4, 2>(
                  tbase + kAccY, ad + (uint64_t)k2 * kKStep, bdy + (uint64_t)k2 * kKStep,
                  idesc_sfid(kIDescY, k2, k2), (sfb + kSfaCol) | ((uint32_t)k2 << 30),
                  (sfb + kSfbYCol) | ((uint32_t)k2 << 30), 1);
            }
            tcgen05_commit_multicast(xempty_mbar + (int)x_slot * 8);
            tcgen05_commit_multicast(yempty_mbar + (int)y_slot * 8);
          }
          __syncwarp();
          next_bank();
          if (++x_slot == (uint32_t)kNumX) {
            x_slot = 0;
            x_phase ^= 1u;
          }
          if (++y_slot == (uint32_t)kNumY) {
            y_slot = 0;
            y_phase ^= 1u;
          }
          if (++ax == (uint32_t)kNumA)
            ax = 0;
          ar = ax;
        };
        if (has_x) {
          mbarrier_wait_fast(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
          tcgen05_fence_after_thread_sync();
        }
        if (!has_y) {
          for (int j = 0; j < kc; j++) {
            mma_x(j == 0, ax, true, j == kc - 1);
            if (++ar == (uint32_t)kNumA)
              ar = 0;
            if (++ax == (uint32_t)kNumA)
              ax = 0;
          }
        } else if (!has_x) {
          // half Y alone: its jobs bring their own A k-tiles
          mbarrier_wait_fast(accempty_mbar + 1 * 8, (int)((uy & 1u) ^ 1u));
          tcgen05_fence_after_thread_sync();
          for (int j = 0; j < kc; j++) {
            mbarrier_wait_fast(xfull_mbar + (int)x_slot * 8,
                               (int)x_phase); // the A k-tile in X slot x_slot
            mma_y(j == 0, ax, j == kc - 1);
            if (++ax == (uint32_t)kNumA)
              ax = 0;
            if (++x_slot == (uint32_t)kNumX) {
              x_slot = 0;
              x_phase ^= 1u;
            }
          }
          ar = ax;
        } else {
          const int d0 = imin(kSkewHead, kc), d1 = imin(kSkewTail, kc - d0);
          for (int j = 0; j < d0; j++) {
            mma_x(j == 0, ax, false, j == kc - 1);
            if (++ax == (uint32_t)kNumA)
              ax = 0;
          }
          mbarrier_wait_fast(accempty_mbar + 1 * 8, (int)((uy & 1u) ^ 1u));
          tcgen05_fence_after_thread_sync();
          for (int j = 0; j < d0; j++) {
            mma_y(j == 0, ar, j == kc - 1);
            if (++ar == (uint32_t)kNumA)
              ar = 0;
          }
          for (int j = d0; j < kc - d1; j++)
            mma_pair();
          for (int j = kc - d1; j < kc; j++) {
            mma_x(false, ax, false, j == kc - 1);
            if (++ax == (uint32_t)kNumA)
              ax = 0;
          }
          for (int j = kc - d1; j < kc; j++) {
            mma_y(false, ar, j == kc - 1);
            if (++ar == (uint32_t)kNumA)
              ar = 0;
          }
        }
        if (has_x)
          ux++;
        if (has_y)
          uy++;
        k++;
      }
    } else {
      // =============================================================================== claimer
      // (rank 1)
      int k = 0;
      uint32_t clc_phase = 0;
      const int clc_mbar_a = (int)(ctrl + kCtrlClc);
      const int clc_resp_a = (int)(ctrl + kCtrlClcResponse);
      // one cancellation of a cluster that has not started (cluster launch control); true if it was
      // cancelled
      auto cancel_one = [&]() -> bool {
        fence_proxy_async_shared_cta();
        mbarrier_arrive_expect_tx_local(clc_mbar_a, 16);
        clc_try_cancel(clc_resp_a, clc_mbar_a);
        mbarrier_wait(clc_mbar_a, (int)clc_phase);
        clc_phase ^= 1u;
        return clc_is_canceled(clc_resp_a) != 0;
      };
      for (;;) {
        int code = 0;
        if (lane_id == 0) {
          if (k == 0) {
            code = code0;
            die_publish(mbox0, 0, mbox, 0u);
          } else {
            bool go = true;
            if (s.clc) {
              go = cancel_one();
              if (go)
                atomicAdd(ws + kWsDone, 1);
            }
            if (go)
              code = die_claim<true>(ws, s, meta, k, cta_die, mbox, 0u);
            else {
              code = -1;
              die_publish(pack_item(decode_item<true>(-1, s, meta), k), k, mbox, 0u);
            }
            // Both lists are exhausted (the counters only grow, so no claim finds work any more):
            // every cluster of the grid that has not started would only claim nothing and exit.
            // Cancel them here while this cluster finishes its last item, so that none is launched
            // at the end of the call (after a refused cancellation
            // -- SMs wanted by a higher-priority stream -- more clusters are pending than the
            // running ones cancel with their own claims). Each cancelled cluster is counted for
            // end_of_launch_reset.
            if (go && code < 0 && s.clc) {
              while (cancel_one())
                atomicAdd(ws + kWsDone, 1);
            }
          }
        }
        code = __shfl_sync(0xffffffffu, code, 0);
        if (code < 0)
          break;
        mbarrier_wait(creq, k & 1);
        __syncwarp();
        k++;
      }
      if (lane_id == 0)
        end_of_launch_reset(ws, (int)gridDim.z);
      __syncwarp();
    }
  } else {
    // ================================================================================ epilogue
    // (warps 2-9) Warpgroup wg drains columns [128 wg, +128) of half X and [64 wg, +64) of half Y
    // for the CTA's 128 rows.
    int k = 0;
    uint32_t ux = 0, uy = 0;
    const int q4 = warp_id % 4, wg = (warp_id - 2) / 4;
    const int row = q4 * kWarpSize + lane_id;
    const uint32_t lane_off = (uint32_t)(q4 * kWarpSize) << 16;
    const bool issuer = (warp_id == 2 + 4 * wg) && (lane_id == 0);
    const uint32_t my_stg = stg_smem + (uint32_t)(wg * kStagingBytes);
    char *my_stg_gen = stg_gen + wg * kStagingBytes;
    const int empty_x = (int)((uint32_t)(accempty_mbar + 0 * 8) & kPeerBitMask);
    const int empty_y = (int)((uint32_t)(accempty_mbar + 1 * 8) & kPeerBitMask);
    const int Mr = mp.rows;
    // The accumulator-full waits poll without the suspend-time hint: the drain of half X has to fit
    // the kSkewTail Y jobs of the unit tail, so the warps should see the commit as soon as it
    // lands. true for the cluster's last item: the entry of claim kk + 1 is published and carries
    // no work. Decided by the warpgroup's issuer and broadcast, so that the 128 threads take the
    // same staging path. The previous box of the warpgroup (an earlier item) may still be read by
    // its TMA store: wait for that before the first new buffer.
    auto last_item = [&](int kk) -> bool {
      if (issuer) {
        const uint64_t v = mailbox_load(mbox + (uint32_t)((kk + 1) % kMailboxEntries) * 8u);
        last_flag[wg] = (mailbox_tag_is(v, kk + 1) && !unpack_item(v).valid) ? 1 : 0;
        bulk_wait_group_read<0>();
      }
      bar_sync_epilogue_wg(wg);
      const bool l = last_flag[wg] != 0;
      bar_sync_epilogue_wg(
          wg); // every thread has read the flag before the issuer may write it again
      return l;
    };
    for (;;) {
      const Item it = mailbox_item(mbox, k, lane_id);
      if (!it.valid)
        break;
      if (item_kc(it, s) <= 0) {
        k++;
        continue;
      }
      const Halves hv = item_halves(it, N, s.nfull);
      if (hv.xcol < 0 && hv.ycol < 0) {
        k++;
        continue;
      }
      const bool has_x = hv.xcol >= 0, has_y = hv.ycol >= 0;
      const int m0_cta = it.m_cl * kTileM + cta_rank * kBlockM;
      const int colx = hv.xcol + wg * 128, coly = hv.ycol + wg * 64;
      const uint32_t tmx = (uint32_t)taddr + lane_off + (uint32_t)(kAccX + wg * 128);
      const uint32_t tmy = (uint32_t)taddr + lane_off + (uint32_t)(kAccY + wg * 64);
      // The cluster's last item (the next mailbox entry is published and carries no work): once its
      // accumulators are drained, no MMA reads and no TMA load writes the operand rings any more,
      // so every box gets its own staging buffer there (6 boxes of 8 KB per warpgroup from the
      // start of the A ring: 96 KB, the A ring and BX slot 0, both drained at that point) and the
      // stores need no wait for the previous box. The issuer of the warpgroup decides and
      // broadcasts through the control block.
      int nbox = 0;
      auto box_stg = [&](bool last) -> uint32_t {
        return last ? smem + (uint32_t)kOffsetA + (uint32_t)((wg * 6 + nbox) * kStagingBytes)
                    : my_stg;
      };
      auto box_gen = [&](bool last) -> char * {
        return last ? smem_gen + kOffsetA + (wg * 6 + nbox) * kStagingBytes : my_stg_gen;
      };
      if (has_x) {
        mbarrier_wait_fast(accfull_mbar + 0 * 8, (int)(ux & 1u));
        tcgen05_fence_after_thread_sync();
        uint32_t px0[32], px1[32];
        {
          // both 64-column loads before one wait: half X goes back to the MMAs one TMEM round trip
          // earlier
          uint32_t v0[64], v1[64];
          tcgen05_ld_32x32b_x64(tmx, v0);
          tcgen05_ld_32x32b_x64(tmx + 64, v1);
          tcgen05_wait_ld();
          tcgen05_fence_before_thread_sync();
          if (elect_sync())
            mbarrier_arrive_remote(empty_x);
          pack64(v0, px0);
          pack64(v1, px1);
        }
        if (has_y) {
          // half Y is drained right after half X (its MMAs end kSkewTail Y jobs after X's), before
          // any store, so its accumulator goes back to the MMAs of the next unit's Y head as early
          // as possible
          uint32_t py[32];
          {
            uint32_t v[64];
            mbarrier_wait_fast(accfull_mbar + 1 * 8, (int)(uy & 1u));
            tcgen05_fence_after_thread_sync();
            tcgen05_ld_32x32b_x64(tmy, v);
            tcgen05_wait_ld();
            tcgen05_fence_before_thread_sync();
            if (elect_sync())
              mbarrier_arrive_remote(empty_y);
            pack64(v, py);
          }
          const bool last = last_item(k);
          store_box(px0, 0, row, wg, issuer, m0_cta, colx, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(px0, 1, row, wg, issuer, m0_cta, colx, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(px1, 0, row, wg, issuer, m0_cta, colx + 64, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(px1, 1, row, wg, issuer, m0_cta, colx + 64, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(py, 0, row, wg, issuer, m0_cta, coly, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(py, 1, row, wg, issuer, m0_cta, coly, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          uy++;
        } else {
          const bool last = last_item(k);
          store_box(px0, 0, row, wg, issuer, m0_cta, colx, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(px0, 1, row, wg, issuer, m0_cta, colx, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(px1, 0, row, wg, issuer, m0_cta, colx + 64, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
          store_box(px1, 1, row, wg, issuer, m0_cta, colx + 64, Mr, N, box_stg(last), box_gen(last),
                    &mp.C, !last);
          nbox++;
        }
        ux++;
      } else {
        // half Y alone
        uint32_t py[32];
        {
          uint32_t v[64];
          mbarrier_wait_fast(accfull_mbar + 1 * 8, (int)(uy & 1u));
          tcgen05_fence_after_thread_sync();
          tcgen05_ld_32x32b_x64(tmy, v);
          tcgen05_wait_ld();
          tcgen05_fence_before_thread_sync();
          if (elect_sync())
            mbarrier_arrive_remote(empty_y);
          pack64(v, py);
        }
        const bool last = last_item(k);
        store_box(py, 0, row, wg, issuer, m0_cta, coly, Mr, N, box_stg(last), box_gen(last), &mp.C,
                  !last);
        nbox++;
        store_box(py, 1, row, wg, issuer, m0_cta, coly, Mr, N, box_stg(last), box_gen(last), &mp.C,
                  !last);
        nbox++;
        uy++;
      }
      k++;
    }
    if (issuer)
      bulk_wait_group_all();
  }
  cluster_sync_all();
  if (warp_id == 0)
    tcgen05_dealloc_cols(taddr, kTmemCols);
}

} // namespace minimax::training::ops::gemm::sm100::mxfp8
