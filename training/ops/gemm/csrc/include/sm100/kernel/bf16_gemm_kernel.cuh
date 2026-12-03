#pragma once

// Die-aware BF16 GEMM kernel (tcgen05, 2-CTA clusters): the dgrad and the wgrad of a linear layer
// and the grouped NVFP4 expert dgrad. The host side is src/bf16_gemm.cu and
// src/nvfp4_expert_dgrad.cu.
//
// Operations, in GEMM terms C[M, N] = A[M, K] x B[K, N]. The operands are used as stored
// (row-major); nothing is copied.
//   dgrad (kKind 0)  dX[T, K_in] = dY[T, N_out] @ W[N_out, K_in]: M = T, N = K_in, K = N_out. A =
//                   dY (K-major: K is the contiguous dimension), B = W (N-major), C = dX in BF16;
//                   every element of C is written exactly once, by a TMA store.
//   wgrad (kKind 1)  main_grad[N_out, K_in] += dY[T, N_out]^T @ x[T, K_in]: M = N_out, N = K_in, K
//                   = T. A = dY^T (the stored dY: M-major), B = x (N-major), C = main_grad in fp32,
//                   updated by TMA reduce-adds.
//
// Numerical contract. The BF16 operands are moved unchanged by TMA (elements outside the true
// extents read as zero). Products are accumulated in fp32 in the tensor core (tcgen05.mma kind::f16
// with an fp32 accumulator; no input scaling, no negation). dgrad converts each element once, fp32
// -> BF16 with round-to-nearest-even, and stores it. wgrad adds each fp32 partial sum to main_grad
// with an fp32 reduce-add performed in the L2 cache (cp.reduce.async.bulk.tensor .add with a
// FLOAT32 tensor map); main_grad is never converted. The result differs from a single library GEMM
// call only in the order of the fp32 summation over K, in exactly these ways:
//   (1) an item visits its k-tiles in ascending or descending order of its k list (kdir: a function
//       of the item's die and index that alternates between waves); the four 16-wide K slices
//       inside a k-tile are always ascending;
//   (2) wgrad with per-die k-tile lists (K split by die): an output tile is one item for each die
//       that owns k-tiles; each item accumulates a complete fp32 partial over its k list and
//       reduce-adds it; the adds of different items to one element are not ordered;
//   (3) wgrad tail units may be cut into K pieces, or into 2 N halves x 2 K halves; each piece
//       reduce-adds its own partial;
//   (4) dgrad K-split tail cells: the 2 or 4 K parts of a 128 x 128 cell park their fp32 partials
//       in xbuf, and the last part to arrive sums them in K-part order, ((p0 + p1) + p2) + p3,
//       before the single BF16 rounding.
//   The two accumulator halves of a work unit, their job order and the claim order do not change
//   any element's order over K.
//
// Structure: a warp-specialised, persistent, 2-SM tcgen05 GEMM in the style of the CUTLASS sm100
// kernels. The grid is P clusters of two CTAs (rank 0 / 1; 320 threads each; one CTA per SM). A
// cluster computes 256 M rows per item, 128 per CTA, with 2-CTA MMAs (tcgen05 .cta_group::2). Warps
// of a CTA:
//   warp 0     TMA producer: loads this CTA's A and B k-tiles into the shared-memory rings. It also
//              initialises the barriers at start and deallocates TMEM at exit.
//   warp 1     allocates TMEM. Rank 0: MMA issuer (tcgen05.mma / tcgen05.commit for both CTAs).
//              Rank 1: claimer (takes items from the plan and publishes them to the mailboxes of
//              both CTAs).
//   warps 2-9  epilogue: two warpgroups of four warps. Warpgroup wg drains columns [128 wg, +128)
//              of each accumulator half for the CTA's 128 rows and writes them to C through its own
//              staging buffer.
//
// Shared memory of a CTA (dynamic part, 1024-B aligned): kNumA A slots and kNumB B slots of 16 KB
// each, then two staging buffers.
//   A slot   one A k-tile (128 M rows x 64 K). Loaded once per k-tile and read by the MMAs of both
//            halves.
//   B slot   one B k-tile of one half (64 K x this CTA's 128 N columns). One slot per MMA job.
//   staging  one buffer per epilogue warpgroup: 8 KB for dgrad (64 rows x 64 BF16), 16 KB for
//            wgrad (128 rows x 32 fp32).
//   Ring sizes (RingConfig<kKind> in bf16_gemm_config.hpp): dgrad 6 A + 7 B, wgrad 6 A + 6 B
//   (230,400 B in total).
// TMEM: each CTA allocates 512 columns for its 128 lanes (= its 128 M rows): accumulator half X =
// columns [0, 256), half Y = columns [256, 512).
//
// mbarriers (each CTA has a copy; every wait is local; the parity a waiter expects alternates from
// one use to the next):
//   bfull[kNumB]    rank 0's copy is used. "Slot loaded": 2 arrivals (one arrive.expect_tx per
//                   CTA's producer) plus the bytes of both CTAs' TMA loads; for an X job this
//                   covers the A slot loaded with it. Waiter: the MMA issuer.
//   bempty[kNumB]   "B slot free": 1 arrival in each CTA, from the issuer's multicast
//                   tcgen05.commit after the job's MMAs.
//   aempty[kNumA]   "A slot free": 1 arrival in each CTA, from a multicast commit after the last
//                   MMAs that read the slot. Waiter of bempty / aempty: the CTA's producer; the
//                   expected parity flips at every ring wrap.
//   accfull[2]   "half X / Y complete": 1 arrival in each CTA, from a multicast commit after the
//                half's last MMA job. Waiter: the epilogue warps.
//   accempty[2]  rank 0's copy is used. "Half X / Y is in registers": 16 arrivals (8 epilogue warps
//                x 2 CTAs). Waiter: the MMA issuer. The expected parity of accfull / accempty flips
//                with every unit that uses the half.
//   claim_mbar   rank 1's copy is used. 1 arrival per claim request of rank 1's producer. Waiter:
//                the claimer.
//
// Life of an item. The plan (meta, built by the host) lists the output tiles each die owns. An item
// is a work unit of 256 M x 512 N -- two 256-wide accumulator halves X and Y that share every A
// k-tile -- or a tail piece of a unit (one half, a 128-wide quarter, or a K range of the unit).
//   claim     the claimer takes the next item of a die's list (atomic counters in ws), decodes it
//             and stores it into both CTAs' mailboxes. A claim that finds no work publishes the
//             terminal item, which ends every loop of the cluster.
//   load      each producer issues the TMA loads of its CTA's part of every job, in job order.
//   MMA       the issuer runs the jobs in the same order. A job is the four K16 MMAs of one k-tile
//             into one half; X[j] / Y[j] is the k-tile at position j of the item's k order into
//             half X / Y. For kc k-tiles (details: "Job order" below):
//                 head X[0, d0) Y[0, d0);  body X[j] Y[j] pairwise for j in [d0, kc - d1);
//                 tail X[kc - d1, kc) Y[kc - d1, kc)
//   epilogue  when a half is complete, every epilogue warp copies its TMEM lanes into registers and
//             releases the half to the issuer; then dgrad rounds to BF16 and TMA-stores, wgrad
//             TMA-reduce-adds the fp32 values. Half X is drained while the tail's Y jobs run, half
//             Y while the next unit's head X jobs run.
//
// Die awareness. Each CTA reads the id of its SM once and looks up the SM's die (0 / 1) in the
// host's sm_die table. The claimer claims from its own die's list first, so a tile is normally
// computed by SMs of the die that the plan assigned it to (the die whose memory holds its data); it
// takes items of the other die's list when its own is exhausted, or at the rate a paced plan
// prescribes (tile_scheduler.cuh). With an all-zero table (without die information) every cluster
// claims as die 0 and reaches die 1's list by stealing.
//

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

#include "sm100/collective/bf16_epilogue.cuh"
#include "sm100/common/bf16_gemm_config.hpp"
#include "sm100/common/config.hpp"
#include "sm100/common/ptx.cuh"
#include "sm100/device/tile_scheduler.cuh"

namespace minimax::training::ops::gemm::sm100 {

// =================================================================================================
// Job order of one work unit (the TMA producers and the MMA issuer walk the same order)
//
// A job is the work of one k-tile on one accumulator half: four tcgen05 MMAs of 16 K each. X[j] /
// Y[j] is the job of the k-tile at position j of the item's k order (0 .. kc - 1) into half X /
// half Y. A full unit runs its 2 * kc jobs as
//     head  X[0 .. d0)         then  Y[0 .. d0)
//     body  X[j], Y[j]         for j in [d0, kc - d1), the two MMAs of each 16-wide K slice
//                              back to back
//     tail  X[kc - d1 .. kc)   then  Y[kc - d1 .. kc)
// with d0 = min(kSkewHead, kc) and d1 = min(kSkewTail, kc - d0); kSkewHead and kSkewTail are
// constants of the ring configuration (defined in bf16_gemm_kernel). A half unit (a tail piece, or
// a unit whose Y half lies wholly beyond N) runs X[0 .. kc) only.
//   * Body: the X MMA of a K slice fills the tensor core's A collector and the Y MMA reads A from
//     it (collector::a::fill / ::lastuse), so an A k-tile is read from shared memory once for both
//     halves and its ring slot is released after the pair. Per CTA and k-tile a unit loads three
//     slots (one A, two B) where two separate 256 x 256 tiles would load four.
//   * Unit boundary: the halves are skewed. Half X is complete after the tail's X jobs and is
//     drained by the epilogue while the tail's Y jobs run; half Y is drained while the next unit's
//     head X jobs run. The issuer therefore never waits for the epilogue of a whole unit, although
//     a unit occupies all 512 TMEM columns.
//   * The A k-tile of a head / tail X job stays in its ring slot until the matching Y job, so up to
//     max(kSkewHead, kSkewTail) A slots are held at a boundary; the A ring has at least one slot
//     more.
//   * Because both sides walk the same order, the rings are FIFOs: an A slot is loaded with X[j]
//     and released after the last job that reads it; a B slot is loaded and released per job.
// Each half visits the item's k-tiles in the same order, positions 0 .. kc - 1, so the job order
// does not change the fp32 accumulation order of any element.
// =================================================================================================

// =================================================================================================
// Operands of a launch. A dense launch computes one product from the five tensor maps of
// DenseOperands. A grouped launch (kGroupedOperands: the NVFP4 expert dgrad, nvfp4_expert_dgrad.cu)
// computes the dgrads of up to kGroupMax experts that share N and K: the plan's M tiles are the
// experts' 256-row tiles back to back, m_owner[t] is the expert of M tile t, and an item takes its
// tensor maps, its row count and the row offset of its M tile from that expert. Everything else
// (plan, claims, job order, epilogue) is the same. A die-split grouped launch (kSlotOperands) reads
// the experts' BF16 weights from die-placed slots instead of the experts' B maps: slot s = one
// k-tile (64 rows) x one N half (N / 2 columns) of one expert, BF16 rows of N bytes at byte offset
// s * 64 * N of the weight buffer. The host puts N half h of every expert into slots on die h (as
// far as die h has slots), and die h computes the N units of half h (kMetaDie1NOffset), so it reads
// every B k-tile from its own memory. Bs1 / Bs2 / Bs4 are views {64 columns, 64 rows, N / 128
// blocks of 64 columns, slots} of the buffer (row stride N bytes, block stride 128 B, slot stride
// 64 N bytes, 128-B swizzle) with boxes of 1, 2 and 4 blocks of one slot; a box lands in shared
// memory as the boxes of the experts' 3-D views do. hdr is the plan header of the launch (no lists:
// ID_M = ID_K = 1). tab[h * ncs + e * kt + kp] is the slot of k-tile kp of expert e in N half h.
// =================================================================================================
enum OperandKind { kDenseOperands = 0, kGroupedOperands = 1, kSlotOperands = 2 };
struct DenseOperands {
  CUtensorMap A, B, C;
  CUtensorMap Bq; // 2-D {64, 64} map of B for quarter pieces (used when mode3d & kMode3dB)
  CUtensorMap B4; // 3-D {64, 64, 4} map of B for merged X / Y loads (valid if mode3d & kMode3dB4)
};
// The launch parameters of a dense launch: the tensor maps and, for a plan planned on the host for
// this call, the plan itself (header + lists, kInlineMetaInts entries at most). The kernel reads
// the inline plan when it receives no device plan (meta_arg == nullptr), so a call needs no device
// buffer and no host-to-device copy for its plan.
constexpr int kInlineMetaInts = 1024;
struct DensePlanOperands : DenseOperands {
  int32_t meta[kInlineMetaInts];
};
struct alignas(128) GroupExpert : DenseOperands {
  int rows;   // M extent of the expert
  int m_base; // first M tile of the expert in the launch
};
struct GroupedOperands {
  GroupExpert experts[kGroupMax];
  const int32_t *m_owner; // device int32[M tiles]: expert of each M tile
};
struct SlotOperands : GroupedOperands {
  CUtensorMap Bs1, Bs2, Bs4;
  int32_t hdr[32];
  int32_t kt, ncs; // k-tiles per expert; entries per N half (experts x kt)
  int16_t tab[kSlotTableMax];
};
template <int kOperands> struct OperandsOf {
  using T = DensePlanOperands;
};
template <> struct OperandsOf<kGroupedOperands> {
  using T = GroupedOperands;
};
template <> struct OperandsOf<kSlotOperands> {
  using T = SlotOperands;
};

// Operands of expert e (a dense launch has only its own).
template <int kOperands, class P>
__device__ __forceinline__ const DenseOperands &operand_maps(const P &ops, int e) {
  if constexpr (kOperands == kDenseOperands)
    return ops;
  else
    return ops.experts[e];
}
// Operands of M tile m_cl: the expert that owns it, its M extent and its first M tile (0, M and 0
// when dense).
struct ItemOperands {
  int expert, rows, m_base;
};
template <int kOperands, class P>
__device__ __forceinline__ ItemOperands item_operands(const P &ops, int m_cl, int M) {
  if constexpr (kOperands == kDenseOperands) {
    return ItemOperands{0, M, 0};
  } else {
    // m_owner[t] is the expert of M tile t; without that array (nullptr) the expert is the last one
    // whose first M tile is at most m_cl (the host gives unused experts m_base = INT32_MAX and the
    // experts of a launch ascending, non-empty M ranges).
    int e = 0;
    if (ops.m_owner != nullptr) {
      e = ops.m_owner[m_cl];
    } else {
#pragma unroll
      for (int i = 1; i < kGroupMax; ++i)
        e = (m_cl >= ops.experts[i].m_base) ? i : e;
    }
    return ItemOperands{e, ops.experts[e].rows, ops.experts[e].m_base};
  }
}

// =================================================================================================
// The kernel: one persistent CTA of a 2-CTA cluster. Roles, barriers and memory layout are
// summarised in the file header.
//
// Template parameters: kKind (kDgrad, kWgrad; the ring of the kind is RingConfig<kKind>);
// kKSplitCells (dgrad only: compile the K-split tail-cell path of the epilogue; a separate
// instantiation, so the one used for plans without such cells does not carry that code). kOperands
// selects the operands (Operands below): one product (kDenseOperands) or the dgrads of a group of
// experts (kGroupedOperands), whose weights may come from die-placed slots (kSlotOperands).
// Arguments: ops holds the tensor maps, encoded on the host for every call and passed by value; M,
// N, K are the GEMM extents (a grouped launch: M covers all M tiles of the group); sm_die is the SM
// id -> die table (int32[kSmTableInts]); meta is the plan; ws the workspace (claim counters);
// sms_die1 the number of die-1 SMs; mode3d tells which tensor maps are 3-D views (kMode3dA:
// A_tmap, kMode3dB: B_tmap; kMode3dB4: B4_tmap is valid); xbuf is the scratch buffer of the dgrad
// K-split cells (nullptr when the plan has none). The grid is (2, 1, P): blockIdx.z is the cluster
// index, gridDim.z the number of clusters.
// =================================================================================================
template <int kKind, bool kKSplitCells, int kOperands = kDenseOperands>
__global__ __cluster_dims__(kCtaGroup, 1, 1)
    __launch_bounds__(kThreads, 1) void bf16_gemm_kernel(const __grid_constant__
                                                         typename OperandsOf<kOperands>::T ops,
                                                         int M, int N, int K, const int32_t *sm_die,
                                                         const int32_t *meta_arg, int32_t *ws,
                                                         int sms_die1, int mode3d, int32_t *xbuf) {
  constexpr int kNumA = RingConfig<kKind>::kNumA;
  constexpr int kNumB = RingConfig<kKind>::kNumB;
  constexpr int kLag = RingConfig<kKind>::kLag;
  static_assert(kOperands == kDenseOperands || kKind == 0, "a grouped launch computes dgrads");
  // the plan: the device plan, or for a die-split launch the header passed with the operands
  const int32_t *meta = meta_arg;
  if constexpr (kOperands == kSlotOperands)
    meta = ops.hdr;
  if constexpr (kOperands == kDenseOperands) {
    if (meta_arg == nullptr)
      meta = ops.meta; // the plan passed with the launch parameters
  }
  // The tensor maps of the launch (a grouped launch: those of its first expert, for the prefetch
  // below). The producer and the epilogue take the maps of each item's own operands
  // (item_operands).
  const int M_launch = M;
  const DenseOperands &ops0 = operand_maps<kOperands>(ops, 0);
  const CUtensorMap &A_tmap = ops0.A, &B_tmap = ops0.B, &C_tmap = ops0.C, &Bq_tmap = ops0.Bq,
                    &B4_tmap = ops0.B4;
  static_assert(kKind == 0 || kKind == 1,
                "kKind: 0 = dgrad (BF16 TMA store), 1 = wgrad (fp32 TMA reduce-add)");
  static_assert(kLag >= 1 && kNumA >= kLag + 1 && kNumB >= 2,
                "ring configuration: kNumA >= kLag + 1 (deadlock freedom), kNumB >= 2");
  // Skew of the two halves at a unit boundary = the number of X jobs issued before the matching Y
  // jobs (see "Job order of one work unit" above). kSkew = kLag + 1 is the smallest skew a ring
  // configuration uses.
  constexpr int kSkew = kLag + 1;
  static_assert(kNumA >= kSkew + 1, "the A k-tiles of the head / tail (kSkew) stay in the ring "
                                    "until their Y job: kNumA >= kSkew + 1");
  // The boundary is asymmetric and as deep as the A ring allows.
  //   tail  kSkewTail = kNumA - 1 X jobs (never fewer than kSkew) run before the tail's Y jobs.
  //         Half X is then complete early, and its drain and write-out overlap the tail's Y jobs.
  //         (The wgrad write-out of a half is four reduce-add subtiles of 16 KB per warpgroup, one
  //         after the other.)
  //   head  kSkewHead = kSkew + 1 X jobs (kSkew if the ring has no room for one more) run before
  //         the head's Y jobs. The epilogue warps drain half Y of the previous unit only after part
  //         of X's write-out; the extra X job gives them time to release Y before the head's Y jobs
  //         need it.
  // Both are bounded by the A ring: a head / tail X job keeps its A slot until its Y job, which
  // comes after all X jobs of the head / tail, hence kNumA >= max(kSkewHead, kSkewTail) + 1. Only
  // the job order changes: each half still accumulates its k-tiles in the item's k order.
  constexpr int kSkewTail = (kNumA - 1 > kSkew) ? kNumA - 1 : kSkew;
  constexpr int kSkewHead = (kNumA >= kSkew + 2) ? kSkew + 1 : kSkew;
  static_assert(kNumA >= kSkewTail + 1 && kNumA >= kSkewHead + 1,
                "head / tail X jobs hold their A slots until their Y jobs");
  const int tid = threadIdx.x;
  const int warp_id = tid / kWarpSize;
  const int lane_id = tid % kWarpSize;
  const int cta_rank = cluster_ctarank(); // rank of this CTA in its cluster: 0 or 1

  // ---- dynamic shared memory: [A ring: kNumA slots][B ring: kNumB slots][2 staging buffers]. The
  // base is rounded up to a multiple of 1024 B (the allocation includes kSmemAlignSlack for that),
  // so every 16-KB slot and both staging buffers start on a boundary of the 128-B swizzle pattern,
  // which repeats every 8 rows of 128 B. The TMA, the MMA descriptors (base offset 0) and the
  // epilogue's software swizzle all rely on it. Names ending in _smem, _base or _mbar are 32-bit
  // shared-window addresses for PTX operands; names ending in _gen are generic pointers to the same
  // bytes.
  extern __shared__ __align__(1024) char smem_ptr[];
  const uint32_t smem_raw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  const uint32_t smem = (smem_raw + 1023u) & ~1023u;
  char *smem_gen = smem_ptr + (smem - smem_raw);
  const uint32_t a_base = smem;
  const uint32_t b_base = smem + (uint32_t)(kNumA * kSlotBytes);
  const uint32_t stg_smem = smem + (uint32_t)((kNumA + kNumB) * kSlotBytes);
  char *stg_gen = smem_gen + (kNumA + kNumB) * kSlotBytes;

// ---- mbarriers (8 bytes each, in this order in mbars[]) and the other static shared variables
//   bfull[kNumB]    slot loaded. Only rank 0's copy is used: count 2 (one arrive.expect_tx per
//                   CTA's producer) plus the transaction bytes of both CTAs' TMA loads. The A slot
//                   of an X job completes on its B slot's barrier.
//   bempty[kNumB]   B slot free: count 1; the MMA issuer's multicast commit after the job's MMAs
//                   arrives in both CTAs.
//   aempty[kNumA]   A slot free: count 1; a multicast commit after the last MMAs that read the
//                   slot.
//   accfull[2]      half X / Y complete: count 1; a multicast commit after the half's last MMA job.
//   accempty[2]     half X / Y drained into registers. Only rank 0's copy is used: count 16 = 8
//                   epilogue warps x 2 CTAs.
#pragma nv_diag_suppress static_var_with_dynamic_init
  __shared__ uint64_t mbars[2 * kNumB + kNumA + 4];
  __shared__ int tmem_addr[1]; // TMEM base address, written by tcgen05.alloc
  __shared__ int role_s[2]; // dgrad K-split cells: arrival rank of this CTA's part, per warpgroup
  __shared__ __align__(8) uint64_t
      mailbox_s[kMailboxEntries];    // claimed items of this cluster: one packed word per claim
  __shared__ uint64_t claim_mbar[1]; // claim requests: rank 1's producer arrives, the claimer waits
  __shared__ uint64_t
      clc_mbar[1]; // cluster launch control: completion of the claimer's cancellation request
  __shared__ __align__(16)
      uint64_t clc_resp[2]; // cluster launch control: response of the cancellation request
  const int bfull_mbar = static_cast<int>(__cvta_generic_to_shared(mbars));
  const int bempty_mbar = bfull_mbar + kNumB * 8;
  const int aempty_mbar = bempty_mbar + kNumB * 8;
  const int accfull_mbar = aempty_mbar + kNumA * 8;
  const int accempty_mbar = accfull_mbar + 2 * 8;

  // Start-up before the cluster rendezvous: one elected thread of warp 0 initialises this CTA's
  // barriers and mailbox; warp 1 allocates TMEM.
  if (warp_id == 0 && elect_sync()) {
    for (int i = 0; i < kNumB; i++) {
      mbarrier_init(bfull_mbar + i * 8,
                    kCtaGroup); // count 2: both CTAs' producers arrive on rank 0's barrier
      mbarrier_init(bempty_mbar + i * 8, 1); // count 1: the MMA issuer's multicast commit
    }
    for (int i = 0; i < kNumA; i++)
      mbarrier_init(aempty_mbar + i * 8, 1); // count 1: the MMA issuer's multicast commit
    for (int i = 0; i < 2; i++) {
      mbarrier_init(accfull_mbar + i * 8, 1); // count 1: the MMA issuer's multicast commit
      mbarrier_init(accempty_mbar + i * 8,
                    kNumEpilogueWarps *
                        kCtaGroup); // count 16: 8 epilogue warps x 2 CTAs, on rank 0
    }
    mbarrier_init(static_cast<int>(__cvta_generic_to_shared(claim_mbar)),
                  1); // count 1: one arrival per claim request
    mbarrier_init(static_cast<int>(__cvta_generic_to_shared(clc_mbar)),
                  1);                      // count 1: the claimer's expect_tx
    fence_mbarrier_init_release_cluster(); // make the initialised barriers visible to the whole
                                           // cluster
    // Mailbox entries start with the claim index 0xFFFF in their low 16 bits. No claim of a launch
    // carries that index (the host plan keeps the number of items below it), so no reader matches
    // an entry before the claimer has written it. The claimer's first store comes after the
    // rendezvous.
    for (int i = 0; i < kMailboxEntries; i++)
      mailbox_s[i] = 0xFFFFFFFFull;
    prefetch_tensormap(&A_tmap);
    prefetch_tensormap(&C_tmap);
    if constexpr (kOperands == kSlotOperands) {
      prefetch_tensormap(&ops.Bs1);
      prefetch_tensormap(&ops.Bs2);
      prefetch_tensormap(&ops.Bs4);
    } else {
      prefetch_tensormap(&B_tmap);
      if (mode3d & kMode3dB)
        prefetch_tensormap(&Bq_tmap);
      if (mode3d & kMode3dB4)
        prefetch_tensormap(&B4_tmap);
    }
  } else if (warp_id == 1) {
    // Whole warp, in both CTAs (the same warp index in both, as a .cta_group::2 allocation
    // requires): allocate 512 TMEM columns = the two 256-column fp32 accumulator halves X and Y.
    // The base address is written to tmem_addr. The allocation permit is given up at once, because
    // a CTA allocates exactly once. Warp 0 deallocates the columns after the final rendezvous.
    const int addr = static_cast<int>(__cvta_generic_to_shared(tmem_addr));
    tcgen05_alloc_cols(addr, kTmemCols);
    tcgen05_relinquish_alloc_permit();
  }

  // ---- identity and scheduler state. The SM table and the plan are read here, before the
  // rendezvous, so that the latency of these global loads overlaps the barrier initialisation and
  // the TMEM allocation. Both arrays are written by the host before the launch and never by the
  // kernel.
  const uint32_t sm = smid();
  // Die of this CTA's SM: 1 only if its table entry is 1; an SM id beyond the table counts as die
  // 0. The SM id is read once; only the claim preference depends on it.
  const int cta_die = (sm < (uint32_t)kSmTableInts && sm_die[sm] == 1) ? 1 : 0;
  // The claimer is warp 1 of CTA rank 1 (warp 1 of rank 0 is the MMA issuer; rank 1's warp 1 has no
  // other work). It claims item k + 1 when rank 1's producer asks for it -- kClaimAhead jobs before
  // the loads of item k end -- and writes the item into both CTAs' mailboxes, so no producer waits
  // for the claim's global atomics. asker is the thread that sends the requests.
  const bool asker = (cta_rank == 1) && (warp_id == 0) && (lane_id == 0);
  // Scheduler constants of this launch, the same in every thread of the grid.
  Schedule s = make_schedule(meta, sms_die1, K, kKind == kWgrad && meta[kMetaDeterministic] == 0);
  // Cluster launch control covers every item only if each item has a cluster of its own in the grid
  // (a cluster stands for one claim). It is honoured for a launch whose grid has at least as many
  // clusters as the two lists have items; otherwise the clusters claim until no item is left, as
  // without it, which is correct for any grid. The same in every cluster of the launch.
  if (s.clc && (long long)gridDim.z < (long long)die_items(s.mc0, s.nc, s.ns0, s.split) +
                                          (long long)die_items(s.mc1, s.nc, s.ns1, s.split))
    s.clc = 0;
  const uint32_t mbox = static_cast<uint32_t>(__cvta_generic_to_shared(mailbox_s));
  const int creq = static_cast<int>(__cvta_generic_to_shared(claim_mbar));

  // TMA L2 cache policies of the operand loads, from the plan. A: evict-last if kMetaAEvictLast,
  // else evict-first if kMetaAEvictFirst. B: evict-first if kMetaBEvictFirst, else evict-last if
  // kMetaBEvictLast. Otherwise normal. (An M-grouped raster keeps a group's A k-tiles in L2 and
  // streams B; an N-grouped raster swaps the roles; the host planner decides.)
  const uint64_t a_pol = meta[kMetaAEvictLast]
                             ? kL2EvictLast
                             : (meta[kMetaAEvictFirst] ? kL2EvictFirst : kL2EvictNormal);
  const uint64_t b_pol = meta[kMetaBEvictFirst]
                             ? kL2EvictFirst
                             : (meta[kMetaBEvictLast] ? kL2EvictLast : kL2EvictNormal);
  // dgrad store of dX: evict-first if kMetaCEvictFirst. dX is not read again by this kernel, so its
  // lines should not displace the A / B data that later waves re-read from L2.
  const uint64_t c_pol = meta[kMetaCEvictFirst] ? kL2EvictFirst : kL2EvictNormal;
  const bool wgrad_r_ef = meta[kMetaWgradEvictFirst] != 0;

  // The claimer takes claim 0 before the rendezvous, so its atomics and the item decoding overlap
  // the start-up. The two mailbox stores wait until after the rendezvous: one of them goes into the
  // peer CTA's shared memory, where the mailbox must be initialised first.
  int code0 = 0;
  uint64_t mbox0 = 0;
  if (warp_id == 1 && cta_rank == 1) {
    if (lane_id == 0) {
      code0 = die_claim_code(ws, s, cta_die);
      mbox0 = pack_item(decode_item(code0, s, meta), 0);
    }
    __syncwarp();
  }

  // Cluster rendezvous of all threads of both CTAs. From here on the barriers and mailboxes of both
  // CTAs are initialised (remote arrivals, multicast commits and stores into the peer's mailbox are
  // safe) and TMEM is allocated.
  cluster_sync_all();
  const int taddr = tmem_addr[0]; // TMEM base address of this CTA's allocation

  if (warp_id == 0) {
    // ====================================================================== TMA producer (warp 0,
    // both CTAs) For every item: issue the TMA loads of this CTA's part of each job, in job order,
    // into the next ring slots. A load is issued only after the MMA issuer has released its slots.
    // The whole warp runs the loop convergently: all lanes wait on the barriers, one elected lane
    // issues the TMA loads and the expect_tx, so the ring state stays uniform in the warp. In rank
    // 1, lane 0 also sends the claim requests (asker). Ring state: a_slot / b_slot = the next slot
    // to load; a_phase / b_phase = parity of the current pass through the ring. The wait for parity
    // `phase ^ 1` on a slot's "empty" barrier passes at once during the first pass and later as
    // soon as the commit that released the slot's previous use has arrived.
    int k = 0;
    uint32_t a_slot = 0, a_phase = 0; // A ring (one slot per X job)
    uint32_t b_slot = 0, b_phase = 0; // B ring (one slot per job)
    const bool skip_aempty = (kNumA == kNumB) && (s.half_unit != 0);
    for (;;) {
      const Item it = mailbox_item(mbox, k, lane_id);
      if (!it.valid)
        break; // terminal item: all loops end at the same k
      // operands of the item: the launch's, or those of the expert that owns its M tile
      const ItemOperands io = item_operands<kOperands>(ops, it.m_cl, M_launch);
      const DenseOperands &iops = operand_maps<kOperands>(ops, io.expert);
      const CUtensorMap &A_tmap = iops.A, &B_tmap = iops.B, &C_tmap = iops.C, &Bq_tmap = iops.Bq,
                        &B4_tmap = iops.B4;
      const int kc = item_kc(it, s);
      if (kc <= 0) {
        // An item without k-tiles (a K piece of a k list shorter than the number of pieces). The
        // producers, the MMA issuer and the epilogue warps all skip it in the same way: no ring
        // slot, barrier or accumulator is touched. The claim request is still sent, because the
        // claimer waits for exactly one request per valid item.
        if (asker)
          mbarrier_arrive_local(creq);
        k++;
        continue;
      }
      const int unit_n = s.half_unit ? kTileN : kUnitN;
      const int n0 = it.n_cl * unit_n;   // first N column of the item's unit
      const int nh = item_npiece(it, s); // N piece of a tail item (1-based); 0: whole unit
      const bool has_y = !s.half_unit && (nh == 0) &&
                         (n0 + kTileN < N); // half Y exists unless it lies wholly beyond N
      const int pw = (nh > 0) ? unit_n / item_npieces(s)
                              : kTileN; // width of the X piece: 256, or 128 (quarter tail piece)
      const bool narrow = (pw == kTileN / 2); // a quarter piece: this CTA loads 64 B columns
      // Column assignment. Normally CTA r loads columns [128 r, +128) of each 256-wide half. In a
      // remapped unit (the 4-chunk map of B is valid and the unit lies wholly inside N) CTA r loads
      // X columns [n0 + 256 r, +128) and Y columns [n0 + 256 r + 128, +128). These are adjacent in
      // memory, so the two B k-tiles of a body pair X[j], Y[j] arrive in one TMA box of four
      // 64-column chunks, which fills two adjacent B slots. The MMA does not depend on which global
      // columns a CTA's B slot holds; the epilogue maps the TMEM columns back (colx / coly there).
      // Only the data movement changes.
      const bool remap = !s.half_unit && (mode3d & kMode3dB4) && nh == 0 && (n0 + kUnitN <= N);
      const int xcol = remap ? n0 + cta_rank * kTileN
                             : n0 + (nh > 0 ? (nh - 1) * pw : 0) + cta_rank * (pw / kCtaGroup);
      const int ycol = remap ? n0 + cta_rank * kTileN + kTileN / kCtaGroup
                             : n0 + kTileN + cta_rank * (kTileN / kCtaGroup);
      const int m0_cta =
          (it.m_cl - io.m_base) * kTileM + cta_rank * kBlockM; // first M row of this CTA's 128
      const int njobs = has_y ? 2 * kc : kc;                   // jobs of the item
      // Die-split launch: the N half of the item (a unit never spans the two halves), the first
      // column of that half and the first entry of the item's expert in the half's slot table.
      int ns_c0 = 0;
      const int16_t *ns_tab = nullptr;
      if constexpr (kOperands == kSlotOperands) {
        const int ns_h = (2 * n0 >= N) ? 1 : 0;
        ns_c0 = ns_h * (N >> 1);
        ns_tab = ops.tab + ns_h * ops.ncs + io.expert * ops.kt;
      }
      const int claim_at =
          imax(njobs - kBf16ClaimAhead, 0); // job index at which the next item is requested
      int q = 0;                            // index of the next job within the item
      // ---- job X[j]: this CTA's A k-tile and the X half's B k-tile. Both are expected on the
      // "full" barrier of the B slot, the barrier the MMA issuer waits for before X[j].
      auto load_x = [&](int j) {
        if (asker && q == claim_at)
          mbarrier_arrive_local(creq); // request the next item (exactly once per item)
        __syncwarp();                  // reconverge: elect.sync below needs the whole warp
        const int kp = item_kp(j, kc, it, s, meta);
        mbarrier_wait(bempty_mbar + (int)b_slot * 8,
                      (int)(b_phase ^ 1u)); // B slot released (first pass: free)
        if (!skip_aempty)
          mbarrier_wait(aempty_mbar + (int)a_slot * 8, (int)(a_phase ^ 1u)); // A slot released
        if (elect_sync()) {
          const uint32_t fbar =
              (uint32_t)(bfull_mbar + (int)b_slot * 8) & kPeerBitMask; // rank 0's barrier
          const uint32_t A_smem = a_base + a_slot * (uint32_t)kSlotBytes;
          const uint32_t B_smem = b_base + b_slot * (uint32_t)kSlotBytes;
          if constexpr (kKind == kDgrad) {
            // dgrad A = dY, K-major: one box {64 K, 128 M} of 16 KB at coordinates {k, m}
            tma_2d_2sm(A_smem, &A_tmap, kp * kTileK, m0_cta, fbar, a_pol);
          } else if (mode3d & kMode3dA) {
            // wgrad A = dY^T, M-major, 3-D view: one box {64, 64 K, 2} (the two 64-wide M groups)
            // at {0, k, m / 64}
            tma_3d_2sm(A_smem, &A_tmap, 0, kp * kTileK, m0_cta >> 6, fbar, a_pol);
          } else {
            // wgrad A = dY^T, M-major, 2-D map: two boxes {64 M, 64 K} of 8 KB at {m, k} and {m +
            // 64, k}
            tma_2d_2sm(A_smem, &A_tmap, m0_cta, kp * kTileK, fbar, a_pol);
            tma_2d_2sm(A_smem + (uint32_t)kBoxBytes64x64, &A_tmap, m0_cta + 64, kp * kTileK, fbar,
                       a_pol);
          }
          // B is N-major in both kinds. 3-D view: this CTA's 128 N columns of the half as one box
          // {64, 64 K, 2} at {0, k, n / 64}. 2-D map: two boxes {64 N, 64 K} at {n, k} and {n + 64,
          // k}. A quarter piece loads only its 64 columns: one 2-D box, taken from Bq_tmap when
          // B_tmap is the 3-D view.
          if constexpr (kOperands == kSlotOperands) {
            // the k-tile's slot: this CTA's 128 (a quarter piece: 64) columns as blocks of 64 at
            // {0, 0, block, slot}
            tma_4d_2sm(B_smem, narrow ? &ops.Bs1 : &ops.Bs2, 0, 0, (xcol - ns_c0) >> 6, ns_tab[kp],
                       fbar, b_pol);
          } else if ((mode3d & kMode3dB) && !narrow) {
            tma_3d_2sm(B_smem, &B_tmap, 0, kp * kTileK, xcol >> 6, fbar, b_pol);
          } else {
            const CUtensorMap *bmap = (mode3d & kMode3dB) ? &Bq_tmap : &B_tmap;
            tma_2d_2sm(B_smem, bmap, xcol, kp * kTileK, fbar, b_pol);
            if (!narrow)
              tma_2d_2sm(B_smem + (uint32_t)kBoxBytes64x64, bmap, xcol + 64, kp * kTileK, fbar,
                         b_pol);
          }
          // One arrival per CTA, expecting the bytes of this CTA's own boxes. A box that lies
          // partly or wholly outside the tensor is zero-filled and still completes its full byte
          // count, so the count does not depend on the position. The loads are issued before the
          // expect_tx: the barrier's pending byte count may be negative in between, and the phase
          // cannot complete before both CTAs have arrived.
          mbarrier_arrive_expect_tx_cluster((int)fbar,
                                            narrow ? kSlotBytes + kBoxBytes64x64 : 2 * kSlotBytes);
        }
        __syncwarp(); // reconverge after the single-lane issue
        if (++a_slot == (uint32_t)kNumA) {
          a_slot = 0;
          a_phase ^= 1u;
        }
        if (++b_slot == (uint32_t)kNumB) {
          b_slot = 0;
          b_phase ^= 1u;
        }
        q++;
      };
      // ---- jobs X[j] and Y[j] of a remapped unit in one step, used when their two B slots are
      // adjacent (no ring wrap between them): the A k-tile plus one 4-chunk box of 32 KB that fills
      // B slots b and b + 1. All bytes are expected on slot b's barrier; slot b + 1's barrier
      // receives only the two CTAs' arrivals (0 bytes). The MMA issuer waits for slot b before slot
      // b + 1 (mma_pair), so the Y data has landed when the second wait passes.
      auto load_xy = [&](int j) {
        if (asker && (q == claim_at || q + 1 == claim_at))
          mbarrier_arrive_local(creq); // covers jobs q and q + 1
        __syncwarp();
        const int kp = item_kp(j, kc, it, s, meta);
        mbarrier_wait(bempty_mbar + (int)b_slot * 8, (int)(b_phase ^ 1u));
        mbarrier_wait(bempty_mbar + (int)(b_slot + 1) * 8, (int)(b_phase ^ 1u));
        mbarrier_wait(aempty_mbar + (int)a_slot * 8, (int)(a_phase ^ 1u));
        if (elect_sync()) {
          const uint32_t fbar = (uint32_t)(bfull_mbar + (int)b_slot * 8) & kPeerBitMask;
          const uint32_t fbar_y = (uint32_t)(bfull_mbar + (int)(b_slot + 1) * 8) & kPeerBitMask;
          const uint32_t A_smem = a_base + a_slot * (uint32_t)kSlotBytes;
          const uint32_t B_smem = b_base + b_slot * (uint32_t)kSlotBytes;
          if constexpr (kKind == kDgrad) {
            tma_2d_2sm(A_smem, &A_tmap, kp * kTileK, m0_cta, fbar, a_pol);
          } else if (mode3d & kMode3dA) {
            tma_3d_2sm(A_smem, &A_tmap, 0, kp * kTileK, m0_cta >> 6, fbar, a_pol);
          } else {
            tma_2d_2sm(A_smem, &A_tmap, m0_cta, kp * kTileK, fbar, a_pol);
            tma_2d_2sm(A_smem + (uint32_t)kBoxBytes64x64, &A_tmap, m0_cta + 64, kp * kTileK, fbar,
                       a_pol);
          }
          if constexpr (kOperands == kSlotOperands)
            tma_4d_2sm(B_smem, &ops.Bs4, 0, 0, (xcol - ns_c0) >> 6, ns_tab[kp], fbar, b_pol);
          else
            tma_3d_2sm(B_smem, &B4_tmap, 0, kp * kTileK, xcol >> 6, fbar,
                       b_pol); // chunks 0-1: X slot, 2-3: Y slot
          mbarrier_arrive_expect_tx_cluster((int)fbar, 3 * kSlotBytes); // A slot + both B slots
          mbarrier_arrive_expect_tx_cluster((int)fbar_y,
                                            0); // arrival only; the bytes complete on slot b
        }
        __syncwarp();
        if (++a_slot == (uint32_t)kNumA) {
          a_slot = 0;
          a_phase ^= 1u;
        }
        b_slot += 2; // b_slot + 1 < kNumB was checked: at most kNumB here
        if (b_slot == (uint32_t)kNumB) {
          b_slot = 0;
          b_phase ^= 1u;
        }
        q += 2;
      };
      // ---- job Y[j]: the Y half's B k-tile only. Its A k-tile was loaded by X[j] and is still in
      // the A ring.
      auto load_y = [&](int j) {
        if (asker && q == claim_at)
          mbarrier_arrive_local(creq);
        __syncwarp();
        const int kp_y = item_kp(j, kc, it, s, meta);
        mbarrier_wait(bempty_mbar + (int)b_slot * 8, (int)(b_phase ^ 1u));
        if (elect_sync()) {
          const uint32_t fbar = (uint32_t)(bfull_mbar + (int)b_slot * 8) & kPeerBitMask;
          const uint32_t B_smem = b_base + b_slot * (uint32_t)kSlotBytes;
          if constexpr (kOperands == kSlotOperands) {
            tma_4d_2sm(B_smem, &ops.Bs2, 0, 0, (ycol - ns_c0) >> 6, ns_tab[kp_y], fbar, b_pol);
          } else if (mode3d & kMode3dB) {
            tma_3d_2sm(B_smem, &B_tmap, 0, kp_y * kTileK, ycol >> 6, fbar, b_pol);
          } else {
            tma_2d_2sm(B_smem, &B_tmap, ycol, kp_y * kTileK, fbar, b_pol);
            tma_2d_2sm(B_smem + (uint32_t)kBoxBytes64x64, &B_tmap, ycol + 64, kp_y * kTileK, fbar,
                       b_pol);
          }
          mbarrier_arrive_expect_tx_cluster((int)fbar, kSlotBytes);
        }
        __syncwarp();
        if (++b_slot == (uint32_t)kNumB) {
          b_slot = 0;
          b_phase ^= 1u;
        }
        q++;
      };
      if (!has_y) {
        for (int j = 0; j < kc; j++)
          load_x(j);
      } else {
        // Job order of a full unit (the MMA issuer walks the same order): head X[0, d0) Y[0, d0);
        // body X[j] Y[j] for j in [d0, kc - d1), as one merged load when the two B slots are
        // adjacent; tail X[kc - d1, kc) Y[kc - d1, kc).
        const int d0 = imin(kSkewHead, kc), d1 = imin(kSkewTail, kc - d0);
        for (int j = 0; j < d0; j++)
          load_x(j);
        for (int j = 0; j < d0; j++)
          load_y(j);
        for (int j = d0; j < kc - d1; j++) {
          if (remap && b_slot + 1 < (uint32_t)kNumB)
            load_xy(j); // B slots b and b + 1 adjacent: one merged load
          else {
            load_x(j);
            load_y(j);
          }
        }
        for (int j = kc - d1; j < kc; j++)
          load_x(j);
        for (int j = kc - d1; j < kc; j++)
          load_y(j);
      }
      k++;
    }
    // Drain: wait until the last use of every B and A slot has been released, i.e. every
    // tcgen05.commit that arrives on bempty / aempty has landed, before this CTA can end; a late
    // arrival must not reach the shared memory of the next CTA on this SM. From the current ring
    // position the wait for parity phase ^ 1 is the release of a slot's last use (previous pass for
    // the slots not used again in this pass).
    for (int i = 0; i < kNumB; i++) {
      mbarrier_wait(bempty_mbar + (int)b_slot * 8, (int)(b_phase ^ 1u));
      if (++b_slot == (uint32_t)kNumB) {
        b_slot = 0;
        b_phase ^= 1u;
      }
    }
    if (!skip_aempty) {
      for (int i = 0; i < kNumA; i++) {
        mbarrier_wait(aempty_mbar + (int)a_slot * 8, (int)(a_phase ^ 1u));
        if (++a_slot == (uint32_t)kNumA) {
          a_slot = 0;
          a_phase ^= 1u;
        }
      }
    }
    __syncwarp();
  } else if (warp_id == 1) {
    // ========================================================================= MMA issuer (warp 1
    // of rank 0) For every item: run its jobs in the producer's order. Per job: wait until the
    // job's data has landed (bfull), issue the four K16 MMAs (2-CTA MMAs: they read the shared
    // memory and write the TMEM of both CTAs), then commit the releases: the B slot, the A slot
    // after its last reader, and accfull after a half's last job. Before a unit's first job into a
    // half, wait until the epilogue has drained that half of the previous unit (accempty). The
    // whole warp runs the loop convergently; one elected lane issues the MMAs and the commits. The
    // shared-memory descriptors are built once for ring slot 0 and advanced by adding to the
    // encoded start address (units of 16 B): + 1024 per ring slot; per K16 slice + 2 for dgrad's
    // K-major A (32 B) and + 128 for an MN-major operand (2048 B).
    if (cta_rank == 0) {
      int k = 0;
      uint32_t ax = 0; // A slot of the next X job
      uint32_t ar = 0; // A slot of the oldest k-tile not yet released (the next Y job reads it)
      uint32_t b_slot = 0, b_phase = 0; // B slot of the next job, parity of the current pass
      uint32_t ux = 0,
               uy = 0; // units that used half X / half Y so far (phase of the accempty barriers)
      constexpr uint32_t kInstrDesc = make_idesc<kKind>();
      constexpr uint32_t kInstrDescQuarter =
          make_idesc<kKind, kTileN / 2>();                        // N = 128: a quarter tail piece
      constexpr uint64_t kSlotStep = (uint64_t)(kSlotBytes >> 4); // 1024
      constexpr uint64_t kAKStep =
          (kKind == 0) ? (uint64_t)((kMmaK * 2) >> 4) : (uint64_t)((kMmaK * 128) >> 4);
      constexpr uint64_t kBKStep = (uint64_t)((kMmaK * 128) >> 4); // 128
      const uint64_t adesc0 = (kKind == 0) ? make_desc_k((int)a_base) : make_desc_mn((int)a_base);
      const uint64_t bdesc0 = make_desc_mn((int)b_base);
      const bool skip_aempty = (kNumA == kNumB) && (s.half_unit != 0);
      for (;;) {
        const Item it = mailbox_item(mbox, k, lane_id);
        if (!it.valid)
          break;
        const int kc = item_kc(it, s);
        if (kc <= 0) {
          k++;
          continue;
        } // same skip as the producer
        const int unit_n = s.half_unit ? kTileN : kUnitN;
        const int n0 = it.n_cl * unit_n;
        const int nh = item_npiece(it, s);
        const bool has_y = !s.half_unit && (nh == 0) && (n0 + kTileN < N);
        const int pw = (nh > 0) ? unit_n / item_npieces(s) : kTileN;
        const uint32_t idx =
            (pw == kTileN / 2) ? kInstrDescQuarter : kInstrDesc; // X job's MMA_N (Y jobs: 256)
        // One job: the four K16 MMAs of the k-tile in A slot `as` and in the current B slot, into
        // half h (TMEM columns [256 h, +256)). first: the job starts the half; rel_a: the job is
        // the last reader of the A slot; last: the job completes the half. The wait on bfull also
        // covers the A k-tile of an X job (same barrier). The A k-tile of a Y job landed with its X
        // job, which precedes it in job order. The fence orders the MMAs after the barrier wait.
        auto mma_job = [&](int h, bool first, uint32_t as, bool rel_a, bool last) {
          mbarrier_wait(bfull_mbar + (int)b_slot * 8,
                        (int)b_phase); // the job's TMA loads have landed
          tcgen05_fence_after_thread_sync();
          if (elect_sync()) {
            const uint64_t ad = adesc0 + (uint64_t)as * kSlotStep;
            const uint64_t bd = bdesc0 + (uint64_t)b_slot * kSlotStep;
            const int tmem = taddr + h * kAccCols;
// enable_input_d = 0 only for the first MMA of a half: it overwrites the accumulator, all later
// ones add to it
#pragma unroll
            for (int k2 = 0; k2 < kTileK / kMmaK; k2++)
              tcgen05_mma_f16<kCtaGroup>(
                  tmem, ad + (uint64_t)k2 * kAKStep, bd + (uint64_t)k2 * kBKStep,
                  (has_y && h) ? kInstrDesc : idx, (first && k2 == 0) ? 0 : 1);
            // Commits: each makes its barrier arrive, in both CTAs, once the MMAs issued above have
            // completed. Only then may the producers overwrite the B slot (and the A slot, after
            // its last reader) and the epilogue read a finished half.
            tcgen05_commit_multicast(bempty_mbar + (int)b_slot * 8);
            if (rel_a && !skip_aempty)
              tcgen05_commit_multicast(aempty_mbar + (int)as * 8);
            if (last)
              tcgen05_commit_multicast(accfull_mbar + h * 8);
          }
          __syncwarp(); // reconverge after the single-lane issue
          if (++b_slot == (uint32_t)kNumB) {
            b_slot = 0;
            b_phase ^= 1u;
          }
        };
        // Body pair X[j], Y[j]: for each K16 slice the X MMA and the Y MMA are issued back to back
        // on the same A slice. The X MMA fills the A collector from shared memory; the Y MMA reads
        // A from the collector (its last use). Both B slots are waited for first; X's barrier also
        // covers the A k-tile and, after a merged load, Y's bytes. A body pair is never the first
        // or the last job of a half, so both MMAs accumulate and no accfull is committed. The A
        // slot is released with the pair.
        auto mma_pair = [&]() {
          mbarrier_wait(bfull_mbar + (int)b_slot * 8, (int)b_phase); // A and B of X[j]
          const uint32_t xs = b_slot;
          if (++b_slot == (uint32_t)kNumB) {
            b_slot = 0;
            b_phase ^= 1u;
          }
          mbarrier_wait(bfull_mbar + (int)b_slot * 8, (int)b_phase); // B of Y[j]
          const uint32_t ys = b_slot;
          if (++b_slot == (uint32_t)kNumB) {
            b_slot = 0;
            b_phase ^= 1u;
          }
          tcgen05_fence_after_thread_sync();
          if (elect_sync()) {
            const uint64_t ad = adesc0 + (uint64_t)ax * kSlotStep;
            const uint64_t bdx = bdesc0 + (uint64_t)xs * kSlotStep,
                           bdy = bdesc0 + (uint64_t)ys * kSlotStep;
#pragma unroll
            for (int k2 = 0; k2 < kTileK / kMmaK; k2++) {
              tcgen05_mma_f16_collect<true>(taddr, ad + (uint64_t)k2 * kAKStep,
                                            bdx + (uint64_t)k2 * kBKStep, kInstrDesc, 1);
              tcgen05_mma_f16_collect<false>(taddr + kAccCols, ad + (uint64_t)k2 * kAKStep,
                                             bdy + (uint64_t)k2 * kBKStep, kInstrDesc, 1);
            }
            tcgen05_commit_multicast(bempty_mbar + (int)xs * 8);
            tcgen05_commit_multicast(bempty_mbar + (int)ys * 8);
            tcgen05_commit_multicast(aempty_mbar + (int)ax * 8);
          }
          __syncwarp();
          if (++ax == (uint32_t)kNumA)
            ax = 0;
          ar = ax; // no A slot is held across body pairs
        };
        // Wait until the epilogue warps have copied the target TMEM half of the previous item into
        // registers (passes at once on first use). With s.half_unit, consecutive 256 x 256 items
        // ping-pong between half X (h = 0) and half Y (h = 1), so the next item's MMAs run without
        // waiting for the previous item's TMEM drain.
        if (!has_y) {
          const int h = (s.half_unit && ux > uy) ? 1 : 0;
          const uint32_t u_h = h ? uy : ux;
          mbarrier_wait(accempty_mbar + h * 8, (int)((u_h & 1u) ^ 1u));
          tcgen05_fence_after_thread_sync();
          for (int j = 0; j < kc; j++) {
            mma_job(h, j == 0, ax, true, j == kc - 1); // X[j]; its A slot is released with the job
            if (++ar == (uint32_t)kNumA)
              ar = 0;
            if (++ax == (uint32_t)kNumA)
              ax = 0;
          }
          if (h)
            uy++;
          else
            ux++;
        } else {
          mbarrier_wait(accempty_mbar + 0 * 8, (int)((ux & 1u) ^ 1u));
          tcgen05_fence_after_thread_sync();
          // The producer's job order. Head: X[0, d0), while half Y of the previous unit is drained,
          // then Y[0, d0). Body: pairs. Tail: X[kc - d1, kc), whose last job commits accfull X,
          // then Y[kc - d1, kc), while X is drained.
          const int d0 = imin(kSkewHead, kc), d1 = imin(kSkewTail, kc - d0);
          for (int j = 0; j < d0; j++) {
            mma_job(0, j == 0, ax, false, j == kc - 1); // X[j]; its A slot is held for Y[j]
            if (++ax == (uint32_t)kNumA)
              ax = 0;
          }
          mbarrier_wait(accempty_mbar + 1 * 8,
                        (int)((uy & 1u) ^ 1u)); // half Y of the previous unit has been drained
          tcgen05_fence_after_thread_sync();    // order the MMAs after the wait
          for (int j = 0; j < d0; j++) {
            mma_job(1, j == 0, ar, true, j == kc - 1); // Y[j]; releases the A slot
            if (++ar == (uint32_t)kNumA)
              ar = 0;
          }
          for (int j = d0; j < kc - d1; j++)
            mma_pair(); // body: never a half's first or last k-tile
          for (int j = kc - d1; j < kc; j++) {
            mma_job(0, false, ax, false, j == kc - 1); // X[j]; the last one commits accfull X
            if (++ax == (uint32_t)kNumA)
              ax = 0;
          }
          for (int j = kc - d1; j < kc; j++) {
            mma_job(1, false, ar, true, j == kc - 1); // Y[j]; the last one commits accfull Y
            if (++ar == (uint32_t)kNumA)
              ar = 0;
          }
          ux++;
          uy++;
        }
        k++;
      }
    } else {
      // ======================================================================== claimer (warp 1 of
      // rank 1) Publishes claim 0 (taken before the rendezvous); then, for k = 1, 2, ..., waits for
      // the producer's request and claims and publishes item k. A claim that finds no work
      // publishes the terminal item, which ends this loop and every other loop of the cluster. The
      // warp runs convergently; lane 0 claims and publishes.
      int k = 0;
      uint32_t clc_phase = 0;
      const int clc_mbar_a = static_cast<int>(__cvta_generic_to_shared(clc_mbar));
      const int clc_resp_a = static_cast<int>(__cvta_generic_to_shared(clc_resp));
      for (;;) {
        int code = 0;
        if (lane_id == 0) {
          if (k == 0) {
            code = code0;
            die_publish(mbox0, 0, mbox, 0u);
          } // claim 0 was taken before the rendezvous
          else {
            bool go = true;
            if (s.clc) {
              // Cluster launch control: claim only after cancelling a cluster that has not started
              // (see kMetaClusterLaunchControl in tile_scheduler.cuh); a refused cancellation ends
              // this cluster, its SMs go back to the scheduler
              fence_proxy_async_shared_cta(); // the previous response was read by this thread
              mbarrier_arrive_expect_tx_local(clc_mbar_a, 16);
              clc_try_cancel(clc_resp_a, clc_mbar_a);
              mbarrier_wait(clc_mbar_a, (int)clc_phase);
              clc_phase ^= 1u;
              go = clc_is_canceled(clc_resp_a) != 0;
              if (go)
                atomicAdd(ws + kWsDone, 1); // the cancelled cluster's end-of-launch count
            }
            if (go)
              code = die_claim(ws, s, meta, k, cta_die, mbox, 0u);
            else {
              code = -1;
              die_publish(pack_item(decode_item(-1, s, meta), k), k, mbox, 0u);
            }
          }
        }
        code = __shfl_sync(0xffffffffu, code, 0);
        if (code < 0)
          break; // the terminal item is published: no more claims
        // Wait for the request of claim k + 1. Requests complete the phases of the request barrier
        // in order: request k + 1, sent while the producer loads item k, completes phase k. The
        // producer sends it only after it has read item k from the mailbox, that is after claim k
        // was published above, so the barrier is never more than one phase ahead of this wait (an
        // mbarrier wait is valid for the current or the immediately preceding phase only).
        mbarrier_wait(creq, k & 1);
        __syncwarp();
        k++;
      }
      // After the last claim: count this cluster as done. The last cluster to get here resets the
      // workspace counters for the next launch (end_of_launch_reset in tile_scheduler.cuh);
      // gridDim.z is the number of clusters.
      if (lane_id == 0)
        end_of_launch_reset(ws, (int)gridDim.z);
      __syncwarp();
    }
  } else {
    // ======================================================================= epilogue (warps 2-9,
    // both CTAs) For every item: wait for each accumulator half it uses, copy this thread's part of
    // it into registers, release the half, and write it to C (the epilogue functions above).
    // Geometry: an epilogue warp reads the 32 TMEM lanes [32 (warp_id % 4), +32); these are also
    // its M rows within the CTA's 128. Warpgroup wg = (warp_id - 2) / 4 (warps 2-5 and warps 6-9)
    // covers all 128 rows and drains columns [128 wg, +128) of each half ([64 wg, +64) of a quarter
    // piece). Each warpgroup has its own staging buffer and one issuer thread for its TMA stores.
    int k = 0;
    uint32_t ux = 0, uy = 0;
    const int q4 = warp_id % 4;
    const int wg = (warp_id - 2) / 4;
    const int row = q4 * kWarpSize + lane_id; // this thread's TMEM lane = its M row in the CTA
    const uint32_t lane_off = (uint32_t)(q4 * kWarpSize)
                              << 16; // TMEM lane field (bits 16 up), same in both CTAs
    const bool issuer =
        (warp_id == 2 + 4 * wg) && (lane_id == 0); // issuer of the warpgroup's TMA stores and waits
    const uint32_t my_stg = stg_smem + (uint32_t)(wg * staging_bytes<kKind>());
    char *my_stg_gen = stg_gen + wg * staging_bytes<kKind>();
    const int wgrad_nb = (N + 127) / 128;
    const bool wgrad_kcell =
        kKSplitCells && (kKind == kWgrad) && !s.id_k && s.kc0 > 0 && s.kc1 > 0 && xbuf != nullptr;
    for (;;) {
      const Item it = mailbox_item(mbox, k, lane_id);
      if (!it.valid)
        break;
      const ItemOperands io = item_operands<kOperands>(ops, it.m_cl, M_launch);
      const int M = io.rows;
      const CUtensorMap &C_tmap = operand_maps<kOperands>(ops, io.expert).C;
      const int kc_it = item_kc(it, s);
      if (kc_it <= 0) {
        k++;
        continue;
      } // same skip as the producer
      const int unit_n = s.half_unit ? kTileN : kUnitN;
      const int n0 = it.n_cl * unit_n;
      const int nh = item_npiece(it, s);
      const bool has_y = !s.half_unit && (nh == 0) && (n0 + kTileN < N);
      const int pw = (nh > 0) ? unit_n / item_npieces(s)
                              : kTileN; // width of the X piece (256, or 128 for a quarter)
      const int xcol = n0 + (nh > 0 ? (nh - 1) * pw : 0);
      // dgrad K-split tail piece: ucell = index of its unit among the plan's split tail units (die
      // 1's units follow die 0's). The piece's cells in xbuf are selected below by N half,
      // warpgroup and CTA rank.
      const bool kcell = kKSplitCells && (kKind == 0) && s.dkn && it.hc > 0 && xbuf != nullptr;
      const int ucell = kcell ? ((it.kset ? imin(s.ns0, s.mc0 * s.nc) : 0) + it.su) : 0;
      const int m0_cta = (it.m_cl - io.m_base) * kTileM + cta_rank * kBlockM;
      if constexpr (kKind == kDgrad) {
        if (has_y) {
          // A full dgrad unit: both halves in one interleaved epilogue (epilogue_dgrad_unit). Wait
          // for half X here; the function waits for half Y itself.
          mbarrier_wait(accfull_mbar + 0 * 8, (int)(ux & 1u));
          tcgen05_fence_after_thread_sync();
          const bool remap = (mode3d & kMode3dB4) && nh == 0 && (n0 + kUnitN <= N);
          const int colx = remap ? n0 + wg * kTileN : xcol + wg * 128;
          const int coly = remap ? n0 + (kTileN / kCtaGroup) + wg * kTileN : n0 + kTileN + wg * 128;
          const uint32_t tmx = (uint32_t)taddr + lane_off + (uint32_t)(wg * 128);
          const uint32_t tmy = (uint32_t)taddr + lane_off + (uint32_t)(kAccCols + wg * 128);
          epilogue_dgrad_unit(tmx, tmy, row, wg, issuer, m0_cta, colx, coly, M, N, my_stg,
                              my_stg_gen, (int)((uint32_t)(accempty_mbar + 0 * 8) & kPeerBitMask),
                              (int)((uint32_t)(accempty_mbar + 1 * 8) & kPeerBitMask),
                              accfull_mbar + 1 * 8, (int)(uy & 1u), &C_tmap, c_pol);
          ux++;
          uy++;
          k++;
          continue;
        }
      }
      if constexpr (kKind == kWgrad) {
        if (has_y) {
          // A full wgrad unit: both halves in one interleaved epilogue (epilogue_wgrad_unit). Wait
          // for half X here; the function waits for half Y itself.
          mbarrier_wait(accfull_mbar + 0 * 8, (int)(ux & 1u));
          tcgen05_fence_after_thread_sync();
          // write-out pacing and its early end at the cluster's last unit, as in the half-unit path
          // below
          int spread_ns = kWgradSpreadNs;
          {
            const uint64_t nx = mailbox_load(mbox + (uint32_t)((k + 1) % kMailboxEntries) * 8u);
            if (mailbox_tag_is(nx, k + 1) && !unpack_item(nx).valid)
              spread_ns = 0;
          }
          const bool remap = (mode3d & kMode3dB4) && nh == 0 && (n0 + kUnitN <= N);
          const int colx = remap ? n0 + wg * kTileN : xcol + wg * 128;
          const int coly = remap ? n0 + (kTileN / kCtaGroup) + wg * kTileN : n0 + kTileN + wg * 128;
          const uint32_t tmx = (uint32_t)taddr + lane_off + (uint32_t)(wg * 128);
          const uint32_t tmy = (uint32_t)taddr + lane_off + (uint32_t)(kAccCols + wg * 128);
          if constexpr (kKSplitCells) {
            if (wgrad_kcell) {
              const bool vx = m0_cta < M && colx < N;
              const bool vy = m0_cta < M && coly < N;
              const size_t cx =
                  vx ? ((size_t)(m0_cta >> 7) * (size_t)wgrad_nb + (size_t)(colx >> 7)) : 0;
              const size_t cy =
                  vy ? ((size_t)(m0_cta >> 7) * (size_t)wgrad_nb + (size_t)(coly >> 7)) : 0;
              float *xcells = reinterpret_cast<float *>(xbuf + kScratchFlagInts);
              epilogue_wgrad_unit_ksplit(
                  tmx, tmy, row, wg, issuer, m0_cta, colx, coly, M, N, my_stg, my_stg_gen,
                  (int)((uint32_t)(accempty_mbar + 0 * 8) & kPeerBitMask),
                  (int)((uint32_t)(accempty_mbar + 1 * 8) & kPeerBitMask), accfull_mbar + 1 * 8,
                  (int)(uy & 1u), &C_tmap, spread_ns, vx ? (xbuf + 2 * cx) : nullptr,
                  vx ? (xcells + cx * kScratchCellFloats) : nullptr, vy ? (xbuf + 2 * cy) : nullptr,
                  vy ? (xcells + cy * kScratchCellFloats) : nullptr, role_s, it.kset);
              ux++;
              uy++;
              k++;
              continue;
            }
          }
          // L2 policy of the reduce-adds, as in the half-unit path below
          uint64_t r_pol = wgrad_r_ef ? kL2EvictFirst : kL2EvictNormal;
          if (!s.id_k && s.xk != 0) {
            const bool shorter =
                it.kset ? (s.kc1 + s.xk < s.kc0 - s.xk) : (s.kc0 - s.xk < s.kc1 + s.xk);
            r_pol = shorter ? kL2EvictLast : kL2EvictFirst;
          }
          epilogue_wgrad_unit(tmx, tmy, row, wg, issuer, m0_cta, colx, coly, M, N, my_stg,
                              my_stg_gen, (int)((uint32_t)(accempty_mbar + 0 * 8) & kPeerBitMask),
                              (int)((uint32_t)(accempty_mbar + 1 * 8) & kPeerBitMask),
                              accfull_mbar + 1 * 8, (int)(uy & 1u), &C_tmap, spread_ns, r_pol);
          ux++;
          uy++;
          k++;
          continue;
        }
      }
      // Half units: a 256 x 256 double-buffered wgrad unit (s.half_unit = 1, alternating between
      // TMEM halves X and Y), a tail piece, or a unit whose half Y lies wholly beyond N. Wait for
      // the target half's last MMA job (all lanes: each loads TMEM), then fence so that the TMEM
      // loads are ordered after the wait.
      const int h = (s.half_unit && ux > uy) ? 1 : 0;
      const uint32_t u_h = h ? uy : ux;
      mbarrier_wait(accfull_mbar + h * 8, (int)(u_h & 1u));
      tcgen05_fence_after_thread_sync();
      const int wcols = (pw < kTileN) ? 64 : 128; // this warpgroup's columns of the piece
      const int col0 = xcol + wg * wcols;
      const uint32_t tm = (uint32_t)taddr + lane_off + (uint32_t)(h * kAccCols + wg * wcols);
      const int empty_bar =
          (int)((uint32_t)(accempty_mbar + h * 8) & kPeerBitMask); // rank 0's barrier
      if constexpr (kKind == kDgrad) {
        int32_t *xflag = nullptr;
        float *xcell = nullptr;
        if (kcell) {
          const int cell = ((ucell * 2 + (nh - 1)) * 2 + wg) * kCtaGroup + cta_rank;
          xflag = xbuf + 2 * cell;
          xcell = reinterpret_cast<float *>(xbuf + kScratchFlagInts) +
                  (size_t)cell * (size_t)item_kparts(s) * kScratchCellFloats;
        }
        if (wcols == 128)
          epilogue_dgrad_half<128, kKSplitCells>(
              tm, row, wg, issuer, m0_cta, col0, M, N, my_stg, my_stg_gen, empty_bar, &C_tmap,
              c_pol, xflag, xcell, role_s, kcell ? item_kpart(it) : 0, item_kparts(s));
        else
          epilogue_dgrad_half<64, false>(tm, row, wg, issuer, m0_cta, col0, M, N, my_stg,
                                         my_stg_gen, empty_bar, &C_tmap, c_pol, nullptr, nullptr,
                                         role_s, 0, 2);
      } else {
        // Write-out pacing (wgrad only). TMEM is released before write-out, so the eight 16-KB
        // reduce-add subtiles of a 256 x 256 tile are paced across the next tile's compute window
        // via %globaltimer deadlines instead of bursting at the tile boundary. Tail pieces and an
        // item followed by a tail or terminal item drain without pauses so the kernel tail does not
        // stretch.
        int spread_ns = s.half_unit ? 0 : kWgradSpreadNs;
        int gt_step_ns = s.half_unit ? imin(kc_it * kWgradStepNsPerKTile, kWgradMaxStepNs) : 0;
        if (s.half_unit && it.hc > 0) {
          spread_ns = 0;
          gt_step_ns = 0;
        } else {
          const uint64_t nx = mailbox_load(mbox + (uint32_t)((k + 1) % kMailboxEntries) * 8u);
          if (mailbox_tag_is(nx, k + 1)) {
            const Item nx_it = unpack_item(nx);
            if (!nx_it.valid || (s.half_unit && nx_it.hc > 0)) {
              spread_ns = 0;
              gt_step_ns = 0;
            }
          }
        }
        if constexpr (kKSplitCells) {
          if (wgrad_kcell && wcols == 128) {
            if (m0_cta < M && col0 < N) {
              const size_t c0 = (size_t)(m0_cta >> 7) * (size_t)wgrad_nb + (size_t)(col0 >> 7);
              float *xcells = reinterpret_cast<float *>(xbuf + kScratchFlagInts);
              epilogue_wgrad_half<128, true>(tm, row, wg, issuer, m0_cta, col0, M, N, my_stg,
                                             my_stg_gen, empty_bar, &C_tmap, spread_ns,
                                             kL2EvictFirst, xbuf + 2 * c0,
                                             xcells + c0 * kScratchCellFloats, role_s, it.kset);
            } else {
              epilogue_wgrad_half<128, false>(tm, row, wg, issuer, m0_cta, col0, M, N, my_stg,
                                              my_stg_gen, empty_bar, &C_tmap, spread_ns,
                                              kL2EvictFirst);
            }
            if (h)
              uy++;
            else
              ux++;
            k++;
            continue;
          }
        }
        // L2 policy of this partial's reduce-add. For K-piece tail items, early pieces keep
        // main_grad lines in L2 (evict-last) for the final piece. With two-die rate matching
        // (xk != 0), the shorter list marks lines evict-last and the longer list evict-first.
        // Otherwise one-shot reduce-adds use evict-first when operand panels are L2-resident
        // (kMetaWgradEvictFirst) so main_grad traffic does not evict reused A / B panels.
        uint64_t r_pol = wgrad_r_ef ? kL2EvictFirst : kL2EvictNormal;
        if (s.kpc && it.hc > 0) {
          r_pol = (it.hc < s.split) ? kL2EvictLast : (wgrad_r_ef ? kL2EvictFirst : kL2EvictNormal);
        } else if (!s.id_k && s.xk != 0) {
          const bool shorter =
              it.kset ? (s.kc1 + s.xk < s.kc0 - s.xk) : (s.kc0 - s.xk < s.kc1 + s.xk);
          r_pol = shorter ? kL2EvictLast : kL2EvictFirst;
        }
        if (wcols == 128)
          epilogue_wgrad_half<128>(tm, row, wg, issuer, m0_cta, col0, M, N, my_stg, my_stg_gen,
                                   empty_bar, &C_tmap, spread_ns, r_pol, nullptr, nullptr, nullptr,
                                   0, gt_step_ns);
        else
          epilogue_wgrad_half<64>(tm, row, wg, issuer, m0_cta, col0, M, N, my_stg, my_stg_gen,
                                  empty_bar, &C_tmap, spread_ns, r_pol, nullptr, nullptr, nullptr,
                                  0, gt_step_ns);
      }
      if (h)
        uy++;
      else
        ux++;
      k++;
    }
    // Before the kernel ends, the issuer of each warpgroup waits until all of its TMA stores /
    // reduce-adds have completed their writes to global memory, so the next kernel on the stream
    // sees the finished dX / main_grad.
    if (issuer)
      bulk_wait_group_all();
  }

  // Final cluster rendezvous: no thread returns before it. Both CTAs must stay alive while
  // .cta_group::2 operations and barrier arrivals that involve the peer CTA can still be in flight.
  cluster_sync_all();
  if (warp_id == 0) // whole warp, both CTAs: deallocate the 512 TMEM columns
    tcgen05_dealloc_cols(taddr, kTmemCols);
}

} // namespace minimax::training::ops::gemm::sm100
