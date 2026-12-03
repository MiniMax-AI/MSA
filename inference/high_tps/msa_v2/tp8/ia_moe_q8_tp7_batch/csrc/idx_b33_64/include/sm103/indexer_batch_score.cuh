#pragma once
// SCORE of the rank-0 multi-request index kernel: the block keys of every scored request.
// Unit (request b, keys k0 .. k1 - 1 of one page), w = request_score_width keys (128 for a request
// with a streaming token, else the call's width 128 / 64 / 32), in the LPT order of the shape
// (score_unit_decode).
// Pipeline: the CTA's producer warp 0 is the SCORE loader once its PROJ feed is issued and the
// consumers have consumed the CTA's PROJ unit (the pipe lives in the ring region and the low op
// scratch of the dynamic shared memory, which only PROJ uses before). The loader (lane 0 issues)
// claims the CTA's units (its static units, then chunks of the claim word) and per unit, in claim
// order: waits for the release of the slot's previous unit (the pipe runs kPipeDepth units ahead),
// assigns one of the kPipeABufs = 5 Q image buffers (the next one in rotation on a request change,
// once every unit that used it is released), stores the slot's words (unit, first key, buffer,
// request, the buffer's load generation) and issues the unit's key rows and scales as bulk copies
// on the slot's full barrier (behind stamp_k[b] when the unit holds the block this step completes)
// and, on a request change, the request's Q image behind its Q ticket's acquire (ticket_q[b] = nq:
// every Q item of the request stored, qkfin_q_item) and fence.proxy.async.global as a bulk copy on
// the buffer's own barrier (qfull[buf], one phase per load). A sentinel slot per consumer group
// ends the CTA's SCORE. Consumers: two groups of four warps (group g = warps 4 g .. 4 g + 3, named
// barrier 3 + g) take the pipe items g, g + 2, ... on their own: the slot's full barrier; on a
// (buffer, generation) change every group thread waits qfull[buf] and the group stages the Q scales
// into tensor memory; the key rows (lane = key row, the A operand) and the key scales into tensor
// memory; the group barrier; the group's lead thread (lead_gtid: lane 0 of warp 2 + g) issues the
// key-major MMA (tcgen05 kind::mxf4nvf4 block16, A = the key tile, M = 128 key rows, B = the Q
// image, N = 128 rows 16 t + h, K = 128) and commits it to the group's MMA barrier; the slot's
// release (empty barrier) once the MMA retired; the key-major readout (readout_km: lane L of warp
// quarter q holds key 32 q + L; the 16-head maxima by tcgen05.ld.red, the centroid maxima by a
// shuffle reduce-scatter, times the softmax scale; the u32 descending key at keys_t[block] (forced
// blocks of an unforced selection: the top key), the token's coarse / fine histogram counts (128 <
// C <= 8192 only), the group maxima of 16 blocks by red.max (requests with a streaming token)).
// Blocks at or beyond the token's current block (b >= (past + t) / 16) score -inf; key rows of a
// unit beyond the request's completed blocks hold stale bytes whose D rows are never used.
// Readiness: a group's consecutive units of one request form a run; its count is added to the
// request's SCORE ticket by one atom.add.release.gpu behind the group barrier of the next unit's
// MMA issue (or of the group's sentinel); the arrival that completes U_b calls done(b), which hands
// the request's TOPK units on, then sets stamp_s[b] = epoch and resets the ticket, then resets the
// request's Q ticket and sets stamp_q[b] = epoch (every loader that acquired the Q ticket issued a
// unit of the request, counted in U_b, so every read of the Q ticket and every Q item's increment
// precede that arrival's acquire). Who adds (policy::score_ticket_helper, per call): in a call with
// a long SCORE phase the group's lead thread posts the run (request, count) to the group's mailbox
// in shared memory (CTA-scope release of the posted count) and the CTA's ticket helper (lane 0 of
// producer warp 1) adds it after its CTA-scope acquire of the count, so that the release's wait for
// the run's key stores stalls the helper instead of the group's unit chain; otherwise the group's
// lead thread adds the run itself and evaluates the returned count at its next unit
// (score_resolve).
// Calls with and without the ticket helper run one consumer unit (pipe_unit_g): a group stages its
// unit's operands into tensor memory only after its previous MMA completed (the previous unit's
// readout waits for it), as the whole-range root stages, multiplies, waits and reads out in
// sequence.
// Tensor memory: the caller's 512-column allocation (group g: D at column 128 g; Q-scale bank g at
// 256 + 64 g, key buffer g at 384 + 64 g: key tile + 0, key scales + 16; each staged region in a
// 32-column block of its own, see "Tensor memory of SCORE" below).
#include <cuda_bf16.h>

#include "indexer_batch_qkfin.cuh"
#include "indexer_batch_shape.cuh"
#include "indexer_ia_layer_numerics_cidx.cuh"
#include "indexer_ia_m3_quant.cuh"
#include "indexer_ia_m3_sync.cuh"
#include "indexer_tc_common.cuh"

namespace m3idxb {
namespace score {

constexpr unsigned kFull = 0xffffffffu;
constexpr int kTileKeys = 128;
constexpr int kRowsPerBlock = kIdxCentroids;
constexpr uint32_t kOpLbo = kTileKeys * 16;
constexpr uint32_t kOpSbo = 128;
constexpr uint32_t kOpCodeBytes = kTileKeys * 64;
constexpr uint32_t kQImgScaleOff = kOpCodeBytes;
static_assert(kQImgScaleOff + kTileKeys * 8 == kQImageBytes &&
                  kIdxHeads * kTokensPerRequest == kTileKeys,
              "the Q image: one 128-row NVFP4 operand, row 16 t + h");
static_assert(kRowsPerBlock == 4 && kTileKeys == kRowsPerBlock * kPageBlocks,
              "a 128-key tile is one page of 32 blocks x 4 centroids");
constexpr uint32_t kIdxSmScaleBits = 0x3E0293EEu; // 1/sqrt(128) in base 2

// The SCORE pipe: the ring region of the dynamic shared memory (dyn + kOpScratchBytes; free once
// the CTA's PROJ unit is consumed). TOPK runs only after both consumer groups have left SCORE (the
// consumer barrier in index_tail): at CTA width in the op scratch; at group width group 0 in the
// op scratch and group 1 in the ring region from its start, below the pipe's barriers and words
// (static_assert in indexer_batch_body.cuh), whose slots and Q images are dead by then.
constexpr int kPipeRingSlots = 9; // unit slots in the ring region
constexpr int kPipeOpSlots = 7;   // unit slots in the op scratch (free while the CTA is in SCORE:
                                  // TOPK units run only after the CTA's sentinel; below PROJ's
                                  // barriers, which start at the end of its B stages, 67,584 B)
constexpr int kPipeDepth = kPipeRingSlots + kPipeOpSlots; // unit slots
// the consumer groups take the items of their parity (group g: items g, g + 2, ...): with an even
// depth every use of a slot belongs to one group, so the full-barrier parity (item / kPipeDepth) &
// 1 a group waits for (and tests in its mbar_test prefetch of the next item's words) is always the
// phase of its own next use of the slot, never one of the other group's uses still in flight
static_assert(kPipeDepth % 2 == 0, "each pipe slot serves one consumer group (item parity)");
constexpr int kPipeABufs = 5;                        // Q image buffers
constexpr uint32_t kUnitSlotBytes = kTileKeys * 72u; // key codes [128][64 B], scales [128][8 B]
constexpr uint32_t kSlotScaleOff = kOpCodeBytes;     // the scales inside a slot
// Q images [kPipeABufs][9216 B] from the region's start (the key tiles live in tensor memory, not
// in this region), then the unit slots
constexpr uint32_t kPipeA = 0;
constexpr uint32_t kPipeSlots = kPipeA + kPipeABufs * kQImageBytes; // unit slots [kPipeDepth]
constexpr uint32_t kPipeFull =
    kPipeSlots + kPipeRingSlots * kUnitSlotBytes;            // mbarriers [kPipeDepth]
constexpr uint32_t kPipeEmpty = kPipeFull + kPipeDepth * 8u; // mbarriers [kPipeDepth]
constexpr uint32_t kPipeMeta = kPipeEmpty + kPipeDepth * 8u; // slot words [kPipeDepth][4]:
// unit, first key, buffer | new << 8 | request << 16
constexpr uint32_t kPipeFlag = kPipeMeta + kPipeDepth * 16u; // 1 once the consumers take SCORE
// mbarriers [kPipeABufs]: the Q image copies into each buffer (one phase per load: the load's
// generation g, every consumer group that uses the load waits parity g & 1)
constexpr uint32_t kPipeQFull = kPipeFlag + 16u;
// 128 B reserved ahead of the mailbox: no phase reads or writes them (the key-major readout
// combines a 16-block group's two warps by red.max on the token's group-maximum word)
constexpr uint32_t kPipeGmx = kPipeQFull + 8u * uint32_t((kPipeABufs + 1) & ~1);
// the run-ticket mailbox of the two consumer groups (score_post -> the ticket helper's
// score_service, lane 0 of producer warp 1): the posted counts [2] (written by each group's lead
// thread), the serviced counts [2] (written by the ticket helper), then per group kMboxEntries run
// entries of two words (request | last << 31, units), entry k of the call's posts at
// k mod kMboxEntries
constexpr int kMboxEntries = 16;
constexpr uint32_t kMboxPost = kPipeGmx + 16u * 8u;
constexpr uint32_t kMboxServ = kMboxPost + 8u;
constexpr uint32_t kMboxEnt = kMboxServ + 8u;
constexpr uint32_t kMboxLast = 0x80000000u;
static_assert(kMboxPost % 16u == 0u && kMboxEnt % 8u == 0u && uint32_t(kMaxB) < kMboxLast,
              "mailbox words: 16-B aligned counts, 8-B entries, requests below the last flag");
constexpr uint32_t kPipeEnd = kMboxEnt + 2u * uint32_t(kMboxEntries) * 8u;
constexpr int kScoreChunkMax = 64; // units per claim while many remain (decoded 32 at a time)
// the loader's per-unit request word: bit 30 marks a unit that holds the block this step completes
constexpr int kUnitCompletes = 1 << 30;
static_assert(kMaxB <= (1 << 16), "request indices below the loader's flag bit");
constexpr int kStaticFewPerWorker =
    4; // calls with at most this many units per worker: static split
constexpr int kEarlyClaimPerWorker =
    16; // calls with at least this many: the first claim before SCORE
// near the table's end (fewer than kTailRemPerWorker units per worker left at the loader's last
// claim) a claim waits until the CTA's pipe holds at most kTailDepth issued units, so that the last
// units go to the CTAs that are ready for them (the pipe still covers the bulk copies' latency)
constexpr int kTailRemPerWorker = 4;
constexpr int kTailDepth = 6;
static_assert(kTailDepth >= 1 && kTailDepth <= kPipeDepth, "tail lookahead within the pipe");
static_assert(kPipeOpSlots * kUnitSlotBytes <= 67584u, "op-scratch slots below PROJ's barriers");
// The unit slot `slot` (pipe_s: the ring region; the op scratch precedes it).
__device__ __forceinline__ uint32_t pipe_slot_addr(uint32_t pipe_s, uint32_t slot) {
  return slot < uint32_t(kPipeRingSlots)
             ? pipe_s + kPipeSlots + slot * kUnitSlotBytes
             : pipe_s - m3ia::kOpScratchBytes + (slot - uint32_t(kPipeRingSlots)) * kUnitSlotBytes;
}
static_assert(kPipeA % 1024 == 0 && kPipeSlots % 1024 == 0 && kQImageBytes % 1024 == 0 &&
                  kUnitSlotBytes % 1024 == 0 && kPipeFull % 8 == 0 &&
                  kPipeEnd <= m3ia::kRingBytes && m3ia::kOpScratchBytes % 1024 == 0,
              "SCORE pipe in the ring region");

// ---- tcgen05 helpers (as in the single-request stack's
// ia_moe_q8_tp7/csrc/include/sm103/indexer_ia_idx_ops.cuh) ----
__device__ __forceinline__ uint64_t smem_desc_kmajor(uint32_t addr) {
  return uint64_t((addr & 0x3FFFFu) >> 4) | (uint64_t(kOpLbo >> 4) << 16) |
         (uint64_t(kOpSbo >> 4) << 32) | (uint64_t(1) << 46);
}
constexpr uint32_t kDescKStep = (2u * kOpLbo) >> 4;
constexpr uint32_t kTmemDStride = kTileKeys;
constexpr uint32_t kTmemSfStepCols = kTileKeys / 32;
constexpr uint32_t kTmemCols = 512;
// The key tile (MMA A operand, M = 128 key rows x K = 128 NVFP4) in tensor memory: lane = key row,
// 16 columns = the row's 64 code bytes in order (two E2M1 per byte, as in the pool), K step ks at
// column + 8 ks.
constexpr uint32_t kTmemACols = kTileKeys / 8;
// Tensor memory of SCORE (the CTA's 512 columns, after PROJ): group g's D buffer at 128 g; every
// region the consumers stage with tcgen05.st lies in a 32-column block of its own:
//   Q-scale bank g at 256 + 64 g: 8 columns (two K steps of four);
//   key buffer g at 384 + 64 g: the key tile (16 columns) at + 0 and the tile's key scales
//   (8 columns) at + kTmemACols = + 16.
constexpr uint32_t kSfBankCols = 2 * kTmemSfStepCols;
constexpr uint32_t kTmemBlockCols = 32;
constexpr uint32_t kSfaBlock0 = 2 * kTmemDStride;
constexpr uint32_t kKeyBlock0 = kSfaBlock0 + 4 * kTmemBlockCols;
__host__ __device__ constexpr uint32_t ah_sfa(int g) {
  return kSfaBlock0 + 2u * uint32_t(g) * kTmemBlockCols;
}
__host__ __device__ constexpr uint32_t ah_a(int g) {
  return kKeyBlock0 + 2u * uint32_t(g) * kTmemBlockCols;
}
__host__ __device__ constexpr uint32_t ah_sfb(int g) { return ah_a(g) + kTmemACols; }
static_assert(2 * kTmemDStride <= kSfaBlock0 && kSfBankCols <= kTmemBlockCols &&
                  ah_sfa(1) + kTmemBlockCols <= kKeyBlock0 &&
                  kTmemACols + kSfBankCols <= kTmemBlockCols &&
                  ah_a(1) + kTmemBlockCols <= kTmemCols && kKeyBlock0 % kTmemBlockCols == 0 &&
                  kSfaBlock0 % kTmemBlockCols == 0,
              "SCORE tensor memory: D buffers, then one 32-column block per staged region");
constexpr int kGroupThreads = kConsumerThreads / 2;
// The lead thread of group g, which issues the group's MMAs, releases its slots, adds and
// evaluates its run tickets: lane 0 of the group's warp 2 + g (CTA
// warps 2 and 7, SM sub-partitions 2 and 3, warp w running on sub-partition w % 4), so that the
// leads' serial work is not on sub-partition 0 with the SCORE loader (warp 8) and each other.
__host__ __device__ constexpr int lead_gtid(int g) { return 32 * (2 + g); }
static_assert(lead_gtid(0) % 32 == 0 && lead_gtid(1) % 32 == 0 && lead_gtid(1) < kGroupThreads,
              "the lead thread is lane 0 of a warp of its group");
__device__ __forceinline__ void group_sync(int g) {
  asm volatile("bar.sync %0, %1;" ::"r"(3 + g), "n"(kGroupThreads) : "memory");
}
__host__ __device__ constexpr uint32_t idesc_nvf4(int n) {
  return (1u << 7) | (1u << 10) | (uint32_t(n >> 3) << 17) | (1u << 27);
}
// The unit's two K = 64 MMAs and their commit, issued by one elected lane of a converged warp
// (every lane of the calling warp passes the same, warp-uniform operands): one asm statement, so
// the issue needs no per-instruction loop over divergent lanes.
__device__ __forceinline__ void umma_nvf4_ts_pair_commit(uint32_t d_tmem, uint32_t a_tmem,
                                                         uint64_t bdesc, uint32_t idesc,
                                                         uint32_t sfa, uint32_t sfb,
                                                         uint32_t bar_s) {
  asm volatile("{\n\t.reg .pred e, p0, p1;\n\t"
               "setp.ne.b32 p0, %11, 0;\n\t"
               "setp.eq.b32 p1, %11, 0;\n\t"
               "elect.sync _|e, 0xffffffff;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], [%1], %2, %3, [%4], [%5], p0;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::mxf4nvf4.block_scale.block16 "
               "[%0], [%6], %7, %3, [%8], [%9], p1;\n\t"
               "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%10];\n\t"
               "}" ::"r"(d_tmem),
               "r"(a_tmem), "l"(bdesc), "r"(idesc), "r"(sfb), "r"(sfa),
               "r"(a_tmem + kTmemACols / 2), "l"(bdesc + kDescKStep), "r"(sfb + kTmemSfStepCols),
               "r"(sfa + kTmemSfStepCols), "r"(bar_s), "r"(0u)
               : "memory");
}
using m3idxtc::attn::tc_fence_after;
using m3idxtc::attn::tc_fence_before;
__host__ __device__ __forceinline__ uint32_t f32_desc_key(float v) {
  uint32_t b;
#ifdef __CUDA_ARCH__
  b = __float_as_uint(v);
#else
  __builtin_memcpy(&b, &v, 4);
#endif
  if (b == 0x80000000u)
    b = 0u;
  return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
constexpr uint32_t kTopKey = 0xff800000u; // the key of a forced block of an unforced selection

// The forced windows of a row of `count` blocks (the single-request stack's force_plan).
struct ForcePlan {
  int nb, ne;
  int select_forced;
};
__host__ __device__ __forceinline__ ForcePlan force_plan(int count, int fb, int fe) {
  ForcePlan p;
  p.nb = imin(fb > 0 ? fb : 0, count);
  p.ne = count - (fe > 0 ? fe : 0);
  if (p.ne < 0)
    p.ne = 0;
  if (p.ne < p.nb)
    p.ne = p.nb;
  const int forced = count - (p.ne - p.nb);
  p.select_forced = forced > kTopK;
  return p;
}

struct ScoreArgs {
  const uint8_t *q_images;       // [kMaxB][kQImageBytes]
  const uint8_t *pool_ki;        // the layer's index-key codes [32 S][4][64]
  const uint8_t *pool_ki_scales; //   and scales [32 S][4][8]
  const int32_t *block_tables;   // [max_requests][table_pitch]
  int table_pitch;
  uint32_t *keys;      // the key region; request b at key_prefix[b], token t + t stride
  uint32_t *group_max; // [kNCap][sum_stride]
  int64_t sum_stride;
  uint32_t *coarse;  // [kNCap][256]
  uint32_t *fine;    // [kNCap][2048]
  uint32_t *stamp_q; // [kMaxB] protocol stamps of the Q images (set at SCORE completion)
  const uint32_t *stamp_k;
  uint32_t *ticket_q; // [kMaxB] the requests' Q tickets (readiness: count q_items)
  uint32_t *ticket_s; // [kMaxB] units of the call, reset by the last
  uint32_t *stamp_s;  // [kMaxB]
  uint32_t *claim;    // SCORE claim word of the call
  uint32_t epoch;
  int force_begin, force_end;
};

// Per-CTA state of the SCORE consumers (every consumer thread holds a copy; the pending ticket and
// the mailbox count are the group's lead thread's).
struct ScoreCta {
  uint32_t tmem;   // the CTA's tensor memory base
  uint32_t pipe_s; // the pipe (ring region base, shared address)
  uint32_t bar_s;  // static mbarriers: [0] pipe ready, [1] / [2] the MMA barriers of groups 0 / 1
  uint32_t rounds; // the group's MMA rounds issued
  uint32_t citem;  // the group's next pipe item
  int cur_a;       // Q image buffer whose scales are in the group's tensor memory (-1: none)
  int pend_b; // the group's lead thread: request of the ticket add not yet evaluated (-1: none)
  uint32_t pend_old, pend_n;
  int bat_b, bat_n; // every group thread alike: the run of finished, not yet ticketed units
  int row_b;        // request of the cached token row (-1: none)
  uint32_t cur_gen; // load generation of buffer cur_a whose scales are in tensor memory
  int def_b,
      def_n; // every group thread alike: a finished run whose ticket the next MMA issue carries
  uint4 nmw; // the group's next item's slot words, read behind its full barrier (nhave)
  uint32_t nhave;  // 1: nmw holds the words of item citem (prefetched during the previous MMA)
  uint32_t posted; // the group's lead thread: runs posted to the group's mailbox in this call
  uint32_t helper; // 1: the call's runs go through the mailboxes (policy::score_ticket_helper)
};

// Non-blocking test of an mbarrier phase (acquire, CTA scope, as the waits): true once the phase of
// the given parity has completed.
__device__ __forceinline__ bool mbar_test(uint32_t bar, uint32_t parity) {
  uint32_t ok;
  asm volatile("{\n\t.reg .pred P1;\n\tmbarrier.test_wait.parity.shared::cta.b64 P1, [%1], "
               "%2;\n\tselp.u32 %0, 1, 0, P1;\n\t}"
               : "=r"(ok)
               : "r"(bar), "r"(parity)
               : "memory");
  return ok != 0u;
}

// Branch-free per-lane operations of the consumer groups (predicated inside one instruction, so the
// warp stays converged for the .sync.aligned tcgen05 instructions that follow): an mbarrier
// arrival and a red.max issued only where pred is set.
__device__ __forceinline__ void mbar_arrive_if(uint32_t bar, bool pred) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %1, 0;\n\t"
               "@p mbarrier.arrive.shared::cta.b64 _, [%0];\n\t}" ::"r"(bar),
               "r"(uint32_t(pred))
               : "memory");
}
__device__ __forceinline__ void red_add_if(uint32_t *addr, uint32_t v, bool pred) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %2, 0;\n\t"
               "@p red.relaxed.gpu.global.add.u32 [%0], %1;\n\t}" ::"l"(addr),
               "r"(v), "r"(uint32_t(pred))
               : "memory");
}
__device__ __forceinline__ void red_max_if(uint32_t *addr, uint32_t v, bool pred) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.u32 p, %2, 0;\n\t"
               "@p red.relaxed.gpu.global.max.u32 [%0], %1;\n\t}" ::"l"(addr),
               "r"(v), "r"(uint32_t(pred))
               : "memory");
}

// One thread, at the CTA's entry: the pipe-ready and MMA barriers (static shared memory).
__device__ __forceinline__ void score_init_barriers(uint32_t bar_s) {
  m3idx::mbar_init(bar_s, 1);
  m3idx::mbar_init(bar_s + 8, 1);
  m3idx::mbar_init(bar_s + 16, 1);
  m3idx::mbar_fence_init();
}
// One consumer thread, once the CTA's PROJ unit is consumed (the ring region is free): the pipe's
// barriers, then the loader may start.
__device__ __forceinline__ void score_pipe_open(uint32_t pipe_s, uint32_t bar_s) {
#pragma unroll 1
  for (int i = 0; i < kPipeDepth; ++i) {
    m3idx::mbar_init(pipe_s + kPipeFull + 8u * uint32_t(i), 1);
    m3idx::mbar_init(pipe_s + kPipeEmpty + 8u * uint32_t(i), 1);
  }
#pragma unroll 1
  for (int i = 0; i < kPipeABufs; ++i)
    m3idx::mbar_init(pipe_s + kPipeQFull + 8u * uint32_t(i), 1);
  m3idx::sts_u32(pipe_s + kPipeFlag, 0u);
  // the mailbox counts (posted, serviced) of both groups: the pipe-ready arrival publishes them to
  // the loader, the consumer barriers before the SCORE loop to the groups' lead threads
  m3idx::sts_128(pipe_s + kMboxPost, make_uint4(0u, 0u, 0u, 0u));
  m3idx::mbar_fence_init();
  m3idx::mbar_arrive(bar_s);
}
__device__ __forceinline__ uint32_t lds_volatile_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.volatile.shared.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}

// The token row of lane's token in a unit of request b.
struct ScoreRow {
  uint32_t *keys_t, *sum_t, *coarse_t, *fine_t;
  int nb, ne, select_forced;
  int bs_t;    // the token's current block: blocks >= bs_t score -inf
  int c_t;     // visible blocks
  int nblocks; // the request's blocks (keys stored below)
  bool count;  // histogram row counted
};
__device__ __forceinline__ ScoreRow score_row(const ScoreArgs &a, const BatchShape &s, int b,
                                              int t) {
  const int past = s.past[b], tok = kTokensPerRequest * b + t;
  ScoreRow r;
  r.c_t = token_blocks(past, t);
  r.bs_t = (past + t) / kBlockTokens;
  r.nblocks = m3batch::blocks_of(past);
  const ForcePlan fp = force_plan(r.c_t, a.force_begin, a.force_end);
  r.nb = fp.nb;
  r.ne = fp.ne;
  r.select_forced = fp.select_forced;
  r.count = score_writes_hist(past, t);
  r.keys_t = a.keys + s.key_prefix[b] + int64_t(t) * m3batch::score_stride(past);
  r.sum_t = request_any_long(past) ? a.group_max + int64_t(tok) * a.sum_stride : nullptr;
  r.coarse_t = a.coarse + size_t(tok) * kCoarseBins;
  r.fine_t = a.fine + size_t(tok) * kFineCompactBins;
  return r;
}

__device__ __forceinline__ float scaled(float mb, bool visible) {
  const float score = __fmul_rn(mb, __uint_as_float(kIdxSmScaleBits));
  return visible ? __half2float(__float2half_rn(fminf(fmaxf(score, -65504.f), 65504.f))) : -INFINITY;
}

// The group's lead thread (the thread that added the ticket; calls without the ticket helper): the
// deferred evaluation of the last unit's request ticket; the U_b-th arrival calls done(b), then
// stamps stamp_s[b] and resets the ticket, then resets the request's Q ticket and sets stamp_q[b].
template <class Done>
__device__ __forceinline__ void score_resolve(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                              Done &&done) {
  if (c.pend_b < 0)
    return;
  const int b = c.pend_b;
  c.pend_b = -1;
  const uint32_t units = uint32_t(request_score_units(s.past[b], s.score_width));
  if (c.pend_old + c.pend_n == units) {
    m3idx::fence_acquire_gpu();
    // the request's TOPK units first (their claimers acquire the keys through the ready queue's
    // entries: the enqueue's fence.acq_rel follows this acquire), then the stamp (a protocol record
    // no phase of the kernel reads) and the ticket's reset (read only by the request's earlier run
    // adds): the enqueue does not wait behind the stamp's release
    done(b);
    m3idx::st_release_gpu(a.stamp_s + b, a.epoch);
    m3idx::st_relaxed_gpu(a.ticket_s + b, 0u);
    // the request's Q ticket: every loader that polled it issued a unit of b (counted in U_b), so
    // every poll and every Q item's increment precedes this acquire: reset, and the protocol stamp
    m3idx::st_relaxed_gpu(a.ticket_q + b, 0u);
    m3idx::st_relaxed_gpu(a.stamp_q + b, a.epoch);
  }
}

// ---- the run-ticket mailbox (shared memory, CTA scope; calls with the ticket helper) ----
__device__ __forceinline__ uint32_t lds_acquire_u32(uint32_t a) {
  uint32_t v;
  asm volatile("ld.acquire.cta.shared::cta.u32 %0, [%1];" : "=r"(v) : "r"(a) : "memory");
  return v;
}
__device__ __forceinline__ void sts_release_u32(uint32_t a, uint32_t v) {
  asm volatile("st.release.cta.shared::cta.u32 [%0], %1;" ::"r"(a), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t mbox_entry(uint32_t pipe_s, int g, uint32_t k) {
  return pipe_s + kMboxEnt +
         8u * (uint32_t(g) * uint32_t(kMboxEntries) + k % uint32_t(kMboxEntries));
}
// The group's lead thread: the run (request b, n units; n = 0 only in a last post) into group g's
// mailbox, behind the group barrier that follows every store of the run; last: the group's final
// post (at its sentinel). The entry store precedes the release of the posted count (the ticket
// helper's acquire of the count orders the run's stores before its ticket add). Polls only while
// the mailbox holds kMboxEntries unserviced posts (the helper services the mailboxes in a loop of
// its own until both groups' last posts, score_ticket_helper).
__device__ __forceinline__ void score_post(uint32_t pipe_s, int g, uint32_t &posted, int b, int n,
                                           bool last) {
  const uint32_t serv = pipe_s + kMboxServ + 4u * uint32_t(g);
#pragma unroll 1
  while (posted - lds_acquire_u32(serv) >= uint32_t(kMboxEntries))
    __nanosleep(32);
  const uint32_t e = mbox_entry(pipe_s, g, posted);
  asm volatile("st.shared.v2.u32 [%0], {%1, %2};" ::"r"(e),
               "r"(uint32_t(b) | (last ? kMboxLast : 0u)), "r"(uint32_t(n))
               : "memory");
  ++posted;
  sts_release_u32(pipe_s + kMboxPost + 4u * uint32_t(g), posted);
}
// The ticket helper (lane 0 of producer warp 1, score_ticket_helper): every run posted to the two
// mailboxes and not yet serviced, in post order per group. Per run: the CTA-scope acquire of the
// posted count (the group's run stores happen before it), the serviced count released once the
// entry is read (the lead may reuse the entry), the run's add to the request's SCORE ticket
// (atom.add.release.gpu); the arrival that completes U_b does the acquire fence, calls done(b),
// then stamps stamp_s[b] = epoch and resets the ticket, then resets the request's Q ticket and sets
// stamp_q[b] = epoch (as score_resolve). lasts counts the groups' last posts seen.
template <class Done>
__device__ __forceinline__ void score_service(const ScoreArgs &a, const BatchShape &s,
                                              uint32_t pipe_s, uint32_t (&served)[2], int &lasts,
                                              Done &&done) {
#pragma unroll
  for (int g = 0; g < 2; ++g) {
    if (lds_volatile_u32(pipe_s + kMboxPost + 4u * uint32_t(g)) == served[g])
      continue;
    const uint32_t posted = lds_acquire_u32(pipe_s + kMboxPost + 4u * uint32_t(g));
#pragma unroll 1
    while (served[g] != posted) {
      uint32_t w0, w1;
      asm volatile("ld.shared.v2.u32 {%0, %1}, [%2];"
                   : "=r"(w0), "=r"(w1)
                   : "r"(mbox_entry(pipe_s, g, served[g]))
                   : "memory");
      ++served[g];
      sts_release_u32(pipe_s + kMboxServ + 4u * uint32_t(g), served[g]);
      if ((w0 & kMboxLast) != 0u)
        ++lasts;
      const int b = int(w0 & ~kMboxLast);
      if (w1 != 0u) {
        const uint32_t old = m3idx::atom_add_release_gpu(a.ticket_s + b, w1);
        const uint32_t units = uint32_t(request_score_units(s.past[b], s.score_width));
        if (old + w1 == units) {
          m3idx::fence_acquire_gpu();
          // the TOPK units first, then the stamp and the ticket's reset (as score_resolve)
          done(b);
          m3idx::st_release_gpu(a.stamp_s + b, a.epoch);
          m3idx::st_relaxed_gpu(a.ticket_s + b, 0u);
          // the request's Q ticket and protocol stamp (as score_resolve)
          m3idx::st_relaxed_gpu(a.ticket_q + b, 0u);
          m3idx::st_relaxed_gpu(a.stamp_q + b, a.epoch);
        }
      }
    }
  }
}

// ---- key-major readout (keys = MMA M rows, D[key][16 t + h]) ----
// One token half of the readout: the four tokens' 16-head maxima (four tcgen05.ld.red loads of 16
// columns, D columns 16 t .. 16 t + 15 of the half) and the tcgen05.wait::ld that retires them, in
// ONE asm statement: the 64 column registers and the four maxima are the statement's own registers
// until the wait, so no register an in-flight load writes can be read, copied or reused by the
// surrounding code before that wait, whatever its code generation (tcgen05.ld writes its
// destinations asynchronously; they are defined only once tcgen05.wait::ld has retired the load).
// The maxima leave the statement by moves issued after the wait.
__device__ __forceinline__ void tmem_ld4x16_max_wait(uint32_t t0, uint32_t t1, uint32_t t2,
                                                     uint32_t t3, float (&m)[4]) {
  asm volatile("{\n\t"
               ".reg .b32 c<64>;\n\t"
               ".reg .f32 x<4>;\n\t"
               "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{c0,c1,c2,c3,c4,c5,c6,c7,c8,c9,c10,c11,c12,c13,c14,c15}, x0, [%4];\n\t"
               "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{c16,c17,c18,c19,c20,c21,c22,c23,c24,c25,c26,c27,c28,c29,c30,c31}, x1, [%5];\n\t"
               "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{c32,c33,c34,c35,c36,c37,c38,c39,c40,c41,c42,c43,c44,c45,c46,c47}, x2, [%6];\n\t"
               "tcgen05.ld.red.sync.aligned.32x32b.x16.max.f32 "
               "{c48,c49,c50,c51,c52,c53,c54,c55,c56,c57,c58,c59,c60,c61,c62,c63}, x3, [%7];\n\t"
               "tcgen05.wait::ld.sync.aligned;\n\t"
               "mov.f32 %0, x0;\n\t"
               "mov.f32 %1, x1;\n\t"
               "mov.f32 %2, x2;\n\t"
               "mov.f32 %3, x3;\n\t"
               "}"
               : "=f"(m[0]), "=f"(m[1]), "=f"(m[2]), "=f"(m[3])
               : "r"(t0), "r"(t1), "r"(t2), "r"(t3)
               : "memory");
}
// Stores and the tcgen05.wait::st that retires them in ONE asm statement (the store-side
// counterpart of tmem_ld4x16_max_wait): tcgen05.st reads its source registers asynchronously until
// tcgen05.wait::st, so no instruction of the surrounding code may write them in between; inside one
// asm statement none can, whatever the code generation (an empty asm use after the wait only keeps
// the values alive, and the compiler may still move a value and reuse its register).
// The key tile (16 columns at ta) and its key scales, both K steps (8 columns at ts: step 0 at
// + 0 .. 3, step 1 at + kTmemSfStepCols = + 4 .. 7).
__device__ __forceinline__ void tmem_st_keys_wait(uint32_t ta, uint32_t ts, const uint32_t (&w)[16],
                                                  const uint32_t (&s0)[4],
                                                  const uint32_t (&s1)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], "
               "{%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17};\n\t"
               "tcgen05.st.sync.aligned.32x32b.x8.b32 [%1], {%18,%19,%20,%21,%22,%23,%24,%25};\n\t"
               "tcgen05.wait::st.sync.aligned;" ::"r"(ta),
               "r"(ts), "r"(w[0]), "r"(w[1]), "r"(w[2]), "r"(w[3]), "r"(w[4]), "r"(w[5]), "r"(w[6]),
               "r"(w[7]), "r"(w[8]), "r"(w[9]), "r"(w[10]), "r"(w[11]), "r"(w[12]), "r"(w[13]),
               "r"(w[14]), "r"(w[15]), "r"(s0[0]), "r"(s0[1]), "r"(s0[2]), "r"(s0[3]), "r"(s1[0]),
               "r"(s1[1]), "r"(s1[2]), "r"(s1[3])
               : "memory");
}
// The Q scales, both K steps (8 columns at ts, as the key scales), and their wait.
__device__ __forceinline__ void tmem_st_qscales_wait(uint32_t ts, const uint32_t (&s0)[4],
                                                     const uint32_t (&s1)[4]) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};\n\t"
               "tcgen05.wait::st.sync.aligned;" ::"r"(ts),
               "r"(s0[0]), "r"(s0[1]), "r"(s0[2]), "r"(s0[3]), "r"(s1[0]), "r"(s1[1]), "r"(s1[2]),
               "r"(s1[3])
               : "memory");
}
// The token of lane `lane` in token half hc after the readout's reduce-scatter.
__device__ __forceinline__ int km_token(int hc, int lane) {
  return 4 * hc + 2 * (lane & 1) + ((lane >> 1) & 1);
}
// One lane: the key of (its token, block b): stored, and counted into the token's histogram rows
// (the warp's four tokens of the half are told apart by lane & 3 in the match tag).
// Returns the stored key (the key of a forced block of an unforced selection: the top key), which
// the caller's group maximum reuses.
__device__ __forceinline__ uint32_t store_and_count_km(const ScoreRow &r, float v, int b, bool pub,
                                                       int lane) {
  const bool forced = b < r.nb || b >= r.ne;
  const uint32_t key = f32_desc_key(v);
  const uint32_t kv = (forced && !r.select_forced) ? kTopKey : key;
  if (pub)
    r.keys_t[b] = kv;
  const bool cnt = r.count && pub && b < r.c_t && forced == bool(r.select_forced);
  if (__any_sync(kFull, cnt)) {
    const uint32_t tag = cnt ? ((uint32_t(lane & 3) << 8) | (key >> 24)) : 0xffffffffu;
    const uint32_t peers = __match_any_sync(kFull, tag);
    // (predicated, no lane-divergent branch before the next unit's tcgen05.st)
    red_add_if(r.coarse_t + (key >> 24), uint32_t(__popc(peers)), cnt && __ffs(peers) - 1 == lane);
    red_add_if(r.fine_t + ((key >> 16) & uint32_t(kFineCompactBins - 1)), 1u, cnt);
  }
  return kv;
}
// One warp of group g: the key-major readout of its lane quarter q over both token halves of the
// group's D buffer d (lane L holds key 32 q + L: block 8 q + L / 4, centroid L & 3; D column 16
// t + h); per token the maximum over the sixteen heads, then over the four centroids by a
// reduce-scatter that leaves lane L the token km_token(hc, L) of its block, times the softmax scale
// (after the maxima), the key stored and counted; for a request with a streaming token the group
// maxima of 16 blocks (the warp's 8 blocks by shuffles, then the two warps q, q ^ 1 of the group
// combined by red.max on the token's group-maximum word).
__device__ __forceinline__ void readout_km(const ScoreRow (&rows)[2], const ScoreCta &c, uint32_t d,
                                           int key0, int w, int g, int q, int lane) {
  if (32 * q >= w)
    return; // no key of the unit in this lane quarter (narrow units)
  const uint32_t taddr = d + ((uint32_t(q) * 32u) << 16);
  // both token halves' head maxima first, one asm statement per half (tmem_ld4x16_max_wait: four
  // tcgen05.ld.red loads and their tcgen05.wait::ld, the maxima defined only after the wait); then
  // both halves' centroid reduce-scatters, keys, counts and group-maximum candidates together
  // (independent chains interleave)
  float mx[2][4];
#pragma unroll
  for (int hc = 0; hc < 2; ++hc)
    tmem_ld4x16_max_wait(taddr + uint32_t(64 * hc), taddr + uint32_t(64 * hc + 16),
                         taddr + uint32_t(64 * hc + 32), taddr + uint32_t(64 * hc + 48), mx[hc]);
  const bool o1 = (lane & 1) != 0, o2 = (lane & 2) != 0;
  const int b = key0 / kRowsPerBlock + 8 * q + (lane >> 2);
  float f[2];
#pragma unroll
  for (int hc = 0; hc < 2; ++hc) {
    const float k0 =
        fmaxf(o1 ? mx[hc][2] : mx[hc][0], __shfl_xor_sync(kFull, o1 ? mx[hc][0] : mx[hc][2], 1));
    const float k1 =
        fmaxf(o1 ? mx[hc][3] : mx[hc][1], __shfl_xor_sync(kFull, o1 ? mx[hc][1] : mx[hc][3], 1));
    f[hc] = fmaxf(o2 ? k1 : k0, __shfl_xor_sync(kFull, o2 ? k0 : k1, 2));
  }
  uint32_t gkh[2];
#pragma unroll
  for (int hc = 0; hc < 2; ++hc) {
    const float mine = scaled(f[hc], b < rows[hc].bs_t);
    const bool pub = b < rows[hc].nblocks;
    // the group-maximum candidate: the key stored for (token, block) (0 beyond the request's
    // blocks)
    const uint32_t kv = store_and_count_km(rows[hc], mine, b, pub, lane);
    gkh[hc] = pub ? kv : 0u;
  }
  if (rows[0].sum_t != nullptr) {
    // the maxima over the lanes of a token class (lane & 3) of both halves as one reduce-scatter:
    // the exchange across lane bit 4 leaves lanes 0 .. 15 half 0's candidates and lanes 16 .. 31
    // half 1's (each lane keeps its own half and receives its partner's value of it), then lane
    // bits 3 and 2 (the same three levels as one butterfly per half; max is order-free: the same
    // words)
    const bool hi = (lane & 16) != 0;
    uint32_t gk = hi ? gkh[1] : gkh[0];
    const uint32_t x16 = __shfl_xor_sync(kFull, hi ? gkh[0] : gkh[1], 16);
    gk = gk > x16 ? gk : x16;
#pragma unroll
    for (int o = 8; o >= 4; o >>= 1) {
      const uint32_t x = __shfl_xor_sync(kFull, gk, o);
      gk = gk > x ? gk : x;
    }
    // lanes 0 .. 3 (half 0) and 16 .. 19 (half 1) hold their tokens' maxima over the warp's 8
    // blocks: the group of 16 blocks is the two warps of the pair, combined by red.max on the
    // token's group-maximum word (the rows are zero at the call's start: plan-time zero, cleared by
    // the token's TOPK unit after use)
    const int bw = key0 / kRowsPerBlock + 8 * q;
    uint32_t *const gsum = hi ? rows[1].sum_t : rows[0].sum_t;
    const int gnb = hi ? rows[1].nblocks : rows[0].nblocks;
    // (one predicated red.max: no divergent branch before the next unit's tcgen05.st)
    red_max_if(gsum + bw / kIdxSumBlocks, gk, (lane & 12) == 0 && bw < gnb);
  }
}

// One warp of group g (lane quarter q): the key rows 32 q .. 32 q + 31 of the unit's raw slot into
// the group's key tile in tensor memory (lane L: row 32 q + L, its 64 code bytes) and the key
// scales of all 128 rows into the group's scale bank; the rows beyond a narrow unit's width hold
// stale bytes whose D rows are never read. The row's four 16-B chunks are loaded in the rotated
// order j + (r >> 1) (conflict-free: the eight rows of a quarter-warp cover all eight 16-B bank
// groups), then put back in order by two select stages.
__device__ __forceinline__ void stage_keys_g(uint32_t raw_s, uint32_t a_tm, uint32_t sfb, int q,
                                             int lane) {
  const int r = 32 * q + lane, s = (r >> 1) & 3;
  uint4 v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j)
    v[j] = m3idx::lds_128(raw_s + uint32_t(r) * 64u + uint32_t((j + s) & 3) * 16u);
  // v[j] holds chunk (j + s) & 3: chunk c = v[(c - s) & 3], by the bit 0 and bit 1 rotations
  uint4 u[4];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 a = v[c], b = v[(c + 3) & 3];
    u[c] = (s & 1) ? b : a;
  }
  uint32_t w[16];
#pragma unroll
  for (int c = 0; c < 4; ++c) {
    const uint4 a = u[c], b = u[(c + 2) & 3];
    const uint4 x = (s & 2) ? b : a;
    w[4 * c] = x.x;
    w[4 * c + 1] = x.y;
    w[4 * c + 2] = x.z;
    w[4 * c + 3] = x.w;
  }
  // the key scales of all 128 A rows (key-major MMA, M = 128), both K steps, loaded before the
  // first tcgen05.st (the stores are asynchronous and complete at the tcgen05.wait::st below:
  // conservatively, no source register of an issued store is written before that wait)
  uint32_t sv[2][4];
#pragma unroll
  for (uint32_t step = 0; step < 2u; ++step)
#pragma unroll
    for (int k = 0; k < 4; ++k)
      sv[step][k] =
          m3idx::lds_u32(raw_s + kSlotScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  // the tile's and the scales' stores and their tcgen05.wait::st in one asm statement (no
  // instruction between an issued store and its wait can write a source register)
  static_assert(kTmemSfStepCols == 4, "the two K steps' key scales: eight adjacent columns");
  tmem_st_keys_wait(a_tm + ((uint32_t(q) * 32u) << 16), sfb + ((uint32_t(q) * 32u) << 16), w, sv[0],
                    sv[1]);
  tc_fence_before();
}
__device__ __forceinline__ void stage_q_scales_g(uint32_t sfa, uint32_t a_s, int q, int lane) {
  uint32_t v[2][4];
#pragma unroll
  for (uint32_t step = 0; step < 2u; ++step)
#pragma unroll
    for (int k = 0; k < 4; ++k)
      v[step][k] = m3idx::lds_u32(a_s + kQImgScaleOff + uint32_t(32 * k + lane) * 8u + 4u * step);
  // the stores and their wait in one asm statement (stage_keys_g)
  tmem_st_qscales_wait(sfa + ((uint32_t(q) * 32u) << 16), v[0], v[1]);
  tc_fence_before();
}

// The group's sentinel: its open run (if any) behind a group barrier (every store of the run
// precedes it); then the group's lead thread posts it as the group's last post (n = 0: no run; with
// the ticket helper), or evaluates its previous add and adds the run.
// The helper-call part of score_flush_g (calls with the ticket helper).
__device__ __forceinline__ void score_flush_helper_g(const ScoreArgs &a, const BatchShape &s,
                                                     ScoreCta &c, int g, int gtid) {
  // policy::score_lead_last_add (call-uniform): the lead adds the open run itself (evaluated by
  // index_tail's score_resolve after the loop) and posts the group's last post with n = 0; else it
  // posts the open run as the group's last post
  const bool self = policy::score_lead_last_add(s.topk_units, kGrid);
  if (c.bat_n > 0) {
    group_sync(g);
    if (self && gtid == lead_gtid(g)) {
      c.pend_old = m3idx::atom_add_release_gpu(a.ticket_s + c.bat_b, uint32_t(c.bat_n));
      c.pend_b = c.bat_b;
      c.pend_n = uint32_t(c.bat_n);
    }
  }
  if (gtid == lead_gtid(g))
    score_post(c.pipe_s, g, c.posted, (!self && c.bat_n > 0) ? c.bat_b : 0, self ? 0 : c.bat_n,
               true);
  c.bat_n = 0;
}
template <class Done>
__device__ __forceinline__ void score_flush_g(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                              int g, int gtid, Done &&done) {
  if (c.helper != 0u) {
    score_flush_helper_g(a, s, c, g, gtid);
    return;
  }
  if (c.bat_n == 0)
    return;
  group_sync(g);
  if (gtid == lead_gtid(g)) {
    score_resolve(a, s, c, done);
    c.pend_old = m3idx::atom_add_release_gpu(a.ticket_s + c.bat_b, uint32_t(c.bat_n));
    c.pend_b = c.bat_b;
    c.pend_n = uint32_t(c.bat_n);
  }
  c.bat_n = 0;
}

template <class Done>
__device__ __forceinline__ void unit_group(const ScoreArgs &a, const BatchShape &s, Done &&done,
                                           const ScoreRow (&rows)[2], ScoreCta &c, int key0, int w,
                                           uint32_t raw_s, uint32_t a_s, uint32_t empty_s, int g,
                                           int gtid, int q, int lane) {
  const uint32_t a_tm = c.tmem + ah_a(g);
  const uint32_t sfa = c.tmem + ah_sfa(g);
  const uint32_t sfb = c.tmem + ah_sfb(g);
  const uint32_t d = c.tmem + uint32_t(g) * kTmemDStride;
  const uint32_t bar = c.bar_s + 8u + uint32_t(g) * 8u;
  stage_keys_g(raw_s, a_tm, sfb, q, lane);
  group_sync(g);
  if ((gtid >> 5) == (lead_gtid(g) >> 5)) {
    // the lead's warp, converged (every lane holds the same group state): one elected lane issues
    // the key-major MMAs (A = the key tile in tensor memory, M = 128 key rows, scales sfb; B = the
    // Q image, N = 128 rows 16 t + h, scales sfa) and their commit
    tc_fence_after();
    umma_nvf4_ts_pair_commit(d, a_tm, smem_desc_kmajor(a_s), idesc_nvf4(kTileKeys), sfa, sfb, bar);
  }
  if (gtid == lead_gtid(g)) {
    if (c.helper != 0u) {
      // the deferred run into the group's mailbox: the group barrier above follows every store of
      // the run (the ticket helper adds it to the request's ticket)
      if (c.def_n > 0)
        score_post(c.pipe_s, g, c.posted, c.def_b, c.def_n, false);
    } else {
      // (the group's pending ticket add is evaluated after this unit's readout, below)
      // the deferred run's ticket: the group barrier above follows every store of the run (the
      // release's wait for them overlaps the MMA)
      if (c.def_n > 0) {
        c.pend_old = m3idx::atom_add_release_gpu(a.ticket_s + c.def_b, uint32_t(c.def_n));
        c.pend_b = c.def_b;
        c.pend_n = uint32_t(c.def_n);
      }
    }
  }
  c.def_n = 0;
  // while the MMA runs: the group's next item's slot words if its full barrier has completed for
  // every lane of the warp (a test, never a wait: this unit's readout does not wait for the loader;
  // __all_sync makes the outcome warp-uniform, so that the next pipe_unit_g's branch on it never
  // diverges ahead of its tcgen05.st staging); the next pipe_unit_g then skips its wait and load
  {
    const uint32_t nitem = c.citem, nslot = nitem % uint32_t(kPipeDepth);
    if (__all_sync(kFull, mbar_test(c.pipe_s + kPipeFull + 8u * nslot,
                                    (nitem / uint32_t(kPipeDepth)) & 1u))) {
      c.nmw = m3idx::lds_128(c.pipe_s + kPipeMeta + 16u * nslot);
      c.nhave = 1u;
    }
  }
  m3idx::mbar_wait(bar, c.rounds & 1u);
  ++c.rounds;
  tc_fence_after();
  // the MMA read the slot's tile and the Q image; the raw rows were read before the barrier
  // (the lead lane's arrival predicated: no divergent branch before the readout's tcgen05.ld)
  mbar_arrive_if(empty_s, gtid == lead_gtid(g));
  // (no tcgen05.fence::before_thread_sync after the readout: the next unit's staging ends with
  // tcgen05.wait::st + tcgen05.fence::before_thread_sync before the group barrier that precedes
  // the next MMA into this D buffer -- the fence orders every earlier tcgen05 operation of the
  // thread, the readout's loads included -- and the sentinel path fences before its barriers)
  readout_km(rows, c, d, key0, w, g, q, lane);
  // the group's pending ticket add (made at this unit's MMA issue, or earlier: its value has
  // returned during the MMA and the readout) is evaluated now, so that the request it completes
  // reaches the TOPK queue one unit earlier than an evaluation at the next unit's MMA issue
  if (gtid == lead_gtid(g) && c.helper == 0u)
    score_resolve(a, s, c, done);
}

// The 128 threads of group g: the group's next pipe item. Returns its unit, or -1 at the group's
// sentinel (the group's open run is ticketed first).
template <class Done>
__device__ __forceinline__ int pipe_unit_g(const ScoreArgs &a, const BatchShape &s, ScoreCta &c,
                                           ScoreRow (&rows)[2], int tid, Done &&done) {
  const int lane = tid & 31, warp = tid >> 5, g = warp >> 2, q = warp & 3, gtid = tid & 127;
  const uint32_t item = c.citem;
  c.citem += 2u;
  const uint32_t slot = item % uint32_t(kPipeDepth);
  uint4 mw;
  if (c.nhave != 0u) {
    // read during the previous unit's MMA, behind this item's full barrier
    mw = c.nmw;
    c.nhave = 0u;
  } else {
    m3idx::mbar_wait(c.pipe_s + kPipeFull + 8u * slot, (item / uint32_t(kPipeDepth)) & 1u);
    mw = m3idx::lds_128(c.pipe_s + kPipeMeta + 16u * slot);
  }
  const int u = int(mw.x);
  if (u < 0) {
    // the group's last tensor-memory loads (its last readout) precede the barriers that end SCORE
    // (the TOPK phase's, the tensor-memory release's)
    tc_fence_before();
    // (no deferred run here: a run is deferred only by a unit, whose MMA issue tickets it)
    score_flush_g(a, s, c, g, gtid, done);
    return -1;
  }
  const int key0 = int(mw.y), ai = int(mw.z & 0xffu), b = int(mw.z >> 16);
  const uint32_t gen = mw.w;
  if (c.bat_n > 0 && c.bat_b != b) {
    // the finished run's ticket rides on this unit's MMA issue (unit_group)
    c.def_b = c.bat_b;
    c.def_n = c.bat_n;
    c.bat_n = 0;
  }
  const int w = request_score_width(s.past[b], s.score_width);
  const uint32_t a_s = c.pipe_s + kPipeA + uint32_t(ai) * kQImageBytes;
  if (ai != c.cur_a || gen != c.cur_gen) {
    // the group's first unit of this Q image load: every group thread waits for the copy's own
    // barrier (the MMA issuer included) before the scales and the MMAs read the image
    m3idx::mbar_wait(c.pipe_s + kPipeQFull + 8u * uint32_t(ai), gen & 1u);
    stage_q_scales_g(c.tmem + ah_sfa(g), a_s, q, lane);
    c.cur_a = ai;
    c.cur_gen = gen;
  }
  if (b != c.row_b) {
    rows[0] = score_row(a, s, b, km_token(0, lane));
    rows[1] = score_row(a, s, b, km_token(1, lane));
    c.row_b = b;
  }
  const uint32_t raw_s = pipe_slot_addr(c.pipe_s, slot);
  const uint32_t empty_s = c.pipe_s + kPipeEmpty + 8u * slot;
  // one copy of the unit body for every width (the tensor-memory staging does not depend on it;
  // the readout skips the lane quarters beyond w)
  unit_group(a, s, done, rows, c, key0, w, raw_s, a_s, empty_s, g, gtid, q, lane);
  c.bat_b = b;
  ++c.bat_n;
  return u;
}

// One warp (producer warp 0 of a CTA with a PROJ unit, while the CTA's NORM items run; part B of
// the shape stored): value-free L2 prefetches of the key codes and scales of the worker's static
// SCORE units (the units score_loader issues first, ks of them; lane i takes unit i), so that their
// bulk copies, issued once the CTA's PROJ unit is consumed, find the rows in L2. The block-table
// entries are layer inputs of earlier launches (read with __ldcg); the pages are written by earlier
// calls and, for the block this step completes, by this call's K-head QKFIN item: a prefetch
// carries no value (the bulk copy behind stamp_k reads the stored rows).
__device__ __forceinline__ void score_prefetch_static_l2(const ScoreArgs &a, const BatchShape &s,
                                                         int wi, int workers, int lane) {
  const int units = s.score_units;
  const int ks = units <= kStaticFewPerWorker * workers ? imax(1, ceil_div(units, workers)) : 1;
  const int base = imin(ks * workers, units);
  const int u = ks * wi + lane;
  if (lane < ks && u < base) {
    const ScoreUnit su = score_unit_decode(s, u);
    const int page_slot =
        __ldcg(a.block_tables + size_t(s.rid[su.request]) * a.table_pitch + su.page);
    const size_t row0 = size_t(page_slot) * kTileKeys + size_t(su.key_begin % kTileKeys);
    const uint32_t nrows = uint32_t(su.key_end - su.key_begin);
    m3idx::prefetch_l2_bulk(a.pool_ki + row0 * 64, nrows * 64u);
    m3idx::prefetch_l2_bulk(a.pool_ki_scales + row0 * 8, nrows * 8u);
  }
}

// TOPK pilots of a table of at least kEarlyClaimPerWorker units per worker (score_loader: a pilot
// issues its static unit(s) and claims nothing, so that its consumers take TOPK units from the
// middle of SCORE on): the grid's last CTA; or, when one request holds at least half of the
// table's SCORE units (LPT position 0: its SCORE completes well before the table's last units and
// its streaming rows are the call's tail), the last kTokensPerRequest CTAs, one waiting CTA per
// row of that request (every pilot is a late CTA: static_assert at the call site).
__device__ __forceinline__ int score_pilots(const BatchShape &s) {
  const int u0 = s.unit_prefix[1] - s.unit_prefix[0];
  return 2 * u0 >= s.score_units ? kTokensPerRequest : 1;
}

// The SCORE loader: one warp (producer warp 0 of the CTA, behind the pipe-ready barrier). Worker wi
// starts with its ks static units ks wi .. ks wi + ks - 1 below U = min(ks workers, units) (ks = 1,
// or ceil(units / workers) when units <= kStaticFewPerWorker x workers); then chunks of n units at
// U + atomicAdd(claim, n) (n = clamp(ceil(remaining / (2 workers)), 1, kScoreChunkMax), remaining
// from the claim position this loader saw last; the loader's first claim at least lead_share, its
// share of the LPT-first request's units beyond the static ones), each claimed once the previous
// chunk is issued in full (the first claim beyond the static units only once the consumers take
// SCORE, unless the table holds at least kEarlyClaimPerWorker units per worker), until the table is
// empty; a sentinel slot ends the CTA's SCORE. A unit is issued once its slot's previous unit is
// released: the loader runs the full pipe depth (kPipeDepth units) ahead (a lookahead that shrinks
// with the remaining units would leave the tail units' bulk copies exposed), except that a claim
// made with fewer than kTailRemPerWorker units per worker left (at the claim position this loader
// saw last) first waits until at most kTailDepth of the CTA's issued units are unreleased, so that
// the table's last units go to the CTAs that are ready for them. Lane 0 issues; a chunk is taken in
// rounds of up to 32 units, lanes 0 .. 31 reading a round's block-table entries in parallel.
// pilot (the caller's argument: one of the score_pilots(s) last CTAs of the grid, late CTAs in
// every call form): in a table of at least kEarlyClaimPerWorker units per worker, the loader
// issues its static unit(s) only and claims nothing, so that the CTA's consumers take TOPK units
// from the middle of SCORE on (the other loaders claim every other unit).
__device__ __forceinline__ void score_loader(const ScoreArgs &a, const BatchShape &s,
                                             uint32_t pipe_s, int wi, int workers, int lane,
                                             bool pilot) {
  const int units = s.score_units;
  // the static units of worker wi: ks units ks wi .. ks wi + ks - 1, issued as soon as the pipe is
  // open (before the consumers take SCORE). A call with at most kStaticFewPerWorker units per
  // worker is split statically (ks = ceil(units / workers): both consumer groups start with issued
  // units and no claim round trip); otherwise ks = 1 and the rest is claimed in chunks.
  const int ks = units <= kStaticFewPerWorker * workers ? imax(1, ceil_div(units, workers)) : 1;
  const int base = imin(ks * workers, units);
  uint32_t item = 0;
  // the loop-invariant arguments in registers (the shared Phases copy would be re-read per unit:
  // the issue path's asm statements clobber memory)
  const uint8_t *const pool_ki = a.pool_ki, *const pool_ki_scales = a.pool_ki_scales,
                       *const q_images = a.q_images;
  const uint32_t *const stamp_k = a.stamp_k, *const ticket_q = a.ticket_q;
  // Q items per request of the call (qkfin_q_heads: part B of the shape, behind the shape-ready
  // barrier the loader waited for)
  const uint32_t q_items = uint32_t(kIdxHeads / qkfin::qkfin_q_heads(s.n_requests, s.context_sum));
  const uint32_t epoch = a.epoch;
  // the units' index-key rows are read once per call (the pool of the whole history): their bulk
  // copies carry an L2 evict_first policy, so that streaming them does not push the call's own
  // key rows (stored by the readouts, read back by the TOPK units) out of L2
  const uint64_t pool_policy = m3idx::l2_evict_first();
  // the current Q buffer (-1: none yet), the request of its load and the load's generation, its
  // slot word (buffer | request << 16) and the first item of its run (the items using the load)
  int a_cur = -1, cur_req = -1, run_start = 0;
  uint32_t cur_gen = 0u, cur_z = 0u;
  // per Q buffer (register arrays: every access below has a compile-time index): the last item of
  // each parity (consumer group) that used it (groups release out of order with respect to each
  // other), recorded when the buffer's run ends (the run's last two items, one when the run has
  // one item); the loads issued into it so far (the generation of the next load)
  int a_last[kPipeABufs], b_last[kPipeABufs], qg[kPipeABufs];
#pragma unroll
  for (int k = 0; k < kPipeABufs; ++k) {
    a_last[k] = -1;
    b_last[k] = -1;
    qg[k] = 0;
  }
  const auto pick = [](const int (&v)[kPipeABufs], int i) {
    int r = -1;
#pragma unroll
    for (int k = 0; k < kPipeABufs; ++k)
      r = k == i ? v[k] : r;
    return r;
  };
  const auto set_last = [&](int buf, int j) {
#pragma unroll
    for (int k = 0; k < kPipeABufs; ++k)
      if (k == buf) {
        if ((j & 1) == 0)
          a_last[k] = j;
        else
          b_last[k] = j;
      }
  };
  static_assert(kPipeABufs >= 3 && kPipeABufs <= 8, "Q image buffers");
  uint64_t q_seen = 0u; // requests whose Q ticket this lane has acquired
  int first = wi >= 0 && ks * wi < base ? ks * wi : -1;
  int cnt = first >= 0 ? imin(ks, base - first) : 0;
  int next = base; // the claim position this loader saw last
  bool active = false;
  // the claim (lane 0's atomic), issued only when the current chunk is issued in full: a chunk's
  // size is computed from the remaining units the claim sees, so no CTA commits to a second chunk
  // early (an overlapped claim would make every loader hold two large chunks of the table's start)
  uint32_t v_pend = 0u;
  int n_pend = 0;
  bool has_pend = false;
  // the loader's first claim takes at least its share of the first LPT request's units beyond the
  // static ones (shared by the claiming workers: in a table of at least kEarlyClaimPerWorker units
  // per worker the score_pilots(s) pilots claim nothing), so that the longest request's SCORE --
  // whose TOPK units are the longest -- completes in the first claim round instead of trailing
  // into the later rounds; with a request of at most a few units per worker it adds nothing
  const int claimers =
      units >= kEarlyClaimPerWorker * workers ? imax(workers - score_pilots(s), 1) : workers;
  const int lead_share = ceil_div(imax(s.unit_prefix[1] - base, 0), claimers);
  const auto start_claim = [&]() {
    const int rem = units - next;
    // half of the remaining units per worker, rounded up, 1 .. kScoreChunkMax (long same-request
    // runs: fewer run tickets and Q-image changes; the tail splits into single units); the first
    // claim at least lead_share
    const int half = (rem + 2 * workers - 1) / (2 * workers);
    n_pend = imax(1, imin(kScoreChunkMax, next == base ? imax(half, lead_share) : half));
    if (lane == 0)
      v_pend = atomicAdd(a.claim, uint32_t(n_pend));
    has_pend = true;
  };
  // the block-table rows of the call into L2 (CTA wi takes requests wi, wi + workers, ...)
#pragma unroll 1
  for (int b = wi; b >= 0 && b < s.n_requests; b += workers) {
    const int npages = request_score_units(s.past[b], 128) > 0
                           ? ceil_div(request_score_keys(s.past[b]), kTileKeys)
                           : 0;
    const int32_t *row = a.block_tables + size_t(s.rid[b]) * a.table_pitch;
#pragma unroll 1
    for (int pg = 32 * lane; pg < npages; pg += 32 * 32)
      asm volatile("prefetch.global.L2 [%0];" ::"l"(row + pg) : "memory");
  }
  const auto wait_released = [&](int j) { // lane 0: unit slot item j has been consumed
    m3idx::mbar_wait(pipe_s + kPipeEmpty + 8u * (uint32_t(j) % uint32_t(kPipeDepth)),
                     (uint32_t(j) / uint32_t(kPipeDepth)) & 1u);
  };
#pragma unroll 1
  for (;;) {
    if (cnt == 0) {
      if (units == 0)
        break;
      // a loader that holds a unit claims more only once its consumers take SCORE units (no
      // claimed unit waits behind the CTA's QKFIN items), except in a large table (at least
      // kEarlyClaimPerWorker units per worker), whose first chunk fills the pipe while the CTA's
      // QKFIN items run
      if (item > 0u && !active && units < kEarlyClaimPerWorker * workers) {
        if (lane == 0)
          while (lds_volatile_u32(pipe_s + kPipeFlag) == 0u)
            __nanosleep(32);
        __syncwarp();
        active = true;
      }
      // a pilot worker (one of the score_pilots(s) last CTAs, late CTAs, in a table of at least
      // kEarlyClaimPerWorker units per worker) claims nothing beyond its static unit: its
      // consumers take the TOPK units of the requests whose SCORE completes first while the other
      // workers run SCORE
      if (pilot && units >= kEarlyClaimPerWorker * workers)
        break;
      if (!has_pend && units - next < kTailRemPerWorker * workers && int(item) >= kTailDepth) {
        if (lane == 0)
          wait_released(int(item) - kTailDepth);
        __syncwarp();
      }
      if (!has_pend)
        start_claim();
      const int v = base + int(__shfl_sync(kFull, v_pend, 0));
      has_pend = false;
      if (v >= units)
        break;
      first = v;
      cnt = imin(n_pend, units - v);
      next = v + cnt;
    }
    // the chunk in rounds of up to 32 units (one lane per unit reads its block-table entry and
    // tells whether its unit holds the block this step completes: bit 30 of its request word)
    const int cn = imin(cnt, 32);
    int ub = 0, uk0 = 0, uk1 = 0, uslot = 0;
    if (lane < cn) {
      const ScoreUnit su = score_unit_decode(s, first + lane);
      const int past = s.past[su.request], blk = past / kBlockTokens;
      const bool completes = lnum_pool_completes_block(past, kTokensPerRequest) &&
                             su.key_begin <= kRowsPerBlock * blk &&
                             kRowsPerBlock * blk < su.key_end;
      ub = su.request | (completes ? kUnitCompletes : 0);
      uk0 = su.key_begin;
      uk1 = su.key_end;
      uslot = __ldcg(a.block_tables + size_t(s.rid[su.request]) * a.table_pitch + su.page);
    }
#pragma unroll 1
    for (int i = 0; i < cn; ++i) {
      const int bw = __shfl_sync(kFull, ub, i), k0 = __shfl_sync(kFull, uk0, i),
                k1 = __shfl_sync(kFull, uk1, i), page_slot = __shfl_sync(kFull, uslot, i);
      const int b = bw & ~kUnitCompletes;
      if (lane == 0) {
        const uint32_t slot = item % uint32_t(kPipeDepth);
        // the slot's previous unit (released out of order by the two groups)
        if (int(item) >= kPipeDepth)
          wait_released(int(item) - kPipeDepth);
        const bool new_a = cur_req != b;
        if (new_a) {
          // the current buffer's run ends: its last item of each parity
          if (a_cur >= 0) {
            set_last(a_cur, int(item) - 1);
            if (int(item) - 2 >= run_start)
              set_last(a_cur, int(item) - 2);
          }
          const int nxt = a_cur == kPipeABufs - 1 ? 0 : a_cur + 1;
          // every unit that used the buffer has been consumed: the last one of each group (a
          // group consumes its items in order; an item kPipeDepth back has had its slot reused)
          const int j0 = pick(a_last, nxt);
          const int j1 = pick(b_last, nxt);
          if (j0 >= 0 && int(item) - j0 < kPipeDepth)
            wait_released(j0);
          if (j1 >= 0 && int(item) - j1 < kPipeDepth)
            wait_released(j1);
          a_cur = nxt;
          // the generation of the buffer's new load
          cur_gen = uint32_t(pick(qg, nxt));
#pragma unroll
          for (int k = 0; k < kPipeABufs; ++k)
            if (k == nxt)
              ++qg[k];
          cur_req = b;
          run_start = int(item);
          cur_z = uint32_t(nxt) | (uint32_t(b) << 16);
        }
        const int nrows = k1 - k0;
        const uint32_t full = pipe_s + kPipeFull + 8u * slot;
        m3idx::sts_128(
            pipe_s + kPipeMeta + 16u * slot,
            make_uint4(uint32_t(first + i), uint32_t(k0), cur_z | (new_a ? 0x100u : 0u), cur_gen));
        m3idx::mbar_arrive_expect_tx(full, uint32_t(nrows) * 72u);
        // the block this step completes (stored by the K head's QKFIN item)
        if ((bw & kUnitCompletes) != 0) {
          while (m3idx::ld_acquire_gpu(stamp_k + b) != epoch)
            __nanosleep(32);
          asm volatile("fence.proxy.async.global;" ::: "memory");
        }
        const size_t row0 = size_t(page_slot) * kTileKeys + size_t(k0 % kTileKeys);
        const uint32_t dst = pipe_slot_addr(pipe_s, slot);
        m3idx::bulk_g2s_hint(dst, pool_ki + row0 * 64, uint32_t(nrows) * 64u, full, pool_policy);
        m3idx::bulk_g2s_hint(dst + kSlotScaleOff, pool_ki_scales + row0 * 8, uint32_t(nrows) * 8u,
                             full, pool_policy);
        if (new_a) {
          if (((q_seen >> b) & 1u) == 0u) {
            while (m3idx::ld_acquire_gpu(ticket_q + b) != q_items)
              __nanosleep(32);
            q_seen |= uint64_t(1) << b;
          }
          asm volatile("fence.proxy.async.global;" ::: "memory");
          const uint32_t qfull = pipe_s + kPipeQFull + 8u * uint32_t(a_cur);
          m3idx::mbar_arrive_expect_tx(qfull, kQImageBytes);
          m3idx::bulk_g2s(pipe_s + kPipeA + uint32_t(a_cur) * kQImageBytes,
                          q_images + size_t(b) * kQImageBytes, kQImageBytes, qfull);
        }
      }
      ++item;
    }
    first += cn;
    cnt -= cn;
  }
  if (lane == 0) {
    // one sentinel per consumer group (items of both parities)
#pragma unroll 1
    for (int k = 0; k < 2; ++k, ++item) {
      const uint32_t slot = item % uint32_t(kPipeDepth);
      if (int(item) >= kPipeDepth)
        wait_released(int(item) - kPipeDepth);
      m3idx::sts_128(pipe_s + kPipeMeta + 16u * slot, make_uint4(0xffffffffu, 0u, 0u, 0u));
      m3idx::mbar_arrive(pipe_s + kPipeFull + 8u * slot);
    }
  }
  __syncwarp();
}

// The SCORE ticket helper (lane 0 of producer warp 1, behind the pipe-ready and shape-ready
// barriers, in calls with policy::score_ticket_helper): services the groups' mailboxes until both
// groups' last posts, so that the release of every run's ticket add waits on this lane instead of
// a group's unit chain (each group posts its last at its sentinel; in a call with SCORE units both
// groups run the pipe to their sentinels).
template <class Done>
__device__ __forceinline__ void score_ticket_helper(const ScoreArgs &a, const BatchShape &s,
                                                    uint32_t pipe_s, Done &&done) {
  uint32_t served[2] = {0u, 0u};
  int lasts = 0;
#pragma unroll 1
  while (lasts < 2) {
    score_service(a, s, pipe_s, served, lasts, done);
    if (lasts < 2)
      __nanosleep(32);
  }
}

} // namespace score
} // namespace m3idxb
