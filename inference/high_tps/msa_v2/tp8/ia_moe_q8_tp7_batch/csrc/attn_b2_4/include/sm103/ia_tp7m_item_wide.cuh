#pragma once
// Wide layer item (token items, layer mode) of the multi-request TP7 attention: the item phase of
// an instance whose every call places all its items statically (N G <= kGrid: one item per CTA)
// with at most wide::kTiles tiles per item (16 / G <= 4). P (ex2.approx.ftz.f32 of RN(RN(S c) -
// mc)), its FP32 column sums, the FP32 tile weights and the record's div.rn(acc, W) are the
// whole-range kernel's forms; the max-first merge of the tiles on the unnormalized PV values is
// this copy's own (the relation to the whole-range kernel: ia_tp7m_item.cuh header). The
// descriptors, the configuration CfgTLayer, ItemArgs, the shared memory views and the segment
// records are ia_tp7m_item.cuh's. The schedule:
//   producer group (warps 8..10): the plan (selection records: plan_regs, decoded during PROJ by
//     item_plan_early), every tile of the item gathered at once into ring slot t (TMA boxes
//     {128 B, 16 rows} of the 128-B swizzled map, 16 per tile, in tile order, dealt over three
//     issuing warps: in each round of kBoxRound = 96 boxes lane l of warp 8 issues box 3 l, of warp
//     9 box 3 l + 1 (producer_wide) and of the QK issuer warp 11 box 3 l + 2 (issue_boxes_tail,
//     after the header); none by warp 10; cp.async without the tensor map), then each tile signaled
//     in order by warp 10 (landing, zero rows, the step's K8 rows, proxy fence, panel_full[t]);
//     without the TMA gather the producer group also builds Q^T from the Q8 records before it
//     signals the tiles;
//   two MMA issuers (issuer_wide), each a whole converged warp whose elected lane (elect.sync over
//     the full mask: the PTX ISA elects the same leader for the same membermask every time) issues
//     every tcgen05.mma and commit of its role: the QK issuer (warp 11, after its share of the TMA
//     boxes) QK(t) into S^T buffer t once q_full and panel_full[t] completed, then s_full[t], in
//     tile order; the PV issuer (producer warp 9, once its TMA boxes went out) PV(t) into O^T
//     buffer t once panel_full[t] and pt_full[t] completed (the tile's P^T rows stored and fenced
//     to the async proxy by its four softmax warps; p_full[t] carries only the tile's statistics,
//     to the merge), then o_full[t], in tile order;
//   consumer warps 0..7: with the TMA gather (every call of the layer kernel) first Q^T from the
//     token's Q8 records (consumer_qt: q_full, count kConsumerThreads), then the softmax of tile t
//     by group t & 1 (warps 4 (t & 1) .. + 3, lane = key: the masked scores of the head columns,
//     column max, p = ex2.approx.ftz.f32 of RN(RN(S c) - mc), P = E4M3 of the FP32 p, the column
//     sum l of the FP32 p in FP32; the tile's statistics are (l, mc)), then the merge by all eight
//     warps once every tile's statistics are in, max-first: per column M = the maximum of the live
//     tiles' mc, w_t = ex2(RN(mc_t - M)), W = sum of RN(l_t w_t) in tile order, per dim acc =
//     fma(w_t, O^T_t, acc) in tile order on the unnormalized PV values (registers), the segment
//     record stores BF16(div.rn(acc, W)) and the FP32 LSE RN(M + log2f(W)). The FP32 split merge
//     reads the records after a consumer barrier and thread 0's
//     arrival on the token's kCntPvIn word: a red.release (the token's dedicated merger CTA polls
//     the word: G = 8 and G = 4 CTA tok, tp7m_policy::merger_cta).
// Every barrier completes once per call (parity 0: the CTA's item index within the call is 0).
// Shared memory: Q^T buffer 0, the tile infos, flags, barriers and plan at CfgTLayer's offsets;
// P^T, the per-tile reduction buffers (column maxima and sums), the per-warp mc rows, the per-warp
// merge areas (the tile weights) and the header above CfgTLayer::kScratchEnd.
// TMEM [0, 384).
#include "ia_tp7m_item.cuh"

namespace m3ia {
namespace attn {
namespace tp7m {

namespace wide {
using C = CfgTLayer;
constexpr int kTiles = 4; // tiles of an item at most (ring slot t = tile t)
constexpr uint32_t kPtOff = (C::kScratchEnd + 1023u) & ~1023u; // P^T [tile][key 128][32 B]
constexpr uint32_t kPtTileBytes = uint32_t(kTileKeys) * 32u;   // 4,096
// per tile: its four warp quarters' column maxima and column sums, max [4][32] then sum [4][32]
// floats (each tile's buffer is written once per call: no reuse across the tiles of a softmax
// group)
constexpr uint32_t kRedOff = kPtOff + uint32_t(kTiles) * kPtTileBytes;
constexpr uint32_t kRedTileBytes = 2u * 128u * 4u;
constexpr uint32_t kMcsOff =
    kRedOff + uint32_t(kTiles) * kRedTileBytes; // per consumer warp: its row of mc [32] floats
constexpr uint32_t kChainOff =
    kMcsOff + uint32_t(kConsumerWarps) * 32u * 4u; // per consumer warp: the tile weights [tile][32]
constexpr uint32_t kChainWarpBytes = uint32_t(kTiles) * 32u * 8u + 32u * 4u;
constexpr uint32_t kHdrOff = kChainOff + uint32_t(kConsumerWarps) * kChainWarpBytes;
constexpr uint32_t kEnd = kHdrOff + 32u;
static_assert(kPtOff >= C::kScratchEnd && kPtOff % 1024u == 0 && kEnd <= kOpScratchBytes &&
                  kRingSlots >= kTiles && kRingSlotBytes >= kPanelBytes && C::kNCol == 32 &&
                  C::kNQ >= 1,
              "wide item: op scratch above the layer item's map, one panel per ring slot");
// tile t uses panel slot t of the CfgTLayer map (sm.panel_s(t) in the ring, sm.info(t)): every tile
// its own slot
static_assert(kTiles <= C::kPanelSlots && C::kPanelSlots == kRingSlots,
              "wide item: one CfgTLayer panel slot (a ring slot) per tile of the item");
// the gather's box index idx = 16 t + 2 e + c (tile t, block e < kTileBlocks, 128-B column region c
// < 2): idx >> 4, (idx >> 1) & 7, idx & 1
static_assert(kTileBlocks == 8 && kTileBlocks * 2 == 16,
              "the gather's box index split: 8 blocks x 2 regions per tile");
// barriers (8 B each at C::kBarOff)
constexpr int kBPanel = 0, kBTma = 4, kBQ = 8, kBS = 9, kBP = 13, kBO = 17, kBHdr = 21, kBPt = 22,
              kBarCount = 26;
static_assert(kBarCount * 8 <= 256, "wide item barriers fit the 256-B window");
// tensor memory: S^T of tile t at 32 t, O^T V dims 64..191 (M128) at 128 + 32 t, V dims 0..63 (M64,
// lanes 0..15 of each quarter) at 256 + 32 t
constexpr uint32_t kTmS = 0, kTmO128 = 128, kTmO64 = 256, kTmEnd = 384;
static_assert(kTmEnd <= kTcTmemCols, "wide item tensor memory");
struct Hdr {
  int ntiles, unit, g, req, tok, past, pad[2];
};
// the producer group's two concurrent roles with the TMA gather: two thirds of the TMA boxes on its
// first two warps (the third on warp 11), the tiles' signals on the third warp (Q^T: the consumer
// warps, consumer_qt)
constexpr int kQThreadsSplit = 64, kTileThreadsSplit = kProdThreads - kQThreadsSplit;
// a round of TMA K boxes = one box per lane of the three issuing warps 8, 9 (producer_wide) and 11
// (issue_boxes_tail); box idx of a round is issued by warp (idx % 3: 8, 9, 11), lane idx / 3
constexpr int kBoxRound = kQThreadsSplit + 32;
static_assert(kTileThreadsSplit == 32 && kHeadsMax * 32 <= 32 * kQThreadsSplit,
              "one warp signals the tiles");
// The item-time OPROJ weight prefetch (producer_wide, G = 4 and G = 8): the token mergers take a
// share only when fewer than kWoPfMinFree CTAs without an item, a merge or a QKFIN task exist.
constexpr int kWoPfMinFree = 16;
// The producer warps' arrival at named barrier kBarJoin (ia_tp7m_item_phase.cuh kBarJoin = 7, 384
// threads; the consumer warps bar.sync there before their item roles) is made after the warp's TMA
// K boxes are issued (warps 8 .. 10 in producer_wide, warp 11 after issue_boxes_tail), so that the
// consumers' Q8 record polls of consumer_qt start once the CTA's boxes are issued. Every producer
// warp arrives exactly once on every path (an item with tiles, an empty segment, no item), after a
// __syncwarp, and nothing it does before the arrival waits on a consumer thread (the boxes, the
// producer barriers, the header); the item setup (barrier initialization, Q^T zeroed, fenced) still
// precedes it.
constexpr int kBarJoinId = 7; // ia_tp7m_item_phase.cuh kBarJoin (static_assert there)
__device__ __forceinline__ void join_arrive() {
  __syncwarp();
  asm volatile("bar.arrive %0, %1;" ::"n"(kBarJoinId), "n"(kBlock) : "memory");
}
// Merge columns of a consumer warp group: group 0 columns 0..9, group 1 columns 10..19 (kHeadsMax =
// 20 heads at most).
constexpr int kMergeCols = 10;
static_assert(2 * kMergeCols >= kHeadsMax && 2 * kMergeCols <= C::kNCol,
              "the merge column split covers the heads");

// Every N of the instance: one item per CTA, at most kTiles tiles per item.
M3IA_POLICY_HD constexpr bool instance_ok(int n0, int n1) {
  for (int n = n0; n <= n1; n += kTokPerReq) {
    const int g = ::m3ia::tp7m_policy::item_segments(n);
    if (n * g > ::m3ia::tp7m_policy::kGrid || kTokTilesMax / g > kTiles)
      return false;
  }
  return true;
}
} // namespace wide

// The softmax computes the head slots, columns 0 .. kSoftCols - 1 (the rank's at most kHeadsMax =
// 20 heads); a column at or past kSoftCols has no head (its P codes are zero, its statistics those
// of a dead column, never stored).
constexpr int kSoftCols = 20;
static_assert(kSoftCols >= kHeadsMax && kSoftCols == 16 + 4,
              "the softmax columns: one x16 and one x4 part");
// The column sums of the softmax in FP32: the FP32 p values (the values their E4M3 codes are
// converted from, consumer_wide), summed by transposed reductions with the pairing order of the
// whole-range kernel's warp sum (attn/ ia_tp7m_item.cuh xreduce32: lane bit 4, then 3, 2, 1, 0),
// every partial sum over the same lanes, so the column sums are bitwise that sum of these values.
// 16 columns: lanes 2 c and 2 c + 1 end with column c; 4 columns (16 + k): lane L ends with column
// 16 + 2 (bit 4 of L) + (bit 3 of L).
__device__ __forceinline__ float wsum16(float (&v)[16], int lane) {
#pragma unroll
  for (int o = 16, half = 8; o >= 2; o >>= 1, half >>= 1) {
    const bool hi = (lane & o) != 0;
#pragma unroll
    for (int i = 0; i < half; ++i) {
      const float send = hi ? v[i] : v[i + half];
      const float keep = hi ? v[i + half] : v[i];
      v[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, o));
    }
  }
  return __fadd_rn(v[0], __shfl_xor_sync(0xffffffffu, v[0], 1));
}
__device__ __forceinline__ float wsum4(float (&v)[4], int lane) {
  {
    const bool hi = (lane & 16) != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const float send = hi ? v[i] : v[i + 2];
      const float keep = hi ? v[i + 2] : v[i];
      v[i] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 16));
    }
  }
  {
    const bool hi = (lane & 8) != 0;
    const float send = hi ? v[0] : v[1];
    const float keep = hi ? v[1] : v[0];
    v[0] = __fadd_rn(keep, __shfl_xor_sync(0xffffffffu, send, 8));
  }
#pragma unroll
  for (int o = 4; o >= 1; o >>= 1)
    v[0] = __fadd_rn(v[0], __shfl_xor_sync(0xffffffffu, v[0], o));
  return v[0];
}
// The warp's maximum of v (redux.sync.max.f32: non-NaN values only, +0 > -0; a maximum is exact, so
// it is the value any fmaxf tree of the same values gives).
__device__ __forceinline__ float wmax_redux(float v) {
  float r;
  asm volatile("redux.sync.max.f32 %0, %1, 0xffffffff;" : "=f"(r) : "f"(v));
  return r;
}
__device__ __forceinline__ void wtmem_ld_x4(uint32_t taddr, float &r0, float &r1, float &r2,
                                            float &r3) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x4.b32 {%0,%1,%2,%3}, [%4];"
               : "=f"(r0), "=f"(r1), "=f"(r2), "=f"(r3)
               : "r"(taddr));
}

__device__ __forceinline__ void wtmem_ld_x10(uint32_t taddr, float (&r)[10]) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=f"(r[0]), "=f"(r[1]), "=f"(r[2]), "=f"(r[3]), "=f"(r[4]), "=f"(r[5]), "=f"(r[6]),
                 "=f"(r[7])
               : "r"(taddr));
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x2.b32 {%0,%1}, [%2];"
               : "=f"(r[8]), "=f"(r[9])
               : "r"(taddr + 8u));
}
static_assert(
    wide::kMergeCols == 10 && wide::kMergeCols % 2 == 0,
    "the merge's TMEM loads: x8 + x2 columns per warp; its inv / chain loads in column pairs");

// The claim (it fails: every item is placed statically, so its result is not needed) and the
// selection ACK, by producer thread 0 at the end of its role: the ticket increment, the gpu fence,
// the panel barrier arrival; the last of the kGrid arrivals of the call releases the records to
// rank0. Every selection read of the CTA precedes it (each producer thread's plan_regs reads, then
// the producer barrier after the plan's stores in producer_wide). One ticket increment and one
// panel barrier arrival per CTA and call.
inline __device__ void claim_and_ack(const ItemArgs &a) {
  atomicAdd(a.ticket, 1u);
  __threadfence();
  const uint32_t before = atomicAdd(a.panel_barrier, 1u);
  if (panel_barrier_last(before, a.epoch) && a.selection_ack != nullptr) {
    fence_acq_rel_gpu(); // every CTA's fenced arrival (their selection reads precede it)
    asm volatile("st.release.sys.global.u32 [%0], %1;" ::"l"(a.selection_ack), "r"(a.epoch)
                 : "memory");
  }
}

// ---- the selection plan of the item in registers ----
// Producer thread pt holds entries e = pt + 96 i (i < 2): their block id and K pool address
// (entries count .. padded - 1: -1 and the zero source), each thread from its own loads: the head
// record (rec 0) and the slot record of each of its entries (rec 1 + e / 6), polled until the tag
// is the slot epoch, then the owner run of each entry and its block-table word (loaded together).
// No shared memory.
static_assert(kSelMax <= 2 * kProdThreads && arena::kSelRecSlots == 6 && arena::kSelRecPerTok == 23,
              "two plan entries per producer thread; six entries per slot record");
__device__ __forceinline__ void plan_regs(const ItemArgs &a, int tok, int req, int pt,
                                          ::m3ia::tp7m::ItemPlanEarly &ep) {
  const int bt_row = a.req_id != nullptr ? a.req_id[req] : req;
  const uint8_t *recs = a.arena_main + arena::selrec_off(tok, 0);
  // the request's first 32 block-table entries (pages of blocks 0 .. 1,023), one per lane of the
  // calling warp (a full producer warp: plan_regs runs on warps 8 .. 10), loaded before the polls,
  // so that once the selection records are in, the page of an entry's block below 1,024 comes from
  // a warp shuffle instead of a dependent global load (the block table is a call input, not written
  // during the call; lanes past the row's pitch load nothing)
  const int bt_lane = int(threadIdx.x) & 31;
  const int bt_pre = bt_lane < a.bt_pitch ? a.btab[size_t(bt_row) * a.bt_pitch + bt_lane] : 0;
  // Poll rounds over the head record (rec 0) and the slot records of the thread's two entries (rec
  // 1 + e / 6, addresses that do not depend on the head record) together: every round loads each
  // record not yet seen with the slot epoch as its tag, so once rank0's records of the token are
  // in, the head and the slots are seen in the same round. Each record is validated by its own tag;
  // a slot record is used only for an entry below the head record's count. The rounds go on until
  // every needed record is seen.
  uint64_t hlo = 0u, hhi = 0u, slo[2] = {0u, 0u}, shi[2] = {0u, 0u};
  bool hok = false, sok[2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
    sok[i] = pt + i * kProdThreads >= kSelMax;
  int count = 0;
#pragma unroll 1
  for (;;) {
    if (!hok)
      ld_rec(recs, hlo, hhi);
#pragma unroll
    for (int i = 0; i < 2; ++i)
      if (!sok[i])
        ld_rec(recs + size_t(1 + (pt + i * kProdThreads) / arena::kSelRecSlots) * 16, slo[i],
               shi[i]);
    hok = hok || uint32_t(hhi >> 32) == a.epoch;
#pragma unroll
    for (int i = 0; i < 2; ++i)
      sok[i] = sok[i] || uint32_t(shi[i] >> 32) == a.epoch;
    if (hok) {
      count = min(arena::sel_count(uint32_t(hhi)), kSelMax);
#pragma unroll
      for (int i = 0; i < 2; ++i)
        sok[i] = sok[i] || pt + i * kProdThreads >= count;
      if (sok[0] && sok[1])
        break;
    }
  }
  const uint32_t h[3] = {uint32_t(hlo), uint32_t(hlo >> 32), uint32_t(hhi)};
  int blks[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int e = pt + i * kProdThreads;
    int blk = -1;
    if (e < count) {
      // the entry's 16-bit slot: word q / 2 of the record, half q % 2 (selects, no local-memory
      // array)
      const int q = e % arena::kSelRecSlots;
      const uint32_t wq = (q >> 1) == 0   ? uint32_t(slo[i])
                          : (q >> 1) == 1 ? uint32_t(slo[i] >> 32)
                                          : uint32_t(shi[i]);
      const int slot = int((wq >> (16 * (q & 1))) & 0xffffu);
      int owner = 0, first = 0;
#pragma unroll 1
      for (; owner < kWorld - 1; ++owner) {
        const int n = arena::sel_owner_count(h[0], h[1], owner);
        if (e < first + n)
          break;
        first += n;
      }
      blk = arena::sel_block(owner, slot);
    }
    blks[i] = blk;
  }
  int pages[2];
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    // the page of a block below 1,024 from the warp's preloaded entries, else the block table
    // entry (every lane leaves the poll loop by its break and reaches the shuffle)
    const int pi = blks[i] >= 0 ? blks[i] >> 5 : 0;
    const int sh = __shfl_sync(0xffffffffu, bt_pre, pi & 31);
    pages[i] = blks[i] >= 0 ? (pi < 32 ? sh : a.btab[size_t(bt_row) * a.bt_pitch + pi]) : 0;
  }
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    ep.blk[i] = blks[i];
    ep.addr[i] = blks[i] >= 0
                     ? a.kpool + (size_t(pages[i]) * 32 + size_t(blks[i] & 31)) * kBlockRows * kKDim
                     : a.zero16;
  }
  ep.count = count;
}

// The cold paths of the producer group out of line: the cp.async gather without the tensor map, and
// the item-free CTAs' share of the OPROJ weight prefetch.
__device__ __noinline__ void gather_cp_async(const ItemArgs &a, const Smem<wide::C> &sm,
                                             const int *eb, const uint8_t *const *ea, int t0,
                                             int nt, int past, int pt) {
  for (int t = 0; t < nt; ++t) {
    const uint32_t panel = sm.panel_s(t);
    for (int i = pt; i < kTileKeys * 16; i += kProdThreads) {
      const int R = i >> 4, c16 = i & 15, e = R >> 4, r = R & 15;
      const int ent = (t0 + t) * kTileBlocks + e;
      const int blk = eb[ent];
      const int hist = blk < 0 ? 0 : min(max(past - blk * kBlockRows, 0), kBlockRows);
      const bool live = r < hist;
      const uint8_t *src = live ? ea[ent] + size_t(r) * kKDim + c16 * 16 : a.zero16;
      cp_async_16_zfill(panel + panel_off(R, c16), src, live ? 16u : 0u);
    }
  }
  cp_async_commit();
}
__device__ __noinline__ void prefetch_wo_share(const uint8_t *wo, uint32_t wo_bytes, int n_tokens,
                                               int n_idle, int j, int pt, int live_pages) {
  // G = 4 and G = 8 (every call of this instance): per_tile pages of each of the 56 Wo tiles,
  // dealt in contiguous shares over the n_idle eligible CTAs (producer_wide: the CTAs without an
  // item that run no QKFIN task, the token mergers only when fewer than kWoPfMinFree of the
  // others exist, so at B = 2 / 3 the non-merger CTAs and at B = 4 the 20 item-free mergers 0 ..
  // 19; this CTA's share index j): the kh = 0 units' ring pages 0 .. kRingSlots - 1, the kh = 1
  // units' ring prefill pages k0 .. k0 + kRingSlots - 2 (k1post = 3) and the kh = 0 units' last
  // ring refill round, pages 2 kRingSlots .. k0 - 1 (k0post = 2: pages 8, 9): 9 pages per tile (k0
  // = oproj_kh0_pages_live(N, live_pages): at ta = 2 (14 live pages) k0 = 9, k0post = 1: page 8
  // and the kh = 1 prefill pages 9 .. 11, 8 pages per tile).
  // The units' other pages: a kh = 0 unit's pages 4 .. 7 at its group's first O-image arrival (at
  // B = 2 issued by its pair's kh = 1 CTA); a kh = 1 unit's gate-time and post-ring pages (k0 + 3
  // .. L - 1, L = wo_live_pages(ta), so pages 12, 13 at ta = 2, pages 13, 14 at ta = 3 / 4) at its
  // OPROJ start (every N of the instance); at B = 4 its ring prefill pages' own pre-gate ring
  // copies read the share's L2 lines (ia_tp7m_oproj.cuh oproj_consume / produce_unit). Weights of
  // this call only, evict_first, no completion mechanism.
  const int k0 = ::m3ia::tp7m_policy::oproj_kh0_pages_live(n_tokens, live_pages),
            k1post = kRingSlots - 1, // the kh = 1 ring prefill pages only
      // the kh = 0 units' last ring refill round, pages 2 kRingSlots .. k0 - 1
      k0post = k0 > 2 * kRingSlots ? k0 - 2 * kRingSlots : 0,
            per_tile = kRingSlots + k1post + k0post;
  const int total = unit_geom::kWoTiles * per_tile;
  const int per = (total + n_idle - 1) / n_idle, q0 = j * per, q1 = min(total, q0 + per);
  for (int i = q0 + pt; i < q1; i += kProdThreads) {
    const int tile = i / per_tile, r = i - tile * per_tile;
    const int page = r < kRingSlots            ? r
                     : r < kRingSlots + k1post ? k0 + (r - kRingSlots)
                                               : 2 * kRingSlots + (r - kRingSlots - k1post);
    asm volatile("cp.async.bulk.prefetch.L2.global.L2::cache_hint [%0], %1, %2;" ::"l"(
                     wo + size_t(tile * unit_geom::kWoPages + page) * wo_bytes),
                 "r"(wo_bytes), "l"(l2_evict_first())
                 : "memory");
  }
}

// The producer group's Q^T without the TMA gather (no tensor map: a.k_tmap == nullptr; the layer
// kernel's calls with the pool's map never take it), out of line so that the producer warps' hot
// path (the box issue, then the tile warp's loop) is contiguous in the code (a code-layout effect
// of CUDA 13.4: re-check it after a rename or a compiler upgrade): one Q8 record (8 dims) per
// (head, lane); the thread's records loaded together, each re-polled until its tag is its arena's
// epoch; the stores fenced to the async proxy, then q_full (count kProdThreads). Scalar arguments
// (a reference to the call's ItemArgs would put the struct on the caller's stack).
__device__ __noinline__ void producer_qt_nosplit(const uint8_t *arena_main,
                                                 const uint8_t *arena_tail, int head_base,
                                                 int heads, uint32_t epoch, uint32_t tail_epoch,
                                                 uint32_t qt, uint32_t q_full, int unit, int pt) {
  using C = wide::C;
  const int q_threads = kProdThreads;
  constexpr int kQIters = (kHeadsMax * 32 + wide::kQThreadsSplit - 1) / wide::kQThreadsSplit; // 10
  uint64_t qlo[kQIters], qhi[kQIters];
  uint32_t pending = 0u;
  const auto q8_rec = [&](int h, int l) -> const uint8_t * {
    const bool tl = h >= kLayerMainHeads;
    return (tl ? arena_tail : arena_main) +
           arena::qag_off(unit, head_base + (tl ? h - kLayerMainHeads : h), l);
  };
#pragma unroll
  for (int i = 0; i < kQIters; ++i) {
    const int idx = pt + i * q_threads, h = idx >> 5, l = idx & 31;
    qlo[i] = 0u;
    qhi[i] = 0u;
    if (idx < kHeadsMax * 32 && h < heads) {
      ld_rec_gpu(q8_rec(h, l), qlo[i], qhi[i]);
      pending |= 1u << i;
    }
  }
  while (pending != 0u) {
#pragma unroll
    for (int i = 0; i < kQIters; ++i) {
      if ((pending >> i) & 1u) {
        const int idx = pt + i * q_threads, h = idx >> 5, l = idx & 31;
        const uint32_t tag = h >= kLayerMainHeads ? tail_epoch : epoch;
        if (uint32_t(qhi[i] >> 32) == tag) {
          sts_64(qt + qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
                 make_uint2(uint32_t(qlo[i]), uint32_t(qlo[i] >> 32)));
          pending &= ~(1u << i);
        } else {
          ld_rec_gpu(q8_rec(h, l), qlo[i], qhi[i]);
        }
      }
    }
  }
  fence_proxy_async_smem();
  mbar_arrive(q_full);
}

// ---- producer group (pt = 0..95) ----
// wo / wo_np / wo_bytes: the call's OPROJ weight table (wo_np = -1 (G = 4 and G = 8, every call):
// the table, shared in the 9-page form of prefetch_wo_share by the non-merger CTAs (B = 2 / 3) or
// the mergers (B = 4); 0: none), of which a CTA without an item that runs no QKFIN task (the token
// mergers only when fewer than kWoPfMinFree others exist) prefetches its contiguous share into L2
// (evict_first: the weights do not displace the call's records; the item's K boxes carry the same
// policy) as its item phase starts; an item CTA prefetches nothing (weights only)
inline __device__ void producer_wide(const ItemArgs &a, const Smem<wide::C> &sm, uint8_t *smem,
                                     int cta, int pt, const uint8_t *wo, int wo_np,
                                     uint32_t wo_bytes, ::m3ia::tp7m::ItemPlanEarly &ep) {
  using C = wide::C;
  // the item header and its barrier (the issuer's and the consumers' first wait)
  wide::Hdr *hd = reinterpret_cast<wide::Hdr *>(smem + wide::kHdrOff);
  const uint32_t hdr_bar = sm.bar(wide::kBHdr);
  const int n_items =
      a.n_tokens * a.G; // <= kGrid: item k on the CTA whose tp7m_policy::item_position_n is k
  const bool tma = a.k_tmap != nullptr;
  const int k_item = ::m3ia::tp7m_policy::item_position_n(cta, a.n_tokens);
  if (k_item < n_items) {
    const int unit = k_item / a.G, g = k_item - unit * a.G;
    const int req = unit / kTokPerReq, tokj = unit % kTokPerReq;
    const int past = a.past[req];
    // the plan: the thread's entries decoded during PROJ (item_plan_early: every caller of
    // producer_wide ran it on these threads, polling until the records are in), into the plan's
    // shared memory (the block ids and the block row addresses of the token's tiles), then the
    // producer barrier
    const int nsel = ep.count;
    {
      int *ebw = sm.ent_blk();
      const uint8_t **eaw = sm.ent_addr();
      const int padded = (nsel + kTileBlocks - 1) / kTileBlocks * kTileBlocks;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int e = pt + i * kProdThreads;
        if (e < padded) {
          ebw[e] = ep.blk[i];
          eaw[e] = ep.addr[i];
        }
      }
    }
    named_sync(kBarProd, kProdThreads);
    const int ntile_all = (nsel + kTileBlocks - 1) / kTileBlocks;
    const int tps = kTokTilesMax / a.G;
    const int t0 = min(g * tps, ntile_all), t1 = min((g + 1) * tps, ntile_all);
    const int nt = t1 - t0;
    const int *eb = sm.ent_blk();
    const uint8_t *const *ea = sm.ent_addr();
    if (nt <= 0) {
      // empty segment (G > 1 only): an empty record and the arrival; the merge is the token's
      // merger CTA's (dedicated_merge)
      for (int col = pt; col < C::kNCol; col += kProdThreads)
        if (col_valid<C>(col, a.heads)) {
          st_lse_sector(seg_lse_at<C>(a, unit, g, col), -INFINITY); // the whole sector
          st_lse_tab_seg<C>(a, unit, g, col, -INFINITY); // the head slot's lse table word g
        }
      named_sync(kBarProd, kProdThreads);
      if (pt == 0) {
        __threadfence();
        if (::m3ia::tp7m_policy::kDedicatedMergeAll ||
            ::m3ia::tp7m_policy::dedicated_merge(a.n_tokens)) { // always
          red_release_gpu_add(a.seg_cnt + unit, 1u);            // the token's merger polls the word
        }
        hd->ntiles = 0;
        mbar_arrive(hdr_bar);
      }
      wide::join_arrive(); // the kBarJoin arrival (an empty segment: no box)
    } else {
      // the tiles' infos (tile t0 + t in ring slot t) and, for the TMA gather, their bytes on the
      // tiles' TMA barriers
      for (int t = 0; t < nt; ++t) {
        TileInfo *info = sm.info(t);
        if (pt < kTileBlocks)
          info->blk[pt] = eb[(t0 + t) * kTileBlocks + pt];
        if (pt == 0 && tma) {
          uint32_t bytes = 0u;
#pragma unroll
          for (int e = 0; e < kTileBlocks; ++e)
            bytes += eb[(t0 + t) * kTileBlocks + e] >= 0 ? uint32_t(kBlockRows * kKDim) : 0u;
          mbar_arrive_expect_tx(sm.bar(wide::kBTma + t), bytes);
        }
      }
      if (pt == 0) {
        hd->ntiles = nt;
        hd->unit = unit;
        hd->g = g;
        hd->req = req;
        hd->tok = tokj;
        hd->past = past;
      }
      named_sync(kBarProd,
                 kProdThreads); // the infos and the expected bytes precede the header and the boxes
      if (pt == 0)
        mbar_arrive(hdr_bar);
      // the gathers of every tile: box (tile t, block e, 128-B region c) = {128 B, 16 rows} of the
      // 128-B swizzled map into region c + 2,048 e of panel t (panel_off's layout); padding blocks
      // are not loaded (zeroed after landing)
      if (tma) {
        // the pool rows are generic stores of earlier calls (another grid): every issuing thread
        // orders its bulk tensor copies behind an acquire (of the selection records it read
        // relaxed) and the async-proxy fence
        fence_acquire_gpu();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        // the boxes of the item in tile order, dealt over three issuing warps: in each round of
        // kBoxRound = 96 boxes lane l of warp 8 + w (w = 0, 1) issues box 3 l + w here and lane l
        // of the QK issuer warp 11 box 3 l + 2 (issue_boxes_tail, after the header, with its own
        // two fences), so a tile's 32 boxes leave in about 11 elected-lane issue steps of each warp
        // (a lane's bulk-tensor copy issues from an elected-lane loop, one lane at a time); warp 10
        // (the tile warp) issues no box, so its fence.proxy.async before each panel_full has no
        // bulk copy of its own in flight.
        const int nbox = nt * kTileBlocks * 2; // two 128-B boxes per block
        const int pbox =
            3 * (pt & 31) + (pt >> 5); // the thread's box within a round of kBoxRound (pt < 64)
        for (int idx = pbox; pt < wide::kQThreadsSplit && idx < nbox; idx += wide::kBoxRound) {
          const int t = idx >> 4, e = (idx >> 1) & (kTileBlocks - 1), cc = idx & 1;
          const int ent = (t0 + t) * kTileBlocks + e;
          if (eb[ent] >= 0) {
            const int row = int((ea[ent] - a.kpool) / kKDim);
            // evict_first L2 policy on the K boxes (ia_tp7m_item.cuh tma_load_2d_ef)
            tma_load_2d_ef(sm.panel_s(t) + uint32_t(cc) * kRegionBytes +
                               uint32_t(e) * uint32_t(kBlockRows) * 128u,
                           a.k_tmap, 128 * cc, row, sm.bar(wide::kBTma + t), l2_evict_first());
          }
        }
      } else {
        gather_cp_async(a, sm, eb, ea, t0, nt, past, pt);
      }
      wide::join_arrive(); // the kBarJoin arrival after the warp's boxes (warp 10: none)
      // ---- Q^T without the TMA gather ----
      // One Q8 record (8 dims) per (head, lane); the thread's records loaded together, each
      // re-polled until its tag is its arena's epoch; the stores fenced to the async proxy, then
      // q_full (count kProdThreads); then every producer thread signals the tiles. With the TMA
      // gather the consumer warps build Q^T (consumer_qt, q_full count kConsumerThreads) and warp
      // 2 of the group alone signals the tiles (panel_full count kTileThreadsSplit), so q_full
      // waits neither for the selection plan nor for the TMA boxes.
      const bool split = tma;
      if (!split)
        producer_qt_nosplit(a.arena_main, a.arena_tail, a.head_base, a.heads, a.epoch, a.tail_epoch,
                            sm.qt_s(0), sm.bar(wide::kBQ), unit,
                            pt); // out of line (the path without the tensor map)
      // ---- the tiles, in order: landed, zero rows, the step's K8 rows, fenced, panel_full[t] ----
      // (split: warp 2 of the group alone, tp = its lane, its warp barrier in place of the group's)
      if (!tma)
        cp_async_wait_0();
      const int tp = split ? pt - wide::kQThreadsSplit : pt,
                t_threads = split ? wide::kTileThreadsSplit : kProdThreads;
      const auto tile_sync = [&]() {
        if (split)
          __syncwarp();
        else
          named_sync(kBarProd, kProdThreads);
      };
      for (int t = 0; t < nt && (!split || pt >= wide::kQThreadsSplit); ++t) {
        const TileInfo &ti = *sm.info(t);
        const uint32_t panel = sm.panel_s(t);
        bool inject = false;
        uint32_t zmask = 0u;
#pragma unroll
        for (int e = 0; e < kTileBlocks; ++e) {
          const int blk = ti.blk[e];
          inject |= blk >= 0 && blk * kBlockRows + kBlockRows > past &&
                    blk * kBlockRows <= past + kTokPerReq - 1;
          if (tma && (blk < 0 || blk * kBlockRows + kBlockRows > past))
            zmask |= 1u << e;
        }
        // The step's K8 records of an injected tile are loaded before the tile's landing wait
        // (their L2 round trip overlaps the TMA gather), kept in registers, then checked after the
        // landing and the tile barrier: a record whose tag is not yet the slot epoch is re-polled;
        // the stores into the panel follow the landing (the boxes' bytes)
        constexpr int kInj =
            (kTokPerReq * 16 + wide::kTileThreadsSplit - 1) / wide::kTileThreadsSplit; // 4
        uint64_t lo[kInj][2], hi[kInj][2];
        const uint8_t *src[kInj];
        uint32_t dst[kInj];
        uint32_t pending = 0u;
        if (inject) {
          // the two K8 records of each of the thread's chunks (dims 16 c16 .. + 15), tag = the slot
          // epoch: every load first, then (after the landing) each record re-polled until its tag
          // is the epoch
#pragma unroll
          for (int i = 0; i < kInj; ++i) {
            const int idx = tp + i * t_threads;
            src[i] = a.arena_main;
            dst[i] = panel;
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
              lo[i][hh] = hi[i][hh] = 0u;
            if (idx < kTokPerReq * 16) {
              const int r8 = idx >> 4, c16 = idx & 15, pos = past + r8, blk = pos >> 4;
              int e = -1;
#pragma unroll
              for (int qq = 0; qq < kTileBlocks; ++qq)
                if (ti.blk[qq] == blk)
                  e = qq;
              if (e >= 0) {
                src[i] = a.arena_main + arena::k8_rec_off(req * kTokPerReq + r8, 2 * c16);
                dst[i] = panel + panel_off(e * kBlockRows + (pos & 15), c16);
#pragma unroll
                for (int hh = 0; hh < 2; ++hh)
                  ld_rec_gpu(src[i] + 16 * hh, lo[i][hh], hi[i][hh]);
                pending |= 3u << (2 * i);
              }
            }
          }
        }
        if (tma)
          mbar_wait(sm.bar(wide::kBTma + t), 0u);
        if (zmask != 0u) {
          // the padding blocks and every row from position past on are zero in every entry of the
          // tile (the cp.async gather's zero fill); the step's rows are then injected below into
          // the last entry of their block, the rows before past are the pool's
          tile_sync();
          // only the flagged blocks' chunks (the same stores as a scan of every chunk of the tile)
          for (uint32_t zm = zmask; zm != 0u; zm &= zm - 1u) {
            const int e = __ffs(int(zm)) - 1, blk = ti.blk[e];
            for (int k = tp; k < kBlockRows * 16; k += t_threads) {
              const int r = k >> 4, c16 = k & 15;
              if (blk < 0 || blk * kBlockRows + r >= past)
                sts_128(panel + panel_off(e * kBlockRows + r, c16), make_uint4(0u, 0u, 0u, 0u));
            }
          }
        }
        if (inject) {
          tile_sync(); // every thread's copies and zero stores of the tile completed
          while (pending != 0u) {
#pragma unroll
            for (int i = 0; i < kInj; ++i)
#pragma unroll
              for (int hh = 0; hh < 2; ++hh)
                if ((pending >> (2 * i + hh)) & 1u) {
                  if (uint32_t(hi[i][hh] >> 32) == a.epoch) {
                    sts_64(dst[i] + 8u * uint32_t(hh),
                           make_uint2(uint32_t(lo[i][hh]), uint32_t(lo[i][hh] >> 32)));
                    pending &= ~(1u << (2 * i + hh));
                  } else {
                    ld_rec_gpu(src[i] + 16 * hh, lo[i][hh], hi[i][hh]);
                  }
                }
          }
        }
        fence_proxy_async_smem();
        mbar_arrive(sm.bar(wide::kBPanel + t));
      }
      // (no OPROJ weight prefetch from an item CTA: the CTAs without an item prefetch the table,
      // see below)
    }
  } else {
    if (pt == 0) {
      hd->ntiles = 0;
      mbar_arrive(hdr_bar);
    }
    wide::join_arrive(); // the kBarJoin arrival (no item), before the weight share below
    // A CTA without an item: its share of the call's OPROJ weight table (from wo; wo_np = -1: the
    // 9-page form of prefetch_wo_share at every N of the instance; 0: none) into L2, so that no
    // item CTA has bulk traffic of its own in flight during its item. The shares
    // (prefetch_wo_share, out of line) go to the CTAs without an item that run no QKFIN task, the
    // token mergers only when fewer than kWoPfMinFree others exist (bulk prefetches in flight
    // lengthen a CTA's own latency-bound work: a release fence waits for the CTA's bulk requests in
    // flight): share index = the count of such CTAs at lower item positions (a warp-parallel count)
    if (wo_np != 0) {
      const int qk_tasks =
          (a.heads + 1) * a.n_req; // QKFIN positions of the call (16 + ta + 1 heads per request)
      // the token mergers take a share only when fewer than kWoPfMinFree CTAs without an item, a
      // merge or a QKFIN task exist (B = 4: none, the item-free CTAs 0 .. 19 all merge, so those 20
      // mergers share the 9-page table, about 25 pages each, issued as their item phase starts,
      // ahead of their merges; B = 3: 24 such CTAs (24 .. 35, 136 .. 147), the mergers
      // prefetch nothing and the 24 share the 9-page table; B = 2: the 20 item-free CTAs 16 .. 35,
      // none of them a merger, share the 9-page table), so that a merger's merge and its O-image
      // release (a release fence may wait for the CTA's bulk requests in flight) run without bulk
      // prefetches of its own wherever enough other CTAs share the table; the G = 8 mergers (CTAs 0
      // .. 15) carry items, so they never prefetch
      int n_free = 0;
#pragma unroll 1
      for (int base = n_items; wo_np < 0 && base < kGrid;
           base += 32) { // wo_np < 0: G = 4 and G = 8
        const int kk = base + (pt & 31),
                  cc = ::m3ia::tp7m_policy::item_cta_n(kk < kGrid ? kk : 0, a.n_tokens);
        n_free += __popc(__ballot_sync(
            0xffffffffu, kk < kGrid && ::m3ia::tp7m_policy::merger_token(cc, a.n_tokens) < 0 &&
                             ::m3ia::tp7m_policy::qkfin_position(cc) >= qk_tasks));
      }
      const bool mergers_pf = wo_np < 0 && n_free < wide::kWoPfMinFree;
      const auto eligible = [&](int k) {
        const int cc = ::m3ia::tp7m_policy::item_cta_n(k < kGrid ? k : 0, a.n_tokens);
        return (mergers_pf || ::m3ia::tp7m_policy::merger_token(cc, a.n_tokens) < 0) &&
               ::m3ia::tp7m_policy::qkfin_position(cc) >= qk_tasks;
      };
      // the count over the item positions n_items .. kGrid - 1, 32 per step: lane l tests position
      // base + l, the warp's ballot gives the eligible CTAs of the step (every producer warp
      // computes the same counts; the branch above is CTA-uniform, so the warps are converged)
      const int lane = pt & 31;
      int j_pf = 0, n_pf = 0;
#pragma unroll 1
      for (int base = n_items; base < kGrid; base += 32) {
        const unsigned m = __ballot_sync(0xffffffffu, base + lane < kGrid && eligible(base + lane));
        const int below = k_item - base; // positions of this step below the CTA's own
        n_pf += __popc(m);
        j_pf += __popc(below >= 32 ? m : (below <= 0 ? 0u : m & ((1u << below) - 1u)));
      }
      if (eligible(k_item))
        prefetch_wo_share(
            wo, wo_bytes, a.n_tokens, n_pf, j_pf, pt,
            (unit_geom::kOImgMainK + (a.heads - kLayerMainHeads) * unit_geom::kVDim +
             unit_geom::kPageK - 1) /
                unit_geom::kPageK); // the rank's live Wo pages (tp7m_oproj::wo_live_pages)
    }
  }
  // the claim and the selection ACK
  if (pt == 0)
    claim_and_ack(a);
}

// ---- the QK issuer warp's TMA boxes ----
// Warp 11, all 32 lanes, before its QK role in issuer_wide, the third issuing warp of every tile:
// lane l issues box 3 l + 2 of each round of kBoxRound = 96 (warps 8 / 9 boxes 3 l / 3 l + 1,
// producer_wide), so the boxes leave in tile order, each tile's from all three warps. After the
// header barrier (the tile infos, the plan's entries and the TMA barriers' expected bytes precede
// the header arrival): each issuing lane executes fence.acquire.gpu and fence.proxy.async.global
// itself once, before its first box, as producer_wide's boxes (the pool rows are generic stores of
// earlier grids: the issuing thread itself orders its bulk copies of such rows). These lanes read
// no global record of their own: the plan entries and tile infos they read are this CTA's shared
// memory, written by the producer group before pt 0's header arrival (mbarrier release / try_wait
// acquire); the plan entries are not rewritten during the item (the next writer is the next call's
// plan, after this call's CTA barriers).
inline __device__ void issue_boxes_tail(const ItemArgs &a, const Smem<wide::C> &sm,
                                        const uint8_t *smem, int lane) {
  using C = wide::C;
  mbar_wait(sm.bar(wide::kBHdr), 0u);
  const wide::Hdr &hd = *reinterpret_cast<const wide::Hdr *>(smem + wide::kHdrOff);
  const int nt = hd.ntiles;
  if (a.k_tmap == nullptr || nt <= 0)
    return;
  const int tps = kTokTilesMax / a.G, t0 = hd.g * tps;
  const int *eb = sm.ent_blk();
  const uint8_t *const *ea = sm.ent_addr();
  bool fenced = false;
#pragma unroll 1
  for (int idx = 3 * lane + 2; idx < nt * kTileBlocks * 2;
       idx += wide::kBoxRound) { // every third box, in tile order
    const int t = idx >> 4, e = (idx >> 1) & (kTileBlocks - 1),
              cc = idx & 1; // two 128-B boxes per block
    const int ent = (t0 + t) * kTileBlocks + e;
    if (eb[ent] >= 0) {
      if (!fenced) {
        fence_acquire_gpu();
        asm volatile("fence.proxy.async.global;" ::: "memory");
        fenced = true;
      }
      const int row = int((ea[ent] - a.kpool) / kKDim);
      // evict_first L2 policy on the K boxes (ia_tp7m_item.cuh tma_load_2d_ef)
      tma_load_2d_ef(sm.panel_s(t) + uint32_t(cc) * kRegionBytes +
                         uint32_t(e) * uint32_t(kBlockRows) * 128u,
                     a.k_tmap, 128 * cc, row, sm.bar(wide::kBTma + t), l2_evict_first());
    }
  }
}

// The issuer's MMA groups as single asm blocks run by the whole (converged) issuer warp, an elected
// lane (elect.sync over the full mask: the same leader every time, per the PTX ISA) issuing every
// tcgen05.mma; each K32 step's descriptors formed inside the block from the step-0 descriptors (the
// same values as desc_k_panel / desc_q / desc_v_panel / desc_p of the step), so that the operands
// are warp-uniform for the tensor core issue. The first MMA of a group overwrites (enable-input-d
// false), the others accumulate. QK of a tile: A = the panel (K32 step k at region k >> 2, + 32 B
// (k & 3)), B = Q^T (step k at + (k >> 2) 32 x 128 + (k & 3) 32 B): descriptor start-address units
// (16 B) of step k: A + (k >> 2) 1024 + (k & 3) 2, B + (k >> 2) 256 + (k & 3) 2.
static_assert(kRegionBytes == 16384u && wide::C::kNCol == 32,
              "the QK step offsets below (128-B swizzle)");
__device__ __forceinline__ void mma_qk8_elect(uint32_t d, uint64_t a0, uint64_t b0,
                                              uint32_t idesc) {
  asm volatile("{\n\t.reg .pred p0, p1, e;\n\t.reg .b64 a, b;\n\t"
               "elect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p0, 0, 0;\n\tsetp.eq.u32 p1, 0, 0;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p0;\n\t"
               "add.s64 a, %1, 2;\n\tadd.s64 b, %2, 2;\n\t@e tcgen05.mma.cta_group::1.kind::f8f6f4 "
               "[%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 4;\n\tadd.s64 b, %2, 4;\n\t@e tcgen05.mma.cta_group::1.kind::f8f6f4 "
               "[%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 6;\n\tadd.s64 b, %2, 6;\n\t@e tcgen05.mma.cta_group::1.kind::f8f6f4 "
               "[%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 1024;\n\tadd.s64 b, %2, 256;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 1026;\n\tadd.s64 b, %2, 258;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 1028;\n\tadd.s64 b, %2, 260;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 1030;\n\tadd.s64 b, %2, 262;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "}" ::"r"(d),
               "l"(a0), "l"(b0), "r"(idesc)
               : "memory");
}
// PV of a tile (one M half): A = the value columns (step k at + 4,096 k: + 256 units), B = P^T
// (step k at + 1,024 k: + 64 units).
__device__ __forceinline__ void mma_pv4_elect(uint32_t d, uint64_t a0, uint64_t b0,
                                              uint32_t idesc) {
  asm volatile("{\n\t.reg .pred p0, p1, e;\n\t.reg .b64 a, b;\n\t"
               "elect.sync _|e, 0xffffffff;\n\tsetp.ne.b32 p0, 0, 0;\n\tsetp.eq.u32 p1, 0, 0;\n\t"
               "@e tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p0;\n\t"
               "add.s64 a, %1, 256;\n\tadd.s64 b, %2, 64;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 512;\n\tadd.s64 b, %2, 128;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "add.s64 a, %1, 768;\n\tadd.s64 b, %2, 192;\n\t@e "
               "tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], a, b, %3, p1;\n\t"
               "}" ::"r"(d),
               "l"(a0), "l"(b0), "r"(idesc)
               : "memory");
}
__device__ __forceinline__ void tc_commit_elect_item(uint32_t bar_s) {
  asm volatile(
      "{\n\t.reg .pred e;\n\telect.sync _|e, 0xffffffff;\n\t"
      "@e tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];\n\t}" ::"r"(
          bar_s)
      : "memory");
}

// role 0: the QK issuer (warp 11, whole warp); role 1: the PV issuer (producer warp 9, whole warp,
// once its producer role returned; one elected lane of the whole warp issues).
inline __device__ void issuer_wide(const Smem<wide::C> &sm, const uint8_t *smem, uint32_t tmem,
                                   int role) {
  using C = wide::C;
  constexpr uint32_t kIdQk = idesc_f8(128, C::kNCol, false, false);
  constexpr uint32_t kIdPv128 = idesc_f8(128, C::kNCol, true, true);
  constexpr uint32_t kIdPv64 = idesc_f8(64, C::kNCol, true, true);
  mbar_wait(sm.bar(wide::kBHdr), 0u);
  const int nt = reinterpret_cast<const wide::Hdr *>(smem + wide::kHdrOff)->ntiles;
  if (nt <= 0)
    return;
  mbar_wait(sm.bar(wide::kBQ), 0u);
  const uint32_t qt = sm.qt_s(0), pt0 = smem_u32(smem + wide::kPtOff);
  if (role == 1) {
    // the PV issuer: PV(t) in tile order, each after its own waits of panel_full[t] (the panel's
    // bulk copies) and pt_full[t] (the tile's P^T stores), then o_full[t]
#pragma unroll 1
    for (int np = 0; np < nt; ++np) {
      mbar_wait(sm.bar(wide::kBPanel + np), 0u);
      mbar_wait(sm.bar(wide::kBPt + np), 0u);
      tc_fence_after();
      const uint32_t panel = sm.panel_s(np), pts = pt0 + uint32_t(np) * wide::kPtTileBytes;
      mma_pv4_elect(tmem + wide::kTmO128 + 32u * uint32_t(np), desc_v_panel(panel, 1, 0),
                    desc_p(pts, 0), kIdPv128);
      mma_pv4_elect(tmem + wide::kTmO64 + 32u * uint32_t(np), desc_v_panel(panel, 3, 0),
                    desc_p(pts, 0), kIdPv64);
      tc_commit_elect_item(sm.bar(wide::kBO + np));
    }
    return;
  }
  // the QK issuer: QK(t) in tile order once the tile's panel landed (q_full waited above), then
  // s_full[t]
#pragma unroll 1
  for (int nq = 0; nq < nt; ++nq) {
    mbar_wait(sm.bar(wide::kBPanel + nq), 0u);
    tc_fence_after();
    const uint32_t panel = sm.panel_s(nq);
    mma_qk8_elect(tmem + wide::kTmS + 32u * uint32_t(nq), desc_k_panel(panel, 0),
                  desc_q(qt, C::kNCol, 0), kIdQk);
    tc_commit_elect_item(sm.bar(wide::kBS + nq));
  }
}

// ---- consumer warps 0..7: softmax of the group's tiles, then the merge ----
inline __device__ void consumer_wide(const ItemArgs &a, const Smem<wide::C> &sm, uint8_t *smem,
                                     uint32_t tmem, int warp, int lane) {
  using C = wide::C;
  mbar_wait(sm.bar(wide::kBHdr), 0u);
  const wide::Hdr hd = *reinterpret_cast<const wide::Hdr *>(smem + wide::kHdrOff);
  const int nt = hd.ntiles;
  if (nt <= 0)
    return;
  const int grp = warp >> 2, q = warp & 3;
  // ---- softmax of tiles grp, grp + 2 (lane = key 32 q + lane of the tile) ----
  {
    const int key = q * 32 + lane, e = key >> 4, r = key & 15;
    float *mcs = reinterpret_cast<float *>(smem + wide::kMcsOff) + warp * 32; // the warp's own row
    const uint32_t pt0 = smem_u32(smem + wide::kPtOff);
    for (int t = grp; t < nt; t += 2) {
      // the tile's reduction buffers: its four quarters' column maxima, then their column sums
      float *rmax =
          reinterpret_cast<float *>(smem + wide::kRedOff + uint32_t(t) * wide::kRedTileBytes);
      float *rsum = rmax + 128;
      const TileInfo &ti = *sm.info(t);
      const int blk = ti.blk[e];
      const int pos = blk * kBlockRows + r;
      const bool key_ok = blk >= 0 && pos <= hd.past + kTokPerReq - 1;
      mbar_wait(sm.bar(wide::kBS + t), 0u);
      tc_fence_after();
      // columns 0 .. kSoftCols - 1 of the tile's S^T rows (the head slots; the other columns hold
      // no head)
      float s[kSoftCols];
      {
        const uint32_t st = tmem_at(tmem + wide::kTmS + 32u * uint32_t(t), q, 0u);
        float s16[16];
        tmem_ld_x16(st, s16);
        wtmem_ld_x4(st + 16u, s[16], s[17], s[18], s[19]);
        tc_ld_wait();
#pragma unroll
        for (int i = 0; i < 16; ++i)
          s[i] = s16[i];
      }
      // the key's live columns: every head slot below a.heads when the key is selected and causal,
      // none otherwise (columns below kLayerMainHeads under the key's one predicate, the four past
      // them each against a.heads as well; the same values as the bit mask of the heads, with fewer
      // instructions per tile)
      const bool key_live = key_ok && pos <= hd.past + hd.tok;
      // every call of the layer kernel has a.heads = 16 + the tail heads >= kLayerMainHeads
      // (ia_tp7m_item_phase.cuh item_args), so the columns below kLayerMainHeads need no head test
#pragma unroll
      for (int i = 0; i < kLayerMainHeads; ++i)
        s[i] = key_live ? s[i] : -INFINITY;
#pragma unroll
      for (int i = kLayerMainHeads; i < kSoftCols; ++i)
        s[i] = key_live && i < a.heads ? s[i] : -INFINITY;
      {
        // the warp's column maxima (every lane holds all of them), lane 0 stores them
        float mx[kSoftCols];
#pragma unroll
        for (int i = 0; i < kSoftCols; ++i)
          mx[i] = wmax_redux(s[i]);
        if (lane == 0) {
          float4 *dst = reinterpret_cast<float4 *>(rmax + q * 32);
#pragma unroll
          for (int i = 0; i < kSoftCols / 4; ++i)
            dst[i] = make_float4(mx[4 * i], mx[4 * i + 1], mx[4 * i + 2], mx[4 * i + 3]);
        }
      }
      named_sync(kBarWg0 + grp, 128);
      const float m = lane < kSoftCols ? fmaxf(fmaxf(rmax[lane], rmax[32 + lane]),
                                               fmaxf(rmax[64 + lane], rmax[96 + lane]))
                                       : -INFINITY;
      const float mc = m == -INFINITY ? -INFINITY : __fmul_rn(m, a.c);
      // the column values mc to every lane through the warp's own row (the same values as 32
      // shuffles); a dead column's -inf as 0, so that a masked score (-inf) gives ex2(-inf - 0) =
      // +0 (ex2.approx.ftz.f32 of -inf), the whole-range kernel's p = 0 of a masked score, without
      // a per-element test (a live column's mc is finite and its unmasked scores are finite)
      mcs[lane] = mc == -INFINITY ? 0.f : mc;
      __syncwarp();
      // p of the head columns in FP32, the whole-range kernel's form: p = ex2.approx.ftz.f32 of
      // RN(RN(S c) - mc) (a live column's maximum: RN(m c) - mc = 0, p = 1), its E4M3 code from the
      // FP32 p (cvt.rn.satfinite.e4m3x2.f32); columns 0 .. 15 in p16, 16 .. 19 in p4 for the column
      // sums below
      float p16[16], p4[4];
      uint32_t w[8];
#pragma unroll
      for (int i = 0; i < kSoftCols; i += 2) {
        const float2 mm = *reinterpret_cast<const float2 *>(mcs + i);
        const float2 arg = fadd2_rn(fmul2_rn(make_float2(s[i], s[i + 1]), make_float2(a.c, a.c)),
                                    make_float2(-mm.x, -mm.y));
        const float p0 = tc_exp2(arg.x), p1 = tc_exp2(arg.y);
        if (i < 16) {
          p16[i] = p0;
          p16[i + 1] = p1;
        } else {
          p4[i - 16] = p0;
          p4[i - 15] = p1;
        }
        const uint32_t pair = e4m3x2_from_f32(p0, p1);
        if ((i & 2) == 0)
          w[i >> 2] = pair;
        else
          w[i >> 2] |= pair << 16;
      }
#pragma unroll
      for (int i = kSoftCols / 4; i < 8; ++i)
        w[i] = 0u; // the columns past kSoftCols: p = 0, code 0
      const uint32_t prow = pt0 + uint32_t(t) * wide::kPtTileBytes;
      sts_128(prow + pt_off(key, 0), make_uint4(w[0], w[1], w[2], w[3]));
      sts_128(prow + pt_off(key, 1), make_uint4(w[4], w[5], w[6], w[7]));
      // P^T of the tile to the issuer at once (its PV overlaps the column sums and the statistics
      // below)
      fence_proxy_async_smem(); // this thread's P^T rows before the PV MMAs
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(wide::kBPt + t));
      {
        // the column sums in FP32 of the FP32 p: columns 0 .. 15, then 16 .. 19
        const float l16 = wsum16(p16, lane), l4 = wsum4(p4, lane);
        if ((lane & 1) == 0)
          rsum[q * 32 + (lane >> 1)] = l16;
        if ((lane & 7) == 1)
          rsum[q * 32 + 16 + ((lane >> 4) & 1) * 2 + ((lane >> 3) & 1)] = l4;
      }
      // the tile's statistics to the merge: each warp arrives on p_full[t] (count 4) right after
      // its quarter's column sums (its column maxima were stored before the group's barrier above),
      // and the merge forms each column's l and mc from the four quarters itself. Each tile's
      // buffers are written once per call, so no barrier orders their reuse; a warp's next tile
      // does not wait for its group's column sums of this one.
      __syncwarp();
      if (lane == 0)
        mbar_arrive(sm.bar(wide::kBP + t));
    }
  }
  // ---- the merge of the item's tiles, max-first (the exact algebra of a sequential per-tile merge
  // of normalized tiles in another rounding order; the relation to the whole-range kernel:
  // ia_tp7m_item.cuh header): once every tile's statistics are in (p_full[t]), per column
  // (lane = column) the maximum M of the live tiles' mc, each tile's weight w_t = ex2(RN(mc_t - M))
  // (0 for a dead column of the tile) and W = sum over the tiles of RN(l_t w_t) in tile order; then
  // per dim acc = sum over the tiles in tile order of fma(w_t, O^T_t, acc) on the unnormalized PV
  // values (the merge of the tiles' bf16(O^T / l_t) with the coefficients of their
  // lse = mc + log2 l, without the per-tile reciprocal, logarithm and bf16 rounding); the column's
  // value acc / W and lse M + log2 W follow ----
  float2 *chain =
      reinterpret_cast<float2 *>(smem + wide::kChainOff + uint32_t(warp) * wide::kChainWarpBytes);
  float *wsh =
      reinterpret_cast<float *>(chain); // the warp's tile weights [tile][32] (in its chain area)
  float M = -INFINITY, W = 0.f;
  // the O^T rows d128 = 32 q + lane (M128: V dims 64 + d128) and d64 = 16 q + lane (lanes 0..15;
  // M64: V dims d64) of columns c0 .. c0 + 9
  const int c0 = wide::kMergeCols * grp;
  float ac[wide::kMergeCols], ac64[wide::kMergeCols];
#pragma unroll
  for (int i = 0; i < wide::kMergeCols; ++i)
    ac[i] = ac64[i] = 0.f;
  {
    float mct[wide::kTiles], lt[wide::kTiles];
#pragma unroll
    for (int t = 0; t < wide::kTiles; ++t) {
      mct[t] = -INFINITY;
      lt[t] = 0.f;
      if (t < nt) {
        mbar_wait(sm.bar(wide::kBP + t), 0u);
        // the tile's column statistics (lane = column) from its four warp quarters' maxima and
        // sums: the column max fmaxf(fmaxf(q0, q1), fmaxf(q2, q3)), mc = RN(m c), the column sum l
        // = ((q0 + q1) + q2) + q3 (the softmax group's own values of m and mc); a dead column (l <
        // 0.5) has l = 0 and mc = -inf; columns past kSoftCols (no head) are dead
        const float *rmax = reinterpret_cast<const float *>(smem + wide::kRedOff +
                                                            uint32_t(t) * wide::kRedTileBytes);
        const float *rsum = rmax + 128;
        const float m = lane < kSoftCols ? fmaxf(fmaxf(rmax[lane], rmax[32 + lane]),
                                                 fmaxf(rmax[64 + lane], rmax[96 + lane]))
                                         : -INFINITY;
        const float mc = m == -INFINITY ? -INFINITY : __fmul_rn(m, a.c);
        const float l =
            lane < kSoftCols
                ? __fadd_rn(__fadd_rn(__fadd_rn(rsum[lane], rsum[32 + lane]), rsum[64 + lane]),
                            rsum[96 + lane])
                : 0.f;
        const bool live = l >= 0.5f;
        mct[t] = live ? mc : -INFINITY;
        lt[t] = live ? l : 0.f;
        M = fmaxf(M, mct[t]);
      }
    }
    // The tile weights in FP32, the whole-range kernel's merge coefficient form: w_t =
    // ex2.approx.ftz.f32(RN(mc_t - M)), 1 for a tile at the maximum, 0 for a dead tile or column
    float wv[wide::kTiles];
#pragma unroll
    for (int t = 0; t < wide::kTiles; ++t)
      wv[t] = (t < nt && mct[t] != -INFINITY) ? (mct[t] == M ? 1.f : tc_exp2(__fsub_rn(mct[t], M)))
                                              : 0.f;
#pragma unroll
    for (int t = 0; t < wide::kTiles; ++t) {
      if (t < nt) {
        const float w = wv[t];
        wsh[t * 32 + lane] = w;
        W = __fadd_rn(W, __fmul_rn(lt[t], w));
      }
    }
  }
  // lane = column: the column's merged lse (stored by warp 0 only) and its W, shuffled to the
  // lanes that divide the column's values below. Both depend on the tiles' statistics only, so they
  // are formed here, before the waits for the tiles' PV MMAs below: log2f and the shuffles overlap
  // the last PV MMAs instead of following the accumulation
  const float lse_fin = warp == 0 ? merged_lse(M, W) : 0.f;
  float wc[wide::kMergeCols];
#pragma unroll
  for (int i = 0; i < wide::kMergeCols; ++i)
    wc[i] = __shfl_sync(0xffffffffu, W, c0 + i);
  __syncwarp(); // every lane's tile weights (wsh) before the other lanes' loads of them below
  // items of two or more tiles: tiles in pairs, both tiles' PV completions waited, their four TMEM
  // loads issued together behind one tcgen05.wait::ld, then the accumulation of the two tiles in
  // tile order (the same fma per element in the same order: bitwise the per-tile loop); a one-tile
  // item keeps its single step (three or four tiles, G = 4, and two-tile items, G = 8, B = 2, take
  // the pairs)
  const int step = nt > 1 ? 2 : 1;
  for (int t = 0; t < nt; t += step) {
    const bool two = step == 2 && t + 1 < nt;
    mbar_wait(sm.bar(wide::kBO + t), 0u);
    if (two)
      mbar_wait(sm.bar(wide::kBO + t + 1), 0u);
    tc_fence_after();
    float pv[2][wide::kMergeCols], pv64[2][wide::kMergeCols];
    wtmem_ld_x10(tmem_at(tmem + wide::kTmO128 + 32u * uint32_t(t), q, uint32_t(c0)), pv[0]);
    wtmem_ld_x10(tmem_at(tmem + wide::kTmO64 + 32u * uint32_t(t), q, uint32_t(c0)), pv64[0]);
    if (two) {
      wtmem_ld_x10(tmem_at(tmem + wide::kTmO128 + 32u * uint32_t(t + 1), q, uint32_t(c0)), pv[1]);
      wtmem_ld_x10(tmem_at(tmem + wide::kTmO64 + 32u * uint32_t(t + 1), q, uint32_t(c0)), pv64[1]);
    }
    tc_ld_wait();
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      if (k == 1 && !two)
        break;
      // the tile's weights of the warp's columns c0 .. c0 + 9 (c0 = 0 / 10: 8-B aligned vector
      // loads), a column pair's two weights per load; the f32x2 pairs are two adjacent columns'
      // dims (d128 of columns i, i + 1 with their weights, then their d64), the registers the
      // TMEM loads and the weight loads deliver as pairs: the same fma(w_t, O^T, acc) per
      // element, bit for bit
#pragma unroll
      for (int i = 0; i < wide::kMergeCols; i += 2) {
        const float2 ww = *reinterpret_cast<const float2 *>(wsh + (t + k) * 32 + c0 + i);
        const float2 r =
            ffma2_rn(ww, make_float2(pv[k][i], pv[k][i + 1]), make_float2(ac[i], ac[i + 1]));
        ac[i] = r.x;
        ac[i + 1] = r.y;
        const float2 r64 = ffma2_rn(ww, make_float2(pv64[k][i], pv64[k][i + 1]),
                                    make_float2(ac64[i], ac64[i + 1]));
        ac64[i] = r64.x;
        ac64[i + 1] = r64.y;
      }
    }
  }
  // the item's result: segment record g of the token, the BF16 O of the valid columns (and their
  // lse below). Per column c0 + i: div.rn(acc, W) of each of the warp's dims (merged_value, the
  // whole-range kernel's form), stored at the record's dim offsets: the M128 O^T rows (lane l: V
  // dim 64 + 32 q + l) as one warp store of 64 contiguous bytes, the M64 rows (lane l < 16: V dim
  // 16 q + l) as one of 32 bytes. Plain stores at normal L2 priority (no evict_first policy: the
  // record is read by the token's merger shortly after, while the item-time weight prefetches and
  // the K boxes stream evict_first lines through L2)
  static_assert((arena::kAttnRecPerHead * 16) % 256 == 0 && arena::kPvIn % 256 == 0 &&
                    kSegLseOff == uint32_t(kVDim) * sizeof(uint16_t),
                "the warp's O row stores: whole 64-B / 32-B aligned runs of the record slot");
#pragma unroll
  for (int i = 0; i < wide::kMergeCols; ++i) {
    const int col = c0 + i;
    if (col_valid<C>(col, a.heads)) {
      uint16_t *o = seg_o_at<C>(a, hd.unit, hd.g, col);
      o[64 + 32 * q + lane] = f32_to_bf16_bits(merged_value(ac[i], wc[i]));
      if (lane < 16)
        o[16 * q + lane] = f32_to_bf16_bits(merged_value(ac64[i], wc[i]));
    }
  }
  if (warp == 0 && col_valid<C>(lane, a.heads)) {
    st_lse_sector(seg_lse_at<C>(a, hd.unit, hd.g, lane), lse_fin); // the whole sector
    st_lse_tab_seg<C>(a, hd.unit, hd.g, lane, lse_fin); // the head slot's lse table word g
  }
  // the consumer barrier orders every consumer thread's record stores before thread 0's arrival
  // (dedicated_merge, every N of this instance: a red.release, which publishes them)
  tc_fence_before();
  consumer_sync();
  if (warp == 0 && lane == 0) {
    if (::m3ia::tp7m_policy::kDedicatedMergeAll ||
        ::m3ia::tp7m_policy::dedicated_merge(a.n_tokens)) { // always
      // G = 8 / 4: a release without a returned value (the token's merger CTA polls the word): the
      // CTA leaves the item phase without the atomic's round trip
      red_release_gpu_add(a.seg_cnt + hd.unit, 1u);
    }
  }
}

// Q^T of the CTA's item built by the 256 consumer threads as the item phase starts (the TMA gather
// path), not by the producer warps. The consumers start it after kBarJoin, whose producer arrivals
// follow the CTA's TMA box issue (join_arrive). One Q8 record (8 dims) per (head, lane), each
// thread's records (three at most) loaded together, each re-polled until its tag is its arena's
// epoch; the stores fenced to the async proxy, then q_full (count kConsumerThreads). The Q^T buffer
// was zeroed by the setup threads before named barrier kBarJoin (the padding rows stay zero; the
// consumers pass kBarJoin before these stores). Liveness: the records come from the call's QKFIN
// tasks, which wait for PROJ lines only (this CTA's own QKFIN tasks, if any, precede in the
// consumers' program order).
inline __device__ void consumer_qt(const ItemArgs &a, const Smem<wide::C> &sm, int unit, int t) {
  using C = wide::C;
  const uint32_t qt = sm.qt_s(0);
  constexpr int kQIters = (kHeadsMax * 32 + kConsumerThreads - 1) / kConsumerThreads; // 3
  static_assert(kQIters <= 32, "pending mask");
  uint64_t qlo[kQIters], qhi[kQIters];
  uint32_t pending = 0u;
  const auto q8_rec = [&](int h, int l) -> const uint8_t * {
    const bool tl = h >= kLayerMainHeads;
    return (tl ? a.arena_tail : a.arena_main) +
           arena::qag_off(unit, a.head_base + (tl ? h - kLayerMainHeads : h), l);
  };
#pragma unroll
  for (int i = 0; i < kQIters; ++i) {
    const int idx = t + i * kConsumerThreads, h = idx >> 5, l = idx & 31;
    qlo[i] = 0u;
    qhi[i] = 0u;
    if (idx < kHeadsMax * 32 && h < a.heads) {
      ld_rec_gpu(q8_rec(h, l), qlo[i], qhi[i]);
      pending |= 1u << i;
    }
  }
  while (pending != 0u) {
#pragma unroll
    for (int i = 0; i < kQIters; ++i) {
      if ((pending >> i) & 1u) {
        const int idx = t + i * kConsumerThreads, h = idx >> 5, l = idx & 31;
        const uint32_t tag = h >= kLayerMainHeads ? a.tail_epoch : a.epoch;
        if (uint32_t(qhi[i] >> 32) == tag) {
          sts_64(qt + qt_off(h, C::kNCol, l >> 1) + 8u * uint32_t(l & 1),
                 make_uint2(uint32_t(qlo[i]), uint32_t(qlo[i] >> 32)));
          pending &= ~(1u << i);
        } else {
          ld_rec_gpu(q8_rec(h, l), qlo[i], qhi[i]);
        }
      }
    }
  }
  fence_proxy_async_smem();
  mbar_arrive(sm.bar(wide::kBQ));
}

// One CTA's item roles (every thread); the caller provides a CTA-wide barrier after this returns on
// every thread.
inline __device__ void item_wide_cta(const ItemArgs &a, uint8_t *smem, uint8_t *ring, uint32_t tmem,
                                     int cta, int tid, const uint8_t *wo, int wo_np,
                                     uint32_t wo_bytes, ::m3ia::tp7m::ItemPlanEarly &ep) {
  const Smem<wide::C> sm{smem, ring};
  const int warp = tid >> 5, lane = tid & 31;
  if (warp < kConsumerWarps) {
    const int k_item = ::m3ia::tp7m_policy::item_position_n(cta, a.n_tokens);
    if (a.k_tmap != nullptr && k_item < a.n_tokens * a.G)
      consumer_qt(a, sm, k_item / a.G, tid);
    consumer_wide(a, sm, smem, tmem, warp, lane);
  } else if (warp < 11) {
    producer_wide(a, sm, smem, cta, tid - kConsumerThreads, wo, wo_np, wo_bytes, ep);
    if (warp ==
        kConsumerWarps + 1) { // producer warp 9 (after its TMA boxes): the PV issuer, whole warp
      __syncwarp();
      issuer_wide(sm, smem, tmem, 1);
    }
  } else {
    // every third TMA box of the item (warps 8 .. 9 the others, producer_wide), after the header;
    // the warp reconverges before its QK role (the MMA groups' elect.sync over the full mask)
    issue_boxes_tail(a, sm, smem, lane);
    wide::join_arrive(); // the kBarJoin arrival after warp 11's boxes (and its __syncwarp)
    issuer_wide(sm, smem, tmem,
                0); // the QK issuer, whole warp (one elected lane issues the MMAs and commits)
  }
  __syncwarp();
}

// The setup threads (warps 8..11, t = 0..127): t < 26 one barrier each, t = 26 the deferred-merge
// flag; every thread zeroes Q^T buffer 0 (the Q8 records overwrite the valid rows, the padding rows
// stay zero), fenced to the async proxy. split: the TMA gather (q_full: the kConsumerThreads
// consumer threads build Q^T; panel_full: the tile warp's kTileThreadsSplit threads).
inline __device__ void item_setup_wide(uint8_t *smem, int t, int nthreads, bool split) {
  using C = wide::C;
  const Smem<C> sm{smem, nullptr};
  // one barrier per setup thread t < kBarCount, each fencing its own initialization; the
  // deferred-merge flag by thread kBarCount; every one before the setup threads' named barrier
  static_assert(wide::kBarCount < kBlock - kConsumerThreads && wide::kBPanel == 0 &&
                    wide::kBTma == 4 && wide::kBQ == 8 && wide::kBS == 9 && wide::kBP == 13 &&
                    wide::kBO == 17 && wide::kBHdr == 21 && wide::kBPt == 22 &&
                    wide::kBarCount == 26,
                "wide item barrier map: panel_full[4] tma[4] q_full s_full[4] p_full[4] o_full[4] "
                "header pt_full[4]");
  if (t < wide::kBarCount) {
    const int i = t;
    const uint32_t count =
        i < wide::kBTma  ? uint32_t(split ? wide::kTileThreadsSplit : kProdThreads) // panel_full
        : i == wide::kBQ ? uint32_t(split ? kConsumerThreads : kProdThreads)        // q_full
        : (i >= wide::kBP && i < wide::kBP + 4) || i >= wide::kBPt
            ? 4u  // p_full, pt_full
            : 1u; // tma, s_full, o_full, header
    mbar_init(sm.bar(i), count);
    mbar_fence_init();
  } else if (t == wide::kBarCount) {
    sm.flags()[kDeferredMergeFlag] = -1;
  }
  uint8_t *qt = smem + C::kQtOff;
  for (int idx = t; idx < C::kNCol * 16; idx += nthreads)
    *reinterpret_cast<uint4 *>(qt + qt_off(idx >> 4, C::kNCol, idx & 15)) =
        make_uint4(0u, 0u, 0u, 0u);
  fence_proxy_async_smem();
}

} // namespace tp7m
} // namespace attn
} // namespace m3ia
