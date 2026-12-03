#pragma once
// DCP8 sparse attention items and COMBINE (included at the end of ia_attn_ops.cuh).
//
// The layer's block selection is global and identical on every rank. Each rank reads its own view
// of it from the arena's selection records (arena::kSelRec, written by the layer's index phase):
// per token the count of selected blocks owned by every rank and this rank's ascending local block
// slots j (block b = 8 j + rank lives on rank b % 8 at local slot j). A rank runs one item per
// (token t, local split s, head group g): the blocks [8 s, 8 s + 8) of its local selection of t
// against the 16 query heads of rank g (g's Q8 rows from the Q all-gather inbox). The item is the
// TP16 split computation with H = 16 (one full M16 tile): QK over 128 keys, per-head softmax with
// E4M3 P relative to the split maximum, PV, BF16 split output x 1 / l and the split LSE. Its
// records go to rank g's PV inbox at the token's global split slot (sum over the lower ranks of
// their local split counts, plus s); rank g's COMBINE merges all slots of the token.
// TP8 attention keeps the same virtual key partitions and merge order, but each rank computes
// only its own head group against the replicated cache. Its Q and PV records stay on this GPU.
namespace m3ia {
namespace attn {

__device__ __forceinline__ void ld_attention_rec(const void *p, uint64_t &lo, uint64_t &hi) {
  if constexpr (kAttentionTp8)
    ld_rec_gpu(p, lo, hi);
  else
    ld_rec(p, lo, hi);
}

template <bool Replicated> struct AttentionPartitions {
  __device__ __forceinline__ void set_split(int, int, int, int, int) {}
  __device__ __forceinline__ uint32_t split(int, int) const { return 0u; }
};
template <> struct AttentionPartitions<true> {
  uint16_t split_meta[kQ][arena::kMaxGlobalSplits];
  __device__ __forceinline__ void set_split(int t, int s, int first, int owner, int valid) {
    split_meta[t][s] = uint16_t(uint32_t(first) | (uint32_t(owner) << 8) | (uint32_t(valid) << 11));
  }
  __device__ __forceinline__ uint32_t split(int t, int s) const { return split_meta[t][s]; }
};

// Per-CTA ATTN plan. Only the replicated-cache variant stores the key-partition counts.
struct AttnPlan : AttentionPartitions<kAttentionTp8> {
  int nloc[kQ];    // selected blocks of token t owned by this rank
  int pre[kQ + 1]; // item prefix: items of tokens < t (kHeadGroups items per local split)
  int base[kQ];    // this rank's first global split slot of token t
  int stot[kQ];    // global split slots of token t (COMBINE)
  int nsel[kQ];    // selected blocks of token t (all ranks)
  // this rank's selected local block slots of token t, ascending (nloc[t] valid; 22 six-slot
  // records)
  uint16_t lids[kQ][(arena::kSelRecPerTok - 1) * arena::kSelRecSlots];
  // TP attention has no rank-local block count or split base. Reuse those two
  // words for the eight partition counts, keeping the plan within 3 KiB of static smem.
  __device__ __forceinline__ void set_partition_counts(int t, uint64_t value) {
    nloc[t] = int(uint32_t(value));
    base[t] = int(uint32_t(value >> 32));
  }
  __device__ __forceinline__ uint64_t partition_counts(int t) const {
    return uint64_t(uint32_t(nloc[t])) | (uint64_t(uint32_t(base[t])) << 32);
  }
};
static_assert(kAttentionTp8 || sizeof(AttnPlan) == 2276,
              "the DCP plan keeps its shared-memory layout");
static_assert(!kAttentionTp8 || sizeof(AttnPlan) == 2660, "the TP plan adds only 384 bytes");
static_assert((arena::kSelRecPerTok - 1) * arena::kSelRecSlots >= kTopK,
              "the slot lists hold 128 local slots");

// Selection record rec of token t: counts (rec 0) or six local slots (rec 1..22), word 3 = epoch.
__device__ __forceinline__ void selrec_wait(const uint8_t *arena, uint32_t epoch, int t, int rec,
                                            uint64_t &lo, uint64_t &hi) {
  const uint8_t *p = arena + arena::selrec_off(t, rec);
  ld_rec_gpu(p, lo, hi);
  while (uint32_t(hi >> 32) != epoch)
    ld_rec_gpu(p, lo, hi);
}

// One warp builds the plan counts at entry (lanes 0..7 = tokens) from the selection records.
__device__ __forceinline__ void attn_plan_build(const MegaArgs &a, const uint8_t *arena,
                                                uint32_t epoch, AttnPlan &pl, int lane) {
  int nloc = 0, base = 0, stot = 0, nsel = 0;
  if (lane < kQ) {
    int n[kWorld];
    uint64_t lo, hi;
    selrec_wait(arena, epoch, lane, 0, lo, hi);
    if constexpr (kAttentionTp8)
      pl.set_partition_counts(lane, lo);
#pragma unroll
    for (int r = 0; r < kWorld; ++r)
      n[r] = int((lo >> (8 * r)) & 0xffu);
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const int sp = (n[r] + kBlocksPerSplit - 1) / kBlocksPerSplit;
      if (r < a.rank)
        base += sp;
      if (r == a.rank)
        nloc = n[r];
      stot += sp;
      nsel += n[r];
    }
    if constexpr (kAttentionTp8) {
      int first = 0, s = 0;
#pragma unroll
      for (int r = 0; r < kWorld; ++r) {
        for (int j = 0; j < n[r]; j += kBlocksPerSplit)
          pl.set_split(lane, s++, first + j, r, min(kBlocksPerSplit, n[r] - j));
        first += n[r];
      }
      nloc = nsel;
      base = 0;
    }
  }
  const int items =
      kAttentionTp8 ? stot : ((nloc + kBlocksPerSplit - 1) / kBlocksPerSplit) * kHeadGroups;
  int incl = items;
#pragma unroll
  for (int o = 1; o < kQ; o <<= 1) {
    const int v = __shfl_up_sync(0xffffffffu, incl, o);
    if (lane >= o)
      incl += v;
  }
  if (lane < kQ) {
    if constexpr (!kAttentionTp8) {
      pl.nloc[lane] = nloc;
      pl.base[lane] = base;
    }
    pl.stot[lane] = stot;
    pl.nsel[lane] = nsel;
    pl.pre[lane + 1] = incl;
  }
  if (lane == 0)
    pl.pre[0] = 0;
}
// The local slot lists of tokens 2 pw, 2 pw + 1 (producer warp pw): one record per lane from
// kSelRec. Published to the consumers by named barrier 3 before ATTN.
__device__ __forceinline__ void attn_lids_build(const uint8_t *arena, uint32_t epoch, AttnPlan &pl,
                                                int pw, int lane) {
  static_assert(kQ == 2 * kProducerWarps, "two tokens per producer warp");
  static_assert(arena::kSelRecPerTok - 1 <= 32 && arena::kSelRecSlots == 6,
                "one slot record per lane");
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const int t = 2 * pw + i;
    if (lane < arena::kSelRecPerTok - 1) {
      uint64_t lo, hi;
      selrec_wait(arena, epoch, t, 1 + lane, lo, hi);
      uint32_t *dst = reinterpret_cast<uint32_t *>(&pl.lids[t][arena::kSelRecSlots * lane]);
      dst[0] = uint32_t(lo);
      dst[1] = uint32_t(lo >> 32);
      dst[2] = uint32_t(hi);
    }
  }
}
// KV prefetch: the producer threads of the CTAs kOprojCtas .. kIdxQueueBase - 1 (no OPROJ part)
// prefetch this rank's selected cache blocks into L2 at entry (one (token, slot) per thread), so
// the ATTN gathers hit L2.
__device__ __forceinline__ void kv_prefetch_selected_dcp8(const MegaArgs &a, const AttnPlan &pl,
                                                          int cta, int ptid) {
  if (cta < kOprojCtas || cta >= kIdxQueueBase)
    return;
  constexpr int kWorkers = (kIdxQueueBase - kOprojCtas) * kProducerThreads;
  static_assert(kWorkers >= kQ * kTopK, "one selected block per prefetching producer thread");
  const int i = (cta - kOprojCtas) * kProducerThreads + ptid;
  if (i >= kQ * kTopK)
    return;
  const int t = i / kTopK, j = i - t * kTopK;
  if (j >= (kAttentionTp8 ? pl.nsel[t] : pl.nloc[t]))
    return;
  const int P = past_of(a);
  int owner = a.rank;
  if constexpr (kAttentionTp8) {
    int before = 0;
#pragma unroll
    for (int r = 0; r < kWorld; ++r) {
      const int nr = int((pl.partition_counts(t) >> (8 * r)) & 0xffu);
      if (j >= before && j < before + nr)
        owner = r;
      before += nr;
    }
  }
  const int block = int(pl.lids[t][j]) * kWorld + owner;
  const int slot = attention_cache_slot(block);
  const int hist = min(max(P - block * kBlockTokens, 0), kBlockTokens);
  if (hist > 0)
    prefetch_l2_bulk(a.cache + size_t(slot) * kBlockTokens * kD, uint32_t(hist) * kD);
}
// Block id of panel p of local split s of token t on rank rank (-1 = pad): b = kWorld x slot +
// rank.
__device__ __forceinline__ int split_block(const AttnPlan &pl, int rank, int t, int s, int p) {
  if constexpr (kAttentionTp8) {
    const uint32_t meta = pl.split(t, s);
    const int first = int(meta & 0xffu), owner = int((meta >> 8) & 7u);
    return p < int((meta >> 11) & 15u) ? int(pl.lids[t][first + p]) * kWorld + owner : -1;
  }
  const int i = kBlocksPerSplit * s + p;
  return i < pl.nloc[t] ? int(pl.lids[t][i]) * kWorld + rank : -1;
}

__device__ __forceinline__ int attn_items(const AttnPlan &pl) { return pl.pre[kQ]; }
// Item position k (CTA k % kAttnItemCtas runs it, in item round k / kAttnItemCtas) -> (token, local
// split, head group). The rank's n items are (token, split) blocks of kHeadGroups items, one per
// head group, token-major: item i = 8 b + g for block b. A rank with n > kAttnItemCtas runs its
// last R = n - kAttnItemCtas positions in a second item round on CTAs 0 .. R - 1; when R <= the
// block count, those positions take the rank's OWN head group's items (g == rank) of its last R
// blocks: their Q records are written by this rank's QKFIN (no NVLink hop before them, so the CTA's
// next-item record prefetch during its first item finds them complete) and their PV records go to
// this rank's own COMBINE (a local store instead of the NVLink hop after the second round, which
// the late tokens' COMBINE and so every OPROJ waited for). Positions before: the first blocks in
// their order, then the last R blocks' other-group items (7 per block, head group ascending without
// the rank's). Otherwise (no second round, or R > the block count) the identity order. A bijection
// of [0, n): every item runs exactly once, on the same data, into the same PV slot; only which CTA
// / round runs it changes.
__device__ __forceinline__ int attn_item_decode(const AttnPlan &pl, int rank, int k, int &s,
                                                int &g) {
  if constexpr (kAttentionTp8) {
    int t = 0;
#pragma unroll
    for (int u = 1; u < kQ; ++u)
      t += int(k >= pl.pre[u]);
    s = k - pl.pre[t];
    g = rank;
    return t;
  }
  constexpr int kOther = kHeadGroups - 1;
  const int n = pl.pre[kQ], blocks = n / kHeadGroups;
  const int rr = n > kAttnItemCtas ? n - kAttnItemCtas : 0;
  const int m = rr <= blocks ? rr : 0;      // own-group items moved to the last positions
  const int f = (blocks - m) * kHeadGroups; // positions [0, f): items [0, f) in order
  int i;
  if (k < f) {
    i = k;
  } else if (k < n - m) {
    const int q = k - f, b = blocks - m + q / kOther, j = q - (q / kOther) * kOther;
    i = b * kHeadGroups + (j < rank ? j : j + 1);
  } else {
    i = (blocks - m + (k - (n - m))) * kHeadGroups + rank;
  }
  int t = 0;
#pragma unroll
  for (int u = 1; u < kQ; ++u)
    t += int(i >= pl.pre[u]);
  const int r = i - pl.pre[t];
  s = r / kHeadGroups;
  g = r - s * kHeadGroups;
  return t;
}
static_assert(kHeadGroups == kWorld && kWorld == 8,
              "one own-group item per (token, split) block of eight");

// Producer side of one item at ring index item: one ring slot of 8 KV panels of local split s of
// token t (history rows from the local cache, the rest from the zero panel). The block ids come
// from the plan (no per-item scan).
__device__ __forceinline__ void produce_attn_item(const MegaArgs &a, Producer &prod,
                                                  const uint8_t *arena, const AttnPlan &pl, int t,
                                                  int s, uint32_t item) {
  const int ptid = prod.ptid, pwarp = ptid >> 5, lane = ptid & 31;
  const int P = past_of(a);
  const uint32_t slot = item & (kRingSlots - 1);
  mbar_wait(prod.ring.empty_s + slot * 8, ((item >> 2) & 1u) ^ 1u);
  const uint32_t full = prod.ring.full_s + slot * 8;
  const uint32_t dst0 = prod.ring.ring_s + slot * kRingSlotBytes;
  if (ptid == 0)
    mbar_arrive_expect_tx(full, uint32_t(kBlocksPerSplit) * kBlockTokens * kD);
  __syncwarp();
  if (lane < 2) {
    const int p = 2 * pwarp + lane, blk = split_block(pl, a.rank, t, s, p);
    const int hist = blk < 0 ? 0 : min(max(P - blk * kBlockTokens, 0), kBlockTokens);
    const uint32_t dst = dst0 + uint32_t(p) * kKvPanelStride;
    if (hist > 0)
      bulk_g2s_hint(dst, a.cache + size_t(attention_cache_slot(blk)) * kBlockTokens * kD,
                    uint32_t(hist) * kD, full, prod.policy);
    if (hist < kBlockTokens)
      bulk_g2s_hint(dst + uint32_t(hist) * kD, arena + arena::kZeroPanel,
                    uint32_t(kBlockTokens - hist) * kD, full, prod.policy);
  }
  __syncwarp();
  if (ptid != 0 && lane == 0)
    mbar_arrive(full);
}

// PV of one item into rank g's PV inbox (system-scope records: the inbox may be remote). The P
// operand comes from the f16 P image (p16_s, unpacked once by the softmax); each warp unpacks only
// its own 16 value columns of V.
__device__ __forceinline__ void pv16_compute_store(uint32_t kv_s, uint32_t p16_s,
                                                   const float *stat_s, uint8_t *prec,
                                                   int global_warp, int lane, uint32_t epoch) {
  float o[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int ks = 0; ks < 4; ++ks) {
    const uint32_t pa = p16_s + uint32_t(ks) * 1024u + uint32_t(lane) * 16u;
    const uint4 a_lo = lds_128(pa), a_hi = lds_128(pa + 512u);
    const uint32_t vrow =
        kv_s + uint32_t(lane & 7) * kKvPanelStride + uint32_t(4 * ks + (lane >> 3)) * kD + kR;
    const uint32_t panel = vrow + uint32_t(global_warp * 2) * 8u;
    const uint4 b = ldsm_32x16_trans_b8(panel);
    qmma_f16a(o[0], a_lo, a_hi, b.x, b.z);
    qmma_f16a(o[1], a_lo, a_hi, b.y, b.w);
  }
  const int g8 = lane >> 2;
  const float inv_lo = stat_s[g8], inv_hi = stat_s[g8 + 8];
  const uint32_t rec = uint32_t(global_warp * 4 + (lane & 3)) * 16u;
  // the records in their arena order into the item's smem stage (stored to the PV inbox after
  // barrier 13)
  const uint32_t stage_s = smem_u32(prec);
  sts_128(stage_s + uint32_t(g8) * (arena::kAttnRecPerHead * 16) + rec,
          make_uint4(pack_bf16x2(__fmul_rn(o[0][0], inv_lo), __fmul_rn(o[0][1], inv_lo)),
                     pack_bf16x2(__fmul_rn(o[1][0], inv_lo), __fmul_rn(o[1][1], inv_lo)),
                     __float_as_uint(stat_s[kAStatLse + g8]), epoch));
  sts_128(stage_s + uint32_t(g8 + 8) * (arena::kAttnRecPerHead * 16) + rec,
          make_uint4(pack_bf16x2(__fmul_rn(o[0][2], inv_hi), __fmul_rn(o[0][3], inv_hi)),
                     pack_bf16x2(__fmul_rn(o[1][2], inv_hi), __fmul_rn(o[1][3], inv_hi)),
                     __float_as_uint(stat_s[kAStatLse + g8 + 8]), epoch));
}

// Producer warps' share of one item after the producer issue: the PV of value dims 128..191
// (warps 8..11).
__device__ __forceinline__ void produce_pv_item(const MegaArgs &a, Producer &prod, uint8_t *smem,
                                                int t, int g, int gslot, int lane, int pwarp,
                                                uint32_t epoch, uint32_t item) {
  const uint32_t slot = item & (kRingSlots - 1);
  mbar_wait(prod.ring.full_s + slot * 8u, (item >> 2) & 1u);
  const uint32_t kv_s = prod.ring.ring_s + slot * kRingSlotBytes;
  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  pv16_compute_store(kv_s, smem_u32(smem + kAP16Off),
                     reinterpret_cast<const float *>(smem + kAStatsOff), smem + kAPvStageOff,
                     kConsumerWarps + pwarp, lane, epoch);
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");
}

// Does local split s of token t hold a position >= P (the step's own rows, injected from the K8
// records)?
__device__ __forceinline__ bool split_needk(const AttnPlan &pl, int rank, int t, int s, int P) {
  bool needk = false;
#pragma unroll
  for (int p = 0; p < kBlocksPerSplit; ++p) {
    const int b = split_block(pl, rank, t, s, p);
    needk = needk || (b >= 0 && b * kBlockTokens + kBlockTokens - 1 >= P);
  }
  return needk;
}

// Consumer side of one item.
// pre: the item's ordinal on this CTA; for pre >= 1 its Q8 (and K8) records were bulk-copied into
// the prefetch window during the CTA's previous item (phase pre of g_xq_bar[kAPreBar]). next: -1,
// or the CTA's next item packed as token | head group << 3 | (its split holds the step's rows) <<
// 6, whose records this item prefetches.
__device__ __forceinline__ void op_attn_item(const MegaArgs &a, Consumer &cons, uint8_t *smem,
                                             uint8_t *arena, uint32_t epoch, int t, int s, int g,
                                             int gslot, int tid, int lane, int warp,
                                             const AttnPlan &pl, int pre, int next,
                                             uint64_t *xq_bars) {
  float *score = reinterpret_cast<float *>(smem + kAScoreOff);
  float *stat_s = reinterpret_cast<float *>(smem + kAStatsOff);
  const uint32_t q16_s = smem_u32(smem + kAQ16Off);
  const uint32_t p16_s = smem_u32(smem + kAP16Off);
  // Q8 rows of the 16 heads of group g (two records per consumer thread) and the step's K8 row of
  // token tid / 32.
  static_assert(kMaxHeads * 32 == 2 * kConsumerThreads && kQ * 32 <= kConsumerThreads,
                "two Q8 records and one K-row record per consumer thread");
  const int P = past_of(a);
  int ids[kBlocksPerSplit];
#pragma unroll
  for (int p = 0; p < kBlocksPerSplit; ++p)
    ids[p] = split_block(pl, a.rank, t, s, p);
  const bool needk = split_needk(pl, a.rank, t, s, P);
  const int gh0 = head_base_of_rank(g);
  const uint8_t *qa0 = arena + arena::qag_off(t, gh0 + (tid >> 5), lane);
  const uint8_t *qa1 = arena + arena::qag_off(t, gh0 + ((tid + kConsumerThreads) >> 5), lane);
  const uint8_t *ka = arena + arena::k8_rec_off(tid >> 5, lane);
  // the step's K8 rows only for a split that holds a position >= P (no other item reads them)
  const bool vk = needk && tid < (t + 1) * 32;
  uint64_t lo0 = 0, hi0 = 0, lo1 = 0, hi1 = 0, klo = 0, khi = 0;
  if (pre >= 1) {
    // the copies taken during the previous item (records 16 tid and 16 (tid + 256) of the group's
    // contiguous 8 KiB, record 16 tid of the 4 KiB K8 block); a record still behind its epoch there
    // is re-read from the arena by the loop below, exactly as a direct read
    mbar_wait(smem_u32(xq_bars + kAPreBar), uint32_t(pre) & 1u);
    const uint32_t qp = smem_u32(smem + kAQPreOff) + uint32_t(tid) * 16u;
    const uint4 r0 = lds_128(qp), r1 = lds_128(qp + uint32_t(kConsumerThreads) * 16u);
    lo0 = uint64_t(r0.x) | (uint64_t(r0.y) << 32);
    hi0 = uint64_t(r0.z) | (uint64_t(r0.w) << 32);
    lo1 = uint64_t(r1.x) | (uint64_t(r1.y) << 32);
    hi1 = uint64_t(r1.z) | (uint64_t(r1.w) << 32);
    if (vk) {
      const uint4 rk = lds_128(smem_u32(smem + kAK8PreOff) + uint32_t(tid) * 16u);
      klo = uint64_t(rk.x) | (uint64_t(rk.y) << 32);
      khi = uint64_t(rk.z) | (uint64_t(rk.w) << 32);
    }
  } else {
    ld_attention_rec(qa0, lo0, hi0);
    ld_attention_rec(qa1, lo1, hi1);
    if (vk)
      ld_rec_gpu(ka, klo, khi);
  }
  for (;;) {
    const bool m0 = uint32_t(hi0 >> 32) != epoch, m1 = uint32_t(hi1 >> 32) != epoch,
               mk = vk && uint32_t(khi >> 32) != epoch;
    if (!(m0 || m1 || mk))
      break;
    if (m0)
      ld_attention_rec(qa0, lo0, hi0);
    if (m1)
      ld_attention_rec(qa1, lo1, hi1);
    if (mk)
      ld_rec_gpu(ka, klo, khi);
  }
  // The f16 Q image: this thread holds dims 8 lane .. 8 lane + 7 of rows warp (lo0) and warp + 8
  // (lo1) = dim group lane >> 2, k16 half (lane & 3) >> 1, fragment lanes 4 warp + 2 (lane & 1) +
  // {0, 1} (one per 4-byte word); the chunk of a fragment lane holds {row warp k 4c + 0, 1; row
  // warp + 8 k 4c + 0, 1; row warp 4c + 2, 3; row warp + 8 4c + 2, 3}: two 16-B stores per thread.
  {
    static_assert(kConsumerWarps == 8 && kMaxHeads == 16,
                  "two Q rows (warp, warp + 8) per consumer thread");
    // the thread's words w = 0 / 1 hold k 8 c + 4 w .. + 3 of the group (c = lane & 3): fragment
    // lane 4 warp + ((2 c + w) & 3), registers 0 / 1 for k < 16 (c < 2) and 2 / 3 for k >= 16;
    // the low byte pair of a word is the first HMMA's image (half 0), the high pair the second's
    // (half 1)
    const uint32_t grp = q16_s + uint32_t(lane >> 2) * 1024u;
    const uint32_t words[2][2] = {{uint32_t(lo0), uint32_t(lo0 >> 32)},
                                  {uint32_t(lo1), uint32_t(lo1 >> 32)}};
#pragma unroll
    for (int w = 0; w < 2; ++w) {
      const uint32_t chunk = grp + uint32_t(warp * 4 + ((2 * (lane & 3) + w) & 3)) * 16u +
                             uint32_t((lane & 3) >> 1) * 8u;
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        sts_u32(chunk + uint32_t(r) * 4u, f16x2_from_e4m3x2(words[r][w]));
        sts_u32(chunk + 512u + uint32_t(r) * 4u, f16x2_from_e4m3x2(words[r][w] >> 16));
      }
    }
  }
  const uint2 kq = make_uint2(uint32_t(klo), uint32_t(klo >> 32));
  const int kj = vk ? (tid >> 5) : -1;
  consumer_sync(); // every Q row is in place before any warp reads its fragments
  if (next >= 0 && tid == 0) {
    // Next-item record prefetch: every consumer read this item's window before the barrier above;
    // the copies of the next item's Q8 records (and K8 records when its split holds the step's
    // rows) land during this item's QK, softmax and PV. Barrier + fence.proxy.async order those
    // generic reads before the async-proxy writes.
    const uint32_t bar = smem_u32(xq_bars + kAPreBar);
    const bool next_k = (next >> 6) != 0;
    fence_proxy_async();
    mbar_arrive_expect_tx(bar, kAQPreBytes + (next_k ? kAK8PreBytes : 0u));
    bulk_g2s(smem_u32(smem + kAQPreOff),
             arena + arena::qag_off(next & 7, head_base_of_rank((next >> 3) & 7), 0), kAQPreBytes,
             bar);
    if (next_k)
      bulk_g2s(smem_u32(smem + kAK8PreOff), arena + arena::k8_rec_off(0, 0), kAK8PreBytes, bar);
  }

  const uint32_t item0 = cons.item;
  uint4 aq[kD / 32][2];
#pragma unroll
  for (int gg = 0; gg < kD / 32; ++gg) {
    aq[gg][0] = lds_128(q16_s + uint32_t(gg) * 1024u + uint32_t(lane) * 16u);
    aq[gg][1] = lds_128(q16_s + uint32_t(gg) * 1024u + 512u + uint32_t(lane) * 16u);
  }
  const uint32_t kv_s = cons.acquire();
  cons.skip_release();
  if (needk) {
    if (kj >= 0) {
#pragma unroll
      for (int p = 0; p < kBlocksPerSplit; ++p) {
        const int b = ids[p];
        const int r = P + kj - (b < 0 ? 0 : b) * kBlockTokens;
        if (b >= 0 && r >= 0 && r < kBlockTokens)
          sts_64(kv_s + uint32_t(p) * kKvPanelStride + uint32_t(r) * kD + uint32_t(lane) * 8u, kq);
      }
    }
    consumer_sync();
  }
  const uint32_t krow0 = kv_s + uint32_t(lane >> 2) * kKvPanelStride + uint32_t(2 * warp) * kD +
                         uint32_t(lane & 3) * 4;
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
#pragma unroll
  for (int gg = 0; gg < kD / 32; ++gg) {
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const uint32_t addr = krow0 + uint32_t(nt) * kD + gg * 32;
      const uint32_t b0 = lds_u32(addr), b1 = lds_u32(addr + 16);
      qmma_f16a(acc[nt], aq[gg][0], aq[gg][1], b0, b1);
    }
  }
  const int g8 = lane >> 2, t2 = (lane & 3) * 2;
#pragma unroll
  for (int nt = 0; nt < 2; ++nt) {
    const int key = warp * 16 + nt * 8 + t2;
    const int quad = key >> 2, in_quad = key & 3;
    float *lo = score + quad * kAScoreKeyStride + 4 * g8 + in_quad;
    lo[0] = acc[nt][0];
    lo[1] = acc[nt][1];
    float *hi = lo + 4 * 8;
    hi[0] = acc[nt][2];
    hi[1] = acc[nt][3];
  }
  consumer_sync();
  const float c = __fmul_rn(a.softmax_scale, 1.4426950408889634f);
  const int qpos = P + t;
  // key 4 lane + i = panel (4 lane + i) & 7 = 4 (lane & 1) + i, row (4 lane + i) >> 3: the panel id
  // selected with static indices (a lane-dependent index into ids[] put the array in local memory
  // every item)
  bool sv[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const int slot = lane * 4 + i;
    const int blk = (lane & 1) ? ids[4 + i] : ids[i];
    sv[i] = blk >= 0 && (blk * kBlockTokens + (slot >> 3)) <= qpos;
  }
  softmax_prod_heads2(score, p16_s, stat_s, sv, warp, lane, c);
  asm volatile("barrier.cta.sync 12, %0;" ::"n"(kBlock) : "memory");
  pv16_compute_store(kv_s, p16_s, stat_s, smem + kAPvStageOff, warp, lane, epoch);
  asm volatile("barrier.cta.sync 13, %0;" ::"n"(kBlock) : "memory");
  {
    // The item's 768 PV records (12 KiB, contiguous in rank g's PV inbox at the split's slot):
    // consecutive consumer threads store consecutive 16-B records, so every warp store is one 512-B
    // contiguous segment (four full 128-B lines) instead of eight 64-B pieces; each record is still
    // one atomic 16-B store of payload + epoch. TP8's writer and reader are on this GPU.
    const uint32_t stage_s = smem_u32(smem + kAPvStageOff);
    uint8_t *prec = (kAttentionTp8 ? arena : a.peers[g]) + arena::pvin_off(t, gslot, 0);
#pragma unroll
    for (int i = 0; i < 3; ++i) {
      const int r = tid + i * kConsumerThreads;
      const uint4 v = lds_128(stage_s + uint32_t(r) * 16u);
      if constexpr (kAttentionTp8)
        st_rec_gpu(prec + size_t(r) * 16, v.x, v.y, v.z, v.w);
      else
        st_rec(prec + size_t(r) * 16, v.x, v.y, v.z, v.w);
    }
  }
  const uint32_t slot0 = item0 & (kRingSlots - 1);
  __syncwarp();
  if (lane == 0)
    mbar_arrive_count(cons.ring.empty_s + slot0 * 8, 32);
}

// COMBINE of (token t, own head h): the LSE merge of the token's global split slots (<= 24, one per
// lane). Arrival detection: warp 0's lane s polls the first PV record of slot s (a hint: the item's
// records are stored independently); once at most kCombineLateSlots slot hints are behind, the six
// warps each read their 24 records once and re-read only the records still behind until they carry
// the epoch (the data and its epoch share one 16 B record, so no fence is needed and the sender is
// unchanged).
constexpr int kCombineMode = 2; // 0: every lane polls its 24 records with __nanosleep; 1: the same
                                // without; 2: hint + verify
// mode 2: the hint stage ends once at most this many slot hints are behind; the verify loop polls
// those slots' records. The items are token-major, so on every rank whose items outnumber the 136
// item CTAs the last tokens' splits are second-round items: the late tokens' COMBINE (the one OPROJ
// waits for) sees a burst of second-round slots, not one rank's two or three. With 8 the verify
// loop already polls the burst's last slots record by record when they land instead of one L2 round
// trip after their hints.
constexpr int kCombineLateSlots = 8;
__device__ __forceinline__ void op_combine_dcp8(const AttnPlan &pl, uint8_t *arena, uint32_t epoch,
                                                int cta, int lane, int warp) {
  // COMBINE CTA -> (token, head): token t on CTAs 16 ((t + kQ - 1) % kQ) .. + 15. The items are
  // token-major, so the first token's slots are complete after the first item round while the last
  // tokens wait for the last items; the OPROJ helpers 112..127 (index SCORE CTAs after their
  // attention work when the index has enough tiles) take token 0 and are free one item round + hop
  // earlier, and the late tokens' COMBINE runs on OPROJ CTAs, which wait for every COMBINE before
  // their OPROJ anyway.
  const int cb = cta / kMaxHeads, h = cta - cb * kMaxHeads;
  const int t = cb + 1 < kQ ? cb + 1 : cb + 1 - kQ;
  if (warp >= 6)
    return;
  const int S = pl.stot[t];
  constexpr size_t kSlotStride = size_t(kMaxHeads) * arena::kAttnRecPerHead * 16;
  const int d = warp * 32 + lane;
  const uint8_t *rb = arena + arena::pvin_off(t, 0, h) + size_t((d >> 4) * 4 + ((d & 7) >> 1)) * 16;
  if constexpr (kCombineMode == 2) {
    static_assert(arena::kMaxGlobalSplits <= 32, "one hint lane per global slot");
    // Warp 0 polls the slot hints while more than kCombineLateSlots of them are behind (the long
    // wait for the token's items: one light poller per slot); the last few slots (typically the
    // second item round of the rank with the most local splits) are then polled directly by the
    // verify loop below, record by record, so their data is read in the round trip that sees them
    // instead of one round trip after their hint.
    if (warp == 0) {
      const bool mine = lane < S;
      const uint8_t *p = arena + arena::pvin_off(t, mine ? lane : 0, h);
      uint64_t lo0 = 0u, hi0 = uint64_t(epoch) << 32;
      if (mine)
        ld_attention_rec(p, lo0, hi0);
      for (;;) {
        const bool behind = mine && uint32_t(hi0 >> 32) != epoch;
        if (__popc(__ballot_sync(0xffffffffu, behind)) <= kCombineLateSlots)
          break;
        if (behind)
          ld_attention_rec(p, lo0, hi0);
      }
    }
    asm volatile("bar.sync 10, %0;" ::"n"(6 * 32) : "memory");
  }
  uint64_t lo[arena::kMaxGlobalSplits], hi[arena::kMaxGlobalSplits];
#pragma unroll
  for (int s = 0; s < arena::kMaxGlobalSplits; ++s) {
    lo[s] = 0u;
    hi[s] = (uint64_t(epoch) << 32) | __float_as_uint(-INFINITY);
    if (s < S)
      ld_attention_rec(rb + s * kSlotStride, lo[s], hi[s]);
  }
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int s = 0; s < arena::kMaxGlobalSplits; ++s)
      miss |= uint32_t(uint32_t(hi[s] >> 32) != epoch) << s;
    if (!miss)
      break;
    if constexpr (kCombineMode == 0)
      __nanosleep(64);
#pragma unroll
    for (int s = 0; s < arena::kMaxGlobalSplits; ++s)
      if ((miss >> s) & 1u)
        ld_attention_rec(rb + s * kSlotStride, lo[s], hi[s]);
  }
  float lse_rec = -INFINITY;
#pragma unroll
  for (int s = 0; s < arena::kMaxGlobalSplits; ++s)
    if (lane == s)
      lse_rec = __uint_as_float(uint32_t(hi[s]));
  float wl;
  {
    const float M = warp_max(lse_rec);
    float w = 0.f;
    if (lane < arena::kMaxGlobalSplits && lse_rec != -INFINITY)
      w = a4_exp2(__fsub_rn(lse_rec, M));
    const float W = warp_sum(w);
    wl = W > 0.f ? __fdiv_rn(w, W) : 0.f;
  }
  float acc = 0.f;
#pragma unroll
  for (int s = 0; s < arena::kMaxGlobalSplits; ++s) {
    const uint32_t w = (d & 8) ? uint32_t(lo[s] >> 32) : uint32_t(lo[s]);
    const float part = bf16_bits_to_f32((d & 1) ? (w >> 16) : (w & 0xffffu));
    acc = fmaf(__shfl_sync(0xffffffffu, wl, s), part, acc);
  }
  const float v = round_bf16(acc);
  const float amax = warp_max(fabsf(v));
  const int e = mx_exponent_bf16_value(amax);
  const uint32_t pb = e4m3_from_f32(__fmul_rn(v, mx_scale_mul(e))) & qmx_payload_mask(e);
  const int gq = h * 6 + warp;
  const uint32_t se = uint32_t(mx_scale_byte(e)), s16 = se ? se << 7 : 0x0040u;
  uint32_t wq = 0u;
#pragma unroll
  for (int j = 0; j < 4; ++j)
    wq |= (__shfl_sync(0xffffffffu, pb, (lane & ~3) + j) & 0xffu) << (8 * j);
  const uint32_t whi = __shfl_sync(0xffffffffu, wq, (lane + 16) & 31);
  if (lane < 16 && (lane & 3) == 0)
    st_rec_gpu(arena + arena::orec_off(gq, t, lane >> 2), wq, whi, s16, epoch);
  // No closing barrier and no counter arrival: OPROJ waits on these epoch-tagged records themselves
  // (gate lanes, then one full read), so each COMBINE warp goes on to OPROJ as soon as its four
  // records are stored.
}

// ---- OPROJ (DCP8): Wo [7168, 3072] of the rank's 16 heads, 16-row tiles split into two K halves
// of 48 groups (26112 B pages; a 96-group tile page would not fit one ring slot). Page (chunk,
// tile, half) at index (chunk * 4 + tile) * 2 + half. Main CTAs 0..111 (chunk = cta) run all four
// tiles of their chunk (8 pages) and send records 0..10 of each token; the CTAs 112..135 take no
// OPROJ part (in the stack they go straight to the index half's SCORE tiles after their item and
// COMBINE) and the index queue CTAs 136..147 none either. RS records go to the row owner chunk
// / 14. Resident pages: the chunk's 8 pages are contiguous in wo_pages; once the CTA's consumers
// have retired every smem user (named barrier 9: their arrive after the item loop, the producers'
// sync), producer thread 0 bulk-copies the half pages of tile j (two pages, 52224 B, at dyn + j x
// 52224) that were not issued earlier on g_xq_bar[j] (a CTA with items issues the others during or
// after its items, oproj_resident_issue_after_items, and only half pages 1 and 2 here; phase 1:
// phase 0 of every g_xq_bar completed with the PROJ's packed xq pages, which every OPROJ CTA's
// consumers waited for), long before the O operands are ready; the consumers wait parity 1 per
// tile. No ring slot, no refill after the operands. The fold (pitch 68) and the OWNER
// rows lie above the pages.
constexpr int kOprojGroupsHalf = oproj_groups(kMaxHeads) / 2;
constexpr uint32_t kWoHalfPageBytes = page_bytes_bf(1, kOprojGroupsHalf);
constexpr int kChunksPerOwner = kOwnerRows / kOprojRowsPerCta;
constexpr uint32_t kWoTileBytes = 2 * kWoHalfPageBytes;
constexpr uint32_t kOResParity = 1u;
constexpr int kOResBarrier = 9; // named barrier: consumers retired their smem users -> producers
                                // issue the pages
constexpr uint32_t kOResPagesOff = 0;
constexpr int kOResFoldPitch = 68; // 64 rows + the read-ahead of record 10's pair
                                   // (rows 64, 65 never read)
constexpr uint32_t kOResFoldOff = kOResPagesOff + kOprojTilesPerCta * kWoTileBytes;
constexpr uint32_t kOResFoldBytes = uint32_t(kConsumerWarps) * kQ * kOResFoldPitch * 4;
static_assert(kWoHalfPageBytes <= kRingSlotBytes && kOprojGroupsHalf == 6 * kConsumerWarps &&
                  kChunksPerOwner == 14 && kOprojCtas == 112 && kOprojTilesPerCta == 4 &&
                  kOprojTilesPerCta * 16 + 2 <= kOResFoldPitch,
              "DCP8 OPROJ geometry: one 64-row chunk (four 16-row tiles) per main CTA");
static_assert(
    kWoTileBytes % 128u == 0u && kOResFoldOff % 128u == 0u && (kOResFoldPitch * 4) % 8 == 0 &&
        kOResFoldOff + kOResFoldBytes <= coll::kOwnerPairOff &&
        kOprojTilesPerCta <= attn::kQkMaxItems && kWoTileBytes < (1u << 20),
    "the resident pages, the fold and the OWNER rows fit the dynamic smem; one g_xq_bar per tile");
__device__ __forceinline__ int oproj_dcp_tiles(int cta) {
  return cta < kOprojCtas ? kOprojTilesPerCta : 0;
}
// ---- OPROJ A images in the Tensor Memory (the attention half has no other TMEM user) ----
// The OPROJ is F2FP-bound after its O operands land: sm_103a runs every e4m3 k32 step as F2FP
// unpacks of the A (Wo) words + two HMMA.16816, 96 F2FP per tile and warp. Tiles kOTmemTile0.. (2
// and 3: their pages lie in the ring slots the items leave, so they land first) are unpacked ahead
// of the operands instead: the four producer warps, idle while the consumers run COMBINE, convert
// them once (the same cvt.rn.f16x2.e4m3x2 of the low / high 16-bit halves of each word that
// qmma_zero_f16b applies) and store the f16 A registers into TMEM; the consumers read them back
// with tcgen05.ld and run the same two HMMAs on the same registers (bitwise the same products), so
// after the operands only tiles 0 and 1 are unpacked (240 F2FP per warp, the B unpack included).
// TMEM: 512 columns allocated at entry by consumer warp 0 of an OPROJ CTA, released by the same
// warp after OPROJ. Consumer warp w reads lanes 32 (w % 4) .. + 31 (its rank in the warpgroup, the
// only lanes it may access), columns (w / 4) x 192 + t x 96 + 8 gl (tile t - kOTmemTile0, group gl
// = 6 half + i of the warp, eight 32-bit registers); producer warp q = w % 4 (rank q of the
// producer warpgroup) writes the images of consumer warps q and q + 4.
constexpr int kOTmemTile0 = 2;
constexpr int kOTmemTiles = kOprojTilesPerCta - kOTmemTile0;
constexpr uint32_t kOTmemGroupCols = 8u;
constexpr uint32_t kOTmemTileCols = 2u * 6u * kOTmemGroupCols;
constexpr uint32_t kOTmemWarpCols = uint32_t(kOTmemTiles) * kOTmemTileCols;
constexpr uint32_t kOTmemCols = 512u;
static_assert(kConsumerWarps == 8 && kProducerWarps == 4 && kOTmemTiles == 2 &&
                  2u * kOTmemWarpCols <= kOTmemCols && kOprojGroupsHalf == 6 * kConsumerWarps,
              "two consumer warps per TMEM lane quarter, 2 x 192 columns of the 512 allocated");
// OPROJ CTA, consumer warp 0 (converged) at entry: allocate the TMEM columns; the address lands in
// dst_s (smem).
__device__ __forceinline__ void oproj_tmem_alloc(uint32_t dst_s) {
  asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;" ::"r"(dst_s),
               "r"(kOTmemCols)
               : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
}
// The allocated TMEM address (read after the launch's __syncthreads).
__device__ __forceinline__ uint32_t oproj_tmem_base(const uint32_t *addr_word) {
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  return *reinterpret_cast<const volatile uint32_t *>(addr_word);
}
__device__ __forceinline__ uint32_t oproj_tmem_addr(uint32_t tmem, int w, int t, int gl) {
  return tmem + (uint32_t(32 * (w & 3)) << 16) + uint32_t(w >> 2) * kOTmemWarpCols +
         uint32_t(t) * kOTmemTileCols + uint32_t(gl) * kOTmemGroupCols;
}
__device__ __forceinline__ void oproj_tmem_st8(uint32_t taddr, const uint4 &lo, const uint4 &hi) {
  asm volatile(
      "tcgen05.st.sync.aligned.32x32b.x8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};" ::"r"(taddr),
      "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w), "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
      : "memory");
}
__device__ __forceinline__ void oproj_tmem_ld8(uint32_t taddr, uint4 &lo, uint4 &hi) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
               : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w), "=r"(hi.x), "=r"(hi.y), "=r"(hi.z),
                 "=r"(hi.w)
               : "r"(taddr)
               : "memory");
}
// qmma_zero_f16b with the A operand already unpacked (a_lo / a_hi = its two HMMAs' f16 A
// registers).
__device__ __forceinline__ void qmma_zero_f16ab(float (&d)[4], const uint4 &a_lo, const uint4 &a_hi,
                                                const uint32_t (&bh)[4]) {
  hmma_f16_zero(d, a_lo, bh[0], bh[1]);
  hmma_f16(d, a_hi, bh[2], bh[3]);
}
// All four producer warps of an OPROJ CTA, after barrier kOResBarrier and the resident page issue:
// producer warp q waits for each TMEM tile's two resident pages (phase 1 of g_xq_bar[j], armed by
// producer thread 0 with the tile's bytes; phase 0 completed with the PROJ's xq pages before
// barrier 9, so the wait is not vacuous), unpacks the A fragments of consumer warps q and q + 4
// (the bytes those warps would load: group 6 w + i, lane-major 16 B) into TMEM, waits for its
// stores and arrives on tmem_bar (count kProducerWarps). Reads only the resident pages, which
// nothing writes after they landed; the consumers read the images after tmem_bar.
// Fill order (the images, columns and the single arrival are the same either way; only which tile's
// page wait comes first changes): the tile whose resident pages were all issued during the items
// first. early: the half pages issued during the CTA's items (bit 2 j + h). One item: tile 2 (half
// pages 4, 5) is early, tile 3 waits for half page 7 of the after-items issue -> 2, 3. Two items:
// tile 3 (6, 7) is early, tile 2 waits for half page 4 of the after-items issue -> 3, 2, so tile
// 3's unpack overlaps the landing of half page 4 instead of following it. Otherwise 2, 3.
__host__ __device__ constexpr bool oproj_tmem_fill_reversed(uint32_t early) {
  return ((early >> (2 * (kOTmemTile0 + 1))) & 3u) == 3u &&
         ((early >> (2 * kOTmemTile0)) & 3u) != 3u;
}
static_assert(
    kOTmemTiles == 2 && !oproj_tmem_fill_reversed(0x70u) && oproj_tmem_fill_reversed(0xE0u) &&
        !oproj_tmem_fill_reversed(0x80u) && !oproj_tmem_fill_reversed(0u),
    "fill order: early masks of one (4, 5, 6), two (5, 6, 7), three or more items (7) and no item");
__device__ __forceinline__ void oproj_tmem_fill(uint8_t *dyn, const uint64_t *xq_bars,
                                                uint32_t tmem, uint32_t tmem_bar, int ptid,
                                                bool reversed) {
  const int q = ptid >> 5, lane = ptid & 31;
  __syncwarp(); // the warp-collective tcgen05.st below runs converged
#pragma unroll 1
  for (int it = 0; it < kOTmemTiles; ++it) {
    const int t = reversed ? kOTmemTiles - 1 - it : it;
    const int j = kOTmemTile0 + t;
    mbar_wait(smem_u32(xq_bars + j), kOResParity);
#pragma unroll 1
    for (int s = 0; s < 2; ++s) {
      const int w = q + 4 * s;
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const uint32_t page_s = smem_u32(dyn + kOResPagesOff) + uint32_t(j) * kWoTileBytes +
                                uint32_t(half) * kWoHalfPageBytes;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
          const uint4 a = lds_128(page_s + uint32_t(w * 6 + i) * kFragBytes + uint32_t(lane) * 16u);
          const uint4 lo = make_uint4(f16x2_from_e4m3x2(a.x), f16x2_from_e4m3x2(a.y),
                                      f16x2_from_e4m3x2(a.z), f16x2_from_e4m3x2(a.w));
          const uint4 hi = make_uint4(f16x2_from_e4m3x2(a.x >> 16), f16x2_from_e4m3x2(a.y >> 16),
                                      f16x2_from_e4m3x2(a.z >> 16), f16x2_from_e4m3x2(a.w >> 16));
          oproj_tmem_st8(oproj_tmem_addr(tmem, w, t, half * 6 + i), lo, hi);
        }
      }
    }
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  __syncwarp();
  if (lane == 0)
    mbar_arrive(tmem_bar);
}
// Producer thread 0 of an OPROJ CTA, after barrier kOResBarrier: tile j's two pages into dyn + j x
// kWoTileBytes on g_xq_bar[j] (arm phase 1 with the tile's bytes).
// early: the half pages (bit 2 j + h = half h of tile j) already issued during the CTA's first item
// (oproj_resident_issue_early, which armed their tiles' phase 1); this call issues the rest and
// arms the other tiles.
__device__ __forceinline__ void oproj_resident_issue(const MegaArgs &a, int cta, uint8_t *dyn,
                                                     uint64_t *xq_bars, uint64_t policy,
                                                     uint32_t early = 0u) {
  // the generic-proxy users of the smem (items, PROJ fold, QKFIN windows) are ordered before the
  // copies by barrier 9
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll 1
  for (int j = 0; j < kOprojTilesPerCta; ++j) {
    const uint32_t bar = smem_u32(xq_bars + j);
    const uint32_t tm = (early >> (2 * j)) & 3u;
    const uint32_t dst = smem_u32(dyn + kOResPagesOff) + uint32_t(j) * kWoTileBytes;
    const uint8_t *src = a.wo_pages + size_t(cta * kOprojTilesPerCta + j) * kWoTileBytes;
    if (tm == 0u) {
      mbar_arrive_expect_tx(bar, kWoTileBytes);
      bulk_g2s_hint(dst, src, kWoTileBytes, bar, policy);
    } else {
#pragma unroll 1
      for (int h = 0; h < 2; ++h)
        if (((tm >> h) & 1u) == 0u)
          bulk_g2s_hint(dst + uint32_t(h) * kWoHalfPageBytes, src + size_t(h) * kWoHalfPageBytes,
                        kWoHalfPageBytes, bar, policy);
    }
  }
}
// Early resident pages. The CTA's attention item i takes ring index kQkMaxItems + i (slot (7 + i) &
// 3: the PROJ items 0..6 took indices 0..6), so with one or two items some ring slots are never
// touched again after the PROJ. The Wo half pages whose bytes lie entirely inside such slots (bit 2
// j + h for half h of tile j; never an op-scratch page: the item scratch is live there) are
// bulk-copied during the CTA's first item instead of after its item loop. One item: tile 2 (both
// halves) and tile 3 half 0 (slots 0..2); two items: tile 2 half 1 and tile 3 half 0 (slots 1, 2);
// three or more items: none.
// first: the first CTA item whose slot counts as used (0: pages issued during item 0; 1: pages
// issued at the start of item 1, when item 0's slot 3 has been released by its PV as well).
__device__ __forceinline__ uint32_t oproj_early_half_mask(int n_items, int first = 0) {
  uint32_t used = 0u;
#pragma unroll 1
  for (int i = first; i < n_items && i < first + kRingSlots; ++i)
    used |= 1u << ((kQkMaxItems + i) & (kRingSlots - 1));
  uint32_t mask = 0u;
#pragma unroll 1
  for (int hp = 0; hp < 2 * kOprojTilesPerCta; ++hp) {
    const uint32_t lo = kOResPagesOff + uint32_t(hp) * kWoHalfPageBytes, hi = lo + kWoHalfPageBytes;
    if (lo < kOpScratchBytes)
      continue;
    const uint32_t s0 = (lo - kOpScratchBytes) / kRingSlotBytes,
                   s1 = (hi - 1u - kOpScratchBytes) / kRingSlotBytes;
    bool ok = s1 < uint32_t(kRingSlots);
    for (uint32_t s = s0; ok && s <= s1; ++s)
      ok = ((used >> s) & 1u) == 0u;
    if (ok)
      mask |= 1u << hp;
  }
  return mask;
}
static_assert(kQkMaxItems == 7 && kRingSlots == 4 &&
                  kOpScratchBytes + uint32_t(kRingSlots) * kRingSlotBytes == kDynamicSmemBytes &&
                  kOResPagesOff == 0u && 2u * kWoHalfPageBytes == kWoTileBytes,
              "early pages: the PROJ took ring indices 0..6, the ring follows the op scratch");
// Producer thread 0 during the CTA's first item (and, for pages of slot 3, at the start of its
// second item): wait until the consumers released the last use of every ring slot an early page
// touches. That last use is ring index 4 + s for s = 0..2 (the PROJ's second use of slot s) or
// index 7 for slot 3 (item 0, only when the page is issued at item 1): in every case the second
// release of the slot, phase 1 of its empty barrier; phase 0 completed with the release of index s
// <= 3, before the release of index 3 that this producer's first item already waited for, so the
// parity wait is not vacuous. Then for each tile with an early half and no earlier arming: confirm
// phase 0 of its g_xq_bar (the PROJ xq page) is complete and arm phase 1 with the whole tile's
// bytes; copy the early halves.
// armed: the half pages issued by an earlier call (their tiles' phase 1 is armed already: no second
// arrive).
__device__ __forceinline__ void oproj_resident_issue_early(const MegaArgs &a, const Producer &prod,
                                                           int cta, uint8_t *dyn, uint64_t *xq_bars,
                                                           uint32_t early, uint32_t armed = 0u) {
  if (early == 0u)
    return;
  uint32_t slots = 0u;
#pragma unroll 1
  for (int hp = 0; hp < 2 * kOprojTilesPerCta; ++hp)
    if ((early >> hp) & 1u) {
      const uint32_t lo = kOResPagesOff + uint32_t(hp) * kWoHalfPageBytes - kOpScratchBytes;
      slots |=
          (1u << (lo / kRingSlotBytes)) | (1u << ((lo + kWoHalfPageBytes - 1u) / kRingSlotBytes));
    }
#pragma unroll 1
  for (int s = 0; s < kRingSlots; ++s)
    if ((slots >> s) & 1u)
      mbar_wait(prod.ring.empty_s + uint32_t(s) * 8u, 1u);
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll 1
  for (int j = 0; j < kOprojTilesPerCta; ++j) {
    const uint32_t tm = (early >> (2 * j)) & 3u;
    if (tm == 0u)
      continue;
    const uint32_t bar = smem_u32(xq_bars + j);
    if (((armed >> (2 * j)) & 3u) == 0u) {
      mbar_wait(bar, 0u);
      mbar_arrive_expect_tx(bar, kWoTileBytes);
    }
    const uint32_t dst = smem_u32(dyn + kOResPagesOff) + uint32_t(j) * kWoTileBytes;
    const uint8_t *src = a.wo_pages + size_t(cta * kOprojTilesPerCta + j) * kWoTileBytes;
#pragma unroll 1
    for (int h = 0; h < 2; ++h)
      if ((tm >> h) & 1u)
        bulk_g2s_hint(dst + uint32_t(h) * kWoHalfPageBytes, src + size_t(h) * kWoHalfPageBytes,
                      kWoHalfPageBytes, bar, prod.policy);
  }
}
// After-items resident pages. Once barrier 13 of the CTA's LAST item has passed, every reader of
// the item scratch [0, kAPvStageOff) (Q8 / score / P8 / stats / f16 Q, P images / next-item record
// window) and of every ring slot the items used (the KV panels: both PV halves are done; the slot
// release follows) is done, and the PROJ / QKFIN rows above kAEnd were retired before the CTA's
// first item (its barrier 12). Only the PV record stage [kAPvStageOff, kAEnd) is still read (the
// consumers' PV record stores after barrier 13). So the half pages that do not touch the stage
// (kWoAfterItemsMask: half pages 0 and 3..7; half pages 1, 2 overlap the stage) are bulk-copied by
// producer thread 0 right after that barrier instead of after barrier 9; barrier 9 then issues only
// half pages 1 and 2.
__host__ __device__ constexpr uint32_t oproj_after_items_half_mask() {
  uint32_t mask = 0u;
  for (int hp = 0; hp < 2 * kOprojTilesPerCta; ++hp) {
    const uint32_t lo = kOResPagesOff + uint32_t(hp) * kWoHalfPageBytes, hi = lo + kWoHalfPageBytes;
    if (hi <= kAPvStageOff || lo >= kAEnd)
      mask |= 1u << hp;
  }
  return mask;
}
constexpr uint32_t kWoAfterItemsMask = oproj_after_items_half_mask();
static_assert(kWoAfterItemsMask == 0xF9u &&
                  kAPvStageOff + uint32_t(kMaxHeads) * arena::kAttnRecPerHead * 16u == kAEnd &&
                  kQfPreRopeOff >= kAEnd && kQkFoldOff >= kAEnd &&
                  kOResPagesOff + 8u * kWoHalfPageBytes <= kDynamicSmemBytes,
              "after-items pages: half pages 0, 3..7 avoid the PV record stage (the only item smem "
              "read after barrier "
              "13); the PROJ fold / QKFIN rows they cover lie above the item scratch");
// Producer thread 0 after barrier 13 of the CTA's last item: the half pages of `pages` (bit 2 j + h
// = half h of tile j) into dyn + j x kWoTileBytes + h x kWoHalfPageBytes on g_xq_bar[j]; tiles
// without an earlier armed half (armed) get phase 1 armed with the whole tile's bytes after their
// phase 0 (the PROJ xq page) is confirmed complete.
__device__ __forceinline__ void oproj_resident_issue_after_items(const MegaArgs &a,
                                                                 const Producer &prod, int cta,
                                                                 uint8_t *dyn, uint64_t *xq_bars,
                                                                 uint32_t pages, uint32_t armed) {
  if (pages == 0u)
    return;
  // the generic-proxy users of these bytes (items, PROJ fold, QKFIN windows) are ordered before the
  // copies by barrier 13 (and, for the PROJ / QKFIN rows, by barrier 12 of the CTA's first item)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#pragma unroll 1
  for (int j = 0; j < kOprojTilesPerCta; ++j) {
    const uint32_t tm = (pages >> (2 * j)) & 3u;
    if (tm == 0u)
      continue;
    const uint32_t bar = smem_u32(xq_bars + j);
    if (((armed >> (2 * j)) & 3u) == 0u) {
      mbar_wait(bar, 0u);
      mbar_arrive_expect_tx(bar, kWoTileBytes);
    }
    const uint32_t dst = smem_u32(dyn + kOResPagesOff) + uint32_t(j) * kWoTileBytes;
    const uint8_t *src = a.wo_pages + size_t(cta * kOprojTilesPerCta + j) * kWoTileBytes;
#pragma unroll 1
    for (int h = 0; h < 2; ++h)
      if ((tm >> h) & 1u)
        bulk_g2s_hint(dst + uint32_t(h) * kWoHalfPageBytes, src + size_t(h) * kWoHalfPageBytes,
                      kWoHalfPageBytes, bar, prod.policy);
  }
}
// o_ready_target: unused (the operands are waited for on their epoch-tagged records; kCntSplit
// takes no arrival). tmem / tmem_bar: the TMEM images of tiles kOTmemTile0.. (oproj_tmem_fill) and
// their producers' barrier; consumer warp 0 releases the TMEM after the tile loop.
__device__ __forceinline__ void op_oproj_dcp8(const MegaArgs &a, uint8_t *smem, uint8_t *arena,
                                              uint32_t epoch, uint32_t o_ready_target, int cta,
                                              int lane, int warp, const uint64_t *xq_bars,
                                              uint32_t tmem, uint32_t tmem_bar) {
  constexpr uint32_t kScaleOff = page_scale_off(1, kOprojGroupsHalf);
  uint32_t b0[2][7], b1[2][7];
  float sb_lo[2][7], sb_hi[2][7];
  (void)o_ready_target;
  {
    // Counter-free operand wait: the gate lane of token lane / 4 (lane % 4 == 0) polls record 0 of
    // the warp's first group of each K half (COMBINE warp 0 of CTAs (t, warp) and (t, warp + 8))
    // until both carry the call's epoch; then every lane reads its 14 records once and re-polls
    // only the ones still behind (o_operands_rec). The data and its epoch share one 16-B record, so
    // no fence is needed.
    const bool gate = (lane & 3) == 0;
    if (gate) {
      const uint8_t *rb = arena + arena::orec_off(0, lane >> 2, 0);
      const uint8_t *p0 = rb + size_t(warp * 6) * kORecGroupStride;
      const uint8_t *p1 = rb + size_t(kOprojGroupsHalf + warp * 6) * kORecGroupStride;
      uint64_t l0, h0, l1, h1;
      ld_rec_gpu(p0, l0, h0);
      ld_rec_gpu(p1, l1, h1);
      while (uint32_t(h0 >> 32) != epoch || uint32_t(h1 >> 32) != epoch) {
        __nanosleep(32);
        if (uint32_t(h0 >> 32) != epoch)
          ld_rec_gpu(p0, l0, h0);
        if (uint32_t(h1 >> 32) != epoch)
          ld_rec_gpu(p1, l1, h1);
      }
    }
    __syncwarp();
  }
  {
    // both K halves' O records in flight before either is verified (one L2 round trip after the
    // counter)
    uint64_t olo[2][7], ohi[2][7];
#pragma unroll
    for (int half = 0; half < 2; ++half)
      o_rec_issue(arena, half * kOprojGroupsHalf + warp * 6, false, lane, olo[half], ohi[half]);
#pragma unroll
    for (int half = 0; half < 2; ++half)
      o_operands_rec(arena, epoch, half * kOprojGroupsHalf + warp * 6, false, lane, olo[half],
                     ohi[half], b0[half], b1[half], sb_lo[half], sb_hi[half]);
  }
  // The O operands are the B operand of all four tiles: unpacked to f16 once here instead of once
  // per tile (sm_103a runs the e4m3 mma.sync as F2FP unpacks of both operands + two HMMA.16816; the
  // same HMMAs in the same k order).
  uint32_t bh[2][6][4];
#pragma unroll
  for (int half = 0; half < 2; ++half)
#pragma unroll
    for (int i = 0; i < 6; ++i)
      b_f16_from_e4m3(b0[half][i], b1[half][i], bh[half][i]);
  float *fold = reinterpret_cast<float *>(smem + kOResFoldOff);
  // Tiles 0 .. kOTmemTile0 - 1: the e4m3 A words from the resident pages, unpacked here.
#pragma unroll 1
  for (int j = 0; j < kOTmemTile0; ++j) {
    float run[4] = {0.f, 0.f, 0.f, 0.f};
    mbar_wait(smem_u32(xq_bars + j), kOResParity); // tile j's two resident pages have landed
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t page_s = smem_u32(smem + kOResPagesOff) + uint32_t(j) * kWoTileBytes +
                              uint32_t(half) * kWoHalfPageBytes;
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        const int g = warp * 6 + i;
        const uint4 aw = lds_128(page_s + uint32_t(g) * kFragBytes + uint32_t(lane) * 16u);
        float sa_lo, sa_hi;
        wt_scale_pair_bf(page_s, kScaleOff, g, lane, sa_lo, sa_hi);
        float d[4];
        qmma_zero_f16b(d, aw, bh[half][i]);
        ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, sb_lo[half][i], sb_hi[half][i]);
      }
    }
    store_partial(fold, kOResFoldPitch, warp, j, lane, run);
  }
  // Tiles kOTmemTile0..: the f16 A registers from the producers' TMEM images (after their
  // tcgen05.wait::st and arrival); the scales still from the resident pages. Per half: six
  // tcgen05.ld, one wait, the six groups in the same order and arithmetic as above.
  mbar_wait(tmem_bar, 0u);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
#pragma unroll 1
  for (int t = 0; t < kOTmemTiles; ++t) {
    const int j = kOTmemTile0 + t;
    float run[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const uint32_t page_s = smem_u32(smem + kOResPagesOff) + uint32_t(j) * kWoTileBytes +
                              uint32_t(half) * kWoHalfPageBytes;
      uint4 alo[6], ahi[6];
#pragma unroll
      for (int i = 0; i < 6; ++i)
        oproj_tmem_ld8(oproj_tmem_addr(tmem, warp, t, half * 6 + i), alo[i], ahi[i]);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
      for (int i = 0; i < 6; ++i) {
        // the loaded registers are used only after the wait
        asm volatile(""
                     : "+r"(alo[i].x), "+r"(alo[i].y), "+r"(alo[i].z), "+r"(alo[i].w),
                       "+r"(ahi[i].x), "+r"(ahi[i].y), "+r"(ahi[i].z), "+r"(ahi[i].w));
        const int g = warp * 6 + i;
        float sa_lo, sa_hi;
        wt_scale_pair_bf(page_s, kScaleOff, g, lane, sa_lo, sa_hi);
        float d[4];
        qmma_zero_f16ab(d, alo[i], ahi[i], bh[half][i]);
        ia_scaled_accumulate_quad(run, d, sa_lo, sa_hi, sb_lo[half][i], sb_hi[half][i]);
      }
    }
    store_partial(fold, kOResFoldPitch, warp, j, lane, run);
  }
  // every consumer warp's TMEM reads are complete (wait::ld above) before the barrier; warp 0
  // releases the TMEM after its own RS record stores below (token 0's records do not wait for the
  // dealloc)
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
  // RS records: 11 records per token (rows 6 rec .. 6 rec + 5 of the 64-row chunk; record 10 holds
  // rows 60..63).
  static_assert(kQ == kConsumerWarps && kAttnRsRecPerTok <= 32, "one warp per token's RS records");
  const int t = warp;
  const int chunk = lane < kAttnRsRecPerTok ? cta : -1, rec = lane, r = kAttnRsRecElems * rec,
            row_end = 64;
  if (chunk >= 0) {
    float sum[kAttnRsRecElems] = {};
    uint32_t fw_s = smem_u32(fold + size_t(t) * kOResFoldPitch + r);
    constexpr uint32_t kFoldWarpStride = kQ * kOResFoldPitch * sizeof(float);
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w) {
      uint2 v = lds_64(fw_s);
      ia_add_pair(sum[0], sum[1], __uint_as_float(v.x), __uint_as_float(v.y));
      v = lds_64(fw_s + 8u);
      ia_add_pair(sum[2], sum[3], __uint_as_float(v.x), __uint_as_float(v.y));
      if (r + 4 < row_end) {
        v = lds_64(fw_s + 16u);
        ia_add_pair(sum[4], sum[5], __uint_as_float(v.x), __uint_as_float(v.y));
      }
      fw_s += kFoldWarpStride;
    }
    const int owner = chunk / kChunksPerOwner, cprime = chunk - owner * kChunksPerOwner;
    st_rec(a.peers[owner] + arena::inbox1_off(epoch, a.rank, cprime, t, rec),
           pack_bf16x2(sum[0], sum[1]), pack_bf16x2(sum[2], sum[3]), pack_bf16x2(sum[4], sum[5]),
           epoch);
  }
  if (warp == 0) {
    __syncwarp(); // the warp-collective dealloc runs converged (lanes 0..10 stored records above)
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;" ::"r"(tmem),
                 "r"(kOTmemCols)
                 : "memory");
  }
}

} // namespace attn
} // namespace m3ia
