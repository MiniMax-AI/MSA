/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The persistent tensor-core mega kernel (17 to 32 requests per call). The producer warp streams
// the CTA's weight blocks and pages into the shared-memory ring, the issue warp drives the tensor
// cores and the 16 worker warps run NORM, the activation staging, the accumulator epilogue and the
// head finish of the CTA's roles.
#pragma once

#include "../collective/tc_oproj.cuh"
#include "../collective/tc_proj.cuh"

namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t page_bars[2 * kAttnItems]; // ATTN's page ring, one barrier per item (full, then empty):
                                      // see AttnRing
  uint64_t sfa_full;       // the PROJ item's weight scale atoms landed (one transaction count)
  uint64_t w_full[kWBufs]; // PROJ weight buffer b: its block landed
  uint64_t w_free[kWBufs]; // PROJ weight buffer b: the products of its block are complete
  uint64_t acc_part;       // the PROJ item's accumulator is complete (tensor-core commit)
  uint64_t dq_ready[kGroups * kScoreStages]; // SCORE: the group's four warps decoded a page into
                                             // operand stage s
  uint64_t
      mma_done[kGroups * kScoreStages]; // SCORE: the group's page product is in accumulator stage s
  uint64_t work_ready; // kv, the SCORE range and its physical pages are in shared memory
  uint64_t head_ready; // kv, the SCORE range and its first kScoreHeadEntries physical pages (the
                       // producer's)
  uint64_t ki_full[kKiBufs]; // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t side_free;        // the workers left the PROJ scratch
  uint64_t o_sfa_full;       // OPROJ: the tile's Wo scale atoms landed
  uint64_t o_acc;            // OPROJ: the job's products are complete (one phase per job)
  uint64_t o_act_full[3]; // OPROJ: the job's O image K blocks 8..11 (+ the round's O scale atoms) /
                          // 0..7 / 12..15 landed
  uint64_t o_wo_moved;    // OPROJ: the tile's K blocks 0..7 are in tensor memory (the ring may take
                          // the O image)
  uint64_t o_scratch_free; // OPROJ: the CTA's ATTN work (its rows' merges) left the scratch
  uint64_t o_img_free;     // OPROJ: the job's products read its O image, Wo buffers and scale atoms
  uint64_t o_acc_free;     // OPROJ: the workers read the job's accumulator
  uint64_t o_pub_free;     // OPROJ: the job published from the staging scratch
  uint64_t
      o_wbuf_full[2]; // OPROJ: Wo buffer w holds the job's next streamed fill (two phases per job)
  uint64_t o_wbuf_free[2]; // OPROJ: the products of Wo buffer w's first fill are complete (one
                           // phase per job)
  uint64_t topk_done;  // row CTAs: the row's 16 selected pages are in topk_logical / topk_phys (16
                       // arrivals)
  uint64_t topk2_done; // owner CTAs: the overflow row's selection is in topk2_logical / topk2_phys
                       // (16 arrivals)
  uint64_t epoch;
  uint64_t px_epoch; // this call's context-wide peer-exchange epoch (the CTA's peer-exchange call
                     // counter + 1; 0: no CP4 request)
  uint32_t cp4_mask; // bit b: request b is CP4 (cp4_request; px_epoch + 8: idx_finish reads both)
  uint32_t tmem_base;
  int topk_logical[kTopK]; // the row's selected logical pages, ascending (-1 padded: the valid
                           // slots are a prefix)
  int topk_phys[kTopK];
  int topk2_phys[kTopK]; // (follows topk_phys: the issue thread's prefetch list runs over both)
  int topk2_logical[kTopK];
  volatile uint32_t norm_published; // NORM CTAs: 1 once the CTA's tokens are published (XqReady)
  int kv[kBatch];
  ScoreWork score;
  uint64_t ring_free; // every worker left SCORE: the ring's region (SCORE's KI buffers) may take
                      // ATTN pages / Wo blocks
  uint64_t attn_gqk[kGroups];    // ATTN: the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups];    // ATTN: the group's PV product of a slot is in tensor memory
  uint64_t attn_kready[kGroups]; // ATTN: the group's four warps decoded a slot's keys (the issue
                                 // thread runs QK)
  uint64_t attn_pready[kGroups]; // ATTN: the group's four warps wrote a slot's P image (the issue
                                 // thread runs PV)
  int mt_stage; // multi-token mailbox generation of this call (OPROJ publish, FINAL)
};

static_assert(offsetof(SharedControl, cp4_mask) == offsetof(SharedControl, px_epoch) + 8,
              "idx_finish reads the CP4 mask after the PX epoch");

// The producer lane: the item's weight scale atoms (one bulk copy), then, once every NORM CTA has
// published, the activation block by block (one TMA box of every token each, one ring item per
// block, block 0 with the item's activation scale atoms), each behind its weight block (scratch
// buffer b % kWBufs, refilled as the buffers free up: w_free). The weights are cold in HBM at every
// call (cold L2): every PROJ CTA issues their L2 prefetch at the entry (a NORM CTA behind its own
// layer-input loads, issued before the setup barrier), so HBM streams the 15.7 MB of weights right
// after the inputs instead of idling until the inputs landed.
template <bool kDiag>
__device__ __forceinline__ void
produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, SharedControl &ctl,
             uint32_t scratch_u32, const ProjItem &it, bool norm_cta, uint64_t epoch) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  // The weights go into L2 here and into the SM only once XqReady was observed: on a NORM CTA a 128
  // KB stream into the SM while the tokens' stores drain delays the XqReady arrival's release.
  for (int b = 0; b < it.blocks; ++b)
    tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + b);
  prefetch_l2(p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, sf_bytes);
  if (norm_cta) {
    while (ctl.norm_published == 0u)
      __nanosleep(32);
    // The weight buffers overwrite NORM's scratch (its sums, read by the workers before they
    // published): order those generic accesses before the asynchronous copies.
    fence_proxy_async_shared();
  }
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sf_bytes);
  bulk_g2s(scratch_u32 + kWeightScale,
           p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, sf_bytes,
           smem_u32(&ctl.sfa_full), policy);
  Counter::at(p.arena, arena::kCntXqReady).spin<kDiag>(p, dl, 0x300u, uint64_t(kNormCtas) * epoch);
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last(); // every head tile reads the same activation blocks
  // Every weight block is copied once XqReady was observed (L2 hits: prefetched above), each just
  // ahead of its activation block: issued at the NORM publish, 132 CTAs' 8 MB of L2 -> shared
  // copies overlapped the NORM CTAs' release window, and block b only lands with the activation's
  // block b either way.
#pragma unroll 1
  for (int b = 0; b < it.blocks; ++b) {
    {
      // Weight block b into buffer b % kWBufs (from the second round on, once block b - kWBufs's
      // products are complete).
      const uint32_t wb = uint32_t(b % kWBufs), bar = smem_u32(&ctl.w_full[wb]);
      if (b >= kWBufs)
        mbar_wait<kDiag>(p, dl, 0x31au, smem_u32(&ctl.w_free[wb]), uint32_t(b / kWBufs - 1) & 1u);
      mbar_arrive_expect_tx(bar, kBlockBytes);
      tma_load_3d(scratch_u32 + kWImage + wb * kBlockBytes, &p.tm_proj, 0, it.head * kTileM,
                  it.block0 + b, bar, policy);
    }
    // Activation block b: the CTA's ring item b (the PROJ items come first).
    const uint32_t item = uint32_t(b);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item,
                kActBlockBytes + (b == 0 ? uint32_t(it.blocks) * kActBlockAtomBytes : 0u));
    tma_load_3d(slot, &p.tm_xq, 0, 0, it.block0 + b, ring.full_bar(item), keep);
    if (b == 0)
      bulk_g2s(scratch_u32 + kActScale,
               p.arena + arena::kXqAtoms + size_t(it.block0) * kActBlockAtomBytes,
               uint32_t(it.blocks) * kActBlockAtomBytes, ring.full_bar(item), keep);
  }
}

template <bool kDiag>
__global__ __launch_bounds__(kBlock,
                             1) void mega_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = dyn_smem + ((1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const ProjItem it = proj_item(cta);
  const bool proj = has_proj_item(cta);
  const bool oproj = oproj_jobs(cta) > 0;
  // Ring items: the PROJ activation blocks, then OPROJ's Wo blocks (SCORE's KI pages and ATTN's
  // selected pages, the primary row's, then an owner's overflow row's, stream through their own
  // rings over the same region).
  const uint32_t attn_item0 = proj ? uint32_t(proj_slots(it)) : 0u;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  // Row CTAs: the row's TOPK and ATTN (row = cta); an owner's overflow row and OPROJ's ring items
  // follow (one per selected page).
  const bool row_attn = is_row_cta(cta);
  const bool owner = row_attn && is_overflow_owner(cta);
  auto attn_slots = [&]() {
    int n = 0;
    if (row_attn)
      for (int s = 0; s < kTopK; ++s)
        n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };
  auto attn_slots2 = [&]() {
    int n = 0;
    if (owner)
      for (int s = 0; s < kTopK; ++s)
        n += ctl.topk2_logical[s] >= 0 ? 1 : 0;
    return n;
  };

  // The barriers, initialised by the producer warp's 32 lanes at once (one thread initialising them
  // one after the other ran some hundred cold straight-line instructions ahead of the setup
  // barrier, every call): the contiguous run from the ring's barriers to topk2_done (counts by
  // field), then the ATTN group barriers after the selection state.
  if (warp == kProducerWarp) {
    constexpr uint32_t kRun0 = offsetof(SharedControl, bars),
                       kRunEnd = offsetof(SharedControl, epoch);
    constexpr uint32_t kDq0 = offsetof(SharedControl, dq_ready),
                       kDqEnd = kDq0 + sizeof(SharedControl::dq_ready);
    constexpr uint32_t kTk = offsetof(SharedControl, topk_done),
                       kTk2 = offsetof(SharedControl, topk2_done);
    // ATTN's page ring: each item is released by the four warps of the group that decoded it.
    constexpr uint32_t kPe0 = offsetof(SharedControl, page_bars) + 8 * kAttnItems,
                       kPeEnd = kPe0 + 8 * kAttnItems;
    static_assert(kRunEnd == kTk2 + 8 && (kRunEnd - kRun0) % 8 == 0,
                  "the barrier run ends at topk2_done");
    static_assert(offsetof(SharedControl, page_bars) > kRun0 &&
                      offsetof(SharedControl, o_wbuf_free) < kTk,
                  "every barrier but the ATTN group ones and ring_free lies in the run");
    const uint32_t base = smem_u32(&ctl) + kRun0;
#pragma unroll 1
    for (uint32_t i = uint32_t(lane); i < (kRunEnd - kRun0) / 8; i += 32) {
      const uint32_t off = kRun0 + 8u * i;
      const uint32_t count = (off >= kDq0 && off < kDqEnd) || (off >= kPe0 && off < kPeEnd)
                                 ? uint32_t(kGroupWarps)
                                 : (off == kTk || off == kTk2 ? uint32_t(kTopK) : 1u);
      mbar_init(base + 8u * i, count);
    }
    // ATTN: per group QK / PV commits (1), key / P arrivals of the group's warps (kGroupWarps);
    // ring_free (1).
    if (lane < 4 * kGroups) {
      const int g = lane % kGroups, kind = lane / kGroups;
      const uint32_t bar = kind == 0   ? smem_u32(&ctl.attn_gqk[g])
                           : kind == 1 ? smem_u32(&ctl.attn_gpv[g])
                           : kind == 2 ? smem_u32(&ctl.attn_kready[g])
                                       : smem_u32(&ctl.attn_pready[g]);
      mbar_init(bar, kind < 2 ? 1u : uint32_t(kGroupWarps));
    } else if (lane == 4 * kGroups) {
      mbar_init(smem_u32(&ctl.ring_free), 1);
    }
    mbar_fence_init();
    if (lane == 0) {
      prefetch_tensormap(&p.tm_proj);
      prefetch_tensormap(&p.tm_xq);
      prefetch_tensormap(&p.tm_ki);
      prefetch_tensormap(&p.tm_k);
      prefetch_tensormap(&p.tm_wo);
      prefetch_tensormap(&p.tm_o);
    }
  }
  if (warp == kMmaWarp)
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  // NORM CTAs: the layer-input loads of the CTA's first token are issued before the setup barrier.
  const bool norm_cta = cta >= kNormCtaBase;
  // A CTA with two tokens loads each on its own half of the workers (norm_token_pair).
  const bool norm_pair = norm_cta && norm_tokens(cta) == 2;
  proj::NormLoads norm_in;
  if (norm_cta && tid < kWorkerThreads) {
    if (norm_pair)
      proj::norm_load_half(p, scratch,
                           cta - kNormCtaBase + (tid >= kConsumerThreads ? kNormCtas : 0),
                           tid >= kConsumerThreads ? 1 : 0, tid % kConsumerThreads, norm_in);
    else
      proj::norm_load(p, cta - kNormCtaBase, tid, norm_in);
  }
  if (tid == 0) {
    uint64_t *epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
    ctl.epoch = *epoch_word + 1ull;
    *epoch_word = ctl.epoch;
    ctl.norm_published = 0u;
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  const uint32_t tmem = ctl.tmem_base;
  const uint32_t tag = uint32_t(ctl.epoch);
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const AttnRing pages{smem_u32(ring_mem), smem_u32(&ctl.page_bars[0]),
                       smem_u32(&ctl.page_bars[kAttnItems])};
  const score::KiRing ki{smem_u32(ring_mem), smem_u32(&ctl.ki_full[0])};

  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (proj)
        produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it, norm_cta, ctl.epoch);
      // (The producer's L2 prefetches and first KI fills read only the range's head entries:
      // head_ready.)
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.head_ready), 0u);
      // A NORM CTA without a PROJ item streams its KI pages only once its tokens are published (as
      // the weights of produce_proj: data streamed into the SM would delay the XqReady arrival's
      // release).
      if (!proj && norm_cta)
        while (ctl.norm_published == 0u)
          __nanosleep(32);
      score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, attn_item0,
                                  ctl.epoch);
      // Then the products of worker groups 2 and 3 (the issue thread serves groups 0 and 1), polled
      // from SCORE's start on (until then the thread sleeps in the barrier wait instead of taking
      // issue slots from the workers).
      if (ctl.score.pages > 0)
        mbar_wait<kDiag>(p, dl, 0x74au, smem_u32(&ctl.side_free), 0u);
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 2);
      // The row's selected K / V pages through the ring, once TOPK has selected them. A row that
      // sees at most kTopK pages selects all of them: on a CTA without SCORE pages (nothing of
      // SCORE in the ring's region) they stream at once, without waiting for the workers' TOPK.
      int slots = 0;
      const int row_b = cta / kRows,
                row_visible = row_attn ? visible_pages(ctl.kv[row_b], cta % kRows) : 0;
      const bool direct = row_attn && row_visible <= kTopK && ctl.score.pages == 0;
      // The ring's region holds SCORE's KI buffers until every worker left SCORE (row CTAs: implied
      // by TOPK).
      if (!direct)
        mbar_wait<kDiag>(p, dl, 0x744u, smem_u32(&ctl.ring_free), 0u);
      // ATTN's page ring takes the ring's region once PROJ's items released their slots (their
      // products are complete; waited, not advanced: OPROJ's items reuse the slots from attn_item0
      // on).
      auto proj_released = [&]() {
        for (int s = 0; s < kRingSlots; ++s) {
          const uint32_t reuse =
              attn_item0 + (uint32_t(s) + kRingSlots - attn_item0 % kRingSlots) % kRingSlots;
          mbar_wait<kDiag>(p, dl, 0x31du, ring.empty_bar(reuse), Ring::phase(reuse) ^ 1u);
        }
      };
      // An owner's overflow row: its selected pages right after the primary row's (the ring's slots
      // free up as the primary row's last pages are decoded), through one copy of the page stream
      // for both rows (rolled). An owner's OPROJ tile is prefetched into L2 when produce_oproj
      // starts, after its rows' pages and still well ahead of the round's OReady (ahead of the
      // overflow row's pages it would share HBM with that row's page copies).
      const int nrows = row_attn ? (owner ? 2 : 1) : 0;
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const bool dr = rr == 0 && direct;
        if (rr > 0) {
          mbar_wait<kDiag>(p, dl, 0x745u, smem_u32(&ctl.topk2_done), 0u);
        } else {
          if (!dr)
            mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
          proj_released();
        }
        const int count = dr ? row_visible : (rr == 0 ? attn_slots() : attn_slots2());
        attn::produce_row_pages<kDiag>(p, dl, pages,
                                       ctl.kv[rr == 0 ? row_b : overflow_row(cta) / kRows],
                                       rr == 0 ? ctl.topk_logical : ctl.topk2_logical,
                                       rr == 0 ? ctl.topk_phys : ctl.topk2_phys, count,
                                       uint32_t(slots), ctl.epoch, dr ? row_b : -1);
        slots += count;
        // A direct row's pages stream before the workers leave SCORE (the CTA has no SCORE pages in
        // the ring's region).
        if (dr)
          mbar_wait<kDiag>(p, dl, 0x744u, smem_u32(&ctl.ring_free), 0u);
      }
      if (oproj)
        oproj::produce_oproj<kDiag>(
            p, dl, ring, pages, uint32_t(slots), scratch_u32, cta, attn_item0,
            smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_wo_moved),
            smem_u32(&ctl.o_scratch_free), smem_u32(&ctl.o_img_free), smem_u32(&ctl.o_pub_free),
            smem_u32(&ctl.o_wbuf_full[0]), smem_u32(&ctl.o_wbuf_free[0]), ctl.epoch);
    }
  } else if (warp == kMmaWarp) {
    // The request lengths, this CTA's SCORE range and its physical KI pages (the whole warp, while
    // the PROJ operands are still in flight; SCORE, TOPK and the producer's page copies wait for
    // work_ready). The multi-token mailbox generation word is read first: its round trip overlaps
    // the staging below.
    const uint32_t mt_calls = lane == 0 ? *oproj::mt_epoch_word(p, cta) + 1u : 0u;
    // The CTA's context-wide peer-exchange call counter (read with the request lengths, one round
    // trip; see below).
    const uint64_t px_calls = lane == 0 ? *cp4::epoch_word(p, cta) : 0ull;
    const int kv_lane = lane < kBatch ? __ldg(p.kv_len + lane) : 0;
    if (lane < kBatch)
      ctl.kv[lane] = kv_lane;
    // A call with a CP4 request counts once on every CTA's peer-exchange call counter (the same
    // decision on every CTA and rank: the call's kv), and its CP4 exchanges carry the new count as
    // their epoch (CP4 records of earlier calls and of other runners' calls never match it).
    // Published before head_ready (the finishers' QI records) and work_ready (SCORE, TOPK).
    const uint32_t cp4_mask = __ballot_sync(0xffffffffu, lane < kBatch && cp4_request(kv_lane));
    if (lane == 0) {
      ctl.px_epoch = cp4_mask != 0u ? px_calls + 1ull : 0ull;
      ctl.cp4_mask = cp4_mask;
      if (cp4_mask != 0u)
        *cp4::epoch_word(p, cta) = px_calls + 1ull;
    }
    __syncwarp();
    // TOPK CTAs: the row's page-table entries into L2 (the selected pages are looked up after the
    // selection).
    if (lane == 1 && is_topk_cta(cta)) {
      const int row = topk_cta_row(cta), b = row / kRows;
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = (first + 15) & ~uintptr_t(15);
      const uintptr_t hi =
          (first + uintptr_t(visible_pages(ctl.kv[b], row % kRows)) * 4) & ~uintptr_t(15);
      if (hi > lo)
        prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
    }
    // Row CTAs: the token's RoPE row into L2 for the Q-head finish (its address depends on the
    // position: two dependent loads that would otherwise sit at the head of the finish).
    if (lane == 2 && is_row_cta(cta)) {
      const int64_t pos = __ldg(p.positions + cta);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.cos_sin + pos * kRotaryDim) : "memory");
    }
    // An owner's overflow-row token likewise (its Q heads are finished with the primary row's).
    if (lane == 3 && is_overflow_owner(cta)) {
      const int64_t pos = __ldg(p.positions + overflow_row(cta));
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.cos_sin + pos * kRotaryDim) : "memory");
    }
    // The head-norm gammas (q, k, qi, ki: two 128-byte lines each) into L2 at the entry: the Q-head
    // finish and the finishers read them only after PROJ, when HBM is busy with the KI fills / K, V
    // pages, and every row CTA's finish would otherwise wait for that one cold line behind them.
    if (lane >= 8 && lane < 16) {
      const __nv_bfloat16 *g = p.head_norm[(lane - 8) >> 1] + 64 * (lane & 1);
      asm volatile("prefetch.global.L2 [%0];" ::"l"(g) : "memory");
    }
    // An owner's overflow row: its page-table entries into L2 as well (its second TOPK copies them;
    // the requests of the overflow rows have no primary row on most CTAs, so nobody else brings
    // them in).
    if (lane == 4 && is_overflow_owner(cta)) {
      const int row = overflow_row(cta), b = row / kRows;
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      const uintptr_t lo = (first + 15) & ~uintptr_t(15);
      const uintptr_t hi =
          (first + uintptr_t(visible_pages(ctl.kv[b], row % kRows)) * 4) & ~uintptr_t(15);
      if (hi > lo)
        prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
    }
    if (lane == 0)
      score_work(ctl.kv, cta, p.tp_rank, &ctl.score);
    __syncwarp();
    {
      // Asynchronous 4-byte copies, all in flight at once (a long range's thousands of entries
      // would otherwise be a chain of dependent L2 round trips ahead of work_ready), in two groups:
      // the range's first kScoreHeadEntries entries (all the producer reads: its L2 prefetches and
      // first fills start once they landed, head_ready, not behind a 1M range's ~1800 entries),
      // then the rest (work_ready).
      const ScoreWork &w = ctl.score;
      const uint32_t dst = smem_u32(score_pages);
#pragma unroll 1
      for (int part = 0; part < 2; ++part) {
        for (int s = 0; s < w.segs; ++s) {
          // A CP4 segment: this rank's pages 4 j + rank.
          const int step = w.seg[s].cp4 ? kWorld : 1;
          const int *src = p.indexer_table + p.indexer_table_stride * w.seg[s].request +
                           step * w.seg[s].first + (w.seg[s].cp4 ? p.tp_rank : 0);
          const int local = w.seg[s].local, count = w.seg[s].count;
          const int split =
              min(count, max(0, kScoreHeadEntries - local)); // segment entries in the head
          for (int j = (part == 0 ? 0 : split) + lane; j < (part == 0 ? split : count); j += 32)
            cp_async_4(dst + 4u * uint32_t(local + j), src + step * j);
        }
        cp_async_commit();
      }
      cp_async_wait_group<1>(); // this lane's head copies
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&ctl.head_ready));
    cp_async_wait_all();
    // The multi-token mailbox generation: every CTA counts its multi-token calls once per call.
    if (lane == 0) {
      // The word is kept mod 3 (not a raw count): a raw u32 count repeats generation 0 at the 2^32
      // wrap (2^32 is not a multiple of 3). Reduced here, at the store, so the early read's round
      // trip still overlaps the staging above.
      const uint32_t mt_stage = mt_calls % uint32_t(mailbox::kGenerations);
      *oproj::mt_epoch_word(p, cta) = mt_stage;
      ctl.mt_stage = int(mt_stage);
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&ctl.work_ready));
    // Row CTAs of a short request (at most attn::kWarmPages pages): its K / V pages into L2 before
    // the selection is known (this row's share: pages r, r + 8, ..; a row that sees at most kTopK
    // pages: its pages beyond the first ring round), so the ring's copies after TOPK hit L2. At
    // most one page per lane, issued by the warp's lanes at once when SCORE starts (side_free;
    // their page-table entries are read before): SCORE's KI copies were requested first, and the
    // stream is past by the time TOPK polls the score records and copies the page tables (issued at
    // SCORE's end, it landed on them).
    int warm = -1;
    if (row_attn) {
      const int b = cta / kRows, visible = visible_pages(ctl.kv[b], cta % kRows);
      const bool all = visible <= kTopK;
      const int s = all ? kAttnSlots + lane : cta % kRows + kRows * lane;
      static_assert(kTopK - kAttnSlots <= 32 && attn::kWarmPages <= 32 * kRows,
                    "one warm page per lane");
      // A request longer than kTopK pages is warmed only when this CTA has no SCORE pages: the warm
      // stream would share HBM with SCORE's KI stream and still be in flight (its bulk prefetches
      // queued on the copy engine) when TOPK ends.
      if (s < (all || (visible <= attn::kWarmPages && ctl.score.pages == 0) ? visible : 0))
        warm = __ldg(p.kv_indices + p.kv_table_stride * b + s);
    }
    // SCORE's products are polled from SCORE's start on (the workers' first decode follows
    // side_free's arrival): until then the issue thread sleeps in the barrier wait (a polling
    // issuer would take issue slots from the workers' NORM / PROJ drain / finish).
    if (ctl.score.pages > 0)
      mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.side_free), 0u);
    if (warm >= 0)
      score::prefetch_kv_page(p, warm);
    __syncwarp();
    if (elect_one())
      score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                smem_u32(&ctl.mma_done[0]), 0);
    __syncwarp();
    // Row CTAs: the row's selected K / V pages beyond the first ring round into L2 ahead of the
    // producer's copies (issued by the idle issue thread: a bulk prefetch can stall its issuing
    // thread). When the row sees at most kTopK pages its selection (all of them) is known before
    // TOPK.
    if (elect_one() && row_attn) {
      // (A short request's pages were warmed when SCORE started: no prefetch of the selection.)
      constexpr int kWarmPages = attn::kWarmPages;
      const int visible = visible_pages(ctl.kv[cta / kRows], cta % kRows);
      // Then the row's QK / PV products (the selection is in shared memory once TOPK is done); a
      // row of a request longer than kWarmPages pages has its selected pages beyond the first ring
      // round prefetched into L2 in the issue loop's idle sweeps (a warmed request's pages are in
      // L2 already).
      mbar_wait<kDiag>(p, dl, 0x747u, smem_u32(&ctl.topk_done), 0u);
      int prior[kGroups] = {0, 0, 0, 0};
      const int own = attn_slots();
      // An owner's workers start the primary row once both selections are made: the overflow row's
      // pages join the idle sweeps' L2 prefetches (after the primary row's beyond the first ring
      // round).
      const int *pre = ctl.topk_phys + kAttnSlots;
      int npre =
          visible > kWarmPages || (visible > kTopK && ctl.score.pages > 0) ? kTopK - kAttnSlots : 0;
      if (owner) {
        mbar_wait<kDiag>(p, dl, 0x746u, smem_u32(&ctl.topk2_done), 0u);
        static_assert(offsetof(SharedControl, topk2_phys) ==
                          offsetof(SharedControl, topk_phys) + kTopK * sizeof(int),
                      "the overflow row's pages follow the primary row's");
        if (npre == 0)
          pre = ctl.topk2_phys;
        npre += kTopK;
      }
      // The primary row, then an owner's overflow row (its own Q tile; the groups' phases continue)
      // through one copy of the issue loop.
      const int nrows = owner ? 2 : 1;
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const int count = rr == 0 ? own : attn_slots2();
        if (rr > 0) {
#pragma unroll
          for (int g = 0; g < kGroups; ++g)
            prior[g] = attn::group_slots(own, g);
          // The overflow row's products start once its keys are decoded, after the primary row's
          // merge: until group 0's first slot (the first page in ring order) is ready the thread
          // sleeps in the barrier wait (polling would take issue slots from the merge's workers on
          // this warp's sub-partition).
          if (count > 0)
            mbar_wait<kDiag>(p, dl, 0x74bu, smem_u32(&ctl.attn_kready[0]), uint32_t(prior[0]) & 1u);
        }
        attn::issue_row_mma<kDiag>(p, dl, tmem, scratch_u32, rr == 0 ? attn::kQTile : attn::kQTile2,
                                   count, smem_u32(&ctl.attn_kready[0]),
                                   smem_u32(&ctl.attn_pready[0]), smem_u32(&ctl.attn_gqk[0]),
                                   smem_u32(&ctl.attn_gpv[0]), rr == 0 ? pre : nullptr,
                                   rr == 0 ? npre : 0, prior);
      }
    }
    __syncwarp();
    // OPROJ's products, once the workers moved the Wo blocks into tensor memory (after the CTA's
    // merges): the CTA's jobs in order, each one round of a tile on the CTA's own token half
    // (oproj_job).
    if (elect_one() && oproj)
      oproj::issue_oproj<kDiag>(p, dl, tmem, scratch_u32, ring.base, ctaid_x(),
                                smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_sfa_full),
                                smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.o_acc),
                                smem_u32(&ctl.o_img_free), smem_u32(&ctl.o_acc_free),
                                smem_u32(&ctl.o_wbuf_full[0]), smem_u32(&ctl.o_wbuf_free[0]));
    __syncwarp();
  } else {
    // This CTA's indexer / cache head-finisher task (none: nh = 0).
    const FinishTask task = finish_task(cta);
    const bool finish = task.nh != 0; // all 16 worker warps (see proj::fin_token)
    // ---- NORM (one or two tokens on the last kNormCtas CTAs; independent of every other CTA) ----
    if (norm_cta) {
      const int token = cta - kNormCtaBase;
      // Two tokens: concurrently, one per half of the workers.
      if (norm_pair)
        proj::norm_token_pair(p, scratch, token, tid, lane, norm_in, &ctl.norm_published);
      else
        proj::norm_token(p, scratch, token, tid, warp, lane, norm_in, &ctl.norm_published);
    }
    // The finisher's per-token inputs (gammas, slot, RoPE row) depend on no CTA: loaded after NORM
    // (the RoPE row's address depends on a position load; waited before NORM it would hold up the
    // XqReady arrival).
    proj::FinInputs fin;
    if (finish && proj::fin_active(task, warp))
      proj::fin_prefetch(p, proj::fin_token(task, warp), lane, fin);
    // ---- PROJ: the accumulator as partial records ----
    if (proj) {
      proj::run_proj<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.w_full[0]),
                            smem_u32(&ctl.w_free[0]), smem_u32(&ctl.sfa_full),
                            smem_u32(&ctl.acc_part), warp, lane);
      proj::store_partials(p, tmem, it, warp, lane);
      // The head finishers acquire this counter, then read the partials: one release per (head, K
      // split).
      worker_sync();
      if (tid == 0) {
        uint64_t *w[1] = {Counter::at(p.arena, arena::kCntPartReady0 + it.head).word};
        release_counters(w, 1);
      }
    }
    // ---- head finishers: QI / KI, then K / V of a request group (finisher CTAs); the row's 16 Q
    // heads (row CTAs), then an owner's overflow row's (both into their Q stashes) ---- A call
    // without history pages (no SCORE page reads the KI rows or waits for KiReady): the finisher's
    // KI phase runs after its rows and OPROJ jobs (idx_finish_ki, ahead of FINAL).
    if (finish)
      proj::idx_finish<kDiag>(p, dl, task, fin, ctl.epoch, tag, smem_u32(&ctl.px_epoch),
                              smem_u32(&ctl.head_ready), tid, proj::no_history_pages(p, lane));
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const bool score_items = ctl.score.pages > 0;
    // A row CTA's QI records (its SCORE range's tiles) are loaded before its Q-head finish and
    // staged after it: the loads' L2 round trip overlaps the finish (the QI finishers usually
    // published them by then).
    uint4 qi_rec = make_uint4(0u, 0u, 0u, 0u);
    if (score_items)
      qi_rec = score::qi_rec_load(p, ctl.score, tid);
    if (is_row_cta(cta))
      proj::finish_row_q<kDiag>(p, dl, scratch, cta, overflow_row(cta), is_overflow_owner(cta),
                                ctl.epoch, tid);
    // ---- SCORE: the range's pages on the four worker groups ----
    if (score_items) {
      score::stage_qi_tiles<kDiag>(p, dl, scratch, ctl.score, tag, ctl.px_epoch, tid, qi_rec);
      if (tid == 0)
        mbar_arrive(smem_u32(&ctl.side_free)); // stage_qi_tiles joined the workers
      score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages,
                                smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), ctl.epoch,
                                tag, ctl.px_epoch, warp / kGroupWarps, warp % kGroupWarps, lane);
    }
    // Every group has left SCORE (its KI buffers in the ring's region and the scratch): the
    // producer may fill the ring with ATTN pages or Wo blocks, TOPK may use the scratch.
    worker_sync();
    if (tid == 0)
      mbar_arrive(smem_u32(&ctl.ring_free));
    // ---- TOPK: the primary row (row CTAs), then an owner's overflow row (both into shared memory)
    // ---- One copy of the selection code for both rows (an owner's second pass runs warm in the
    // instruction cache).
    if (is_topk_cta(cta)) {
      const int row0 = topk_cta_row(cta), orow = overflow_row(cta);
      // An owner selects its rows one after the other on all the workers: the primary row's pages
      // stream (topk_done) while the overflow row is selected, so its first ring round has landed
      // when ATTN starts.
      const int nsel = is_overflow_owner(cta) ? 2 : 1;
#pragma unroll 1
      for (int rr = 0; rr < nsel; ++rr) {
        const int row = rr == 0 ? row0 : orow;
        if (rr > 0)
          worker_sync(); // the primary selection's scratch has been read
        score::topk_row<kDiag>(p, dl, scratch, row, ctl.kv[row / kRows], tag, ctl.px_epoch, tid,
                               rr == 0 ? ctl.topk_logical : ctl.topk2_logical,
                               rr == 0 ? ctl.topk_phys : ctl.topk2_phys,
                               rr == 0 ? smem_u32(&ctl.topk_done) : smem_u32(&ctl.topk2_done));
      }
    }
    // ---- ATTN: the row's selected pages on the four worker groups, then COMBINE: the row's 16
    // splits merged in this CTA (MXFP8 o_out / o_sf_out, read back by OPROJ's TMA after the OReady
    // counter of its round) ----
    int item_next =
        0; // ATTN ring items of this CTA so far (the primary row's, then an owner's overflow row's)
    if (row_attn) {
      worker_sync(); // the selections are in shared memory; the TopK scratch may be reused
      attn::copy_row_q(scratch, tid, owner);
      const int g = warp / kGroupWarps;
      // The primary row, then an owner's overflow row through one copy of the row code (the
      // second pass runs warm in the instruction cache): its pages follow in the ring, its splits
      // reuse the primary row's tensor-memory accumulators (the primary merge has read them) and
      // the groups' barrier phases continue.
      const int nrows = owner ? 2 : 1;
      int prior = 0; // this group's slots of the earlier row
#pragma unroll 1
      for (int rr = 0; rr < nrows; ++rr) {
        const int row = rr == 0 ? cta : overflow_row(cta);
        const int *logical = rr == 0 ? ctl.topk_logical : ctl.topk2_logical;
        int slots = 0;
        for (int s = 0; s < kTopK; ++s)
          slots += logical[s] >= 0 ? 1 : 0;
        if (rr > 0)
          tc_fence_after();
        attn::run_row_items<kDiag>(p, dl, pages, scratch, tmem, logical, slots, ctl.kv[row / kRows],
                                   row % kRows, uint32_t(item_next), smem_u32(&ctl.attn_gqk[g]),
                                   smem_u32(&ctl.attn_gpv[g]), smem_u32(&ctl.attn_kready[g]),
                                   smem_u32(&ctl.attn_pready[g]), g, warp % kGroupWarps, lane,
                                   prior);
        // Every group's softmax partials of the row are written: the merge weights are formed while
        // the groups' last PV products run, then each group waits its own.
        worker_sync();
        attn::merge_weights(p, scratch, slots, tid, lane);
        if (attn::group_slots(slots, g) > 0)
          mbar_wait<kDiag>(p, dl, 0x77cu + uint32_t(g), smem_u32(&ctl.attn_gpv[g]),
                           attn::last_pv_parity(slots, g, prior));
        tc_fence_before();
        // Every PV product is complete (each group waited its own) and the weights are written.
        worker_sync();
        tc_fence_after();
        attn::merge_accumulate(p, scratch, tmem, row, slots, warp, lane);
        // The merge's tensor-memory reads precede the overflow row's products and OPROJ's copies.
        tc_fence_before();
        item_next += slots;
        prior += attn::group_slots(slots, g);
        // o_out / o_sf_out are read back by OPROJ's TMA after the round's counter (its proxy
        // fence).
        worker_sync();
        if (tid == 0)
          Counter::at(p.arena, arena::oready_counter(row / kRoundTokens, (row / 64) % 2))
              .arrive_one();
      }
    }
    // ---- OPROJ: the Wo blocks into tensor memory, the MMAs (issue warp), then the accumulator
    // reduced / published by the 16 worker warps ----
    if (oproj) {
      // The CTA's ATTN work (its rows' merges) is over: the producer may load round 0's O image
      // into the scratch (its OReady counter alone does not cover an owner's second row).
      worker_sync();
      if (tid == 0)
        mbar_arrive(smem_u32(&ctl.o_scratch_free));
      tc_fence_after(); // after the barrier that closed the CTA's earlier tensor-memory accesses
                        // (ATTN / SCORE)
      // The CTA's jobs (config.cuh oproj_job): a job that loads its Wo item moves its 8 blocks from
      // the ring into tensor memory (the previous job's products are complete: publish_job waited
      // its accumulator) and releases their ring items; the products are issued by the issue warp.
      // The job list is re-derived from the CTA index here (not held in registers from the entry
      // through SCORE / TOPK / ATTN).
      const int octa = ctaid_x(), jobs = oproj_jobs(octa);
      uint32_t wo_item = attn_item0; // (ATTN's pages went through their own ring)
#pragma unroll 1
      for (int k = 0; k < jobs; ++k) {
        const OprojJob job = oproj_job(octa, k);
        if (!job.reuse) {
          oproj::wo_to_tmem<kDiag>(p, dl, ring, tmem, wo_item, warp, lane);
          tc_fence_before();
          worker_sync(); // the Wo blocks are in tensor memory: the producer may load an O image
                         // into the ring's region
          if (tid == 0) {
            for (int i = 0; i < kOprojBlocks / kBlocksPerSlot; ++i)
              ring_release(ring, wo_item + uint32_t(i));
            mbar_arrive(smem_u32(&ctl.o_wo_moved));
          }
          wo_item += uint32_t(kOprojBlocks / kBlocksPerSlot);
        }
        oproj::publish_job<kDiag>(p, dl, scratch, tmem, job, k, ctl.mt_stage, smem_u32(&ctl.o_acc),
                                  smem_u32(&ctl.o_acc_free), smem_u32(&ctl.o_pub_free), tid, warp,
                                  lane, octa, k == jobs - 1);
      }
    }
    // A finisher's KI phase left to after its rows (the same decision as idx_finish's, on the
    // shared copy of kv).
    if (finish_task(ctaid_x()).nh != 0 && proj::no_history_pages(ctl.kv, lane))
      proj::idx_finish_ki<kDiag>(p, dl, finish_task(ctaid_x()), ctl.epoch, tag, tid);
    // ---- FINAL: tokens cta - kFinalCtaBase (and + kFinalCtas) ----
    if (is_final_cta(cta)) {
      if (final_pair(cta)) {
        // Two tokens concurrently, one per half of the workers.
        oproj::final_token_pair<kDiag>(p, dl, scratch, cta - kFinalCtaBase, ctl.mt_stage, tid,
                                       lane);
      } else if (tid < oproj::kFinalThreads) {
        const int n = final_tokens(cta);
        for (int i = 0; i < n; ++i) {
          if (i > 0)
            oproj::final_sync(); // the previous token's warp sums and gammas were read
          oproj::final_token<kDiag>(p, dl, scratch, cta - kFinalCtaBase + kFinalCtas * i,
                                    ctl.mt_stage, tid, warp, lane, 11u, oproj::kWarpSq,
                                    oproj::kFinalGamma);
        }
      }
    }
  }

  // Nothing asynchronous outstanding at exit: this thread's mailbox bulk copies (unicast tiles of
  // OPROJ) are complete.
  oproj::bulk_wait_all();
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

} // namespace mega_attention_b17_32_long::MEGA_ATTENTION_NS
