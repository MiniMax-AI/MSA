/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The persistent tensor-core mega kernel (13 to 16 requests per call). The producer warp
// streams the CTA's weight blocks into the shared-memory ring, the two issue warps drive the tensor
// cores and the 16 worker warps run NORM, the activation staging, the accumulator epilogue and the
// head finish of the CTA's roles.
#pragma once

#include "../collective/tc_oproj.cuh"
#include "../collective/tc_proj.cuh"

namespace mega_attention_b13_16::MEGA_ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full;    // the PROJ item's weight scale atoms landed (one transaction count)
  uint64_t act_full[2]; // PROJ activation: [0] box 0 (4 K blocks) + every scale atom, [1] box 1
  uint64_t box_free;    // PROJ weight blocks 4..7 are in tensor memory (slots 2..3 take box 1)
  uint64_t acc_part;    // the PROJ item's accumulator is complete (tensor-core commit)
  uint64_t dq_ready[kGroups * kScoreStages]; // SCORE: the group's four warps decoded a page into
                                             // operand stage s
  uint64_t
      mma_done[kGroups * kScoreStages]; // SCORE: the group's page product is in accumulator stage s
  uint64_t work_ready;  // kv, the SCORE range and the mailbox generation are in shared memory
  uint64_t pages_ready; // the SCORE range's physical KI pages are in shared memory (32 arrivals:
                        // issue warp)
  uint64_t ki_full[kKiBufs]; // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t qi_staged;        // the workers staged the QI tiles (SCORE's first products wait for it)
  uint64_t parts_stored;     // PROJ CTAs: the item's FP32 partials are stored and released
  uint64_t o_sfa_full;       // OPROJ: as sfa_full for the Wo item
  uint64_t o_wo_moved; // OPROJ: the Wo blocks are in tensor memory (the ring may take the O image)
  uint64_t
      attn_mma_done; // OPROJ: every ATTN product of the CTA is complete (issue thread's commit)
  uint64_t
      attn_mma_done2; // OPROJ: every ATTN product of groups 2, 3 is complete (second issue thread)
  uint64_t o_merge_done;   // OPROJ: the CTA's merge has read the split columns (workers)
  uint64_t o_pair_full[8]; // OPROJ queue slot n: the pair's O image boxes and B-scale atoms landed
  uint64_t o_pair_mma[8];  // OPROJ queue slot n: the pair's products are in the accumulator
  int o_pair_id[8];        // OPROJ queue slot n: the request pair
  uint64_t o_batch_full; // OPROJ (eight pairs, batched issue): the full-token B-scale atoms landed
  uint64_t o_decided; // OPROJ (eight pairs): the issue thread chose batched or per-pair (o_batched)
  int o_batched;
  uint64_t x_full[8]; // OPROJ: the partner split's chunk of pair q landed in this CTA's exchange
                      // buffer (4096 bytes)
  uint64_t x_ready; // OPROJ: the partner's exchange buffers are free (the partner's remote arrival)
  uint64_t topk_done; // row CTAs: the row's 16 selected pages are in topk_logical / topk_phys (16
                      // arrivals)
  uint64_t epoch;
  uint32_t tmem_base;
  int topk_logical[kTopK]; // the row's selected logical pages, ascending (-1 padded: the valid
                           // slots are a prefix)
  int topk_phys[kTopK];
  uint64_t norm_landed;    // NORM CTAs: the layer-input loads landed (one arrival)
  uint64_t norm_published; // NORM CTAs: the tokens are published, XqReady released (one arrival)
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
  uint64_t attn_full[kTopK];  // ATTN: the row's K / V page j landed (producer's transaction count;
                              // one phase)
  uint64_t attn_freed[kTopK]; // ATTN: page j decoded by its group, its buffer free (one release;
                              // one phase)
  int mt_stage;               // multi-token mailbox generation of this call (OPROJ publish, FINAL)
  uint32_t cp4mask;  // requests scored CP4 (context-parallel indexer mode): bit b (work_ready)
  int o_index;       // this CTA's OPROJ item in this call (oproj_index_rt; -1: none; work_ready)
  uint64_t px_epoch; // the call's peer-exchange epoch (context-wide; 0 when the region is unused)
};

// The producer lane: the item's weight scale atoms (one bulk copy) and its weight blocks, two K128
// blocks per ring slot, then, once every NORM CTA has published, the activation image of the item's
// first 4 K blocks (one TMA box, 128B swizzle) and its scale atoms. The item streams its weight
// blocks 4..7 (ring slots 2..3) first: the issue thread moves them into tensor memory before ring
// slots 2..3 can take the activation's box 1, the longest chain of the item, while blocks 0..3
// still land. On a NORM CTA the weights wait until the NORM loads have landed: HBM serves
// outstanding copies fairly, so 15.7 MB of weights issued at the entry would delay the small
// layer-input reads at the head of the critical path.
template <bool kDiag>
__device__ __forceinline__ void
produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, SharedControl &ctl,
             uint32_t scratch_u32, const ProjItem &it, bool norm_cta, uint64_t epoch) {
  const uint64_t policy = l2_evict_first();
  const uint32_t tile_sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  // A NORM CTA prefetches its weights into L2 once its NORM loads landed and copies them into the
  // ring only once it has published its tokens (norm_published): a 128 KB stream into the SM while
  // the NORM stores drain delays the XqReady arrival's release fence. K block of the item's i-th
  // weight slot: blocks 4..7 first.
  auto slot_block = [&](int i) { return (i + kXqBoxBlocks) % it.blocks; };
  if (norm_cta) {
    mbar_wait<kDiag>(p, dl, 0x7d0u, smem_u32(&ctl.norm_landed), 0u);
    for (int i = 0; i < it.blocks; i += kBlocksPerSlot)
      tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + slot_block(i));
    prefetch_l2(p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes,
                tile_sf_bytes);
    mbar_wait<kDiag>(p, dl, 0x7d1u, smem_u32(&ctl.norm_published), 0u);
  }
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), tile_sf_bytes);
  bulk_g2s(scratch_u32 + kWeightScale,
           p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, tile_sf_bytes,
           smem_u32(&ctl.sfa_full), policy);
  for (int i = 0; i < it.blocks; i += kBlocksPerSlot) {
    const int b = slot_block(i);
    const uint32_t item = uint32_t(b / kBlocksPerSlot);
    const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
    ring_expect(ring, item, kSlotBytes);
    tma_load_3d(slot, &p.tm_proj, 0, it.head * kTileM, it.block0 + b, ring.full_bar(item), policy);
  }
  Counter::at(p.arena, (arena::kTwoXqReadyCopies && (ctaid_x() & 1)) ? arena::kCntXqReady1
                                                                     : arena::kCntXqReady)
      .spin<kDiag>(p, dl, 0x300u, uint64_t(kNormCtas) * epoch);
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last(); // every head tile reads the same activation blocks
  const uint32_t act = smem_u32(&ctl.act_full[0]);
  mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128) +
                                 uint32_t(it.blocks) * kSfAtomBytes);
  tma_load_3d(scratch_u32 + kActImage, &p.tm_xq, 0, 0, it.block0, act, keep);
  bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kSfAtomBytes,
           uint32_t(it.blocks) * kSfAtomBytes, act, keep);
  // Box 1 (blocks 4..7) into ring slots 2..3 once the weight blocks 4..7 moved to tensor memory.
  mbar_wait<kDiag>(p, dl, 0x31au, smem_u32(&ctl.box_free), 0u);
  const uint32_t act1 = smem_u32(&ctl.act_full[1]);
  mbar_arrive_expect_tx(act1, uint32_t(kXqBoxBlocks * kTokens * 128));
  tma_load_3d(ring.base + 2u * kSlotBytes, &p.tm_xq, 0, 0, it.block0 + kXqBoxBlocks, act1, keep);
}

// Clusters of two CTAs: the two K splits of an OPROJ tile (consecutive CTAs 2 c, 2 c + 1 of the
// OPROJ set) exchange their partial chunks through distributed shared memory
// (oproj::reduce_publish_pairs); no other OP uses the cluster.
static_assert(kOprojRowCtas % 2 == 0 && kTokens % 2 == 0 && kGrid % 2 == 0,
              "the OPROJ splits of a tile form one cluster");
template <bool kDiag>
__global__ __cluster_dims__(2, 1, 1)
    __launch_bounds__(kBlock, 1) void mega_attention_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = dyn_smem + ((1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u);
  uint8_t *scratch = ring_mem + kRingBytes;
  const uint32_t scratch_u32 = smem_u32(scratch);
  const int cta = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const ProjItem it = proj_item(cta);
  const bool proj = has_proj_item(cta);
  // This call's OPROJ item (ctl.o_index, written with the SCORE range before work_ready: every use
  // below follows it).
  bool oproj = false;
  ProjItem oit{0, 0, 0, 0};
  auto load_oproj = [&]() {
    const int oi = ctl.o_index;
    oproj = oi >= 0;
    oit = oproj_item_at(oi >= 0 ? oi : 0);
  };
  // Ring items: the PROJ weight slots, then OPROJ's Wo blocks (SCORE's KI buffers and ATTN's K / V
  // page buffers overlay the same region outside the item sequence).
  const uint32_t attn_item0 = proj ? uint32_t(proj_slots(it)) : 0u;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  // Row CTAs: the row's TOPK and ATTN (row = cta); attn_slots() = the row's selected pages.
  const bool row_attn = is_row_cta(cta);
  auto attn_slots = [&]() {
    int n = 0;
    if (row_attn)
      for (int s = 0; s < kTopK; ++s)
        n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };

  if (tid == kProducerWarp * 32) {
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.sfa_full), 1);
    mbar_init(smem_u32(&ctl.act_full[0]), 1);
    mbar_init(smem_u32(&ctl.act_full[1]), 1);
    mbar_init(smem_u32(&ctl.box_free), 1);
    mbar_init(smem_u32(&ctl.acc_part), 1);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.pages_ready), 32);
    for (int s = 0; s < kKiBufs; ++s)
      mbar_init(smem_u32(&ctl.ki_full[s]), 1);
    mbar_init(smem_u32(&ctl.qi_staged), 1);
    mbar_init(smem_u32(&ctl.norm_landed), 1);
    mbar_init(smem_u32(&ctl.norm_published), 1);
    mbar_init(smem_u32(&ctl.parts_stored), 1);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
      mbar_init(smem_u32(&ctl.attn_kready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.attn_pready[g]), kGroupWarps);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);
    for (int j = 0; j < kTopK; ++j) {
      mbar_init(smem_u32(&ctl.attn_full[j]), 1);
      mbar_init(smem_u32(&ctl.attn_freed[j]),
                kGroupWarps); // one release per warp of the decoding group
    }
    mbar_init(smem_u32(&ctl.ring_free), 1);
    mbar_init(smem_u32(&ctl.o_sfa_full), 1);
    mbar_init(smem_u32(&ctl.o_wo_moved), 1);
    mbar_init(smem_u32(&ctl.attn_mma_done), 1);
    mbar_init(smem_u32(&ctl.attn_mma_done2), 1);
    mbar_init(smem_u32(&ctl.o_merge_done),
              kWorkerWarps); // one arrival per worker warp (or kWorkerWarps at once)
    for (int n = 0; n < 8; ++n) {
      mbar_init(smem_u32(&ctl.o_pair_full[n]), 1);
      mbar_init(smem_u32(&ctl.o_pair_mma[n]), 1);
      // The partner's 4096 bytes of pair n complete the phase (st.async complete_tx; this arrival
      // expects them).
      mbar_init(smem_u32(&ctl.x_full[n]), 1);
      mbar_arrive_expect_tx(smem_u32(&ctl.x_full[n]), oproj::kXBufPair);
    }
    mbar_init(smem_u32(&ctl.x_ready), 1);
    mbar_init(smem_u32(&ctl.o_batch_full), 1);
    mbar_init(smem_u32(&ctl.o_decided), 1);
    for (int g = 0; g < kGroups * kScoreStages; ++g) {
      mbar_init(smem_u32(&ctl.dq_ready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.mma_done[g]), 1);
    }
    mbar_fence_init();
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_xq);
    prefetch_tensormap(&p.tm_ki);
    prefetch_tensormap(&p.tm_k);
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_o);
  }
  if (warp == kMmaWarp)
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  // NORM CTAs: the layer-input loads of the task are issued before the setup barrier.
  const bool norm_cta = cta >= kNormCtaBase;
  proj::NormLoads norm_in;
  if (norm_cta && tid < kWorkerThreads)
    proj::norm_load(p, cta - kNormCtaBase, tid, norm_in);
  // A runner's arena is cold in L2 at its call (the other runners' calls and streams pass in
  // between): the lines this call reads back after partial-sector stores (a read of a partly
  // written sector waits for an HBM fill) or polls with many arrivals go to L2 at the entry: the
  // NORM CTAs' scale bytes (activation atoms, bulk-copied by PROJ), the counter lines, the merges'
  // scale bytes (the request pairs' B-scale atoms and the full-token atoms, bulk-copied by OPROJ).
  if (tid == 32) {
    if (cta == 0) {
      prefetch_l2(p.arena + arena::kCounters, uint32_t(arena::kCounterLines * arena::kLine));
      prefetch_l2(p.arena + arena::kOPairSf, uint32_t(arena::kOPairSfBytes));
      prefetch_l2(p.o_sf_out, uint32_t(kHeads * kSfAtomBytes));
    }
    if (norm_cta && cta == kNormCtaBase)
      prefetch_l2(p.arena + arena::kXqAtoms, uint32_t(arena::kXqAtomsBytes));
  }
  if (tid == 0) {
    uint64_t *epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
    ctl.epoch = *epoch_word + 1ull;
    *epoch_word = ctl.epoch;
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // Every thread's cluster arrival (the barrier initialization above is released at cluster scope);
  // the OPROJ workers wait for the partner's arrivals before their first distributed shared-memory
  // access, every other thread at the end.
  asm volatile("barrier.cluster.arrive.relaxed;" ::: "memory");
  bool cluster_waited = false;
  const uint32_t tmem = ctl.tmem_base;
  const uint32_t tag = uint32_t(ctl.epoch);
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const attn::AttnBufs abufs{smem_u32(ring_mem), smem_u32(&ctl.attn_full[0]),
                             smem_u32(&ctl.attn_freed[0])};
  const score::KiRing ki{smem_u32(ring_mem), smem_u32(&ctl.ki_full[0])};

  if (warp == kProducerWarp) {
    if (lane == 0) {
      if (proj)
        produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it, cta >= kNormCtaBase, ctl.epoch);
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      // A NORM CTA without a PROJ item streams its KI pages only once its tokens are published (as
      // the weights of produce_proj: data streamed into the SM would delay the XqReady arrival's
      // release).
      if (!proj && cta >= kNormCtaBase)
        mbar_wait<kDiag>(p, dl, 0x7d2u, smem_u32(&ctl.norm_published), 0u);
      mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.pages_ready), 0u);
      // A PROJ CTA whose SCORE range has fewer than kLongRangePages pages streams it only once its
      // partials are stored and released: its first fill still lands before the QI tiles, and it
      // shares the memory system neither with the partials' stores and their release fence (the
      // head of the QI chain that gates every CTA's SCORE) nor with the projection weights' tail. A
      // longer range streams at once: its first pages carry the stream past SCORE's start.
      if (proj && ctl.score.pages < kLongRangePages)
        mbar_wait<kDiag>(p, dl, 0x74bu, smem_u32(&ctl.parts_stored), 0u);
      score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, attn_item0,
                                  ctl.epoch);
      // Then the products of worker groups 2 and 3 (the issue thread serves groups 0 and 1).
      if (score::range_cp4(ctl.score))
        score::issue_score<kDiag, true>(p, dl, tmem, scratch_u32, ctl.score,
                                        smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), 2,
                                        smem_u32(&ctl.qi_staged));
      else
        score::issue_score<kDiag, false>(p, dl, tmem, scratch_u32, ctl.score,
                                         smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), 2,
                                         smem_u32(&ctl.qi_staged));

      // The row's selected K / V pages through the ring, once TOPK has selected them. A row that
      // sees at most kTopK pages selects all of them: on a CTA without SCORE pages (nothing of
      // SCORE in the ring's region) they stream at once, without waiting for the workers' TOPK.
      int slots = 0;
      const int row_b = cta / kRows,
                row_visible = row_attn ? visible_pages(ctl.kv[row_b], cta % kRows) : 0;
      if (row_attn && row_visible <= kTopK && ctl.score.pages == 0) {
        slots = row_visible;
        attn::wait_ring_released<kDiag>(p, dl, ring, attn_item0);
        // As a short SCORE range's KI pages: a PROJ CTA's copies wait until its partials are stored
        // and released.
        if (proj)
          mbar_wait<kDiag>(p, dl, 0x74cu, smem_u32(&ctl.parts_stored), 0u);
        attn::produce_row_pages<kDiag>(p, dl, abufs, ctl.kv[row_b], nullptr, nullptr, slots,
                                       ctl.epoch, row_b);
        mbar_wait<kDiag>(p, dl, 0x744u, smem_u32(&ctl.ring_free), 0u);
      } else {
        // The ring's region holds SCORE's KI buffers until every worker left SCORE (row CTAs:
        // implied by TOPK).
        mbar_wait<kDiag>(p, dl, 0x744u, smem_u32(&ctl.ring_free), 0u);
        if (row_attn) {
          // The row's slot count is known before TOPK (its valid slots: min(visible, kTopK)), and a
          // CTA with SCORE pages had its ring region released for its KI buffers (produce_score),
          // whose TOPK threads also copy the first buffer round's pages (early_page): after
          // topk_done the producer goes straight to its first own copy.
          const bool scored = ctl.score.pages > 0;
          slots = row_visible < kTopK ? row_visible : kTopK;
          if (!scored)
            attn::wait_ring_released<kDiag>(p, dl, ring, attn_item0);
          mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
          attn::produce_row_pages<kDiag>(p, dl, abufs, ctl.kv[row_b], ctl.topk_logical,
                                         ctl.topk_phys, slots, ctl.epoch, -1, scored);
        }
      }
      // The item's Wo blocks and scale atoms into L2 once every ATTN page of the row is in flight
      // (the ring copies of the Wo blocks follow the last pages' release and then hit L2 instead of
      // HBM).
      load_oproj();
      if (oproj)
        oproj::prefetch_wo(p, oit);
      // OPROJ's Wo blocks follow PROJ's ring items once every K / V page was freed.
      attn::drain_row_pages<kDiag>(p, dl, abufs, slots);
      if (oproj)
        oproj::produce_oproj<kDiag>(
            p, dl, ring, scratch_u32, oit, attn_item0, smem_u32(&ctl.o_sfa_full),
            smem_u32(&ctl.o_pair_full[0]), ctl.o_pair_id, smem_u32(&ctl.o_wo_moved),
            smem_u32(&ctl.o_batch_full), smem_u32(&ctl.o_decided), &ctl.o_batched, ctl.epoch);
    }
  } else if (warp == kMmaWarp) {
    // The request lengths, this CTA's SCORE range and the mailbox generation (work_ready: the row
    // CTAs' Q-head finish and SCORE's QI records wait for it), then the range's physical KI pages
    // (pages_ready: the producer's first fills and the groups' refills). The loads of one step are
    // issued together: work_ready costs one L2 round trip at every kv (the page list, up to ~1000
    // entries per CTA at long kv, follows it in pages_ready).
    if (lane < kBatch)
      ctl.kv[lane] = __ldg(p.kv_len + lane);
    // The multi-token mailbox generation: every CTA counts its multi-token calls once per call.
    uint32_t calls = 0u;
    const bool counts_calls = lane == 3;
    if (counts_calls)
      calls = *oproj::mt_epoch_word(p, cta) + 1u;
    // Row CTAs: the token's position for the RoPE-row hint below.
    int64_t pos = 0;
    if (lane == 2 && is_row_cta(cta))
      pos = __ldg(p.positions + cta);
    // This CTA's peer-exchange call counter (context-wide epoch), loaded with the lengths; advanced
    // only by a call with a CP4 request (below).
    uint64_t px_calls = 0ull;
    if (lane == 31 && cp4::px_on(p))
      px_calls = *cp4::counter_word(p, cta);
    __syncwarp();
    if (lane == 0) {
      const uint32_t cp4 = cp4::request_mask(p, ctl.kv);
      ctl.cp4mask = cp4;
      ctl.o_index = oproj_index_rt(cta, cp4);
      score_work(ctl.kv, cp4, p.tp_rank, cta, &ctl.score);
    }
    if (counts_calls) {
      // Kept mod 3, not as a raw count: a raw u32 count repeats generation 0 at the 2^32 wrap (2^32
      // is not a multiple of 3).
      *oproj::mt_epoch_word(p, cta) = calls % uint32_t(mailbox::kGenerations);
      ctl.mt_stage = int(calls % uint32_t(mailbox::kGenerations));
    }
    __syncwarp();
    if (lane == 31) {
      // A call with a CP4 request (every rank and CTA decides it from this call's kv) uses the
      // peer-exchange region: every CTA of every rank advances its own counter once, so all hold
      // the same count (the call's epoch, never 0); px_epoch 0: the region is unused in this call.
      const bool uses_px = ctl.cp4mask != 0u;
      ctl.px_epoch = uses_px ? px_calls + 1ull : 0ull;
      if (uses_px)
        *cp4::counter_word(p, cta) = px_calls + 1ull;
    }
    __syncwarp();
    if (lane == 0)
      mbar_arrive(smem_u32(&ctl.work_ready));
    load_oproj();
    // Row CTAs: the token's RoPE row into L2 for the Q-head finish (its address depends on the
    // position: two dependent loads that would otherwise sit at the head of the finish).
    if (lane == 2 && is_row_cta(cta))
      asm volatile("prefetch.global.L2 [%0];" ::"l"(p.cos_sin + pos * kRotaryDim) : "memory");
    // The range's physical KI pages: every entry of the lane in flight at once (cp.async), then the
    // lane's arrival.
    const ScoreWork &w = ctl.score;
    for (int s = 0; s < w.segs; ++s)
      for (int j = lane; j < w.seg[s].count; j += 32)
        cp_async_4(smem_u32(score_pages + w.seg[s].local + j),
                   p.indexer_table + p.indexer_table_stride * w.seg[s].request +
                       score::seg_page(w.seg[s], w.seg[s].first + j, p.tp_rank));
    cp_async_wait_all();
    mbar_arrive(smem_u32(&ctl.pages_ready));
    // A TOPK row's score records into L2 as well (SCORE writes them as 8-byte records, several CTAs
    // per sector; the selection polls them): the head-sharded row's history pages, a CP4 row's
    // items of each index head.
    if (lane == 4 && is_topk_cta(cta)) {
      const int row = topk_cta_row(cta), b = row / kRows,
                n = visible_pages(ctl.kv[b], row % kRows) - 1;
      if (n >= kTopK) {
        if ((ctl.cp4mask >> b) & 1u) {
          const uint32_t bytes = (uint32_t(cp4_items(n, p.tp_rank)) * 8u + 15u) & ~15u;
          for (int h = 0; h < kWorld; ++h)
            prefetch_l2(score::score_rec(p, row, score::cp4_slot(h, 0)), bytes);
        } else {
          prefetch_l2(score::score_rec(p, row, 0), (uint32_t(n) * 8u + 15u) & ~15u);
        }
      }
    }
    // A PROJ CTA's first fill into L2 once every NORM CTA has published (the projection weights are
    // in flight or landed), while its PROJ chain runs: ranges with a CP4 segment
    // (score::prefetch_first_fill).
    if (proj && score::range_cp4(ctl.score) && ctl.score.pages >= score::kPrefetchMinPages) {
      if (lane == 0)
        Counter::at(p.arena, (arena::kTwoXqReadyCopies && (cta & 1)) ? arena::kCntXqReady1
                                                                     : arena::kCntXqReady)
            .spin<kDiag>(p, dl, 0x7a0u, uint64_t(kNormCtas) * ctl.epoch);
      __syncwarp(); // (also orders every lane's page-list entries, cp.async-complete above, for the
                    // other lanes)
      score::prefetch_first_fill(p, ctl.score, ctl.kv, score_pages, lane);
    }
    if (elect_one()) {
      // TOPK CTAs: the row's page-table entries into L2 near the end of this CTA's SCORE range
      // (issue_score; at once without SCORE pages). The selected pages are looked up from the
      // shared-memory copy of copy_row_table.
      const void *pt = nullptr;
      uint32_t pt_bytes = 0u;
      if (is_topk_cta(cta)) {
        const int row = topk_cta_row(cta), b = row / kRows;
        const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
        const uintptr_t lo = (first + 15) & ~uintptr_t(15);
        const uintptr_t hi =
            (first + uintptr_t(visible_pages(ctl.kv[b], row % kRows)) * 4) & ~uintptr_t(15);
        if (hi > lo) {
          pt = reinterpret_cast<const void *>(lo);
          pt_bytes = uint32_t(hi - lo);
        }
      }
      if (score::range_cp4(ctl.score))
        score::issue_score<kDiag, true>(p, dl, tmem, scratch_u32, ctl.score,
                                        smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), 0,
                                        smem_u32(&ctl.qi_staged), pt, pt_bytes);
      else
        score::issue_score<kDiag, false>(p, dl, tmem, scratch_u32, ctl.score,
                                         smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), 0,
                                         smem_u32(&ctl.qi_staged), pt, pt_bytes);
    }
    __syncwarp();
    // Row CTAs: the row's selected K / V pages beyond the first ring round into L2 ahead of the
    // producer's copies (issued by the idle issue thread: a bulk prefetch can stall its issuing
    // thread). When the row sees at most kTopK pages its selection (all of them) is known before
    // TOPK.
    if (elect_one() && row_attn) {
      const int row = cta, b = row / kRows, visible = visible_pages(ctl.kv[b], row % kRows);
      // Every row selecting among more than kTopK pages prefetches its selected pages beyond the
      // first buffer round after TOPK (a warm-up of a short request's pages before TOPK loads HBM
      // while TOPK polls the records: TOPK and the ATTN slots ran later with it than without it: no
      // warm-up before TOPK).
      if (visible <= kTopK) {
        // A PROJ CTA prefetches once its partials are stored and released, as its producer's first
        // page copies: issued at the entry, every row's pages (up to 9 x 18 KB) would share HBM
        // with the PROJ weights on the critical path.
        if (proj)
          mbar_wait<kDiag>(p, dl, 0x74fu, smem_u32(&ctl.parts_stored), 0u);
        for (int s = attn::kAttnBufs; s < visible; ++s)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      }
      // Then the row's QK / PV products (the selection is in shared memory once TOPK is done); a
      // row selecting among more than kTopK pages has its selected pages beyond the first buffer
      // round prefetched into L2 while the issue thread's waits return unready (issue_row_mma).
      mbar_wait<kDiag>(p, dl, 0x747u, smem_u32(&ctl.topk_done), 0u);
      // Groups 0, 1 (the second issue thread, warp kMmaWarp2, serves groups 2, 3).
      attn::issue_row_mma<kDiag>(
          p, dl, tmem, scratch_u32, attn_slots(), smem_u32(&ctl.attn_kready[0]),
          smem_u32(&ctl.attn_pready[0]), smem_u32(&ctl.attn_gqk[0]), smem_u32(&ctl.attn_gpv[0]),
          ctl.topk_phys + attn::kAttnBufs, visible > kTopK ? kTopK - attn::kAttnBufs : 0, 0);
    }
    __syncwarp();
    // OPROJ, once every ATTN product is complete (group columns free, every softmax read of S^T
    // before the last PV issue)
    if constexpr (kTokens < kProjItems) // and a PROJ CTA without a row stored its partials (Wo
                                        // waits test PROJ's slots)
      if (oproj && proj && !is_row_cta(cta))
        mbar_wait<kDiag>(p, dl, 0x750u, smem_u32(&ctl.parts_stored), 0u);
    if (oproj && elect_one()) { // the Wo blocks from the ring into tensor memory (tcgen05.cp), then
                                // the ring takes O
      tc_commit(smem_u32(&ctl.attn_mma_done));
      mbar_wait<kDiag>(p, dl, 0x748u, smem_u32(&ctl.attn_mma_done), 0u);
      // A row CTA: the second issue thread's products (groups 2, 3) too (its commit after its last
      // product).
      if (row_attn)
        mbar_wait<kDiag>(p, dl, 0x74du, smem_u32(&ctl.attn_mma_done2), 0u);
      tc_fence_after();
      oproj::copy_wo_tmem<kDiag>(p, dl, ring, tmem, attn_item0, smem_u32(&ctl.o_wo_moved));
      oproj::issue_oproj_pairs<kDiag>(p, dl, tmem, scratch_u32, ring.base,
                                      smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_merge_done),
                                      smem_u32(&ctl.o_pair_full[0]), smem_u32(&ctl.o_pair_mma[0]),
                                      ctl.o_pair_id, smem_u32(&ctl.o_batch_full),
                                      smem_u32(&ctl.o_decided), &ctl.o_batched, ctl.cp4mask != 0u);
    }
    __syncwarp();
  } else if (warp == kMmaWarp2) {
    // The second issue thread: a row CTA's ATTN products of worker groups 2, 3 (the issue thread
    // serves groups 0, 1), then, on a CTA with an OPROJ item only, one commit once they are
    // complete (OPROJ's Wo copies into the group columns wait for it). A commit is an asynchronous
    // arrive: it is issued only where it is waited, so nothing is outstanding at the CTA's exit
    // (the groups wait every product of their slots themselves).
    if (elect_one() && row_attn) {
      mbar_wait<kDiag>(p, dl, 0x74eu, smem_u32(&ctl.topk_done),
                       0u); // (follows work_ready: ctl.o_index)
      load_oproj();
      attn::issue_row_mma<kDiag>(p, dl, tmem, scratch_u32, attn_slots(),
                                 smem_u32(&ctl.attn_kready[0]), smem_u32(&ctl.attn_pready[0]),
                                 smem_u32(&ctl.attn_gqk[0]), smem_u32(&ctl.attn_gpv[0]), nullptr, 0,
                                 2);
      if (oproj)
        tc_commit(smem_u32(&ctl.attn_mma_done2));
    }
    __syncwarp();
  } else {
    // This CTA's indexer / cache head-finisher task (none: nh = 0).
    const FinishTask task = finish_task(cta);
    const bool finish = task.nh != 0; // all 16 worker warps (see proj::fin_token)
    // ---- NORM (token tasks on the last kNormCtas CTAs; independent of every other CTA) ----
    if (norm_cta) {
      proj::norm_slice(p, scratch, cta - kNormCtaBase, tid, warp, lane, norm_in,
                       smem_u32(&ctl.norm_landed), smem_u32(&ctl.norm_published));
    }
    // The finisher's per-token inputs (gammas, slot, RoPE row) depend on no CTA: loaded after NORM
    // (the RoPE row's address depends on a position load; waited before NORM it would hold up the
    // XqReady arrival).
    proj::FinInputs fin;
    if (finish && proj::fin_active(task, warp))
      proj::fin_prefetch(p, task, proj::fin_token(task, warp), lane, fin);
    // ---- PROJ: the accumulator as partial records ----
    if (proj) {
      proj::run_proj_parts<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]),
                                  smem_u32(&ctl.sfa_full), smem_u32(&ctl.acc_part), 0u,
                                  kWeightScale, smem_u32(&ctl.box_free), warp, lane);
      proj::store_partials(p, tmem, it, warp, lane);
      // The head finishers acquire these counters, then read the partials: one release per (head, K
      // split).
      worker_sync();
      if (tid == 0) {
        uint64_t *w[1] = {Counter::at(p.arena, arena::kCntPartReady0 + it.head).word};
        release_counters(w, 1);
        mbar_arrive(smem_u32(&ctl.parts_stored));
      }
    }
    // ---- head finishers: QI / KI, then K / V of a request pair (finisher CTAs); the row's 16 Q
    // heads (row CTAs) ---- (A QI token of a CP4 request waits work_ready for the call's
    // peer-exchange epoch before it sends its records to the peers; the other tokens take their
    // mode from their own request's length and do not wait for the work split.)
    if (finish)
      proj::idx_finish_first<kDiag>(p, dl, task, fin, ctl.epoch, tag, tid,
                                    smem_u32(&ctl.work_ready), &ctl.px_epoch);
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    load_oproj();
    const bool score_items = ctl.score.pages > 0;
    // A row CTA's QI records (its SCORE range's tiles) are loaded before its Q-head finish and
    // staged after it: the loads' L2 round trip overlaps the finish (the QI finishers usually
    // published them by then).
    uint4 qi_rec = make_uint4(0u, 0u, 0u, 0u);
    const bool score_cp4 = score_items && score::range_cp4(ctl.score);
    if (score_items && !score_cp4)
      qi_rec = score::qi_rec_load(p, ctl.score, tid);
    // TOPK rows: the page table on its way into shared memory before the Q-head finish and the
    // SCORE range.
    if (is_topk_cta(cta))
      score::copy_row_table(p, scratch, topk_cta_row(cta), ctl.kv[topk_cta_row(cta) / kRows], tid);
    if (is_row_cta(cta))
      proj::finish_row_q<kDiag>(p, dl, scratch, cta, ctl.epoch, tid);
    // ---- SCORE: the range's pages on the four worker groups ----
    if (score_items) {
      // A range with a CP4 segment stages its QI tiles (the peers' Qi from the peer-exchange
      // region) inside score_group, once each group decoded its first pages (qi_staged: the tiles
      // are staged, the issue threads' first products wait for it).
      auto stage_cp4 = [&]() {
        score::stage_qi_tiles_cp4<kDiag>(p, dl, scratch, ctl.score, tag, ctl.px_epoch);
        if (tid == 0)
          mbar_arrive(smem_u32(&ctl.qi_staged)); // stage_qi_tiles joined the workers
      };
      // A head-sharded range stages its QI tiles the same way (inside score_group, after each
      // group's first decodes).
      auto stage_hs = [&]() {
        score::stage_qi_tiles<kDiag>(p, dl, scratch, ctl.score, tag, tid, qi_rec);
        if (tid == 0)
          mbar_arrive(smem_u32(&ctl.qi_staged)); // stage_qi_tiles joined the workers
      };
      mbar_wait<kDiag>(p, dl, 0x74au, smem_u32(&ctl.pages_ready),
                       0u); // the refills read the page list
      if (score_cp4)
        score::score_group<kDiag, true>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages,
                                        smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]),
                                        ctl.epoch, tag, warp / kGroupWarps, warp % kGroupWarps,
                                        lane, stage_cp4);
      else
        score::score_group<kDiag, false>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages,
                                         smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]),
                                         ctl.epoch, tag, warp / kGroupWarps, warp % kGroupWarps,
                                         lane, stage_hs);
    }
    // Every group has left SCORE (its KI buffers in the ring's region and the scratch): the
    // producer may fill the ring with ATTN pages or Wo blocks, TOPK may use the scratch.
    worker_sync();
    if (tid == 0)
      mbar_arrive(smem_u32(&ctl.ring_free));
    // The finisher's K / V rows after its SCORE range (only ATTN's copies of new-row pages wait for
    // KvReady), so the finisher CTAs start SCORE with the row CTAs.
    if (finish)
      proj::idx_finish_second<kDiag>(p, dl, task, ctl.epoch, tag, tid);
    // ---- TOPK: row cta (row CTAs) ----
    if (is_topk_cta(cta)) {
      const int row = topk_cta_row(cta), kv = ctl.kv[row / kRows];
      // A row CTA with SCORE pages: the thread that places a selected page holding no row of this
      // call in the first buffer round copies it right after its topk_done arrival (the producer
      // copies the rest; see produce_row_pages).
      const bool early = row_attn && ctl.score.pages > 0;
      const bool cp4_row = (ctl.cp4mask >> (row / kRows)) & 1u;
      score::topk_row<kDiag>(p, dl, scratch, row, kv, tag, cp4_row, ctl.px_epoch, tid,
                             ctl.topk_logical, ctl.topk_phys, smem_u32(&ctl.topk_done),
                             [&](int slot, int logical, int phys) {
                               if (early && attn::early_page(slot, logical, kv))
                                 attn::copy_row_page(p, abufs, slot, phys);
                             });
    }
    // ---- ATTN: the row's selected pages on the four worker groups, then COMBINE: the row's 16
    // splits merged in this CTA (MXFP8 o_out / o_sf_out, read back by OPROJ's TMA after the OReady
    // counter) ----
    if (row_attn) {
      worker_sync(); // the selection is in shared memory; the TopK scratch may be reused
      const int row = cta, b = row / kRows, slots = attn_slots();
      attn::copy_row_q(scratch, tid);
      const int g = warp / kGroupWarps;
      attn::run_row_items<kDiag>(p, dl, scratch, tmem, ctl.topk_logical, slots, ctl.kv[b],
                                 row % kRows, abufs, smem_u32(&ctl.attn_gqk[g]),
                                 smem_u32(&ctl.attn_gpv[g]), smem_u32(&ctl.attn_kready[g]),
                                 smem_u32(&ctl.attn_pready[g]), g, warp % kGroupWarps, lane);
      if (slots == kTopK) {
        // Every slot's softmax partials are written and every group's PV products but its last are
        // waited (each group's last slot: 12 + g): splits 0..7 are read and accumulated, and the
        // merge's weights formed, while the groups' last PV products run (merge_row_early waits
        // them).
        tc_fence_before();
        worker_sync();
        attn::merge_row_early<kDiag>(p, dl, scratch, tmem, row, tid, warp, lane,
                                     smem_u32(&ctl.attn_gpv[g]), g,
                                     oproj ? smem_u32(&ctl.o_merge_done) : 0u);
      } else {
        // Every slot's softmax partials are written (each group's last slot: before its last PV
        // wait, which run_row_items leaves here): the merge's weights while the groups' last PV
        // products run.
        worker_sync();
        attn::merge_weights(p, scratch, slots, tid);
        attn::merge_wait_last_pv<kDiag>(p, dl, smem_u32(&ctl.attn_gpv[g]), slots, g);
        tc_fence_before();
        // Every PV product is complete (each group waited its own) and the (m, l) are written.
        worker_sync();
        tc_fence_after();
        attn::merge_row(p, scratch, tmem, row, slots, tid, warp, lane,
                        oproj ? smem_u32(&ctl.o_merge_done) : 0u);
      }
      tc_fence_before(); // the merge's tensor-memory reads precede OPROJ's scale copies
    }
    // o_out / o_sf_out are read back by OPROJ's TMA after the request's counter (its proxy fence).
    worker_sync();
    if (tid == 0 && is_row_cta(cta)) {
      uint64_t *w[2] = {Counter::at(p.arena, arena::kCntOReadyReq0 + cta / kRows).word,
                        Counter::at(p.arena, arena::kCntOReadyReq1 + cta / kRows).word};
      release_counters(w, 2);
    }
    // ---- OPROJ: the Wo blocks into tensor memory, the MMAs (worker warp 0), then the accumulator
    // reduced / published by the 16 worker warps ----
    if (oproj) {
      // A row CTA released the split columns to the issue thread inside its merge (after the
      // merge's last tensor-memory read); a CTA without a row (kTokens .. kGrid - 1) releases them
      // here.
      if (tid == 0 && !row_attn)
        mbar_arrive_count(smem_u32(&ctl.o_merge_done), kWorkerWarps);
      // The item re-derived here (not held in registers from the entry through SCORE / TOPK /
      // ATTN).
      oproj::reduce_publish_pairs<kDiag>(
          p, dl, scratch, tmem, oproj_item_at(ctl.o_index), ctl.mt_stage, smem_u32(&ctl.x_full[0]),
          smem_u32(&ctl.x_ready), smem_u32(&ctl.o_pair_full[0]), smem_u32(&ctl.o_pair_mma[0]),
          ctl.o_pair_id, warp, lane,
          cp4::px_on(p) ? (ctl.cp4mask == 0u ? 0xffffffffu : ctl.cp4mask) : 0u);
      cluster_waited = true;
    }
    // ---- FINAL: token final_token_of(cta) ----
    if (is_final_cta(cta) && tid < oproj::kFinalThreads)
      oproj::final_token<kDiag>(p, dl, scratch, final_token_of(cta), ctl.mt_stage, tid, warp, lane,
                                ctl.cp4mask, ctl.epoch);
  }

  if (!cluster_waited)
    asm volatile("barrier.cluster.wait.acquire;" ::: "memory");
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

} // namespace mega_attention_b13_16::MEGA_ATTENTION_NS
