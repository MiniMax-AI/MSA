/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The persistent tensor-core mega kernel (nine to twelve requests per call). The producer warp
// streams the CTA's weight blocks into the shared-memory ring, the issue warp drives the tensor
// cores and the 16 worker warps run NORM, the activation staging, the accumulator epilogue and the
// head finish of the CTA's roles.
#pragma once

#include "../collective/tc_oproj.cuh"
#include "../collective/tc_proj.cuh"

namespace mega_attention_b9_12::MEGA_ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t sfa_full; // the PROJ item's weight scale atoms landed (one transaction count)
  // the PROJ item's activation: [0] box 0 (4 K blocks; its scale atoms: act_sf_full); an 8-block
  // item's box 1 (blocks 4..7) + its atoms: [1] in its own image (kBox1Early), else [1 + h] half h
  // of box 1 (blocks 4 + 2 h, 5 + 2 h) in ring slot h
  uint64_t act_full[3];
  uint64_t acc_part; // the PROJ item's accumulator is complete (tensor-core commit)
  uint64_t wts_ready[kMaxItemTiles * kMaxItemBlocks /
                     kBlocksPerSlot];        // PROJ: slot s's weights in tensor memory (4 warps)
  uint64_t dq_ready[kGroups * kScoreStages]; // SCORE: the group's four warps decoded a page into
                                             // operand stage s
  uint64_t
      mma_done[kGroups * kScoreStages]; // SCORE: the group's page product is in accumulator stage s
  uint64_t work_ready;       // kv, the SCORE range and its physical pages are in shared memory
  uint64_t qi_staged;        // the issue warp staged the SCORE range's QI tiles (proxy-fenced)
  uint64_t ki_full[kKiBufs]; // SCORE's KI page buffers (one full barrier per buffer)
  uint64_t side_free;  // the workers left the PROJ scratch (the side KI buffers may be written)
  uint64_t o_sfa_full; // OPROJ: as sfa_full for the Wo item
  uint64_t o_acc_part[kOGroups]; // OPROJ: token group j's accumulator columns are complete
                                 // (tensor-core commit)
  uint64_t o_act_full[kOParts * kOGroups]; // OPROJ: token group j's O image (8 K blocks) landed
                                           // (its scale atoms: o_sf_full)
  uint64_t o_wo_moved; // OPROJ: the Wo blocks are in tensor memory (the ring may take the O image)
  uint64_t attn_done; // ATTN left tensor memory from kTmemOprojWo on (the issue thread may copy the
                      // Wo blocks there)
  uint64_t merge_done; // the row merge read its split columns (OPROJ's scale / accumulator columns
                       // are free): one arrival per worker warp once its own splits' tensor-memory
                       // loads completed (16 in all)
  uint64_t
      o_xchg[kOGroups]; // OPROJ: the other K split's warps wrote this CTA's chunks of token group j
  uint64_t o_peer_free; // OPROJ: the other CTA of the cluster left ATTN (its receive buffer may be
                        // written)
  // row CTAs: the row's 16 selected pages are in topk_logical / topk_phys (16 arrivals; attn_count
  // is set before)
  uint64_t topk_done;
  uint64_t epoch;
  uint64_t epoch_ready; // the producer lane published this call's epoch (its arena word's load
                        // overlaps the setup)
  uint32_t tmem_base;
  int topk_logical[kTopK]; // the row's selected logical pages, ascending (-1 padded: the valid
                           // slots are a prefix)
  int topk_phys[kTopK];
  volatile uint32_t norm_loads_done; // NORM CTAs: the layer-input loads landed
  int kv[kBatch];
  ScoreWork score;
  uint64_t ring_free; // every worker left SCORE: the ring's region (SCORE's KI buffers) may take
                      // ATTN pages / Wo blocks
  uint64_t attn_gqk[kGroups]; // ATTN: the group's QK product of a slot is in tensor memory
  uint64_t attn_gpv[kGroups]; // ATTN: the group's PV product of a slot is in tensor memory
  int mt_stage;               // multi-token mailbox generation of this call (OPROJ publish, FINAL)
  // ring items of this CTA's ATTN (row CTAs: its own valid slots, a solo row's or the pair half's)
  int attn_count;
  // row CTAs: the producer issued the copies of the first ring round of ATTN pages
  uint64_t kv_first;
  // row CTAs: every worker group's first ATTN page landed (or it has none): 4 arrivals
  uint64_t kv_round1;
  // row CTAs: the values of the ATTN item in ring slot s landed (keys: full)
  uint64_t attn_vfull[kRingSlots];
  // row CTAs: the issue warp acquired KvReady (the producer's new-row page copies wait)
  uint64_t kv_acquired;
  uint64_t pair_recv; // pair mode: the peer's partials of this CTA's heads landed (own arming +
                      // peer transactions)
  uint64_t pair_free; // pair mode: the peer's receive buffer is armed and free (one remote arrival)
  uint64_t table_full; // TOPK CTAs with a long row table: its bulk copy into the scratch landed
  uint64_t pair_stat; // pair mode: the peer's (m, l) records of this CTA's heads landed (own arming
                      // + peer bytes)
  float2 pair_stat_recv[kPairSlots * kPairHeads]; // pair mode: the peer's (m, l) [peer slot][head]
                                                  // (static: no other phase)
  int early_logical[kTopK]; // row CTAs seeing at most kTopK pages: the producer's own copy of the
                            // CTA's slots
  int early_phys[kTopK];
  attn::KvSrc
      kv_src; // the producer lane's K / V copy sources (stashed at its start; see attn::KvSrc)
  int *kv_block_out; // TOPK: p.kv_block_indexes, stashed at the CTA start (its parameter line is
                     // cold after SCORE)
  uint64_t
      q_staged; // row CTAs: the issue warp staged the row's Q tile (attn::kQTileRow, proxy-fenced)
  uint64_t topk_peer_full; // pair rows: the peer's TopK result landed in topk_peer (armed with its
                           // bytes at the setup)
  int2 topk_peer[kTopK];   // pair rows: the peer's {logical, physical} per slot (score::topk_row)
  int topk_use_peer; // pair rows: the peer's result had landed when this CTA's SCORE ended (tid 0's
                     // test)
  uint64_t o_sf_full[kOGroups]; // OPROJ: token group j's O scale atoms landed (own barrier: copied
                                // into tensor memory while the group's O image is still in flight)
  uint64_t act_sf_full; // PROJ: activation box 0's scale atoms landed (the same, ahead of the box-0
                        // image)
  // row CTAs: the values of the ATTN item in value region 1 of ring slot s landed
  uint64_t attn_vfull2[kRingSlots];
  // CP4 (config.cuh; written with the SCORE range, before work_ready; the instances without the
  // mode never touch them): this call's exchange epoch (the CTA's peer-exchange call counter + 1; 0
  // in a call without a CP4 request), the call's CP4 requests (bit b) and whether this CTA's SCORE
  // range holds a CP4 segment (its loops are the CP4 ones).
  uint64_t px_epoch;
  uint32_t cp4_mask;
  int cp4_range;
  uint32_t o_order; // OPROJ: the call's token-group order (packed, see o_group_order_cp4; before
                    // work_ready)
  int row;   // row CTAs: the row this CTA serves in this call (call_row_cp4 / cta_row; before
             // work_ready)
  int o_one; // OPROJ: this tile runs every token group in one pass (see kOOneMinPages; before
             // work_ready)
};

// The producer lane: the item's weight scale atoms (one bulk copy) and its weight blocks, two K128
// blocks per ring slot (ring item s for slot s), then, once every NORM CTA has published, the
// activation image of the item's first 4 K blocks (one TMA box, 128B swizzle) and their scale
// atoms; an 8-block item's second box (blocks 4..7) and its atoms follow in their own image
// (kBox1Early), else half by half in the item's first two ring slots once the worker warps moved
// those slots' weights into tensor memory (wts_ready). On a NORM CTA the weights wait until the
// NORM loads have landed: HBM serves outstanding copies fairly, so 15.7 MB of weights issued at the
// entry would delay the small layer-input reads at the head of the critical path.
// The producer lane: this call's epoch (its arena word's previous value + 1) into the control block
// and the word, then the epoch_ready arrival.
__device__ __forceinline__ void publish_epoch(SharedControl &ctl, uint64_t prev_epoch,
                                              uint64_t *epoch_word) {
  ctl.epoch = prev_epoch + 1ull;
  *epoch_word = ctl.epoch;
  mbar_arrive(smem_u32(&ctl.epoch_ready));
}
template <bool kDiag>
__device__ __forceinline__ void
produce_proj(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, SharedControl &ctl,
             uint32_t scratch_u32, const ProjItem &it, bool norm_cta, uint64_t prev_epoch,
             uint64_t *epoch_word) {
  const uint64_t policy = l2_evict_first();
  const uint32_t sf_bytes = uint32_t(it.blocks) * kSfAtomBytes;
  const int slots = it.blocks / kBlocksPerSlot; // ring slots of the item
  // A NORM CTA prefetches its weights into L2 once its NORM loads landed and copies them into the
  // ring only once it has published its token (norm_loads_done == 2): a 128 KB stream into the SM
  // while the token's stores drain delays the XqReady arrival's release fence.
  if (norm_cta) {
    while (ctl.norm_loads_done == 0u)
      __nanosleep(32);
    for (int b = 0; b < it.blocks; b += kBlocksPerSlot)
      tma_prefetch_3d(&p.tm_proj, 0, it.head * kTileM, it.block0 + b);
    prefetch_l2(p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, sf_bytes);
    while (ctl.norm_loads_done < 2u)
      __nanosleep(32);
  }
  mbar_arrive_expect_tx(smem_u32(&ctl.sfa_full), sf_bytes);
  bulk_g2s(scratch_u32 + kWeightScale,
           p.proj_sf + (size_t(it.head) * kHiddenBlocks + it.block0) * kSfAtomBytes, sf_bytes,
           smem_u32(&ctl.sfa_full), policy);
  // Ring items (= slots) i0 .. i1 - 1. A NORM CTA copies only the first box's slots before the
  // activation and the others after it: its weights stream from L2 at its token's publish, and the
  // activation copy (the item's critical operand) queued behind all of them on the SM's copy engine
  // would land last.
  auto load_slots = [&](int i0, int i1) {
    for (int i = i0; i < i1; ++i) {
      const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, uint32_t(i));
      ring_expect(ring, uint32_t(i), kSlotBytes);
      tma_load_3d(slot, &p.tm_proj, 0, it.head * kTileM, it.block0 + i * kBlocksPerSlot,
                  ring.full_bar(uint32_t(i)), policy);
    }
  };
  const int box_blocks = it.blocks < kXqBoxBlocks ? it.blocks : kXqBoxBlocks;
  const int early = norm_cta ? box_blocks / kBlocksPerSlot : slots;
  load_slots(0, early);
  publish_epoch(ctl, prev_epoch,
                epoch_word); // (its load landed while the setup ran and the copies issued)
  const uint64_t epoch = ctl.epoch;
  Counter::at(p.arena, arena::kCntXqReady).spin<kDiag>(p, dl, 0x300u, uint64_t(kNormCtas) * epoch);
  fence_proxy_async_global();
  const uint64_t keep = l2_evict_last(); // every head tile reads the same activation blocks
  const uint32_t act = smem_u32(&ctl.act_full[0]), act_sf = smem_u32(&ctl.act_sf_full);
  // Box 0's scale atoms first, on their own barrier (2 KB: they land ahead of the 4-block image,
  // and the issue thread copies them into tensor memory while the image is in flight), then the
  // image.
  mbar_arrive_expect_tx(act_sf, uint32_t(box_blocks) * kSfAtomBytes);
  bulk_g2s(scratch_u32 + kActScale, p.arena + arena::kXqAtoms + size_t(it.block0) * kSfAtomBytes,
           uint32_t(box_blocks) * kSfAtomBytes, act_sf, keep);
  mbar_arrive_expect_tx(act, uint32_t(kXqBoxBlocks * kTokens * 128));
  tma_load_3d(scratch_u32 + kActImage, &p.tm_xq, 0, 0, it.block0, act, keep);
  if constexpr (kBox1Early) {
    // Box 1 (blocks 4..7) and its scale atoms into their own image, right behind box 0 (see
    // kBox1Early).
    if (it.blocks > kXqBoxBlocks) {
      const uint32_t bar = smem_u32(&ctl.act_full[1]);
      mbar_arrive_expect_tx(bar, uint32_t(kXqBoxBlocks * kTokens * 128) +
                                     uint32_t(kXqBoxBlocks) * kSfAtomBytes);
      tma_load_3d(scratch_u32 + kActImage2, &p.tm_xq, 0, 0, it.block0 + kXqBoxBlocks, bar, keep);
      bulk_g2s(scratch_u32 + kActScale2,
               p.arena + arena::kXqAtoms + size_t(it.block0 + kXqBoxBlocks) * kSfAtomBytes,
               uint32_t(kXqBoxBlocks) * kSfAtomBytes, bar, keep);
    }
  }
  load_slots(early, slots);
  if (!kBox1Early && it.blocks > kXqBoxBlocks) {
    // Box 1 in two halves of 2 blocks, each into ring slot h (box 0's weights: the first slots
    // copied, on a NORM CTA the only ones streamed ahead of the activation) once the worker warps
    // copied that slot's weights into tensor memory (wts_ready[h]): half h (blocks 4 + 2 h, 5 + 2
    // h) as its K-major image at the slot's start and its two scale atoms after it
    // (proj::kBox1SlotAtoms), without waiting for box 0's products nor for box 1's own weights
    // (slots 2, 3).
    constexpr int kHalf = kXqBoxBlocks / 2;
    for (int h = 0; h < 2; ++h) {
      const uint32_t s = uint32_t(h);
      mbar_wait<kDiag>(p, dl, 0x31cu + uint32_t(h), smem_u32(&ctl.wts_ready[s]), 0u);
      const uint32_t bar = smem_u32(&ctl.act_full[1 + h]), dst = ring.slot(s);
      mbar_arrive_expect_tx(bar, uint32_t(kHalf * kTokens * 128) + uint32_t(kHalf) * kSfAtomBytes);
      tma_load_3d(dst, &p.tm_xq2, 0, 0, it.block0 + kXqBoxBlocks + h * kHalf, bar, keep);
      bulk_g2s(dst + proj::kBox1SlotAtoms,
               p.arena + arena::kXqAtoms +
                   size_t(it.block0 + kXqBoxBlocks + h * kHalf) * kSfAtomBytes,
               uint32_t(kHalf) * kSfAtomBytes, bar, keep);
    }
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
  const bool oproj = has_oproj_item(cta);
  const ProjItem oit = oproj_item(cta);
  // Ring items: the PROJ weight slots, then ATTN's pages, then OPROJ's Wo blocks (SCORE streams its
  // KI pages through its own ring over the same slots and two side buffers).
  const uint32_t attn_item0 = proj ? uint32_t(proj_ring_items(it)) : 0u;
  int *score_pages = reinterpret_cast<int *>(scratch + kScorePages);
  // Row CTAs: the TOPK and ATTN of the CTA's row (call_row). OPROJ's ring items follow ATTN's
  // (attn_count).
  const bool row_attn = is_row_cta(cta);
  auto attn_slots = [&]() {
    int n = 0;
    for (int s = 0; s < kTopK; ++s)
      n += ctl.topk_logical[s] >= 0 ? 1 : 0;
    return n;
  };

  // This CTA's epoch word (rank-private arena, last touched one rotation of layers ago: usually an
  // HBM miss), loaded by the producer lane before its barrier initializations and consumed only
  // after the setup barrier: the barrier, and with it NORM, the weight copies and the SCORE setup,
  // do not wait for its round trip. The producer lane publishes the call's epoch on epoch_ready
  // once its first weight copies are issued (produce_proj; at once without a PROJ item); every
  // reader waits for that barrier before its first counter target or record tag.
  uint64_t *const epoch_word = reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs) + cta;
  uint64_t prev_epoch = 0ull;
  if (tid == kProducerWarp * 32) {
    asm volatile("ld.relaxed.gpu.global.u64 %0, [%1];"
                 : "=l"(prev_epoch)
                 : "l"(epoch_word)
                 : "memory");
    ring_init(ctl.bars, true);
    mbar_init(smem_u32(&ctl.sfa_full), 1);
    mbar_init(smem_u32(&ctl.act_full[0]), 1);
    mbar_init(smem_u32(&ctl.act_sf_full), 1);
    mbar_init(smem_u32(&ctl.act_full[1]), 1);
    mbar_init(smem_u32(&ctl.act_full[2]), 1);
    mbar_init(smem_u32(&ctl.acc_part), 1);
    for (int s = 0; s < kMaxItemTiles * kMaxItemBlocks / kBlocksPerSlot; ++s)
      mbar_init(smem_u32(&ctl.wts_ready[s]), kGroupWarps);
    for (int j = 0; j < kOGroups; ++j) {
      mbar_init(smem_u32(&ctl.o_acc_part[j]), 1);
      for (int h = 0; h < kOParts; ++h)
        mbar_init(smem_u32(&ctl.o_act_full[kOParts * j + h]), 1);
      mbar_init(smem_u32(&ctl.o_sf_full[j]), 1);
      // One arrival (this CTA's arming with the group's bytes, see the OPROJ section) plus the
      // other split's asynchronous stores' transaction bytes; a group without chunks of this CTA is
      // never armed nor waited.
      mbar_init(smem_u32(&ctl.o_xchg[j]), 1u);
    }
    mbar_init(smem_u32(&ctl.o_peer_free), 1);
    mbar_init(smem_u32(&ctl.work_ready), 1);
    mbar_init(smem_u32(&ctl.epoch_ready), 1);
    mbar_init(smem_u32(&ctl.qi_staged), 1);
    mbar_init(smem_u32(&ctl.q_staged), 1);
    for (int s = 0; s < kKiBufs; ++s)
      mbar_init(smem_u32(&ctl.ki_full[s]), 1);
    mbar_init(smem_u32(&ctl.side_free), 1);
    for (int g = 0; g < kGroups; ++g) {
      mbar_init(smem_u32(&ctl.attn_gqk[g]), 1);
      mbar_init(smem_u32(&ctl.attn_gpv[g]), 1);
    }
    mbar_init(smem_u32(&ctl.topk_done), kTopK);
    mbar_init(smem_u32(&ctl.kv_first), 1);
    mbar_init(smem_u32(&ctl.kv_round1), kGroups);
    for (int s = 0; s < kRingSlots; ++s) {
      mbar_init(smem_u32(&ctl.attn_vfull[s]), 1);
      mbar_init(smem_u32(&ctl.attn_vfull2[s]), 1);
    }
    mbar_init(smem_u32(&ctl.kv_acquired), 1);
    mbar_init(smem_u32(&ctl.pair_recv), 1);
    mbar_init(smem_u32(&ctl.pair_free), 1);
    mbar_init(smem_u32(&ctl.table_full), 1);
    mbar_init(smem_u32(&ctl.pair_stat), 1);
    mbar_init(smem_u32(&ctl.ring_free), 1);
    mbar_init(smem_u32(&ctl.topk_peer_full), 1);
    mbar_init(smem_u32(&ctl.o_sfa_full), 1);
    mbar_init(smem_u32(&ctl.o_wo_moved), 1);
    mbar_init(smem_u32(&ctl.attn_done), 1);
    mbar_init(smem_u32(&ctl.merge_done), kWorkerWarps);
    for (int g = 0; g < kGroups * kScoreStages; ++g) {
      mbar_init(smem_u32(&ctl.dq_ready[g]), kGroupWarps);
      mbar_init(smem_u32(&ctl.mma_done[g]), 1);
    }
    mbar_fence_init();
    // Pair rows: the peer's TopK result is the barrier's only transaction (its arming precedes the
    // cluster arrival below, which the peer's send follows: see score::topk_row).
    if (is_pair_cta(cta))
      mbar_arrive_expect_tx(smem_u32(&ctl.topk_peer_full), score::kPeerTopkBytes);
    prefetch_tensormap(&p.tm_proj);
    prefetch_tensormap(&p.tm_xq);
    prefetch_tensormap(&p.tm_xq2);
    prefetch_tensormap(&p.tm_ki);
    prefetch_tensormap(&p.tm_k);
    prefetch_tensormap(&p.tm_wo);
    prefetch_tensormap(&p.tm_o);
    if constexpr (kCp4Enabled)
      prefetch_tensormap(&p.tm_o_all);
  }
  if (warp == kMmaWarp)
    tmem_alloc(smem_u32(&ctl.tmem_base), kTmemCols);
  // NORM CTAs: the layer-input loads of the CTA's token are issued before the setup barrier.
  const bool norm_cta = cta >= kNormCtaBase;
  proj::NormLoads norm_in;
  if (norm_cta && tid < kWorkerThreads)
    proj::norm_load(p, cta - kNormCtaBase, tid, norm_in);
  if (tid == 0) {
    ctl.norm_loads_done = 0u;
    ctl.attn_count = 0;
    ctl.kv_block_out = p.kv_block_indexes;
  }
  // (L2 warming, see sync.cuh; by worker threads, off the issue warp) A NORM CTA: the 48 lines of
  // its token's activation scale bytes (one per K128 block's 128x4 atom), stored before its XqReady
  // release. A row CTA: its row's lines of the token group's O scale atoms (one per head), stored
  // by the merge before the OGroup release.
  if (norm_cta && tid >= kWorkerThreads - kHiddenBlocks && tid < kWorkerThreads) {
    const int b = tid - (kWorkerThreads - kHiddenBlocks), token = cta - kNormCtaBase;
    prefetch_line(p.arena + arena::kXqAtoms + size_t(b) * kSfAtomBytes + sf_atom_offset(token, 0));
  }
  if (is_row_cta(cta) && tid >= kWorkerThreads - kHiddenBlocks - kHeads &&
      tid < kWorkerThreads - kHiddenBlocks) {
    const int h = tid - (kWorkerThreads - kHiddenBlocks - kHeads), row = cta_row(cta);
    prefetch_line(p.arena + arena::kOGroupSf +
                  (size_t(row / kOGroupTokens) * kHeads + h) * kSfAtomBytes +
                  sf_atom_offset(row % kOGroupTokens, 0));
  }
  tc_fence_before();
  cta_sync();
  tc_fence_after();
  // The cluster's barrier initializations become visible to the other CTA at its cluster wait
  // (OPROJ exchange).
  cluster_arrive_relaxed();
  const uint32_t tmem = ctl.tmem_base;
  Deadline<kDiag> dl;
  dl.start(p);
  // This call's epoch (counter targets: arrivals x epoch; record tags: its low word), once tid 0
  // published it.
  auto call_epoch = [&]() -> uint64_t {
    mbar_wait<kDiag>(p, dl, 0x7feu, smem_u32(&ctl.epoch_ready), 0u);
    return ctl.epoch;
  };
  // This CTA's row in the call: the static row, or with CP4 the per-call placement
  // (SharedControl::row, valid after work_ready).
  auto call_row = [&]() -> int { return kCp4Enabled ? ctl.row : cta_row(cta); };
  // B = 9, a SCORE range with a CP4 segment on a CTA whose workers run a Q / K / V head task after
  // their first SCORE page: the issue warp stages its QI tiles (the other ranks' all-gather
  // records) while the workers run the task; elsewhere the workers stage them after their
  // predecodes (at B = 9 these CTAs entered the CP4 products last otherwise).
  const FinishTask ftask = finish_task(cta);
  const bool cp4_tiles_issue = kBatch == 9 && ftask.nh != 0 && ftask.head < kHeadQi;
  const Ring ring = make_ring(ring_mem, ctl.bars);
  const score::KiRing ki{smem_u32(ring_mem), scratch_u32 + kKiSide, smem_u32(&ctl.ki_full[0])};

  if (warp == kProducerWarp) {
    uint64_t epoch = 0ull; // (the issuing lane's: read once the weights' first copies are issued)
    // With CP4 the copies are issued by an elected lane of the converged warp (elect.sync, as the
    // issue warp's tensor-core instructions): their operands go straight to uniform registers,
    // without a per-copy election loop around every TMA / bulk copy (a lane-0 test is not a
    // single-thread region for the compiler). The epoch word's value (lane 0's load at the setup)
    // to every lane first.
    if constexpr (kCp4Enabled)
      prev_epoch = __shfl_sync(0xffffffffu, prev_epoch, 0);
    if (kCp4Enabled ? elect_one() : lane == 0) {
      if (proj)
        produce_proj<kDiag>(p, dl, ring, ctl, scratch_u32, it, cta >= kNormCtaBase, prev_epoch,
                            epoch_word);
      else
        publish_epoch(ctl, prev_epoch, epoch_word);
      attn::kv_src_stash(p, ctl.kv_src); // (read back by this lane only, at its K / V page copies)
      mbar_wait<kDiag>(p, dl, 0x740u, smem_u32(&ctl.work_ready), 0u);
      epoch = call_epoch();
      // A NORM CTA without a PROJ item streams its KI pages only once its token is published (as
      // the weights of produce_proj: data streamed into the SM would delay the XqReady arrival's
      // release).
      if (!proj && cta >= kNormCtaBase)
        while (ctl.norm_loads_done < 2u)
          __nanosleep(32);
      if (!kCp4Enabled || ctl.cp4_range == 0) {
        // The range's first KI pages into L2 (see score::kKiHintPages) once this CTA's PROJ weights
        // have landed in the ring (full barriers of the PROJ items, phase 0: their next fill is
        // this thread's own, later).
        if (ctl.score.pages <= score::kKiHintPages) {
          if (proj)
            for (uint32_t i = 0; i < attn_item0; ++i)
              mbar_wait<kDiag>(p, dl, 0x31au, ring.full_bar(i), 0u);
          score::prefetch_range(p, ctl.score, ctl.kv, score_pages);
        }
        score::produce_score<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, attn_item0,
                                    smem_u32(&ctl.side_free), epoch);
      } else {
        // (a range with a CP4 segment: its pages follow the segments' sequences)
        score::produce_score_cp4<kDiag>(p, dl, ring, ki, ctl.score, ctl.kv, score_pages, attn_item0,
                                        smem_u32(&ctl.side_free), epoch);
      }
    }
    __syncwarp();
    // Row CTAs of a short request (at most kKvPrefetchPages pages): this row's share of the
    // request's K / V pages (pages r, r + 8, .. of row r % 8) into L2 right after SCORE's first KI
    // copies (HBM is otherwise idle until the groups refill their KI buffers), so that they have
    // landed when the first ring rounds after TOPK (row CTAs) read them. One page per lane: the
    // page-table loads are in flight together (a single lane's loop would wait one L2 round trip
    // per page before its hints, holding the SCORE products of groups 2 and 3 issued by this warp
    // next).
    // (A call holding a CP4 request: after this CTA's SCORE products instead, below: every CTA's
    // CP4 pages stream right after the other ranks' QI arrived, the call's critical path, and the
    // short rows' hints would share HBM with them.)
    const bool late_hints = kCp4Enabled && ctl.cp4_mask != 0u;
    if (row_attn && !late_hints) {
      // (pair mode: the two CTAs of the row take alternate rounds of its share)
      const int row = call_row(), b = row / kRows, visible = visible_pages(ctl.kv[b], kRows - 1);
      const int stride = is_pair_cta(cta) ? 2 * kRows : kRows;
      static_assert(kKvPrefetchPages <= 32 * kRows, "one page per lane");
      const int s = row % kRows + kRows * pair_half(cta) + stride * lane;
      if (visible <= kKvPrefetchPages && s < visible)
        score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
    }
    // Then the products of worker groups 2 and 3 (the issue thread serves groups 0 and 1), from one
    // elected lane of the converged warp (the tensor-core instructions take uniform registers
    // without election loops).
    __syncwarp();
    if (elect_one()) {
      // The issue warp stages the QI tiles; the workers' first decodes (score_predecode) may be
      // signalled before them.
      if (ctl.score.items > 0)
        mbar_wait<kDiag>(p, dl, 0x749u, smem_u32(&ctl.qi_staged), 0u);
      if (!kCp4Enabled || ctl.cp4_range == 0)
        score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                  smem_u32(&ctl.mma_done[0]), 2);
      else // (a range with a CP4 segment: its tiles are the workers', see score::score_workers_cp4)
        score::issue_score_cp4<kDiag>(p, dl, tmem, scratch_u32, ctl.score,
                                      smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), 2);
    }
    __syncwarp();
    if (row_attn && late_hints) { // (the short rows' K / V share, see above: once this CTA's SCORE
                                  // products are issued)
      const int row = call_row(), b = row / kRows, visible = visible_pages(ctl.kv[b], kRows - 1);
      const int stride = is_pair_cta(cta) ? 2 * kRows : kRows;
      const int s = row % kRows + kRows * pair_half(cta) + stride * lane;
      if (visible <= kKvPrefetchPages && s < visible)
        score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      __syncwarp();
    }
    if (kCp4Enabled ? elect_one() : lane == 0) {
      // (with CP4: this call's epoch, the first region's elected lane may be another one)
      if constexpr (kCp4Enabled)
        epoch = call_epoch();
      // A row that sees at most kTopK pages selects all of them (topk::select: slot s = logical
      // page s), so its copies need not wait for the selection: they are issued from the page table
      // as soon as the ring's slots are free (PROJ released them; with no SCORE range of this CTA
      // the KI buffers never took the ring's region), and the row's first ring round lands while
      // the workers finish the front, TOPK and the Q tile.
      const int arow = call_row(),
                avis = row_attn ? visible_pages(ctl.kv[arow / kRows], arow % kRows) : 0;
      const bool known = row_attn && avis <= kTopK;
      // The ring's region holds SCORE's KI buffers until every worker left SCORE (row CTAs: implied
      // by TOPK).
      if (!known || ctl.score.pages > 0)
        mbar_wait<kDiag>(p, dl, 0x744u, smem_u32(&ctl.ring_free), 0u);
      // The row's own selected K / V pages through the ring, once they are known.
      int slots = 0;
      if (row_attn) {
        const int s0 = cta_slot0(cta); // a row CTA's first slot
        if (known) {
          // (the count TOPK derives for this CTA: a solo row's valid slots, or the pair half's)
          slots = min(max(avis - s0, 0), cta_slots(cta));
          // (every page-table load in flight before the stores: no L2 round trip per slot ahead of
          // the copies)
          constexpr int kEarlyMax = kTopK;
          const int *etable = p.kv_indices + p.kv_table_stride * (arow / kRows) + s0;
          int ephys[kEarlyMax];
#pragma unroll
          for (int i = 0; i < kEarlyMax; ++i)
            ephys[i] = i < slots ? __ldg(etable + i) : -1;
#pragma unroll
          for (int i = 0; i < kEarlyMax; ++i) {
            if (i < slots) {
              ctl.early_logical[i] = s0 + i;
              ctl.early_phys[i] = ephys[i];
            }
          }
        } else {
          mbar_wait<kDiag>(p, dl, 0x742u, smem_u32(&ctl.topk_done), 0u);
          slots = ctl.attn_count;
        }
        attn::produce_row_pages<kDiag>(p, ctl.kv_src, dl, ring, ctl.kv[arow / kRows],
                                       known ? ctl.early_logical : ctl.topk_logical + s0,
                                       known ? ctl.early_phys : ctl.topk_phys + s0, slots,
                                       attn_item0, smem_u32(&ctl.kv_first),
                                       smem_u32(&ctl.attn_vfull[0]), smem_u32(&ctl.attn_vfull2[0]),
                                       smem_u32(&ctl.kv_acquired));
      }
      if (oproj)
        oproj::produce_oproj<kDiag>(
            p, dl, ring, scratch_u32, oit, attn_item0 + uint32_t(slots), smem_u32(&ctl.o_sfa_full),
            smem_u32(&ctl.o_act_full[0]), smem_u32(&ctl.o_sf_full[0]), smem_u32(&ctl.o_wo_moved),
            epoch, kCp4Enabled ? ctl.o_order : kOGroupOrderIdentity, kCp4Enabled && ctl.o_one != 0);
    }
    // Exit guard, phase 2 of the cluster barrier (see the workers' arrival before FINAL): this
    // warp's arrival once its work is issued (after the phase-1 wait: the entry arrival's phase
    // completed long ago).
    cluster_wait();
    cluster_arrive_release();
  } else if (warp == kMmaWarp) {
    // The request lengths, this CTA's SCORE range and its physical KI pages (the whole warp, while
    // the PROJ operands are still in flight; SCORE, TOPK and the producer's page copies wait for
    // work_ready).
    if (lane < kBatch)
      ctl.kv[lane] = __ldg(p.kv_len + lane);
    // The multi-token mailbox generation: every CTA counts its multi-token calls once per call (its
    // word's load issued here, under the page-list copies below).
    uint32_t calls = 0u;
    if (lane == 0)
      calls = *oproj::mt_epoch_word(p, cta) + 1u;
    __syncwarp();
    // CP4 (config.cuh; the instances with the mode): the call's CP4 requests (lane b = request b),
    // evaluated only in a call with a request of at least kCp4MinPages history pages (the
    // peer-exchange parameters are read only then; a call of short requests runs the head-sharded
    // setup). The same flags on every CTA and rank of the call (kv and the context).
    uint32_t cp4_bits = 0u;
    int prank = -1;
    if constexpr (kCp4Enabled) {
      const bool any_long = __any_sync(
          0xffffffffu,
          lane < kBatch && history_pages(ctl.kv[lane < kBatch ? lane : 0]) >= kCp4MinPages);
      if (any_long) {
        prank = cp4::prank(p);
        cp4_bits = __ballot_sync(
            0xffffffffu, lane < kBatch && cp4_request(ctl.kv[lane < kBatch ? lane : 0], prank));
      }
    }
    // This CTA's row in the call (the whole warp): the static row, or with a CP4 request in the
    // call its per-call placement (call_row_cp4). Instances without the mode recompute the static
    // row at every use.
    const int cp4_row =
        kCp4Enabled && cp4_bits != 0u ? call_row_cp4(ctl.kv, cp4_bits, cta, lane) : cta_row(cta);
    auto my_row = [&]() -> int { return kCp4Enabled ? cp4_row : cta_row(cta); };
    // (a call holding a CP4 request: its only request of at least kOOneMinPages history pages on
    // this OPROJ CTA's own row makes the tile's OPROJ a single pass, both CTAs of its pair alike)
    const uint32_t one_long =
        cp4_bits != 0u
            ? __ballot_sync(0xffffffffu,
                            lane < kBatch && ((cp4_bits >> lane) & 1u) != 0u &&
                                history_pages(ctl.kv[lane < kBatch ? lane : 0]) >= kOOneMinPages)
            : 0u;
    // TOPK CTAs: the row's page-table entries into L2 (the selected pages are looked up after the
    // selection). A long table is bulk-copied into the scratch later (below, after the front).
    if (lane == 1 && is_topk_cta(cta)) {
      const int row = my_row(), b = row / kRows, visible = visible_pages(ctl.kv[b], row % kRows);
      const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
      if (visible <= score::kTopkCopyPages) {
        const uintptr_t lo = (first + 15) & ~uintptr_t(15);
        const uintptr_t hi = (first + uintptr_t(visible) * 4) & ~uintptr_t(15);
        if (hi > lo)
          prefetch_l2(reinterpret_cast<const void *>(lo), uint32_t(hi - lo));
        // (the unaligned head and tail lines too: the local page, always selected, is the table's
        // last entry)
        const int *row_table = reinterpret_cast<const int *>(first);
        asm volatile("prefetch.global.L2 [%0];" ::"l"(row_table));
        asm volatile("prefetch.global.L2 [%0];" ::"l"(row_table + visible - 1));
      }
    }
    uint64_t *px_word = nullptr;
    uint64_t px_prev = 0ull;
    if (lane == 0) {
      if (cp4_bits == 0u) {
        ctl.score = score_work(ctl.kv, cta);
      } else {
        score_work_cp4(ctl.kv, cta, prank, ctl.score); // (out of line)
        // This CTA's peer-exchange call counter: read and advanced in every call holding a CP4
        // request (the context-wide epoch).
        px_word = cp4::call_word(p, cta);
        px_prev = ld_relaxed_u64(px_word);
      }
    }
    __syncwarp();
    // The range's physical KI pages by asynchronous 4-byte copies, every entry in flight at once
    // (loads with dependent shared-memory stores would each wait one HBM round trip, about 21 in
    // series per lane at 1M, ahead of work_ready, which the first KI fills, the QI staging and the
    // first decodes wait for), then one wait.
    {
      const ScoreWork &w = ctl.score;
      const uint32_t pages_u32 = smem_u32(score_pages);
      if (cp4_bits == 0u) {
        for (int s = 0; s < w.segs; ++s)
          for (int j = lane; j < w.seg[s].count; j += 32)
            cp_async_4(pages_u32 + 4u * uint32_t(w.seg[s].local + j),
                       p.indexer_table + p.indexer_table_stride * w.seg[s].request +
                           w.seg[s].first + j);
      } else {
        // (a CP4 segment: this rank's pages 4 i + rank of the request)
        for (int s = 0; s < w.segs; ++s)
          for (int j = lane; j < w.seg[s].count; j += 32)
            cp_async_4(pages_u32 + 4u * uint32_t(w.seg[s].local + j),
                       p.indexer_table + p.indexer_table_stride * seg_request(w.seg[s]) +
                           seg_logical(w.seg[s], w.seg[s].first + j, prank));
      }
      cp_async_wait_all();
    }
    if (lane == 0) {
      // (the word holds the count mod 3, as in the other mega kernels: a raw u32 count would repeat
      // generation 0 at the 2^32 wrap, 2^32 not being a multiple of 3; the stage below is calls % 3
      // either way)
      *oproj::mt_epoch_word(p, cta) = calls % uint32_t(mailbox::kGenerations);
      ctl.mt_stage = int(calls % uint32_t(mailbox::kGenerations));
    }
    __syncwarp();
    if (lane == 0) {
      if constexpr (kCp4Enabled) {
        if (cp4_bits != 0u) {
          ctl.px_epoch = px_prev + 1ull;
          *px_word = px_prev + 1ull;
          ctl.cp4_range = score_has_cp4(ctl.score) ? 1 : 0;
        } else {
          ctl.px_epoch = 0ull;
          ctl.cp4_range = 0;
        }
        ctl.cp4_mask = cp4_bits;
        ctl.row = my_row();
        ctl.o_one = __popc(one_long) == 1 && is_row_cta(cta) && has_oproj_item(cta) &&
                            ((one_long >> (my_row() / kRows)) & 1u) != 0u
                        ? 1
                        : 0;
        ctl.o_order = cp4_bits != 0u ? o_group_order_cp4(ctl.kv, prank) : kOGroupOrderIdentity;
      }
      mbar_arrive(smem_u32(&ctl.work_ready));
    }
    const uint64_t epoch = call_epoch();
    const uint32_t tag = uint32_t(epoch);
    // (with CP4: whether this CTA's SCORE range holds a CP4 segment, written by lane 0 above)
    const bool cp4_range = kCp4Enabled && ctl.cp4_range != 0;
    // The SCORE range's QI tiles, staged by this warp while the workers finish their head tasks
    // (the Q finishers then go straight into SCORE); one arrival once every lane's stores are
    // proxy-fenced.
    if (ctl.score.items > 0 && !cp4_range) {
      score::stage_qi_tiles_warp<kDiag>(p, dl, scratch, ctl.score, tag, lane);
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(smem_u32(&ctl.qi_staged));
      }
    }
    // (a range with a CP4 segment on a Q / K / V finisher CTA at B = 9: its tiles, see
    // cp4_tiles_issue; the CP4 tiles lie in PROJ's region: after side_free)
    if constexpr (kCp4Enabled) {
      if (kBatch == 9 && ctl.score.items > 0 && cp4_range && cp4_tiles_issue) {
        mbar_wait<kDiag>(p, dl, 0x75bu, smem_u32(&ctl.side_free), 0u);
        score::stage_tiles_cp4_ext<kDiag>(
            p, scratch, &ctl.score, tag, ctl.px_epoch, lane, p.arena + arena::kQiRec,
            cp4::qi_rec(p, p.tp_rank, ctl.px_epoch, 0, 0, 0, 0), p.tp_rank);
        __syncwarp();
        if (lane == 0)
          mbar_arrive(smem_u32(&ctl.qi_staged));
      }
    }
    // TOPK CTAs with a long row table: its 16-byte-aligned span into the scratch's tail (the
    // lookups after the selection read it), issued once the front is over (the QI tiles are staged:
    // the head finishers are done) so that its HBM reads do not delay the layer-input, weight and
    // partial traffic of the front; TOPK follows SCORE.
    if (lane == 0 && is_topk_cta(cta)) {
      const int row = my_row(), b = row / kRows, visible = visible_pages(ctl.kv[b], row % kRows);
      if (visible > score::kTopkCopyPages) {
        // (kBox1Early: the scratch's tail held PROJ's box 1 until every accumulator was complete)
        if constexpr (kBox1Early)
          mbar_wait<kDiag>(p, dl, 0x74fu, smem_u32(&ctl.side_free), 0u);
        const uintptr_t first = reinterpret_cast<uintptr_t>(p.kv_indices + p.kv_table_stride * b);
        const uintptr_t lo = score::topk_table_src(p, b);
        const uintptr_t hi = (first + uintptr_t(visible) * 4 + 15) & ~uintptr_t(15);
        mbar_arrive_expect_tx(smem_u32(&ctl.table_full), uint32_t(hi - lo));
        bulk_g2s(scratch_u32 + score::kTopkTableBig, reinterpret_cast<const void *>(lo),
                 uint32_t(hi - lo), smem_u32(&ctl.table_full), l2_evict_first());
      }
    }
    __syncwarp();
    if (elect_one()) {
      if (!cp4_range) {
        score::issue_score<kDiag>(p, dl, tmem, scratch_u32, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                  smem_u32(&ctl.mma_done[0]), 0);
      } else {
        // (a range with a CP4 segment: the workers stage its tiles, see score::score_workers_cp4)
        if (ctl.score.items > 0)
          mbar_wait<kDiag>(p, dl, 0x74bu, smem_u32(&ctl.qi_staged), 0u);
        score::issue_score_cp4<kDiag>(p, dl, tmem, scratch_u32, ctl.score,
                                      smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), 0);
      }
    }
    __syncwarp();
    // OPROJ CTAs with a long SCORE range: the Wo item's blocks and scale atoms into L2 as this
    // CTA's SCORE products end. At long kv every CTA streams its ATTN K / V pages from HBM right
    // after TOPK, and the producer's Wo copies (after ATTN's ring items) queued behind them landed
    // microseconds after the token groups' merges; SCORE's tail (the other CTAs still finish their
    // ranges) leaves HBM capacity for these 128 KB, read back from L2 after ATTN. The
    // kernel-parameter lines of the call's tail (TOPK's row table, the merges' outputs and value
    // scale, OPROJ's mailbox publish) read into the SM's constant cache by this warp once its SCORE
    // products are issued: after SCORE's stream they may have left it, and the workers' and the
    // publish's first reads of them sit on the call's critical path.
    asm volatile("" ::"l"(reinterpret_cast<uint64_t>(p.kv_indices)), "l"(p.kv_table_stride),
                 "l"(reinterpret_cast<uint64_t>(p.o_out)),
                 "l"(reinterpret_cast<uint64_t>(p.o_sf_out)), "f"(p.v_out_scale),
                 "l"(reinterpret_cast<uint64_t>(p.tp_multicast)), "l"(p.tp_mt_payload_offset),
                 "r"(p.tp_rank));
    if (oproj && ctl.score.pages >= kWoHintRange && elect_one()) {
      for (int b = 0; b < oit.blocks; b += kBlocksPerSlot)
        tma_prefetch_3d(&p.tm_wo, 0, oit.head * kTileM, oit.block0 + b);
      prefetch_l2(p.wo_sf + (size_t(oit.head) * kAttnBlocks + oit.block0) * kSfAtomBytes,
                  uint32_t(oit.blocks) * kSfAtomBytes);
    }
    __syncwarp();
    // Row CTAs: the row's Q tile staged here while the workers run TOPK (its region held SCORE's
    // side KI buffers until every worker left SCORE): the workers then go from TOPK straight to the
    // first pages' keys, and each group's first QK product waits for q_staged. Before the KvReady
    // acquire below: at short kv (every page selected, the first ring round already copied) the Q
    // tile is the first QK products' last operand.
    if (row_attn) {
      mbar_wait<kDiag>(p, dl, 0x74au, smem_u32(&ctl.ring_free), 0u);
      attn::stage_row_q_warp<kDiag>(p, dl, scratch, my_row(), tag, lane);
      __syncwarp();
      if (lane == 0)
        mbar_arrive(smem_u32(&ctl.q_staged));
    }
    __syncwarp();
    // Row CTAs: KvReady (every request's new K / V cache rows) acquired here, while SCORE and TOPK
    // finish (the issue thread is idle until ATTN's later rounds), then one local arrival: the
    // producer's copies of pages that may hold this call's rows wait for it instead of an L2 round
    // trip between the selection and the local page's copy.
    // (No K / V finisher waits on this thread: this CTA's own finish precedes its SCORE products,
    // issued above.)
    if (row_attn && elect_one()) {
      Counter::at(p.arena, arena::kCntKvReady)
          .spin<kDiag>(p, dl, 0x502u, uint64_t(kKvReadyArrivals) * epoch);
      mbar_arrive(smem_u32(&ctl.kv_acquired));
    }
    __syncwarp();
    // Row CTAs: the row's selected K / V pages beyond the first ring round into L2 ahead of the
    // producer's copies (issued by the idle issue thread: a bulk prefetch can stall its issuing
    // thread). When the row sees at most kTopK pages its selection (all of them) is known before
    // TOPK. (A request of at most kKvPrefetchPages pages had all its K / V pages hinted by its row
    // CTAs' producers during SCORE: no second hint, whose bulk prefetches would share the SM's copy
    // engine with the later rounds' copies.)
    if (elect_one() && row_attn &&
        visible_pages(ctl.kv[my_row() / kRows], kRows - 1) > kKvPrefetchPages) {
      const int row = my_row(), b = row / kRows, visible = visible_pages(ctl.kv[b], row % kRows);
      // The CTA's slots s0 .. s1 - 1 (pair mode: its half of the row's).
      const int s0 = cta_slot0(cta), s1 = s0 + cta_slots(cta);
      if (visible <= kTopK) {
        for (int s = s0 + kRingSlots; s < min(visible, s1); ++s)
          score::prefetch_kv_page(p, __ldg(p.kv_indices + p.kv_table_stride * b + s));
      } else {
        // Once the first ring round landed: its copies are on the critical path, and the later
        // rounds' hints (from every CTA at once) would otherwise share HBM with them; the later
        // rounds stream during the first round.
        mbar_wait<kDiag>(p, dl, 0x743u, smem_u32(&ctl.kv_round1), 0u);
        for (int s = s0 + kRingSlots; s < s1; ++s)
          if (ctl.topk_phys[s] >= 0)
            score::prefetch_kv_page(p, ctl.topk_phys[s]);
      }
    }
    // OPROJ CTAs of a short request (its K / V pages were hinted into L2 before TOPK: HBM is idle
    // during its ATTN): the Wo item's blocks and scale atoms into L2 once the first ATTN round
    // landed, so the producer's Wo copies (after ATTN's ring items) read L2. Longer requests stream
    // their ATTN pages from HBM then.
    if (oproj && row_attn) {
      const int row = my_row();
      if (visible_pages(ctl.kv[row / kRows], kRows - 1) <= kKvPrefetchPages && elect_one()) {
        mbar_wait<kDiag>(p, dl, 0x74eu, smem_u32(&ctl.kv_round1), 0u);
        for (int b = 0; b < oit.blocks; b += kBlocksPerSlot)
          tma_prefetch_3d(&p.tm_wo, 0, oit.head * kTileM, oit.block0 + b);
        prefetch_l2(p.wo_sf + (size_t(oit.head) * kAttnBlocks + oit.block0) * kSfAtomBytes,
                    uint32_t(oit.blocks) * kSfAtomBytes);
      }
    }
    __syncwarp();
    // OPROJ: the Wo item's MMAs token group by token group (once the workers moved the Wo blocks to
    // tensor memory).
    if (oproj && elect_one())
      oproj::issue_oproj<kDiag>(
          p, dl, ring, tmem, scratch_u32, attn_item0, &ctl.attn_count, smem_u32(&ctl.o_act_full[0]),
          smem_u32(&ctl.o_sf_full[0]), smem_u32(&ctl.o_sfa_full), smem_u32(&ctl.o_acc_part[0]),
          smem_u32(&ctl.o_wo_moved), smem_u32(&ctl.attn_done), smem_u32(&ctl.merge_done),
          kCp4Enabled ? ctl.o_order : kOGroupOrderIdentity, kCp4Enabled && ctl.o_one != 0);
    __syncwarp();
    // Exit guard, phase 2 of the cluster barrier (see the workers' arrival before FINAL).
    cluster_wait();
    cluster_arrive_release();
  } else {
    bool clustered =
        false; // the worker threads passed the cluster wait (pair mode: before the ATTN exchange)
    // This CTA's head-finisher task (none: nh = 0).
    const FinishTask task = finish_task(cta);
    const bool finish = task.nh != 0; // all 16 worker warps (see proj::fin_token)
    // ---- NORM (one token per CTA on the last kNormCtas CTAs; independent of every other CTA) ----
    if (norm_cta)
      proj::norm_slice(p, scratch, cta - kNormCtaBase, tid, warp, lane, norm_in,
                       &ctl.norm_loads_done);
    // The finisher's per-token inputs (gammas, slot, RoPE row) depend on no CTA: loaded after NORM
    // (the RoPE row's address depends on a position load; waited before NORM it would hold up the
    // XqReady arrival).
    proj::FinInputs fin;
    if (finish && proj::fin_active(task, warp))
      proj::fin_prefetch(p, task.head, proj::fin_token(task, warp), lane, fin);
    // ---- PROJ: the accumulator as partial records ----
    if (proj) {
      proj::run_proj_parts<kDiag>(p, dl, ring, tmem, scratch_u32, it, smem_u32(&ctl.act_full[0]),
                                  smem_u32(&ctl.act_sf_full), smem_u32(&ctl.sfa_full),
                                  smem_u32(&ctl.acc_part), 0u, kWeightScale,
                                  smem_u32(&ctl.wts_ready[0]), warp, lane);
      // The MMAs have read the PROJ operands in the scratch (the accumulator barrier passed):
      // SCORE's side KI buffers over them may be filled while the partials are stored and the heads
      // finished.
      if (tid == 0)
        mbar_arrive(smem_u32(&ctl.side_free));
      proj::store_partials(p, tmem, it, warp, lane);
      // The head finishers acquire this counter, then read the partials: one release per
      // (head, K split). (The accumulator reads precede SCORE's operand writes over those columns.)
      tc_fence_before();
      worker_sync();
      if (tid == 0) {
        uint64_t *w[1] = {Counter::at(p.arena, arena::kCntPartReady0 + it.head).word};
        release_counters(w, 1);
      }
    } else if (tid == 0) {
      // No PROJ item: the scratch held at most NORM's statistic (read before norm_slice's last
      // worker barrier).
      fence_proxy_async_shared();
      mbar_arrive(smem_u32(&ctl.side_free));
    }
    if (finish && proj::fin_active(task, warp))
      proj::fin_rope(p, task.head, proj::fin_token(task, warp), lane, fin);
    const uint64_t epoch = call_epoch();
    const uint32_t tag = uint32_t(epoch);
    // ---- head finishers: QI / KI first (SCORE polls the QI records; its pages that may hold this
    // call's rows wait for KiReady), Q heads and K / V after this CTA's first SCORE pages are
    // decoded (their products run while the Q / K / V partials of the NORM CTAs' PROJ items are
    // awaited) ----
    if (finish && task.head >= kHeadQi) {
      // A QI task of a CP4 request all-gathers its records (this call's CP4 epoch and requests,
      // published with work_ready: the setup's work list is complete long before the QI partials,
      // so the wait passes at once).
      uint64_t qi_px = 0ull;
      if constexpr (kCp4Enabled) {
        if (task.head == kHeadQi) {
          mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
          if (((ctl.cp4_mask >> (task.tok0 / kRows)) & 1u) != 0u)
            qi_px = ctl.px_epoch;
        }
      }
      proj::qkfin_records<kDiag>(p, dl, task, fin, epoch, tag, tid, qi_px);
      worker_sync();
      if (tid == 0) {
        if (task.head == kHeadQi) {
          // (pushes the QI records out at once: SCORE polls them. Not after a CP4 request's
          // all-gather: the fence is cumulative over the CTA's stores, the other ranks' LL records
          // among them, and would hold this CTA, whose CP4 pages every CP4 row's selection waits
          // for, for their NVLink round trip; the tagged records need no fence.)
          if (qi_px == 0ull)
            fence_acq_rel_gpu();
        } else {
          // KI cache rows: later page copies of other CTAs wait for this counter.
          uint64_t *w[1] = {Counter::at(p.arena, proj::ready_counter(task.head)).word};
          release_counters(w, 1);
        }
      }
      proj::drop_partials(p, task, tid); // (after the release: see proj::drop_partials)
    }
    mbar_wait<kDiag>(p, dl, 0x741u, smem_u32(&ctl.work_ready), 0u);
    const bool cp4_range =
        kCp4Enabled && ctl.cp4_range != 0; // (with CP4: this CTA's SCORE range holds a CP4 segment)
    // (L2 warming, see sync.cuh) A TOPK CTA of a row with at most kWarmScorePages visible pages
    // (pair rows: half 0): the lines of the row's score records (written by the SCORE CTAs, polled
    // by this CTA's selection), one per thread.
    if (is_topk_cta(cta) && pair_half(cta) == 0) {
      const int row = call_row(), visible = visible_pages(ctl.kv[row / kRows], row % kRows);
      if (visible > kTopK && visible <= kWarmScorePages && tid < ((visible - 1) * 8 + 127) / 128)
        prefetch_line(p.arena + arena::kScoreRec + size_t(row) * kMaxPages * 8 + size_t(tid) * 128);
    }
    const bool scoring = ctl.score.items > 0;
    if (scoring)
      score::score_predecode<kDiag>(p, dl, ki, tmem, ctl.score, smem_u32(&ctl.dq_ready[0]),
                                    warp / kGroupWarps, warp % kGroupWarps, lane);
    if (finish && task.head < kHeadQi) {
      proj::qkfin_records<kDiag>(p, dl, task, fin, epoch, tag, tid);
      worker_sync();
      if (tid == 0 && task.head >= kHeads) {
        // K / V cache rows: later page copies of other CTAs wait for this counter.
        uint64_t *w[1] = {Counter::at(p.arena, proj::ready_counter(task.head)).word};
        release_counters(w, 1);
      }
      proj::drop_partials(p, task, tid); // (after the release: see proj::drop_partials)
    }
    // ---- SCORE: the range's pages on the four worker groups ----
    if (scoring) {
      if (!cp4_range) {
        mbar_wait<kDiag>(p, dl, 0x748u, smem_u32(&ctl.qi_staged), 0u); // the issue warp's QI tiles
        score::score_group<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages,
                                  smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]), epoch,
                                  tag, warp / kGroupWarps, warp % kGroupWarps, lane, true);
      } else {
        // (a range with a CP4 segment: the tiles by the worker threads, then the CP4 loops)
        score::score_workers_cp4<kDiag>(p, dl, ki, scratch, tmem, ctl.score, ctl.kv, score_pages,
                                        smem_u32(&ctl.dq_ready[0]), smem_u32(&ctl.mma_done[0]),
                                        smem_u32(&ctl.qi_staged), epoch, tag, ctl.px_epoch, tid,
                                        !cp4_tiles_issue);
      }
    }
    // Pair rows: the peer's barrier initializations are visible from here on (its TopK result and
    // the merge exchange); whether the peer's TopK result has already landed (then this CTA takes
    // it instead of selecting, see topk_row).
    const bool pair_topk = is_topk_cta(cta) && is_pair_cta(cta);
    if (pair_topk) {
      cluster_wait();
      clustered = true;
      if (tid == 0) {
        bool split = false;
        if constexpr (kCp4Enabled) {
          // (a 1M-class CP4 row's two CTAs each rank half of its pages and exchange their keys:
          // never the peer's result, see topk_row's cp4_split)
          const int row = ctl.row, b = row / kRows;
          split = ((ctl.cp4_mask >> b) & 1u) != 0u &&
                  visible_pages(ctl.kv[b], row % kRows) - 1 > 8 * topk::kSelThreads;
        }
        ctl.topk_use_peer = !split && mbar_test_cluster(smem_u32(&ctl.topk_peer_full), 0u) ? 1 : 0;
      }
    }
    // Every group has left SCORE (its KI buffers in the ring's region and the scratch): the
    // producer may fill the ring with ATTN pages or Wo blocks, TOPK may use the scratch.
    worker_sync();
    if (tid == 0)
      mbar_arrive(smem_u32(&ctl.ring_free));
    // ---- TOPK: row cta (row CTAs) ----
    if (is_topk_cta(cta)) {
      const int row = call_row();
      score::topk_row<kDiag>(p, scratch, row, ctl.kv[row / kRows], tag, tid, pair_half(cta),
                             is_pair_cta(cta), ctl.topk_logical, ctl.topk_phys, &ctl.attn_count,
                             smem_u32(&ctl.topk_done), smem_u32(&ctl.table_full), ctl.kv_block_out,
                             pair_topk && ctl.topk_use_peer != 0, ctl.topk_peer,
                             smem_u32(&ctl.topk_peer[0]), smem_u32(&ctl.topk_peer_full),
                             kCp4Enabled && ((ctl.cp4_mask >> (row / kRows)) & 1u) != 0u,
                             kCp4Enabled ? ctl.px_epoch : 0ull);
    }
    // ---- ATTN: the row's selected pages on the four worker groups, then COMBINE: the row's 16
    // splits merged in this CTA (MXFP8 o_out / o_sf_out, read back by OPROJ's TMA after the row's
    // token-group counter) ----
    if (row_attn) {
      worker_sync(); // the selection is in shared memory; the TopK scratch may be reused
      const int row = call_row(), b = row / kRows, slots = attn_slots();
      // (the row's Q tile: staged by the issue warp, q_staged)
      const int g = warp / kGroupWarps;
      const int s0 = cta_slot0(cta); // the CTA's first slot (local slot j = s0 + j)
      attn::run_row_items<kDiag>(p, dl, ring, scratch, tmem, ctl.topk_logical + s0, ctl.attn_count,
                                 ctl.kv[b], row % kRows, attn_item0, smem_u32(&ctl.attn_gqk[g]),
                                 smem_u32(&ctl.attn_gpv[g]), g, warp % kGroupWarps, lane,
                                 smem_u32(&ctl.kv_round1), smem_u32(&ctl.attn_vfull[0]),
                                 smem_u32(&ctl.attn_vfull2[0]), smem_u32(&ctl.q_staged));
      tc_fence_before();
      // every PV product is complete (each group waited its own) and the (m, l) are written
      worker_sync();
      tc_fence_after();
      // the issue thread copies the Wo blocks during the merge
      if (tid == 0)
        mbar_arrive(smem_u32(&ctl.attn_done));
      // (B = 9: every row CTA is a pair CTA; the solo merge is not compiled)
      if (kPairAttn || is_pair_cta(cta)) {
        // The peer's barrier initializations are visible from here on (the exchange's remote
        // arrivals and stores).
        if (!clustered) {
          cluster_wait();
          clustered = true;
        }
        attn::merge_pair<kDiag>(
            p, dl, scratch, tmem, row, pair_half(cta), slots, smem_u32(&ctl.merge_done),
            smem_u32(&ctl.pair_recv), smem_u32(&ctl.pair_free), smem_u32(&ctl.pair_stat),
            smem_u32(&ctl.pair_stat_recv[0]), ctl.pair_stat_recv, tid, warp, lane);
      } else {
        attn::merge_solo(p, scratch, tmem, row, slots, smem_u32(&ctl.merge_done), tid, warp, lane);
      }
      tc_fence_before(); // the merge's tensor-memory reads precede OPROJ's scale copies
    } else if (tid == 0) {
      mbar_arrive(smem_u32(&ctl.attn_done)); // no ATTN role: the columns are free
    }
    // o_out / o_sf_out and the row's group scale atoms are read back by OPROJ's TMA / bulk copies
    // after the row's token-group counter (their proxy fence): one release per row CTA and call.
    worker_sync();
    if (tid == 0) {
      // (Row CTAs: every warp arrived on merge_done once its splits' tensor-memory loads completed,
      // early in the merge: the issue thread's Wo copies into tensor memory then overlap the
      // merge's arithmetic.)
      // (fence above, this barrier)
      if (!row_attn)
        mbar_arrive_count(smem_u32(&ctl.merge_done), kWorkerWarps);
      if (row_attn) {
        // (with CP4 two arrivals per row in either mode, see o_group_arrivals)
        if constexpr (kCp4Enabled)
          Counter::at(p.arena, arena::kCntOGroup0 + call_row() / kOGroupTokens)
              .arrive(is_pair_cta(cta) ? 1ull : 2ull);
        else
          Counter::at(p.arena, arena::kCntOGroup0 + cta_row(cta) / kOGroupTokens).arrive_one();
      }
    }
    // ---- OPROJ: the Wo blocks into tensor memory, the MMAs (worker warp 0), then the accumulator
    // reduced / published by the 16 worker warps ----
    if (oproj) {
      // This CTA's ATTN is over (the barrier above): the other CTA of the cluster may write its
      // chunks into the receive buffer from now on (the cluster wait makes the other CTA's barrier
      // initializations visible first; pair mode: done before the ATTN exchange).
      if (!clustered) {
        cluster_wait();
        clustered = true;
      }
      if (tid == 0) {
        // Arm the exchange barriers with the bytes the other split will store into this CTA's
        // receive buffer (before it may store: it waits for the peer_free arrival below), then
        // release the buffer to it.
        for (int j = 0; j < kOGroups; ++j) {
          const int chunks = oproj::xchg_chunks(oit.split, j);
          if (chunks > 0)
            mbar_arrive_expect_tx(smem_u32(&ctl.o_xchg[j]),
                                  uint32_t(chunks) * oproj::kXchgChunkBytes);
        }
        mbar_arrive_remote(cluster_map(smem_u32(&ctl.o_peer_free), uint32_t(1 - oit.split)));
      }
      // (The issue thread copies the Wo blocks into tensor memory and commits o_wo_moved: see
      // issue_oproj.)
      oproj::reduce_publish<kDiag>(p, dl, scratch, tmem, oit, ctl.mt_stage,
                                   smem_u32(&ctl.o_acc_part[0]), smem_u32(&ctl.o_xchg[0]),
                                   smem_u32(&ctl.o_peer_free),
                                   kCp4Enabled ? ctl.o_order : kOGroupOrderIdentity, warp, lane);
    }
    // Exit guard, phase 2 of the cluster barrier: every thread of both CTAs of the cluster arrives
    // once (workers here, after this CTA's last distributed-shared-memory exchange: the pair
    // merge's and OPROJ's receive waits passed, so the peer's asynchronous copies / stores into
    // this CTA are complete) and waits right before the exit (below). A CTA thus exits only after
    // the peer passed its own receive waits, i.e. after the peer observed every asynchronous copy /
    // store this CTA sent (and read from its shared memory) as complete: nothing of this CTA is
    // still in flight at its exit, and no CTA of the cluster still accesses its shared memory.
    // (Threads that never waited for the entry phase do it first, so every thread executes arrive /
    // wait twice on every path.)
    if (!clustered)
      cluster_wait();
    // Pair rows: the peer's TopK result (sent once by every pair CTA) has landed before this CTA's
    // exit-guard arrival.
    if (pair_topk && tid == 0)
      mbar_wait_cluster<kDiag>(p, dl, 0x463u, smem_u32(&ctl.topk_peer_full), 0u);
    cluster_arrive_release();
    // ---- FINAL: token cta - kFinalCtaBase ----
    if (is_final_cta(cta) && tid < oproj::kFinalThreads)
      oproj::final_token<kDiag>(p, dl, scratch, cta - kFinalCtaBase, ctl.mt_stage, tid, warp, lane);
  }

  // Exit guard (phase 2): the other CTA of the cluster passed its receive waits (see the workers'
  // arrival before FINAL).
  cluster_wait();
  // Every tensor-memory access of the CTA is complete before the allocating warp frees it.
  tc_fence_before();
  cta_sync();
  if (warp == kMmaWarp) {
    tc_fence_after();
    tmem_free(tmem, kTmemCols);
  }
}

} // namespace mega_attention_b9_12::MEGA_ATTENTION_NS
