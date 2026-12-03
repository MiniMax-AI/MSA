/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
 * All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// The non-mega Attention for two requests per call: one call = nine stage kernels, one per OP of the persistent
// mega kernel, launched back to back with programmatic dependent launch (templates/attention_instance_b2.cuh). Block
// b of a stage plays mega CTA stage_cta(stage, b) and runs that CTA's OP device code of the mega kernel unchanged
// (collective/*.cuh); every hand-off between OPs that crossed CTAs in the mega kernel (tagged records, arrival
// counters) is now ordered by the kernel boundary: work that does not read a predecessor's output (barrier init,
// tensor-memory allocation, tensor-map prefetch, weight tiles and old cache pages into the ring, weight scales,
// call inputs) runs before griddepcontrol.wait, every read of a predecessor's output after it. kDiag compiles phase
// masks, the wait deadline and timestamps.
#pragma once

#include <type_traits>

#include "../collective/op_attn.cuh"
#include "../collective/op_oproj.cuh"

namespace attention_b1_2::ATTENTION_NS {

struct SharedControl {
  uint64_t bars[2 * kRingSlots];
  uint64_t epoch;
  int kv[kBatch];  // per-request KV lengths of this call
  int stage[2];    // mailbox generation (both entries: the multi-token mailbox has one per call)
  attn::KvInfo kv_info[kBatch];
  ScoreWork score;    // this CTA's SCORE segments (shared memory: the producer has few registers)
  uint64_t xq_bar;    // TOPK: the row's page table landed in ring slot 0
  int ki_pages[kMaxScorePagesPerCta];  // physical KI pages of this CTA's SCORE range
  // SCORE tensor-core path:
  uint64_t a_full[3];  // every consumer warp dequantized its slice of buffer b's item
  uint64_t d_full[3];  // the MMAs of buffer b's item completed
  uint32_t tmem_base;  // tensor memory of this CTA
  // ATTN (two requests): half h's S^T MMAs completed; the halves' tensor memory.
  uint64_t attn_bar[2];
  uint32_t attn_tmem;
};

enum TraceId {
  kTrEntry = 0,
  kTrProjEnd,
  kTrScoreEnd,
  kTrTopkEnd,
  kTrAttnEnd,
  kTrCombineEnd,
  kTrOprojEnd,
  kTrFinalEnd,
  kTrStageInput,
  kTrItem0,  // kTrItem0 + i: end of PROJ item i (four slots)
  kTrProducerKv = 16,
  kTrProducerEnd,
  kTrProducerWo,
  kTrAcq0 = 20,  // kTrAcq0 + i: PROJ item i data acquired
  kTrAttnQ = 24,
  kTrAttnData,
  kTrOprojReady,
  kTrOprojFrag,
  kTrFinalData,
  kTrNormEnd,
  kTrXqReady,
  kTrFinishAcq = 19,  // head finisher: partial records read
  kTrScoreQi = 13,    // SCORE: QI tiles staged
  kTrCombineGo = 14,
  kTrCombineMath = 15,
  // Diagnostic stamps of the stage waits (ids printed by ring_trace.py under the names in parentheses).
  kTrTilesLanded = 10,  // PROJ: every weight tile landed (item1)
  kTrWaitProj = 11,     // PROJ: past griddepcontrol.wait (item2)
  kTrWaitTac = 14,      // TAC: past griddepcontrol.wait (combine_go)
  kTrWaitLate = 15,     // OPROJ (rows 0..127) / FINAL (rows 128..): past griddepcontrol.wait (combine_math)
};

// The call epoch (record tags): one arena word holding the number of completed calls. Every stage kernel of a
// call reads it (+ 1); the last stage (FINAL) advances it after griddepcontrol.wait, i.e. once every other stage
// of the call has completed, and the next call's first stage is a full stream dependency.
__device__ __forceinline__ uint64_t *call_epoch_word(const Params &p) {
  return reinterpret_cast<uint64_t *>(p.arena + arena::kEpochs);
}
__device__ __forceinline__ uint64_t call_epoch(const Params &p) { return ld_relaxed_u64(call_epoch_word(p)) + 1ull; }
// The multi-token mailbox generation of mega CTA `cta` in this call: its generation word counts the completed
// calls (the FINAL stage advances every word once per call, see final_kernel).
__device__ __forceinline__ int mt_generation(const Params &p, int cta) {
  return int((*oproj::mt_epoch_word(p, cta) + 1u) % uint32_t(mailbox::kGenerations));
}

// Dynamic shared memory of the ring stages: the 1024-aligned page ring, then the consumer scratch.
__device__ __forceinline__ uint8_t *ring_base(uint8_t *dyn_smem) {
  return dyn_smem + ((1024u - (smem_u32(dyn_smem) & 1023u)) & 1023u);
}

// ---- L2 warm-up of the PROJ weight scales by the NORM stage ----
// NORM block `block`'s share of the projection weight scales (call-independent weights): the PROJ CTAs load them
// right after issuing their weight tiles, so these loads would otherwise queue behind the whole tile stream.
__device__ __forceinline__ void prefetch_proj_scales(const Params &p, int block) {
  constexpr uint32_t kBytes = uint32_t(kProjRows) * (kHidden / 32);  // 480 KB of UE8M0 scales
  constexpr uint32_t kShare = (kBytes / kNormCtas + 15u) & ~15u;
  const uint32_t first = uint32_t(block) * kShare;
  if (first < kBytes) prefetch_l2(p.proj_sf + first, min(kShare, kBytes - first));
}

// ---- L2 warm-up of the PROJ weights by a ninth NORM warp ----
// The PROJ CTAs land a PDL launch latency after NORM's entry trigger and only then issue their weight-tile copies;
// until then the HBM idles, and the PROJ GEMV waits on the tile stream. NORM's ninth warp L2-prefetches the first
// two weight tiles of every PROJ CTA (weights: call inputs) and this CTA's share of the weight scales right at entry,
// so those copies hit L2 and the HBM streams only the remaining tiles. A warp of its own: its prefetch instructions
// may wait for the TMA unit without delaying the NORM warps (or their entry trigger).
constexpr int kNormThreads = kConsumerThreads + 32;
__device__ __forceinline__ void norm_prefetch_warp(const Params &p, int block, int lane) {
  if (lane == 31) {
    prefetch_proj_scales(p, block);
    return;
  }
  constexpr int kTiles = 2 * kProjCtas;  // PROJ CTA i / 2, item i % 2
  for (int i = block + lane * kNormCtas; i < kTiles; i += 31 * kNormCtas) {
    const int cta = stage_cta(kStProj, i >> 1), item = i & 1;
    if (item < proj_items(cta))
      prefetch_tile_l2(&p.tm_proj, 0, proj_tile(cta, item) * kTileRows, proj_seg(cta) * (kTileK / 128));
  }
}

// ---- NORM: CTA (token c % kTokens, K slice c / kTokens) -------------------------------------------------
// The first stage: launched like the mega kernel (no programmatic dependency); its wait is a no-op and it lets
// the PROJ stage launch at once (PROJ streams its weight tiles while NORM runs).
template <bool kDiag>
__global__ __launch_bounds__(kNormThreads, 1) void norm_kernel(const __grid_constant__ Params p) {
  __shared__ __align__(16) uint8_t scratch[proj::kNormStage + (kNormSliceK / 128) * 33 * 4];
  __shared__ uint32_t norm_tag;
  const int cta = stage_cta(kStNorm, blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  if (warp == kConsumerWarps) {  // the weight prefetch warp
    if (mask & kPhProj) norm_prefetch_warp(p, int(blockIdx.x), lane);
    return;
  }
  const int c = cta - kNormCtaBase;
  // The input loads first, so their latency overlaps the entry code.
  proj::NormIn norm_in;
  if (mask & kPhProj) proj::norm_load(p, c % kTokens, c / kTokens, tid, norm_in);
  // (This CTA's share of the PROJ weight scales is warmed in L2 by its prefetch warp.)
  trace<kDiag>(p, kTrEntry, tid);
  griddep_sync();
  const uint32_t epoch = tid == 0 ? uint32_t(call_epoch(p)) : 0u;  // thread 0's value is published by norm_slice
  if (mask & kPhProj) {
    proj::norm_slice(p, scratch, c % kTokens, c / kTokens, norm_in, tid, warp, lane, &norm_tag, epoch);
    trace<kDiag>(p, kTrNormEnd, tid);
  }
}

// ---- PROJ: 480 items (160 tiles x 3 K segments), <= 4 per CTA (CTAs 0..143) -----------------------------
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void proj_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = ring_base(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = stage_cta(kStProj, blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  const int n_proj = (mask & kPhProj) ? proj_items(cta) : 0;
  const int seg = proj_seg(cta);
  if (tid == kConsumerThreads) {
    // Every projection tile of this CTA at entry: the weights do not depend on the NORM stage, so the whole
    // stream is in flight while NORM runs (n_proj <= 4 <= kRingSlots: no slot is reused).
    mbar_init(smem_u32(&ctl.xq_bar), 1);  // the activation image's bulk copies
    ring_init(ctl.bars, true);             // fences the barrier initializations
    prefetch_tensormap(&p.tm_proj);
    const Ring ring = make_ring(ring_mem, ctl.bars);
    const uint64_t policy = l2_evict_first();
    Deadline<kDiag> d0;
    d0.start(p);
    for (int i = 0; i < n_proj; ++i) {
      ring_reserve<kDiag>(p, d0, ring, uint32_t(i));
      ring_expect(ring, uint32_t(i), kSlotBytes);
      tma_load_3d(ring.slot(uint32_t(i)), &p.tm_proj, 0, proj_tile(cta, i) * kTileRows, seg * (kTileK / 128),
                  ring.full_bar(uint32_t(i)), policy);
    }
    trace<kDiag>(p, kTrProducerEnd, 0);  // diag: every PROJ tile issued (printed as prod_end)
  }
  if (tid == 0) {
    ctl.epoch = call_epoch(p);
#pragma unroll
    for (int b = 0; b < kBatch; ++b) ctl.kv[b] = __ldg(p.kv_len + b);
  }
  __syncthreads();
  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    return;
  }
  setmaxnreg_consumer();
  int kv[kBatch];
#pragma unroll
  for (int b = 0; b < kBatch; ++b) kv[b] = ctl.kv[b];
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (n_proj == 0) {
    griddep_sync();
    return;
  }
  uint32_t sfw[4][2][2];
#pragma unroll
  for (int i = 0; i < 4; ++i)
    if (i < n_proj)
      proj::load_weight_scales(p.proj_sf, kHidden, proj_tile(cta, i), seg * (kTileK / 128) + 2 * warp, lane, sfw[i]);
  // This CTA's K segment of the activation image (kTokens x 2 KB + scales), after the two fold buffers.
  constexpr uint32_t kXqStage = kBatch == 1 ? 16384 : 17408, kSegGroups = kTileK / 32;  // 64 K32 groups per segment
  // Token rows of the staged payload are padded by 32 bytes: the eight tokens of a warp's B-fragment load
  // then start in different bank groups (a 2048-byte stride put them all on the same eight banks).
  constexpr uint32_t kXqRow = kSegGroups * 32 + 32, kXqScales = kXqStage + kTokens * kXqRow;
  static_assert(kXqStage >= proj::kFold + 2 * kConsumerWarps * kTileRows * kTokens * 4 &&
                    kXqScales + kTokens * kSegGroups <= kScratchBytes,
                "activation staging fits the scratch after the fold buffers");
  if (tid == 0) warm_region(p.arena, arena::kXqImg, arena::kImgEnd - arena::kXqImg);  // the images' pages
  griddep_sync();  // the NORM stage's activation image
  trace<kDiag>(p, kTrWaitProj, tid);  // diag: PROJ past griddepcontrol.wait (printed as item2)
  // This CTA's K segment of the activation image (plain, in the staging order): one bulk copy per token row (2 KB
  // into its padded staging row) and one of the segment's scales, completing on xq_bar.
  const uint32_t xq_bar = smem_u32(&ctl.xq_bar);
  if (tid == 0) {
    fence_proxy_async_global();  // the image: generic stores of the NORM stage, read through the async proxy
    mbar_arrive_expect_tx(xq_bar, uint32_t(kTokens * (kTileK + kSegGroups)));
    for (int t = 0; t < kTokens; ++t)
      bulk_g2s_plain(smem_u32(scratch + kXqStage + t * kXqRow),
                     p.arena + arena::kXqImg + size_t(t) * kHidden + size_t(seg) * kTileK, uint32_t(kTileK), xq_bar);
    bulk_g2s_plain(smem_u32(scratch + kXqScales), p.arena + arena::kXqImgSc + size_t(seg) * kTokens * kSegGroups,
                   uint32_t(kTokens * kSegGroups), xq_bar);
  }
  mbar_wait<kDiag>(p, dl, 0x920u, xq_bar, 0u);
  trace<kDiag>(p, kTrXqReady, tid);  // diag: activation segment staged in shared memory
  proj::BFragH frag[kBatch];  // token block b = request b
#pragma unroll
  for (int b = 0; b < kBatch; ++b) {
    proj::BFrag raw;
    proj::smem_bfrag(scratch + kXqStage, scratch + kXqScales, kSegGroups, kXqRow, warp * kGroupsPerWarp, lane, raw,
                     kRows * b);
    proj::unpack_bfrag(raw, frag[b]);
  }
  float *fold = reinterpret_cast<float *>(scratch + proj::kFold);
  // Item i's fold and its partials as records (read by the FIN stage).
  auto finish_item = [&](int i, const float (&run)[kBatch][4]) {
    const int tile = proj_tile(cta, i);
    // Two fold buffers: item i+1 may start writing before every reader of item i is done.
    const float v = proj::fold_tile(fold + (i & 1) * (kConsumerWarps * kTileRows * kTokens), run, tid, warp, lane);
    if (tid < kTileRows * kTokens) {
      // The folded partial of token tid % kTokens, tile row tid / kTokens into the FIN stage's plain FP32 image.
      const int token = tid % kTokens, dim = (tile % kTilesPerHead) * kTileRows + tid / kTokens;
      *reinterpret_cast<float *>(proj::part_img(p, tile / kTilesPerHead, seg, token) + size_t(dim) * 4) = v;
    }
    if (i == 0) trace<kDiag>(p, kTrItem0, tid);
  };
  auto scales_of = [&](int i, uint32_t (&w)[2][2]) {
#pragma unroll
    for (int k = 0; k < 4; ++k)
      if (k == i) {
        w[0][0] = sfw[k][0][0];
        w[0][1] = sfw[k][0][1];
        w[1][0] = sfw[k][1][0];
        w[1][1] = sfw[k][1][1];
      }
  };
  // Every item of the CTA in one interleaved pass (n_proj independent HMMA chains per warp hide their latency; the
  // FIN stage reads the partials only once the whole PROJ stage completed, so the indexer tiles gain nothing from
  // going first), then the items' folds in order. Per tile the arithmetic is tile_gemv_h's.
  auto pass = [&](auto tiles) {
    constexpr int T = decltype(tiles)::value;
    uint32_t slots[T];
#pragma unroll
    for (int t = 0; t < T; ++t) slots[t] = ring_acquire<kDiag>(p, dl, ring, uint32_t(t));
    trace<kDiag>(p, kTrTilesLanded, tid);  // diag: every weight tile of this CTA landed (printed as item1)
    uint32_t w[T][2][2];
#pragma unroll
    for (int t = 0; t < T; ++t) scales_of(t, w[t]);
    float run[T][kBatch][4];
    proj::tiles_gemv_h<T, kBatch>(slots, w, frag, warp, lane, run);
#pragma unroll
    for (int t = 0; t < T; ++t) ring_release(ring, uint32_t(t), lane);
#pragma unroll
    for (int t = 0; t < T; ++t) finish_item(t, run[t]);
  };
  switch (n_proj) {
    case 4: pass(std::integral_constant<int, 4>{}); break;
    case 3: pass(std::integral_constant<int, 3>{}); break;
    case 2: pass(std::integral_constant<int, 2>{}); break;
    default: pass(std::integral_constant<int, 1>{}); break;
  }
  trace<kDiag>(p, kTrProjEnd, tid);
}

// ---- FIN: Q heads (h, h + 8) of request b on CTA 128 + 8 b + h; QI / KI / K / V (every request) on the next
// four CTAs ----
// Sixteen finishing warps and one input-staging warp: every finishing warp finishes one head of one token (a Q
// finisher's warp w head heads[w / 8] of its request's token w % 8; a QI / KI / K / V finisher's warp w its head for
// token w % 8 of request w / 8), so no warp runs two finish chains. A FIN CTA still fits beside the PROJ CTAs.
constexpr int kFinWarps = 2 * kConsumerWarps;
constexpr int kFinThreads = kFinWarps * 32 + 32;
__device__ __forceinline__ void fin_release_arrive() {
  asm volatile("bar.arrive %0, %1;" ::"n"(kBarReleaseFirst), "n"(kFinThreads) : "memory");
}
__device__ __forceinline__ void fin_release_sync() {
  asm volatile("bar.sync %0, %1;" ::"n"(kBarReleaseFirst), "n"(kFinThreads) : "memory");
}
// The head finishers, out of line (the same body as the mega kernel's head_finish, minus the readiness counters
// and release fences the kernel boundary replaces).
template <bool kDiag>
__device__ __noinline__ void head_finish(const Params &pg, const Deadline<kDiag> dl, uint8_t *fin_stage_mem, int cta,
                                         uint32_t epoch32, int tid) {
  // The used parameters as register values (loaded once): through the generic reference every access would be a
  // global-latency load, reloaded after each store.
  const Params p = pg;
  int heads[2] = {0, 0}, nh = 1, k0 = 0;  // a Q finisher serves request k0 only
  if (cta < kFinishCtaBase + kQFinishers) {
    heads[0] = (cta - kFinishCtaBase) % 8;
    heads[1] = heads[0] + 8;
    nh = 2;
    k0 = (cta - kFinishCtaBase) / 8;
  } else {
    heads[0] = cta == kQiFinisher ? kHeadQi : cta == kKiFinisher ? kHeadKi : cta == kKFinisher ? kHeadK : kHeadV;
  }
  const int warp = int(thread_index()) >> 5, lane = int(thread_index()) & 31;
  const int hw = warp / kConsumerWarps, tw = warp % kConsumerWarps;
  const int mine[2] = {nh == 2 ? (hw == 0 ? heads[0] : heads[1]) : heads[0], 0};
  const int kw = nh == 2 ? k0 : hw;  // this warp's request
  proj::FinInputs fin[kBatch];       // token tw + 8 kw
  fin_release_sync();  // the inputs staged by the staging warp at entry
#pragma unroll
  for (int k = 0; k < kBatch; ++k)
    if (k == kw) proj::fin_load_staged(fin_stage_mem, mine, 1, tw + kRows * k, lane, fin[k]);
  // This warp's head straight from its partial records (griddepcontrol.wait inside).
  proj::qkfin_records<kDiag>(p, dl, mine, 1, fin, kw, 1, epoch32, tw * 32 + lane);
  trace<kDiag>(p, kTrItem0 + 3, tid);  // diag: this finisher's records / cache rows written (printed as item3)
}

constexpr int kFinEarlyTriggerPages = 256;  // total SCORE pages of a call from which FIN triggers SCORE at entry
template <bool kDiag>
__global__ __launch_bounds__(kFinThreads, 1) void fin_kernel(const __grid_constant__ Params p) {
  extern __shared__ __align__(16) uint8_t fin_stage_mem[];  // proj::kFin* staging
  __shared__ uint64_t s_epoch;
  const int cta = stage_cta(kStFin, blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  {
    // Calls with many SCORE pages: the SCORE stage may launch at once, so its CTAs take the PROJ CTAs' SMs as they
    // free up and start streaming the old KI pages while PROJ and FIN still run (its own wait orders every read of
    // FIN's data). Short calls keep the trigger after the wait (an early SCORE launch slowed FIN there).
    int kv_in[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) kv_in[b] = __ldg(p.kv_len + b);
    if (total_score_pages(kv_in) >= kFinEarlyTriggerPages) griddep_launch();
  }
  if (tid == 0) s_epoch = call_epoch(p);
  __syncthreads();
  if (!(mask & kPhProj)) {
    griddep_sync();
    return;
  }
  if (warp == kFinWarps) {
    // The projection-independent inputs (slot_mapping, the RoPE row at every token's position, the gamma of this
    // CTA's head norm: call inputs) into shared memory, released to the finishing warps through named barrier 4.
    const int head = cta < kFinishCtaBase + kQFinishers ? 0
                     : cta == kQiFinisher                ? kHeadQi
                     : cta == kKiFinisher                ? kHeadKi
                     : cta == kKFinisher                 ? kHeadK
                                                         : kHeadV;
    proj::fin_stage(p, fin_stage_mem, head, lane);
    fin_release_arrive();
    return;
  }
  if (tid == 0) warm_region(p.arena, arena::kPartRec, arena::kPartRecBytes);  // translation of the partials' pages
  Deadline<kDiag> dl;
  dl.start(p);
  head_finish<kDiag>(p, dl, fin_stage_mem, cta, uint32_t(s_epoch), tid);
}

// ---- SCORE: the attention CTAs own the history pages; with many pages the late CTAs 128..147 too ----
// Producer thread 256 streams the range's KI pages through the ring: pages without this call's rows (the old
// cache) before griddepcontrol.wait, the first page holding a new row (written by the FIN stage) and every later
// one after it.
template <bool kDiag>
__device__ __forceinline__ void produce_ki(const Params &p, const Deadline<kDiag> &dl, const Ring &ring,
                                           SharedControl &ctl, const ScoreWork &sw) {
  const uint64_t policy = l2_evict_first();
  uint32_t item = 0;
  bool waited = false;
  for (int s = 0; s < score_segs(sw); ++s) {
    const ScoreSeg g = sw.seg[s];
    const int gate = new_row_page(ctl.kv[g.request]);  // first page with this call's rows
    for (int first = g.begin; first < g.end; first += kKiPagesPerItem) {
      const int pages = min(kKiPagesPerItem, g.end - first), local = g.local + (first - g.begin);
      const uint32_t slot = ring_reserve<kDiag>(p, dl, ring, item);
      if (!waited && first + pages - 1 >= gate) {
        griddep_wait();  // the FIN stage wrote this call's KI rows
        fence_proxy_async_global();
        waited = true;
      }
      ring_expect(ring, item, pages * kKiPageStride);
      for (int j = 0; j < pages; ++j) {
        const int physical = ctl.ki_pages[local + j];
        const uint32_t dst = slot + j * kKiPageStride;
        tma_load_3d(dst, &p.tm_ki, 0, 0, physical, ring.full_bar(item), policy);
        bulk_g2s(dst + kPageDataBytes, p.ki_scale + int64_t(physical) * p.ki_scale_stride, kPageScaleBytes,
                 ring.full_bar(item), policy);
      }
      ++item;
    }
  }
}

// SCORE on the tensor-core path: item it is dequantized into tensor memory buffer it % 3 by every consumer warp,
// which then arrives on a_full[it % 3]; warp 9 issues its MMAs (score_issuer) and commits them to d_full[it % 3];
// the warps read item it back after dequantizing item it + 2. Every segment's QI is read by warp 9 after
// griddepcontrol.wait and staged as the segment's B tile before it issues any MMA: the consumers dequantize the
// first items while the FIN stage may still run and never read QI themselves.
template <bool kDiag>
__device__ __forceinline__ void score_tc(const Params &p, const Deadline<kDiag> &dl, const Ring &ring, SharedControl &ctl,
                                      uint8_t *scratch, uint64_t epoch, int tid, int warp, int lane) {
  const ScoreWork &sw = ctl.score;
  score::qi_tiles_free_arrive();  // the consumers' scratch reads are done: warp 9 may stage the QI tiles
  score::score_start_sync();      // with warp 9, which initialized the item barriers and allocated the tensor memory
  score::tc::fence_after();
  const uint32_t tmem = ctl.tmem_base;
  // This warp's tensor memory lane quarter (tokens 32 (warp % 4) .. + 31 of every page).
  const uint32_t tmem_lanes = tmem + (uint32_t(32 * (warp & 3)) << 16);
  int it = 0;
  score::ScoreItem prev1{0, 0, 0, 0, 0}, prev2{0, 0, 0, 0, 0};  // items it - 1, it - 2
  const int segs = score_segs(sw);
#pragma unroll 1
  for (int sg = 0; sg < segs; ++sg) {
    const ScoreSeg g = sw.seg[sg];  // registers: the loop below writes shared memory
    const int items = (g.end - g.begin + kKiPagesPerItem - 1) / kKiPagesPerItem;
    const int kv_g = ctl.kv[g.request];
#pragma unroll 1
    for (int k = 0; k < items; ++k, ++it) {
      const int first = g.begin + k * kKiPagesPerItem, pages = min(kKiPagesPerItem, g.end - first);
      const int buf = it % score::kScoreBufs;
      const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, uint32_t(it));
      score::ItemRegs regs;
      score::dequant_load(slot, regs, warp, lane);
      ring_release(ring, uint32_t(it), lane);  // the item is in registers: the producer may refill the slot
      score::dequant_store(regs, pages, tmem_lanes + score::a_col(buf), warp);
      // Item it - 2 is read back while this item's tensor-memory stores drain; this item goes to the MMA issuer after
      // (its MMAs are read back two items later).
      if (it >= 2)
        score::readout_item<kDiag>(p, dl, scratch, tmem_lanes, prev2, smem_u32(&ctl.d_full[prev2.buf]),
                                   uint32_t(((it - 2) / score::kScoreBufs) & 1), warp, lane);
      score::tc::wait_st();
      score::tc::fence_before();
      __syncwarp();
      if (lane == 0) mbar_arrive(smem_u32(&ctl.a_full[buf]));
      prev2 = prev1;
      prev1 = score::ScoreItem{first, g.local + k * kKiPagesPerItem, pages, kv_g, buf};
    }
  }
  if (it >= 2)
    score::readout_item<kDiag>(p, dl, scratch, tmem_lanes, prev2, smem_u32(&ctl.d_full[prev2.buf]),
                               uint32_t(((it - 2) / score::kScoreBufs) & 1), warp, lane);
  score::readout_item<kDiag>(p, dl, scratch, tmem_lanes, prev1, smem_u32(&ctl.d_full[prev1.buf]),
                             uint32_t(((it - 1) / score::kScoreBufs) & 1), warp, lane);
  // Every item is read back: warp 9 frees the tensor memory.
  score::tc::fence_before();
  score::score_end_arrive();
  consumer_sync();
  griddep_sync();  // (the MMA issuer's wait for QI completed before any item was read back)
  for (int sg = 0; sg < segs; ++sg) {
    const ScoreSeg g = sw.seg[sg];
    score::tc_score_fold(p, scratch, seg_request(g), g.begin, g.local, g.end - g.begin, uint32_t(epoch), tid);
  }
  trace<kDiag>(p, kTrScoreEnd, tid);
}

// Producer warp 9 on the tensor-core path (every lane calls): the item barriers and the tensor memory, then lane 0
// issues the MMAs of every item once all consumer warps dequantized it (a_full[it % 3]) and commits them to
// d_full[it % 3]; the tensor memory is freed after the consumers read back the last item.
template <bool kDiag>
__device__ __forceinline__ void score_issuer(const Params &p, const Deadline<kDiag> &dl, SharedControl &ctl,
                                             uint8_t *scratch, int lane) {
  const ScoreWork &sw = ctl.score;
  if (lane == 0) {
    for (int b = 0; b < score::kScoreBufs; ++b) {
      mbar_init(smem_u32(&ctl.a_full[b]), kConsumerWarps);
      mbar_init(smem_u32(&ctl.d_full[b]), 1);
    }
    mbar_fence_init();
  }
  __syncwarp();
  // This warp allocates (and frees) SCORE's tensor memory, the only allocation of the CTA.
  score::tc::alloc(smem_u32(&ctl.tmem_base), score::kTmemCols);
  score::tc::relinquish();
  score::tc::fence_before();
  __syncwarp();
  // The barriers and the tensor memory are ready: the consumers may start SCORE whenever they reach it.
  score::score_start_arrive();
  const int segs = __shfl_sync(0xffffffffu, score_segs(sw), 0);
  // Every segment's QI (the FIN stage's E4M3 copy), then staged as the segment's B tile once the consumers are past
  // their scratch reads, before any MMA is issued.
  if (lane == 0) warm_region(p.arena, arena::kQ8, size_t(kTokens) * (kHeads + 1) * kHeadDim);  // translation of QI's page
  griddep_sync();
  uint2 qf[kBatch][4];
#pragma unroll
  for (int s = 0; s < kBatch; ++s) {
    if (s < segs) {
      const int request = __shfl_sync(0xffffffffu, seg_request(sw.seg[s]), 0);
      score::load_query_frag(p.arena + arena::kQi8 + size_t(request) * kRows * kHeadDim, 0, lane, qf[s]);
    }
  }
  score::qi_tiles_free_sync();
#pragma unroll
  for (int s = 0; s < kBatch; ++s)
    if (s < segs) score::stage_query_tile(smem_u32(scratch + score::kQiTile + s * score::kQiTileBytes), qf[s], lane);
  __syncwarp();
  if (lane == 0) trace<kDiag>(p, kTrScoreQi, 0);
  score::tc::fence_after();
  // The whole warp runs the issue loop on warp-uniform values (broadcast from lane 0); one elected lane issues
  // each item's MMAs and commit (score::issue_item).
  const uint32_t tmem = __shfl_sync(0xffffffffu, ctl.tmem_base, 0);
  int it = 0;
  for (int s = 0; s < segs; ++s) {
    const int span = __shfl_sync(0xffffffffu, sw.seg[s].end - sw.seg[s].begin, 0);
    const uint32_t tile = smem_u32(scratch + score::kQiTile + s * score::kQiTileBytes);
    const int items = (span + kKiPagesPerItem - 1) / kKiPagesPerItem;
    for (int k = 0; k < items; ++k, ++it) {
      const int buf = it % score::kScoreBufs;
      mbar_wait<kDiag>(p, dl, 0x980u, smem_u32(&ctl.a_full[buf]), uint32_t((it / score::kScoreBufs) & 1));
      __syncwarp();
      score::issue_item(tmem, buf, min(kKiPagesPerItem, span - k * kKiPagesPerItem), tile,
                        smem_u32(&ctl.d_full[buf]));
    }
  }
  __syncwarp();
  score::score_end_sync();
  score::tc::fence_after();
  score::tc::dealloc(tmem, score::kTmemCols);
}

// L2 warm-up of the K / V pages the TAC stage reads for short requests (cache pages not written in this call): a
// request of at most kKvWarmPages + 1 pages reads only its first pages (all of them for rows of at most 16 visible
// pages, TopK-selected history pages otherwise), so SCORE block b's spare thread prefetches page b / kBatch of
// request b % kBatch while the FIN stage runs. Pages that may hold this call's new rows (written by the FIN stage)
// are left to the TAC stage's own loads after its wait.
constexpr int kKvWarmPages = 64;
__device__ __forceinline__ void warm_kv_pages(const Params &p, int block) {
  const int request = block % kBatch, page = block / kBatch;
  const int kv = __ldg(p.kv_len + request);
  if (score_pages(kv) > kKvWarmPages || page >= new_row_page(kv)) return;
  const int physical = __ldg(p.kv_indices + request * p.kv_table_stride + page);
  prefetch_l2(p.k_data + int64_t(physical) * p.k_data_stride, kPageDataBytes);
  prefetch_l2(p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes);
  prefetch_l2(p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes);
  prefetch_l2(p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes);
}
static_assert(stage_grid(kStScore) >= kBatch * (kKvWarmPages + 1), "one SCORE block per warmed page");

template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void score_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = ring_base(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = stage_cta(kStScore, blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  if (tid == kConsumerThreads) {
    ring_init(ctl.bars, true);
    prefetch_tensormap(&p.tm_ki);
  }
  if (tid == kConsumerThreads + 32) {
    // L2 warm-up of later stages' call inputs while the FIN stage runs (no data of this call): block c < 128 the
    // three Wo tiles of OPROJ CTA c, the first 48 blocks one 128-row block of Wo scales each, the last kBatch
    // blocks the TAC stage's page table of one request each (every row of the request reads a prefix of it).
    const int b = int(blockIdx.x);
    if (mask & kPhOproj) {
      if (b < kAttnCtas)
        for (int t = 0; t < kWoTilesPerCta; ++t) prefetch_tile_l2(&p.tm_wo, 0, (b * kWoTilesPerCta + t) * kTileRows, 0);
      constexpr int kScaleBlock = (kAttnK / 128) * 512;
      if (b < kHidden / 128) prefetch_l2_interior(p.wo_sf + size_t(b) * kScaleBlock, kScaleBlock);
    }
    const int req = b - (stage_grid(kStScore) - kBatch);
    if ((mask & kPhAttn) && req >= 0) {
      const int kv_r = __ldg(p.kv_len + req);
      prefetch_l2_interior(p.kv_indices + req * p.kv_table_stride, size_t(visible_pages(kv_r, kRows - 1)) * 4u);
    }
  }
  if (tid == kConsumerThreads + 64 && (mask & kPhAttn)) warm_kv_pages(p, int(blockIdx.x));
  if (tid == 0) {
    ctl.epoch = call_epoch(p);
    int kv_in[kBatch];
#pragma unroll
    for (int b = 0; b < kBatch; ++b) kv_in[b] = ctl.kv[b] = __ldg(p.kv_len + b);
    ctl.score = score_work(kv_in, cta);
  }
  __syncthreads();
  const ScoreWork &sw = ctl.score;
  // Every CTA with SCORE items scores on the tensor core (kTcMinItems = 1).
  static_assert(score::kTcMinItems == 1, "every SCORE range takes the tensor-core path");
  const int n_score = (mask & kPhScore) ? sw.items : 0;
  if (n_score == 0) {  // no pages in this call (or a diagnostic mask): nothing to set up
    griddep_sync();
    return;
  }
  const uint64_t epoch = ctl.epoch;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    if (warp == kConsumerWarps) {
      // The physical KI pages of this CTA's SCORE range, loaded at once by the whole warp so
      // the issuing thread never waits on a page-table load between two page copies.
      for (int s = 0; s < score_segs(sw); ++s) {
        const ScoreSeg &g = sw.seg[s];
        const int *table = p.indexer_table + seg_request(g) * p.indexer_table_stride + g.begin;
        for (int j = lane; j < g.end - g.begin; j += 32) ctl.ki_pages[g.local + j] = __ldg(table + j);
      }
      __syncwarp();
      if (lane == 0) produce_ki<kDiag>(p, dl, ring, ctl, sw);
    } else if (warp == kConsumerWarps + 1) {
      score_issuer<kDiag>(p, dl, ctl, scratch, lane);
    }
    return;
  }
  setmaxnreg_consumer();
  score_tc<kDiag>(p, dl, ring, ctl, scratch, epoch, tid, warp, lane);
}

// ---- TAC: one row's TOPK, ATTN and split merge in one 4-CTA thread-block cluster -----------------------------
// CTA c = (request b = c / 32, row r = c / 4 % 8, k = c % 4 = its rank in the cluster of row 8 b + r) computes the
// splits 4 k .. 4 k + 3 of that row: two rounds, round j on both warp halves at once (half h: split 4 k + 2 j + h,
// ring item 2 j + h, tensor-core S^T). Every CTA selects the row's TopK itself from the SCORE stage's page scores
// (CTA-local: it keeps only the entries of its own four slots); each split's unnormalized partials and (m, l) go to
// this CTA's split image of that split; after a cluster barrier CTA k merges heads 4 k .. 4 k + 3 of the row from
// the 16 split images (DSMEM) and writes the MXFP8 output and the O image records (read by the OPROJ stage); a
// second cluster barrier keeps every image alive until all merges have read it. 64 CTAs in clusters of 4 (always
// co-resident). Shared memory: ring slots 0..3 the K/V pages (18 KB each; slot 0's tail holds the staged Q), the
// row's page table from 16 bytes before slot 4 (its first bytes in slot 3's unused tail), the four split images in
// the scratch after the two halves' staging.
constexpr int kTacSplits = attn::kSplitsPerCta;            // splits per TAC CTA
constexpr int kTacCtasPerRow = kTopK / kTacSplits;         // 4
constexpr uint32_t kTacTableSlot = 4, kTacQOffset = kKvBytes;
constexpr uint32_t kTacQRow = kHeadDim + 16;  // staged Q row stride (rows start in different bank groups)
constexpr uint32_t kTacImage = 2 * attn::kHalfBytes;  // scratch offset of the split images
static_assert(kTacSplits == 4 && kTacTableSlot == uint32_t(kRingSlots) - 1 &&
                  kTacQOffset % 16 == 0 && kTacQOffset + kHeads * kTacQRow <= kSlotBytes &&
                  kKvBytes + 16 <= kSlotBytes && kTacImage % 128 == 0 &&
                  kTacImage + kTacSplits * attn::kImgStride <= kScratchBytes &&
                  kTacImage >= score::kTopkScratch + sizeof(topk::Scratch),
              "TAC shared-memory layout");

// The K/V page `physical` into ring item `item` (one thread: the producer for a page known without TopK, the
// selecting consumer thread for a chosen one).
__device__ __forceinline__ void issue_kv(const Params &p, const Ring &ring, uint32_t item, int physical) {
  const uint64_t policy = l2_evict_first();
  const uint32_t slot = ring.slot(item);
  ring_expect(ring, item, kKvBytes);
  tma_load_3d(slot + kKvKData, &p.tm_k, 0, 0, physical, ring.full_bar(item), policy);
  bulk_g2s(slot + kKvKScale, p.k_scale + int64_t(physical) * p.k_scale_stride, kPageScaleBytes, ring.full_bar(item),
           policy);
  bulk_g2s(slot + kKvVData, p.v_data + int64_t(physical) * p.v_data_stride, kPageDataBytes, ring.full_bar(item), policy);
  bulk_g2s(slot + kKvVScale, p.v_scale + int64_t(physical) * p.v_scale_stride, kPageScaleBytes, ring.full_bar(item),
           policy);
}

// E4M3 Q rows staged in shared memory (row stride kTacQRow) as m16n8k32 B fragments (row = n0 + lane / 4).
__device__ __forceinline__ void staged_query_frag(uint32_t qs, int n0, int lane, uint2 (&f)[4]) {
#pragma unroll
  for (int kc = 0; kc < 4; ++kc)
    f[kc] = lds_64(qs + uint32_t(n0 + (lane >> 2)) * kTacQRow + uint32_t(32 * kc + 8 * (lane & 3)));
}

// Long rows (at least kTacSplitSelectMin ranked pages): the row's selection split over the cluster. CTA k takes the
// exact top-15 of its part of the ranked pages (four even-aligned parts), publishes their exact keys (ordered score
// << 32 | ~page, the select functions' keys) in shared memory, and after a cluster barrier every CTA ranks the
// 4 x 15 candidates read through DSMEM. Exact: a key above any global top-15 key is itself a global top-15 key, so
// all of those are candidates and each candidate's rank among them is its global rank (keys are unique; the lower
// page wins ties). Then each thread t < 16 takes one entry of the ascending selection as topk::select does.
constexpr bool kTacSplitSelect = true;
constexpr int kTacSplitSelectMin = 2049;  // the long rows (four parts of more than 512 pages)
constexpr uint32_t kTacCandOffset = 8192;  // scratch: the 4 x 15 candidate keys (after the TopK scratch)
static_assert(kTacCandOffset >= sizeof(topk::Scratch) && kTacCandOffset + 4 * 15 * 8 <= kScratchBytes, "candidates fit");
__device__ __forceinline__ void tac_select_split(const Params &p, topk::Scratch &ts, int row, int n, int k, uint32_t tag,
                                                 uint64_t *keys, uint8_t *scratch, int tid, int &page, int &pos) {
  constexpr int kParts = kTopK / attn::kSplitsPerCta;  // the row's CTAs
  // Equal even-aligned parts (the last one shorter): every CTA's part falls in the same select_ranked size class
  // (proportional bounds gave the last part one page more, i.e. the next class, on 2^m - 1 ranked pages).
  const int part = 2 * ((n + 2 * kParts - 1) / (2 * kParts));
  const int lo = min(n, k * part), hi = min(n, lo + part);
  static_assert(kTacSplitSelectMin >= 16 * kParts + 2 * kParts * kParts, "every part keeps at least 16 pages");
  topk::select_ranked(score::score_rec(p, row, lo), tag, hi - lo, ts);  // ts.selected / ts.key: pages relative to lo
  if (tid < 15) {
    const int pg = lo + ts.selected[tid];
    uint64_t key = ts.key[tid];
    if (key != 0ull) {
      key = (key & 0xffffffff00000000ull) | uint64_t(~uint32_t(pg));  // the exact key, rebased to the row's page
    } else {  // the bucket path keeps no exact keys: the page's record
      const uint2 r = ld_rec64(score::score_rec(p, row, pg));
      key = (uint64_t(topk::rt::ordered_score(__uint_as_float(r.x))) << 32) | uint64_t(~uint32_t(pg));
    }
    keys[tid] = key;
  }
  cluster_sync_all();  // every CTA's 15 candidate keys of the row (warp 9 arrived on this phase too)
  uint64_t *cand = reinterpret_cast<uint64_t *>(scratch + kTacCandOffset);
  if (tid < kParts * 15) {
    const uint2 v = ld_cluster_64(cluster_map(smem_u32(keys + tid % 15), uint32_t(tid / 15)));
    cand[tid] = uint64_t(v.x) | (uint64_t(v.y) << 32);
  }
  consumer_sync();
  // 4 consecutive lanes rank one candidate, each over 1 / 4 of the keys.
  static_assert(kParts * 15 * 4 <= kConsumerThreads, "4 lanes per candidate");
  {
    const int t = tid / 4, q = tid % 4;
    const uint64_t key = t < kParts * 15 ? cand[t] : 0ull;
    int rank = 0;
#pragma unroll 5
    for (int j = q; j < kParts * 15; j += 4) rank += cand[j] > key ? 1 : 0;
    rank += __shfl_xor_sync(0xffffffffu, rank, 1);
    rank += __shfl_xor_sync(0xffffffffu, rank, 2);
    if (t < kParts * 15 && q == 0 && rank < 15) ts.selected[rank] = int(~uint32_t(key));
  }
  consumer_sync();
  if (tid < 16) {
    // Ascending order of the 15 selected pages and the local page n (distinct), as topk::select.
    page = tid < 15 ? ts.selected[tid] : n;
    pos = 0;
#pragma unroll
    for (int q = 0; q < 15; ++q) pos += ts.selected[q] < page ? 1 : 0;
    pos += n < page ? 1 : 0;
  }
}

template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void tac_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  __shared__ attn::KvInfo tac_info[kTacSplits];
  __shared__ uint64_t tac_keys[16];  // long rows: this CTA's 15 candidate keys (read by the cluster)
  uint8_t *ring_mem = ring_base(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = int(blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  const int b = cta / (kRows * kTacCtasPerRow), r = (cta / kTacCtasPerRow) % kRows, k = cta % kTacCtasPerRow;
  const int row = b * kRows + r;
  if (tid == kConsumerThreads) {
    mbar_init(smem_u32(&ctl.attn_bar[0]), 1);
    mbar_init(smem_u32(&ctl.attn_bar[1]), 1);
    mbar_init(smem_u32(&ctl.xq_bar), 1);  // the row's page table
    ring_init(ctl.bars, true);             // fences every barrier initialized above
    prefetch_tensormap(&p.tm_k);
  }
  if (tid == 0) {
    ctl.epoch = call_epoch(p);
    ctl.kv[0] = __ldg(p.kv_len + b);
  }
  __syncthreads();
  if (!(mask & kPhAttn)) {  // diagnostic masks: every CTA of the cluster skips the same way
    griddep_sync();
    return;
  }
  const uint64_t epoch = ctl.epoch;
  const int kv = ctl.kv[0];
  const int *table = p.kv_indices + b * p.kv_table_stride;
  int fixed_logical[kTacSplits];
  bool fixed[kTacSplits];
#pragma unroll
  for (int j = 0; j < kTacSplits; ++j) {
    fixed_logical[j] = -1;
    fixed[j] = attn::static_page(kv, r, kTacSplits * k + j, fixed_logical[j]);
  }
  bool all_fixed = true;
#pragma unroll
  for (int j = 0; j < kTacSplits; ++j) all_fixed = all_fixed && fixed[j];
  const bool selecting = !all_fixed && (mask & kPhTopk);
  const int visible = visible_pages(kv, r);
  // Long rows select through the cluster (one more cluster-barrier phase, uniform over the cluster: one row, one kv):
  // four equal parts of 512 .. 2048 pages, then the candidate exchange (kTacSplitSelect, kTacSplitSelectMin).
  const bool split_select = kTacSplitSelect && selecting && visible - 1 >= kTacSplitSelectMin;
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    if (warp == kConsumerWarps) {
      if (lane == 0) {
        // Pages known without TopK (rows of at most 16 pages, the local page): issued before the wait unless they
        // hold this call's K / V rows (FIN stage). Split 4 k + j goes to ring item 2 (j / 2) + j % 2 = j.
        bool waited = false;
#pragma unroll
        for (int j = 0; j < kTacSplits; ++j) {
          if (!fixed[j]) continue;
          const int logical = fixed_logical[j];
          const int physical = logical >= 0 ? __ldg(table + logical) : -1;
          if (!waited && logical >= new_row_page(kv)) {
            griddep_wait();
            fence_proxy_async_global();
            waited = true;
          }
          tac_info[j].logical = logical;
          tac_info[j].valid = logical >= 0 ? score::valid_tokens(kv, r, logical) : 0;
          if (logical < 0)
            ring_fill_empty(ring, uint32_t(j));
          else
            issue_kv(p, ring, uint32_t(j), physical);
        }
        trace<kDiag>(p, kTrProducerKv, 0);
      }
    } else if (warp == kConsumerWarps + 1) {
      // This warp allocates the two halves' tensor memory (published to the consumers through named barrier 13)
      // and frees it once they arrive on named barrier 12 (after both rounds).
      score::tc::alloc(smem_u32(&ctl.attn_tmem), attn::kAttnTmemCols);
      score::tc::relinquish();
      score::tc::fence_before();
      asm volatile("bar.arrive 13, %0;" ::"n"(kConsumerThreads + 32) : "memory");
      // This warp stays until the splits are done: it arrives on the split selection's cluster-barrier phase (the
      // only one that completes while it lives; the later phases complete once it has exited).
      if (split_select) cluster_arrive_relaxed();
      asm volatile("bar.sync 12, %0;" ::"n"(kConsumerThreads + 32) : "memory");
      score::tc::fence_after();
      score::tc::dealloc(ctl.attn_tmem, attn::kAttnTmemCols);
    }
    return;
  }
  setmaxnreg_consumer();
  const uint32_t img = smem_u32(scratch + kTacImage), qs = ring.slot(0u) + kTacQOffset;
  // The row's page table (a call input) from 16 bytes before ring slot 4 before the wait (one bulk copy; only the
  // selecting threads wait for it, before their physical-page lookups).
  const int *kv_table = selecting ? score::stage_table_bulk(ring_mem + kTacTableSlot * kSlotBytes - 16, table, visible,
                                                            smem_u32(&ctl.xq_bar), tid)
                                  : nullptr;
  consumer_sync();  // the staged table's end entries are CTA-visible
  asm volatile("bar.sync 13, %0;" ::"n"(kConsumerThreads + 32) : "memory");  // warp 9's allocation is published
  score::tc::fence_after();
  const uint32_t tmem = ctl.attn_tmem;
  if (tid == 0) {
    warm_region(p.arena, arena::kScoreRec, arena::kScoreRecBytes);  // translation of the score records' pages
    warm_region(p.arena, arena::kQ8, size_t(kTokens) * (kHeads + 1) * kHeadDim);
  }
  griddep_wait();  // the SCORE stage's page scores (and through it the FIN stage's Q / K / V rows)
  trace<kDiag>(p, kTrWaitTac, tid);  // diag: TAC past griddepcontrol.wait (printed as combine_go)
  // Q of this row (the finishers' E4M3 copy) into shared memory while the selection runs.
  if (tid < kHeads * 8)
    cp_async_16(qs + uint32_t(tid >> 3) * kTacQRow + uint32_t(tid & 7) * 16u,
                p.arena + arena::kQ8 + (size_t(row) * kHeads + (tid >> 3)) * kHeadDim + (tid & 7) * 16);
  cp_async_commit();
  if (selecting) {
    int page = -1, pos = -1;
    auto &rt = *reinterpret_cast<topk::Scratch *>(scratch + score::kTopkScratch);
    if (split_select)
      tac_select_split(p, rt, row, visible - 1, k, uint32_t(epoch), tac_keys, scratch, tid, page, pos);
    else
      topk::select(score::score_rec(p, row, 0), uint32_t(epoch), visible, rt, page, pos);
    const int j = pos - kTacSplits * k;
    bool mine = false;
#pragma unroll
    for (int jj = 0; jj < kTacSplits; ++jj) mine = mine || (j == jj && !fixed[jj]);
    if (tid < kTopK && mine) {
      // One of this CTA's slots: its kv_block_indexes entry, then its K/V page (issued by this thread at once).
      while (!mbar_try(smem_u32(&ctl.xq_bar), 0u)) {
      }
      tac_info[j].logical = page;
      tac_info[j].valid = page >= 0 ? score::valid_tokens(kv, r, page) : 0;
      p.kv_block_indexes[row * kTopK + pos] = page;
      if (page >= new_row_page(kv)) fence_proxy_async_global();  // it may hold this call's K / V rows (FIN stage)
      if (page < 0)
        ring_fill_empty(ring, uint32_t(j));
      else
        issue_kv(p, ring, uint32_t(j), kv_table[page]);
    }
  }
#pragma unroll
  for (int j = 0; j < kTacSplits; ++j) {
    if (fixed[j]) {
      if (tid == 0 && (mask & kPhTopk)) p.kv_block_indexes[row * kTopK + kTacSplits * k + j] = fixed_logical[j];
    } else if (!(mask & kPhTopk) && tid == 0) {  // diagnostic mask without TOPK: an empty split
      tac_info[j].logical = -1;
      tac_info[j].valid = 0;
      ring_fill_empty(ring, uint32_t(j));
    }
  }
  trace<kDiag>(p, kTrTopkEnd, tid);
  cp_async_wait_all();
  consumer_sync();  // Q staged; the selection's scratch is free for the splits
  const int h = warp >> 2, hw = warp & 3, ht = tid & (4 * 32 - 1);
  uint8_t *hs = scratch + h * attn::kHalfBytes;
  // Q of this row as each half's B tile (warp 0 of the half; it stays for both rounds).
  if (hw == 0) {
    uint2 q0[4], q1[4];
    staged_query_frag(qs, 0, lane, q0);
    staged_query_frag(qs, 8, lane, q1);
    attn::stage_q_tile(smem_u32(hs + attn::kHalfQ), q0, q1, lane);
  }
  trace<kDiag>(p, kTrAttnQ, tid);
#pragma unroll 1
  for (int round = 0; round < kTacSplits / 2; ++round) {
    if (round > 0) consumer_sync();  // the previous round's staging (P / V images, warp statistics) is free
    const int j = 2 * round + h;     // this half's split 4 k + j (ring item j)
    const uint32_t slot = ring_acquire<kDiag>(p, dl, ring, uint32_t(j));
    if (round == 0) trace<kDiag>(p, kTrAttnData, tid);
    const attn::KvInfo info = tac_info[j];
    const uint32_t img_o = img + uint32_t(j) * attn::kImgStride;
    if (info.logical >= 0)
      attn::split_compute_half_tc<kDiag>(p, dl, hs, slot, info, tmem, smem_u32(&ctl.attn_bar[h]), ht, hw, lane, h,
                                         img_o, img_o + attn::kImgStats);
    else
      attn::split_empty_half(img_o, img_o + attn::kImgStats, ht);
  }
  score::tc::fence_before();
  asm volatile("bar.arrive 12, %0;" ::"n"(kConsumerThreads + 32) : "memory");  // warp 9 frees the tensor memory
  trace<kDiag>(p, kTrAttnEnd, tid);
  // The OPROJ stage may launch once every TAC CTA reaches its merge (a late trigger: OPROJ's CTAs still stage their
  // Wo tiles before TAC completes, without competing with the selection and split phases).
  griddep_launch();
  cluster_sync_all();  // every split image of the row is complete
  attn::combine_heads_cluster(p, scratch, img, row, kTacSplits * k, uint32_t(epoch), tid);  // arrives after its reads
  trace<kDiag>(p, kTrCombineEnd, tid);
  cluster_wait();  // no CTA leaves (freeing its images) while another merge may still read them
}

// ---- OPROJ: three contiguous 16-channel Wo tiles per CTA x the MXFP8 attention output of both requests,
// published into the multi-token TP4 mailbox ----
template <bool kDiag>
__global__ __launch_bounds__(kBlock, 1) void oproj_kernel(const __grid_constant__ Params p) {
  extern __shared__ uint8_t dyn_smem[];
  __shared__ __align__(16) SharedControl ctl;
  uint8_t *ring_mem = ring_base(dyn_smem);
  uint8_t *scratch = ring_mem + kRingBytes;
  const int cta = stage_cta(kStOproj, blockIdx.x), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  const bool active = (mask & kPhOproj) != 0;
  static_assert(kWoTilesPerCta + 2 <= kRingSlots, "three Wo items and the two slots of tile 0's f16 image");
  if (tid == kConsumerThreads) {
    // The Wo tiles (weights: independent of every earlier stage) at entry, items 0 .. 2.
    mbar_init(smem_u32(&ctl.xq_bar), 1);  // the attention output image's bulk copies
    ring_init(ctl.bars, true);             // fences the barrier initializations
    prefetch_tensormap(&p.tm_wo);
    if (active) {
      const Ring ring = make_ring(ring_mem, ctl.bars);
      const uint64_t policy = l2_evict_first();
      Deadline<kDiag> d0;
      d0.start(p);
      for (int t = 0; t < kWoTilesPerCta; ++t) {
        const uint32_t slot = ring_reserve<kDiag>(p, d0, ring, uint32_t(t));
        ring_expect(ring, uint32_t(t), kSlotBytes);
        tma_load_3d(slot, &p.tm_wo, 0, (cta * kWoTilesPerCta + t) * kTileRows, 0, ring.full_bar(uint32_t(t)), policy);
      }
      trace<kDiag>(p, kTrProducerWo, 0);
    }
  }
  if (tid == 0) {
    ctl.epoch = call_epoch(p);
    // This CTA's multi-token mailbox generation (its word was last advanced by the previous call's FINAL stage).
    ctl.stage[0] = ctl.stage[1] = mt_generation(p, cta);
  }
  __syncthreads();
  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    if (tid == kConsumerThreads && active) {
      // The attention output image (plain, in the staging order) as soon as this thread's wait returns: one bulk
      // copy per token row (2 KB into its padded payload row) and one of the scales, completing on xq_bar. A CTA
      // that lands after the TAC stage completed fetches it while its consumers still unpack the Wo tiles.
      griddep_wait();  // the TAC stage's O image
      fence_proxy_async_global();  // the image: generic stores of the TAC stage, read through the async proxy
      const uint32_t o_bar = smem_u32(&ctl.xq_bar);
      mbar_arrive_expect_tx(o_bar, uint32_t(kTokens * (kAttnK + kAttnK / 32)));
      for (int t = 0; t < kTokens; ++t)
        bulk_g2s_plain(smem_u32(scratch + oproj::kPayload + t * oproj::kPayStride),
                       p.arena + arena::kOImg + size_t(t) * kAttnK, uint32_t(kAttnK), o_bar);
      bulk_g2s_plain(smem_u32(scratch + oproj::kScale), p.arena + arena::kOImgSc, uint32_t(kTokens * (kAttnK / 32)),
                     o_bar);
    }
    return;
  }
  setmaxnreg_consumer();
  if (!active) {
    griddep_sync();
    return;
  }
  Deadline<kDiag> dl;
  dl.start(p);
  const Ring ring = make_ring(ring_mem, ctl.bars);
  uint32_t sfw[kWoTilesPerCta][2][2];
#pragma unroll
  for (int t = 0; t < kWoTilesPerCta; ++t)
    proj::load_weight_scales(p.wo_sf, kAttnK, cta * kWoTilesPerCta + t, 2 * warp, lane, sfw[t]);
  // The Wo tiles (weights: no data of this call) are unpacked before the wait: tile 0 of this warp to f16 into the
  // two ring slots after the Wo items (never filled), tile 1 to f16 registers, tile 2 acquired (read in the GEMV).
  // After the wait only the O image is bulk-copied.
  if (tid == 0) warm_region(p.arena, arena::kXqImg, arena::kImgEnd - arena::kXqImg);  // the images' pages
  const uint32_t image0 = ring.slot(uint32_t(kWoTilesPerCta) + uint32_t(warp >> 2)) + uint32_t(warp & 3) * 8192u;
  proj::stage_tile_a_f16(ring_acquire<kDiag>(p, dl, ring, 0u), image0, warp, lane);
  proj::TileAH ah1;
  proj::tile_a_f16_regs(ring_acquire<kDiag>(p, dl, ring, 1u), warp, lane, ah1);
  const uint32_t slot2 = ring_acquire<kDiag>(p, dl, ring, 2u);
  griddep_sync();  // the TAC stage's O image
  trace<kDiag>(p, kTrWaitLate, tid);  // diag: OPROJ past griddepcontrol.wait (printed as combine_math)
  // The attention output image: bulk-copied by the producer thread right after its own wait (xq_bar).
  const uint32_t o_bar = smem_u32(&ctl.xq_bar);
  mbar_wait<kDiag>(p, dl, 0x940u, o_bar, 0u);
  trace<kDiag>(p, kTrOprojReady, tid);
  // The three tiles in one interleaved pass: three independent HMMA chains per warp instead of one, which hides
  // their latency. The activation B fragments of both token blocks are read from the staged O image and unpacked
  // per K32 group inside the GEMV.
  {
    static_assert(kWoTilesPerCta == 3, "tiles_gemv_hb_pre1 takes three Wo tiles");
    float run[kWoTilesPerCta][kBatch][4];
    proj::tiles_gemv_hb_pre1<kBatch>(slot2, image0, ah1, sfw, scratch + oproj::kPayload, scratch + oproj::kScale,
                                     kAttnK / 32, oproj::kPayStride, warp, lane, run);
#pragma unroll
    for (int t = 0; t < kWoTilesPerCta; ++t) oproj::stage_tile(scratch, t, run[t], warp, lane);
  }
  trace<kDiag>(p, kTrOprojFrag, tid);  // diag: GEMVs done (printed as oproj_frag)
  oproj::publish_tiles(p, scratch, cta, ctl.stage, tid);
  trace<kDiag>(p, kTrOprojEnd, tid);  // diag: mailbox stores issued (thread 0's share)
}

// ---- FINAL: one token per CTA: the four ranks' rows from the mailbox, residual, post-attention RMSNorm ----
template <bool kDiag>
__global__ __launch_bounds__(oproj::kFinalThreads, 1) void final_kernel(const __grid_constant__ Params p) {
  __shared__ __align__(16) uint8_t scratch[oproj::kWarpSq + oproj::kFinalWarps * 4];  // oproj::kWarpSq: f32 [24 warps]
  __shared__ int s_stage;
  const int cta = stage_cta(kStFinal, blockIdx.x), tid = threadIdx.x;
  const uint32_t mask = kDiag ? p.phase_mask : kPhAll;
  const int token = cta - kFinalCtaBase;
  if (tid == 0) s_stage = mt_generation(p, cta);
  oproj::final_sync();
  // The per-call state advance (loaded now, stored right after the wait, one word per thread): block 0 the call
  // epoch; multi-token mailbox: every one of the kGrid generation words advances exactly once per call (as in the
  // persistent kernel, where each CTA advances its own at entry, so the two forms may alternate on one context):
  // FINAL CTA t its own (thread 0), words 8 t .. 8 t + 7 (the OPROJ CTAs', threads 1..8) and, for t < 4, word
  // 144 + t past the FINAL CTAs (thread 9). Every reader of these words this call has completed at the wait.
  constexpr int kPerFinal = kAttnCtas / kTokens;
  static_assert(kAttnCtas % kTokens == 0 && kFinalCtaBase == kAttnCtas, "OPROJ words split over the FINAL CTAs");
  static_assert(kFinalCtaBase + 2 * kTokens >= kGrid, "one word past the FINAL CTAs per FINAL CTA at most");
  oproj::StateAdvance adv;
  {
    uint32_t *w = oproj::mt_epoch_word(p, 0);
    int c = -1;
    if (tid == 0) {
      c = cta;
      if (blockIdx.x == 0) {
        adv.epoch = call_epoch_word(p);
        adv.epoch_value = *adv.epoch + 1ull;
      }
    } else if (tid <= kPerFinal) {
      c = token * kPerFinal + tid - 1;
    } else if (tid == kPerFinal + 1 && kFinalCtaBase + kTokens + token < kGrid) {
      c = kFinalCtaBase + kTokens + token;
    }
    if (c >= 0) {
      adv.word = w + c;
      adv.value = *adv.word + 1u;
    }
  }
  Deadline<kDiag> dl;
  dl.start(p);
  if (mask & kPhFinal) {
    // warp / lane re-read from %tid.x (as the mega kernel's FINAL).
    const int fwarp = int(thread_index()) >> 5, flane = int(thread_index()) & 31;
    oproj::final_token<kDiag>(p, dl, scratch, token, s_stage, tid, fwarp, flane, adv);  // griddepcontrol.wait inside
    trace<kDiag>(p, kTrFinalEnd, tid);
  } else {
    griddep_sync();
    adv.store();
  }
}

// ---- launch geometry of the stages ----
// Block threads: the ring stages and FIN (whose producer warp 9 stages the finisher inputs) keep the mega kernel's
// warp roles (8 consumer + 4 producer warps); the others run on the consumer warps only.
__host__ __device__ constexpr int stage_block(int stage) {
  return stage == kStProj || stage == kStScore || stage == kStAttn || stage == kStOproj ? kBlock
         : stage == kStNorm                                                              ? kNormThreads
         : stage == kStFin                                                               ? kFinThreads
         : stage == kStFinal                                                             ? oproj::kFinalThreads
                                                                                         : kConsumerThreads;
}
// Dynamic shared memory: the ring stages (TAC included: K/V pages, page tables, split image, staged Q in its ring
// slots) the mega kernel's layout; FIN its input staging.
__host__ __device__ constexpr uint32_t stage_smem(int stage) {
  return stage == kStProj || stage == kStScore || stage == kStAttn || stage == kStOproj ? kDynamicSmemAlloc
         : stage == kStFin                                                              ? proj::kFinBytes
                                                                                        : 0u;
}
using StageFn = decltype(&norm_kernel<false>);
template <bool kDiag>
inline StageFn stage_fn(int stage) {
  switch (stage) {
    case kStNorm: return norm_kernel<kDiag>;
    case kStProj: return proj_kernel<kDiag>;
    case kStFin: return fin_kernel<kDiag>;
    case kStScore: return score_kernel<kDiag>;
    case kStAttn: return tac_kernel<kDiag>;  // TOPK + ATTN + COMBINE (the TAC cluster stage)
    case kStOproj: return oproj_kernel<kDiag>;
    default: return final_kernel<kDiag>;
  }
}

}  // namespace attention_b1_2::ATTENTION_NS
