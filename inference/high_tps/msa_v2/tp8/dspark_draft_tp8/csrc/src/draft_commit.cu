// The DSpark context commit: for the aux rows of positions start .. start + n - 1 (the verify rows
// 0 .. n-1, n <= 8):
//   ctx_hidden = hidden_norm(fc([x_after4 | 19 | 35 | 51 | 67]))   (fc column-parallel: kFcRows
//   outputs per rank, all-gathered) per draft layer l: k = k_norm(W_k^l . ctx_hidden) +
//   RoPE(position), v = W_v^l . ctx_hidden (MXFP8 W8A8, replicated)
// written to the layer's context cache rows (BF16, row = position): k =
// BF16(RoPE(BF16(k_norm(k)))).
// Always computes 8 rows; only rows < n are written. One CTA per SM: eight consumer warps and a
// weight-stream warp that issues every weight stage of the CTA (fc, then k / v; plan constants)
// from kernel entry on.
//   fc:   task (16-row unit u, feature f) = the unit's rows x the feature's 7168 K: TMA stages (two
//         8-row boxes x 2 KB rows) into BF16 mma.sync (the aux fragments in registers), FP32
//         partials as tagged words; the unit's feature-0 CTA sums the five feature partials in
//         feature order, rounds to BF16 and pushes the unit's outputs to every rank.
//   norm: the 8 x 224 (row, 32-column group) items are spread over the CTAs: the item's sum of
//         squares as a tagged word, the row totals from the 224 item words in one fixed tree
//         (identical everywhere), Gemma RMSNorm, MXFP8 group of the item, one release arrival per
//         CTA.
//   k/v:  units of 16 k / v rows of a layer through the backbone's MXFP8 mainloop (activation
//         staged once); v rows go straight to the cache, k rows to the arena, the last arriving k
//         unit of a layer applies k_norm + RoPE to the 8 rows.

#include "collective/op_weight_producer.cuh"

namespace dspark_draft {
namespace {

constexpr int kFcStages = kHidden / kLmStageK;             // 7 stages of 1024 values of a feature
constexpr int kKvUnitsPerLayer = 2 * kHeadDim / kTallRows; // 32: k 0-15, v 16-31
constexpr int kKvUnits = kLayers * kKvUnitsPerLayer;       // 160
constexpr int kCommitItems = kCommitRows * kMaxSfRow;      // 1792
constexpr int kItemThreads = kScaleBlock / 2;              // 16: one bf16 pair word per thread
constexpr int kFcGroupsPerRank = kFcRows / kScaleBlock;    // 28
constexpr SmemPlan kPlanCommit = gemm_plan(4);
static_assert(kFcRows % kTallRows == 0 && kFcRows % kScaleBlock == 0 && kHidden % kLmStageK == 0,
              "commit shapes");
static_assert(kTp % 4 == 0, "the fc outputs go out in four receiver quarters");
static_assert(kTallRows * kCommitRows <= kConsumerThreads && kCommitRows == kConsumerWarps,
              "one k row per warp");

__device__ __forceinline__ uint32_t *cm_count(uint8_t *arena, int line) {
  return at<uint32_t>(arena, kCmCount + size_t(line) * 128);
}
// The commit's rows: [start, start + n) (the device-resident step: from the verify step's control
// words).
__device__ __forceinline__ int64_t commit_start(Args const &a, CommitArgs const &cm) {
  return a.loop == 1   ? int64_t(a.prep.past_verify[a.prep.parity])
         : a.loop == 2 ? a.d_start
                       : *cm.start;
}
__device__ __forceinline__ int commit_rows(Args const &a, CommitArgs const &cm) {
  return a.loop == 1 ? *a.prep.accept_len : a.loop == 2 ? int(a.d_rows) : *cm.rows;
}
// Last-arriver counters: one acq_rel atomic (release: the CTA's stores, ordered by the preceding
// barrier; acquire: the other arrivals' stores, for the CTA's reads after the following barrier).
__device__ __forceinline__ uint32_t cm_arrive(uint32_t *p) {
  uint32_t old;
  asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(p) : "memory");
  return old;
}

// fc task schedule: CTA c takes feature f = c / G of the units j, j + G, ... (j = c % G, G = grid /
// kFeatures CTAs per feature), so a CTA with several tasks (280 tasks) keeps one feature's aux
// fragments in registers for all of them and streams its units back to back; CTAs >= kFeatures * G
// take no fc task. Every unit still gets one task per feature (prepare_plan: grid >= 112).
__device__ __forceinline__ int fc_feature_ctas(int grid) { return grid / kFeatures; }

// The weight-stream warp: the CTA's fc stages, then its k / v stages, in consumption order. The CTA
// barrier follows the barrier init at once, so the consumers' aux loads and the fc weight stream
// (behind the issue gate) do not wait for the generation / control-word reads; lane 0 of the
// weight-stream warp reads them after issuing the ring's first fill (its next stage waits for a
// consumed slot anyway), publishes the generation, the step's ids and the backbone generation in
// SmemMisc, increments kCommitStart (after the generation read) and arrives on misc->entry; the
// consumers wait on misc->entry before their first use of the generation and trigger the dependents
// after it. The CTA's k / v stages are issued after the consumers' arrival on named barrier 3
// (after commit_norm). 160 k / v units on fewer CTAs (148): the CTAs that run a second unit are the
// LAST kKvUnits - grid CTAs (unit v on CTA (v + grid - (kKvUnits - grid)) mod grid), which carry no
// hidden_norm item (commit_norm_per: the items fill the first CTAs only), so their k / v ring fill
// is not held behind norm items and their first unit is on chip when the activation lands; with
// unit v on CTA v mod grid, CTAs 0 .. 11 (fc feature-0 CTAs with hidden_norm and embedding-norm
// items, the ring gated until after their items) would run two units and end the commit. Same
// units, same per-unit arithmetic and stores; the stream (commit_stream), its L2 pulls of the
// second units and the consumers (commit_kv) take the same function.
__host__ __device__ constexpr int kv_first(int cta, int grid) {
  int const extra = kKvUnits - grid; // CTAs with a second unit
  return extra > 0 && extra < grid ? (cta >= grid - extra ? cta - (grid - extra) : cta + extra)
                                   : cta;
}
// hidden_norm items per CTA (<= 16, prepare_plan): one more than the even share, so the last CTAs
// (kv_first's doubled k / v CTAs on 148 SMs: 136 .. 147; items on CTAs 0 .. 127) carry none.
__host__ __device__ constexpr int commit_norm_per(int grid) {
  int const per = (kCommitRows * kMaxSfRow + grid - 1) / grid;
  return per < 16 ? per + 1 : per;
}
static_assert(kv_first(136, 148) == 0 && kv_first(147, 148) == 11 && kv_first(0, 148) == 12 &&
                  kv_first(135, 148) == 147 && commit_norm_per(148) == 14 &&
                  127 * 14 < kCommitRows * kMaxSfRow && 128 * 14 >= kCommitRows * kMaxSfRow,
              "commit k / v and hidden_norm maps");
__device__ void commit_publish_entry(Args const &a, SmemMisc *misc) {
  uint8_t *arena = a.arena[a.rank];
  uint32_t const gen = *reinterpret_cast<uint32_t volatile *>(arena + kCommitCall);
  bool const embed = a.loop == 1;
  int64_t anchor = 0;
  uint32_t bb = 0;
  if (embed) {
    // ATTN(0)'s norm stage 0 runs in this kernel (commit_embed_norm): the step's ids from the
    // control words (as kernel_entry) and the backbone's generation (this plain launch starts after
    // the previous step's HEAD published it)
    anchor = int64_t(a.prep.draft_tokens[(1 - a.prep.parity) * 8]);
    bb = *reinterpret_cast<uint32_t volatile *>(arena + kCallWord);
  }
  atomicAdd(at<uint32_t>(arena, kCommitStart), 1u);
  misc->epoch = gen + 1u;
  if (embed) {
#pragma unroll 1
    for (int t = 0; t < kRows; ++t)
      misc->input_ids[t] = t == 0 ? anchor : a.prep.mask_id;
    misc->bb_epoch = bb + 1u;
  }
  mbar_arrive(smem_u32(&misc->entry)); // release: the generation and the step inputs
                                       // for the consumers
}
__device__ void commit_stream(Args const &a, CommitArgs const &cm, WeightMaps const &maps,
                              Producer p, int cta, int grid, int lane, SmemMisc *misc) {
  bool published = false;
  auto publish = [&]() {
    if (lane == 0)
      commit_publish_entry(a, misc);
    __syncwarp();
    published = true;
  };
  uint64_t const policy = evict_first_policy();
  // the k / v rows of every layer are the qkv rows 4096 .. 4607 that ATTN(l)'s qkv GEMM streams
  // again later in the step: loaded with the default L2 priority (not evict_first), they stay
  // L2-resident under the step's evict_first weight streams
  uint64_t const keep = evict_normal_policy();
  issue_gate_wait(); // the consumers' aux fragment loads go before the fc weight burst
  bool prefetched = false;
  // k / v units after the CTA's first one reach the ring only during the k / v phase: their rows
  // into L2 (plan constants), and the k_norm weights and cos | sin rows of the committed positions
  // for the k rows step, once the fc stages are on their way
  auto prefetch_late = [&]() {
    if (lane == 0) {
      for (int v = kv_first(cta, grid) + grid; v < kKvUnits; v += grid) {
        int const l = v / kKvUnitsPerLayer, u = kQSize / kTallRows + v % kKvUnitsPerLayer;
        prefetch_l2_range(a.layer[l].qkv + size_t(u) * kTallRows * kHidden,
                          uint32_t(kTallRows * kHidden));
        prefetch_l2_range(a.layer[l].qkv_sf + size_t(u) * kTallRows * kMaxSfRow,
                          uint32_t(kTallRows * kMaxSfRow));
      }
      if (cta < kLayers) {
        bulk_prefetch_l2(cm.k_norm[cta], uint32_t(kHeadDim * 2));
        int const n = commit_rows(a, cm);
        if (cta == 0 && n > 0)
          bulk_prefetch_l2(cm.cos_sin + size_t(commit_start(a, cm)) * kRotaryDim,
                           uint32_t(n) * kRotaryDim * 4u);
      }
    }
    prefetched = true;
  };
  int const fg = fc_feature_ctas(grid);
  int const f = fg > 0 ? cta / fg : kFeatures;
  for (int u = fg > 0 ? cta % fg : 0; f < kFeatures && u < kFcUnits; u += fg) {
    for (int st = 0; st < kFcStages; ++st, p.advance()) {
      uint32_t const dst = p.acquire();
      if (lane == 0) {
        uint32_t const full = p.full();
        int const kb = f * (kHidden * 2 / kKBlock) + st * kLmStageBlocks;
        mbar_expect_tx(full, uint32_t(2 * kLmBoxBytes));
        tma_load_3d(dst, &maps.fc, 0, u * kTallRows, kb, full, policy);
        tma_load_3d(dst + kLmBoxBytes, &maps.fc, 0, u * kTallRows + 8, kb, full, policy);
      }
      __syncwarp();
      // after the CTA's last fc stage, so the pulls queue behind the fc stages instead of in front
      // of the fc ring refills (the CTAs whose second k / v unit they pull also stream two fc
      // units)
      if (!prefetched && (u + fg >= kFcUnits && st == kFcStages - 1))
        prefetch_late();
      if (!published && p.item + 1 >= p.ring.depth)
        publish(); // the ring's first fill is issued
    }
  }
  if (!published)
    publish(); // a CTA without fc tasks, or fewer fc stages than the ring holds
  if (!prefetched)
    prefetch_late();
  // the k / v stages only after the CTA's hidden_norm items (commit_norm: the fc words' and the row
  // totals' polls, the MXFP8 stores, the counter release), so the ring fill does not stream into
  // the SM during those polls (as a layer kernel's norm-item CTA releases its stream only after its
  // items)
  asm volatile("bar.sync 3, %0;" ::"n"(kThreads) : "memory");
  for (int v = kv_first(cta, grid); v < kKvUnits; v += grid) {
    int const l = v / kKvUnitsPerLayer, u = kQSize / kTallRows + v % kKvUnitsPerLayer;
    for (int st = 0; st < gemm_stage_count(kGemmQkv); ++st, p.advance()) {
      uint32_t const dst = p.acquire();
      if (lane == 0)
        GemmShape<kGemmQkv>::issue(a.layer[l], maps, l, u, st, dst, p.full(), keep);
      __syncwarp();
    }
  }
  // The step's first ATTN kernel follows with a short hand-over (the embedding rows, no TP sum), so
  // its qkv weight stream is on its critical path. Once every CTA published the hidden_norm
  // activation (the fc stream is over; the k / v tail reads its ring and the arena), the HBM is
  // idle: pull layer 0's q units that ATTN(0)'s CTA `cta` takes (first_gemm_unit, + grid: its ring
  // fill and its second unit; the k / v units 256 .. 287 are this kernel's own k / v stages,
  // L2-resident already) into L2. Plan constants, read later in the same step; timing only (the
  // wait is an acquire of the commit's own act counter, satisfiable by this grid's CTAs, which are
  // co-resident).
  if (lane == 0 && first_gemm_unit(cta, grid) < kQSize / kTallRows) {
    uint32_t const epoch = misc->epoch; // published by this lane (commit_publish_entry)
    wait_count(cm_count(a.arena[a.rank], kCmCountAct), epoch * uint32_t(grid));
    // the CTA's own copy of the hidden_norm activation (commit_kv, misc->actbar phase 0) landed:
    // the pulls do not queue in front of it
    mbar_wait(smem_u32(&p.ring.misc->actbar), 0u);
    for (int u = first_gemm_unit(cta, grid); u < kQSize / kTallRows; u += grid) {
      prefetch_l2_range(a.layer[0].qkv + size_t(u) * kTallRows * kHidden,
                        uint32_t(kTallRows * kHidden));
      prefetch_l2_range(a.layer[0].qkv_sf + size_t(u) * kTallRows * kMaxSfRow,
                        uint32_t(kTallRows * kMaxSfRow));
    }
  }
  if (a.loop == 2 && cta == 0 && lane == 0) { // commit()'s step tensors
                                              // (no kernel reads them in this mode)
    *a.prep.commit_start = a.d_start;
    *a.prep.commit_rows = a.d_rows;
  }
  if (a.loop == 1 && cta == 0 && lane < kRows) {
    // the step tensors from the control words (the kernels of the step read the control words
    // themselves), by the weight-stream warp after its last stage: off the consumers' path (their
    // aux loads go first)
    PrepArgs const &pa = a.prep;
    int const nxt = 1 - pa.parity;
    int64_t const past_new = pa.past_verify[nxt];
    int64_t const anchor = pa.draft_tokens[nxt * 8];
    if (lane == 0) {
      *pa.commit_start = commit_start(a, cm);
      *pa.commit_rows = commit_rows(a, cm);
      *pa.kv_len = int32_t(past_new) + kRows;
      *pa.anchor = anchor;
    }
    pa.positions[lane] = past_new + lane;
    pa.input_ids[lane] = lane == 0 ? anchor : pa.mask_id;
  }
}

// fc tasks of the CTA (see the file comment).
// The device-resident step (Args::loop 1): ATTN(0)'s norm stage 0 on the commit's item CTAs
// (op_tp_norm.cuh norm_dist, embed path), tagged with the backbone's generation (the backbone call
// word + 1, read at entry: the previous step's HEAD published it before this plain launch started).
// misc->input_ids holds the step's ids (kernel entry). The commit's own issue gate is untouched.
__device__ __forceinline__ void commit_embed_norm(Ctx const &c) {
  Ctx e = c;
  e.epoch = c.misc->bb_epoch;
  e.issue_gate = false;
  norm_dist<false, true>(e, 0, c.a.layer[0].input_norm, nullptr);
}
__device__ void commit_fc(Ctx &c, CommitArgs const &cm) {
  int const lane = c.lane, g = lane >> 2, tig = lane & 3;
  int const lrow = (lane & 7) + ((lane >> 3) & 1) * 8, lhalf = lane >> 4;
  uint32_t const row_off = uint32_t(lrow >> 3) * kLmBoxBytes + uint32_t(lrow & 7) * kKBlock;
  uint64_t *part64 = at<uint64_t>(c.arena, kCmPart); // tagged pairs
  int parity = 0;
  int const fg = fc_feature_ctas(c.grid);
  int const f = fg > 0 ? c.cta / fg : kFeatures; // the CTA's feature (fc_feature_ctas)
  // B fragments of aux row g (feature f), loaded once for all the CTA's units: stage st, step jj
  // covers K st * 1024 + (8 warp + jj) * 16 of the feature
  uint32_t bf[kFcStages][8][2];
  if (f < kFeatures) {
    uint32_t const *xrow =
        reinterpret_cast<uint32_t const *>(cm.aux + (size_t(f) * kCommitRows + g) * kHidden);
#pragma unroll
    for (int st = 0; st < kFcStages; ++st)
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        int const k2 = (st * kLmStageK + (8 * c.warp + jj) * 16) / 2 + tig;
        bf[st][jj][0] = __ldg(xrow + k2);
        bf[st][jj][1] = __ldg(xrow + k2 + 4);
      }
  }
  if (c.issue_gate) { // the aux loads are issued: release the fc weight stream
    issue_gate_arrive();
    c.issue_gate = false;
  }
  // the generation and the step inputs (the weight-stream warp's lane 0 published them after the
  // ring's first fill), then the dependents' trigger (after the generation read); nothing above
  // reads c.epoch
  mbar_wait(smem_u32(&c.misc->entry), 0u);
  c.epoch = c.misc->epoch;
  pdl_trigger();
  // the device-resident step: ATTN(0)'s embedding norm stage while the CTA's fc ring fills (the
  // item CTAs only)
  if (c.a.loop == 1 && c.cta < kNormCtas)
    commit_embed_norm(c);
  for (int u = fg > 0 ? c.cta % fg : 0; f < kFeatures && u < kFcUnits; u += fg, parity ^= 1) {
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int st = 0; st < kFcStages; ++st) {
      uint32_t const slot = c.weights.acquire();
      // the stage's fragments first, then the slot goes back to the weight stream, then the
      // (same-order) MMAs
      uint32_t aa[8][4];
#pragma unroll
      for (int jj = 0; jj < 8; ++jj) {
        int const jg = 8 * c.warp + jj;
        uint32_t const addr = slot + uint32_t(jg >> 2) * (8u * kKBlock) + row_off +
                              (uint32_t(((jg & 3) * 2 + lhalf) ^ (lrow & 7)) << 4);
        ldsm_x4(aa[jj], addr);
      }
      c.weights.retire(lane);
#pragma unroll
      for (int jj = 0; jj < 8; ++jj)
        mma_bf16_reg(d, aa[jj], bf[st][jj][0], bf[st][jj][1]);
    }
    float *red = reinterpret_cast<float *>(c.smem + kSmemRed) + parity * kConsumerWarps * 32 * 4;
    *reinterpret_cast<float4 *>(red + (c.warp * 32 + lane) * 4) =
        make_float4(d[0], d[1], d[2], d[3]);
    consumer_sync();
    // the task's FP32 partial as tagged pairs (thread (row t, pair rp): columns 2 rp, 2 rp + 1 of
    // the unit), no arrival counter: the unit's feature-0 CTA (a fixed CTA, f == 0) polls the five
    // features' pairs after its last unit and sums them in feature order (one L2 round trip after
    // the last partial; no task pauses between its units, so no CTA's fc stream stalls behind a
    // full ring). No barrier after the reads of `red`: the next unit reduces into the other buffer,
    // the one after it writes this buffer only after the next unit's barrier.
    uint64_t const tag = uint64_t(c.epoch) << 32;
    if (c.tid < kCommitRows * kTallRows / 2) {
      int const t = c.tid / (kTallRows / 2), rp = c.tid % (kTallRows / 2);
      st_relaxed_gpu_v2(part64 + (size_t(f) * kCommitRows + t) * kFcRows + u * kTallRows + 2 * rp,
                        tag | __float_as_uint(tall_sum(red, t, 2 * rp)),
                        tag | __float_as_uint(tall_sum(red, t, 2 * rp + 1)));
    }
  }
  if (f == 0) {
    // the feature-0 CTA's units u = cta, cta + G, ...: the five features' tagged partials of all of
    // them at once, then per unit the 8 x 16 outputs as 64 bf16 pairs: thread (pair, receiver
    // quarter) sums the feature partials in order
    constexpr int kMaxUnits = 3;
    static_assert(kFcUnits <= kMaxUnits * (112 / kFeatures),
                  "feature-0 units per CTA (prepare_plan: grid >= 112)");
    int const pi = c.tid % (kCommitRows * kTallRows / 2), t = pi / (kTallRows / 2),
              rp = pi % (kTallRows / 2);
    int const quarter = c.tid / (kCommitRows * kTallRows / 2);
    uint64_t const tag = uint64_t(c.epoch) << 32;
    uint64_t pa[kMaxUnits][kFeatures], pb[kMaxUnits][kFeatures];
#pragma unroll
    for (int j = 0; j < kMaxUnits; ++j) {
      int const u = c.cta + j * fg;
#pragma unroll
      for (int ff = 0; ff < kFeatures; ++ff) {
        if (u < kFcUnits)
          ld_relaxed_gpu_v2(part64 + (size_t(ff) * kCommitRows + t) * kFcRows + u * kTallRows +
                                2 * rp,
                            pa[j][ff], pb[j][ff]);
        else
          pa[j][ff] = pb[j][ff] = tag;
      }
    }
    unsigned long long start = 0;
    for (;;) {
      bool ok = true;
#pragma unroll
      for (int j = 0; j < kMaxUnits; ++j)
#pragma unroll
        for (int ff = 0; ff < kFeatures; ++ff)
          ok &= (pa[j][ff] & ~uint64_t(0xffffffffu)) == tag &&
                (pb[j][ff] & ~uint64_t(0xffffffffu)) == tag;
      if (ok)
        break;
      if (start == 0)
        start = globaltimer();
      else
        check_deadline(start);
#pragma unroll
      for (int j = 0; j < kMaxUnits; ++j) {
        int const u = c.cta + j * fg;
#pragma unroll
        for (int ff = 0; ff < kFeatures; ++ff)
          if ((pa[j][ff] & ~uint64_t(0xffffffffu)) != tag ||
              (pb[j][ff] & ~uint64_t(0xffffffffu)) != tag)
            ld_relaxed_gpu_v2(part64 + (size_t(ff) * kCommitRows + t) * kFcRows + u * kTallRows +
                                  2 * rp,
                              pa[j][ff], pb[j][ff]);
      }
    }
#pragma unroll
    for (int j = 0; j < kMaxUnits; ++j) {
      int const u = c.cta + j * fg;
      if (u >= kFcUnits)
        continue;
      int const col = u * kTallRows + 2 * rp;
      float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
      for (int ff = 0; ff < kFeatures; ++ff) {
        v0 += __uint_as_float(uint32_t(pa[j][ff]));
        v1 += __uint_as_float(uint32_t(pb[j][ff]));
      }
      uint64_t const word = uint64_t(pack_bf16(v0, v1)) | (uint64_t(c.epoch) << 32);
#pragma unroll
      for (int k = 0; k < kTp / 4; ++k) {
        int const receiver = quarter * (kTp / 4) + k;
        st_ll(at<uint64_t>(c.a.arena[receiver], kCmFc) +
                  (size_t(c.a.rank) * kCommitRows + t) * (kFcRows / 2) + col / 2,
              word);
      }
    }
  }
}

// The CTA's hidden_norm items (see the file comment); 16 threads per item, one bf16 pair each.
__device__ void commit_norm(Ctx &c, CommitArgs const &cm) {
  int const per = commit_norm_per(c.grid); // <= 16 (prepare_plan)
  int const first = c.cta * per;
  int const n =
      first < kCommitItems ? (kCommitItems - first < per ? kCommitItems - first : per) : 0;
  bool const active = c.tid < kItemThreads * n;
  int const item = first + c.tid / kItemThreads, q = c.tid % kItemThreads;
  int const t = active ? item / kMaxSfRow : 0, grp = active ? item % kMaxSfRow : 0;
  int const sender = grp / kFcGroupsPerRank;
  int const pword =
      (grp - sender * kFcGroupsPerRank) * kItemThreads + q; // pair word in the sender's row
  int const col = grp * kScaleBlock + 2 * q;
  int const row_a = n > 0 ? first / kMaxSfRow : 0, row_b = n > 0 ? (first + n - 1) / kMaxSfRow : 0;
  uint64_t const tag = uint64_t(c.epoch) << 32;
  float2 const wn =
      bf2x2(active ? __ldg(reinterpret_cast<uint32_t const *>(cm.hidden_norm + col)) : 0u);
  float x0 = 0.0f, x1 = 0.0f;
  if (active) {
    uint64_t const *src =
        at<uint64_t>(c.arena, kCmFc) + (size_t(sender) * kCommitRows + t) * (kFcRows / 2) + pword;
    uint64_t w = ld_relaxed_sys_u64(src);
    unsigned long long start = 0;
    while ((w & ~uint64_t(0xffffffffu)) != tag) {
      if (start == 0)
        start = globaltimer();
      else
        check_deadline(start);
      w = ld_relaxed_sys_u64(src);
    }
    float2 const xv = bf2x2(uint32_t(w));
    x0 = xv.x;
    x1 = xv.y;
  }
  // the item's sum of squares (16 lanes, fixed tree)
  float ss = fmaf(x1, x1, x0 * x0);
  ss += __shfl_xor_sync(0xffffffffu, ss, 1);
  ss += __shfl_xor_sync(0xffffffffu, ss, 2);
  ss += __shfl_xor_sync(0xffffffffu, ss, 4);
  ss += __shfl_xor_sync(0xffffffffu, ss, 8);
  uint64_t *ssw = at<uint64_t>(c.arena, kCmSs);
  if (active && q == 0)
    st_relaxed_gpu_u64(ssw + item, tag | __float_as_uint(ss));
  // the totals of rows a and b: thread i < 224 holds item word i of each row, warp trees, then the
  // warp sums in warp order
  float part[2] = {0.0f, 0.0f};
  if (n > 0 && c.tid < kMaxSfRow) {
    uint64_t wa = ld_relaxed_gpu_u64(ssw + row_a * kMaxSfRow + c.tid);
    uint64_t wb = row_b != row_a ? ld_relaxed_gpu_u64(ssw + row_b * kMaxSfRow + c.tid) : tag;
    unsigned long long start = 0;
    while ((wa & ~uint64_t(0xffffffffu)) != tag || (wb & ~uint64_t(0xffffffffu)) != tag) {
      if ((wa & ~uint64_t(0xffffffffu)) != tag)
        wa = ld_relaxed_gpu_u64(ssw + row_a * kMaxSfRow + c.tid);
      if ((wb & ~uint64_t(0xffffffffu)) != tag)
        wb = ld_relaxed_gpu_u64(ssw + row_b * kMaxSfRow + c.tid);
      if (start == 0)
        start = globaltimer();
      else
        check_deadline(start);
    }
    part[0] = __uint_as_float(uint32_t(wa));
    part[1] = row_b != row_a ? __uint_as_float(uint32_t(wb)) : 0.0f;
  }
#pragma unroll
  for (int r = 0; r < 2; ++r) {
    float v = part[r];
    for (int mask = 16; mask > 0; mask >>= 1)
      v += __shfl_xor_sync(0xffffffffu, v, mask);
    if (c.lane == 0)
      c.misc->ssred[r][c.warp] = v;
  }
  consumer_sync();
  float total[2] = {0.0f, 0.0f};
#pragma unroll
  for (int r = 0; r < 2; ++r)
#pragma unroll
    for (int w = 0; w < kConsumerWarps; ++w)
      total[r] += c.misc->ssred[r][w];
  float const factor = rsqrtf((t == row_a ? total[0] : total[1]) / float(kHidden) + cm.eps);
  float const h0 = bf16r(x0 * factor * (1.0f + wn.x)), h1 = bf16r(x1 * factor * (1.0f + wn.y));
  float amax = fmaxf(fabsf(h0), fabsf(h1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
  float inv;
  int const scale = e8m0_from_amax(amax, &inv);
  if (active) {
    uint8_t *act = at<uint8_t>(c.arena, kCmAct);
    *reinterpret_cast<uint16_t *>(act + size_t(t) * kHidden + col) =
        uint16_t(to_e4m3x2(h0 * inv, h1 * inv));
    if (q == 0)
      act[size_t(kCommitRows) * kHidden + item] = uint8_t(scale);
  }
  consumer_sync();
  if (c.tid == 0)
    red_add_release_gpu(cm_count(c.arena, kCmCountAct),
                        1u); // cumulative release: the barrier orders the CTA's stores before it
}

// k norm + RoPE of the 8 k rows of layer l (warp = row), the cache rows < n.
__device__ void commit_k_rows(Ctx &c, CommitArgs const &cm, int l, int64_t start, int nrows) {
  int const t = c.warp, lane = c.lane;
  if (t >= nrows)
    return;
  uint16_t const *raw = at<uint16_t>(c.arena, kCmKv) + (size_t(l) * kCommitRows + t) * kHeadDim;
  float x[kHeadDim / 32];
  float ss = 0.0f;
#pragma unroll
  for (int m = 0; m < kHeadDim / 32; ++m) {
    x[m] = bf2f(__ldcg(raw + lane + 32 * m));
    ss = fmaf(x[m], x[m], ss);
  }
  for (int mask = 16; mask > 0; mask >>= 1)
    ss += __shfl_xor_sync(0xffffffffu, ss, mask);
  float const r = rsqrtf(ss / float(kHeadDim) + cm.eps);
  float nv[kHeadDim / 32];
#pragma unroll
  for (int m = 0; m < kHeadDim / 32; ++m)
    nv[m] = bf16r(x[m] * r * (1.0f + bf2f(cm.k_norm[l][lane + 32 * m])));
  int64_t const pos = start + t;
  uint16_t *dst = cm.k_cache[l] + size_t(pos) * kHeadDim;
  // NeoX RoPE on the first 64 dims: dim lane (< 32) pairs with dim lane + 32, both in this lane
  static_assert(kRotaryDim == 64, "rotary pairs within a lane");
  float const cosv = cm.cos_sin[size_t(pos) * kRotaryDim + lane],
              sinv = cm.cos_sin[size_t(pos) * kRotaryDim + kRotaryDim / 2 + lane];
  float const o0 = nv[0] * cosv - nv[1] * sinv;
  float const o1 = nv[1] * cosv + nv[0] * sinv;
  dst[lane] = f2bf(o0);
  dst[lane + 32] = f2bf(o1);
#pragma unroll
  for (int m = 2; m < kHeadDim / 32; ++m)
    dst[lane + 32 * m] = f2bf(nv[m]);
}

// k / v units of the CTA through the MXFP8 mainloop on the staged hidden_norm activation.
__device__ void commit_kv(Ctx &c, CommitArgs const &cm, int64_t start, int nrows) {
  __shared__ int s_last;
  uint8_t const *src = at<uint8_t>(c.arena, kCmAct);
  uint8_t *sf = c.smem + kSmemRed; // staging of the codes
                                   // (the reduction buffer is free before the mainloop)
  static_assert((kCommitRows * kMaxSfRow) % 16 == 0, "bulk copy sizes");
  uint32_t const bar = smem_u32(&c.misc->actbar);
  if (c.tid == 0) {
    wait_count(cm_count(c.arena, kCmCountAct), c.epoch * uint32_t(c.grid));
    fence_proxy_async_global(); // the acquired (generic proxy) stores, then the bulk copies' (async
                                // proxy) reads
    mbar_expect_tx(bar, uint32_t(kCommitRows * kHidden + kCommitRows * kMaxSfRow));
    for (int t = 0; t < kCommitRows; ++t)
      bulk_copy(smem_u32(c.smem + kSmemAct + t * kActRow), src + size_t(t) * kHidden,
                uint32_t(kHidden), bar);
    bulk_copy(smem_u32(sf), src + size_t(kCommitRows) * kHidden, uint32_t(kCommitRows * kMaxSfRow),
              bar);
  }
  mbar_wait(bar, c.act_uses & 1u);
  ++c.act_uses;
  for (int i = c.tid; i < kCommitRows * kMaxSfRow; i += kConsumerThreads)
    put_act_scale(c, i / kMaxSfRow, i % kMaxSfRow, sf[i]);
  consumer_sync();
  int parity = 0;
  for (int v = kv_first(c.cta, c.grid); v < kKvUnits; v += c.grid, parity ^= 1) {
    int const l = v / kKvUnitsPerLayer, k = v % kKvUnitsPerLayer;
    bool const is_v = k >= kKvUnitsPerLayer / 2;
    int const dim0 = (k % (kKvUnitsPerLayer / 2)) * kTallRows;
    float *red = reinterpret_cast<float *>(c.smem + kSmemRed) + parity * kConsumerWarps * 32 * 4;
    float2 acc01 = make_float2(0.0f, 0.0f), acc23 = make_float2(0.0f, 0.0f);
    gemm_mainloop<kGemmQkv>(c, acc01, acc23, red);
    *reinterpret_cast<float4 *>(red + (c.warp * 32 + c.lane) * 4) =
        make_float4(acc01.x, acc01.y, acc23.x, acc23.y);
    consumer_sync();
    if (c.tid < kTallRows * kCommitRows) {
      int const r = c.tid % kTallRows, t = c.tid / kTallRows;
      uint16_t const bits = f2bf(tall_sum(red, t, r));
      if (is_v) {
        if (t < nrows)
          cm.v_cache[l][size_t(start + t) * kHeadDim + dim0 + r] = bits;
      } else {
        at<uint16_t>(c.arena, kCmKv)[(size_t(l) * kCommitRows + t) * kHeadDim + dim0 + r] = bits;
      }
    }
    if (!is_v) {
      consumer_sync();
      if (c.tid == 0) {
        uint32_t const old = cm_arrive(cm_count(c.arena, kCmCountK + l));
        s_last = old == uint32_t(kKvUnitsPerLayer / 2) * c.epoch - 1u ? 1 : 0;
      }
      consumer_sync();
      if (s_last) {
        commit_k_rows(c, cm, l, start, nrows);
      }
    }
  }
}

__global__ void __launch_bounds__(kThreads, 1)
    commit_kernel(const __grid_constant__ Args a, const __grid_constant__ CommitArgs cm,
                  const __grid_constant__ WeightMaps maps) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t *smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  SmemMisc *misc = reinterpret_cast<SmemMisc *>(smem + kPlanCommit.misc);
  uint8_t *arena = a.arena[a.rank];
  int const tid = int(threadIdx.x), cta = int(blockIdx.x), grid = int(gridDim.x);
  if (tid == 0) { // the barriers only (the generation: commit_publish_entry)
    init_ring(misc, kPlanCommit.ring);
    mbar_init(smem_u32(&misc->actbar), 1);
    mbar_init(smem_u32(&misc->entry), 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  __syncthreads();
  Ring const ring{smem_u32(smem + kSmemRing), misc, uint32_t(kPlanCommit.ring)};
  if (tid >= kConsumerThreads) {
    commit_stream(a, cm, maps, Producer{ring}, cta, grid, tid - kConsumerThreads, misc);
    return;
  }
  Ctx c{a,        arena,         smem + kPlanCommit.shift, misc, 0u, cta, grid, tid, tid / 32,
        tid % 32, Consumer{ring}}; // epoch: commit_fc
  c.issue_gate = true;             // commit_fc arrives after issuing its aux fragment loads
                                   // (commit_stream waits)
  int64_t const start = commit_start(a, cm);
  int const nrows = commit_rows(a, cm);
  commit_fc(c, cm);
  uint32_t const epoch = c.epoch;
  commit_norm(c, cm);
  asm volatile("bar.arrive 3, %0;" ::"n"(kThreads)
               : "memory"); // release the k / v stages (commit_stream)
  commit_kv(c, cm, start, nrows);
  // ---- end: every CTA read this call's generation; publish it ----
  if (cta == 0 && tid == 0) {
    wait_count(at<uint32_t>(arena, kCommitStart), epoch * uint32_t(grid));
    __threadfence();
    *reinterpret_cast<uint32_t volatile *>(arena + kCommitCall) = epoch;
  }
}

WeightMaps const *commit_maps(void const *state) {
  uintptr_t const raw =
      reinterpret_cast<uintptr_t>(static_cast<PlanState const *>(state)->maps_raw);
  return reinterpret_cast<WeightMaps const *>((raw + 127) & ~uintptr_t(127));
}
} // namespace

cudaError_t configure_commit(int device) {
  (void)device;
  return cudaFuncSetAttribute(commit_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize,
                              kPlanCommit.bytes);
}

cudaError_t launch_commit(Args const &args, CommitArgs const &commit, void const *state,
                          cudaStream_t stream) {
  int const grid = *static_cast<int const *>(state); // PlanState::grid
  commit_kernel<<<grid, kThreads, kPlanCommit.bytes, stream>>>(args, commit, *commit_maps(state));
  return cudaGetLastError();
}
} // namespace dspark_draft
