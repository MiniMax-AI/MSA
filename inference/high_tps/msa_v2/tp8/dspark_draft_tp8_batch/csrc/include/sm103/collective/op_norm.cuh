#pragma once

// OP norm: the TP sum + residual + Gemma RMSNorm of a stage and the MXFP8 publish of the normed
// rows as the next GEMM's B operand (or the BF16 publish of the final rows).
//
// Stage 0 (the embedding rows, replicated): every rank norms every row itself, one CTA per token
// (warp w < 7: groups 32 w + lane), and keeps the residual of every column (norm_embedding). Stages
// 1 .. 10 of every call hand the TP sums over as tagged records (norm_stage_ll): rank r owns the
// columns [896 r, + 896); the o / down reducers send each owner the BF16 partials of its columns
// (reduce-scatter records), the owner adds the eight ranks' values in rank order (FP32), rounds
// once to BF16 (the all-reduce output) and writes the sums into every rank (TP records); every rank
// then norms every row itself (the residual added and kept, rank w's sum of squares from warp w's
// xor tree, the eight sums in rank order) into its own activation buffer and arrives on its stage
// counter. The commit's hidden norm: tagged records of every rank's fc outputs at up to
// kCommitRecTokens rows (every rank norms every row), owner-distributed above (owner_norm: rank r's
// columns of every row, sum-of-squares words exchanged, the MXFP8 rows written into every rank's
// activation buffer, system-scope arrivals). Every token's statistics come from the same fixed
// trees on every rank.

#include "collective/op_gemm.cuh" // kScrResFull (and common/sync.cuh)

namespace dspark_draft {
namespace {

// A call with at most kLlTokens rows hands its TP sums over as tagged records (norm_stage_ll) and
// keeps the residual of every column on every rank.
__device__ __forceinline__ bool ll_mode(Ctx const &c) { return c.misc->tokens <= kLlTokens; }
// The unpacked TP record of (stage, token, column pair) of a call of at most kPackMinTokens rows:
// two BF16 and the 32-bit stage-qualified tag per word, one slot for every stage, in a region of
// its own (kLlRecordsSmall, layout.h).
__device__ __forceinline__ uint64_t *ll_record(uint8_t *arena, int token, int pair) {
  return at<uint64_t>(arena, kLlRecordsSmall) + size_t(token) * kLlPairs + pair;
}
// The packed TP record word j of (token, owner rank, own tile tt): one slot for every stage
// (layout.h; packed words: sync.cuh). A (token, owner)'s seven tile rows of kTileWords words are
// contiguous (the owner's threads (tt, p) store word pairs 2 (18 tt + p): one run of whole lines
// per warp), at a stride of kTpOwnerWords words (16 lines).
constexpr int kTpOwnerWords = 256;
static_assert(kOwnTiles * kTileWords <= kTpOwnerWords && kTpOwnerWords * 8 % 128 == 0,
              "a (token, owner)'s TP rows");
static_assert(size_t(kLlTokens) * kTp * kTpOwnerWords * 8 <= kLlRecordsBytes,
              "packed TP records fit the slot");
__device__ __forceinline__ uint64_t *tp_word(uint8_t *arena, int token, int owner, int tt, int j) {
  return at<uint64_t>(arena, kLlRecords) + (size_t(token) * kTp + owner) * kTpOwnerWords +
         size_t(tt) * kTileWords + j;
}
// The 32 values of a lane's scale group from the packed quads v[0 .. 11] of its tile row starting
// at quad G0: column c0 + i of the tile is value (kPhi + i) % 15 of quad (kPhi + i) / 15, kPhi = c0
// - 15 G0.
template <int kPhi>
__device__ __forceinline__ void unpack_group(uint64_t const (&v)[12], float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i) {
    int const q = (kPhi + i) / 15;
    a[i] = quad_value(v[4 * q], v[4 * q + 1], v[4 * q + 2], v[4 * q + 3], (kPhi + i) % 15);
  }
}
// The seven-value form's TP word j of (token, owner, own tile tt) (calls of fewer than
// kQuadMinTokens rows): a (token, owner)'s seven tile rows of kTileWords7 words contiguous, at a
// stride of kTpOwnerWords7 words (17 lines).
constexpr int kTpOwnerWords7 = 272;
static_assert(kOwnTiles * kTileWords7 <= kTpOwnerWords7 && kTpOwnerWords7 * 8 % 128 == 0,
              "a (token, owner)'s seven-value TP rows");
static_assert(size_t(kLlTokens) * kTp * kTpOwnerWords7 * 8 <= kLlRecordsBytes,
              "seven-value TP records fit the slot");
__device__ __forceinline__ uint64_t *tp_word7(uint8_t *arena, int token, int owner, int tt, int j) {
  return at<uint64_t>(arena, kLlRecords) + (size_t(token) * kTp + owner) * kTpOwnerWords7 +
         size_t(tt) * kTileWords7 + j;
}
// The 32 values of a lane's scale group from the seven-value pairs v[0 .. 11] of its tile row from
// pair p0: column c0 + i is value (kPhi + i) % 7 of pair (kPhi + i) / 7, kPhi = c0 - 7 p0.
template <int kPhi>
__device__ __forceinline__ void unpack_group7(uint64_t const (&v)[12], float (&a)[32]) {
#pragma unroll
  for (int i = 0; i < 32; ++i)
    a[i] = pair7_value(v[2 * ((kPhi + i) / 7)], v[2 * ((kPhi + i) / 7) + 1], (kPhi + i) % 7);
}
__device__ __forceinline__ uint16_t *res_full_row(Ctx &c, int token) {
  return at<uint16_t>(c.scratch, kScrResFull) + size_t(token) * kHidden;
}

__device__ __forceinline__ uint8_t *act_dist(uint8_t *arena, int stage) {
  return arena + kActDist + size_t(stage & 1) * kActDistBytes;
}
__device__ __forceinline__ uint64_t *ss_word(uint8_t *arena, int stage, int token, int rank) {
  return at<uint64_t>(arena, kSsWords + size_t(stage) * kSsStageBytes) + size_t(token) * kTp + rank;
}
__device__ __forceinline__ uint16_t *residual_row(Ctx &c, int token) {
  return at<uint16_t>(c.scratch, kScrResidual) + size_t(token) * kOwnCols;
}

// 32 bf16 values (64 bytes) at p as FP32.
__device__ __forceinline__ void load_bf16x32(void const *p, float (&x)[32], bool cg) {
  uint4 const *q = reinterpret_cast<uint4 const *>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 const v = cg ? ld_global_u128_cg(q + i) : __ldg(q + i);
    uint32_t const w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 const f = bf2x2(w[k]);
      x[8 * i + 2 * k] = f.x;
      x[8 * i + 2 * k + 1] = f.y;
    }
  }
}
__device__ __forceinline__ void store_bf16x32(void *p, float const (&x)[32]) {
  uint4 *q = reinterpret_cast<uint4 *>(p);
#pragma unroll
  for (int i = 0; i < 4; ++i)
    q[i] = make_uint4(pack_bf16(x[8 * i], x[8 * i + 1]), pack_bf16(x[8 * i + 2], x[8 * i + 3]),
                      pack_bf16(x[8 * i + 4], x[8 * i + 5]), pack_bf16(x[8 * i + 6], x[8 * i + 7]));
}
// The sum of squares of 32 values: eight four-value FMA chains, then a fixed tree.
__device__ __forceinline__ float ss32(float const (&x)[32]) {
  float l[8];
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    float s = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      s = fmaf(x[4 * k + i], x[4 * k + i], s);
    l[k] = s;
  }
  return ((l[0] + l[1]) + (l[2] + l[3])) + ((l[4] + l[5]) + (l[6] + l[7]));
}
// The 32 bf16 norm weights of a group (64 bytes at w).
__device__ __forceinline__ void load_w32(uint16_t const *w, uint4 (&wv)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i)
    wv[i] = __ldg(reinterpret_cast<uint4 const *>(w) + i);
}
// The normed group: y = bf16(x factor (1 + w)) with the group's norm weights loaded; returns amax.
__device__ __forceinline__ float norm_group_w(float const (&x)[32], float factor,
                                              uint4 const (&wv)[4], float (&y)[32]) {
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    uint4 const v = wv[i];
    uint32_t const ww[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      float2 const g = bf2x2(ww[k]);
      float2 const p = f2_mul(
          f2_mul(make_float2(x[8 * i + 2 * k], x[8 * i + 2 * k + 1]), make_float2(factor, factor)),
          f2_add(make_float2(1.0f, 1.0f), g));
      float2 const r = bf2x2(f2bf2(p.x, p.y));
      y[8 * i + 2 * k] = r.x;
      y[8 * i + 2 * k + 1] = r.y;
      amax = fmaxf(amax, fmaxf(fabsf(r.x), fabsf(r.y)));
    }
  }
  return amax;
}
__device__ __forceinline__ void quant_group(float const (&y)[32], float inv, uint32_t (&b)[8]) {
#pragma unroll
  for (int i = 0; i < 8; ++i)
    b[i] = to_e4m3x2(y[4 * i] * inv, y[4 * i + 1] * inv) |
           (to_e4m3x2(y[4 * i + 2] * inv, y[4 * i + 3] * inv) << 16);
}

// Stage 0: the embedding rows of the call's tokens, one token per CTA at a time (tokens c, c +
// grid, ..): warp w < 7 takes the groups w x 32 + lane of the row (the row's loads and the norm
// weights in flight together). A lane's sum of squares adds its seven groups' ss32 in group order
// (through shared memory), then the xor tree over the lanes: the expression of one warp holding
// groups lane, lane + 32, .. in turn.
constexpr int kEmbPer = kHidden / kScaleBlock / 32; // 7 groups per lane
static_assert(kEmbPer < kConsumerWarps, "a token's groups fit the consumer warps");
__device__ void norm_embedding(Ctx &c, int tokens) {
  uint8_t *act = act_dist(c.arena, 0);
  float *s_ss = reinterpret_cast<float *>(c.smem + kSmemStage); // f32 [wave][kEmbPer][32]
  int wave = 0;
  for (int token = c.cta; token < tokens; token += c.grid, ++wave) { // CTA-uniform
    float *ss = s_ss + wave * (kEmbPer * 32);
    bool const worker = c.warp < kEmbPer;
    int const g = c.lane + 32 * c.warp; // the warp's group
    int const b = token / kRows;
    int64_t const id = token % kRows == 0 ? int64_t(c.misc->anchor[b])
                                          : (c.a.loop == 1 ? c.a.prep.mask_id : c.a.d_mask);
    uint16_t const *row = c.a.embed + size_t(id) * kHidden;
    float x[32];
    uint4 wv[4];
    if (worker) {
      load_bf16x32(row + g * kScaleBlock, x, false);
      load_w32(c.a.layer[0].input_norm + g * kScaleBlock, wv);
      ss[c.warp * 32 + c.lane] = ss32(x);
    }
    consumer_sync();
    if (worker) {
      float part = 0.0f;
#pragma unroll
      for (int i = 0; i < kEmbPer; ++i)
        part += ss[i * 32 + c.lane];
#pragma unroll
      for (int mask = 16; mask > 0; mask >>= 1)
        part += __shfl_xor_sync(0xffffffffu, part, mask);
      float const factor = rsqrtf(part / float(kHidden) + c.a.eps);
      float y[32];
      float const amax = norm_group_w(x, factor, wv, y);
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      uint32_t bq[8];
      quant_group(y, inv, bq);
      act_store_group(act, kRowsCap, token, g, make_uint4(bq[0], bq[1], bq[2], bq[3]),
                      make_uint4(bq[4], bq[5], bq[6], bq[7]));
      act[act_sf_off(kRowsCap, token, g)] = uint8_t(scale);
      if (tokens <= kLlTokens) // the layers' TP stages take the record path at these token counts
        store_bf16x32(res_full_row(c, token) + g * kScaleBlock, x);
      else if (g >= kOwnGroups * c.a.rank && g < kOwnGroups * (c.a.rank + 1))
        store_bf16x32(residual_row(c, token) + (g - kOwnGroups * c.a.rank) * kScaleBlock, x);
    }
  }
  fence_proxy_async_global_only(); // the rows and scale bytes, then the release: the GEMM's bulk
                                   // copies read them
  consumer_sync(); // (the release below is cumulative over the CTA's stores ordered by the barrier)
  if (c.tid == 0)
    red_add_release_gpu(counter(c.arena, kCntAct + 0),
                        1u); // every CTA arrives: the consumers wait for grid arrivals
}
static_assert(((kRowsCap + kMinGrid - 1) / kMinGrid) * kEmbPer * 32 * 4 <= kSmemStageBytes,
              "the embedding sums fit the staging buffer");

// The owner tokens of a stage: warp w of CTA c takes token c + w x grid (the tokens spread over the
// CTAs first: a CTA's scattered inbox loads are latency-bound). `source(token, g, x)` fills the 32
// input values of the lane's group (the TP sum and residual of a TP stage; the fc output of the
// commit); `stage` selects the words; output: the normed BF16 rows go to every rank's `out` stage
// blocks, otherwise the MXFP8 rows go to the stage's activation blocks (`act_off` of every rank,
// token capacity act_cap) and `w` is the norm weight. Every CTA arrives on every rank's counter
// `line` (release, system scope: the arrival's release covers the CTA's rows, published before the
// CTA barrier; the per-call count stays kTp x grid whatever the token count).
template <class Source>
__device__ void owner_norm(Ctx &c, int stage, int tokens, Source source, uint16_t const *w,
                           bool output, size_t act_off, int act_cap, int line) {
  int const nitems = owner_items(tokens, c.grid);
  if (c.cta < nitems) {
    int const token = c.cta + c.warp * c.grid;
    bool const live = token < tokens && c.lane < kOwnGroups;
    int const g = c.lane; // group of this rank's columns
    float x[32], part = 0.0f;
    uint4 wv[4];
    if (live) {
      load_w32(w + (kOwnGroups * c.a.rank + g) * kScaleBlock,
               wv); // the group's norm weights, in flight during the exchange
      source(token, g, x);
      part = ss32(x);
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      part += __shfl_xor_sync(0xffffffffu, part, mask);
    uint32_t const tag = c.epoch;
    if (token < tokens) {
      if (c.lane < kTp)
        st_ll(ss_word(c.a.arena[c.lane], stage, token, c.a.rank),
              (uint64_t(tag) << 32) | __float_as_uint(part));
      // the eight ranks' sums of squares of this token, in rank order
      float mine = 0.0f;
      if (c.lane < kTp)
        mine = __uint_as_float(wait_tagged(ss_word(c.arena, stage, token, c.lane), tag));
      float total = 0.0f;
#pragma unroll
      for (int r = 0; r < kTp; ++r)
        total += __shfl_sync(0xffffffffu, mine, r);
      float const factor = rsqrtf(total / float(kHidden) + c.a.eps);
      float y[32];
      float amax = 0.0f;
      if (live)
        amax = norm_group_w(x, factor, wv, y);
      int const grp = kOwnGroups * c.a.rank +
                      g; // the group index of the row (the stage of the bf16 output block)
      if (output) {
        if (live) {
          uint4 v[4];
#pragma unroll
          for (int i = 0; i < 4; ++i)
            v[i] = make_uint4(
                pack_bf16(y[8 * i], y[8 * i + 1]), pack_bf16(y[8 * i + 2], y[8 * i + 3]),
                pack_bf16(y[8 * i + 4], y[8 * i + 5]), pack_bf16(y[8 * i + 6], y[8 * i + 7]));
          for (int r = 0; r < kTp;
               ++r) { // the 64-byte stage row of group grp (bf16 blocks: a stage is one group)
            uint8_t *blk = c.a.arena[r] + kOutBlocks;
#pragma unroll
            for (int i = 0; i < 4; ++i)
              st_global_u128(blk + act_data_off(kRowsCap, token, grp * 64 + 16 * i), v[i]);
          }
        }
      } else {
        float inv;
        int const scale = e8m0_from_amax(amax, &inv);
        uint32_t bq[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (live)
          quant_group(y, inv, bq);
        // the token's rows of the owner's seven stages (four groups = 128 bytes each) to every
        // rank, whole lines per store instruction: in round j, lane L stores chunk L % 8 of stage 4
        // j + L / 8 (from lane 4 x stage + chunk / 2, its low or high 16 bytes); every lane takes
        // part in the shuffles
        uint4 const qlo = make_uint4(bq[0], bq[1], bq[2], bq[3]),
                    qhi = make_uint4(bq[4], bq[5], bq[6], bq[7]);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          int const k = 4 * j + (c.lane >> 3), ch = c.lane & 7;
          int const src = (4 * k + (ch >> 1)) & 31;
          uint4 const a = make_uint4(
              __shfl_sync(0xffffffffu, qlo.x, src), __shfl_sync(0xffffffffu, qlo.y, src),
              __shfl_sync(0xffffffffu, qlo.z, src), __shfl_sync(0xffffffffu, qlo.w, src));
          uint4 const b = make_uint4(
              __shfl_sync(0xffffffffu, qhi.x, src), __shfl_sync(0xffffffffu, qhi.y, src),
              __shfl_sync(0xffffffffu, qhi.z, src), __shfl_sync(0xffffffffu, qhi.w, src));
          if (k < kOwnGroups / 4) {
            size_t const off = act_data_off(
                act_cap, token, (kOwnGroups * c.a.rank + 4 * k) * kScaleBlock + 16 * ch);
            uint4 const v = (ch & 1) ? b : a;
            for (int r = 0; r < kTp; ++r)
              st_global_u128(c.a.arena[r] + act_off + off, v);
          }
        }
        // the scale word of the stage (group / 2): bytes of groups 2 s, 2 s + 1, to every rank
        uint32_t const other = __shfl_xor_sync(0xffffffffu, uint32_t(scale), 1);
        if (live && (g & 1) == 0) {
          uint16_t const word = uint16_t(uint32_t(scale) | (other << 8));
          for (int r = 0; r < kTp; ++r)
            *reinterpret_cast<uint16_t *>(c.a.arena[r] + act_off +
                                          act_sf_off(act_cap, token, grp)) = word;
        }
      }
    }
  }
  fence_proxy_async_global_only(); // the published rows, then the release: the GEMMs' bulk copies
                                   // read them
  consumer_sync();
  // the owner CTAs arrive once each after their rows; CTA 0 also adds the arrivals of the CTAs
  // without owner tokens (they publish nothing), so the per-call count stays kTp x grid whatever
  // the token count
  uint32_t const arrivals =
      (c.cta < nitems ? 1u : 0u) + (c.cta == 0 ? uint32_t(c.grid - nitems) : 0u);
  if (arrivals != 0u && c.tid < kTp)
    red_add_release_sys(counter(c.a.arena[c.tid], line), arrivals);
}

// The row part of a record norm stage (norm_stage_ll), instantiated per record form: every rank
// norms every row of the CTA's tokens (warp w: rank w's columns, lane g < 28: group 28 w + g), the
// residual added and kept, the MXFP8 (or final BF16) rows into this rank's buffer. `kSeven` (with
// !kPacked): the owner's seven-value pairs (calls of more than kPackMinTokens and fewer than
// kQuadMinTokens rows) instead of the unpacked records, read with the unpacked form's structure
// (residual loaded directly, no next-token pipelining).
template <bool kPacked, bool kSeven = false>
__device__ __forceinline__ void norm_rows(Ctx &c, int stage, int tokens, uint16_t const *w,
                                          bool output) {
  int const g = c.lane,
            grp = kOwnGroups * c.warp + g; // the group of the row: rank `warp`'s group g
  bool const live = g < kOwnGroups;
  uint4 wv[4]; // the group's norm weights (the same for every token of the CTA)
  if (live)
    load_w32(w + grp * kScaleBlock, wv);
  // packed words (calls of more than kPackMinTokens rows, up to four tokens per CTA): a token's
  // owner words (registers) and its residual (cp.async into the lane's 64-byte slot of the staging
  // buffer, idle during the stage) are loaded while the CTA's token before is polled and normed, so
  // the round trips of consecutive tokens overlap. A residual row of a later token is rewritten
  // only by this lane, after its own load; the lane reads its slot after its copies completed and
  // refills it only after those reads were consumed.
  static_assert(kConsumerThreads * 64 <= kSmemStageBytes,
                "a 64-byte residual slot per consumer thread");
  auto rslot = [&]() {
    return smem_u32(c.smem + kSmemStage) + uint32_t(c.tid) * 64u;
  }; // the lane's residual slot
  uint64_t vnx[12];
  if (kPacked && live &&
      c.cta < tokens) { // (the group's three quads from quad c0 / 15 of its tile row: see below)
    uint64_t const *rec =
        tp_word(c.arena, c.cta, c.warp, g >> 2, 4 * ((kScaleBlock * (g & 3)) / 15));
#pragma unroll
    for (int k = 0; k < 6; ++k)
      ld_ll2(rec + 2 * k, vnx[2 * k], vnx[2 * k + 1]);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      cp_async_16(rslot() + 16u * uint32_t(i),
                  reinterpret_cast<uint4 const *>(res_full_row(c, c.cta) + grp * kScaleBlock) + i);
    cp_async_commit();
  }
  for (int token = c.cta; token < tokens; token += c.grid) {
    float x[32], part = 0.0f;
    if (live) {
      uint4 rraw[4];
      if (kPacked) {
        cp_async_wait_pending(0); // this token's residual landed in the lane's slot
#pragma unroll
        for (int i = 0; i < 4; ++i)
          rraw[i] = lds_u128(rslot() + 16u * uint32_t(i));
      } else {
#pragma unroll
        for (int i = 0; i < 4; ++i)
          rraw[i] = ld_global_u128_cg(
              reinterpret_cast<uint4 const *>(res_full_row(c, token) + grp * kScaleBlock) + i);
      }
      float a[32];  // the all-reduce output (BF16) of the group's columns
      if (kSeven) { // the owner's seven-value pairs of the group: tile g / 4, pairs p0 = c0 / 7 ..
                    // p0 + 5 (12 words, all awaited)
        int const c0 = kScaleBlock * (g & 3), p0 = c0 / 7;
        uint64_t const ptag = pack_tag(stage);
        uint64_t const *rec = tp_word7(c.arena, token, c.warp, g >> 2, 2 * p0);
        uint64_t v[12];
#pragma unroll
        for (int k = 0; k < 6; ++k)
          ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
        bool ready = true;
#pragma unroll
        for (int k = 0; k < 12; ++k)
          ready = ready && (v[k] & kPackTagMask) == ptag;
        if (!ready) { // every round re-loads all the missing pairs, then checks
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            bool miss[6];
#pragma unroll
            for (int k = 0; k < 6; ++k)
              miss[k] = (v[2 * k] & kPackTagMask) != ptag || (v[2 * k + 1] & kPackTagMask) != ptag;
#pragma unroll
            for (int k = 0; k < 6; ++k)
              if (miss[k])
                ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
            ready = true;
#pragma unroll
            for (int k = 0; k < 12; ++k)
              ready = ready && (v[k] & kPackTagMask) == ptag;
          } while (!ready);
        }
        int const phi7 = c0 - 7 * p0; // (0, 4, 1, 5 for groups 0 .. 3 of the tile)
        if (phi7 == 0)
          unpack_group7<0>(v, a);
        else if (phi7 == 4)
          unpack_group7<4>(v, a);
        else if (phi7 == 1)
          unpack_group7<1>(v, a);
        else
          unpack_group7<5>(v, a);
      } else if (!kPacked) { // the owner's unpacked records of the group (16 words: one line),
                             // every round re-loads the missing ones
        uint32_t const tag = sum_generation(c, stage);
        uint64_t const *rec = ll_record(c.arena, token, grp * (kScaleBlock / 2));
        uint64_t v[16];
#pragma unroll
        for (int k = 0; k < 8; ++k)
          ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
        bool ready = true;
#pragma unroll
        for (int k = 0; k < 16; ++k)
          ready = ready && uint32_t(v[k] >> 32) == tag;
        if (!ready) {
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            bool miss[8];
#pragma unroll
            for (int k = 0; k < 8; ++k)
              miss[k] = uint32_t(v[2 * k] >> 32) != tag || uint32_t(v[2 * k + 1] >> 32) != tag;
#pragma unroll
            for (int k = 0; k < 8; ++k)
              if (miss[k])
                ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
            ready = true;
#pragma unroll
            for (int k = 0; k < 16; ++k)
              ready = ready && uint32_t(v[k] >> 32) == tag;
          } while (!ready);
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          float2 const f = bf2x2(uint32_t(v[k]));
          a[2 * k] = f.x;
          a[2 * k + 1] = f.y;
        }
      } else {
        // the owner's packed TP quads of the group: tile g / 4, columns c0 .. c0 + 31 lie in quads
        // G0 = c0 / 15 .. G0 + 2 (12 words; the tile row's 9 quads are all written at every stage,
        // so all twelve words are awaited)
        int const c0 = kScaleBlock * (g & 3), q0 = c0 / 15;
        uint64_t const ptag = pack_tag(stage);
        uint64_t const *rec = tp_word(c.arena, token, c.warp, g >> 2, 4 * q0);
        uint64_t v[12];
#pragma unroll
        for (int k = 0; k < 12; ++k)
          v[k] = vnx[k];
        if (token + c.grid <
            tokens) { // the CTA's next token: its words in flight while this one is polled
          uint64_t const *rn = tp_word(c.arena, token + c.grid, c.warp, g >> 2, 4 * q0);
#pragma unroll
          for (int k = 0; k < 6; ++k)
            ld_ll2(rn + 2 * k, vnx[2 * k], vnx[2 * k + 1]);
        }
        bool ready = true;
#pragma unroll
        for (int k = 0; k < 12; ++k)
          ready = ready && (v[k] & kPackTagMask) == ptag;
        if (!ready) { // the owner's words of this call: every round re-loads all the missing pairs,
                      // then checks
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            bool miss[6];
#pragma unroll
            for (int k = 0; k < 6; ++k)
              miss[k] = (v[2 * k] & kPackTagMask) != ptag || (v[2 * k + 1] & kPackTagMask) != ptag;
#pragma unroll
            for (int k = 0; k < 6; ++k)
              if (miss[k])
                ld_ll2(rec + 2 * k, v[2 * k], v[2 * k + 1]);
            ready = true;
#pragma unroll
            for (int k = 0; k < 12; ++k)
              ready = ready && (v[k] & kPackTagMask) == ptag;
          } while (!ready);
        }
        int const phi = c0 - 15 * q0; // (0, 2, 4, 6 for groups 0 .. 3 of the tile)
        if (phi == 0)
          unpack_group<0>(v, a);
        else if (phi == 2)
          unpack_group<2>(v, a);
        else if (phi == 4)
          unpack_group<4>(v, a);
        else
          unpack_group<6>(v, a);
      }
      float res[32];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        uint32_t const rw[4] = {rraw[i].x, rraw[i].y, rraw[i].z, rraw[i].w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          float2 const f = bf2x2(rw[k]);
          res[8 * i + 2 * k] = f.x;
          res[8 * i + 2 * k + 1] = f.y;
        }
      }
#pragma unroll
      for (int k = 0; k < 16; ++k) {
        float2 const xv = f2_add(make_float2(a[2 * k], a[2 * k + 1]),
                                 make_float2(res[2 * k], res[2 * k + 1])); // + residual
        x[2 * k] = xv.x;
        x[2 * k + 1] = xv.y;
      }
      if (!output)
        store_bf16x32(res_full_row(c, token) + grp * kScaleBlock,
                      x);                       // the new residual (not after the final norm)
      if (kPacked && token + c.grid < tokens) { // the next token's residual into the slot (this
                                                // token's reads of it are consumed)
#pragma unroll
        for (int i = 0; i < 4; ++i)
          cp_async_16(
              rslot() + 16u * uint32_t(i),
              reinterpret_cast<uint4 const *>(res_full_row(c, token + c.grid) + grp * kScaleBlock) +
                  i);
        cp_async_commit();
      }
      part = ss32(x);
      // (the lane's TP records stay in L2 until a later stage's owners overwrite them: no drop, so
      // no write of this rank needs ordering before those remote stores)
    }
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      part += __shfl_xor_sync(0xffffffffu, part, mask);
    if (c.lane == 0)
      c.misc->red[c.warp] = part;
    consumer_sync();
    float total = 0.0f;
#pragma unroll
    for (int r = 0; r < kTp; ++r) // the eight ranks' sums of squares, in rank order
      total += c.misc->red[r];
    float const factor = rsqrtf(total / float(kHidden) + c.a.eps);
    float y[32];
    float amax = 0.0f;
    if (live)
      amax = norm_group_w(x, factor, wv, y);
    if (output) {
      if (live) {
        uint8_t *blk = c.arena + kOutBlocks;
#pragma unroll
        for (int i = 0; i < 4;
             ++i) // the 64-byte stage row of group grp (bf16 blocks: a stage is one group)
          *reinterpret_cast<uint4 *>(blk + act_data_off(kRowsCap, token, grp * 64 + 16 * i)) =
              make_uint4(pack_bf16(y[8 * i], y[8 * i + 1]), pack_bf16(y[8 * i + 2], y[8 * i + 3]),
                         pack_bf16(y[8 * i + 4], y[8 * i + 5]),
                         pack_bf16(y[8 * i + 6], y[8 * i + 7]));
      }
    } else {
      uint8_t *act = act_dist(c.arena, stage);
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      if (live) {
        uint32_t bq[8];
        quant_group(y, inv, bq);
        act_store_group(act, kRowsCap, token, grp, make_uint4(bq[0], bq[1], bq[2], bq[3]),
                        make_uint4(bq[4], bq[5], bq[6], bq[7]));
      }
      // the scale word of the stage (group / 2): bytes of groups 2 s, 2 s + 1
      uint32_t const other = __shfl_xor_sync(0xffffffffu, uint32_t(scale), 1);
      if (live && (g & 1) == 0)
        *reinterpret_cast<uint16_t *>(act + act_sf_off(kRowsCap, token, grp)) =
            uint16_t(uint32_t(scale) | (other << 8));
    }
    if (token + c.grid <
        tokens) // every warp read the token's sums of squares before the next token's (after the
                // CTA's last token the barrier before the release below orders them)
      consumer_sync();
  }
}

// The norm stage of every call (the TP-record hand-off): CTA c takes tokens c, c + grid, ..
//   Owner part (this rank's 896 columns): thread i < 126 = (own tile tt, pair jp: pair jp % 2 of
//     quad jp / 2) polls the eight senders' packed reduce-scatter pairs jp of tile tt, exchanges
//     the quad's spread bits with its partner lane (i ^ 1), adds its columns' values in rank order
//     (FP32), rounds once to BF16 (the all-reduce output) and writes its packed pair (the 4-bit
//     stage tag in each word) into every rank's TP record slot. Calls of fewer than kQuadMinTokens
//     rows use the seven-value pairs instead: thread i < 133 = (own tile tt, pair jp) adds its
//     pair's seven columns, with no exchange, and their row part reads the pairs with the unpacked
//     form's structure (norm_rows<false, true>). A word is accepted only with this TP sum's tag
//     (pack_tag): another stage's or an earlier call's word in a slot is never accepted. Both slots
//     serve every stage: the next stage's writers write them only after their own inputs needed
//     every reader of this stage done (row part of stage s -> stage-s activation -> the GEMM -> the
//     stage-(s + 1) reduce-scatter records -> its owner sums -> stage-(s + 1) TP records).
//   Row part (every column, on every rank), once every CTA of the rank finished the stage's o /
//     down pass: warp w takes the columns of rank w, lane g < 28 the group 28 w + g: it polls the
//     owner's packed quads of the group's 32 columns (the three quads of tile g / 4 from quad c0 /
//     15, c0 = the group's first column), unpacks them, adds the residual (and keeps the sum as the
//     new residual), the warp's xor tree gives rank w's sum of squares, the eight ranks' sums add
//     in rank order, then the norm and the MXFP8 (or final BF16) row into this rank's buffer. Every
//     expression (the sender-order FP32 sum and its BF16 rounding, the residual add, the per-rank
//     sum-of-squares tree, the rank-order total, rsqrt, the norm, scale and code expressions) is
//     the one of the owner norm.
//   Every CTA then arrives kTp times on this rank's stage counter (the per-call count stays kTp x
//     grid).
// `producer_done`: the stage's producing pass ran in the kernel before (this kernel's threads
// passed their grid dependency on it: every CTA's arrival on the stage-done counter, the residual's
// last write included, completed), so its counter wait is skipped. `kForm`: the record forms this
// call site can see (kAnyForm: the call's token count decides; kUnpackedForm / kPackedForm: a site
// placed by token count, see draft_layers.cu): the other form's owner and row parts are not
// compiled into that call site.
enum : int { kAnyForm = 0, kUnpackedForm = 1, kPackedForm = 2 };
// `kParts`: the parts of the stage this call site runs: the whole stage (kBothParts); only its
// owner part (kOwnerPart: the TP sums of the CTA's tokens into every rank's records, run by the
// stage's producing kernel right after its o / down pass, so the records travel while the kernel
// boundary passes); or only its row part (kRowPart: every rank's norm of the CTA's tokens from
// those records, the activation and its release, at the start of the consuming kernel, whose
// griddepcontrol.wait follows the producing kernel and with it the owner part's record stores). The
// owner part reads and writes only tagged records, so it needs neither the stage-done counter nor
// the kernel boundary; the row part keeps the boundary (producer_done). The same records, sums,
// tags and roundings in either placement.
enum : int { kBothParts = 0, kOwnerPart = 1, kRowPart = 2 };
template <int kForm = kAnyForm, int kParts = kBothParts>
__device__ void norm_stage_ll(Ctx &c, int stage, uint16_t const *w, bool producer_done = false) {
  static_assert(kParts == kBothParts || kForm == kUnpackedForm,
                "split stages: the unpacked records");
  int const tokens = c.misc->tokens;
  bool const output = stage == kSumStages - 1;
  bool const packed =
      kForm == kPackedForm ? true
      : kForm == kUnpackedForm
          ? false
          : tokens > kPackMinTokens; // packed words, else the unpacked records of the small regions
  if (c.cta < tokens) { // CTA-uniform; CTA c takes tokens c, c + grid, .. (the records' tag:
                        // pack_tag / sum_generation of the (call, stage))
    // every CTA of this rank read its operands of the stage's producing pass (the residual's last
    // writer and this activation buffer's earlier readers are done): awaited by the last consumer
    // thread (no owner columns in either record form) while the owner part runs (it reads and
    // writes only tagged records), then acquired by every thread with a load after the barrier that
    // ends the owner part. No fence follows the owner threads' remote record stores.
    if (kParts == kBothParts && !producer_done && c.tid == kConsumerThreads - 1)
      wait_count(counter(c.arena, kCntLlDone + stage), c.epoch * uint32_t(c.grid));
    // Owner part: packed pair wi = (own tile tt, pair jp) of the token, thread wi: the eight
    // senders' pair jp of tile tt (half of quad jp / 2), its columns added in sender order (FP32),
    // rounded once to BF16, as one packed TP pair (16 bytes) into every rank's slot (the last
    // consumer thread awaits the counter and owns no pair).
    static_assert(kOwnTiles * kTileWordPairs < kConsumerThreads &&
                      kOwnTiles * kTileWordPairs7 < kConsumerThreads - 1,
                  "one owner word pair per thread");
    // (calls of at most kPackMinTokens rows: unpacked records; thread i < 224 takes columns 4 i ..
    // 4 i + 3: the eight senders' two words each, added in sender order (FP32), rounded once to
    // BF16, as two words into every rank's slot)
    static_assert(kOwnCols / 4 < kConsumerThreads, "four owner columns per thread");
    if (kParts == kRowPart) {
      // (the owner part ran at the end of the producing kernel)
    } else if (!packed) {
      uint32_t const tag = sum_generation(c, stage); // the (call, stage) of an unpacked record
      for (int token = c.cta; token < tokens; token += c.grid)
        if (c.tid < kOwnCols / 4) {
          int const col = 4 * c.tid, tt = col / kTileRows, r = col % kTileRows;
          uint64_t const rtag = rs_tag(tag);
          uint64_t rec[kTp][2]; // columns r, r + 1 | r + 2, r + 3 of sender s
#pragma unroll
          for (int s = 0; s < kTp; ++s)
            ld_ll2(rs_record(c.arena, s, tt, token, r / 2), rec[s][0], rec[s][1]);
          bool ready = true;
#pragma unroll
          for (int s = 0; s < kTp; ++s)
            ready = ready && (rec[s][0] & 0xffffffff00000000ull) == rtag &&
                    (rec[s][1] & 0xffffffff00000000ull) == rtag;
          if (!ready) { // this call's partials of the stage: every round re-loads all the missing
                        // senders' words, then checks
            unsigned long long const start = globaltimer();
            do {
              check_deadline(start);
              bool miss[kTp];
#pragma unroll
              for (int s = 0; s < kTp; ++s)
                miss[s] = (rec[s][0] & 0xffffffff00000000ull) != rtag ||
                          (rec[s][1] & 0xffffffff00000000ull) != rtag;
#pragma unroll
              for (int s = 0; s < kTp; ++s)
                if (miss[s])
                  ld_ll2(rs_record(c.arena, s, tt, token, r / 2), rec[s][0], rec[s][1]);
              ready = true;
#pragma unroll
              for (int s = 0; s < kTp; ++s)
                ready = ready && (rec[s][0] & 0xffffffff00000000ull) == rtag &&
                        (rec[s][1] & 0xffffffff00000000ull) == rtag;
            } while (!ready);
          }
          float2 s0 = bf2x2(uint32_t(rec[0][0])), s1 = bf2x2(uint32_t(rec[0][1]));
#pragma unroll
          for (int s = 1; s < kTp; ++s) { // sender order
            s0 = f2_add(s0, bf2x2(uint32_t(rec[s][0])));
            s1 = f2_add(s1, bf2x2(uint32_t(rec[s][1])));
          }
          uint64_t const w0 = (uint64_t(tag) << 32) | f2bf2(s0.x, s0.y),
                         w1 = (uint64_t(tag) << 32) | f2bf2(s1.x, s1.y);
          int const pair = (kOwnCols * c.a.rank + col) / 2;
#pragma unroll
          for (int r8 = 0; r8 < kTp; ++r8)
            st_ll2(ll_record(c.a.arena[r8], token, pair), w0, w1);
        }
    } else if (tokens < kQuadMinTokens) { // seven-value pairs: thread i < 133 = (own tile tt, pair
                                          // jp), no cross-lane exchange
      if (c.tid < kOwnTiles * kTileWordPairs7) {
        int const tt = c.tid / kTileWordPairs7, jp = c.tid % kTileWordPairs7;
        uint64_t const ptag = pack_tag(stage);
        for (int token = c.cta; token < tokens;
             token += c.grid) { // (fewer rows than kQuadMinTokens: one token per CTA on a grid
                                // of at least 148 CTAs, else tokens c, c + grid, ..)
          uint64_t rec[kTp][2];
#pragma unroll
          for (int s = 0; s < kTp; ++s)
            ld_ll2(rs_word(c.arena, tokens, s, tt, token, 2 * jp), rec[s][0], rec[s][1]);
          bool ready = true;
#pragma unroll
          for (int s = 0; s < kTp; ++s)
            ready =
                ready && (rec[s][0] & kPackTagMask) == ptag && (rec[s][1] & kPackTagMask) == ptag;
          if (!ready) { // this call's partials of the stage: every round re-loads all the missing
                        // senders' words, then checks
            unsigned long long const start = globaltimer();
            do {
              check_deadline(start);
              bool miss[kTp];
#pragma unroll
              for (int s = 0; s < kTp; ++s)
                miss[s] = (rec[s][0] & kPackTagMask) != ptag || (rec[s][1] & kPackTagMask) != ptag;
#pragma unroll
              for (int s = 0; s < kTp; ++s)
                if (miss[s])
                  ld_ll2(rs_word(c.arena, tokens, s, tt, token, 2 * jp), rec[s][0], rec[s][1]);
              ready = true;
#pragma unroll
              for (int s = 0; s < kTp; ++s)
                ready = ready && (rec[s][0] & kPackTagMask) == ptag &&
                        (rec[s][1] & kPackTagMask) == ptag;
            } while (!ready);
          }
          // the pair's seven columns: the senders' values added in sender order (FP32), each sum
          // rounded once to BF16
          uint32_t sum[7];
#pragma unroll
          for (int i = 0; i < 7; ++i) {
            float x = pair7_value(rec[0][0], rec[0][1], i);
#pragma unroll
            for (int s = 1; s < kTp; ++s) // sender order
              x = __fadd_rn(x, pair7_value(rec[s][0], rec[s][1], i));
            sum[i] = uint32_t(f2bf(x));
          }
          uint64_t word[2];
          pack_pair7(ptag, sum, word[0], word[1]);
#pragma unroll
          for (int r8 = 0; r8 < kTp; ++r8)
            st_ll2(tp_word7(c.a.arena[r8], token, c.a.rank, tt, 2 * jp), word[0], word[1]);
        }
      }
    } else if (c.tid < 128) { // (warps 0 .. 3: a quad's two pairs on lanes 2 i, 2 i + 1, which
                              // exchange their halves of s)
      // (a CTA's tokens c, c + grid, ..: the next token's words are loaded before this token's are
      // polled and published, so their round trip overlaps this token's)
      bool const own =
          c.tid <
          kOwnTiles *
              kTileWordPairs; // (lanes 126, 127 hold no pair: they take part in the shuffles only)
      int const tt = c.tid / kTileWordPairs, jp = c.tid % kTileWordPairs,
                h = jp & 1; // pair h of quad jp / 2 of own tile tt
      uint64_t const ptag = pack_tag(stage);
      uint64_t nxt[kTp][2] = {};
      if (own) {
#pragma unroll
        for (int s = 0; s < kTp; ++s)
          ld_ll2(rs_word(c.arena, tokens, s, tt, c.cta, 2 * jp), nxt[s][0], nxt[s][1]);
      }
      for (int token = c.cta; token < tokens; token += c.grid) {
        uint64_t rec[kTp][2];
#pragma unroll
        for (int s = 0; s < kTp; ++s) {
          rec[s][0] = own ? nxt[s][0] : ptag;
          rec[s][1] = own ? nxt[s][1] : ptag;
        }
        if (own && token + c.grid < tokens) {
#pragma unroll
          for (int s = 0; s < kTp; ++s)
            ld_ll2(rs_word(c.arena, tokens, s, tt, token + c.grid, 2 * jp), nxt[s][0], nxt[s][1]);
        }
        bool ready = true;
#pragma unroll
        for (int s = 0; s < kTp; ++s)
          ready = ready && (rec[s][0] & kPackTagMask) == ptag && (rec[s][1] & kPackTagMask) == ptag;
        if (!ready) { // this call's partials of the stage: every round re-loads all the missing
                      // senders' words, then checks
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            bool miss[kTp];
#pragma unroll
            for (int s = 0; s < kTp; ++s)
              miss[s] = (rec[s][0] & kPackTagMask) != ptag || (rec[s][1] & kPackTagMask) != ptag;
#pragma unroll
            for (int s = 0; s < kTp; ++s)
              if (miss[s])
                ld_ll2(rs_word(c.arena, tokens, s, tt, token, 2 * jp), rec[s][0], rec[s][1]);
            ready = true;
#pragma unroll
            for (int s = 0; s < kTp; ++s)
              ready =
                  ready && (rec[s][0] & kPackTagMask) == ptag && (rec[s][1] & kPackTagMask) == ptag;
          } while (!ready);
        }
        // (the senders' words stay in L2 until the next stage's senders overwrite them: no drop, so
        // the TP words below are plain relaxed stores with nothing of this thread's to order before
        // them) every sender's s of the quad: this pair's 24 bits and the partner lane's (its pair
        // 1 - h), exchanged by a shuffle (both lanes awaited their own pairs above, so every s
        // below is of this call's stage)
        uint64_t sq[kTp];
#pragma unroll
        for (int s = 0; s < kTp; ++s) {
          uint32_t const mine = quad_pair_sp(rec[s][0], rec[s][1]);
          uint32_t const other = __shfl_xor_sync(0xffffffffu, mine, 1);
          sq[s] = h == 0 ? (uint64_t(mine) | (uint64_t(other) << 24))
                         : (uint64_t(other) | (uint64_t(mine) << 24));
        }
        // the pair's columns: the senders' values added in sender order (FP32), each sum rounded
        // once to BF16 (the six main columns 6 h .., and v12, v13 (h = 0) or v13, v14 (h = 1) for
        // the pair's bits of the summed s)
        uint32_t m[6];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
          float x = quad_pair_main(rec[0][0], rec[0][1], i);
#pragma unroll
          for (int s = 1; s < kTp; ++s) // sender order
            x = __fadd_rn(x, quad_pair_main(rec[s][0], rec[s][1], i));
          m[i] = uint32_t(f2bf(x));
        }
        uint32_t sv[2]; // values 12 + h, 13 + h of the quad
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          float x = bf2f(uint16_t(sq[0] >> (16 * (h + e))));
#pragma unroll
          for (int s = 1; s < kTp; ++s) // sender order
            x = __fadd_rn(x, bf2f(uint16_t(sq[s] >> (16 * (h + e)))));
          sv[e] = uint32_t(f2bf(x));
        }
        uint32_t const sp =
            h == 0 ? (sv[0] | ((sv[1] & 0xffu) << 16)) : ((sv[0] >> 8) | (sv[1] << 8));
        uint64_t word[2];
        pack_quad_pair(ptag, m, sp, word[0], word[1]);
        if (own) {
#pragma unroll
          for (int r8 = 0; r8 < kTp; ++r8)
            st_ll2(tp_word(c.a.arena[r8], token, c.a.rank, tt, 2 * jp), word[0], word[1]);
        }
      }
    }
    if constexpr (kParts != kOwnerPart) {
      consumer_sync();    // (and the counter reached the call's target)
      if (!producer_done) // every thread acquires behind the last thread's read of the arrivals and
                          // the barrier
        fence_acquire_gpu();
      if (packed &&
          tokens < kQuadMinTokens) // (the record forms' row parts: separate instantiations)
        norm_rows<false, true>(c, stage, tokens, w, output);
      else if (packed)
        norm_rows<true>(c, stage, tokens, w, output);
      else
        norm_rows<false>(c, stage, tokens, w, output);
    }
  }
  if constexpr (kParts == kOwnerPart)
    return; // (no row part here: the consuming kernel's row part writes the rows and arrives on the
            // stage counter)
  fence_proxy_async_global_only(); // the rows, then the release: the GEMM's bulk copies read them
  consumer_sync();
  // the release (cumulative over the barrier) by the last consumer thread, which stores no remote
  // record in the stage (the owner threads are 0 .. 223); the reduce-scatter records it may have
  // written in this kernel's o / down finalize precede the release in program order and are ordered
  // by it too (it may wait for them; nothing reads them through it)
  if (c.tid == kConsumerThreads - 1)
    red_add_release_gpu(counter(c.arena, kCntAct + stage), uint32_t(kTp));
}

// The norm stage of a layer kernel (stage > 0): every call hands its TP sums over as records
// (norm_stage_ll); the stage's activation (or the final rows) is complete on a rank once its
// counter saw every CTA's arrivals (the GEMM's activation stream waits for it before reading the B
// operand).
template <int kForm = kAnyForm, int kParts = kBothParts>
__device__ void norm_stage_tp(Ctx &c, int stage, uint16_t const *w, bool producer_done = false) {
  norm_stage_ll<kForm, kParts>(c, stage, w, producer_done);
}

} // namespace
} // namespace dspark_draft
