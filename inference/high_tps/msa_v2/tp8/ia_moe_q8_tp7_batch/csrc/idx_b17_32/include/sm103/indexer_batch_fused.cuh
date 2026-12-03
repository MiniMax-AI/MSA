#pragma once
// Fused token units of short calls (policy::kFusedUnits, indexer_batch_shape.cuh
// BatchShape::fused): in a call whose every request has all eight tokens on the small select path
// (128 < C <= 256 blocks: request_fused), the shape's SCORE and TOPK tables are empty (score_units
// = topk_units = 0, so the SCORE pipeline and the TOPK claims stay idle) and token f is fused unit
// f (f < N; claimed by a CTA); with N > kGrid unit f is a token pair (fused_unit_run_pair). A fused
// unit scores every key of its request against its token and selects from shared memory, so the
// token's keys and ids do not pass through a SCORE ticket, a TOPK claim and a re-read of the key
// rows:
//   loader (producer warp 0 lane 0, fused_produce inside the out-of-line fused_loader): the
//     request's key pages into the ring region (free once the CTA's PROJ unit is consumed: go[0])
//     on the SCORE pipeline's full[0] -- rows of earlier calls by bulk copies without an acquire;
//     the page holding the block this step completes (its keys stored by the request's K item)
//     after the stamp_k acquire and fence.proxy.async.global -- then, after the request's Q ticket
//     holds its 16 heads (relaxed polls, fence.acquire.gpu) and fence.proxy.async.global, the Q
//     image on full[1] (both mbarriers belong to the SCORE pipeline, which takes no stage in such a
//     call);
//   consumers (fused_unit_run inside the out-of-line body::fused_tail): the key rows into the
//     tensor-memory A tiles (one per 128-key half) and their scales (fused_stage_keys), the token's
//     Q rows' scales; one consumer barrier; consumer warp 0 (converged, one elect.sync lane per
//     instruction) issues per half two tcgen05.mma.kind::mxf4nvf4.block16 (A: 128 key rows from
//     tensor memory, B: the Q image's rows 16 t0 .. 16 t0 + 15, N = 16, K = 64 each) and one commit
//     on the SCORE MMA mbarrier; the readout: per half the head maximum (tcgen05.ld.red.max over
//     the token's 16 columns), the mask of blocks at or beyond the token's current block, the
//     centroid maximum, the softmax scale and the descending key (forced blocks of an unforced
//     selection: the top key) -- readout_km's arithmetic -- into the token's key row (global) and
//     its shared row; then the small select of the shared row (topk_select_small's arithmetic) and
//     the publication (topk_publish: the same record lanes, ACK waits and records).
// Fused units are claimed, never assigned to a CTA: the loader of every CTA of a fused call takes
// fused units with atomicAdd on the call's SCORE claim word (unused by such a call, which has no
// SCORE unit; reset with the claim set by the call's last CTA, cta_exit) until a claim returns a
// position >= fused_units(N) (fused_loader); each claimed unit is announced to the consumers on
// full[0] (stage header 0 = the unit, or -1: no further unit) and released by them on empty[0]
// after its MMAs; the consumers run the announced units one after the other (indexer_batch_body.cuh
// fused_tail). So a unit of a CTA that has not arrived is taken by a resident CTA. Below, "the CTA
// of fused unit f" is the CTA that claimed f. Every fused call runs the head-major QKFIN items.
// indexer_batch_body.cuh includes this header ahead of the kernel body: fused_produce is inlined
// into fused_loader, fused_unit_run (with fused_stage_keys) into fused_tail -- no call into
// out-of-line code on the unit's path (code first run once per call is a fresh instruction-fetch
// chain behind the L2-cold start).
#include "indexer_batch_score.cuh"
#include "indexer_batch_topk.cuh"

namespace m3idxb {
namespace fused {

using score::kRowsPerBlock;
using score::kTileKeys;

constexpr unsigned kFull = 0xffffffffu;
constexpr int kFMaxBlocks = kSmallMaxBlocks;           // a fused request: at most 256 blocks
constexpr int kFMaxKeys = kIdxCentroids * kFMaxBlocks; // 1024 key rows
constexpr int kFMaxHalves = kFMaxKeys / kTileKeys;     // 8 pages of 128 key rows
static_assert(kFMaxHalves == 8 && kRowsPerBlock == kIdxCentroids,
              "a fused request: at most eight 128-key pages");
static_assert(m3batch::blocks_of(kSmallMaxBlocks *kBlockTokens - kTokensPerRequest) == kFMaxBlocks,
              "a request whose last token sees at most 256 blocks has at most 256 blocks");
// Ring region (the PROJ ring's bytes, free after go[0]; no SCORE stage in a fused call)
constexpr uint32_t kFCodeOff = 0;                           // [1024 rows][64 B] key codes
constexpr uint32_t kFScaleOff = kFCodeOff + kFMaxKeys * 64; // [1024 rows][8 B] key scales
constexpr uint32_t kFQOff = kFScaleOff + kFMaxKeys * 8;     // the request's Q image
constexpr uint32_t kFEnd = kFQOff + kQImageBytes;
static_assert(kFQOff % 1024u == 0u && kFEnd <= m3ia::kRingBytes,
              "the fused unit's keys and Q image fit the ring region");
// Op scratch: the unit's token row (u32 [256]) above the key area's first 16 KiB (whose first bytes
// hold the publication words, topk_publish) and below TOPK's histograms, ids and misc words
constexpr uint32_t kFRowOff = 32u * 1024u;
static_assert(kFRowOff >= topk::kKeysOff + 2u * topk::kPairScratchBytes &&
                  kFRowOff + kFMaxBlocks * 4u <= topk::kHistOff,
              "the fused row lies between the publication words and TOPK's select words");
// Tensor memory (the CTA's 512 columns; PROJ's columns are released before the index tail)
constexpr uint32_t kFD = 0;    // D of half h: columns 32 h .. 32 h + 16 n - 1 (token g at + 16 g)
constexpr uint32_t kFA = 256;  // A tile of half h: 16 columns at kFA + 16 h (K step ks at + 8 ks)
constexpr uint32_t kFSA = 384; // key scales of K step ks: key row 32 k + lane at kFSA + 32 ks + k
constexpr uint32_t kFSB = 448; // the unit's Q rows' scales of K step ks at kFSB + 4 ks (lane = row)
static_assert(kFD + 32u * kFMaxHalves <= kFA && kFA + 16u * kFMaxHalves <= kFSA &&
                  kFSA + 2u * (kFMaxKeys / 32) <= kFSB && kFSB + 8u <= score::kTmemCols,
              "the fused unit's tensor memory");

// policy::kFusedPairs: a call of N > kGrid tokens (fused_pair) runs fused pair units -- tokens t0,
// t0 + 1 of a request (t0 even), N / 2 <= kGrid units -- fused_unit_run_pair below
static_assert(
    policy::kFusedPairs && 2u * kIdxHeads <= 32u && kFRowOff >= 2u * topk::kPairScratchBytes,
    "a fused pair unit's two tokens: D columns 32 h + 16 g of half h, the paired select's "
    "group scratch below the fused row");
struct FusedUnit {
  int request, t0; // token t0 of the request
};
__host__ __device__ inline FusedUnit fused_unit_of(const BatchShape &s, int f) {
  if (fused_pair(s.n_tokens))
    return FusedUnit{f / (kTokensPerRequest / 2), 2 * (f % (kTokensPerRequest / 2))};
  return FusedUnit{f / kTokensPerRequest, f % kTokensPerRequest};
}

// Producer warp 0, lane 0 of the CTA of fused unit f: the request's key pages, then its Q image
// (full[0] / full[1] armed once per claimed unit; the caller, fused_loader, has seen the previous
// unit's release on empty[0], so both barriers' previous phases are complete and consumed).
__device__ __forceinline__ void fused_produce(const score::ScoreArgs &a, const BatchShape &s,
                                              const score::ScoreCta &c, int f, bool ring_busy) {
  const FusedUnit fu = fused_unit_of(s, f);
  const int b = fu.request, past = s.past[b];
  const int keys = request_score_keys(past);
  const int npg = (keys + kTileKeys - 1) / kTileKeys;
  // the pages' block-table words (host-written before the launch), in one round trip
  const int32_t *bt = a.block_tables + size_t(s.rid[b]) * a.table_pitch;
  int slot[kFMaxHalves];
#pragma unroll
  for (int p = 0; p < kFMaxHalves; ++p)
    slot[p] = p < npg ? __ldcg(bt + p) : 0;
  // the page of the block this step completes (stored by the request's K item: stamp_k)
  const int cpage = lnum_pool_completes_block(past, kTokensPerRequest)
                        ? kRowsPerBlock * (past / kBlockTokens) / kTileKeys
                        : -1;
  const uint64_t evict_first = m3idx::l2_evict_first();
  if (ring_busy)
    m3idx::mbar_wait(c.go_s, 0u); // the PROJ ring's bytes are free
  // full[0]: the pages of earlier calls; full[2]: the page of the completed block (behind
  // stamp_k), or a plain arrival when the step completes no block -- one phase of each per unit
  const uint32_t kbar = c.full_s, qbar = c.full_s + 8u, cbar = c.full_s + 16u;
  const int ckeys = cpage >= 0 ? imin(kTileKeys, keys - kTileKeys * cpage) : 0;
  m3idx::mbar_arrive_expect_tx(kbar, uint32_t(keys - ckeys) * 72u);
  const auto page = [&](int p, int sl) {
    const int n = imin(kTileKeys, keys - kTileKeys * p);
    const size_t row0 = size_t(sl) * kTileKeys;
    m3idx::bulk_g2s_hint(c.pipe_s + kFCodeOff + uint32_t(p * kTileKeys) * 64u,
                         a.pool_ki + row0 * 64, uint32_t(n) * 64u, kbar, evict_first);
    m3idx::bulk_g2s_hint(c.pipe_s + kFScaleOff + uint32_t(p * kTileKeys) * 8u,
                         a.pool_ki_scales + row0 * 8, uint32_t(n) * 8u, kbar, evict_first);
  };
  // rows of earlier calls (complete and visible at this call's start: no acquire); one rolled loop,
  // the page's slot picked from the register array by selects (the loader runs this code once per
  // CTA, cold: one copy of the issue code instead of eight)
#pragma unroll 1
  for (int p = 0; p < npg; ++p)
    if (p != cpage)
      page(p, score::pick_int(slot, p));
  if (cpage >= 0) {
    score::wait_stamp(a.stamp_k + b, a.epoch);
    asm volatile("fence.proxy.async.global;" ::: "memory");
    m3idx::mbar_arrive_expect_tx(cbar, uint32_t(ckeys) * 72u);
    const int sl = score::pick_int(slot, cpage);
    const size_t row0 = size_t(sl) * kTileKeys;
    m3idx::bulk_g2s_hint(c.pipe_s + kFCodeOff + uint32_t(cpage * kTileKeys) * 64u,
                         a.pool_ki + row0 * 64, uint32_t(ckeys) * 64u, cbar, evict_first);
    m3idx::bulk_g2s_hint(c.pipe_s + kFScaleOff + uint32_t(cpage * kTileKeys) * 8u,
                         a.pool_ki_scales + row0 * 8, uint32_t(ckeys) * 8u, cbar, evict_first);
  } else {
    m3idx::mbar_arrive(cbar);
  }
  // the Q image once its sixteen heads are stored
  score::wait_count(a.ticket_q + b, uint32_t(kIdxHeads));
  asm volatile("fence.proxy.async.global;" ::: "memory");
  m3idx::mbar_arrive_expect_tx(qbar, kQImageBytes);
  m3idx::bulk_g2s(c.pipe_s + kFQOff, a.q_images + size_t(b) * kQImageBytes, kQImageBytes, qbar);
}

// Producer warp 0, lane 0 of every CTA of a fused call: the fused units it claims. Claims:
// atomicAdd on the call's SCORE claim word a.claim (no SCORE unit in a fused call;
// zero at the call's start, reset by the call's last CTA with the claim set), each behind the
// claimable test (a relaxed read below N: a unit is left; every fused unit is claimable from the
// call's start, its waits -- the request's stamp_k and Q ticket in fused_produce -- targeting
// earlier phases of the call), until a claim returns a position >= fused_units(N) or the test
// fails. Unit k of the CTA is announced on full[0] phase k: stage header 0 holds the unit (written
// before the arrival that opens the phase, read by the consumers after their one wait of the phase,
// in fused_tail), or -1 with a plain arrival when the CTA's claims are done. Before announcing a
// unit k >= 1 the loader waits empty[0] phase k - 1 (the consumers released unit k - 1: its header
// word read, its ring bytes and barriers consumed); before the -1 after one unit (k = 1) it waits
// only go[2], which the consumers arrive on (consumer thread 0, behind a consumer barrier) once
// every consumer waited phase 0 of full[0] and read header 0 -- their only wait of that phase, so
// phase 1 completing at once lags no waiter -- and before a -1 after k >= 2 units empty[0] phase k
// - 1. The loader's claims all precede producer barrier 2 and so the CTA's exit arrival (cta_exit).
// A CTA without a PROJ unit (its first QKFIN items are the K items, behind the K tile's splits) or
// of index >= N (claim_late: the CTAs that launch last; with every CTA resident the CTAs below N
// take the N units) takes its first claim once its consumers are past their QKFIN items (go[1],
// arrived by fused_tail); any unit left then is still claimed by it, and every loader keeps
// claiming after its unit, so a unit of a CTA that has not arrived is absorbed (a protocol event,
// not a delay).
__device__ __noinline__ void fused_loader(const score::ScoreArgs &a, const BatchShape &s,
                                          const score::ScoreCta &c, bool ring_busy,
                                          bool claim_late) {
  const int nu = fused_units(s.n_tokens);
  if (claim_late)
    m3idx::mbar_wait(c.go_s + 8u, 0u); // the consumers left their QKFIN items (fused_tail)
  // a claim: the claimable test first (a relaxed read of the claim word: a unit is left while it
  // is below N; every fused unit is claimable from the call's start -- its waits target earlier
  // phases), then the atomicAdd only when it passes (as the ready queue's head < tail test)
  const auto claim = [&]() -> int {
    return int(m3idx::ld_relaxed_gpu(a.claim)) < nu ? int(atomicAdd(a.claim, 1u)) : nu;
  };
  int f = claim();
#pragma unroll 1
  for (uint32_t k = 0u;; ++k) {
    if (f >= nu) {
      // the -1 announcement: after unit 0 only its consumption (go[2]: every consumer waited phase
      // 0 of full[0] and read header 0, behind a consumer barrier), else unit k - 1's release
      if (k == 1u)
        m3idx::mbar_wait(c.go_s + 16u, 0u);
      else if (k > 1u)
        m3idx::mbar_wait(c.empty_s, (k & 1u) ^ 1u);
      c.hdr[0] = make_int4(-1, 0, 0, 0);
      m3idx::mbar_arrive(c.full_s); // no unit k: phase k of full[0] completes at once
      return;
    }
    if (k != 0u)
      m3idx::mbar_wait(c.empty_s, (k & 1u) ^ 1u); // unit k - 1 released (phase k - 1 of empty[0])
    c.hdr[0] = make_int4(f, 0, 0, 0);
    fused_produce(a, s, c, f, ring_busy && k == 0u); // arms full[0] (keys) and full[1] (Q image)
    f = claim(); // the next claim, its round trips overlapping unit k
  }
}

// All 256 consumer threads: topk_select_small's select of the token's row from its shared row
// (thread i holds key i); the ids land at scratch + kIdsOff.
__device__ __forceinline__ void fused_select_small(const uint32_t *row, int count, int fb, int fe,
                                                   uint8_t *scratch, int tid, int lane, int warp) {
  using namespace topk;
  int *ids = reinterpret_cast<int *>(scratch + kIdsOff);
  int *wc = reinterpret_cast<int *>(scratch + kMiscOff);    // [2][kConsumerWarps]
  int *hist = reinterpret_cast<int *>(scratch + kWHistOff); // [4 levels][256 digits]
  const ForcePlan fp = force_plan(count, fb, fe);
  const int needed = fp.rank;
  const bool in = tid < count;
  const uint32_t key = in ? row[tid] : 0u;
  const bool member = in && radix_member(tid, fp);
#pragma unroll
  for (int l = 0; l < 4; ++l)
    hist[256 * l + tid] = 0;
  consumer_sync();
  uint32_t prefix = 0u;
  int shift = 0;
  int left = needed;
  bool in_bucket = member;
  if (needed > 0) {
#pragma unroll 1
    for (int l = 0; l < 4; ++l) {
      const int sh = 24 - 8 * l;
      int *h = hist + 256 * l;
      if (in_bucket)
        atomicAdd(h + int((key >> sh) & 255u), 1);
      consumer_sync();
      int d, rr, pop;
      small_digit_select(h, left, d, rr, pop, lane);
      prefix = (prefix << 8) | uint32_t(d);
      shift = sh;
      in_bucket = in_bucket && ((key >> sh) & 255u) == uint32_t(d);
      left = rr;
      if (rr == pop)
        break;
    }
  }
  const bool above = needed > 0 && member && (key >> shift) > prefix;
  const bool eq = needed > 0 && in_bucket;
  const bool sure = (in && !fp.select_forced && forced_id(tid, fp)) || above;
  const unsigned lt = (1u << lane) - 1u;
  const unsigned ms = __ballot_sync(kFull, sure);
  const unsigned me = __ballot_sync(kFull, eq);
  if (lane == 0) {
    wc[warp] = __popc(ms);
    wc[kConsumerWarps + warp] = __popc(me);
  }
  consumer_sync();
  int s_lo = __popc(ms & lt), e_lo = __popc(me & lt);
#pragma unroll
  for (int w = 0; w < kConsumerWarps; ++w) {
    s_lo += w < warp ? wc[w] : 0;
    e_lo += w < warp ? wc[kConsumerWarps + w] : 0;
  }
  if (sure || (eq && e_lo < left)) {
    const int pos = s_lo + imin(e_lo, left);
    if (pos < kTopK)
      ids[pos] = tid;
  }
  consumer_sync();
}

// (1) of a fused unit (all 256 consumer threads of the CTA of fused unit f): the key rows of halves
// hs, hs + 2, .. (lane quadrant q: row 128 h + 32 q + lane; its 64 code bytes by four 16-B shared
// loads, stage_keys_tmem's bank rotation) into the A tiles, and the key scales of K step hs (every
// row: column k holds rows 32 k + lane) in quadrant q, once the loader's key pages landed
// (full[0]). Run by fused_unit_run (after the CTA's PROJ unit: the unit's tensor memory, kFA ..
// kFSB, holds none of PROJ's scale banks once the PROJ MMAs completed). Its tcgen05.st are
// retired by fused_unit_run's tcgen05.wait::st before the barrier the MMA issuer waits.
__device__ __forceinline__ void fused_stage_keys(const BatchShape &s, const score::ScoreCta &c,
                                                 int f, int tid, uint32_t par, uint32_t cpar) {
  const int lane = tid & 31, warp = tid >> 5, q = warp & 3, hs = warp >> 2;
  const FusedUnit fu = fused_unit_of(s, f);
  const int past = s.past[fu.request];
  const int keys = request_score_keys(past);
  const int nh = (keys + kTileKeys - 1) / kTileKeys; // 128-key halves (pages)
  // the page of the block this step completes (fused_produce: on full[2]); -1: none
  const int cpage = lnum_pool_completes_block(past, kTokensPerRequest)
                        ? kRowsPerBlock * (past / kBlockTokens) / kTileKeys
                        : -1;
  const uint32_t tmem = c.tmem, lq = (uint32_t(q) * 32u) << 16;
  const uint32_t base = c.pipe_s;
  // par < 2: wait phase par of full[0]; fused_unit_run passes 2: a claimed unit's consumers waited
  // its phase k in fused_tail already (no second wait, so their one wait of the phase precedes
  // go[2], fused_loader)
  if (par < 2u)
    m3idx::mbar_wait(c.full_s, par);
  const int rot = (lane >> 1) & 3;
  // the thread's key row of half h into the tensor-memory A tile of h
  const auto stage_half = [&](int h) {
    const uint32_t row = uint32_t(kTileKeys * h + 32 * q + lane);
    uint4 ch[4];
#pragma unroll
    for (int cc = 0; cc < 4; ++cc)
      ch[cc] = m3idx::lds_128(base + kFCodeOff + row * 64u + uint32_t((cc + rot) & 3) * 16u);
    uint32_t aw[16];
    score::unrotate_chunks(ch, rot, aw); // branch-free
    score::tmem_st16(tmem + lq + kFA + 16u * uint32_t(h), aw);
  };
  // the key scales of rows 256 k8 .. 256 k8 + 255 (halves 2 k8 and 2 k8 + 1), K step hs
  const auto stage_scales = [&](int k8) {
    uint32_t v[8];
#pragma unroll
    for (int j = 0; j < 8; ++j)
      v[j] = m3idx::lds_u32(base + kFScaleOff + uint32_t(32 * (8 * k8 + j) + lane) * 8u +
                            4u * uint32_t(hs));
    score::tmem_st_scales<8, false>(tmem + lq + kFSA + 32u * uint32_t(hs) + 8u * uint32_t(k8), v);
  };
  // first every page of earlier calls (full[0], waited above or in fused_tail) ...
#pragma unroll 1
  for (int i = 0; i < kFMaxHalves / 2; ++i) {
    const int h = hs + 2 * i;
    if (h < nh && h != cpage)
      stage_half(h);
  }
#pragma unroll 1
  for (int k8 = 0; k8 < kFMaxKeys / 32 / 8; ++k8)
    if (8 * k8 < 4 * nh && k8 != (cpage >> 1))
      stage_scales(k8);
  // ... then the completed block's page (full[2], phase cpar: the loader's copy behind stamp_k, or
  // its plain arrival when the step completes no block) and the scale group that holds it
  m3idx::mbar_wait(c.full_s + 16u, cpar);
  if (cpage >= 0) {
    if ((cpage & 1) == hs)
      stage_half(cpage);
    stage_scales(cpage >> 1);
  }
}

// All 256 consumer threads of the CTA of fused unit f, its k-th claimed unit (after its QKFIN
// items; the loader feeds full[0] / full[1], phase k): the unit's SCORE of every key of its
// request, then its select and publication. Consumer thread 0 releases the unit's ring bytes (key
// pages and Q image slot) on empty[0] once its MMAs completed. Inlined into fused_tail.
__device__ __forceinline__ void fused_unit_run(const topk::TopkArgs &ta, const score::ScoreArgs &sa,
                                               const BatchShape &s, const score::ScoreCta &c,
                                               uint8_t *dyn, int f, uint32_t k, int tid) {
  const uint32_t par = k & 1u;
  const int lane = tid & 31, warp = tid >> 5, q = warp & 3, hs = warp >> 2;
  const FusedUnit fu = fused_unit_of(s, f);
  const int b = fu.request, past = s.past[b], t0 = fu.t0;
  const int keys = request_score_keys(past);
  const int nh = (keys + kTileKeys - 1) / kTileKeys; // 128-key halves (pages)
  const uint32_t tmem = c.tmem, lq = (uint32_t(q) * 32u) << 16;
  const uint32_t base = c.pipe_s;
  // the publication's ACKs: read now by the record lanes (relaxed, in flight during the unit),
  // waited before the records
  const uint32_t ack = topk::topk_rec_ack_read(ta, tid - topk::kRecTid0);
  // (1) the key rows and scales into tensor memory (fused_stage_keys)
  fused_stage_keys(s, c, f, tid, 2u, par); // full[0] phase k: waited by fused_tail
  // (2) the token's Q rows' scales of K step hs (lane l < 16: row 16 t0 + l) in quadrant q: the Q
  // image the loader copied (full[1])
  m3idx::mbar_wait(c.full_s + 8u, par);
  {
    const uint32_t v[1] = {lane < kIdxHeads
                               ? m3idx::lds_u32(base + kFQOff + score::kQImgScaleOff +
                                                uint32_t(16 * t0 + lane) * 8u + 4u * uint32_t(hs))
                               : 0u};
    score::tmem_st_scales<1, false>(tmem + lq + kFSB + 4u * uint32_t(hs), v);
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // every operand word is written
  score::tc_fence_before();
  m3idx::consumer_sync();
  if (tid < 32) {
    // consumer warp 0, converged: one elect.sync lane issues each MMA and the commit
    score::tc_fence_after();
    const uint64_t qdesc = score::smem_desc_kmajor(base + kFQOff + uint32_t(256 * t0));
    const uint32_t idesc = score::idesc_nvf4(kIdxHeads);
#pragma unroll 1
    for (int h = 0; h < nh; ++h)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        score::umma_nvf4_ta_w(tmem + kFD + 32u * uint32_t(h),
                              tmem + kFA + 16u * uint32_t(h) + 8u * uint32_t(ks),
                              qdesc + score::kDescKStep * uint32_t(ks), idesc,
                              tmem + kFSA + 32u * uint32_t(ks) + 4u * uint32_t(h),
                              tmem + kFSB + 4u * uint32_t(ks), ks != 0);
    score::umma_commit_w(c.bar_s + 8u);
  }
  // the SCORE MMA mbarrier's phase k (no SCORE unit runs in a fused call: phase k is this CTA's
  // k-th fused unit)
  m3idx::mbar_wait(c.bar_s + 8u, par);
  score::tc_fence_after();
  // the unit's ring bytes are read: every consumer's generic reads of them (the key rows and scales
  // in fused_stage_keys, the Q rows' scales above) precede the consumer barrier before the MMA
  // issue, and the MMAs (the Q image's async reads) completed (this wait); thread 0 releases them
  // to the loader's next unit (fused_loader waits empty[0] before it re-arms full[0] / full[1])
  if (tid == 0)
    m3idx::mbar_arrive(c.empty_s);
  // (3) the readout: lane 4 j + cc of quadrant q holds centroid cc of block 32 h + 8 q + j
  uint32_t *row = reinterpret_cast<uint32_t *>(dyn + kFRowOff);
  const int nblocks = m3batch::blocks_of(past);
  const int ct = token_blocks(past, t0), bs = (past + t0) / kBlockTokens;
  const score::ForcePlan fpr = score::force_plan(ct, sa.force_begin, sa.force_end);
  uint32_t *keys_t =
      sa.keys + size_t(s.key_prefix[b]) + size_t(t0) * size_t(m3batch::score_stride(past));
  const int jb = lane >> 2;
#pragma unroll 1
  for (int i = 0; i < kFMaxHalves / 2; ++i) {
    const int h = hs + 2 * i;
    if (h >= nh)
      break;
    float d0[16], hm;
    score::tmem_ld16_max(tmem + lq + kFD + 32u * uint32_t(h), d0, hm);
    score::tc_ld_wait();
    score::keep16(d0);
    const int blk = 32 * h + 8 * q + jb;
    float m = fmaxf(hm, __shfl_xor_sync(kFull, hm, 1));
    m = fmaxf(m, __shfl_xor_sync(kFull, m, 2));
    const float mine = score::scaled(m, blk < bs);
    const bool forced = blk < fpr.nb || blk >= fpr.ne;
    const uint32_t key =
        (forced && !fpr.select_forced) ? score::kTopKey : score::f32_desc_key(mine);
    if ((lane & 3) == 0 && blk < nblocks) {
      keys_t[blk] = key;
      row[blk] = key;
    }
  }
  score::tc_fence_before();
  // the request's protocol word (no reader within the call), by its token-0 unit
  if (t0 == 0 && tid == 0)
    m3idx::st_relaxed_gpu(sa.stamp_s + b, sa.epoch);
  m3idx::consumer_sync(); // the shared rows are complete
  // (4) the select and the publication
  {
    const int tok = kTokensPerRequest * b + t0;
    int *ids = reinterpret_cast<int *>(dyn + topk::kIdsOff);
    fused_select_small(row, ct, ta.force_begin, ta.force_end, dyn, tid, lane, warp);
    if (tid < kTopK)
      ta.ids[size_t(tok) * kTopK + tid] = ids[tid];
    if (tid == 0)
      ta.lengths[tok] = kTopK;
    if (tid >= topk::kRecTid0)
      topk::topk_rec_wait_acks(ta, tid - topk::kRecTid0, ack);
    topk::topk_publish(ta, ids, m3batch::selection_count(past, t0), ct, tok, dyn, false, tid);
    topk::topk_clear_rows(ta, past, t0, tok, tid);
  }
  // the unit's generic shared-memory stores before any later async-proxy write of those bytes
  m3idx::fence_proxy_async();
}

// All 256 consumer threads of the CTA of fused pair unit f (fused_pair: N > kGrid), its
// k-th claimed unit: fused_unit_run's staging, waits, MMA issue and stage release for the unit's
// two tokens t0, t0 + 1 (the MMAs take the Q image's rows 16 t0 .. 16 t0 + 31: N = 32, D of half
// h at columns 32 h + 16 g for token t0 + g; the Q rows' scales of K step hs on lanes 0 .. 31 = the
// 32 rows); the readout -- readout_km's arithmetic per token: head maximum by tcgen05.ld.red, the
// mask of blocks at or beyond the token's current block, the centroid maximum, the softmax scale,
// the descending key (forced blocks of an unforced selection: the top key) -- into both tokens' key
// rows (global); behind one consumer barrier (the rows' stores by this CTA's threads precede their
// reads), the paired TOPK unit's code (indexer_batch_topk.cuh topk_pair_run: one token per group of
// four consumer warps, the small select of the token's row read with __ldcg, the ids, the ACK waits
// and the pair publication; no claim hint: a fused call has no TOPK claim), then both rows' clears.
// Inlined into fused_tail, as fused_unit_run.
__device__ __forceinline__ void fused_unit_run_pair(const topk::TopkArgs &ta,
                                                    const score::ScoreArgs &sa, const BatchShape &s,
                                                    const score::ScoreCta &c, uint8_t *dyn, int f,
                                                    uint32_t k, int tid) {
  const uint32_t par = k & 1u;
  const int lane = tid & 31, warp = tid >> 5, q = warp & 3, hs = warp >> 2;
  const FusedUnit fu = fused_unit_of(s, f);
  const int b = fu.request, past = s.past[b], t0 = fu.t0;
  const int keys = request_score_keys(past);
  const int nh = (keys + kTileKeys - 1) / kTileKeys; // 128-key halves (pages)
  const uint32_t tmem = c.tmem, lq = (uint32_t(q) * 32u) << 16;
  const uint32_t base = c.pipe_s;
  // (1) the key rows and scales into tensor memory (fused_stage_keys; full[0] phase k: waited by
  // fused_tail)
  fused_stage_keys(s, c, f, tid, 2u, par);
  // (2) the two tokens' Q rows' scales of K step hs (lane l: row 16 t0 + l) in quadrant q: the Q
  // image the loader copied (full[1])
  m3idx::mbar_wait(c.full_s + 8u, par);
  {
    const uint32_t v[1] = {m3idx::lds_u32(base + kFQOff + score::kQImgScaleOff +
                                          uint32_t(16 * t0 + lane) * 8u + 4u * uint32_t(hs))};
    score::tmem_st_scales<1, false>(tmem + lq + kFSB + 4u * uint32_t(hs), v);
  }
  asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); // every operand word is written
  score::tc_fence_before();
  m3idx::consumer_sync();
  if (tid < 32) {
    // consumer warp 0, converged: one elect.sync lane issues each MMA and the commit
    score::tc_fence_after();
    const uint64_t qdesc = score::smem_desc_kmajor(base + kFQOff + uint32_t(256 * t0));
    const uint32_t idesc = score::idesc_nvf4(2 * kIdxHeads);
#pragma unroll 1
    for (int h = 0; h < nh; ++h)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        score::umma_nvf4_ta_w(tmem + kFD + 32u * uint32_t(h),
                              tmem + kFA + 16u * uint32_t(h) + 8u * uint32_t(ks),
                              qdesc + score::kDescKStep * uint32_t(ks), idesc,
                              tmem + kFSA + 32u * uint32_t(ks) + 4u * uint32_t(h),
                              tmem + kFSB + 4u * uint32_t(ks), ks != 0);
    score::umma_commit_w(c.bar_s + 8u);
  }
  m3idx::mbar_wait(c.bar_s + 8u, par);
  score::tc_fence_after();
  // the unit's ring bytes are read (fused_unit_run): released to the loader's next unit
  if (tid == 0)
    m3idx::mbar_arrive(c.empty_s);
  // (3) the readout of both tokens: lane 4 j + cc of quadrant q holds centroid cc of block
  // 32 h + 8 q + j
  const int nblocks = m3batch::blocks_of(past);
  const int jb = lane >> 2;
#pragma unroll 1
  for (int g = 0; g < 2; ++g) {
    const int t = t0 + g;
    const int ct = token_blocks(past, t), bs = (past + t) / kBlockTokens;
    const score::ForcePlan fpr = score::force_plan(ct, sa.force_begin, sa.force_end);
    uint32_t *keys_t =
        sa.keys + size_t(s.key_prefix[b]) + size_t(t) * size_t(m3batch::score_stride(past));
#pragma unroll 1
    for (int i = 0; i < kFMaxHalves / 2; ++i) {
      const int h = hs + 2 * i;
      if (h >= nh)
        break;
      float d0[16], hm;
      score::tmem_ld16_max(tmem + lq + kFD + 32u * uint32_t(h) + 16u * uint32_t(g), d0, hm);
      score::tc_ld_wait();
      score::keep16(d0);
      const int blk = 32 * h + 8 * q + jb;
      float m = fmaxf(hm, __shfl_xor_sync(kFull, hm, 1));
      m = fmaxf(m, __shfl_xor_sync(kFull, m, 2));
      const float mine = score::scaled(m, blk < bs);
      const bool forced = blk < fpr.nb || blk >= fpr.ne;
      const uint32_t key =
          (forced && !fpr.select_forced) ? score::kTopKey : score::f32_desc_key(mine);
      if ((lane & 3) == 0 && blk < nblocks)
        keys_t[blk] = key;
    }
  }
  score::tc_fence_before();
  // the request's protocol word (no reader within the call), by its token-0 unit
  if (t0 == 0 && tid == 0)
    m3idx::st_relaxed_gpu(sa.stamp_s + b, sa.epoch);
  m3idx::consumer_sync(); // both key rows are stored (the paired select reads them)
  // (4) the two selects and the publication (topk_pair_run), then the rows' clears
  const int tok0 = kTokensPerRequest * b + t0;
  topk::topk_pair_run(ta, s, b, tok0, dyn, tid, true);
  topk::topk_clear_rows(ta, past, t0, tok0, tid);
  topk::topk_clear_rows(ta, past, t0 + 1, tok0 + 1, tid);
  // the unit's generic shared-memory stores before any later async-proxy write of those bytes
  m3idx::fence_proxy_async();
}

} // namespace fused
} // namespace m3idxb
