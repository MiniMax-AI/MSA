#pragma once

// The GEMM phase shared by every projection of the batched draft: D[weight rows][tokens] = W[tile
// of 128 rows][K] x X[tokens][K]^T on the tensor core (tcgen05, FP32 accumulation in tensor
// memory), the weights streamed once per call.
//
// Schedule (stream-K): the (tile, 128-byte K stage) pairs of a GEMM form one linear sequence that
// is split evenly over the grid; CTA c streams its stages in order, one tensor-memory accumulator
// per tile segment. A tile with several contributors gets their FP32 partials written to the local
// scratch, and after the phase every contributor sums them in CTA (= K) order for its share of the
// 32-token blocks, so the arithmetic of a token never depends on the token count or on the other
// requests.
//
// Operands and rings: A = the weight stage block (the 128 rows' 128 bytes in 128-byte-swizzled
// order and, for MXFP8 weights, their scale atom), one bulk copy from HBM per stage into the A ring
// (deep: the HBM latency); B = the activation stage block's scale atoms and its rows [tokens][128
// B] (the same swizzled order), two bulk copies from L2 per stage into the B ring (shallow: the
// slots are large at many tokens). MXFP8 GEMMs scale both operands in hardware (kind::mxf8f6f4):
// the stage's scale atoms are copied into the stage's scale bank in tensor memory (tcgen05.cp,
// duplicated over the four lane quarters) once they landed; BF16 GEMMs (lm_head, fc) use kind::f16.
// Tokens form the N dimension in pieces of at most 256 columns.
//
// Warp roles (one thread each): the weight-stream warp (warp 8) issues the A copies; the
// activation-stream warp (warp 10) issues the B copies; the issuing warp (warp 9) waits for a
// stage's operands, copies its scale atoms into the stage's scale bank (tcgen05.cp, ahead of the
// stage's MMAs in its own tensor-core issue order) and issues its MMAs, committing each stage to
// its `done` barrier (which frees its slots and its scale bank) and each segment to `segbar` (at
// few tokens the segments alternate between two accumulators). The eight consumer warps run the
// epilogue of a segment once its MMAs completed and free the accumulator (`accfree`, one arrival
// per consumer warp after its accumulator loads; contributor 0 of a tile in its last segment keeps
// it until its finalize has read partial 0 from it).

#include "common/sync.cuh"

namespace dspark_draft {
namespace {

// One GEMM pass: the kind, its tokens [token0, token0 + tokens) of the activation rows, the
// operands.
struct GemmJob {
  int g;              // GEMM kind (layout.h)
  int layer;          // layer GEMMs
  int token0, tokens; // the pass's rows of the activation (tokens <= 448; <= 256 for MXFP8 passes
                      // beyond 448 rows)
  uint8_t const *a;   // the weight's stage blocks [tile][stage][block] (kv: of layer 0; the tile's
                      // layer is applied)
  uint8_t const *b;   // the activation's stage blocks [stage][4 scale atoms][cap rows x 64 B]
  int cap;            // the activation's token capacity (448 / 512)
};

// The ring geometry of a kernel: fixed by its token count (the rows of its largest pass) and
// whether all its weights are BF16. A slots first (stride abytes), then the B slots (stride bbytes:
// the scale atoms, then the rows at brows).
struct RingGeom {
  int da, db, abytes, bbytes, brows;
  uint32_t base; // shared-memory address of the ring
};
__device__ __forceinline__ RingGeom ring_geom(int tokens, bool bf16_only, uint32_t base) {
  return RingGeom{
      ring_a_depth(tokens, bf16_only), ring_b_depth(tokens, bf16_only),    ring_a_bytes(bf16_only),
      ring_b_bytes(tokens, bf16_only), ring_b_rows_off(tokens, bf16_only), base};
}
// A ring position advanced stage by stage: the slot index and the phase parity of its barrier (no
// division in the loops).
struct SlotIter {
  uint32_t idx, parity, depth;
  __device__ __forceinline__ void init(uint32_t item, uint32_t d) {
    depth = d;
    idx = item % d;
    parity = (item / d) & 1u;
  }
  __device__ __forceinline__ void next() {
    if (++idx == depth) {
      idx = 0;
      parity ^= 1u;
    }
  }
};
// The `done` barrier of a stage item and its phase parity (period kMaxRing).
__device__ __forceinline__ uint32_t done_bar(SmemMisc *misc, uint32_t item) {
  return smem_u32(&misc->done[item & (kMaxRing - 1)]);
}
__device__ __forceinline__ uint32_t done_parity(uint32_t item) { return (item / kMaxRing) & 1u; }
// A stream's barriers carried stage by stage: the operand barrier of the stage item (full[item %
// 16]) and the done barrier and phase of the stage `depth` items back (the slot's previous use,
// waited for once item >= depth), advanced by 8 bytes per stage and back by 16 barriers (phase
// flipped) at the period kMaxRing: the barriers ring_bar / done_parity give, without re-forming the
// shared addresses per stage.
struct StageBars {
  uint32_t fbar, pbar, ppar, fi, pi;
  int pv; // the previous stage's item (negative: the slot is still unused)
  __device__ __forceinline__ void init(uint32_t full0, uint32_t done0, uint32_t item,
                                       uint32_t depth) {
    pv = int(item) - int(depth);
    uint32_t const p =
        pv >= 0 ? uint32_t(pv)
                : 0u; // (before its first use the barrier of item 0, reached when pv gets to 0)
    fi = item & (kMaxRing - 1);
    pi = p & (kMaxRing - 1);
    fbar = full0 + 8u * fi;
    pbar = done0 + 8u * pi;
    ppar = done_parity(p);
  }
  __device__ __forceinline__ bool waits() const { return pv >= 0; }
  __device__ __forceinline__ void next() {
    fbar += 8u;
    if (++fi == uint32_t(kMaxRing)) {
      fi = 0;
      fbar -= 8u * kMaxRing;
    }
    if (pv >= 0) {
      pbar += 8u;
      if (++pi == uint32_t(kMaxRing)) {
        pi = 0;
        pbar -= 8u * kMaxRing;
        ppar ^= 1u;
      }
    }
    ++pv;
  }
};
// The barrier of ring item `item` in an array of kMaxRing 8-byte barriers at shared address `bar0`
// (the stage loops form the array addresses once, before the loop).
__device__ __forceinline__ uint32_t ring_bar(uint32_t bar0, uint32_t item) {
  return bar0 + 8u * (item & (kMaxRing - 1));
}

__device__ __forceinline__ void init_barriers(SmemMisc *misc) {
  for (int i = 0; i < kMaxRing; ++i) {
    mbar_init(smem_u32(&misc->full[i]),
              2); // the weight stream's and the activation stream's arrivals
    mbar_init(smem_u32(&misc->done[i]), 1);
    mbar_init(smem_u32(&misc->full1[i]), 1); // the activation stream's arrival
  }
  mbar_init(smem_u32(&misc->segbar[0]), 1);
  mbar_init(smem_u32(&misc->segbar[1]), 1);
  mbar_init(smem_u32(&misc->accfree[0]),
            kConsumerWarps); // one arrival per consumer warp once its accumulator reads completed
  mbar_init(smem_u32(&misc->accfree[1]), kConsumerWarps);
  mbar_init(smem_u32(&misc->go), 1);
  mbar_init(smem_u32(&misc->go2), 1);
  mbar_init(smem_u32(&misc->go4), 1);
  mbar_init(smem_u32(&misc->actbar), 1);
  mbar_init(smem_u32(&misc->abar[0]), 1);
  mbar_init(smem_u32(&misc->abar[1]), 1);
  mbar_init(smem_u32(&misc->abar[2]), 1);
  mbar_init(smem_u32(&misc->abar[3]), 1);
  for (int i = 0; i < 4; ++i)
    mbar_init(smem_u32(&misc->kvbar[i]), 1);
}

// Tensor-memory layout of a pass: the accumulator at columns [0, N) (piece 1 at 256; or at
// kAccDbufCol for every other segment, see acc_dbuf), the scale banks after the accumulator.
struct TmemPlan {
  int n;         // tokens rounded up to 8
  int pieces;    // 1 or 2
  int atoms;     // B scale atoms of 128 tokens
  int sf_col0;   // first scale bank column
  int bank_cols; // 4 (A) + 4 per B atom
  int banks;
};
__device__ __forceinline__ TmemPlan tmem_plan(int tokens, bool mx) {
  TmemPlan p;
  p.n = (tokens + 7) / 8 * 8;
  p.n = p.n < 8 ? 8 : p.n; // no tokens: the MMAs still need a shape (nothing is written)
  p.pieces = p.n > 256 ? 2 : 1;
  p.atoms = (p.n + 127) / 128;
  p.sf_col0 = p.n > 256 ? 448 : 256;
  p.bank_cols = 4 + 4 * p.atoms;
  int banks = mx ? (int(kTmemCols) - p.sf_col0) / p.bank_cols : kMaxSfBanks;
  p.banks = banks < kMaxSfBanks ? banks : kMaxSfBanks;
  return p;
}
// Accumulator double buffering: while every pass of the kernel has at most kAccDbufTokens tokens
// (the kernel's token count bounds every pass), consecutive segments alternate between the
// accumulators at columns 0 and kAccDbufCol, so a segment's MMAs do not wait for the read-out of
// the previous segment (only for the read-out of the segment two back, which used the same
// columns). Both accumulators lie below the scale banks (sf_col0 = 256 for N <= 256). Otherwise
// every segment uses column 0 and waits for the previous read-out. Segment s completes on segbar[s
// % 2] and is freed on accfree[s % 2] (phase s / 2 of each), so a parity wait never has two phases
// of one barrier in flight. Up to 128 tokens the second accumulator sits at column 128 (scale banks
// from 256); from 129 to 224 tokens at column 224 and the issuer moves the scale banks to columns
// 448 .. 511 (fewer banks: their reuse waits for the bank's previous stage).
constexpr int kAccDbufTokens = 224;
constexpr int kAccDbufNarrowTokens = 128;
constexpr uint32_t kAccDbufWideBanks = 448;
static_assert(2 * kAccDbufNarrowTokens <= 256 && 2 * kAccDbufTokens <= int(kAccDbufWideBanks),
              "both accumulators below the scale banks");
__device__ __forceinline__ bool acc_dbuf(SmemMisc const *misc) {
  return misc->tokens <= kAccDbufTokens;
}
__device__ __forceinline__ uint32_t acc_dbuf_col(SmemMisc const *misc) {
  return misc->tokens <= kAccDbufNarrowTokens ? uint32_t(kAccDbufNarrowTokens)
                                              : uint32_t(kAccDbufTokens);
}
__device__ __forceinline__ uint32_t acc_col(uint32_t seg, bool dbuf, uint32_t col1) {
  return (dbuf && (seg & 1u)) ? col1 : 0u;
}

// The layer of linear tile `tile` of GEMM g.
__device__ __forceinline__ int gemm_tile_layer(int g, int tile, int layer) {
  return g == kGemmKv ? tile / kKvTilesPerLayer : layer;
}
// The qkv-tile index of the weight scale table for kv tiles (the scales are the qkv weight's).
__device__ __forceinline__ int gemm_sf_tile(int g, int tile) {
  return g == kGemmKv ? kQkvKTile + tile % kKvTilesPerLayer : tile;
}

// The range of linear stages of this CTA: [s0, s1).
struct Range {
  int s0, s1;
};
__device__ __forceinline__ Range sk_range(int g, int cta, int grid) {
  return Range{sk_start(g, cta, grid), sk_start(g, cta + 1, grid)};
}

// The B operand's readiness: a counter (local or of other ranks' arrivals) and its target; cnt ==
// nullptr: always ready.
struct BWait {
  uint32_t const *cnt;
  uint32_t target;
  bool sys;
};
__device__ __forceinline__ void b_wait(BWait const &w) {
  if (w.cnt == nullptr)
    return;
  if (w.sys)
    wait_count_sys(w.cnt, w.target);
  else
    wait_count(w.cnt, w.target);
  fence_proxy_async_global(); // the acquired generic-proxy stores, then the bulk copies'
                              // async-proxy reads
}

// ---- the weight-stream warp: the A operand of every stage of the pass, in order, as the A slots
// free up ----
__device__ __forceinline__ void stream_issue_a(GemmJob const &job, Args const &a, uint32_t slot,
                                               uint32_t full, int tile, int ks, uint64_t policy) {
  int const g = job.g, S = gemm_stages(g);
  bool const mx = !gemm_bf16(g);
  size_t const block = mx ? kStageBlockMx : kStageBlockCodes;
  uint8_t const *base = job.a;
  int t = tile;
  if (g == kGemmKv) {
    base = a.layer[gemm_tile_layer(g, tile, job.layer)].qkv;
    t = gemm_sf_tile(g, tile);
  }
  bulk_load(slot, base + (size_t(t) * S + ks) * block, uint32_t(block), full, policy);
}
// The weight stage block of linear stage `s` of the pass (the block stream_issue_a copies for it).
__device__ __forceinline__ uint8_t const *stage_src_a(GemmJob const &job, Args const &a, int s) {
  int const g = job.g, S = gemm_stages(g);
  size_t const block = gemm_bf16(g) ? kStageBlockCodes : kStageBlockMx;
  int const tile = s / S, ks = s % S;
  uint8_t const *base = job.a;
  int t = tile;
  if (g == kGemmKv) {
    base = a.layer[gemm_tile_layer(g, tile, job.layer)].qkv;
    t = gemm_sf_tile(g, tile);
  }
  return base + (size_t(t) * S + ks) * block;
}
// `kPaced`: a stage's copy goes out no sooner than `pace` SM cycles after the one before, so a pass
// whose ring slots are all free (its start, after a hold) issues its weight copies at about the HBM
// share of the SM instead of all at once (the same copies in the same order; only their issue times
// change). With a pace, every stage block of the CTA's range is read from HBM once, at most one per
// `pace` cycles: into its ring slot once the slot is free, else -- the ring full, its next slot's
// previous stage still running -- into L2 ahead of the ring (cp.async.bulk.prefetch.L2, a cache
// hint), whose later ring copy then reads L2 without a pace: the stages beyond the ring of a pass
// whose range is longer than its ring (qkv, o_proj, gate_up at few rows) are in L2 by the time
// their slots free up, instead of being requested from HBM only then. The same copies into the same
// slots in the same order; no value changes. Calls of at most kRunAheadMinTokens rows (B <= 4: the
// deepest weight rings, 9 .. 10 slots, the shortest ranges beyond them) issue their paced copies
// into the ring only, through the instantiation without the run-ahead (kRunAhead false: the callers
// choose it from the call's token count).
constexpr int kRunAheadMinTokens = 32;
// `first` (the pass that starts the kernel's ring, item 0): its stages [0, first) were copied into
// ring slots 0 .. first - 1 at kernel entry (entry_stage_copies); the loop issues the rest.
template <bool kPaced = false, bool kRunAhead = false>
__device__ void gemm_stream(GemmJob const &job, Args const &a, RingGeom const &ring, SmemMisc *misc,
                            uint32_t &item, int cta, int grid, int lane, long long pace = 0,
                            int first = 0) {
  int const g = job.g, S = gemm_stages(g);
  Range const r = sk_range(g, cta, grid);
  int const n = r.s1 - r.s0;
  if (n <= 0)
    return;
  if (elect_one_sync()) { // (the warp is converged here: one lane, lane 0, issues the copies)
    uint32_t const bytes = gemm_bf16(g) ? uint32_t(kStageBlockCodes) : uint32_t(kStageBlockMx);
    uint64_t const policy = evict_first_policy();
    uint32_t const full0 = smem_u32(&misc->full[0]), done0 = smem_u32(&misc->done[0]);
    // the stage's operand barrier, the done barrier of the slot's previous stage (item - da) and
    // the slot as loop-carried addresses (the same barriers, phases and slots as ring_bar /
    // done_parity / item % da, without a re-formed shared-window address per stage)
    StageBars sb;
    sb.init(full0, done0, item + uint32_t(first), uint32_t(ring.da));
    uint32_t ai = (item + uint32_t(first)) % uint32_t(ring.da),
             slot = ring.base + ai * uint32_t(ring.abytes);
    int tile = (r.s0 + first) / S, ks = (r.s0 + first) % S;
    long long next = 0; // (kPaced: the earliest issue time of the next HBM read)
    int hbm = first;    // (kPaced: stages [0, hbm) of the range were requested from HBM, as ring
                        // copies or L2 prefetches)
    for (int i = first; i < n; ++i) {
      uint32_t const it = item + uint32_t(i);
      if (sb.waits()) { // the slot's previous stage retired its MMAs
        if constexpr (kPaced && kRunAhead) {
          // (the callers take this instantiation only with a pace in calls of more than
          // kRunAheadMinTokens rows)
          if (!mbar_test(sb.pbar,
                         sb.ppar)) { // the ring is full: the range's next stages into L2 meanwhile
            unsigned long long const start = globaltimer();
            while (!mbar_try_wait_hint(sb.pbar, sb.ppar, 100u)) {
              check_deadline(start);
              if (hbm < n && clock64() >= next) {
                prefetch_l2_range(stage_src_a(job, a, r.s0 + hbm), bytes);
                ++hbm;
                next = clock64() + pace;
              }
            }
          }
        }
        mbar_wait(sb.pbar, sb.ppar);
      }
      if constexpr (kPaced && kRunAhead) {
        if (i >= hbm) { // (an HBM read: paced; a stage already in L2 goes out at once)
          long long now = clock64();
          while (now < next)
            now = clock64();
          next = now + pace;
          hbm = i + 1;
        }
      } else if constexpr (kPaced) {
        long long now = clock64();
        while (now < next)
          now = clock64();
        next = now + pace;
      }
      mbar_expect_tx(sb.fbar, bytes); // (the stage's operand barrier, phase it / 16)
      stream_issue_a(job, a, slot, sb.fbar, tile, ks, policy);
      sb.next();
      slot += uint32_t(ring.abytes);
      if (++ai == uint32_t(ring.da)) {
        ai = 0;
        slot = ring.base;
      }
      if (++ks == S) {
        ks = 0;
        ++tile;
      }
    }
  }
  item += uint32_t(n);
}

// The head's lm_head weight stream: the same copies as gemm_stream. `l2_stages` > 0 (calls of at
// most kHeadRunAheadMaxTokens rows, draft_layers.cu: those whose final norm runs at the head
// kernel's start, whose hand-off leaves HBM idle meanwhile, and those of B 10 .. 32 whose pass is
// bound by the weight stream): the paced stream with an L2 run-ahead. `pace` (SM cycles): every
// stage block is read from HBM once, at most one per `pace` cycles: into its ring slot once the
// slot is free, else -- the ring full -- into L2 ahead of the ring (at most `l2_stages` stages
// beyond the ring's next stage; a cache hint, linear stage s at a + s x block), whose later ring
// copy then reads L2 without a pace; so a norm stage running beside the start of the pass sees HBM
// busy at its rate behind a short queue instead of the whole ring and the L2 run requested at once.
// No value changes.
// (`first`: as gemm_stream's, the stages copied at kernel entry)
__device__ void gemm_stream_lm_l2(GemmJob const &job, RingGeom const &ring, SmemMisc *misc,
                                  uint32_t &item, int cta, int grid, int l2_stages, long long pace,
                                  int first = 0) {
  int const g = job.g;
  Range const r = sk_range(g, cta, grid);
  int const n = r.s1 - r.s0;
  if (n <= 0)
    return;
  if (elect_one_sync()) { // (the warp is converged here: one lane, lane 0, issues the copies)
    uint32_t const bytes = uint32_t(kStageBlockCodes);
    uint64_t const policy = evict_first_policy();
    uint32_t const full0 = smem_u32(&misc->full[0]), done0 = smem_u32(&misc->done[0]);
    StageBars sb; // (loop-carried barrier and slot addresses, as gemm_stream)
    sb.init(full0, done0, item + uint32_t(first), uint32_t(ring.da));
    uint32_t ai = (item + uint32_t(first)) % uint32_t(ring.da),
             slot = ring.base + ai * uint32_t(ring.abytes);
    if (l2_stages > 0) { // the paced stream
      int hbm = first;   // stages [0, hbm) of the range were requested from HBM (ring copies or L2
                         // prefetches)
      long long last = clock64() - pace;
      for (int i = first; i < n; ++i) {
        if (sb.waits() &&
            !mbar_test(sb.pbar,
                       sb.ppar)) { // the slot's previous stage still runs: the stages ahead into L2
          unsigned long long const start = globaltimer();
          while (!mbar_try_wait_hint(sb.pbar, sb.ppar, 100u)) {
            check_deadline(start);
            if (hbm < n && hbm < i + l2_stages && clock64() - last >= pace) {
              prefetch_l2_range(job.a + size_t(r.s0 + hbm) * kStageBlockCodes,
                                uint32_t(kStageBlockCodes));
              ++hbm;
              last = clock64();
            }
          }
        }
        if (i >= hbm) { // (an HBM read: paced)
          long long now = clock64();
          while (now - last < pace)
            now = clock64();
          last = now;
          hbm = i + 1;
        }
        mbar_expect_tx(sb.fbar, bytes);
        bulk_load(slot, job.a + size_t(r.s0 + i) * kStageBlockCodes, bytes, sb.fbar,
                  policy); // (stage s at a + s x block)
        sb.next();
        slot += uint32_t(ring.abytes);
        if (++ai == uint32_t(ring.da)) {
          ai = 0;
          slot = ring.base;
        }
      }
      item += uint32_t(n);
      return;
    }
    for (int i = first; i < n; ++i) {
      if (i == ring.da && l2_stages > 0) { // the ring is full: the stages after it into L2
        int const p0 = r.s0 + i, p1 = r.s0 + i + l2_stages < r.s1 ? r.s0 + i + l2_stages : r.s1;
        prefetch_l2_range(job.a + size_t(p0) * kStageBlockCodes,
                          uint32_t(size_t(p1 - p0) * kStageBlockCodes));
      }
      if (sb.waits()) // the slot's previous stage retired its MMAs
        mbar_wait(sb.pbar, sb.ppar);
      mbar_expect_tx(sb.fbar, bytes);
      bulk_load(slot, job.a + size_t(r.s0 + i) * kStageBlockCodes, bytes, sb.fbar,
                policy); // (stage s at a + s x block)
      sb.next();
      slot += uint32_t(ring.abytes);
      if (++ai == uint32_t(ring.da)) {
        ai = 0;
        slot = ring.base;
      }
    }
  }
  item += uint32_t(n);
}

// The token split of a two-piece pass (n > 256 tokens, rounded to 8): N piece 0 takes tokens [0,
// split), piece 1 [split, n); 128 while the second piece fits 256 tokens (at most 384 rows), else
// 256. The issuer's MMAs and the activation stream's copies use the same split.
__host__ __device__ constexpr int piece_split(int n) { return n > 384 ? 256 : 128; }
// ---- the activation-stream warp: the B operand of every stage (its scale atoms and rows, two bulk
// copies) into the B ring as the B slots free up ----
__device__ __forceinline__ uint32_t sf_bank_col(TmemPlan const &tp, uint32_t bank) {
  return uint32_t(tp.sf_col0) + bank * uint32_t(tp.bank_cols);
}
__device__ void gemm_stream_b(GemmJob const &job, RingGeom const &ring, SmemMisc *misc,
                              uint32_t &item, int cta, int grid, int lane, BWait const &bw) {
  int const g = job.g, S = gemm_stages(g);
  Range const r = sk_range(g, cta, grid);
  int const n = r.s1 - r.s0;
  if (!elect_one_sync()) { // (the warp is converged here: one lane, lane 0, waits and issues the
                           // copies)
    item += uint32_t(n > 0 ? n : 0);
    return;
  }
  // the pass's copy geometry, formed before the readiness wait (off the path from the counter to
  // the first copy)
  bool const mx = !gemm_bf16(g);
  TmemPlan const tp = tmem_plan(job.tokens, mx);
  int const atoms = mx ? tp.atoms : 0, atom0 = job.token0 / 128;
  uint32_t const sf_bytes = uint32_t(atoms) * kSfAtomBytes, row_bytes = uint32_t(tp.n) * kStageK;
  // two N pieces: piece 0's rows (and the scale atoms) complete on the stage's full barrier, piece
  // 1's on its full1 barrier, so the issuer starts piece 0's MMAs while piece 1's rows still land;
  // one piece: a plain arrival on full1 (its phases advance with every stage item)
  bool const two = tp.pieces == 2;
  uint32_t const bytes0 = two ? uint32_t(piece_split(tp.n)) * kStageK : row_bytes,
                 bytes1 = row_bytes - bytes0;
  size_t const row_off = size_t(kActSfBytes) + size_t(job.token0) * kStageK,
               block_bytes = act_block_bytes(job.cap);
  uint32_t const b_base = ring.base + uint32_t(ring.da) * uint32_t(ring.abytes);
  uint32_t const full0 = smem_u32(&misc->full[0]), done0 = smem_u32(&misc->done[0]);
  uint32_t const f1off =
      smem_u32(&misc->full1[0]) - full0; // (full1[item % 16] = full[item % 16] + f1off)
  // the stage's operand barrier, the done barrier of the B slot's previous stage (item - db) and
  // the slot as loop-carried addresses (the same barriers, phases and slots as ring_bar /
  // done_parity / item % db, without a re-formed shared-window address per stage)
  StageBars sb;
  sb.init(full0, done0, item, uint32_t(ring.db));
  uint32_t bi = item % uint32_t(ring.db), slot = b_base + bi * uint32_t(ring.bbytes);
  int ks = r.s0 % S;
  uint8_t const *blk = job.b + size_t(ks) * block_bytes;
  b_wait(bw); // every CTA consumes the counters in order, even without stages
  if (n <= 0)
    return;
  for (int i = 0; i < n; ++i) {
    if (sb.waits()) // the B slot's previous stage retired its MMAs
      mbar_wait(sb.pbar, sb.ppar);
    mbar_expect_tx(sb.fbar, sf_bytes + bytes0);
    if (atoms > 0)
      bulk_copy(slot, blk + size_t(atom0) * kSfAtomBytes, sf_bytes, sb.fbar);
    bulk_copy(slot + uint32_t(ring.brows), blk + row_off, bytes0, sb.fbar);
    if (two) {
      mbar_expect_tx(sb.fbar + f1off, bytes1);
      bulk_copy(slot + uint32_t(ring.brows) + bytes0, blk + row_off + bytes0, bytes1,
                sb.fbar + f1off);
    } else {
      mbar_arrive(sb.fbar + f1off);
    }
    sb.next();
    slot += uint32_t(ring.bbytes);
    if (++bi == uint32_t(ring.db)) {
      bi = 0;
      slot = b_base;
    }
    if (++ks == S) {
      ks = 0;
      blk = job.b;
    } else {
      blk += block_bytes;
    }
  }
  item += uint32_t(n);
}

// ---- the fc pass's activation stream: its B operand straight from the commit's aux rows by
// tensor-map copies ---- Stage ks = K bytes [128 ks, + 128) of the 5 x 7168 bf16 fc input = feature
// ks / 112, values 64 (ks % 112) ..; the pass's rows (8 per request: aux rows row0 ..) as boxes of
// 256, 128, .., 8 rows into the B slot's rows (128-byte swizzled, the image of the stage block); no
// readiness wait (the aux rows precede the step in stream order).
__device__ void gemm_stream_b_aux(GemmJob const &job, RingGeom const &ring, SmemMisc *misc,
                                  uint32_t &item, int cta, int grid, int lane,
                                  CUtensorMap const *maps, int row0, int aux_rows) {
  int const g = job.g, S = gemm_stages(g);
  Range const r = sk_range(g, cta, grid);
  int const n = r.s1 - r.s0;
  if (!elect_one_sync()) { // (the warp is converged here: one lane, lane 0, issues the copies)
    item += uint32_t(n > 0 ? n : 0);
    return;
  }
  if (n <= 0)
    return;
  fence_proxy_async_global_only(); // the aux rows (generic writes of the stream's earlier work),
                                   // then the tensor-map reads
  int const rows = tmem_plan(job.tokens, false).n; // 8 per request (a multiple of 8)
  uint32_t const b_base = ring.base + uint32_t(ring.da) * uint32_t(ring.abytes);
  uint32_t const full0 = smem_u32(&misc->full[0]), done0 = smem_u32(&misc->done[0]);
  constexpr int kStagesPerFeature = kHidden * 2 / kStageK; // 112
  SlotIter ib;
  ib.init(item, uint32_t(ring.db));
  int ks = r.s0 % S;
  for (int i = 0; i < n; ++i) {
    uint32_t const it = item + uint32_t(i);
    if (it >= uint32_t(ring.db)) { // the B slot's previous stage retired its MMAs
      uint32_t const prev = it - uint32_t(ring.db);
      mbar_wait(ring_bar(done0, prev), done_parity(prev));
    }
    uint32_t const slot = b_base + ib.idx * uint32_t(ring.bbytes) + uint32_t(ring.brows),
                   full = ring_bar(full0, it);
    mbar_expect_tx(full, uint32_t(rows) * kStageK);
    mbar_arrive(
        ring_bar(smem_u32(&misc->full1[0]),
                 it)); // (every row arrives on `full`: full1's phase advances with the item)
    int const f = ks / kStagesPerFeature, col = (ks % kStagesPerFeature) * (kStageK / 2);
    int done_rows = 0;
    for (int k = kAuxBoxes - 1; k >= 0; --k)
      while (rows - done_rows >= (8 << k)) {
        tma_load_2d_plain(slot + uint32_t(done_rows) * kStageK, &maps[k], col,
                          f * aux_rows + row0 + done_rows, full);
        done_rows += 8 << k;
      }
    ib.next();
    if (++ks == S)
      ks = 0;
  }
  item += uint32_t(n);
}

// ---- the issuing warp: the scale copies and the MMAs of every stage of a segment once its
// operands landed ---- (the stage loop of a segment, specialized for the operand kind, the N piece
// count and a single B scale atom: the same instructions per stage as the generic form, without its
// per-stage kind / piece / atom tests)
static_assert(kMaxRing <= kMaxSfBanks && (int(kTmemCols) - 256) / 8 >= kMaxSfBanks,
              "narrow single-atom passes: banks >= A slots");
static_assert(ring_a_depth(kAccDbufNarrowTokens + 1, false) <=
                  (int(kTmemCols) - int(kAccDbufWideBanks)) / 8,
              "wide single-atom passes (kernels of 129 .. 224 rows): banks >= A slots");
template <bool kMx, bool kTwo, bool kOneAtom>
__device__ __forceinline__ void gemm_issue_stages(SmemMisc *misc, RingGeom const &ring,
                                                  TmemPlan const &tp, uint32_t item0, int nstages,
                                                  uint32_t acc, bool pass_start) {
  // two N pieces: tokens [0, split) and [split, n); split = 128 while the second piece fits 256
  // tokens (at most 384 rows), else 256 (a column's MMAs are the same K steps over the same
  // operands in either piece: no value changes). At 257 .. 384 rows the pieces then take 128 and
  // 129 .. 256 tokens instead of 256 and 1 .. 128
  int const split = kTwo ? piece_split(tp.n) : tp.n;
  int const n0 = split, n1 = tp.n - split;
  uint32_t const p1col = uint32_t(split), p1row = uint32_t((split * kStageK) >> 4),
                 p1sf = 4u + 4u * uint32_t(split / 128);
  // (a single-atom MXFP8 pass has at most 128 rows: its banks are kMaxSfBanks above both narrow
  // accumulators, or 8 above the wide ones in kernels of 129 .. 224 rows, whose A ring keeps at
  // most 7 slots; either way no fewer banks than A slots, so the landed A operand always implies
  // the bank's free and the loop carries no bank wait)
  bool const bank_wait = kMx && !kOneAtom && tp.banks < ring.da; // (loop-invariant)
  // the barrier arrays' shared addresses and the tensor-memory base, formed once
  uint32_t const full0 = smem_u32(&misc->full[0]), done0 = smem_u32(&misc->done[0]),
                 tmem = misc->tmem;
  uint32_t const id0[4] = {kMx ? idesc_mx(n0, 0) : idesc_bf16(n0, kTileRows, false),
                           kMx ? idesc_mx(n0, 1) : idesc_bf16(n0, kTileRows, false),
                           kMx ? idesc_mx(n0, 2) : idesc_bf16(n0, kTileRows, false),
                           kMx ? idesc_mx(n0, 3) : idesc_bf16(n0, kTileRows, false)};
  uint32_t const id1[4] = {kMx ? idesc_mx(n1, 0) : idesc_bf16(n1, kTileRows, false),
                           kMx ? idesc_mx(n1, 1) : idesc_bf16(n1, kTileRows, false),
                           kMx ? idesc_mx(n1, 2) : idesc_bf16(n1, kTileRows, false),
                           kMx ? idesc_mx(n1, 3) : idesc_bf16(n1, kTileRows, false)};
  if (nstages <= 0)
    return;
  if (kMx && pass_start &&
      item0 > 0u) // the pass's first bank write: every MMA of the earlier passes retired (their
                  // banks sit at other columns when the bank stride changes)
    mbar_wait(ring_bar(done0, item0 - 1u), done_parity(item0 - 1u));
  // the stage's barrier pair, its phase, its A and B slots and its scale bank as loop-carried
  // addresses, advanced stage by stage (the same barriers, slots and banks as item % 16, item % da,
  // item % db and item % banks: no division and no re-formed shared-window address per stage)
  uint32_t const da = uint32_t(ring.da), dbd = uint32_t(ring.db), banks = uint32_t(tp.banks);
  uint32_t const b_base = ring.base + da * uint32_t(ring.abytes);
  uint32_t fbar = ring_bar(full0, item0), dbar = ring_bar(done0, item0), par = done_parity(item0);
  uint32_t f1bar =
      ring_bar(smem_u32(&misc->full1[0]), item0); // (two pieces: piece 1's activation rows)
  uint32_t si = item0 & (kMaxRing - 1), ai = item0 % da, bi = item0 % dbd, bank = item0 % banks;
  uint32_t const astep = uint32_t(ring.abytes) >> 4, bstep = uint32_t(ring.bbytes) >> 4,
                 brow = uint32_t(ring.brows) >> 4;
  // the low descriptor words of the stage's A slot and B slot (desc_lo; the slots' bytes are
  // multiples of 16)
  uint32_t a_lo = desc_lo(ring.base + ai * uint32_t(ring.abytes)),
           b_lo = desc_lo(b_base + bi * uint32_t(ring.bbytes));
  uint32_t sfa = tmem + sf_bank_col(tp, bank);
  // one stage (the loop below): its operand wait, scale copies, MMAs and commit, then the carried
  // addresses advance
  auto stage = [&](int i) {
    uint32_t const item = item0 + uint32_t(i);
    mbar_wait(fbar, par); // the stage's A and B operands landed
    // the bank's previous stage (item - banks) retired its MMAs (they read its scales): implied by
    // the landed A operand when banks >= the A depth (its slot was refilled after the `done` of
    // stage item - da), else waited for
    if (bank_wait && item >= banks) {
      uint32_t const prev = item - banks;
      mbar_wait(ring_bar(done0, prev), done_parity(prev));
    }
    tc_fence_after();
    // the stage's descriptors from the carried low words: the scale-atom form (kDescSfAtomHi) of
    // the A scale atom (after the codes) and of the B slot's atoms, the K-major 128-byte-swizzle
    // form (kDescK128Hi) of the A codes and the B rows (the N piece
    // from token 256: 256 rows of 128 bytes further); a K step advances the start-address field by
    // 32 bytes = 2 units (the operands lie below 256 KiB: the field never carries)
    uint32_t const bd_lo = b_lo + brow;
    if (kMx) { // the stage's scale atoms into its bank (the MMAs below follow them in this thread's
               // tensor-core issue order)
      tc_cp_sf(sfa, desc_join(kDescSfAtomHi, a_lo + uint32_t(kStageBlockCodes >> 4)));
      if (kOneAtom) {
        tc_cp_sf(sfa + 4u, desc_join(kDescSfAtomHi, b_lo));
      } else {
#pragma unroll
        for (int t = 0; t < 4; ++t) // (atom t: + t x 512 bytes = 32 address units)
          if (t < tp.atoms)
            tc_cp_sf(sfa + 4u + 4u * uint32_t(t),
                     desc_join(kDescSfAtomHi, b_lo + uint32_t(t * (kSfAtomBytes >> 4))));
      }
    }
#pragma unroll
    for (int k = 0; k < kStageK / 32;
         ++k) { // four K steps of 32 bytes (32 e4m3 values, or 16 bf16)
      uint64_t const adesc = desc_join(kDescK128Hi, a_lo + uint32_t(2 * k));
      uint64_t const bdesc0 = desc_join(kDescK128Hi, bd_lo + uint32_t(2 * k));
      bool const accum = i > 0 || k > 0;
      if (kMx)
        tc_mma_mx(tmem + acc, adesc, bdesc0, id0[k], sfa, sfa + 4u, accum);
      else
        tc_mma_bf16(tmem + acc, adesc, bdesc0, id0[k], accum);
    }
    if (kTwo) { // piece 1's four K steps once its activation rows landed too (each piece's
                // accumulator in the same K order)
      mbar_wait(f1bar, par);
      tc_fence_after();
#pragma unroll
      for (int k = 0; k < kStageK / 32; ++k) {
        uint64_t const adesc = desc_join(kDescK128Hi, a_lo + uint32_t(2 * k));
        bool const accum = i > 0 || k > 0;
        if (kMx)
          tc_mma_mx(tmem + p1col, adesc, desc_join(kDescK128Hi, bd_lo + p1row + uint32_t(2 * k)),
                    id1[k], sfa, sfa + p1sf, accum);
        else
          tc_mma_bf16(tmem + p1col, adesc, desc_join(kDescK128Hi, bd_lo + p1row + uint32_t(2 * k)),
                      id1[k], accum);
      }
    }
    tc_commit(dbar);
    fbar += 8u;
    dbar += 8u;
    f1bar += 8u;
    if (++si == uint32_t(kMaxRing)) { // (the barriers' period kMaxRing: the next phase)
      si = 0;
      fbar -= 8u * kMaxRing;
      dbar -= 8u * kMaxRing;
      f1bar -= 8u * kMaxRing;
      par ^= 1u;
    }
    a_lo += astep;
    if (++ai == da) {
      ai = 0;
      a_lo -= da * astep;
    }
    b_lo += bstep;
    if (++bi == dbd) {
      bi = 0;
      b_lo -= dbd * bstep;
    }
    sfa += uint32_t(tp.bank_cols);
    if (++bank == banks) {
      bank = 0;
      sfa -= banks * uint32_t(tp.bank_cols);
    }
  };
  // the one-piece stage loops of a single B scale atom (MXFP8 at most 128 rows) and of BF16
  // (lm_head, fc) are unrolled by two: the same stages in the same order (each stage its own wait,
  // copies, MMAs and commit), with the address arithmetic of two stages scheduled together
  if constexpr (!kTwo && (kOneAtom || !kMx)) {
#pragma unroll 2
    for (int i = 0; i < nstages; ++i)
      stage(i);
  } else {
    for (int i = 0; i < nstages; ++i)
      stage(i);
  }
}
// `kKinds`: the operand kinds of the passes issued through this call site (kAnyKind; kMxOnly: the
// layer GEMMs, the commit's k / v and layer-0 qkv; kBf16Only: lm_head, the commit's fc): the stage
// loops of the other kind are not compiled into that call site (code it would never run).
enum : int { kAnyKind = 0, kMxOnly = 1, kBf16Only = 2 };
static_assert(!gemm_bf16(kGemmQkv) && !gemm_bf16(kGemmO) && !gemm_bf16(kGemmGateUp) &&
                  !gemm_bf16(kGemmDown) && !gemm_bf16(kGemmKv) && gemm_bf16(kGemmLm) &&
                  gemm_bf16(kGemmFc),
              "the layer GEMMs and the commit's k / v are MXFP8, lm_head and fc are BF16");
template <int kKinds = kAnyKind>
__device__ void gemm_issue_segment(GemmJob const &job, SmemMisc *misc, RingGeom const &ring,
                                   TmemPlan const &tp, uint32_t item0, int nstages, uint32_t seg,
                                   uint32_t acc, bool pass_start) {
  bool const mx = kKinds == kMxOnly     ? true
                  : kKinds == kBf16Only ? false
                                        : !gemm_bf16(job.g),
             two = tp.pieces == 2;
  if (mx) {
    if (two)
      gemm_issue_stages<true, true, false>(misc, ring, tp, item0, nstages, acc, pass_start);
    else if (tp.atoms == 1)
      gemm_issue_stages<true, false, true>(misc, ring, tp, item0, nstages, acc, pass_start);
    else
      gemm_issue_stages<true, false, false>(misc, ring, tp, item0, nstages, acc, pass_start);
  } else {
    two ? gemm_issue_stages<false, true, false>(misc, ring, tp, item0, nstages, acc, pass_start)
        : gemm_issue_stages<false, false, false>(misc, ring, tp, item0, nstages, acc, pass_start);
  }
  tc_commit(smem_u32(&misc->segbar[seg & 1u])); // the segment's accumulator is complete (phase seg
                                                // / 2 of barrier seg % 2)
}
// The segments of the pass (the same split as the consumers' gemm_pass); a segment's first MMA
// waits for the previous segment's accumulator to be read out (`accfree`). `segments` counts the
// kernel's segments (this warp's copy).
template <int kKinds = kAnyKind>
__device__ void gemm_issue_pass(GemmJob const &job, SmemMisc *misc, RingGeom const &ring,
                                uint32_t &item, uint32_t &segments, int cta, int grid, int lane) {
  int const g = job.g, S = gemm_stages(g);
  Range const r = sk_range(g, cta, grid);
  if (r.s1 <= r.s0)
    return;
  if (elect_one_sync()) { // (elect.sync waits for the whole warp: one lane, lane 0, issues; the
                          // others keep the counts)
    TmemPlan tp = tmem_plan(job.tokens, !gemm_bf16(g));
    bool const dbuf = acc_dbuf(misc);
    uint32_t const col1 = acc_dbuf_col(misc);
    if (dbuf && col1 > uint32_t(kAccDbufNarrowTokens)) { // wide double buffering: the scale banks
                                                         // above both accumulators
      tp.sf_col0 = int(kAccDbufWideBanks);
      int const banks = (int(kTmemCols) - tp.sf_col0) / tp.bank_cols;
      tp.banks = banks < kMaxSfBanks ? banks : kMaxSfBanks;
    }
    int s = r.s0;
    while (s < r.s1) {
      int const tile = s / S;
      int const seg_end = (tile + 1) * S < r.s1 ? (tile + 1) * S : r.s1;
      // the accumulator's columns are free: the read-out of the last segment that used them (two
      // back with double buffering, else the previous one; read-outs complete in segment order)
      uint32_t const back = dbuf ? 2u : 1u;
      if (segments >= back) {
        uint32_t const prev = segments - back;
        mbar_wait(smem_u32(&misc->accfree[prev & 1u]), (prev >> 1) & 1u);
      }
      gemm_issue_segment<kKinds>(job, misc, ring, tp, item, seg_end - s, segments,
                                 acc_col(segments, dbuf, col1), s == r.s0);
      ++segments;
      item += uint32_t(seg_end - s);
      s = seg_end;
    }
  } else {
    item += uint32_t(r.s1 - r.s0);
    int s = r.s0;
    while (s < r.s1) {
      int const tile = s / S;
      s = (tile + 1) * S < r.s1 ? (tile + 1) * S : r.s1;
      ++segments;
    }
  }
}

// ---- epilogue helpers ----
// The partial of (GEMM g, tile, contributor slot j): f32 [32-token block][8 token
// quads][kTileRows][4] (a block's 32 tokens x 128 rows, token quad major: a warp's 32 rows of a
// quad are one contiguous 512-byte store).
__device__ __forceinline__ float *gemm_partial(uint8_t *scratch, int g, int pass, int tile, int j) {
  return reinterpret_cast<float *>(scratch + gemm_partial_region(g, pass) +
                                   (size_t(tile) * sk_max_contributors(g) + j) *
                                       gemm_partial_bytes(g));
}
constexpr int kBlockFloats = 32 * kTileRows; // 4096 floats per 32-token block of a partial
// The commit's k / v GEMM runs the hidden rows in one pass while they fit one two-piece accumulator
// below the scale banks (at most kKvOnePassTokens = 448 rows: N pieces of 256 and the rest, the
// banks at 448 ..), else in passes of 256 tokens. The pass count is a function of the call's token
// count, the same in every role and every CTA.
constexpr int kKvPassTokens = 256;
constexpr int kKvOnePassTokens = int(kAccDbufWideBanks);                           // 448
constexpr int kKvPassesMax = (kCommitRowsCap + kKvPassTokens - 1) / kKvPassTokens; // 2
static_assert(kKvPassesMax <= 2, "the k / v passes alternate between two partial regions");
static_assert(kKvOnePassTokens <= 2 * 256 && kKvOnePassTokens == kRowsCap,
              "a one-pass k / v GEMM: two N pieces below the banks");
__host__ __device__ constexpr int kv_passes(int tokens) {
  return tokens <= kKvOnePassTokens ? 1 : (tokens + kKvPassTokens - 1) / kKvPassTokens;
}
// The pass of commit row `token` (the k norm waits for that pass's tile words).
__host__ __device__ constexpr int kv_pass_of(int tokens, int token) {
  return kv_passes(tokens) == 1 ? 0 : token / kKvPassTokens;
}
// A tile's partials are handed to its reducers by tagged words (the call's epoch), one per (GEMM,
// pass of the call, tile, contributor slot): u32 [kind][pass][tile][slot] in the local scratch. The
// layer GEMMs run once per layer per call, the commit's k / v GEMM once per pass (kv_passes: the
// pass count follows the call), lm / fc once.
__host__ __device__ constexpr int gemm_passes(int g) {
  return g == kGemmKv ? kKvPassesMax : (g == kGemmLm || g == kGemmFc) ? 1 : kLayers;
}
// A tile's words sit in a 128-byte line of their own: the contributors' releases and the reducers'
// polls of one tile do not share a line with another tile's.
__host__ __device__ constexpr int gemm_done_stride(int g) {
  return (sk_max_contributors(g) + 31) / 32 * 32;
}
__host__ __device__ constexpr int gemm_done_word0(int g) {
  int words = 0;
  for (int i = 0; i < g; ++i)
    words += gemm_passes(i) * gemm_tiles(i) * gemm_done_stride(i);
  return words;
}
constexpr size_t kScrTileDone = (kScratchBytes + 127) / 128 * 128;
static_assert(kScrTileDone % 128 == 0, "one line of done words per tile");
constexpr size_t kScrTileDoneBytes = (size_t(gemm_done_word0(kGemmKinds)) * 4 + 127) / 128 * 128;
__device__ __forceinline__ uint32_t *gemm_done_word(uint8_t *scratch, int g, int pass, int tile,
                                                    int j) {
  return reinterpret_cast<uint32_t *>(scratch + kScrTileDone) + gemm_done_word0(g) +
         (size_t(pass) * gemm_tiles(g) + tile) * gemm_done_stride(g) + j;
}
// The pass index of a job within the call: the layer of a layer GEMM, the pass of the commit's k /
// v GEMM (its first token / 256: 0 for a one-pass k / v GEMM).
__device__ __forceinline__ int gemm_pass_index(GemmJob const &job) {
  return job.g == kGemmKv ? job.token0 / kKvPassTokens : job.layer;
}
// The commit's k / v tiles complete per pass as tagged words (the pass count follows the call): u32
// [pass][tile][contributor].
constexpr size_t kScrKvDone = kScrTileDone + kScrTileDoneBytes;
constexpr int kKvDoneStride =
    (sk_max_contributors(kGemmKv) + 31) / 32 * 32; // (one 128-byte line per (pass, tile), as above)
constexpr size_t kScrKvDoneBytes = size_t(kKvPassesMax) * gemm_tiles(kGemmKv) * kKvDoneStride * 4;
// The residual rows of a call with at most kLlTokens rows, every column (the TP-record hand-off,
// op_norm.cuh): bf16 [kLlTokens][kHidden].
constexpr size_t kScrResFull = (kScrKvDone + kScrKvDoneBytes + 4095) / 4096 * 4096;
constexpr size_t kScrResFullBytes = size_t(kLlTokens) * kHidden * 2;
// The q and k columns of the qkv pass's output as tagged words (the v columns stay raw bf16 rows:
// the combine reads them): u64 [kRowsCap][kQkPairs] = tag << 32 | the BF16 pair of columns 2 p, 2 p
// + 1 (the even column in the low half, as in the raw row), each word written by one 8-byte store
// and read by one 8-byte element of a 16-byte load (single-copy atomic: a reader sees a word's tag
// and pair of the same write). QPREP polls the words of its rows itself (no counter between the qkv
// reducers and its loads). Tag (qk_tag): the layer + 1 (1 .. 5) in the top four bits, the low 28
// bits of the call generation below them; never 0 (the zeroed scratch). No stale word can carry a
// reader's tag, structurally: every call writes the words of all its tokens at layers 0 .. 4 in
// layer order (every qkv tile's reducers write every column of every token of the call), so until
// the layer-l write of a call lands, the word its layer-l reader polls holds the same call's
// layer-(l - 1) write (l > 0; that pass ran in an earlier kernel of the step, complete before the
// reader's programmatic wait), or for l = 0 the layer-4 write of an earlier call, or 0: each with
// other layer bits than l + 1.
constexpr int kQkPairs = (kQSize + kHeadDim) / 2; // 2176: the q and k columns' pairs
constexpr size_t kScrQkWords = (kScrResFull + kScrResFullBytes + 4095) / 4096 * 4096;
constexpr size_t kScrQkWordsBytes = size_t(kRowsCap) * kQkPairs * 8;
constexpr size_t kScratchTotalBytes = (kScrQkWords + kScrQkWordsBytes + 4095) / 4096 * 4096;
static_assert(kLayers + 1 <= 16, "the layer fits the tag's top four bits");
__device__ __forceinline__ uint64_t *qk_word(uint8_t *scratch, int token, int pair) {
  return reinterpret_cast<uint64_t *>(scratch + kScrQkWords) + size_t(token) * kQkPairs + pair;
}
__device__ __forceinline__ uint64_t qk_tag(Ctx const &c, int layer) {
  return uint64_t((uint32_t(layer + 1) << 28) | (c.epoch & 0x0fffffffu)) << 32;
}
__device__ __forceinline__ uint32_t *kv_done_word(uint8_t *scratch, int pass, int tile, int j) {
  return reinterpret_cast<uint32_t *>(scratch + kScrKvDone) +
         (size_t(pass) * gemm_tiles(kGemmKv) + tile) * kKvDoneStride + j;
}

// One consumer warp's accumulator reads of segment `seg` completed (its tcgen05.ld waited): its
// arrival on the segment's `accfree` barrier (kConsumerWarps arrivals complete the phase). No warp
// arrives for segment s + 2 (the same barrier) before every warp arrived for segment s, and this
// needs no CTA barrier in any epilogue (the lm_head direct epilogue has none): a warp reads segment
// s + 2's accumulator, and only then arrives for it, after its wait for that segment's commit
// (segbar, phase (s + 2) / 2); the issuer issued the segment's MMAs only after its wait for the
// read-out of segment s (two accumulators: the last segment that used the columns) or of segment s
// + 1 (one accumulator: every warp arrives for s + 1 after its own arrival for s, in program
// order), so the phase of segment s had all kConsumerWarps arrivals first.
__device__ __forceinline__ void acc_release_warp(Ctx &c, uint32_t seg) {
  tc_fence_before();
  __syncwarp();
  if (c.lane == 0)
    mbar_arrive(smem_u32(&c.misc->accfree[seg & 1u]));
}

// Warps 0-7 write the accumulator of the current segment to the partial of (tile, slot j): warp w
// reads lane quarter w % 4 and the blocks w / 4, w / 4 + 2, .. (the next block's load overlaps the
// stores); a one-block partial (at most 32 tokens) is split over the eight warps by token columns
// instead (warp w: columns 16 (w / 4) .. + 15 of lane quarter w % 4). With `skip` > 0 the blocks b
// with b % skip == 0 are not written (contributor 0 reduces them from its accumulator) and the
// accumulator stays allocated; otherwise every warp releases it (`accfree`) as soon as its last
// accumulator load completed, before its stores.
__device__ void gemm_write_partial(Ctx &c, GemmJob const &job, int tile, int j, TmemPlan const &tp,
                                   uint32_t acc, uint32_t seg, int skip) {
  int const g = job.g;
  float *dst = gemm_partial(c.scratch, g, gemm_pass_index(job), tile, j);
  int const row = 32 * (c.warp & 3) + c.lane;
  int const blocks = (tp.n + 31) / 32;
  uint32_t const taddr = c.misc->tmem + (uint32_t(32 * (c.warp & 3)) << 16) + acc;
  tc_fence_after();
  if (blocks == 1 &&
      skip == 0) { // one 32-token block: warps w and w + 4 (lane quarter w % 4) take token
                   // columns 16 (w / 4) .. + 15 each (quads 4 (w / 4) .. + 3 of the block)
    int const h = c.warp >> 2;
    float v[16];
    tc_ld16(taddr + uint32_t(16 * h), v);
    tc_ld_wait();
    acc_release_warp(c, seg); // (the warp's accumulator load completed)
    float4 *o = reinterpret_cast<float4 *>(dst) + row;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      o[size_t(4 * h + i) * kTileRows] =
          make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    return;
  }
  int b = c.warp >> 2;
  if (b >= blocks) {
    if (skip == 0)
      acc_release_warp(c, seg);
    return;
  }
  float v[32];
  tc_ld32(taddr + uint32_t(32 * b), v);
  for (; b < blocks; b += 2) {
    float w[32];
    bool const more = b + 2 < blocks;
    if (more)
      tc_ld32(taddr + uint32_t(32 * (b + 2)), w);
    tc_ld_wait();
    if (!more && skip == 0) // the warp's last accumulator load completed
      acc_release_warp(c, seg);
    float4 *o = reinterpret_cast<float4 *>(dst + size_t(b) * kBlockFloats) + row;
    if (skip == 0 || b % skip != 0) {
#pragma unroll
      for (int i = 0; i < 8; ++i)
        o[size_t(i) * kTileRows] = make_float4(v[4 * i], v[4 * i + 1], v[4 * i + 2], v[4 * i + 3]);
    }
    if (more) {
#pragma unroll
      for (int i = 0; i < 32; ++i)
        v[i] = w[i];
    }
  }
}

// The staging block of a 32-token block: f32 [32 tokens][kStagePitch].
__device__ __forceinline__ float *stage_block(Ctx &c) {
  return reinterpret_cast<float *>(c.smem + kSmemStage);
}

// Writers of a staged block (32 tokens x 128 rows of the tile): thread = (token t = tid / 8, chunk
// q = tid % 8 -> rows 16 q .. 16 q + 15). `token` is the activation row (pass-relative + token0),
// `tile` the linear tile.
__device__ __forceinline__ void load_chunk(float const *st, int t, int q, float (&v)[16]) {
  float4 const *p = reinterpret_cast<float4 const *>(st + t * kStagePitch + 16 * q);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    float4 const x = p[i];
    v[4 * i] = x.x, v[4 * i + 1] = x.y, v[4 * i + 2] = x.z, v[4 * i + 3] = x.w;
  }
}
__device__ __forceinline__ uint4 pack8_bf16(float const *v) {
  return make_uint4(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]), pack_bf16(v[4], v[5]),
                    pack_bf16(v[6], v[7]));
}

// qkv: raw bf16 rows [token][kQkvRows] in the local scratch.
__device__ __forceinline__ void write_qkv(Ctx &c, float const *st, int token, int tile, int t,
                                          int q, int layer) {
  float v[16];
  load_chunk(st, t, q, v);
  uint8_t *dst =
      c.scratch + kScrQkvRows + (size_t(token) * kQkvRows + tile * kTileRows + 16 * q) * 2;
  *reinterpret_cast<uint4 *>(dst) = pack8_bf16(v);
  *reinterpret_cast<uint4 *>(dst + 16) = pack8_bf16(v + 8);
  if (tile * kTileRows < 2 * kQkPairs) { // the q / k columns as QPREP's tagged words too
    uint64_t const tag = qk_tag(c, layer);
#pragma unroll
    for (int i = 0; i < 8; ++i)
      st_relaxed_gpu_u64(qk_word(c.scratch, token, (tile * kTileRows + 16 * q) / 2 + i),
                         tag | pack_bf16(v[2 * i], v[2 * i + 1]));
  }
}
// o / down: the TP partial (bf16) of the tile's columns to their owner rank (tile / kOwnTiles): in
// calls of at most kPackMinTokens rows as unpacked records (two columns per word), in calls of
// fewer than kQuadMinTokens rows as seven-value pairs, else as packed record quads (fifteen columns
// per four words; both packed forms carry the stage's 4-bit tag in each word, sync.cuh): thread q
// of a token's 8 threads writes pairs q, q + 8, .. of the tile row (eight consecutive pairs per
// store round). Each value is the BF16 rounding of the staged FP32 output.
__device__ __forceinline__ void write_rs(Ctx &c, float const *st, int token, int tile, int t, int q,
                                         int stage) {
  int const owner = tile / kOwnTiles, tt = tile % kOwnTiles;
  if (c.misc->tokens <= kPackMinTokens) { // calls of at most kPackMinTokens rows: unpacked records
                                          // (two columns per word, the stage-qualified 32-bit tag);
                                          // store k of a token's 8 threads writes one whole line
    uint64_t const tag = rs_tag(sum_generation(c, stage));
    uint64_t *dst = rs_record(c.a.arena[owner], c.a.rank, tt, token, 0);
#pragma unroll
    for (int k = 0; k < 4;
         ++k) { // thread q: columns 32 k + 4 q .. + 3 = pairs 16 k + 2 q, + 1 of the tile row
      float4 const x = *reinterpret_cast<float4 const *>(st + t * kStagePitch + 32 * k + 4 * q);
      st_ll2(dst + 16 * k + 2 * q, tag | pack_bf16(x.x, x.y), tag | pack_bf16(x.z, x.w));
    }
    return;
  }
  uint64_t const tag = pack_tag(stage);
  uint64_t *dst = rs_word(c.a.arena[owner], c.misc->tokens, c.a.rank, tt, token, 0);
  float const *row = st + t * kStagePitch;
  auto bf = [&](int col) {
    return col < kTileRows ? uint32_t(f2bf(row[col])) : 0u;
  }; // (columns 128 .. 134: zeros)
  if (c.misc->tokens <
      kQuadMinTokens) { // seven-value pairs: thread q writes pairs q, q + 8, q + 16 of the tile row
#pragma unroll
    for (int k = 0; k < (kTileWordPairs7 + 7) / 8; ++k) {
      int const jp = q + 8 * k;
      if (jp < kTileWordPairs7) {
        uint32_t v[7]; // columns 7 jp .. 7 jp + 6
#pragma unroll
        for (int i = 0; i < 7; ++i)
          v[i] = bf(7 * jp + i);
        uint64_t w0, w1;
        pack_pair7(tag, v, w0, w1);
        st_ll2(dst + 2 * jp, w0, w1);
      }
    }
    return;
  }
#pragma unroll
  for (int k = 0; k < (kTileWordPairs + 7) / 8;
       ++k) { // thread q: pairs q, q + 8, .. (128 contiguous bytes per round)
    int const jp = q + 8 * k;
    if (jp < kTileWordPairs) {
      int const c0 = 15 * (jp >> 1), h = jp & 1; // pair h of quad jp / 2
      uint32_t m[6];
#pragma unroll
      for (int i = 0; i < 6; ++i)
        m[i] = bf(c0 + 6 * h + i);
      uint32_t const v13 = bf(c0 + 13);
      uint32_t const sp =
          h == 0 ? (bf(c0 + 12) | ((v13 & 0xffu) << 16)) : ((v13 >> 8) | (bf(c0 + 14) << 8));
      uint64_t w0, w1;
      pack_quad_pair(tag, m, sp, w0, w1);
      st_ll2(dst + 2 * jp, w0, w1);
    }
  }
}
// gate_up: SwiGLU-OAI of the tile's 64 channels (gate rows 0-63, up rows 64-127), the BF16 result
// quantized to MXFP8 per 32 channels, into the SwiGLU activation (down's B operand). Thread (token
// t, q = 0 .. 7) takes channels 8 q .. 8 q + 7; the four threads q .. of a 32-channel group (q / 4)
// combine their maxima by two xor shuffles (the group's amax: max is exact, any order). Every lane
// takes part in the shuffles.
__device__ __forceinline__ void write_swiglu(Ctx &c, float const *st, int token, int tile, int t,
                                             int q, bool live) {
  float g[8], u[8], h[8];
  {
    float4 const *pg = reinterpret_cast<float4 const *>(st + t * kStagePitch + 8 * q);
    float4 const *pu =
        reinterpret_cast<float4 const *>(st + t * kStagePitch + kTileRows / 2 + 8 * q);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      float4 const a = pg[i], b = pu[i];
      g[4 * i] = a.x, g[4 * i + 1] = a.y, g[4 * i + 2] = a.z, g[4 * i + 3] = a.w;
      u[4 * i] = b.x, u[4 * i + 1] = b.y, u[4 * i + 2] = b.z, u[4 * i + 3] = b.w;
    }
  }
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float const gv = fminf(bf16r(g[i]), kSwigluLimit);
    float const uv = fminf(fmaxf(bf16r(u[i]), -kSwigluLimit), kSwigluLimit);
    float const sigmoid = 1.0f / (1.0f + expf(-gv * kSwigluAlpha));
    h[i] = bf16r(gv * sigmoid * (uv + 1.0f));
    amax = fmaxf(amax, fabsf(h[i]));
  }
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
  float inv;
  int const scale = e8m0_from_amax(amax, &inv);
  uint32_t b[2];
#pragma unroll
  for (int i = 0; i < 2; ++i)
    b[i] = to_e4m3x2(h[4 * i] * inv, h[4 * i + 1] * inv) |
           (to_e4m3x2(h[4 * i + 2] * inv, h[4 * i + 3] * inv) << 16);
  if (!live)
    return;
  int const ch0 = tile * (kTileRows / 2) + 8 * q;
  uint8_t *act = c.arena + kActSwi;
  *reinterpret_cast<uint2 *>(act + act_data_off(kRowsCap, token, ch0)) = make_uint2(b[0], b[1]);
  if ((q & 3) == 0)
    act[act_sf_off(kRowsCap, token, ch0 / kScaleBlock)] = uint8_t(scale);
}
// lm_head: the BF16-rounded base logits in the local scratch (the head reads, per step, every
// request's logit of its CTA's vocab rows), token-major bf16 [kRowsCap][kVocabShard] (a warp's
// loads of one request are contiguous). Thread = (row r = tid % 128, token half h = tid / 128:
// tokens 16 h .. 16 h + 15 of the block); rows beyond the shard and tokens beyond the pass are
// skipped. The layout changes no value.
__device__ __forceinline__ void write_logits_block(Ctx &c, GemmJob const &job, float const *st,
                                                   int block, int tile) {
  int const r = c.tid % kTileRows, h = c.tid / kTileRows;
  int const row = tile * kTileRows + r;
  if (row >= kVocabShard)
    return;
  int const token0 = job.token0 + 32 * block + 16 * h, tend = job.token0 + job.tokens;
  if (token0 >= tend)
    return;
  uint16_t *dst = at<uint16_t>(c.scratch, kScrLogits) + size_t(token0) * kVocabShard + row;
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (token0 + i < tend)
      dst[size_t(i) * kVocabShard] = f2bf(st[(16 * h + i) * kStagePitch + r]);
}
// lm_head without the staging buffer: a thread's 32 or 16 values of one vocab row straight to the
// token-major logits (a warp's 32 consecutive rows of a token are one 64-byte store); the same BF16
// rounding of the same FP32 values as write_logits_block. Rows beyond the shard and tokens beyond
// the pass are skipped.
__device__ __forceinline__ void store_logit(Ctx &c, GemmJob const &job, int token, int row,
                                            float v) {
  if (token < job.token0 + job.tokens)
    at<uint16_t>(c.scratch, kScrLogits)[size_t(token) * kVocabShard + row] = f2bf(v);
}
// qkv without the staging buffer: a thread's values of one qkv output column straight to the raw
// bf16 rows (a warp's 32 consecutive columns of a token are one 64-byte store); the same BF16
// rounding of the same FP32 values as write_qkv. Tokens beyond the pass are skipped.
__device__ __forceinline__ void store_qkv(Ctx &c, GemmJob const &job, int token, int col, float v) {
  if (token < job.token0 + job.tokens)
    at<uint16_t>(c.scratch, kScrQkvRows)[size_t(token) * kQkvRows + col] = f2bf(v);
}
// The commit record word of (commit generation `gen`, token, column pair `pair` of the row) in a
// rank's arena: the hidden norm of a commit of at most kCommitRecTokens rows (hidden_norm_rec,
// draft_commit.cu), u64 tag << 32 | two bf16, two slots by the generation's parity (layout.h).
__device__ __forceinline__ uint64_t *cmt_record(uint8_t *arena, uint32_t gen, int token, int pair) {
  return at<uint64_t>(arena, kCmtRecords + size_t(gen & 1u) * kCmtRecordsBytes) +
         size_t(token) * kLlPairs + pair;
}
// fc: this rank's fc output columns, bf16 [token][kFcRows] (local scratch).
__device__ __forceinline__ void write_fc(Ctx &c, float const *st, int token, int tile, int t,
                                         int q) {
  float v[16];
  load_chunk(st, t, q, v);
  uint8_t *dst = c.scratch + kScrFcOut + (size_t(token) * kFcRows + tile * kTileRows + 16 * q) * 2;
  *reinterpret_cast<uint4 *>(dst) = pack8_bf16(v);
  *reinterpret_cast<uint4 *>(dst + 16) = pack8_bf16(v + 8);
}
// fc in commits of at most kCommitRecTokens rows: the staged row tb of block `block` (token
// job.token0 + 32 block + tb) also goes out as the hidden norm's tagged commit records into every
// rank's slot (hidden_norm_rec), so the norm polls them without a counter hand-off and a reload of
// the outputs. Called by a whole warp: lane l takes columns 4 l .. 4 l + 3 of the tile (two words,
// the same BF16 words as write_fc's row), one 512-byte run of the row per warp store.
__device__ __forceinline__ void write_fc_records(Ctx &c, GemmJob const &job, float const *st,
                                                 int block, int tb, int tile) {
  int const token = job.token0 + 32 * block + tb;
  if (token >= job.token0 + job.tokens) // (warp-uniform)
    return;
  float4 const x = *reinterpret_cast<float4 const *>(st + tb * kStagePitch + 4 * c.lane);
  uint64_t const tag = uint64_t(c.epoch) << 32;
  uint64_t const w0 = tag | pack_bf16(x.x, x.y), w1 = tag | pack_bf16(x.z, x.w);
  int const pair = (kFcRows * c.a.rank + tile * kTileRows + 4 * c.lane) / 2;
#pragma unroll
  for (int r8 = 0; r8 < kTp; ++r8)
    st_ll2(cmt_record(c.a.arena[r8], c.epoch, token, pair), w0, w1);
}
// kv: v rows straight into the request's ring rows (positions below the request's commit rows), k
// rows raw into the scratch (the layer's k norm + RoPE follows once both k tiles landed).
__device__ __forceinline__ void write_kv(Ctx &c, float const *st, int token, int tile, int t,
                                         int q) {
  int const l = tile / kKvTilesPerLayer, sub = tile % kKvTilesPerLayer;
  bool const is_v = sub >= 2;
  int const dim0 = (sub & 1) * kTileRows + 16 * q;
  float v[16];
  load_chunk(st, t, q, v);
  uint4 const lo = pack8_bf16(v), hi = pack8_bf16(v + 8);
  int const b = token / kCommitRows, j = token % kCommitRows;
  if (is_v) {
    if (j < c.misc->crows[b]) {
      size_t const row = ctx_row(c.misc->rid[b], int64_t(c.misc->cstart[b]) + j);
      uint16_t *dst = c.a.layer[l].v_cache + row * kHeadDim + dim0;
      *reinterpret_cast<uint4 *>(dst) = lo;
      *reinterpret_cast<uint4 *>(dst + 8) = hi;
    }
  } else {
    uint8_t *dst =
        c.scratch + kScrKraw + ((size_t(l) * kCommitRowsCap + token) * kHeadDim + dim0) * 2;
    *reinterpret_cast<uint4 *>(dst) = lo;
    *reinterpret_cast<uint4 *>(dst + 16) = hi;
  }
}
__device__ __forceinline__ void write_block(Ctx &c, GemmJob const &job, float const *st, int block,
                                            int tile, int stage) {
  if (job.g == kGemmLm) {
    write_logits_block(c, job, st, block, tile);
    return;
  }
  int const t = c.tid / 8, q = c.tid % 8;
  int const token = job.token0 + 32 * block + t;
  bool const live = token < job.token0 + job.tokens;
  if (job.g == kGemmGateUp) { // every lane takes part in the group shuffle
    write_swiglu(c, st, token, tile, t, q, live);
    return;
  }
  if (!live)
    return;
  switch (job.g) {
  case kGemmQkv:
    write_qkv(c, st, token, tile, t, q, job.layer);
    break;
  case kGemmO:
  case kGemmDown:
    write_rs(c, st, token, tile, t, q, stage);
    break;
  case kGemmFc:
    write_fc(c, st, token, tile, t, q);
    break;
  default:
    write_kv(c, st, token, tile, t, q);
    break;
  }
}

// The epilogue of a tile this CTA alone contributed to, straight from the accumulator: lm_head:
// every consumer warp reads its lane quarter's blocks (warp w: blocks w / 4, w / 4 + 2, ..) and
// stores the logits from registers, with no staging buffer and no CTA barrier; the other kinds
// block by block (warps 0-3 stage the block, every thread writes, a CTA barrier after the staging
// and after the writes). The caller releases the accumulator (acc_release_warp) after it.
__device__ void gemm_epilogue_direct(Ctx &c, GemmJob const &job, int tile, TmemPlan const &tp,
                                     int stage, uint32_t acc) {
  int const blocks = (tp.n + 31) / 32;
  uint32_t const taddr = c.misc->tmem + (uint32_t(32 * (c.warp & 3)) << 16) + acc;
  tc_fence_after();
  if (job.g == kGemmLm) { // warp w: rows 32 (w % 4) + lane of the tile, blocks w / 4, w / 4 + 2, ..
                          // straight to the logits
    int const row = tile * kTileRows + 32 * (c.warp & 3) + c.lane;
    for (int b = c.warp >> 2; b < blocks; b += 2) {
      float v[32];
      tc_ld32(taddr + uint32_t(32 * b), v);
      tc_ld_wait();
      if (row < kVocabShard) {
#pragma unroll
        for (int i = 0; i < 32; ++i)
          store_logit(c, job, job.token0 + 32 * b + i, row, v[i]);
      }
    }
    return;
  }
  for (int b = 0; b < blocks; ++b) {
    if (c.warp < 4) {
      float v[32];
      tc_ld32(taddr + uint32_t(32 * b), v);
      tc_ld_wait();
      float *st = stage_block(c) + 32 * c.warp + c.lane;
#pragma unroll
      for (int t = 0; t < 32; ++t)
        st[t * kStagePitch] = v[t];
    }
    consumer_sync();
    write_block(c, job, stage_block(c), b, tile, stage);
    consumer_sync();
  }
}

// The reducers of a tile's blocks: its contributors except a last one whose range goes on into the
// next tile (that CTA is the next tile's first contributor and reduces there: no CTA reduces two
// tiles of a pass one after the other). Reducer j takes the blocks j, j + R, ..
__device__ __forceinline__ int sk_reducers(int g, int tile, int grid) {
  int const P = sk_contributors(g, tile, grid), last = sk_last_cta(g, tile, grid);
  return P > 1 && sk_start(g, last + 1, grid) > (tile + 1) * gemm_stages(g) ? P - 1 : P;
}

// The commit's fc and k / v passes have tiles of many contributors (fc 22, k / v 8 or 9 at a
// 148-CTA grid). Such a tile can be reduced in quarter-block units: each block as four units, unit
// k = tokens 8 k .. 8 k + 7 of the block (token quads 2 k, 2 k + 1: a contiguous quarter of each
// partial's block), unit u = 4 b + k by reducer u % R, every thread one float4 of each partial with
// up to kSplitRound partials' loads in flight (every element is still 0 + p0 + p1 + .. in
// contributor order); contributor 0 then writes partial 0 like the others (no kept accumulator). A
// tile is split when that lowers the dependent load rounds of its busiest reducer: ceil(4 blocks /
// R) units of ceil(P / kSplitRound) rounds, against ceil(blocks / R) blocks of ceil(P' /
// kReduceRound) rounds (P' = P - 1 when the one block's partial 0 is the kept accumulator). Every
// contributor of a tile evaluates the same expression (the schedule and the call's token count).
constexpr int kSplitRound = 22;
constexpr int kReduceRound = 4;
__device__ __forceinline__ bool fc_split(int g, int tile, int grid, int blocks) {
  if (g != kGemmFc && g != kGemmKv)
    return false;
  int const P = sk_contributors(g, tile, grid), R = sk_reducers(g, tile, grid);
  if (P <= 1)
    return false;
  int const block_rounds =
      ((blocks + R - 1) / R) * (((blocks > 1 ? P : P - 1) + kReduceRound - 1) / kReduceRound);
  int const split_rounds = ((4 * blocks + R - 1) / R) * ((P + kSplitRound - 1) / kSplitRound);
  return split_rounds < block_rounds;
}

// After the pass: every tile with several contributors is reduced by them, block by block in
// round-robin order of the contributor slot (fc and k / v: in quarter-block units, see fc_split);
// the partials add in slot (K) order (kReduceRound partials' loads in flight per thread). Then one
// release arrival per (CTA, tile) on the tile's output counter. `own_tile`: the tile whose
// contributor-0 accumulator is still in tensor memory at column `own_acc` (this CTA's last
// segment), or -1; its blocks b % R == 0 take partial 0 from there (the values gemm_write_partial
// would have stored), the add order is unchanged (0 + partial 0 + partial 1 + ..). `kAhead` (the
// head kernel's lm_head pass: tiles of at most two contributors, one reducer of every block at many
// tokens): the reducer's next block's partial loads are issued right after the current block's
// sums, so their L2 latency overlaps the current block's logits stores (the tile's partials were
// all acquired before the first block; the same loads, the same add order). Without it (the layer
// and commit kernels) a block's loads follow its kept accumulator's read-out.
template <bool kAhead = false>
__device__ void gemm_finalize(Ctx &c, GemmJob const &job, TmemPlan const &tp, int stage,
                              uint32_t *out_counter, int own_tile = -1, uint32_t own_acc = 0u) {
  int const g = job.g, S = gemm_stages(g);
  Range const r = sk_range(g, c.cta, c.grid);
  if (r.s1 <= r.s0)
    return;
  int const tile0 = r.s0 / S, tile1 = (r.s1 - 1) / S;
  int const blocks = (tp.n + 31) / 32;
  for (int tile = tile0; tile <= tile1; ++tile) {
    int const P = sk_contributors(g, tile, c.grid), R = sk_reducers(g, tile, c.grid);
    int const j = c.cta - sk_first_cta(g, tile, c.grid);
    bool const split = fc_split(g, tile, c.grid, blocks);
    // fc tiles whose reducers take eighth-block units in one round (8 x blocks <= R: commits of at
    // most 64 rows) reduce units of four tokens (token quad k8 of the block; each thread one float2
    // of it): half the loads, outputs and records of a quarter unit per reducer
    bool const eighth = split && g == kGemmFc && 8 * blocks <= R &&
                        P <= kSplitRound; // (one round of partial loads)
    int const units = split ? (eighth ? 8 : 4) * blocks : blocks;
    // a contributor without units of the tile to reduce (j >= R or j >= units) reads no partial: no
    // wait for the done words
    if (P > 1 && j < R && j < units) {
      bool const own0 = !split && tile == own_tile &&
                        blocks == 1; // (j == 0) its one block's partial 0 sits in tensor memory
      if (c.tid < P &&
          !(own0 && c.tid == 0)) { // thread j: contributor j's partial of this pass landed
        uint32_t const *w = gemm_done_word(c.scratch, g, gemm_pass_index(job), tile, c.tid);
        uint32_t v =
            ld_relaxed_gpu(w); // (relaxed polls, then this thread's acquire-only fence below)
        if (v != c.epoch) {
          unsigned long long const start = globaltimer();
          do {
            check_deadline(start);
            v = ld_relaxed_gpu(w);
          } while (v != c.epoch);
        }
        // the polling thread completes the acquire itself (its strong read saw the contributor's
        // release; the fence follows it in program order) before the barrier passes the order on to
        // the other threads
        fence_acquire_gpu();
      }
      consumer_sync();
      // every thread: an acquire-only fence after the barrier, behind the polling threads'
      // completed acquires; it waits for none of the thread's own earlier stores (e.g. the
      // reduce-scatter records of an earlier tile)
      fence_acquire_gpu();
      bool const own =
          tile == own_tile; // (j == 0) partial 0 of the CTA's blocks sits in tensor memory
      for (int u = j; eighth && u < units; u += R) { // the fc eighth units (one per reducer)
        int const b = u >> 3, k = u & 7;
        // thread: half h = tid % 2 (tokens 4 k + 2 h, 4 k + 2 h + 1) of float4 slot 128 k + tid / 2
        // of the block (token quad k, row tid / 2); every element is still 0 + p0 + p1 + .. in
        // contributor order (FP32)
        int const slot = 128 * k + (c.tid >> 1), h = c.tid & 1;
        float2 acc = make_float2(0.0f, 0.0f);
        {
          float2 x[kSplitRound] = {};
#pragma unroll
          for (int pp = 0; pp < kSplitRound; ++pp)
            if (pp < P)
              x[pp] = __ldcg(reinterpret_cast<float2 const *>(
                                 gemm_partial(c.scratch, g, gemm_pass_index(job), tile, pp) +
                                 size_t(b) * kBlockFloats) +
                             2 * slot + h);
#pragma unroll
          for (int pp = 0; pp < kSplitRound; ++pp)
            if (pp < P) {
              acc.x += x[pp].x;
              acc.y += x[pp].y;
            }
        }
        float *st =
            stage_block(c); // the unit's tokens 4 k .. 4 k + 3: staged rows of the block's tokens
        {
          int const row = (c.tid >> 1) & (kTileRows - 1);
          st[(4 * k + 2 * h) * kStagePitch + row] = acc.x;
          st[(4 * k + 2 * h + 1) * kStagePitch + row] = acc.y;
        }
        consumer_sync(); // (every thread's partial loads of the unit were consumed before the
                         // barrier)
        { // the unit's tokens 4 k .. 4 k + 3 of the block (fc outputs; warps 0 .. 3 the commit
          // records of token 4 k + w)
          int const t = c.tid / 8, q = c.tid % 8, token = job.token0 + 32 * b + t;
          if (t >= 4 * k && t < 4 * k + 4 && token < job.token0 + job.tokens)
            write_fc(c, st, token, tile, t, q);
          if (c.misc->tokens <= kCommitRecTokens && c.warp < 4)
            write_fc_records(c, job, st, b, 4 * k + c.warp, tile);
        }
        // the unit's 2 KB of every partial (16 lines) are dead: dropped as in the quarter units
        // below
        int const dead = c.misc->tokens >= kDiscardMinTokens ? P * 16 : 0;
        for (int L = c.tid; L < dead; L += kConsumerThreads)
          discard_l2_line(reinterpret_cast<uint8_t const *>(
                              gemm_partial(c.scratch, g, gemm_pass_index(job), tile, L / 16) +
                              size_t(b) * kBlockFloats + size_t(k) * 512) +
                          size_t(L % 16) * 128);
        if (u + R < units) // the reducer's next unit rewrites the staging buffer
          consumer_sync();
      }
      for (int u = j; split && !eighth && u < units;
           u += R) { // the fc / k / v units (see fc_split)
        int const b = u >> 2, k = u & 3;
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int p0 = 0; p0 < P; p0 += kSplitRound) {
          float4 x[kSplitRound] = {};
#pragma unroll
          for (int pp = 0; pp < kSplitRound; ++pp)
            if (p0 + pp < P)
              x[pp] = __ldcg(reinterpret_cast<float4 const *>(
                                 gemm_partial(c.scratch, g, gemm_pass_index(job), tile, p0 + pp) +
                                 size_t(b) * kBlockFloats) +
                             c.tid + k * kConsumerThreads);
#pragma unroll
          for (int pp = 0; pp < kSplitRound; ++pp)
            if (p0 + pp < P) {
              acc.x += x[pp].x;
              acc.y += x[pp].y;
              acc.z += x[pp].z;
              acc.w += x[pp].w;
            }
        }
        float *st = stage_block(
            c); // float4 index q = tid + 256 k of the block: token quad q / 128, row q % 128
        {
          int const qd = c.tid + k * kConsumerThreads, quad = qd >> 7, row = qd & (kTileRows - 1);
          st[(4 * quad) * kStagePitch + row] = acc.x;
          st[(4 * quad + 1) * kStagePitch + row] = acc.y;
          st[(4 * quad + 2) * kStagePitch + row] = acc.z;
          st[(4 * quad + 3) * kStagePitch + row] = acc.w;
        }
        consumer_sync(); // (every thread's partial loads of the unit were consumed before the
                         // barrier)
        { // the unit's tokens 8 k .. 8 k + 7 of the block (fc outputs, or the k / v rows)
          int const t = c.tid / 8, q = c.tid % 8, token = job.token0 + 32 * b + t;
          if (t >= 8 * k && t < 8 * k + 8 && token < job.token0 + job.tokens) {
            if (g == kGemmFc)
              write_fc(c, st, token, tile, t, q);
            else
              write_kv(c, st, token, tile, t, q);
          }
          if (g == kGemmFc &&
              c.misc->tokens <=
                  kCommitRecTokens) // (warp w: the unit's token 8 k + w as commit records)
            write_fc_records(c, job, st, b, 8 * k + c.warp, tile);
        }
        // the unit's lines of every partial are dead (each unit is reduced once): dropped as in the
        // block path below (a unit: 4 KB, 32 lines of each partial), after the unit's outputs and
        // commit records went out (the hand-off the next stage waits for does not queue behind the
        // drops) and before the tile's arrival and the next unit's restage barrier
        int const dead = c.misc->tokens >= kDiscardMinTokens ? P * 32 : 0;
        for (int L = c.tid; L < dead; L += kConsumerThreads)
          discard_l2_line(reinterpret_cast<uint8_t const *>(
                              gemm_partial(c.scratch, g, gemm_pass_index(job), tile, L / 32) +
                              size_t(b) * kBlockFloats + size_t(k) * kConsumerThreads * 4) +
                          size_t(L % 32) * 128);
        if (u + R < units) // (the reducer's next unit restages; after its last unit the tile's
                           // barrier below orders the reads)
          consumer_sync();
      }
      if constexpr (kAhead) { // (lm_head: at most two contributors per tile, kLmAheadRound partials
                              // per block)
        constexpr int kLmAheadRound = 2;
        static_assert(sk_max_contributors(kGemmLm) <= kLmAheadRound,
                      "an lm_head block's partials load in one round");
        int const pf =
            own ? 1
                : 0; // (partial 0 of the reducer's blocks of its own tile: the kept accumulator)
        float4 x[kLmAheadRound][4];
        auto load_block = [&](int bb) {
#pragma unroll
          for (int pp = 0; pp < kLmAheadRound; ++pp)
            if (pf + pp < P) {
              float4 const *src =
                  reinterpret_cast<float4 const *>(
                      gemm_partial(c.scratch, g, gemm_pass_index(job), tile, pf + pp) +
                      size_t(bb) * kBlockFloats) +
                  c.tid;
#pragma unroll
              for (int k = 0; k < 4; ++k)
                x[pp][k] = __ldcg(src + k * kConsumerThreads);
            }
        };
        if (j < blocks)
          load_block(j);
        for (int b = j; b < blocks; b += R) {
          float4 acc[4];
#pragma unroll
          for (int k = 0; k < 4; ++k)
            acc[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
          if (own) { // partial 0 from the accumulator (the layout of the block path below)
            float v[32];
            tc_fence_after();
            tc_ld32(c.misc->tmem + (uint32_t(32 * (c.warp & 3)) << 16) + own_acc + uint32_t(32 * b),
                    v);
            tc_ld_wait();
            bool const hi = (c.warp >> 2) != 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              float4 const x0 =
                  hi ? make_float4(v[8 * k + 4], v[8 * k + 5], v[8 * k + 6], v[8 * k + 7])
                     : make_float4(v[8 * k], v[8 * k + 1], v[8 * k + 2], v[8 * k + 3]);
              acc[k].x += x0.x;
              acc[k].y += x0.y;
              acc[k].z += x0.z;
              acc[k].w += x0.w;
            }
          }
#pragma unroll
          for (int pp = 0; pp < kLmAheadRound; ++pp)
            if (pf + pp < P) {
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                acc[k].x += x[pp][k].x;
                acc[k].y += x[pp][k].y;
                acc[k].z += x[pp][k].z;
                acc[k].w += x[pp][k].w;
              }
            }
          if (b + R < blocks) // the next block's loads, in flight during this block's logits stores
            load_block(b + R);
          int const row = tile * kTileRows + (c.tid & (kTileRows - 1));
          if (row <
              kVocabShard) { // float4 index q = tid + 256 k: token quad q / 128 of row q % 128
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int const t = job.token0 + 32 * b + 4 * ((c.tid >> 7) + 2 * k);
              store_logit(c, job, t, row, acc[k].x);
              store_logit(c, job, t + 1, row, acc[k].y);
              store_logit(c, job, t + 2, row, acc[k].z);
              store_logit(c, job, t + 3, row, acc[k].w);
            }
          }
        }
      }
      for (int b = j; !kAhead && !split && b < blocks; b += R) {
        float4 acc[4];
#pragma unroll
        for (int k = 0; k < 4; ++k)
          acc[k] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        int pfirst = 0;
        if (own) { // partial 0 from the accumulator: lane quarter warp % 4 = rows 32 (warp % 4) +
                   // lane, the block's 32 token columns; float4 index tid + 256 k of the block is
                   // token quad (warp >> 2) + 2 k of the thread's row
          float v[32];
          tc_fence_after();
          tc_ld32(c.misc->tmem + (uint32_t(32 * (c.warp & 3)) << 16) + own_acc + uint32_t(32 * b),
                  v);
          tc_ld_wait();
          bool const hi = (c.warp >> 2) != 0;
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            float4 const x0 =
                hi ? make_float4(v[8 * k + 4], v[8 * k + 5], v[8 * k + 6], v[8 * k + 7])
                   : make_float4(v[8 * k], v[8 * k + 1], v[8 * k + 2], v[8 * k + 3]);
            acc[k].x += x0.x;
            acc[k].y += x0.y;
            acc[k].z += x0.z;
            acc[k].w += x0.w;
          }
          pfirst = 1;
        }
        for (int p0 = pfirst; p0 < P; p0 += kReduceRound) {
          float4 x[kReduceRound][4];
#pragma unroll
          for (int pp = 0; pp < kReduceRound; ++pp)
            if (p0 + pp < P) {
              float4 const *src =
                  reinterpret_cast<float4 const *>(
                      gemm_partial(c.scratch, g, gemm_pass_index(job), tile, p0 + pp) +
                      size_t(b) * kBlockFloats) +
                  c.tid;
#pragma unroll
              for (int k = 0; k < 4; ++k)
                x[pp][k] = __ldcg(src + k * kConsumerThreads);
            }
#pragma unroll
          for (int pp = 0; pp < kReduceRound; ++pp)
            if (p0 + pp < P) {
#pragma unroll
              for (int k = 0; k < 4; ++k) {
                acc[k].x += x[pp][k].x;
                acc[k].y += x[pp][k].y;
                acc[k].z += x[pp][k].z;
                acc[k].w += x[pp][k].w;
              }
            }
        }
        if (g == kGemmQkv) { // straight from registers: float4 index q = tid + 256
                             // k is token quad q / 128 of row q % 128
          int const col = tile * kTileRows + (c.tid & (kTileRows - 1));
          if (tile * kTileRows <
              2 * kQkPairs) { // (tile-uniform) q / k columns: QPREP's tagged words; lanes 2 i, 2 i
                              // + 1 hold the pair's columns: the even lane writes the quad's tokens
                              // 0, 1, the odd lane 2, 3
            uint64_t const tag = qk_tag(c, job.layer);
            bool const odd = (c.tid & 1) != 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              float4 const o = make_float4(__shfl_xor_sync(0xffffffffu, acc[k].x, 1),
                                           __shfl_xor_sync(0xffffffffu, acc[k].y, 1),
                                           __shfl_xor_sync(0xffffffffu, acc[k].z, 1),
                                           __shfl_xor_sync(0xffffffffu, acc[k].w, 1));
              int const t = job.token0 + 32 * b + 4 * ((c.tid >> 7) + 2 * k) + (odd ? 2 : 0);
              float const lo0 = odd ? o.z : acc[k].x, hi0 = odd ? acc[k].z : o.x,
                          lo1 = odd ? o.w : acc[k].y, hi1 = odd ? acc[k].w : o.y;
              if (t < job.token0 + job.tokens)
                st_relaxed_gpu_u64(qk_word(c.scratch, t, col / 2), tag | pack_bf16(lo0, hi0));
              if (t + 1 < job.token0 + job.tokens)
                st_relaxed_gpu_u64(qk_word(c.scratch, t + 1, col / 2), tag | pack_bf16(lo1, hi1));
            }
            continue;
          }
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            int const t = job.token0 + 32 * b + 4 * ((c.tid >> 7) + 2 * k);
            store_qkv(c, job, t, col, acc[k].x);
            store_qkv(c, job, t + 1, col, acc[k].y);
            store_qkv(c, job, t + 2, col, acc[k].z);
            store_qkv(c, job, t + 3, col, acc[k].w);
          }
          continue; // (no staging: the tile's barrier below orders every thread's loads and stores
                    // before the release)
        }
        if (g == kGemmLm) { // straight to the logits: float4 index q = tid + 256 k is token quad q
                            // / 128 of row q % 128
          int const row = tile * kTileRows + (c.tid & (kTileRows - 1));
          if (row < kVocabShard) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              int const t = job.token0 + 32 * b + 4 * ((c.tid >> 7) + 2 * k);
              store_logit(c, job, t, row, acc[k].x);
              store_logit(c, job, t + 1, row, acc[k].y);
              store_logit(c, job, t + 2, row, acc[k].z);
              store_logit(c, job, t + 3, row, acc[k].w);
            }
          }
          continue; // (no staging: the tile's barrier below orders every thread's loads and stores
                    // before the release)
        }
        // float4 index q = tid + 256 k of the block: token quad q / 128, row q % 128
        float *st = stage_block(c);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          int const qd = c.tid + k * kConsumerThreads, quad = qd >> 7, row = qd & (kTileRows - 1);
          st[(4 * quad) * kStagePitch + row] = acc[k].x;
          st[(4 * quad + 1) * kStagePitch + row] = acc[k].y;
          st[(4 * quad + 2) * kStagePitch + row] = acc[k].z;
          st[(4 * quad + 3) * kStagePitch + row] = acc[k].w;
        }
        consumer_sync(); // (every thread's partial loads of the block were consumed before the
                         // barrier)
        // the block's partials read here are dead (each block of a partial is reduced once): their
        // L2 lines are dropped without write-back. fc's drops come here in commits of more than one
        // k / v pass, after the block's output stores: the next writer of its region (the second k
        // / v pass, region 2, in this kernel) runs only behind the tile's output arrival below,
        // which follows them (release after the CTA barrier). Every other case drops after the
        // tile's release (below the tile loop body), off its path.
        bool const drop_inline = g == kGemmFc && kv_passes(c.misc->tokens) > 1;
        write_block(c, job, st, b, tile, stage);
        if (g == kGemmFc &&
            c.misc->tokens <=
                kCommitRecTokens) // (warp w: the block's tokens w, w + 8, .. as commit records)
          for (int tb = c.warp; tb < 32; tb += kConsumerWarps)
            write_fc_records(c, job, st, b, tb, tile);
        // (fc in commits of two k / v passes: the block's dead partial lines, after its output
        // stores and before the next block's restage barrier and the tile's arrival)
        int const dead = (drop_inline && c.misc->tokens >= kDiscardMinTokens)
                             ? (P - pfirst) * (kBlockFloats * 4 / 128)
                             : 0;
        for (int L = c.tid; L < dead; L += kConsumerThreads)
          discard_l2_line(reinterpret_cast<uint8_t const *>(
                              gemm_partial(c.scratch, g, gemm_pass_index(job), tile,
                                           pfirst + L / (kBlockFloats * 4 / 128)) +
                              size_t(b) * kBlockFloats) +
                          size_t(L % (kBlockFloats * 4 / 128)) * 128);
        if (b + R < blocks) // (the reducer's next block restages; after its last block the tile's
                            // barrier below orders every thread's staging-buffer reads before the
                            // buffer's next writes)
          consumer_sync();
      }
    }
    // every thread's output stores precede the CTA barrier, the arrival's release (device or system
    // scope) covers them; the SwiGLU rows are read by bulk copies (proxy fence: gate_up only; every
    // other output is read by generic loads). The release is issued by the last consumer thread (no
    // done-word poll of the next tile: those are threads 0 .. P - 1), so the warp of the next
    // tile's pollers does not wait for the release's store completion.
    if (g == kGemmGateUp)
      fence_proxy_async_global_only();
    consumer_sync();
    static_assert(sk_max_contributors(kGemmFc) < kConsumerThreads &&
                      sk_max_contributors(kGemmLm) < kConsumerThreads,
                  "the releasing thread polls no done word");
    if (c.tid == kConsumerThreads - 1) {
      if (g == kGemmKv) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(
                         kv_done_word(c.scratch, job.token0 / kKvPassTokens, tile,
                                      c.cta - sk_first_cta(g, tile, c.grid))),
                     "r"(c.epoch)
                     : "memory");
      } else {
        if (g == kGemmLm) // the tile's logits (the markov steps of the CTAs owning its vocab rows
                          // wait for this tile only)
          red_add_release_gpu(at<uint32_t>(c.arena, kLmTileCounters) + size_t(tile) * 32, 1u);
        else if (g == kGemmFc &&
                 c.misc->tokens <=
                     kCommitRecTokens) // (the outputs travel as tagged commit records,
          red_add_relaxed_gpu(
              out_counter,
              1u); // write_fc_records: nothing waits for the counter, which only keeps its count)
        else if (g != kGemmO && g != kGemmDown) // (o / down: their owners poll the tagged
                                                // reduce-scatter records; no arrival)
          red_add_release_gpu(out_counter, 1u);
      }
    }
    // The drops of the tile's dead partial blocks (block path: every kind but fc in commits of two
    // k / v passes and lm_head; a split fc / k / v tile dropped each unit's lines after its reads
    // and the unit's output stores, above), after its release; each block was read once, by this
    // CTA's threads before the barriers above. No later pass of this kernel writes the region (qkv
    // 0, o 4, gate_up 2, down 3, k / v 3 / 2, fc 2 when one k / v pass follows); its next writer
    // stores only after this kernel completed, drops included: a programmatic dependent after its
    // griddepcontrol.wait, the next call's first kernel (a plain launch, after the head kernel that
    // waited for the last layer kernel) by stream order (sync.cuh: discard_l2_line). lm_head's
    // partial lines are not dropped: it is the call's last GEMM (only the markov steps' small
    // traffic follows in the call), so no weight stream of the call would pay their write-back, and
    // its reducers start the markov steps sooner.
    if (!split && g != kGemmLm && !(g == kGemmFc && kv_passes(c.misc->tokens) > 1) && P > 1 &&
        j < R && j < blocks && c.misc->tokens >= kDiscardMinTokens) {
      int const pf = tile == own_tile
                         ? 1
                         : 0; // (partial 0 of the CTA's own blocks sat in tensor memory: no line)
      int const per = (P - pf) * (kBlockFloats * 4 / 128);
      for (int b = j; b < blocks; b += R)
        for (int L = c.tid; L < per; L += kConsumerThreads)
          discard_l2_line(reinterpret_cast<uint8_t const *>(
                              gemm_partial(c.scratch, g, gemm_pass_index(job), tile,
                                           pf + L / (kBlockFloats * 4 / 128)) +
                              size_t(b) * kBlockFloats) +
                          size_t(L % (kBlockFloats * 4 / 128)) * 128);
    }
  }
}

// The CTA's arrival on the stage-done counter of its o / down pass (stage `stage`: the pass read
// its operands, the activation rows of the stage before), by the MMA-issuing thread once every MMA
// it issued retired -- the `done` barrier of its last stage item (the commits complete in issue
// order; a CTA without stages of the pass waits for its last earlier MMA); `item` is that thread's
// ring item count after the pass. One arrival per call and stage. The thread stores nothing to
// global memory, so the release waits for no store; it is cumulative over what precedes it: the
// pass's operand copies (complete before their MMAs were issued) and, through the activation
// counter its B stream acquired, the CTA's row part of the stage before (the residual's last
// writer). The thread passed griddepcontrol.wait at the kernel's entry.
__device__ __forceinline__ void stage_done_arrive(SmemMisc *misc, uint8_t *arena, uint32_t item,
                                                  int stage) {
  if (item > 0u)
    mbar_wait(done_bar(misc, item - 1u), done_parity(item - 1u));
  red_add_release_gpu(counter(arena, kCntLlDone + stage), 1u);
}

// ---- the pass (consumer warps) ----
// Runs the CTA's segments of the pass: waits for each tile segment's MMAs, then its partial /
// direct epilogue (a partial's done word is released right after the partial) and frees the
// accumulator. `item` is the kernel's ring item counter (advanced by the stages of this CTA's
// range); the worker warps run gemm_stream / gemm_stream_b / gemm_issue_pass with the same
// geometry. `stage` tags the TP-sum generation of o / down outputs; `out_counter` receives one
// arrival per (CTA, tile). `segments` counts the kernel's segments (every consumer thread's own
// copy, like the issuer's: no CTA barrier around the count).
// (`kAhead`: the head kernel's lm_head pass, see gemm_finalize)
// `kSharedTiles`: every CTA's stream-K range of the job's GEMM is shorter than a tile at any
// supported grid (its longest range, ceil(stages / grid) <= ceil(stages / kMinGrid), stays below a
// tile's stages), so no range covers a whole tile and every tile has several contributors (the
// layer GEMMs and the commit's fc, k / v and layer-0 qkv; not lm_head): the one-contributor
// (direct) epilogue is not compiled into those kernels' passes (code they would never run).
template <int g> constexpr bool tiles_shared() {
  return (gemm_total_stages(g) + kMinGrid - 1) / kMinGrid < gemm_stages(g);
}
static_assert(tiles_shared<kGemmQkv>() && tiles_shared<kGemmO>() && tiles_shared<kGemmGateUp>() &&
                  tiles_shared<kGemmDown>() && tiles_shared<kGemmFc>() && tiles_shared<kGemmKv>() &&
                  !tiles_shared<kGemmLm>(),
              "every tile of the layer and commit GEMMs has several contributors");
template <bool kAhead = false, bool kSharedTiles = false>
__device__ void gemm_pass(Ctx &c, GemmJob const &job, uint32_t &item, uint32_t &segments, int stage,
                          uint32_t *out_counter) {
  int const g = job.g, S = gemm_stages(g);
  Range const r = sk_range(g, c.cta, c.grid);
  TmemPlan const tp = tmem_plan(job.tokens, !gemm_bf16(g));
  bool const dbuf = acc_dbuf(c.misc);
  uint32_t const col1 = acc_dbuf_col(c.misc);
  int own_tile = -1;
  uint32_t own_acc = 0u, own_seg = 0u;
  int s = r.s0;
  while (s < r.s1) {
    int const tile = s / S;
    int const seg_end = (tile + 1) * S < r.s1 ? (tile + 1) * S : r.s1;
    int const nst = seg_end - s;
    // the segment's accumulator is complete once the issuer's segment commit landed
    uint32_t const seg = segments++;
    uint32_t const acc = acc_col(seg, dbuf, col1);
    mbar_wait(smem_u32(&c.misc->segbar[seg & 1u]), (seg >> 1) & 1u);
    int const P = sk_contributors(g, tile, c.grid);
    if (!kSharedTiles && P == 1) {
      gemm_epilogue_direct(c, job, tile, tp, stage, acc);
      acc_release_warp(c, seg); // the accumulator reads precede the first MMA of the next segment
                                // using these columns
    } else {
      int const j = c.cta - sk_first_cta(g, tile, c.grid);
      // contributor 0 of the tile in its range's last segment keeps the accumulator until its
      // finalize read it (not in a split fc / k / v tile: its reducers read partial 0 from the
      // scratch like the others)
      bool const keep = j == 0 && seg_end == r.s1 && !fc_split(g, tile, c.grid, (tp.n + 31) / 32);
      if (keep) {
        own_tile = tile;
        own_acc = acc;
        own_seg = seg;
      }
      gemm_write_partial(c, job, tile, j, tp, acc, seg,
                         keep ? sk_reducers(g, tile, c.grid)
                              : 0); // (otherwise released per warp after its loads)
      // a kept accumulator of a one-block tile is the whole partial 0 and only its own finalize
      // reads it: no stores, no done word (the finalize does not wait for it either)
      if (!(keep && (tp.n + 31) / 32 == 1)) {
        consumer_sync(); // every thread's partial stores precede the done word (its release is
                         // cumulative over the barrier)
        if (c.tid == kConsumerThreads - 1) // (the last consumer thread; its release is cumulative
                                           // over every thread's partial stores before the barrier)
          asm volatile("st.release.gpu.global.u32 [%0], %1;" ::"l"(
                           gemm_done_word(c.scratch, g, gemm_pass_index(job), tile, j)),
                       "r"(c.epoch)
                       : "memory");
      }
    }
    tc_fence_after();
    item += uint32_t(nst);
    s = seg_end;
  }
  // (o / down: the CTA's stage-done arrival is the MMA-issuing thread's, stage_done_arrive)
  gemm_finalize<kAhead>(c, job, tp, stage, out_counter, own_tile, own_acc);
  if (own_tile >= 0) { // the kept accumulator was read: the first MMA of the next segment using
                       // these columns may overwrite it
    acc_release_warp(c, own_seg);
    tc_fence_after();
  }
}

} // namespace
} // namespace dspark_draft
