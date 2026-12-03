#pragma once
// The non-GEMM phases of the multi-request draft backbone (consumer warps): embedding, TP4 sum +
// residual + Gemma RMSNorm + MXFP8, the qkv epilogue (q/k norm, RoPE, cache write), attention, its
// combine, and the gate_up / o / down epilogues.

#include "src/draft_gemm.cuh"

namespace DRAFT_NS::kernels {
namespace {

constexpr float kSoftmaxScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;
constexpr float kNegInf = -__builtin_huge_valf();

__device__ __forceinline__ Control *control(uint8_t *smem) {
  return reinterpret_cast<Control *>(smem + kControl);
}

// Sum of a value over the 256 consumer threads (warp shuffles, then the warp partials in warp
// order).
__device__ __forceinline__ float block_sum(Control *ctl, float v, int tid) {
  for (int mask = 16; mask > 0; mask >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  consumer_sync();
  if ((tid & 31) == 0)
    ctl->red[tid >> 5] = v;
  consumer_sync();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    total += ctl->red[w];
  return total;
}

// Row n of the call is owned by rank n % TP (its TP4 sums, residual and norms); rank r owns rows r
// + TP k.
__device__ __forceinline__ int row_owner(int n) { return n % TP; }
__device__ __forceinline__ int owned_rows(Call const &c, int rank) {
  return (c.rows - rank + TP - 1) / TP;
}

// Pieces m - 1 and m (m odd) of row n into every rank's gather inbox: the thread's two code words
// as one self-validating word, the warp's two scale words (lane 0) as another; an even piece is
// held for its odd partner.
__device__ __forceinline__ void gather_pair(Args const &a, int n, int tid, int m, uint32_t codes,
                                            uint32_t word, uint32_t &held_codes,
                                            uint32_t &held_word) {
  if ((m & 1) == 0) {
    held_codes = codes;
    held_word = word;
    return;
  }
#pragma unroll
  for (int r = 0; r < TP; ++r) {
    uint8_t *const g = a.arena[r] + kGather + size_t(n) * kGatherRow;
    st_sv(g + size_t((m >> 1) * kConsumers + tid) * 8, held_codes, codes);
    if ((tid & 31) == 0)
      st_sv(g + size_t(kGatherCodeWords + (m >> 1) * 8 + (tid >> 5)) * 8, held_word, word);
  }
}

// ===== the all-gather's unpack: CTA u polls rows u, u + kGrid, ... of this rank's gather inbox
// (self-validating words, cleared back to 0 by the same thread once read) and writes them into the
// GEMM input `act` (E4M3 rows, scale panels); then this rank's `ready` counter (GPU scope: the
// GEMM's producers) and, off the critical path, every rank's `done` counter (system scope after the
// boundary's inbox clears: the next pushes acquire it) =====
__device__ void unpack_rows(Args const &a, Call const &c, int tid, size_t act,
                            uint32_t *ready_counter, int done_layer, int done_phase) {
  constexpr int kPieces = H / 4 / kConsumers;
  static_assert(kPieces == 6 && RCAP <= 2 * kGrid);
  uint8_t *const arena = own_arena(a);
  int const lane = tid & 31, warp = tid >> 5;
  // the CTA's rows u and u + kGrid (a call has at most 2 kGrid rows): every word of both polled in
  // one pass
  int const n0 = int(blockIdx.x), rows = n0 + kGrid < c.rows ? 2 : n0 < c.rows ? 1 : 0;
  if (rows > 0) {
    auto code_word = [&](int q, int i) {
      return arena + kGather + size_t(n0 + q * kGrid) * kGatherRow +
             size_t(i * kConsumers + tid) * 8;
    };
    auto scale_word = [&](int q, int i) {
      return arena + kGather + size_t(n0 + q * kGrid) * kGatherRow +
             size_t(kGatherCodeWords + i * 8 + warp) * 8;
    };
    uint64_t w[2][3], sw[2][3];
    bool ready = true;
    auto poll = [&]() {
      ready = true;
#pragma unroll
      for (int q = 0; q < 2; ++q)
#pragma unroll
        for (int i = 0; i < 3; ++i) {
          w[q][i] = q < rows ? ld_sv(code_word(q, i)) : 1ull;
          sw[q][i] = q < rows && lane == 0 ? ld_sv(scale_word(q, i)) : 1ull;
          ready &= w[q][i] != 0 && sw[q][i] != 0;
        }
    };
    // one copy of the poll (the retries are part of the hot path)
    // no sleep between polls: a poll is one L2 round trip, and the wake-up latency of a sleep is on
    // the critical path
#pragma unroll 1
    do {
      poll();
    } while (!ready);
#pragma unroll
    for (int q = 0; q < 2; ++q) {
      if (q >= rows)
        break;
      int const n = n0 + q * kGrid;
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        int const col = 4 * (tid + kConsumers * m);
        uint64_t const cw = ~w[q][m >> 1], sv = ~sw[q][m >> 1];
        *reinterpret_cast<uint32_t *>(arena + act + size_t(n) * H + col) =
            uint32_t(m & 1 ? cw >> 32 : cw);
        if (lane == 0)
          *reinterpret_cast<uint32_t *>(arena + act + size_t(NCAP) * H +
                                        panel_offset(n, col / SB)) =
              uint32_t(m & 1 ? sv >> 32 : sv);
      }
#pragma unroll
      for (int i = 0; i < 3; ++i) {
        clear_sv(code_word(q, i));
        if (lane == 0)
          clear_sv(scale_word(q, i));
      }
    }
  }
  // the GEMM reads the rows through TMA (every writing thread fences before the release)
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(ready_counter, 1u);
  // the boundary's clears (this CTA's norm and unpack, and the embedding's residual rows) go to
  // producer warp 3, which publishes them at system scope (publish_done)
  done_arrive(done_phase == kPhDone2);
}

// ===== embedding + the first input norm: the rank owning a row's id (rank 0 for ids outside the
// vocabulary: zeros, the TP sum of four empty partials) starts the row's residual stream at the row
// owner and normalizes the row itself (Gemma RMSNorm of the exact BF16 embedding row, MXFP8 into
// the four ranks' qkv input); thread i owns the 4-column pieces i + 256 m (as in the norms). Every
// CTA then counts on the four ranks' input counter of layer 0 =====
__device__ void embedding_norm(Args const &a, Call const &c, uint8_t *smem, int tid,
                               uint32_t generation) {
  static_assert(RCAP <= 2 * kGrid);
  constexpr int kPieces = H / 4 / kConsumers;
  Control *ctl = control(smem);
  uint16_t const *weight = a.layer[0].input_norm;
#pragma unroll 1
  for (int n = int(blockIdx.x); n < c.rows; n += kGrid) {
    int64_t const id = a.input_ids[n];
    bool const valid = id >= 0 && id < int64_t(TP) * a.vocab_rows;
    int const owner = valid ? int(id / a.vocab_rows) : 0;
    if (owner != a.rank)
      continue;
    uint2 const *src = reinterpret_cast<uint2 const *>(
        a.embed + size_t(valid ? id - int64_t(owner) * a.vocab_rows : 0) * H);
    uint2 e[kPieces], wv[kPieces];
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      e[m] = valid ? __ldg(src + tid + kConsumers * m) : make_uint2(0, 0);
      wv[m] = __ldg(reinterpret_cast<uint2 const *>(weight) + tid + kConsumers * m);
    }
    uint16_t *residual =
        reinterpret_cast<uint16_t *>(a.arena[row_owner(n)] + kResidual) + size_t(n) * H;
    float x[kPieces][4];
    float ss = 0.f;
    uint32_t held_codes = 0, held_word = 0;
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      uint32_t const w[2] = {e[m].x, e[m].y};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        x[m][2 * j] = __uint_as_float(w[j] << 16);
        x[m][2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j)
        ss = fmaf(x[m][j], x[m][j], ss);
      *reinterpret_cast<uint2 *>(residual + 4 * (tid + kConsumers * m)) = e[m];
    }
    // the norm weights in flight across the block sum
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
      wv[m] = __ldg(reinterpret_cast<uint2 const *>(weight + 4 * (tid + kConsumers * m)));
    float const factor = rsqrtf(block_sum(ctl, ss, tid) / float(H) + a.eps);
    // one copy of the per-piece code: piece m sits in slot 0 of the register arrays, which shift
    // down by one per piece
#pragma unroll 1
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
      uint32_t const ww[2] = {wv[0].x, wv[0].y};
      float y[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        y[2 * j] = bf16r((x[0][2 * j] * factor) * (1.f + __uint_as_float(ww[j] << 16)));
        y[2 * j + 1] =
            bf16r((x[0][2 * j + 1] * factor) * (1.f + __uint_as_float(ww[j] & 0xffff0000u)));
      }
#pragma unroll
      for (int q = 0; q + 1 < kPieces; ++q) {
        wv[q] = wv[q + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          x[q][j] = x[q + 1][j];
      }
      float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      float inv;
      uint32_t const scale = uint32_t(e8m0_from_amax(amax, &inv));
      uint32_t const codes =
          to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16);
      // the four scale codes of the warp's 128 columns (lanes 0, 8, 16, 24) in one panel word
      uint32_t const word = scale | (__shfl_down_sync(0xffffffffu, scale, 8) << 8) |
                            (__shfl_down_sync(0xffffffffu, scale, 16) << 16) |
                            (__shfl_down_sync(0xffffffffu, scale, 24) << 24);
      gather_pair(a, n, tid, m, codes, word, held_codes, held_word);
    }
  }
  // the residual rows (row owners' arenas) and the gathered rows are published by the unpack's
  // releases
}

// ===== row norm (the owner's rows): (TP4 sum +) residual + Gemma RMSNorm, then MXFP8 into the four
// ranks' `act` (or the BF16 output: this rank's `out` and the peers' out inboxes) ===== Stage 0:
// the embedding row starts the residual stream. Otherwise x = bf16(rank-ordered FP32 sum of the
// four BF16 partials) + residual (unrounded) feeds the norm and the residual keeps bf16(x). Thread
// i owns the 4-column pieces i + 256 m (m < 6); a 32-column scale group is the pieces of eight
// consecutive lanes, a warp's piece the 128 columns of one scale word. Every CTA then counts on the
// four ranks' `done` (layer, phase) counters.
__device__ void norm_rows(Args const &a, Call const &c, uint8_t *smem, int tid, size_t inbox,
                          uint16_t const *weight, bool output) {
  constexpr int kPieces = H / 4 / kConsumers;
  uint8_t *const arena = own_arena(a);
  Control *ctl = control(smem);
  int const owned = owned_rows(c, a.rank);
  for (int k = int(blockIdx.x); k < owned; k += kGrid) {
    int const n = a.rank + TP * k;
    consumer_sync();
    uint16_t *residual = reinterpret_cast<uint16_t *>(arena + kResidual) + size_t(n) * H;
    // every load of the row in flight at once (the residual stores below would otherwise order each
    // piece's loads after the previous piece's store: one L2 round trip per piece); the four
    // senders' LL elements of the piece are polled until every lane is written (no flag, no fence:
    // the payload is its own flag), then reset
    uint2 pv[kPieces][TP], rv[kPieces], wv[kPieces];
    auto ll_word = [&](int m, int r) {
      return arena + inbox + ((size_t(r) * NCAP + n) * H + 4 * (tid + kConsumers * m)) * 2;
    };
    // the norm weights into L1 while the senders' words are polled (loaded across the block sum
    // below)
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
      asm volatile("prefetch.global.L1 [%0];" ::"l"(weight + 4 * (tid + kConsumers * m)));
    // layer 0's residual rows come from the ranks owning the ids
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
      rv[m] = __ldcg(reinterpret_cast<uint2 const *>(residual + 4 * (tid + kConsumers * m)));
    // one copy of the poll (the retries are part of the hot path)
#pragma unroll 1
    for (;;) {
      uint64_t zero = 0;
#pragma unroll
      for (int m = 0; m < kPieces; ++m)
#pragma unroll
        for (int r = 0; r < TP; ++r) {
          uint64_t const e = ld_ll(ll_word(m, r));
          zero |= ll_zero_bits(e);
          pv[m][r] = ll_value(e);
        }
      if (ll_all_ready(zero))
        break;
    }
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
#pragma unroll
      for (int r = 0; r < TP; ++r)
        ll_reset(ll_word(m, r));
    float x[kPieces][4];
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
      float v[4];
      {
        float sum[4];
#pragma unroll
        for (int r = 0; r < TP; ++r) {
          uint32_t const w[2] = {pv[m][r].x, pv[m][r].y};
#pragma unroll
          for (int j = 0; j < 2; ++j) {
            float const lo = __uint_as_float(w[j] << 16), hi = __uint_as_float(w[j] & 0xffff0000u);
            sum[2 * j] = r ? sum[2 * j] + lo : lo;
            sum[2 * j + 1] = r ? sum[2 * j + 1] + hi : hi;
          }
        }
        uint32_t const rw[2] = {rv[m].x, rv[m].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          v[2 * j] = bf16r(sum[2 * j]) + __uint_as_float(rw[j] << 16);
          v[2 * j + 1] = bf16r(sum[2 * j + 1]) + __uint_as_float(rw[j] & 0xffff0000u);
        }
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        x[m][j] = v[j];
        ss = fmaf(v[j], v[j], ss);
      }
      if (!output)
        *reinterpret_cast<uint2 *>(residual + col) =
            make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]));
    }
    // the norm weights in flight across the block sum
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
      wv[m] = __ldg(reinterpret_cast<uint2 const *>(weight + 4 * (tid + kConsumers * m)));
    float const factor = rsqrtf(block_sum(ctl, ss, tid) / float(H) + a.eps);
    uint32_t held_codes = 0, held_word = 0;
    // one copy of the per-piece code: piece m sits in slot 0 of the register arrays, which shift
    // down by one per piece
#pragma unroll 1
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
      uint32_t const ww[2] = {wv[0].x, wv[0].y};
      float y[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        y[2 * j] = bf16r((x[0][2 * j] * factor) * (1.f + __uint_as_float(ww[j] << 16)));
        y[2 * j + 1] =
            bf16r((x[0][2 * j + 1] * factor) * (1.f + __uint_as_float(ww[j] & 0xffff0000u)));
      }
#pragma unroll
      for (int q = 0; q + 1 < kPieces; ++q) {
        wv[q] = wv[q + 1];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          x[q][j] = x[q + 1][j];
      }
      if (output) {
        uint2 const bits = make_uint2(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]));
        *reinterpret_cast<uint2 *>(a.out + size_t(n) * H + col) = bits;
#pragma unroll
        for (int r = 0; r < TP; ++r)
          if (r != a.rank)
            st_ll(a.arena[r] + kOutInbox + (size_t(n) * H + col) * 2, bits.x, bits.y);
        continue;
      }
      float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      float inv;
      uint32_t const scale = uint32_t(e8m0_from_amax(amax, &inv));
      uint32_t const codes =
          to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16);
      // the four scale codes of the warp's 128 columns (lanes 0, 8, 16, 24) in one panel word
      uint32_t const word = scale | (__shfl_down_sync(0xffffffffu, scale, 8) << 8) |
                            (__shfl_down_sync(0xffffffffu, scale, 16) << 16) |
                            (__shfl_down_sync(0xffffffffu, scale, 24) << 24);
      gather_pair(a, n, tid, m, codes, word, held_codes, held_word);
    }
  }
}

// ===== the final rows of the other owners: copied from this rank's out inbox into `out` =====
__device__ void gather_output(Args const &a, Call const &c, int tid) {
  uint8_t *const arena = own_arena(a);
  constexpr int kPieces = H / 4 / kConsumers;
  for (int n = int(blockIdx.x); n < c.rows; n += kGrid) {
    if (row_owner(n) == a.rank)
      continue;
    uint8_t *const src = arena + kOutInbox + size_t(n) * H * 2;
    uint2 v[kPieces];
    bool ready;
#pragma unroll 1
    do {
      uint64_t zero = 0;
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        uint64_t const e = ld_ll(src + size_t(tid + kConsumers * m) * 8);
        zero |= ll_zero_bits(e);
        v[m] = ll_value(e);
      }
      ready = ll_all_ready(zero);
    } while (!ready);
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      ll_reset(src + size_t(tid + kConsumers * m) * 8);
      reinterpret_cast<uint2 *>(a.out + size_t(n) * H)[tid + kConsumers * m] = v[m];
    }
  }
}

// ===== qkv epilogue: the split's rows of its tile (q head t < 16, k 16, v 17) reduced, BF16; q / k
// get the per-head Gemma norm and NeoX RoPE (dims 0-63); q to the arena, k / v to the layer's
// caches ===== Warp w takes rows first + w, + 8, ...; lane l holds dims 4 l .. 4 l + 3 (the RoPE
// partner of dims 0-31 sits in lane l ^ 8).
__device__ void qkv_epilogue(Args const &a, Call const &c, uint8_t *smem, int tid, int layer, int u,
                             uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(kQkv), split = u % gemm_splits(kQkv);
  int first, last;
  split_rows(c, kQkv, split, first, last);
  LayerArgs const &l = a.layer[layer];
  int const warp = tid >> 5, lane = tid & 31;
  bool const normed = tile <= QH;
  uint16_t const *norm_w = tile < QH ? l.q_norm : l.k_norm;
  // The step inputs of the warp's rows (first + warp + 8 k, k < 4: a split has at most 28 rows)
  // ahead of the tile wait: the norm weights, the RoPE table entries (positions, then the table)
  // and the cache slots.
  static_assert((RCAP + gemm_splits(kQkv) - 1) / gemm_splits(kQkv) <= 32);
  bool const rope = normed && lane < 16;
  uint2 const wv =
      normed ? __ldg(reinterpret_cast<uint2 const *>(norm_w + 4 * lane)) : make_uint2(0, 0);
  // rows past the split's last load the last row's inputs again (never used)
  int64_t pos[4], slot[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    int const n = min(first + warp + 8 * k, last - 1);
    pos[k] = rope ? __ldg(a.positions + n) : 0;
    slot[k] = tile >= QH ? __ldg(a.slot_mapping + n) : 0;
  }
  float4 cs[4], sn[4];
#pragma unroll
  for (int k = 0; k < 4; ++k) {
    cs[k] = make_float4(0.f, 0.f, 0.f, 0.f);
    sn[k] = cs[k];
    if (rope) {
      float const *table = a.cos_sin + size_t(pos[k]) * ROT + 4 * (lane & 7);
      cs[k] = __ldg(reinterpret_cast<float4 const *>(table));
      sn[k] = __ldg(reinterpret_cast<float4 const *>(table + ROT / 2));
    }
  }
  // the splits' self-validating partial words of row n, dims 4 lane .. 4 lane + 3
  constexpr int kSplits = gemm_splits(kQkv);
  float *const pbase = reinterpret_cast<float *>(arena + kPartials) + 4 * lane;
  auto pword = [&](int n, int q) { return pbase + (size_t(tile * kSplits + q) * NCAP + n) * 128; };
  // two rows per warp in flight: both rows' words are polled (until every word is written) before
  // the first row's stores; rows past the split load nothing
  constexpr int kRows = 2;
#pragma unroll 1
  for (int n0 = first + warp; n0 < last; n0 += 8 * kRows) {
    float4 part[kRows];
    {
      uint4 w[2][kSplits];
      // one copy of the poll (the retries are part of the hot path): every word until written
#pragma unroll 1
      for (;;) {
        uint32_t ready = ~0u;
#pragma unroll
        for (int r = 0; r < 2; ++r)
#pragma unroll
          for (int q = 0; q < kSplits; ++q) {
            w[r][q] = n0 + 8 * r < last ? ld_gemm_partial4(pword(n0 + 8 * r, q))
                                        : make_uint4(1u, 1u, 1u, 1u);
            ready = partial_min(ready, w[r][q]);
          }
        if (ready != 0u)
          break;
      }
#pragma unroll
      for (int r = 0; r < 2; ++r) {
        // the split sums in split order (as one row at a time), then the words back to 0
        float4 sum = partial_value(w[r][0]);
#pragma unroll
        for (int q = 1; q < kSplits; ++q) {
          float4 const v = partial_value(w[r][q]);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
        part[r] = sum;
        if (n0 + 8 * r < last)
#pragma unroll
          for (int q = 0; q < kSplits; ++q)
            clear_partial4(pword(n0 + 8 * r, q));
      }
    }
    // one copy of the per-row code: row r sits in slot 0 of the arrays, which shift down by one per
    // row
#pragma unroll 1
    for (int r = 0; r < kRows; ++r) {
      int const n = n0 + 8 * r;
      if (n >= last)
        break;
      float4 const pr = part[0], cr = cs[0], sr = sn[0];
      int64_t const slot_r = slot[0];
#pragma unroll
      for (int q = 0; q + 1 < kRows; ++q)
        part[q] = part[q + 1];
#pragma unroll
      for (int k = 0; k < 3; ++k) {
        cs[k] = cs[k + 1];
        sn[k] = sn[k + 1];
        slot[k] = slot[k + 1];
      }
      float v[4] = {bf16r(pr.x), bf16r(pr.y), bf16r(pr.z), bf16r(pr.w)};
      if (normed) {
        float ss = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j)
          ss = fmaf(v[j], v[j], ss);
        for (int mask = 16; mask > 0; mask >>= 1)
          ss += __shfl_xor_sync(0xffffffffu, ss, mask);
        float const factor = rsqrtf(ss / float(HD) + a.eps);
        uint32_t const ww[2] = {wv.x, wv.y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          v[2 * j] = (v[2 * j] * factor) * (1.f + __uint_as_float(ww[j] << 16));
          v[2 * j + 1] = (v[2 * j + 1] * factor) * (1.f + __uint_as_float(ww[j] & 0xffff0000u));
        }
        // NeoX rotation of dims [0, 64): x1 = dims d < 32, x2 = d + 32 (lanes 0-7 and 8-15).
        float partner[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          partner[j] = __shfl_xor_sync(0xffffffffu, v[j], 8);
        if (lane < 16) {
          float const cv[4] = {cr.x, cr.y, cr.z, cr.w}, sv[4] = {sr.x, sr.y, sr.z, sr.w};
#pragma unroll
          for (int j = 0; j < 4; ++j)
            v[j] = lane < 8 ? v[j] * cv[j] - partner[j] * sv[j] : v[j] * cv[j] + partner[j] * sv[j];
        }
      }
      uint2 const bits = make_uint2(pack_bf16(v[0], v[1]), pack_bf16(v[2], v[3]));
      if (tile < QH) {
        *reinterpret_cast<uint2 *>(arena + kQ + (size_t(n) * OK + tile * HD + 4 * lane) * 2) = bits;
        continue;
      }
      if (control(smem)->writes[n])
        *reinterpret_cast<uint2 *>((tile == QH ? l.k_cache : l.v_cache) + size_t(slot_r) * HD +
                                   4 * lane) = bits;
    }
  }
  // attention reads the Q rows and the cache rows through TMA (the items of the split's rows wait
  // for its counter)
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(counter(arena, layer, kPhPrep + split), 1u);
}

// The CTA's attention work item of the call (item u; at most one per CTA): request and segment, or
// -1.
__device__ __forceinline__ int attention_request(Control const *ctl, int requests, int u) {
  if (u >= ctl->item_base[requests])
    return -1;
  int b = 0;
  while (ctl->item_base[b + 1] <= u)
    ++b;
  return b;
}
// Warp 4, once per call: the slot of the first key of every chunk of the CTA's item (a chunk lies
// inside one page).
__device__ void attention_plan(Args const &a, Call const &c, Control const *ctl, uint8_t *smem,
                               int lane) {
  int const b = attention_request(ctl, c.requests, int(blockIdx.x));
  if (b < 0)
    return;
  int const s = int(blockIdx.x) - ctl->item_base[b], span = ctl->span;
  int const first = ctl->chunk0[b] + s * span, count = min(span, ctl->chunks[b] - s * span);
  int *const rows = reinterpret_cast<int *>(smem + kAttnRows);
  int32_t const *table = a.page_table + size_t(b) * a.page_stride;
  for (int i = lane; i < count; i += 32) {
    int const pos = 64 * (first + i);
    rows[i] = __ldg(table + (pos >> 7)) * PAGE + (pos & 127);
  }
  __syncwarp();
}
// Warp 4 lane 0, at the start of a layer: the K and V rows of every chunk of the CTA's attention
// item into L2 (the attention streams them from L2 after the qkv phase; the block's own rows are
// written meanwhile, L2 stays coherent).
__device__ void attention_prefetch(KernelArgs const &k, Call const &c, Control const *ctl,
                                   uint8_t *smem, int layer) {
  int const b = attention_request(ctl, c.requests, int(blockIdx.x));
  if (b < 0)
    return;
  int const s = int(blockIdx.x) - ctl->item_base[b], span = ctl->span;
  int const count = min(span, ctl->chunks[b] - s * span);
  int const *const rows = reinterpret_cast<int const *>(smem + kAttnRows);
#pragma unroll 1
  for (int i = 0; i < count; ++i) {
    tma_prefetch_3d(&k.maps.map[kMapK + layer], 0, rows[i], 0);
    tma_prefetch_3d(&k.maps.map[kMapV + layer], 0, rows[i], 0);
  }
}
// ===== attention: work item = up to `span` consecutive 64-position chunks of request b's window
// (one wave of items for the whole call); the request's 112 query rows (t * 16 + h; MMA rows
// 112-127 are padding) as one M128 tile, flash form over the chunks (FP32 running max / sum, P =
// exp2(S - max) rounded to BF16 for PV). The chunks go to two independent softmax streams by the
// parity of their call-wide chunk index g: consumer warps 0-3 take the even and warps 4-7 the odd
// chunks (thread = row of the warp's TMEM lane quarter), each with its own running max / sum and
// its own TMEM output (O[g % 2]); the two are merged at the end of the item. Producer warp 2 lane 0
// streams Q and the chunks' K / V (TMA, kAttnStages-deep rings each); producer warp 3 (one elected
// lane) issues S = Q K^T into four TMEM S/P buffers (three chunks ahead of PV) and O += P V (P from
// TMEM, written over its S; V MN-major) once a chunk's P is written. The softmax threads also zero
// the V rows of a chunk outside the window. A CTA serves the same item in every layer, so the layer
// gives the call-wide chunk index g (the stage and buffer barrier parities) and the item barrier
// parities. The unnormalized output and the row stats go to the item's partial in the arena. =====
// The CTA's attention item of the call (item blockIdx.x, at most one per CTA): its chunk range;
// false if none.
__device__ __forceinline__ bool attention_range(Control const *ctl, int requests, int &b,
                                                int &first, int &count) {
  b = attention_request(ctl, requests, int(blockIdx.x));
  if (b < 0)
    return false;
  int const s = int(blockIdx.x) - ctl->item_base[b], span = ctl->span;
  first = ctl->chunk0[b] + s * span;
  count = min(span, ctl->chunks[b] - s * span);
  return true;
}

// Producer warp 2 lane 0, after the layer's qkv activations: Q and the chunks' K / V once the qkv
// epilogues of the request's rows published (Q rows and the block's cache rows), each into its ring
// once the stage's previous reader retired. V runs three chunks behind K (PV of a chunk is issued
// three chunks after its S).
__device__ void attention_loads(KernelArgs const &k, Call const &c, uint8_t *smem, int layer,
                                uint32_t generation) {
  int b, first, count;
  if (!attention_range(control(smem), c.requests, b, first, count))
    return;
  int const *const rows = reinterpret_cast<int const *>(smem + kAttnRows);
  uint32_t const k_full = smem_address(smem + kBarAttnKFull),
                 k_free = smem_address(smem + kBarAttnKFree);
  uint32_t const v_full = smem_address(smem + kBarAttnVFull),
                 v_free = smem_address(smem + kBarAttnVFree);
  // the stages overlay the activation ring and the S buffers the GEMM scale columns: this CTA's qkv
  // MMAs retired (GEMM phase 4 layer of the done barrier; its next phase needs this thread's o_proj
  // pages)
  wait_bar(smem_address(smem + kBarDone), (4 * layer) & 1);
  // the qkv epilogues of the request's rows (Q rows and the block's cache rows): the one or two K
  // splits holding rows 7 b .. 7 b + 6 (split_rows), each counted by its gemm_tiles(kQkv) units
  {
    static_assert(gemm_tiles(kQkv) * gemm_splits(kQkv) == kGrid);
    uint8_t *const arena = own_arena(k.a);
    int const per = (c.rows + gemm_splits(kQkv) - 1) / gemm_splits(kQkv);
    int const s1 = (ROWS * b) / per, s2 = (ROWS * b + ROWS - 1) / per;
    wait_gpu(counter(arena, layer, kPhPrep + s1), uint32_t(gemm_tiles(kQkv)) * generation);
    if (s2 != s1)
      wait_gpu(counter(arena, layer, kPhPrep + s2), uint32_t(gemm_tiles(kQkv)) * generation);
  }
  asm volatile("fence.proxy.async.global;" ::
                   : "memory"); // Q and the block's cache rows came from generic stores
  expect_bytes(smem_address(smem + kBarAttnQ), kAttnQBytes);
  tma_load_3d(smem + kAttnQ, &k.maps.map[kMapQ], 0, 112 * b, 0, smem_address(smem + kBarAttnQ));
  CUtensorMap const *const mk = &k.maps.map[kMapK + layer], *const mv = &k.maps.map[kMapV + layer];
  int const g0 = layer * count;
#pragma unroll 1
  for (int i = 0; i < count + 3; ++i) {
    if (i < count) {
      int const g = g0 + i, st = g % kAttnStages;
      wait_bar(k_free + 8 * st, ((g / kAttnStages) & 1) ^ 1);
      expect_bytes(k_full + 8 * st, kAttnStageBytes);
      tma_load_3d_ef(smem + kAttnK + st * kAttnStageBytes, mk, 0, rows[i], 0, k_full + 8 * st);
    }
    if (i >= 3) {
      int const g = g0 + i - 3, st = g % kAttnStages;
      wait_bar(v_free + 8 * st, ((g / kAttnStages) & 1) ^ 1);
      expect_bytes(v_full + 8 * st, kAttnStageBytes);
      tma_load_3d_ef(smem + kAttnV + st * kAttnStageBytes, mv, 0, rows[i - 3], 0, v_full + 8 * st);
    }
  }
}

// Producer warp 3 (one elected lane), once the layer's Q landed: step t issues the PV
// of chunk t - 3, then the S of chunk t (S into S/P buffer g % 4 once its K landed and the buffer's
// previous PV retired; PV into O[g % 2] once the chunk's V landed and its P is written).
__device__ void attention_mma(Call const &c, uint8_t *smem, uint32_t tmem, int layer) {
  int b, first, count;
  if (!attention_range(control(smem), c.requests, b, first, count))
    return;
  if (elect_one()) {
    uint32_t const k_full = smem_address(smem + kBarAttnKFull),
                   k_free = smem_address(smem + kBarAttnKFree);
    uint32_t const v_full = smem_address(smem + kBarAttnVFull),
                   v_free = smem_address(smem + kBarAttnVFree);
    uint32_t const s_full = smem_address(smem + kBarAttnSFull),
                   s_free = smem_address(smem + kBarAttnSFree);
    uint32_t const p_full = smem_address(smem + kBarAttnPFull),
                   o_done = smem_address(smem + kBarAttnODone);
    uint8_t *const sq = smem + kAttnQ;
    int const g0 = layer * count;
    wait_bar(smem_address(smem + kBarAttnQ), layer & 1);
#pragma unroll 1
    for (int t = 0; t < count + 3; ++t) {
      int const cv = t - 3;
      if (cv >= 0) {
        int const g = g0 + cv, st = g % kAttnStages, sb = g % kAttnBuffers, ob = g % 2;
        wait_bar(v_full + 8 * st, (g / kAttnStages) & 1);
        wait_bar(p_full + 8 * sb, (g / kAttnBuffers) & 1);
        tc_after_sync();
        uint32_t const pa = tmem + kTmS + 64 * sb;
        uint64_t const vd = value_desc_mn(smem + kAttnV + st * kAttnStageBytes, 8192);
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_bf16_ts(tmem + kTmO + 128 * ob, pa + 8 * kk, vd + uint64_t(128 * kk),
                      bf16_idesc(128, 128) | (1u << 16), cv >= 2 || kk != 0);
        tc_commit(s_free + 8 * sb);
        if (cv + 2 < count) // a PV the stream's next chunk of the item waits for (every committed
                            // phase is waited)
          tc_commit(o_done + 8 * ob);
        tc_commit(v_free + 8 * st);
      }
      if (t < count) {
        int const g = g0 + t, st = g % kAttnStages, sb = g % kAttnBuffers;
        wait_bar(k_full + 8 * st, (g / kAttnStages) & 1);
        wait_bar(s_free + 8 * sb, ((g / kAttnBuffers) & 1) ^ 1);
        tc_after_sync();
        uint8_t *const kbuf = smem + kAttnK + st * kAttnStageBytes;
        uint32_t const acc = tmem + kTmS + 64 * sb;
#pragma unroll
        for (int p = 0; p < 2; ++p)
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            mma_bf16_tc(acc, value_desc(sq + p * (kAttnQBytes / 2)) + uint64_t(2 * kk),
                        value_desc(kbuf + p * 8192) + uint64_t(2 * kk), bf16_idesc(128, 64),
                        p != 0 || kk != 0);
        tc_commit(s_full + 8 * sb);
        tc_commit(k_free + 8 * st);
      }
    }
    tc_commit(smem_address(smem + kBarAttnO));
  }
  __syncwarp();
}

// Consumer warps 0-7: the softmax streams of the item, then the merge into the item's partial.
__device__ void attention_item(KernelArgs const &k, Control const *ctl, uint8_t *smem,
                               uint32_t tmem, int tid, int layer, int b, int s, int item,
                               uint32_t generation) {
  Args const &a = k.a;
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, lane = tid & 31, stream = warp >> 2, quarter = warp & 3;
  int const row = 32 * quarter + lane;
  int const kv = ctl->kv_len[b], start = ctl->start[b], span = ctl->span;
  int const first = ctl->chunk0[b] + s * span, count = min(span, ctl->chunks[b] - s * span);
  uint32_t const v_full = smem_address(smem + kBarAttnVFull);
  uint32_t const s_full = smem_address(smem + kBarAttnSFull),
                 p_full = smem_address(smem + kBarAttnPFull);
  uint32_t const o_done = smem_address(smem + kBarAttnODone);
  uint32_t const lane_base = uint32_t(quarter) << 21;
  int const g0 = layer * count;
  // the o_done phases committed into this stream's output by the earlier layers: each layer's
  // chunks of the stream's parity except the last one (whose PV the merge's kBarAttnO covers)
  int pvc = 0;
#pragma unroll 1
  for (int l = 0; l < layer; ++l)
    pvc += max((count - ((stream - l * count) & 1) + 1) / 2 - 1, 0);
  int const c0 = (stream - g0) & 1;
  // rows 112-127 are MMA padding: their scores, probabilities and outputs stay in their own rows
  // (any values) and are never stored; they take no part in the rescale vote
  bool const real = row < 112;
  // the stream's running max and sum (its output O[stream] holds its chunks' PV sums relative to
  // that max)
  float row_max = kNegInf, row_sum = 0.f;
#pragma unroll 1
  for (int c = (stream - g0) & 1; c < count; c += 2) {
    int const g = g0 + c, k0 = 64 * (first + c), sb = g % kAttnBuffers, ob = stream;
    bool const partial = k0 < start || k0 + 64 > kv;
    // the chunk's scores of this row, masked to the window
    wait_bar(s_full + 8 * sb, (g / kAttnBuffers) & 1);
    tc_after_sync();
    uint32_t raw[2][32];
    tmem_ld32(tmem + kTmS + 64 * sb + lane_base, raw[0]);
    tmem_ld32(tmem + kTmS + 64 * sb + 32 + lane_base, raw[1]);
    tmem_wait_ld();
    // the in-window minimum's lower bound for the exp fast-path test below: an edge chunk takes the
    // minimum over all 64 positions before the window mask (fminf ignores NaN; a -inf or huge
    // out-of-window score only sends the warp to exp2f); a full chunk takes it from the scan below
    float emin = 0.f;
    if (partial) {
      float m4[4] = {__uint_as_float(raw[0][0]), __uint_as_float(raw[0][1]),
                     __uint_as_float(raw[0][2]), __uint_as_float(raw[0][3])};
#pragma unroll
      for (int i = 0; i < 64; ++i)
        m4[i & 3] = fminf(m4[i & 3], __uint_as_float(raw[i >> 5][i & 31]));
      emin = fminf(fminf(m4[0], m4[1]), fminf(m4[2], m4[3]));
      // an edge chunk of the window: the scores of positions outside it become -inf
      uint32_t const lo = uint32_t(start - k0), width = uint32_t(kv - start);
#pragma unroll
      for (int i = 0; i < 64; ++i)
        raw[i >> 5][i & 31] = uint32_t(i) - lo < width ? raw[i >> 5][i & 31] : 0xff800000u;
    }
    // the chunk's raw max and min in four independent chains (exact in any order); scaling by the
    // positive constant is monotonic under rounding, so the scaled max is the max of the scaled
    // scores
    float mx[4] = {kNegInf, kNegInf, kNegInf, kNegInf};
    float mn[4] = {__uint_as_float(raw[0][0]), __uint_as_float(raw[0][1]),
                   __uint_as_float(raw[0][2]), __uint_as_float(raw[0][3])};
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      float const r = __uint_as_float(raw[i >> 5][i & 31]);
      mx[i & 3] = fmaxf(mx[i & 3], r);
      mn[i & 3] = fminf(mn[i & 3], r);
    }
    float const cmax = fmaxf(fmaxf(mx[0], mx[1]), fmaxf(mx[2], mx[3])) * kSoftmaxScaleLog2;
    float const rmin = partial ? emin : fminf(fminf(mn[0], mn[1]), fminf(mn[2], mn[3]));
    float const m = fmaxf(row_max, cmax);
    float const f = row_max == kNegInf ? 0.f : exp2f(row_max - m);
    // the exponent argument of score i is one FP32 FMA, score * scale - max (a single rounding); it
    // is at least fma(rmin, scale, -max) (monotonic in the score)
    float const nm = -m;
    float sc[64];
    float cs[4] = {0.f, 0.f, 0.f, 0.f};
    uint64_t const scale2 = pk2(kSoftmaxScaleLog2, kSoftmaxScaleLog2), nm2 = pk2(nm, nm);
    // exp2f(x) is the bare MUFU.EX2 for x >= -126 (its IEEE path only rescales arguments below
    // -126, where the result is subnormal); every in-window argument is at least fma(rmin, scale,
    // -max), and a masked -inf gives +0 either way. The bare instruction then gives the identical
    // bits; any warp with a smaller argument takes exp2f. Padding rows (never stored) do not vote.
    if (__all_sync(0xffffffffu, !real || fmaf(rmin, kSoftmaxScaleLog2, nm) >= -126.f)) {
      // arguments two at a time (one packed FMA), row sums as two packed chains (cs[0], cs[1]) and
      // (cs[2], cs[3])
      uint64_t c01 = 0ull, c23 = 0ull;
#pragma unroll
      for (int i = 0; i < 64; i += 4) {
        float2 const x01 = upk2(fma2(
            pk2(__uint_as_float(raw[i >> 5][i & 31]), __uint_as_float(raw[i >> 5][(i & 31) + 1])),
            scale2, nm2));
        float2 const x23 = upk2(fma2(pk2(__uint_as_float(raw[i >> 5][(i & 31) + 2]),
                                         __uint_as_float(raw[i >> 5][(i & 31) + 3])),
                                     scale2, nm2));
        float p[4];
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p[0]) : "f"(x01.x));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p[1]) : "f"(x01.y));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p[2]) : "f"(x23.x));
        asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p[3]) : "f"(x23.y));
#pragma unroll
        for (int j = 0; j < 4; ++j)
          sc[i + j] = p[j];
        c01 = add2(c01, pk2(p[0], p[1]));
        c23 = add2(c23, pk2(p[2], p[3]));
      }
      float2 const s01 = upk2(c01), s23 = upk2(c23);
      cs[0] = s01.x;
      cs[1] = s01.y;
      cs[2] = s23.x;
      cs[3] = s23.y;
    } else {
#pragma unroll
      for (int i = 0; i < 64; ++i) {
        sc[i] = exp2f(fmaf(__uint_as_float(raw[i >> 5][i & 31]), kSoftmaxScaleLog2, nm));
        cs[i & 3] += sc[i];
      }
    }
    // the chunk's sum in four independent chains, then pairwise
    float const csum = (cs[0] + cs[1]) + (cs[2] + cs[3]);
    row_sum = row_sum * f + csum;
    row_max = m;
    uint32_t pw[32];
#pragma unroll
    for (int i = 0; i < 32; ++i)
      pw[i] = pack_bf16(sc[2 * i], sc[2 * i + 1]);
    // P over the first 32 columns of the chunk's S buffer (this thread's S row is already in
    // registers), issued ahead of the output rescale so the two TMEM round trips overlap (both
    // complete before P is published)
    tmem_st32(tmem + kTmS + 64 * sb + lane_base, pw);
    if (partial) {
      // V rows of positions outside the window: zeros (their P is 0; the cache rows may hold
      // anything)
      wait_bar(v_full + 8 * (g % kAttnStages), (g / kAttnStages) & 1);
      int const key = (tid & 127) >> 1, pos = k0 + key;
      if (pos < start || pos >= kv) {
        uint4 *dst = reinterpret_cast<uint4 *>(smem + kAttnV + (g % kAttnStages) * kAttnStageBytes +
                                               (tid & 1) * 8192 + key * 128);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          dst[j] = make_uint4(0, 0, 0, 0);
      }
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    if (c >= 2) {
      // the previous chunk's PV into this stream's output retired (waited for every chunk: each
      // committed o_done phase in order); the output holds the previous chunks relative to their
      // max: rescaled by f to this chunk's max
      wait_bar(o_done + 8 * ob, uint32_t(pvc + (c - 2 - c0) / 2) & 1u);
      tc_after_sync();
      if (__any_sync(0xffffffffu, real && f != 1.f)) {
        // two 32-column quarters of the output in flight per TMEM load round trip
#pragma unroll 1
        for (int h = 0; h < 4; h += 2) {
          uint32_t v[2][32];
#pragma unroll
          for (int q = 0; q < 2; ++q)
            tmem_ld32(tmem + kTmO + 128 * ob + 32 * (h + q) + lane_base, v[q]);
          tmem_wait_ld();
          uint64_t const f2 = pk2(f, f);
#pragma unroll
          for (int q = 0; q < 2; ++q) {
#pragma unroll
            for (int i = 0; i < 32; i += 2) {
              float2 const r =
                  upk2(mul2(pk2(__uint_as_float(v[q][i]), __uint_as_float(v[q][i + 1])), f2));
              v[q][i] = __float_as_uint(r.x);
              v[q][i + 1] = __float_as_uint(r.y);
            }
            tmem_st32(tmem + kTmO + 128 * ob + 32 * (h + q) + lane_base, v[q]);
          }
        }
      }
    }
    tmem_wait_st();
    tc_before_sync();
    __syncwarp();
    if (lane == 0)
      arrive_bar(p_full + 8 * sb);
  }
  // the item's last PV retired: the streams' row stats meet in the idle Q buffer, then the two
  // outputs are merged relative to the larger max (warps 0-3 columns 0-63, warps 4-7 columns 64-127
  // of the same rows)
  wait_bar(smem_address(smem + kBarAttnO), layer & 1);
  tc_after_sync();
  // the S MMAs' reads of the Q buffer (async proxy) are complete: ordered before the generic stats
  // writes over it
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float2 *const stats_x = reinterpret_cast<float2 *>(smem + kAttnQ);
  stats_x[stream * 128 + row] = make_float2(row_max, row_sum);
  consumer_sync();
  float2 const other = stats_x[(stream ^ 1) * 128 + row];
  // the buffer overlays activation ring slots the next GEMM's TMA refills: this thread's generic
  // accesses are ordered before the async proxy (before the item flag / combine counter releases
  // that let the TMA proceed)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float2 const st0 = stream == 0 ? make_float2(row_max, row_sum) : other;
  float2 const st1 = stream == 0 ? other : make_float2(row_max, row_sum);
  // a stream owns a chunk of the item unless the item has a single chunk of the other parity
  bool const has0 = ((0 - g0) & 1) < count, has1 = ((1 - g0) & 1) < count;
  float const mx = has0 && has1 ? fmaxf(st0.x, st1.x) : has0 ? st0.x : st1.x;
  float const f0 = has0 ? exp2f(st0.x - mx) : 0.f, f1 = has1 ? exp2f(st1.x - mx) : 0.f;
  // the merged rows are staged in the idle K stages ([112 rows][32 16-byte chunks], chunk c of row
  // r at c ^ (r & 31): both the row-wise writes and the chunk-wise reads below are conflict-free),
  // then stored a whole 512-byte row per warp instruction instead of 32 scattered 16-byte pieces
  float4 *const stage = reinterpret_cast<float4 *>(smem + kAttnK);
  static_assert(112 * HD * 4 <= kAttnStages * kAttnStageBytes);
  // 16 columns of both outputs per TMEM round trip (the output of a stream without a chunk holds
  // anything: its values are replaced by zeros, its factor is 0)
#pragma unroll 1
  for (int h = 0; h < 4; ++h) {
    uint32_t const col = 64 * stream + 16 * h;
    float v0[16], v1[16];
    load_acc16_nowait(tmem + kTmO + col + lane_base, v0);
    load_acc16_nowait(tmem + kTmO + 128 + col + lane_base, v1);
    tmem_wait_ld();
    if (real) {
#pragma unroll
      for (int i = 0; i < 16; i += 4) {
        float o[4];
#pragma unroll
        for (int j = 0; j < 4; ++j)
          o[j] = fmaf(has1 ? v1[i + j] : 0.f, f1, (has0 ? v0[i + j] : 0.f) * f0);
        stage[row * 32 + ((16 * stream + 4 * h + i / 4) ^ (row & 31))] =
            make_float4(o[0], o[1], o[2], o[3]);
      }
    }
  }
  // the item's row stats and partial as self-validating words (device.cuh): the combine polls the
  // words themselves (no item flag) and zeroes them back. The previous writes of these words (the
  // previous layer's item) were read and zeroed by that layer's combine, which this CTA's o_proj
  // drain acquired (its input counter) before.
  if (real && stream == 0)
    st_partial2(reinterpret_cast<float *>(arena + kAttnStats) + (size_t(item) * 112 + row) * 2,
                make_float2(mx, fmaf(has1 ? st1.y : 0.f, f1, (has0 ? st0.y : 0.f) * f0)));
  tc_before_sync();
  consumer_sync();
  float *const dst = reinterpret_cast<float *>(arena + kAttnPartial) + size_t(item) * 112 * HD;
#pragma unroll 2
  for (int r = warp; r < 112; r += 8)
    st_partial4(dst + (r * 32 + lane) * 4, stage[r * 32 + (lane ^ (r & 31))]);
  // the staging overlays activation ring slots and K stages that TMA refills: this thread's generic
  // accesses are ordered before the async proxy (before the combine counter release that lets the
  // TMA proceed)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// ===== combine: per (row n, head h) the request's items merged in order, normalized, BF16, MXFP8
// (o_proj input) ===== Warp per (n, h); lane l holds dims 4 l .. 4 l + 3 (a 32-dim scale group is
// eight lanes).
__device__ void combine(Args const &a, Call const &c, Control const *ctl, int tid, int layer,
                        uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, lane = tid & 31, half = lane >> 4, hl = lane & 15;
  // a half-warp per (row, head) pair, the warp's two pairs being two heads of one row (one request,
  // the same items); lane hl of a half holds dims 8 hl .. 8 hl + 7 (a 32-dim scale group is four
  // lanes). A request has at most kMaxSegments items (the compile-time span), all loaded in one
  // round trip.
  constexpr int kMaxSegments = (WINDOW / 64 + 1 + 16) / 17;
  static_assert(kMaxSegments <= 16);
  int const total = c.rows * QH;
  for (int p0 = (int(blockIdx.x) * 8 + warp) * 2; p0 < total; p0 += kGrid * 8 * 2) {
    int const w = p0 + half; // total is even: both halves are live
    int const n = w / QH, h = w % QH, b = n / ROWS, t = n % ROWS, row = t * QH + h;
    int const i0 = ctl->item_base[b], segments = ctl->item_base[b + 1] - i0;
    float *const partial =
        reinterpret_cast<float *>(arena + kAttnPartial) + (size_t(i0) * 112 + row) * HD + 8 * hl;
    float *const stats =
        reinterpret_cast<float *>(arena + kAttnStats) + (size_t(i0 + hl) * 112 + row) * 2;
    // one round trip: the items' (max, sum) one per lane and their partials (they do not depend on
    // the max), all self-validating words written by the items (no flag): the words start unread
    // (0; words past the request's items as written) and every pass loads the words not yet written
    // until every word of the warp is, then they are zeroed back (each word of the call's items is
    // read by exactly one lane)
    uint2 sw = hl < segments ? make_uint2(0u, 0u) : make_uint2(1u, 1u);
    uint4 pw[kMaxSegments][2];
#pragma unroll
    for (int j = 0; j < kMaxSegments; ++j)
#pragma unroll
      for (int q = 0; q < 2; ++q)
        pw[j][q] = j < segments ? make_uint4(0u, 0u, 0u, 0u) : make_uint4(1u, 1u, 1u, 1u);
#pragma unroll 1
    for (;;) {
      if (!partial_ready(sw))
        sw = ld_partial2(stats);
      bool ready = partial_ready(sw);
#pragma unroll
      for (int j = 0; j < kMaxSegments; ++j)
#pragma unroll
        for (int q = 0; q < 2; ++q) {
          if (!partial_ready(pw[j][q]))
            pw[j][q] = ld_partial4(partial + size_t(j) * 112 * HD + 4 * q);
          ready &= partial_ready(pw[j][q]);
        }
      if (__all_sync(0xffffffffu, ready))
        break;
    }
    if (hl < segments)
      clear_partial2(stats);
    float2 const st = hl < segments ? make_float2(partial_value(sw.x), partial_value(sw.y))
                                    : make_float2(kNegInf, 0.f);
    float4 v[kMaxSegments][2];
#pragma unroll
    for (int j = 0; j < kMaxSegments; ++j)
#pragma unroll
      for (int q = 0; q < 2; ++q) {
        if (j < segments)
          clear_partial4(partial + size_t(j) * 112 * HD + 4 * q);
        v[j][q] = j < segments ? partial_value(pw[j][q]) : make_float4(0.f, 0.f, 0.f, 0.f);
      }
    // the row max over the request's items (within the half)
    float m = st.x;
    for (int mask = 8; mask > 0; mask >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
    // merged in item order: num += partial f, den += sum f
    float f = 0.f, l = 0.f;
    if (hl < segments) {
      f = exp2f(st.x - m);
      l = st.y;
    }
    float num[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, den = 0.f;
#pragma unroll
    for (int j = 0; j < kMaxSegments; ++j) {
      float const fj = __shfl_sync(0xffffffffu, f, 16 * half + j),
                  lj = __shfl_sync(0xffffffffu, l, 16 * half + j);
      if (j < segments) {
        float const vj[8] = {v[j][0].x, v[j][0].y, v[j][0].z, v[j][0].w,
                             v[j][1].x, v[j][1].y, v[j][1].z, v[j][1].w};
#pragma unroll
        for (int k = 0; k < 8; ++k)
          num[k] += vj[k] * fj;
        den += lj * fj;
      }
    }
    float y[8];
#pragma unroll
    for (int k = 0; k < 8; ++k)
      y[k] = bf16r(num[k] / den);
    float amax = 0.f;
#pragma unroll
    for (int k = 0; k < 8; ++k)
      amax = fmaxf(amax, fabsf(y[k]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    int const col = h * HD + 8 * hl;
    *reinterpret_cast<uint2 *>(arena + kActO + size_t(n) * OK + col) =
        make_uint2(to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16),
                   to_e4m3x2(y[4] * inv, y[5] * inv) | (to_e4m3x2(y[6] * inv, y[7] * inv) << 16));
    if ((hl & 3) == 0)
      arena[kActO + size_t(NCAP) * OK + panel_offset(n, col / SB)] = uint8_t(scale);
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(counter(arena, layer, kPhComb), 1u);
}

// ===== o_proj / down epilogue: the split's rows of the tile reduced, rounded to this rank's BF16
// partial and pushed to each row owner's inbox (sender = this rank) as LL elements (the owner polls
// them) =====
__device__ void push_epilogue(Args const &a, Call const &c, int tid, int layer, int gemm, int u,
                              uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(gemm), split = u % gemm_splits(gemm);
  // the inbox words this push writes were last cleared before the previous boundary's system-scope
  // release of every CTA of the four ranks (the boundary before an o push: the previous layer's
  // input norm or the embedding; before a down push: the post-attention norm); long complete here,
  // acquired by one thread and the tile barrier
  if (tid == kConsumers - 1)
    wait_sys(gemm == kO ? counter(arena, layer == 0 ? LAYERS : layer - 1, kPhDone2)
                        : counter(arena, layer, kPhDone1),
             uint32_t(TP * kGrid) * generation);
  int first, last;
  split_rows(c, gemm, split, first, last);
  size_t const inbox = gemm == kO ? kInboxO : kInboxDown;
  int const total = (last - first) * 32;
  // piece i (row first + i / 32, dims 4 (i % 32) ..) of split q: four self-validating partial words
  static_assert(gemm_splits(kO) == 3 && gemm_splits(kDown) == 3);
  float *const pbase = reinterpret_cast<float *>(arena + kPartials);
  auto pword = [&](int i, int q) {
    return pbase + (size_t(tile * 3 + q) * NCAP + first + i / 32) * 128 + 4 * (i % 32);
  };
  // five pieces per thread in flight (15 polled loads): every word of the batch is polled until
  // written before the batch's first store (a split's 75 rows take at most two batches)
  constexpr int kBatch = 5;
  for (int i0 = tid; i0 < total; i0 += kBatch * kConsumers) {
    uint4 w[kBatch][3];
    // one copy of the poll (the retries are part of the hot path): every word until written
#pragma unroll 1
    for (;;) {
      uint32_t ready = ~0u;
#pragma unroll
      for (int q = 0; q < kBatch; ++q)
#pragma unroll
        for (int sp = 0; sp < 3; ++sp) {
          int const i = i0 + q * kConsumers;
          w[q][sp] = i < total ? ld_gemm_partial4(pword(i, sp)) : make_uint4(1u, 1u, 1u, 1u);
          ready = partial_min(ready, w[q][sp]);
        }
      if (ready != 0u)
        break;
    }
#pragma unroll
    for (int q = 0; q < kBatch; ++q) {
      int const i = i0 + q * kConsumers;
      if (i < total) {
        // the split sums in split order, then the words back to 0
        float4 sum = partial_value(w[q][0]);
#pragma unroll
        for (int sp = 1; sp < 3; ++sp) {
          float4 const v = partial_value(w[q][sp]);
          sum.x += v.x;
          sum.y += v.y;
          sum.z += v.z;
          sum.w += v.w;
        }
#pragma unroll
        for (int sp = 0; sp < 3; ++sp)
          clear_partial4(pword(i, sp));
        int const n = first + i / 32, j = i % 32;
        size_t const offset = inbox + ((size_t(a.rank) * NCAP + n) * H + 128 * tile + 4 * j) * 2;
        st_ll(a.arena[row_owner(n)] + offset, pack_bf16(sum.x, sum.y), pack_bf16(sum.z, sum.w));
      }
    }
  }
}

// ===== gate_up epilogue: the split's rows of the block (gate channels 64 t + c, up channels)
// reduced, BF16, SwiGLU-OAI (exact expf / division), BF16, MXFP8 (down input). Warp per row; lane
// l: channels 2 l, 2 l + 1 (a 32-channel scale group is 16 lanes) =====
__device__ void gate_up_epilogue(Args const &a, Call const &c, int tid, int layer, int u,
                                 uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(kGateUp), split = u % gemm_splits(kGateUp);
  int first, last;
  split_rows(c, kGateUp, split, first, last);
  int const warp = tid >> 5, lane = tid & 31;
  // row n of split q: the self-validating partial words of gate channels 2 lane, 2 lane + 1 (up: 64
  // words further)
  float *const pbase = reinterpret_cast<float *>(arena + kPartials) + 2 * lane;
  auto pword = [&](int n, int q) { return pbase + (size_t(tile * 3 + q) * NCAP + n) * 128; };
  // five rows per warp in flight: the rows' split partials are loaded before the first row's stores
  // (a split's 75 rows take at most two batches)
  static_assert(gemm_splits(kGateUp) == 3);
  constexpr int kRowsInFlight = 5;
  for (int n0 = first + warp; n0 < last; n0 += 8 * kRowsInFlight) {
    uint2 gv[kRowsInFlight][3], uv[kRowsInFlight][3];
    // one copy of the poll (the retries are part of the hot path): every word of the batch until
    // written
#pragma unroll 1
    for (;;) {
      uint32_t ready = ~0u;
#pragma unroll
      for (int r = 0; r < kRowsInFlight; ++r)
#pragma unroll
        for (int s = 0; s < 3; ++s) {
          bool const live = n0 + 8 * r < last; // rows past the split load nothing
          gv[r][s] = live ? ld_gemm_partial2(pword(n0 + 8 * r, s)) : make_uint2(1u, 1u);
          uv[r][s] = live ? ld_gemm_partial2(pword(n0 + 8 * r, s) + 64) : make_uint2(1u, 1u);
          ready = partial_min(partial_min(ready, gv[r][s]), uv[r][s]);
        }
      if (ready != 0u)
        break;
    }
    // one copy of the per-row code: row r sits in slot 0 of the arrays, which shift down by one per
    // row
#pragma unroll 1
    for (int r = 0; r < kRowsInFlight; ++r) {
      int const n = n0 + 8 * r;
      if (n >= last)
        break;
      // the split sums in split order, as one row at a time, then the row's words back to 0
      float const g[2] = {
          (partial_value(gv[0][0].x) + partial_value(gv[0][1].x)) + partial_value(gv[0][2].x),
          (partial_value(gv[0][0].y) + partial_value(gv[0][1].y)) + partial_value(gv[0][2].y)};
      float const v[2] = {
          (partial_value(uv[0][0].x) + partial_value(uv[0][1].x)) + partial_value(uv[0][2].x),
          (partial_value(uv[0][0].y) + partial_value(uv[0][1].y)) + partial_value(uv[0][2].y)};
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        clear_partial2(pword(n, s));
        clear_partial2(pword(n, s) + 64);
      }
#pragma unroll
      for (int q = 0; q + 1 < kRowsInFlight; ++q)
#pragma unroll
        for (int k = 0; k < 3; ++k) {
          gv[q][k] = gv[q + 1][k];
          uv[q][k] = uv[q + 1][k];
        }
      float gate[2], up[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        gate[k] = fminf(bf16r(g[k]), 7.f);
        up[k] = fminf(fmaxf(bf16r(v[k]), -7.f), 7.f);
      }
      float y[2];
#pragma unroll
      for (int k = 0; k < 2; ++k) {
        float const sigmoid = 1.0f / (1.0f + expf(-gate[k] * 1.702f));
        y[k] = bf16r(gate[k] * sigmoid * (up[k] + 1.0f));
      }
      float amax = fmaxf(fabsf(y[0]), fabsf(y[1]));
#pragma unroll
      for (int mask = 1; mask < 16; mask <<= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      int const col = 64 * tile + 2 * lane;
      *reinterpret_cast<uint16_t *>(arena + kActDown + size_t(n) * INTER + col) =
          uint16_t(to_e4m3x2(y[0] * inv, y[1] * inv));
      if ((lane & 15) == 0)
        arena[kActDown + size_t(NCAP) * INTER + panel_offset(n, col / SB)] = uint8_t(scale);
    }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(counter(arena, layer, kPhAct + tile / 16),
                    1u); // the down K split of these 64 SwiGLU columns
}

} // namespace
} // namespace DRAFT_NS::kernels
