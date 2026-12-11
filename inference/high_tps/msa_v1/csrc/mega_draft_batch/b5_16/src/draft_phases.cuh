#pragma once
// The non-GEMM phases of the multi-request draft backbone (consumer warps): embedding, TP4 sum +
// residual + Gemma RMSNorm + MXFP8, the qkv epilogue (q/k norm, RoPE, cache write), attention, its
// combine, and the gate_up / o / down epilogues.

#include "src/draft_gemm.cuh"

namespace DRAFT_NS::kernels {
namespace {

constexpr float kSoftmaxScaleLog2 = 0.08838834764831845f * 1.4426950408889634f;

// Packed FP32 pairs (sm_100 f32x2, each lane exactly the IEEE scalar operation): a, b *= s; a, b -=
// s.
__device__ __forceinline__ void mul2(float &a, float &b, float s) {
  uint64_t v;
  asm("{ .reg .b64 x, y; mov.b64 x, {%1, %2}; mov.b64 y, {%3, %3}; mul.rn.f32x2 %0, x, y; }"
      : "=l"(v)
      : "f"(a), "f"(b), "f"(s));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(a), "=f"(b) : "l"(v));
}
__device__ __forceinline__ void sub2(float &a, float &b, float s) {
  uint64_t v;
  asm("{ .reg .b64 x, y; mov.b64 x, {%1, %2}; mov.b64 y, {%3, %3}; sub.rn.f32x2 %0, x, y; }"
      : "=l"(v)
      : "f"(a), "f"(b), "f"(s));
  asm("mov.b64 {%0, %1}, %2;" : "=f"(a), "=f"(b) : "l"(v));
}
// 2^x for x >= -126 (a normal result), where IEEE exp2f is exactly the bare MUFU.EX2.
__device__ __forceinline__ float ex2_normal(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
constexpr float kNegInf = -__builtin_huge_valf();
// The max / min of the 64 values of a softmax chunk with short dependency chains (eight running
// values, then a tree): max and min are exact, so the result is that of the sequential scan from
// `init` (NaN values ignored, as there).
template <bool kMax> __device__ __forceinline__ float reduce64(float const (&v)[64], float init) {
  float r[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    r[j] = v[j];
#pragma unroll
  for (int i = 8; i < 64; ++i)
    r[i & 7] = kMax ? fmaxf(r[i & 7], v[i]) : fminf(r[i & 7], v[i]);
#pragma unroll
  for (int w = 4; w > 0; w >>= 1)
#pragma unroll
    for (int j = 0; j < w; ++j)
      r[j] = kMax ? fmaxf(r[j], r[j + w]) : fminf(r[j], r[j + w]);
  return kMax ? fmaxf(init, r[0]) : fminf(init, r[0]);
}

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

// ===== TP4 inboxes of the o_proj / down partials: every 32-bit word is the complement of a BF16
// pair, so a written word is never 0 (cvt.rn.bf16x2 never yields the -NaN pair 0xffff'ffff; a NaN
// pair that would is stored as the canonical one). The norm polls its row's words themselves (no
// fence or arrival counter on the push path) and the CTA zeroes the consumed row during its next
// GEMM, ahead of the drain publish that orders it before any later push.
__device__ __forceinline__ uint32_t inbox_word(float lo, float hi) {
  uint32_t const w = pack_bf16(lo, hi);
  return ~(w == 0xffffffffu ? 0x7fff7fffu : w);
}
__device__ __forceinline__ void store_inbox(uint8_t *p, uint4 v) {
  uint64_t const e0 = (uint64_t(v.y) << 32) | v.x,
                 e1 = (uint64_t(v.w) << 32) | v.z; // two 64-bit elements
  asm volatile("st.volatile.global.v2.b64 [%0], {%1,%2};" ::"l"(p), "l"(e0), "l"(e1) : "memory");
}
// one 64-bit element of a pushed 16-byte piece (the element size of store_inbox)
__device__ __forceinline__ uint2 load_inbox(uint8_t const *p) { return load_poll64(p); }
// Threads t0 .. t0 + 127: the CTA's norm row of an inbox (all four senders) back to zero.
__device__ void clear_inbox_row(Args const &a, Call const &c, int t, size_t inbox) {
  int const n = int(blockIdx.x);
  if (n >= c.rows)
    return;
  uint8_t *const arena = own_arena(a);
#pragma unroll 1
  for (int r = 0; r < TP; ++r) {
    uint4 *row = reinterpret_cast<uint4 *>(arena + inbox + (size_t(r) * NCAP + n) * H * 2);
#pragma unroll 2
    for (int i = t; i < H * 2 / 16; i += 128)
      row[i] = make_uint4(0u, 0u, 0u, 0u);
  }
}

// ===== embedding: the owner rank of each row's id pushes its BF16 row to the four ranks' embedding
// inboxes =====
__device__ void embedding_push(Args const &a, Call const &c, int tid, uint32_t generation) {
  for (int n = int(blockIdx.x); n < c.rows; n += kGrid) {
    int64_t const id = a.input_ids[n];
    bool const valid = id >= 0 && id < int64_t(TP) * a.vocab_rows;
    // ids outside the vocabulary embed as zeros (the TP sum of four empty partials), pushed by rank
    // 0
    int const owner = valid ? int(id / a.vocab_rows) : 0;
    if (owner != a.rank)
      continue;
    uint4 const *src = reinterpret_cast<uint4 const *>(
        a.embed + size_t(valid ? id - owner * a.vocab_rows : 0) * H);
    // the thread's pieces of the row in flight together, then the four pushes
    constexpr int kIters = H / 8 / kConsumers;
    static_assert(H / 8 % kConsumers == 0);
    uint4 v[kIters];
#pragma unroll
    for (int it = 0; it < kIters; ++it)
      v[it] = valid ? __ldg(src + tid + kConsumers * it) : make_uint4(0, 0, 0, 0);
    // self-validating words (the complement of each BF16 pair, never 0: the -NaN pair that would
    // give 0 is stored as the canonical NaN pair), 16 bytes as two 64-bit elements of this writer;
    // the norm polls them (no fence, no flag)
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
      uint32_t const w[4] = {v[it].x, v[it].y, v[it].z, v[it].w};
      uint64_t e[2];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        uint32_t const lo = ~(w[2 * h] == 0xffffffffu ? 0x7fff7fffu : w[2 * h]);
        uint32_t const hi = ~(w[2 * h + 1] == 0xffffffffu ? 0x7fff7fffu : w[2 * h + 1]);
        e[h] = (uint64_t(hi) << 32) | lo;
      }
#pragma unroll
      for (int r = 0; r < TP; ++r)
        asm volatile(
            "st.volatile.global.v2.b64 [%0], {%1,%2};" ::"l"(
                a.arena[r] + kEmbedInbox + (size_t(n) * H + 8 * (tid + kConsumers * it)) * 2),
            "l"(e[0]), "l"(e[1])
            : "memory");
    }
  }
  (void)generation;
}

// ===== row norm: (TP4 sum +) residual + Gemma RMSNorm, then MXFP8 into `act` (or the BF16 output)
// ===== Stage 0: the embedding row starts the residual stream. Otherwise x = bf16(rank-ordered FP32
// sum of the four BF16 partials) + residual (unrounded) feeds the norm and the residual keeps
// bf16(x). Thread i owns the 4-column pieces i + 256 m (m < 6); a 32-column scale group is the
// pieces of eight consecutive lanes.
__device__ void norm_rows(Args const &a, Call const &c, uint8_t *smem, int tid, size_t inbox,
                          uint16_t const *weight, size_t act, bool output, uint32_t *done,
                          uint32_t generation) {
  constexpr int kPieces = H / 4 / kConsumers;
  uint8_t *const arena = own_arena(a);
  Control *ctl = control(smem);
  bool const embedding = inbox == kEmbedInbox;
  // the norm weights do not depend on the phase's input: in flight before the wait
  uint2 wv[kPieces];
  if (int(blockIdx.x) < c.rows)
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
      wv[m] = __ldg(reinterpret_cast<uint2 const *>(weight + 4 * (tid + kConsumers * m)));
  for (int n = int(blockIdx.x); n < c.rows; n += kGrid) {
    consumer_sync();
    uint16_t *residual = reinterpret_cast<uint16_t *>(arena + kResidual) + size_t(n) * H;
    // every load of the row first (one round trip), then the arithmetic
    uint2 in[kPieces][TP], rv[kPieces];
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
      if (embedding) {
        in[m][0] = load_inbox(arena + kEmbedInbox + (size_t(n) * H + col) * 2);
      } else {
#pragma unroll
        for (int r = 0; r < TP; ++r)
          in[m][r] = load_inbox(arena + inbox + ((size_t(r) * NCAP + n) * H + col) * 2);
        rv[m] = *reinterpret_cast<uint2 const *>(residual + col);
      }
    }
    if (embedding) {
      // the owner's words of the thread's pieces: re-polled until written, decoded, and the row's
      // elements back to zero (each element is written once per call, by the id's owner)
      bool pending;
      do {
        pending = false;
#pragma unroll
        for (int m = 0; m < kPieces; ++m)
          if (in[m][0].x == 0u || in[m][0].y == 0u) {
            pending = true;
            in[m][0] =
                load_inbox(arena + kEmbedInbox + (size_t(n) * H + 4 * (tid + kConsumers * m)) * 2);
          }
      } while (pending);
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        in[m][0] = make_uint2(~in[m][0].x, ~in[m][0].y);
        *reinterpret_cast<uint2 *>(arena + kEmbedInbox +
                                   (size_t(n) * H + 4 * (tid + kConsumers * m)) * 2) =
            make_uint2(0u, 0u);
      }
    } else {
      // every word of the thread's pieces from the four senders: re-polled until written, then
      // decoded
      bool pending;
      do {
        pending = false;
#pragma unroll
        for (int m = 0; m < kPieces; ++m)
#pragma unroll
          for (int r = 0; r < TP; ++r)
            if (in[m][r].x == 0u || in[m][r].y == 0u) {
              pending = true;
              in[m][r] = load_inbox(arena + inbox +
                                    ((size_t(r) * NCAP + n) * H + 4 * (tid + kConsumers * m)) * 2);
            }
      } while (pending);
#pragma unroll
      for (int m = 0; m < kPieces; ++m)
#pragma unroll
        for (int r = 0; r < TP; ++r)
          in[m][r] = make_uint2(~in[m][r].x, ~in[m][r].y);
    }
    float x[kPieces][4];
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
      float v[4];
      if (embedding) {
        uint32_t const w[2] = {in[m][0].x, in[m][0].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          v[2 * j] = __uint_as_float(w[j] << 16);
          v[2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
      } else {
        float sum[4];
#pragma unroll
        for (int r = 0; r < TP; ++r) {
          uint32_t const w[2] = {in[m][r].x, in[m][r].y};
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
    float const factor = rsqrtf(block_sum(ctl, ss, tid) / float(H) + a.eps);
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
      uint32_t const ww[2] = {wv[m].x, wv[m].y};
      float y[4];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        y[2 * j] = bf16r((x[m][2 * j] * factor) * (1.f + __uint_as_float(ww[j] << 16)));
        y[2 * j + 1] =
            bf16r((x[m][2 * j + 1] * factor) * (1.f + __uint_as_float(ww[j] & 0xffff0000u)));
      }
      if (output) {
        *reinterpret_cast<uint2 *>(a.out + size_t(n) * H + col) =
            make_uint2(pack_bf16(y[0], y[1]), pack_bf16(y[2], y[3]));
        continue;
      }
      float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      *reinterpret_cast<uint32_t *>(arena + act + size_t(n) * H + col) =
          to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16);
      if ((tid & 7) == 0)
        arena[act + size_t(NCAP) * H + panel_offset(n, col / SB)] = uint8_t(scale);
    }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(done, 1u);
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
  // the inputs that do not depend on the GEMM (norm weights, positions) are in flight before the
  // tile wait
  constexpr int kRowsPerWarp = ((RCAP + 7) / 8 + 7) / 8;
  uint2 const wv =
      normed ? __ldg(reinterpret_cast<uint2 const *>(norm_w + 4 * lane)) : make_uint2(0, 0);
  int64_t pos[kRowsPerWarp];
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    int const n = first + warp + 8 * i;
    pos[i] = normed && n < last ? __ldg(a.positions + n) : 0;
  }
  // the split partials reuse kPartials words the previous layer's gate_up epilogue zeroed back
  // (published by that CTA's norm2 release): warps 4-7 join warps 0-3, which are past this layer's
  // qkv drain (ordered after the producer's kPhNorm2 acquire), before any poll
  consumer_sync();
  // every load of the warp's rows first (one round trip; the tile's split partials polled until
  // written), then the arithmetic and the stores
  constexpr int kSplits = gemm_splits(kQkv);
  float4 cs[kRowsPerWarp], sn[kRowsPerWarp], sums[kRowsPerWarp];
  uint4 w[kRowsPerWarp * kSplits];
  uint8_t const *src[kRowsPerWarp * kSplits];
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    int const n = first + warp + 8 * i;
    cs[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    sn[i] = cs[i];
#pragma unroll
    for (int s = 0; s < kSplits; ++s)
      src[i * kSplits + s] =
          partial_words(arena, kPartials, tile * kSplits + s, n < last ? n : first, lane);
    if (n < last && normed && lane < 16) {
      float const *row = a.cos_sin + size_t(pos[i]) * ROT + 4 * (lane & 7);
      cs[i] = __ldg(reinterpret_cast<float4 const *>(row));
      sn[i] = __ldg(reinterpret_cast<float4 const *>(row + ROT / 2));
    }
  }
  // every valid word re-polled until all are written (one copy of the loads: instruction
  // footprint); a written word stays as it is until this CTA zeroes it back
  {
    for (;;) {
#pragma unroll
      for (int i = 0; i < kRowsPerWarp; ++i)
#pragma unroll
        for (int s = 0; s < kSplits; ++s)
          w[i * kSplits + s] = first + warp + 8 * i < last ? load_poll4(src[i * kSplits + s])
                                                           : make_uint4(1u, 1u, 1u, 1u);
      bool done = true;
#pragma unroll
      for (int k = 0; k < kRowsPerWarp * kSplits; ++k)
        done &= written4(w[k]);
      if (done)
        break;
    }
  }
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i)
    sums[i] = sum_splits<kSplits>(reinterpret_cast<uint4 const(&)[kSplits]>(w[i * kSplits]));
  // one copy of the row arithmetic (instruction footprint): row i's values rotate into slot 0
#pragma unroll 1
  for (int i = 0; i < kRowsPerWarp; ++i) {
    int const n = first + warp + 8 * i;
    if (n >= last)
      break;
    float4 const sum = sums[0], csi = cs[0], sni = sn[0];
#pragma unroll
    for (int k = 0; k + 1 < kRowsPerWarp; ++k) {
      sums[k] = sums[k + 1];
      cs[k] = cs[k + 1];
      sn[k] = sn[k + 1];
    }
    float v[4] = {bf16r(sum.x), bf16r(sum.y), bf16r(sum.z), bf16r(sum.w)};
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
        float const cv[4] = {csi.x, csi.y, csi.z, csi.w}, sv[4] = {sni.x, sni.y, sni.z, sni.w};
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
    int64_t const slot = control(smem)->slots[n];
    if (control(smem)->writes[n])
      *reinterpret_cast<uint2 *>((tile == QH ? l.k_cache : l.v_cache) + size_t(slot) * HD +
                                 4 * lane) = bits;
  }
  // the block's cache rows (and Q) are read by the attention's TMA (async proxy): every writing
  // thread orders its generic stores for the async proxy before the release that publishes them
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(counter(arena, layer, kPhPrep + split), 1u);
  // the consumed partial words back to zero (off the attention's critical path; this CTA's combine
  // release orders them before the buffer's next writer, the gate_up drain, and its next consumers)
#pragma unroll
  for (int i = 0; i < kRowsPerWarp; ++i) {
    int const n = first + warp + 8 * i;
    if (n < last)
#pragma unroll
      for (int s = 0; s < kSplits; ++s)
        store_zero4(partial_words(arena, kPartials, tile * kSplits + s, n, lane));
  }
}

// ===== attention on tcgen05: work item (request b, one or two segments of the window's 64-key
// chunks), the request's 112 query rows (t * 16 + h; rows 112-127 zero) as one M128 tile. Consumer
// warps 5-7 are the loaders: lane 0 of warp 5 moves each chunk's K and V rows (64 slots of one
// page, four TMA boxes; a chunk attention_prefetch already issued is skipped) into a kAttnStages
// ring, all three warps copy the request's Q rows (cp.async) with the first chunk, and every loader
// thread arrives on the stage's mbarrier; warp 4 issues S = Q K^T into one of two TMEM S buffers
// and O += P V (P from TMEM, V as the MN-major operand); warps 0-3 run the softmax (thread = row;
// the running FP32 max / sum of the segment: P = exp2(s - running max) in BF16 into TMEM, a
// window-edge chunk's keys outside the window masked to -inf and their V rows zeroed in the stage,
// the TMEM output rescaled when a row's max grows; warps without such a row skip the multiply by
// one). `chunks` counts the CTA's chunks of the call: every mbarrier parity follows from it. An
// item of two segments runs them as one chunk stream (Q loaded once); at the second segment's
// first chunk the softmax restarts its running max / sum and the PVs accumulate into a second
// TMEM output, so each segment's partial is exactly that of the segment alone. =====
constexpr int kAttnLoaders = 96; // consumer warps 5-7

// The first merge level, segments (a, b) -> their pair, exactly (rounded steps, no contraction):
// the same bits whether a pair item merges its two outputs or the combine merges two segment
// partials.
struct PairScale {
  float m, fa, fb, l;
};
__device__ __forceinline__ PairScale pair_scale(float ma, float la, float mb, float lb) {
  PairScale p;
  p.m = fmaxf(ma, mb);
  p.fa = exp2f(ma - p.m);
  p.fb = exp2f(mb - p.m);
  p.l = __fadd_rn(__fmul_rn(la, p.fa), __fmul_rn(lb, p.fb));
  return p;
}
__device__ __forceinline__ float pair_value(float a, float b, float fa, float fb) {
  return __fadd_rn(__fmul_rn(a, fa), __fmul_rn(b, fb));
}

// Request segments: the window [kv_len - keys, kv_len) in absolute 64-position chunks j0 .. j1, cut
// at multiples of kSegChunks. Segment s covers chunks jfirst .. jfirst + count - 1.
__device__ __forceinline__ int item_segments(int kv_len, int keys) {
  return (kv_len - 1) / kAttnChunk / kSegChunks - (kv_len - keys) / kAttnChunk / kSegChunks + 1;
}
__device__ __forceinline__ void item_chunks(int kv_len, int keys, int s, int &jfirst, int &count) {
  int const j0 = (kv_len - keys) / kAttnChunk, j1 = (kv_len - 1) / kAttnChunk,
            t = j0 / kSegChunks + s;
  jfirst = max(j0, t * kSegChunks);
  count = min(j1, t * kSegChunks + kSegChunks - 1) - jfirst + 1;
}
// Work item i of request b: segments s0 .. s0 + nseg - 1 (consecutive chunks jfirst .. jfirst +
// count - 1; the second segment, if any, starts at chunk jfirst + boundary).
struct ItemSpan {
  int s0, nseg, jfirst, count, boundary;
};
__device__ __forceinline__ ItemSpan item_span(Control const *ctl, int b, int i) {
  ItemSpan t;
  t.s0 = i * ctl->pair;
  t.nseg = min(ctl->pair, ctl->segments[b] - t.s0);
  item_chunks(ctl->kv_len[b], ctl->keys[b], t.s0, t.jfirst, t.boundary);
  t.count = t.boundary;
  if (t.nseg > 1) {
    int j, n;
    item_chunks(ctl->kv_len[b], ctl->keys[b], t.s0 + 1, j, n);
    t.count += n;
  }
  return t;
}

__device__ __forceinline__ void cp_async16_zfill(uint32_t dst, void const *src, uint32_t bytes) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(dst), "l"(src), "r"(bytes)
               : "memory");
}
// An MN-major SW128 BF16 operand of two 64-element MN blocks 8 KiB apart (LBO) and 8-row K groups 1
// KiB apart (SBO).
__device__ __forceinline__ uint64_t mn_desc(void const *p) {
  return desc_encode(smem_address(p)) | (desc_encode(8192) << 16) | (desc_encode(1024) << 32) |
         (1ull << 46) | (2ull << 61);
}
__device__ __forceinline__ void load_acc32_nowait(uint32_t address, float *v) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 "
               "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]), "=f"(v[5]), "=f"(v[6]),
                 "=f"(v[7]), "=f"(v[8]), "=f"(v[9]), "=f"(v[10]), "=f"(v[11]), "=f"(v[12]),
                 "=f"(v[13]), "=f"(v[14]), "=f"(v[15]), "=f"(v[16]), "=f"(v[17]), "=f"(v[18]),
                 "=f"(v[19]), "=f"(v[20]), "=f"(v[21]), "=f"(v[22]), "=f"(v[23]), "=f"(v[24]),
                 "=f"(v[25]), "=f"(v[26]), "=f"(v[27]), "=f"(v[28]), "=f"(v[29]), "=f"(v[30]),
                 "=f"(v[31])
               : "r"(address)
               : "memory");
}

__device__ __forceinline__ void store_acc32(uint32_t address, float const *v) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
               "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(address),
               "f"(v[0]), "f"(v[1]), "f"(v[2]), "f"(v[3]), "f"(v[4]), "f"(v[5]), "f"(v[6]),
               "f"(v[7]), "f"(v[8]), "f"(v[9]), "f"(v[10]), "f"(v[11]), "f"(v[12]), "f"(v[13]),
               "f"(v[14]), "f"(v[15]), "f"(v[16]), "f"(v[17]), "f"(v[18]), "f"(v[19]), "f"(v[20]),
               "f"(v[21]), "f"(v[22]), "f"(v[23]), "f"(v[24]), "f"(v[25]), "f"(v[26]), "f"(v[27]),
               "f"(v[28]), "f"(v[29]), "f"(v[30]), "f"(v[31])
               : "memory");
}

// Warp 5, before the item's qkv-epilogue wait: the K / V transfers of its first kAttnStages chunks
// that hold no slot this call writes (cache rows of earlier steps: independent of this layer's qkv
// epilogue) are issued at once, so their HBM latency overlaps the wait. Returns the mask of the
// chunks issued (loader thread 160 skips them in the item loop).
__device__ uint32_t attention_prefetch(Call const &c, CUtensorMap const *kv_maps,
                                       Control const *ctl, uint8_t *smem, int tid, int b, int i,
                                       int chunks) {
  int const lane = tid & 31;
  ItemSpan const span = item_span(ctl, b, i);
  int const page0 = ctl->page0;
  uint32_t const kv_full = smem_address(smem + kBarKvFull),
                 kv_empty = smem_address(smem + kBarKvEmpty);
  uint8_t *const scratch = smem + kScratch;
  uint64_t const policy = evict_first_policy();
  uint32_t mask = 0;
#pragma unroll 1
  for (int k = 0; k < kAttnStages && k < span.count; ++k) {
    int const p0 = (span.jfirst + k) * kAttnChunk;
    int64_t const slot0 = int64_t(ctl->pages[p0 / PAGE - page0]) * PAGE + p0 % PAGE;
    bool dirty = false;
#pragma unroll
    for (int q = 0; q < (RCAP + 31) / 32; ++q) {
      int const n = lane + 32 * q;
      if (n < c.rows && ctl->writes[n]) {
        int64_t const sl = ctl->slots[n];
        dirty |= sl >= slot0 && sl < slot0 + kAttnChunk;
      }
    }
    if (__any_sync(0xffffffffu, dirty))
      continue;
    mask |= 1u << k;
    if (lane == 0) {
      int const g = chunks + k, stage = g % kAttnStages, use = g / kAttnStages;
      uint32_t const full = kv_full + 8 * stage;
      uint8_t *const kp = scratch + kAttnKV + stage * kAttnStageBytes;
      wait_bar(kv_empty + 8 * stage, (use & 1) ^ 1);
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      expect_page(full, 4 * 8192);
      tma_load_2d_ef(kp, kv_maps, 0, int(slot0), full, policy);
      tma_load_2d_ef(kp + 8192, kv_maps, 128, int(slot0), full, policy);
      tma_load_2d_ef(kp + 16384, kv_maps + 1, 0, int(slot0), full, policy);
      tma_load_2d_ef(kp + 24576, kv_maps + 1, 128, int(slot0), full, policy);
    }
  }
  __syncwarp();
  return mask;
}

__device__ void attention_item_tc(Args const &a, CUtensorMap const *kv_maps, Control const *ctl,
                                  uint8_t *smem, uint32_t tmem, int tid, int layer, int b, int i,
                                  int &chunks, uint32_t generation, uint32_t kv_pre) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, lane = tid & 31;
  uint8_t *const scratch = smem + kScratch;
  int const kv_len = ctl->kv_len[b], keys = ctl->keys[b], start = kv_len - keys;
  ItemSpan const span = item_span(ctl, b, i);
  int const jfirst = span.jfirst, count = span.count, boundary = span.boundary;
  int const g0 = chunks;
  chunks += count;
  uint32_t const kv_full = smem_address(smem + kBarKvFull),
                 kv_empty = smem_address(smem + kBarKvEmpty);
  uint32_t const s_full = smem_address(smem + kBarSFull), s_free = smem_address(smem + kBarSFree);
  uint32_t const p_full = smem_address(smem + kBarPFull), p_free = smem_address(smem + kBarPFree);
  if (warp >= 5) {
    // loaders. A chunk is 64 consecutive slots of one page: loader thread 0 moves it with four TMA
    // boxes (K / V x dims 0-63 / 64-127, 8 KiB each, SW128), a window-edge chunk too (its keys
    // outside the window are masked by the softmax, which zeroes their V rows before the chunk's
    // PV). The loaders copy the request's Q rows (warp 5 + w takes the row pairs w, w + 3, ...;
    // lane: row 2 rp + lane / 16, 16-byte piece lane % 16 of the 256-byte row).
    int const lw = warp - 5, row_lo = lane >> 4, piece = lane & 15, half = piece >> 3,
              j = piece & 7;
    int const page0 = ctl->page0;
    uint64_t const policy = evict_first_policy();
#pragma unroll 1
    for (int c = 0; c < count; ++c) {
      int const g = g0 + c, stage = g % kAttnStages, use = g / kAttnStages;
      wait_bar(kv_empty + 8 * stage, (use & 1) ^ 1);
      // the async-proxy reads of the bytes the Q rows overwrite (the qkv MMAs, the previous item's
      // S MMAs) are complete: ordered before this thread's generic cp.async writes
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      uint8_t *const kp = scratch + kAttnKV + stage * kAttnStageBytes;
      int const p0 = (jfirst + c) * kAttnChunk;
      if (tid == 160 && !((kv_pre >> c) & 1u)) {
        uint32_t const full = kv_full + 8 * stage;
        int const slot0 = ctl->pages[p0 / PAGE - page0] * PAGE + p0 % PAGE;
        // the stage's earlier generic-proxy contents are ordered before the TMA overwrite
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        expect_page(full, 4 * 8192);
        tma_load_2d_ef(kp, kv_maps, 0, slot0, full, policy);
        tma_load_2d_ef(kp + 8192, kv_maps, 128, slot0, full, policy);
        tma_load_2d_ef(kp + 16384, kv_maps + 1, 0, slot0, full, policy);
        tma_load_2d_ef(kp + 24576, kv_maps + 1, 128, slot0, full, policy);
      }
      if (c == 0) {
        // the request's Q rows with the first chunk: row t * 16 + h = q_buf[7 b + t][h] (rows
        // 112-127 zero)
        uint32_t const qb = smem_address(scratch + kAttnQ);
#pragma unroll 2
        for (int rp = lw; rp < 64; rp += 3) {
          int const row = 2 * rp + row_lo;
          bool const valid = row < ROWS * QH;
          uint8_t const *src =
              arena + kQ +
              (size_t(ROWS * b + (valid ? row / QH : 0)) * OK + (row % QH) * HD + 8 * piece) * 2;
          cp_async16_zfill(qb + uint32_t(half * 16384 + row * 128 + ((j ^ (row & 7)) << 4)), src,
                           valid ? 16u : 0u);
        }
      }
      // this thread's cp.async writes (generic proxy) have landed (wait_all), then its proxy fence
      // orders them before the MMA warp's tcgen05.mma reads (async proxy) that follow its arrival
      cp_async_wait_all();
      asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      arrive_bar(kv_full + 8 * stage);
    }
    // the call's last item: every K / V stage's last release (the MMA thread's tcgen05.commit) has
    // landed before the loaders go on, so no arrive-on of the CTA is still in flight at its exit
    if (layer == LAYERS - 1)
#pragma unroll 1
      for (int g = g0 + count; g < g0 + count + kAttnStages; ++g)
        wait_bar(kv_empty + 8 * (g % kAttnStages), ((g / kAttnStages) & 1) ^ 1);
  } else if (warp == 4) {
    // MMA issuer: S of chunk c as soon as its K landed and its S buffer is free, then PV of chunk c
    // - 1
    if (lane == 0) {
      uint32_t const idesc_s = bf16_idesc(128, kAttnChunk),
                     idesc_o = bf16_idesc(128, HD) | (1u << 16);
#pragma unroll 1
      for (int c = 0; c <= count; ++c) {
        if (c < count) {
          int const g = g0 + c, stage = g % kAttnStages;
          wait_bar(kv_full + 8 * stage, (g / kAttnStages) & 1);
          wait_bar(s_free + 8 * (g & 1), ((g >> 1) & 1) ^ 1);
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          uint8_t *const kb = scratch + kAttnKV + stage * kAttnStageBytes;
#pragma unroll
          for (int p = 0; p < 2; ++p)
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
              mma_bf16_tc(tmem + kAttnS + 64 * (g & 1),
                          value_desc(scratch + kAttnQ + p * 16384) + uint64_t(2 * kk),
                          value_desc(kb + p * 8192) + uint64_t(2 * kk), idesc_s, p != 0 || kk != 0);
          tc_commit(s_full + 8 * (g & 1));
        }
        if (c > 0) {
          // chunk c - 1 of the item into its segment's output (a segment's first PV overwrites it)
          int const j = c - 1, g = g0 + j, stage = g % kAttnStages;
          wait_bar(p_full + 8 * (g & 1), (g >> 1) & 1);
          asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
          uint8_t *const vb = scratch + kAttnKV + stage * kAttnStageBytes + 16384;
          uint32_t const out = tmem + (j < boundary ? kAttnO : kAttnO2);
          bool const first = j == 0 || j == boundary;
#pragma unroll
          for (int kk = 0; kk < 4; ++kk)
            mma_bf16_tmem_a(out, tmem + kAttnPT + 32 * (g & 1) + 8 * kk,
                            mn_desc(vb) + uint64_t(128 * kk), idesc_o, !first || kk != 0);
          tc_commit(kv_empty + 8 * stage);
          tc_commit(p_free + 8 * (g & 1));
        }
      }
    }
    __syncwarp();
  } else {
    // softmax warps 0-3: thread tid = query row tid = TMEM lane tid
    uint32_t const lane_base = uint32_t(warp) << 21;
    // the running max / sum of the current segment; those of the item's first segment once the
    // second one started
    float m_used = kNegInf, l_sum = 0.f, m_first = kNegInf, l_first = 0.f;
#pragma unroll 1
    for (int c = 0; c < count; ++c) {
      // the chunk's keys [lo, hi) are inside the window
      int const g = g0 + c, p0 = (jfirst + c) * kAttnChunk, lo = start - p0, hi = kv_len - p0;
      if (c == boundary) {
        m_first = m_used;
        l_first = l_sum;
        m_used = kNegInf;
        l_sum = 0.f;
      }
      wait_bar(s_full + 8 * (g & 1), (g >> 1) & 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      float sc[kAttnChunk];
      load_acc32_nowait(tmem + kAttnS + 64 * (g & 1) + lane_base, sc);
      load_acc32_nowait(tmem + kAttnS + 64 * (g & 1) + lane_base + 32, sc + 32);
      asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      arrive_bar(s_free + 8 * (g & 1));
      bool const full = !(lo > 0 || hi < kAttnChunk);
      if (!full) {
        // the stage's V landed (its TMA completion observed here, visible to these generic stores)
        // and the stage's previous PV read these rows (async proxy): ordered before the zero stores
        wait_bar(kv_full + 8 * (g % kAttnStages), (g / kAttnStages) & 1);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        // the V rows of the chunk's keys outside the window to zero (the stage landed before S):
        // their P is 0, but they hold whatever the slots hold (0 x NaN is not 0); thread pair 2 k,
        // 2 k + 1 takes key k's two 128-byte halves
        int const key = tid >> 1;
        if (key < lo || key >= hi) {
          uint32_t const dst =
              smem_address(scratch + kAttnKV + (g % kAttnStages) * kAttnStageBytes + 16384 +
                           (tid & 1) * 8192 + key * 128);
#pragma unroll
          for (int q = 0; q < 8; ++q)
            asm volatile("st.shared.v4.u32 [%0], {%1,%1,%1,%1};" ::"r"(dst + 16 * q), "r"(0u)
                         : "memory");
        }
      }
#pragma unroll
      for (int i = 0; i < kAttnChunk; i += 2)
        mul2(sc[i], sc[i + 1], kSoftmaxScaleLog2);
      // a window-edge chunk's keys outside the window to -inf: bit i of keep_lo | keep_hi << 32 is
      // key lo <= i < hi (one predicate test per key: instruction footprint)
      uint32_t keep_lo = ~0u, keep_hi = ~0u;
      if (!full) {
        int const kl = max(lo, 0), kh = min(hi, kAttnChunk);
        uint64_t const keep = (kh >= 64 ? ~0ull : (1ull << kh) - 1ull) & ~((1ull << kl) - 1ull);
        keep_lo = uint32_t(keep);
        keep_hi = uint32_t(keep >> 32);
#pragma unroll
        for (int i = 0; i < kAttnChunk; ++i)
          sc[i] = (((i < 32 ? keep_lo : keep_hi) >> (i & 31)) & 1u) ? sc[i] : kNegInf;
      }
      float const cmax = reduce64<true>(sc, kNegInf);
      bool const rescale = c != 0 && c != boundary && cmax > m_used;
      float const m_new = fmaxf(m_used, cmax);
      float const f = rescale ? exp2f(m_used - m_new) : 1.f;
      float csum = 0.f;
      // the exponents, then P = exp2f of them; when every exponent of the warp's chunk is >= -126
      // (no subnormal result) IEEE exp2f is exactly the bare MUFU.EX2, which then runs without the
      // subnormal fix-up
#pragma unroll
      for (int i = 0; i < kAttnChunk; i += 2)
        sub2(sc[i], sc[i + 1], m_new);
      float emin = 0.f;
      if (full) {
        emin = reduce64<false>(sc, 0.f);
      } else {
        // a window-edge chunk: its keys outside the window are -inf, which exp2f and the bare
        // MUFU.EX2 both map to exactly +0, so only the keys inside it decide the fast path
#pragma unroll
        for (int i = 0; i < kAttnChunk; ++i)
          emin = fminf(emin, (((i < 32 ? keep_lo : keep_hi) >> (i & 31)) & 1u) ? sc[i] : 0.f);
      }
      if (__all_sync(0xffffffffu, emin >= -126.f)) {
#pragma unroll
        for (int i = 0; i < kAttnChunk; ++i) {
          sc[i] = ex2_normal(sc[i]);
          csum += sc[i];
        }
      } else {
#pragma unroll
        for (int i = 0; i < kAttnChunk; ++i) {
          sc[i] = exp2f(sc[i]);
          csum += sc[i];
        }
      }
      l_sum = l_sum * f + csum;
      m_used = m_new;
      // P into its TMEM buffer (chunk parity) once the PV two chunks back, the buffer's previous
      // reader, retired
      wait_bar(p_free + 8 * (g & 1), ((g >> 1) & 1) ^ 1);
      asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
      {
        uint32_t pw[kAttnChunk / 2];
#pragma unroll
        for (int i = 0; i < kAttnChunk / 2; ++i)
          pw[i] = pack_bf16(sc[2 * i], sc[2 * i + 1]);
        asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], "
                     "{%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
                     "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};" ::"r"(
                         tmem + kAttnPT + 32 * (g & 1) + lane_base),
                     "r"(pw[0]), "r"(pw[1]), "r"(pw[2]), "r"(pw[3]), "r"(pw[4]), "r"(pw[5]),
                     "r"(pw[6]), "r"(pw[7]), "r"(pw[8]), "r"(pw[9]), "r"(pw[10]), "r"(pw[11]),
                     "r"(pw[12]), "r"(pw[13]), "r"(pw[14]), "r"(pw[15]), "r"(pw[16]), "r"(pw[17]),
                     "r"(pw[18]), "r"(pw[19]), "r"(pw[20]), "r"(pw[21]), "r"(pw[22]), "r"(pw[23]),
                     "r"(pw[24]), "r"(pw[25]), "r"(pw[26]), "r"(pw[27]), "r"(pw[28]), "r"(pw[29]),
                     "r"(pw[30]), "r"(pw[31])
                     : "memory");
      }
      // the TMEM accesses are warp-collective: the whole warp rescales when one of its rows must
      // (others by 1), once the previous chunk's PV retired (the output is final up to it)
      if (__any_sync(0xffffffffu, rescale)) {
        wait_bar(p_free + 8 * ((g - 1) & 1), ((g - 1) >> 1) & 1);
        asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
        // the whole row of the segment's output in one TMEM round trip
        uint32_t const out = tmem + (c < boundary ? kAttnO : kAttnO2) + lane_base;
        float v[HD];
#pragma unroll
        for (int q = 0; q < HD / 32; ++q)
          load_acc32_nowait(out + 32 * q, v + 32 * q);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < HD; i += 2)
          mul2(v[i], v[i + 1], f);
#pragma unroll
        for (int q = 0; q < HD / 32; ++q)
          store_acc32(out + 32 * q, v + 32 * q);
      }
      // the P (and any rescale) stores complete before the arrival; an edge chunk's zeroed V rows
      // are generic-proxy shared stores the PV reads through the async proxy (a full chunk wrote no
      // shared memory: no proxy fence)
      asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
      if (!full)
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
      asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
      arrive_bar(p_full + 8 * (g & 1));
    }
    // the last PV retired: the unnormalized output and the row stats (rows 112-127 are padding).
    // The rows are staged in the idle K/V ring (row t: 32 16-byte pieces, piece j at t * 512 + ((j
    // ^ (t & 31)) << 4), conflict-free both ways), then stored row by row by whole warps (512
    // contiguous bytes per instruction). (every PV of the item retired: both outputs are final).
    // The item's partial, under its first segment's global index: its segment's output and stats,
    // or its two segments merged into their pair (the combine's first level)
    {
      int const gl =
          g0 + count - 1; // the item's last chunk: its PV's commit tracks every earlier MMA too
      wait_bar(p_free + 8 * (gl & 1), (gl >> 1) & 1);
    }
    asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
    // the last PV's reads of the K / V ring (async proxy) are complete: ordered before the generic
    // staging writes
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    bool const real = tid < ROWS * QH, two = span.nseg > 1;
    uint32_t const stage = smem_address(scratch + kAttnKV);
    int const sg = ctl->seg_base[b] + span.s0;
    PairScale const ps = pair_scale(m_first, l_first, m_used, l_sum);
#pragma unroll 1
    for (int q = 0; q < HD / 32; ++q) {
      float v[32];
      load_acc32_nowait(tmem + kAttnO + lane_base + 32 * q, v);
      if (two) {
        float w[32];
        load_acc32_nowait(tmem + kAttnO2 + lane_base + 32 * q, w);
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
#pragma unroll
        for (int i = 0; i < 32; ++i)
          v[i] = pair_value(v[i], w[i], ps.fa, ps.fb);
      } else {
        asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory");
      }
      if (real)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          asm volatile("st.shared.v4.f32 [%0], {%1,%2,%3,%4};" ::"r"(stage + tid * 512 +
                                                                     (((8 * q + i) ^ lane) << 4)),
                       "f"(v[4 * i]), "f"(v[4 * i + 1]), "f"(v[4 * i + 2]), "f"(v[4 * i + 3])
                       : "memory");
    }
    // the stats and rows as self-validating words: the combine polls them (no flag)
    if (real) {
      uint32_t *stats =
          reinterpret_cast<uint32_t *>(arena + kAttnStats) + (size_t(sg) * 112 + tid) * 2;
      store_word2(stats, make_uint2(enc_word(two ? ps.m : m_used), enc_word(two ? ps.l : l_sum)));
    }
    epilogue_sync();
    uint4 *partial = reinterpret_cast<uint4 *>(arena + kAttnPartial) + size_t(sg) * 112 * (HD / 4);
#pragma unroll 4
    for (int r = warp; r < ROWS * QH; r += 4) {
      float4 v;
      asm volatile("ld.shared.v4.f32 {%0,%1,%2,%3}, [%4];"
                   : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                   : "r"(stage + r * 512 + ((lane ^ (r & 31)) << 4))
                   : "memory");
      store_word4(partial + size_t(r) * (HD / 4) + lane, enc_word4(v));
    }
    // the staging's generic writes are ordered before any later async-proxy fill of the scratch
    // (TMA stages, rings)
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  }
  // every role retired its scratch and TMEM accesses before the attention's progress step (the
  // producers' high-slot gate)
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
}

// ===== combine: per (row n, head h) the request's segments merged in order, normalized, BF16,
// MXFP8 (o_proj input). Warp per (n, h); lane l holds dims 4 l .. 4 l + 3 (a 32-dim scale group is
// eight lanes) and the stats of segment l (a request's window has at most kMaxSegments <= 32
// segments). =====
__device__ __forceinline__ uint8_t *item_row_words(uint8_t *arena, int item, int row, int lane) {
  return arena + kAttnPartial + ((size_t(item) * 112 + row) * HD + 4 * lane) * 4;
}
__device__ __forceinline__ uint8_t *item_stat_words(uint8_t *arena, int item, int row) {
  return arena + kAttnStats + (size_t(item) * 112 + row) * 8;
}

__device__ void combine(Args const &a, Call const &c, Control const *ctl, int tid, int layer) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, lane = tid & 31;
  // segment k's words are kSegWords bytes after segment 0's; pair items wrote their pairs' partials
  // under the pairs' first segments (2 k), segment items every segment's
  constexpr size_t kSegWords = size_t(112) * HD * 4;
  bool const paired = ctl->pair > 1;
  // (row, head) tasks from the last CTA down: CTAs u < items run the attention items, so in a call
  // with few items the merge runs on CTAs that had none (they poll while the items run) instead of
  // after the items
  int const ctask = kGrid - 1 - int(blockIdx.x);
  for (int w = ctask * 8 + warp; w < c.rows * QH; w += kGrid * 8) {
    int const n = w / QH, h = w % QH, b = n / ROWS, t = n % ROWS, row = t * QH + h;
    int const i0 = ctl->seg_base[b], segments = ctl->seg_base[b + 1] - i0,
              pairs = (segments + 1) / 2;
    uint8_t const *const src = item_row_words(arena, i0, row, lane);
    // pair k's values (lane: dims 4 lane .. 4 lane + 3) and, lane k < pairs, its stats
    float4 pv[kMaxPairs];
    float pm = kNegInf, pl = 0.f;
    // the pair partials (pair items) or every segment partial, polled until the items wrote them:
    // one copy of the loads for both kinds (instruction footprint); a written word stays as it is
    // until this CTA zeroes it back
    int const stride = paired ? 2 : 1, cnt = paired ? pairs : segments;
    uint4 v[kMaxSegments];
    uint8_t const *const stat_src =
        item_stat_words(arena, i0 + stride * (lane < cnt ? lane : 0), row);
    uint2 sw;
    {
      for (;;) {
#pragma unroll
        for (int k = 0; k < kMaxSegments; ++k)
          v[k] = k < cnt ? load_poll4(src + size_t(k * stride) * kSegWords)
                         : make_uint4(1u, 1u, 1u, 1u);
        sw = lane < cnt ? load_poll2(stat_src) : make_uint2(1u, 1u);
        bool done = written2(sw);
#pragma unroll
        for (int k = 0; k < kMaxSegments; ++k)
          done &= written4(v[k]);
        if (done)
          break;
      }
    }
    if (paired) {
#pragma unroll
      for (int k = 0; k < kMaxPairs; ++k)
        pv[k] = dec_word4(v[k]);
      if (lane < pairs) {
        pm = dec_word(sw.x);
        pl = dec_word(sw.y);
      }
    } else {
      float const sm = lane < segments ? dec_word(sw.x) : kNegInf,
                  sl = lane < segments ? dec_word(sw.y) : 0.f;
      // lane k < pairs scales pair k (segments 2 k, 2 k + 1; a lone last segment is its pair), then
      // every lane merges its dims of each pair with the pair's factors
      int const la_src = (2 * lane) & 31, lb_src = (2 * lane + 1) & 31;
      float const ma = __shfl_sync(0xffffffffu, sm, la_src),
                  la = __shfl_sync(0xffffffffu, sl, la_src);
      float const mb = __shfl_sync(0xffffffffu, sm, lb_src),
                  lb = __shfl_sync(0xffffffffu, sl, lb_src);
      PairScale ps;
      if (2 * lane + 1 < segments)
        ps = pair_scale(ma, la, mb, lb);
      else
        ps = PairScale{ma, 1.f, 0.f, la};
      if (lane < pairs) {
        pm = ps.m;
        pl = ps.l;
      }
#pragma unroll
      for (int k = 0; k < kMaxPairs; ++k) {
        int const sa = 2 * k, sb = 2 * k + 1 < kMaxSegments ? 2 * k + 1 : 2 * k;
        float const fa = __shfl_sync(0xffffffffu, ps.fa, k),
                    fb = __shfl_sync(0xffffffffu, ps.fb, k);
        float4 const xa = dec_word4(v[sa]);
        if (2 * k + 1 < segments) {
          float4 const xb = dec_word4(v[sb]);
          pv[k] = make_float4(pair_value(xa.x, xb.x, fa, fb), pair_value(xa.y, xb.y, fa, fb),
                              pair_value(xa.z, xb.z, fa, fb), pair_value(xa.w, xb.w, fa, fb));
        } else {
          pv[k] = xa;
        }
      }
    }
    // the second merge level: the pairs in order
    float m = fmaxf(kNegInf, pm);
    for (int mask = 16; mask > 0; mask >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
    float const f = lane < pairs ? exp2f(pm - m) : 0.f;
    float den = __fmul_rn(pl, f);
    // butterfly: every lane holds the identical sum
    for (int mask = 16; mask > 0; mask >>= 1)
      den += __shfl_xor_sync(0xffffffffu, den, mask);
    float num[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int k = 0; k < kMaxPairs; ++k) {
      float const fs = __shfl_sync(0xffffffffu, f, k);
      if (k < pairs) {
        // explicit fused steps: one arithmetic for every call
        float4 const x = pv[k];
        num[0] = __fmaf_rn(x.x, fs, num[0]);
        num[1] = __fmaf_rn(x.y, fs, num[1]);
        num[2] = __fmaf_rn(x.z, fs, num[2]);
        num[3] = __fmaf_rn(x.w, fs, num[3]);
      }
    }
    float y[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      y[j] = bf16r(num[j] / den);
    float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    int const col = h * HD + 4 * lane;
    *reinterpret_cast<uint32_t *>(arena + kActO + size_t(n) * OK + col) =
        to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16);
    if ((lane & 7) == 0)
      arena[kActO + size_t(NCAP) * OK + panel_offset(n, col / SB)] = uint8_t(scale);
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(counter(arena, layer, kPhComb), 1u);
  // the consumed item words back to zero (this CTA's norm1 release orders them before the next
  // layer's items)
  int const step = paired ? 2 : 1;
  for (int w = ctask * 8 + warp; w < c.rows * QH; w += kGrid * 8) {
    int const n = w / QH, h = w % QH, b = n / ROWS, row = (n % ROWS) * QH + h;
    int const i0 = ctl->seg_base[b], segments = ctl->seg_base[b + 1] - i0;
    for (int k = 0; k < segments; k += step)
      store_zero4(item_row_words(arena, i0 + k, row, lane));
    if (step * lane < segments)
      store_zero2(item_stat_words(arena, i0 + step * lane, row));
  }
}

// ===== o_proj / down epilogue: the split's rows of the tile reduced, rounded to this rank's BF16
// partial and pushed to the four ranks' inboxes (sender = this rank) =====
constexpr size_t kUnitBytes = size_t(NCAP) * 128 * 4; // one unit's partial words
__device__ void push_epilogue(Args const &a, Call const &c, int tid, int gemm, int u) {
  uint8_t *const arena = own_arena(a);
  // o_proj and down share the split count (the kind is a runtime value: one copy of this code)
  constexpr int kSplits = gemm_splits(kO);
  static_assert(gemm_splits(kDown) == kSplits && partial_buffer(kO) == partial_buffer(kDown));
  int const tile = u / kSplits, split = u % kSplits;
  int first, last;
  split_rows(c, gemm, split, first, last);
  size_t const inbox = gemm == kO ? kInboxO : kInboxDown;
  // the partials of up to kBatch 8-column pieces of the thread in flight together (polled until the
  // tile's splits wrote them), then their 16-byte pushes, then the consumed words back to zero (the
  // norm's release orders them before the buffer's next writer)
  constexpr int kBatch = ((RCAP + 2) / 3 * 16 + kConsumers - 1) / kConsumers;
  int const items = (last - first) * 16;
#pragma unroll 1
  for (int i0 = tid; i0 < items; i0 += kBatch * kConsumers) {
    uint4 w[kBatch][2][kSplits];
    uint8_t *base[kBatch];
#pragma unroll
    for (int it = 0; it < kBatch; ++it) {
      int const i = i0 + kConsumers * it;
      bool const valid = i < items;
      base[it] = partial_words(arena, kPartialsB, tile * kSplits, valid ? first + i / 16 : first,
                               valid ? 2 * (i % 16) : 0);
    }
    // every valid word re-polled until all are written (one copy of the loads: instruction
    // footprint); a written word stays as it is until this CTA zeroes it back
    {
      for (;;) {
#pragma unroll
        for (int it = 0; it < kBatch; ++it)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int s = 0; s < kSplits; ++s)
              w[it][hf][s] = i0 + kConsumers * it < items
                                 ? load_poll4(base[it] + s * kUnitBytes + 16 * hf)
                                 : make_uint4(1u, 1u, 1u, 1u);
        bool done = true;
#pragma unroll
        for (int it = 0; it < kBatch; ++it)
#pragma unroll
          for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int s = 0; s < kSplits; ++s)
              done &= written4(w[it][hf][s]);
        if (done)
          break;
      }
    }
#pragma unroll
    for (int it = 0; it < kBatch; ++it) {
      int const i = i0 + kConsumers * it;
      if (i < items) {
        float4 const lo = sum_splits<kSplits>(w[it][0]), hi = sum_splits<kSplits>(w[it][1]);
        int const n = first + i / 16, j = i % 16;
        uint4 const bits = make_uint4(inbox_word(lo.x, lo.y), inbox_word(lo.z, lo.w),
                                      inbox_word(hi.x, hi.y), inbox_word(hi.z, hi.w));
        size_t const offset = inbox + ((size_t(a.rank) * NCAP + n) * H + 128 * tile + 8 * j) * 2;
#pragma unroll
        for (int r = 0; r < TP; ++r)
          store_inbox(a.arena[r] + offset, bits);
      }
    }
#pragma unroll
    for (int it = 0; it < kBatch; ++it)
      if (i0 + kConsumers * it < items)
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
          for (int s = 0; s < kSplits; ++s)
            store_zero4(base[it] + s * kUnitBytes + 16 * hf);
  }
}

// ===== gate_up epilogue: the split's rows of the block (gate channels 64 t + c, up channels)
// reduced, BF16, SwiGLU-OAI (exact expf / division), BF16, MXFP8 (down input). Warp per row; lane
// l: channels 2 l, 2 l + 1 (a 32-channel scale group is 16 lanes) =====
__device__ void gate_up_epilogue(Args const &a, Call const &c, int tid, int layer, int u) {
  uint8_t *const arena = own_arena(a);
  constexpr int kSplits = gemm_splits(kGateUp);
  static_assert(kSplits == 3);
  int const tile = u / kSplits, split = u % kSplits;
  int first, last;
  split_rows(c, kGateUp, split, first, last);
  int const warp = tid >> 5, lane = tid & 31;
  // the row's gate words (columns 2 l, 2 l + 1 of the tile) of split s at row_words(n) + s *
  // kUnitBytes, its up words 256 bytes further
  auto row_words = [&](int n) {
    return arena + kPartials + ((size_t(tile * kSplits) * NCAP + n) * 128 + 2 * lane) * 4;
  };
  // the partials of up to kBatch rows of the warp in flight together (rows first + warp + 8 i),
  // polled until the tile's splits wrote them
  constexpr int kBatch = ((RCAP + 2) / 3 + 7) / 8;
#pragma unroll 1
  for (int n0 = first + warp; n0 < last; n0 += 8 * kBatch) {
    uint2 gp[kBatch][kSplits], upp[kBatch][kSplits];
    // every valid word re-polled until all are written (one copy of the loads: instruction
    // footprint); a written word stays as it is until this CTA zeroes it back
    {
      for (;;) {
#pragma unroll
        for (int i = 0; i < kBatch; ++i) {
          int const n = n0 + 8 * i;
          uint8_t const *p = row_words(n < last ? n : first);
#pragma unroll
          for (int s = 0; s < kSplits; ++s) {
            gp[i][s] = n < last ? load_poll64(p + s * kUnitBytes) : make_uint2(1u, 1u);
            upp[i][s] = n < last ? load_poll64(p + s * kUnitBytes + 256) : make_uint2(1u, 1u);
          }
        }
        bool done = true;
#pragma unroll
        for (int i = 0; i < kBatch; ++i)
#pragma unroll
          for (int s = 0; s < kSplits; ++s)
            done &= written2(gp[i][s]) & written2(upp[i][s]);
        if (done)
          break;
      }
    }
    // one copy of the row arithmetic (instruction footprint): row i's words rotate into slot 0
#pragma unroll 1
    for (int i = 0; i < kBatch; ++i) {
      int const n = n0 + 8 * i;
      if (n >= last)
        break;
      float gate[2], up[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float gs = 0.f, us = 0.f;
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
          float const gv = dec_word(j ? gp[0][s].y : gp[0][s].x),
                      uv = dec_word(j ? upp[0][s].y : upp[0][s].x);
          gs = s ? gs + gv : gv;
          us = s ? us + uv : uv;
        }
        gate[j] = fminf(bf16r(gs), 7.f);
        up[j] = fminf(fmaxf(bf16r(us), -7.f), 7.f);
      }
      float y[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float const sigmoid = 1.0f / (1.0f + expf(-gate[j] * 1.702f));
        y[j] = bf16r(gate[j] * sigmoid * (up[j] + 1.0f));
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
#pragma unroll
      for (int k = 0; k + 1 < kBatch; ++k)
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
          gp[k][s] = gp[k + 1][s];
          upp[k][s] = upp[k + 1][s];
        }
    }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(
        counter(arena, layer, kPhAct + tile / (gemm_tiles(kGateUp) / gemm_splits(kDown))), 1u);
  // the consumed partial words back to zero (this CTA's norm2 release orders them before the
  // buffer's next writer, the next layer's qkv drain)
#pragma unroll 1
  for (int n = first + warp; n < last; n += 8)
#pragma unroll
    for (int s = 0; s < kSplits; ++s) {
      store_zero2(row_words(n) + s * kUnitBytes);
      store_zero2(row_words(n) + s * kUnitBytes + 256);
    }
}

} // namespace
} // namespace DRAFT_NS::kernels
