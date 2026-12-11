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

// The tag of a TP4 boundary's LL words (o_proj and down have separate inboxes): unique per call and
// layer. (The low three bits are layer + 1, never zero: no generation, wrapped or not, gives the
// zeroed arena's 0.)
__device__ __forceinline__ uint32_t inbox_tag(uint32_t generation, int layer) {
  static_assert(LAYERS < 8);
  return (generation << 3) | uint32_t(layer + 1);
}
// The tag of the embedding inbox's LL words (one exchange per call; odd, so never the zeroed
// arena's 0).
__device__ __forceinline__ uint32_t embed_tag(uint32_t generation) {
  return (generation << 1) | 1u;
}
// The 16-bit tag of a TP4 inbox word: the step (count call, layer) of the call's count. A count's
// inbox words are rewritten at every step of that count, so a word carries the previous step's tag
// (consecutive: never equal mod 2^16) or the current one; a never written word (zero) is only read
// at the count's first call, whose tags are 5 .. 9.
__device__ __forceinline__ uint32_t tp_tag(uint32_t count_call, int layer) {
  // bit 15 set: a tag is never the zeroed arena's 0 (every inbox word starts as 0), consecutive
  // steps still differ (period 2^15, which divides the 2^32 wrap of count_call)
  return ((count_call * uint32_t(LAYERS) + uint32_t(layer)) & 0x7fffu) | 0x8000u;
}
// A TP4 inbox word: the BF16 values of columns c, c + 2048, c + 4096 and the tag.
__device__ __forceinline__ uint64_t tp_word(uint32_t b0, uint32_t b1, uint32_t b2, uint32_t tag) {
  return uint64_t(b0 | (b1 << 16)) | (uint64_t(b2 | (tag << 16)) << 32);
}

// Poll vector offsets (LL vectors of 16 bytes) of the non-GEMM phases.
struct EmbedVectors { // a norm thread's embedding pieces
  __host__ __device__ static constexpr int64_t at(int k) { return int64_t(k) * kConsumers * 16; }
};
// A row's inbox words are stored norm-thread-major: the pair of words 4 t + 1024 jj + 2 h, + 1 (the
// words norm thread t polls as its vector v = 2 jj + h of a sender) sits at pair position 256 v +
// t, so a warp's poll of one vector reads 512 contiguous bytes (inbox_pair).
__host__ __device__ constexpr int inbox_pair(int word) {
  return 256 * (2 * (word >> 10) + ((word >> 1) & 1)) + ((word & 1023) >> 2);
}
static_assert(kInboxWords == 2048 && kConsumers == 256);
struct InboxVectors { // a norm thread's inbox words: vector 4 r + v = sender r, pair 256 v + tid
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t(k >> 2) * kInboxSender + int64_t(k & 3) * 256 * 16;
  }
};
struct PushPairs { // a push thread's partial elements: element 3 t + s = tile g + 16 t, split s
                   // (unit kSplitCtas s + tile), features 2 j, 2 j + 1
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t(16 * (k / 3) + kSplitCtas * (k % 3)) * kUnitBytes;
  }
};
struct QVectors { // an attention thread's q vectors (tid + 256 k) * 16 bytes: a warp reads 512
                  // contiguous bytes
  __host__ __device__ static constexpr int64_t at(int k) { return int64_t(k) * kConsumers * 16; }
};
static_assert(QH * 32 * 8 ==
              kConsumers * 16); // a token's q (16 heads x 32 elements) is one vector per thread
struct BlockKVVectors {         // a block row's k (vectors 0, 1) and v (2, 3) chunk
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t(k >> 1) * NCAP * HD * 4 + 16 * (k & 1);
  }
};
struct GateUpPairs { // a row's gate (even) and up (odd) feature pairs of the three splits, then
                     // those of row + 8
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t((k % 6) >> 1) * kUnitBytes + int64_t(k / 6) * 8 * 64 * 8 + (k & 1) * 32 * 8;
  }
};

// Sum of a value over the 256 consumer threads (warp shuffles, then the warp partials in warp
// order). The previous block sum's readers of `red` passed later consumer barriers (the norm
// phase's closing one) before this call.
__device__ __forceinline__ float block_sum(Control *ctl, float v, int tid) {
  for (int mask = 16; mask > 0; mask >>= 1)
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  if ((tid & 31) == 0)
    ctl->red[tid >> 5] = v;
  consumer_sync();
  float total = 0.f;
#pragma unroll
  for (int w = 0; w < 8; ++w)
    total += ctl->red[w];
  return total;
}

// ===== embedding: the owner rank of each row's id pushes its BF16 row to the four ranks' embedding
// inboxes as LL words tagged with embed_tag(call generation) ===== The CTA's row n = blockIdx.x
// (every count has fewer rows than CTAs): if this rank owns its id, the thread's pieces i = tid +
// 256 m of the row are loaded into v (all in flight; issued before the prologue barrier, so they
// overlap the generation load); returns whether the CTA pushes the row.
constexpr int kEmbedPieces = H / 4 / kConsumers;
static_assert(RCAP <= kGrid);
__device__ __forceinline__ bool embedding_load(Args const &a, Call const &c, int tid,
                                               uint2 (&v)[kEmbedPieces]) {
  int const n = int(blockIdx.x);
  if (n >= c.rows)
    return false;
  int64_t const id = a.input_ids[n];
  bool const valid = id >= 0 && id < int64_t(TP) * a.vocab_rows;
  // ids outside the vocabulary embed as zeros (the TP sum of four empty partials), pushed by rank 0
  int const owner = valid ? int(id / a.vocab_rows) : 0;
  if (owner != a.rank)
    return false;
  uint64_t const policy = evict_first_policy();
  uint2 const *src =
      reinterpret_cast<uint2 const *>(a.embed + size_t(valid ? id - owner * a.vocab_rows : 0) * H);
#pragma unroll
  for (int m = 0; m < kEmbedPieces; ++m)
    v[m] = valid ? ldg_ef(src + tid + kConsumers * m, policy) : make_uint2(0, 0);
  return true;
}
__device__ void embedding_push(Args const &a, int tid, uint32_t generation, bool push,
                               uint2 const (&v)[kEmbedPieces]) {
  if (!push)
    return;
  int const n = int(blockIdx.x);
#pragma unroll
  for (int m = 0; m < kEmbedPieces; ++m)
#pragma unroll
    for (int r = 0; r < TP; ++r)
      store_ll(a.arena[r] + kEmbedInbox + (size_t(n) * H + 4 * (tid + kConsumers * m)) * 4, v[m].x,
               v[m].y, embed_tag(generation));
}

// ===== row norm: (TP4 sum +) residual + Gemma RMSNorm, then MXFP8 into `act` (or the BF16 output)
// ===== Stage 0: the embedding row starts the residual stream. Otherwise x = bf16(rank-ordered FP32
// sum of the four BF16 partials) + residual (unrounded) feeds the norm and the residual keeps
// bf16(x); the partials are LL words of the inbox, polled until each carries `tag`. Thread i owns
// the 4-column pieces i + 256 m (m < 6); a 32-column scale group is the pieces of eight consecutive
// lanes. Row n runs on CTAs kNormSplit n + p (p < kNormSplit): each reduces the whole row (the sum
// of squares needs every column) and normalizes, quantizes and stores the pieces m with m /
// kPerSplit == p. The residual is read from buffer `res_in` and written to buffer 1 - res_in (the
// embedding norm writes buffer 0).
__device__ void norm_rows(Args const &a, Call const &c, uint8_t *smem, int tid, size_t inbox,
                          uint32_t tag, uint16_t const *weight, size_t act, bool output,
                          uint32_t *done, uint32_t generation, int res_in) {
  constexpr int kPieces = H / 4 / kConsumers, kPerSplit = kPieces / kNormSplit;
  static_assert(kPieces % kNormSplit == 0);
  uint8_t *const arena = own_arena(a);
  Control *ctl = control(smem);
  bool const embedding = inbox == kEmbedInbox;
  int const part = int(blockIdx.x) % kNormSplit;
  // the norm weights of the CTA's pieces stream while the inputs are awaited
  uint2 wv[kPerSplit];
  if (int(blockIdx.x) < kNormSplit * c.rows)
#pragma unroll
    for (int i = 0; i < kPerSplit; ++i)
      wv[i] = __ldg(reinterpret_cast<uint2 const *>(
          weight + 4 * (tid + kConsumers * (kPerSplit * part + i))));
  if (int(blockIdx.x) < kNormSplit * c.rows) {
    int const n = int(blockIdx.x) / kNormSplit;
    uint16_t const *residual_in =
        reinterpret_cast<uint16_t const *>(arena + kResidual) + (size_t(res_in) * NCAP + n) * H;
    uint16_t *residual = reinterpret_cast<uint16_t *>(arena + kResidual) +
                         (size_t(embedding ? 0 : 1 - res_in) * NCAP + n) * H;
    float x[kPieces][4];
    float ss = 0.f;
    if (embedding) {
      // the owner rank's LL words of the thread's pieces, until each carries the call's embedding
      // tag
      uint8_t const *words = arena + kEmbedInbox + (size_t(n) * H + 4 * tid) * 4;
      uint4 e[kPieces];
      poll_ll<kPieces, EmbedVectors>(e, words, embed_tag(generation));
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        uint32_t const w[2] = {e[m].x, e[m].z};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          x[m][2 * j] = __uint_as_float(w[j] << 16);
          x[m][2 * j + 1] = __uint_as_float(w[j] & 0xffff0000u);
        }
      }
    } else {
      // every rank's inbox words of the thread (in the inbox of the call's count), all in flight
      // per round, until each carries the tag: words 4 tid + q + 1024 jj (q < 4, jj < 2) carry
      // position q of the pieces m = jj + 2 k (k < 3)
      uint8_t const *words = arena + inbox + size_t(c.requests - 1) * kInboxCount +
                             (size_t(n) * kInboxWords + 2 * tid) * 8;
      // the residual pieces (this CTA's own row) load while the partials are awaited
      uint2 rv[kPieces];
#pragma unroll
      for (int m = 0; m < kPieces; ++m)
        rv[m] = __ldcg(reinterpret_cast<uint2 const *>(residual_in + 4 * (tid + kConsumers * m)));
      uint4 w[4 * TP];
      poll_tp<4 * TP, InboxVectors>(w, words, tag);
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        int const jj = m & 1, kk = m >> 1;
        float sum[4];
#pragma unroll
        for (int r = 0; r < TP; ++r) {
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            uint4 const &v = w[4 * r + 2 * jj + (q >> 1)];
            uint32_t const lo32 = (q & 1) ? v.z : v.x, hi32 = (q & 1) ? v.w : v.y;
            // the BF16 value: column-third kk 0 the low half of lo32, 1 its high half, 2 the low
            // half of hi32; rank 0's expanded, ranks 1-3 added straight from their halves
            // (FHADD.BF16: the same rounded sums as expanding first)
            uint32_t const word = kk == 2 ? hi32 : lo32;
            if (r == 0)
              sum[q] = __uint_as_float(kk == 1 ? (word & 0xffff0000u) : (word << 16));
            else
              sum[q] =
                  kk == 1 ? add_bf16_half<true>(word, sum[q]) : add_bf16_half<false>(word, sum[q]);
          }
        }
        uint32_t const rw[2] = {rv[m].x, rv[m].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          // the pair's BF16 roundings in one conversion (each value RNE, as bf16r)
          uint32_t const r = pack_bf16(sum[2 * j], sum[2 * j + 1]);
          x[m][2 * j] = add_bf16_half<false>(rw[j], __uint_as_float(r << 16));
          x[m][2 * j + 1] = add_bf16_half<true>(rw[j], __uint_as_float(r & 0xffff0000u));
        }
      }
    }
    // the sum of squares as four running sums (one per position of the 4-column piece), added in a
    // fixed order
    float ssv[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
      int const col = 4 * (tid + kConsumers * m);
#pragma unroll
      for (int j = 0; j < 4; ++j)
        ssv[j] = fmaf(x[m][j], x[m][j], ssv[j]);
      if (!output && m / kPerSplit == part)
        *reinterpret_cast<uint2 *>(residual + col) =
            make_uint2(pack_bf16(x[m][0], x[m][1]), pack_bf16(x[m][2], x[m][3]));
    }
    ss = (ssv[0] + ssv[1]) + (ssv[2] + ssv[3]);
    float const factor = rsqrtf(block_sum(ctl, ss, tid) / float(H) + a.eps);
    // the CTA's pieces m = kPerSplit part + i, selected without branches: their quantization chains
    // interleave
    float y[kPerSplit][4], amax[kPerSplit];
#pragma unroll
    for (int i = 0; i < kPerSplit; ++i) {
      float xs[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        xs[j] = x[i][j];
#pragma unroll
        for (int p = 1; p < kNormSplit; ++p)
          xs[j] = part == p ? x[kPerSplit * p + i][j] : xs[j];
      }
      uint32_t const ww[2] = {wv[i].x, wv[i].y};
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        uint32_t const r =
            pack_bf16((xs[2 * j] * factor) * (1.f + __uint_as_float(ww[j] << 16)),
                      (xs[2 * j + 1] * factor) * (1.f + __uint_as_float(ww[j] & 0xffff0000u)));
        y[i][2 * j] = __uint_as_float(r << 16);
        y[i][2 * j + 1] = __uint_as_float(r & 0xffff0000u);
      }
      amax[i] = fmaxf(fmaxf(fabsf(y[i][0]), fabsf(y[i][1])), fmaxf(fabsf(y[i][2]), fabsf(y[i][3])));
    }
    if (output) {
#pragma unroll
      for (int i = 0; i < kPerSplit; ++i)
        *reinterpret_cast<uint2 *>(a.out + size_t(n) * H +
                                   4 * (tid + kConsumers * (kPerSplit * part + i))) =
            make_uint2(pack_bf16(y[i][0], y[i][1]), pack_bf16(y[i][2], y[i][3]));
    } else {
#pragma unroll
      for (int mask = 1; mask <= 4; mask <<= 1)
#pragma unroll
        for (int i = 0; i < kPerSplit; ++i)
          amax[i] = fmaxf(amax[i], __shfl_xor_sync(0xffffffffu, amax[i], mask));
#pragma unroll
      for (int i = 0; i < kPerSplit; ++i) {
        int const col = 4 * (tid + kConsumers * (kPerSplit * part + i));
        float inv;
        int const scale = e8m0_from_amax(amax[i], &inv);
        *reinterpret_cast<uint32_t *>(arena + act + act_value(n, col)) =
            to_e4m3x2(y[i][0] * inv, y[i][1] * inv) |
            (to_e4m3x2(y[i][2] * inv, y[i][3] * inv) << 16);
        if ((tid & 7) == 0)
          arena[act + act_scale(n, col)] = uint8_t(scale);
      }
    }
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(done, 1u);
}

// ===== qkv epilogue: the split's rows of its tile (q head t < 16, k 16, v 17) reduced, BF16; q / k
// get the per-head Gemma norm and NeoX RoPE (dims 0-63); q to the arena as self-validating BF16
// pairs and k / v to the layer's caches, the block's k / v rows also as LL words for the attention
// (no counter) ===== Warp w takes rows first + w, + 8, ...; lane l holds dims 4 l .. 4 l + 3 (the
// RoPE partner of dims 0-31 sits in lane l ^ 8).
__device__ void qkv_epilogue(Args const &a, Call const &c, uint8_t *smem, int tid, int layer, int u,
                             uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(kQkv), split = u % gemm_splits(kQkv);
  uint32_t const qtag = inbox_tag(generation, layer);
  int first, last;
  split_rows(c, kQkv, split, first, last);
  LayerArgs const &l = a.layer[layer];
  int const warp = tid >> 5, lane = tid & 31;
  bool const normed = tile <= QH;
  uint16_t const *norm_w = tile < QH ? l.q_norm : l.k_norm;
  // lane l holds dims 2 l, 2 l + 1 (v[0], v[1]; all inside the rotated half [0, 64)) and 64 + 2 l,
  // 65 + 2 l (v[2], v[3])
  for (int n = first + warp; n < last; n += 8) {
    // the norm weights and the row's RoPE table entries stream while the partials are awaited
    uint2 wv = make_uint2(0, 0);
    float2 cs = make_float2(0.f, 0.f), sn = cs;
    if (normed) {
      wv = make_uint2(__ldg(reinterpret_cast<uint32_t const *>(norm_w + 2 * lane)),
                      __ldg(reinterpret_cast<uint32_t const *>(norm_w + 64 + 2 * lane)));
      float const *table = a.cos_sin + size_t(control(smem)->positions[n]) * ROT + 2 * (lane & 15);
      cs = __ldg(reinterpret_cast<float2 const *>(table));
      sn = __ldg(reinterpret_cast<float2 const *>(table + ROT / 2));
    }
    float4 const s = reduce_pairs<gemm_splits(kQkv)>(arena, tile, n, lane);
    uint32_t const r01 = pack_bf16(s.x, s.y),
                   r23 = pack_bf16(s.z, s.w); // the BF16 roundings pairwise (RNE each)
    float v[4] = {__uint_as_float(r01 << 16), __uint_as_float(r01 & 0xffff0000u),
                  __uint_as_float(r23 << 16), __uint_as_float(r23 & 0xffff0000u)};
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
      // NeoX rotation of dims [0, 64): x1 = dims d < 32 (lanes 0-15), x2 = d + 32 (lanes 16-31,
      // partner lane ^ 16)
      float const partner[2] = {__shfl_xor_sync(0xffffffffu, v[0], 16),
                                __shfl_xor_sync(0xffffffffu, v[1], 16)};
      float const cv[2] = {cs.x, cs.y}, sv[2] = {sn.x, sn.y};
#pragma unroll
      for (int j = 0; j < 2; ++j)
        v[j] = lane < 16 ? v[j] * cv[j] - partner[j] * sv[j] : v[j] * cv[j] + partner[j] * sv[j];
    }
    uint32_t const lo = pack_bf16(v[0], v[1]), hi = pack_bf16(v[2], v[3]);
    if (tile < QH) {
      // q element j (dims 4 j .. 4 j + 3) is the lo words of lanes 2 j, 2 j + 1 (stored by the even
      // lane), element 16 + j their hi words (stored by the odd lane): two never-zero words per
      // self-validating element
      bool const odd = (lane & 1) != 0;
      uint32_t const got = __shfl_xor_sync(0xffffffffu, odd ? lo : hi, 1);
      uint8_t *const q =
          arena + kQ + ((size_t(n) * QH + tile) * 32 + (odd ? 16 : 0) + (lane >> 1)) * 8;
      store_sv(q, sv_encode_pair(odd ? got : lo), sv_encode_pair(odd ? hi : got));
      zero_pairs<gemm_splits(kQkv)>(arena, tile, n, lane);
      continue;
    }
    uint8_t *const kv = arena + kBlockKV + ((size_t(tile - QH) * NCAP + n) * HD + 2 * lane) * 4;
    store_ll2_gpu(kv, lo, qtag);
    store_ll2_gpu(kv + 64 * 4, hi, qtag);
    int64_t const slot = control(smem)->slots[n];
    if (control(smem)->writes[n]) {
      uint16_t *const row = (tile == QH ? l.k_cache : l.v_cache) + size_t(slot) * HD;
      *reinterpret_cast<uint32_t *>(row + 2 * lane) = lo;
      *reinterpret_cast<uint32_t *>(row + 64 + 2 * lane) = hi;
    }
    zero_pairs<gemm_splits(kQkv)>(arena, tile, n, lane);
  }
  consumer_sync();
}

// ===== attention on tcgen05: the CTA's work item (request b, segment s of at most ASEG = 128 keys
// of its window), the request's 112 query rows (t * 16 + h; rows 112-127 zero) as one M128 tile in
// a single pass: S = Q K^T into TMEM, the row softmax by all eight warps (thread = row, warps w and
// w + 4 the two key halves: the FP32 max over the item's keys, then p = exp2(s - max), their FP32
// sum and P in BF16 into TMEM (kPTmem0 / kPTmem1: keys 0-63 / 64-127, lane = row)), O = P V on
// tcgen05 (P as the A operand from TMEM, V's [key][dim] rows as the MN-major B operand), then the
// unnormalized output and the row stats. `items` counts the CTA's items of the call (the MMA
// barriers' parity). Consumer thread t moves the 16-byte chunk t & 15 of keys (t >> 4) + 16 j of K
// and V. =====

// The cache slot of key `key` of the CTA's item.
__device__ __forceinline__ size_t item_slot(Control const *ctl, int first, int key) {
  int const pos = first + key;
  return size_t(ctl->entry[pos / PAGE - first / PAGE]) * PAGE + pos % PAGE;
}

// The item's K / V rows whose slots no row of this call writes (they are layer inputs) into the
// attention scratch, zeros past the item's keys; one cp.async group, awaited by the layer's
// attention. The K / V buffers lie past the activation ring, so they stay intact through the GEMM
// phases before the attention.
__device__ void attention_prefetch(Args const &a, Control const *ctl, uint8_t *smem, int tid,
                                   int layer) {
  if (ctl->item_request < 0)
    return;
  LayerArgs const &l = a.layer[layer];
  int const b = ctl->item_request, s = ctl->item_segment;
  int const keys = ctl->keys[b], first = ctl->kv_len[b] - keys + s * ASEG,
            count = min(keys - s * ASEG, ASEG);
  uint32_t const late = ctl->late[tid];
  uint8_t *const sk = smem + kScratch + 32768, *const sv = sk + 32768;
  uint64_t const policy = evict_first_policy();
  int const chunk = tid & 15;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int const key = (tid >> 4) + 16 * j;
    uint32_t const offset = (chunk >> 3) * 16384 + sw128(key, chunk & 7);
    if (key < count) {
      if (!((late >> j) & 1)) {
        size_t const slot = item_slot(ctl, first, key);
        cp_async16_ef(smem_address(sk + offset), l.k_cache + slot * HD + chunk * 8, policy);
        cp_async16_ef(smem_address(sv + offset), l.v_cache + slot * HD + chunk * 8, policy);
      }
    } else {
      *reinterpret_cast<uint4 *>(sk + offset) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4 *>(sv + offset) = make_uint4(0, 0, 0, 0);
    }
  }
  cp_async_commit();
}

__device__ void attention_item_tc(Args const &a, Control const *ctl, uint8_t *smem, uint32_t tmem,
                                  int tid, int layer, int &items, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  LayerArgs const &l = a.layer[layer];
  int const warp = tid >> 5, b = ctl->item_request, s = ctl->item_segment;
  uint8_t *const sq = smem + kScratch; // Q: 2 pages (dims 0-63, 64-127) of [128 rows][128 B]
  uint8_t *const sk = sq + 32768;      // K: 2 pages (dims) of [128 keys][128 B]
  uint8_t *const sv = sk + 32768;      // V: 2 pages (dims) of [128 keys][128 B]
  uint32_t const bar_s = smem_address(smem + kBarAttnS), bar_pv = smem_address(smem + kBarAttnPV);
  // O = P V overwrites S: every thread's S loads retired (tcgen05.wait::ld) before the barrier that
  // precedes the PV MMA
  uint32_t const acc_s = tmem + kAcc, acc_o = acc_s;
  int const keys = ctl->keys[b],
            first = ctl->kv_len[b] - keys + s * ASEG; // the position of the item's key 0
  int const count = min(keys - s * ASEG, ASEG);
  // Q rows from the qkv epilogue's self-validating pairs (the request's 112 rows are contiguous;
  // rows 112-127 zero) and the late K / V rows from the block's LL words; the early rows' cp.async
  // group was committed before the layer's GEMMs
  uint32_t const tag = inbox_tag(generation, layer);
  uint8_t const *q = arena + kQ + size_t(ROWS * b) * QH * 32 * 8;
  uint32_t const late = ctl->late[tid];
  int const chunk = tid & 15;
  {
    // the thread's q vectors (token k, head tid / 16, dims 8 chunk .. + 7: two self-validating
    // elements) and its first late key's K / V chunk (LL words), all in flight per round until
    // every q word is non-zero and every K / V word carries the tag
    uint4 w[ROWS], kv[4];
#pragma unroll
    for (int k = 0; k < ROWS; ++k)
      w[k] = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      kv[k] = make_uint4(0, 0, 0, 0);
    int const key0 = late != 0 ? (tid >> 4) + 16 * (__ffs(late) - 1) : 0;
    uint8_t const *const kv_base =
        late != 0 ? arena + kBlockKV + (size_t(ctl->late_row[key0]) * HD + 8 * chunk) * 4 : arena;
    uint32_t pq = (1u << ROWS) - 1u, pkv = late != 0 ? 0xfu : 0u;
    while (true) {
      reload_ll_pending<QVectors, false>(w, q + tid * 16, pq,
                                         std::make_integer_sequence<int, ROWS>{});
      reload_ll_pending<BlockKVVectors, false>(kv, kv_base, pkv,
                                               std::make_integer_sequence<int, 4>{});
      pq = 0;
#pragma unroll
      for (int k = 0; k < ROWS; ++k)
        pq |= (w[k].x != 0u && w[k].y != 0u && w[k].z != 0u && w[k].w != 0u) ? 0u : (1u << k);
      uint32_t pk = 0;
      if (late != 0)
#pragma unroll
        for (int k = 0; k < 4; ++k)
          pk |= (kv[k].y == tag && kv[k].w == tag) ? 0u : (1u << k);
      pkv = pk;
      if ((pq | pkv) == 0)
        break;
    }
    if (late != 0) {
      uint32_t const offset = (chunk >> 3) * 16384 + sw128(key0, chunk & 7);
      *reinterpret_cast<uint4 *>(sk + offset) = make_uint4(kv[0].x, kv[0].z, kv[1].x, kv[1].z);
      *reinterpret_cast<uint4 *>(sv + offset) = make_uint4(kv[2].x, kv[2].z, kv[3].x, kv[3].z);
    }
    // vector tid + 256 k: row k * 16 + head (tid / 16), the 16-byte chunk `chunk` of the row's dims
    // (page chunk / 8)
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
      int const row = k * QH + (tid >> 4);
      *reinterpret_cast<uint4 *>(sq + (chunk >> 3) * 16384 + sw128(row, chunk & 7)) =
          make_uint4(~w[k].x, ~w[k].y, ~w[k].z, ~w[k].w);
    }
    int const row = 112 + (tid >> 4);
    *reinterpret_cast<uint4 *>(sq + (chunk >> 3) * 16384 + sw128(row, chunk & 7)) =
        make_uint4(0, 0, 0, 0);
  }
  // further late keys of the thread (slots of the call's rows that are not consecutive in the
  // window)
  for (uint32_t m = late & (late - 1); m != 0; m &= m - 1) {
    int const key = (tid >> 4) + 16 * (__ffs(m) - 1), n = ctl->late_row[key];
    uint4 w[4];
    poll_ll_gpu<4, BlockKVVectors>(w, arena + kBlockKV + (size_t(n) * HD + 8 * chunk) * 4, tag);
    uint32_t const offset = (chunk >> 3) * 16384 + sw128(key, chunk & 7);
    *reinterpret_cast<uint4 *>(sk + offset) = make_uint4(w[0].x, w[0].z, w[1].x, w[1].z);
    *reinterpret_cast<uint4 *>(sv + offset) = make_uint4(w[2].x, w[2].z, w[3].x, w[3].z);
  }
  cp_async_wait_all(); // the early K / V rows landed
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32) {
    if (elect_one()) {
#pragma unroll
      for (int p = 0; p < 2; ++p)
#pragma unroll
        for (int kk = 0; kk < 4; ++kk)
          mma_bf16_tc(acc_s, value_desc(sq + p * 16384) + uint64_t(2 * kk),
                      value_desc(sk + p * 16384) + uint64_t(2 * kk), bf16_idesc(128, 128),
                      p != 0 || kk != 0);
      tc_commit(bar_s);
    }
    __syncwarp();
  }
  // the softmax on all eight warps: warp w takes TMEM lanes 32 (w % 4) .. (thread = row) and the
  // keys of half w / 4; the two halves' row maxima and FP32 sums meet in xch (Q's buffer: free once
  // the S MMA retired)
  uint32_t const lane_base = uint32_t(warp & 3) << 21;
  int const row = 32 * (warp & 3) + (tid & 31), half = warp >> 2;
  float *const xch = reinterpret_cast<float *>(sq); // [2][128] maxima, then [2][128] sums
  wait_bar(bar_s, items & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  // the S MMA's reads of Q and K (async proxy) are complete: ordered before the generic xch writes
  // over Q
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float row_max, part_sum = 0.f;
  {
    float v[64];
    load_acc64(acc_s + lane_base + 64 * half, v);
    // the scaled scores (one rounded product each, never fused into the subtraction below); keys
    // past the item's count become -inf, so the max and exp loops run without per-key masks
    // (exp2(-inf - max) is exactly 0; half 0 always holds a valid key, so the row max is a real
    // score)
    int const valid = count - 64 * half;
#pragma unroll
    for (int i = 0; i < 64; ++i)
      v[i] = i < valid ? __fmul_rn(v[i], kSoftmaxScaleLog2) : kNegInf;
    // the half's maximum as a tree of eight running maxima (exact: the result does not depend on
    // the order)
    float mm[8];
#pragma unroll
    for (int t = 0; t < 8; ++t)
      mm[t] = kNegInf;
#pragma unroll
    for (int i = 0; i < 64; ++i)
      mm[i & 7] = fmaxf(mm[i & 7], v[i]);
    float const m = fmaxf(fmaxf(fmaxf(mm[0], mm[1]), fmaxf(mm[2], mm[3])),
                          fmaxf(fmaxf(mm[4], mm[5]), fmaxf(mm[6], mm[7])));
    xch[128 * half + row] = m;
    consumer_sync();
    row_max = fmaxf(xch[row], xch[128 + row]);
    // p = exp2(s - max) and the half's FP32 sum as four interleaved running sums, added in a fixed
    // order (P goes to TMEM below)
    float ps[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 64; ++i) {
      v[i] = exp2f(v[i] - row_max);
      ps[i & 3] += v[i];
    }
    part_sum = (ps[0] + ps[1]) + (ps[2] + ps[3]);
    // P in BF16 into TMEM: the row's lane, keys 64 half + 2 c, + 1 in column c of the half's block
    uint32_t pw[32];
#pragma unroll
    for (int c = 0; c < 32; ++c)
      pw[c] = pack_bf16(v[2 * c], v[2 * c + 1]);
    store_tmem32(tmem + (half ? kPTmem1 : kPTmem0) + lane_base, pw);
    asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory");
    xch[256 + 128 * half + row] = part_sum;
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync(); // P written
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32) {
    if (elect_one()) {
      // O = P V per 16-key chunk kk: A = P's TMEM columns (block kk / 4, + 8 (kk % 4)), B = V's
      // keys 16 kk .. (MN-major)
#pragma unroll
      for (int kk = 0; kk < 8; ++kk)
        mma_bf16_ts(acc_o, tmem + (kk < 4 ? kPTmem0 : kPTmem1) + 8 * (kk & 3),
                    mn_desc(sv + kk * 2048, 16384), bf16_idesc(128, 128) | (1u << 16), kk != 0);
      tc_commit(bar_pv);
    }
    __syncwarp();
  }
  // the unnormalized output, straight from TMEM to the item's partial rows in the arena (no
  // shared-memory staging)
  wait_bar(bar_pv, items & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  ++items;
  bool const real = row < 112;
  {
    // the unnormalized output straight from TMEM: warp w takes lanes 32 (w % 4) + 16 (w / 4) .. +
    // 15 and every column, so four consecutive threads hold 32 contiguous bytes of a row (each
    // store instruction writes whole 32-byte sectors)
    uint32_t r[64];
    int const lane = tid & 31, row0 = 32 * (warp & 3) + 16 * (warp >> 2) + (lane >> 2);
    load_acc16x256(acc_o + (uint32_t(32 * (warp & 3) + 16 * (warp >> 2)) << 16), r);
    float *const partial = reinterpret_cast<float *>(arena + kAttnPartial) +
                           (size_t(b) * ASEGS + s) * 112 * HD + 2 * (lane & 3);
#pragma unroll
    for (int h8 = 0; h8 < 2; ++h8) {
      int const rr = row0 + 8 * h8;
      if (rr < 112)
#pragma unroll
        for (int k = 0; k < 16; ++k)
          *reinterpret_cast<float2 *>(partial + rr * HD + 8 * k) = make_float2(
              __uint_as_float(r[4 * k + 2 * h8]), __uint_as_float(r[4 * k + 2 * h8 + 1]));
    }
  }
  float const row_sum = part_sum + xch[384 + row];
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  // every thread's partial stores precede the barrier; each row's stats record then publishes the
  // row (release)
  consumer_sync();
  if (half == 0 && real)
    store_ll_release(arena + kAttnStats + ((size_t(b) * ASEGS + s) * 112 + row) * 16,
                     __float_as_uint(row_max), __float_as_uint(row_sum),
                     inbox_tag(generation, layer));
  // xch overlays activation-ring slots that the next GEMM's bulk copies refill (async proxy): the
  // generic accesses are ordered before them here (after the stats publish, still ahead of the
  // combine's closing barrier and the arrivals that let those copies proceed)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

// ===== combine: per (row n, head h) the segments merged in order, normalized, BF16, MXFP8 (o_proj
// input) ===== Pair p = (row, head) goes to CTA p % 144, warps 2 j and 2 j + 1 (j = p / 144: one
// round for every count); warp 2 j + v takes dim half v (lane l: dims 64 v + 2 l, + 1; a 32-dim
// scale group is sixteen lanes). Lane l acquires the stats record of segment l of the pair's row
// (it publishes the segment's partial row), then the warp loads every segment's partials in one
// round. The per-dim FP32 sums run over the segments in order.
__device__ void combine(Args const &a, Call const &c, uint8_t *smem, Control const *ctl, int tid,
                        int layer, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, lane = tid & 31, half = warp & 1;
  uint32_t const tag = inbox_tag(generation, layer);
  // CTA u takes the pairs of the heads of o_proj split u / kSplitCtas (pair q = (warp >> 1)
  // kSplitCtas + u % kSplitCtas of the split's R x heads), so each split's counter waits for those
  // CTAs only
  int const split = int(blockIdx.x) / kSplitCtas, h0 = split_first(kO, split),
            heads = split_first(kO, split + 1) - h0;
  static_assert(RCAP * (QH - 2 * (QH / 3)) <= kSplitCtas * 4 && ASEGS == 32);
  int const p = (warp >> 1) * kSplitCtas + int(blockIdx.x) % kSplitCtas;
  if (p < c.rows * heads) {
    int const n = p / heads, h = h0 + p % heads, b = n / ROWS, t = n % ROWS, row = t * QH + h;
    int const segments = ctl->segments[b];
    float const *partial = reinterpret_cast<float const *>(arena + kAttnPartial) +
                           (size_t(b) * ASEGS * 112 + row) * HD + 64 * half + 2 * lane;
    uint4 st = make_uint4(__float_as_uint(kNegInf), tag, 0u, tag);
    if (lane < segments) {
      // relaxed polling (no L1 invalidation per round), then one acquire fence: the record's
      // release publishes the segment's partial row
      uint8_t const *stats = arena + kAttnStats + ((size_t(b) * ASEGS + lane) * 112 + row) * 16;
      do
        st = load_ll_relaxed(stats);
      while (st.y != tag || st.w != tag);
      fence_acquire_gpu();
    }
    __syncwarp();
    float2 v[ASEGS];
#pragma unroll
    for (int s = 0; s < ASEGS; ++s)
      v[s] = s < segments ? __ldcg(reinterpret_cast<float2 const *>(partial + size_t(s) * 112 * HD))
                          : make_float2(0.f, 0.f);
    // every item of the request read its q (each released its stats after): the pair's q elements
    // are zeroed back (warp half v: elements 16 v + lane, lanes < 16)
    if (lane < 16)
      zero_sv(arena + kQ + ((size_t(n) * QH + h) * 32 + 16 * half + lane) * 8);
    float m = __uint_as_float(st.x);
#pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
      m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, mask));
    float const f_own = lane < segments ? exp2f(__uint_as_float(st.x) - m) : 0.f;
    float const l_own = __uint_as_float(st.z);
    // four running sums per value (segments s = 4 i + k into sum k), added in a fixed order;
    // segments past the request's own count contribute exact zeros (their f, l and partials are 0),
    // so the loop runs branch-free
    float num[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}}, den[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < ASEGS; ++s) {
      float const f = __shfl_sync(0xffffffffu, f_own, s), l = __shfl_sync(0xffffffffu, l_own, s);
      num[0][s & 3] = fmaf(v[s].x, f, num[0][s & 3]);
      num[1][s & 3] = fmaf(v[s].y, f, num[1][s & 3]);
      den[s & 3] = fmaf(l, f, den[s & 3]);
    }
    float const n0 = (num[0][0] + num[0][1]) + (num[0][2] + num[0][3]);
    float const n1 = (num[1][0] + num[1][1]) + (num[1][2] + num[1][3]);
    float const d = (den[0] + den[1]) + (den[2] + den[3]);
    uint32_t const ry =
        pack_bf16(n0 / d, n1 / d); // both BF16 roundings in one conversion (RNE each)
    float const y[2] = {__uint_as_float(ry << 16), __uint_as_float(ry & 0xffff0000u)};
    float amax = fmaxf(fabsf(y[0]), fabsf(y[1]));
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    int const col = h * HD + 64 * half + 2 * lane;
    *reinterpret_cast<uint16_t *>(arena + kActO + act_value(n, col)) =
        uint16_t(to_e4m3x2(y[0] * inv, y[1] * inv));
    if ((lane & 15) == 0)
      arena[kActO + act_scale(n, col)] = uint8_t(scale);
  }
  // the o_proj activation pages written above are read by the producer's bulk copies (async
  // proxy): the generic writes are ordered before them, ahead of the split counter release below
  asm volatile("fence.proxy.async.global;" ::: "memory");
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(split_counter(arena, layer, 0, split), 1u);
}

// ===== o_proj / down epilogue: the TP4 push. CTA u takes the word columns c = 128 g .. 128 g + 127
// (g = u / 9; word c carries columns c, c + 2048, c + 4096: tiles g, g + 16, g + 32) of the rows of
// part u % 9 of the call's rows; thread i: row first + i / 64, word columns 128 g + 2 (i % 64),
// + 1. It polls the three tiles' split partials (all in flight), sums the splits in their fixed
// order, rounds this rank's partials to BF16 and pushes the two words (16 bytes) to the four ranks'
// inboxes of the call's count (sender = this rank; no fence, no counter: the receivers poll the
// words) =====
__device__ void push_epilogue(Args const &a, Call const &c, int tid, int layer, int gemm,
                              uint32_t tag, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const u = int(blockIdx.x), g = u / 9, part = u % 9;
  static_assert(kGrid == 16 * 9 && (RCAP + 8) / 9 * 64 <= kConsumers);
  int const per = (c.rows + 8) / 9, first = min(c.rows, part * per),
            last = min(c.rows, first + per);
  int const n = first + tid / 64, j = tid % 64;
  if (n >= last)
    return;
  uint2 w[9];
  uint8_t *const elems =
      partial_elems(arena, kGrid + unit_of(gemm, g, 0), n, j); // the o / down buffer
  poll_sv<9, PushPairs>(w, elems);
  uint32_t lo[3], hi[3];
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    float s0 = sv_decode(w[3 * t].x), s1 = sv_decode(w[3 * t].y);
#pragma unroll
    for (int sp = 1; sp < 3; ++sp) {
      s0 += sv_decode(w[3 * t + sp].x);
      s1 += sv_decode(w[3 * t + sp].y);
    }
    lo[t] = f2bf(s0);
    hi[t] = f2bf(s1);
  }
  uint64_t const w0 = tp_word(lo[0], lo[1], lo[2], tag), w1 = tp_word(hi[0], hi[1], hi[2], tag);
  size_t const offset = (gemm == kO ? kInboxO : kInboxDown) + size_t(c.requests - 1) * kInboxCount +
                        size_t(a.rank) * kInboxSender +
                        (size_t(n) * kInboxWords + 2 * inbox_pair(128 * g + 2 * j)) * 8;
#pragma unroll
  for (int r = 0; r < TP; ++r)
    asm volatile("st.volatile.global.v2.b64 [%0],{%1,%2};" ::"l"(a.arena[r] + offset), "l"(w0),
                 "l"(w1)
                 : "memory");
  zero_sv_all<PushPairs>(elems, std::make_integer_sequence<int, 9>{});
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
  // row n from its three splits' elements gv[2 s] (gate channels 2 lane, 2 lane + 1), gv[2 s + 1]
  // (the matching up channels)
  auto row = [&](uint2 const *gv, int n) {
    float gate[2], up[2], gs[2], us[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        float const g = sv_decode(j ? gv[2 * s].y : gv[2 * s].x);
        float const v = sv_decode(j ? gv[2 * s + 1].y : gv[2 * s + 1].x);
        gs[j] = s ? gs[j] + g : g;
        us[j] = s ? us[j] + v : v;
      }
    }
    // the BF16 roundings pairwise (RNE each, as bf16r)
    uint32_t const rg = pack_bf16(gs[0], gs[1]), ru = pack_bf16(us[0], us[1]);
    gate[0] = fminf(__uint_as_float(rg << 16), 7.f);
    gate[1] = fminf(__uint_as_float(rg & 0xffff0000u), 7.f);
    up[0] = fminf(fmaxf(__uint_as_float(ru << 16), -7.f), 7.f);
    up[1] = fminf(fmaxf(__uint_as_float(ru & 0xffff0000u), -7.f), 7.f);
    float yv[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float const sigmoid = 1.0f / (1.0f + expf(-gate[j] * 1.702f));
      yv[j] = gate[j] * sigmoid * (up[j] + 1.0f);
    }
    uint32_t const ry = pack_bf16(yv[0], yv[1]);
    float const y[2] = {__uint_as_float(ry << 16), __uint_as_float(ry & 0xffff0000u)};
    float amax = fmaxf(fabsf(y[0]), fabsf(y[1]));
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1)
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, mask));
    float inv;
    int const scale = e8m0_from_amax(amax, &inv);
    int const col = 64 * tile + 2 * lane;
    *reinterpret_cast<uint16_t *>(arena + kActDown + act_value(n, col)) =
        uint16_t(to_e4m3x2(y[0] * inv, y[1] * inv));
    if ((lane & 15) == 0)
      arena[kActDown + act_scale(n, col)] = uint8_t(scale);
  };
  // warp w takes rows first + w and (if any) first + w + 8, polled together
  static_assert((RCAP + 2) / 3 <= 16);
  int const n0 = first + warp;
  uint8_t *const elems = partial_elems(arena, tile * 3, n0, lane);
  if (n0 + 8 < last) {
    uint2 gv[12];
    poll_sv<12, GateUpPairs>(gv, elems);
    row(gv, n0);
    row(gv + 6, n0 + 8);
    zero_sv_all<GateUpPairs>(elems, std::make_integer_sequence<int, 12>{});
  } else if (n0 < last) {
    uint2 gv[6];
    poll_sv<6, GateUpPairs>(gv, elems);
    row(gv, n0);
    zero_sv_all<GateUpPairs>(elems, std::make_integer_sequence<int, 6>{});
  }
  asm volatile("fence.proxy.async.global;" ::: "memory");
  consumer_sync();
  if (tid == 0)
    add_release_gpu(split_counter(arena, layer, 1, u / kSplitCtas), 1u);
}

} // namespace
} // namespace DRAFT_NS::kernels
