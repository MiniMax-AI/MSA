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

// Poll vector offsets (LL vectors of 16 bytes) of the non-GEMM phases.
struct EmbedVectors { // a norm thread's embedding pieces
  __host__ __device__ static constexpr int64_t at(int k) { return int64_t(k) * kConsumers * 16; }
};
struct InboxVectors { // a norm thread's pieces of the four senders: vector m TP + r = piece m of
                      // sender r
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t(k % TP) * NCAP * H * 4 + int64_t(k / TP) * kConsumers * 16;
  }
};
struct QVectors { // an attention thread's q vectors: vector tid of token k's head-group words (4
                  // KiB per token and group)
  __host__ __device__ static constexpr int64_t at(int k) { return int64_t(k) * OK * 4; }
};
struct BlockKVVectors { // a block row's k (vectors 0, 1) and v (2, 3) chunk
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t(k >> 1) * NCAP * HD * 4 + 16 * (k & 1);
  }
};
struct GateUpVectors { // a row's gate (even) and up (odd) channel pairs of the three splits, then
                       // those of row + 8
  __host__ __device__ static constexpr int64_t at(int k) {
    return int64_t((k % 6) >> 1) * NCAP * 128 * 8 + int64_t(k / 6) * 8 * 128 * 8 + (k & 1) * 64 * 8;
  }
};

// ===== embedding: the owner rank of each row's id pushes its BF16 row to the four ranks' embedding
// inboxes as LL words tagged with embed_tag(call generation) ===== `id` is the token of row
// blockIdx.x (loaded at kernel entry; one row per CTA).
__device__ void embedding_push(Args const &a, Call const &c, int tid, int64_t id,
                               uint32_t generation) {
  uint64_t const policy = evict_first_policy();
  constexpr int kPieces = H / 4 / kConsumers;
  static_assert(H / 4 % kConsumers == 0 && RCAP <= kGrid);
  int const n = int(blockIdx.x);
  if (n >= c.rows)
    return;
  bool const valid = id >= 0 && id < int64_t(TP) * a.vocab_rows;
  // ids outside the vocabulary embed as zeros (the TP sum of four empty partials), pushed by rank 0
  int const owner = valid ? int(id / a.vocab_rows) : 0;
  if (owner != a.rank)
    return;
  uint2 const *src =
      reinterpret_cast<uint2 const *>(a.embed + size_t(valid ? id - owner * a.vocab_rows : 0) * H);
  // every piece of the thread in flight before the stores (the stores wait on their loads: a
  // load-store loop would serialize one HBM round trip per piece)
  uint2 v[kPieces];
#pragma unroll
  for (int m = 0; m < kPieces; ++m)
    v[m] = valid ? ldg_ef(src + tid + kConsumers * m, policy) : make_uint2(0, 0);
  // the peers' words first (their NVLink latency is the longer one), this rank's last
#pragma unroll
  for (int k = 1; k <= TP; ++k) {
    uint8_t *const inbox_r = a.arena[(a.rank + k) & (TP - 1)] + kEmbedInbox;
#pragma unroll
    for (int m = 0; m < kPieces; ++m)
      store_ll(inbox_r + (size_t(n) * H + 4 * (tid + kConsumers * m)) * 4, v[m].x, v[m].y,
               embed_tag(generation));
  }
}

// Each row runs on kNormCtas norm CTAs (kNormCta0 + kNormCtas n + h, the last CTAs of the grid):
// all poll the whole row and form its x and sum of squares (identical arithmetic, so identical
// factors), each normalizes, quantizes and stores its part of the row (its pieces kPieces /
// kNormCtas h ..) and keeps its own copy h of the residual row.
constexpr int kNormCta0 = kGrid - kNormCtas * RCAP;
constexpr int kInboxBackoff = 128; // ns: a norm thread's inbox polls before its first words arrive
constexpr int kEpilogueDelay =
    256; // ns: a split-K epilogue's first partial poll (the tile's other splits still drain)
// The sum of a value over the 256 consumer threads (warp shuffles, then the warp partials in warp
// order). ctl->red has no earlier reader still pending: a norm phase's previous block sum is
// separated from this one by CTA barriers.
__device__ __forceinline__ float norm_sum(Control *ctl, float v, int tid) {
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
// ===== row norm: (TP4 sum +) residual + Gemma RMSNorm, then MXFP8 into `act` (or the BF16 output)
// ===== Stage 0: the embedding row starts the residual stream. Otherwise x = bf16(rank-ordered FP32
// sum of the four BF16 partials) + residual (unrounded) feeds the norm and the residual keeps
// bf16(x); the partials are LL words of the inbox, polled until each carries `tag`. Thread i owns
// the 4-column pieces i + 256 m (m < 6); a 32-column scale group is the pieces of eight consecutive
// lanes.
__device__ void norm_rows(Args const &a, Call const &c, uint8_t *smem, int tid, size_t inbox,
                          uint32_t tag, uint16_t const *weight, int act_gemm, int act_layer,
                          bool output, uint32_t generation) {
  constexpr int kPieces = H / 4 / kConsumers, kPart = kPieces / kNormCtas;
  uint8_t *const arena = own_arena(a);
  Control *ctl = control(smem);
  bool const embedding = inbox == kEmbedInbox;
  static_assert(kNormCta0 >= 0 && kNormCta0 + kNormCtas * RCAP <= kGrid);
  static_assert(kPieces % kNormCtas == 0);
  int const slot = int(blockIdx.x) - kNormCta0, nrow = slot / kNormCtas, part = slot % kNormCtas;
  bool const has_row = slot >= 0 && nrow < c.rows;
  if (has_row) {
    int const n = nrow;
    // the norm weights of the CTA's pieces (1 + w as FP32 pairs) form while the inputs are awaited
    uint64_t w1[kPart][2];
#pragma unroll
    for (int i = 0; i < kPart; ++i) {
      uint2 const wv = __ldg(
          reinterpret_cast<uint2 const *>(weight + 4 * (tid + kConsumers * (kPart * part + i))));
      uint64_t const one = f2(1.f, 1.f);
      w1[i][0] = add2(one, bf2f2(wv.x));
      w1[i][1] = add2(one, bf2f2(wv.y));
    }
    consumer_sync();
    uint16_t *residual =
        reinterpret_cast<uint16_t *>(arena + kResidual) + (size_t(part) * NCAP + n) * H;
    uint64_t x[kPieces][2]; // the pieces' x as FP32 pairs (columns 4 j' + {0, 1}, {2, 3})
    if (embedding) {
      // the owner rank's LL words of the thread's pieces, until each carries the call's embedding
      // tag
      uint8_t const *words = arena + kEmbedInbox + (size_t(n) * H + 4 * tid) * 4;
      uint4 e[kPieces];
      poll_ll<kPieces, EmbedVectors, kInboxBackoff>(e, words, embed_tag(generation));
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        x[m][0] = bf2f2(e[m].x);
        x[m][1] = bf2f2(e[m].z);
      }
    } else {
      // every rank's LL words of the thread's pieces, all in flight per round, until each carries
      // the tag
      uint8_t const *words = arena + inbox + (size_t(n) * H + 4 * tid) * 4;
      // the residual pieces (this CTA's copy of the row) load while the partials are awaited
      uint2 rv[kPieces];
#pragma unroll
      for (int m = 0; m < kPieces; ++m)
        rv[m] = __ldcg(reinterpret_cast<uint2 const *>(residual + 4 * (tid + kConsumers * m)));
      uint4 w[kPieces * TP];
      poll_ll<kPieces * TP, InboxVectors, kInboxBackoff>(w, words, tag);
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        uint32_t const rw[2] = {rv[m].x, rv[m].y};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
          // the rank-ordered FP32 sum of the four BF16 pairs, BF16, + residual
          uint64_t sum = bf2f2(j ? w[m * TP].z : w[m * TP].x);
#pragma unroll
          for (int r = 1; r < TP; ++r)
            sum = add2(sum, bf2f2(j ? w[m * TP + r].z : w[m * TP + r].x));
          x[m][j] = add2(bf16r2(sum), bf2f2(rw[j]));
        }
      }
    }
    float ss = 0.f;
#pragma unroll
    for (int m = 0; m < kPieces; ++m) {
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        float2 const v = f2v(x[m][j]);
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
      }
    }
    float const factor = rsqrtf(norm_sum(ctl, ss, tid) / float(H) + a.eps);
    // y = bf16((x * factor) * (1 + w)) and its MXFP8 codes in packed FP32x2 instructions (the same
    // IEEE operations in the same order as one value at a time)
    uint64_t const f = f2(factor, factor);
    uint32_t const atag = act_tag(generation, act_layer, act_gemm);
#pragma unroll
    for (int i = 0; i < kPart; ++i) {
      int const m = kPart * part + i, col = 4 * (tid + kConsumers * m);
      uint64_t y2[2];
#pragma unroll
      for (int j = 0; j < 2; ++j) {
        // the CTA's piece m (the selects pick from registers: the part is per CTA)
        uint64_t xs = x[i][j];
#pragma unroll
        for (int h = 1; h < kNormCtas; ++h)
          xs = part == h ? x[kPart * h + i][j] : xs;
        y2[j] = bf16r2(mul2(mul2(xs, f), w1[i][j]));
      }
      float2 const ylo = f2v(y2[0]), yhi = f2v(y2[1]);
      if (output) {
        *reinterpret_cast<uint2 *>(a.out + size_t(n) * H + col) =
            make_uint2(pack_bf16(ylo.x, ylo.y), pack_bf16(yhi.x, yhi.y));
        continue;
      }
      float amax = fmaxf(fmaxf(fabsf(ylo.x), fabsf(ylo.y)), fmaxf(fabsf(yhi.x), fabsf(yhi.y)));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      uint64_t const iv = f2(inv, inv);
      float2 const q0 = f2v(mul2(y2[0], iv)), q1 = f2v(mul2(y2[1], iv));
      // the piece is word (tid & 31) of page col / 128 (its group's scale code rides in the word's
      // high byte)
      int const page = col >> 7;
      store_ll2_gpu(arena + act_word(act_gemm, page, n, tid & 31),
                    to_e4m3x2(q0.x, q0.y) | (to_e4m3x2(q1.x, q1.y) << 16), act_high(atag, scale));
    }
    // the CTA's residual copy keeps bf16(x), stored after the GEMM's activation words (only this
    // CTA reads it, in the next norm phase)
    if (!output)
#pragma unroll
      for (int m = 0; m < kPieces; ++m) {
        float2 const lo = f2v(x[m][0]), hi = f2v(x[m][1]);
        *reinterpret_cast<uint2 *>(residual + 4 * (tid + kConsumers * m)) =
            make_uint2(pack_bf16(lo.x, lo.y), pack_bf16(hi.x, hi.y));
      }
  }
  // the words are self-validating (tagged): the GEMM phase's loaders poll them directly
  static_assert(kNormCtas * RCAP <= kGrid);
  consumer_sync();
}

// ===== qkv epilogue: the split's rows of its tile (q head t < 16, k 16, v 17) reduced, BF16; q / k
// get the per-head Gemma norm and NeoX RoPE (dims 0-63); q to the arena and k / v to the layer's
// caches, q and the block's k / v rows also as LL words for the attention (no counter) ===== Warp w
// takes rows first + w, + 8, ...; lane l holds dims 4 l .. 4 l + 3 (the RoPE partner of dims 0-31
// sits in lane l ^ 8).
__device__ void qkv_epilogue(Args const &a, Call const &c, uint8_t *smem, int tid, int layer, int u,
                             uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(kQkv), split = u % gemm_splits(kQkv);
  uint32_t const tag = partial_tag(generation, layer, kQkv), qtag = inbox_tag(generation, layer);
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
      float const *table = a.cos_sin + size_t(a.positions[n]) * ROT + 2 * (lane & 15);
      cs = __ldg(reinterpret_cast<float2 const *>(table));
      sn = __ldg(reinterpret_cast<float2 const *>(table + ROT / 2));
    }
    float4 const s = reduce_pairs<gemm_splits(kQkv)>(arena, kQkv, tile, n, lane, tag);
    float v[4] = {bf16r(s.x), bf16r(s.y), bf16r(s.z), bf16r(s.w)};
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
      uint8_t *const q = arena + kQ + (size_t(n) * OK + tile * HD + 2 * lane) * 4;
      store_ll2_gpu(q, lo, qtag);
      store_ll2_gpu(q + 64 * 4, hi, qtag);
      continue;
    }
    uint8_t *const kv = arena + kBlockKV + ((size_t(tile - QH) * NCAP + n) * HD + 2 * lane) * 4;
    store_ll2_gpu(kv, lo, qtag);
    store_ll2_gpu(kv + 64 * 4, hi, qtag);
    int64_t const slot = a.slot_mapping[n];
    if (control(smem)->writes[n]) {
      uint16_t *const row = (tile == QH ? l.k_cache : l.v_cache) + size_t(slot) * HD;
      *reinterpret_cast<uint32_t *>(row + 2 * lane) = lo;
      *reinterpret_cast<uint32_t *>(row + 64 + 2 * lane) = hi;
    }
  }
  static_assert(RCAP <=
                8); // a split has at most one row per warp: thread 0's row is the CTA's first
  consumer_sync();
}

// One dims half of the item's K (or V) rows, [ASEG keys][128 B] (SW128), and the key groups of a
// consumer thread.
constexpr int kKeyGroups = ASEG / 16;
static_assert(ASEG == 64 && kKvPage % 1024 == 0);
// ===== attention on tcgen05: the CTA's work item (request b, segment s of at most ASEG = 64 keys
// of its window), the head group's 56 query rows (rows 56-127 zero) as one M128 tile in a single
// pass: S = Q K^T into TMEM, the row softmax on all eight warps (thread = row: the FP32 max over
// the item's keys, then p = exp2(s - max), their FP32 sum and P in BF16 over K's buffer), O = P V
// on tcgen05 (V's [key][dim] rows as the MN-major B operand), then the unnormalized output and the
// row stats. `items` counts the CTA's items of the call (the MMA barriers' parity). Consumer thread
// t moves the 16-byte chunk t & 15 of keys (t >> 4) + 16 j of K and V. =====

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
  uint8_t *const sk = smem + kScratch + 32768, *const sv = sk + 2 * kKvPage;
  uint64_t const policy = evict_first_policy();
  int const chunk = tid & 15;
#pragma unroll
  for (int j = 0; j < kKeyGroups; ++j) {
    int const key = (tid >> 4) + 16 * j;
    uint32_t const offset = (chunk >> 3) * kKvPage + sw128(key, chunk & 7);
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
  int const warp = tid >> 5, b = ctl->item_request, s = ctl->item_segment, g = ctl->item_group;
  uint8_t *const sq = smem + kScratch; // Q: 2 pages (dims 0-63, 64-127) of [128 rows][128 B]
  uint8_t *const sk =
      sq +
      32768; // K: 2 pages (dims) of [64 keys][128 B]; then P: one page [128 rows][128 B] over both
  uint8_t *const sv = sk + 2 * kKvPage; // V: 2 pages (dims) of [64 keys][128 B]
  uint32_t const bar_s = smem_address(smem + kBarAttnS), bar_pv = smem_address(smem + kBarAttnPV);
  uint32_t const acc_s = tmem + kAttnS, acc_o = tmem + kAttnO;
  int const keys = ctl->keys[b],
            first = ctl->kv_len[b] - keys + s * ASEG; // the position of the item's key 0
  int const count = min(keys - s * ASEG, ASEG);
  // Q rows from the qkv epilogue's LL words (the group's 56 rows t * 8 + local head; rows 56-127
  // zero) and the late K / V rows from the block's LL words; the early rows' cp.async group was
  // committed before the layer's GEMMs
  uint32_t const tag = inbox_tag(generation, layer);
  uint8_t const *q = arena + kQ + (size_t(ROWS * b) * OK + size_t(g) * kGroupHeads * HD) * 4;
  // the thread's first late K / V row (if any) is polled in the same rounds as its q vectors;
  // further late rows (only for slot mappings that put two late keys in one key group) follow one
  // by one
  uint32_t late = ctl->late[tid];
  int const chunk = tid & 15;
  int key0 = -1;
  uint8_t const *kv0 = arena;
  if (late != 0) {
    key0 = (tid >> 4) + 16 * (__ffs(late) - 1);
    kv0 = arena + kBlockKV + (size_t(ctl->late_row[key0]) * HD + 8 * chunk) * 4;
    late &= late - 1;
  }
  // Q's padding rows first (local stores ahead of the poll; the qkv MMAs that read this region
  // retired)
  for (int row = kGroupRows + (tid >> 4); row < 128; row += 16)
    *reinterpret_cast<uint4 *>(sq + (chunk >> 3) * 16384 + sw128(row, chunk & 7)) =
        make_uint4(0, 0, 0, 0);
  {
    // the vectors still pending reload together each round (q: bits 0-6, the late row: bits 0-3 of
    // kv_pending)
    static_assert(kGroupHeads * HD * 4 ==
                  kConsumers * 16); // a token's group words: one 16-byte vector per thread
    uint4 w[ROWS], kv[4];
#pragma unroll
    for (int k = 0; k < ROWS; ++k)
      w[k] = make_uint4(0, 0, 0, 0);
#pragma unroll
    for (int k = 0; k < 4; ++k)
      kv[k] = make_uint4(0, 0, 0, 0);
    uint32_t pending = (1u << ROWS) - 1u, kv_pending = key0 >= 0 ? 0xfu : 0u;
    while ((pending | kv_pending) != 0) {
      load_ll_pending<QVectors, true>(w, q + tid * 16, pending,
                                      std::make_integer_sequence<int, ROWS>{});
      load_ll_pending<BlockKVVectors, true>(kv, kv0, kv_pending,
                                            std::make_integer_sequence<int, 4>{});
      uint32_t const left = still_pending<ROWS>(w, pending, tag),
                     kv_left = still_pending<4>(kv, kv_pending, tag);
      if (left == pending && kv_left == kv_pending)
        __nanosleep(64); // nothing new this round: the qkv epilogues are still running
      pending = left;
      kv_pending = kv_left;
    }
    // vector tid of token k: local head tid / 32, dims 4 (tid % 32) .. + 3 (8 bytes of a 16-byte
    // chunk)
#pragma unroll
    for (int k = 0; k < ROWS; ++k) {
      int const row = k * kGroupHeads + (tid >> 5), lane = tid & 31;
      *reinterpret_cast<uint2 *>(sq + (lane >> 4) * 16384 + sw128(row, (lane & 15) >> 1) +
                                 (lane & 1) * 8) = make_uint2(w[k].x, w[k].z);
    }
    if (key0 >= 0) {
      uint32_t const offset = (chunk >> 3) * kKvPage + sw128(key0, chunk & 7);
      *reinterpret_cast<uint4 *>(sk + offset) = make_uint4(kv[0].x, kv[0].z, kv[1].x, kv[1].z);
      *reinterpret_cast<uint4 *>(sv + offset) = make_uint4(kv[2].x, kv[2].z, kv[3].x, kv[3].z);
    }
  }
  for (uint32_t m = late; m != 0; m &= m - 1) {
    int const key = (tid >> 4) + 16 * (__ffs(m) - 1), n = ctl->late_row[key];
    uint4 w[4];
    poll_ll<4, BlockKVVectors, 0, true>(w, arena + kBlockKV + (size_t(n) * HD + 8 * chunk) * 4,
                                        tag);
    uint32_t const offset = (chunk >> 3) * kKvPage + sw128(key, chunk & 7);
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
                      value_desc(sk + p * kKvPage) + uint64_t(2 * kk), bf16_idesc(128, ASEG),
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
  // the S MMA's reads of Q and K (async proxy) are complete: ordered before the generic xch and P
  // writes over them
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  float row_max, part_sum = 0.f;
  {
    // the half's 32 S columns (keys 32 half ..)
    float v[32];
    load_acc32(acc_s + lane_base + 32 * half, v);
    float m = kNegInf;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      if (32 * half + i < count)
        m = fmaxf(m, v[i] * kSoftmaxScaleLog2);
    xch[128 * half + row] = m;
    consumer_sync();
    row_max = fmaxf(xch[row], xch[128 + row]);
    // p = exp2(s - max), the half's FP32 sum, P in BF16 over K's buffer (free: the S MMA retired):
    // one SW128 page [128 rows][64 keys], the half's keys in chunks 4 half .. 4 half + 3 of the row
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      v[i] = 32 * half + i < count ? exp2f(v[i] * kSoftmaxScaleLog2 - row_max) : 0.f;
      part_sum += v[i];
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      uint4 const w =
          make_uint4(pack_bf16(v[8 * c], v[8 * c + 1]), pack_bf16(v[8 * c + 2], v[8 * c + 3]),
                     pack_bf16(v[8 * c + 4], v[8 * c + 5]), pack_bf16(v[8 * c + 6], v[8 * c + 7]));
      *reinterpret_cast<uint4 *>(sk + sw128(row, 4 * half + c)) = w;
    }
    xch[256 + 128 * half + row] = part_sum;
  }
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync(); // P written
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  if (tid < 32) {
    if (elect_one()) {
#pragma unroll
      for (int kk = 0; kk < ASEG / 16; ++kk)
        mma_bf16_tc(acc_o, value_desc(sk) + uint64_t(2 * kk), mn_desc(sv + kk * 2048, kKvPage),
                    bf16_idesc(128, 128) | (1u << 16), kk != 0);
      tc_commit(bar_pv);
    }
    __syncwarp();
  }
  // the unnormalized output: warps w and w + 4 load columns 0-63 and 64-127 of TMEM lanes 32 (w %
  // 4) .. into a staging tile [56 rows][512 B] past xch (its 16-byte chunks XOR-swizzled by row),
  // then every warp stores whole rows: one coalesced 512-byte line per row
  wait_bar(bar_pv, items & 1);
  asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory");
  ++items;
  bool const real = row < kGroupRows;
  // the request row of item row r (token r / 8, head 8 g + r % 8)
  auto request_row = [&](int r) {
    return (r / kGroupHeads) * QH + g * kGroupHeads + r % kGroupHeads;
  };
  uint8_t *const stage = sq + 2048;
  {
    float o[64];
    load_acc64(acc_o + lane_base + 64 * half, o);
    if (real)
#pragma unroll
      for (int j = 0; j < 16; ++j)
        *reinterpret_cast<float4 *>(stage + row * 512 + (((16 * half + j) ^ (row & 7)) << 4)) =
            make_float4(o[4 * j], o[4 * j + 1], o[4 * j + 2], o[4 * j + 3]);
  }
  if (half == 0 && real) {
    float *stats = reinterpret_cast<float *>(arena + kAttnStats + size_t(layer) * kAttnStatsLayer) +
                   ((size_t(b) * ASEGS + s) * 112 + request_row(row)) * 2;
    store_sv2(stats,
              make_uint2(~__float_as_uint(row_max), ~__float_as_uint(part_sum + xch[384 + row])));
  }
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync(); // staged
  {
    float *const partial =
        reinterpret_cast<float *>(arena + kAttnPartial + size_t(layer) * kAttnPartialLayer) +
        (size_t(b) * ASEGS + s) * 112 * HD;
    int const lane = tid & 31;
#pragma unroll 2
    for (int r = warp; r < kGroupRows; r += 8) {
      uint4 const v = *reinterpret_cast<uint4 const *>(stage + r * 512 + ((lane ^ (r & 7)) << 4));
      store_sv4(partial + request_row(r) * HD + 4 * lane, make_uint4(~v.x, ~v.y, ~v.z, ~v.w));
    }
  }
  // xch and the staging tile overlay the GEMM phases' activation pages and panels (read by the MMAs
  // and the scale copies, async proxy): the generic accesses are ordered before them here (the
  // words self-validate: no flag)
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory");
  consumer_sync();
}

// ===== combine: per (row n, head h) the segments merged in order, normalized, BF16, MXFP8 (o_proj
// input) ===== Pair p = (n, h) runs on CTA kCombineCta0 + p (CTAs without an attention item: they
// would only wait for the items); warp w takes segments 8 w .. 8 w + 7 (every lane polls their
// self-validating words), lane l dims 4 l .. 4 l + 3, so every segment's stats and partial are in
// flight together; the warps' maxima and sums meet in shared memory (warp order). (CTAs 32 .. 127
// also run attention items: their combine starts once their item is done, and waits for every item)
constexpr int kCombineCta0 = 32, kWarpSegs = ASEGS / 8;
static_assert(kCombineCta0 + RCAP * QH <= kGrid && ASEGS == 64 && kWarpSegs == 8);
__device__ void combine(Args const &a, Call const &c, Control const *ctl, uint8_t *smem, int tid,
                        int layer, uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const warp = tid >> 5, lane = tid & 31;
  int const p = int(blockIdx.x) - kCombineCta0;
  if (p >= 0 && p < c.rows * QH) {
    int const n = p / QH, h = p % QH, b = n / ROWS, t = n % ROWS, row = t * QH + h;
    int const segments = ctl->segments[b];
    float *const partial =
        reinterpret_cast<float *>(arena + kAttnPartial + size_t(layer) * kAttnPartialLayer) +
        size_t(b) * ASEGS * 112 * HD;
    float *const stats =
        reinterpret_cast<float *>(arena + kAttnStats + size_t(layer) * kAttnStatsLayer) +
        size_t(b) * ASEGS * 112 * 2;
    // the reduction scratch: K's part of the attention scratch (CTAs without an item never use it)
    float *const xmax = reinterpret_cast<float *>(smem + kScratch + 32768);
    float *const xden = xmax + 8;
    float4 *const xnum = reinterpret_cast<float4 *>(xmax + 16);
    int const s0 = kWarpSegs * warp;
    int const live = min(max(segments - s0, 0), kWarpSegs);
    // the warp's segments' self-validating words (lane l: dims 4 l .. 4 l + 3, and every segment's
    // stats), every round's loads in flight together, until each of the live segments' words is
    // nonzero
    uint4 ov[kWarpSegs];
    uint2 sv[kWarpSegs];
    for (uint32_t pending = (1u << live) - 1u; pending != 0;) {
#pragma unroll
      for (int j = 0; j < kWarpSegs; ++j) {
        ov[j] = load_sv4(partial + (size_t(s0 + j) * 112 + row) * HD + 4 * lane);
        sv[j] = load_sv2(stats + ((s0 + j) * 112 + row) * 2);
      }
      uint32_t left = pending;
#pragma unroll
      for (int j = 0; j < kWarpSegs; ++j)
        if (ov[j].x != 0 && ov[j].y != 0 && ov[j].z != 0 && ov[j].w != 0 && sv[j].x != 0 &&
            sv[j].y != 0)
          left &= ~(1u << j);
      if (left == pending)
        __nanosleep(32);
      pending = left;
    }
    float2 st[kWarpSegs];
    float4 o[kWarpSegs];
#pragma unroll
    for (int j = 0; j < kWarpSegs; ++j) {
      bool const on = j < live;
      st[j] = on ? make_float2(__uint_as_float(~sv[j].x), __uint_as_float(~sv[j].y))
                 : make_float2(kNegInf, 0.f);
      o[j] = on ? make_float4(__uint_as_float(~ov[j].x), __uint_as_float(~ov[j].y),
                              __uint_as_float(~ov[j].z), __uint_as_float(~ov[j].w))
                : make_float4(0.f, 0.f, 0.f, 0.f);
    }
    float m = st[0].x;
#pragma unroll
    for (int j = 1; j < kWarpSegs; ++j)
      m = fmaxf(m, st[j].x);
    if (lane == 0)
      xmax[warp] = m;
    consumer_sync();
#pragma unroll
    for (int w = 0; w < 8; ++w)
      m = fmaxf(m, xmax[w]);
    float num[4] = {0.f, 0.f, 0.f, 0.f}, den = 0.f;
#pragma unroll
    for (int j = 0; j < kWarpSegs; ++j) {
      if (s0 + j >= segments)
        break;
      float const f = exp2f(st[j].x - m);
      num[0] += o[j].x * f;
      num[1] += o[j].y * f;
      num[2] += o[j].z * f;
      num[3] += o[j].w * f;
      den += st[j].y * f;
    }
    xnum[warp * 32 + lane] = make_float4(num[0], num[1], num[2], num[3]);
    if (lane == 0)
      xden[warp] = den;
    consumer_sync();
    if (warp == 0) {
      float4 total = xnum[lane];
      float dtot = xden[0];
#pragma unroll
      for (int w = 1; w < 8; ++w) {
        float4 const v = xnum[w * 32 + lane];
        total.x += v.x;
        total.y += v.y;
        total.z += v.z;
        total.w += v.w;
        dtot += xden[w];
      }
      float y[4] = {bf16r(total.x / dtot), bf16r(total.y / dtot), bf16r(total.z / dtot),
                    bf16r(total.w / dtot)};
      float amax = fmaxf(fmaxf(fabsf(y[0]), fabsf(y[1])), fmaxf(fabsf(y[2]), fabsf(y[3])));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
      amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
      float inv;
      int const scale = e8m0_from_amax(amax, &inv);
      // head h is page h of the o_proj input: lane l's word l (with its group's scale code)
      uint32_t const atag = act_tag(generation, layer, kO);
      store_ll2_gpu(arena + act_word(kO, h, n, lane),
                    to_e4m3x2(y[0] * inv, y[1] * inv) | (to_e4m3x2(y[2] * inv, y[3] * inv) << 16),
                    act_high(atag, scale));
    }
    // every word read goes back to 0, after the o_proj input left (the stats: every lane of the
    // warp read them before the barriers above)
#pragma unroll
    for (int j = 0; j < kWarpSegs; ++j)
      if (j < live)
        store_sv4(partial + (size_t(s0 + j) * 112 + row) * HD + 4 * lane, make_uint4(0, 0, 0, 0));
    if (lane < live)
      store_sv2(stats + ((s0 + lane) * 112 + row) * 2, make_uint2(0, 0));
  }
  // the exchange's generic shared accesses are ordered before any later async-proxy use of the
  // region
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
}

// ===== o_proj / down epilogue: the split's rows of the tile reduced, rounded to this rank's BF16
// partial and pushed to the four ranks' inboxes (sender = this rank) as LL words tagged with the
// boundary (no fence, no counter: the receivers poll the words) =====
__device__ void push_epilogue(Args const &a, Call const &c, int tid, int layer, int gemm, int u,
                              uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(gemm), split = u % gemm_splits(gemm);
  int first, last;
  split_rows(c, gemm, split, first, last);
  size_t const inbox = gemm == kO ? kInboxO : kInboxDown;
  uint32_t const tag = inbox_tag(generation, layer), ptag = partial_tag(generation, layer, gemm);
  // the thread's items i = tid and (if any) tid + 256: row first + i / 32, column pairs 2 (i % 32)
  // and 64 + 2 (i % 32) (a warp's loads and stores cover contiguous runs); two items are polled
  // together
  static_assert((RCAP + 2) / 3 * 32 <= 2 * kConsumers);
  int const items = (last - first) * 32;
  if (tid >= items)
    return;
  int const n0 = first + tid / 32, j = tid % 32;
  uint8_t const *const words = partial_words(arena, gemm, tile * 3, n0, 2 * j);
  auto push = [&](float4 const &s, int n) {
    uint32_t const lo = pack_bf16(s.x, s.y), hi = pack_bf16(s.z, s.w);
    size_t const offset = inbox + ((size_t(a.rank) * NCAP + n) * H + 128 * tile + 2 * j) * 4;
    // the peers' words first (their NVLink latency is the longer one), this rank's last
#pragma unroll
    for (int k = 1; k <= TP; ++k) {
      uint8_t *const inbox_r = a.arena[(a.rank + k) & (TP - 1)];
      store_ll2(inbox_r + offset, lo, tag);
      store_ll2(inbox_r + offset + 64 * 4, hi, tag);
    }
  };
  // the tile's other splits drain about now: the first poll waits briefly so their partial stores
  // land undisturbed
  __nanosleep(kEpilogueDelay);
  if (tid + kConsumers < items) {
    uint4 w[12];
    poll_ll<12, SplitPairs<3, kConsumers / 32>, 0, true>(w, words, ptag);
    push(sum_splits<3>(w), n0);
    push(sum_splits<3>(w + 6), n0 + kConsumers / 32);
  } else {
    uint4 w[6];
    poll_ll<6, SplitPairs<3>, 0, true>(w, words, ptag);
    push(sum_splits<3>(w), n0);
  }
}

// ===== gate_up epilogue: the split's rows of the block (gate channels 64 t + c, up channels)
// reduced, BF16, SwiGLU-OAI (exact expf / division), BF16, MXFP8 (down input). Warp per row; lane
// l: channels 2 l, 2 l + 1 (a 32-channel scale group is 16 lanes) =====
__device__ void gate_up_epilogue(Args const &a, Call const &c, int tid, int layer, int u,
                                 uint32_t generation) {
  uint8_t *const arena = own_arena(a);
  int const tile = u / gemm_splits(kGateUp), split = u % gemm_splits(kGateUp);
  uint32_t const tag = partial_tag(generation, layer, kGateUp);
  int first, last;
  split_rows(c, kGateUp, split, first, last);
  int const warp = tid >> 5, lane = tid & 31;
  // row n from its three splits' LL vectors gv[2 s] (gate channels 2 lane, 2 lane + 1), gv[2 s + 1]
  // (the matching up channels)
  auto row = [&](uint4 const *gv, int n) {
    float gate[2], up[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      float gs = 0.f, us = 0.f;
#pragma unroll
      for (int s = 0; s < 3; ++s) {
        float const g = __uint_as_float(j ? gv[2 * s].z : gv[2 * s].x);
        float const v = __uint_as_float(j ? gv[2 * s + 1].z : gv[2 * s + 1].x);
        gs = s ? gs + g : g;
        us = s ? us + v : v;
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
    // channels 64 tile + 2 lane, + 1: bytes 2 (lane & 1) of word 16 (tile & 1) + lane / 2 of page
    // tile / 2 (the group of lanes 0-15 or 16-31; its scale code rides in the word's high byte)
    uint32_t const atag = act_tag(generation, layer, kDown);
    uint32_t const codes = to_e4m3x2(y[0] * inv, y[1] * inv);
    uint32_t const odd = __shfl_down_sync(0xffffffffu, codes, 1);
    if ((lane & 1) == 0)
      store_ll2_gpu(arena + act_word(kDown, tile >> 1, n, 16 * (tile & 1) + (lane >> 1)),
                    codes | (odd << 16), act_high(atag, scale));
  };
  // warp w takes rows first + w and (if any) first + w + 8, polled together
  static_assert((RCAP + 2) / 3 <= 16);
  int const n0 = first + warp;
  // the tile's other splits drain about now: the first poll waits briefly so their partial stores
  // land undisturbed
  __nanosleep(kEpilogueDelay);
  if (n0 + 8 < last) {
    uint4 gv[12];
    poll_ll<12, GateUpVectors, 0, true>(gv, partial_words(arena, kGateUp, tile * 3, n0, 2 * lane),
                                        tag);
    row(gv, n0);
    row(gv + 6, n0 + 8);
  } else if (n0 < last) {
    uint4 gv[6];
    poll_ll<6, GateUpVectors, 0, true>(gv, partial_words(arena, kGateUp, tile * 3, n0, 2 * lane),
                                       tag);
    row(gv, n0);
  }
  consumer_sync();
}

} // namespace
} // namespace DRAFT_NS::kernels
