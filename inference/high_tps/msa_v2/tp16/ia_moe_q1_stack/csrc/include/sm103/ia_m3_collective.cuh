#pragma once
#include "ia_m3_quant.cuh"
#include "ia_m3_sync.cuh"

namespace m3ia {
namespace coll {

constexpr uint32_t kExchStageWords = uint32_t(kWorld - 1) * kAttnRsRecPerTok * 3;
constexpr uint32_t kExchStageBytes = kExchStageWords * 4;

__device__ __forceinline__ uint32_t exch_receipt_poll(const uint8_t *arena) {
  uint64_t lo, hi;
  ld_rec(arena + arena::kExchReceipt, lo, hi);
  return uint32_t(hi >> 32);
}
__device__ __forceinline__ void exch_receipt_check(const uint8_t *arena, uint32_t epoch, uint32_t tag) {
  while (int32_t(tag - (epoch - 1u)) < 0) {
    __nanosleep(64);
    tag = exch_receipt_poll(arena);
  }
}

__device__ __forceinline__ void exch_pack_record(const float *vals, uint32_t &w0, uint32_t &w1, uint32_t &w2) {
  w0 = pack_bf16x2(vals[0], vals[1]);
  w1 = pack_bf16x2(vals[2], vals[3]);
  w2 = pack_bf16x2(vals[4], vals[5]);
}

__device__ __forceinline__ void st_rec_gpu(void *a, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32);
  const uint64_t hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\t"
               "st.relaxed.gpu.global.b128 [%0], r;\n\t}" ::"l"(a),
               "l"(lo), "l"(hi)
               : "memory");
}
__device__ __forceinline__ void ld_rec_gpu(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\t"
               "mov.b128 {%0, %1}, r;\n\t}"
               : "=l"(lo), "=l"(hi)
               : "l"(a)
               : "memory");
}
__device__ __forceinline__ void wait_rec_gpu(const void *a, uint32_t epoch, uint32_t &w0, uint32_t &w1, uint32_t &w2) {
  uint64_t lo, hi;
  ld_rec_gpu(a, lo, hi);
  while (uint32_t(hi >> 32) != epoch)
    ld_rec_gpu(a, lo, hi);
  w0 = uint32_t(lo);
  w1 = uint32_t(lo >> 32);
  w2 = uint32_t(hi);
}


constexpr int kPushWarps = 4;
__device__ __forceinline__ void exch_push_record_quarter(uint8_t *const *peers, int src_rank, int chunk, int tok,
                                                         int rec, uint32_t epoch, const float *vals, int q) {
  uint32_t w0, w1, w2;
  exch_pack_record(vals, w0, w1, w2);
  const size_t off = arena::exch_off(epoch, src_rank, chunk, tok, rec);
#pragma unroll
  for (int j = 0; j < kWorld / kPushWarps; ++j) {
    const int dst = kPushWarps * q + j;
    if (dst != src_rank)
      st_rec(peers[dst] + off, w0, w1, w2, epoch);
  }
  if (src_rank / kPushWarps == q)
    st_rec_gpu(peers[src_rank] + off, w0, w1, w2, epoch);
}

// Each pass issues every pending record load before any tag check (no load waits on another record's result).
template <int kThreads>
__device__ __forceinline__ void exch_recv_stage(const uint8_t *arena, uint32_t epoch, int chunk, int tok,
                                                uint32_t stage_s, int tid) {
  constexpr int kRecs = (kWorld - 1) * kAttnRsRecPerTok;
  constexpr int kBatch = (kRecs + kThreads - 1) / kThreads;
  const uint8_t *addr[kBatch];
  uint64_t lo[kBatch] = {}, hi[kBatch] = {};
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kBatch; ++j) {
    const int i = tid + j * kThreads, src = 1 + i / kAttnRsRecPerTok;
    addr[j] = arena + arena::exch_off(epoch, src, chunk, tok, i - (src - 1) * kAttnRsRecPerTok);
    pending |= uint32_t(i < kRecs) << j;
  }
  while (pending) {
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if ((pending >> j) & 1u)
        ld_rec(addr[j], lo[j], hi[j]);
    uint32_t still = 0u;
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      still |= uint32_t(((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch) << j;
    pending = still;
  }
#pragma unroll
  for (int j = 0; j < kBatch; ++j) {
    const int i = tid + j * kThreads;
    if (i < kRecs) {
      const uint32_t d = stage_s + uint32_t(i) * 12u;
      sts_u32(d, uint32_t(lo[j]));
      sts_u32(d + 4u, uint32_t(lo[j] >> 32));
      sts_u32(d + 8u, uint32_t(hi[j]));
    }
  }
}

__device__ __forceinline__ void exch_recv_stage_scoped_self(const uint8_t *arena, uint32_t epoch, int chunk, int tok,
                                                            uint32_t stage_s, int j, int local_rank) {
  constexpr int kRemoteRecs = (kWorld - 2) * kAttnRsRecPerTok;
  constexpr int kAllRecs = (kWorld - 1) * kAttnRsRecPerTok;
  if (j >= kAllRecs)
    return;
  uint32_t w0, w1, w2;
  int src, rec;
  if (j < kRemoteRecs) {
    const int remote_src = j / kAttnRsRecPerTok;
    rec = j - remote_src * kAttnRsRecPerTok;
    src = 1 + remote_src;
    if (src >= local_rank)
      ++src;
    wait_rec(arena + arena::exch_off(epoch, src, chunk, tok, rec), epoch, w0, w1, w2);
  } else {
    src = local_rank;
    rec = j - kRemoteRecs;
    wait_rec_gpu(arena + arena::exch_off(epoch, src, chunk, tok, rec), epoch, w0, w1, w2);
  }
  const int i = (src - 1) * kAttnRsRecPerTok + rec;
  const uint32_t dst = stage_s + uint32_t(i) * 12u;
  sts_u32(dst, w0);
  sts_u32(dst + 4u, w1);
  sts_u32(dst + 8u, w2);
}

// out_arena != nullptr: the chunk's 64 sums also leave as kAttnRsRecPerTok epoch-tagged records at arena::kMoeInRec
// (the group's 64 summing threads, named barrier bar64; same BF16 bits as attn_out).
__device__ __forceinline__ void exch_sum_col(uint32_t stage_s, int chunk, int tok, __nv_bfloat16 *attn_out, int col,
                                             uint8_t *out_arena = nullptr, uint32_t epoch = 0u, int bar64 = 0) {
  const int rec = col / kAttnRsRecElems, e = col - rec * kAttnRsRecElems;
  uint32_t a = stage_s + uint32_t(rec) * 12u + uint32_t(e >> 1) * 4u;
  static_assert(kWorld == 16, "TS: the 16-term tree below (Tb_0 = +0.0f and src = 1..15)");
  float v[kWorld];
  v[0] = 0.f;
#pragma unroll
  for (int s = 0; s < kWorld - 1; ++s) {
    const uint32_t w = lds_u32(a);
    v[s + 1] = (e & 1) ? bf16_hi(w) : bf16_lo(w);
    a += uint32_t(kAttnRsRecPerTok) * 12u;
  }

#pragma unroll
  for (int w = kWorld / 2; w >= 1; w >>= 1) {
#pragma unroll
    for (int i = 0; i < w; ++i)
      v[i] = __fadd_rn(v[2 * i], v[2 * i + 1]);
  }
  const float acc = v[0];
  const uint16_t bits = f32_to_bf16_bits(acc);
  reinterpret_cast<uint16_t *>(attn_out)[size_t(tok) * kH + size_t(chunk) * 64 + col] = bits;
  if (out_arena != nullptr) {
    static_assert(kQ == 1 && kAttnRsRecElems == 6 && (kAttnRsRecPerTok - 1) * 6 + 4 == 64 && kExchStageBytes <= 2048u,
                  "ten 6-column records and one 4-column record per chunk; row staging above the source stage");
    const uint32_t row_s = stage_s + 2048u;
    asm volatile("st.shared.u16 [%0], %1;" ::"r"(row_s + uint32_t(col) * 2u), "h"(bits) : "memory");
    asm volatile("bar.sync %0, 64;" ::"r"(bar64) : "memory");
    if (col < kAttnRsRecPerTok) {
      const uint32_t ra = row_s + uint32_t(col) * 12u;
      const uint32_t w0 = lds_u32(ra), w1 = lds_u32(ra + 4u), w2 = col < kAttnRsRecPerTok - 1 ? lds_u32(ra + 8u) : 0u;
      st_rec_gpu(out_arena + arena::kMoeInRec + (size_t(chunk) * kAttnRsRecPerTok + col) * 16u, w0, w1, w2, epoch);
    }
  }
}

// One chunk per 6-warp group; bar_id names the group's barrier (distinct ids let two groups of a CTA receive two
// chunks concurrently).
template <bool kHasLocalSource>
__device__ __forceinline__ void exch_recv_chunk_early6(const uint8_t *arena, uint32_t epoch, int chunk, int tok,
                                                       __nv_bfloat16 *attn_out, uint8_t *scratch, int local_rank,
                                                       int tid, int bar_id = 1, uint8_t *out_arena = nullptr) {
  if (tid < 6 * 32) {
    const uint32_t stage_s = smem_u32(scratch);
    if constexpr (kHasLocalSource)
      exch_recv_stage_scoped_self(arena, epoch, chunk, tok, stage_s, tid, local_rank);
    else
      exch_recv_stage<6 * 32>(arena, epoch, chunk, tok, stage_s, tid);
    asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "n"(6 * 32) : "memory");
    if (tid < 64)
      exch_sum_col(stage_s, chunk, tok, attn_out, tid, out_arena, epoch, bar_id + 2);
  }
}

// Rank 0 (no local source): one chunk per 4-warp group, bar_id the group's barrier.
__device__ __forceinline__ void exch_recv_chunk_w4(uint8_t *arena, uint32_t epoch, int chunk,
                                                   __nv_bfloat16 *attn_out, uint8_t *scratch, int tid, int bar_id) {
  const uint32_t stage_s = smem_u32(scratch);
  exch_recv_stage<4 * 32>(arena, epoch, chunk, 0, stage_s, tid);
  asm volatile("bar.sync %0, %1;" ::"r"(bar_id), "n"(4 * 32) : "memory");
  if (tid < 64)
    exch_sum_col(stage_s, chunk, 0, attn_out, tid, arena, epoch, bar_id + 2);
}

__device__ __forceinline__ void exch_receipt_publish(uint8_t *const *peers, uint32_t epoch) {
#pragma unroll
  for (int p = 1; p < kWorld; ++p)
    st_rec(peers[p] + arena::kExchReceipt, 0u, 0u, 0u, epoch);
}

} // namespace coll
} // namespace m3ia
