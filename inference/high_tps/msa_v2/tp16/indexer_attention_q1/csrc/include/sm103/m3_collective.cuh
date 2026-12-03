// Attention output collective, PUSH-ONCE one-hop exchange (Q=1). The two-hop reduce-scatter ->
// owner -> all-gather (11 kInbox1 records per (src, c') to one owner, owner sum, 84 kInbox2 records
// per owner to every peer, gather) is replaced for the ONE Q=1 row by a single hop of tagged
// records: every source rank packs each 64-column OPROJ chunk c of its BF16-rounded rank partial
// Tb_r into kAttnRsRecPerTok = 11 self-validating 16 B records {6 x BF16 payload, epoch}: records
// 0..7 come from the OPROJ main CTA of chunk c, records 8..10 from its helper / tail CTA. Every
// record has one writer per destination and one (parity, src, chunk, rec) slot in every arena
// (arena::exch_off: main records in a chunk-major plane with one aligned 128 B line per (chunk,
// src), helper records in a source-major tail plane). The pushing thread stores the record to the
// 15 peer arenas with st.relaxed.sys.b128 and then to the source's own arena with
// st.relaxed.gpu.b128 (exch_push_record_tail_scoped); attention CTAs then perform their fused
// receive. Rank 0 receives in indexer_exchange (112 x 192), whose PDL entry wait precedes all
// loads. Attention ranks receive in persistent CTAs 0..111 after a full CTA barrier retires old
// scratch readers; matching GPU-scope self-record and system-scope peer-record polls supply every
// inter-CTA data dependency. On EVERY rank (rank 0 included) CTA c polls the records of chunk c in
// the LOCAL arena (attention ranks: the 14 remote sources' records at system scope and their own 11
// records at GPU scope, exch_recv_stage_scoped_self; rank 0: all 165 records at system scope,
// exch_recv_stage), stages the payload words in shared memory, sums each column in fixed ascending
// source order src = 1..15 with __fadd_rn from +0.0f (sum_{r=0..15} FP32(Tb_r) with Tb_0 = 0
// entering as the zero initial accumulator, exactly the 8-token owner association), rounds once to
// BF16 and writes the public attn_out columns [64c, 64c + 64). Identical instruction sequence on
// identical record bytes on every rank -> attn_out is byte-identical on all 16 ranks by
// construction, including the sign of zeros. The numerics floor is unchanged: the wire is exactly
// one BF16 rounding per complete rank-local o_proj partial (produced by op_oproj on mains, helpers
// and tail CTAs, untouched); the cross-rank sum is FP32 over the BF16 payloads in rank order with
// ONE final BF16 rounding per element. No new rounding point exists. Two-parity slot reuse: records
// of call k live in parity slot k & 1 and overwrite call k-2's records. Between two attention ranks
// the reuse is ordered by the exchange itself (rank r finishes call k-1 only after every source
// pushed call k-1, so a source at call k+1 knows r consumed k-1). Rank 0 pushes nothing (it has no
// attention heads) and on dense rows (C <= 128) publishes no LL ids either, so no natural edge
// tells a source that rank 0 consumed call k-2 from the slot call k reuses. Two mechanisms close
// that edge: (a) Production sparse rows (C > 128 with idx_force_begin + idx_force_end < 128): at
// least one of the 128 selected panels of every ATTN CTA is non-forced and is obtained only by
// polling an LL record whose tag equals the CURRENT epoch, which rank 0 stamps inside its
// persistent kernel of call `epoch` -- a kernel that starts only after rank 0's exchange kernel of
// call epoch-1 (the kernel that consumed every source's records of call epoch-1 and, before it, of
// epoch-2) completed on the same stream. The chain LL record poll -> KV full mbarrier
// release/acquire -> named barrier 13 -> 48 kCntSplit releases -> COMBINE acquire -> kCntOReady
// release -> every OPROJ pusher's kCntOReady acquire carries that fact to every pushing thread
// (mains, helpers and tails) before its first record store. tag == epoch is strictly stronger than
// the receipt condition of (b) (tag >= epoch - 1), so these rows do not poll the receipt
// (attn_ops.cuh op_oproj, `ll_orders_receipt`, where the invariant every change to that chain must
// respect is recorded). (b) Dense rows and all-forced rows (idx_force_begin + idx_force_end >=
// 128): no LL record orders rank 0 there, so the rank-0 ENTRY RECEIPT is polled. Rank 0 publishes
// ONE tagged 16 B RECEIPT record {0,0,0,epoch} to every peer at the ENTRY of its persistent kernel
// on every call (CTA 0's entry-epoch thread, before any indexer work). That kernel follows rank 0's
// exchange kernel of call epoch-1 -- the 112 CTAs that performed every validated record load of
// call epoch-1 -- on the same stream, so receipt tag j certifies that rank 0 CONSUMED call j-1 (and
// everything earlier). Every pushing thread on ranks 1..15 polls its LOCAL receipt copy for tag >=
// epoch - 1 (wrap-safe) before its first record store of the call: tag epoch-1 implies rank 0
// finished call epoch-2, exactly the occupant of the parity slot call epoch reuses. The publisher
// runs a full call EARLIER than an end-of-call ACK would, so the wait is normally satisfied ~one
// call in advance. The wait cannot hang: receipt(epoch-1) needs only rank 0 to ENTER call epoch-1,
// which needs every source's call epoch-2 records -- already pushed, because this source is at call
// epoch > epoch-1 (grounded at epoch 1, which polls the zero-initialized arena tag 0 and has no
// slot predecessor). Rank 0 can run at most ONE call ahead of this source (its call epoch+1 entry
// needs this source's call-epoch records, stored only after this wait), so the tag read here is
// epoch-1 or epoch: >= accepts both, an exact == would hang on epoch.
#pragma once
#include "m3_sync.cuh"
#include "m3_quant.cuh"

namespace m3 {
namespace coll {

// ---- exchange-kernel smem stage (its dynamic shared memory): [15 src][kAttnRsRecPerTok rec][3 payload words] u32 ----
constexpr uint32_t kExchStageWords = uint32_t(kWorld - 1) * kAttnRsRecPerTok * 3;   // 495
constexpr uint32_t kExchStageBytes = kExchStageWords * 4;                            // 1980
constexpr uint32_t kExchStandaloneSmemBytes = (kExchStageBytes + 127u) & ~127u;       // 2048

// ---- source side
// ---------------------------------------------------------------------------------------------
// Two-parity reuse gate against rank 0's ENTRY receipt (header (b): dense / all-forced rows;
// production sparse rows skip it), split so the (normally long-satisfied) relaxed 16 B load is
// ISSUED before the caller's independent FP32 fold work and only CONSUMED after it: the in-order
// warp then overlaps the load's L2 latency with the fold instead of stalling fold -> load -> push.
__device__ __forceinline__ uint32_t exch_receipt_poll(const uint8_t* arena) {
  uint64_t lo, hi;
  ld_rec(arena + arena::kExchReceipt, lo, hi);
  return uint32_t(hi >> 32);
}
__device__ __forceinline__ void exch_receipt_check(const uint8_t* arena, uint32_t epoch, uint32_t tag) {
  while (int32_t(tag - (epoch - 1u)) < 0) {   // wrap-safe >=: rank 0 may already have entered node `epoch`
    __nanosleep(64);
    tag = exch_receipt_poll(arena);
  }
}

// The sole source-level wire pack.
__device__ __forceinline__ void exch_pack_record(const float* vals, uint32_t& w0,
                                                 uint32_t& w1, uint32_t& w2) {
  w0 = pack_bf16x2(vals[0], vals[1]);
  w1 = pack_bf16x2(vals[2], vals[3]);
  w2 = pack_bf16x2(vals[4], vals[5]);
}

// Same-GPU record copy: the source's own arena slot is written here and read by its fused receiver on the
// same GPU, so that one store/load pair keeps the aligned B128 single-copy-atomic record but narrows its scope
// to .gpu; peer destinations use the system-scope helpers in m3_sync.cuh.
__device__ __forceinline__ void st_rec_gpu(void* a, uint32_t w0, uint32_t w1,
                                           uint32_t w2, uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32);
  const uint64_t hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile("{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\t"
               "st.relaxed.gpu.global.b128 [%0], r;\n\t}"
               :: "l"(a), "l"(lo), "l"(hi) : "memory");
}
__device__ __forceinline__ void ld_rec_gpu(const void* a, uint64_t& lo, uint64_t& hi) {
  asm volatile("{\n\t.reg .b128 r;\n\tld.relaxed.gpu.global.b128 r, [%2];\n\t"
               "mov.b128 {%0, %1}, r;\n\t}"
               : "=l"(lo), "=l"(hi) : "l"(a) : "memory");
}
__device__ __forceinline__ void wait_rec_gpu(const void* a, uint32_t epoch,
                                              uint32_t& w0, uint32_t& w1,
                                              uint32_t& w2) {
  uint64_t lo, hi;
  ld_rec_gpu(a, lo, hi);
  while (uint32_t(hi >> 32) != epoch) // tight re-poll: no backoff on the critical path
    ld_rec_gpu(a, lo, hi);
  w0 = uint32_t(lo);
  w1 = uint32_t(lo >> 32);
  w2 = uint32_t(hi);
}

// destination quarter q (dst in [4q, 4q+4)) of one record, pushed by warp q; together the four
// warps store exactly the tail-scoped set (15 peers at system scope, the own arena at GPU scope,
// last).
constexpr int kPushWarps = 4;
__device__ __forceinline__ void exch_push_record_quarter(uint8_t *const *peers, int src_rank,
                                                         int chunk, int tok, int rec,
                                                         uint32_t epoch, const float *vals, int q) {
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

// ---- receive side --------------------------------------------------------------------------------------------
// Poll the 15 sources' records of one chunk at system scope (batched: issue every snapshot, retry only stale
// epochs) and stage the payload words; rank 0's exchange kernel uses it for all 165 records. Each 16 B load is
// single-copy atomic, so payload and epoch are one consistent snapshot.
template <int kThreads, bool kSkipSelf = false>
__device__ __forceinline__ void exch_recv_stage(const uint8_t* arena, uint32_t epoch, int chunk, int tok,
                                                uint32_t stage_s, int tid, int local_rank = 0) {
  constexpr int kRecs = (kWorld - 1) * kAttnRsRecPerTok;              // 165
  constexpr int kBatch = (kRecs + kThreads - 1) / kThreads;
  const uint8_t* addr[kBatch];
  uint32_t soff[kBatch];
  int cnt = 0;
  for (int i = tid; i < kRecs; i += kThreads) {
    const int src = 1 + i / kAttnRsRecPerTok, rec = i - (src - 1) * kAttnRsRecPerTok;
    if constexpr (kSkipSelf)
      if (src == local_rank) continue;
    addr[cnt] = arena + arena::exch_off(epoch, src, chunk, tok, rec);
    soff[cnt] = stage_s + uint32_t(i) * 12u;
    ++cnt;
  }
  uint64_t lo[kBatch], hi[kBatch];
  uint32_t pending = 0;
#pragma unroll
  for (int j = 0; j < kBatch; ++j)
    if (j < cnt) {
      ld_rec(addr[j], lo[j], hi[j]);
      pending |= uint32_t(uint32_t(hi[j] >> 32) != epoch) << j;
    }
  while (pending) {
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if ((pending >> j) & 1u) {
        ld_rec(addr[j], lo[j], hi[j]);
        if (uint32_t(hi[j] >> 32) == epoch) pending &= ~(1u << j);
      }
  }
#pragma unroll
  for (int j = 0; j < kBatch; ++j)
    if (j < cnt) {
      sts_u32(soff[j], uint32_t(lo[j]));
      sts_u32(soff[j] + 4u, uint32_t(lo[j] >> 32));
      sts_u32(soff[j] + 8u, uint32_t(hi[j]));
    }
}

// Fused-receiver staging for an attention rank. Remote records retain system-scope
// loads; all eleven records produced on this GPU use matching GPU-scope loads.
// The compact index only permutes polling ownership: payloads retain their
// source-major shared slots consumed by exch_sum_col.
__device__ __forceinline__ void exch_recv_stage_scoped_self(const uint8_t* arena, uint32_t epoch,
                                                            int chunk, int tok, uint32_t stage_s,
                                                            int j, int local_rank) {
  constexpr int kRemoteRecs = (kWorld - 2) * kAttnRsRecPerTok;
  constexpr int kAllRecs = (kWorld - 1) * kAttnRsRecPerTok;
  if (j >= kAllRecs) return;
  uint32_t w0, w1, w2;
  int src, rec;
  if (j < kRemoteRecs) {
    const int remote_src = j / kAttnRsRecPerTok;
    rec = j - remote_src * kAttnRsRecPerTok;
    src = 1 + remote_src;
    if (src >= local_rank) ++src;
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

// Column col of the chunk lives in record col / 6, payload element col % 6. The FP32 __fadd_rn chain starts from
// +0.0f and visits src = 1..15 in ascending order (the owner association; rank 0's Tb_0 = 0 is the zero start),
// then rounds once: attn_out element = B(sum_{src=1..15} FP32(Tb_src)).
__device__ __forceinline__ void exch_sum_col(uint32_t stage_s, int chunk, int tok,
                                             __nv_bfloat16* attn_out, int col) {
  const int rec = col / kAttnRsRecElems, e = col - rec * kAttnRsRecElems;
  uint32_t a = stage_s + uint32_t(rec) * 12u + uint32_t(e >> 1) * 4u;
  static_assert(kWorld == 16, "TS: the 16-term tree below (Tb_0 = +0.0f and src = 1..15)");
  float v[kWorld];
  v[0] = 0.f; // rank 0's Tb_0 (no attention heads)
#pragma unroll
  for (int s = 0; s < kWorld - 1; ++s) {
    const uint32_t w = lds_u32(a);
    v[s + 1] = (e & 1) ? bf16_hi(w) : bf16_lo(w);
    a += uint32_t(kAttnRsRecPerTok) * 12u;
  }
  // the same FP32 sum of the 16 terms in a fixed depth-4 pairwise association (any
  // association; one BF16 rounding below), identical instruction sequence on every rank, so
  // attn_out stays byte-identical across ranks; replaces the 15-deep dependent __fadd_rn chain.
#pragma unroll
  for (int w = kWorld / 2; w >= 1; w >>= 1) {
#pragma unroll
    for (int i = 0; i < w; ++i)
      v[i] = __fadd_rn(v[2 * i], v[2 * i + 1]);
  }
  const float acc = v[0];
  reinterpret_cast<uint16_t*>(attn_out)[size_t(tok) * kH + size_t(chunk) * 64 + col] = f32_to_bf16_bits(acc);
}

// Receive of one chunk (fused attention tail / indexer_exchange): 165 record owners plus 64
// reducers fit six warps. Threads 165..191 only join the publication barrier; no async proxy owns the slab.
template <bool kHasLocalSource>
__device__ __forceinline__ void exch_recv_chunk_early6(const uint8_t* arena, uint32_t epoch,
                                                       int chunk, int tok,
                                                       __nv_bfloat16* attn_out,
                                                       uint8_t* scratch,
                                                       int local_rank, int tid) {
  if (tid < 6 * 32) {
    const uint32_t stage_s = smem_u32(scratch);
    if constexpr (kHasLocalSource)
      exch_recv_stage_scoped_self(arena, epoch, chunk, tok, stage_s, tid, local_rank);
    else
      exch_recv_stage<6 * 32>(arena, epoch, chunk, tok, stage_s, tid);
    asm volatile("bar.sync 1, %0;" :: "n"(6 * 32) : "memory");
    if (tid < 64) exch_sum_col(stage_s, chunk, tok, attn_out, tid);
  }
}

// Rank-0 per-call ENTRY receipt (header (b)): one tagged record per attention peer, published by CTA 0's
// entry-epoch thread before any indexer work. The completion that precedes it is rank 0's exchange kernel of
// call epoch-1 (the 112 CTAs that performed every validated record load of that call), which this kernel
// follows on the same stream.
__device__ __forceinline__ void exch_receipt_publish(uint8_t* const* peers, uint32_t epoch) {
#pragma unroll
  for (int p = 1; p < kWorld; ++p) st_rec(peers[p] + arena::kExchReceipt, 0u, 0u, 0u, epoch);
}

}  // namespace coll
}  // namespace m3
