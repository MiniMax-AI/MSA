// Attention output collective (o_proj + layer boundary): reduce-scatter of the BF16-rounded
// local o_proj partials Tb_r to 16 owners, owner-side ascending-rank FP32 sum -> one BF16 = attn_out of its 448
// columns, all-gather of that BF16 slice (kAgRecPerGroup = 6 records per (tok, 32-column group), kAgRecPerTok = 84).
// The owners publish BF16 attn_out records (no MXFP8 attn_payload/attn_scales quantization); the
// `attn_out` parameters below take MegaArgs::attn_out (bf16 [8][7168]) and address it as a u16 bit image.
// The BF16 wire of push_partial_rows is the o_proj floor (Tb_r = B(T_r), one rounding per complete rank partial).
// Shared by the Attention kernel (pusher/owner/gather) and the Indexer kernel (owner of slice 0, gather). The MoE
// kernel of the same layer reads attn_out from the public BF16 tensor, not from these records.
#pragma once
#include "m3_sync.cuh"
#include "m3_quant.cuh"

namespace m3 {
namespace coll {

// ---- reduce-scatter: 11 records x six BF16 values cover 64 rows (two padding values).
// Local GEMM/fold and receiver accumulation remain FP32; the wire boundary rounds once to BF16.
__device__ __forceinline__ void push_partial_rows(uint8_t* const* peers, int owner, int src_rank, int cprime, int tok,
                                                  uint32_t epoch, const float* rows64, int rec) {
  const int r = kAttnRsRecElems * rec;
  float value[kAttnRsRecElems] = {};
#pragma unroll
  for (int j = 0; j < kAttnRsRecElems; ++j) if (r + j < 64) value[j] = rows64[r + j];
  st_rec(peers[owner] + arena::inbox1_off(epoch, src_rank, cprime, tok, rec),
         pack_bf16x2(value[0], value[1]), pack_bf16x2(value[2], value[3]),
         pack_bf16x2(value[4], value[5]), epoch);
}

// ---- all-gather records (BF16 attn_out): each independently publishable 32-column group uses
// kAgRecPerGroup = 6 x 12 B records. Group stream s[0..71] = 32 bf16 (64 B, element order) ++ 8 zero pad bytes;
// record p = s[12p .. 12p+12) (record 5 = 4 payload bytes + 8 pad). Keeping each group self-contained lets one CTA
// own one (token, group) without a grid-wide handoff. The stream is staged as u16 [kAgGroupStreamBytes / 2].
__device__ __forceinline__ void ag_publish_group(uint8_t* const* peers, int rank, uint32_t epoch, int tok, int group,
                                                 const uint16_t* stream, int i /* 0 .. 15*kAgRecPerGroup-1 */) {
  const int remote = i / kAgRecPerGroup, part = i - remote * kAgRecPerGroup;
  const int peer = remote + int(remote >= rank);
  const uint32_t* w = reinterpret_cast<const uint32_t*>(stream) + part * 3;
  st_rec(peers[peer] + arena::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part), w[0], w[1], w[2], epoch);
}

// OWNER fast path: one CTA owns one (token, 32-column group). The 112 CTAs are independent:
// each sums the 32 rows of its group, rounds once to BF16, and publishes its six self-contained records.
constexpr uint32_t kOwnerPrefetchOff = 72u * 1024u;
constexpr int kOwnerPrefetchRecords = 6;
// Source-major 16-byte snapshots coalesce stores and separate reduction banks.
constexpr uint32_t kOwnerStageSourceBytes = kOwnerPrefetchRecords * 16u;
constexpr uint32_t kOwnerStageBytes = (kWorld - 1) * kOwnerStageSourceBytes;
// One 72-byte BF16 group stream staged after the record slab so producer warp 0 can build the
// six inbox2 records without any consumer participation.
constexpr uint32_t kOwnerStreamOff = kOwnerPrefetchOff + kOwnerStageBytes;
static_assert(kOwnerStreamOff + kAgGroupStreamBytes <= kOpScratchBytes,
              "owner record prefetch + producer group stream fit below the page ring");
// Rank-0 producer owners run after their producer-side SCORE work.  SCORE's runtime-aligned
// operand images end far below 86 KiB; this private high-scratch slab ends below the ring.
constexpr uint32_t kIdxOwnerPrefetchOff = 86u * 1024u;
constexpr uint32_t kIdxOwnerStreamOff = kIdxOwnerPrefetchOff + kOwnerStageBytes;
static_assert(kIdxOwnerStreamOff + kAgGroupStreamBytes <= kOpScratchBytes,
              "rank-0 owner record prefetch + stream fit below the page ring");
// Multi-wave SCORE keeps private coarse histograms in the high scratch tail and nothing below
// its control words at kTmemAddrOff (idx_ops.cuh); that disjoint prefix holds the rank-0 owner
// slab instead.
constexpr uint32_t kIdxOwnerMultiPrefetchOff = 0u;
constexpr uint32_t kIdxOwnerMultiStreamOff =
    kIdxOwnerMultiPrefetchOff + kOwnerStageBytes;
static_assert(kIdxOwnerMultiStreamOff + kAgGroupStreamBytes <= 2048,
              "multi-wave rank-0 owner slab (72 B bf16 stream) stays below the indexer's kTmemAddrOff (idx_ops.cuh)");

__device__ __forceinline__ void owner_stage_record(uint32_t stage_s, int rec, int src,
                                                   uint64_t lo, uint64_t hi) {
  const uint32_t off = uint32_t(src) * kOwnerStageSourceBytes + uint32_t(rec) * 16u;
  sts_128(stage_s + off, make_uint4(uint32_t(lo), uint32_t(lo >> 32), uint32_t(hi), uint32_t(hi >> 32)));
}

// Producer-warp prologue for one owner group.  No reduce-scatter record can exist before OReady,
// so lane 0 first acquires that dependency and publishes it within the producer group. BF16 wire needs six
// consecutive records per group: each producer warp partitions its first 24 lanes into four six-lane source
// groups, covering ranks 1..15 in one load round. Current records are staged immediately, while only stale
// epochs are retried with a longer backoff to avoid contending with the OPROJ stores producing them.
__device__ __forceinline__ void owner_group_prefetch(uint8_t* arena, uint32_t epoch, int tok, int group,
                                                     int H, uint8_t* scratch, int ptid) {
  if (ptid == 0) Counter::at(arena, kCntOReady).spin(uint32_t(8 * H) * epoch);
  producer_sync();
  const int cprime = group >> 1;
  const int row0 = (group & 1) * 32;
  const int first_rec = row0 / kAttnRsRecElems;
  constexpr int nrec = kOwnerPrefetchRecords;
  const int pwarp = ptid >> 5, lane = ptid & 31;
  const uint32_t stage_s = smem_u32(scratch + kOwnerPrefetchOff);
  constexpr int kSourcesPerWarp = 4;
  const int source_in_warp = lane / nrec;
  const int poll_rec = lane - source_in_warp * nrec;
  const int src = 1 + pwarp * kSourcesPerWarp + source_in_warp;
  const bool valid = lane < kSourcesPerWarp * nrec && src < kWorld;
  uint64_t lo = 0, hi = 0;
  bool pending = false;
  if (valid) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    pending = uint32_t(hi >> 32) != epoch;
    if (!pending) owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
  }
  while (pending) {
    __nanosleep(128);
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    if (uint32_t(hi >> 32) == epoch) {
      owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
      pending = false;
    }
  }
}

// Producer-warp owner completion: after the four producer warps have staged all fifteen
// source records under OPROJ (owner_group_prefetch), a second producer barrier publishes the staged
// slab and producer warp 0 performs the rank-ordered 1..15 FP32 __fadd_rn sequence per owned row
// (sum_{r=0..15} FP32(Tb_r) with Tb_0 = 0, any association), one RN-even BF16 rounding = the public
// attn_out element (local store), and stages the 64 B bf16 group image. A final producer rendezvous lets
// threads 0..89 publish the six self-contained inbox2 records per remote peer in one store wave.
// The consumer warps do not participate: the all-gather records can be published while this CTA's
// consumers are still inside OPROJ.
__device__ __forceinline__ void owner_group_producer(uint8_t* const* peers, int rank, uint32_t epoch, int tok, int group,
                                                     int H, __nv_bfloat16* attn_out, uint8_t* scratch, int ptid) {
  owner_group_prefetch(peers[rank], epoch, tok, group, H, scratch, ptid);
  producer_sync();                                    // all four warps' staged records visible to warp 0
  const uint32_t stage_s = smem_u32(scratch + kOwnerPrefetchOff);
  uint16_t* stream = reinterpret_cast<uint16_t*>(scratch + kOwnerStreamOff);   // [32 bf16 + 4 zero pad]
  if (ptid < 32) {                                    // warp 0 performs the owner reduction / BF16 rounding
    const int lane = ptid;
    const int row0 = (group & 1) * 32;
    const int first_rec = row0 / kAttnRsRecElems;
    // Row `lane` of this 32-row group is element row0+lane of the 64-row chunk: staged record
    // (row0+lane)/6 - first_rec, payload element (row0+lane)%6.
    const int elem = row0 + lane;
    const int rec_local = elem / kAttnRsRecElems - first_rec;
    const int j = elem - (elem / kAttnRsRecElems) * kAttnRsRecElems;
    const uint32_t base = stage_s + uint32_t(rec_local * 16 + (j >> 1) * 4);
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld - 1; ++src) {
      const uint32_t w = lds_u32(base + uint32_t(src) * kOwnerStageSourceBytes);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
    }
    const uint16_t b = f32_to_bf16_bits(acc);         // attn_out element = B(sum_{src=1..15} FP32(Tb_src))
    stream[lane] = b;
    if (lane < 4) stream[32 + lane] = 0;              // zero pad words of record 5
    reinterpret_cast<uint16_t*>(attn_out)[size_t(tok) * kH + size_t(rank) * kOwnerRows + group * 32 + lane] = b;
  }
  producer_sync();                                    // publish the 72-byte stream to all producer warps
  if (ptid < (kWorld - 1) * kAgRecPerGroup) ag_publish_group(peers, rank, epoch, tok, group, stream, ptid);
}

// Rank-0 owner on the four producer warps.  The consumers independently finish SCORE
// and publish kCntScoreDone while these warps wait for attention-rank records, so owner flight is
// overlapped without weakening the global SCORE->TOPK edge.  Multi-wave owners use the scratch
// prefix below the SCORE control words; single-wave owners retain the high slab because those
// images compile chist_s out.
template <bool kSingleWave>
__device__ __forceinline__ void owner_group_index_producer(uint8_t* const* peers, int rank, uint32_t epoch,
                                                           int tok, int group, __nv_bfloat16* attn_out,
                                                           uint8_t* scratch, int ptid) {
  producer_sync();   // all producer SCORE/ring work has retired before reusing its selected slab
  uint8_t* arena = peers[rank];
  const int cprime = group >> 1;
  const int row0 = (group & 1) * 32;
  const int first_rec = row0 / kAttnRsRecElems;
  constexpr int nrec = kOwnerPrefetchRecords;
  const int pwarp = ptid >> 5, lane = ptid & 31;
  constexpr uint32_t kStageOff = kSingleWave ? kIdxOwnerPrefetchOff : kIdxOwnerMultiPrefetchOff;
  constexpr uint32_t kStreamOff = kSingleWave ? kIdxOwnerStreamOff : kIdxOwnerMultiStreamOff;
  const uint32_t stage_s = smem_u32(scratch + kStageOff);
  constexpr int kSourcesPerWarp = 4;
  const int source_in_warp = lane / nrec;
  const int poll_rec = lane - source_in_warp * nrec;
  const int src = 1 + pwarp * kSourcesPerWarp + source_in_warp;
  const bool valid = lane < kSourcesPerWarp * nrec && src < kWorld;
  uint64_t lo = 0, hi = 0;
  bool pending = false;
  if (valid) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    pending = uint32_t(hi >> 32) != epoch;
    if (!pending) owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
  }
  while (pending) {
    __nanosleep(128);
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    if (uint32_t(hi >> 32) == epoch) {
      owner_stage_record(stage_s, poll_rec, src - 1, lo, hi);
      pending = false;
    }
  }
  producer_sync();
  uint16_t* stream = reinterpret_cast<uint16_t*>(scratch + kStreamOff);   // [32 bf16 + 4 zero pad]
  if (ptid < 32) {
    const int elem = row0 + lane;
    const int rec = elem / kAttnRsRecElems;
    const int rec_local = rec - first_rec;
    const int j = elem - rec * kAttnRsRecElems;
    const uint32_t base = stage_s + uint32_t(rec_local * 16 + (j >> 1) * 4);
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld - 1; ++src) {
      const uint32_t w = lds_u32(base + uint32_t(src) * kOwnerStageSourceBytes);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w) : bf16_lo(w));
    }
    const uint16_t b = f32_to_bf16_bits(acc);         // attn_out element (rank == 0 owner slice)
    stream[lane] = b;
    if (lane < 4) stream[32 + lane] = 0;
    reinterpret_cast<uint16_t*>(attn_out)[size_t(tok) * kH + group * 32 + lane] = b;
  }
  producer_sync();
  if (ptid < (kWorld - 1) * kAgRecPerGroup) ag_publish_group(peers, rank, epoch, tok, group, stream, ptid);   // peers 1..15
}

// ---- gather role for one token: wait for the 15 remote owners' slices, write the public BF16 attn_out ------
// `skip_owner` is this rank; its public slice was written by the local owner and has no inbox record. Every rank
// thus observes the owner's bytes of each slice: attn_out is bit-identical on all ranks.
template <int kParticipants = kConsumerThreads, int kSplits = 1>
__device__ __forceinline__ void gather_token(const uint8_t* arena, uint32_t epoch, int tok, int skip_owner,
                                             __nv_bfloat16* attn_out, uint8_t* scratch /* unused */, int tid,
                                             int split = 0) {
  constexpr int kRecords = (kWorld - 1) * kAgRecPerTok;                        // 1260
  constexpr int kChunk = (kRecords + kSplits - 1) / kSplits;
  constexpr int kBatch = (kChunk + kParticipants - 1) / kParticipants; // 1 (384 x 4 splits)
  static_assert(kBatch > 0 && kBatch <= 5, "gather polling batch");
  // Batched record polling: issue this thread's record snapshots back-to-back so they overlap in the
  // memory pipeline, then retry only the ones whose epoch word has not arrived. Each self-contained 12 B
  // group part lands directly in its disjoint public byte range (part p = bytes [12p, 12p+12) of the 64 B bf16
  // group image; part 5 carries 4 payload bytes + 8 pad), so no scratch staging or second copy pass is needed.
  (void)scratch;
  const int begin = split * kChunk, end = min(kRecords, begin + kChunk);
  if constexpr (kBatch == 1) {
    const int i = begin + tid;
    if (i >= end) return;
    const int remote = i / kAgRecPerTok, rec = i - remote * kAgRecPerTok;
    const int owner = remote + int(remote >= skip_owner);
    const int group = rec / kAgRecPerGroup, part = rec - group * kAgRecPerGroup;
    uint32_t w0, w1, w2;
    wait_rec(arena + arena::inbox2_off(epoch, owner, tok, rec), epoch, w0, w1, w2);
    uint32_t* p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(attn_out) + size_t(tok) * kH +
                                              size_t(owner) * kOwnerRows + group * 32) + part * 3;
    p[0] = w0;
    if (part < kAgRecPerGroup - 1) { p[1] = w1; p[2] = w2; }
    return;
  }
  const uint8_t* addr[kBatch];
  int recs[kBatch], cnt = 0;
  for (int i = begin + tid; i < end; i += kParticipants) {
    const int remote = i / kAgRecPerTok, rec = i - remote * kAgRecPerTok;
    const int owner = remote + int(remote >= skip_owner);
    addr[cnt] = arena + arena::inbox2_off(epoch, owner, tok, rec);
    recs[cnt] = owner * kAgRecPerTok + rec;
    ++cnt;
  }
  uint64_t lo[kBatch], hi[kBatch];
  const auto publish = [&](int j) {
    const int i = recs[j];
    const int owner = i / kAgRecPerTok, rec = i - owner * kAgRecPerTok;
    const int group = rec / kAgRecPerGroup, part = rec - group * kAgRecPerGroup;
    const uint32_t w0 = uint32_t(lo[j]), w1 = uint32_t(lo[j] >> 32), w2 = uint32_t(hi[j]);
    uint32_t* p = reinterpret_cast<uint32_t*>(reinterpret_cast<uint16_t*>(attn_out) + size_t(tok) * kH +
                                              size_t(owner) * kOwnerRows + group * 32) + part * 3;
    p[0] = w0;
    if (part < kAgRecPerGroup - 1) { p[1] = w1; p[2] = w2; }   // record 5: 4 payload bytes, the rest is pad
  };
  uint32_t pending = (1u << cnt) - 1u;
  uint32_t ready = 0u;
#pragma unroll
  for (int j = 0; j < kBatch; ++j)
    if (j < cnt) {
      ld_rec(addr[j], lo[j], hi[j]);
      if (uint32_t(hi[j] >> 32) == epoch) ready |= 1u << j;
    }
#pragma unroll
  for (int j = 0; j < kBatch; ++j) if ((ready >> j) & 1u) publish(j);
  pending &= ~ready;
  while (pending) {
    __nanosleep(32);
    ready = 0u;
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if ((pending >> j) & 1u) {
        ld_rec(addr[j], lo[j], hi[j]);
        if (uint32_t(hi[j] >> 32) == epoch) ready |= 1u << j;
      }
#pragma unroll
    for (int j = 0; j < kBatch; ++j) if ((ready >> j) & 1u) publish(j);
    pending &= ~ready;
  }
}

}  // namespace coll
}  // namespace m3
