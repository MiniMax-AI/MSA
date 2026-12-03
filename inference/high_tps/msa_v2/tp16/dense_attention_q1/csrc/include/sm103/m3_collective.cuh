// Attention output collective (o_proj + layer boundary): reduce-scatter of the BF16-rounded
// local o_proj partials Tb_r to 16 owners, owner-side ascending-rank FP32 sum over ALL 16 sources
// (every rank is an attention rank in the dense layer) -> one BF16 = attn_out of its 448 columns,
// all-gather of that BF16 slice (kAgRecPerGroup = 6 records per (tok, 32-column group),
// kAgRecPerTok = 84). Owner on the producer warps, four-cohort gather; every rank is a source
// (0..15).
#pragma once
#include "m3_quant.cuh"
#include "m3_sync.cuh"

namespace m3 {
namespace coll {

// ---- all-gather records (BF16 attn_out): each independently publishable 32-column
// group uses kAgRecPerGroup = 6 x 12 B records. Group stream s[0..71] = 32 bf16 (64 B, element
// order) ++ 8 zero pad bytes; record p = s[12p .. 12p+12) (record 5 = 4 payload bytes + 8 pad). The
// stream is staged as u16 [kAgStreamU16].
constexpr int kAgStreamU16 =
    kAgGroupStreamBytes / 2; // 36 u16: [0,32) bf16 values, [32,36) zero pad
__device__ __forceinline__ void ag_publish_group(uint8_t *const *peers, int rank, uint32_t epoch,
                                                 int tok, int group, const uint16_t *stream,
                                                 int i /* 0 .. 15*kAgRecPerGroup-1 */) {
  const int remote = i / kAgRecPerGroup, part = i - remote * kAgRecPerGroup;
  const int peer = remote + int(remote >= rank);
  const uint32_t *w = reinterpret_cast<const uint32_t *>(stream) + part * 3;
  st_rec(peers[peer] + arena::inbox2_off(epoch, rank, tok, group * kAgRecPerGroup + part), w[0],
         w[1], w[2], epoch);
}

// Owner (tok, 32-column group) on the four producer warps of CTAs 0..111: stage the 6 records x 16
// sources of the group, rank-ordered FP32 sum, one BF16 rounding = the public attn_out element, six
// all-gather records per remote peer.
constexpr uint32_t kOwnerPrefetchOff = 40u * 1024u;
constexpr int kOwnerPrefetchRecords = 6;
// Source-major word planes let OWNER load four consecutive ranks at once.
// Four padding words preserve 16-byte alignment while rotating bank groups.
constexpr uint32_t kOwnerWordStride = uint32_t(kWorld + 4) * sizeof(uint32_t);
constexpr uint32_t kOwnerRecordStride = 3u * kOwnerWordStride;
constexpr uint32_t kOwnerStreamOff =
    kOwnerPrefetchOff + uint32_t(kOwnerPrefetchRecords) * kOwnerRecordStride;
static_assert(kOwnerStreamOff + kAgGroupStreamBytes <= kOpScratchBytes,
              "owner record prefetch + producer group stream fit below the page ring");

__device__ __forceinline__ void owner_stage_record(uint32_t stage_s, int rec, int src, uint64_t lo,
                                                   uint64_t hi) {
  const uint32_t off = uint32_t(rec) * kOwnerRecordStride + uint32_t(src) * 4u;
  sts_u32(stage_s + off, uint32_t(lo));
  sts_u32(stage_s + off + kOwnerWordStride, uint32_t(lo >> 32));
  sts_u32(stage_s + off + 2u * kOwnerWordStride, uint32_t(hi));
}

// Producer-warp prologue for one owner group. Scratch is disjoint from every active compute region;
// each current-epoch atomic record supplies its own publication dependency. Six records per group:
// each producer warp partitions its first 24 lanes into four six-lane source groups, covering the
// 16 sources in one load round. Current records are staged immediately; only stale epochs are
// retried with a longer backoff.
__device__ __forceinline__ void owner_group_prefetch(uint8_t *arena, uint32_t epoch, int tok,
                                                     int group, uint8_t *scratch, int ptid) {
  producer_sync();
  const int cprime = group >> 1;
  const int row0 = (group & 1) * 32;
  const int first_rec = row0 / kAttnRsRecElems;
  constexpr int nrec = kOwnerPrefetchRecords;
  const int pwarp = ptid >> 5, lane = ptid & 31;
  const uint32_t stage_s = smem_u32(scratch + kOwnerPrefetchOff);
  constexpr int kSourcesPerWarp = kWorld / kProducerWarps; // 4
  const int source_in_warp = lane / nrec;
  const int poll_rec = lane - source_in_warp * nrec;
  const int src =
      pwarp * kSourcesPerWarp + source_in_warp; // 0..15: every rank contributes a partial
  const bool valid = lane < kSourcesPerWarp * nrec;
  uint64_t lo = 0, hi = 0;
  bool pending = false;
  if (valid) {
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    pending = uint32_t(hi >> 32) != epoch;
    if (!pending)
      owner_stage_record(stage_s, poll_rec, src, lo, hi);
  }
  while (pending) {
    __nanosleep(128);
    ld_rec(arena + arena::inbox1_off(epoch, src, cprime, tok, first_rec + poll_rec), lo, hi);
    if (uint32_t(hi >> 32) == epoch) {
      owner_stage_record(stage_s, poll_rec, src, lo, hi);
      pending = false;
    }
  }
}

// Owner completion on the producer warps: a producer barrier publishes the staged slab, producer
// warp 0 performs the rank-ordered 0..15 FP32 __fadd_rn sequence per owned column
// (sum_{r=0..15} FP32(Tb_r), any association), one RN-even BF16 rounding = the public attn_out
// element (local store), and stages the 64 B bf16 group image. A final producer rendezvous lets
// threads 0..89 publish the six self-contained inbox2 records per remote peer in one wave.
__device__ __forceinline__ void owner_group_producer(uint8_t *const *peers, int rank,
                                                     uint32_t epoch, int tok, int group,
                                                     __nv_bfloat16 *attn_out, uint8_t *scratch,
                                                     int ptid) {
  owner_group_prefetch(peers[rank], epoch, tok, group, scratch, ptid);
  producer_sync(); // all four warps' staged records visible to warp 0
  const uint32_t stage_s = smem_u32(scratch + kOwnerPrefetchOff);
  uint16_t *stream =
      reinterpret_cast<uint16_t *>(scratch + kOwnerStreamOff); // [32 bf16 + 4 zero pad]
  if (ptid < 32) { // warp 0 performs the owner reduction / BF16 rounding
    const int lane = ptid;
    const int row0 = (group & 1) * 32;
    const int first_rec = row0 / kAttnRsRecElems;
    // Column `lane` of this 32-column group is element row0+lane of the 64-column chunk: staged
    // record (row0+lane)/6 - first_rec, payload element (row0+lane)%6.
    const int elem = row0 + lane;
    const int rec_local = elem / kAttnRsRecElems - first_rec;
    const int j = elem - (elem / kAttnRsRecElems) * kAttnRsRecElems;
    const uint32_t base =
        stage_s + uint32_t(rec_local) * kOwnerRecordStride + uint32_t(j >> 1) * kOwnerWordStride;
    float acc = 0.f;
#pragma unroll
    for (int src = 0; src < kWorld; src += 4) {
      const uint4 w = lds_128(base + uint32_t(src) * 4u);
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w.x) : bf16_lo(w.x));
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w.y) : bf16_lo(w.y));
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w.z) : bf16_lo(w.z));
      acc = __fadd_rn(acc, (j & 1) ? bf16_hi(w.w) : bf16_lo(w.w));
    }
    const uint16_t b = f32_to_bf16_bits(acc); // attn_out element = B(sum_{src=0..15} FP32(Tb_src))
    stream[lane] = b;
    if (lane < 4)
      stream[32 + lane] = 0; // zero pad words of record 5
    reinterpret_cast<uint16_t *>(
        attn_out)[size_t(tok) * kH + size_t(rank) * kOwnerRows + group * 32 + lane] = b;
  }
  producer_sync(); // publish the 72-byte stream to all producer warps
  if (ptid < (kWorld - 1) * kAgRecPerGroup)
    ag_publish_group(peers, rank, epoch, tok, group, stream, ptid);
}

// ---- gather role for one token: wait for the 15 remote owners' slices, write the public BF16
// attn_out ------ `skip_owner` is this rank; its public slice was written by the local owner and
// has no inbox record. Every rank thus observes the owner's bytes of each slice: attn_out is
// bit-identical on all ranks.
template <int kParticipants = kConsumerThreads, int kSplitsG = 1>
__device__ __forceinline__ void
gather_token(const uint8_t *arena, uint32_t epoch, int tok, int skip_owner, __nv_bfloat16 *attn_out,
             uint8_t *scratch /* unused */, int tid, int split = 0) {
  constexpr int kRecords = (kWorld - 1) * kAgRecPerTok; // 1260
  constexpr int kChunk = (kRecords + kSplitsG - 1) / kSplitsG;
  constexpr int kBatch = (kChunk + kParticipants - 1) / kParticipants; // 1 (384 x 4 production)
  static_assert(kBatch > 0 && kBatch <= 5, "gather polling batch");
  (void)scratch;
  const uint8_t *addr[kBatch];
  int recs[kBatch], cnt = 0;
  const int begin = split * kChunk, end = min(kRecords, begin + kChunk);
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
    uint32_t *p =
        reinterpret_cast<uint32_t *>(reinterpret_cast<uint16_t *>(attn_out) + size_t(tok) * kH +
                                     size_t(owner) * kOwnerRows + group * 32) +
        part * 3;
    p[0] = w0;
    if (part < kAgRecPerGroup - 1) {
      p[1] = w1;
      p[2] = w2;
    } // record 5: 4 payload bytes, the rest is pad
  };
  uint32_t pending = (1u << cnt) - 1u;
  uint32_t ready = 0u;
#pragma unroll
  for (int j = 0; j < kBatch; ++j)
    if (j < cnt) {
      ld_rec(addr[j], lo[j], hi[j]);
      if (uint32_t(hi[j] >> 32) == epoch)
        ready |= 1u << j;
    }
#pragma unroll
  for (int j = 0; j < kBatch; ++j)
    if ((ready >> j) & 1u)
      publish(j);
  pending &= ~ready;
  while (pending) {
    __nanosleep(32);
    ready = 0u;
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if ((pending >> j) & 1u) {
        ld_rec(addr[j], lo[j], hi[j]);
        if (uint32_t(hi[j] >> 32) == epoch)
          ready |= 1u << j;
      }
#pragma unroll
    for (int j = 0; j < kBatch; ++j)
      if ((ready >> j) & 1u)
        publish(j);
    pending &= ~ready;
  }
}

} // namespace coll
} // namespace m3
