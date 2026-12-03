// HEAD FINISH role, one CTA per request of the call (rows [8 b, 8 b + 8) of request slot b):
// rank-local merge of the kGrid private CTA keys of each row, one-hop push of compact
// peer-contiguous eight-row key batches to the other kWorld - 1 inboxes (the self winner stays
// live), merge of the kWorld rank records in the SAME total order (value descending, gid ascending)
// on every rank -> target_predict / token and top_logit are bit-identical on all ranks by
// construction; then the greedy verify chain rule of the request, on the device.
#pragma once
#include "head_ops.cuh"

namespace m3 {
namespace head {

// Cross-rank key = [1][order of the BF16 value][kWorld - 1 - rank]: larger value, then smaller rank
// (= smaller gid, the shards being contiguous). The local id and sign bits of the rank key are not
// needed: the winning rank's own key is unpacked afterwards.
__device__ __forceinline__ uint32_t packed_cross_rank_top1(uint32_t local_key, int rank) {
  return (1u << (16 + kRankBits)) | ((local_key >> (kLocalIdBits + 1)) << kRankBits) |
         uint32_t(kWorld - 1 - rank);
}

__device__ __forceinline__ void unpack_local_top1(uint32_t key, int rank, float &v, uint32_t &g) {
  const uint32_t order = key >> (kLocalIdBits + 1);
  uint32_t b = (order & 0x8000u) ? (order ^ 0x8000u) : (~order & 0xffffu);
  if (order == 0x8000u && (key & 1u))
    b = 0x8000u;
  v = bf16_bits_to_f32(b);
  g = uint32_t(rank) * uint32_t(kV16) + (kLocalIdMask - ((key >> 1) & kLocalIdMask));
}

__device__ __forceinline__ void finish_cta(const HeadArgs &a, uint8_t *arena, uint32_t epoch,
                                           uint8_t *smem, int tid, int lane, int warp, int slot,
                                           int rid, const uint32_t *row_keys, uint8_t *send_rec,
                                           const uint8_t *recv_rec, int32_t override_live,
                                           uint32_t replay_draft) {
  uint32_t *s_pred = reinterpret_cast<uint32_t *>(smem + kPredOff);
  uint32_t *rank_top = reinterpret_cast<uint32_t *>(
      smem + kFoldOff);       // the fold range is free in this kernel's own shared memory
  const int row0 = slot * kQ; // the request's first row of the call
  // Called only after cudaGridDependencySynchronize (the completed head_gemm grid) publishes all
  // private keys.
  if (warp < kQ) { // warp rc handles row rc of the request
    const int rc = warp;
    // (1) Every CTA privately publishes one packed winner; the completed-grid PDL acquire covers
    // all kGrid stores. Vectorized row-major reads merge four adjacent CTAs per lane, then the
    // remaining kGrid - 128, without atomics or tags.
    static_assert(128 <= kGrid && kGrid <= 160,
                  "one uint4 per lane plus at most one more key per lane");
    const uint4 p = reinterpret_cast<const uint4 *>(row_keys)[lane];
    uint32_t key = max(max(p.x, p.y), max(p.z, p.w));
    if (lane + 128 < kGrid)
      key = max(key, row_keys[lane + 128]);
    const uint32_t best = __reduce_max_sync(0xffffffffu, key);
    if (lane == 0)
      rank_top[rc] = best;

    // (2) transpose publication by destination: warp p sends all rows to peers p, p + 8, ...
    // (kPeersPerWarp of them). The self record is omitted.
    consumer_sync();
    if (lane < kPeersPerWarp * kQ) {
      const int out_rc = lane % kQ;
      const uint32_t p = rank_top[out_rc];
      if (send_rec != nullptr)
        st_key_rec(send_rec, p, epoch);
    }
    // (3) receive the kWorld rank records of row rc (lane src polls source src) and merge in the
    // total order
    uint32_t rank_key = 0u;
    uint32_t cross_key = 0u;
    if (lane < kWorld) {
      if (lane == a.rank) {
        rank_key = best;
        cross_key = packed_cross_rank_top1(best, a.rank);
      } else {
        rank_key = wait_key_rec(recv_rec, epoch);
        cross_key = packed_cross_rank_top1(rank_key, lane);
      }
    }
    const uint32_t winner = __reduce_max_sync(0xffffffffu, cross_key);
    const int winner_rank = kWorld - 1 - int(winner & (kWorld - 1));
    rank_key = __shfl_sync(0xffffffffu, rank_key, winner_rank);
    if (lane == 0) {
      float rv;
      uint32_t rg;
      unpack_local_top1(rank_key, winner_rank, rv, rg);
      a.predict[row0 + rc] = int32_t(rg); // the smaller gid among the BF16 maxima
      a.top_logit[row0 + rc] = rv;        // FP32(B(logit[row, predict[row]]))
      s_pred[rc] = rg;
    }
  }
  consumer_sync();
  // the greedy verify chain of the request: rows 1..7 of its draft_tokens compared in order against
  // predict[0..6]; accept_len = matches + 1; accept_override > 0 replaces the count (prefill-chunk
  // semantics).
  if (warp == 0) {
    const bool mismatch = lane < kVerifyTokens - 1 && replay_draft != s_pred[lane];
    const uint32_t mismatches = __ballot_sync(0xffffffffu, mismatch);
    if (lane == 0) {
      const int greedy = __ffs(mismatches | (1u << (kVerifyTokens - 1)));
      a.accept_len[rid] = override_live > 0 ? override_live : int32_t(greedy);
    }
  }
}

} // namespace head
} // namespace m3
