// HEAD draft FINISH: the last-arrival warp reads the integer-max rank winner,
// sends it to the other fifteen ranks, and merges all sixteen rank winners in
// the same (value descending, gid ascending) total order on every rank.
#pragma once
#include "head_ops.cuh"

namespace m3 {
namespace head {

// One naturally aligned 64-bit access publishes the entire key and epoch.
// Compact 8-byte slots pack each two-parity inbox bank into 128 bytes.
__device__ __forceinline__ void store_key_record(void* address, unsigned long long word) {
  asm volatile("st.relaxed.sys.global.b64 [%0], %1;" :: "l"(address), "l"(word) : "memory");
}
__device__ __forceinline__ unsigned long long load_key_record(const void* address) {
  unsigned long long word;
  asm volatile("ld.relaxed.sys.global.b64 %0, [%1];" : "=l"(word) : "l"(address) : "memory");
  return word;
}
__device__ __forceinline__ uint32_t wait_key_record(const void* address, uint32_t epoch) {
  unsigned long long word = load_key_record(address);
  while (uint32_t(word >> 32) != epoch) {
    __nanosleep(32);
    word = load_key_record(address);
  }
  return uint32_t(word);
}

__device__ __forceinline__ void finish_cta(const HeadArgs& a, uint8_t* arena, uint32_t epoch, int cta, uint8_t* smem, int tid,
                                           int lane, int warp) {
  static_assert(kFormDraft && kQ == 1, "last-arrival finish has one live row");
  (void)smem;
  (void)warp;
  // Only the last arriving CTA's warp zero enters, following its acquire-release
  // counter operation and warp barrier. No CTA waits for another CTA here.
  constexpr int rc = 0;
  // (1) Every CTA completed its max update before its release arrival.  The
  // last-arrival acquire is handed to this whole warp by the caller's syncwarp,
  // so the uniform-address load gives every lane the completed rank key without
  // a register shuffle.
  const uint32_t winner_key = local_top1_load(arena);
  const unsigned long long record = (static_cast<unsigned long long>(epoch) << 32) | winner_key;
  if (lane < kWorld && lane != a.rank) {
    uint8_t* peer_record = a.peers[lane] + arena::inbox_off(epoch, a.rank, rc);
    store_key_record(peer_record, record);
  }
  // Retire every lane's rank-key read before lane zero reuses that word.
  __syncwarp();
  // Start the remote hop before retiring rank-local state. The reset completes before the kernel exits and
  // therefore before the next call starts: consecutive calls must be fully ordered on their stream (no programmatic
  // dependency across calls), otherwise a CTA of the next call could observe this call's key.
  if (lane == 0) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;"
                 :: "l"(local_top1_key(arena)), "r"(0u) : "memory");
  }
  // (2) receive the 16 rank records (lane src polls source src) and merge in the total order
  uint32_t received_key = 0u;
  if (lane < kWorld) {
    if (lane == a.rank) {
      // This is the same complete record value already published to peers.
      received_key = winner_key;
    } else {
      received_key = wait_key_record(arena + arena::inbox_off(epoch, lane, rc), epoch);
    }
  }
  // Rank-ordered global ids put source rank ahead of local row in ties.
  // Each received key already holds that rank's smaller-row winner. Pack
  // score, inverse source rank, and the preserved zero sign so one REDUX
  // selects the exact global winner. The winning source lane already owns the
  // complete key and writes the two public scalars directly, avoiding a second
  // shuffle.
  const uint32_t score = received_key >> 16;
  const uint32_t cross_key = lane < kWorld && received_key != 0u ?
      (score << 5) | (uint32_t(kWorld - 1 - lane) << 1) | (received_key & 1u) : 0u;
  const uint32_t top_cross = __reduce_max_sync(0xffffffffu, cross_key);
  const uint32_t source = top_cross != 0u ?
      uint32_t(kWorld - 1) - ((top_cross >> 1) & 0xfu) : 0u;
  if (uint32_t(lane) == source) {
    float rv;
    uint32_t rg;
    unpack_top1(received_key, int(source), rv, rg);
    a.predict[rc] = int32_t(rg);                            // the smaller gid among the BF16 maxima
    a.top_logit[rc] = rv;                                   // FP32(B(logit[predict]))
  }
}

}  // namespace head
}  // namespace m3
