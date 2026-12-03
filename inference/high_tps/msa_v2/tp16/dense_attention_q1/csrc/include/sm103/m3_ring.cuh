// Producer/consumer page ring: 4 short or 5 long slots, full[s] (count 4 + tx),
// empty[s] (count 256), one monotonic item counter per role spanning every OP of the CTA.
#pragma once
#include "m3_sync.cuh"

namespace m3 {

struct Ring {
  uint32_t ring_s;  // shared address of slot 0
  uint32_t full_s;  // full[0]  (full[s] = full_s + 8 s)
  uint32_t empty_s; // empty[0]
  bool short_pipeline;
  __device__ __forceinline__ uint32_t depth() const {
    return short_pipeline ? 4u : uint32_t(kRingSlots);
  }
  __device__ __forceinline__ uint32_t slot(uint32_t item) const {
    return short_pipeline ? (item & 3u) : item % kRingSlots;
  }
  __device__ __forceinline__ uint32_t phase(uint32_t item) const {
    return short_pipeline ? ((item >> 2) & 1u) : ((item / kRingSlots) & 1u);
  }
  __device__ __forceinline__ uint32_t slot_addr(uint32_t item) const {
    return ring_s + slot(item) * kRingSlotBytes;
  }
};

// Static-smem barrier storage: uint64_t bars[2*kRingSlots]; initialised by producer warp 1 lanes
// 0..4.
__device__ __forceinline__ void ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), kProducerWarps);
    mbar_init(smem_u32(bars + kRingSlots + lane), kConsumerThreads);
    mbar_fence_init();
  }
}
__device__ __forceinline__ Ring make_ring(uint8_t *ring, uint64_t *bars, bool short_pipeline) {
  return Ring{smem_u32(ring), smem_u32(bars), smem_u32(bars + kRingSlots), short_pipeline};
}

// ---- consumer side
// --------------------------------------------------------------------------------
struct Consumer {
  Ring ring;
  uint32_t item;
  uint32_t cursor_slot = 0;
  uint32_t cursor_phase = 0;
  __device__ __forceinline__ uint32_t acquire() const {
    mbar_wait(ring.full_s + cursor_slot * 8, cursor_phase);
    return ring.ring_s + cursor_slot * kRingSlotBytes;
  }
  __device__ __forceinline__ void advance() {
    ++item;
    if (++cursor_slot == ring.depth()) {
      cursor_slot = 0;
      cursor_phase ^= 1u;
    }
  }
  // Each warp orders its lanes' final LDS, then lane 0 retires all 32 with one counted arrival.
  __device__ __forceinline__ void release(int lane) {
    __syncwarp();
    if (lane == 0)
      mbar_arrive_count(ring.empty_s + cursor_slot * 8, 32);
    advance();
  }
  // Advance without releasing (terminal pages whose slot is never reused before kernel exit).
  __device__ __forceinline__ void skip_release() { advance(); }
};

// ---- producer side
// ------------------------------------------------------------------------------------ All 128
// producer threads call these with warp-uniform arguments. Producer warp 0 lane 0 issues the bulk
// copy after expect_tx; lane 0 of warps 1..3 arrive plainly (4 arrivals complete the phase together
// with the transaction bytes). The item counter must enumerate exactly the consumer's page
// sequence.
struct Producer {
  Ring ring;
  uint32_t item;
  int ptid; // 0..127
  uint64_t policy;
  __device__ __forceinline__ void wait_empty() const {
    const uint32_t slot = ring.slot(item);
    mbar_wait(ring.empty_s + slot * 8, ring.phase(item) ^ 1u); // first round passes
  }
  // One whole page from a contiguous global source.
  __device__ __forceinline__ void page(const void *src, uint32_t bytes) {
    wait_empty();
    const uint32_t slot = ring.slot(item);
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      mbar_arrive_expect_tx(full, bytes);
      bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes, src, bytes, full, policy);
    } else if ((ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++item;
  }
  // One ring item assembled by the single bulk-copy issuer from two contiguous
  // global regions.  Both transactions retire the same full barrier.
  __device__ __forceinline__ void page_pair(const void *src0, uint32_t bytes0, const void *src1,
                                            uint32_t bytes1, uint32_t dst1_off) {
    wait_empty();
    const uint32_t slot = ring.slot(item);
    const uint32_t dst = ring.ring_s + slot * kRingSlotBytes;
    const uint32_t full = ring.full_s + slot * 8;
    if (ptid == 0) {
      mbar_arrive_expect_tx(full, bytes0 + bytes1);
      bulk_g2s_hint(dst, src0, bytes0, full, policy);
      bulk_g2s(dst + dst1_off, src1, bytes1, full);
    } else if ((ptid & 31) == 0) {
      mbar_arrive(full);
    }
    ++item;
  }
  // A page assembled from up to 128 row copies issued by individual producer threads:
  // thread ptid copies `bytes` from src_row to slot + dst_off if `valid`; every warp's lane 0
  // arrives once with expect_tx of the warp's total bytes (summed via ballot/shuffle by the
  // caller).
  __device__ __forceinline__ void gather_begin(uint32_t warp_bytes) const {
    const uint32_t slot = ring.slot(item);
    if ((ptid & 31) == 0) {
      if (warp_bytes)
        mbar_arrive_expect_tx(ring.full_s + slot * 8, warp_bytes);
      else
        mbar_arrive(ring.full_s + slot * 8);
    }
    __syncwarp();
  }
  __device__ __forceinline__ void gather_row(uint32_t dst_off, const void *src,
                                             uint32_t bytes) const {
    const uint32_t slot = ring.slot(item);
    bulk_g2s_hint(ring.ring_s + slot * kRingSlotBytes + dst_off, src, bytes, ring.full_s + slot * 8,
                  policy);
  }
  __device__ __forceinline__ void gather_end() { ++item; }
};

__device__ __forceinline__ Producer make_producer(const Ring &ring) {
  Producer p;
  p.ring = ring;
  p.item = 0;
  p.ptid = int(threadIdx.x) - kConsumerThreads;
  p.policy = l2_evict_first();
  return p;
}

// Register budget split (warpgroup-uniform).
__device__ __forceinline__ void setmaxnreg_consumer() {
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));
}
__device__ __forceinline__ void setmaxnreg_producer() {
  asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
}

} // namespace m3
