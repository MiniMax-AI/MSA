// Dense attention persistent mega-kernel (every rank) and its host entry points.
// Three template images of one static schedule (m3_launch_dense): with the by-value `past` the host
// selects the body from dense_uses_tc_body(past) (ceil((past + 8) / 64) > kSplits * kRingSlots =
// 592 chunks, i.e. past >= 37881, launches kImageTc, else kImageMma); with the device-readable
// `past` it launches kImageDevice, which carries both attention bodies behind a CTA-uniform
// predicate evaluated on the value it reads at entry, so one captured graph keeps the body switch
// at every history length. Schedule: NORM (72..135) -> PROJ (0..147) -> last-arrival QKFIN per
// head-slot -> ATTN (0..147, kSplits whole-chunk key ranges; mma.sync warp-per-token body for short
// histories, tcgen05 128-key body with producer K packers and TMEM accumulators for long ones) ->
// COMBINE (0..63) -> OPROJ (consumers 0..147, producer tails 148..151) -> OWNER (producer warps of
// 0..111) + four GATHER cohorts.
#include "attn_ops.cuh"

namespace m3 {

enum DenseImage : int { kImageMma = 0, kImageTc = 1, kImageDevice = 2 };

__shared__ uint32_t g_epoch;
__shared__ __align__(8) uint64_t g_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_xq_bar;    // one-phase mbarrier for the PROJ xq TMA stage
__shared__ __align__(8) uint64_t g_norm_bar[2]; // NORM input chunks
__shared__ __align__(8) uint64_t g_pv_bar;
__shared__ __align__(8) uint64_t g_qk_bar;
__shared__ __align__(8) uint64_t g_k_ready[attn::kATcKStages];
__shared__ __align__(8) uint64_t g_k_empty[attn::kATcKStages];
__shared__ uint32_t g_pv_tmem;

// The complete step of one CTA. `use_tc_body` is a compile-time constant in the two fixed images and a CTA-uniform
// runtime predicate in the device image: the phases shared by both attention bodies (NORM, PROJ, QKFIN, COMBINE, OPROJ,
// OWNER, GATHER) are compiled once and only the ATTN producer / consumer branch differs. (Inlining two complete bodies
// behind the entry branch instead costs the body placed second ~4 us per call -- instruction placement, not registers --
// and non-inlined bodies turn the __grid_constant__ argument reads into pointer loads; both measured on 16 x GB300.)
__device__ __forceinline__ void dense_attn_body(const DenseArgs& args, const bool use_tc_body) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t* smem = dyn;
  uint8_t* ring_mem = dyn + kOpScratchBytes;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t* arena = args.peers[args.rank];

  const int norm_cta = cta - attn::kNormBase;
  const bool is_norm = norm_cta >= 0 && norm_cta < kQ * proj::kNormSlices;
  const bool is_proj = cta < kProjCtas;
  const bool is_attn = cta < kAttnCtas;
  const bool use_tc_pv = use_tc_body && is_attn;
  const bool is_combine = cta < attn::kCombineCtas;
  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&g_norm_bar[0]), 1);
    mbar_init(smem_u32(&g_norm_bar[1]), 1);
    mbar_fence_init();
    proj::norm_stage_issue(args.x, args.residual, args.input_gamma, norm_cta & (kQ - 1), norm_cta >> 3,
                         smem, smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]));
  }
  if (tid == 0) {
    uint32_t* ctr = reinterpret_cast<uint32_t*>(arena + arena::kEpochAttn) + cta;
    const uint32_t e = *ctr + 1u; *ctr = e;   // natural epochs (>= 1): every counter target below is count * epoch
    g_epoch = e;
    mbar_init(smem_u32(&g_xq_bar), 1);
    if (use_tc_pv) {
      mbar_init(smem_u32(&g_pv_bar), 1);
      mbar_init(smem_u32(&g_qk_bar), 1);
#pragma unroll
      for (int s = 0; s < attn::kATcKStages; ++s) {
        mbar_init(smem_u32(&g_k_ready[s]), 1);
        mbar_init(smem_u32(&g_k_empty[s]), 1);
      }
    }
    mbar_fence_init();
  }
  if (use_tc_pv && warp == 0) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;"
                 :: "r"(smem_u32(&g_pv_tmem)), "r"(256));
  }
  ring_init_barriers(g_ring_bars);
  __syncthreads();
  if (use_tc_pv && warp == 0)
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  const uint32_t epoch = g_epoch;
  const Ring ring = make_ring(ring_mem, g_ring_bars);

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    Producer prod = make_producer(ring);
    if (cta >= kOprojCtas) {
      // Helper / tail producers: warm the Wo pages into L2 (value-free hint), page-round-robin over the 40 non-main
      // CTAs, one page per thread (the ring copies of the OPROJ phase then hit L2).
      const int p = (cta - kOprojCtas) + (kGrid - kOprojCtas) * prod.ptid;
      if (p < kOprojCtas * kOprojTilesPerCta) prefetch_l2_bulk(args.wo_pages + size_t(p) * kOprojPageBytes, kOprojPageBytes);
    }
    if (is_proj) attn::produce_qk_pages(prod, args.qk_pages, cta);
    if (is_attn) {
      if (use_tc_pv)
        attn::produce_attn_native(args, prod, smem, arena, smem_u32(&g_k_ready[0]),
                                  smem_u32(&g_k_empty[0]), epoch, cta);
      else
        attn::produce_attn(args, prod, arena, epoch, cta);
    }
    attn::produce_oproj_pages(args, prod, cta);                      // 3 pages (consumers) or the 1 tail page
    if (cta >= attn::kOprojProdTailBase) attn::produce_oproj_tail4(args, prod, smem, arena, epoch, cta, prod.ptid);
    if (cta < kQ * kOwnerGroups) {
      // Producer warps stage all sixteen source records under OPROJ and complete the whole owner role themselves
      // (rank-ordered FP32 sum, one BF16 rounding = public attn_out slice, inbox2 publication of six bf16 records).
      const int tok = cta / kOwnerGroups, group = cta - tok * kOwnerGroups;
      coll::owner_group_producer(args.peers, args.rank, epoch, tok, group, args.attn_out, smem, prod.ptid);
    }
    const bool gather0 = cta >= attn::kGatherBase && cta < attn::kGatherBase + kQ;
    const bool gather1 = cta >= attn::kGather2Base && cta < attn::kGather2Base + kQ;
    const bool gather2 = cta >= attn::kGather3Base && cta < attn::kGather3Base + kQ;
    const bool gather3 = cta >= attn::kGather4Base && cta < attn::kGather4Base + kQ;
    if (gather0 || gather1 || gather2 || gather3) {
      // Four CTAs partition each token's independent records; the producer threads join the consumer group with
      // participant ids 256..383 so every active thread polls exactly one of the 1260 remote records. Barrier 9
      // starts polling only when the consumer group reaches GATHER.
      asm volatile("barrier.cta.sync 9, %0;" :: "n"(kBlock) : "memory");
      const int tok = gather0 ? cta - attn::kGatherBase :
                      gather1 ? cta - attn::kGather2Base :
                      gather2 ? cta - attn::kGather3Base : cta - attn::kGather4Base;
      const int split = gather0 ? 0 : gather1 ? 1 : gather2 ? 2 : 3;
      coll::gather_token<kBlock, 4>(arena, epoch, tok, args.rank, args.attn_out, smem,
                                   kConsumerThreads + prod.ptid, split);
    }
    return;
  }
  setmaxnreg_consumer();
  Consumer cons{ring, 0};

  // ---- phase 1: NORM (64 sliced CTAs) -> PROJ -> last-arrival QKFIN per head-slot ----
  if (is_norm) {
    const int tok = norm_cta & (kQ - 1), slice = norm_cta >> 3;
    proj::norm_quant_publish_attn_staged(kRmsNormEps, tok, slice, arena, args.residual_out, args.xq_out,
                                       args.xq_scales_out, smem, smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]), tid, lane, warp);
    Counter::at(arena, kCntXqReady).arrive(tid, true);
  }
  int qk_head = -1;
  if (is_proj) {
    Counter::at(arena, kCntXqReady).wait(tid, uint32_t(kQ * proj::kNormSlices) * epoch);
    qk_head = attn::op_proj(args, cons, smem, arena, smem_u32(&g_xq_bar), epoch, cta, tid, lane, warp);
  }
  if (qk_head >= 0) {
    attn::op_qkfin(args, smem, arena, cta, qk_head, tid, lane, warp);
  }
  // ---- phase 2: dense attention over this CTA's key range ----
  if (is_attn) {
    if (use_tc_pv) {
      attn::op_attn(args, cons, smem, arena, g_pv_tmem, smem_u32(&g_pv_bar), smem_u32(&g_qk_bar),
                    smem_u32(&g_k_ready[0]), smem_u32(&g_k_empty[0]), cta, tid, lane, warp);
      if (warp == 0)
        asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;"
                     :: "r"(g_pv_tmem), "r"(256));
    } else {
      attn::op_attn_warp(args, cons, smem, arena, cta, tid, lane, warp);
    }
  }
  // ---- phase 3: combine (tok, head) on CTAs 0..63 ----
  if (is_combine) {
    attn::op_combine(args, smem, arena, epoch, cta, tid, lane, warp);
  }
  // ---- phase 4: output projection + reduce-scatter push ----
  if (cta < attn::kOprojEnd) {
    attn::op_oproj(args, cons, smem, arena, epoch, cta, tid, lane, warp);
  }
  // ---- gather role (consumer side of the four cohorts) ----
  const bool gather0 = cta >= attn::kGatherBase && cta < attn::kGatherBase + kQ;
  const bool gather1 = cta >= attn::kGather2Base && cta < attn::kGather2Base + kQ;
  const bool gather2 = cta >= attn::kGather3Base && cta < attn::kGather3Base + kQ;
  const bool gather3 = cta >= attn::kGather4Base && cta < attn::kGather4Base + kQ;
  if (gather0 || gather1 || gather2 || gather3) {
    const int tok = gather0 ? cta - attn::kGatherBase :
                    gather1 ? cta - attn::kGather2Base :
                    gather2 ? cta - attn::kGather3Base : cta - attn::kGather4Base;
    asm volatile("barrier.cta.arrive 9, %0;" :: "n"(kBlock) : "memory");
    const int split = gather0 ? 0 : gather1 ? 1 : gather2 ? 2 : 3;
    coll::gather_token<kBlock, 4>(arena, epoch, tok, args.rank, args.attn_out, smem, tid, split);
  }
}

template <int Image>
__global__ __launch_bounds__(kBlock, 1) void dense_attn_persistent(const __grid_constant__ DenseArgs args) {
  // Device image: the word is stable for the whole launch (its writer is stream-ordered before it), so the predicate is
  // CTA-uniform; the two fixed images fold it to a constant.
  dense_attn_body(args, Image == kImageTc || (Image == kImageDevice && dense_uses_tc_body(past_of(args))));
}

// Opt-in dynamic shared memory and the one-CTA-per-SM residency check of one image.
template <int Image>
int dense_image_init(int sms) {
  if (cudaFuncSetAttribute(dense_attn_persistent<Image>, cudaFuncAttributeMaxDynamicSharedMemorySize, kDynamicSmemBytes) != cudaSuccess) return -2;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, dense_attn_persistent<Image>) != cudaSuccess) return -3;
  int per_sm = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, dense_attn_persistent<Image>, kBlock, kDynamicSmemBytes);
  return (per_sm >= 1 && per_sm * sms >= kGrid) ? 0 : -4;
}

}  // namespace m3

extern "C" {
int m3_dense_init(int device) {
  int prev = -1; cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess) return -1;
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  int rc = m3::dense_image_init<m3::kImageMma>(sms);
  if (!rc) rc = m3::dense_image_init<m3::kImageTc>(sms);
  if (!rc) rc = m3::dense_image_init<m3::kImageDevice>(sms);
  if (prev != device) cudaSetDevice(prev);
  return rc;
}
int m3_launch_dense(const m3::DenseArgs* args, cudaStream_t stream) {
  if (args->past_dev != nullptr)
    m3::dense_attn_persistent<m3::kImageDevice><<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else if (m3::dense_uses_tc_body(args->past))
    m3::dense_attn_persistent<m3::kImageTc><<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  else
    m3::dense_attn_persistent<m3::kImageMma><<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_dense_qk_pages_bytes() { return size_t(m3::kProjTiles) * m3::kProjPages * m3::kQkPageBytes; }
size_t m3_dense_wo_pages_bytes() { return size_t(m3::kOprojCtas) * m3::kOprojTilesPerCta * m3::kOprojPageBytes; }
}
