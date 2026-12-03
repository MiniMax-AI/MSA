// Attention persistent mega-kernel for ranks 1..15 and its host entry points.
//
// The kernel runs the full static phase schedule in one persistent kGrid (152) CTA launch. CTAs
// 148..151 are producer-only OPROJ tail workers. The layer boundary is the BF16 attn_out: OWNER
// writes attn_out = B(sum_r FP32(Tb_r)) of its 448 columns and publishes 84 bf16 records per token;
// four GATHER CTAs per token write disjoint quarters of the 15 remote slices.
#include "attn_ops.cuh"

namespace m3 {

__shared__ uint32_t g_epoch;
__shared__ __align__(8) uint64_t g_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_xq_bar;      // one-phase mbarrier for the PROJ xq TMA stage
__shared__ __align__(8) uint64_t g_norm_bar[2]; // NORM input chunks
__shared__ int32_t g_ids[8];

__global__ __launch_bounds__(kBlock,
                             1) void attn_persistent(const __grid_constant__ MegaArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  uint8_t *ring_mem = dyn + kOpScratchBytes;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  const int H = args.heads;


  const int norm_cta = cta - attn::resid_base(H);
  const bool is_norm = norm_cta >= 0 && norm_cta < kQ * proj::kNormSlices;
  const bool is_proj = cta < attn::proj_ctas(H);
  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&g_norm_bar[0]), 1);
    mbar_init(smem_u32(&g_norm_bar[1]), 1);
    mbar_fence_init();
    proj::norm_stage_issue(args.x, args.residual, args.input_gamma, norm_cta & (kQ - 1),
                           norm_cta >> 3, smem, smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]));
  }
  if (tid == 0) {
    g_epoch = 0u; // published after the entry barrier (see epoch_publish in m3_sync.cuh)
    mbar_init(smem_u32(&g_xq_bar), 1);
    mbar_fence_init();
  }
  ring_init_barriers(g_ring_bars);
  __syncthreads();
  // The cold epoch-counter RMW completes behind the entry barrier so producer warps issue their
  // first QK/Wo page TMAs and L2 prefetches immediately; every epoch consumer below acquires the
  // value with epoch_get at its first use, all of which sit behind longer real waits (xq/NORM,
  // TopK ids, OReady).
  if (tid == 0) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
    const uint32_t e = *ctr + 1u;
    *ctr = e; // natural epochs only
    epoch_publish(&g_epoch, e);
  }
  uint32_t epoch = 0u;
  const Ring ring = make_ring(ring_mem, g_ring_bars);
  const bool is_attn = cta < attn::kAttnCtas;
  const bool is_oproj_main = cta < kOprojCtas;

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    Producer prod = make_producer(ring);
    if (!is_oproj_main) {
      // Helper producers: warm the Wo pages into L2 (value-free hint), issued first so it overlaps
      // the ATTN produce path in the full kernel. Page-round-robin over the kGrid - kOprojCtas = 40
      // non-main CTAs (36 helpers + 4 idle), one page per thread, instead of issuing all 448 pages
      // from ~3.5 CTAs, a serialized per-SM prefetch walk the ring copies then contend with.
      const uint32_t pb = oproj_page_bytes(H);
      const int p = (cta - kOprojCtas) + (kGrid - kOprojCtas) * prod.ptid;
      if (p < kOprojCtas * kOprojTilesPerCta)
        prefetch_l2_bulk(args.wo_pages + size_t(p) * pb, pb);
    }
    if (is_proj)
      attn::produce_qk_pages(prod, args.qk_pages, cta);
    if (is_attn) {
      // Stream three Wo pages before the LL ids wait. Production has no suffix on ATTN CTAs.
      attn::produce_oproj_prefix(args, prod, cta);
      epoch = epoch_get(&g_epoch); // first producer epoch use: the LL record polls
      attn::produce_attn(args, prod, arena, epoch, cta, g_ids);
      // Balance the ninth real softmax head onto producer warp 0 before the Wo3 suffix.
      if (H == 9)
        producer_sync(); // acquire all producer ID writers before warp 0's softmax reads
      if (H == 9 && prod.ptid < 32)
        attn::produce_softmax_head8(args, smem, arena, cta, g_ids, prod.ptid & 31);
      attn::produce_pv12(args, prod, smem, arena, cta, prod.ptid & 31, prod.ptid >> 5);
    } else if (cta < (attn::kOprojProdEnd)) {
      attn::produce_oproj_pages(args, prod, cta);
      // The in-ATTN warm covers complete prefixes through 32 MiB.  Beyond that derived
      // coverage limit, CTAs 128..151 have finished their QK/Wo page issues while rank 0
      // is still selecting IDs, so their producer lanes stripe the complete cached
      // prefix instead of leaving the oldest rows cold.  The current-call append is not
      // touched here; every hint uses the selected-panel copies' evict-first policy.
      if (cta >= attn::kAttnCtas && attn::kv_l2_warm_uses_helpers(args)) {
        constexpr int kKvWarmCtas = attn::kOprojProdEnd - attn::kAttnCtas;
        constexpr int kKvWarmWorkers = kKvWarmCtas * kProducerThreads;
        const int worker = (cta - attn::kAttnCtas) + kKvWarmCtas * prod.ptid;
        const size_t bytes = size_t(past_of(args)) * kD;
        for (size_t off = size_t(worker) * attn::kKvWarmChunk; off < bytes;
             off += size_t(kKvWarmWorkers) * attn::kKvWarmChunk) {
          const size_t remain = bytes - off;
          const uint32_t take = remain < attn::kKvWarmChunk ? uint32_t(remain) : attn::kKvWarmChunk;
          prefetch_l2_bulk_hint(args.cache + off, take, prod.policy);
        }
      }
      if (cta >= attn::kOprojProdTailBase) {
        epoch = epoch_get(&g_epoch);
        attn::produce_oproj_tail4(args, prod, smem, arena, epoch, cta, prod.ptid);
        // Tail-only projection CTAs signal only after their own terminal
        // page is consumed; their GATHER role still runs to completion.
        if (prod.ptid == 0)
          asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      }
    }
    if (cta < kQ * kOwnerGroups) {
      // Producer warps stage all fifteen source records under OPROJ and then complete the whole
      // owner role themselves (rank-ordered FP32 sum, one BF16 rounding = public attn_out slice,
      // inbox2 publication of the six bf16 records) on warp 0. No consumer handoff barrier
      // remains.
      if (epoch == 0u)
        epoch = epoch_get(&g_epoch);
      const int tok = cta / kOwnerGroups, group = cta - tok * kOwnerGroups;
      named_sync(11, kBlock); // consumers have retired their earlier scratch users
      coll::owner_group_producer(args.peers, args.rank, epoch, tok, group, H, args.attn_out, smem,
                                 prod.ptid);
    }
    const bool gather0 = cta >= attn::kGatherBase && cta < attn::kGatherBase + kQ;
    const bool gather1 = cta >= attn::kGather2Base && cta < attn::kGather2Base + kQ;
    const bool gather2 = cta >= attn::kGather3Base && cta < attn::kGather3Base + kQ;
    const bool gather3 = cta >= attn::kGather4Base && cta < attn::kGather4Base + kQ;
    if (gather0 || gather1 || gather2 || gather3) {
      // Four CTAs partition each token's independent records. Join each consumer group with
      // global participant ids 256..383 so every active thread polls exactly one of the 1260
      // remote records. Barrier 9 starts polling only when the consumer group reaches GATHER,
      // avoiding fabric traffic under this CTA's OPROJ work without delaying the consumers. The
      // phase guard mirrors the consumer-side gate exactly, so both roles reach barrier 9 or
      // neither does.
      if (epoch == 0u)
        epoch = epoch_get(&g_epoch);
      asm volatile("barrier.cta.sync 9, %0;" ::"n"(kBlock) : "memory");
      const int tok = gather0   ? cta - attn::kGatherBase
                      : gather1 ? cta - attn::kGather2Base
                      : gather2 ? cta - attn::kGather3Base
                                : cta - attn::kGather4Base;
      const int split = gather0 ? 0 : gather1 ? 1 : gather2 ? 2 : 3;
      coll::gather_token<kBlock, 4>(arena, epoch, tok, args.rank, args.attn_out, smem,
                                    kConsumerThreads + prod.ptid, split);
    }
    return;
  }
  setmaxnreg_consumer();
  Consumer cons{ring, 0};

  // ---- phase 1: NORM (64 CTAs) -> PROJ -> last-arrival QKFIN per head ----
  // H=8 CTAs 134/135 still own NORM slices even though they have no projection head.
  if (is_norm) {
    const int tok = norm_cta & (kQ - 1), slice = norm_cta >> 3;
    proj::norm_quant_publish_attn_staged(
        kRmsNormEps, tok, slice, arena, args.attn_residual_out, args.xq_out, args.xq_scales_out,
        smem, smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]), tid, lane, warp);
    Counter::at(arena, kCntXqReady).arrive(tid, true);
  }
  // Attention ranks consume no indexer image: their public xq_idx pair is all-zero. The disjoint
  // stores are striped over the otherwise-idle consumer groups of the four producer-tail CTAs, so
  // CTA 0 can enter the projection chain immediately.
  if (args.xq_idx_out != nullptr &&
      (cta >= attn::kOprojProdTailBase && cta < attn::kOprojProdEnd)) {
    constexpr int kPayloadWords = kQ * kH / 16, kScaleWords = kQ * kG / 16;
    static_assert((kQ * kH) % 16 == 0 && (kQ * kG) % 16 == 0, "zero fill in 16-byte words");
    uint4 *payload = reinterpret_cast<uint4 *>(args.xq_idx_out);
    uint4 *scales = reinterpret_cast<uint4 *>(args.xq_idx_scales_out);
    const int worker = (cta - attn::kOprojProdTailBase) * kConsumerThreads + tid;
    const int workers = (attn::kOprojProdEnd - attn::kOprojProdTailBase) * kConsumerThreads;
    for (int i = worker; i < kPayloadWords; i += workers)
      payload[i] = make_uint4(0u, 0u, 0u, 0u);
    for (int i = worker; i < kScaleWords; i += workers)
      scales[i] = make_uint4(0u, 0u, 0u, 0u);
  }
  epoch = epoch_get(&g_epoch); // consumers: first epoch use is the xq-ready wait target
  int qk_head = -1;
  if (is_proj) {
    // xq is produced by the 64 NORM CTAs; producers stream weights into the separate page ring
    // meanwhile.
    Counter::at(arena, kCntXqReady).wait(tid, uint32_t(kQ * proj::kNormSlices) * epoch);
    qk_head =
        attn::op_proj(args, cons, smem, arena, smem_u32(&g_xq_bar), epoch, cta, tid, lane, warp);
  }
  if (qk_head >= 0) {
    const int h = qk_head;
    attn::op_qkfin(args, smem, arena, epoch, cta, h, tid, lane, warp);
  }

  // ---- phase 2: sparse attention split ----
  if (is_attn) {
    cons.item += attn::kOprojPrefixItems; // ring holds [Wo 0..2] before the KV item
    attn::op_attn(args, cons, smem, arena, epoch, cta, tid, lane, warp, g_ids);
  }
  // ---- phase 3: combine (t,h) on CTAs 0..8H-1 ----
  if (cta < 8 * H) {
    attn::op_combine(args, smem, arena, epoch, cta, tid, lane, warp);
  }
  // ---- phase 4: output projection + reduce-scatter push ----
  // CTAs 148..151 have producer-only terminal pages; their consumer warps enumerate no ring items.
  if (cta < attn::kOprojEnd) {
    attn::op_oproj(args, cons, smem, arena, epoch, cta, tid, lane, warp);
  }
  if (cta < kQ * kOwnerGroups)
    named_sync(11, kBlock);
  // Scheduling hint only: producer owners and gather cohorts may still be
  // active.  The MoE waits for the complete IA grid before reading its data.
  if (tid == 0 && (cta < attn::kOprojEnd))
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  // ---- owner / gather roles ----
  // Owner work is completed entirely by this CTA's producer warps (owner_group_producer); the
  // consumer warps carry no post-OPROJ owner tail.
  const bool gather0 = cta >= attn::kGatherBase && cta < attn::kGatherBase + kQ;
  const bool gather1 = cta >= attn::kGather2Base && cta < attn::kGather2Base + kQ;
  const bool gather2 = cta >= attn::kGather3Base && cta < attn::kGather3Base + kQ;
  const bool gather3 = cta >= attn::kGather4Base && cta < attn::kGather4Base + kQ;
  if (gather0 || gather1 || gather2 || gather3) {
    const int tok = gather0   ? cta - attn::kGatherBase
                    : gather1 ? cta - attn::kGather2Base
                    : gather2 ? cta - attn::kGather3Base
                              : cta - attn::kGather4Base;
    asm volatile("barrier.cta.arrive 9, %0;" ::"n"(kBlock) : "memory");
    const int split = gather0 ? 0 : gather1 ? 1 : gather2 ? 2 : 3;
    coll::gather_token<kBlock, 4>(arena, epoch, tok, args.rank, args.attn_out, smem, tid, split);
  }
}

} // namespace m3

extern "C" {
int m3_attn_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3::attn_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  cudaFuncAttributes fa{};
  if (cudaFuncGetAttributes(&fa, m3::attn_persistent) != cudaSuccess)
    return -3;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3::attn_persistent, m3::kBlock,
                                                m3::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3::kGrid) ? 0 : -4;
}
int m3_launch_attn(const m3::MegaArgs *args, cudaStream_t stream) {
  m3::attn_persistent<<<m3::kGrid, m3::kBlock, m3::kDynamicSmemBytes, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_attn_qk_pages_bytes(int heads) {
  return size_t((heads + 1) * m3::kD / m3::kQkRowsPerPage) * m3::kProjPages * m3::kQkPageBytes;
}
size_t m3_attn_wo_pages_bytes(int heads) {
  return size_t(m3::kOprojCtas) * m3::kOprojTilesPerCta * m3::oproj_page_bytes(heads);
}
}
