// Attention ranks run one persistent kernel, including the final exchange receive.
//
// The kernel runs the full static phase schedule. One draft step on an attention rank is
// attn_persistent (kGrid = 152 x 384, kDynamicSmemBytes; full stream dependency at entry); its
// first 112 CTAs receive after their local producer/consumer retirement. CTAs 148..151 stream one
// tile-3 Wo page on their producers and consume it on their (previously idle) consumer warps
// through the standard OPROJ snapshot path. Q=1 PUSH-ONCE exchange (m3_collective.cuh): the layer
// boundary is the
// BF16 attn_out. The 8-token OWNER + GATHER roles are not used: every OPROJ record is
// stored once per destination arena (the 15 peers at system scope, the own arena at GPU scope), and
// persistent CTA c receives the 15 sources' records of its 64 columns from the LOCAL arena after a
// CTA retirement barrier and epoch-tagged polls, sums them in ascending rank order (FP32, one BF16)
// and writes the public attn_out columns [64c, 64c+64). Two-parity slot reuse against rank 0 is
// ordered by the current-epoch LL records on sparse rows and by rank 0's ENTRY receipt on dense /
// all-forced rows (collective header; the elision invariant is recorded at the gate in attn_ops.cuh
// op_oproj). Front composition: every PROJ CTA forms an exact private full-row xq while its Q/K
// pages stream; CTA 0 alone publishes the same register image to the public outputs and arena. ATTN
// uses sibling CTAs 0..47 for three disjoint value thirds of each logical split; OPROJ remains
// 0..151 and COMBINE uses two CTAs per head with three output groups plus one weight warp each.
#include "attn_ops.cuh"

namespace m3 {

// Fork branches touch only immutable current-call inputs. Each one triggers its
// programmatic successor before the cache-hint tail; the successor waits before
// continuing past its independent entry/NORM prologue. Map the Q/K hints to two
// complete paired ring items, and spread the Wo hints across four distant chunks,
// so every hinted line is consumed as a coherent first-stage page rather than
// warming four adjacent raw pages owned by one logical projection/output tile.
__global__ __launch_bounds__(128) void attn_prefetch_qk(const __grid_constant__ MegaArgs args) {
  const int tid = int(threadIdx.x);
  if (tid == 0)
    cudaTriggerProgrammaticLaunchCompletion();
  const uint64_t policy = l2_evict_first();
  if (tid < 4) {
    const int local_cta = tid >> 1;
    const int item = attn::qk_pair_begin(0, local_cta);
    const int pair = item / kProjPages;
    const int ks = item - pair * kProjPages;
    const int tile0 = 2 * pair;
    const int page = tile0 * kProjPages + ks + (tid & 1) * kProjPages;
    prefetch_l2_bulk_hint(args.qk_pages + size_t(page) * kQkPageBytes, kQkPageBytes, policy);
  }
}

__global__ __launch_bounds__(128) void attn_prefetch_body(const __grid_constant__ MegaArgs args) {
  const int tid = int(threadIdx.x);
  if (tid == 0)
    cudaTriggerProgrammaticLaunchCompletion();
  const uint32_t page_bytes = oproj_page_bytes(args.heads);
  const uint64_t policy = l2_evict_first();
  static_assert(kOprojCtas % 4 == 0, "four hints partition the OPROJ chunks");
  if (tid < 4) {
    const int chunk = tid * (kOprojCtas / 4);
    const int page = chunk * kOprojTilesPerCta;
    prefetch_l2_bulk_hint(args.wo_pages + size_t(page) * page_bytes, page_bytes, policy);
  }

  const int C = past_of(args) / kBlockTokens + 1;
  const int nb = min(max(args.idx_force_begin, 0), C);
  const int ne = max(C - max(args.idx_force_end, 0), nb);
  const int forced = nb + (C - ne);
  for (int i = tid; i < forced; i += int(blockDim.x)) {
    const int block = i < nb ? i : ne + (i - nb);
    const int row0 = block * kBlockTokens;
    const int rows =
        min(max(past_of(args) - row0, 0), kBlockTokens); // history only; never current row past
    if (rows > 0)
      prefetch_l2_bulk_hint(args.cache + size_t(row0) * kD, uint32_t(rows * kD), policy);
  }
}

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
  const bool pdl_wait = (args.launch_flags & kLaunchPdlWait) != 0u;

  const bool is_proj = cta < attn::proj_ctas(H);
  const bool is_norm = is_proj;
  // Production: every PROJ CTA's consumer threads load x / residual / gamma with 16-byte LSU loads
  // here, before the entry barrier (the producers' weight-page bulk copies follow it), and stage
  // them after the role split (proj::norm_lsu_*).
  proj::A0Lsu a0r;
  if (is_norm && tid < kConsumerThreads)
    proj::norm_lsu_load_full(a0r, args.x, args.residual, args.input_gamma, tid);
  if (tid == 0) {
    g_epoch = 0u;
  }
  ring_init_barriers(g_ring_bars);
  __syncthreads();
  // Optional input-only roots require this wait. The public host uses
  // launch_flags == 0 and launches this first node with a full stream dependency.
  if (pdl_wait)
    cudaGridDependencySynchronize();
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
  // Cold-arena warm-up: value-free L2 prefetch hints (this call only, default priority) over the
  // lines this call's handoffs first touch with partial-line records or RMWs -- counter lines,
  // PROJ->QKFIN partial records, Q8/K8 records, slice LSE records, COMBINE operand records and
  // rank 0's receipt -- so those first touches hit L2 instead of filling from HBM. No byte, tag,
  // counter, barrier or epoch changes; every record is still validated by its unchanged protocol.
  if (cta == kGrid - 1 && tid == 32) {
    prefetch_l2_bulk(arena + arena::kCounters, 32u * uint32_t(arena::kCounterLine));
    prefetch_l2_bulk(arena + attn::kQkPartRecOff, 160u * 3u * 16u * 8u);
    prefetch_l2_bulk(arena + attn::kQ8RecOff, uint32_t(attn::kK8RecOff - attn::kQ8RecOff) + 512u);
    prefetch_l2_bulk(arena + attn::kLseRecOff, uint32_t(attn::kSplits) * 16u * 8u);
    prefetch_l2_bulk(arena + attn::kORecOff,
                     uint32_t(attn::kORecCopies - 1) * uint32_t(attn::kORecCopyStride) +
                         54u * 4u * 16u);
    prefetch_l2_bulk(arena + arena::kExchReceipt, 16u);
  }
  uint32_t epoch = 0u;
  const Ring ring = make_ring(ring_mem, g_ring_bars);
  const bool is_attn = cta < (attn::kAttnProdCtas);

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    Producer prod = make_producer(ring);
    if (is_proj)
      attn::produce_qk_pages(prod, args.qk_pages, cta);
    // Three-item PROJ CTAs would put their first Wo page (item 3 -> the still-empty slot 3) into
    // the HBM-bound QK page flood at entry: hold it until QK item 0 retires (slot 0's first empty
    // phase). Only a TMA issue is delayed; item numbering, slots and parities are unchanged.
    if (prod.item == 3)
      mbar_wait(prod.ring.empty_s, 0u);
    if (is_attn) {
      // Stream three Wo pages before the LL ids wait. Production has no suffix on ATTN CTAs.
      attn::produce_oproj_prefix(args, prod, cta);
      epoch = epoch_get(&g_epoch); // first producer epoch use: the LL record polls
      attn::produce_attn(args, prod, arena, epoch, cta, g_ids);
      // Balance the ninth real softmax head onto producer warp 0 before the Wo3 suffix.
      if (H == 9 && prod.ptid < 32)
        attn::produce_softmax_head8(args, smem, arena, epoch, cta, g_ids, prod.ptid & 31);
      // Consumer-only PV: H=9's helper retires at barrier 12/288 inside
      // produce_softmax_head8. Other producers have no further readers.
    } else if (cta < (attn::kOprojProdEnd)) {
      // Production tail CTAs 148..151: the producers only stream the single tile-3 page; its
      // consumption moved to the otherwise idle 256-thread consumer group (op_oproj below).
      attn::produce_oproj_pages(args, prod, cta);
    }
    // Producers join the final CTA barrier before scratch becomes the receive slab.
  } else {
    setmaxnreg_consumer();
    Consumer cons{ring, 0};
    // QKFIN operands are immutable call inputs and every production PROJ CTA knows its head at
    // entry (qk_head_of_cta; h == H is the K head). Read the token position now and L2-prefetch the
    // head's gamma row here and the dependent RoPE row right after NORM (positions has long landed
    // by then), so the last-arriving CTA of each head issues its QKFIN operand loads together with
    // its partial loads (op_qkfin) instead of behind a cold positions -> rope global chain.
    int64_t qf_pos = 0;
    int qf_past = 0; // device past word for the K head's cache row P (read before any acquire)
    static_assert(kQ == 1, "one token position per call");
    if (is_proj) {
      if (tid == 0)
        prefetch_l2_bulk(attn::qk_head_of_cta(cta) == H ? args.k_gamma : args.q_gamma, kD * 2);
      qf_pos = args.positions[0];
      qf_past = past_of(args);
    }

    // ---- phase 1: replicated private NORM -> PROJ -> last-arrival QKFIN per head ----
    if (is_norm) {
      proj::norm_lsu_store_full(a0r, smem, tid);
      consumer_sync(); // staged rows visible to every consumer thread (no bulk-copy barrier)
      proj::norm_quant_publish_attn_full<true>(
          kRmsNormEps, 0, arena, args.attn_residual_out, args.xq_out, args.xq_scales_out,
          smem + proj::kActOff, smem + proj::kActScaleOff, cta == 0, smem, 0u, 0u, tid, lane, warp);
    }
    if (is_proj && tid == 0) {
      prefetch_l2_bulk(args.rope + qf_pos * kR, kR * 4);
      // Dense rows (C <= 128): warm the K8 history rows [0, P) in L2 (64 KiB chunk per CTA) so
      // the KV item copies issued at PROJ end hit L2. Rows < P only (row P is this call's QKFIN
      // output); value-free hints, this call only.
      const uint32_t hist = uint32_t(qf_past) * uint32_t(kD);
      const uint32_t off = uint32_t(cta) * uint32_t(attn::kKvPrefetchChunk);
      if (qf_past / kBlockTokens + 1 <= kTopK && off < hist)
        prefetch_l2_bulk(args.cache + off, min(uint32_t(attn::kKvPrefetchChunk), hist - off));
    }
    // Attention ranks consume no indexer image: their public xq_idx / xq_idx_scales are all-zero
    // bytes (written by CTA 0's consumer group alongside the public xq).
    if (cta == 0 && args.xq_idx_out != nullptr) {
      constexpr int kPayloadWords = kQ * kH / 16, kScaleWords = kQ * kG / 16;
      static_assert((kQ * kH) % 16 == 0 && (kQ * kG) % 16 == 0, "zero fill in 16-byte words");
      uint4 *payload = reinterpret_cast<uint4 *>(args.xq_idx_out);
      uint4 *scales = reinterpret_cast<uint4 *>(args.xq_idx_scales_out);
      for (int i = tid; i < kPayloadWords + kScaleWords; i += kConsumerThreads) {
        if (i < kPayloadWords)
          payload[i] = make_uint4(0u, 0u, 0u, 0u);
        else
          scales[i - kPayloadWords] = make_uint4(0u, 0u, 0u, 0u);
      }
    }
    epoch = epoch_get(&g_epoch); // consumers: first epoch use is the head-arrival epoch
    // Cold-arena warm-up, second part (behind the QK page flood): value-free L2 hints over the
    // slice pair records (3 x 64 KiB) and both parities of the exchange helper plane
    // (partial-line 48 B records polled by the fused receive). Hints only, this call only.
    if (cta == 1 && tid < 6) {
      const size_t off = tid < 3 ? attn::kPartRecOff + size_t(tid) * 65536u
                                 : arena::kExchTail + size_t(tid - 3) * 65536u;
      prefetch_l2_bulk(arena + off, tid == 5 ? 2u * 86016u - 2u * 65536u : 65536u);
    }
    // Fused receive: this CTA's chunk of the exchange MAIN plane (current parity, 16 sources x 8
    // records = 2 KiB) is first touched at the very end of the call, when the sources' records
    // are landing; warm it here so those polls hit L2 instead of filling from HBM. Hint only.
    if (cta < kOprojCtas && tid == 32)
      prefetch_l2_bulk(arena + arena::exch_off(epoch, 0, cta, 0, 0),
                       uint32_t(kWorld * kExchMainRecs * 16));
    int qk_head = -1;
    if (is_proj) {
      // Production already owns the complete operand in this CTA's private shared image.
      qk_head = attn::op_proj<true>(args, cons, smem, arena, smem_u32(&g_xq_bar), epoch, cta, tid,
                                    lane, warp);
    }
    if (qk_head >= 0) {
      const int h = qk_head;
      attn::op_qkfin(args, smem, arena, epoch, cta, h, tid, lane, warp, qf_pos, qf_past);
    }

    // ---- phase 2: sparse attention split ----
    if (is_attn) {
      cons.item += attn::kOprojPrefixItems; // ring holds [Wo 0..2] before the KV item
      attn::op_attn(args, cons, smem, arena, epoch, cta, tid, lane, warp, g_ids);
    }
    // ---- phase 3: COMBINE on two disjoint half-head CTAs ----
    constexpr int kCombineFactor = 2;
    if (cta < kCombineFactor * kQ * H) {
      attn::op_combine(args, smem, arena, epoch, cta, tid, lane, warp);
    }
    // ---- phase 4: output projection + one-hop exchange push ----
    // Production CTAs 148..151 consume their single terminal tile-3 page on the consumer warps
    // (snapshot + OReady + fold + records 8..10, the helper shape).
    if (cta < (attn::kOprojProdEnd)) {
      attn::op_oproj(args, cons, smem, arena, epoch, cta, tid, lane, warp);
    }
  } // consumer warps
  // Retire every producer and consumer read before aliasing [0, 2048) as the
  // exchange slab. The epoch-tagged receive polls carry inter-CTA dependencies.
  __syncthreads();
  if (cta < kOprojCtas && tid < 6 * 32) {
    epoch = epoch_get(&g_epoch);
    coll::exch_recv_chunk_early6<true>(arena, epoch, cta, 0, args.attn_out, smem, args.rank, tid);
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
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(m3::kGrid, 1, 1);
  cfg.blockDim = dim3(m3::kBlock, 1, 1);
  cfg.dynamicSmemBytes = m3::kDynamicSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = (args->launch_flags & m3::kLaunchPdlWait) ? 1 : 0;
  cudaError_t err = cudaLaunchKernelEx(&cfg, m3::attn_persistent, *args);
  return int(err);
}
int m3_launch_attn_prefetch_qk(const m3::MegaArgs *args, cudaStream_t stream) {
  m3::attn_prefetch_qk<<<1, 128, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
int m3_launch_attn_prefetch_body(const m3::MegaArgs *args, cudaStream_t stream) {
  m3::attn_prefetch_body<<<1, 128, 0, stream>>>(*args);
  return int(cudaGetLastError());
}
size_t m3_attn_qk_pages_bytes(int heads) {
  return size_t((heads + 1) * m3::kD / m3::kQkRowsPerPage) * m3::kProjPages * m3::kQkPageBytes;
}
size_t m3_attn_wo_pages_bytes(int heads) {
  return size_t(m3::kOprojCtas) * m3::kOprojTilesPerCta * m3::oproj_page_bytes(heads);
}
}
