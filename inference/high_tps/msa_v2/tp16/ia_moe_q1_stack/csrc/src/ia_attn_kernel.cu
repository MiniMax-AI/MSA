// Sparse-layer stack of the single-token TP16 decode step: design.
//
// One run() of IaMoeStackDecodeQ1Tp16Wrapper computes the sparse target layers first_layer .. first_layer + n - 1 of a
// one-token step and is bit-identical to calling indexer_attention_q1 followed by moe_mxfp8_q1 for every layer. The
// arithmetic of every layer is that of the two per-layer modules; the stack changes only how the layers hand data to
// each other and how the kernels of consecutive layers overlap.
//
// Kernels and launch chain
// - Every layer is two persistent kernels on one CTA per SM: the IA kernel (ia_attn_kernel.cu on the attention ranks
//   1..15, ia_idx_kernel.cu on rank 0, which runs the indexer and the rank's share of the attention rest) and the MoE
//   kernel (moe_kernel.cu). All kernels of a call form one programmatic dependent launch chain: the first kernel
//   follows the stream, every later kernel is the programmatic dependent of its predecessor, and the last MoE releases
//   nothing, so the edges into and out of the call are ordinary stream edges.
// - A kernel releases its dependent (griddepcontrol.launch_dependents) as soon as the dependent has work that needs no
//   further result of this kernel: the attention kernel after PROJ / QKFIN, the MoE OWNER CTAs after their all-gather
//   push, rank 0's MoE after its expert work when the next indexer kernel runs a lookahead index before its wait.
//   launch_dependents orders no memory; every consumer reads through the record and counter protocols below.
//
// Hand-offs between layers
// - x of layer l + 1 comes from the all-gather records that the MoE OWNER CTAs of layer l push to every rank: epoch-
//   tagged, single-copy-atomic records with the payload and the tag in the same access, in two epoch-parity slots. The
//   records of an owner slice are packed so that one poll instruction covers 512 contiguous bytes; each attention CTA
//   starts its poll at an owner slice rotated by its CTA index, so the CTAs released together spread their requests.
//   The MoE TAIL, which writes hidden_states / output, runs only when the next reader cannot take the records itself.
// - Lookahead source ffn, interior layers: the attention exchange receive also writes attn_out as epoch-tagged 16-B
//   records, and the writer of the attention residual X_l arrives once per call on a release counter. The MoE NORM and
//   router CTAs poll those records and acquire X_l through the counter (then a proxy fence and a bulk copy), and execute
//   their griddepcontrol.wait only after their expert work. Before that wait they write only MoE-arena state, peer
//   records and Y_l = ring[l % (D + 1)], which no kernel of layer l reads.
// - Rank 0 with lookahead distance D >= 2 pipelines the indexer: its kernel of layer l also computes the index of the
//   lookahead layer l + 1 before its own wait. TOPK writes the ids locally and the following MoE pushes them to the
//   attention ranks after its wait; the attention kernels of lookahead layers take them early (value-free KV block
//   prefetch, stale-epoch id records skipped). Under the ffn source the pipelined index input Y_(l-1) is written by
//   the predecessor MoE: its NORM CTA stores Y by TMA, waits for the bulk group, issues a proxy fence and releases its
//   NORM stamp; the indexer kernel stages x_idx only after an acquire of that stamp equal to its own epoch + 1.
//
// Inside the attention kernel
// - PROJ CTAs publish their QK partials as coalesced, self-tagged 8-B records ([head][slot][row pair][QKFIN lane]);
//   QKFIN on each head's last-arriving PROJ CTA polls two records per 16-B access and re-reads only the pending ones.
//   The OPROJ O, ATTN Q8 and KV-producer K8 waits likewise re-read only stale records.
// - After the final barrier the 96 CTAs without a receive role warm the next MoE's router image and shared expert's
//   gate/up and down slots into L2 and leave; the exchange-receive CTAs issue none of those bulk prefetches, so the
//   warm never shares an SM with the exchange receive. All warms are value-free.
//
// Synchronisation invariants
// - Every record is epoch-tagged and single-copy atomic (8 B or 16 B with the tag in the same access) and is never
//   reset; the epoch words of the arenas start at zero and advance once per call, and tags are compared exactly. An
//   all-gather record of epoch e (parity slot) is overwritten only at epoch e + 2; the attn_out records of call e only
//   by the receive of call e + 1, after MoE(l) of call e completed.
// - A kernel that runs work before its griddepcontrol.wait reads there only final data: plan constants, per-step
//   inputs, its own caches and arena, x_idx written at least two launches back or acquired through the NORM stamp,
//   and records whose tag is checked in the same access. Publishing NORM, the exchange receive and every trigger come
//   after the wait.
// - Spin waits target co-resident CTAs of the same grid, or records and stamps of earlier or concurrent grids; no
//   kernel waits on a later grid. Prefetches carry no ordering. Generic-proxy writes read by TMA are ordered by
//   fence.proxy.async.global.
// - run() issues the layers without host synchronization or allocation and is CUDA-Graph capturable; kernel arguments
//   are frozen at capture.

#include "ia_attn_ops.cuh"

namespace m3ia {



__shared__ uint32_t g_epoch;
__shared__ uint32_t g_xepoch;
__shared__ __align__(8) uint64_t g_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_xq_bar;
__shared__ __align__(8) uint64_t g_norm_bar[2];
__shared__ int32_t g_ids[8];

__global__ __launch_bounds__(kBlock, 1) void attn_persistent(const __grid_constant__ MegaArgs args) {
  extern __shared__ __align__(128) uint8_t dyn[];
  uint8_t *smem = dyn;
  uint8_t *ring_mem = dyn + kOpScratchBytes;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  const int H = args.heads;
  const bool pdl_wait = (args.launch_flags & kLaunchPdlWait) != 0u;

  if (pdl_wait)
    cudaGridDependencySynchronize();

  const bool is_proj = cta < attn::proj_ctas(H);
  // The full-row publish NORM (attention residual, arena xq image) runs on the last CTA, which has no PROJ role; every
  // PROJ CTA normalizes and quantizes only the K pages it projects.
  const bool is_pub = cta == attn::kPubNormCta;
  const bool is_norm = (is_proj || is_pub);

  // A PROJ CTA's NORM quantizes only the groups of its own K pages: only their gamma vectors are staged.
  int pg0 = 0, npg = kProjPages;
  if (is_proj && !is_pub) {
    const int h = attn::qk_head_of_cta(cta), lc = cta - attn::qk_head_base(h);
    pg0 = attn::qk_pair_begin(h, lc) % kProjPages;
    npg = attn::qk_pair_end(h, lc) - attn::qk_pair_begin(h, lc);
  }
  proj::A0Lsu a0r;
  proj::XRec xr;
  const bool x_rec = args.x_rec != nullptr;
  if (is_norm && tid < kConsumerThreads) {
    if (x_rec)
      proj::x_rec_load(xr, a0r, args.x, args.residual, args.input_gamma, args.x_rec, args.rank, tid, &g_xepoch, cta,
                       pg0, npg);
    else
      proj::norm_lsu_load_full(a0r, args.x, args.residual, args.input_gamma, tid);
  }
  if (tid == 0) {
    {
      g_epoch = 0u;
    }
  }
  ring_init_barriers(g_ring_bars);
  __syncthreads();
  {
    if (cta == kGrid - 1 && tid == 32) {
      prefetch_l2_bulk(arena + arena::kCounters, 32u * uint32_t(arena::kCounterLine));
      prefetch_l2_bulk(arena + attn::kQkPartRecOff, 160u * 3u * 16u * 8u);
      prefetch_l2_bulk(arena + attn::kQ8RecOff, uint32_t(attn::kK8RecOff - attn::kQ8RecOff) + 512u);
      prefetch_l2_bulk(arena + attn::kQ8RecCopyBase, uint32_t(attn::kQ8RecCopies - 1) * uint32_t(attn::kQ8RecCopyBytes));
      prefetch_l2_bulk(arena + attn::kLseRecOff, uint32_t(attn::kSplits) * 16u * 8u);
      prefetch_l2_bulk(arena + attn::kORecOff,
                       uint32_t(attn::kORecCopies - 1) * uint32_t(attn::kORecCopyStride) + 54u * 4u * 16u);
      prefetch_l2_bulk(arena + arena::kExchReceipt, 16u);
    }
  }
  uint32_t epoch = 0u;
  const Ring ring = make_ring(ring_mem, g_ring_bars);
  const bool is_attn = cta < (attn::kAttnProdCtas);
  const bool is_oproj_main = cta < kOprojCtas;

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    // The CTA's epoch word advances on a producer thread after the producers' register release, so no consumer pays
    // the dependent L2 round trip of the advance ahead of x_rec_store / NORM.
    // Every reader takes it through epoch_get, which waits for the publish.
    if (tid == kConsumerThreads + 96) {
      uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
      const uint32_t e = *ctr + 1u;
      *ctr = e;
      epoch_publish(&g_epoch, e);
    }
    Producer prod = make_producer(ring);

    if (is_proj)
      attn::produce_qk_pages(prod, args.qk_pages, cta);
    const attn::KvIds kvi =
        (is_attn) ? attn::kv_ids_issue(args, arena, cta, prod.ptid) : attn::KvIds{0ull, 0ull};
    // After the QK pages are issued (the id-record load would delay the first PROJ page otherwise); only when no
    // start-idle CTA (>= proj_ctas(H)) prefetches the blocks at kernel start, so the split CTAs' KV copies are not
    // delayed by the id-record loads.
    if (attn::proj_ctas(H) >= kGrid && cta < attn::kAttnCtas && (args.ia_flags & kIaIdsEarly))
      attn::kv_prefetch_selected(args, arena, epoch_get(&g_epoch), cta, prod.ptid);
    {

      if (prod.item == 3)
        mbar_wait(prod.ring.empty_s, 0u);
    }
    if (is_attn) {

      attn::produce_oproj_prefix(args, prod, cta);
      epoch = epoch_get(&g_epoch);
      attn::produce_attn(args, prod, arena, epoch, cta, g_ids, kvi);
      {

        if (H == 9 && prod.ptid < 32)
          attn::produce_softmax_head8(args, smem, arena, epoch, cta, g_ids, prod.ptid & 31);
      }

    } else if (cta < (attn::kOprojProdEnd)) {

      attn::produce_oproj_pages(args, prod, cta);
      // CTAs without a PROJ role: after their o_proj page issue, producer warp 0 L2-prefetches the selected KV blocks
      // of the 16 splits (32 per CTA; same block list and record checks as the split CTAs' own prefetch, value-free).
      const int kv_j = (cta - attn::proj_ctas(H)) * 32 + prod.ptid;
      if (!is_proj && prod.ptid < 32 && kv_j < attn::kAttnCtas * attn::kBlocksPerSplit &&
          (args.ia_flags & kIaIdsEarly))
        attn::kv_prefetch_selected(args, arena, epoch_get(&g_epoch), kv_j / attn::kBlocksPerSplit,
                                   kv_j % attn::kBlocksPerSplit);
      // The partial-record / exchange-helper arena warm on the start-idle CTAs 148..150 after their own copies.
      if (cta >= kGrid - 4 && cta < kGrid - 1 && prod.ptid < 2) {
        const int i = 2 * (cta - (kGrid - 4)) + prod.ptid;
        prefetch_l2_bulk(arena + (i < 3 ? attn::kPartRecOff + size_t(i) * 65536u : arena::kExchTail + size_t(i - 3) * 65536u),
                         i == 5 ? 2u * 86016u - 2u * 65536u : 65536u);
      }
    }

  } else {
    setmaxnreg_consumer();
    Consumer cons{ring, 0};

    int64_t qf_pos = 0;
    int qf_past = 0;
    uint32_t arr_pre = 0u;
    {
      static_assert(kQ == 1, "one token position per call");
      if (is_proj) {
        if (tid == 0) {
          prefetch_l2_bulk(attn::qk_head_of_cta(cta) == H ? args.k_gamma : args.q_gamma, kD * 2);
          // Head arrival before the NORM: its round trip hides behind the x staging / NORM / PROJ (election only).
          arr_pre = attn::head_arrive(arena, cta);
        }
        if (warp == 0) {
          qf_pos = args.positions[0];
          qf_past = past_of(args);
        }
      }
    }

    {
      if (is_norm) {
        if (x_rec)
          proj::x_rec_store(xr, a0r, args.x_rec, args.rank, smem, tid, pg0, npg);
        else
          proj::norm_lsu_store_full(a0r, smem, tid);
        consumer_sync();
        if (is_pub) {
          proj::norm_quant_publish_attn_full<true>(kRmsNormEps, 0, arena, args.attn_residual_out, nullptr, nullptr,
                                                   true, smem, 0u, 0u, tid, lane, warp);
          // The attention residual is stored: its kCntMoeIn arrival (the layer's MoE stages it by bulk copy).
          if (is_pub) {
            moe_in_fence();
            consumer_sync();
            if (tid == 0)
              moe_in_arrive(arena);
          }
        } else {
          const int h = attn::qk_head_of_cta(cta), lc = cta - attn::qk_head_base(h);
          const int b = attn::qk_pair_begin(h, lc);
          proj::norm_quant_image_full<true, true>(kRmsNormEps, 0, nullptr, nullptr, smem + proj::kActOff,
                                                  smem + proj::kActScaleOff, smem, 0u, 0u, tid, lane, warp, nullptr,
                                                  nullptr, b % kProjPages, attn::qk_pair_end(h, lc) - b);
        }
      }
      if (is_proj && tid == 0) {
        prefetch_l2_bulk(args.rope + qf_pos * kR, kR * 4);

        const uint32_t hist = uint32_t(qf_past) * uint32_t(kD);
        const uint32_t off = uint32_t(cta) * uint32_t(attn::kKvPrefetchChunk);
        if (qf_past / kBlockTokens + 1 <= kTopK && off < hist)
          prefetch_l2_bulk(args.cache + off, min(uint32_t(attn::kKvPrefetchChunk), hist - off));
      }
    }
    epoch = epoch_get(&g_epoch);
    int qk_head = -1;
    if (is_proj) {

      qk_head = attn::op_proj<true>(args, cons, smem, arena, smem_u32(&g_xq_bar), epoch, cta, tid,
                                    lane, warp, arr_pre);
    }
    // The exchange plane this OPROJ chunk receives into (remote writers land ~an attention phase later): warmed after
    // the CTA's PROJ, outside the IA-start window where the x records and the QK pages share the L2.
    if (cta < kOprojCtas && tid == 32)
      prefetch_l2_bulk(arena + arena::exch_off(epoch, 0, cta, 0, 0), uint32_t(kWorld * kExchMainRecs * 16));
    if (qk_head >= 0) {
      const int h = qk_head;
      attn::op_qkfin(args, smem, arena, epoch, cta, h, tid, lane, warp, qf_pos, qf_past);
    }
    // kLaunchPdlTrigger after PROJ / QKFIN (after the entry wait): the MoE grid's launch overlaps ATTN / COMBINE / OPROJ;
    // its CTAs still land only on SMs this grid frees (every CTA has an OPROJ role, the first 56 also the receive).
    if ((args.launch_flags & kLaunchPdlTrigger) && tid == 0)
      cudaTriggerProgrammaticLaunchCompletion();

    if (is_attn) {
      cons.item += attn::kOprojPrefixItems;
      attn::op_attn(args, cons, smem, arena, epoch, cta, tid, lane, warp, g_ids);
    }

    constexpr int kCombineFactor = 2;
    if (cta < kCombineFactor * kQ * H) {
      attn::op_combine(args, smem, arena, epoch, cta, tid, lane, warp);
    }

    if (cta < (attn::kOprojProdEnd)) {
      attn::op_oproj(args, cons, smem, arena, epoch, cta, tid, lane, warp);
    }
  }

  __syncthreads();
  // The next MoE's L2 warm (value-free, orders nothing) on the 96 CTAs without a receive role, each of which leaves
  // right after its bulk-prefetch requests are issued; the 56 exchange-receive CTAs issue none of them, so the warm's
  // requests never share an SM, and its L2 request path, with the exchange receive.
  constexpr int kRecvCtas = kOprojCtas / 2;
  constexpr int kWarmCtas = kGrid - kRecvCtas; // 96: CTAs 56..151, none with a receive role
  if (args.pf_next != nullptr && cta >= kRecvCtas && tid >= kConsumerThreads && tid < kConsumerThreads + 32) {
    // Producer warp 0 of warm CTA c = cta - kRecvCtas, lane t: 64 KiB chunk g = 96 t + c of the router image (chunk j
    // from part j mod 3072), then the shared expert's gate/up and down slots continue the numbering at
    // g2 = g - ceil(pf_next_bytes / 64 KiB) (at most 3 bulk prefetches per CTA, 2 per thread).
    const int g = (tid - kConsumerThreads) * kWarmCtas + (cta - kRecvCtas);
    const int g2 = g - int((args.pf_next_bytes + 65535u) >> 16);
    prefetch_l2_pages(args.pf_next, args.pf_next_bytes, g, 32 * kWarmCtas);
#pragma unroll
    for (int k = 0; k < 2; ++k)
      if (args.pf_sh[k] != nullptr && g2 >= 0)
        prefetch_l2_pages(args.pf_sh[k], args.pf_sh_bytes[k], g2, 32 * kWarmCtas);
  }
  // pf_vec[0..2] (one bulk prefetch each) from one thread of the first warm CTA.
  if (cta == kRecvCtas && tid == kConsumerThreads) {
#pragma unroll
    for (int k = 0; k < 3; ++k)
      if (args.pf_vec[k] != nullptr)
        prefetch_l2_bulk(args.pf_vec[k], args.pf_vec_bytes[k]);
  }
  // The exchange receive on the first 56 CTAs, two chunks each (warps 0..5: chunk c, warps 6..11: chunk c + 56; same
  // records, same 16-term sums).
  static_assert(2 * kRecvCtas == kOprojCtas && 2 * 6 * 32 == kBlock && 2 * coll::kExchStageBytes <= 4096u,
                "two 6-warp receive groups per CTA cover the 112 chunks");
  if (cta < kRecvCtas) {
    epoch = epoch_get(&g_epoch);
    const int half = tid / (6 * 32);
    // The sums also leave as this call's epoch-tagged attn_out records (arena::kMoeInRec) for the layer's MoE.
    coll::exch_recv_chunk_early6<true>(arena, epoch, cta + half * kRecvCtas, 0, args.attn_out, smem + half * 4096,
                                       args.rank, tid - half * (6 * 32), 3 + half, arena);
  }
}

} // namespace m3ia

extern "C" {

int m3_attn_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  if (cudaFuncSetAttribute(m3ia::attn_persistent, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           m3ia::kDynamicSmemBytes) != cudaSuccess)
    return -2;
  int sms = 0, per_sm = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, m3ia::attn_persistent, m3ia::kBlock,
                                                m3ia::kDynamicSmemBytes);
  if (prev != device)
    cudaSetDevice(prev);
  return (per_sm >= 1 && per_sm * sms >= m3ia::kGrid) ? 0 : -4;
}

int m3_launch_attn(const m3ia::MegaArgs *args, cudaStream_t stream) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(m3ia::kGrid, 1, 1);
  cfg.blockDim = dim3(m3ia::kBlock, 1, 1);
  cfg.dynamicSmemBytes = m3ia::kDynamicSmemBytes;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = (args->launch_flags & m3ia::kLaunchPdlWait) ? 1 : 0;
  return int(cudaLaunchKernelEx(&cfg, m3ia::attn_persistent, *args));
}
size_t m3_attn_qk_pages_bytes(int heads) {
  return size_t((heads + 1) * m3ia::kD / m3ia::kQkRowsPerPage) * m3ia::kProjPages * m3ia::kQkPageBytes;
}
size_t m3_attn_wo_pages_bytes(int heads) {
  return size_t(m3ia::kOprojCtas) * m3ia::kOprojTilesPerCta * m3ia::oproj_page_bytes(heads);
}
}
