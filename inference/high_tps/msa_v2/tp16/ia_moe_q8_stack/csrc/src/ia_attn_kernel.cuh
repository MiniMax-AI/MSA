#include "fused.cuh"
#include "ia_attn_ops.cuh"
#include "moe_m3_abi.h"

namespace m3ia {

namespace idx {
// Acquire the predecessor MoE's NORM stamp of token tok (released after its residual_out row's bulk
// store completed) for this call's epoch, then order the async-proxy (TMA) row read after it.
__device__ __forceinline__ void wait_y_ready(const uint8_t *moe_arena, int tok,
                                             const uint32_t *epoch_w) {
  const uint32_t *w = reinterpret_cast<const uint32_t *>(moe_arena + m3moe::arena::kStamps) +
                      m3moe::norm_token_stamp(tok);
  uint32_t v = ld_relaxed_gpu(w);
  const uint32_t e = epoch_get(epoch_w);
  while (static_cast<int32_t>(v - e) < 0)
    v = ld_relaxed_gpu(w);
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}
} // namespace idx

// The x row of a chained NORM from the predecessor MoE's all-gather packets of all 16 owners: 15
// peers' slots plus this rank's own slot (written by its OWNERs with the same records), so no read
// of hidden_states needs that grid complete.
__device__ __forceinline__ void norm_x_from_ag(const MegaArgs &a, uint32_t epoch, int t,
                                               uint8_t *smem, int tid) {
  namespace mo = m3moe;
  constexpr int kRecPage = mo::kMoeAgRecPerPage;
  constexpr int kPerOwner = mo::kDownPagesPerSlice * kRecPage;
  constexpr int kTotal = kWorld * kPerOwner;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  static_assert(mo::kOwnerRows == kOwnerRows && mo::kH == kH && mo::kWorld == kWorld &&
                    mo::kDownRowsPerPage == 8 * kRecPage &&
                    mo::kMoeAgPacketRecPerPage == kRecPage + 1 && kPer <= 4,
                "MoE all-gather packets: 16 owners x 7 pages x (8 rows-of-8 + header)");
  static_assert(kPerOwner % 8 == 0 && kRecPage == 8 && kTotal % 8 == 0 && kConsumerThreads % 8 == 0,
                "page record groups are aligned 8-lane groups");
  const bool leader = (tid & 7) == 0;
  uint8_t *xs = smem + proj::kNormXOff;
  const uint32_t gen = ((epoch + 1u) >> 1) & 1u;
  const uint8_t *src[kPer];
  uint32_t soff[kPer], sh[kPer];
  uint64_t lo[kPer], hi[kPer], hlo[kPer], hhi[kPer];
  uint32_t pending = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads < kTotal ? tid + j * kConsumerThreads : 0;
    const int owner = i / kPerOwner, w = i - owner * kPerOwner, part = w / kRecPage,
              rl = w - part * kRecPage;
    src[j] = a.moe_ag + mo::arena::moe_inbox2_off(epoch, owner, t, part * (kRecPage + 1) + rl);
    soff[j] = uint32_t(owner * kOwnerRows + part * mo::kDownRowsPerPage + 8 * rl) * 2u;
    sh[j] = uint32_t(rl);
    hlo[j] = 0u;
    hhi[j] = 0u;
    if (tid + j * kConsumerThreads < kTotal) {
      pending |= 1u << j;
      ld_rec(src[j], lo[j], hi[j]);
      if (leader)
        ld_rec(src[j] + kRecPage * mo::kRecBytes, hlo[j], hhi[j]);
    }
  }
  uint32_t valid = pending;
  while (__any_sync(0xffffffffu, pending != 0u)) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      const uint64_t gh = __shfl_sync(0xffffffffu, hhi[j], (tid & 31) & ~7);
      if ((pending >> j) & 1u) {
        const bool d = uint32_t(hi[j] >> 63) == gen, h = uint32_t(gh >> 32) == epoch;
        if (d && h)
          pending &= ~(1u << j);
        else {
          if (!d)
            ld_rec(src[j], lo[j], hi[j]);
          if (!h && leader)
            ld_rec(src[j] + kRecPage * mo::kRecBytes, hlo[j], hhi[j]);
        }
      }
    }
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const uint64_t ghl = __shfl_sync(0xffffffffu, hlo[j], (tid & 31) & ~7);
    if ((valid >> j) & 1u) {
      const uint32_t last =
          (uint32_t(hi[j] >> 32) & 0x7fffffffu) | (((uint32_t(ghl) >> sh[j]) & 1u) << 31);
      *reinterpret_cast<uint4 *>(xs + soff[j]) =
          make_uint4(uint32_t(lo[j]), uint32_t(lo[j] >> 32), uint32_t(hi[j]), last);
    }
  }
  fence_proxy_async();
  consumer_sync();
}

template <int kRotation>
__device__ __forceinline__ void attn_phase_warm(const MegaArgs &a, int H, int cta, int tid) {
  namespace mo = m3moe;
  constexpr int kMoeWarmCta0 = attn::kAttnCtas, kMoeWarmCtas = kGrid - kMoeWarmCta0;
  static_assert(kMoeWarmCta0 >= kQ * kOwnerGroups && kMoeWarmCtas > 0,
                "MoE head warm on non-ATTN, non-OWNER CTAs");
  if (a.moe_router_pages != nullptr && cta >= kMoeWarmCta0 && tid < 3) {
    const uint8_t *base = tid == 0   ? a.moe_router_pages
                          : tid == 1 ? a.moe_shared_gu
                                     : a.moe_shared_down;
    const uint32_t bytes = tid == 0   ? uint32_t(mo::kRouterPagesBytes)
                           : tid == 1 ? uint32_t(mo::kGuExpertBytes)
                                      : uint32_t(mo::kDownExpertBytes);
    const uint32_t chunk =
        ((bytes + uint32_t(kMoeWarmCtas) - 1u) / uint32_t(kMoeWarmCtas) + 15u) & ~15u;
    const uint32_t lo = uint32_t(cta - kMoeWarmCta0) * chunk;
    if (lo < bytes)
      prefetch_l2_bulk(base + lo, min(chunk, bytes - lo));
  }
  constexpr int kQkWarmCta0 = kQ * kOwnerGroups, kQkWarmCtas = attn::kOprojEnd - kQkWarmCta0;
  constexpr int kTilesPerHead = kD / kQkRowsPerPage;
  constexpr uint32_t kTileBytes = uint32_t(kProjPages) * kQkPageBytes;
  static_assert(kQkWarmCtas > 0 && attn::kOprojEnd <= kGrid && kTilesPerHead == 16,
                "QK warm CTAs carry no OWNER role");
  if (a.qk_pages_next != nullptr && cta < attn::kOprojEnd) {
    const int ntiles = (H + 1) * kTilesPerHead;
    for (int t = (cta - kQkWarmCta0) + kQkWarmCtas * tid; t < ntiles;
         t += kQkWarmCtas * kConsumerThreads) {
      const int h = t / kTilesPerHead, item0 = ((t % kTilesPerHead) >> 1) * kProjPages;
      int lc0 = 0;
      while (attn::qk_pair_end(h, lc0) <= item0)
        ++lc0;
      int lc1 = lc0;
      while (attn::qk_pair_end(h, lc1) <= item0 + kProjPages - 1)
        ++lc1;
      const int c0 = attn::qk_head_base(h) + lc0, c1 = attn::qk_head_base(h) + lc1;
      const int b0 = (c0 + kGrid - kRotation) % kGrid;
      const int b1 = (c1 + kGrid - kRotation) % kGrid;
      const int n0 = c0 - attn::resid_base(H), n1 = c1 - attn::resid_base(H);
      const bool norm_owner =
          (n0 >= 0 && n0 < kQ * proj::kNormSlices) || (n1 >= 0 && n1 < kQ * proj::kNormSlices);
      if (b0 >= kIaEarlyCtas || b1 >= kIaEarlyCtas || norm_owner)
        prefetch_l2_bulk(a.qk_pages_next + size_t(t) * kTileBytes, kTileBytes);
    }
  }
}

__shared__ uint32_t g_epoch;
__shared__ __align__(8) uint64_t g_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_xq_bar[4];
__shared__ __align__(8) uint64_t g_res_bar;
__shared__ __align__(8) uint64_t g_norm_bar[2];
__shared__ int32_t g_ids[10];
// PROJ packed-xq issue claim: zeroed by tid 0 before the launch's __syncthreads; the one lane-0
// poller whose atomicExch returns 0 issues every page of its CTA, the other pollers return.
__shared__ uint32_t g_xq_issued;

// One instantiation per launch: kHeads = heads_of_rank(rank) (9 on ranks 1..8, 8 on the others);
// kChained = (args.moe_ag != nullptr): the x rows come from the predecessor MoE's all-gather
// packets, its NORM stamps gate the residual rows and the consumers' grid wait sits at the launch
// trigger; kIdsEarly = (args.ids_early != 0): the ATTN producers prefetch the selected KV blocks
// named by the arena's epoch-stamped id records (a record not yet at this epoch is skipped) and
// the helper CTAs run no whole-history L2 warm. Every role boundary and page geometry derived
// from H is a compile-time constant.
template <int kHeads, bool kChained, bool kIdsEarly>
__device__ __forceinline__ void attn_body(const MegaArgs &args, uint8_t *dyn) {
  static_assert(kHeads == 8 || kHeads == 9,
                "attention ranks own eight or nine heads (heads_of_rank)");
  uint8_t *smem = dyn;
  uint8_t *ring_mem = dyn + kOpScratchBytes;

  constexpr int kNormRoleRotation = 72;
  const int cta = (int(blockIdx.x) + kNormRoleRotation) % kGrid, tid = threadIdx.x, lane = tid & 31,
            warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];
  constexpr int H = kHeads;

  const int norm_cta = cta - attn::resid_base(H);
  const bool is_norm = norm_cta >= 0 && norm_cta < kQ * proj::kNormSlices;
  const bool is_proj = cta < attn::proj_ctas(H);
  constexpr int kEpochTid = 64;
  uint32_t epoch_prev = 0u;
  if (tid == kEpochTid)
    epoch_prev =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::kEpochAttn) + cta);

  if (is_norm && tid == 0) {
    mbar_init(smem_u32(&g_norm_bar[0]), 1);
    mbar_init(smem_u32(&g_norm_bar[1]), 1);
    mbar_fence_init();
  }
  if (tid == 0) {
    g_epoch = 0u;
    g_xq_issued = 0u;
    g_ids[8] = 0;
    g_ids[9] = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
      mbar_init(smem_u32(&g_xq_bar[i]), 1);
    mbar_init(smem_u32(&g_res_bar), 1);
    mbar_fence_init();
  }
  ring_init_barriers(g_ring_bars);
  __syncthreads();
  if (tid == kEpochTid) {
    uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochAttn) + cta;
    const uint32_t e = epoch_prev + 1u;
    st_relaxed_gpu(
        ctr,
        e); // GPU-scope relaxed store (pairs with the next call's load)
    epoch_publish(&g_epoch, e);
  }
  uint32_t epoch = 0u;
  const Ring ring = make_ring(ring_mem, g_ring_bars);
  const bool is_attn = cta < attn::kAttnCtas;
  const bool res_first = is_norm && kChained;

  if (warp >= kConsumerWarps) {
    setmaxnreg_producer();
    Producer prod = make_producer(ring);
    if (blockIdx.x < 10 && prod.ptid == 1)
      coll::arena_warm(arena, int(blockIdx.x));
    if (res_first)
      mbar_wait(smem_u32(&g_res_bar), 0);
    if (is_proj)
      attn::produce_qk_pages(prod, args.qk_pages, cta, smem_u32(smem + attn::kQkWscOff));
    if (is_attn) {
      pdl_wait();
      epoch = epoch_get(&g_epoch);
      if constexpr (kIdsEarly)
        attn::kv_prefetch_selected(args, arena, epoch, cta, prod.ptid, prod.policy, g_ids);
      const attn::SplitInfo psi = attn::split_info(args, cta);
      attn::produce_oproj_prefix(args, prod, cta, H);
      attn::produce_attn<kIdsEarly>(args, prod, arena, epoch, cta, g_ids, psi);
      if (H == 9)
        producer_sync();
      if (H == 9 && prod.ptid < 32)
        attn::produce_softmax_head8(args, smem, psi, g_ids, prod.ptid & 31);
      attn::produce_pv12(args, prod, smem, arena, psi, prod.ptid & 31, prod.ptid >> 5, epoch, H);
    } else if (cta < (attn::kOprojProdEnd)) {
      attn::produce_oproj_pages(args, prod, cta, H);
      if (!kIdsEarly && cta >= attn::kAttnCtas && attn::kv_l2_warm_uses_helpers(args)) {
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
    }
    pdl_wait();
    if (cta < kQ * kOwnerGroups) {

      if (epoch == 0u)
        epoch = epoch_get(&g_epoch);
      const int tok = cta / kOwnerGroups, group = cta - tok * kOwnerGroups;
      named_sync(11, kBlock);
      coll::owner_group_producer(args.peers, args.rank, epoch, tok, group, H, args.attn_out, smem,
                                 prod.ptid);
    }
    return;
  }
  setmaxnreg_consumer();

  // Chained layers: no consumer role reads data of the still-running predecessor MoE except through
  // its NORM stamps (residual row) and its all-gather packets (all 16 slots), so the consumers'
  // grid wait moves to the launch trigger.
  constexpr bool late_wait = kChained;
  if (is_norm && tid == 32)
    proj::norm_gamma_issue(args.input_gamma, norm_cta >> 3, smem, smem_u32(&g_norm_bar[1]));
  if constexpr (!late_wait)
    pdl_wait();
  if (is_norm && tid == 32) {
    if constexpr (late_wait)
      idx::wait_y_ready(args.moe_ag, norm_cta & (kQ - 1), &g_epoch);
    proj::norm_rows_issue(args.x, args.residual, norm_cta & (kQ - 1), smem,
                          smem_u32(&g_norm_bar[0]), smem_u32(&g_norm_bar[1]),
                          !kChained); // x rows from args.x only when unchained
  }
  Consumer cons{ring, 0};

  const int qk_fin_h = attn::qkfin_cta_head(cta, H);
  const bool qf_pre = qk_fin_h >= 0;
  int64_t qf_pos = 0;
  if (qf_pre && tid < 128)
    qf_pos = args.positions[tid >> 4];
  // History length for the COMBINE's split-activity test, loaded long before the COMBINE (per-step
  // input, L2-coherent).
  const int past_cmb = cta < 8 * H ? past_of(args) : 0;

  if (is_norm) {
    const int tok = norm_cta & (kQ - 1), slice = norm_cta >> 3;
    if constexpr (kChained)
      norm_x_from_ag(args, epoch_get(&g_epoch), tok, smem, tid);
    if (res_first && tid == 32)
      mbar_arrive(smem_u32(&g_res_bar));
    proj::norm_quant_publish_attn_staged(
        kRmsNormEps, tok, slice, arena, args.attn_residual_out, smem, smem_u32(&g_norm_bar[0]),
        smem_u32(&g_norm_bar[1]), tid, lane, warp);
    rep_arrive(arena, kCntXqReady, tid);
  }

  epoch = epoch_get(&g_epoch);
  if (qf_pre)
    attn::qkfin_operands_issue(args, smem, qk_fin_h, qf_pos, tid, H);
  if (is_proj) {
    // Packed-xq pages of this PROJ CTA (3 or 4 items; page i = packed page (begin + i) mod
    // kProjPages of arena + kXqAttnPk, landing at kActOff + i x kXqPkPage under g_xq_bar[i], count
    // 1, parity 0; op_proj waits them in item order): lane 0 of consumer warps 0..3 each poll one
    // replica ((cta + warp) & 3) of kCntXqReady for target = 64 x epoch, i.e. every NORM CTA of
    // this call arrived, and return as soon as g_xq_issued is set. A poller whose replica is
    // complete acquires (fence.acquire.gpu) and claims the flag with atomicExch; the one claim that
    // returns 0 issues all pages (fence.proxy.async.global, then arrive_expect_tx + bulk g2s per
    // barrier).
    // Any replica suffices: rep_arrive runs one fence.acq_rel.gpu before its four relaxed adds, so
    // a replica at target covers every NORM CTA's generic-proxy page stores. The window at kActOff
    // aliases the NORM staging rows; the staged publish's closing consumer_sync (before rep_arrive
    // above) retires every staging reader before any lane issues.
    if (lane == 0 && warp < 4)
      attn::proj_xq_issue_first_ready(smem, arena, smem_u32(&g_xq_bar[0]), cta, warp,
                                      uint32_t(kQ * proj::kNormSlices) * epoch, &g_xq_issued);
    consumer_sync();
    attn::op_proj(args, cons, smem, arena, smem_u32(&g_xq_bar[0]), epoch, cta, tid, lane, warp);
  }
  if (qk_fin_h >= 0) {
    const int h = qk_fin_h;
    if (qf_pre && !is_proj) {
      cp_async_wait_all();
      consumer_sync();
    }
    attn::op_qkfin(args, smem, arena, epoch, cta, h, tid, lane, warp, H);
  }

  if (is_attn) {
    cons.item += attn::kOprojPrefixItems;
    attn::op_attn(args, cons, smem, arena, epoch, cta, tid, lane, warp, g_ids, H);
  }

  if (cta < 8 * H) {
    attn::op_combine(args, smem, arena, epoch, cta, tid, lane, warp, past_cmb, H);
  }

  if (cta >= kQ * kOwnerGroups)
    attn_phase_warm<kNormRoleRotation>(args, H, cta, tid);
  if (cta < attn::kOprojEnd) {
    attn::op_oproj(args, cons, smem, arena, epoch, cta, tid, lane, warp, H);
  }
  if (cta >= attn::kOprojProdTailBase && cta < attn::kOprojProdEnd)
    attn::op_oproj_tail(args, cons, smem, arena, epoch, cta, tid, lane, warp, H);
  if (cta < kQ * kOwnerGroups)
    named_sync(11, kBlock);

  if constexpr (late_wait)
    pdl_wait();
  if (tid == 0 && (cta < attn::kOprojProdEnd))
    pdl_launch_dependents();
  if (cta < kQ * kOwnerGroups) {
    named_sync(14, kBlock);
    const int tok = cta / kOwnerGroups, group = cta - tok * kOwnerGroups;
    coll::ag_publish_slot(args.peers, args.rank, epoch, tok, group,
                          reinterpret_cast<const uint16_t *>(smem + coll::kOwnerStreamOff),
                          4 + warp, lane);
  }
}

} // namespace m3ia
