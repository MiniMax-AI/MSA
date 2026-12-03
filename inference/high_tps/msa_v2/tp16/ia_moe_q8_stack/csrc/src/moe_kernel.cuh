#include "ia_idx_ops.cuh"
#include "ia_m3_sync.cuh"
#include "moe_moe_mxfp8_ops.cuh"

namespace m3moe {

namespace iag {
constexpr int kRecs = m3ia::kAgRecPerTok;
constexpr int kGrp = m3ia::kAgRecPerGroup;
constexpr int kOwnRows = m3ia::kOwnerRows;
static_assert(kOwnRows == kOwnerRows && kRecs == (kOwnRows / 32) * kGrp && kGrp == 6,
              "attention owner slices and record streams");

__device__ __forceinline__ int rec_elem(int owner, int rec) {
  const int g = rec / kGrp;
  return owner * kOwnRows + g * 32 + (rec - g * kGrp) * 6;
}
// kPreArrivalNs > 0: a thread re-polls with that back-off only while none of its records has
// arrived yet (once one has, it polls tightly), so a poller with slack issues fewer pre-arrival L2
// requests without delaying its last records.
template <int kPer, int kPreArrivalNs, bool kLoaded = false>
__device__ __forceinline__ void poll(const uint8_t *(&addr)[kPer], uint32_t valid, uint32_t epoch,
                                     uint64_t (&lo)[kPer], uint64_t (&hi)[kPer]) {
  if constexpr (!kLoaded) {
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((valid >> j) & 1u)
        m3ia::ld_rec(addr[j], lo[j], hi[j]);
  }
  uint32_t pending = valid;
  for (;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
    if constexpr (kPreArrivalNs > 0) {
      if (miss == valid)
        __nanosleep(kPreArrivalNs);
    }
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((miss >> j) & 1u)
        m3ia::ld_rec(addr[j], lo[j], hi[j]);
    pending = miss;
  }
}
__device__ __forceinline__ void put(uint32_t *dst, int rec, uint64_t lo, uint64_t hi) {
  dst[0] = uint32_t(lo);
  if (rec % kGrp != kGrp - 1) {
    dst[1] = uint32_t(lo >> 32);
    dst[2] = uint32_t(hi);
  }
}

// The attention output row from the IA all-gather records of all 16 owners (this rank's own slot is
// written by its IA OWNER like a peer's), so no read of attn_out needs the IA grid complete. The
// first loads go to both epoch-parity banks before this CTA's epoch is known (the epoch word costs
// an L2 round trip at landing): records that landed before the CTA are decoded without a further
// round trip once the epoch selects the bank (each tag is checked against that epoch).
__device__ __forceinline__ void norm_row(const MoeArgsMx &a, const uint32_t *epoch_word, int t,
                                         uint8_t *smem, int tid, bool out_slices) {
  constexpr int kTotal = kWorld * kRecs;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  constexpr size_t kBank =
      m3ia::arena::inbox2_off(1u, 0, 0, 0) - m3ia::arena::inbox2_off(0u, 0, 0, 0);
  const uint8_t *addr[kPer];
  int elem[kPer], rec[kPer];
  uint32_t valid = 0u, remote = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int owner = i / kRecs, r = i - owner * kRecs;
    addr[j] = a.ia_arena + m3ia::arena::inbox2_off(0u, owner, t, r);
    elem[j] = rec_elem(owner, r);
    rec[j] = r;
    if (i < kTotal)
      valid |= 1u << j;
    if (owner != a.rank)
      remote |= 1u << j;
  }
  uint64_t lo[kPer], hi[kPer], lo1[kPer], hi1[kPer];
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u) {
      m3ia::ld_rec(addr[j], lo[j], hi[j]);
      m3ia::ld_rec(addr[j] + kBank, lo1[j], hi1[j]);
    }
  const uint32_t epoch = epoch_get(epoch_word);
  if (epoch & 1u) {
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
      addr[j] += kBank;
      lo[j] = lo1[j];
      hi[j] = hi1[j];
    }
  }
  poll<kPer, 0, true>(addr, valid, epoch, lo, hi);
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u) {
      put(reinterpret_cast<uint32_t *>(smem + moe::kNormXOff + elem[j] * 2), rec[j], lo[j], hi[j]);
      if (out_slices && ((remote >> j) & 1u))
        put(reinterpret_cast<uint32_t *>(a.attn_out + size_t(t) * kH + elem[j]), rec[j], lo[j],
            hi[j]);
    }
}

__device__ __forceinline__ void router_rows(const MoeArgsMx &a, uint32_t epoch, int split,
                                            uint8_t *smem, int tid) {
  constexpr int kOwnersPerQuarter = kRouterK / kOwnRows;
  static_assert(kOwnersPerQuarter == 4, "four owner slices per router K quarter");
  constexpr int kMaxTotal = kQ * kOwnersPerQuarter * kRecs;
  constexpr int kPer = (kMaxTotal + kConsumerThreads - 1) / kConsumerThreads;
  const int o0 = kOwnersPerQuarter * split;
  const uint8_t *addr[kPer];
  uint32_t soff[kPer];
  int rec[kPer];
  uint32_t valid = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int pair = i / kRecs, r = i - pair * kRecs;
    const int tk = pair / kOwnersPerQuarter;
    const int owner = o0 + (pair - tk * kOwnersPerQuarter);
    addr[j] = a.ia_arena + m3ia::arena::inbox2_off(epoch, owner, tk, r);
    soff[j] = moe::kRouterRawXOff + uint32_t(tk) * moe::kRouterRawPairStride +
              uint32_t(rec_elem(owner - o0, r)) * 2u;
    rec[j] = r;
    if (i < kMaxTotal)
      valid |= 1u << j;
  }
  uint64_t lo[kPer], hi[kPer];
  poll<kPer, 256>(addr, valid, epoch, lo, hi);
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u)
      put(reinterpret_cast<uint32_t *>(smem + soff[j]), rec[j], lo[j], hi[j]);
}

} // namespace iag

// The residual input rows X (this layer's attention residual) are complete: attention ranks' IA
// NORM CTAs release them with XqReady (64 arrivals per call, replica line sel & 3), rank 0's IA
// kernels with kCntRestX (64 per call). The kCntRestX line is reached only in the kAux
// instantiation (the host launches rank 0 with kAux, see moe_body); without kAux every rank polls
// its XqReady replica.
template <bool kAux>
__device__ __forceinline__ const uint32_t *x_ready_line(const MoeArgsMx &a, int sel) {
  static_assert(m3ia::kQ * m3ia::proj::kNormSlices == 64, "64 NORM CTAs release X per call");
  const int id = kAux && a.rank == 0
                     ? int(m3ia::kCntRestX)
                     : m3ia::cnt_rep(m3ia::kCntXqReady, sel & (m3ia::kCntReps - 1));
  return reinterpret_cast<const uint32_t *>(a.ia_arena + m3ia::arena::kCounters +
                                            size_t(id) * m3ia::arena::kCounterLine);
}
// v: the line's value from a relaxed load issued at kernel entry, before the epoch was known
// (monotonic counter: a value
// >= 64 x epoch proves the arrivals; the acquire fence follows the load that observed it), so a CTA
// landing after the release pays no counter round trip between its epoch and its X-row copies.
template <bool kAux>
__device__ __forceinline__ void wait_x_ready(const MoeArgsMx &a, int sel, uint32_t epoch,
                                             uint32_t v) {
  const uint32_t *w = x_ready_line<kAux>(a, sel);
  while (static_cast<int32_t>(v - 64u * epoch) < 0)
    v = ld_relaxed_gpu(w);
  fence_acquire_gpu();
  asm volatile("fence.proxy.async.global;" ::: "memory");
}

__device__ __forceinline__ void moe_ring_init_barriers(uint64_t *bars) {
  const int lane = int(threadIdx.x) - (kConsumerThreads + 32);
  if (lane >= 0 && lane < kRingSlots) {
    mbar_init(smem_u32(bars + lane), 1);
    mbar_init(smem_u32(bars + kRingSlots + lane), kConsumerThreads);
    mbar_fence_init();
  }
}

__shared__ uint32_t g_moe_epoch;
__shared__ uint32_t g_moe_prod_issued;
__shared__ __align__(8) uint64_t g_moe_ring_bars[2 * kRingSlots];
__shared__ __align__(8) uint64_t g_moe_sel_bar;

__shared__ __align__(8) uint64_t g_moe_xq_bar;
__shared__ __align__(8) uint64_t g_moe_rs_item_bar[2 * moe::kDownBatch];
__shared__ __align__(8) uint64_t g_moe_rs_free_bar[2];

__shared__ __align__(8) uint64_t g_moe_rs_emit_bar;
__shared__ __align__(8) uint64_t g_moe_rweight_bar[2];

__shared__ __align__(8) uint64_t g_moe_nin_bar[3];
__shared__ __align__(8) uint64_t g_moe_ract_bar;

// NVFP4 routed experts run on tcgen05 (kind::mxf4nvf4; accumulators and both scale-factor operands
// in TMEM) with one barrier triple per ring slot for the GU pages and one for the Down items. The
// SFA warps are consumer warps 4..7, which stage a slot's weight block scales into its SFA bank.
// mma_bar (count 1): completed by the tcgen05.commit that consumer tid 0 issues after the MMAs
// reading the slot's page (kGuTcPages = 28 pages, seven uses per slot); the producer waits it
// before refilling the slot's codes, the SFA warps before overwriting the slot's SFA bank, tid 0
// for the last page before the accumulator is read. sfa_bar (count 4): lane 0 of each SFA warp
// arrives once the slot's scales sit in TMEM (tcgen05.st, wait::st, fence::before_thread_sync);
// tid 0 waits it before the slot's MMAs, the producer before refilling the slot's scales.
// gsfull_bar (count 1 + expect_tx): TMA completion of the page's scales region, which the producer
// issues ahead of the codes (those complete on the ring's full barrier); the SFA warps wait it.
// dmma_bar / dsfa_bar / sfull_bar: the same completers for the kDown4Pairs = 14 Down items (two
// pages per item). The producer's refill for item i < 4 waits the seventh (last) GU use of the
// slot, for i >= 4 the Down barriers of item i - 4; tid 0 waits dsfa_bar and full before an item's
// MMAs; the epilogue warps 4..7 wait dmma_bar of an item before the tcgen05.ld of its accumulator,
// and those waits (items 0..i - 2 precede the staging of item i) retire the MMAs of item i - 4
// before its SFA bank is overwritten. g_moe_tmem: base of the kTcCols = 512 TMEM
// columns (GU accumulator, four SFA banks, SFB blocks; the Down reuses them at kDt*) that consumer
// warp 0 allocates as the routed CTA's first consumer action and frees at the end of
// down_token_slice4; every other reader takes it behind tcgen05.fence::after_thread_sync, ordered
// by the allocator's fence::before_thread_sync and the consumer-wide syncs before gate_up_slab4.
__shared__ __align__(8) uint64_t g_moe_mma_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_sfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_dmma_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_dsfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_sfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_gsfull_bar[kRingSlots];
__shared__ uint32_t g_moe_tmem;

constexpr int kIdxTopkCta0 = kGrid - kQ;
static_assert(kIdxTopkCta0 >= moe::kSharedCtaBase + moe::kSharedDownCtas &&
                  kIdxTopkCta0 < moe::kIdleCtaBase && moe::kIdleCtaBase <= kGrid,
              "index TOPK roles on shared GU-only and idle CTAs");
__device__ __forceinline__ void moe_idx_topk(const m3ia::MegaArgs &ix, int cta, uint8_t *smem,
                                             int tid, int lane, int warp) {
  asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
  consumer_sync();
  const int t = cta - kIdxTopkCta0;
  if (m3ia::idx_extended_rows(ix))
    m3ia::idx::topk_moe_job<true>(ix, t, smem, tid, lane, warp);
  else
    m3ia::idx::topk_moe_job<false>(ix, t, smem, tid, lane, warp);
}

// kNvfp4 selects the routed experts' page format: NVFP4 pages on tcgen05 (the sparse layers,
// plan_moe_nvfp4) or MXFP8 pages (plan_moe); the shared expert is MXFP8 in both. nv is its local
// constant: every callee that branches on the format takes it as a bool, so each instantiation
// keeps one routed path, and the token-uniform MXFP8 path exists only under !kNvfp4 (route_token
// forces uniform = 0 under nv). kAux carries the auxiliary roles: the index TOPK job on the last
// CTAs, the last layer's attn_out slices and withheld launch trigger, the tail CTAs' hidden /
// output rows (tail_role: last layer or rank 0), and rank 0's duties (the kCntRestX X-ready line,
// the router and shared-expert L2 prefetch of early_warm, the skipped publish into its own
// all-gather slot in owner_token). The host instantiates kAux for idx_topk != 0, chain_out == 0
// or rank 0 and the plain kernel for every other (rank, layer), where has_topk, last_layer and
// tail_role fold to false.
template <bool kNvfp4, bool kAux>
__device__ __forceinline__ void moe_body(const MoeArgsMx &args, uint8_t *dyn, int chain_out,
                                         const m3ia::MegaArgs &ix, int idx_topk) {
  constexpr bool nv = kNvfp4;
  const bool has_topk = kAux && idx_topk != 0;
  const bool last_layer = kAux && chain_out == 0;
  const bool tail_role = kAux && (chain_out == 0 || args.rank == 0);
  uint8_t *smem = dyn;
  const int cta = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];

  uint32_t epoch_prev = 0u;
  if (tid == kConsumerThreads + 32)
    epoch_prev = *(reinterpret_cast<const volatile uint32_t *>(arena + arena::kEpochMoe) + cta);
  // X-ready line of the residual-copy lanes (router lanes 256..263, NORM thread 256) loaded in
  // parallel with the epoch.
  uint32_t xr_pre = 0u;
  if ((tid >= kConsumerThreads && tid < kConsumerThreads + kQ && moe::router_job(cta) >= 0) ||
      (tid == kConsumerThreads && cta < kQ))
    xr_pre = ld_relaxed_gpu(x_ready_line<kAux>(args, cta));
  if (tid == 0) {
    g_moe_epoch = kEpochUnpublished;
    g_moe_prod_issued = 0u;
    mbar_init(smem_u32(&g_moe_sel_bar), 1);
    mbar_init(smem_u32(&g_moe_xq_bar), 1);
    // A Down page's fold (rs_item_bar[bank * 4 + page % 4]) is published under nv by lane 0 of
    // the two epilogue warps that write its 64 rows (down_tc_epilogue), otherwise by all 256
    // consumer threads (down_token_slice); the counts here and the arrivals there are one
    // contract.
#pragma unroll
    for (int b = 0; b < 2 * moe::kDownBatch; ++b)
      mbar_init(smem_u32(&g_moe_rs_item_bar[b]), nv ? 2 : kConsumerThreads);
    mbar_init(smem_u32(&g_moe_rs_free_bar[0]), moe::kRsEmitters);
    mbar_init(smem_u32(&g_moe_rs_free_bar[1]), moe::kRsEmitters);
    mbar_init(smem_u32(&g_moe_rs_emit_bar), moe::kRsEmitters);
    // The tcgen05 barrier set (roles and counts at the declarations), initialised in both
    // formats; the fence and the __syncthreads() below publish them to the producer-side warps.
#pragma unroll
    for (int b = 0; b < kRingSlots; ++b) {
      mbar_init(smem_u32(&g_moe_mma_bar[b]), 1);
      mbar_init(smem_u32(&g_moe_sfa_bar[b]), 4);
      mbar_init(smem_u32(&g_moe_dmma_bar[b]), 1);
      mbar_init(smem_u32(&g_moe_dsfa_bar[b]), 4);
      mbar_init(smem_u32(&g_moe_sfull_bar[b]), 1);
      mbar_init(smem_u32(&g_moe_gsfull_bar[b]), 1);
    }
    mbar_fence_init();
  }
  moe_ring_init_barriers(g_moe_ring_bars);

  if (tid == kConsumerThreads + 64 && cta < moe::kEarlyMoeCtas)
    moe::early_warm<kAux>(args, cta);
  if (tid == kConsumerThreads && cta < kQ) {
    mbar_init(smem_u32(&g_moe_nin_bar[0]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[1]), 1);
    mbar_init(smem_u32(&g_moe_nin_bar[2]), 1);
    mbar_fence_init();

    mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[2]), kH * 2);
    bulk_g2s(smem_u32(smem + moe::kNormGammaOff), args.norm_weight, kH * 2,
             smem_u32(&g_moe_nin_bar[2]));
  }

  if (tid == kConsumerThreads && moe::router_job(cta) >= 0) {
    const int job = moe::router_job(cta), tile = job >> 2, split = job & 3;
    mbar_init(smem_u32(&g_moe_ract_bar), 1);
    mbar_init(smem_u32(&g_moe_rweight_bar[0]), 1);
    mbar_init(smem_u32(&g_moe_rweight_bar[1]), 1);
    mbar_fence_init();

    const uint8_t *rbase =
        args.router_pages + (size_t(tile) * kRouterPagesPerTile + 2 * split) * kRouterPageBytes;
    const uint64_t rpolicy = l2_evict_first();
    const uint32_t ring_s = smem_u32(smem + moe::kRingOff);
    mbar_arrive_expect_tx(smem_u32(&g_moe_rweight_bar[0]), kRouterPageBytes);
    bulk_g2s_hint(ring_s, rbase, kRouterPageBytes, smem_u32(&g_moe_rweight_bar[0]), rpolicy);
    mbar_arrive_expect_tx(smem_u32(&g_moe_rweight_bar[1]), kRouterPageBytes);
    bulk_g2s_hint(ring_s + kRingSlotBytes, rbase + kRouterPageBytes, kRouterPageBytes,
                  smem_u32(&g_moe_rweight_bar[1]), rpolicy);

    mbar_arrive_expect_tx(smem_u32(&g_moe_ract_bar), uint32_t(kQ + 1) * moe::kRouterRawRowBytes);
    bulk_g2s(smem_u32(smem + moe::kRouterRawGammaOff), args.norm_weight + size_t(split) * kRouterK,
             moe::kRouterRawRowBytes, smem_u32(&g_moe_ract_bar));
  }
  __syncthreads();
  if (warp >= kConsumerWarps) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;" ::"n"(kProducerRegs));
    if (tid == kConsumerThreads + 32) {
      uint32_t *ctr = reinterpret_cast<uint32_t *>(arena + arena::kEpochMoe) + cta;
      const uint32_t e = epoch_prev + 1u;
      st_relaxed_gpu(ctr, e); // GPU-scope relaxed store (pairs with the
                              // next call's relaxed load)
      epoch_publish(&g_moe_epoch, e);
    }

    if (warp == kConsumerWarps + 2 && lane == 0)
      moe::entry_prefetch(args, arena, cta, &g_moe_epoch);
    if (cta >= moe::kIdleCtaBase)
      return;
    if (warp == kConsumerWarps + 3) {
      if (cta < moe::kTokenDownCtas)
        moe::down_rs_emitter(args, &g_moe_epoch, cta, smem, lane, smem_u32(&g_moe_sel_bar),
                             smem_u32(g_moe_rs_item_bar), smem_u32(&g_moe_rs_emit_bar),
                             smem_u32(g_moe_rs_free_bar), 1, nv);
      return;
    }
    if (warp == kConsumerWarps + 1) {
      if (lane == 0 && cta < moe::kTokenDownCtas)
        moe::routed_xq_issue(arena, &g_moe_epoch, cta / moe::kCtasPerToken, smem,
                             smem_u32(&g_moe_xq_bar), nv);
      __syncwarp();
      if (cta < moe::kTokenDownCtas)
        moe::down_rs_emitter(args, &g_moe_epoch, cta, smem, lane, smem_u32(&g_moe_sel_bar),
                             smem_u32(g_moe_rs_item_bar), smem_u32(&g_moe_rs_emit_bar),
                             smem_u32(g_moe_rs_free_bar), 0, nv);
      return;
    }
    if (warp == kConsumerWarps + 2)
      return;
    const Ring ring = make_ring(smem + moe::kRingOff, g_moe_ring_bars);
    if (tid < kConsumerThreads + kQ && moe::router_job(cta) >= 0) {
      const size_t col = size_t(moe::router_job(cta) & 3) * kRouterK;
      const int t = (tid - kConsumerThreads + cta) % kQ;
      wait_x_ready<kAux>(args, cta, epoch_get(&g_moe_epoch), xr_pre);
      bulk_g2s(smem_u32(smem + moe::kRouterRawResOff + t * moe::kRouterRawPairStride),
               args.residual_in + size_t(t) * kH + col, moe::kRouterRawRowBytes,
               smem_u32(&g_moe_ract_bar));
    }
    if (tid == kConsumerThreads) {
      if (cta < kQ) {
        wait_x_ready<kAux>(args, cta, epoch_get(&g_moe_epoch), xr_pre);
        mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[1]), kH * 2);
        bulk_g2s(smem_u32(smem + moe::kNormResOff), args.residual_in + size_t(cta) * kH, kH * 2,
                 smem_u32(&g_moe_nin_bar[1]));
      }
      // The producer of a routed CTA under nv waits sfa_bar / mma_bar (GU pages and the first
      // four Down items) or dsfa_bar / dmma_bar (the later Down items) before refilling a slot and
      // completes the scales regions on gsfull_bar / sfull_bar, the codes on the ring's full
      // barriers.
      Producer prod = make_producer(ring);
      moe::producer_main(prod, args, cta, smem, smem_u32(&g_moe_sel_bar), arena, &g_moe_epoch,
                         &g_moe_prod_issued, smem_u32(g_moe_mma_bar), smem_u32(g_moe_dmma_bar),
                         smem_u32(g_moe_sfull_bar), smem_u32(g_moe_gsfull_bar),
                         smem_u32(g_moe_sfa_bar), smem_u32(g_moe_dsfa_bar), nv);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));

  // No consumer role before the launch trigger reads data of the IA grid except its all-gather
  // records (16 slots) and the X rows after wait_x_ready, so the grid wait moves to the trigger;
  // the idle CTAs' TOPK job reads its scores.
  if (cta >= moe::kIdleCtaBase) {
    fused_pred_wait();
    (void)epoch_get(&g_moe_epoch);
    if (has_topk)
      moe_idx_topk(ix, cta, smem, tid, lane, warp);
    return;
  }
  const Ring ring = make_ring(smem + moe::kRingOff, g_moe_ring_bars);
  Consumer cons{ring, 0u};
  const bool routed = cta < moe::kTokenDownCtas;
  // Routed CTAs under nv: warp 0 allocates the kTcCols TMEM columns before any record poll or
  // router work (tcgen05.alloc writes the base to g_moe_tmem; the alloc permit is relinquished at
  // once); the fence::before_thread_sync inside gu_tc_alloc and the consumer-wide sync that
  // closes route_token publish the base to the other warps.
  if (routed && nv && warp == 0)
    moe::gu_tc_alloc(&g_moe_tmem);
  const int token = cta / moe::kCtasPerToken, local = cta % moe::kCtasPerToken;
  const int rjob = moe::router_job(cta);
  if (cta < kQ) {
    iag::norm_row(args, &g_moe_epoch, cta, smem, tid, last_layer);
    consumer_sync();
    moe::norm_token(args, arena, &g_moe_epoch, cta, smem, tid, lane, warp,
                    smem_u32(&g_moe_nin_bar[0]), nv);
  }
  if (rjob >= 0) {
    iag::router_rows(args, epoch_get(&g_moe_epoch), rjob & 3, smem, tid);
    consumer_sync();
  }
  if (rjob >= 0)
    moe::router_split(args, cons, arena, &g_moe_epoch, cta, rjob, smem, tid, lane, warp,
                      smem_u32(&g_moe_rweight_bar[0]), smem_u32(&g_moe_ract_bar), nv);
  if (routed) {
    moe::route_token(args, arena, &g_moe_epoch, token, cta, smem, tid, lane, warp,
                     smem_u32(&g_moe_sel_bar), nv);
    const uint32_t epoch = epoch_get(&g_moe_epoch);

    if (local == 0 && tid == 0) {
      const moe::Route &route = *reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff);
#pragma unroll
      for (int s = 0; s < kTopExperts; ++s) {
        if (args.route_ids != nullptr)
          args.route_ids[token * kTopExperts + s] = route.ids[token][s];
      }
    }
    // The token-uniform path is MXFP8 only (route_token forces uniform = 0 under nv), so the nv
    // instantiation skips the Route read.
    if (!nv && reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff)->uniform) {
      moe::uni_token_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp,
                           smem_u32(&g_moe_xq_bar));
    } else if (nv) {
      // Prefetch the selected expert's gate/up factor and its FC2 activation encode scale.
      float g1v = 0.f, gs = 0.f;
      if (tid < kGuTcSlabChannels) {
        const int e = reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff)
                          ->ids[token][moe::gu_selection(cta)];
        g1v = __ldcg(args.g1 + e);
        if (tid < kRoutedF / 8)
          gs = __ldcg(args.down_input_global + e);
      }
      moe::gate_up_slab4(cons, arena, epoch, cta, smem, tid, lane, warp, smem_u32(&g_moe_xq_bar),
                         smem_u32(g_moe_mma_bar), smem_u32(g_moe_sfa_bar), &g_moe_tmem,
                         smem_u32(g_moe_gsfull_bar), g1v);
      moe::down_token_slice4(cons, arena, epoch, cta, smem, tid, lane, warp,
                             smem_u32(g_moe_rs_item_bar), smem_u32(g_moe_rs_free_bar),
                             smem_u32(g_moe_dmma_bar), smem_u32(g_moe_dsfa_bar), &g_moe_tmem,
                             smem_u32(g_moe_sfull_bar), gs);
    } else {
      moe::stage_xq<false>(arena, smem, smem_u32(&g_moe_xq_bar), tid, epoch);
      moe::gate_up_slab<false>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
      moe::down_token_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp,
                            smem_u32(g_moe_rs_item_bar), smem_u32(g_moe_rs_free_bar));
    }
    fused_pred_wait();
    if (!last_layer && tid == 0)
      pdl_launch_dependents();
    if (local >= moe::kOwnerCtaInToken)
      moe::owner_token<kAux>(args, arena, epoch, token, local - moe::kOwnerCtaInToken, smem, tid,
                             smem_u32(&g_moe_rs_emit_bar));
    else if (tail_role && local >= moe::kTailCtaInToken)
      moe::tail_token(args, arena, epoch, token, local - moe::kTailCtaInToken, tid);
  } else {
    const uint32_t epoch = epoch_get(&g_moe_epoch);
    moe::stage_xq<true>(arena, smem, smem_u32(&g_moe_xq_bar), tid, epoch);
    moe::gate_up_slab<true>(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    if (cta < moe::kSharedCtaBase + moe::kSharedDownCtas)
      moe::down_shared_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp);
    fused_pred_wait();
    if (!last_layer && tid == 0)
      pdl_launch_dependents();
    if (has_topk && cta >= kIdxTopkCta0)
      moe_idx_topk(ix, cta, smem, tid, lane, warp);
  }
}

} // namespace m3moe
