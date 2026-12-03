#include "moe_moe_mxfp8_ops.cuh"

namespace m3moe {

namespace iag {
constexpr int kRecs = ia::kAgRecPerTok;
constexpr int kGrp = ia::kAgRecPerGroup;
constexpr int kOwnRows = ia::kOwnerRows;
static_assert(kOwnRows == kOwnerRows && kRecs == (kOwnRows / 32) * kGrp && kGrp == 6,
              "attention owner slices and record streams");

__device__ __forceinline__ int rec_elem(int owner, int rec) {
  const int g = rec / kGrp;
  return owner * kOwnRows + g * 32 + (rec - g * kGrp) * 6;
}
// Polls the valid records of addr until each carries epoch (kLoaded: the first loads were issued by
// the caller).
template <int kPer, bool kLoaded = false>
__device__ __forceinline__ void poll(const uint8_t *(&addr)[kPer], uint32_t valid, uint32_t epoch,
                                     uint64_t (&lo)[kPer], uint64_t (&hi)[kPer]) {
  if constexpr (!kLoaded) {
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((valid >> j) & 1u)
        ld_rec(addr[j], lo[j], hi[j]);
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
#pragma unroll
    for (int j = 0; j < kPer; ++j)
      if ((miss >> j) & 1u)
        ld_rec(addr[j], lo[j], hi[j]);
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

// The attention output row from the IA all-gather records of all eight owners (this rank's own
// slot is written by its IA OWNER like a peer's), so no read of attn_out needs the IA grid
// complete. The first loads go to both epoch-parity banks before this CTA's epoch is known (the
// epoch word costs an L2 round trip at landing): records that landed before the CTA are decoded
// without a further round trip once the epoch selects the bank (each tag is checked against that
// epoch).
__device__ __forceinline__ void norm_row(const MoeArgsMx &a, const uint32_t *epoch_word, int t,
                                         uint8_t *smem, int tid, bool out_slices) {
  constexpr int kTotal = kWorld * kRecs;
  constexpr int kPer = (kTotal + kConsumerThreads - 1) / kConsumerThreads;
  constexpr size_t kBank = ia::inbox2_off(1u, 0, 0, 0) - ia::inbox2_off(0u, 0, 0, 0);
  const uint8_t *addr[kPer];
  int elem[kPer], rec[kPer];
  uint32_t valid = 0u, remote = 0u;
#pragma unroll
  for (int j = 0; j < kPer; ++j) {
    const int i = tid + j * kConsumerThreads;
    const int owner = i / kRecs, r = i - owner * kRecs;
    addr[j] = a.ia_arena + ia::inbox2_off(0u, owner, t, r);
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
      ld_rec(addr[j], lo[j], hi[j]);
      ld_rec(addr[j] + kBank, lo1[j], hi1[j]);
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
  poll<kPer, true>(addr, valid, epoch, lo, hi);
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
  static_assert(kOwnersPerQuarter * kOwnRows == kRouterK && kOwnersPerQuarter == 2,
                "two owner slices per router K quarter");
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
    addr[j] = a.ia_arena + ia::inbox2_off(epoch, owner, tk, r);
    soff[j] = moe::kRouterRawXOff + uint32_t(tk) * moe::kRouterRawPairStride +
              uint32_t(rec_elem(owner - o0, r)) * 2u;
    rec[j] = r;
    if (i < kMaxTotal)
      valid |= 1u << j;
  }
  uint64_t lo[kPer], hi[kPer];
  // Throttled poll: the router quarter has slack before the NORM factor (rs) it also needs. Every
  // record is loaded once (a CTA that lands after the records pays one round trip); while the
  // thread's first record is still stale only that record is re-probed, backed off by
  // kRouterProbeNs, then the stale rest is re-loaded, and stragglers are re-polled with the same
  // back-off, so the 96 router CTAs do not poll the inbox lines tightly while the all-gather
  // records (which the NORM CTAs decode on the critical path) arrive. A record is complete when its
  // tag carries the call's epoch.
  constexpr unsigned kRouterProbeNs = 256;
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u)
      ld_rec(addr[j], lo[j], hi[j]);
  if ((valid & 1u) && uint32_t(hi[0] >> 32) != epoch) {
    do {
      __nanosleep(kRouterProbeNs);
      ld_rec(addr[0], lo[0], hi[0]);
    } while (uint32_t(hi[0] >> 32) != epoch);
#pragma unroll
    for (int j = 1; j < kPer; ++j)
      if (((valid >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        ld_rec(addr[j], lo[j], hi[j]);
  }
  for (uint32_t pending = valid & ~1u;;) {
    uint32_t miss = 0u;
#pragma unroll
    for (int j = 1; j < kPer; ++j)
      if (((pending >> j) & 1u) && uint32_t(hi[j] >> 32) != epoch)
        miss |= 1u << j;
    if (!miss)
      break;
    __nanosleep(kRouterProbeNs);
#pragma unroll
    for (int j = 1; j < kPer; ++j)
      if ((miss >> j) & 1u)
        ld_rec(addr[j], lo[j], hi[j]);
    pending = miss;
  }
#pragma unroll
  for (int j = 0; j < kPer; ++j)
    if ((valid >> j) & 1u)
      put(reinterpret_cast<uint32_t *>(smem + soff[j]), rec[j], lo[j], hi[j]);
}

} // namespace iag

// The residual input rows X (this layer's attention residual) are complete: the IA NORM CTAs
// release them on the XqAttnReady counter (ia::kAgNormCtas = 16 arrivals per call on each replica
// line of the counter set of the call's request count; this CTA polls replica sel & 3).
__device__ __forceinline__ const uint32_t *x_ready_line(const MoeArgsMx &a, int sel) {
  const int id = ia::cnt_rep(ia::kCntXqAttnReady, sel & (ia::kCntReps - 1));
  return reinterpret_cast<const uint32_t *>(a.ia_arena + ia::counter_set_off(kQ / kQCap) +
                                            size_t(id) * ia::kCounterLine);
}
// v: the line's value from a relaxed load issued at kernel entry, before the epoch was known
// (monotonic counter: a value >= 16 x the use count of the call's request count proves the
// arrivals; the IA arena of the layer carries the same use count as this arena; the acquire fence
// follows the load that observed it), so a CTA landing after the release pays no counter round trip
// between its epoch and its X-row copies.
__device__ __forceinline__ void wait_x_ready(const MoeArgsMx &a, int sel, uint32_t epoch_b,
                                             uint32_t v) {
  const uint32_t *w = x_ready_line(a, sel);
  while (static_cast<int32_t>(v - uint32_t(ia::kAgNormCtas) * epoch_b) < 0)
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

// The arena's epoch (the record tag) and its use count of the call's request count (the counter
// targets' multiplier): advanced by the kernel that ran the layer's index half (complete before
// this kernel started), read at entry.
__shared__ uint32_t g_moe_epoch;
__shared__ uint32_t g_moe_epoch_b;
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
// reading the slot's page (kGuTcItems = 56 pages, fourteen uses per slot); the producer waits it
// before refilling the slot's codes, the SFA warps before overwriting the slot's SFA bank, tid 0
// for the last page before the accumulators are read. sfa_bar (count 4): lane 0 of each SFA warp
// arrives once the slot's scales sit in TMEM (tcgen05.st, wait::st, fence::before_thread_sync);
// tid 0 waits it before the slot's MMAs, the producer before refilling the slot's scales.
// gsfull_bar (count 1 + expect_tx): TMA completion of the page's scales region, which the producer
// issues ahead of the codes (those complete on the ring's full barrier); the SFA warps wait it.
// dmma_bar / dsfa_bar / sfull_bar: the same completers for the kDown4Items = 28 Down items (two
// pages over one K half per item). The producer's refill for item i < 4 waits the last GU use of
// the slot, for i >= 4 the Down barriers of item i - 4; tid 0 waits dsfa_bar and full before an
// item's MMAs; the epilogue warps 4..7 wait dmma_bar of an item before the tcgen05.ld of its pair's
// accumulator, and those waits (items 0..i - 2 precede the staging of item i) retire the MMAs of
// item i - 4 before its SFA bank is overwritten. dsg_bar (count 1): tid 0 arrives after storing
// s2 x g2 at kDownSgOff (mbarrier.arrive releases at CTA scope, the waiters' try_wait acquires);
// the two RS emitter warps wait it once and keep the product in a register, as rs_item_bar is
// arrived by the epilogue warps, not by the writer of kDownSgOff. g_moe_tmem: base of the kTcCols
// = 512 TMEM columns (GU accumulators, four SFA banks, SFB blocks; the Down reuses them at kDt*)
// that consumer warp 0 allocates as the routed CTA's first consumer action and frees at the end of
// down_token_slice4; every other reader takes it behind tcgen05.fence::after_thread_sync, ordered
// by the allocator's fence::before_thread_sync and the consumer-wide syncs before gate_up_slab4.
__shared__ __align__(8) uint64_t g_moe_mma_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_sfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_dmma_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_dsfa_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_sfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_gsfull_bar[kRingSlots];
__shared__ __align__(8) uint64_t g_moe_dsg_bar;
__shared__ uint32_t g_moe_tmem;
__shared__ int g_moe_tile_q[kRingSlots]; // shared GU: the tile of each ring item
                                         // (-1 = the terminal item)

// kNvfp4 selects the routed experts' page format: NVFP4 pages on tcgen05 (the sparse layers,
// plan_moe_nvfp4) or MXFP8 pages (plan_moe); the shared expert is MXFP8 in both. nv is its local
// constant: every callee that branches on the format takes it as a bool, so each instantiation
// keeps one routed path, and the token-uniform MXFP8 path exists only under !kNvfp4 (route_token
// forces uniform = 0 under nv). kLast is the instance of a call's last layer (chain_out == 0): it
// stores the other owners' attention-output slices into attn_out, runs the TAIL roles that
// assemble the complete hidden / output rows and withholds the launch trigger; every other layer
// uses the plain instance, where those tests fold to false.
template <bool kNvfp4, bool kLast>
__device__ __forceinline__ void moe_body(const MoeArgsMx &args, uint8_t *dyn, int chain_out) {
  constexpr bool nv = kNvfp4;
  const bool last_layer = kLast && chain_out == 0;
  uint8_t *smem = dyn;
  // cta is the block's role id (moe::role_of_block): every role table below and the per-CTA epoch
  // word are indexed by it.
  const int cta = moe::role_of_block(int(blockIdx.x)), tid = threadIdx.x, lane = tid & 31,
            warp = tid >> 5;
  uint8_t *arena = args.peers[args.rank];

  constexpr int kMyB = kQ / kQCap; // the request count of this instance's calls
  uint32_t epoch_in = 0u, epoch_b_in = 0u;
  if (tid == kConsumerThreads + 32) {
    epoch_in = ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::kEpochMoe) + cta);
    epoch_b_in =
        ld_relaxed_gpu(reinterpret_cast<const uint32_t *>(arena + arena::epoch_b_off(kMyB)) + cta);
  }
  // X-ready line of the residual-copy lanes (router lanes 256..263, NORM thread 256) loaded in
  // parallel with the epoch.
  uint32_t xr_pre = 0u;
  if ((tid >= kConsumerThreads && tid < kConsumerThreads + kQ && moe::router_job(cta) >= 0) ||
      (tid == kConsumerThreads && moe::norm_job(cta) >= 0))
    xr_pre = ld_relaxed_gpu(x_ready_line(args, cta));
  if (tid == 0) {
    g_moe_epoch = kEpochUnpublished;
    g_moe_epoch_b = kEpochUnpublished;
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
    mbar_init(smem_u32(&g_moe_dsg_bar), 1);
    mbar_fence_init();
  }
  moe_ring_init_barriers(g_moe_ring_bars);

  if (tid == kConsumerThreads + 64 && int(blockIdx.x) < moe::kEarlyMoeCtas)
    moe::early_warm(args, int(blockIdx.x)); // the blocks scheduled first warm the L2,
                                            // whatever their role
  if (tid == kConsumerThreads && moe::norm_job(cta) >= 0) {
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
      epoch_publish(&g_moe_epoch, epoch_in);
      epoch_publish(&g_moe_epoch_b, epoch_b_in);
    }

    if (warp == kConsumerWarps + 2 && lane == 0) {
      // Launch trigger at entry: this thread's grid wait establishes that the IA kernel of this
      // layer has completed (so the next IA kernel, whose attention half reads only epoch-tagged
      // records and released rows of this grid before its own wait, starts no earlier than that),
      // and its trigger lets that kernel's CTAs occupy the SMs this grid releases as its CTAs
      // finish instead of waiting for the last CTA of this grid.
      fused_pred_wait();
      if (!last_layer)
        pdl_launch_dependents();
      moe::entry_prefetch(args, arena, cta, &g_moe_epoch, &g_moe_epoch_b);
    }
    if (warp == kConsumerWarps + 3) {
      // NVFP4 NORM roles: this warp executes the role's two NORM releases (xq4-ready word, NORM
      // stamp + kCntNorm) that the consumers hand over at named barriers (moe::norm_release_relay),
      // before it becomes an RS emitter (whose first wait is the route, which the NORM role takes
      // only after both hand-overs).
      if (nv && moe::norm_job(cta) >= 0)
        moe::norm_release_relay(arena, &g_moe_epoch, moe::norm_job(cta), lane);
      if (cta < moe::kTokenDownCtas)
        moe::down_rs_emitter(args, &g_moe_epoch, cta, smem, lane, smem_u32(&g_moe_sel_bar),
                             smem_u32(g_moe_rs_item_bar), smem_u32(&g_moe_rs_emit_bar),
                             smem_u32(g_moe_rs_free_bar), 1, smem_u32(&g_moe_dsg_bar), nv);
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
                             smem_u32(g_moe_rs_free_bar), 0, smem_u32(&g_moe_dsg_bar), nv);
      return;
    }
    if (warp == kConsumerWarps + 2)
      return;
    const Ring ring = make_ring(smem + moe::kRingOff, g_moe_ring_bars);
    if (tid < kConsumerThreads + kQ && moe::router_job(cta) >= 0) {
      const size_t col = size_t(moe::router_job(cta) & 3) * kRouterK;
      const int t = (tid - kConsumerThreads + cta) % kQ;
      wait_x_ready(args, cta, epoch_get(&g_moe_epoch_b), xr_pre);
      bulk_g2s(smem_u32(smem + moe::kRouterRawResOff + t * moe::kRouterRawPairStride),
               args.residual_in + size_t(t) * kH + col, moe::kRouterRawRowBytes,
               smem_u32(&g_moe_ract_bar));
    }
    if (tid == kConsumerThreads) {
      if (moe::norm_job(cta) >= 0) {
        wait_x_ready(args, cta, epoch_get(&g_moe_epoch_b), xr_pre);
        mbar_arrive_expect_tx(smem_u32(&g_moe_nin_bar[1]), kH * 2);
        bulk_g2s(smem_u32(smem + moe::kNormResOff),
                 args.residual_in + size_t(moe::norm_job(cta)) * kH, kH * 2,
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
                         smem_u32(g_moe_sfa_bar), smem_u32(g_moe_dsfa_bar), nv, g_moe_tile_q,
                         &g_moe_epoch_b);
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;" ::"n"(kConsumerRegs));

  // No consumer role before the launch trigger reads data of the IA grid except its all-gather
  // records (8 slots) and the X rows after wait_x_ready, so the grid wait moves to the trigger.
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
  if (rjob >= 0) {
    iag::router_rows(args, epoch_get(&g_moe_epoch), rjob & 3, smem, tid);
    consumer_sync();
  }
  if (rjob >= 0)
    moe::router_split(args, cons, arena, &g_moe_epoch, cta, rjob, smem, tid, lane, warp,
                      smem_u32(&g_moe_rweight_bar[0]), smem_u32(&g_moe_ract_bar), nv);
  if (routed) {
    // NORM of token ntok on the routed roles 0..7 (moe::norm_job), which hardware blocks 0..7 run:
    // the first blocks scheduled onto the SMs the predecessor releases first, ~12-25 us before its
    // all-gather packets. Under NVFP4 norm_token stops after releasing the token's NVFP4 row (the
    // routed CTAs' B operand); the role then runs the MXFP8 image / NORM stamp (norm_token_image)
    // and only then its route, in the slack before the router partials.
    const int ntok = moe::norm_job(cta);
    if (ntok >= 0) {
      // Warm pass (pass 0) only while the token's all-gather records have not started to arrive:
      // norm_token (and under NVFP4 norm_token_image) run once with every global side effect
      // skipped, so the decode-to-publish chain of the real pass (pass 1) does not fetch its
      // once-per-call code cold. One copy of the body (rolled loop), the same barriers in both
      // passes.
      const bool warm = moe::norm_warm_probe(args, &g_moe_epoch, ntok, tid);
#pragma unroll 1
      for (int pass = warm ? 0 : 1; pass < 2; ++pass) {
        const bool live = pass == 1;
        if (live) {
          iag::norm_row(args, &g_moe_epoch, ntok, smem, tid, last_layer);
          consumer_sync();
        }
        moe::norm_token(args, arena, &g_moe_epoch, ntok, smem, tid, lane, warp,
                        smem_u32(&g_moe_nin_bar[0]), nv, live);
        if (nv && !live)
          moe::norm_token_image(arena, &g_moe_epoch, ntok, smem, tid, false);
      }
      fence_proxy_async(); // the NORM's generic smem writes precede later bulk copies into the same
                           // region
      // NVFP4: the MXFP8 image + NORM stamp / kCntNorm right after the token's NVFP4 row, before
      // the route: the role reaches its route ahead of the router partials, so the image costs the
      // route nothing, the role's GU starts with its cohort's, and the shared expert's image is
      // complete earlier. The xq4-ready word and the NORM stamp / kCntNorm are released by producer
      // warp 11 (norm_release_relay) after the consumers' arrivals in norm_token /
      // norm_token_image: the consumers go straight on to the route.
      if (nv) {
        moe::norm_token_image(arena, &g_moe_epoch, ntok, smem, tid, true);
        fence_proxy_async();
      }
    }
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
      moe::uni_token_slice(cons, args, arena, epoch, epoch_get(&g_moe_epoch_b), cta, smem, tid,
                           lane, warp, smem_u32(&g_moe_xq_bar), g_moe_tile_q);
    } else if (nv) {
      // Global dequantization factors of the selected expert e = Route.ids[token][gu_selection]
      // (g1 = 1 / gate_up global scale, g2 = 1 / down global scale), L2 loads issued here, before
      // the GU: g1 by the 160 GU channel threads, which apply it to the token scale in
      // gate_up_slab4, g2 by tid 0, which folds it into s2 x g2 in down_stage_tc. Route is
      // complete behind the consumer-wide sync that closes route_token.
      float g1v = 0.f, g2v = 0.f;
      if (tid < kGuTcCtaChannels) {
        const int e = reinterpret_cast<const moe::Route *>(smem + moe::kRouteOff)
                          ->ids[token][moe::gu_selection(cta)];
        g1v = __ldcg(args.g1 + e);
        if (tid == 0)
          g2v = __ldcg(args.g2 + e);
      }
      moe::gate_up_slab4(cons, arena, epoch, cta, smem, tid, lane, warp, smem_u32(&g_moe_xq_bar),
                         smem_u32(g_moe_mma_bar), smem_u32(g_moe_sfa_bar), &g_moe_tmem,
                         smem_u32(g_moe_gsfull_bar), g1v);
      moe::down_token_slice4(cons, arena, epoch, cta, smem, tid, lane, warp,
                             smem_u32(g_moe_rs_item_bar), smem_u32(g_moe_rs_free_bar),
                             smem_u32(g_moe_dmma_bar), smem_u32(g_moe_dsfa_bar),
                             smem_u32(&g_moe_dsg_bar), &g_moe_tmem, smem_u32(g_moe_sfull_bar), g2v);
    } else {
      moe::stage_xq<false>(arena, smem, smem_u32(&g_moe_xq_bar), tid, epoch_get(&g_moe_epoch_b));
      moe::gate_up_slab(cons, args, arena, epoch, cta, smem, tid, lane, warp);
      moe::down_token_slice(cons, args, arena, epoch, cta, smem, tid, lane, warp,
                            smem_u32(g_moe_rs_item_bar), smem_u32(g_moe_rs_free_bar));
    }
    fused_pred_wait();
    if (!last_layer && tid == 0)
      pdl_launch_dependents();
    if (local >= moe::kOwnerCtaInToken)
      moe::owner_token(args, arena, epoch, token, local - moe::kOwnerCtaInToken, smem, tid,
                       smem_u32(&g_moe_rs_emit_bar));
    else if (last_layer && local >= moe::kTailCtaInToken)
      moe::tail_token(args, arena, epoch, token, local - moe::kTailCtaInToken, tid);
  } else {
    const uint32_t epoch = epoch_get(&g_moe_epoch), epoch_b = epoch_get(&g_moe_epoch_b);
    moe::gate_up_shared(cons, arena, smem, g_moe_tile_q, smem_u32(&g_moe_xq_bar), epoch, epoch_b,
                        tid, lane, warp);
    moe::down_shared_claimed(cons, args, arena, epoch, smem, g_moe_tile_q, tid, lane, warp);
    fused_pred_wait();
    if (!last_layer && tid == 0)
      pdl_launch_dependents();
  }
}

} // namespace m3moe
