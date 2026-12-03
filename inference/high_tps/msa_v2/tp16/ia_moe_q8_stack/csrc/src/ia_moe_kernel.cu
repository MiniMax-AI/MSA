// Sparse-layer stack of the eight-token TP16 verify step: design.
//
// Work of one run(). Every planned layer is one IA kernel followed by one MoE kernel, and the
// layers follow each other in one stream. The IA kernel is the indexer on rank 0 and sparse
// attention on ranks 1..15; the MoE kernel is the MoE half of the layer on every rank. Each kernel
// is persistent: kGrid = 152 CTAs of 384 threads, one CTA per SM, eight consumer warps plus
// producer warps that stream plan-constant weight pages through an mbarrier ring. Bodies,
// arithmetic, rounding points and reduction orders of the attention, indexer and MXFP8 MoE phases
// are those of the per-layer modules indexer_attention and moe_mxfp8_q8, so a stack of MXFP8
// layers is bitwise equal to calling the two modules layer by layer. The NVFP4 routed experts of
// the sparse layers (plan_moe_nvfp4, moe_q8<true, kAux>) have no per-layer module; their rounding
// points are stated at the ops that implement them (moe_moe_mxfp8_ops.cuh, the NVFP4 routed GU
// and Down).
//
// Launch chain. The first kernel of a call is a plain launch; every later kernel is a programmatic
// dependent of its predecessor (cudaLaunchAttributeProgrammaticStreamSerialization); the last MoE
// kernel triggers nothing outside the call. A kernel's consumer threads execute griddepcontrol.wait
// just before they trigger the next launch (after OPROJ in the attention kernel, after the routed /
// shared work in the MoE kernel) instead of at entry. The code before that wait may read only:
//   - epoch-tagged records of other kernels (single-copy-atomic 16-byte stores and loads, data and
//     tag in one record),
//   - rows published by a release (a counter or a stamp) after an acquire of that release,
//   - plan constants, per-step inputs written before the call (positions, rope, past) and the
//     layer's caches of earlier calls,
//   - records, counters and smem of its own grid.
// Every CTA executes the wait in all its threads before it triggers or exits, so a kernel's
// predecessor-but-one has completed when it starts, and no kernel ever waits on a later grid.
//
// Epochs. Every layer owns an IA arena and a MoE arena, zeroed at plan time. Every per-CTA epoch
// word advances exactly once per call, so all kernels of a layer agree on the call epoch, and a
// record of an earlier call never passes a tag check. Inboxes that alternate by call use the bank
// (epoch & 1); a bank is rewritten only at epoch + 2, after its readers of this call have
// completed.
//
// Rank 0 (indexer). With index lookahead on, the index input of layer l is the residual of layer
// l - D (D = lookahead_distance >= 2). The rank-0 IA kernel of layer l therefore computes the index
// of layer l + 1 (index NORM row, PROJ, QKFIN with the compact-cache append, SCORE, id records into
// the attention ranks' arenas of layer l + 1) before its wait, next to the rest of layer l (NORM
// row, OWNER). The TOPK of that index runs in the MoE kernel of layer l on CTAs that are free
// early. Attention ranks of layer l + 1 find their ids published before their own kernel starts.
// When the carried residual is still being written by the running predecessor MoE (lookahead source
// ffn, D = 2), the index NORM CTA first acquires that MoE's per-token NORM stamp. A layer without
// lookahead runs the index and the rest in one kernel; interface.py selects the kernel flags per
// layer.
//
// Attention ranks, phase by phase (each hand-over is a set of epoch-tagged records unless stated
// otherwise):
//   - NORM: decodes the predecessor MoE's all-gather packets of all 16 owners (its own slot
//     included) and, after acquiring that MoE's NORM stamp, bulk-loads the residual row; publishes
//     the quantized x through the XqReady counter.
//   - PROJ: split-K partial records into kQkPart / kAttnPart; the only writers of kAttnPart, so no
//     later phase of the call overwrites a partial record before QKFIN has read it.
//   - QKFIN: two CTAs per head, one per half of the eight tokens; q / k norm, RoPE, E4M3; Q8 / K8
//     records and the K cache row.
//   - ATTN: one CTA per (token, split); an active split stores its PV records into kAttnRec, with
//     the split's lse in word 2. split_act_mask() decides activity from the call's history length;
//     an inactive split stores nothing.
//   - COMBINE: derives the same activity mask from the same history word, substitutes the
//     empty-split record for the inactive splits and polls only the active splits' records, so it
//     never waits for a record nobody writes. It publishes O records.
//   - OPROJ: o_proj tiles, reduce-scatter records to the owner ranks.
//   - OWNER: sums the partials and publishes the all-gather records into the 15 peers' MoE inboxes
//     and its own slot.
//
// MoE kernel, every rank:
//   - NORM / router heads: decode the 16 owners' all-gather records; the first loads of both inbox
//     banks are issued before the CTA knows its epoch and only the bank of (epoch & 1) is kept. The
//     X rows are read after acquiring XqReady (attention ranks) or kCntRestX (rank 0), which every
//     NORM CTA of the IA kernel arrives on once per call. NORM CTA t stores the residual_out row t
//     and then releases its per-token NORM stamp (bulk store, wait, proxy fence, CTA barrier,
//     release); the next layers' readers of that row acquire the stamp.
//   - Router, then route: top-4 of 384 experts with bias, identical on every rank.
//   - Routed experts: GATE_UP -> SwiGLU -> DOWN of each token's four experts on that token's CTAs
//     (MXFP8 pages on mma.sync, NVFP4 pages on tcgen05), plus the shared expert (MXFP8). When all
//     eight tokens of an MXFP8 layer select the same experts, one expert copy serves every token;
//     that layer's route record carries the flag as epoch ^ bit 31.
//   - Reduce-scatter records into the owner ranks, then OWNER sums in a fixed order.
//   - OWNER publishes the next layer's all-gather packets (peers and, on attention ranks, its own
//     slot; rank 0's indexer decodes no all-gather) and stores hidden_states / output.
//
// Lookahead source. With lookahead_source "attn" the ring slot ring[l % (D + 1)] receives layer l's
// attention residual. With "ffn" it receives the MoE residual_out Y_l (the residual before the MoE
// norm); layer l reads its residual from ring[(l - 1) % (D + 1)] and its index input from
// ring[(l - D) % (D + 1)]. The attention residual then goes to an internal scratch row, or to a
// capture row aux[k] when layer l - 1 is listed in aux_layers. The last layer's capture row is
// stored by its MoE kernel.
//
// Write-after-read. A ring slot is written again D + 1 layers later, after every reader of it has
// passed its wait. The own inbox slot of bank (epoch & 1) is rewritten only by the same kernel of
// call epoch + 2. A MoE NORM writes Y_l only after decoding all 16 owners' records of IA(l), which
// exist only after every IA NORM CTA has read its residual. Spin-waits target only CTAs of the same
// co-resident grid or records and stamps of grids issued earlier on the stream, which never wait on
// the waiting kernel.

#include "fused.cuh"

#include "ia_attn_kernel.cuh"
#include "ia_idx_kernel.cuh"
#include "moe_kernel.cuh"

static_assert(m3ia::kGrid == m3moe::kGrid && m3ia::kBlock == m3moe::kBlock &&
                  m3ia::kBlock == kFusedThreads && m3ia::kConsumerWarps == m3moe::kConsumerWarps,
              "both kernels run the same persistent grid and warp roles");
static_assert(m3ia::kWorld == m3moe::kWorld && m3ia::kQ == 8 && m3moe::kQ == 8,
              "TP16, eight tokens");
static_assert(kIaEarlyCtas == (m3moe::kGrid - m3moe::moe::kIdleCtaBase) +
                                  m3moe::moe::kSharedGuCtas +
                                  m3moe::kQ * m3moe::moe::kTailCtaInToken,
              "early IA CTAs = MoE CTAs that exit at or before their launch trigger");

namespace iamoe {

constexpr uint32_t kIaSmemBytes = m3ia::kDynamicSmemBytes;
constexpr uint32_t kMoeSmemBytes = m3moe::moe::kDynamicSmemBytes;

template <bool kExtended, bool kSingleWave, bool kHalfWave, bool kQuarterWave>
__global__ __launch_bounds__(kFusedThreads,
                             1) void ia_q8_rank0(const __grid_constant__ m3ia::MegaArgs ia,
                                                 const __grid_constant__ m3ia::MegaArgs ir,
                                                 int flags) {
  extern __shared__ __align__(128) uint8_t dyn[];
  m3ia::indexer_body<kExtended, kSingleWave, kHalfWave, kQuarterWave>(ia, ir, flags, dyn);
}

// Attention kernel of ranks 1..15, one instantiation per (heads, chained, ids_early). kHeads is the
// rank's head count (heads_of_rank: 9 on ranks 1..8, 8 on ranks 9..15). kChained: the kernel is
// the programmatic dependent of this call's predecessor MoE; NORM decodes that MoE's all-gather
// packets (epoch-tagged records) and, after acquiring its per-token NORM stamp, bulk-loads the
// residual row; the consumers' griddepcontrol.wait sits after OPROJ (an unchained kernel waits at
// entry and bulk-loads its x rows from args.x). kIdsEarly: this layer's ids are published by
// rank 0's lookahead index before the kernel starts, so the producers prefetch the selected KV rows
// at once (otherwise they L2-warm the KV cache first). attn_body takes the three values as
// template parameters only.
template <int kHeads, bool kChained, bool kIdsEarly>
__global__ __launch_bounds__(kFusedThreads,
                             1) void ia_q8_attn(const __grid_constant__ m3ia::MegaArgs ia) {
  extern __shared__ __align__(128) uint8_t dyn[];
  m3ia::attn_body<kHeads, kChained, kIdsEarly>(ia, dyn);
}

// The instantiation of one head count for (chained, ids_early).
template <int kHeads> const void *attn_kernel_for(bool chained, bool ids_early) {
  return chained ? (ids_early ? (const void *)&ia_q8_attn<kHeads, true, true>
                              : (const void *)&ia_q8_attn<kHeads, true, false>)
                 : (ids_early ? (const void *)&ia_q8_attn<kHeads, false, true>
                              : (const void *)&ia_q8_attn<kHeads, false, false>);
}

// MoE kernel of every rank, one instantiation per (routed-expert format, side roles). kNvfp4: the
// layer's routed experts are NVFP4 pages; otherwise MXFP8 pages (the uniform-route short cut
// exists in this format only). kAux admits the side roles of a launch: rank 0 (the kCntRestX wait
// of x_ready_line, the L2 page warm of early_warm, the own-slot skip of owner_token, TAIL), the
// call's last layer (chain_out == 0: the 15 peers' attention-output slices that norm_row stores
// into attn_out, TAIL, no launch trigger) and an index TOPK job (idx_topk != 0: TOPK on the CTAs
// that are free early). Every device test of a side role is kAux && (rank == 0 / chain_out == 0 /
// idx_topk != 0), or its negation in early_warm, so the kAux = false instantiation serves exactly
// the layers of an attention rank that are not the call's last and carry no TOPK job; the
// launcher's aux is the negation of that assertion.
template <bool kNvfp4, bool kAux>
__global__ __launch_bounds__(kFusedThreads,
                             1) void moe_q8(const __grid_constant__ m3moe::MoeArgsMx moe,
                                            int chain_out,
                                            const __grid_constant__ m3ia::MegaArgs ix,
                                            int idx_topk) {
  extern __shared__ __align__(128) uint8_t dyn[];
  m3moe::moe_body<kNvfp4, kAux>(moe, dyn, chain_out, ix, idx_topk);
}

template <typename Kernel> int set_smem(Kernel kernel, uint32_t bytes) {
  return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)) ==
                 cudaSuccess
             ? 0
             : -2;
}

template <typename Kernel> bool co_resident(Kernel kernel, uint32_t bytes, int sms) {
  int per_sm = 0;
  return cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, kernel, kFusedThreads, bytes) ==
             cudaSuccess &&
         per_sm * sms >= m3ia::kGrid;
}

// The rank-0 indexer instantiation for the call's history length and score stride.
const void *rank0_kernel_of(const m3ia::MegaArgs &a) {
  const bool extended = m3ia::idx_extended_rows(a);
  const bool single_wave = m3ia::idx::ntiles_of(a.past) <= m3ia::kGrid;
  const bool half_wave = m3ia::idx::ntiles_half_of(a.past) <= m3ia::kGrid;
  const bool quarter_wave = m3ia::idx::ntiles_quarter_of(a.past) <= m3ia::kGrid;
  if (extended && quarter_wave)
    return (const void *)&ia_q8_rank0<true, true, false, true>;
  if (quarter_wave)
    return (const void *)&ia_q8_rank0<false, true, false, true>;
  if (extended && half_wave)
    return (const void *)&ia_q8_rank0<true, true, true, false>;
  if (half_wave)
    return (const void *)&ia_q8_rank0<false, true, true, false>;
  if (extended && single_wave)
    return (const void *)&ia_q8_rank0<true, true, false, false>;
  if (extended)
    return (const void *)&ia_q8_rank0<true, false, false, false>;
  if (single_wave)
    return (const void *)&ia_q8_rank0<false, true, false, false>;
  return (const void *)&ia_q8_rank0<false, false, false, false>;
}

} // namespace iamoe

extern "C" {
int m3moe_pack_mxfp8_pages(const void *payload, const void *scales, int rows, int K,
                           int rows_per_page, int k_per_page, int mode, void *out,
                           cudaStream_t stream);
int m3moe_pack_bf16_pages(const void *w, int rows, int K, int k_per_page, void *out,
                          cudaStream_t stream);
int m3moe_pack_nvfp4_gu_pages(const void *payload, const void *scales, void *out,
                              cudaStream_t stream);
int m3moe_pack_nvfp4_down_pages(const void *payload, const void *scales, int rank, void *out,
                                cudaStream_t stream);

int iamoe_q8_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  using namespace iamoe;
  // Every instantiation receives the dynamic-smem attribute and the co-residency check: eight
  // attention (heads x chained x ids_early), eight rank-0 indexer, four MoE (format x side roles).
  int rc = set_smem(ia_q8_attn<9, true, true>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<8, true, true>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<9, true, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<8, true, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<9, false, true>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<8, false, true>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<9, false, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_attn<8, false, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<false, false, false, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<true, false, false, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<false, true, false, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<true, true, false, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<false, true, true, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<true, true, true, false>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<false, true, false, true>, kIaSmemBytes);
  rc = rc ? rc : set_smem(ia_q8_rank0<true, true, false, true>, kIaSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<false, false>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<false, true>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<true, false>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<true, true>, kMoeSmemBytes);
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (!rc && !(co_resident(ia_q8_attn<9, true, true>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<8, true, true>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<9, true, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<8, true, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<9, false, true>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<8, false, true>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<9, false, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_attn<8, false, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<false, false, false, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<true, false, false, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<false, true, false, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<true, true, false, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<false, true, true, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<true, true, true, false>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<false, true, false, true>, kIaSmemBytes, sms) &&
               co_resident(ia_q8_rank0<true, true, false, true>, kIaSmemBytes, sms) &&
               co_resident(moe_q8<false, false>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<false, true>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<true, false>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<true, true>, kMoeSmemBytes, sms)))
    rc = -4;
  if (prev != device)
    cudaSetDevice(prev);
  return rc;
}

int iamoe_q8_launch_ia(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags, int chain_in,
                       cudaStream_t stream, const uint8_t *moe_ag,
                       const m3moe::MoeArgsMx *cur_moe) {
  using namespace iamoe;
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(m3ia::kGrid);
  cfg.blockDim = dim3(kFusedThreads);
  cfg.stream = stream;
  cfg.attrs = pdl;
  cfg.dynamicSmemBytes = kIaSmemBytes;
  cfg.numAttrs = chain_in != 0 ? 1u : 0u;
  if (ir->rank != 0) {
    m3ia::MegaArgs a = *ir;
    a.qk_pages_next = ix->qk_pages != ir->qk_pages ? ix->qk_pages : nullptr;
    a.moe_ag = chain_in != 0 ? moe_ag : nullptr;
    if (cur_moe != nullptr) {
      a.moe_router_pages = cur_moe->router_pages;
      a.moe_shared_gu = cur_moe->sh_gu_pages;
      a.moe_shared_down = cur_moe->sh_down_pages;
    }
    void *params[] = {&a};
    // The instantiation follows the launch arguments: a.heads (heads_of_rank), a.moe_ag (set only
    // under chain_in) and a.ids_early; a head count other than 8 or 9 launches nothing.
    const bool chained = a.moe_ag != nullptr, ids_early = a.ids_early != 0;
    const void *kernel = a.heads == 9   ? attn_kernel_for<9>(chained, ids_early)
                         : a.heads == 8 ? attn_kernel_for<8>(chained, ids_early)
                                        : nullptr;
    if (kernel == nullptr)
      return int(cudaErrorInvalidValue);
    return int(cudaLaunchKernelExC(&cfg, kernel, params));
  }
  int f = flags;
  m3ia::MegaArgs x = *ix;
  x.moe_ag = moe_ag;
  void *params[] = {&x, const_cast<m3ia::MegaArgs *>(ir), &f};
  return int(cudaLaunchKernelExC(&cfg, rank0_kernel_of(*ix), params));
}

int iamoe_q8_launch_moe(const m3moe::MoeArgsMx *moe, int chain_out, const m3ia::MegaArgs *ix,
                        int idx_topk, cudaStream_t stream) {
  using namespace iamoe;
  cudaLaunchAttribute pdl[1];
  pdl[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  pdl[0].val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(m3ia::kGrid);
  cfg.blockDim = dim3(kFusedThreads);
  cfg.stream = stream;
  cfg.attrs = pdl;
  cfg.dynamicSmemBytes = kMoeSmemBytes;
  cfg.numAttrs = 1u;
  int trigger = chain_out != 0 ? 1 : 0;
  int topk = idx_topk != 0 ? 1 : 0;
  void *moe_params[] = {const_cast<m3moe::MoeArgsMx *>(moe), &trigger,
                        const_cast<m3ia::MegaArgs *>(ix), &topk};
  // kNvfp4 from the plan's routed-expert format; kAux = rank 0, the call's last layer or an index
  // TOPK job (aux = false states: attention rank, not the call's last layer, no TOPK job).
  const bool aux = idx_topk != 0 || chain_out == 0 || moe->rank == 0;
  const void *kernel =
      moe->nvfp4 != 0
          ? (aux ? (const void *)&moe_q8<true, true> : (const void *)&moe_q8<true, false>)
          : (aux ? (const void *)&moe_q8<false, true> : (const void *)&moe_q8<false, false>);
  return int(cudaLaunchKernelExC(&cfg, kernel, moe_params));
}

size_t iamoe_q8_attn_qk_pages_bytes(int heads) {
  return size_t((heads + 1) * m3ia::kD / m3ia::kQkRowsPerPage) * m3ia::kProjPages *
         m3ia::kQkPageBytes;
}
size_t iamoe_q8_attn_wo_pages_bytes(int heads) {
  return size_t(m3ia::kOprojCtas) * m3ia::kOprojTilesPerCta * m3ia::oproj_page_bytes(heads);
}
size_t iamoe_q8_indexer_pages_bytes() {
  return size_t(m3ia::idx::kProjCtas) * m3ia::kProjPages * m3ia::kIdxProjPageBytes;
}
size_t iamoe_q8_ia_args_bytes() { return sizeof(m3ia::MegaArgs); }
size_t iamoe_q8_moe_args_bytes() { return sizeof(m3moe::MoeArgsMx); }
size_t iamoe_q8_moe_router_pages_bytes() { return m3moe::kRouterPagesBytes; }
size_t iamoe_q8_moe_gu_pages_bytes() { return size_t(m3moe::kExpertSlots) * m3moe::kGuExpertBytes; }
size_t iamoe_q8_moe_down_pages_bytes() {
  return size_t(m3moe::kExpertSlots) * m3moe::kDownExpertBytes;
}

size_t iamoe_q8_moe_gu_pages4_bytes() { return size_t(m3moe::kExperts) * m3moe::kGuExpert4Bytes; }
size_t iamoe_q8_moe_down_pages4_bytes() {
  return size_t(m3moe::kExperts) * m3moe::kDownExpert4Bytes;
}
size_t iamoe_q8_moe_shared_gu_bytes() { return m3moe::kGuExpertBytes; }
size_t iamoe_q8_moe_shared_down_bytes() { return m3moe::kDownExpertBytes; }
// NVFP4 routed experts 0..383: gate_up [384][640][3584], scales [384][640][448];
// down [384][7168][160], scales [384][7168][20].
int iamoe_q8_moe_pack_gu4(const void *payload, const void *scales, void *gu_pages,
                          cudaStream_t stream) {
  using namespace m3moe;
  for (int e = 0; e < kExperts; ++e) {
    const int rc = m3moe_pack_nvfp4_gu_pages(
        static_cast<const uint8_t *>(payload) + size_t(e) * kRoutedGateUpRows * (kH / 2),
        static_cast<const uint8_t *>(scales) + size_t(e) * kRoutedGateUpRows * kG16,
        static_cast<uint8_t *>(gu_pages) + size_t(e) * kGuExpert4Bytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
// The down pages of each expert go out in this rank's Down page order, down_spread_page(g, rank, k)
// (the other owners' pages first, the rank's own block last), so a buffer packed for one rank
// serves that rank only; the packer rejects a rank outside 0..15.
int iamoe_q8_moe_pack_down4(const void *payload, const void *scales, int rank, void *down_pages,
                            cudaStream_t stream) {
  using namespace m3moe;
  for (int e = 0; e < kExperts; ++e) {
    const int rc = m3moe_pack_nvfp4_down_pages(
        static_cast<const uint8_t *>(payload) + size_t(e) * kH * (kRoutedF / 2),
        static_cast<const uint8_t *>(scales) + size_t(e) * kH * kRoutedFBlocks, rank,
        static_cast<uint8_t *>(down_pages) + size_t(e) * kDownExpert4Bytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
// The shared expert's MXFP8 pages into a one-slot buffer (packer modes 1 / 0).
int iamoe_q8_moe_pack_shared(const void *gu, const void *gu_scales, const void *down,
                             const void *down_scales, void *sh_gu, void *sh_down,
                             cudaStream_t stream) {
  using namespace m3moe;
  int rc = m3moe_pack_mxfp8_pages(gu, gu_scales, kRoutedGateUpRows, kH, 16, kGuPageK,
                                  kSharedGuPackMode, sh_gu, stream);
  if (!rc)
    rc = m3moe_pack_mxfp8_pages(down, down_scales, kH, kRoutedF, kDownRowsPerPage, kRoutedF,
                                kSharedDownPackMode, sh_down, stream);
  return rc;
}

int iamoe_q8_moe_pack_router(const void *router_bf16, void *router_pages, cudaStream_t stream) {
  return m3moe_pack_bf16_pages(router_bf16, m3moe::kExperts, m3moe::kH, m3moe::kRouterPageK,
                               router_pages, stream);
}

int iamoe_q8_moe_pack_gu(const void *payload, const void *scales, int n, int slot0, void *gu_pages,
                         cudaStream_t stream) {
  using namespace m3moe;
  for (int i = 0; i < n; ++i) {
    const int mode = slot0 + i < kSharedSlot ? kRoutedGuPackMode : kSharedGuPackMode;
    const int rc = m3moe_pack_mxfp8_pages(
        static_cast<const uint8_t *>(payload) + size_t(i) * kRoutedGateUpRows * kH,
        static_cast<const uint8_t *>(scales) + size_t(i) * kRoutedGateUpRows * kG,
        kRoutedGateUpRows, kH, 16, kGuPageK, mode,
        static_cast<uint8_t *>(gu_pages) + size_t(slot0 + i) * kGuExpertBytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}

int iamoe_q8_moe_pack_down(const void *payload, const void *scales, int n, int slot0,
                           void *down_pages, cudaStream_t stream) {
  using namespace m3moe;
  for (int i = 0; i < n; ++i) {
    const int mode = slot0 + i < kSharedSlot ? kRoutedDownPackMode : kSharedDownPackMode;
    const int rc = m3moe_pack_mxfp8_pages(
        static_cast<const uint8_t *>(payload) + size_t(i) * kH * kRoutedF,
        static_cast<const uint8_t *>(scales) + size_t(i) * kH * kRoutedFGroups, kH, kRoutedF,
        kDownRowsPerPage, kRoutedF, mode,
        static_cast<uint8_t *>(down_pages) + size_t(slot0 + i) * kDownExpertBytes, stream);
    if (rc)
      return rc;
  }
  return 0;
}
}
