// Sparse-layer stack of the eight-token verify step on one node of eight GPUs (TP8 weights, the K
// and index caches sharded by 16-token block over the ranks): design.
//
// Work of one run(). Every planned layer is one IA kernel followed by one MoE kernel on every rank,
// and the layers follow each other in one stream; the launch sequence is the same on every rank.
// Each kernel is persistent: kGrid = 148 CTAs of 384 threads, one CTA per SM, eight consumer warps
// plus producer warps that stream plan-constant weight pages through an mbarrier ring. The IA
// kernel of layer n runs the attention half of layer n (NORM, PROJ of the rank's 16 query heads and
// the replicated K head, QKFIN with the Q all-gather, the ATTN items over the rank's share of the
// selected blocks, COMBINE of the token's split records from all ranks, OPROJ, OWNER) together with
// the index half of layer n + 1 (the block selection of that layer, published as selection records
// into its arena); the MoE kernel is the TP8 MoE half of layer n (ia_dcp8_attn.cuh,
// moe_kernel.cuh).
//
// Launch chain. The first kernel of a call is a plain launch; every later kernel is a programmatic
// dependent of its predecessor (cudaLaunchAttributeProgrammaticStreamSerialization); the last MoE
// kernel triggers nothing outside the call. The grid wait (griddepcontrol.wait) is not at entry: a
// kernel's code may run while its predecessor still runs, and before its own wait a thread may read
// only:
//   - epoch-tagged records of other kernels (single-copy-atomic 16-byte stores and loads, data and
//     tag in one record),
//   - rows published by a release (a counter or a stamp) after an acquire of that release,
//   - plan constants, per-step inputs written before the call (positions, rope, past) and the
//     layer's caches of earlier calls,
//   - records, counters and smem of its own grid.
// The IA kernel's consumers wait after OPROJ, the MoE kernel's consumers before their OWNER work
// (both read nothing else of the predecessor), and every consumer thread executes the wait before
// it exits. A CTA triggers the next launch (griddepcontrol.launch_dependents) as early as one of
// its threads has executed the wait: the IA kernel on its producer threads once their PROJ pages
// are issued, the MoE kernel on a producer thread at entry. So a kernel's predecessor-but-one has
// completed when it starts, no kernel ever waits on a later grid, and the next kernel's CTAs occupy
// the SMs this grid releases as its CTAs finish instead of waiting for the grid's last CTA: a
// kernel's first CTAs (its NORM roles) run tens of microseconds ahead of the rest, polling for the
// records they need.
//
// Index placement. Layer i of a call (the first layer is i = 0) with index lookahead reads its
// index input from the residual ring two layers back: for i >= 2 the row of the MoE of layer i - 2,
// final while the IA kernel of layer i - 1 runs, so that kernel computes the index of layer i
// (pipe[i]); for i < 2 a ring row of an earlier call, which the IA kernel of layer i - 1 (i = 1) or
// an index-only kernel at the head of the call (i = 0) computes from. A layer without lookahead
// (the served model's layers 0 and 1) reads its own attention input, available only after the
// predecessor MoE, so its index runs in an index-only kernel of its own just before its IA kernel.
// Hence
//   IA-idx(0) -> IA-rest(0) -> MoE(0) -> IA-idx(1) -> IA(1) = rest(1) + idx(2) -> MoE(1) -> ... ->
//   IA(66) = rest(66) + idx(67) -> MoE(66) -> IA(67) = rest(67) -> MoE(67)
// for the 68 served layers: 138 launches.
//
// Arenas and epochs. A rank's slab holds a pool of layer slots, each an IA arena and a MoE arena
// (zeroed at plan time); layer n of a call uses slot n mod the pool size (ia_moe_api.cpp), so a
// slot serves several layers of one call in turn. Both arenas of a slot carry the same per-CTA
// words, advanced exactly once per use by the kernel that runs idx(n) (IA(n - 1), or the index-only
// kernel at the head of a call): the epoch, which tags every record of that use so that a record of
// an earlier use never passes a tag check, and one use count per request count B (kEpochB), the
// multiplier of every counter target (the counters of an arena live in one set per B, so a target
// is the per-use arrival count times that B's use count, whatever request counts the slot's earlier
// uses had). Inboxes that alternate by use take the bank (epoch & 1); a bank is rewritten only at
// epoch + 2, after its readers have completed. Every reader takes the words of the arena it reads:
// the attention half of IA(n) and MoE(n) those of slot n, and IA(n) those of MoE(n - 1)'s arena for
// the packets, stamps and rows it decodes (MegaArgs::moe_ag); all of them were advanced by a kernel
// that completed before the reader started (the predecessor but one, or, under kIaEntryWait, the
// direct predecessor, whose completion the entry wait establishes: IA-rest(0) after IA-idx(0), and
// the IA kernel of a layer whose index ran in an index-only kernel).
//
// Pool size (write-after-read). The last reader of slot s at layer n is IA(n + 1) (the MoE arena's
// all-gather packets and NORM stamps; MoE(n) reads the IA arena's all-gather records and counter):
// IA(n + 1) is complete before IA(n + 3) starts (IA(n + 2)'s consumers wait on MoE(n + 1) before
// they exit, MoE(n + 1)'s consumers on IA(n + 1), and IA(n + 3) is launched after every MoE(n + 2)
// CTA passed its entry wait on IA(n + 2)). The first writer of slot s for its next use is idx(n +
// 4) in IA(n + 3) on this rank (its epoch words and index records), and on a peer rank its IA(n +
// 3) (Q-row and candidate records into this rank's slot), which starts after that peer's MoE(n + 2)
// saw this rank's IA(n + 2) all-gather records, so after this rank's IA(n + 1) completed: a pool of
// 4 reuses a slot only after its readers completed, with a whole layer of margin.
//
// Attention half, phase by phase (each hand-over is a set of epoch-tagged records unless stated
// otherwise):
//   - NORM (16 CTAs, token x two slices): decodes the predecessor MoE's all-gather packets of all 8
//     owners (its own slot included) and, after acquiring that MoE's NORM stamp, bulk-loads the
//     residual row; publishes the quantized x image through the XqAttnReady counter (16 arrivals
//     per call). The first IA kernel of a call reads x / residual from tensors.
//   - PROJ (136 CTAs, one 16-row tile pair of one head each): partial records into kQkPart.
//   - QKFIN: two CTAs per head, one per half of the eight tokens; q / k norm, RoPE, E4M3; the Q8
//     records go to the Q all-gather inbox of every rank, the K8 records stay local and the block
//     owner writes the K cache row.
//   - ATTN items (token, local split of 8 blocks, head group = rank): QK over the rank's blocks,
//     softmax with E4M3 P, PV; the split's BF16 output and lse go to the head group's rank's PV
//     inbox at the token's global split slot.
//   - COMBINE (token x own head): the lse merge of the token's global split slots; O records.
//   - OPROJ: o_proj tiles, reduce-scatter records to the owner ranks.
//   - OWNER: sums the 8 partials of its 896 rows and publishes the all-gather records into the 7
//     peers' inboxes and its own slot.
//
// MoE kernel, every rank (every rank holds the 640-wide slice [640 r, 640 r + 640) of every expert
// and owns the 896 hidden rows [896 r, 896 r + 896)):
//   - NORM (on the routed roles 0..7 of token 0, which hardware blocks 0..7 run so that they take
//     the SMs the IA kernel releases first) / router heads: decode the 8 owners' all-gather
//     records; the first loads of both inbox banks are issued before the CTA knows its epoch and
//     only the bank of (epoch & 1) is kept. The X rows are read after acquiring XqAttnReady. NORM
//     CTA t stores the residual_out row t from its registers and then releases its per-token NORM
//     stamp (CTA barrier, proxy fence, release); the next layers' readers of that row acquire the
//     stamp.
//   - Router, then route: top-4 of 384 experts with bias, identical on every rank.
//   - Routed experts: GATE_UP -> SwiGLU -> DOWN of each token's four experts on that token's 16
//     CTAs (MXFP8 pages on mma.sync, NVFP4 pages on tcgen05: two 80-channel slabs per CTA, Down
//     items of two pages over one K320 half of the slice), plus the shared expert (MXFP8, 20 CTAs
//     of four GU tiles and 8 Down CTAs). When all eight tokens of an MXFP8 layer select the same
//     experts, one expert copy serves every token; that layer's route record carries the flag as
//     epoch ^ bit 31.
//   - Reduce-scatter records into the owner ranks, then OWNER (two 64-row pages per CTA) sums the 8
//     ranks' partials in a fixed order.
//   - OWNER publishes the next layer's all-gather packets (the 7 peers and its own slot) and stores
//     hidden_states / output; the call's last layer runs TAIL on every rank.
//
// Lookahead source. With lookahead_source "attn" the ring slot ring[l % (D + 1)] receives layer l's
// attention residual. With "ffn" it receives the MoE residual_out Y_l (the residual before the MoE
// norm); layer l reads its residual from ring[(l - 1) % (D + 1)] and its index input from ring[(l -
// D) % (D + 1)]. The attention residual then goes to an internal scratch row, or to a capture row
// aux[k] when layer l - 1 is listed in aux_layers. The last layer's capture row is stored by its
// MoE kernel.
//
// Write-after-read. A ring slot is written again D + 1 layers later, after every reader of it has
// passed its wait. The own inbox slot of bank (epoch & 1) is rewritten only by the same kernel of
// call epoch + 2. A MoE NORM writes Y_l only after decoding all 8 owners' records of IA(l), which
// exist only after every IA NORM CTA has read its residual. Spin-waits target only CTAs of the same
// co-resident grid or records and stamps of grids issued earlier on the stream, which never wait on
// the waiting kernel.

#include "fused.cuh"

#include "ia_dcp8_attn.cuh"
#include "moe_kernel.cuh"

static_assert(m3ia::kGrid == m3moe::kGrid && m3ia::kBlock == m3moe::kBlock &&
                  m3ia::kBlock == kFusedThreads && m3ia::kConsumerWarps == m3moe::kConsumerWarps,
              "both kernels run the same persistent grid and warp roles");
static_assert(m3ia::kWorld == m3moe::kWorld && m3ia::kQ == m3moe::kQ && m3ia::kQ == 8,
              "one world size; one request of eight tokens per call");
static_assert(kIaEarlyCtas == (m3moe::kGrid - m3moe::moe::kIdleCtaBase) +
                                  m3moe::moe::kSharedGuCtas +
                                  m3moe::kQ * m3moe::moe::kTailCtaInToken,
              "early IA CTAs = MoE CTAs that exit at or before their launch trigger");
// The MoE kernel's view of the IA arena (m3moe::ia) is the IA kernel's layout; the XqAttnReady
// arrival count it waits for is the attention NORM CTA count of this instance.
static_assert(m3moe::ia::kAgNormCtas == m3ia::kQ * m3ia::proj::kNormAttnSlices &&
                  m3moe::ia::kCntReps == m3ia::kCntReps &&
                  m3moe::ia::cnt_rep(m3moe::ia::kCntXqAttnReady, 1) ==
                      m3ia::cnt_rep(m3ia::kCntXqAttnReady, 1) &&
                  m3moe::ia::cnt_rep(m3moe::ia::kCntXqAttnReady, 3) ==
                      m3ia::cnt_rep(m3ia::kCntXqAttnReady, 3) &&
                  m3moe::kQCap == m3ia::kTokensPerRequest,
              "the MoE kernel's view of the IA arena matches the IA layout");

namespace iamoe {

constexpr uint32_t kIaSmemBytes = m3ia::kDynamicSmemBytes;
constexpr uint32_t kMoeSmemBytes = m3moe::moe::kDynamicSmemBytes;

// IA kernel of every rank: the attention half of layer ir and / or the index half of layer ix
// (flags, kIa*). The instance's shape: the compile-time single-request shape (ia_shape.cuh).
using IaShape = m3ia::ShapeC<m3ia::kQ>;
__global__ __launch_bounds__(kFusedThreads,
                             1) void ia_q8_dcp8(const __grid_constant__ m3ia::MegaArgs ix,
                                                const __grid_constant__ m3ia::MegaArgs ir,
                                                int flags) {
  extern __shared__ __align__(128) uint8_t dyn[];
  m3ia::attn_dcp8_body<IaShape>(ix, ir, flags, dyn);
}

// MoE kernel of every rank, one instantiation per (routed-expert format, last layer). kNvfp4: the
// layer's routed experts are NVFP4 pages; otherwise MXFP8 pages (the uniform-route short cut exists
// in this format only). kLast is the instance of the call's last layer (chain_out == 0): the other
// owners' attention-output slices that norm_row stores into attn_out, the TAIL roles that assemble
// the complete hidden / output rows, no launch trigger. Every other layer of a call uses the plain
// instance, where those tests fold to false.
template <bool kNvfp4, bool kLast>
__global__ __launch_bounds__(kFusedThreads,
                             1) void moe_q8(const __grid_constant__ m3moe::MoeArgsMx moe,
                                            int chain_out) {
  extern __shared__ __align__(128) uint8_t dyn[];
  m3moe::moe_body<kNvfp4, kLast>(moe, dyn, chain_out);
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

} // namespace iamoe

extern "C" {

int iamoe_q8_init(int device) {
  int prev = -1;
  cudaGetDevice(&prev);
  if (prev != device && cudaSetDevice(device) != cudaSuccess)
    return -1;
  using namespace iamoe;
  // Every instantiation receives the dynamic-smem attribute and the co-residency check: the IA
  // kernel and the four MoE instances (format x last layer).
  int rc = set_smem(ia_q8_dcp8, kIaSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<false, false>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<false, true>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<true, false>, kMoeSmemBytes);
  rc = rc ? rc : set_smem(moe_q8<true, true>, kMoeSmemBytes);
  int sms = 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  if (!rc && !(co_resident(ia_q8_dcp8, kIaSmemBytes, sms) &&
               co_resident(moe_q8<false, false>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<false, true>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<true, false>, kMoeSmemBytes, sms) &&
               co_resident(moe_q8<true, true>, kMoeSmemBytes, sms)))
    rc = -4;
  if (prev != device)
    cudaSetDevice(prev);
  return rc;
}

// One IA launch: ix = the arguments of the layer whose index half runs (kIaHasIdx), ir = those of
// the layer whose attention half runs (kIaHasRest); chain_in != 0 makes the kernel the programmatic
// dependent of its predecessor. moe_ag: the predecessor MoE's arena (kIaChained: the attention NORM
// decodes its packets and acquires its stamps; the index half's NORM reads the same MoE's residual
// rows, and its hidden rows when the layer has no lookahead).
int iamoe_q8_launch_ia(const m3ia::MegaArgs *ix, const m3ia::MegaArgs *ir, int flags, int chain_in,
                       cudaStream_t stream, const uint8_t *moe_ag) {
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
  // The index half reads its projection pages and norms through the attention-half field names
  // (qk_pages, q_gamma, k_gamma): the first block becomes the index view of layer ix.
  m3ia::MegaArgs x = *ix, r = *ir;
  x.qk_pages = ix->idx_pages;
  x.q_gamma = ix->idx_q_gamma;
  x.k_gamma = ix->idx_k_gamma;
  x.moe_ag = moe_ag;
  r.moe_ag = moe_ag;
  int f = flags;
  void *params[] = {&x, &r, &f};
  return int(cudaLaunchKernelExC(&cfg, (const void *)&ia_q8_dcp8, params));
}

int iamoe_q8_launch_moe(const m3moe::MoeArgsMx *moe, int chain_out, cudaStream_t stream) {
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
  void *moe_params[] = {const_cast<m3moe::MoeArgsMx *>(moe), &trigger};
  // kNvfp4 from the plan's routed-expert format; kLast for the call's last layer.
  const bool last = chain_out == 0;
  const void *kernel =
      moe->nvfp4 != 0
          ? (last ? (const void *)&moe_q8<true, true> : (const void *)&moe_q8<true, false>)
          : (last ? (const void *)&moe_q8<false, true> : (const void *)&moe_q8<false, false>);
  return int(cudaLaunchKernelExC(&cfg, kernel, moe_params));
}

size_t iamoe_q8_attn_qk_pages_bytes() {
  return size_t(m3ia::attn::kQkHeads * m3ia::kD / m3ia::kQkRowsPerPage) * m3ia::kProjPages *
         m3ia::kQkPageBytes;
}
size_t iamoe_q8_attn_wo_pages_bytes() {
  return size_t(m3ia::kOprojCtas) * m3ia::kOprojTilesPerCta * 2 * m3ia::attn::kWoHalfPageBytes;
}
size_t iamoe_q8_idx_pages_bytes() {
  return size_t(m3ia::kIdxProjItemsLocal) * m3ia::kProjPages * m3ia::kIdxProjPageBytes;
}
}
