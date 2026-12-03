// One physical indexer GPU. The arithmetic is the validated M3 long-context path.
// Its private reference arena has no remote peers; this bridge is the only
// selection-publication and attention-result communication path.
#include "ia_m3_collective.cuh"
#include "indexer_body.cuh"
#include "indexer_bridge.h"
#include "moe_m3_abi.h"

namespace {

__device__ __forceinline__ void rendezvous(uint32_t *counter, uint32_t epoch) {
  __threadfence();
  __syncthreads();
  if (threadIdx.x == 0) {
    atomicAdd(counter, 1u);
    while (m3ia::ld_relaxed_gpu(counter) != uint32_t(m3idx::kGrid) * epoch)
      __nanosleep(32);
    m3ia::fence_acquire_gpu();
  }
  __syncthreads();
}

__device__ __forceinline__ void publish_selection(const IndexerBridgeArgs &a, int token,
                                                  uint32_t epoch, uint8_t *scratch) {
  const int tid = threadIdx.x;
  auto *keys = reinterpret_cast<uint32_t *>(scratch);
  auto *counts = keys + 128;
  auto *slots = reinterpret_cast<uint16_t *>(counts + 8);
  const int *ids = reinterpret_cast<const int *>(a.index.peers[0] + m3idx::arena::kIdxIds) +
                   token * m3idx::kTopK;
  const int count = min(m3idx::kTopK, (m3idx::past_of(a.index) + token + 16) / 16);
  // The token's ids (this rank's arena, complete behind the caller's index wait) load while the
  // seven peers' ACKs of the previous use of the slot are polled.
  const int id = tid < count ? ids[tid] : -1;
  if (tid < 7) {
    uint32_t previous;
    do {
      asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                   : "=r"(previous)
                   : "l"(a.acks + tid + 1)
                   : "memory");
    } while (previous != epoch - 1u);
  }
  if (tid < 128)
    keys[tid] = id >= 0 ? (uint32_t(id & 7) << 24) | uint32_t(id >> 3) : 0xffffffffu;
  if (tid < 8)
    counts[tid] = 0;
  if (tid < 132)
    slots[tid] = 0;
  __syncthreads();
  // Stable rank sort of the 128 (owner, slot) keys: key i lands at the number of keys below it
  // plus the equal keys before it, its position in the ascending order (the order the former
  // bitonic network produced; the 0xffffffff pads rank behind every valid key).
  if (tid < count) {
    const uint32_t key = keys[tid];
    const uint4 *k4 = reinterpret_cast<const uint4 *>(keys);
    int rank = 0;
#pragma unroll 8
    for (int j4 = 0; j4 < 32; ++j4) {
      const uint4 v = k4[j4];
      const int j = 4 * j4;
      rank += int(v.x < key || (v.x == key && j < tid));
      rank += int(v.y < key || (v.y == key && j + 1 < tid));
      rank += int(v.z < key || (v.z == key && j + 2 < tid));
      rank += int(v.w < key || (v.w == key && j + 3 < tid));
    }
    if (key != 0xffffffffu) {
      atomicAdd(counts + (key >> 24), 1u);
      slots[rank] = uint16_t(key & 0x00ffffffu);
    }
  }
  __syncthreads();
  // Epoch-tagged 16-byte records: every attention rank polls each record's epoch word, so no
  // system fence or separate ready word follows the stores.
  if (tid < m3ia::arena::kSelRecPerTok) {
    uint32_t w0, w1, w2;
    if (tid == 0) {
      w0 = counts[0] | (counts[1] << 8) | (counts[2] << 16) | (counts[3] << 24);
      w1 = counts[4] | (counts[5] << 8) | (counts[6] << 16) | (counts[7] << 24);
      const uint32_t blocks = uint32_t((m3idx::past_of(a.index) + token + 16) / 16);
      w2 = uint32_t(count) | (blocks << 8);
    } else {
      const auto *words = reinterpret_cast<const uint32_t *>(slots + 6 * (tid - 1));
      w0 = words[0];
      w1 = words[1];
      w2 = words[2];
    }
    for (int peer = 1; peer < m3ia::kWorld; ++peer)
      m3ia::st_rec(a.selection_peers[peer] +
                       (size_t(token) * m3ia::arena::kSelRecPerTok + tid) * 16,
                   w0, w1, w2, epoch);
  }
}

// Owner tasks of a decoupled launch: CTAs kOwnerCta0 .. kOwnerCta0 + 55 (the publishers 0..7 wait
// for the whole index; the TOPK CTAs 116..147 finish it last).
constexpr int kOwnerCta0 = m3ia::kQ;
constexpr int kOwnerPairCtas = (m3ia::kQ * m3ia::kOwnerChunks + 1) / 2;
// Attention residual rows of a decoupled launch: sixteen slices on the CTAs without an index PROJ
// part (136..147, idle until the index scores), each slice's XqAttnReady arrival right behind its
// own stores (the MoE gate counts sixteen arrivals per call).
constexpr int kResidSlices = 16;
constexpr int kResidCta0 = m3idx::kIdxProjCtas;
constexpr int kResidCtas = m3idx::kGrid - kResidCta0;
constexpr int kResidSliceElems = m3ia::kQ * m3ia::kH / kResidSlices;
static_assert(kOwnerCta0 + kOwnerPairCtas <= 116 && kOwnerPairCtas == 56,
              "owner CTAs below the TOPK CTAs and above the publishers");
static_assert(kResidCtas == 12 && kResidSlices <= 2 * kResidCtas &&
                  kResidSliceElems * kResidSlices == m3ia::kQ * m3ia::kH,
              "residual slices: at most two per CTA without an index PROJ part");

// The rank0 consumer forms the current attention residual directly from the
// preceding MoE's records (the first layer: from x); no materialized hidden
// tensor is read. It writes one half row of attn_residual_out.
__device__ __forceinline__ void store_residual_slice(const m3ia::MegaArgs &a, int slice,
                                                     uint32_t input_epoch) {
  const int tid = threadIdx.x;
  const int token = slice / 2;
  static_assert(kResidSliceElems == m3ia::kH / 2 && kResidSliceElems % 8 == 0,
                "one residual slice is half of a token row");
  if (a.moe_ag != nullptr && tid == 0)
    m3ia::moe_input::wait_residual(a.moe_ag, token, input_epoch);
  __syncthreads();
  m3ia::fence_acquire_gpu();
  for (int i = slice * kResidSliceElems + tid * 8; i < (slice + 1) * kResidSliceElems;
       i += blockDim.x * 8) {
    const uint4 x = a.moe_ag != nullptr
                        ? m3ia::moe_input::hidden8(a.moe_ag, input_epoch, token, i % m3ia::kH)
                        : *reinterpret_cast<const uint4 *>(a.x + i);
    const uint4 r = *reinterpret_cast<const uint4 *>(a.residual + i);
    const uint32_t xv[4] = {x.x, x.y, x.z, x.w}, rv[4] = {r.x, r.y, r.z, r.w};
    uint32_t sum[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
      sum[j] = m3ia::pack_bf16x2(__fadd_rn(m3ia::bf16_lo(xv[j]), m3ia::bf16_lo(rv[j])),
                                 __fadd_rn(m3ia::bf16_hi(xv[j]), m3ia::bf16_hi(rv[j])));
    *reinterpret_cast<uint4 *>(a.attn_residual_out + i) =
        make_uint4(sum[0], sum[1], sum[2], sum[3]);
  }
}

template <bool Extended, bool Single, bool Half, bool Quarter>
__global__ __launch_bounds__(384, 1) void indexer_tp1(const __grid_constant__ IndexerBridgeArgs a) {
  extern __shared__ __align__(128) uint8_t dyn[];
  const int cta = blockIdx.x, tid = threadIdx.x;
  if (cta == 0 && tid == 0)
    m3ia::check_single_request(a.owner);
  uint8_t *main = a.owner.peers[0];
  const bool compute = (a.work & kIndexWork) != 0;
  const bool receive = (a.work & kOwnerWork) != 0;
  const uint32_t input_epoch =
      a.owner.moe_ag != nullptr ? m3ia::moe_input::epoch(a.owner.moe_ag, cta) : 0u;
  // Decoupled form (an index launch on a lookahead carrier that also collects the attention
  // result): the bridge stores the residual rows itself, so the owner tasks and the XqAttnReady
  // release need no grid rendezvous behind the index; only the selection publishers wait for every
  // CTA's index work. A non-lookahead index NORM stores the residual on its 64 NORM CTAs,
  // so publication requires a grid rendezvous.
  const bool split = compute && receive && a.index.idx_lookahead != 0;
  if (compute && cta == 0 && tid == 0)
    atomicAdd(a.publication_epoch, 1u);
  if (receive && tid == 0) {
    auto *e = reinterpret_cast<uint32_t *>(main + m3ia::arena::kEpochAttn) + cta;
    const uint32_t next = m3ia::ld_relaxed_gpu(e) + 1u;
    m3ia::st_relaxed_gpu(e, next);
    m3ia::st_relaxed_gpu(reinterpret_cast<uint32_t *>(main + m3ia::arena::epoch_b_off(1)) + cta,
                         next);
    m3ia::st_relaxed_gpu(
        reinterpret_cast<uint32_t *>(a.owner.moe_arena + m3moe::arena::kEpochMoe) + cta, next);
    m3ia::st_relaxed_gpu(
        reinterpret_cast<uint32_t *>(a.owner.moe_arena + m3moe::arena::epoch_b_off(1)) + cta, next);
  }
  if (receive && !(compute && a.index.idx_lookahead == 0)) {
    if (split) {
#pragma unroll 1
      for (int sl = cta - kResidCta0; sl >= 0 && sl < kResidSlices; sl += kResidCtas) {
        store_residual_slice(a.owner, sl, input_epoch);
        // this slice of the rows is stored: one of the call's sixteen releases
        __syncthreads();
        m3ia::rep_arrive(main, m3ia::kCntXqAttnReady, tid);
      }
    } else {
      if (cta < kResidSlices)
        store_residual_slice(a.owner, cta, input_epoch);
    }
  }
  if (compute) {
    // The index inputs can belong to the next layer. Its lookahead carrier is
    // complete before this launch, independently of the current attention owner.
    m3idx::indexer_body<Extended, Single, Half, Quarter>(
        a.index, a.index, m3idx::kIaHasIdx | (split ? m3idx::kIaEarlyTrigger : 0), dyn);
    __syncthreads();
    const uint32_t index_epoch = m3idx::ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(a.index.peers[0] + m3idx::arena::kEpochAttn) + cta);
    if (split) {
      // every CTA's index work arrives (the barrier, then one cumulative fence by the arriving
      // thread); the eight publishers wait for all of it
      __syncthreads();
      if (tid == 0) {
        __threadfence();
        atomicAdd(a.completion, 1u);
      }
      if (cta < m3ia::kQ) {
        if (tid == 0) {
          while (m3ia::ld_relaxed_gpu(a.completion) != uint32_t(m3idx::kGrid) * index_epoch)
            __nanosleep(32);
          m3ia::fence_acquire_gpu();
        }
        __syncthreads();
        const uint32_t publication = m3ia::ld_relaxed_gpu(a.publication_epoch);
        publish_selection(a, cta, publication, dyn);
      }
    } else {
      rendezvous(a.completion, index_epoch);
      const uint32_t publication = m3ia::ld_relaxed_gpu(a.publication_epoch);
      if (cta < m3ia::kQ)
        publish_selection(a, cta, publication, dyn);
    }
  }
  if (receive) {
    __syncthreads();
    const uint32_t owner_epoch = m3ia::ld_relaxed_gpu(
        reinterpret_cast<const uint32_t *>(main + m3ia::arena::kEpochAttn) + cta);
    // Index work already rendezvoused every CTA after the residual stores (or, decoupled, each
    // of the sixteen releasing CTAs stored its own sixteenth of the rows above).
    // The final owner-only launch needs its own rendezvous before publication.
    if (!compute)
      rendezvous(a.owner.panel_barrier, owner_epoch);
    else {
      // Keep this slot's owner-only target in step even when the index work
      // provided the rendezvous. No peer reads this rank0-local counter.
      if (tid == 0)
        atomicAdd(a.owner.panel_barrier, 1u);
    }
    if (!split && cta < 16)
      m3ia::rep_arrive(main, m3ia::kCntXqAttnReady, tid);
    const int oc = split ? cta - kOwnerCta0 : cta;
    if (oc >= 0 && oc < kOwnerPairCtas && tid >= m3ia::kConsumerThreads) {
      const int i0 = oc, i1 = oc + kOwnerPairCtas;
      const int t0 = i0 / m3ia::kOwnerChunks, c0 = i0 % m3ia::kOwnerChunks;
      const int t1 = i1 / m3ia::kOwnerChunks, c1 = i1 % m3ia::kOwnerChunks;
      // dry pass first (instruction fetch only, no global store), then the real pass, as the
      // attention ranks' OWNER groups do
#pragma unroll 1
      for (int pass = 0; pass < 2; ++pass)
        m3ia::coll::owner_chunk_pair_producer(a.owner.result_peers, 0, owner_epoch, t0, c0, t1, c1,
                                              true, a.owner.attn_out, dyn,
                                              tid - m3ia::kConsumerThreads, pass == 0);
    }
  }
  // In particular, an owner-only invocation does not enter indexer_body's
  // waits. Every thread of a dependent grid establishes predecessor
  // completion before exit, so a grid never outlives its predecessor's wait.
  if ((a.work & kIndexChainIn) != 0)
    idx1_pdl_wait();
}

template <typename Kernel> int prepare(Kernel kernel) {
  const uint32_t bytes = m3idx::kDynamicSmemBytes;
  cudaError_t rc = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
  if (rc != cudaSuccess)
    return int(rc);
  int blocks = 0, sms = 0;
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks, kernel, 384, bytes);
  int device = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  return blocks * sms >= m3idx::kGrid ? 0 : -4;
}

} // namespace

extern "C" int tp1_indexer_init() {
  int rc = 0;
#define PREP(E, S, H, Q)                                                                           \
  if (!rc)                                                                                         \
  rc = prepare(indexer_tp1<E, S, H, Q>)
  PREP(false, false, false, false);
  PREP(true, false, false, false);
#undef PREP
  return rc;
}

extern "C" int tp1_indexer_launch(const IndexerBridgeArgs *args, cudaStream_t stream) {
  const bool extended = m3idx::idx_extended_rows(args->index);
  // A device past uses the generic entry, whose runtime quarter path and
  // long-context streaming selection handle every valid replay length.
  cudaLaunchAttribute attribute{};
  attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attribute.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t config{};
  config.gridDim = dim3(m3idx::kGrid);
  config.blockDim = dim3(384);
  config.dynamicSmemBytes = m3idx::kDynamicSmemBytes;
  config.stream = stream;
  config.attrs = &attribute;
  config.numAttrs = (args->work & kIndexChainIn) != 0 ? 1u : 0u;
  void *parameters[] = {const_cast<IndexerBridgeArgs *>(args)};
  const void *kernel = extended ? (const void *)&indexer_tp1<true, false, false, false>
                                : (const void *)&indexer_tp1<false, false, false, false>;
  return int(cudaLaunchKernelExC(&config, kernel, parameters));
}
