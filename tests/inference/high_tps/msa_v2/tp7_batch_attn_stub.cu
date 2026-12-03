// Rank0 stand-in of the single-layer checks of the multi-request TP7 attention kernel (ranks 1..7).
// In one layer call it does what rank0's index kernel does for the attention ranks (ia_m3_abi.h,
// "Epochs and use counts" and "Selection records, ACK and publication"; indexer_batch_body.cuh,
// indexer_batch_topk.cuh topk_publish, indexer_batch_owner.cuh), with the selection given by the
// host instead of computed.
// - entry: every CTA advances its slot epoch and its use count of B in rank0's main IA arena and
//   copies both into the MoE arena (the receive call's words), and takes the publication tag pub
//   from the ticket on rank0's control page (the compute call's words); pub equals the slot epoch
//   when the stand-in is the only user of the slot (counted into the status words otherwise).
// - publish: CTA c takes tokens c, c + 148, ...; once the ACK of every attention rank p equals
//   pub - 1 (the slot's previous selection has been read), the token's 23 records (host words 0..2,
//   tag pub) go into rank p's main IA arena at selrec_off(tok, rec), one 16-B system-scope store
//   each.
// - residual: a warp task per (token, half): BF16(x + residual) into residual_out, then one release
//   arrival on each X-ready replica line of set B (2 N per call: rank0's part of what the MoE
//   kernel waits for).
// - owner: a warp task per (token, 64-row chunk) of rank0's 896 rows: the seven sources' RS records
//   of the slot epoch summed in source order in FP32 from +0, one BF16 rounding, the rows into
//   attn_out and the chunk's two 32-row groups as AG records (tag = slot epoch, bank epoch & 1)
//   into every rank's inbox2.
// - exit: one panel-barrier arrival per CTA on rank0's control page.
// The publish phase of a CTA precedes its other tasks and waits only for the previous call's ACKs,
// the owner tasks wait only for the other ranks' records: no wait depends on another CTA of this
// grid. Test-only; not part of the module's kernels.
#include "tp7_batch_attn_stub.h"

#include "ia_m3_abi.h"
#include "moe_m3_abi.h"
#include "slot_layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace tp7b_attn_stub {
namespace {

namespace ar = m3ia::arena;
namespace sl = m3batch::slot;

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kH = m3ia::kH;
constexpr int kRecs = m3ia::kAttnRsRecPerTok; // 11 RS records of a 64-row chunk
constexpr int kElems = m3ia::kAttnRsRecElems; // 6 rows per record
constexpr int kGroupHalfs = 36;               // one AG group stream: 32 rows + 4 zero halfs
constexpr int kSelRecs = ar::kSelRecPerTok;   // 23
static_assert(kWorld == m3ia::kWorld && kRecs == 11 && kElems == 6 && m3ia::kAgRecPerGroup == 6 &&
                  m3ia::kAgGroupStreamBytes == 2 * kGroupHalfs && m3ia::kOwnerChunks == 14 &&
                  m3ia::kOwnerRows == 896,
              "owner geometry: 14 chunks of 64 rows, 11 records of 6 rows, AG groups of 6 records");
static_assert(m3ia::kGrid == 148 && kWorld == 8, "one CTA per SM of a B300, eight ranks");

__device__ __forceinline__ uint32_t ld_relaxed_gpu(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void st_relaxed_gpu(uint32_t *p, uint32_t v) {
  asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ uint32_t ld_acquire_sys(const uint32_t *p) {
  uint32_t v;
  asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ void red_release_gpu_add(uint32_t *p, uint32_t v) {
  asm volatile("red.release.gpu.global.add.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
}
__device__ __forceinline__ void fence_acq_rel_gpu() {
  asm volatile("fence.acq_rel.gpu;" ::: "memory");
}
// 16-B single-copy-atomic record store / load at system scope (the records cross the NVLink
// mappings).
__device__ __forceinline__ void st_rec(void *a, uint32_t w0, uint32_t w1, uint32_t w2,
                                       uint32_t w3) {
  const uint64_t lo = uint64_t(w0) | (uint64_t(w1) << 32), hi = uint64_t(w2) | (uint64_t(w3) << 32);
  asm volatile(
      "{\n\t.reg .b128 r;\n\tmov.b128 r, {%1, %2};\n\tst.relaxed.sys.global.b128 [%0], r;\n\t}" ::
          "l"(a),
      "l"(lo), "l"(hi)
      : "memory");
}
__device__ __forceinline__ void ld_rec(const void *a, uint64_t &lo, uint64_t &hi) {
  asm volatile(
      "{\n\t.reg .b128 r;\n\tld.relaxed.sys.global.b128 r, [%2];\n\tmov.b128 {%0, %1}, r;\n\t}"
      : "=l"(lo), "=l"(hi)
      : "l"(a)
      : "memory");
}
__device__ __forceinline__ float bf16_lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }
__device__ __forceinline__ uint16_t bf16_bits(float f) {
  return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
__device__ __forceinline__ uint32_t bf16x2_add(uint32_t x, uint32_t r) {
  return uint32_t(bf16_bits(__fadd_rn(bf16_lo(x), bf16_lo(r)))) |
         (uint32_t(bf16_bits(__fadd_rn(bf16_hi(x), bf16_hi(r)))) << 16);
}

__device__ __forceinline__ uint32_t *x_ready_word(uint8_t *ia_main, int B, int r) {
  return reinterpret_cast<uint32_t *>(ia_main + ar::counter_set_off(B) +
                                      size_t(m3ia::x_ready_line(r)) * ar::kCounterLine);
}

// One warp: half `half` of token tok's X row, then its arrivals.
__device__ __forceinline__ void residual_half(const StubArgs &a, int B, int tok, int half,
                                              int lane) {
  constexpr int kHalfVecs = kH / 2 / 8; // uint4 = 8 BF16
  const size_t row = size_t(tok) * kH + size_t(half) * (kH / 2);
  const uint4 *x = reinterpret_cast<const uint4 *>(a.x + row);
  const uint4 *r = reinterpret_cast<const uint4 *>(a.residual + row);
  uint4 *out = reinterpret_cast<uint4 *>(a.residual_out + row);
#pragma unroll 1
  for (int v = lane; v < kHalfVecs; v += 32) {
    const uint4 xv = __ldcg(x + v), rv = __ldcg(r + v);
    out[v] = make_uint4(bf16x2_add(xv.x, rv.x), bf16x2_add(xv.y, rv.y), bf16x2_add(xv.z, rv.z),
                        bf16x2_add(xv.w, rv.w));
  }
  __syncwarp();
  if (lane == 0) {
    fence_acq_rel_gpu();
#pragma unroll
    for (int i = 0; i < m3ia::kCntReps; ++i)
      red_release_gpu_add(x_ready_word(a.ia_main[0], B, i), 1u);
  }
  __syncwarp();
}

// One warp: OWNER item (tok, chunk cp) of rank0's rows; stream = the warp's 2 x 36 halfs.
__device__ __forceinline__ void owner_item(const StubArgs &a, uint32_t epoch, int tok, int cp,
                                           int lane, uint16_t *stream) {
  if (lane < kRecs) {
    uint32_t w[kWorld - 1][3];
    uint32_t pending = 0u;
#pragma unroll
    for (int s = 1; s < kWorld; ++s) {
      uint64_t lo, hi;
      ld_rec(a.ia_main[0] + ar::inbox1_off(epoch, s, cp, tok, lane), lo, hi);
      w[s - 1][0] = uint32_t(lo);
      w[s - 1][1] = uint32_t(lo >> 32);
      w[s - 1][2] = uint32_t(hi);
      pending |= uint32_t(uint32_t(hi >> 32) != epoch) << (s - 1);
    }
#pragma unroll 1
    while (pending != 0u) {
      __nanosleep(64);
#pragma unroll
      for (int s = 1; s < kWorld; ++s)
        if ((pending >> (s - 1)) & 1u) {
          uint64_t lo, hi;
          ld_rec(a.ia_main[0] + ar::inbox1_off(epoch, s, cp, tok, lane), lo, hi);
          w[s - 1][0] = uint32_t(lo);
          w[s - 1][1] = uint32_t(lo >> 32);
          w[s - 1][2] = uint32_t(hi);
          if (uint32_t(hi >> 32) == epoch)
            pending &= ~(1u << (s - 1));
        }
    }
    uint16_t out[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      float acc = 0.f; // source 0 (rank0, no attention heads) adds +0
#pragma unroll
      for (int s = 1; s < kWorld; ++s) {
        const uint32_t word = w[s - 1][e >> 1];
        acc = __fadd_rn(acc, (e & 1) ? bf16_hi(word) : bf16_lo(word));
      }
      out[e] = bf16_bits(acc);
    }
    uint16_t *dst = a.attn_out + size_t(tok) * kH + size_t(cp) * 64 + size_t(kElems) * lane;
#pragma unroll
    for (int e = 0; e < kElems; e += 2)
      if (kElems * lane + e < 64)
        *reinterpret_cast<uint32_t *>(dst + e) = uint32_t(out[e]) | (uint32_t(out[e + 1]) << 16);
#pragma unroll
    for (int e = 0; e < kElems; ++e) {
      const int r = kElems * lane + e;
      if (r < 64)
        stream[(r >> 5) * kGroupHalfs + (r & 31)] = out[e];
    }
  }
  if (lane < 2 * (kGroupHalfs - 32))
    stream[(lane >> 2) * kGroupHalfs + 32 + (lane & 3)] = 0;
  __syncwarp();
  constexpr int kAgRecs = 2 * kWorld * m3ia::kAgRecPerGroup; // two groups to eight ranks
#pragma unroll 1
  for (int i = lane; i < kAgRecs; i += 32) {
    const int grp = i / (kWorld * m3ia::kAgRecPerGroup), j = i % (kWorld * m3ia::kAgRecPerGroup);
    const int peer = j / m3ia::kAgRecPerGroup, part = j % m3ia::kAgRecPerGroup;
    const uint16_t *h = stream + grp * kGroupHalfs + part * kElems;
    st_rec(a.ia_main[peer] +
               ar::inbox2_off(epoch, 0, tok, (2 * cp + grp) * m3ia::kAgRecPerGroup + part),
           uint32_t(h[0]) | (uint32_t(h[1]) << 16), uint32_t(h[2]) | (uint32_t(h[3]) << 16),
           uint32_t(h[4]) | (uint32_t(h[5]) << 16), epoch);
  }
  __syncwarp();
}

__global__ void __launch_bounds__(kThreads) stub_kernel(const StubArgs a) {
  __shared__ uint32_t s_epoch, s_pub;
  __shared__ int s_n, s_b;
  __shared__ uint16_t s_stream[kWarps][2 * kGroupHalfs];
  const int cta = int(blockIdx.x), tid = int(threadIdx.x), warp = tid >> 5, lane = tid & 31;
  if (tid == 0) {
    const auto *words = static_cast<const int32_t *>(a.requests);
    const int n = __ldcg(words + m3batch::kWordNTokens),
              b = __ldcg(words + m3batch::kWordNRequests);
    m3batch::check_table_shape(n, b);
    uint32_t *ep = reinterpret_cast<uint32_t *>(a.ia_main[0] + ar::kEpochAttn) + cta;
    uint32_t *up = reinterpret_cast<uint32_t *>(a.ia_main[0] + ar::epoch_b_off(b)) + cta;
    const uint32_t e = ld_relaxed_gpu(ep) + 1u, u = ld_relaxed_gpu(up) + 1u;
    st_relaxed_gpu(ep, e);
    st_relaxed_gpu(up, u);
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(a.moe_arena + m3moe::arena::epoch_b_off(b)) + cta,
                   u);
    st_relaxed_gpu(reinterpret_cast<uint32_t *>(a.moe_arena + m3moe::arena::kEpochMoe) + cta, e);
    const uint32_t pub = (a.work & kPublish)
                             ? m3ia::publication_of_ticket(atomicAdd(
                                   reinterpret_cast<uint32_t *>(a.control + sl::kPubTicket), 1u))
                             : e;
    if (pub != e)
      atomicAdd(a.status + kStatusPubMismatch, 1u);
    if (cta == 0) {
      a.status[kStatusEpoch] = e;
      a.status[kStatusPub] = pub;
      atomicAdd(a.status + kStatusCalls, 1u);
    }
    s_epoch = e;
    s_pub = pub;
    s_n = n;
    s_b = b;
  }
  __syncthreads();
  const int n = s_n, B = s_b;
  const uint32_t epoch = s_epoch, pub = s_pub;
  // publish (the CTA's tokens), behind the previous call's ACKs
  if ((a.work & kPublish) && cta < n) {
    if (tid < kWorld - 1) {
      const uint32_t *ack = reinterpret_cast<const uint32_t *>(a.control + sl::ack_off(tid + 1));
#pragma unroll 1
      while (!m3ia::publish_allowed(ld_acquire_sys(ack), pub))
        __nanosleep(128);
    }
    __syncthreads();
#pragma unroll 1
    for (int tok = cta; tok < n; tok += int(gridDim.x))
#pragma unroll 1
      for (int i = tid; i < (kWorld - 1) * kSelRecs; i += kThreads) {
        const int peer = 1 + i / kSelRecs, rec = i % kSelRecs;
        const uint32_t *w = a.sel_words + (size_t(tok) * kSelRecs + rec) * 3;
        st_rec(a.ia_main[peer] + ar::selrec_off(tok, rec), __ldcg(w), __ldcg(w + 1), __ldcg(w + 2),
               pub);
      }
  }
  // warp tasks: the residual half rows, then the owner items
  const int resid = (a.work & kResidual) ? 2 * n : 0,
            items = (a.work & kOwner) ? m3ia::kOwnerChunks * n : 0;
  const int nw = int(gridDim.x) * kWarps;
#pragma unroll 1
  for (int task = cta * kWarps + warp; task < resid + items; task += nw) {
    if (task < resid) {
      residual_half(a, B, task >> 1, task & 1, lane);
    } else {
      const int k = task - resid;
      owner_item(a, epoch, k / m3ia::kOwnerChunks, k % m3ia::kOwnerChunks, lane, s_stream[warp]);
    }
  }
  __syncthreads();
  if (tid == 0)
    atomicAdd(reinterpret_cast<uint32_t *>(a.control + sl::kPanelBarrier), 1u);
}

} // namespace
} // namespace tp7b_attn_stub

extern "C" int tp7b_attn_stub_launch(const tp7b_attn_stub::StubArgs *args, void *stream) {
  using namespace tp7b_attn_stub;
  if (args == nullptr || args->requests == nullptr || args->control == nullptr ||
      args->moe_arena == nullptr || args->status == nullptr || (args->work & ~kAllWork) != 0)
    return int(cudaErrorInvalidValue);
  for (int p = 0; p < kWorld; ++p)
    if (args->ia_main[p] == nullptr)
      return int(cudaErrorInvalidValue);
  if (((args->work & kPublish) && args->sel_words == nullptr) ||
      ((args->work & kOwner) && args->attn_out == nullptr) ||
      ((args->work & kResidual) &&
       (args->x == nullptr || args->residual == nullptr || args->residual_out == nullptr)))
    return int(cudaErrorInvalidValue);
  stub_kernel<<<m3ia::kGrid, kThreads, 0, static_cast<cudaStream_t>(stream)>>>(*args);
  return int(cudaGetLastError());
}
