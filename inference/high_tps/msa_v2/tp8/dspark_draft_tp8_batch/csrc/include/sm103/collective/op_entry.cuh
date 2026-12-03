#pragma once

// Kernel entry and exit shared by the draft kernels: the request table and the barriers into shared
// memory, the generation, the tensor-memory allocation, the consumer context.

#include "collective/op_gemm.cuh"

namespace dspark_draft {
namespace {

struct Entry {
  uint8_t *smem;
  SmemMisc *misc;
};

// The call's request table into shared memory (loop 1: from the verify step's control words; loop
// 2: the launch arguments). `tid` is the thread's slot index (negative: no slot); the slot's table
// entry is loaded together with the request count.
__device__ __forceinline__ void load_requests(Args const &a, SmemMisc *misc, int tid, bool commit) {
  int B;
  if (a.loop == 1) {
    int rid = 0;
    if (tid >= 0 && tid < a.prep.requests)
      rid = a.prep.slots[tid];
    B = *a.prep.num_requests;
    B = B < 0 ? 0 : (B > a.prep.requests ? a.prep.requests : B);
    if (tid >= 0 && tid < B) {
      misc->rid[tid] = rid;
      misc->oslot[tid] = tid;
      misc->pos0[tid] = a.prep.past_verify[(1 - a.prep.parity) * a.prep.requests + rid];
      misc->anchor[tid] = a.prep.draft_tokens[((1 - a.prep.parity) * a.prep.requests + rid) * 8];
      misc->cstart[tid] = a.prep.past_verify[a.prep.parity * a.prep.requests + rid];
      misc->crows[tid] = a.prep.accept_len[rid];
    }
    if (tid == 0)
      misc->ctoken0 = 0;
  } else {
    B = 1;
    if (tid == 0) {
      misc->rid[0] = a.rid;
      misc->oslot[0] = a.slot;
      misc->pos0[0] = int32_t(a.d_pos0);
      misc->anchor[0] = int32_t(a.d_anchor);
      misc->cstart[0] = int32_t(a.d_start);
      misc->crows[0] = a.d_rows;
      misc->ctoken0 = kCommitRows * a.slot;
    }
  }
  if (tid == 0) {
    misc->requests = B;
    misc->tokens = (commit ? kCommitRows : kRows) * B;
    misc->boxes = (misc->tokens + kTokenBox - 1) / kTokenBox;
    if (misc->boxes < 1)
      misc->boxes = 1;
  }
}

// Every CTA: barriers / generation / request table into shared memory and the tensor-memory
// allocation. The three run side by side: warp 0 allocates the tensor memory, thread 32 initializes
// the barriers and reads the generation, threads 64 .. 127 load the request table. Nothing read
// here is written by the kernel's predecessor in the chain (the generation word and the request
// table are written before the step's first kernel, which is not a programmatic dependent), so the
// entry precedes the programmatic wait (pdl_enter).
__device__ Entry kernel_entry(Args const &a, bool commit) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t *smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  SmemMisc *misc = reinterpret_cast<SmemMisc *>(smem + kSmemMisc);
  uint8_t *arena = a.arena[a.rank];
  int const tid = int(threadIdx.x);
  if (tid == 32) {
    init_barriers(misc);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    misc->epoch =
        *reinterpret_cast<uint32_t volatile *>(arena + (commit ? kCommitCall : kCallWord)) + 1u;
    // the commit of a device-resident step runs layer 0's qkv work of the layer call that follows
    // it (commit_runs_qkv0): that call's generation (the previous step's head published its own
    // before this kernel started)
    misc->epoch_b =
        commit ? *reinterpret_cast<uint32_t volatile *>(arena + kCallWord) + 1u : misc->epoch;
    atomicAdd(at<uint32_t>(arena, commit ? kCommitStart : kStartWord), 1u);
  }
  if (tid < 32)
    tc_tmem_alloc(smem_u32(&misc->tmem));
  load_requests(a, misc, tid - 64, commit);
  __syncthreads();
  tc_fence_after();
  return Entry{smem, misc};
}
// The first stage copies of the kernel's first weight pass (the commit's fc, the head's lm_head),
// issued at kernel entry by the weight-stream thread right after it initialized the barriers
// (kernel_entry_early), before the request table is in: the CTA's stream-K range (from the CTA
// index and the grid) and ring slots 0 .. kEntryStages - 1 (no more than the A ring's depth at any
// token count, so these slots exist and are free whatever the call's request count) do not depend
// on the call; the pass's stream loop issues the rest of the range (gemm_stream / gemm_stream_lm_l2
// `first`). The same copies into the same slots on the same barriers, only earlier; the weights are
// read-only (no kernel of the chain writes them).
constexpr int kEntryStages = 3;
static_assert(ring_a_depth(kCommitRowsCap, false) >= kEntryStages &&
                  ring_a_depth(kRowsCap, true) >= kEntryStages,
              "the entry copies' slots exist at every token count");
__device__ __forceinline__ int entry_stages(int g, int cta, int grid) {
  Range const r = sk_range(g, cta, grid);
  int const n = r.s1 - r.s0;
  return n < kEntryStages ? (n > 0 ? n : 0) : kEntryStages;
}
__device__ __forceinline__ void entry_stage_copies(uint8_t const *w, int g, int cta, int grid,
                                                   uint32_t base, uint32_t abytes, SmemMisc *misc) {
  Range const r = sk_range(g, cta, grid);
  int const n = entry_stages(g, cta, grid);
  uint32_t const block = gemm_bf16(g) ? uint32_t(kStageBlockCodes) : uint32_t(kStageBlockMx);
  uint64_t const policy = evict_first_policy();
  for (int i = 0; i < n; ++i) { // (ring item i: the full barrier i, slot i; stage s at w + s x
                                // block, as stream_issue_a)
    uint32_t const full = smem_u32(&misc->full[i]);
    mbar_expect_tx(full, block);
    bulk_load(base + uint32_t(i) * abytes, w + size_t(r.s0 + i) * block, block, full, policy);
  }
}
// kernel_entry with the barriers initialized by the weight-stream thread, which then issues `early`
// (its first pass's entry copies: entry_stage_copies) before it joins the CTA barrier; thread 32
// reads the generation words and counts the CTA in, warp 0 allocates the tensor memory and threads
// 64 .. 127 load the request table, as in kernel_entry. Every other thread uses a barrier only
// after the CTA barrier, which follows the initialization and its fences in the initializing
// thread.
template <class Early>
__device__ Entry kernel_entry_early(Args const &a, bool commit, Early early) {
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t *smem = smem_raw + ((1024u - (smem_u32(smem_raw) & 1023u)) & 1023u);
  SmemMisc *misc = reinterpret_cast<SmemMisc *>(smem + kSmemMisc);
  uint8_t *arena = a.arena[a.rank];
  int const tid = int(threadIdx.x);
  if (tid == kStreamWarp * 32) {
    init_barriers(misc);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    fence_proxy_async_global_only(); // the weights' stage blocks (generic stores of the plan's
                                     // relayout), then the bulk copies
    early(smem, misc);
  }
  if (tid == 32) {
    misc->epoch =
        *reinterpret_cast<uint32_t volatile *>(arena + (commit ? kCommitCall : kCallWord)) + 1u;
    // the commit of a device-resident step runs layer 0's qkv work of the layer call that follows
    // it (commit_runs_qkv0): that call's generation (the previous step's head published its own
    // before this kernel started)
    misc->epoch_b =
        commit ? *reinterpret_cast<uint32_t volatile *>(arena + kCallWord) + 1u : misc->epoch;
    atomicAdd(at<uint32_t>(arena, commit ? kCommitStart : kStartWord), 1u);
  }
  if (tid < 32)
    tc_tmem_alloc(smem_u32(&misc->tmem));
  load_requests(a, misc, tid - 64, commit);
  __syncthreads();
  tc_fence_after();
  return Entry{smem, misc};
}
// Programmatic dependent launch: a thread waits for its predecessor grid (griddepcontrol.wait: the
// grid completed and its memory operations are performed) before its first access of anything the
// predecessor writes or may still read, and the CTA releases its dependents (launch_dependents)
// only after that wait. Every thread but the weight stream's runs it right after the entry; the
// weight-stream warp reads only the weights (no kernel of the chain writes them) and waits before
// it exits. The commit kernel is not launched as a programmatic dependent (its wait returns at
// once) and follows the same order.
__device__ __forceinline__ void pdl_enter() {
  pdl_wait();
  pdl_trigger();
}
__device__ __forceinline__ void kernel_exit(Ctx &c) {
  tc_fence_before();
  consumer_sync();
  if (c.warp == 0) {
    tc_fence_after();
    tc_tmem_dealloc(c.misc->tmem);
  }
}

// Layer 0's embedding norm and qkv GEMM read nothing the commit writes: in a device-resident step
// (loop 1: the commit and the draft of the same requests back to back) with at most kCommitQkvMaxB
// requests, the commit kernel runs them in its idle phases and the layer-0 kernel starts with the
// attention phase. Both kernels decide from the same request table. The qkv pass sits between the
// fc and the k / v passes of the commit's ring and tensor memory: its first segment's MMAs and its
// first scale-bank copy follow the read-out of the fc pass's last accumulator (accfree, waited for
// by the MMA-issuing thread before the segment; in calls of more than kAccDbufTokens commit rows,
// i.e. without accumulator double buffering, that is the segment right before, so a two-piece fc
// accumulator over the bank columns is free) and every fc MMA (the pass's first bank write waits
// for the done barrier of the item before); with double buffering (at most kAccDbufTokens commit
// rows) the two accumulators lie below the banks.
constexpr int kCommitQkvMaxB = kBatchCap;
__device__ __forceinline__ bool commit_runs_qkv0(Args const &a, SmemMisc const *misc) {
  return a.loop == 1 && misc->requests <= kCommitQkvMaxB;
}

__device__ Ctx consumer_ctx(Args const &a, Entry const &e) {
  int const tid = int(threadIdx.x);
  return Ctx{a,      a.arena[a.rank], a.scratch,       e.smem,
             e.misc, e.misc->epoch,   int(blockIdx.x), int(gridDim.x),
             tid,    tid / 32,        tid % 32};
}

} // namespace
} // namespace dspark_draft
